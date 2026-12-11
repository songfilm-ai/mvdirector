# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Phase 1 (P0) runaway GPU & cooperative cancellation guardrail tests."""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from mvdirector import api
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.workflow import OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.config import ComfyConfig, RetryConfig
from mvdirector.errors import (
    BudgetExceeded,
    ComfyCancelledError,
    ComfyError,
    ComfyJobError,
    ComfyTimeoutError,
    ConfigError,
    ProjectLocked,
)
from mvdirector.generation import candidates as candidates_mod
from mvdirector.generation import upscale as upscale_mod
from mvdirector.generation.runner import (
    RunBudget,
    ShotRunner,
    _normalize_error_for_dedup,
    load_templates,
)
from mvdirector.mcp.jobs import JobManager
from mvdirector.mcp.tools import WorkspaceGuard, build_tool_registry
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    PropDesign,
    QCReport,
    RetryStrategy,
    ReviewDecision,
    SetDesign,
    ShotType,
)
from mvdirector.planning.planner import build_manifest
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy
from mvdirector.store import LocalStateStore
from tests.conftest import WORKFLOW_GRAPH, FakeComfy, MemoryState, write_upscale_workflow


class _PassGate:
    def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
        return QCReport(passed=True, score=0.95)


def _pass_gates() -> QualityGates:
    return QualityGates(
        image=_PassGate(),  # type: ignore[arg-type]
        video=_PassGate(),  # type: ignore[arg-type]
        face_analyzer=None,
    )


def _make_template(ext: str = ".png", *, job_timeout: float | None = None) -> WorkflowTemplate:
    return WorkflowTemplate(
        name="t2i",
        bindings=WorkflowBindings(
            workflow="graph.api.json",
            inputs={
                "positive_prompt": [{"node": "1", "field": "text"}],
                "negative_prompt": [{"node": "1", "field": "negative"}],
                "seed": [{"node": "2", "field": "seed"}],
            },
            output=OutputSpec(node="9", extensions=[ext]),
            job_timeout=job_timeout,
        ),
        graph=WORKFLOW_GRAPH,
    )


# --------------------------------------------------------------------------- Errors & Client


def test_comfy_error_hierarchy_and_timeout_message() -> None:
    cancel_err = ComfyCancelledError("stopped")
    assert isinstance(cancel_err, ComfyError)
    assert not isinstance(cancel_err, ComfyJobError)

    timeout_err = ComfyTimeoutError(15.0, "123e4567-e89b-12d3-a456-426614174000")
    assert isinstance(timeout_err, ComfyJobError)
    assert timeout_err.prompt_id == "123e4567-e89b-12d3-a456-426614174000"
    assert timeout_err.timeout_seconds == 15.0
    assert str(timeout_err) == "ComfyUI job timed out after 15s"
    assert "123e4567" not in str(timeout_err)


def test_comfy_client_delete_queued_and_cancel_prompt_best_effort() -> None:
    seen: list[tuple[str, str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, request.url.path, body))
        if request.url.path == "/queue":
            return httpx.Response(500, json={"error": "server error"})
        if request.url.path == "/interrupt":
            raise httpx.ConnectError("unreachable", request=request)
        return httpx.Response(200, json={})

    cfg = ComfyConfig(base_url="http://comfy.test")
    with ComfyClient(cfg, transport=httpx.MockTransport(handler), sleep=lambda _: None) as client:
        client.cancel_prompt("prompt-abc-123")

    assert seen == [
        ("POST", "/queue", {"delete": ["prompt-abc-123"]}),
        ("POST", "/interrupt", {"prompt_id": "prompt-abc-123"}),
    ]


def test_comfy_client_timeout_cancels_prompt_and_raises_typed_error(tmp_path: Path) -> None:
    calls: list[tuple[str, str, Any]] = []
    prompt_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, request.url.path, body))
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": prompt_uuid})
        if request.url.path.startswith("/history/"):
            return httpx.Response(200, json={})
        return httpx.Response(200, json={})

    cfg = ComfyConfig(
        base_url="http://comfy.test",
        poll_interval=1.0,
        job_timeout=2.0,
        cleanup_after_download=False,
    )
    with ComfyClient(cfg, transport=httpx.MockTransport(handler), sleep=lambda _: None) as client:
        with pytest.raises(ComfyTimeoutError) as exc_info:
            client.run(WORKFLOW_GRAPH, OutputSpec(node="9"), tmp_path / "out.png")
        assert client.active_prompt_ids() == []

    assert exc_info.value.prompt_id == prompt_uuid
    assert exc_info.value.timeout_seconds == 2.0
    assert str(exc_info.value) == "ComfyUI job timed out after 2s"
    assert ("POST", "/queue", {"delete": [prompt_uuid]}) in calls
    assert ("POST", "/interrupt", {"prompt_id": prompt_uuid}) in calls


def test_comfy_client_cancel_event_wakes_immediately_and_tracks_active_ids(
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, str, Any]] = []
    prompt_uuid = "11111111-2222-3333-4444-555555555555"
    polling_started = threading.Event()
    observed_active: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, request.url.path, body))
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": prompt_uuid})
        if request.url.path.startswith("/history/"):
            polling_started.set()
            return httpx.Response(200, json={})
        return httpx.Response(200, json={})

    # Real time.sleep path: poll_interval=10s would hang if cancel_event.wait wasn't used.
    cfg = ComfyConfig(base_url="http://comfy.test", poll_interval=10.0, job_timeout=30.0)
    cancel_event = threading.Event()
    with ComfyClient(cfg, transport=httpx.MockTransport(handler)) as client:

        def _canceller() -> None:
            polling_started.wait(timeout=2.0)
            observed_active.append(client.active_prompt_ids())
            cancel_event.set()

        t = threading.Thread(target=_canceller, daemon=True)
        t.start()
        t0 = time.monotonic()
        with pytest.raises(ComfyCancelledError):
            client.run(
                WORKFLOW_GRAPH,
                OutputSpec(node="9"),
                tmp_path / "cancelled.png",
                cancel_event=cancel_event,
            )
        elapsed = time.monotonic() - t0
        t.join(timeout=2.0)
        assert client.active_prompt_ids() == []

    # Proves cancel_event interrupted the 10 s poll sleep; generous headroom for loaded CI.
    assert elapsed < 8.0
    assert observed_active == [[prompt_uuid]]
    assert ("POST", "/queue", {"delete": [prompt_uuid]}) in calls
    assert ("POST", "/interrupt", {"prompt_id": prompt_uuid}) in calls


# --------------------------------------------------------------------------- 2. RunBudget & Runner


def test_run_budget_validation_and_gpu_and_wall_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ConfigError):
            RunBudget(10, max_gpu_seconds=bad)  # type: ignore[arg-type]
        with pytest.raises(ConfigError):
            RunBudget(10, max_wall_seconds=bad)  # type: ignore[arg-type]

    budget = RunBudget(10, max_gpu_seconds=5.0)
    assert budget.consume() == 1
    assert budget.record_gpu_seconds(3.0) == pytest.approx(3.0)
    assert budget.consume() == 2
    assert budget.record_gpu_seconds(2.5) == pytest.approx(5.5)
    with pytest.raises(BudgetExceeded, match="GPU time limit"):
        budget.consume()

    # Fake clock: a real 50 ms budget failed whenever the worker was descheduled before the
    # first consume().
    clock = [1000.0]
    monkeypatch.setattr("mvdirector.generation.runner.time.monotonic", lambda: clock[0])
    wall_budget = RunBudget(10, max_wall_seconds=0.05)
    assert wall_budget.consume() == 1
    clock[0] += 0.07
    with pytest.raises(BudgetExceeded, match="wall-clock time limit"):
        wall_budget.consume()


def test_same_error_twice_normalizes_uuids_hex_and_job_ids() -> None:
    s1 = _normalize_error_for_dedup(
        "ComfyUI job 123e4567-e89b-12d3-a456-426614174000 failed on worker #42"
    )
    s2 = _normalize_error_for_dedup(
        "ComfyUI job 999e4567-e89b-12d3-a456-426614174999 failed on worker #99"
    )
    assert s1 == s2

    attempt1 = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="p",
        error="ComfyUI job deadbeef1234 failed (job 1001)",
    )
    attempt2 = Attempt(
        number=2,
        strategy=RetryStrategy.NEW_SEED,
        seed=2,
        prompt="p",
        error="ComfyUI job cafebabe5678 failed (job 1002)",
    )
    state = AssetState(attempts=[attempt1, attempt2])
    assert ShotRunner._same_error_twice(state, attempt2)

    distinct = Attempt(
        number=2,
        strategy=RetryStrategy.NEW_SEED,
        seed=2,
        prompt="p",
        error="HTTP 500 internal error",
    )
    assert not ShotRunner._same_error_twice(AssetState(attempts=[attempt1, distinct]), distinct)


@pytest.mark.parametrize(
    "transient_msg",
    [
        str(ComfyTimeoutError(1800.0, "123e4567-e89b-12d3-a456-426614174000")),
        "ffmpeg timed out after 120s",
        "Request timeout waiting for backend worker",
        "ReadTimeoutError: read timed out while polling",
        "Connection reset by peer",
        "ConnectionRefusedError: [Errno 111] Connection refused",
        "Upstream worker host unreachable",
        "HTTP 429 Too Many Requests",
        "GET /view returned 502",
        "POST /prompt returned 503",
        "Server returned status 504",
        "504 Gateway Timeout",
        "RunPod Serverless job abc123 ended with TIMED_OUT: TIMED_OUT",
        "OSError: [Errno 110] ETIMEDOUT",
        "Socket error ECONNRESET during upload",
        "Connect failed: ECONNREFUSED",
        "Write failed: EPIPE",
        "Routing failure: EHOSTUNREACH",
        "Network down: ENETUNREACH",
        "httpx.RemoteProtocolError: Server disconnected without sending a response.",
        "Peer closed connection prematurely",
        "HTTPStatusError: 503 Service Unavailable",
        "Temporary failure in name resolution",
    ],
)
def test_same_error_twice_never_aborts_on_transient_errors(transient_msg: str) -> None:
    attempt1 = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="p",
        error=transient_msg,
    )
    attempt2 = Attempt(
        number=2,
        strategy=RetryStrategy.NEW_SEED,
        seed=2,
        prompt="p",
        error=transient_msg,
    )
    assert not ShotRunner._same_error_twice(AssetState(attempts=[attempt1, attempt2]), attempt2)


@pytest.mark.parametrize(
    "deterministic_msg",
    [
        "HTTP 500 internal error",
        "ComfyUI job failed: RuntimeError: CUDA out of memory",
        "ComfyUI job 503 failed: missing checkpoint",
        "ComfyUI rejected the workflow: invalid node",
        "ComfyUI rejected the workflow: missing node 'timeout'",
        "ComfyUI returned an unsafe output path: '/tmp/timeout/out.png'",
        "Invalid ComfyUI node class_type: 'timeout'",
        "ComfyUI output 'timeout.png' exceeds the 256 MiB download limit.",
        "Missing LoRA model v2_timeout.safetensors",
        "Unknown workflow parameter my_timeout",
        "Missing key 'timeout' in node inputs",
        "File /models/timeout/weights.safetensors not found",
    ],
)
def test_same_error_twice_still_aborts_on_deterministic_errors(deterministic_msg: str) -> None:
    attempt1 = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="p",
        error=deterministic_msg,
    )
    attempt2 = Attempt(
        number=2,
        strategy=RetryStrategy.NEW_SEED,
        seed=2,
        prompt="p",
        error=deterministic_msg,
    )
    assert ShotRunner._same_error_twice(AssetState(attempts=[attempt1, attempt2]), attempt2)


def test_shot_runner_cancel_event_not_cleared_unwinds_and_supports_legacy_mock_clients(
    project: Project, analysis, sample_png: bytes
) -> None:
    project.config.llm.enabled = False
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = manifest.shots[0]
    shot.type = ShotType.BROLL
    manifest.shots = [shot]
    templates = load_templates(project, ["still", "t2i", "i2v", "lipsync"])
    policy = RetryPolicy(project.config.retry, project.config.seed, None)

    # 1. Pre-set caller cancel_event must never be cleared and must abort immediately.
    preset_cancel = threading.Event()
    preset_cancel.set()

    class _NoCancelArgClient:
        def __init__(self) -> None:
            self.calls = 0

        def upload(self, path: Path, subfolder: str | None = None) -> str:
            return path.name

        def free_memory(self) -> None:
            return None

        def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
            self.calls += 1
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(sample_png)
            return destination

    legacy_client = _NoCancelArgClient()
    runner = ShotRunner(
        project,
        manifest,
        legacy_client,  # type: ignore[arg-type]
        _pass_gates(),
        policy,
        templates,
        RunBudget(10),
        cancel_event=preset_cancel,
    )
    with pytest.raises(ComfyCancelledError):
        runner.run([AssetKind.STILL])
    assert preset_cancel.is_set()
    assert legacy_client.calls == 0
    assert len(shot.still.attempts) == 0

    # 2. Legacy mock client without cancel_event parameter still succeeds and records GPU seconds.
    budget = RunBudget(10)
    runner_ok = ShotRunner(
        project,
        manifest,
        legacy_client,  # type: ignore[arg-type]
        _pass_gates(),
        policy,
        templates,
        budget,
        cancel_event=threading.Event(),
    )
    runner_ok.run([AssetKind.STILL])
    assert legacy_client.calls == 1
    assert shot.still.status is AssetStatus.PASSED
    assert budget.gpu_seconds_used >= 0.0


def test_shot_runner_mid_run_cancel_unwinds_without_recording_failed_attempt(
    project: Project, analysis
) -> None:
    project.config.llm.enabled = False
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.shots = manifest.shots[:2]
    for s in manifest.shots:
        s.type = ShotType.BROLL
    templates = load_templates(project, ["still", "t2i", "i2v", "lipsync"])
    policy = RetryPolicy(project.config.retry, project.config.seed, None)

    polling_started = threading.Event()
    cancel_event = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p_mid_cancel"})
        if request.url.path.startswith("/history/"):
            polling_started.set()
            return httpx.Response(200, json={})
        return httpx.Response(200, json={})

    cfg = project.config.comfy.model_copy(update={"poll_interval": 10.0, "job_timeout": 30.0})
    with ComfyClient(cfg, transport=httpx.MockTransport(handler)) as comfy:
        runner = ShotRunner(
            project,
            manifest,
            comfy,
            _pass_gates(),
            policy,
            templates,
            RunBudget(10),
            cancel_event=cancel_event,
        )

        def _canceller() -> None:
            polling_started.wait(timeout=2.0)
            cancel_event.set()

        t = threading.Thread(target=_canceller, daemon=True)
        t.start()
        with pytest.raises(ComfyCancelledError):
            runner.run([AssetKind.STILL])
        t.join(timeout=2.0)

    assert all(len(s.still.attempts) == 0 for s in manifest.shots)


# --------------------------------------------------------------------------- Upscale & Candidates


def test_render_candidate_batch_cancel_and_budget(tmp_path: Path, sample_png: Path) -> None:
    template = _make_template()
    fake = FakeComfy(png=sample_png)
    cfg = ComfyConfig(base_url="http://comfy.test", cleanup_after_download=False)

    cancel = threading.Event()
    cancel.set()
    with (
        ComfyClient(cfg, transport=fake.transport(), sleep=lambda _: None) as comfy,
        pytest.raises(ComfyCancelledError),
    ):
        candidates_mod.render_candidate_batch(
            comfy,
            template,
            {"positive_prompt": "x", "negative_prompt": "y"},
            100,
            2,
            tmp_path,
            "cand",
            "Test",
            cancel_event=cancel,
        )

    budget = RunBudget(1)
    with (
        ComfyClient(cfg, transport=fake.transport(), sleep=lambda _: None) as comfy,
        pytest.raises(BudgetExceeded),
    ):
        candidates_mod.render_candidate_batch(
            comfy,
            template,
            {"positive_prompt": "x", "negative_prompt": "y"},
            100,
            2,
            tmp_path,
            "cand",
            "Test",
            budget=budget,
        )


def test_upscale_videos_cancel_and_budget(
    project: Project, analysis, sample_png: bytes, sample_mp4: bytes
) -> None:
    write_upscale_workflow(project, length=8)
    project.config.comfy.workflows["upscale"] = "upscale.bindings.json"
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.shots = manifest.shots[:2]
    for s in manifest.shots:
        s.type = ShotType.BROLL
    for idx, shot in enumerate(manifest.shots, start=1):
        dst = project.asset_path(shot, AssetKind.VIDEO, 1)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(sample_mp4)
        shot.still.status = AssetStatus.PASSED
        shot.video.attempts = [
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=idx,
                prompt="p",
                path=project.rel(dst),
                qc=QCReport(passed=True, score=0.9),
            )
        ]
        shot.video.status = AssetStatus.PASSED
        shot.video.selected_attempt = 1
        shot.review.decision = ReviewDecision.APPROVED

    template = load_templates(project, ["upscale"])["upscale"]
    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    cancel = threading.Event()
    cancel.set()
    with (
        ComfyClient(
            project.config.comfy, transport=fake.transport(), sleep=lambda _: None
        ) as comfy,
        pytest.raises(ComfyCancelledError),
    ):
        upscale_mod.upscale_videos(project, manifest, comfy, template, cancel_event=cancel)

    budget = RunBudget(1)
    with (
        ComfyClient(
            project.config.comfy, transport=fake.transport(), sleep=lambda _: None
        ) as comfy,
        pytest.raises(BudgetExceeded),
    ):
        upscale_mod.upscale_videos(project, manifest, comfy, template, budget=budget)


# ---------------------------------------------------------------------- Config, API Locks & Store


def test_retry_config_validates_gpu_and_wall_seconds() -> None:
    cfg = RetryConfig(max_gpu_seconds_per_run=120.5, max_wall_seconds_per_run=300.0)
    assert cfg.max_gpu_seconds_per_run == 120.5
    assert cfg.max_wall_seconds_per_run == 300.0
    for bad in (0.0, -5.0, float("nan"), True):
        with pytest.raises(ValidationError):
            RetryConfig(max_gpu_seconds_per_run=bad)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            RetryConfig(max_wall_seconds_per_run=bad)  # type: ignore[arg-type]


def test_six_asset_generation_apis_acquire_single_top_level_run_lock(
    project: Project, analysis, sample_png: bytes, sample_mp4: bytes
) -> None:
    class LockSpyState(MemoryState):
        def __init__(self) -> None:
            super().__init__()
            self.lock_entries = 0

        @contextmanager
        def lock(self):
            self.lock_entries += 1
            with super().lock():
                yield

    class LockAssertingProvider:
        def __init__(self, fake: FakeComfy, state: LockSpyState) -> None:
            self._fake = fake
            self._state = state
            self.held_during_lease: list[bool] = []

        @contextmanager
        def lease(self, proj: Project):
            self.held_during_lease.append(self._state.held)
            with ComfyClient(
                proj.config.comfy, transport=self._fake.transport(), sleep=lambda _: None
            ) as client:
                yield client

    state = LockSpyState()
    project.config.llm.enabled = False
    project.config.reference.candidates = 1
    project.config.reference.video_candidates = 1
    project.config.plates.candidates = 1
    project.config.props.candidates = 1
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.character.appearance = "singer in leather jacket"
    if manifest.characters:
        for ch in manifest.characters.values():
            ch.appearance = "singer in leather jacket"
    manifest.visual_bible.settings = [SetDesign(name="Stage", description="neon stage")]
    manifest.visual_bible.props = [PropDesign(id="mic", name="Mic", description="chrome mic")]
    state.save_manifest(manifest)

    custom = Project(project.root, project.config, state=state)
    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    provider = LockAssertingProvider(fake, state)

    ref_sheets = api.generate_reference_candidates(custom, count=1, comfy_provider=provider)
    api.lock_reference(custom, ref_sheets[0])
    api.generate_reference_videos(custom, count=1, comfy_provider=provider)
    plates = api.generate_plates(custom, count=1, comfy_provider=provider)
    api.lock_plate(custom, plates["Stage"][0], "Stage")
    api.generate_dual_plates(custom, set_name="Stage", count=1, lock=False, comfy_provider=provider)
    api.generate_dual_plates(custom, set_name="Stage", count=1, lock=True, comfy_provider=provider)
    api.generate_plate_turnaround(
        custom, set_name="Stage", count=1, lock=False, comfy_provider=provider
    )
    api.generate_plate_turnaround(
        custom, set_name="Stage", count=1, lock=True, comfy_provider=provider
    )
    api.generate_props(custom, count=1, comfy_provider=provider)

    assert len(provider.held_during_lease) == 8
    assert all(provider.held_during_lease)
    assert not state.held


def test_local_state_store_cross_container_ttl_heartbeat_and_sidecar(tmp_path: Path) -> None:
    store = LocalStateStore(tmp_path)
    now = 1_700_000_000.0
    now_dt = datetime.fromtimestamp(now, tz=timezone.utc)

    # Dead local PID -> stale.
    assert store._is_stale_lock_info(
        {"pid": 999_999_999, "host": os.uname().nodename},
        now=now,
    )
    # Cross-container expired heartbeat -> stale.
    assert store._is_stale_lock_info(
        {
            "pid": 42,
            "host": "other-container",
            "started": (now_dt - timedelta(minutes=10)).isoformat(),
            "heartbeat": (now_dt - timedelta(minutes=6)).isoformat(),
        },
        now=now,
    )
    # Cross-container fresh heartbeat keeps lock alive even if started > ttl_seconds.
    assert not store._is_stale_lock_info(
        {
            "pid": 42,
            "host": "other-container",
            "started": (now_dt - timedelta(hours=5)).isoformat(),
            "heartbeat": (now_dt - timedelta(seconds=30)).isoformat(),
        },
        now=now,
    )
    # Cross-container expired started without heartbeat -> stale.
    assert store._is_stale_lock_info(
        {
            "pid": 42,
            "host": "other-container",
            "started": (now_dt - timedelta(hours=3)).isoformat(),
        },
        now=now,
    )

    # Real lock() writes sidecar .run.lock.heartbeat without changing .run.lock inode.
    with store.lock():
        lock_stat = store.lock_path.stat()
        hb_path = tmp_path / ".run.lock.heartbeat"
        assert hb_path.is_file()
        lock_info = json.loads(store.lock_path.read_text(encoding="utf-8"))
        hb_info = json.loads(hb_path.read_text(encoding="utf-8"))
        assert hb_info["token"] == lock_info["token"]
        assert (store.lock_path.stat().st_dev, store.lock_path.stat().st_ino) == (
            lock_stat.st_dev,
            lock_stat.st_ino,
        )
    assert not store.lock_path.exists()
    assert not (tmp_path / ".run.lock.heartbeat").exists()

    # Stale sidecar + cross-container lock reclaimed on acquire.
    stale_time = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    store.lock_path.write_text(
        json.dumps(
            {
                "pid": 42,
                "host": "crashed-pod-xyz",
                "started": stale_time,
                "token": "deadtok12345",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / ".run.lock.heartbeat").write_text(
        json.dumps({"token": "deadtok12345", "heartbeat": stale_time}),
        encoding="utf-8",
    )
    with store.lock():
        assert store.lock_path.is_file()
    assert not store.lock_path.exists()

    # Fresh cross-container lock still blocks with ProjectLocked.
    fresh_time = datetime.now(timezone.utc).isoformat()
    store.lock_path.write_text(
        json.dumps(
            {
                "pid": 42,
                "host": "live-pod-xyz",
                "started": fresh_time,
                "token": "livetok12345",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / ".run.lock.heartbeat").write_text(
        json.dumps({"token": "livetok12345", "heartbeat": fresh_time}),
        encoding="utf-8",
    )
    with pytest.raises(ProjectLocked), store.lock():
        pass


# --------------------------------------------------------------------------- MCP JobManager & Tools


def test_job_manager_dedup_idempotency_and_comfy_cancelled_status() -> None:
    jm = JobManager(max_retained=10, max_concurrent=4)
    started = threading.Event()
    release = threading.Event()

    def _blocking(_ctx):
        started.set()
        release.wait(timeout=5.0)
        return {"ok": True}

    first = jm.submit("generate", "/tmp/proj_a", _blocking, idempotency_key="req-1")
    assert started.wait(timeout=2.0)

    # Duplicate active (project_dir, stage) returns existing snapshot.
    dup = jm.submit("generate", "/tmp/proj_a", lambda _ctx: {"other": True})
    assert dup["job_id"] == first["job_id"]

    # Different stage or project runs separately.
    other_stage = jm.submit("upscale", "/tmp/proj_a", lambda _ctx: {"up": True})
    assert other_stage["job_id"] != first["job_id"]
    jm.wait(other_stage["job_id"], timeout=2.0)

    release.set()
    done = jm.wait(first["job_id"], timeout=2.0)
    assert done["status"] == "succeeded"

    # Re-submitting same idempotency_key returns retained snapshot without launching a new job.
    replay = jm.submit(
        "generate", "/tmp/proj_a", lambda _ctx: {"new": True}, idempotency_key="req-1"
    )
    assert replay["job_id"] == first["job_id"]
    assert replay["status"] == "succeeded"

    # ComfyCancelledError raised from worker marks status="cancelled" (not "failed").
    def _cancel_work(ctx):
        assert isinstance(ctx.cancel_event, threading.Event)
        raise ComfyCancelledError("ComfyUI job cancelled.")

    cancelled_snap = jm.submit("generate", "/tmp/proj_a", _cancel_work)
    cancelled_done = jm.wait(cancelled_snap["job_id"], timeout=2.0)
    assert cancelled_done["status"] == "cancelled"


def test_mcp_gpu_tools_forward_cancel_event_to_api(
    project: Project, analysis, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    project.save_manifest(manifest)

    seen_events: dict[str, threading.Event | None] = {}

    def _record(name: str, ret: Any):
        def _stub(*_args: Any, **kwargs: Any) -> Any:
            seen_events[name] = kwargs.get("cancel_event")
            return ret

        return _stub

    monkeypatch.setattr(
        api,
        "generate_reference_candidates",
        _record("generate_reference_candidates", []),
    )
    monkeypatch.setattr(
        api,
        "generate_reference_videos",
        _record("generate_reference_videos", []),
    )
    monkeypatch.setattr(api, "generate_plates", _record("generate_plates", {}))
    monkeypatch.setattr(api, "generate_props", _record("generate_props", {}))
    monkeypatch.setattr(
        api,
        "generate",
        _record("generate", api.GenerateResult(project=project, manifest=manifest)),
    )
    monkeypatch.setattr(api, "upscale", _record("upscale", []))

    jm = JobManager()
    tools = build_tool_registry(guard=WorkspaceGuard(default_project=project.root), jobs=jm)
    for tool_name, args in (
        ("mvd_generate_references", {"background": True}),
        ("mvd_generate_reference_videos", {"background": True}),
        ("mvd_generate_plates", {"background": True}),
        ("mvd_generate_props", {"background": True}),
        ("mvd_generate", {"background": True}),
        ("mvd_upscale", {"background": True}),
    ):
        snap = tools[tool_name].handler(args)
        jm.wait(snap["job_id"], timeout=5.0)

    expected = {
        "generate_reference_candidates",
        "generate_reference_videos",
        "generate_plates",
        "generate_props",
        "generate",
        "upscale",
    }
    assert set(seen_events) == expected
    assert all(isinstance(ev, threading.Event) for ev in seen_events.values())
