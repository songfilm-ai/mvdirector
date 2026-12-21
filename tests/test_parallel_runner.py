# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Parallel wave execution, per-worker client leasing, and thread-safety tests for ShotRunner."""

from __future__ import annotations

import contextvars
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from mvdirector import api
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.provider import ProfileAwareComfyProvider, StaticComfyProvider
from mvdirector.comfy.router import ProfileRouter
from mvdirector.comfy.workflow import OutputSpec
from mvdirector.config import ComfyConfig
from mvdirector.errors import (
    BudgetExceeded,
    ComfyConnectionError,
    ComfyJobError,
    ComfyTimeoutError,
    ConfigError,
)
from mvdirector.generation import reference
from mvdirector.generation.runner import RunBudget, RunEvent, ShotRunner, load_templates
from mvdirector.models import (
    AssetKind,
    AssetStatus,
    CheckResult,
    CheckStatus,
    ContinuityMode,
    QCReport,
    ShotType,
)
from mvdirector.planning.planner import build_manifest
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.image import ImageQC
from mvdirector.qc.video import VideoQC
from mvdirector.qc.vision import VisionJudge, VisionVerdict
from mvdirector.retry import RetryPolicy
from tests.conftest import FakeComfy, needs_ffmpeg, write_workflows


class _Rendezvous:
    """Hold callers until ``parties`` of them are inside at once, then let everyone through.

    Replaces ``threading.Barrier`` + "done" event in the stubs below: with a barrier, a caller
    that checked the event just before it was set waited on the auto-reset barrier and either
    paired with an unrelated later caller or broke after the timeout. Here late callers pass
    straight through once the overlap has been reached, and a timeout never raises (the test's
    own peak assertion reports a missed overlap instead).
    """

    def __init__(self, parties: int, timeout: float = 5.0) -> None:
        self.parties = parties
        self.timeout = timeout
        self._cond = threading.Condition()
        self._inside = 0
        self._reached = False

    def enter(self) -> None:
        with self._cond:
            self._inside += 1
            if self._inside >= self.parties:
                self._reached = True
                self._cond.notify_all()
            self._cond.wait_for(lambda: self._reached, timeout=self.timeout)

    def leave(self) -> None:
        with self._cond:
            self._inside -= 1


_RENDEZVOUS_LOCK = threading.Lock()
_RENDEZVOUS_BY_BARRIER: dict[threading.Barrier, _Rendezvous] = {}


def _rendezvous_for(barrier: threading.Barrier | None) -> _Rendezvous | None:
    """One shared rendezvous per barrier object, so stub instances sharing it overlap together."""
    if barrier is None:
        return None
    with _RENDEZVOUS_LOCK:
        rendezvous = _RENDEZVOUS_BY_BARRIER.get(barrier)
        if rendezvous is None:
            rendezvous = _Rendezvous(barrier.parties)
            _RENDEZVOUS_BY_BARRIER[barrier] = rendezvous
        return rendezvous


class _TrackingGate:
    """Thread-safe stub QC gate tracking concurrent overlap and call counts."""

    def __init__(
        self,
        *,
        pass_all: bool = True,
        correlation: float | None = None,
        delay: float = 0.01,
        barrier: threading.Barrier | None = None,
        fail_attempts_by_shot: dict[str, int] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._active = 0
        self.peak_active = 0
        self.overlap_detected = False
        self.calls = 0
        self._pass_all = pass_all
        self._correlation = correlation
        self._delay = delay
        self._rendezvous = _rendezvous_for(barrier)
        self._fail_remaining = dict(fail_attempts_by_shot or {})

    def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
        with self._lock:
            self._active += 1
            self.peak_active = max(self.peak_active, self._active)
            if self._active > 1:
                self.overlap_detected = True
            self.calls += 1
            shot = args[1] if len(args) > 1 else kwargs.get("shot")
            shot_id = getattr(shot, "id", "")
            should_fail = False
            if shot_id and self._fail_remaining.get(shot_id, 0) > 0:
                self._fail_remaining[shot_id] -= 1
                should_fail = True
        if self._rendezvous is not None:
            self._rendezvous.enter()
        try:
            if self._delay:
                time.sleep(self._delay)
            passed = False if should_fail else self._pass_all
            checks = []
            if self._correlation is not None:
                checks.append(
                    CheckResult(
                        name="lipsync",
                        status=CheckStatus.PASSED,
                        score=self._correlation,
                        metrics={"correlation": self._correlation},
                    )
                )
            if not passed:
                checks.append(
                    CheckResult(
                        name="synthetic",
                        status=CheckStatus.FAILED,
                        score=0.2,
                        detail="synthetic qc failure",
                    )
                )
            return QCReport(
                passed=passed,
                score=0.9 if passed else 0.2,
                checks=checks,
            )
        finally:
            if self._rendezvous is not None:
                self._rendezvous.leave()
            with self._lock:
                self._active -= 1


_StrictSerialGate = _TrackingGate


class _ConcurrentStubComfy:
    """Thread-safe stub simulating either a Serverless endpoint or an isolated GPU pod."""

    def __init__(
        self,
        name: str,
        png: bytes,
        mp4: bytes = b"mp4-bytes",
        *,
        barrier: threading.Barrier | None = None,
        barrier_done: threading.Event | None = None,
        delay: float = 0.0,
        require_local_upload: bool = True,
    ) -> None:
        self.name = name
        self._png = png
        self._mp4 = mp4
        # ``barrier_done`` is accepted for compatibility; the shared rendezvous replaces it.
        del barrier_done
        self._rendezvous = _rendezvous_for(barrier)
        self._delay = delay
        self._require_local_upload = require_local_upload
        self._lock = threading.Lock()
        self.uploads: list[Path] = []
        self.uploaded_names: set[str] = set()
        self.active = 0
        self.peak_active = 0
        self.runs = 0
        self.free_calls = 0

    def ping(self) -> dict[str, Any]:
        return {"system": {"comfyui_version": "test"}, "devices": []}

    def free_memory(self) -> None:
        with self._lock:
            self.free_calls += 1

    def upload(self, path: Path) -> str:
        if self._delay:
            time.sleep(self._delay)
        with self._lock:
            idx = len(self.uploads)
            self.uploads.append(path)
            remote = f"{self.name}/upload_{idx}_{path.name}"
            self.uploaded_names.add(remote)
            return remote

    def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
        if self._require_local_upload:
            load_inputs = graph.get("3", {}).get("inputs", {})
            for field in ("image", "audio"):
                val = load_inputs.get(field)
                if val:
                    with self._lock:
                        present = val in self.uploaded_names
                    if not present:
                        raise ComfyJobError(
                            f"{self.name}: referenced {val!r} was never uploaded to this client"
                        )
        with self._lock:
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
            self.runs += 1
        if self._rendezvous is not None:
            self._rendezvous.enter()
        try:
            if self._delay:
                time.sleep(self._delay)
            destination.parent.mkdir(parents=True, exist_ok=True)
            is_video = ".mp4" in output.extensions
            destination.write_bytes(self._mp4 if is_video else self._png)
            return destination
        finally:
            if self._rendezvous is not None:
                self._rendezvous.leave()
            with self._lock:
                self.active -= 1


@pytest.fixture
def planned_six(project, analysis, tmp_path, sample_png):
    """Project with 6 planned shots and a locked reference portrait."""
    project.config.video.max_clip_seconds = 4.0
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    assert len(manifest.shots) == 6
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(sample_png)
    reference.lock_reference(project, manifest, portrait)
    project.save_manifest(manifest)
    return project, manifest


def _make_runner(
    project,
    manifest,
    comfy,
    image_gate,
    video_gate,
    *,
    budget: int = 100,
    observer=None,
    max_concurrency: int | None = None,
    comfy_provider=None,
) -> ShotRunner:
    gates = QualityGates(image=image_gate, video=video_gate, face_analyzer=None)
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    return ShotRunner(
        project,
        manifest,
        comfy,
        gates,
        policy,
        templates,
        RunBudget(budget),
        observer=observer,
        max_concurrency=max_concurrency,
        comfy_provider=comfy_provider,
    )


def test_parallel_wave_executes_concurrently_and_dedups_shared_uploads(planned_six, sample_png):
    """Shared client (Serverless): 3 shots run in parallel, QC overlaps, portrait uploads once."""
    project, manifest = planned_six
    barrier = threading.Barrier(3, timeout=5.0)
    qc_barrier = threading.Barrier(2, timeout=5.0)
    comfy = _ConcurrentStubComfy("serverless", sample_png, barrier=barrier, delay=0.02)
    image_gate = _TrackingGate(barrier=qc_barrier, delay=0.02)
    video_gate = _TrackingGate()

    observer_lock = threading.Lock()
    observer_active = 0
    observer_overlap = False
    events: list[RunEvent] = []

    def observer(event: RunEvent) -> None:
        nonlocal observer_active, observer_overlap
        with observer_lock:
            observer_active += 1
            if observer_active > 1:
                observer_overlap = True
        try:
            time.sleep(0.005)
            events.append(event)
        finally:
            with observer_lock:
                observer_active -= 1

    runner = _make_runner(
        project,
        manifest,
        comfy,
        image_gate,
        video_gate,
        observer=observer,
        max_concurrency=3,
    )
    runner.run([AssetKind.STILL])

    assert comfy.peak_active == 3
    assert comfy.runs == 6
    # All 6 shots share the same reference portrait; single-flight uploads it exactly once.
    assert len(comfy.uploads) == 1
    assert all(s.still.status is AssetStatus.PASSED for s in manifest.shots)
    assert manifest.total_generations == 6
    assert image_gate.peak_active >= 2
    assert not observer_overlap
    assert events[-1].kind == "run_finished" and events[-1].generations_used == 6
    saved = project.load_manifest()
    assert saved.total_generations == 6
    assert all(s.still.status is AssetStatus.PASSED for s in saved.shots)


def test_parallel_wave_leases_per_worker_clients_and_isolates_uploads(planned_six, sample_png):
    """Multi-pod pool pattern: each worker leases its own pod and uploads references to its pod."""
    project, manifest = planned_six
    barrier = threading.Barrier(3, timeout=5.0)
    barrier_done = threading.Event()
    primary = _ConcurrentStubComfy(
        "pod0", sample_png, barrier=barrier, barrier_done=barrier_done, delay=0.02
    )

    lock = threading.Lock()
    leased_clients: list[_ConcurrentStubComfy] = []
    active_leases = 0
    total_leases = 0

    class PoolProvider:
        @contextmanager
        def lease(self, proj) -> Iterator[Any]:
            nonlocal active_leases, total_leases
            assert proj is project
            with lock:
                total_leases += 1
                active_leases += 1
                client = _ConcurrentStubComfy(
                    f"pod{total_leases}",
                    sample_png,
                    barrier=barrier,
                    barrier_done=barrier_done,
                    delay=0.02,
                )
                leased_clients.append(client)
            try:
                yield client
            finally:
                with lock:
                    active_leases -= 1

    runner = _make_runner(
        project,
        manifest,
        primary,
        _StrictSerialGate(),
        _StrictSerialGate(),
        max_concurrency=3,
        comfy_provider=PoolProvider(),
    )
    runner.run([AssetKind.STILL])

    assert all(s.still.status is AssetStatus.PASSED for s in manifest.shots)
    # Primary handled at least 1 shot and extra pods handled concurrent shots.
    assert primary.runs >= 1
    assert total_leases >= 2
    assert active_leases == 0  # every leased client was cleanly released
    # Every pod that ran a shot received its own upload of the portrait.
    for client in [primary, *leased_clients]:
        if client.runs > 0:
            assert len(client.uploads) == 1


def test_per_shot_leasing_never_deadlocks_when_concurrency_exceeds_pool_size(
    planned_six, sample_png
):
    """If max_concurrency > pool capacity, waiting workers proceed as soon as a pod finishes."""
    project, manifest = planned_six
    primary = _ConcurrentStubComfy("pod0", sample_png, delay=0.01)
    pod1 = _ConcurrentStubComfy("pod1", sample_png, delay=0.01)
    sem = threading.Semaphore(1)  # only 1 extra pod available while max_concurrency=4
    active_extra = 0
    peak_extra = 0
    lock = threading.Lock()

    class BoundedPoolProvider:
        @contextmanager
        def lease(self, proj) -> Iterator[Any]:
            nonlocal active_extra, peak_extra
            sem.acquire()
            with lock:
                active_extra += 1
                peak_extra = max(peak_extra, active_extra)
            try:
                yield pod1
            finally:
                with lock:
                    active_extra -= 1
                sem.release()

    runner = _make_runner(
        project,
        manifest,
        primary,
        _StrictSerialGate(),
        _StrictSerialGate(),
        max_concurrency=4,
        comfy_provider=BoundedPoolProvider(),
    )
    runner.run([AssetKind.STILL])

    assert all(s.still.status is AssetStatus.PASSED for s in manifest.shots)
    assert primary.runs + pod1.runs == 6
    assert peak_extra <= 1
    assert active_extra == 0
    # Because pod1 is the same live client object reused across leases, WeakKeyDictionary
    # keeps its upload cache warm and uploads the portrait to pod1 at most once.
    if pod1.runs > 0:
        assert len(pod1.uploads) == 1


@needs_ffmpeg
def test_parallel_waves_respect_continuity_chain_dependencies(planned_six, sample_png, sample_mp4):
    """Wave 0 shots run concurrently; chained Wave 1 shots start only after Wave 0 finishes."""
    project, manifest = planned_six
    # s001 (CUT) -> s002 (CONTINUE from s001)
    # s003 (CUT) -> s004 (CONTINUE from s003)
    manifest.shots[0].continuity = ContinuityMode.CUT
    manifest.shots[1].continuity = ContinuityMode.CONTINUE
    manifest.shots[2].continuity = ContinuityMode.CUT
    manifest.shots[3].continuity = ContinuityMode.CONTINUE

    events_lock = threading.Lock()
    wave0_barrier = threading.Barrier(2, timeout=5.0)
    wave0_still_done: set[str] = set()
    wave0_video_done: set[str] = set()
    order_violations: list[str] = []

    class TrackingComfy(_ConcurrentStubComfy):
        def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
            shot_id = destination.name.split("_")[0]
            is_video = ".mp4" in output.extensions
            if not is_video and shot_id in {"s001", "s003"}:
                wave0_barrier.wait()
            with events_lock:
                if shot_id == "s002" and "s001" not in wave0_video_done:
                    order_violations.append("s002 started before predecessor s001 video finished")
                if shot_id == "s004" and "s003" not in wave0_video_done:
                    order_violations.append("s004 started before predecessor s003 video finished")
            result = super().run(graph, output, destination)
            with events_lock:
                if shot_id in {"s001", "s003"}:
                    if is_video:
                        wave0_video_done.add(shot_id)
                    else:
                        wave0_still_done.add(shot_id)
            return result

    comfy = TrackingComfy("serverless", sample_png, sample_mp4, delay=0.01)
    runner = _make_runner(
        project,
        manifest,
        comfy,
        _StrictSerialGate(),
        _StrictSerialGate(),
        max_concurrency=4,
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s001", "s002", "s003", "s004"])

    assert not order_violations
    assert wave0_still_done == {"s001", "s003"}
    assert wave0_video_done == {"s001", "s003"}
    for sid in ("s001", "s002", "s003", "s004"):
        assert manifest.shot(sid).still.status is AssetStatus.PASSED
        assert manifest.shot(sid).video.status is AssetStatus.PASSED


def test_parallel_budget_stops_cleanly_and_avoids_extra_leases(planned_six, sample_png):
    """RunBudget enforces exact cap under concurrency and saves completed in-flight shots."""
    project, manifest = planned_six
    primary = _ConcurrentStubComfy("pod0", sample_png, delay=0.03)
    lease_calls = 0
    lock = threading.Lock()

    class CountingProvider:
        @contextmanager
        def lease(self, proj) -> Iterator[Any]:
            nonlocal lease_calls
            with lock:
                lease_calls += 1
            yield _ConcurrentStubComfy(f"pod{lease_calls}", sample_png, delay=0.03)

    runner = _make_runner(
        project,
        manifest,
        primary,
        _StrictSerialGate(),
        _StrictSerialGate(),
        budget=2,
        max_concurrency=4,
        comfy_provider=CountingProvider(),
    )
    with pytest.raises(BudgetExceeded):
        runner.run([AssetKind.STILL])

    saved = project.load_manifest()
    passed = [s for s in saved.shots if s.still.status is AssetStatus.PASSED]
    assert len(passed) == 2
    assert saved.total_generations == 2
    # At most 1 extra lease needed for 2 budgeted shots (1 uses primary, 1 uses extra).
    assert lease_calls <= 1


def test_failed_provider_lease_refunds_budget_and_aborts_wave(planned_six, sample_png):
    """An endpoint lease failure does not burn ghost budget and propagates cleanly."""
    project, manifest = planned_six
    primary = _ConcurrentStubComfy("pod0", sample_png, delay=0.05)

    class FailingProvider:
        @contextmanager
        def lease(self, proj) -> Iterator[Any]:
            raise ComfyConnectionError("RunPod endpoint unavailable")
            yield  # pragma: no cover

    budget = RunBudget(10)
    gates = QualityGates(image=_StrictSerialGate(), video=_StrictSerialGate(), face_analyzer=None)
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    runner = ShotRunner(
        project,
        manifest,
        primary,
        gates,
        policy,
        templates,
        budget,
        max_concurrency=3,
        comfy_provider=FailingProvider(),
    )

    with pytest.raises(ComfyConnectionError, match="RunPod endpoint unavailable"):
        runner.run([AssetKind.STILL])

    # Budget reflects only shots that actually started on primary, never failed leases.
    assert budget.used == primary.runs
    assert primary.runs <= 1


def test_parallel_render_cache_is_thread_safe(planned_six, sample_png):
    """Concurrent workers safely read and populate .comfy_cache without corruption."""
    project, manifest = planned_six
    project.config.comfy.cache_enabled = True
    comfy = _ConcurrentStubComfy("serverless", sample_png, delay=0.01)

    runner = _make_runner(
        project,
        manifest,
        comfy,
        _StrictSerialGate(),
        _StrictSerialGate(),
        max_concurrency=4,
    )
    runner.run([AssetKind.STILL])
    assert comfy.runs == 6
    assert (project.root / ".comfy_cache").is_dir()

    # Reset shot states (including attempt history) so seeds match attempt 1 and hit .comfy_cache.
    for shot in manifest.shots:
        shot.still.attempts.clear()
        shot.still.reset(project.config.retry.max_attempts)
    comfy2 = _ConcurrentStubComfy("serverless", sample_png, delay=0.01)
    runner2 = _make_runner(
        project,
        manifest,
        comfy2,
        _StrictSerialGate(),
        _StrictSerialGate(),
        max_concurrency=4,
    )
    runner2.run([AssetKind.STILL])
    assert comfy2.runs == 0
    assert all(s.still.status is AssetStatus.PASSED for s in manifest.shots)


def test_parallel_smart_cutaway_rescue_respects_two_cutaway_cap_and_reuses_client(
    planned_six, sample_png
):
    """Adjacent parallel lip-sync shots cannot both convert into a 3-cutaway run."""
    project, manifest = planned_six
    project.config.retry.smart_cutaway_rescue = True
    project.config.retry.smart_cutaway_max_correlation = 0.25
    # Layout: [s001: BROLL, s002: LIPSYNC, s003: LIPSYNC, s004: LIPSYNC]
    # Turning s002 into BROLL creates a 2-cutaway run (s001, s002); s003 MUST NOT also convert!
    manifest.shots[0].type = ShotType.BROLL
    for idx in (1, 2, 3):
        manifest.shots[idx].type = ShotType.LIPSYNC

    # Pre-populate passed stills for s001..s004.
    comfy = _ConcurrentStubComfy("pod0", sample_png, delay=0.01)
    runner_stills = _make_runner(
        project, manifest, comfy, _StrictSerialGate(), _StrictSerialGate(), max_concurrency=4
    )
    runner_stills.run([AssetKind.STILL], shot_ids=["s001", "s002", "s003", "s004"])

    # Now run video phase with critically low lip-sync correlation so s002/s003/s004 all try rescue.
    lease_lock = threading.Lock()
    active_leases = 0
    peak_leases = 0

    class TrackingProvider:
        @contextmanager
        def lease(self, proj) -> Iterator[Any]:
            nonlocal active_leases, peak_leases
            with lease_lock:
                active_leases += 1
                peak_leases = max(peak_leases, active_leases)
            try:
                yield _ConcurrentStubComfy(f"extra-{threading.get_ident()}", sample_png, delay=0.01)
            finally:
                with lease_lock:
                    active_leases -= 1

    video_comfy = _ConcurrentStubComfy("pod0-v", sample_png, delay=0.01)
    runner_vid = _make_runner(
        project,
        manifest,
        video_comfy,
        _StrictSerialGate(),
        _StrictSerialGate(pass_all=True, correlation=0.05),
        max_concurrency=3,
        comfy_provider=TrackingProvider(),
    )
    runner_vid.run([AssetKind.VIDEO], shot_ids=["s002", "s003", "s004"])

    # Invariant: no 3 consecutive BROLL shots may exist after concurrent smart cutaway rescue.
    max_broll_run = 0
    cur_run = 0
    for s in manifest.shots[:4]:
        if s.type is ShotType.BROLL:
            cur_run += 1
            max_broll_run = max(max_broll_run, cur_run)
        else:
            cur_run = 0
    assert max_broll_run <= 2
    assert active_leases == 0
    # Recursive cutaway still generation reused each worker's client (never exceeded workers-1).
    assert peak_leases <= 2


def test_sequential_and_single_pending_shot_never_lease_extra_clients(planned_six, sample_png):
    """max_concurrency=1 or a wave with only 1 pending shot never calls comfy_provider.lease."""
    project, manifest = planned_six

    class ForbiddenProvider:
        @contextmanager
        def lease(self, proj) -> Iterator[Any]:
            raise AssertionError("Extra lease must not be requested")
            yield  # pragma: no cover

    # Case 1: max_concurrency=1 with multiple pending shots.
    comfy = _ConcurrentStubComfy("pod0", sample_png)
    runner = _make_runner(
        project,
        manifest,
        comfy,
        _StrictSerialGate(),
        _StrictSerialGate(),
        max_concurrency=1,
        comfy_provider=ForbiddenProvider(),
    )
    runner.run([AssetKind.STILL], shot_ids=["s001", "s002", "s003", "s004", "s005"])
    assert comfy.runs == 5

    # Case 2: max_concurrency=4, but 5 of 6 shots are already PASSED (only s006 is PENDING).
    runner_resume = _make_runner(
        project,
        manifest,
        comfy,
        _StrictSerialGate(),
        _StrictSerialGate(),
        max_concurrency=4,
        comfy_provider=ForbiddenProvider(),
    )
    runner_resume.run([AssetKind.STILL])
    assert comfy.runs == 6
    assert all(s.still.status is AssetStatus.PASSED for s in manifest.shots)


def test_static_provider_shares_primary_client_instead_of_leasing_per_shot(planned_six, sample_png):
    """Leasing fresh clients to the same server would redo the VRAM floor check (and /free)
    under another worker's running job; static endpoints share the primary client instead."""
    project, manifest = planned_six

    class NoLeaseStaticProvider(StaticComfyProvider):
        def lease(self, proj):  # type: ignore[override]
            raise AssertionError("static provider must not lease extra per-shot clients")

    # Hold runs until two overlap so the peak does not depend on thread start-up timing.
    comfy = _ConcurrentStubComfy(
        "pod0", sample_png, barrier=threading.Barrier(2, timeout=5.0), delay=0.02
    )
    runner = _make_runner(
        project,
        manifest,
        comfy,
        _StrictSerialGate(),
        _StrictSerialGate(),
        max_concurrency=4,
        comfy_provider=NoLeaseStaticProvider(),
    )
    runner.run([AssetKind.STILL])
    assert all(s.still.status is AssetStatus.PASSED for s in manifest.shots)
    assert comfy.runs == len(manifest.shots)
    assert comfy.peak_active > 1  # still concurrent, just over one shared client


def test_concurrency_validation_and_api_generate_integration(planned_six, sample_png, monkeypatch):
    """Config/API validate max_concurrency bounds and api.generate wires parallel workers."""
    import sys

    project, manifest = planned_six
    assert ComfyConfig().max_concurrency == 2
    with pytest.raises(ValidationError):
        ComfyConfig(max_concurrency=0)
    with pytest.raises(ValidationError):
        ComfyConfig(max_concurrency=65)
    with pytest.raises(ConfigError):
        _make_runner(
            project,
            manifest,
            _ConcurrentStubComfy("c", sample_png),
            _StrictSerialGate(),
            _StrictSerialGate(),
            max_concurrency=True,  # type: ignore[arg-type]
        )

    monkeypatch.setitem(sys.modules, "mediapipe", None)
    project.config.llm.enabled = False
    project.config.qc.on_missing_dependency = "skip"
    project.save_manifest(manifest)

    barrier = threading.Barrier(3, timeout=5.0)
    barrier_done = threading.Event()
    leased = 0
    lock = threading.Lock()

    class ServerlessProvider:
        @contextmanager
        def lease(self, proj) -> Iterator[Any]:
            nonlocal leased
            with lock:
                leased += 1
            yield _ConcurrentStubComfy(
                f"worker-{leased}",
                sample_png,
                barrier=barrier,
                barrier_done=barrier_done,
                delay=0.01,
            )

    with pytest.raises(ConfigError):
        api.generate(
            project,
            [AssetKind.STILL],
            skip_preflight=True,
            comfy_provider=ServerlessProvider(),
            max_concurrency=0,
        )

    result = api.generate(
        project,
        [AssetKind.STILL],
        skip_preflight=True,
        comfy_provider=ServerlessProvider(),
        max_concurrency=3,
    )
    assert all(s.still.status is AssetStatus.PASSED for s in result.manifest.shots)
    assert leased >= 3  # 1 primary lease in api.generate + >=2 concurrent worker leases


def test_shared_comfy_client_vram_floor_check_runs_once_under_concurrency(tmp_path, sample_png):
    """ComfyClient._vram_lock serializes initial VRAM check (including /free retry) cleanly."""
    stats_calls = 0
    free_calls = 0
    lock = threading.Lock()
    fake = FakeComfy(png=sample_png)
    base_handler = fake._handle

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal stats_calls, free_calls
        if request.url.path == "/system_stats":
            with lock:
                stats_calls += 1
                # First probe is below floor so check_vram_floor() re-entrantly calls free_memory().
                vram_gb = 4 if stats_calls == 1 else 24
            time.sleep(0.01)
            return httpx.Response(200, json={"devices": [{"vram_free": vram_gb * 1024**3}]})
        if request.url.path == "/free":
            with lock:
                free_calls += 1
            return httpx.Response(200, json={})
        return base_handler(request)

    cfg = ComfyConfig(base_url="http://comfy.test", min_free_vram_gb=12.0, poll_interval=0.0)
    client = ComfyClient(cfg, transport=httpx.MockTransport(handler), sleep=lambda _: None)
    spec = OutputSpec(node="9", extensions=[".png"])
    graph = {
        "1": {"inputs": {"text": "hi"}},
        "2": {"inputs": {"seed": 1, "length": 0}},
        "9": {"inputs": {}},
    }

    start_barrier = threading.Barrier(4, timeout=5.0)

    def run_one(idx: int) -> Path:
        start_barrier.wait()
        return client.run(graph, spec, tmp_path / f"out_{idx}.png")

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(run_one, range(4)))

    assert len(paths) == 4 and all(p.is_file() for p in paths)
    # One initial low probe + one post-/free settle probe across all 4 concurrent callers.
    assert free_calls == 1
    assert stats_calls == 2
    client.close()


def test_non_weakrefable_clients_avoid_aba_upload_cache_collision(tmp_path: Path) -> None:
    """Freshly leased slotted clients must not inherit uploads from GC'd clients at reused ids."""
    import gc
    import weakref
    from dataclasses import dataclass

    from mvdirector.generation.runner import _UploadTable

    @dataclass(slots=True)
    class _SlottedClient:
        pod_name: str
        uploaded: list[str]

        def upload(self, path: Path) -> str:
            self.uploaded.append(path.name)
            return f"{self.pod_name}/{path.name}"

    runner = ShotRunner.__new__(ShotRunner)
    runner._comfy = object()  # type: ignore[assignment]
    runner._primary_upload_table = _UploadTable()
    runner._upload_tables = weakref.WeakKeyDictionary()
    runner._unweakref_upload_tables = {}
    runner._upload_lock = threading.Lock()
    runner._cache = None
    runner._file_hashes = {}

    asset = tmp_path / "ref.png"
    asset.write_bytes(b"png")

    for i in range(40):
        client = _SlottedClient(f"pod-{i}", [])
        remote = runner._upload(asset, client=client)  # type: ignore[arg-type]
        assert client.uploaded == ["ref.png"]
        assert remote == f"pod-{i}/ref.png"
        del client
        gc.collect()


@pytest.mark.parametrize("shot_count", [1, 3])
def test_policy_prepare_refunds_budget_on_error_and_has_no_global_qc_lock(
    planned_six, sample_png, shot_count: int
) -> None:
    """RetryPolicy.prepare runs without a global _qc_lock and refunds RunBudget on error."""
    from mvdirector.generation.runner import load_templates
    from mvdirector.models import ReferenceSet

    proj, manifest = planned_six
    ref_file = proj.path("assets/reference/base_front.png")
    ref_file.parent.mkdir(parents=True, exist_ok=True)
    ref_file.write_bytes(sample_png)
    manifest.character.references["base"] = ReferenceSet(
        sheet="assets/reference/base_front.png",
        panels={"front": "assets/reference/base_front.png"},
    )

    class _ExplodingPolicy(RetryPolicy):
        def prepare(self, shot, kind, *, can_repair: bool = False):  # type: ignore[override]
            raise RuntimeError("boom during prepare")

    fake = FakeComfy(png=sample_png)
    budget = RunBudget(limit=5)
    with ComfyClient(
        ComfyConfig(base_url="http://comfy.test", poll_interval=0.0),
        transport=httpx.MockTransport(fake._handle),
        sleep=lambda _: None,
    ) as comfy:
        runner = ShotRunner(
            project=proj,
            manifest=manifest,
            comfy=comfy,
            gates=QualityGates(image=None, video=None, face_analyzer=None),  # type: ignore[arg-type]
            policy=_ExplodingPolicy(proj.config.retry, proj.config.seed, llm=None),
            templates=load_templates(proj, ["t2i", "still", "i2v", "lipsync"]),
            budget=budget,
            max_concurrency=2,
        )
        assert not hasattr(runner, "_qc_lock")
        with pytest.raises(RuntimeError, match="boom during prepare"):
            runner.run([AssetKind.STILL], shot_ids=[s.id for s in manifest.shots[:shot_count]])

    assert budget.used == 0


def test_pipelined_gpu_dispatch_does_not_idle_during_slow_qc(planned_six, sample_png) -> None:
    """GPU workers immediately start the next shots while earlier shots are still in QC."""
    project, manifest = planned_six
    first_two_in_qc = threading.Event()
    release_qc = threading.Event()
    qc_lock = threading.Lock()
    qc_started: list[str] = []
    gpu_completed: list[str] = []
    gpu_lock = threading.Lock()

    class _PipelinedComfy(_ConcurrentStubComfy):
        def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
            result = super().run(graph, output, destination)
            shot_id = destination.name.split("_")[0]
            with gpu_lock:
                gpu_completed.append(shot_id)
                # As soon as 4 GPU renders have finished while QC is still blocked on the first
                # 2 shots, we have proved GPU workers did not wait for QC; release QC now!
                if len(gpu_completed) >= 4:
                    release_qc.set()
            return result

    class _BlockingGate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            shot = args[1]
            with qc_lock:
                qc_started.append(shot.id)
                if len(qc_started) >= 2:
                    first_two_in_qc.set()
            assert release_qc.wait(timeout=5.0), "GPU workers stalled waiting for slow QC"
            return QCReport(passed=True, score=0.95)

    comfy = _PipelinedComfy("serverless", sample_png, delay=0.01)
    runner = _make_runner(
        project,
        manifest,
        comfy,
        _BlockingGate(),
        _TrackingGate(),
        max_concurrency=2,
    )
    runner.run([AssetKind.STILL], shot_ids=["s001", "s002", "s003", "s004"])

    assert first_two_in_qc.is_set()
    assert release_qc.is_set()
    assert len(gpu_completed) == 4
    assert all(
        manifest.shot(sid).still.status is AssetStatus.PASSED
        for sid in ("s001", "s002", "s003", "s004")
    )


def test_pipelined_qc_runs_in_parallel_and_requeues_retries(planned_six, sample_png) -> None:
    """Failed QC attempts re-queue back to GPU while other shots keep rendering and QCing."""
    project, manifest = planned_six
    qc_barrier = threading.Barrier(2, timeout=5.0)
    gate = _TrackingGate(
        barrier=qc_barrier,
        delay=0.02,
        fail_attempts_by_shot={"s001": 1, "s002": 1},
    )
    comfy = _ConcurrentStubComfy("serverless", sample_png, delay=0.01)
    runner = _make_runner(
        project,
        manifest,
        comfy,
        gate,
        _TrackingGate(),
        max_concurrency=2,
    )
    runner.run([AssetKind.STILL], shot_ids=["s001", "s002", "s003", "s004"])

    assert gate.peak_active >= 2
    assert comfy.runs == 6  # 4 initial + 2 retries
    assert manifest.total_generations == 6
    assert len(manifest.shot("s001").still.attempts) == 2
    assert len(manifest.shot("s002").still.attempts) == 2
    assert all(
        manifest.shot(sid).still.status is AssetStatus.PASSED
        for sid in ("s001", "s002", "s003", "s004")
    )


@needs_ffmpeg
def test_dag_ready_queue_eliminates_wave_tail_stalls(planned_six, sample_png, sample_mp4) -> None:
    """CONTINUE child s002 starts right after s001 finishes even while s003 is still running."""
    project, manifest = planned_six
    # s001 (CUT) -> s002 (CONTINUE), s003 (CUT) -> s004 (CONTINUE)
    manifest.shots[0].continuity = ContinuityMode.CUT
    manifest.shots[1].continuity = ContinuityMode.CONTINUE
    manifest.shots[2].continuity = ContinuityMode.CUT
    manifest.shots[3].continuity = ContinuityMode.CONTINUE

    release_s003 = threading.Event()
    s002_finished_before_s003 = False

    class _SlowS003Comfy(_ConcurrentStubComfy):
        def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
            nonlocal s002_finished_before_s003
            shot_id = destination.name.split("_")[0]
            is_video = ".mp4" in output.extensions
            if is_video and shot_id == "s003":
                # Block s003 video until s002 has ALREADY finished its video.
                # A wave barrier would deadlock here!
                assert release_s003.wait(timeout=5.0), "Wave barrier stalled s002 behind s003"
            result = super().run(graph, output, destination)
            if is_video and shot_id == "s002":
                s002_finished_before_s003 = not release_s003.is_set()
                release_s003.set()
            return result

    comfy = _SlowS003Comfy("serverless", sample_png, sample_mp4, delay=0.01)
    runner = _make_runner(
        project,
        manifest,
        comfy,
        _TrackingGate(delay=0.005),
        _TrackingGate(delay=0.005),
        max_concurrency=3,
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s001", "s002", "s003", "s004"])

    assert s002_finished_before_s003
    for sid in ("s001", "s002", "s003", "s004"):
        assert manifest.shot(sid).still.status is AssetStatus.PASSED
        assert manifest.shot(sid).video.status is AssetStatus.PASSED


@needs_ffmpeg
def test_continue_fallback_still_when_predecessor_video_fails_in_parallel_dag(
    planned_six, sample_png, sample_mp4
) -> None:
    """When s001 video fails completely, CONTINUE child s002 gets a fallback still + video."""
    project, manifest = planned_six
    manifest.shots[0].continuity = ContinuityMode.CUT
    manifest.shots[0].video.attempts_allowed = 2
    manifest.shots[1].continuity = ContinuityMode.CONTINUE
    manifest.shots[2].continuity = ContinuityMode.CUT
    err_counter = 0

    class _FailS001VideoComfy(_ConcurrentStubComfy):
        def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
            nonlocal err_counter
            shot_id = destination.name.split("_")[0]
            is_video = ".mp4" in output.extensions
            if is_video and shot_id == "s001":
                err_counter += 1
                raise ComfyJobError(f"s001 video broken attempt {err_counter}")
            return super().run(graph, output, destination)

    comfy = _FailS001VideoComfy("serverless", sample_png, sample_mp4, delay=0.005)
    runner = _make_runner(
        project,
        manifest,
        comfy,
        _TrackingGate(delay=0.005),
        _TrackingGate(delay=0.005),
        max_concurrency=2,
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s001", "s002", "s003"])

    assert manifest.shot("s001").still.status is AssetStatus.PASSED
    assert manifest.shot("s001").video.selected is None
    assert manifest.shot("s002").still.status is AssetStatus.PASSED
    assert manifest.shot("s002").video.status is AssetStatus.PASSED
    assert manifest.shot("s003").video.status is AssetStatus.PASSED


def test_pipelined_skin_fix_respects_concurrency_and_adopts_refinement(
    planned_six, sample_png
) -> None:
    """Pipelined skin_fix schedules through GPU + QC pools without exceeding max_concurrency."""
    project, manifest = planned_six
    project.config.skin_fix.enabled = True
    still_wf = project.path(
        Path(project.config.comfy.workflows_dir) / project.config.comfy.workflows["still"]
    )
    skin_wf = still_wf.with_name("skin_fix.bindings.json")
    skin_wf.write_text(still_wf.read_text("utf-8"), encoding="utf-8")
    # Ensure skin_fix bindings accept "image"
    import json

    bindings = json.loads(skin_wf.read_text("utf-8"))
    bindings.setdefault("inputs", {})["image"] = [{"node": "3", "field": "image"}]
    skin_wf.write_text(json.dumps(bindings), encoding="utf-8")
    project.config.comfy.workflows["skin_fix"] = skin_wf.name

    for shot in manifest.shots[:4]:
        shot.type = ShotType.LIPSYNC

    comfy = _ConcurrentStubComfy("serverless", sample_png, delay=0.01)
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v", "skin_fix"])
    gates = QualityGates(
        image=_TrackingGate(delay=0.01),
        video=_TrackingGate(delay=0.01),
        face_analyzer=None,
    )
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)
    runner = ShotRunner(
        project,
        manifest,
        comfy,
        gates,
        policy,
        templates,
        RunBudget(50),
        max_concurrency=2,
    )
    runner.run([AssetKind.STILL], shot_ids=["s001", "s002", "s003", "s004"])

    assert comfy.peak_active <= 2
    assert comfy.runs == 8  # 4 stills + 4 skin_fix passes
    for sid in ("s001", "s002", "s003", "s004"):
        shot = manifest.shot(sid)
        assert shot.still.status is AssetStatus.PASSED
        assert shot.still.selected is not None
        assert shot.still.selected.params.get("skin_fix") is True


def test_llm_backends_and_retry_policy_are_thread_safe(planned_six) -> None:
    """OpenAIChat, OllamaChat, telemetry hooks, and RetryPolicy handle concurrent calls safely."""
    from concurrent.futures import ThreadPoolExecutor

    from pydantic import BaseModel

    from mvdirector.errors import LLMUnavailableError
    from mvdirector.llm.base import text_block
    from mvdirector.llm.http import HttpJSON
    from mvdirector.llm.ollama_backend import OllamaChat
    from mvdirector.llm.openai_backend import OpenAIChat

    class _Reply(BaseModel):
        ok: bool

    openai_calls = 0
    openai_lock = threading.Lock()

    def openai_handler(request: httpx.Request) -> httpx.Response:
        nonlocal openai_calls
        import json

        body = json.loads(request.content.decode())
        with openai_lock:
            openai_calls += 1
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "response_format unsupported"}})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}]},
        )

    telemetry_count = 0
    telemetry_overlap = False
    telemetry_active = 0
    t_lock = threading.Lock()

    def on_call(_t: Any) -> None:
        nonlocal telemetry_count, telemetry_overlap, telemetry_active
        with t_lock:
            telemetry_active += 1
            if telemetry_active > 1:
                telemetry_overlap = True
            telemetry_count += 1
        try:
            time.sleep(0.005)
        finally:
            with t_lock:
                telemetry_active -= 1

    oai_http = HttpJSON(
        headers={}, timeout=5.0, transport=httpx.MockTransport(openai_handler), sleep=lambda _: None
    )
    oai = OpenAIChat(
        provider="Test",
        model="m",
        max_tokens=100,
        base_url="http://llm.test",
        http=oai_http,
        json_mode="object",
        token_param="max_tokens",
        key_hint="",
    )
    oai.set_telemetry_hook(on_call)

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content.decode())
        if "think" in body:
            return httpx.Response(400, json={"error": "think parameter unsupported"})
        if "format" in body:
            return httpx.Response(400, json={"error": "format option unsupported"})
        return httpx.Response(
            200, json={"message": {"content": '{"ok": true}'}, "done_reason": "stop"}
        )

    ol_http = HttpJSON(
        headers={}, timeout=5.0, transport=httpx.MockTransport(ollama_handler), sleep=lambda _: None
    )
    ol = OllamaChat(
        model="m", max_tokens=100, base_url="http://ollama.test", http=ol_http, json_mode="object"
    )

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            oai_results = list(
                pool.map(
                    lambda _: oai.complete_json(
                        system="s", content=[text_block("hi")], schema=_Reply
                    ),
                    range(6),
                )
            )
            ol_results = list(
                pool.map(
                    lambda _: ol.complete_json(
                        system="s", content=[text_block("hi")], schema=_Reply
                    ),
                    range(6),
                )
            )
        assert all(r.ok for r in oai_results)
        assert all(r.ok for r in ol_results)
        assert telemetry_count == 6
        assert not telemetry_overlap
    finally:
        oai.close()
        ol.close()

    # RetryPolicy safely disables unavailable LLM across concurrent _propose_retry_action calls.
    project, manifest = planned_six

    class _DownLLM:
        def complete_json(self, *, system: str, content: Any, schema: Any) -> Any:
            time.sleep(0.01)
            raise LLMUnavailableError("offline")

    policy = RetryPolicy(project.config.retry, project.config.seed, llm=_DownLLM())
    with ThreadPoolExecutor(max_workers=4) as pool:
        actions = list(
            pool.map(
                lambda s: policy._propose_retry_action(s, AssetKind.STILL, s.still),
                manifest.shots[:4],
            )
        )
    assert len(actions) == 4 and all(a is not None for a in actions)
    assert policy._llm is None


def test_native_qc_backends_serialize_native_calls_under_concurrency(
    tmp_path: Path, sample_png: bytes
) -> None:
    """MediaPipeFaceAnalyzer, IdentityReference, and StableSyncNetScorer guard native calls."""
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    from mvdirector.qc.faces import Face, IdentityReference, MediaPipeFaceAnalyzer
    from mvdirector.qc.syncnet import StableSyncNetScorer

    # 1. IdentityReference computes embedding once across concurrent callers.
    ref_path = tmp_path / "ref.png"
    ref_path.write_bytes(sample_png)
    ref_calls = 0
    ref_lock = threading.Lock()

    class _CountingFaces:
        def faces(self, image: np.ndarray) -> list[Face]:
            nonlocal ref_calls
            with ref_lock:
                ref_calls += 1
            time.sleep(0.01)
            return [Face(height_fraction=0.3, embedding=np.array([1.0, 0.0], dtype=np.float64))]

    identity = IdentityReference(_CountingFaces(), [ref_path])
    with ThreadPoolExecutor(max_workers=4) as pool:
        embeds = list(pool.map(lambda _: identity.embedding, range(4)))
    assert ref_calls == 1
    assert all(np.allclose(e, embeds[0]) for e in embeds)

    # 2. MediaPipeFaceAnalyzer serializes calls into its native detector.
    detect_active = 0
    detect_overlap = False
    d_lock = threading.Lock()

    class _FakeDetector:
        def detect(self, _img: Any) -> Any:
            nonlocal detect_active, detect_overlap
            with d_lock:
                detect_active += 1
                if detect_active > 1:
                    detect_overlap = True
            try:
                time.sleep(0.01)
                return type("Res", (), {"detections": []})()
            finally:
                with d_lock:
                    detect_active -= 1

        def close(self) -> None:
            pass

    class _FakeMP:
        class ImageFormat:
            SRGB = 1

        @staticmethod
        def Image(image_format: Any, data: Any) -> Any:
            return data

    mp_analyzer = MediaPipeFaceAnalyzer.__new__(MediaPipeFaceAnalyzer)
    mp_analyzer._mp = _FakeMP
    mp_analyzer._detector = _FakeDetector()
    mp_analyzer._closed = False
    mp_analyzer._lock = threading.Lock()

    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: mp_analyzer.faces(rgb), range(6)))
    assert not detect_overlap

    # 3. StableSyncNetScorer serializes PyTorch forward passes cleanly.
    fwd_active = 0
    fwd_overlap = False
    f_lock = threading.Lock()

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def to(self, *_args: Any, **_kwargs: Any) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeTorch:
        float32 = "float32"

        @staticmethod
        def no_grad() -> Any:
            from contextlib import nullcontext

            return nullcontext()

        @staticmethod
        def from_numpy(arr: np.ndarray) -> _FakeTensor:
            return _FakeTensor(arr)

    class _FakeModel:
        def encode_audio(self, batch: _FakeTensor) -> _FakeTensor:
            nonlocal fwd_active, fwd_overlap
            with f_lock:
                fwd_active += 1
                if fwd_active > 1:
                    fwd_overlap = True
            try:
                time.sleep(0.01)
                return _FakeTensor(np.ones((len(batch._arr), 4), dtype=np.float32))
            finally:
                with f_lock:
                    fwd_active -= 1

    scorer = StableSyncNetScorer.__new__(StableSyncNetScorer)
    scorer._batch_size = 4
    scorer._closed = False
    scorer._lock = threading.Lock()
    scorer._owns_faces = False
    scorer._faces = _CountingFaces()
    scorer._encoder = None
    scorer._torch = _FakeTorch
    scorer._device = "cpu"
    scorer._model = _FakeModel()

    audio_win = np.zeros((4, 1, 80, 52), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: scorer._encode_audio(audio_win), range(6)))
    assert not fwd_overlap


def test_skin_fix_abort_preserves_already_passed_initial_still(planned_six, sample_png) -> None:
    """BudgetExceeded firing while skin_fix is queued must not discard paid passing stills."""
    import json

    project, manifest = planned_six
    project.config.skin_fix.enabled = True
    still_wf = project.path(
        Path(project.config.comfy.workflows_dir) / project.config.comfy.workflows["still"]
    )
    skin_wf = still_wf.with_name("skin_fix.bindings.json")
    bindings = json.loads(still_wf.read_text("utf-8"))
    bindings.setdefault("inputs", {})["image"] = [{"node": "3", "field": "image"}]
    skin_wf.write_text(json.dumps(bindings), encoding="utf-8")
    project.config.comfy.workflows["skin_fix"] = skin_wf.name
    for shot in manifest.shots:
        shot.type = ShotType.LIPSYNC

    comfy = _ConcurrentStubComfy("serverless", sample_png, delay=0.02)
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v", "skin_fix"])
    budget = RunBudget(2)
    runner = ShotRunner(
        project,
        manifest,
        comfy,
        QualityGates(
            image=_TrackingGate(delay=0.01),
            video=_TrackingGate(delay=0.01),
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        budget,
        max_concurrency=4,
    )
    with pytest.raises(BudgetExceeded):
        runner.run([AssetKind.STILL])

    saved = project.load_manifest()
    passed = [s for s in saved.shots if s.still.status is AssetStatus.PASSED]
    assert budget.used == 2
    assert len(passed) == 2
    assert saved.total_generations == 2
    assert not list(project.path("assets/stills").glob(".*_skinfix.*"))


def test_cutaway_rescue_rollback_restores_shot_on_failed_rescue_still(
    planned_six, sample_png, sample_mp4
) -> None:
    """When rescue cutaway stills fail under concurrency, shots roll back and keep their video."""
    project, manifest = planned_six
    project.config.retry.smart_cutaway_rescue = True
    project.config.retry.smart_cutaway_max_correlation = 0.25
    for shot in manifest.shots[:4]:
        shot.type = ShotType.LIPSYNC
        shot.still.attempts_allowed = 2
        shot.video.attempts_allowed = 2

    comfy = _ConcurrentStubComfy("serverless", sample_png, sample_mp4, delay=0.005)
    runner_stills = _make_runner(
        project,
        manifest,
        comfy,
        _TrackingGate(delay=0.005),
        _TrackingGate(delay=0.005),
        max_concurrency=4,
    )
    runner_stills.run([AssetKind.STILL], shot_ids=["s001", "s002", "s003", "s004"])

    runner_vid = _make_runner(
        project,
        manifest,
        comfy,
        _TrackingGate(pass_all=False, delay=0.005),
        _TrackingGate(pass_all=True, correlation=0.05, delay=0.005),
        max_concurrency=4,
    )
    runner_vid.run([AssetKind.VIDEO], shot_ids=["s001", "s002", "s003", "s004"])

    for sid in ("s001", "s002", "s003", "s004"):
        shot = manifest.shot(sid)
        assert shot.type is ShotType.LIPSYNC
        assert shot.still.status is AssetStatus.PASSED
        assert shot.video.status is AssetStatus.PASSED


@needs_ffmpeg
def test_continue_fallback_passes_never_retry_same_error_root_twice(
    planned_six, sample_png, sample_mp4
) -> None:
    """A CONTINUE fallback root that stopped on same-error-twice is not re-attempted in pass 2."""
    project, manifest = planned_six
    # Two independent CONTINUE chains whose predecessors both exhaust video with no clip:
    # s001 -> s002 (fallback still succeeds) and s003 -> s004 (same error twice on still).
    manifest.shots[0].continuity = ContinuityMode.CUT
    manifest.shots[0].video.attempts_allowed = 1
    manifest.shots[1].continuity = ContinuityMode.CONTINUE
    manifest.shots[2].continuity = ContinuityMode.CUT
    manifest.shots[2].video.attempts_allowed = 1
    manifest.shots[3].continuity = ContinuityMode.CONTINUE

    s004_still_attempts = 0
    err_idx = 0
    lock = threading.Lock()

    class _MixedFallbackComfy(_ConcurrentStubComfy):
        def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
            nonlocal s004_still_attempts, err_idx
            shot_id = destination.name.split("_")[0]
            is_video = ".mp4" in output.extensions
            if is_video and shot_id in {"s001", "s003"}:
                with lock:
                    err_idx += 1
                    n = err_idx
                raise ComfyJobError(f"{shot_id} video failed #{n}")
            if not is_video and shot_id == "s004":
                with lock:
                    s004_still_attempts += 1
                raise ComfyJobError("persistent s004 still failure")
            return super().run(graph, output, destination)

    comfy = _MixedFallbackComfy("serverless", sample_png, sample_mp4, delay=0.005)
    runner = _make_runner(
        project,
        manifest,
        comfy,
        _TrackingGate(delay=0.005),
        _TrackingGate(delay=0.005),
        max_concurrency=2,
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s001", "s002", "s003", "s004"])

    assert manifest.shot("s002").still.status is AssetStatus.PASSED
    assert manifest.shot("s002").video.status is AssetStatus.PASSED
    # s004 stopped after 2 identical errors in fallback pass 1 and was never retried in pass 2.
    assert s004_still_attempts == 2


def test_parallel_runner_retries_transient_timeouts_and_network_errors(
    planned_six, sample_png, sample_mp4
) -> None:
    """Parallel ShotRunner continues past repeated transient errors up to attempts_allowed."""
    project, manifest = planned_six
    manifest.shots[0].continuity = ContinuityMode.CUT
    manifest.shots[0].still.attempts_allowed = 3
    manifest.shots[1].continuity = ContinuityMode.CUT
    manifest.shots[1].still.attempts_allowed = 3
    manifest.shots[2].continuity = ContinuityMode.CUT
    manifest.shots[2].still.attempts_allowed = 4

    counts: dict[str, int] = {}
    lock = threading.Lock()

    class _TransientParallelComfy(_ConcurrentStubComfy):
        def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
            shot_id = destination.name.split("_")[0]
            with lock:
                counts[shot_id] = counts.get(shot_id, 0) + 1
                attempt_num = counts[shot_id]
            if shot_id == "s001" and attempt_num <= 2:
                raise ComfyTimeoutError(1800.0, f"timeout-{attempt_num}")
            if shot_id == "s002":
                raise ComfyTimeoutError(1800.0, f"timeout-{attempt_num}")
            if shot_id == "s003":
                raise ComfyJobError("ComfyUI job failed: CUDA out of memory")
            return super().run(graph, output, destination)

    comfy = _TransientParallelComfy("serverless", sample_png, sample_mp4, delay=0.005)
    runner = _make_runner(
        project,
        manifest,
        comfy,
        _TrackingGate(delay=0.005),
        _TrackingGate(delay=0.005),
        max_concurrency=2,
    )
    runner.run([AssetKind.STILL], shot_ids=["s001", "s002", "s003"])

    # s001 recovered on attempt 3 after 2 timeouts.
    assert manifest.shot("s001").still.status is AssetStatus.PASSED
    assert len(manifest.shot("s001").still.attempts) == 3
    # s002 exhausts at the separate infra retry cap (1 initial + _MAX_INFRA_RETRIES_PER_SHOT = 4).
    assert manifest.shot("s002").still.status is AssetStatus.EXHAUSTED
    assert len(manifest.shot("s002").still.attempts) == 4
    # s003 hit a genuine deterministic error twice and stopped early as PENDING.
    assert manifest.shot("s003").still.status is AssetStatus.PENDING
    assert len(manifest.shot("s003").still.attempts) == 2


def test_parallel_runner_propagates_contextvars_to_profile_provider_and_qc_llm(
    planned_six, sample_png, sample_mp4
) -> None:
    """Caller ContextVars propagate cleanly into mvd-gpu (lease_for_profile) and mvd-qc (qc_llm)."""
    scope_var: contextvars.ContextVar[str] = contextvars.ContextVar(
        "test_parallel_runner_scope", default="unset"
    )
    project, manifest = planned_six
    project.config.qc.vision_blind_observer = False
    write_workflows(project.path("workflows"), {"skin_fix": ".png"})
    project.config.comfy.workflows["skin_fix"] = "skin_fix.bindings.json"
    project.config.skin_fix.enabled = True
    project.config.skin_fix.strength_by_framing = {
        "wide": 0.3,
        "medium": 0.3,
        "medium_close": 0.3,
        "close_up": 0.3,
    }
    for shot in manifest.shots:
        shot.continuity = ContinuityMode.CUT
        shot.still.attempts_allowed = 2

    lock = threading.Lock()
    lease_events: list[tuple[str, str, str, str]] = []
    qc_llm_events: list[tuple[str, str]] = []

    class _ContextRecordingComfy(_ConcurrentStubComfy):
        def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
            # Simulate a stray mutation inside a GPU worker without resetting it; QC workers and
            # the caller must stay isolated from per-worker mutations.
            scope_var.set("mutated-in-gpu")
            return super().run(graph, output, destination)

    class _ContextTrackingProfileProvider(ProfileAwareComfyProvider):
        def __init__(self) -> None:
            self._comfy = _ContextRecordingComfy("profile-pod", sample_png, sample_mp4, delay=0.01)

        @contextmanager
        def lease(self, proj: Any) -> Iterator[Any]:
            with lock:
                lease_events.append(("lease", scope_var.get(), threading.current_thread().name, ""))
            yield self._comfy

        @contextmanager
        def lease_for_profile(
            self, proj: Any, *, profile_id: str, vram_class: str
        ) -> Iterator[Any]:
            with lock:
                lease_events.append(
                    (
                        "lease_for_profile:enter",
                        scope_var.get(),
                        threading.current_thread().name,
                        profile_id,
                    )
                )
            try:
                yield self._comfy
            finally:
                with lock:
                    lease_events.append(
                        (
                            "lease_for_profile:exit",
                            scope_var.get(),
                            threading.current_thread().name,
                            profile_id,
                        )
                    )

    class _ContextTrackingQCLLM:
        def complete_json(
            self,
            *,
            system: str,
            content: list[Any],
            schema: type[Any],
        ) -> Any:
            with lock:
                qc_llm_events.append((scope_var.get(), threading.current_thread().name))
            return VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)

    provider = _ContextTrackingProfileProvider()
    qc_llm = _ContextTrackingQCLLM()
    vision = VisionJudge(qc_llm, blind_observer=False)  # type: ignore[arg-type]
    gates = QualityGates(
        image=ImageQC(
            project.config.qc,
            project.config.video,
            None,
            vision,
            opening_seconds=project.config.planning.opening_seconds,
        ),
        video=VideoQC(
            project.config.qc,
            project.config.video,
            None,
            None,
            vision,
            opening_seconds=project.config.planning.opening_seconds,
        ),
        face_analyzer=None,
        vision_enabled=True,
    )
    templates = load_templates(project, ["t2i", "still", "skin_fix", "lipsync", "i2v"])
    router = ProfileRouter.from_templates(templates, project.config)

    token = scope_var.set("job-scope-alpha")
    try:
        runner = ShotRunner(
            project,
            manifest,
            _ConcurrentStubComfy("unused", sample_png, sample_mp4),  # type: ignore[arg-type]
            gates,
            RetryPolicy(project.config.retry, project.config.seed, llm=None),
            templates,
            RunBudget(30),
            max_concurrency=3,
            comfy_provider=provider,
            router=router,
        )
        runner.run([AssetKind.STILL], shot_ids=["s001", "s002", "s003", "s004"])
    finally:
        assert scope_var.get() == "job-scope-alpha"
        scope_var.reset(token)

    assert all(
        manifest.shot(sid).still.status is AssetStatus.PASSED
        for sid in ("s001", "s002", "s003", "s004")
    )
    enter_events = [e for e in lease_events if e[0] == "lease_for_profile:enter"]
    assert len(enter_events) >= 4
    assert any(pid == "skin_fix" for _, _, _, pid in enter_events)
    assert any(tname.startswith("mvd-gpu") for _, _, tname, _ in enter_events)
    assert all(val == "job-scope-alpha" for _, val, _, _ in enter_events)
    # Every GPU item (including skin_fix and subsequent shots on reused GPU workers) and every QC
    # worker receives a fresh copy of the caller's context, isolated from per-item GPU mutations.
    assert len(qc_llm_events) >= 4
    assert any(tname.startswith("mvd-qc") for _, tname in qc_llm_events)
    assert all(val == "job-scope-alpha" for val, _ in qc_llm_events)

    # Negative boundary: when the ContextVar is unset (default), workers see the default value.
    lease_events.clear()
    qc_llm_events.clear()
    runner.run([AssetKind.STILL], shot_ids=["s005", "s006"])
    enter_unset = [e for e in lease_events if e[0] == "lease_for_profile:enter"]
    assert len(enter_unset) >= 2
    assert all(val == "unset" for _, val, _, _ in enter_unset)
    assert len(qc_llm_events) >= 2
    assert all(val == "unset" for val, _ in qc_llm_events)


def test_parallel_runner_propagates_contextvars_to_legacy_lease_and_retry(
    planned_six, sample_png, sample_mp4
) -> None:
    """Caller ContextVars propagate into legacy ComfyEndpointProvider.lease and QC/retry paths."""
    scope_var: contextvars.ContextVar[str] = contextvars.ContextVar(
        "test_legacy_runner_scope", default="unset"
    )
    project, manifest = planned_six
    project.config.qc.vision_blind_observer = False
    for shot in manifest.shots[:4]:
        shot.continuity = ContinuityMode.CUT
        shot.still.attempts_allowed = 2

    lock = threading.Lock()
    lease_observations: list[tuple[str, str]] = []
    qc_observations: list[tuple[str, str]] = []
    primary = _ConcurrentStubComfy("pod0", sample_png, sample_mp4, delay=0.02)
    extra = _ConcurrentStubComfy("pod1", sample_png, sample_mp4, delay=0.02)

    class _LegacyContextProvider:
        @contextmanager
        def lease(self, proj: Any) -> Iterator[Any]:
            with lock:
                lease_observations.append((scope_var.get(), threading.current_thread().name))
            yield extra

    class _FailOnceQCLLM:
        def __init__(self) -> None:
            self._failed_once = False

        def complete_json(
            self,
            *,
            system: str,
            content: list[Any],
            schema: type[Any],
        ) -> Any:
            with lock:
                qc_observations.append((scope_var.get(), threading.current_thread().name))
                should_fail = not self._failed_once
                if should_fail:
                    self._failed_once = True
            if should_fail:
                return VisionVerdict(
                    spec_match=0.4,
                    artifact_free=0.4,
                    character_match=0.4,
                    issues=["lighting needs adjustment"],
                    fix="brighten subject lighting",
                )
            return VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)

    vision = VisionJudge(_FailOnceQCLLM(), blind_observer=False)  # type: ignore[arg-type]
    gates = QualityGates(
        image=ImageQC(
            project.config.qc,
            project.config.video,
            None,
            vision,
            opening_seconds=project.config.planning.opening_seconds,
        ),
        video=_TrackingGate(),  # type: ignore[arg-type]
        face_analyzer=None,
        vision_enabled=True,
    )
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    runner = ShotRunner(
        project,
        manifest,
        primary,  # type: ignore[arg-type]
        gates,
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(20),
        max_concurrency=3,
        comfy_provider=_LegacyContextProvider(),
    )

    token = scope_var.set("job-scope-legacy")
    try:
        runner.run([AssetKind.STILL], shot_ids=["s001", "s002", "s003", "s004"])
    finally:
        scope_var.reset(token)

    assert all(
        manifest.shot(sid).still.status is AssetStatus.PASSED
        for sid in ("s001", "s002", "s003", "s004")
    )
    assert len(lease_observations) >= 1
    assert any(tname.startswith("mvd-gpu") for _, tname in lease_observations)
    assert all(val == "job-scope-legacy" for val, _ in lease_observations)
    # At least 5 QC evaluations (4 shots + 1 retry) all observed the caller ContextVar on mvd-qc.
    assert len(qc_observations) >= 5
    assert any(tname.startswith("mvd-qc") for _, tname in qc_observations)
    assert all(val == "job-scope-legacy" for val, _ in qc_observations)


def test_sibling_generation_pools_propagate_contextvars(planned_six) -> None:
    """candidates and plates worker pools inherit caller ContextVars cleanly."""
    from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
    from mvdirector.generation import candidates, plates

    project, _ = planned_six
    scope_var: contextvars.ContextVar[str] = contextvars.ContextVar(
        "test_sibling_pool_scope", default="unset"
    )
    cand_obs: list[str] = []
    plate_obs: list[str] = []

    graph = {
        "1": {"class_type": "DummyPrompt", "inputs": {"text": ""}},
        "2": {"class_type": "DummySampler", "inputs": {"seed": 1}},
        "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
    }
    tpl = WorkflowTemplate(
        "t2i",
        WorkflowBindings(
            workflow="t2i.json",
            inputs={
                "positive_prompt": [{"node": "1", "field": "text"}],
                "seed": [{"node": "2", "field": "seed"}],
            },
            required=["positive_prompt"],
        ),
        graph,
    )

    class _CtxClient:
        def run(self, _graph: dict[str, Any], _output: OutputSpec, dest: Path) -> Path:
            cand_obs.append(scope_var.get())
            scope_var.set("mutated-in-cand")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"png")
            return dest

    token = scope_var.set("req-sibling-ctx")
    try:
        candidates.render_candidate_batch(
            _CtxClient(),  # type: ignore[arg-type]
            tpl,
            {"positive_prompt": "x"},
            base_seed=1,
            count=2,
            folder=project.path("assets/reference"),
            prefix="ctx",
            label="ctx",
            max_concurrency=2,
        )
        plates._run_parallel_scene_wave(
            [1, 2],
            worker_fn=lambda item, _ic, _ce: (
                plate_obs.append(scope_var.get()),
                scope_var.set("mutated-in-plate"),
                item,
            )[-1],
            max_concurrency=2,
            cancel_event=None,
            cancel_message="cancelled",
            thread_prefix="mvd-ctx-plate",
        )
    finally:
        assert scope_var.get() == "req-sibling-ctx"
        scope_var.reset(token)

    assert cand_obs == ["req-sibling-ctx", "req-sibling-ctx"]
    assert plate_obs == ["req-sibling-ctx", "req-sibling-ctx"]


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_video_run_routes_blocked_still_restart_to_review_without_rendering(
    planned_six, sample_png, max_concurrency: int
) -> None:
    """End to end: a used-up still restart with no passing still goes to review, no video spend."""
    from mvdirector.models import Attempt, QCReport, RetryStrategy, ReviewReason
    from mvdirector.review.policy import review_reasons

    project, manifest = planned_six
    shot = manifest.shots[0]
    shot.still_restarts = 1
    shot.still.status = AssetStatus.PENDING
    shot.still.attempts_allowed = 2
    for n, score in ((1, 0.55), (2, 0.71)):
        rel = f"assets/stills/{shot.id}_restart_{n}.png"
        project.path(rel).parent.mkdir(parents=True, exist_ok=True)
        project.path(rel).write_bytes(sample_png)
        shot.still.attempts.append(
            Attempt(
                number=n,
                strategy=RetryStrategy.NEW_SEED,
                seed=n,
                prompt=shot.still_prompt,
                path=rel,
                qc=QCReport(passed=False, score=score, checks=[]),
            )
        )
    project.save_manifest(manifest)
    comfy = _ConcurrentStubComfy("pod0", sample_png)
    runner = _make_runner(
        project,
        manifest,
        comfy,
        _TrackingGate(),
        _TrackingGate(),
        max_concurrency=max_concurrency,
    )
    runner.run([AssetKind.VIDEO], shot_ids=[shot.id])

    assert comfy.runs == 0  # no GPU time on a still that never passed QC
    assert shot.still.status is AssetStatus.EXHAUSTED
    assert shot.still.selected_attempt == 2
    assert shot.video.status is AssetStatus.PENDING
    assert ReviewReason.EXHAUSTED in review_reasons(shot, manifest, project.config)
