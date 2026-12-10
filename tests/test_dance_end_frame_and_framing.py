# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for dance full-body framing guidance and auto 2-keyframe FLF2V end-frame generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mvdirector.api import init_project
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.errors import ComfyJobError
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetStatus,
    Attempt,
    AudioSlice,
    Framing,
    Manifest,
    QCReport,
    RetryStrategy,
    Shot,
    ShotType,
    VideoRole,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy


def _make_shot(
    *,
    shot_id: str = "s001",
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.WIDE,
    video_role: VideoRole | None = VideoRole.DANCE_SEQUENCE,
    still_prompt: str = "Performer executes a dynamic hip-hop step on a wet rooftop.",
    motion_prompt: str = "Performer pivots cleanly into a wide landing stance.",
    driving_video: str | None = None,
    end_frame_path: str | None = None,
    requires_first_last_frame: bool = False,
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        section="chorus",
        start=10.0,
        end=13.0,
        audio_slice=AudioSlice(path="audio/s001.wav", start=10.0, end=13.0, head_handle=0.0),
        num_frames=49,
        type=shot_type,
        framing=framing,
        video_role=video_role,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        driving_video=driving_video,
        end_frame_path=end_frame_path,
        requires_first_last_frame=requires_first_last_frame,
    )


def _write_minimal_workflows(wf_dir: Path, *, include_flf2v: bool = True) -> dict[str, str]:
    wf_dir.mkdir(parents=True, exist_ok=True)
    still_graph = {
        "1": {"class_type": "DummyPrompt", "inputs": {"text": ""}},
        "2": {"class_type": "DummyRef", "inputs": {"image": "ref.png"}},
        "3": {"class_type": "DummySampler", "inputs": {"seed": 1, "width": 1024, "height": 576}},
        "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0]}},
    }
    (wf_dir / "still.api.json").write_text(json.dumps(still_graph), encoding="utf-8")
    still_b = {
        "workflow": "still.api.json",
        "inputs": {
            "positive_prompt": [{"node": "1", "field": "text"}],
            "reference_image": [{"node": "2", "field": "image"}],
            "seed": [{"node": "3", "field": "seed"}],
            "width": [{"node": "3", "field": "width"}],
            "height": [{"node": "3", "field": "height"}],
        },
        "required": ["positive_prompt", "seed"],
        "output": {"node": "4", "extensions": [".png"]},
    }
    (wf_dir / "still.bindings.json").write_text(json.dumps(still_b), encoding="utf-8")

    i2v_graph = {
        "1": {"class_type": "DummyPrompt", "inputs": {"text": ""}},
        "2": {"class_type": "DummyImage", "inputs": {"image": "start.png"}},
        "3": {"class_type": "DummySampler", "inputs": {"seed": 1, "length": 49}},
        "4": {"class_type": "SaveVideo", "inputs": {"video": ["3", 0]}},
    }
    (wf_dir / "i2v.api.json").write_text(json.dumps(i2v_graph), encoding="utf-8")
    i2v_b = {
        "workflow": "i2v.api.json",
        "inputs": {
            "positive_prompt": [{"node": "1", "field": "text"}],
            "image": [{"node": "2", "field": "image"}],
            "seed": [{"node": "3", "field": "seed"}],
            "num_frames": [{"node": "3", "field": "length"}],
        },
        "required": ["positive_prompt", "image", "seed", "num_frames"],
        "output": {"node": "4", "extensions": [".mp4"]},
    }
    (wf_dir / "i2v.bindings.json").write_text(json.dumps(i2v_b), encoding="utf-8")

    slots = {
        "t2i": "still.bindings.json",
        "still": "still.bindings.json",
        "i2v": "i2v.bindings.json",
    }
    if include_flf2v:
        flf_graph = {
            **i2v_graph,
            "5": {"class_type": "DummyEndImage", "inputs": {"image": "end.png"}},
        }
        (wf_dir / "flf2v.api.json").write_text(json.dumps(flf_graph), encoding="utf-8")
        flf_inputs: dict[str, Any] = {
            "positive_prompt": [{"node": "1", "field": "text"}],
            "image": [{"node": "2", "field": "image"}],
            "end_image": [{"node": "5", "field": "image"}],
            "seed": [{"node": "3", "field": "seed"}],
            "num_frames": [{"node": "3", "field": "length"}],
        }
        flf_b = {
            **i2v_b,
            "workflow": "flf2v.api.json",
            "inputs": flf_inputs,
            "required": ["positive_prompt", "image", "end_image", "seed", "num_frames"],
        }
        (wf_dir / "flf2v.bindings.json").write_text(json.dumps(flf_b), encoding="utf-8")
        slots["flf2v"] = "flf2v.bindings.json"
    return slots


def test_dance_sequence_full_body_framing_guidance_respects_boundaries() -> None:
    manifest = Manifest(
        title="choreo-test",
        duration=20.0,
        fps=24,
        visual_bible=VisualBible(style="gritty 35mm concert cinema"),
        shots=[],
    )

    wide_dance = _make_shot(framing=Framing.WIDE, video_role=VideoRole.DANCE_SEQUENCE)
    med_dance = _make_shot(framing=Framing.MEDIUM, video_role=VideoRole.DANCE_SEQUENCE)
    assert "Full-body dance framing" in prompts.compose_still_prompt(manifest, wide_dance)
    assert "feet clearly visible inside frame" in prompts.compose_still_prompt(manifest, med_dance)

    # Close-up, non-dance, and tight-framing prompts must NOT receive full-body dance framing.
    cu_dance = _make_shot(framing=Framing.CLOSE_UP, video_role=VideoRole.DANCE_SEQUENCE)
    assert "Full-body dance framing" not in prompts.compose_still_prompt(manifest, cu_dance)

    non_dance = _make_shot(framing=Framing.WIDE, video_role=VideoRole.ATMOSPHERIC_CUTAWAY)
    assert "Full-body dance framing" not in prompts.compose_still_prompt(manifest, non_dance)

    tight_override = _make_shot(
        framing=Framing.MEDIUM,
        video_role=VideoRole.DANCE_SEQUENCE,
        still_prompt="Tight close-up on dancer's sneakers hitting the floor.",
    )
    assert "Full-body dance framing" not in prompts.compose_still_prompt(manifest, tight_override)

    end_prompt = prompts.compose_end_frame_prompt(manifest, wide_dance)
    assert "pivots cleanly into a wide landing stance" in end_prompt
    assert "Preserve the exact same character identity" in end_prompt
    assert "feet inside frame" in end_prompt


def test_auto_generate_end_frames_lifecycle_and_fallbacks(tmp_path: Path) -> None:
    proj_root = tmp_path / "proj"
    init_project(proj_root)
    project = Project.open(proj_root)
    wf_dir = proj_root / "workflows"
    slots = _write_minimal_workflows(wf_dir, include_flf2v=True)
    project.config.comfy.workflows_dir = str(wf_dir)
    project.config.comfy.workflows = slots

    start_still = proj_root / "assets" / "stills" / "s001_01.png"
    start_still.parent.mkdir(parents=True, exist_ok=True)
    start_still.write_bytes(b"\x89PNG\r\n\x1a\nstart")

    class _StubGate:
        def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
            return QCReport(passed=True, score=1.0)

    class _RecordingComfy:
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail
            self.calls: list[dict[str, Any]] = []

        def upload(self, path: Path) -> str:
            return f"up_{path.name}"

        def run(
            self,
            graph: dict[str, Any],
            _output: Any,
            destination: Path,
            *,
            job_timeout: float | None = None,
        ) -> Path:
            del job_timeout
            self.calls.append(graph)
            if self.fail:
                raise ComfyJobError("simulated edit error")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"\x89PNG\r\n\x1a\nend")
            return destination

        def free_memory(self) -> None:
            pass

    def _build_runner(comfy: _RecordingComfy, shot: Shot, *, budget: int = 10) -> ShotRunner:
        templates = {
            slot: WorkflowTemplate.load(slot, wf_dir / bname, root=wf_dir)
            for slot, bname in project.config.comfy.workflows.items()
        }
        gates: Any = QualityGates(image=_StubGate(), video=_StubGate(), face_analyzer=None)  # type: ignore[arg-type]
        manifest = Manifest(title="dance-flf", duration=20.0, fps=24, shots=[shot])
        return ShotRunner(
            project,
            manifest,
            comfy,  # type: ignore[arg-type]
            gates,
            RetryPolicy(project.config.retry, 0, None),
            templates,
            RunBudget(budget),
        )

    attempt = Attempt(
        number=1,
        seed=42,
        prompt="start",
        strategy=RetryStrategy.INITIAL,
        path="assets/stills/s001_01.png",
        qc=QCReport(passed=True, score=1.0),
    )

    # 1. Default auto_generate_end_frames=False -> no end-frame synthesized.
    project.config.video.auto_generate_end_frames = False
    shot_off = _make_shot()
    comfy_off = _RecordingComfy()
    runner_off = _build_runner(comfy_off, shot_off)
    runner_off._complete_passed_attempt(shot_off, AssetKind.STILL, shot_off.still, attempt)
    assert shot_off.end_frame_path is None
    assert comfy_off.calls == []

    # 2. Enabled -> synthesizes assets/stills/s001_end.png using start still as reference.
    project.config.video.auto_generate_end_frames = True
    shot_on = _make_shot()
    comfy_on = _RecordingComfy()
    runner_on = _build_runner(comfy_on, shot_on)
    runner_on._complete_passed_attempt(shot_on, AssetKind.STILL, shot_on.still, attempt)
    assert shot_on.end_frame_path == "assets/stills/s001_end.png"
    assert shot_on.requires_first_last_frame is True
    assert (proj_root / "assets" / "stills" / "s001_end.png").is_file()
    assert len(comfy_on.calls) == 1
    assert comfy_on.calls[0]["2"]["inputs"]["image"] == "up_s001_01.png"

    # 3. Skips when driving_video is attached, shot is LIPSYNC, or budget is 0.
    for skipped_shot, bgt in (
        (_make_shot(driving_video="inputs/driving/choreo.mp4"), 10),
        (_make_shot(shot_type=ShotType.LIPSYNC, video_role=VideoRole.VOCAL_LIPSYNC_CLOSEUP), 10),
        (_make_shot(shot_id="s002"), 0),
    ):
        comfy_skip = _RecordingComfy()
        runner_skip = _build_runner(comfy_skip, skipped_shot, budget=bgt)
        runner_skip._complete_passed_attempt(
            skipped_shot, AssetKind.STILL, skipped_shot.still, attempt
        )
        assert skipped_shot.end_frame_path is None
        assert comfy_skip.calls == []

    # 4. Graceful fallback if Comfy edit job fails (never aborts still pass).
    shot_fail = _make_shot(shot_id="s003")
    comfy_fail = _RecordingComfy(fail=True)
    runner_fail = _build_runner(comfy_fail, shot_fail)
    runner_fail._complete_passed_attempt(shot_fail, AssetKind.STILL, shot_fail.still, attempt)
    assert shot_fail.still.status is AssetStatus.PASSED
    assert shot_fail.end_frame_path is None
    assert not (proj_root / "assets" / "stills" / "s003_end.png").exists()

    # 5. Explicit worker client passed to _complete_passed_attempt is forwarded cleanly.
    shot_worker = _make_shot(shot_id="s004")
    comfy_default = _RecordingComfy()
    comfy_worker = _RecordingComfy()
    runner_worker = _build_runner(comfy_default, shot_worker)
    runner_worker._complete_passed_attempt(
        shot_worker,
        AssetKind.STILL,
        shot_worker.still,
        attempt,
        client=comfy_worker,  # type: ignore[arg-type]
    )
    assert shot_worker.end_frame_path == "assets/stills/s004_end.png"
    assert comfy_default.calls == []
    assert len(comfy_worker.calls) == 1


def test_dance_framing_reconciles_effective_wide_and_sanitizes_end_frame_prompt() -> None:
    manifest = Manifest(
        title="choreo-reconcile",
        duration=20.0,
        fps=24,
        visual_bible=VisualBible(style="anamorphic 35mm\x00\nstage lighting"),
        shots=[],
    )

    # Wide prose overrides medium_close metadata via effective_shot_framing.
    reconciled_wide = _make_shot(
        framing=Framing.MEDIUM_CLOSE,
        video_role=VideoRole.DANCE_SEQUENCE,
        still_prompt="Wide full-body shot of dancer leaping across an open studio floor.",
        motion_prompt="Dancer spins\x07\nand lands in an open stance.",
    )
    assert "Full-body dance framing" in prompts.compose_still_prompt(manifest, reconciled_wide)
    end_prompt = prompts.compose_end_frame_prompt(manifest, reconciled_wide)
    assert "feet inside frame" in end_prompt
    assert "\x00" not in end_prompt and "\x07" not in end_prompt and "\n" not in end_prompt

    # Silhouette, rear-view, and hands-detail shots never receive full-body dance framing.
    for prompt_text in (
        "Backlit silhouette of dancer against fog lights.",
        "Seen from behind in rear view across the stage.",
        "Close-up of dancer's hands snapping in rhythm.",
    ):
        non_portrait = _make_shot(
            framing=Framing.WIDE,
            video_role=VideoRole.DANCE_SEQUENCE,
            still_prompt=prompt_text,
        )
        assert "Full-body dance framing" not in prompts.compose_still_prompt(manifest, non_portrait)
        assert "feet inside frame" not in prompts.compose_end_frame_prompt(manifest, non_portrait)


def test_auto_end_frame_supports_custom_flf_profile_provider_lease_and_cancel_refund(
    tmp_path: Path,
) -> None:
    from contextlib import contextmanager

    import pytest

    from mvdirector.config import ProfileEntryConfig
    from mvdirector.errors import ComfyCancelledError

    proj_root = tmp_path / "proj_prof"
    init_project(proj_root)
    project = Project.open(proj_root)
    wf_dir = proj_root / "workflows"
    slots = _write_minimal_workflows(wf_dir, include_flf2v=False)
    # Write a declarative custom-named FLF2V profile (not literally named 'flf2v').
    flf_graph = {
        "1": {"class_type": "DummyPrompt", "inputs": {"text": ""}},
        "2": {"class_type": "DummyImage", "inputs": {"image": "start.png"}},
        "3": {"class_type": "DummySampler", "inputs": {"seed": 1, "length": 49}},
        "4": {"class_type": "SaveVideo", "inputs": {"video": ["3", 0]}},
        "5": {"class_type": "DummyEndImage", "inputs": {"image": "end.png"}},
    }
    (wf_dir / "hero_flf.api.json").write_text(json.dumps(flf_graph), encoding="utf-8")
    (wf_dir / "hero_flf.bindings.json").write_text(
        json.dumps(
            {
                "workflow": "hero_flf.api.json",
                "inputs": {
                    "positive_prompt": [{"node": "1", "field": "text"}],
                    "image": [{"node": "2", "field": "image"}],
                    "end_image": [{"node": "5", "field": "image"}],
                    "seed": [{"node": "3", "field": "seed"}],
                    "num_frames": [{"node": "3", "field": "length"}],
                },
                "required": ["positive_prompt", "image", "end_image", "seed", "num_frames"],
                "output": {"node": "4", "extensions": [".mp4"]},
                "profile": {
                    "capabilities": {
                        "modality": "video",
                        "inputs": ["single_still", "first_last_frame"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    project.config.comfy.workflows_dir = "workflows"
    project.config.comfy.workflows = slots
    project.config.profiles["hero_flf"] = ProfileEntryConfig(workflow="hero_flf.bindings.json")
    project.config.video.auto_generate_end_frames = True

    start_still = proj_root / "assets" / "stills" / "s001_01.png"
    start_still.parent.mkdir(parents=True, exist_ok=True)
    start_still.write_bytes(b"\x89PNG\r\n\x1a\nstart")

    class _StubGate:
        def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
            return QCReport(passed=True, score=1.0)

    class _LeasedComfy:
        def __init__(self, *, cancel: bool = False) -> None:
            self.cancel = cancel
            self.calls = 0

        def upload(self, path: Path) -> str:
            return f"up_{path.name}"

        def run(self, _graph: dict[str, Any], _output: Any, destination: Path, **_kw: Any) -> Path:
            self.calls += 1
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"\x89PNG\r\n\x1a\npartial")
            if self.cancel:
                raise ComfyCancelledError("cancelled mid end-frame")
            return destination

        def free_memory(self) -> None:
            pass

    class _ProfileProvider:
        def __init__(self, leased: _LeasedComfy) -> None:
            self.leased = leased
            self.lease_profiles: list[str] = []

        @contextmanager
        def lease(self, _proj: Project) -> Any:
            yield self.leased

        @contextmanager
        def lease_for_profile(
            self, _proj: Project, *, profile_id: str, vram_class: str | None = None
        ) -> Any:
            del vram_class
            self.lease_profiles.append(profile_id)
            yield self.leased

    from mvdirector.api import _load_templates_and_router

    templates, router = _load_templates_and_router(project, ["t2i", "still", "i2v"])
    gates: Any = QualityGates(image=_StubGate(), video=_StubGate(), face_analyzer=None)  # type: ignore[arg-type]
    attempt = Attempt(
        number=1,
        seed=42,
        prompt="start",
        strategy=RetryStrategy.INITIAL,
        path="assets/stills/s001_01.png",
        qc=QCReport(passed=True, score=1.0),
    )

    # 1. Custom-named 'hero_flf' profile enables auto end-frame generation and leases via provider.
    shot_ok = _make_shot(shot_id="s001")
    manifest_ok = Manifest(title="dance-prof", duration=20.0, fps=24, shots=[shot_ok])
    primary = _LeasedComfy()
    leased = _LeasedComfy()
    provider = _ProfileProvider(leased)
    budget_ok = RunBudget(10)
    runner_ok = ShotRunner(
        project,
        manifest_ok,
        primary,  # type: ignore[arg-type]
        gates,
        RetryPolicy(project.config.retry, 0, None),
        templates,
        budget_ok,
        comfy_provider=provider,  # type: ignore[arg-type]
        router=router,
    )
    runner_ok._complete_passed_attempt(shot_ok, AssetKind.STILL, shot_ok.still, attempt)
    assert shot_ok.end_frame_path == "assets/stills/s001_end.png"
    assert primary.calls == 0
    assert leased.calls == 1
    assert provider.lease_profiles == ["still"]
    assert budget_ok.used == 1

    # 2. ComfyCancelledError during end-frame refunds budget, cleans partial file, and keeps
    #    the already-passed starting still persisted in manifest.json.
    shot_cancel = _make_shot(shot_id="s002")
    manifest_cancel = Manifest(title="dance-cancel", duration=20.0, fps=24, shots=[shot_cancel])
    leased_cancel = _LeasedComfy(cancel=True)
    provider_cancel = _ProfileProvider(leased_cancel)
    budget_cancel = RunBudget(10)
    runner_cancel = ShotRunner(
        project,
        manifest_cancel,
        primary,  # type: ignore[arg-type]
        gates,
        RetryPolicy(project.config.retry, 0, None),
        templates,
        budget_cancel,
        comfy_provider=provider_cancel,  # type: ignore[arg-type]
        router=router,
    )
    with pytest.raises(ComfyCancelledError):
        runner_cancel._complete_passed_attempt(
            shot_cancel, AssetKind.STILL, shot_cancel.still, attempt
        )
    assert budget_cancel.used == 0
    assert not (proj_root / "assets" / "stills" / "s002_end.png").exists()
    persisted = project.load_manifest()
    assert persisted.shot("s002").still.status is AssetStatus.PASSED
    assert persisted.shot("s002").still.selected_attempt == 1
    assert persisted.shot("s002").end_frame_path is None


def test_budget_exceeded_does_not_cancel_inflight_budgeted_comfy_render(
    project: Project, analysis: Any, sample_png: bytes
) -> None:
    """BudgetExceeded must stop new dispatches without cancelling already-budgeted renders."""
    import threading

    import httpx
    import pytest

    from mvdirector.comfy.client import ComfyClient
    from mvdirector.errors import BudgetExceeded
    from mvdirector.generation.runner import load_templates
    from mvdirector.planning.planner import build_manifest

    project.config.llm.enabled = False
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.shots = manifest.shots[:3]
    for s in manifest.shots:
        s.type = ShotType.BROLL

    # Deterministically hold shot 2 inside ComfyClient.run() while worker 1 finishes shot 1
    # and hits BudgetExceeded on shot 3.
    shot2_in_flight = threading.Event()
    release_shot2 = threading.Event()
    prompts_seen = 0
    lock = threading.Lock()
    cancelled_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal prompts_seen
        if request.url.path == "/system_stats":
            return httpx.Response(200, json={"system": {}, "devices": []})
        if request.url.path == "/prompt":
            with lock:
                prompts_seen += 1
                pid = f"p{prompts_seen}"
            if pid == "p2":
                shot2_in_flight.set()
            return httpx.Response(200, json={"prompt_id": pid})
        if request.url.path == "/interrupt":
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            cancelled_prompts.append(str(body.get("prompt_id", "")))
            return httpx.Response(200, json={})
        if request.url.path.startswith("/history/"):
            pid = request.url.path.split("/")[-1]
            if pid == "p2":
                # Wait briefly so worker 1 hits BudgetExceeded while p2 is still polling.
                release_shot2.wait(timeout=0.15)
            return httpx.Response(
                200,
                json={
                    pid: {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {
                            "9": {
                                "images": [
                                    {"filename": f"{pid}.png", "subfolder": "", "type": "output"}
                                ]
                            }
                        },
                    }
                },
            )
        if request.url.path == "/view":
            return httpx.Response(200, content=sample_png)
        return httpx.Response(200, json={})

    class _PassGate:
        def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
            return QCReport(passed=True, score=0.95)

    cfg = project.config.comfy.model_copy(
        update={"poll_interval": 0.01, "job_timeout": 10.0, "cleanup_after_download": False}
    )
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    with ComfyClient(cfg, transport=httpx.MockTransport(handler)) as comfy:
        runner = ShotRunner(
            project,
            manifest,
            comfy,
            QualityGates(
                image=_PassGate(),  # type: ignore[arg-type]
                video=_PassGate(),  # type: ignore[arg-type]
                face_analyzer=None,
            ),
            RetryPolicy(project.config.retry, project.config.seed, None),
            templates,
            RunBudget(2),
            max_concurrency=2,
        )
        with pytest.raises(BudgetExceeded):
            runner.run([AssetKind.STILL])

    assert cancelled_prompts == []
    saved = project.load_manifest()
    assert sum(1 for s in saved.shots if s.still.status is AssetStatus.PASSED) == 2
    assert saved.total_generations == 2


def test_api_generate_stills_loads_flf2v_for_auto_end_frames(
    tmp_path: Path, sample_png: bytes
) -> None:
    """Black-box api.generate([STILL]) loads flf2v when auto_generate_end_frames is enabled."""
    from contextlib import contextmanager

    from mvdirector import api

    proj_root = tmp_path / "proj_api_flf"
    init_project(proj_root)
    project = Project.open(proj_root)
    wf_dir = proj_root / "workflows"
    slots = _write_minimal_workflows(wf_dir, include_flf2v=True)
    project.config.comfy.workflows_dir = "workflows"
    project.config.comfy.workflows = slots
    project.config.llm.enabled = False
    project.config.qc.vision_enabled = False
    project.config.qc.on_missing_dependency = "skip"
    project.config.qc.pass_score = 0.0
    project.config.video.auto_generate_end_frames = True

    shot = _make_shot(shot_id="s001", shot_type=ShotType.BROLL)
    shot.still.attempts_allowed = 2
    manifest = Manifest(title="api-flf", duration=20.0, fps=24, shots=[shot])
    project.save_manifest(manifest)

    class _MockComfy:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def ping(self) -> dict[str, Any]:
            return {"system": {}, "devices": []}

        def upload(self, path: Path) -> str:
            return f"up_{path.name}"

        def run(self, graph: dict[str, Any], _output: Any, destination: Path, **_kw: Any) -> Path:
            self.calls.append(graph)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(sample_png)
            return destination

        def free_memory(self) -> None:
            pass

    comfy = _MockComfy()

    class _Provider:
        @contextmanager
        def lease(self, _proj: Project) -> Any:
            yield comfy

    api.generate(
        project,
        [AssetKind.STILL],
        skip_preflight=True,
        comfy_provider=_Provider(),  # type: ignore[arg-type]
    )

    saved = project.load_manifest()
    saved_shot = saved.shot("s001")
    assert saved_shot.still.status is AssetStatus.PASSED
    assert saved_shot.end_frame_path == "assets/stills/s001_end.png"
    assert saved_shot.requires_first_last_frame is True
    assert (proj_root / "assets" / "stills" / "s001_end.png").is_file()
    assert len(comfy.calls) == 2


def test_end_frame_regeneration_guard_default_preserves_and_force_overwrites(
    tmp_path: Path,
    sample_png: bytes,
) -> None:
    from contextlib import contextmanager

    proj_root = tmp_path / "proj_force_end"
    init_project(proj_root)
    project = Project.open(proj_root)
    wf_dir = proj_root / "workflows"
    slots = _write_minimal_workflows(wf_dir, include_flf2v=True)
    project.config.comfy.workflows_dir = "workflows"
    project.config.comfy.workflows = slots
    project.config.llm.enabled = False
    project.config.qc.vision_enabled = False
    project.config.qc.on_missing_dependency = "skip"
    project.config.qc.pass_score = 0.0
    project.config.qc.image.sharpness_bad = 0.0
    project.config.video.width = 64
    project.config.video.height = 64
    project.config.video.auto_generate_end_frames = True

    import io

    from PIL import Image

    buf_64 = io.BytesIO()
    Image.new("RGB", (64, 64), (80, 110, 140)).save(buf_64, format="PNG")
    png_64 = buf_64.getvalue()

    start_still = proj_root / "assets" / "stills" / "s001_01.png"
    end_still = proj_root / "assets" / "stills" / "s001_end.png"
    start_still.parent.mkdir(parents=True, exist_ok=True)
    start_still.write_bytes(png_64)
    old_end_bytes = png_64 + b"old_end_marker"
    new_end_bytes = png_64 + b"new_end_marker"
    end_still.write_bytes(old_end_bytes)

    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        section="chorus",
        setting="Brick Alley",
        requires_first_last_frame=True,
        end_frame_path="assets/stills/s001_end.png",
        still_prompt="Medium shot of the dancer stepping forward.",
        motion_prompt="Dancer completes a wide spin across the alley.",
        num_frames=49,
        audio_slice=AudioSlice(path="inputs/song.wav", start=0.0, end=4.0, head_handle=0.0),
    )
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 1
    shot.still.attempts = [
        Attempt(
            number=1,
            seed=11,
            prompt="start",
            strategy=RetryStrategy.INITIAL,
            path="assets/stills/s001_01.png",
            qc=QCReport(passed=True, score=0.95),
        )
    ]
    manifest = Manifest(
        title="Force End Frame",
        duration=4.0,
        fps=24,
        visual_bible=VisualBible(style="Film", palette="Warm", lighting="Tungsten"),
        shots=[shot],
    )
    project.save_manifest(manifest)

    class _MockComfy:
        def __init__(self, *, fail: bool = False) -> None:
            self.calls = 0
            self.fail = fail

        def ping(self) -> dict[str, Any]:
            return {"system": {}, "devices": []}

        def upload(self, path: Path) -> str:
            return f"up_{path.name}"

        def run(self, _graph: dict[str, Any], _output: Any, destination: Path, **_kw: Any) -> Path:
            self.calls += 1
            if self.fail:
                raise ComfyJobError("transient end-frame error")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(new_end_bytes)
            return destination

        def free_memory(self) -> None:
            pass

    class _StubGate:
        def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
            return QCReport(passed=True, score=1.0)

    from mvdirector.api import _load_templates_and_router

    templates, router = _load_templates_and_router(project, list(slots))
    gates: Any = QualityGates(image=_StubGate(), video=_StubGate(), face_analyzer=None)  # type: ignore[arg-type]

    # 1. Default generate_end_frame (force=False) skips when end_frame_path already exists.
    comfy_noop = _MockComfy()
    runner = ShotRunner(
        project,
        manifest,
        comfy_noop,  # type: ignore[arg-type]
        gates,
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(10),
        router=router,
    )
    assert runner.generate_end_frame(shot, client=comfy_noop) is None  # type: ignore[arg-type]
    assert comfy_noop.calls == 0
    assert end_still.read_bytes() == old_end_bytes

    # 2. Failed force=True regeneration keeps the existing valid end-frame file intact.
    comfy_fail = _MockComfy(fail=True)
    assert (
        runner.generate_end_frame(shot, client=comfy_fail, force=True) is None  # type: ignore[arg-type]
    )
    assert comfy_fail.calls == 1
    assert end_still.read_bytes() == old_end_bytes

    # 3. Successful force=True overwrites atomically via generate_end_frame and api.
    comfy_ok = _MockComfy()
    out = runner.generate_end_frame(shot, client=comfy_ok, force=True)  # type: ignore[arg-type]
    assert out == end_still
    assert comfy_ok.calls == 1
    assert end_still.read_bytes() == new_end_bytes

    # 4. api.regenerate_still(..., force_end_frame=True) refreshes existing end frame on repair.
    end_still.write_bytes(old_end_bytes)
    comfy_api = _MockComfy()

    class _Provider:
        @contextmanager
        def lease(self, _proj: Project) -> Any:
            yield comfy_api

    from mvdirector import api

    res = api.regenerate_still(
        project,
        "s001",
        strategy="repair",
        instruction="Adjust gesture cleanly.",
        skip_preflight=True,
        force_end_frame=True,
        comfy_provider=_Provider(),  # type: ignore[arg-type]
        observer=None,
    )
    assert res.manifest.shot("s001").still.status is AssetStatus.PASSED
    assert len([p for p in (proj_root / "assets" / "stills").glob("*.tmp.png")]) == 0
    assert end_still.read_bytes() == new_end_bytes
    assert comfy_api.calls == 2
