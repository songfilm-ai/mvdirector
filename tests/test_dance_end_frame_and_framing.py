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
