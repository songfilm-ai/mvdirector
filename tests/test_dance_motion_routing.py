# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for model-agnostic motion_transfer, flf2v, and dance role workflow routing."""

from __future__ import annotations

import json
from pathlib import Path

from mvdirector.comfy.router import ProfileRouter
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import ProjectConfig
from mvdirector.models import AssetKind, AudioSlice, Shot, ShotType, VideoRole


def _write_minimal_workflow(
    wf_dir: Path,
    stem: str,
    *,
    extra_inputs: dict[str, list[dict[str, str]]] | None = None,
    required: list[str] | None = None,
) -> str:
    graph = {
        "1": {"class_type": "DummyPrompt", "inputs": {"text": ""}},
        "2": {"class_type": "DummyImage", "inputs": {"image": "still.png"}},
        "3": {"class_type": "DummySampler", "inputs": {"seed": 1, "length": 49}},
        "4": {"class_type": "DummyEndImage", "inputs": {"image": "end.png"}},
        "5": {"class_type": "DummyDriving", "inputs": {"video": "drive.mp4"}},
        "6": {"class_type": "DummyAudio", "inputs": {"audio": "audio.wav"}},
        "7": {"class_type": "SaveVideo", "inputs": {"video": ["3", 0]}},
    }
    (wf_dir / f"{stem}.api.json").write_text(json.dumps(graph), encoding="utf-8")
    inputs: dict[str, list[dict[str, str]]] = {
        "positive_prompt": [{"node": "1", "field": "text"}],
        "image": [{"node": "2", "field": "image"}],
        "seed": [{"node": "3", "field": "seed"}],
        "num_frames": [{"node": "3", "field": "length"}],
    }
    if extra_inputs:
        inputs.update(extra_inputs)
    bindings = {
        "workflow": f"{stem}.api.json",
        "inputs": inputs,
        "required": required or ["positive_prompt", "image", "seed", "num_frames"],
        "output": {"node": "7", "extensions": [".mp4"]},
    }
    bname = f"{stem}.bindings.json"
    (wf_dir / bname).write_text(json.dumps(bindings), encoding="utf-8")
    return bname


def _make_shot(
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    video_role: VideoRole | None = None,
    driving_video: str | None = None,
    end_frame_path: str | None = None,
    requires_first_last_frame: bool = False,
    camera_path_zoom: float | None = None,
) -> Shot:
    return Shot(
        id="s001",
        index=0,
        start=0.0,
        end=3.0,
        type=shot_type,
        audio_slice=AudioSlice(path="slice.wav", start=0.0, end=3.0, head_handle=0.0),
        num_frames=73,
        video_role=video_role,
        driving_video=driving_video,
        end_frame_path=end_frame_path,
        requires_first_last_frame=requires_first_last_frame,
        camera_path_zoom=camera_path_zoom,
    )


def _make_router(wf_dir: Path, workflows: dict[str, str]) -> ProfileRouter:
    cfg = ProjectConfig()
    cfg.comfy.workflows_dir = str(wf_dir)
    cfg.comfy.workflows = dict(workflows)
    templates = {
        slot: WorkflowTemplate.load(slot, wf_dir / bname, root=wf_dir)
        for slot, bname in workflows.items()
    }
    return ProfileRouter.from_templates(templates, cfg)


def test_driving_video_routes_to_motion_transfer_and_falls_back_when_absent(
    tmp_path: Path,
) -> None:
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    i2v = _write_minimal_workflow(wf_dir, "generic_i2v")
    mt = _write_minimal_workflow(
        wf_dir,
        "generic_mt",
        extra_inputs={"driving_video": [{"node": "5", "field": "video"}]},
        required=["positive_prompt", "image", "driving_video", "seed", "num_frames"],
    )
    flf = _write_minimal_workflow(
        wf_dir,
        "generic_flf",
        extra_inputs={"end_image": [{"node": "4", "field": "image"}]},
        required=["positive_prompt", "image", "end_image", "seed", "num_frames"],
    )
    router = _make_router(wf_dir, {"i2v": i2v, "motion_transfer": mt, "flf2v": flf})

    shot = _make_shot(
        driving_video="inputs/driving_videos/s001.mp4",
        end_frame_path="assets/stills/s001_end.png",
        video_role=VideoRole.POSE_CONTROLLED_ACTION,
    )
    decision = router.resolve(shot, AssetKind.VIDEO)
    assert decision.profile_id == "motion_transfer"

    # When motion_transfer is absent, falls back cleanly to flf2v (since end_frame_path is set).
    router_no_mt = _make_router(wf_dir, {"i2v": i2v, "flf2v": flf})
    decision_no_mt = router_no_mt.resolve(shot, AssetKind.VIDEO)
    assert decision_no_mt.profile_id == "flf2v"


def test_flf2v_routes_only_when_end_frame_or_non_singer_zoom_present(tmp_path: Path) -> None:
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    i2v = _write_minimal_workflow(wf_dir, "generic_i2v")
    flf = _write_minimal_workflow(
        wf_dir,
        "generic_flf",
        extra_inputs={"end_image": [{"node": "4", "field": "image"}]},
        required=["positive_prompt", "image", "end_image", "seed", "num_frames"],
    )
    ls = _write_minimal_workflow(
        wf_dir,
        "generic_ls",
        extra_inputs={"audio": [{"node": "6", "field": "audio"}]},
        required=["positive_prompt", "image", "audio", "seed", "num_frames"],
    )
    router = _make_router(wf_dir, {"i2v": i2v, "flf2v": flf, "lipsync": ls})

    # Explicit end_frame_path on non-lipsync -> flf2v.
    shot_end = _make_shot(end_frame_path="assets/stills/s001_end.png")
    assert router.resolve(shot_end, AssetKind.VIDEO).profile_id == "flf2v"

    # requires_first_last_frame=True WITHOUT end_frame_path -> does NOT crash into flf2v, uses i2v.
    shot_no_end = _make_shot(requires_first_last_frame=True, end_frame_path=None)
    assert router.resolve(shot_no_end, AssetKind.VIDEO).profile_id == "i2v"

    # B-roll shot with camera_path_zoom (runner synthesizes end_image) -> flf2v.
    shot_zoom = _make_shot(shot_type=ShotType.BROLL, camera_path_zoom=1.2)
    assert router.resolve(shot_zoom, AssetKind.VIDEO).profile_id == "flf2v"

    # Lipsync shot without driving_video stays on lipsync.
    shot_ls = _make_shot(shot_type=ShotType.LIPSYNC, end_frame_path="assets/stills/s001_end.png")
    assert router.resolve(shot_ls, AssetKind.VIDEO).profile_id == "lipsync"


def test_dance_sequence_routes_to_dance_slot_or_falls_back_to_i2v(tmp_path: Path) -> None:
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    i2v = _write_minimal_workflow(wf_dir, "generic_i2v")
    dance = _write_minimal_workflow(wf_dir, "generic_dance")

    shot_dance = _make_shot(video_role=VideoRole.DANCE_SEQUENCE)
    router_with_dance = _make_router(wf_dir, {"i2v": i2v, "dance": dance})
    assert router_with_dance.resolve(shot_dance, AssetKind.VIDEO).profile_id == "dance"

    router_i2v_only = _make_router(wf_dir, {"i2v": i2v})
    assert router_i2v_only.resolve(shot_dance, AssetKind.VIDEO).profile_id == "i2v"


def test_end_frame_path_rejects_traversal_and_whitespace_never_triggers_flf2v(
    tmp_path: Path,
) -> None:
    import pytest

    for bad_path in (
        "../../etc/passwd",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "assets/stills/\x00bad.png",
        "assets/stills/bad\n.png",
    ):
        with pytest.raises(ValueError, match="end_frame_path"):
            _make_shot(end_frame_path=bad_path)

    normalized = _make_shot(end_frame_path="   ")
    assert normalized.end_frame_path is None

    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    i2v = _write_minimal_workflow(wf_dir, "generic_i2v")
    flf = _write_minimal_workflow(
        wf_dir,
        "generic_flf2v",
        extra_inputs={"end_image": [{"node": "4", "field": "image"}]},
        required=["positive_prompt", "image", "end_image", "seed", "num_frames"],
    )
    mt = _write_minimal_workflow(
        wf_dir,
        "generic_mt",
        extra_inputs={"driving_video": [{"node": "5", "field": "video"}]},
        required=["positive_prompt", "image", "driving_video", "seed", "num_frames"],
    )
    router = _make_router(wf_dir, {"i2v": i2v, "flf2v": flf, "motion_transfer": mt})

    # Even if an in-memory Shot is mutated to whitespace-only paths, router falls back to i2v.
    shot_mut = _make_shot()
    object.__setattr__(shot_mut, "end_frame_path", "   ")
    object.__setattr__(shot_mut, "driving_video", "  \t ")
    assert router.resolve(shot_mut, AssetKind.VIDEO).profile_id == "i2v"
