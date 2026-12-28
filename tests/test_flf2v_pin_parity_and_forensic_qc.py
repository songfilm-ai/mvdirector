# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for FLF2V static pin, framing parity, redesign escalation, hygiene, and audio strip."""

from __future__ import annotations

import json
import subprocess
import time
import wave
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from mvdirector import assemble, media
from mvdirector.comfy.profiles import ResolvedProfile
from mvdirector.comfy.router import ProfileRouter
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import (
    ProjectConfig,
    RetryConfig,
    RoutingConfig,
    RoutingRuleConfig,
    VideoConfig,
)
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetStatus,
    Attempt,
    AudioSlice,
    CameraMove,
    CheckResult,
    CheckStatus,
    Framing,
    Manifest,
    MotionFacts,
    PropDesign,
    QCReport,
    RetryOverride,
    RetryStrategy,
    Shot,
    ShotSpec,
    ShotType,
    SubjectTravel,
    VideoRole,
    VisualBible,
    sanitize_retry_override_for_kind,
    shot_prose_fingerprint,
    validate_retry_override_for_kind,
)
from mvdirector.planning import prompt_lint, prompts
from mvdirector.project import Project
from mvdirector.qc import vision
from mvdirector.qc.faces import Face
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.image import check_end_frame_framing_parity
from mvdirector.retry import (
    RetryAction,
    RetryPolicy,
    evaluate_flf2v_static_pin,
    is_camera_or_framing_drift_failure,
    is_complex_timing_or_prop_motion,
    max_static_pinned_shots,
)


def _shot(
    shot_id: str = "s001",
    *,
    index: int = 0,
    shot_type: ShotType = ShotType.BROLL,
    framing: Framing = Framing.MEDIUM,
    still: str = "Raindrops streak across warm lit window glass in a quiet room.",
    motion: str = "Raindrops slide gently down the glass while candle light flickers.",
    camera_move: CameraMove | None = CameraMove.STATIC,
    duration: float = 3.0,
    **kw: Any,
) -> Shot:
    spec = ShotSpec(
        framing=framing, camera_move=camera_move, still_scene=still, motion_action=motion
    )
    sl = AudioSlice(
        path="inputs/song.wav", start=index * duration, end=(index + 1) * duration, head_handle=0.0
    )
    return Shot(
        id=shot_id, index=index, start=index * duration, end=(index + 1) * duration,
        type=shot_type, framing=framing, setting="Quiet Room", still_prompt=still,
        motion_prompt=motion, spec=spec, audio_slice=sl, num_frames=int(duration * 24), **kw,
    )  # fmt: skip


def _manifest(shots: list[Shot], *, props: list[PropDesign] | None = None) -> Manifest:
    return Manifest(
        title="sf78-test",
        duration=max((s.end for s in shots), default=10.0),
        fps=24,
        visual_bible=VisualBible(
            style="35mm live action",
            palette="Warm tungsten",
            lighting="Soft ambient",
            props=props or [],
        ),
        shots=shots,
    )


def _write_png(path: Path, arr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)
    return path


def _textured_scene(width: int = 256, height: int = 144, *, seed: int = 7) -> np.ndarray:
    """Deterministic room/street backdrop with strong horizontal/vertical architecture."""
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    r = 40.0 + 130.0 * ys + 35.0 * np.sin(xs * 6.0 * np.pi)
    g = 55.0 + 95.0 * (1.0 - ys) + 25.0 * np.cos(ys * 5.0 * np.pi) + 0.0 * xs
    b = 80.0 + 90.0 * xs + 20.0 * np.sin((xs + ys) * 4.0 * np.pi)
    img = np.stack([r, g, b], axis=-1)
    # Architectural columns/horizon bars near borders so framing shifts change border correlation.
    img[0:22, :, :] = np.array([35, 45, 70], dtype=np.float32)
    img[118:, :, :] = np.array([65, 50, 40], dtype=np.float32)
    img[:, 0:24, 0] += 40.0
    img[:, -24:, 2] += 45.0
    rng = np.random.default_rng(seed)
    img += rng.normal(0.0, 4.0, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _draw_subject(
    bg: np.ndarray, *, cx: float, cy: float, w_frac: float, h_frac: float
) -> np.ndarray:
    out = bg.copy()
    h, w = out.shape[:2]
    x1 = max(0, int((cx - w_frac / 2) * w))
    x2 = min(w, int((cx + w_frac / 2) * w))
    y1 = max(0, int((cy - h_frac / 2) * h))
    y2 = min(h, int((cy + h_frac / 2) * h))
    out[y1:y2, x1:x2] = np.array([220, 95, 55], dtype=np.uint8)
    return out


# ---------------------------------------------------------------------------
# 1. FLF2V Same-Frame Static Camera Pin & Mandatory Guardrails
# ---------------------------------------------------------------------------


def test_locked_off_non_locomotion_guardrails() -> None:
    assert prompts.is_locked_off_non_locomotion_shot(_shot())
    assert prompts.is_locked_off_non_locomotion_shot(
        _shot(
            shot_type=ShotType.PERFORMANCE,
            motion="Subtle breathing by the window, locked-off tripod, no camera pan or zoom.",
        )
    )
    # Mandatory guardrails: NEVER pin lipsync, locomotion, dynamic camera, dance, or driving video.
    blocked = [
        _shot(shot_type=ShotType.LIPSYNC, motion="Subtle breathing."),
        _shot(requires_audio_input=True, motion="Subtle breathing."),
        _shot(motion="Subject walks steadily down the rainy hallway."),
        _shot(motion="Performer runs across the courtyard."),
        _shot(motion="Classic coupe drives along the wet highway."),
        _shot(motion="Slow camera pan left across the room."),
        _shot(motion="Gentle tracking shot following her."),
        _shot(motion="Slow dolly forward toward the desk."),
        _shot(motion="Subtle zoom in on the candle."),
        _shot(camera_move=CameraMove.SLOW_PUSH_IN, motion="Candle flickers gently."),
        _shot(camera_move=CameraMove.HANDHELD_SUBTLE, motion="Rain beads on glass."),
        _shot(video_role=VideoRole.DANCE_SEQUENCE, motion="Subtle sway."),
        _shot(driving_video="inputs/drive.mp4", motion="Subtle sway."),
        _shot(camera_path_zoom=1.2, motion="Rain beads on glass."),
    ]
    s_trav = _shot(still="Figure in alley.", motion="Subtle movement.")
    assert s_trav.spec is not None
    s_trav.spec.motion_facts = MotionFacts(
        prose_hash=shot_prose_fingerprint("Figure in alley.", "Subtle movement."),
        travel=SubjectTravel.TRAVELS,
    )
    blocked.append(s_trav)
    for candidate in blocked:
        assert not prompts.is_locked_off_non_locomotion_shot(candidate), candidate.motion_prompt


def test_static_pin_per_song_cap_and_retry_override_modality() -> None:
    assert max_static_pinned_shots(10, 0.20) == 2
    assert max_static_pinned_shots(5, 0.20) == 1
    assert max_static_pinned_shots(4, 0.20) == 0
    assert max_static_pinned_shots(10, 0.0) == 0
    assert max_static_pinned_shots(10, True) == 0  # type: ignore[arg-type]

    shots = [_shot(f"s{i:03d}", index=i - 1, flf2v_static_pin=True) for i in range(1, 11)]
    manifest = _manifest(shots)
    # First 2 shots (<= 20% of 10) permitted; 3rd blocked by cap.
    assert evaluate_flf2v_static_pin(shots[0], manifest, max_share=0.20)[0] is True
    assert evaluate_flf2v_static_pin(shots[1], manifest, max_share=0.20)[0] is True
    ok3, reason3 = evaluate_flf2v_static_pin(shots[2], manifest, max_share=0.20)
    assert ok3 is False and "cap" in reason3.lower()

    # Drift candidate (flf2v_static_pin=False) counts later pending explicit static-pin shots,
    # and releases the slot once that explicit shot has PASSED unpinned.
    m5 = _manifest([_shot(f"d{i}", index=i - 1, flf2v_static_pin=(i == 5)) for i in range(1, 6)])
    assert evaluate_flf2v_static_pin(m5.shots[0], m5, max_share=0.20)[0] is False
    m5.shots[4].video.status = AssetStatus.PASSED
    assert evaluate_flf2v_static_pin(m5.shots[0], m5, max_share=0.20)[0] is True

    # Modality enforcement: flf2v_static_pin is VIDEO-only.
    ov = RetryOverride(flf2v_static_pin=True)
    assert not ov.is_empty()
    assert validate_retry_override_for_kind(AssetKind.VIDEO, ov).flf2v_static_pin is True
    with pytest.raises(ValueError, match="flf2v_static_pin"):
        validate_retry_override_for_kind(AssetKind.STILL, ov)
    assert sanitize_retry_override_for_kind(AssetKind.STILL, ov) is None
    with pytest.raises(ValueError, match="number"):
        VideoConfig(flf2v_static_pin_max_share=True)  # type: ignore[arg-type]


def test_camera_drift_detector_distinguishes_drift_from_missed_move() -> None:
    def _qc(detail: str, metrics: dict[str, float] | None = None) -> QCReport:
        chk = CheckResult(
            name="vision_spec",
            status=CheckStatus.FAILED,
            hard=True,
            detail=detail,
            metrics=metrics or {},
        )
        return QCReport(passed=False, score=0.35, checks=[chk])

    assert is_camera_or_framing_drift_failure(
        _qc("Unintended camera zoom-in and framing drift when static camera requested.")
    )
    assert not is_camera_or_framing_drift_failure(
        _qc("Camera remained static when a dolly push-in was requested.")
    )
    assert not is_camera_or_framing_drift_failure(_qc("camera drift", {"vision_unverified": 1.0}))


def _make_flf2v_workflows(wf_dir: Path, *, include_flf2v: bool = True) -> dict[str, str]:
    wf_dir.mkdir(parents=True, exist_ok=True)
    n1 = {
        "1": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "9": {"class_type": "Save", "inputs": {}},
    }
    defs: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
        "i2v": (
            n1,
            {
                "workflow": "i2v.json",
                "inputs": {"image": [{"node": "1", "field": "image"}]},
                "required": ["image"],
                "output": {"node": "9", "extensions": [".mp4"]},
                "profile": {"capabilities": {"modality": "video", "inputs": ["single_still"]}},
            },
        ),
        "still_repair": (
            n1,
            {
                "workflow": "still_repair.json",
                "inputs": {"reference_image": [{"node": "1", "field": "image"}]},
                "required": ["reference_image"],
                "output": {"node": "9", "extensions": [".png"]},
                "profile": {"capabilities": {"modality": "image", "inputs": ["single_still"]}},
            },
        ),
    }
    if include_flf2v:
        n2 = {**n1, "2": {"class_type": "LoadImage", "inputs": {"image": ""}}}
        defs["flf2v"] = (
            n2,
            {
                "workflow": "flf2v.json",
                "inputs": {
                    "image": [{"node": "1", "field": "image"}],
                    "end_image": [{"node": "2", "field": "image"}],
                },
                "required": ["image", "end_image"],
                "output": {"node": "9", "extensions": [".mp4"]},
                "profile": {
                    "capabilities": {
                        "modality": "video",
                        "inputs": ["single_still", "first_last_frame"],
                    }
                },
            },
        )
    slots: dict[str, str] = {}
    for slot, (graph, bindings) in defs.items():
        (wf_dir / f"{slot}.json").write_text(json.dumps(graph), encoding="utf-8")
        (wf_dir / f"{slot}.bindings.json").write_text(json.dumps(bindings), encoding="utf-8")
        slots[slot] = f"{slot}.bindings.json"
    return slots


def test_runner_e2e_flf2v_static_pin_on_drift_and_guardrails(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    proj_root = tmp_path / "proj"
    proj_root.mkdir(parents=True, exist_ok=True)
    project = Project(proj_root, ProjectConfig())
    wf_dir = proj_root / "workflows"
    slots = _make_flf2v_workflows(wf_dir, include_flf2v=True)
    project.config.comfy.workflows_dir = str(wf_dir)
    project.config.comfy.workflows = slots
    project.config.video.flf2v_static_pin_on_drift = True
    project.config.video.flf2v_static_pin_max_share = 0.20  # 1 of 5 shots
    project.config.retry.max_video_attempts = 2
    project.config.retry.diminishing_return_min_delta = 0.0

    # 5 shots: s001 locked-off ambient, s002 locked-off ambient (would exceed 20% cap!),
    # s003 walking locomotion, s004 lipsync, s005 ambient filler.
    s1 = _shot("s001", index=0)
    s2 = _shot("s002", index=1)
    s3 = _shot(
        "s003", index=2, shot_type=ShotType.PERFORMANCE, motion="Walks briskly down the pier."
    )
    s4 = _shot("s004", index=3, shot_type=ShotType.LIPSYNC, motion="Subtle head nod.")
    s5 = _shot("s005", index=4)
    for s in (s1, s2, s3, s4, s5):
        rel = f"assets/stills/{s.id}_01.png"
        p = proj_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(sample_png)
        s.still.status = AssetStatus.PASSED
        s.still.selected_attempt = 1
        s.still.attempts = [
            Attempt(number=1, seed=1, prompt="p", strategy=RetryStrategy.INITIAL, path=rel)
        ]
        s.video.attempts_allowed = 2
    audio_file = proj_root / "inputs" / "song.wav"
    audio_file.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(audio_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)

    manifest = _manifest([s1, s2, s3, s4, s5])
    project.save_manifest(manifest)

    class _RecorderComfy:
        def __init__(self) -> None:
            self.graphs: list[dict[str, Any]] = []

        def upload(self, path: Path) -> str:
            return f"up_{path.name}"

        def run(self, graph: dict[str, Any], _out: Any, dest: Path, **_kw: Any) -> Path:
            self.graphs.append(graph)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(sample_mp4)
            return dest

        def free_memory(self) -> None:
            pass

    class _DriftThenPassVideoGate:
        def __init__(self) -> None:
            self.calls: dict[str, int] = {}

        def evaluate(self, _path: Path, shot: Shot, *_a: Any, **_kw: Any) -> QCReport:
            n = self.calls.get(shot.id, 0) + 1
            self.calls[shot.id] = n
            if n == 1:
                return QCReport(
                    passed=False,
                    score=0.35,
                    checks=[
                        CheckResult(
                            name="vision_spec",
                            status=CheckStatus.FAILED,
                            hard=True,
                            detail="Unintended camera drift and framing shift on locked-off shot.",
                        )
                    ],
                )
            return QCReport(passed=True, score=0.95)

    templates = {
        slot: WorkflowTemplate.load(slot, wf_dir / bname, root=wf_dir)
        for slot, bname in slots.items()
    }
    router = ProfileRouter(
        profiles={
            slot: ResolvedProfile(slot, tpl, tpl.effective_profile(profile_id=slot))
            for slot, tpl in templates.items()
        }
    )
    comfy = _RecorderComfy()
    gates: Any = QualityGates(
        image=MagicMock(),
        video=_DriftThenPassVideoGate(),  # type: ignore[arg-type]
        face_analyzer=None,
    )
    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        gates,
        RetryPolicy(project.config.retry, 7, llm=None),
        templates,
        RunBudget(20),
        router=router,
    )
    runner.run([AssetKind.VIDEO], shot_ids=["s001", "s002", "s003"])

    # Under the 20% cap (1 of 5 shots), parallel drift retries on s001 & s002 must pin
    # EXACTLY ONE locked-off shot via flf2v with end_image == start_image, never exceed cap,
    # and NEVER pin walking locomotion (s003).
    assert s1.video.status is AssetStatus.PASSED
    assert s2.video.status is AssetStatus.PASSED
    assert s3.video.status is AssetStatus.PASSED
    pinned_shots = [
        s
        for s in (s1, s2)
        if s.video.retry_override is not None and s.video.retry_override.flf2v_static_pin
    ]
    assert len(pinned_shots) == 1
    pinned = pinned_shots[0]
    unpinned = s2 if pinned is s1 else s1
    assert pinned.video.attempts[1].params.get("flf2v_static_pin") is True
    assert all("flf2v_static_pin" not in a.params for a in unpinned.video.attempts)
    flf2v_graphs = [g for g in comfy.graphs if "2" in g]
    assert len(flf2v_graphs) == 1
    assert flf2v_graphs[0]["1"]["inputs"]["image"] == f"up_{pinned.id}_01.png"
    assert flf2v_graphs[0]["2"]["inputs"]["image"] == f"up_{pinned.id}_01.png"

    # s003 (walking locomotion): NEVER self-pinned!
    assert not (s3.video.retry_override and s3.video.retry_override.flf2v_static_pin)
    assert all("flf2v_static_pin" not in a.params for a in s3.video.attempts)

    # Cap-exceeded explicit flf2v_static_pin, explicit routing.rules (requires_first_last=True),
    # I2V-only projects, and pre-assigned shot_video_profiles bypass.
    s5.flf2v_static_pin = True
    runner._shot_video_profiles = {pinned.id: router.profiles["i2v"]}
    assert runner._resolve_profile(pinned, AssetKind.VIDEO).profile_id == "flf2v"  # type: ignore[union-attr]
    assert runner._resolve_profile(s5, AssetKind.VIDEO).profile_id == "i2v"  # type: ignore[union-attr]
    rule_router = ProfileRouter(
        profiles=router.profiles,
        routing=RoutingConfig(
            rules=[
                RoutingRuleConfig(modality="video", requires_first_last=True, profile="flf2v"),
                RoutingRuleConfig(modality="video", requires_first_last=False, profile="i2v"),
            ]
        ),
    )
    assert (
        rule_router.resolve(pinned, AssetKind.VIDEO, static_pin_active=True).profile_id == "flf2v"
    )
    assert rule_router.resolve(s5, AssetKind.VIDEO, static_pin_active=False).profile_id == "i2v"
    assert rule_router.resolve(s5, AssetKind.VIDEO).profile_id == "flf2v"
    i2v_only = ProfileRouter(profiles={"i2v": router.profiles["i2v"]})
    r_i2v = ShotRunner(
        project, manifest, comfy, gates, RetryPolicy(project.config.retry, 7, llm=None),
        {"i2v": templates["i2v"]}, RunBudget(5), router=i2v_only,
    )  # fmt: skip
    assert r_i2v._resolve_profile(s5, AssetKind.VIDEO).profile_id == "i2v"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 2. FLF2V Start/End Framing Parity & 2-Frame Locomotion Anchors
# ---------------------------------------------------------------------------


def test_end_frame_framing_parity_allows_locomotion_and_rejects_mismatches() -> None:
    bg = _textured_scene()
    start = _draw_subject(bg, cx=0.28, cy=0.55, w_frac=0.14, h_frac=0.38)

    # 1. Subtle non-locomotion pose tweak -> PASS
    subtle = _draw_subject(bg, cx=0.30, cy=0.54, w_frac=0.14, h_frac=0.38)
    assert (
        check_end_frame_framing_parity(start, subtle, locomotion=False).status is CheckStatus.PASSED
    )

    # 2. Valid 2-frame lateral locomotion (same set/camera, subject displaced across frame) -> PASS
    loco_across = _draw_subject(bg, cx=0.72, cy=0.55, w_frac=0.14, h_frac=0.38)
    res_across = check_end_frame_framing_parity(start, loco_across, locomotion=True)
    assert res_across.status is CheckStatus.PASSED

    # 3. Valid 2-frame depth locomotion on uniform studio bg (2.0x scale change):
    #    PASS for locomotion=True (<= 2.6x), FAIL for locomotion=False (> 1.65x).
    studio = np.full((144, 256, 3), 30, dtype=np.uint8)
    near = _draw_subject(studio, cx=0.50, cy=0.55, w_frac=0.18, h_frac=0.56)
    deeper = _draw_subject(studio, cx=0.52, cy=0.52, w_frac=0.10, h_frac=0.28)
    assert (
        check_end_frame_framing_parity(near, deeper, locomotion=True).status is CheckStatus.PASSED
    )
    res_static_scale = check_end_frame_framing_parity(near, deeper, locomotion=False)
    assert res_static_scale.status is CheckStatus.FAILED
    assert "scale" in res_static_scale.detail

    # 4. Wildly mismatched framing: 3x zoomed close-up crop -> FAIL
    zoom_crop = np.asarray(
        Image.fromarray(start[36:108, 40:168]).resize((256, 144), Image.Resampling.BILINEAR)
    )
    res_zoom = check_end_frame_framing_parity(start, zoom_crop, locomotion=False)
    assert res_zoom.status is CheckStatus.FAILED

    # 5. Aspect ratio mismatch (16:9 vs 9:16) -> FAIL
    portrait = np.transpose(start, (1, 0, 2))
    res_ar = check_end_frame_framing_parity(start, portrait, locomotion=True)
    assert res_ar.status is CheckStatus.FAILED and "aspect" in res_ar.detail

    # 6. Completely different color/lighting set -> FAIL
    inverted = (255 - bg).astype(np.uint8)
    assert (
        check_end_frame_framing_parity(start, inverted, locomotion=True).status
        is CheckStatus.FAILED
    )

    # 7. FaceAnalyzer scale jump (0.08 -> 0.36 = 4.5x) -> FAIL even for locomotion
    class _StubFaces:
        def __init__(self) -> None:
            self.n = 0

        def faces(self, _img: np.ndarray) -> list[Face]:
            self.n += 1
            h = 0.08 if self.n == 1 else 0.36
            return [Face(height_fraction=h, confidence=0.95, embedding=None)]

    res_face = check_end_frame_framing_parity(
        start,
        subtle,
        locomotion=True,
        face_analyzer=_StubFaces(),  # type: ignore[arg-type]
    )
    assert res_face.status is CheckStatus.FAILED and "face scale" in res_face.detail

    # 8. Degenerate tiny, non-finite NaN, float32 [0,1], and grayscale arrays handled safely.
    tiny = np.zeros((4, 4, 3), dtype=np.uint8)
    assert check_end_frame_framing_parity(start, tiny).status is CheckStatus.FAILED
    nan_img = start.astype(np.float32) / 255.0
    nan_img[10, 10, 0] = np.nan
    assert check_end_frame_framing_parity(start, nan_img).status is CheckStatus.FAILED
    assert (
        check_end_frame_framing_parity(
            start.astype(np.float32) / 255.0, subtle.astype(np.float32) / 255.0
        ).status
        is CheckStatus.PASSED
    )
    assert (
        check_end_frame_framing_parity(start[:, :, 0], subtle[:, :, 0]).status is CheckStatus.PASSED
    )


def test_runner_maybe_generate_end_frame_enforces_framing_parity(tmp_path: Path) -> None:
    proj_root = tmp_path / "proj"
    proj_root.mkdir(parents=True, exist_ok=True)
    project = Project(proj_root, ProjectConfig())
    wf_dir = proj_root / "workflows"
    slots = _make_flf2v_workflows(wf_dir, include_flf2v=True)
    project.config.comfy.workflows_dir = str(wf_dir)
    project.config.comfy.workflows = slots
    project.config.video.auto_generate_end_frames = True
    project.config.video.end_frame_framing_parity_guard = True

    bg = _textured_scene()
    start_arr = _draw_subject(bg, cx=0.26, cy=0.55, w_frac=0.14, h_frac=0.38)
    loco_end_arr = _draw_subject(bg, cx=0.72, cy=0.55, w_frac=0.14, h_frac=0.38)
    bad_end_arr = (255 - bg).astype(np.uint8)
    start_path = _write_png(proj_root / "assets" / "stills" / "s001_01.png", start_arr)
    assert start_path.is_file()

    class _EndComfy:
        def __init__(self, out_arr: np.ndarray) -> None:
            self.out_arr = out_arr

        def upload(self, path: Path) -> str:
            return path.name

        def run(self, _g: dict[str, Any], _o: Any, dest: Path, **_kw: Any) -> Path:
            return _write_png(dest, self.out_arr)

        def free_memory(self) -> None:
            pass

    templates = {
        slot: WorkflowTemplate.load(slot, wf_dir / bname, root=wf_dir)
        for slot, bname in slots.items()
    }
    gates: Any = QualityGates(image=MagicMock(), video=MagicMock(), face_analyzer=None)
    attempt = Attempt(
        number=1,
        seed=11,
        prompt="s",
        strategy=RetryStrategy.INITIAL,
        path="assets/stills/s001_01.png",
    )

    # Mismatched end-frame is rejected cleanly and falls back to single-still I2V.
    shot_bad = _shot(
        shot_type=ShotType.PERFORMANCE,
        motion="Performer walks briskly across the rainy alley.",
        requires_first_last_frame=True,
    )
    runner_bad = ShotRunner(
        project,
        _manifest([shot_bad]),
        _EndComfy(bad_end_arr),  # type: ignore[arg-type]
        gates,
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(5),
    )
    assert runner_bad._maybe_generate_end_frame(shot_bad, start_still_attempt=attempt) is None
    assert shot_bad.end_frame_path is None
    assert not (proj_root / "assets" / "stills" / "s001_end.png").exists()

    # Valid 2-frame locomotion anchor passes parity guard and commits end_frame_path.
    shot_ok = _shot(
        shot_type=ShotType.PERFORMANCE,
        motion="Performer walks briskly across the rainy alley.",
        requires_first_last_frame=True,
    )
    end_prompt = prompts.compose_end_frame_prompt(_manifest([shot_ok]), shot_ok)
    assert "End-frame moment completing the motion:" in end_prompt
    assert "locomotion path" in end_prompt
    runner_ok = ShotRunner(
        project,
        _manifest([shot_ok]),
        _EndComfy(loco_end_arr),  # type: ignore[arg-type]
        gates,
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(5),
    )
    out = runner_ok._maybe_generate_end_frame(shot_ok, start_still_attempt=attempt)
    assert out is not None and out.is_file()
    assert shot_ok.end_frame_path == "assets/stills/s001_end.png"


# ---------------------------------------------------------------------------
# 3. 2-Reroll Shot-Redesign Escalation, Facing-Direction & Singular-Prop Hygiene
# ---------------------------------------------------------------------------


def test_complex_timing_and_prop_motion_escalates_to_redesign_after_two_failures() -> None:
    s_pour = _shot(motion="She pours wine over him while he pushes a stacked tower of crates.")
    assert is_complex_timing_or_prop_motion(s_pour)[0] is True
    for calm in (
        "She turns her gaze gently toward the rain-streaked window.",
        "They sit apart without pouring or spilling anything.",
        "She places her hand over her heart while breathing softly.",
        "She lifts her hands over her head in warm spotlight.",
        "He takes his hand off the railing slowly.",
        "Her hand hovers over the piano keys.",
    ):
        assert is_complex_timing_or_prop_motion(_shot(motion=calm))[0] is False, calm

    # Multi-actor physical contact also triggers complex timing escalation, and fresh MotionFacts
    # on a shot do not break detection.
    s_handoff = _shot(
        still="Two friends at a table.",
        motion="She hands the cup over while he reaches out to catch it.",
    )
    assert s_handoff.spec is not None
    s_handoff.spec.motion_facts = MotionFacts(
        prose_hash=shot_prose_fingerprint(
            "Two friends at a table.",
            "She hands the cup over while he reaches out to catch it.",
        ),
        hands_in_frame=True,
    )
    assert is_complex_timing_or_prop_motion(s_handoff) == (True, "multi_actor_timing")

    # Even with slightly different prompts on Attempts 1 & 2, 2 failures on complex fine-motor
    # motion escalate immediately to structural simplification + before/after cut redesign.
    qc_fail = QCReport(
        passed=False,
        score=0.4,
        checks=[
            CheckResult(
                name="vision_artifacts", status=CheckStatus.FAILED, hard=True, detail="warped pour"
            )
        ],
    )
    s_pour.video.attempts = [
        Attempt(
            number=1, seed=1, prompt="pour attempt one", strategy=RetryStrategy.INITIAL, qc=qc_fail
        ),
        Attempt(
            number=2, seed=2, prompt="pour attempt two", strategy=RetryStrategy.NEW_SEED, qc=qc_fail
        ),
    ]
    ladder = [RetryStrategy.NEW_SEED, RetryStrategy.NEW_SEED, RetryStrategy.REWRITE_PROMPT]
    llm = MagicMock()
    llm.complete_json.return_value = RetryAction(
        camera_move=CameraMove.STATIC,
        motion_action="She holds the glass steady as he reacts calmly.",
    )
    policy = RetryPolicy(RetryConfig(strategies=ladder), project_seed=5, llm=llm)
    plan = policy.prepare(s_pour, AssetKind.VIDEO, manifest=_manifest([s_pour]))
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT
    assert plan.structural_simplify is True
    assert plan.propose_cut_redesign is True
    assert plan.redesign_suggestion and "Change the shot, not the seed" in plan.redesign_suggestion
    sent = str(llm.complete_json.call_args)
    assert "Change the shot, not the seed" in sent
    assert "before/after cut redesign" in sent

    # Exhausted model-limit inference also surfaces complex_timing_or_prop_manipulation.
    runner = object.__new__(ShotRunner)
    info = runner._infer_exhausted_model_limit(s_pour, AssetKind.VIDEO, s_pour.video)
    assert info is not None
    assert info.category == "complex_timing_or_prop_manipulation"
    assert "Change the shot, not the seed" in info.explanation

    # Deterministic fallback (llm=None) + max_identical_prompt_attempts=None still escalates.
    s_pour2 = _shot(motion="He pushes a stacked tower of crates while pouring coffee.")
    s_pour2.video.attempts = list(s_pour.video.attempts)
    cfg_no_id = RetryConfig(strategies=ladder, max_identical_prompt_attempts=None)
    plan_nollm = RetryPolicy(cfg_no_id, project_seed=5, llm=None).prepare(
        s_pour2, AssetKind.VIDEO, manifest=_manifest([s_pour2])
    )
    assert plan_nollm.propose_cut_redesign is True
    assert plan_nollm.redesign_suggestion and "Change the shot" in plan_nollm.redesign_suggestion


def test_facing_motion_direction_conflict_and_singular_prop_pluralization() -> None:
    for still, motion in (
        ("Vintage sedan in profile facing screen-left.", "Car accelerates toward screen-right."),
        ("Cyclist oriented right on a wet boulevard.", "She pedals briskly from right to left."),
        ("Rear view of runner with back turned to the camera.", "He sprints toward the camera."),
        (
            "Soloist facing directly toward the camera on stage.",
            "She strides away from the camera.",
        ),
    ):
        assert prompts.find_facing_motion_direction_conflict(still, motion) is not None, still

    for still, motion in (
        ("Vintage sedan facing screen-left.", "Car accelerates forward toward screen-left."),
        ("Vintage sedan facing screen-left.", "Car reverses slowly to screen-right."),
        ("Performer facing left by a window.", "Camera pans slowly from left to right."),
        ("Performer facing left by a window.", "Camera glides smoothly from left to right."),
        ("Performer facing left by a window.", "She tilts her head to the right."),
        ("Soloist facing directly toward the camera.", "She leans her head away from the camera."),
        (
            "Performer facing left by a window.",
            "Sunlight sweeps from left to right across the room.",
        ),
        ("Performer facing left by a window.", "Shadows move from left to right across the wall."),
        ("Duet: lead facing right and partner facing left across table.", "Lead steps right."),
        ("Performer facing camera straight-on.", "She steps backward away from the camera."),
        ("Standing on the left side of the doorway.", "She walks right into the hall."),
    ):
        assert prompts.find_facing_motion_direction_conflict(still, motion) is None, motion

    # Singular hero prop pluralization: positive cases.
    hits = prompts.find_singular_prop_pluralization(
        "Performer holds a brass compass on deck.",
        "She hands over the brass compasses and drops the letters.",
        singular_prop_names=["vintage microphone", "brass compass", "handwritten letter"],
    )
    assert ("brass compass", "compasses") in hits
    assert ("handwritten letter", "letters") in hits
    # Undeclared Frame-1 handheld singular prop (prepositional phrase stops NP capture cleanly!).
    held_hits = prompts.find_singular_prop_pluralization(
        "She grips a porcelain teacup in her hand near the window.",
        "She lifts the teacups toward the light.",
    )
    assert ("teacup", "teacups") in held_hits

    # Negative boundaries: plural props, verb homographs, conjunction/comma splits, eyewear.
    for motion, prop_names in (
        (
            "She watches the rain while adjusting her leather gloves and red shoes.",
            ["pocket watch", "leather gloves", "red shoes"],
        ),
        (
            "The tall guard watches the rain while the silver bell rings; no extra guitars appear.",
            ["pocket watch", "gold ring", "acoustic guitar"],
        ),
        (
            "She holds still and watches the rain; lifts her head, watches the rain.",
            ["pocket watch"],
        ),
        ("She adjusts her glasses and pushes up his glasses softly.", ["wine glass"]),
    ):
        assert (
            prompts.find_singular_prop_pluralization(
                "Scene.", motion, singular_prop_names=prop_names
            )
            == []
        )
    assert ("pocket watch", "watches") in prompts.find_singular_prop_pluralization(
        "Collector holds a pocket watch.",
        "He gathers the pocket watches.",
        singular_prop_names=["pocket watch"],
    )
    assert ("wine glass", "glasses") in prompts.find_singular_prop_pluralization(
        "Host holds a wine glass.",
        "She raises the wine glasses.",
        singular_prop_names=["wine glass"],
    )

    # Wired into mvdirector prompt_lint.lint_shot_prompts.
    s = _shot(
        still="Guitarist facing screen-left holding a vintage microphone.",
        motion="He walks steadily toward screen-right holding two microphones.",
        props=["mic"],
    )
    m = _manifest([s], props=[PropDesign(id="mic", name="vintage microphone", is_plural=False)])
    rules = {
        i.rule
        for i in prompt_lint.lint_shot_prompts(
            m, s, still_prompt=s.still_prompt, motion_prompt=s.motion_prompt
        )
    }
    assert "facing_motion_direction_conflict" in rules
    assert "singular_prop_pluralized_in_motion" in rules


# ---------------------------------------------------------------------------
# 4. Cyclic/Spinner Forensic Rubric, Hand-Anatomy Rubric & Audio Stripping
# ---------------------------------------------------------------------------


def test_forensic_cyclic_spinner_and_hand_anatomy_rubrics() -> None:
    surfaces = (
        vision._FORENSIC_TELLS_RUBRIC,
        vision._SYSTEM,
        vision._BLIND_OBSERVER_SYSTEM,
        vision._BLIND_AUDITOR_SYSTEM,
    )
    for surface in surfaces:
        low = surface.lower()
        assert "cyclic" in low or "rotational" in low
        assert "propellers" in low and "clock hands" in low
    hand_low = vision._HAND_CROP_BATCH_SYSTEM.lower()
    assert "bread-roll" in hand_low
    assert "palm-vs-back chirality" in hand_low
    assert "knuckles" in hand_low and "nails" in hand_low
    assert "only on the back of fingers" in hand_low


def _write_wav(path: Path, samples: np.ndarray, *, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_clip_with_loud_audio(
    path: Path, *, duration: float = 1.5, freq_hz: float = 1000.0, audio_first_dual: bool = False
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if audio_first_dual:
        # Adversarial container: stream 0 = audio, stream 1 = video, stream 2 = second audio.
        cmd += [
            "-f", "lavfi", "-i", f"sine=frequency={freq_hz}:sample_rate=48000:duration={duration}",
            "-f", "lavfi", "-i", f"color=c=navy:s=160x90:r=24:d={duration}",
            "-f", "lavfi", "-i", f"sine=frequency=880:sample_rate=48000:duration={duration}",
            "-map", "0:a", "-map", "1:v", "-map", "2:a",
        ]  # fmt: skip
    else:
        cmd += [
            "-f", "lavfi", "-i", f"color=c=navy:s=160x90:r=24:d={duration}",
            "-f", "lavfi", "-i", f"sine=frequency={freq_hz}:sample_rate=48000:duration={duration}",
        ]  # fmt: skip
    cmd += [
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
        "-shortest", str(path),
    ]  # fmt: skip
    media.run(cmd)
    return path


def _probe_audio_stream_count(path: Path) -> int:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a",
        "-show_entries", "stream=index", "-of", "csv=p=0", str(path),
    ]  # fmt: skip
    out = subprocess.check_output(cmd, text=True)
    return len([line for line in out.splitlines() if line.strip()])


def _decode_audio_rms_and_peak(path: Path) -> tuple[float, float]:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-f", "f32le", "-ac", "1", "-ar", "48000", "pipe:1",
    ]  # fmt: skip
    arr = np.frombuffer(subprocess.check_output(cmd), dtype=np.float32)
    assert arr.size > 0
    return float(np.sqrt(np.mean(arr**2))), float(np.max(np.abs(arr)))


def test_assemble_unconditionally_strips_embedded_clip_audio(tmp_path: Path) -> None:
    proj_root = tmp_path / "av_proj"
    proj_root.mkdir(parents=True, exist_ok=True)
    project = Project(proj_root, ProjectConfig())
    project.config.video.width = 160
    project.config.video.height = 90
    project.config.video.fps = 24
    project.config.video.encoder = "libx264"
    project.config.video.audio_true_peak_guard = False
    project.config.video.duplicate_clip_guard = False
    project.config.video.transition = "blend"
    project.config.video.transition_seconds = 0.25

    # Pure-silence 3.0s master mix + two clips carrying LOUD embedded 1000 Hz audio!
    sr = 48000
    silent_mix = _write_wav(
        proj_root / "inputs" / "mix.wav", np.zeros(sr * 3, dtype=np.float64), sr=sr
    )
    clip1 = _make_clip_with_loud_audio(
        proj_root / "assets" / "videos" / "s001_01.mp4", duration=2.0
    )
    clip2 = _make_clip_with_loud_audio(
        proj_root / "assets" / "videos" / "s002_01.mp4",
        duration=2.0,
        freq_hz=1500.0,
        audio_first_dual=True,
    )
    assert _probe_audio_stream_count(clip1) == 1
    assert _probe_audio_stream_count(clip2) == 2

    # 1. Direct clip_command unconditionally strips audio (-an), including filter_complex branch.
    conformed = tmp_path / "conformed.mp4"
    plan = assemble.ClipPlan(
        shot_id="s001", frames=24, source=clip1, is_video=True, head_handle=0.0
    )
    cmd = assemble.clip_command(plan, conformed, 160, 90, 24)
    assert "-an" in cmd
    media.run(cmd)
    assert _probe_audio_stream_count(conformed) == 0
    mask_png = _write_png(tmp_path / "mask.png", np.full((90, 160, 3), 255, dtype=np.uint8))
    plan_masked = assemble.ClipPlan(
        shot_id="s002", frames=24, source=clip2, is_video=True, head_handle=0.0,
        post_recolor_mask=mask_png, post_recolor_hex="#ff3366",
    )  # fmt: skip
    cmd_masked = assemble.clip_command(plan_masked, tmp_path / "m.mp4", 160, 90, 24)
    assert "-an" in cmd_masked
    media.run(cmd_masked)
    assert _probe_audio_stream_count(tmp_path / "m.mp4") == 0

    # 2. Full assemble() produces a master with ZERO leaked clip audio.
    s1 = _shot("s001", index=0, duration=1.5)
    s2 = _shot("s002", index=1, duration=1.5)
    for s, rel in ((s1, "assets/videos/s001_01.mp4"), (s2, "assets/videos/s002_01.mp4")):
        s.still.status = AssetStatus.PASSED
        s.video.status = AssetStatus.PASSED
        s.video.selected_attempt = 1
        s.video.attempts = [
            Attempt(
                number=1,
                seed=1,
                prompt="p",
                strategy=RetryStrategy.INITIAL,
                path=rel,
                qc=QCReport(passed=True, score=0.95),
            )
        ]
    manifest = _manifest([s1, s2])
    project.config.inputs.mix = str(project.rel(silent_mix))
    project.save_manifest(manifest)

    out_mp4 = assemble.assemble(
        project, manifest, output=proj_root / "outputs" / "master.mp4", force=True
    )
    assert _probe_audio_stream_count(out_mp4) == 1
    rms, peak = _decode_audio_rms_and_peak(out_mp4)
    assert rms < 1e-4 and peak < 1e-3, f"Leaked clip audio detected: rms={rms}, peak={peak}"

    # 3. Explicit shot.sfx_path still blends cleanly while non-SFX clip audio stays stripped.
    t = np.arange(sr, dtype=np.float64) / sr
    sfx_wav = _write_wav(
        proj_root / "inputs" / "rain_sfx.wav", 0.5 * np.sin(2 * np.pi * 440 * t), sr=sr
    )
    s2.sfx_path = str(project.rel(sfx_wav))
    out_sfx = assemble.assemble(
        project, manifest, output=proj_root / "outputs" / "master_sfx.mp4", force=True
    )
    rms_sfx, _ = _decode_audio_rms_and_peak(out_sfx)
    assert rms_sfx > 0.01


def test_adversarial_redos_linear_time_hygiene_and_retry_regexes() -> None:
    huge = ("facing left " * 2000) + ("very " * 4000) + "pour " + ("x" * 20000)
    t0 = time.monotonic()
    prompts.find_facing_motion_direction_conflict(huge, huge)
    prompts.find_singular_prop_pluralization(huge, huge, singular_prop_names=["brass compass"])
    is_complex_timing_or_prop_motion(_shot(motion=huge))
    assert time.monotonic() - t0 < 0.5
