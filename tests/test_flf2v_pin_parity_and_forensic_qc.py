# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for FLF2V static pin, framing parity, redesign escalation, rubrics, and audio strip."""

from __future__ import annotations

import json
import shlex
import subprocess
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
    DefectTag,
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
from mvdirector.planning import prompts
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
    shot_id: str = "s001", *, index: int = 0, shot_type: ShotType = ShotType.BROLL,
    framing: Framing = Framing.MEDIUM,
    still: str = "Raindrops streak across warm lit window glass in a quiet room.",
    motion: str = "Raindrops slide gently down the glass while candle light flickers.",
    camera_move: CameraMove | None = CameraMove.STATIC, duration: float = 3.0, **kw: Any,
) -> Shot:  # fmt: skip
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


def _stamp(shot: Shot, **facts: Any) -> Shot:
    assert shot.spec is not None
    shot.spec.motion_facts = MotionFacts(
        prose_hash=shot_prose_fingerprint(shot.still_prompt, shot.motion_prompt), **facts
    )
    return shot


def _manifest(shots: list[Shot], *, props: list[PropDesign] | None = None) -> Manifest:
    vb = VisualBible(
        style="35mm live action", palette="Warm tungsten", lighting="Soft ambient",
        props=props or [],
    )  # fmt: skip
    return Manifest(
        title="sf78-test", duration=max((s.end for s in shots), default=10.0),
        fps=24, visual_bible=vb, shots=shots,
    )  # fmt: skip


def _write_png(path: Path, arr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)
    return path


def _textured_scene(width: int = 256, height: int = 144, *, seed: int = 7) -> np.ndarray:
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    img = np.stack(
        [
            40.0 + 130.0 * ys + 35.0 * np.sin(xs * 6.0 * np.pi),
            55.0 + 95.0 * (1.0 - ys) + 25.0 * np.cos(ys * 5.0 * np.pi) + 0.0 * xs,
            80.0 + 90.0 * xs + 20.0 * np.sin((xs + ys) * 4.0 * np.pi),
        ],
        axis=-1,
    )
    img[0:22, :, :] = [35, 45, 70]
    img[118:, :, :] = [65, 50, 40]
    img[:, 0:24, 0] += 40.0
    img[:, -24:, 2] += 45.0
    img += np.random.default_rng(seed).normal(0.0, 4.0, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _draw_subject(
    bg: np.ndarray, *, cx: float, cy: float, w_frac: float, h_frac: float
) -> np.ndarray:
    out, (h, w) = bg.copy(), bg.shape[:2]
    x1, x2 = max(0, int((cx - w_frac / 2) * w)), min(w, int((cx + w_frac / 2) * w))
    y1, y2 = max(0, int((cy - h_frac / 2) * h)), min(h, int((cy + h_frac / 2) * h))
    out[y1:y2, x1:x2] = [220, 95, 55]
    return out


def _make_flf2v_workflows(wf_dir: Path) -> dict[str, str]:
    wf_dir.mkdir(parents=True, exist_ok=True)
    n1 = {
        "1": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "9": {"class_type": "Save", "inputs": {}},
    }
    n2 = {**n1, "2": {"class_type": "LoadImage", "inputs": {"image": ""}}}
    img = [{"node": "1", "field": "image"}]
    e_img = [{"node": "2", "field": "image"}]

    def _b(wf: str, inp: dict[str, Any], ext: str, mod: str, caps: list[str]) -> dict[str, Any]:
        return {
            "workflow": wf,
            "inputs": inp,
            "required": list(inp),
            "output": {"node": "9", "extensions": [ext]},
            "profile": {"capabilities": {"modality": mod, "inputs": caps}},
        }

    defs: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
        "i2v": (n1, _b("i2v.json", {"image": img}, ".mp4", "video", ["single_still"])),
        "still_repair": (
            n1,
            _b("still_repair.json", {"reference_image": img}, ".png", "image", ["single_still"]),
        ),
        "flf2v": (
            n2,
            _b(
                "flf2v.json",
                {"image": img, "end_image": e_img},
                ".mp4",
                "video",
                ["single_still", "first_last_frame"],
            ),
        ),
    }
    slots: dict[str, str] = {}
    for slot, (graph, bindings) in defs.items():
        (wf_dir / f"{slot}.json").write_text(json.dumps(graph), encoding="utf-8")
        (wf_dir / f"{slot}.bindings.json").write_text(json.dumps(bindings), encoding="utf-8")
        slots[slot] = f"{slot}.bindings.json"
    return slots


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
    blocked = [
        _shot(shot_type=ShotType.LIPSYNC, motion="Subtle breathing."),
        _shot(requires_audio_input=True, motion="Subtle breathing."),
        _shot(motion="Subject walks steadily down the rainy hallway."),
        _shot(motion="Performer runs across the courtyard."),
        _shot(motion="Slow camera pan left across the room."),
        _shot(motion="Gentle tracking shot following her."),
        _shot(motion="Slow dolly forward toward the desk."),
        _shot(camera_move=CameraMove.SLOW_PUSH_IN, motion="Candle flickers gently."),
        _shot(camera_move=CameraMove.HANDHELD_SUBTLE, motion="Rain beads on glass."),
        _shot(video_role=VideoRole.DANCE_SEQUENCE, motion="Subtle sway."),
        _shot(driving_video="inputs/drive.mp4", motion="Subtle sway."),
        _shot(camera_path_zoom=1.2, motion="Rain beads on glass."),
        _stamp(
            _shot(still="Coupe on coastal road.", motion="Coupes glide along highway."),
            travel=SubjectTravel.TRAVELS,
        ),
    ]
    for candidate in blocked:
        assert not prompts.is_locked_off_non_locomotion_shot(candidate), candidate.motion_prompt


def test_static_pin_per_song_cap_and_retry_override_modality() -> None:
    assert [
        max_static_pinned_shots(n, s) for n, s in ((10, 0.2), (5, 0.2), (4, 0.2), (10, 0.0))
    ] == [2, 1, 0, 0]
    assert max_static_pinned_shots(10, True) == 0  # type: ignore[arg-type]

    shots = [_shot(f"s{i:03d}", index=i - 1, flf2v_static_pin=True) for i in range(1, 11)]
    manifest = _manifest(shots)
    assert evaluate_flf2v_static_pin(shots[0], manifest, max_share=0.20)[0] is True
    assert evaluate_flf2v_static_pin(shots[1], manifest, max_share=0.20)[0] is True
    ok3, reason3 = evaluate_flf2v_static_pin(shots[2], manifest, max_share=0.20)
    assert ok3 is False and "cap" in reason3.lower()

    m5 = _manifest([_shot(f"d{i}", index=i - 1, flf2v_static_pin=(i == 5)) for i in range(1, 6)])
    assert evaluate_flf2v_static_pin(m5.shots[0], m5, max_share=0.20)[0] is False
    m5.shots[4].video.status = AssetStatus.PASSED
    assert evaluate_flf2v_static_pin(m5.shots[0], m5, max_share=0.20)[0] is True

    ov = RetryOverride(flf2v_static_pin=True)
    assert (
        not ov.is_empty() and validate_retry_override_for_kind(AssetKind.VIDEO, ov).flf2v_static_pin
    )
    with pytest.raises(ValueError, match="flf2v_static_pin"):
        validate_retry_override_for_kind(AssetKind.STILL, ov)
    assert sanitize_retry_override_for_kind(AssetKind.STILL, ov) is None
    with pytest.raises(ValueError, match="number"):
        VideoConfig(flf2v_static_pin_max_share=True)  # type: ignore[arg-type]


def test_camera_drift_detector_distinguishes_drift_from_missed_move() -> None:
    def _qc(
        detail: str,
        metrics: dict[str, float] | None = None,
        *,
        name: str = "vision_spec",
        defect_tags: list[DefectTag] | None = None,
    ) -> QCReport:
        chk = CheckResult(
            name=name,
            status=CheckStatus.FAILED,
            hard=True,
            detail=detail,
            metrics=metrics or {},
            defect_tags=defect_tags or [],
        )
        return QCReport(passed=False, score=0.35, checks=[chk])

    assert is_camera_or_framing_drift_failure(
        _qc("Unintended camera zoom-in and framing drift.", defect_tags=[DefectTag.CAMERA_DRIFT])
    )
    assert is_camera_or_framing_drift_failure(_qc("drift", name="camera_stability"))
    assert is_camera_or_framing_drift_failure(_qc("drift", name="framing_drift"))
    assert not is_camera_or_framing_drift_failure(
        _qc("Camera remained static when push-in requested.")
    )
    assert not is_camera_or_framing_drift_failure(
        _qc("Camera stayed static despite pan instruction.")
    )
    assert not is_camera_or_framing_drift_failure(
        _qc("camera drift", {"vision_unverified": 1.0}, defect_tags=[DefectTag.CAMERA_DRIFT])
    )


def test_runner_e2e_flf2v_static_pin_on_drift_and_guardrails(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    proj_root = tmp_path / "proj"
    proj_root.mkdir(parents=True, exist_ok=True)
    project, wf_dir = Project(proj_root, ProjectConfig()), proj_root / "workflows"
    slots = _make_flf2v_workflows(wf_dir)
    project.config.comfy.workflows_dir, project.config.comfy.workflows = str(wf_dir), slots
    project.config.video.flf2v_static_pin_on_drift = True
    project.config.video.flf2v_static_pin_max_share = 0.20  # 1 of 5 shots
    project.config.retry.max_video_attempts = 2
    project.config.retry.diminishing_return_min_delta = 0.0

    s1, s2 = _shot("s001", index=0), _shot("s002", index=1)
    s3 = _shot("s003", index=2, shot_type=ShotType.PERFORMANCE, motion="Walks briskly down pier.")
    s4, s5 = (
        _shot("s004", index=3, shot_type=ShotType.LIPSYNC, motion="Head nod."),
        _shot("s005", index=4),
    )
    for s in (s1, s2, s3, s4, s5):
        rel = f"assets/stills/{s.id}_01.png"
        p = proj_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(sample_png)
        s.still.status, s.still.selected_attempt = AssetStatus.PASSED, 1
        s.still.attempts = [
            Attempt(number=1, seed=1, prompt="p", strategy=RetryStrategy.INITIAL, path=rel)
        ]
        s.video.attempts_allowed = 2
    _write_wav(proj_root / "inputs" / "song.wav", np.zeros(16000, dtype=np.float64), sr=16000)

    manifest = _manifest([s1, s2, s3, s4, s5])
    project.save_manifest(manifest)

    class _RecComfy:
        graphs: list[dict[str, Any]]

        def __init__(self) -> None:
            self.graphs = []

        def upload(self, path: Path) -> str:
            return f"up_{path.name}"

        def run(self, graph: dict[str, Any], _o: Any, dest: Path, **_kw: Any) -> Path:
            self.graphs.append(graph)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(sample_mp4)
            return dest

        def free_memory(self) -> None:
            pass

    class _DriftGate:
        def __init__(self) -> None:
            self.calls: dict[str, int] = {}

        def evaluate(self, _p: Path, shot: Shot, *_a: Any, **_kw: Any) -> QCReport:
            self.calls[shot.id] = self.calls.get(shot.id, 0) + 1
            if self.calls[shot.id] == 1:
                chk = CheckResult(
                    name="vision_spec",
                    status=CheckStatus.FAILED,
                    hard=True,
                    detail="Unintended camera drift.",
                    defect_tags=[DefectTag.CAMERA_DRIFT],
                )
                return QCReport(passed=False, score=0.35, checks=[chk])
            return QCReport(passed=True, score=0.95)

    tmpls = {k: WorkflowTemplate.load(k, wf_dir / b, root=wf_dir) for k, b in slots.items()}
    profs = {k: ResolvedProfile(k, t, t.effective_profile(profile_id=k)) for k, t in tmpls.items()}
    router, comfy = ProfileRouter(profiles=profs), _RecComfy()
    gates: Any = QualityGates(image=MagicMock(), video=_DriftGate(), face_analyzer=None)  # type: ignore[arg-type]
    pol = RetryPolicy(project.config.retry, 7, llm=None)
    runner = ShotRunner(project, manifest, comfy, gates, pol, tmpls, RunBudget(20), router=router)  # type: ignore[arg-type]
    runner.run([AssetKind.VIDEO], shot_ids=["s001", "s002", "s003"])

    assert all(s.video.status is AssetStatus.PASSED for s in (s1, s2, s3))
    pinned_l = [
        s for s in (s1, s2) if s.video.retry_override and s.video.retry_override.flf2v_static_pin
    ]
    assert len(pinned_l) == 1
    pinned, unpinned = pinned_l[0], (s2 if pinned_l[0] is s1 else s1)
    assert pinned.video.attempts[1].params.get("flf2v_static_pin") is True
    assert all("flf2v_static_pin" not in a.params for a in unpinned.video.attempts)
    flf2v_g = [g for g in comfy.graphs if "2" in g]
    assert len(flf2v_g) == 1
    assert flf2v_g[0]["1"]["inputs"]["image"] == f"up_{pinned.id}_01.png"
    assert flf2v_g[0]["2"]["inputs"]["image"] == f"up_{pinned.id}_01.png"
    assert not (s3.video.retry_override and s3.video.retry_override.flf2v_static_pin)

    # Cap-exceeded pin, i2v overrides, target_profile_override, _scan_fallback, routing.rules.
    s5.flf2v_static_pin = True
    runner._shot_video_profiles = {pinned.id: profs["i2v"]}
    assert runner._resolve_profile(pinned, AssetKind.VIDEO).profile_id == "flf2v"  # type: ignore[union-attr]
    assert runner._resolve_profile(s5, AssetKind.VIDEO).profile_id == "i2v"  # type: ignore[union-attr]
    s_ov = _shot("s_ov", index=5, flf2v_static_pin=True, video_profile_override="i2v")
    assert router.resolve(s_ov, AssetKind.VIDEO, static_pin_active=False).profile_id == "i2v"
    assert runner._resolve_profile(s_ov, AssetKind.VIDEO).profile_id == "i2v"  # type: ignore[union-attr]
    assert (
        runner._resolve_profile(pinned, AssetKind.VIDEO, target_profile_override="i2v").profile_id
        == "i2v"
    )  # type: ignore[union-attr]
    alt = ResolvedProfile(
        "alt_i2v", tmpls["i2v"], tmpls["i2v"].effective_profile(profile_id="alt_i2v")
    )
    scan_r = ProfileRouter(profiles={"alt_i2v": alt, "flf2v": profs["flf2v"]})
    assert scan_r.resolve(s5, AssetKind.VIDEO, static_pin_active=False).profile_id == "alt_i2v"
    assert scan_r.resolve(s5, AssetKind.VIDEO, static_pin_active=True).profile_id == "flf2v"
    rules = [
        RoutingRuleConfig(modality="video", requires_first_last=True, profile="flf2v"),
        RoutingRuleConfig(modality="video", requires_first_last=False, profile="i2v"),
    ]
    rule_r = ProfileRouter(profiles=profs, routing=RoutingConfig(rules=rules))
    assert rule_r.resolve(pinned, AssetKind.VIDEO, static_pin_active=True).profile_id == "flf2v"
    assert rule_r.resolve(s5, AssetKind.VIDEO, static_pin_active=False).profile_id == "i2v"
    assert rule_r.resolve(s5, AssetKind.VIDEO).profile_id == "flf2v"
    r_i2v = ShotRunner(
        project,
        manifest,
        comfy,
        gates,
        pol,
        {"i2v": tmpls["i2v"]},
        RunBudget(5),  # type: ignore[arg-type]
        router=ProfileRouter(profiles={"i2v": profs["i2v"]}),
    )
    assert r_i2v._resolve_profile(s5, AssetKind.VIDEO).profile_id == "i2v"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 2. FLF2V Start/End Framing Parity & 2-Frame Locomotion Anchors
# ---------------------------------------------------------------------------


def test_end_frame_framing_parity_allows_locomotion_and_rejects_mismatches() -> None:
    parity, ok, fail = check_end_frame_framing_parity, CheckStatus.PASSED, CheckStatus.FAILED
    bg = _textured_scene()
    start = _draw_subject(bg, cx=0.28, cy=0.55, w_frac=0.14, h_frac=0.38)
    subtle = _draw_subject(bg, cx=0.30, cy=0.54, w_frac=0.14, h_frac=0.38)
    loco_across = _draw_subject(bg, cx=0.72, cy=0.55, w_frac=0.14, h_frac=0.38)
    assert parity(start, subtle, locomotion=False).status is ok
    assert parity(start, loco_across, locomotion=True).status is ok

    studio = np.full((144, 256, 3), 30, dtype=np.uint8)
    near = _draw_subject(studio, cx=0.50, cy=0.55, w_frac=0.18, h_frac=0.56)
    deeper = _draw_subject(studio, cx=0.52, cy=0.52, w_frac=0.10, h_frac=0.28)
    assert parity(near, deeper, locomotion=True).status is ok
    res_scale = parity(near, deeper, locomotion=False)
    assert res_scale.status is fail and "scale" in res_scale.detail

    zoom = np.asarray(
        Image.fromarray(start[36:108, 40:168]).resize((256, 144), Image.Resampling.BILINEAR)
    )
    assert parity(start, zoom, locomotion=False).status is fail
    res_ar = parity(start, np.transpose(start, (1, 0, 2)), locomotion=True)
    assert res_ar.status is fail and "aspect" in res_ar.detail
    assert parity(start, (255 - bg).astype(np.uint8), locomotion=True).status is fail

    class _StubFaces:
        def __init__(self) -> None:
            self.n = 0

        def faces(self, _img: np.ndarray) -> list[Face]:
            self.n += 1
            return [
                Face(height_fraction=0.08 if self.n == 1 else 0.36, confidence=0.95, embedding=None)
            ]

    res_face = parity(start, subtle, locomotion=True, face_analyzer=_StubFaces())  # type: ignore[arg-type]
    assert res_face.status is fail and "face scale" in res_face.detail

    assert parity(start, np.zeros((4, 4, 3), dtype=np.uint8)).status is fail
    nan_img = start.astype(np.float32) / 255.0
    nan_img[10, 10, 0] = np.nan
    assert parity(start, nan_img).status is fail
    assert parity(start.astype(np.float32) / 255.0, subtle.astype(np.float32) / 255.0).status is ok
    assert parity(start[:, :, 0], subtle[:, :, 0]).status is ok


def test_runner_maybe_generate_end_frame_enforces_framing_parity(tmp_path: Path) -> None:
    proj_root = tmp_path / "proj"
    proj_root.mkdir(parents=True, exist_ok=True)
    project, wf_dir = Project(proj_root, ProjectConfig()), proj_root / "workflows"
    slots = _make_flf2v_workflows(wf_dir)
    project.config.comfy.workflows_dir, project.config.comfy.workflows = str(wf_dir), slots
    project.config.video.auto_generate_end_frames = True
    project.config.video.end_frame_framing_parity_guard = True

    bg = _textured_scene()
    start_arr = _draw_subject(bg, cx=0.26, cy=0.55, w_frac=0.14, h_frac=0.38)
    loco_end_arr = _draw_subject(bg, cx=0.72, cy=0.55, w_frac=0.14, h_frac=0.38)
    bad_end_arr = (255 - bg).astype(np.uint8)
    _write_png(proj_root / "assets" / "stills" / "s001_01.png", start_arr)

    class _EndComfy:
        def __init__(self, out_arr: np.ndarray) -> None:
            self.out_arr = out_arr

        def upload(self, path: Path) -> str:
            return path.name

        def run(self, _g: dict[str, Any], _o: Any, dest: Path, **_kw: Any) -> Path:
            return _write_png(dest, self.out_arr)

        def free_memory(self) -> None:
            pass

    tmpls = {k: WorkflowTemplate.load(k, wf_dir / b, root=wf_dir) for k, b in slots.items()}
    gates: Any = QualityGates(image=MagicMock(), video=MagicMock(), face_analyzer=None)
    att = Attempt(
        number=1,
        seed=11,
        prompt="s",
        strategy=RetryStrategy.INITIAL,
        path="assets/stills/s001_01.png",
    )

    def _mk_runner(shot: Shot, arr: np.ndarray) -> ShotRunner:
        pol = RetryPolicy(project.config.retry, 1, None)
        return ShotRunner(
            project, _manifest([shot]), _EndComfy(arr), gates, pol, tmpls, RunBudget(5)
        )  # type: ignore[arg-type]

    shot_bad = _shot(
        shot_type=ShotType.PERFORMANCE, motion="Walks across alley.", requires_first_last_frame=True
    )
    assert (
        _mk_runner(shot_bad, bad_end_arr)._maybe_generate_end_frame(
            shot_bad, start_still_attempt=att
        )
        is None
    )
    assert (
        shot_bad.end_frame_path is None and not (proj_root / "assets/stills/s001_end.png").exists()
    )

    shot_ok = _shot(
        shot_type=ShotType.PERFORMANCE, motion="Walks across alley.", requires_first_last_frame=True
    )
    end_prompt = prompts.compose_end_frame_prompt(_manifest([shot_ok]), shot_ok)
    assert (
        "End-frame moment completing the motion:" in end_prompt and "locomotion path" in end_prompt
    )
    out = _mk_runner(shot_ok, loco_end_arr)._maybe_generate_end_frame(
        shot_ok, start_still_attempt=att
    )
    assert (
        out is not None and out.is_file() and shot_ok.end_frame_path == "assets/stills/s001_end.png"
    )


# ---------------------------------------------------------------------------
# 3. 2-Reroll Shot-Redesign Escalation (Structured MotionFacts) & Planner Cues
# ---------------------------------------------------------------------------


def test_complex_timing_and_prop_motion_escalates_to_redesign_after_two_failures() -> None:
    is_cx = is_complex_timing_or_prop_motion
    s_complex = _stamp(
        _shot(still="Two dancers.", motion="Ribbon exchange mid-turn."),
        complex_prop_or_timing=True,
    )
    assert is_cx(s_complex) == (True, "complex_timing_or_prop_manipulation")
    s_simple = _stamp(
        _shot(shot_type=ShotType.PERFORMANCE, characters=["lead", "partner"], props=["mic"]),
        complex_prop_or_timing=False,
    )
    assert is_cx(s_simple) == (False, None)
    assert is_cx(_shot(shot_type=ShotType.PERFORMANCE, characters=["a", "b"], props=["p"])) == (
        True, "multi_actor_timing",
    )  # fmt: skip
    s_two_props = _stamp(
        _shot(shot_type=ShotType.PERFORMANCE, characters=["lead"], props=["caliper", "watch"]),
        hands_in_frame=True,
    )
    assert is_cx(s_two_props) == (True, "complex_prop_manipulation")
    for non_cx in (
        _shot(shot_type=ShotType.BROLL, characters=["a", "b"], props=["p"]),
        _stamp(
            _shot(shot_type=ShotType.PERFORMANCE, characters=["a", "b"], props=[]),
            hands_in_frame=True,
        ),
        _shot(shot_type=ShotType.PERFORMANCE, characters=["a"], props=["locket"]),
    ):
        assert is_cx(non_cx) == (False, None)

    def _att(n: int, strat: RetryStrategy, qc: QCReport) -> Attempt:
        return Attempt(number=n, seed=n, prompt=f"p{n}", strategy=strat, qc=qc)

    def _prev(cfg: RetryConfig, s: Shot) -> Any:
        return RetryPolicy(cfg, 5, llm=None).preview_plan(s, AssetKind.VIDEO)

    def _qc(name: str, detail: str, score: float = 0.4) -> QCReport:
        chk = CheckResult(name=name, status=CheckStatus.FAILED, hard=True, detail=detail)
        return QCReport(passed=False, score=score, checks=[chk])

    qc_vis = _qc("vision_artifacts", "bad")
    s_complex.video.attempts = [
        _att(1, RetryStrategy.INITIAL, qc_vis),
        _att(2, RetryStrategy.NEW_SEED, qc_vis),
    ]
    ladder = [
        RetryStrategy.NEW_SEED,
        RetryStrategy.NEW_SEED,
        RetryStrategy.REWRITE_PROMPT,
        RetryStrategy.ADJUST_PARAMS,
    ]
    cfg_optout = RetryConfig(
        strategies=ladder, max_identical_prompt_attempts=None, complex_motion_redesign=False
    )
    assert not _prev(cfg_optout, s_complex).propose_cut_redesign

    llm = MagicMock()
    llm.complete_json.return_value = RetryAction(
        camera_move=CameraMove.STATIC, motion_action="Holds ribbon."
    )
    plan = RetryPolicy(RetryConfig(strategies=ladder), 5, llm=llm).prepare(
        s_complex, AssetKind.VIDEO, manifest=_manifest([s_complex])
    )
    assert (
        plan.strategy is RetryStrategy.REWRITE_PROMPT
        and plan.structural_simplify
        and plan.propose_cut_redesign
    )
    assert plan.redesign_suggestion and "Change the shot, not the seed" in plan.redesign_suggestion
    sent = str(llm.complete_json.call_args)
    assert "Change the shot, not the seed" in sent and "before/after cut redesign" in sent

    # Trailing-streak non-double-firing after REWRITE_PROMPT & Attempt 4 advancing to ADJUST_PARAMS.
    s_rw = _stamp(_shot(still="Dancers.", motion="Ribbon exchange."), complex_prop_or_timing=True)
    cfg_no_id = RetryConfig(strategies=ladder, max_identical_prompt_attempts=None)
    s_rw.video.attempts = [
        _att(1, RetryStrategy.INITIAL, qc_vis),
        _att(2, RetryStrategy.REWRITE_PROMPT, qc_vis),
    ]
    assert not _prev(cfg_no_id, s_rw).propose_cut_redesign
    s_rw.video.attempts = [
        _att(1, RetryStrategy.INITIAL, qc_vis),
        _att(2, RetryStrategy.NEW_SEED, qc_vis),
        _att(3, RetryStrategy.REWRITE_PROMPT, qc_vis),
    ]
    plan4 = _prev(cfg_no_id, s_rw)
    assert plan4.strategy is RetryStrategy.ADJUST_PARAMS and not plan4.propose_cut_redesign

    runner = object.__new__(ShotRunner)
    info = runner._infer_exhausted_model_limit(s_complex, AssetKind.VIDEO, s_complex.video)
    assert info is not None and info.category == "complex_timing_or_prop_manipulation"

    qc_ls = _qc("lipsync", "no jaw", score=0.3)
    s_ls = _shot(shot_type=ShotType.LIPSYNC, characters=["lead", "partner"], props=["mic"])
    s_ls.video.attempts = [
        _att(1, RetryStrategy.INITIAL, qc_ls),
        _att(2, RetryStrategy.NEW_SEED, qc_ls),
    ]
    assert not _prev(cfg_no_id, s_ls).propose_cut_redesign
    assert runner._infer_complex_motion_limit(s_ls, list(s_ls.video.attempts)) is None

    s_fb = _shot(shot_type=ShotType.PERFORMANCE, characters=["lead", "partner"], props=["beam"])
    s_fb.video.attempts = list(s_complex.video.attempts)
    plan_nollm = RetryPolicy(cfg_no_id, 5, llm=None).prepare(
        s_fb, AssetKind.VIDEO, manifest=_manifest([s_fb])
    )
    assert plan_nollm.propose_cut_redesign and plan_nollm.redesign_suggestion

    assert len(prompts.SHOTS_SYSTEM.split()) < 600
    assert "Frame-1 facing" in prompts.SHOTS_SYSTEM and "singular" in prompts.SHOTS_SYSTEM.lower()
    assert "complex_prop_or_timing" in prompts.REWRITE_SYSTEM
    assert "complex_prop_or_timing" in prompts.REWRITE_CLEAN_SLATE_SYSTEM


# ---------------------------------------------------------------------------
# 4. Cyclic/Spinner Forensic Rubric, Hand-Anatomy Rubric & Audio Stripping
# ---------------------------------------------------------------------------


def test_forensic_cyclic_spinner_and_hand_anatomy_rubrics() -> None:
    for s in (
        vision._FORENSIC_TELLS_RUBRIC,
        vision._SYSTEM,
        vision._BLIND_OBSERVER_SYSTEM,
        vision._BLIND_AUDITOR_SYSTEM,
    ):
        low = s.lower()
        assert (
            ("cyclic" in low or "rotational" in low)
            and "propellers" in low
            and "clock hands" in low
        )
    hand_low = vision._HAND_CROP_BATCH_SYSTEM.lower()
    keys = (
        "bread-roll",
        "palm-vs-back chirality",
        "knuckles",
        "nails",
        "only on the back of fingers",
    )
    assert all(k in hand_low for k in keys)


def _write_wav(path: Path, samples: np.ndarray, *, sr: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(samples * 32767.0, -32768, 32767).astype("<i2").tobytes())
    return path


def _make_clip_with_loud_audio(
    path: Path, *, duration: float = 1.5, freq_hz: float = 1000.0, audio_first_dual: bool = False
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sine = f"sine=frequency={freq_hz}:sample_rate=48000:duration={duration}"
    col = f"color=c=navy:s=160x90:r=24:d={duration}"
    if audio_first_dual:
        s2 = f"sine=frequency=880:sample_rate=48000:duration={duration}"
        inp = ["-f", "lavfi", "-i", sine, "-f", "lavfi", "-i", col, "-f", "lavfi", "-i", s2]
        inp += shlex.split("-map 0:a -map 1:v -map 2:a")
    else:
        inp = ["-f", "lavfi", "-i", col, "-f", "lavfi", "-i", sine]
    enc = shlex.split("-c:v libx264 -pix_fmt yuv420p -c:a aac -b:a 128k -shortest")
    media.run(["ffmpeg", "-y", "-v", "error", *inp, *enc, str(path)])
    return path


def _probe_audio_stream_count(path: Path) -> int:
    cmd = [
        *shlex.split("ffprobe -v error -select_streams a -show_entries stream=index -of csv=p=0"),
        str(path),
    ]
    return len([ln for ln in subprocess.check_output(cmd, text=True).splitlines() if ln.strip()])


def _decode_audio_rms_and_peak(path: Path) -> tuple[float, float]:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        *shlex.split("-map 0:a:0 -f f32le -ac 1 -ar 48000 pipe:1"),
    ]
    arr = np.frombuffer(subprocess.check_output(cmd), dtype=np.float32)
    assert arr.size > 0
    return float(np.sqrt(np.mean(arr**2))), float(np.max(np.abs(arr)))


def test_assemble_unconditionally_strips_embedded_clip_audio(tmp_path: Path) -> None:
    proj_root = tmp_path / "av_proj"
    proj_root.mkdir(parents=True, exist_ok=True)
    project = Project(proj_root, ProjectConfig())
    v = project.config.video
    v.width, v.height, v.fps, v.encoder = 160, 90, 24, "libx264"
    v.audio_true_peak_guard = v.duplicate_clip_guard = False
    v.transition, v.transition_seconds = "blend", 0.25

    sr = 48000
    silent_mix = _write_wav(proj_root / "inputs/mix.wav", np.zeros(sr * 3, dtype=np.float64), sr=sr)
    clip1 = _make_clip_with_loud_audio(proj_root / "assets/videos/s001_01.mp4", duration=2.0)
    clip2 = _make_clip_with_loud_audio(
        proj_root / "assets/videos/s002_01.mp4", duration=2.0, freq_hz=1500.0, audio_first_dual=True
    )
    assert _probe_audio_stream_count(clip1) == 1 and _probe_audio_stream_count(clip2) == 2

    conformed = tmp_path / "conformed.mp4"
    cmd = assemble.clip_command(
        assemble.ClipPlan("s001", 24, clip1, is_video=True, head_handle=0.0), conformed, 160, 90, 24
    )
    assert "-an" in cmd
    media.run(cmd)
    assert _probe_audio_stream_count(conformed) == 0
    mask_png = _write_png(tmp_path / "mask.png", np.full((90, 160, 3), 255, dtype=np.uint8))
    p2 = assemble.ClipPlan(
        "s002", 24, clip2, is_video=True, head_handle=0.0,
        post_recolor_mask=mask_png, post_recolor_hex="#ff3366",
    )  # fmt: skip
    cmd_masked = assemble.clip_command(p2, tmp_path / "m.mp4", 160, 90, 24)
    assert "-an" in cmd_masked
    media.run(cmd_masked)
    assert _probe_audio_stream_count(tmp_path / "m.mp4") == 0

    s1, s2 = _shot("s001", index=0, duration=1.5), _shot("s002", index=1, duration=1.5)
    qc_ok = QCReport(passed=True, score=0.95)
    for s, rel in ((s1, "assets/videos/s001_01.mp4"), (s2, "assets/videos/s002_01.mp4")):
        s.still.status = s.video.status = AssetStatus.PASSED
        s.video.selected_attempt = 1
        s.video.attempts = [
            Attempt(
                number=1, seed=1, prompt="p", strategy=RetryStrategy.INITIAL, path=rel, qc=qc_ok
            )
        ]
    manifest = _manifest([s1, s2])
    project.config.inputs.mix = str(project.rel(silent_mix))
    project.save_manifest(manifest)

    out_mp4 = assemble.assemble(
        project, manifest, output=proj_root / "outputs/master.mp4", force=True
    )
    assert _probe_audio_stream_count(out_mp4) == 1
    rms, peak = _decode_audio_rms_and_peak(out_mp4)
    assert rms < 1e-4 and peak < 1e-3, f"Leaked clip audio detected: rms={rms}, peak={peak}"

    t = np.arange(sr, dtype=np.float64) / sr
    sfx_wav = _write_wav(
        proj_root / "inputs/rain_sfx.wav", 0.5 * np.sin(2 * np.pi * 440 * t), sr=sr
    )
    s2.sfx_path = str(project.rel(sfx_wav))
    out_sfx = assemble.assemble(
        project, manifest, output=proj_root / "outputs/master_sfx.mp4", force=True
    )
    assert _decode_audio_rms_and_peak(out_sfx)[0] > 0.01
