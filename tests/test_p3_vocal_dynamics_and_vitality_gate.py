# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for PR-W3.3 (P3): vocal dynamics, pure acting cues, OSS upper-face gate & vision rubric."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from mvdirector import media, plugins
from mvdirector.comfy.profiles import PromptDialectSpec
from mvdirector.config import ProjectConfig
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    RetryStrategy,
    Shot,
    ShotSpec,
    ShotType,
    StemAutopsyEvent,
    StemAutopsyReport,
    TimeSpan,
    VideoRole,
    VisualBible,
    VocalDynamics,
)
from mvdirector.planning import planner, prompts
from mvdirector.planning.renderer import _render_singing_mouth_clause
from mvdirector.planning.resolver import ResolvedShotIntent
from mvdirector.qc.faces import Face
from mvdirector.qc.lipsync import SyncMeasurement
from mvdirector.qc.video import VideoQC, _waive_static_for_passing_lipsync, upper_face_motion_median
from mvdirector.qc.vision import _build_specification


def _make_shot(
    shot_id: str = "s00",
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.CLOSE_UP,
    intensity: float = 0.5,
    vocal_dynamics: VocalDynamics | None = None,
    reviewer_approved_still: bool = False,
    face_visibility: FaceVisibilityMode | None = None,
    lock_mouth: bool = False,
    video_role: VideoRole | None = None,
    motion_prompt: str = "Vocalist leans gently toward the microphone across the warm room.",
) -> Shot:
    spec = (
        ShotSpec(
            still_scene="Medium close-up of the vocalist in a studio.",
            motion_action=motion_prompt,
            face_visibility=face_visibility,
        )
        if face_visibility is not None
        else None
    )
    still = AssetState(
        status=AssetStatus.PASSED if reviewer_approved_still else AssetStatus.PENDING,
        selected_attempt=1 if reviewer_approved_still else None,
        reviewer_approved=reviewer_approved_still,
        attempts=(
            [Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p")]
            if reviewer_approved_still
            else []
        ),
    )
    return Shot(
        id=shot_id,
        index=0,
        start=0.0,
        end=4.0,
        num_frames=96,
        type=shot_type,
        framing=framing,
        video_role=video_role,
        character="lead",
        characters=["lead"],
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        intensity=intensity,
        lock_mouth=lock_mouth,
        vocal_dynamics=vocal_dynamics,
        spec=spec,
        still=still,
        lyrics="hold on through the midnight rain",
        still_prompt="Close-up of the vocalist singing.",
        motion_prompt=motion_prompt,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s00.wav", start=0.0, end=4.0, head_handle=0.0
        ),
    )


def _make_manifest(shots: list[Shot]) -> Manifest:
    return Manifest(
        title="Vocal Dynamics Test",
        duration=16.0,
        fps=24,
        character=Character(
            name="Avery",
            appearance="singer in a charcoal coat",
            invariants="silver ring on left hand, crisp charcoal lapel",
        ),
        characters={
            "lead": Character(
                name="Avery",
                appearance="singer in a charcoal coat",
                invariants="silver ring on left hand, crisp charcoal lapel",
            )
        },
        visual_bible=VisualBible(style="cinematic 35mm photography"),
        shots=shots,
    )


def test_vocal_dynamics_planner_classification_tight_45w_budget_and_edge_cases() -> None:
    """Planner persists overlap-weighted VocalDynamics; 45w lipsync dialect never evicts cues."""
    # Strict validation & clean serialization when None (L3)
    with pytest.raises(ValueError):
        VocalDynamics(intensity=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        VocalDynamics(breath_intake="yes")  # type: ignore[arg-type]
    dumped_none = _make_shot("s_none").model_dump()
    assert "vocal_dynamics" not in dumped_none

    # M3: Raspy low-HNR belt cue + tiny 0.05s whisper graze MUST still classify as "belt"!
    perf_shot = _make_shot("s00", shot_type=ShotType.PERFORMANCE, intensity=0.50)
    whisper_shot = _make_shot("s01", shot_type=ShotType.LIPSYNC, intensity=0.20)
    whisper_shot.start, whisper_shot.end = 4.0, 8.0
    vuln_rear = _make_shot(
        "s02",
        shot_type=ShotType.PERFORMANCE,
        face_visibility=FaceVisibilityMode.REAR,
        intensity=0.55,
    )
    vuln_rear.start, vuln_rear.end = 8.0, 12.0
    vuln_lipsync = _make_shot("s03", shot_type=ShotType.LIPSYNC, intensity=0.55)
    vuln_lipsync.start, vuln_lipsync.end = 12.0, 16.0

    analysis = Analysis(
        duration=16.0,
        tempo_bpm=100.0,
        beats=[0.6 * i for i in range(26)],
        bars=[0.0, 2.4, 4.8, 7.2, 9.6, 12.0, 14.4],
        bar_intensity=[0.6] * 7,
        vocal_windows=[TimeSpan(start=0.0, end=16.0)],
        stem_autopsy=StemAutopsyReport(
            events=[
                StemAutopsyEvent(
                    event_id="e_graze",
                    stem="vocals",
                    type="vocal_delivery_regime",
                    audio_start_sec=0.0,
                    audio_end_sec=0.05,
                    visual_trigger_sec=0.0,
                    director_cue="intimate_macro_shallow_dof",
                    layer="performance_and_framing",
                    metrics={"hnr_db": 2.0, "rms_rel_median_db": -5.0},
                ),
                StemAutopsyEvent(
                    event_id="e_raspy_belt",
                    stem="vocals",
                    type="vocal_delivery_regime",
                    audio_start_sec=0.2,
                    audio_end_sec=3.8,
                    visual_trigger_sec=0.2,
                    director_cue="hero_belt_hold_or_slow_pullback",
                    layer="performance_and_framing",
                    metrics={"hnr_db": 3.5, "f0_percentile": 85.0},  # raspy rock belt (low HNR!)
                ),
                StemAutopsyEvent(
                    event_id="e_breath",
                    stem="vocals",
                    type="vocal_breath_intake",
                    audio_start_sec=0.2,
                    audio_end_sec=0.5,
                    visual_trigger_sec=0.1,
                    director_cue="push_tight_closeup",
                    layer="performance_and_framing",
                ),
                StemAutopsyEvent(
                    event_id="e_whisper",
                    stem="vocals",
                    type="vocal_delivery_regime",
                    audio_start_sec=4.5,
                    audio_end_sec=7.5,
                    visual_trigger_sec=4.5,
                    director_cue="intimate_macro_shallow_dof",
                    layer="performance_and_framing",
                    metrics={"hnr_db": 2.5, "rms_rel_median_db": -4.0},
                ),
                StemAutopsyEvent(
                    event_id="e_vuln1",
                    stem="vocals",
                    type="vocal_vulnerability_peak",
                    audio_start_sec=8.5,
                    audio_end_sec=11.0,
                    visual_trigger_sec=8.4,
                    director_cue="lock_unbroken_eyeline",
                    layer="performance_and_framing",
                    editorial_lock=True,
                ),
                StemAutopsyEvent(
                    event_id="e_vuln2",
                    stem="vocals",
                    type="vocal_vulnerability_peak",
                    audio_start_sec=12.5,
                    audio_end_sec=15.0,
                    visual_trigger_sec=12.4,
                    director_cue="lock_unbroken_eyeline",
                    layer="performance_and_framing",
                    editorial_lock=True,
                ),
            ]
        ),
    )

    manifest = _make_manifest([perf_shot, whisper_shot, vuln_rear, vuln_lipsync])
    planner._apply_doc2_guards(manifest, ProjectConfig(), analysis, {})

    assert perf_shot.vocal_dynamics is not None
    assert perf_shot.vocal_dynamics.delivery_regime == "belt"
    assert perf_shot.vocal_dynamics.breath_intake is True
    assert whisper_shot.vocal_dynamics is not None
    assert whisper_shot.vocal_dynamics.delivery_regime == "whisper"
    assert vuln_rear.vocal_dynamics is not None and vuln_rear.vocal_dynamics.vulnerability_peak
    # M2: REAR fallback PERFORMANCE shot must NOT get leaked eye/brow prose in motion_action
    assert vuln_rear.spec is not None
    assert "brows" not in vuln_rear.spec.motion_action
    assert "eyes" not in vuln_rear.spec.motion_action

    # Pure post-plan switch PERFORMANCE -> LIPSYNC works even under tight 45w lipsync dialect (H3)!
    # R1 regression check: with default pin_character_details=True + 9w invariants + belt +
    # breath_intake + vulnerability_peak, @image1, @video1, and @image2 MUST all survive at 45w!
    dialect_45w = PromptDialectSpec(
        motion_word_budget=45,
        reference_notation="tags",
        append_av_lyrics_tag=True,
    )
    perf_shot.type = ShotType.LIPSYNC
    perf_shot.singers = ["lead"]
    perf_shot.vocal_dynamics = VocalDynamics(
        delivery_regime="belt",
        intensity=0.92,
        breath_intake=True,
        vulnerability_peak=True,
    )
    belt_45w = prompts.compose_motion_prompt(
        manifest,
        perf_shot,
        dialect=dialect_45w,
        bound_references=["reference_image"],
        has_audio_video=True,
    )
    assert "lifted brows, expressive eyes, breath, head drive" in belt_45w
    assert "@image1" in belt_45w
    assert "@video1" in belt_45w
    assert "@image2" in belt_45w

    # At standard 60w budget, optional breath_intake & vulnerability_peak modifiers also appear.
    belt_60w = prompts.compose_motion_prompt(
        manifest,
        perf_shot,
        bound_references=["reference_image"],
        has_audio_video=True,
    )
    assert "Visible breath intake." in belt_60w
    assert "Unbroken emotional eye focus." in belt_60w

    whisper_45w = prompts.compose_motion_prompt(manifest, whisper_shot, dialect=dialect_45w)
    assert "soft eyes, gentle brow, subtle breath" in whisper_45w

    vuln_45w = prompts.compose_motion_prompt(manifest, vuln_lipsync, dialect=dialect_45w)
    assert "Unbroken emotional eye focus." in vuln_45w

    # L1: Hidden face visibilities emit base sync only, never eye/brow acting cues
    for hidden_vis in (
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
        FaceVisibilityMode.HANDS_DETAIL,
        FaceVisibilityMode.OBSCURED,
        FaceVisibilityMode.NONE,
    ):
        hidden_intent = ResolvedShotIntent(
            shot_id="s_hid",
            shot_type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
            face_visibility=hidden_vis,
            vocal_dynamics=VocalDynamics(delivery_regime="belt", intensity=0.9),
        )
        clause = _render_singing_mouth_clause(hidden_intent)
        assert "lifted brows" not in clause
        assert clause == "Performer sings naturally in sync with the vocal phrasing."


def test_oss_upper_face_episodic_duet_fallback_and_defensive_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H1/H2/M4/M5: episodic blinks pass, medium-close fallback catches karaoke, duets track."""
    wav_path = tmp_path / "slice.wav"
    sr = 16000
    t = np.linspace(0.0, 4.0, sr * 4, endpoint=False)
    sf.write(str(wav_path), 0.3 * np.sin(2 * np.pi * 440.0 * t), sr)
    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"fake")

    shot = _make_shot(
        "s00",
        shot_type=ShotType.LIPSYNC,
        intensity=0.8,
        vocal_dynamics=VocalDynamics(delivery_regime="belt", intensity=0.8),
    )
    manifest = _make_manifest([shot])

    class _GoodSync:
        def score(self, *_a: Any, **_k: Any) -> SyncMeasurement:
            return SyncMeasurement(correlation=0.92, lag_frames=0, face_presence=1.0)

    class _SoloFaces:
        def faces(self, _img: np.ndarray) -> list[Face]:
            return [Face(height_fraction=0.6, bbox=(12, 8, 52, 56))]

    monkeypatch.setattr(
        media,
        "probe",
        lambda _: media.MediaInfo(duration=4.0, width=1280, height=704, fps=24.0, has_audio=False),
    )
    cfg = ProjectConfig()
    base = np.full((64, 64, 3), 50, dtype=np.uint8)

    # 1. Karaoke mannequin: ONLY lower jaw region (y=40..54) moves, upper face frozen -> FAIL
    karaoke_frames = []
    for idx in range(96):
        fr = base.copy()
        fr[42:52, 24:40] = 50 + (idx % 2) * 2
        karaoke_frames.append(fr)
    assert upper_face_motion_median(karaoke_frames, face_analyzer=_SoloFaces()) == 0.0
    monkeypatch.setattr(media, "extract_frames", lambda *_, **__: karaoke_frames)

    gate_oss = VideoQC(cfg.qc, cfg.video, _SoloFaces(), None, None, lipsync_scorer=_GoodSync())
    report_karaoke = gate_oss.evaluate(clip_path, shot, manifest, wav_path, None)
    temp_karaoke = next(c for c in report_karaoke.checks if c.name == "temporal")
    assert not report_karaoke.passed and report_karaoke.has_hard_failure
    assert temp_karaoke.metrics.get("upper_face_blocked_waiver") == 1.0

    # 2. H2a: Natural episodic blinks + brow lifts (<35% of transitions active, NOT 12Hz strobe!)
    #    Whole-frame median is 0.0 (< 0.0008), yet upper-face episodic metric PASSES!
    episodic_frames = [base.copy() for _ in range(96)]
    for blink_start in (16, 62):
        for off in range(6):
            episodic_frames[blink_start + off][14:22, 20:44] = 58
    for brow_start in (32, 76):
        for off in range(10):
            episodic_frames[brow_start + off][10:16, 18:46] = 56
    um_ep = upper_face_motion_median(episodic_frames, face_analyzer=_SoloFaces(), fps=24.0)
    assert um_ep is not None and um_ep >= cfg.qc.video.static_max_motion
    monkeypatch.setattr(media, "extract_frames", lambda *_, **__: episodic_frames)
    report_ep = gate_oss.evaluate(clip_path, shot, manifest, wav_path, None)
    temp_ep = next(c for c in report_ep.checks if c.name == "temporal")
    assert report_ep.passed and temp_ep.metrics.get("static_waived") == 1.0

    # 3. H2b: MEDIUM_CLOSE karaoke mannequin WITHOUT face_analyzer (mouth moves at y=35%..43%)
    #    Tight fallback band (y=8%..30%) stays strictly above mouth -> scores 0.0 -> FAILS!
    mc_base = np.full((128, 128, 3), 50, dtype=np.uint8)
    mc_karaoke = []
    for idx in range(48):
        fr = mc_base.copy()
        fr[45:56, 48:80] = 50 + (idx % 2) * 10  # y=35%..44% mouth region only!
        mc_karaoke.append(fr)
    um_mc = upper_face_motion_median(mc_karaoke, face_analyzer=None, framing=Framing.MEDIUM_CLOSE)
    assert um_mc == 0.0

    # 4. H1: Multi-face duet where detected[0] swaps order between left & right singers across
    #    frames — spatial clustering tracks each singer separately (never averages into empty wall)
    duet_base = np.full((128, 256, 3), 40, dtype=np.uint8)
    duet_living = []
    duet_one_frozen = []
    for idx in range(48):
        f_both = duet_base.copy()
        f_one = duet_base.copy()
        if 10 <= idx < 22 or 30 <= idx < 42:
            f_both[24:44, 30:80] = 52  # Singer A upper face alive
            f_both[24:44, 176:226] = 52  # Singer B upper face alive
            f_one[24:44, 30:80] = 52  # Singer A alive, Singer B completely frozen!
        duet_living.append(f_both)
        duet_one_frozen.append(f_one)

    class _SwappingDuetFaces:
        def __init__(self) -> None:
            self.calls = 0

        def faces(self, _img: np.ndarray) -> list[Face]:
            self.calls += 1
            f_a = Face(height_fraction=0.5, bbox=(20, 20, 90, 100))
            f_b = Face(height_fraction=0.5, bbox=(166, 20, 236, 100))
            return [f_a, f_b] if self.calls % 2 == 1 else [f_b, f_a]

    um_duet_ok = upper_face_motion_median(
        duet_living, face_analyzer=_SwappingDuetFaces(), expected_singers=2
    )
    assert um_duet_ok is not None and um_duet_ok >= cfg.qc.video.static_max_motion
    um_duet_frozen_b = upper_face_motion_median(
        duet_one_frozen, face_analyzer=_SwappingDuetFaces(), expected_singers=2
    )
    assert um_duet_frozen_b == 0.0

    # 4b. R2 regression: solo singing with frozen foreground lead + moving tiny background extra
    # MUST inspect foreground face only (boxes[0]), NEVER letting background extra waive the lead!
    solo_bg_frames = []
    for idx in range(96):
        fr = np.full((128, 256, 3), 50, dtype=np.uint8)
        if idx % 2 == 1:
            # Tiny background bystander moves subtly (whole-frame diff <0.0008, crop diff >>0.0008)
            # while foreground lead stays completely frozen.
            fr[22:36, 12:28] = 68
        solo_bg_frames.append(fr)

    class _SoloWithBgExtraFaces:
        def faces(self, _img: np.ndarray) -> list[Face]:
            return [
                Face(height_fraction=0.23, bbox=(10, 20, 30, 50)),
                Face(height_fraction=0.84, bbox=(80, 10, 180, 118)),
            ]

    assert (
        upper_face_motion_median(
            solo_bg_frames, face_analyzer=_SoloWithBgExtraFaces(), expected_singers=1
        )
        == 0.0
    )
    monkeypatch.setattr(media, "extract_frames", lambda *_, **__: solo_bg_frames)
    gate_bg = VideoQC(
        cfg.qc,
        cfg.video,
        _SoloWithBgExtraFaces(),
        None,
        None,
        lipsync_scorer=_GoodSync(),
    )
    rep_bg = gate_bg.evaluate(clip_path, shot, manifest, wav_path, None)
    t_bg = next(c for c in rep_bg.checks if c.name == "temporal")
    assert not rep_bg.passed and t_bg.metrics.get("upper_face_blocked_waiver") == 1.0

    # 5. Plugin runs BEFORE static waiver: failing upper_face_vitality blocks waiver on episodic!
    def _failing_vitality(*_a: Any, **_k: Any) -> list[CheckResult]:
        return [
            CheckResult(
                name="upper_face_vitality",
                status=CheckStatus.FAILED,
                hard=False,
                weight=0.0,
                score=0.1,
                detail="frozen upper face",
            )
        ]

    monkeypatch.setattr(plugins, "load_plugin", lambda _grp, _name: _failing_vitality)
    monkeypatch.setattr(media, "extract_frames", lambda *_, **__: episodic_frames)
    gate_plugin = VideoQC(
        cfg.qc,
        cfg.video,
        _SoloFaces(),
        None,
        None,
        lipsync_scorer=_GoodSync(),
        qc_check_plugins=("mock_vitality",),
    )
    report_blocked = gate_plugin.evaluate(clip_path, shot, manifest, wav_path, None)
    temp_blocked = next(c for c in report_blocked.checks if c.name == "temporal")
    assert not report_blocked.passed and temp_blocked.metrics.get("vitality_blocked_waiver") == 1.0

    # 6. M5: Low-intensity (<0.32) legacy shot without vocal_dynamics gets relaxed whisper floor
    legacy_whisper = _make_shot("s_lw", shot_type=ShotType.LIPSYNC, intensity=0.20)
    assert legacy_whisper.vocal_dynamics is None
    monkeypatch.setattr(media, "extract_frames", lambda *_, **__: episodic_frames)
    rep_lw = gate_oss.evaluate(
        clip_path, legacy_whisper, _make_manifest([legacy_whisper]), wav_path, None
    )
    t_lw = next(c for c in rep_lw.checks if c.name == "temporal")
    assert t_lw.metrics["upper_face_floor"] == pytest.approx(
        cfg.qc.video.static_max_motion * 0.70, abs=1e-5
    )

    # 7. M4 & L-P2-1: Defensive handling of malformed/0-channel/complex/int32/float32 frames
    assert upper_face_motion_median([np.zeros((10,), dtype=np.uint8)] * 3) is None
    assert upper_face_motion_median([np.zeros((32, 32, 0), dtype=np.uint8)] * 3) is None
    assert upper_face_motion_median([np.zeros((32, 32, 3), dtype=np.complex64)] * 3) is None
    assert upper_face_motion_median([[[1, 2, 3]]] * 3) is None  # type: ignore[list-item]
    # int32 {0, 1} must NOT be float-scaled to {0, 255} (would falsely look like massive motion)
    int32_tiny = [np.full((32, 32, 3), i % 2, dtype=np.int32) for i in range(6)]
    int32_score = upper_face_motion_median(int32_tiny)
    assert int32_score is not None and int32_score < 0.02
    gray3d = [np.full((32, 32, 1), 40, dtype=np.uint8) for _ in range(4)]
    assert upper_face_motion_median(gray3d) == 0.0
    float_frames = [np.full((32, 32, 3), 0.2, dtype=np.float32) for _ in range(4)]
    assert upper_face_motion_median(float_frames) == 0.0

    class _BadBBoxFaces:
        def faces(self, _img: np.ndarray) -> list[Face]:
            return [Face(height_fraction=0.5, bbox=(float("nan"), 0, 10, 10))]  # type: ignore[arg-type]

    assert upper_face_motion_median(gray3d, face_analyzer=_BadBBoxFaces()) == 0.0

    # Direct helper check
    static_chk = CheckResult(
        name="temporal",
        status=CheckStatus.FAILED,
        hard=True,
        score=0.0,
        detail="clip is almost static",
    )
    sync_chk = CheckResult(name="lipsync", status=CheckStatus.PASSED, hard=True, score=0.95)
    blocked_out = _waive_static_for_passing_lipsync(
        [static_chk, sync_chk], upper_face_motion=0.0001, min_upper_face_motion=0.0008
    )
    assert blocked_out[0].status is CheckStatus.FAILED
    assert blocked_out[0].metrics["upper_face_blocked_waiver"] == 1.0


def test_vision_qc_singing_vitality_full_delta_and_negative_gates() -> None:
    """M1: Singing vitality active in full & delta modes; skipped on lock_mouth/dance/wide."""
    belt_delta = _make_shot(
        "s00",
        shot_type=ShotType.LIPSYNC,
        intensity=0.85,
        vocal_dynamics=VocalDynamics(delivery_regime="belt", intensity=0.85),
        reviewer_approved_still=True,
    )
    whisper_full = _make_shot(
        "s01",
        shot_type=ShotType.LIPSYNC,
        intensity=0.20,
        vocal_dynamics=VocalDynamics(delivery_regime="whisper", intensity=0.20),
        reviewer_approved_still=False,
    )
    perf_shot = _make_shot("s02", shot_type=ShotType.PERFORMANCE, intensity=0.8)
    locked_shot = _make_shot("s03", shot_type=ShotType.LIPSYNC, lock_mouth=True, intensity=0.9)
    dance_shot = _make_shot(
        "s04", shot_type=ShotType.LIPSYNC, video_role=VideoRole.DANCE_SEQUENCE, intensity=0.9
    )
    wide_shot = _make_shot("s05", shot_type=ShotType.LIPSYNC, framing=Framing.WIDE, intensity=0.9)
    manifest = _make_manifest(
        [belt_delta, whisper_full, perf_shot, locked_shot, dance_shot, wide_shot]
    )

    delta_spec = _build_specification(belt_delta, manifest, kind=AssetKind.VIDEO)
    assert "Approved Frame 1 baseline" in delta_spec
    assert "Vocal vitality (frames 2 -> N" in delta_spec
    assert "high-energy belted delivery" in delta_spec

    full_spec = _build_specification(whisper_full, manifest, kind=AssetKind.VIDEO)
    assert "Vocal vitality (frames 2 -> N" in full_spec
    assert "intimate/whisper delivery" in full_spec

    # Stills, non-singing, lock_mouth, MOUTH_HIDDEN_VIDEO_ROLES, and WIDE omit Vocal vitality!
    assert "Vocal vitality" not in _build_specification(belt_delta, manifest, kind=AssetKind.STILL)
    assert "Vocal vitality" not in _build_specification(perf_shot, manifest, kind=AssetKind.VIDEO)
    assert "Vocal vitality" not in _build_specification(locked_shot, manifest, kind=AssetKind.VIDEO)
    assert "Vocal vitality" not in _build_specification(dance_shot, manifest, kind=AssetKind.VIDEO)
    assert "Vocal vitality" not in _build_specification(wide_shot, manifest, kind=AssetKind.VIDEO)
