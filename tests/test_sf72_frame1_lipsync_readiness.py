# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for SF-72: Frame-1 lip-sync readiness gate, pre-onset mouth cue, sustained-vowel cue,
and upper-face vitality static-waiver guard."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from PIL import Image
from pydantic import ValidationError

from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.profiles import PromptDialectSpec
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.config import ImageQCConfig, ProjectConfig
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetState,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    LyricLine,
    Manifest,
    MouthStateMode,
    QCReport,
    RetryStrategy,
    Shot,
    ShotSpec,
    ShotType,
    TimeSpan,
    VisualBible,
    VocalDynamics,
    VocalSustainSpan,
    VocalTurn,
)
from mvdirector.planning import planner, prompts
from mvdirector.planning.compiled import compile_shot_for_qc
from mvdirector.planning.prompt_lint import lint_manifest_prompts
from mvdirector.planning.renderer import (
    render_end_frame_prompt,
    render_motion_prompt_with_report,
    render_still_prompt_with_report,
)
from mvdirector.planning.resolver import (
    ResolveContext,
    compute_pre_onset_silence_seconds,
    resolve_shot_intent,
    shot_overlaps_vocal_sustain,
)
from mvdirector.project import Project
from mvdirector.qc import lipsync
from mvdirector.qc.faces import (
    Face,
    MediaPipeMouthTracker,
    StillFaceReadiness,
    _extract_still_readiness,
    _yaw_deg_from_matrix,
)
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.image import ImageQC
from mvdirector.qc.remote import LocalQCBackends
from mvdirector.qc.video import VideoQC, _waive_static_for_passing_lipsync
from mvdirector.qc.vision import VisionJudge, VisionVerdict
from mvdirector.retry import RetryPolicy, _is_prompt_failure_check


class _StubFaceAnalyzer:
    def __init__(self, faces: list[Face] | None = None) -> None:
        self._faces = faces if faces is not None else [Face(height_fraction=0.32)]

    def faces(self, _image: np.ndarray) -> list[Face]:
        return list(self._faces)


class _StubStillLandmarker:
    def __init__(
        self,
        responses: list[list[StillFaceReadiness]] | None = None,
        *,
        error: Exception | None = None,
        unavailable_reason: str | None = None,
    ) -> None:
        self._responses = list(responses) if responses is not None else []
        self._error = error
        self.unavailable_reason = unavailable_reason
        self.calls = 0
        self.closed = False

    def analyze_still(self, _image: np.ndarray, *, max_faces: int = 1) -> list[StillFaceReadiness]:
        self.calls += 1
        if self._error is not None:
            raise self._error
        if not self._responses:
            return []
        return list(self._responses[min(self.calls - 1, len(self._responses) - 1)])[:max_faces]

    def close(self) -> None:
        self.closed = True


class _CountingVisionLLM:
    def __init__(self) -> None:
        self.calls = 0

    def complete_json(self, **_kwargs: Any) -> VisionVerdict:
        self.calls += 1
        return VisionVerdict(
            spec_match=0.92, artifact_free=0.92, character_match=0.92, issues=[], fix=""
        )


def _make_still_png(path: Path, *, width: int = 1280, height: int = 720, seed: int = 7) -> Path:
    arr = np.random.default_rng(seed).integers(30, 225, size=(height, width, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return path


def _make_shot(
    shot_id: str = "s001",
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.MEDIUM_CLOSE,
    start: float = 0.0,
    end: float = 4.0,
    slice_start: float | None = None,
    slice_end: float | None = None,
    head_handle: float = 0.0,
    mute_spans: list[TimeSpan] | None = None,
    face_visibility: FaceVisibilityMode | None = None,
    mouth_state: MouthStateMode | None = None,
    lock_mouth: bool = False,
    vocal_dynamics: VocalDynamics | None = None,
    characters: list[str] | None = None,
    singers: list[str] | None = None,
    still_scene: str = "Vocalist framed beside warm amber stage lamps.",
    motion_action: str = "Vocalist leans gently forward with steady breathing.",
) -> Shot:
    chars = ["lead"] if characters is None else characters
    sings = (list(chars) if shot_type is ShotType.LIPSYNC else []) if singers is None else singers
    s_start = start - head_handle if slice_start is None else slice_start
    s_end = end if slice_end is None else slice_end
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=end,
        num_frames=97,
        type=shot_type,
        framing=framing,
        character=chars[0] if chars else None,
        characters=chars,
        singers=sings,
        lock_mouth=lock_mouth,
        vocal_dynamics=vocal_dynamics,
        lyrics="carry the light across the silent horizon",
        still_prompt=still_scene,
        motion_prompt=motion_action,
        spec=ShotSpec(
            framing=framing,
            face_visibility=face_visibility,
            mouth_state=mouth_state,
            still_scene=still_scene,
            motion_action=motion_action,
        ),
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=s_start,
            end=s_end,
            head_handle=head_handle,
            mute_spans=list(mute_spans or ()),
        ),
    )


def _make_manifest(
    shots: list[Shot],
    *,
    style: str = "35mm natural live-action cinematography",
    duet: bool = False,
    nonhuman: bool = False,
) -> Manifest:
    lead_app = (
        "hand-crafted felt puppet vocalist with button eyes"
        if nonhuman
        else "vocalist in a structured dark wool jacket"
    )
    chars: dict[str, Character] = {
        "lead": Character(
            name="Jordan", appearance=lead_app, invariants="silver cuff bracelet on left wrist"
        )
    }
    if duet:
        chars["co"] = Character(
            name="Taylor",
            appearance="harmony singer in a tailored olive shirt",
            invariants="gold pendant necklace",
        )
    return Manifest(
        title="Readiness Verification Track",
        duration=16.0,
        fps=24,
        character=chars["lead"],
        characters=chars,
        visual_bible=VisualBible(style=style),
        shots=shots,
    )


def _yaw_matrix(yaw_deg: float) -> np.ndarray:
    rad = math.radians(yaw_deg)
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0], mat[0, 2] = math.cos(rad), math.sin(rad)
    mat[2, 0], mat[2, 2] = -math.sin(rad), math.cos(rad)
    return mat


def _fake_landmarks(
    *, lip_gap: float = 0.01, face_height: float = 0.40, center_x: float = 0.50
) -> list[Any]:
    pts = [SimpleNamespace(x=center_x, y=0.5) for _ in range(160)]
    pts[MediaPipeMouthTracker._FOREHEAD] = SimpleNamespace(x=center_x, y=0.5 - face_height / 2.0)
    pts[MediaPipeMouthTracker._CHIN] = SimpleNamespace(x=center_x, y=0.5 + face_height / 2.0)
    pts[MediaPipeMouthTracker._UPPER_LIP] = SimpleNamespace(x=center_x, y=0.55)
    pts[MediaPipeMouthTracker._LOWER_LIP] = SimpleNamespace(x=center_x, y=0.55 + lip_gap)
    pts[MediaPipeMouthTracker._CENTER] = SimpleNamespace(x=center_x, y=0.50)
    return pts


def _make_qc(
    cfg: ProjectConfig,
    readiness: list[StillFaceReadiness],
    *,
    faces: list[Face] | None = None,
    vision_llm: _CountingVisionLLM | None = None,
) -> ImageQC:
    judge = VisionJudge(vision_llm) if vision_llm is not None else None  # type: ignore[arg-type]
    return ImageQC(
        cfg.qc,
        cfg.video,
        _StubFaceAnalyzer(faces),
        judge,
        face_landmarker=_StubStillLandmarker([readiness]),
    )


def _readiness_check(report: Any) -> CheckResult:
    return next(c for c in report.checks if c.name == "lipsync_still_readiness")


# ---------------------------------------------------------------------------
# 1. Config & Model Validation
# ---------------------------------------------------------------------------


def test_sf72_config_and_vocal_dynamics_validation_and_serialization() -> None:
    cfg = ImageQCConfig()
    assert cfg.lipsync_still_readiness_hard is False
    assert cfg.lipsync_still_pre_onset_silence_min_seconds == pytest.approx(0.15)
    assert cfg.lipsync_still_pre_onset_max_mouth_open == pytest.approx(0.05)
    assert cfg.lipsync_still_max_yaw_deg == pytest.approx(28.0)

    for bad_flag in ("yes", 1):
        with pytest.raises(ValidationError):
            ImageQCConfig(lipsync_still_readiness_hard=bad_flag)  # type: ignore[arg-type]
    for field, bad_vals in (
        ("lipsync_still_pre_onset_silence_min_seconds", (True, False, -0.1, 6.0, math.nan)),
        ("lipsync_still_pre_onset_max_mouth_open", (True, False, 0.0, -0.05, 0.8, math.inf)),
        ("lipsync_still_max_yaw_deg", (True, False, 0.0, -5.0, 95.0, math.nan)),
    ):
        for bad in bad_vals:
            with pytest.raises(ValidationError):
                ImageQCConfig(**{field: bad})  # type: ignore[arg-type]

    dumped_default = VocalDynamics().model_dump()
    assert "pre_onset_silence_seconds" not in dumped_default
    assert "sustained_vowel" not in dumped_default
    dumped_pop = VocalDynamics(pre_onset_silence_seconds=0.35, sustained_vowel=True).model_dump()
    assert dumped_pop["pre_onset_silence_seconds"] == pytest.approx(0.35)
    assert dumped_pop["sustained_vowel"] is True
    for bad_kw in (
        {"pre_onset_silence_seconds": True},
        {"pre_onset_silence_seconds": -0.2},
        {"pre_onset_silence_seconds": math.nan},
        {"sustained_vowel": "true"},
    ):
        with pytest.raises(ValidationError):
            VocalDynamics(**bad_kw)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Pre-onset Silence, Sustained Vowel Overlap & Prompt Rendering
# ---------------------------------------------------------------------------


def test_pre_onset_silence_and_sustained_vowel_computation_across_boundaries() -> None:
    analysis = Analysis(
        duration=16.0,
        tempo_bpm=108.0,
        beats=[0.5 * i for i in range(32)],
        bars=[2.0 * i for i in range(8)],
        bar_intensity=[0.6] * 8,
        vocal_windows=[
            TimeSpan(start=0.45, end=3.5),
            TimeSpan(start=4.0, end=8.0),
            TimeSpan(start=8.2, end=12.0),
        ],
        vocal_sustains=[VocalSustainSpan(start=8.5, end=11.0, peak_energy=0.85, word="away")],
    )

    pre_shot = _make_shot("s_pre", start=0.0, end=4.0, slice_start=0.0, slice_end=4.0)
    assert compute_pre_onset_silence_seconds(pre_shot, analysis) == pytest.approx(0.45)
    assert shot_overlaps_vocal_sustain(pre_shot, analysis) is False

    # Negative head-handle padding before t=0.0 adds to leading silence
    padded = _make_shot("s_pad", start=0.0, end=4.0, head_handle=0.25)
    assert compute_pre_onset_silence_seconds(padded, analysis) == pytest.approx(0.70)

    # Mid-phrase cut -> 0.0s leading silence
    mid = _make_shot("s_mid", start=5.0, end=8.0, slice_start=5.0, slice_end=8.0)
    assert compute_pre_onset_silence_seconds(mid, analysis) == pytest.approx(0.0)

    # Duet mute_spans masking another singer's intro tail exposes 0.50s leading silence
    duet_muted = _make_shot(
        "s_duet",
        start=4.0,
        end=8.0,
        slice_start=3.75,
        slice_end=8.0,
        head_handle=0.25,
        mute_spans=[TimeSpan(start=3.75, end=4.25)],
    )
    assert compute_pre_onset_silence_seconds(duet_muted, analysis) == pytest.approx(0.50)

    # Entire slice silent while vocal_windows exist elsewhere -> full slice duration
    silent = _make_shot("s_sil", start=13.0, end=15.5, slice_start=13.0, slice_end=15.5)
    assert compute_pre_onset_silence_seconds(silent, analysis) == pytest.approx(2.5)

    # Sustained vowel overlap: >= 0.5s triggers, brief 0.2s boundary graze does not
    assert shot_overlaps_vocal_sustain(_make_shot("s_sus", start=8.0, end=10.5), analysis) is True
    assert shot_overlaps_vocal_sustain(_make_shot("s_grz", start=6.0, end=8.7), analysis) is False

    # Fallback timelines (vocal_turns, timed lyric_lines) and empty/None analysis
    base_kw: dict[str, Any] = {
        "duration": 8.0,
        "tempo_bpm": 100.0,
        "beats": [0.0, 1.0, 2.0, 3.0],
        "bars": [0.0, 4.0],
        "bar_intensity": [0.5, 0.5],
        "vocal_windows": [],
    }
    turns_only = Analysis(**base_kw, vocal_turns=[VocalTurn(start=0.3, end=3.0, voice="voice_a")])
    lyrics_only = Analysis(**base_kw, lyric_lines=[LyricLine(text="line", start=0.22, end=2.5)])
    assert compute_pre_onset_silence_seconds(pre_shot, turns_only) == pytest.approx(0.3)
    assert compute_pre_onset_silence_seconds(pre_shot, lyrics_only) == pytest.approx(0.22)
    assert compute_pre_onset_silence_seconds(pre_shot, Analysis(**base_kw)) is None
    assert compute_pre_onset_silence_seconds(pre_shot, None) is None


def test_pre_onset_still_prompt_and_sustained_vowel_motion_prompt_and_linter_clean() -> None:
    pre = _make_shot(
        "s_pre",
        vocal_dynamics=VocalDynamics(
            intensity=0.65, pre_onset_silence_seconds=0.30, sustained_vowel=True
        ),
    )
    mid = _make_shot(
        "s_mid",
        vocal_dynamics=VocalDynamics(
            delivery_regime="belt",
            intensity=0.85,
            pre_onset_silence_seconds=0.0,
            sustained_vowel=False,
        ),
    )
    short = _make_shot("s_short", vocal_dynamics=VocalDynamics(pre_onset_silence_seconds=0.149))
    perf = _make_shot(
        "s_perf",
        shot_type=ShotType.PERFORMANCE,
        vocal_dynamics=VocalDynamics(pre_onset_silence_seconds=0.50, sustained_vowel=True),
    )
    broll = _make_shot(
        "s_broll",
        shot_type=ShotType.BROLL,
        characters=[],
        singers=[],
        vocal_dynamics=VocalDynamics(pre_onset_silence_seconds=0.50, sustained_vowel=True),
    )
    duet = _make_shot(
        "s_duet",
        characters=["lead", "co"],
        singers=["lead", "co"],
        vocal_dynamics=VocalDynamics(pre_onset_silence_seconds=0.25),
    )
    locked = _make_shot(
        "s_lock",
        lock_mouth=True,
        vocal_dynamics=VocalDynamics(pre_onset_silence_seconds=0.0, sustained_vowel=True),
    )
    manifest = _make_manifest([pre, mid, short, perf, broll, duet, locked], duet=True)

    still_pre, _ = render_still_prompt_with_report(
        resolve_shot_intent(manifest, pre, kind=AssetKind.STILL)
    )
    assert "Lips gently closed in a relaxed resting expression." in still_pre
    assert "singing" not in still_pre.lower()

    # Custom threshold & end-frame exclusion
    still_raised, _ = render_still_prompt_with_report(
        resolve_shot_intent(manifest, pre, kind=AssetKind.STILL),
        pre_onset_silence_min_seconds=0.40,
    )
    assert "lips gently closed" not in still_raised.lower()
    end_frame = render_end_frame_prompt(resolve_shot_intent(manifest, pre, kind=AssetKind.STILL))
    assert "lips gently closed" not in end_frame.lower()

    # Mid-phrase, <150ms, PERFORMANCE, and BROLL never force resting closed mouth
    for s in (mid, short, perf, broll):
        text, _ = render_still_prompt_with_report(
            resolve_shot_intent(manifest, s, kind=AssetKind.STILL)
        )
        assert "lips gently closed" not in text.lower()

    # Duet plural wording & governed survival under tight still budget
    still_duet, _ = render_still_prompt_with_report(
        resolve_shot_intent(manifest, duet, kind=AssetKind.STILL)
    )
    assert "All performers' lips gently closed in relaxed resting expressions." in still_duet
    still_tight, _ = render_still_prompt_with_report(
        resolve_shot_intent(manifest, pre, kind=AssetKind.STILL),
        dialect=PromptDialectSpec(still_word_budget=30),
    )
    assert "Lips gently closed in a relaxed resting expression." in still_tight

    # Sustained-vowel motion cue on kept on-camera LIPSYNC shots only
    motion_sus, _ = render_motion_prompt_with_report(
        resolve_shot_intent(manifest, pre, kind=AssetKind.VIDEO)
    )
    assert (
        "Keep mouth smoothly open through the sustained note without closing early or pursing lips."
        in motion_sus
    )
    for s in (mid, perf, locked):
        m_text, _ = render_motion_prompt_with_report(
            resolve_shot_intent(manifest, s, kind=AssetKind.VIDEO)
        )
        assert "sustained note" not in m_text.lower()

    # Tight 45w lipsync dialect preserves @image1 / @video1 / @image2 and governed mouth_state
    dialect_45w = PromptDialectSpec(
        motion_word_budget=45, reference_notation="tags", append_av_lyrics_tag=True
    )
    tight_motion = prompts.compose_motion_prompt(
        manifest,
        pre,
        dialect=dialect_45w,
        bound_references=["reference_image"],
        has_audio_video=True,
    )
    assert all(tok in tight_motion for tok in ("@image1", "@video1", "@image2", "sings naturally"))

    # Prompt linter emits zero contradictory_mouth_state or audio_jargon warnings
    lint_rules = {
        issue.rule
        for issue in lint_manifest_prompts(manifest).issues
        if issue.rule in ("contradictory_mouth_state", "audio_jargon_in_visual_prompt")
    }
    assert not lint_rules


def test_planner_persists_pre_onset_and_sustained_vowel_onto_vocal_dynamics() -> None:
    s0 = _make_shot("s00", start=0.0, end=4.0, slice_start=0.0, slice_end=4.0)
    s1 = _make_shot("s01", start=4.0, end=7.0, slice_start=4.0, slice_end=7.0)
    analysis = Analysis(
        duration=8.0,
        tempo_bpm=96.0,
        beats=[0.625 * i for i in range(13)],
        bars=[0.0, 2.5, 5.0, 7.5],
        bar_intensity=[0.6, 0.7, 0.8, 0.5],
        vocal_windows=[TimeSpan(start=0.40, end=7.0)],
        vocal_sustains=[VocalSustainSpan(start=4.2, end=6.8, peak_energy=0.9, word="stay")],
    )
    manifest = _make_manifest([s0, s1])
    planner._apply_doc2_guards(manifest, ProjectConfig(), analysis, {})
    assert s0.vocal_dynamics is not None
    assert s0.vocal_dynamics.pre_onset_silence_seconds == pytest.approx(0.40)
    assert s0.vocal_dynamics.sustained_vowel is False
    assert s1.vocal_dynamics is not None
    assert s1.vocal_dynamics.pre_onset_silence_seconds == pytest.approx(0.0)
    assert s1.vocal_dynamics.sustained_vowel is True


# ---------------------------------------------------------------------------
# 3. Deterministic Frame-1 Lip-Sync Readiness QC (Faces, WAV, ImageQC, Runner)
# ---------------------------------------------------------------------------


def test_landmark_yaw_and_mouth_extraction_math() -> None:
    for deg in (0.0, 28.0, -35.0, 90.0):
        assert _yaw_deg_from_matrix(_yaw_matrix(deg)) == pytest.approx(deg, abs=1e-4)
    assert _yaw_deg_from_matrix(np.zeros((4, 4))) is None
    assert _yaw_deg_from_matrix(np.full((4, 4), math.nan)) is None
    assert _yaw_deg_from_matrix("invalid") is None

    res = SimpleNamespace(
        face_landmarks=[
            _fake_landmarks(lip_gap=0.02, face_height=0.20, center_x=0.2),
            _fake_landmarks(lip_gap=0.04, face_height=0.50, center_x=0.6),
        ],
        facial_transformation_matrixes=[_yaw_matrix(-40.0), _yaw_matrix(12.0)],
    )
    extracted = _extract_still_readiness(res, max_faces=2)
    assert len(extracted) == 2
    assert extracted[0].face_height_fraction == pytest.approx(0.50)
    assert extracted[0].mouth_openness == pytest.approx(0.08)
    assert extracted[0].yaw_deg == pytest.approx(12.0, abs=1e-3)
    assert extracted[1].yaw_deg == pytest.approx(-40.0, abs=1e-3)

    # Pass-2 adversarial regression: infinite chin must never yield fake 0.0 mouth gap
    inf_face = _fake_landmarks(lip_gap=0.05, face_height=0.40)
    inf_face[MediaPipeMouthTracker._CHIN] = SimpleNamespace(x=0.5, y=float("inf"))
    assert (
        _extract_still_readiness(
            SimpleNamespace(
                face_landmarks=[inf_face], facial_transformation_matrixes=[_yaw_matrix(0.0)]
            ),
            max_faces=1,
        )
        == []
    )


def test_leading_silence_seconds_wav_measurement_and_corrupt_inputs(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False)
    tone = (0.35 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)

    pre_wav = tmp_path / "pre_onset.wav"
    sf.write(str(pre_wav), np.concatenate([np.zeros(int(0.40 * sr), dtype=np.float32), tone]), sr)
    assert lipsync.leading_silence_seconds(pre_wav) == pytest.approx(0.40, abs=0.02)

    mid_wav = tmp_path / "mid_phrase.wav"
    sf.write(str(mid_wav), tone, sr)
    assert lipsync.leading_silence_seconds(mid_wav) == pytest.approx(0.0, abs=0.02)

    stereo_wav = tmp_path / "stereo.wav"
    right = np.concatenate([np.zeros(int(0.25 * sr), dtype=np.float32), tone])
    sf.write(str(stereo_wav), np.stack([np.zeros_like(right), right], axis=1), sr)
    assert lipsync.leading_silence_seconds(stereo_wav) == pytest.approx(0.25, abs=0.02)

    silent_wav = tmp_path / "silent.wav"
    sf.write(str(silent_wav), np.zeros(int(1.2 * sr), dtype=np.float32), sr)
    assert lipsync.leading_silence_seconds(silent_wav) == pytest.approx(1.2, abs=0.02)

    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"not a wav file")
    assert lipsync.leading_silence_seconds(corrupt_wav) is None
    assert lipsync.leading_silence_seconds(tmp_path / "missing.wav") is None
    assert lipsync.leading_silence_seconds(Path("bad\x00path.wav")) is None


def test_image_qc_lipsync_still_readiness_advisory_hard_midphrase_yaw_and_boundaries(
    tmp_path: Path,
) -> None:
    still = _make_still_png(tmp_path / "still.png")
    pre = _make_shot("s_pre", vocal_dynamics=VocalDynamics(pre_onset_silence_seconds=0.35))
    mid = _make_shot("s_mid", vocal_dynamics=VocalDynamics(pre_onset_silence_seconds=0.0))
    tq = _make_shot(
        "s_3q",
        face_visibility=FaceVisibilityMode.THREE_QUARTER,
        vocal_dynamics=VocalDynamics(pre_onset_silence_seconds=0.0),
    )
    perf = _make_shot("s_perf", shot_type=ShotType.PERFORMANCE)
    broll = _make_shot("s_broll", shot_type=ShotType.BROLL, characters=[], singers=[])
    duet = _make_shot(
        "s_duet",
        characters=["lead", "co"],
        singers=["lead", "co"],
        vocal_dynamics=VocalDynamics(pre_onset_silence_seconds=0.30),
    )
    manifest = _make_manifest([pre, mid, tq, perf, broll, duet], duet=True)

    # 1. Advisory default (hard=False): open pre-onset mouth fails check, still passes QC & runs VLM
    cfg_adv = ProjectConfig()
    llm_adv = _CountingVisionLLM()
    rep_adv = _make_qc(cfg_adv, [StillFaceReadiness(0.11, 6.0, 0.35)], vision_llm=llm_adv).evaluate(
        still, pre, manifest, None
    )
    ready_adv = _readiness_check(rep_adv)
    assert ready_adv.status is CheckStatus.FAILED and not ready_adv.hard and ready_adv.weight == 0.0
    assert ready_adv.metrics["mouth_open_failed"] == 1.0
    assert ready_adv.metrics["pre_onset_silence_seconds"] == pytest.approx(0.35)
    assert rep_adv.passed is True and llm_adv.calls == 1
    assert _is_prompt_failure_check(ready_adv) is False
    # Advisory readiness + unrelated sharpness failure must stay on NEW_SEED (not REWRITE_PROMPT)
    policy = RetryPolicy(cfg_adv.retry, cfg_adv.seed, llm=None)
    sharp_fail = CheckResult(name="sharpness", status=CheckStatus.FAILED, hard=False, score=0.0)
    adv_state = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                qc=QCReport(passed=False, score=0.4, checks=[sharp_fail, ready_adv]),
            )
        ]
    )
    assert policy._strategy_for(adv_state) is RetryStrategy.NEW_SEED

    # 2. Hard mode (hard=True): open pre-onset mouth hard-fails & skips VLM (zero LLM spend)
    cfg_hard = ProjectConfig()
    cfg_hard.qc.image.lipsync_still_readiness_hard = True
    llm_hard = _CountingVisionLLM()
    rep_hard = _make_qc(
        cfg_hard, [StillFaceReadiness(0.11, 6.0, 0.35)], vision_llm=llm_hard
    ).evaluate(still, pre, manifest, None)
    ready_hard = _readiness_check(rep_hard)
    assert ready_hard.status is CheckStatus.FAILED and ready_hard.hard is True
    assert not rep_hard.passed and rep_hard.has_hard_failure and llm_hard.calls == 0
    assert _is_prompt_failure_check(ready_hard) is True

    # 3. Mid-phrase cut with expressive open mouth (0.11) + frontal yaw (8 deg) -> PASSES;
    #    missing yaw on mid-phrase cut -> SKIPPED (never false PASSED)
    rep_mid = _make_qc(cfg_hard, [StillFaceReadiness(0.11, 8.0, 0.35)]).evaluate(
        still, mid, manifest, None
    )
    assert rep_mid.passed and _readiness_check(rep_mid).status is CheckStatus.PASSED
    rep_mid_no_yaw = _make_qc(cfg_hard, [StillFaceReadiness(0.11, None, 0.35)]).evaluate(
        still, mid, manifest, None
    )
    assert _readiness_check(rep_mid_no_yaw).status is CheckStatus.SKIPPED

    # 4. Steep head yaw (-36 deg > 28 deg) on mid-phrase LIPSYNC still -> FAILS hard
    rep_yaw = _make_qc(cfg_hard, [StillFaceReadiness(0.02, -36.0, 0.35)]).evaluate(
        still, mid, manifest, None
    )
    ready_yaw = _readiness_check(rep_yaw)
    assert ready_yaw.status is CheckStatus.FAILED and ready_yaw.metrics["head_yaw_failed"] == 1.0

    # 5. Intentional THREE_QUARTER: 33 deg passes relaxed 37.8 deg cap; 45 deg fails;
    #    relaxed config > 45 deg is never clamped tighter on THREE_QUARTER than FRONTAL
    assert (
        _make_qc(cfg_hard, [StillFaceReadiness(0.02, 33.0, 0.35)])
        .evaluate(still, tq, manifest, None)
        .passed
    )
    assert (
        not _make_qc(cfg_hard, [StillFaceReadiness(0.02, 45.0, 0.35)])
        .evaluate(still, tq, manifest, None)
        .passed
    )
    cfg_wide_yaw = ProjectConfig()
    cfg_wide_yaw.qc.image.lipsync_still_readiness_hard = True
    cfg_wide_yaw.qc.image.lipsync_still_max_yaw_deg = 60.0
    rep_tq_60 = _make_qc(cfg_wide_yaw, [StillFaceReadiness(0.02, 52.0, 0.35)]).evaluate(
        still, tq, manifest, None
    )
    assert rep_tq_60.passed and _readiness_check(rep_tq_60).metrics["head_yaw_cap_deg"] == 60.0

    # 6. Pass-1 regression: lipsync_still_max_yaw_deg=90.0 with yaw=0.0 scores 1.0 (not 0.0)
    cfg_90 = ProjectConfig()
    cfg_90.qc.image.lipsync_still_max_yaw_deg = 90.0
    rep_90 = _make_qc(cfg_90, [StillFaceReadiness(0.01, 0.0, 0.35)]).evaluate(
        still, mid, manifest, None
    )
    assert _readiness_check(rep_90).score == pytest.approx(1.0)

    # 7. Duet checks BOTH foreground singers
    rep_duet = _make_qc(
        cfg_hard,
        [StillFaceReadiness(0.01, 5.0, 0.28), StillFaceReadiness(0.01, 34.0, 0.26)],
        faces=[Face(height_fraction=0.28), Face(height_fraction=0.26)],
    ).evaluate(still, duet, manifest, None)
    assert _readiness_check(rep_duet).status is CheckStatus.FAILED
    assert _readiness_check(rep_duet).metrics["faces_inspected"] == 2.0

    # 8. Negative boundaries: non-LIPSYNC omits check; non-human puppet & unavailable skip
    qc_hard = _make_qc(cfg_hard, [StillFaceReadiness(0.11, 6.0, 0.35)])
    for non_lip in (perf, broll):
        assert not any(
            c.name == "lipsync_still_readiness"
            for c in qc_hard.evaluate(still, non_lip, manifest, None).checks
        )
    puppet_manifest = _make_manifest([pre], style="stop-motion felt puppet", nonhuman=True)
    assert _readiness_check(qc_hard.evaluate(still, pre, puppet_manifest, None)).status is (
        CheckStatus.SKIPPED
    )
    qc_unavail = ImageQC(
        cfg_hard.qc,
        cfg_hard.video,
        _StubFaceAnalyzer(),
        None,
        face_landmarker=_StubStillLandmarker(unavailable_reason="mediapipe missing"),
    )
    assert _readiness_check(qc_unavail.evaluate(still, pre, manifest, None)).status is (
        CheckStatus.SKIPPED
    )

    # 9. Standalone WAV fallback when shot.vocal_dynamics is None
    wav_pre = tmp_path / "standalone_pre.wav"
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    samples = np.concatenate(
        [
            np.zeros(int(0.35 * sr), dtype=np.float32),
            (0.4 * np.sin(2 * math.pi * 330 * t)).astype(np.float32),
        ]
    )
    sf.write(str(wav_pre), samples, sr)
    rep_wav = qc_hard.evaluate(still, _make_shot("s_bare"), manifest, None, audio_slice=wav_pre)
    assert _readiness_check(rep_wav).status is CheckStatus.FAILED
    assert _readiness_check(rep_wav).metrics["pre_onset_silence_seconds"] == pytest.approx(
        0.35, abs=0.02
    )

    # 10. close() preserves injected landmarker; local_fallback runs once when mouth is None
    injected = _StubStillLandmarker([])
    ImageQC(cfg_adv.qc, cfg_adv.video, _StubFaceAnalyzer(), None, face_landmarker=injected).close()
    assert injected.closed is False

    fb_calls = 0

    def _fallback() -> LocalQCBackends:
        nonlocal fb_calls
        fb_calls += 1
        return LocalQCBackends(faces=_StubFaceAnalyzer(), mouth=None, scorer=None)

    qc_fb = ImageQC(cfg_adv.qc, cfg_adv.video, None, None, local_fallback=_fallback)
    qc_fb.evaluate(still, pre, manifest, None)
    qc_fb.evaluate(still, pre, manifest, None)
    assert fb_calls == 1


def test_composed_runner_threads_pre_onset_and_sustained_vowel_end_to_end(
    tmp_path: Path,
) -> None:
    """Composed end-to-end ShotRunner test: legacy manifest + analysis.json -> still prompt,
    ImageQC readiness fail+retry with preserved pre_onset_silence_seconds metric, & motion cue."""
    cfg = ProjectConfig(title="SF-72 Composed E2E")
    cfg.qc.vision_enabled = False
    cfg.qc.image.lipsync_still_readiness_hard = True
    cfg.retry.max_attempts = 2
    proj_root = tmp_path / "proj"
    proj_root.mkdir(parents=True, exist_ok=True)
    project = Project(proj_root, cfg)

    shot = _make_shot("s001", start=0.0, end=4.0, slice_start=0.0, slice_end=4.0)
    shot.still.attempts_allowed = 2
    manifest = _make_manifest([shot])
    project.save_analysis(
        Analysis(
            duration=8.0,
            tempo_bpm=100.0,
            beats=[0.6 * i for i in range(13)],
            bars=[0.0, 2.4, 4.8, 7.2],
            bar_intensity=[0.7] * 4,
            vocal_windows=[TimeSpan(start=0.50, end=3.9)],
            vocal_sustains=[VocalSustainSpan(start=1.2, end=3.6, peak_energy=0.88, word="glow")],
        )
    )
    project.save_manifest(manifest)

    graph = {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "length": 0}},
        "3": {"class_type": "EmptyLatentImage", "inputs": {"width": 1280, "height": 720}},
        "4": {"class_type": "KSampler", "inputs": {"seed": 0}},
        "9": {"class_type": "SaveImage", "inputs": {}},
    }
    bindings = WorkflowBindings.model_validate(
        {
            "workflow": "still.json",
            "inputs": {
                "positive_prompt": [{"node": "1", "field": "text"}],
                "negative_prompt": [{"node": "2", "field": "text"}],
                "width": [{"node": "3", "field": "width"}],
                "height": [{"node": "3", "field": "height"}],
                "seed": [{"node": "4", "field": "seed"}],
            },
            "output": {"node": "9", "extensions": [".png"]},
        }
    )
    still_tpl = WorkflowTemplate(name="still", bindings=bindings, graph=graph)
    still_bytes = _make_still_png(tmp_path / "gen.png").read_bytes()

    from tests.conftest import FakeComfy

    fake = FakeComfy(png=still_bytes)
    # Attempt 1: open pre-onset mouth (FAILS hard); Attempt 2: closed resting mouth (PASSES)
    landmarker = _StubStillLandmarker(
        [[StillFaceReadiness(0.12, 4.0, 0.34)], [StillFaceReadiness(0.01, 4.0, 0.34)]]
    )
    gates = QualityGates(
        image=ImageQC(cfg.qc, cfg.video, _StubFaceAnalyzer(), None, face_landmarker=landmarker),
        video=VideoQC(cfg.qc, cfg.video, _StubFaceAnalyzer(), None, None),
        face_analyzer=_StubFaceAnalyzer(),
    )
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(cfg.comfy, transport=fake.transport(), sleep=lambda _: None),
        gates,
        RetryPolicy(cfg.retry, cfg.seed, llm=None),
        {"t2i": still_tpl, "still": still_tpl},
        RunBudget(10),
    )
    runner.run([AssetKind.STILL], shot_ids=["s001"])

    assert len(shot.still.attempts) == 2
    att1, att2 = shot.still.attempts
    assert "Lips gently closed in a relaxed resting expression." in att1.prompt
    assert att1.qc is not None and not att1.qc.passed
    assert _readiness_check(att1.qc).metrics["pre_onset_silence_seconds"] == pytest.approx(0.50)
    assert att2.qc is not None and att2.qc.passed
    assert _readiness_check(att2.qc).metrics["pre_onset_silence_seconds"] == pytest.approx(0.50)

    # Motion prompt compilation in runner context picks up sustained_vowel from analysis
    pre_sec, sus = runner._shot_vocal_timing_context(shot)
    assert pre_sec == pytest.approx(0.50) and sus is True
    resolved_vid = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.VIDEO,
        context=ResolveContext(pre_onset_silence_seconds=pre_sec, sustained_vowel=sus),
    )
    motion_text, _ = render_motion_prompt_with_report(resolved_vid)
    assert "Keep mouth smoothly open through the sustained note" in motion_text


# ---------------------------------------------------------------------------
# 4. Upper-face Vitality Guard on _waive_static_for_passing_lipsync()
# ---------------------------------------------------------------------------


def test_waive_static_for_passing_lipsync_guards_vitality_advisory_and_sf19_keys() -> None:
    def _run(*extra: CheckResult, motion: Any = 0.005, floor: Any = 0.0008) -> CheckResult:
        checks = [
            CheckResult(
                name="temporal",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.0,
                detail="clip is almost static",
            ),
            CheckResult(name="lipsync", status=CheckStatus.PASSED, hard=True, score=0.92),
            *extra,
        ]
        return _waive_static_for_passing_lipsync(
            checks, upper_face_motion=motion, min_upper_face_motion=floor
        )[0]

    # Advisory-mode upper_face_vitality (PASSED + advisory_alert=1.0) blocks waiver
    t_adv = _run(
        CheckResult(
            name="upper_face_vitality",
            status=CheckStatus.PASSED,
            weight=0.0,
            metrics={"upper_face_std": 0.004, "upper_face_min_std": 0.025, "advisory_alert": 1.0},
        )
    )
    assert t_adv.status is CheckStatus.FAILED and t_adv.metrics["vitality_blocked_waiver"] == 1.0

    # Healthy passing upper_face_vitality allows waiver
    t_ok = _run(
        CheckResult(
            name="upper_face_vitality",
            status=CheckStatus.PASSED,
            weight=0.0,
            metrics={"upper_face_std": 0.06, "upper_face_min_std": 0.025, "advisory_alert": 0.0},
        )
    )
    assert t_ok.status is CheckStatus.PASSED and t_ok.metrics["static_waived"] == 1.0

    # SF-19 separated check name & separated brow/blink frozen metrics block waiver
    assert _run(
        CheckResult(name="brow_vitality", status=CheckStatus.FAILED, weight=0.0)
    ).status is (CheckStatus.FAILED)
    t_sf19 = _run(
        CheckResult(
            name="upper_face_vitality",
            status=CheckStatus.PASSED,
            weight=0.0,
            metrics={
                "brow_squint_std": 0.003,
                "brow_squint_min_std": 0.020,
                "eye_blink_std": 0.001,
                "eye_blink_min_std": 0.030,
            },
        )
    )
    assert t_sf19.status is CheckStatus.FAILED and t_sf19.metrics["vitality_blocked_waiver"] == 1.0

    # External healthy blink_rate rescues quiet brows on PASSED check; unblinking stare blocks
    t_blink_ok = _run(
        CheckResult(
            name="upper_face_vitality",
            status=CheckStatus.PASSED,
            weight=0.0,
            metrics={"brow_squint_std": 0.008, "brow_squint_min_std": 0.020},
        ),
        CheckResult(
            name="blink_rate",
            status=CheckStatus.PASSED,
            weight=0.0,
            metrics={"blink_count": 2.0, "advisory_alert": 0.0},
        ),
    )
    assert t_blink_ok.status is CheckStatus.PASSED

    t_unblink = _run(
        CheckResult(
            name="blink_rate",
            status=CheckStatus.PASSED,
            weight=0.0,
            detail="dead unblinking stare",
            metrics={"blink_count": 0.0, "advisory_alert": 1.0},
        )
    )
    assert t_unblink.status is CheckStatus.FAILED

    # Hyper-blink flicker is not a frozen upper face; malformed NaN/bool inputs fail safe
    t_hyper = _run(
        CheckResult(
            name="blink_rate",
            status=CheckStatus.FAILED,
            weight=0.0,
            detail="hyper-blink flicker",
            metrics={"blink_count": 12.0},
        )
    )
    assert t_hyper.status is CheckStatus.PASSED
    assert _run(motion=float("nan"), floor=True).status is CheckStatus.PASSED
    assert _run(motion=False, floor=0.0008).status is CheckStatus.PASSED


# ---------------------------------------------------------------------------
# 5. Stress, Concurrency & Adversarial Tests
# ---------------------------------------------------------------------------


def test_stress_large_analysis_and_concurrent_image_qc(tmp_path: Path) -> None:
    windows = [TimeSpan(start=i * 0.5, end=i * 0.5 + 0.35) for i in range(4000, 0, -1)]
    sustains = [VocalSustainSpan(start=i * 2.0, end=i * 2.0 + 1.2) for i in range(2000)]
    mutes = [TimeSpan(start=i * 1.0, end=i * 1.0 + 0.2) for i in range(400)]
    big_analysis = Analysis(
        duration=2500.0,
        tempo_bpm=120.0,
        beats=[0.5 * i for i in range(100)],
        bars=[2.0 * i for i in range(25)],
        bar_intensity=[0.5] * 25,
        vocal_windows=windows,
        vocal_sustains=sustains,
    )
    shot = _make_shot(
        "s_big", start=10.0, end=14.0, slice_start=10.0, slice_end=14.0, mute_spans=mutes
    )
    assert compute_pre_onset_silence_seconds(shot, big_analysis) == pytest.approx(0.20)
    assert shot_overlaps_vocal_sustain(shot, big_analysis) is True

    still = _make_still_png(tmp_path / "conc.png")
    cfg = ProjectConfig()
    cfg.qc.vision_enabled = False
    cfg.qc.image.lipsync_still_readiness_hard = True
    manifest = _make_manifest([shot])
    compiled = compile_shot_for_qc(manifest, shot, kind=AssetKind.STILL)

    # Non-finite / negative landmarker outputs and runtime errors degrade cleanly to SKIPPED
    for bad_lm in (
        _StubStillLandmarker(
            [[StillFaceReadiness(float("nan"), float("inf")), StillFaceReadiness(-1.0, None)]]
        ),
        _StubStillLandmarker(error=RuntimeError("tflite failure")),
    ):
        qc = ImageQC(cfg.qc, cfg.video, _StubFaceAnalyzer(), None, face_landmarker=bad_lm)
        assert _readiness_check(
            qc.evaluate(still, shot, manifest, None, compiled=compiled)
        ).status is (CheckStatus.SKIPPED)

    # Multi-threaded concurrent ImageQC evaluation stress
    qc_conc = _make_qc(cfg, [StillFaceReadiness(0.02, 10.0, 0.35)])
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(
            pool.map(
                lambda _: qc_conc.evaluate(still, shot, manifest, None, compiled=compiled).passed,
                range(24),
            )
        )
