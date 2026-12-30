# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for SF-82:
1. Frame-1 open-mouth baseline inheritance for approved Performance / lock_mouth video QC.
2. Reusable pre-flight starting-still open-mouth inspection helper.
3. Multi-face lip-sync target-face attribution and closed-mouth variance sanity guarding.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from mvdirector import media
from mvdirector.config import ProjectConfig
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    AudioSlice,
    Character,
    CheckStatus,
    ContinuityMode,
    Framing,
    Manifest,
    QCReport,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
    VocalDynamics,
)
from mvdirector.qc import (
    DEFAULT_STILL_OPEN_MOUTH_THRESHOLD,
    StillOpenMouthReport,
    check_still_open_mouth,
    lipsync,
)
from mvdirector.qc import faces as faces_mod
from mvdirector.qc.faces import Face, IdentityReference, StillFaceReadiness
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.syncnet import StableSyncNetScorer
from mvdirector.qc.video import VideoQC
from mvdirector.qc.vision import VisionJudge, VisionVerdict

# --------------------------------------------------------------------------- helpers


def _make_manifest(
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    multi_cast: bool = True,
    lock_mouth: bool = False,
    reviewer_approved: bool = False,
    accepted_by_reviewer: bool = False,
    continuity: ContinuityMode = ContinuityMode.CUT,
    characters: list[str] | None = None,
    singers: list[str] | None = None,
    style: str = "35mm natural live-action cinematography",
    vocal_dynamics: VocalDynamics | None = None,
    intensity: float = 0.65,
    lead_appearance: str = "Dark tailored jacket, short wavy hair",
) -> tuple[Manifest, Shot]:
    char_map = {"lead_a": Character(name="Vocalist A", appearance=lead_appearance)}
    if multi_cast:
        char_map["lead_b"] = Character(
            name="Performer B", appearance="Olive wool coat, braided hair"
        )
    vis_chars = list(char_map.keys()) if characters is None else list(characters)
    if singers is not None:
        shot_singers = list(singers)
    elif shot_type is ShotType.LIPSYNC and not lock_mouth:
        shot_singers = [vis_chars[0]] if vis_chars else []
    else:
        shot_singers = []
    shot = Shot(
        id="s01",
        index=0,
        start=0.0,
        end=4.0,
        audio_slice=AudioSlice(path="audio/s01.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=96,
        type=shot_type,
        framing=Framing.MEDIUM_CLOSE,
        section="Chorus 1",
        setting="Acoustic Room",
        character=vis_chars[0] if vis_chars else None,
        characters=vis_chars,
        singers=shot_singers,
        lock_mouth=lock_mouth,
        continuity=continuity,
        intensity=intensity,
        vocal_dynamics=vocal_dynamics,
        still_prompt="Performer framed near warm stage lamps in an acoustic room.",
        motion_prompt="Performer shifts posture slowly and breathes naturally.",
        still=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            reviewer_approved=reviewer_approved,
            accepted_by_reviewer=accepted_by_reviewer,
        ),
        video=AssetState(attempts_allowed=4),
    )
    manifest = Manifest(
        title="Studio Session",
        duration=180.0,
        fps=24,
        characters=char_map,
        visual_bible=VisualBible(
            concept="Intimate live studio performance",
            style=style,
            palette="amber and slate",
            lighting="warm tungsten key",
            settings=[SetDesign(name="Acoustic Room", description="Wood-paneled studio")],
        ),
        shots=[shot],
    )
    return manifest, shot


def _write_vocal_wav(
    path: Path, *, duration: float = 4.0, sr: int = 16000
) -> tuple[Path, np.ndarray]:
    t = np.linspace(0.0, duration, int(duration * sr), endpoint=False)
    mod = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 2.0 * t))
    samples = (0.35 * mod * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), samples, sr)
    return path, samples


def _make_frames(n: int = 96, *, h: int = 120, w: int = 160) -> list[np.ndarray]:
    rng = np.random.default_rng(17)
    base = rng.integers(30, 210, size=(h, w, 3), dtype=np.uint8)
    frames: list[np.ndarray] = []
    for i in range(n):
        shifted = np.roll(base, i % 7, axis=1)
        frames.append(shifted)
    return frames


def _write_png(path: Path, *, w: int = 128, h: int = 96, mode: str = "RGB") -> Path:
    rng = np.random.default_rng(5)
    ch = 4 if mode == "RGBA" else (1 if mode == "L" else 3)
    shape = (h, w) if ch == 1 else (h, w, ch)
    arr = rng.integers(20, 230, size=shape, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode=mode).save(path)
    return path


class _StubStillLandmarker:
    def __init__(
        self,
        faces: list[StillFaceReadiness] | None = None,
        *,
        error: Exception | None = None,
        unavailable_reason: str | None = None,
    ) -> None:
        self._faces = list(faces) if faces is not None else []
        self._error = error
        self.unavailable_reason = unavailable_reason
        self.calls = 0

    def analyze_still(self, _image: np.ndarray, *, max_faces: int = 1) -> list[StillFaceReadiness]:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return list(self._faces)[:max_faces]


class _StubMultiScorer:
    def __init__(self, measurements: list[lipsync.SyncMeasurement]) -> None:
        self._measurements = list(measurements)

    def score_all(
        self,
        _frames: list[np.ndarray],
        _fps: float,
        _samples: np.ndarray,
        _sample_rate: int,
        _max_lag_seconds: float,
        max_faces: int = 1,
        **_kwargs: Any,
    ) -> list[lipsync.SyncMeasurement]:
        return list(self._measurements)[:max_faces]

    def score(
        self,
        _frames: list[np.ndarray],
        _fps: float,
        _samples: np.ndarray,
        _sample_rate: int,
        _max_lag_seconds: float,
        max_faces: int = 1,
        **_kwargs: Any,
    ) -> lipsync.SyncMeasurement:
        del max_faces
        return self._measurements[0]


class _StubMouthTracker:
    def __init__(
        self,
        tracks: list[np.ndarray],
        *,
        centers_x: list[float] | None = None,
        boxes: list[tuple[float, float, float, float] | None] | None = None,
        heights: list[float] | None = None,
    ) -> None:
        self._tracks = [np.asarray(t, dtype=np.float64) for t in tracks]
        self.last_track_centers_x = list(centers_x) if centers_x is not None else []
        self.last_track_boxes = list(boxes) if boxes is not None else []
        self.last_track_face_heights = list(heights) if heights is not None else []
        self.last_mouth_box = next((b for b in self.last_track_boxes if b is not None), None)

    def track(self, frames: list[np.ndarray]) -> np.ndarray:
        return self._tracks[0][: len(frames)]

    def track_all(self, frames: list[np.ndarray], max_faces: int = 2) -> list[np.ndarray]:
        return [t[: len(frames)] for t in self._tracks[:max_faces]]


class _StubFaceAnalyzer:
    def __init__(self, faces: list[Face]) -> None:
        self._faces = list(faces)

    def faces(self, _image: np.ndarray) -> list[Face]:
        return list(self._faces)


class _RecordingVisionLLM:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[dict[str, Any]]]] = []

    def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
        self.calls.append((system, content))
        if schema.__name__ == "_BlindObservation":
            return schema(
                people_count=1,
                framing="medium_close",
                subjects="Performer starts with parted lips in frame 1.",
                setting="Warm acoustic studio.",
                props_and_objects="None.",
                artifacts_or_text=[],
                temporal_changes="Mouth posture stays steady with no new jaw opening.",
            )
        return VisionVerdict(
            spec_match=0.90, artifact_free=0.92, character_match=0.90, issues=[], fix=""
        )


# --------------------------------------------------------------------------- 1. Frame-1 inheritance


def test_approved_frame1_performance_video_inherits_baseline_mouth_posture_solo_and_multi() -> None:
    # Multi-character Performance switched from Singing with reviewer_approved Frame 1
    manifest_m, shot_m = _make_manifest(
        shot_type=ShotType.PERFORMANCE,
        multi_cast=True,
        lock_mouth=True,
        reviewer_approved=True,
    )
    spec_m = VisionJudge.specification(shot_m, manifest_m, kind=AssetKind.VIDEO)
    assert "starting mouth posture" in spec_m
    assert "Non-singing performance (frames 2 -> N delta only)" in spec_m
    assert "inherit each performer's baseline mouth posture from the approved Frame 1" in spec_m
    assert "Non-singing performance — mouths closed, nobody singing." not in spec_m

    # Solo Performance with accepted_by_reviewer Frame 1 also inherits Frame-1 mouth posture
    manifest_s, shot_s = _make_manifest(
        shot_type=ShotType.PERFORMANCE,
        multi_cast=False,
        lock_mouth=True,
        accepted_by_reviewer=True,
    )
    spec_s = VisionJudge.specification(shot_s, manifest_s, kind=AssetKind.VIDEO)
    assert "Non-singing performance (frames 2 -> N delta only)" in spec_s
    assert "NOT for a static open or parted mouth already present in Frame 1" in spec_s

    # LIPSYNC with lock_mouth=True on approved Frame 1 also uses delta-only mouth posture rule
    manifest_l, shot_l = _make_manifest(
        shot_type=ShotType.LIPSYNC,
        multi_cast=True,
        lock_mouth=True,
        reviewer_approved=True,
    )
    spec_l = VisionJudge.specification(shot_l, manifest_l, kind=AssetKind.VIDEO)
    assert "Non-singing performance (frames 2 -> N delta only)" in spec_l
    assert "is singing" not in spec_l


def test_frame1_mouth_inheritance_negative_boundaries_and_blind_observer() -> None:
    # Unapproved Performance video in multi-character song retains strict closed-mouth rule
    manifest, unapproved = _make_manifest(
        shot_type=ShotType.PERFORMANCE, multi_cast=True, lock_mouth=True, reviewer_approved=False
    )
    unapproved_spec = VisionJudge.specification(unapproved, manifest, kind=AssetKind.VIDEO)
    assert "Non-singing performance — mouths closed, nobody singing." in unapproved_spec
    assert "frames 2 -> N delta only" not in unapproved_spec

    # Still audit never uses video delta-only mouth posture inheritance
    manifest_st, approved_still = _make_manifest(
        shot_type=ShotType.PERFORMANCE, multi_cast=True, lock_mouth=True, reviewer_approved=True
    )
    still_spec = VisionJudge.specification(approved_still, manifest_st, kind=AssetKind.STILL)
    assert "Non-singing performance — mouths closed, nobody singing." in still_spec
    assert "Approved Frame 1 baseline" not in still_spec

    # CONTINUE handoff does not treat shot.still as an approved Frame-1 baseline
    manifest_c, cont_shot = _make_manifest(
        shot_type=ShotType.PERFORMANCE,
        multi_cast=True,
        lock_mouth=True,
        reviewer_approved=True,
        continuity=ContinuityMode.CONTINUE,
    )
    cont_spec = VisionJudge.specification(cont_shot, manifest_c, kind=AssetKind.VIDEO)
    assert "Approved Frame 1 baseline" not in cont_spec
    assert "Non-singing performance — mouths closed, nobody singing." in cont_spec

    # Solo-in-two-shot LIPSYNC inherits listener baseline on approved Frame 1, strict on unapproved
    m_duo_app, s_duo_app = _make_manifest(
        shot_type=ShotType.LIPSYNC,
        multi_cast=True,
        reviewer_approved=True,
        characters=["lead_a", "lead_b"],
        singers=["lead_a"],
    )
    duo_app_spec = VisionJudge.specification(s_duo_app, m_duo_app, kind=AssetKind.VIDEO)
    assert "ONLY Vocalist A is singing" in duo_app_spec
    assert "inherit Performer B's baseline mouth posture from the approved Frame 1" in duo_app_spec

    s_duo_app.still.reviewer_approved = False
    duo_raw_spec = VisionJudge.specification(s_duo_app, m_duo_app, kind=AssetKind.VIDEO)
    assert "Performer B is listening with mouth closed." in duo_raw_spec

    # Single-pass and Blind-Observer system prompts both encode Frame-1 mouth posture inheritance
    dummy_frames = [np.zeros((24, 24, 3), dtype=np.uint8) for _ in range(3)]
    llm_single = _RecordingVisionLLM()
    VisionJudge(llm_single).judge(dummy_frames, approved_still, manifest_st, AssetKind.VIDEO)  # type: ignore[arg-type]
    sys_single = " ".join(llm_single.calls[0][0].split())
    assert "baseline starting mouth posture" in sys_single
    assert "NOT for a static open or parted mouth already present in Frame 1" in sys_single

    llm_blind = _RecordingVisionLLM()
    VisionJudge(llm_blind, blind_observer=True).judge(  # type: ignore[arg-type]
        dummy_frames, approved_still, manifest_st, AssetKind.VIDEO
    )
    assert len(llm_blind.calls) == 2
    obs_sys = " ".join(llm_blind.calls[0][0].split())
    aud_sys = " ".join(llm_blind.calls[1][0].split())
    assert "baseline starting mouth posture" in obs_sys
    assert "new jaw opening or talking/singing mouth articulation deltas" in obs_sys
    assert "baseline starting mouth posture" in aud_sys


def test_mouth_leak_check_baseline_delta_parity_on_open_and_closed_frame1() -> None:
    cfg = ProjectConfig()
    _, shot = _make_manifest(
        shot_type=ShotType.PERFORMANCE, multi_cast=False, lock_mouth=True, reviewer_approved=True
    )
    frames = _make_frames(60)

    # Static or gently closing open-mouth Frame 1 passes (no new opening delta)
    steady_open = np.linspace(0.10, 0.08, 60)
    qc_steady = VideoQC(cfg.qc, cfg.video, None, _StubMouthTracker([steady_open]), None)
    chk_steady = qc_steady._mouth_leak_check(frames, shot)
    assert chk_steady is not None and chk_steady.status is CheckStatus.PASSED

    # Open-mouth Frame 1 with NEW wider talking articulation across frames 2..N fails hard
    t = np.linspace(0.0, 2.5, 60)
    new_delta_from_open = np.concatenate(
        [np.full(5, 0.09), 0.09 + 0.09 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 2.5 * t[5:]))]
    )
    qc_open_flap = VideoQC(cfg.qc, cfg.video, None, _StubMouthTracker([new_delta_from_open]), None)
    chk_open_flap = qc_open_flap._mouth_leak_check(frames, shot)
    assert chk_open_flap is not None and chk_open_flap.status is CheckStatus.FAILED
    assert chk_open_flap.hard is True

    # Closed-mouth Frame 1 with NEW talking articulation fails hard
    new_delta_from_closed = np.concatenate(
        [np.full(5, 0.01), 0.01 + 0.10 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 2.5 * t[5:]))]
    )
    qc_closed_flap = VideoQC(
        cfg.qc, cfg.video, None, _StubMouthTracker([new_delta_from_closed]), None
    )
    chk_closed_flap = qc_closed_flap._mouth_leak_check(frames, shot)
    assert chk_closed_flap is not None and chk_closed_flap.status is CheckStatus.FAILED
    assert chk_closed_flap.hard is True


# --------------------------------------------------------------------------- 2. Still pre-flight


def test_check_still_open_mouth_functional_multiface_and_boundaries(tmp_path: Path) -> None:
    still_rgb = _write_png(tmp_path / "still_rgb.png", mode="RGB")
    still_rgba = _write_png(tmp_path / "still_rgba.png", mode="RGBA")
    still_gray = _write_png(tmp_path / "still_gray.png", mode="L")

    # Closed mouth passes
    closed_lm = _StubStillLandmarker([StillFaceReadiness(0.02, 2.0, 0.35)])
    rep_closed = check_still_open_mouth(still_rgb, landmarker=closed_lm)
    assert isinstance(rep_closed, StillOpenMouthReport)
    assert rep_closed.available is True
    assert rep_closed.is_open is False
    assert rep_closed.max_mouth_openness == pytest.approx(0.02)
    assert rep_closed.faces_detected == 1
    assert rep_closed.open_face_indices == ()

    # Exact boundary (== 0.05) is closed; just above (> 0.05) is open
    at_cap = check_still_open_mouth(
        still_rgba,
        landmarker=_StubStillLandmarker(
            [StillFaceReadiness(DEFAULT_STILL_OPEN_MOUTH_THRESHOLD, 0.0, 0.35)]
        ),
    )
    assert at_cap.is_open is False
    above_cap = check_still_open_mouth(
        still_gray,
        landmarker=_StubStillLandmarker([StillFaceReadiness(0.051, 0.0, 0.35)]),
    )
    assert above_cap.is_open is True
    assert above_cap.open_face_indices == (0,)
    assert "mouth open on starting still" in above_cap.reason

    # Multi-face duet: second foreground performer open is detected
    duet_lm = _StubStillLandmarker(
        [
            StillFaceReadiness(0.015, 0.0, 0.34),
            StillFaceReadiness(0.112, 0.0, 0.30),
        ]
    )
    rep_duet = check_still_open_mouth(still_rgb, landmarker=duet_lm)
    assert rep_duet.is_open is True
    assert rep_duet.faces_detected == 2
    assert rep_duet.open_face_indices == (1,)
    assert rep_duet.max_mouth_openness == pytest.approx(0.112)

    # Background extra smaller than min_relative_face_scale is ignored
    bg_lm = _StubStillLandmarker(
        [
            StillFaceReadiness(0.01, 0.0, 0.36),
            StillFaceReadiness(0.16, 0.0, 0.09),  # 25% of lead height < 40%
        ]
    )
    rep_bg = check_still_open_mouth(still_rgb, landmarker=bg_lm)
    assert rep_bg.is_open is False
    assert rep_bg.faces_detected == 1

    # Array inputs (uint8 RGB, float [0,1], 2D grayscale) and no-face stylized stills
    arr_f = np.full((32, 32, 3), 0.5, dtype=np.float32)
    rep_arr = check_still_open_mouth(
        arr_f, landmarker=_StubStillLandmarker([StillFaceReadiness(0.08, 0.0, 0.30)])
    )
    assert rep_arr.available is True and rep_arr.is_open is True

    rep_none = check_still_open_mouth(
        np.zeros((32, 32), dtype=np.uint8), landmarker=_StubStillLandmarker([])
    )
    assert rep_none.available is True and rep_none.is_open is False and rep_none.faces_detected == 0

    # Malformed measurement entries are skipped safely
    bad_lm = _StubStillLandmarker(
        [
            StillFaceReadiness(float("nan"), 0.0, 0.3),
            StillFaceReadiness(-0.2, 0.0, 0.3),
            StillFaceReadiness(True, 0.0, 0.3),  # type: ignore[arg-type]
        ]
    )
    rep_bad = check_still_open_mouth(still_rgb, landmarker=bad_lm)
    assert rep_bad.available is True and rep_bad.is_open is False and rep_bad.faces_detected == 0

    # Unavailable / failing landmarker degrades cleanly without raising
    unavail_rep = check_still_open_mouth(
        still_rgb, landmarker=_StubStillLandmarker([], unavailable_reason="missing model")
    )
    assert unavail_rep.available is False and unavail_rep.is_open is False
    err_rep = check_still_open_mouth(
        still_rgb, landmarker=_StubStillLandmarker([], error=RuntimeError("boom"))
    )
    assert err_rep.available is False and err_rep.is_open is False

    # Parameter validation rejects invalid bounds / booleans
    for kwargs in (
        {"threshold": 0.0},
        {"threshold": -0.1},
        {"threshold": 0.9},
        {"threshold": float("nan")},
        {"threshold": True},
        {"max_faces": 0},
        {"max_faces": 9},
        {"max_faces": True},
        {"min_relative_face_scale": -0.1},
        {"min_relative_face_scale": 1.5},
        {"min_relative_face_scale": False},
    ):
        with pytest.raises(ValueError):
            check_still_open_mouth(still_rgb, landmarker=closed_lm, **kwargs)  # type: ignore[arg-type]


def test_check_still_open_mouth_security_and_concurrency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_img = _write_png(tmp_path / "real.png")
    lm = _StubStillLandmarker([StillFaceReadiness(0.12, 0.0, 0.35)])

    # Symlinked image file rejected
    sym_file = tmp_path / "link.png"
    sym_file.symlink_to(real_img)
    rep_sym = check_still_open_mouth(sym_file, landmarker=lm)
    assert rep_sym.available is False and rep_sym.is_open is False
    assert "symlink" in rep_sym.reason.lower()

    # File inside symlinked ancestor directory rejected
    real_dir = tmp_path / "real_dir"
    nested_img = _write_png(real_dir / "nested.png")
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    rep_anc = check_still_open_mouth(sym_dir / nested_img.name, landmarker=lm)
    assert rep_anc.available is False and rep_anc.is_open is False
    assert "symlink" in rep_anc.reason.lower()

    # NUL byte, empty file, corrupt bytes, missing path, directory, bad arrays
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not-a-valid-image")
    for bad_input in (
        f"{real_img}\x00.png",
        tmp_path / "missing.png",
        tmp_path,
        empty,
        corrupt,
        b"raw-bytes",
        np.array([[float("nan"), 0.0], [0.0, 0.0]], dtype=np.float32),
        np.zeros((16, 16), dtype=bool),
        np.zeros((16, 16), dtype=np.complex64),
        np.zeros((16, 16, 5), dtype=np.uint8),
    ):
        rep = check_still_open_mouth(bad_input, landmarker=lm)  # type: ignore[arg-type]
        assert rep.available is False and rep.is_open is False

    # Oversized file and pixel-count bomb rejected cleanly
    monkeypatch.setattr(faces_mod, "_MAX_STILL_PREFLIGHT_BYTES", 8)
    rep_big = check_still_open_mouth(real_img, landmarker=lm)
    assert rep_big.available is False and ("MiB" in rep_big.reason or "exceeds" in rep_big.reason)
    monkeypatch.undo()
    monkeypatch.setattr(faces_mod, "_MAX_STILL_PREFLIGHT_PIXELS", 100)
    rep_px = check_still_open_mouth(real_img, landmarker=lm)
    assert rep_px.available is False and "dimensions" in rep_px.reason
    rep_arr_px = check_still_open_mouth(np.zeros((20, 20, 3), dtype=np.uint8), landmarker=lm)
    assert rep_arr_px.available is False and "dimensions" in rep_arr_px.reason

    # Concurrent pre-flight invocations stay deterministic and race-free
    monkeypatch.undo()

    def _run_one(i: int) -> StillOpenMouthReport:
        val = 0.09 if i % 2 == 0 else 0.02
        return check_still_open_mouth(
            real_img, landmarker=_StubStillLandmarker([StillFaceReadiness(val, 0.0, 0.32)])
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_run_one, range(16)))
    assert all(r.available for r in results)
    assert [r.is_open for r in results] == [i % 2 == 0 for i in range(16)]


# ------------------------------------------------------------------------- 3. Lip-sync attribution


def test_lipsync_attribution_solo_and_multiface_scenarios(tmp_path: Path) -> None:
    wav_path, samples = _write_vocal_wav(tmp_path / "vocal.wav")
    frames = _make_frames(96)
    env = lipsync.envelope_at_fps(samples, 16000, 24.0, len(frames))
    active_mouth = 0.015 + 0.30 * env  # clear singing jaw motion
    closed_mouth = np.full(len(frames), 0.012)
    cfg = ProjectConfig()

    # 3a. Solo shot: cleanly attributed, all metrics finite floats
    manifest_solo, shot_solo = _make_manifest(
        shot_type=ShotType.LIPSYNC, multi_cast=False, characters=["lead_a"], singers=["lead_a"]
    )
    scorer_solo = _StubMultiScorer(
        [
            lipsync.SyncMeasurement(
                correlation=0.86,
                lag_frames=0,
                face_presence=1.0,
                eval_fps=25.0,
                confidence=0.35,
                face_box=(0.30, 0.15, 0.32, 0.38),
                face_height_fraction=0.38,
            )
        ]
    )
    mouth_solo = _StubMouthTracker([active_mouth], centers_x=[0.46])
    qc_solo = VideoQC(cfg.qc, cfg.video, None, mouth_solo, None, lipsync_scorer=scorer_solo)
    checks_solo = qc_solo._lipsync_checks(frames, 24.0, shot_solo, manifest_solo, wav_path)
    sync_solo = next(c for c in checks_solo if c.name == "lipsync")
    assert sync_solo.status is CheckStatus.PASSED
    assert sync_solo.metrics["scored_face_index"] == 0.0
    assert sync_solo.metrics["detected_face_count"] == 1.0
    assert sync_solo.metrics["target_face_matched"] == 1.0
    assert sync_solo.metrics["mouth_open_std"] > 0.01
    assert sync_solo.metrics["mouth_open_delta"] > 0.03
    assert "closed_mouth_anomaly" not in sync_solo.metrics
    assert all(isinstance(v, float) and math.isfinite(v) for v in sync_solo.metrics.values())

    # 3b. Solo-in-two-shot without embeddings: records scored face index/side & unverified match
    manifest_two, shot_two = _make_manifest(
        shot_type=ShotType.LIPSYNC,
        multi_cast=True,
        characters=["lead_a", "lead_b"],
        singers=["lead_a"],
    )
    scorer_two = _StubMultiScorer(
        [
            lipsync.SyncMeasurement(
                correlation=0.18,
                lag_frames=0,
                face_presence=1.0,
                face_box=(0.10, 0.20, 0.24, 0.34),
                face_height_fraction=0.34,
            ),
            lipsync.SyncMeasurement(
                correlation=0.88,
                lag_frames=0,
                face_presence=1.0,
                face_box=(0.66, 0.20, 0.24, 0.34),
                face_height_fraction=0.34,
            ),
        ]
    )
    mouth_two = _StubMouthTracker(
        [closed_mouth, active_mouth],
        centers_x=[0.22, 0.78],
        boxes=[(0.14, 0.42, 0.14, 0.09), (0.70, 0.42, 0.14, 0.09)],
    )
    qc_two = VideoQC(cfg.qc, cfg.video, None, mouth_two, None, lipsync_scorer=scorer_two)
    checks_two = qc_two._lipsync_checks(frames, 24.0, shot_two, manifest_two, wav_path)
    sync_two = next(c for c in checks_two if c.name == "lipsync")
    assert sync_two.status is CheckStatus.PASSED
    assert sync_two.metrics["scored_face_index"] == 1.0
    assert sync_two.metrics["detected_face_count"] == 2.0
    assert sync_two.metrics["target_face_matched"] == 0.0
    assert sync_two.metrics["scored_face_center_x"] == pytest.approx(0.78)
    assert sync_two.metrics["mouth_box_x"] == pytest.approx(0.70)
    assert "face 2/2 (right)" in sync_two.detail
    assert "unverified" in sync_two.detail

    # 3c. Background face scoring high on multi-face shot flags secondary/background attribution
    scorer_bg = _StubMultiScorer(
        [
            lipsync.SyncMeasurement(
                correlation=0.20,
                lag_frames=0,
                face_presence=1.0,
                face_box=(0.15, 0.15, 0.28, 0.40),
                face_height_fraction=0.40,
            ),
            lipsync.SyncMeasurement(
                correlation=0.91,
                lag_frames=0,
                face_presence=1.0,
                face_box=(0.70, 0.25, 0.12, 0.16),  # 40% of lead height -> background
                face_height_fraction=0.16,
            ),
        ]
    )
    mouth_bg = _StubMouthTracker([closed_mouth, active_mouth], centers_x=[0.29, 0.76])
    qc_bg = VideoQC(cfg.qc, cfg.video, None, mouth_bg, None, lipsync_scorer=scorer_bg)
    sync_bg = next(
        c
        for c in qc_bg._lipsync_checks(frames, 24.0, shot_two, manifest_two, wav_path)
        if c.name == "lipsync"
    )
    assert sync_bg.metrics["scored_face_index"] == 1.0
    assert sync_bg.metrics["target_face_matched"] == 0.0
    assert "secondary/background" in sync_bg.detail

    # 3d. Simultaneous duet: bottleneck face attributed cleanly with target_face_matched=1.0
    manifest_duet, shot_duet = _make_manifest(
        shot_type=ShotType.LIPSYNC,
        multi_cast=True,
        characters=["lead_a", "lead_b"],
        singers=["lead_a", "lead_b"],
    )
    scorer_duet = _StubMultiScorer(
        [
            lipsync.SyncMeasurement(
                correlation=0.90,
                lag_frames=0,
                face_presence=1.0,
                face_box=(0.12, 0.20, 0.24, 0.34),
                face_height_fraction=0.34,
            ),
            lipsync.SyncMeasurement(
                correlation=0.76,
                lag_frames=0,
                face_presence=1.0,
                face_box=(0.64, 0.20, 0.24, 0.32),
                face_height_fraction=0.32,
            ),
        ]
    )
    mouth_duet = _StubMouthTracker([active_mouth, active_mouth], centers_x=[0.24, 0.76])
    qc_duet = VideoQC(cfg.qc, cfg.video, None, mouth_duet, None, lipsync_scorer=scorer_duet)
    sync_duet = next(
        c
        for c in qc_duet._lipsync_checks(frames, 24.0, shot_duet, manifest_duet, wav_path)
        if c.name == "lipsync"
    )
    assert sync_duet.status is CheckStatus.PASSED
    assert sync_duet.metrics["scored_face_index"] == 1.0
    assert sync_duet.metrics["detected_face_count"] == 2.0
    assert sync_duet.metrics["target_face_matched"] == 1.0
    assert "bottleneck face 2/2 (right)" in sync_duet.detail


def test_lipsync_embedding_attribution_targets_lead_singer_over_mouthing_listener(
    tmp_path: Path,
) -> None:
    wav_path, samples = _write_vocal_wav(tmp_path / "vocal.wav")
    frames = _make_frames(96)
    env = lipsync.envelope_at_fps(samples, 16000, 24.0, len(frames))
    active_mouth = 0.015 + 0.30 * env
    closed_mouth = np.full(len(frames), 0.012)
    ref_img = _write_png(tmp_path / "lead_ref.png")

    lead_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    listener_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)

    class _EmbFaces:
        def faces(self, image: np.ndarray) -> list[Face]:
            # Reference image (128x96) returns lead_vec; video frames (160x120) return both faces.
            if image.shape[1] == 128:
                return [Face(height_fraction=0.50, embedding=lead_vec, bbox=(20, 10, 100, 90))]
            return [
                Face(height_fraction=0.35, embedding=lead_vec, bbox=(16, 20, 56, 62)),
                Face(height_fraction=0.35, embedding=listener_vec, bbox=(104, 20, 144, 62)),
            ]

    emb_faces = _EmbFaces()
    ref = IdentityReference(emb_faces, [ref_img])
    manifest, shot = _make_manifest(
        shot_type=ShotType.LIPSYNC,
        multi_cast=True,
        characters=["lead_a", "lead_b"],
        singers=["lead_a"],
    )
    # Listener (right, index 1) mouths line with 0.96 while Lead (left, index 0) stays quiet (0.14)
    scorer = _StubMultiScorer(
        [
            lipsync.SyncMeasurement(
                correlation=0.14,
                lag_frames=0,
                face_presence=1.0,
                face_box=(0.10, 0.17, 0.25, 0.35),
                face_height_fraction=0.35,
            ),
            lipsync.SyncMeasurement(
                correlation=0.96,
                lag_frames=0,
                face_presence=1.0,
                face_box=(0.65, 0.17, 0.25, 0.35),
                face_height_fraction=0.35,
            ),
        ]
    )
    mouth = _StubMouthTracker([closed_mouth, active_mouth], centers_x=[0.225, 0.775])
    cfg = ProjectConfig()
    qc = VideoQC(cfg.qc, cfg.video, emb_faces, mouth, None, lipsync_scorer=scorer)
    checks = qc._lipsync_checks(frames, 24.0, shot, manifest, wav_path, reference=ref)
    sync_chk = next(c for c in checks if c.name == "lipsync")
    assert sync_chk.status is CheckStatus.FAILED
    assert sync_chk.metrics["scored_face_index"] == 0.0
    assert sync_chk.metrics["target_face_matched"] == 1.0
    assert sync_chk.metrics["correlation"] == pytest.approx(0.14)
    assert sync_chk.metrics["non_target_best_correlation"] == pytest.approx(0.96)
    assert "matched target vocalist" in sync_chk.detail

    # When the sole singer is NOT visible[0], a lead-only IdentityReference (e.g., remote QC)
    # must NOT misattribute visible[0] (listener) as the target vocalist.
    manifest_b, shot_b = _make_manifest(
        shot_type=ShotType.LIPSYNC,
        multi_cast=True,
        characters=["lead_a", "lead_b"],
        singers=["lead_b"],
    )
    assert ref.is_multi_character is False
    sync_b = next(
        c
        for c in qc._lipsync_checks(frames, 24.0, shot_b, manifest_b, wav_path, reference=ref)
        if c.name == "lipsync"
    )
    assert sync_b.metrics["scored_face_index"] == 1.0
    assert sync_b.metrics["target_face_matched"] == 0.0
    assert "matched target vocalist" not in sync_b.detail


def test_closed_mouth_high_score_anomaly_caps_and_exempts_negative_boundaries(
    tmp_path: Path,
) -> None:
    wav_path, _ = _write_vocal_wav(tmp_path / "vocal.wav")
    frames = _make_frames(96)
    flat_closed = np.full(len(frames), 0.012) + 0.001 * np.sin(np.arange(len(frames)))
    high_scorer = _StubMultiScorer(
        [
            lipsync.SyncMeasurement(
                correlation=0.99,
                lag_frames=2,
                face_presence=1.0,
                eval_fps=25.0,
                confidence=0.45,
                face_box=(0.30, 0.15, 0.30, 0.38),
                face_height_fraction=0.38,
            )
        ]
    )

    # 1. Normal photoreal singing with flat closed mouth & 0.99 raw score -> capped & flagged
    manifest_norm, shot_norm = _make_manifest(
        shot_type=ShotType.LIPSYNC, multi_cast=False, intensity=0.70
    )
    cfg_adv = ProjectConfig()
    cfg_adv.qc.video.lipsync_blocking = False
    qc_adv = VideoQC(
        cfg_adv.qc,
        cfg_adv.video,
        None,
        _StubMouthTracker([flat_closed], centers_x=[0.45]),
        None,
        lipsync_scorer=high_scorer,
    )
    sync_adv = next(
        c
        for c in qc_adv._lipsync_checks(frames, 24.0, shot_norm, manifest_norm, wav_path)
        if c.name == "lipsync"
    )
    assert sync_adv.status is CheckStatus.FAILED
    assert sync_adv.hard is False
    assert sync_adv.metrics["closed_mouth_anomaly"] == 1.0
    assert sync_adv.metrics["raw_correlation"] == pytest.approx(0.99)
    assert sync_adv.metrics["correlation"] < cfg_adv.qc.video.lipsync_min
    assert sync_adv.metrics["sync_delay_source"] == lipsync.SYNC_DELAY_SOURCE_NONE
    assert "effectively closed" in sync_adv.detail

    # Same anomaly with lipsync_blocking=True -> hard failure with capped low score & fix_hint
    cfg_blk = ProjectConfig()
    cfg_blk.qc.video.lipsync_blocking = True
    qc_blk = VideoQC(
        cfg_blk.qc,
        cfg_blk.video,
        None,
        _StubMouthTracker([flat_closed], centers_x=[0.45]),
        None,
        lipsync_scorer=high_scorer,
    )
    sync_blk = next(
        c
        for c in qc_blk._lipsync_checks(frames, 24.0, shot_norm, manifest_norm, wav_path)
        if c.name == "lipsync"
    )
    assert sync_blk.status is CheckStatus.FAILED and sync_blk.hard is True
    assert sync_blk.score is not None and sync_blk.score < 0.5
    assert sync_blk.fix_hint is not None

    # 2. Negative boundary: whisper vocal delivery -> NOT flagged
    manifest_w, shot_w = _make_manifest(
        shot_type=ShotType.LIPSYNC,
        multi_cast=False,
        vocal_dynamics=VocalDynamics(delivery_regime="whisper", intensity=0.22),
        intensity=0.22,
    )
    sync_w = next(
        c
        for c in qc_blk._lipsync_checks(frames, 24.0, shot_w, manifest_w, wav_path)
        if c.name == "lipsync"
    )
    assert sync_w.status is CheckStatus.PASSED
    assert "closed_mouth_anomaly" not in sync_w.metrics

    # 3. Negative boundary: soft low-intensity normal vocal -> NOT flagged
    manifest_soft, shot_soft = _make_manifest(
        shot_type=ShotType.LIPSYNC, multi_cast=False, intensity=0.25
    )
    sync_soft = next(
        c
        for c in qc_blk._lipsync_checks(frames, 24.0, shot_soft, manifest_soft, wav_path)
        if c.name == "lipsync"
    )
    assert sync_soft.status is CheckStatus.PASSED
    assert "closed_mouth_anomaly" not in sync_soft.metrics

    # 4. Negative boundary: sustained held open vowel (p95=0.14 >= 0.045) -> NOT flagged
    held_vowel = np.full(len(frames), 0.14) + 0.002 * np.sin(np.arange(len(frames)))
    qc_held = VideoQC(
        cfg_blk.qc,
        cfg_blk.video,
        None,
        _StubMouthTracker([held_vowel], centers_x=[0.45]),
        None,
        lipsync_scorer=high_scorer,
    )
    sync_held = next(
        c
        for c in qc_held._lipsync_checks(frames, 24.0, shot_norm, manifest_norm, wav_path)
        if c.name == "lipsync"
    )
    assert sync_held.status is CheckStatus.PASSED
    assert "closed_mouth_anomaly" not in sync_held.metrics

    # 5. Negative boundary: stylized / non-human character -> NOT flagged
    manifest_sty, shot_sty = _make_manifest(
        shot_type=ShotType.LIPSYNC,
        multi_cast=False,
        style="Hand-crafted stop-motion claymation animation",
        lead_appearance="Felt puppet vocalist with button eyes",
        intensity=0.80,
    )
    sync_sty = next(
        c
        for c in qc_blk._lipsync_checks(frames, 24.0, shot_sty, manifest_sty, wav_path)
        if c.name == "lipsync"
    )
    assert sync_sty.status is CheckStatus.PASSED
    assert "closed_mouth_anomaly" not in sync_sty.metrics

    # 6. Negative boundary: unreliable / missing landmarks (all NaN) -> NOT flagged
    nan_track = np.full(len(frames), np.nan)
    qc_nan = VideoQC(
        cfg_blk.qc,
        cfg_blk.video,
        None,
        _StubMouthTracker([nan_track], centers_x=[0.45]),
        None,
        lipsync_scorer=high_scorer,
    )
    sync_nan = next(
        c
        for c in qc_nan._lipsync_checks(frames, 24.0, shot_norm, manifest_norm, wav_path)
        if c.name == "lipsync"
    )
    assert sync_nan.status is CheckStatus.PASSED
    assert "closed_mouth_anomaly" not in sync_nan.metrics

    # 7. Spatial non-misattribution: scored LEFT (no landmarks), listener RIGHT closed
    manifest_two, shot_two = _make_manifest(
        shot_type=ShotType.LIPSYNC,
        multi_cast=True,
        characters=["lead_a", "lead_b"],
        singers=["lead_a"],
    )
    scorer_left = _StubMultiScorer(
        [
            lipsync.SyncMeasurement(
                correlation=0.92,
                lag_frames=0,
                face_presence=1.0,
                face_box=(0.08, 0.20, 0.22, 0.34),  # center_x = 0.19 (left)
                face_height_fraction=0.34,
            ),
            lipsync.SyncMeasurement(
                correlation=0.10,
                lag_frames=0,
                face_presence=1.0,
                face_box=(0.68, 0.20, 0.22, 0.34),  # center_x = 0.79 (right)
                face_height_fraction=0.34,
            ),
        ]
    )
    # Mouth tracker only detected the RIGHT listener's closed mouth (cx=0.79)
    mouth_right_only = _StubMouthTracker([flat_closed], centers_x=[0.79])
    qc_spatial = VideoQC(
        cfg_blk.qc, cfg_blk.video, None, mouth_right_only, None, lipsync_scorer=scorer_left
    )
    sync_spatial = next(
        c
        for c in qc_spatial._lipsync_checks(frames, 24.0, shot_two, manifest_two, wav_path)
        if c.name == "lipsync"
    )
    assert sync_spatial.status is CheckStatus.PASSED
    assert "closed_mouth_anomaly" not in sync_spatial.metrics
    assert "mouth_open_std" not in sync_spatial.metrics

    # 8. Shoulder-to-shoulder two-shot: scored face (cx=0.35, w=0.26) has no landmarks while
    #    adjacent listener (cx=0.60, distance 0.25) is closed -> must NOT misattribute listener.
    scorer_adj = _StubMultiScorer(
        [
            lipsync.SyncMeasurement(
                correlation=0.90,
                lag_frames=0,
                face_presence=1.0,
                face_box=(0.22, 0.18, 0.26, 0.34),  # center_x = 0.35
                face_height_fraction=0.34,
            ),
            lipsync.SyncMeasurement(
                correlation=0.12,
                lag_frames=0,
                face_presence=1.0,
                face_box=(0.47, 0.18, 0.26, 0.34),  # center_x = 0.60
                face_height_fraction=0.34,
            ),
        ]
    )
    qc_adj = VideoQC(
        cfg_blk.qc,
        cfg_blk.video,
        None,
        _StubMouthTracker([flat_closed], centers_x=[0.60]),
        None,
        lipsync_scorer=scorer_adj,
    )
    sync_adj = next(
        c
        for c in qc_adj._lipsync_checks(frames, 24.0, shot_two, manifest_two, wav_path)
        if c.name == "lipsync"
    )
    assert sync_adj.status is CheckStatus.PASSED
    assert "closed_mouth_anomaly" not in sync_adj.metrics
    assert "mouth_open_std" not in sync_adj.metrics


def test_syncnet_propagates_face_box_and_video_qc_evaluate_roundtrip_and_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav_path, samples = _write_vocal_wav(tmp_path / "vocal.wav", duration=2.0)
    frames = _make_frames(50)

    # StableSyncNetScorer attaches normalized face_box & face_height_fraction per tracked face
    two_faces = _StubFaceAnalyzer(
        [
            Face(height_fraction=0.35, bbox=(16, 20, 56, 62)),  # left
            Face(height_fraction=0.30, bbox=(104, 24, 140, 60)),  # right
        ]
    )

    def _fake_encoder(v_win: np.ndarray, a_win: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = min(len(v_win), len(a_win))
        emb = np.zeros((n, 8), dtype=np.float32)
        emb[:, 0] = 1.0
        return emb, emb

    scorer = StableSyncNetScorer(face_analyzer=two_faces, _encoder=_fake_encoder)
    try:
        ms = scorer.score_all(frames, 25.0, samples, 16000, max_lag_seconds=0.2, max_faces=2)
    finally:
        scorer.close()
    assert len(ms) == 2
    assert ms[0].face_box is not None and ms[1].face_box is not None
    assert ms[0].face_box[0] < ms[1].face_box[0]
    assert ms[0].face_center_x == pytest.approx(0.225, abs=0.01)
    assert ms[1].face_center_x == pytest.approx(0.7625, abs=0.01)
    assert ms[0].face_height_fraction == pytest.approx(0.35, abs=0.01)
    assert ms[1].face_height_fraction == pytest.approx(0.30, abs=0.01)

    # Full VideoQC.evaluate() roundtrip serializes cleanly through StrictModel QCReport
    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(width=160, height=120, fps=24.0, duration=4.2, has_audio=False),
    )
    full_frames = _make_frames(96)
    monkeypatch.setattr(media, "extract_frames", lambda _p, _w: full_frames)

    cfg = ProjectConfig()
    cfg.qc.vision_enabled = False
    cfg.video.width = 160
    cfg.video.height = 120
    manifest, shot = _make_manifest(
        shot_type=ShotType.LIPSYNC,
        multi_cast=True,
        characters=["lead_a", "lead_b"],
        singers=["lead_a"],
    )
    flat_closed = np.full(len(full_frames), 0.010)
    vqc = VideoQC(
        cfg.qc,
        cfg.video,
        two_faces,
        _StubMouthTracker([flat_closed, flat_closed], centers_x=[0.225, 0.76]),
        None,
        lipsync_scorer=_StubMultiScorer(
            [
                lipsync.SyncMeasurement(
                    correlation=0.95,
                    lag_frames=0,
                    face_presence=1.0,
                    face_box=(0.10, 0.17, 0.25, 0.35),
                    face_height_fraction=0.35,
                ),
                lipsync.SyncMeasurement(
                    correlation=0.20,
                    lag_frames=0,
                    face_presence=1.0,
                    face_box=(0.65, 0.20, 0.225, 0.30),
                    face_height_fraction=0.30,
                ),
            ]
        ),
    )
    report = vqc.evaluate(tmp_path / "clip.mp4", shot, manifest, wav_path, None)
    reloaded = QCReport.model_validate_json(report.model_dump_json())
    sync_chk = next(c for c in reloaded.checks if c.name == "lipsync")
    assert sync_chk.status is CheckStatus.FAILED
    assert sync_chk.metrics["closed_mouth_anomaly"] == 1.0
    assert sync_chk.metrics["scored_face_index"] == 0.0
    assert sync_chk.metrics["detected_face_count"] == 2.0

    # QualityGates.close() invokes VideoQC.close() cleanly and lazy tracker never mutates _mouth
    closed_flag = {"called": False}

    class _OwnedMouth:
        def track(self, _frames: list[np.ndarray]) -> np.ndarray:
            return np.zeros(0)

        def close(self) -> None:
            closed_flag["called"] = True

    vqc_lazy = VideoQC(cfg.qc, cfg.video, None, None, None)
    vqc_lazy._lazy_mouth = _OwnedMouth()
    assert vqc_lazy._mouth is None
    assert vqc_lazy._resolve_mouth_tracker() is vqc_lazy._lazy_mouth
    assert vqc_lazy._mouth is None
    gates = QualityGates(image=None, video=vqc_lazy, face_analyzer=None)  # type: ignore[arg-type]
    gates.close()
    assert closed_flag["called"] is True
    assert vqc_lazy._lazy_mouth is None


def test_qa_audit_malformed_measurements_none_landmarker_and_concurrent_video_qc(
    tmp_path: Path,
) -> None:
    # Buggy landmarker returning None degrades cleanly
    still = _write_png(tmp_path / "still.png")

    class _NoneLandmarker:
        def analyze_still(self, _image: np.ndarray, *, max_faces: int = 1) -> Any:
            del max_faces
            return None

    rep_none = check_still_open_mouth(still, landmarker=_NoneLandmarker())
    assert rep_none.available is False and rep_none.is_open is False

    # measure_vocal_mouth_activity handles empty, silent, negative, and NaN arrays cleanly
    assert lipsync.measure_vocal_mouth_activity(np.array([]), np.array([])) is None
    assert lipsync.measure_vocal_mouth_activity(np.zeros(20), np.zeros(20)) is None
    env_ok = np.full(20, 0.25)
    assert lipsync.measure_vocal_mouth_activity(np.full(20, np.nan), env_ok) is None
    assert lipsync.measure_vocal_mouth_activity(np.full(20, -0.1), env_ok) is None

    # Steady-volume multi-phrase singing separated by breath pauses registers active articulation
    env_phrases = np.zeros(72, dtype=np.float64)
    env_phrases[6:24] = 0.35
    env_phrases[36:54] = 0.35
    mouth_phrases = 0.1 * env_phrases
    act_phrases = lipsync.measure_vocal_mouth_activity(mouth_phrases, env_phrases)
    assert act_phrases is not None
    assert act_phrases.std > 0.01 and act_phrases.delta >= 0.03

    # Post-vocal silent tail jaw opening cannot mask a closed mouth during the vocal span
    mouth_tail_only = np.full(72, 0.010, dtype=np.float64)
    mouth_tail_only[62:] = 0.15
    act_tail = lipsync.measure_vocal_mouth_activity(mouth_tail_only, env_phrases)
    assert act_tail is not None
    assert act_tail.std < 0.002 and act_tail.delta < 0.005 and act_tail.p95 < 0.02

    # Malformed SyncMeasurement (NaN/zero face_box, bool/NaN face_height_fraction) never crashes
    wav_path, samples = _write_vocal_wav(tmp_path / "vocal.wav")
    frames = _make_frames(96)
    env = lipsync.envelope_at_fps(samples, 16000, 24.0, len(frames))
    active_mouth = 0.015 + 0.30 * env
    closed_mouth = np.full(len(frames), 0.010)
    cfg = ProjectConfig()
    manifest, shot = _make_manifest(
        shot_type=ShotType.LIPSYNC, multi_cast=False, characters=["lead_a"], singers=["lead_a"]
    )
    malformed_scorer = _StubMultiScorer(
        [
            lipsync.SyncMeasurement(
                correlation=0.85,
                lag_frames=0,
                face_presence=1.0,
                face_box=(float("nan"), 0.1, 0.0, -0.2),
                face_center_x=float("inf"),
                face_height_fraction=True,  # type: ignore[arg-type]
            )
        ]
    )
    qc_bad = VideoQC(
        cfg.qc,
        cfg.video,
        None,
        _StubMouthTracker([active_mouth]),
        None,
        lipsync_scorer=malformed_scorer,
    )
    checks_bad = qc_bad._lipsync_checks(frames, 24.0, shot, manifest, wav_path)
    sync_bad = next(c for c in checks_bad if c.name == "lipsync")
    assert sync_bad.status is CheckStatus.PASSED
    assert "scored_face_center_x" not in sync_bad.metrics
    assert "scored_face_height_fraction" not in sync_bad.metrics
    assert all(isinstance(v, float) and math.isfinite(v) for v in sync_bad.metrics.values())

    # High-concurrency VideoQC._lipsync_checks across 8 threads remains deterministic & race-free
    def _worker(idx: int) -> tuple[CheckStatus, float]:
        is_closed = idx % 2 == 0
        mouth = _StubMouthTracker([closed_mouth if is_closed else active_mouth], centers_x=[0.45])
        scorer = _StubMultiScorer(
            [
                lipsync.SyncMeasurement(
                    correlation=0.95,
                    lag_frames=0,
                    face_presence=1.0,
                    face_box=(0.30, 0.15, 0.30, 0.36),
                    face_height_fraction=0.36,
                )
            ]
        )
        local_qc = VideoQC(cfg.qc, cfg.video, None, mouth, None, lipsync_scorer=scorer)
        chk = next(
            c
            for c in local_qc._lipsync_checks(frames, 24.0, shot, manifest, wav_path)
            if c.name == "lipsync"
        )
        return chk.status, chk.metrics.get("closed_mouth_anomaly", 0.0)

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(_worker, range(16)))
    assert outcomes == [
        (CheckStatus.FAILED, 1.0) if i % 2 == 0 else (CheckStatus.PASSED, 0.0) for i in range(16)
    ]
