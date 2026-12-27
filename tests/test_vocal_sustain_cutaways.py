# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for acoustic vocal-sustain detection and sustained-note lip-sync cutaway capping."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest
from pydantic import ValidationError

from mvdirector.audio.analysis import ANALYSIS_SR, detect_vocal_sustains
from mvdirector.config import PlanningConfig, ProjectConfig, VideoConfig
from mvdirector.models import (
    Analysis,
    AudioSlice,
    Character,
    ContinuityMode,
    Framing,
    LyricLine,
    Manifest,
    Shot,
    ShotType,
    TimeSpan,
    VocalSustainSpan,
)
from mvdirector.planning.planner import _cap_sustained_lipsync, build_manifest


@dataclass(frozen=True)
class _Word:
    word: str
    start: float
    end: float


def _held_tone(
    duration: float, *, freq: float = 440.0, amp: float = 0.4, sr: int = ANALYSIS_SR
) -> np.ndarray:
    t = np.arange(int(round(duration * sr)), dtype=np.float32) / float(sr)
    # Natural subtle vibrato + fundamental + 2nd harmonic
    phase = 2.0 * np.pi * (freq * t + 3.0 * np.sin(2.0 * np.pi * 5.0 * t) / (2.0 * np.pi * 5.0))
    env = np.minimum(1.0, np.minimum(t / 0.04, np.maximum(0.0, (duration - t) / 0.04)))
    return (amp * env * (0.75 * np.sin(phase) + 0.25 * np.sin(2.0 * phase))).astype(np.float32)


def _rapid_syllables(duration: float, *, rate_hz: float = 4.5, sr: int = ANALYSIS_SR) -> np.ndarray:
    n = int(round(duration * sr))
    out = np.zeros(n, dtype=np.float32)
    step = int(round(sr / rate_hz))
    burst = int(round(0.09 * sr))
    rng = np.random.default_rng(7)
    for start in range(0, n - burst, step):
        t = np.arange(burst, dtype=np.float32) / float(sr)
        # Sharp consonant noise burst followed by brief vowel
        cons = rng.normal(0.0, 0.35, size=min(burst, int(0.025 * sr))).astype(np.float32)
        tone = (0.35 * np.sin(2.0 * np.pi * 310.0 * t)).astype(np.float32)
        tone[: cons.size] += cons
        out[start : start + burst] = tone
    return out


# ---------------------------------------------------------------------------
# 1. Model & Config validation
# ---------------------------------------------------------------------------


def test_vocal_sustain_span_and_planning_config_validation() -> None:
    span = VocalSustainSpan(start=4.0, end=7.2, peak_energy=0.85, word="hold")
    assert span.duration == pytest.approx(3.2)

    with pytest.raises(ValidationError):
        VocalSustainSpan(start=5.0, end=5.0)
    with pytest.raises(ValidationError):
        VocalSustainSpan(start=5.0, end=4.0)

    cfg = PlanningConfig()
    assert cfg.max_lipsync_share == pytest.approx(0.35)
    assert cfg.cap_sustained_lipsync is True
    assert cfg.sustained_lipsync_max_seconds == 2.5

    for bad in (True, False, 0.5, 9.0, math.nan, math.inf):
        with pytest.raises(ValidationError):
            PlanningConfig(sustained_lipsync_max_seconds=bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Acoustic + word-aware sustain detection
# ---------------------------------------------------------------------------


def test_detect_vocal_sustains_flags_held_belt_and_ignores_rapid_delivery() -> None:
    sr = ANALYSIS_SR
    silence_1 = np.zeros(int(1.0 * sr), dtype=np.float32)
    rapid = _rapid_syllables(4.0, rate_hz=4.5, sr=sr)  # [1.0, 5.0]
    silence_2 = np.zeros(int(0.8 * sr), dtype=np.float32)
    belt = _held_tone(3.4, freq=440.0, amp=0.45, sr=sr)  # [5.8, 9.2]
    silence_3 = np.zeros(int(1.0 * sr), dtype=np.float32)
    vocals = np.concatenate([silence_1, rapid, silence_2, belt, silence_3])

    words = [
        *[_Word(f"syl{i}", 1.0 + i * 0.22, 1.0 + (i + 1) * 0.22) for i in range(16)],
        _Word("shine", 5.8, 9.2),
    ]
    sustains = detect_vocal_sustains(vocals, sr, words=words, min_duration=2.0)
    assert len(sustains) == 1
    sp = sustains[0]
    assert 5.5 <= sp.start <= 6.1
    assert 8.9 <= sp.end <= 9.4
    assert sp.duration >= 2.8
    assert sp.word == "shine"
    assert sp.peak_energy >= 0.5


def test_detect_vocal_sustains_handles_silence_and_invalid_inputs() -> None:
    silent = np.zeros(ANALYSIS_SR * 4, dtype=np.float32)
    assert detect_vocal_sustains(silent) == []
    assert detect_vocal_sustains(np.array([], dtype=np.float32)) == []
    assert detect_vocal_sustains(_held_tone(3.0), min_duration=False) == []  # type: ignore[arg-type]
    assert detect_vocal_sustains(_held_tone(3.0), min_duration=math.nan) == []


def test_detect_vocal_sustains_respects_active_windows_and_word_density_guard() -> None:
    belt = _held_tone(3.5, freq=392.0, amp=0.4)
    # Dense words inside an otherwise smooth signal are rejected as articulated speech.
    dense_words = [_Word(f"w{i}", 0.2 + i * 0.4, 0.5 + i * 0.4) for i in range(7)]
    assert detect_vocal_sustains(belt, words=dense_words, min_duration=2.0) == []

    # Active windows mask out regions outside refined vocal windows.
    outside = detect_vocal_sustains(belt, active_windows=[TimeSpan(start=0.0, end=0.8)])
    assert outside == []


# ---------------------------------------------------------------------------
# 3. Planner sustained-note cutaway capping
# ---------------------------------------------------------------------------


def _lipsync_shot(
    sid: str,
    idx: int,
    start: float,
    end: float,
    *,
    section: str = "Chorus",
    setting: str = "Stage",
    user_locked_type: bool = False,
    continuity: ContinuityMode = ContinuityMode.CUT,
    singers: list[str] | None = None,
) -> Shot:
    return Shot(
        id=sid,
        index=idx,
        start=start,
        end=end,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        section=section,
        setting=setting,
        character="lead",
        characters=["lead"],
        singers=singers if singers is not None else ["lead"],
        user_locked_type=user_locked_type,
        continuity=continuity,
        audio_slice=AudioSlice(path="inputs/vocals.wav", start=start, end=end, head_handle=0.0),
        num_frames=max(1, round((end - start) * 24)),
    )


def test_cap_sustained_lipsync_splits_tail_onto_beat_and_preserves_duration() -> None:
    analysis = Analysis(
        duration=12.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(25)],
        bars=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
        bar_intensity=[0.6] * 6,
        vocal_windows=[TimeSpan(start=0.0, end=12.0)],
        vocal_sustains=[VocalSustainSpan(start=1.5, end=5.5, peak_energy=0.95, word="forever")],
        lyric_lines=[
            LyricLine(text="Hold on forever", section="Chorus", start=0.0, end=6.0),
            LyricLine(text="Next line now", section="Chorus", start=6.0, end=12.0),
        ],
    )
    shots = [
        _lipsync_shot("s001", 0, 0.0, 6.0),
        _lipsync_shot("s002", 1, 6.0, 12.0),
    ]
    manifest = Manifest(
        title="Sustain",
        duration=12.0,
        fps=24,
        character=Character(name="Lead", appearance="Singer"),
        shots=shots,
    )
    cfg = ProjectConfig(
        title="Sustain",
        video=VideoConfig(min_clip_seconds=2.5, fps=24),
        planning=PlanningConfig(cap_sustained_lipsync=True, sustained_lipsync_max_seconds=2.5),
    )

    adjusted = _cap_sustained_lipsync(manifest, cfg, analysis)
    assert adjusted == 1
    assert len(manifest.shots) == 3
    s_head, s_tail, s_next = manifest.shots
    assert s_head.id == "s001" and s_head.type is ShotType.LIPSYNC
    assert s_head.start == 0.0 and s_head.end == pytest.approx(2.5)
    assert s_tail.id == "s001_sc" and s_tail.type is ShotType.BROLL
    assert s_tail.start == pytest.approx(2.5) and s_tail.end == pytest.approx(6.0)
    assert s_tail.singers == [] and s_tail.character is None
    assert s_next.id == "s002" and s_next.index == 2
    assert sum(s.duration for s in manifest.shots) == pytest.approx(12.0)


def test_cap_sustained_lipsync_respects_zero_broll_cap_and_locks() -> None:
    analysis = Analysis(
        duration=15.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(31)],
        bars=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
        bar_intensity=[0.7] * 8,
        vocal_windows=[TimeSpan(start=0.0, end=15.0)],
        vocal_sustains=[
            VocalSustainSpan(start=1.0, end=5.8, peak_energy=0.9),
            VocalSustainSpan(start=6.0, end=8.4, peak_energy=0.9),
            VocalSustainSpan(start=9.0, end=13.5, peak_energy=0.9),
        ],
    )
    shots = [
        _lipsync_shot("s001", 0, 0.0, 6.0),  # splittable -> PERFORMANCE tail when max_broll=0
        _lipsync_shot("s002", 1, 6.0, 8.5, section="Verse"),  # unsplittable, >65% held -> demote
        _lipsync_shot("s003", 2, 8.5, 15.0, user_locked_type=True),  # creator-locked -> untouched
    ]
    manifest = Manifest(title="Locks", duration=15.0, fps=24, shots=shots)
    cfg = ProjectConfig(
        title="Locks",
        planning=PlanningConfig(
            cap_sustained_lipsync=True,
            sustained_lipsync_max_seconds=2.5,
            max_broll_share=0.0,
        ),
    )

    adjusted = _cap_sustained_lipsync(manifest, cfg, analysis)
    assert adjusted == 2
    assert [s.id for s in manifest.shots] == ["s001", "s001_sc", "s002", "s003"]
    # max_broll_share=0.0 routes the cutaway tail to PERFORMANCE keeping performer on screen
    assert manifest.shots[1].type is ShotType.PERFORMANCE
    assert manifest.shots[1].character == "lead" and manifest.shots[1].singers == []
    # Unsplittable heavily sustained shot demotes cleanly to PERFORMANCE
    assert manifest.shots[2].type is ShotType.PERFORMANCE
    # Creator-locked shot stays untouched
    assert manifest.shots[3].type is ShotType.LIPSYNC and manifest.shots[3].duration == 6.5


def test_build_manifest_runs_sustained_cap_by_default_and_respects_opt_out() -> None:
    analysis = Analysis(
        duration=12.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(25)],
        bars=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
        bar_intensity=[0.6] * 6,
        vocal_windows=[TimeSpan(start=0.0, end=12.0)],
        vocal_sustains=[VocalSustainSpan(start=1.0, end=5.5, peak_energy=0.92, word="stay")],
        lyric_lines=[
            LyricLine(text="Stay right here", section="Chorus", start=0.0, end=6.0),
            LyricLine(text="Sing again", section="Chorus", start=6.0, end=12.0),
        ],
    )
    cfg_off = ProjectConfig(
        title="Off",
        video=VideoConfig(cut_mode="bars", max_clip_seconds=6.0, min_clip_seconds=2.5),
        planning=PlanningConfig(max_lipsync_share=1.0, cap_sustained_lipsync=False),
    )
    cfg_default = ProjectConfig(
        title="DefaultOn",
        video=VideoConfig(cut_mode="bars", max_clip_seconds=6.0, min_clip_seconds=2.5),
        planning=PlanningConfig(max_lipsync_share=1.0),
    )
    m_off = build_manifest(cfg_off, analysis, "[Chorus]\nStay right here\nSing again", "pop", None)
    m_on = build_manifest(
        cfg_default, analysis, "[Chorus]\nStay right here\nSing again", "pop", None
    )
    assert not any(s.id.endswith("_sc") for s in m_off.shots)
    sc_shots = [s for s in m_on.shots if s.id.endswith("_sc")]
    assert sc_shots
    # C1 & C2: every split tail shot has non-zero attempt budgets and a unique audio slice path
    for sc in sc_shots:
        assert sc.still.attempts_allowed >= 1
        assert sc.video.attempts_allowed >= 1
        assert sc.audio_slice.path == f"assets/audio_slices/{sc.id}.wav"
    assert len({s.audio_slice.path for s in m_on.shots}) == len(m_on.shots)
    assert sum(s.duration for s in m_on.shots) == pytest.approx(12.0)


def test_build_manifest_defaults_combine_35pct_share_and_sustained_cutaways() -> None:
    """Default PlanningConfig caps sustained notes at 2.5s AND trims lip-sync to the 35% range."""
    # 48s song: Verse 1 (24s) + Chorus (12s, with a 4.5s sustained belt) + Verse 2 (12s)
    analysis = Analysis(
        duration=48.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(97)],
        bars=[i * 2.0 for i in range(24)],
        bar_intensity=[0.4] * 12 + [0.85] * 6 + [0.45] * 6,
        vocal_windows=[TimeSpan(start=0.0, end=48.0)],
        vocal_sustains=[VocalSustainSpan(start=25.0, end=29.5, peak_energy=0.92, word="hold")],
        lyric_lines=[
            LyricLine(text="Verse one line one", section="Verse 1", start=0.0, end=6.0),
            LyricLine(text="Verse one line two", section="Verse 1", start=6.0, end=12.0),
            LyricLine(text="Verse one line three", section="Verse 1", start=12.0, end=18.0),
            LyricLine(text="Verse one line four", section="Verse 1", start=18.0, end=24.0),
            LyricLine(text="Hold the light tonight", section="Chorus", start=24.0, end=30.0),
            LyricLine(text="Carry through the rain", section="Chorus", start=30.0, end=36.0),
            LyricLine(text="Verse two line one", section="Verse 2", start=36.0, end=42.0),
            LyricLine(text="Verse two line two", section="Verse 2", start=42.0, end=48.0),
        ],
    )
    cfg = ProjectConfig(
        title="Default Hybrid Pacing",
        video=VideoConfig(cut_mode="bars", max_clip_seconds=6.0, min_clip_seconds=2.5),
    )
    assert cfg.planning.max_lipsync_share == pytest.approx(0.35)
    assert cfg.planning.cap_sustained_lipsync is True

    lyrics = "\n".join(
        [
            "[Verse 1]",
            "Verse one line one",
            "Verse one line two",
            "Verse one line three",
            "Verse one line four",
            "[Chorus]",
            "Hold the light tonight",
            "Carry through the rain",
            "[Verse 2]",
            "Verse two line one",
            "Verse two line two",
        ]
    )
    manifest = build_manifest(cfg, analysis, lyrics, "ballad", None)
    # Sustained chorus hold [24.0, 30.0] was cut away on the tail by default
    sc_shots = [s for s in manifest.shots if s.id.endswith("_sc")]
    assert sc_shots
    head_before_sc = next(s for s in manifest.shots if abs(s.end - sc_shots[0].start) < 1e-3)
    assert head_before_sc.type is ShotType.LIPSYNC
    assert head_before_sc.duration <= cfg.planning.sustained_lipsync_max_seconds + 0.51
    # Overall lip-sync screen time stays within the hybrid/narrative budget (<= 35% + final-shot)
    total_dur = sum(s.duration for s in manifest.shots)
    lipsync_dur = sum(s.duration for s in manifest.shots if s.type is ShotType.LIPSYNC)
    assert total_dur == pytest.approx(48.0)
    assert lipsync_dur / total_dur <= 0.40
    assert lipsync_dur > 0.0


# ---------------------------------------------------------------------------
# 4. Blind peer review & QA audit regression tests (C1-C2, H1-H5, M1-M4, Stress)
# ---------------------------------------------------------------------------


def _vibrato_belt(
    duration: float,
    *,
    f0: float = 330.0,
    cents: float = 75.0,
    vib_hz: float = 5.5,
    amp: float = 0.4,
    sr: int = ANALYSIS_SR,
) -> np.ndarray:
    t = np.arange(int(round(duration * sr)), dtype=np.float64) / float(sr)
    inst_f = f0 * (2.0 ** ((cents / 1200.0) * np.sin(2.0 * np.pi * vib_hz * t)))
    phase = 2.0 * np.pi * np.cumsum(inst_f) / float(sr)
    y = np.zeros_like(t)
    for h in range(1, 7):
        y += (1.0 / (h**0.8)) * np.sin(h * phase)
    env = np.minimum(1.0, np.minimum(t / 0.04, np.maximum(0.0, (duration - t) / 0.04)))
    peak = float(np.max(np.abs(y))) or 1.0
    return (amp * env * y / peak).astype(np.float32)


def test_detect_vocal_sustains_handles_strong_vibrato_stereo_sparse_and_bleed() -> None:
    sr = ANALYSIS_SR
    # H4: realistic 6-harmonic singing with +-75 cent @ 5.5Hz vibrato must not shatter
    vib = _vibrato_belt(3.2, f0=330.0, cents=75.0, vib_hz=5.5, sr=sr)
    sustains = detect_vocal_sustains(vib, sr, min_duration=2.0)
    assert len(sustains) == 1
    assert sustains[0].duration >= 2.8

    # M3: stereo (2, N) and (N, 2) inputs downmix cleanly without doubling duration
    stereo_ch_first = np.stack([vib, vib], axis=0)
    stereo_ch_last = np.stack([vib, vib], axis=1)
    for st in (stereo_ch_first, stereo_ch_last):
        res = detect_vocal_sustains(st, sr, min_duration=2.0)
        assert len(res) == 1
        assert res[0].end <= 3.3

    # M4: -65 dBFS quiet stem bleed is rejected (floor = 1e-3 / -60 dBFS)
    bleed = _vibrato_belt(3.5, amp=5.5e-4, sr=sr)
    assert detect_vocal_sustains(bleed, sr, min_duration=2.0) == []

    # M4: sparse vocal hook (25s silence + 3.0s belt) still detects sustain
    sparse = np.concatenate([np.zeros(int(25.0 * sr), dtype=np.float32), vib])
    sparse_res = detect_vocal_sustains(sparse, sr, min_duration=2.0)
    assert len(sparse_res) == 1
    assert 24.8 <= sparse_res[0].start <= 25.3


def test_detect_vocal_sustains_rejects_stretched_whisper_word_over_silence() -> None:
    sr = ANALYSIS_SR
    # H5: only 0.45s of singing followed by 3.55s silence, with a stretched 4.0s word timestamp
    short_note = _vibrato_belt(0.45, sr=sr)
    audio = np.concatenate(
        [
            np.zeros(int(1.0 * sr), dtype=np.float32),
            short_note,
            np.zeros(int(4.0 * sr), dtype=np.float32),
        ]
    )
    stretched = [_Word("stretched", 1.0, 5.0)]
    assert detect_vocal_sustains(audio, sr, words=stretched, min_duration=2.0) == []

    # And when 2.6s of real singing precedes 2.0s of silence inside a 4.6s word, trim to sung span
    real_hold = _vibrato_belt(2.6, sr=sr)
    audio2 = np.concatenate(
        [
            np.zeros(int(1.0 * sr), dtype=np.float32),
            real_hold,
            np.zeros(int(2.5 * sr), dtype=np.float32),
        ]
    )
    res = detect_vocal_sustains(audio2, sr, words=[_Word("long", 1.0, 5.6)], min_duration=2.0)
    assert len(res) == 1
    assert res[0].end <= 3.8


def test_cap_sustained_lipsync_cutaway_run_guard_looks_ahead_and_preserves_head_lyrics() -> None:
    # H1: tail BROLL sits AFTER the kept LIPSYNC head, so two preceding BROLLs must NOT block it,
    # while two FOLLOWING BROLLs MUST downgrade tail to mouth-locked PERFORMANCE.
    analysis = Analysis(
        duration=20.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(41)],
        bars=[i * 2.0 for i in range(10)],
        bar_intensity=[0.6] * 10,
        vocal_windows=[TimeSpan(start=0.0, end=20.0)],
        vocal_sustains=[
            VocalSustainSpan(start=4.5, end=9.8, peak_energy=0.9),
            VocalSustainSpan(start=10.5, end=15.8, peak_energy=0.9),
        ],
        lyric_lines=[
            LyricLine(text="Hold the note right now", section="Chorus", start=4.0, end=10.0),
            LyricLine(text="Second sustained phrase", section="Chorus", start=10.0, end=16.0),
        ],
    )
    b1 = _lipsync_shot("s001", 0, 0.0, 2.0)
    b1.type = ShotType.BROLL
    b2 = _lipsync_shot("s002", 1, 2.0, 4.0)
    b2.type = ShotType.BROLL
    s_preceded = _lipsync_shot("s003", 2, 4.0, 10.0)
    s_followed = _lipsync_shot("s004", 3, 10.0, 16.0)
    b3 = _lipsync_shot("s005", 4, 16.0, 17.5)
    b3.type = ShotType.BROLL
    b4 = _lipsync_shot("s006", 5, 17.5, 19.0)
    b4.type = ShotType.BROLL
    # The song's final sung shot is always protected, so end on a short un-held lip-sync line.
    outro = _lipsync_shot("s007", 6, 19.0, 20.0)

    manifest = Manifest(
        title="RunGuard",
        duration=20.0,
        fps=24,
        shots=[b1, b2, s_preceded, s_followed, b3, b4, outro],
    )
    cfg = ProjectConfig(
        title="RunGuard",
        planning=PlanningConfig(cap_sustained_lipsync=True, sustained_lipsync_max_seconds=2.5),
    )
    adjusted = _cap_sustained_lipsync(manifest, cfg, analysis)
    assert adjusted == 2
    by_id = {s.id: s for s in manifest.shots}
    # H1: s003_sc is followed by LIPSYNC s004 -> allowed to be BROLL despite b1,b2 before s003
    assert by_id["s003_sc"].type is ShotType.BROLL
    # H1 + M2: s004_sc is followed by b3,b4 -> mouth-locked PERFORMANCE staged WIDE so the
    # closed mouth is not readable while the held note plays
    assert by_id["s004_sc"].type is ShotType.PERFORMANCE
    assert by_id["s004_sc"].lock_mouth is True
    assert by_id["s004_sc"].requires_audio_input is False
    assert by_id["s004_sc"].framing is Framing.WIDE
    # H2: kept LIPSYNC heads retain their opening lyric line (never wiped)
    assert by_id["s003"].lyrics == "Hold the note right now"
    assert by_id["s004"].lyrics == "Second sustained phrase"
    # C1 + C2: unique audio slice paths and positive attempt budgets
    for sid in ("s003_sc", "s004_sc"):
        assert by_id[sid].still.attempts_allowed >= 1
        assert by_id[sid].video.attempts_allowed >= 1
        assert by_id[sid].audio_slice.path == f"assets/audio_slices/{sid}.wav"


def test_cap_sustained_lipsync_protects_duets_and_anchors_late_sustains() -> None:
    from mvdirector.models import VocalTurn

    # H3: simultaneous duet resolved via vocal_turns BEFORE _direct_shots populates shot.singers
    analysis = Analysis(
        duration=18.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(37)],
        bars=[i * 2.0 for i in range(9)],
        bar_intensity=[0.7] * 9,
        vocal_windows=[TimeSpan(start=0.0, end=18.0)],
        vocal_turns=[
            VocalTurn(start=0.0, end=6.0, voice="both"),
            VocalTurn(start=6.0, end=18.0, voice="voice_1", median_f0_hz=220.0),
        ],
        vocal_sustains=[
            VocalSustainSpan(start=0.5, end=5.5, peak_energy=0.9),  # duet shot -> untouched
            VocalSustainSpan(start=9.5, end=12.0, peak_energy=0.9),  # late sustain on s002
            VocalSustainSpan(start=12.0, end=14.1, peak_energy=0.9),  # early sustain, art. tail
        ],
    )
    duet_shot = _lipsync_shot("s001", 0, 0.0, 6.0, singers=[])
    late_sustain_shot = _lipsync_shot("s002", 1, 6.0, 12.0, singers=[])
    early_sustain_shot = _lipsync_shot("s003", 2, 12.0, 18.0, singers=[])

    manifest = Manifest(
        title="DuetAnchor",
        duration=18.0,
        fps=24,
        characters={
            "lead": Character(name="Lead", appearance="Singer A"),
            "co": Character(name="Co", appearance="Singer B"),
        },
        shots=[duet_shot, late_sustain_shot, early_sustain_shot],
    )
    cfg = ProjectConfig(
        title="DuetAnchor",
        planning=PlanningConfig(cap_sustained_lipsync=True, sustained_lipsync_max_seconds=2.5),
    )
    adjusted = _cap_sustained_lipsync(
        manifest, cfg, analysis, voice_map={"voice_1": "lead", "voice_2": "co"}
    )
    assert adjusted == 1
    by_id = {s.id: s for s in manifest.shots}
    # H3: duet shot stayed untouched (not split or demoted)
    assert by_id["s001"].duration == pytest.approx(6.0)
    assert "s001_sc" not in by_id
    # M1: late sustain [9.5, 12.0] kept articulated lyrics [6.0, 9.5] on camera before cutting
    assert by_id["s002"].end >= 9.25
    assert "s002_sc" in by_id
    # M1: early sustain [12.0, 14.1] followed by articulated [14.1, 18.0] never cuts the tail
    assert "s003_sc" not in by_id


def test_cap_sustained_lipsync_option_b_locks_mouth_and_handles_short_max_hold() -> None:
    # M2 + LOW-1 + LOW-3: Option B sets lock_mouth=True + requires_audio_input=False; overlapping
    # sustains merge cleanly; max_hold=1.0s still splits cleanly.
    analysis = Analysis(
        duration=9.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(19)],
        bars=[0.0, 2.0, 4.0, 6.0, 8.0],
        bar_intensity=[0.6] * 5,
        vocal_windows=[TimeSpan(start=0.0, end=9.0)],
        vocal_sustains=[
            VocalSustainSpan(start=0.0, end=1.6, peak_energy=0.9),
            VocalSustainSpan(start=0.4, end=1.9, peak_energy=0.8),  # overlapping duplicate
            VocalSustainSpan(start=2.0, end=7.5, peak_energy=0.95),
        ],
    )
    s1 = _lipsync_shot("s001", 0, 0.0, 2.0, section="Verse")  # too short to split -> Option B
    s1.requires_audio_input = True
    s2 = _lipsync_shot("s002", 1, 2.0, 8.0)  # splits cleanly even with max_hold=1.0
    s3 = _lipsync_shot("s003", 2, 8.0, 9.0)  # final sung shot (protected, no held note)
    manifest = Manifest(title="OptB", duration=9.0, fps=24, shots=[s1, s2, s3])
    cfg = ProjectConfig(
        title="OptB",
        planning=PlanningConfig(cap_sustained_lipsync=True, sustained_lipsync_max_seconds=1.0),
    )
    adjusted = _cap_sustained_lipsync(manifest, cfg, analysis)
    assert adjusted == 2
    by_id = {s.id: s for s in manifest.shots}
    # s001 demoted via Option B with full lock_mouth cleanup
    assert by_id["s001"].type is ShotType.PERFORMANCE
    assert by_id["s001"].lock_mouth is True
    assert by_id["s001"].requires_audio_input is False
    # s002 split cleanly even with max_hold=1.0
    assert by_id["s002"].end == pytest.approx(3.0)
    assert by_id["s002_sc"].start == pytest.approx(3.0)


def test_qa_adversarial_and_stress_sustains() -> None:
    # Adversarial audio/word shapes never crash or return invalid spans
    assert detect_vocal_sustains(np.zeros((2, 2, 1000), dtype=np.float32)) == []
    assert detect_vocal_sustains(_vibrato_belt(3.0), sr=True) == []  # type: ignore[arg-type]
    assert detect_vocal_sustains(_vibrato_belt(3.0), sr=-22050) == []
    nan_audio = _vibrato_belt(3.0).copy()
    nan_audio[100:200] = np.nan
    nan_audio[300:400] = np.inf
    res = detect_vocal_sustains(
        nan_audio,
        words=[_Word("bad_bool", True, False), _Word("ok", 0.0, 3.0)],  # type: ignore[arg-type]
    )
    assert all(sp.end > sp.start for sp in res)

    # Stress: 60s mixed stereo track with alternating rapid syllables and 3 vibrato belts
    sr = ANALYSIS_SR
    parts = []
    for _ in range(3):
        parts.append(_rapid_syllables(14.0, rate_hz=4.0, sr=sr))
        parts.append(np.zeros(int(1.0 * sr), dtype=np.float32))
        parts.append(_vibrato_belt(4.0, f0=360.0, cents=70.0, sr=sr))
        parts.append(np.zeros(int(1.0 * sr), dtype=np.float32))
    stereo_60s = np.stack([np.concatenate(parts)] * 2, axis=0)
    found = detect_vocal_sustains(stereo_60s, sr, min_duration=2.0)
    assert len(found) == 3
    for sp in found:
        assert 3.2 <= sp.duration <= 4.3


def test_cap_sustained_lipsync_keeps_final_sung_shot_and_never_demotes_hooks() -> None:
    # Review fix: the final sung shot stays fully on camera, a hook shot that cannot be split is
    # never demoted (only verse shots are), and a demoted verse shot is staged WIDE.
    analysis = Analysis(
        duration=8.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(17)],
        bars=[0.0, 2.0, 4.0, 6.0],
        bar_intensity=[0.6] * 4,
        vocal_windows=[TimeSpan(start=0.0, end=8.0)],
        vocal_sustains=[VocalSustainSpan(start=0.0, end=8.0, peak_energy=0.9)],
    )
    verse = _lipsync_shot("s001", 0, 0.0, 2.0, section="Verse 1")
    hook = _lipsync_shot("s002", 1, 2.0, 4.0, section="Chorus")
    final = _lipsync_shot("s003", 2, 4.0, 8.0, section="Outro")
    manifest = Manifest(title="Protect", duration=8.0, fps=24, shots=[verse, hook, final])
    cfg = ProjectConfig(
        title="Protect",
        planning=PlanningConfig(cap_sustained_lipsync=True, sustained_lipsync_max_seconds=2.5),
    )
    adjusted = _cap_sustained_lipsync(manifest, cfg, analysis)
    by_id = {s.id: s for s in manifest.shots}
    assert adjusted == 1
    assert by_id["s001"].type is ShotType.PERFORMANCE
    assert by_id["s001"].framing is Framing.WIDE
    assert by_id["s002"].type is ShotType.LIPSYNC
    assert by_id["s003"].type is ShotType.LIPSYNC
    assert by_id["s003"].end == pytest.approx(8.0)
    assert [s.id for s in manifest.shots] == ["s001", "s002", "s003"]
