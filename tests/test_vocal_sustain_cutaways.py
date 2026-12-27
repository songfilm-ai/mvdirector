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
    assert cfg.cap_sustained_lipsync is False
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
        _lipsync_shot("s002", 1, 6.0, 8.5),  # too short to split, >65% sustained -> demote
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


def test_build_manifest_runs_sustained_cap_only_when_opted_in() -> None:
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
    cfg_on = ProjectConfig(
        title="On",
        video=VideoConfig(cut_mode="bars", max_clip_seconds=6.0, min_clip_seconds=2.5),
        planning=PlanningConfig(
            max_lipsync_share=1.0, cap_sustained_lipsync=True, sustained_lipsync_max_seconds=2.5
        ),
    )
    m_off = build_manifest(cfg_off, analysis, "[Chorus]\nStay right here\nSing again", "pop", None)
    m_on = build_manifest(cfg_on, analysis, "[Chorus]\nStay right here\nSing again", "pop", None)
    assert not any(s.id.endswith("_sc") for s in m_off.shots)
    assert any(s.id.endswith("_sc") for s in m_on.shots)
    assert sum(s.duration for s in m_on.shots) == pytest.approx(12.0)
