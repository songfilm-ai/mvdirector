# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Overlapping-vocal suppression: polyphonic windows keep solo lip-sync off stacked voices."""

from __future__ import annotations

import time

import numpy as np

from mvdirector.audio import analysis as audio_mod
from mvdirector.config import PlanningConfig
from mvdirector.models import (
    BOTH_VOICES,
    Analysis,
    AudioSlice,
    Shot,
    ShotType,
    TimeSpan,
    VocalTurn,
)
from mvdirector.planning import planner
from tests.test_solo_harmony_and_name_matching import SR, _solo_with_harmonized_chorus


def _turn(start: float, end: float, voice: str = BOTH_VOICES) -> VocalTurn:
    return VocalTurn(start=start, end=end, voice=voice)


def test_windows_merge_small_gaps_and_drop_short_spans() -> None:
    turns = [
        _turn(1.0, 1.5),
        _turn(1.7, 2.4),  # gap 0.2 < 0.3: merged with the first
        _turn(5.0, 5.4),  # 0.4s on its own: dropped
        _turn(8.0, 9.0, voice="voice_1"),  # solo: ignored
        _turn(10.0, 11.0),
    ]
    windows = audio_mod.polyphonic_windows_from_turns(turns)
    assert windows == [TimeSpan(start=1.0, end=2.4), TimeSpan(start=10.0, end=11.0)]
    assert audio_mod.polyphonic_windows_from_turns([]) == []


def test_solo_singer_harmony_is_found_as_a_polyphonic_window() -> None:
    samples = _solo_with_harmonized_chorus()
    turns = audio_mod.detect_vocal_turns(samples, SR, include_single_voice_polyphony=True)
    windows = audio_mod.polyphonic_windows_from_turns(turns)
    assert windows, "the self-harmonized chorus (5-10s) should be a polyphonic window"
    covered = sum(w.overlap(5.0, 10.0) for w in windows)
    assert covered >= 2.5
    outside = sum(w.overlap(0.5, 4.5) + w.overlap(10.5, 15.0) for w in windows)
    assert outside <= 1.0


def _shot(sid: str, start: float, end: float, **kw: object) -> Shot:
    return Shot(
        id=sid,
        index=0,
        start=start,
        end=end,
        type=kw.pop("type", ShotType.LIPSYNC),  # type: ignore[arg-type]
        audio_slice=AudioSlice(path="a.wav", start=start, end=end, head_handle=0.0),
        num_frames=int((end - start) * 24),
        **kw,  # type: ignore[arg-type]
    )


def _analysis(windows: list[TimeSpan]) -> Analysis:
    return Analysis(
        duration=20.0,
        tempo_bpm=120.0,
        beats=[],
        bars=[0.0],
        bar_intensity=[0.5],
        vocal_windows=[TimeSpan(start=0.0, end=20.0)],
        polyphonic_windows=windows,
    )


def test_solo_lipsync_over_overlap_becomes_mouth_locked_performance() -> None:
    shots = [
        _shot("s001", 0.0, 4.0, section="Verse 1"),
        _shot("s002", 4.0, 8.0, section="Bridge"),
        _shot("s003", 8.0, 12.0, section="Chorus"),
        _shot("s004", 12.0, 16.0, section="Verse 2", user_locked_type=True),
        _shot("s005", 16.0, 20.0, section="Outro"),
    ]
    analysis = _analysis(
        [
            TimeSpan(start=3.5, end=7.0),  # s001: 12.5%, s002: 75%
            TimeSpan(start=8.0, end=16.0),  # chorus s003 and locked s004
            TimeSpan(start=16.0, end=17.5),  # s005: 37.5% (< 0.4)
        ]
    )
    demoted = planner._route_polyphonic_overlap(shots, analysis, {}, min_overlap=0.4)
    assert demoted == 1
    by_id = {s.id: s for s in shots}
    assert by_id["s002"].type is ShotType.PERFORMANCE
    assert by_id["s002"].lock_mouth
    assert by_id["s002"].fallback_from is ShotType.LIPSYNC
    for sid in ("s001", "s003", "s004", "s005"):
        assert by_id[sid].type is ShotType.LIPSYNC, sid


def test_overlap_across_most_of_the_vocal_is_stacked_production_not_demoted() -> None:
    # Doubled/stacked lead vocals register as polyphony almost everywhere; one singer still
    # sings, so the performance must stay on-mouth instead of losing most lip-sync shots.
    shots = [_shot(f"s{i:03d}", i * 4.0, i * 4.0 + 4.0, section=f"Verse {i}") for i in range(5)]
    analysis = _analysis([TimeSpan(start=0.0, end=20.0)])
    assert planner._route_polyphonic_overlap(shots, analysis, {}, min_overlap=0.4) == 0
    assert all(s.type is ShotType.LIPSYNC for s in shots)


def test_mapped_duet_is_left_to_the_singing_together_path() -> None:
    shots = [_shot("s001", 0.0, 4.0, section="Bridge")]
    analysis = _analysis([TimeSpan(start=0.0, end=4.0)])
    voice_map = {"voice_1": "ana", "voice_2": "ben"}
    assert planner._route_polyphonic_overlap(shots, analysis, voice_map, min_overlap=0.4) == 0
    assert shots[0].type is ShotType.LIPSYNC


def test_no_windows_changes_nothing() -> None:
    shots = [_shot("s001", 0.0, 4.0, section="Bridge")]
    assert planner._route_polyphonic_overlap(shots, _analysis([]), {}, min_overlap=0.4) == 0
    assert shots[0].type is ShotType.LIPSYNC


def test_config_defaults_and_old_analysis_loads() -> None:
    cfg = PlanningConfig()
    assert cfg.suppress_polyphonic_lipsync is True
    assert cfg.polyphonic_overlap_min == 0.4
    legacy = Analysis.model_validate(
        {
            "duration": 1.0,
            "tempo_bpm": 100.0,
            "beats": [],
            "bars": [],
            "bar_intensity": [],
            "vocal_windows": [],
        }
    )
    assert legacy.polyphonic_windows == []


def test_detect_runs_fast_enough_for_a_second_pass() -> None:
    samples = np.zeros(int(30 * SR), dtype=np.float32)
    started = time.perf_counter()
    audio_mod.detect_vocal_turns(samples, SR, include_single_voice_polyphony=True)
    assert time.perf_counter() - started < 10.0
