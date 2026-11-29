# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Beat 1 tracking, key-anchored chord changes, tempo drift and build-up detection."""

from __future__ import annotations

import numpy as np
import pytest

from mvdirector.audio import cut_features as cf
from mvdirector.audio import downbeats as db
from mvdirector.audio import harmony as hm
from mvdirector.audio.analysis import ANALYSIS_SR, detect_beats, fill_beat_gaps

SR = ANALYSIS_SR


def _accents(n: int, pickup: int, values: dict[int, float], rest: float = 0.2) -> list[float]:
    """Per-beat cue with ``values`` at bar positions, the song starting ``pickup`` beats early."""
    return [values.get((k - pickup) % 4, rest) for k in range(n)]


# --------------------------------------------------------------------------- downbeats


def test_downbeat_tracker_finds_beat_one_after_a_pickup() -> None:
    n, pickup = 96, 3  # the song opens on beat 2: three pickup beats before Beat 1
    beats = [0.5 * k for k in range(n)]
    result = db.track_downbeats(
        beats,
        4,
        kick=_accents(n, pickup, {0: 1.0, 2: 0.6}),
        snare=_accents(n, pickup, {1: 1.0, 3: 1.0}),
        harmony=_accents(n, pickup, {0: 0.9}, rest=0.1),
    )
    assert result.downbeat_indices()[0] == pickup
    assert result.backbeat == "standard"
    assert result.confidence > 0.5
    assert db.phase_changes(result.positions, 4) == 0


def test_downbeat_tracker_relocks_after_a_dropped_beat() -> None:
    # The beat tracker missed one beat after bar 12: every later bar starts one beat earlier
    # in the grid. A single global phase would mislabel the whole second half.
    n = 128
    kick = [1.0 if (k % 4 == 0 if k < 48 else (k + 1) % 4 == 0) else 0.2 for k in range(n)]
    beats = [0.5 * k for k in range(n)]
    result = db.track_downbeats(beats, 4, kick=kick)
    downs = set(result.downbeat_indices())
    assert {0, 4, 44} <= downs
    assert {51, 55, 123} <= downs
    assert db.phase_changes(result.positions, 4) == 1


def test_half_time_backbeat_model_wins_on_a_beat_three_snare() -> None:
    n = 96
    result = db.track_downbeats(
        [0.4 * k for k in range(n)],
        4,
        kick=_accents(n, 0, {0: 1.0}),
        snare=_accents(n, 0, {2: 1.0}),
    )
    assert result.backbeat == "half"
    assert result.downbeat_indices()[0] == 0


def test_ambiguous_cues_report_low_confidence() -> None:
    # Kick on 1 and 3, snare on 2 and 4, nothing else: Beat 1 and beat 3 look identical.
    n = 96
    result = db.track_downbeats(
        [0.5 * k for k in range(n)],
        4,
        kick=_accents(n, 0, {0: 1.0, 2: 1.0}),
        snare=_accents(n, 0, {1: 1.0, 3: 1.0}),
    )
    assert result.confidence < 0.1


def test_no_cues_fall_back_to_the_first_beat() -> None:
    result = db.track_downbeats([0.5 * k for k in range(32)], 4)
    assert result.positions[:5] == [0, 1, 2, 3, 0] and result.confidence == 0.0
    assert db.bars_from_positions([0.5 * k for k in range(8)], result.positions[:8]) == [0.0, 2.0]


def test_meter_detection_finds_a_three_beat_bar() -> None:
    # A 12/8 ballad: kick and bass on every third beat, chords changing every other bar.
    n, pickup = 120, 1
    beats = [0.67 * k for k in range(n)]
    kick = [1.0 if (k - pickup) % 3 == 0 else 0.2 for k in range(n)]
    bass = [0.9 if (k - pickup) % 3 == 0 else 0.3 for k in range(n)]
    harmony = [0.8 if (k - pickup) % 6 == 0 else 0.1 for k in range(n)]
    result = db.track_meter(beats, kick=kick, bass=bass, harmony=harmony)
    assert result.beats_per_bar == 3
    assert result.downbeat_indices()[:3] == [1, 4, 7]
    assert result.confidence > 0.5


@pytest.mark.parametrize("ambiguous", [False, True])
def test_meter_detection_keeps_four_four(ambiguous: bool) -> None:
    n = 96
    kick = _accents(n, 0, {0: 1.0, 2: 1.0 if ambiguous else 0.6})
    snare = _accents(n, 0, {1: 1.0, 3: 1.0})
    harmony = None if ambiguous else _accents(n, 0, {0: 0.9}, rest=0.1)
    result = db.track_meter([0.5 * k for k in range(n)], kick=kick, snare=snare, harmony=harmony)
    assert result.beats_per_bar == 4


def _tone(freqs: tuple[float, ...], seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return sum(np.sin(2 * np.pi * f * t) for f in freqs) * np.exp(-t * 1.5) * 0.15


_C, _F, _G, _AM = (
    (261.6, 329.6, 392.0),
    (174.6, 220.0, 261.6),
    (196.0, 246.9, 293.7),
    (
        220.0,
        261.6,
        329.6,
    ),
)


def _song(pickup: int, bars: int = 16, beat: float = 0.625) -> tuple[np.ndarray, np.ndarray]:
    """(drums, chords) at 96 BPM: kick 1 & 3, snare 2 & 4, a chord on every Beat 1."""
    rng = np.random.default_rng(0)
    n_beats = bars * 4 + pickup
    size = int((n_beats * beat + 2.0) * SR)
    drums, chords = np.zeros(size), np.zeros(size)
    kick = np.sin(2 * np.pi * 60 * np.arange(int(0.12 * SR)) / SR) * np.exp(
        -np.arange(int(0.12 * SR)) / SR * 25
    )
    snare = rng.normal(0, 0.4, int(0.1 * SR)) * np.exp(-np.arange(int(0.1 * SR)) / SR * 30)
    progression = (_C, _AM, _F, _G)
    for k in range(n_beats):
        pos, start = (k - pickup) % 4, int(k * beat * SR)
        hit = kick if pos in (0, 2) else snare
        drums[start : start + hit.size] += hit[: size - start]
        if pos == 0 and k >= pickup:
            tone = _tone(progression[((k - pickup) // 4) % 4], 4 * beat)
            chords[start : start + tone.size] += tone[: size - start]
    return drums, chords


@pytest.mark.parametrize("pickup", [1, 3])
def test_beat_one_from_audio_uses_the_chord_changes(pickup: int) -> None:
    # Kick on 1 and 3 alone cannot tell Beat 1 from beat 3; the chords changing on Beat 1 can.
    drums, chords = _song(pickup)
    _, beats = detect_beats(drums, SR)
    cues = db.measure_cues(beats, SR, drums=drums)
    change = hm.analyze_harmony(chords, SR, beats, key=(0, "major")).beat_change
    result = db.track_downbeats(beats, 4, harmony=change, **cues)
    truth = [(pickup + 4 * b) * 0.625 for b in range(17)]
    downs = [beats[i] for i in result.downbeat_indices()]
    assert downs
    assert all(min(abs(t - d) for t in truth) < 0.06 for d in downs)


# ---------------------------------------------------------------------------- harmony


def test_chords_and_cadences_are_decoded_in_key() -> None:
    beat = 0.5
    progression = (_C, _F, _G, _C, _AM, _F, _G, _C)
    audio = np.concatenate([_tone(chord, 4 * beat) for chord in progression])
    beats = [beat * k for k in range(len(progression) * 4)]
    result = hm.analyze_harmony(audio, SR, beats, key=(0, "major"))
    bars = [round(4 * beat * b, 3) for b in range(1, len(progression))]
    assert set(result.chord_changes) <= set(bars)
    assert len(result.chord_changes) >= 6
    assert {6.0, 14.0} <= set(result.cadences)  # G -> C twice
    assert result.labels[0] == "C" and result.labels[4] == "F" and result.labels[8] == "G"
    assert max(result.beat_change[i] for i in (4, 8, 12)) > 0.5


def test_noise_has_no_chord_changes() -> None:
    rng = np.random.default_rng(1)
    audio = rng.normal(0, 0.2, SR * 12)
    beats = [0.5 * k for k in range(24)]
    result = hm.analyze_harmony(audio, SR, beats)
    assert result.chord_changes == []
    assert max(result.beat_change) < 0.2


@pytest.mark.parametrize(
    ("label", "expected"),
    [("F# minor", (6, "minor")), ("Bb major", (10, "major")), ("C major", (0, "major"))],
)
def test_key_labels_map_to_pitch_classes(label: str, expected: tuple[int, str]) -> None:
    assert hm.key_from_label(label) == expected
    assert hm.key_from_label(None) is None


def test_minor_key_cadence_uses_the_harmonic_minor_dominant() -> None:
    chords = hm.diatonic_chords(9, "minor")  # A minor
    assert chords[9 + 12] == "i" and chords[4] == "V" and chords[4 + 12] == "v"


# -------------------------------------------------------------------- tempo and builds


def test_gap_fill_follows_the_local_tempo_on_each_side() -> None:
    # 120 BPM before the break, 112 BPM after: the filled beats keep to the local period.
    before = [round(k * 0.5, 3) for k in range(20)]  # 0 .. 9.5
    after = [round(14.0 + k * 0.536, 3) for k in range(20)]
    filled = fill_beat_gaps(before + after, 26.0)
    gap = [b for b in filled if 9.5 < b < 14.0]
    assert len(gap) in (8, 9)  # 4.5 s at ~0.5-0.536 s per beat
    tail = np.diff([b for b in filled if b >= after[-1]])
    assert np.allclose(tail, 0.536, atol=0.01)


def _click_take(start_bpm: float, end_bpm: float, seconds: float = 90.0) -> tuple[np.ndarray, list]:
    import librosa

    times, t = [], 0.2
    while t < seconds:
        times.append(t)
        t += 60.0 / (start_bpm + (end_bpm - start_bpm) * t / seconds)
    rng = np.random.default_rng(2)
    audio = librosa.clicks(times=times, sr=SR, length=int(SR * (seconds + 1)))
    return audio + rng.normal(0, 0.02, audio.size), times


def test_tempo_drift_is_measured_on_a_live_take_but_not_a_steady_one() -> None:
    from mvdirector.audio.analysis import track_tempo_drift

    drifting, times = _click_take(96.0, 108.0)
    found = track_tempo_drift(drifting, SR, fixed_tempo=102.0)
    assert found is not None
    _, beats, (slow, fast) = found
    assert slow < 100.0 < 104.0 < fast
    hits = sum(1 for b in beats if min(abs(b - c) for c in times) < 0.04)
    assert hits >= 0.9 * len(times)

    steady, _ = _click_take(100.0, 100.0)
    assert track_tempo_drift(steady, SR, fixed_tempo=100.0) is None
    _, grid = detect_beats(steady, SR, follow_drift=True)
    assert np.allclose(np.diff(grid)[2:-2], 0.6, atol=0.03)


def test_mix_grid_replaces_a_drum_grid_locked_to_the_wrong_tempo() -> None:
    from mvdirector.audio.analysis import prefer_mix_grid

    mix, times = _click_take(86.0, 86.0, seconds=60.0)
    right = (86.0, list(times))
    wrong = (80.7, [0.2 + k * 60.0 / 80.7 for k in range(int(59.8 * 80.7 / 60))])
    assert prefer_mix_grid(mix, SR, wrong, right)
    assert not prefer_mix_grid(mix, SR, right, right)
    # Octave-related tempi are the half/double-time logic's call, never a grid swap.
    double = (172.0, [0.2 + k * 60.0 / 172.0 for k in range(int(59.8 * 172 / 60))])
    assert not prefer_mix_grid(mix, SR, double, right)


def test_builds_need_accelerating_onsets_not_one_step() -> None:
    bars = [2.0 * k for k in range(10)]
    beats = [0.5 * k for k in range(40)]

    def onsets(per_bar: list[int]) -> np.ndarray:
        out: list[float] = []
        for bar, count in zip(bars, per_bar):
            out.extend(bar + 2.0 * j / count for j in range(count))
        return np.asarray(out)

    roll = onsets([4, 4, 4, 4, 4, 6, 8, 16, 4, 4])  # snare roll into bar 8
    spans = cf.detect_builds(bars, beats, roll, 20.0)
    assert len(spans) == 1 and spans[0].start == 8.0 and spans[0].end == 16.0
    step = onsets([4, 4, 4, 4, 8, 8, 8, 8, 8, 8])  # verse straight into a busier chorus
    assert cf.detect_builds(bars, beats, step, 20.0) == []
