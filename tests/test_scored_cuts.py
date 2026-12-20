# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The scored cutting engine (video.cut_mode: scored) and the signals it reads."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from mvdirector.audio.cut_features import compute_cut_features, detect_tail_start
from mvdirector.config import VideoConfig
from mvdirector.models import Analysis, CutFeatures, Framing, LyricLine, TimeSpan
from mvdirector.planning import scored_cutter as sc
from mvdirector.planning import segmenter as sg

BEAT = 0.5  # 120 BPM
SR = 22050


def _analysis(
    duration: float = 96.0,
    *,
    energy: list[float] | None = None,
    lines: list[LyricLine] | None = None,
    windows: list[TimeSpan] | None = None,
    features: dict | None = None,
) -> Analysis:
    beats = [round(k * BEAT, 3) for k in range(int(duration / BEAT))]
    bars = beats[::4]
    bar_energy = energy if energy is not None else [0.4] * len(bars)
    return Analysis(
        duration=duration,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=bar_energy,
        vocal_windows=windows or [],
        lyric_lines=lines or [],
        cut_features=CutFeatures(bar_energy=bar_energy, **(features or {})),
    )


def _video(**overrides) -> VideoConfig:
    base = {
        "cut_mode": "scored",
        "min_clip_seconds": 0.9,
        "max_clip_seconds": 8.0,
        "cut_anticipation_frames": 0,
    }
    base.update(overrides)
    return VideoConfig(**base)


def _lengths_in(cuts: list[float], start: float, end: float) -> list[float]:
    inside = [c for c in cuts if start - 1e-6 <= c <= end + 1e-6]
    return [round(b - a, 3) for a, b in zip(inside[:-1], inside[1:])]


def test_section_boundaries_are_hard_anchors_and_clips_stay_in_bounds() -> None:
    lines = [
        LyricLine(text="a", section="Verse 1", start=16.2, end=18.0, timing_source="aligned"),
        LyricLine(text="b", section="Chorus", start=32.1, end=34.0, timing_source="aligned"),
        LyricLine(text="c", section="Verse 2", start=48.1, end=50.0, timing_source="aligned"),
    ]
    analysis = _analysis(lines=lines)
    video = _video()
    cuts = sg.cut_points(analysis, video)
    for anchor in (16.0, 32.0, 48.0):
        assert anchor in cuts
    spans = np.diff(cuts)
    assert cuts[0] == 0.0 and cuts[-1] == analysis.duration
    assert spans.min() >= sc.minimum_floor(analysis, video) - 1e-6
    assert spans.max() <= video.max_clip_seconds + 1e-6


def test_high_energy_cuts_faster_than_low_energy() -> None:
    energy = [0.3] * 8 + [0.95] * 8 + [0.3] * 32
    analysis = _analysis(duration=96.0, energy=energy, features={"novelty_boundaries": [16, 32]})
    cuts = sg.cut_points(analysis, _video())
    calm = np.mean(_lengths_in(cuts, 0.0, 16.0))
    loud = np.mean(_lengths_in(cuts, 16.0, 32.0))
    assert loud < calm
    assert 2 * BEAT - 1e-6 <= loud <= 4 * BEAT + 1e-6
    assert calm >= 4 * BEAT - 1e-6


def test_rising_section_compresses_clip_length() -> None:
    energy = [0.3] * 4 + [0.3 + 0.08 * k for k in range(8)] + [0.95] * 20
    lines = [
        LyricLine(text="a", section="Verse", start=0.1, end=0.5, timing_source="aligned"),
        LyricLine(text="b", section="Build", start=8.1, end=8.5, timing_source="aligned"),
        LyricLine(text="c", section="Drop", start=24.1, end=24.5, timing_source="aligned"),
    ]
    analysis = _analysis(duration=64.0, energy=energy, lines=lines)
    sections = sc.scored_sections(analysis, _video(multi_take_coverage=True))
    assert [s.kind for s in sections] == ["low", "rising", "high"]
    build = _lengths_in(sg.cut_points(analysis, _video(multi_take_coverage=True)), 8.0, 24.0)
    assert build[0] > build[-1]


def test_repeated_chorus_is_tighter_than_the_first() -> None:
    lines = [
        LyricLine(text="c1", section="Chorus", start=16.1, end=16.5, timing_source="aligned"),
        LyricLine(text="v", section="Verse 2", start=32.1, end=32.5, timing_source="aligned"),
        LyricLine(text="c2", section="Chorus", start=48.1, end=48.5, timing_source="aligned"),
    ]
    sections = sc.scored_sections(_analysis(duration=64.0, lines=lines), _video())
    choruses = [s for s in sections if s.label == "Chorus"]
    assert len(choruses) == 2
    assert choruses[1].window_beats[1] < choruses[0].window_beats[1]


def test_bridge_after_loud_chorus_stretches_long() -> None:
    lines = [
        LyricLine(text="c", section="Chorus", start=0.1, end=0.5, timing_source="aligned"),
        LyricLine(text="b", section="Bridge", start=32.1, end=32.5, timing_source="aligned"),
    ]
    energy = [0.95] * 8 + [0.5] * 8
    sections = sc.scored_sections(_analysis(duration=64.0, energy=energy, lines=lines), _video())
    bridge = next(s for s in sections if s.label == "Bridge")
    assert bridge.kind == "stretch"


@pytest.mark.parametrize("weight", [0.0, 5.0])
def test_anti_monotony_breaks_long_runs_of_equal_clips(weight: float) -> None:
    analysis = _analysis(duration=64.0, energy=[0.95] * 32)
    cuts = sg.cut_points(analysis, _video(anti_monotony_weight=weight))
    beats = [round(x / BEAT) for x in np.diff(cuts)]
    longest = max(
        len(run)
        for run in "".join("x" if a == b else "|" for a, b in zip(beats, beats[1:])).split("|")
    )
    if weight:
        assert longest <= 1  # never three equal clip lengths in a row
    assert len(set(beats)) >= 1


def test_cuts_avoid_words_and_prefer_breaths() -> None:
    words = [TimeSpan(start=s + 0.05, end=s + 0.95) for s in np.arange(16.0, 32.0, 1.0)]
    windows = [TimeSpan(start=16.0, end=23.9), TimeSpan(start=24.6, end=32.0)]
    lines = [
        LyricLine(text="x", section="Verse 1", start=16.0, end=23.9, timing_source="aligned"),
        LyricLine(text="y", section="Verse 1", start=24.6, end=32.0, timing_source="aligned"),
    ]
    analysis = _analysis(
        duration=48.0, lines=lines, windows=windows, features={"word_spans": words}
    )
    cuts = sg.cut_points(analysis, _video(cut_anticipation_frames=2, lj_cuts=False))
    assert not [c for c in cuts if any(w.start < c < w.end for w in words)]
    assert any(23.9 <= c <= 24.6 for c in cuts)


def test_outro_tail_is_one_uncut_hold() -> None:
    analysis = _analysis(duration=64.0, features={"tail_start": 58.0})
    cuts = sg.cut_points(analysis, _video())
    assert cuts[-2:] == [58.0, 64.0]


def test_cuts_land_a_few_frames_before_the_beat() -> None:
    analysis = _analysis(duration=32.0)
    on_beat = sg.cut_points(analysis, _video())
    early = sg.cut_points(analysis, _video(cut_anticipation_frames=2, fps=24))
    assert early[0] == 0.0 and early[-1] == 32.0
    for a, b in zip(on_beat[1:-1], early[1:-1]):
        assert b == pytest.approx(a - 2 / 24, abs=1e-3)


def test_pacing_scale_lengthens_holds() -> None:
    analysis = _analysis(duration=64.0)
    fast = sg.cut_points(analysis, _video(pacing_scale=0.5))
    slow = sg.cut_points(analysis, _video(pacing_scale=2.0))
    assert len(fast) > len(slow)


def test_missing_features_fall_back_to_bar_intensity() -> None:
    analysis = _analysis(duration=32.0).model_copy(update={"cut_features": None})
    cuts = sg.cut_points(analysis, _video())
    assert cuts[0] == 0.0 and cuts[-1] == 32.0 and len(cuts) > 2


def test_no_beat_grid_falls_back_to_bar_mode() -> None:
    analysis = Analysis(
        duration=20.0, tempo_bpm=0.0, beats=[], bars=[], bar_intensity=[], vocal_windows=[]
    )
    cuts = sg.cut_points(analysis, _video())
    assert cuts[0] == 0.0 and cuts[-1] == 20.0


def test_detect_tail_start_finds_decay_and_rejects_full_energy_ending() -> None:
    times = np.arange(0, 60.0, 512 / SR)
    full = np.ones_like(times)
    decay = np.where(times < 50.0, 1.0, np.exp(-(times - 50.0) / 2.0))
    tail = detect_tail_start(decay, times, 60.0)
    assert tail is not None and 49.0 <= tail <= 52.0
    assert detect_tail_start(full, times, 60.0) is None
    sung = [TimeSpan(start=51.0, end=58.0)]
    assert detect_tail_start(decay, times, 60.0, sung) is None


def test_compute_cut_features_aligns_with_the_grid() -> None:
    duration = 24.0
    t = np.arange(int(duration * SR)) / SR
    y = np.zeros_like(t, dtype=np.float32)
    beats = [round(k * BEAT, 3) for k in range(int(duration / BEAT))]
    click = (np.sin(2 * np.pi * 80 * t[:800]) * np.exp(-t[:800] * 40)).astype(np.float32)
    for b in beats:
        i = int(b * SR)
        y[i : i + 800] += click
    bars = beats[::4]
    feats = compute_cut_features(
        y, SR, beats=beats, bars=bars, duration=duration, word_spans=[(1.0, 1.4)]
    )
    assert len(feats.bar_energy) == len(bars) == len(feats.bar_energy_slope)
    assert len(feats.bar_onset_density) == len(bars)
    assert len(feats.beat_strength) == len(beats) == len(feats.beat_snare)
    assert all(0.0 <= v <= 1.0 for v in feats.bar_energy + feats.beat_strength)
    assert feats.word_spans == [TimeSpan(start=1.0, end=1.4)]


def test_plan_report_flags_back_to_back_framing(caplog: pytest.LogCaptureFixture) -> None:
    from mvdirector.models import AudioSlice, Shot, ShotType
    from mvdirector.planning.planner import _report_pace

    shots = [
        Shot(
            id=f"s{k:03d}",
            index=k,
            start=round(k * 1.2, 3),
            end=round((k + 1) * 1.2, 3),
            type=ShotType.PERFORMANCE,
            intensity=0.5,
            framing=Framing.WIDE if k < 6 else Framing.CLOSE_UP,
            audio_slice=AudioSlice(
                path=f"assets/audio_slices/s{k:03d}.wav", start=k, end=k + 1, head_handle=0.0
            ),
            num_frames=25,
        )
        for k in range(10)
    ]
    with caplog.at_level(logging.WARNING):
        _report_pace(shots)
    assert "same framing" in caplog.text
    assert "under 1.5s use wide framing" in caplog.text


def test_scored_mode_ignores_min_clip_seconds() -> None:
    energy = [0.95] * 32
    analysis = _analysis(duration=64.0, energy=energy)
    strict = sg.cut_points(analysis, _video(min_clip_seconds=6.0, max_clip_seconds=8.0))
    loose = sg.cut_points(analysis, _video(min_clip_seconds=0.5))
    assert strict == loose
    assert min(np.diff(strict)) < 6.0


def test_grid_index_helpers_match_the_array_reference_including_ties_and_edges() -> None:
    """The bisect lookups behave exactly like the nearest-beat / last-bar array search."""
    rng = np.random.default_rng(7)
    beats = sorted({round(float(x), 3) for x in np.cumsum(rng.uniform(0.2, 0.8, 300))})
    bars = beats[::4]
    probes = [*rng.uniform(-1.0, beats[-1] + 1.0, 400), *beats, *bars]
    probes += [(a + b) / 2 for a, b in zip(beats[:-1], beats[1:])]  # exact ties pick the earlier
    arr, bar_arr = np.asarray(beats), np.asarray(bars)
    for t in probes:
        idx = int(np.argmin(np.abs(arr - t)))
        expected = idx if abs(arr[idx] - t) <= 0.03 else None
        assert sc._beat_index(beats, t) == expected
        bar = int(np.searchsorted(bar_arr, t, side="right")) - 1
        assert sc._bar_index(bars, t) == max(0, min(len(bars) - 1, bar))
    assert sc._beat_index([], 1.0) is None and sc._bar_index([], 1.0) == 0


def test_rapid_singer_handoffs_are_thinned_to_readable_lipsync_shots() -> None:
    """A duet trading lines every 0.75s must not force sub-second shots; spaced ones stay."""
    analysis = _analysis()
    video = _video()
    rapid = [round(20.0 + 0.75 * k, 3) for k in range(14)]  # 20.0 .. 29.75
    spaced = [40.0, 46.0]
    handoffs = [*rapid, *spaced]

    ctx = sc._context(analysis, video, "auto")
    assert ctx is not None
    kept = sc._spaced_handoffs(ctx, handoffs)
    assert all(b - a >= sc._HANDOFF_FLOOR_SECONDS - 1e-6 for a, b in zip(kept[:-1], kept[1:]))
    assert set(spaced) <= set(kept)
    assert len([t for t in kept if t in rapid]) <= 5  # 9.75s of handoffs at >= 2s apart

    anchors, _, _ = sc._hard_anchors(ctx, handoffs)
    forced = [t for t in anchors if t in rapid]
    assert all(b - a >= sc._HANDOFF_FLOOR_SECONDS - 1e-6 for a, b in zip(forced[:-1], forced[1:]))
    cuts = sc.scored_cut_points(analysis, video, handoff_cuts=handoffs)
    assert 40.0 in cuts and 46.0 in cuts
    assert len([c for c in cuts if 20.0 <= c <= 29.75]) < len(rapid)


def test_handoff_spacing_never_exceeds_a_tiny_max_clip() -> None:
    analysis = _analysis()
    video = _video(max_clip_seconds=1.5, min_clip_seconds=0.5)
    ctx = sc._context(analysis, video, "auto")
    assert ctx is not None
    handoffs = [10.0, 11.5, 13.0]
    assert sc._spaced_handoffs(ctx, handoffs) == handoffs


def _rubato_analysis(pulse_in_bridge: float) -> Analysis:
    """Grid-locked song with a free-time bridge (32-48 s) whose phrases ignore the grid."""
    duration = 64.0
    starts = [32.37, 35.81, 39.43, 43.12]
    windows = [TimeSpan(start=s, end=s + 2.6) for s in starts]
    beats = [round(k * BEAT, 3) for k in range(int(duration / BEAT))]
    pulse = [pulse_in_bridge if 32.0 <= b < 48.0 else 1.0 for b in beats]
    return _analysis(duration=duration, windows=windows, features={"beat_pulse": pulse})


def test_cuts_follow_phrasing_where_the_music_leaves_the_grid() -> None:
    video = _video(cut_anticipation_frames=2, fps=24, lj_cuts=False)
    loose = sg.cut_points(_rubato_analysis(0.0), video)
    tight = sg.cut_points(_rubato_analysis(1.0), video)
    entries = {round(s - 0.1, 3) for s in (32.37, 35.81, 39.43, 43.12)}
    bridge_loose = [c for c in loose if 32.0 < c < 48.0]
    bridge_tight = [c for c in tight if 32.0 < c < 48.0]
    # Off the grid, cuts land on the phrase entries, un-anticipated.
    assert len(entries & set(bridge_loose)) >= 2
    # On the grid, the same passage cuts on (anticipated) beats and ignores the entries.
    assert not entries & set(bridge_tight)
    assert all(abs((c + 2 / 24) / BEAT - round((c + 2 / 24) / BEAT)) < 0.01 for c in bridge_tight)
    # Outside the bridge both plans keep to the anticipated beat grid.
    outside = [c for c in loose if 0.0 < c < 31.0]
    assert outside and all(
        abs((c + 2 / 24) / BEAT - round((c + 2 / 24) / BEAT)) < 0.01 for c in outside
    )


def test_beat_pulse_scores_grid_fit_locally() -> None:
    from mvdirector.audio.cut_features import beat_pulse

    beats = [k * BEAT for k in range(96)]
    rng = np.random.default_rng(3)
    locked = np.asarray([b + 0.01 for b in beats[:32]])
    free = np.sort(rng.uniform(16.0, 32.0, 80))  # 16-32 s (beats 32-63): onsets ignore the grid
    tail = np.asarray([b for b in beats[64:]])
    pulse = beat_pulse(beats, np.concatenate([locked, free, tail]))
    assert min(pulse[4:28]) > 0.9
    assert max(pulse[37:59]) < 0.4
    assert min(pulse[68:92]) > 0.9
    assert beat_pulse(beats, np.asarray([]))[10] == 0.5  # nothing to judge: neutral


def test_out_of_range_beat_pulse_is_clamped_to_its_documented_effect() -> None:
    # A hand-edited analysis.json can hold any finite pulse; it must act like the nearest bound.
    video = _video(cut_anticipation_frames=2, fps=24, lj_cuts=False)
    assert sg.cut_points(_rubato_analysis(-50.0), video) == sg.cut_points(
        _rubato_analysis(0.0), video
    )
    assert sg.cut_points(_rubato_analysis(50.0), video) == sg.cut_points(
        _rubato_analysis(1.0), video
    )


def test_beat_pulse_stays_fast_on_a_very_long_song() -> None:
    import time

    from mvdirector.audio.cut_features import beat_pulse

    rng = np.random.default_rng(5)
    small_beats = np.arange(2_700) * 0.5
    small_onsets = np.sort(rng.uniform(0.0, small_beats[-1], small_beats.size * 4))
    t0 = time.process_time()
    beat_pulse(small_beats, small_onsets)
    small_elapsed = max(time.process_time() - t0, 1e-3)

    beats = np.arange(21_600) * 0.5  # three hours at 120 BPM (8x larger)
    onsets = np.sort(rng.uniform(0.0, beats[-1], beats.size * 4))
    started = time.process_time()
    pulse = beat_pulse(beats, onsets)
    large_elapsed = time.process_time() - started
    # Bisecting stays near-linear (~8x); quadratic masking would be ~64x slower.
    assert large_elapsed < max(5.0, small_elapsed * 16.0)
    assert len(pulse) == beats.size


def test_anti_monotony_dampened_when_target_clamped_to_max_clip() -> None:
    # Ballad low window is 8-16 beats (4-8 s at 120 BPM); with max_clip_seconds=4.0,
    # lo_s == max_clip so calm holds should not be broken by artificial short cuts.
    analysis = _analysis(duration=24.0, energy=[0.2] * 12)
    video = _video(max_clip_seconds=4.0, anti_monotony_weight=4.0, cut_anticipation_frames=0)
    cuts = sg.cut_points(analysis, video, genre_override="ballad")
    spans = [round(b - a, 3) for a, b in zip(cuts[:-1], cuts[1:])]
    assert all(s == 4.0 for s in spans), f"Expected uniform 4.0s holds when clamped, got {spans}"


def test_anticipation_steps_down_to_one_frame_at_fast_tempos() -> None:
    fast_bpm = 150.0
    beat_s = 60.0 / fast_bpm
    duration = 16.0
    beats = [round(k * beat_s, 3) for k in range(int(duration / beat_s))]
    bars = beats[::4]
    analysis = Analysis(
        duration=duration,
        tempo_bpm=fast_bpm,
        beats=beats,
        bars=bars,
        bar_intensity=[0.7] * len(bars),
        vocal_windows=[],
    )
    video_2f = _video(cut_anticipation_frames=2, fps=24, lj_cuts=False)
    video_1f = _video(cut_anticipation_frames=1, fps=24, lj_cuts=False)
    cuts_2f = sg.cut_points(analysis, video_2f, genre_override="dance_pop")
    cuts_1f = sg.cut_points(analysis, video_1f, genre_override="dance_pop")
    assert cuts_2f == cuts_1f
    assert len(cuts_2f) >= 4
    # Verify interior cuts are shifted by 1 frame (not 2) ahead of a beat.
    beat_set = set(beats)
    one_frame = round(1 / 24, 3)
    assert any(any(abs((c + one_frame) - b) <= 0.002 for b in beat_set) for c in cuts_2f[1:-1])


def test_drop_payoff_widens_opening_shot_after_rising_build() -> None:
    from mvdirector.audio import genre as genre_mod
    from mvdirector.planning import scored_cutter as sc

    analysis = _analysis(duration=16.0, energy=[0.8] * 8)
    video = _video(
        max_clip_seconds=8.0,
        anti_monotony_weight=0.0,
        cut_anticipation_frames=0,
        lj_cuts=False,
    )
    ctx = sc._context(analysis, video, "pop")
    assert ctx is not None
    profile = genre_mod.profile_for("pop")
    # Pop high window is (2, 4) beats = (1.0, 2.0)s at 120 BPM.
    # Place strong salience at 2.5s (inside 1.35x * 2.0 = 2.7s payoff window) vs 2.0s.
    section = sc.ScoredSection(
        start=0.0,
        end=8.0,
        kind="high",
        label="Chorus",
        energy=0.85,
        slope=0.0,
        window_beats=(2.0, 4.0),
        ramp_beats=(2.0, 4.0),
        drive=1.0,
        profile=profile,
    )
    times = [2.0, 2.5, 4.0, 6.0]
    salience = [0.6, 0.9, 0.5, 0.5]
    normal = sc._solve_section(ctx, section, times, salience, drop_payoff=False)
    payoff = sc._solve_section(ctx, section, times, salience, drop_payoff=True)
    assert normal[1] == 2.0
    assert payoff[1] == 2.5


def test_standalone_scored_cuts_enforce_playable_motion_floor() -> None:
    """Standalone 1:1 scored cuts stay >= 1.5s across fast genres; ballads keep 2.5s."""
    for genre_name in ("pop", "dance_pop", "rock", "edm", "hiphop"):
        energy = [0.3] * 4 + [0.3 + 0.08 * k for k in range(8)] + [0.95] * 20
        analysis = _analysis(duration=64.0, energy=energy)
        standalone_video = _video(multi_take_coverage=False)
        cuts = sg.cut_points(analysis, standalone_video, genre_override=genre_name)
        spans = np.diff(cuts)
        assert spans.min() >= 1.5 - 1e-6, f"{genre_name} emitted {spans.min():.3f}s standalone cut"
        assert sc.minimum_floor(analysis, standalone_video, genre_override=genre_name) == 1.5

    ballad = _analysis(duration=64.0, energy=[0.3] * 32)
    ballad_cuts = sg.cut_points(ballad, _video(multi_take_coverage=False), genre_override="ballad")
    assert np.diff(ballad_cuts).min() >= 2.5 - 1e-6
    # With multi_take_coverage=True, sub-second genre floors remain available for sliced bursts.
    pop = _analysis(duration=64.0, energy=[0.95] * 32)
    assert sc.minimum_floor(pop, _video(multi_take_coverage=True), genre_override="pop") < 1.0
