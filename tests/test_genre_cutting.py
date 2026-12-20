# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Genre profiles, grid anchoring, structural anchors and transition typing for scored cuts."""

from __future__ import annotations

import time

import numpy as np
import pytest
from pydantic import ValidationError

from mvdirector.audio import cut_features as cf
from mvdirector.audio import genre as genre_mod
from mvdirector.config import MusicConfig, ProjectConfig, VideoConfig
from mvdirector.models import (
    Analysis,
    CutFeatures,
    GenreInference,
    LyricLine,
    MusicalFeatures,
    TimeSpan,
    TrackProfile,
)
from mvdirector.planning import scored_cutter as sc
from mvdirector.planning import segmenter as sg

BEAT = 0.5


def _analysis(
    duration: float = 64.0,
    *,
    energy: list[float] | None = None,
    lines: list[LyricLine] | None = None,
    genre: str | None = None,
    features: dict | None = None,
    mode: str | None = None,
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
        vocal_windows=[],
        lyric_lines=lines or [],
        cut_features=CutFeatures(bar_energy=bar_energy, **(features or {})),
        genre=(
            GenreInference(genre=genre, source="config", confidence=1.0)  # type: ignore[arg-type]
            if genre
            else None
        ),
        musical_features=(
            MusicalFeatures(
                mode=mode,  # type: ignore[arg-type]
                brightness="balanced",
                spectral_centroid_hz=2000.0,
                percussiveness="balanced",
                percussive_ratio=0.5,
                dynamic_range="moderate",
            )
            if mode
            else None
        ),
    )


def _video(**overrides) -> VideoConfig:
    base = {
        "cut_mode": "scored",
        "min_clip_seconds": 0.5,
        "max_clip_seconds": 8.0,
        "cut_anticipation_frames": 0,
    }
    base.update(overrides)
    return VideoConfig(**base)


def _mean_clip(cuts: list[float]) -> float:
    return float(np.mean(np.diff(cuts)))


# ----------------------------------------------------------------------- genre decisions


@pytest.mark.parametrize(
    ("style", "expected"),
    [
        ("melancholic trap, 808s, 148 BPM", "hiphop"),
        ("uplifting progressive trance with a big riser", "edm"),
        ("piano ballad, intimate vocal", "ballad"),
        ("80s power ballad with distorted guitars", "ballad"),
        ("alt rock, distorted guitars, live drums", "rock"),
        ("glossy synth-pop dance anthem", "dance_pop"),
        ("indie pop", "pop"),
    ],
)
def test_style_text_names_the_genre(style: str, expected: str) -> None:
    result = genre_mod.infer_genre(style_text=style)
    assert result.genre == expected
    assert result.source == "style"


def test_config_genre_overrides_style() -> None:
    result = genre_mod.infer_genre(style_text="trap", override="ballad")
    assert (result.genre, result.source) == ("ballad", "config")


def test_genre_inferred_from_lyrics_tempo_and_key_without_style() -> None:
    rap = TrackProfile(rap_or_fast_vocal=True, syllables_per_second=5.0)
    assert genre_mod.infer_genre(tempo_bpm=145, profile=rap).genre == "hiphop"

    slow = genre_mod.infer_genre(
        tempo_bpm=72,
        mode="minor",
        profile=TrackProfile(syllables_per_second=1.8),
    )
    assert slow.genre == "ballad" and slow.source == "inferred"

    hook = "\n".join(["[Chorus]", *["dance with me tonight"] * 6, "[Verse]", "a", "b"])
    feats = MusicalFeatures(
        mode="major",
        brightness="bright",
        spectral_centroid_hz=3000.0,
        percussiveness="percussive",
        percussive_ratio=0.7,
        dynamic_range="moderate",
    )
    pop = genre_mod.infer_genre(lyrics_text=hook, tempo_bpm=124, mode="major", features=feats)
    assert pop.genre == "dance_pop"
    assert pop.reasons


def test_parse_bpm_key_and_half_time() -> None:
    assert genre_mod.parse_bpm("dark trap, 148 BPM, A minor") == 148.0
    assert genre_mod.parse_bpm("83.3bpm ballad") == 83.3
    assert genre_mod.parse_bpm("no tempo here") is None
    assert genre_mod.parse_key("dark trap, 148 BPM, A minor") == ("A", "minor")
    assert genre_mod.parse_key("key of F# major") == ("F#", "major")
    assert genre_mod.parse_key("Bb maj") == ("Bb", "major")
    assert genre_mod.mentions_half_time("half-time groove")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # The article "a" is not the tonic A (LLM-written style.md says this all the time).
        ("rooted in a minor key with a slow, deliberate tempo", None),
        ("Written in a minor key, around 90 BPM", None),
        ("sung in a major key", None),
        ("A major-key anthem for the summer", None),
        ("A minor key change lifts the bridge, then E major", ("E", "major")),
        # Real keys still parse, including after a "key" prefix in lowercase.
        ("A minor ballad", ("A", "minor")),
        ("a melancholic song in A minor", ("A", "minor")),
        ("in the key: a minor", ("A", "minor")),
        ("key of f# minor", ("F#", "minor")),
        ("verse in e minor", ("E", "minor")),
        ("F sharp minor", ("F#", "minor")),
        ("C# MINOR", ("C#", "minor")),
    ],
)
def test_parse_key_ignores_the_article_a(text: str, expected: tuple[str, str] | None) -> None:
    assert genre_mod.parse_key(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "A" + " " * 20_000 + "x",
        "A" + " " * 5_000 + "sharp" + " " * 5_000 + "x",
        "A minor" + " " * 20_000 + "x",
        "key of " + " " * 20_000 + "x",
    ],
)
def test_parse_key_stays_linear_on_long_blank_runs(text: str) -> None:
    """Long whitespace in style.md must not make the key regex backtrack for seconds."""
    start = time.perf_counter()
    genre_mod.parse_key(text)
    assert time.perf_counter() - start < 0.25


def test_music_config_section() -> None:
    cfg = ProjectConfig.model_validate({"music": {"genre": "edm", "bpm": 128, "key": " F  major "}})
    assert cfg.music.genre == "edm" and cfg.music.bpm == 128 and cfg.music.key == "F major"
    with pytest.raises(ValueError):
        ProjectConfig.model_validate({"music": {"genre": "polka"}})


def test_power_ballad_blends_toward_rock_when_drums_drive() -> None:
    calm = genre_mod.blended_profile("ballad", 0.0)
    full = genre_mod.blended_profile("ballad", 1.0)
    assert calm.low == genre_mod.PROFILES["ballad"].low
    assert full.high == genre_mod.PROFILES["rock"].high
    assert full.drum_weight > calm.drum_weight
    assert full.floor_seconds < calm.floor_seconds


# --------------------------------------------------------------------- genre in the cutter


def test_ballad_holds_longer_than_dance_pop() -> None:
    ballad = sg.cut_points(_analysis(genre="ballad"), _video())
    dance = sg.cut_points(_analysis(genre="dance_pop"), _video())
    assert _mean_clip(ballad) > 1.5 * _mean_clip(dance)
    assert min(np.diff(ballad)) >= genre_mod.PROFILES["ballad"].floor_seconds - 1e-6


def test_genre_override_beats_analysed_genre() -> None:
    analysis = _analysis(genre="ballad")
    assert sc.resolve_genre(analysis, "edm") == "edm"
    assert sc.resolve_genre(analysis) == "ballad"


def test_half_time_doubles_the_visual_beat() -> None:
    normal = sg.cut_points(_analysis(genre="pop"), _video())
    half = sg.cut_points(_analysis(genre="pop", features={"visual_beat_multiple": 2}), _video())
    assert _mean_clip(half) > _mean_clip(normal)


def test_final_chorus_is_densest() -> None:
    lines = []
    for start, section in ((0, "Chorus"), (16, "Verse 2"), (32, "Chorus"), (48, "Chorus 3")):
        lines.append(
            LyricLine(
                text="x",
                section="Chorus" if section == "Chorus 3" else section,
                start=start + 0.1,
                end=start + 0.4,
                timing_source="aligned",
            )
        )
    lines[3] = lines[3].model_copy(update={"section": "Final Chorus"})
    energy = [0.95] * 8 + [0.4] * 8 + [0.95] * 16
    sections = sc.scored_sections(_analysis(energy=energy, lines=lines, genre="pop"), _video())
    choruses = [s for s in sections if s.kind == "high"]
    assert choruses[-1].final
    assert choruses[-1].window_beats[1] < choruses[1].window_beats[1] < choruses[0].window_beats[1]


def test_major_key_holds_calm_shots_longer() -> None:
    major = sc.scored_sections(_analysis(genre="pop", mode="major"), _video())
    minor = sc.scored_sections(_analysis(genre="pop", mode="minor"), _video())
    assert major[0].window_beats[1] > minor[0].window_beats[1]


def test_drum_fill_unlocks_one_beat_accents() -> None:
    density = [0.75] * 32
    density[6] = 1.0
    energy = [0.95] * 32
    feats = {"bar_onset_density": density, "beat_strength": [0.9] * 128}
    analysis = _analysis(energy=energy, genre="pop", features=feats)
    cuts = sg.cut_points(analysis, _video(min_clip_seconds=0.5, multi_take_coverage=True))
    fill = [round(b - a, 3) for a, b in zip(cuts, cuts[1:]) if 12.0 <= a < 16.0]
    assert any(d <= 1.5 * BEAT for d in fill)


def test_edm_rewards_16_beat_phrase_starts() -> None:
    analysis = _analysis(genre="edm", energy=[0.95] * 32)
    cuts = sg.cut_points(analysis, _video())
    phrase_starts = {round(k * 16 * BEAT, 3) for k in range(1, 8)}
    assert len(phrase_starts & set(cuts)) >= 5


# ---------------------------------------------------------------------- structural anchors


def test_a_lone_audio_signal_is_not_an_anchor_but_two_agreeing_are() -> None:
    lone = _analysis(genre="pop", features={"novelty_boundaries": [17.0]})
    anchors, _, hints = sc._hard_anchors(sc._context(lone, _video(), "auto"), [])
    assert 16.0 not in anchors and 16.0 in hints

    agree = _analysis(genre="pop", features={"novelty_boundaries": [17.0], "bass_entries": [16.2]})
    anchors, _, _ = sc._hard_anchors(sc._context(agree, _video(), "auto"), [])
    assert 16.0 in anchors


def test_hiphop_drum_mute_anchors_on_its_own() -> None:
    mutes = {"drum_mutes": [TimeSpan(start=20.5, end=21.5)]}
    hiphop = sc._context(_analysis(genre="hiphop", features=mutes), _video(), "auto")
    pop = sc._context(_analysis(genre="pop", features=mutes), _video(), "auto")
    assert 21.5 in sc._hard_anchors(hiphop, [])[0]
    assert 21.5 not in sc._hard_anchors(pop, [])[0]


# ----------------------------------------------------------------------- grid anchoring


def test_half_time_detection_needs_a_beat_three_snare() -> None:
    positions = [k % 4 for k in range(64)]
    trap = [1.0 if k % 4 == 2 else 0.2 for k in range(64)]
    backbeat = [1.0 if k % 4 in (1, 3) else 0.2 for k in range(64)]
    assert cf.is_half_time(trap, positions, 4, 148.0)
    assert not cf.is_half_time(backbeat, positions, 4, 148.0)
    assert not cf.is_half_time(trap, positions, 4, 90.0)


def test_double_time_needs_a_fast_grid_or_a_named_style() -> None:
    assert genre_mod.is_double_time(174.0)
    assert not genre_mod.is_double_time(128.0)
    assert genre_mod.is_double_time(140.0, "liquid drum and bass, rolling breaks")
    assert not genre_mod.is_double_time(87.0, "drum & bass at half speed")
    assert not genre_mod.is_double_time(140.0, "big room house")


def test_drum_mutes_and_bass_entries() -> None:
    beats = [k * BEAT for k in range(24)]
    strength = [0.8] * 24
    strength[10] = strength[11] = 0.05
    mutes = cf.detect_drum_mutes(beats, strength, 12.0)
    assert mutes == [TimeSpan(start=5.0, end=6.0)]
    spans = [
        TimeSpan(start=0.0, end=10.0),
        TimeSpan(start=10.5, end=20.0),
        TimeSpan(start=30, end=40),
    ]
    assert cf.bass_entries(spans) == [30.0]


def test_detect_beats_honours_a_tight_tempo_prior() -> None:
    from mvdirector.audio.analysis import ANALYSIS_SR, detect_beats

    sr = ANALYSIS_SR
    import librosa

    y = librosa.clicks(times=np.arange(0.1, 20.0, 60 / 83.3), sr=sr, length=sr * 20)
    tempo, beats = detect_beats(y, sr, hint_bpm=83.3, tight_prior=True)
    assert tempo == pytest.approx(83.3, rel=0.04)
    assert len(beats) > 20


# --------------------------------------------------------------------------- transitions


def test_ballad_dissolves_into_calm_passages_and_pop_hard_cuts() -> None:
    calm = {"beat_strength": [0.1] * 128}
    ballad = _analysis(genre="ballad", features=calm)
    cuts = sg.cut_points(ballad, _video())
    kinds = sc.scored_transitions(ballad, _video(), cuts)
    assert kinds[0] == "cut" and "blend" in kinds[1:]

    driving = {"beat_strength": [0.9] * 128, "bar_onset_density": [0.9] * 32}
    rock = _analysis(genre="rock", features=driving)
    rock_cuts = sg.cut_points(rock, _video())
    assert set(sc.scored_transitions(rock, _video(), rock_cuts)) == {"cut"}


def test_edm_flashes_onto_the_drop() -> None:
    energy = [0.3] * 8 + [0.95] * 24
    lines = [
        LyricLine(text="b", section="Build", start=0.1, end=0.4, timing_source="aligned"),
        LyricLine(text="d", section="Drop", start=16.1, end=16.4, timing_source="aligned"),
    ]
    analysis = _analysis(genre="edm", energy=energy, lines=lines)
    cuts = sg.cut_points(analysis, _video())
    kinds = sc.scored_transitions(analysis, _video(), cuts)
    assert kinds[cuts.index(16.0)] == "flash"


def test_segments_carry_transitions_only_in_auto_mode() -> None:
    analysis = _analysis(genre="ballad", features={"beat_strength": [0.1] * 128})
    auto = sg.segment(analysis, _video())
    assert {s.transition for s in auto} <= {"cut", "blend", "flash"}
    assert any(s.transition == "blend" for s in auto)
    manual = sg.segment(analysis, _video(transition_typing="global"))
    assert all(s.transition is None for s in manual)


def test_beat_grid_is_extended_across_a_drumless_intro_and_break() -> None:
    from mvdirector.audio.analysis import fill_beat_gaps

    drummed = [round(10.0 + k * BEAT, 3) for k in range(20)]  # drums enter at 10 s
    drummed += [round(25.0 + k * BEAT, 3) for k in range(10)]  # break from 19.5 s to 25 s
    filled = fill_beat_gaps(drummed, 32.0)
    assert filled[0] == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(np.diff(filled), BEAT, atol=0.03)
    assert filled[-1] > 31.0
    assert set(drummed) <= {round(b, 3) for b in filled}


@pytest.mark.parametrize("text", ["80-90 BPM", "80–90 bpm", "80 to 90 BPM", "a 92.5-96 bpm groove"])
def test_a_tempo_range_is_not_held_as_an_exact_tempo(text: str) -> None:
    """A tight +/-3% prior at the top of a range would exclude the real tempo."""
    assert genre_mod.parse_bpm(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "148 BPM",
        "dark trap, 148 bpm",
        "1999 vibes, 120 BPM",
        "released 2019 - 120 BPM",
        "v1.2 - 128 bpm",
        "Track-2 120 BPM",
    ],
)
def test_a_single_stated_tempo_is_still_read(text: str) -> None:
    assert genre_mod.parse_bpm(text) is not None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("A minor", ("A", "minor")),
        ("Am", ("A", "minor")),
        ("F#m", ("F#", "minor")),
        ("Bbm", ("Bb", "minor")),
        ("Bb", ("Bb", "major")),
        ("G", ("G", "major")),
        ("C# min", ("C#", "minor")),
        ("Eb maj", ("Eb", "major")),
        ("F sharp minor", ("F#", "minor")),
        ("B♭ major", ("Bb", "major")),
    ],
)
def test_music_key_accepts_common_shorthand(value: str, expected: tuple[str, str]) -> None:
    assert genre_mod.parse_key_setting(value) == expected
    assert MusicConfig(key=value).key == " ".join(value.split())


@pytest.mark.parametrize("value", ["H minor", "dorian", "A minor please", "123", "Am7"])
def test_an_unreadable_music_key_is_rejected_at_load(value: str) -> None:
    """Silently ignoring it would also block the key stated in style.md."""
    with pytest.raises(ValidationError, match="is not a key"):
        MusicConfig(key=value)


def test_tight_tempo_prior_falls_back_when_librosa_has_no_prior(monkeypatch) -> None:
    """pyproject allows librosa versions whose beat_track lacks ``prior``."""
    import librosa

    from mvdirector.audio import analysis

    real = librosa.beat.beat_track
    calls: list[dict] = []

    def no_prior(*args, **kwargs):
        calls.append(kwargs)
        if "prior" in kwargs:
            raise TypeError("beat_track() got an unexpected keyword argument 'prior'")
        return real(*args, **kwargs)

    monkeypatch.setattr(librosa.beat, "beat_track", no_prior)
    sr = 22050
    clicks = np.zeros(sr * 8)
    clicks[:: int(sr * 0.5)] = 1.0  # 120 BPM
    tempo, beats = analysis.detect_beats(clicks, sr, hint_bpm=120.0, tight_prior=True)
    assert len(calls) == 2 and "prior" not in calls[1] and calls[1]["start_bpm"] == 120.0
    assert beats and 110.0 <= tempo <= 130.0


# ------------------------------------------------------- harmony, builds, buckets, L/J cuts


def _ballad_verse(n_lines: int = 7, line: float = 7.6, gap: float = 1.0):
    """Ballad verse lines with breaths between them and 0.4 s words every 0.5 s."""
    lines, words, t = [], [], 0.3
    for _ in range(n_lines):
        lines.append(
            LyricLine(text="la", section="Verse 1", start=t, end=t + line, timing_source="aligned")
        )
        words.extend(
            TimeSpan(start=round(t + 0.5 * j, 3), end=round(t + 0.5 * j + 0.4, 3))
            for j in range(int(line / 0.5))
        )
        # The last word of each line is held to the line end.
        words[-1] = TimeSpan(start=words[-1].start, end=round(t + line, 3))
        t += line + gap
    return lines, words


def test_ballad_breath_cuts_become_l_and_j_cuts() -> None:
    lines, words = _ballad_verse()
    windows = [TimeSpan(start=ln.start, end=ln.end) for ln in lines]
    calm = {"beat_strength": [0.05] * 128, "bar_onset_density": [0.05] * 32, "word_spans": words}
    analysis = _analysis(genre="ballad", lines=lines, features=calm).model_copy(
        update={"vocal_windows": windows}
    )
    plain = sg.cut_points(analysis, _video(lj_cuts=False))
    offset = sg.cut_points(analysis, _video(lj_cuts=True))
    assert plain != offset
    ends = [ln.end for ln in lines]
    starts = [ln.start for ln in lines]
    moved = [c for c in offset if c not in plain]
    l_cuts = [c for c in moved if any(0.15 <= e - c <= 0.55 for e in ends)]
    j_cuts = [c for c in moved if any(0.15 <= c - s <= 0.55 for s in starts)]
    assert l_cuts and j_cuts  # the two devices alternate
    for c in moved:  # an L-cut sits in a held last word, a J-cut on a word edge
        inside = [w for w in words if w.start < c < w.end]
        assert not inside or c - inside[0].start >= 0.15
    assert all(c * 24 == pytest.approx(round(c * 24), abs=0.05) for c in moved)


def test_l_and_j_cuts_stay_out_of_driving_sections() -> None:
    lines, words = _ballad_verse()
    windows = [TimeSpan(start=ln.start, end=ln.end) for ln in lines]
    driving = {"beat_strength": [0.9] * 128, "bar_onset_density": [0.9] * 32, "word_spans": words}
    analysis = _analysis(genre="dance_pop", lines=lines, features=driving).model_copy(
        update={"vocal_windows": windows}
    )
    assert sg.cut_points(analysis, _video(lj_cuts=True)) == sg.cut_points(
        analysis, _video(lj_cuts=False)
    )


def test_a_rising_slope_needs_accelerating_onsets_to_count_as_a_build() -> None:
    energy = [round(v, 3) for v in np.linspace(0.1, 0.65, 16)]
    unmeasured = _analysis(duration=32.0, energy=energy)
    steady = _analysis(duration=32.0, energy=energy, features={"build_spans": []})
    roll = _analysis(
        duration=32.0, energy=energy, features={"build_spans": [TimeSpan(start=8.0, end=32.0)]}
    )
    kinds = {
        name: {s.kind for s in sc.scored_sections(a, _video())}
        for name, a in (("unmeasured", unmeasured), ("steady", steady), ("roll", roll))
    }
    assert kinds["unmeasured"] == {"rising"}  # older analyses: the slope alone still decides
    assert kinds["steady"] == {"low"}
    assert kinds["roll"] == {"rising"}


def test_chord_changes_and_cadences_raise_salience_most_in_ballads() -> None:
    features = {"chord_changes": [8.0, 16.0], "cadences": [16.0]}
    ballad = _analysis(genre="ballad", features=features)
    rock = _analysis(genre="rock", features=features)
    times = [7.5, 8.0, 16.0]
    for analysis, genre in ((ballad, "ballad"), (rock, "rock")):
        ctx = sc._context(analysis, _video(), "auto")
        assert ctx is not None
        plain, chord, cadence = sc._candidate_salience(ctx, times, genre_mod.profile_for(genre), {})
        assert plain < chord < cadence
    ballad_ctx = sc._context(ballad, _video(), "auto")
    rock_ctx = sc._context(rock, _video(), "auto")
    assert ballad_ctx is not None and rock_ctx is not None
    b = sc._candidate_salience(ballad_ctx, [7.5, 8.0], genre_mod.profile_for("ballad"), {})
    r = sc._candidate_salience(rock_ctx, [7.5, 8.0], genre_mod.profile_for("rock"), {})
    assert b[1] - b[0] > r[1] - r[0]


def test_ballad_dissolves_on_a_chord_change_the_drums_do_not_mark() -> None:
    n_beats = 128
    harmonic = [0.9 if k % 8 == 0 else 0.0 for k in range(n_beats)]
    lines = [LyricLine(text="c", section="Chorus", start=0.1, end=0.5, timing_source="aligned")]
    features = {
        "beat_strength": [0.1] * n_beats,
        "beat_harmonic_change": harmonic,
        "chord_changes": [k * BEAT for k in range(0, n_beats, 8)],
    }
    analysis = _analysis(genre="ballad", energy=[0.9] * 32, lines=lines, features=features)
    cuts = sg.cut_points(analysis, _video())
    kinds = sc.scored_transitions(analysis, _video(), cuts)
    assert {s.kind for s in sc.scored_sections(analysis, _video())} == {"high"}
    for t, kind in zip(cuts[1:-1], kinds[1:]):
        on_chord = harmonic[round(t / BEAT)] >= 0.5
        assert kind == ("blend" if on_chord else "cut")
    assert "blend" in kinds


def test_clip_buckets_pull_lengths_toward_source_clip_sizes() -> None:
    assert sc._bucket_cost(1.4, [3.0, 6.0]) == 0.0  # a slice of a longer take
    assert sc._bucket_cost(2.9, [3.0, 6.0]) < sc._bucket_cost(4.2, [3.0, 6.0])
    assert sc._bucket_cost(5.8, [3.0, 6.0]) < 0.1
    assert sc._bucket_cost(3.0, []) == 0.0
    analysis = _analysis(duration=96.0)
    free = np.diff(sg.cut_points(analysis, _video()))
    leaning = np.diff(sg.cut_points(analysis, _video(clip_bucket_seconds=[3.0])))
    assert np.mean(np.abs(leaning - 3.0)) < np.mean(np.abs(free - 3.0))


def test_clip_bucket_setting_is_validated() -> None:
    assert VideoConfig(clip_bucket_seconds=[6, 3, 3]).clip_bucket_seconds == [3.0, 6.0]
    with pytest.raises(ValidationError):
        VideoConfig(clip_bucket_seconds=[0.0])


@pytest.mark.parametrize(
    ("style", "expected"),
    [
        # Texture descriptors (cinematic/orchestral/piano/acoustic/808s) must not override
        # explicit driving genres.
        ("Epic uplifting tech-trance anthem, 138 BPM, cinematic orchestral strings, piano", "edm"),
        ("Pop-disco with tight sidechain pump, bright staccato piano, rolling bass", "dance_pop"),
        ("upbeat Latin dance-pop, driving congas, bright brass stabs, piano montuno", "dance_pop"),
        ("dark pop, icy synth-pop, punchy 808 bass, detached vocal", "dance_pop"),
        ("Pop rock, acoustic guitar, crunchy chorus guitars, 134 BPM", "rock"),
        # Texture-only styles still select ballad, and pop ballads stay ballad over chorus rock.
        ("Intimate solo piano and string quartet, sparse reverb", "ballad"),
        ("90s pop ballad, slow tempo, power pop rock chorus, emotional guitar solo", "ballad"),
    ],
)
def test_texture_descriptors_do_not_override_explicit_genres(style: str, expected: str) -> None:
    assert genre_mod.infer_genre(style_text=style).genre == expected


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Instrumental Intro", ("low", "intro")),
        ("Drop – short instrumental with vocal chops", ("high", "chorus")),
        ("Instrumental Break", ("contrast", "bridge")),
        ("Mambo", ("contrast", "bridge")),
        ("Soneo: Voice A", ("high", "chorus")),
        ("Fade Out", ("low", "outro")),
        ("End", ("low", "outro")),
        ("Chorus: Both", ("high", "chorus")),
        ("Chorus - big end", ("high", "chorus")),
        # Word-boundary guard: "Unbreakable" must not trigger "break".
        ("Unbreakable", (None, None)),
        ("Universe", (None, None)),
        # Spelling variants keep their family (and one canonical family name).
        ("Buildup", ("rising", "pre-chorus")),
        ("Build-Up", ("rising", "pre-chorus")),
        ("Postchorus", ("low", "post-chorus")),
        ("Post Chorus", ("low", "post-chorus")),
        ("Middle-8", ("contrast", "bridge")),
    ],
)
def test_section_family_handles_instrumental_end_and_word_boundaries(
    label: str, expected: tuple[str | None, str | None]
) -> None:
    assert sc._section_family(label) == expected
