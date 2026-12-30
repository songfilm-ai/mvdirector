# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for non-QC QA fixes across audio, config, models, tuning, and runner."""

from __future__ import annotations

import numpy as np
import pytest

from mvdirector.audio import analysis as analysis_mod
from mvdirector.audio.lyrics import (
    apply_section_marker_overrides,
    apply_section_marker_overrides_with_report,
)
from mvdirector.config import MusicConfig, ProjectConfig, SectionMarkerOverride
from mvdirector.generation.preflight import lint_reference_coverage
from mvdirector.generation.runner import ShotRunner
from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    Framing,
    LyricLine,
    Manifest,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    dedupe_exclusions,
    normalize_exclusions,
)
from mvdirector.planning.prompts import sync_bible_exclusions
from mvdirector.tuning import profile_track, recommend_adjustments


class TestBeatGridTempoDerivation:
    """B4: displayed tempo derives from tracked beat grid rather than lag-bin quantization."""

    @pytest.mark.parametrize(
        ("true_bpm", "quantized_bpm"),
        [
            (96.8, 94.0),
            (127.4, 124.0),
            (142.3, 138.0),
        ],
    )
    def test_detect_beats_refines_quantized_lag_bin_tempo(
        self,
        monkeypatch: pytest.MonkeyPatch,
        true_bpm: float,
        quantized_bpm: float,
    ):
        # Simulate non-integer beat grids where librosa's scalar tempo quantizes to a nearby bin.
        sr = 22050
        hop = analysis_mod.HOP_LENGTH
        period = 60.0 / true_bpm
        beat_times = np.arange(0.5, 45.0, period)
        beat_frames = np.round(beat_times * sr / hop).astype(int)

        import librosa

        monkeypatch.setattr(
            librosa.beat,
            "beat_track",
            lambda **kwargs: (np.array([quantized_bpm]), beat_frames),
        )
        samples = np.zeros(sr * 5, dtype=np.float32)
        tempo, beats = analysis_mod.detect_beats(samples, sr)
        assert len(beats) == len(beat_frames)
        assert abs(tempo - true_bpm) < 0.8
        assert tempo != quantized_bpm

    def test_detect_beats_does_not_jump_octave_on_sparse_beats(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        # If median IBI disagrees by >15% (e.g. half-time sparse beats), preserve raw_tempo.
        sr = 22050
        hop = analysis_mod.HOP_LENGTH
        beat_times = np.arange(0.5, 20.0, 1.0)  # 60 BPM vs raw 120 BPM
        beat_frames = np.round(beat_times * sr / hop).astype(int)

        import librosa

        monkeypatch.setattr(
            librosa.beat,
            "beat_track",
            lambda **kwargs: (np.array([120.0]), beat_frames),
        )
        samples = np.zeros(sr * 5, dtype=np.float32)
        tempo, _ = analysis_mod.detect_beats(samples, sr)
        assert abs(tempo - 120.0) < 0.1


class TestSectionMarkerOverrides:
    """B12/U15/U17/U18: user-defined section markers override automatic lyric/section timings."""

    def test_config_validation_rejects_invalid_bounds_and_bools(self):
        cfg = MusicConfig(
            section_markers=[
                SectionMarkerOverride(label="Intro", start=0.0, end=12.5),
                SectionMarkerOverride(label="Chorus 1", start=12.5, end=32.0),
            ]
        )
        assert len(cfg.section_markers) == 2

        with pytest.raises(ValueError, match="end"):
            SectionMarkerOverride(label="Verse", start=20.0, end=15.0)
        with pytest.raises(ValueError, match="numbers"):
            SectionMarkerOverride(label="Verse", start=True, end=10.0)  # type: ignore[arg-type]

    def test_config_validation_strips_control_and_bidi_chars_and_bounds_timestamps(self):
        cleaned = SectionMarkerOverride(
            label="\x00\x07\u202eBridge\u2066\t1\x7f\u200e\u200f\u061c",
            start=10.0,
            end=25.0,
        )
        assert cleaned.label == "Bridge 1"

        with pytest.raises(ValueError, match="blank"):
            SectionMarkerOverride(
                label="\x00\x1f\x7f\x9f\u202a\u202e\u2066\u2069\u200e\u200f\u061c   ",
                start=0.0,
                end=5.0,
            )

        # Timestamps above 24 hours (86400s) and extreme floats must be rejected.
        with pytest.raises(ValueError):
            SectionMarkerOverride(label="Outro", start=0.0, end=86400.1)
        with pytest.raises(ValueError):
            SectionMarkerOverride(label="Outro", start=86401.0, end=86410.0)
        with pytest.raises(ValueError):
            SectionMarkerOverride(label="Outro", start=0.0, end=1e308)

    def test_apply_section_marker_overrides_retimes_repeated_sections_in_order(self):
        lines = [
            LyricLine(
                text="Opening line one",
                section="Chorus",
                start=2.0,
                end=4.0,
                timing_source="estimated",
            ),
            LyricLine(
                text="Opening line two",
                section="Chorus",
                start=4.0,
                end=6.0,
                timing_source="estimated",
            ),
            LyricLine(
                text="Middle verse line",
                section="Verse 1",
                start=6.0,
                end=12.0,
                timing_source="estimated",
            ),
            LyricLine(
                text="Final hook line",
                section="Chorus",
                start=12.0,
                end=18.0,
                timing_source="estimated",
            ),
        ]
        updated = apply_section_marker_overrides(
            lines,
            [("Chorus", 10.0, 20.0), ("Chorus", 50.0, 62.0)],
            duration=90.0,
        )
        assert updated[0].start == 10.0
        assert updated[1].end == 20.0
        assert updated[0].timing_source == "manual"
        # The unmarked Verse was only *estimated* (6-12 s), which now contradicts the Chorus the
        # user marked at 10-20 s right before it; it is re-spread into the gap between the two
        # marked Choruses instead of overlapping the first.
        assert updated[2].start == 20.0 and updated[2].end == 50.0
        assert updated[2].timing_source == "estimated"
        # Second Chorus gets the second Chorus marker
        assert updated[3].start == 50.0 and updated[3].end == 62.0
        assert updated[3].timing_source == "manual"

    def test_apply_section_marker_overrides_rejects_markers_out_of_lyric_order(self):
        def line(section: str, start: float, end: float) -> LyricLine:
            return LyricLine(
                text="la la la", section=section, start=start, end=end, timing_source="aligned"
            )

        lines = [
            line("Verse", 10.0, 12.0),
            line("Verse", 12.0, 14.0),
            line("Chorus", 20.0, 22.0),
            line("Chorus", 22.0, 24.0),
        ]
        # A Chorus marker placed before the (earlier-sung) Verse's marker would scramble lyric
        # order; it is skipped and reported instead of applied.
        out_of_order, unmatched = apply_section_marker_overrides_with_report(
            lines, [("Verse", 50.0, 60.0), ("Chorus", 1.0, 5.0)], duration=100.0
        )
        assert unmatched == ["Chorus"]
        assert [(ln.start, ln.end) for ln in out_of_order[2:]] == [(20.0, 22.0), (22.0, 24.0)]
        assert out_of_order[0].start == 50.0 and out_of_order[0].timing_source == "manual"

        # Overlapping markers: the later section may not start inside the earlier marked span.
        overlapping, unmatched_overlap = apply_section_marker_overrides_with_report(
            lines, [("Verse", 10.0, 30.0), ("Chorus", 15.0, 25.0)], duration=100.0
        )
        assert unmatched_overlap == ["Chorus"]
        starts = [ln.start for ln in overlapping if ln.timing_source == "manual"]
        assert starts == sorted(starts)

        # Touching boundaries (end == next start) and an unordered marker list for repeated
        # sections still apply, in time order.
        repeated = [line("Chorus", 1.0, 2.0), line("Verse", 3.0, 4.0), line("Chorus", 5.0, 6.0)]
        applied, unmatched_rep = apply_section_marker_overrides_with_report(
            repeated,
            [("Chorus", 40.0, 50.0), ("Verse", 20.0, 30.0), ("Chorus", 10.0, 20.0)],
            duration=100.0,
        )
        assert unmatched_rep == []
        assert [(ln.start, ln.end) for ln in applied] == [(10.0, 20.0), (20.0, 30.0), (40.0, 50.0)]

    def test_section_markers_reflow_only_conflicting_estimated_neighbors(self):
        lines = [
            LyricLine(
                text="intro words", section="Intro", start=0.0, end=4.0, timing_source="aligned"
            ),
            LyricLine(
                text="verse words here",
                section="Verse",
                start=5.0,
                end=9.0,
                timing_source="estimated",
            ),
            LyricLine(
                text="chorus words",
                section="Chorus",
                start=9.0,
                end=13.0,
                timing_source="estimated",
            ),
            LyricLine(
                text="bridge words",
                section="Bridge",
                start=30.0,
                end=34.0,
                timing_source="estimated",
            ),
        ]
        out, unmatched = apply_section_marker_overrides_with_report(
            lines, [("Chorus", 7.0, 15.0)], duration=60.0
        )
        assert unmatched == []
        # Aligned intro never moves; the estimated Verse overlapped the marked Chorus and is
        # squeezed into the 4-7 s gap; the non-conflicting estimated Bridge keeps its timing.
        assert (out[0].start, out[0].end, out[0].timing_source) == (0.0, 4.0, "aligned")
        assert out[1].start == 4.0 and out[1].end == 7.0 and out[1].timing_source == "estimated"
        assert (out[2].start, out[2].end, out[2].timing_source) == (7.0, 15.0, "manual")
        assert (out[3].start, out[3].end) == (30.0, 34.0)
        starts = [ln.start for ln in out]
        assert starts == sorted(starts)

    def test_apply_section_marker_overrides_affine_shift_and_stretch_preserves_gaps(self):
        # Two aligned lines separated by a 2.0s instrumental pause inside a 10.0s Chorus.
        lines = [
            LyricLine(
                text="Short",
                section="Chorus",
                start=10.0,
                end=12.0,
                timing_source="aligned",
            ),
            LyricLine(
                text="Much longer second line with many more syllables inside",
                section="Chorus",
                start=14.0,
                end=20.0,
                timing_source="aligned",
            ),
        ]
        # Nudging the section by +0.3s must preserve exact durations and the 2.0s gap.
        shifted, unmatched = apply_section_marker_overrides_with_report(
            lines, [("Chorus", 10.3, 20.3)], duration=60.0
        )
        assert unmatched == []
        assert shifted[0].start == 10.3 and shifted[0].end == 12.3
        assert shifted[1].start == 14.3 and shifted[1].end == 20.3
        assert all(ln.timing_source == "manual" for ln in shifted)

        # Stretching 10s -> 20s must double line lengths AND double the 2.0s pause to 4.0s.
        stretched, unmatched2 = apply_section_marker_overrides_with_report(
            lines, [("Chorus", 10.0, 30.0)], duration=60.0
        )
        assert unmatched2 == []
        assert stretched[0].start == 10.0 and stretched[0].end == 14.0
        assert stretched[1].start == 18.0 and stretched[1].end == 30.0
        assert all(ln.timing_source == "manual" for ln in stretched)

    def test_apply_section_marker_overrides_falls_back_to_syllable_spread_when_untimed(self):
        untimed = [
            LyricLine(text="Hi", section="Verse 1", start=None, end=None, timing_source="none"),
            LyricLine(
                text="Extraordinary syllabic line goes on much longer",
                section="Verse 1",
                start=None,
                end=None,
                timing_source="none",
            ),
        ]
        updated, unmatched = apply_section_marker_overrides_with_report(
            untimed, [("Verse 1", 0.0, 10.0)], duration=30.0
        )
        assert unmatched == []
        assert updated[0].start == 0.0
        assert updated[1].end == 10.0
        assert updated[0].end is not None and updated[1].start is not None
        # Second line has far more syllables so it must receive a larger share.
        assert (updated[1].end - updated[1].start) > (updated[0].end - updated[0].start)
        assert all(ln.timing_source == "manual" for ln in updated)

        # Degenerate zero-span existing timings also fall back cleanly.
        degenerate = [
            LyricLine(text="One", section="Outro", start=5.0, end=5.0, timing_source="estimated"),
            LyricLine(text="Two", section="Outro", start=5.0, end=5.0, timing_source="estimated"),
        ]
        fixed, unmatched_deg = apply_section_marker_overrides_with_report(
            degenerate, [("Outro", 20.0, 30.0)], duration=40.0
        )
        assert unmatched_deg == []
        assert fixed[0].start == 20.0 and fixed[1].end == 30.0
        assert all(ln.timing_source == "manual" for ln in fixed)

        # Partially aligned or estimated lines (e.g. from estimate_missing_timings spanning a
        # long vocal window gap) must also fall back to syllable weights rather than distorting
        # line durations via affine stretch.
        partial = [
            LyricLine(
                text="First verse line",
                section="Verse 1",
                start=10.0,
                end=13.0,
                timing_source="aligned",
            ),
            LyricLine(
                text="Second verse line",
                section="Verse 1",
                start=13.0,
                end=180.0,
                timing_source="estimated",
            ),
        ]
        rebalanced, _ = apply_section_marker_overrides_with_report(
            partial, [("Verse 1", 10.0, 16.0)], duration=180.0
        )
        assert rebalanced[0].start == 10.0 and rebalanced[1].end == 16.0
        assert rebalanced[0].end is not None and (rebalanced[0].end - rebalanced[0].start) > 2.0
        assert all(ln.timing_source == "manual" for ln in rebalanced)

        straddling = [
            LyricLine(
                text="First chorus line",
                section="Chorus",
                start=0.0,
                end=9.677,
                timing_source="estimated",
            ),
            LyricLine(
                text="Second chorus line",
                section="Chorus",
                start=9.677,
                end=60.0,
                timing_source="estimated",
            ),
        ]
        rebalanced2, _ = apply_section_marker_overrides_with_report(
            straddling, [("Chorus", 50.0, 60.0)], duration=90.0
        )
        assert rebalanced2[0].start == 50.0 and rebalanced2[1].end == 60.0
        assert rebalanced2[0].end is not None and (rebalanced2[0].end - rebalanced2[0].start) > 3.5

    def test_apply_section_marker_overrides_reports_unmatched_markers(self):
        # Plain lyrics with no [Section] headers: every marker is reported unmatched.
        plain_lines = [
            LyricLine(text="Plain line one", section=None, start=0.0, end=4.0),
            LyricLine(text="Plain line two", section=None, start=4.0, end=8.0),
        ]
        res, unmatched = apply_section_marker_overrides_with_report(
            plain_lines, [("Chorus", 10.0, 20.0), ("Bridge", 25.0, 35.0)], duration=60.0
        )
        assert unmatched == ["Chorus", "Bridge"]
        assert res[0].start == 0.0 and res[1].end == 8.0

        # Misspelled label or extra repeated marker is reported unmatched.
        tagged = [
            LyricLine(text="Line A", section="Chorus", start=2.0, end=6.0, timing_source="aligned")
        ]
        res2, unmatched2 = apply_section_marker_overrides_with_report(
            tagged,
            [("Chorus", 10.0, 16.0), ("Chorus", 20.0, 26.0), ("Bridge", 30.0, 36.0)],
            duration=60.0,
        )
        assert res2[0].start == 10.0 and res2[0].end == 16.0
        assert unmatched2 == ["Chorus", "Bridge"]

    def test_manual_timing_source_recognized_by_downstream_planners_and_tuning(self):
        from mvdirector.models import Analysis, TimeSpan
        from mvdirector.planning.scored_cutter import _aligned_phrase_lines
        from mvdirector.planning.segmenter import (
            _aligned_lyric_spans,
            _effective_aligned_lyric_spans,
        )
        from mvdirector.tuning import measure_syllable_rate

        analysis = Analysis(
            duration=30.0,
            tempo_bpm=120.0,
            beats=[0.5 * i for i in range(60)],
            bars=[2.0 * i for i in range(15)],
            bar_intensity=[0.5] * 15,
            vocal_windows=[TimeSpan(start=2.0, end=20.0)],
            lyric_lines=[
                LyricLine(
                    text="Running through the neon midnight rain",
                    section="Verse 1",
                    start=2.0,
                    end=6.0,
                    timing_source="manual",
                ),
                LyricLine(
                    text="Chasing every echo on the wire",
                    section="Verse 1",
                    start=7.0,
                    end=11.0,
                    timing_source="manual",
                ),
            ],
        )
        rate, _ = measure_syllable_rate(analysis)
        assert rate is not None and rate > 0.0
        assert len(_aligned_lyric_spans(analysis)) == 2
        assert len(_effective_aligned_lyric_spans(analysis)) == 2
        assert _aligned_phrase_lines(analysis) == [(2.0, 6.0), (7.0, 11.0)]

    def test_apply_section_marker_overrides_guards_non_finite_and_extreme_values(self):
        import math

        lines = [
            LyricLine(
                text="First lyric line",
                section="Verse 1",
                start=1.0,
                end=3.0,
                timing_source="estimated",
            ),
            LyricLine(
                text="Second lyric line",
                section="Verse 1",
                start=3.0,
                end=5.0,
                timing_source="estimated",
            ),
            LyricLine(
                text="Chorus hook line",
                section="Chorus",
                start=5.0,
                end=8.0,
                timing_source="estimated",
            ),
        ]
        # NaN/Inf markers are ignored while valid markers still apply.
        updated = apply_section_marker_overrides(
            lines,
            [
                ("Verse 1", float("nan"), 10.0),
                ("Verse 1", 0.0, float("inf")),
                ("Verse 1", float("-inf"), 10.0),
                ("Chorus", 12.0, 1e308),
            ],
            duration=60.0,
        )
        # Verse 1 untouched because all its markers were non-finite.
        assert updated[0].start == 1.0 and updated[0].end == 3.0
        assert updated[1].start == 3.0 and updated[1].end == 5.0
        # Chorus end clamped cleanly to duration.
        assert updated[2].start == 12.0 and updated[2].end == 60.0
        assert all(
            math.isfinite(ln.start) and math.isfinite(ln.end)
            for ln in updated
            if ln.start is not None and ln.end is not None
        )

        # Non-finite duration and 1e308 span never overflow or produce NaN/Inf.
        extreme = apply_section_marker_overrides(
            lines[:2],
            [("Verse 1", 1.5e308, 1.797e308)],
            duration=float("nan"),
        )
        for ln in extreme:
            assert ln.start is not None and ln.end is not None
            assert math.isfinite(ln.start) and math.isfinite(ln.end)
            assert ln.end >= ln.start

    @pytest.mark.usefixtures("skip_stem_and_gut_passes")
    def test_analyze_project_applies_section_markers_before_estimating_missing_timings(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ):
        """Partial manual markers anchor neighbors while respecting silent intros and breaks."""
        import soundfile as sf

        from mvdirector.config import InputsConfig, PlanningConfig
        from mvdirector.models import TimeSpan, VideoStyle
        from mvdirector.project import Project

        sr = analysis_mod.ANALYSIS_SR
        duration = 60.0
        t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
        mix = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        inputs_dir = tmp_path / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        sf.write(inputs_dir / "mix.wav", mix, sr)
        (inputs_dir / "lyrics.txt").write_text(
            "[Verse 1]\nFirst verse line\nSecond verse line\n"
            "[Chorus]\nHook line one\nHook line two\n"
            "[Verse 2]\nLater verse line\nClosing verse line\n",
            encoding="utf-8",
        )
        cfg = ProjectConfig(
            inputs=InputsConfig(mix="inputs/mix.wav", vocals=None, lyrics="inputs/lyrics.txt"),
            planning=PlanningConfig(video_style=VideoStyle.NARRATIVE),
            music=MusicConfig(
                section_markers=[SectionMarkerOverride(label="Chorus", start=20.0, end=35.0)]
            ),
        )
        project = Project(tmp_path, cfg)

        # Realistic song layout: 10s silent intro [0, 10], vocals [10, 35],
        # 7s instrumental break [35, 42], vocals [42, 55], 5s silent outro [55, 60].
        monkeypatch.setattr(
            analysis_mod,
            "detect_vocal_windows_heuristic",
            lambda _mix, _sr: [TimeSpan(start=10.0, end=35.0), TimeSpan(start=42.0, end=55.0)],
        )
        analysis = analysis_mod.analyze_project(project)
        by_section: dict[str, list[LyricLine]] = {}
        for ln in analysis.lyric_lines:
            by_section.setdefault(ln.section or "", []).append(ln)

        assert len(by_section["Verse 1"]) == 2
        assert len(by_section["Chorus"]) == 2
        assert len(by_section["Verse 2"]) == 2

        # Chorus is anchored to [20.0, 35.0] with timing_source="manual".
        assert by_section["Chorus"][0].start == 20.0
        assert by_section["Chorus"][-1].end == 35.0
        assert all(ln.timing_source == "manual" for ln in by_section["Chorus"])

        # Untimed Verse 1 and Verse 2 must stay strictly inside vocal windows (never smeared
        # across the 10s silent intro, 7s instrumental break, or 5s silent outro).
        assert by_section["Verse 1"][0].start == 10.0
        assert by_section["Verse 1"][-1].end == 20.0
        assert by_section["Verse 1"][0].end == by_section["Verse 1"][1].start
        assert all(ln.timing_source == "estimated" for ln in by_section["Verse 1"])
        assert by_section["Verse 2"][0].start == 42.0
        assert by_section["Verse 2"][-1].end == 55.0
        assert by_section["Verse 2"][0].end == by_section["Verse 2"][1].start
        assert all(ln.timing_source == "estimated" for ln in by_section["Verse 2"])


class TestCompoundExclusionDeduplication:
    """B14: redundant compound exclusions are dropped when atomic constituents already exist."""

    def test_normalize_exclusions_drops_covered_compounds(self):
        result = normalize_exclusions(
            ["neon signs and billboards", "neon signs", "billboards", "fog"]
        )
        assert result == ["neon signs", "billboards", "fog"]

    def test_dedupe_preserves_uncovered_compounds(self):
        result = dedupe_exclusions(["rain and thunder", "rain"])
        assert result == ["rain and thunder", "rain"]

    def test_dedupe_preserves_edge_conjunctions_and_is_linear_on_spaces(self):
        from mvdirector.models import _split_exclusion_parts

        # Leading/trailing and consecutive conjunction words must not be split erroneously.
        assert dedupe_exclusions(["and more", "more"]) == ["and more", "more"]
        assert dedupe_exclusions(["rock and", "rock"]) == ["rock and", "rock"]
        assert dedupe_exclusions(["and or neon", "and", "neon"]) == ["and or neon", "and", "neon"]
        assert dedupe_exclusions(["neon and or fog", "neon and", "fog"]) == [
            "neon and or fog",
            "neon and",
            "fog",
        ]
        assert _split_exclusion_parts("rock and ") == ["rock and"]
        assert _split_exclusion_parts("a\tand\nb") == ["a", "b"]
        # Pathological whitespace string must complete instantaneously.
        huge = "a" + (" " * 50_000) + "b"
        assert dedupe_exclusions([huge]) == ["a b"]

    def test_sync_bible_exclusions_merges_without_duplicates(self):
        bible = VisualBible(
            style="cinematic dusk",
            exclusions=["crowds", "neon signs and flashing lights"],
        )
        synced = sync_bible_exclusions(bible, ["neon signs", "flashing lights", "crowds"])
        lowered = [e.lower() for e in synced.exclusions]
        assert "neon signs" in lowered
        assert "flashing lights" in lowered
        assert "neon signs and flashing lights" not in lowered
        assert lowered.count("crowds") == 1


class TestPropCoverageFiltering:
    """B15/SF-117: structured focal_objects lint ignores prose noise and keeps polysemous props."""

    def test_polysemous_physical_props_flagged_via_focal_objects_without_prose_noise(self):
        polysemous_props = [
            "handwritten note",
            "gold band",
            "brass hook",
            "plaster cast",
            "lamp shade",
            "camera flash",
            "chess piece",
            "record player",
        ]
        shots = [
            Shot(
                id=f"s{i:03d}",
                index=i,
                type=ShotType.PERFORMANCE,
                framing=Framing.MEDIUM,
                start=i * 3.0,
                end=(i + 1) * 3.0,
                num_frames=73,
                audio_slice=AudioSlice(
                    path=f"assets/audio/s{i:03d}.wav",
                    start=i * 3.0,
                    end=(i + 1) * 3.0,
                    head_handle=0.0,
                ),
                setting="alley",
                section=["Intro", "Verse 1", "Chorus 1", "Outro"][i],
                still_prompt=(
                    "The three vocalists with a grin raise a fist at the ready, "
                    "a word thrown to the mentor beside a brass lantern."
                ),
                spec=ShotSpec(
                    still_scene=(
                        "The three vocalists with a grin raise a fist at the ready, "
                        "a word thrown to the mentor beside a brass lantern."
                    ),
                    focal_objects=polysemous_props,
                ),
            )
            for i in range(4)
        ]
        manifest = Manifest(
            title="test",
            fps=24,
            duration=12.0,
            visual_bible=VisualBible(style="gritty night"),
            characters={"lead": Character(name="Lead", appearance="singer")},
            shots=shots,
        )
        findings = lint_reference_coverage(manifest, min_shots=3)
        nouns = {f.noun for f in findings}
        for noise in ("three", "grin", "fist", "ready", "word", "thrown", "mentor"):
            assert noise not in nouns
        for expected in polysemous_props:
            assert expected in nouns

    def test_lint_reference_coverage_ignores_non_prop_noise(self):
        shots = [
            Shot(
                id=f"s{i:03d}",
                index=i,
                type=ShotType.PERFORMANCE,
                framing=Framing.MEDIUM,
                start=i * 3.0,
                end=(i + 1) * 3.0,
                num_frames=73,
                audio_slice=AudioSlice(
                    path=f"assets/audio/s{i:03d}.wav",
                    start=i * 3.0,
                    end=(i + 1) * 3.0,
                    head_handle=0.0,
                ),
                setting="alley",
                section=["Intro", "Verse 1", "Chorus 1", "Outro"][i],
                still_prompt=(
                    "The three vocalists with a grin raise a fist at the ready, "
                    "a word thrown to the mentor beside a brass lantern."
                ),
                spec=ShotSpec(
                    still_scene=(
                        "The three vocalists with a grin raise a fist at the ready, "
                        "a word thrown to the mentor beside a brass lantern."
                    ),
                    focal_objects=["brass lantern"],
                ),
            )
            for i in range(4)
        ]
        manifest = Manifest(
            title="test",
            fps=24,
            duration=12.0,
            visual_bible=VisualBible(style="gritty night"),
            characters={"lead": Character(name="Lead", appearance="singer")},
            shots=shots,
        )
        findings = lint_reference_coverage(manifest, min_shots=3)
        nouns = {f.noun for f in findings}
        for noise in ("three", "grin", "fist", "ready", "word", "thrown", "mentor"):
            assert noise not in nouns
        assert any("lantern" in n for n in nouns)


class TestExplicitMultiSingerTuningCap:
    """P6: skip 0.30 group diarization cap when explicit per-section singer tags are supplied."""

    def test_explicit_three_singer_tags_skip_diarization_cap(self):
        lyrics = (
            "[Verse 1: Vocalist A]\nLine one here\n"
            "[Verse 2: Vocalist B]\nLine two here\n"
            "[Verse 3: Vocalist C]\nLine three here\n"
        )
        profile = profile_track(lyrics_text=lyrics, style_text="upbeat pop with three lead singers")
        assert profile.vocal_mode == "group"
        assert profile.explicit_section_singers is True

        cfg = ProjectConfig()
        adjustments = recommend_adjustments(cfg, profile)
        assert not any(
            a.key == "planning.max_lipsync_share" and a.recommended == 0.30 for a in adjustments
        )

    def test_untagged_choir_still_applies_group_cap(self):
        lyrics = "[Chorus]\nEverybody sing along together\n"
        profile = profile_track(lyrics_text=lyrics, style_text="gospel choir anthem")
        assert profile.vocal_mode == "group"
        assert profile.explicit_section_singers is False

        cfg = ProjectConfig()
        adjustments = recommend_adjustments(cfg, profile)
        assert any(
            a.key == "planning.max_lipsync_share" and a.recommended == 0.30 for a in adjustments
        )


class TestStillCacheSortPreservesTimelineOrder:
    """U28: still batch sorting groups by profile while preserving song/shot index order."""

    def test_stills_sort_in_index_order_within_profile(self):
        shots = [
            Shot(
                id="s003",
                index=3,
                type=ShotType.LIPSYNC,
                framing=Framing.CLOSE_UP,
                start=9.0,
                end=12.0,
                num_frames=73,
                audio_slice=AudioSlice(
                    path="assets/audio/s003.wav", start=9.0, end=12.0, head_handle=0.0
                ),
                setting="stage",
                character="a",
                still_prompt="zebra prompt",
            ),
            Shot(
                id="s001",
                index=1,
                type=ShotType.LIPSYNC,
                framing=Framing.MEDIUM,
                start=0.0,
                end=3.0,
                num_frames=73,
                audio_slice=AudioSlice(
                    path="assets/audio/s001.wav", start=0.0, end=3.0, head_handle=0.0
                ),
                setting="rooftop",
                character="z",
                still_prompt="alpha prompt",
            ),
            Shot(
                id="s002",
                index=2,
                type=ShotType.PERFORMANCE,
                framing=Framing.WIDE,
                start=3.0,
                end=6.0,
                num_frames=73,
                audio_slice=AudioSlice(
                    path="assets/audio/s002.wav", start=3.0, end=6.0, head_handle=0.0
                ),
                setting="alley",
                character="m",
                still_prompt="middle prompt",
            ),
        ]
        ordered = ShotRunner._sort_for_cache(shots, AssetKind.STILL)
        assert [s.index for s in ordered] == [1, 2, 3]

    def test_multi_profile_stills_order_shot_one_profile_first(self):
        # Shot 1 uses "still" (shows_singer=True) while Shot 2 uses "t2i" (shows_singer=False).
        # Even when another profile ID sorts earlier alphabetically, Shot 1's profile comes first.
        class _FakeResolved:
            def __init__(self, pid: str) -> None:
                self.profile_id = pid

        class _FakeRouter:
            def resolve(self, shot: Shot, *_args, **_kwargs) -> _FakeResolved:
                return _FakeResolved("z_hero_still" if shot.type.shows_singer else "a_broll_t2i")

        shots = [
            Shot(
                id="s004",
                index=4,
                type=ShotType.BROLL,
                framing=Framing.WIDE,
                start=9.0,
                end=12.0,
                num_frames=73,
                audio_slice=AudioSlice(
                    path="assets/audio/s004.wav", start=9.0, end=12.0, head_handle=0.0
                ),
                setting="street",
                still_prompt="empty street",
            ),
            Shot(
                id="s003",
                index=3,
                type=ShotType.LIPSYNC,
                framing=Framing.CLOSE_UP,
                start=6.0,
                end=9.0,
                num_frames=73,
                audio_slice=AudioSlice(
                    path="assets/audio/s003.wav", start=6.0, end=9.0, head_handle=0.0
                ),
                setting="stage",
                still_prompt="singer closeup",
            ),
            Shot(
                id="s002",
                index=2,
                type=ShotType.BROLL,
                framing=Framing.WIDE,
                start=3.0,
                end=6.0,
                num_frames=73,
                audio_slice=AudioSlice(
                    path="assets/audio/s002.wav", start=3.0, end=6.0, head_handle=0.0
                ),
                setting="alley",
                still_prompt="alley cutaway",
            ),
            Shot(
                id="s001",
                index=1,
                type=ShotType.LIPSYNC,
                framing=Framing.MEDIUM,
                start=0.0,
                end=3.0,
                num_frames=73,
                audio_slice=AudioSlice(
                    path="assets/audio/s001.wav", start=0.0, end=3.0, head_handle=0.0
                ),
                setting="rooftop",
                still_prompt="opening singer shot",
            ),
        ]
        ordered = ShotRunner._sort_for_cache(shots, AssetKind.STILL, router=_FakeRouter())  # type: ignore[arg-type]
        # Shot 1's profile ("z_hero_still") runs first in index order [1, 3],
        # then Shot 2's profile ("a_broll_t2i") runs in index order [2, 4] (1 swap total).
        assert [s.index for s in ordered] == [1, 3, 2, 4]


def test_estimate_missing_timings_windows_and_duration_boundaries():
    from mvdirector.audio.alignment_qa import audit_lyric_alignment
    from mvdirector.audio.lyrics import estimate_missing_timings
    from mvdirector.models import TimeSpan

    # 1. Normal word-aligned song with a 60s silent outro and NO manual markers must NOT smear
    # a trailing untranscribed adlib across [120.0, 180.0].
    aligned_outro = [
        LyricLine(
            text="First verse line", section="Verse", start=10.0, end=60.0, timing_source="aligned"
        ),
        LyricLine(
            text="Last chorus line",
            section="Chorus",
            start=60.0,
            end=120.0,
            timing_source="aligned",
        ),
        LyricLine(text="Soft outro adlib", section="Outro"),
    ]
    # Even with production filter_vocal_windows_by_words(pad=0.5) extending to 120.5s, the
    # rejected <=1.0s overhang must NOT be re-injected onto silent outro [120, 180].
    sr_qa = 8000
    vocal_audio = np.zeros(int(sr_qa * 180.0), dtype=np.float32)
    t_voiced = np.linspace(0.0, 110.0, int(sr_qa * 110.0), endpoint=False, dtype=np.float32)
    vocal_audio[int(sr_qa * 10.0) : int(sr_qa * 120.0)] = (
        0.3 * np.sin(2.0 * np.pi * 220.0 * t_voiced)
    ).astype(np.float32)
    for trailing_win in ([TimeSpan(start=10.0, end=120.0)], [TimeSpan(start=9.5, end=120.5)]):
        out_aligned = estimate_missing_timings(aligned_outro, trailing_win, duration=180.0)
        assert (out_aligned[2].start, out_aligned[2].end) == (120.0, 120.0)
        outro_warnings = [
            w
            for w in audit_lyric_alignment(vocal_audio, sr_qa, out_aligned)
            if w.kind == "unvoiced_lyric" and w.start >= 120.0
        ]
        assert outro_warnings == []

    # 2. Trailing manual marker falls back to duration when windows is empty, ends before marker,
    # or only overhangs by a short boundary tail (<= 1.0s), and respects genuine vocals (> 1.0s).
    manual_base = [
        LyricLine(
            text="First section line",
            section="Verse",
            start=0.0,
            end=25.0,
            timing_source="manual",
        ),
        LyricLine(text="Outro line one", section="Outro"),
        LyricLine(text="Outro line two", section="Outro"),
    ]
    for win_list in (
        [],
        [TimeSpan(start=0.0, end=20.0)],
        [TimeSpan(start=0.0, end=25.001)],
        [TimeSpan(start=0.0, end=25.25)],
        [TimeSpan(start=0.0, end=26.0)],
    ):
        out_m = estimate_missing_timings(manual_base, win_list, duration=60.0)
        assert out_m[1].timing_source == "estimated"
        assert out_m[1].start == 25.0
        assert out_m[2].end == 60.0
        assert out_m[1].end == out_m[2].start

    out_with_vocals = estimate_missing_timings(
        manual_base, [TimeSpan(start=0.0, end=26.001)], duration=60.0
    )
    assert out_with_vocals[1].start == 25.0
    assert out_with_vocals[2].end == 26.001

    # 3. Invalid / bool duration and missing anchor end never crash or treat True as 1.0s.
    no_end_lines = [
        LyricLine(text="Half anchor", start=5.0, end=None, timing_source="aligned"),
        LyricLine(text="Trailing untimed"),
    ]
    for bad_dur in (None, 0.0, -5.0, float("nan"), float("inf"), True):
        out_bad = estimate_missing_timings(no_end_lines, [], duration=bad_dur)  # type: ignore[arg-type]
        assert (out_bad[1].start, out_bad[1].end) == (5.0, 5.0)

    bool_manual = estimate_missing_timings(
        [
            LyricLine(text="Pinned", start=0.0, end=0.5, timing_source="manual"),
            LyricLine(text="Tail"),
        ],
        [],
        duration=True,  # type: ignore[arg-type]
    )
    assert (bool_manual[1].start, bool_manual[1].end) == (0.5, 0.5)

    # 4. Running suffix-min anchor prevents an untimed gap from overlapping a later aligned line
    # even when a manual marker was placed past that aligned line.
    conflict_lines = [
        LyricLine(text="V1 a", section="Verse 1", start=5.0, end=10.0, timing_source="aligned"),
        LyricLine(text="V1 b", section="Verse 1"),
        LyricLine(text="Ch a", section="Chorus", start=50.0, end=60.0, timing_source="manual"),
        LyricLine(text="V2 a", section="Verse 2", start=40.0, end=45.0, timing_source="aligned"),
    ]
    out_conflict = estimate_missing_timings(
        conflict_lines, [TimeSpan(start=5.0, end=48.0)], duration=90.0
    )
    assert out_conflict[1].start == 10.0
    assert out_conflict[1].end is not None and out_conflict[1].end <= 40.0

    # 5. Dual 0.5s boundary overhangs from filter_vocal_windows_by_words(pad=0.5) must NOT crush
    # an unaligned interior section into slivers + a 29s phantom span across silence.
    bridge_lines = [
        LyricLine(
            text="Verse line", section="Verse 1", start=10.0, end=30.0, timing_source="aligned"
        ),
        LyricLine(text="Bridge line one", section="Bridge"),
        LyricLine(text="Bridge line two", section="Bridge"),
        LyricLine(text="Bridge line three", section="Bridge"),
        LyricLine(text="Bridge line four", section="Bridge"),
        LyricLine(
            text="Chorus line", section="Chorus", start=60.0, end=80.0, timing_source="aligned"
        ),
    ]
    padded_windows = [TimeSpan(start=9.5, end=30.5), TimeSpan(start=59.5, end=80.5)]
    out_bridge = estimate_missing_timings(bridge_lines, padded_windows, duration=90.0)
    for b_line in out_bridge[1:5]:
        assert b_line.start is not None and b_line.end is not None
        assert 5.0 <= (b_line.end - b_line.start) <= 10.0, f"crushed/exploded bridge line: {b_line}"
    assert out_bridge[1].start == 30.0
    assert out_bridge[4].end == 60.0

    # Single-sided 0.5s overhang on a short 2.0s gap also falls back to linear spread.
    short_gap_lines = [
        LyricLine(text="Line A", start=5.0, end=10.0, timing_source="aligned"),
        LyricLine(text="Missed 1"),
        LyricLine(text="Missed 2"),
        LyricLine(text="Line B", start=12.0, end=16.0, timing_source="aligned"),
    ]
    out_short = estimate_missing_timings(
        short_gap_lines, [TimeSpan(start=5.0, end=10.5), TimeSpan(start=12.0, end=16.0)]
    )
    assert out_short[1].start == 10.0
    assert out_short[2].end == 12.0
    assert out_short[1].end is not None and out_short[1].end > 10.8

    # 6. A single misplaced early trailing anchor must NOT collapse preceding valid gaps to 0s.
    misplaced_outro = [
        LyricLine(text="V1 a", section="Verse 1", start=5.0, end=10.0, timing_source="aligned"),
        LyricLine(text="V1 b", section="Verse 1"),
        LyricLine(text="V1 c", section="Verse 1", start=15.0, end=20.0, timing_source="aligned"),
        LyricLine(text="V2 a", section="Verse 2", start=25.0, end=30.0, timing_source="aligned"),
        LyricLine(text="V2 b", section="Verse 2"),
        LyricLine(text="V2 c", section="Verse 2", start=35.0, end=40.0, timing_source="aligned"),
        LyricLine(text="Outro", section="Outro", start=0.0, end=5.0, timing_source="manual"),
    ]
    out_misplaced = estimate_missing_timings(misplaced_outro, [], duration=60.0)
    assert (out_misplaced[1].start, out_misplaced[1].end) == (10.0, 15.0)
    assert (out_misplaced[4].start, out_misplaced[4].end) == (30.0, 35.0)

    # 7. Symmetric earlier-anchor tightening & inverted immediate closing anchor must NEVER
    # leapfrog an aligned line or steal a valid downstream gap.
    from mvdirector.audio.lyrics import apply_section_marker_overrides_with_report

    reflow_lines = [
        LyricLine(text="Ch a", section="Chorus", start=5.0, end=10.0, timing_source="aligned"),
        LyricLine(text="V2 a", section="Verse 2", start=40.0, end=45.0, timing_source="aligned"),
        LyricLine(text="V2 b", section="Verse 2", start=45.0, end=70.0, timing_source="estimated"),
        LyricLine(text="Br a", section="Bridge", start=70.0, end=75.0, timing_source="aligned"),
    ]
    reflowed, unmatched = apply_section_marker_overrides_with_report(
        reflow_lines, [("Chorus", 50.0, 60.0)], duration=90.0
    )
    assert unmatched == []
    assert (reflowed[2].start, reflowed[2].end) == (60.0, 70.0)

    leapfrog_lines = [
        LyricLine(text="Chorus", section="Chorus", start=5.0, end=10.0, timing_source="aligned"),
        LyricLine(text="V2 a", section="Verse 2", start=15.0, end=25.0, timing_source="estimated"),
        LyricLine(text="V2 b", section="Verse 2", start=30.0, end=35.0, timing_source="aligned"),
        LyricLine(text="V2 c", section="Verse 2", start=40.0, end=65.0, timing_source="estimated"),
        LyricLine(text="Bridge", section="Bridge", start=70.0, end=75.0, timing_source="aligned"),
    ]
    no_leapfrog, _ = apply_section_marker_overrides_with_report(
        leapfrog_lines, [("Chorus", 50.0, 60.0)], duration=90.0
    )
    assert (no_leapfrog[1].start, no_leapfrog[1].end) == (60.0, 60.0)
    assert (no_leapfrog[3].start, no_leapfrog[3].end) == (60.0, 70.0)

    # Trailing run controlling anchor (not just adjacent prev_anchor) governs duration fallback.
    ctrl_manual = estimate_missing_timings(
        [
            LyricLine(text="Ch", section="Chorus", start=50.0, end=60.0, timing_source="manual"),
            LyricLine(text="V2", section="Verse 2", start=30.0, end=35.0, timing_source="aligned"),
            LyricLine(text="Outro", section="Outro"),
        ],
        [TimeSpan(start=30.0, end=35.0)],
        duration=90.0,
    )
    assert (ctrl_manual[2].start, ctrl_manual[2].end) == (60.0, 90.0)

    ctrl_aligned = estimate_missing_timings(
        [
            LyricLine(text="V1", section="Verse 1", start=50.0, end=60.0, timing_source="aligned"),
            LyricLine(text="Ch", section="Chorus", start=30.0, end=35.0, timing_source="manual"),
            LyricLine(text="Outro", section="Outro"),
        ],
        [TimeSpan(start=30.0, end=60.0)],
        duration=180.0,
    )
    assert (ctrl_aligned[2].start, ctrl_aligned[2].end) == (60.0, 60.0)

    # 8. Separated short (<1.0s) interior vocal windows are preserved (not discarded as overhangs),
    #    both for leading adlibs and trailing outros (with or without duration).
    adlib_lines = [
        LyricLine(text="Yeah"),
        LyricLine(text="Verse 1", start=22.0, end=30.0, timing_source="aligned"),
    ]
    out_adlib = estimate_missing_timings(
        adlib_lines, [TimeSpan(start=20.0, end=20.8), TimeSpan(start=22.0, end=30.0)]
    )
    assert (out_adlib[0].start, out_adlib[0].end) == (20.0, 20.8)

    trailing_short = [
        LyricLine(text="Chorus", section="Chorus", start=10.0, end=25.0, timing_source="manual"),
        LyricLine(text="Goodbye", section="Outro"),
    ]
    for dur_opt in (60.0, None):
        out_ts = estimate_missing_timings(
            trailing_short,
            [TimeSpan(start=10.0, end=25.0), TimeSpan(start=45.0, end=45.8)],
            duration=dur_opt,
        )
        assert (out_ts[1].start, out_ts[1].end) == (45.0, 45.8)

    # 9. Inverted, zero-duration, unsorted, and overlapping TimeSpan windows are normalized cleanly.
    out_inverted_win = estimate_missing_timings(
        [
            LyricLine(text="V1", start=0.0, end=10.0, timing_source="aligned"),
            LyricLine(text="Outro"),
        ],
        [TimeSpan(start=120.0, end=80.0), TimeSpan(start=80.0, end=80.0)],
        duration=None,
    )
    assert (out_inverted_win[1].start, out_inverted_win[1].end) == (10.0, 10.0)

    out_unsorted = estimate_missing_timings(
        [
            LyricLine(text="V1", start=0.0, end=5.0, timing_source="aligned"),
            LyricLine(text="Mid 1"),
            LyricLine(text="Mid 2"),
            LyricLine(text="V2", start=60.0, end=65.0, timing_source="aligned"),
        ],
        [
            TimeSpan(start=40.0, end=50.0),
            TimeSpan(start=10.0, end=20.0),
            TimeSpan(start=15.0, end=25.0),
        ],
    )
    assert out_unsorted[1].start is not None and out_unsorted[1].end is not None
    assert out_unsorted[2].start is not None and out_unsorted[2].end is not None
    assert (
        out_unsorted[1].start <= out_unsorted[1].end <= out_unsorted[2].start <= out_unsorted[2].end
    )

    # 10. Extreme finite durations (1e308, sys.float_info.max with 11 lines, and
    # _spread_over_windows) must stay strictly finite and never overflow into float("inf").
    import math
    import sys

    out_huge = estimate_missing_timings(
        [
            LyricLine(text="Pinned", start=0.0, end=10.0, timing_source="manual"),
            LyricLine(text="Tail one"),
            LyricLine(text="Tail two"),
        ],
        [],
        duration=1e308,
    )
    for ln in out_huge:
        assert ln.start is not None and math.isfinite(ln.start)
        assert ln.end is not None and math.isfinite(ln.end)

    out_max_11 = estimate_missing_timings(
        [LyricLine(text="Pinned", start=0.0, end=0.0, timing_source="manual")]
        + [LyricLine(text=f"Line {idx}") for idx in range(11)],
        [],
        duration=sys.float_info.max,
    )
    for ln in out_max_11:
        assert ln.start is not None and math.isfinite(ln.start)
        assert ln.end is not None and math.isfinite(ln.end)

    out_spread_huge = estimate_missing_timings(
        [LyricLine(text="First long lyric line"), LyricLine(text="Second long lyric line")],
        [TimeSpan(start=-1e308, end=1e308)],
        duration=1e308,
    )
    assert out_spread_huge[0].start == 0.0
    assert out_spread_huge[0].end is not None and math.isfinite(out_spread_huge[0].end)
    assert out_spread_huge[0].end < 1e308
    assert out_spread_huge[1].end == 1e308

    # 11. Straddling non-adjacent later anchor (start < gap_start < end) collapses gap instead
    # of overlapping the straddling anchor — both directly and via apply_section_marker_overrides.
    out_straddle = estimate_missing_timings(
        [
            LyricLine(text="V1", section="Verse 1", start=10.0, end=20.0, timing_source="aligned"),
            LyricLine(text="V2_a", section="Verse 2"),
            LyricLine(text="Ch", section="Chorus", start=30.0, end=35.0, timing_source="aligned"),
            LyricLine(text="Br1", section="Bridge", start=19.99, end=24.0, timing_source="manual"),
            LyricLine(text="Br2", section="Bridge", start=24.0, end=28.0, timing_source="manual"),
        ],
        [],
        duration=60.0,
    )
    assert out_straddle[1].start == pytest.approx(20.0, abs=0.01)
    assert out_straddle[1].end == pytest.approx(20.0, abs=0.01)

    reflow_straddle, _ = apply_section_marker_overrides_with_report(
        [
            LyricLine(text="Intro", section="Intro", start=0.0, end=5.0, timing_source="aligned"),
            LyricLine(
                text="V1", section="Verse 1", start=10.0, end=20.04, timing_source="estimated"
            ),
            LyricLine(
                text="V2", section="Verse 2", start=20.04, end=26.0, timing_source="estimated"
            ),
            LyricLine(text="Ch", section="Chorus", start=30.0, end=35.0, timing_source="aligned"),
            LyricLine(
                text="Br1", section="Bridge", start=36.0, end=40.0, timing_source="estimated"
            ),
            LyricLine(
                text="Br2", section="Bridge", start=40.0, end=44.0, timing_source="estimated"
            ),
        ],
        [("Bridge", 20.0, 28.0)],
        duration=60.0,
    )
    assert reflow_straddle[2].end is not None and reflow_straddle[2].end <= 20.05

    # 12. Reflowing a trailing estimated line within <= 1.0s of duration must spread to duration
    # (no synthetic [0, duration] vocal window overhang truncation).
    reflow_tail, _ = apply_section_marker_overrides_with_report(
        [
            LyricLine(text="Ch", section="Chorus", start=10.0, end=20.0, timing_source="aligned"),
            LyricLine(text="Br", section="Bridge", start=95.0, end=99.5, timing_source="aligned"),
            LyricLine(text="Out", section="Outro", start=50.0, end=60.0, timing_source="estimated"),
        ],
        [("Chorus", 40.0, 50.0)],
        duration=100.0,
    )
    assert reflow_tail[2].start == pytest.approx(99.5, abs=0.01)
    assert reflow_tail[2].end == pytest.approx(100.0, abs=0.01)

    # 13. Controlling anchor classification uses original anchors (not freshly estimated/rounded
    # runs) and breaks equal-end ties toward the latest anchor in lyric order.
    out_round_bump = estimate_missing_timings(
        [
            LyricLine(text="Ch", start=50.0, end=60.0006, timing_source="manual"),
            LyricLine(text="Mid"),
            LyricLine(text="V2", start=30.0, end=35.0, timing_source="aligned"),
            LyricLine(text="Outro"),
        ],
        [TimeSpan(start=30.0, end=35.0)],
        duration=90.0,
    )
    assert out_round_bump[3].end == pytest.approx(90.0, abs=0.05)

    out_tie_manual = estimate_missing_timings(
        [
            LyricLine(text="V1", start=50.0, end=60.0, timing_source="aligned"),
            LyricLine(text="Ch", start=55.0, end=60.0, timing_source="manual"),
            LyricLine(text="V2", start=30.0, end=35.0, timing_source="aligned"),
            LyricLine(text="Outro"),
        ],
        [TimeSpan(start=30.0, end=35.0)],
        duration=90.0,
    )
    assert out_tie_manual[3].end == pytest.approx(90.0, abs=0.05)

    # 14. Symmetric earlier non-adjacent anchor straddling gap_end (start < gap_end < end)
    # must collapse the gap instead of overlapping the straddling anchor.
    out_earlier_straddle = estimate_missing_timings(
        [
            LyricLine(text="Ch", section="Chorus", start=50.0, end=70.01, timing_source="manual"),
            LyricLine(
                text="V2_a", section="Verse 2", start=40.0, end=45.0, timing_source="aligned"
            ),
            LyricLine(text="V2_b", section="Verse 2"),
            LyricLine(text="Br", section="Bridge", start=70.0, end=75.0, timing_source="aligned"),
        ],
        [],
        duration=90.0,
    )
    assert out_earlier_straddle[2].start == pytest.approx(70.0, abs=0.01)
    assert out_earlier_straddle[2].end == pytest.approx(70.0, abs=0.01)

    reflow_earlier_straddle, _ = apply_section_marker_overrides_with_report(
        [
            LyricLine(text="Ch", section="Chorus", start=5.0, end=10.0, timing_source="estimated"),
            LyricLine(
                text="V2_a", section="Verse 2", start=40.0, end=45.0, timing_source="aligned"
            ),
            LyricLine(
                text="V2_b", section="Verse 2", start=45.0, end=69.96, timing_source="estimated"
            ),
            LyricLine(
                text="V2_c", section="Verse 2", start=69.96, end=75.0, timing_source="estimated"
            ),
            LyricLine(text="Br", section="Bridge", start=75.0, end=80.0, timing_source="aligned"),
        ],
        [("Chorus", 62.0, 70.0)],
        duration=90.0,
    )
    assert (
        reflow_earlier_straddle[2].start is not None and reflow_earlier_straddle[2].start >= 69.95
    )

    # 15. _spread_over_windows symmetric boundary tolerance prevents 1-ULP float drift from
    # smearing a lyric line across a silent instrumental break between vocal windows.
    out_exact_break = estimate_missing_timings(
        [LyricLine(text="a" * 13), LyricLine(text="b" * 10)],
        [TimeSpan(start=10.0, end=23.0), TimeSpan(start=50.0, end=60.0)],
    )
    assert (out_exact_break[0].start, out_exact_break[0].end) == (10.0, 23.0)
    assert (out_exact_break[1].start, out_exact_break[1].end) == (50.0, 60.0)

    out_decimal_break = estimate_missing_timings(
        [LyricLine(text="Hello world tonight") for _ in range(8)],
        [TimeSpan(start=10.0, end=14.4), TimeSpan(start=50.0, end=54.4)],
    )
    assert out_decimal_break[3].end == pytest.approx(14.4, abs=0.01)
    assert out_decimal_break[4].start == pytest.approx(50.0, abs=0.01)
