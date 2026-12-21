"""Regression tests for non-QC QA fixes across audio, config, models, tuning, and runner."""

from __future__ import annotations

import numpy as np
import pytest

from mvdirector.audio import analysis as analysis_mod
from mvdirector.audio.lyrics import apply_section_marker_overrides
from mvdirector.config import MusicConfig, ProjectConfig, SectionMarkerOverride
from mvdirector.generation.preflight import _extract_noun_candidates, lint_reference_coverage
from mvdirector.generation.runner import ShotRunner
from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    Framing,
    LyricLine,
    Manifest,
    Shot,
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
        assert updated[0].timing_source == "aligned"
        # Unmatched section keeps existing timing
        assert updated[2].start == 6.0 and updated[2].end == 12.0
        # Second Chorus gets the second Chorus marker
        assert updated[3].start == 50.0 and updated[3].end == 62.0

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
    """B15: common numbers, gestures, participles, roles, and abstract words are not hero props."""

    def test_non_prop_tokens_excluded_while_real_props_kept(self):
        text = (
            "The three singers with a wide grin raise a fist at the ready, "
            "a word thrown by the coach while holding a brass lantern and a vintage megaphone."
        )
        cands, _, loose = _extract_noun_candidates(text)
        all_tokens = cands | loose
        for noise in ("three", "grin", "fist", "ready", "word", "thrown", "coach"):
            assert noise not in all_tokens
        assert "lantern" in all_tokens or "brass lantern" in all_tokens
        assert "megaphone" in all_tokens or "vintage megaphone" in all_tokens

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
                    "a word thrown to the coach beside a brass lantern."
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
        for noise in ("three", "grin", "fist", "ready", "word", "thrown", "coach"):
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
