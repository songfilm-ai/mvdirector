# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for N-language detection/alignment, beatless cutting, DSP, and QC rules."""

from __future__ import annotations

import numpy as np
import pytest

from mvdirector import tuning
from mvdirector.audio import lyrics as lyrics_mod
from mvdirector.audio.cut_features import beat_pulse
from mvdirector.audio.stem_autopsy import analyze_stem_autopsy
from mvdirector.config import ProjectConfig
from mvdirector.models import AudioSlice, LyricLine, Shot, ShotType
from mvdirector.planning import planner, scored_cutter
from mvdirector.qc import vision


class TestNLanguageDetectionAndTuning:
    def test_five_language_mixed_script_song_including_jp_and_zh(self) -> None:
        lyrics = (
            "[Verse 1]\n"
            "Walking through the city lights tonight with you\n"
            "[Verse 2]\n"
            "真夜中の街を歩いて君を探す\n"
            "[Chorus]\n"
            "我们一起奔向黎明的尽头\n"
            "[Verse 3]\n"
            "밤하늘 별빛 아래 우리 노래해\n"
            "[Bridge]\n"
            "दिल की धड़कन में आज एक नया गीत है\n"
        )
        langs, multi = tuning.detect_languages(lyrics_text=lyrics)
        assert multi is True
        assert {"en", "ja", "zh", "ko", "hi"} <= set(langs)

    def test_japanese_with_short_kanji_line_does_not_false_trigger_chinese(self) -> None:
        lyrics = "[Verse 1]\n東京\n真夜中の街を歩いて君を探す\n風が吹き抜ける交差点で\n"
        langs, multi = tuning.detect_languages(lyrics_text=lyrics)
        assert "ja" in langs
        assert "zh" not in langs
        assert multi is False

    def test_extended_latin_languages_and_n_latin_mix(self) -> None:
        lyrics = (
            "[Verse 1]\n"
            "Nie wiem gdzie zawsze jest moje serce tylko dla ciebie\n"
            "[Verse 2]\n"
            "Bir gece kalbim senin için ama her şey gibi değil\n"
            "[Chorus]\n"
            "Ang puso ko ay hindi wala pero dahil sa gabi ikaw lang\n"
        )
        langs, multi = tuning.detect_languages(lyrics_text=lyrics)
        assert multi is True
        assert {"pl", "tr", "tl"} <= set(langs)

    def test_unlisted_script_pair_still_marks_multilingual(self) -> None:
        # Sinhala + Latin (Sinhala is outside _SCRIPT_LANG_PATTERNS, yet distinct script family).
        lyrics = "[Verse 1]\nWalking under bright stars tonight\n[Verse 2]\nආදරය හා සංගීතය සැමදා\n"
        _, multi = tuning.detect_languages(lyrics_text=lyrics)
        assert multi is True

    def test_recommend_adjustments_clears_single_language_lock_for_multilingual(self) -> None:
        cfg = ProjectConfig()
        cfg.prepare.whisper_language = "en"
        profile = tuning.TrackProfile(languages=["en", "es", "ko", "ja"], multilingual=True)
        adjustments = tuning.recommend_adjustments(cfg, profile)
        by_key = {adj.key: adj for adj in adjustments}
        assert by_key["prepare.whisper_multilingual"].recommended is True
        assert by_key["prepare.whisper_multilingual"].applied is True
        assert by_key["prepare.whisper_language"].recommended is None
        assert by_key["prepare.whisper_language"].applied is True

    def test_abjad_and_non_ascii_syllable_counting(self) -> None:
        # Arabic multi-consonant words should not collapse to 1 syllable each.
        assert tuning._line_syllables("موسيقى جميلة") >= 4
        # Accented Latin ending in non-ASCII should preserve syllables; English silent-e kept.
        assert tuning._line_syllables("café") == 2
        assert tuning._line_syllables("time") == 1


class TestNLanguageStratifiedHintAndAlignment:
    def test_stratified_vocab_hint_includes_late_languages(self) -> None:
        lines: list[LyricLine] = []
        # 25 long English opening lines (>1200 chars), then Japanese, Korean, Arabic, Hindi at end.
        for i in range(25):
            lines.append(
                LyricLine(
                    text=f"Opening verse line number {i} dancing through the neon boulevard tonight"
                )
            )
        lines.append(LyricLine(text="真夜中の光が揺れる"))
        lines.append(LyricLine(text="별빛 아래 춤을 추네"))
        lines.append(LyricLine(text="نرقص تحت ضوء القمر"))
        lines.append(LyricLine(text="रात के सितारों में संगीत"))

        hint = lyrics_mod.build_stratified_vocab_hint(lines, max_chars=800)
        assert len(hint) <= 800
        assert "真夜中" in hint
        assert "별빛" in hint
        assert "القمر" in hint
        assert "सितारों" in hint

    def test_fuzzy_diacritic_folded_monotonic_alignment_recovers_accent_mismatch(self) -> None:
        lines = [
            LyricLine(text="Walking down the quiet street"),
            LyricLine(text="Corazón sin dirección en la noche"),
            LyricLine(text="Morning light comes back again"),
        ]
        words = [
            lyrics_mod.Word(word="Walking", start=0.0, end=0.5),
            lyrics_mod.Word(word="down", start=0.5, end=0.8),
            lyrics_mod.Word(word="the", start=0.8, end=1.0),
            lyrics_mod.Word(word="quiet", start=1.0, end=1.5),
            lyrics_mod.Word(word="street", start=1.5, end=2.0),
            # Diacritics dropped + slight phonetic spelling drift in middle Spanish line:
            lyrics_mod.Word(word="Corazon", start=3.0, end=3.6),
            lyrics_mod.Word(word="sin", start=3.6, end=3.9),
            lyrics_mod.Word(word="direccion", start=3.9, end=4.6),
            lyrics_mod.Word(word="en", start=4.6, end=4.8),
            lyrics_mod.Word(word="la", start=4.8, end=5.0),
            lyrics_mod.Word(word="noche", start=5.0, end=5.5),
            lyrics_mod.Word(word="Morning", start=7.0, end=7.5),
            lyrics_mod.Word(word="light", start=7.5, end=7.9),
            lyrics_mod.Word(word="comes", start=7.9, end=8.3),
            lyrics_mod.Word(word="back", start=8.3, end=8.7),
            lyrics_mod.Word(word="again", start=8.7, end=9.2),
        ]
        aligned = lyrics_mod.align_lines_to_words(lines, words)
        assert aligned[0].timing_source == "aligned"
        assert aligned[1].timing_source == "aligned"
        assert aligned[1].start == pytest.approx(3.0, abs=0.05)
        assert aligned[1].end == pytest.approx(5.5, abs=0.05)
        assert aligned[2].timing_source == "aligned"

    def test_fuzzy_monotonic_alignment_recovers_zero_exact_match_line(self) -> None:
        lines = [
            LyricLine(text="First English line here"),
            LyricLine(text="Corazón canción dirección"),
            LyricLine(text="Final English line here"),
        ]
        words = [
            lyrics_mod.Word(word="First", start=0.0, end=0.4),
            lyrics_mod.Word(word="English", start=0.4, end=0.8),
            lyrics_mod.Word(word="line", start=0.8, end=1.1),
            lyrics_mod.Word(word="here", start=1.1, end=1.5),
            # Every single token differs by accents -> 0 exact SequenceMatcher hits:
            lyrics_mod.Word(word="Corazon", start=2.5, end=3.2),
            lyrics_mod.Word(word="cancion", start=3.2, end=3.9),
            lyrics_mod.Word(word="direccion", start=3.9, end=4.7),
            lyrics_mod.Word(word="Final", start=6.0, end=6.4),
            lyrics_mod.Word(word="English", start=6.4, end=6.8),
            lyrics_mod.Word(word="line", start=6.8, end=7.1),
            lyrics_mod.Word(word="here", start=7.1, end=7.5),
        ]
        aligned = lyrics_mod.align_lines_to_words(lines, words)
        assert aligned[1].timing_source == "aligned"
        assert aligned[1].start == pytest.approx(2.5, abs=0.05)
        assert aligned[1].end == pytest.approx(4.7, abs=0.05)

    def test_edge_expansion_does_not_pull_already_matched_repeated_word(self) -> None:
        lines = [LyricLine(text="yeah we dance")]
        words = [
            lyrics_mod.Word(word="yeah", start=0.5, end=1.0),
            lyrics_mod.Word(word="yeah", start=2.0, end=2.5),
            lyrics_mod.Word(word="we", start=2.5, end=2.8),
            lyrics_mod.Word(word="dance", start=2.8, end=3.3),
        ]
        aligned = lyrics_mod.align_lines_to_words(lines, words)
        assert aligned[0].start == pytest.approx(2.0, abs=0.05)
        assert aligned[0].end == pytest.approx(3.3, abs=0.05)

    def test_stratified_vocab_hint_giant_opening_line_never_starves_later_scripts(self) -> None:
        lines = [
            LyricLine(text="word " * 1000),
            LyricLine(text="真夜中の光"),
            LyricLine(text="별빛 아래"),
        ]
        hint = lyrics_mod.build_stratified_vocab_hint(lines, max_chars=800)
        assert len(hint) <= 800
        assert "真夜中" in hint
        assert "별빛" in hint

    def test_fuzzy_alignment_stays_fast_on_large_unmatched_rap_track(self) -> None:
        import time

        rap_lines = [
            LyricLine(text=f"rapid lyrical cadence pattern number {i} alpha beta gamma delta")
            for i in range(150)
        ]
        rap_words = [
            lyrics_mod.Word(word=f"misheard{i}", start=i * 0.15, end=(i + 1) * 0.15)
            for i in range(1200)
        ]
        t0 = time.process_time()
        aligned = lyrics_mod.align_lines_to_words(rap_lines, rap_words)
        elapsed = time.process_time() - t0
        assert elapsed < 5.0
        assert len(aligned) == 150

    def test_unicode_anchor_line_matching(self) -> None:
        anchors = ["我们一起奔向黎明的尽头", "밤하늘 별빛 아래 노래해"]
        assert planner._match_anchor_line("我们一起奔向黎明尽头", anchors) == anchors[0]
        assert planner._match_anchor_line("밤하늘 별빛 아래", anchors) == anchors[1]

    def test_multilingual_scored_section_headers(self) -> None:
        assert scored_cutter._HIGH_RE.search("副歌 1")
        assert scored_cutter._HIGH_RE.search("サビ")
        assert scored_cutter._HIGH_RE.search("후렴")
        assert scored_cutter._HIGH_RE.search("Estribillo")
        assert scored_cutter._HIGH_RE.search("Припев")
        assert scored_cutter._CONTRAST_RE.search("桥段")
        assert scored_cutter._CONTRAST_RE.search("Puente")
        assert scored_cutter._LOW_RE.search("主歌 1")
        assert scored_cutter._LOW_RE.search("Estrofa 1")


class TestBeatlessDSPAndInstrumentalFixes:
    def test_beat_pulse_returns_zero_for_offgrid_onsets_and_neutral_for_empty(self) -> None:
        beats = np.arange(0.0, 20.0, 0.5)
        # Empty onsets -> neutral 0.5 (preserved invariant).
        assert beat_pulse(beats, np.asarray([]))[10] == 0.5
        # Uniform off-grid onsets landing halfway between beats -> off-grid 0.0 (< 0.4).
        offgrid_onsets = np.arange(0.25, 19.75, 0.5)
        pulse = beat_pulse(beats, offgrid_onsets)
        assert all(p == 0.0 for p in pulse)

    def test_loud_harsh_scream_not_classified_as_intimate_whisper(self) -> None:
        sr = 22050
        rng = np.random.default_rng(7)
        dur = 6.0
        n = int(dur * sr)
        # Loud broadband noise burst (-6 dBFS) simulating harsh/screamed vocals.
        scream = (0.5 * rng.standard_normal(n)).astype(np.float32)
        rep = analyze_stem_autopsy({"vocals": scream}, sr=sr, use_ml=False)
        whisper_cues = [
            e
            for e in rep.events
            if e.type == "vocal_delivery_regime" and e.director_cue == "intimate_macro_shallow_dof"
        ]
        harsh_cues = [
            e
            for e in rep.events
            if e.type == "vocal_delivery_regime" and e.director_cue == "harsh_vocal_energy"
        ]
        assert whisper_cues == []
        assert harsh_cues

    def test_extended_instrumental_span_detection(self) -> None:
        def _mk(i: int, start: float, end: float, stype: ShotType, lyrics: str = "") -> Shot:
            return Shot(
                id=f"shot_{i:03d}",
                index=i,
                start=start,
                end=end,
                type=stype,
                lyrics=lyrics,
                audio_slice=AudioSlice(path="a.wav", start=start, end=end, head_handle=0.0),
                num_frames=73,
            )

        shots = [
            _mk(0, 0.0, 3.0, ShotType.LIPSYNC, "singing"),
            *[_mk(i, i * 4.0, (i + 1) * 4.0, ShotType.BROLL) for i in range(1, 6)],
            _mk(6, 24.0, 27.0, ShotType.LIPSYNC, "chorus"),
        ]
        assert planner._is_extended_instrumental_span(shots, 0) is False
        assert planner._is_extended_instrumental_span(shots, 3) is True
        assert planner._is_extended_instrumental_span(shots, 6) is False

    def test_vision_qc_rubric_exempts_requested_choreography_and_strobes(self) -> None:
        assert "synchronized dance choreography" in vision._FORENSIC_TELLS_RUBRIC
        assert "intentional strobe" in vision._FORENSIC_TELLS_RUBRIC
