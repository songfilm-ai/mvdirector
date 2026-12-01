# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from mvdirector.audio import analysis as audio
from mvdirector.audio import lyrics
from mvdirector.models import LyricLine, TimeSpan
from tests.conftest import BPM, SR, click_track, vocal_track


def test_beat_tracking_finds_tempo_of_click_track():
    tempo, beats = audio.detect_beats(click_track(), SR)
    assert abs(tempo - BPM) < 4
    assert np.allclose(np.diff(beats), 0.5, atol=0.05)


def test_double_time_tempo_is_folded_to_half_time():
    beats = [i * 0.325 for i in range(10)]  # ~185 BPM
    tempo, folded = audio.fold_tempo(185.0, beats)
    assert tempo == 92.5 and folded == beats[::2]


def test_half_time_tempo_is_folded_to_double_time():
    tempo, folded = audio.fold_tempo(50.0, [0.0, 1.2, 2.4])
    assert tempo == 100.0 and folded == pytest.approx([0.0, 0.6, 1.2, 1.8, 2.4])


def test_tempo_in_range_and_degenerate_beats_are_untouched():
    assert audio.fold_tempo(120.0, [0.0, 0.5, 1.0]) == (120.0, [0.0, 0.5, 1.0])
    assert audio.fold_tempo(200.0, [0.0]) == (200.0, [0.0])
    assert audio.fold_tempo(0.0, []) == (0.0, [])
    assert audio.fold_tempo(float("inf"), [0.0, 0.5]) == (float("inf"), [0.0, 0.5])
    # Near-zero tempo must not blow up memory via unbounded doubling.
    tempo, folded = audio.fold_tempo(1e-6, [0.0, 1.0])
    assert tempo == pytest.approx(1.6e-5) and len(folded) == 17


def test_bars_take_every_nth_beat():
    assert audio.bars_from_beats([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], 4) == [0.0, 2.0]


def test_vocal_windows_bridge_breaths_and_drop_blips():
    # Singing 1-3 s and 3.3-5 s (a breath between), plus a 0.1 s blip of bleed at 8 s.
    samples = vocal_track([(1.0, 3.0), (3.3, 5.0), (8.0, 8.1)], seconds=10.0)
    rms, times = audio.rms_envelope(samples, SR)
    windows = audio.detect_vocal_windows(rms, times)
    assert len(windows) == 1
    assert abs(windows[0].start - 1.0) < 0.05 and abs(windows[0].end - 5.0) < 0.05


def test_vocal_windows_empty_for_silence():
    rms, times = audio.rms_envelope(np.zeros(SR * 2, dtype=np.float32), SR)
    assert audio.detect_vocal_windows(rms, times) == []


def test_bar_intensity_is_scaled_to_loudest_bar():
    times = np.arange(0.05, 4.0, 0.1)
    rms = np.where(times < 2.0, 0.1, 0.4)
    assert audio.bar_intensity(rms, times, [0.0, 2.0], 4.0) == [0.25, 1.0]


def test_parse_lyrics_reads_section_tags():
    lines = lyrics.parse_lyrics("[Verse 1]\nhello there\n\n[Chorus]\nsing it loud\n")
    assert [(ln.text, ln.section) for ln in lines] == [
        ("hello there", "Verse 1"),
        ("sing it loud", "Chorus"),
    ]


def test_alignment_tolerates_transcription_errors():
    lines = lyrics.parse_lyrics("walking through the neon rain\nI can hear you call my name")
    heard = [
        "walking",
        "through",
        "the",
        "neon",
        "reign",
        "I",
        "can",
        "here",
        "you",
        "call",
        "my",
        "name",
    ]
    words = [lyrics.Word(word=w, start=float(i), end=i + 0.8) for i, w in enumerate(heard)]
    aligned = lyrics.align_lines_to_words(lines, words)
    assert (aligned[0].start, aligned[0].end) == (0.0, 3.8)
    assert (aligned[1].start, aligned[1].end) == (5.0, 11.8)
    assert all(ln.timing_source == "aligned" for ln in aligned)


def test_estimate_spreads_lines_over_vocal_windows_only():
    lines = [LyricLine(text="aaaa"), LyricLine(text="bbbb")]
    windows = [TimeSpan(start=10.0, end=12.0), TimeSpan(start=20.0, end=22.0)]
    timed = lyrics.estimate_missing_timings(lines, windows)
    assert (timed[0].start, timed[0].end) == (10.0, 12.0)
    assert (timed[1].start, timed[1].end) == (20.0, 22.0)
    assert timed[0].timing_source == "estimated"


def test_estimate_fills_gap_between_aligned_neighbours():
    lines = [
        LyricLine(text="one", start=0.0, end=2.0, timing_source="aligned"),
        LyricLine(text="two"),
        LyricLine(text="three", start=6.0, end=8.0, timing_source="aligned"),
    ]
    timed = lyrics.estimate_missing_timings(lines, [TimeSpan(start=0.0, end=8.0)])
    assert (timed[1].start, timed[1].end, timed[1].timing_source) == (2.0, 6.0, "estimated")


def test_parenthesised_adlibs_are_lyrics_not_section_tags():
    text = (
        "[Intro \u2013 whispered adlib over filtered synths]\n"
        "(Knight moves~)\n"
        "[Post-Chorus \u2013 clipped chant, finger snaps]\n"
        "Step, step, knight moves,\n"
        "(Step, step, hey!)\n"
    )
    lines = lyrics.parse_lyrics(text)
    assert [(ln.text, ln.section) for ln in lines] == [
        ("(Knight moves~)", "Intro \u2013 whispered adlib over filtered synths"),
        ("Step, step, knight moves,", "Post-Chorus \u2013 clipped chant, finger snaps"),
        ("(Step, step, hey!)", "Post-Chorus \u2013 clipped chant, finger snaps"),
    ]


def test_adlib_lines_align_to_transcribed_words():
    lines = lyrics.parse_lyrics("(Knight moves~)\nStep, step, knight moves,")
    heard = ["Knight", "moves", "Step", "step", "knight", "moves"]
    words = [lyrics.Word(word=w, start=float(i), end=i + 0.8) for i, w in enumerate(heard)]
    aligned = lyrics.align_lines_to_words(lines, words)
    assert (aligned[0].start, aligned[0].end) == (0.0, 1.8)
    assert aligned[1].start == 2.0


def _harmonic_voice(t: np.ndarray, f0_hz: float, rolloff: float) -> np.ndarray:
    """Synthetic singing voice with fundamental + harmonics and distinct spectral tilt."""
    sig = np.zeros_like(t, dtype=np.float64)
    for k in range(1, 7):
        sig += (k ** (-rolloff)) * np.sin(2.0 * np.pi * (f0_hz * k) * t)
    peak = max(float(np.max(np.abs(sig))), 1e-9)
    return (0.45 * sig / peak).astype(np.float32)


def test_detect_vocal_turns_separates_male_and_female_including_zero_gap_handoff():
    seconds = 16.0
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    samples = np.zeros_like(t, dtype=np.float32)
    # Male (~130 Hz): 1.0-4.0s and 8.0-11.5s; Female (~280 Hz): 4.5-8.0s (zero gap into 8.0s!)
    # and 12.0-15.0s.
    m1 = (t >= 1.0) & (t < 4.0)
    f1 = (t >= 4.5) & (t < 8.0)
    m2 = (t >= 8.0) & (t < 11.5)
    f2 = (t >= 12.0) & (t < 15.0)
    samples[m1] = _harmonic_voice(t[m1], 130.0, rolloff=1.6)
    samples[f1] = _harmonic_voice(t[f1], 280.0, rolloff=0.9)
    samples[m2] = _harmonic_voice(t[m2], 135.0, rolloff=1.6)
    samples[f2] = _harmonic_voice(t[f2], 275.0, rolloff=0.9)

    turns = audio.detect_vocal_turns(samples, SR)
    assert [turn.voice for turn in turns] == ["voice_1", "voice_2", "voice_1", "voice_2"]
    assert turns[0].median_f0_hz == pytest.approx(130.0, abs=10.0)
    assert turns[1].median_f0_hz == pytest.approx(280.0, abs=12.0)
    # Zero-gap handoff at 8.0s is split cleanly rather than merged into one turn.
    assert turns[1].end == pytest.approx(8.0, abs=0.25)
    assert turns[2].start == pytest.approx(8.0, abs=0.25)

    # Solo voice with small natural pitch movement is never falsely split into two singers.
    solo = np.zeros_like(t, dtype=np.float32)
    solo[(t >= 1.0) & (t < 5.0)] = _harmonic_voice(t[(t >= 1.0) & (t < 5.0)], 210.0, rolloff=1.3)
    solo[(t >= 6.0) & (t < 11.0)] = _harmonic_voice(t[(t >= 6.0) & (t < 11.0)], 225.0, rolloff=1.3)
    assert audio.detect_vocal_turns(solo, SR) == []


def test_alignment_drops_stray_single_stopword_across_singer_gap():
    lines = lyrics.parse_lyrics("forgive the falling snow\nand the night goes cold")
    # Whisper missed "snow" on line 1, and line 2 starts 6s later with "the".
    words = [
        lyrics.Word(word="forgive", start=1.0, end=1.5),
        lyrics.Word(word="the", start=1.5, end=1.7),
        lyrics.Word(word="falling", start=1.7, end=2.3),
        lyrics.Word(word="and", start=8.0, end=8.3),
        lyrics.Word(word="the", start=8.3, end=8.5),
        lyrics.Word(word="night", start=8.5, end=9.0),
        lyrics.Word(word="goes", start=9.0, end=9.4),
        lyrics.Word(word="cold", start=9.4, end=10.0),
    ]
    aligned = lyrics.align_lines_to_words(lines, words)
    assert aligned[0].end == pytest.approx(2.3)
    assert aligned[1].start == pytest.approx(8.0)


def test_format_transcript_tags_duet_sections_from_vocal_turns():
    from mvdirector.models import VocalTurn

    segs = [
        lyrics.TranscriptSegment(text="Forgive the snow", start=1.0, end=3.5),
        lyrics.TranscriptSegment(text="You were late", start=4.0, end=6.5),
        lyrics.TranscriptSegment(text="We fall together", start=7.0, end=10.0),
    ]
    turns = [
        VocalTurn(start=1.0, end=3.6, voice="voice_1", median_f0_hz=130.0),
        VocalTurn(start=3.9, end=6.6, voice="voice_2", median_f0_hz=275.0),
        VocalTurn(start=6.9, end=10.1, voice="both", median_f0_hz=None),
    ]
    formatted = lyrics.format_transcript_as_lyrics(segs, pause_threshold=3.0, vocal_turns=turns)
    assert "[Section 1: Singer 1]\nForgive the snow" in formatted
    assert "[Section 2: Singer 2]\nYou were late" in formatted
    assert "[Section 3: Both]\nWe fall together" in formatted


def test_detect_vocal_turns_identifies_harmony_and_octave_unison_as_both():
    seconds = 20.5
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    samples = np.zeros_like(t, dtype=np.float32)

    m_solo_1 = (t >= 0.5) & (t < 4.0)
    f_solo = (t >= 4.5) & (t < 8.0)
    harmony = (t >= 8.5) & (t < 12.5)
    m_solo_2 = (t >= 12.5) & (t < 16.0)  # zero-gap transition out of harmony into solo!
    unison = (t >= 16.5) & (t < 19.8)

    samples[m_solo_1] = _harmonic_voice(t[m_solo_1], 130.0, rolloff=1.7)
    samples[f_solo] = _harmonic_voice(t[f_solo], 280.0, rolloff=0.8)
    samples[harmony] = 0.65 * (
        _harmonic_voice(t[harmony], 130.0, rolloff=1.7)
        + _harmonic_voice(t[harmony], 330.0, rolloff=0.8)
    )
    samples[m_solo_2] = _harmonic_voice(t[m_solo_2], 135.0, rolloff=1.7)
    samples[unison] = 0.65 * (
        _harmonic_voice(t[unison], 130.0, rolloff=1.7)
        + _harmonic_voice(t[unison], 260.0, rolloff=0.8)
    )

    turns = audio.detect_vocal_turns(samples, SR)
    assert [turn.voice for turn in turns] == ["voice_1", "voice_2", "both", "voice_1", "both"]
    assert turns[2].median_f0_hz is None
    assert turns[4].median_f0_hz is None
    assert turns[2].end == pytest.approx(12.5, abs=0.3)
    assert turns[3].start == pytest.approx(12.5, abs=0.3)


def test_detect_vocal_turns_handles_non_finite_and_low_sample_rate_cleanly():
    poisoned_nan = np.array([np.nan] * 4096 + [0.4] * 4096, dtype=np.float32)
    poisoned_inf = np.array([np.inf] * 4096 + [0.4] * 4096, dtype=np.float32)
    low_sr = np.sin(2.0 * np.pi * 200.0 * np.arange(32000) / 8000.0).astype(np.float32)
    assert audio.detect_vocal_turns(poisoned_nan, SR) == []
    assert audio.detect_vocal_turns(poisoned_inf, SR) == []
    assert audio.detect_vocal_turns(low_sr, 8000) == []


def test_comb_pitch_guard_avoids_octave_doubling_and_false_polyphony():
    """A solo voice with a formant-boosted 2nd harmonic tracks f0 (not 2*f0) with low r2."""
    import librosa

    seconds = 3.0
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    f0_true = 200.0
    # Boost 2nd harmonic (400 Hz) above fundamental (200 Hz), typical of chest-voice F1 resonance.
    sig = (
        0.55 * np.sin(2.0 * np.pi * f0_true * t)
        + 1.00 * np.sin(2.0 * np.pi * 2 * f0_true * t)
        + 0.45 * np.sin(2.0 * np.pi * 3 * f0_true * t)
        + 0.35 * np.sin(2.0 * np.pi * 4 * f0_true * t)
    ).astype(np.float32)
    stft_mag = np.abs(librosa.stft(sig, n_fft=2048, hop_length=audio.HOP_LENGTH))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    voiced = np.ones(stft_mag.shape[1], dtype=bool)
    f0_est, r2 = audio._comb_pitch_and_polyphony(stft_mag, freqs, voiced)
    assert float(np.median(f0_est)) == pytest.approx(f0_true, abs=12.0)
    assert float(np.median(r2)) < 0.25


def test_cluster_two_solo_voices_keeps_cross_register_solo_tenor_belt():
    """A solo tenor/baritone crossing 210-250 Hz with matching MFCCs must not split into a duet."""
    base_mfcc = np.array([12.0, -4.0, 6.0, -3.0, 2.5, -1.5, 1.0, -0.8])
    verse = np.log2([198.0, 202.0, 206.0, 208.0, 204.0, 210.0])
    chorus_belt = np.log2([295.0, 305.0, 310.0, 315.0, 308.0, 318.0])
    oct_vals = np.concatenate([verse, chorus_belt])
    mfcc_mat = np.vstack(
        [
            np.tile(base_mfcc, (6, 1)) + np.linspace(-0.2, 0.2, 6)[:, None],
            np.tile(base_mfcc * 1.06 + 0.25, (6, 1)) + np.linspace(-0.2, 0.2, 6)[:, None],
        ]
    )
    durs = np.full(12, 3.0)
    assert audio._cluster_two_solo_voices(oct_vals, mfcc_mat, durs, force_two_voices=False) is None


def test_cluster_two_solo_voices_formant_loudness_and_valley_guards():
    """Formant MFCCs, loudness balance, and pitch valley reject solo falsetto yet keep duets."""
    low_oct = np.log2([185.0, 190.0, 194.0, 198.0, 192.0, 196.0])
    high_oct = np.log2([335.0, 342.0, 348.0, 355.0, 345.0, 352.0])
    oct_vals = np.concatenate([low_oct, high_oct])
    durs = np.full(12, 3.0)

    # Low MFCCs (c1..c8) look similar (warm acoustic mix), while formant MFCCs (c3..c12) diverge.
    base_mfcc = np.array([12.0, -4.0, 6.0, -3.0, 2.5, -1.5, 1.0, -0.8])
    mfcc_similar_tilt = np.vstack([np.tile(base_mfcc, (6, 1)), np.tile(base_mfcc * 1.02, (6, 1))])
    fm_a = np.array([5.0, -3.0, 4.0, -2.0, 3.0, -1.5, 2.0, -1.0, 1.5, -0.8])
    fm_b = np.array([-2.0, 4.0, -1.0, 3.5, 1.0, -2.5, 1.5, 2.0, -1.0, 1.2])
    formant_distinct = np.vstack([np.tile(fm_a, (6, 1)), np.tile(fm_b, (6, 1))])
    formant_same_singer = np.vstack([np.tile(fm_a, (6, 1)), np.tile(fm_a * 1.05 + 0.1, (6, 1))])
    rms_balanced = np.concatenate([np.full(6, 0.10), np.full(6, 0.095)])
    rms_belt_jump = np.concatenate([np.full(6, 0.06), np.full(6, 0.12)])  # +6 dB jump

    # Balanced co-lead duet with distinct vocal-tract formants splits cleanly (even if c1..8 match).
    duet = audio._cluster_two_solo_voices(
        oct_vals,
        mfcc_similar_tilt,
        durs,
        force_two_voices=False,
        formant_mfcc=formant_distinct,
        rms_vals=rms_balanced,
    )
    assert duet is not None and set(duet.values()) == {"voice_1", "voice_2"}

    # Same vocal-tract formants (e.g. solo whispered verse + falsetto/belt chorus) stays solo.
    assert (
        audio._cluster_two_solo_voices(
            oct_vals,
            mfcc_similar_tilt,
            durs,
            force_two_voices=False,
            formant_mfcc=formant_same_singer,
            rms_vals=rms_balanced,
        )
        is None
    )

    # Large +6 dB chorus loudness jump with moderate formant shift stays solo.
    fm_moderate = 0.65 * fm_a + 0.35 * fm_b
    formant_mod = np.vstack([np.tile(fm_a, (6, 1)), np.tile(fm_moderate, (6, 1))])
    assert (
        audio._cluster_two_solo_voices(
            oct_vals,
            mfcc_similar_tilt,
            durs,
            force_two_voices=False,
            formant_mfcc=formant_mod,
            rms_vals=rms_belt_jump,
        )
        is None
    )

    # Dense mid-pitch valley (>22% duration between modes) stays solo.
    oct_filled = np.concatenate([low_oct[:4], np.log2([250.0, 260.0, 265.0, 270.0]), high_oct[:4]])
    assert (
        audio._cluster_two_solo_voices(
            oct_filled,
            mfcc_similar_tilt,
            durs,
            force_two_voices=False,
            formant_mfcc=formant_distinct,
            rms_vals=rms_balanced,
        )
        is None
    )


def test_detect_vocal_turns_and_pitch_ignore_instrumental_bleed_outside_active_windows():
    """Masking to word-filtered active_windows drops intro instrumental bleed from diarization."""
    from mvdirector.models import TimeSpan

    seconds = 14.0
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    samples = np.zeros_like(t, dtype=np.float32)
    # 0.5-4.5s: high pitched bowed-string / erhu bleed at 460 Hz (no sung words).
    intro = (t >= 0.5) & (t < 4.5)
    # 6.0-13.0s: solo male vocalist around 195 Hz.
    verse = (t >= 6.0) & (t < 13.0)
    samples[intro] = _harmonic_voice(t[intro], 460.0, rolloff=0.8)
    samples[verse] = _harmonic_voice(t[verse], 195.0, rolloff=1.5)

    # Without active_windows, the 460 Hz instrumental bleed gets clustered as voice_2.
    unfiltered = audio.detect_vocal_turns(samples, SR)
    assert {turn.voice for turn in unfiltered} >= {"voice_1", "voice_2"}

    # Restricting to the sung window eliminates the false duet and keeps pitch on the singer.
    sung_windows = [TimeSpan(start=5.5, end=13.5)]
    assert audio.detect_vocal_turns(samples, SR, active_windows=sung_windows) == []
    assert audio.estimate_vocal_pitch_hz(samples, SR, active_windows=sung_windows) == pytest.approx(
        195.0, abs=10.0
    )
    # Empty active_windows cleanly yields no turns and no pitch.
    assert audio.detect_vocal_turns(samples, SR, active_windows=[]) == []
    assert audio.estimate_vocal_pitch_hz(samples, SR, active_windows=[]) is None


def test_mask_to_windows_and_vocal_detectors_handle_boundary_inputs():
    """Huge finite windows, bool sr, and 2D stereo inputs fail closed without OverflowError."""
    from mvdirector.models import TimeSpan

    t = np.arange(int(2.0 * SR), dtype=np.float64) / SR
    mono = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    # Huge finite spans must not overflow float * sr before int conversion, and preserve dtype.
    masked_hi = audio._mask_to_windows(mono, SR, [TimeSpan(start=1e305, end=1e308)])
    assert masked_hi.dtype == np.float32
    assert float(np.max(np.abs(masked_hi))) == 0.0

    masked_all = audio._mask_to_windows(mono, SR, [TimeSpan(start=-1e308, end=1e308)])
    assert masked_all.dtype == np.float32
    assert np.array_equal(masked_all, mono)

    # Boolean sample rate is rejected instead of coerced to sr=1.
    assert audio._mask_to_windows(mono, True, [TimeSpan(start=0.0, end=1.0)]) is mono  # type: ignore[arg-type]
    assert audio.detect_vocal_turns(mono, True) == []  # type: ignore[arg-type]
    assert audio.estimate_vocal_pitch_hz(mono, True) is None  # type: ignore[arg-type]

    # 2D stereo inputs fail closed rather than bypassing 1D window masking.
    stereo = np.vstack([mono, mono])
    assert audio.detect_vocal_turns(stereo, SR, active_windows=[]) == []
    assert audio.estimate_vocal_pitch_hz(stereo, SR, active_windows=[]) is None


def test_cluster_two_solo_voices_fails_closed_on_malformed_or_zero_features():
    """Malformed formant shapes, NaN/zero features, and non-positive durations stay solo."""
    low_oct = np.log2([185.0, 190.0, 194.0, 198.0, 192.0, 196.0])
    high_oct = np.log2([335.0, 342.0, 348.0, 355.0, 345.0, 352.0])
    oct_vals = np.concatenate([low_oct, high_oct])
    durs = np.full(12, 3.0)
    mfcc_a = np.array([12.0, -4.0, 6.0, -3.0, 2.5, -1.5, 1.0, -0.8])
    mfcc_b = np.array([-3.0, 8.0, -5.0, 4.0, -2.0, 3.0, -1.5, 2.0])
    mfcc_diff = np.vstack([np.tile(mfcc_a, (6, 1)), np.tile(mfcc_b, (6, 1))])
    fm_a = np.array([5.0, -3.0, 4.0, -2.0, 3.0, -1.5, 2.0, -1.0, 1.5, -0.8])
    fm_b = np.array([-2.0, 4.0, -1.0, 3.5, 1.0, -2.5, 1.5, 2.0, -1.0, 1.2])
    fm_diff = np.vstack([np.tile(fm_a, (6, 1)), np.tile(fm_b, (6, 1))])

    # Mismatched row count, 1D formant array, NaN formant, and all-zero formant all fail closed.
    assert (
        audio._cluster_two_solo_voices(
            oct_vals, mfcc_diff, durs, force_two_voices=False, formant_mfcc=fm_diff[:5]
        )
        is None
    )
    assert (
        audio._cluster_two_solo_voices(
            oct_vals, mfcc_diff, durs, force_two_voices=False, formant_mfcc=np.ones(12)
        )
        is None
    )
    fm_nan = fm_diff.copy()
    fm_nan[0, 0] = np.nan
    assert (
        audio._cluster_two_solo_voices(
            oct_vals, mfcc_diff, durs, force_two_voices=False, formant_mfcc=fm_nan
        )
        is None
    )
    assert (
        audio._cluster_two_solo_voices(
            oct_vals, mfcc_diff, durs, force_two_voices=False, formant_mfcc=np.zeros_like(fm_diff)
        )
        is None
    )

    # Non-finite RMS and zero/negative durations fail closed.
    rms_nan = np.full(12, 0.1)
    rms_nan[0] = np.nan
    assert (
        audio._cluster_two_solo_voices(
            oct_vals,
            mfcc_diff,
            durs,
            force_two_voices=False,
            formant_mfcc=fm_diff,
            rms_vals=rms_nan,
        )
        is None
    )
    assert (
        audio._cluster_two_solo_voices(
            oct_vals, mfcc_diff, np.zeros(12), force_two_voices=False, formant_mfcc=fm_diff
        )
        is None
    )
    neg_durs = durs.copy()
    neg_durs[0] = -1.0
    assert (
        audio._cluster_two_solo_voices(
            oct_vals, mfcc_diff, neg_durs, force_two_voices=False, formant_mfcc=fm_diff
        )
        is None
    )
