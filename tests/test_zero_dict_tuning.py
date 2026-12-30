# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Wave 6 (SF-119): Zero-dictionary vocal register, language, and ensemble scoping tests."""

from __future__ import annotations

import time

import pytest

from mvdirector import tuning
from mvdirector.models import Analysis, TimeSpan, VocalTurn


def test_retired_instrument_lookaheads_and_blacklists_are_deleted() -> None:
    for sym in (
        "_NOT_AN_INSTRUMENT",
        "_INSTRUMENTAL_ENSEMBLE_SECTION_RE",
        "_BACKING_CALL_RESPONSE_RE",
        "_EXPLICIT_SOLO_VOCAL_RE",
    ):
        assert not hasattr(tuning, sym), f"Retired symbol {sym} must remain deleted"


@pytest.mark.parametrize(
    "instrument_phrase",
    [
        "tenor sax",
        "baritone guitar",
        "baritone-sax",
        "baritone ukulele",
        "baritone oboe",
        "soprano cornet",
        "tenor steelpan",
        "soprano glockenspiel",
        "alto mellophone",
        "bass clarinet",
        "mezzo piano intro",
        "mezzo forte brass",
        "solo tenor banjo",
    ],
)
def test_unseen_instrument_names_with_voice_range_adjectives_never_trigger_vocal_gender(
    instrument_phrase: str,
) -> None:
    """Zero-dictionary positive framing rejects arbitrary unseen instrument compounds."""
    style = f"Music style: Warm female lead vocal over {instrument_phrase} and soft drums.\n"
    prof = tuning.profile_track(
        lyrics_text="[Verse 1]\nDrifting down the boulevard tonight\n",
        style_text=style,
    )
    assert prof.vocal_mode == "solo", instrument_phrase

    # Standalone instrument phrase without any vocal cue also triggers neither male nor female
    assert not tuning._EXPLICIT_MALE_VOCAL_RE.search(instrument_phrase), instrument_phrase
    assert not tuning._EXPLICIT_FEMALE_VOCAL_RE.search(instrument_phrase), instrument_phrase


@pytest.mark.parametrize(
    ("style_cue", "expect_male", "expect_female"),
    [
        ("warm baritone, acoustic guitar", True, False),
        ("deep tenor lead vocal", True, False),
        ("velvety baritone voice over synth pads", True, False),
        ("bass vocal harmony", True, False),
        ("soaring soprano over orchestral strings", False, True),
        ("operatic mezzo-soprano, grand piano", False, True),
        ("breathy contralto singer", False, True),
        ("alto vocal in the bridge", False, True),
        ("vocals (baritone)", True, False),
        ("baritone and soprano", True, True),
        ("deep male hype vocal and female lead vocal", True, True),
    ],
)
def test_positive_voice_range_and_standalone_vocal_cues_match_cleanly(
    style_cue: str, expect_male: bool, expect_female: bool
) -> None:
    assert bool(tuning._EXPLICIT_MALE_VOCAL_RE.search(style_cue)) is expect_male, style_cue
    assert bool(tuning._EXPLICIT_FEMALE_VOCAL_RE.search(style_cue)) is expect_female, style_cue


@pytest.mark.parametrize(
    "style_text",
    [
        "90s Mandopop power ballad, subtle French horn, subtle English horn",
        "Baroque chamber suite with English concertina and French accordion",
        "Instrumental French touch house groove",
        "Rich harmony in French horn during the bridge",
    ],
)
def test_nationality_named_instruments_never_trigger_french_or_english_languages(
    style_text: str,
) -> None:
    zh_lyrics = "[Verse 1]\n你推开门的那一刻\n时间忽然停在半空\n"
    langs, multi = tuning.detect_languages(lyrics_text=zh_lyrics, style_text=style_text)
    assert langs == ["zh"], (style_text, langs)
    assert multi is False, style_text


@pytest.mark.parametrize(
    ("style_text", "expected_lang"),
    [
        ("French chanson ballad", "fr"),
        ("French female vocal over warm Rhodes", "fr"),
        ("Sung in French during the chorus", "fr"),
        ("Dark waltz, 3/4, 118 BPM, French", "fr"),
        ("English lyrics with acoustic guitar", "en"),
        ("Bilingual English and French", "fr"),
        ("English/Spanish duet", "en"),
    ],
)
def test_positive_english_and_french_language_cues_still_detect(
    style_text: str, expected_lang: str
) -> None:
    langs, _ = tuning.detect_languages(lyrics_text="", style_text=style_text)
    assert expected_lang in langs, (style_text, langs)


@pytest.mark.parametrize(
    "header",
    [
        "Cello Quartet",
        "Synth Trio Break",
        "Harp Ensemble",
        "Saxophone Quartet",
        "Mariachi Trio",
        "String Quartet Solo",
        "Instrumental: Quartet",
    ],
)
def test_unseen_instrumental_ensemble_section_headers_stay_solo(header: str) -> None:
    prof = tuning.profile_track(
        lyrics_text=f"[Verse 1]\nLantern light across the harbor\n\n[{header}]\n\n[Chorus]\nStay\n",
        style_text="Music style: Warm solo vocal ballad.\n",
    )
    assert prof.vocal_mode == "solo", header


@pytest.mark.parametrize(
    "header",
    [
        "Chorus: Ensemble",
        "Bridge: Trio",
        "Outro - Quartet",
        "Full Ensemble",
        "Vocal Quartet",
        "Chorus: Gospel Choir",
    ],
)
def test_explicit_vocal_group_section_headers_detect_group(header: str) -> None:
    prof = tuning.profile_track(
        lyrics_text=f"[Verse 1]\nRaise your voice\n\n[{header}]\nTogether now\n",
        style_text="Music style: Uplifting pop anthem.\n",
    )
    assert prof.vocal_mode == "group", header


def test_call_and_response_uses_real_two_singer_or_acoustic_evidence() -> None:
    # Solo singer with instrument or crowd call-and-response stays solo
    solo_inst_cr = tuning.profile_track(
        lyrics_text="[Verse 1]\nWalking down the avenue\n",
        style_text="Funk soul with vocal and brass call-and-response groove, female lead vocal",
    )
    assert solo_inst_cr.vocal_mode == "solo"

    # Acoustic two-register vocal_turns upgrades unspecified-gender call-and-response to duet.
    duet_analysis = Analysis(
        duration=120.0,
        tempo_bpm=118.0,
        beats=[0.0, 0.5],
        bars=[0.0, 2.0],
        bar_intensity=[0.6],
        vocal_windows=[TimeSpan(start=5.0, end=105.0)],
        vocal_turns=[
            VocalTurn(start=5.0, end=55.0, voice="voice_1", median_f0_hz=135.0),
            VocalTurn(start=55.0, end=105.0, voice="voice_2", median_f0_hz=310.0),
        ],
    )
    acoustic_duet = tuning.profile_track(
        lyrics_text="[Verse 1]\nCalling across the room\n",
        style_text="Classic soul groove with call-and-response chorus",
        analysis=duet_analysis,
    )
    assert acoustic_duet.vocal_mode == "duet"


def test_zero_dictionary_patterns_stay_linear_time_under_adversarial_whitespace() -> None:
    huge = ("baritone " + " " * 50_000 + "guitar, " + "french " + " " * 50_000 + "horn ") * 2
    t0 = time.monotonic()
    tuning.profile_track(lyrics_text="[Verse 1]\nHello world\n", style_text=huge)
    assert (time.monotonic() - t0) < 0.25
