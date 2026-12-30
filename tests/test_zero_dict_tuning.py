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
        "_VOCAL_GROUP_SECTION_TAG_RE",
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
        "tenor and baritone saxophones",
        "soprano and alto saxophones",
        "baritone and bass guitars",
        "baritone/tenor sax section",
        "sax (tenor) and piano",
        "soprano, alto, and tenor sax",
        "electric baritone in drop A",
    ],
)
def test_unseen_and_coordinated_instrument_phrases_never_trigger_vocal_gender(
    instrument_phrase: str,
) -> None:
    """Zero-dictionary structural framing rejects arbitrary single and coordinated instruments."""
    for lead in ("Warm female lead vocal", "Warm male lead vocal"):
        style = f"Music style: {lead} over {instrument_phrase} and soft drums.\n"
        prof = tuning.profile_track(
            lyrics_text="[Verse 1]\nDrifting down the boulevard tonight\n",
            style_text=style,
        )
        assert prof.vocal_mode == "solo", (lead, instrument_phrase)

    assert not tuning._has_explicit_gender_vocal(instrument_phrase, "male"), instrument_phrase
    assert not tuning._has_explicit_gender_vocal(instrument_phrase, "female"), instrument_phrase


@pytest.mark.parametrize(
    ("style_cue", "expect_male", "expect_female"),
    [
        ("warm baritone, acoustic guitar", True, False),
        ("warm baritone, tenor saxophone", True, False),
        ("deep tenor lead vocal", True, False),
        ("velvety baritone voice over synth pads", True, False),
        ("baritone opera singer", True, False),
        ("tenor jazz singer", True, False),
        ("bass gospel singer", True, False),
        ("bass vocal harmony", True, False),
        ("soaring soprano over orchestral strings", False, True),
        ("soprano operatic vocals", False, True),
        ("operatic mezzo-soprano, grand piano", False, True),
        ("breathy contralto singer", False, True),
        ("alto vocal in the bridge", False, True),
        ("alto soulful vocals", False, True),
        ("vocals (baritone)", True, False),
        ("baritone and soprano", True, True),
        ("baritone & soprano", True, True),
        ("tenor & alto vocal", True, True),
        ("deep male hype vocal and female lead vocal", True, True),
        ("baritone in the chorus", True, False),
    ],
)
def test_positive_voice_range_and_standalone_vocal_cues_match_cleanly(
    style_cue: str, expect_male: bool, expect_female: bool
) -> None:
    assert tuning._has_explicit_gender_vocal(style_cue, "male") is expect_male, style_cue
    assert tuning._has_explicit_gender_vocal(style_cue, "female") is expect_female, style_cue


@pytest.mark.parametrize(
    "style_text",
    [
        "90s Mandopop power ballad, subtle French horn, subtle English horn",
        "90s Mandopop orchestral ballad, French and English horns",
        "Solo horn (French), grand piano",
        "90s Mandopop song with subtle solo horn (French)",
        "90s Mandopop track featuring muted horn (English)",
        "Baroque chamber suite with English concertina and French accordion",
        "Instrumental French touch house groove",
        "Rich harmony in French horn during the bridge",
        "French horn jazz ballad",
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
    ("style_text", "expected_langs", "expect_multi"),
    [
        ("French chanson ballad", {"fr"}, False),
        ("French female vocal over warm Rhodes", {"fr"}, False),
        ("French vocalists", {"fr"}, False),
        ("French singers", {"fr"}, False),
        ("French voices", {"fr"}, False),
        ("French airy female vocals", {"fr"}, False),
        ("French jazz vocal", {"fr"}, False),
        ("French hip-hop", {"fr"}, False),
        ("French rock", {"fr"}, False),
        ("French folk", {"fr"}, False),
        ("Sung in French during the chorus", {"fr"}, False),
        ("Dark waltz, 3/4, 118 BPM, French", {"fr"}, False),
        ("English lyrics with acoustic guitar", {"en"}, False),
        ("French & Spanish", {"fr", "es"}, True),
        ("English & Spanish", {"en", "es"}, True),
        ("Bilingual French & English", {"en", "fr"}, True),
        ("English-French duet", {"en", "fr"}, True),
        ("French-Korean pop", {"fr", "ko"}, True),
        (
            "Bilingual Korean and English K-pop hip-hop rap, heavy EDM drop, 132 BPM",
            {"en", "ko"},
            True,
        ),
        ("Bilingual Spanish and English reggaeton EDM drop, 128 BPM", {"en", "es"}, True),
        ("Bilingual Spanish and French indie rock", {"es", "fr"}, True),
        ("English/Spanish duet", {"en", "es"}, True),
    ],
)
def test_positive_bilingual_plural_and_ampersand_language_cues_detect_cleanly(
    style_text: str, expected_langs: set[str], expect_multi: bool
) -> None:
    langs, multi = tuning.detect_languages(lyrics_text="", style_text=style_text)
    assert expected_langs <= set(langs), (style_text, langs)
    assert multi is expect_multi, (style_text, langs, multi)


def test_english_plural_vocal_cues_detect_alongside_non_english_lyrics() -> None:
    zh_lyrics = "[Verse 1]\n你推开门的那一刻\n时间忽然停在半空\n"
    for cue in ("English vocalists", "English singers", "English voices"):
        langs, multi = tuning.detect_languages(lyrics_text=zh_lyrics, style_text=cue)
        assert {"en", "zh"} <= set(langs), (cue, langs)
        assert multi is True, cue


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
        "Interlude: Quartet",
        "Interlude: Trio",
        "Bridge - Jazz Trio",
    ],
)
def test_unseen_instrumental_and_interlude_ensemble_headers_stay_solo(header: str) -> None:
    prof = tuning.profile_track(
        lyrics_text=f"[Verse 1]\nLantern light across the harbor\n\n[{header}]\n\n[Chorus]\nStay\n",
        style_text="Music style: Warm solo vocal ballad.\n",
    )
    assert prof.vocal_mode == "solo", header


@pytest.mark.parametrize(
    "header",
    [
        "Chorus: Ensemble",
        "Chorus: Ensemble, explosive finish",
        "Chorus 2: Full Ensemble, soaring",
        "Bridge: Group, clapping",
        "Chorus: Trio, a cappella",
        "Chorus: Quartet, soaring",
        "Final Chorus: Ensemble",
        "Estribillo: Ensemble",
        "Soneo: Ensemble",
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


def test_same_gender_duets_and_call_and_response_respect_two_singer_and_acoustic_evidence() -> None:
    # Solo singer with instrument or crowd call-and-response stays solo
    solo_inst_cr = tuning.profile_track(
        lyrics_text="[Verse 1]\nWalking down the avenue\n",
        style_text="Funk soul with vocal and brass call-and-response groove, female lead vocal",
    )
    assert solo_inst_cr.vocal_mode == "solo"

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
    # Acoustic two-register vocal_turns upgrades unspecified-gender call-and-response to duet.
    acoustic_duet = tuning.profile_track(
        lyrics_text="[Verse 1]\nCalling across the room\n",
        style_text="Classic soul groove with call-and-response chorus",
        analysis=duet_analysis,
    )
    assert acoustic_duet.vocal_mode == "duet"

    # Explicit same-gender duets and plural "female singers" with 2-voice vocal_turns stay duet.
    for style_text in (
        "Two female singers trading verses over warm Rhodes",
        "Two male singers in harmony",
        "Female singers trading bars over funky drums",
    ):
        prof = tuning.profile_track(
            lyrics_text="[Verse 1]\nBack and forth across the stage\n",
            style_text=style_text,
            analysis=duet_analysis,
        )
        assert prof.vocal_mode == "duet", style_text


def test_zero_dictionary_parsers_stay_linear_time_under_adversarial_whitespace() -> None:
    # Budgets are generous on purpose: the linear parsers finish in ~0.1 s locally, while a
    # quadratic regression on these 100 KB+ inputs takes minutes. Tight wall-clock limits
    # failed on loaded shared CI runners without any regression.
    huge_style = ("baritone " + " " * 50_000 + "guitar, " + "french " + " " * 50_000 + "horn ") * 2
    t0 = time.perf_counter()
    tuning.profile_track(lyrics_text="[Verse 1]\nHello world\n", style_text=huge_style)
    assert (time.perf_counter() - t0) < 3.0

    # Section-tag ReDoS regression check (previously quadratic on "[Chorus   ...   x]")
    huge_tag = "Chorus" + (" " * 50_000) + "x"
    t1 = time.perf_counter()
    assert tuning._is_vocal_group_section_tag(huge_tag) is False
    assert (time.perf_counter() - t1) < 1.0

    # Repeated parenthesized language payload must stay strictly O(n) (no slice DoS).
    huge_paren_lang = ("a " * 6_000) + ("(french) " * 6_000)
    t2 = time.perf_counter()
    assert tuning._has_contextual_language_cue(huge_paren_lang, "french") is False
    assert (time.perf_counter() - t2) < 1.0
