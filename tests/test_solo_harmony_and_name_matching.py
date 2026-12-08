# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for solo-harmony diarization and compound character-name matching."""

from __future__ import annotations

import numpy as np

from mvdirector.audio import analysis as audio_mod
from mvdirector.config import VideoConfig
from mvdirector.models import (
    BOTH_VOICES,
    Analysis,
    AudioSlice,
    Character,
    LyricLine,
    Manifest,
    Shot,
    ShotType,
    TimeSpan,
    VocalTurn,
)
from mvdirector.planning import planner, segmenter

SR = audio_mod.ANALYSIS_SR


def _harmonic_voice(t: np.ndarray, f0: float, rolloff: float = 1.2) -> np.ndarray:
    sig = np.zeros_like(t, dtype=np.float64)
    for k in range(1, 10):
        sig += (1.0 / (k**rolloff)) * np.sin(2.0 * np.pi * k * f0 * t)
    peak = max(float(np.max(np.abs(sig))), 1e-9)
    return (0.45 * sig / peak).astype(np.float32)


def _solo_with_harmonized_chorus() -> np.ndarray:
    """Single vocalist singing solo verses plus a self-harmonized chorus (no second solo voice)."""
    seconds = 16.0
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    samples = np.zeros_like(t, dtype=np.float32)
    verse1 = (t >= 0.5) & (t < 4.5)
    chorus = (t >= 5.0) & (t < 10.0)
    verse2 = (t >= 10.5) & (t < 15.0)
    samples[verse1] = _harmonic_voice(t[verse1], 240.0, rolloff=1.1)
    # Layered third/fifth harmony on the chorus over the same lead register.
    samples[chorus] = 0.65 * (
        _harmonic_voice(t[chorus], 240.0, rolloff=1.1)
        + _harmonic_voice(t[chorus], 360.0, rolloff=1.1)
    )
    samples[verse2] = _harmonic_voice(t[verse2], 248.0, rolloff=1.1)
    return samples


def test_detect_vocal_turns_ignores_solo_harmony_layering_by_default() -> None:
    samples = _solo_with_harmonized_chorus()

    # Default analysis mode returns [] because there is only one solo vocalist (no voice_2).
    assert audio_mod.detect_vocal_turns(samples, SR) == []

    # Prepare's neutral layering probe explicitly opts in and sees voice_1 + both.
    layered = audio_mod.detect_vocal_turns(samples, SR, include_single_voice_polyphony=True)
    voices = {t.voice for t in layered}
    assert "voice_1" in voices
    assert BOTH_VOICES in voices
    assert "voice_2" not in voices

    # Explicit multi-singer section tags (force_two_voices=True) also retain voice_1 + both.
    forced = audio_mod.detect_vocal_turns(samples, SR, force_two_voices=True)
    assert BOTH_VOICES in {t.voice for t in forced}


def test_detect_vocal_turns_preserves_pure_harmony_ensemble() -> None:
    """A choir or close-harmony ensemble with continuous polyphony still reports 'both'."""
    seconds = 8.0
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    samples = np.zeros_like(t, dtype=np.float32)
    seg = (t >= 0.5) & (t < 7.5)
    samples[seg] = 0.65 * (
        _harmonic_voice(t[seg], 130.0, rolloff=1.7) + _harmonic_voice(t[seg], 330.0, rolloff=0.8)
    )
    turns = audio_mod.detect_vocal_turns(samples, SR)
    assert turns
    assert all(turn.voice == BOTH_VOICES for turn in turns)


def test_singer_handoffs_ignore_single_voice_harmony_transitions() -> None:
    bars = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
    solo_harmony = Analysis(
        duration=16.0,
        tempo_bpm=120.0,
        beats=[float(i) * 0.5 for i in range(32)],
        bars=bars,
        bar_intensity=[0.5] * len(bars),
        vocal_windows=[TimeSpan(start=0.5, end=15.0)],
        vocal_turns=[
            VocalTurn(start=0.5, end=4.5, voice="voice_1", median_f0_hz=250.0),
            VocalTurn(start=4.8, end=10.0, voice=BOTH_VOICES, median_f0_hz=None),
            VocalTurn(start=10.3, end=15.0, voice="voice_1", median_f0_hz=255.0),
        ],
    )
    assert segmenter._singer_handoff_windows(solo_harmony) == []
    assert (
        segmenter._handoff_cuts(solo_harmony, VideoConfig(cut_mode="phrases"), snap_sections=True)
        == []
    )

    # Real two-voice acoustic duet still creates handoff windows.
    real_duet = solo_harmony.model_copy(
        update={
            "vocal_turns": [
                VocalTurn(start=0.5, end=4.5, voice="voice_1", median_f0_hz=135.0),
                VocalTurn(start=4.8, end=10.0, voice="voice_2", median_f0_hz=290.0),
                VocalTurn(start=10.3, end=15.0, voice=BOTH_VOICES, median_f0_hz=None),
            ]
        }
    )
    assert len(segmenter._singer_handoff_windows(real_duet)) == 2

    # Explicit multi-singer lyric section tags still create handoffs even without voice_2.
    tagged = solo_harmony.model_copy(
        update={
            "lyric_tags_inferred": False,
            "lyric_lines": [
                LyricLine(text="First line", section="Verse 1: Maya", start=0.5, end=4.5),
                LyricLine(text="Chorus line", section="Chorus: Both", start=5.0, end=10.0),
            ],
        }
    )
    assert len(segmenter._singer_handoff_windows(tagged)) == 1


def test_resolve_shot_singers_and_slice_mutes_guard_single_voice_plus_both() -> None:
    cast = {
        "lead": Character(name="Maya", appearance="20s female vocalist"),
        "echo": Character(name="Young Maya", appearance="9-year-old child memory figure"),
    }
    layered_solo = Analysis(
        duration=20.0,
        tempo_bpm=120.0,
        beats=[],
        bars=[],
        bar_intensity=[],
        vocal_windows=[TimeSpan(start=0.0, end=18.0)],
        vocal_turns=[
            VocalTurn(start=0.0, end=8.0, voice="voice_1", median_f0_hz=265.0),
            VocalTurn(start=8.0, end=14.0, voice=BOTH_VOICES, median_f0_hz=None),
            VocalTurn(start=14.0, end=18.0, voice="voice_1", median_f0_hz=270.0),
        ],
    )
    chorus_ls = Shot(
        id="s002",
        index=1,
        start=8.0,
        end=12.0,
        type=ShotType.LIPSYNC,
        section="Chorus",
        character="lead",
        characters=["lead"],
        singers=["lead"],
        audio_slice=AudioSlice(
            path="assets/audio/s002.wav", start=7.75, end=12.25, head_handle=0.25
        ),
        num_frames=97,
    )
    chorus_perf = chorus_ls.model_copy(update={"id": "s003", "type": ShotType.PERFORMANCE})

    # Untagged chorus on a voice_1 + both track never drafts the non-singing cast member.
    assert planner._resolve_shot_singers(chorus_ls, layered_solo, cast, voice_map={}) == ["lead"]
    assert planner._resolve_shot_singers(chorus_perf, layered_solo, cast, voice_map={}) == []

    # Slice muting does not clip the solo singer's head handle at the voice_1 -> both boundary.
    solo_manifest = Manifest(
        title="Test", duration=20.0, fps=24, characters=cast, shots=[chorus_ls]
    )
    planner._populate_slice_mutes(solo_manifest, layered_solo, voice_map={})
    assert chorus_ls.audio_slice.mute_spans == []

    # Real two-voice duet still recruits both singers on untagged chorus and mutes foreign handles.
    real_duet = layered_solo.model_copy(
        update={
            "vocal_turns": [
                VocalTurn(start=0.0, end=8.0, voice="voice_1", median_f0_hz=130.0),
                VocalTurn(start=8.0, end=14.0, voice=BOTH_VOICES, median_f0_hz=None),
                VocalTurn(start=14.0, end=18.0, voice="voice_2", median_f0_hz=290.0),
            ]
        }
    )
    duet_map = {"voice_1": "lead", "voice_2": "echo"}
    assert planner._resolve_shot_singers(chorus_ls, real_duet, cast, voice_map=duet_map) == [
        "lead",
        "echo",
    ]
    duet_shot = chorus_ls.model_copy(
        deep=True,
        update={"characters": ["lead", "echo"], "singers": ["lead", "echo"]},
    )
    duet_manifest = Manifest(
        title="Duet", duration=20.0, fps=24, characters=cast, shots=[duet_shot]
    )
    planner._populate_slice_mutes(duet_manifest, real_duet, voice_map=duet_map)
    assert any(span.start <= 7.76 and span.end >= 7.99 for span in duet_shot.audio_slice.mute_spans)


def test_characters_in_text_prefers_longest_non_overlapping_match() -> None:
    cast = {
        "maya": Character(name="Maya", appearance="adult vocalist"),
        "young_maya": Character(name="Young Maya", appearance="child memory"),
        "older_maya": Character(name="Older Maya", appearance="elderly narrator"),
    }

    # Solo mentions of compound names must never falsely include the shorter base character.
    assert planner._characters_in_text(
        "Wide shot. Young Maya sprints across the wet field.", cast, proper_noun_only=True
    ) == ["young_maya"]
    assert planner._characters_in_text(
        "Close-up of Older Maya folding a letter by candlelight.", cast, proper_noun_only=True
    ) == ["older_maya"]

    # When both characters truly appear, both are returned in order of appearance.
    assert planner._characters_in_text(
        "Maya watches Young Maya from across the courtyard.", cast, proper_noun_only=True
    ) == ["maya", "young_maya"]
    assert planner._characters_in_text(
        "Young Maya turns toward Maya in the rain.", cast, proper_noun_only=True
    ) == ["young_maya", "maya"]

    # Three-level nesting chain resolves cleanly to the longest matching character.
    chain_cast = {
        "kai": Character(name="Kai"),
        "little_kai": Character(name="Little Kai"),
        "little_kai_jr": Character(name="Little Kai Jr"),
    }
    assert planner._characters_in_text(
        "Little Kai Jr laughs on the pier.", chain_cast, proper_noun_only=True
    ) == ["little_kai_jr"]
    assert planner._characters_in_text(
        "Little Kai waves at Kai.", chain_cast, proper_noun_only=True
    ) == ["little_kai", "kai"]


def test_characters_in_text_handles_epithets_diacritics_and_non_latin_overlap() -> None:
    # Epithet overlap ("Aria (The Navigator)" vs "The Navigator").
    epithet_cast = {
        "aria": Character(name="Aria (The Navigator)"),
        "nav": Character(name="The Navigator"),
    }
    assert planner._characters_in_text(
        "Aria (The Navigator) charts the horizon.", epithet_cast, proper_noun_only=True
    ) == ["aria"]
    assert planner._characters_in_text(
        "The Navigator stands alone at the helm.", epithet_cast, proper_noun_only=True
    ) == ["nav"]

    # Accented Latin (both NFC and NFD) with ASCII character definitions.
    diacritic_cast = {
        "jose": Character(name="Jose"),
        "joven_jose": Character(name="Joven Jose"),
    }
    assert planner._characters_in_text("Verso 1: Joven José", diacritic_cast) == ["joven_jose"]
    assert planner._characters_in_text("Verso 1: Joven Jose\u0301", diacritic_cast) == [
        "joven_jose"
    ]
    assert planner._characters_in_text("Coro: José y Joven José", diacritic_cast) == [
        "jose",
        "joven_jose",
    ]

    # Non-Latin CJK overlap.
    cjk_cast = {
        "sakura": Character(name="さくら"),
        "young_sakura": Character(name="幼いさくら"),
    }
    assert planner._characters_in_text("幼いさくらが走る", cjk_cast, proper_noun_only=True) == [
        "young_sakura"
    ]
    assert planner._characters_in_text(
        "さくらが幼いさくらを見つめる", cjk_cast, proper_noun_only=True
    ) == ["sakura", "young_sakura"]

    # Lowercase common-word guard remains intact when proper_noun_only=True.
    common_cast = {
        "grace": Character(name="Grace"),
        "young_grace": Character(name="Young Grace"),
    }
    assert (
        planner._characters_in_text(
            "She moves with young grace through the hall.", common_cast, proper_noun_only=True
        )
        == []
    )
    assert planner._characters_in_text(
        "Young Grace dances with grace.", common_cast, proper_noun_only=True
    ) == ["young_grace"]


def test_fix_mismatched_singer_prompt_replaces_compound_and_epithet_names() -> None:
    cast = {
        "maya": Character(name="Maya"),
        "young_maya": Character(name="Young Maya"),
    }
    shot = Shot(
        id="s010",
        index=0,
        start=0.0,
        end=3.0,
        type=ShotType.LIPSYNC,
        still_prompt="Medium close-up of Young Maya singing under warm lamps.",
        motion_prompt="Young Maya sings softly toward camera.",
        audio_slice=AudioSlice(path="assets/audio/s010.wav", start=0.0, end=3.0, head_handle=0.0),
        num_frames=73,
    )
    planner._fix_mismatched_singer_prompt(shot, "maya", cast)
    assert shot.still_prompt == "Medium close-up of Maya singing under warm lamps."
    assert shot.motion_prompt == "Maya sings softly toward camera."

    # Longer epithet token is replaced before its shorter base name.
    epithet_cast = {
        "lead": Character(name="Devon"),
        "guide": Character(name="Aria (The Navigator)"),
    }
    shot2 = Shot(
        id="s011",
        index=1,
        start=3.0,
        end=6.0,
        type=ShotType.LIPSYNC,
        still_prompt="Close-up of Aria (The Navigator) singing on deck.",
        motion_prompt="Aria (The Navigator) leans into the mic.",
        audio_slice=AudioSlice(path="assets/audio/s011.wav", start=3.0, end=6.0, head_handle=0.0),
        num_frames=73,
    )
    planner._fix_mismatched_singer_prompt(shot2, "lead", epithet_cast)
    assert shot2.still_prompt == "Close-up of Devon singing on deck."
    assert shot2.motion_prompt == "Devon leans into the mic."

    # Single-pass replacement never double-replaces when target contains wrong_id's token.
    shot3 = Shot(
        id="s012",
        index=2,
        start=6.0,
        end=9.0,
        type=ShotType.LIPSYNC,
        still_prompt="Close-up of Maya singing under streetlights.",
        motion_prompt="Maya looks at Young Maya and sings.",
        audio_slice=AudioSlice(path="assets/audio/s012.wav", start=6.0, end=9.0, head_handle=0.0),
        num_frames=73,
    )
    planner._fix_mismatched_singer_prompt(shot3, "young_maya", cast)
    assert shot3.still_prompt == "Close-up of Young Maya singing under streetlights."
    assert shot3.motion_prompt == "Young Maya looks at Young Maya and sings."

    # NFD combining marks trailing a replaced name are consumed cleanly (no stray accent).
    nfd_cast = {
        "lead": Character(name="Maria"),
        "joven_jose": Character(name="Joven Jose"),
    }
    shot4 = Shot(
        id="s013",
        index=3,
        start=9.0,
        end=12.0,
        type=ShotType.LIPSYNC,
        still_prompt="Close-up of Joven Jose\u0301 singing softly.",
        motion_prompt="Joven José sways to the beat.",
        audio_slice=AudioSlice(path="assets/audio/s013.wav", start=9.0, end=12.0, head_handle=0.0),
        num_frames=73,
    )
    planner._fix_mismatched_singer_prompt(shot4, "lead", nfd_cast)
    assert shot4.still_prompt == "Close-up of Maria singing softly."
    assert shot4.motion_prompt == "Maria sways to the beat."


def test_characters_in_text_handles_leading_punctuation_and_large_prompt_stress() -> None:
    cast = {
        "quoted": Character(name='"Red" Vance'),
        "maya": Character(name="Maya"),
        "young_maya": Character(name="Young Maya"),
    }
    assert planner._characters_in_text(
        '"Red" Vance enters the room.', cast, proper_noun_only=True
    ) == ["quoted"]
    assert (
        planner._characters_in_text('"red" vance enters the room.', cast, proper_noun_only=True)
        == []
    )
    # High-volume repeated mentions stay fast and accurate (no quadratic blowup).
    big_prompt = "Young Maya and Maya walk past the pier. " * 2500
    assert planner._characters_in_text(big_prompt, cast, proper_noun_only=True) == [
        "young_maya",
        "maya",
    ]
