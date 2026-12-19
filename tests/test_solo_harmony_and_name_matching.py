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


def test_descriptive_role_mentions_matches_unique_titles_and_guards_false_positives() -> None:
    cast = {
        "lead": Character(name="Elena, the night singer", appearance="Woman in dark coat."),
        "stranger": Character(name="The Masked Stranger", appearance="Tall man in wool overcoat."),
        "violinist": Character(name="The Old Violinist", appearance="Elderly man with spectacles."),
        "guitar": Character(name="Lead Guitarist", appearance="Young woman with denim jacket."),
        "scenic_name": Character(name="The Silver River", appearance="Stylized spirit figure."),
        "honorific": Character(name="Mr. Turner", appearance="Man in tweed vest."),
        "proper": Character(name="Rose Martin", appearance="Woman in linen shirt."),
    }

    # Definite-article and possessive shortened role references match unambiguously.
    assert planner._descriptive_role_mentions(
        "Past the stranger's shoulder, Elena turns toward the doorway.", cast
    ) == ["stranger"]
    assert planner._descriptive_role_mentions(
        "The violinist bows slowly beside the guitarist under amber lamps.", cast
    ) == ["violinist", "guitar"]
    assert planner._descriptive_role_mentions(
        "This stranger pauses as that violinist lowers the bow.", cast
    ) == ["stranger", "violinist"]

    # Indefinite background extras must NOT match cast members.
    assert (
        planner._descriptive_role_mentions(
            "A stranger passes in the background; a stranger's shadow crosses the wall.", cast
        )
        == []
    )
    # Negated mentions must NOT trigger cast detection.
    assert (
        planner._descriptive_role_mentions(
            "Empty hallway with no trace of the stranger and without the old violinist's case.",
            cast,
        )
        == []
    )
    # Scenic/inanimate head nouns and honorific/proper surnames must never synthesize aliases.
    assert (
        planner._descriptive_role_mentions(
            "Mist drifts above the river while the turner wheel and the martin bird rest.", cast
        )
        == []
    )

    # Shared head nouns across two cast members are ambiguous and must not synthesize aliases.
    ambiguous = {
        "young_w": Character(name="The Young Woman", appearance="Young woman."),
        "old_w": Character(name="The Old Woman", appearance="Older woman."),
    }
    assert planner._descriptive_role_mentions("The woman glances down the stairs.", ambiguous) == []


def test_empty_scene_and_broll_respect_descriptive_role_titles() -> None:
    cast = {
        "stranger": Character(name="The Masked Stranger", appearance="Tall man in dark coat."),
        "violinist": Character(name="The Old Violinist", appearance="Man holding a violin."),
    }
    assert not planner._is_empty_scene_prompt(
        "The stranger sprints down the wet corridor toward an open door.", cast
    )
    assert not planner._is_empty_scene_prompt(
        "The violinist steps out of the archway into drifting rain.", cast
    )
    assert planner._is_empty_scene_prompt(
        "Empty wet corridor glowing faintly under dim amber wall sconces.", cast
    )
    assert planner._broll_mentions_cast(
        "Close on the violinist pausing beside the doorway.", cast
    ) == ["violinist"]
    assert (
        planner._broll_mentions_cast("Rain beads down the empty glass archway at midnight.", cast)
        == []
    )


def test_direct_manifest_shots_retains_descriptive_roles_gender_cues_and_group_cues() -> None:
    from typing import Any

    from mvdirector.config import ProjectConfig
    from mvdirector.models import SetDesign, VideoStyle, VisualBible, WardrobeState

    class _StubLLM:
        def __init__(self, items: list[dict[str, object]]) -> None:
            self._items = items

        def complete_json(self, *args: Any, schema: Any, **_kw: Any) -> Any:
            if schema.__name__ == "ShotBatchReply":
                return schema.model_validate({"shots": self._items})
            return schema.model_validate({})

    duo_analysis = Analysis(
        duration=10.0,
        tempo_bpm=120.0,
        beats=[float(i) * 0.5 for i in range(20)],
        bars=[0.0, 2.0, 4.0, 6.0, 8.0],
        bar_intensity=[0.5] * 5,
        vocal_windows=[TimeSpan(start=0.0, end=10.0)],
        lyric_lines=[
            LyricLine(start=0.0, end=10.0, text="Walk through the midnight hall", section="Verse 1")
        ],
    )
    cfg = ProjectConfig.model_validate(
        {
            "title": "Cast Consistency Regression",
            "planning": {"video_style": VideoStyle.NARRATIVE.value},
            "video": {
                "cut_mode": "bars",
                "min_clip_seconds": 2.0,
                "max_clip_seconds": 2.0,
            },
        }
    )

    # 1. Narrative duo: descriptive role title, complementary-gender pronoun, solo drop,
    #    solo role performance preservation, and negated-absence guard.
    duo_manifest = Manifest(
        title="Duo Test",
        duration=10.0,
        fps=24,
        primary_character="elena",
        characters={
            "elena": Character(
                name="Elena, the night singer",
                appearance="Slender woman with dark hair in a wool coat.",
                wardrobe=[WardrobeState(id="coat", description="Long wool coat.")],
            ),
            "stranger": Character(
                name="The Masked Stranger",
                appearance="Tall man with dark hair in a tailored suit.",
                wardrobe=[WardrobeState(id="suit", description="Tailored black suit.")],
            ),
        },
        visual_bible=VisualBible(
            style="cinematic film",
            palette="amber and slate",
            lighting="warm practical lamps",
            settings=[SetDesign(name="Corridor", is_exterior=False, description="Dim hallway.")],
        ),
    )
    duo_items = [
        {
            "id": "s001",
            "type": "performance",
            "character": "elena",
            "characters": ["elena", "stranger"],
            "setting": "Corridor",
            "still_prompt": "Over the stranger's shoulder, Elena turns away under warm lamps.",
            "motion_prompt": "She glances back and steps into the corridor.",
        },
        {
            "id": "s002",
            "type": "performance",
            "character": "elena",
            "characters": ["elena", "stranger"],
            "setting": "Corridor",
            "still_prompt": (
                "Close two-hand framing: his outstretched fingers hover beside her coat sleeve "
                "as Elena watches him."
            ),
            "motion_prompt": "He reaches closer while she holds still.",
        },
        {
            "id": "s003",
            "type": "performance",
            "character": "elena",
            "characters": ["elena", "stranger"],
            "setting": "Corridor",
            "still_prompt": "Medium shot of Elena standing alone in the rain, her eyes closed.",
            "motion_prompt": "She breathes in slowly under the streetlamp.",
        },
        {
            "id": "s004",
            "type": "performance",
            "character": "stranger",
            "characters": ["stranger"],
            "setting": "Corridor",
            "still_prompt": "The stranger sprints down the dark hallway toward an open door.",
            "motion_prompt": "He pushes forward down the corridor.",
        },
        {
            "id": "s005",
            "type": "performance",
            "character": "stranger",
            "characters": ["stranger"],
            "setting": "Corridor",
            "still_prompt": (
                "The stranger stands alone at the center of the hallway, no trace of Elena "
                "anywhere in sight."
            ),
            "motion_prompt": "He turns slowly, scanning the empty corridor.",
        },
    ]

    duo_out = planner.direct_manifest_shots(
        duo_manifest,
        cfg,
        duo_analysis,
        "[Verse 1]\nWalk through the midnight hall\n",
        "Moody film style.",
        _StubLLM(duo_items),  # type: ignore[arg-type]
    )
    by_id = {s.id: s for s in duo_out.shots}
    assert set(by_id["s001"].characters) == {"elena", "stranger"}
    assert set(by_id["s002"].characters) == {"elena", "stranger"}
    # Unmentioned opposite-gender co-star is still properly dropped on a solo shot.
    assert by_id["s003"].characters == ["elena"]
    # Solo shot referring to "the stranger" stays PERFORMANCE and keeps his reference.
    assert by_id["s004"].type is ShotType.PERFORMANCE
    assert by_id["s004"].characters == ["stranger"]
    # Negated mention ("no trace of Elena") must NOT falsely attach Elena's reference.
    assert by_id["s005"].characters == ["stranger"]

    # 2. Trio / group of singers: collective cues ("the other two", "all three", "the bassist")
    #    retain bandmates while inanimate plurals ("the two stone columns") still drop them.
    trio_analysis = Analysis(
        duration=8.0,
        tempo_bpm=120.0,
        beats=[float(i) * 0.5 for i in range(16)],
        bars=[0.0, 2.0, 4.0, 6.0],
        bar_intensity=[0.5] * 4,
        vocal_windows=[TimeSpan(start=0.0, end=8.0)],
        lyric_lines=[
            LyricLine(start=0.0, end=8.0, text="Walk through the midnight hall", section="Verse 1")
        ],
    )
    trio_manifest = Manifest(
        title="Trio Test",
        duration=8.0,
        fps=24,
        primary_character="lead",
        characters={
            "lead": Character(name="Sam", appearance="Young man in a bomber jacket."),
            "bass": Character(name="The Quiet Bassist", appearance="Tall man with sunglasses."),
            "keys": Character(name="Marco", appearance="Man in a denim shirt."),
        },
        visual_bible=VisualBible(
            style="live concert",
            palette="cobalt and gold",
            lighting="stage beams",
            settings=[SetDesign(name="Stage", is_exterior=False, description="Club stage.")],
        ),
    )
    trio_items = [
        {
            "id": "s001",
            "type": "performance",
            "character": "lead",
            "characters": ["lead", "bass", "keys"],
            "setting": "Stage",
            "still_prompt": "Sam stands center stage while the other two clap in rhythm behind.",
            "motion_prompt": "Sam nods forward as the others keep the beat.",
        },
        {
            "id": "s002",
            "type": "performance",
            "character": "lead",
            "characters": ["lead", "bass", "keys"],
            "setting": "Stage",
            "still_prompt": "All three lean into the spotlight in a tight three-shot on stage.",
            "motion_prompt": "The trio moves forward on the beat.",
        },
        {
            "id": "s003",
            "type": "performance",
            "character": "lead",
            "characters": ["lead", "bass", "keys"],
            "setting": "Stage",
            "still_prompt": (
                "Sam stands alone between the two stone columns, looking straight ahead."
            ),
            "motion_prompt": "Sam lifts his chin toward the lens.",
        },
        {
            "id": "s004",
            "type": "performance",
            "character": "lead",
            "characters": ["lead", "bass"],
            "setting": "Stage",
            "still_prompt": "Sam glances over at the bassist adjusting the strap by the amp.",
            "motion_prompt": "Sam smiles toward the side of the stage.",
        },
    ]
    trio_out = planner.direct_manifest_shots(
        trio_manifest,
        cfg,
        trio_analysis,
        "[Verse 1]\nWalk through the midnight hall\n",
        "Concert visuals.",
        _StubLLM(trio_items),  # type: ignore[arg-type]
    )
    trio_by_id = {s.id: s for s in trio_out.shots}
    assert set(trio_by_id["s001"].characters) == {"lead", "bass", "keys"}
    assert set(trio_by_id["s002"].characters) == {"lead", "bass", "keys"}
    # Inanimate "the two stone columns" must NOT falsely keep unmentioned bandmates.
    assert trio_by_id["s003"].characters == ["lead"]
    # Shortened role reference ("the bassist") keeps the secondary bandmate.
    assert set(trio_by_id["s004"].characters) == {"lead", "bass"}


def test_negated_subject_strip_keeps_following_proper_names() -> None:
    cast = {
        "lead": Character(name="Nadia", appearance="Woman in a raincoat."),
        "drifter": Character(name="The Lonely Drifter", appearance="Man in a worn poncho."),
    }
    for prompt in (
        "Without the umbrella Nadia stands in the downpour.",
        "without a coat Nadia walks the frozen pier at dawn",
        "No trace of the drifter Nadia searches the dunes.",
        "Without the Lonely Drifter Nadia dances alone in the neon arcade.",
    ):
        positive = planner._strip_negated_cast_phrases(prompt)
        assert planner._characters_in_text(positive, cast, proper_noun_only=True) == ["lead"]
        assert planner._descriptive_role_mentions(prompt, cast) == []
    # Bare negated names are still treated as absent.
    assert "Nadia" not in planner._strip_negated_cast_phrases("An empty stage without Nadia.")


def test_empty_scene_ignores_object_possessives_and_object_plural_cues() -> None:
    cast = {"lead": Character(name="Kai", appearance="Young man with a denim jacket.")}
    empty_plates = (
        "Empty car interior at night, the driver's seat vacant, rain streaking the windshield",
        "Abandoned throne room, the king's throne covered in dust and cobwebs",
        "Two empty chairs side by side on a deserted porch at sunset, nobody around",
        "Deserted chapel, rows of empty pews flanking the aisle, candles flickering",
    )
    for prompt in empty_plates:
        assert planner.is_empty_unoccupied_scene(prompt, "", cast)
        assert planner._is_empty_scene_prompt(prompt, cast)
    for prompt in (
        "Two wooden chairs placed side by side on a porch at sunset, warm light",
        "A group of tall pines sway together under a violet storm sky",
        "The driver's seat of a vintage car, rain streaking across the windshield glass",
    ):
        assert planner._is_empty_scene_prompt(prompt, cast)

    # Negative boundaries: body-part possessives and people-only plural cues stay occupied.
    for prompt in (
        "Empty corridor at night, the stranger's gloved hand resting on the rail",
        "The three of them lean against the rusted fence under sodium lights",
        "Rain falls on the quiet rooftop as the bandmates trade glances at each other",
        "A wide three-shot on the rooftop at dusk with neon reflections",
        "All three lean into the spotlight on the rain-slick rooftop at night",
        "The other two clap in rhythm on the dim warehouse floor at dusk",
    ):
        assert not planner._is_empty_scene_prompt(prompt, cast)
    for prompt in (
        "All three candles gutter on the windowsill of the quiet cabin",
        "The other two lanterns sway above the deserted dock at midnight",
    ):
        assert planner._is_empty_scene_prompt(prompt, cast)
    assert not planner.is_empty_unoccupied_scene(
        "Empty corridor at night, the stranger's gloved hand resting on the rail", "", cast
    )


def test_strip_possessive_object_owners_keeps_body_parts() -> None:
    strip = planner._strip_possessive_object_owners
    assert strip("the driver's seat vacant") == "the seat vacant"
    assert strip("a child's red swing sways") == "a red swing sways"
    assert strip("the dancer's bare shoulder glows") == "the dancer's bare shoulder glows"
    assert strip("the guard's face in shadow") == "the guard's face in shadow"
