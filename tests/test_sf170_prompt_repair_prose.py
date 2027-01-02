# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for SF-170: prompt_repair prose preservation.

Verifies:
1. Dotted abbreviations (``a.m.``, ``p.m.``, ``a.k.a.``, ``e.g.``, ``i.e.``,
   ``U.S.A.``, ``A.I.``, ``St.``) are neither flagged nor corrupted by
   ``_clean_grammar`` / ``lint_shot_prompts``, while genuine dangling articles
   and broken lowercase joins are still detected and repaired.
2. ``_strip_still_trespass`` strips framing phrases together with leading
   modifiers, trailing framing head nouns, and ``of`` linkers without leaving
   orphaned seams like ``"Sweeping of"``, ``"Low of"``, or ``"shot of"``.
3. End-to-end ``repair_manifest_prompts()`` repairs trespass cleanly in Pass A
   without triggering Pass B LLM rewrites on clean dotted-abbreviation prompts.
"""

from __future__ import annotations

import pytest

from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.planning.prompt_lint import (
    LintIssue,
    _check_common_hygiene,
    lint_shot_prompts,
)
from mvdirector.planning.prompt_repair import (
    _clean_grammar,
    _strip_still_trespass,
    repair_manifest_prompts,
)


def _make_manifest(shots: list[Shot]) -> Manifest:
    lead = Character(
        name="Elena",
        appearance="Woman in her late twenties with dark wavy hair.",
        wardrobe=[
            WardrobeState(
                id="base",
                description="Structured charcoal wool coat over an ivory turtleneck.",
                upper_body="Structured charcoal wool coat over an ivory turtleneck",
            )
        ],
    )
    return Manifest(
        title="Nocturne Study",
        duration=24.0,
        fps=24,
        character=lead,
        characters={"lead": lead},
        visual_bible=VisualBible(
            style="Cinematic 35mm film photography with natural grain.",
            lighting="Cool twilight overcast with warm sodium practicals.",
            palette="Slate blue, muted amber, weathered concrete.",
            settings=[
                SetDesign(
                    name="Train Platform",
                    description="Empty concrete commuter rail platform beneath steel canopy.",
                )
            ],
        ),
        shots=shots,
    )


def _make_shot(
    shot_id: str,
    index: int,
    *,
    shot_type: ShotType,
    framing: Framing,
    still_scene: str,
    motion_action: str = "Gentle mist drifts past timber eaves.",
    characters: list[str] | None = None,
) -> Shot:
    start = float(index * 4)
    end = start + 4.0
    return Shot(
        id=shot_id,
        index=index,
        start=start,
        end=end,
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        num_frames=97,
        type=shot_type,
        section="Verse 1",
        framing=framing,
        setting="Train Platform",
        characters=list(characters or []),
        character=characters[0] if characters else None,
        lock_mouth=shot_type is ShotType.PERFORMANCE,
        still_prompt=still_scene,
        motion_prompt=motion_action,
        spec=ShotSpec(
            framing=framing,
            still_scene=still_scene,
            motion_action=motion_action,
        ),
    )


@pytest.mark.parametrize(
    "text",
    [
        "at 4 a.m., fog rolls across empty tracks.",
        "at 4 a.m.",
        "at 4 a.m.; neon flickers.",
        "at 11:30 a.m. under warm streetlamps.",
        "at 9 p.m. in the hall.",
        "At 4 A.M. under cold rain.",
        "a.k.a. Ghost stands still.",
        "e.g. brass lanterns glow.",
        "i.e. empty room.",
        "U.S.A. highway stretches ahead.",
        "A.I. terminal hums quietly.",
        "St. John bridge at dusk.",
        "Main St. at dusk.",
        "Lights glow in a.m. fog.",
        "an empty room.",
        "holding a lantern.",
    ],
)
def test_dotted_abbreviations_preserved_by_clean_grammar_and_linter(text: str) -> None:
    """Dotted abbreviations must neither trigger lint errors nor lose characters."""
    issues: list[LintIssue] = []
    _check_common_hygiene(text, shot_id="s1", modality="still", issues=issues)
    assert issues == [], f"Unexpected lint issues for {text!r}: {issues}"
    assert _clean_grammar(text) == text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("standing in a.", "standing."),
        ("holding a.", "holding."),
        ("walking with.", "walking."),
        ("standing with, calm.", "standing, calm."),
        ("real dangling a, b.", "real dangling, b."),
        ("looking at the; silence.", "looking. Silence."),
        ("Slow push-in-in. broken join.", "Slow push-in. Broken join."),
    ],
)
def test_genuine_dangling_articles_and_broken_joins_still_flagged_and_cleaned(
    raw: str, expected: str
) -> None:
    """Real dangling articles, orphan prepositions, and lowercase joins remain caught."""
    issues: list[LintIssue] = []
    _check_common_hygiene(raw, shot_id="s1", modality="still", issues=issues)
    assert issues, f"Expected lint issue for broken input {raw!r}"

    repaired = _clean_grammar(raw)
    assert repaired == expected

    post_issues: list[LintIssue] = []
    _check_common_hygiene(repaired, shot_id="s1", modality="still", issues=post_issues)
    assert post_issues == [], f"Residual lint issues after cleaning {raw!r}: {post_issues}"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Sweeping wide shot of a monumental empty stadium.",
            "A monumental empty stadium.",
        ),
        (
            "Low wide shot of geometric concrete bridge piers.",
            "Geometric concrete bridge piers.",
        ),
        (
            "Low-angle wide shot of geometric concrete bridge piers.",
            "Geometric concrete bridge piers.",
        ),
        (
            "Low angle wide shot of geometric concrete bridge piers.",
            "Geometric concrete bridge piers.",
        ),
        (
            "Low medium shot of geometric concrete bridge piers.",
            "Geometric concrete bridge piers.",
        ),
        (
            "Tight close-up shot of weathered hands on strings.",
            "Weathered hands on strings.",
        ),
        (
            "High-angle wide shot of sunlit coastal dunes.",
            "Sunlit coastal dunes.",
        ),
        (
            "High-angle full-body shot of a dancer leaping across slate tiles.",
            "A dancer leaping across slate tiles.",
        ),
        (
            "Dramatic medium shot of a cellist tuning on stage.",
            "A cellist tuning on stage.",
        ),
        (
            "Dramatic chest-up shot of a drummer raising drumsticks.",
            "A drummer raising drumsticks.",
        ),
        (
            "Tight waist-up framing of a trumpeter inhaling before a solo.",
            "A trumpeter inhaling before a solo.",
        ),
        (
            "A sweeping wide shot of rain-slicked rooftops at dusk.",
            "Rain-slicked rooftops at dusk.",
        ),
        (
            "An intimate close-up of weathered hands.",
            "Weathered hands.",
        ),
        (
            "Extreme wide shot of a lone lantern on a pier.",
            "A lone lantern on a pier.",
        ),
        (
            "Establishing wide shot of an empty boardwalk.",
            "An empty boardwalk.",
        ),
        (
            "Medium close-up shot of a drummer pausing.",
            "A drummer pausing.",
        ),
        (
            "Close-up of weathered hands holding brass keys.",
            "Weathered hands holding brass keys.",
        ),
        (
            "Wide shot of empty train tracks at 4 a.m., fog curling.",
            "Empty train tracks at 4 a.m., fog curling.",
        ),
        (
            "Sweeping wide shot of 4 a.m. traffic.",
            "4 a.m. traffic.",
        ),
        (
            "From a wide shot of tall pines, mist rises.",
            "From tall pines, mist rises.",
        ),
        (
            "Performer stands in a medium wide shot of the empty warehouse.",
            "Performer stands, the empty warehouse.",
        ),
        (
            "Elena pauses inside a wide shot of the glass conservatory.",
            "Elena pauses, the glass conservatory.",
        ),
        (
            "She turns toward the camera in a close-up of her face.",
            "She turns toward the camera, her face.",
        ),
        (
            "In a close-up of her face, she smiles.",
            "Her face, she smiles.",
        ),
        (
            "Elena pauses, in a close-up of her hands.",
            "Elena pauses, her hands.",
        ),
        (
            "Elena sits by the window in a medium shot.",
            "Elena sits by the window.",
        ),
        (
            "Elena sits by the window, framed in a tight close-up.",
            "Elena sits by the window.",
        ),
        (
            "Elena stands by a wooden rail, sweeping wide shot of empty docks.",
            "Elena stands by a wooden rail, empty docks.",
        ),
        (
            "Elena smiles, sweeping wide shot of the crowd.",
            "Elena smiles, the crowd.",
        ),
        (
            "Elena leans on the rail, medium shot, watching the harbor.",
            "Elena leans on the rail, watching the harbor.",
        ),
        (
            "Elena stands on deck (dramatic medium shot).",
            "Elena stands on deck.",
        ),
        (
            "Elena stands (sweeping wide shot of empty docks).",
            "Elena stands (empty docks).",
        ),
        (
            "Elena walks (in a wide shot) under amber lamps.",
            "Elena walks under amber lamps.",
        ),
        (
            "Elena walks (captured in a wide shot) under amber lamps.",
            "Elena walks under amber lamps.",
        ),
        (
            "Elena walks (wide shot, under amber lamps).",
            "Elena walks (under amber lamps).",
        ),
        (
            "Elena walks (dramatic wide shot, dimly lit).",
            "Elena walks (dimly lit).",
        ),
        (
            "Elena walks ((wide shot)) under amber lamps.",
            "Elena walks under amber lamps.",
        ),
        (
            "Rain falls: wide shot.",
            "Rain falls.",
        ),
        (
            "A monitor displays a close-up of static.",
            "A monitor displays static.",
        ),
        (
            "Close-up, Elena adjusts her collar.",
            "Elena adjusts her collar.",
        ),
        (
            "Medium shot: Marcus leans against timber.",
            "Marcus leans against timber.",
        ),
        (
            "At 4 a.m., sweeping wide shot of empty tracks.",
            "At 4 a.m., empty tracks.",
        ),
        (
            "Empty platform at 4 a.m. Sweeping wide shot of empty tracks.",
            "Empty platform at 4 a.m. Empty tracks.",
        ),
        (
            "Wide shot close-up of a performer on a pier.",
            "A performer on a pier.",
        ),
        (
            "Sweeping wide shot of a dusty plaza. "
            "Tight close-up shot of weathered hands on a guitar.",
            "A dusty plaza. Weathered hands on a guitar.",
        ),
        (
            "Wide shot.",
            "",
        ),
        (
            "Medium close-up of the guitarist, extreme wide of the valley behind.",
            "The guitarist, the valley behind.",
        ),
        (
            "The singer close-up, lit by neon.",
            "The singer, lit by neon.",
        ),
        (
            "Maya close-up, eyes shut, rain streaks the window.",
            "Maya, eyes shut, rain streaks the window.",
        ),
        (
            "The dancer spins wide shot under amber lamps.",
            "The dancer spins under amber lamps.",
        ),
        (
            "Rain-soaked young dancer close-up of hands gripping the rail.",
            "Rain-soaked young dancer, hands gripping the rail.",
        ),
        (
            "Two dancers sync moves close-up of their feet.",
            "Two dancers sync moves, their feet.",
        ),
        (
            "The dancer close-up of hands gripping the rail.",
            "The dancer, hands gripping the rail.",
        ),
        (
            "Young dancer close-up of hands gripping the rail.",
            "Young dancer, hands gripping the rail.",
        ),
        (
            "The guitarist plays, Maya close-up of his hands.",
            "The guitarist plays, Maya, his hands.",
        ),
        (
            "He watches (Maya close-up, eyes shut).",
            "He watches (Maya, eyes shut).",
        ),
        (
            "He watches (Maya close-up of hands).",
            "He watches (Maya, hands).",
        ),
        (
            "Elena watches (the singer close-up, eyes shut).",
            "Elena watches (the singer, eyes shut).",
        ),
        (
            "(Sweeping wide shot of the coast)",
            "(the coast)",
        ),
        # Locative & prepositional noun phrases directly before framing terms must stay intact.
        (
            "Maya sits in the car close-up, crying.",
            "Maya sits in the car, crying.",
        ),
        (
            "The dancer on the stage wide shot, spinning.",
            "The dancer on the stage, spinning.",
        ),
        (
            "Kenji stands by a window close-up, rain streaking.",
            "Kenji stands by a window, rain streaking.",
        ),
        (
            "The band under the bridge wide shot plays loud.",
            "The band under the bridge plays loud.",
        ),
        (
            "She waits at the station medium shot, holding a ticket.",
            "She waits at the station, holding a ticket.",
        ),
        (
            "The boy with a kite wide shot runs.",
            "The boy with a kite runs.",
        ),
        (
            "Lights flicker in the club close-up.",
            "Lights flicker in the club.",
        ),
        (
            "Hands of the pianist close-up, moving fast.",
            "Hands of the pianist, moving fast.",
        ),
        (
            "Maya sits in the car close-up of her trembling hands.",
            "Maya sits in the car, her trembling hands.",
        ),
        # Possessive before "<framing> of": strip framing term only without injecting a stray comma.
        (
            "Maya's close-up of the guitar glows.",
            "Maya's of the guitar glows.",
        ),
        (
            "Maya\u2019s close-up of the guitar glows.",
            "Maya\u2019s of the guitar glows.",
        ),
        (
            "The dancers' wide shot of the stage fades.",
            "The dancers' of the stage fades.",
        ),
        (
            "The dancers\u2019 wide shot of the stage fades.",
            "The dancers\u2019 of the stage fades.",
        ),
        (
            "Dancers' wide shot of the stage fades.",
            "Dancers' of the stage fades.",
        ),
        # in/inside/framed + of wrappers and dash-preceded seams.
        (
            "Inside an extreme close-up of the ring, sparks fly.",
            "The ring, sparks fly.",
        ),
        (
            "Framed in a tight close-up of his eyes, tears fall.",
            "His eyes, tears fall.",
        ),
        (
            "In the close-up of her face, she smiles.",
            "Her face, she smiles.",
        ),
        (
            "The singer in the close-up of the poster smiles.",
            "The singer in the of the poster smiles.",
        ),
        (
            "Maya whispers (in a close-up of her lips) softly.",
            "Maya whispers (her lips) softly.",
        ),
        (
            "Elena pauses \u2014 in a close-up of her hands.",
            "Elena pauses \u2014 her hands.",
        ),
        # Attributive framing modifiers before a head noun must keep "<prep> <article>".
        (
            "Maya sings into a close-up mic.",
            "Maya sings into a mic.",
        ),
        (
            "She sits in the close-up booth, waiting.",
            "She sits in the booth, waiting.",
        ),
        (
            "He stares at a wide shot poster on the wall.",
            "He stares at a poster on the wall.",
        ),
        (
            "The photographer in a close-up lens reflection smiles.",
            "The photographer in a lens reflection smiles.",
        ),
        (
            "She sings to the close-up camera.",
            "She sings to the camera.",
        ),
        (
            "He points at a medium shot monitor.",
            "He points at a monitor.",
        ),
        (
            "Under the extreme close-up lamp, she reads.",
            "Under the lamp, she reads.",
        ),
        # Phrase-ending prepositional wrappers (delimiter or following preposition) still strip.
        (
            "Maya runs in a wide shot across the bridge.",
            "Maya runs across the bridge.",
        ),
        (
            "Framed in a tight close-up, Maya whispers.",
            "Maya whispers.",
        ),
        (
            "In a wide shot, the city glows.",
            "The city glows.",
        ),
        (
            "Maya, in the wide shot, runs.",
            "Maya, runs.",
        ),
        # Non-in/inside prepositions with direct article + framing + of keep the preposition.
        (
            "Under an extreme close-up of her lips, the words form.",
            "Under her lips, the words form.",
        ),
    ],
)
def test_strip_still_trespass_eliminates_orphaned_modifier_of_seams(
    raw: str, expected: str
) -> None:
    """Stripping framing phrases must leave grammatically clean prose across arbitrary modifiers."""
    repaired = _strip_still_trespass(raw, is_closeup_singer=False)
    assert repaired == expected
    if repaired:
        issues: list[LintIssue] = []
        _check_common_hygiene(repaired, shot_id="s1", modality="still", issues=issues)
        assert issues == [], f"Lint issues on repaired text {repaired!r}: {issues}"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "A sweeping cloak trails across the marble floor.",
            "A sweeping cloak trails across the marble floor.",
        ),
        (
            "Low clouds drift over the silent bay.",
            "Low clouds drift over the silent bay.",
        ),
        (
            "The portrait of a violinist hangs on the brick wall.",
            "The portrait of a violinist hangs on the brick wall.",
        ),
        (
            "Low angle shot of geometric concrete bridge piers.",
            "Low angle shot of geometric concrete bridge piers.",
        ),
        (
            "High-angle aerial shot of sunlit coastal dunes.",
            "High-angle aerial shot of sunlit coastal dunes.",
        ),
        (
            "Elena's close-up portrait hangs on the wall.",
            "Elena's portrait hangs on the wall.",
        ),
        (
            "His head-and-shoulders silhouette catches amber light.",
            "His silhouette catches amber light.",
        ),
    ],
)
def test_strip_still_trespass_negative_boundaries_preserve_meaning(raw: str, expected: str) -> None:
    """Benign modifiers, possessives, and non-trespass nouns must not be corrupted."""
    assert _strip_still_trespass(raw, is_closeup_singer=False) == expected


class _FailIfCalledLLM:
    """Stub LLM proving Pass B is not triggered for clean Pass A or abbreviation prompts."""

    def generate(self, *args: object, **kwargs: object) -> str:
        raise AssertionError("Pass B LLM should not be invoked when Pass A resolves all errors")


def test_repair_manifest_prompts_end_to_end_preserves_abbreviations_and_cleans_seams() -> None:
    """End-to-end Pass A cleans framing seams & preserves dotted abbreviations with zero lint."""
    s1 = _make_shot(
        "s1",
        0,
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        still_scene=(
            "Sweeping wide shot of a monumental empty stadium at 4 a.m., "
            "fog curling over concrete tiers."
        ),
    )
    s2 = _make_shot(
        "s2",
        1,
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        still_scene=(
            "Low-angle wide shot of geometric concrete bridge piers at 11:30 a.m. "
            "under pale winter light."
        ),
    )
    s3 = _make_shot(
        "s3",
        2,
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        still_scene=(
            "Empty rail platform at 4 a.m., sodium lamps reflecting off wet timber "
            "near St. John bridge."
        ),
    )
    s4 = _make_shot(
        "s4",
        3,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_scene=(
            "Tight close-up shot of chalk-dusted fingers on cello strings in warm lamp glow."
        ),
        motion_action="Fingers press gently along the strings as bow hair glints.",
        characters=["lead"],
    )
    manifest = _make_manifest([s1, s2, s3, s4])

    # Shot 3 must already pass lint cleanly before repair (no false-positive on "4 a.m.").
    s3_pre_issues = lint_shot_prompts(
        manifest,
        s3,
        still_prompt=prompts.compose_still_prompt(manifest, s3),
        motion_prompt=prompts.compose_motion_prompt(manifest, s3),
    )
    assert not any(
        i.rule in ("broken_scrubber_grammar", "orphaned_prepositional_fragment")
        for i in s3_pre_issues
    ), f"Unexpected pre-lint issues on clean 4 a.m. shot: {s3_pre_issues}"

    report = repair_manifest_prompts(
        manifest,
        llm=_FailIfCalledLLM(),  # type: ignore[arg-type]
        include_bible=False,
        include_asset_prompts=False,
    )

    assert "s1" in report.pass_a_repaired_shot_ids
    assert "s2" in report.pass_a_repaired_shot_ids
    assert "s4" in report.pass_a_repaired_shot_ids
    assert "s3" not in report.pass_a_repaired_shot_ids
    assert report.llm_rounds_used == 0

    assert s1.spec is not None and s1.spec.still_scene == (
        "A monumental empty stadium at 4 a.m., fog curling over concrete tiers."
    )
    assert s2.spec is not None and s2.spec.still_scene == (
        "Geometric concrete bridge piers at 11:30 a.m. under pale winter light."
    )
    assert s3.spec is not None and s3.spec.still_scene == (
        "Empty rail platform at 4 a.m., sodium lamps reflecting off wet timber "
        "near St. John bridge."
    )
    assert s4.spec is not None and s4.spec.still_scene == (
        "Chalk-dusted fingers on cello strings in warm lamp glow."
    )

    # Both mirrored still_prompt and composed render prompt must contain zero corrupted fragments.
    for shot in (s1, s2, s3, s4):
        composed = prompts.compose_still_prompt(manifest, shot)
        for text in (shot.still_prompt, composed):
            assert "4.m." not in text
            assert "11:30.m." not in text
            assert "Sweeping of" not in text
            assert "Low-angle of" not in text
            assert "Low of" not in text
            assert "shot of" not in text.lower()
    assert "4 a.m." in s1.still_prompt
    assert "4 a.m." in prompts.compose_still_prompt(manifest, s1)
    assert "11:30 a.m. under" in s2.still_prompt
    assert "11:30 a.m." in prompts.compose_still_prompt(manifest, s2)
    assert "4 a.m.," in s3.still_prompt
    assert "4 a.m.," in prompts.compose_still_prompt(manifest, s3)

    remaining_grammar_or_trespass = [
        i
        for i in report.final_lint.issues
        if i.rule
        in (
            "broken_scrubber_grammar",
            "orphaned_prepositional_fragment",
            "prose_axis_trespass",
        )
    ]
    assert remaining_grammar_or_trespass == [], (
        f"Unexpected final lint issues: {remaining_grammar_or_trespass}"
    )
