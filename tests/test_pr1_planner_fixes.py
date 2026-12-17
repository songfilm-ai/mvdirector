# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Comprehensive regression, boundary, stress, and ReDoS tests for PR 1 planner fixes.

Covers:
- Cause #1: Framing overrides, opening-framing recognition, and non-overridable staging guards.
- Cause #2: Secondary character wardrobe advancement and conservative prompt fallback.
- Cause #3: Deterministic treatment rule-conflict detection, repair, and glitch_guard rules.
- Cause #4: Flashback/memory wardrobe backtracking and exclusive-setting fallback.
- Cause #11: Capability-driven stationary lip-sync motion constraints and Vision QC waivers.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from mvdirector.comfy.profiles import ProfileCapabilities, ProfileMetadata
from mvdirector.config import ProfileEntryConfig, ProjectConfig, RoutingConfig, RoutingRuleConfig
from mvdirector.models import (
    Analysis,
    AssetKind,
    AudioSlice,
    Character,
    CheckStatus,
    Framing,
    Manifest,
    PaletteMode,
    PropDesign,
    SectionBeat,
    SetDesign,
    Shot,
    ShotType,
    SongInterpretation,
    TimeSpan,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import glitch_guard, planner, prompts
from mvdirector.qc.common import vision_checks
from mvdirector.qc.vision import (
    DirectionBeatCheck,
    VisionJudge,
    VisionVerdict,
    evaluate_direction_beats,
)


def _make_shot(
    shot_id: str = "s001",
    *,
    index: int = 0,
    start: float = 0.0,
    duration: float = 3.0,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    section: str = "Verse 1",
    setting: str = "Subway Platform",
    still_prompt: str = "Medium shot of Maya standing on the quiet platform.",
    motion_prompt: str = "Slow push-in as Maya breathes softly.",
    camera_angle: str = "eye-level three-quarter",
    camera_side: str = "left",
    intensity: float = 0.6,
    characters: list[str] | None = None,
    singers: list[str] | None = None,
    lyrics: str = "",
    palette_mode: PaletteMode | None = None,
    is_flashback: bool = False,
    allow_cuts: bool = False,
) -> Shot:
    return Shot(
        id=shot_id,
        index=index,
        start=start,
        end=start + duration,
        num_frames=max(25, int(duration * 24) + 1),
        type=shot_type,
        framing=framing,
        section=section,
        setting=setting,
        character=(characters[0] if characters else None),
        characters=list(characters or []),
        singers=list(singers or []),
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        camera_angle=camera_angle,
        camera_side=camera_side,
        intensity=intensity,
        lyrics=lyrics,
        palette_mode=palette_mode,
        is_flashback=is_flashback,
        allow_cuts=allow_cuts,
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav",
            start=start,
            end=start + duration,
            head_handle=0.0,
        ),
    )


def _make_manifest(
    shots: list[Shot],
    *,
    characters: dict[str, Character] | None = None,
    rules: list[str] | None = None,
    exclusions: list[str] | None = None,
    concept: str = "Urban twilight reflection",
    props: list[PropDesign] | None = None,
    settings: list[SetDesign] | None = None,
    interpretation: SongInterpretation | None = None,
) -> Manifest:
    chars = characters or {}
    primary = (
        next(iter(chars.values()))
        if chars
        else Character(
            name="Maya",
            appearance="24-year-old vocalist with shoulder-length dark hair.",
            wardrobe=[
                WardrobeState(
                    id="trench_on", description="Olive trench coat over cream knit sweater."
                ),
                WardrobeState(
                    id="sweater_only", description="Cream knit sweater and charcoal slacks."
                ),
            ],
        )
    )
    return Manifest(
        title="Synthetic Test Track",
        duration=max((s.end for s in shots), default=8.0),
        fps=24,
        character=primary,
        characters=chars,
        visual_bible=VisualBible(
            style="35mm live-action cinema",
            palette="cobalt and warm amber",
            lighting="soft tungsten key",
            concept=concept,
            rules=rules or [],
            exclusions=exclusions or [],
            props=props or [],
            settings=settings
            or [
                SetDesign(name="Subway Platform", description="Tiled underground train platform."),
                SetDesign(name="Harbor Pier", description="Weathered timber pier at dawn."),
                SetDesign(name="Recording Loft", description="Brick loft with warm lamps."),
            ],
            interpretation=interpretation,
        ),
        shots=shots,
    )


# ---------------------------------------------------------------------------
# Cause #1: Framing recognition, prompt reconciliation & non-overridable staging
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One-point wide of the deserted subway tunnel.", Framing.WIDE),
        ("One-point perspective wide of the marble colonnade.", Framing.WIDE),
        ("Symmetrical wide of the illuminated theater aisle.", Framing.WIDE),
        ("Low-angle wide of the drummer on the rooftop.", Framing.WIDE),
        ("High-angle wide of the sunlit stone courtyard.", Framing.WIDE),
        ("Overhead wide of the spiral iron staircase.", Framing.WIDE),
        ("Static wide of the wooden harbor pier.", Framing.WIDE),
        ("Locked-off wide of the empty rehearsal loft.", Framing.WIDE),
        ("Symmetrical one-point wide of the glass atrium.", Framing.WIDE),
        # Negative boundaries: facial/lens expressions must not be misread as WIDE
        ("Wide smile as the guitarist leans toward the mic.", None),
        ("Wide eyes catching warm stage reflections.", None),
        ("Wide-eyed close-up of the vocalist under tungsten light.", Framing.CLOSE_UP),
        ("Wide-angle 24mm lens, tight portrait of the singer.", Framing.CLOSE_UP),
    ],
)
def test_cause1_infer_opening_framing_variants_and_boundaries(
    text: str, expected: Framing | None
) -> None:
    assert prompts.infer_opening_framing(text) is expected


@pytest.mark.parametrize(
    "source_text",
    [
        "One-point wide of the performer standing beside the brick archway.",
        "One-point perspective wide of the lantern-lit alley.",
        "Symmetrical wide of the singer facing the skylight.",
        "Symmetrical wide frame of the rehearsal hall.",
        "Low-angle wide of the guitarist leaning on a wooden rail.",
        "High-angle wide of the pianist at an upright piano.",
        "Static wide of the vocalist by a tall window.",
        "Locked-off wide of the stone bridge at dusk.",
        "Overhead wide of the tiled courtyard.",
        "Bird's-eye view of the wet cobblestone plaza.",
        "An establishing view of the train concourse.",
        "Extreme wide shot of the windswept harbor.",
        "Vast panoramic vista of the neon boardwalk.",
        "Wide-angle shot of the singer near the staircase.",
        "Full-body view of the dancer on the wooden floor.",
        "Medium view of the vocalist holding a guitar.",
        "Mid-shot of the cellist beneath warm pendant bulbs.",
        "Waist-up view of the singer beside a brick column.",
        "Medium close of the performer looking toward camera.",
        "Chest-up shot of the vocalist in soft amber light.",
        "Tight portrait of the singer near frosted glass.",
        "Close-up macro of a weathered silver compass on oak.",
        "Detail shot of a weathered silver compass on oak.",
        "Insert shot of an iron door latch clicking shut.",
        "Insert of a ceramic teacup resting on the windowsill.",
    ],
)
@pytest.mark.parametrize(
    "target",
    [Framing.CLOSE_UP, Framing.MEDIUM_CLOSE, Framing.MEDIUM, Framing.WIDE],
)
def test_cause1_reconcile_framing_aligns_all_opening_patterns(
    source_text: str, target: Framing
) -> None:
    reconciled = planner._reconcile_tight_framing_prompt(source_text, target, shows_singer=True)
    assert prompts.infer_opening_framing(reconciled) is target, (
        f"target={target.value} source={source_text!r} -> reconciled={reconciled!r}"
    )
    # Never generate broken grammar like "An medium shot" or "An close-up".
    assert not reconciled.lower().startswith(("an medium", "an close", "an wide"))


def test_cause1_editorial_rules_override_normal_wides_but_preserve_non_overridable_staging() -> (
    None
):
    # 1. Ordinary <1.5s "One-point wide" IS tightened AND its prose is rewritten to match.
    short_normal = _make_shot(
        "s001",
        duration=1.2,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="One-point wide of Maya pausing beside the subway bench.",
        motion_prompt="One-point wide slow push-in toward Maya.",
    )
    # 2. <1.5s distant-subject wide is non-overridable staging -> stays WIDE.
    short_distant = _make_shot(
        "s002",
        index=1,
        start=1.2,
        duration=1.2,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="Symmetrical wide of a tiny figure dwarfed by the vast marble concourse.",
        motion_prompt="Static wide hold on the distant silhouette.",
    )
    # 3. <1.5s rear-view wide is non-overridable staging -> stays WIDE.
    short_rear = _make_shot(
        "s003",
        index=2,
        start=2.4,
        duration=1.2,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="Low-angle wide seen from behind as Maya faces away toward the harbor.",
        motion_prompt="Steady hold from behind.",
    )
    # 4. <1.5s backlit silhouette wide is non-overridable staging -> stays WIDE.
    short_sil = _make_shot(
        "s004",
        index=3,
        start=3.6,
        duration=1.2,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="Wide shot of Maya as a dark silhouette against the amber sunset horizon.",
        motion_prompt="Static camera as wind moves her coat.",
    )
    planner._enforce_framing_readability_and_cuts(
        [short_normal, short_distant, short_rear, short_sil], Framing.MEDIUM_CLOSE
    )
    assert short_normal.framing is Framing.MEDIUM_CLOSE
    assert prompts.infer_opening_framing(short_normal.still_prompt) is Framing.MEDIUM_CLOSE
    assert "wide" not in short_normal.still_prompt.lower()
    assert short_distant.framing is Framing.WIDE
    assert short_rear.framing is Framing.WIDE
    assert short_sil.framing is Framing.WIDE

    # 5. Hands-only detail insert & macro detail PERFORMANCE shots are NOT widened when boxed
    # between tight LIPSYNC shots, whereas an ordinary tight PERFORMANCE shot IS widened.
    ls_a = _make_shot(
        "l1", index=0, start=0.0, duration=3.0, shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP
    )
    hands_perf = _make_shot(
        "p_hands",
        index=1,
        start=3.0,
        duration=3.2,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up of hands gripping brass piano keys, face out of frame.",
    )
    macro_perf = _make_shot(
        "p_macro",
        index=2,
        start=6.2,
        duration=3.2,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="Extreme macro detail of a brass compass spinning on a wooden desk.",
    )
    ls_b = _make_shot(
        "l2", index=3, start=9.4, duration=3.0, shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP
    )
    planner._enforce_framing_readability_and_cuts(
        [ls_a, hands_perf, macro_perf, ls_b], Framing.MEDIUM_CLOSE
    )
    assert hands_perf.framing is Framing.CLOSE_UP
    assert macro_perf.framing is Framing.CLOSE_UP

    # 6. Section scale progression preserves non-overridable overhead wide while overriding others.
    bible = VisualBible(
        interpretation=SongInterpretation(
            section_beats=[
                SectionBeat(
                    section="Bridge",
                    shot_scale_progression=[Framing.WIDE, Framing.CLOSE_UP],
                )
            ]
        )
    )
    s_ov = _make_shot(
        "b1",
        index=0,
        start=0.0,
        duration=3.0,
        section="Bridge",
        framing=Framing.WIDE,
        still_prompt="Symmetrical wide of Maya stepping onto the platform.",
    )
    s_ov2 = _make_shot(
        "b2",
        index=1,
        start=3.0,
        duration=3.0,
        section="Bridge",
        framing=Framing.WIDE,
        still_prompt="Overhead wide of Maya crossing the tiled concourse.",
    )
    s_ov3 = _make_shot(
        "b3",
        index=2,
        start=6.0,
        duration=3.0,
        section="Bridge",
        framing=Framing.WIDE,
        still_prompt="Low-angle wide of Maya looking up at the glass roof.",
    )
    planner._enforce_section_scale_progression([s_ov, s_ov2, s_ov3], bible, Framing.MEDIUM_CLOSE)
    assert s_ov2.framing is Framing.WIDE  # overhead wide preserved
    assert s_ov3.framing is Framing.CLOSE_UP
    assert prompts.infer_opening_framing(s_ov3.still_prompt) is Framing.CLOSE_UP


# ---------------------------------------------------------------------------
# Cause #2: Secondary character wardrobe advancement
# ---------------------------------------------------------------------------


def test_cause2_secondary_character_wardrobes_advance_and_persist() -> None:
    lead = Character(
        name="Elena",
        appearance="25-year-old singer with auburn hair.",
        wardrobe=[
            WardrobeState(id="wool_coat", description="Charcoal wool coat over ivory blouse."),
            WardrobeState(id="ivory_blouse", description="Ivory silk blouse and slate trousers."),
        ],
    )
    partner = Character(
        name="Marco",
        appearance="27-year-old cellist with curly dark hair.",
        wardrobe=[
            WardrobeState(id="rain_parka", description="Mustard waxed rain parka and boots."),
            WardrobeState(
                id="velvet_vest", description="Emerald velvet waistcoat over linen shirt."
            ),
        ],
    )
    shots = [
        _make_shot("s001", index=0, start=0.0, duration=3.0, shot_type=ShotType.PERFORMANCE),
        _make_shot("s002", index=1, start=3.0, duration=3.0, shot_type=ShotType.PERFORMANCE),
        _make_shot("s003", index=2, start=6.0, duration=3.0, shot_type=ShotType.PERFORMANCE),
    ]
    manifest = _make_manifest(shots, characters={"lead": lead, "partner": partner})

    class _WardrobeStubLLM:
        def complete_json(
            self, *, system: str, content: list[dict[str, Any]], schema: type[Any], **_kw: Any
        ) -> Any:
            return schema.model_validate(
                {
                    "shots": [
                        {
                            "id": "s001",
                            "type": "performance",
                            "framing": "medium",
                            "setting": "Subway Platform",
                            "character": "lead",
                            "characters": ["lead", "partner"],
                            "wardrobe": "wool_coat",
                            "character_wardrobes": {"lead": "wool_coat", "partner": "rain_parka"},
                            "still_prompt": (
                                "Medium two-shot of Elena and Marco on the wet platform."
                            ),
                            "motion_prompt": "Gentle tracking glide as both turn toward the train.",
                        },
                        {
                            "id": "s002",
                            "type": "performance",
                            "framing": "wide",
                            "setting": "Recording Loft",
                            "character": "lead",
                            "characters": ["lead", "partner"],
                            "wardrobe": "ivory_blouse",
                            "character_wardrobes": {
                                "lead": "ivory_blouse",
                                "partner": "velvet_vest",
                            },
                            "still_prompt": "Wide shot of Elena and Marco tuning inside the loft.",
                            "motion_prompt": "Smooth dolly arc around both musicians.",
                        },
                        {
                            "id": "s003",
                            "type": "performance",
                            "framing": "medium",
                            "setting": "Recording Loft",
                            "character": "lead",
                            "characters": ["lead", "partner"],
                            "wardrobe": "ivory_blouse",
                            # Omit character_wardrobes -> partner stays on velvet_vest!
                            "still_prompt": "Medium shot of Elena and Marco smiling by the window.",
                            "motion_prompt": "Subtle handheld sway as warm sunlight shifts.",
                        },
                    ]
                }
            )

    planner._direct_shots(manifest, ProjectConfig(), _WardrobeStubLLM())  # type: ignore[arg-type]
    assert manifest.shots[0].character_wardrobes == {"lead": "wool_coat", "partner": "rain_parka"}
    assert manifest.shots[1].character_wardrobes == {
        "lead": "ivory_blouse",
        "partner": "velvet_vest",
    }
    assert manifest.shots[2].character_wardrobes == {
        "lead": "ivory_blouse",
        "partner": "velvet_vest",
    }


def test_cause2_conservative_fallback_infers_unique_phrases_and_ignores_generic_words() -> None:
    lead = Character(
        name="Elena",
        wardrobe=[
            WardrobeState(id="coat_on", description="Heavy black coat and leather boots."),
        ],
    )
    partner = Character(
        name="Marco",
        wardrobe=[
            WardrobeState(id="black_coat", description="Tailored black coat over gray shirt."),
            WardrobeState(
                id="stage_vest", description="Emerald velvet waistcoat and braided brass cuff."
            ),
        ],
    )
    # Unique multi-word phrase matches stage_vest cleanly.
    assert (
        planner._infer_character_wardrobe_from_prompt(
            partner,
            "Medium two-shot of Elena and Marco; Marco wears his emerald velvet waistcoat.",
            other_characters=[lead],
        )
        == "stage_vest"
    )
    # Explicit non-generic snake_case id matches cleanly.
    assert (
        planner._infer_character_wardrobe_from_prompt(
            partner,
            "Two-shot featuring Marco in his stage vest under warm lamps.",
            other_characters=[lead],
        )
        == "stage_vest"
    )
    # Negative boundary: generic words ("black", "coat") shared across cast must NOT trigger!
    assert (
        planner._infer_character_wardrobe_from_prompt(
            partner,
            "Two-shot of Elena in a black coat while Marco stands quietly beside the rail.",
            other_characters=[lead],
        )
        is None
    )
    # Negative boundary: negated mention must NOT trigger!
    assert (
        planner._infer_character_wardrobe_from_prompt(
            partner,
            "Two-shot of Elena and Marco without his emerald velvet waistcoat.",
            other_characters=[lead],
        )
        is None
    )


# ---------------------------------------------------------------------------
# Cause #3: Treatment rule conflicts & glitch_guard rules
# ---------------------------------------------------------------------------


def test_cause3_treatment_rule_conflict_detection_and_selective_repair() -> None:
    clean_bible = VisualBible(
        style="35mm live-action",
        palette="amber and slate",
        lighting="warm key",
        rules=[
            "Never use lip-sync or singing to camera.",
            "No close-ups in the bridge.",
            "No mirrors or supernatural vanishing effects.",
            "Keep close-ups intimate without harsh shadows.",
        ],
        exclusions=["no umbrellas"],
        interpretation=SongInterpretation(
            meaning="Quiet journey across a winter town.",
            section_beats=[
                SectionBeat(
                    section="Verse 1",
                    visual_beat="Protagonist walks silently past stone arches with no lip-sync.",
                    blocking="Solo walker in open street.",
                    shot_scale_progression=[Framing.WIDE, Framing.MEDIUM],
                ),
                SectionBeat(
                    section="Bridge",
                    visual_beat="Wide architectural holds in open space without mirrors.",
                    shot_scale_progression=[Framing.WIDE, Framing.MEDIUM],
                ),
            ],
        ),
    )
    assert planner.find_treatment_rule_conflicts(clean_bible) == []

    # Positive rule mentioning a category BEFORE an unrelated prohibition ("without harsh shadows")
    # must NOT be mistaken for banning that category.
    positive_rule_bible = VisualBible(
        style="35mm live-action",
        rules=["Keep close-ups intimate without harsh shadows."],
        interpretation=SongInterpretation(
            section_beats=[
                SectionBeat(
                    section="Chorus",
                    visual_beat="Warm close-up of the vocalist smiling in lantern light.",
                    shot_scale_progression=[Framing.MEDIUM, Framing.CLOSE_UP],
                )
            ]
        ),
    )
    assert planner.find_treatment_rule_conflicts(positive_rule_bible) == []

    # Conflicting bible catches every violated rule & exclusion.
    bad_bible = VisualBible(
        style="35mm live-action",
        palette="amber and slate",
        lighting="warm key",
        rules=[
            "Never use lip-sync or singing to camera.",
            "Avoid close-ups completely.",
            "Never show vanishing or dissolving people.",
        ],
        exclusions=["no umbrellas"],
        camera_bans=["handheld camera"],
        interpretation=SongInterpretation(
            meaning="Quiet journey.",
            section_beats=[
                SectionBeat(
                    section="Verse 1",
                    visual_beat="Lead sings directly to camera while holding a red umbrella.",
                    camera_energy="Shaky handheld camera.",
                    shot_scale_progression=[Framing.WIDE, Framing.CLOSE_UP],
                ),
                SectionBeat(
                    section="Bridge",
                    visual_beat="The figure slowly fading away into thin air.",
                    shot_scale_progression=[Framing.MEDIUM, Framing.WIDE],
                ),
            ],
        ),
    )
    conflicts = planner.find_treatment_rule_conflicts(bad_bible)
    reasons = " | ".join(c.reason for c in conflicts)
    assert "singing/lip-sync" in reasons
    assert "close-up" in reasons
    assert "vanishing/dissolving" in reasons
    assert "handheld" in reasons
    assert "umbrellas" in reasons

    # Verify _build_treatment_internal makes ZERO extra calls when clean and ONE targeted
    # repair call when conflicts exist.
    analysis = Analysis(
        duration=20.0,
        tempo_bpm=100.0,
        beats=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0],
        bars=[0.0, 4.0, 8.0, 12.0, 16.0],
        bar_intensity=[0.4, 0.5, 0.7, 0.4, 0.6],
        vocal_windows=[TimeSpan(start=0.0, end=20.0)],
    )

    class _TreatmentLLM:
        supports_audio = False

        def __init__(self, include_conflict: bool) -> None:
            self.calls: list[str] = []
            self.include_conflict = include_conflict

        def complete_json(
            self, *, system: str, content: list[dict[str, Any]], schema: type[Any], **_kw: Any
        ) -> Any:
            self.calls.append(schema.__name__)
            if schema.__name__ == "BibleReply":
                beat_text = (
                    "The singer sings directly to camera under a lantern."
                    if self.include_conflict
                    else "The traveler walks silently under a warm lantern."
                )
                return schema.model_validate(
                    {
                        "interpretation": {
                            "meaning": "Solitary winter walk.",
                            "tone": "quiet",
                            "music_feel": "gentle acoustic pulse",
                            "section_beats": [
                                {
                                    "section": "Verse 1",
                                    "emotion": "reflective",
                                    "visual_beat": beat_text,
                                    "shot_scale_progression": ["wide", "medium"],
                                }
                            ],
                        },
                        "style": "35mm natural live-action",
                        "palette": "cobalt and warm amber",
                        "lighting": "soft tungsten practicals",
                        "dominant_hues": ["cobalt", "amber"],
                        "negative_prompt": "text, watermark",
                        "concept": "A quiet night walk across stone bridges.",
                        "settings": [
                            {
                                "name": "Stone Bridge",
                                "sections": ["Verse 1"],
                                "description": "Old stone bridge.",
                            }
                        ],
                        "characters": [
                            {
                                "id": "lead",
                                "name": "Maya",
                                "age": "24",
                                "appearance": "24-year-old woman with dark hair.",
                                "wardrobe": [
                                    {
                                        "id": "coat",
                                        "description": "Navy coat, slacks, leather boots.",
                                    }
                                ],
                            }
                        ],
                        "rules": ["Never use lip-sync or singing to camera."],
                    }
                )
            return schema.model_validate(
                {
                    "section_beats": [
                        {
                            "section": "Verse 1",
                            "emotion": "reflective",
                            "visual_beat": "The traveler walks silently beneath the warm lantern.",
                            "shot_scale_progression": ["wide", "medium"],
                        }
                    ]
                }
            )

    clean_llm = _TreatmentLLM(include_conflict=False)
    planner._build_treatment_internal(
        ProjectConfig(),
        analysis,
        "[Verse 1]\nWalking home",
        "indie folk",
        clean_llm,  # type: ignore[arg-type]
    )
    assert clean_llm.calls == ["BibleReply"]

    conflict_llm = _TreatmentLLM(include_conflict=True)
    repaired_manifest, _ = planner._build_treatment_internal(
        ProjectConfig(),
        analysis,
        "[Verse 1]\nWalking home",
        "indie folk",
        conflict_llm,  # type: ignore[arg-type]
    )
    assert conflict_llm.calls == ["BibleReply", "_SectionBeatRepairReply"]
    assert planner.find_treatment_rule_conflicts(repaired_manifest.visual_bible) == []


def test_cause3_glitch_guard_dissolving_non_lipsync_vocal_and_phantom_mirror() -> None:
    # 1. Scoped dissolving/fading away catches subject/scene/frame, ignores physical/atmospheric.
    for bad_motion in (
        "The singer slowly dissolving into pale mist.",
        "She is gradually fading away inside the dim hallway.",
        "The scene dissolving into a sunlit train platform.",
        "The frame fading into another room.",
        "The figure fading into thin air by the stairwell.",
    ):
        s = _make_shot(motion_prompt=bad_motion, allow_cuts=False)
        assert any(
            f.rule_id == "single_take_cut_cue" for f in glitch_guard.lint_shot_glitches(s)
        ), f"Expected single_take_cut_cue on {bad_motion!r}"

    # Named character dissolving/fading caught via manifest character names.
    named_fade = _make_shot(motion_prompt="Maya slowly fading away beside the lamppost.")
    m_named = _make_manifest([named_fade])
    assert any(
        f.rule_id == "single_take_cut_cue" for f in glitch_guard.lint_manifest_glitches(m_named)
    )

    for safe_motion in (
        "Close watch of dissolving sugar swirling in a warm teacup.",
        "Morning mist fading away across the quiet harbor.",
        "Amber sunset fading into twilight behind the pine ridge.",
        "Pale smoke fading into the cool night air.",
    ):
        s = _make_shot(motion_prompt=safe_motion, allow_cuts=False)
        assert glitch_guard.lint_shot_glitches(s) == [], f"False positive on {safe_motion!r}"

    # 2. Non-lipsync whispering / parted-lips singing / mouthing lyrics.
    for bad_non_ls in (
        {"still_prompt": "Medium close-up of Maya whispering the chorus into the dark."},
        {"motion_prompt": "Her lips slightly parted, mouthing the lyric line by the window."},
        {"motion_prompt": "She silently mouths the words as snow drifts past."},
        {"motion_prompt": "Maya singing directly into the warm spotlight."},
    ):
        s = _make_shot(shot_type=ShotType.PERFORMANCE, **bad_non_ls)
        assert any(
            f.rule_id == "non_lipsync_singing_or_whispering"
            for f in glitch_guard.lint_shot_glitches(s)
        ), f"Expected non_lipsync_singing_or_whispering on {bad_non_ls!r}"

    # Negative boundaries for non_lipsync_singing_or_whispering:
    for safe_non_ls in (
        {"still_prompt": "Medium close-up of Maya, lips slightly parted in surprise."},
        {"motion_prompt": "Lips parted in quiet awe as golden light crosses the floor."},
        {"motion_prompt": "Whispering wind bends the tall grass beside the dock."},
        {"motion_prompt": "Maya moves to the music, not singing, eyes steady on the horizon."},
        {"still_prompt": "Non-singing portrait of Maya resting near the stairwell."},
        # LIPSYNC shots ARE allowed to sing/whisper.
        {
            "shot_type": ShotType.LIPSYNC,
            "framing": Framing.CLOSE_UP,
            "motion_prompt": "Maya sings softly and whispers the final phrase with parted lips.",
        },
    ):
        s = _make_shot(**safe_non_ls)
        assert not any(
            f.rule_id == "non_lipsync_singing_or_whispering"
            for f in glitch_guard.lint_shot_glitches(s)
        ), f"False positive on {safe_non_ls!r}"

    # 3. phantom_mirror_reflection is NOT skipped even when mirror_motif_allowed=True!
    for phantom_text in (
        "Close-up of the reflection of a stranger who is not in the room.",
        "Empty room with a tall figure reflected in the mirror.",
        "A silent figure appears only in the mirror as dust drifts.",
        "Nobody is standing before the mirror, yet the glass reflects a smiling face.",
        "She is reflected in the mirror although the room is empty.",
    ):
        s = _make_shot(still_prompt=phantom_text)
        m = _make_manifest(
            [s],
            concept="A hallway of antique mirrors exploring memory.",
            props=[PropDesign(id="mirror", name="Wall Mirror", description="Brass-framed mirror.")],
        )
        findings = glitch_guard.lint_manifest_glitches(m)
        assert any(f.rule_id == "phantom_mirror_reflection" for f in findings), (
            f"Expected phantom_mirror_reflection on {phantom_text!r}"
        )

    # Named character in empty room reflected in mirror is caught too.
    s_named_phantom = _make_shot(still_prompt="Empty bedroom with Maya reflected in the mirror.")
    m_named_phantom = _make_manifest([s_named_phantom], concept="Antique mirrors and memory.")
    assert any(
        f.rule_id == "phantom_mirror_reflection"
        for f in glitch_guard.lint_manifest_glitches(m_named_phantom)
    )

    # Negative boundaries when mirror motif is allowed: physical reflection & empty room light.
    for valid_mirror in (
        "Medium close-up of Maya looking into the mirror while straightening her collar.",
        "Empty room with warm morning sunlight reflected in the dusty mirror.",
    ):
        s = _make_shot(still_prompt=valid_mirror)
        m = _make_manifest([s], concept="Antique mirrors reflecting autumn light.")
        assert glitch_guard.lint_manifest_glitches(m) == [], f"False positive on {valid_mirror!r}"


# ---------------------------------------------------------------------------
# Cause #4: Flashback & exclusive-setting wardrobe backtracking
# ---------------------------------------------------------------------------


def test_cause4_wardrobe_backtracking_flashback_memory_and_exclusive_setting() -> None:
    # 1. Explicit is_flashback=True backtracks without lowering present-day high-water mark.
    w = planner._Wardrobe(["school_coat", "stage_jacket", "encore_blazer"], monotonic=True)
    assert w.assign("school_coat", "s001", setting="Pier") == "school_coat"
    assert w.assign("stage_jacket", "s002", setting="Loft") == "stage_jacket"
    assert w.assign("school_coat", "s003", is_flashback=True, setting="Loft") == "school_coat"
    assert w.current == "stage_jacket"  # high-water mark preserved!
    assert w.assign(None, "s004", setting="Loft") == "stage_jacket"
    # Non-flashback revert in present setting is blocked.
    assert w.assign("school_coat", "s005", is_flashback=False, setting="Loft") == "stage_jacket"

    # 2. Exclusive-setting fallback: "Pier" ONLY hosted school_coat, never stage_jacket.
    assert w.assign("school_coat", "s006", is_flashback=False, setting="Pier") == "school_coat"
    assert w.current == "stage_jacket"

    # 3. Negative boundary: changing outfits inside the SAME setting ("Apartment") must NOT
    # allow reverting back to the earlier state in "Apartment"!
    w_same = planner._Wardrobe(["coat_on", "coat_off"], monotonic=True)
    assert w_same.assign("coat_on", "s001", setting="Apartment") == "coat_on"
    assert w_same.assign("coat_off", "s002", setting="Apartment") == "coat_off"
    assert w_same.assign("coat_on", "s003", is_flashback=False, setting="Apartment") == "coat_off"


def test_cause4_inferred_flashback_from_palette_mode_and_section_beat_prose() -> None:
    # Backward compatibility: legacy Shot and SectionBeat without is_flashback deserialize cleanly.
    legacy_beat = SectionBeat.model_validate({"section": "Verse 1", "visual_beat": "Walking home."})
    assert legacy_beat.is_flashback is False

    # SectionBeat prose inference (even without explicit is_flashback=True).
    fb_beat = SectionBeat(
        section="Bridge",
        story_function="flashback sequence",
        visual_beat="Years earlier on the summer harbor pier.",
    )
    assert planner._is_flashback_section_beat(fb_beat) is True

    # Negative boundary: present-day sad emotion mentioning "memory" is NOT a visual flashback.
    present_beat = SectionBeat(
        section="Verse 2",
        emotion="haunted by memory",
        story_function="rising tension",
        visual_beat="She walks down the rain-wet avenue alone.",
    )
    assert planner._is_flashback_section_beat(present_beat) is False

    # End-to-end _direct_shots test with PaletteMode.MEMORY + SectionBeat prose flashback
    # + returning to present timeline cleanly.
    shots = [
        _make_shot("s001", index=0, start=0.0, section="Verse 1", setting="Harbor Pier"),
        _make_shot("s002", index=1, start=3.0, section="Chorus 1", setting="Recording Loft"),
        _make_shot(
            "s003",
            index=2,
            start=6.0,
            section="Bridge",
            setting="Recording Loft",
            palette_mode=PaletteMode.MEMORY,
        ),
        _make_shot("s004", index=3, start=9.0, section="Chorus 2", setting="Recording Loft"),
    ]
    manifest = _make_manifest(
        shots,
        interpretation=SongInterpretation(
            section_beats=[
                SectionBeat(section="Verse 1", visual_beat="Opening walk on the pier."),
                SectionBeat(section="Chorus 1", visual_beat="Present-day loft rehearsal."),
                fb_beat,
                SectionBeat(section="Chorus 2", visual_beat="Return to present loft."),
            ]
        ),
    )

    class _FlashbackLLM:
        def complete_json(
            self, *, system: str, content: list[dict[str, Any]], schema: type[Any], **_kw: Any
        ) -> Any:
            return schema.model_validate(
                {
                    "shots": [
                        {
                            "id": "s001",
                            "type": "performance",
                            "framing": "medium",
                            "setting": "Harbor Pier",
                            "wardrobe": "trench_on",
                            "still_prompt": "Medium shot of Maya walking along the pier.",
                            "motion_prompt": "Gentle tracking glide along the rail.",
                        },
                        {
                            "id": "s002",
                            "type": "performance",
                            "framing": "medium",
                            "setting": "Recording Loft",
                            "wardrobe": "sweater_only",
                            "still_prompt": "Medium shot of Maya tuning a guitar in the loft.",
                            "motion_prompt": "Slow push-in as amber light warms the brick.",
                        },
                        {
                            "id": "s003",
                            "type": "performance",
                            "framing": "wide",
                            "setting": "Recording Loft",
                            "wardrobe": "trench_on",
                            # Even without is_flashback=True, MEMORY + Bridge beat infer it!
                            "still_prompt": "Wide shot of Maya remembering an earlier evening.",
                            "motion_prompt": "Slow gentle drift across the sunlit room.",
                        },
                        {
                            "id": "s004",
                            "type": "performance",
                            "framing": "medium",
                            "setting": "Recording Loft",
                            "wardrobe": None,
                            "still_prompt": "Medium shot of Maya returning to the guitar.",
                            "motion_prompt": "Steady lateral glide across the loft.",
                        },
                    ]
                }
            )

    planner._direct_shots(manifest, ProjectConfig(), _FlashbackLLM())  # type: ignore[arg-type]
    assert manifest.shots[0].wardrobe == "trench_on"
    assert manifest.shots[1].wardrobe == "sweater_only"
    assert manifest.shots[2].wardrobe == "trench_on"
    assert manifest.shots[2].is_flashback is True
    assert manifest.shots[3].wardrobe == "sweater_only"
    assert manifest.shots[3].is_flashback is False

    # Verify prompt instructions document is_flashback and character_wardrobes.
    assert "is_flashback" in prompts.BIBLE_SYSTEM
    assert "is_flashback" in prompts.SHOTS_SYSTEM
    assert "character_wardrobes" in prompts.SHOTS_SYSTEM


def test_cause4_exclusive_setting_backtrack_gates_on_nonlinear_timeline() -> None:
    def _run_with_concept(concept: str) -> list[str | None]:
        shots = [
            _make_shot("s001", index=0, start=0.0, setting="Harbor Pier"),
            _make_shot("s002", index=1, start=3.0, setting="Recording Loft"),
            _make_shot("s003", index=2, start=6.0, setting="Harbor Pier"),
            _make_shot("s004", index=3, start=9.0, setting="Recording Loft"),
        ]
        manifest = _make_manifest(shots, concept=concept)

        class _TwoSetLLM:
            def complete_json(
                self, *, system: str, content: list[dict[str, Any]], schema: type[Any], **_kw: Any
            ) -> Any:
                return schema.model_validate(
                    {
                        "shots": [
                            {
                                "id": "s001",
                                "type": "performance",
                                "framing": "medium",
                                "setting": "Harbor Pier",
                                "wardrobe": "trench_on",
                                "still_prompt": "Medium shot of Maya on the pier.",
                                "motion_prompt": "Gentle tracking glide.",
                            },
                            {
                                "id": "s002",
                                "type": "performance",
                                "framing": "medium",
                                "setting": "Recording Loft",
                                "wardrobe": "sweater_only",
                                "still_prompt": "Medium shot of Maya in the loft.",
                                "motion_prompt": "Slow push-in.",
                            },
                            {
                                "id": "s003",
                                "type": "performance",
                                "framing": "medium",
                                "setting": "Harbor Pier",
                                "wardrobe": "trench_on",
                                "still_prompt": "Medium shot of Maya back on the pier.",
                                "motion_prompt": "Gentle drift.",
                            },
                            {
                                "id": "s004",
                                "type": "performance",
                                "framing": "medium",
                                "setting": "Recording Loft",
                                "wardrobe": None,
                                "still_prompt": "Medium shot of Maya in the loft again.",
                                "motion_prompt": "Steady camera.",
                            },
                        ]
                    }
                )

        planner._direct_shots(manifest, ProjectConfig(), _TwoSetLLM())  # type: ignore[arg-type]
        return [s.wardrobe for s in manifest.shots]

    # Nonlinear/memory concept allows exclusive-setting backtrack on Harbor Pier while keeping
    # Recording Loft on the present-day high-water mark (sweater_only).
    assert _run_with_concept(
        "Two interwoven timelines comparing summer memories with tonight."
    ) == [
        "trench_on",
        "sweater_only",
        "trench_on",
        "sweater_only",
    ]
    # Purely linear concept blocks reverting wardrobe when returning to an earlier set.
    assert _run_with_concept("A continuous late-night walk across town.") == [
        "trench_on",
        "sweater_only",
        "sweater_only",
        "sweater_only",
    ]


# ---------------------------------------------------------------------------
# Cause #11: Stationary lip-sync capability (profiles, prompts, planner, QC, runner)
# ---------------------------------------------------------------------------


def test_cause11_profile_capability_default_and_override() -> None:
    default_caps = ProfileCapabilities(modality="video")
    assert default_caps.supports_camera_motion is True

    base = ProfileMetadata(id="ls_base", capabilities=ProfileCapabilities(modality="video"))
    override = ProfileMetadata(
        capabilities=ProfileCapabilities(modality="video", supports_camera_motion=False)
    )
    merged = base.merge_override(override)
    assert merged.capabilities is not None
    assert merged.capabilities.supports_camera_motion is False


def test_cause11_stationary_lipsync_prompt_constraint_and_planner_routing() -> None:
    # Direct sanitizer strips active camera travel & locomotion while keeping ambient cues.
    constrained = prompts.constrain_stationary_lipsync_motion(
        "Slow dolly push-in as Maya strides down the corridor singing with bright eyes; "
        "rain runs down the glass behind her."
    )
    assert not prompts.has_camera_or_subject_travel(constrained)
    assert "dolly" not in constrained.lower()
    assert "strides" not in constrained.lower()
    assert "rain runs down the glass" in constrained.lower()

    # compose_motion_prompt with supports_camera_motion=False locks camera & uses background lock.
    ls_shot = _make_shot(
        "s001",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up of Maya singing warmly under tungsten light.",
        motion_prompt="Tracking camera orbits left as Maya walks forward singing the hook.",
    )
    manifest = _make_manifest([ls_shot])
    composed_stationary = prompts.compose_motion_prompt(
        manifest, ls_shot, supports_camera_motion=False
    )
    assert "Background lock:" in composed_stationary
    assert "Continuity guard:" not in composed_stationary
    assert "orbits" not in composed_stationary.lower()
    assert "walks forward" not in composed_stationary.lower()

    # Default supports_camera_motion=True preserves full camera motion for capable profiles.
    composed_moving = prompts.compose_motion_prompt(manifest, ls_shot, supports_camera_motion=True)
    assert "Continuity guard:" in composed_moving

    # Planner constrains LIPSYNC motion_prompt when routed to supports_camera_motion=False.
    cfg = ProjectConfig(
        profiles={
            "talking_head_ls": ProfileEntryConfig(
                workflow="lipsync.bindings.json",
                capabilities=ProfileCapabilities(
                    modality="video",
                    inputs={"single_still", "audio_stem"},
                    outputs_audio=True,
                    supports_camera_motion=False,
                ),
            )
        },
        routing=RoutingConfig(
            rules=[
                RoutingRuleConfig(
                    modality="video",
                    shot_types=[ShotType.LIPSYNC],
                    profile="talking_head_ls",
                )
            ]
        ),
    )
    seen_prompts: list[str] = []

    class _MovingLipsyncLLM:
        def complete_json(
            self, *, system: str, content: list[dict[str, Any]], schema: type[Any], **_kw: Any
        ) -> Any:
            seen_prompts.append(
                "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
            )
            return schema.model_validate(
                {
                    "shots": [
                        {
                            "id": "s001",
                            "type": "lipsync",
                            "framing": "close_up",
                            "setting": "Subway Platform",
                            "still_prompt": "Close-up of Maya facing camera warmly.",
                            "motion_prompt": "Slow dolly push-in as Maya walks forward singing.",
                        }
                    ]
                }
            )

    planner._direct_shots(manifest, cfg, _MovingLipsyncLLM())  # type: ignore[arg-type]
    assert any("STATIONARY LIP-SYNC PROFILE GUIDANCE" in p for p in seen_prompts)
    assert not prompts.has_camera_or_subject_travel(manifest.shots[0].motion_prompt)
    assert "dolly" not in manifest.shots[0].motion_prompt.lower()
    assert "walks forward" not in manifest.shots[0].motion_prompt.lower()


def test_cause11_vision_qc_waives_camera_move_and_locomotion_when_unsupported() -> None:
    verdict = VisionVerdict(
        spec_match=0.90,
        artifact_free=0.92,
        character_match=0.90,
        issues=[],
        direction_beats=[
            DirectionBeatCheck(
                aspect="camera_move",
                requested="slow dolly push-in",
                observed="camera remained static",
                status="missed",
            ),
            DirectionBeatCheck(
                aspect="primary_action",
                requested="walks forward down the corridor",
                observed="singer stayed in place singing",
                status="missed",
            ),
        ],
    )
    # With capable profile (default), missed camera_move caps spec_match below 0.70.
    score_capable, issues_capable, _ = evaluate_direction_beats(
        verdict, kind=AssetKind.VIDEO, spec_hard_min=0.70, supports_camera_motion=True
    )
    assert score_capable < 0.70
    assert any("camera_move" in i for i in issues_capable)

    # With stationary profile (supports_camera_motion=False), both camera_move and locomotion
    # primary_action are waived -> spec_match passes cleanly!
    score_stat, issues_stat, metrics_stat = evaluate_direction_beats(
        verdict, kind=AssetKind.VIDEO, spec_hard_min=0.70, supports_camera_motion=False
    )
    assert score_stat == 0.90
    assert issues_stat == []
    assert metrics_stat == {}

    # Non-locomotion acting/gaze failures are STILL enforced even when supports_camera_motion=False!
    gaze_fail = VisionVerdict(
        spec_match=0.88,
        artifact_free=0.90,
        character_match=0.90,
        issues=[],
        direction_beats=[
            DirectionBeatCheck(
                aspect="gaze_or_pose",
                requested="direct eye contact with camera",
                observed="staring down at the floor",
                status="reversed",
            )
        ],
    )
    score_gaze, issues_gaze, _ = evaluate_direction_beats(
        gaze_fail, kind=AssetKind.VIDEO, spec_hard_min=0.70, supports_camera_motion=False
    )
    assert score_gaze < 0.70
    assert any("gaze_or_pose" in i for i in issues_gaze)

    # Vision specification & vision_checks pass supports_camera_motion=False cleanly.
    ls_shot = _make_shot(
        "s001",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        motion_prompt="Dolly tracking shot as Maya strides forward singing.",
    )
    manifest = _make_manifest([ls_shot])
    spec_stat = VisionJudge.specification(ls_shot, manifest, supports_camera_motion=False)
    assert "supports_camera_motion=false" in spec_stat
    assert "dolly" not in spec_stat.lower()

    captured_content: list[str] = []

    class _StubVisionLLM:
        def complete_json(
            self, *, system: str, content: list[dict[str, Any]], schema: type[Any], **_kw: Any
        ) -> Any:
            captured_content.append(
                "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
            )
            return verdict

    judge = VisionJudge(_StubVisionLLM())  # type: ignore[arg-type]
    results = vision_checks(
        judge,
        [Path("/nonexistent.png")] if False else [],
        ls_shot,
        manifest,
        AssetKind.VIDEO,
        0.70,
        0.70,
        spec_hard_min=0.70,
        supports_camera_motion=False,
    )
    spec_check = next(c for c in results if c.name == "vision_spec")
    assert spec_check.status is CheckStatus.PASSED
    assert any("supports_camera_motion=false" in c for c in captured_content)

    # Two-pass Blind-Observer mode also honors supports_camera_motion=False.
    blind_captured: list[str] = []

    class _StubBlindLLM:
        def complete_json(
            self,
            *,
            system: str,
            content: list[dict[str, Any]],
            schema: type[Any],
            **_kw: Any,
        ) -> Any:
            blind_captured.append(
                "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
            )
            if schema.__name__ == "_BlindObservation":
                return schema.model_validate(
                    {
                        "people_count": 1,
                        "framing": "close_up",
                        "subjects": "Singer facing camera singing steadily.",
                        "setting": "Subway platform",
                    }
                )
            return verdict

    blind_judge = VisionJudge(_StubBlindLLM(), blind_observer=True)  # type: ignore[arg-type]
    blind_results = vision_checks(
        blind_judge,
        [],
        ls_shot,
        manifest,
        AssetKind.VIDEO,
        0.70,
        0.70,
        spec_hard_min=0.70,
        supports_camera_motion=False,
    )
    assert next(c for c in blind_results if c.name == "vision_spec").status is CheckStatus.PASSED
    assert any("supports_camera_motion=false" in c for c in blind_captured)


def test_cause11_runner_passes_active_profile_supports_camera_motion_to_prompt_and_qc(
    project: Any,
) -> None:
    from mvdirector.comfy.profiles import ResolvedProfile
    from mvdirector.comfy.router import ProfileRouter
    from mvdirector.comfy.workflow import Binding, OutputSpec, WorkflowBindings, WorkflowTemplate
    from mvdirector.generation.runner import RunBudget, ShotRunner
    from mvdirector.models import AssetStatus, Attempt, QCReport, RetryStrategy
    from mvdirector.qc.factory import QualityGates
    from mvdirector.retry import AttemptPlan, RetryPolicy

    # Create a dummy still and audio slice so runner preparation works cleanly.
    still_rel = "assets/stills/s001_a01.png"
    still_abs = project.path(still_rel)
    still_abs.parent.mkdir(parents=True, exist_ok=True)
    still_abs.write_bytes(b"\x89PNG\r\n\x1a\n")
    audio_rel = "assets/audio/s001.wav"
    audio_abs = project.path(audio_rel)
    audio_abs.parent.mkdir(parents=True, exist_ok=True)
    audio_abs.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    video_abs = project.path("assets/videos/s001_a01.mp4")
    video_abs.parent.mkdir(parents=True, exist_ok=True)
    video_abs.write_bytes(b"fake-mp4")

    shot = _make_shot(
        "s001",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up of Maya singing warmly.",
        motion_prompt="Slow dolly push-in as Maya walks forward singing the hook.",
    )
    shot.audio_slice.path = audio_rel
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 1
    shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="still",
            path=still_rel,
            qc=QCReport(passed=True, score=0.95),
        )
    ]
    manifest = _make_manifest([shot])

    tpl = WorkflowTemplate(
        name="ls_tpl",
        graph={"1": {"inputs": {"text": ""}}, "2": {"inputs": {"image": "", "audio": ""}}},
        bindings=WorkflowBindings(
            workflow="ls.json",
            inputs={
                "prompt": [Binding(node="1", field="text")],
                "image": [Binding(node="2", field="image")],
                "audio": [Binding(node="2", field="audio")],
            },
            required=["prompt", "image", "audio"],
            output=OutputSpec(node="2", extensions=[".mp4"]),
        ),
    )
    stationary_prof = ResolvedProfile(
        profile_id="ls_stationary",
        template=tpl,
        metadata=ProfileMetadata(
            id="ls_stationary",
            capabilities=ProfileCapabilities(
                modality="video",
                inputs={"single_still", "audio_stem"},
                outputs_audio=True,
                supports_camera_motion=False,
            ),
        ),
    )
    capable_prof = ResolvedProfile(
        profile_id="ls_capable",
        template=tpl,
        metadata=ProfileMetadata(
            id="ls_capable",
            capabilities=ProfileCapabilities(
                modality="video",
                inputs={"single_still", "audio_stem"},
                outputs_audio=True,
                supports_camera_motion=True,
            ),
        ),
    )
    router = ProfileRouter(
        {"ls_stationary": stationary_prof, "ls_capable": capable_prof},
        routing=RoutingConfig(
            rules=[
                RoutingRuleConfig(
                    modality="video",
                    shot_types=[ShotType.LIPSYNC],
                    profile="ls_stationary",
                )
            ]
        ),
        has_explicit_profiles=True,
    )

    recorded_qc_kwargs: list[dict[str, Any]] = []

    class _CapturingVideoGate:
        def evaluate(self, path: Path, shot_arg: Shot, *args: Any, **kwargs: Any) -> QCReport:
            recorded_qc_kwargs.append(dict(kwargs))
            return QCReport(passed=True, score=0.92, checks=[])

    class _NoopImageGate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            return QCReport(passed=True, score=0.95, checks=[])

    gates = QualityGates(
        image=_NoopImageGate(),  # type: ignore[arg-type]
        video=_CapturingVideoGate(),  # type: ignore[arg-type]
        face_analyzer=None,
    )
    runner = ShotRunner(
        project=project,
        manifest=manifest,
        comfy=None,  # type: ignore[arg-type]
        templates={"ls_stationary": tpl, "ls_capable": tpl},
        gates=gates,
        policy=RetryPolicy(project.config.retry, project_seed=1, llm=None),
        budget=RunBudget(10),
        router=router,
    )

    # 1. Routed to stationary profile (supports_camera_motion=False):
    plan_stat = AttemptPlan(number=1, strategy=RetryStrategy.INITIAL, seed=42)
    prep_stat = runner._prepare_attempt_render(shot, AssetKind.VIDEO, plan_stat)
    assert "Background lock:" in prep_stat.attempt.prompt
    assert "dolly" not in prep_stat.attempt.prompt.lower()
    assert "walks forward" not in prep_stat.attempt.prompt.lower()

    runner._check(shot, AssetKind.VIDEO, video_abs, profile=prep_stat.profile)
    assert recorded_qc_kwargs[-1]["supports_camera_motion"] is False

    # 2. Escalated/overridden to capable profile (supports_camera_motion=True):
    plan_cap = AttemptPlan(
        number=2,
        strategy=RetryStrategy.ESCALATE_PROFILE,
        seed=43,
        target_profile_id="ls_capable",
    )
    prep_cap = runner._prepare_attempt_render(shot, AssetKind.VIDEO, plan_cap)
    assert "Continuity guard:" in prep_cap.attempt.prompt
    assert "dolly" in prep_cap.attempt.prompt.lower()

    runner._check(shot, AssetKind.VIDEO, video_abs, profile=prep_cap.profile)
    assert recorded_qc_kwargs[-1]["supports_camera_motion"] is True


# ---------------------------------------------------------------------------
# Stress & Adversarial / ReDoS Security Tests
# ---------------------------------------------------------------------------


def test_pr1_stress_large_manifest_and_redos_safety() -> None:
    # 1. Stress test: 150-shot manifest through framing reconciliation, editorial guards,
    #    glitch guard, treatment conflict detection, and stationary motion constraint.
    shots = [
        _make_shot(
            f"s{i:03d}",
            index=i,
            start=i * 2.0,
            duration=1.2 if i % 5 == 0 else 2.5,
            shot_type=ShotType.LIPSYNC if i % 3 == 0 else ShotType.PERFORMANCE,
            framing=Framing.WIDE if i % 4 == 0 else Framing.MEDIUM_CLOSE,
            still_prompt=(
                "One-point wide of Maya standing on the platform."
                if i % 4 == 0
                else "Medium close-up of Maya looking toward the warm lamp."
            ),
            motion_prompt="Slow dolly push-in as Maya strides forward singing warmly.",
        )
        for i in range(150)
    ]
    manifest = _make_manifest(
        shots,
        rules=["Never use handheld camera.", "No close-ups in verse."],
        exclusions=["no umbrellas"],
        interpretation=SongInterpretation(
            section_beats=[
                SectionBeat(
                    section="Verse 1",
                    visual_beat="Quiet walk across the platform.",
                    shot_scale_progression=[Framing.WIDE, Framing.MEDIUM],
                )
            ]
        ),
    )

    # CPU time (not wall clock) so shared/parallel CI runners do not flake this guard.
    t0 = time.process_time()
    planner._enforce_framing_readability_and_cuts(manifest.shots, Framing.MEDIUM_CLOSE)
    planner._enforce_section_scale_progression(
        manifest.shots, manifest.visual_bible, Framing.MEDIUM_CLOSE
    )
    _ = planner.find_treatment_rule_conflicts(manifest.visual_bible)
    _ = glitch_guard.lint_manifest_glitches(manifest)
    for s in manifest.shots:
        if s.type is ShotType.LIPSYNC:
            _ = prompts.constrain_stationary_lipsync_motion(s.motion_prompt)
    elapsed_stress = time.process_time() - t0
    assert elapsed_stress < 3.0, f"150-shot stress pass too slow: {elapsed_stress:.2f}s"

    # 2. Adversarial ReDoS inputs: long repetitive near-matches. Catastrophic backtracking shows
    #    up as super-linear growth, so assert near-linear scaling between 1x and 4x inputs (with a
    #    generous absolute CPU-time cap) instead of a tight wall-clock budget that flakes on CI.
    def _adversarial_inputs(scale: int) -> list[str]:
        return [
            "symmetrical " * (500 * scale) + "wide smile",
            "empty room " + "ordinary furniture " * (250 * scale) + "dusty glass",
            "lips slightly parted " + "quiet breathing " * (250 * scale) + "in awe",
            "reflection of " + "a distant candle " * (250 * scale) + "on oak",
            "camera slowly " * (250 * scale) + "holds steady",
            "camera tracks left " + " held frame" * (500 * scale) + "!",
            "from just above the " + "soft-spun " * (250 * scale) + "collar",
        ]

    def _run_adversarial(scale: int) -> float:
        start = time.process_time()
        for text in _adversarial_inputs(scale):
            _ = prompts.infer_opening_framing(text)
            _ = planner._reconcile_tight_framing_prompt(text, Framing.MEDIUM_CLOSE)
            _ = prompts.constrain_stationary_lipsync_motion(text)
            s = _make_shot(still_prompt=text, motion_prompt=text)
            _ = glitch_guard.lint_shot_glitches(s, character_names=["Maya", "Elena"])
        return time.process_time() - start

    _run_adversarial(1)  # warm regex caches
    base = max(min(_run_adversarial(1) for _ in range(3)), 1e-3)
    quad = min(_run_adversarial(4) for _ in range(2))
    assert quad < 3.0, f"Adversarial ReDoS check too slow: {quad:.2f}s CPU at 4x input"
    assert quad / base < 16, (
        f"Adversarial inputs scale super-linearly (possible ReDoS): 1x={base:.3f}s 4x={quad:.3f}s"
    )


def test_stationary_lipsync_strips_standalone_camera_sentences_grammatically() -> None:
    """Standalone camera sentences and camera-subject clauses drop cleanly with valid grammar."""
    cases = [
        (
            "She sings with bright energy, brows arching, shoulders swaying. "
            "Slow lateral dolly glide right.",
            "sings with bright energy",
            ("glide", "dolly", "slow held frame"),
        ),
        (
            "He sings conversationally, thumb tracing his palm. The handheld camera drifts gently.",
            "sings conversationally",
            ("handheld", "drifts", "the held frame"),
        ),
        (
            "She belts the chorus with a grin; camera pushes in low and slow.",
            "belts the chorus",
            ("pushes in", "low and slow", "held frame low"),
        ),
        (
            "He sings straight into the lens, nodding on the beat. "
            "The handheld camera bounces subtly.",
            "sings straight into the lens",
            ("bounces", "handheld", "the held frame"),
        ),
        (
            "She sings warmly while the camera slowly glides left across the stage.",
            "sings warmly",
            ("glides", "camera slowly"),
        ),
    ]
    for raw, must_keep, must_drop in cases:
        out = prompts.constrain_stationary_lipsync_motion(raw)
        low = out.lower()
        assert must_keep in low, f"Lost performer action in: {out!r}"
        for banned in must_drop:
            assert banned not in low, f"Residual camera/broken phrase {banned!r} in: {out!r}"
        assert "held frame" in low
        assert not prompts.has_camera_or_subject_travel(out)


def test_stationary_lipsync_rewrites_stay_grammatical_for_trailing_directional_and_locomotion() -> (
    None
):
    """Trailing camera clauses ending in punctuation, directional pans, and locomotion swaps."""
    f = prompts.constrain_stationary_lipsync_motion
    # Trailing "while the camera ..." clause is dropped even when the sentence ends with a period.
    out = f("Maya sings to camera while the camera slowly orbits around her.")
    assert out.startswith("Maya sings to camera.")
    assert "held frame her" not in out.lower()
    assert "orbits" not in out.lower()
    out = f("She sings warmly while the camera slowly glides left across the stage.")
    assert out.startswith("She sings warmly.")
    assert "held frame the" not in out.lower()
    # Directional camera phrases keep their object attached with "on".
    out = f("A slow pan across the crowd as Maya sings.")
    assert out == "Held frame on the crowd as Maya sings."
    # Locomotion swaps followed by a participle or orphaned adverb stay grammatical.
    out = f("Maya walks toward the camera singing, camera tracks back.")
    assert "head movement, singing" in out
    out = f("Walking slowly, she sings.")
    assert "movement slowly" not in out
    assert "head movement, she sings." in out
    for text in (
        "Maya sings to camera while the camera slowly orbits around her.",
        "A slow pan across the crowd as Maya sings.",
        "Walking slowly, she sings.",
    ):
        assert not prompts.has_camera_or_subject_travel(f(text))
