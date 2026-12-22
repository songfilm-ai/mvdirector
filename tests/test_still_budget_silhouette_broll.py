# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for still prompt budget protection, silhouette crowd anti-clone,
and uninhabited B-roll resolution/rendering across diverse unseen genres and styles."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mvdirector.comfy.profiles import PromptDialectSpec
from mvdirector.generation.runner import ShotRunner
from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    FaceVisibilityMode,
    Framing,
    IdentityAnchorMode,
    Manifest,
    PropDesign,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
    update_shot_spec,
)
from mvdirector.planning import prompts
from mvdirector.planning.compiled import render_compiled_attempt
from mvdirector.planning.renderer import (
    BudgetClause,
    fit_prompt_budget_with_report,
    render_motion_prompt,
    render_negative_prompt,
    render_still_prompt,
    render_still_prompt_with_report,
)
from mvdirector.planning.resolver import (
    ResolveContext,
    ResolvedShotIntent,
    resolve_shot_intent,
)


def _make_manifest(
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    still_scene: str = "Singer adjusts the brass lantern on the workshop counter.",
    atmosphere_cue: str = "",
    face_visibility: FaceVisibilityMode | None = None,
    is_uninhabited: bool | None = None,
    shot_props: list[str] | None = None,
    bible_props: list[PropDesign] | None = None,
    rules: list[str] | None = None,
    section_rules: dict[str, list[str]] | None = None,
    style: str = (
        "Naturalistic 35mm documentary cinema with tactile grain. "
        "Kinetic handheld framing drives the performance energy across coastal workshops."
    ),
    palette: str = (
        "Salt-washed teal and warm ochre against slate shadow, "
        "with ivory highlights on linen jackets and the brass trumpet."
    ),
    negative_prompt: str = "blurry, watermark, logos",
    set_name: str = "Harbor Workshop",
    set_description: str = (
        "Interior vantage of a timber boatbuilding loft overlooking a misty canal, "
        "tall paned windows casting pale morning light across workbenches."
    ),
    lighting: str = (
        "Early morning: crisp oblique sunlight slanting through tall paned windows, "
        "cool harbor reflection filling the timber rafters."
    ),
    extra_characters: dict[str, Character] | None = None,
    shot_characters: list[str] | None = None,
) -> tuple[Manifest, Shot]:
    lead = Character(
        name="Elena",
        appearance=(
            "Woman in her late twenties, olive skin, wavy chestnut hair tied back, "
            "warm hazel eyes, silver crescent earring"
        ),
        invariants="Same hazel eyes and silver crescent earring; faint scar near left temple",
        wardrobe=[
            WardrobeState(
                id="base",
                description=(
                    "weathered canvas utility jacket, cream ribbed knit sweater, "
                    "indigo straight trousers, laced leather work boots"
                ),
            )
        ],
    )
    chars: dict[str, Character] = {"lead": lead}
    if extra_characters:
        chars.update(extra_characters)
    props_list = (
        bible_props
        if bible_props is not None
        else [
            PropDesign(
                id="lantern",
                name="Brass Maritime Lantern",
                description=(
                    "A heavy 30 cm octagonal weathered brass storm lantern with ribbed glass "
                    "globe, soot-darkened vent cap, coiled wire bail handle, and warm oil wick."
                ),
            )
        ]
    )
    spec = ShotSpec(
        framing=framing,
        face_visibility=(
            face_visibility
            if face_visibility is not None
            else (FaceVisibilityMode.FRONTAL if shot_type.shows_singer else FaceVisibilityMode.NONE)
        ),
        still_scene=still_scene,
        motion_action="Subtle measured gesture toward the counter.",
        atmosphere_cue=atmosphere_cue,
        is_uninhabited=is_uninhabited,
    )
    shot = Shot(
        id="s01",
        index=0,
        start=0.0,
        end=4.0,
        audio_slice=AudioSlice(path="assets/audio/s01.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
        type=shot_type,
        framing=framing,
        section="Verse 1",
        setting=set_name,
        character="lead" if shot_type.shows_singer else None,
        characters=(
            shot_characters
            if shot_characters is not None
            else (["lead"] if shot_type.shows_singer else [])
        ),
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        props=shot_props if shot_props is not None else [],
        still_prompt=still_scene,
        motion_prompt="Subtle measured gesture toward the counter.",
        spec=spec,
    )
    manifest = Manifest(
        title="Coastal Workshop Study",
        duration=4.0,
        fps=24,
        character=lead,
        characters=chars,
        visual_bible=VisualBible(
            concept="Acoustic seaside film",
            style=style,
            palette=palette,
            lighting=lighting,
            negative_prompt=negative_prompt,
            rules=rules or [],
            section_rules=section_rules or {},
            settings=[
                SetDesign(
                    name=set_name,
                    description=set_description,
                    lighting=lighting,
                    is_exterior=False,
                )
            ],
            props=props_list,
        ),
        shots=[shot],
    )
    return manifest, shot


# =============================================================================
# 1. Still Prompt Budget Root Fix
# =============================================================================


@pytest.mark.parametrize("budget", [115, 120, 125])
def test_unplated_prop_and_character_shot_preserves_scene_setting_and_lighting(
    budget: int,
) -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_scene=(
            "Elena leans beside the timber workbench lifting the brass lantern near chest "
            "height while holding calm eye contact toward the lens."
        ),
        shot_props=["lantern"],
    )
    dialect = PromptDialectSpec(
        still_word_budget=budget,
        reference_notation="prose",
        identity_anchor_mode=IdentityAnchorMode.MINIMAL,
    )
    ctx = ResolveContext(
        dialect=dialect,
        plate_attached=False,
        props_attached=True,
        reference_attached=True,
        pin_character_details=True,
    )
    resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL, context=ctx)
    prompt, clamps = render_still_prompt_with_report(
        resolved,
        dialect=dialect,
        bound_references=["reference_image", "prop_image"],
        bound_prop_names={"prop_image": "Brass Maritime Lantern"},
    )
    dropped = {c.axis for c in clamps if c.clamped_to == "dropped"}
    assert "budget:scene" not in dropped
    assert "budget:setting" not in dropped
    assert "budget:lighting" not in dropped
    assert not any(c.axis == "budget:scene" for c in clamps)
    assert "Setting:" in prompt and "timber boatbuilding loft" in prompt
    assert "Lighting:" in prompt and "Early morning:" in prompt
    # Verbose 25w+ prop prose must not be repeated verbatim when prop_image is bound
    assert "soot-darkened vent cap, coiled wire bail handle" not in prompt
    assert "the hero prop (Brass Maritime Lantern)" in prompt
    # Minimal identity anchor still keeps appearance + wardrobe
    assert "wavy chestnut hair" in prompt
    assert "weathered canvas utility jacket" in prompt


def test_custom_field_order_putting_setting_first_never_evicts_scene() -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_scene=(
            "Elena crosses the rain-wet courtyard holding a clay pitcher toward the kiln "
            "archway while warm sparks rise into the cool dusk sky."
        ),
        set_description=(
            "Exterior vantage of a terraced hillside pottery courtyard paved in pale "
            "limestone flags with stacked kiln sheds, drying racks, and gnarled olive trees "
            "framing the stone valley."
        ),
    )
    dialect = PromptDialectSpec(
        still_word_budget=60,
        identity_anchor_mode=IdentityAnchorMode.NONE,
        field_order=["framing", "setting", "lighting", "style", "scene"],
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(dialect=dialect, plate_attached=False),
    )
    prompt, clamps = render_still_prompt_with_report(resolved, dialect=dialect)
    assert "clay pitcher toward the kiln" in prompt
    assert not any(c.axis == "budget:scene" and c.clamped_to == "dropped" for c in clamps)


def test_unbound_prop_compacts_when_scene_describes_it_and_keeps_full_when_unmentioned() -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_scene=(
            "Elena balances the brass lantern with ribbed glass globe and warm oil wick "
            "above the workbench."
        ),
        shot_props=["lantern"],
    )
    res_mentioned = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL)
    out_mentioned = render_still_prompt(res_mentioned)
    assert "Featured props: a Brass Maritime Lantern." in out_mentioned
    assert "soot-darkened vent cap" not in out_mentioned

    shot_unmentioned = shot.model_copy(deep=True)
    update_shot_spec(
        shot_unmentioned,
        still_scene="Elena stands beside the misty canal window studying the horizon.",
    )
    res_unmentioned = resolve_shot_intent(manifest, shot_unmentioned, kind=AssetKind.STILL)
    out_unmentioned = render_still_prompt(res_unmentioned)
    assert "Featured props: a Brass Maritime Lantern (A heavy 30 cm octagonal" in out_unmentioned


def test_backdrop_grounding_note_rules_and_env_ref_suppression() -> None:
    co_star = Character(
        name="Mateo",
        appearance="Man in his early thirties, curly dark hair",
        wardrobe=[WardrobeState(id="base", description="ochre wool overshirt")],
    )
    manifest, shot = _make_manifest(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_scene="Elena stands beside the timber workbench.",
        extra_characters={"co_star": co_star},
    )
    # 1. Single unplated character ref with setting -> singular photo-safe backdrop note
    res_one = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(plate_attached=False, reference_attached=True),
    )
    out_one = render_still_prompt(res_one, bound_references=["reference_image"])
    assert "Place subject in the described setting, not the reference backdrop." in out_one
    assert "studio backdrop" not in out_one.lower()

    # 2. Multi-character unplated refs -> plural-safe note
    duo_shot = shot.model_copy(deep=True)
    duo_shot.characters = ["lead", "co_star"]
    res_duo = resolve_shot_intent(
        manifest,
        duo_shot,
        kind=AssetKind.STILL,
        context=ResolveContext(plate_attached=False, reference_attached=True),
    )
    out_duo = render_still_prompt(
        res_duo, bound_references=["reference_image", "reference_image_2"]
    )
    assert "Place subjects in the described setting, not the reference backdrop." in out_duo

    # 3. Any environment/continuity ref role suppresses the backdrop-replacement note
    for env_role in ("set_image", "set_spot_image", "previous_frame"):
        out_env = render_still_prompt(res_one, bound_references=["reference_image", env_role])
        assert "not the reference backdrop" not in out_env

    # 4. plate_attached, hands_detail, motion prompt, or empty setting all suppress it
    res_plated = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(plate_attached=True, reference_attached=True),
    )
    assert "not the reference backdrop" not in render_still_prompt(
        res_plated, bound_references=["reference_image"]
    )
    hands_shot = shot.model_copy(deep=True)
    update_shot_spec(
        hands_shot,
        framing=Framing.CLOSE_UP,
        face_visibility=FaceVisibilityMode.HANDS_DETAIL,
        still_scene="Elena's hands polish the brass hinge on the workbench.",
    )
    res_hands = resolve_shot_intent(
        manifest,
        hands_shot,
        kind=AssetKind.STILL,
        context=ResolveContext(plate_attached=False, reference_attached=True),
    )
    assert "not the reference backdrop" not in render_still_prompt(
        res_hands, bound_references=["reference_image"]
    )
    assert "not the reference backdrop" not in render_motion_prompt(
        res_one, bound_references=["reference_image"]
    )

    # 5. Compact dialect (<80w budget) suppresses backdrop note so it never dangles if setting drops
    compact_dialect = PromptDialectSpec(
        still_word_budget=60,
        reference_notation="prose",
        identity_anchor_mode=IdentityAnchorMode.MINIMAL,
    )
    out_compact = render_still_prompt(
        res_one, dialect=compact_dialect, bound_references=["reference_image"]
    )
    assert "not the reference backdrop" not in out_compact

    standard_dialect = PromptDialectSpec(
        still_word_budget=80,
        reference_notation="prose",
        identity_anchor_mode=IdentityAnchorMode.MINIMAL,
    )
    out_standard = render_still_prompt(
        res_one, dialect=standard_dialect, bound_references=["reference_image"]
    )
    assert "Place subject in the described setting, not the reference backdrop." in out_standard
    assert "Setting:" in out_standard


@pytest.mark.parametrize(
    ("clause_text", "budget_words", "forbidden_end"),
    [
        (
            "Setting: Sun shafts slanting across carved stone colonnades through arched windows",
            8,
            "through.",
        ),
        (
            "Lighting: Warm amber lantern glow shimmering softly at dusk over harbor docks",
            8,
            "at.",
        ),
        (
            "Setting: Narrow brick pedestrian walkway curving gently toward "
            "terraced hillside walls",
            8,
            "toward.",
        ),
        (
            "Lighting: Cool moonlight filtering softly across misty granite cliffs "
            "beside calm water",
            9,
            "beside.",
        ),
        (
            "Setting: Tall greenhouse glass roof rising cleanly above blooming cedar benches",
            7,
            "above.",
        ),
        (
            "Lighting: Pale northern daylight spilling evenly under weathered timber beams",
            7,
            "under.",
        ),
        (
            "Setting: Gravel coastal footpath winding steadily between windswept pine ridges",
            7,
            "between.",
        ),
        (
            "Lighting: Crisp evening rim light gleaming cleanly against damp basalt stones",
            8,
            "against.",
        ),
    ],
)
def test_trimmed_environment_clauses_never_end_on_dangling_prepositions(
    clause_text: str,
    budget_words: int,
    forbidden_end: str,
) -> None:
    clauses = [
        BudgetClause(text="Wide shot.", tier="governed", label="framing"),
        BudgetClause(text=clause_text, tier="environment", label="setting"),
    ]
    out, clamps = fit_prompt_budget_with_report(clauses, max_words=budget_words + 2)
    assert not out.lower().endswith(forbidden_end), f"Ended with dangling preposition: {out!r}"
    assert any(c.clamped_to.startswith("trimmed:") for c in clamps)


# =============================================================================
# 2. Silhouette-Aware Crowd Anti-Clone at Resolver Boundary
# =============================================================================


def test_silhouette_crowd_via_visual_bible_rules_only_switches_anti_clone() -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        # Notice: NO "silhouetted" word in still_scene — comes purely from visual_bible.rules
        still_scene="Elena stands at the plaza edge as a gathering crowd sways behind.",
        rules=["Crowd appears only as anonymous backlit silhouettes throughout each chorus."],
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(reference_attached=True, plate_attached=True),
    )
    assert resolved.background_crowd_silhouetted is True
    prompt = render_still_prompt(resolved, bound_references=["reference_image", "set_image"])
    assert "anonymous backlit silhouettes distinct from the foreground subject" in prompt
    assert "wear varied everyday attire" not in prompt

    # Solo shot with NO crowd in scene must NOT inject any crowd anti-clone text
    solo_shot = shot.model_copy(deep=True)
    update_shot_spec(solo_shot, still_scene="Elena tunes her strings alone beside the window.")
    solo_res = resolve_shot_intent(
        manifest,
        solo_shot,
        kind=AssetKind.STILL,
        context=ResolveContext(reference_attached=True, plate_attached=True),
    )
    solo_prompt = render_still_prompt(solo_res, bound_references=["reference_image", "set_image"])
    assert "Background figures" not in solo_prompt


@pytest.mark.parametrize(
    "scene",
    [
        "Elena pauses at the tram stop while a backlit anonymous crowd gathers behind.",
        "Elena steps into the spotlight as faceless dark figures line the distant gallery.",
        "Elena turns toward the railing while shadowed distant onlookers watch from the steps.",
    ],
)
def test_non_adjacent_silhouette_crowd_adjectives_switch_anti_clone(scene: str) -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_scene=scene,
        rules=[],
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(reference_attached=True, plate_attached=True),
    )
    assert resolved.background_crowd_silhouetted is True
    prompt = render_still_prompt(resolved, bound_references=["reference_image", "set_image"])
    assert "anonymous backlit silhouettes distinct from the foreground subject" in prompt
    assert "wear varied everyday attire" not in prompt


@pytest.mark.parametrize(
    ("scene", "rules"),
    [
        (
            "Elena walks along the bright pier with commuters passing beneath a bridge "
            "silhouette and distant skyline silhouette.",
            [],
        ),
        (
            "Elena pauses by the sunlit market as shoppers stroll past a tower silhouette "
            "and dark tree silhouettes.",
            [],
        ),
        (
            "Elena performs in bright afternoon light before commuters crossing the plaza.",
            ["Never turn the crowd into silhouettes."],
        ),
        (
            "Elena faces camera while onlookers applaud along the avenue.",
            ["Avoid backlit silhouettes for onlookers; keep background commuters naturally lit."],
        ),
        (
            "Elena steps down the terrace before gathered spectators.",
            ["No silhouettes in the background crowd.", "Do not render spectators as silhouettes."],
        ),
        # Foreground performer/action bridges in the 0..3-word gap must not falsely match
        (
            "Backlit performer facing audience under bright houselights.",
            [],
        ),
        (
            "Shadowed singer standing before spectators along the sunlit plaza.",
            [],
        ),
        (
            "Backlit vocalist addressing onlookers from the stone steps.",
            [],
        ),
        (
            "Backlit Elena watching commuters cross the bright boulevard.",
            [],
        ),
        # Post-match predicate negations within ~5 tokens (before next comma) must suppress
        (
            "Elena walks through the plaza as onlookers gather behind.",
            ["Silhouetted crowd is forbidden in daytime scenes."],
        ),
        (
            "Elena crosses the terrace while commuters pass behind.",
            ["Anonymous silhouettes are not allowed."],
        ),
        (
            "Elena pauses by the colonnade as spectators watch from behind.",
            ["Dark silhouettes are prohibited along the sunlit plaza."],
        ),
        (
            "Elena steps onto the pier as bystanders look on.",
            ["Backlit onlookers are strictly disallowed here."],
        ),
        (
            "Elena moves past the café tables while patrons gather behind.",
            ["Silhouetted spectators should be avoided in verse 1."],
        ),
    ],
)
def test_silhouette_crowd_negative_boundaries_preserve_everyday_attire(
    scene: str,
    rules: list[str],
) -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_scene=scene,
        rules=rules,
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(reference_attached=True, plate_attached=True),
    )
    assert resolved.background_crowd_silhouetted is False
    prompt = render_still_prompt(resolved, bound_references=["reference_image", "set_image"])
    expected_cue = (
        "Background figures wear varied everyday attire distinct from the foreground subject."
    )
    assert expected_cue in prompt
    assert "anonymous backlit silhouettes" not in prompt


@pytest.mark.parametrize(
    ("scene", "rules"),
    [
        (
            "Elena stands at the plaza edge as a gathering crowd sways behind.",
            ["No rain on set, backlit silhouetted crowd in the background."],
        ),
        (
            "Elena pauses beside the archway while spectators gather behind.",
            ["Never use lens flare, keeping the crowd as dark silhouettes."],
        ),
        (
            "Elena walks along the avenue as onlookers gather behind.",
            ["Anonymous silhouettes do not show faces or details."],
        ),
    ],
)
def test_silhouette_crowd_comma_scoped_negation_and_faceless_post_negation(
    scene: str,
    rules: list[str],
) -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_scene=scene,
        rules=rules,
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(reference_attached=True, plate_attached=True),
    )
    assert resolved.background_crowd_silhouetted is True
    prompt = render_still_prompt(resolved, bound_references=["reference_image", "set_image"])
    assert "anonymous backlit silhouettes distinct from the foreground subject" in prompt
    assert "wear varied everyday attire" not in prompt


# =============================================================================
# 3. Uninhabited B-Roll Root Fix
# =============================================================================


def test_shot_spec_is_uninhabited_typed_override_and_validation() -> None:
    # Explicit True overrides ambiguous legacy text
    m_true, s_true = _make_manifest(
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        still_scene="Row of painted wooden mannequins beside an empty gallery staircase.",
        is_uninhabited=True,
    )
    r_true = resolve_shot_intent(m_true, s_true, kind=AssetKind.STILL)
    assert r_true.is_uninhabited_broll is True
    assert "uninhabited empty scene with no people" in render_still_prompt(r_true)
    assert "human figure" in render_negative_prompt(r_true)

    # Explicit False overrides empty-sounding scene text
    m_false, s_false = _make_manifest(
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        still_scene="Quiet sunlit stone pier at low tide.",
        is_uninhabited=False,
    )
    r_false = resolve_shot_intent(m_false, s_false, kind=AssetKind.STILL)
    assert r_false.is_uninhabited_broll is False
    assert "uninhabited empty scene with no people" not in render_still_prompt(r_false)
    assert "human figure" not in render_negative_prompt(r_false)

    # Non-BROLL shots are never uninhabited B-roll even if spec sets is_uninhabited=True
    m_perf, s_perf = _make_manifest(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_scene="Elena looks out across the quiet harbor.",
        is_uninhabited=True,
    )
    assert resolve_shot_intent(m_perf, s_perf, kind=AssetKind.STILL).is_uninhabited_broll is False

    # Backward-compatible serialization omits None and rejects non-bool values
    dumped_none = ShotSpec(still_scene="Empty alley.").model_dump()
    assert "is_uninhabited" not in dumped_none
    dumped_true = ShotSpec(still_scene="Empty alley.", is_uninhabited=True).model_dump()
    assert dumped_true["is_uninhabited"] is True
    with pytest.raises(ValidationError):
        ShotSpec.model_validate({"still_scene": "Empty alley.", "is_uninhabited": "yes"})


@pytest.mark.parametrize(
    "scene",
    [
        "Empty stone courtyard at dawn with no people, rainwater pooling in the crevices.",
        "Deserted train platform devoid of people under sodium lamps.",
        "Quiet botanical conservatory empty of people, mist beading on glass panes.",
        "Rain-slick cobble alley without people as amber streetlamps reflect in puddles.",
        "Uninhabited volcanic ridge overlooking cold Atlantic surf.",
        "Unpopulated desert highway stretching toward distant mesas.",
        "Empty subway platform with no commuters.",
        "Empty concert stage with no musicians or audience.",
        "Empty ballroom with no dancers, chandeliers swaying.",
        "Empty bar without patrons or bartenders.",
        "Empty street with no passersby or bystanders.",
        "Fresh snow with no footsteps along the trail.",
        "Empty bleachers devoid of spectators.",
        "Empty theatre with no performers, musicians, or spectators.",
    ],
)
def test_legacy_empty_of_people_phrases_classify_uninhabited_without_duplicating_framing(
    scene: str,
) -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        still_scene=scene,
        is_uninhabited=None,
    )
    resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL)
    assert resolved.is_uninhabited_broll is True
    pos = render_still_prompt(resolved)
    neg = render_negative_prompt(resolved)
    # Scene already says no people / uninhabited -> do not duplicate the framing suffix
    assert "uninhabited empty scene with no people" not in pos
    # Negative prompt still excludes people consistently
    for term in ("people", "person", "performer", "human figure"):
        assert term in neg


@pytest.mark.parametrize(
    "scene",
    [
        "Morning sun rakes across a cracked enamel clock face on the station wall.",
        "Ocean spray bursts against a sheer basalt cliff face at low tide.",
        "A palm-sized linen journal lies open beside an inkwell on a pine desk.",
        "Swaying palm tree fronds frame a sunlit empty veranda.",
        "A tranquil body of water reflects low copper clouds over reeds.",
        "A scratched cedar guitar body rests upright against a brick radiator.",
        "Long shadows stretch beneath scarred oak table legs on dusty floorboards.",
        "Pale fog curls over the quiet river mouth before sunrise.",
        "Wild fennel sways along the gravel highway shoulder beside weathered posts.",
        "An open hatchback boot trunk sits filled with weathered travel crates.",
        "Two wooden mallets rest motionless on a dusty drum head inside an empty hall.",
        "A weathered snare rests alone on a bench with sticks crossed on its head.",
        "Dark bridge silhouette and tower silhouettes across a misty river.",
        "Pine trees in silhouette against a copper evening horizon.",
        "Silhouettes of distant windmills rising over wet fields.",
    ],
)
def test_broll_object_and_landscape_homonyms_stay_uninhabited(scene: str) -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        still_scene=scene,
        is_uninhabited=None,
    )
    resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL)
    assert resolved.is_uninhabited_broll is True, f"False inhabited match on: {scene!r}"
    assert "uninhabited empty scene with no people" in render_still_prompt(resolved)
    assert "human figure" in render_negative_prompt(resolved)


@pytest.mark.parametrize(
    "scene",
    [
        "Dancers spin across the neon-lit floor in swirling fabric.",
        "Musicians tune stringed instruments backstage beneath warm bulbs.",
        "Partygoers gather around glowing patio lanterns at dusk.",
        "Singers harmonize softly beneath the resonant stone vault.",
        "Performers step into stage fog as spotlights sweep overhead.",
        "Commuters and pedestrians cross the rain-slick boulevard.",
        "A crowd of marchers moves steadily down the mist-filled avenue.",
        "Calloused hands and fingers turn brass tuning pegs over cedar wood.",
        "Scuffed leather boots, worn shoes, and dark trousers stride past wet stone.",
        "Silhouetted figures pause with back to camera overlooking the harbor lights.",
        "Two lovers leaning against a stone railing at dusk.",
        "Silhouettes moving across frosted glass.",
        "A lone skateboarder carving down an empty ramp.",
        "A street vendor flipping skewers in steam.",
        "Empty alley with no cars, two commuters wait beside a lamppost.",
    ],
)
def test_inhabited_broll_plural_and_singular_cues_never_marked_uninhabited(scene: str) -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        still_scene=scene,
        is_uninhabited=None,
    )
    resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL)
    assert resolved.is_uninhabited_broll is False, f"Missed inhabited cue on: {scene!r}"
    assert "uninhabited empty scene with no people" not in render_still_prompt(resolved)
    neg = render_negative_prompt(resolved)
    assert "human figure" not in neg and "people" not in neg


def test_uninhabited_broll_sanitizes_style_and_palette_per_bound_prop_tokens() -> None:
    teapot = PropDesign(
        id="teapot",
        name="Ceramic Teapot",
        description="speckled stoneware teapot with bamboo handle",
    )
    trumpet = PropDesign(
        id="trumpet",
        name="Brass Trumpet",
        description="lacquered vintage brass trumpet",
    )
    manifest, shot = _make_manifest(
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        still_scene="A stoneware teapot rests on a weathered pine counter beside a window.",
        shot_props=["teapot"],
        bible_props=[teapot, trumpet],
        style=(
            "Naturalistic 35mm documentary cinema with tactile grain. "
            "Kinetic handheld framing drives the performance across coastal workshops."
        ),
        palette=(
            "Salt-washed teal and warm ochre against slate shadow, "
            "with ivory highlights on linen jackets, and brushed gold on the brass trumpet."
        ),
    )
    resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL)
    assert resolved.is_uninhabited_broll is True

    # Binding an UNRELATED prop (Ceramic Teapot) MUST STILL strip garments AND unbound instruments
    out_unrelated = render_still_prompt(
        resolved,
        bound_references=["prop_image"],
        bound_prop_names={"prop_image": "Ceramic Teapot"},
    )
    assert "35mm documentary cinema with tactile grain" in out_unrelated
    assert "drives the performance" not in out_unrelated
    assert "Salt-washed teal and warm ochre against slate shadow" in out_unrelated
    assert "linen jackets" not in out_unrelated
    assert "brass trumpet" not in out_unrelated

    # Binding the actual instrument (Brass Trumpet) allows the instrument clause while still
    # dropping the garment clause
    trumpet_shot = shot.model_copy(deep=True)
    trumpet_shot.props = ["trumpet"]
    update_shot_spec(
        trumpet_shot,
        still_scene="A lacquered brass trumpet rests alone on a cedar bench.",
    )
    res_trumpet = resolve_shot_intent(manifest, trumpet_shot, kind=AssetKind.STILL)
    out_trumpet = render_still_prompt(
        res_trumpet,
        bound_references=["prop_image"],
        bound_prop_names={"prop_image": "Brass Trumpet"},
    )
    assert "linen jackets" not in out_trumpet
    assert "brushed gold on the brass trumpet" in out_trumpet

    # Plated B-roll (set_image bound, no prop_image bound) still preserves resolved.props tokens
    out_plated_trumpet = render_still_prompt(res_trumpet, bound_references=["set_image"])
    assert "linen jackets" not in out_plated_trumpet
    assert "brushed gold on the brass trumpet" in out_plated_trumpet

    # Plated B-roll with NO active props still strips unbound instruments and garments
    no_prop_shot = shot.model_copy(deep=True)
    no_prop_shot.props = []
    update_shot_spec(no_prop_shot, still_scene="Quiet pine counter beside a misty canal window.")
    res_no_prop = resolve_shot_intent(manifest, no_prop_shot, kind=AssetKind.STILL)
    out_plated_empty = render_still_prompt(res_no_prop, bound_references=["set_image"])
    assert "linen jackets" not in out_plated_empty
    assert "brass trumpet" not in out_plated_empty


def test_uninhabited_broll_sanitizers_preserve_non_garment_homonyms_in_style_and_palette() -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        still_scene=(
            "Rain-washed brick courtyard beside a lacquered cedar doorway at late afternoon."
        ),
        style=(
            "Warm afternoon light casts long shadows across wet brick. "
            "Ensemble cast blocking emphasizes dramatic stage motion."
        ),
        palette=(
            "Warm amber ties the slate shadows together, fresh coat of crimson lacquer on cedar, "
            "frost coats the windowpane, ivory neckties, silk bow-ties, tailored wool coats."
        ),
    )
    resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL)
    assert resolved.is_uninhabited_broll is True
    out = render_still_prompt(resolved)
    # Non-performer "casts" survives while "ensemble cast blocking" is stripped
    assert "Warm afternoon light casts long shadows across wet brick" in out
    assert "Ensemble cast blocking" not in out
    # Non-garment "ties" and "coat(s) of/the" survive while neckties/bow-ties/wool coats drop
    assert "Warm amber ties the slate shadows together" in out
    assert "fresh coat of crimson lacquer on cedar" in out
    assert "frost coats the windowpane" in out
    assert "neckties" not in out
    assert "bow-ties" not in out
    assert "wool coats" not in out


def test_runner_still_extra_negative_terms_respects_is_uninhabited_broll_end_to_end() -> None:
    # 1. Inhabited B-roll: ShotRunner must NOT inject people/human figures/faces negatives
    m_inh, s_inh = _make_manifest(
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        still_scene="Two lovers leaning against a stone railing at dusk.",
        negative_prompt="blurry, watermark",
    )
    res_inh = resolve_shot_intent(m_inh, s_inh, kind=AssetKind.STILL)
    assert res_inh.is_uninhabited_broll is False
    runner_inh = ShotRunner.__new__(ShotRunner)
    runner_inh._manifest = m_inh
    extra_inh = runner_inh._still_extra_negative_terms(s_inh, res_inh)
    for forbidden in ("people", "human figures", "faces"):
        assert forbidden not in extra_inh
    compiled_inh = render_compiled_attempt(
        m_inh,
        s_inh,
        res_inh,
        kind=AssetKind.STILL,
        extra_negative_terms=extra_inh,
    )
    neg_inh_low = compiled_inh.negative_prompt.lower()
    for forbidden in ("people", "human figures", "human figure", "faces"):
        assert forbidden not in neg_inh_low

    # 2. Uninhabited B-roll: ShotRunner + renderer inject people/human figures/faces consistently
    m_uninh, s_uninh = _make_manifest(
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        still_scene="Empty subway platform with no commuters.",
        negative_prompt="blurry, watermark",
    )
    res_uninh = resolve_shot_intent(m_uninh, s_uninh, kind=AssetKind.STILL)
    assert res_uninh.is_uninhabited_broll is True
    runner_uninh = ShotRunner.__new__(ShotRunner)
    runner_uninh._manifest = m_uninh
    extra_uninh = runner_uninh._still_extra_negative_terms(s_uninh, res_uninh)
    for required in ("people", "human figures", "faces"):
        assert required in extra_uninh
    compiled_uninh = render_compiled_attempt(
        m_uninh,
        s_uninh,
        res_uninh,
        kind=AssetKind.STILL,
        extra_negative_terms=extra_uninh,
    )
    neg_uninh_low = compiled_uninh.negative_prompt.lower()
    for required in ("people", "human figures", "human figure", "faces"):
        assert required in neg_uninh_low

    # 3. Fallback when resolved is None preserves B-roll default exclusion
    assert "people" in runner_inh._still_extra_negative_terms(s_inh, None)


def test_uninhabited_broll_blank_negative_preserves_nag_pruning_and_atmosphere_cue_parity() -> None:
    # 1. Blank negative stays blank (NAG pruning preserved)
    manifest_blank, shot_blank = _make_manifest(
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        still_scene="Rain ripples across a quiet stone rooftop puddle at dusk.",
        negative_prompt="",
    )
    res_blank = resolve_shot_intent(manifest_blank, shot_blank, kind=AssetKind.STILL)
    assert res_blank.is_uninhabited_broll is True
    assert render_negative_prompt(res_blank) == ""

    # 2. Inhabited atmosphere_cue produces identical classification for BOTH pos and neg
    manifest_atm, shot_atm = _make_manifest(
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        still_scene="Misty stone arch bridge at twilight over calm river reflections.",
        atmosphere_cue="Distant pedestrians cross along the far parapet beneath amber lamps.",
        negative_prompt="blurry, watermark",
    )
    res_atm = resolve_shot_intent(manifest_atm, shot_atm, kind=AssetKind.STILL)
    assert res_atm.is_uninhabited_broll is False
    assert "uninhabited empty scene with no people" not in render_still_prompt(res_atm)
    neg_atm = render_negative_prompt(res_atm)
    assert "people" not in neg_atm and "human figure" not in neg_atm

    # Direct ResolvedShotIntent parity when constructed explicitly
    explicit = ResolvedShotIntent(
        shot_id="s_direct",
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        face_visibility=FaceVisibilityMode.NONE,
        still_scene="Quiet harbor pier at sunrise.",
        negative_terms=["blurry"],
        is_uninhabited_broll=True,
    )
    assert "uninhabited empty scene with no people" in render_still_prompt(explicit)
    assert "human figure" in render_negative_prompt(explicit)


def test_bible_system_prompts_separate_style_craft_and_palette_color_without_bloat() -> None:
    for sys_prompt in (prompts.BIBLE_SYSTEM, prompts.VISUAL_BIBLE_SYSTEM):
        low = " ".join(sys_prompt.lower().split())
        assert "photographic medium" in low
        assert "performer framing" in low
        assert "color and tonal relationships" in low
        assert "cast garments" in low
    assert len(prompts.BIBLE_SYSTEM.split()) < 600
