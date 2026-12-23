# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for companion props, location-bound wardrobe, and vocal scrub."""

from __future__ import annotations

from typing import Any

import pytest

from mvdirector.config import ProjectConfig
from mvdirector.models import (
    Analysis,
    AssetKind,
    AudioSlice,
    CameraAnglePreset,
    CameraMove,
    Character,
    FaceVisibilityMode,
    Framing,
    LyricLine,
    Manifest,
    MouthStateMode,
    PropDesign,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    TimeSpan,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import planner, prompt_lint, prompt_repair


def _make_shot(
    shot_id: str = "s001",
    *,
    index: int = 0,
    start: float = 0.0,
    end: float = 4.0,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    setting: str = "Basement Studio",
    character: str | None = None,
    characters: list[str] | None = None,
    wardrobe: str | None = None,
    character_wardrobes: dict[str, str] | None = None,
    props: list[str] | None = None,
    lyrics: str = "",
    lock_mouth: bool = False,
    still_prompt: str = "Performer stands in warm light.",
    motion_prompt: str = "Subtle posture shift.",
    spec: ShotSpec | None = None,
) -> Shot:
    return Shot(
        id=shot_id,
        index=index,
        start=start,
        end=end,
        type=shot_type,
        framing=framing,
        section="Verse 1",
        setting=setting,
        character=character,
        characters=list(characters)
        if characters is not None
        else ([] if character is None else [character]),
        wardrobe=wardrobe,
        character_wardrobes=dict(character_wardrobes or {}),
        props=list(props or []),
        lyrics=lyrics,
        lock_mouth=lock_mouth,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        spec=spec,
        audio_slice=AudioSlice(path="audio/song.wav", start=start, end=end, head_handle=0.0),
        num_frames=max(1, int(round((end - start) * 24))),
    )


def _make_wardrobe_manifest(
    *,
    rules: list[str] | None = None,
    section_rules: dict[str, list[str]] | None = None,
    settings: list[SetDesign] | None = None,
    character: Character | None = None,
    characters: dict[str, Character] | None = None,
    shots: list[Shot] | None = None,
    props: list[PropDesign] | None = None,
) -> Manifest:
    default_settings = (
        settings
        if settings is not None
        else [
            SetDesign(
                name="Coastal Cliff Road",
                description="Windy paved road along coastal rock cliffs under overcast sky.",
                is_exterior=True,
            ),
            SetDesign(
                name="Rooftop",
                description="Open concrete rooftop overlooking city lights at dusk.",
                is_exterior=True,
            ),
            SetDesign(
                name="Basement Studio",
                description="Compact acoustic-paneled basement rehearsal studio.",
                is_exterior=False,
            ),
        ]
    )
    default_char = character or Character(
        name="Lead",
        appearance="Performer in their late 20s with short dark hair.",
        wardrobe=[
            WardrobeState(id="coat_on", description="Heavy charcoal wool coat over dark sweater."),
            WardrobeState(id="studio_tee", description="Plain faded dark studio tee, no coat."),
        ],
    )
    bible = VisualBible(
        style="Naturalistic 35mm live-action cinema",
        palette="Slate, charcoal, warm tungsten",
        lighting="Overcast exterior daylight and warm interior lamps",
        negative_prompt="blurry, watermark",
        settings=default_settings,
        props=list(props or []),
        rules=list(rules or []),
        section_rules=dict(section_rules or {}),
    )
    return Manifest(
        title="Generalized Test Track",
        duration=20.0,
        fps=24,
        character=default_char,
        characters=dict(characters or {}),
        visual_bible=bible,
        shots=list(shots or []),
    )


# ---------------------------------------------------------------------------
# 1. Static-insert companion props
# ---------------------------------------------------------------------------


def test_static_insert_companion_drops_props_for_performance_and_keeps_for_broll() -> None:
    prop = PropDesign(
        id="notebook",
        name="Spiral Notebook",
        description="Worn kraft-paper spiral notebook with blank cream pages.",
    )
    perf_insert = _make_shot(
        "s001",
        index=0,
        start=0.0,
        end=5.0,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        setting="Basement Studio",
        character="lead",
        characters=["lead"],
        props=["notebook"],
        still_prompt="Hands resting on the worn spiral notebook.",
        motion_prompt="Fingers tap the paper margin.",
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            camera_angle=CameraAnglePreset.OVERHEAD,
            camera_move=CameraMove.STATIC,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
            mouth_state=MouthStateMode.CLOSED,
            still_scene="Hands resting on the worn spiral notebook.",
            motion_action="Fingers tap the paper margin.",
            prop_focus=["notebook"],
            is_tight_insert=True,
        ),
    )
    broll_insert = _make_shot(
        "s002",
        index=1,
        start=5.0,
        end=10.0,
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        setting="Basement Studio",
        props=["notebook"],
        still_prompt="Worn spiral notebook resting on a wooden workbench.",
        motion_prompt="Soft tungsten shimmer across the paper edge.",
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            camera_angle=CameraAnglePreset.OVERHEAD,
            camera_move=CameraMove.STATIC,
            face_visibility=FaceVisibilityMode.NONE,
            mouth_state=MouthStateMode.NONE,
            still_scene="Worn spiral notebook resting on a wooden workbench.",
            motion_action="Soft tungsten shimmer across the paper edge.",
            prop_focus=["notebook"],
            is_tight_insert=True,
        ),
    )
    manifest = _make_wardrobe_manifest(
        characters={"lead": Character(name="Elena")},
        props=[prop],
        shots=[perf_insert, broll_insert],
    )

    comp_perf = planner._build_static_insert_companion(
        perf_insert,
        manifest,
        comp_id="s001_b",
        group_id="cov_ins_s001",
        comp_duration=2.5,
        attempt_budget=3,
    )
    assert comp_perf.type is ShotType.PERFORMANCE
    assert comp_perf.props == []
    assert comp_perf.spec is not None and comp_perf.spec.prop_focus == []
    assert perf_insert.props == ["notebook"]

    comp_broll = planner._build_static_insert_companion(
        broll_insert,
        manifest,
        comp_id="s002_b",
        group_id="cov_ins_s002",
        comp_duration=2.5,
        attempt_budget=3,
    )
    assert comp_broll.type is ShotType.BROLL
    assert comp_broll.props == ["notebook"]


def test_shorten_overlong_static_insert_companion_has_empty_props() -> None:
    prop = PropDesign(
        id="drumstick",
        name="Hickory Drumstick",
        description="Scuffed wooden drumstick with black grip tape.",
    )
    insert = _make_shot(
        "s001",
        index=0,
        start=0.0,
        end=5.0,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        setting="Basement Studio",
        character="lead",
        characters=["lead"],
        props=["drumstick"],
        still_prompt="Close detail of hands gripping a wooden drumstick.",
        motion_prompt="Fingers roll the stick gently.",
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            camera_angle=CameraAnglePreset.OVERHEAD,
            camera_move=CameraMove.STATIC,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
            mouth_state=MouthStateMode.CLOSED,
            still_scene="Hands gripping a wooden drumstick.",
            motion_action="Fingers roll the stick gently.",
            prop_focus=["drumstick"],
            is_tight_insert=True,
        ),
    )
    manifest = _make_wardrobe_manifest(
        characters={"lead": Character(name="Marco")},
        props=[prop],
        shots=[insert],
    )
    analysis = Analysis(
        duration=5.0,
        tempo_bpm=120.0,
        beats=[0.5 * i for i in range(11)],
        bars=[0.0, 2.0, 4.0],
        bar_intensity=[0.5, 0.5, 0.5],
        vocal_windows=[],
        lyric_lines=[],
    )
    adjusted = planner._shorten_overlong_static_inserts(manifest, ProjectConfig(), analysis)
    assert adjusted == 1
    assert len(manifest.shots) == 2
    assert manifest.shots[0].props == ["drumstick"]
    assert manifest.shots[1].type is ShotType.PERFORMANCE
    assert manifest.shots[1].props == []


# ---------------------------------------------------------------------------
# 2. Location-bound wardrobe transitions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rules", "section_rules"),
    [
        (["Coat on in Coastal Cliff Road and Rooftop; studio tee in Basement Studio."], {}),
        (["Wear coat_on outdoors.", "Wear studio_tee indoors."], {}),
        (["Wear coat_on on Coastal Cliff Road.", "Wear studio_tee in Basement Studio."], {}),
        (["Use coat_on in exterior shots and studio_tee in interior shots."], {}),
        (["Keep coat_on outdoors; remove coat and wear studio_tee indoors."], {}),
        (
            [],
            {
                "Verse 1": ["Wear coat_on on Coastal Cliff Road."],
                "Chorus": ["Wear studio_tee inside Basement Studio."],
            },
        ),
        (["Wear the wool coat on the cliff; wear the studio tee in the basement."], {}),
    ],
)
def test_location_bound_wardrobe_detects_genuine_location_bindings(
    rules: list[str],
    section_rules: dict[str, list[str]],
) -> None:
    manifest = _make_wardrobe_manifest(rules=rules, section_rules=section_rules)
    assert (
        planner._character_has_location_bound_wardrobe(manifest.character, manifest.visual_bible)
        is True
    )


@pytest.mark.parametrize(
    ("rules", "section_rules"),
    [
        (["Start in coat_on for Verse 1, then change permanently to studio_tee for Verse 2."], {}),
        (["Start in coat_on for Verse 1, then change to studio_tee for Verse 2."], {}),
        (["The wardrobe change to studio_tee is permanent."], {}),
        (["Never switch back from studio_tee to coat_on in later scenes."], {}),
        (["The coat never returns after the bridge."], {}),
        (["In Basement Studio, start in coat_on and then remove coat for studio_tee."], {}),
        (["Wear coat_on inside Basement Studio; wear studio_tee indoors."], {}),
        (["Never wear coat_on in Basement Studio.", "Wear coat_on on Coastal Cliff Road."], {}),
        (["Wear coat_on in Act 1; wear studio_tee in Act 2."], {}),
        (
            [
                "Start in coat_on on Coastal Cliff Road, then switch permanently to "
                "studio_tee in Basement Studio."
            ],
            {},
        ),
        (
            [
                "Start in coat_on on the Rainy Street for Verse 1, then change to "
                "studio_tee in the Recording Studio for Verse 2."
            ],
            {},
        ),
        (
            [
                "Begin in coat_on on Coastal Cliff Road, then switch to "
                "studio_tee in Basement Studio."
            ],
            {},
        ),
        (
            [
                "Wear coat_on on Coastal Cliff Road in Verse 1; "
                "wear studio_tee in Basement Studio in Verse 2."
            ],
            {},
        ),
        ([], {"Verse 1": ["Wear coat_on."], "Chorus": ["Wear studio_tee."]}),
    ],
)
def test_location_bound_wardrobe_rejects_temporal_and_unanchored_rules(
    rules: list[str],
    section_rules: dict[str, list[str]],
) -> None:
    settings = [
        SetDesign(name="Coastal Cliff Road", description="Windy coastal road.", is_exterior=True),
        SetDesign(name="Rainy Street", description="Wet city avenue at night.", is_exterior=True),
        SetDesign(
            name="Basement Studio", description="Acoustic rehearsal room.", is_exterior=False
        ),
        SetDesign(
            name="Recording Studio", description="Vocal booth and control room.", is_exterior=False
        ),
    ]
    manifest = _make_wardrobe_manifest(rules=rules, section_rules=section_rules, settings=settings)
    assert (
        planner._character_has_location_bound_wardrobe(manifest.character, manifest.visual_bible)
        is False
    )
    assert not hasattr(planner, "_manifest_has_location_bound_wardrobe")


def test_location_bound_wardrobe_multi_cast_irreversible_isolation_and_layered_garments() -> None:
    lead = Character(
        name="Lead",
        wardrobe=[
            WardrobeState(id="coat_on", description="Heavy charcoal overcoat over black tee."),
            WardrobeState(id="studio_tee", description="Plain faded black tee, no coat."),
        ],
    )
    companion = Character(
        name="Companion",
        wardrobe=[
            WardrobeState(id="parka_out", description="Olive hooded parka over knit jersey."),
            WardrobeState(id="linen_in", description="Cream linen shirt, no parka."),
        ],
    )
    manifest = _make_wardrobe_manifest(
        rules=[
            "Lead's wardrobe never reverts to coat_on after Verse 1.",
            "Companion wears parka_out outdoors and linen_in indoors.",
        ],
        characters={"lead": lead, "companion": companion},
    )
    assert (
        planner._character_has_location_bound_wardrobe(
            lead, manifest.visual_bible, cast=manifest.characters, character_id="lead"
        )
        is False
    )
    assert (
        planner._character_has_location_bound_wardrobe(
            companion, manifest.visual_bible, cast=manifest.characters, character_id="companion"
        )
        is True
    )

    # Global irreversible wardrobe rule (names neither character) still vetoes everyone.
    global_veto = _make_wardrobe_manifest(
        rules=[
            "Wardrobe changes are permanent.",
            "Companion wears parka_out outdoors and linen_in indoors.",
        ],
        characters={"lead": lead, "companion": companion},
    )
    assert (
        planner._character_has_location_bound_wardrobe(
            companion,
            global_veto.visual_bible,
            cast=global_veto.characters,
            character_id="companion",
        )
        is False
    )

    # Non-wardrobe character rules (blocking, gaze, scars) must NOT abort location-bound wardrobe.
    base_rule = "Lead wears coat_on on the Coastal Cliff Road and studio_tee in Basement Studio."
    for non_wardrobe_rule in (
        "Lead never looks back at the camera.",
        "Lead never smiles again after the bridge.",
        "Lead has a permanent scar above one brow.",
        "Lead keeps eyes down for the rest of the verse.",
        "Lead walks down a one-way street.",
    ):
        non_wardrobe_manifest = _make_wardrobe_manifest(
            character=lead,
            rules=[base_rule, non_wardrobe_rule],
        )
        assert (
            planner._character_has_location_bound_wardrobe(lead, non_wardrobe_manifest.visual_bible)
            is True
        ), non_wardrobe_rule

    # Character-named permanent wardrobe rule (even without naming a state) still vetoes.
    named_wardrobe_veto = _make_wardrobe_manifest(
        character=lead,
        rules=[base_rule, "Lead's wardrobe change is permanent."],
    )
    assert (
        planner._character_has_location_bound_wardrobe(lead, named_wardrobe_veto.visual_bible)
        is False
    )

    # Layered-garment blind spot: studio_tee shares "tee" with "overcoat over black tee".
    for layered_rule in (
        "Wear the overcoat outdoors; wear the black tee indoors.",
        "Wear the overcoat over black tee outdoors; wear the black tee indoors.",
        "Wear the overcoat outdoors and the t-shirt indoors.",
    ):
        layered_manifest = _make_wardrobe_manifest(character=lead, rules=[layered_rule])
        assert (
            planner._character_has_location_bound_wardrobe(lead, layered_manifest.visual_bible)
            is True
        ), layered_rule

    # Set named "Stone Bridge" must not be misread as a song-section progression.
    bridge_manifest = _make_wardrobe_manifest(
        character=lead,
        settings=[
            SetDesign(
                name="Stone Bridge", description="Arched stone footbridge.", is_exterior=True
            ),
            SetDesign(name="Basement Studio", description="Acoustic studio.", is_exterior=False),
        ],
        rules=["Wear the overcoat on the Stone Bridge; wear the black tee in Basement Studio."],
    )
    assert (
        planner._character_has_location_bound_wardrobe(lead, bridge_manifest.visual_bible) is True
    )

    # Ambiguous plain-tee pair (both lack exclusive garments) must NOT match bare "tee".
    ambig_char = Character(
        name="Solo",
        wardrobe=[
            WardrobeState(id="black_tee", description="Plain black cotton tee."),
            WardrobeState(id="white_tee", description="Plain white cotton tee."),
        ],
    )
    ambig_manifest = _make_wardrobe_manifest(
        character=ambig_char,
        rules=["Wear the tee outdoors; wear the tee indoors."],
    )
    assert (
        planner._character_has_location_bound_wardrobe(ambig_char, ambig_manifest.visual_bible)
        is False
    )


def test_wardrobe_assign_location_bound_updates_current_and_preserves_setting_states() -> None:
    w = planner._Wardrobe(["coat_on", "studio_tee"], monotonic=True)
    seq = [
        ("s01", "Cliff", "coat_on"),
        ("s02", "Studio", "studio_tee"),
        ("s03", "Cliff", "coat_on"),
        ("s04", "Cliff", None),
        ("s05", "Cliff", "coat_on"),
    ]
    out = [
        w.assign(req, sid, setting=setting, allow_location_bound=True) for sid, setting, req in seq
    ]
    assert out == ["coat_on", "studio_tee", "coat_on", "coat_on", "coat_on"]
    assert w.current == "coat_on"
    assert w._setting_states["cliff"] == {0}

    # Transition forward to Studio, then open a brand-new exterior setting (Rooftop) in coat_on.
    assert (
        w.assign("studio_tee", "s06", setting="Studio", allow_location_bound=True) == "studio_tee"
    )
    assert w.assign("coat_on", "s07", setting="Rooftop", allow_location_bound=True) == "coat_on"
    assert w.current == "coat_on"
    assert w._setting_states["rooftop"] == {0}

    # Reverting inside Studio (which already hosted studio_tee) must remain blocked.
    assert (
        w.assign("studio_tee", "s08", setting="Studio", allow_location_bound=True) == "studio_tee"
    )
    assert w.assign("coat_on", "s09", setting="Studio", allow_location_bound=True) == "studio_tee"

    # Flashback stays transient and must NOT pollute _setting_states.
    assert (
        w.assign(
            "coat_on",
            "s10",
            is_flashback=True,
            setting="Studio",
            allow_location_bound=True,
        )
        == "coat_on"
    )
    assert w.current == "studio_tee"
    assert w._setting_states["studio"] == {1}

    # Flashback on an existing exterior setting (Cliff) or unseen setting (Alley) must NOT
    # pollute _setting_states or block legitimate present-day returns on location-bound timelines.
    assert (
        w.assign(
            "studio_tee",
            "s11",
            is_flashback=True,
            setting="Cliff",
            allow_location_bound=True,
        )
        == "studio_tee"
    )
    assert w._setting_states["cliff"] == {0}
    assert (
        w.assign(
            "studio_tee",
            "s12",
            is_flashback=True,
            setting="Alley",
            allow_location_bound=True,
        )
        == "studio_tee"
    )
    assert "alley" not in w._setting_states
    assert w.assign("coat_on", "s13", setting="Cliff", allow_location_bound=True) == "coat_on"
    assert (
        w.assign("studio_tee", "s14", setting="Studio", allow_location_bound=True) == "studio_tee"
    )
    assert w.assign("coat_on", "s15", setting="Alley", allow_location_bound=True) == "coat_on"
    assert w._setting_states["alley"] == {0}


def test_location_bound_wardrobe_multi_character_isolation_in_direct_shots() -> None:
    char_a = Character(
        name="Elena",
        wardrobe=[
            WardrobeState(id="coat_on", description="Heavy charcoal wool coat over sweater."),
            WardrobeState(id="studio_tee", description="Plain dark studio tee, no coat."),
        ],
    )
    char_b = Character(
        name="Marco",
        wardrobe=[
            WardrobeState(id="gala_suit", description="Tailored crimson blazer and silk scarf."),
            WardrobeState(id="rehearsal_vest", description="Olive knit waistcoat over shirt."),
        ],
    )
    shots = [
        _make_shot("s001", index=0, start=0.0, end=3.0, setting="Coastal Cliff Road"),
        _make_shot("s002", index=1, start=3.0, end=6.0, setting="Basement Studio"),
        _make_shot("s003", index=2, start=6.0, end=9.0, setting="Coastal Cliff Road"),
        _make_shot("s004", index=3, start=9.0, end=12.0, setting="Coastal Cliff Road"),
    ]
    manifest = _make_wardrobe_manifest(
        rules=["Wear coat_on outdoors.", "Wear studio_tee indoors."],
        characters={"a": char_a, "b": char_b},
        shots=shots,
    )
    assert planner._character_has_location_bound_wardrobe(char_a, manifest.visual_bible) is True
    assert planner._character_has_location_bound_wardrobe(char_b, manifest.visual_bible) is False

    class _StubLLM:
        def complete_json(
            self, *, system: str, content: list[dict[str, Any]], schema: type[Any], **_kw: Any
        ) -> Any:
            del system, content
            return schema.model_validate(
                {
                    "shots": [
                        {
                            "id": "s001",
                            "type": "performance",
                            "framing": "medium",
                            "setting": "Coastal Cliff Road",
                            "character": "a",
                            "characters": ["a", "b"],
                            "wardrobe": "coat_on",
                            "character_wardrobes": {"a": "coat_on", "b": "gala_suit"},
                            "still_scene": "Elena and Marco stand by the cliff rail.",
                            "motion_action": "Wind stirs their hair as they gaze out.",
                        },
                        {
                            "id": "s002",
                            "type": "performance",
                            "framing": "medium",
                            "setting": "Basement Studio",
                            "character": "a",
                            "characters": ["a", "b"],
                            "wardrobe": "studio_tee",
                            "character_wardrobes": {"a": "studio_tee", "b": "rehearsal_vest"},
                            "still_scene": "Elena and Marco rehearse inside the studio.",
                            "motion_action": "Both shift weight in rhythm.",
                        },
                        {
                            "id": "s003",
                            "type": "performance",
                            "framing": "medium",
                            "setting": "Coastal Cliff Road",
                            "character": "a",
                            "characters": ["a", "b"],
                            "wardrobe": "coat_on",
                            # Marco asks to revert to gala_suit, but only Elena is location-bound!
                            "character_wardrobes": {"a": "coat_on", "b": "gala_suit"},
                            "still_scene": "Elena and Marco return to the cliff rail.",
                            "motion_action": "Both pause facing the horizon.",
                        },
                        {
                            "id": "s004",
                            "type": "performance",
                            "framing": "medium",
                            "setting": "Coastal Cliff Road",
                            "character": "a",
                            "characters": ["a", "b"],
                            "wardrobe": None,
                            "still_scene": "Elena and Marco look down the coastal road.",
                            "motion_action": "Subtle breathing in the sea breeze.",
                        },
                    ]
                }
            )

    planner._direct_shots(manifest, ProjectConfig(), _StubLLM())  # type: ignore[arg-type]
    # Character A returns to coat_on and holds it on continuation s004 (requested=None).
    assert [s.character_wardrobes["a"] for s in manifest.shots] == [
        "coat_on",
        "studio_tee",
        "coat_on",
        "coat_on",
    ]
    # Character B remains strictly monotonic (cannot revert from rehearsal_vest to gala_suit).
    assert [s.character_wardrobes["b"] for s in manifest.shots] == [
        "gala_suit",
        "rehearsal_vest",
        "rehearsal_vest",
        "rehearsal_vest",
    ]


# ---------------------------------------------------------------------------
# 3. Wardrobe look-mismatch garment-lift disambiguation & single-cast fallback
# ---------------------------------------------------------------------------


def test_wardrobe_lift_disambiguation_reconciles_non_garment_lifts_and_skips_garment_lifts() -> (
    None
):
    lead = Character(
        name="Maya",
        appearance="Performer with dark hair.",
        wardrobe=[
            WardrobeState(id="tee", description="Plain charcoal cotton tee, no coat."),
            WardrobeState(id="coat", description="Heavy charcoal wool coat and silver crown."),
        ],
    )
    non_garment_lift = _make_shot(
        "s001",
        index=0,
        wardrobe="tee",
        still_prompt="Maya lifts the guitar strap across her shoulder in her charcoal wool coat.",
    )
    homograph_lift = _make_shot(
        "s002",
        index=1,
        wardrobe="tee",
        still_prompt="Maya lifts the crown of her head, wearing her heavy wool coat.",
    )
    clause_boundary_lift = _make_shot(
        "s003",
        index=2,
        wardrobe="tee",
        still_prompt="Maya lifts her chin in her heavy wool coat.",
    )
    garment_lift = _make_shot(
        "s004",
        index=3,
        wardrobe="tee",
        still_prompt="Maya lifts the wool coat off the wooden chair.",
    )
    manifest = _make_wardrobe_manifest(
        character=lead,
        shots=[non_garment_lift, homograph_lift, clause_boundary_lift, garment_lift],
    )

    assert prompt_lint.detect_wardrobe_look_mismatch(manifest, non_garment_lift) == (
        None,
        "tee",
        "coat",
        "coat",
    )
    assert prompt_lint.detect_wardrobe_look_mismatch(manifest, homograph_lift) == (
        None,
        "tee",
        "coat",
        "coat",
    )
    assert prompt_lint.detect_wardrobe_look_mismatch(manifest, clause_boundary_lift) == (
        None,
        "tee",
        "coat",
        "coat",
    )
    assert prompt_lint.detect_wardrobe_look_mismatch(manifest, garment_lift) is None

    # MEDIUM-1: toward/towards stop-word, comma clause boundary, and non-garment compounds.
    toward_lift = _make_shot(
        "s005",
        index=4,
        wardrobe="tee",
        still_prompt="Maya lifts her hand toward the heavy wool coat.",
    )
    towards_lift = _make_shot(
        "s006",
        index=5,
        wardrobe="tee",
        still_prompt="Maya lifts her gaze towards the heavy wool coat.",
    )
    comma_boundary_lift = _make_shot(
        "s007",
        index=6,
        wardrobe="tee",
        still_prompt="She lifts her arms, exposing the heavy wool coat.",
    )
    coat_of_arms_lift = _make_shot(
        "s008",
        index=7,
        wardrobe="tee",
        still_prompt="Maya lifts the bronze coat-of-arms off the wall, wearing her wool coat.",
    )
    tie_dye_lift = _make_shot(
        "s009",
        index=8,
        wardrobe="tee",
        still_prompt="Maya lifts a tie-dye banner overhead in her wool coat.",
    )
    railway_tie_lift = _make_shot(
        "s010",
        index=9,
        wardrobe="tee",
        still_prompt="Maya lifts a weathered railway tie beside the tracks in her wool coat.",
    )
    for shot_ok in (
        toward_lift,
        towards_lift,
        comma_boundary_lift,
        coat_of_arms_lift,
        tie_dye_lift,
        railway_tie_lift,
    ):
        assert prompt_lint._has_wardrobe_transition(shot_ok.still_prompt) is False, (
            shot_ok.still_prompt
        )
        assert prompt_lint.detect_wardrobe_look_mismatch(manifest, shot_ok) == (
            None,
            "tee",
            "coat",
            "coat",
        ), shot_ok.still_prompt

    # Compound non-garment uses also do not emit bogus garment tokens.
    assert "coat" not in prompt_lint._garment_tokens("A carved bronze coat-of-arms hangs above.")
    assert "tie" not in prompt_lint._garment_tokens("A faded tie-dye tapestry and a railway tie.")
    # Genuine lifting of a scarf modified by "tie-dye" still counts as a garment lift.
    assert (
        prompt_lint._has_wardrobe_transition("She lifts the tie-dye scarf off the bench.") is True
    )


def test_wardrobe_look_mismatch_single_cast_fallback_when_shot_character_is_none() -> None:
    lead = Character(
        name="Maya",
        appearance="Performer with dark hair.",
        wardrobe=[
            WardrobeState(id="tee", description="Plain charcoal cotton tee, no coat."),
            WardrobeState(id="coat", description="Heavy charcoal wool coat."),
        ],
    )
    shot = _make_shot(
        "s001",
        index=0,
        character=None,
        characters=[],
        wardrobe="tee",
        still_prompt="Maya stands calmly under streetlights in her heavy wool coat.",
    )
    single_cast_manifest = _make_wardrobe_manifest(
        characters={"solo": lead},
        shots=[shot],
    )
    assert prompt_lint.detect_wardrobe_look_mismatch(single_cast_manifest, shot) == (
        "solo",
        "tee",
        "coat",
        "coat",
    )
    report = prompt_repair.repair_manifest_prompts(single_cast_manifest)
    assert "s001" in report.pass_a_repaired_shot_ids
    assert shot.character_wardrobes["solo"] == "coat"
    assert shot.wardrobe == "coat"

    # Multi-cast manifest with shot.character=None must NOT guess a character.
    multi_shot = _make_shot(
        "s002",
        index=0,
        character=None,
        characters=[],
        wardrobe="tee",
        still_prompt="Performer stands under streetlights in a heavy wool coat.",
    )
    multi_manifest = _make_wardrobe_manifest(
        characters={"solo": lead, "other": Character(name="Devon", wardrobe=lead.wardrobe)},
        shots=[multi_shot],
    )
    assert prompt_lint.detect_wardrobe_look_mismatch(multi_manifest, multi_shot) is None


# ---------------------------------------------------------------------------
# 4. Closed-mouth vocal leak detection & safe scrubbing
# ---------------------------------------------------------------------------


def test_strip_motion_trespass_leaves_clean_multi_sentence_prose_untouched() -> None:
    clean = (
        "He pauses at the doorway. While the rain intensifies outside, his shoulders drop. "
        "With steady breath, he lowers his gaze. Hard shadows cut across the brick."
    )
    assert prompt_repair._strip_motion_trespass(clean, lock_mouth=True) == clean
    assert "doorway.the" not in prompt_repair._strip_motion_trespass(clean, lock_mouth=True)


@pytest.mark.parametrize(
    ("raw_motion", "expected"),
    [
        ("Walks down the aisle while rapping hard.", "Walks down the aisle."),
        ("Rapping into the vintage mic while swaying.", "Swaying."),
        (
            "Performer leans in, rapping into the vintage mic while swaying.",
            "Performer leans in while swaying.",
        ),
        ("Rapping to camera, shoulders rolling.", "Shoulders rolling."),
        (
            "He nods steadily, delivers the line, and steps forward.",
            "He nods steadily, and steps forward.",
        ),
        ("Lead sways slowly while singing the chorus.", "Lead sways slowly."),
        (
            "Lead sways slowly while singing the chorus into the vintage mic.",
            "Lead sways slowly.",
        ),
        (
            "Performer turns toward the glass while chanting the refrain.",
            "Performer turns toward the glass.",
        ),
        (
            "Performer paces forward, spitting bars to camera, fists clenched.",
            "Performer paces forward, fists clenched.",
        ),
        (
            "He pauses at the doorway. While rapping hard, his shoulders roll.",
            "He pauses at the doorway. His shoulders roll.",
        ),
        (
            "He steps forward while rapping with fierce energy.",
            "He steps forward with fierce energy.",
        ),
        (
            "He steps forward while rapping hard and nods.",
            "He steps forward and nods.",
        ),
        (
            "He nods steadily while rapping hard and pacing forward.",
            "He nods steadily while pacing forward.",
        ),
        ("He raps hard.", ""),
        ("She is singing loudly.", ""),
        ("The performer keeps rapping fiercely.", ""),
        ("He raps fiercely and nods to the rhythm.", "He nods to the rhythm."),
        ("He is rapping fiercely and nodding to the rhythm.", "He is nodding to the rhythm."),
        ("He raps fiercely and his shoulders drop.", "His shoulders drop."),
        (
            "He raps hard into the vintage studio microphone while leaning forward.",
            "Leaning forward.",
        ),
        (
            "He raps into the old brass handheld microphone while leaning forward.",
            "Leaning forward.",
        ),
        ("She sings softly, swaying to the beat.", "Swaying to the beat."),
        ("Mouth open singing loudly, he steps forward.", "He steps forward."),
        ("He steps forward with his mouth open in song.", "He steps forward."),
        ("He leans forward, mouth open.", "He leans forward."),
        (
            "He pauses at the doorway. He raps fiercely and nods to the rhythm. "
            "While the rain intensifies outside, his shoulders drop.",
            "He pauses at the doorway. He nods to the rhythm. "
            "While the rain intensifies outside, his shoulders drop.",
        ),
        ("Wind sweeps across the rooftop as she sings softly.", "Wind sweeps across the rooftop."),
        ("The kettle sings softly while he raps hard.", "The kettle sings softly."),
        ("Rain falls on the glass while he raps hard.", "Rain falls on the glass."),
        ("She stands in the wind and sings softly.", "She stands in the wind."),
    ],
)
def test_strip_motion_trespass_scrubs_closed_mouth_vocal_leaks_grammatically(
    raw_motion: str,
    expected: str,
) -> None:
    cleaned = prompt_repair._strip_motion_trespass(raw_motion, lock_mouth=True)
    assert cleaned == expected
    assert prompt_lint.find_closed_mouth_vocal_leak(cleaned) is None
    # Verify zero broken-grammar lint errors on scrubbed output.
    issues: list[prompt_lint.LintIssue] = []
    prompt_lint._check_common_hygiene(cleaned, shot_id="s001", modality="motion", issues=issues)
    assert issues == [], f"Hygiene issues on {cleaned!r}: {issues}"


def test_clean_vocal_scrub_sentence_drops_bare_subject_with_aux_and_space() -> None:
    assert prompt_repair._clean_vocal_scrub_sentence("He .") == ""
    assert prompt_repair._clean_vocal_scrub_sentence("She is .") == ""
    assert prompt_repair._clean_vocal_scrub_sentence("The lead keeps .") == ""


@pytest.mark.parametrize(
    "benign_motion",
    [
        "The kettle sings softly on the burner as steam rises.",
        "Cold wind sings out through the tall pine branches.",
        "The wind howls and sings softly through the cables.",
        "The wires sing softly in the winter gale.",
        "Overhead power cables hum and sing softly.",
        "The old copper kettle whistles and sings softly on the stove.",
        "Distant frogs sing loudly near the pond.",
        "He raps on the door twice before stepping back.",
        "She raps hard on the oak door.",
        "She raps gently on the frosted windowpane.",
        "He raps against the wooden table with a pen.",
        "She raps her ringed knuckles on the oak door.",
        "She raps her knuckles gently against the wooden table.",
        "They rap sharply on the frosted glass.",
        "He delivers a sharp glance toward the exit.",
    ],
)
def test_closed_mouth_vocal_leak_avoids_inanimate_and_non_vocal_false_positives(
    benign_motion: str,
) -> None:
    assert prompt_lint.find_closed_mouth_vocal_leak(benign_motion) is None
    assert prompt_repair._strip_motion_trespass(benign_motion, lock_mouth=True) == benign_motion


def test_lipsync_shots_preserve_vocal_delivery_phrases() -> None:
    manifest = _make_wardrobe_manifest()
    shot = _make_shot(
        "s001",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        lock_mouth=False,
        lyrics="Every line carries weight",
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            camera_move=CameraMove.STATIC,
            face_visibility=FaceVisibilityMode.FRONTAL,
            mouth_state=MouthStateMode.SINGING,
            still_scene="Lead faces the lens with calm intensity.",
            motion_action="Lead delivers the line directly to camera while rapping hard.",
        ),
    )
    issues = prompt_lint.lint_shot_prompts(
        manifest,
        shot,
        still_prompt=shot.spec.still_scene,  # type: ignore[union-attr]
        motion_prompt=shot.spec.motion_action,  # type: ignore[union-attr]
    )
    assert not any(i.rule == "prose_axis_trespass" for i in issues)
    assert (
        prompt_repair._strip_motion_trespass(
            "Lead delivers the line directly to camera while rapping hard.",
            lock_mouth=False,
        )
        == "Lead delivers the line directly to camera while rapping hard."
    )


def test_pass_a_demotion_of_mid_vocal_coverage_lipsync_scrubs_vocal_leak_cleanly() -> None:
    sung_shot = _make_shot(
        "s001",
        index=0,
        start=0.0,
        end=4.0,
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        setting="Basement Studio",
        character="lead",
        characters=["lead"],
        wardrobe="studio_tee",
        lyrics="Hold the pulse steady tonight",
        lock_mouth=False,
        still_prompt="Lead faces forward inside Basement Studio.",
        motion_prompt="Lead delivers the verse directly to lens with subtle head nods.",
        spec=ShotSpec(
            framing=Framing.MEDIUM_CLOSE,
            camera_move=CameraMove.STATIC,
            face_visibility=FaceVisibilityMode.FRONTAL,
            mouth_state=MouthStateMode.SINGING,
            still_scene="Lead faces forward inside Basement Studio.",
            motion_action="Lead delivers the verse directly to lens with subtle head nods.",
        ),
    )
    # 1.6s of aligned lyrics inside [4.0, 8.0] => ratio=0.40 ("mid" bucket, < 0.45 Pass-A threshold)
    # so initial_lint does NOT flag s002, yet Pass A demotes s002 to mouth-locked PERFORMANCE.
    sliver_shot = _make_shot(
        "s002",
        index=1,
        start=4.0,
        end=8.0,
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        setting="Basement Studio",
        character="lead",
        characters=["lead"],
        wardrobe="studio_tee",
        lyrics="",
        lock_mouth=False,
        still_prompt="Lead leans forward beside the mic stand inside Basement Studio.",
        motion_prompt="Walks down the aisle while rapping hard into the vintage mic.",
        spec=ShotSpec(
            framing=Framing.MEDIUM_CLOSE,
            camera_move=CameraMove.STATIC,
            face_visibility=FaceVisibilityMode.FRONTAL,
            mouth_state=MouthStateMode.SINGING,
            still_scene="Lead leans forward beside the mic stand inside Basement Studio.",
            motion_action="Walks down the aisle while rapping hard into the vintage mic.",
        ),
    )
    manifest = _make_wardrobe_manifest(
        characters={
            "lead": Character(
                name="Lead",
                appearance="Performer with short hair.",
                wardrobe=[
                    WardrobeState(id="coat_on", description="Heavy charcoal wool coat."),
                    WardrobeState(id="studio_tee", description="Plain dark studio tee, no coat."),
                ],
            )
        },
        shots=[sung_shot, sliver_shot],
    )
    analysis = Analysis(
        duration=8.0,
        tempo_bpm=120.0,
        beats=[0.5 * i for i in range(17)],
        bars=[0.0, 2.0, 4.0, 6.0],
        bar_intensity=[0.6, 0.6, 0.6, 0.6],
        vocal_windows=[TimeSpan(start=0.0, end=5.6)],
        lyric_lines=[
            LyricLine(
                text="Hold the pulse steady tonight",
                section="Verse 1",
                start=0.0,
                end=4.0,
                timing_source="aligned",
            ),
            LyricLine(
                text="Carry through",
                section="Verse 1",
                start=4.0,
                end=5.6,
                timing_source="aligned",
            ),
        ],
    )
    report = prompt_repair.repair_manifest_prompts(manifest, analysis=analysis)
    assert sliver_shot.type is ShotType.PERFORMANCE
    assert sliver_shot.lock_mouth is True
    assert sliver_shot.spec is not None
    assert sliver_shot.spec.mouth_state is MouthStateMode.CLOSED
    assert sliver_shot.spec.motion_action == "Walks down the aisle."
    assert not any(i.rule == "prose_axis_trespass" for i in report.final_lint.issues), (
        report.final_lint.issues
    )


def test_check_retry_prose_trespass_flags_closed_mouth_vocal_leaks() -> None:
    closed_by_flag = _make_shot(
        "s010",
        shot_type=ShotType.PERFORMANCE,
        lock_mouth=True,
        spec=ShotSpec(framing=Framing.MEDIUM, mouth_state=MouthStateMode.NONE),
    )
    closed_by_spec = _make_shot(
        "s011",
        shot_type=ShotType.PERFORMANCE,
        lock_mouth=False,
        spec=ShotSpec(framing=Framing.MEDIUM, mouth_state=MouthStateMode.CLOSED),
    )
    open_lipsync = _make_shot(
        "s012",
        shot_type=ShotType.LIPSYNC,
        lock_mouth=False,
        spec=ShotSpec(framing=Framing.CLOSE_UP, mouth_state=MouthStateMode.SINGING),
    )

    for vocal_prose in (
        "Performer paces forward while rapping hard.",
        "Lead leans in, delivers the line to camera.",
        "Performer sways and sings the chorus.",
        "Performer nods while chanting the refrain.",
        "Performer steps up spitting bars into the mic.",
        "Mouth open singing loudly, he steps forward.",
        "Wind sweeps across the rooftop as she sings softly.",
        "The wind howls and Elena sings softly.",
    ):
        assert any(
            i.rule == "prose_axis_trespass"
            for i in prompt_lint.check_retry_prose_trespass(
                closed_by_flag, AssetKind.VIDEO, vocal_prose
            )
        ), vocal_prose
        assert any(
            i.rule == "prose_axis_trespass"
            for i in prompt_lint.check_retry_prose_trespass(
                closed_by_spec, AssetKind.VIDEO, vocal_prose
            )
        ), vocal_prose
        assert (
            prompt_lint.check_retry_prose_trespass(open_lipsync, AssetKind.VIDEO, vocal_prose) == []
        ), vocal_prose

    # Benign non-vocal motion passes on closed-mouth shots.
    for clean_prose in (
        "He pauses at the doorway. While the rain intensifies outside, his shoulders drop.",
        "The kettle sings softly on the stove.",
        "The wind howls and sings softly through the cables.",
        "The wires sing softly in the winter gale.",
        "He raps on the door twice.",
        "She raps hard on the oak door.",
        "She raps gently on the frosted windowpane.",
        "He raps against the wooden table with a pen.",
        "She raps her ringed knuckles on the oak door.",
    ):
        assert (
            prompt_lint.check_retry_prose_trespass(closed_by_flag, AssetKind.VIDEO, clean_prose)
            == []
        ), clean_prose
