# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for still-setting budget, silhouetted crowds,
uninhabited B-roll hygiene, companion props, location-bound wardrobe, and
closed-mouth performance motion scrubbing.
"""

from __future__ import annotations

from typing import Any

from mvdirector.comfy.profiles import PromptDialectSpec
from mvdirector.config import ProjectConfig
from mvdirector.models import (
    AssetState,
    AudioSlice,
    CameraAnglePreset,
    CameraMove,
    Character,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MouthStateMode,
    PropDesign,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import planner, prompt_lint, prompt_repair
from mvdirector.planning.renderer import (
    render_negative_prompt,
    render_still_prompt_with_report,
)
from mvdirector.planning.resolver import ResolveContext, resolve_shot_intent


def _make_manifest(
    *,
    shots: list[Shot],
    settings: list[SetDesign] | None = None,
    props: list[PropDesign] | None = None,
    rules: list[str] | None = None,
    style: str = "Crisp 35mm indie cinema.",
    palette: str = "Warm amber and deep indigo shadow.",
    wardrobe: list[WardrobeState] | None = None,
    use_multi_cast: bool = False,
) -> Manifest:
    lead = Character(
        name="Maya",
        appearance=(
            "Mid-20s vocalist with warm olive skin, wavy dark hair, expressive brown eyes, "
            "and silver hoop earrings."
        ),
        invariants="Same face, wavy hair, and silver hoops across every frame.",
        wardrobe=wardrobe
        or [
            WardrobeState(
                id="coat_on",
                description="Heavy wool trench coat over knit turtleneck and dark boots.",
            ),
            WardrobeState(
                id="studio_tee",
                description="Faded charcoal linen shirt with rolled sleeves and jeans.",
            ),
        ],
    )
    bible = VisualBible(
        concept="A touring indie singer moves from windswept cliffs to an intimate rehearsal loft.",
        style=style,
        palette=palette,
        lighting="Natural motivated light matching each location.",
        negative_prompt="blurry, watermark, logos",
        settings=settings
        or [
            SetDesign(
                name="Coastal Cliff Road",
                description=(
                    "Exterior vantage of a windswept two-lane coastal highway curving above "
                    "rocky tidepools at golden sunrise."
                ),
                lighting="Sunrise: low amber rim light, cool ocean mist in shadows.",
            ),
            SetDesign(
                name="Basement Studio",
                description=(
                    "Interior vantage of a cramped brick basement rehearsal room lit by one "
                    "warm pendant lamp and acoustic foam walls."
                ),
                lighting="Night interior: warm overhead tungsten key, deep cool corner shadows.",
            ),
        ],
        props=props or [],
        rules=rules or [],
    )
    return Manifest(
        title="Coastal Tour",
        duration=30.0,
        fps=24,
        character=lead,
        characters={"maya": lead} if use_multi_cast else {},
        primary_character="maya" if use_multi_cast else None,
        visual_bible=bible,
        shots=shots,
    )


def _make_shot(
    shot_id: str,
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.MEDIUM_CLOSE,
    setting: str = "Basement Studio",
    wardrobe: str | None = "studio_tee",
    still_prompt: str = "Maya stands beside the brick wall holding a brass lantern.",
    motion_prompt: str = "Subtle head nod on the beat.",
    props: list[str] | None = None,
    lock_mouth: bool = False,
    camera_move: CameraMove = CameraMove.STATIC,
    face_visibility: FaceVisibilityMode | None = None,
    mouth_state: MouthStateMode | None = None,
    start: float = 0.0,
    end: float = 3.0,
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=end,
        type=shot_type,
        framing=framing,
        section="Verse 1",
        setting=setting,
        wardrobe=wardrobe if shot_type.shows_singer else None,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        props=props or [],
        lock_mouth=lock_mouth,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        num_frames=72,
        still=AssetState(attempts_allowed=3),
        video=AssetState(attempts_allowed=3),
        spec=ShotSpec(
            framing=framing,
            camera_angle=CameraAnglePreset.EYE_LEVEL,
            camera_move=camera_move,
            face_visibility=face_visibility,
            mouth_state=mouth_state,
            still_scene=still_prompt,
            motion_action=motion_prompt,
        ),
    )


class TestUnplatedSettingAndLightingPreservation:
    def test_unplated_character_ref_preserves_setting_and_lighting_and_backdrop_cue(self) -> None:
        lantern = PropDesign(
            id="lantern",
            name="Brass Lantern",
            description=(
                "A weathered handheld brass storm lantern with warm glass globe and handle."
            ),
        )
        shot = _make_shot(
            "s01",
            setting="Basement Studio",
            props=["lantern"],
            still_prompt=(
                "Maya stands calm at room center, holding the brass lantern near chest height, "
                "shoulders squared and steady eyes meeting the lens."
            ),
        )
        manifest = _make_manifest(shots=[shot], props=[lantern])
        resolved = resolve_shot_intent(
            manifest,
            shot,
            context=ResolveContext(reference_attached=True, plate_attached=False),
        )
        dialect = PromptDialectSpec(still_word_budget=125)
        prompt, clamps = render_still_prompt_with_report(
            resolved,
            dialect=dialect,
            bound_references=["reference_image", "reference_face"],
        )

        assert "Setting: Interior vantage of a cramped brick basement rehearsal room" in prompt
        assert "Lighting: Night interior: warm overhead tungsten key" in prompt
        assert "replacing the reference sheet's plain backdrop" in prompt
        assert not any(c.axis in ("budget:setting", "budget:lighting") for c in clamps)

    def test_plated_shot_omits_backdrop_replacement_note(self) -> None:
        shot = _make_shot("s01", setting="Basement Studio")
        manifest = _make_manifest(shots=[shot])
        resolved = resolve_shot_intent(
            manifest,
            shot,
            context=ResolveContext(reference_attached=True, plate_attached=True),
        )
        prompt, _ = render_still_prompt_with_report(
            resolved,
            dialect=PromptDialectSpec(still_word_budget=125),
            bound_references=["reference_image", "set_image"],
        )
        assert "replacing the reference sheet's plain backdrop" not in prompt


class TestSilhouetteAwareAntiClone:
    def test_silhouetted_crowd_uses_silhouette_anti_clone_wording(self) -> None:
        shot = _make_shot(
            "s02",
            setting="Coastal Cliff Road",
            wardrobe="coat_on",
            still_prompt=(
                "Maya stands on the asphalt road in wool trench coat, eyes on lens, "
                "faceless silhouetted onlookers lining the ridge behind her."
            ),
        )
        manifest = _make_manifest(
            shots=[shot],
            rules=["Crowd appears only as anonymous backlit silhouettes."],
        )
        resolved = resolve_shot_intent(
            manifest,
            shot,
            context=ResolveContext(reference_attached=True),
        )
        prompt, _ = render_still_prompt_with_report(
            resolved,
            dialect=PromptDialectSpec(still_word_budget=125),
            bound_references=["reference_image", "reference_face"],
        )
        assert "dark, faceless backlit silhouettes distinct from the foreground subject" in prompt
        assert "varied everyday attire" not in prompt

    def test_normal_crowd_keeps_varied_everyday_attire_anti_clone(self) -> None:
        shot = _make_shot(
            "s03",
            setting="Coastal Cliff Road",
            wardrobe="coat_on",
            still_prompt=(
                "Maya stands on the plaza in wool trench coat while commuters walk across "
                "the sunlit square behind her."
            ),
        )
        manifest = _make_manifest(shots=[shot])
        resolved = resolve_shot_intent(
            manifest,
            shot,
            context=ResolveContext(reference_attached=True),
        )
        prompt, _ = render_still_prompt_with_report(
            resolved,
            dialect=PromptDialectSpec(still_word_budget=125),
            bound_references=["reference_image", "reference_face"],
        )
        assert "varied everyday attire distinct from the foreground subject" in prompt


class TestUninhabitedBrollHygiene:
    def test_empty_room_and_architectural_silhouette_broll_strip_performer_and_prop_leaks(
        self,
    ) -> None:
        shots = [
            _make_shot(
                "s04",
                shot_type=ShotType.BROLL,
                framing=Framing.WIDE,
                setting="Basement Studio",
                face_visibility=FaceVisibilityMode.NONE,
                mouth_state=MouthStateMode.NONE,
                still_prompt=(
                    "An empty brick basement rehearsal room with a single wooden chair under "
                    "a hanging pendant lamp."
                ),
            ),
            _make_shot(
                "s05",
                shot_type=ShotType.BROLL,
                framing=Framing.WIDE,
                setting="Coastal Cliff Road",
                face_visibility=FaceVisibilityMode.NONE,
                mouth_state=MouthStateMode.NONE,
                still_prompt=(
                    "A misty coastal skyline at dusk with a suspension bridge silhouette "
                    "spanning the distant bay and empty guardrail in foreground."
                ),
            ),
        ]
        manifest = _make_manifest(
            shots=shots,
            style=(
                "Gritty live-action indie rock on 35mm film. "
                "Low-angle power framing and kinetic handheld drive the performance."
            ),
            palette=(
                "Warm amber and slate-blue shadows, with bright highlights on jackets and "
                "the electric guitar."
            ),
        )
        for shot in shots:
            resolved = resolve_shot_intent(manifest, shot, context=ResolveContext())
            prompt, _ = render_still_prompt_with_report(
                resolved, dialect=PromptDialectSpec(still_word_budget=125)
            )
            neg = render_negative_prompt(resolved, dialect=PromptDialectSpec())
            assert "uninhabited empty scene with no people" in prompt
            assert "drive the performance" not in prompt
            assert "jackets" not in prompt
            assert "electric guitar" not in prompt
            assert "35mm film" in prompt
            assert "people" in neg and "performer" in neg

        # Explicit blank negative_prompt stays blank so NAG switch pruning works cleanly.
        manifest.visual_bible.negative_prompt = ""
        blank_res = resolve_shot_intent(manifest, shots[0], context=ResolveContext())
        assert render_negative_prompt(blank_res, dialect=PromptDialectSpec()) == ""

    def test_hands_detail_or_crowd_broll_is_not_marked_uninhabited(self) -> None:
        shot = _make_shot(
            "s06",
            shot_type=ShotType.BROLL,
            framing=Framing.CLOSE_UP,
            setting="Basement Studio",
            face_visibility=FaceVisibilityMode.NONE,
            mouth_state=MouthStateMode.NONE,
            still_prompt="Weathered hands strum steel acoustic strings beside a warm floor lamp.",
        )
        manifest = _make_manifest(shots=[shot])
        resolved = resolve_shot_intent(manifest, shot, context=ResolveContext())
        prompt, _ = render_still_prompt_with_report(resolved)
        assert "uninhabited empty scene with no people" not in prompt


class TestStaticInsertCompanionProps:
    def test_performance_companion_does_not_inherit_unmentioned_detail_props(self) -> None:
        insert = _make_shot(
            "s01",
            shot_type=ShotType.PERFORMANCE,
            framing=Framing.CLOSE_UP,
            setting="Basement Studio",
            props=["lantern"],
            lock_mouth=True,
            still_prompt="Close-up of Maya's hands resting on a brass lantern on the bench.",
        )
        manifest = _make_manifest(shots=[insert])
        comp = planner._build_static_insert_companion(
            insert,
            manifest,
            comp_id="s01_b",
            group_id="cov_ins_s01",
            comp_duration=1.8,
            attempt_budget=3,
        )
        assert comp.type is ShotType.PERFORMANCE
        assert comp.props == []
        assert "pauses in composed focus" in comp.still_prompt


class TestLocationBoundWardrobeAndReconciliation:
    def test_location_bound_wardrobe_rule_allows_switching_across_locations(self) -> None:
        shots = [
            _make_shot("s01", setting="Coastal Cliff Road", start=0.0, end=3.0),
            _make_shot("s02", setting="Basement Studio", start=3.0, end=6.0),
            _make_shot("s03", setting="Coastal Cliff Road", start=6.0, end=9.0),
            _make_shot("s04", setting="Harbor Rooftop", start=9.0, end=12.0),
        ]
        manifest = _make_manifest(
            shots=shots,
            settings=[
                SetDesign(name="Coastal Cliff Road", description="Windy highway above the sea."),
                SetDesign(name="Basement Studio", description="Warm brick basement room."),
                SetDesign(name="Harbor Rooftop", description="Rainy flat tar rooftop at dusk."),
            ],
            rules=["Coat on in coastal cliff road and rooftop; studio tee in basement studio."],
        )

        class _LocationWardrobeLLM:
            def complete_json(
                self, *, system: str, content: list[dict[str, Any]], schema: type[Any], **_kw: Any
            ) -> Any:
                return schema.model_validate(
                    {
                        "shots": [
                            {
                                "id": "s01",
                                "type": "performance",
                                "framing": "medium",
                                "setting": "Coastal Cliff Road",
                                "wardrobe": "coat_on",
                                "still_prompt": "Maya stands on the cliff road.",
                                "motion_prompt": "Wind shifts her hair.",
                            },
                            {
                                "id": "s02",
                                "type": "performance",
                                "framing": "medium",
                                "setting": "Basement Studio",
                                "wardrobe": "studio_tee",
                                "still_prompt": "Maya leans against the basement wall.",
                                "motion_prompt": "Subtle sway on the beat.",
                            },
                            {
                                "id": "s03",
                                "type": "performance",
                                "framing": "medium",
                                "setting": "Coastal Cliff Road",
                                "wardrobe": "coat_on",
                                "still_prompt": "Maya returns to the cliff road.",
                                "motion_prompt": "Steady gaze toward the horizon.",
                            },
                            {
                                "id": "s04",
                                "type": "performance",
                                "framing": "medium",
                                "setting": "Harbor Rooftop",
                                "wardrobe": "coat_on",
                                "still_prompt": "Maya stands on the wet rooftop.",
                                "motion_prompt": "Rain beads on her shoulders.",
                            },
                        ]
                    }
                )

        assert planner._manifest_has_location_bound_wardrobe(manifest) is True
        planner._direct_shots(manifest, ProjectConfig(), _LocationWardrobeLLM())  # type: ignore[arg-type]
        assert [s.wardrobe for s in manifest.shots] == [
            "coat_on",
            "studio_tee",
            "coat_on",
            "coat_on",
        ]

    def test_lifting_prop_does_not_suppress_wardrobe_reconciliation_on_single_cast(self) -> None:
        shot = _make_shot(
            "s08",
            shot_type=ShotType.PERFORMANCE,
            setting="Coastal Cliff Road",
            wardrobe="studio_tee",
            still_prompt=(
                "Maya in her heavy wool trench coat lifts the guitar strap over her head "
                "and hands the instrument to a stagehand."
            ),
        )
        manifest = _make_manifest(shots=[shot], use_multi_cast=True)
        assert shot.character is None
        assert prompt_lint.detect_wardrobe_look_mismatch(manifest, shot) == (
            "maya",
            "studio_tee",
            "coat_on",
            "coat",
        )
        prompt_repair.repair_manifest_prompts(manifest)
        assert shot.wardrobe == "coat_on"
        assert shot.character_wardrobes["maya"] == "coat_on"

    def test_lifting_garment_itself_remains_treated_as_wardrobe_transition(self) -> None:
        shot = _make_shot(
            "s09",
            shot_type=ShotType.PERFORMANCE,
            setting="Basement Studio",
            wardrobe="studio_tee",
            still_prompt="Maya lifting the heavy wool trench coat off a wooden stool.",
        )
        manifest = _make_manifest(shots=[shot], use_multi_cast=True)
        assert prompt_lint.detect_wardrobe_look_mismatch(manifest, shot) is None


class TestClosedMouthPerformanceVocalScrub:
    def test_pass_a_scrubs_rapping_and_delivers_line_on_locked_mouth_performance(self) -> None:
        s1 = _make_shot(
            "s10",
            shot_type=ShotType.PERFORMANCE,
            lock_mouth=True,
            mouth_state=MouthStateMode.CLOSED,
            motion_prompt=(
                "Strides across the wet pavement, rapping hard with a crisp shoulder bounce."
            ),
        )
        s2 = _make_shot(
            "s11",
            shot_type=ShotType.PERFORMANCE,
            lock_mouth=True,
            mouth_state=MouthStateMode.CLOSED,
            motion_prompt=("Delivers the line with quiet intensity, a slow nod on the downbeat."),
        )
        s3 = _make_shot(
            "s12",
            shot_type=ShotType.LIPSYNC,
            lock_mouth=False,
            mouth_state=MouthStateMode.SINGING,
            motion_prompt="Delivers the verse with steady head nods on the backbeat.",
        )
        manifest = _make_manifest(shots=[s1, s2, s3])
        prompt_repair.repair_manifest_prompts(manifest)

        assert "rapping" not in s1.motion_prompt.lower()
        assert "strides across the wet pavement" in s1.motion_prompt.lower()
        assert "delivers the line" not in s2.motion_prompt.lower()
        assert s2.motion_prompt[0].isupper()
        assert "slow nod on the downbeat" in s2.motion_prompt.lower()
        # Lip-sync shots keep their vocal-delivery wording untouched.
        assert "delivers the verse" in s3.motion_prompt.lower()
