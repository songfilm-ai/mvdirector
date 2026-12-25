# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Section-level set, lighting and screen-direction continuity (typed fields only)."""

from __future__ import annotations

from mvdirector.config import PlanningConfig
from mvdirector.models import (
    AudioSlice,
    Character,
    ColorTemperature,
    Framing,
    LightingPolarity,
    Manifest,
    SetDesign,
    SetWeather,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
    color_temperatures_clash,
    section_listed,
)
from mvdirector.planning import prompts
from mvdirector.planning.planner import SetReply
from mvdirector.planning.prompt_lint import lint_manifest_prompts
from mvdirector.planning.section_lock import (
    apply_section_continuity_lock,
    find_section_continuity_breaks,
)


def _shot(
    idx: int,
    *,
    section: str,
    setting: str,
    side: str = "",
    lighting: LightingPolarity | None = None,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    flashback: bool = False,
) -> Shot:
    start = float(idx * 3)
    return Shot(
        id=f"s{idx:03d}",
        index=idx,
        start=start,
        end=start + 3.0,
        type=shot_type,
        framing=framing,
        section=section,
        setting=setting,
        camera_side=side,  # type: ignore[arg-type]
        is_flashback=flashback,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/s{idx:03d}.wav", start=start, end=start + 3, head_handle=0
        ),
        num_frames=49,
        spec=ShotSpec(
            framing=framing,
            still_scene="She stands still, looking down the road.",
            lighting_override=lighting,
        ),
    )


def _manifest(shots: list[Shot], settings: list[SetDesign]) -> Manifest:
    return Manifest(
        title="Continuity",
        duration=float(len(shots) * 3),
        fps=24,
        character=Character(
            name="Ana",
            appearance="Short dark hair",
            wardrobe=[WardrobeState(id="base", description="Grey wool coat")],
        ),
        visual_bible=VisualBible(
            settings=settings,
            lighting_polarity=LightingPolarity.NATURAL_DAYLIGHT,
            is_realistic_style=True,
        ),
        shots=shots,
    )


ROAD = SetDesign(
    name="Coastal Road",
    sections=["Chorus", "Outro"],
    description="A two-lane coastal road with a lighthouse on the headland and a low stone wall.",
    is_exterior=True,
    lighting_polarity=LightingPolarity.GOLDEN_HOUR,
    weather=SetWeather.POST_RAIN_WET,
)
CHAPEL = SetDesign(
    name="Chapel",
    sections=["Verse 1"],
    description="A small stone chapel interior with wooden pews.",
    is_exterior=False,
    lighting_polarity=LightingPolarity.CANDLELIT_WARM,
)
STUDIO = SetDesign(name="Rehearsal Room", description="Bare rehearsal room.", is_exterior=False)


def test_color_temperature_comes_from_the_typed_polarity() -> None:
    assert LightingPolarity.CANDLELIT_WARM.color_temperature is ColorTemperature.WARM
    assert LightingPolarity.MOONLIT_NIGHT.color_temperature is ColorTemperature.COOL
    assert color_temperatures_clash(ColorTemperature.WARM, ColorTemperature.COOL)
    assert not color_temperatures_clash(ColorTemperature.WARM, ColorTemperature.NEUTRAL)
    assert not color_temperatures_clash(None, ColorTemperature.COOL)
    assert section_listed(["Chorus"], "chorus: Ana")
    assert not section_listed(["Chorus"], "Verse 1")


def test_a_shot_on_another_sections_set_moves_to_this_sections_set() -> None:
    shots = [
        _shot(0, section="Chorus", setting="Coastal Road"),
        _shot(1, section="Chorus", setting="Chapel"),  # Chapel is declared for Verse 1 only
        _shot(2, section="Chorus", setting="Rehearsal Room"),  # declared for any section
        _shot(3, section="Chorus", setting="Chapel", flashback=True),  # memory beat
    ]
    m = _manifest(shots, [ROAD, CHAPEL, STUDIO])
    stats = apply_section_continuity_lock(m)
    assert [s.setting for s in m.shots] == [
        "Coastal Road",
        "Coastal Road",
        "Rehearsal Room",
        "Chapel",
    ]
    assert stats.sets_relocked == 1


def test_a_warm_cool_relight_inside_a_section_falls_back_to_the_set() -> None:
    shots = [
        _shot(0, section="Outro", setting="Coastal Road"),  # golden hour: warm
        _shot(1, section="Outro", setting="Coastal Road", lighting=LightingPolarity.MOONLIT_NIGHT),
        _shot(2, section="Outro", setting="Coastal Road", lighting=LightingPolarity.NEON_PRACTICAL),
        _shot(3, section="Bridge", setting="Coastal Road", lighting=LightingPolarity.MOONLIT_NIGHT),
    ]
    m = _manifest(shots, [ROAD])
    stats = apply_section_continuity_lock(m)
    assert m.shots[1].spec is not None and m.shots[1].spec.lighting_override is None
    # A mixed (neon) relight does not clash, and a new section may change the light.
    assert m.shots[2].spec is not None
    assert m.shots[2].spec.lighting_override is LightingPolarity.NEON_PRACTICAL
    assert m.shots[3].spec is not None
    assert m.shots[3].spec.lighting_override is LightingPolarity.MOONLIT_NIGHT
    assert stats.lighting_overrides_dropped == 1


def test_exterior_screen_direction_holds_inside_a_section_but_interiors_keep_coverage() -> None:
    shots = [
        _shot(0, section="Chorus", setting="Coastal Road", side="left"),
        _shot(1, section="Chorus", setting="Coastal Road", side="right"),
        _shot(2, section="Chorus", setting="Coastal Road", side="center"),
        _shot(3, section="Verse 1", setting="Chapel", side="left"),
        _shot(4, section="Verse 1", setting="Chapel", side="right"),
        _shot(5, section="Outro", setting="Coastal Road", side="right"),
    ]
    m = _manifest(shots, [ROAD, CHAPEL])
    stats = apply_section_continuity_lock(m)
    assert [s.camera_side for s in m.shots] == ["left", "left", "center", "left", "right", "right"]
    assert stats.camera_sides_relocked == 1


def test_lint_flags_what_the_lock_cannot_decide() -> None:
    undeclared = SetDesign(name="Alley", description="Back alley.", is_exterior=True)
    shots = [
        _shot(0, section="Bridge", setting="Alley", lighting=LightingPolarity.CANDLELIT_WARM),
        _shot(1, section="Bridge", setting="Coastal Road", lighting=LightingPolarity.MOONLIT_NIGHT),
    ]
    m = _manifest(shots, [ROAD, undeclared])
    rules = {b.rule for b in find_section_continuity_breaks(m)}
    assert rules == {"section_set_teleport", "section_lighting_whiplash"}
    report = lint_manifest_prompts(m)
    assert {"section_set_teleport", "section_lighting_whiplash"} <= set(report.by_rule)


def test_weather_mismatch_between_two_declared_exterior_sets_is_flagged() -> None:
    dry = SetDesign(
        name="Harbour",
        sections=["Chorus"],
        description="Harbour quay.",
        is_exterior=True,
        weather=SetWeather.DRY,
    )
    shots = [
        _shot(0, section="Chorus", setting="Coastal Road"),
        _shot(1, section="Chorus", setting="Harbour"),
    ]
    m = _manifest(shots, [ROAD, dry])
    assert [b.rule for b in find_section_continuity_breaks(m)] == ["section_weather_mismatch"]


def test_set_weather_renders_on_wide_and_close_shots_alike() -> None:
    wide = _shot(0, section="Chorus", setting="Coastal Road", framing=Framing.WIDE)
    close = _shot(
        1,
        section="Chorus",
        setting="Coastal Road",
        framing=Framing.CLOSE_UP,
        shot_type=ShotType.LIPSYNC,
    )
    m = _manifest([wide, close], [ROAD])
    wide_prompt = prompts.compose_still_prompt(m, wide)
    close_prompt = prompts.compose_still_prompt(m, close)
    for prompt in (wide_prompt, close_prompt):
        assert "wet reflective ground" in prompt
        assert "no falling rain" in prompt
    assert "hair and shoulders lightly damp" in close_prompt


def test_face_led_close_ups_name_the_set_instead_of_its_wide_vista() -> None:
    close = _shot(
        0,
        section="Chorus",
        setting="Coastal Road",
        framing=Framing.CLOSE_UP,
        shot_type=ShotType.LIPSYNC,
    )
    wide = _shot(1, section="Chorus", setting="Coastal Road", framing=Framing.WIDE)
    m = _manifest([close, wide], [ROAD])
    close_prompt = prompts.compose_still_prompt(m, close)
    assert "Setting: Coastal Road, background softly out of focus" in close_prompt
    assert "lighthouse on the headland" not in close_prompt
    assert "lighthouse on the headland" in prompts.compose_still_prompt(m, wide)


def test_set_reply_coerces_loose_polarity_and_weather() -> None:
    reply = SetReply.model_validate(
        {"name": "Road", "lighting_polarity": "Golden Hour", "weather": "post-rain wet"}
    )
    assert reply.lighting_polarity is LightingPolarity.GOLDEN_HOUR
    assert reply.weather is SetWeather.POST_RAIN_WET
    unknown = SetReply.model_validate({"name": "Road", "weather": "stormy-ish"})
    assert unknown.weather is None


def test_old_manifests_without_weather_still_load_and_the_lock_is_on_by_default() -> None:
    legacy = SetDesign.model_validate({"name": "Room", "description": "Room"})
    assert legacy.weather is None
    assert PlanningConfig().section_continuity_lock is True


def test_unset_weather_is_omitted_from_disk() -> None:
    assert "weather" not in SetDesign(name="A").model_dump(mode="json")
    assert ROAD.model_dump(mode="json")["weather"] == "post_rain_wet"
