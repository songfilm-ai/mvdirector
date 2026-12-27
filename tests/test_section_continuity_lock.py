# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Section-level set, lighting and screen-direction continuity (typed fields only)."""

from __future__ import annotations

from typing import Any

from mvdirector.config import PlanningConfig, ProjectConfig
from mvdirector.models import (
    Analysis,
    AudioSlice,
    Character,
    ColorTemperature,
    Framing,
    LightingPolarity,
    LyricLine,
    Manifest,
    RawPromptOverride,
    SetDesign,
    SetWeather,
    Shot,
    ShotSpec,
    ShotType,
    TimeSpan,
    VisualBible,
    WardrobeState,
    color_temperatures_clash,
    section_listed,
)
from mvdirector.planning import prompts
from mvdirector.planning.planner import (
    SetReply,
    ShotBatchReply,
    ShotCreative,
    direct_manifest_shots,
)
from mvdirector.planning.prompt_lint import lint_manifest_prompts
from mvdirector.planning.section_lock import (
    allowed_sets_for_section,
    apply_section_continuity_lock,
    find_section_continuity_breaks,
    relock_lint_breaks,
    rewrite_relocked_shots,
)
from mvdirector.planning.telemetry import PromptQualityEvent


def _shot(
    idx: int,
    *,
    section: str,
    setting: str,
    side: str = "",
    lighting: LightingPolarity | None = None,
    lighting_user_owned: bool = False,
    raw_override: RawPromptOverride | None = None,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    flashback: bool = False,
    still_scene: str = "She stands still, looking down the road.",
    motion_action: str = "She turns slowly toward the horizon.",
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
        still_prompt=still_scene,
        motion_prompt=motion_action,
        raw_override=raw_override,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/s{idx:03d}.wav", start=start, end=start + 3, head_handle=0
        ),
        num_frames=49,
        spec=ShotSpec(
            framing=framing,
            still_scene=still_scene,
            motion_action=motion_action,
            lighting_override=lighting,
            lighting_override_user_owned=lighting_user_owned,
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


def test_old_manifests_without_weather_still_load_and_lock_defaults_off_in_oss() -> None:
    legacy = SetDesign.model_validate({"name": "Room", "description": "Room"})
    assert legacy.weather is None
    assert PlanningConfig().section_continuity_lock is False


def test_unset_weather_is_omitted_from_disk() -> None:
    assert "weather" not in SetDesign(name="A").model_dump(mode="json")
    assert ROAD.model_dump(mode="json")["weather"] == "post_rain_wet"
    assert "lighting_override_user_owned" not in ShotSpec(still_scene="x").model_dump(mode="json")
    owned = ShotSpec(
        still_scene="x",
        lighting_override=LightingPolarity.MOONLIT_NIGHT,
        lighting_override_user_owned=True,
    )
    assert owned.model_dump(mode="json")["lighting_override_user_owned"] is True


def test_user_owned_lighting_overrides_are_preserved_while_planner_clashes_drop() -> None:
    shots = [
        _shot(0, section="Outro", setting="Coastal Road"),  # golden hour: warm
        _shot(
            1,
            section="Outro",
            setting="Coastal Road",
            lighting=LightingPolarity.MOONLIT_NIGHT,
            lighting_user_owned=True,
        ),
        _shot(
            2,
            section="Outro",
            setting="Coastal Road",
            lighting=LightingPolarity.MOONLIT_NIGHT,
            raw_override=RawPromptOverride(still="Moonlit flash across the wet road."),
        ),
        _shot(
            3,
            section="Outro",
            setting="Coastal Road",
            lighting=LightingPolarity.MOONLIT_NIGHT,
            lighting_user_owned=False,
        ),
    ]
    m = _manifest(shots, [ROAD])
    stats = apply_section_continuity_lock(m)
    assert m.shots[1].spec is not None
    assert m.shots[1].spec.lighting_override is LightingPolarity.MOONLIT_NIGHT
    assert m.shots[2].spec is not None
    assert m.shots[2].spec.lighting_override is LightingPolarity.MOONLIT_NIGHT
    assert m.shots[3].spec is not None and m.shots[3].spec.lighting_override is None
    assert stats.lighting_overrides_dropped == 1
    assert stats.shot_ids == ["s003"]


def test_user_owned_shot_is_not_set_relocked() -> None:
    shots = [
        _shot(0, section="Chorus", setting="Coastal Road"),
        _shot(
            1,
            section="Chorus",
            setting="Chapel",
            raw_override=RawPromptOverride(still="Ana leans against a chapel pillar."),
        ),
    ]
    m = _manifest(shots, [ROAD, CHAPEL])
    stats = apply_section_continuity_lock(m)
    assert m.shots[1].setting == "Chapel"
    assert stats.sets_relocked == 0


def test_section_set_relocked_emits_lint_and_routes_through_glitch_guard_rewrite() -> None:
    shots = [
        _shot(0, section="Chorus", setting="Coastal Road"),
        _shot(
            1,
            section="Chorus",
            setting="Chapel",
            still_scene="Ana leans against the stone chapel pillar beside wooden pews.",
            motion_action="She turns from the wooden pew toward the aisle.",
        ),
    ]
    m = _manifest(shots, [ROAD, CHAPEL])
    stats = apply_section_continuity_lock(m)
    assert stats.sets_relocked == 1
    assert len(stats.relocked_sets) == 1
    rec = stats.relocked_sets[0]
    assert (rec.shot_id, rec.previous_setting, rec.anchor_setting) == (
        "s001",
        "Chapel",
        "Coastal Road",
    )

    # Lint surfaces section_set_relocked directly and via lint_manifest_prompts.
    assert [b.rule for b in relock_lint_breaks(stats.relocked_sets)] == ["section_set_relocked"]
    assert "section_set_relocked" in {
        b.rule for b in find_section_continuity_breaks(m, relocked_sets=stats.relocked_sets)
    }
    report = lint_manifest_prompts(m, relocked_sets=stats.relocked_sets)
    assert "section_set_relocked" in report.by_rule

    # Targeted glitch_guard rewrite receives the anchor-set hint and rewrites prose onto the road.
    captured_requests: list[str] = []

    class _RewriteLLM:
        def complete_json(self, *, system: str, content: Any, schema: Any, **kwargs: Any) -> Any:
            captured_requests.append(
                "\n".join(b["text"] for b in content if isinstance(b, dict) and "text" in b)
            )
            return schema.model_validate(
                {
                    "shots": [
                        {
                            "id": "s001",
                            "still_prompt": "Ana leans on the low stone wall by the coastal road.",
                            "motion_action": "unused",
                            "motion_prompt": "She turns from the stone wall toward the headland.",
                        }
                    ]
                }
            )

    rewritten = rewrite_relocked_shots(m, stats, _RewriteLLM())  # type: ignore[arg-type]
    assert rewritten == ["s001"]
    assert captured_requests and "Coastal Road" in captured_requests[0]
    assert "section_set_relocked" in captured_requests[0]
    assert m.shots[1].spec is not None
    assert "stone wall" in m.shots[1].spec.still_scene
    assert "chapel" not in m.shots[1].spec.still_scene.lower()
    assert "headland" in m.shots[1].spec.motion_action
    assert "pew" not in m.shots[1].spec.motion_action.lower()


def test_direct_manifest_shots_constrains_batch_sets_and_rewrites_relocked_prose() -> None:
    beats = [round(0.5 * i, 3) for i in range(16)]
    analysis = Analysis(
        duration=8.0,
        tempo_bpm=120,
        beats=beats,
        bars=beats[::4],
        bar_intensity=[0.6] * 4,
        vocal_windows=[TimeSpan(start=0.0, end=8.0)],
        lyric_lines=[
            LyricLine(
                text="line one", section="Chorus", start=0.0, end=4.0, timing_source="aligned"
            ),
            LyricLine(
                text="line two", section="Chorus", start=4.0, end=8.0, timing_source="aligned"
            ),
        ],
    )
    manifest = _manifest([], [ROAD, CHAPEL, STUDIO])
    assert allowed_sets_for_section(manifest, "Chorus") == ["Coastal Road", "Rehearsal Room"]
    assert allowed_sets_for_section(manifest, "Bridge") == []

    batch_prompts: list[str] = []
    rewrite_prompts: list[str] = []

    class _DirectAndRewriteLLM:
        def complete_json(self, *, system: str, content: Any, schema: Any, **kwargs: Any) -> Any:
            text = "\n".join(b["text"] for b in content if isinstance(b, dict) and "text" in b)
            if schema is ShotBatchReply:
                batch_prompts.append(text)
                return ShotBatchReply(
                    shots=[
                        ShotCreative(
                            id="s001",
                            type=ShotType.LIPSYNC,
                            framing=Framing.MEDIUM_CLOSE,
                            setting="Coastal Road",
                            still_scene="Ana stands by the low stone wall looking down the road.",
                            motion_action="She sings into the sea breeze.",
                        ),
                        ShotCreative(
                            id="s002",
                            type=ShotType.LIPSYNC,
                            framing=Framing.MEDIUM_CLOSE,
                            setting="Chapel",  # drifted off Chorus's declared set despite prompt
                            still_scene="Ana leans against a wooden chapel pew.",
                            motion_action="She sings beside the chapel pillar.",
                        ),
                    ]
                )
            rewrite_prompts.append(text)
            return schema.model_validate(
                {
                    "shots": [
                        {
                            "id": "s002",
                            "still_prompt": "Ana leans by the wet stone wall on the coastal road.",
                            "motion_prompt": "She sings calmly along the coastal road.",
                        }
                    ]
                }
            )

    cfg = ProjectConfig()
    cfg.video.max_clip_seconds = 4.0
    cfg.planning.max_lipsync_share = None
    cfg.planning.section_continuity_lock = True
    events: list[PromptQualityEvent] = []
    direct_manifest_shots(
        manifest,
        cfg,
        analysis,
        "[Chorus]\nline one\nline two\n",
        "brief",
        _DirectAndRewriteLLM(),  # type: ignore[arg-type]
        prompt_event_sink=events.append,
    )
    assert batch_prompts and "allowed_sets=['Coastal Road', 'Rehearsal Room']" in batch_prompts[0]
    assert "SECTION SET CONTINUITY" in batch_prompts[0]
    assert rewrite_prompts and "Move this beat onto Coastal Road" in rewrite_prompts[0]
    assert [s.setting for s in manifest.shots] == ["Coastal Road", "Coastal Road"]
    assert "coastal road" in manifest.shots[1].still_prompt.lower()
    assert "chapel" not in manifest.shots[1].still_prompt.lower()
    assert any(
        ev.rule_or_check == "section_set_relocked" and ev.action_taken == "llm_repaired"
        for ev in events
    )
