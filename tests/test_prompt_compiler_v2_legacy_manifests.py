# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""v2.0 compiler regressions on legacy (spec-less) manifests and Tier 0 safety coverage."""

from __future__ import annotations

import pytest

from mvdirector.bench.canary_corpus import CANARY_TRACKS, build_canary_manifest
from mvdirector.bench.prompt_lint import lint_shot_prompts
from mvdirector.comfy.profiles import ProfileCapabilities
from mvdirector.models import Manifest, Shot, ShotType
from mvdirector.planning import prompts
from mvdirector.planning.renderer import render_motion_prompt, render_still_prompt
from mvdirector.planning.resolver import (
    MOTION_ACTION_MAX_CHARS,
    PRIORITY_SECTION_ARC,
    STILL_SCENE_MAX_CHARS,
    PromptOverlay,
    ResolveContext,
    bound_prose,
    resolve_shot_intent,
)


def _legacy() -> Manifest:
    return build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=False)


def _broll(manifest: Manifest) -> Shot:
    shot = next(s for s in manifest.shots if s.type is ShotType.BROLL)
    # Cut 2: legacy spec-less shots are automatically backfilled on deserialization/construction.
    assert shot.spec is not None
    return shot


def _legacy_shot_with(shot: Shot, **updates: object) -> Shot:
    """Re-deserialize ``shot`` as a legacy v1 payload (no ``spec``) with ``updates`` applied."""
    data = shot.model_dump(mode="python")
    data.pop("spec", None)
    data.update(updates)
    return Shot.model_validate(data)


@pytest.mark.parametrize(
    "motion",
    [
        "Slow, deliberate camera pan, drawing attention to the distortion of the view.",
        "Camera tracks the drifting paper lanterns, maintaining a steady pace.",
        "The camera glides along the wet railing as neon reflections ripple.",
        "Camera slowly circles the empty chair while dust drifts in the light.",
    ],
)
def test_legacy_camera_prose_never_gets_contradicting_locked_off_clause(motion: str) -> None:
    manifest = _legacy()
    shot = _legacy_shot_with(_broll(manifest), motion_prompt=motion)
    out = prompts.compose_motion_prompt(manifest, shot)
    assert "locked-off" not in out.lower()
    issues = lint_shot_prompts(manifest, shot, still_prompt="", motion_prompt=out)
    assert [i for i in issues if i.rule.startswith("contradictory")] == []


def test_legacy_static_prose_is_not_repeated_by_governed_static_clause() -> None:
    manifest = _legacy()
    shot = _legacy_shot_with(
        _broll(manifest),
        motion_prompt="Light and shadow drift slowly through the frame. Steady camera.",
    )
    out = prompts.compose_motion_prompt(manifest, shot)
    assert "Steady locked-off camera" not in out
    assert out.lower().count("steady camera") == 1


def test_negated_camera_travel_still_gets_static_clause() -> None:
    manifest = _legacy()
    shot = _legacy_shot_with(
        _broll(manifest),
        motion_prompt="Dust drifts through the beam of light with no camera pan.",
    )
    out = prompts.compose_motion_prompt(manifest, shot)
    assert "Steady locked-off camera." in out


def test_capability_clamped_static_keeps_governed_clause_even_with_camera_prose() -> None:
    manifest = _legacy()
    shot = _legacy_shot_with(
        _broll(manifest),
        motion_prompt="Camera tracks the ripples across the dark water.",
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        context=ResolveContext(
            capabilities=ProfileCapabilities(modality="video", supports_camera_motion=False)
        ),
    )
    out = render_motion_prompt(resolved)
    assert "Steady locked-off camera." in out


def test_bound_prose_never_cuts_mid_word_or_leaves_dangling_function_words() -> None:
    long_text = (
        "The background is the frosted glass of the clock, softly blurred and quiet. "
        + "The cold palette dominates the frame, with the red scarf at his neck "
        "the only hint of color " * 6
    )
    for limit in (120, 200, 360, 480):
        out = bound_prose(long_text, limit)
        assert len(out) <= limit
        assert out.endswith((".", "!", "?"))
        last_word = out.rstrip(".!?").split()[-1].lower()
        assert last_word not in {"of", "the", "a", "with", "at", "his"}
        words = {w.strip(".,") for w in long_text.lower().split()}
        assert last_word in words
    assert bound_prose("Short and complete.", 480) == "Short and complete."


def test_long_legacy_prose_keeps_complete_sentences_in_still_and_motion() -> None:
    manifest = _legacy()
    sentence = "The performer leans toward the window light as rain beads on the glass. "
    shot = _legacy_shot_with(
        _broll(manifest), still_prompt=sentence * 12, motion_prompt=sentence * 12
    )
    resolved = resolve_shot_intent(manifest, shot)
    assert len(resolved.still_scene) <= STILL_SCENE_MAX_CHARS
    assert len(resolved.motion_action) <= MOTION_ACTION_MAX_CHARS
    assert resolved.still_scene.endswith("glass.")
    assert resolved.motion_action.endswith("glass.")


def test_overlay_appends_survive_long_base_prose() -> None:
    manifest = _legacy()
    shot = _legacy_shot_with(
        _broll(manifest),
        still_prompt="Wide view of the empty pier at dusk with gulls overhead. " * 15,
    )
    overlay = PromptOverlay(
        source="enterprise.preservation",
        priority=PRIORITY_SECTION_ARC,
        still_scene_append="Keep the pier railing geometry identical to the approved plate.",
    )
    resolved = resolve_shot_intent(manifest, shot, overlays=[overlay])
    assert resolved.still_scene.endswith(
        "Keep the pier railing geometry identical to the approved plate."
    )
    assert len(resolved.still_scene) <= STILL_SCENE_MAX_CHARS


@pytest.mark.parametrize(
    ("name", "plural", "expected"),
    [
        ("The Great Clock", False, "The Great Clock ("),
        ("old brass lantern", False, "an old brass lantern ("),
        ("paper cranes", True, "the paper cranes ("),
        ("red umbrella", False, "a red umbrella ("),
        ("his worn notebook", False, "his worn notebook ("),
    ],
)
def test_prop_clause_articles_are_grammatical(name: str, plural: bool, expected: str) -> None:
    manifest = _legacy()
    prop = manifest.visual_bible.props[0]
    prop.name = name
    prop.is_plural = plural
    shot = next(s for s in manifest.shots if s.props)
    out = render_still_prompt(resolve_shot_intent(manifest, shot))
    assert f"Featured props: {expected}" in out
    assert " a The " not in out and " a an " not in out


def _shot_with_prop_and_character(manifest: Manifest) -> Shot:
    lip = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    prop_id = manifest.visual_bible.props[0].id
    return lip.model_copy(update={"props": [prop_id]})


@pytest.mark.parametrize(
    "target",
    ["set_description", "palette", "appearance", "wardrobe", "prop", "lyrics", "negative"],
)
def test_tier0_content_safety_screens_every_rendered_field(target: str) -> None:
    manifest = _legacy()
    shot = _shot_with_prop_and_character(manifest)
    token = "FORBIDDEN_PAYLOAD"
    bible = manifest.visual_bible
    if target == "set_description":
        set_design = bible.find_set(shot.setting)
        assert set_design is not None
        set_design.description = f"A pier with {token} carved in the boards."
    elif target == "palette":
        bible.palette = f"teal, {token}, amber"
    elif target == "appearance":
        char = next(iter(manifest.characters.values()))
        char.appearance = f"A singer with {token} markings."
    elif target == "wardrobe":
        char = next(iter(manifest.characters.values()))
        char.wardrobe[0].description = f"Denim jacket printed with {token}."
    elif target == "prop":
        bible.props[0].description = f"A box stamped {token}."
    elif target == "lyrics":
        shot = shot.model_copy(update={"lyrics": f"sing the {token} tonight"})
    else:
        bible.negative_prompt = f"blurry, {token}"

    def _reject(text: str) -> None:
        if token in text:
            raise ValueError("Blocked by Tier 0 safety")

    with pytest.raises(ValueError, match="Tier 0 safety"):
        resolve_shot_intent(manifest, shot, context=ResolveContext(content_safety_checker=_reject))


def test_shot_spec_validator_bounds_prose_on_sentence_or_word_boundary() -> None:
    from mvdirector.models import ShotSpec

    sentence = "Rain beads across the diner window while neon hums in the puddles outside. "
    spec = ShotSpec(still_scene=sentence * 10, motion_action="word " * 200)
    assert len(spec.still_scene) <= 480
    assert spec.still_scene.endswith("outside.")
    assert len(spec.motion_action) <= 480
    assert spec.motion_action.endswith("word.")


@pytest.mark.parametrize(
    ("leaky", "clean"),
    [
        ("The camera holds a steady close_up framing.", "close-up framing"),
        ("Medium_close framing of the singer at the rail.", "Medium close-up framing"),
        ("A slow_push_in from eye_level toward the door.", "slow push-in from eye-level"),
    ],
)
def test_legacy_prose_schema_enum_leaks_are_humanized(leaky: str, clean: str) -> None:
    manifest = _legacy()
    shot = _legacy_shot_with(_broll(manifest), still_prompt=leaky, motion_prompt=leaky)
    still = prompts.compose_still_prompt(manifest, shot)
    motion = prompts.compose_motion_prompt(manifest, shot)
    # Motion keeps the (humanized) prose; still drops framing labels in favour of the governed axis.
    assert clean in motion
    for out in (still, motion):
        assert "close_up" not in out.lower() and "medium_close" not in out.lower()
        assert "slow_push_in" not in out.lower() and "eye_level" not in out.lower()
    issues = lint_shot_prompts(manifest, shot, still_prompt=still, motion_prompt=motion)
    assert not [i for i in issues if i.rule == "raw_enum_leak"]


def test_word_budget_trim_never_leaves_dangling_words() -> None:
    from mvdirector.planning.renderer import fit_prompt_budget

    action = (
        "The camera is handheld with a slow push-in while rain streaks the glass and the "
        "singer tilts her head and her hair falls across her cheek as lightning flashes "
        "and she maintains eye contact with the camera"
    )
    out = fit_prompt_budget([action, "Single continuous shot."], max_words=37)
    assert len(out.split()) <= 37
    last = out.rstrip(".").split()[-1].lower()
    assert last not in {"a", "an", "the", "with", "of", "and", "or", "to"}
    sentence_text = (
        "Rain streaks the glass. " * 4 + "She maintains eye contact with the camera now."
    )
    out2 = fit_prompt_budget([sentence_text], max_words=20)
    assert out2.endswith("glass.")


def test_legacy_whip_pan_prose_does_not_get_locked_off_clause() -> None:
    manifest = _legacy()
    shot = _legacy_shot_with(
        _broll(manifest),
        motion_prompt="Camera executes an accelerating whip-pan across the glass.",
    )
    out = prompts.compose_motion_prompt(manifest, shot)
    assert "locked-off" not in out.lower()


@pytest.mark.parametrize(
    "still",
    [
        "A wide shot of the vast clock chamber. The keeper stands small among the gears.",
        "Framing is close_up. The keeper stands small among the gears.",
    ],
)
def test_legacy_prose_framing_labels_defer_to_governed_framing(still: str) -> None:
    manifest = _legacy()
    shot = _legacy_shot_with(
        next(s for s in manifest.shots if s.type is ShotType.LIPSYNC),
        still_prompt=still,
    )
    out = prompts.compose_still_prompt(manifest, shot)
    motion = prompts.compose_motion_prompt(manifest, shot)
    assert "wide shot" not in out.lower()
    assert "framing is" not in out.lower()
    assert "The keeper stands small among the gears." in out
    issues = lint_shot_prompts(manifest, shot, still_prompt=out, motion_prompt=motion)
    assert not [i for i in issues if i.rule in {"contradictory_framing", "duplicate_framing"}]
