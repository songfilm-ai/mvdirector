# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for comparative scale anchors, monumental scale cues, and hero-prop scale QC."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from mvdirector.config import ProjectConfig
from mvdirector.models import (
    Analysis,
    AudioSlice,
    BlindGutProfile,
    Character,
    FaceVisibilityMode,
    Framing,
    Manifest,
    PhysicalTemperature,
    PropDesign,
    SensoryCoordinates,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.planning.planner import BibleReply, _write_bible
from mvdirector.planning.renderer import (
    render_motion_prompt_with_report,
    render_still_prompt_with_report,
)
from mvdirector.planning.resolver import ResolveContext, resolve_shot_intent
from mvdirector.qc.vision import hero_prop_rubric


def _base_manifest(
    *,
    is_exterior: bool | None = False,
    scale_intimate_to_massive: float | None = None,
    prop_description: str = "weathered brass pocket compass",
    prop_scale_anchor: str = "fits in one palm, roughly 5 cm wide",
    char_appearance: str = "athletic adult with dark cropped hair and weathered canvas jacket",
    char_scale_anchor: str = "average adult height reaching shoulder-level against the doorway",
    set_scale_bounds: str = "compact 4m x 5m workshop with low 2.5m beams and waist-high bench",
) -> Manifest:
    return Manifest(
        title="Scale Anchor Test",
        duration=12.0,
        fps=24,
        character=Character(
            name="Mara",
            appearance=char_appearance,
            scale_anchor=char_scale_anchor,
        ),
        visual_bible=VisualBible(
            concept="A traveler restores an heirloom compass.",
            style="35mm film photography",
            palette="muted slate and warm amber",
            lighting="soft window daylight",
            scale_intimate_to_massive=scale_intimate_to_massive,
            settings=[
                SetDesign(
                    name="Workshop",
                    description="Small timber workshop with a cluttered oak workbench.",
                    scale_bounds=set_scale_bounds,
                    is_exterior=is_exterior,
                )
            ],
            props=[
                PropDesign(
                    id="compass",
                    name="brass compass",
                    description=prop_description,
                    scale_anchor=prop_scale_anchor,
                )
            ],
        ),
    )


def test_scale_fields_validate_sanitize_and_omit_when_empty() -> None:
    char = Character(name="A", appearance="tall", scale_anchor="  tall\x07 adult\n\tframe  ")
    prop = PropDesign(id="p1", name="key", description="iron key", scale_anchor="  6 cm\x00 long ")
    set_d = SetDesign(name="Hall", description="stone hall", scale_bounds="  3m\x1f ceiling ")
    assert char.scale_anchor == "tall adult frame"
    assert prop.scale_anchor == "6 cm long"
    assert set_d.scale_bounds == "3m ceiling"

    # Empty defaults omit fields on dump for backwards-compatible manifest serialization.
    empty_char = Character(name="A", appearance="tall").model_dump()
    empty_prop = PropDesign(id="p1", name="key", description="iron key").model_dump()
    empty_set = SetDesign(name="Hall", description="stone hall").model_dump()
    empty_vb = VisualBible().model_dump()
    assert "scale_anchor" not in empty_char
    assert "scale_anchor" not in empty_prop
    assert "scale_bounds" not in empty_set
    assert "scale_intimate_to_massive" not in empty_vb


@pytest.mark.parametrize("bad_val", [True, False, {"a": 1}, ["tall"], ("a",)])
def test_scale_fields_reject_non_string_structured_values(bad_val: object) -> None:
    with pytest.raises(ValidationError):
        Character(name="A", appearance="tall", scale_anchor=bad_val)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        PropDesign(id="p1", name="key", description="iron", scale_anchor=bad_val)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SetDesign(name="Hall", description="stone", scale_bounds=bad_val)  # type: ignore[arg-type]


def test_bible_system_prompt_keeps_word_budget_and_guarded_phrases() -> None:
    assert len(prompts.BIBLE_SYSTEM.split()) < 600
    assert "up to 3 concrete, physically grounded hero props" in prompts.BIBLE_SYSTEM
    assert "child-like scribbles" in prompts.BIBLE_SYSTEM
    assert "scale_bounds" in prompts.BIBLE_SYSTEM
    assert "scale_anchor" in prompts.BIBLE_SYSTEM


class _FakeBibleLLM:
    def __init__(self, reply: BibleReply) -> None:
        self._reply = reply

    def complete_json(self, *_args: object, **_kwargs: object) -> BibleReply:
        return self._reply


def test_write_bible_preserves_scale_anchors_and_bounds_end_to_end() -> None:
    """E2E BibleReply -> _write_bible -> Manifest mapping for multi-cast, solo, and legacy."""
    payload = {
        "concept": "Two couriers cross a foggy ferry pier at dawn.",
        "characters": [
            {
                "id": "lead_a",
                "name": "Lead A",
                "appearance": "tall courier in waxed coat",
                "scale_anchor": "tall stature clearing doorframe top by a handbreadth",
            },
            {
                "id": "lead_b",
                "name": "Lead B",
                "appearance": "compact apprentice with satchel",
                "scale_anchor": "shorter build reaching Lead A's shoulder",
            },
        ],
        "style": "cinematic 35mm film",
        "palette": "cool fog blue and rusted iron",
        "lighting": "overcast dawn light",
        "settings": [
            {
                "name": "Ferry Ticket Booth",
                "description": "Narrow wooden ticket booth overlooking wooden pilings.",
                "scale_bounds": "cramped 2.5m x 3m interior with chest-high counter window",
                "is_exterior": False,
            }
        ],
        "props": [
            {
                "id": "lantern",
                "name": "signal lantern",
                "description": "dented tin kerosene lantern",
                "scale_anchor": "two-fist height around 22 cm tall",
            }
        ],
        "rules": ["naturalistic camera"],
        "negative_prompt": "watermark, text",
    }
    reply = BibleReply.model_validate_json(json.dumps(payload))
    manifest = Manifest(title="Ferry", duration=30.0, fps=24)
    analysis = Analysis(
        duration=30.0,
        tempo_bpm=100.0,
        beats=[0.0, 0.6],
        bars=[0.0, 2.4],
        bar_intensity=[0.5],
        vocal_windows=[],
    )
    _write_bible(
        manifest,
        "lyrics",
        "style",
        _FakeBibleLLM(reply),  # type: ignore[arg-type]
        analysis=analysis,
    )

    assert (
        manifest.characters["lead_a"].scale_anchor
        == "tall stature clearing doorframe top by a handbreadth"
    )
    assert manifest.characters["lead_b"].scale_anchor == "shorter build reaching Lead A's shoulder"
    assert (
        manifest.visual_bible.settings[0].scale_bounds
        == "cramped 2.5m x 3m interior with chest-high counter window"
    )
    assert manifest.visual_bible.props[0].scale_anchor == "two-fist height around 22 cm tall"

    # Legacy top-level BibleReply.scale_anchor fallback when characters list is empty.
    legacy_payload = dict(payload)
    legacy_payload["characters"] = []
    legacy_payload["appearance"] = "solo vocalist in charcoal wool coat"
    legacy_payload["scale_anchor"] = "slender figure waist-high to the pier railing"
    legacy_reply = BibleReply.model_validate_json(json.dumps(legacy_payload))
    legacy_manifest = Manifest(title="Solo", duration=30.0, fps=24)
    _write_bible(
        legacy_manifest,
        "lyrics",
        "style",
        _FakeBibleLLM(legacy_reply),  # type: ignore[arg-type]
        analysis=analysis,
    )
    assert legacy_manifest.character.scale_anchor == "slender figure waist-high to the pier railing"


def test_monumental_scale_suppressed_on_interior_sets_and_active_on_exteriors() -> None:
    """Interior sets (is_exterior=False) must NOT receive monumental haze/vast-depth cues."""
    interior_manifest = _base_manifest(is_exterior=False, scale_intimate_to_massive=0.92)
    exterior_manifest = _base_manifest(is_exterior=True, scale_intimate_to_massive=0.92)
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s001.wav", start=0.0, end=4.0, head_handle=0.0
        ),
        num_frames=97,
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        setting="Workshop",
        props=["compass"],
        still_prompt="Mara stands beside the workbench.",
        motion_prompt="She lifts her gaze slowly.",
    )

    int_resolved = resolve_shot_intent(interior_manifest, shot, context=ResolveContext())
    assert int_resolved.monumental_scale is False
    int_still, _ = render_still_prompt_with_report(int_resolved)
    int_motion, _ = render_motion_prompt_with_report(int_resolved)
    assert "vast spatial depth" not in int_still
    assert "monumental scale" not in int_motion
    assert "scale bounds: compact 4m x 5m workshop" in int_still

    ext_resolved = resolve_shot_intent(exterior_manifest, shot, context=ResolveContext())
    assert ext_resolved.monumental_scale is True
    ext_still, _ = render_still_prompt_with_report(ext_resolved)
    ext_motion, _ = render_motion_prompt_with_report(ext_resolved)
    assert "vast spatial depth with subtle atmospheric perspective haze" in ext_still
    assert "Measured, weighty motion proportional to the monumental scale." in ext_motion


def test_renderer_emits_scale_anchors_without_false_dedup_and_suppresses_on_hands_detail() -> None:
    """Minimal-mode & bound-ref branches keep scale_anchor even when omitted description had it."""
    anchor = "compact stature below doorway lintel"
    prop_anchor = "palm-sized 5 cm brass dial"
    manifest = _base_manifest(
        is_exterior=True,
        scale_intimate_to_massive=0.85,
        char_appearance=(
            f"adult courier with weathered coat, linen scarf, leather boots, heavy pack, {anchor}"
        ),
        char_scale_anchor=anchor,
        prop_description=f"engraved antique maritime dial, {prop_anchor}",
        prop_scale_anchor=prop_anchor,
    )

    # Wide shot with bound character + prop refs: full appearance/prop description is omitted,
    # so scale_anchor MUST still appear in rendered still prompt!
    wide_shot = Shot(
        id="s002",
        index=1,
        start=4.0,
        end=8.0,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s002.wav", start=4.0, end=8.0, head_handle=0.0
        ),
        num_frames=97,
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        setting="Workshop",
        props=["compass"],
        still_prompt="Mara examines the brass compass near the bench.",
    )
    resolved_wide = resolve_shot_intent(
        manifest,
        wide_shot,
        context=ResolveContext(reference_attached=True, plate_attached=True),
    )
    still_wide, _ = render_still_prompt_with_report(
        resolved_wide,
        bound_references=["reference_image", "set_image", "prop_image"],
        bound_prop_names={"prop_image": "brass compass"},
    )
    assert f"scale: {anchor}" in still_wide
    assert prop_anchor in still_wide
    assert "Scale bounds:" in still_wide

    # Hands-detail shot must suppress character stature scale_anchor, set_scale_bounds, and
    # monumental exterior depth cues so tight hand framing is never contradicted.
    hands_shot = Shot(
        id="s003",
        index=2,
        start=8.0,
        end=11.0,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s003.wav", start=8.0, end=11.0, head_handle=0.0
        ),
        num_frames=73,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        setting="Workshop",
        props=["compass"],
        still_prompt="Close focus on her hands turning the brass compass dial.",
        spec=ShotSpec(
            framing=Framing.MEDIUM,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
            still_scene="Close focus on her hands turning the brass compass dial.",
        ),
    )
    resolved_hands = resolve_shot_intent(manifest, hands_shot, context=ResolveContext())
    still_hands, _ = render_still_prompt_with_report(resolved_hands)
    assert f"scale: {anchor}" not in still_hands
    assert "scale bounds:" not in still_hands.lower()
    assert "vast spatial depth" not in still_hands
    # Prop scale anchor remains useful on a hands insert holding the prop.
    assert prop_anchor in still_hands


def test_blind_gut_propagates_scale_coordinate_into_visual_bible() -> None:
    from mvdirector.planning.planner import _finalize_visual_bible

    manifest = _base_manifest(scale_intimate_to_massive=None)
    analysis = Analysis(
        duration=30.0,
        tempo_bpm=92.0,
        beats=[0.0, 0.65],
        bars=[0.0, 2.6],
        bar_intensity=[0.5],
        vocal_windows=[],
        blind_gut=BlindGutProfile(
            physical_temperature=PhysicalTemperature(
                sensory_coordinates=SensoryCoordinates(scale_intimate_to_massive=0.82)
            )
        ),
    )
    _finalize_visual_bible(
        manifest,
        ProjectConfig(title="Scale"),
        analysis,
        "lyrics",
        "style",
        video_style=ProjectConfig(title="Scale").planning.video_style,
        from_llm=False,
    )
    assert manifest.visual_bible.scale_intimate_to_massive == pytest.approx(0.82)


def test_hero_prop_rubric_respects_project_visual_style() -> None:
    text = hero_prop_rubric(["brass compass", "signal lantern"])
    assert "brass compass, signal lantern" in text
    assert "project's visual style" in text
    assert "real-world" not in text
    assert "oversized/undersized" in text


def test_monumental_scale_infers_unflagged_interiors_and_keeps_inferred_exteriors() -> None:
    """Review fix: an is_exterior=None set is classified by name/description, not as exterior."""
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s001.wav", start=0.0, end=4.0, head_handle=0.0
        ),
        num_frames=97,
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        setting="Workshop",
        still_prompt="Mara stands beside the workbench.",
        motion_prompt="She lifts her gaze slowly.",
    )
    unflagged = _base_manifest(is_exterior=None, scale_intimate_to_massive=0.92)
    resolved = resolve_shot_intent(unflagged, shot, context=ResolveContext())
    assert resolved.monumental_scale is False
    assert "vast spatial depth" not in render_still_prompt_with_report(resolved)[0]

    outdoor = _base_manifest(is_exterior=None, scale_intimate_to_massive=0.92)
    outdoor.visual_bible.settings[0].description = "A vast open desert canyon under the sky."
    resolved_out = resolve_shot_intent(outdoor, shot, context=ResolveContext())
    assert resolved_out.monumental_scale is True


def test_hero_prop_rubric_exempts_deliberately_stylized_scale() -> None:
    from mvdirector.qc.vision import hero_prop_rubric

    text = hero_prop_rubric(["compass"])
    assert "deliberately stylized or exaggerated" in text
