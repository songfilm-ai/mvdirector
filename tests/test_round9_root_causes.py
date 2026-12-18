# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for Round 9 planning, plate-vantage, framing, and preflight fixes.

Every case exercises the underlying mechanism across arbitrary genres, sets, and phrasings without
relying on any single song.
"""

from __future__ import annotations

import pytest

from mvdirector.generation.preflight import lint_reference_coverage
from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import planner, prompts


def _make_manifest(*, sets: list[SetDesign] | None = None) -> Manifest:
    return Manifest(
        title="Arbitrary Demo Track",
        duration=24.0,
        fps=24,
        character=Character(
            name="The Singer",
            appearance="A vocalist in their late 20s.",
            wardrobe=[
                WardrobeState(
                    id="denim_jacket",
                    description="Faded indigo trucker jacket over a plain white tee.",
                ),
                WardrobeState(
                    id="rolled_sleeves",
                    description="Crisp linen button-down with cuffs folded to the forearms.",
                ),
            ],
        ),
        visual_bible=VisualBible(
            style="35mm naturalistic cinema",
            palette="warm tungsten, cool dusk blue",
            lighting="motivated practical key with deep shadow rolloff",
            settings=sets
            or [
                SetDesign(
                    name="Coastal Commuter Train Interior",
                    description=(
                        "Narrow vintage passenger railcar interior at golden hour with rows of "
                        "worn vinyl benches and salt-hazed windows overlooking the coast."
                    ),
                    set_dressing=[
                        "worn vinyl passenger benches",
                        "tarnished brass overhead luggage rack",
                    ],
                )
            ],
        ),
        shots=[],
    )


def _shot(
    idx: int,
    *,
    section: str = "Verse 1",
    setting: str = "Coastal Commuter Train Interior",
    still_prompt: str = "",
    motion_prompt: str = "",
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
) -> Shot:
    return Shot(
        id=f"s{idx:03d}",
        index=idx,
        start=float((idx - 1) * 3),
        end=float(idx * 3),
        section=section,
        type=shot_type,
        framing=framing,
        setting=setting,
        audio_slice=AudioSlice(
            path=f"slices/s{idx:03d}.wav",
            start=float((idx - 1) * 3),
            end=float(idx * 3),
            head_handle=0.0,
        ),
        num_frames=72,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
    )


# ---------------------------------------------------------------------------
# 1. Single-vantage set invariant, intact plate framing, and time-of-day shifts
# ---------------------------------------------------------------------------


def test_bible_and_plate_prompts_enforce_single_vantage_and_intact_enclosures() -> None:
    assert "Single-vantage invariant:" in prompts.BIBLE_SYSTEM
    assert "interior OR an exterior" in prompts.BIBLE_SYSTEM
    assert "cutaway" in prompts.BIBLE_SYSTEM.lower()

    assert "intact architecture and enclosed vehicles" in prompts.PLATE_CAMERA_LIMITATIONS
    assert "solid exterior walls, roofs, and doors" in prompts.PLATE_CAMERA_LIMITATIONS
    assert "cutaway view" in prompts.PLATE_NEGATIVE
    assert "dollhouse cutaway" in prompts.PLATE_NEGATIVE
    assert "gutted vehicle" in prompts.PLATE_NEGATIVE

    manifest = _make_manifest()
    rendered = prompts.plate_prompt(manifest, "Coastal Commuter Train Interior")
    assert "intact architecture and enclosed vehicles" in rendered
    assert "single real-world interior or exterior camera vantage" in rendered


def test_shots_system_instructs_time_of_day_and_architectural_set_transitions() -> None:
    assert "explicitly shift time of day or architectural state" in prompts.SHOTS_SYSTEM
    assert "contradicting bright daytime or open-air set" in prompts.SHOTS_SYSTEM


# ---------------------------------------------------------------------------
# 2. Multi-adjective stationary lip-sync drift & attributive participles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_motion",
    [
        "Near-held frame with a slow weighted drift upward. She sings with steady focus.",
        "Nearly held frame with a subtle continuous lateral drift. He raps cleanly on beat.",
        "A gentle elastic glide left as the vocalist belts the chorus.",
        "Slight creeping drift inward while the singer holds eye contact.",
        "Slow weighted upward drift. She delivers the bridge with quiet resolve.",
    ],
)
def test_constrain_stationary_lipsync_strips_multi_adjective_drift(raw_motion: str) -> None:
    assert prompts.has_camera_or_subject_travel(
        raw_motion
    ) or prompts._has_active_unnegated_camera_move(raw_motion)
    constrained = prompts.constrain_stationary_lipsync_motion(raw_motion)
    assert not prompts.has_camera_or_subject_travel(constrained), constrained
    assert not prompts._has_active_unnegated_camera_move(constrained), constrained
    assert "drift" not in constrained.lower(), constrained
    assert "near-held" not in constrained.lower(), constrained
    assert "held frame" in constrained.lower(), constrained


@pytest.mark.parametrize(
    "clean_motion",
    [
        "Held frame. Head bouncing on the snare in steady marching rhythm.",
        "Static tripod shot. She sways softly to a walking bassline, eyes locked on camera.",
        "Locked camera. He sings quietly beside running water while breathing evenly.",
        "Held frame. A distant marching band echoes while she nods on the beat.",
        "Static locked camera. A slow drift of smoke rises behind the vocalist.",
        "Locked tripod frame. Mist drifts slowly past the glass as she sustains the note.",
        "Static camera. His gaze drifts briefly toward the window before meeting the lens.",
    ],
)
def test_stationary_lipsync_preserves_attributive_participles_and_ambient_drift(
    clean_motion: str,
) -> None:
    assert not prompts.has_camera_or_subject_travel(clean_motion), clean_motion
    assert not prompts._has_active_unnegated_camera_move(clean_motion), clean_motion
    assert prompts.constrain_stationary_lipsync_motion(clean_motion) == clean_motion


def test_stationary_lipsync_strips_camera_move_without_mangling_attributive_participle() -> None:
    mixed = (
        "Near-held frame with a slow weighted drift upward. Head nodding in steady marching rhythm."
    )
    constrained = prompts.constrain_stationary_lipsync_motion(mixed)
    assert "steady marching rhythm" in constrained
    assert "remaining poised in place" not in constrained.lower()
    assert "drift" not in constrained.lower()


@pytest.mark.parametrize(
    "moving",
    [
        "He marches forward down the hallway singing forcefully.",
        "Through the mist she walks forward toward the camera.",
        "With wide eyes he strides across the room singing.",
        "Under dim light he paces forward while rapping.",
    ],
)
def test_stationary_lipsync_still_constrains_genuine_subject_locomotion(moving: str) -> None:
    assert prompts.has_camera_or_subject_travel(moving), moving
    constrained = prompts.constrain_stationary_lipsync_motion(moving)
    assert not prompts.has_camera_or_subject_travel(constrained), constrained
    for verb in ("marches forward", "walks forward", "strides across", "paces forward"):
        assert verb not in constrained.lower()


# ---------------------------------------------------------------------------
# 3. Possessive anatomical noun-phrase guard during framing reconciliation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pronoun", "target_framing"),
    [
        ("his", Framing.MEDIUM_CLOSE),
        ("his", Framing.MEDIUM),
        ("his", Framing.WIDE),
        ("her", Framing.MEDIUM_CLOSE),
        ("their", Framing.MEDIUM),
        ("Elena's", Framing.MEDIUM_CLOSE),
        ("Elena\u2019s", Framing.MEDIUM_CLOSE),
    ],
)
def test_framing_reconcile_preserves_possessive_anatomical_head_and_shoulders(
    pronoun: str, target_framing: Framing
) -> None:
    raw = (
        "Low-angle medium shot: The vocalist leans beside a lantern. "
        f"Warm tungsten light rims {pronoun} head and shoulders against cool shadow."
    )
    reconciled = planner._reconcile_tight_framing_prompt(raw, target_framing)
    assert f"{pronoun} head and shoulders" in reconciled
    assert f"{pronoun} from the chest up" not in reconciled.lower()
    assert f"{pronoun} from the waist up" not in reconciled.lower()
    assert f"{pronoun} full-body" not in reconciled.lower()


def test_framing_reconcile_still_rewrites_true_crop_phrases() -> None:
    raw_tight = "Close-up of the vocalist framed head-and-shoulders beside an arched window."
    reconciled_mc = planner._reconcile_tight_framing_prompt(raw_tight, Framing.MEDIUM_CLOSE)
    assert "from the chest up" in reconciled_mc.lower()
    assert "head-and-shoulders" not in reconciled_mc.lower()

    raw_wide = "Wide-angle head-and-shoulders shot of the drummer singing."
    reconciled_med = planner._reconcile_tight_framing_prompt(raw_wide, Framing.MEDIUM)
    assert "head-and-shoulders" not in reconciled_med.lower()
    assert "from the waist up" in reconciled_med.lower()


# ---------------------------------------------------------------------------
# 4. Preflight reference coverage precision (set dressing, wardrobe ids, descriptors)
# ---------------------------------------------------------------------------


def test_preflight_ignores_set_dressing_wardrobe_ids_and_pose_or_color_descriptors() -> None:
    manifest = _make_manifest(
        sets=[
            SetDesign(
                name="Wooden Dance Hall",
                description="Warm hall with cracked stucco walls and a polished oak floor.",
                set_dressing=[
                    "carved cedar choir rail along the stage edge",
                    "rows of folding metal chairs stacked by the exit",
                ],
            )
        ]
    )
    manifest.shots = [
        _shot(
            1,
            section="Intro",
            setting="Wooden Dance Hall",
            still_prompt=(
                "The Singer in rolled_sleeves stands mid-stride beside the cedar choir rail, "
                "slate-blue light grazing his knee and backlit shoulders over the cracked stucco."
            ),
        ),
        _shot(
            2,
            section="Verse 1",
            setting="Wooden Dance Hall",
            still_prompt=(
                "The Singer in rolled_sleeves turns mid-turn near the choir rail; heavy shadow "
                "lies in a narrow pool beside a row of chairs as warm-amber light hits his elbow."
            ),
        ),
        _shot(
            3,
            section="Chorus",
            setting="Wooden Dance Hall",
            still_prompt=(
                "The Singer in denim_jacket leans on the choir rail mid-stride, slate-blue backlit "
                "glow tracing cracked stucco, a narrow pool of light across his knee and heavy "
                "weight on the wooden rail beside the row of chairs."
            ),
        ),
        _shot(
            4,
            section="Bridge",
            setting="Wooden Dance Hall",
            still_prompt=(
                "The Singer in rolled_sleeves pauses mid-turn by the choir rail; light lies over "
                "cracked stucco and backlit dust."
            ),
        ),
    ]

    for target in (manifest, manifest.model_dump(mode="json")):
        undeclared = [f for f in lint_reference_coverage(target) if not f.declared]
        assert undeclared == [], f"Unexpected false-positive undeclared props: {undeclared}"


def test_preflight_still_detects_real_recurring_undeclared_props() -> None:
    manifest = _make_manifest()
    manifest.shots = [
        _shot(
            1,
            section="Verse 1",
            still_prompt="The Singer holds a vintage cassette player by the sunlit window.",
        ),
        _shot(
            2,
            section="Chorus",
            still_prompt="Close-up of the vintage cassette player spinning on a bench.",
        ),
        _shot(
            3,
            section="Bridge",
            still_prompt="She presses play on the vintage cassette player as dusk settles.",
        ),
    ]

    for target in (manifest, manifest.model_dump(mode="json")):
        undeclared = {f.noun for f in lint_reference_coverage(target) if not f.declared}
        assert (
            "cassette player" in undeclared
            or "vintage cassette" in undeclared
            or "player" in undeclared
        )


def test_preflight_dict_adapter_handles_malformed_non_string_set_dressing_and_wardrobe() -> None:
    raw_manifest = {
        "character": {
            "name": "Lead",
            "wardrobe": [{"id": 123, "name": None, "description": ["not-a-str"]}],
        },
        "visual_bible": {
            "settings": [
                {
                    "name": "Rooftop",
                    "description": "Wet gravel roof.",
                    "set_dressing": [None, 42, {"bad": "obj"}, "rusted water tank"],
                }
            ],
            "props": [],
        },
        "shots": [
            {
                "id": "s001",
                "section": "Verse 1",
                "setting": "Rooftop",
                "still_prompt": "Lead leans beside the rusted water tank.",
            },
            {
                "id": "s002",
                "section": "Chorus",
                "setting": "Rooftop",
                "still_prompt": "Lead watches dusk fall near the water tank.",
            },
            {
                "id": "s003",
                "section": "Bridge",
                "setting": "Rooftop",
                "still_prompt": "Wide shot of the water tank under rain clouds.",
            },
        ],
    }
    undeclared = [f for f in lint_reference_coverage(raw_manifest) if not f.declared]
    assert undeclared == []
