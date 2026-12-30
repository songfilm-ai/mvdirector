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
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
)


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
    focal_objects: list[str] | None = None,
) -> Shot:
    spec = (
        ShotSpec(still_scene=still_prompt, focal_objects=list(focal_objects))
        if focal_objects is not None
        else None
    )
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
        spec=spec,
    )


# ---------------------------------------------------------------------------
# 1. Possessive anatomical noun-phrase guard during framing reconciliation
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
    from mvdirector.planning.renderer import _scrub_prose_framing

    raw = (
        "Low-angle medium shot: The vocalist leans beside a lantern. "
        f"Warm tungsten light rims {pronoun} head and shoulders against cool shadow."
    )
    reconciled = _scrub_prose_framing(raw)
    assert f"{pronoun} head and shoulders" in reconciled
    assert f"{pronoun} from the chest up" not in reconciled.lower()
    assert f"{pronoun} from the waist up" not in reconciled.lower()
    assert f"{pronoun} full-body" not in reconciled.lower()


def test_framing_reconcile_still_rewrites_true_crop_phrases() -> None:
    from mvdirector.models import update_shot_spec
    from mvdirector.planning import prompts

    shot = _shot(1, framing=Framing.MEDIUM_CLOSE)
    manifest = _make_manifest()
    manifest.shots = [shot]

    raw_tight = "Close-up of the vocalist framed head-and-shoulders beside an arched window."
    update_shot_spec(shot, framing=Framing.MEDIUM_CLOSE, still_scene=raw_tight)
    rendered_mc = prompts.compose_still_prompt(manifest, shot)
    assert rendered_mc.startswith("Medium close-up")
    assert "head-and-shoulders" not in rendered_mc.lower()

    raw_wide = "Wide-angle head-and-shoulders shot of the drummer singing."
    update_shot_spec(shot, framing=Framing.MEDIUM, still_scene=raw_wide)
    rendered_med = prompts.compose_still_prompt(manifest, shot)
    assert "head-and-shoulders" not in rendered_med.lower()
    assert rendered_med.startswith("Medium shot")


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
            focal_objects=["vintage cassette player"],
        ),
        _shot(
            2,
            section="Chorus",
            still_prompt="Close-up of the vintage cassette player spinning on a bench.",
            focal_objects=["vintage cassette player"],
        ),
        _shot(
            3,
            section="Bridge",
            still_prompt="She presses play on the vintage cassette player as dusk settles.",
            focal_objects=["vintage cassette player"],
        ),
    ]

    for target in (manifest, manifest.model_dump(mode="json")):
        undeclared = {f.noun for f in lint_reference_coverage(target) if not f.declared}
        assert "vintage cassette player" in undeclared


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
