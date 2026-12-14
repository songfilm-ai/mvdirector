# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for two-phase story treatment planning (`build_treatment` -> `direct_manifest_shots`)."""

from __future__ import annotations

from typing import Any

import pytest

from mvdirector import api
from mvdirector.config import ProjectConfig
from mvdirector.errors import ConfigError, MVDError
from mvdirector.models import Analysis, ProjectMode, SetDesign
from mvdirector.planning.planner import build_manifest, build_treatment, direct_manifest_shots
from mvdirector.project import Project


def test_build_treatment_emits_only_treatment_milestone_and_no_shots(
    analysis: Analysis,
) -> None:
    config = ProjectConfig()
    events: list[tuple[str, dict[str, Any]]] = []

    treatment = build_treatment(
        config,
        analysis,
        "[Verse 1]\nfirst line\n[Chorus]\nsecond line",
        "Moody midnight train ride, 35mm film grain",
        llm=None,
        exclusions=["glitter", "neon"],
        on_milestone=lambda key, payload: events.append((key, dict(payload))),
    )

    assert treatment.shots == []
    assert [key for key, _ in events] == ["treatment_cast"]
    assert treatment.visual_bible.interpretation is not None
    assert "glitter" in treatment.visual_bible.exclusions
    assert "neon" in treatment.visual_bible.exclusions


def test_direct_manifest_shots_preserves_edited_treatment_and_exclusions(
    analysis: Analysis,
) -> None:
    config = ProjectConfig()
    lyrics = "[Verse 1]\nwalking through the rain\n[Chorus]\nlights across the water"
    style = "Atmospheric coastal cinema"

    treatment = build_treatment(config, analysis, lyrics, style, llm=None)
    assert treatment.shots == []

    # Simulate user editing the story treatment before directing shots
    treatment.visual_bible.concept = "Quiet dawn ferry crossing through harbor fog"
    treatment.visual_bible.settings = [
        SetDesign(
            name="Harbor Ferry Deck",
            sections=["Verse 1", "Chorus"],
            description="Weathered steel deck misted with sea spray at sunrise",
        )
    ]
    treatment.visual_bible.exclusions = ["raincoats"]

    events: list[str] = []
    directed = direct_manifest_shots(
        treatment,
        config,
        analysis,
        lyrics,
        style,
        llm=None,
        on_milestone=lambda key, _payload: events.append(key),
    )

    assert events == ["shot_planning"]
    assert len(directed.shots) > 0
    assert directed.visual_bible.concept == "Quiet dawn ferry crossing through harbor fog"
    assert [s.name for s in directed.visual_bible.settings] == ["Harbor Ferry Deck"]
    assert "raincoats" in directed.visual_bible.exclusions
    assert "raincoats" in directed.visual_bible.negative_prompt.lower()


def test_api_plan_treatment_then_shots_and_guardrails(
    project: Project,
    analysis: Analysis,
) -> None:
    project.save_analysis(analysis)

    # Cannot direct shots before a treatment exists
    with pytest.raises(MVDError, match="No treatment manifest"):
        api.plan_shots_from_treatment(project)

    # Unsupported phase rejected cleanly
    with pytest.raises(ConfigError, match="Unsupported plan phase"):
        api.plan(project, overwrite=True, phase="bogus")  # type: ignore[arg-type]

    # Step 1: Draft treatment only
    _, treatment = api.plan_treatment(project, overwrite=True, exclusions=["fog"])
    assert treatment.shots == []
    assert "fog" in treatment.visual_bible.exclusions

    # User edits the persisted treatment manifest
    with project.edit_manifest() as editable:
        editable.visual_bible.concept = "Custom sun-drenched desert highway story"

    # Step 2: Direct shots from edited treatment
    _, directed = api.plan_shots_from_treatment(project)
    assert len(directed.shots) > 0
    assert directed.visual_bible.concept == "Custom sun-drenched desert highway story"
    assert "fog" in directed.visual_bible.exclusions


def test_api_plan_treatment_rejects_mix_mode(
    project: Project,
    analysis: Analysis,
) -> None:
    project.save_analysis(analysis)
    with pytest.raises(ConfigError, match="standard mode, not mix mode"):
        api.plan(project, overwrite=True, mode=ProjectMode.MIX, phase="treatment")


def test_build_manifest_backward_compatible_with_two_phase_split(
    analysis: Analysis,
) -> None:
    config = ProjectConfig()
    full = build_manifest(
        config,
        analysis,
        "[Verse 1]\nline one\n[Chorus]\nline two",
        "Warm analog studio performance",
        llm=None,
    )
    assert len(full.shots) > 0
    assert full.visual_bible.interpretation is not None
