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


def _shot_signature(manifest: Any) -> list[tuple[Any, ...]]:
    return [
        (s.id, round(s.start, 3), round(s.end, 3), s.section, s.type.value, s.framing)
        for s in manifest.shots
    ]


def test_split_phases_match_build_manifest_without_llm(analysis: Analysis) -> None:
    """Backward-compat guard: treatment + direct must equal the monolithic ``build_manifest``."""
    config = ProjectConfig()
    lyrics = "[Verse 1]\nwalking through the rain\n[Chorus]\nlights across the water"
    style = "Atmospheric coastal cinema, no glitter"

    full = build_manifest(config, analysis, lyrics, style, llm=None, exclusions=["neon"])
    treatment = build_treatment(config, analysis, lyrics, style, llm=None, exclusions=["neon"])
    split = direct_manifest_shots(
        treatment, config, analysis, lyrics, style, llm=None, exclusions=["neon"]
    )

    assert _shot_signature(split) == _shot_signature(full)
    assert split.visual_bible.exclusions == full.visual_bible.exclusions
    assert split.visual_bible.concept == full.visual_bible.concept
    assert split.duration == full.duration


def test_direct_manifest_shots_is_idempotent_on_the_same_treatment(analysis: Analysis) -> None:
    config = ProjectConfig()
    lyrics = "[Verse 1]\nwalking through the rain\n[Chorus]\nlights across the water"
    treatment = build_treatment(config, analysis, lyrics, "Moody film", llm=None)

    first = direct_manifest_shots(treatment, config, analysis, lyrics, "Moody film", llm=None)
    first_sig = _shot_signature(first)
    again = direct_manifest_shots(first, config, analysis, lyrics, "Moody film", llm=None)

    assert _shot_signature(again) == first_sig
    assert len(again.visual_bible.exclusions) == len(set(again.visual_bible.exclusions))


def test_concurrent_phase_calls_serialize_and_never_corrupt_the_manifest(
    project: Project,
    analysis: Analysis,
) -> None:
    """Stress: racing ``plan`` phases must serialize on the run lock and leave a valid manifest."""
    from concurrent.futures import ThreadPoolExecutor

    project.save_analysis(analysis)
    api.plan_treatment(project, overwrite=True)

    def _direct(worker: int) -> str:
        try:
            _, manifest = api.plan_shots_from_treatment(project)
        except MVDError as exc:  # lock contention is an acceptable, explicit failure
            return f"err:{type(exc).__name__}"
        return f"ok:{len(manifest.shots)}" if worker >= 0 else "unreachable"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_direct, range(8)))

    assert any(r.startswith("ok:") for r in results), results
    final = project.load_manifest()
    assert len(final.shots) > 0
    assert all(r == f"ok:{len(final.shots)}" or r.startswith("err:") for r in results), results
