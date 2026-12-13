# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for planning milestone callbacks in ``build_manifest`` and ``mvdirector.api.plan``."""

from __future__ import annotations

from typing import Any

from mvdirector import api
from mvdirector.config import ProjectConfig
from mvdirector.models import Analysis
from mvdirector.planning.planner import build_manifest
from mvdirector.project import Project


def _normalize_manifest_for_determinism(raw: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(raw)
    cleaned.pop("created_at", None)
    cleaned.pop("updated_at", None)
    return cleaned


def test_build_manifest_emits_milestones_and_preserves_determinism(analysis: Analysis) -> None:
    config = ProjectConfig()
    events: list[tuple[str, dict[str, Any]]] = []

    manifest_baseline = build_manifest(
        config,
        analysis,
        "first line\nsecond line\nthird line",
        "Anamorphic neon style",
        llm=None,
        on_milestone=None,
    )
    manifest_with_cb = build_manifest(
        config,
        analysis,
        "first line\nsecond line\nthird line",
        "Anamorphic neon style",
        llm=None,
        on_milestone=lambda key, payload: events.append((key, dict(payload))),
    )

    assert [key for key, _ in events] == ["treatment_cast", "shot_planning"]

    cast_payload = events[0][1]
    assert isinstance(cast_payload.get("characters"), list)
    assert cast_payload.get("settings") == [
        {"name": s.name, "description": s.description}
        for s in manifest_with_cb.visual_bible.settings
    ]
    assert cast_payload.get("concept") == manifest_with_cb.visual_bible.concept
    if manifest_with_cb.visual_bible.interpretation is not None:
        interp = cast_payload.get("interpretation")
        assert isinstance(interp, dict)
        assert interp["meaning"] == manifest_with_cb.visual_bible.interpretation.meaning.strip()
        assert interp["tone"] == manifest_with_cb.visual_bible.interpretation.tone.strip()
        assert isinstance(interp["visual_motifs"], list)
        assert isinstance(interp["section_beats"], list)

    shot_payload = events[1][1]
    assert shot_payload["total_shots"] == len(manifest_with_cb.shots)
    assert (
        shot_payload["lipsync_shots"] + shot_payload["broll_shots"] == shot_payload["total_shots"]
    )

    assert _normalize_manifest_for_determinism(
        manifest_baseline.model_dump(mode="json")
    ) == _normalize_manifest_for_determinism(manifest_with_cb.model_dump(mode="json"))


def test_api_plan_emits_milestones_and_isolates_callback_errors(
    project: Project,
    analysis: Analysis,
) -> None:
    project.save_analysis(analysis)
    seen: list[tuple[str, dict[str, Any]]] = []

    _, manifest_ok = api.plan(
        project,
        overwrite=True,
        on_milestone=lambda key, payload: seen.append((key, dict(payload))),
    )
    assert [key for key, _ in seen] == ["treatment_cast", "shot_planning"]
    assert seen[1][1]["total_shots"] == len(manifest_ok.shots)

    # Raising inside on_milestone must never abort planning or alter manifest output
    def _failing_callback(key: str, payload: dict[str, Any]) -> None:
        del key, payload
        raise RuntimeError("Simulated downstream SSE failure")

    _, manifest_resilient = api.plan(
        project,
        overwrite=True,
        on_milestone=_failing_callback,
    )
    assert _normalize_manifest_for_determinism(
        manifest_ok.model_dump(mode="json")
    ) == _normalize_manifest_for_determinism(manifest_resilient.model_dump(mode="json"))


def test_serialize_interpretation_milestone_handles_empty_and_rich_fields() -> None:
    from mvdirector.models import SectionBeat, SongInterpretation
    from mvdirector.planning.planner import _serialize_interpretation_milestone

    assert _serialize_interpretation_milestone(None) is None
    assert _serialize_interpretation_milestone(SongInterpretation()) is None

    rich = SongInterpretation(
        meaning="  Quiet resolve beneath a hurried surface.  ",
        tone=" restrained and hopeful ",
        music_feel="Driving pulse with sparse verse openings.",
        visual_motifs=["  wet reflections ", "", "open doorways"],
        lyric_music_friction="Reflective words over an insistent upbeat rhythm.",
        anchor_lines=["keep moving forward", "   "],
        napkin_motif="Lone figure crossing a lit threshold at dusk.",
        literal_traps=["giant clock faces"],
        section_beats=[
            SectionBeat(
                section="Verse 1",
                emotion="guarded tension",
                story_function="world setup",
                visual_beat="Confined corridor bathed in cool light.",
                camera_energy="slow measured drift",
            ),
            SectionBeat(section="   ", emotion="ignored"),
        ],
    )
    serialized = _serialize_interpretation_milestone(rich)
    assert serialized == {
        "meaning": "Quiet resolve beneath a hurried surface.",
        "tone": "restrained and hopeful",
        "music_feel": "Driving pulse with sparse verse openings.",
        "visual_motifs": ["wet reflections", "open doorways"],
        "lyric_music_friction": "Reflective words over an insistent upbeat rhythm.",
        "anchor_lines": ["keep moving forward"],
        "napkin_motif": "Lone figure crossing a lit threshold at dusk.",
        "literal_traps": ["giant clock faces"],
        "section_beats": [
            {
                "section": "Verse 1",
                "emotion": "guarded tension",
                "story_function": "world setup",
                "visual_beat": "Confined corridor bathed in cool light.",
                "camera_energy": "slow measured drift",
            }
        ],
    }

    # literal_traps alone is still meaningful director guidance and must not be dropped
    traps_only = _serialize_interpretation_milestone(
        SongInterpretation(literal_traps=["  floating calendar pages  ", ""])
    )
    assert traps_only is not None
    assert traps_only["literal_traps"] == ["floating calendar pages"]
