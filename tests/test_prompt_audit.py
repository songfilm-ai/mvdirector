# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""LLM-as-parser composed-prompt audit: code decides conflicts from verbatim extracted claims."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from mvdirector.config import PlanningConfig
from mvdirector.errors import LLMError
from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    PropDesign,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.planning import prompt_audit

_COMPOSER_SING = "Performer sings naturally in sync with the vocal phrasing"
_PROSE_SHUT = "lips pressed tightly shut"


def _shot(shot_id: str = "s001", *, motion: str) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=0.0,
        end=4.0,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        setting="alley",
        character="lead",
        singers=["lead"],
        still_prompt="Medium close-up of Alex singing in the rain-slicked alley.",
        motion_prompt=motion,
        audio_slice=AudioSlice(path=f"audio/{shot_id}.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=96,
    )


def _manifest(shots: list[Shot]) -> Manifest:
    return Manifest(
        title="Test Song",
        duration=60.0,
        fps=24,
        visual_bible=VisualBible(
            style="cinematic 35mm photography",
            settings=[SetDesign(name="alley", description="rain-slicked brick alley at twilight")],
        ),
        characters={"lead": Character(name="Alex", appearance="tall musician in a denim jacket")},
        shots=shots,
    )


class _ScriptedLLM:
    """Answers the extraction schema with scripted claims and the rewrite schema with a fix."""

    def __init__(
        self,
        claims: dict[tuple[str, str], list[dict[str, str]]],
        rewrites: dict[str, str] | None = None,
    ) -> None:
        self.claims = claims
        self.rewrites = rewrites or {}
        self.systems: list[str] = []
        self.texts: list[str] = []

    def complete_json(
        self, *, system: str, content: list[dict[str, Any]], schema: Any, **_: Any
    ) -> Any:
        self.systems.append(system)
        self.texts.append("\n".join(b.get("text", "") for b in content))
        if "prompts" in schema.model_fields:
            return schema.model_validate(
                {
                    "prompts": [
                        {"id": sid, "kind": kind, "claims": claims}
                        for (sid, kind), claims in self.claims.items()
                    ]
                }
            )
        return schema.model_validate(
            {
                "shots": [
                    {"id": sid, "still_prompt": "", "motion_prompt": motion}
                    for sid, motion in self.rewrites.items()
                ]
            }
        )


def test_find_prompt_conflicts_filters_hallucinations_and_attributes_sources() -> None:
    composed = f"Alex keeps {_PROSE_SHUT} in the rain. Alex {_COMPOSER_SING} in time."
    prose = f"Alex keeps {_PROSE_SHUT} in the rain."
    conflicts = prompt_audit.find_prompt_conflicts(
        "s001",
        "motion",
        composed,
        prose,
        [
            ("mouth", "closed", _PROSE_SHUT),
            ("mouth", "singing", _COMPOSER_SING),
            ("mouth", "closed", "a quote that is not in the prompt"),
            ("weather", "rain", "in the rain"),
            ("camera", "spinning", "in time"),
        ],
        planned={"mouth": "singing"},
    )
    assert len(conflicts) == 1
    conflict = conflicts[0]
    assert conflict.axis == "mouth"
    assert {(c.value, c.from_prose) for c in conflict.claims} == {
        ("closed", True),
        ("singing", False),
    }
    assert conflict.planned_value == "singing"
    assert not conflict.composer_only


def test_find_prompt_conflicts_tolerates_adjacent_framing() -> None:
    composed = "Close-up of the face. Chest-up medium close-up shot. True wide environmental view."
    adjacent = prompt_audit.find_prompt_conflicts(
        "s001",
        "still",
        composed,
        "",
        [("framing", "close_up", "Close-up of the face"), ("framing", "medium-close", "Chest-up")],
    )
    assert adjacent == []
    far = prompt_audit.find_prompt_conflicts(
        "s001",
        "still",
        composed,
        "",
        [("framing", "close_up", "Close-up of the face"), ("framing", "wide", "True wide")],
    )
    assert len(far) == 1 and far[0].composer_only


def test_audit_rewrites_prose_caused_conflict_only() -> None:
    bad = _shot("s001", motion=f"Alex sways with {_PROSE_SHUT} as rain falls.")
    good = _shot("s002", motion="Alex sways as rain falls.")
    manifest = _manifest([bad, good])
    llm = _ScriptedLLM(
        claims={
            ("s001", "motion"): [
                {"axis": "mouth", "value": "closed", "quote": _PROSE_SHUT},
                {"axis": "mouth", "value": "singing", "quote": _COMPOSER_SING},
            ],
            ("s002", "motion"): [{"axis": "mouth", "value": "singing", "quote": _COMPOSER_SING}],
        },
        rewrites={"s001": "Alex sways and sings openly as rain falls."},
    )
    report = prompt_audit.audit_composed_prompts(manifest, llm)  # type: ignore[arg-type]
    assert report.audited_shots == 2
    assert [c.shot_id for c in report.conflicts] == ["s001"]
    assert report.rewritten_shot_ids == ["s001"]
    assert bad.motion_prompt == "Alex sways and sings openly as rain falls."
    assert good.motion_prompt == "Alex sways as rain falls."
    assert len(llm.texts) == 2
    assert "composed_prompt_conflict" in llm.texts[1]
    assert "mouth = singing" in llm.texts[1]
    assert "s002" not in llm.texts[1]
    assert "You do NOT\njudge" in llm.systems[0]


def test_audit_log_mode_and_composer_only_conflicts_never_rewrite(
    caplog: pytest.LogCaptureFixture,
) -> None:
    shot = _shot(motion="Alex sways as rain falls.")
    manifest = _manifest([shot])
    llm = _ScriptedLLM(
        claims={
            ("s001", "motion"): [
                {"axis": "cut_mode", "value": "single_take", "quote": "Single continuous shot"},
                {
                    "axis": "cut_mode",
                    "value": "cuts",
                    "quote": "preserving opening frame identity",
                },
            ]
        }
    )
    with caplog.at_level(logging.ERROR, logger="mvdirector.planning.prompt_audit"):
        report = prompt_audit.audit_composed_prompts(manifest, llm)  # type: ignore[arg-type]
    assert len(report.conflicts) == 1 and report.conflicts[0].composer_only
    assert report.rewritten_shot_ids == []
    assert len(llm.texts) == 1
    assert "prompt composer bug" in caplog.text

    shut = _shot(motion=f"Alex sways with {_PROSE_SHUT}.")
    log_llm = _ScriptedLLM(
        claims={
            ("s001", "motion"): [
                {"axis": "mouth", "value": "closed", "quote": _PROSE_SHUT},
                {"axis": "mouth", "value": "singing", "quote": _COMPOSER_SING},
            ]
        }
    )
    logged = prompt_audit.audit_composed_prompts(
        _manifest([shut]),
        log_llm,  # type: ignore[arg-type]
        rewrite=False,
    )
    assert len(logged.conflicts) == 1
    assert logged.rewritten_shot_ids == []
    assert len(log_llm.texts) == 1


def test_audit_survives_llm_errors() -> None:
    class _Broken:
        def complete_json(self, **_: Any) -> Any:
            raise LLMError("boom")

    shot = _shot(motion="Alex sways as rain falls.")
    report = prompt_audit.audit_composed_prompts(_manifest([shot]), _Broken())  # type: ignore[arg-type]
    assert report.conflicts == [] and report.rewritten_shot_ids == []


def test_audit_mode_config_defaults_off_and_accepts_yaml_booleans() -> None:
    assert PlanningConfig().audit_composed_prompts == "off"
    # YAML `on`/`yes`/`true` enable the non-destructive mode, never prompt rewrites.
    for raw, expected in ((False, "off"), (True, "log")):
        parsed = PlanningConfig.model_validate({"audit_composed_prompts": raw})
        assert parsed.audit_composed_prompts == expected


def test_audit_merges_duplicate_prompt_entries_from_the_llm() -> None:
    shot = _shot(motion=f"Alex sways with {_PROSE_SHUT} as rain falls.")
    claims = [
        {"axis": "mouth", "value": "closed", "quote": _PROSE_SHUT},
        {"axis": "mouth", "value": "singing", "quote": _COMPOSER_SING},
    ]

    class _DuplicatingLLM(_ScriptedLLM):
        def complete_json(self, *, system: str, content: Any, schema: Any, **_: Any) -> Any:
            self.texts.append("call")
            entry = {"id": "s001", "kind": "motion", "claims": claims}
            return schema.model_validate({"prompts": [entry, entry, {**entry, "kind": "Motion"}]})

    report = prompt_audit.audit_composed_prompts(
        _manifest([shot]),
        _DuplicatingLLM(claims={}),  # type: ignore[arg-type]
        rewrite=False,
    )
    assert len(report.conflicts) == 1
    assert len(report.conflicts[0].claims) == 2


def test_audit_cross_prompt_direction_prop_pluralization_and_multi_spinner_advisory(
    caplog: pytest.LogCaptureFixture,
) -> None:
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        setting="alley",
        character="lead",
        props=["ocarina"],
        still_prompt="Alex stands facing screen-left cradling a glazed clay ocarina.",
        motion_prompt=(
            "Alex runs toward screen-right holding the clay ocarinas under twin brass pinwheels."
        ),
        audio_slice=AudioSlice(path="audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=96,
    )
    manifest = Manifest(
        title="Test Song",
        duration=60.0,
        fps=24,
        visual_bible=VisualBible(
            style="cinematic 35mm photography",
            settings=[SetDesign(name="alley", description="rain-slicked brick alley at twilight")],
            props=[PropDesign(id="ocarina", name="clay ocarina", is_plural=False)],
        ),
        characters={"lead": Character(name="Alex", appearance="tall musician in a denim jacket")},
        shots=[shot],
    )
    llm = _ScriptedLLM(
        claims={
            ("s001", "still"): [
                {"axis": "direction", "value": "left", "quote": "facing screen-left"},
            ],
            ("s001", "motion"): [
                {"axis": "direction", "value": "right", "quote": "runs toward screen-right"},
                {"axis": "prop_pluralization", "value": "pluralized", "quote": "the clay ocarinas"},
                {
                    "axis": "multi_spinner",
                    "value": "multiple_spinners",
                    "quote": "twin brass pinwheels",
                },
                # Hallucinated quote must be discarded deterministically.
                {
                    "axis": "multi_spinner",
                    "value": "multiple_spinners",
                    "quote": "five ceiling fans",
                },
            ],
        },
        rewrites={"s001": "Alex runs toward screen-left holding the single clay ocarina."},
    )
    with caplog.at_level(logging.WARNING, logger="mvdirector.planning.prompt_audit"):
        report = prompt_audit.audit_composed_prompts(manifest, llm)  # type: ignore[arg-type]

    assert "singular_props=clay ocarina" in llm.texts[0]
    assert {c.axis for c in report.conflicts} == {"direction", "prop_pluralization"}
    assert report.rewritten_shot_ids == ["s001"]
    assert shot.motion_prompt == "Alex runs toward screen-left holding the single clay ocarina."
    assert "facing_motion_direction_conflict" in llm.texts[1]
    assert "singular_prop_pluralized_in_motion" in llm.texts[1]
    # Multi-spinner is advisory-only (logged & reported, does NOT force rewrite on its own).
    assert len(report.advisory_warnings) == 1
    assert report.advisory_warnings[0].code == "multi_spinner_scene"
    assert [c.quote for c in report.advisory_warnings[0].claims] == ["twin brass pinwheels"]
    assert "multi_spinner_scene" in caplog.text


def test_find_cross_prompt_conflicts_depth_duet_and_hallucination_boundaries() -> None:
    shot = _shot(motion="He steps forward toward the lens.")

    def _cc(
        sc: str,
        mc: str,
        s_cl: list[tuple[str, str, str]],
        m_cl: list[tuple[str, str, str]],
        *,
        mp: str | None = None,
        props: tuple[str, ...] = (),
    ) -> list[prompt_audit.PromptConflict]:
        return prompt_audit.find_cross_prompt_conflicts(
            shot,
            still_composed=sc,
            still_prose=sc,
            still_raw_claims=s_cl,
            motion_composed=mc,
            motion_prose=mc if mp is None else mp,
            motion_raw_claims=m_cl,
            singular_prop_names=props,
        )

    depth = _cc(
        "Rear view facing away from the camera in rain.",
        "He sprints toward the lens.",
        [("direction", "away_from_camera", "facing away from the camera")],
        [("direction", "toward_camera", "sprints toward the lens")],
    )
    assert len(depth) == 1 and depth[0].axis == "direction"

    # Duet (both left and right in still) and matching direction must NOT conflict.
    assert (
        _cc(
            "Singer A facing left and Singer B facing right.",
            "Singer B steps right across the stage.",
            [("direction", "left", "facing left"), ("direction", "right", "facing right")],
            [("direction", "right", "steps right across")],
        )
        == []
    )
    assert (
        _cc(
            "Courier facing screen-left on a quiet bridge.",
            "Courier glides smoothly toward screen-left.",
            [("direction", "left", "facing screen-left")],
            [("direction", "left", "toward screen-left")],
        )
        == []
    )

    # Non-English / arbitrary unseen prop pluralization with verbatim check.
    unseen = _cc(
        "Musicien tient un samisen sur le quai.",
        "Il lève les samisens dans la brume.",
        [],
        [("prop_pluralization", "pluralized", "lève les samisens")],
        props=("samisen",),
    )
    assert len(unseen) == 1 and unseen[0].axis == "prop_pluralization"

    # Composer-only motion direction claim (from_prose=False) never emits a rewriteable conflict.
    assert (
        _cc(
            "Subject facing screen-left in alley.",
            "Subtle sway. Composer drift toward screen-right.",
            [("direction", "left", "facing screen-left")],
            [("direction", "right", "Composer drift toward screen-right")],
            mp="Subtle sway.",
        )
        == []
    )

    # Multi-spinner alone does NOT trigger rewrite, persists prose_hash, and clean re-audit clears.
    spinner_shot = _shot(motion="Alex sways beneath two industrial exhaust fans.")
    sp_claim = {
        "axis": "multi_spinner",
        "value": "multiple_spinners",
        "quote": "two industrial exhaust fans",
    }
    spinner_llm = _ScriptedLLM(claims={("s001", "motion"): [sp_claim]})
    spinner_rep = prompt_audit.audit_composed_prompts(
        _manifest([spinner_shot]),
        spinner_llm,  # type: ignore[arg-type]
        rewrite=True,
    )
    assert spinner_rep.conflicts == [] and spinner_rep.rewritten_shot_ids == []
    assert len(spinner_rep.advisory_warnings) == 1 and len(spinner_llm.texts) == 1
    assert [f.code for f in spinner_shot.prompt_audit_findings] == ["multi_spinner_scene"]
    assert spinner_shot.prompt_audit_findings[0].prose_hash

    clean_llm = _ScriptedLLM(claims={("s001", "motion"): []})
    prompt_audit.audit_composed_prompts(_manifest([spinner_shot]), clean_llm, rewrite=False)  # type: ignore[arg-type]
    assert spinner_shot.prompt_audit_findings == []
    assert "prompt_audit_findings" not in spinner_shot.model_dump(mode="json")

    # Log-mode persists unrewritten cross-prompt conflicts with prose_hash; JSON round-trip works.
    unrewritten = _shot(motion="Alex runs toward screen-right.")
    dir_claims = {
        ("s001", "still"): [{"axis": "direction", "value": "left", "quote": "Medium close-up"}],
        ("s001", "motion"): [
            {"axis": "direction", "value": "right", "quote": "runs toward screen-right"}
        ],
    }
    m_log = _manifest([unrewritten])
    prompt_audit.audit_composed_prompts(m_log, _ScriptedLLM(claims=dir_claims), rewrite=False)  # type: ignore[arg-type]
    assert [f.code for f in unrewritten.prompt_audit_findings] == [
        "facing_motion_direction_conflict"
    ]
    reloaded = Manifest.model_validate(m_log.model_dump(mode="json"))
    assert reloaded.shots[0].prompt_audit_findings == unrewritten.prompt_audit_findings

    # prompt_repair.repair_manifest_prompts persists advisories and clears repaired conflicts.
    from mvdirector.config import ProjectConfig
    from mvdirector.planning.prompt_repair import repair_manifest_prompts

    s_rep = _shot(motion="Alex runs toward screen-right under twin ceiling fans.")
    m_rep, cfg = _manifest([s_rep]), ProjectConfig()
    cfg.planning.audit_composed_prompts = "rewrite"
    rep_claims = {
        ("s001", "still"): dir_claims[("s001", "still")],
        ("s001", "motion"): [
            *dir_claims[("s001", "motion")],
            {"axis": "multi_spinner", "value": "multiple_spinners", "quote": "twin ceiling fans"},
        ],
    }
    rep_llm = _ScriptedLLM(
        claims=rep_claims, rewrites={"s001": "Alex sways softly under twin ceiling fans."}
    )
    repair_manifest_prompts(m_rep, config=cfg, llm=rep_llm)  # type: ignore[arg-type]
    assert [f.code for f in s_rep.prompt_audit_findings] == ["multi_spinner_scene"]
