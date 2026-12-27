# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Hero-prop state progression, detail framing for intermediate states, and prop-drift QC."""

from __future__ import annotations

import numpy as np

from mvdirector.config import QCConfig
from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    CheckStatus,
    Framing,
    Manifest,
    PropDesign,
    PropState,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.planning.glitch_guard import (
    _GlitchRewriteItem,
    _GlitchRewriteReply,
    guard_manifest_glitches,
    lint_manifest_glitches,
)
from mvdirector.planning.planner import PropReply, ShotCreative, _resolve_prop_states
from mvdirector.planning.prompt_lint import lint_manifest_prompts
from mvdirector.planning.prompt_repair import repair_manifest_prompts
from mvdirector.planning.prop_continuity import (
    apply_prop_state_progression,
    find_prop_state_regressions,
)
from mvdirector.qc.common import vision_checks
from mvdirector.qc.scoring import aggregate
from mvdirector.qc.vision import VisionVerdict, _build_shot_dynamic_spec

CANDLE = PropDesign(
    id="candle",
    name="Candle",
    description="A tall ivory pillar candle on a brass dish.",
    states=[
        PropState(id="unlit", description="unlit, clean white wick"),
        PropState(id="burning", description="burning, a soft flame and pooling wax"),
        PropState(id="guttering", description="guttering low, wax spilled over the dish"),
        PropState(id="snuffed", description="snuffed, a thin curl of smoke"),
    ],
)


def _shot(
    idx: int,
    *,
    state: str | None,
    shot_type: ShotType = ShotType.BROLL,
    framing: Framing = Framing.WIDE,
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
        section="Verse 1",
        setting="Attic",
        props=["candle"],
        prop_states={"candle": state} if state else {},
        is_flashback=flashback,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/s{idx:03d}.wav", start=start, end=start + 3, head_handle=0
        ),
        num_frames=49,
        spec=ShotSpec(framing=framing, still_scene="The candle on the attic floor."),
    )


def _manifest(shots: list[Shot], prop: PropDesign = CANDLE) -> Manifest:
    return Manifest(
        title="Candle",
        duration=float(len(shots) * 3),
        fps=24,
        character=Character(
            name="Ana",
            appearance="Short dark hair",
            wardrobe=[WardrobeState(id="base", description="Grey wool coat")],
        ),
        visual_bible=VisualBible(
            settings=[SetDesign(name="Attic", description="A low timber attic.")],
            props=[prop.model_copy(deep=True)],
        ),
        shots=shots,
    )


def _states(m: Manifest) -> list[str | None]:
    return [s.prop_states.get("candle") for s in m.shots]


def test_states_round_trip_and_are_omitted_from_disk_when_empty() -> None:
    plain = PropDesign(id="ring", name="Ring")
    assert "states" not in plain.model_dump(mode="json")
    assert CANDLE.model_dump(mode="json")["states"][1]["id"] == "burning"
    assert CANDLE.state_index("Burning") == 1 and CANDLE.state_index("ash") is None
    assert "prop_states" not in _shot(0, state=None).model_dump(mode="json")
    assert Manifest.model_validate(_manifest([_shot(0, state="burning")]).model_dump()).shots[
        0
    ].prop_states == {"candle": "burning"}


def test_backward_state_is_held_forward_and_unstated_shots_inherit() -> None:
    m = _manifest(
        [
            _shot(0, state="unlit"),
            _shot(1, state="guttering", shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM),
            _shot(2, state="unlit", shot_type=ShotType.PERFORMANCE),  # regression
            _shot(3, state=None, shot_type=ShotType.PERFORMANCE),  # inherits
            _shot(4, state="snuffed"),
        ]
    )
    unheld = find_prop_state_regressions(m)
    assert [r.shot_id for r in unheld] == ["s002"]
    assert not unheld[0].held
    stats = apply_prop_state_progression(m)
    assert _states(m) == ["unlit", "guttering", "guttering", "guttering", "snuffed"]
    assert stats.regressions_fixed == ["s002"] and stats.states_inherited == ["s003"]
    # Held regression remains surfaced in lint until prose is rewritten to match the held state.
    held = find_prop_state_regressions(m)
    assert [r.shot_id for r in held] == ["s002"]
    assert held[0].held and "held at 'guttering'" in held[0].message
    lint_rules = [(i.shot_id, i.rule) for i in lint_manifest_prompts(m).issues]
    assert ("s002", "prop_state_regression") in lint_rules


class _RewriteLLM:
    def __init__(self, still_prompt: str, motion_prompt: str = "") -> None:
        self.still_prompt = still_prompt
        self.motion_prompt = motion_prompt
        self.calls = 0

    def complete_json(self, *, system: str, content: list, schema: object, **kwargs: object):  # type: ignore[no-untyped-def]
        self.calls += 1
        return _GlitchRewriteReply(
            shots=[
                _GlitchRewriteItem(
                    id="s002",
                    still_prompt=self.still_prompt,
                    motion_prompt=self.motion_prompt,
                )
            ]
        )


def test_held_regression_routes_through_glitch_guard_and_repair() -> None:
    # 1. guard_manifest_glitches standalone: rewrites stale prose and clears lint warning.
    s2 = _shot(2, state="unlit", shot_type=ShotType.PERFORMANCE)
    s2.still_prompt = "The unlit tall candle stands clean on the attic floor."
    assert s2.spec is not None
    s2.spec.still_scene = s2.still_prompt
    m = _manifest(
        [
            _shot(0, state="unlit"),
            _shot(1, state="guttering", shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM),
            s2,
        ]
    )
    apply_prop_state_progression(m)
    glitches = lint_manifest_glitches(m)
    assert any(g.shot_id == "s002" and g.rule_id == "prop_state_regression" for g in glitches)

    llm = _RewriteLLM("The guttering candle drips melted wax across the brass dish.")
    guard_report = guard_manifest_glitches(m, llm=llm)  # type: ignore[arg-type]
    assert llm.calls == 1
    assert guard_report.rewritten_shot_ids == ["s002"]
    assert "guttering candle" in m.shots[2].still_prompt
    assert find_prop_state_regressions(m) == []
    assert guard_report.remaining_findings == []

    # 2. repair_manifest_prompts without LLM keeps prop_state_regression visible; with LLM
    #    Pass B rewrites and clears it.
    s2b = _shot(2, state="unlit", shot_type=ShotType.PERFORMANCE)
    s2b.still_prompt = "The unlit tall candle stands clean on the attic floor."
    assert s2b.spec is not None
    s2b.spec.still_scene = s2b.still_prompt
    m2 = _manifest(
        [
            _shot(0, state="unlit"),
            _shot(1, state="guttering", shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM),
            s2b,
        ]
    )
    apply_prop_state_progression(m2)
    no_llm_rep = repair_manifest_prompts(m2, llm=None)
    assert any(
        i.shot_id == "s002" and i.rule == "prop_state_regression"
        for i in no_llm_rep.final_lint.issues
    )

    llm2 = _RewriteLLM("The guttering low candle drips wax over the brass dish.")
    llm_rep = repair_manifest_prompts(m2, llm=llm2)  # type: ignore[arg-type]
    assert "s002" in llm_rep.pass_b_repaired_shot_ids
    assert "guttering low candle" in m2.shots[2].still_prompt
    assert not any(
        i.shot_id == "s002" and i.rule == "prop_state_regression" for i in llm_rep.final_lint.issues
    )


def test_flashbacks_may_show_an_earlier_state_without_resetting_progress() -> None:
    m = _manifest(
        [
            _shot(0, state="burning", shot_type=ShotType.PERFORMANCE),
            _shot(1, state="unlit", flashback=True),
            _shot(2, state="guttering", shot_type=ShotType.PERFORMANCE),
        ]
    )
    apply_prop_state_progression(m)
    assert _states(m) == ["burning", "unlit", "guttering"]
    assert find_prop_state_regressions(m) == []


def test_intermediate_broll_after_establishing_is_tightened_to_detail() -> None:
    m = _manifest(
        [
            _shot(0, state="unlit"),  # establishing wide stays wide
            _shot(1, state="burning"),  # intermediate cutaway -> detail
            _shot(2, state="snuffed"),  # final state keeps its framing
        ]
    )
    stats = apply_prop_state_progression(m)
    assert [s.framing for s in m.shots] == [Framing.WIDE, Framing.CLOSE_UP, Framing.WIDE]
    assert m.shots[1].spec is not None and m.shots[1].spec.framing is Framing.CLOSE_UP
    assert stats.tightened_to_detail == ["s001"]


def test_user_locked_and_performance_shots_keep_their_framing() -> None:
    locked = _shot(1, state="burning")
    locked.user_locked_type = True
    m = _manifest(
        [
            _shot(0, state="unlit"),
            locked,
            _shot(2, state="burning", shot_type=ShotType.PERFORMANCE),
        ]
    )
    apply_prop_state_progression(m)
    assert [s.framing for s in m.shots] == [Framing.WIDE, Framing.WIDE, Framing.WIDE]


def test_prompt_names_the_state_and_lint_flags_regressions() -> None:
    m = _manifest([_shot(0, state="guttering"), _shot(1, state="burning")])
    prompt = prompts.compose_still_prompt(m, m.shots[0])
    assert "now guttering low, wax spilled over the dish" in prompt
    rules = [i.rule for i in lint_manifest_prompts(m).issues if i.shot_id == "s001"]
    assert "prop_state_regression" in rules


def test_replies_coerce_states_and_map_shot_states() -> None:
    reply = PropReply.model_validate(
        {"id": "Candle", "name": "Candle", "states": ["Unlit", {"id": "Burning Low"}, 7]}
    )
    assert [s.id for s in reply.states] == ["unlit", "burning_low"]
    creative = ShotCreative.model_validate(
        {"id": "s001", "type": "broll", "setting": "Attic", "prop_states": {"Candle": "Burning"}}
    )
    bible = _manifest([]).visual_bible
    assert _resolve_prop_states(bible, creative.prop_states, ["candle"], "s001") == {
        "candle": "burning"
    }
    assert _resolve_prop_states(bible, {"candle": "melted"}, ["candle"], "s001") == {}
    assert _resolve_prop_states(bible, {"candle": "burning"}, [], "s001") == {}


class _Judge:
    disabled_reason: str | None = None

    def __init__(self, verdict: VisionVerdict) -> None:
        self.verdict = verdict

    def judge(self, *_args: object, **_kwargs: object) -> VisionVerdict:
        return self.verdict


def _check_list(
    m: Manifest,
    shot: Shot,
    verdict: VisionVerdict,
    *,
    prop_drift_hard: bool = False,
):  # type: ignore[no-untyped-def]
    return vision_checks(
        _Judge(verdict),  # type: ignore[arg-type]
        [np.zeros((16, 16, 3), dtype=np.uint8)],
        shot,
        m,
        AssetKind.STILL,
        hard_min=0.5,
        spec_hard_min=0.7,
        character_hard_min=0.4,
        prop_drift_hard=prop_drift_hard,
    )


def test_judge_spec_has_prop_rubric_only_for_hero_props() -> None:
    m = _manifest([_shot(0, state="burning")])
    assert "Hero prop continuity (Candle)" in _build_shot_dynamic_spec(
        m.shots[0], m, kind=AssetKind.STILL
    )
    plain = _manifest([_shot(0, state=None)], prop=PropDesign(id="candle", name="Candle"))
    assert "Hero prop continuity" not in _build_shot_dynamic_spec(
        plain.shots[0], plain, kind=AssetKind.STILL
    )


def test_prop_drift_is_advisory_by_default_and_hard_when_promoted() -> None:
    assert QCConfig().prop_drift_hard is False
    m = _manifest([_shot(0, state="burning")])
    verdict = VisionVerdict(
        spec_match=0.95, artifact_free=0.95, prop_drift=["candle", "Unknown Vase"]
    )
    # Default advisory mode: vision_spec passes; vision_prop_drift is weight=0, hard=False.
    advisory_results = _check_list(m, m.shots[0], verdict)
    advisory = {c.name: c for c in advisory_results}
    assert advisory["vision_spec"].status is CheckStatus.PASSED
    drift = advisory["vision_prop_drift"]
    assert drift.status is CheckStatus.FAILED
    assert not drift.hard and drift.weight == 0.0
    assert "Hero prop drift: Candle" in drift.detail
    assert "Vase" not in drift.detail
    assert drift.metrics["prop_drift"] == 1.0
    assert drift.fix_hint and "same silhouette, proportions, scale" in drift.fix_hint
    assert aggregate(advisory_results, {}, 0.7).passed

    # Promoted hard mode: vision_prop_drift blocks cleanly.
    hard_results = _check_list(m, m.shots[0], verdict, prop_drift_hard=True)
    hard_drift = next(c for c in hard_results if c.name == "vision_prop_drift")
    assert hard_drift.status is CheckStatus.FAILED
    assert hard_drift.hard and hard_drift.weight == 0.0
    assert not aggregate(hard_results, {}, 0.7).passed

    # Unknown / non-hero prop name does not fail vision_prop_drift; non-hero shots omit check.
    clean = VisionVerdict(spec_match=0.95, artifact_free=0.95, prop_drift=["Unknown Vase"])
    clean_drift = next(
        c
        for c in _check_list(m, m.shots[0], clean, prop_drift_hard=True)
        if c.name == "vision_prop_drift"
    )
    assert clean_drift.status is CheckStatus.PASSED
    plain = _manifest([_shot(0, state=None)], prop=PropDesign(id="candle", name="Candle"))
    assert "vision_prop_drift" not in {c.name for c in _check_list(plain, plain.shots[0], verdict)}


def test_unplated_prop_falls_back_to_the_first_approved_establishing_still(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from types import SimpleNamespace

    from mvdirector.generation.runner import ShotRunner
    from mvdirector.models import Attempt, RetryStrategy

    shots = [_shot(0, state="unlit"), _shot(1, state="burning"), _shot(2, state="guttering")]
    m = _manifest(shots)
    still = tmp_path / "s000.png"
    still.write_bytes(b"png")
    shots[0].still.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p", path="s000.png")
    ]
    shots[0].still.selected_attempt = 1
    fake = SimpleNamespace(_manifest=m, _project=SimpleNamespace(path=lambda rel: tmp_path / rel))
    find = ShotRunner._establishing_prop_still
    # Not reviewer-approved yet: never used as ground truth.
    assert find(fake, shots[2], "candle") is None  # type: ignore[arg-type]
    shots[0].still.reviewer_approved = True
    assert find(fake, shots[2], "candle") == still  # type: ignore[arg-type]
    assert find(fake, shots[0], "candle") is None  # type: ignore[arg-type]
    shots[0].is_flashback = True
    assert find(fake, shots[2], "candle") is None  # type: ignore[arg-type]
