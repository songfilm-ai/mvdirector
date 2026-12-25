# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Hero-prop state progression, detail framing for intermediate states, and prop-drift QC."""

from __future__ import annotations

import numpy as np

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
from mvdirector.planning.planner import PropReply, ShotCreative, _resolve_prop_states
from mvdirector.planning.prompt_lint import lint_manifest_prompts
from mvdirector.planning.prop_continuity import (
    apply_prop_state_progression,
    find_prop_state_regressions,
)
from mvdirector.qc.common import vision_checks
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
    assert [r.shot_id for r in find_prop_state_regressions(m)] == ["s002"]
    stats = apply_prop_state_progression(m)
    assert _states(m) == ["unlit", "guttering", "guttering", "guttering", "snuffed"]
    assert stats.regressions_fixed == ["s002"] and stats.states_inherited == ["s003"]
    assert find_prop_state_regressions(m) == []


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


def _spec_check(m: Manifest, shot: Shot, verdict: VisionVerdict):  # type: ignore[no-untyped-def]
    results = vision_checks(
        _Judge(verdict),  # type: ignore[arg-type]
        [np.zeros((16, 16, 3), dtype=np.uint8)],
        shot,
        m,
        AssetKind.STILL,
        hard_min=0.5,
        spec_hard_min=0.7,
        character_hard_min=0.4,
    )
    return next(c for c in results if c.name == "vision_spec")


def test_judge_spec_has_prop_rubric_only_for_hero_props() -> None:
    m = _manifest([_shot(0, state="burning")])
    assert "Hero prop continuity (Candle)" in _build_shot_dynamic_spec(
        m.shots[0], m, kind=AssetKind.STILL
    )
    plain = _manifest([_shot(0, state=None)], prop=PropDesign(id="candle", name="Candle"))
    assert "Hero prop continuity" not in _build_shot_dynamic_spec(
        plain.shots[0], plain, kind=AssetKind.STILL
    )


def test_prop_drift_fails_spec_with_a_match_reference_hint() -> None:
    m = _manifest([_shot(0, state="burning")])
    verdict = VisionVerdict(
        spec_match=0.95, artifact_free=0.95, prop_drift=["candle", "Unknown Vase"]
    )
    check = _spec_check(m, m.shots[0], verdict)
    assert check.status is CheckStatus.FAILED
    assert "Hero prop drift: Candle" in check.detail
    assert "Vase" not in check.detail
    assert check.metrics["prop_drift"] == 1.0
    assert check.fix_hint and "same silhouette, proportions, scale" in check.fix_hint
    clean = VisionVerdict(spec_match=0.95, artifact_free=0.95, prop_drift=["Unknown Vase"])
    assert _spec_check(m, m.shots[0], clean).status is CheckStatus.PASSED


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
