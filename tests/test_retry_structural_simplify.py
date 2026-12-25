# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Two failed rerolls of one motion prompt, then a structural rewrite instead of another seed."""

from __future__ import annotations

from unittest.mock import MagicMock

from mvdirector.config import RetryConfig
from mvdirector.models import (
    AssetKind,
    Attempt,
    RawPromptOverride,
    RetryStrategy,
    ShotType,
)
from mvdirector.retry import (
    STRUCTURAL_SIMPLIFY_DIRECTIVE,
    RetryAction,
    RetryPolicy,
    _identical_failed_prompt_run,
)
from tests.test_retry_override import _failed_qc, _make_manifest

_LADDER = [RetryStrategy.NEW_SEED, RetryStrategy.NEW_SEED, RetryStrategy.REWRITE_PROMPT]


def _add(shot, number: int, prompt: str, *, error: str | None = None, passed: bool = False):
    qc = None if error else _failed_qc("temporal", "clip is nearly static")
    if qc is not None and passed:
        qc = qc.model_copy(update={"passed": True})
    shot.video.attempts.append(
        Attempt(
            number=number,
            strategy=RetryStrategy.INITIAL if number == 1 else RetryStrategy.NEW_SEED,
            seed=number,
            prompt=prompt,
            path=f"assets/videos/s001_{number:02d}.mp4",
            qc=qc,
            error=error,
        )
    )


def _policy(limit: int | None = 2, llm=None, *, no_llm: bool = False) -> RetryPolicy:
    return RetryPolicy(
        RetryConfig(strategies=_LADDER, max_identical_prompt_attempts=limit),
        project_seed=3,
        llm=None if no_llm else (llm or MagicMock()),
    )


def test_two_identical_failures_switch_the_next_attempt_to_a_structural_rewrite() -> None:
    _, shot = _make_manifest()
    _add(shot, 1, "she spills wine on him as he laughs")
    _add(shot, 2, "she spills wine on him as he laughs")
    plan = _policy().preview_plan(shot, AssetKind.VIDEO)
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT
    assert plan.structural_simplify


def test_without_the_rule_the_ladder_reseeds() -> None:
    _, shot = _make_manifest()
    _add(shot, 1, "same")
    _add(shot, 2, "same")
    plan = _policy(limit=None).preview_plan(shot, AssetKind.VIDEO)
    assert plan.strategy is RetryStrategy.NEW_SEED
    assert not plan.structural_simplify


def test_duets_and_driving_video_shots_keep_the_ladder() -> None:
    # "One subject" would erase a duet partner; a driving video owns the motion.
    for update in ({"singers": ["ana", "ben"]}, {"driving_video": "assets/drive/s001.mp4"}):
        _, shot = _make_manifest()
        for key, value in update.items():
            setattr(shot, key, value)
        _add(shot, 1, "they sing together and sway")
        _add(shot, 2, "they sing together and sway")
        plan = _policy().preview_plan(shot, AssetKind.VIDEO)
        assert plan.strategy is RetryStrategy.NEW_SEED, update
        assert not plan.structural_simplify


def test_different_prompts_keep_the_ladder() -> None:
    _, shot = _make_manifest()
    _add(shot, 1, "first motion")
    _add(shot, 2, "second motion")
    plan = _policy().preview_plan(shot, AssetKind.VIDEO)
    assert plan.strategy is RetryStrategy.NEW_SEED
    assert not plan.structural_simplify


def test_user_owned_prompts_are_never_rewritten() -> None:
    _, shot = _make_manifest()
    shot.raw_override = RawPromptOverride(bypass_structured_render=True, motion="mine")
    _add(shot, 1, "mine")
    _add(shot, 2, "mine")
    plan = _policy().preview_plan(shot, AssetKind.VIDEO)
    assert plan.strategy is RetryStrategy.NEW_SEED


def test_stills_are_out_of_scope() -> None:
    _, shot = _make_manifest(shot_type=ShotType.BROLL)
    for n in (1, 2):
        shot.still.attempts.append(
            Attempt(
                number=n,
                strategy=RetryStrategy.INITIAL,
                seed=n,
                prompt="same",
                path=f"assets/stills/s001_{n:02d}.png",
                qc=_failed_qc("sharpness", "soft"),
            )
        )
    plan = _policy().preview_plan(shot, AssetKind.STILL, can_repair=False)
    assert not plan.structural_simplify


def test_run_counting_skips_errors_and_stops_at_a_pass_or_a_new_prompt() -> None:
    _, shot = _make_manifest()
    _add(shot, 1, "a")
    _add(shot, 2, "b")
    _add(shot, 3, "b", error="provider timeout")
    _add(shot, 4, "B  ")  # whitespace and case are normalized
    assert _identical_failed_prompt_run(shot.video.attempts) == 2
    _add(shot, 5, "b", passed=True)
    assert _identical_failed_prompt_run(shot.video.attempts) == 0


def test_prepare_sends_the_structural_directive_to_the_rewrite_model() -> None:
    manifest, shot = _make_manifest()
    _add(shot, 1, "she spills wine on him as he laughs")
    _add(shot, 2, "she spills wine on him as he laughs")
    llm = MagicMock()
    llm.complete_json.return_value = RetryAction(
        motion_action="Wine already darkens his shirt; he looks down slowly."
    )
    plan = _policy(llm=llm).prepare(shot, AssetKind.VIDEO, manifest=manifest)
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT
    assert plan.structural_simplify
    sent = str(llm.complete_json.call_args)
    assert "STRUCTURAL SIMPLIFICATION" in sent
    assert STRUCTURAL_SIMPLIFY_DIRECTIVE.startswith("STRUCTURAL SIMPLIFICATION (required)")


def test_config_default() -> None:
    assert RetryConfig().max_identical_prompt_attempts == 2


def test_no_rewrite_model_means_no_structural_rewrite() -> None:
    _, shot = _make_manifest()
    _add(shot, 1, "same")
    _add(shot, 2, "same")
    plan = _policy(no_llm=True).preview_plan(shot, AssetKind.VIDEO)
    assert plan.strategy is RetryStrategy.NEW_SEED


def test_does_not_fire_right_after_a_rewrite() -> None:
    _, shot = _make_manifest()
    _add(shot, 1, "same")
    _add(shot, 2, "same")
    shot.video.attempts[-1].strategy = RetryStrategy.REWRITE_PROMPT
    plan = _policy().preview_plan(shot, AssetKind.VIDEO)
    assert not plan.structural_simplify
