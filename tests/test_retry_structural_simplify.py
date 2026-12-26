# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Two failed rerolls of one motion prompt, then a structural rewrite instead of another seed."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from mvdirector.comfy.client import ComfyClient
from mvdirector.config import RetryConfig
from mvdirector.generation import reference
from mvdirector.generation.runner import RunBudget, ShotRunner, load_templates
from mvdirector.models import (
    AssetKind,
    AssetStatus,
    Attempt,
    CameraMove,
    Character,
    RawPromptOverride,
    RetryStrategy,
    ShotType,
    WardrobeState,
)
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import (
    STRUCTURAL_SIMPLIFY_DIRECTIVE,
    RetryAction,
    RetryPolicy,
    _identical_failed_prompt_run,
    structural_simplify_directive,
)
from tests.conftest import FakeComfy
from tests.test_pipeline import ScriptedGate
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


def test_driving_video_shots_keep_the_ladder() -> None:
    _, shot = _make_manifest()
    shot.driving_video = "assets/drive/s001.mp4"
    _add(shot, 1, "they sing together and sway")
    _add(shot, 2, "they sing together and sway")
    plan = _policy().preview_plan(shot, AssetKind.VIDEO)
    assert plan.strategy is RetryStrategy.NEW_SEED
    assert not plan.structural_simplify


def test_directive_is_worded_for_who_the_shot_stages() -> None:
    manifest, shot = _make_manifest()
    solo = structural_simplify_directive(shot, manifest)
    assert "one subject" in solo and "EVERY staged performer" not in solo
    # A demoted duet: no singers left, but two characters on screen.
    shot.characters = ["lead", "ben"]
    shot.singers = []
    group = structural_simplify_directive(shot, manifest)
    assert "EVERY staged performer" in group and "one subject" not in group
    _, broll = _make_manifest(shot_type=ShotType.BROLL)
    empty = structural_simplify_directive(broll, None)
    assert "add no people" in empty
    # Camera calm-down goes to the typed lever; no "keep only the effect" against Frame 1.
    assert "camera_move" in solo and "already completed" not in solo
    assert "restart_still" not in structural_simplify_directive(
        shot, manifest, can_restart_still=False
    )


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


def test_no_rewrite_model_uses_the_deterministic_structural_rewrite() -> None:
    manifest, shot = _make_manifest()
    _add(shot, 1, "same")
    _add(shot, 2, "same")
    plan = _policy(no_llm=True).prepare(shot, AssetKind.VIDEO, manifest=manifest)
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT and plan.structural_simplify
    assert shot.video.prompt_override and shot.video.prompt_override != "same"
    assert shot.video.retry_override is not None
    assert shot.video.retry_override.camera_move is CameraMove.STATIC


def test_rejected_rewrite_falls_back_instead_of_a_third_reroll() -> None:
    manifest, shot = _make_manifest()
    _add(shot, 1, "same")
    _add(shot, 2, "same")
    llm = MagicMock()
    llm.complete_json.return_value = RetryAction(motion_action="A rejected rewrite.")

    def _reject_model_prose(text: str) -> None:
        if "rejected" in text:
            raise ValueError("policy")

    plan = _policy(llm=llm).prepare(
        shot, AssetKind.VIDEO, manifest=manifest, content_safety_checker=_reject_model_prose
    )
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT and plan.structural_simplify
    assert shot.video.prompt_override and "rejected" not in shot.video.prompt_override


def test_default_ladder_reaches_the_structural_rewrite() -> None:
    _, shot = _make_manifest()
    _add(shot, 1, "same")
    _add(shot, 2, "same")
    policy = RetryPolicy(RetryConfig(), project_seed=3, llm=MagicMock())
    plan = policy.preview_plan(shot, AssetKind.VIDEO)
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT
    assert plan.structural_simplify


def test_run_resets_on_profile_escalation_blank_prompts_and_unverified_vision() -> None:
    _, shot = _make_manifest()
    _add(shot, 1, "same")
    _add(shot, 2, "same")
    shot.video.attempts[-1].profile_id = "backup_video"
    assert _identical_failed_prompt_run(shot.video.attempts) == 1
    _, shot = _make_manifest()
    _add(shot, 1, "")
    _add(shot, 2, "")
    assert _identical_failed_prompt_run(shot.video.attempts) == 0
    _, shot = _make_manifest()
    _add(shot, 1, "same")
    _add(shot, 2, "same")
    _add(shot, 3, "same")
    assert shot.video.attempts[-1].qc is not None
    shot.video.attempts[-1].qc = _failed_qc("vision_spec", "judge unavailable").model_copy(
        deep=True
    )
    for check in shot.video.attempts[-1].qc.checks:
        check.metrics["vision_unverified"] = 1.0
    assert _identical_failed_prompt_run(shot.video.attempts) == 2


def test_does_not_fire_right_after_a_rewrite() -> None:
    # The rewrite starts a new run: one failure of the rewritten prompt is not two rerolls.
    _, shot = _make_manifest()
    _add(shot, 1, "same")
    _add(shot, 2, "same")
    shot.video.attempts[-1].strategy = RetryStrategy.REWRITE_PROMPT
    assert _identical_failed_prompt_run(shot.video.attempts) == 1
    plan = _policy().preview_plan(shot, AssetKind.VIDEO)
    assert not plan.structural_simplify


def test_uninhabited_broll_stays_empty_with_populated_manifest_characters() -> None:
    manifest, broll = _make_manifest(shot_type=ShotType.BROLL)
    manifest.characters = {
        "lead": Character(
            name="Elena",
            appearance="Dark curls.",
            wardrobe=[WardrobeState(id="default", description="Wool coat.")],
        ),
        "partner": Character(
            name="Marcus",
            appearance="Short beard.",
            wardrobe=[WardrobeState(id="default", description="Linen shirt.")],
        ),
    }
    directive = structural_simplify_directive(broll, manifest)
    assert "add no people" in directive
    assert "one subject" not in directive
    fallback = RetryPolicy.structural_fallback_action(broll, manifest)
    assert fallback.camera_move is CameraMove.STATIC
    assert fallback.motion_action and "environment" in fallback.motion_action.lower()


def test_solo_shot_with_character_display_name_is_not_classified_as_group() -> None:
    manifest, shot = _make_manifest(shot_type=ShotType.PERFORMANCE)
    manifest.characters = {
        "lead": Character(
            name="Elena",
            appearance="Dark curls.",
            wardrobe=[WardrobeState(id="default", description="Wool coat.")],
        ),
    }
    shot.character = "Elena"
    shot.characters = []
    directive = structural_simplify_directive(shot, manifest)
    assert "one subject" in directive
    assert "EVERY staged performer" not in directive


def test_runner_e2e_structural_simplify_after_two_identical_video_failures(
    project: Project, tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.PERFORMANCE, camera_move=CameraMove.SLOW_PUSH_IN
    )
    manifest.shots[0].audio_slice.path = "assets/audio/s001.wav"
    audio_path = project.path("assets/audio/s001.wav")
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    for rel in (
        "assets/sets/courtyard_wide.png",
        "assets/sets/courtyard_reverse.png",
        "assets/sets/courtyard_spot.png",
    ):
        p = project.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(sample_png)

    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(sample_png)
    reference.lock_reference(project, manifest, sheet)

    project.config.retry.max_attempts = 4
    project.config.retry.max_video_attempts = 4
    project.config.retry.diminishing_return_min_delta = 0.0
    project.config.retry.max_identical_prompt_attempts = 2
    shot.still.attempts_allowed = 4
    shot.video.attempts_allowed = 4

    base_comfy = FakeComfy(png=sample_png, mp4=sample_mp4)
    comfy = ComfyClient(
        project.config.comfy, transport=base_comfy.transport(), sleep=lambda _: None
    )
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    gates = QualityGates(
        image=ScriptedGate([True]),  # type: ignore[arg-type]
        video=ScriptedGate([False, False, True]),  # type: ignore[arg-type]
        face_analyzer=None,
    )
    llm = MagicMock()
    llm.complete_json.return_value = RetryAction(
        camera_move=CameraMove.STATIC,
        motion_action="Performer slowly turns her head toward the archway.",
    )
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=llm)
    runner = ShotRunner(project, manifest, comfy, gates, policy, templates, RunBudget(12))
    runner.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s001"])

    assert shot.still.status is AssetStatus.PASSED
    assert shot.video.status is AssetStatus.PASSED
    assert len(shot.video.attempts) == 3
    assert shot.video.attempts[0].strategy is RetryStrategy.INITIAL
    assert shot.video.attempts[1].strategy is RetryStrategy.NEW_SEED
    assert shot.video.attempts[0].prompt == shot.video.attempts[1].prompt
    assert shot.video.attempts[2].strategy is RetryStrategy.REWRITE_PROMPT
    assert shot.video.attempts[2].prompt != shot.video.attempts[1].prompt
    assert llm.complete_json.call_count == 1
    assert "STRUCTURAL SIMPLIFICATION (required)" in str(llm.complete_json.call_args)


def test_runner_e2e_deterministic_fallback_without_llm_prevents_third_reroll(
    project: Project, sample_png: bytes, sample_mp4: bytes
) -> None:
    manifest, shot = _make_manifest(shot_type=ShotType.BROLL, camera_move=CameraMove.SLOW_PUSH_IN)
    manifest.characters = {
        "lead": Character(
            name="Elena",
            appearance="Dark curls.",
            wardrobe=[WardrobeState(id="default", description="Wool coat.")],
        ),
    }
    manifest.shots[0].audio_slice.path = "assets/audio/s001.wav"
    audio_path = project.path("assets/audio/s001.wav")
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    for rel in (
        "assets/sets/courtyard_wide.png",
        "assets/sets/courtyard_reverse.png",
        "assets/sets/courtyard_spot.png",
    ):
        p = project.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(sample_png)

    project.config.retry.max_attempts = 4
    project.config.retry.max_video_attempts = 4
    project.config.retry.diminishing_return_min_delta = 0.0
    project.config.retry.max_identical_prompt_attempts = 2
    shot.still.attempts_allowed = 4
    shot.video.attempts_allowed = 4

    base_comfy = FakeComfy(png=sample_png, mp4=sample_mp4)
    comfy = ComfyClient(
        project.config.comfy, transport=base_comfy.transport(), sleep=lambda _: None
    )
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    gates = QualityGates(
        image=ScriptedGate([True]),  # type: ignore[arg-type]
        video=ScriptedGate([False, False, True]),  # type: ignore[arg-type]
        face_analyzer=None,
    )
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)
    runner = ShotRunner(project, manifest, comfy, gates, policy, templates, RunBudget(12))
    runner.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s001"])

    assert shot.video.status is AssetStatus.PASSED
    assert len(shot.video.attempts) == 3
    assert shot.video.attempts[0].prompt == shot.video.attempts[1].prompt
    assert shot.video.attempts[2].strategy is RetryStrategy.REWRITE_PROMPT
    assert shot.video.attempts[2].prompt != shot.video.attempts[1].prompt
    assert shot.video.retry_override is not None
    assert shot.video.retry_override.camera_move is CameraMove.STATIC
    assert shot.video.prompt_override and "environment" in shot.video.prompt_override.lower()
