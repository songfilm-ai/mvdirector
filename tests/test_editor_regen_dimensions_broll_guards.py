# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for reviewer still-swap clip regeneration, rolling-deploy
AssetState serialization, grid-snapped render sizing, and receding rear-view crowd continuity.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from mvdirector import api as mvd_api
from mvdirector.comfy.profiles import (
    ProfileCapabilities,
    ProfileMetadata,
    PromptDialectSpec,
    ResolutionSpec,
    ResolvedProfile,
)
from mvdirector.comfy.workflow import Binding, OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.config import ProjectConfig, VideoConfig
from mvdirector.generation.runner import ShotRunner, _PreparedAttempt, resolve_still_size
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    CameraAnglePreset,
    CameraMove,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MouthStateMode,
    RetryStrategy,
    Review,
    ReviewDecision,
    Shot,
    ShotType,
)
from mvdirector.planning.renderer import (
    render_motion_prompt,
    render_motion_prompt_with_report,
    render_still_prompt,
    render_still_prompt_with_report,
)
from mvdirector.planning.resolver import ResolvedShotIntent
from mvdirector.project import _FIELD_DELETED, compute_shot_field_diff
from mvdirector.retry import AttemptPlan
from mvdirector.review import policy as review_policy


def _make_profile(
    *,
    modality: str = "video",
    size_multiple: int | None = None,
    max_long_edge: int | None = None,
    max_short_edge: int | None = None,
) -> ResolvedProfile:
    meta = ProfileMetadata(
        id=f"test_{modality}_profile",
        capabilities=ProfileCapabilities(
            modality="image" if modality == "image" else "video",
            inputs={"single_still"} if modality == "video" else set(),
        ),
        resolution=ResolutionSpec(
            size_multiple=size_multiple,
            max_long_edge=max_long_edge,
            max_short_edge=max_short_edge,
        ),
    )
    bindings = WorkflowBindings(
        workflow=f"generic_{modality}.api.json",
        inputs={
            "positive_prompt": [Binding(node="1", field="text")],
            "seed": [Binding(node="2", field="seed")],
        },
        output=OutputSpec(node="9", extensions=[".png" if modality == "image" else ".mp4"]),
        profile=meta,
    )
    tpl = WorkflowTemplate(meta.id, bindings, graph={})
    return ResolvedProfile(profile_id=meta.id, template=tpl, metadata=meta)


def _make_shot(
    shot_id: str = "s010",
    *,
    shot_type: ShotType = ShotType.BROLL,
    fallback_from: ShotType | None = None,
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        section="Chorus",
        start=30.0,
        end=34.0,
        type=shot_type,
        fallback_from=fallback_from,
        framing=Framing.MEDIUM,
        setting="coastal boardwalk",
        still_prompt="Still scene description.",
        motion_prompt="Motion scene description.",
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=30.0,
            end=34.0,
            head_handle=0.0,
        ),
        num_frames=97,
    )


def test_asset_state_reviewer_reset_serialization_and_validation(tmp_path: Path) -> None:
    """Default reviewer_reset=False is omitted on serialization for rolling-deploy safety,
    reviewer_reset=True is serialized, non-boolean values are rejected strictly, and
    compute_shot_field_diff + merge_shot_updates delete reviewer_reset cleanly on reset/rollback.
    """
    default_state = AssetState()
    assert default_state.reviewer_reset is False
    assert "reviewer_reset" not in default_state.model_dump(mode="json")

    flagged = AssetState(reviewer_reset=True)
    dumped_flagged = flagged.model_dump(mode="json")
    assert dumped_flagged["reviewer_reset"] is True

    # Resetting without reviewer_reset=True (e.g. autonomous restart) clears the flag and
    # emits _FIELD_DELETED so merge_shot_updates removes the key on disk.
    proj_dir = tmp_path / "reset_diff_proj"
    project = mvd_api.open_project(mvd_api.init_project(proj_dir))
    shot = _make_shot("s001")
    shot.video.reviewer_reset = True
    project.save_manifest(Manifest(title="generic_track", duration=60.0, fps=24, shots=[shot]))

    before = shot.model_dump(mode="json")
    shot.video.reset(shot.video.attempts_allowed, supersede=True)
    assert shot.video.reviewer_reset is False
    after = shot.model_dump(mode="json")
    assert "reviewer_reset" not in after["video"]
    diff = compute_shot_field_diff(before, after)
    assert diff["video"]["reviewer_reset"] is _FIELD_DELETED

    merged = project.merge_shot_updates({"s001": diff}, push_assets=False)
    assert merged is not None
    reloaded_shot = merged.shot("s001")
    assert reloaded_shot.video.reviewer_reset is False
    assert "reviewer_reset" not in reloaded_shot.video.model_dump(mode="json")

    with pytest.raises(ValidationError):
        AssetState.model_validate({"reviewer_reset": 1})
    with pytest.raises(ValidationError):
        AssetState.model_validate({"reviewer_reset": "yes"})


def test_lock_free_rollback_and_post_reset_completion_clear_reviewer_reset(
    tmp_path: Path,
) -> None:
    """Lock-free rollback must delete reviewer_reset from persisted manifest, and recording a
    non-error post-reset attempt clears reviewer_reset while infra errors keep it set.
    """
    proj_dir = tmp_path / "rollback_proj"
    project = mvd_api.open_project(mvd_api.init_project(proj_dir))
    shot = _make_shot("s002", shot_type=ShotType.BROLL, fallback_from=ShotType.LIPSYNC)
    shot.still.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p1", path="s1.png")
    ]
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 1
    shot.video.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="v1", path="v1.mp4")
    ]
    shot.video.status = AssetStatus.EXHAUSTED
    manifest = Manifest(title="generic_track", duration=60.0, fps=24, shots=[shot])
    project.save_manifest(manifest)

    # Simulate lock-free prep persisting reviewer_reset=True, PLUS runner.run() mutating and
    # persisting prompt_override, retry_override, and qc_retry_cost_usd before failing with
    # zero recorded attempts. Rollback across (pre_rollback_dump, failed_dump) must revert BOTH!
    from mvdirector.models import RetryOverride

    shot_snapshot = shot.model_copy(deep=True)
    shot.still.reset(2, supersede=True, reviewer_reset=True)
    shot.video.reset(2, supersede=True, reviewer_reset=True)
    pre_rollback_dump = shot.model_dump(mode="json")
    prep_diff = compute_shot_field_diff(shot_snapshot.model_dump(mode="json"), pre_rollback_dump)
    project.merge_shot_updates({"s002": prep_diff}, push_assets=False)
    prepared_on_disk = project.load_manifest().shot("s002")
    assert prepared_on_disk.still.reviewer_reset is True
    assert prepared_on_disk.video.reviewer_reset is True

    # Simulate runner.run() mutating and persisting overrides & QC spend before aborting, AND
    # clearing in-memory reviewer_reset before failure to prove both baselines are merged.
    shot.still.prompt_override = "Runner-generated prompt override"
    shot.still.retry_override = RetryOverride(framing=Framing.WIDE)
    shot.qc_retry_cost_usd = 0.025
    runner_diff = compute_shot_field_diff(pre_rollback_dump, shot.model_dump(mode="json"))
    project.merge_shot_updates({"s002": runner_diff}, push_assets=False)
    shot.still.reviewer_reset = False
    shot.video.reviewer_reset = False
    failed_dump = shot.model_dump(mode="json")

    result = mvd_api.GenerateResult(project=project, manifest=manifest)
    mvd_api._restore_shot_after_failed_run(
        project,
        result,
        "s002",
        shot_snapshot,
        rollback_baselines=[pre_rollback_dump, failed_dump],
    )
    restored = project.load_manifest().shot("s002")
    assert restored.still.reviewer_reset is False
    assert restored.video.reviewer_reset is False
    assert restored.still.prompt_override is None
    assert restored.still.retry_override is None
    assert restored.qc_retry_cost_usd == 0.0
    assert "reviewer_reset" not in restored.still.model_dump(mode="json")
    assert "reviewer_reset" not in restored.video.model_dump(mode="json")
    assert "retry_override" not in restored.still.model_dump(mode="json")

    # Recording an infra error keeps reviewer_reset=True; a non-error completion clears it.
    from mvdirector.generation.runner import RunBudget

    runner = ShotRunner.__new__(ShotRunner)
    import threading

    runner._manifest_lock = threading.RLock()
    runner._manifest = manifest
    runner._budget = RunBudget(10)
    runner._prompt_event_sink = None
    runner._merge_on_save = False
    runner._unflushed_generations = 0
    runner._touched_shot_ids = set()
    runner._emit = lambda _ev: None  # type: ignore[method-assign]
    runner._estimate_attempt_cost = lambda *_args, **_kwargs: 0.0  # type: ignore[method-assign]

    shot.video.reviewer_reset = True
    infra_attempt = Attempt(
        number=2, strategy=RetryStrategy.INITIAL, seed=2, prompt="v2", error="timeout"
    )
    runner._apply_anti_regression_and_record(
        _PreparedAttempt(
            shot=shot,
            kind=AssetKind.VIDEO,
            plan=AttemptPlan(number=2, strategy=RetryStrategy.INITIAL, seed=2),
            destination=proj_dir / "assets" / "videos" / "s002_a02.mp4",
            attempt=infra_attempt,
            prev_attempt=None,
            has_explicit_instruction=False,
            profile=None,
        )
    )
    assert shot.video.reviewer_reset is True

    evaluated_attempt = Attempt(
        number=3, strategy=RetryStrategy.INITIAL, seed=3, prompt="v3", path="v3.mp4"
    )
    runner._apply_anti_regression_and_record(
        _PreparedAttempt(
            shot=shot,
            kind=AssetKind.VIDEO,
            plan=AttemptPlan(number=3, strategy=RetryStrategy.INITIAL, seed=3),
            destination=proj_dir / "assets" / "videos" / "s002_a03.mp4",
            attempt=evaluated_attempt,
            prev_attempt=None,
            has_explicit_instruction=False,
            profile=None,
        )
    )
    assert shot.video.reviewer_reset is False
    assert "reviewer_reset" not in shot.video.model_dump(mode="json")


def test_reviewer_still_swap_on_fallback_shot_is_not_autonomous_qc_retry() -> None:
    """Approving a newly recreated still on a fallback shot and regenerating its clip must
    not be misclassified as an autonomous QC retry, while subsequent retries ARE capped.
    """
    cfg = ProjectConfig()
    shot = _make_shot("s030", shot_type=ShotType.BROLL, fallback_from=ShotType.LIPSYNC)
    shot.still.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p1", path="s1.png"),
        Attempt(number=2, strategy=RetryStrategy.INITIAL, seed=2, prompt="p2", path="s2.png"),
    ]
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 2
    shot.video.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="v1", path="v1.mp4"),
        Attempt(
            number=2, strategy=RetryStrategy.REWRITE_PROMPT, seed=2, prompt="v2", path="v2.mp4"
        ),
    ]
    shot.video.status = AssetStatus.EXHAUSTED
    manifest = Manifest(title="generic_track", duration=180.0, fps=24, shots=[shot])

    review_policy.reject(manifest, "s030", "Replace framing", AssetKind.STILL, cfg, attempts=1)
    assert shot.still.reviewer_reset is True
    assert shot.video.reviewer_reset is True
    assert shot.video.superseded_through == 2

    # First post-reset clip attempt is human-initiated (even if an earlier infra error occurred).
    shot.still.status = AssetStatus.PASSED
    shot.review = Review()
    first_clip_plan = AttemptPlan(number=3, strategy=RetryStrategy.INITIAL, seed=33)
    assert (
        ShotRunner._is_autonomous_qc_retry(shot, AssetKind.VIDEO, shot.video, first_clip_plan)
        is False
    )

    shot.video.attempts.append(
        Attempt(number=3, strategy=RetryStrategy.INITIAL, seed=33, prompt="v3", error="timeout")
    )
    retry_after_infra = AttemptPlan(number=4, strategy=RetryStrategy.INITIAL, seed=44)
    assert (
        ShotRunner._is_autonomous_qc_retry(shot, AssetKind.VIDEO, shot.video, retry_after_infra)
        is False
    )

    # Once a non-error post-reset attempt completes and fails QC, the next attempt IS autonomous.
    shot.video.attempts.append(
        Attempt(number=4, strategy=RetryStrategy.INITIAL, seed=44, prompt="v4", path="v4.mp4")
    )
    second_clip_plan = AttemptPlan(number=5, strategy=RetryStrategy.REWRITE_PROMPT, seed=55)
    assert (
        ShotRunner._is_autonomous_qc_retry(shot, AssetKind.VIDEO, shot.video, second_clip_plan)
        is True
    )


def test_fallback_shot_with_single_initial_attempt_does_not_bypass_qc_cost_limit() -> None:
    """Regression: on a fallback shot with < 2 INITIAL attempts, reviewer video rejection
    must exempt ONLY the first post-reset attempt, not every subsequent REWRITE_PROMPT retry.
    """
    cfg = ProjectConfig()
    shot = _make_shot("s031", shot_type=ShotType.BROLL, fallback_from=ShotType.LIPSYNC)
    shot.video.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="v1", path="v1.mp4"),
    ]
    shot.video.status = AssetStatus.EXHAUSTED
    manifest = Manifest(title="generic_track", duration=180.0, fps=24, shots=[shot])

    review_policy.reject(
        manifest, "s031", "Slower camera movement", AssetKind.VIDEO, cfg, attempts=4
    )
    assert shot.video.reviewer_reset is True
    assert shot.video.strategy_reset_through == 1

    # Attempt #2 (with director note -> REWRITE_PROMPT) is the human-initiated redo -> exempt.
    first_redo = AttemptPlan(number=2, strategy=RetryStrategy.REWRITE_PROMPT, seed=22)
    assert (
        ShotRunner._is_autonomous_qc_retry(shot, AssetKind.VIDEO, shot.video, first_redo) is False
    )

    # Attempt #2 completes without infra error and fails QC; only 1 INITIAL exists in attempts!
    shot.video.attempts.append(
        Attempt(
            number=2, strategy=RetryStrategy.REWRITE_PROMPT, seed=22, prompt="v2", path="v2.mp4"
        )
    )
    # Attempt #3 MUST be classified as autonomous QC retry (no infinite qc_cost_limit bypass).
    third_attempt = AttemptPlan(number=3, strategy=RetryStrategy.REWRITE_PROMPT, seed=33)
    assert (
        ShotRunner._is_autonomous_qc_retry(shot, AssetKind.VIDEO, shot.video, third_attempt) is True
    )


def test_attach_shot_sketch_reset_marks_reviewer_reset(tmp_path: Path) -> None:
    """Human-initiated sketch reset via api.attach_shot_sketch(..., reset_still=True) sets
    reviewer_reset=True on both still and video so subsequent generation is not cost-blocked.
    """
    proj_dir = tmp_path / "sketch_proj"
    project = mvd_api.open_project(mvd_api.init_project(proj_dir))
    shot = _make_shot("s005", shot_type=ShotType.BROLL, fallback_from=ShotType.LIPSYNC)
    shot.still.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p1", path="s1.png")
    ]
    shot.video.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="v1", path="v1.mp4")
    ]
    project.save_manifest(Manifest(title="generic_track", duration=60.0, fps=24, shots=[shot]))

    sketch_src = tmp_path / "sketch.png"
    Image.new("RGB", (64, 64), color=(120, 120, 120)).save(sketch_src)

    mvd_api.attach_shot_sketch(proj_dir, "s005", sketch_src, reset_still=True)
    reloaded = project.load_manifest().shot("s005")
    assert reloaded.still.reviewer_reset is True
    assert reloaded.video.reviewer_reset is True
    assert reloaded.video.superseded_through == 1

    mvd_api.attach_shot_sketch(proj_dir, "s005", clear=True, reset_still=True)
    cleared = project.load_manifest().shot("s005")
    assert cleared.still.reviewer_reset is True
    assert cleared.video.reviewer_reset is True


def test_legacy_manifest_without_reviewer_reset_exempts_approved_superseded_video() -> None:
    """Existing manifests saved before ``reviewer_reset`` still exempt an explicitly approved
    superseded clip when still_restarts == 0, while automatic fallbacks remain capped.
    """
    shot = _make_shot("s044", shot_type=ShotType.BROLL, fallback_from=ShotType.LIPSYNC)
    shot.video = AssetState(
        status=AssetStatus.PENDING,
        attempts=[
            Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="v1", path="v1.mp4"),
            Attempt(number=2, strategy=RetryStrategy.INITIAL, seed=2, prompt="v2", path="v2.mp4"),
        ],
        superseded_through=2,
        strategy_reset_through=2,
        reviewer_reset=False,
    )
    plan = AttemptPlan(number=3, strategy=RetryStrategy.INITIAL, seed=33)

    shot.review = Review(decision=None)
    assert ShotRunner._is_autonomous_qc_retry(shot, AssetKind.VIDEO, shot.video, plan) is True

    shot.review = Review(decision=ReviewDecision.APPROVED)
    shot.still_restarts = 0
    assert ShotRunner._is_autonomous_qc_retry(shot, AssetKind.VIDEO, shot.video, plan) is False

    shot.still_restarts = 1
    assert ShotRunner._is_autonomous_qc_retry(shot, AssetKind.VIDEO, shot.video, plan) is True


def test_resolve_render_size_snaps_off_grid_draft_and_clamps_edges_consistently() -> None:
    """Coarse-grid profiles snap off-grid draft dimensions (960x544 -> 896x512, 544x960 ->
    512x896), enforce max_long_edge consistently for both on-grid and off-grid drafts, and
    wire into resolve_still_size while keeping resolve_size backward-compatible.
    """
    landscape_cfg = VideoConfig(width=1920, height=1080, draft_width=960, draft_height=544)
    portrait_cfg = VideoConfig(width=1080, height=1920, draft_width=544, draft_height=960)

    coarse = _make_profile(modality="video", size_multiple=64)
    fine = _make_profile(modality="video", size_multiple=16)
    unconstrained = _make_profile(modality="video", size_multiple=None)
    capped = _make_profile(modality="video", size_multiple=64, max_long_edge=768)

    assert coarse.resolve_render_size(1920, 1080, draft=True, fallback_video_cfg=landscape_cfg) == (
        896,
        512,
    )
    assert coarse.resolve_render_size(1080, 1920, draft=True, fallback_video_cfg=portrait_cfg) == (
        512,
        896,
    )
    assert fine.resolve_render_size(1920, 1080, draft=True, fallback_video_cfg=landscape_cfg) == (
        960,
        544,
    )
    assert unconstrained.resolve_render_size(
        1920, 1080, draft=True, fallback_video_cfg=landscape_cfg
    ) == (960, 544)

    # Consistent max_long_edge and max_short_edge clamping for both off-grid (960x544) and
    # on-grid (896x512) drafts (neither bypasses edge caps and both align to size_multiple=64).
    on_grid_cfg = VideoConfig(width=1920, height=1080, draft_width=896, draft_height=512)
    off_grid_capped = capped.resolve_render_size(
        1920, 1080, draft=True, fallback_video_cfg=landscape_cfg
    )
    on_grid_capped = capped.resolve_render_size(
        1920, 1080, draft=True, fallback_video_cfg=on_grid_cfg
    )
    assert max(off_grid_capped) <= 768
    assert off_grid_capped[0] % 64 == 0 and off_grid_capped[1] % 64 == 0
    assert max(on_grid_capped) <= 768
    assert on_grid_capped[0] % 64 == 0 and on_grid_capped[1] % 64 == 0
    assert on_grid_capped == (768, 448)

    short_capped = _make_profile(modality="video", size_multiple=64, max_short_edge=384)
    short_result = short_capped.resolve_render_size(
        1920, 1080, draft=True, fallback_video_cfg=landscape_cfg
    )
    assert min(short_result) <= 384
    assert short_result[0] % 64 == 0 and short_result[1] % 64 == 0

    # When profile.resolution.size_multiple is None and max_long_edge downscales an explicit draft,
    # snap back to fallback_video_cfg.size_multiple (e.g. 16) instead of leaving an off-grid size.
    cfg_mult16 = VideoConfig(
        width=1920, height=1080, draft_width=960, draft_height=544, size_multiple=16
    )
    capped_unconstrained = _make_profile(modality="video", size_multiple=None, max_long_edge=768)
    downscaled_fallback = capped_unconstrained.resolve_render_size(
        1920, 1080, draft=True, fallback_video_cfg=cfg_mult16
    )
    assert downscaled_fallback == (768, 432)
    assert max(downscaled_fallback) <= 768
    assert downscaled_fallback[0] % 16 == 0 and downscaled_fallback[1] % 16 == 0

    # Backward compatibility: resolve_size itself returns explicit draft verbatim.
    assert coarse.resolve_size(1920, 1080, draft=True, fallback_video_cfg=landscape_cfg) == (
        960,
        544,
    )

    # resolve_still_size snaps off-grid draft stills for coarse-grid image profiles too.
    coarse_img = _make_profile(modality="image", size_multiple=64)
    shot = _make_shot("s012", shot_type=ShotType.BROLL)
    manifest = Manifest(title="generic_track", duration=60.0, fps=24, shots=[shot])
    assert resolve_still_size(
        shot, manifest, landscape_cfg, profile=coarse_img, draft=True, framing=Framing.MEDIUM
    ) == (896, 512)


def _rear_shot(
    shot_id: str,
    still_scene: str,
    motion_action: str = "Camera holds steady.",
    *,
    set_name: str = "Street",
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.WIDE,
    camera_angle: CameraAnglePreset = CameraAnglePreset.EYE_LEVEL,
    face_visibility: FaceVisibilityMode = FaceVisibilityMode.REAR,
    ots_shoulder: str = "",
    background_crowd_receding: bool = False,
) -> ResolvedShotIntent:
    return ResolvedShotIntent(
        shot_id=shot_id,
        shot_type=shot_type,
        framing=framing,
        camera_angle=camera_angle,
        camera_move=CameraMove.STATIC,
        face_visibility=face_visibility,
        mouth_state=MouthStateMode.NONE,
        ots_shoulder=ots_shoulder,
        background_crowd_receding=background_crowd_receding,
        still_scene=still_scene,
        motion_action=motion_action,
        set_name=set_name,
    )


def test_rear_view_crowd_continuity_typed_opt_in_and_resolver_clamps() -> None:
    """Rear-view receding crowd continuity is driven strictly by the typed
    ``ShotSpec.background_crowd_receding`` axis (governed tier in both still and motion),
    is rolling-deploy safe on disk when False, is clamped by planner/resolver on invalid
    stagings (OTS, B-roll, lipsync, non-rear), and never fires on arbitrary crowd prose.
    """
    from mvdirector.models import (
        Character,
        RetryOverride,
        SetDesign,
        ShotSpec,
        VisualBible,
        update_shot_spec,
    )
    from mvdirector.planning import planner
    from mvdirector.planning.resolver import ResolveContext, resolve_shot_intent

    # 1. ShotSpec validation + rolling-deploy omission when False + wholesale spec diff on clear.
    default_spec = ShotSpec(still_scene="Performer stands before a cheering audience.")
    assert default_spec.background_crowd_receding is False
    assert "background_crowd_receding" not in default_spec.model_dump(mode="json")

    opted_in_spec = ShotSpec(
        face_visibility=FaceVisibilityMode.REAR,
        background_crowd_receding=True,
        still_scene="Performer walks behind a receding crowd down the lane.",
    )
    assert opted_in_spec.model_dump(mode="json")["background_crowd_receding"] is True

    for bad_val in ("true", 1, None):
        with pytest.raises(ValidationError):
            ShotSpec.model_validate({"background_crowd_receding": bad_val})

    shot_for_diff = _make_shot("s050", shot_type=ShotType.PERFORMANCE)
    update_shot_spec(
        shot_for_diff,
        face_visibility=FaceVisibilityMode.REAR,
        background_crowd_receding=True,
        still_scene="Performer walks behind a receding crowd.",
    )
    before_clear = shot_for_diff.model_dump(mode="json")
    update_shot_spec(shot_for_diff, background_crowd_receding=False)
    after_clear = shot_for_diff.model_dump(mode="json")
    assert "background_crowd_receding" not in after_clear["spec"]
    diff = compute_shot_field_diff(before_clear, after_clear)
    assert "spec" in diff and "background_crowd_receding" not in diff["spec"]

    # 2. Renderer governed-tier emission under real budget pressure (lower-tier clauses dropped
    # while rear_crowd / rear_crowd_direction stay intact); zero emission when not opted in.
    receding = _rear_shot(
        "s057",
        "Traveler walks along the gravel lane toward the distant crowd ahead.",
        "Traveler walks steadily away down the lane toward the receding crowd.",
        framing=Framing.MEDIUM,
        set_name="Gravel Lane",
        background_crowd_receding=True,
    ).model_copy(
        update={
            "set_description": "Long rain-wet stone lane lined with weathered wooden fences.",
            "lighting_text": "Soft overcast dusk light reflecting across shallow puddles.",
            "style": "Cinematic live-action 35mm film grain with naturalistic color grading.",
            "palette": "Muted slate blue, charcoal, and warm amber lantern accents.",
            "atmosphere_cue": "Cool mist drifting slowly across damp cobblestones.",
        }
    )
    tight_dialect = PromptDialectSpec(still_word_budget=35, motion_word_budget=30)
    still_out, still_clamps = render_still_prompt_with_report(receding, dialect=tight_dialect)
    motion_out, motion_clamps = render_motion_prompt_with_report(receding, dialect=tight_dialect)
    assert "seen from behind, facing and moving away in the same direction" in still_out
    assert "nobody" not in still_out.lower()
    assert "seen from behind, moving away in the same direction" in motion_out
    assert any(c.constraint == "prompt_budget" and c.clamped_to == "dropped" for c in still_clamps)
    assert any(c.constraint == "prompt_budget" and c.clamped_to == "dropped" for c in motion_clamps)
    assert not any(
        c.constraint == "prompt_budget"
        and (c.axis.startswith("budget:rear_crowd") or "rear_crowd" in c.reason)
        for c in still_clamps
    )
    assert not any(
        c.constraint == "prompt_budget"
        and (c.axis.startswith("budget:rear_crowd") or "rear_crowd" in c.reason)
        for c in motion_clamps
    )

    # Arbitrary crowd prose without typed opt-in (concert, bar, confronting, lateral, etc.) NEVER
    # triggers emission, and direct ResolvedShotIntent calls with invalid staging still guard it.
    non_emitting = [
        _rear_shot(
            "s060",
            "Performer stands on stage seen from behind before a cheering audience.",
            "Performer raises arms before the roaring crowd.",
        ),
        _rear_shot(
            "s061",
            "Subject sits at the counter seen from behind while patrons and bartenders talk.",
        ),
        _rear_shot(
            "s062",
            "Performer walks behind the receding crowd moving away down the lane.",
            background_crowd_receding=False,
        ),
        _rear_shot(
            "s063",
            "Over-the-shoulder view past the performer toward a receding procession.",
            camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
            ots_shoulder="right",
            background_crowd_receding=True,
        ),
        _rear_shot(
            "s064",
            "Over-the-shoulder view past the performer toward a receding crowd.",
            camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
            background_crowd_receding=True,
        ),
        _rear_shot(
            "s065",
            "Distant receding crowd walking away down a gravel lane.",
            shot_type=ShotType.BROLL,
            background_crowd_receding=True,
        ),
        _rear_shot(
            "s066",
            "Performer walks behind a receding crowd.",
            shot_type=ShotType.LIPSYNC,
            background_crowd_receding=True,
        ),
        _rear_shot(
            "s067",
            "Performer stands facing the camera before a receding crowd.",
            face_visibility=FaceVisibilityMode.FRONTAL,
            background_crowd_receding=True,
        ),
    ]
    for case in non_emitting:
        assert "moving away in the same direction" not in render_still_prompt(case), case.shot_id
        assert "moving away in the same direction" not in render_motion_prompt(case), case.shot_id

    # 3. Composed planner (_apply_creative) -> ShotSpec -> resolve_shot_intent -> renderer path.
    bible = VisualBible(
        style="cinematic live-action",
        palette="cool dusk",
        settings=[SetDesign(name="Avenue", description="Wide rain-wet boulevard")],
    )
    char = Character(name="Avery", appearance="Dark coat")
    manifest = Manifest(
        title="generic_track",
        duration=60.0,
        fps=24,
        character=char,
        visual_bible=bible,
        shots=[],
    )

    # Valid non-OTS rear-view performance shot preserves opt-in end-to-end (incl. "true" coercion).
    valid_shot = _make_shot("s070", shot_type=ShotType.PERFORMANCE)
    valid_creative = planner.ShotCreative.model_validate(
        {
            "id": "s070",
            "type": "performance",
            "framing": "wide",
            "setting": "Avenue",
            "face_visibility": "rear",
            "background_crowd_receding": "true",
            "still_scene": "Performer walks behind commuters moving away down the avenue.",
            "motion_action": "Performer walks forward steadily behind the receding commuters.",
        }
    )
    planner._apply_creative(valid_shot, valid_creative, bible, lipsync_widest=Framing.MEDIUM_CLOSE)
    assert valid_shot.spec is not None
    assert valid_shot.spec.background_crowd_receding is True
    resolved_valid = resolve_shot_intent(manifest, valid_shot, context=ResolveContext())
    assert resolved_valid.background_crowd_receding is True
    assert not any(c.axis == "background_crowd_receding" for c in resolved_valid.clamps)
    assert "moving away in the same direction" in render_still_prompt(resolved_valid)
    assert "moving away in the same direction" in render_motion_prompt(resolved_valid)

    # RetryOverride changing face_visibility away from REAR deterministically clamps opt-in.
    valid_shot.still.retry_override = RetryOverride(face_visibility=FaceVisibilityMode.FRONTAL)
    resolved_overridden = resolve_shot_intent(
        manifest, valid_shot, context=ResolveContext(), kind=AssetKind.STILL
    )
    assert resolved_overridden.background_crowd_receding is False
    assert any(
        c.axis == "background_crowd_receding" and c.clamped_to == "false"
        for c in resolved_overridden.clamps
    )
    assert "moving away in the same direction" not in render_still_prompt(resolved_overridden)

    # Planner clamps invalid opt-ins (OTS, B-roll, non-rear, lipsync) before writing ShotSpec.
    invalid_planner_cases = [
        ("s071", ShotType.PERFORMANCE, "rear", "over_the_shoulder", "right"),
        ("s072", ShotType.BROLL, "none", "eye_level", ""),
        ("s073", ShotType.PERFORMANCE, "frontal", "eye_level", ""),
        ("s074", ShotType.LIPSYNC, "rear", "eye_level", ""),
    ]
    for sid, stype, fv, angle, ots in invalid_planner_cases:
        s = _make_shot(sid, shot_type=stype)
        c = planner.ShotCreative.model_validate(
            {
                "id": sid,
                "type": stype.value,
                "framing": "medium_close" if stype is ShotType.LIPSYNC else "wide",
                "setting": "Avenue",
                "face_visibility": fv,
                "camera_angle": angle,
                "ots_shoulder": ots,
                "background_crowd_receding": True,
                "still_scene": "Scene with commuters.",
                "motion_action": "Subtle motion.",
            }
        )
        planner._apply_creative(s, c, bible, lipsync_widest=Framing.MEDIUM_CLOSE)
        assert s.spec is not None and s.spec.background_crowd_receding is False, sid
        assert "background_crowd_receding" not in s.spec.model_dump(mode="json"), sid

    # Resolver also clamps manually persisted invalid ShotSpec flags with an explicit ClampRecord.
    manual_ots = _make_shot("s075", shot_type=ShotType.PERFORMANCE)
    manual_ots.ots_shoulder = "left"
    update_shot_spec(
        manual_ots,
        face_visibility=FaceVisibilityMode.REAR,
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        background_crowd_receding=True,
        still_scene="Over-the-shoulder view toward a receding crowd.",
    )
    resolved_ots = resolve_shot_intent(manifest, manual_ots, context=ResolveContext())
    assert resolved_ots.background_crowd_receding is False
    assert any(c.axis == "background_crowd_receding" for c in resolved_ots.clamps)
    assert "moving away in the same direction" not in render_still_prompt(resolved_ots)


def test_draft_grid_apply_to_shots_marks_video_reviewer_reset(tmp_path: Path) -> None:
    """Applying a user-requested draft_grid still resets existing video with supersede=True
    and reviewer_reset=True and clears still_restarts so clip regen is not cost-blocked.
    """
    from contextlib import contextmanager

    from mvdirector.comfy.client import ComfyClient
    from mvdirector.comfy.provider import StaticComfyProvider
    from mvdirector.generation import draft_grid
    from mvdirector.generation.runner import load_templates
    from tests.conftest import FakeComfy, write_workflows

    proj_dir = tmp_path / "draft_grid_reset_proj"
    project = mvd_api.open_project(mvd_api.init_project(proj_dir))
    wf_dir = proj_dir / "workflows"
    write_workflows(wf_dir, {"still": ".png"})
    project.config.comfy.workflows_dir = "workflows"
    project.config.comfy.workflows = {"still": "still.bindings.json"}

    shot = _make_shot("s003", shot_type=ShotType.BROLL, fallback_from=ShotType.LIPSYNC)
    shot.still_restarts = 2
    shot.still.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p1", path="s1.png")
    ]
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 1
    shot.still.reviewer_reset = True
    shot.video.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="v1", path="v1.mp4")
    ]
    shot.video.status = AssetStatus.PASSED
    shot.video.selected_attempt = 1
    manifest = Manifest(title="generic_track", duration=60.0, fps=24, shots=[shot])
    project.save_manifest(manifest)

    import io

    buf = io.BytesIO()
    Image.new("RGB", (1920, 720), color=(40, 50, 60)).save(buf, format="PNG")
    fake = FakeComfy(png=buf.getvalue())

    class _Provider(StaticComfyProvider):
        def lease(self, proj):  # type: ignore[override]
            @contextmanager
            def _cm():
                yield ComfyClient(
                    proj.config.comfy, transport=fake.transport(), sleep=lambda _: None
                )

            return _cm()

    templates = load_templates(project, ["still"])
    with _Provider().lease(project) as comfy:
        draft_grid.generate_section_sheet(
            project,
            manifest,
            comfy,
            templates,
            shot_ids=["s003"],
            layout="2x2",
            mode="stills",
            draft=True,
            apply_to_shots=True,
            gates=None,
        )

    updated = manifest.shot("s003")
    assert updated.still.status is AssetStatus.PASSED
    assert updated.still.reviewer_reset is False
    assert updated.still_restarts == 0
    assert updated.video.status is AssetStatus.PENDING
    assert updated.video.superseded_through == 1
    assert updated.video.reviewer_reset is True
    plan = AttemptPlan(number=2, strategy=RetryStrategy.INITIAL, seed=22)
    assert (
        ShotRunner._is_autonomous_qc_retry(updated, AssetKind.VIDEO, updated.video, plan) is False
    )

    # Also verify draft_grid resets still_restarts & video when video.selected_attempt is None
    # (e.g., after an autonomous still restart left video pending with prior attempts), and
    # review_policy.accept_still clears stale reviewer_reset=True on exhausted stills.
    shot_auto = _make_shot("s004", shot_type=ShotType.BROLL, fallback_from=ShotType.LIPSYNC)
    shot_auto.still_restarts = 1
    shot_auto.still.reviewer_reset = True
    shot_auto.video.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="v1", path="v1.mp4")
    ]
    shot_auto.video.status = AssetStatus.PENDING
    shot_auto.video.selected_attempt = None
    shot_auto.video.reviewer_reset = False
    manifest2 = Manifest(title="generic_track", duration=60.0, fps=24, shots=[shot_auto])
    project.save_manifest(manifest2)
    with _Provider().lease(project) as comfy:
        draft_grid.generate_section_sheet(
            project,
            manifest2,
            comfy,
            templates,
            shot_ids=["s004"],
            layout="2x2",
            mode="stills",
            draft=True,
            apply_to_shots=True,
            gates=None,
        )
    updated2 = manifest2.shot("s004")
    assert updated2.still.reviewer_reset is False
    assert updated2.still_restarts == 0
    assert updated2.video.superseded_through == 1
    assert updated2.video.reviewer_reset is True
    assert (
        ShotRunner._is_autonomous_qc_retry(updated2, AssetKind.VIDEO, updated2.video, plan) is False
    )

    # Exhausted still accepted or approved by reviewer clears stale still.reviewer_reset AND marks
    # a pending superseded video reviewer_reset=True so first video regen is not cost-blocked
    # (while subsequent autonomous QC retries stay capped).
    shot_exh = _make_shot("s005", shot_type=ShotType.BROLL, fallback_from=ShotType.LIPSYNC)
    shot_exh.still_restarts = 1
    shot_exh.still.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="s1", path="s1.png")
    ]
    shot_exh.still.status = AssetStatus.EXHAUSTED
    shot_exh.still.selected_attempt = 1
    shot_exh.still.reviewer_reset = True
    shot_exh.video.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="v1", path="v1.mp4")
    ]
    shot_exh.video.status = AssetStatus.PENDING
    shot_exh.video.superseded_through = 1
    shot_exh.video.strategy_reset_through = 1
    shot_exh.video.reviewer_reset = False
    manifest3 = Manifest(title="generic_track", duration=60.0, fps=24, shots=[shot_exh])
    review_policy.accept_still(manifest3, "s005")
    assert shot_exh.still.status is AssetStatus.PASSED
    assert shot_exh.still.reviewer_reset is False
    assert "reviewer_reset" not in shot_exh.still.model_dump(mode="json")
    assert shot_exh.video.reviewer_reset is True
    assert (
        ShotRunner._is_autonomous_qc_retry(shot_exh, AssetKind.VIDEO, shot_exh.video, plan) is False
    )
    # Subsequent autonomous QC retry after a non-error post-reset video attempt stays capped.
    shot_exh.video.attempts.append(
        Attempt(number=2, strategy=RetryStrategy.INITIAL, seed=2, prompt="v2", path="v2.mp4")
    )
    retry_plan = AttemptPlan(number=3, strategy=RetryStrategy.NEW_SEED, seed=33)
    assert (
        ShotRunner._is_autonomous_qc_retry(shot_exh, AssetKind.VIDEO, shot_exh.video, retry_plan)
        is True
    )

    # approve(..., stills_only=True) also unblocks a pending superseded video, while leaving
    # video.reviewer_reset=False when video already has no prior attempts or is settled.
    shot_exh2 = _make_shot("s005b", shot_type=ShotType.BROLL, fallback_from=ShotType.LIPSYNC)
    shot_exh2.still_restarts = 1
    shot_exh2.still.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="s1", path="s1.png")
    ]
    shot_exh2.still.status = AssetStatus.EXHAUSTED
    shot_exh2.still.selected_attempt = 1
    shot_exh2.still.reviewer_reset = True
    shot_exh2.video.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="v1", path="v1.mp4")
    ]
    shot_exh2.video.status = AssetStatus.PENDING
    shot_exh2.video.superseded_through = 1
    shot_exh2.video.strategy_reset_through = 1
    manifest3b = Manifest(title="generic_track", duration=60.0, fps=24, shots=[shot_exh2])
    review_policy.approve(manifest3b, "s005b", stills_only=True)
    assert shot_exh2.still.reviewer_reset is False
    assert shot_exh2.video.reviewer_reset is True
    assert (
        ShotRunner._is_autonomous_qc_retry(shot_exh2, AssetKind.VIDEO, shot_exh2.video, plan)
        is False
    )

    shot_fresh = _make_shot("s005c")
    shot_fresh.still.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="s1", path="s1.png")
    ]
    shot_fresh.still.status = AssetStatus.PASSED
    shot_fresh.still.selected_attempt = 1
    manifest3c = Manifest(title="generic_track", duration=60.0, fps=24, shots=[shot_fresh])
    # Rejecting a still when video has zero evaluated attempts (e.g. Mix stills-only or pre-video
    # stills editing) must NEVER leak reviewer_reset=True onto shot.video.
    review_policy.reject(manifest3c, "s005c", "warmer light", AssetKind.STILL, ProjectConfig())
    assert shot_fresh.still.reviewer_reset is True
    assert shot_fresh.video.reviewer_reset is False
    assert "reviewer_reset" not in shot_fresh.video.model_dump(mode="json")

    # Approving stills_only also self-heals any stale reviewer_reset=True on a zero-attempt video.
    shot_fresh.still.status = AssetStatus.PASSED
    shot_fresh.still.selected_attempt = 1
    shot_fresh.video.reviewer_reset = True
    review_policy.approve(manifest3c, "s005c", stills_only=True)
    assert shot_fresh.video.reviewer_reset is False
    assert "reviewer_reset" not in shot_fresh.video.model_dump(mode="json")

    # Terminal ShotRunner helpers (_keep_vision_passing_singing_take & _restore_prior_passing_still)
    # must also clear stale reviewer_reset so settled assets omit the key on disk.
    import threading

    from mvdirector.generation.runner import RunBudget
    from mvdirector.models import CheckResult, CheckStatus, QCReport

    runner = ShotRunner.__new__(ShotRunner)
    runner._manifest_lock = threading.RLock()
    runner._project = project
    runner._budget = RunBudget(10)
    runner._persist_manifest = lambda _sid: None  # type: ignore[method-assign]
    runner._emit = lambda _ev: None  # type: ignore[method-assign]

    ls_shot = _make_shot("s006", shot_type=ShotType.LIPSYNC)
    ls_shot.video.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="v1",
            path="assets/videos/s006_a01.mp4",
            qc=QCReport(
                passed=False,
                score=0.82,
                checks=[
                    CheckResult(name="vision_video", status=CheckStatus.PASSED, detail="ok"),
                    CheckResult(
                        name="lipsync", status=CheckStatus.FAILED, detail="drift", metrics={}
                    ),
                ],
            ),
        ),
        Attempt(number=2, strategy=RetryStrategy.NEW_SEED, seed=2, prompt="v2", error="timeout"),
    ]
    ls_shot.video.reviewer_reset = True
    assert runner._keep_vision_passing_singing_take(ls_shot, ls_shot.video) is True
    assert ls_shot.video.status is AssetStatus.EXHAUSTED
    assert ls_shot.video.reviewer_reset is False
    assert "reviewer_reset" not in ls_shot.video.model_dump(mode="json")

    prior_still_path = project.root / "assets" / "stills" / "s007_a01.png"
    prior_still_path.parent.mkdir(parents=True, exist_ok=True)
    prior_still_path.write_bytes(b"png")
    res_shot = _make_shot("s007")
    res_shot.still_restarts = 1
    res_shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p1",
            path="assets/stills/s007_a01.png",
            qc=QCReport(passed=True, score=0.95),
        ),
        Attempt(number=2, strategy=RetryStrategy.REPAIR_STILL, seed=2, prompt="p2", error="oom"),
    ]
    res_shot.still.status = AssetStatus.PENDING
    res_shot.still.reviewer_reset = True
    assert runner._restore_prior_passing_still(res_shot) is True
    assert res_shot.still.status is AssetStatus.PASSED
    assert res_shot.still.reviewer_reset is False
    assert "reviewer_reset" not in res_shot.still.model_dump(mode="json")


def test_regenerate_still_lock_free_rollback_composed_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Composed api.regenerate_still(hold_project_lock=False) rolls back prep + mid-run mutations
    (including reviewer_reset, prompt_override, retry_override, qc_retry_cost_usd) without
    clobbering concurrent sibling shot updates when runner.run aborts before recording an attempt.
    """
    from contextlib import contextmanager

    from mvdirector.comfy.client import ComfyClient
    from mvdirector.comfy.provider import StaticComfyProvider
    from mvdirector.models import RetryOverride
    from mvdirector.qc.factory import QualityGates
    from tests.conftest import FakeComfy, write_workflows

    proj_dir = tmp_path / "composed_rollback_proj"
    project = mvd_api.open_project(mvd_api.init_project(proj_dir))
    project.config.llm.enabled = False
    project.config.qc.vision_enabled = False
    project.config.qc.on_missing_dependency = "skip"
    monkeypatch.setattr(
        mvd_api,
        "build_quality_gates",
        lambda _cfg, _llm: QualityGates(image=None, video=None, face_analyzer=None),
    )
    wf_dir = proj_dir / "workflows"
    write_workflows(wf_dir, {"still": ".png"})
    project.config.comfy.workflows_dir = "workflows"
    project.config.comfy.workflows = {
        "still": "still.bindings.json",
        "t2i": "still.bindings.json",
    }

    s1 = _make_shot("s001", shot_type=ShotType.BROLL, fallback_from=ShotType.LIPSYNC)
    s1.still_restarts = 1
    s1.still.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p1", path="s1.png")
    ]
    s1.still.status = AssetStatus.PASSED
    s1.still.selected_attempt = 1
    s1.video.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="v1", path="v1.mp4")
    ]
    s1.video.status = AssetStatus.PASSED
    s1.video.selected_attempt = 1
    s1.review = Review(decision=ReviewDecision.APPROVED)

    s2 = _make_shot("s002")
    s2.still.status = AssetStatus.PENDING
    manifest = Manifest(title="generic_track", duration=60.0, fps=24, shots=[s1, s2])
    project.save_manifest(manifest)

    fake = FakeComfy()

    class _Provider(StaticComfyProvider):
        def lease(self, proj):  # type: ignore[override]
            @contextmanager
            def _cm():
                yield ComfyClient(
                    proj.config.comfy, transport=fake.transport(), sleep=lambda _: None
                )

            return _cm()

    def _failing_run(self: ShotRunner, kinds: list[AssetKind], shot_ids: list[str] | None = None):
        assert kinds == [AssetKind.STILL] and shot_ids == ["s001"]
        # Confirm prep persisted reviewer_reset=True to disk before runner started.
        prep_disk = project.load_manifest().shot("s001")
        assert prep_disk.still.reviewer_reset is True
        assert prep_disk.video.reviewer_reset is True

        # Simulate a concurrent worker updating sibling shot s002 on disk.
        project.merge_shot_updates({"s002": {"still_restarts": 2}}, push_assets=False)

        # Simulate runner mutating & persisting overrides and QC spend before crashing with 0 new
        # attempts recorded.
        cur = self._manifest.shot("s001")
        cur.still.prompt_override = "mid-run override"
        cur.still.retry_override = RetryOverride(framing=Framing.WIDE)
        cur.qc_retry_cost_usd = 0.04
        self._persist_manifest("s001")
        raise RuntimeError("injected runner failure")

    monkeypatch.setattr(ShotRunner, "run", _failing_run)

    with pytest.raises(RuntimeError, match="injected runner failure"):
        mvd_api.regenerate_still(
            project,
            "s001",
            strategy="recreate",
            instruction="brighter sky",
            hold_project_lock=False,
            comfy_provider=_Provider(),
        )

    reloaded = project.load_manifest()
    restored = reloaded.shot("s001")
    assert restored.still.status is AssetStatus.PASSED
    assert restored.still.selected_attempt == 1
    assert restored.still.reviewer_reset is False
    assert restored.still.prompt_override is None
    assert restored.still.retry_override is None
    assert restored.video.status is AssetStatus.PASSED
    assert restored.video.selected_attempt == 1
    assert restored.video.reviewer_reset is False
    assert restored.still_restarts == 1
    assert restored.qc_retry_cost_usd == 0.0
    assert restored.review.decision is ReviewDecision.APPROVED
    assert "reviewer_reset" not in restored.still.model_dump(mode="json")
    assert "reviewer_reset" not in restored.video.model_dump(mode="json")
    assert "retry_override" not in restored.still.model_dump(mode="json")
    # Concurrent sibling update survived lock-free rollback.
    assert reloaded.shot("s002").still_restarts == 2
