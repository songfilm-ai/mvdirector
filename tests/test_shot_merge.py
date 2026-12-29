# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit and project-roundtrip tests for model-agnostic shot delete/merge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mvdirector import api
from mvdirector.config import ProjectConfig
from mvdirector.models import (
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    ContinuityMode,
    DraftGridSheet,
    Framing,
    Manifest,
    MixChapter,
    ProjectMode,
    QCReport,
    RetryStrategy,
    Review,
    ReviewDecision,
    Shot,
    ShotType,
    TimeSpan,
    VisualBible,
    VocalDynamics,
)
from mvdirector.shot_edit import (
    DEFAULT_MAX_MERGED_SHOT_SECONDS,
    DEFAULT_VIDEO_ATTEMPT_BUDGET,
    ShotMergeError,
    merge_or_delete_shot_in_manifest,
    merge_or_delete_shot_in_manifest_dict,
    resolve_max_merged_shot_seconds,
)


def _approved_asset(path: str, *, attempt_num: int = 1, upscaled: str | None = None) -> AssetState:
    return AssetState(
        status=AssetStatus.PASSED,
        attempts=[
            Attempt(
                number=attempt_num,
                strategy=RetryStrategy.INITIAL,
                seed=10 + attempt_num,
                prompt="prompt",
                path=path,
                qc=QCReport(passed=True, score=0.92),
            )
        ],
        attempts_allowed=3,
        selected_attempt=attempt_num,
        reviewer_approved=True,
        reviewer_approved_attempt=attempt_num,
        reviewer_approved_shot_type=ShotType.PERFORMANCE,
        upscaled_path=upscaled,
        upscaled_from_attempt=attempt_num if upscaled else None,
    )


def _make_shot(
    shot_id: str,
    index: int,
    start: float,
    end: float,
    **kwargs: Any,
) -> Shot:
    return Shot(
        id=shot_id,
        index=index,
        start=start,
        end=end,
        num_frames=max(1, round((end - start) * 24)),
        type=kwargs.pop("type", ShotType.PERFORMANCE),
        framing=kwargs.pop("framing", Framing.MEDIUM),
        section=kwargs.pop("section", "Verse 1"),
        setting=kwargs.pop("setting", "Main Stage"),
        lyrics=kwargs.pop("lyrics", ""),
        audio_slice=kwargs.pop(
            "audio_slice",
            AudioSlice(
                path=f"assets/audio_slices/{shot_id}.wav",
                start=start,
                end=end,
                head_handle=0.25,
            ),
        ),
        still_prompt=kwargs.pop("still_prompt", f"Still for {shot_id}"),
        motion_prompt=kwargs.pop("motion_prompt", f"Motion for {shot_id}"),
        still=kwargs.pop("still", _approved_asset(f"assets/stills/{shot_id}_1.png")),
        video=kwargs.pop(
            "video",
            _approved_asset(
                f"assets/videos/{shot_id}_1.mp4",
                upscaled=f"assets/upscaled/{shot_id}_1.mp4",
            ),
        ),
        review=kwargs.pop("review", Review(decision=ReviewDecision.APPROVED)),
        **kwargs,
    )


def _make_manifest(shots: list[Shot], **kwargs: Any) -> Manifest:
    duration = shots[-1].end if shots else 0.0
    return Manifest(
        title="Test Song",
        duration=duration,
        fps=24,
        visual_bible=VisualBible(concept="Atmospheric concert visual"),
        shots=shots,
        **kwargs,
    )


def test_merge_middle_shot_into_prev_preserves_continuity_and_still() -> None:
    s1 = _make_shot(
        "s001",
        0,
        0.0,
        3.0,
        lyrics="line one",
        transition_in="dip_black",
        end_frame_path="refs/s001_end.png",
        requires_first_last_frame=True,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s001.wav",
            start=0.0,
            end=3.0,
            head_handle=0.25,
            mute_spans=[TimeSpan(start=0.5, end=1.0)],
        ),
    )
    s2 = _make_shot(
        "s002",
        1,
        3.0,
        6.0,
        type=ShotType.BROLL,
        lyrics="line two",
        audio_slice=AudioSlice(
            path="assets/audio_slices/s002.wav",
            start=3.0,
            end=6.0,
            head_handle=0.25,
            mute_spans=[TimeSpan(start=3.5, end=4.0)],
        ),
    )
    s3 = _make_shot(
        "s003",
        2,
        6.0,
        9.0,
        continuity=ContinuityMode.CONTINUE,
        tail_cutaway_source_shot_id="s002",
    )
    s4 = _make_shot("s004", 3, 9.0, 12.0)
    manifest = _make_manifest(
        [s1, s2, s3, s4],
        chapters=[
            MixChapter(
                id="ch1",
                index=0,
                start=0.0,
                end=12.0,
                title="Opening",
                bpm=120.0,
                shot_ids=["s001", "s002", "s003", "s004"],
            )
        ],
        draft_grids=[
            DraftGridSheet(
                id="grid1",
                sheet_path="assets/grids/grid1.png",
                shot_ids=["s001", "s002", "s003"],
                panel_paths={
                    "s001": "assets/grids/p1.png",
                    "s002": "assets/grids/p2.png",
                    "s003": "assets/grids/p3.png",
                },
            )
        ],
    )

    updated, result = merge_or_delete_shot_in_manifest(
        manifest,
        "s002",
        merge_into="prev",
        video_attempt_budget=3,
    )

    # Original manifest untouched (pure copy semantics).
    assert [s.id for s in manifest.shots] == ["s001", "s002", "s003", "s004"]

    assert result.deleted_shot_id == "s002"
    assert result.merged_into_shot_id == "s001"
    assert result.merge_into == "prev"
    assert (result.new_start, result.new_end, result.new_duration) == (0.0, 6.0, 6.0)
    assert result.remaining_shot_count == 3
    assert result.video_invalidated_shot_id == "s001"

    assert [s.id for s in updated.shots] == ["s001", "s003", "s004"]
    assert [s.index for s in updated.shots] == [0, 1, 2]
    # Zero gaps or overlaps.
    for prev_s, next_s in zip(updated.shots, updated.shots[1:], strict=False):
        assert prev_s.end == next_s.start

    merged = updated.shots[0]
    assert (merged.start, merged.end, merged.num_frames) == (0.0, 6.0, 144)
    assert merged.audio_slice.start == 0.0 and merged.audio_slice.end == 6.0
    assert merged.audio_slice.head_handle == 0.0
    assert [(sp.start, sp.end) for sp in merged.audio_slice.mute_spans] == [(0.5, 1.0), (3.5, 4.0)]
    assert merged.lyrics == "line one / line two"
    assert merged.transition_in == "dip_black"  # untouched opening transition preserved
    assert merged.end_frame_path is None
    assert merged.requires_first_last_frame is False

    # Affected neighbor keeps its approved still; ONLY its video is superseded and reset.
    assert merged.still.status is AssetStatus.PASSED
    assert merged.still.reviewer_approved is True
    assert merged.still.selected_attempt == 1
    assert merged.video.status is AssetStatus.PENDING
    assert merged.video.selected_attempt is None
    assert merged.video.reviewer_approved is False
    assert merged.video.superseded_through == 1
    assert merged.video.upscaled_path is None
    assert len(merged.video.attempts) == 1
    assert merged.review.decision is None

    # Following shot breaks dangling continuity & cutaway reference without losing its media.
    following = updated.shots[1]
    assert following.continuity is ContinuityMode.CUT
    assert following.tail_cutaway_source_shot_id is None
    assert following.still.status is AssetStatus.PASSED
    assert following.still.reviewer_approved is True
    assert following.video.status is AssetStatus.PASSED
    assert following.video.reviewer_approved is True
    assert following.video.upscaled_path == "assets/upscaled/s003_1.mp4"

    # Completely untouched shot stays intact.
    untouched = updated.shots[2]
    assert untouched.still.status is AssetStatus.PASSED
    assert untouched.video.status is AssetStatus.PASSED
    assert untouched.video.reviewer_approved is True

    # Chapters and draft grids drop the deleted shot id.
    assert updated.chapters[0].shot_ids == ["s001", "s003", "s004"]
    assert updated.draft_grids[0].shot_ids == ["s001", "s003"]
    assert "s002" not in updated.draft_grids[0].panel_paths


def test_merge_first_shot_defaults_to_next_and_clears_opening_continuity() -> None:
    s1 = _make_shot("s001", 0, 0.0, 2.5, lyrics="intro phrase")
    s2 = _make_shot(
        "s002",
        1,
        2.5,
        6.0,
        lyrics="verse opens",
        continuity=ContinuityMode.CONTINUE,
        transition_in="blend",
        tail_cutaway_at_seconds=2.0,
        tail_cutaway_source_shot_id="s003",
    )
    s3 = _make_shot("s003", 2, 6.0, 10.0)
    manifest = _make_manifest([s1, s2, s3])

    updated, result = merge_or_delete_shot_in_manifest(manifest, "s001")
    assert result.merge_into == "next"
    assert result.merged_into_shot_id == "s002"
    assert (result.new_start, result.new_end, result.new_duration) == (0.0, 6.0, 6.0)
    assert [s.id for s in updated.shots] == ["s002", "s003"]

    first = updated.shots[0]
    assert first.index == 0
    assert (first.start, first.end) == (0.0, 6.0)
    assert first.lyrics == "intro phrase / verse opens"
    assert first.continuity is ContinuityMode.CUT
    assert first.transition_in is None
    assert first.tail_cutaway_at_seconds is None
    assert first.tail_cutaway_source_shot_id is None
    assert first.still.reviewer_approved is True
    assert first.video.status is AssetStatus.PENDING
    assert first.video.superseded_through == 1

    # s003 is untouched.
    assert updated.shots[1].video.status is AssetStatus.PASSED
    assert updated.shots[1].video.reviewer_approved is True


def test_merge_last_shot_defaults_to_prev_and_rejects_next() -> None:
    manifest = _make_manifest(
        [
            _make_shot("s001", 0, 0.0, 4.0),
            _make_shot("s002", 1, 4.0, 7.5),
            _make_shot("s003", 2, 7.5, 10.0),
        ]
    )
    with pytest.raises(ShotMergeError) as exc:
        merge_or_delete_shot_in_manifest(manifest, "s003", merge_into="next")
    assert exc.value.status == 400

    updated, result = merge_or_delete_shot_in_manifest(manifest, "s003")
    assert result.merge_into == "prev"
    assert result.merged_into_shot_id == "s002"
    assert (result.new_start, result.new_end) == (4.0, 10.0)
    assert [s.id for s in updated.shots] == ["s001", "s002"]
    assert updated.shots[0].video.status is AssetStatus.PASSED
    assert updated.shots[1].video.status is AssetStatus.PENDING


def test_merge_boundary_and_validation_refusals() -> None:
    single = _make_manifest([_make_shot("s001", 0, 0.0, 4.0)])
    with pytest.raises(ShotMergeError) as exc_single:
        merge_or_delete_shot_in_manifest(single, "s001")
    assert exc_single.value.status == 400

    pair = _make_manifest(
        [
            _make_shot("s001", 0, 0.0, 7.0),
            _make_shot("s002", 1, 7.0, 14.0),
        ]
    )
    # Rejects "prev" on shot 0.
    with pytest.raises(ShotMergeError) as exc_first:
        merge_or_delete_shot_in_manifest(pair, "s001", merge_into="prev")
    assert exc_first.value.status == 400

    # Rejects exceeding max_shot_seconds (14.0 > 12.0).
    with pytest.raises(ShotMergeError) as exc_max:
        merge_or_delete_shot_in_manifest(pair, "s002", merge_into="prev", max_shot_seconds=12.0)
    assert exc_max.value.status == 400
    assert "exceeding" in str(exc_max.value).lower()

    # Rejects below min_shot_seconds.
    tiny = _make_manifest(
        [
            _make_shot("s001", 0, 0.0, 0.2),
            _make_shot("s002", 1, 0.2, 0.4),
        ]
    )
    with pytest.raises(ShotMergeError) as exc_min:
        merge_or_delete_shot_in_manifest(tiny, "s002", min_shot_seconds=0.5)
    assert exc_min.value.status == 400

    # Rejects unknown shot (404), invalid shot_id (400), invalid merge_into (400).
    with pytest.raises(ShotMergeError) as exc_missing:
        merge_or_delete_shot_in_manifest(pair, "s999")
    assert exc_missing.value.status == 404

    with pytest.raises(ShotMergeError) as exc_bad_id:
        merge_or_delete_shot_in_manifest(pair, "../etc/passwd")
    assert exc_bad_id.value.status == 400

    with pytest.raises(ShotMergeError) as exc_dir:
        merge_or_delete_shot_in_manifest(pair, "s002", merge_into="sideways")  # type: ignore[arg-type]
    assert exc_dir.value.status == 400

    with pytest.raises(ShotMergeError):
        merge_or_delete_shot_in_manifest(pair, "s002", max_shot_seconds=float("nan"))

    with pytest.raises(ShotMergeError):
        merge_or_delete_shot_in_manifest(pair, "s002", max_shot_seconds=True)  # type: ignore[arg-type]


def test_merge_dict_helper_strips_legacy_continue_from_and_is_atomic_on_error() -> None:
    manifest = _make_manifest(
        [
            _make_shot("s001", 0, 0.0, 4.0),
            _make_shot("s002", 1, 4.0, 8.0),
            _make_shot("s003", 2, 8.0, 12.0),
        ]
    )
    data = manifest.model_dump(mode="json")
    data["shots"][2]["continue_from"] = "s002"

    # Failing merge leaves manifest_data unmodified.
    snapshot = str(data)
    with pytest.raises(ShotMergeError):
        merge_or_delete_shot_in_manifest_dict(data, "s002", max_shot_seconds=5.0)
    assert str(data) == snapshot

    result = merge_or_delete_shot_in_manifest_dict(data, "s002", merge_into="prev")
    assert result.merged_into_shot_id == "s001"
    assert [s["id"] for s in data["shots"]] == ["s001", "s003"]
    assert "continue_from" not in data["shots"][1]
    Manifest.model_validate(data)


def test_resolve_max_merged_shot_seconds_honors_config_and_mix_mode() -> None:
    assert resolve_max_merged_shot_seconds(None) == DEFAULT_MAX_MERGED_SHOT_SECONDS
    cfg = ProjectConfig()
    cfg.video.max_clip_seconds = 4.0
    assert resolve_max_merged_shot_seconds(cfg) == DEFAULT_MAX_MERGED_SHOT_SECONDS

    cfg.video.max_clip_seconds = 16.0
    assert resolve_max_merged_shot_seconds(cfg) == 16.0

    mix_cfg = ProjectConfig(mode=ProjectMode.MIX)
    mix_cfg.video.max_clip_seconds = 8.0
    mix_cfg.mix.clip_seconds = 18.0
    assert resolve_max_merged_shot_seconds(mix_cfg) == 18.0

    assert resolve_max_merged_shot_seconds(cfg, max_shot_seconds=9.5) == 9.5


def test_api_merge_or_delete_shot_roundtrip(tmp_path: Path) -> None:
    proj_dir = tmp_path / "demo_proj"
    api.init_project(proj_dir)
    project = api.open_project(proj_dir)
    manifest = _make_manifest(
        [
            _make_shot("s001", 0, 0.0, 3.5),
            _make_shot("s002", 1, 3.5, 6.5),
            _make_shot("s003", 2, 6.5, 10.0),
        ]
    )
    project.state.save_manifest(manifest)

    updated, result = api.merge_or_delete_shot(proj_dir, "s002", merge_into="next")
    assert result.deleted_shot_id == "s002"
    assert result.merged_into_shot_id == "s003"
    assert [s.id for s in updated.shots] == ["s001", "s003"]

    reloaded = api.open_project(proj_dir).load_manifest()
    assert [s.id for s in reloaded.shots] == ["s001", "s003"]
    assert (reloaded.shots[1].start, reloaded.shots[1].end) == (3.5, 10.0)
    assert reloaded.shots[1].audio_slice.start == 3.25
    assert reloaded.shots[1].audio_slice.end == 10.0
    assert reloaded.shots[1].audio_slice.head_handle == 0.25
    assert (reloaded.shots[1].num_frames - project.config.video.frame_offset) % (
        project.config.video.frame_multiple
    ) == 0
    assert reloaded.shots[1].video.attempts_allowed > len(reloaded.shots[1].video.attempts)
    assert reloaded.shots[1].still.reviewer_approved is True
    assert reloaded.shots[1].video.status is AssetStatus.PENDING
    assert reloaded.shots[0].video.status is AssetStatus.PASSED


def test_default_video_attempt_budget_preserves_renderable_attempts() -> None:
    # Stage 2 (no prior video attempts): omitting video_attempt_budget preserves cycle budget.
    s1_stage2 = _make_shot(
        "s001",
        0,
        0.0,
        3.0,
        video=AssetState(status=AssetStatus.PENDING, attempts_allowed=3),
    )
    s2_stage2 = _make_shot(
        "s002",
        1,
        3.0,
        6.0,
        video=AssetState(status=AssetStatus.PENDING, attempts_allowed=3),
    )
    updated_s2, _ = merge_or_delete_shot_in_manifest(_make_manifest([s1_stage2, s2_stage2]), "s002")
    assert updated_s2.shots[0].video.attempts_allowed == 3

    # Stage 3 (1 prior video attempt): default budget grants fresh attempts above len(attempts).
    s1_stage3 = _make_shot("s001", 0, 0.0, 3.0)
    s2_stage3 = _make_shot("s002", 1, 3.0, 6.0)
    data = _make_manifest([s1_stage3, s2_stage3]).model_dump(mode="json")
    merge_or_delete_shot_in_manifest_dict(data, "s002", merge_into="prev")
    assert data["shots"][0]["video"]["attempts_allowed"] == 4
    assert data["shots"][0]["video"]["superseded_through"] == 1

    # Synthetic manifest with attempts_allowed=0 falls back to DEFAULT_VIDEO_ATTEMPT_BUDGET.
    s1_zero = _make_shot("s001", 0, 0.0, 3.0, video=AssetState())
    s2_zero = _make_shot("s002", 1, 3.0, 6.0, video=AssetState())
    updated_zero, _ = merge_or_delete_shot_in_manifest(_make_manifest([s1_zero, s2_zero]), "s002")
    assert updated_zero.shots[0].video.attempts_allowed == DEFAULT_VIDEO_ATTEMPT_BUDGET

    # Explicit non-positive or boolean budget is rejected.
    with pytest.raises(ShotMergeError) as exc_zero:
        merge_or_delete_shot_in_manifest(
            _make_manifest([s1_stage3, s2_stage3]), "s002", video_attempt_budget=0
        )
    assert exc_zero.value.status == 400
    with pytest.raises(ShotMergeError):
        merge_or_delete_shot_in_manifest(
            _make_manifest([s1_stage3, s2_stage3]),
            "s002",
            video_attempt_budget=True,  # type: ignore[arg-type]
        )


def test_prev_merge_clears_stale_tail_cutaway_and_isolates_inner_handle_mutes() -> None:
    s1 = _make_shot(
        "s001",
        0,
        0.0,
        4.0,
        type=ShotType.LIPSYNC,
        tail_cutaway_at_seconds=3.2,
        tail_cutaway_source_shot_id="s003",
        coverage_group="cov_verse",
        coverage_cut_times=[2.0],
        audio_slice=AudioSlice(
            path="assets/audio_slices/s001.wav",
            start=0.0,
            end=4.25,
            head_handle=0.0,
            mute_spans=[
                TimeSpan(start=0.4, end=0.8),
                # Old tail-handle mute silencing s002's singer beyond s001.end.
                TimeSpan(start=4.0, end=4.25),
            ],
        ),
    )
    s2 = _make_shot(
        "s002",
        1,
        4.0,
        7.0,
        type=ShotType.LIPSYNC,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s002.wav",
            start=3.75,
            end=7.0,
            head_handle=0.25,
            mute_spans=[
                # Old head-handle mute silencing s001's singer before s002.start.
                TimeSpan(start=3.75, end=4.0),
                TimeSpan(start=5.5, end=6.0),
                # Sub-millisecond span that collapses to 0 length after rounding.
                TimeSpan(start=6.5, end=6.50001),
            ],
        ),
    )
    s3 = _make_shot("s003", 2, 7.0, 10.0, type=ShotType.BROLL)
    updated, _ = merge_or_delete_shot_in_manifest(
        _make_manifest([s1, s2, s3]),
        "s002",
        merge_into="prev",
    )
    merged = updated.shots[0]
    assert merged.tail_cutaway_at_seconds is None
    assert merged.tail_cutaway_source_shot_id is None
    assert merged.coverage_group is None
    assert merged.coverage_cut_times == []
    # Inner handle mutes (3.75..4.0 and 4.0..4.25) must not bleed across the merged cut.
    assert [(sp.start, sp.end) for sp in merged.audio_slice.mute_spans] == [(0.4, 0.8), (5.5, 6.0)]


def test_next_merge_clears_stale_vocal_pre_onset_and_rejects_overlapping_pairs() -> None:
    s1 = _make_shot("s001", 0, 0.0, 3.0)
    s2 = _make_shot(
        "s002",
        1,
        3.0,
        6.0,
        vocal_dynamics=VocalDynamics(pre_onset_silence_seconds=0.8),
        coverage_group="cov_chorus",
    )
    updated, _ = merge_or_delete_shot_in_manifest(_make_manifest([s1, s2]), "s001")
    assert updated.shots[0].vocal_dynamics is not None
    assert updated.shots[0].vocal_dynamics.pre_onset_silence_seconds is None
    assert updated.shots[0].coverage_group is None

    # Overlapping adjacent pair must be rejected instead of silently coalescing or shrinking.
    overlap_manifest = _make_manifest(
        [
            _make_shot("s001", 0, 0.0, 5.0),
            _make_shot("s002", 1, 3.0, 8.0),
        ]
    )
    with pytest.raises(ShotMergeError) as exc_ov:
        merge_or_delete_shot_in_manifest(overlap_manifest, "s002", merge_into="prev")
    assert exc_ov.value.status == 400
    assert "overlap" in str(exc_ov.value).lower()

    nested_manifest = _make_manifest(
        [
            _make_shot("s001", 0, 0.0, 4.0),
            _make_shot("s002", 1, 1.0, 3.0),
            _make_shot("s003", 2, 4.0, 8.0),
        ]
    )
    with pytest.raises(ShotMergeError) as exc_nested:
        merge_or_delete_shot_in_manifest(nested_manifest, "s002", merge_into="prev")
    assert exc_nested.value.status == 400
