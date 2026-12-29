# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Model-agnostic shot timeline editing primitives (delete / merge into neighbor)."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ValidationError

from mvdirector.errors import MVDError
from mvdirector.models import (
    ContinuityMode,
    Manifest,
    ProjectMode,
    Review,
    ReviewDecision,
    TimeSpan,
    utc_now,
    validate_safe_id,
)

if TYPE_CHECKING:
    from mvdirector.config import ProjectConfig

MergeDirection = Literal["prev", "next"]

DEFAULT_MIN_MERGED_SHOT_SECONDS = 0.5
DEFAULT_MAX_MERGED_SHOT_SECONDS = 12.0
_BOUNDARY_EPSILON_SECONDS = 1e-3
_DURATION_EPSILON_SECONDS = 1e-6


class ShotMergeError(MVDError):
    """Raised when a shot delete/merge cannot be applied safely.

    ``status`` provides a suggested HTTP status code (400 for invalid bounds/direction,
    404 when the requested shot does not exist).
    """

    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class ShotMergeResult:
    """Summary returned after removing a shot and folding its span into an adjacent shot."""

    deleted_shot_id: str
    merged_into_shot_id: str
    merge_into: MergeDirection
    new_start: float
    new_end: float
    new_duration: float
    remaining_shot_count: int
    video_invalidated_shot_id: str


def _parse_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ShotMergeError(f"{label} must be a finite number.")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ShotMergeError(f"{label} must be a finite number.")
    return parsed


def _parse_nonneg_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ShotMergeError(f"{label} must be a non-negative integer.")
    return value


def resolve_max_merged_shot_seconds(
    config: ProjectConfig | None = None,
    *,
    max_shot_seconds: float | None = None,
) -> float:
    """Resolve the upper duration guard for a merged shot.

    Explicit callers win; otherwise honors ``DEFAULT_MAX_MERGED_SHOT_SECONDS`` raised to the
    project's configured clip ceiling so projects with longer clip ceilings are not overly
    constrained while shorter pacing presets still allow merging two adjacent shots.
    """
    if max_shot_seconds is not None:
        cap = _parse_finite_float(max_shot_seconds, "max_shot_seconds")
        if cap <= 0.0:
            raise ShotMergeError("max_shot_seconds must be positive.")
        return cap
    cap = DEFAULT_MAX_MERGED_SHOT_SECONDS
    if config is not None:
        video_max = getattr(getattr(config, "video", None), "max_clip_seconds", None)
        if (
            not isinstance(video_max, bool)
            and isinstance(video_max, (int, float))
            and math.isfinite(video_max)
            and video_max > 0.0
        ):
            cap = max(cap, float(video_max))
        if getattr(config, "mode", None) is ProjectMode.MIX:
            mix_max = getattr(getattr(config, "mix", None), "clip_seconds", None)
            if (
                not isinstance(mix_max, bool)
                and isinstance(mix_max, (int, float))
                and math.isfinite(mix_max)
                and mix_max > 0.0
            ):
                cap = max(cap, float(mix_max))
    return cap


def _merge_mute_spans(
    first: Sequence[TimeSpan],
    second: Sequence[TimeSpan],
    start: float,
    end: float,
) -> list[TimeSpan]:
    clipped: list[tuple[float, float]] = []
    for span in (*first, *second):
        cs = max(start, float(span.start))
        ce = min(end, float(span.end))
        if math.isfinite(cs) and math.isfinite(ce) and ce > cs:
            clipped.append((round(cs, 4), round(ce, 4)))
    if not clipped:
        return []
    clipped.sort()
    merged: list[tuple[float, float]] = [clipped[0]]
    for cs, ce in clipped[1:]:
        prev_s, prev_e = merged[-1]
        if cs <= prev_e + _DURATION_EPSILON_SECONDS:
            merged[-1] = (prev_s, max(prev_e, ce))
        else:
            merged.append((cs, ce))
    return [TimeSpan(start=s, end=e) for s, e in merged]


def _fold_lyrics(first: str, second: str) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for raw in (first, second):
        cleaned = " ".join(str(raw or "").split())
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        parts.append(cleaned)
    return " / ".join(parts)


def merge_or_delete_shot_in_manifest(
    manifest: Manifest,
    shot_id: str,
    *,
    merge_into: MergeDirection | None = None,
    min_shot_seconds: float = DEFAULT_MIN_MERGED_SHOT_SECONDS,
    max_shot_seconds: float = DEFAULT_MAX_MERGED_SHOT_SECONDS,
    video_attempt_budget: int | Callable[[float], int] = 0,
) -> tuple[Manifest, ShotMergeResult]:
    """Remove ``shot_id`` and fold its duration into its chosen neighbor.

    Guarantees continuous timeline coverage with zero gaps or overlaps, preserves every
    untouched shot and the affected neighbor's approved still, invalidates and supersedes
    only the affected neighbor's video clip, cleans up dangling continuity/cutaway/chapter/
    draft-grid references to the deleted shot, and validates the resulting ``Manifest``.

    Never mutates ``manifest`` in place; returns ``(validated_manifest, result)``.
    """
    if not isinstance(shot_id, str) or not shot_id.strip():
        raise ShotMergeError("shot_id must be a non-empty string.", status=400)
    try:
        clean_shot_id = validate_safe_id(shot_id, "shot_id")
    except ValueError as exc:
        raise ShotMergeError(str(exc), status=400) from exc

    min_dur = _parse_finite_float(min_shot_seconds, "min_shot_seconds")
    max_dur = _parse_finite_float(max_shot_seconds, "max_shot_seconds")
    if min_dur <= 0.0:
        raise ShotMergeError("min_shot_seconds must be positive.", status=400)
    if max_dur < min_dur:
        raise ShotMergeError("max_shot_seconds must be >= min_shot_seconds.", status=400)

    if not manifest.shots:
        raise ShotMergeError("Manifest contains no shots.", status=400)

    pos = next((idx for idx, s in enumerate(manifest.shots) if s.id == clean_shot_id), None)
    if pos is None:
        raise ShotMergeError(f"Unknown shot id '{clean_shot_id}'.", status=404)

    if len(manifest.shots) <= 1:
        raise ShotMergeError(
            "Cannot delete the only remaining shot in the project.",
            status=400,
        )

    if merge_into is None:
        direction: MergeDirection = "prev" if pos > 0 else "next"
    elif merge_into in ("prev", "next"):
        direction = merge_into
    else:
        raise ShotMergeError(
            f"Invalid merge_into {merge_into!r}; expected 'prev' or 'next'.",
            status=400,
        )

    if direction == "prev" and pos == 0:
        raise ShotMergeError(
            "Cannot merge the first shot into a preceding shot; choose 'next' instead.",
            status=400,
        )
    if direction == "next" and pos == len(manifest.shots) - 1:
        raise ShotMergeError(
            "Cannot merge the last shot into a following shot; choose 'prev' instead.",
            status=400,
        )

    neighbor_idx = pos - 1 if direction == "prev" else pos + 1
    orig_target = manifest.shots[pos]
    orig_neighbor = manifest.shots[neighbor_idx]

    raw_start = orig_neighbor.start if direction == "prev" else orig_target.start
    raw_end = orig_target.end if direction == "prev" else orig_neighbor.end
    new_start = _parse_finite_float(raw_start, "merged start")
    new_end = _parse_finite_float(raw_end, "merged end")
    if new_start < 0.0 or new_end <= new_start:
        raise ShotMergeError(
            f"Merged time span [{new_start:.4f}s, {new_end:.4f}s] is invalid.",
            status=400,
        )

    left_bound_idx = neighbor_idx - 1 if direction == "prev" else pos - 1
    right_bound_idx = pos + 1 if direction == "prev" else neighbor_idx + 1
    if (
        left_bound_idx >= 0
        and new_start < manifest.shots[left_bound_idx].end - _BOUNDARY_EPSILON_SECONDS
    ):
        raise ShotMergeError(
            f"Merged shot '{orig_neighbor.id}' start ({new_start:.2f}s) would overlap "
            f"preceding shot '{manifest.shots[left_bound_idx].id}'.",
            status=400,
        )
    if (
        right_bound_idx < len(manifest.shots)
        and new_end > manifest.shots[right_bound_idx].start + _BOUNDARY_EPSILON_SECONDS
    ):
        raise ShotMergeError(
            f"Merged shot '{orig_neighbor.id}' end ({new_end:.2f}s) would overlap "
            f"following shot '{manifest.shots[right_bound_idx].id}'.",
            status=400,
        )

    r_start = round(new_start, 4)
    r_end = round(new_end, 4)
    new_duration = round(r_end - r_start, 4)
    if new_duration < min_dur - _DURATION_EPSILON_SECONDS:
        raise ShotMergeError(
            f"Merged shot '{orig_neighbor.id}' duration ({new_duration:.2f}s) is below the "
            f"minimum allowed shot duration ({min_dur:.2f}s).",
            status=400,
        )
    if new_duration > max_dur + _DURATION_EPSILON_SECONDS:
        raise ShotMergeError(
            f"Merged shot '{orig_neighbor.id}' would be {new_duration:.2f}s long, exceeding "
            f"the maximum allowed shot duration ({max_dur:.1f}s).",
            status=400,
        )

    raw_budget = (
        video_attempt_budget(r_start) if callable(video_attempt_budget) else video_attempt_budget
    )
    resolved_budget = _parse_nonneg_int(raw_budget, "video_attempt_budget")

    updated = manifest.model_copy(deep=True)
    target = updated.shots[pos]
    neighbor = updated.shots[neighbor_idx]
    fps = max(1, int(updated.fps))

    # Retime neighbor to absorb target's span continuously with zero gaps or overlaps.
    neighbor.start = r_start
    neighbor.end = r_end
    neighbor.num_frames = max(1, round((r_end - r_start) * fps))
    neighbor.audio_slice.start = r_start
    neighbor.audio_slice.end = r_end
    neighbor.audio_slice.head_handle = 0.0
    neighbor.audio_slice.mute_spans = _merge_mute_spans(
        neighbor.audio_slice.mute_spans,
        target.audio_slice.mute_spans,
        r_start,
        r_end,
    )

    if direction == "prev":
        neighbor.lyrics = _fold_lyrics(neighbor.lyrics, target.lyrics)
        # End moved forward, so prior end-frame pinning no longer matches the new end timestamp.
        neighbor.end_frame_path = None
        neighbor.requires_first_last_frame = False
        neighbor.flf2v_static_pin = False
        if (
            neighbor.tail_cutaway_at_seconds is not None
            and neighbor.tail_cutaway_at_seconds >= new_duration
        ):
            neighbor.tail_cutaway_at_seconds = None
            neighbor.tail_cutaway_source_shot_id = None
    else:
        neighbor.lyrics = _fold_lyrics(target.lyrics, neighbor.lyrics)
        # Start moved earlier, so clip-relative cutaway timestamps are invalidated.
        neighbor.tail_cutaway_at_seconds = None
        neighbor.tail_cutaway_source_shot_id = None
        if neighbor.continuity in (ContinuityMode.CONTINUE, ContinuityMode.REFRAME):
            neighbor.continuity = ContinuityMode.CUT

    neighbor.coverage_cut_times = []
    neighbor.internal_cuts = []

    # Invalidate and supersede ONLY the affected neighbor's video clip; keep its still intact.
    neighbor.video.reset(resolved_budget, supersede=True, reviewer_reset=True)
    if neighbor.review.decision is ReviewDecision.APPROVED:
        neighbor.review = Review(
            required=neighbor.review.required,
            reasons=list(neighbor.review.reasons),
        )

    # Remove the deleted shot and re-index all remaining shots.
    del updated.shots[pos]
    for idx, shot in enumerate(updated.shots):
        shot.index = idx

    # Break any dangling continuity link from the shot that previously followed the deleted shot.
    if direction == "prev" and pos < len(updated.shots):
        following = updated.shots[pos]
        if following.continuity in (ContinuityMode.CONTINUE, ContinuityMode.REFRAME):
            following.continuity = ContinuityMode.CUT
    if pos == 0 and updated.shots:
        updated.shots[0].continuity = ContinuityMode.CUT
        updated.shots[0].transition_in = None

    # Clean up remaining manifest references to the deleted shot id.
    for shot in updated.shots:
        if shot.tail_cutaway_source_shot_id == clean_shot_id:
            shot.tail_cutaway_source_shot_id = None
    for chapter in updated.chapters:
        if clean_shot_id in chapter.shot_ids:
            chapter.shot_ids = [sid for sid in chapter.shot_ids if sid != clean_shot_id]
    for grid in updated.draft_grids:
        if clean_shot_id in grid.shot_ids:
            grid.shot_ids = [sid for sid in grid.shot_ids if sid != clean_shot_id]
        grid.panel_paths.pop(clean_shot_id, None)

    updated.updated_at = utc_now()

    try:
        validated = Manifest.model_validate(updated.model_dump(mode="json"))
    except ValidationError as exc:
        raise ShotMergeError(
            f"Merged manifest failed validation: {exc}",
            status=400,
        ) from exc

    result = ShotMergeResult(
        deleted_shot_id=clean_shot_id,
        merged_into_shot_id=neighbor.id,
        merge_into=direction,
        new_start=r_start,
        new_end=r_end,
        new_duration=new_duration,
        remaining_shot_count=len(validated.shots),
        video_invalidated_shot_id=neighbor.id,
    )
    return validated, result


def merge_or_delete_shot_in_manifest_dict(
    manifest_data: MutableMapping[str, Any],
    shot_id: str,
    *,
    merge_into: MergeDirection | None = None,
    min_shot_seconds: float = DEFAULT_MIN_MERGED_SHOT_SECONDS,
    max_shot_seconds: float = DEFAULT_MAX_MERGED_SHOT_SECONDS,
    video_attempt_budget: int | Callable[[float], int] = 0,
) -> ShotMergeResult:
    """Validate and apply :func:`merge_or_delete_shot_in_manifest` to a plain manifest dict.

    Strips any legacy ``continue_from`` shot pointers before strict ``Manifest`` validation,
    and updates ``manifest_data`` in place only after validation succeeds.
    """
    working = copy.deepcopy(dict(manifest_data))
    raw_shots = working.get("shots")
    if isinstance(raw_shots, list):
        for raw_shot in raw_shots:
            if isinstance(raw_shot, MutableMapping):
                raw_shot.pop("continue_from", None)
    try:
        manifest = Manifest.model_validate(working)
    except ValidationError as exc:
        raise ShotMergeError(
            f"Manifest failed validation before shot merge: {exc}",
            status=400,
        ) from exc

    validated, result = merge_or_delete_shot_in_manifest(
        manifest,
        shot_id,
        merge_into=merge_into,
        min_shot_seconds=min_shot_seconds,
        max_shot_seconds=max_shot_seconds,
        video_attempt_budget=video_attempt_budget,
    )
    dumped = validated.model_dump(mode="json")
    manifest_data.clear()
    manifest_data.update(dumped)
    return result
