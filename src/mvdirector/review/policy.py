# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Review policy: which shots a person must look at, and what their decisions do.

Quality checks and retries run the same way in both modes. The mode only changes
which finished shots are queued for a person:

- ``strict``: only shots that used up their attempts.
- ``light`` (default): those, plus a risk-weighted sample of shots that passed.
"""

from __future__ import annotations

import hashlib

from mvdirector.config import ProjectConfig, ReviewMode
from mvdirector.models import (
    AssetKind,
    AssetStatus,
    CheckStatus,
    Framing,
    Manifest,
    ProjectMode,
    Review,
    ReviewDecision,
    ReviewReason,
    Shot,
    ShotType,
    sanitize_prompt_text,
    utc_now,
)

# A reviewer note is fed into prompt rewrites (or appended to the prompt when no LLM runs)
# and stored twice in the manifest, so an unbounded note bloats both.
MAX_REVIEW_NOTE_CHARS = 2000
MAX_LEARNED_RULE_CHARS = 200
MAX_LEARNED_RULES = 20


def sanitize_learned_rule(text: str) -> str | None:
    """Strip control/format chars, collapse whitespace, and cap at 200 chars (None if empty)."""
    return sanitize_prompt_text(text, max_chars=MAX_LEARNED_RULE_CHARS) or None


def _checked_note(note: str) -> str:
    if "\x00" in note:
        raise ValueError("Review note must not contain NUL bytes.")
    cleaned = note.strip()
    if len(cleaned) > MAX_REVIEW_NOTE_CHARS:
        raise ValueError(
            f"Review note is {len(cleaned)} characters; keep it under {MAX_REVIEW_NOTE_CHARS}."
        )
    return cleaned


def uses_stills_only(manifest: Manifest, config: ProjectConfig) -> bool:
    """True when the project generates only stills (mix mode with visual_source='stills')."""
    return manifest.mode is ProjectMode.MIX and config.mix.visual_source == "stills"


def is_sampled(shot_id: str, rate: float, seed: int) -> bool:
    """Deterministic sampling, so the same shots are picked on every run."""
    digest = hashlib.sha256(f"{seed}:{shot_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < rate


def review_reasons(shot: Shot, manifest: Manifest, config: ProjectConfig) -> list[ReviewReason]:
    """Why a finished shot needs a person; empty if it does not (or is not finished)."""
    stills_only = uses_stills_only(manifest, config)
    if stills_only:
        if shot.still.accepted_by_reviewer:
            return []
        if shot.still.status is AssetStatus.EXHAUSTED:
            return [ReviewReason.EXHAUSTED]
        if shot.still.status is not AssetStatus.PASSED or config.review.mode is ReviewMode.STRICT:
            return []
        review, reasons = config.review, []
        if review.include_retried and len(shot.still.attempts) > 1:
            reasons.append(ReviewReason.RETRIED)
        selected_still = shot.still.selected
        if (
            review.include_near_threshold
            and selected_still is not None
            and selected_still.qc is not None
            and selected_still.qc.score < config.qc.pass_score + review.near_threshold_margin
        ):
            reasons.append(ReviewReason.NEAR_THRESHOLD)
        if shot.type in manifest.escalated_types:
            reasons.append(ReviewReason.ESCALATED)
        if shot.is_opening_at(config.planning.opening_seconds):
            reasons.append(ReviewReason.OPENING)
        rate = review.closeup_rate if shot.framing is Framing.CLOSE_UP else review.other_rate
        if is_sampled(shot.id, rate, config.seed):
            reasons.append(ReviewReason.SAMPLED)
        return reasons

    if AssetStatus.EXHAUSTED in (shot.still.status, shot.video.status):
        kept = shot.video.selected
        if (
            shot.video.status is AssetStatus.EXHAUSTED
            and shot.type is ShotType.LIPSYNC
            and kept is not None
            and kept.qc is not None
            and kept.qc.lipsync_is_only_failure
        ):
            # A singing take kept despite lip-sync QC: the reviewer judges the mouth sync.
            return [ReviewReason.EXHAUSTED, ReviewReason.LIPSYNC]
        return [ReviewReason.EXHAUSTED]
    if shot.video.status is not AssetStatus.PASSED or config.review.mode is ReviewMode.STRICT:
        return []

    review, reasons = config.review, []
    if review.include_retried and (len(shot.still.attempts) > 1 or len(shot.video.attempts) > 1):
        reasons.append(ReviewReason.RETRIED)
    selected = shot.video.selected
    if (
        review.include_near_threshold
        and selected is not None
        and selected.qc is not None
        and selected.qc.score < config.qc.pass_score + review.near_threshold_margin
    ):
        reasons.append(ReviewReason.NEAR_THRESHOLD)
    if (
        selected is not None
        and selected.qc is not None
        and any(
            c.name == "lipsync" and c.status is CheckStatus.FAILED and not c.hard
            for c in selected.qc.checks
        )
    ):
        reasons.append(ReviewReason.LIPSYNC)
    if shot.fallback_from is not None:
        reasons.append(ReviewReason.FALLBACK)
    if shot.type in manifest.escalated_types:
        reasons.append(ReviewReason.ESCALATED)
    if shot.is_opening_at(config.planning.opening_seconds):
        reasons.append(ReviewReason.OPENING)
    rate = review.closeup_rate if shot.framing is Framing.CLOSE_UP else review.other_rate
    if is_sampled(shot.id, rate, config.seed):
        reasons.append(ReviewReason.SAMPLED)
    return reasons


def refresh_reviews(manifest: Manifest, config: ProjectConfig) -> None:
    """Recompute the review queue. Decisions already made are left alone.

    Safe to call at any time, which is what makes switching modes mid-project safe.
    """
    for shot in manifest.shots:
        if shot.review.decision is not None:
            continue
        reasons = review_reasons(shot, manifest, config)
        shot.review = Review(required=bool(reasons), reasons=reasons)


def is_ready(shot: Shot, *, stills_only: bool = False) -> bool:
    """True when the shot has a selected asset that needs no further human input."""
    if stills_only:
        if shot.still.selected is None or shot.still.status is AssetStatus.PENDING:
            return False
        return (
            not shot.review.required
            or shot.review.decision is ReviewDecision.APPROVED
            or shot.still.accepted_by_reviewer
        )
    if shot.video.selected is None or shot.video.status is AssetStatus.PENDING:
        return False
    return not shot.review.required or shot.review.decision is ReviewDecision.APPROVED


def pending_review(manifest: Manifest) -> list[Shot]:
    return [s for s in manifest.shots if s.review.required and s.review.decision is None]


def _mark_pending_video_reviewer_reset(shot: Shot) -> None:
    """Unblock a pending superseded video after a reviewer approves or accepts its still."""
    if shot.video.status is not AssetStatus.PENDING:
        return
    if not any(a.error is None for a in shot.video.attempts):
        shot.video.reviewer_reset = False
        return
    reset_floor = max(shot.video.strategy_reset_through, shot.video.superseded_through)
    if not any(a.error is None and a.number > reset_floor for a in shot.video.attempts):
        shot.video.reviewer_reset = True


def approve(
    manifest: Manifest,
    shot_id: str,
    note: str | None = None,
    *,
    stills_only: bool = False,
) -> None:
    if note is not None:
        note = _checked_note(note) or None
    shot = manifest.shot(shot_id)
    if stills_only:
        if shot.still.selected is None:
            raise ValueError(f"{shot_id} has no still to approve")
        shot.still.reviewer_approved = True
        shot.still.reviewer_approved_attempt = shot.still.selected_attempt
        shot.still.reviewer_approved_shot_type = shot.type
        shot.still.suggested_rescue = None
        if shot.still.status is AssetStatus.EXHAUSTED:
            shot.still.accepted_by_reviewer = True
        shot.still.reviewer_reset = False
        _mark_pending_video_reviewer_reset(shot)
    else:
        if shot.video.selected is None:
            raise ValueError(f"{shot_id} has no video to approve")
        shot.video.reviewer_approved = True
        shot.video.reviewer_approved_attempt = shot.video.selected_attempt
        shot.video.reviewer_approved_shot_type = shot.type
        shot.video.suggested_rescue = None
        if shot.video.status is AssetStatus.EXHAUSTED:
            shot.video.accepted_by_reviewer = True
        shot.video.reviewer_reset = False
    shot.review.required = True
    shot.review.decision = ReviewDecision.APPROVED
    shot.review.note = note
    shot.review.decided_at = utc_now()


def accept_still(manifest: Manifest, shot_id: str) -> None:
    """Accept the best attempt of a still that used up its attempts, unblocking its video."""
    shot = manifest.shot(shot_id)
    if shot.still.status is not AssetStatus.EXHAUSTED or shot.still.selected is None:
        raise ValueError(f"{shot_id} has no exhausted still with a usable attempt")
    shot.still.status = AssetStatus.PASSED
    shot.still.accepted_by_reviewer = True
    shot.still.reviewer_approved = True
    shot.still.reviewer_approved_attempt = shot.still.selected_attempt
    shot.still.reviewer_approved_shot_type = shot.type
    shot.still.reviewer_reset = False
    shot.still.exhausted_reason = None
    shot.still.model_limit = None
    shot.still.suggested_rescue = None
    _mark_pending_video_reviewer_reset(shot)
    shot.review = Review()


def reject(
    manifest: Manifest,
    shot_id: str,
    note: str,
    target: AssetKind,
    config: ProjectConfig,
    *,
    remember: bool = False,
    attempts: int | None = None,
) -> None:
    """Send a shot back for regeneration with the reviewer's note as direction.

    Rejecting the still also resets the video, since the video is built from it.
    The shot's type is escalated so similar shots are all spot-checked from now on.
    When ``attempts`` is provided, it caps the extra attempts granted to the rejected target
    asset (useful for interactive user-initiated redos).
    When ``remember=True`` and ``note`` is non-empty, appends a sanitized rule to
    ``manifest.visual_bible.learned_rules`` (case-insensitive dedup, capped at 20 rules).
    """
    note = _checked_note(note)
    if attempts is not None and (isinstance(attempts, bool) or attempts < 1):
        raise ValueError("attempts must be a positive integer")
    shot = manifest.shot(shot_id)
    still_budget = config.attempt_budget(shot.start, kind=AssetKind.STILL)
    video_budget = config.attempt_budget(shot.start, kind=AssetKind.VIDEO)
    if target is AssetKind.STILL:
        extra = attempts if attempts is not None else still_budget
        # A reviewer-rejected still starts fresh, like regenerate_still: a stale automatic
        # restart count would otherwise block the new still's own restart.
        shot.still_restarts = 0
        shot.still.reset(extra, note, supersede=True, reviewer_reset=True)
        # The old clips animate the rejected still; they must not come back for the new one.
        shot.video.reset(video_budget, supersede=True, reviewer_reset=True)
    else:
        extra = attempts if attempts is not None else video_budget
        replace_still = not config.retry.keep_still_on_video_fail
        shot.video.reset(extra, note, supersede=replace_still, reviewer_reset=True)
        if replace_still:
            shot.still_restarts = 0
            shot.still.reset(still_budget, supersede=True, reviewer_reset=True)
    # The decision is recorded on the old review; the runner clears it on regeneration, so the
    # durable count is what reports read.
    shot.rejection_count += 1
    shot.review = Review(
        required=True,
        reasons=shot.review.reasons,
        decision=ReviewDecision.REJECTED,
        note=note,
        decided_at=utc_now(),
    )
    if shot.type not in manifest.escalated_types:
        manifest.escalated_types.append(shot.type)
    if remember and note:
        rule = sanitize_learned_rule(note)
        if rule is not None:
            existing = manifest.visual_bible.learned_rules
            if len(existing) < MAX_LEARNED_RULES and rule.casefold() not in {
                r.casefold() for r in existing
            }:
                existing.append(rule)
