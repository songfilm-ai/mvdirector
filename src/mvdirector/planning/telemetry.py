# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Privacy-safe, vendor-agnostic prompt-quality telemetry primitives.

Defines the strictly typed :class:`PromptQualityEvent` contract and fail-open
emission helpers shared between planning, resolution, generation/QC, and host
applications. No raw customer prose, lyrics, or secrets are accepted in event
fields; all identifiers and before/after values are bounded slug/enum tokens.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from mvdirector.models import Analysis, Shot

log = logging.getLogger(__name__)

PromptEventStage = Literal[
    "plan_lint",
    "clamp",
    "qc_retry",
    "user_edit",
    "shot_review",
    "safety_or_policy",
    "routing_error",
]
PromptEventModality = Literal["still", "motion", "both"]
PromptEventSeverity = Literal["error", "warning", "info"]
VocalCoverageBucket = Literal["none", "low", "mid", "high"]

ALLOWED_STAGES: frozenset[str] = frozenset(
    {
        "plan_lint",
        "clamp",
        "qc_retry",
        "user_edit",
        "shot_review",
        "safety_or_policy",
        "routing_error",
    }
)
ALLOWED_MODALITIES: frozenset[str] = frozenset({"still", "motion", "both"})
ALLOWED_SEVERITIES: frozenset[str] = frozenset({"error", "warning", "info"})
ALLOWED_ACTIONS: frozenset[str] = frozenset(
    {
        "auto_repaired",
        "llm_repaired",
        "unresolved",
        "clamped",
        "retried_passed",
        "retried_failed",
        "exhausted",
        "user_overridden",
        "rejected",
        "blocked",
        "rolled_back",
        "reported",
    }
)
ALLOWED_ROUTING_ERRORS: frozenset[str] = frozenset(
    {
        "missing_required_input",
        "unloaded_fallback_workflow",
        "profile_binding_mismatch",
    }
)
ALLOWED_REJECTION_REASONS: frozenset[str] = frozenset(
    {
        "wrong_framing",
        "crowd_cloning",
        "wardrobe_drift",
        "identity_drift",
        "bad_lipsync",
        "camera_motion",
        "artifact_or_glitch",
        "style_mismatch",
        "other",
    }
)

RULE_OR_CHECK_RE = re.compile(r"^[a-z0-9_:-]{1,64}\Z")
ENUM_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.:/-]{0,64}\Z")
META_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}\Z")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_SLUG_STRIP_RE = re.compile(r"[^a-z0-9_:-]+")
_TOKEN_STRIP_RE = re.compile(r"[^A-Za-z0-9_.:/-]+")

_MAX_META_KEYS = 16


def sanitize_rule_slug(raw: str, *, fallback: str = "unknown") -> str:
    """Coerce an arbitrary check/rule name into a bounded allowlisted slug."""
    cleaned = _CTRL_CHARS_RE.sub("", str(raw or "")).strip().lower()
    cleaned = _SLUG_STRIP_RE.sub("_", cleaned)
    cleaned = re.sub(r"_*:+_*", ":", cleaned).strip("_:-")[:64]
    if cleaned and RULE_OR_CHECK_RE.fullmatch(cleaned):
        return cleaned
    return fallback


def sanitize_enum_token(raw: Any) -> str:
    """Coerce an enum/identifier value into a bounded single token (<=64 chars, no prose)."""
    if raw is None:
        return ""
    if isinstance(raw, bool):
        return "true" if raw else "false"
    # Reject multi-word prose (including newline/tab-separated words) before stripping control
    # characters, so words are never silently concatenated into a single leaked token.
    text = str(raw).strip()
    if any(ch.isspace() for ch in text):
        return ""
    text = _CTRL_CHARS_RE.sub("", text)
    if not text:
        return ""
    cleaned = _TOKEN_STRIP_RE.sub("", text)[:64]
    return cleaned if ENUM_TOKEN_RE.fullmatch(cleaned) else ""


def _validate_enum_token(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}.")
    if _CTRL_CHARS_RE.search(value):
        raise ValueError(f"{field_name} must not contain control characters.")
    if len(value) > 64 or not ENUM_TOKEN_RE.fullmatch(value):
        raise ValueError(
            f"{field_name} must be a single enum/identifier token (<=64 chars, no spaces/prose)."
        )
    return value


def _validate_metadata(
    raw: Mapping[str, Any] | None,
) -> dict[str, str | int | float | bool]:
    if not raw:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("metadata must be a mapping of scalar values.")
    if len(raw) > _MAX_META_KEYS:
        raise ValueError(f"metadata cannot exceed {_MAX_META_KEYS} keys.")
    clean: dict[str, str | int | float | bool] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not META_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid metadata key: {key!r}.")
        if isinstance(val, (bool, int)):
            clean[key] = val
        elif isinstance(val, float):
            if not math.isfinite(val):
                raise ValueError(f"metadata[{key!r}] must be finite.")
            clean[key] = val
        elif isinstance(val, str):
            clean[key] = _validate_enum_token(val, f"metadata[{key!r}]")
        else:
            raise ValueError(
                f"metadata[{key!r}] must be a scalar (str|int|float|bool), "
                f"got {type(val).__name__}."
            )
    return clean


@dataclass(frozen=True)
class PromptQualityEvent:
    """Typed, zero-PII prompt-quality telemetry event emitted by pipeline checkpoints."""

    stage: PromptEventStage
    modality: PromptEventModality
    shot_id: str
    rule_or_check: str
    action_taken: str
    shot_type: str = ""
    profile_id: str = ""
    dialect_id: str = ""
    model_family: str = ""
    severity: PromptEventSeverity = "info"
    before_value: str = ""
    after_value: str = ""
    attempt_n: int = 0
    cost_delta_usd: float = 0.0
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.stage not in ALLOWED_STAGES:
            raise ValueError(f"Unsupported stage: {self.stage!r}.")
        if self.modality not in ALLOWED_MODALITIES:
            raise ValueError(f"Unsupported modality: {self.modality!r}.")
        if self.severity not in ALLOWED_SEVERITIES:
            raise ValueError(f"Unsupported severity: {self.severity!r}.")
        if self.action_taken not in ALLOWED_ACTIONS:
            raise ValueError(f"Unsupported action_taken: {self.action_taken!r}.")
        if not isinstance(self.rule_or_check, str) or not RULE_OR_CHECK_RE.fullmatch(
            self.rule_or_check
        ):
            raise ValueError(f"Invalid rule_or_check slug: {self.rule_or_check!r}.")
        _validate_enum_token(self.shot_id, "shot_id")
        _validate_enum_token(self.shot_type, "shot_type")
        _validate_enum_token(self.profile_id, "profile_id")
        _validate_enum_token(self.dialect_id, "dialect_id")
        _validate_enum_token(self.model_family, "model_family")
        _validate_enum_token(self.before_value, "before_value")
        _validate_enum_token(self.after_value, "after_value")
        if isinstance(self.attempt_n, bool) or not isinstance(self.attempt_n, int):
            raise ValueError("attempt_n must be a non-negative integer.")
        if self.attempt_n < 0:
            raise ValueError("attempt_n must be >= 0.")
        if isinstance(self.cost_delta_usd, bool) or not isinstance(
            self.cost_delta_usd, (int, float)
        ):
            raise ValueError("cost_delta_usd must be a finite non-negative number.")
        cost = float(self.cost_delta_usd)
        if not math.isfinite(cost) or cost < 0.0:
            raise ValueError("cost_delta_usd must be finite and >= 0.0.")
        object.__setattr__(self, "cost_delta_usd", cost)
        object.__setattr__(self, "metadata", _validate_metadata(self.metadata))


PromptEventSink = Callable[[PromptQualityEvent], None]


def emit_prompt_event(
    sink: PromptEventSink | None,
    event: PromptQualityEvent,
) -> None:
    """Forward ``event`` to ``sink`` inside a fail-open guard.

    Telemetry errors are logged at debug level and never allowed to disrupt
    planning, generation, or review workflows.
    """
    if sink is None:
        return
    try:
        sink(event)
    except Exception as exc:  # noqa: BLE001
        log.debug("Prompt telemetry sink failed (%s); ignoring.", exc)


def compute_vocal_coverage(
    shot: Shot,
    analysis: Analysis | None,
) -> tuple[bool, float, VocalCoverageBucket]:
    """Compute ``(has_lyrics, coverage_ratio, bucket)`` for a shot against ``analysis``.

    Uses aligned lyric lines when available, otherwise vocal windows/turns.
    Returns ``(has_lyrics, 0.0, "none")`` when timing or analysis is absent.
    """
    has_lyrics = bool((shot.lyrics or "").strip())
    if analysis is None or shot.end <= shot.start:
        return has_lyrics, (1.0 if has_lyrics else 0.0), ("high" if has_lyrics else "none")

    duration = shot.end - shot.start
    spans: list[tuple[float, float]] = []

    aligned_lines = [
        (float(ln.start), float(ln.end))
        for ln in getattr(analysis, "lyric_lines", ())
        if getattr(ln, "text", "").strip()
        and getattr(ln, "timing_source", None) in ("aligned", "manual")
        and getattr(ln, "start", None) is not None
        and getattr(ln, "end", None) is not None
        and float(ln.end) > float(ln.start)
    ]
    if aligned_lines:
        spans = aligned_lines
    else:
        for w in getattr(analysis, "vocal_windows", ()):
            if w.end > w.start:
                spans.append((w.start, w.end))
        for t in getattr(analysis, "vocal_turns", ()):
            if t.end > t.start:
                spans.append((t.start, t.end))

    if not spans:
        return has_lyrics, (1.0 if has_lyrics else 0.0), ("high" if has_lyrics else "none")

    # Merge clipped overlapping intervals inside [shot.start, shot.end].
    clipped: list[tuple[float, float]] = []
    for s0, s1 in spans:
        lo = max(shot.start, s0)
        hi = min(shot.end, s1)
        if hi > lo:
            clipped.append((lo, hi))
    if not clipped:
        return has_lyrics, 0.0, "none"

    clipped.sort()
    merged: list[list[float]] = [[clipped[0][0], clipped[0][1]]]
    for lo, hi in clipped[1:]:
        if lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    covered = sum(hi - lo for lo, hi in merged)
    ratio = max(0.0, min(1.0, covered / duration))
    if ratio <= 0.0:
        bucket: VocalCoverageBucket = "none"
    elif ratio < 0.35:
        bucket = "low"
    elif ratio < 0.70:
        bucket = "mid"
    else:
        bucket = "high"
    return has_lyrics, round(ratio, 4), bucket


def classify_routing_error(exc: BaseException) -> str:
    """Map a router or binding exception into an allowlisted ``routing_error`` code."""
    msg = str(exc).lower()
    if any(
        tok in msg
        for tok in (
            "missing required",
            "required input",
            "reference_image",
            "driving_video",
            "end_image",
            "sketch_image",
        )
    ):
        return "missing_required_input"
    if any(tok in msg for tok in ("fallback", "not loaded", "unloaded", "no profile", "no usable")):
        return "unloaded_fallback_workflow"
    return "profile_binding_mismatch"
