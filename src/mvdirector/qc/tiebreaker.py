# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Vendor-agnostic pre-escalation QC tie-breaker hook contract.

Allows host applications or plugins to adjudicate borderline lip-sync failures
(receiving the rendered MP4 path, vocal audio slice, and prior ``QCReport``)
before ``ShotRunner`` escalates to a costly GPU retry or ``lipsync_fallback``.
OSS ``mvdirector`` contains zero vendor or API-specific coupling here.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from mvdirector.models import CheckResult, CheckStatus, Manifest, QCReport, Shot
from mvdirector.planning.telemetry import sanitize_enum_token
from mvdirector.qc.scoring import aggregate, floor_passing_score

log = logging.getLogger(__name__)

TieBreakerVerdict = Literal["pass", "fail", "abstain"]
_VALID_VERDICTS: frozenset[str] = frozenset({"pass", "fail", "abstain"})
_MAX_REASON_CHARS = 512
_MAX_METRICS = 16
VISION_SHORT_CIRCUIT_CHECK = "vision_fast_failed"

_KEEP_VISION_AFTER_LIPSYNC_FAIL: ContextVar[bool] = ContextVar(
    "mvdirector_keep_vision_after_lipsync_fail", default=False
)


@contextmanager
def keep_vision_after_lipsync_failure() -> Iterator[None]:
    """Within this scope, a lip-sync hard failure does not short-circuit vision/identity QC.

    ``ShotRunner`` enters it while grading lip-sync clips when a tie-breaker is configured, so a
    tie-breaker ``pass`` can never promote a clip whose vision QC was skipped.
    """
    token = _KEEP_VISION_AFTER_LIPSYNC_FAIL.set(True)
    try:
        yield
    finally:
        _KEEP_VISION_AFTER_LIPSYNC_FAIL.reset(token)


def vision_kept_after_lipsync_failure() -> bool:
    """True inside ``keep_vision_after_lipsync_failure()`` on the current thread/context."""
    return _KEEP_VISION_AFTER_LIPSYNC_FAIL.get()


def _safe_finite_float(
    value: object, *, lo: float | None = None, hi: float | None = None
) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    if not math.isfinite(f):
        return None
    if lo is not None and f < lo:
        return None
    if hi is not None and f > hi:
        return None
    return f


@dataclass(frozen=True)
class PreEscalationTieBreakerRequest:
    """Immutable context handed to a pre-escalation QC tie-breaker hook."""

    clip_path: Path
    audio_slice: Path
    prior_report: QCReport
    shot: Shot
    manifest: Manifest
    attempt_number: int = 1
    expected_singers: int = 1


@dataclass(frozen=True)
class PreEscalationTieBreakerResult:
    """Validated structured verdict returned by a pre-escalation QC tie-breaker."""

    verdict: TieBreakerVerdict
    confidence: float | None = None
    cost_usd: float = 0.0
    reason: str = ""
    provider_name: str = ""
    metrics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.verdict not in _VALID_VERDICTS:
            raise ValueError(
                f"Invalid tie-breaker verdict {self.verdict!r}; "
                "expected 'pass', 'fail', or 'abstain'."
            )
        if self.confidence is not None:
            conf = _safe_finite_float(self.confidence, lo=0.0, hi=1.0)
            if conf is None:
                raise ValueError(
                    f"tie-breaker confidence must be finite in [0.0, 1.0], got {self.confidence!r}."
                )
            object.__setattr__(self, "confidence", round(conf, 4))
        cost = _safe_finite_float(self.cost_usd, lo=0.0)
        if cost is None:
            raise ValueError(
                f"tie-breaker cost_usd must be finite and >= 0.0, got {self.cost_usd!r}."
            )
        object.__setattr__(self, "cost_usd", round(cost, 6))
        reason_str = str(self.reason or "").replace("\r", " ").replace("\n", " ").strip()
        object.__setattr__(self, "reason", reason_str[:_MAX_REASON_CHARS])
        object.__setattr__(self, "provider_name", sanitize_enum_token(self.provider_name))
        clean_metrics: dict[str, float] = {}
        if isinstance(self.metrics, Mapping):
            for raw_k, raw_v in list(self.metrics.items())[:_MAX_METRICS]:
                key = sanitize_enum_token(raw_k)
                val = _safe_finite_float(raw_v)
                if key and val is not None:
                    clean_metrics[key] = round(val, 4)
        object.__setattr__(self, "metrics", clean_metrics)


@runtime_checkable
class PreEscalationTieBreaker(Protocol):
    """Protocol for a pre-escalation lip-sync QC tie-breaker."""

    def evaluate(
        self, request: PreEscalationTieBreakerRequest
    ) -> PreEscalationTieBreakerResult | None:
        """Evaluate a failed lip-sync clip and return a verdict or ``None`` to abstain."""


TieBreakerCallable = Callable[
    [PreEscalationTieBreakerRequest], PreEscalationTieBreakerResult | None
]
TieBreakerHook = PreEscalationTieBreaker | TieBreakerCallable


def estimate_tie_breaker_cost(hook: TieBreakerHook) -> float:
    """Return a validated non-negative projected USD cost for ``hook`` (0.0 if undeclared)."""
    raw = getattr(hook, "estimated_cost_usd", 0.0)
    if callable(raw):
        try:
            raw = raw()
        except Exception:  # noqa: BLE001
            return 0.0
    val = _safe_finite_float(raw, lo=0.0)
    return round(val, 6) if val is not None else 0.0


def invoke_tie_breaker(
    hook: TieBreakerHook,
    request: PreEscalationTieBreakerRequest,
) -> PreEscalationTieBreakerResult:
    """Invoke ``hook`` inside a fail-open boundary, returning ``abstain`` on error."""
    try:
        if hasattr(hook, "evaluate") and callable(hook.evaluate):
            raw = hook.evaluate(request)
        else:
            raw = hook(request)  # type: ignore[operator]
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "%s: pre-escalation QC tie-breaker raised %s; failing open to abstain.",
            request.shot.id,
            type(exc).__name__,
        )
        log.debug("%s: tie-breaker exception details: %s", request.shot.id, exc)
        return PreEscalationTieBreakerResult(verdict="abstain", reason="tie-breaker unavailable")
    if raw is None:
        return PreEscalationTieBreakerResult(verdict="abstain")
    if isinstance(raw, PreEscalationTieBreakerResult):
        return raw
    log.warning(
        "%s: pre-escalation QC tie-breaker returned unexpected type %s; ignoring.",
        request.shot.id,
        type(raw).__name__,
    )
    return PreEscalationTieBreakerResult(verdict="abstain")


def is_lipsync_only_failure(
    report: QCReport,
    *,
    weights: Mapping[str, float],
    pass_score: float,
) -> bool:
    """True when ``report`` failed only because of ``lipsync`` (all other hard checks passed).

    Also verifies that promoting ``lipsync`` to a passing check would actually allow the
    clip to pass ``pass_score`` so we never spend tie-breaker budget on a clip doomed by
    another check.
    """
    if report.passed:
        return False
    lipsync_check = next((c for c in report.checks if c.name == "lipsync"), None)
    if lipsync_check is None or lipsync_check.status is not CheckStatus.FAILED:
        return False
    other_hard_failures = [
        c
        for c in report.checks
        if c.name != "lipsync" and c.hard and c.status is CheckStatus.FAILED
    ]
    if other_hard_failures:
        return False
    # Vision/identity QC that was short-circuited by the lip-sync failure never graded the clip,
    # so a rescue would promote an unreviewed take: fail closed.
    if any(
        c.name == VISION_SHORT_CIRCUIT_CHECK and c.status is CheckStatus.SKIPPED
        for c in report.checks
    ):
        return False
    # Simulate promoting lipsync to passing at pass_score and confirm the report clears pass_score.
    promoted = [
        (
            c.model_copy(
                update={
                    "status": CheckStatus.PASSED,
                    "score": max(float(pass_score), float(c.score or 0.0)),
                }
            )
            if c.name == "lipsync"
            else c.model_copy()
        )
        for c in report.checks
    ]
    simulated = aggregate(promoted, dict(weights), pass_score)
    return simulated.passed


def apply_tie_breaker_verdict(
    prior_report: QCReport,
    result: PreEscalationTieBreakerResult,
    *,
    weights: Mapping[str, float],
    pass_score: float,
) -> QCReport:
    """Return an updated ``QCReport`` reflecting ``result`` without mutating ``prior_report``."""
    if result.verdict == "abstain":
        return prior_report

    updated_checks: list[CheckResult] = []
    found_lipsync = False
    for chk in prior_report.checks:
        if chk.name != "lipsync":
            updated_checks.append(chk.model_copy(deep=True))
            continue
        found_lipsync = True
        metrics = dict(chk.metrics)
        if "correlation" in metrics and "original_correlation" not in metrics:
            metrics["original_correlation"] = metrics["correlation"]
        reserved = {"tiebreaker_verdict", "tiebreaker_confidence", "tiebreaker_cost_usd"}
        for k, v in result.metrics.items():
            prefixed = k if k.startswith("tiebreaker_") else f"tiebreaker_{k}"
            if prefixed not in reserved:
                metrics[prefixed] = v
        metrics["tiebreaker_verdict"] = 1.0 if result.verdict == "pass" else 0.0
        if result.confidence is not None:
            metrics["tiebreaker_confidence"] = result.confidence
        if result.cost_usd > 0.0:
            metrics["tiebreaker_cost_usd"] = round(result.cost_usd, 6)

        if result.verdict == "pass":
            rescued_score = (
                floor_passing_score(result.confidence, 0.5, 1.0, pass_score)
                if result.confidence is not None
                else float(pass_score)
            )
            detail = (
                f"rescued by pre-escalation tie-breaker ({result.reason})"
                if result.reason
                else "rescued by pre-escalation tie-breaker"
            )
            updated_checks.append(
                chk.model_copy(
                    update={
                        "status": CheckStatus.PASSED,
                        "score": round(max(float(pass_score), rescued_score), 4),
                        "detail": detail[:_MAX_REASON_CHARS],
                        "fix_hint": None,
                        "metrics": metrics,
                    }
                )
            )
        else:
            detail = chk.detail
            if result.reason:
                suffix = f" [tie-breaker confirmed: {result.reason}]"
                detail = (f"{detail}{suffix}" if detail else suffix.strip())[:_MAX_REASON_CHARS]
            updated_checks.append(
                chk.model_copy(
                    update={
                        "detail": detail,
                        "metrics": metrics,
                    }
                )
            )

    if not found_lipsync:
        return prior_report
    return aggregate(updated_checks, dict(weights), pass_score)
