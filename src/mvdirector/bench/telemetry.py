# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Instrumented LLM wrapper capturing latency, tokens, retries, and refusals."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypeVar

from pydantic import BaseModel, ConfigDict

from mvdirector.bench.config import ModelArm
from mvdirector.llm.base import (
    CallTelemetry,
    ContentBlock,
    LLMClient,
    ReasoningEffort,
    TokenUsage,
    call_complete_json,
    is_refusal_error,
)

T = TypeVar("T", bound=BaseModel)

# Optional external cost-estimation hook: (usage, model, provider) -> cost or None.
# mvdirector does not store or maintain vendor pricing tables internally.
TokenCostEstimator = Callable[[TokenUsage, str, str], float | None]


class CallRecord(BaseModel):
    """Serializable per-request telemetry entry."""

    model_config = ConfigDict(allow_inf_nan=False)

    stage: str = ""
    schema_name: str
    model: str
    latency_seconds: float
    attempts: int
    schema_retries: int
    first_pass_ok: bool
    succeeded: bool
    truncated: bool
    refused: bool
    has_audio: bool
    has_images: bool
    input_tokens: int
    output_tokens: int
    thoughts_tokens: int
    cached_tokens: int
    cache_creation_tokens: int = 0
    estimated_cost: float | None = None
    error: str | None = None


class TelemetrySummary(BaseModel):
    """Aggregated LLM telemetry across a planning run or Vision QC sweep."""

    model_config = ConfigDict(allow_inf_nan=False)

    calls: int = 0
    succeeded: int = 0
    failed: int = 0
    first_pass_ok: int = 0
    first_pass_rate: float = 0.0
    schema_retries: int = 0
    truncations: int = 0
    refusals: int = 0
    audio_calls: int = 0
    image_calls: int = 0
    latency_seconds: float = 0.0
    mean_latency_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    cached_tokens: int = 0
    cache_creation_tokens: int = 0
    estimated_cost: float | None = None


def summarize_records(records: list[CallRecord]) -> TelemetrySummary:
    """Roll up a list of ``CallRecord`` entries into a ``TelemetrySummary``."""
    total = len(records)
    if total == 0:
        return TelemetrySummary()
    succeeded = sum(1 for r in records if r.succeeded)
    first_pass = sum(1 for r in records if r.first_pass_ok)
    total_latency = sum(r.latency_seconds for r in records)
    costs = [r.estimated_cost for r in records if r.estimated_cost is not None]
    total_cost = round(sum(costs), 6) if costs else None
    return TelemetrySummary(
        calls=total,
        succeeded=succeeded,
        failed=total - succeeded,
        first_pass_ok=first_pass,
        first_pass_rate=round(first_pass / total, 4),
        schema_retries=sum(r.schema_retries for r in records),
        truncations=sum(r.truncated for r in records),
        refusals=sum(r.refused for r in records),
        audio_calls=sum(r.has_audio for r in records),
        image_calls=sum(r.has_images for r in records),
        latency_seconds=round(total_latency, 3),
        mean_latency_seconds=round(total_latency / total, 3),
        input_tokens=sum(r.input_tokens for r in records),
        output_tokens=sum(r.output_tokens for r in records),
        thoughts_tokens=sum(r.thoughts_tokens for r in records),
        cached_tokens=sum(r.cached_tokens for r in records),
        cache_creation_tokens=sum(r.cache_creation_tokens for r in records),
        estimated_cost=total_cost,
    )


class InstrumentedLLM:
    """Wraps any real ``LLMClient`` to record telemetry and gate audio attachment per arm."""

    def __init__(
        self,
        inner: LLMClient,
        arm: ModelArm,
        *,
        cost_estimator: TokenCostEstimator | None = None,
    ) -> None:
        self._inner = inner
        self._arm = arm
        self._cost_estimator = cost_estimator
        self._lock = threading.Lock()
        self._records: list[CallRecord] = []
        self._stage_local = threading.local()
        self._hook_installed = False
        # Respect arm.attach_audio so control Arm B2 stays strictly text-only on Gemini.
        self.supports_audio: bool = bool(
            arm.attach_audio and getattr(inner, "supports_audio", False)
        )
        setter = getattr(inner, "set_telemetry_hook", None)
        if callable(setter):
            setter(self._on_backend_call)
            self._hook_installed = True

    @property
    def records(self) -> list[CallRecord]:
        with self._lock:
            return list(self._records)

    def summary(self) -> TelemetrySummary:
        return summarize_records(self.records)

    def reset(self) -> None:
        with self._lock:
            self._records.clear()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        prev = getattr(self._stage_local, "stage", "")
        self._stage_local.stage = name
        try:
            yield
        finally:
            self._stage_local.stage = prev

    def _current_stage(self) -> str:
        return str(getattr(self._stage_local, "stage", ""))

    def _on_backend_call(self, event: CallTelemetry) -> None:
        raw_cost = (
            self._cost_estimator(event.usage, event.model, self._arm.provider)
            if self._cost_estimator is not None
            else None
        )
        cost = round(float(raw_cost), 6) if raw_cost is not None else None
        record = CallRecord(
            stage=self._current_stage(),
            schema_name=event.schema,
            model=event.model,
            latency_seconds=event.latency_seconds,
            attempts=event.attempts,
            schema_retries=event.schema_retries,
            first_pass_ok=event.first_pass_ok,
            succeeded=event.succeeded,
            truncated=event.truncated,
            refused=event.refused,
            has_audio=event.has_audio,
            has_images=event.has_images,
            input_tokens=event.usage.input_tokens,
            output_tokens=event.usage.output_tokens,
            thoughts_tokens=event.usage.thoughts_tokens,
            cached_tokens=event.usage.cached_tokens,
            cache_creation_tokens=event.usage.cache_creation_tokens,
            estimated_cost=cost,
            error=event.error,
        )
        with self._lock:
            self._records.append(record)

    def complete_json(
        self,
        *,
        system: str,
        content: list[ContentBlock],
        schema: type[T],
        cache_system: bool = False,
        max_tokens: int | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> T:
        if self._hook_installed:
            return call_complete_json(
                self._inner,
                system=system,
                content=content,
                schema=schema,
                cache_system=cache_system,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
        # Fallback for custom/mock LLMClient implementations that do not subclass ChatBackend.
        started = time.monotonic()
        has_aud = any(b.get("type") == "audio" for b in content)
        has_img = any(b.get("type") == "image" for b in content)
        succeeded = False
        refused = False
        truncated = False
        err_text: str | None = None
        try:
            result = call_complete_json(
                self._inner,
                system=system,
                content=content,
                schema=schema,
                cache_system=cache_system,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
            succeeded = True
            return result
        except BaseException as exc:
            err_text = str(exc)
            refused = is_refusal_error(exc)
            truncated = "cut off at max_tokens" in err_text.lower()
            raise
        finally:
            record = CallRecord(
                stage=self._current_stage(),
                schema_name=schema.__name__,
                model=self._arm.model,
                latency_seconds=round(max(0.0, time.monotonic() - started), 4),
                attempts=1,
                schema_retries=0,
                first_pass_ok=succeeded,
                succeeded=succeeded,
                truncated=truncated,
                refused=refused,
                has_audio=has_aud,
                has_images=has_img,
                input_tokens=0,
                output_tokens=0,
                thoughts_tokens=0,
                cached_tokens=0,
                estimated_cost=None,
                error=err_text,
            )
            with self._lock:
                self._records.append(record)

    def close(self) -> None:
        setter = getattr(self._inner, "set_telemetry_hook", None)
        if callable(setter):
            setter(None)
        closer = getattr(self._inner, "close", None)
        if callable(closer):
            closer()

    def __enter__(self) -> InstrumentedLLM:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
