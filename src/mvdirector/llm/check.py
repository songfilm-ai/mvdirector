# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""A quick test of the configured model: does it answer in JSON, and does it see images?

Used by ``mvd llm-check`` so a wrong key, model name, server address or text-only model shows up
in seconds, before a long run.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from mvdirector.errors import ImagesNotSupportedError, LLMError, LLMQuotaError, LLMUnavailableError
from mvdirector.llm.base import LLMClient, call_complete_json, image_block, text_block

VisionStatus = Literal["ok", "unsupported", "wrong", "skipped", "error"]
ErrorKind = Literal["", "auth", "quota", "rate_limit", "not_found", "unreachable", "error"]


def classify_llm_error(exc: LLMError) -> ErrorKind:
    """Classify an ``LLMError`` for actionable setup/diagnostic reporting."""
    if isinstance(exc, LLMQuotaError):
        return "quota"
    text = str(exc).lower()
    if "rate limiting" in text or "rate limit" in text:
        return "rate_limit"
    if isinstance(exc, LLMUnavailableError):
        if any(
            word in text
            for word in (
                "credentials",
                "authentication",
                "unauthorized",
                "permission",
                "api key",
                "invalid_api_key",
                "401",
                "403",
            )
        ):
            return "auth"
        if any(word in text for word in ("could not find", "not found", "404", "does not exist")):
            return "not_found"
        return "unreachable"
    return "error"


class _JsonReply(BaseModel):
    ok: bool
    word: str


class _ColorReply(BaseModel):
    color: str


@dataclass
class LLMCheckResult:
    json_ok: bool = False
    json_detail: str = ""
    json_error_kind: ErrorKind = ""
    json_seconds: float = 0.0
    vision: VisionStatus = "skipped"
    vision_detail: str = ""
    vision_error_kind: ErrorKind = ""
    vision_seconds: float = 0.0


def make_test_image() -> np.ndarray:
    """A white image with one large blue square, which any model that can see should name."""
    image = np.full((128, 128, 3), 255, dtype=np.uint8)
    image[32:96, 32:96] = (20, 60, 220)
    return image


_PING_CACHE_MAX = 256
_PING_CACHE_LOCK = threading.Lock()
_PING_CACHE: OrderedDict[tuple[Any, ...], float] = OrderedDict()


def clear_ping_cache() -> None:
    """Clear cached ``ping_llm`` health-check results."""
    with _PING_CACHE_LOCK:
        _PING_CACHE.clear()


def _ping_cache_key(client: object) -> tuple[Any, ...]:
    model = str(getattr(client, "_model", "") or "")
    url = str(getattr(client, "_url", "") or "")
    provider = str(getattr(client, "_provider", "") or "")
    instance_scope = id(client) if not (model or url or provider) else None
    return (type(client).__name__, model, url, provider, instance_scope)


def ping_llm(client: LLMClient, *, force: bool = False, ttl_seconds: float = 300.0) -> None:
    """Raise ``LLMError`` unless the model answers one trivial JSON request.

    Run before a generation run, so a wrong key or a stopped server is reported before any GPU
    time is spent, not as a stream of skipped checks afterwards. Results are cached briefly per
    endpoint/model configuration unless ``force=True``.
    """
    ttl = float(ttl_seconds) if math.isfinite(ttl_seconds) and ttl_seconds > 0 else 0.0
    key = _ping_cache_key(client)
    if not force and ttl > 0.0:
        now = time.monotonic()
        with _PING_CACHE_LOCK:
            cached_at = _PING_CACHE.get(key)
            if cached_at is not None and (now - cached_at) < ttl:
                _PING_CACHE.move_to_end(key)
                return
    reply = call_complete_json(
        client,
        system="You are a test endpoint. Follow the instruction exactly.",
        content=[text_block("Reply with ok set to true and word set to 'ready'.")],
        schema=_JsonReply,
        max_tokens=64,
        reasoning_effort="none",
    )
    if not reply.ok:
        raise LLMError("The model answered, but not as instructed (ok was not true).")
    if ttl > 0.0:
        with _PING_CACHE_LOCK:
            _PING_CACHE[key] = time.monotonic()
            _PING_CACHE.move_to_end(key)
            while len(_PING_CACHE) > _PING_CACHE_MAX:
                _PING_CACHE.popitem(last=False)


def run_llm_check(client: LLMClient, check_vision: bool = True) -> LLMCheckResult:
    result = LLMCheckResult()
    started = time.perf_counter()
    try:
        reply = call_complete_json(
            client,
            system="You are a test endpoint. Follow the instruction exactly.",
            content=[text_block("Reply with ok set to true and word set to 'ready'.")],
            schema=_JsonReply,
            max_tokens=64,
            reasoning_effort="none",
        )
    except LLMError as exc:
        result.json_detail = str(exc)
        result.json_error_kind = classify_llm_error(exc)
    else:
        result.json_ok = reply.ok
        result.json_detail = "" if reply.ok else f"unexpected reply: ok={reply.ok}"
        result.json_error_kind = "" if reply.ok else "error"
    result.json_seconds = time.perf_counter() - started
    if not check_vision:
        return result
    if not result.json_ok:
        result.vision_detail = "skipped because the JSON check failed"
        return result

    started = time.perf_counter()
    try:
        answer = call_complete_json(
            client,
            system="You are a test endpoint. Follow the instruction exactly.",
            content=[
                image_block(make_test_image()),
                text_block(
                    "The image shows one large colored square on a white background. What color "
                    "is the square? Put one lowercase color word in the 'color' field."
                ),
            ],
            schema=_ColorReply,
            max_tokens=64,
            reasoning_effort="none",
        )
    except ImagesNotSupportedError as exc:
        result.vision, result.vision_detail = "unsupported", str(exc)
    except LLMError as exc:
        result.vision, result.vision_detail = "error", str(exc)
        result.vision_error_kind = classify_llm_error(exc)
    else:
        if "blue" in answer.color.lower():
            result.vision = "ok"
        else:
            result.vision = "wrong"
            result.vision_detail = (
                f"it accepted the image but called the blue square '{answer.color}', so it may "
                "be ignoring images"
            )
    result.vision_seconds = time.perf_counter() - started
    return result
