# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Pieces shared by every language-model backend.

All calls ask for one JSON object and validate it against a pydantic model. Requests are built
from neutral content blocks (``text_block`` and ``image_block``); each backend translates them
into its provider's wire format.
"""

from __future__ import annotations

import base64
import inspect
import io
import json
import logging
import math
import re
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar

import numpy as np
from PIL import Image
from pydantic import BaseModel, ValidationError

from mvdirector import media
from mvdirector.errors import LLMError, LLMUnavailableError, MediaToolError

log = logging.getLogger("mvdirector.llm")

T = TypeVar("T", bound=BaseModel)
ContentBlock = dict[str, Any]
Message = dict[str, Any]  # {"role": "user" | "assistant", "content": str | list[ContentBlock]}
ImageDetail = Literal["auto", "low", "high"]
ReasoningEffort = Literal["none", "low", "medium", "high"]

MAX_IMAGE_SIDE = 1024
IMAGE_TOKEN_ESTIMATE = 1000  # rough cost of one image, for context warnings only
AUDIO_TOKEN_ESTIMATE = 4000  # rough cost of one attached song clip, for context warnings only
MAX_AUDIO_SECONDS = 360.0
MAX_AUDIO_BYTES = 6 * 1024 * 1024
_MAX_CORRECTION_CHARS = 1500
_IMAGE_CACHE_MAX = 128
_HINT_PARAM_NAMES = ("cache_system", "max_tokens", "reasoning_effort")
_VALID_IMAGE_DETAILS = frozenset({"auto", "low", "high"})
_VALID_REASONING_EFFORTS = frozenset({"none", "low", "medium", "high"})

_IMAGE_CACHE_LOCK = threading.Lock()
_IMAGE_CACHE: OrderedDict[tuple[str, int, int, int], str] = OrderedDict()

_SIGNATURE_CACHE_LOCK = threading.Lock()
_SIGNATURE_CACHE: dict[type[Any], frozenset[str]] = {}

_REQUEST_HINTS_LOCAL = threading.local()


@dataclass(frozen=True)
class _RequestHints:
    cache_system: bool = False
    max_tokens: int | None = None
    reasoning_effort: ReasoningEffort | None = None


def current_request_hints() -> _RequestHints:
    """Return the per-call capability hints active for the current backend ``_send``."""
    hints = getattr(_REQUEST_HINTS_LOCAL, "hints", None)
    return hints if isinstance(hints, _RequestHints) else _RequestHints()


@contextmanager
def _push_request_hints(hints: _RequestHints) -> Iterator[None]:
    prev = getattr(_REQUEST_HINTS_LOCAL, "hints", None)
    _REQUEST_HINTS_LOCAL.hints = hints
    try:
        yield
    finally:
        _REQUEST_HINTS_LOCAL.hints = prev


def clear_image_block_cache() -> None:
    """Clear the bounded ``image_block`` encoding cache."""
    with _IMAGE_CACHE_LOCK:
        _IMAGE_CACHE.clear()


class LLMClient(Protocol):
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
        """Send one request and return the reply parsed into ``schema``."""


def _supported_hint_params(client: object) -> frozenset[str]:
    cls = type(client)
    instance_dict = getattr(client, "__dict__", None)
    overridden_on_instance = isinstance(instance_dict, dict) and "complete_json" in instance_dict
    if not overridden_on_instance:
        with _SIGNATURE_CACHE_LOCK:
            cached = _SIGNATURE_CACHE.get(cls)
        if cached is not None:
            return cached
    fn = getattr(client, "complete_json", None)
    if fn is None:
        return frozenset()
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        supported: frozenset[str] = frozenset()
    else:
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            supported = frozenset(_HINT_PARAM_NAMES)
        else:
            supported = frozenset(
                name
                for name in _HINT_PARAM_NAMES
                if name in params
                and params[name].kind
                in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            )
    if not overridden_on_instance:
        with _SIGNATURE_CACHE_LOCK:
            _SIGNATURE_CACHE[cls] = supported
    return supported


def call_complete_json(
    client: Any,
    *,
    system: str,
    content: list[ContentBlock],
    schema: type[T],
    cache_system: bool = False,
    max_tokens: int | None = None,
    reasoning_effort: ReasoningEffort | None = None,
) -> T:
    """Call ``client.complete_json``, forwarding only hint kwargs the client accepts."""
    supported = _supported_hint_params(client)
    kwargs: dict[str, Any] = {
        "system": system,
        "content": content,
        "schema": schema,
    }
    if "cache_system" in supported:
        kwargs["cache_system"] = cache_system
    if "max_tokens" in supported:
        kwargs["max_tokens"] = max_tokens
    if "reasoning_effort" in supported:
        kwargs["reasoning_effort"] = reasoning_effort
    return client.complete_json(**kwargs)


def text_block(text: str, *, cacheable: bool = False) -> ContentBlock:
    block: ContentBlock = {"type": "text", "text": text}
    if cacheable:
        block["cacheable"] = True
    return block


def _encode_pil_jpeg(pil: Image.Image, *, max_side: int = MAX_IMAGE_SIDE) -> str:
    limit = max(64, min(4096, int(max_side)))
    pil.thumbnail((limit, limit))
    buffer = io.BytesIO()
    pil.save(buffer, format="JPEG", quality=85)
    return base64.standard_b64encode(buffer.getvalue()).decode("ascii")


def image_block(
    image: Path | np.ndarray,
    *,
    cacheable: bool = False,
    detail: ImageDetail = "auto",
    max_side: int | None = None,
) -> ContentBlock:
    """Encode an image file or RGB array as a JPEG block, downscaled to save tokens."""
    if detail not in _VALID_IMAGE_DETAILS:
        raise ValueError(f"Invalid image detail {detail!r}; expected 'auto', 'low', or 'high'.")
    eff_max_side = (
        max(64, min(4096, int(max_side)))
        if (max_side is not None and not isinstance(max_side, bool))
        else MAX_IMAGE_SIDE
    )
    if isinstance(image, Path):
        resolved = image.resolve()
        st = resolved.stat()
        key = (str(resolved), st.st_mtime_ns, st.st_size, eff_max_side)
        with _IMAGE_CACHE_LOCK:
            cached = _IMAGE_CACHE.get(key)
            if cached is not None:
                _IMAGE_CACHE.move_to_end(key)
        if cached is None:
            with Image.open(resolved) as opened:
                pil = opened.convert("RGB")
            encoded = _encode_pil_jpeg(pil, max_side=eff_max_side)
            with _IMAGE_CACHE_LOCK:
                _IMAGE_CACHE[key] = encoded
                _IMAGE_CACHE.move_to_end(key)
                while len(_IMAGE_CACHE) > _IMAGE_CACHE_MAX:
                    _IMAGE_CACHE.popitem(last=False)
            data = encoded
        else:
            data = cached
    else:
        data = _encode_pil_jpeg(Image.fromarray(image).convert("RGB"), max_side=eff_max_side)
    block: ContentBlock = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": data},
    }
    if cacheable:
        block["cacheable"] = True
    if detail != "auto":
        block["detail"] = detail
    return block


def audio_block(
    audio: Path,
    *,
    max_seconds: float = MAX_AUDIO_SECONDS,
    max_bytes: int = MAX_AUDIO_BYTES,
) -> ContentBlock:
    """Encode an audio file as a compact mono MP3 block for audio-capable multimodal models."""
    if not audio.is_file():
        raise LLMError(f"Audio file not found for multimodal attachment: {audio}")
    if not math.isfinite(max_seconds) or max_seconds <= 0 or max_bytes <= 0:
        raise LLMError("max_seconds must be a positive finite number and max_bytes must be > 0.")
    with tempfile.TemporaryDirectory(prefix="mvd-audio-") as tmpdir:
        out_mp3 = Path(tmpdir) / "clip.mp3"
        media.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-i",
                str(audio.resolve()),
                "-t",
                f"{max_seconds:.1f}",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "24000",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "48k",
                str(out_mp3),
            ],
            timeout=60.0,
        )
        raw = out_mp3.read_bytes()
    if not raw:
        raise LLMError(f"Transcoded audio clip was empty for {audio}")
    if len(raw) > max_bytes:
        raise LLMError(
            f"Transcoded audio clip ({len(raw)} bytes) exceeds limit ({max_bytes} bytes)"
        )
    data = base64.standard_b64encode(raw).decode("ascii")
    return {"type": "audio", "source": {"type": "base64", "media_type": "audio/mpeg", "data": data}}


def maybe_audio_block(llm: LLMClient, audio_path: Path | None) -> ContentBlock | None:
    """Return an ``audio_block`` when ``llm`` supports native audio, or None on fallback."""
    if audio_path is None or not getattr(llm, "supports_audio", False):
        return None
    if not audio_path.is_file():
        return None
    try:
        return audio_block(audio_path)
    except (LLMError, MediaToolError, OSError) as exc:
        log.warning(
            "Could not attach audio %s to LLM request (%s); using text cues.", audio_path, exc
        )
        return None


def complete_json_with_optional_audio(
    llm: LLMClient,
    *,
    system: str,
    text: str,
    schema: type[T],
    audio_path: Path | None = None,
    cache_system: bool = False,
    max_tokens: int | None = None,
    reasoning_effort: ReasoningEffort | None = None,
) -> T:
    """Send a JSON completion with optional audio, falling back to text on rejection."""
    text_only = [text_block(text)]
    attached = maybe_audio_block(llm, audio_path)
    if attached is None:
        return call_complete_json(
            llm,
            system=system,
            content=text_only,
            schema=schema,
            cache_system=cache_system,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
    try:
        return call_complete_json(
            llm,
            system=system,
            content=[*text_only, attached],
            schema=schema,
            cache_system=cache_system,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
    except LLMUnavailableError:
        raise
    except LLMError as exc:
        log.warning(
            "Model rejected request with attached audio (%s); retrying with text cues only.", exc
        )
        return call_complete_json(
            llm,
            system=system,
            content=text_only,
            schema=schema,
            cache_system=cache_system,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def _strip_think(text: str) -> str:
    cleaned = _THINK_BLOCK.sub("", text)
    unfinished = cleaned.lower().find("<think>")  # reasoning that never ended: nothing follows
    return cleaned[:unfinished] if unfinished != -1 else cleaned


_MAX_BARE_LIST_PROBES = 8


def _try_bare_list_for_schema(text: str, schema: type[T]) -> T | None:
    """Validate a bare JSON array ``[...]`` when ``schema`` is a single-field list container.

    Advances past short bracketed prose like ``Batch [1]:`` without hijacking a valid JSON object
    that follows it, and returns ``None`` whenever no bare array validates against ``schema``.
    """
    if len(schema.model_fields) != 1:
        return None
    cleaned = _strip_think(text)
    obj_start = cleaned.find("{")
    field_name = next(iter(schema.model_fields))
    pos = cleaned.find("[")
    probes = 0
    while pos != -1 and (obj_start == -1 or pos < obj_start) and probes < _MAX_BARE_LIST_PROBES:
        probes += 1
        next_search = pos + 1
        for strict in (True, False):
            decoder = json.JSONDecoder(strict=strict, parse_constant=_reject_json_constant)
            try:
                value, end = decoder.raw_decode(cleaned, pos)
            except ValueError:
                continue
            except RecursionError:
                raise LLMError("The model reply nested JSON too deeply to parse") from None
            next_search = end
            if isinstance(value, list):
                try:
                    return schema.model_validate({field_name: value})
                except ValidationError:
                    break
        pos = cleaned.find("[", next_search)
    return None


def extract_json(text: str) -> str:
    """Pull the JSON object out of a reply that may include fences, prose or reasoning.

    Reasoning models (often run locally) put their thinking in ``<think>`` tags before the answer,
    and any model may add prose after it. The first complete object is returned. If none decodes,
    the outermost braces are returned instead, so validation reports the real syntax error and
    the correction request can quote it.
    """
    cleaned = _strip_think(text)
    first_start = cleaned.find("{")
    if first_start == -1:
        raise LLMError("The model reply contained no JSON object")
    outer_looks_like_json = bool(re.match(r'^\{\s*"', cleaned[first_start:]))
    for strict in (True, False):
        decoder = json.JSONDecoder(strict=strict, parse_constant=_reject_json_constant)
        pos = first_start
        while pos != -1:
            try:
                value, end = decoder.raw_decode(cleaned, pos)
            except ValueError:
                value = end = None
            except RecursionError:
                # A reply nested thousands of levels deep exhausts the stack rather than
                # raising ValueError; treat it as unusable JSON, not as a crash.
                raise LLMError("The model reply nested JSON too deeply to parse") from None
            if isinstance(value, dict) and end is not None:
                return cleaned[pos:end]
            if outer_looks_like_json:
                break
            pos = cleaned.find("{", pos + 1)
    last = cleaned.rfind("}")
    if last <= first_start:
        raise LLMError("The model reply contained no JSON object")
    return cleaned[first_start : last + 1]


def blocks_of(content: str | list[ContentBlock]) -> list[ContentBlock]:
    return [text_block(content)] if isinstance(content, str) else content


def has_images(messages: list[Message]) -> bool:
    return any(block.get("type") == "image" for m in messages for block in blocks_of(m["content"]))


def has_audio(messages: list[Message]) -> bool:
    return any(block.get("type") == "audio" for m in messages for block in blocks_of(m["content"]))


def estimate_tokens(system: str, messages: list[Message]) -> int:
    """A rough token count (four characters per token, fixed costs for images and audio)."""
    chars, images, audios = len(system), 0, 0
    for message in messages:
        for block in blocks_of(message["content"]):
            block_type = block.get("type")
            if block_type == "image":
                images += 1
            elif block_type == "audio":
                audios += 1
            else:
                chars += len(block.get("text", ""))
    return chars // 4 + images * IMAGE_TOKEN_ESTIMATE + audios * AUDIO_TOKEN_ESTIMATE


def schema_prompt(system: str, schema: type[BaseModel], *, include_schema: bool = True) -> str:
    """The system prompt plus the instruction to reply with JSON matching ``schema``."""
    if not include_schema:
        return f"{system}\n\nReply with a single JSON object and nothing else."
    return (
        f"{system}\n\nReply with a single JSON object and nothing else. "
        f"It must match this JSON Schema:\n{json.dumps(schema.model_json_schema())}"
    )


_REFUSAL_MARKERS = (
    "blocked the reply",
    "content filter",
    "refused the request",
    "returned no answer (safety",
    "returned no answer (prohibited_content",
    "returned no answer (blocklist",
    "returned no answer (recitation",
    "returned no answer (spii",
    "returned no answer (image_safety",
    "safety policy",
)


def positive_int(value: object) -> int:
    """Return ``value`` as a positive ``int``, rejecting ``bool`` and non-positive values."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return 0
    return int(value)


def is_refusal_error(exc: BaseException) -> bool:
    """True when ``exc`` reflects a provider safety filter or policy refusal."""
    lowered = str(exc).lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    cached_tokens: int = 0
    cache_creation_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            thoughts_tokens=self.thoughts_tokens + other.thoughts_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            cache_creation_tokens=self.cache_creation_tokens + other.cache_creation_tokens,
        )


@dataclass(frozen=True)
class CallTelemetry:
    """Per-``complete_json`` execution metrics for benchmarking and observability."""

    schema: str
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
    usage: TokenUsage
    error: str | None = None


@dataclass(frozen=True)
class Reply:
    text: str
    truncated: bool = False  # the model stopped because it hit the token limit
    usage: TokenUsage | None = None
    refused: bool = False
    finish_reason: str | None = None


_TELEMETRY_COLLECTORS = threading.local()


@contextmanager
def collect_call_telemetry() -> Iterator[list[CallTelemetry]]:
    """Collect ``CallTelemetry`` records emitted by ``ChatBackend`` calls on the current thread.

    Thread-safe and nestable: each thread only observes LLM calls executed on that thread,
    without mutating or clobbering any backend's ``on_call`` hook.
    """
    stack: list[list[CallTelemetry]] | None = getattr(_TELEMETRY_COLLECTORS, "stack", None)
    if stack is None:
        stack = []
        _TELEMETRY_COLLECTORS.stack = stack
    bucket: list[CallTelemetry] = []
    stack.append(bucket)
    try:
        yield bucket
    finally:
        if stack and stack[-1] is bucket:
            stack.pop()
        elif bucket in stack:
            stack.remove(bucket)


def emit_call_telemetry(record: CallTelemetry) -> None:
    """Publish ``record`` to any active ``collect_call_telemetry()`` scopes on this thread."""
    stack: list[list[CallTelemetry]] | None = getattr(_TELEMETRY_COLLECTORS, "stack", None)
    if not stack:
        return
    for bucket in stack:
        bucket.append(record)


class ChatBackend(ABC):
    """The request loop common to every provider: ask for JSON, validate, correct once."""

    supports_audio: bool = False

    def __init__(
        self,
        *,
        model: str,
        max_tokens: int,
        context_tokens: int | None = None,
        on_call: Callable[[CallTelemetry], None] | None = None,
    ) -> None:
        self._model = model
        self._max_tokens = max_tokens
        self._context_tokens = context_tokens
        self._warned_context = False
        self._on_call = on_call
        self._lock = threading.Lock()
        self._telemetry_lock = threading.Lock()

    def set_telemetry_hook(self, hook: Callable[[CallTelemetry], None] | None) -> None:
        """Attach or clear a callback invoked after each ``complete_json`` call."""
        with self._telemetry_lock:
            self._on_call = hook

    def close(self) -> None:
        http = getattr(self, "_http", None)
        closer = getattr(http, "close", None)
        if callable(closer):
            closer()

    def __enter__(self) -> ChatBackend:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _enforces_schema_natively(self) -> bool:
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                return getattr(self, "_json_mode", "off") == "schema"
        return getattr(self, "_json_mode", "off") == "schema"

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
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0
        ):
            raise LLMError(f"max_tokens must be a positive integer, got {max_tokens!r}.")
        if reasoning_effort is not None and reasoning_effort not in _VALID_REASONING_EFFORTS:
            raise LLMError(f"Invalid reasoning_effort {reasoning_effort!r}.")
        include_schema = not self._enforces_schema_natively()
        system_prompt = schema_prompt(system, schema, include_schema=include_schema)
        messages: list[Message] = [{"role": "user", "content": content}]
        self._warn_if_large(system_prompt, messages)
        with self._telemetry_lock:
            has_hook = self._on_call is not None
        started: float | None = time.monotonic() if has_hook else None
        total_usage = TokenUsage()
        attempts = 0
        schema_retries = 0
        truncated = False
        refused = False
        succeeded = False
        error_text: str | None = None
        last_error: Exception | None = None
        reply = Reply("")
        effective_max_tokens = max_tokens if max_tokens is not None else self._max_tokens
        hints = _RequestHints(
            cache_system=bool(cache_system),
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        truncation_widened = False
        try:
            for attempt_idx in range(3):
                attempts = attempt_idx + 1
                if attempt_idx > 0 and not (attempt_idx == 1 and truncation_widened):
                    schema_retries += 1
                    current_include_schema = not self._enforces_schema_natively()
                    if current_include_schema != include_schema:
                        include_schema = current_include_schema
                        system_prompt = schema_prompt(system, schema, include_schema=include_schema)
                try:
                    with _push_request_hints(hints):
                        reply = self._send(system_prompt, messages, schema)
                except LLMError as exc:
                    if is_refusal_error(exc):
                        refused = True
                    error_text = str(exc)
                    raise
                if reply.usage is not None:
                    total_usage = total_usage + reply.usage
                if reply.refused:
                    refused = True
                log.debug("Model reply (%d characters): %s", len(reply.text), reply.text[:500])
                try:
                    if (bare := _try_bare_list_for_schema(reply.text, schema)) is not None:
                        succeeded = True
                        return bare
                    raw_json = extract_json(reply.text)
                    try:
                        parsed_model = schema.model_validate_json(raw_json)
                        succeeded = True
                        return parsed_model
                    except ValidationError as first_exc:
                        # Open-weights models (e.g. Qwen2.5-Omni) sometimes emit literal newlines
                        # inside multiline JSON strings like lyrics; retry with strict=False.
                        try:
                            parsed = json.loads(
                                raw_json, strict=False, parse_constant=_reject_json_constant
                            )
                        except (ValueError, RecursionError):
                            raise first_exc from None
                        parsed_model = schema.model_validate(parsed)
                        succeeded = True
                        return parsed_model
                except (ValidationError, LLMError) as exc:
                    last_error = exc
                    if reply.refused:
                        err = LLMError(
                            f"The model refused the request ({reply.finish_reason or 'refusal'}). "
                            f"The reply began: {reply.text[:200]!r}"
                        )
                        error_text = str(err)
                        raise err from exc
                    if reply.truncated:
                        if (
                            not truncation_widened
                            and hints.max_tokens is not None
                            and hints.max_tokens < self._max_tokens
                        ):
                            widened_tokens = min(self._max_tokens, max(hints.max_tokens * 4, 8192))
                            log.warning(
                                "Model reply cut off at per-call max_tokens (%d); retrying with "
                                "widened max_tokens (%d)",
                                hints.max_tokens,
                                widened_tokens,
                            )
                            truncation_widened = True
                            hints = _RequestHints(
                                cache_system=hints.cache_system,
                                max_tokens=(
                                    None if widened_tokens >= self._max_tokens else widened_tokens
                                ),
                                reasoning_effort=hints.reasoning_effort,
                            )
                            effective_max_tokens = widened_tokens
                            continue
                        truncated = True
                        # A correction cannot help: the reply needs more room, not different words.
                        err = LLMError(
                            f"The model's reply was cut off at max_tokens ({effective_max_tokens}) "
                            "before the JSON was complete. Raise llm.max_tokens in project.yaml, "
                            "or lower llm.shots_per_request."
                        )
                        error_text = str(err)
                        raise err from exc
                    if schema_retries >= 1:
                        break
                    log.warning("Model reply failed validation; asking for a correction")
                    detail = str(exc)[:_MAX_CORRECTION_CHARS]
                    assistant_reply = reply.text if reply.text.strip() else "(empty response)"
                    messages += [
                        {"role": "assistant", "content": assistant_reply},
                        {
                            "role": "user",
                            "content": f"That did not validate: {detail}\nSend corrected JSON.",
                        },
                    ]
            err = LLMError(
                f"Model reply could not be parsed as {schema.__name__}: {last_error} "
                f"The reply began: {reply.text[:200]!r}. Run with -v to see more."
            )
            error_text = str(err)
            raise err
        except BaseException as exc:
            if error_text is None:
                error_text = str(exc)
            raise
        finally:
            active_collectors: list[list[CallTelemetry]] | None = getattr(
                _TELEMETRY_COLLECTORS, "stack", None
            )
            with self._telemetry_lock:
                hook = self._on_call
                if hook is not None or active_collectors:
                    latency = (
                        round(max(0.0, time.monotonic() - started), 4)
                        if started is not None
                        else 0.0
                    )
                    record = CallTelemetry(
                        schema=schema.__name__,
                        model=self._model,
                        latency_seconds=latency,
                        attempts=attempts,
                        schema_retries=schema_retries,
                        first_pass_ok=succeeded and schema_retries == 0,
                        succeeded=succeeded,
                        truncated=truncated,
                        refused=refused,
                        has_audio=has_audio(messages),
                        has_images=has_images(messages),
                        usage=total_usage,
                        error=error_text,
                    )
                    if active_collectors:
                        emit_call_telemetry(record)
                    if hook is not None:
                        try:
                            hook(record)
                        except Exception:
                            log.warning("LLM telemetry hook raised an exception", exc_info=True)

    def _warn_if_large(self, system: str, messages: list[Message]) -> None:
        if self._context_tokens is None:
            return
        with self._lock:
            if self._warned_context:
                return
        estimate = estimate_tokens(system, messages)
        if estimate > 0.8 * self._context_tokens:
            with self._lock:
                if self._warned_context:
                    return
                self._warned_context = True
            log.warning(
                "This request is about %d tokens and the context window is %d. A server may "
                "silently drop the start of an oversized prompt. Raise llm.context_tokens or "
                "lower llm.shots_per_request.",
                estimate,
                self._context_tokens,
            )

    @abstractmethod
    def _send(self, system: str, messages: list[Message], schema: type[BaseModel]) -> Reply:
        """Send one request and return the model's text."""
