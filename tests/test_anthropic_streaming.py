# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Streaming behavior, error classification, and compatibility for AnthropicChat."""

from __future__ import annotations

import concurrent.futures
import json
import threading
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import numpy as np
import pytest
from pydantic import BaseModel

from mvdirector.errors import LLMError, LLMQuotaError, LLMUnavailableError
from mvdirector.llm.anthropic_backend import AnthropicChat
from mvdirector.llm.base import CallTelemetry, TokenUsage, image_block, text_block
from mvdirector.qc.common import is_transient_vision_error

try:
    import httpx2 as _httpx2
except ImportError:  # pragma: no cover - anthropic SDK v0.x/v1.x uses httpx
    _httpx2 = None  # type: ignore[assignment]

_SDK_HTTPX: Any = (
    _httpx2
    if _httpx2 is not None
    and hasattr(anthropic, "DefaultHttpxClient")
    and issubclass(anthropic.DefaultHttpxClient, _httpx2.Client)
    else httpx
)


class _Reply(BaseModel):
    mood: str
    intensity: float = 0.5


def _sse_event(event: str, payload: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode()


def _build_sse_stream(
    *,
    text_chunks: list[str],
    stop_reason: str = "end_turn",
    input_tokens: int = 120,
    output_tokens: int = 24,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    include_ping: bool = True,
    include_thinking: bool = False,
) -> bytes:
    parts: list[bytes] = [
        _sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_stream_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-stream-test",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": input_tokens,
                        "output_tokens": 1,
                        "cache_creation_input_tokens": cache_creation_input_tokens,
                        "cache_read_input_tokens": cache_read_input_tokens,
                    },
                },
            },
        )
    ]
    block_idx = 0
    if include_thinking:
        parts.append(
            _sse_event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": block_idx,
                    "content_block": {"type": "thinking", "thinking": ""},
                },
            )
        )
        parts.append(
            _sse_event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": block_idx,
                    "delta": {"type": "thinking_delta", "thinking": "planning output"},
                },
            )
        )
        parts.append(
            _sse_event(
                "content_block_stop",
                {"type": "content_block_stop", "index": block_idx},
            )
        )
        block_idx += 1

    if text_chunks:
        parts.append(
            _sse_event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": block_idx,
                    "content_block": {"type": "text", "text": ""},
                },
            )
        )
        for idx, chunk in enumerate(text_chunks):
            if include_ping and idx == 1:
                parts.append(_sse_event("ping", {"type": "ping"}))
            parts.append(
                _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": {"type": "text_delta", "text": chunk},
                    },
                )
            )
        parts.append(
            _sse_event(
                "content_block_stop",
                {"type": "content_block_stop", "index": block_idx},
            )
        )

    parts.append(
        _sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": output_tokens},
            },
        )
    )
    parts.append(_sse_event("message_stop", {"type": "message_stop"}))
    return b"".join(parts)


def _real_sdk_backend(
    handler: Any,
    *,
    max_tokens: int = 4096,
    max_retries: int = 0,
    timeout: float = 180.0,
) -> AnthropicChat:
    http_client = _SDK_HTTPX.Client(transport=_SDK_HTTPX.MockTransport(handler), timeout=timeout)
    sdk_client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=max_retries,
        timeout=timeout,
        http_client=http_client,
    )
    backend = AnthropicChat(
        model="claude-stream-test",
        max_tokens=max_tokens,
        client=sdk_client,
    )
    backend._owned_client = True
    return backend


# ---------------------------------------------------------------------------
# End-to-end streaming through the real Anthropic SDK
# ---------------------------------------------------------------------------


def test_anthropic_streams_sse_preserves_cache_control_and_usage() -> None:
    recorded_bodies: list[dict[str, Any]] = []
    sse_payload = _build_sse_stream(
        text_chunks=['{"mood": ', '"luminous", ', '"intensity": 0.85}'],
        input_tokens=210,
        output_tokens=34,
        cache_creation_input_tokens=500,
        cache_read_input_tokens=1200,
        include_ping=True,
        include_thinking=True,
    )

    def _handler(request: Any) -> Any:
        recorded_bodies.append(json.loads(request.content))
        return _SDK_HTTPX.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload,
            request=request,
        )

    telemetry: list[CallTelemetry] = []
    blocks = [
        text_block("Static project guide", cacheable=True),
        image_block(np.zeros((8, 8, 3), dtype=np.uint8), cacheable=True, detail="low"),
        text_block("Dynamic request payload"),
    ]
    with _real_sdk_backend(_handler, max_tokens=8192) as backend:
        backend.set_telemetry_hook(telemetry.append)
        reply = backend.complete_json(
            system="Return structured mood JSON.",
            content=blocks,
            schema=_Reply,
            cache_system=True,
            max_tokens=2048,
        )

    assert reply == _Reply(mood="luminous", intensity=0.85)
    assert len(recorded_bodies) == 1
    body = recorded_bodies[0]
    assert body["stream"] is True
    assert body["model"] == "claude-stream-test"
    assert body["max_tokens"] == 2048
    assert isinstance(body["system"], list)
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}

    wire_blocks = body["messages"][0]["content"]
    assert wire_blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert wire_blocks[1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in wire_blocks[2]
    for wb in wire_blocks:
        assert "cacheable" not in wb and "detail" not in wb
    # Input blocks passed by the caller must remain unmutated.
    assert blocks[0]["cacheable"] is True and "cache_control" not in blocks[0]

    assert len(telemetry) == 1
    assert telemetry[0].succeeded is True
    assert telemetry[0].truncated is False
    assert telemetry[0].refused is False
    assert telemetry[0].usage == TokenUsage(
        input_tokens=210,
        output_tokens=34,
        cached_tokens=1200,
        cache_creation_tokens=500,
    )


def test_anthropic_stream_handles_max_tokens_truncation_and_widening() -> None:
    calls: list[dict[str, Any]] = []
    truncated_sse = _build_sse_stream(
        text_chunks=['{"mood": "elec'],
        stop_reason="max_tokens",
        input_tokens=100,
        output_tokens=512,
    )
    complete_sse = _build_sse_stream(
        text_chunks=['{"mood": "electric", "intensity": 0.9}'],
        stop_reason="end_turn",
        input_tokens=100,
        output_tokens=40,
    )

    # 1. At ceiling max_tokens: fails fast without wasting a correction turn.
    def _always_truncated(request: Any) -> Any:
        calls.append(json.loads(request.content))
        return _SDK_HTTPX.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=truncated_sse,
            request=request,
        )

    telemetry: list[CallTelemetry] = []
    with _real_sdk_backend(_always_truncated, max_tokens=512) as backend:
        backend.set_telemetry_hook(telemetry.append)
        with pytest.raises(LLMError, match=r"cut off at max_tokens \(512\)"):
            backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)
    assert len(calls) == 1
    assert calls[0]["stream"] is True
    assert telemetry[0].truncated is True
    assert telemetry[0].usage.output_tokens == 512

    # 2. Below ceiling max_tokens hint: widens and succeeds on retry, summing usage.
    calls.clear()
    telemetry.clear()
    responses = [truncated_sse, complete_sse]

    def _widen_then_succeed(request: Any) -> Any:
        calls.append(json.loads(request.content))
        payload = responses.pop(0)
        return _SDK_HTTPX.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=payload,
            request=request,
        )

    with _real_sdk_backend(_widen_then_succeed, max_tokens=16384) as backend:
        backend.set_telemetry_hook(telemetry.append)
        res = backend.complete_json(
            system="s", content=[text_block("p")], schema=_Reply, max_tokens=512
        )
    assert res == _Reply(mood="electric", intensity=0.9)
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 512
    assert calls[1]["max_tokens"] > 512
    assert telemetry[0].usage == TokenUsage(input_tokens=200, output_tokens=552)


@pytest.mark.parametrize(
    ("text_chunks", "match"),
    [
        ([], "Anthropic refused the request"),
        (["I cannot assist with that request."], r"refused the request \(refusal\)"),
    ],
    ids=["empty-refusal", "prose-refusal"],
)
def test_anthropic_stream_handles_refusals(text_chunks: list[str], match: str) -> None:
    calls = 0
    sse_payload = _build_sse_stream(
        text_chunks=text_chunks,
        stop_reason="refusal",
        input_tokens=90,
        output_tokens=10 if text_chunks else 0,
    )

    def _handler(request: Any) -> Any:
        nonlocal calls
        calls += 1
        return _SDK_HTTPX.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload,
            request=request,
        )

    telemetry: list[CallTelemetry] = []
    with _real_sdk_backend(_handler) as backend:
        backend.set_telemetry_hook(telemetry.append)
        with pytest.raises(LLMError, match=match):
            backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)

    assert calls == 1  # refusals never trigger a schema correction retry
    assert telemetry[0].refused is True


# ---------------------------------------------------------------------------
# Mid-stream errors, retries, and error classification
# ---------------------------------------------------------------------------


def test_anthropic_stream_maps_mid_stream_sse_error_events() -> None:
    def _sse_error_stream(error_type: str, message: str) -> bytes:
        return _sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_err",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-stream-test",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 50, "output_tokens": 1},
                },
            },
        ) + _sse_event(
            "error",
            {"type": "error", "error": {"type": error_type, "message": message}},
        )

    overloaded = _sse_error_stream("overloaded_error", "Overloaded")
    with _real_sdk_backend(
        lambda req: _SDK_HTTPX.Response(
            200, headers={"content-type": "text/event-stream"}, content=overloaded, request=req
        )
    ) as backend:
        with pytest.raises(LLMError, match="overloaded") as exc_info:
            backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)
        assert not isinstance(exc_info.value, LLMUnavailableError)
        assert is_transient_vision_error(exc_info.value) is True

    quota = _sse_error_stream("rate_limit_error", "Your credit balance is too low")
    with (
        _real_sdk_backend(
            lambda req: _SDK_HTTPX.Response(
                200, headers={"content-type": "text/event-stream"}, content=quota, request=req
            )
        ) as backend,
        pytest.raises(LLMQuotaError, match="usage or quota limit"),
    ):
        backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)


def test_anthropic_stream_maps_mid_stream_sdk_timeout_and_transport_errors() -> None:
    class _FailingByteStream(_SDK_HTTPX.SyncByteStream):
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def __iter__(self) -> Iterator[bytes]:
            yield _sse_event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_mid",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-stream-test",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 0},
                    },
                },
            )
            raise self._exc

    # Empty-message ReadTimeout must still include "timed out" for transient classification.
    for timeout_exc in (_SDK_HTTPX.ReadTimeout(""), _SDK_HTTPX.ReadTimeout("stream stalled")):
        with _real_sdk_backend(
            lambda req, exc=timeout_exc: _SDK_HTTPX.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_FailingByteStream(exc),
                request=req,
            )
        ) as backend:
            with pytest.raises(LLMUnavailableError, match="timed out") as exc_info:
                backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)
            assert is_transient_vision_error(exc_info.value) is True

    # Mid-stream connection drops and StreamError (a RuntimeError subclass) -> LLMUnavailableError.
    for transport_exc in (
        _SDK_HTTPX.RemoteProtocolError("peer closed connection"),
        _SDK_HTTPX.ReadError("connection reset by peer"),
        _SDK_HTTPX.StreamClosed(),
    ):
        with (
            _real_sdk_backend(
                lambda req, exc=transport_exc: _SDK_HTTPX.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_FailingByteStream(exc),
                    request=req,
                )
            ) as backend,
            pytest.raises(LLMUnavailableError, match="stream interrupted"),
        ):
            backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)


def test_anthropic_stream_handles_empty_or_corrupt_sse_bodies() -> None:
    # Empty 200 SSE body (proxy closed stream before message_start): never leaks AssertionError.
    with (
        _real_sdk_backend(
            lambda req: _SDK_HTTPX.Response(
                200, headers={"content-type": "text/event-stream"}, content=b"", request=req
            )
        ) as backend,
        pytest.raises(LLMError, match="ended without a final message"),
    ):
        backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)

    # Corrupt JSON in SSE event data: never leaks raw JSONDecodeError.
    with (
        _real_sdk_backend(
            lambda req: _SDK_HTTPX.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b"event: message_start\ndata: {corrupt\n\n",
                request=req,
            )
        ) as backend,
        pytest.raises(LLMError, match="malformed data"),
    ):
        backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)

    # Invalid UTF-8 bytes in SSE chunk: never leaks raw UnicodeDecodeError.
    with (
        _real_sdk_backend(
            lambda req: _SDK_HTTPX.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b"event: message_start\ndata: \xff\xfe\n\n",
                request=req,
            )
        ) as backend,
        pytest.raises(LLMError, match="malformed data"),
    ):
        backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)


@pytest.mark.parametrize(
    "raw_sse",
    [
        # Valid JSON missing required message field -> AttributeError inside SDK accumulator
        _sse_event("message_start", {"type": "message_start"}),
        # Valid JSON array / null instead of event object
        b"event: message_start\ndata: []\n\n",
        b"event: message_start\ndata: null\n\n",
        # Out-of-range content block index -> IndexError inside SDK accumulator
        _sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_bad_idx",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-stream-test",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 0},
                },
            },
        )
        + _sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 5,
                "delta": {"type": "text_delta", "text": "oops"},
            },
        ),
        # message_delta missing usage -> AttributeError inside SDK accumulator
        _sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_no_usage",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-stream-test",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 0},
                },
            },
        )
        + _sse_event(
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        ),
        # Text block with null text followed by text_delta -> TypeError inside SDK accumulator
        _sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_null_text_delta",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-stream-test",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 0},
                },
            },
        )
        + _sse_event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": None},
            },
        )
        + _sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": '{"mood": "calm"}'},
            },
        ),
        # Text block with missing text key (ParsedTextBlock(text=None)) -> never leaks TypeError
        _sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_missing_text",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-stream-test",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 0},
                },
            },
        )
        + _sse_event(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}},
        )
        + _sse_event("message_stop", {"type": "message_stop"}),
    ],
    ids=[
        "missing-message",
        "json-array-event",
        "json-null-event",
        "out-of-range-delta-index",
        "message-delta-missing-usage",
        "null-text-plus-delta",
        "missing-text-field",
    ],
)
def test_anthropic_stream_normalizes_malformed_sse_event_shapes(raw_sse: bytes) -> None:
    with (
        _real_sdk_backend(
            lambda req: _SDK_HTTPX.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=raw_sse,
                request=req,
            )
        ) as backend,
        pytest.raises(LLMError) as exc_info,
    ):
        backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)
    assert not isinstance(exc_info.value, LLMUnavailableError)


def test_anthropic_stream_preserves_http_status_classification_and_sdk_retries() -> None:
    # 401 -> LLMUnavailableError
    with (
        _real_sdk_backend(
            lambda req: _SDK_HTTPX.Response(
                401,
                json={
                    "type": "error",
                    "error": {"type": "authentication_error", "message": "bad key"},
                },
                request=req,
            )
        ) as backend,
        pytest.raises(LLMUnavailableError),
    ):
        backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)

    # 504 -> transient LLMError (not LLMUnavailableError)
    with _real_sdk_backend(
        lambda req: _SDK_HTTPX.Response(504, text="504 Gateway Timeout", request=req)
    ) as backend:
        with pytest.raises(LLMError, match="504|Gateway Timeout") as exc_info:
            backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)
        assert not isinstance(exc_info.value, LLMUnavailableError)
        assert is_transient_vision_error(exc_info.value) is True

    # SDK retries transient initial 503 before succeeding on stream retry.
    attempts = 0
    ok_sse = _build_sse_stream(text_chunks=['{"mood": "calm", "intensity": 0.4}'])

    def _flaky(request: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _SDK_HTTPX.Response(
                503, headers={"retry-after": "0"}, text="overloaded", request=request
            )
        return _SDK_HTTPX.Response(
            200, headers={"content-type": "text/event-stream"}, content=ok_sse, request=request
        )

    with _real_sdk_backend(_flaky, max_retries=1) as backend:
        res = backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)
    assert attempts == 2
    assert res == _Reply(mood="calm", intensity=0.4)


# ---------------------------------------------------------------------------
# Timeout propagation, cancellation, and client backwards compatibility
# ---------------------------------------------------------------------------


def test_anthropic_stream_propagates_timeout_to_sdk_requests() -> None:
    seen_timeouts: list[Any] = []
    ok_sse = _build_sse_stream(text_chunks=['{"mood": "crisp", "intensity": 0.6}'])

    class _SpyHttpClient(anthropic.DefaultHttpxClient):
        def send(self, request: Any, *args: Any, **kwargs: Any) -> Any:
            seen_timeouts.append(request.extensions.get("timeout"))
            return _SDK_HTTPX.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=ok_sse,
                request=request,
            )

    http_client = _SpyHttpClient(follow_redirects=False, timeout=73.5)
    sdk_client = anthropic.Anthropic(api_key="test-key", timeout=73.5, http_client=http_client)
    backend = AnthropicChat(model="claude-stream-test", max_tokens=2048, client=sdk_client)
    backend._owned_client = True
    with backend:
        res = backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)

    assert res == _Reply(mood="crisp", intensity=0.6)
    assert seen_timeouts == [{"connect": 73.5, "read": 73.5, "write": 73.5, "pool": 73.5}]


def test_anthropic_stream_cancellation_closes_stream_and_propagates() -> None:
    events: list[str] = []

    class _CanceledStream:
        def __enter__(self) -> _CanceledStream:
            events.append("enter")
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            events.append(f"exit:{exc_type.__name__ if exc_type else None}")

        def get_final_message(self) -> Any:
            raise KeyboardInterrupt("user canceled")

    class _Client:
        def __init__(self) -> None:
            self.messages = SimpleNamespace(stream=lambda **_: _CanceledStream())

    backend = AnthropicChat(model="claude-stream-test", max_tokens=1024, client=_Client())
    with pytest.raises(KeyboardInterrupt, match="user canceled"):
        backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)

    assert events == ["enter", "exit:KeyboardInterrupt"]


def test_anthropic_prefers_stream_over_create_and_maps_httpx_errors() -> None:
    stream_calls: list[dict[str, Any]] = []
    create_calls: list[dict[str, Any]] = []
    exits = 0

    class _MockStream:
        def __init__(self, outcome: Any) -> None:
            self._outcome = outcome

        def __enter__(self) -> _MockStream:
            return self

        def __exit__(self, *_: object) -> None:
            nonlocal exits
            exits += 1

        def get_final_message(self) -> Any:
            if isinstance(self._outcome, BaseException):
                raise self._outcome
            return self._outcome

    class _DualClient:
        def __init__(self, outcomes: list[Any]) -> None:
            self._outcomes = list(outcomes)
            self.messages = self

        def stream(self, **kwargs: Any) -> _MockStream:
            stream_calls.append(kwargs)
            return _MockStream(self._outcomes.pop(0))

        def create(self, **kwargs: Any) -> Any:
            create_calls.append(kwargs)
            raise AssertionError("create() must not be called when stream() is available")

    ok_msg = SimpleNamespace(
        content=[SimpleNamespace(type="text", text='{"mood": "warm", "intensity": 0.7}')],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=50, output_tokens=15),
    )
    client = _DualClient(
        [
            ok_msg,
            httpx.ReadTimeout("v1 sdk read timeout"),
            httpx.RemoteProtocolError("v1 sdk reset"),
            None,
        ]
    )
    backend = AnthropicChat(model="claude-stream-test", max_tokens=1024, client=client)

    res = backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)
    assert res == _Reply(mood="warm", intensity=0.7)
    assert len(stream_calls) == 1 and not create_calls and exits == 1

    with pytest.raises(LLMUnavailableError, match="stream timed out") as timeout_info:
        backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)
    assert is_transient_vision_error(timeout_info.value) is True

    with pytest.raises(LLMUnavailableError, match="stream interrupted"):
        backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)

    with pytest.raises(LLMError, match="ended without a final message"):
        backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)

    assert len(stream_calls) == 4 and not create_calls and exits == 4


def test_anthropic_falls_back_to_create_when_stream_missing_or_non_callable() -> None:
    create_calls: list[dict[str, Any]] = []

    class _CreateOnlyClient:
        def __init__(self, *, include_none_stream: bool = False) -> None:
            if include_none_stream:
                self.messages = SimpleNamespace(create=self._create, stream=None)
            else:
                self.messages = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: Any) -> Any:
            create_calls.append(kwargs)
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text='{"mood": "steady", "intensity": 0.3}')],
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=30, output_tokens=10),
            )

    for include_none in (False, True):
        create_calls.clear()
        backend = AnthropicChat(
            model="claude-stream-test",
            max_tokens=1024,
            client=_CreateOnlyClient(include_none_stream=include_none),
        )
        res = backend.complete_json(system="s", content=[text_block("p")], schema=_Reply)
        assert res == _Reply(mood="steady", intensity=0.3)
        assert len(create_calls) == 1
        assert create_calls[0]["model"] == "claude-stream-test"
        assert create_calls[0]["max_tokens"] == 1024


def test_anthropic_stream_is_thread_safe_under_concurrent_requests() -> None:
    lock = threading.Lock()
    open_streams = 0
    closed_streams = 0

    class _TrackedStream(_SDK_HTTPX.SyncByteStream):
        def __init__(self, payload: bytes) -> None:
            self._payload = payload
            self._closed = False

        def __iter__(self) -> Iterator[bytes]:
            nonlocal open_streams
            with lock:
                open_streams += 1
            for offset in range(0, len(self._payload), 41):
                yield self._payload[offset : offset + 41]

        def close(self) -> None:
            nonlocal open_streams, closed_streams
            with lock:
                if not self._closed:
                    self._closed = True
                    open_streams -= 1
                    closed_streams += 1

    def _handler(request: Any) -> Any:
        body = json.loads(request.content)
        assert body["stream"] is True
        worker_tag = body["messages"][0]["content"][0]["text"]
        payload = _build_sse_stream(
            text_chunks=[
                f'{{"mood": "{worker_tag}", ',
                f'"intensity": {body["max_tokens"] / 1000}}}',
            ],
            input_tokens=50,
            output_tokens=12,
        )
        return _SDK_HTTPX.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_TrackedStream(payload),
            request=request,
        )

    with _real_sdk_backend(_handler, max_tokens=4096) as backend:

        def _worker(worker_id: int) -> None:
            expected_tokens = 500 + worker_id * 10
            reply = backend.complete_json(
                system="s",
                content=[text_block(f"worker-{worker_id}")],
                schema=_Reply,
                max_tokens=expected_tokens,
                cache_system=(worker_id % 2 == 0),
            )
            assert reply == _Reply(mood=f"worker-{worker_id}", intensity=expected_tokens / 1000)

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            futures = [pool.submit(_worker, idx) for idx in range(32)]
            for fut in futures:
                fut.result()

    assert open_streams == 0
    assert closed_streams == 32


def test_anthropic_subclass_can_reuse_streaming_request_message() -> None:
    recorded: list[dict[str, Any]] = []
    ok_sse = _build_sse_stream(
        text_chunks=['{"mood": "focused", "intensity": 0.8}'],
        cache_creation_input_tokens=300,
    )

    def _handler(request: Any) -> Any:
        recorded.append(json.loads(request.content))
        return _SDK_HTTPX.Response(
            200, headers={"content-type": "text/event-stream"}, content=ok_sse, request=request
        )

    class _CustomCachingSubclass(AnthropicChat):
        def _send(self, system: str, messages: list[dict[str, Any]], schema: type[BaseModel]):
            response = self._request_message(
                max_tokens=self._max_tokens,
                system=[
                    {
                        "type": "text",
                        "text": system,
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
                messages=messages,
            )
            return self._reply(response)

        @staticmethod
        def _reply(response: Any) -> Any:
            from mvdirector.llm.anthropic_backend import _anthropic_usage
            from mvdirector.llm.base import Reply

            text = "".join(block.text for block in response.content if block.type == "text")
            return Reply(
                text,
                truncated=getattr(response, "stop_reason", None) == "max_tokens",
                usage=_anthropic_usage(response),
            )

    http_client = _SDK_HTTPX.Client(transport=_SDK_HTTPX.MockTransport(_handler))
    sdk_client = anthropic.Anthropic(api_key="test-key", max_retries=0, http_client=http_client)
    sub = _CustomCachingSubclass(model="claude-stream-test", max_tokens=2048, client=sdk_client)
    sub._owned_client = True
    with sub:
        res = sub.complete_json(system="s", content=[text_block("p")], schema=_Reply)

    assert res == _Reply(mood="focused", intensity=0.8)
    assert len(recorded) == 1
    assert recorded[0]["stream"] is True
    assert recorded[0]["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
