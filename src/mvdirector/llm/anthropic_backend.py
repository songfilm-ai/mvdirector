# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Anthropic Messages API, through the official SDK."""

from __future__ import annotations

import json
from typing import Any

import httpx
from pydantic import BaseModel

from mvdirector.errors import DependencyMissing, LLMError, LLMQuotaError, LLMUnavailableError
from mvdirector.llm.base import (
    ChatBackend,
    Message,
    Reply,
    TokenUsage,
    blocks_of,
    current_request_hints,
    positive_int,
)
from mvdirector.llm.http import is_quota_error

_MAX_CACHE_BREAKPOINTS = 4
_NON_WIRE_KEYS = frozenset({"cacheable", "detail"})


def _http_error_types() -> tuple[tuple[type[BaseException], ...], tuple[type[BaseException], ...]]:
    """Return ``(timeout_errors, transport_errors)`` across both ``httpx`` and ``httpx2``.

    Anthropic SDK v2+ uses ``httpx2`` while v0.x/v1.x used ``httpx``. Mid-stream SSE read
    timeouts and connection drops bubble out of ``MessageStream`` as raw client exceptions
    rather than ``anthropic.APIError``, so both families are mapped cleanly here.
    """
    timeout_types: list[type[BaseException]] = [httpx.TimeoutException]
    transport_types: list[type[BaseException]] = [httpx.HTTPError, httpx.StreamError]
    try:
        import httpx2
    except ImportError:
        pass
    else:
        for attr, bucket in (
            ("TimeoutException", timeout_types),
            ("HTTPError", transport_types),
            ("StreamError", transport_types),
        ):
            exc_type = getattr(httpx2, attr, None)
            if isinstance(exc_type, type) and issubclass(exc_type, BaseException):
                bucket.append(exc_type)
    return tuple(timeout_types), tuple(transport_types)


def _anthropic_usage(response: Any) -> TokenUsage | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    inp = positive_int(getattr(usage, "input_tokens", None))
    out = positive_int(getattr(usage, "output_tokens", None))
    cached = positive_int(getattr(usage, "cache_read_input_tokens", None))
    cache_creation = positive_int(getattr(usage, "cache_creation_input_tokens", None))
    if not (inp or out or cached or cache_creation):
        return None
    return TokenUsage(
        input_tokens=inp,
        output_tokens=out,
        cached_tokens=cached,
        cache_creation_tokens=cache_creation,
    )


class AnthropicChat(ChatBackend):
    def __init__(
        self,
        *,
        model: str,
        max_tokens: int,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 180.0,
        context_tokens: int | None = None,
        max_retries: int | None = None,
        client: Any = None,
    ) -> None:
        super().__init__(model=model, max_tokens=max_tokens, context_tokens=context_tokens)
        try:
            import anthropic
        except ImportError as exc:
            raise DependencyMissing(
                "The 'anthropic' package is not installed. Install the 'anthropic' extra "
                "(e.g. `pip install 'mvdirector[anthropic]'`) or switch llm.provider in "
                "project.yaml."
            ) from exc

        self._api_error = anthropic.APIError
        # Failures where asking again cannot help: no connection, bad key, unknown model.
        self._unavailable = (
            anthropic.APIConnectionError,
            anthropic.AuthenticationError,
            anthropic.PermissionDeniedError,
            anthropic.NotFoundError,
        )
        anthropic_base = getattr(anthropic, "AnthropicError", None)
        self._sdk_error: tuple[type[BaseException], ...] = (
            (anthropic_base,)
            if isinstance(anthropic_base, type) and issubclass(anthropic_base, BaseException)
            else ()
        )
        self._timeout_error, self._transport_error = _http_error_types()
        self._passthrough_stream_errors: tuple[type[BaseException], ...] = (
            LLMError,
            *self._unavailable,
            *self._timeout_error,
            *self._transport_error,
            self._api_error,
            *self._sdk_error,
        )
        self._owned_client = False
        if client is None:
            options: dict[str, Any] = {"timeout": timeout}
            http_client = None
            default_http_cls = getattr(anthropic, "DefaultHttpxClient", None)
            if callable(default_http_cls):
                http_client = default_http_cls(follow_redirects=False, timeout=timeout)
                options["http_client"] = http_client
            if api_key:
                options["api_key"] = api_key
            if base_url:
                options["base_url"] = base_url
            if max_retries is not None:
                options["max_retries"] = max(0, int(max_retries))
            try:
                client = anthropic.Anthropic(**options)
            except BaseException:
                if http_client is not None:
                    http_client.close()
                raise
            self._owned_client = True
        self._client = client

    def close(self) -> None:
        with self._lock:
            if not self._owned_client:
                return
            self._owned_client = False
        closer = getattr(self._client, "close", None)
        if callable(closer):
            closer()

    @staticmethod
    def _wire_payload(
        system: str,
        messages: list[Message],
        *,
        cache_system: bool,
    ) -> tuple[str | list[dict[str, Any]], list[dict[str, Any]]]:
        breakpoints_used = 0
        if cache_system and system:
            wire_system: str | list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
            breakpoints_used = 1
        else:
            wire_system = system

        wire_messages: list[dict[str, Any]] = []
        eligible_cacheable: list[dict[str, Any]] = []
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                wire_messages.append({"role": message["role"], "content": content})
                continue
            wire_blocks: list[dict[str, Any]] = []
            for block in blocks_of(content):
                clean = {k: v for k, v in block.items() if k not in _NON_WIRE_KEYS}
                if "cache_control" in clean:
                    if breakpoints_used < _MAX_CACHE_BREAKPOINTS:
                        breakpoints_used += 1
                    else:
                        clean.pop("cache_control", None)
                elif block.get("cacheable") and (
                    clean.get("type") != "text" or bool(clean.get("text"))
                ):
                    eligible_cacheable.append(clean)
                wire_blocks.append(clean)
            wire_messages.append({"role": message["role"], "content": wire_blocks})

        remaining = _MAX_CACHE_BREAKPOINTS - breakpoints_used
        if remaining > 0 and eligible_cacheable:
            if len(eligible_cacheable) <= remaining:
                chosen = eligible_cacheable
            elif remaining == 1:
                chosen = [eligible_cacheable[-1]]
            else:
                # Place the final available breakpoint on the last cacheable block so the full
                # static prefix (including trailing reference images) is covered by Anthropic cache.
                chosen = [*eligible_cacheable[: remaining - 1], eligible_cacheable[-1]]
            for target_block in chosen:
                target_block["cache_control"] = {"type": "ephemeral"}
        return wire_system, wire_messages

    def _consume_stream(self, stream: Any) -> Any:
        get_final = stream.get_final_message
        try:
            response = get_final()
        except self._passthrough_stream_errors:
            raise
        except AssertionError as exc:
            raise LLMError("Anthropic API stream ended without a final message.") from exc
        except (
            AttributeError,
            IndexError,
            KeyError,
            RecursionError,
            RuntimeError,
            TypeError,
            UnicodeDecodeError,
            ValueError,
        ) as exc:
            raise LLMError(f"Anthropic API stream returned malformed data: {exc}") from exc
        if response is None:
            raise LLMError("Anthropic API stream ended without a final message.")
        return response

    def _request_message(
        self,
        *,
        max_tokens: int,
        system: str | list[dict[str, Any]],
        messages: list[dict[str, Any]],
    ) -> Any:
        """Send one Messages API request, streaming via ``messages.stream`` when available.

        Using ``messages.stream()`` keeps SSE chunks flowing during long planning replies so
        intermediate reverse proxies do not close idle connections with 504 Gateway Timeout.
        Clients or test doubles without a callable ``messages.stream`` fall back to
        ``messages.create``.
        """
        request_kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
        }
        messages_api = self._client.messages
        stream_fn = getattr(messages_api, "stream", None)
        label = "stream" if callable(stream_fn) else "call"
        try:
            if callable(stream_fn):
                with stream_fn(**request_kwargs) as stream:
                    return self._consume_stream(stream)
            return messages_api.create(**request_kwargs)
        except LLMError:
            raise
        except self._unavailable as exc:
            raise LLMUnavailableError(f"Anthropic API call failed: {exc}") from exc
        except self._timeout_error as exc:
            detail = str(exc).strip() or type(exc).__name__
            raise LLMUnavailableError(f"Anthropic API {label} timed out: {detail}") from exc
        except self._transport_error as exc:
            detail = str(exc).strip() or type(exc).__name__
            raise LLMUnavailableError(f"Anthropic API {label} interrupted: {detail}") from exc
        except self._api_error as exc:
            if is_quota_error(str(exc)):
                raise LLMQuotaError(
                    f"Anthropic usage or quota limit reached ({exc}). "
                    "Check your Anthropic billing/usage limits, or switch to another provider "
                    "or local Ollama."
                ) from exc
            raise LLMError(f"Anthropic API call failed: {exc}") from exc
        except self._sdk_error as exc:
            raise LLMError(f"Anthropic API call failed: {exc}") from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise LLMError(f"Anthropic API stream returned malformed data: {exc}") from exc

    def _send(self, system: str, messages: list[Message], schema: type[BaseModel]) -> Reply:
        hints = current_request_hints()
        effective_max_tokens = hints.max_tokens or self._max_tokens
        wire_system, wire_messages = self._wire_payload(
            system, messages, cache_system=hints.cache_system
        )
        response = self._request_message(
            max_tokens=effective_max_tokens,
            system=wire_system,
            messages=wire_messages,
        )
        content = getattr(response, "content", None)
        if content is None:
            content_blocks: Any = ()
        elif isinstance(content, str | bytes) or not hasattr(content, "__iter__"):
            raise LLMError("Anthropic API returned malformed message content.")
        else:
            content_blocks = content
        text = "".join(
            block.text
            for block in content_blocks
            if getattr(block, "type", None) == "text"
            and isinstance(getattr(block, "text", None), str)
        )
        stop_reason = getattr(response, "stop_reason", None)
        if not text and stop_reason == "refusal":
            raise LLMError("Anthropic refused the request.")
        return Reply(
            text,
            truncated=stop_reason == "max_tokens",
            usage=_anthropic_usage(response),
            refused=stop_reason == "refusal",
            finish_reason=stop_reason if isinstance(stop_reason, str) else None,
        )
