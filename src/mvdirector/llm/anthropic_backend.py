# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Anthropic Messages API, through the official SDK."""

from __future__ import annotations

from typing import Any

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

    def _send(self, system: str, messages: list[Message], schema: type[BaseModel]) -> Reply:
        hints = current_request_hints()
        effective_max_tokens = hints.max_tokens or self._max_tokens
        wire_system, wire_messages = self._wire_payload(
            system, messages, cache_system=hints.cache_system
        )
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=effective_max_tokens,
                system=wire_system,
                messages=wire_messages,
            )
        except self._unavailable as exc:
            raise LLMUnavailableError(f"Anthropic API call failed: {exc}") from exc
        except self._api_error as exc:
            if is_quota_error(str(exc)):
                raise LLMQuotaError(
                    f"Anthropic usage or quota limit reached ({exc}). "
                    "Check your Anthropic billing/usage limits, or switch to another provider "
                    "or local Ollama."
                ) from exc
            raise LLMError(f"Anthropic API call failed: {exc}") from exc
        text = "".join(block.text for block in response.content if block.type == "text")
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
