# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Ollama's native chat API.

The OpenAI-compatible endpoint Ollama also offers cannot set the context window per request, and
Ollama's small default window silently drops the start of a long prompt. The native API can, and
it reports how many prompt tokens were actually used, so truncation can be detected.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel

from mvdirector.errors import LLMError
from mvdirector.llm.base import (
    ChatBackend,
    Message,
    Reply,
    TokenUsage,
    blocks_of,
    current_request_hints,
    has_images,
    positive_int,
)
from mvdirector.llm.http import (
    IMAGE_WORDS,
    HttpJSON,
    check_response,
    error_message,
    json_body,
    redact_url,
)

log = logging.getLogger("mvdirector.llm")

DEFAULT_CONTEXT_TOKENS = 16384
_TRUNCATION_MARGIN = 16


def _is_format_error(text: str) -> bool:
    """True for a rejection of the JSON ``format`` option, not of an image's file format."""
    lowered = text.lower()
    return ("format" in lowered or "structured output" in lowered) and "image" not in lowered


def _is_think_error(text: str) -> bool:
    """True when an Ollama server or model rejects the ``think`` payload option."""
    lowered = text.lower()
    return "think" in lowered and any(
        word in lowered for word in ("unsupported", "not support", "invalid", "unknown")
    )


class OllamaChat(ChatBackend):
    def __init__(
        self,
        *,
        model: str,
        max_tokens: int,
        base_url: str,
        http: HttpJSON,
        json_mode: str,
        context_tokens: int | None = None,
    ) -> None:
        self._num_ctx = context_tokens or DEFAULT_CONTEXT_TOKENS
        super().__init__(model=model, max_tokens=max_tokens, context_tokens=self._num_ctx)
        self._url = f"{base_url}/api/chat"
        self._base_url = base_url
        self._http = http
        self._json_mode = json_mode  # "off", "object" or "schema"
        self._disable_think = True

    @staticmethod
    def _wire_messages(system: str, messages: list[Message]) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                wire.append({"role": message["role"], "content": content})
                continue
            # Ollama takes one text field and a separate list of images, so mark where each
            # image sat in the original order.
            texts: list[str] = []
            images: list[str] = []
            for block in blocks_of(content):
                if block["type"] == "image":
                    images.append(block["source"]["data"])
                    texts.append(f"[Image {len(images)}]")
                else:
                    texts.append(block["text"])
            entry: dict[str, Any] = {"role": message["role"], "content": "\n\n".join(texts)}
            if images:
                entry["images"] = images
            wire.append(entry)
        return wire

    def _send(self, system: str, messages: list[Message], schema: type[BaseModel]) -> Reply:
        hints = current_request_hints()
        effective_max_tokens = hints.max_tokens or self._max_tokens
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": self._wire_messages(system, messages),
            "stream": False,
            "options": {"num_ctx": self._num_ctx, "num_predict": effective_max_tokens},
        }
        with self._lock:
            disable_think = self._disable_think
            json_mode = self._json_mode
        if disable_think:
            payload["think"] = False
        if json_mode == "object":
            payload["format"] = "json"
        elif json_mode == "schema":
            payload["format"] = schema.model_json_schema()
        hint = f"Is Ollama running at {redact_url(self._base_url)}? Start it with `ollama serve`."
        images = has_images(messages)
        words = IMAGE_WORDS if images else ()
        response = self._http.post(self._url, payload, unreachable_hint=hint, no_retry_words=words)
        if (
            "think" in payload
            and response.status_code in (400, 501)
            and _is_think_error(response.text)
        ):
            with self._lock:
                self._disable_think = False
            payload.pop("think")
            response = self._http.post(
                self._url, payload, unreachable_hint=hint, no_retry_words=words
            )
        if (
            "format" in payload
            and response.status_code in (400, 501)
            and _is_format_error(response.text)
        ):
            with self._lock:
                first_disable = self._json_mode != "off"
                self._json_mode = "off"
            if first_disable:
                log.warning(
                    "Ollama does not accept this JSON format option (%s); continuing with the "
                    "prompt alone. Set llm.json_mode: off to silence this.",
                    error_message(response),
                )
            payload.pop("format")
            response = self._http.post(
                self._url, payload, unreachable_hint=hint, no_retry_words=words
            )
        check_response(
            response,
            provider="Ollama",
            key_hint="",
            had_images=images,
            not_found_hint=f"Pull the model first with `ollama pull {self._model}`.",
        )
        data = json_body(response, "Ollama")
        used = data.get("prompt_eval_count")
        if isinstance(used, int) and used >= self._num_ctx - _TRUNCATION_MARGIN:
            log.warning(
                "The prompt used %d of %d context tokens, so Ollama probably dropped part of it. "
                "Raise llm.context_tokens (and check the model supports it) or lower "
                "llm.shots_per_request.",
                used,
                self._num_ctx,
            )
        raw_message = data.get("message")
        if raw_message is not None and not isinstance(raw_message, dict):
            raise LLMError(f"Ollama returned an unexpected message field: {raw_message!r}")
        raw_content = raw_message.get("content") if isinstance(raw_message, dict) else None
        if raw_content is None:
            text = ""
        elif isinstance(raw_content, str):
            text = raw_content
        else:
            raise LLMError(f"Ollama returned non-text content: {type(raw_content).__name__}")
        inp_tokens = positive_int(used)
        out_tokens = positive_int(data.get("eval_count"))
        usage = (
            TokenUsage(input_tokens=inp_tokens, output_tokens=out_tokens)
            if (inp_tokens or out_tokens)
            else None
        )
        done_reason = data.get("done_reason")
        return Reply(
            text,
            truncated=done_reason == "length",
            usage=usage,
            finish_reason=done_reason if isinstance(done_reason, str) else None,
        )
