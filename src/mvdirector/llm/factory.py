# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Build the configured backend, with one clear error for each thing that can be misconfigured."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import httpx

from mvdirector.config import LLMConfig
from mvdirector.errors import ConfigError
from mvdirector.llm.anthropic_backend import AnthropicChat
from mvdirector.llm.base import LLMClient
from mvdirector.llm.gemini_backend import GeminiChat
from mvdirector.llm.http import HttpJSON, redact_url, validate_http_base_url
from mvdirector.llm.ollama_backend import OllamaChat
from mvdirector.llm.openai_backend import OpenAIChat

log = logging.getLogger("mvdirector.llm")


@dataclass(frozen=True)
class ProviderInfo:
    key_env: str | None  # default environment variable for the API key
    key_required: bool
    base_url: str | None  # default server address
    json_mode: str  # what json_mode "auto" means for this provider


PROVIDERS: dict[str, ProviderInfo] = {
    "anthropic": ProviderInfo("ANTHROPIC_API_KEY", True, None, "off"),
    "openai": ProviderInfo("OPENAI_API_KEY", True, "https://api.openai.com/v1", "object"),
    "gemini": ProviderInfo(
        "GEMINI_API_KEY", True, "https://generativelanguage.googleapis.com/v1beta", "object"
    ),
    "ollama": ProviderInfo(None, False, "http://localhost:11434", "object"),
    # Servers that speak the OpenAI protocol differ in what they accept, so ask in the prompt.
    "openai_compatible": ProviderInfo(None, False, None, "off"),
}
_GEMINI_FALLBACK_KEY_ENV = "GOOGLE_API_KEY"


def _api_key(
    config: LLMConfig, info: ProviderInfo, environ: Mapping[str, str]
) -> tuple[str | None, str]:
    """The key and a hint telling the user where it should come from."""
    name = config.api_key_env or info.key_env
    used_name = name
    raw_value = environ.get(name, "") if name else ""
    if not raw_value.strip() and config.provider == "gemini" and not config.api_key_env:
        fallback_val = environ.get(_GEMINI_FALLBACK_KEY_ENV, "")
        if fallback_val.strip():
            raw_value = fallback_val
            used_name = _GEMINI_FALLBACK_KEY_ENV
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_value):
        raise ConfigError(
            f"API key in {used_name or 'environment'} must not contain control characters."
        )
    value = raw_value.strip()
    hint = f"Check the {name} environment variable." if name else ""
    wanted = info.key_required or config.api_key_env is not None
    if wanted and not value:
        raise ConfigError(
            f"llm.provider '{config.provider}' needs an API key, but the {name} environment "
            f"variable is not set. Export it, or set llm.api_key_env to the variable you use."
        )
    return (value or None), hint


def _validate_base_url(url: str) -> str:
    return validate_http_base_url(url, field_name="llm.base_url")


def _normalize_base_url(
    config: LLMConfig, info: ProviderInfo, environ: Mapping[str, str]
) -> str | None:
    raw = (config.base_url or environ.get("MVD_LLM_URL", "").strip() or info.base_url or "").strip()
    if not raw:
        return None
    url = raw.rstrip("/")
    if config.provider == "openai_compatible" and url.endswith("/chat/completions"):
        url = url.removesuffix("/chat/completions")
    if config.provider == "ollama":
        if url.endswith("/v1"):
            raise ConfigError(
                "llm.base_url ends in /v1, which is Ollama's OpenAI-compatible endpoint. For "
                "provider 'ollama' use the plain address (http://localhost:11434), or switch "
                "to provider 'openai_compatible'."
            )
        url = url.removesuffix("/api")
    if not url:
        raise ConfigError("llm.base_url must be an http:// or https:// URL with a valid host.")
    return _validate_base_url(url)


_ANTHROPIC_35_RE = re.compile(r"(?:^|[:/._-])claude-3[-.]5(?=$|[:/._-])")
_ANTHROPIC_3_LEGACY_RE = re.compile(r"(?:^|[:/._-])claude-3(?![-.](?:5|7))(?=$|[:/._-])")
_ANTHROPIC_OPUS_4_CAP_RE = re.compile(
    r"(?:^|[:/._-])claude-opus-4(?:[-.](?:0|1|2025\d+)(?=$|[:/._-])|(?=$|[:/@]))"
)
_GEMINI_8K_RE = re.compile(r"(?:^|[:/._-])gemini-(?:1\.5|2\.0)(?=$|[:/._-])")
_OPENAI_32K_RE = re.compile(r"(?:^|[:/._-])(?:o[134]|gpt-(?:4\.1|5|6))(?=$|[:/._-])")
_OPENAI_4K_RE = re.compile(
    r"(?:^|[:/._-])(?:gpt-3\.5|gpt-4-turbo|gpt-4-0|gpt-4o-2024-05-13|gpt-4)(?=$|[:/._-])"
)


def resolve_max_tokens(provider: str, model: str, configured: int | None) -> int:
    """Return configured max_tokens, or infer a safe output-token capacity for the model."""
    if configured is not None:
        return configured
    m = (model or "").strip().lower()
    if provider == "anthropic":
        if _ANTHROPIC_35_RE.search(m):
            return 8192
        if _ANTHROPIC_3_LEGACY_RE.search(m):
            return 4096
        if _ANTHROPIC_OPUS_4_CAP_RE.search(m):
            return 32000
        return 32768
    if provider == "gemini":
        if _GEMINI_8K_RE.search(m):
            return 8192
        return 32768
    if provider == "openai":
        if _OPENAI_32K_RE.search(m):
            return 32768
        if _OPENAI_4K_RE.search(m):
            return 4096
        return 16384
    return 8192


def build_llm(
    config: LLMConfig,
    *,
    environ: Mapping[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] | None = None,
) -> LLMClient | None:
    """Return a client for the configured provider, or None when the LLM is disabled."""
    if not config.enabled:
        return None
    environ = os.environ if environ is None else environ
    info = PROVIDERS[config.provider]
    key, key_hint = _api_key(config, info, environ)
    base_url = _normalize_base_url(config, info, environ)
    json_mode = info.json_mode if config.json_mode == "auto" else config.json_mode
    effective_max_tokens = resolve_max_tokens(config.provider, config.model, config.max_tokens)
    log.debug(
        "LLM: provider=%s model=%s base_url=%s json_mode=%s max_tokens=%d",
        config.provider,
        config.model,
        redact_url(base_url) if base_url else None,
        json_mode,
        effective_max_tokens,
    )

    if config.provider == "anthropic":
        if transport is not None:
            raise ConfigError(
                "Custom httpx transport is not supported for the anthropic provider; "
                "pass a client to AnthropicChat directly."
            )
        return AnthropicChat(
            model=config.model,
            max_tokens=effective_max_tokens,
            api_key=key,
            base_url=base_url,
            timeout=config.timeout_seconds,
            context_tokens=config.context_tokens,
            max_retries=config.max_retries,
        )

    if base_url is None:
        raise ConfigError(f"llm.base_url is required for provider '{config.provider}'.")
    headers = {"Content-Type": "application/json"}
    if config.provider == "gemini" and key:
        headers["x-goog-api-key"] = key
    elif key:
        headers["Authorization"] = f"Bearer {key}"
    http_attempts = (1 + config.max_retries) if config.max_retries is not None else 3
    http = HttpJSON(
        headers=headers,
        timeout=config.timeout_seconds,
        transport=transport,
        sleep=sleep,
        retries=http_attempts,
    )

    if config.provider == "gemini":
        return GeminiChat(
            model=config.model,
            max_tokens=effective_max_tokens,
            base_url=base_url,
            http=http,
            json_mode=json_mode,
            key_hint=key_hint,
            context_tokens=config.context_tokens,
        )
    if config.provider == "ollama":
        return OllamaChat(
            model=config.model,
            max_tokens=effective_max_tokens,
            base_url=base_url,
            http=http,
            json_mode=json_mode,
            context_tokens=config.context_tokens,
        )
    return OpenAIChat(
        provider="OpenAI" if config.provider == "openai" else "The server",
        model=config.model,
        max_tokens=effective_max_tokens,
        base_url=base_url,
        http=http,
        json_mode=json_mode,
        # OpenAI's newer models require max_completion_tokens; other servers know max_tokens.
        token_param="max_completion_tokens" if config.provider == "openai" else "max_tokens",
        key_hint=key_hint,
        context_tokens=config.context_tokens,
        stream=config.stream,
    )
