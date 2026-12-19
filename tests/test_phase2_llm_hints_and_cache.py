# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Phase 2 M2A tests: model-agnostic LLM capability hints, backend translations, and caches."""

from __future__ import annotations

import ast
import concurrent.futures
import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image
from pydantic import BaseModel

from mvdirector import api as mvd_api
from mvdirector.bench.config import ModelArm
from mvdirector.bench.telemetry import InstrumentedLLM
from mvdirector.config import LLMConfig
from mvdirector.errors import LLMError
from mvdirector.llm.anthropic_backend import AnthropicChat
from mvdirector.llm.base import (
    ChatBackend,
    ContentBlock,
    Message,
    Reply,
    TokenUsage,
    call_complete_json,
    clear_image_block_cache,
    current_request_hints,
    image_block,
    schema_prompt,
    text_block,
)
from mvdirector.llm.check import clear_ping_cache, ping_llm
from mvdirector.llm.gemini_backend import GeminiChat
from mvdirector.llm.http import HttpJSON
from mvdirector.llm.ollama_backend import OllamaChat
from mvdirector.llm.openai_backend import OpenAIChat
from mvdirector.models import Analysis, AssetKind, AssetStatus
from mvdirector.planning.planner import build_manifest


class _ReplyModel(BaseModel):
    ok: bool


@dataclass
class _RecordedRequest:
    url: str
    headers: dict[str, str]
    body: dict[str, Any]


class _FakeServer:
    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.requests: list[_RecordedRequest] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(
            _RecordedRequest(str(request.url), dict(request.headers), json.loads(request.content))
        )
        if len(self.responses) > 1:
            return self.responses.pop(0)
        return self.responses[0]


@pytest.fixture(autouse=True)
def _reset_caches() -> None:
    clear_image_block_cache()
    clear_ping_cache()


# ---------------------------------------------------------------------------
# R1: Model-agnostic core & default preservation
# ---------------------------------------------------------------------------


def test_core_llm_files_have_no_vendor_sdk_imports_and_preserve_defaults() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "mvdirector"
    prohibited_modules = {"anthropic", "openai", "google", "google.genai", "replicate", "fal"}
    for rel in ("llm/base.py", "llm/check.py", "bench/telemetry.py", "api.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in prohibited_modules, f"{rel} imported {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in prohibited_modules, f"{rel} imported from {node.module}"

    cfg = LLMConfig()
    assert (cfg.provider, cfg.model) == ("ollama", "gemma3:12b")


# ---------------------------------------------------------------------------
# Content block hints & bounded LRU image_block cache
# ---------------------------------------------------------------------------


def test_text_and_image_block_hint_omission_and_validation() -> None:
    assert text_block("hello") == {"type": "text", "text": "hello"}
    assert text_block("hello", cacheable=True) == {
        "type": "text",
        "text": "hello",
        "cacheable": True,
    }

    arr = np.zeros((16, 16, 3), dtype=np.uint8)
    plain = image_block(arr)
    assert "cacheable" not in plain and "detail" not in plain

    low = image_block(arr, cacheable=True, detail="low")
    assert low["cacheable"] is True and low["detail"] == "low"

    auto_block = image_block(arr, detail="auto")
    assert "detail" not in auto_block

    with pytest.raises(ValueError, match="Invalid image detail"):
        image_block(arr, detail="ultra")  # type: ignore[arg-type]


def test_image_block_lru_cache_hits_isolates_copies_invalidates_and_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "frame.png"
    Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(img_path)

    open_calls = 0
    real_open = Image.open

    def counting_open(*args: Any, **kwargs: Any) -> Any:
        nonlocal open_calls
        open_calls += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", counting_open)

    b1 = image_block(img_path, cacheable=False, detail="auto")
    b2 = image_block(img_path, cacheable=True, detail="high")
    assert open_calls == 1
    assert "cacheable" not in b1 and "detail" not in b1
    assert b2["cacheable"] is True and b2["detail"] == "high"
    assert b1["source"]["data"] == b2["source"]["data"]

    # Mutating returned dicts must not corrupt cached entries.
    b2["source"]["data"] = "corrupted"
    b2["cacheable"] = False
    b3 = image_block(img_path, cacheable=True, detail="low")
    assert open_calls == 1
    assert b3["source"]["data"] == b1["source"]["data"]
    assert b3["cacheable"] is True and b3["detail"] == "low"

    # Changing content/mtime/size invalidates the cache key.
    Image.fromarray(np.full((64, 64, 3), 240, dtype=np.uint8)).save(img_path)
    st = img_path.stat()
    os.utime(img_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    b4 = image_block(img_path)
    assert open_calls == 2
    assert b4["source"]["data"] != b1["source"]["data"]

    # Bounded at 128 entries: inserting 130 distinct files evicts oldest.
    clear_image_block_cache()
    open_calls = 0
    paths: list[Path] = []
    for idx in range(130):
        p = tmp_path / f"img_{idx:03d}.png"
        Image.fromarray(np.full((16, 16, 3), idx % 255, dtype=np.uint8)).save(p)
        paths.append(p)
        image_block(p)
    assert open_calls == 130
    image_block(paths[-1])  # still cached
    assert open_calls == 130
    image_block(paths[0])  # evicted
    assert open_calls == 131


def test_image_block_cache_thread_safety(tmp_path: Path) -> None:
    paths = []
    for idx in range(6):
        p = tmp_path / f"t_{idx}.png"
        Image.fromarray(np.full((24, 24, 3), idx * 30, dtype=np.uint8)).save(p)
        paths.append(p)

    def _worker(i: int) -> str:
        blk = image_block(paths[i % len(paths)], cacheable=(i % 2 == 0), detail="low")
        return str(blk["source"]["data"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(48)))
    assert len(results) == 48 and all(results)


# ---------------------------------------------------------------------------
# _RequestHints thread-local context, 3-arg _send, and call_complete_json
# ---------------------------------------------------------------------------


def test_chat_backend_preserves_3arg_send_and_thread_local_hints() -> None:
    seen_hints: list[tuple[bool, int | None, str | None]] = []

    class _ThreeArgSubclass(ChatBackend):
        def __init__(self, *, fail: bool = False) -> None:
            super().__init__(model="m", max_tokens=500)
            self._fail = fail

        def _send(self, system: str, messages: list[Message], schema: type[BaseModel]) -> Reply:
            hints = current_request_hints()
            seen_hints.append((hints.cache_system, hints.max_tokens, hints.reasoning_effort))
            if self._fail:
                raise LLMError("boom")
            return Reply('{"ok": true}')

    backend = _ThreeArgSubclass()
    res = backend.complete_json(
        system="sys",
        content=[text_block("hi")],
        schema=_ReplyModel,
        cache_system=True,
        max_tokens=128,
        reasoning_effort="low",
    )
    assert res.ok is True
    assert seen_hints == [(True, 128, "low")]
    # Hints popped cleanly after exit.
    assert (
        current_request_hints().cache_system,
        current_request_hints().max_tokens,
        current_request_hints().reasoning_effort,
    ) == (False, None, None)

    failing = _ThreeArgSubclass(fail=True)
    with pytest.raises(LLMError, match="boom"):
        failing.complete_json(
            system="sys",
            content=[text_block("hi")],
            schema=_ReplyModel,
            cache_system=True,
            max_tokens=64,
            reasoning_effort="none",
        )
    assert (
        current_request_hints().cache_system,
        current_request_hints().max_tokens,
        current_request_hints().reasoning_effort,
    ) == (False, None, None)

    with pytest.raises(LLMError, match="positive integer"):
        backend.complete_json(
            system="s", content=[text_block("h")], schema=_ReplyModel, max_tokens=0
        )
    with pytest.raises(LLMError, match="Invalid reasoning_effort"):
        backend.complete_json(
            system="s",
            content=[text_block("h")],
            schema=_ReplyModel,
            reasoning_effort="max",  # type: ignore[arg-type]
        )


def test_call_complete_json_filters_unsupported_kwargs_for_legacy_mocks() -> None:
    class _LegacyMock:
        def __init__(self) -> None:
            self.calls = 0

        def complete_json(
            self, *, system: str, content: list[ContentBlock], schema: type[BaseModel]
        ) -> BaseModel:
            self.calls += 1
            return schema(ok=True)

    class _ModernMock:
        def __init__(self) -> None:
            self.last_kwargs: dict[str, Any] = {}

        def complete_json(
            self,
            *,
            system: str,
            content: list[ContentBlock],
            schema: type[BaseModel],
            cache_system: bool = False,
            max_tokens: int | None = None,
            reasoning_effort: str | None = None,
        ) -> BaseModel:
            self.last_kwargs = {
                "cache_system": cache_system,
                "max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort,
            }
            return schema(ok=True)

    legacy = _LegacyMock()
    assert (
        call_complete_json(
            legacy,
            system="s",
            content=[text_block("x")],
            schema=_ReplyModel,
            cache_system=True,
            max_tokens=64,
            reasoning_effort="none",
        ).ok
        is True
    )
    assert legacy.calls == 1

    modern = _ModernMock()
    assert (
        call_complete_json(
            modern,
            system="s",
            content=[text_block("x")],
            schema=_ReplyModel,
            cache_system=True,
            max_tokens=64,
            reasoning_effort="none",
        ).ok
        is True
    )
    assert modern.last_kwargs == {
        "cache_system": True,
        "max_tokens": 64,
        "reasoning_effort": "none",
    }

    # InstrumentedLLM also forwards hints cleanly.
    arm = ModelArm(id="X", label="x", provider="openai", model="m")
    inst = InstrumentedLLM(modern, arm)  # type: ignore[arg-type]
    call_complete_json(
        inst,
        system="s",
        content=[text_block("x")],
        schema=_ReplyModel,
        cache_system=True,
        max_tokens=99,
        reasoning_effort="low",
    )
    assert modern.last_kwargs == {
        "cache_system": True,
        "max_tokens": 99,
        "reasoning_effort": "low",
    }


# ---------------------------------------------------------------------------
# Schema deduplication under json_mode="schema" and fallback
# ---------------------------------------------------------------------------


def test_schema_prompt_and_backend_schema_deduplication_with_fallback() -> None:
    short = schema_prompt("Base instructions.", _ReplyModel, include_schema=False)
    assert "Reply with a single JSON object and nothing else." in short
    assert "JSON Schema:" not in short

    full = schema_prompt("Base instructions.", _ReplyModel, include_schema=True)
    assert "JSON Schema:" in full

    # OpenAI json_mode="schema" omits duplicate JSON Schema dump.
    server = _FakeServer(
        httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}]},
        )
    )
    with HttpJSON(headers={}, timeout=5.0, transport=server.transport()) as http:
        oa = OpenAIChat(
            provider="OpenAI",
            model="m",
            max_tokens=200,
            base_url="http://localhost:1234/v1",
            http=http,
            json_mode="schema",
            token_param="max_tokens",
            key_hint="",
        )
        assert oa.complete_json(system="Sys", content=[text_block("go")], schema=_ReplyModel).ok
        sys_msg = server.requests[0].body["messages"][0]["content"]
        assert "JSON Schema:" not in sys_msg
        assert server.requests[0].body["response_format"]["type"] == "json_schema"

    # When backend falls back off json_mode="schema" on attempt 0 (invalid JSON after fallback),
    # attempt 1 injects the full schema in system!
    fallback_server = _FakeServer(
        httpx.Response(400, json={"error": {"message": "'json_schema' is unsupported"}}),
        httpx.Response(
            200, json={"choices": [{"message": {"content": "not json"}, "finish_reason": "stop"}]}
        ),
        httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}]},
        ),
    )
    with HttpJSON(headers={}, timeout=5.0, transport=fallback_server.transport()) as http:
        oa2 = OpenAIChat(
            provider="The server",
            model="m",
            max_tokens=200,
            base_url="http://localhost:1234/v1",
            http=http,
            json_mode="schema",
            token_param="max_tokens",
            key_hint="",
        )
        assert oa2.complete_json(system="Sys", content=[text_block("go")], schema=_ReplyModel).ok
        assert "JSON Schema:" not in fallback_server.requests[0].body["messages"][0]["content"]
        assert "JSON Schema:" in fallback_server.requests[2].body["messages"][0]["content"]

    # Gemini does not send responseSchema natively, so schema stays in system even if mode="schema".
    gem_server = _FakeServer(
        httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": '{"ok": true}'}]}, "finishReason": "STOP"}
                ]
            },
        )
    )
    with HttpJSON(headers={}, timeout=5.0, transport=gem_server.transport()) as http:
        gem = GeminiChat(
            model="gemini-test",
            max_tokens=200,
            base_url="https://example.test/v1beta",
            http=http,
            json_mode="schema",
            key_hint="GEMINI_API_KEY",
        )
        assert gem.complete_json(system="Sys", content=[text_block("go")], schema=_ReplyModel).ok
        assert (
            "JSON Schema:" in gem_server.requests[0].body["systemInstruction"]["parts"][0]["text"]
        )


# ---------------------------------------------------------------------------
# Backend wire translations: Anthropic, OpenAI, Gemini, Ollama
# ---------------------------------------------------------------------------


def test_anthropic_wire_cache_control_breakpoints_max_tokens_and_usage() -> None:
    class _FakeAnthropic:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.messages = self

        def create(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text='{"ok": true}')],
                stop_reason="end_turn",
                usage=SimpleNamespace(
                    input_tokens=100,
                    output_tokens=20,
                    cache_read_input_tokens=40,
                    cache_creation_input_tokens=80,
                ),
            )

    fake = _FakeAnthropic()
    backend = AnthropicChat(model="claude-test", max_tokens=2000, client=fake)
    tel: list[Any] = []
    backend.set_telemetry_hook(tel.append)

    blocks = [
        text_block("prefix 1", cacheable=True),
        image_block(np.zeros((8, 8, 3), dtype=np.uint8), cacheable=True, detail="low"),
        text_block("prefix 3", cacheable=True),
        text_block("prefix 4 (exceeds 4 total with system)", cacheable=True),
        text_block("dynamic"),
    ]
    res = backend.complete_json(
        system="Static sys",
        content=blocks,
        schema=_ReplyModel,
        cache_system=True,
        max_tokens=333,
    )
    assert res.ok is True
    call = fake.calls[0]
    assert call["max_tokens"] == 333
    assert isinstance(call["system"], list)
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}

    wire_blocks = call["messages"][0]["content"]
    for wb in wire_blocks:
        assert "cacheable" not in wb and "detail" not in wb
    # System took 1 breakpoint; with 3 remaining breakpoints across 4 cacheable blocks,
    # the first 2 and the final cacheable block (index 3) receive cache_control so the
    # entire static prefix is cached.
    assert wire_blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert wire_blocks[1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in wire_blocks[2]
    assert wire_blocks[3]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in wire_blocks[4]
    # Caller blocks must not be mutated.
    assert blocks[0]["cacheable"] is True and "cache_control" not in blocks[0]

    assert tel[0].usage == TokenUsage(
        input_tokens=100,
        output_tokens=20,
        cached_tokens=40,
        cache_creation_tokens=80,
    )
    # Caller-supplied cost_estimator hook computes external cost from raw token usage.
    arm = ModelArm(id="A", label="Test", provider="anthropic", model="test-model")
    recorded = []

    class _FakeInner:
        def set_telemetry_hook(self, cb):
            self._cb = cb

        def emit(self):
            self._cb(tel[0])

    inner = _FakeInner()
    inst = InstrumentedLLM(
        inner,  # type: ignore[arg-type]
        arm,
        cost_estimator=lambda u, _m, _p: (
            (
                u.input_tokens * 4.0
                + u.cached_tokens * 0.4
                + u.cache_creation_tokens * 5.0
                + u.output_tokens * 20.0
            )
            / 1_000_000.0
        ),
    )
    inner.emit()
    recorded = inst.records
    assert len(recorded) == 1
    assert recorded[0].estimated_cost == pytest.approx(
        (100 * 4.0 + 40 * 0.4 + 80 * 5.0 + 20 * 20.0) / 1_000_000.0
    )


def test_openai_wire_detail_strips_hints_and_overrides_max_tokens() -> None:
    server = _FakeServer(
        httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}]},
        )
    )
    with HttpJSON(headers={}, timeout=5.0, transport=server.transport()) as http:
        oa = OpenAIChat(
            provider="OpenAI",
            model="m",
            max_tokens=2048,
            base_url="https://api.openai.com/v1",
            http=http,
            json_mode="object",
            token_param="max_completion_tokens",
            key_hint="OPENAI_API_KEY",
        )
        img_low = image_block(np.zeros((8, 8, 3), dtype=np.uint8), cacheable=True, detail="low")
        img_auto = image_block(np.zeros((8, 8, 3), dtype=np.uint8), detail="auto")
        res = oa.complete_json(
            system="sys",
            content=[text_block("hi", cacheable=True), img_low, img_auto],
            schema=_ReplyModel,
            cache_system=True,
            max_tokens=128,
        )
        assert res.ok is True
        body = server.requests[0].body
        assert body["max_completion_tokens"] == 128
        parts = body["messages"][1]["content"]
        assert parts[0] == {"type": "text", "text": "hi"}
        assert parts[1]["image_url"]["detail"] == "low"
        assert "cacheable" not in parts[1] and "detail" not in parts[1]
        assert "detail" not in parts[2]["image_url"]


@pytest.mark.parametrize(
    ("effort", "expected_budget"),
    [("none", 0), ("low", 256), ("medium", 1024), ("high", 4096)],
)
def test_gemini_wire_reasoning_effort_max_tokens_and_strips_hints(
    effort: str, expected_budget: int
) -> None:
    server = _FakeServer(
        httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": '{"ok": true}'}]}, "finishReason": "STOP"}
                ]
            },
        )
    )
    with HttpJSON(headers={}, timeout=5.0, transport=server.transport()) as http:
        gem = GeminiChat(
            model="gemini-test",
            max_tokens=8192,
            base_url="https://example.test/v1beta",
            http=http,
            json_mode="object",
            key_hint="GEMINI_API_KEY",
        )
        res = gem.complete_json(
            system="sys",
            content=[
                text_block("hi", cacheable=True),
                image_block(np.zeros((8, 8, 3), dtype=np.uint8), cacheable=True, detail="high"),
            ],
            schema=_ReplyModel,
            max_tokens=256,
            reasoning_effort=effort,  # type: ignore[arg-type]
        )
        assert res.ok is True
        body = server.requests[0].body
        assert body["generationConfig"]["maxOutputTokens"] == 256
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": expected_budget}
        parts = body["contents"][0]["parts"]
        assert parts[0] == {"text": "hi"}
        assert set(parts[1].keys()) == {"inlineData"}


def test_gemini_thinking_config_400_fallback_on_initial_request() -> None:
    server = _FakeServer(
        httpx.Response(400, json={"error": {"message": "Unknown field thinkingConfig"}}),
        httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": '{"ok": true}'}]}, "finishReason": "STOP"}
                ]
            },
        ),
    )
    with HttpJSON(headers={}, timeout=5.0, transport=server.transport()) as http:
        gem = GeminiChat(
            model="gemini-test",
            max_tokens=4096,
            base_url="https://example.test/v1beta",
            http=http,
            json_mode="object",
            key_hint="GEMINI_API_KEY",
        )
        res = gem.complete_json(
            system="sys",
            content=[text_block("hi")],
            schema=_ReplyModel,
            max_tokens=150,
            reasoning_effort="none",
        )
        assert res.ok is True
        assert "thinkingConfig" in server.requests[0].body["generationConfig"]
        assert "thinkingConfig" not in server.requests[1].body["generationConfig"]


def test_ollama_strips_hints_and_honors_max_tokens() -> None:
    server = _FakeServer(
        httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": '{"ok": true}'}, "done": True},
        )
    )
    with HttpJSON(headers={}, timeout=5.0, transport=server.transport()) as http:
        ol = OllamaChat(
            model="gemma3:12b",
            max_tokens=4096,
            base_url="http://localhost:11434",
            http=http,
            json_mode="object",
        )
        res = ol.complete_json(
            system="sys",
            content=[
                text_block("hi", cacheable=True),
                image_block(np.zeros((8, 8, 3), dtype=np.uint8), cacheable=True, detail="high"),
            ],
            schema=_ReplyModel,
            max_tokens=111,
            reasoning_effort="none",
        )
        assert res.ok is True
        body = server.requests[0].body
        assert body["options"]["num_predict"] == 111
        assert "cacheable" not in str(body["messages"]) and "detail" not in str(body["messages"])


# ---------------------------------------------------------------------------
# ping_llm TTL cache & api.generate 0-shot skip
# ---------------------------------------------------------------------------


def test_ping_llm_ttl_cache_force_expiry_and_hint_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ConfiguredClient:
        def __init__(self, model: str = "m1", url: str = "http://x", provider: str = "p") -> None:
            self._model = model
            self._url = url
            self._provider = provider
            self.calls: list[dict[str, Any]] = []

        def complete_json(
            self,
            *,
            system: str,
            content: list[ContentBlock],
            schema: type[BaseModel],
            max_tokens: int | None = None,
            reasoning_effort: str | None = None,
        ) -> BaseModel:
            self.calls.append({"max_tokens": max_tokens, "reasoning_effort": reasoning_effort})
            return schema(ok=True, word="ready")

    now = [100.0]
    monkeypatch.setattr("mvdirector.llm.check.time.monotonic", lambda: now[0])

    c1 = _ConfiguredClient()
    c2 = _ConfiguredClient()
    ping_llm(c1)  # type: ignore[arg-type]
    ping_llm(c2)  # type: ignore[arg-type]  # hits warm TTL cache across rebuilt clients
    assert len(c1.calls) == 1 and len(c2.calls) == 0
    assert c1.calls[0] == {"max_tokens": 64, "reasoning_effort": "none"}

    ping_llm(c2, force=True)  # type: ignore[arg-type]
    assert len(c2.calls) == 1

    now[0] += 301.0  # past default 300s TTL
    ping_llm(c2)  # type: ignore[arg-type]
    assert len(c2.calls) == 2

    # Failures are never cached.
    class _FailingClient(_ConfiguredClient):
        def complete_json(self, **kwargs: Any) -> BaseModel:
            self.calls.append(kwargs)
            raise LLMError("down")

    bad = _FailingClient(model="bad-model")
    with pytest.raises(LLMError, match="down"):
        ping_llm(bad)  # type: ignore[arg-type]
    with pytest.raises(LLMError, match="down"):
        ping_llm(bad)  # type: ignore[arg-type]
    assert len(bad.calls) == 2


def test_api_generate_skips_ping_llm_when_zero_shots_need_work(
    project: Any, analysis: Analysis, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = project.config
    config.llm.enabled = True
    config.llm.provider = "ollama"
    config.llm.model = "some-model"
    config.qc.vision_enabled = False
    config.qc.on_missing_dependency = "skip"
    (project.root / "project.yaml").write_text(config.model_dump_json(), encoding="utf-8")

    manifest = build_manifest(config, analysis, "lyrics", "style", llm=None)
    for shot in manifest.shots:
        shot.still.status = AssetStatus.PASSED
    project.save_manifest(manifest)

    ping_calls: list[Any] = []
    monkeypatch.setattr("mvdirector.api.ping_llm", lambda client: ping_calls.append(client))

    class _NoOpComfy:
        def ping(self) -> None:
            return None

    class _NoOpProvider:
        def lease(self, _project: Any) -> Any:
            from contextlib import nullcontext

            return nullcontext(_NoOpComfy())

    res = mvd_api.generate(
        project.root,
        [AssetKind.STILL],
        skip_preflight=True,
        comfy_provider=_NoOpProvider(),  # type: ignore[arg-type]
    )
    assert res.manifest is not None
    assert ping_calls == []
