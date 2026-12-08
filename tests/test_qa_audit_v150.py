# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for QA Audit v1.5.0 findings across LLM, QC, upscale, store, runner, and MCP."""

from __future__ import annotations

import json
import os
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image
from pydantic import BaseModel, ValidationError

from mvdirector import api, media
from mvdirector.bench.telemetry import InstrumentedLLM, ModelArm
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.workflow import OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.errors import ComfyCancelledError, LLMError, MediaToolError
from mvdirector.generation import candidates as candidates_mod
from mvdirector.generation import upscale as upscale_mod
from mvdirector.generation.runner import RunBudget
from mvdirector.llm.anthropic_backend import AnthropicChat
from mvdirector.llm.base import CallTelemetry, call_complete_json, text_block
from mvdirector.llm.check import clear_ping_cache, ping_llm
from mvdirector.llm.gemini_backend import GeminiChat
from mvdirector.llm.http import HttpJSON
from mvdirector.llm.openai_backend import OpenAIChat
from mvdirector.mcp.jobs import JobManager
from mvdirector.models import UpscaleWindow
from mvdirector.qc.vision import FaceIdentityBatchVerdict, VisionJudge
from mvdirector.store import LocalStateStore
from tests.conftest import WORKFLOW_GRAPH


class _PingSchema(BaseModel):
    ok: bool
    word: str = ""


def test_ping_llm_cache_isolates_credentials_base_urls_and_instrumented_wrappers() -> None:
    clear_ping_cache()
    calls: list[str] = []

    def _make_handler(valid_key: str):
        def _handler(request: httpx.Request) -> httpx.Response:
            auth = request.headers.get("authorization", "")
            calls.append(auth)
            if auth != f"Bearer {valid_key}":
                return httpx.Response(401, json={"error": {"message": "invalid api key"}})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"ok": true, "word": "ready"}'}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                },
            )

        return _handler

    good_http = HttpJSON(
        headers={"Authorization": "Bearer sk-good"},
        timeout=5.0,
        transport=httpx.MockTransport(_make_handler("sk-good")),
    )
    bad_http = HttpJSON(
        headers={"Authorization": "Bearer sk-revoked"},
        timeout=5.0,
        transport=httpx.MockTransport(_make_handler("sk-good")),
    )
    good = OpenAIChat(
        provider="OpenAI",
        model="test-model",
        max_tokens=512,
        base_url="http://llm.local/v1",
        http=good_http,
        json_mode="object",
        token_param="max_tokens",
        key_hint="OPENAI_API_KEY",
    )
    bad = OpenAIChat(
        provider="OpenAI",
        model="test-model",
        max_tokens=512,
        base_url="http://llm.local/v1",
        http=bad_http,
        json_mode="object",
        token_param="max_tokens",
        key_hint="OPENAI_API_KEY",
    )
    try:
        # Wrapped in InstrumentedLLM with valid key -> cached for that key only.
        arm = ModelArm(id="arm1", label="Arm 1", provider="openai", model="test-model")
        ping_llm(InstrumentedLLM(good, arm))
        ping_llm(good)  # hits cache even when unwrapped
        assert len(calls) == 1

        # Second client with same model/url/provider but invalid key MUST NOT hit cache!
        with pytest.raises(LLMError):
            ping_llm(InstrumentedLLM(bad, arm))
        assert len(calls) == 2

        # Boolean ttl_seconds=True is rejected as a bool (treated as ttl=0, forcing real ping).
        ping_llm(good, ttl_seconds=True)  # type: ignore[arg-type]
        assert len(calls) == 3
    finally:
        good_http.close()
        bad_http.close()
        clear_ping_cache()


def test_gemini_thinking_only_model_widens_max_tokens_when_budget_zero_rejected() -> None:
    clear_ping_cache()
    seen_configs: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        gen_cfg = dict(body.get("generationConfig", {}))
        seen_configs.append(gen_cfg)
        if "thinkingConfig" in gen_cfg:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Budget 0 is invalid. This model only works in thinking mode."
                    }
                },
            )
        # Verify maxOutputTokens was widened beyond 64 so thoughts do not starve output!
        assert gen_cfg["maxOutputTokens"] >= 1024
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": '{"ok": true, "word": "ready"}'}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 12,
                    "thoughtsTokenCount": 320,
                },
            },
        )

    gem_http = HttpJSON(
        headers={"x-goog-api-key": "gem-key"},
        timeout=5.0,
        transport=httpx.MockTransport(_handler),
    )
    client = GeminiChat(
        model="test-thinking-model",
        max_tokens=2048,
        base_url="https://generativelanguage.googleapis.com/v1beta",
        http=gem_http,
        json_mode="object",
        key_hint="GEMINI_API_KEY",
    )
    try:
        ping_llm(client, force=True)
        assert len(seen_configs) == 2
        assert seen_configs[0]["maxOutputTokens"] == 64
        assert seen_configs[1]["maxOutputTokens"] == 1088
    finally:
        gem_http.close()
        clear_ping_cache()


def test_openai_schema_400_fallback_reinjects_json_schema_and_retries_reasoning_truncation() -> (
    None
):
    seen_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_payloads.append(body)
        if "response_format" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "response_format json_schema is not supported"}},
            )
        if body.get("max_completion_tokens") == 64:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 64,
                        "completion_tokens_details": {"reasoning_tokens": 64},
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": '{"ok": true, "word": "ready"}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            },
        )

    oa_http = HttpJSON(
        headers={"Authorization": "Bearer sk-test"},
        timeout=5.0,
        transport=httpx.MockTransport(_handler),
    )
    client = OpenAIChat(
        provider="OpenAI",
        model="o3-mini",
        max_tokens=4096,
        base_url="http://compat.local/v1",
        http=oa_http,
        json_mode="schema",
        token_param="max_completion_tokens",
        key_hint="OPENAI_API_KEY",
    )
    telemetry: list[CallTelemetry] = []
    client.set_telemetry_hook(telemetry.append)
    try:
        res = call_complete_json(
            client,
            system="Follow instructions.",
            content=[text_block("Say ready")],
            schema=_PingSchema,
            max_tokens=64,
        )
        assert res.ok is True
        assert len(seen_payloads) == 3
        assert seen_payloads[0]["max_completion_tokens"] == 64
        # Fallback retry after 400 re-injected the JSON Schema into the system prompt!
        sys_msg = seen_payloads[1]["messages"][0]["content"]
        assert "JSON Schema:" in sys_msg
        assert '"properties"' in sys_msg
        # Reasoning truncation at 64 tokens automatically widened to 1088 and summed billed usage!
        assert seen_payloads[2]["max_completion_tokens"] == 1088
        assert len(telemetry) == 1
        assert telemetry[0].usage.input_tokens == 24
        assert telemetry[0].usage.output_tokens == 72
        assert telemetry[0].usage.thoughts_tokens == 64
    finally:
        oa_http.close()

    # Streamed mode (stream=True) must also widen on reasoning truncation and sum billed usage.
    stream_payloads: list[dict[str, Any]] = []

    def _stream_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        stream_payloads.append(body)
        if body.get("max_completion_tokens") == 64:
            sse = (
                'data: {"choices":[{"delta":{"content":""},"finish_reason":"length"}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":15,"completion_tokens":64,'
                '"completion_tokens_details":{"reasoning_tokens":64}}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse.encode()
            )
        sse_ok = (
            'data: {"choices":[{"delta":{"content":"{\\"ok\\": true, \\"word\\": \\"streamed\\"}"},'
            '"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":15,"completion_tokens":10,'
            '"completion_tokens_details":{"reasoning_tokens":4}}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse_ok.encode()
        )

    stream_http = HttpJSON(
        headers={"Authorization": "Bearer sk-stream"},
        timeout=5.0,
        transport=httpx.MockTransport(_stream_handler),
    )
    stream_client = OpenAIChat(
        provider="OpenAI",
        model="o3-mini",
        max_tokens=4096,
        base_url="http://compat.local/v1",
        http=stream_http,
        json_mode="object",
        token_param="max_completion_tokens",
        key_hint="OPENAI_API_KEY",
        stream=True,
    )
    stream_telemetry: list[CallTelemetry] = []
    stream_client.set_telemetry_hook(stream_telemetry.append)
    try:
        stream_res = call_complete_json(
            stream_client,
            system="Follow instructions.",
            content=[text_block("Say streamed")],
            schema=_PingSchema,
            max_tokens=64,
        )
        assert stream_res.ok is True
        assert stream_res.word == "streamed"
        assert [p["max_completion_tokens"] for p in stream_payloads] == [64, 1088]
        assert len(stream_telemetry) == 1
        assert stream_telemetry[0].usage.input_tokens == 30
        assert stream_telemetry[0].usage.output_tokens == 74
        assert stream_telemetry[0].usage.thoughts_tokens == 68
    finally:
        stream_http.close()


def test_judge_face_identity_batch_scales_max_tokens_with_crop_count(tmp_path: Path) -> None:
    ref_path = tmp_path / "ref.png"
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(ref_path)
    crops = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(12)]
    captured_max_tokens: list[int | None] = []

    class _StubLLM:
        def complete_json(self, system: str, content: Any, schema: Any, **kwargs: Any) -> Any:
            captured_max_tokens.append(kwargs.get("max_tokens"))
            return FaceIdentityBatchVerdict.model_validate(
                {
                    "verdicts": [
                        {"index": i + 1, "same_person": 0.9, "reason": "matching jawline"}
                        for i in range(len(crops))
                    ]
                }
            )

    judge = VisionJudge(_StubLLM())  # type: ignore[arg-type]
    verdicts = judge.judge_face_identity_batch(crops, [ref_path])
    assert len(verdicts) == 12
    assert captured_max_tokens == [12 * 160]


def test_anthropic_wire_payload_places_final_breakpoint_on_last_cacheable_block() -> None:
    blocks = [
        text_block("b0", cacheable=True),
        text_block("b1", cacheable=True),
        text_block("b2", cacheable=True),
        text_block("b3", cacheable=True),
        text_block("b4", cacheable=True),
        text_block("dynamic tail", cacheable=False),
    ]
    _, wire_msgs = AnthropicChat._wire_payload(
        "sys", [{"role": "user", "content": blocks}], cache_system=True
    )
    wb = wire_msgs[0]["content"]
    cached_indices = [i for i, b in enumerate(wb) if "cache_control" in b]
    # 1 system + 3 message breakpoints -> indices [0, 1, 4] so block 4 covers entire static prefix.
    assert cached_indices == [0, 1, 4]


def test_local_state_store_never_steals_live_same_host_pid_after_sleep_and_unlinks_hb_first(
    tmp_path: Path,
) -> None:
    store = LocalStateStore(tmp_path)
    now = 1_700_000_000.0
    now_dt = datetime.fromtimestamp(now, tz=timezone.utc)

    # Live local PID (>1) on same hostname with stale wall-clock heartbeat (simulated laptop sleep)
    # MUST NOT be declared stale!
    assert not store._is_stale_lock_info(
        {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started": (now_dt - timedelta(hours=4)).isoformat(),
            "heartbeat": (now_dt - timedelta(minutes=45)).isoformat(),
        },
        now=now,
    )

    # Container PID 1 with expired heartbeat still expires via heartbeat TTL.
    assert store._is_stale_lock_info(
        {
            "pid": 1,
            "host": "other-container",
            "started": (now_dt - timedelta(minutes=20)).isoformat(),
            "heartbeat": (now_dt - timedelta(minutes=10)).isoformat(),
        },
        now=now,
    )

    with store.lock():
        assert store.lock_path.is_file()
    assert not store.lock_path.exists()
    assert not (tmp_path / ".run.lock.heartbeat").exists()


def test_mcp_job_manager_scopes_idempotency_key_by_project_and_stage() -> None:
    mgr = JobManager()
    s1 = mgr.submit("generate", "/proj_a", lambda _ctx: "gen_a", idempotency_key="req-1")
    s2 = mgr.submit("upscale", "/proj_a", lambda _ctx: "up_a", idempotency_key="req-1")
    s3 = mgr.submit("generate", "/proj_b", lambda _ctx: "gen_b", idempotency_key="req-1")
    s1_dup = mgr.submit("generate", "/proj_a", lambda _ctx: "gen_a2", idempotency_key="req-1")

    assert s1["job_id"] == s1_dup["job_id"]
    assert len({s1["job_id"], s2["job_id"], s3["job_id"]}) == 3
    for jid in (s1["job_id"], s2["job_id"], s3["job_id"]):
        snap = mgr.wait(jid, timeout=2.0)
        assert snap["status"] == "succeeded"


def test_upscale_window_and_media_with_window_reject_booleans(tmp_path: Path) -> None:
    for field in ("start_frame", "frames", "margin_head", "margin_tail", "source_fps"):
        kwargs: dict[str, Any] = {
            "start_frame": 0,
            "frames": 24,
            "margin_head": 0,
            "margin_tail": 0,
            "source_fps": 24.0,
            field: True,
        }
        with pytest.raises(ValidationError):
            UpscaleWindow(**kwargs)

    with pytest.raises(MediaToolError, match="Invalid trim window"):
        media.with_window(tmp_path / "x.mp4", tmp_path, True, 10)  # type: ignore[arg-type]
    with pytest.raises(MediaToolError, match="Invalid trim window"):
        media.with_window(tmp_path / "x.mp4", tmp_path, 0, True)  # type: ignore[arg-type]


def test_candidates_and_upscale_refund_budget_on_cancel_and_seed_ref_acquires_lock(
    project, sample_png, tmp_path: Path
) -> None:
    cancel_ev = threading.Event()

    def _cancelling_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/prompt":
            cancel_ev.set()
            return httpx.Response(200, json={"prompt_id": "p1"})
        if request.url.path == "/interrupt" or request.url.path == "/queue":
            return httpx.Response(200, json={})
        if request.url.path.startswith("/history/"):
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"name": "u0", "subfolder": ""})

    tpl = WorkflowTemplate(
        "t2i",
        WorkflowBindings(
            workflow="graph.api.json",
            inputs={
                "positive_prompt": [{"node": "1", "field": "text"}],
                "seed": [{"node": "2", "field": "seed"}],
            },
            required=["positive_prompt", "seed"],
            output=OutputSpec(node="9", extensions=[".png"]),
        ),
        WORKFLOW_GRAPH,
    )
    budget = RunBudget(10)
    client = ComfyClient(
        project.config.comfy,
        transport=httpx.MockTransport(_cancelling_handler),
        sleep=lambda _: None,
    )
    try:
        with pytest.raises(ComfyCancelledError):
            candidates_mod.render_candidate_batch(
                comfy=client,
                template=tpl,
                base_params={"positive_prompt": "test"},
                base_seed=1,
                count=1,
                folder=tmp_path / "cands",
                prefix="cand",
                label="Reference",
                cancel_event=cancel_ev,
                budget=budget,
            )
        assert budget.used == 0

        cancel_ev.clear()
        budget_up = RunBudget(10)
        with pytest.raises(ComfyCancelledError):
            upscale_mod._run_client(
                client,
                tpl.render({"positive_prompt": "test", "seed": 1}),
                tpl.bindings.output,
                tmp_path / "out.png",
                None,
                cancel_event=cancel_ev,
                caller_cancel_event=cancel_ev,
                budget=budget_up,
            )
        assert budget_up.used == 0
    finally:
        client.close()

    # Verify api.seed_reference_from_photos(mode="generate", lock=False) acquires run_lock().
    from mvdirector.planning.planner import build_manifest
    from mvdirector.project import Project
    from tests.conftest import FakeComfy, MemoryState

    mem = MemoryState()
    project.config.llm.enabled = False
    manifest = build_manifest(
        project.config,
        api.open_project(project.root).config and mem.analysis
        if mem.analysis
        else _build_test_analysis(),
        "lyrics",
        "style",
        llm=None,
    )
    manifest.character.appearance = "singer in jacket"
    mem.save_manifest(manifest)
    custom = Project(project.root, project.config, state=mem)
    photo = tmp_path / "seed_photo.png"
    photo.write_bytes(sample_png)
    fake = FakeComfy(png=sample_png)
    held_during_lease: list[bool] = []

    class _LockCheckProvider:
        @contextmanager
        def lease(self, _proj: Project) -> Iterator[ComfyClient]:
            held_during_lease.append(mem.held)
            c = ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)
            try:
                yield c
            finally:
                c.close()

    api.seed_reference_from_photos(
        custom,
        [photo],
        mode="generate",
        count=1,
        lock=False,
        comfy_provider=_LockCheckProvider(),
    )
    assert held_during_lease == [True]
    assert not mem.held


def _build_test_analysis():
    from mvdirector.models import Analysis

    return Analysis(
        duration=10.0,
        tempo_bpm=120.0,
        beats=[0.0, 0.5, 1.0, 1.5],
        bars=[0.0, 2.0],
        bar_intensity=[0.5],
        vocal_windows=[],
    )


def test_upscale_client_pool_distinct_clients_avoids_single_endpoint_chunk_scramble(
    project: Any,
) -> None:
    """Single-server pools report distinct_clients == 1; pooled providers report N distinct."""
    c1 = ComfyClient(project.config.comfy, sleep=lambda _: None)
    c2 = ComfyClient(project.config.comfy, sleep=lambda _: None)
    try:
        shared_pool = upscale_mod._ClientPool([c1, c1, c1, c1])
        assert shared_pool.size == 4
        assert shared_pool.distinct_clients == 1

        distinct_pool = upscale_mod._ClientPool([c1, c2])
        assert distinct_pool.size == 2
        assert distinct_pool.distinct_clients == 2
    finally:
        c1.close()
        c2.close()
