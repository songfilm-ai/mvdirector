# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit tests for Milestone 1 performance primitives: cache boundaries and retry budgets."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image
from pydantic import BaseModel, ValidationError

from mvdirector.config import LLMConfig, PlanningConfig, QCConfig
from mvdirector.errors import LLMError
from mvdirector.llm.factory import build_llm
from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    Manifest,
    SectionBeat,
    Shot,
    ShotType,
    SongInterpretation,
    VisualBible,
)
from mvdirector.planning.planner import _ask_for_batch
from mvdirector.qc.common import vision_checks


class _StubReply(BaseModel):
    ok: bool = True


def _sample_shot(index: int, section: str, still_prompt: str = "", motion_prompt: str = "") -> Shot:
    return Shot(
        id=f"s{index + 1:03d}",
        index=index,
        start=float(index * 4),
        end=float((index + 1) * 4),
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/s{index + 1:03d}.wav",
            start=float(index * 4),
            end=float((index + 1) * 4),
            head_handle=0.0,
        ),
        num_frames=97,
        type=ShotType.PERFORMANCE,
        section=section,
        intensity=0.6,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
    )


def test_ask_for_batch_keeps_cacheable_prefix_byte_identical_across_batches() -> None:
    beats = [
        SectionBeat(
            section="Verse",
            story_function="setup",
            entry_state="Rain on glass.",
            beat_progression=["Opens notebook", "Glances outside"],
            exit_state="Stands near the window.",
        ),
        SectionBeat(
            section="Chorus",
            story_function="release",
            entry_state="Steps into courtyard.",
            beat_progression=["Lifts gaze", "Walks forward"],
            exit_state="Holds frame.",
        ),
    ]
    shots = [
        _sample_shot(
            0, "Verse", still_prompt="Medium frame by a window.", motion_prompt="Slow pan."
        ),
        _sample_shot(1, "Verse", still_prompt="Close frame on hands.", motion_prompt="Push in."),
        _sample_shot(2, "Chorus"),
        _sample_shot(3, "Chorus"),
    ]
    manifest = Manifest(
        title="Cache Prefix Test",
        duration=16.0,
        fps=24,
        character=Character(name="Alex", appearance="Tall singer in charcoal coat"),
        visual_bible=VisualBible(
            concept="Quiet studio transitioning into bright courtyard.",
            style="35mm cinema",
            palette="amber and slate",
            lighting="soft directional key",
            interpretation=SongInterpretation(meaning="Momentum", section_beats=beats),
        ),
        shots=shots,
    )

    calls: list[dict[str, Any]] = []

    class _CapturingLLM:
        def complete_json(
            self,
            system: str,
            content: list[Any],
            schema: Any,
            *,
            cache_system: bool = False,
        ) -> Any:
            calls.append({"system": system, "content": content, "cache_system": cache_system})
            return schema.model_validate({"shots": []})

    llm = _CapturingLLM()
    _ask_for_batch(
        manifest,
        shots[:2],
        offset=0,
        current_wardrobe="coat",
        cast_wardrobes=None,
        llm=llm,  # type: ignore[arg-type]
        stable_batch_cache_prefix=True,
    )
    _ask_for_batch(
        manifest,
        shots[2:],
        offset=2,
        current_wardrobe="jacket",
        cast_wardrobes=None,
        llm=llm,  # type: ignore[arg-type]
        stable_batch_cache_prefix=True,
    )
    assert len(calls) == 2
    assert calls[0]["cache_system"] is True
    assert calls[1]["cache_system"] is True

    cacheable_0 = [b["text"] for b in calls[0]["content"] if b.get("cacheable")]
    cacheable_1 = [b["text"] for b in calls[1]["content"] if b.get("cacheable")]
    dynamic_1 = "\n".join(b["text"] for b in calls[1]["content"] if not b.get("cacheable"))

    assert cacheable_0 == cacheable_1
    assert "SECTION ARCS FOR THIS BATCH:" not in "\n".join(cacheable_1)
    assert "ALREADY DIRECTED" not in "\n".join(cacheable_1)
    assert "CURRENT WARDROBE STATE:" not in "\n".join(cacheable_1)
    assert "SECTION ARCS FOR THIS BATCH:" in dynamic_1
    assert "ALREADY DIRECTED" in dynamic_1
    assert "CURRENT WARDROBE STATE: jacket" in dynamic_1

    # Arm A (legacy flag = False) reproduces legacy split at SHOTS\n and cache_system=False.
    calls.clear()
    _ask_for_batch(
        manifest,
        shots[2:],
        offset=2,
        current_wardrobe="jacket",
        cast_wardrobes=None,
        llm=llm,  # type: ignore[arg-type]
        stable_batch_cache_prefix=False,
    )
    assert calls[0]["cache_system"] is False
    legacy_cacheable = "\n".join(b["text"] for b in calls[0]["content"] if b.get("cacheable"))
    assert "ALREADY DIRECTED" in legacy_cacheable


def test_llm_config_max_retries_plumbs_to_http_transport() -> None:
    attempts = 0

    def _always_503(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, json={"error": {"message": "service unavailable"}})

    cfg_zero = LLMConfig(
        provider="openai_compatible",
        model="stub-model",
        base_url="http://localhost:8000/v1",
        max_retries=0,
    )
    client_zero = build_llm(
        cfg_zero,
        transport=httpx.MockTransport(_always_503),
        sleep=lambda _s: None,
    )
    assert client_zero is not None
    with pytest.raises(LLMError):
        client_zero.complete_json(
            system="sys",
            content=[{"type": "text", "text": "hello"}],
            schema=_StubReply,
        )
    assert attempts == 1

    attempts = 0
    cfg_default = LLMConfig(
        provider="openai_compatible",
        model="stub-model",
        base_url="http://localhost:8000/v1",
    )
    client_default = build_llm(
        cfg_default,
        transport=httpx.MockTransport(_always_503),
        sleep=lambda _s: None,
    )
    assert client_default is not None
    with pytest.raises(LLMError):
        client_default.complete_json(
            system="sys",
            content=[{"type": "text", "text": "hello"}],
            schema=_StubReply,
        )
    assert attempts == 3


def test_llm_config_and_qc_config_reject_booleans_for_retry_counts() -> None:
    with pytest.raises(ValidationError):
        LLMConfig(max_retries=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        QCConfig(vision_transient_retries=False)  # type: ignore[arg-type]
    assert PlanningConfig().stable_batch_cache_prefix is False


def test_vision_checks_honors_zero_transient_retries(tmp_path: Path) -> None:
    img_path = tmp_path / "still.png"
    Image.new("RGB", (64, 64), (120, 120, 120)).save(img_path)
    manifest = Manifest(title="Vision Retry Test", duration=4.0, fps=24)
    shot = _sample_shot(0, "Verse")

    calls = 0

    class _FailingJudge:
        disabled_reason: str | None = None

        def judge(self, *_args: Any, **_kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            raise LLMError("HTTP 503 service unavailable")

    results_zero = vision_checks(
        _FailingJudge(),  # type: ignore[arg-type]
        [img_path],
        shot,
        manifest,
        AssetKind.STILL,
        0.7,
        0.65,
        transient_retries=0,
    )
    assert calls == 1
    assert len(results_zero) == 3
    assert results_zero[0].name == "vision_spec"
    assert results_zero[0].status.value == "failed"
    assert results_zero[1].status.value == "skipped"
    assert results_zero[2].status.value == "skipped"

    calls = 0
    orig_sleep = __import__("mvdirector.qc.common", fromlist=["time"]).time.sleep
    try:
        __import__("mvdirector.qc.common", fromlist=["time"]).time.sleep = lambda _s: None
        _ = vision_checks(
            _FailingJudge(),  # type: ignore[arg-type]
            [img_path],
            shot,
            manifest,
            AssetKind.STILL,
            0.7,
            0.65,
            transient_retries=2,
        )
    finally:
        __import__("mvdirector.qc.common", fromlist=["time"]).time.sleep = orig_sleep
    assert calls == 3


def test_anthropic_backend_forwards_max_retries_option(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_options: list[dict[str, Any]] = []

    class _FakeAnthropicClient:
        def __init__(self, **kwargs: Any) -> None:
            captured_options.append(kwargs)

        def close(self) -> None:
            return None

    fake_module = SimpleNamespace(
        APIError=RuntimeError,
        APIConnectionError=RuntimeError,
        AuthenticationError=RuntimeError,
        PermissionDeniedError=RuntimeError,
        NotFoundError=RuntimeError,
        Anthropic=_FakeAnthropicClient,
    )
    monkeypatch.setitem(__import__("sys").modules, "anthropic", fake_module)

    cfg = LLMConfig(
        provider="anthropic",
        model="stub-model",
        max_retries=0,
    )
    client = build_llm(cfg, environ={"ANTHROPIC_API_KEY": "test-key"})
    assert client is not None
    assert captured_options[-1]["max_retries"] == 0
    client.close()
