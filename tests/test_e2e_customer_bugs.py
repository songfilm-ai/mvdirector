# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for Vision QC truncation widening, All-Sets plate generation, and prop lint."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from PIL import Image
from pydantic import BaseModel

from mvdirector.comfy.workflow import Binding, WorkflowBindings, WorkflowTemplate
from mvdirector.errors import ConfigError, LLMError
from mvdirector.generation import plates
from mvdirector.generation.preflight import lint_reference_coverage
from mvdirector.llm.base import ChatBackend, Reply, TokenUsage, current_request_hints, text_block
from mvdirector.llm.gemini_backend import GeminiChat
from mvdirector.models import AudioSlice, Manifest, SetDesign, Shot, ShotSpec, ShotType, VisualBible


class _VerdictStub(BaseModel):
    ok: bool


def test_chat_backend_widens_per_call_max_tokens_once_on_truncation() -> None:
    seen_hints: list[int | None] = []

    class _MockTruncatingBackend(ChatBackend):
        def _send(self, system, messages, schema):
            hints = current_request_hints()
            seen_hints.append(hints.max_tokens)
            if hints.max_tokens is not None and hints.max_tokens < self._max_tokens:
                return Reply('{"ok":', truncated=True, usage=TokenUsage(output_tokens=512))
            return Reply('{"ok": true}', truncated=False, usage=TokenUsage(output_tokens=120))

    backend = _MockTruncatingBackend(model="mock-vlm", max_tokens=4096)
    result = backend.complete_json(
        system="Judge",
        content=[text_block("Check")],
        schema=_VerdictStub,
        max_tokens=512,
        reasoning_effort="low",
    )
    assert result.ok is True
    assert seen_hints == [512, None]


def test_chat_backend_raises_when_truncated_at_full_backend_max_tokens() -> None:
    class _AlwaysTruncatedBackend(ChatBackend):
        def _send(self, system, messages, schema):
            return Reply('{"ok":', truncated=True)

    backend = _AlwaysTruncatedBackend(model="mock-vlm", max_tokens=1024)
    with pytest.raises(LLMError, match=r"cut off at max_tokens \(1024\)"):
        backend.complete_json(
            system="Judge",
            content=[text_block("Check")],
            schema=_VerdictStub,
        )


def test_gemini_chat_widens_max_output_tokens_when_low_reasoning_reply_truncates() -> None:
    payloads: list[dict] = []

    class _FakeHttp:
        def __init__(self, responses: list[httpx.Response]) -> None:
            self._responses = list(responses)

        def post(self, url, payload, **kwargs):
            payloads.append(payload)
            return self._responses.pop(0)

    truncated_resp = httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"parts": [{"thought": True, "text": "plan"}, {"text": '{"ok":'}]},
                    "finishReason": "MAX_TOKENS",
                }
            ],
            "usageMetadata": {"thoughtsTokenCount": 256, "candidatesTokenCount": 250},
        },
    )
    ok_resp = httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"parts": [{"text": '{"ok": true}'}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"thoughtsTokenCount": 256, "candidatesTokenCount": 180},
        },
    )
    chat = GeminiChat(
        model="mock-vision-model",
        max_tokens=8192,
        base_url="https://example.test",
        http=_FakeHttp([truncated_resp, ok_resp]),  # type: ignore[arg-type]
        json_mode="auto",
        key_hint="MOCK_API_KEY",
    )
    verdict = chat.complete_json(
        system="Judge",
        content=[text_block("Check")],
        schema=_VerdictStub,
        max_tokens=512,
        reasoning_effort="low",
    )
    assert verdict.ok is True
    assert len(payloads) == 2
    assert payloads[0]["generationConfig"]["maxOutputTokens"] == 512
    assert payloads[0]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 256}
    assert payloads[1]["generationConfig"]["maxOutputTokens"] == 1536
    assert payloads[1]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 256}


def test_generate_plates_all_sets_generates_base_sets_and_defers_unlocked_derived(
    project, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest = Manifest(
        title="t",
        duration=8.0,
        fps=24,
        visual_bible=VisualBible(
            settings=[
                # Deliberately place derived set BEFORE its parent to verify ordering.
                SetDesign(
                    name="Rainy Courtyard",
                    description="Same courtyard drenched in rain",
                    parent_set="Stone Courtyard",
                ),
                SetDesign(
                    name="Stone Courtyard",
                    description="Sunlit stone courtyard with arches",
                ),
            ]
        ),
        shots=[],
    )

    rendered_prefixes: list[str] = []

    def _fake_render_batch(**kwargs):
        rendered_prefixes.append(kwargs["prefix"])
        out = kwargs["folder"] / f"{kwargs['prefix']}_candidate_01.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (100, 120, 140)).save(out)
        return [out]

    monkeypatch.setattr(plates, "render_candidate_batch", _fake_render_batch)
    fake_template = WorkflowTemplate(
        name="t2i",
        bindings=WorkflowBindings(
            workflow="t2i.api.json",
            inputs={
                "positive_prompt": [Binding(node="1", field="text")],
                "negative_prompt": [Binding(node="1", field="neg")],
                "width": [Binding(node="1", field="w")],
                "height": [Binding(node="1", field="h")],
                "reference_image": [Binding(node="1", field="image")],
            },
        ),
        graph={"1": {"class_type": "Dummy", "inputs": {}}},
    )

    class _FakeComfy:
        def upload(self, path: Path) -> str:
            return path.name

    # All-sets generation succeeds for ready base sets instead of failing HTTP 400.
    first_pass = plates.generate_candidates(
        project,
        manifest,
        _FakeComfy(),  # type: ignore[arg-type]
        fake_template,
        set_name=None,
        count=1,
    )
    assert list(first_pass.keys()) == ["Stone Courtyard"]
    assert rendered_prefixes == ["stone_courtyard"]

    # Empty/whitespace set_name is treated identically to None (All-Sets).
    empty_pass = plates.generate_candidates(
        project,
        manifest,
        _FakeComfy(),  # type: ignore[arg-type]
        fake_template,
        set_name="   ",
        count=1,
    )
    assert list(empty_pass.keys()) == ["Stone Courtyard"]

    # Blank set_name with from_set / embed_set must still require a target set.
    with pytest.raises(ConfigError, match="Pass --set when using --from-set"):
        plates.generate_candidates(
            project,
            manifest,
            _FakeComfy(),  # type: ignore[arg-type]
            fake_template,
            set_name="   ",
            from_set="Stone Courtyard",
            count=1,
        )

    # Requesting the derived set explicitly while parent is unlocked still fails clearly.
    with pytest.raises(ConfigError, match="Lock a plate for 'Stone Courtyard' before deriving"):
        plates.generate_candidates(
            project,
            manifest,
            _FakeComfy(),  # type: ignore[arg-type]
            fake_template,
            set_name="Rainy Courtyard",
            count=1,
        )

    # Once base set is locked, All-Sets generates both base and derived sets cleanly.
    plates.lock_plate(project, manifest, first_pass["Stone Courtyard"][0], "Stone Courtyard")
    second_pass = plates.generate_candidates(
        project,
        manifest,
        _FakeComfy(),  # type: ignore[arg-type]
        fake_template,
        set_name=None,
        count=1,
    )
    assert list(second_pass.keys()) == ["Stone Courtyard", "Rainy Courtyard"]


def test_lint_reference_coverage_ignores_cinematography_and_motion_terms() -> None:
    def _make_shot(
        idx: int, section: str, still_prompt: str, motion_prompt: str, focal_objects: list[str]
    ) -> Shot:
        return Shot(
            id=f"s{idx:03d}",
            index=idx - 1,
            start=float((idx - 1) * 4),
            end=float(idx * 4),
            type=ShotType.BROLL,
            section=section,
            still_prompt=still_prompt,
            motion_prompt=motion_prompt,
            spec=ShotSpec(still_scene=still_prompt, focal_objects=focal_objects),
            audio_slice=AudioSlice(
                path="a.wav",
                start=float((idx - 1) * 4),
                end=float(idx * 4),
                head_handle=0.0,
            ),
            num_frames=97,
        )

    manifest = Manifest(
        title="t",
        duration=16.0,
        fps=24,
        shots=[
            _make_shot(
                1,
                "Verse 1",
                (
                    "Wide frame with clean headroom at chest height under a cobalt glow "
                    "near a brass telescope."
                ),
                (
                    "The operator glides ten centimeters with lateral drift as lights "
                    "brighten and tighten."
                ),
                ["brass telescope"],
            ),
            _make_shot(
                2,
                "Chorus",
                "Medium oval silhouette maintaining eye contact beside the brass telescope.",
                (
                    "Camera operator glides five centimeters laterally while highlights "
                    "brighten and tighten."
                ),
                ["brass telescope"],
            ),
            _make_shot(
                3,
                "Bridge",
                "Clean headroom at chest height in cobalt backlight next to the brass telescope.",
                "The operator glides along a lateral track as edges brighten and tighten.",
                ["brass telescope"],
            ),
        ],
    )
    nouns = {f.noun for f in lint_reference_coverage(manifest)}
    assert "brass telescope" in nouns
    for false_positive in (
        "headroom",
        "height",
        "lateral",
        "contact",
        "centimeter",
        "brighten",
        "tighten",
        "cobalt",
        "oval",
        "glide",
        "operator",
    ):
        assert false_positive not in nouns
