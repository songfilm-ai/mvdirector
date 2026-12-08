# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for VideoQC ordering, skip_vision_on_hard_fail, forensic rubric, and turnaround QC."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from mvdirector import media, plugins
from mvdirector.config import ProjectConfig
from mvdirector.models import (
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.qc import video as video_qc_mod
from mvdirector.qc import vision as vision_mod


def _make_manifest_and_shot() -> tuple[Manifest, Shot]:
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=2.0,
        num_frames=49,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM_CLOSE,
        setting="Hall",
        wardrobe="suit",
        still_prompt="Medium close-up of Mara standing in the hall.",
        motion_prompt="Mara turns slightly toward the lamp as camera drifts slowly.",
        audio_slice=AudioSlice(path="slice.wav", start=0.0, end=2.0, head_handle=0.0),
    )
    manifest = Manifest(
        title="Test",
        duration=2.0,
        fps=24,
        character=Character(
            name="Mara",
            appearance="Woman with short dark hair.",
            invariants="scar on left cheek",
            wardrobe=[WardrobeState(id="suit", description="Dark charcoal suit.")],
        ),
        visual_bible=VisualBible(
            style="35mm live-action film",
            settings=[SetDesign(name="Hall", description="Dim brick hall.")],
            learned_rules=["Keep shoulders clear of doorway edges"],
            palette_hex=["#123456"],
            camera_bans=["whip pan"],
            lighting_bans=["strobe magenta"],
        ),
        shots=[shot],
    )
    return manifest, shot


def _make_moving_frames(count: int = 24) -> list[np.ndarray]:
    """Frames with gentle steady motion that cleanly pass temporal QC."""
    frames: list[np.ndarray] = []
    for idx in range(count):
        frame = np.full((64, 64, 3), 30, dtype=np.uint8)
        x0 = (idx * 2) % 48
        frame[16:48, x0 : x0 + 16] = 200
        frames.append(frame)
    return frames


def _write_dummy_assets(tmp_path: Path) -> tuple[Path, Path]:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake")
    wav = tmp_path / "slice.wav"
    sf.write(str(wav), np.zeros(16000, dtype=np.float32), 16000)
    return clip, wav


class _SpyVisionJudge(vision_mod.VisionJudge):
    def __init__(self, events: list[str]) -> None:
        super().__init__(llm=None)  # type: ignore[arg-type]
        self.events = events
        self.calls = 0

    def judge(self, *args: Any, **kwargs: Any) -> vision_mod.VisionVerdict:
        del args, kwargs
        self.calls += 1
        self.events.append("vision")
        return vision_mod.VisionVerdict(
            spec_match=0.92,
            artifact_free=0.95,
            character_match=0.9,
            issues=[],
            fix="",
        )


def test_plugin_checks_run_before_vision_qc(tmp_path: Path, monkeypatch) -> None:
    clip, wav = _write_dummy_assets(tmp_path)
    manifest, shot = _make_manifest_and_shot()
    events: list[str] = []

    def _passing_plugin(*_args: Any) -> list[CheckResult]:
        events.append("plugin")
        return [
            CheckResult(
                name="custom_physics",
                status=CheckStatus.PASSED,
                hard=False,
                score=0.95,
            )
        ]

    monkeypatch.setattr(
        media,
        "probe",
        lambda _: media.MediaInfo(duration=2.0, width=1280, height=720, fps=24.0, has_audio=False),
    )
    monkeypatch.setattr(media, "extract_frames", lambda *_, **__: _make_moving_frames())
    monkeypatch.setattr(plugins, "load_plugin", lambda _group, _name: _passing_plugin)

    cfg = ProjectConfig()
    spy = _SpyVisionJudge(events)
    gate = video_qc_mod.VideoQC(
        cfg.qc,
        cfg.video,
        face_analyzer=None,
        mouth_tracker=None,
        vision=spy,
        qc_check_plugins=("custom_physics",),
    )
    report = gate.evaluate(clip, shot, manifest, wav, reference=None)
    assert report.passed
    assert events == ["plugin", "vision"]
    names = [c.name for c in report.checks]
    assert names.index("custom_physics") < names.index("vision_spec")


def test_skip_vision_on_hard_fail_skips_vlm_after_plugin_hard_failure(
    tmp_path: Path, monkeypatch
) -> None:
    clip, wav = _write_dummy_assets(tmp_path)
    manifest, shot = _make_manifest_and_shot()
    events: list[str] = []

    def _hard_fail_plugin(*_args: Any) -> list[CheckResult]:
        events.append("plugin")
        return [
            CheckResult(
                name="custom_hard_gate",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.0,
                detail="hard plugin failure",
            )
        ]

    monkeypatch.setattr(
        media,
        "probe",
        lambda _: media.MediaInfo(duration=2.0, width=1280, height=720, fps=24.0, has_audio=False),
    )
    monkeypatch.setattr(media, "extract_frames", lambda *_, **__: _make_moving_frames())
    monkeypatch.setattr(plugins, "load_plugin", lambda _group, _name: _hard_fail_plugin)

    # With skip_vision_on_hard_fail=True -> Vision QC is bypassed and vision_fast_failed recorded
    cfg = ProjectConfig()
    cfg.qc.skip_vision_on_hard_fail = True
    spy_skip = _SpyVisionJudge(events)
    gate_skip = video_qc_mod.VideoQC(
        cfg.qc,
        cfg.video,
        face_analyzer=None,
        mouth_tracker=None,
        vision=spy_skip,
        qc_check_plugins=("custom_hard_gate",),
    )
    report_skip = gate_skip.evaluate(clip, shot, manifest, wav, reference=None)
    assert not report_skip.passed
    assert spy_skip.calls == 0
    assert events == ["plugin"]
    fast_fail = next(c for c in report_skip.checks if c.name == "vision_fast_failed")
    assert fast_fail.status is CheckStatus.SKIPPED
    assert "custom_hard_gate" in fast_fail.detail

    # Default config has skip_vision_on_hard_fail=True -> Vision QC is skipped
    events.clear()
    cfg_default = ProjectConfig()
    assert cfg_default.qc.skip_vision_on_hard_fail is True
    spy_default = _SpyVisionJudge(events)
    gate_default = video_qc_mod.VideoQC(
        cfg_default.qc,
        cfg_default.video,
        face_analyzer=None,
        mouth_tracker=None,
        vision=spy_default,
        qc_check_plugins=("custom_hard_gate",),
    )
    report_default = gate_default.evaluate(clip, shot, manifest, wav, reference=None)
    assert not report_default.passed
    assert spy_default.calls == 0
    assert events == ["plugin"]
    assert any(c.name == "vision_fast_failed" for c in report_default.checks)

    # With skip_vision_on_hard_fail=False -> Vision QC still runs
    events.clear()
    cfg_no_skip = ProjectConfig()
    cfg_no_skip.qc.skip_vision_on_hard_fail = False
    spy_no_skip = _SpyVisionJudge(events)
    gate_no_skip = video_qc_mod.VideoQC(
        cfg_no_skip.qc,
        cfg_no_skip.video,
        face_analyzer=None,
        mouth_tracker=None,
        vision=spy_no_skip,
        qc_check_plugins=("custom_hard_gate",),
    )
    report_no_skip = gate_no_skip.evaluate(clip, shot, manifest, wav, reference=None)
    assert not report_no_skip.passed
    assert spy_no_skip.calls == 1
    assert events == ["plugin", "vision"]
    assert all(c.name != "vision_fast_failed" for c in report_no_skip.checks)


def test_skip_vision_on_hard_fail_still_runs_vision_on_soft_fail_and_skips_on_jump_cut(
    tmp_path: Path, monkeypatch
) -> None:
    clip, wav = _write_dummy_assets(tmp_path)
    manifest, shot = _make_manifest_and_shot()

    def _soft_fail_plugin(*_args: Any) -> list[CheckResult]:
        return [
            CheckResult(
                name="soft_advisory",
                status=CheckStatus.FAILED,
                hard=False,
                score=0.5,
                detail="minor advisory",
            )
        ]

    monkeypatch.setattr(
        media,
        "probe",
        lambda _: media.MediaInfo(duration=2.0, width=1280, height=720, fps=24.0, has_audio=False),
    )
    monkeypatch.setattr(media, "extract_frames", lambda *_, **__: _make_moving_frames())
    monkeypatch.setattr(plugins, "load_plugin", lambda _group, _name: _soft_fail_plugin)

    cfg = ProjectConfig()
    cfg.qc.skip_vision_on_hard_fail = True
    spy = _SpyVisionJudge([])
    gate = video_qc_mod.VideoQC(
        cfg.qc,
        cfg.video,
        face_analyzer=None,
        mouth_tracker=None,
        vision=spy,
        qc_check_plugins=("soft_advisory",),
    )
    gate.evaluate(clip, shot, manifest, wav, reference=None)
    assert spy.calls == 1

    # Hard temporal failure (jump cut) triggers vision fast-fail
    jump_frames = [np.full((64, 64, 3), 20, dtype=np.uint8) for _ in range(12)] + [
        np.full((64, 64, 3), 240, dtype=np.uint8) for _ in range(12)
    ]
    monkeypatch.setattr(media, "extract_frames", lambda *_, **__: jump_frames)
    spy_jump = _SpyVisionJudge([])
    gate_jump = video_qc_mod.VideoQC(
        cfg.qc,
        cfg.video,
        face_analyzer=None,
        mouth_tracker=None,
        vision=spy_jump,
    )
    jump_report = gate_jump.evaluate(clip, shot, manifest, wav, reference=None)
    assert not jump_report.passed
    assert spy_jump.calls == 0
    fast_fail = next(c for c in jump_report.checks if c.name == "vision_fast_failed")
    assert "temporal" in fast_fail.detail


def test_forensic_vision_rubric_specification_and_turnaround_judge() -> None:
    expected_tells = (
        "teeth collapse",
        "eyelines",
        "contact physics",
        "lockstep crowds",
        "shadow pops",
        "waxy",
        "handheld props",
        "chirality",
    )
    for prompt_text in (
        vision_mod._SYSTEM,
        vision_mod._BLIND_OBSERVER_SYSTEM,
        vision_mod._BLIND_AUDITOR_SYSTEM,
        vision_mod._VIDEO_SCOPE_NOTE,
    ):
        lowered = " ".join(prompt_text.split()).lower()
        for tell in expected_tells:
            assert tell in lowered, f"Missing forensic tell {tell!r}"

    manifest, shot = _make_manifest_and_shot()
    spec = vision_mod.VisionJudge.specification(shot, manifest)
    assert "whip pan" in spec
    assert "strobe magenta" in spec
    assert "Keep shoulders clear of doorway edges" in spec
    assert "#123456" not in spec

    # judge_turnaround_video sends labeled angle frames + character spec and records success
    seen_calls: list[tuple[str, list[dict[str, Any]]]] = []

    class _FakeLLM:
        def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
            seen_calls.append((system, content))
            return schema(
                spec_match=0.91,
                artifact_free=0.93,
                character_match=0.94,
                issues=[],
                fix="",
            )

    judge = vision_mod.VisionJudge(_FakeLLM())  # type: ignore[arg-type]
    frames_by_angle = {
        "front": np.zeros((32, 32, 3), dtype=np.uint8),
        "side": np.full((32, 32, 3), 120, dtype=np.uint8),
        "back": np.full((32, 32, 3), 200, dtype=np.uint8),
    }
    verdict = judge.judge_turnaround_video(frames_by_angle, manifest.character, manifest)
    assert verdict.character_match == pytest.approx(0.94)
    assert len(seen_calls) == 1
    system_prompt, blocks = seen_calls[0]
    assert "turnaround" in system_prompt.lower()
    text_blocks = [b["text"] for b in blocks if b.get("type") == "text"]
    joined = "\n".join(text_blocks)
    assert "TURNAROUND ANGLE (front):" in joined
    assert "TURNAROUND ANGLE (side):" in joined
    assert "TURNAROUND ANGLE (back):" in joined
    assert "scar on left cheek" in joined
    assert "whip pan" in joined

    with pytest.raises(ValueError, match="at least one angle frame"):
        judge.judge_turnaround_video({}, manifest.character, manifest)


def test_vision_judge_and_factory_merge_planning_learned_rules_without_mutating_manifest() -> None:
    from mvdirector.models import AssetKind
    from mvdirector.qc.factory import build_quality_gates

    manifest, shot = _make_manifest_and_shot()
    original_rules = list(manifest.visual_bible.learned_rules)
    seen_texts: list[str] = []

    class _CaptureLLM:
        def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
            del system
            seen_texts.append("\n".join(b["text"] for b in content if b.get("type") == "text"))
            return schema(
                spec_match=0.9,
                artifact_free=0.9,
                character_match=0.9,
                issues=[],
                fix="",
            )

    cfg = ProjectConfig()
    cfg.qc.on_missing_dependency = "skip"
    cfg.planning.learned_rules = [
        "keep shoulders clear of doorway edges",
        "Avoid harsh cyan shadows",
    ]
    gates = build_quality_gates(cfg, _CaptureLLM())  # type: ignore[arg-type]
    try:
        judge = gates.image._vision
        assert judge is not None
        spec = judge.specification(shot, manifest)
        assert "- Keep shoulders clear of doorway edges" in spec
        assert "- Avoid harsh cyan shadows" in spec
        assert spec.lower().count("keep shoulders clear of doorway edges") == 1

        # Static class call remains backwards-compatible and accepts explicit extra_learned_rules.
        class_spec = vision_mod.VisionJudge.specification(
            shot, manifest, extra_learned_rules=["Keep hands natural"]
        )
        assert "- Keep hands natural" in class_spec
        assert "Avoid harsh cyan shadows" not in class_spec

        # Both judge() and judge_turnaround_video() send merged rules.
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        judge.judge([frame], shot, manifest, AssetKind.STILL)
        judge.judge_turnaround_video({"front": frame}, manifest.character, manifest)
        assert len(seen_texts) == 2
        for payload in seen_texts:
            assert "- Avoid harsh cyan shadows" in payload
            assert payload.lower().count("keep shoulders clear of doorway edges") == 1
        assert manifest.visual_bible.learned_rules == original_rules
    finally:
        gates.close()
