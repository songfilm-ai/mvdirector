# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for QC score capping, exposure drift tuning, LLM token budgets,
I2V rewrite guidance, and lip-sync planning recall guards."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from mvdirector.audio.analysis import filter_vocal_windows_by_words
from mvdirector.audio.lyrics import Word
from mvdirector.config import ProjectConfig, RetryConfig
from mvdirector.llm.base import ChatBackend, Reply, current_request_hints
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetState,
    Attempt,
    AudioSlice,
    CheckResult,
    CheckStatus,
    Framing,
    LyricLine,
    QCReport,
    RetryStrategy,
    Shot,
    ShotType,
    TimeSpan,
)
from mvdirector.planning import planner
from mvdirector.planning.segmenter import _effective_aligned_lyric_spans, _is_sung_span
from mvdirector.qc.continuity import measure_color_exposure_drift
from mvdirector.qc.scoring import aggregate, skipped
from mvdirector.retry import RetryPolicy
from mvdirector.tuning import tune_config_for_planning


def test_aggregate_caps_score_on_zero_weight_and_scoreless_hard_failures() -> None:
    """Fast-failed zero-weight or scoreless hard checks must never leave a 100% QC score."""
    rep_drift = aggregate(
        [
            CheckResult(name="temporal", status=CheckStatus.PASSED, score=1.0, weight=1.0),
            CheckResult(
                name="color_exposure_drift",
                status=CheckStatus.FAILED,
                score=0.0,
                weight=0.0,
                hard=True,
                detail="exposure darkening",
            ),
            skipped("vision_fast_failed", "skipped"),
        ],
        weights={"temporal": 1.0},
        pass_score=0.75,
    )
    assert rep_drift.passed is False
    assert rep_drift.has_hard_failure is True
    assert rep_drift.score <= 0.70

    rep_face = aggregate(
        [
            CheckResult(name="sharpness", status=CheckStatus.PASSED, score=1.0, weight=0.5),
            CheckResult(
                name="face_present",
                status=CheckStatus.FAILED,
                score=None,
                weight=0.0,
                hard=True,
            ),
        ],
        weights={"sharpness": 0.5},
        pass_score=0.70,
    )
    assert rep_face.passed is False
    assert rep_face.score <= 0.65


def test_best_attempt_prefers_vision_audited_take_over_vision_fast_failed_take() -> None:
    """When all attempts hard-fail, a vision-audited attempt ranks above a fast-failed take."""
    fast_failed = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="p",
        path="assets/videos/s001_v01.mp4",
        qc=QCReport(
            passed=False,
            score=0.65,
            checks=[
                CheckResult(
                    name="color_exposure_drift",
                    status=CheckStatus.FAILED,
                    score=0.0,
                    weight=0.0,
                    hard=True,
                ),
                skipped("vision_fast_failed", "skipped"),
            ],
        ),
    )
    vision_audited = Attempt(
        number=2,
        strategy=RetryStrategy.REWRITE_PROMPT,
        seed=2,
        prompt="p2",
        path="assets/videos/s001_v02.mp4",
        qc=QCReport(
            passed=False,
            score=0.62,
            checks=[
                CheckResult(
                    name="vision_spec",
                    status=CheckStatus.FAILED,
                    score=0.55,
                    weight=2.0,
                    hard=True,
                )
            ],
        ),
    )
    state = AssetState(attempts=[fast_failed, vision_audited])
    best = state.best_attempt()
    assert best is not None and best.number == 2


def test_color_exposure_drift_avoids_false_fail_on_moody_low_key_pan() -> None:
    """Modest low-key shadow dip (0.15->0.08) passes; real crush-to-black (0.16->0.03) fails."""
    # Gentle low-key pan: luma ~0.15 -> ~0.082 (not crushed to black).
    low_key_start = np.full((64, 64, 3), [39, 38, 40], dtype=np.uint8)
    low_key_shadow = np.full((64, 64, 3), [21, 21, 22], dtype=np.uint8)
    smooth_pan = [
        (
            low_key_start.astype(np.float32) * (1.0 - i / 15.0)
            + low_key_shadow.astype(np.float32) * (i / 15.0)
        ).astype(np.uint8)
        for i in range(16)
    ]
    assert measure_color_exposure_drift(smooth_pan).stable is True

    # Real crush-to-black: luma ~0.16 -> ~0.03.
    crushed = np.full((64, 64, 3), [8, 8, 8], dtype=np.uint8)
    real_crush = [low_key_start.copy() for _ in range(4)] + [crushed.copy() for _ in range(12)]
    assert measure_color_exposure_drift(real_crush).stable is False


def test_llm_truncation_widen_preserves_schema_correction_retry_slot() -> None:
    """Truncation at per-call max_tokens widens without burning the schema-correction retry."""

    class _Out(BaseModel):
        value: str

    class _StubBackend(ChatBackend):
        def __init__(self) -> None:
            super().__init__(model="stub-model", max_tokens=32768)
            self.seen_max_tokens: list[int | None] = []
            self.calls = 0

        def _send(self, system, messages, schema):
            self.calls += 1
            self.seen_max_tokens.append(current_request_hints().max_tokens)
            if self.calls == 1:
                return Reply(text='{"val', finish_reason="length", truncated=True)
            if self.calls == 2:
                return Reply(text='{"wrong_key": "x"}', finish_reason="stop", truncated=False)
            return Reply(text='{"value": "ok"}', finish_reason="stop", truncated=False)

    backend = _StubBackend()
    out = backend.complete_json(
        system="sys", content=[{"type": "text", "text": "go"}], schema=_Out, max_tokens=1024
    )
    assert out.value == "ok"
    assert backend.calls == 3
    assert backend.seen_max_tokens[0] == 1024
    # Widened cleanly to 8192 instead of jumping immediately to 32768.
    assert backend.seen_max_tokens[1] == 8192


def test_video_rewrite_includes_frame1_and_prop_context_and_routes_actionable_artifacts() -> None:
    """Video rewrites get Frame-1/prop invariants; actionable vision_artifacts route to rewrite."""
    captured_requests: list[str] = []

    class _FakeLLM:
        def complete_json(self, system, content, schema, **kwargs):
            captured_requests.append(
                "\n\n".join(b["text"] for b in content if isinstance(b, dict) and "text" in b)
            )
            return schema(
                motion_action="Keep opening wardrobe steady with a subtle natural head turn."
            )

    shot = Shot(
        id="s002",
        index=1,
        start=2.0,
        end=5.0,
        num_frames=73,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt="Performer in charcoal wool coat holding brass lantern on stone terrace.",
        motion_prompt="Slow dolly left as performer turns toward the balcony.",
        audio_slice=AudioSlice(
            path="assets/audio/s002.wav", start=1.75, end=5.25, head_handle=0.25
        ),
    )
    policy = RetryPolicy(RetryConfig(max_attempts=3), project_seed=42, llm=_FakeLLM())
    qc = QCReport(
        passed=False,
        score=0.45,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                score=0.4,
                weight=1.5,
                hard=True,
                detail=(
                    "wardrobe changed to leather jacket and camera drift clipped lantern "
                    "out of frame"
                ),
                fix_hint="Keep the opening frame's wardrobe unchanged and hold framing steady.",
            )
        ],
    )
    state = AssetState(
        attempts_allowed=3,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt=shot.motion_prompt,
                qc=qc,
            )
        ],
    )
    shot.video = state
    decision = policy.prepare(
        shot,
        AssetKind.VIDEO,
        prop_context=["brass lantern (handheld metal prop)"],
    )
    assert decision.strategy is RetryStrategy.REWRITE_PROMPT
    assert captured_requests
    req = captured_requests[0]
    assert "HERO PROPS" in req and "brass lantern" in req
    assert "OPENING FRAME CONTEXT" in req
    assert "wardrobe" in req.lower() and "camera drift" in req.lower()


def test_lipsync_recall_guards_protect_partial_whisper_and_instrumental_phrase_mentions() -> None:
    """Partial Whisper alignment, sparse word recall, style phrases, and last-shot guard."""
    # 1. Partial Whisper alignment (<50% aligned, rest estimated) must fall back to vocal_windows.
    analysis = Analysis(
        duration=60.0,
        tempo_bpm=120.0,
        beats=[0.5 * k for k in range(120)],
        bars=[2.0 * k for k in range(30)],
        bar_intensity=[0.8] * 30,
        vocal_windows=[TimeSpan(start=4.0, end=56.0)],
        lyric_lines=[
            LyricLine(text="line 1", start=4.0, end=8.0, timing_source="aligned"),
            LyricLine(text="line 2", start=12.0, end=18.0, timing_source="estimated"),
            LyricLine(text="line 3", start=20.0, end=28.0, timing_source="estimated"),
            LyricLine(text="line 4", start=30.0, end=38.0, timing_source="estimated"),
        ],
    )
    spans = _effective_aligned_lyric_spans(analysis)
    assert spans == []
    assert _is_sung_span(analysis, 20.0, 24.0, 0.25, spans) is True

    # 2. Sparse word filter recall (<30% duration kept across multi-window track) retains windows.
    windows = [
        TimeSpan(start=5.0, end=20.0),
        TimeSpan(start=22.0, end=40.0),
        TimeSpan(start=42.0, end=60.0),
    ]
    sparse_words = [Word(word="one", start=6.0, end=6.5), Word(word="two", start=6.6, end=7.0)]
    assert filter_vocal_windows_by_words(windows, sparse_words) == windows

    # 3. Style text mentioning "intro is instrumental only" on a sung track keeps lip-sync.
    cfg = ProjectConfig(title="VocalTrack")
    tune_config_for_planning(
        cfg,
        analysis,
        lyrics_text="[Verse 1]\nLine one\nLine two\n[Chorus]\nLine three\nLine four\n",
        style_text="Moody pop, intro is instrumental only before soaring lead vocals enter.",
    )
    assert cfg.planning.max_lipsync_share != 0.0

    # 4. reconcile_empty_scene_lipsync_shot preserves the sole remaining LIPSYNC shot.
    sole = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        num_frames=97,
        type=ShotType.LIPSYNC,
        still_prompt="Empty hallway with glowing lamps, uninhabited corridor.",
        motion_prompt="Slow dolly forward through the empty hall.",
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=4.25, head_handle=0.0),
    )
    assert planner.reconcile_empty_scene_lipsync_shot(sole, has_other_lipsync=False) is False
    assert sole.type is ShotType.LIPSYNC
    assert planner.reconcile_empty_scene_lipsync_shot(sole, has_other_lipsync=True) is True
    assert sole.type is ShotType.BROLL


def test_video_rewrite_invariants_ignore_mid_clip_exposure_wording() -> None:
    """Exposure-drift issues say "mid-clip"/"unrequested"; they must not force a locked camera.

    Regression: bare substring cues ("clip", "dress", "unrequested") matched every continuity
    issue and injected camera-lock/action-simplify invariants that fight the requested move.
    """
    captured_requests: list[str] = []

    class _FakeLLM:
        def complete_json(self, system, content, schema, **kwargs):
            captured_requests.append(
                "\n\n".join(b["text"] for b in content if isinstance(b, dict) and "text" in b)
            )
            return schema(
                motion_action="Performer turns smoothly toward the balcony under even light."
            )

    shot = Shot(
        id="s003",
        index=2,
        start=5.0,
        end=8.0,
        num_frames=73,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt="Performer on a stone terrace at dusk.",
        motion_prompt="Slow dolly left as performer turns toward the balcony.",
        audio_slice=AudioSlice(
            path="assets/audio/s003.wav", start=4.75, end=8.25, head_handle=0.25
        ),
    )
    policy = RetryPolicy(RetryConfig(max_attempts=3), project_seed=7, llm=_FakeLLM())
    qc = QCReport(
        passed=False,
        score=0.4,
        checks=[
            CheckResult(
                name="color_exposure_drift",
                status=CheckStatus.FAILED,
                score=0.0,
                weight=1.0,
                hard=True,
                detail="severe mid-clip exposure darkening vs Frame 1 (luma drop 0.31)",
                fix_hint="Avoid unrequested mid-clip exposure changes; address the lighting.",
            )
        ],
    )
    shot.video = AssetState(
        attempts_allowed=3,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt=shot.motion_prompt,
                qc=qc,
            )
        ],
    )
    decision = policy.prepare(shot, AssetKind.VIDEO)
    assert decision.strategy is RetryStrategy.REWRITE_PROMPT
    assert captured_requests
    req = captured_requests[0].lower()
    assert "headroom and focal props" not in req
    assert "omit secondary gestures" not in req
    assert "exact wardrobe" not in req
