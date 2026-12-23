# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for PR 2: smart video retries, hero-only escalation, vocal gating, retry LLM."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from mvdirector import api
from mvdirector.comfy.workflow import Binding, OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.config import (
    LLMConfig,
    ProfileEntryConfig,
    ProfileEscalationRule,
    ProjectConfig,
    RetryConfig,
    VideoQCConfig,
)
from mvdirector.generation.preflight import check_assets
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.llm import LLMClient
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    CameraMove,
    Character,
    CheckResult,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    QCReport,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
)
from mvdirector.project import Project
from mvdirector.qc import lipsync as lipsync_mod
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.lipsync import SyncMeasurement
from mvdirector.qc.video import VideoQC
from mvdirector.retry import (
    RetryPolicy,
    is_escalation_chain_exhausted,
    is_hero_shot,
    select_escalation_profile,
)
from mvdirector.review import policy as review_policy


def _make_shot(
    *,
    shot_id: str = "s01",
    start: float = 20.0,
    end: float | None = None,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.MEDIUM_CLOSE,
    section: str = "Verse 1",
    intensity: float = 0.5,
    workflow_class: str = "",
    characters: list[str] | None = None,
    face_visibility: FaceVisibilityMode = FaceVisibilityMode.FRONTAL,
    video_attempts_allowed: int = 4,
) -> Shot:
    eff_end = end if end is not None else start + 4.0
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=eff_end,
        audio_slice=AudioSlice(
            path=f"audio/{shot_id}.wav", start=start, end=eff_end, head_handle=0.0
        ),
        num_frames=48,
        type=shot_type,
        framing=framing,
        section=section,
        setting="Main Stage",
        intensity=intensity,
        workflow_class=workflow_class,  # type: ignore[arg-type]
        characters=list(characters) if characters is not None else ["lead_a"],
        singers=["lead_a"] if shot_type is ShotType.LIPSYNC else [],
        still_prompt="Singer framed under warm stage spotlights.",
        motion_prompt="Performer sings smoothly into the studio microphone.",
        spec=ShotSpec(
            framing=framing,
            face_visibility=face_visibility,
            still_scene="Singer framed under warm stage spotlights.",
            motion_action="Performer sings smoothly into the studio microphone.",
        ),
        still=AssetState(
            status=AssetStatus.PASSED,
            attempts_allowed=4,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="still",
                    path=f"assets/stills/{shot_id}_01.png",
                    qc=QCReport(passed=True, score=0.90, checks=[]),
                )
            ],
        ),
        video=AssetState(attempts_allowed=video_attempts_allowed),
    )


def _make_manifest(shots: list[Shot], *, multi_cast: bool = False) -> Manifest:
    chars = {"lead_a": Character(name="Rowan", appearance="Dark jacket")}
    if multi_cast:
        chars["lead_b"] = Character(name="Talen", appearance="Silver coat")
    return Manifest(
        title="Pulse Drift",
        duration=180.0,
        fps=12,
        characters=chars,
        visual_bible=VisualBible(
            concept="Live acoustic session",
            style="Cinematic realism",
            palette="amber and slate",
            lighting="warm key light",
            settings=[SetDesign(name="Main Stage", description="Wooden live room")],
        ),
        shots=shots,
    )


def _write_sample_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (128, 128), color=(90, 110, 130)).save(path)


def test_config_defaults_bool_rejection_and_kind_aware_attempt_budget() -> None:
    cfg = ProjectConfig()
    assert cfg.retry.max_attempts == 4
    assert cfg.retry.max_video_attempts == 2
    assert cfg.retry.diminishing_return_min_delta == pytest.approx(0.05)
    assert cfg.retry.llm is None
    assert cfg.qc.video.lipsync_min_active_vocal_ratio == pytest.approx(0.25)

    # Stills keep 4 (+2 opening = 6); videos default to 2 (+1 opening = 3).
    assert cfg.attempt_budget(20.0) == 4
    assert cfg.attempt_budget(0.0) == 6
    assert cfg.attempt_budget(20.0, kind=AssetKind.STILL) == 4
    assert cfg.attempt_budget(0.0, kind=AssetKind.STILL) == 6
    assert cfg.attempt_budget(20.0, kind=AssetKind.VIDEO) == 2
    assert cfg.attempt_budget(0.0, kind=AssetKind.VIDEO) == 3

    # Null max_video_attempts falls back to max_attempts + full opening bonus.
    cfg.retry.max_video_attempts = None
    assert cfg.attempt_budget(20.0, kind=AssetKind.VIDEO) == 4
    assert cfg.attempt_budget(0.0, kind=AssetKind.VIDEO) == 6

    # max_attempts=1 clamps default max_video_attempts=2 down to 1 (never exceeds ceiling).
    cfg_cap = ProjectConfig()
    cfg_cap.retry.max_attempts = 1
    assert cfg_cap.attempt_budget(20.0, kind=AssetKind.VIDEO) == 1
    assert cfg_cap.attempt_budget(0.0, kind=AssetKind.VIDEO) == 1

    # Bool validation guards on all new numeric fields.
    with pytest.raises(ValueError, match="not a boolean"):
        RetryConfig(max_video_attempts=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a boolean"):
        RetryConfig(diminishing_return_min_delta=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a boolean"):
        VideoQCConfig(lipsync_min_active_vocal_ratio=True)  # type: ignore[arg-type]


def test_hero_only_escalation_rules_gate_non_hero_and_allow_hero_shots() -> None:
    verse_shot = _make_shot(start=25.0, section="Verse 2", framing=Framing.MEDIUM, intensity=0.5)
    pre_chorus_cu = _make_shot(
        start=35.0, section="Pre-Chorus 1", framing=Framing.CLOSE_UP, intensity=0.5
    )
    post_chorus_cu = _make_shot(
        start=75.0, section="Post-Chorus", framing=Framing.CLOSE_UP, intensity=0.5
    )
    opening_shot = _make_shot(start=2.0, section="Intro", framing=Framing.WIDE, intensity=0.4)
    chorus_cu = _make_shot(start=45.0, section="Chorus 1", framing=Framing.CLOSE_UP, intensity=0.6)
    climax_shot = _make_shot(start=95.0, section="Bridge", framing=Framing.WIDE, intensity=0.90)
    explicit_hero = _make_shot(start=60.0, section="Verse 3", workflow_class="hero", intensity=0.4)

    assert is_hero_shot(verse_shot, opening_seconds=8.0) is False
    assert is_hero_shot(pre_chorus_cu, opening_seconds=8.0) is False
    assert is_hero_shot(post_chorus_cu, opening_seconds=8.0) is False
    assert is_hero_shot(opening_shot, opening_seconds=8.0) is True
    assert is_hero_shot(chorus_cu, opening_seconds=8.0) is True
    assert is_hero_shot(climax_shot, opening_seconds=8.0) is True
    assert is_hero_shot(explicit_hero, opening_seconds=8.0) is True

    # Non-hero rule with exhaust_after_chain=True must NOT shadow a longer hero rule!
    rules = [
        ProfileEscalationRule(
            from_profile="i2v",
            on_failed_checks=["vision_spec"],
            to_profiles=["tier_mid", "tier_hero"],
            min_failures=1,
            exhaust_after_chain=True,
            hero_only=True,
        ),
        ProfileEscalationRule(
            from_profile="i2v",
            on_failed_checks=["vision_spec"],
            to_profiles=["tier_mid"],
            min_failures=1,
            exhaust_after_chain=True,
        ),
    ]
    avail = {"i2v", "tier_mid", "tier_hero"}
    fail_qc = QCReport(
        passed=False,
        score=0.55,
        checks=[CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.50)],
    )
    after_mid = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                profile_id="i2v",
                qc=fail_qc,
            ),
            Attempt(
                number=2,
                strategy=RetryStrategy.ESCALATE_PROFILE,
                seed=2,
                prompt="p",
                profile_id="tier_mid",
                qc=fail_qc,
            ),
        ]
    )
    # Non-hero shot stops and exhausts after tier_mid; hero shot continues to tier_hero.
    assert select_escalation_profile(after_mid, rules, "tier_mid", avail, is_hero=False) is None
    assert is_escalation_chain_exhausted(after_mid, rules, "tier_mid", avail, is_hero=False) is True
    assert (
        select_escalation_profile(after_mid, rules, "tier_mid", avail, is_hero=True) == "tier_hero"
    )
    assert is_escalation_chain_exhausted(after_mid, rules, "tier_mid", avail, is_hero=True) is False

    # Prior explicit content_refusal rule prevents bouncing back to a bypassed profile on QC fail.
    refusal_rules = [
        ProfileEscalationRule(
            from_profile="i2v",
            on_failed_checks=["content_refusal"],
            to_profiles=["tier_mid"],
            min_failures=1,
            exhaust_after_chain=True,
        ),
        *rules,
    ]
    ref_then_qc = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                profile_id="i2v",
                error="content_refusal: safety filter",
            ),
            Attempt(
                number=2,
                strategy=RetryStrategy.ESCALATE_PROFILE,
                seed=2,
                prompt="p",
                profile_id="tier_mid",
                qc=fail_qc,
            ),
        ]
    )
    assert (
        select_escalation_profile(ref_then_qc, refusal_rules, "tier_mid", avail, is_hero=True)
        is None
    )
    assert is_escalation_chain_exhausted(
        ref_then_qc, refusal_rules, "tier_mid", avail, is_hero=True
    )

    after_hero = AssetState(
        attempts=[
            *after_mid.attempts,
            Attempt(
                number=3,
                strategy=RetryStrategy.ESCALATE_PROFILE,
                seed=3,
                prompt="p",
                profile_id="tier_hero",
                qc=fail_qc,
            ),
        ]
    )
    assert is_escalation_chain_exhausted(after_hero, rules, "tier_hero", avail, is_hero=True)


def test_vocal_stem_energy_gating_skips_lipsync_on_sparse_audio(tmp_path: Path) -> None:
    sr = 16000
    duration = 4.0
    n_samples = int(sr * duration)
    # Sparse breath spike for only 0.25s (6% of 4.0s clip) -> below 0.25 active ratio floor.
    sparse = np.zeros(n_samples, dtype=np.float32)
    t_spike = np.arange(int(sr * 0.25), dtype=np.float32) / sr
    sparse[: len(t_spike)] = 0.25 * np.sin(2.0 * math.pi * 220.0 * t_spike)
    sparse_wav = tmp_path / "sparse.wav"
    sf.write(str(sparse_wav), sparse, sr)

    # Full vocal clip (80% active frames) -> scored normally.
    full = np.zeros(n_samples, dtype=np.float32)
    t_full = np.arange(int(sr * 3.2), dtype=np.float32) / sr
    full[: len(t_full)] = 0.25 * np.sin(2.0 * math.pi * 220.0 * t_full)
    full_wav = tmp_path / "full.wav"
    sf.write(str(full_wav), full, sr)

    env_sparse = lipsync_mod.envelope_at_fps(sparse, sr, 12.0, 48)
    assert not lipsync_mod.is_silent(env_sparse)
    assert lipsync_mod.active_vocal_ratio(env_sparse) < 0.25

    env_full = lipsync_mod.envelope_at_fps(full, sr, 12.0, 48)
    assert lipsync_mod.active_vocal_ratio(env_full) >= 0.70

    # Dynamic phrase (soft singing + brief transient climax) must NOT be falsely skipped.
    env_dynamic = np.full(48, 0.05, dtype=np.float64)
    env_dynamic[:2] = 0.50
    assert lipsync_mod.active_vocal_ratio(env_dynamic) == pytest.approx(1.0)

    class _ZeroSyncScorer:
        def score(
            self,
            frames: list[np.ndarray],
            fps: float,
            samples: np.ndarray,
            sample_rate: int,
            max_lag_seconds: float,
            max_faces: int = 1,
        ) -> SyncMeasurement:
            del frames, fps, samples, sample_rate, max_lag_seconds, max_faces
            return SyncMeasurement(correlation=0.0, lag_frames=0, face_presence=1.0)

    cfg = ProjectConfig()
    cfg.qc.video.lipsync_blocking = True
    cfg.qc.video.lipsync_min_active_vocal_ratio = 0.25
    vqc = VideoQC(cfg.qc, cfg.video, None, None, None, lipsync_scorer=_ZeroSyncScorer())
    shot = _make_shot(shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP)
    manifest = _make_manifest([shot])
    frames = [np.full((64, 64, 3), 120, dtype=np.uint8) for _ in range(48)]

    sparse_checks = vqc._lipsync_checks(frames, 12.0, shot, manifest, sparse_wav)
    by_name = {c.name: c for c in sparse_checks}
    assert by_name["face_presence"].status is CheckStatus.PASSED
    assert by_name["lipsync"].status is CheckStatus.SKIPPED
    assert by_name["lipsync"].hard is False
    assert "sparse vocal energy" in by_name["lipsync"].detail

    full_checks = vqc._lipsync_checks(frames, 12.0, shot, manifest, full_wav)
    by_name_full = {c.name: c for c in full_checks}
    assert by_name_full["lipsync"].status is CheckStatus.FAILED
    assert by_name_full["lipsync"].hard is True


def test_deterministic_lipsync_motion_simplification_skips_llm() -> None:
    class _ForbiddenLLM(LLMClient):
        def complete_json(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("LLM must not be called for lipsync-only retry simplification")

        def complete_text(self, *args: Any, **kwargs: Any) -> str:
            raise AssertionError("LLM must not be called")

        def ping(self) -> None:
            return None

    cfg = RetryConfig()
    policy = RetryPolicy(cfg, project_seed=42, llm=_ForbiddenLLM())
    shot = _make_shot(shot_type=ShotType.LIPSYNC)
    assert shot.spec is not None
    shot.spec = shot.spec.model_copy(update={"camera_move": CameraMove.SLOW_PUSH_IN})
    shot.video.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            qc=QCReport(
                passed=False,
                score=0.55,
                checks=[
                    CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True, score=0.10)
                ],
            ),
        )
    ]
    # Autonomous attempt 2 (NO pending_strategy) routes lipsync failure straight to
    # REWRITE_PROMPT and applies deterministic motion simplification without calling LLM.
    plan = policy.prepare(shot, AssetKind.VIDEO)
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT
    assert shot.video.retry_override is not None
    assert shot.video.retry_override.camera_move is CameraMove.STATIC
    assert "Steady frontal vocal delivery" in (shot.video.prompt_override or "")

    # Diminishing-return respects real check-score progress beneath the 0.65 hard-fail clamp.
    clamped_progress = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                qc=QCReport(
                    passed=False,
                    score=0.65,
                    checks=[
                        CheckResult(
                            name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.40
                        )
                    ],
                ),
            ),
            Attempt(
                number=2,
                strategy=RetryStrategy.REWRITE_PROMPT,
                seed=2,
                prompt="p",
                qc=QCReport(
                    passed=False,
                    score=0.65,
                    checks=[
                        CheckResult(
                            name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.68
                        )
                    ],
                ),
            ),
        ]
    )
    assert policy.is_diminishing_return(clamped_progress, AssetKind.VIDEO) is False


def test_diminishing_return_early_stop_in_composed_shot_runner(tmp_path: Path) -> None:
    """Composed ShotRunner stops video retries after attempt 2 when score gain < 0.05."""
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    cfg = ProjectConfig()
    cfg.llm.enabled = False
    cfg.qc.vision_enabled = False
    cfg.retry.max_attempts = 4
    cfg.retry.max_video_attempts = 4
    cfg.retry.diminishing_return_min_delta = 0.05
    cfg.retry.lipsync_fallback = False
    cfg.retry.keep_still_on_video_fail = True

    shot = _make_shot(shot_id="s01", shot_type=ShotType.PERFORMANCE, video_attempts_allowed=4)
    _write_sample_png(proj_dir / "assets/stills/s01_01.png")
    audio_path = proj_dir / "audio/s01.wav"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(audio_path), np.zeros(16000, dtype=np.float32), 16000)
    manifest = _make_manifest([shot])
    project = Project(proj_dir, cfg)
    project.save_manifest(manifest)

    mp4_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"

    class _FakeComfy:
        def __init__(self) -> None:
            self.calls = 0

        def upload(self, path: Path) -> str:
            return path.name

        def upload_image(self, path: Path) -> str:
            return path.name

        def upload_audio(self, path: Path) -> str:
            return path.name

        def run(
            self, graph: dict[str, Any], output: OutputSpec, destination: Path, **_: Any
        ) -> Path:
            del graph, output
            self.calls += 1
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(mp4_bytes)
            return destination

    scores = iter([0.52, 0.54, 0.55, 0.56])  # Attempt 2 gain = +0.02 < 0.05 -> early stop!

    class _FlatVideoGate:
        def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
            del args, kwargs
            s = next(scores)
            return QCReport(
                passed=False,
                score=s,
                checks=[
                    CheckResult(name="temporal", status=CheckStatus.FAILED, hard=True, score=s)
                ],
            )

    tpl = WorkflowTemplate(
        name="i2v",
        graph={"1": {"class_type": "Dummy", "inputs": {"prompt": "", "seed": 0, "image": ""}}},
        bindings=WorkflowBindings(
            workflow="i2v.api.json",
            inputs={
                "positive_prompt": [Binding(node="1", field="prompt")],
                "seed": [Binding(node="1", field="seed")],
                "image": [Binding(node="1", field="image")],
            },
            output=OutputSpec(node="1", extensions=[".mp4"]),
        ),
    )
    fake_comfy = _FakeComfy()
    gates = QualityGates(image=None, video=_FlatVideoGate(), face_analyzer=None)  # type: ignore[arg-type]
    policy = RetryPolicy(cfg.retry, cfg.seed, llm=None)
    runner = ShotRunner(
        project,
        manifest,
        fake_comfy,  # type: ignore[arg-type]
        gates,
        policy,
        {"i2v": tpl},
        RunBudget(20),
        max_concurrency=1,
    )
    runner.run([AssetKind.VIDEO], ["s01"])

    assert fake_comfy.calls == 2
    assert len(shot.video.attempts) == 2
    assert shot.video.status is AssetStatus.EXHAUSTED


def test_open_retry_llm_uses_dedicated_config_and_reuses_identical_qc_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = ProjectConfig()
    cfg.llm = LLMConfig(enabled=True, model="flagship-model")
    cfg.qc.llm = LLMConfig(enabled=True, model="fast-model")
    cfg.retry.llm = LLMConfig(enabled=True, model="fast-model")
    project = Project(tmp_path / "p1", cfg)

    built_models: list[str] = []

    class _StubLLM:
        def __init__(self, model: str) -> None:
            self.model = model
            self.closed = False

        def close(self) -> None:
            self.closed = True

    def _fake_build(proj: Project, config: LLMConfig | None = None) -> _StubLLM:
        target = config or proj.config.llm
        built_models.append(target.model)
        return _StubLLM(target.model)

    monkeypatch.setattr(api, "_build_project_llm", _fake_build)

    # Identical retry.llm and qc.llm reuses qc_llm without building a second client.
    primary = _StubLLM("flagship-model")
    qc = _StubLLM("fast-model")
    with api._open_retry_llm(project, primary, qc) as active:  # type: ignore[arg-type]
        assert active is qc
    assert built_models == []
    assert qc.closed is False

    # Identical retry.llm and primary llm reuses primary without building a second client.
    project.config.retry.llm = LLMConfig(enabled=True, model="flagship-model")
    with api._open_retry_llm(project, primary, qc) as active_prim:  # type: ignore[arg-type]
        assert active_prim is primary
    assert built_models == []

    # Distinct retry.llm builds and closes its own client.
    project.config.retry.llm = LLMConfig(enabled=True, model="retry-mini")
    with api._open_retry_llm(project, primary, qc) as active2:  # type: ignore[arg-type]
        assert active2 is not None and active2.model == "retry-mini"  # type: ignore[attr-defined]
    assert built_models == ["retry-mini"]
    assert active2.closed is True  # type: ignore[attr-defined]


def test_preflight_cpu_singability_warnings_for_lipsync_shots(tmp_path: Path) -> None:
    cfg = ProjectConfig()
    project = Project(tmp_path / "pf", cfg)
    bad_shot = _make_shot(
        shot_id="s01",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.WIDE,
        characters=[],
        face_visibility=FaceVisibilityMode.REAR,
    )
    manifest = _make_manifest([bad_shot], multi_cast=True)
    res = check_assets(project, manifest, {}, kinds=[AssetKind.VIDEO])
    joined = "\n".join(res.warnings)
    assert "no assigned character binding" in joined
    assert "'wide' framing" in joined
    assert "face_visibility='rear'" in joined


def test_review_policy_reject_uses_kind_aware_video_budget() -> None:
    cfg = ProjectConfig()
    shot = _make_shot(start=25.0)
    manifest = _make_manifest([shot])
    review_policy.reject(manifest, shot.id, "Adjust lighting", AssetKind.STILL, cfg, attempts=2)
    assert shot.video.attempts_allowed == cfg.attempt_budget(shot.start, kind=AssetKind.VIDEO) == 2


def test_diminishing_return_skips_when_prior_attempt_skipped_vision_fast_failed() -> None:
    policy = RetryPolicy(RetryConfig(diminishing_return_min_delta=0.05), 42, llm=None)
    state = AssetState(attempts_allowed=3)
    state.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p1",
            qc=QCReport(
                passed=False,
                score=0.50,
                checks=[
                    CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True, score=0.20),
                    CheckResult(
                        name="vision_fast_failed",
                        status=CheckStatus.SKIPPED,
                        detail="fast-failed mechanical QC",
                    ),
                ],
            ),
        ),
        Attempt(
            number=2,
            strategy=RetryStrategy.REWRITE_PROMPT,
            seed=2,
            prompt="p2",
            qc=QCReport(
                passed=False,
                score=0.51,
                checks=[
                    CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True, score=0.22),
                    CheckResult(
                        name="vision_spec", status=CheckStatus.PASSED, hard=True, score=0.9
                    ),
                ],
            ),
        ),
    ]
    assert policy.is_diminishing_return(state, AssetKind.VIDEO) is False


def test_refusal_union_preserves_hero_targets_and_exhausts_without_bounce() -> None:
    """Non-hero refusal rule before hero refusal rule never hides hero targets, and QC fails
    after a refusal-bypassed profile exhaust cleanly even without a matching base QC rule."""
    # Case 1: non-hero refusal rule listed BEFORE hero_only refusal rule.
    rules_ordered = [
        ProfileEscalationRule(
            from_profile="tier_a",
            on_failed_checks=["content_refusal"],
            to_profiles=["tier_b_mid"],
            min_failures=1,
            exhaust_after_chain=True,
        ),
        ProfileEscalationRule(
            from_profile="tier_a",
            on_failed_checks=["content_refusal"],
            to_profiles=["tier_b_mid", "tier_b_hero"],
            min_failures=1,
            exhaust_after_chain=True,
            hero_only=True,
        ),
    ]
    state = AssetState(attempts_allowed=4)
    state.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p1",
            profile_id="tier_a",
            error="content_refusal: blocked",
        ),
        Attempt(
            number=2,
            strategy=RetryStrategy.ESCALATE_PROFILE,
            seed=2,
            prompt="p1",
            profile_id="tier_b_mid",
            error="content_refusal: blocked",
        ),
    ]
    avail = {"tier_a", "tier_b_mid", "tier_b_hero"}
    assert (
        select_escalation_profile(state, rules_ordered, "tier_a", avail, is_hero=True)
        == "tier_b_hero"
    )
    assert select_escalation_profile(state, rules_ordered, "tier_a", avail, is_hero=False) is None

    # Case 2: Refusal bypasses tier_a_pro -> tier_b_mid fails vision_spec -> must exhaust cleanly.
    rules_exhaust = [
        ProfileEscalationRule(
            from_profile="tier_a_cheap",
            on_failed_checks=["content_refusal"],
            to_profiles=["tier_b_mid"],
            min_failures=1,
            exhaust_after_chain=True,
        ),
        ProfileEscalationRule(
            from_profile="tier_a_cheap",
            on_failed_checks=["vision_spec"],
            to_profiles=["tier_a_pro", "tier_b_mid"],
            min_failures=1,
            exhaust_after_chain=True,
            hero_only=True,
        ),
    ]
    state2 = AssetState(attempts_allowed=4)
    state2.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p1",
            profile_id="tier_a_cheap",
            error="content_refusal: blocked",
        ),
        Attempt(
            number=2,
            strategy=RetryStrategy.ESCALATE_PROFILE,
            seed=2,
            prompt="p1",
            profile_id="tier_b_mid",
            qc=QCReport(
                passed=False,
                score=0.4,
                checks=[CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True)],
            ),
        ),
    ]
    avail2 = {"tier_a_cheap", "tier_a_pro", "tier_b_mid"}
    assert (
        select_escalation_profile(state2, rules_exhaust, "tier_a_cheap", avail2, is_hero=True)
        is None
    )
    assert (
        is_escalation_chain_exhausted(state2, rules_exhaust, "tier_a_cheap", avail2, is_hero=True)
        is True
    )

    # Case 3: Chained refusals where the final fallback is unavailable must still exhaust cleanly.
    rules_chained_refusal = [
        ProfileEscalationRule(
            from_profile="tier_a",
            on_failed_checks=["content_refusal"],
            to_profiles=["tier_b", "tier_local"],
            min_failures=1,
            exhaust_after_chain=True,
        ),
        ProfileEscalationRule(
            from_profile="tier_b",
            on_failed_checks=["content_refusal"],
            to_profiles=["tier_local"],
            min_failures=1,
            exhaust_after_chain=True,
        ),
    ]
    state3 = AssetState(attempts_allowed=4)
    state3.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p1",
            profile_id="tier_a",
            error="content_refusal: blocked",
        ),
        Attempt(
            number=2,
            strategy=RetryStrategy.ESCALATE_PROFILE,
            seed=2,
            prompt="p1",
            profile_id="tier_b",
            error="content_refusal: blocked",
        ),
    ]
    avail3 = {"tier_a", "tier_b"}  # tier_local unavailable
    assert select_escalation_profile(state3, rules_chained_refusal, "tier_b", avail3) is None
    assert is_escalation_chain_exhausted(state3, rules_chained_refusal, "tier_b", avail3) is True


def test_hero_escalation_extension_guards_stills_one_shot_caps_and_pending_strategy(
    tmp_path: Path,
) -> None:
    cfg = ProjectConfig()
    cfg.profiles = {
        "i2v": ProfileEntryConfig(workflow="i2v.json"),
        "still": ProfileEntryConfig(workflow="still.json"),
        "hero_tier": ProfileEntryConfig(workflow="hero.json"),
    }
    cfg.retry.profile_escalations = [
        ProfileEscalationRule(
            from_profile="*",
            on_failed_checks=["vision_spec"],
            to_profiles=["hero_tier"],
            min_failures=1,
            exhaust_after_chain=True,
            hero_only=True,
        )
    ]
    project = Project(tmp_path / "hero_guards", cfg)
    hero_shot = _make_shot(
        shot_id="s_hero",
        start=20.0,
        section="Chorus 1",
        framing=Framing.CLOSE_UP,
        shot_type=ShotType.PERFORMANCE,
    )
    manifest = _make_manifest([hero_shot])
    tpl = WorkflowTemplate(
        name="dummy",
        graph={"1": {"class_type": "Dummy", "inputs": {"prompt": "", "seed": 0, "image": ""}}},
        bindings=WorkflowBindings(
            workflow="dummy.api.json",
            inputs={
                "positive_prompt": [Binding(node="1", field="prompt")],
                "seed": [Binding(node="1", field="seed")],
                "image": [Binding(node="1", field="image")],
            },
            output=OutputSpec(node="1", extensions=[".mp4"]),
        ),
    )
    gates = QualityGates(image=None, video=None, face_analyzer=None)  # type: ignore[arg-type]
    policy = RetryPolicy(cfg.retry, cfg.seed, llm=None)
    runner = ShotRunner(
        project,
        manifest,
        None,  # type: ignore[arg-type]
        gates,
        policy,
        {"i2v": tpl, "still": tpl, "hero_tier": tpl},
        RunBudget(20),
    )

    def _failed_attempt(num: int, pid: str) -> Attempt:
        return Attempt(
            number=num,
            strategy=RetryStrategy.INITIAL,
            seed=num,
            prompt="p",
            profile_id=pid,
            qc=QCReport(
                passed=False,
                score=0.4,
                checks=[CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True)],
            ),
        )

    # 1. Stills never receive the +2 hero video escalation extension.
    hero_shot.still.attempts_allowed = 2
    hero_shot.still.attempts = [_failed_attempt(1, "still"), _failed_attempt(2, "still")]
    assert runner._asset_attempts_exhausted(hero_shot, AssetKind.STILL, hero_shot.still) is True

    # 2. Interactive 1-attempt redo (cycle_budget == 1) is never extended.
    hero_shot.video.strategy_reset_through = 2
    hero_shot.video.attempts_allowed = 3
    hero_shot.video.attempts = [
        _failed_attempt(1, "i2v"),
        _failed_attempt(2, "i2v"),
        _failed_attempt(3, "i2v"),
    ]
    assert runner._asset_attempts_exhausted(hero_shot, AssetKind.VIDEO, hero_shot.video) is True

    # 3. Pending strategy or director note blocks the hero-escalation extension.
    hero_shot.video.strategy_reset_through = 0
    hero_shot.video.attempts_allowed = 2
    hero_shot.video.attempts = [_failed_attempt(1, "i2v"), _failed_attempt(2, "i2v")]
    hero_shot.video.pending_strategy = RetryStrategy.NEW_SEED
    assert runner._asset_attempts_exhausted(hero_shot, AssetKind.VIDEO, hero_shot.video) is True
    hero_shot.video.pending_strategy = None
    hero_shot.video.director_note = "Hold camera steady"
    assert runner._asset_attempts_exhausted(hero_shot, AssetKind.VIDEO, hero_shot.video) is True
    hero_shot.video.director_note = None

    # 4. Explicit max_video_attempts=1 is never extended even when max_attempts=4.
    cfg.retry.max_video_attempts = 1
    assert runner._asset_attempts_exhausted(hero_shot, AssetKind.VIDEO, hero_shot.video) is True

    # 5. Clean hero video shot with cycle_budget >= 2 gets the +2 hero-escalation slot.
    cfg.retry.max_video_attempts = 2
    assert runner._asset_attempts_exhausted(hero_shot, AssetKind.VIDEO, hero_shot.video) is False


def test_max_video_attempts_upper_bound_and_escalation_applies_lipsync_simplification(
    tmp_path: Path,
) -> None:
    """max_video_attempts enforces le=10, profile escalation still applies deterministic lipsync
    motion simplification on Attempt 2, uniform low stem bleed is treated as sparse, and sparse
    vocals skip heavy neural lipsync inference when a face analyzer is present."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        RetryConfig(max_video_attempts=11)

    class _ForbiddenLLM(LLMClient):
        def complete_json(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("LLM must not be called for lipsync escalation simplification")

        def complete_text(self, *args: Any, **kwargs: Any) -> str:
            raise AssertionError("LLM must not be called")

        def ping(self) -> None:
            return None

    policy = RetryPolicy(RetryConfig(), project_seed=7, llm=_ForbiddenLLM())
    shot = _make_shot(shot_type=ShotType.LIPSYNC)
    assert shot.spec is not None
    shot.spec = shot.spec.model_copy(update={"camera_move": CameraMove.SLOW_PUSH_IN})
    shot.video.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p1",
            profile_id="lipsync",
            qc=QCReport(
                passed=False,
                score=0.40,
                checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True)],
            ),
        )
    ]
    plan = policy.prepare(shot, AssetKind.VIDEO, available_escalation="backup_lipsync")
    assert plan.strategy is RetryStrategy.ESCALATE_PROFILE
    assert plan.target_profile_id == "backup_lipsync"
    assert shot.video.retry_override is not None
    assert shot.video.retry_override.camera_move is CameraMove.STATIC
    assert shot.video.prompt_override is not None
    assert "Steady frontal vocal delivery" in shot.video.prompt_override

    # Uniform low instrumental stem bleed (0.004 RMS across all frames) must NOT read as active.
    bleed_env = np.full(48, 0.004, dtype=np.float64)
    assert lipsync_mod.active_vocal_ratio(bleed_env) == 0.0

    # Sparse vocal with a face analyzer present skips heavy neural scorer completely.
    sr = 16000
    sparse = np.zeros(int(sr * 4.0), dtype=np.float32)
    t_spike = np.arange(int(sr * 0.2), dtype=np.float32) / sr
    sparse[: len(t_spike)] = 0.25 * np.sin(2.0 * math.pi * 220.0 * t_spike)
    sparse_wav = tmp_path / "bleed_sparse.wav"
    sf.write(str(sparse_wav), sparse, sr)

    class _ExplodingSyncScorer:
        def score(self, *args: Any, **kwargs: Any) -> SyncMeasurement:
            raise AssertionError("Heavy neural scorer must be skipped on sparse vocal")

    class _StubFaceAnalyzer:
        def faces(self, _frame: np.ndarray) -> list[object]:
            return [object()]

    cfg = ProjectConfig()
    cfg.qc.video.lipsync_min_active_vocal_ratio = 0.25
    vqc = VideoQC(
        cfg.qc,
        cfg.video,
        _StubFaceAnalyzer(),  # type: ignore[arg-type]
        None,
        None,
        lipsync_scorer=_ExplodingSyncScorer(),
    )
    manifest = _make_manifest([shot])
    frames = [np.full((64, 64, 3), 120, dtype=np.uint8) for _ in range(48)]
    checks = {c.name: c for c in vqc._lipsync_checks(frames, 12.0, shot, manifest, sparse_wav)}
    assert checks["face_presence"].status is CheckStatus.PASSED
    assert checks["lipsync"].status is CheckStatus.SKIPPED


def test_active_vocal_ratio_ignores_non_finite_frames() -> None:
    """A few NaN/inf frames from a corrupt decode must not mark a sung slice as sparse."""
    sung = np.full(100, 0.2, dtype=np.float64)
    sung[:10] = np.nan
    sung[10] = np.inf
    ratio = lipsync_mod.active_vocal_ratio(sung)
    assert ratio == pytest.approx(0.89)
    assert ratio >= 0.25  # still scored, not skipped as "sparse vocal"
    assert lipsync_mod.active_vocal_ratio(np.full(20, np.nan)) == 0.0
    assert lipsync_mod.active_vocal_ratio(np.array([])) == 0.0
