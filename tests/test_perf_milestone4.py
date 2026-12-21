# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit tests for Milestone 4 split planner LLM slot and shot-aware provider routing."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from mvdirector import api as mvd_api
from mvdirector.comfy.provider import ShotAwareComfyProvider
from mvdirector.config import LLMConfig, ProjectConfig
from mvdirector.errors import ConfigError
from mvdirector.models import Analysis, AssetKind, AudioSlice, Manifest, Shot, ShotType
from mvdirector.planning import planner


def test_planning_config_shots_llm_and_build_manifest_split_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = ProjectConfig(
        title="Split Planner Test",
        llm=LLMConfig(
            enabled=True,
            provider="openai_compatible",
            base_url="http://localhost:1234/v1",
            model="primary-bible-model",
        ),
    )
    cfg.planning.shots_llm = LLMConfig(
        enabled=True,
        provider="openai_compatible",
        base_url="http://localhost:1234/v1",
        model="fast-shots-model",
    )
    assert cfg.planning.shots_llm.model == "fast-shots-model"

    recorded: dict[str, Any] = {}
    primary_client = object()
    shots_client = object()
    dummy_manifest = Manifest(
        title="Split Planner Test",
        duration=8.0,
        fps=24,
        shots=[
            Shot(
                id="s001",
                index=0,
                start=0.0,
                end=4.0,
                audio_slice=AudioSlice(
                    path="assets/audio_slices/s001.wav", start=0.0, end=4.0, head_handle=0.0
                ),
                num_frames=97,
                type=ShotType.BROLL,
                section="Verse",
                intensity=0.5,
            )
        ],
    )

    def _fake_treatment(*args: Any, **_kwargs: Any) -> tuple[Manifest, set[str]]:
        recorded["treatment_llm"] = args[4]
        return dummy_manifest, set()

    def _fake_direct(*args: Any, **_kwargs: Any) -> Manifest:
        recorded["direct_llm"] = args[5]
        return dummy_manifest

    monkeypatch.setattr(planner, "_build_treatment_internal", _fake_treatment)
    monkeypatch.setattr(planner, "direct_manifest_shots", _fake_direct)

    analysis = Analysis(
        duration=8.0,
        tempo_bpm=120.0,
        beats=[0.0, 0.5, 1.0],
        bars=[0.0, 2.0, 4.0],
        bar_intensity=[0.5, 0.7, 0.8],
        vocal_windows=[],
    )

    # Arm A: shots_llm=None -> single primary client handles both treatment and shot direction.
    planner.build_manifest(cfg, analysis, "", "", primary_client)  # type: ignore[arg-type]
    assert recorded["treatment_llm"] is primary_client
    assert recorded["direct_llm"] is primary_client

    # Arm B: shots_llm provided -> primary handles treatment, secondary handles shot direction.
    planner.build_manifest(
        cfg,
        analysis,
        "",
        "",
        primary_client,  # type: ignore[arg-type]
        shots_llm=shots_client,  # type: ignore[arg-type]
    )
    assert recorded["treatment_llm"] is primary_client
    assert recorded["direct_llm"] is shots_client


def test_shot_aware_comfy_provider_protocol_and_unsafe_workflow_override_rejected(
    tmp_path: Path,
) -> None:
    class _ShotProvider:
        @contextmanager
        def lease(self, _project: Any) -> Iterator[Any]:
            yield object()

        @contextmanager
        def lease_for_shot(
            self,
            _project: Any,
            *,
            shot_id: str,
            profile_id: str | None = None,
            vram_class: str = "",
        ) -> Iterator[Any]:
            del shot_id, profile_id, vram_class
            yield object()

    assert isinstance(_ShotProvider(), ShotAwareComfyProvider)

    mvd_api.init_project(tmp_path)
    proj = mvd_api.open_project(tmp_path)
    proj.state.save_manifest(
        Manifest(
            title="Path Guard Test",
            duration=4.0,
            fps=24,
            shots=[
                Shot(
                    id="s001",
                    index=0,
                    start=0.0,
                    end=4.0,
                    audio_slice=AudioSlice(
                        path="assets/audio_slices/s001.wav",
                        start=0.0,
                        end=4.0,
                        head_handle=0.0,
                    ),
                    num_frames=97,
                    type=ShotType.BROLL,
                    section="Verse",
                    intensity=0.5,
                )
            ],
        )
    )
    with pytest.raises(ConfigError, match="Unsafe shot workflow override"):
        mvd_api.generate(
            proj,
            [AssetKind.VIDEO],
            skip_preflight=True,
            shot_workflow_overrides={"s001": "../outside.bindings.json"},
        )


def test_resolve_profile_preserves_escalation_and_missing_asset_fallback_with_shot_override(
    tmp_path: Path,
) -> None:
    """Per-shot video profiles preserve escalation persistence and missing-asset fallback."""
    from mvdirector.comfy.profiles import ProfileCapabilities, ProfileMetadata, ResolvedProfile
    from mvdirector.comfy.router import ProfileRouter
    from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
    from mvdirector.generation.runner import RunBudget, ShotRunner
    from mvdirector.models import Attempt, RetryStrategy
    from mvdirector.qc.factory import QualityGates
    from mvdirector.retry import RetryPolicy

    mvd_api.init_project(tmp_path)
    proj = mvd_api.open_project(tmp_path)
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s001.wav", start=0.0, end=4.0, head_handle=0.0
        ),
        num_frames=97,
        type=ShotType.BROLL,
        section="Verse",
        intensity=0.5,
    )
    manifest = Manifest(title="Override Escalation", duration=4.0, fps=24, shots=[shot])

    def _make_profile(pid: str, *, required: list[str] | None = None) -> ResolvedProfile:
        tpl = WorkflowTemplate(
            name=pid,
            bindings=WorkflowBindings(
                workflow=f"{pid}.json",
                inputs={},
                required=required or [],
            ),
            graph={},
        )
        return ResolvedProfile(
            profile_id=pid,
            template=tpl,
            metadata=ProfileMetadata(
                id=pid,
                capabilities=ProfileCapabilities(modality="video", inputs={"single_still"}),
            ),
        )

    base_prof = _make_profile("base_i2v")
    escalated_prof = _make_profile("escalated_i2v")
    needs_end_prof = _make_profile("flf_override", required=["end_image"])

    router = ProfileRouter(
        profiles={
            "base_i2v": base_prof,
            "escalated_i2v": escalated_prof,
            "flf_override": needs_end_prof,
        },
        routing=proj.config.routing,
        policy=proj.config.policy,
    )
    dummy_gates = QualityGates(image=object(), video=object(), face_analyzer=None)  # type: ignore[arg-type]

    runner = ShotRunner(
        proj,
        manifest,
        comfy=object(),  # type: ignore[arg-type]
        gates=dummy_gates,
        policy=RetryPolicy(proj.config.retry, 1, None),
        templates={},
        budget=RunBudget(10),
        router=router,
        shot_video_profiles={"s001": needs_end_prof},
    )

    # Missing required end_image on the per-shot override must fall back instead of returning early.
    resolved_missing = runner._resolve_profile(shot, AssetKind.VIDEO)
    assert resolved_missing is not None
    assert resolved_missing.profile_id == "base_i2v"

    # Once a shot has escalated to escalated_i2v, subsequent resolves keep the escalated profile.
    runner_esc = ShotRunner(
        proj,
        manifest,
        comfy=object(),  # type: ignore[arg-type]
        gates=dummy_gates,
        policy=RetryPolicy(proj.config.retry, 1, None),
        templates={},
        budget=RunBudget(10),
        router=router,
        shot_video_profiles={"s001": base_prof},
    )
    shot.video.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.ESCALATE_PROFILE,
            seed=42,
            prompt="test",
            profile_id="escalated_i2v",
        )
    )
    resolved_esc = runner_esc._resolve_profile(shot, AssetKind.VIDEO)
    assert resolved_esc is not None
    assert resolved_esc.profile_id == "escalated_i2v"


def test_acquire_shot_client_forwards_asset_kind_and_supports_legacy_providers(
    tmp_path: Path,
) -> None:
    from mvdirector.generation.runner import RunBudget, ShotRunner
    from mvdirector.qc.factory import QualityGates
    from mvdirector.retry import RetryPolicy

    mvd_api.init_project(tmp_path)
    proj = mvd_api.open_project(tmp_path)
    manifest = Manifest(title="Lease Kind Test", duration=4.0, fps=24, shots=[])
    dummy_gates = QualityGates(image=object(), video=object(), face_analyzer=None)  # type: ignore[arg-type]

    calls: list[tuple[str, str]] = []

    class _KindAwareProvider:
        @contextmanager
        def lease(self, _project: Any) -> Iterator[Any]:
            yield object()

        @contextmanager
        def lease_for_shot(
            self,
            _project: Any,
            *,
            shot_id: str,
            profile_id: str | None = None,
            vram_class: str = "",
            asset_kind: str = "",
        ) -> Iterator[Any]:
            del profile_id, vram_class
            calls.append((shot_id, asset_kind))
            yield object()

    runner = ShotRunner(
        proj,
        manifest,
        comfy=object(),  # type: ignore[arg-type]
        gates=dummy_gates,
        policy=RetryPolicy(proj.config.retry, 1, None),
        templates={},
        budget=RunBudget(10),
        comfy_provider=_KindAwareProvider(),  # type: ignore[arg-type]
    )
    c1, h1 = runner._acquire_shot_client(shot_id="s001", asset_kind=AssetKind.STILL)
    runner._release_shot_client(c1, h1)
    c2, h2 = runner._acquire_shot_client(shot_id="s001", asset_kind=AssetKind.VIDEO)
    runner._release_shot_client(c2, h2)
    assert calls == [("s001", "still"), ("s001", "video")]

    # Legacy 3-kwarg ShotAwareComfyProvider (no asset_kind parameter) still works without TypeError.
    legacy_calls: list[str] = []

    class _LegacyShotProvider:
        @contextmanager
        def lease(self, _project: Any) -> Iterator[Any]:
            yield object()

        @contextmanager
        def lease_for_shot(
            self,
            _project: Any,
            *,
            shot_id: str,
            profile_id: str | None = None,
            vram_class: str = "",
        ) -> Iterator[Any]:
            del profile_id, vram_class
            legacy_calls.append(shot_id)
            yield object()

    runner_legacy = ShotRunner(
        proj,
        manifest,
        comfy=object(),  # type: ignore[arg-type]
        gates=dummy_gates,
        policy=RetryPolicy(proj.config.retry, 1, None),
        templates={},
        budget=RunBudget(10),
        comfy_provider=_LegacyShotProvider(),  # type: ignore[arg-type]
    )
    c3, h3 = runner_legacy._acquire_shot_client(shot_id="s002", asset_kind=AssetKind.STILL)
    runner_legacy._release_shot_client(c3, h3)
    assert legacy_calls == ["s002"]


def test_run_dag_respects_shot_pool_limit_without_starving_other_pools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When pool A is at capacity, idle workers pick ready shots from pool B without blocking."""
    import threading
    import time

    from mvdirector.comfy.profiles import ProfileCapabilities, ProfileMetadata, ResolvedProfile
    from mvdirector.comfy.router import ProfileRouter
    from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
    from mvdirector.generation.runner import RunBudget, ShotRunner, _PreparedAttempt
    from mvdirector.models import AssetStatus, Attempt, QCReport, RetryStrategy
    from mvdirector.qc.factory import QualityGates
    from mvdirector.retry import RetryPolicy

    mvd_api.init_project(tmp_path)
    proj = mvd_api.open_project(tmp_path)
    proj.config.comfy.max_concurrency = 2
    dummy_gates = QualityGates(image=object(), video=object(), face_analyzer=None)  # type: ignore[arg-type]
    base_prof = ResolvedProfile(
        profile_id="base_i2v",
        template=WorkflowTemplate(
            name="base_i2v",
            bindings=WorkflowBindings(workflow="base_i2v.json", inputs={}),
            graph={},
        ),
        metadata=ProfileMetadata(
            id="base_i2v",
            capabilities=ProfileCapabilities(modality="video", inputs={"single_still"}),
        ),
    )
    router = ProfileRouter(
        profiles={"base_i2v": base_prof},
        routing=proj.config.routing,
        policy=proj.config.policy,
    )

    # Queue order puts two Pool A shots ahead of Pool B shot.
    shots = [
        Shot(
            id=f"s00{i}",
            index=i - 1,
            start=(i - 1) * 4.0,
            end=i * 4.0,
            audio_slice=AudioSlice(
                path=f"assets/audio_slices/s00{i}.wav",
                start=(i - 1) * 4.0,
                end=i * 4.0,
                head_handle=0.0,
            ),
            num_frames=97,
            type=ShotType.BROLL,
            section="Verse",
            intensity=0.5,
        )
        for i in (1, 2, 3)
    ]
    for s in shots:
        s.still.status = AssetStatus.PASSED
        s.video.attempts_allowed = 2
    manifest = Manifest(title="Pool Limit Test", duration=12.0, fps=24, shots=shots)

    pool_map = {"s001": ("pool_a", 1), "s002": ("pool_a", 1), "s003": ("pool_b", 1)}

    class _PoolLimitedProvider:
        @contextmanager
        def lease(self, _project: Any) -> Iterator[Any]:
            yield object()

        @contextmanager
        def lease_for_shot(
            self,
            _project: Any,
            *,
            shot_id: str,
            profile_id: str | None = None,
            vram_class: str = "",
            asset_kind: str = "",
        ) -> Iterator[Any]:
            del shot_id, profile_id, vram_class, asset_kind
            yield object()

        def shot_pool_limit(self, shot_id: str, asset_kind: str = "") -> tuple[str, int] | None:
            del asset_kind
            return pool_map.get(shot_id)

    runner = ShotRunner(
        proj,
        manifest,
        comfy=object(),  # type: ignore[arg-type]
        gates=dummy_gates,
        policy=RetryPolicy(proj.config.retry, 1, None),
        templates={},
        budget=RunBudget(10),
        max_concurrency=2,
        router=router,
        comfy_provider=_PoolLimitedProvider(),  # type: ignore[arg-type]
    )

    s001_started = threading.Event()
    s003_started = threading.Event()
    concurrent_a_and_b = threading.Event()
    lock = threading.Lock()
    active_by_pool: dict[str, int] = {}
    max_active_a = 0

    def _fake_prepare(
        shot: Shot,
        kind: AssetKind,
        plan: Any,
        **_kwargs: Any,
    ) -> _PreparedAttempt:
        pool_key = pool_map[shot.id][0]
        with lock:
            active_by_pool[pool_key] = active_by_pool.get(pool_key, 0) + 1
            nonlocal max_active_a
            max_active_a = max(max_active_a, active_by_pool.get("pool_a", 0))
        if shot.id == "s001":
            s001_started.set()
            if s003_started.wait(timeout=2.0):
                concurrent_a_and_b.set()
        elif shot.id == "s003":
            s003_started.set()
            if s001_started.wait(timeout=2.0):
                concurrent_a_and_b.set()
        else:
            time.sleep(0.01)
        with lock:
            active_by_pool[pool_key] -= 1
        att = Attempt(
            number=plan.number, strategy=RetryStrategy.INITIAL, seed=plan.seed, prompt="p"
        )
        return _PreparedAttempt(
            shot=shot,
            kind=kind,
            plan=plan,
            attempt=att,
            destination=tmp_path / f"{shot.id}.mp4",
            prev_attempt=None,
            has_explicit_instruction=False,
        )

    def _fake_eval(prepared: _PreparedAttempt) -> None:
        prepared.attempt.qc = QCReport(passed=True, score=1.0, checks=[])

    monkeypatch.setattr(runner, "_prepare_attempt_render", _fake_prepare)
    monkeypatch.setattr(runner, "_render_prepared_attempt", lambda *_a, **_kw: None)
    monkeypatch.setattr(runner, "_evaluate_prepared_attempt", _fake_eval)
    monkeypatch.setattr(runner, "_persist_manifest", lambda *_a, **_kw: None)

    runner._run_dag(shots, AssetKind.VIDEO, sort_ready=False)

    assert concurrent_a_and_b.is_set(), (
        "Pool B shot s003 should run concurrently while Pool A is at cap=1"
    )
    assert max_active_a == 1, "Pool A concurrency must not exceed shot_pool_limit cap=1"
    assert all(s.video.status is AssetStatus.PASSED for s in shots)
