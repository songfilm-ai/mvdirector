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
