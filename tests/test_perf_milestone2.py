# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit tests for Milestone 2 shot-scoped state-store patching delegation."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import pytest

from mvdirector import api as mvd_api
from mvdirector.models import AudioSlice, Manifest, Shot, ShotType
from mvdirector.project import Project
from mvdirector.store import LocalStateStore


def _make_manifest() -> Manifest:
    return Manifest(
        title="Patch Delegation Test",
        duration=8.0,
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
                type=ShotType.PERFORMANCE,
                section="Verse",
                intensity=0.5,
                still_prompt="Original prompt 1",
            ),
            Shot(
                id="s002",
                index=1,
                start=4.0,
                end=8.0,
                audio_slice=AudioSlice(
                    path="assets/audio_slices/s002.wav",
                    start=4.0,
                    end=8.0,
                    head_handle=0.0,
                ),
                num_frames=97,
                type=ShotType.PERFORMANCE,
                section="Chorus",
                intensity=0.8,
                still_prompt="Original prompt 2",
            ),
        ],
    )


def test_merge_shot_updates_delegates_to_patch_shots_when_supported(tmp_path: Path) -> None:
    mvd_api.init_project(tmp_path)
    base_store = LocalStateStore(tmp_path)
    manifest = _make_manifest()
    base_store.save_manifest(manifest)

    patch_calls: list[dict[str, Any]] = []

    class _PatchableStore(LocalStateStore):
        def patch_shots(
            self,
            shot_field_updates: Mapping[str, Mapping[str, Any]],
            *,
            total_generations_delta: int = 0,
            refresh_reviews_for: Collection[str] | None = None,
            config: Any | None = None,
            return_manifest: bool = True,
        ) -> tuple[bool, Manifest | None]:
            patch_calls.append(
                {
                    "updates": dict(shot_field_updates),
                    "delta": total_generations_delta,
                    "refresh": list(refresh_reviews_for or ()),
                    "has_config": config is not None,
                    "return_manifest": return_manifest,
                }
            )
            return True, (manifest if return_manifest else None)

    project = Project.open(tmp_path, state=_PatchableStore(tmp_path))
    res_none = project.merge_shot_updates(
        {"s001": {"still_prompt": "Updated"}},
        total_generations_delta=1,
        push_assets=False,
        return_manifest=False,
    )
    assert res_none is None
    assert len(patch_calls) == 1
    assert patch_calls[0]["return_manifest"] is False
    assert patch_calls[0]["delta"] == 1
    assert patch_calls[0]["has_config"] is True

    res_full = project.merge_shot_updates(
        {"s002": {"still_prompt": "Updated 2"}},
        push_assets=False,
        return_manifest=True,
    )
    assert res_full is manifest
    assert patch_calls[1]["return_manifest"] is True


def test_merge_shot_updates_falls_back_when_patch_shots_declines(tmp_path: Path) -> None:
    mvd_api.init_project(tmp_path)
    base_store = LocalStateStore(tmp_path)
    base_store.save_manifest(_make_manifest())

    class _DecliningStore(LocalStateStore):
        def patch_shots(self, *_args: Any, **_kwargs: Any) -> tuple[bool, Manifest | None]:
            return False, None

    project = Project.open(tmp_path, state=_DecliningStore(tmp_path))
    updated = project.merge_shot_updates(
        {"s001": {"still_prompt": "Fallback prompt"}},
        total_generations_delta=2,
        push_assets=False,
    )
    assert updated.shots[0].still_prompt == "Fallback prompt"
    assert updated.shots[1].still_prompt == "Original prompt 2"
    assert updated.total_generations == 2


def test_merge_shot_updates_prefers_storage_push_paths_with_fallback(tmp_path: Path) -> None:
    mvd_api.init_project(tmp_path)
    base_store = LocalStateStore(tmp_path)
    base_store.save_manifest(_make_manifest())

    class _TargetedStorage:
        def __init__(self, *, accept: bool) -> None:
            self.accept = accept
            self.pushed_paths: list[list[str]] = []
            self.full_pushes = 0

        def pull(self) -> None:
            return None

        def push(self) -> None:
            self.full_pushes += 1

        def push_paths(self, paths: list[str]) -> bool:
            self.pushed_paths.append(list(paths))
            return self.accept

    update_payload = {
        "s001": {
            "still": {
                "status": "passed",
                "selected_attempt": 1,
                "attempts": [
                    {
                        "number": 1,
                        "strategy": "initial",
                        "seed": 7,
                        "prompt": "test",
                        "path": "assets/stills/s001_a01.png",
                    }
                ],
            }
        }
    }

    st_ok = _TargetedStorage(accept=True)
    proj_ok = Project.open(tmp_path, storage=st_ok)
    proj_ok.merge_shot_updates(update_payload, push_assets=True, return_manifest=False)
    assert st_ok.pushed_paths == [["assets/stills/s001_a01.png"]]
    assert st_ok.full_pushes == 0

    st_fallback = _TargetedStorage(accept=False)
    proj_fb = Project.open(tmp_path, storage=st_fallback)
    proj_fb.merge_shot_updates(update_payload, push_assets=True, return_manifest=False)
    assert st_fallback.pushed_paths == [["assets/stills/s001_a01.png"]]
    assert st_fallback.full_pushes == 1


def test_merge_shot_updates_persists_escalated_types_via_patch_shots_and_fallback(
    tmp_path: Path,
) -> None:
    """add_escalated_types must forward to patch_shots and also persist in fallback paths."""
    mvd_api.init_project(tmp_path)
    base_manifest = _make_manifest()
    proj_seed = Project.open(tmp_path)
    proj_seed.save_manifest(base_manifest)

    # 1) Delegated state store supporting add_escalated_types receives validated values.
    recorded: list[dict[str, Any]] = []

    class _EscalationPatchStore(LocalStateStore):
        def patch_shots(
            self,
            shot_field_updates: Mapping[str, Mapping[str, Any]],
            *,
            total_generations_delta: int = 0,
            refresh_reviews_for: Collection[str] | None = None,
            add_escalated_types: Collection[str] | None = None,
            config: Any | None = None,
            return_manifest: bool = True,
        ) -> tuple[bool, Manifest | None]:
            recorded.append(
                {
                    "updates": dict(shot_field_updates),
                    "escalated": list(add_escalated_types or ()),
                }
            )
            return True, (self.load_manifest() if return_manifest else None)

    proj_fast = Project.open(tmp_path, state=_EscalationPatchStore(tmp_path))
    proj_fast.merge_shot_updates(
        {"s001": {"still_prompt": "Updated framing"}},
        add_escalated_types=[ShotType.LIPSYNC, "lipsync", "performance"],
        push_assets=False,
        return_manifest=False,
    )
    assert len(recorded) == 1
    assert recorded[0]["escalated"] == ["lipsync", "performance"]

    # 2) Older patch_shots signature without add_escalated_types falls back cleanly.
    class _LegacyPatchStore(LocalStateStore):
        def __init__(self, root: Path) -> None:
            super().__init__(root)
            self.called = 0

        def patch_shots(
            self,
            shot_field_updates: Mapping[str, Mapping[str, Any]],
            *,
            total_generations_delta: int = 0,
            refresh_reviews_for: Collection[str] | None = None,
            config: Any | None = None,
            return_manifest: bool = True,
        ) -> tuple[bool, Manifest | None]:
            del shot_field_updates, total_generations_delta, refresh_reviews_for, config
            self.called += 1
            return True, (self.load_manifest() if return_manifest else None)

    legacy_store = _LegacyPatchStore(tmp_path)
    proj_legacy = Project.open(tmp_path, state=legacy_store)
    updated = proj_legacy.merge_shot_updates(
        {"s001": {"still_prompt": "Fallback framing"}},
        add_escalated_types=["lipsync"],
        push_assets=False,
    )
    assert legacy_store.called == 0
    assert updated is not None
    assert ShotType.LIPSYNC in updated.escalated_types
    reloaded = proj_legacy.load_manifest()
    assert ShotType.LIPSYNC in reloaded.escalated_types
    assert reloaded.shot("s001").still_prompt == "Fallback framing"

    # 3) Invalid ShotType values are rejected loudly.
    with pytest.raises(ValueError):
        proj_legacy.merge_shot_updates(
            {"s001": {"still_prompt": "Bad"}},
            add_escalated_types=["invalid_shot_type"],
            push_assets=False,
        )


def test_collect_shot_update_asset_paths_covers_auxiliary_and_repair_assets() -> None:
    from mvdirector.project import _collect_shot_update_asset_paths

    paths = _collect_shot_update_asset_paths(
        {
            "s001": {
                "end_frame_path": "assets/stills/s001_end.png",
                "driving_video": "assets/driving/s001.mp4",
                "previz_video": "assets/previz/s001.mp4",
                "previz_depth_video": "assets/previz/s001_depth.mp4",
                "previz_frame": "assets/previz/s001_frame.png",
                "sketch_image": "assets/sketches/s001.png",
                "draft_grid_sheet": "assets/grids/verse.png",
                "sfx_path": "assets/sfx/s001.wav",
                "post_recolor_mask": "assets/masks/s001_recolor.png",
                "audio_slice": {"path": "assets/audio_slices/s001.wav"},
                "still": {
                    "upscaled_path": "assets/stills/s001_up.png",
                    "param_overrides": {
                        "repair_mask": "assets/masks/s001_mask.png",
                        "repair_markup": "assets/masks/s001_markup.png",
                    },
                    "attempts": [{"path": "assets/stills/s001_a01.png"}],
                },
                "video": {
                    "upscaled_path": "assets/videos/s001_up.mp4",
                    "attempts": [{"path": "assets/videos/s001_a01.mp4"}],
                },
            }
        }
    )
    assert paths == [
        "assets/stills/s001_end.png",
        "assets/driving/s001.mp4",
        "assets/previz/s001.mp4",
        "assets/previz/s001_depth.mp4",
        "assets/previz/s001_frame.png",
        "assets/sketches/s001.png",
        "assets/grids/verse.png",
        "assets/sfx/s001.wav",
        "assets/masks/s001_recolor.png",
        "assets/audio_slices/s001.wav",
        "assets/stills/s001_up.png",
        "assets/masks/s001_mask.png",
        "assets/masks/s001_markup.png",
        "assets/stills/s001_a01.png",
        "assets/videos/s001_up.mp4",
        "assets/videos/s001_a01.mp4",
    ]
