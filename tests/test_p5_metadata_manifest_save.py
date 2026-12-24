# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for PR-W1.4: metadata-only manifest persistence and zero-push api._decide."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from mvdirector import api as mvd_api
from mvdirector.config import ProjectConfig
from mvdirector.errors import MVDError, ProjectLocked
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Manifest,
    QCReport,
    RetryStrategy,
    Shot,
    ShotType,
)
from mvdirector.project import Project
from mvdirector.store import LocalAssetStorage


class _CountingStorage(LocalAssetStorage):
    """AssetStorage spy that records push() invocations."""

    def __init__(self) -> None:
        super().__init__()
        self.push_calls = 0

    def push(self) -> None:
        self.push_calls += 1
        super().push()


class _TrackingLockState:
    """Wrapper around a ProjectState that records run_lock acquisitions."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.lock_entries = 0
        self.save_calls = 0
        self.lock_held = False
        self.saved_while_locked: list[bool] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @contextmanager
    def lock(self) -> Iterator[None]:
        self.lock_entries += 1
        self.lock_held = True
        try:
            with self._inner.lock():
                yield
        finally:
            self.lock_held = False

    def save_manifest(self, manifest: Manifest) -> None:
        self.saved_while_locked.append(self.lock_held)
        self.save_calls += 1
        self._inner.save_manifest(manifest)


def _make_project_with_spy(tmp_path: Path) -> tuple[Project, _CountingStorage, _TrackingLockState]:
    cfg = ProjectConfig(title="Metadata Fast Path Test")
    storage = _CountingStorage()
    proj = Project(tmp_path, cfg, storage=storage)
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=3.0,
        audio_slice=AudioSlice(
            path="assets/audio_slices/s001.wav",
            start=0.0,
            end=3.0,
            head_handle=0.0,
        ),
        num_frames=73,
        type=ShotType.LIPSYNC,
        still_prompt="singer close-up",
        motion_prompt="singer sings",
        still=AssetState(
            status=AssetStatus.EXHAUSTED,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="still",
                    path="assets/stills/s001_001.png",
                    qc=QCReport(passed=False, score=0.6),
                    rendered_shot_type=ShotType.LIPSYNC,
                )
            ],
        ),
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=2,
                    prompt="video",
                    path="assets/videos/s001_001.mp4",
                    qc=QCReport(passed=True, score=0.92),
                    rendered_shot_type=ShotType.LIPSYNC,
                )
            ],
        ),
    )
    manifest = Manifest(title="Metadata Fast Path Test", duration=3.0, fps=24, shots=[shot])
    proj.save_manifest(manifest)
    assert storage.push_calls == 1
    storage.push_calls = 0

    tracked_state = _TrackingLockState(proj.state)
    proj.state = tracked_state  # type: ignore[assignment]
    return proj, storage, tracked_state


def test_edit_manifest_metadata_persists_under_lock_without_push(tmp_path: Path) -> None:
    """edit_manifest_metadata() acquires run_lock, bumps updated_at, and skips storage.push()."""
    proj, storage, tracked_state = _make_project_with_spy(tmp_path)
    before_updated = proj.load_manifest().updated_at

    with proj.edit_manifest_metadata() as manifest:
        manifest.visual_bible.style = "high-contrast documentary realism"

    assert storage.push_calls == 0
    assert tracked_state.lock_entries == 1
    assert tracked_state.save_calls == 1
    assert tracked_state.saved_while_locked == [True]
    reloaded = proj.load_manifest()
    assert reloaded.visual_bible.style == "high-contrast documentary realism"
    assert reloaded.updated_at >= before_updated


def test_edit_manifest_metadata_does_not_persist_on_error(tmp_path: Path) -> None:
    """Exceptions inside edit_manifest_metadata() leave the persisted manifest untouched."""
    proj, storage, tracked_state = _make_project_with_spy(tmp_path)
    before_style = proj.load_manifest().visual_bible.style

    with pytest.raises(RuntimeError, match="boom"), proj.edit_manifest_metadata() as manifest:
        manifest.visual_bible.style = "corrupted partial edit"
        raise RuntimeError("boom")

    assert storage.push_calls == 0
    assert tracked_state.lock_entries == 1
    assert tracked_state.save_calls == 0
    assert proj.load_manifest().visual_bible.style == before_style


def test_edit_manifest_metadata_rejects_invalid_lock_wait_and_respects_lock(tmp_path: Path) -> None:
    """Invalid lock_wait_seconds fails fast and an active run_lock raises ProjectLocked."""
    proj, storage, _ = _make_project_with_spy(tmp_path)
    for bad in (True, False, float("nan"), float("inf")):
        with (
            pytest.raises(ValueError, match="finite number"),
            proj.edit_manifest_metadata(lock_wait_seconds=bad),  # type: ignore[arg-type]
        ):
            pass

    with (
        proj.run_lock(),
        pytest.raises(ProjectLocked),
        proj.edit_manifest_metadata(lock_wait_seconds=0.0),
    ):
        pass
    assert storage.push_calls == 0


def test_api_decide_approve_and_reject_skip_storage_push(tmp_path: Path) -> None:
    """api.approve (still & video) and api.reject persist metadata with zero storage.push()."""
    proj, storage, tracked_state = _make_project_with_spy(tmp_path)

    mvd_api.approve(proj, ["s001"], still=True)
    assert storage.push_calls == 0
    reloaded = proj.load_manifest()
    assert reloaded.shot("s001").still.accepted_by_reviewer is True
    assert reloaded.shot("s001").still.reviewer_approved is True
    assert reloaded.shot("s001").still.reviewer_approved_attempt == 1

    mvd_api.approve(proj, ["s001"])
    assert storage.push_calls == 0
    reloaded = proj.load_manifest()
    assert reloaded.shot("s001").video.reviewer_approved is True
    assert reloaded.shot("s001").video.reviewer_approved_attempt == 1

    mvd_api.reject(proj, "s001", "reframe slightly wider", target=AssetKind.VIDEO)
    assert storage.push_calls == 0
    reloaded = proj.load_manifest()
    assert reloaded.shot("s001").video.status is AssetStatus.PENDING
    assert reloaded.shot("s001").video.reviewer_approved is False
    assert tracked_state.lock_entries == 3
    assert tracked_state.save_calls == 3
    assert tracked_state.saved_while_locked == [True, True, True]

    with pytest.raises(MVDError):
        mvd_api.approve(proj, ["does_not_exist"])
    assert storage.push_calls == 0


def test_asset_writing_save_manifest_and_edit_manifest_still_push_media(tmp_path: Path) -> None:
    """save_manifest() and edit_manifest() preserve the asset-first storage.push() guarantee."""
    proj, storage, _ = _make_project_with_spy(tmp_path)

    manifest = proj.load_manifest()
    proj.save_manifest(manifest)
    assert storage.push_calls == 1

    with proj.edit_manifest() as editable:
        editable.title = "Updated With Asset Push"
    assert storage.push_calls == 2
    assert proj.load_manifest().title == "Updated With Asset Push"
