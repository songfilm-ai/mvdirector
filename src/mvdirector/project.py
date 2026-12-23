# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""A project is one song: a folder holding config, inputs, the manifest and all assets."""

from __future__ import annotations

import copy
import hashlib
import inspect
import math
import os
import random
import re
import sys
import time
from collections.abc import Collection, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, Literal, overload

from mvdirector.config import CONFIG_FILENAME, ProjectConfig, load_config
from mvdirector.dotenv import read_project_dotenv
from mvdirector.errors import ConfigError, ProjectLocked
from mvdirector.models import (
    Analysis,
    AssetKind,
    Manifest,
    Shot,
    ShotType,
    utc_now,
    validate_safe_id,
)
from mvdirector.store import (
    AssetStorage,
    LocalAssetStorage,
    LocalStateStore,
    StateStore,
    atomic_write,
    path_is_file,
)

_ASSET_EXTENSION = {AssetKind.STILL: ".png", AssetKind.VIDEO: ".mp4"}


def _resolve(path: Path, shown: str | Path) -> Path:
    """``path.resolve()`` that reports an unusable path as a ``ConfigError``, not a traceback.

    A symlink loop raises ``RuntimeError`` (``OSError`` from Python 3.13) and a NUL byte, which a
    quoted ``"\\0"`` in project.yaml produces, raises ``ValueError``.
    """
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ConfigError(f"Path '{shown}' cannot be used: {exc}") from exc


def _path_exists(path: Path) -> bool:
    """``Path.exists()`` that answers False for a path the OS rejects (e.g. ENAMETOOLONG)."""
    try:
        return path.exists()
    except OSError:
        return False


def require_safe_id(value: str, label: str) -> str:
    try:
        return validate_safe_id(value, label)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


_require_safe_id = require_safe_id


def _collect_shot_update_asset_paths(
    shot_field_updates: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Extract unique relative asset paths referenced by ``shot_field_updates``."""
    paths: list[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        if isinstance(raw, str):
            cleaned = raw.strip().lstrip("/")
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                paths.append(cleaned)

    for updates in shot_field_updates.values():
        if not isinstance(updates, Mapping):
            continue
        for direct_key in (
            "end_frame_path",
            "driving_video",
            "previz_video",
            "previz_depth_video",
            "previz_frame",
            "sketch_image",
            "draft_grid_sheet",
            "sfx_path",
            "post_recolor_mask",
        ):
            _add(updates.get(direct_key))
        audio_slice = updates.get("audio_slice")
        if isinstance(audio_slice, Mapping):
            _add(audio_slice.get("path"))
        for kind in ("still", "video"):
            asset = updates.get(kind)
            if not isinstance(asset, Mapping):
                continue
            _add(asset.get("upscaled_path"))
            param_overrides = asset.get("param_overrides")
            if isinstance(param_overrides, Mapping):
                for param_key in ("repair_mask", "repair_markup"):
                    _add(param_overrides.get(param_key))
            attempts = asset.get("attempts")
            if isinstance(attempts, list):
                for att in attempts:
                    if isinstance(att, Mapping):
                        _add(att.get("path"))
            param_overrides = asset.get("param_overrides")
            if isinstance(param_overrides, Mapping):
                for key in ("repair_mask", "repair_markup"):
                    _add(param_overrides.get(key))
    return paths


class Project:
    """Resolves paths inside a project folder and loads/saves its state files."""

    def __init__(
        self,
        root: Path,
        config: ProjectConfig,
        state: StateStore | None = None,
        storage: AssetStorage | None = None,
        *,
        dotenv: Mapping[str, str] | None = None,
    ) -> None:
        self.root = root.resolve()
        self.config = config
        self.state: StateStore = state or LocalStateStore(self.root)
        self.storage: AssetStorage = storage or LocalAssetStorage()
        self._dotenv: dict[str, str] = dict(dotenv) if dotenv else {}

    @classmethod
    def open(
        cls,
        root: Path,
        state: StateStore | None = None,
        storage: AssetStorage | None = None,
    ) -> Project:
        """Open a workspace folder. `state` and `storage` default to the local implementations."""
        root_path = Path(root)
        dotenv = read_project_dotenv(root_path)
        effective_env = {**dotenv, **os.environ}
        config = load_config(root_path / CONFIG_FILENAME, environ=effective_env)
        return cls(root_path, config, state, storage, dotenv=dotenv)

    def environ(self) -> dict[str, str]:
        """Project-scoped ``.env`` variables overlaid with ``os.environ`` (shell always wins)."""
        if not self._dotenv:
            return dict(os.environ)
        return {**self._dotenv, **os.environ}

    # ------------------------------------------------------------------ paths

    def path(self, relative: str | Path) -> Path:
        """Absolute path for a project-relative path, rejecting any escape outside root."""
        raw = Path(relative)
        if raw.is_absolute():
            raise ConfigError(
                f"Path '{relative}' must be relative to the project folder ({self.root})."
            )
        resolved = _resolve(self.root / raw, relative)
        if not resolved.is_relative_to(self.root):
            raise ConfigError(f"Path '{relative}' escapes the project folder ({self.root}).")
        return resolved

    def write_text(self, relative: str | Path, text: str) -> Path:
        """Atomically write UTF-8 text to a project-relative path."""
        target = self.path(relative)
        atomic_write(target, text)
        return target

    def rel(self, absolute: Path) -> str:
        """Project-relative POSIX string, the form stored in the manifest."""
        resolved = _resolve(Path(absolute), absolute)
        if not resolved.is_relative_to(self.root):
            raise ConfigError(f"Path '{absolute}' is outside the project folder ({self.root}).")
        return resolved.relative_to(self.root).as_posix()

    @property
    def analysis_path(self) -> Path:
        """Workspace location of analysis.json (what the local state store reads and writes)."""
        return self.root / "analysis.json"

    @property
    def manifest_path(self) -> Path:
        """Workspace location of manifest.json (what the local state store reads and writes)."""
        return self.root / "manifest.json"

    @property
    def reference_dir(self) -> Path:
        return self.root / "assets" / "reference"

    @property
    def plates_dir(self) -> Path:
        return self.root / "assets" / "plates"

    @property
    def props_dir(self) -> Path:
        return self.root / "assets" / "props"

    @property
    def previz_dir(self) -> Path:
        return self.root / "assets" / "previz"

    @property
    def draft_grids_dir(self) -> Path:
        return self.root / "assets" / "draft_grids"

    @property
    def sketches_dir(self) -> Path:
        return self.root / "assets" / "sketches"

    @property
    def segments_dir(self) -> Path:
        return self.root / "assets" / "segments"

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    @property
    def comfy_subfolder(self) -> str:
        """Portable ComfyUI input subfolder so projects stay isolated without host-path coupling."""
        slug = re.sub(r"[^a-z0-9_-]+", "_", self.root.name.lower()).strip("_-") or "project"
        token = self.state.project_id
        identity = token or f"{self.root.name}\0{self.config.title}\0{self.config.seed}"
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:8]
        return f"mvdirector/{slug[:32]}_{digest}"

    def asset_path(self, shot: Shot, kind: AssetKind, attempt: int) -> Path:
        shot_id = _require_safe_id(shot.id, "shot id")
        filename = f"{shot_id}_a{attempt:02d}{_ASSET_EXTENSION[kind]}"
        return self.path(Path("assets") / f"{kind.value}s" / filename)

    def upscaled_video_path(self, shot_id: str, attempt: int) -> Path:
        safe_id = _require_safe_id(shot_id, "shot id")
        return self.path(Path("assets") / "videos" / f"{safe_id}_a{attempt:02d}_upscaled.mp4")

    def audio_slice_path(self, shot_id: str) -> Path:
        safe_id = _require_safe_id(shot_id, "shot id")
        return self.path(Path("assets") / "audio_slices" / f"{safe_id}.wav")

    def audio_video_slice_path(self, shot_id: str) -> Path:
        safe_id = _require_safe_id(shot_id, "shot id")
        return self.path(Path("assets") / "audio_slices" / f"{safe_id}.mp4")

    def previz_path(self, shot_id: str, suffix: str = ".mp4") -> Path:
        safe_id = _require_safe_id(shot_id, "shot id")
        if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
            raise ConfigError(f"Unsupported previz file extension: {suffix!r}")
        return self.path(Path("assets") / "previz" / f"{safe_id}{suffix}")

    def previz_plan_path(self, shot_id: str) -> Path:
        safe_id = _require_safe_id(shot_id, "shot id")
        return self.path(Path("assets") / "previz" / f"{safe_id}.plan.json")

    def draft_grid_path(self, sheet_id: str, suffix: str = ".png") -> Path:
        safe_id = _require_safe_id(sheet_id, "draft grid id")
        if not re.fullmatch(r"(?:_[a-z0-9_]+)?\.[a-z0-9]{1,8}", suffix):
            raise ConfigError(f"Unsupported draft grid file extension: {suffix!r}")
        return self.path(Path("assets") / "draft_grids" / f"{safe_id}{suffix}")

    def sketch_path(self, shot_id: str, suffix: str = ".png") -> Path:
        safe_id = _require_safe_id(shot_id, "shot id")
        if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
            raise ConfigError(f"Unsupported sketch file extension: {suffix!r}")
        return self.path(Path("assets") / "sketches" / f"{safe_id}{suffix}")

    def segment_video_path(self, chapter_id: str, *, draft: bool = False) -> Path:
        safe_id = _require_safe_id(chapter_id, "chapter id")
        suffix = "_draft" if draft else ""
        return self.path(Path("assets") / "segments" / f"{safe_id}{suffix}.mp4")

    def segment_stamp_path(self, chapter_id: str, *, draft: bool = False) -> Path:
        video_path = self.segment_video_path(chapter_id, draft=draft)
        return video_path.with_name(f"{video_path.name}.json")

    def input_path(self, relative: str | None, label: str) -> Path:
        if not relative:
            raise ConfigError(f"inputs.{label} is not set in {CONFIG_FILENAME}")
        path = self.path(relative)
        if not path_is_file(path):
            if _path_exists(path):
                # A directory, FIFO or device: refused before any read, since a FIFO would block.
                raise ConfigError(f"Input for '{label}' is not a regular file: {path}")
            raise ConfigError(f"Input file for '{label}' not found: {path}")
        return path

    # ------------------------------------------------------------------ state

    def load_analysis(self) -> Analysis:
        return self.state.load_analysis()

    def save_analysis(self, analysis: Analysis) -> None:
        self.storage.push()
        self.state.save_analysis(analysis)

    def load_manifest(self) -> Manifest:
        return self.state.load_manifest()

    def save_manifest(self, manifest: Manifest) -> None:
        # Publish assets first so a stored manifest never points at a file that is not durable.
        manifest.updated_at = utc_now()
        self.storage.push()
        self.state.save_manifest(manifest)

    # ------------------------------------------------------------------- lock

    @property
    def is_locked(self) -> bool:
        return self.state.is_locked

    def run_lock(self) -> AbstractContextManager[None]:
        """Guard long-running writers so two workers never overwrite the manifest."""
        return self.state.lock()

    @contextmanager
    def acquire_run_lock(self, *, wait_seconds: float = 0.0) -> Iterator[None]:
        """Acquire ``run_lock()``, optionally retrying brief micro-lock contention.

        When ``wait_seconds <= 0``, behaves identically to ``run_lock()``. When positive,
        retries ``ProjectLocked`` with short jittered sleeps until ``wait_seconds`` elapses.
        """
        if isinstance(wait_seconds, bool) or not math.isfinite(wait := float(wait_seconds)):
            raise ValueError("wait_seconds must be a finite number.")
        if wait <= 0.0:
            with self.run_lock():
                yield
            return
        deadline = time.monotonic() + wait
        while True:
            try:
                cm = self.run_lock()
                cm.__enter__()
                break
            except ProjectLocked:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(random.uniform(0.02, 0.06))
        try:
            yield
        except BaseException:
            if not cm.__exit__(*sys.exc_info()):
                raise
        else:
            cm.__exit__(None, None, None)

    @contextmanager
    def edit_manifest(self) -> Iterator[Manifest]:
        """Acquire the run lock, load the manifest, and atomically save it on clean exit."""
        with self.run_lock():
            manifest = self.load_manifest()
            yield manifest
            self.save_manifest(manifest)

    @contextmanager
    def edit_manifest_metadata(self, *, lock_wait_seconds: float = 0.0) -> Iterator[Manifest]:
        """Acquire the run lock, load the manifest, and persist JSON metadata without pushing media.

        Use only for metadata-only mutations (such as review decisions or visual-bible text edits)
        that create no new media files. Asset-writing callers must continue using
        ``save_manifest()`` / ``edit_manifest()`` so assets are published before the manifest.
        """
        with self.acquire_run_lock(wait_seconds=lock_wait_seconds):
            manifest = self.load_manifest()
            yield manifest
            manifest.updated_at = utc_now()
            self.state.save_manifest(manifest)

    @overload
    def merge_shot_updates(
        self,
        shot_field_updates: Mapping[str, Mapping[str, Any]],
        *,
        total_generations_delta: int = 0,
        refresh_reviews_for: Collection[str] | None = None,
        add_escalated_types: Collection[str | ShotType] | None = None,
        push_assets: bool = True,
        extra_asset_paths: Collection[str] | None = None,
        lock_wait_seconds: float = 15.0,
        return_manifest: Literal[True] = True,
    ) -> Manifest: ...

    @overload
    def merge_shot_updates(
        self,
        shot_field_updates: Mapping[str, Mapping[str, Any]],
        *,
        total_generations_delta: int = 0,
        refresh_reviews_for: Collection[str] | None = None,
        add_escalated_types: Collection[str | ShotType] | None = None,
        push_assets: bool = True,
        extra_asset_paths: Collection[str] | None = None,
        lock_wait_seconds: float = 15.0,
        return_manifest: Literal[False],
    ) -> Manifest | None: ...

    @overload
    def merge_shot_updates(
        self,
        shot_field_updates: Mapping[str, Mapping[str, Any]],
        *,
        total_generations_delta: int = 0,
        refresh_reviews_for: Collection[str] | None = None,
        add_escalated_types: Collection[str | ShotType] | None = None,
        push_assets: bool = True,
        extra_asset_paths: Collection[str] | None = None,
        lock_wait_seconds: float = 15.0,
        return_manifest: bool,
    ) -> Manifest | None: ...

    def merge_shot_updates(
        self,
        shot_field_updates: Mapping[str, Mapping[str, Any]],
        *,
        total_generations_delta: int = 0,
        refresh_reviews_for: Collection[str] | None = None,
        add_escalated_types: Collection[str | ShotType] | None = None,
        push_assets: bool = True,
        extra_asset_paths: Collection[str] | None = None,
        lock_wait_seconds: float = 15.0,
        return_manifest: bool = True,
    ) -> Manifest | None:
        """Atomically merge field-level updates for specific shots onto the latest manifest.

        Persists shot-scoped changes first via ``state.patch_shots`` when available (O(1)
        shot-scoped persistence with lease fencing) or by holding ``run_lock()`` only long enough
        to reload the freshest manifest, patch only the changed fields on the named shots, and
        persist. Media assets are then pushed outside the lock only after persistence succeeds, so
        fenced or lock-rejected writers cannot overwrite remote artifacts. Unrelated shots and
        untouched fields (such as concurrent user prompt edits or approvals) are preserved without
        lost updates.
        """
        if isinstance(lock_wait_seconds, bool) or not math.isfinite(float(lock_wait_seconds)):
            raise ValueError("lock_wait_seconds must be a finite number.")
        for sid, updates in shot_field_updates.items():
            if "id" in updates and updates["id"] != sid:
                raise ValueError(f"Shot id is immutable; refusing to rename {sid!r}.")
        escalated_additions: list[ShotType] = []
        if add_escalated_types:
            for raw_stype in add_escalated_types:
                stype = (
                    raw_stype
                    if isinstance(raw_stype, ShotType)
                    else ShotType(str(raw_stype).strip())
                )
                if stype not in escalated_additions:
                    escalated_additions.append(stype)

        def _push_touched_assets() -> None:
            if not push_assets:
                return
            push_paths_fn = getattr(self.storage, "push_paths", None)
            if callable(push_paths_fn):
                touched_paths = _collect_shot_update_asset_paths(shot_field_updates)
                if extra_asset_paths:
                    seen_touched = set(touched_paths)
                    for raw_path in extra_asset_paths:
                        if isinstance(raw_path, str):
                            cleaned_extra = raw_path.strip().lstrip("/")
                            if cleaned_extra and cleaned_extra not in seen_touched:
                                seen_touched.add(cleaned_extra)
                                touched_paths.append(cleaned_extra)
                pushed_targeted = push_paths_fn(touched_paths)
                if pushed_targeted is False:
                    self.storage.push()
            else:
                self.storage.push()

        patch_fn = getattr(self.state, "patch_shots", None)
        if callable(patch_fn):
            patch_params = inspect.signature(patch_fn).parameters
            can_delegate = (not escalated_additions) or ("add_escalated_types" in patch_params)
            if can_delegate:
                patch_kwargs: dict[str, Any] = {
                    "total_generations_delta": total_generations_delta,
                    "refresh_reviews_for": refresh_reviews_for,
                    "config": self.config,
                    "return_manifest": return_manifest,
                }
                if escalated_additions:
                    patch_kwargs["add_escalated_types"] = [t.value for t in escalated_additions]
                if "lock_wait_seconds" in patch_params:
                    patch_kwargs["lock_wait_seconds"] = float(lock_wait_seconds)
                patched_ok, patched_manifest = patch_fn(
                    shot_field_updates,
                    **patch_kwargs,
                )
                if patched_ok:
                    _push_touched_assets()
                    return patched_manifest
        with self.acquire_run_lock(wait_seconds=lock_wait_seconds):
            fresh = self.load_manifest()
            by_id = {s.id: idx for idx, s in enumerate(fresh.shots)}
            mutated = False
            for sid, updates in shot_field_updates.items():
                idx = by_id.get(sid)
                if idx is None or not updates:
                    continue
                merged_dict = fresh.shots[idx].model_dump(mode="json")
                for key, val in updates.items():
                    if val is _FIELD_DELETED:
                        merged_dict.pop(key, None)
                    elif (
                        key in ("still", "video")
                        and isinstance(val, Mapping)
                        and isinstance(merged_dict.get(key), dict)
                    ):
                        asset_dict = dict(merged_dict[key])
                        for sub_k, sub_v in val.items():
                            if sub_v is _FIELD_DELETED:
                                asset_dict.pop(sub_k, None)
                            else:
                                asset_dict[sub_k] = copy.deepcopy(sub_v)
                        merged_dict[key] = asset_dict
                    else:
                        merged_dict[key] = copy.deepcopy(val)
                # Sync top-level framing/prompts and spec for partial updates in either direction.
                if "spec" not in updates and isinstance(merged_dict.get("spec"), dict):
                    spec_dict = dict(merged_dict["spec"])
                    if "framing" in updates and updates["framing"] not in (None, _FIELD_DELETED):
                        spec_dict["framing"] = copy.deepcopy(updates["framing"])
                    if "still_prompt" in updates and updates["still_prompt"] not in (
                        None,
                        _FIELD_DELETED,
                    ):
                        spec_dict["still_scene"] = copy.deepcopy(updates["still_prompt"])
                    if "motion_prompt" in updates and updates["motion_prompt"] not in (
                        None,
                        _FIELD_DELETED,
                    ):
                        spec_dict["motion_action"] = copy.deepcopy(updates["motion_prompt"])
                    merged_dict["spec"] = spec_dict
                elif "spec" in updates and isinstance(merged_dict.get("spec"), dict):
                    spec_dict = merged_dict["spec"]
                    if "framing" not in updates and spec_dict.get("framing") is not None:
                        merged_dict["framing"] = copy.deepcopy(spec_dict["framing"])
                    if "still_prompt" not in updates and spec_dict.get("still_scene"):
                        merged_dict["still_prompt"] = copy.deepcopy(spec_dict["still_scene"])
                    if "motion_prompt" not in updates and spec_dict.get("motion_action"):
                        merged_dict["motion_prompt"] = copy.deepcopy(spec_dict["motion_action"])
                fresh.shots[idx] = Shot.model_validate(merged_dict)
                mutated = True

            if total_generations_delta:
                fresh.total_generations = max(
                    0, int(fresh.total_generations) + int(total_generations_delta)
                )
                mutated = True

            for stype in escalated_additions:
                if stype not in fresh.escalated_types:
                    fresh.escalated_types.append(stype)
                    mutated = True

            if refresh_reviews_for:
                from mvdirector.models import Review
                from mvdirector.review import policy as review_policy

                for sid in refresh_reviews_for:
                    idx = by_id.get(sid)
                    if idx is None:
                        continue
                    shot = fresh.shots[idx]
                    if shot.review.decision is not None:
                        continue
                    reasons = review_policy.review_reasons(shot, fresh, self.config)
                    new_review = Review(required=bool(reasons), reasons=reasons)
                    if shot.review != new_review:
                        shot.review = new_review
                        mutated = True

            if mutated:
                fresh.updated_at = utc_now()
                self.state.save_manifest(fresh)
        _push_touched_assets()
        return fresh


_FIELD_DELETED: Any = object()


def compute_shot_field_diff(
    baseline: Mapping[str, Any], current: Mapping[str, Any]
) -> dict[str, Any]:
    """Compute a minimal field diff between two serialized ``Shot`` dicts.

    For ``still`` and ``video`` asset dicts, returns only the sub-keys that actually changed
    (or were removed relative to ``baseline``, marked with ``_FIELD_DELETED``) so concurrent edits
    to untouched subfields or the opposite asset are never clobbered while explicit resets
    (e.g. clearing ``retry_override`` or ``field_edit_counts``) never resurrect stale disk state.
    """
    diff: dict[str, Any] = {}
    for key, cur_val in current.items():
        base_val = baseline.get(key)
        if cur_val == base_val:
            continue
        if (
            key in ("still", "video")
            and isinstance(cur_val, Mapping)
            and isinstance(base_val, Mapping)
        ):
            sub_diff: dict[str, Any] = {
                sub_k: copy.deepcopy(sub_v)
                for sub_k, sub_v in cur_val.items()
                if base_val.get(sub_k) != sub_v
            }
            for sub_k in base_val:
                if sub_k not in cur_val:
                    sub_diff[sub_k] = _FIELD_DELETED
            if sub_diff:
                diff[key] = sub_diff
        else:
            diff[key] = copy.deepcopy(cur_val)
    for key in baseline:
        if key not in current:
            diff[key] = _FIELD_DELETED
    return diff
