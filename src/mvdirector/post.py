# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Engine-agnostic post-assembly hook protocol and runner (``mvd post``)."""

from __future__ import annotations

import copy
import logging
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import Field

from mvdirector.errors import ConfigError, MVDError
from mvdirector.models import Analysis, Manifest, StrictModel
from mvdirector.plugins import (
    POST_ASSEMBLE_GROUP,
    list_plugins,
    load_plugin,
    validate_plugin_name,
)
from mvdirector.store import path_is_file
from mvdirector.timeline import Timeline

log = logging.getLogger(__name__)

BUILTIN_POST_ASSEMBLE_HOOK_NAMES: frozenset[str] = frozenset(
    {"framing_overlays", "device_transitions"}
)


def _load_post_assemble_hook(name: str) -> Any:
    """Resolve a registered post_assemble entry point, falling back to built-in hooks."""
    if name in list_plugins(POST_ASSEMBLE_GROUP):
        return load_plugin(POST_ASSEMBLE_GROUP, name)
    if name == "framing_overlays":
        from mvdirector.framing_post import framing_overlays_hook

        return framing_overlays_hook
    if name == "device_transitions":
        from mvdirector.framing_post import device_transitions_hook

        return device_transitions_hook
    return load_plugin(POST_ASSEMBLE_GROUP, name)


@dataclass(frozen=True)
class PostAssembleContext:
    """Inputs handed to each registered post-assembly hook."""

    project_root: Path
    timeline: Timeline
    timeline_path: Path
    input_video: Path
    output_video: Path
    manifest: Manifest
    analysis: Analysis | None = None
    options: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class PostAssembleHook(Protocol):
    """Protocol implemented by post-assembly plugins (callable or object with ``.run``)."""

    def run(self, context: PostAssembleContext) -> Path | None: ...


PostAssembleCallable = Callable[[PostAssembleContext], Path | None]


class PostAssembleResult(StrictModel):
    """Summary of a completed ``mvd post`` hook chain."""

    output_video: str
    timeline_path: str
    hooks_run: list[str] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)


def _ensure_inside_root(project_root: Path, target: Path, label: str) -> Path:
    """Resolve ``target`` and require it to be a non-directory path strictly inside project_root."""
    try:
        root = project_root.resolve()
        candidate = target if target.is_absolute() else (root / target)
        resolved = candidate.resolve()
    except (OSError, RuntimeError) as exc:
        raise ConfigError(f"Invalid {label} path {target!r}: {exc}") from exc
    if resolved == root or not resolved.is_relative_to(root):
        raise ConfigError(f"{label} path {target!r} must stay strictly inside project root {root}.")
    if resolved.is_dir():
        raise ConfigError(f"{label} path {target!r} must be a file path, not a directory.")
    return resolved


def _normalize_hook(name: str, hook: Any) -> Callable[[PostAssembleContext], Any]:
    """Validate and bind a hook (`.run` instance, `.run` class, or callable)."""
    if isinstance(hook, type):
        # Support class-based entry points (`pkg.mod:MyHook`) implementing `.run(self, ctx)`
        if callable(getattr(hook, "run", None)):
            try:
                instance = hook()
            except Exception as exc:  # noqa: BLE001
                raise ConfigError(
                    f"Could not instantiate post_assemble hook class {name!r}: {exc}"
                ) from exc
            return instance.run
        raise ConfigError(
            f"Post-assemble hook class {name!r} must define a `.run(self, ctx)` method."
        )
    if isinstance(hook, PostAssembleHook):
        return hook.run
    if callable(hook):
        return hook
    raise ConfigError(
        f"Post-assemble hook {name!r} must implement `.run(ctx)` or be a callable(ctx)."
    )


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Copy ``src`` into ``dst`` via a sibling temp file + atomic ``os.replace``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def run_post_assemble_hooks(
    *,
    project_root: Path,
    timeline: Timeline,
    timeline_path: Path,
    input_video: Path,
    output_video: Path,
    manifest: Manifest,
    analysis: Analysis | None = None,
    hook_names: Sequence[str] = (),
    hooks: Sequence[tuple[str, PostAssembleHook | PostAssembleCallable]] = (),
    options: Mapping[str, Any] | None = None,
) -> PostAssembleResult:
    """Run post-assembly hooks sequentially in isolated staging inside ``project_root``."""
    root = project_root.resolve()
    in_resolved = _ensure_inside_root(root, input_video, "input_video")
    out_resolved = _ensure_inside_root(root, output_video, "output_video")
    tl_resolved = _ensure_inside_root(root, timeline_path, "timeline_path")
    if not path_is_file(in_resolved):
        raise MVDError(f"Post-assembly input video not found: {in_resolved}")
    if not path_is_file(tl_resolved):
        raise MVDError(f"Post-assembly timeline file not found: {tl_resolved}")

    # Validate, reject duplicates, and normalize every hook BEFORE running step 0.
    chain: list[tuple[str, Callable[[PostAssembleContext], Any]]] = []
    seen_names: set[str] = set()
    for name in hook_names:
        clean = validate_plugin_name(name, label="post_assemble hook")
        if clean in seen_names:
            raise ConfigError(f"Duplicate post_assemble hook name {clean!r}.")
        seen_names.add(clean)
        loaded = _load_post_assemble_hook(clean)
        chain.append((clean, _normalize_hook(clean, loaded)))
    for name, fn in hooks:
        clean = validate_plugin_name(name, label="post_assemble hook")
        if clean in seen_names:
            raise ConfigError(f"Duplicate post_assemble hook name {clean!r}.")
        seen_names.add(clean)
        chain.append((clean, _normalize_hook(clean, fn)))

    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    if not chain:
        if in_resolved != out_resolved:
            _atomic_copy_file(in_resolved, out_resolved)
        return PostAssembleResult(
            output_video=out_resolved.relative_to(root).as_posix(),
            timeline_path=tl_resolved.relative_to(root).as_posix(),
            hooks_run=[],
            artifacts=[],
        )

    executed: list[str] = []
    artifacts: list[str] = []
    suffix = out_resolved.suffix or ".mp4"
    # Stage every hook step in a dedicated directory inside out_resolved.parent (inside root)
    # so in-place `input == output` never aliases and intermediates are always cleaned up.
    with tempfile.TemporaryDirectory(prefix=".mvd_post_", dir=str(out_resolved.parent)) as tmp_dir:
        stage_root = Path(tmp_dir).resolve()
        current_in = in_resolved
        for idx, (name, invoke) in enumerate(chain):
            step_out = stage_root / f"step_{idx:02d}_{name}{suffix}"
            ctx = PostAssembleContext(
                project_root=root,
                timeline=timeline,
                timeline_path=tl_resolved,
                input_video=current_in,
                output_video=step_out,
                manifest=manifest,
                analysis=analysis,
                options=copy.deepcopy(dict(options)) if options else {},
            )
            produced = invoke(ctx)
            if produced is None:
                next_path = step_out
            elif isinstance(produced, (Path, str)):
                raw_path = Path(produced)
                # Resolve relative hook returns against project_root (never ambient CWD).
                next_path = _ensure_inside_root(root, raw_path, f"hook '{name}' output")
            else:
                raise ConfigError(
                    f"Post-assemble hook {name!r} returned unsupported type "
                    f"{type(produced).__name__}; expected Path, str, or None."
                )
            if not path_is_file(next_path):
                raise MVDError(
                    f"Post-assemble hook {name!r} did not produce an output video at {next_path}."
                )
            executed.append(name)
            # Record non-ephemeral user/hook-placed artifacts outside the temp staging dir.
            if not next_path.is_relative_to(stage_root) and next_path != out_resolved:
                artifacts.append(next_path.relative_to(root).as_posix())
            current_in = next_path

        # Atomically promote the final hook output into out_resolved.
        if current_in != out_resolved:
            if current_in.is_relative_to(stage_root):
                os.replace(current_in, out_resolved)
            else:
                _atomic_copy_file(current_in, out_resolved)

    return PostAssembleResult(
        output_video=out_resolved.relative_to(root).as_posix(),
        timeline_path=tl_resolved.relative_to(root).as_posix(),
        hooks_run=executed,
        artifacts=artifacts,
    )
