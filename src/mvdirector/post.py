# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Engine-agnostic post-assembly hook protocol and runner (``mvd post``).

Allows external compositors, motion-graphics engines, or commercial post-production layers to run
cleanly after ``mvd assemble`` using the versioned ``timeline.json``, assembled video, manifest,
and analysis without coupling core OSS ``mvdirector`` to any third-party rendering framework.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import Field

from mvdirector.errors import ConfigError, MVDError
from mvdirector.models import Analysis, Manifest, StrictModel
from mvdirector.plugins import POST_ASSEMBLE_GROUP, load_plugin, validate_plugin_name
from mvdirector.store import path_is_file
from mvdirector.timeline import Timeline

log = logging.getLogger(__name__)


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
    root = project_root.resolve()
    try:
        resolved = target.resolve()
    except OSError as exc:
        raise ConfigError(f"Invalid {label} path {target!r}: {exc}") from exc
    if not resolved.is_relative_to(root):
        raise ConfigError(f"{label} path {target!r} must stay inside project root {root}.")
    return resolved


def _invoke_hook(hook: Any, ctx: PostAssembleContext) -> Path | None:
    if isinstance(hook, PostAssembleHook):
        return hook.run(ctx)
    if callable(hook):
        return hook(ctx)
    raise ConfigError(
        f"Post-assemble hook {hook!r} must implement `.run(ctx)` or be a callable(ctx)."
    )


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
    """Run registered and/or caller-provided post-assembly hooks sequentially on ``input_video``.

    Every input, intermediate, and final output path is strictly confined inside ``project_root``.
    When no hooks are configured, copies ``input_video`` to ``output_video`` (if paths differ) so
    downstream automation receives a deterministic output path.
    """
    root = project_root.resolve()
    in_resolved = _ensure_inside_root(root, input_video, "input_video")
    out_resolved = _ensure_inside_root(root, output_video, "output_video")
    tl_resolved = _ensure_inside_root(root, timeline_path, "timeline_path")
    if not path_is_file(in_resolved):
        raise MVDError(f"Post-assembly input video not found: {in_resolved}")

    chain: list[tuple[str, Any]] = []
    seen_names: set[str] = set()
    for name in hook_names:
        clean = validate_plugin_name(name, label="post_assemble hook")
        if clean in seen_names:
            continue
        seen_names.add(clean)
        chain.append((clean, load_plugin(POST_ASSEMBLE_GROUP, clean)))
    for name, fn in hooks:
        clean = validate_plugin_name(name, label="post_assemble hook")
        if clean in seen_names:
            continue
        seen_names.add(clean)
        chain.append((clean, fn))

    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    if not chain:
        if in_resolved != out_resolved:
            shutil.copy2(in_resolved, out_resolved)
        return PostAssembleResult(
            output_video=out_resolved.relative_to(root).as_posix(),
            timeline_path=tl_resolved.relative_to(root).as_posix(),
            hooks_run=[],
            artifacts=[],
        )

    current_in = in_resolved
    executed: list[str] = []
    artifacts: list[str] = []
    hook_opts = dict(options or {})

    for idx, (name, hook) in enumerate(chain):
        is_last = idx == len(chain) - 1
        step_out = (
            out_resolved
            if is_last
            else out_resolved.with_name(
                f".{out_resolved.stem}.post_{idx}_{name}{out_resolved.suffix}"
            )
        )
        ctx = PostAssembleContext(
            project_root=root,
            timeline=timeline,
            timeline_path=tl_resolved,
            input_video=current_in,
            output_video=step_out,
            manifest=manifest,
            analysis=analysis,
            options=hook_opts,
        )
        produced = _invoke_hook(hook, ctx)
        next_path = (
            step_out
            if produced is None
            else _ensure_inside_root(root, Path(produced), f"hook '{name}' output")
        )
        if not path_is_file(next_path):
            raise MVDError(
                f"Post-assemble hook {name!r} did not produce an output video at {next_path}."
            )
        executed.append(name)
        if not is_last:
            artifacts.append(next_path.relative_to(root).as_posix())
        current_in = next_path

    if current_in != out_resolved:
        shutil.copy2(current_in, out_resolved)

    return PostAssembleResult(
        output_video=out_resolved.relative_to(root).as_posix(),
        timeline_path=tl_resolved.relative_to(root).as_posix(),
        hooks_run=executed,
        artifacts=artifacts,
    )
