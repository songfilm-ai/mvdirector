# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Shared helpers for generating and locking preflight candidate images (sheets and plates)."""

from __future__ import annotations

import contextvars
import logging
import os
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, PngImagePlugin, UnidentifiedImageError

from mvdirector import media
from mvdirector.comfy.client import ComfyClient, call_comfy_run, linked_cancel_event
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import validate_max_concurrency
from mvdirector.errors import BudgetExceeded, ComfyCancelledError, ConfigError, MediaToolError
from mvdirector.project import Project, require_safe_id
from mvdirector.retry import knuth_seed
from mvdirector.store import path_is_file

if TYPE_CHECKING:
    from mvdirector.generation.runner import RunBudget

log = logging.getLogger(__name__)


def render_candidate_batch(
    comfy: ComfyClient,
    template: WorkflowTemplate,
    base_params: dict[str, Any],
    base_seed: int,
    count: int,
    folder: Path,
    prefix: str,
    label: str,
    extension: str = ".png",
    *,
    variant_params: Sequence[Mapping[str, Any]] | None = None,
    max_concurrency: int = 1,
    cancel_event: threading.Event | None = None,
    budget: RunBudget | None = None,
) -> list[Path]:
    """Render ``count`` candidate files into ``folder`` with deterministic Knuth-dispersed seeds.

    When ``variant_params`` is provided, each entry's keys override ``base_params`` for the
    corresponding candidate index while deriving each seed via ``knuth_seed(base_seed, index)``.
    """
    if isinstance(count, bool) or count < 1:
        raise ConfigError(f"{label} candidate count must be >= 1, got {count}.")
    if variant_params is not None and len(variant_params) != count:
        raise ConfigError(
            f"{label} variant_params length ({len(variant_params)}) must match count ({count})."
        )
    if cancel_event is not None and cancel_event.is_set():
        raise ComfyCancelledError(f"{label} cancelled.")
    effective_concurrency = validate_max_concurrency(max_concurrency)
    safe_prefix = require_safe_id(prefix, "candidate prefix")
    resolved_folder = folder.resolve()
    tasks: list[tuple[int, Path, dict[str, Any]]] = []
    for index in range(count):
        destination = (
            resolved_folder / f"{safe_prefix}_candidate_{index + 1:02d}{extension}"
        ).resolve()
        if not destination.is_relative_to(resolved_folder):
            raise ConfigError(f"Candidate path '{destination}' escapes {resolved_folder}")
        seed = knuth_seed(base_seed, index)
        merged_params = (
            {**base_params, **variant_params[index], "seed": seed}
            if variant_params is not None
            else {**base_params, "seed": seed}
        )
        graph = template.render(merged_params)
        tasks.append((index, destination, graph))

    worker_count = min(effective_concurrency, len(tasks))
    if worker_count <= 1:
        paths: list[Path] = []
        for index, destination, graph in tasks:
            if cancel_event is not None and cancel_event.is_set():
                raise ComfyCancelledError(f"{label} cancelled.")
            if budget is not None:
                budget.consume()
            t0 = time.monotonic()
            try:
                out = call_comfy_run(
                    comfy,
                    graph,
                    template.bindings.output,
                    destination,
                    cancel_event=cancel_event,
                )
            except ComfyCancelledError:
                if budget is not None:
                    budget.refund()
                raise
            finally:
                if budget is not None:
                    budget.record_gpu_seconds(time.monotonic() - t0)
            paths.append(out)
            log.info("%s candidate %d saved to %s", label, index + 1, destination)
        return paths

    abort_event = threading.Event()
    first_error: BaseException | None = None
    error_lock = threading.Lock()

    def _record_err(exc: BaseException) -> None:
        nonlocal first_error
        with error_lock:
            if (
                first_error is None
                or (
                    isinstance(first_error, BudgetExceeded)
                    and not isinstance(exc, (BudgetExceeded, ComfyCancelledError))
                )
                or (
                    isinstance(exc, ComfyCancelledError)
                    and cancel_event is not None
                    and cancel_event.is_set()
                    and not isinstance(first_error, ComfyCancelledError)
                )
            ):
                first_error = exc
        abort_event.set()

    with linked_cancel_event(abort_event, cancel_event) as effective_cancel:

        def _run_one(item: tuple[int, Path, dict[str, Any]]) -> tuple[int, Path] | None:
            if cancel_event is not None and cancel_event.is_set():
                err = ComfyCancelledError(f"{label} cancelled.")
                _record_err(err)
                raise err
            if abort_event.is_set():
                return None
            idx, dest, gr = item
            try:
                if budget is not None:
                    budget.consume()
                t0 = time.monotonic()
                try:
                    out = call_comfy_run(
                        comfy,
                        gr,
                        template.bindings.output,
                        dest,
                        cancel_event=effective_cancel,
                    )
                except ComfyCancelledError:
                    if budget is not None:
                        budget.refund()
                    raise
                finally:
                    if budget is not None:
                        budget.record_gpu_seconds(time.monotonic() - t0)
            except BaseException as exc:
                _record_err(exc)
                raise
            log.info("%s candidate %d saved to %s", label, idx + 1, dest)
            return idx, out

        caller_ctx = contextvars.copy_context()
        ordered: list[Path | None] = [None] * len(tasks)
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="mvd-cand") as pool:
            futures = [pool.submit(caller_ctx.copy().run, _run_one, item) for item in tasks]
            try:
                for fut in as_completed(futures):
                    if abort_event.is_set():
                        for pending in futures:
                            pending.cancel()
                    if not fut.cancelled():
                        res = fut.result()
                        if res is not None:
                            idx, out = res
                            ordered[idx] = out
            except BaseException as exc:
                _record_err(exc)
                for pending in futures:
                    pending.cancel()
                if first_error is not None and first_error is not exc:
                    raise first_error from exc
                raise

    if first_error is not None:
        raise first_error
    if cancel_event is not None and cancel_event.is_set():
        raise ComfyCancelledError(f"{label} cancelled.")
    return [p for p in ordered if p is not None]


def load_rgb_candidate(image: Path, label: str) -> Image.Image:
    """Open and convert a candidate image to RGB, raising ConfigError if missing or invalid."""
    if not path_is_file(image):
        raise ConfigError(f"{label} image not found: {image}")
    try:
        with Image.open(image) as opened:
            return opened.convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ConfigError(f"{label} image could not be opened: {image} ({exc})") from exc


def atomic_save_png(
    image: Image.Image, dst: Path, *, pnginfo: PngImagePlugin.PngInfo | None = None
) -> Path:
    """Save ``image`` as PNG atomically via a temporary sibling file and ``os.replace``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.stem}.", suffix=".png", dir=dst.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if pnginfo is None:
            image.save(tmp_path, format="PNG")
        else:
            image.save(tmp_path, format="PNG", pnginfo=pnginfo)
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return dst


def ensure_upload_audio_track(
    project: Project, video_path: Path, *, cache_dir: Path | None = None
) -> Path:
    """Return ``video_path`` or a cached copy with a silent audio track for ComfyUI loaders.

    ComfyUI video loaders such as ``VHS_LoadVideoPath`` fail on files without an audio stream.
    The original file is never rewritten; failures fall back to uploading ``video_path`` unchanged.
    """
    target_cache = cache_dir if cache_dir is not None else project.path("assets/cache/audio")
    try:
        return media.with_audio_track(video_path, target_cache)
    except MediaToolError as exc:
        log.warning(
            "Could not add a silent audio track to %s (%s); uploading it unchanged",
            video_path.name,
            exc,
        )
        return video_path
