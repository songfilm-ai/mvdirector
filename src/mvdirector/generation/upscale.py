# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Selective video upscaling: promote approved draft clips to target resolution via ComfyUI."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mvdirector.assemble import validate_override_size
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.provider import ComfyEndpointProvider, StaticComfyProvider
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import validate_max_concurrency
from mvdirector.errors import ConfigError
from mvdirector.generation.candidates import ensure_upload_audio_track
from mvdirector.models import AssetStatus, Attempt, Manifest, Shot
from mvdirector.project import Project
from mvdirector.review import policy as review_policy

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _UpscaleJob:
    position: int
    shot: Shot
    selected: Attempt
    source_path: Path
    destination: Path


class _ClientPool:
    """Hand each upscale worker a ComfyUI client, one job at a time per client."""

    def __init__(self, clients: list[ComfyClient]) -> None:
        self._available: queue.Queue[ComfyClient] = queue.Queue()
        for client in clients:
            self._available.put(client)

    @contextmanager
    def borrow(self) -> Iterator[ComfyClient]:
        client = self._available.get()
        try:
            yield client
        finally:
            self._available.put(client)


def _build_client_pool(
    project: Project,
    primary: ComfyClient,
    provider: ComfyEndpointProvider | None,
    workers: int,
    stack: ExitStack,
) -> _ClientPool:
    """Pool of ``workers`` clients: extra endpoint leases for a pooled provider.

    A static provider only re-opens the primary's own server, so the primary is shared
    (``httpx.Client`` is thread-safe and the server queues the jobs itself), exactly as the
    generation runner does. A pooled provider (for example serverless) gets one lease per
    extra worker, released when ``stack`` closes.
    """
    if workers <= 1 or provider is None or isinstance(provider, StaticComfyProvider):
        return _ClientPool([primary] * max(1, workers))
    extras = [stack.enter_context(provider.lease(project)) for _ in range(workers - 1)]
    return _ClientPool([primary, *extras])


def upscale_videos(
    project: Project,
    manifest: Manifest,
    comfy: ComfyClient,
    template: WorkflowTemplate,
    *,
    shot_ids: list[str] | None = None,
    force: bool = False,
    overwrite: bool = False,
    width: int | None = None,
    height: int | None = None,
    on_shot_done: Callable[[str, int, int], None] | None = None,
    max_concurrency: int | None = None,
    comfy_provider: ComfyEndpointProvider | None = None,
) -> list[Path]:
    """Run the ``upscale`` ComfyUI workflow on selected shots that are ready (or ``force``).

    Skips shots whose selected attempt has already been upscaled unless ``overwrite`` is true.

    ``max_concurrency`` (default ``comfy.max_concurrency``) upscales that many shots at once. It
    only speeds things up when each worker has its own GPU endpoint, which needs a pooled
    ``comfy_provider``; on a single server the jobs just queue there. ``on_shot_done`` receives
    ``(shot_id, finished_so_far, total)`` and is called one shot at a time, in completion order.
    The first failure stops shots not yet started and is raised once running ones return.
    """
    if (width is None) != (height is None):
        raise ConfigError("Set both width and height together when overriding upscale size.")
    if width is not None and height is not None:
        validate_override_size(width, height, "Upscale")
    workers = validate_max_concurrency(
        project.config.comfy.max_concurrency if max_concurrency is None else max_concurrency
    )

    review_policy.refresh_reviews(manifest, project.config)
    video = project.config.video
    target_w = width if width is not None else video.width
    target_h = height if height is not None else video.height
    target_shots = [s for s in manifest.shots if shot_ids is None or s.id in shot_ids]
    total = len(target_shots)

    state_lock = threading.Lock()  # guards the manifest, its saves, the counter and callbacks
    abort = threading.Event()
    finished = 0
    results: dict[int, Path] = {}

    def _report(shot_id: str) -> None:
        nonlocal finished
        with state_lock:
            finished += 1
            if on_shot_done is not None:
                on_shot_done(shot_id, finished, total)

    def _upscale_one(job: _UpscaleJob, pool: _ClientPool) -> None:
        if abort.is_set():
            return
        shot, selected = job.shot, job.selected
        with pool.borrow() as client:
            params: dict[str, Any] = {
                "video": client.upload(ensure_upload_audio_track(project, job.source_path)),
                "width": target_w,
                "height": target_h,
                "fps": video.fps,
                "seed": project.config.seed + shot.index,
                "positive_prompt": selected.prompt,
                "negative_prompt": manifest.visual_bible.negative_prompt,
            }
            if template.accepts("audio") and shot.audio_slice.path:
                audio_path = project.path(shot.audio_slice.path)
                if audio_path.is_file():
                    params["audio"] = client.upload(audio_path)
            if template.accepts("image") and shot.still.selected and shot.still.selected.path:
                still_path = project.path(shot.still.selected.path)
                if still_path.is_file():
                    params["image"] = client.upload(still_path)
            client.run(template.render(params), template.bindings.output, job.destination)
        with state_lock:
            shot.video.upscaled_path = project.rel(job.destination)
            shot.video.upscaled_from_attempt = selected.number
            project.save_manifest(manifest)
            results[job.position] = job.destination
        log.info("%s: upscaled attempt %d -> %s", shot.id, selected.number, job.destination)
        _report(shot.id)

    def _guarded(job: _UpscaleJob, pool: _ClientPool) -> None:
        """Stop every worker from starting new shots the moment this one fails."""
        try:
            _upscale_one(job, pool)
        except BaseException:
            abort.set()
            raise

    def _plan(idx: int, shot: Shot) -> _UpscaleJob | None:
        """The job for ``shot``, or ``None`` after reporting why it is skipped."""
        selected = shot.video.selected or (shot.video.best_attempt() if force else None)
        if selected is None or not selected.path:
            _report(shot.id)
            return None
        if not force and not review_policy.is_ready(shot):
            if shot.video.status is not AssetStatus.PASSED:
                log.info("%s: video is %s; skipping upscale", shot.id, shot.video.status.value)
            else:
                log.info("%s: awaiting review decision; skipping upscale", shot.id)
            _report(shot.id)
            return None
        if (
            not overwrite
            and shot.video.upscaled_path
            and shot.video.upscaled_from_attempt == selected.number
            and project.path(shot.video.upscaled_path).is_file()
        ):
            log.info("%s: attempt %d already upscaled; skipping", shot.id, selected.number)
            _report(shot.id)
            return None
        source_path = project.path(selected.path)
        if not source_path.is_file():
            raise ConfigError(f"Selected video file for {shot.id} is missing: {source_path}")
        return _UpscaleJob(
            position=idx,
            shot=shot,
            selected=selected,
            source_path=source_path,
            destination=project.upscaled_video_path(shot.id, selected.number),
        )

    with ExitStack() as stack:
        if workers <= 1:
            pool = _build_client_pool(project, comfy, comfy_provider, 1, stack)
            for idx, shot in enumerate(target_shots, start=1):
                job = _plan(idx, shot)
                if job is not None:
                    _upscale_one(job, pool)
            return [results[i] for i in sorted(results)]

        # Plan every shot before leasing anything: a pooled provider may cold-start a GPU per
        # lease, so lease only as many endpoints as there are shots to upscale.
        jobs = [job for idx, shot in enumerate(target_shots, start=1) if (job := _plan(idx, shot))]
        active = min(workers, len(jobs))
        pool = _build_client_pool(project, comfy, comfy_provider, active, stack)
        if active <= 1:
            for job in jobs:
                _upscale_one(job, pool)
        else:
            executor = stack.enter_context(
                ThreadPoolExecutor(max_workers=active, thread_name_prefix="mvd-upscale")
            )
            futures: list[Future[None]] = []
            first_error: BaseException | None = None
            try:
                for job in jobs:
                    if abort.is_set():
                        break
                    futures.append(executor.submit(_guarded, job, pool))
            except BaseException as exc:
                first_error = exc
                abort.set()
            for fut in futures:
                try:
                    fut.result()
                except BaseException as exc:
                    abort.set()
                    if first_error is None:
                        first_error = exc
                    for pending in futures:
                        pending.cancel()
            if first_error is not None:
                raise first_error
    return [results[i] for i in sorted(results)]
