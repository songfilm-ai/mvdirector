# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Selective video upscaling: promote approved draft clips to target resolution via ComfyUI."""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mvdirector import media
from mvdirector.assemble import validate_override_size
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.provider import ComfyEndpointProvider, StaticComfyProvider
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import validate_max_concurrency
from mvdirector.errors import ConfigError, MediaToolError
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
    #: Scale the source to this size before upload (an oversized outlier), else ``None``.
    fit: tuple[int, int] | None
    #: Fingerprint stored with the result; see ``AssetState.upscaled_key``.
    key: str


#: A clip this much larger (by area) than the usual clip counts as an outlier.
_OVERSIZE_AREA_RATIO = 1.2
#: Outliers are only scaled when their aspect ratio is this close to the usual clip's.
_OVERSIZE_ASPECT_TOLERANCE = 0.05
_FIT_CACHE_DIR = "assets/cache/upscale_inputs"


def _reference_size(sizes: Iterable[tuple[int, int]]) -> tuple[int, int] | None:
    """The most common source size, the smaller one on a tie, or ``None`` with no sizes."""
    counts = Counter(sizes)
    if not counts:
        return None
    return min(counts, key=lambda size: (-counts[size], size[0] * size[1]))


def _fit_size(
    size: tuple[int, int] | None, reference: tuple[int, int] | None
) -> tuple[int, int] | None:
    """``reference`` when ``size`` is a clearly larger clip of the same shape, else ``None``.

    FlashVSR-style upscalers cost roughly with the pixels they produce, so one 720p clip among
    draft-size clips can take several times as long as its neighbours (or time out). Scaling such
    an outlier down to the usual size keeps every shot's cost, and look, consistent. A smaller
    clip, or one of a different shape, is left alone.
    """
    if size is None or reference is None or size == reference:
        return None
    area, ref_area = size[0] * size[1], reference[0] * reference[1]
    if area <= ref_area * _OVERSIZE_AREA_RATIO:
        return None
    aspect, ref_aspect = size[0] / size[1], reference[0] / reference[1]
    if abs(aspect - ref_aspect) / ref_aspect > _OVERSIZE_ASPECT_TOLERANCE:
        return None
    return reference


def _upscale_key(
    *,
    template_digest: str,
    attempt: int,
    width: int,
    height: int,
    fps: int,
    seed: int,
    source_size: tuple[int, int] | None,
    inputs: dict[str, Any] | None = None,
) -> str:
    """Fingerprint of everything that decides what an upscale of one shot looks like.

    ``inputs`` holds the other values the workflow binds (negative prompt, guide still, audio
    slice), only for bindings the workflow actually has, so an unused input never forces a redo.
    """
    canonical = json.dumps(
        {
            "workflow": template_digest,
            "attempt": attempt,
            "target": [width, height],
            "fps": fps,
            "seed": seed,
            "source": list(source_size) if source_size else None,
            "inputs": inputs or {},
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "v1:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _probe_size(path: Path) -> tuple[int, int] | None:
    try:
        info = media.probe(path)
    except MediaToolError:
        return None
    if info.width and info.height:
        return (info.width, info.height)
    return None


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

    Skips a shot whose selected attempt was already upscaled with the same workflow, target size,
    fps and seed (see ``AssetState.upscaled_key``), so re-running after a stop, a failure or a
    single re-approved shot only does the missing work. ``overwrite=True`` redoes everything.
    Clips upscaled before the key existed are redone once.

    One clip much larger than the rest (a leftover full-resolution take among drafts) is scaled
    down to the usual clip size before upload, so it does not cost several times as much.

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
    template_digest = template.digest()

    source_sizes: dict[str, tuple[int, int] | None] = {}
    for candidate in target_shots:
        chosen = candidate.video.selected or (candidate.video.best_attempt() if force else None)
        if chosen is not None and chosen.path and project.path(chosen.path).is_file():
            source_sizes[candidate.id] = _probe_size(project.path(chosen.path))
    reference_size = _reference_size(s for s in source_sizes.values() if s is not None)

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
        source = job.source_path
        if job.fit is not None:
            try:
                source = media.with_size(source, project.path(_FIT_CACHE_DIR), *job.fit)
            except MediaToolError as exc:
                log.warning(
                    "%s: could not scale to %dx%d (%s); using the original", shot.id, *job.fit, exc
                )
        with pool.borrow() as client:
            params: dict[str, Any] = {
                "video": client.upload(ensure_upload_audio_track(project, source)),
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
            shot.video.upscaled_key = job.key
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

    def _bound_inputs(shot: Shot) -> dict[str, Any]:
        """The non-video inputs ``_upscale_one`` sends for ``shot``, for bound params only."""
        found: dict[str, Any] = {}
        if template.accepts("negative_prompt"):
            found["negative_prompt"] = manifest.visual_bible.negative_prompt
        if template.accepts("audio"):
            found["audio"] = shot.audio_slice.path or None
        if template.accepts("image"):
            still = shot.still.selected
            found["image"] = [still.number, still.path] if still and still.path else None
        return found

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
        source_path = project.path(selected.path)
        if not source_path.is_file():
            raise ConfigError(f"Selected video file for {shot.id} is missing: {source_path}")
        source_size = source_sizes.get(shot.id)
        fit = _fit_size(source_size, reference_size)
        key = _upscale_key(
            template_digest=template_digest,
            attempt=selected.number,
            width=target_w,
            height=target_h,
            fps=video.fps,
            seed=project.config.seed + shot.index,
            source_size=fit or source_size,
            inputs=_bound_inputs(shot),
        )
        if (
            not overwrite
            and shot.video.upscaled_path
            and shot.video.upscaled_from_attempt == selected.number
            and shot.video.upscaled_key == key
            and project.path(shot.video.upscaled_path).is_file()
        ):
            log.info(
                "%s: attempt %d already upscaled with these settings; skipping",
                shot.id,
                selected.number,
            )
            _report(shot.id)
            return None
        if fit is not None and source_size is not None:
            log.warning(
                "%s: clip is %dx%d but most clips are %dx%d; scaling it down so it costs the same",
                shot.id,
                *source_size,
                *fit,
            )
        return _UpscaleJob(
            position=idx,
            shot=shot,
            selected=selected,
            source_path=source_path,
            destination=project.upscaled_video_path(shot.id, selected.number),
            fit=fit,
            key=key,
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
