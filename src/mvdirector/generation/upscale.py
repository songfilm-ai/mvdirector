# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Selective video upscaling: promote approved draft clips to target resolution via ComfyUI."""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import math
import os
import queue
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mvdirector import media
from mvdirector.assemble import (
    plan_upscale_windows,
    validate_override_size,
)
from mvdirector.comfy.client import ComfyClient, call_comfy_run, linked_cancel_event
from mvdirector.comfy.provider import ComfyEndpointProvider, StaticComfyProvider
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import validate_max_concurrency
from mvdirector.errors import BudgetExceeded, ComfyCancelledError, ConfigError, MediaToolError
from mvdirector.generation.candidates import ensure_upload_audio_track
from mvdirector.models import (
    AssetStatus,
    Attempt,
    Manifest,
    ProjectMode,
    Shot,
    UpscaleWindow,
    utc_now,
)
from mvdirector.project import Project
from mvdirector.review import policy as review_policy

if TYPE_CHECKING:
    from mvdirector.generation.runner import RunBudget

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _UpscaleJob:
    position: int
    shot: Shot
    selected: Attempt
    source_path: Path
    destination: Path
    #: Probed dimensions of ``source_path``, or ``None`` if unavailable.
    source_size: tuple[int, int] | None
    #: Probed frame rate of ``source_path`` (or ``video.fps`` fallback) preserved across upscaling.
    source_fps: int | float
    #: Scale the source to this size before upload (an oversized outlier), else ``None``.
    fit: tuple[int, int] | None
    #: Trim the source to this played frame window before upload, else ``None``.
    window: UpscaleWindow | None
    #: Fingerprint stored with the result; see ``AssetState.upscaled_key``.
    key: str


#: A clip this much larger (by area) than the usual clip counts as an outlier.
_OVERSIZE_AREA_RATIO = 1.2
#: Outliers are only scaled when their aspect ratio is this close to the usual clip's.
_OVERSIZE_ASPECT_TOLERANCE = 0.05
#: Granularity for computed spatial scale multipliers passed to workflows that accept them.
_SCALE_MULTIPLIER_STEP = 0.05
#: Relative FPS difference above which a spatial-only upscale is treated as misstamped.
_FPS_MISMATCH_TOLERANCE = 0.02
#: Frame-count match tolerance (fraction of source frames) identifying a spatial-only upscale.
_FRAME_COUNT_MATCH_RATIO = 0.05
#: Relative duration match tolerance distinguishing intentional temporal interpolation (e.g. VFI).
_INTERPOLATION_DURATION_TOLERANCE = 0.12
#: Sane bounds for probed video FPS so corrupted container headers cannot trigger runaway encoding.
_MIN_SANE_FPS = 1.0
_MAX_SANE_FPS = 240.0
_FIT_CACHE_DIR = "assets/cache/upscale_inputs"
_TRIM_CACHE_DIR = "assets/cache/upscale_trimmed"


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

    Video super-resolution upscalers cost roughly with the pixels they produce, so one full-size
    clip among smaller draft clips can take several times as long as its neighbors (or time out).
    Scaling such an outlier down to the usual size keeps every shot's cost, and look, consistent.
    A smaller clip, or one of a different shape, is left alone.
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


def _source_meets_target(source_size: tuple[int, int] | None, target_w: int, target_h: int) -> bool:
    """True when ``source_size`` already meets/exceeds target (including mod-16/32 grid snap)."""
    if source_size is None:
        return False
    src_w, src_h = source_size
    if src_w <= 0 or src_h <= 0 or target_w <= 0 or target_h <= 0:
        return False
    if src_w >= target_w and src_h >= target_h:
        return True
    # Grid-snapped native target clips (e.g. 1920x1072, 1072x1920, 3840x2144) sit <=16px
    # and <=2.5% under target on one axis — skip GPU VSR so assemble.py conforms in one pass.
    return (
        src_w >= target_w - 16
        and src_h >= target_h - 16
        and max(target_w / src_w, target_h / src_h) <= 1.025
    )


def _compute_scale_multiplier(
    source_size: tuple[int, int] | None,
    target_w: int,
    target_h: int,
) -> float | None:
    """Smallest ``0.05``-step scale factor ``>= 1.0`` that covers ``target_w x target_h``.

    Workflows with a fixed multiplier (such as 4x) massively oversample larger draft clips before
    downscaling back to target size. Computing the needed multiplier from the actual source and
    target dimensions avoids rendering and discarding millions of excess pixels per frame.
    """
    if source_size is None:
        return None
    src_w, src_h = source_size
    if src_w <= 0 or src_h <= 0 or target_w <= 0 or target_h <= 0:
        return None
    raw = max(target_w / src_w, target_h / src_h)
    if raw <= 1.0:
        return 1.0
    steps = math.ceil((raw / _SCALE_MULTIPLIER_STEP) - 1e-9)
    return round(max(1.0, steps * _SCALE_MULTIPLIER_STEP), 2)


def _upscale_key(
    *,
    template_digest: str,
    attempt: int,
    width: int,
    height: int,
    fps: int | float,
    seed: int,
    source_size: tuple[int, int] | None,
    max_chunk_seconds: float | None = None,
    window: UpscaleWindow | None = None,
    inputs: dict[str, Any] | None = None,
) -> str:
    """Fingerprint of everything that decides what an upscale of one shot looks like.

    ``inputs`` holds the other values the workflow binds (negative prompt, guide still, audio
    slice), only for bindings the workflow actually has, so an unused input never forces a redo.
    """
    payload: dict[str, Any] = {
        "workflow": template_digest,
        "attempt": attempt,
        "target": [width, height],
        "fps": fps,
        "seed": seed,
        "source": list(source_size) if source_size else None,
        "max_chunk_seconds": max_chunk_seconds,
        "inputs": inputs or {},
    }
    if window is not None:
        payload["window"] = [
            window.start_frame,
            window.frames,
            window.margin_head,
            window.margin_tail,
        ]
        if window.segments:
            payload["segments"] = [
                [seg.start_frame, seg.frames, seg.dest_frame] for seg in window.segments
            ]
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )
    return "v1:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _run_client(
    client: ComfyClient,
    graph: dict[str, Any],
    output: Any,
    destination: Path,
    job_timeout: float | None,
    *,
    cancel_event: threading.Event | None = None,
    caller_cancel_event: threading.Event | None = None,
    budget: RunBudget | None = None,
) -> Path:
    if caller_cancel_event is not None and caller_cancel_event.is_set():
        raise ComfyCancelledError("Upscale cancelled.")
    if budget is not None:
        budget.consume()
    t0 = time.monotonic()
    try:
        return call_comfy_run(
            client,
            graph,
            output,
            destination,
            job_timeout=job_timeout,
            cancel_event=cancel_event,
        )
    except ComfyCancelledError:
        if budget is not None:
            budget.refund()
        raise
    finally:
        if budget is not None:
            budget.record_gpu_seconds(time.monotonic() - t0)


def _split_chunk(source: Path, dst: Path, start: float, duration: float, fps: float) -> Path:
    """Extract ``[start, start + duration]`` from ``source`` preserving ``fps``."""
    media.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-ss",
            f"{max(0.0, start):.4f}",
            "-t",
            f"{max(0.05, duration):.4f}",
            "-i",
            str(source.resolve()),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-r",
            f"{fps:.6g}",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(dst.resolve()),
        ]
    )
    return dst


def _concat_upscaled_chunks(
    chunks: list[Path],
    original_source: Path,
    destination: Path,
    *,
    fps: float,
    has_audio: bool,
) -> Path:
    """Concatenate upscaled chunks frame-exactly via FFmpeg concat filter and optional audio."""
    if not chunks:
        raise MediaToolError("No upscaled chunks to concatenate.")
    if (
        isinstance(fps, bool)
        or not math.isfinite(fps)
        or not (_MIN_SANE_FPS <= fps <= _MAX_SANE_FPS)
    ):
        raise MediaToolError(f"Invalid concat frame rate: {fps!r}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.", suffix=".mp4", dir=destination.parent
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        cmd: list[str] = ["ffmpeg", "-y", "-v", "error"]
        for chunk in chunks:
            cmd.extend(["-protocol_whitelist", "file", "-i", str(chunk.resolve())])
        if has_audio:
            cmd.extend(["-protocol_whitelist", "file", "-i", str(original_source.resolve())])

        n = len(chunks)
        norm_chains = [
            f"[{i}:v:0]format=yuv420p,setsar=1,setpts=N/({fps:.8g}*TB)[v{i}]" for i in range(n)
        ]
        concat_inputs = "".join(f"[v{i}]" for i in range(n))
        filter_complex = (
            f"{';'.join(norm_chains)};"
            f"{concat_inputs}concat=n={n}:v=1:a=0,setpts=N/({fps:.8g}*TB)[vout]"
        )
        cmd.extend(["-filter_complex", filter_complex, "-map", "[vout]"])
        if has_audio:
            cmd.extend(["-map", f"{n}:a:0"])
        else:
            cmd.append("-an")
        cmd.extend(
            [
                "-r",
                f"{fps:.8g}",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "14",
                "-pix_fmt",
                "yuv420p",
            ]
        )
        if has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
        cmd.extend(["-movflags", "+faststart", str(tmp_path.resolve())])
        media.run(cmd)
        os.replace(tmp_path, destination)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return destination


def _probe_info(path: Path) -> media.MediaInfo | None:
    try:
        return media.probe(path)
    except MediaToolError:
        return None


def _info_size(info: media.MediaInfo | None) -> tuple[int, int] | None:
    if info is not None and info.width and info.height:
        return (info.width, info.height)
    return None


def _info_frames(info: media.MediaInfo | None) -> int:
    if info is None:
        return 0
    if info.nb_frames is not None and info.nb_frames > 0:
        return info.nb_frames
    if info.fps is not None and info.fps > 0 and info.duration > 0:
        return max(0, round(info.duration * info.fps))
    return 0


def _is_sane_fps(fps: float | None) -> bool:
    return fps is not None and math.isfinite(fps) and _MIN_SANE_FPS <= fps <= _MAX_SANE_FPS


def _effective_upscale_fps(info: media.MediaInfo | None, fallback_fps: int) -> int | float:
    """Return ``info.fps`` (normalized to ``int`` when integer-valued) or ``fallback_fps``."""
    if info is not None and _is_sane_fps(info.fps):
        assert info.fps is not None
        nearest = round(info.fps)
        if nearest > 0 and abs(info.fps - nearest) < 1e-3:
            return int(nearest)
        return round(info.fps, 6)
    return int(fallback_fps)


def preserve_source_fps(
    source: Path,
    output: Path,
    *,
    expected_fps: float | None = None,
) -> bool:
    """Normalize ``output`` back to ``source``'s frame rate when a spatial upscaler misstamped FPS.

    Spatial video super-resolution workflows emit the same number of frames as ``source``. If a
    workflow ignores the ``fps`` binding or hardcodes a different container rate (for example
    stamping a 16 fps clip as 24 fps), the output plays 1.5x fast and ends early, causing assembly
    to freeze the final frame before every cut. Genuine temporal interpolation workflows (whose
    frame count scales with the new FPS so duration stays intact) are left untouched.

    Returns ``True`` when ``output`` was normalized in place, ``False`` when already consistent.
    """
    in_info = _probe_info(source)
    out_info = _probe_info(output)
    if out_info is None or not _is_sane_fps(out_info.fps):
        return False
    assert out_info.fps is not None
    src_fps: float | None = (
        in_info.fps if (in_info is not None and _is_sane_fps(in_info.fps)) else expected_fps
    )
    if not _is_sane_fps(src_fps):
        return False
    assert src_fps is not None
    if abs(out_info.fps - src_fps) / src_fps <= _FPS_MISMATCH_TOLERANCE:
        return False
    src_frames = _info_frames(in_info)
    out_frames = _info_frames(out_info)
    if src_frames <= 0 or out_frames <= 0:
        return False
    src_dur = src_frames / src_fps
    out_dur = out_frames / out_info.fps
    if src_dur > 0 and abs(out_dur - src_dur) / src_dur <= _INTERPOLATION_DURATION_TOLERANCE:
        return False
    if abs(out_frames - src_frames) > max(2, round(_FRAME_COUNT_MATCH_RATIO * src_frames)):
        return False

    log.warning(
        "%s: upscaled clip has %d frames stamped at %.6gf instead of source %.6gf "
        "(%.2fs vs %.2fs); normalizing timestamps to preserve original duration",
        output.name,
        out_frames,
        out_info.fps,
        src_fps,
        out_dur,
        src_dur,
    )
    has_source_audio = bool(in_info is not None and in_info.has_audio)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output.stem}_fps.", suffix=".mp4", dir=output.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        cmd: list[str] = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-i",
            str(output.resolve()),
        ]
        if has_source_audio:
            cmd.extend(["-protocol_whitelist", "file", "-i", str(source.resolve())])
            cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
        else:
            cmd.extend(["-map", "0:v:0", "-an"])
        cmd.extend(
            [
                "-vf",
                f"setpts=N/({src_fps:.6g}*TB)",
                "-r",
                f"{src_fps:.6g}",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "12",
                "-pix_fmt",
                "yuv420p",
            ]
        )
        if has_source_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
        cmd.extend(["-movflags", "+faststart", str(tmp_path.resolve())])
        media.run(cmd)
        os.replace(tmp_path, output)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return True


class _ClientPool:
    """Hand each upscale worker a ComfyUI client, one job at a time per client."""

    def __init__(self, clients: list[ComfyClient]) -> None:
        self._size = len(clients)
        self._distinct_clients = len({id(client) for client in clients})
        self._available: queue.Queue[ComfyClient] = queue.Queue()
        for client in clients:
            self._available.put(client)

    @property
    def size(self) -> int:
        return self._size

    @property
    def distinct_clients(self) -> int:
        return self._distinct_clients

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
    comfy: ComfyClient | None,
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
    cancel_event: threading.Event | None = None,
    budget: RunBudget | None = None,
    ping_primary: bool = False,
    merge_on_save: bool = False,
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
    if cancel_event is not None and cancel_event.is_set():
        raise ComfyCancelledError("Upscale cancelled.")

    review_policy.refresh_reviews(manifest, project.config)
    video = project.config.video
    target_w = width if width is not None else video.width
    target_h = height if height is not None else video.height
    target_shots = [s for s in manifest.shots if shot_ids is None or s.id in shot_ids]
    total = len(target_shots)
    template_digest = template.digest()

    source_infos: dict[str, media.MediaInfo | None] = {}
    source_sizes: dict[str, tuple[int, int] | None] = {}
    for candidate in target_shots:
        chosen = candidate.video.selected or (candidate.video.best_attempt() if force else None)
        if chosen is not None and chosen.path and project.path(chosen.path).is_file():
            info = _probe_info(project.path(chosen.path))
            source_infos[candidate.id] = info
            source_sizes[candidate.id] = _info_size(info)
    reference_size = _reference_size(s for s in source_sizes.values() if s is not None)
    can_trim_project = (
        project.config.upscale.trim_handles and project.config.mode is ProjectMode.STANDARD
    )
    has_coverage_groups = any((s.coverage_group or "").strip() for s in manifest.shots)
    slice_coverage_or_intercut = project.config.mode is ProjectMode.STANDARD and (
        has_coverage_groups
        or project.config.video.multi_take_coverage
        or project.config.video.assembly_intercut
    )
    trim_margin_frames = project.config.upscale.trim_margin_frames
    unused_shot_ids: set[str] = set()
    intercut_shot_ids: set[str] = set()
    planned_windows: dict[str, UpscaleWindow | None] = (
        plan_upscale_windows(
            project,
            manifest,
            source_infos,
            force=force,
            margin_frames=trim_margin_frames,
            unused_shot_ids_out=unused_shot_ids,
            intercut_shot_ids_out=intercut_shot_ids,
        )
        if (can_trim_project or slice_coverage_or_intercut)
        else {}
    )

    state_lock = threading.Lock()  # guards the manifest, its saves, the counter and callbacks
    abort = threading.Event()
    first_error: BaseException | None = None
    error_lock = threading.Lock()
    finished = 0
    results: dict[int, Path] = {}

    def _record_error(exc: BaseException) -> None:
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
        abort.set()

    def _report(shot_id: str) -> None:
        nonlocal finished
        with state_lock:
            finished += 1
            if on_shot_done is not None:
                on_shot_done(shot_id, finished, total)

    max_chunk_seconds = project.config.upscale.max_chunk_seconds
    upload_lock = threading.Lock()
    upload_cache: dict[tuple[int, Path, int, int], str] = {}
    upload_in_flight: dict[tuple[int, Path, int, int], threading.Event] = {}

    def _upload_dedup(client: ComfyClient, path: Path) -> str:
        """Deduplicate repeated uploads of identical files on the same ComfyUI client."""
        resolved = path.resolve()
        try:
            st = resolved.stat()
        except OSError:
            return client.upload(path)
        key = (id(client), resolved, st.st_mtime_ns, st.st_size)
        while True:
            with upload_lock:
                cached = upload_cache.get(key)
                if cached is not None:
                    return cached
                inflight = upload_in_flight.get(key)
                if inflight is None:
                    inflight = threading.Event()
                    upload_in_flight[key] = inflight
                    owner = True
                else:
                    owner = False
            if not owner:
                inflight.wait()
                continue
            try:
                remote_name = client.upload(path)
                with upload_lock:
                    upload_cache[key] = remote_name
                return remote_name
            finally:
                with upload_lock:
                    upload_in_flight.pop(key, None)
                    inflight.set()

    def _build_params(
        client: ComfyClient,
        shot: Shot,
        selected: Attempt,
        video_source: Path,
        *,
        fps: int | float | None = None,
        scale_multiplier: float | None = None,
        audio_override: Path | None = None,
        use_default_audio: bool = True,
        audio_cache_dir: Path | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "video": _upload_dedup(
                client,
                ensure_upload_audio_track(project, video_source, cache_dir=audio_cache_dir),
            ),
            "width": target_w,
            "height": target_h,
            "fps": video.fps if fps is None else fps,
            "seed": project.config.seed + shot.index,
            "positive_prompt": selected.prompt,
            "negative_prompt": manifest.visual_bible.negative_prompt,
        }
        if template.accepts("scale_multiplier") and scale_multiplier is not None:
            params["scale_multiplier"] = scale_multiplier
        if template.accepts("audio"):
            audio_path: Path | None
            if audio_override is not None:
                audio_path = audio_override
            elif use_default_audio and shot.audio_slice.path:
                audio_path = project.path(shot.audio_slice.path)
            else:
                audio_path = None
            if audio_path is not None and audio_path.is_file():
                params["audio"] = _upload_dedup(client, audio_path)
        if template.accepts("image") and shot.still.selected and shot.still.selected.path:
            still_path = project.path(shot.still.selected.path)
            if still_path.is_file():
                params["image"] = _upload_dedup(client, still_path)
        return params

    def _upscale_one(
        job: _UpscaleJob, pool: _ClientPool, *, effective_cancel: threading.Event | None = None
    ) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ComfyCancelledError("Upscale cancelled.")
        if abort.is_set():
            return
        shot, selected = job.shot, job.selected
        source = job.source_path
        effective_source_size = job.fit or job.source_size
        if job.fit is not None:
            try:
                source = media.with_size(source, project.path(_FIT_CACHE_DIR), *job.fit)
            except MediaToolError as exc:
                log.warning(
                    "%s: could not scale to %dx%d (%s); using the original", shot.id, *job.fit, exc
                )
                effective_source_size = job.source_size
        used_window = job.window
        segmented_inputs: list[tuple[Path, float, float]] = []
        if used_window is not None and used_window.segments:
            try:
                for seg in used_window.segments:
                    seg_src = media.with_window(
                        source,
                        project.path(_TRIM_CACHE_DIR),
                        seg.start_frame,
                        seg.frames,
                    )
                    segmented_inputs.append(
                        (
                            seg_src,
                            seg.start_frame / used_window.source_fps,
                            seg.frames / used_window.source_fps,
                        )
                    )
            except MediaToolError as exc:
                log.warning(
                    "%s: could not trim %d disjoint upscale segment(s) (%s); upscaling full clip",
                    shot.id,
                    len(used_window.segments),
                    exc,
                )
                segmented_inputs.clear()
                used_window = None
        elif used_window is not None:
            try:
                source = media.with_window(
                    source,
                    project.path(_TRIM_CACHE_DIR),
                    used_window.start_frame,
                    used_window.frames,
                )
            except MediaToolError as exc:
                log.warning(
                    "%s: could not trim frames [%d..%d) (%s); upscaling the full clip",
                    shot.id,
                    used_window.start_frame,
                    used_window.start_frame + used_window.frames,
                    exc,
                )
                used_window = None
        scale_multiplier = _compute_scale_multiplier(effective_source_size, target_w, target_h)
        audio_trim_offset = (
            used_window.start_frame / used_window.source_fps if used_window is not None else 0.0
        )
        audio_trim_dur = (
            used_window.frames / used_window.source_fps if used_window is not None else None
        )
        chunk_info: media.MediaInfo | None = None
        if not segmented_inputs and max_chunk_seconds is not None:
            try:
                probed = media.probe(source)
                if probed.duration > max_chunk_seconds:
                    chunk_info = probed
            except MediaToolError as exc:
                log.warning(
                    "%s: could not probe duration for chunking (%s); upscaling in one pass",
                    shot.id,
                    exc,
                )
        if segmented_inputs or (chunk_info is not None and max_chunk_seconds is not None):
            src_fps = (
                chunk_info.fps
                if (chunk_info is not None and chunk_info.fps is not None and chunk_info.fps > 0)
                else float(job.source_fps)
            )
            audio_slice_path = (
                project.path(shot.audio_slice.path)
                if (template.accepts("audio") and shot.audio_slice.path)
                else None
            )
            if audio_slice_path is not None and not audio_slice_path.is_file():
                audio_slice_path = None
            audio_slice_dur = 0.0
            if audio_slice_path is not None:
                try:
                    audio_slice_dur = media.probe(audio_slice_path).duration
                except MediaToolError:
                    audio_slice_dur = 0.0
            with tempfile.TemporaryDirectory(prefix=f"mvd_upscale_{shot.id}_") as tmp_dir:
                tmp = Path(tmp_dir)
                chunk_specs: list[tuple[int, Path, Path, Path | None]] = []
                if segmented_inputs:
                    spec_idx = 0
                    for seg_src, seg_audio_start, seg_dur in segmented_inputs:
                        if cancel_event is not None and cancel_event.is_set():
                            raise ComfyCancelledError("Upscale cancelled.")
                        if abort.is_set():
                            return
                        seg_chunks = (
                            math.ceil(seg_dur / max_chunk_seconds)
                            if (max_chunk_seconds is not None and seg_dur > max_chunk_seconds)
                            else 1
                        )
                        if seg_chunks <= 1:
                            chunk_out = tmp / f"chunk_{spec_idx:03d}_out.mp4"
                            chunk_audio: Path | None = None
                            if (
                                audio_slice_path is not None
                                and audio_slice_dur > seg_audio_start + 0.05
                            ):
                                chunk_audio = tmp / f"chunk_{spec_idx:03d}_audio.wav"
                                media.slice_audio(
                                    audio_slice_path,
                                    chunk_audio,
                                    seg_audio_start,
                                    min(audio_slice_dur, seg_audio_start + seg_dur),
                                )
                            chunk_specs.append((spec_idx, seg_src, chunk_out, chunk_audio))
                            spec_idx += 1
                        else:
                            sub_dur = seg_dur / seg_chunks
                            for sub_i in range(seg_chunks):
                                if cancel_event is not None and cancel_event.is_set():
                                    raise ComfyCancelledError("Upscale cancelled.")
                                if abort.is_set():
                                    return
                                sub_start = sub_i * sub_dur
                                chunk_in = tmp / f"chunk_{spec_idx:03d}_in.mp4"
                                chunk_out = tmp / f"chunk_{spec_idx:03d}_out.mp4"
                                _split_chunk(seg_src, chunk_in, sub_start, sub_dur, src_fps)
                                chunk_audio = None
                                aud_start = seg_audio_start + sub_start
                                if (
                                    audio_slice_path is not None
                                    and audio_slice_dur > aud_start + 0.05
                                ):
                                    chunk_audio = tmp / f"chunk_{spec_idx:03d}_audio.wav"
                                    media.slice_audio(
                                        audio_slice_path,
                                        chunk_audio,
                                        aud_start,
                                        min(audio_slice_dur, aud_start + sub_dur),
                                    )
                                chunk_specs.append((spec_idx, chunk_in, chunk_out, chunk_audio))
                                spec_idx += 1
                    n_chunks = len(chunk_specs)
                else:
                    assert chunk_info is not None and max_chunk_seconds is not None
                    n_chunks = math.ceil(chunk_info.duration / max_chunk_seconds)
                    chunk_dur = chunk_info.duration / n_chunks
                    for chunk_idx in range(n_chunks):
                        if cancel_event is not None and cancel_event.is_set():
                            raise ComfyCancelledError("Upscale cancelled.")
                        if abort.is_set():
                            return
                        chunk_start = chunk_idx * chunk_dur
                        chunk_in = tmp / f"chunk_{chunk_idx:03d}_in.mp4"
                        chunk_out = tmp / f"chunk_{chunk_idx:03d}_out.mp4"
                        _split_chunk(source, chunk_in, chunk_start, chunk_dur, src_fps)
                        chunk_audio = None
                        audio_chunk_start = audio_trim_offset + chunk_start
                        if (
                            audio_slice_path is not None
                            and audio_slice_dur > audio_chunk_start + 0.05
                        ):
                            chunk_audio = tmp / f"chunk_{chunk_idx:03d}_audio.wav"
                            media.slice_audio(
                                audio_slice_path,
                                chunk_audio,
                                audio_chunk_start,
                                min(audio_slice_dur, audio_chunk_start + chunk_dur),
                            )
                        chunk_specs.append((chunk_idx, chunk_in, chunk_out, chunk_audio))

                def _run_chunk(spec: tuple[int, Path, Path, Path | None]) -> Path:
                    chunk_idx, chunk_in, chunk_out, chunk_audio = spec
                    if cancel_event is not None and cancel_event.is_set():
                        raise ComfyCancelledError("Upscale cancelled.")
                    if abort.is_set():
                        raise ComfyCancelledError("Upscale aborted.")
                    with pool.borrow() as chunk_client:
                        if cancel_event is not None and cancel_event.is_set():
                            raise ComfyCancelledError("Upscale cancelled.")
                        params = _build_params(
                            chunk_client,
                            shot,
                            selected,
                            chunk_in,
                            fps=job.source_fps,
                            scale_multiplier=scale_multiplier,
                            audio_override=chunk_audio,
                            use_default_audio=False,
                            audio_cache_dir=tmp / f"audio_cache_{chunk_idx:03d}",
                        )
                        _run_client(
                            chunk_client,
                            template.render(params),
                            template.bindings.output,
                            chunk_out,
                            template.bindings.job_timeout,
                            cancel_event=effective_cancel,
                            caller_cancel_event=cancel_event,
                            budget=budget,
                        )
                    preserve_source_fps(chunk_in, chunk_out, expected_fps=src_fps)
                    return chunk_out

                if n_chunks > 1 and pool.distinct_clients > 1:
                    chunk_workers = min(n_chunks, pool.distinct_clients)
                    upscaled_by_idx: dict[int, Path] = {}
                    chunk_ctx = contextvars.copy_context()
                    with ThreadPoolExecutor(
                        max_workers=chunk_workers,
                        thread_name_prefix=f"mvd-chunk-{shot.id}",
                    ) as chunk_exec:
                        chunk_futs: list[tuple[int, Future[Path]]] = []
                        try:
                            for spec in chunk_specs:
                                if cancel_event is not None and cancel_event.is_set():
                                    raise ComfyCancelledError("Upscale cancelled.")
                                if abort.is_set():
                                    return
                                chunk_futs.append(
                                    (
                                        spec[0],
                                        chunk_exec.submit(chunk_ctx.copy().run, _run_chunk, spec),
                                    )
                                )
                            for chunk_idx, fut in chunk_futs:
                                upscaled_by_idx[chunk_idx] = fut.result()
                        except BaseException:
                            abort.set()
                            for _, pending in chunk_futs:
                                pending.cancel()
                            raise
                    upscaled_chunks = [upscaled_by_idx[i] for i in range(n_chunks)]
                else:
                    upscaled_chunks = []
                    for spec in chunk_specs:
                        if cancel_event is not None and cancel_event.is_set():
                            raise ComfyCancelledError("Upscale cancelled.")
                        if abort.is_set():
                            return
                        upscaled_chunks.append(_run_chunk(spec))

                out_info = _probe_info(upscaled_chunks[0]) if upscaled_chunks else None
                concat_fps = (
                    out_info.fps
                    if (out_info is not None and out_info.fps is not None and out_info.fps > 0)
                    else float(job.source_fps)
                )
                _concat_upscaled_chunks(
                    upscaled_chunks,
                    source,
                    job.destination,
                    fps=concat_fps,
                    has_audio=bool(chunk_info is not None and chunk_info.has_audio)
                    and not segmented_inputs,
                )
        else:
            with pool.borrow() as client:
                if (
                    used_window is not None
                    and audio_trim_dur is not None
                    and template.accepts("audio")
                    and shot.audio_slice.path
                    and project.path(shot.audio_slice.path).is_file()
                ):
                    with tempfile.TemporaryDirectory(prefix=f"mvd_upscale_{shot.id}_") as tmp_dir:
                        tmp = Path(tmp_dir)
                        audio_slice_path = project.path(shot.audio_slice.path)
                        trimmed_audio: Path | None = None
                        try:
                            audio_slice_dur = media.probe(audio_slice_path).duration
                            if audio_slice_dur > audio_trim_offset + 0.05:
                                trimmed_audio = tmp / "trimmed_audio.wav"
                                media.slice_audio(
                                    audio_slice_path,
                                    trimmed_audio,
                                    audio_trim_offset,
                                    min(audio_slice_dur, audio_trim_offset + audio_trim_dur),
                                )
                        except MediaToolError:
                            trimmed_audio = None
                        params = _build_params(
                            client,
                            shot,
                            selected,
                            source,
                            fps=job.source_fps,
                            scale_multiplier=scale_multiplier,
                            audio_override=trimmed_audio,
                            use_default_audio=trimmed_audio is None,
                        )
                        _run_client(
                            client,
                            template.render(params),
                            template.bindings.output,
                            job.destination,
                            template.bindings.job_timeout,
                            cancel_event=effective_cancel,
                            caller_cancel_event=cancel_event,
                            budget=budget,
                        )
                else:
                    params = _build_params(
                        client,
                        shot,
                        selected,
                        source,
                        fps=job.source_fps,
                        scale_multiplier=scale_multiplier,
                    )
                    _run_client(
                        client,
                        template.render(params),
                        template.bindings.output,
                        job.destination,
                        template.bindings.job_timeout,
                        cancel_event=effective_cancel,
                        caller_cancel_event=cancel_event,
                        budget=budget,
                    )
            preserve_source_fps(source, job.destination, expected_fps=float(job.source_fps))
        actual_key = _upscale_key(
            template_digest=template_digest,
            attempt=selected.number,
            width=target_w,
            height=target_h,
            fps=job.source_fps,
            seed=project.config.seed + shot.index,
            source_size=effective_source_size,
            max_chunk_seconds=max_chunk_seconds,
            window=used_window,
            inputs=_bound_inputs(shot, scale_multiplier=scale_multiplier),
        )
        rel_dest = project.rel(job.destination)
        if merge_on_save:
            project.storage.push()
            stale = False
            still_referenced = False
            with project.acquire_run_lock(wait_seconds=15.0):
                fresh = project.load_manifest()
                fresh_shot = next((s for s in fresh.shots if s.id == shot.id), None)
                if (
                    fresh_shot is None
                    or fresh_shot.video.selected_attempt != selected.number
                    or fresh_shot.video.status is AssetStatus.PENDING
                ):
                    stale = True
                    still_referenced = (
                        fresh_shot is not None and fresh_shot.video.upscaled_path == rel_dest
                    )
                else:
                    fresh_shot.video.upscaled_path = rel_dest
                    fresh_shot.video.upscaled_from_attempt = selected.number
                    fresh_shot.video.upscaled_key = actual_key
                    fresh_shot.video.upscaled_window = used_window
                    fresh.updated_at = utc_now()
                    project.state.save_manifest(fresh)
            if stale:
                if not still_referenced:
                    job.destination.unlink(missing_ok=True)
                log.info(
                    "%s: discarded stale upscale for attempt %d (shot changed during upscale)",
                    shot.id,
                    selected.number,
                )
                _report(shot.id)
                return
            with state_lock:
                shot.video.upscaled_path = rel_dest
                shot.video.upscaled_from_attempt = selected.number
                shot.video.upscaled_key = actual_key
                shot.video.upscaled_window = used_window
                results[job.position] = job.destination
        else:
            with state_lock:
                shot.video.upscaled_path = rel_dest
                shot.video.upscaled_from_attempt = selected.number
                shot.video.upscaled_key = actual_key
                shot.video.upscaled_window = used_window
                project.save_manifest(manifest)
                results[job.position] = job.destination
        log.info("%s: upscaled attempt %d -> %s", shot.id, selected.number, job.destination)
        _report(shot.id)

    def _guarded(job: _UpscaleJob, pool: _ClientPool, effective_cancel: threading.Event) -> None:
        """Stop every worker from starting new shots the moment this one fails."""
        try:
            _upscale_one(job, pool, effective_cancel=effective_cancel)
        except BaseException as exc:
            _record_error(exc)
            raise

    def _bound_inputs(shot: Shot, *, scale_multiplier: float | None = None) -> dict[str, Any]:
        """The non-video inputs ``_upscale_one`` sends for ``shot``, for bound params only."""
        found: dict[str, Any] = {}
        if template.accepts("negative_prompt"):
            found["negative_prompt"] = manifest.visual_bible.negative_prompt
        if template.accepts("audio"):
            found["audio"] = shot.audio_slice.path or None
        if template.accepts("image"):
            still = shot.still.selected
            found["image"] = [still.number, still.path] if still and still.path else None
        if template.accepts("scale_multiplier") and scale_multiplier is not None:
            found["scale_multiplier"] = scale_multiplier
        return found

    stale_cleared_shots: list[tuple[Shot, int]] = []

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
        source_info = source_infos.get(shot.id)
        source_size = source_sizes.get(shot.id)
        source_fps = _effective_upscale_fps(source_info, video.fps)
        accepts_scale = template.accepts("scale_multiplier")
        # Path (b): under scale_multiplier super-resolution workflows (e.g. dynamic VSR),
        # clips already meeting target dimensions (native 1080p, mod-16 1920x1072, or 4K) skip
        # upscaling completely so assemble.py scales selected.path in a single pass with zero
        # intermediate transcode or OOM risk. Batch-clear any stale upscaled_* pointers safely.
        if accepts_scale and _source_meets_target(source_size, target_w, target_h):
            assert source_size is not None
            log.info(
                "%s: source clip is already %dx%d (>= target %dx%d); skipping upscale",
                shot.id,
                source_size[0],
                source_size[1],
                target_w,
                target_h,
            )
            if (
                shot.video.upscaled_path is not None
                or shot.video.upscaled_from_attempt is not None
                or shot.video.upscaled_key is not None
                or shot.video.upscaled_window is not None
            ):
                stale_cleared_shots.append((shot, selected.number))
            _report(shot.id)
            return None
        if (can_trim_project or slice_coverage_or_intercut) and shot.id in unused_shot_ids:
            log.info("%s: 0 frames used in assembly; skipping upscale", shot.id)
            if (
                shot.video.upscaled_path is not None
                or shot.video.upscaled_from_attempt is not None
                or shot.video.upscaled_key is not None
                or shot.video.upscaled_window is not None
            ):
                stale_cleared_shots.append((shot, selected.number))
            _report(shot.id)
            return None
        # Path (a): clips smaller than target skip _fit_size downscaling whenever the
        # upscale workflow accepts scale_multiplier (preserving native 720p detail in
        # mixed-resolution projects instead of shrinking to the 544p/480p modal size).
        fit = None if accepts_scale else _fit_size(source_size, reference_size)
        planned_scale = _compute_scale_multiplier(fit or source_size, target_w, target_h)
        apply_window = can_trim_project or (
            slice_coverage_or_intercut
            and (bool((shot.coverage_group or "").strip()) or shot.id in intercut_shot_ids)
        )
        window: UpscaleWindow | None = planned_windows.get(shot.id) if apply_window else None
        key = _upscale_key(
            template_digest=template_digest,
            attempt=selected.number,
            width=target_w,
            height=target_h,
            fps=source_fps,
            seed=project.config.seed + shot.index,
            source_size=fit or source_size,
            max_chunk_seconds=max_chunk_seconds,
            window=window,
            inputs=_bound_inputs(shot, scale_multiplier=planned_scale),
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
            source_size=source_size,
            source_fps=source_fps,
            fit=fit,
            window=window,
            key=key,
        )

    # Plan every shot before leasing any GPU endpoint: if all shots already have valid upscaled
    # outputs, skip leasing/cold-starting a GPU worker completely.
    jobs = [job for idx, shot in enumerate(target_shots, start=1) if (job := _plan(idx, shot))]
    if stale_cleared_shots:
        if merge_on_save:
            cleared_ids: set[str] = set()
            with project.acquire_run_lock(wait_seconds=15.0):
                fresh = project.load_manifest()
                fresh_by_id = {s.id: s for s in fresh.shots}
                dirty = False
                for skipped_shot, expected_attempt in stale_cleared_shots:
                    fresh_s = fresh_by_id.get(skipped_shot.id)
                    if (
                        fresh_s is not None
                        and fresh_s.video.selected_attempt == expected_attempt
                        and (
                            fresh_s.video.upscaled_path is not None
                            or fresh_s.video.upscaled_from_attempt is not None
                            or fresh_s.video.upscaled_key is not None
                            or fresh_s.video.upscaled_window is not None
                        )
                    ):
                        fresh_s.video.upscaled_path = None
                        fresh_s.video.upscaled_from_attempt = None
                        fresh_s.video.upscaled_key = None
                        fresh_s.video.upscaled_window = None
                        cleared_ids.add(skipped_shot.id)
                        dirty = True
                if dirty:
                    fresh.updated_at = utc_now()
                    project.state.save_manifest(fresh)
            for skipped_shot, _ in stale_cleared_shots:
                if skipped_shot.id in cleared_ids:
                    skipped_shot.video.upscaled_path = None
                    skipped_shot.video.upscaled_from_attempt = None
                    skipped_shot.video.upscaled_key = None
                    skipped_shot.video.upscaled_window = None
        else:
            for skipped_shot, _ in stale_cleared_shots:
                skipped_shot.video.upscaled_path = None
                skipped_shot.video.upscaled_from_attempt = None
                skipped_shot.video.upscaled_key = None
                skipped_shot.video.upscaled_window = None
            project.save_manifest(manifest)
    if not jobs:
        return []

    with ExitStack() as stack:
        effective_cancel = stack.enter_context(linked_cancel_event(abort, cancel_event))
        if comfy is None:
            provider = comfy_provider or StaticComfyProvider()
            primary = stack.enter_context(provider.lease(project))
            if ping_primary:
                primary.ping()
        else:
            primary = comfy

        if workers <= 1:
            pool = _build_client_pool(project, primary, comfy_provider, 1, stack)
            for job in jobs:
                if cancel_event is not None and cancel_event.is_set():
                    raise ComfyCancelledError("Upscale cancelled.")
                _upscale_one(job, pool, effective_cancel=effective_cancel)
            return [results[i] for i in sorted(results)]

        # When chunking is enabled on a small number of long shots, lease up to `workers`
        # endpoints so individual clips can parallelize their chunks across the pool.
        desired_clients = (
            workers
            if (max_chunk_seconds is not None and len(jobs) < workers)
            else min(workers, len(jobs))
        )
        pool = _build_client_pool(project, primary, comfy_provider, desired_clients, stack)
        active = min(workers, len(jobs))
        if active <= 1:
            for job in jobs:
                if cancel_event is not None and cancel_event.is_set():
                    raise ComfyCancelledError("Upscale cancelled.")
                _upscale_one(job, pool, effective_cancel=effective_cancel)
        else:
            caller_ctx = contextvars.copy_context()
            executor = stack.enter_context(
                ThreadPoolExecutor(max_workers=active, thread_name_prefix="mvd-upscale")
            )
            futures: list[Future[None]] = []
            try:
                for job in jobs:
                    if cancel_event is not None and cancel_event.is_set():
                        _record_error(ComfyCancelledError("Upscale cancelled."))
                        break
                    if abort.is_set():
                        break
                    futures.append(
                        executor.submit(
                            caller_ctx.copy().run, _guarded, job, pool, effective_cancel
                        )
                    )
                for fut in futures:
                    fut.result()
            except BaseException as exc:
                _record_error(exc)
                for pending in futures:
                    pending.cancel()
                if first_error is not None and first_error is not exc:
                    raise first_error from exc
                raise
            if first_error is not None:
                raise first_error
            if cancel_event is not None and cancel_event.is_set():
                raise ComfyCancelledError("Upscale cancelled.")
    return [results[i] for i in sorted(results)]
