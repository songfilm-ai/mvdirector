# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Chunked assembly, circular loop synthesis, HUD rendering, and caching for long-form mixes.

Each track chapter is rendered independently into ``assets/segments/<chapter_id>.mp4`` alongside a
JSON input stamp. Unchanged chapters are reused via stream-copy concatenation so regenerating a
single track splices into a 60-to-90+ minute video in seconds without re-encoding other chapters.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import math
import os
import random
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from mvdirector import media
from mvdirector.assemble import NotReadyError, _resolve_output_size
from mvdirector.audio.tracklist import (
    format_chapter_label,
    format_ffmetadata_chapters,
    format_youtube_chapters,
)
from mvdirector.config import MixConfig, MixHudConfig
from mvdirector.errors import ConfigError, MediaToolError, MVDError
from mvdirector.models import Manifest, MixChapter
from mvdirector.planning.mix_planner import (
    compute_visual_act_groups,
    quantize_loop_clip_seconds,
)
from mvdirector.project import Project, require_safe_id
from mvdirector.review.policy import is_ready, refresh_reviews, uses_stills_only
from mvdirector.store import atomic_write

log = logging.getLogger(__name__)

_FONT_CANDIDATES = (
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
)

# 320 kbps AAC = 40,000 bytes/sec; ~2% MP4 container/index overhead.
_MIX_AUDIO_BYTES_PER_SECOND = 320_000 // 8
_MUX_CONTAINER_OVERHEAD_RATIO = 1.02
# -movflags +faststart writes a full pass and shifts/rewrites the file during finalization
# (~2x output footprint on CoW/overlayfs/tmp-rewrite mounts); 2.5x gives safe headroom.
_FASTSTART_HEADROOM_MULTIPLIER = 2.5
# Single-pass MP4 (trailing moov) writes the file once; 1.15x covers container/AAC variance.
_SINGLE_PASS_HEADROOM_MULTIPLIER = 1.15

# A part file owned by another process (or a legacy unowned one) is only treated as orphaned once
# nothing has written to it for this long: PID liveness is host- and PID-namespace-local, so a
# live mux in another container sharing the volume looks dead from here. An active mux keeps
# bumping the mtime, including during the +faststart rewrite.
_FOREIGN_PART_MIN_IDLE_SECONDS = 10 * 60

_ACTIVE_MUX_PARTS_LOCK = threading.Lock()
_ACTIVE_MUX_PARTS: set[Path] = set()


def _is_pid_alive(pid: int) -> bool:
    """Return True when ``pid`` refers to a live process on this host."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


@dataclass(frozen=True)
class MixDiskSpacePlan:
    """Pre-flight free-disk assessment for final Mix Mode MP4 muxing."""

    free_bytes: int
    estimated_output_bytes: int
    faststart_required_bytes: int
    single_pass_required_bytes: int
    use_faststart: bool
    sufficient: bool


def _format_bytes(num_bytes: int) -> str:
    """Format a byte count in human-readable IEC units (B, KiB, MiB, GiB, TiB)."""
    val = float(max(0, num_bytes))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{int(val)} B" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


def _is_enospc_error(exc: BaseException) -> bool:
    """Return True when ``exc`` (or a chained cause) indicates an ENOSPC failure."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    for _ in range(6):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if isinstance(cur, OSError) and cur.errno == errno.ENOSPC:
            return True
        msg = str(cur).lower()
        if "no space left on device" in msg or "error code: -28" in msg:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def estimate_mix_output_bytes(
    segment_paths: Sequence[Path],
    video_seconds: float,
) -> int:
    """Estimate final muxed MP4 bytes from stream-copied chapter segments + 320 kbps AAC audio."""
    segments_bytes = 0
    for seg_path in segment_paths:
        try:
            st = seg_path.stat()
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and st.st_size > 0:
            segments_bytes += st.st_size
    safe_seconds = (
        float(video_seconds)
        if (
            isinstance(video_seconds, (int, float))
            and not isinstance(video_seconds, bool)
            and math.isfinite(video_seconds)
            and video_seconds > 0.0
        )
        else 0.0
    )
    audio_bytes = math.ceil(safe_seconds * _MIX_AUDIO_BYTES_PER_SECOND)
    raw_total = segments_bytes + audio_bytes
    if raw_total <= 0:
        return 0
    return math.ceil(raw_total * _MUX_CONTAINER_OVERHEAD_RATIO)


def check_mix_mux_disk_space(
    output_dir: Path,
    estimated_output_bytes: int,
    *,
    faststart_multiplier: float = _FASTSTART_HEADROOM_MULTIPLIER,
    single_pass_multiplier: float = _SINGLE_PASS_HEADROOM_MULTIPLIER,
) -> MixDiskSpacePlan:
    """Check free space on ``output_dir``'s mount and choose ``+faststart`` vs. single-pass mux."""
    if (
        isinstance(estimated_output_bytes, bool)
        or not isinstance(estimated_output_bytes, int)
        or estimated_output_bytes < 0
    ):
        raise ValueError(
            f"estimated_output_bytes must be a non-negative integer, got {estimated_output_bytes!r}"
        )
    for name, mult in (
        ("faststart_multiplier", faststart_multiplier),
        ("single_pass_multiplier", single_pass_multiplier),
    ):
        if (
            isinstance(mult, bool)
            or not isinstance(mult, (int, float))
            or not math.isfinite(mult)
            or mult <= 0.0
        ):
            raise ValueError(f"{name} must be a positive finite number, got {mult!r}")
    if faststart_multiplier < single_pass_multiplier:
        raise ValueError(
            f"faststart_multiplier ({faststart_multiplier}) must be >= "
            f"single_pass_multiplier ({single_pass_multiplier})"
        )

    usage = shutil.disk_usage(output_dir)
    free_bytes = max(0, int(usage.free))
    faststart_req = math.ceil(estimated_output_bytes * faststart_multiplier)
    single_pass_req = math.ceil(estimated_output_bytes * single_pass_multiplier)
    if free_bytes <= 0:
        return MixDiskSpacePlan(
            free_bytes=0,
            estimated_output_bytes=estimated_output_bytes,
            faststart_required_bytes=faststart_req,
            single_pass_required_bytes=single_pass_req,
            use_faststart=False,
            sufficient=False,
        )
    if free_bytes >= faststart_req:
        return MixDiskSpacePlan(
            free_bytes=free_bytes,
            estimated_output_bytes=estimated_output_bytes,
            faststart_required_bytes=faststart_req,
            single_pass_required_bytes=single_pass_req,
            use_faststart=True,
            sufficient=True,
        )
    if free_bytes >= single_pass_req:
        return MixDiskSpacePlan(
            free_bytes=free_bytes,
            estimated_output_bytes=estimated_output_bytes,
            faststart_required_bytes=faststart_req,
            single_pass_required_bytes=single_pass_req,
            use_faststart=False,
            sufficient=True,
        )
    return MixDiskSpacePlan(
        free_bytes=free_bytes,
        estimated_output_bytes=estimated_output_bytes,
        faststart_required_bytes=faststart_req,
        single_pass_required_bytes=single_pass_req,
        use_faststart=False,
        sufficient=False,
    )


def _cleanup_orphan_mux_parts(output: Path) -> int:
    """Remove stale ``.mvd_<stem>...part.mp4`` files left in ``output.parent`` by crashed muxes.

    Protects concurrent runs on sibling stems (e.g. ``MyMix.mp4`` vs ``MyMix_draft.mp4``), active
    in-process threads, live cross-process PIDs, directories, and symlinks. Parts owned by another
    PID (or legacy unowned parts) are only removed after ``_FOREIGN_PART_MIN_IDLE_SECONDS`` without
    a write, since PID liveness cannot see processes in other containers sharing the volume.
    """
    pid_prefix = f".mvd_{output.stem}..p"
    legacy_prefix = f".mvd_{output.stem}_"
    suffix = ".part.mp4"
    my_pid = os.getpid()
    removed = 0
    try:
        entries = list(output.parent.iterdir())
    except OSError:
        return 0
    with _ACTIVE_MUX_PARTS_LOCK:
        active_snapshot = set(_ACTIVE_MUX_PARTS)
    now = time.time()
    for entry in entries:
        name = entry.name
        if not name.endswith(suffix):
            continue
        foreign = True
        if name.startswith(pid_prefix):
            rest = name[len(pid_prefix) : -len(suffix)]
            pid_str, sep, _rand = rest.partition("_")
            if not sep or not pid_str.isdigit():
                continue
            owner_pid = int(pid_str)
            if owner_pid != my_pid and _is_pid_alive(owner_pid):
                continue
            foreign = owner_pid != my_pid
        elif name.startswith(legacy_prefix):
            rem = name[len(legacy_prefix) : -len(suffix)]
            # Legacy mkstemp tokens are 8 chars; longer tokens with "_" belong to sibling stems
            # such as "<stem>_draft_<rand8>.part.mp4".
            if not rem or ("_" in rem and len(rem) > 8):
                continue
        else:
            continue
        if entry.is_symlink():
            continue
        try:
            if entry.resolve() in active_snapshot:
                continue
            if foreign and now - entry.stat().st_mtime < _FOREIGN_PART_MIN_IDLE_SECONDS:
                continue
            if entry.is_file():
                entry.unlink(missing_ok=True)
                removed += 1
        except OSError:
            continue
    return removed


def _prune_rendered_segments(plans: Sequence[MixChapterPlan], segments_dir: Path) -> int:
    """Remove rendered chapter segment MP4s and stamps safely after a successful mux."""
    try:
        segments_root = segments_dir.resolve()
    except OSError:
        return 0
    removed = 0
    for plan in plans:
        for target in (plan.seg_path, plan.stamp_path):
            if target.is_symlink():
                continue
            try:
                if not target.resolve().is_relative_to(segments_root):
                    continue
                if target.is_file():
                    target.unlink(missing_ok=True)
                    removed += 1
            except OSError as exc:
                log.warning("Could not prune segment cache file %s: %s", target.name, exc)
    return removed


def _build_mix_mux_cmd(
    concat_path: Path,
    mix_path: Path,
    meta_path: Path,
    out_part: Path,
    *,
    video_seconds: float,
    use_faststart: bool,
) -> list[str]:
    """Build the final FFmpeg stream-copy concat + AAC audio mux command."""
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-f",
        "concat",
        "-i",
        str(concat_path.resolve()),
        "-protocol_whitelist",
        "file",
        "-i",
        str(mix_path.resolve()),
        "-protocol_whitelist",
        "file",
        "-f",
        "ffmetadata",
        "-i",
        str(meta_path.resolve()),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map_metadata",
        "2",
        "-map_chapters",
        "2",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "320k",
        # -shortest alone is not reliable with stream-copied video on FFmpeg 7/8; the
        # exact video length caps the output deterministically.
        "-shortest",
        "-t",
        f"{video_seconds:.6f}",
    ]
    if use_faststart:
        cmd.extend(["-movflags", "+faststart"])
    cmd.append(str(out_part.resolve()))
    return cmd


@dataclass(frozen=True)
class LoopUnitSource:
    shot_id: str
    path: Path
    is_video: bool
    head_handle: float


@dataclass(frozen=True)
class HudLayout:
    card_path: Path
    card_x: int
    card_y: int
    spec_w: int
    spec_h: int
    spec_x: int
    spec_y: int


@dataclass(frozen=True)
class HudTiming:
    display_seconds: float | None
    fade_in: float
    fade_out: float
    fade_out_start: float


@dataclass(frozen=True)
class MixChapterPlan:
    """Resolved inputs, output paths, and cache status for a single mix chapter segment."""

    chapter: MixChapter
    chapter_id: str
    frames: int
    seg_path: Path
    stamp_path: Path
    stamp: dict[str, Any]
    sources: tuple[LoopUnitSource, ...]
    source_rels: tuple[str, ...]
    needs_mix_audio: bool
    is_cached: bool
    width: int
    height: int
    fps: int


def hud_window_timing(display_seconds: float | None) -> HudTiming:
    """Compute HUD display window and clamped alpha fade durations for one chapter."""
    if display_seconds is None or not math.isfinite(display_seconds) or display_seconds <= 0.0:
        return HudTiming(display_seconds=None, fade_in=0.0, fade_out=0.0, fade_out_start=0.0)

    dur = float(display_seconds)
    base_in = 0.35
    base_out = 0.50
    total_base = base_in + base_out
    if dur < total_base:
        ratio = dur / total_base
        raw_in = base_in * ratio
        raw_out = base_out * ratio
    else:
        raw_in = base_in
        raw_out = base_out

    fade_in = round(raw_in, 4)
    fade_out = round(max(0.0, min(raw_out, dur - fade_in)), 4)
    fade_out_start = round(max(fade_in, dur - fade_out), 4)
    return HudTiming(
        display_seconds=round(dur, 4),
        fade_in=fade_in,
        fade_out=fade_out,
        fade_out_start=fade_out_start,
    )


def _even(value: float | int, minimum: int = 2) -> int:
    rounded = max(minimum, int(round(value)))
    return rounded - (rounded % 2)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _truncate_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_px: int) -> str:
    if max_px <= 0 or not text:
        return ""
    bbox = draw.textbbox((0, 0), text, font=font)
    if bbox[2] - bbox[0] <= max_px:
        return text
    ellipsis = "..."
    lo, hi = 0, len(text)
    best = ellipsis
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid].rstrip() + ellipsis
        cb = draw.textbbox((0, 0), cand, font=font)
        if cb[2] - cb[0] <= max_px:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _measure_text_width(draw: ImageDraw.ImageDraw, text: str, font: Any) -> int:
    if not text:
        return 0
    max_w = 0
    for line in text.splitlines() or [""]:
        bbox = draw.textbbox((0, 0), line, font=font)
        max_w = max(max_w, math.ceil(max(bbox[2] - bbox[0], bbox[2])))
    return max(0, max_w)


def render_hud_card(
    dst: Path,
    chapter: MixChapter,
    hud: MixHudConfig,
    frame_w: int,
    frame_h: int,
) -> HudLayout | None:
    """Render a compact anti-aliased RGBA HUD pill card with Pillow (no ffmpeg drawtext needed)."""
    if not hud.enabled:
        return None
    has_title = hud.show_title and bool(chapter.title.strip())
    watermark = " ".join(hud.watermark.split())
    has_watermark = bool(watermark)
    has_spec = hud.show_spectrum
    if not (has_title or has_watermark or has_spec):
        return None

    scale = max(0.45, min(2.0, frame_h / 720.0))
    pad_x = max(6, min(round(16 * scale), max(6, frame_w // 8)))
    pad_y = max(4, min(round(12 * scale), max(4, frame_h // 8)))
    gap_y = max(2, min(round(6 * scale), max(2, frame_h // 16)))
    margin_x = min(max(12, round(frame_w * 0.028)), max(0, (frame_w - 64) // 2))
    margin_y = min(max(12, round(frame_h * 0.04)), max(0, (frame_h - 32) // 2))

    frame_even_w = _even(frame_w, minimum=2)
    available_w = _even(max(2, frame_w - 2 * margin_x), minimum=2)
    cap_36_w = max(2, int(frame_w * 0.36) - (int(frame_w * 0.36) % 2))
    max_card_w = min(frame_even_w, available_w, cap_36_w)
    if max_card_w < 2 * pad_x + 4:
        pad_x = max(1, (max_card_w - 2) // 4)
    max_inner_w = max(2, max_card_w - 2 * pad_x)

    meta_font = _load_font(max(9, round(12 * scale)))
    title_font = _load_font(max(11, round(17 * scale)))
    probe_img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    probe_draw = ImageDraw.Draw(probe_img)

    meta_raw = ""
    if has_watermark:
        meta_raw = watermark.upper()
    elif has_title:
        meta_raw = f"CHAPTER {chapter.index + 1:02d}"
    title_raw = format_chapter_label(chapter.title, chapter.artist) if has_title else ""

    meta_line = _truncate_text(probe_draw, meta_raw, meta_font, max_inner_w) if meta_raw else ""
    title_line = _truncate_text(probe_draw, title_raw, title_font, max_inner_w) if title_raw else ""

    meta_w = _measure_text_width(probe_draw, meta_line, meta_font)
    title_w = _measure_text_width(probe_draw, title_line, title_font)
    content_w = max(meta_w, title_w)

    if has_spec:
        spec_min_w = round(140 * scale) if content_w == 0 else round(72 * scale)
        needed_inner_w = max(content_w, min(max_inner_w, spec_min_w))
    else:
        needed_inner_w = max(content_w, min(max_inner_w, round(32 * scale)))

    min_card_w = min(max_card_w, _even(2 * pad_x + 16, minimum=2))
    card_w = min(max_card_w, _even(needed_inner_w + 2 * pad_x, minimum=min_card_w))
    inner_w = max(2, card_w - 2 * pad_x)
    if has_spec and inner_w < 16:
        has_spec = False

    y_cursor = pad_y
    meta_h = 0
    if meta_line:
        mb = probe_draw.textbbox((0, 0), meta_line, font=meta_font)
        meta_h = max(10, round(mb[3] - mb[1]))
        y_cursor += meta_h + gap_y

    title_h = 0
    if title_line:
        tb = probe_draw.textbbox((0, 0), title_line, font=title_font)
        title_h = max(12, round(tb[3] - tb[1]))
        y_cursor += title_h + (gap_y if has_spec else 0)

    spec_w = _even(inner_w, minimum=16) if has_spec else 0
    spec_h = _even(max(18, round(28 * scale)), minimum=16) if has_spec else 0
    spec_rel_y = y_cursor
    max_card_h = _even(max(24, frame_h - 2 * margin_y), minimum=min(24, _even(frame_h, minimum=2)))
    max_card_h = min(max_card_h, _even(frame_h, minimum=2))
    if has_spec and spec_rel_y + spec_h + pad_y > max_card_h:
        # Frame too small to fit text + spectrum bar; drop the spectrum bar so the card fits.
        has_spec = False
        spec_w = 0
        spec_h = 0
    if has_spec:
        y_cursor += spec_h

    card_h = min(_even(y_cursor + pad_y, minimum=min(24, max_card_h)), max_card_h)
    card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(card)
    radius = min(max(4, round(10 * scale)), card_w // 2, card_h // 2)
    draw.rounded_rectangle(
        (0, 0, card_w - 1, card_h - 1),
        radius=radius,
        fill=(10, 12, 18, 168),
        outline=(255, 255, 255, 44),
        width=1,
    )

    text_y = pad_y
    if meta_line:
        draw.text((pad_x, text_y), meta_line, font=meta_font, fill=(185, 198, 220, 215))
        text_y += meta_h + gap_y
    if title_line:
        draw.text((pad_x, text_y), title_line, font=title_font, fill=(248, 250, 255, 245))

    dst.parent.mkdir(parents=True, exist_ok=True)
    card.save(dst, format="PNG")

    is_right = hud.position.endswith("right")
    is_top = hud.position.startswith("top")
    card_x = (
        max(0, frame_w - card_w - margin_x) if is_right else max(0, min(margin_x, frame_w - card_w))
    )
    card_y = (
        max(0, min(margin_y, frame_h - card_h)) if is_top else max(0, frame_h - card_h - margin_y)
    )
    return HudLayout(
        card_path=dst,
        card_x=card_x,
        card_y=card_y,
        spec_w=spec_w,
        spec_h=spec_h,
        spec_x=card_x + pad_x,
        spec_y=card_y + spec_rel_y,
    )


def chapter_frame_counts(chapters: Sequence[MixChapter], fps: int) -> list[int]:
    """Frames per chapter so cumulative cuts stay frame-locked across 90+ minutes."""
    return [round(ch.end * fps) - round(ch.start * fps) for ch in chapters]


def _read_stamp(marker: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(marker.read_text("utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


_MAX_LOOP_POOL_SOURCES = 15


def _seeded_rng(seed_key: str) -> random.Random:
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _effective_loop_blend(mix_cfg: MixConfig) -> str:
    return "smoothstep" if mix_cfg.visual_pacing == "living_scene" else mix_cfg.loop_blend


def _chapter_declared_shot_ids(
    manifest: Manifest,
    chapter: MixChapter,
    *,
    stills_only: bool,
    living_scene: bool,
) -> list[str]:
    """Return manifest-declared usable shot IDs for ``chapter`` independent of local disk state."""
    raw_ids = chapter.shot_ids[:1] if living_scene else chapter.shot_ids
    declared: list[str] = []
    for shot_id in raw_ids:
        try:
            shot = manifest.shot(shot_id)
        except KeyError as exc:
            raise ConfigError(
                f"Chapter '{chapter.id}' references unknown shot '{shot_id}'."
            ) from exc
        if not stills_only:
            video = shot.video.selected or shot.video.best_attempt()
            if video is not None and video.path:
                declared.append(shot_id)
                continue
        still = shot.still.selected or shot.still.best_attempt()
        if still is not None and still.path:
            declared.append(shot_id)
    return declared


def _materialize_shot_source(
    project: Project,
    manifest: Manifest,
    shot_id: str,
    *,
    draft: bool,
    stills_only: bool,
) -> LoopUnitSource | None:
    """Resolve one manifest shot ID to a concrete on-disk ``LoopUnitSource`` if present."""
    shot = manifest.shot(shot_id)
    if not stills_only:
        video = shot.video.selected or shot.video.best_attempt()
        if video is not None and video.path:
            rel = video.path
            if (
                not draft
                and shot.video.upscaled_path
                and shot.video.upscaled_from_attempt == video.number
                and project.path(shot.video.upscaled_path).is_file()
            ):
                rel = shot.video.upscaled_path
            path = project.path(rel)
            if path.is_file():
                raw_preroll = getattr(video, "preroll_seconds", 0.0)
                preroll = (
                    float(raw_preroll)
                    if (
                        isinstance(raw_preroll, (int, float))
                        and not isinstance(raw_preroll, bool)
                        and math.isfinite(raw_preroll)
                        and raw_preroll > 0.0
                    )
                    else 0.0
                )
                return LoopUnitSource(
                    shot_id,
                    path,
                    True,
                    round(shot.audio_slice.head_handle + preroll, 4),
                )
    still = shot.still.selected or shot.still.best_attempt()
    if still is not None and still.path:
        path = project.path(still.path)
        if path.is_file():
            return LoopUnitSource(shot_id, path, False, 0.0)
    return None


def _dedup_ids(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for shot_id in items:
        if shot_id not in seen:
            seen.add(shot_id)
            out.append(shot_id)
    return out


def _anchor_and_shuffle_ids(
    own_ids: Sequence[str],
    pool_ids: Sequence[str],
    *,
    seed_key: str,
    max_sources: int = _MAX_LOOP_POOL_SOURCES,
    cooldown_ids: Collection[str] = (),
) -> list[str]:
    """Build a deterministic chapter loop ID list anchored on ``own_ids[0]`` when available."""
    deduped = _dedup_ids(pool_ids)
    if not deduped:
        return []
    anchor = own_ids[0] if own_ids else None
    remaining = [sid for sid in deduped if anchor is None or sid != anchor]
    rng = _seeded_rng(seed_key)
    cooldown_set = set(cooldown_ids)
    fresh = [sid for sid in remaining if sid not in cooldown_set]
    cooled = [sid for sid in remaining if sid in cooldown_set]
    rng.shuffle(fresh)
    rng.shuffle(cooled)
    ordered = ([anchor] if anchor is not None else []) + fresh + cooled
    return ordered[: max(1, max_sources)]


def _resolve_all_chapter_sources(
    project: Project,
    manifest: Manifest,
    *,
    draft: bool,
) -> dict[str, list[LoopUnitSource]]:
    """Resolve loop clip pools for every chapter according to ``config.mix.visual_pacing``.

    Pooling, cooldown, and deterministic shuffling run over manifest-declared shot IDs first so
    remote workers staging only one chapter's ``plan.source_rels`` compute the exact same clip
    order and stamp as the host workspace.
    """
    pacing = project.config.mix.visual_pacing
    stills_only = uses_stills_only(manifest, project.config)
    living_scene = pacing == "living_scene"
    chapters = list(manifest.chapters)
    frame_counts = chapter_frame_counts(chapters, manifest.fps)
    declared_by_id: dict[str, list[str]] = {
        ch.id: _chapter_declared_shot_ids(
            manifest, ch, stills_only=stills_only, living_scene=living_scene
        )
        for ch in chapters
    }

    chosen_ids_by_chapter: dict[str, list[str]] = {}
    if pacing in ("per_track", "living_scene"):
        chosen_ids_by_chapter = declared_by_id
    elif pacing == "visual_acts":
        seed_prefix = f"{manifest.title}:{pacing}"
        for act_members in compute_visual_act_groups(len(chapters)):
            if len(act_members) <= 1:
                for ch_idx in act_members:
                    ch = chapters[ch_idx]
                    chosen_ids_by_chapter[ch.id] = declared_by_id[ch.id]
                continue
            act_pool = _dedup_ids(
                [sid for ch_idx in act_members for sid in declared_by_id[chapters[ch_idx].id]]
            )
            prev_act_ids: set[str] = set()
            for ch_idx in act_members:
                ch = chapters[ch_idx]
                chosen = _anchor_and_shuffle_ids(
                    declared_by_id[ch.id],
                    act_pool,
                    seed_key=f"{seed_prefix}:{ch.id}",
                    cooldown_ids=prev_act_ids,
                )
                chosen_ids_by_chapter[ch.id] = chosen
                if frame_counts[ch_idx] > 0:
                    prev_act_ids = set(chosen)
    else:
        # unified_pool: shuffle across the entire mix with an adjacent-chapter cooldown.
        seed_prefix = f"{manifest.title}:{pacing}"
        all_pool = _dedup_ids([sid for ch in chapters for sid in declared_by_id[ch.id]])
        prev_ids: set[str] = set()
        for ch_idx, ch in enumerate(chapters):
            chosen = _anchor_and_shuffle_ids(
                declared_by_id[ch.id],
                all_pool,
                seed_key=f"{seed_prefix}:{ch.id}",
                cooldown_ids=prev_ids,
            )
            chosen_ids_by_chapter[ch.id] = chosen
            if frame_counts[ch_idx] > 0:
                prev_ids = set(chosen)

    materialized_cache: dict[str, LoopUnitSource | None] = {}
    resolved: dict[str, list[LoopUnitSource]] = {}
    for ch in chapters:
        sources: list[LoopUnitSource] = []
        for sid in chosen_ids_by_chapter.get(ch.id, ()):
            if sid not in materialized_cache:
                materialized_cache[sid] = _materialize_shot_source(
                    project, manifest, sid, draft=draft, stills_only=stills_only
                )
            src = materialized_cache[sid]
            if src is not None:
                sources.append(src)
        resolved[ch.id] = sources
    return resolved


def _resolve_chapter_sources(
    project: Project,
    manifest: Manifest,
    chapter: MixChapter,
    *,
    draft: bool,
) -> list[LoopUnitSource]:
    resolved = _resolve_all_chapter_sources(project, manifest, draft=draft)
    if chapter.id in resolved:
        return resolved[chapter.id]
    stills_only = uses_stills_only(manifest, project.config)
    living_scene = project.config.mix.visual_pacing == "living_scene"
    declared = _chapter_declared_shot_ids(
        manifest, chapter, stills_only=stills_only, living_scene=living_scene
    )
    out: list[LoopUnitSource] = []
    for sid in declared:
        src = _materialize_shot_source(project, manifest, sid, draft=draft, stills_only=stills_only)
        if src is not None:
            out.append(src)
    return out


def _build_chapter_stamp(
    project: Project,
    chapter: MixChapter,
    frames: int,
    sources: Sequence[LoopUnitSource],
    mix_path: Path | None,
    *,
    width: int,
    height: int,
    fps: int,
    draft: bool,
) -> dict[str, Any]:
    mix_cfg: MixConfig = project.config.mix
    hud_cfg = mix_cfg.hud
    source_entries: list[dict[str, Any]] = []
    for src in sources:
        st = src.path.stat()
        source_entries.append(
            {
                "shot_id": src.shot_id,
                "rel": project.rel(src.path),
                "is_video": src.is_video,
                "head_handle": round(src.head_handle, 4),
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
            }
        )
    stamp: dict[str, Any] = {
        "chapter_id": chapter.id,
        "index": chapter.index,
        "start": round(chapter.start, 4),
        "end": round(chapter.end, 4),
        "frames": frames,
        "bpm": round(chapter.bpm, 2),
        "downbeat_offset": round(chapter.downbeat_offset, 4),
        "energy": round(chapter.energy, 4),
        "width": width,
        "height": height,
        "fps": fps,
        "draft": draft,
        "visual_source": mix_cfg.visual_source,
        "visual_pacing": mix_cfg.visual_pacing,
        "clip_seconds": round(mix_cfg.clip_seconds, 4),
        "xfade_seconds": round(mix_cfg.xfade_seconds, 4),
        "loop_blend": _effective_loop_blend(mix_cfg),
        "chapter_fade_seconds": round(mix_cfg.chapter_fade_seconds, 4),
        "beat_pulse": round(mix_cfg.beat_pulse, 4),
        "hud": hud_cfg.model_dump(mode="json"),
        "title": chapter.title if (hud_cfg.enabled and hud_cfg.show_title) else "",
        "artist": (chapter.artist or "") if (hud_cfg.enabled and hud_cfg.show_title) else "",
        "sources": source_entries,
    }
    if hud_cfg.enabled and hud_cfg.show_spectrum:
        if mix_path is None:
            raise MVDError("Mix audio file is required when HUD spectrum is enabled.")
        mix_stat = mix_path.stat()
        stamp["mix_audio"] = {
            "name": mix_path.name,
            "size": mix_stat.st_size,
            "mtime_ns": mix_stat.st_mtime_ns,
        }
    return stamp


def cached_segment_count(
    project: Project,
    manifest: Manifest,
    *,
    draft: bool = False,
) -> int:
    """Count chapters whose cached segment MP4 exists and matches current inputs/settings."""
    if not manifest.chapters:
        return 0
    try:
        mix_path = project.input_path(project.config.inputs.mix, "mix")
    except MVDError:
        return 0
    out_w, out_h = _resolve_output_size(project, draft=draft, width=None, height=None)
    all_sources = _resolve_all_chapter_sources(project, manifest, draft=draft)
    hits = 0
    for ch, frames in zip(manifest.chapters, chapter_frame_counts(manifest.chapters, manifest.fps)):
        if frames <= 0:
            continue
        seg_path = project.segment_video_path(ch.id, draft=draft)
        stamp_path = project.segment_stamp_path(ch.id, draft=draft)
        if not seg_path.is_file():
            continue
        sources = all_sources.get(ch.id, [])
        expected = _build_chapter_stamp(
            project,
            ch,
            frames,
            sources,
            mix_path,
            width=out_w,
            height=out_h,
            fps=manifest.fps,
            draft=draft,
        )
        if _read_stamp(stamp_path) == expected:
            hits += 1
    return hits


def _conform_unit_clip(
    src: LoopUnitSource,
    dst: Path,
    *,
    variant_idx: int,
    unit_frames: int,
    width: int,
    height: int,
    fps: int,
    draft: bool = False,
) -> None:
    """Conform one video clip or hero still into an exact ``unit_frames`` MP4."""
    if src.is_video:
        fit = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease:"
            f"flags=accurate_rnd:{media.sdr_bt709_scale_opts(media.probe_color_space(src.path))},"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,"
            f"{media.SDR_BT709_SETPARAMS_FILTER}"
        )
        vf = f"fps={fps},tpad=stop_mode=clone:stop_duration=4,{fit}"
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-ss",
            f"{src.head_handle:.4f}",
            "-i",
            str(src.path.resolve()),
            "-vf",
            vf,
            "-frames:v",
            str(unit_frames),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            *media.SDR_BT709_COLOR_ARGS,
            "-r",
            str(fps),
            str(dst),
        ]
        media.run(cmd)
        return

    # Hero still: 2x oversampled canvas + per-frame drift crop -> subpixel-smooth camera motion.
    win_w, win_h = width * 2, height * 2
    canvas_w, canvas_h = _even(win_w * 1.08), _even(win_h * 1.08)
    dx = max(0, canvas_w - win_w)
    dy = max(0, canvas_h - win_h)
    denom = max(1, unit_frames - 1)
    mode = variant_idx % 4
    x_expr = f"{dx}*n/{denom}" if mode in (0, 2) else f"{dx}*(1-n/{denom})"
    y_expr = f"{dy}*n/{denom}" if mode in (0, 1) else f"{dy}*(1-n/{denom})"
    vf = (
        f"scale={canvas_w}:{canvas_h}:force_original_aspect_ratio=increase,"
        f"crop={canvas_w}:{canvas_h},"
        f"crop=w={win_w}:h={win_h}:x='{x_expr}':y='{y_expr}',"
        f"scale={width}:{height}:flags=bilinear+accurate_rnd:{media.SDR_BT709_SCALE_OPTS},setsar=1,"
        f"format=yuv420p,{media.SDR_BT709_SETPARAMS_FILTER}"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-loop",
        "1",
        "-framerate",
        str(fps),
        "-i",
        str(src.path.resolve()),
        "-vf",
        vf,
        "-frames:v",
        str(unit_frames),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        *media.SDR_BT709_COLOR_ARGS,
        "-r",
        str(fps),
        str(dst),
    ]
    media.run(cmd)


def loop_xfade_transition(loop_blend: str) -> str:
    """FFmpeg ``xfade`` transition options for a chapter's loop-unit boundaries.

    ``smoothstep`` is a Hermite S-curve (``3P^2 - 2P^3``) dissolve (inspired by
    atomtanstudio/sound-and-vision ``server/sv/video/loops.py``). In a custom ``xfade``
    expression ``P`` falls from 1 at the start of the transition to 0 at its end, so the
    outgoing input ``A`` takes ``smoothstep(P)`` and the incoming input ``B`` takes the rest.
    """
    if loop_blend == "smoothstep":
        return "transition=custom:expr='A*(3*P*P-2*P*P*P)+B*(1-(3*P*P-2*P*P*P))'"
    return "transition=fade"


def _build_seamless_loop(
    sources: Sequence[LoopUnitSource],
    loop_dst: Path,
    work_dir: Path,
    chapter: MixChapter,
    project: Project,
    *,
    width: int,
    height: int,
    fps: int,
) -> Path:
    """Synthesize a circularly crossfaded master loop MP4 from ``sources`` (<= K xfade nodes)."""
    mix_cfg = project.config.mix
    video_cfg = project.config.video
    target_clip = quantize_loop_clip_seconds(
        chapter.bpm,
        video_cfg.beats_per_bar,
        mix_cfg.clip_seconds,
        mix_cfg.xfade_seconds,
        video_cfg.max_clip_seconds,
    )

    # Clamp unit length to the shortest actual video clip so loops never freeze on tpad frames.
    avail_list: list[float] = []
    for src in sources:
        if src.is_video:
            avail = max(0.0, media.probe(src.path).duration - src.head_handle)
            if avail >= 0.5:
                avail_list.append(avail)
    effective_clip = min([target_clip, *avail_list]) if avail_list else target_clip

    unit_frames = max(6, round(effective_clip * fps))
    desired_xfade = max(1, round(mix_cfg.xfade_seconds * fps))
    xfade_frames = min(desired_xfade, max(1, unit_frames // 3))
    stride_frames = max(2, unit_frames - xfade_frames)
    unit_frames = stride_frames + xfade_frames

    unit_paths: list[Path] = []
    for idx, src in enumerate(sources):
        unit_path = work_dir / f"unit_{idx:02d}.mp4"
        _conform_unit_clip(
            src,
            unit_path,
            variant_idx=idx,
            unit_frames=unit_frames,
            width=width,
            height=height,
            fps=fps,
        )
        unit_paths.append(unit_path)

    k = len(unit_paths)
    last = k - 1
    xfade_sec = xfade_frames / fps

    filter_parts: list[str] = [
        f"[{last}:v]split=2[last_tail][last_head]",
        f"[last_tail]trim=start_frame={stride_frames}:end_frame={unit_frames},setpts=PTS-STARTPTS[s0]",
    ]
    for idx in range(k - 1):
        filter_parts.append(
            f"[{idx}:v]trim=start_frame=0:end_frame={unit_frames},setpts=PTS-STARTPTS[s{idx + 1}]"
        )
    filter_parts.append(
        f"[last_head]trim=start_frame=0:end_frame={stride_frames},setpts=PTS-STARTPTS[s{k}]"
    )

    prev_label = "s0"
    xfade_mode = loop_xfade_transition(_effective_loop_blend(mix_cfg))
    for step in range(1, k + 1):
        out_label = "vloop" if step == k else f"xf{step}"
        offset_sec = ((step - 1) * stride_frames) / fps
        filter_parts.append(
            f"[{prev_label}][s{step}]xfade={xfade_mode}:"
            f"duration={xfade_sec:.6f}:offset={offset_sec:.6f}[{out_label}]"
        )
        prev_label = out_label

    inputs_argv: list[str] = []
    for unit_path in unit_paths:
        inputs_argv.extend(["-protocol_whitelist", "file", "-i", str(unit_path.resolve())])

    media.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            *inputs_argv,
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vloop]",
            "-frames:v",
            str(k * stride_frames),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            *media.SDR_BT709_COLOR_ARGS,
            "-r",
            str(fps),
            str(loop_dst),
        ]
    )
    return loop_dst


def _beat_pulse_filter(chapter: MixChapter, beats_per_bar: int, beat_pulse: float) -> str | None:
    """Delimiter-free ffmpeg ``eq=eval=frame`` expression synced to chapter BPM and downbeats."""
    if beat_pulse <= 0.0 or chapter.bpm <= 0.0:
        return None
    strength = round(beat_pulse * (0.5 + 0.5 * chapter.energy), 4)
    if strength <= 1e-4:
        return None
    omega_b = round(2.0 * math.pi * (chapter.bpm / 60.0), 5)
    omega_bar = round(omega_b / max(1, beats_per_bar), 5)
    phi = round(max(0.0, chapter.downbeat_offset - chapter.start), 4)

    beat_cos = f"(0.5+0.5*cos({omega_b}*(t-{phi})))"
    beat_p = f"({beat_cos}*{beat_cos}*{beat_cos}*{beat_cos})"
    bar_cos = f"(0.5+0.5*cos({omega_bar}*(t-{phi})))"
    bar_p = f"({bar_cos}*{bar_cos}*{bar_cos}*{bar_cos})"

    b_amp = round(0.026 * strength, 5)
    c_amp = round(0.050 * strength, 5)
    s_amp = round(0.070 * strength, 5)
    return (
        f"eq=eval=frame:"
        f"brightness='{b_amp}*{bar_p}':"
        f"contrast='1+{c_amp}*(0.4*{beat_p}+0.6*{bar_p})':"
        f"saturation='1+{s_amp}*{bar_p}'"
    )


def _render_chapter_segment(
    project: Project,
    chapter: MixChapter,
    frames: int,
    sources: Sequence[LoopUnitSource],
    mix_path: Path | None,
    seg_dst: Path,
    stamp_dst: Path,
    stamp: dict[str, Any],
    *,
    width: int,
    height: int,
    fps: int,
    draft: bool = False,
) -> None:
    """Render one chapter MP4 atomically with loop streaming, beat pulse, and HUD."""
    mix_cfg = project.config.mix
    chapter_dur = frames / fps
    seg_dst.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"mvd_seg_{chapter.id}_") as tmp:
        work = Path(tmp)
        inputs_argv: list[str] = []
        if sources:
            loop_mp4 = _build_seamless_loop(
                sources,
                work / "loop.mp4",
                work,
                chapter,
                project,
                width=width,
                height=height,
                fps=fps,
            )
            inputs_argv.extend(
                ["-protocol_whitelist", "file", "-stream_loop", "-1", "-i", str(loop_mp4.resolve())]
            )
        else:
            inputs_argv.extend(["-f", "lavfi", "-i", f"color=c=black:s={width}x{height}:r={fps}"])

        hud_layout = render_hud_card(
            work / "hud.png", chapter, mix_cfg.hud, frame_w=width, frame_h=height
        )
        hud_timing = hud_window_timing(mix_cfg.hud.display_seconds)
        next_input = 1
        hud_input_idx: int | None = None
        spec_input_idx: int | None = None

        if hud_layout is not None:
            hud_input_idx = next_input
            next_input += 1
            inputs_argv.extend(
                [
                    "-protocol_whitelist",
                    "file",
                    "-loop",
                    "1",
                    "-framerate",
                    str(fps),
                    "-i",
                    str(hud_layout.card_path.resolve()),
                ]
            )
            if hud_layout.spec_w > 0 and hud_layout.spec_h > 0:
                if mix_path is None:
                    raise MVDError("Mix audio file is required when HUD spectrum is enabled.")
                spec_input_idx = next_input
                next_input += 1
                spec_dur = (
                    min(chapter_dur, hud_timing.display_seconds)
                    if hud_timing.display_seconds is not None
                    else chapter_dur
                )
                inputs_argv.extend(
                    [
                        "-protocol_whitelist",
                        "file",
                        "-ss",
                        f"{chapter.start:.4f}",
                        "-t",
                        f"{spec_dur:.4f}",
                        "-i",
                        str(mix_path.resolve()),
                    ]
                )

        base_chain = [f"fps={fps}", "setsar=1", "format=yuv420p"]
        if sources:
            pulse = _beat_pulse_filter(
                chapter, project.config.video.beats_per_bar, mix_cfg.beat_pulse
            )
            if pulse is not None:
                base_chain.append(pulse)

        graph_parts: list[str] = [f"[0:v]{','.join(base_chain)}[vbase]"]
        current_label = "vbase"

        if hud_layout is not None and hud_input_idx is not None:
            if hud_timing.display_seconds is not None:
                alpha_filters = ["format=rgba"]
                if hud_timing.fade_in > 0.0:
                    alpha_filters.append(f"fade=t=in:st=0:d={hud_timing.fade_in:.4f}:alpha=1")
                if hud_timing.fade_out > 0.0:
                    alpha_filters.append(
                        f"fade=t=out:st={hud_timing.fade_out_start:.4f}:"
                        f"d={hud_timing.fade_out:.4f}:alpha=1"
                    )
                alpha_chain = ",".join(alpha_filters)
                enable_opt = f":enable='between(t,0,{hud_timing.display_seconds:.4f})'"
                graph_parts.append(f"[{hud_input_idx}:v]{alpha_chain}[vhud_src]")
                hud_src_label = "vhud_src"
            else:
                alpha_chain = "format=rgba"
                enable_opt = ""
                hud_src_label = f"{hud_input_idx}:v"

            graph_parts.append(
                f"[{current_label}][{hud_src_label}]overlay="
                f"x={hud_layout.card_x}:y={hud_layout.card_y}:format=auto{enable_opt}[vhud]"
            )
            current_label = "vhud"
            if spec_input_idx is not None:
                spec_whole = (
                    min(chapter_dur, hud_timing.display_seconds) + 0.5
                    if hud_timing.display_seconds is not None
                    else chapter_dur + 1.0
                )
                graph_parts.append(
                    f"[{spec_input_idx}:a:0]apad=whole_dur={spec_whole:.3f},"
                    f"showfreqs=s={hud_layout.spec_w}x{hud_layout.spec_h}:rate={fps}:"
                    f"mode=bar:fscale=log:ascale=cbrt:averaging=3:cmode=combined:"
                    f"colors=white@0.72,{alpha_chain}[vspec]"
                )
                graph_parts.append(
                    f"[{current_label}][vspec]overlay="
                    f"x={hud_layout.spec_x}:y={hud_layout.spec_y}:eof_action=pass:"
                    f"format=auto{enable_opt}[vcomp]"
                )
                current_label = "vcomp"

        tail_filters: list[str] = []
        eff_fade = min(mix_cfg.chapter_fade_seconds, chapter_dur * 0.25)
        if eff_fade >= 0.04:
            fade_out_start = max(0.0, chapter_dur - eff_fade)
            tail_filters.append(f"fade=t=in:st=0:d={eff_fade:.4f}")
            tail_filters.append(f"fade=t=out:st={fade_out_start:.4f}:d={eff_fade:.4f}")
        tail_filters.append("format=yuv420p")
        tail_filters.append(media.SDR_BT709_SETPARAMS_FILTER)
        graph_parts.append(f"[{current_label}]{','.join(tail_filters)}[vout]")

        fd, part_name = tempfile.mkstemp(
            prefix=f".mvd_{chapter.id}_", suffix=".part.mp4", dir=seg_dst.parent
        )
        os.close(fd)
        part_path = Path(part_name)
        try:
            media.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    *inputs_argv,
                    "-filter_complex",
                    ";".join(graph_parts),
                    "-map",
                    "[vout]",
                    "-frames:v",
                    str(frames),
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast" if draft else "faster",
                    "-crf",
                    "22" if draft else "18",
                    "-pix_fmt",
                    "yuv420p",
                    *media.SDR_BT709_COLOR_ARGS,
                    "-r",
                    str(fps),
                    "-video_track_timescale",
                    "90000",
                    "-g",
                    str(max(12, fps * 2)),
                    str(part_path.resolve()),
                ]
            )
            os.replace(part_path, seg_dst)
            atomic_write(stamp_dst, json.dumps(stamp, indent=2) + "\n")
        except BaseException:
            part_path.unlink(missing_ok=True)
            raise


def chapters_sidecar_path(output: Path) -> Path:
    """Sidecar YouTube chapter list path alongside ``output`` (``<stem>.chapters.txt``)."""
    return output.with_name(f"{output.stem}.chapters.txt")


def plan_mix_chapters(
    project: Project,
    manifest: Manifest,
    *,
    force: bool = False,
    draft: bool = False,
    width: int | None = None,
    height: int | None = None,
    chapters: Collection[str] | None = None,
    rebuild_cache: bool = False,
) -> list[MixChapterPlan]:
    """Resolve per-chapter render plans, input paths, and segment cache status for a mix."""
    if not manifest.chapters:
        raise MVDError("Mix manifest contains no chapters to assemble.")

    out_w, out_h = _resolve_output_size(project, draft=draft, width=width, height=height)
    refresh_reviews(manifest, project.config)

    stills_only = uses_stills_only(manifest, project.config)
    if project.config.mix.visual_pacing == "living_scene":
        required_ids = {ch.shot_ids[0] for ch in manifest.chapters if ch.shot_ids}
        required_shots = [s for s in manifest.shots if s.id in required_ids]
    else:
        required_shots = list(manifest.shots)
    blocked = [s.id for s in required_shots if not is_ready(s, stills_only=stills_only)]
    if blocked and not force:
        raise NotReadyError(
            f"{len(blocked)} loop unit(s) are unfinished or awaiting review: "
            f"{', '.join(blocked[:12])}{' ...' if len(blocked) > 12 else ''}. "
            "Finish them, or pass --force for a draft."
        )

    forced_ids: set[str] = set()
    for cid in chapters or ():
        try:
            forced_ids.add(manifest.chapter(cid).id)
        except KeyError as exc:
            raise MVDError(str(exc)) from exc

    hud_cfg = project.config.mix.hud
    needs_mix_audio = bool(hud_cfg.enabled and hud_cfg.show_spectrum)
    mix_path = project.input_path(project.config.inputs.mix, "mix") if needs_mix_audio else None

    all_sources = _resolve_all_chapter_sources(project, manifest, draft=draft)
    plans: list[MixChapterPlan] = []
    for ch, frames in zip(manifest.chapters, chapter_frame_counts(manifest.chapters, manifest.fps)):
        if frames <= 0:
            continue
        safe_id = require_safe_id(ch.id, "chapter id")
        seg_path = project.segment_video_path(safe_id, draft=draft)
        stamp_path = project.segment_stamp_path(safe_id, draft=draft)
        sources = tuple(all_sources.get(ch.id, ()))
        stamp = _build_chapter_stamp(
            project,
            ch,
            frames,
            sources,
            mix_path,
            width=out_w,
            height=out_h,
            fps=manifest.fps,
            draft=draft,
        )
        is_hit = (
            not rebuild_cache
            and safe_id not in forced_ids
            and seg_path.is_file()
            and _read_stamp(stamp_path) == stamp
        )
        source_rels = tuple(dict.fromkeys(project.rel(src.path) for src in sources))
        plans.append(
            MixChapterPlan(
                chapter=ch,
                chapter_id=safe_id,
                frames=frames,
                seg_path=seg_path,
                stamp_path=stamp_path,
                stamp=stamp,
                sources=sources,
                source_rels=source_rels,
                needs_mix_audio=needs_mix_audio,
                is_cached=is_hit,
                width=out_w,
                height=out_h,
                fps=manifest.fps,
            )
        )
    return plans


def render_mix_chapter_segment(
    project: Project,
    manifest: Manifest,
    chapter_id: str,
    *,
    force: bool = False,
    draft: bool = False,
    width: int | None = None,
    height: int | None = None,
    rebuild_cache: bool = False,
) -> tuple[Path, Path, bool]:
    """Render a single mix chapter segment MP4 and stamp atomically.

    Returns ``(seg_path, stamp_path, rendered)`` where ``rendered`` is ``False`` on a cache hit.
    """
    safe_target = require_safe_id(chapter_id, "chapter id")
    plans = plan_mix_chapters(
        project,
        manifest,
        force=force,
        draft=draft,
        width=width,
        height=height,
        chapters=[safe_target] if rebuild_cache else None,
        rebuild_cache=rebuild_cache,
    )
    plan = next((p for p in plans if p.chapter_id == safe_target), None)
    if plan is None:
        raise MVDError(f"Mix chapter '{safe_target}' not found or has zero frames.")
    if plan.is_cached:
        return plan.seg_path, plan.stamp_path, False

    mix_path = (
        project.input_path(project.config.inputs.mix, "mix") if plan.needs_mix_audio else None
    )
    project.segments_dir.mkdir(parents=True, exist_ok=True)
    log.info(
        "Chapter %s (%s): rendering %d frames (%.1fs)...",
        plan.chapter_id,
        plan.chapter.title,
        plan.frames,
        plan.frames / plan.fps,
    )
    _render_chapter_segment(
        project,
        plan.chapter,
        plan.frames,
        plan.sources,
        mix_path,
        plan.seg_path,
        plan.stamp_path,
        plan.stamp,
        width=plan.width,
        height=plan.height,
        fps=plan.fps,
        draft=draft,
    )
    return plan.seg_path, plan.stamp_path, True


def assemble_mix(
    project: Project,
    manifest: Manifest,
    output: Path,
    force: bool = False,
    *,
    draft: bool = False,
    width: int | None = None,
    height: int | None = None,
    chapters: Collection[str] | None = None,
    rebuild_cache: bool = False,
    reclaim_disk: Callable[[int], Any] | None = None,
    prune_segments_after_mux: bool = False,
) -> Path:
    """Render dirty chapter segments into ``assets/segments/`` and stream-copy mux the mix.

    Before final muxing, checks available disk space via ``shutil.disk_usage``:
    - Ample headroom (>= 2.5x estimated output): muxes with ``-movflags +faststart``.
    - Tight disk space (1.15x .. 2.5x): invokes optional ``reclaim_disk(needed_bytes)``, and if
      still tight, muxes a single-pass MP4 without ``+faststart`` to avoid 2x rewrite
      amplification.
    - Critically insufficient (< 1.15x even after reclamation): raises ``MediaToolError`` before
      launching ``ffmpeg`` without leaving partial temp files behind.
    """
    plans = plan_mix_chapters(
        project,
        manifest,
        force=force,
        draft=draft,
        width=width,
        height=height,
        chapters=chapters,
        rebuild_cache=rebuild_cache,
    )
    mix_path = project.input_path(project.config.inputs.mix, "mix")
    output.parent.mkdir(parents=True, exist_ok=True)
    project.segments_dir.mkdir(parents=True, exist_ok=True)

    rendered_count = 0
    reused_count = 0
    concat_entries: list[str] = []

    video_seconds = 0.0
    for plan in plans:
        video_seconds += plan.frames / float(plan.fps)
        if plan.is_cached:
            reused_count += 1
            log.info("Chapter %s: reusing cached segment (%s)", plan.chapter_id, plan.seg_path.name)
        else:
            log.info(
                "Chapter %s (%s): rendering %d frames (%.1fs)...",
                plan.chapter_id,
                plan.chapter.title,
                plan.frames,
                plan.frames / plan.fps,
            )
            _render_chapter_segment(
                project,
                plan.chapter,
                plan.frames,
                plan.sources,
                mix_path,
                plan.seg_path,
                plan.stamp_path,
                plan.stamp,
                width=plan.width,
                height=plan.height,
                fps=plan.fps,
                draft=draft,
            )
            rendered_count += 1
        concat_entries.append(f"file '{plan.seg_path.name}'")

    if not concat_entries:
        raise MVDError("No chapters with frames to assemble.")

    pruned_orphans = _cleanup_orphan_mux_parts(output)
    if pruned_orphans:
        log.info(
            "Cleaned up %d stale partial mux file(s) in %s before final assembly.",
            pruned_orphans,
            output.parent,
        )

    segment_paths = [plan.seg_path for plan in plans]
    estimated_output_bytes = estimate_mix_output_bytes(segment_paths, video_seconds)
    reclaimed_phases: set[str] = set()

    def _assess_disk() -> MixDiskSpacePlan | None:
        try:
            return check_mix_mux_disk_space(output.parent, estimated_output_bytes)
        except OSError as exc:
            log.warning("Could not check free disk space on %s: %s", output.parent, exc)
            return None

    def _try_reclaim(needed_bytes: int, *, phase: str) -> None:
        if phase in reclaimed_phases or reclaim_disk is None:
            return
        reclaimed_phases.add(phase)
        try:
            reclaim_disk(needed_bytes)
        except Exception as exc:  # noqa: BLE001
            log.warning("Disk reclamation hook failed (%s): %s", phase, exc)

    disk_plan = _assess_disk()
    if disk_plan is not None and not disk_plan.use_faststart:
        _try_reclaim(disk_plan.faststart_required_bytes, phase="preflight")
        disk_plan = _assess_disk()

    if disk_plan is not None and not disk_plan.sufficient:
        raise MediaToolError(
            f"Insufficient free disk space in {output.parent} to mux {output.name} "
            f"({_format_bytes(disk_plan.free_bytes)} free; estimated output "
            f"{_format_bytes(disk_plan.estimated_output_bytes)}, need at least "
            f"{_format_bytes(disk_plan.single_pass_required_bytes)} for single-pass mux or "
            f"{_format_bytes(disk_plan.faststart_required_bytes)} for +faststart). "
            "Free disk space or prune cached segment/workspace files and retry."
        )

    use_faststart = True if disk_plan is None else disk_plan.use_faststart
    if not use_faststart and disk_plan is not None:
        log.warning(
            "Low free disk space in %s (%s free < %s +faststart headroom for ~%s output); "
            "muxing single-pass MP4 without +faststart to avoid 2x rewrite disk amplification.",
            output.parent,
            _format_bytes(disk_plan.free_bytes),
            _format_bytes(disk_plan.faststart_required_bytes),
            _format_bytes(disk_plan.estimated_output_bytes),
        )

    concat_path: Path | None = None
    meta_path: Path | None = None
    out_part: Path | None = None
    tracked_parts: list[Path] = []

    def _new_out_part() -> Path:
        fd_part, tmp_name = tempfile.mkstemp(
            prefix=f".mvd_{output.stem}..p{os.getpid()}_", suffix=".part.mp4", dir=output.parent
        )
        os.close(fd_part)
        created = Path(tmp_name)
        resolved = created.resolve()
        with _ACTIVE_MUX_PARTS_LOCK:
            _ACTIVE_MUX_PARTS.add(resolved)
        tracked_parts.append(resolved)
        return created

    def _release_out_part(part: Path | None) -> None:
        if part is None:
            return
        part.unlink(missing_ok=True)
        try:
            resolved = part.resolve()
        except OSError:
            return
        with _ACTIVE_MUX_PARTS_LOCK:
            _ACTIVE_MUX_PARTS.discard(resolved)

    try:
        fd_c, concat_tmp = tempfile.mkstemp(
            prefix=".mvd_concat_", suffix=".txt", dir=project.segments_dir
        )
        os.close(fd_c)
        concat_path = Path(concat_tmp)

        fd_m, meta_tmp = tempfile.mkstemp(prefix=".mvd_ffmeta_", suffix=".txt", dir=output.parent)
        os.close(fd_m)
        meta_path = Path(meta_tmp)

        out_part = _new_out_part()

        concat_path.write_text("\n".join(concat_entries) + "\n", encoding="utf-8")
        meta_path.write_text(
            format_ffmetadata_chapters(manifest.chapters, manifest.title), encoding="utf-8"
        )
        try:
            media.run(
                _build_mix_mux_cmd(
                    concat_path,
                    mix_path,
                    meta_path,
                    out_part,
                    video_seconds=video_seconds,
                    use_faststart=use_faststart,
                )
            )
        except (MediaToolError, OSError) as exc:
            _release_out_part(out_part)
            out_part = None
            if not (use_faststart and _is_enospc_error(exc)):
                raise
            # Mid-mux ENOSPC during +faststart (e.g. concurrent disk contention): reclaim space
            # if possible and retry once in single-pass MP4 mode without +faststart.
            _try_reclaim(
                math.ceil(estimated_output_bytes * _SINGLE_PASS_HEADROOM_MULTIPLIER),
                phase="enospc_retry",
            )
            retry_plan = _assess_disk()
            if retry_plan is not None and not retry_plan.sufficient:
                raise MediaToolError(
                    f"ffmpeg ran out of disk space while muxing {output.name} "
                    f"({_format_bytes(retry_plan.free_bytes)} free after cleaning partial output; "
                    f"need at least {_format_bytes(retry_plan.single_pass_required_bytes)} for "
                    "single-pass mux). Free disk space or prune cached segment/workspace files "
                    "and retry."
                ) from exc
            log.warning(
                "Mix mux hit ENOSPC with +faststart on %s; retrying once in single-pass MP4 mode.",
                output.name,
            )
            out_part = _new_out_part()
            media.run(
                _build_mix_mux_cmd(
                    concat_path,
                    mix_path,
                    meta_path,
                    out_part,
                    video_seconds=video_seconds,
                    use_faststart=False,
                )
            )
        os.replace(out_part, output)
    finally:
        if concat_path is not None:
            concat_path.unlink(missing_ok=True)
        if meta_path is not None:
            meta_path.unlink(missing_ok=True)
        _release_out_part(out_part)
        if tracked_parts:
            with _ACTIVE_MUX_PARTS_LOCK:
                for tracked in tracked_parts:
                    _ACTIVE_MUX_PARTS.discard(tracked)

    if prune_segments_after_mux:
        pruned = _prune_rendered_segments(plans, project.segments_dir)
        log.info("Pruned %d rendered chapter segment file(s) after mux.", pruned)

    if project.config.mix.chapters_sidecar:
        yt_text, yt_warnings = format_youtube_chapters(manifest.chapters, manifest.duration)
        for warning in yt_warnings:
            log.warning("YouTube chapters: %s", warning)
        sidecar = chapters_sidecar_path(output)
        atomic_write(sidecar, yt_text)
        log.info("Wrote YouTube chapters sidecar: %s", sidecar)

    from mvdirector.audio import broadcast_qa as broadcast_qa_mod

    chapter_boundaries = [ch.start for ch in manifest.chapters if ch.start > 0.0]
    try:
        bqa = broadcast_qa_mod.analyze_broadcast_audio(mix_path, boundary_times=chapter_boundaries)
        level = logging.WARNING if bqa.problems() else logging.INFO
        log.log(level, "Mix audio QA (clicks checked at chapter joins): %s", bqa.summary())
    except Exception as exc:  # noqa: BLE001
        log.warning("Skipped mix broadcast audio QA on %s: %s", mix_path.name, exc)

    log.info(
        "Wrote %s (%d chapters: %d rendered, %d cached)",
        output,
        len(concat_entries),
        rendered_count,
        reused_count,
    )
    return output
