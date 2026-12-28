# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Deterministic zero-GPU framing-device overlays and transitions for ``mvd post``."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mvdirector import media
from mvdirector.errors import ConfigError, MVDError
from mvdirector.post import PostAssembleContext
from mvdirector.timeline import Timeline, TimelineOverlay

DIEGETIC_OVERLAY_KINDS = frozenset({"clock", "countdown", "counter"})
DIEGETIC_POSITIONS = frozenset(
    {"upper_left", "upper_right", "lower_left", "lower_right", "center", "lower_third"}
)
DIEGETIC_STYLES = frozenset({"minimal_mono", "led_display", "timecode_hud", "archival_stamp"})
COUNTER_TRIGGERS = frozenset({"beats", "bars", "sections", "clips", "interval"})
PROGRAMMATIC_TRANSITION_KINDS = frozenset(
    {"grid_tile_flip", "phone_swipe_up", "crt_channel_snap", "strip_scan_reveal"}
)

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_CLOCK_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_OV, _MAX_TR, _MAX_KF = 16, 32, 64
_MAX_DIM, _MAX_DUR, _MAX_TRIG = 7680, 7200.0, 16384
_MAX_OV_FPS, _MAX_OV_FRAMES, _MAX_TR_FRAMES, _MAX_TR_DIM = 24.0, 7200, 240, 1920
_TIMEOUT, _DAY = 300.0, 86400
_FILE_IN = ("-protocol_whitelist", "file", "-i")
_RAW_RGB = ("-f", "rawvideo", "-pix_fmt", "rgb24")
_H264 = ("-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p")
_H264_FAST = ("-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p")
_MONO_FONTS = (
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
)


def sanitize_overlay_text(raw: Any, *, max_len: int = 64, keep_edge_spaces: bool = False) -> str:
    """Strip control chars/newlines and collapse whitespace for safe text rendering."""
    if not isinstance(raw, str):
        return ""
    cleaned = _CTRL_RE.sub(" ", raw)
    core = " ".join(cleaned.split())
    if not core:
        return ""
    if keep_edge_spaces:
        lead = " " if cleaned.startswith(" ") else ""
        tail = " " if cleaned.endswith(" ") else ""
        core = f"{lead}{core}{tail}"
    return core[: max(0, int(max_len))]


def escape_ffmpeg_drawtext(text: str) -> str:
    """Escape arbitrary text defensively for FFmpeg ``drawtext`` filtergraph arguments."""
    out = sanitize_overlay_text(text, max_len=256).replace("\\", "\\\\")
    for ch in (":", "'", ";", "[", "]", ",", "%"):
        out = out.replace(ch, f"\\{ch}")
    return out


def _safe_path(path: Path) -> str:
    text = str(path.resolve())
    if any(ch in text for ch in ("\x00", "\r", "\n")):
        raise ConfigError(f"Unsafe media path: {path!r}")
    return f"./{text}" if text.startswith("-") else text


def _hex_color(raw: Any, default: str = "#F59E0B") -> str:
    cleaned = str(raw or "").strip().upper()
    return cleaned if _HEX_RE.match(cleaned) else default


def _num(raw: Any, default: float, lo: float, hi: float) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    val = float(raw)
    return max(lo, min(hi, val)) if math.isfinite(val) else default


def _inum(raw: Any, default: int, lo: int, hi: int) -> int:
    return int(round(_num(raw, float(default), float(lo), float(hi))))


def parse_clock_seconds(raw: str) -> int:
    """Parse 24-hour ``HH:MM`` or ``HH:MM:SS`` into seconds since midnight ``[0, 86399]``."""
    m = _CLOCK_RE.match(raw.strip()) if isinstance(raw, str) else None
    if not m:
        raise ConfigError(f"Invalid clock time {raw!r}; expected 'HH:MM' or 'HH:MM:SS'.")
    hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        raise ConfigError(f"Clock time out of range: {raw!r}.")
    return hh * 3600 + mm * 60 + ss


@dataclass(frozen=True)
class BadgeChrome:
    label: str = ""
    position: str = "upper_right"
    style: str = "timecode_hud"
    accent_color: str = "#F59E0B"
    opacity: float = 0.92


@dataclass(frozen=True)
class DiegeticClockSpec:
    start_seconds: int
    end_seconds: int
    wrap_midnight: bool = True
    show_seconds: bool = False
    format_24h: bool = True
    keyframes: tuple[tuple[float, int], ...] = ()
    prefix: str = ""
    suffix: str = ""
    chrome: BadgeChrome = BadgeChrome()


@dataclass(frozen=True)
class CountdownSpec:
    t_zero_seconds: float
    prefix_minus: str = "T-"
    prefix_plus: str = "T+"
    show_hours: bool = False
    show_tenths: bool = False
    chrome: BadgeChrome = BadgeChrome("", "upper_left", "led_display", "#EF4444")


@dataclass(frozen=True)
class BeatCounterSpec:
    prefix: str = "TAKE "
    suffix: str = ""
    start_value: int = 1
    step: int = 1
    zero_pad: int = 2
    trigger: str = "beats"
    every_n: int = 1
    interval_seconds: float = 1.0
    min_value: int | None = None
    max_value: int | None = None
    timestamps: tuple[float, ...] = ()
    chrome: BadgeChrome = BadgeChrome("", "upper_left", "archival_stamp", "#38BDF8")


def _params(ov: TimelineOverlay | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(ov, TimelineOverlay):
        return ov.params if isinstance(ov.params, Mapping) else {}
    return ov


def _chrome(
    ov: TimelineOverlay | Mapping[str, Any], pos: str, style: str, color: str
) -> BadgeChrome:
    p = _params(ov)
    lbl = p.get("label") or (ov.text if isinstance(ov, TimelineOverlay) else "")
    pv, sv = (
        str(p.get("position") or pos).strip().lower(),
        str(p.get("style") or style).strip().lower(),
    )
    return BadgeChrome(
        sanitize_overlay_text(lbl, max_len=32),
        pv if pv in DIEGETIC_POSITIONS else pos,
        sv if sv in DIEGETIC_STYLES else style,
        _hex_color(p.get("accent_color"), color),
        _num(p.get("opacity"), 0.92, 0.1, 1.0),
    )


def _finite_nonneg(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fv = float(val)
    return fv if math.isfinite(fv) and 0.0 <= fv <= _MAX_DUR else None


def _opt_inum(raw: Any, default: int) -> int | None:
    return None if raw is None else _inum(raw, default, -999_999, 999_999)


def _edge_txt(raw: Any, max_len: int) -> str:
    return sanitize_overlay_text(raw, max_len=max_len, keep_edge_spaces=True)


def parse_clock_spec(
    ov: TimelineOverlay | Mapping[str, Any],
    timeline: Timeline | None = None,
    *,
    section_starts: Sequence[tuple[float, str]] = (),
) -> DiegeticClockSpec:
    """Validate and normalize ``kind='clock'`` overlay parameters."""
    p = _params(ov)
    s_raw = str(p.get("start_time") or "00:00").strip()
    e_raw = str(p.get("end_time") or s_raw).strip()
    anchors: list[tuple[float, int]] = []
    raw_kf = p.get("keyframes")
    if isinstance(raw_kf, Sequence) and not isinstance(raw_kf, (str, bytes)):
        for item in raw_kf[:_MAX_KF]:
            if isinstance(item, Mapping) and (at := _finite_nonneg(item.get("at_sec"))) is not None:
                anchors.append((at, parse_clock_seconds(str(item.get("time") or ""))))
    raw_sec = p.get("section_times")
    if not anchors and isinstance(raw_sec, Mapping):
        smap = {
            str(k).strip().lower(): parse_clock_seconds(str(v))
            for k, v in list(raw_sec.items())[:_MAX_KF]
            if isinstance(k, str) and k.strip()
        }
        sec_pairs: Sequence[tuple[float, str]] = (
            section_starts
            if section_starts
            else [
                (float(c.start), str(c.section or "")) for c in (timeline.clips if timeline else ())
            ]
        )
        seen_keys: set[str] = set()
        for t, name in sec_pairs:
            key = name.strip().lower()
            if key and key in smap and key not in seen_keys:
                seen_keys.add(key)
                anchors.append((float(t), smap[key]))
    anchors.sort(key=lambda x: x[0])
    ds = s_raw.count(":") == 2 or e_raw.count(":") == 2
    return DiegeticClockSpec(
        parse_clock_seconds(s_raw),
        parse_clock_seconds(e_raw),
        bool(p.get("wrap_midnight", True)),
        bool(p.get("show_seconds", ds)),
        bool(p.get("format_24h", True)),
        tuple(anchors),
        _edge_txt(p.get("prefix"), 16),
        _edge_txt(p.get("suffix"), 16),
        _chrome(ov, "upper_right", "timecode_hud", "#F59E0B"),
    )


def parse_countdown_spec(ov: TimelineOverlay | Mapping[str, Any]) -> CountdownSpec:
    """Validate and normalize ``kind='countdown'`` overlay parameters."""
    p = _params(ov)
    end_d = (
        float(ov.end)
        if isinstance(ov, TimelineOverlay)
        else _num(p.get("end_sec"), 0.0, 0.0, _MAX_DUR)
    )
    return CountdownSpec(
        _num(p.get("t_zero_seconds"), end_d, 0.0, _MAX_DUR),
        _edge_txt(p.get("prefix_minus", "T-"), 12) or "T-",
        _edge_txt(p.get("prefix_plus", "T+"), 12) or "T+",
        bool(p.get("show_hours", False)),
        bool(p.get("show_tenths", False)),
        _chrome(ov, "upper_left", "led_display", "#EF4444"),
    )


def parse_counter_spec(ov: TimelineOverlay | Mapping[str, Any]) -> BeatCounterSpec:
    """Validate and normalize ``kind='counter'`` overlay parameters."""
    p = _params(ov)
    trig = str(p.get("trigger") or "beats").strip().lower()
    raw_ts = p.get("timestamps")
    seq = (
        raw_ts[:_MAX_TRIG]
        if isinstance(raw_ts, Sequence) and not isinstance(raw_ts, (str, bytes))
        else ()
    )
    ts = sorted(fv for v in seq if (fv := _finite_nonneg(v)) is not None)
    lo_b, hi_b = _opt_inum(p.get("min_value"), -999_999), _opt_inum(p.get("max_value"), 999_999)
    if lo_b is not None and hi_b is not None and lo_b > hi_b:
        lo_b, hi_b = hi_b, lo_b
    pref = p.get("prefix") if "prefix" in p and p.get("prefix") is not None else "TAKE "
    return BeatCounterSpec(
        _edge_txt(pref, 24),
        _edge_txt(p.get("suffix"), 16),
        _inum(p.get("start_value"), 1, -999_999, 999_999),
        _inum(p.get("step"), 1, -10_000, 10_000),
        _inum(p.get("zero_pad"), 2, 0, 6),
        trig if trig in COUNTER_TRIGGERS else "beats",
        _inum(p.get("every_n"), 1, 1, 64),
        _num(p.get("interval_seconds"), 1.0, 0.05, 3600.0),
        lo_b,
        hi_b,
        tuple(ts),
        _chrome(ov, "upper_left", "archival_stamp", "#38BDF8"),
    )


def format_story_clock_at(
    t_sec: float, start_sec: float, end_sec: float, spec: DiegeticClockSpec
) -> str:
    """Evaluate an advancing story clock at ``t_sec`` with clean midnight wraparound."""
    if spec.keyframes:
        pts: list[tuple[float, float]] = [(spec.keyframes[0][0], float(spec.keyframes[0][1]))]
        for at_t, tod in spec.keyframes[1:]:
            c = float(tod)
            while spec.wrap_midnight and c < pts[-1][1]:
                c += _DAY
            pts.append((at_t, c))
        val = pts[0][1] if t_sec <= pts[0][0] else pts[-1][1]
        for (t0, c0), (t1, c1) in zip(pts, pts[1:]):
            if t0 <= t_sec <= t1:
                val = c0 if t1 <= t0 else c0 + (c1 - c0) * ((t_sec - t0) / (t1 - t0))
                break
    else:
        span = max(0.0, float(end_sec) - float(start_sec))
        frac = 0.0 if span <= 1e-6 else max(0.0, min(1.0, (float(t_sec) - float(start_sec)) / span))
        wrap = _DAY if spec.wrap_midnight and spec.end_seconds < spec.start_seconds else 0.0
        val = float(spec.start_seconds) + (spec.end_seconds + wrap - spec.start_seconds) * frac
    sod = int(math.floor(val + 1e-6)) % _DAY
    hh, mm, ss = sod // 3600, (sod % 3600) // 60, sod % 60
    hd = hh if spec.format_24h else (hh % 12 or 12)
    hm = f"{hd:02d}:{mm:02d}:{ss:02d}" if spec.show_seconds else f"{hd:02d}:{mm:02d}"
    body = hm if spec.format_24h else f"{hm} {'AM' if hh < 12 else 'PM'}"
    return f"{spec.prefix}{body}{spec.suffix}"


def format_countdown_at(t_sec: float, spec: CountdownSpec) -> str:
    """Evaluate a mission ``T-minus -> T-plus`` countdown string at ``t_sec``."""
    delta = max(-359_999.0, min(359_999.0, float(t_sec) - float(spec.t_zero_seconds)))
    if spec.show_tenths:
        tenths = int(round(delta * 10.0))
        prefix = spec.prefix_plus if tenths > 0 else spec.prefix_minus
        whole, tail = abs(tenths) // 10, f".{abs(tenths) % 10}"
    else:
        prefix, tail = (spec.prefix_minus if delta <= 1e-6 else spec.prefix_plus), ""
        whole = (
            int(math.ceil(-delta - 1e-6))
            if delta < -1e-6
            else max(0, int(math.floor(delta + 1e-6)))
        )
    hh, ss = whole // 3600, whole % 60
    mm = (whole % 3600) // 60 if spec.show_hours else whole // 60
    core = f"{hh:02d}:{mm:02d}:{ss:02d}{tail}" if spec.show_hours else f"{mm:02d}:{ss:02d}{tail}"
    return f"{prefix}{core}"


def resolve_counter_triggers_from_lists(
    start_sec: float,
    end_sec: float,
    spec: BeatCounterSpec,
    *,
    beats: Sequence[float] = (),
    bars: Sequence[float] = (),
    section_starts: Sequence[float] = (),
    clip_starts: Sequence[float] = (),
) -> tuple[float, ...]:
    """Return sorted finite trigger timestamps within ``[start_sec, end_sec]``."""
    src = {"beats": beats, "bars": bars, "sections": section_starts, "clips": clip_starts}
    if spec.timestamps:
        raw = list(spec.timestamps)
    elif spec.trigger in src:
        raw = [float(x) for x in src[spec.trigger]]
    else:
        step_s, cur_t, raw = max(0.05, float(spec.interval_seconds)), float(start_sec), []
        while cur_t <= float(end_sec) + 1e-6 and len(raw) < _MAX_TRIG:
            raw.append(round(cur_t, 4))
            cur_t += step_s
    lo_t, hi_t = float(start_sec) - 1e-4, float(end_sec) + 1e-4
    deduped: list[float] = []
    for t in sorted(x for x in raw if math.isfinite(x) and lo_t <= x <= hi_t):
        if not deduped or t - deduped[-1] > 1e-4:
            deduped.append(t)
        if len(deduped) >= _MAX_TRIG:
            break
    return tuple(deduped[:: spec.every_n] if spec.every_n > 1 else deduped)


def resolve_counter_triggers(
    timeline: Timeline, ov: TimelineOverlay, spec: BeatCounterSpec
) -> tuple[float, ...]:
    """Return sorted finite trigger timestamps from a ``Timeline`` within ``[ov.start, ov.end]``."""
    sec_starts: list[float] = []
    prev = None
    for clip in timeline.clips:
        cur = str(clip.section or "").strip().lower()
        if cur != prev:
            sec_starts.append(float(clip.start))
            prev = cur
    return resolve_counter_triggers_from_lists(
        ov.start,
        ov.end,
        spec,
        beats=timeline.audio.beats,
        bars=timeline.audio.bars,
        section_starts=sec_starts,
        clip_starts=[float(c.start) for c in timeline.clips],
    )


def format_counter_at(
    t_sec: float, ov_start: float, triggers: Sequence[float], spec: BeatCounterSpec
) -> str:
    """Evaluate a beat-/section-locked numeric counter string at ``t_sec`` (O(log N))."""
    hits = bisect_right(triggers, float(t_sec) + 1e-6)
    adv = max(0, hits - (1 if triggers and triggers[0] <= float(ov_start) + 1e-4 else 0))
    val = spec.start_value + adv * spec.step
    if spec.min_value is not None:
        val = max(spec.min_value, val)
    if spec.max_value is not None:
        val = min(spec.max_value, val)
    pad = spec.zero_pad
    num = (f"-{abs(val):0{pad}d}" if val < 0 else f"{val:0{pad}d}") if pad > 0 else str(val)
    return f"{spec.prefix}{num}{spec.suffix}"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    sz = max(10, min(200, int(size)))
    for p in _MONO_FONTS:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, sz)
            except OSError:
                continue
    return ImageFont.load_default()


def _badge_metrics(
    cw: int, ch: int, sample: str, label: str
) -> tuple[int, int, int, int, int, int]:
    sc = max(0.35, min(2.5, ch / 1080.0))
    msz, lsz = max(14, int(round(44 * sc))), max(10, int(round(18 * sc)))
    px, py = max(10, int(round(22 * sc))), max(6, int(round(14 * sc)))
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8), (0, 0, 0, 0)))
    mb = probe.textbbox((0, 0), re.sub(r"[0-9]", "8", sample or "00:00"), font=_font(msz))
    mw, mh, lw, lh = int(mb[2] - mb[0]), int(mb[3] - mb[1]), 0, 0
    if label:
        lb = probe.textbbox((0, 0), label.upper(), font=_font(lsz))
        lw, lh = int(lb[2] - lb[0]), int(lb[3] - lb[1]) + max(4, int(round(6 * sc)))
    bw = max(16, min(cw & ~1, max(mw, lw) + px * 2 + max(8, int(round(12 * sc)))))
    bh = max(16, min(ch & ~1, mh + lh + py * 2 + max(4, int(round(6 * sc)))))
    return bw & ~1, bh & ~1, msz, lsz, px, py


def render_diegetic_badge_rgba(
    canvas_w: int,
    canvas_h: int,
    *,
    text: str,
    label: str = "",
    style: str = "timecode_hud",
    accent_color: str = "#F59E0B",
    opacity: float = 0.92,
    fixed_metrics: tuple[int, int, int, int, int, int] | None = None,
) -> Image.Image:
    """Render a crisp, tabular-aligned RGBA diegetic clock/countdown/counter badge."""
    clean_t = sanitize_overlay_text(text, max_len=64) or "00:00"
    clean_l = sanitize_overlay_text(label, max_len=32).upper()
    bw, bh, msz, lsz, px, py = fixed_metrics or _badge_metrics(canvas_w, canvas_h, clean_t, clean_l)
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    hx = _hex_color(accent_color)
    ar, ag, ab = int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)
    alpha = int(round(max(0.1, min(1.0, opacity)) * 255))
    bg_a, bpx = int(round(alpha * 0.84)), max(2, int(round(bh / 30.0)))
    ac_a, box, fg = (ar, ag, ab, alpha), [0, 0, bw - 1, bh - 1], (248, 250, 252, alpha)
    if style == "led_display":
        draw.rounded_rectangle(box, max(4, bh // 8), (10, 12, 16, bg_a), ac_a, bpx)
        fg = (min(255, ar + 35), min(255, ag + 35), min(255, ab + 35), alpha)
    elif style == "archival_stamp":
        draw.rectangle(box, (18, 17, 15, bg_a), ac_a, bpx)
        fg = (246, 241, 232, alpha)
    elif style == "minimal_mono":
        draw.rounded_rectangle(box, max(3, bh // 10), (8, 10, 14, int(bg_a * 0.65)))
    else:
        draw.rectangle(box, (10, 14, 22, bg_a))
        br = max(6, min(18, bh // 4))
        cs = ((0, 0, 1, 1), (bw - 1, 0, -1, 1), (0, bh - 1, 1, -1), (bw - 1, bh - 1, -1, -1))
        for cx, cy, dx, dy in cs:
            draw.line([(cx, cy), (cx + dx * br, cy)], fill=ac_a, width=bpx)
            draw.line([(cx, cy), (cx, cy + dy * br)], fill=ac_a, width=bpx)
    cur_y = py
    if clean_l:
        lf = _font(lsz)
        lb = draw.textbbox((0, 0), clean_l, font=lf)
        draw.text((px, cur_y - lb[1]), clean_l, font=lf, fill=ac_a)
        cur_y += int(lb[3] - lb[1]) + max(4, py // 2)
    mf = _font(msz)
    mb = draw.textbbox((0, 0), clean_t, font=mf)
    draw.text((px + 1, cur_y - mb[1] + 1), clean_t, font=mf, fill=(0, 0, 0, int(alpha * 0.7)))
    draw.text((px, cur_y - mb[1]), clean_t, font=mf, fill=fg)
    return img


def _copy_if_needed(src: Path, dst: Path) -> Path:
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return dst


def _validate_and_probe(
    input_video: Path, output_video: Path
) -> tuple[int, int, float, float, bool]:
    if input_video.is_symlink() or not input_video.is_file():
        raise MVDError(f"Input video must be a regular file (not a symlink): {input_video}")
    if output_video.is_symlink():
        raise ConfigError(f"Output video must not be a symlink: {output_video}")
    info = media.probe(input_video)
    if not info.width or not info.height:
        raise MVDError(f"No video stream found in {input_video.name}.")
    return (
        max(16, min(_MAX_DIM, int(info.width))),
        max(16, min(_MAX_DIM, int(info.height))),
        float(info.fps or 24.0),
        max(0.0, min(_MAX_DUR, float(info.duration))),
        bool(info.has_audio),
    )


def _ff_err(raw: bytes | str | None) -> str:
    return (raw.decode("utf-8", "replace") if isinstance(raw, bytes) else (raw or ""))[-300:]


def _composite_encode(
    inputs: Sequence[str], graph: Sequence[str], output_video: Path, *, has_audio: bool, tag: str
) -> None:
    output_video.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_video.with_name(
        f".{tag}_{os.getpid()}_{id(output_video):x}{output_video.suffix or '.mp4'}"
    )
    audio = ("-map", "0:a:0?", "-c:a", "copy") if has_audio else ("-an",)
    cmd = [media.require_tool("ffmpeg"), "-y", "-v", "error", *inputs]
    cmd += ["-filter_complex", ";".join(graph), "-map", "[vout]", *audio, *_H264]
    cmd += ["-movflags", "+faststart", _safe_path(tmp)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=_TIMEOUT, check=False)
        if proc.returncode != 0 or not tmp.is_file():
            raise MVDError(f"FFmpeg {tag} composite failed: {_ff_err(proc.stderr)}")
        os.replace(tmp, output_video)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def encode_diegetic_badge_mov(
    out_mov: Path,
    *,
    width: int,
    height: int,
    ov_fps: float,
    texts: Sequence[str],
    chrome: BadgeChrome,
) -> tuple[int, int]:
    """Encode a compact ``qtrle`` alpha badge stream; returns ``(px, py)``."""
    if not texts:
        raise ConfigError("encode_diegetic_badge_mov requires at least one text frame.")
    metrics = _badge_metrics(width, height, max(texts, key=len), chrome.label)
    bw, bh = metrics[0], metrics[1]
    mx, my = max(8, int(round(width * 0.04))), max(8, int(round(height * 0.05)))
    anchors = {
        "upper_left": (mx, my),
        "upper_right": (width - bw - mx, my),
        "lower_left": (mx, height - bh - my),
        "lower_right": (width - bw - mx, height - bh - my),
        "lower_third": ((width - bw) // 2, height - bh - max(my, int(round(height * 0.09)))),
    }
    px, py = anchors.get(chrome.position, ((width - bw) // 2, (height - bh) // 2))
    px, py = max(0, min(width - bw, px)), max(0, min(height - bh, py))
    cmd = [media.require_tool("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba"]
    cmd += ["-s", f"{bw}x{bh}", "-r", f"{ov_fps:.3f}", "-i", "pipe:0"]
    cmd += ["-c:v", "qtrle", "-pix_fmt", "argb", _safe_path(out_mov)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=-1)
    cache: dict[str, bytes] = {}
    bkw: dict[str, Any] = {
        "label": chrome.label,
        "style": chrome.style,
        "accent_color": chrome.accent_color,
        "opacity": chrome.opacity,
        "fixed_metrics": metrics,
    }
    assert proc.stdin is not None
    try:
        for txt in texts:
            if txt not in cache:
                img = render_diegetic_badge_rgba(width, height, text=txt, **bkw)
                cache[txt] = img.tobytes()
                img.close()
            proc.stdin.write(cache[txt])
        proc.stdin.close()
        err = _ff_err(proc.stderr.read() if proc.stderr else b"")
        rc = proc.wait(timeout=_TIMEOUT)
    except Exception:
        proc.kill()
        proc.wait(timeout=10)
        raise
    finally:
        if proc.stderr is not None:
            proc.stderr.close()
    if rc != 0 or not out_mov.is_file():
        raise MVDError(f"FFmpeg overlay stream encoding failed (rc={rc}): {err}")
    return px, py


def _overlay_eval(
    ov: TimelineOverlay, tl: Timeline, src_fps: float, ov_fps: float | None
) -> tuple[float, BadgeChrome, Callable[[float], str]]:
    if ov.kind == "clock":
        sc = parse_clock_spec(ov, tl)
        return (
            ov_fps or (8.0 if sc.show_seconds else 4.0),
            sc.chrome,
            lambda t: format_story_clock_at(t, float(ov.start), float(ov.end), sc),
        )
    if ov.kind == "countdown":
        sd = parse_countdown_spec(ov)
        return (
            ov_fps or (10.0 if sd.show_tenths else 6.0),
            sd.chrome,
            lambda t: format_countdown_at(t, sd),
        )
    sk = parse_counter_spec(ov)
    trigs = resolve_counter_triggers(tl, ov, sk)
    return (
        ov_fps or min(_MAX_OV_FPS, max(4.0, min(src_fps, 12.0))),
        sk.chrome,
        lambda t: format_counter_at(t, float(ov.start), trigs, sk),
    )


def _clamp_pos_fps(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    fv = float(raw)
    return max(1.0, min(_MAX_OV_FPS, fv)) if math.isfinite(fv) and fv > 0.0 else None


def apply_timeline_framing_overlays(
    input_video: Path, output_video: Path, timeline: Timeline, *, overlay_fps: float | None = None
) -> Path:
    """Composite declarative clock/countdown/counter overlays from ``timeline`` onto a video."""
    w, h, src_fps, duration, has_audio = _validate_and_probe(input_video, output_video)
    diegetic = [ov for ov in timeline.overlays if ov.kind in DIEGETIC_OVERLAY_KINDS][:_MAX_OV]
    if not diegetic or duration <= 0.01:
        return _copy_if_needed(input_video, output_video)
    safe_fps = _clamp_pos_fps(overlay_fps)
    with tempfile.TemporaryDirectory(prefix="mvd_framing_") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        inputs = [*_FILE_IN, _safe_path(input_video)]
        graph: list[str] = []
        cur, idx_in = "0:v", 1
        for idx, ov in enumerate(diegetic):
            st = max(0.0, min(duration, float(ov.start)))
            en = max(0.0, min(duration, float(ov.end)))
            if en - st < 0.04:
                continue
            ov_fps, ch, ev = _overlay_eval(ov, timeline, src_fps, safe_fps)
            if (en - st) * ov_fps > _MAX_OV_FRAMES:
                ov_fps = max(1.0, _MAX_OV_FRAMES / (en - st))
            n_f = max(1, min(_MAX_OV_FRAMES, int(math.ceil((en - st) * ov_fps))))
            mov = tmp_dir / f"ov_{idx:02d}.mov"
            texts = [ev(st + i / ov_fps) for i in range(n_f)]
            px, py = encode_diegetic_badge_mov(
                mov, width=w, height=h, ov_fps=ov_fps, texts=texts, chrome=ch
            )
            inputs.extend([*_FILE_IN, _safe_path(mov)])
            sh, nxt = f"os_{idx}", f"v_{idx}"
            graph.append(f"[{idx_in}:v]format=rgba,setpts=PTS+{st:.3f}/TB[{sh}]")
            en_expr = f"between(t,{st:.3f},{en:.3f})"
            graph.append(
                f"[{cur}][{sh}]overlay={px}:{py}:eof_action=repeat:enable='{en_expr}'[{nxt}]"
            )
            cur, idx_in = nxt, idx_in + 1
        if not graph:
            return _copy_if_needed(input_video, output_video)
        graph.append(f"[{cur}]format=yuv420p[vout]")
        _composite_encode(inputs, graph, output_video, has_audio=has_audio, tag="framing_ov")
    return output_video


def _resize_rgb(frame: np.ndarray, w: int, h: int) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    if arr.shape[0] == h and arr.shape[1] == w:
        return arr
    return np.asarray(
        Image.fromarray(arr, "RGB").resize((w, h), Image.Resampling.LANCZOS), np.uint8
    )


def _ease(t: float) -> float:
    return 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, float(t)))))


def _u8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def render_device_transition_frames(
    outgoing_frames: np.ndarray,
    incoming_frames: np.ndarray,
    *,
    kind: str,
    fps: float = 24.0,
    intensity: float = 0.85,
    params: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Render a deterministic device-driven cut transition from ``outgoing`` to ``incoming``."""
    if kind not in PROGRAMMATIC_TRANSITION_KINDS:
        raise ConfigError(f"Unsupported programmatic transition kind {kind!r}.")
    src, inc = np.asarray(outgoing_frames), np.asarray(incoming_frames)
    src = src[None, ...] if src.ndim == 3 else src
    inc = inc[None, ...] if inc.ndim == 3 else inc
    n = int(src.shape[0])
    if n == 0:
        return src
    h, w = int(src.shape[1]), int(src.shape[2])
    a = np.stack([_resize_rgb(src[min(i, src.shape[0] - 1)], w, h) for i in range(n)])
    if inc.shape[0] == 0:
        return a
    b = np.stack([_resize_rgb(inc[min(i, inc.shape[0] - 1)], w, h) for i in range(n)])
    out = np.empty((n, h, w, 3), dtype=np.uint8)
    cfg = params if isinstance(params, Mapping) else {}
    inten = max(0.1, min(1.0, float(intensity)))
    if w < 16 or h < 16 or n < 2:
        for i in range(n):
            e = 1.0 if n == 1 else _ease(i / float(n - 1))
            out[i] = _u8((1.0 - e) * a[i].astype(np.float32) + e * b[i].astype(np.float32))
        return out
    cols, rows = _inum(cfg.get("cols"), 4, 2, 8), _inum(cfg.get("rows"), 3, 2, 6)
    xs, ys = np.linspace(0, w, cols + 1, dtype=int), np.linspace(0, h, rows + 1, dtype=int)
    strips = _inum(cfg.get("strips"), 12, 4, 32)
    edges = np.linspace(0, h, strips + 1, dtype=int)
    gap = max(4, int(round(h * 0.028 * inten)))
    bmax = max(2, int(round(min(w, h) * 0.025 * inten)))
    snap = max(1, n // 2)
    beats = cfg.get("beat_times")
    st_s, en_s = (
        _num(cfg.get("start_sec"), 0.0, 0.0, _MAX_DUR),
        _num(cfg.get("end_sec"), 0.0, 0.0, _MAX_DUR),
    )
    dur_s = max(0.0, en_s - st_s)
    if isinstance(beats, Sequence) and not isinstance(beats, (str, bytes)) and dur_s > 0.05:
        cands = [
            fv
            for bt in beats
            if (fv := _finite_nonneg(bt)) is not None
            and st_s + 0.2 * dur_s <= fv <= st_s + 0.8 * dur_s
        ]
        if cands:
            best = min(cands, key=lambda bt: abs(bt - (st_s + dur_s * 0.5)))
            snap = max(1, min(n - 2, int(round((best - st_s) * max(float(fps), 1.0)))))
    for i in range(n):
        prog = i / float(n - 1)
        if i == n - 1:
            out[i] = b[i]
            continue
        if kind == "grid_tile_flip":
            canvas, md = np.full((h, w, 3), 12, dtype=np.uint8), max(1, cols + rows - 2)
            for r in range(rows):
                y0, y1 = int(ys[r]), int(ys[r + 1])
                for c in range(cols):
                    x0, x1 = int(xs[c]), int(xs[c + 1])
                    tw = x1 - x0
                    if tw <= 0 or y1 <= y0:
                        continue
                    e = _ease((prog - ((r + c) / float(md)) * 0.45) / 0.55)
                    tile = a[i, y0:y1, x0:x1] if e < 0.5 else b[i, y0:y1, x0:x1]
                    sx = max(0.04, abs(math.cos(math.pi * e)))
                    vw = max(1, min(tw, int(round(tw * sx))))
                    if vw < tw:
                        idx_x = np.linspace(0, tw - 1, vw).round().astype(int)
                        pl = (tw - vw) // 2
                        shaded = tile[:, idx_x].astype(np.float32) * (0.55 + 0.45 * sx)
                        canvas[y0:y1, x0 + pl : x0 + pl + vw] = _u8(shaded)
                    else:
                        canvas[y0:y1, x0:x1] = tile
            out[i] = canvas
        elif kind == "phone_swipe_up":
            e, ix = _ease(prog), int(round(bmax * math.sin(math.pi * prog)))
            cw, sh = max(8, w - ix * 2), int(round(e * (h + gap)))
            canvas = np.full((h, w, 3), 10, dtype=np.uint8)
            fa = _resize_rgb(a[i], cw, h) if ix else a[i]
            fb = _resize_rgb(b[i], cw, h) if ix else b[i]
            if h - sh > 0:
                canvas[0 : h - sh, ix : ix + cw] = fa[sh:h, :]
            bs = h + gap - sh
            if bs < h:
                dy0, sy0 = max(0, bs), max(0, -bs)
                sp = min(h - dy0, h - sy0)
                if sp > 0:
                    canvas[dy0 : dy0 + sp, ix : ix + cw] = fb[sy0 : sy0 + sp, :]
            pa = (1.0 - e) * 0.55 * inten
            if pa > 0.05:
                pw, ph = max(12, cw // 5), max(2, h // 110)
                px0, py0 = (w - pw) // 2, max(0, h - ph - max(4, h // 38))
                reg = canvas[py0 : py0 + ph, px0 : px0 + pw].astype(np.float32)
                canvas[py0 : py0 + ph, px0 : px0 + pw] = _u8(reg * (1.0 - pa) + 235.0 * pa)
            out[i] = canvas
        elif kind == "crt_channel_snap":
            ff = (a[i] if i < snap else b[i]).astype(np.float32)
            burst = max(0.0, 1.0 - abs(i - snap) / max(1.0, n * 0.35)) * inten
            if burst > 0.02:
                rng = np.random.default_rng(1337 + i * 31)
                sh = int(round(math.sin(i * 2.7 + 0.4) * w * 0.08 * burst))
                if sh:
                    ff = np.roll(ff, sh, axis=1)
                ch = max(1, int(round(w * 0.012 * burst)))
                ff[:, :, 0] = np.roll(ff[:, :, 0], ch, axis=1)
                ff[:, :, 2] = np.roll(ff[:, :, 2], -ch, axis=1)
                snow = min(0.65, burst * 0.55)
                noise = rng.integers(0, 256, (h, w, 1), dtype=np.uint8).astype(np.float32)
                ff = ff * (1.0 - snow) + noise * snow
                ff[1::2, :, :] *= 1.0 - 0.32 * burst
            out[i] = _u8(ff)
        else:
            canvas = a[i].copy()
            for s in range(strips):
                y0, y1 = int(edges[s]), int(edges[s + 1])
                if y1 <= y0:
                    continue
                rw = int(round(_ease((prog - (s / float(max(1, strips - 1))) * 0.45) / 0.55) * w))
                if rw <= 0:
                    continue
                if s % 2 == 0:
                    canvas[y0:y1, 0:rw], ex = b[i, y0:y1, 0:rw], min(w - 1, rw)
                else:
                    canvas[y0:y1, w - rw : w], ex = b[i, y0:y1, w - rw : w], max(0, w - rw)
                if 0 < rw < w:
                    gl = 0.45 * inten
                    col = canvas[y0:y1, ex : min(w, ex + 2)].astype(np.float32)
                    canvas[y0:y1, ex : min(w, ex + 2)] = _u8(col * (1.0 - gl) + 245.0 * gl)
            out[i] = canvas
    return out


def _cut_frame_index(cut_sec: float, window_start: float, fps: float, frame_count: int) -> int:
    """Index of the first incoming frame in a decoded window, from the real cut time.

    The window is centred on the cut only when it was not clamped (by t=0 or a previous
    transition), so the split must come from ``cut_sec``, not ``frame_count // 2``.
    """
    idx = int(round((cut_sec - window_start) * fps))
    return max(1, min(frame_count - 1, idx))


def apply_timeline_device_transitions(
    input_video: Path, output_video: Path, timeline: Timeline
) -> Path:
    """Apply declarative device-driven transitions at clip boundaries from ``timeline.clips``."""
    w, h, src_fps, duration, has_audio = _validate_and_probe(input_video, output_video)
    specs = []
    for clip in timeline.clips[1:]:
        tr = clip.transition_in
        if tr is None or tr.kind not in PROGRAMMATIC_TRANSITION_KINDS:
            continue
        dur = max(0.12, min(4.0, float(tr.duration_seconds) or 0.5))
        st = max(0.0, float(clip.start) - dur * 0.5)
        inten = _num((tr.params or {}).get("intensity"), 0.85, 0.1, 1.0)
        specs.append((st, st + dur, tr.kind, inten, tr.params or {}, float(clip.start)))
        if len(specs) >= _MAX_TR:
            break
    if not specs or duration <= 0.05:
        return _copy_if_needed(input_video, output_video)
    fw, fh = min(w, _MAX_TR_DIM) & ~1, min(h, _MAX_TR_DIM) & ~1
    ffps, ffmpeg = max(12.0, min(30.0, src_fps)), media.require_tool("ffmpeg")
    with tempfile.TemporaryDirectory(prefix="mvd_devtr_") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        inputs = [*_FILE_IN, _safe_path(input_video)]
        graph: list[str] = []
        cur, idx_in, prev_en = "0:v", 1, 0.0
        for idx, (rst, ren, kind, inten, params, cut) in enumerate(
            sorted(specs, key=lambda x: x[0])
        ):
            st, en = max(prev_en, min(duration - 0.08, rst)), min(duration, ren)
            if en - st < 0.08 or not st < cut < en:
                continue
            prev_en, sdur = en, en - st
            mf = min(_MAX_TR_FRAMES, max(2, int(round(sdur * ffps))))
            dec_cmd = [ffmpeg, "-v", "error", "-protocol_whitelist", "file"]
            dec_cmd += ["-ss", f"{st:.3f}", "-t", f"{sdur:.3f}", "-i", _safe_path(input_video)]
            dec_cmd += ["-vf", f"fps={ffps:.3f},scale={fw}:{fh}:flags=lanczos"]
            dec_cmd += ["-frames:v", str(mf), *_RAW_RGB, "pipe:1"]
            dec = subprocess.run(dec_cmd, capture_output=True, timeout=_TIMEOUT, check=False)
            if dec.returncode != 0:
                raise MVDError(f"Could not decode transition: {_ff_err(dec.stderr)}")
            fb = fw * fh * 3
            cnt = len(dec.stdout) // fb
            if cnt < 2:
                continue
            seg = np.frombuffer(dec.stdout[: cnt * fb], dtype=np.uint8).reshape((cnt, fh, fw, 3))
            mid = _cut_frame_index(cut, st, ffps, cnt)
            out_a = np.concatenate([seg[:mid], np.repeat(seg[mid - 1 : mid], cnt - mid, axis=0)])
            inc_b = np.concatenate([np.repeat(seg[mid : mid + 1], mid, axis=0), seg[mid:]])
            tr_p = {**params, "start_sec": st, "end_sec": en}
            if timeline.audio.beats and "beat_times" not in tr_p:
                tr_p["beat_times"] = list(timeline.audio.beats)
            ren_f = render_device_transition_frames(
                out_a, inc_b, kind=kind, fps=ffps, intensity=inten, params=tr_p
            )
            cpath = tmp_dir / f"tr_{idx:02d}.mp4"
            enc_cmd = [ffmpeg, "-y", "-v", "error", *_RAW_RGB, "-s", f"{fw}x{fh}"]
            enc_cmd += ["-r", f"{ffps:.3f}", "-i", "pipe:0", *_H264_FAST, _safe_path(cpath)]
            raw_b = np.ascontiguousarray(ren_f, dtype=np.uint8).tobytes()
            enc = subprocess.run(enc_cmd, input=raw_b, capture_output=True, timeout=_TIMEOUT)
            if enc.returncode != 0 or not cpath.is_file():
                raise MVDError(f"Could not encode transition: {_ff_err(enc.stderr)}")
            inputs.extend([*_FILE_IN, _safe_path(cpath)])
            sc = f",scale={w}:{h}:flags=lanczos" if (fw != w or fh != h) else ""
            sh, nxt = f"ts_{idx}", f"tv_{idx}"
            graph.append(f"[{idx_in}:v]setpts=PTS+{st:.3f}/TB{sc}[{sh}]")
            en_expr = f"between(t,{st:.3f},{en:.3f})"
            graph.append(f"[{cur}][{sh}]overlay=0:0:eof_action=pass:enable='{en_expr}'[{nxt}]")
            cur, idx_in = nxt, idx_in + 1
        if not graph:
            return _copy_if_needed(input_video, output_video)
        graph.append(f"[{cur}]format=yuv420p[vout]")
        _composite_encode(inputs, graph, output_video, has_audio=has_audio, tag="dev_tr")
    return output_video


def framing_overlays_hook(ctx: PostAssembleContext) -> Path | None:
    """Built-in ``mvd post`` hook rendering declarative clock/countdown/counter overlays."""
    raw = ctx.options.get("overlay_fps") if isinstance(ctx.options, Mapping) else None
    apply_timeline_framing_overlays(
        ctx.input_video, ctx.output_video, ctx.timeline, overlay_fps=_clamp_pos_fps(raw)
    )
    return None


def device_transitions_hook(ctx: PostAssembleContext) -> Path | None:
    """Built-in ``mvd post`` hook rendering declarative device-driven clip transitions."""
    apply_timeline_device_transitions(ctx.input_video, ctx.output_video, ctx.timeline)
    return None
