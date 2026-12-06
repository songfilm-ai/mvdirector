# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Rational frame-rate and cinema timebase utilities (e.g., 23.976 = 24000/1001).

Provides exact ``Fraction``-based frame indexing, FFmpeg filter/container expressions, and
NTSC/cinema validation so AI clips cut cleanly into 23.976fps camera timelines with zero
A/V sync drift across multi-minute songs.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

_RATIONAL_RE = re.compile(r"^([1-9][0-9]{0,6})/([1-9][0-9]{0,5})\Z")
_DECIMAL_PRESET_MAP: dict[str, str] = {
    "23.976": "24000/1001",
    "23.98": "24000/1001",
    "24000/1001": "24000/1001",
    "29.97": "30000/1001",
    "30000/1001": "30000/1001",
    "59.94": "60000/1001",
    "60000/1001": "60000/1001",
}
_NTSC_RATIONAL_NUMERATORS: frozenset[int] = frozenset({24000, 30000, 60000})


def parse_fps_rational(raw: str | None) -> Fraction | None:
    """Validate and parse an optional rational frame-rate string into a positive ``Fraction``.

    Accepts canonical ratios such as ``"24000/1001"`` and common decimal aliases
    (``"23.976"``, ``"29.97"``, ``"59.94"``). Returns ``None`` for ``None``/blank strings
    or ``"integer"``/``"none"``.
    """
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"fps_rational must be a string or null, got {type(raw).__name__}.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError("fps_rational must not contain control characters.")
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in {"integer", "none"}:
        return None
    if cleaned in _DECIMAL_PRESET_MAP:
        num_s, den_s = _DECIMAL_PRESET_MAP[cleaned].split("/", 1)
        return Fraction(int(num_s), int(den_s))

    match = _RATIONAL_RE.match(cleaned)
    if match is None:
        raise ValueError(
            f"Invalid fps_rational {raw!r}; expected 'NUM/DEN' (e.g. '24000/1001') "
            "or a cinema preset ('23.976', '29.97', '59.94')."
        )
    num = int(match.group(1))
    den = int(match.group(2))
    frac = Fraction(num, den)
    if frac < Fraction(1, 1) or frac > Fraction(1000, 1):
        raise ValueError(f"fps_rational {raw!r} must resolve to between 1 and 1000 fps.")
    return frac


def normalize_fps_rational(raw: str | None) -> str | None:
    """Validate and canonicalize an optional rational frame-rate string.

    Accepts canonical ratios such as ``"24000/1001"`` and common decimal aliases
    (``"23.976"``, ``"29.97"``, ``"59.94"``). Returns ``None`` for ``None``/blank strings
    or exact integer ratios (where integer ``fps`` already represents the exact rate).
    """
    frac = parse_fps_rational(raw)
    if frac is None or frac.denominator == 1:
        return None
    return f"{frac.numerator}/{frac.denominator}"


def resolve_frame_rate(fps: int, fps_rational: str | None = None) -> Fraction:
    """Return the exact rational frame rate for a project or manifest."""
    if isinstance(fps, bool) or not isinstance(fps, int) or fps < 1:
        raise ValueError(f"fps must be a positive integer, got {fps!r}.")
    canonical = normalize_fps_rational(fps_rational)
    if canonical is None:
        return Fraction(fps, 1)
    num_s, den_s = canonical.split("/", 1)
    return Fraction(int(num_s), int(den_s))


def as_frame_rate(fps: int | Fraction) -> Fraction:
    """Convert an integer or rational frame rate to a validated positive ``Fraction``."""
    if isinstance(fps, bool):
        raise ValueError("fps must be an int or Fraction, not bool.")
    if isinstance(fps, Fraction):
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}.")
        return fps
    if isinstance(fps, int):
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}.")
        return Fraction(fps, 1)
    raise ValueError(f"Unsupported fps type: {type(fps).__name__}.")


def nominal_fps(rate: int | Fraction) -> int:
    """Return the nominal integer timebase (e.g. ``24`` for ``24000/1001``)."""
    frac = as_frame_rate(rate)
    return max(1, int(round(frac)))


def is_ntsc_timebase(rate: int | Fraction) -> bool:
    """Return True for standard NTSC fractional drop-rate timebases (23.976 / 29.97 / 59.94)."""
    frac = as_frame_rate(rate)
    return frac.denominator == 1001 and frac.numerator in _NTSC_RATIONAL_NUMERATORS


def seconds_to_frames(seconds: float, rate: int | Fraction) -> int:
    """Convert wall-clock ``seconds`` to the nearest exact frame index at ``rate``."""
    if isinstance(seconds, bool) or not math.isfinite(seconds):
        return 0
    frac = as_frame_rate(rate)
    if frac.denominator == 1:
        return round(seconds * frac.numerator)
    return round(Fraction(str(seconds)) * frac)


def ffmpeg_fps_expr(rate: int | Fraction) -> str:
    """Format ``rate`` for FFmpeg ``fps=`` / ``-r`` / ``-framerate`` options."""
    frac = as_frame_rate(rate)
    return f"{frac.numerator}/{frac.denominator}" if frac.denominator != 1 else str(frac.numerator)


def ffmpeg_timebase_expr(rate: int | Fraction) -> str:
    """Format the per-frame timebase ``1 / rate`` for FFmpeg ``settb=``."""
    frac = as_frame_rate(rate)
    return f"{frac.denominator}/{frac.numerator}"


def mp4_video_track_timescale(rate: int | Fraction) -> int | None:
    """Return an exact MP4 track timescale when ``rate`` is fractional, else ``None``."""
    frac = as_frame_rate(rate)
    if frac.denominator == 1:
        return None
    return frac.numerator
