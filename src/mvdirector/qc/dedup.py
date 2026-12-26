# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Duplicate-clip guard: find generated clips from different shots that look the same.

Each clip is sampled at a few interior points. Every frame gets a 128-bit difference hash
(horizontal and vertical gradients, so a vertical sky-to-floor gradient is not a blank hash) on a
box-downsampled copy (so grain and codec noise average out instead of deciding bits). Two clips
from different shots are reported as likely duplicates when, at every sample point where both
frames carry real detail, their hashes differ in at most ``max_hamming`` bits, with at least two
such points compared. Flat frames (fades, black or white cards, blown-out frames) are never
compared; one flat frame against a detailed one counts as a mismatch. The guard is advisory: it
never blocks assembly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
from PIL import Image

HASH_BITS = 128
DEFAULT_MAX_HAMMING = 12
SAMPLE_FRACTIONS: tuple[float, ...] = (0.25, 0.5, 0.75)
MIN_INFORMATIVE_SAMPLES = 2


@dataclass(frozen=True)
class ClipFingerprint:
    """One clip's per-sample hashes (``None`` = flat frame) and its comparison-exemption keys."""

    shot_id: str
    hashes: tuple[int | None, ...] = field(default_factory=tuple)
    source_shot_id: str | None = None
    coverage_group: str | None = None


@dataclass(frozen=True)
class DuplicateClipPair:
    shot_a: str
    shot_b: str
    distance: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _gray(frame: np.ndarray) -> Image.Image:
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.ndim == 3:
        if arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] < 3:
            raise ValueError(f"expected a non-empty 2-D or 3-channel frame, got shape {arr.shape}")
        return Image.fromarray(arr[..., :3].astype(np.uint8), mode="RGB").convert("L")
    if arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"expected a non-empty 2-D or 3-channel frame, got shape {arr.shape}")
        return Image.fromarray(arr.astype(np.uint8), mode="L")
    raise ValueError(f"expected a 2-D or 3-D frame, got shape {arr.shape}")


def dhash(frame: np.ndarray) -> int:
    """128-bit difference hash: 64 horizontal-gradient bits then 64 vertical-gradient bits."""
    image = _gray(frame).resize((32, 32), Image.Resampling.BOX)
    horiz = np.asarray(image.resize((9, 8), Image.Resampling.BOX), dtype=np.int16)
    vert = np.asarray(image.resize((8, 9), Image.Resampling.BOX), dtype=np.int16)
    bits = np.concatenate(
        [(horiz[:, 1:] > horiz[:, :-1]).flatten(), (vert[1:, :] > vert[:-1, :]).flatten()]
    )
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


# On a 16x16 box-downsampled copy (grain averaged out): a frame needs some per-channel spread
# and a real tonal range (robust to outlier pixels) before its hash can identify it.
MIN_CHANNEL_STD = 0.03 * 255
MIN_DYNAMIC_RANGE = 0.08 * 255


def has_hashable_detail(frame: np.ndarray) -> bool:
    """True when ``frame`` has enough structure (not grain) for its hash to identify it."""
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.ndim not in (2, 3) or arr.size == 0 or (arr.ndim == 3 and arr.shape[2] < 3):
        return False
    rgb = np.stack([arr] * 3, axis=-1) if arr.ndim == 2 else arr[..., :3]
    small = np.asarray(
        Image.fromarray(rgb.astype(np.uint8), mode="RGB").resize((16, 16), Image.Resampling.BOX),
        dtype=np.float32,
    )
    if float(small.reshape(-1, 3).std(axis=0).max()) < MIN_CHANNEL_STD:
        return False
    luma = 0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]
    p05, p95 = np.percentile(luma, [5, 95])
    return float(p95 - p05) >= MIN_DYNAMIC_RANGE


def fingerprint_hashes(frames: Sequence[np.ndarray | None]) -> tuple[int | None, ...]:
    """Per-sample hashes, ``None`` where the frame is missing or flat."""
    return tuple(dhash(f) if f is not None and has_hashable_detail(f) else None for f in frames)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def clip_distance(a: Sequence[int | None], b: Sequence[int | None]) -> int | None:
    """Worst per-sample distance over points where both frames carry detail.

    ``None`` when the clips cannot be compared (fewer than ``MIN_INFORMATIVE_SAMPLES`` such
    points); ``HASH_BITS`` when one clip is flat where the other is not.
    """
    if len(a) != len(b):
        return None
    compared = 0
    worst = 0
    for ha, hb in zip(a, b, strict=True):
        if ha is None and hb is None:
            continue
        if ha is None or hb is None:
            return HASH_BITS
        compared += 1
        worst = max(worst, hamming(ha, hb))
    return worst if compared >= MIN_INFORMATIVE_SAMPLES else None


def _identity(fp: ClipFingerprint) -> str:
    return fp.source_shot_id or fp.shot_id


def find_duplicate_clips(
    fingerprints: Sequence[ClipFingerprint], *, max_hamming: int = DEFAULT_MAX_HAMMING
) -> list[DuplicateClipPair]:
    """Pairs of clips from different shots that match within ``max_hamming`` at every sample.

    Pairs from the same source shot (intercut sub-clips, deliberate reuse) or the same
    ``coverage_group`` (multi-take coverage of one moment) are skipped. Each pair is reported
    once in timeline order (an intercut A/B/A/B never yields both A-B and B-A). Results are
    sorted by distance, then timeline order.
    """
    limit = max(0, int(max_hamming))
    order: dict[str, int] = {}
    for fp in fingerprints:
        order.setdefault(_identity(fp), len(order))
    best: dict[tuple[str, str], int] = {}
    for i, first in enumerate(fingerprints):
        for second in fingerprints[i + 1 :]:
            a_id, b_id = _identity(first), _identity(second)
            if a_id == b_id:
                continue
            if first.coverage_group and first.coverage_group == second.coverage_group:
                continue
            distance = clip_distance(first.hashes, second.hashes)
            if distance is None or distance > limit:
                continue
            key = (a_id, b_id) if order[a_id] <= order[b_id] else (b_id, a_id)
            if key not in best or distance < best[key]:
                best[key] = distance
    ranked = sorted(best.items(), key=lambda kv: (kv[1], order[kv[0][0]], order[kv[0][1]]))
    return [DuplicateClipPair(shot_a=a, shot_b=b, distance=d) for (a, b), d in ranked]
