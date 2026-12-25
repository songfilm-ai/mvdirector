# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Duplicate-clip guard: find generated clips from different shots that look the same.

A difference hash (dHash) of each clip's middle frame is compared pairwise. Two clips from
different shots whose hashes differ in at most ``max_hamming`` of 64 bits are reported as likely
duplicates (the same take used twice, or two generations that collapsed onto one image). The guard
is advisory: it never blocks assembly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

DEFAULT_MAX_HAMMING = 6


@dataclass(frozen=True)
class ClipFingerprint:
    """One clip's middle-frame hash with the keys that exempt a pair from comparison."""

    shot_id: str
    dhash: int
    source_shot_id: str | None = None
    coverage_group: str | None = None


@dataclass(frozen=True)
class DuplicateClipPair:
    shot_a: str
    shot_b: str
    distance: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def dhash(frame: np.ndarray) -> int:
    """64-bit difference hash of an RGB or grayscale frame (9x8 grayscale, row gradients)."""
    arr = np.asarray(frame)
    if arr.ndim == 3:
        arr = arr[..., :3]
        image = Image.fromarray(arr.astype(np.uint8), mode="RGB").convert("L")
    elif arr.ndim == 2:
        image = Image.fromarray(arr.astype(np.uint8), mode="L")
    else:
        raise ValueError(f"expected a 2-D or 3-D frame, got shape {arr.shape}")
    small = np.asarray(image.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


# Grayscale std (0-255) below which a frame is too flat to fingerprint: fades, black or white
# cards and blown-out frames all hash to near-identical values without being the same clip.
MIN_DETAIL_STD = 4.0


def has_hashable_detail(frame: np.ndarray, *, min_std: float = MIN_DETAIL_STD) -> bool:
    """True when ``frame`` has enough tonal variation for its dHash to identify it."""
    arr = np.asarray(frame, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=2)
    if arr.ndim != 2 or arr.size == 0:
        return False
    step = max(1, min(arr.shape) // 64)
    return float(arr[::step, ::step].std()) >= min_std


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _identity(fp: ClipFingerprint) -> str:
    return fp.source_shot_id or fp.shot_id


def find_duplicate_clips(
    fingerprints: Sequence[ClipFingerprint], *, max_hamming: int = DEFAULT_MAX_HAMMING
) -> list[DuplicateClipPair]:
    """Pairs of clips from different shots whose middle frames hash within ``max_hamming``.

    Pairs from the same source shot (intercut sub-clips, deliberate reuse) or the same
    ``coverage_group`` (multi-take coverage of one moment) are skipped. Results are sorted by
    distance, then timeline order.
    """
    limit = max(0, int(max_hamming))
    pairs: list[tuple[int, int, int, DuplicateClipPair]] = []
    for i, first in enumerate(fingerprints):
        for j in range(i + 1, len(fingerprints)):
            second = fingerprints[j]
            if _identity(first) == _identity(second):
                continue
            if first.coverage_group and first.coverage_group == second.coverage_group:
                continue
            distance = hamming(first.dhash, second.dhash)
            if distance <= limit:
                pairs.append(
                    (
                        distance,
                        i,
                        j,
                        DuplicateClipPair(
                            shot_a=_identity(first), shot_b=_identity(second), distance=distance
                        ),
                    )
                )
    pairs.sort(key=lambda item: (item[0], item[1], item[2]))
    seen: set[tuple[str, str]] = set()
    result: list[DuplicateClipPair] = []
    for _, _, _, pair in pairs:
        key = (pair.shot_a, pair.shot_b)
        if key in seen:
            continue
        seen.add(key)
        result.append(pair)
    return result
