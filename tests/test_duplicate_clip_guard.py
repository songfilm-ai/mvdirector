# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Duplicate-clip guard: middle-frame dHash comparison across shots."""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

from mvdirector.assemble import (
    ClipPlan,
    _write_duplicate_clips_sidecar,
    duplicate_clips_sidecar,
    find_duplicate_clip_plans,
)
from mvdirector.config import VideoConfig
from mvdirector.models import Manifest
from mvdirector.qc.dedup import (
    ClipFingerprint,
    DuplicateClipPair,
    dhash,
    find_duplicate_clips,
    hamming,
)
from tests.conftest import needs_ffmpeg


def _gradient(seed: int) -> np.ndarray:
    """Structured (blocky) random scene: real detail that survives box downsampling."""
    rng = np.random.default_rng(seed)
    blocks = (rng.random((9, 16, 3)) * 255).astype(np.uint8)
    return np.kron(blocks, np.ones((8, 8, 1), np.uint8))


def _fp(sid: str, frame: np.ndarray, **kw: object) -> ClipFingerprint:
    h = dhash(frame)
    return ClipFingerprint(sid, (h, h, h), **kw)  # type: ignore[arg-type]


def test_dhash_is_stable_and_tolerates_small_noise() -> None:
    frame = _gradient(1)
    noisy = np.clip(frame.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    assert dhash(frame) == dhash(frame)
    assert hamming(dhash(frame), dhash(noisy)) <= 6
    assert hamming(dhash(frame), dhash(_gradient(2))) > 12
    assert 0 <= dhash(frame[..., 0]) < 2**128


def test_find_duplicates_skips_same_source_and_coverage_group() -> None:
    a, b = _gradient(1), _gradient(2)
    fps = [
        _fp("s001", a),
        _fp("s002", b),
        _fp("s003", a),
        _fp("s001_i1", a, source_shot_id="s001"),
        _fp("s004", b, coverage_group="g1"),
        _fp("s005", b, coverage_group="g1"),
    ]
    pairs = find_duplicate_clips(fps)
    keys = {(p.shot_a, p.shot_b) for p in pairs}
    assert ("s001", "s003") in keys
    assert ("s004", "s005") not in keys
    assert ("s002", "s004") in keys
    assert all(p.shot_a != p.shot_b for p in pairs)
    assert len(keys) == len(pairs)


def test_sidecar_written_and_cleared(tmp_path: Path) -> None:
    out = tmp_path / "final.mp4"
    _write_duplicate_clips_sidecar(out, [DuplicateClipPair("s001", "s003", 2)])
    sidecar = duplicate_clips_sidecar(out)
    assert json.loads(sidecar.read_text())["duplicates"] == [
        {"shot_a": "s001", "shot_b": "s003", "distance": 2}
    ]
    _write_duplicate_clips_sidecar(out, [])
    assert not sidecar.exists()


def test_config_defaults() -> None:
    cfg = VideoConfig()
    assert cfg.duplicate_clip_guard is True
    assert cfg.duplicate_clip_max_hamming == 12
    import pydantic
    import pytest

    with pytest.raises(pydantic.ValidationError):
        VideoConfig(duplicate_clip_max_hamming=True)


def _clip(path: Path, source: str) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"{source}=s=128x72:d=1:r=24",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


@needs_ffmpeg
def test_find_duplicate_clip_plans_on_real_clips(tmp_path: Path) -> None:
    same = _clip(tmp_path / "a.mp4", "testsrc")
    copy = _clip(tmp_path / "b.mp4", "testsrc")
    other = _clip(tmp_path / "c.mp4", "rgbtestsrc")
    plans = [
        ClipPlan("s001", 24, same, True, 0.0),
        ClipPlan("s002", 24, other, True, 0.0),
        ClipPlan("s003", 24, copy, True, 0.0),
        ClipPlan("s004", 24, copy, True, 0.0, is_live_action=True),
        ClipPlan("s005", 24, tmp_path / "still.png", False, 0.0),
    ]
    manifest = Manifest(title="t", duration=5.0, fps=24)
    pairs = find_duplicate_clip_plans(plans, manifest, Fraction(24), tmp_path)
    assert [(p.shot_a, p.shot_b) for p in pairs] == [("s001", "s003")]


def test_flat_frames_are_not_fingerprinted() -> None:
    import numpy as np

    from mvdirector.qc import dedup

    black = np.zeros((720, 1280, 3), np.uint8)
    near_black = np.full((720, 1280, 3), 3, np.uint8)
    # Two flat cards hash identically, so they must never be compared as "duplicates".
    assert dedup.hamming(dedup.dhash(black), dedup.dhash(near_black)) == 0
    assert not dedup.has_hashable_detail(black)
    assert not dedup.has_hashable_detail(near_black)
    assert dedup.has_hashable_detail(_gradient(0))


def _vertical(top: int, bottom: int) -> np.ndarray:
    col = np.linspace(top, bottom, 72).astype(np.uint8)
    return np.repeat(col[:, None, None], 128, axis=1).repeat(3, axis=2)


def test_vertical_gradients_do_not_collide() -> None:
    # Sky-over-floor vs floor-over-sky: horizontal-only dHash gave both a 0 hash.
    down, up = _vertical(230, 20), _vertical(20, 230)
    assert hamming(dhash(down), dhash(up)) > 12


def test_grainy_black_card_is_flat() -> None:
    from mvdirector.qc import dedup

    rng = np.random.default_rng(1)
    grain = np.clip(16 + rng.normal(0, 6, (720, 1280, 3)), 0, 255).astype(np.uint8)
    assert not dedup.has_hashable_detail(grain)


def test_flat_samples_are_skipped_and_flat_vs_detail_is_a_mismatch() -> None:
    from mvdirector.qc.dedup import HASH_BITS, clip_distance

    h1, h2 = dhash(_gradient(1)), dhash(_gradient(2))
    # Both fade to black at one point: that point is ignored, the other two decide.
    assert clip_distance((h1, None, h1), (h1, None, h1)) == 0
    # One clip dips dark where the other is detailed: not the same clip.
    assert clip_distance((h1, None, h1), (h1, h1, h1)) == HASH_BITS
    # Too few informative points to judge.
    assert clip_distance((h1, None, None), (h1, None, None)) is None
    assert clip_distance((h1, h1, h1), (h2, h2, h2)) > 12


def test_intercut_pairs_are_reported_once() -> None:
    a, b = _gradient(1), _gradient(1)
    fps = [_fp("s001", a), _fp("s002", b), _fp("s001_i1", a, source_shot_id="s001")]
    fps.append(_fp("s002_i1", b, source_shot_id="s002"))
    pairs = find_duplicate_clips(fps)
    assert [(p.shot_a, p.shot_b) for p in pairs] == [("s001", "s002")]
