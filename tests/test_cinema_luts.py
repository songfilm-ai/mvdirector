# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""QA & regression tests for the 6 Cinema LUT presets and FFmpeg filter safety."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from mvdirector import media
from mvdirector.assemble import ClipPlan, clip_command, color_grade_filter
from mvdirector.config import VideoConfig

CINEMA_LUTS = ("kodak_2383", "teal_amber", "neon_noir", "warm_35mm", "bleach_bypass")
LEGACY_GRADES = ("portra_dusk", "cinestill_night", "faded_pastel", "neutral_film")


def test_all_cinema_luts_produce_distinct_gbrp_filters() -> None:
    chains = [color_grade_filter(grade) for grade in CINEMA_LUTS]
    assert all(
        c is not None
        and "format=gbrp" in c
        and f"scale={media.SDR_BT709_SCALE_OPTS},format=yuv420p" in c
        and c.endswith("format=yuv420p")
        for c in chains
    )
    assert len(set(chains)) == len(CINEMA_LUTS)


def test_legacy_grades_remain_valid_and_none_returns_none() -> None:
    assert color_grade_filter("none") is None
    for grade in LEGACY_GRADES:
        vf = color_grade_filter(grade)
        assert vf is not None and "format=gbrp" in vf


@pytest.mark.parametrize(
    "hostile_grade",
    [
        "",
        "kodak_2383,drawtext=text=pwned",
        "portra_dusk;rm -rf /",
        "../etc/passwd",
        "none\nnoise=alls=99",
    ],
)
def test_hostile_color_grade_strings_rejected_by_filter_and_config(hostile_grade: str) -> None:
    assert color_grade_filter(hostile_grade) is None
    with pytest.raises(ValidationError):
        VideoConfig(color_grade=hostile_grade)  # type: ignore[arg-type]


def test_film_grain_bounds_and_non_finite_handling() -> None:
    assert color_grade_filter("none", film_grain=0.0) is None
    assert color_grade_filter("none", film_grain=-5.0) is None
    assert color_grade_filter("none", film_grain=math.nan) is None
    clamped = color_grade_filter("kodak_2383", film_grain=999.0)
    assert clamped is not None and clamped.endswith("noise=alls=25.00:allf=t+u")
    inf_clamped = color_grade_filter("kodak_2383", film_grain=math.inf)
    assert inf_clamped is not None and inf_clamped.endswith("noise=alls=25.00:allf=t+u")


@pytest.mark.parametrize("encoder", ["libx264", "h264_nvenc", "h264_videotoolbox"])
def test_encode_args_for_always_includes_bt709_sdr_color_tags(encoder: str) -> None:
    args = media.encode_args_for(encoder)
    for flag, val in (
        ("-color_range", "tv"),
        ("-colorspace", "bt709"),
        ("-color_primaries", "bt709"),
        ("-color_trc", "bt709"),
    ):
        assert flag in args
        assert args[args.index(flag) + 1] == val


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe required",
)
@pytest.mark.parametrize("grade", ["none", "kodak_2383"])
def test_clip_command_writes_explicit_bt709_metadata_on_real_encode(
    tmp_path: Path, grade: str
) -> None:
    src = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x72:rate=24:duration=0.25",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ],
        check=True,
    )
    out = tmp_path / f"out_{grade}.mp4"
    plan = ClipPlan(shot_id="s001", frames=4, source=src, is_video=True, head_handle=0.0)
    cmd = clip_command(
        plan,
        out,
        128,
        72,
        24,
        extra_vf=color_grade_filter(grade),
        encode_args=media.encode_args_for("libx264"),
    )
    media.run(cmd)

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=color_range,color_space,color_primaries,color_transfer",
            "-of",
            "json",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["color_range"] == "tv"
    assert stream["color_space"] == "bt709"
    assert stream["color_primaries"] == "bt709"
    assert stream["color_transfer"] == "bt709"
