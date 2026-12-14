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
        and media.SDR_BT709_RGB_TO_YUV_FILTER in c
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


_needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe required",
)


def _bars(path: Path, *, matrix: int) -> None:
    """Write lossless 1080p SMPTE bars whose H.264 VUI matrix_coefficients is ``matrix``."""
    raw = path.with_suffix(".raw.mp4")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
            "-i", "smptehdbars=size=1920x1080:rate=24:duration=0.25",
            "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-pix_fmt", "yuv420p",
            str(raw),
        ],
        check=True,
    )  # fmt: skip
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(raw), "-c", "copy",
            "-bsf:v", f"h264_metadata=matrix_coefficients={matrix}",
            str(path),
        ],
        check=True,
    )  # fmt: skip


def _first_frame(path: Path, vf: str) -> bytes:
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-frames:v", "1",
         "-f", "rawvideo", "-"],
        check=True,
        capture_output=True,
    ).stdout  # fmt: skip


@pytest.mark.parametrize(
    ("cs", "expected"),
    [
        (None, "in_color_matrix=bt709:" + media.SDR_BT709_SCALE_OPTS),
        ("unknown", "in_color_matrix=bt709:" + media.SDR_BT709_SCALE_OPTS),
        (" Unspecified ", "in_color_matrix=bt709:" + media.SDR_BT709_SCALE_OPTS),
        ("reserved", "in_color_matrix=bt709:" + media.SDR_BT709_SCALE_OPTS),
        ("bt709", media.SDR_BT709_SCALE_OPTS),
        ("bt470bg", media.SDR_BT709_SCALE_OPTS),
        ("smpte170m", media.SDR_BT709_SCALE_OPTS),
    ],
)
def test_sdr_bt709_scale_opts_reads_untagged_sources_as_bt709(
    cs: str | None, expected: str
) -> None:
    assert media.sdr_bt709_scale_opts(cs) == expected


def test_clip_command_untagged_video_assumes_bt709_but_stills_stay_auto(tmp_path: Path) -> None:
    video = ClipPlan(shot_id="v", frames=4, source=tmp_path / "v.mp4", is_video=True,
                     head_handle=0.0)  # fmt: skip
    still = ClipPlan(shot_id="s", frames=4, source=tmp_path / "s.webp", is_video=False,
                     head_handle=0.0)  # fmt: skip
    v_cmd = " ".join(clip_command(video, tmp_path / "o.mp4", 64, 36, 24))
    s_cmd = " ".join(clip_command(still, tmp_path / "o.mp4", 64, 36, 24))
    tagged = " ".join(
        clip_command(video, tmp_path / "o.mp4", 64, 36, 24, source_color_space="bt470bg")
    )
    assert "in_color_matrix=bt709" in v_cmd
    assert "in_color_matrix" not in s_cmd
    assert "in_color_matrix" not in tagged


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("bt709", "bt709"), ("BT470BG", "bt470bg"), ("unknown", "unknown"),
     ("bt709:in_color_matrix=x", None), ("a" * 64, None), (7, None), (None, None)],
)  # fmt: skip
def test_probe_parses_and_sanitizes_color_space(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, raw: object, expected: str | None
) -> None:
    stream: dict[str, object] = {"codec_type": "video", "width": 8, "height": 8}
    if raw is not None:
        stream["color_space"] = raw
    payload = json.dumps({"streams": [stream], "format": {"duration": "1.0"}})
    monkeypatch.setattr(
        media, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, payload, "")
    )
    assert media.probe(tmp_path / "x.mp4").color_space == expected


@_needs_ffmpeg
def test_clip_command_preserves_untagged_hd_pixels_and_converts_bt601(tmp_path: Path) -> None:
    """Untagged HD clips must not be reinterpreted as BT.601 (visible hue shift on bars)."""
    untagged = tmp_path / "untagged.mp4"
    bt601 = tmp_path / "bt601.mp4"
    _bars(untagged, matrix=2)
    _bars(bt601, matrix=5)
    assert media.probe_color_space(untagged) in (None, "unknown")
    assert media.probe_color_space(bt601) == "bt470bg"

    def conform(src: Path) -> Path:
        out = tmp_path / f"conf_{src.stem}.mp4"
        plan = ClipPlan(shot_id="s", frames=3, source=src, is_video=True, head_handle=0.0)
        enc = [*media.encode_args_for("libx264")]
        enc[enc.index("-crf") + 1] = "0"
        media.run(
            clip_command(plan, out, 1920, 1080, 24, encode_args=enc,
                         source_color_space=media.probe_color_space(src))
        )  # fmt: skip
        return out

    def max_delta(a: bytes, b: bytes) -> int:
        assert len(a) == len(b) and a
        return max(abs(x - y) for x, y in zip(a, b, strict=True))

    # Both sides displayed as BT.709, the way players show untagged HD and the tagged output.
    as709 = "scale=in_color_matrix=bt709:out_color_matrix=bt709,format=gbrp"
    out_untagged = conform(untagged)
    assert max_delta(_first_frame(untagged, as709), _first_frame(out_untagged, as709)) <= 3

    # A clip genuinely tagged BT.601 is converted, so it still looks right once tagged BT.709.
    # Percentiles, not max: 4:2:0 chroma resampling across a matrix change differs at hard bar
    # edges. Without the conversion the saturated bars would be off by ~70 nearly everywhere.
    out_601 = conform(bt601)
    src_rgb = _first_frame(bt601, "scale=in_color_matrix=bt601,format=gbrp")
    out_rgb = _first_frame(out_601, as709)
    deltas = sorted(abs(x - y) for x, y in zip(src_rgb, out_rgb, strict=True))
    assert deltas[len(deltas) // 2] <= 2
    assert deltas[int(len(deltas) * 0.98)] <= 8


@_needs_ffmpeg
@pytest.mark.parametrize(
    ("grade", "drift", "transition", "strip"),
    [
        ("none", False, 0.0, True),
        ("kodak_2383", True, 0.0, False),
        ("teal_amber", False, 0.25, True),
    ],
)
def test_assemble_end_to_end_delivers_bt709_tags_without_shifting_untagged_clips(
    project, analysis, tmp_path: Path, grade: str, drift: bool, transition: float, strip: bool
) -> None:
    from mvdirector import assemble as assemble_mod
    from mvdirector.models import (
        AssetKind,
        AssetState,
        AssetStatus,
        Attempt,
        QCReport,
        RetryStrategy,
    )
    from mvdirector.planning.planner import build_manifest

    cfg = project.config.video
    cfg.width, cfg.height = 320, 180
    cfg.color_grade = grade
    cfg.color_drift_correction = drift
    cfg.transition_seconds = transition
    cfg.strip_metadata = strip
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.shots = manifest.shots[:2]
    for i, shot in enumerate(manifest.shots):
        shot.start, shot.end = 0.5 * i, 0.5 * (i + 1)
        dst = project.asset_path(shot, AssetKind.VIDEO, 1)
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = tmp_path / f"bars_{i}.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
             "-i", "smptehdbars=size=320x180:rate=24:duration=1.5",
             "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-pix_fmt", "yuv420p",
             str(src)],
            check=True,
        )  # fmt: skip
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-c", "copy",
             "-bsf:v", "h264_metadata=matrix_coefficients=2:colour_primaries=2:"
             "transfer_characteristics=2", str(dst)],
            check=True,
        )  # fmt: skip
        shot.video = AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p",
                        path=project.rel(dst), qc=QCReport(passed=True, score=0.9))
            ],
        )  # fmt: skip
    out = assemble_mod.assemble(project, manifest, tmp_path / "final.mp4", force=True)

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=color_range,color_space,color_primaries,color_transfer", "-of", "json",
         str(out)],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream == {
        "color_range": "tv",
        "color_space": "bt709",
        "color_primaries": "bt709",
        "color_transfer": "bt709",
    }
    if grade == "none":
        as709 = "scale=in_color_matrix=bt709:out_color_matrix=bt709,format=gbrp"
        src_rgb = _first_frame(tmp_path / "bars_0.mp4", as709)
        out_rgb = _first_frame(out, as709)
        mean = sum(abs(x - y) for x, y in zip(src_rgb, out_rgb, strict=True)) / len(src_rgb)
        assert mean < 3.0
