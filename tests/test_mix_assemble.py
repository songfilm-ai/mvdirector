# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""End-to-end FFmpeg tests for Long-Form Mix Mode assembly, HUD/spectrum, and segment caching."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import soundfile as sf
import yaml

from mvdirector import api, media, mix_assemble
from mvdirector.config import ProjectConfig, ReviewMode
from mvdirector.models import (
    AssetKind,
    AssetStatus,
    Attempt,
    ProjectMode,
    QCReport,
    RetryStrategy,
    Shot,
)
from mvdirector.project import Project
from tests.conftest import SR, click_track, needs_ffmpeg, write_workflows


def _mark_passed(
    project: Project, shot: Shot, kind: AssetKind, payload: bytes, attempt_no: int = 1
) -> None:
    dst = project.asset_path(shot, kind, attempt_no)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(payload)
    attempt = Attempt(
        number=attempt_no,
        strategy=RetryStrategy.INITIAL,
        seed=attempt_no,
        prompt="ambient scene",
        path=project.rel(dst),
        qc=QCReport(passed=True, score=0.92),
    )
    state = shot.asset(kind)
    state.attempts.append(attempt)
    state.status = AssetStatus.PASSED
    state.selected_attempt = attempt_no


def _setup_mix_for_assembly(
    tmp_path: Path,
    *,
    visual_source: str = "clips",
) -> Project:
    root = tmp_path / f"mix_{visual_source}"
    (root / "inputs").mkdir(parents=True)
    sf.write(root / "inputs" / "mix.wav", click_track(seconds=18.0, bpm=120.0), SR)
    # Include tricky punctuation in track titles (quotes, colons, %, brackets) that break drawtext!
    (root / "inputs" / "tracklist.json").write_text(
        json.dumps(
            {
                "title": "Test Mix",
                "artist": "DJ Test",
                "tracks": [
                    {"start": "00:00", "title": "Opening: Don't Stop [100%]", "bpm": 120.0},
                    {"start": "00:06", "title": "Middle 'VIP' — Cut #2", "bpm": 124.0},
                    {"start": "00:12", "title": "Final Drift", "bpm": 118.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    write_workflows(root / "workflows", {"t2i": ".png", "i2v": ".mp4"})

    cfg = ProjectConfig(title="Neon Mix", mode=ProjectMode.MIX)
    cfg.inputs.tracklist = "inputs/tracklist.json"
    cfg.llm.enabled = False
    cfg.review.mode = ReviewMode.STRICT
    cfg.video.width = 320
    cfg.video.height = 180
    cfg.video.fps = 12
    cfg.mix.visual_source = visual_source  # type: ignore[assignment]
    cfg.mix.clips_per_segment = 2
    cfg.mix.clip_seconds = 4.0
    cfg.mix.xfade_seconds = 0.75
    cfg.mix.chapter_fade_seconds = 0.3
    cfg.mix.beat_pulse = 0.4
    cfg.mix.hud.enabled = True
    cfg.mix.hud.watermark = "MVD LIVE"
    cfg.mix.hud.show_spectrum = True
    cfg.comfy.workflows = {"t2i": "t2i.bindings.json", "i2v": "i2v.bindings.json"}
    (root / "project.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    return Project.open(root)


@needs_ffmpeg
def test_mix_assemble_caches_segments_splices_single_chapter_and_writes_chapters(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    project = _setup_mix_for_assembly(tmp_path, visual_source="clips")
    api.analyze(project)
    _, manifest = api.plan(project)
    for shot in manifest.shots:
        _mark_passed(project, shot, AssetKind.STILL, sample_png)
        _mark_passed(project, shot, AssetKind.VIDEO, sample_mp4)
    project.save_manifest(manifest)

    # 1. Initial full render creates all 3 segment caches, MP4 chapters, and .chapters.txt.
    out_mp4 = api.assemble(project)
    assert out_mp4.is_file()
    info = media.probe(out_mp4)
    assert info.width == 320 and info.height == 180 and info.has_audio
    assert abs(info.duration - 18.0) < 0.35

    sidecar = mix_assemble.chapters_sidecar_path(out_mp4)
    assert sidecar.is_file()
    yt_lines = sidecar.read_text(encoding="utf-8").splitlines()
    assert yt_lines == [
        "00:00 DJ Test - Opening: Don't Stop [100%]",
        "00:06 DJ Test - Middle 'VIP' — Cut #2",
        "00:12 DJ Test - Final Drift",
    ]

    # Verify native MP4 [CHAPTER] markers were embedded via ffmetadata.
    probe_ch = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_chapters", str(out_mp4)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert len(probe_ch.get("chapters", [])) == 3
    assert mix_assemble.cached_segment_count(project, manifest) == 3

    seg1 = project.segment_video_path("ch01")
    seg2 = project.segment_video_path("ch02")
    seg3 = project.segment_video_path("ch03")
    mtimes_first = (seg1.stat().st_mtime_ns, seg2.stat().st_mtime_ns, seg3.stat().st_mtime_ns)

    # 2. Second assemble is a 100% cache hit: none of the 3 segment files are re-encoded.
    api.assemble(project)
    assert (
        seg1.stat().st_mtime_ns,
        seg2.stat().st_mtime_ns,
        seg3.stat().st_mtime_ns,
    ) == mtimes_first

    # 3. Regenerating one shot in ch02 invalidates ONLY ch02; ch01 and ch03 are spliced untouched!
    with project.edit_manifest() as edited:
        shot_b = edited.shot("ch02_c01")
        _mark_passed(project, shot_b, AssetKind.VIDEO, sample_mp4 + b"\x00", attempt_no=2)

    assert mix_assemble.cached_segment_count(project, project.load_manifest()) == 2
    api.assemble(project)
    assert seg1.stat().st_mtime_ns == mtimes_first[0]
    assert seg2.stat().st_mtime_ns != mtimes_first[1]
    assert seg3.stat().st_mtime_ns == mtimes_first[2]

    # 4. `mvd clean` keeps active segment caches while removing orphaned chapter caches.
    orphan = project.segments_dir / "ch99.mp4"
    orphan.write_bytes(b"stale")
    plan = api.clean(project, delete=True)
    assert orphan in plan.orphaned and not orphan.exists()
    assert seg1.is_file() and seg2.is_file() and seg3.is_file()


@needs_ffmpeg
def test_mix_assemble_stills_only_animates_hero_stills_with_hud(
    tmp_path: Path, sample_png: bytes
) -> None:
    project = _setup_mix_for_assembly(tmp_path, visual_source="stills")
    api.analyze(project)
    _, manifest = api.plan(project)
    for shot in manifest.shots:
        _mark_passed(project, shot, AssetKind.STILL, sample_png)
    project.save_manifest(manifest)

    out_mp4 = api.assemble(project)
    info = media.probe(out_mp4)
    assert info.width == 320 and info.height == 180 and info.has_audio
    assert abs(info.duration - 18.0) < 0.35
    assert mix_assemble.cached_segment_count(project, manifest) == 3


@needs_ffmpeg
def test_mix_assemble_force_handles_single_clip_and_empty_placeholder_chapters(
    tmp_path: Path, sample_mp4: bytes
) -> None:
    project = _setup_mix_for_assembly(tmp_path, visual_source="clips")
    project.config.mix.clips_per_segment = 1
    api.analyze(project)
    _, manifest = api.plan(project)
    # Populate only ch01's single clip; leave ch02 and ch03 completely empty to test --force!
    _mark_passed(project, manifest.shot("ch01_c01"), AssetKind.VIDEO, sample_mp4)
    project.save_manifest(manifest)

    out_mp4 = api.assemble(project, force=True)
    info = media.probe(out_mp4)
    assert info.width == 320 and info.height == 180 and info.has_audio
    assert abs(info.duration - 18.0) < 0.35


@needs_ffmpeg
def test_mix_assemble_default_chapter_fade_is_continuous_zero(
    tmp_path: Path, sample_mp4: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default MixConfig keeps chapter_fade_seconds=0.0 so joins do not dip to black."""
    from mvdirector.config import MixConfig

    assert MixConfig().chapter_fade_seconds == 0.0

    project = _setup_mix_for_assembly(tmp_path, visual_source="clips")
    project.config.mix.chapter_fade_seconds = MixConfig().chapter_fade_seconds
    project.path("project.yaml").write_text(
        yaml.safe_dump(project.config.model_dump(mode="json")), encoding="utf-8"
    )
    project = Project.open(project.root)
    api.analyze(project)
    _, manifest = api.plan(project)
    for shot in manifest.shots:
        _mark_passed(project, shot, AssetKind.VIDEO, sample_mp4)
    project.save_manifest(manifest)

    # Confirm the built ffmpeg filtergraph omits fade-in/fade-out blackouts when fade == 0.
    cmds: list[list[str]] = []
    orig_run = media.run

    def _spy_run(cmd: list[str], *args: object, **kwargs: object) -> object:
        cmds.append(list(cmd))
        return orig_run(cmd, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(media, "run", _spy_run)
    api.assemble(project)

    seg_fgs = [
        cmd[cmd.index("-filter_complex") + 1]
        for cmd in cmds
        if "-filter_complex" in cmd and "[vout]" in cmd[cmd.index("-filter_complex") + 1]
    ]
    assert seg_fgs
    for fg in seg_fgs:
        tail = fg.rsplit(";", 1)[-1]
        assert "[vout]" in tail
        assert "fade=t=in" not in tail
        assert "fade=t=out" not in tail


def test_mix_hud_config_display_seconds_validation() -> None:
    from pydantic import ValidationError

    from mvdirector.config import MixHudConfig

    assert MixHudConfig().display_seconds == 8.0
    assert MixHudConfig(display_seconds=None).display_seconds is None
    assert MixHudConfig(display_seconds=0).display_seconds == 0.0
    assert MixHudConfig(display_seconds=0.0).display_seconds == 0.0
    assert MixHudConfig(display_seconds=12.5).display_seconds == 12.5

    for bad in (-0.5, -1, True, False, float("nan"), float("inf"), float("-inf"), "abc"):
        with pytest.raises(ValidationError):
            MixHudConfig(display_seconds=bad)  # type: ignore[arg-type]


def test_render_hud_card_fits_content_and_caps_at_36_percent(tmp_path: Path) -> None:
    from PIL import Image

    from mvdirector.config import MixHudConfig
    from mvdirector.models import MixChapter

    for frame_w, frame_h in ((1280, 720), (1920, 1080)):
        cap_px = int(frame_w * 0.36)
        for show_spectrum in (True, False):
            ch_short = MixChapter(id="ch01", index=0, start=0.0, end=10.0, title="Intro", bpm=120.0)
            ch_med = MixChapter(
                id="ch02",
                index=1,
                start=10.0,
                end=20.0,
                title="Midnight Horizon",
                artist="Artist One",
                bpm=124.0,
            )
            ch_long = MixChapter(
                id="ch03",
                index=2,
                start=20.0,
                end=30.0,
                title="Very Long Orchestral Track Title That Exceeds Maximum Pill Width Easily",
                artist="Featured Ensemble Collective",
                bpm=128.0,
            )
            hud = MixHudConfig(enabled=True, show_title=True, show_spectrum=show_spectrum)

            l_short = mix_assemble.render_hud_card(
                tmp_path / f"{frame_w}_{show_spectrum}_short.png", ch_short, hud, frame_w, frame_h
            )
            l_med = mix_assemble.render_hud_card(
                tmp_path / f"{frame_w}_{show_spectrum}_med.png", ch_med, hud, frame_w, frame_h
            )
            l_long = mix_assemble.render_hud_card(
                tmp_path / f"{frame_w}_{show_spectrum}_long.png", ch_long, hud, frame_w, frame_h
            )
            assert l_short is not None and l_med is not None and l_long is not None

            with Image.open(l_short.card_path) as short_img:
                w_short, _ = short_img.size
            with Image.open(l_med.card_path) as med_img:
                w_med, _ = med_img.size
            with Image.open(l_long.card_path) as long_img:
                w_long, _ = long_img.size

            # Narrow content must not be padded out to 36% of the frame width.
            assert w_short < cap_px * 0.45
            assert w_short < w_med < w_long <= cap_px
            if show_spectrum:
                assert l_short.spec_w > 0 and l_short.spec_h > 0
                assert l_short.spec_x >= l_short.card_x
                assert l_short.spec_x + l_short.spec_w <= l_short.card_x + w_short
            else:
                assert l_short.spec_w == 0 and l_short.spec_h == 0

        # Watermark-only and spectrum-only modes also fit cleanly within the 36% cap.
        l_wm = mix_assemble.render_hud_card(
            tmp_path / f"{frame_w}_wm.png",
            MixChapter(id="ch04", index=3, start=30.0, end=40.0, title="Ignored", bpm=120.0),
            MixHudConfig(enabled=True, show_title=False, watermark="LIVE", show_spectrum=False),
            frame_w,
            frame_h,
        )
        l_spec = mix_assemble.render_hud_card(
            tmp_path / f"{frame_w}_spec.png",
            MixChapter(id="ch05", index=4, start=40.0, end=50.0, title="Ignored", bpm=120.0),
            MixHudConfig(enabled=True, show_title=False, watermark="", show_spectrum=True),
            frame_w,
            frame_h,
        )
        assert l_wm is not None and l_spec is not None
        with Image.open(l_wm.card_path) as wm_img:
            w_wm, _ = wm_img.size
        with Image.open(l_spec.card_path) as spec_img:
            w_spec, _ = spec_img.size
        assert w_wm < cap_px * 0.45
        assert w_spec < cap_px * 0.50


def test_hud_window_timing_and_short_clamping() -> None:
    for disabled in (None, 0.0, -1.5):
        t_off = mix_assemble.hud_window_timing(disabled)
        assert t_off.display_seconds is None
        assert t_off.fade_in == 0.0
        assert t_off.fade_out == 0.0

    t_default = mix_assemble.hud_window_timing(8.0)
    assert t_default.display_seconds == 8.0
    assert t_default.fade_in > 0.0 and t_default.fade_out > 0.0
    assert t_default.fade_in + t_default.fade_out <= 8.0
    assert t_default.fade_out_start == pytest.approx(8.0 - t_default.fade_out, abs=1e-4)

    for short_sec in (0.8, 0.4, 0.15, 0.05):
        t_short = mix_assemble.hud_window_timing(short_sec)
        assert t_short.display_seconds == short_sec
        assert t_short.fade_in > 0.0 and t_short.fade_out > 0.0
        assert t_short.fade_in + t_short.fade_out <= short_sec + 1e-6
        assert t_short.fade_out_start >= t_short.fade_in - 1e-6
        assert t_short.fade_out_start + t_short.fade_out == pytest.approx(short_sec, abs=1e-4)


def _sample_video_luma(video_path: Path, timestamp: float, box: tuple[int, int, int, int]) -> float:
    import tempfile

    from PIL import Image, ImageStat

    with tempfile.TemporaryDirectory() as tmp:
        frame_png = Path(tmp) / "frame.png"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{timestamp:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                str(frame_png),
            ],
            check=True,
        )
        with Image.open(frame_png) as frame_img:
            crop = frame_img.convert("L").crop(box)
            return float(ImageStat.Stat(crop).mean[0])


def _make_bright_mp4(dst: Path, *, width: int = 320, height: int = 180, fps: int = 12) -> bytes:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=white:s={width}x{height}:r={fps}:d=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(dst),
        ],
        check=True,
    )
    return dst.read_bytes()


@needs_ffmpeg
def test_mix_hud_timed_window_and_persistent_modes_render_accurately(
    tmp_path: Path, sample_png: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build a 2-chapter mix (ch01: 0..4s, ch02: 4..8s) over a bright background so the dark HUD
    # card produces an unmistakable luma drop while active and disappears completely afterward.
    bright_mp4 = _make_bright_mp4(tmp_path / "bright.mp4")

    def _make_proj(name: str, display_seconds: float | None) -> Project:
        root = tmp_path / name
        (root / "inputs").mkdir(parents=True)
        sf.write(root / "inputs" / "mix.wav", click_track(seconds=8.0, bpm=120.0), SR)
        (root / "inputs" / "tracklist.json").write_text(
            json.dumps(
                {
                    "tracks": [
                        {"start": "00:00", "title": "Track One", "bpm": 120.0},
                        {"start": "00:04", "title": "Track Two", "bpm": 120.0},
                    ]
                }
            ),
            encoding="utf-8",
        )
        write_workflows(root / "workflows", {"t2i": ".png", "i2v": ".mp4"})
        cfg = ProjectConfig(title="HUD Window Mix", mode=ProjectMode.MIX)
        cfg.inputs.tracklist = "inputs/tracklist.json"
        cfg.llm.enabled = False
        cfg.review.mode = ReviewMode.STRICT
        cfg.video.width = 320
        cfg.video.height = 180
        cfg.video.fps = 12
        cfg.mix.visual_source = "clips"
        cfg.mix.clips_per_segment = 1
        cfg.mix.clip_seconds = 4.0
        cfg.mix.xfade_seconds = 0.5
        cfg.mix.chapter_fade_seconds = 0.0
        cfg.mix.beat_pulse = 0.0
        cfg.mix.hud.enabled = True
        cfg.mix.hud.watermark = "LIVE"
        cfg.mix.hud.show_spectrum = True
        cfg.mix.hud.display_seconds = display_seconds
        cfg.comfy.workflows = {"t2i": "t2i.bindings.json", "i2v": "i2v.bindings.json"}
        (root / "project.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
        p = Project.open(root)
        api.analyze(p)
        _, manifest = api.plan(p)
        for shot in manifest.shots:
            _mark_passed(p, shot, AssetKind.STILL, sample_png)
            _mark_passed(p, shot, AssetKind.VIDEO, bright_mp4)
        p.save_manifest(manifest)
        return p

    # 1. Timed intro mode (display_seconds=1.5): active in [0, 1.5s] per chapter, gone by 2.5s.
    timed_proj = _make_proj("timed", display_seconds=1.5)
    cmds: list[list[str]] = []
    orig_run = media.run

    def _spy_run(cmd: list[str], *args: object, **kwargs: object) -> object:
        cmds.append(list(cmd))
        return orig_run(cmd, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(media, "run", _spy_run)
    timed_mp4 = api.assemble(timed_proj)
    monkeypatch.undo()

    seg_fgs = [
        cmd[cmd.index("-filter_complex") + 1]
        for cmd in cmds
        if "-filter_complex" in cmd and "[vout]" in cmd[cmd.index("-filter_complex") + 1]
    ]
    assert len(seg_fgs) == 2
    for fg in seg_fgs:
        assert "fade=t=in:st=0:d=0.3500:alpha=1" in fg
        assert "fade=t=out:st=1.0000:d=0.5000:alpha=1" in fg
        assert fg.count("enable='between(t,0,1.5000)'") == 2  # both HUD card and spectrum overlay
        assert "[vhud_src]" in fg and "[vspec]" in fg

    # Locate the exact HUD pill box rendered for Track One on 320x180.
    manifest_timed = timed_proj.load_manifest()
    hud_layout = mix_assemble.render_hud_card(
        tmp_path / "probe_hud.png",
        manifest_timed.chapters[0],
        timed_proj.config.mix.hud,
        320,
        180,
    )
    assert hud_layout is not None
    from PIL import Image

    with Image.open(hud_layout.card_path) as card_im:
        card_w, card_h = card_im.size
    hud_box = (
        hud_layout.card_x + 4,
        hud_layout.card_y + 4,
        hud_layout.card_x + card_w - 4,
        hud_layout.card_y + card_h - 4,
    )
    luma_t0 = _sample_video_luma(timed_mp4, 0.0, hud_box)
    luma_ch1_on = _sample_video_luma(timed_mp4, 0.75, hud_box)
    luma_ch1_off = _sample_video_luma(timed_mp4, 2.5, hud_box)
    luma_ch2_on = _sample_video_luma(timed_mp4, 4.75, hud_box)
    luma_ch2_off = _sample_video_luma(timed_mp4, 6.5, hud_box)

    assert luma_t0 > 220.0  # Faded out at t=0 before fade-in completes
    assert luma_ch1_on < 170.0  # Dark HUD card clearly visible during ch01 intro
    assert luma_ch1_off > 225.0  # HUD completely gone after display_seconds=1.5
    assert luma_ch2_on < 170.0  # HUD returns for ch02 intro
    assert luma_ch2_off > 225.0  # HUD completely gone after ch02 intro window

    # 2. Persistent mode (display_seconds=0.0): no enable window or alpha fade, HUD stays visible.
    persist_proj = _make_proj("persist", display_seconds=0.0)
    cmds_persist: list[list[str]] = []

    def _spy_persist(cmd: list[str], *args: object, **kwargs: object) -> object:
        cmds_persist.append(list(cmd))
        return orig_run(cmd, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(media, "run", _spy_persist)
    persist_mp4 = api.assemble(persist_proj)
    monkeypatch.undo()

    persist_fgs = [
        cmd[cmd.index("-filter_complex") + 1]
        for cmd in cmds_persist
        if "-filter_complex" in cmd and "[vout]" in cmd[cmd.index("-filter_complex") + 1]
    ]
    assert len(persist_fgs) == 2
    for fg in persist_fgs:
        assert "enable='between" not in fg
        assert ":alpha=1" not in fg

    luma_persist = _sample_video_luma(persist_mp4, 2.5, hud_box)
    assert luma_persist < 170.0


@needs_ffmpeg
def test_render_mix_chapter_segment_uses_faster_preset_and_enables_parallel_cache_reuse(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-chapter rendering uses x264 -preset faster and warms caches for copy-concat mux."""
    project = _setup_mix_for_assembly(tmp_path, visual_source="clips")
    api.analyze(project)
    _, manifest = api.plan(project)
    for shot in manifest.shots:
        _mark_passed(project, shot, AssetKind.STILL, sample_png)
        _mark_passed(project, shot, AssetKind.VIDEO, sample_mp4)
    project.save_manifest(manifest)

    # Plan identifies all 3 chapters as dirty with per-chapter source_rels.
    plans = mix_assemble.plan_mix_chapters(project, manifest, draft=False)
    assert len(plans) == 3
    assert all(not p.is_cached for p in plans)
    assert all(p.needs_mix_audio is True for p in plans)
    assert all(len(p.source_rels) == 2 for p in plans)

    # Spy on ffmpeg commands while rendering each chapter individually.
    ffmpeg_cmds: list[list[str]] = []
    orig_run = media.run

    def _spy(cmd: list[str], *args: object, **kwargs: object) -> object:
        ffmpeg_cmds.append(list(cmd))
        return orig_run(cmd, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(media, "run", _spy)
    for plan in plans:
        seg_path, stamp_path, rendered = mix_assemble.render_mix_chapter_segment(
            project, manifest, plan.chapter_id, draft=False
        )
        assert rendered is True
        assert seg_path.is_file() and stamp_path.is_file()
        # Re-invoking without rebuild_cache is a cache hit.
        _, _, rendered_again = mix_assemble.render_mix_chapter_segment(
            project, manifest, plan.chapter_id, draft=False
        )
        assert rendered_again is False

    # Verify final chapter segment encode commands use -preset faster at -crf 18 (not medium).
    seg_cmds = [
        cmd
        for cmd in ffmpeg_cmds
        if "-filter_complex" in cmd and "[vout]" in cmd[cmd.index("-filter_complex") + 1]
    ]
    assert len(seg_cmds) == 3
    for cmd in seg_cmds:
        preset_idx = cmd.index("-preset")
        assert cmd[preset_idx + 1] == "faster"
        crf_idx = cmd.index("-crf")
        assert cmd[crf_idx + 1] == "18"

    # Normal-song libx264 uses -preset fast/-crf 16 for final and veryfast/-crf 21 for draft.
    final_args = media.encode_args_for("libx264", draft=False)
    assert final_args[final_args.index("-preset") + 1] == "fast"
    assert final_args[final_args.index("-crf") + 1] == "16"
    draft_args = media.encode_args_for("libx264", draft=True)
    assert draft_args[draft_args.index("-preset") + 1] == "veryfast"
    assert draft_args[draft_args.index("-crf") + 1] == "21"

    # Draft mix chapter segments use -preset veryfast at -crf 22.
    ffmpeg_cmds.clear()
    seg_draft, _, rendered_draft = mix_assemble.render_mix_chapter_segment(
        project, manifest, plans[0].chapter_id, draft=True
    )
    assert rendered_draft is True and seg_draft.is_file()
    draft_seg_cmds = [
        cmd
        for cmd in ffmpeg_cmds
        if "-filter_complex" in cmd and "[vout]" in cmd[cmd.index("-filter_complex") + 1]
    ]
    assert len(draft_seg_cmds) == 1
    assert draft_seg_cmds[0][draft_seg_cmds[0].index("-preset") + 1] == "veryfast"
    assert draft_seg_cmds[0][draft_seg_cmds[0].index("-crf") + 1] == "22"

    # Subsequent assemble_mix sees 3/3 cache hits and only runs stream-copy concat + audio mux.
    ffmpeg_cmds.clear()
    out_mp4 = api.assemble(project, draft=False)
    monkeypatch.undo()
    assert out_mp4.is_file()
    assert not any(
        "-filter_complex" in cmd and "[vout]" in cmd[cmd.index("-filter_complex") + 1]
        for cmd in ffmpeg_cmds
    )
    assert any("-c:v" in cmd and "copy" in cmd for cmd in ffmpeg_cmds)


@needs_ffmpeg
def test_render_mix_chapter_segment_without_spectrum_hud_does_not_require_mix_audio(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    """When HUD spectrum is disabled, remote chapter workers don't need mix audio on disk."""
    project = _setup_mix_for_assembly(tmp_path, visual_source="clips")
    api.analyze(project)
    _, manifest = api.plan(project)
    for shot in manifest.shots:
        _mark_passed(project, shot, AssetKind.STILL, sample_png)
        _mark_passed(project, shot, AssetKind.VIDEO, sample_mp4)
    project.save_manifest(manifest)

    project.config.mix.hud.show_spectrum = False
    mix_audio = project.root / "inputs" / "mix.wav"
    mix_audio.unlink()

    plans = mix_assemble.plan_mix_chapters(project, manifest, draft=False)
    assert len(plans) == 3
    assert all(p.needs_mix_audio is False for p in plans)
    seg_path, stamp_path, rendered = mix_assemble.render_mix_chapter_segment(
        project, manifest, plans[0].chapter_id, draft=False
    )
    assert rendered is True
    assert seg_path.is_file() and stamp_path.is_file()
    info = media.probe(seg_path)
    assert info.width == 320 and info.height == 180 and not info.has_audio


def _setup_multi_chapter_mix(
    tmp_path: Path,
    *,
    num_chapters: int,
    clips_per_segment: int = 2,
    chapter_seconds: float = 3.0,
    visual_pacing: str = "visual_acts",
) -> Project:
    root = tmp_path / f"mix_{visual_pacing}_{num_chapters}"
    (root / "inputs").mkdir(parents=True)
    total_sec = num_chapters * chapter_seconds
    sf.write(root / "inputs" / "mix.wav", click_track(seconds=total_sec, bpm=120.0), SR)
    tracks = []
    for i in range(num_chapters):
        start_s = int(i * chapter_seconds)
        tracks.append(
            {
                "start": f"{start_s // 60:02d}:{start_s % 60:02d}",
                "title": f"Section {i + 1:02d}",
                "bpm": 120.0 + (i % 3) * 4.0,
            }
        )
    (root / "inputs" / "tracklist.json").write_text(
        json.dumps({"title": "Multi-Act Set", "tracks": tracks}),
        encoding="utf-8",
    )
    write_workflows(root / "workflows", {"t2i": ".png", "i2v": ".mp4"})

    cfg = ProjectConfig(title="Multi-Act Set", mode=ProjectMode.MIX)
    cfg.inputs.tracklist = "inputs/tracklist.json"
    cfg.llm.enabled = False
    cfg.review.mode = ReviewMode.STRICT
    cfg.video.width = 320
    cfg.video.height = 180
    cfg.video.fps = 12
    cfg.mix.visual_source = "clips"
    cfg.mix.visual_pacing = visual_pacing  # type: ignore[assignment]
    cfg.mix.clips_per_segment = clips_per_segment
    cfg.mix.clip_seconds = 4.0
    cfg.mix.xfade_seconds = 0.5
    cfg.mix.chapter_fade_seconds = 0.0
    cfg.mix.beat_pulse = 0.0
    cfg.mix.hud.enabled = False
    cfg.comfy.workflows = {"t2i": "t2i.bindings.json", "i2v": "i2v.bindings.json"}
    (root / "project.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    return Project.open(root)


@needs_ffmpeg
def test_mix_assemble_visual_acts_pools_act_clips_and_switches_modes_without_regen(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Visual Acts pools clips within each Act, and switching pacing modes re-assembles cleanly."""
    project = _setup_multi_chapter_mix(
        tmp_path,
        num_chapters=6,
        clips_per_segment=2,
        chapter_seconds=3.0,
        visual_pacing="visual_acts",
    )
    api.analyze(project)
    _, manifest = api.plan(project)
    for shot in manifest.shots:
        _mark_passed(project, shot, AssetKind.STILL, sample_png)
        _mark_passed(project, shot, AssetKind.VIDEO, sample_mp4)
    project.save_manifest(manifest)

    # 6 chapters -> 2 acts: Act 1 = ch01..ch03 (6 clips), Act 2 = ch04..ch06 (6 clips).
    plans_acts = mix_assemble.plan_mix_chapters(project, manifest, draft=True)
    assert len(plans_acts) == 6
    act1_expected = {"ch01_c01", "ch01_c02", "ch02_c01", "ch02_c02", "ch03_c01", "ch03_c02"}
    act2_expected = {"ch04_c01", "ch04_c02", "ch05_c01", "ch05_c02", "ch06_c01", "ch06_c02"}
    for idx, plan in enumerate(plans_acts):
        ids = [src.shot_id for src in plan.sources]
        assert ids[0] == f"ch{idx + 1:02d}_c01"  # Own lead clip anchored first
        assert set(ids) == (act1_expected if idx < 3 else act2_expected)
        assert len(ids) == 6
    # Order is deterministic across calls and varies across chapters within the same Act.
    plans_acts_repeat = mix_assemble.plan_mix_chapters(project, manifest, draft=True)
    assert [tuple(s.shot_id for s in p.sources) for p in plans_acts] == [
        tuple(s.shot_id for s in p.sources) for p in plans_acts_repeat
    ]
    assert [s.shot_id for s in plans_acts[0].sources] != [s.shot_id for s in plans_acts[1].sources]

    out_acts = api.assemble(project, draft=True)
    info = media.probe(out_acts)
    assert info.width == 160 and info.height == 90 and info.has_audio
    assert abs(info.duration - 18.0) < 0.35
    assert mix_assemble.cached_segment_count(project, manifest, draft=True) == 6

    # Switch visual_pacing -> per_track on the exact same clips: cache invalidates cleanly!
    project.config.mix.visual_pacing = "per_track"
    assert mix_assemble.cached_segment_count(project, manifest, draft=True) == 0
    plans_track = mix_assemble.plan_mix_chapters(project, manifest, draft=True)
    for idx, plan in enumerate(plans_track):
        assert [s.shot_id for s in plan.sources] == [f"ch{idx + 1:02d}_c01", f"ch{idx + 1:02d}_c02"]

    # Switch visual_pacing -> living_scene: uses 1 clip/chapter + smoothstep circular blend, and
    # an unfinished secondary shot (ch01_c02) must NOT block assembly!
    project.config.mix.visual_pacing = "living_scene"
    project.config.mix.loop_blend = "xfade"
    manifest.shot("ch01_c02").video.status = AssetStatus.PENDING
    project.save_manifest(manifest)

    plans_living = mix_assemble.plan_mix_chapters(project, manifest, draft=True)
    for idx, plan in enumerate(plans_living):
        assert [s.shot_id for s in plan.sources] == [f"ch{idx + 1:02d}_c01"]
        assert plan.stamp["loop_blend"] == "smoothstep"

    ffmpeg_cmds: list[list[str]] = []
    orig_run = media.run

    def _spy(cmd: list[str], *args: object, **kwargs: object) -> object:
        ffmpeg_cmds.append(list(cmd))
        return orig_run(cmd, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(media, "run", _spy)
    out_living = api.assemble(project, draft=True)
    monkeypatch.undo()

    loop_fgs = [
        cmd[cmd.index("-filter_complex") + 1]
        for cmd in ffmpeg_cmds
        if "-filter_complex" in cmd and "[vloop]" in cmd[cmd.index("-filter_complex") + 1]
    ]
    assert len(loop_fgs) == 6
    assert all("3*P*P-2*P*P*P" in fg for fg in loop_fgs)
    info_living = media.probe(out_living)
    assert info_living.has_audio and abs(info_living.duration - 18.0) < 0.35


@needs_ffmpeg
def test_mix_assemble_unified_pool_caps_at_15_applies_cooldown_and_renders_15_clip_loop(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    """Unified pool caps each chapter loop at 15 clips with cooldown and renders cleanly."""
    project = _setup_multi_chapter_mix(
        tmp_path,
        num_chapters=10,
        clips_per_segment=3,
        chapter_seconds=3.0,
        visual_pacing="unified_pool",
    )
    api.analyze(project)
    _, manifest = api.plan(project)
    for shot in manifest.shots:
        _mark_passed(project, shot, AssetKind.STILL, sample_png)
        _mark_passed(project, shot, AssetKind.VIDEO, sample_mp4)
    project.save_manifest(manifest)

    plans = mix_assemble.plan_mix_chapters(project, manifest, draft=True)
    assert len(plans) == 10
    for idx, plan in enumerate(plans):
        ids = [s.shot_id for s in plan.sources]
        assert len(ids) == 15
        assert len(set(ids)) == 15
        assert ids[0] == f"ch{idx + 1:02d}_c01"
        if idx > 0:
            prev_ids = {s.shot_id for s in plans[idx - 1].sources}
            # Non-anchor slots are completely disjoint from the previous chapter (30 clips exist).
            non_anchor_overlap = set(ids[1:]) & prev_ids
            assert len(non_anchor_overlap) == 0

    # Render a full 15-clip pooled chapter segment through real FFmpeg to verify 15-stage xfade.
    seg_path, stamp_path, rendered = mix_assemble.render_mix_chapter_segment(
        project, manifest, "ch01", draft=True
    )
    assert rendered is True and seg_path.is_file() and stamp_path.is_file()
    info = media.probe(seg_path)
    assert info.width == 160 and info.height == 90
    assert abs(info.duration - 3.0) < 0.25


def test_mix_assemble_remote_worker_partial_workspace_matches_host_order_and_stamp(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    """A worker staging only plan.source_rels produces the exact same clip order and stamp."""
    import shutil

    for pacing, num_chapters, clips_per_seg, target_ch in (
        ("unified_pool", 17, 3, "ch09"),
        ("visual_acts", 10, 4, "ch03"),
    ):
        host_proj = _setup_multi_chapter_mix(
            tmp_path / f"host_{pacing}",
            num_chapters=num_chapters,
            clips_per_segment=clips_per_seg,
            chapter_seconds=2.0,
            visual_pacing=pacing,
        )
        api.analyze(host_proj)
        _, manifest = api.plan(host_proj)
        for shot in manifest.shots:
            _mark_passed(host_proj, shot, AssetKind.STILL, sample_png)
            _mark_passed(host_proj, shot, AssetKind.VIDEO, sample_mp4)
        host_proj.save_manifest(manifest)

        host_plans = mix_assemble.plan_mix_chapters(host_proj, manifest, draft=True)
        host_plan = next(p for p in host_plans if p.chapter_id == target_ch)
        assert len(host_plan.sources) == 15

        # Stage an isolated remote worker directory with ONLY project.yaml, manifest.json, and
        # the target chapter's plan.source_rels (simulating RunPod/remote CPU worker offload).
        worker_root = tmp_path / f"worker_{pacing}"
        worker_root.mkdir(parents=True)
        shutil.copy2(host_proj.path("project.yaml"), worker_root / "project.yaml")
        shutil.copy2(host_proj.path("manifest.json"), worker_root / "manifest.json")
        for rel in host_plan.source_rels:
            dst = worker_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(host_proj.path(rel), dst)

        worker_proj = Project.open(worker_root)
        worker_manifest = worker_proj.load_manifest()
        worker_plans = mix_assemble.plan_mix_chapters(worker_proj, worker_manifest, draft=True)
        worker_plan = next(p for p in worker_plans if p.chapter_id == target_ch)

        assert [s.shot_id for s in worker_plan.sources] == [s.shot_id for s in host_plan.sources]
        assert worker_plan.source_rels == host_plan.source_rels
        assert worker_plan.stamp == host_plan.stamp


def test_mix_assemble_living_scene_secondary_isolation_empty_shots_and_mid_pool_cooldown(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    """Verify living_scene isolates lead shots and mid-size unified pools prioritize fresh clips."""
    # 1. living_scene secondary-shot isolation + empty shot_ids safety
    proj_ls = _setup_multi_chapter_mix(
        tmp_path / "ls",
        num_chapters=3,
        clips_per_segment=2,
        chapter_seconds=2.0,
        visual_pacing="per_track",
    )
    api.analyze(proj_ls)
    _, manifest_ls = api.plan(proj_ls)
    # Only populate ch01_c02 (unverified secondary) and ch02_c01 (lead); make ch03 have no shots.
    _mark_passed(proj_ls, manifest_ls.shot("ch01_c02"), AssetKind.VIDEO, sample_mp4)
    _mark_passed(proj_ls, manifest_ls.shot("ch02_c01"), AssetKind.VIDEO, sample_mp4)
    manifest_ls.chapters[2].shot_ids = []
    # Also make ch02 reference a missing secondary shot ID — living_scene must ignore it!
    manifest_ls.chapters[1].shot_ids.append("nonexistent_secondary")
    proj_ls.config.mix.visual_pacing = "living_scene"
    proj_ls.save_manifest(manifest_ls)

    plans_ls = mix_assemble.plan_mix_chapters(proj_ls, manifest_ls, force=True, draft=True)
    by_id = {p.chapter_id: p for p in plans_ls}
    assert by_id["ch01"].sources == ()  # Missing lead shot must NOT substitute ch01_c02!
    assert [s.shot_id for s in by_id["ch02"].sources] == ["ch02_c01"]
    assert by_id["ch03"].sources == ()  # Empty shot_ids handled safely without IndexError

    # 2. Small (4 clips) and mid-range (18 clips) unified_pool cooldown behavior
    proj_small = _setup_multi_chapter_mix(
        tmp_path / "small",
        num_chapters=2,
        clips_per_segment=2,
        chapter_seconds=2.0,
        visual_pacing="unified_pool",
    )
    api.analyze(proj_small)
    _, m_small = api.plan(proj_small)
    for shot in m_small.shots:
        _mark_passed(proj_small, shot, AssetKind.VIDEO, sample_mp4)
    proj_small.save_manifest(m_small)
    plans_small = mix_assemble.plan_mix_chapters(proj_small, m_small, draft=True)
    assert all(len(p.sources) == 4 for p in plans_small)

    proj_mid = _setup_multi_chapter_mix(
        tmp_path / "mid",
        num_chapters=6,
        clips_per_segment=3,
        chapter_seconds=2.0,
        visual_pacing="unified_pool",
    )
    api.analyze(proj_mid)
    _, m_mid = api.plan(proj_mid)
    for shot in m_mid.shots:
        _mark_passed(proj_mid, shot, AssetKind.VIDEO, sample_mp4)
    proj_mid.save_manifest(m_mid)
    plans_mid = mix_assemble.plan_mix_chapters(proj_mid, m_mid, draft=True)
    ch1_ids = {s.shot_id for s in plans_mid[0].sources}
    ch2_list = [s.shot_id for s in plans_mid[1].sources]
    assert len(ch2_list) == 15
    # With 18 total clips, all 3 clips absent from ch1 appear in ch2 (prioritized ahead of cooled).
    fresh_expected = {s.id for s in m_mid.shots} - ch1_ids
    assert len(fresh_expected) == 3
    assert fresh_expected.issubset(set(ch2_list))


def test_legacy_project_yaml_without_visual_pacing_preserves_per_track_assembly(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    """A pre-SF-178 project.yaml omitting visual_pacing re-opens and assembles as per_track."""
    project = _setup_multi_chapter_mix(
        tmp_path,
        num_chapters=6,
        clips_per_segment=2,
        chapter_seconds=2.0,
        visual_pacing="per_track",
    )
    api.analyze(project)
    _, manifest = api.plan(project)
    for shot in manifest.shots:
        _mark_passed(project, shot, AssetKind.STILL, sample_png)
        _mark_passed(project, shot, AssetKind.VIDEO, sample_mp4)
    project.save_manifest(manifest)

    # Strip visual_pacing from project.yaml to simulate a pre-SF-178 project on disk.
    raw_cfg = yaml.safe_load(project.path("project.yaml").read_text(encoding="utf-8"))
    raw_cfg["mix"].pop("visual_pacing", None)
    project.path("project.yaml").write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")

    reopened = Project.open(project.root)
    assert reopened.config.mix.visual_pacing == "per_track"
    plans = mix_assemble.plan_mix_chapters(reopened, reopened.load_manifest(), draft=True)
    for idx, plan in enumerate(plans):
        assert [s.shot_id for s in plan.sources] == [
            f"ch{idx + 1:02d}_c01",
            f"ch{idx + 1:02d}_c02",
        ]
