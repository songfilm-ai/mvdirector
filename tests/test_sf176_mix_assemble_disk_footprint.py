# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for SF-176: mix_assemble disk pre-flight, single-pass fallback, and cleanup."""

from __future__ import annotations

import errno
import json
import math
import os
import shutil
import subprocess
import time
from collections import namedtuple
from pathlib import Path

import pytest
import soundfile as sf
import yaml

from mvdirector import api, media, mix_assemble
from mvdirector.config import ProjectConfig, ReviewMode
from mvdirector.errors import MediaToolError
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

_DiskUsage = namedtuple("_DiskUsage", ("total", "used", "free"))


def _mark_passed(project: Project, shot: Shot, kind: AssetKind, payload: bytes) -> None:
    dst = project.asset_path(shot, kind, 1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(payload)
    state = shot.asset(kind)
    state.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="ambient frame",
            path=project.rel(dst),
            qc=QCReport(passed=True, score=0.92),
        )
    )
    state.status = AssetStatus.PASSED
    state.selected_attempt = 1


def _build_cached_mix_project(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> tuple[Project, list[Path]]:
    """Create a 3-chapter Mix Mode project with all chapter segments pre-rendered and cached."""
    root = tmp_path / "mix_disk"
    (root / "inputs").mkdir(parents=True)
    sf.write(root / "inputs" / "mix.wav", click_track(seconds=12.0, bpm=120.0), SR)
    (root / "inputs" / "tracklist.json").write_text(
        json.dumps(
            {
                "title": "Longform Test Mix",
                "artist": "Studio Artist",
                "tracks": [
                    {"start": "00:00", "title": "Track One", "bpm": 120.0},
                    {"start": "00:04", "title": "Track Two", "bpm": 120.0},
                    {"start": "00:08", "title": "Track Three", "bpm": 120.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    write_workflows(root / "workflows", {"t2i": ".png", "i2v": ".mp4"})

    cfg = ProjectConfig(title="Longform Test Mix", mode=ProjectMode.MIX)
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
    cfg.mix.hud.enabled = False
    cfg.comfy.workflows = {"t2i": "t2i.bindings.json", "i2v": "i2v.bindings.json"}
    (root / "project.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))

    project = Project.open(root)
    api.analyze(project)
    _, manifest = api.plan(project)
    for shot in manifest.shots:
        _mark_passed(project, shot, AssetKind.STILL, sample_png)
        _mark_passed(project, shot, AssetKind.VIDEO, sample_mp4)
    project.save_manifest(manifest)

    seg_paths: list[Path] = []
    for ch in manifest.chapters:
        seg_path, _, _ = mix_assemble.render_mix_chapter_segment(
            project, manifest, ch.id, draft=True
        )
        seg_paths.append(seg_path)
    return project, seg_paths


def _temp_artifacts(project: Project, output_dir: Path) -> list[Path]:
    found: list[Path] = []
    for folder in (project.segments_dir, output_dir):
        if not folder.is_dir():
            continue
        for entry in folder.iterdir():
            if entry.name.startswith(".mvd_") and entry.name.endswith((".part.mp4", ".txt")):
                found.append(entry)
    return found


def test_estimate_mix_output_bytes_and_disk_space_plan_regimes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify byte estimation, boundary/zero inputs, validation, and all 3 disk regimes."""
    seg_a = tmp_path / "ch01.mp4"
    seg_b = tmp_path / "ch02.mp4"
    empty_seg = tmp_path / "empty.mp4"
    missing_seg = tmp_path / "missing.mp4"
    seg_a.write_bytes(b"a" * 1_000_000)
    seg_b.write_bytes(b"b" * 2_000_000)
    empty_seg.write_bytes(b"")

    # 3,000,000 video + 10s * 40,000 audio = 3,400,000; * 1.02 = 3,468,000
    est = mix_assemble.estimate_mix_output_bytes([seg_a, seg_b, empty_seg, missing_seg], 10.0)
    assert est == math.ceil((3_000_000 + 400_000) * 1.02)

    # Zero-byte and invalid duration boundary cases stay safe and non-negative.
    assert mix_assemble.estimate_mix_output_bytes([], 0.0) == 0
    assert mix_assemble.estimate_mix_output_bytes([empty_seg, missing_seg], -5.0) == 0
    assert mix_assemble.estimate_mix_output_bytes([empty_seg], float("nan")) == 0
    assert mix_assemble.estimate_mix_output_bytes([empty_seg], float("inf")) == 0

    # Validation errors on bad arguments.
    for bad_est in (-1, True, False):
        with pytest.raises(ValueError, match="estimated_output_bytes"):
            mix_assemble.check_mix_mux_disk_space(tmp_path, bad_est)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="faststart_multiplier"):
        mix_assemble.check_mix_mux_disk_space(tmp_path, 1000, faststart_multiplier=0.0)
    with pytest.raises(ValueError, match="single_pass_multiplier"):
        mix_assemble.check_mix_mux_disk_space(tmp_path, 1000, single_pass_multiplier=float("nan"))
    with pytest.raises(ValueError, match="must be >="):
        mix_assemble.check_mix_mux_disk_space(
            tmp_path, 1000, faststart_multiplier=1.1, single_pass_multiplier=1.5
        )

    # Regime 1: Ample free disk (>= 2.5x) -> +faststart enabled.
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(10_000_000, 0, 10_000_000))
    plan_ample = mix_assemble.check_mix_mux_disk_space(tmp_path, 1_000_000)
    assert plan_ample.sufficient is True
    assert plan_ample.use_faststart is True
    assert plan_ample.faststart_required_bytes == 2_500_000
    assert plan_ample.single_pass_required_bytes == 1_150_000

    # Regime 2: Tight disk (1.15x <= free < 2.5x) -> single-pass fallback (no +faststart).
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(10_000_000, 0, 1_800_000))
    plan_tight = mix_assemble.check_mix_mux_disk_space(tmp_path, 1_000_000)
    assert plan_tight.sufficient is True
    assert plan_tight.use_faststart is False

    # Regime 3: Critically low (< 1.15x) or 0 bytes free -> insufficient.
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(10_000_000, 0, 1_000_000))
    plan_low = mix_assemble.check_mix_mux_disk_space(tmp_path, 1_000_000)
    assert plan_low.sufficient is False
    assert plan_low.use_faststart is False

    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(10_000_000, 10_000_000, 0))
    plan_zero = mix_assemble.check_mix_mux_disk_space(tmp_path, 0)
    assert plan_zero.sufficient is False
    assert plan_zero.use_faststart is False


@needs_ffmpeg
def test_assemble_mix_faststart_tight_single_pass_fallback_and_reclaim_hook(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ample disk keeps +faststart; tight disk uses single-pass MP4 preserving chapters & audio."""
    project, seg_paths = _build_cached_mix_project(tmp_path, sample_png, sample_mp4)
    manifest = project.load_manifest()
    est = mix_assemble.estimate_mix_output_bytes(seg_paths, 12.0)
    assert est > 0

    orig_run = media.run
    mux_cmds: list[list[str]] = []

    def _spy_run(cmd: list[str], *args: object, **kwargs: object) -> object:
        mux_cmds.append(list(cmd))
        return orig_run(cmd, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(media, "run", _spy_run)

    # 1. Ample free space -> keeps -movflags +faststart and does not call reclaim_disk.
    reclaim_calls: list[int] = []
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(est * 10, 0, est * 4))
    out_fast = project.output_dir / "ample_draft.mp4"
    mix_assemble.assemble_mix(
        project,
        manifest,
        out_fast,
        draft=True,
        reclaim_disk=reclaim_calls.append,
    )
    assert out_fast.is_file()
    assert reclaim_calls == []
    assert len(mux_cmds) == 1
    assert "-movflags" in mux_cmds[0] and "+faststart" in mux_cmds[0]
    assert _temp_artifacts(project, project.output_dir) == []

    # 2. Tight free space (1.5x est) -> calls reclaim_disk; if still tight, skips +faststart
    #    and produces a valid, seekable single-pass MP4 with all 3 native chapters intact.
    mux_cmds.clear()
    reclaim_calls.clear()
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(est * 10, 0, int(est * 1.5)))
    out_tight = project.output_dir / "tight_draft.mp4"
    mix_assemble.assemble_mix(
        project,
        manifest,
        out_tight,
        draft=True,
        reclaim_disk=reclaim_calls.append,
    )
    assert out_tight.is_file()
    assert len(reclaim_calls) == 1
    assert reclaim_calls[0] == math.ceil(est * mix_assemble._FASTSTART_HEADROOM_MULTIPLIER)
    assert len(mux_cmds) == 1
    assert "+faststart" not in mux_cmds[0]
    assert "-movflags" not in mux_cmds[0]
    assert _temp_artifacts(project, project.output_dir) == []

    info = media.probe(out_tight)
    assert info.width == 160 and info.height == 90 and info.has_audio
    assert abs(info.duration - 12.0) < 0.35
    probe_ch = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_chapters", str(out_tight)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert len(probe_ch.get("chapters", [])) == 3
    seek_frame = tmp_path / "tight_seek_frame.png"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            "9.5",
            "-i",
            str(out_tight),
            "-frames:v",
            "1",
            str(seek_frame),
        ],
        check=True,
    )
    assert seek_frame.is_file() and seek_frame.stat().st_size > 0

    # 3. Tight disk where reclaim_disk frees ample space -> restores +faststart automatically.
    mux_cmds.clear()
    free_state = {"bytes": int(est * 1.4)}
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _p: _DiskUsage(est * 10, 0, free_state["bytes"])
    )

    def _reclaim_enough(_needed: int) -> None:
        free_state["bytes"] = est * 4

    out_reclaimed = project.output_dir / "reclaimed_draft.mp4"
    mix_assemble.assemble_mix(
        project, manifest, out_reclaimed, draft=True, reclaim_disk=_reclaim_enough
    )
    assert out_reclaimed.is_file()
    assert len(mux_cmds) == 1
    assert "+faststart" in mux_cmds[0]

    # 4. Failing reclaim_disk hook logs warning without blocking a valid single-pass mux.
    mux_cmds.clear()
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(est * 10, 0, int(est * 1.5)))

    def _failing_reclaim(_needed: int) -> None:
        raise RuntimeError("transient pruner error")

    out_hook_err = project.output_dir / "hook_err_draft.mp4"
    mix_assemble.assemble_mix(
        project, manifest, out_hook_err, draft=True, reclaim_disk=_failing_reclaim
    )
    assert out_hook_err.is_file()
    assert "+faststart" not in mux_cmds[0]


@needs_ffmpeg
def test_assemble_mix_critically_low_disk_and_enospc_cleanup_and_fallback(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Critically low disk fails fast; mid-mux ENOSPC cleans partial files and retries safely."""
    project, seg_paths = _build_cached_mix_project(tmp_path, sample_png, sample_mp4)
    manifest = project.load_manifest()
    est = mix_assemble.estimate_mix_output_bytes(seg_paths, 12.0)
    orig_run = media.run

    # 1. Critically low disk (< 1.15x) raises actionable MediaToolError BEFORE invoking ffmpeg
    #    and preserves existing output file + cached segments untouched.
    out_existing = project.output_dir / "existing_draft.mp4"
    out_existing.parent.mkdir(parents=True, exist_ok=True)
    out_existing.write_bytes(b"PREVIOUS-VALID-CUT")

    ffmpeg_invoked = False

    def _fail_if_called(cmd: list[str], *args: object, **kwargs: object) -> object:
        nonlocal ffmpeg_invoked
        ffmpeg_invoked = True
        raise AssertionError("ffmpeg should not run when pre-flight disk space is critical")

    monkeypatch.setattr(media, "run", _fail_if_called)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(est * 10, 0, int(est * 0.5)))

    with pytest.raises(MediaToolError, match="Insufficient free disk space"):
        mix_assemble.assemble_mix(
            project, manifest, out_existing, draft=True, prune_segments_after_mux=True
        )
    assert ffmpeg_invoked is False
    assert out_existing.read_bytes() == b"PREVIOUS-VALID-CUT"
    assert _temp_artifacts(project, project.output_dir) == []
    assert all(p.is_file() for p in seg_paths)

    # 2. Mid-mux ENOSPC during +faststart cleans partial .part.mp4, invokes reclaim_disk,
    #    and retries once in single-pass mode (succeeding cleanly!).
    call_cmds: list[list[str]] = []
    partial_seen: list[Path] = []
    reclaim_seen: list[int] = []

    def _enospc_on_faststart_then_ok(cmd: list[str], *args: object, **kwargs: object) -> object:
        call_cmds.append(list(cmd))
        out_arg = Path(cmd[-1])
        if "+faststart" in cmd:
            out_arg.write_bytes(b"half-written-multigig-partial")
            partial_seen.append(out_arg)
            raise MediaToolError(
                "ffmpeg failed (exit 228):\n"
                "[out#0/mp4] Task finished with error code: -28 (No space left on device)"
            )
        return orig_run(cmd, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(media, "run", _enospc_on_faststart_then_ok)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(est * 10, 0, est * 4))

    def _verify_partial_already_unlinked(needed: int) -> None:
        # The half-written .part.mp4 MUST already be deleted before reclaim/re-check runs!
        assert partial_seen and not partial_seen[0].exists()
        reclaim_seen.append(needed)

    out_recovered = project.output_dir / "recovered_draft.mp4"
    mix_assemble.assemble_mix(
        project,
        manifest,
        out_recovered,
        draft=True,
        reclaim_disk=_verify_partial_already_unlinked,
    )
    assert out_recovered.is_file()
    assert len(call_cmds) == 2
    assert "+faststart" in call_cmds[0]
    assert "+faststart" not in call_cmds[1]
    assert len(reclaim_seen) == 1
    assert _temp_artifacts(project, project.output_dir) == []

    # 3. Persistent ENOSPC on single-pass cleans up all temp files and raises MediaToolError.
    def _always_enospc(cmd: list[str], *args: object, **kwargs: object) -> object:
        Path(cmd[-1]).write_bytes(b"partial-single-pass")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(media, "run", _always_enospc)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(est * 10, 0, int(est * 1.5)))
    with pytest.raises(OSError, match="No space left on device"):
        mix_assemble.assemble_mix(project, manifest, out_existing, draft=True)
    assert out_existing.read_bytes() == b"PREVIOUS-VALID-CUT"
    assert _temp_artifacts(project, project.output_dir) == []


def _age(path: Path, seconds: float = 2 * 3600) -> None:
    old = time.time() - seconds
    os.utime(path, (old, old))


def test_orphan_cleanup_keeps_recently_written_foreign_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A part whose owner PID looks dead (e.g. a live mux in another container on a shared
    volume) survives while it is still being written; once idle it is reclaimed."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    final_output = out_dir / "Longform_Mix.mp4"
    other_container = out_dir / ".mvd_Longform_Mix..p57_abcd1234.part.mp4"
    legacy_fresh = out_dir / ".mvd_Longform_Mix_deadbeef.part.mp4"
    own_crashed = out_dir / f".mvd_Longform_Mix..p{os.getpid()}_zzzz9999.part.mp4"
    for p in (other_container, legacy_fresh, own_crashed):
        p.write_bytes(b"part")
    monkeypatch.setattr(mix_assemble, "_is_pid_alive", lambda pid: False)

    assert mix_assemble._cleanup_orphan_mux_parts(final_output) == 1
    assert other_container.exists() and legacy_fresh.exists()
    assert not own_crashed.exists()  # this process's own non-active part needs no idle wait

    _age(other_container)
    _age(legacy_fresh)
    assert mix_assemble._cleanup_orphan_mux_parts(final_output) == 2
    assert not other_container.exists() and not legacy_fresh.exists()


@needs_ffmpeg
def test_orphan_part_cleanup_and_prune_segments_after_mux_via_api(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    """Stale .part.mp4 files are removed before mux; prune_segments_after_mux cleans post-mux."""
    project, seg_paths = _build_cached_mix_project(tmp_path, sample_png, sample_mp4)
    project.output_dir.mkdir(parents=True, exist_ok=True)

    # Plant an orphan .part.mp4 matching the target stem, an unrelated file, and a symlinked .part.
    target_stem = "Longform_Test_Mix_draft"
    stale_part = project.output_dir / f".mvd_{target_stem}_crashed99.part.mp4"
    stale_part.write_bytes(b"stale-crashed-mux-bytes")
    _age(stale_part)
    unrelated_file = project.output_dir / "keep_me.mp4"
    unrelated_file.write_bytes(b"unrelated-output")
    symlink_target = tmp_path / "external_secret.mp4"
    symlink_target.write_bytes(b"do-not-delete")
    symlink_part = project.output_dir / f".mvd_{target_stem}_sym.part.mp4"
    symlink_part.symlink_to(symlink_target)

    out_mp4 = api.assemble(project.root, draft=True, prune_segments_after_mux=True)
    assert out_mp4.is_file()
    assert not stale_part.exists()
    assert unrelated_file.read_bytes() == b"unrelated-output"
    assert symlink_part.is_symlink() and symlink_target.read_bytes() == b"do-not-delete"
    assert all(not p.exists() for p in seg_paths)
    assert _temp_artifacts(project, project.output_dir) == [symlink_part]


def test_orphan_cleanup_protects_sibling_stems_live_pids_and_enospc_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Orphan cleanup never deletes sibling-stem/live-PID/in-flight temps; ENOSPC detects -28."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    final_output = out_dir / "Longform_Mix.mp4"

    # Sibling Draft cut temp files (both legacy and PID-tagged) MUST survive Final cleanup.
    sibling_legacy = out_dir / ".mvd_Longform_Mix_draft_abcd1234.part.mp4"
    sibling_pid = out_dir / ".mvd_Longform_Mix_draft..p99999999_abcd1234.part.mp4"
    live_other_pid = out_dir / ".mvd_Longform_Mix..p424242_abcd1234.part.mp4"
    dead_other_pid = out_dir / ".mvd_Longform_Mix..p989898_abcd1234.part.mp4"
    in_flight_part = out_dir / ".mvd_Longform_Mix..p12345_active01.part.mp4"
    own_legacy = out_dir / ".mvd_Longform_Mix_deadbeef.part.mp4"
    for p in (
        sibling_legacy,
        sibling_pid,
        live_other_pid,
        dead_other_pid,
        in_flight_part,
        own_legacy,
    ):
        p.write_bytes(b"part")
        _age(p)

    monkeypatch.setattr(mix_assemble, "_is_pid_alive", lambda pid: pid == 424242)
    with mix_assemble._ACTIVE_MUX_PARTS_LOCK:
        mix_assemble._ACTIVE_MUX_PARTS.add(in_flight_part.resolve())
    try:
        removed = mix_assemble._cleanup_orphan_mux_parts(final_output)
    finally:
        with mix_assemble._ACTIVE_MUX_PARTS_LOCK:
            mix_assemble._ACTIVE_MUX_PARTS.discard(in_flight_part.resolve())

    assert removed == 2
    assert sibling_legacy.exists()
    assert sibling_pid.exists()
    assert live_other_pid.exists()
    assert in_flight_part.exists()
    assert not dead_other_pid.exists()
    assert not own_legacy.exists()

    # Localized FFmpeg error code -28 and chained OSError(ENOSPC) are recognized cleanly.
    assert mix_assemble._is_enospc_error(
        MediaToolError("ffmpeg failed (exit 228): Task finished with error code: -28 (localized)")
    )
    chained = MediaToolError("ffmpeg mux failed")
    chained.__cause__ = OSError(errno.ENOSPC, "disk full")
    assert mix_assemble._is_enospc_error(chained)
    assert not mix_assemble._is_enospc_error(MediaToolError("Invalid codec parameter"))

    # _prune_rendered_segments refuses symlinks and out-of-tree targets.
    seg_dir = tmp_path / "segments"
    seg_dir.mkdir()
    outside = tmp_path / "outside_secret.mp4"
    outside.write_bytes(b"keep")
    sym_seg = seg_dir / "ch01.mp4"
    sym_seg.symlink_to(outside)
    real_stamp = seg_dir / "ch01.json"
    real_stamp.write_text("{}", encoding="utf-8")
    dummy_plan = mix_assemble.MixChapterPlan(
        chapter=None,  # type: ignore[arg-type]
        chapter_id="ch01",
        frames=24,
        seg_path=sym_seg,
        stamp_path=real_stamp,
        stamp={},
        sources=(),
        source_rels=(),
        needs_mix_audio=False,
        is_cached=True,
        width=320,
        height=180,
        fps=12,
    )
    pruned_n = mix_assemble._prune_rendered_segments([dummy_plan], seg_dir)
    assert pruned_n == 1
    assert sym_seg.is_symlink() and outside.read_bytes() == b"keep"
    assert not real_stamp.exists()
