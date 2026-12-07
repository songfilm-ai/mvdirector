# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Upscale resume (skip shots whose result is still valid) and the oversize-clip guard."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from mvdirector import media
from mvdirector.generation import upscale
from mvdirector.generation.runner import load_templates
from mvdirector.generation.upscale import _fit_size, _reference_size
from tests.conftest import needs_ffmpeg, write_upscale_workflow
from tests.test_upscale_concurrency import _Probe, _ready_shots, _StubClient


class _RecordingClient(_StubClient):
    """Stub that also records the size of every file it was asked to upload."""

    def __init__(self, *args: Any, fail_on_call: int | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.uploaded: dict[str, tuple[int | None, int | None]] = {}
        self._fail_on_call = fail_on_call
        self._calls = 0

    def upload(self, path: Path) -> str:
        info = media.probe(Path(path))
        self.uploaded[Path(path).stem.split("_")[0]] = (info.width, info.height)
        return super().upload(path)

    def run(self, graph: dict[str, Any], output: Any, destination: Path) -> Path:
        self._calls += 1
        if self._fail_on_call is not None and self._calls == self._fail_on_call:
            raise RuntimeError("comfy exploded")
        return super().run(graph, output, destination)


def _run(project, manifest, tpl, mp4, **kwargs: Any) -> tuple[list[Path], _Probe, _RecordingClient]:
    probe = _Probe()
    client = _RecordingClient(probe, mp4, fail_on_call=kwargs.pop("fail_on_call", None))
    out = upscale.upscale_videos(
        project,
        manifest,
        client,  # type: ignore[arg-type]
        tpl,
        max_concurrency=kwargs.pop("max_concurrency", 1),
        **kwargs,
    )
    return out, probe, client


# --- pure helpers ----------------------------------------------------------------------------


def test_reference_size_is_the_most_common_and_the_smaller_on_a_tie() -> None:
    assert _reference_size([]) is None
    assert _reference_size([(576, 320)] * 3 + [(1280, 704)]) == (576, 320)
    assert _reference_size([(1280, 704), (576, 320)]) == (576, 320)  # tie: the smaller one


def test_fit_size_only_scales_clearly_larger_clips_of_the_same_shape() -> None:
    ref = (576, 320)
    assert _fit_size((1280, 704), ref) == ref  # 720p leftover among drafts
    assert _fit_size((576, 320), ref) is None  # already the usual size
    assert _fit_size((600, 330), ref) is None  # within the 20% area allowance
    assert _fit_size((320, 176), ref) is None  # smaller: leave alone
    assert _fit_size((1280, 320), ref) is None  # very different shape: do not distort
    assert _fit_size(None, ref) is None and _fit_size((1280, 704), None) is None


def test_template_digest_changes_with_the_graph_and_is_stable_otherwise(project) -> None:
    write_upscale_workflow(project)
    project.config.comfy.workflows["upscale"] = "upscale.bindings.json"
    first = load_templates(project, ["upscale"])["upscale"].digest()
    assert first == load_templates(project, ["upscale"])["upscale"].digest()
    write_upscale_workflow(project, length=25)
    assert first != load_templates(project, ["upscale"])["upscale"].digest()


# --- resume ----------------------------------------------------------------------------------


def test_a_second_run_does_no_work_and_the_key_is_saved(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    out, probe, _ = _run(project, manifest, tpl, sample_mp4)
    total = len(manifest.shots)
    assert len(out) == total and probe.started == total
    saved = project.load_manifest()
    assert all((s.video.upscaled_key or "").startswith("v1:") for s in saved.shots)

    again, probe2, _ = _run(project, saved, tpl, sample_mp4)
    assert again == [] and probe2.started == 0


def test_a_changed_target_size_or_workflow_redoes_the_work_but_the_same_does_not(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    total = len(manifest.shots)
    _run(project, manifest, tpl, sample_mp4)

    _, bigger, _ = _run(project, manifest, tpl, sample_mp4, width=1920, height=1080)
    assert bigger.started == total, "a different target size must be redone"
    _, same, _ = _run(project, manifest, tpl, sample_mp4, width=1920, height=1080)
    assert same.started == 0, "the same settings must be skipped"

    write_upscale_workflow(project, length=25)  # a changed workflow graph
    changed = load_templates(project, ["upscale"])["upscale"]
    _, redo, _ = _run(project, manifest, changed, sample_mp4, width=1920, height=1080)
    assert redo.started == total, "a changed workflow must be redone"


def test_clips_upscaled_before_the_key_existed_are_redone_once(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    total = len(manifest.shots)
    _run(project, manifest, tpl, sample_mp4)
    for shot in manifest.shots:
        shot.video.upscaled_key = None  # what an older manifest looks like

    _, first, _ = _run(project, manifest, tpl, sample_mp4)
    assert first.started == total
    _, second, _ = _run(project, manifest, tpl, sample_mp4)
    assert second.started == 0


def test_overwrite_still_forces_a_redo(project, analysis, sample_png, sample_mp4) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    _run(project, manifest, tpl, sample_mp4)
    _, forced, _ = _run(project, manifest, tpl, sample_mp4, overwrite=True)
    assert forced.started == len(manifest.shots)


def test_resuming_after_a_failure_only_does_the_missing_shots(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    total = len(manifest.shots)
    with pytest.raises(RuntimeError, match="comfy exploded"):
        _run(project, manifest, tpl, sample_mp4, fail_on_call=3)

    saved = project.load_manifest()
    assert sum(1 for s in saved.shots if s.video.upscaled_key) == 2
    _, resumed, _ = _run(project, saved, tpl, sample_mp4)
    assert resumed.started == total - 2


def test_sending_a_shot_back_for_regeneration_clears_its_key(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    _run(project, manifest, tpl, sample_mp4)
    shot = manifest.shots[0]
    assert shot.video.upscaled_key
    shot.video.reset(2, note="redo")
    assert shot.video.upscaled_key is None and shot.video.upscaled_path is None


# --- oversize guard --------------------------------------------------------------------------


def _scale_clip(path: Path, factor_w: float, factor_h: float) -> None:
    """Rewrite ``path`` as the same clip scaled by the factors (ffmpeg cannot edit in place)."""
    info = media.probe(path)
    w, h = int(info.width * factor_w) // 2 * 2, int(info.height * factor_h) // 2 * 2
    tmp = path.with_name(f"{path.stem}.scaled.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            f"scale={w}:{h}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(path)


@needs_ffmpeg
def test_one_oversized_clip_is_scaled_down_to_the_usual_size(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    usual = media.probe(project.path(manifest.shots[0].video.selected.path))
    odd = manifest.shots[2]
    odd_path = project.path(odd.video.selected.path)
    _scale_clip(odd_path, 2, 2)  # a clip with 4x the area, same shape
    big = media.probe(odd_path)
    assert big.width > usual.width
    size_before = odd_path.stat().st_size

    _, probe, client = _run(project, manifest, tpl, sample_mp4)

    assert client.uploaded[odd.id] == (usual.width, usual.height)
    others = {sid: dims for sid, dims in client.uploaded.items() if sid != odd.id}
    assert set(others.values()) == {(usual.width, usual.height)}
    assert odd_path.stat().st_size == size_before, "the original clip must not be modified"
    assert (project.path("assets/cache/upscale_inputs")).is_dir()

    _, again, _ = _run(project, project.load_manifest(), tpl, sample_mp4)
    assert again.started == 0, "the guard must not make shots look stale on the next run"


@needs_ffmpeg
def test_clips_that_all_match_are_not_touched_and_odd_shapes_are_left_alone(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    usual = media.probe(project.path(manifest.shots[0].video.selected.path))
    _, _, client = _run(project, manifest, tpl, sample_mp4)
    assert not project.path("assets/cache/upscale_inputs").exists()
    assert set(client.uploaded.values()) == {(usual.width, usual.height)}

    # A clip that is much wider (a different shape) is not distorted to fit.
    for shot in manifest.shots:
        shot.video.upscaled_key = None
    odd = manifest.shots[1]
    odd_path = project.path(odd.video.selected.path)
    _scale_clip(odd_path, 3, 1)
    wide = media.probe(odd_path)
    _, _, client2 = _run(project, manifest, tpl, sample_mp4)
    assert client2.uploaded[odd.id] == (wide.width, wide.height)


def test_a_changed_negative_prompt_redoes_the_work_only_when_the_workflow_uses_it(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    total = len(manifest.shots)
    _run(project, manifest, tpl, sample_mp4)
    manifest.visual_bible.negative_prompt = "blurry, extra fingers, watermark"
    _, unused, _ = _run(project, manifest, tpl, sample_mp4)
    assert unused.started == 0, "a negative prompt the workflow ignores must not force a redo"

    write_upscale_workflow(
        project, extra_inputs={"negative_prompt": [{"node": "3", "field": "set"}]}
    )
    bound = load_templates(project, ["upscale"])["upscale"]
    _run(project, manifest, bound, sample_mp4)
    _, same, _ = _run(project, manifest, bound, sample_mp4)
    assert same.started == 0
    manifest.visual_bible.negative_prompt = "low quality"
    _, redo, _ = _run(project, manifest, bound, sample_mp4)
    assert redo.started == total, "a changed negative prompt the workflow uses must be redone"


def test_a_newly_selected_guide_still_redoes_that_shot(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest, _ = _ready_shots(project, analysis, sample_png, sample_mp4)
    write_upscale_workflow(project, extra_inputs={"image": [{"node": "3", "field": "image"}]})
    tpl = load_templates(project, ["upscale"])["upscale"]
    _run(project, manifest, tpl, sample_mp4)

    shot = manifest.shots[0]
    first = shot.still.attempts[0]
    shot.still.attempts.append(first.model_copy(update={"number": 2}))
    shot.still.selected_attempt = 2
    _, redo, _ = _run(project, manifest, tpl, sample_mp4)
    assert redo.started == 1, "only the shot whose guide still changed is redone"


@needs_ffmpeg
def test_concurrent_rescales_of_one_source_do_not_share_a_temp_file(tmp_path, sample_mp4) -> None:
    """Upscale workers are threads: simultaneous rescales must not clobber each other."""
    from concurrent.futures import ThreadPoolExecutor

    src = tmp_path / "take.mp4"
    src.write_bytes(sample_mp4)
    cache = tmp_path / "cache"
    info = media.probe(src)
    target = (max(16, (info.width // 2) // 2 * 2), max(16, (info.height // 2) // 2 * 2))
    with ThreadPoolExecutor(max_workers=8) as pool:
        outs = list(pool.map(lambda _: media.with_size(src, cache, *target), range(8)))
    assert len(set(outs)) == 1
    scaled = media.probe(outs[0])
    assert (scaled.width, scaled.height) == target
    assert [p.name for p in cache.rglob(".*")] == [], "no temp files are left behind"


# --- dynamic scale_multiplier & trim-before-upscale ------------------------------------------


def test_compute_scale_multiplier_covers_target_without_oversampling() -> None:
    from mvdirector.generation.upscale import _compute_scale_multiplier

    assert _compute_scale_multiplier((896, 512), 1920, 1080) == 2.15
    assert _compute_scale_multiplier((576, 320), 1920, 1080) == 3.4
    assert _compute_scale_multiplier((1280, 704), 1920, 1080) == 1.55
    assert _compute_scale_multiplier((960, 540), 1920, 1080) == 2.0  # exact multiple: no bump
    assert _compute_scale_multiplier((512, 896), 1080, 1920) == 2.15  # portrait
    assert _compute_scale_multiplier((896, 512), 3840, 2160) == 4.3  # 4K target
    assert _compute_scale_multiplier((1920, 1080), 1280, 720) == 1.0  # already larger
    assert _compute_scale_multiplier((1920, 1080), 1920, 1080) == 1.0  # exact match
    assert _compute_scale_multiplier(None, 1920, 1080) is None
    assert _compute_scale_multiplier((0, 512), 1920, 1080) is None
    assert _compute_scale_multiplier((896, 0), 1920, 1080) is None


@needs_ffmpeg
def test_scale_multiplier_is_bound_only_when_workflow_accepts_it(
    project, analysis, sample_png, sample_mp4
) -> None:
    import json

    manifest, _ = _ready_shots(project, analysis, sample_png, sample_mp4)
    write_upscale_workflow(
        project, extra_inputs={"scale_multiplier": [{"node": "3", "field": "scale_multiplier"}]}
    )
    bindings_path = project.path("workflows/upscale.bindings.json")
    api_path = bindings_path.parent / json.loads(bindings_path.read_text("utf-8"))["workflow"]
    graph_data = json.loads(api_path.read_text("utf-8"))
    graph_data["3"]["inputs"]["scale_multiplier"] = 4.0
    api_path.write_text(json.dumps(graph_data), "utf-8")
    tpl = load_templates(project, ["upscale"])["upscale"]

    seen_scales: list[Any] = []

    class _GraphCapturingClient(_RecordingClient):
        def run(self, graph: dict[str, Any], output: Any, destination: Path) -> Path:
            seen_scales.append(graph["3"]["inputs"].get("scale_multiplier"))
            return super().run(graph, output, destination)

    probe = _Probe()
    client = _GraphCapturingClient(probe, sample_mp4)
    upscale.upscale_videos(
        project,
        manifest,
        client,  # type: ignore[arg-type]
        tpl,
        width=1920,
        height=1080,
        max_concurrency=1,
    )
    src_info = media.probe(project.path(manifest.shots[0].video.selected.path))
    expected = upscale._compute_scale_multiplier((src_info.width, src_info.height), 1920, 1080)
    assert seen_scales and all(s == expected for s in seen_scales)


def test_played_window_matches_clip_timing_across_grid_and_enforces_guards() -> None:
    from fractions import Fraction

    from mvdirector.assemble import (
        _truncate_seek_seconds,
        clip_timing,
        played_window,
        source_frame_index,
    )
    from mvdirector.models import (
        Attempt,
        AudioSlice,
        ContinuityMode,
        RetryStrategy,
        Shot,
        ShotType,
    )

    fps = Fraction(24, 1)
    src_fps = 24.0
    for head in (0.0, 0.25, 0.5):
        for delay in (-0.2, 0.0, 0.15):
            for drop_handoff in (False, True):
                actual_head = 0.0 if drop_handoff else head
                actual_delay = 0.0 if drop_handoff else delay
                shot = Shot(
                    id="s002",
                    index=1,
                    start=2.0,
                    end=4.0,
                    num_frames=97,
                    type=ShotType.LIPSYNC,
                    continuity=ContinuityMode.CONTINUE if drop_handoff else ContinuityMode.CUT,
                    audio_slice=AudioSlice(
                        path="assets/audio/s002.wav",
                        start=max(0.0, 2.0 - actual_head),
                        end=4.5,
                        head_handle=actual_head,
                    ),
                )
                video = Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    prompt="p",
                    seed=1,
                    sync_delay_seconds=actual_delay,
                )
                still = Attempt(
                    number=1,
                    prompt="p",
                    seed=1,
                    strategy=RetryStrategy.HANDOFF if drop_handoff else RetryStrategy.INITIAL,
                )
                clip_frames = 97
                frames = 48
                timing = clip_timing(shot, video, still, sync_delay_compensation=True)
                for margin in (0, 1, 2, 3, 4):
                    win = played_window(
                        shot,
                        video,
                        still,
                        fps=fps,
                        source_fps=src_fps,
                        clip_frames=clip_frames,
                        frames=frames,
                        margin_frames=margin,
                        sync_delay_compensation=True,
                    )
                    assert win is not None
                    rewritten_ss = _truncate_seek_seconds(win.margin_head / win.source_fps)
                    for played in (0, 1, frames // 2, frames - 1):
                        orig_idx = source_frame_index(
                            timing.in_point, timing.drop_first_frame, played, fps, src_fps
                        )
                        trim_idx = (
                            source_frame_index(
                                rewritten_ss, timing.drop_first_frame, played, fps, src_fps
                            )
                            + win.start_frame
                        )
                        assert trim_idx == orig_idx

    # Guards: FPS mismatch, too-short window (<21 frames), and tiny savings (<4 frames) return None.
    base_shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=2.0,
        num_frames=80,
        type=ShotType.PERFORMANCE,
        audio_slice=AudioSlice(
            path="assets/audio/s001.wav",
            start=0.0,
            end=2.5,
            head_handle=0.25,
        ),
    )
    base_vid = Attempt(number=1, strategy=RetryStrategy.INITIAL, prompt="p", seed=1)
    assert (
        played_window(
            base_shot,
            base_vid,
            None,
            fps=fps,
            source_fps=16.0,
            clip_frames=80,
            frames=48,
            margin_frames=3,
            sync_delay_compensation=False,
        )
        is None
    )
    assert (
        played_window(
            base_shot,
            base_vid,
            None,
            fps=fps,
            source_fps=24.0,
            clip_frames=40,
            frames=12,
            margin_frames=2,
            sync_delay_compensation=False,
        )
        is None
    )
    assert (
        played_window(
            base_shot,
            base_vid,
            None,
            fps=fps,
            source_fps=24.0,
            clip_frames=54,
            frames=48,
            margin_frames=3,
            sync_delay_compensation=False,
        )
        is None
    )


@needs_ffmpeg
def test_trim_before_upscale_golden_assembly_frame_exact_and_guards(
    project, analysis, sample_png, sample_mp4
) -> None:
    """Trimmed upscale produces identical assembled frames to full-clip assembly."""
    from mvdirector import assemble

    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    # Build a synthetic 96-frame (4.0s @ 24fps) clip whose frame N has solid luma = 16 + 2*N,
    # so any off-by-one frame shift shows up immediately in decoded frame means.
    shot = manifest.shots[0]
    shot.start = 0.0
    shot.end = 2.0
    shot.audio_slice.start = 0.0
    shot.audio_slice.end = 3.0
    shot.audio_slice.head_handle = 0.5  # 12 frames of head handle
    src_path = project.path(shot.video.selected.path)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:r=24:d=4.0,format=yuv420p,"
            "geq=lum='min(235,16+2*N)':cb=128:cr=128",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono:d=4.0",
            "-c:v",
            "libx264",
            "-crf",
            "0",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(src_path),
        ],
        check=True,
    )
    assert media.probe(src_path).nb_frames == 96

    # Capture the exact uploaded clip so the stub "upscaler" echoes its trimmed input.
    uploaded_paths: dict[str, Path] = {}

    class _EchoClient(_RecordingClient):
        def upload(self, path: Path) -> str:
            uploaded_paths[Path(path).stem.split("_")[0]] = Path(path)
            return super().upload(path)

        def run(self, graph: dict[str, Any], output: Any, destination: Path) -> Path:
            self._probe.enter(self.name)
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                last_uploaded = list(uploaded_paths.values())[-1]
                destination.write_bytes(last_uploaded.read_bytes())
                return destination
            finally:
                self._probe.leave()

    # 1. With trim_handles=True, shot 0 is trimmed (96f -> 54f = 48 played + 3 head + 3 tail).
    project.config.upscale.trim_handles = True
    project.config.upscale.trim_margin_frames = 3
    probe = _Probe()
    client = _EchoClient(probe, sample_mp4)
    upscale.upscale_videos(
        project,
        manifest,
        client,  # type: ignore[arg-type]
        tpl,
        shot_ids=[shot.id],
        max_concurrency=1,
    )
    win = shot.video.upscaled_window
    assert win is not None
    assert win.start_frame == 9  # 12 head - 3 margin
    assert win.frames == 54  # 48 played + 3 head + 3 tail
    assert win.margin_head == 3
    assert win.margin_tail == 3
    assert media.probe(project.path(shot.video.upscaled_path)).nb_frames == 54

    # 2. Compare assembled frames: draft=True (original 96f clip) vs draft=False (trimmed 54f clip).
    def _render_plan_lumas(plan: assemble.ClipPlan, out_mp4: Path) -> list[float]:
        cmd = assemble.clip_command(plan, out_mp4, 64, 64, 24)
        media.run(cmd)
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(out_mp4),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-",
            ]
        )
        frame_bytes = 64 * 64
        n_out = len(raw) // frame_bytes
        return [
            sum(raw[i * frame_bytes : (i + 1) * frame_bytes]) / frame_bytes for i in range(n_out)
        ]

    draft_plan = assemble.plan_clips(project, manifest, force=True, draft=True)[0]
    upscaled_plan = assemble.plan_clips(project, manifest, force=True, draft=False)[0]
    assert draft_plan.source != upscaled_plan.source
    lumas_orig = _render_plan_lumas(draft_plan, project.root / "orig_out.mp4")
    lumas_trim = _render_plan_lumas(upscaled_plan, project.root / "trim_out.mp4")
    assert len(lumas_orig) == len(lumas_trim) == 48
    for idx, (a, b) in enumerate(zip(lumas_orig, lumas_trim)):
        assert abs(a - b) < 1.5, f"Frame {idx} mismatch: orig={a:.2f} vs trimmed={b:.2f}"

    # 3. Second run with same settings skips; changing timing invalidates key; reset clears window.
    probe2 = _Probe()
    upscale.upscale_videos(
        project,
        project.load_manifest(),
        _EchoClient(probe2, sample_mp4),  # type: ignore[arg-type]
        tpl,
        shot_ids=[shot.id],
        max_concurrency=1,
    )
    assert probe2.started == 0

    shot.audio_slice.head_handle = 0.75
    probe3 = _Probe()
    upscale.upscale_videos(
        project,
        manifest,
        _EchoClient(probe3, sample_mp4),  # type: ignore[arg-type]
        tpl,
        shot_ids=[shot.id],
        max_concurrency=1,
    )
    assert probe3.started == 1

    # 4. Guards (intercut / non-cut transition / reset) disable trimming cleanly.
    shot.video.reset(2, note="redo")
    assert shot.video.upscaled_window is None

    project.config.video.assembly_intercut = True
    shot.video.selected_attempt = 1
    shot.video.status = manifest.shots[1].video.status
    probe4 = _Probe()
    upscale.upscale_videos(
        project,
        manifest,
        _EchoClient(probe4, sample_mp4),  # type: ignore[arg-type]
        tpl,
        shot_ids=[shot.id],
        force=True,
        max_concurrency=1,
    )
    assert shot.video.upscaled_window is None
