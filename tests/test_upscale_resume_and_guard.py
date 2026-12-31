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


class _SerialStubClient(_StubClient):
    """Every upscale here runs with ``max_concurrency=1``, so there is no overlap to observe."""

    delay_seconds = 0.0


class _RecordingClient(_SerialStubClient):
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
        _MIN_TRIMMED_UPSCALE_FRAMES,
        _rebase_seek_seconds,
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

    for fps in (Fraction(24, 1), Fraction(24000, 1001)):
        for src_fps in (12.0, 16.0, 24.0, 25.0, 30.0):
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
                            num_frames=120,
                            type=ShotType.LIPSYNC,
                            continuity=(
                                ContinuityMode.CONTINUE if drop_handoff else ContinuityMode.CUT
                            ),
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
                            strategy=(
                                RetryStrategy.HANDOFF if drop_handoff else RetryStrategy.INITIAL
                            ),
                        )
                        clip_frames = round(5.0 * src_fps)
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
                            assert win.frames >= _MIN_TRIMMED_UPSCALE_FRAMES
                            rewritten_ss = _rebase_seek_seconds(
                                timing.in_point, win.start_frame, win.source_fps, fps
                            )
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
                                assert win.start_frame <= trim_idx < win.start_frame + win.frames

    # Short windows inside longer clips expand symmetrically to the temporal floor (21 frames)
    # rather than falling back to the full untrimmed clip.
    fps = Fraction(24, 1)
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
    short_expanded = played_window(
        base_shot,
        base_vid,
        None,
        fps=fps,
        source_fps=24.0,
        clip_frames=80,
        frames=12,
        margin_frames=2,
        sync_delay_compensation=False,
    )
    assert short_expanded is not None
    assert short_expanded.frames == _MIN_TRIMMED_UPSCALE_FRAMES
    assert short_expanded.start_frame <= 6
    assert short_expanded.start_frame + short_expanded.frames >= 18

    # Guards: source shorter than floor, insane/bool FPS, and tiny savings (<4 frames) return None.
    assert (
        played_window(
            base_shot,
            base_vid,
            None,
            fps=fps,
            source_fps=24.0,
            clip_frames=18,
            frames=12,
            margin_frames=2,
            sync_delay_compensation=False,
        )
        is None
    )
    for bad_fps in (0.0, -24.0, 0.5, 500.0, float("nan"), float("inf")):
        assert (
            played_window(
                base_shot,
                base_vid,
                None,
                fps=fps,
                source_fps=bad_fps,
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

    # 4. Guards: reset clears window; intercut without saved analysis safely skips trimming;
    # once analysis is saved, intercut trims cleanly.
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

    project.save_analysis(analysis)
    probe5 = _Probe()
    upscale.upscale_videos(
        project,
        manifest,
        _EchoClient(probe5, sample_mp4),  # type: ignore[arg-type]
        tpl,
        shot_ids=[shot.id],
        force=True,
        max_concurrency=1,
    )
    assert shot.video.upscaled_window is not None
    assert shot.video.upscaled_window.frames == 54


def _make_encoded_counter_clip(
    path: Path,
    *,
    fps: int,
    num_frames: int,
    base_rgb: tuple[int, int, int],
    width: int = 128,
    height: int = 128,
) -> None:
    """Encode a real H.264 clip with distinct color per shot and binary frame-number bars."""
    import numpy as np

    r, g, b = base_rgb
    raw = bytearray()
    for f_idx in range(num_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = r
        frame[:, :, 1] = g
        frame[:, :, 2] = b
        for bit in range(8):
            val = 240 if ((f_idx >> bit) & 1) else 15
            frame[80:112, bit * 16 + 2 : bit * 16 + 14, :] = val
        raw.extend(frame.tobytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        input=bytes(raw),
        check=True,
    )


def _decode_rgb_frames(path: Path, width: int = 128, height: int = 128) -> Any:
    import numpy as np

    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    arr = np.frombuffer(raw, dtype=np.uint8)
    n = len(arr) // (width * height * 3)
    return arr[: n * width * height * 3].reshape(n, height, width, 3)


def _write_silent_wav(path: Path, duration: float, sample_rate: int = 16000) -> None:
    import numpy as np
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(int(round(duration * sample_rate)), dtype=np.float32), sample_rate)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("transition", "transition_seconds", "source_fps"),
    [
        ("cut", 0.0, 24),
        ("blend", 0.25, 24),
        ("cut", 0.0, 16),
        ("blend", 0.25, 16),
    ],
    ids=[
        "intercut-cut-24fps",
        "intercut-blend-24fps",
        "intercut-cut-16fps",
        "intercut-blend-16fps",
    ],
)
def test_trim_before_upscale_intercut_and_transitions_frame_exact(
    tmp_path: Path,
    transition: str,
    transition_seconds: float,
    source_fps: int,
) -> None:
    """Pre-upscale slicing with intercut, xfade, and cross-FPS matches draft frame-exact."""
    import numpy as np

    from mvdirector import assemble
    from mvdirector.config import ProjectConfig, VideoConfig
    from mvdirector.models import (
        Analysis,
        AssetState,
        AssetStatus,
        Attempt,
        AudioSlice,
        Manifest,
        QCReport,
        RetryStrategy,
        Review,
        ReviewDecision,
        Shot,
        ShotType,
        VisualBible,
    )
    from mvdirector.project import Project

    root = tmp_path / f"proj_{transition}_{source_fps}"
    mix_path = root / "inputs" / "mix.wav"
    _write_silent_wav(mix_path, duration=14.0)

    cfg = ProjectConfig(
        title="Intercut Trim Test",
        inputs={"mix": "inputs/mix.wav"},
        video=VideoConfig(
            width=128,
            height=128,
            fps=24,
            transition=transition,  # type: ignore[arg-type]
            transition_seconds=transition_seconds,
            assembly_intercut=True,
            assembly_intercut_min_intensity=0.70,
            assembly_intercut_anticipation_frames=1,
        ),
    )
    cfg.upscale.trim_handles = True
    cfg.upscale.trim_margin_frames = 3
    proj = Project(root, cfg)
    (root / "workflows").mkdir(parents=True, exist_ok=True)
    write_upscale_workflow(proj)
    cfg.comfy.workflows["upscale"] = "upscale.bindings.json"
    tpl = load_templates(proj, ["upscale"])["upscale"]

    # 120 BPM beats every 0.5s across 14.0s.
    analysis = Analysis(
        duration=14.0,
        tempo_bpm=120.0,
        beats=[0.5 * k for k in range(1, 28)],
        bars=[2.0 * k for k in range(7)],
        bar_intensity=[0.5, 0.92, 0.92, 0.92, 0.92, 0.4, 0.4],
        vocal_windows=[],
    )
    proj.save_analysis(analysis)

    # 4 shots: s001 lipsync (3s), s002+s003 high-intensity performance intercut run (4s+4s with
    # uneven beat slices so one shot consumes > nominal frames and the other < nominal frames),
    # s004 closing outro (3s). Each raw clip is 5.5s so there are ample unused handles/coverage.
    shot_specs = [
        ("s001", 0, 0.0, 3.0, ShotType.LIPSYNC, "verse", "studio", 0.5, (200, 40, 40)),
        ("s002", 1, 3.0, 7.0, ShotType.PERFORMANCE, "chorus", "stage", 0.92, (40, 190, 60)),
        ("s003", 2, 7.0, 11.0, ShotType.PERFORMANCE, "chorus", "stage", 0.92, (50, 80, 210)),
        ("s004", 3, 11.0, 14.0, ShotType.PERFORMANCE, "outro", "stage", 0.4, (200, 170, 40)),
    ]
    raw_frames = round(5.5 * source_fps)
    shots: list[Shot] = []
    for sid, idx, start, end, stype, sec, setting, intensity, rgb in shot_specs:
        vid_rel = f"assets/videos/{sid}_v01.mp4"
        _make_encoded_counter_clip(
            proj.path(vid_rel),
            fps=source_fps,
            num_frames=raw_frames,
            base_rgb=rgb,
        )
        shots.append(
            Shot(
                id=sid,
                index=idx,
                start=start,
                end=end,
                num_frames=round((end - start + 1.0) * 24),
                type=stype,
                section=sec,
                setting=setting,
                intensity=intensity,
                audio_slice=AudioSlice(
                    path=f"assets/audio/{sid}.wav",
                    start=max(0.0, start - 0.5),
                    end=end + 1.0,
                    head_handle=0.5,
                ),
                video=AssetState(
                    status=AssetStatus.PASSED,
                    selected_attempt=1,
                    attempts_allowed=2,
                    attempts=[
                        Attempt(
                            number=1,
                            strategy=RetryStrategy.INITIAL,
                            seed=idx + 1,
                            prompt=f"video {sid}",
                            path=vid_rel,
                            actual_fps=float(source_fps),
                            qc=QCReport(passed=True, score=0.95),
                        )
                    ],
                ),
                review=Review(decision=ReviewDecision.APPROVED),
            )
        )
    manifest = Manifest(
        title="Intercut Trim Test",
        duration=14.0,
        fps=24,
        visual_bible=VisualBible(concept="c", style="s", palette="p", lighting="l"),
        shots=shots,
    )
    proj.save_manifest(manifest)

    # Confirm intercut_plans actually splits s002+s003 into >2 sub-clips.
    raw_plans = assemble.plan_clips(proj, manifest, force=True, draft=True)
    ic_plans = assemble.intercut_plans(
        raw_plans,
        manifest,
        analysis,
        min_intensity=cfg.video.assembly_intercut_min_intensity,
        anticipation_frames=cfg.video.assembly_intercut_anticipation_frames,
        fps_rate=assemble.effective_frame_rate(manifest, cfg.video),
    )
    assert len(ic_plans) > len(shots)

    # Echo upscaler writes back the exact trimmed clip uploaded to it.
    last_uploaded: list[Path] = []

    class _EchoUpscaleClient(_SerialStubClient):
        def upload(self, path: Path) -> str:
            last_uploaded.append(Path(path))
            return super().upload(path)

        def run(self, graph: dict[str, Any], output: Any, destination: Path) -> Path:
            self._probe.enter(self.name)
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(last_uploaded[-1].read_bytes())
                return destination
            finally:
                self._probe.leave()

    probe = _Probe()
    upscale.upscale_videos(
        proj,
        manifest,
        _EchoUpscaleClient(probe, b""),  # type: ignore[arg-type]
        tpl,
        width=128,
        height=128,
        max_concurrency=1,
    )

    # Every shot must have been trimmed to strictly fewer frames than raw_frames before VSR.
    total_raw = raw_frames * len(shots)
    total_upscaled = 0
    for s in manifest.shots:
        assert s.video.upscaled_window is not None, f"{s.id} was not trimmed before upscale"
        up_frames = media.probe(proj.path(s.video.upscaled_path)).nb_frames
        assert up_frames == s.video.upscaled_window.frames
        assert up_frames < raw_frames, f"{s.id} did not save frames ({up_frames} vs {raw_frames})"
        total_upscaled += up_frames
    assert total_upscaled < total_raw * 0.85

    # Compare assembled outputs: draft=True (raw clips) vs draft=False (trimmed upscaled clips).
    draft_mp4 = root / "output" / "draft.mp4"
    final_mp4 = root / "output" / "final.mp4"
    assemble.assemble(proj, manifest, draft_mp4, force=True, draft=True, width=128, height=128)
    assemble.assemble(proj, manifest, final_mp4, force=True, draft=False, width=128, height=128)

    draft_frames = _decode_rgb_frames(draft_mp4)
    final_frames = _decode_rgb_frames(final_mp4)
    assert len(draft_frames) == len(final_frames) == 14 * 24
    # Compare every single frame (including intercut sub-cuts and xfade crossfades).
    per_frame_mad = np.abs(draft_frames.astype(np.int16) - final_frames.astype(np.int16)).mean(
        axis=(1, 2, 3)
    )
    max_mad = float(per_frame_mad.max())
    worst_idx = int(np.argmax(per_frame_mad))
    assert max_mad < 2.5, f"Max per-frame MAD={max_mad:.2f} at frame {worst_idx}"


@needs_ffmpeg
def test_trim_before_upscale_per_shot_transition_in_and_i2v_fps(tmp_path: Path) -> None:
    """Per-shot transition_in preserves predecessor's xfade tail and i2v_fps trims cleanly."""
    import numpy as np

    from mvdirector import assemble
    from mvdirector.config import ProjectConfig, VideoConfig
    from mvdirector.models import (
        Analysis,
        AssetState,
        AssetStatus,
        Attempt,
        AudioSlice,
        Manifest,
        QCReport,
        RetryStrategy,
        Review,
        ReviewDecision,
        Shot,
        ShotType,
        VisualBible,
    )
    from mvdirector.project import Project

    root = tmp_path / "proj_per_shot_trans"
    mix_path = root / "inputs" / "mix.wav"
    _write_silent_wav(mix_path, duration=4.0)

    cfg = ProjectConfig(
        title="Per-shot transition & i2v_fps",
        inputs={"mix": "inputs/mix.wav"},
        video=VideoConfig(
            width=128,
            height=128,
            fps=24,
            i2v_fps=12,
            transition="cut",
            transition_seconds=0.25,
            assembly_intercut=False,
        ),
    )
    cfg.upscale.trim_handles = True
    cfg.upscale.trim_margin_frames = 2
    proj = Project(root, cfg)
    (root / "workflows").mkdir(parents=True, exist_ok=True)
    write_upscale_workflow(proj)
    cfg.comfy.workflows["upscale"] = "upscale.bindings.json"
    tpl = load_templates(proj, ["upscale"])["upscale"]

    analysis = Analysis(
        duration=4.0,
        tempo_bpm=100.0,
        beats=[0.6 * k for k in range(1, 7)],
        bars=[0.0, 2.4],
        bar_intensity=[0.5, 0.5],
        vocal_windows=[],
    )
    proj.save_analysis(analysis)

    # Shot 0 is 12 fps (i2v_fps) followed by Shot 1 with per-shot transition_in="blend" (24 fps).
    # Shot 0 must keep Shot 1's outgoing dissolve tail while still trimming unused handles;
    # Shot 1 must ALSO be trimmed instead of skipped by transition_in != "cut".
    s0_rel = "assets/videos/s001_v01.mp4"
    s1_rel = "assets/videos/s002_v01.mp4"
    _make_encoded_counter_clip(proj.path(s0_rel), fps=12, num_frames=60, base_rgb=(210, 50, 50))
    _make_encoded_counter_clip(proj.path(s1_rel), fps=24, num_frames=120, base_rgb=(40, 90, 220))

    manifest = Manifest(
        title="Per-shot transition & i2v_fps",
        duration=4.0,
        fps=24,
        visual_bible=VisualBible(concept="c", style="s", palette="p", lighting="l"),
        shots=[
            Shot(
                id="s001",
                index=0,
                start=0.0,
                end=2.0,
                num_frames=96,
                type=ShotType.PERFORMANCE,
                transition_in="cut",
                audio_slice=AudioSlice(
                    path="assets/audio/s001.wav", start=0.0, end=3.5, head_handle=0.5
                ),
                video=AssetState(
                    status=AssetStatus.PASSED,
                    selected_attempt=1,
                    attempts_allowed=2,
                    attempts=[
                        Attempt(
                            number=1,
                            strategy=RetryStrategy.INITIAL,
                            seed=1,
                            prompt="s001",
                            path=s0_rel,
                            actual_fps=12.0,
                            qc=QCReport(passed=True, score=0.9),
                        )
                    ],
                ),
                review=Review(decision=ReviewDecision.APPROVED),
            ),
            Shot(
                id="s002",
                index=1,
                start=2.0,
                end=4.0,
                num_frames=96,
                type=ShotType.LIPSYNC,
                transition_in="blend",
                audio_slice=AudioSlice(
                    path="assets/audio/s002.wav", start=1.5, end=5.0, head_handle=0.5
                ),
                video=AssetState(
                    status=AssetStatus.PASSED,
                    selected_attempt=1,
                    attempts_allowed=2,
                    attempts=[
                        Attempt(
                            number=1,
                            strategy=RetryStrategy.INITIAL,
                            seed=2,
                            prompt="s002",
                            path=s1_rel,
                            actual_fps=24.0,
                            qc=QCReport(passed=True, score=0.9),
                        )
                    ],
                ),
                review=Review(decision=ReviewDecision.APPROVED),
            ),
        ],
    )
    proj.save_manifest(manifest)

    last_uploaded: list[Path] = []

    class _EchoClient(_SerialStubClient):
        def upload(self, path: Path) -> str:
            last_uploaded.append(Path(path))
            return super().upload(path)

        def run(self, graph: dict[str, Any], output: Any, destination: Path) -> Path:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(last_uploaded[-1].read_bytes())
            return destination

    upscale.upscale_videos(
        proj,
        manifest,
        _EchoClient(_Probe(), b""),  # type: ignore[arg-type]
        tpl,
        width=128,
        height=128,
        max_concurrency=1,
    )

    w0 = manifest.shots[0].video.upscaled_window
    w1 = manifest.shots[1].video.upscaled_window
    assert w0 is not None and w0.source_fps == pytest.approx(12.0) and w0.frames < 60
    assert w1 is not None and w1.source_fps == pytest.approx(24.0) and w1.frames == 52  # 48 + 2 + 2

    # Ensure s001's trimmed tail kept enough room for s002's auto blend dissolve.
    draft_mp4 = root / "output" / "draft.mp4"
    final_mp4 = root / "output" / "final.mp4"
    assemble.assemble(proj, manifest, draft_mp4, force=True, draft=True, width=128, height=128)
    assemble.assemble(proj, manifest, final_mp4, force=True, draft=False, width=128, height=128)

    draft_frames = _decode_rgb_frames(draft_mp4)
    final_frames = _decode_rgb_frames(final_mp4)
    assert len(draft_frames) == len(final_frames) == 96
    max_mad = float(
        np.abs(draft_frames.astype(np.int16) - final_frames.astype(np.int16))
        .mean(axis=(1, 2, 3))
        .max()
    )
    assert max_mad < 2.5


@needs_ffmpeg
def test_upscaled_window_stale_containment_fallback_and_mix_tail_extension(
    tmp_path: Path,
) -> None:
    """Stale windows fall back safely to untrimmed source; mix tail extension is reserved."""
    from mvdirector import assemble
    from mvdirector.config import ProjectConfig, VideoConfig
    from mvdirector.models import (
        AssetState,
        AssetStatus,
        Attempt,
        AudioSlice,
        Manifest,
        QCReport,
        RetryStrategy,
        Review,
        ReviewDecision,
        Shot,
        ShotType,
        UpscaleWindow,
        VisualBible,
    )
    from mvdirector.project import Project

    root = tmp_path / "proj_stale_and_mix"
    mix_path = root / "inputs" / "mix.wav"
    # 2.15s mix vs 2.0s shot -> 0.15s shortfall triggers +4 extra_tail_frames on the last shot.
    _write_silent_wav(mix_path, duration=2.15)

    cfg = ProjectConfig(
        title="Mix Tail & Stale Window",
        inputs={"mix": "inputs/mix.wav"},
        video=VideoConfig(width=128, height=128, fps=24),
    )
    cfg.upscale.trim_handles = True
    cfg.upscale.trim_margin_frames = 2
    proj = Project(root, cfg)

    vid_rel = "assets/videos/s001_v01.mp4"
    up_rel = "assets/videos/s001_v01_upscaled.mp4"
    _make_encoded_counter_clip(proj.path(vid_rel), fps=24, num_frames=96, base_rgb=(180, 90, 90))
    _make_encoded_counter_clip(proj.path(up_rel), fps=24, num_frames=40, base_rgb=(180, 90, 90))

    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=2.0,
        num_frames=96,
        type=ShotType.PERFORMANCE,
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=3.0, head_handle=0.5),
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts_allowed=2,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="s001",
                    path=vid_rel,
                    qc=QCReport(passed=True, score=0.9),
                )
            ],
            upscaled_path=up_rel,
            upscaled_from_attempt=1,
            # Stale window starts at frame 20 (after needed frame 12) and ends at 60.
            upscaled_window=UpscaleWindow(
                start_frame=20, frames=40, margin_head=0, margin_tail=0, source_fps=24.0
            ),
        ),
        review=Review(decision=ReviewDecision.APPROVED),
    )
    manifest = Manifest(
        title="Mix Tail & Stale Window",
        duration=2.0,
        fps=24,
        visual_bible=VisualBible(concept="c", style="s", palette="p", lighting="l"),
        shots=[shot],
    )

    # 1. plan_upscale_windows must reserve the +4 mix tail frames (48 + 4 = 52 played + 2 + 2 = 56).
    source_infos = {"s001": media.probe(proj.path(vid_rel))}
    windows = assemble.plan_upscale_windows(proj, manifest, source_infos, force=True)
    win = windows["s001"]
    assert win is not None
    assert win.start_frame == 10  # 12 - 2
    assert win.frames == 56  # (48 + 4 mix tail) + 2 head + 2 tail

    # 2. Stale upscaled_window starting after needed_start falls back to untrimmed raw source.
    plan = assemble.plan_clips(proj, manifest, force=True, draft=False)[0]
    assert plan.source == proj.path(vid_rel)

    # 3. Stale upscaled_window ending before needed_end also falls back to untrimmed raw source.
    shot.video.upscaled_window = UpscaleWindow(
        start_frame=10, frames=40, margin_head=2, margin_tail=0, source_fps=24.0
    )
    plan2 = assemble.plan_clips(proj, manifest, force=True, draft=False)[0]
    assert plan2.source == proj.path(vid_rel)


def test_qa_audit_adversarial_windows_ntsc_and_120_shot_stress(tmp_path: Path) -> None:
    """Adversarial window checks, NTSC cross-rate precision, path traversal, and 120-shot load."""
    import time
    from fractions import Fraction

    from mvdirector import assemble
    from mvdirector.config import ProjectConfig, VideoConfig
    from mvdirector.errors import ConfigError
    from mvdirector.models import (
        Analysis,
        AssetState,
        AssetStatus,
        Attempt,
        AudioSlice,
        ContinuityMode,
        Manifest,
        QCReport,
        RetryStrategy,
        Review,
        ReviewDecision,
        Shot,
        ShotType,
        UpscaleWindow,
        VisualBible,
    )
    from mvdirector.project import Project

    # 1. Malformed / model_construct UpscaleWindow values fall back safely to untrimmed source.
    raw_src = tmp_path / "raw.mp4"
    up_src = tmp_path / "up.mp4"
    raw_src.write_bytes(b"0" * 128)
    up_src.write_bytes(b"1" * 128)
    base_plan = assemble.ClipPlan(
        shot_id="s001",
        frames=48,
        source=raw_src,
        is_video=True,
        head_handle=0.5,
        tail_handle=0.5,
    )
    bad_windows = [
        UpscaleWindow.model_construct(
            start_frame=-5, frames=60, margin_head=0, margin_tail=0, source_fps=24.0
        ),
        UpscaleWindow.model_construct(
            start_frame=0, frames=0, margin_head=0, margin_tail=0, source_fps=24.0
        ),
        UpscaleWindow.model_construct(
            start_frame=True, frames=60, margin_head=0, margin_tail=0, source_fps=24.0
        ),
        UpscaleWindow.model_construct(
            start_frame=0, frames=60, margin_head=0, margin_tail=0, source_fps=float("nan")
        ),
    ]
    for bad_win in bad_windows:
        out_plan = assemble._apply_upscaled_window_to_plan(
            base_plan, up_src, bad_win, Fraction(24, 1)
        )
        assert out_plan is base_plan

    # 2. Non-contiguous multi-span window and NTSC 23.976 on integer 24 fps timeline.
    multi = assemble._window_from_frame_spans(
        [(0.5, False, 24), (2.5, False, 24)],
        fps=Fraction(24, 1),
        source_fps=23.976,
        clip_frames=140,
        margin_frames=2,
    )
    assert multi is not None
    assert multi.start_frame <= 10
    assert multi.start_frame + multi.frames >= 86
    # Verify boolean / NaN span inputs are ignored safely.
    assert (
        assemble._window_from_frame_spans(
            [(float("nan"), False, True), (0.5, False, 0)],  # type: ignore[list-item]
            fps=Fraction(24, 1),
            source_fps=24.0,
            clip_frames=100,
            margin_frames=2,
        )
        is None
    )

    # 3. Path traversal in upscaled_path is rejected by project confinement.
    root = tmp_path / "proj_sec"
    cfg = ProjectConfig(
        title="Security",
        video=VideoConfig(width=128, height=128, fps=24, assembly_intercut=True),
    )
    proj = Project(root, cfg)
    evil_shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=2.0,
        num_frames=72,
        type=ShotType.PERFORMANCE,
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=2.5, head_handle=0.25),
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts_allowed=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path="assets/videos/s001_v01.mp4",
                    qc=QCReport(passed=True, score=0.9),
                )
            ],
            upscaled_path="../../etc/passwd",
            upscaled_from_attempt=1,
        ),
        review=Review(decision=ReviewDecision.APPROVED),
    )
    evil_manifest = Manifest(
        title="Security",
        duration=2.0,
        fps=24,
        visual_bible=VisualBible(concept="c", style="s", palette="p", lighting="l"),
        shots=[evil_shot],
    )
    with pytest.raises(ConfigError):
        assemble.plan_clips(proj, evil_manifest, force=True, draft=False)
    with pytest.raises(ConfigError):
        assemble._apply_upscaled_sources(
            assemble.plan_clips(proj, evil_manifest, force=True, draft=True),
            proj,
            evil_manifest,
            Fraction(24, 1),
        )

    # 4. 120-shot stress test: mixed 12/16/24/30 fps, intercut runs, xfade transitions, CONTINUE.
    stress_root = tmp_path / "proj_stress"
    stress_cfg = ProjectConfig(
        title="Stress120",
        video=VideoConfig(
            width=128,
            height=128,
            fps=24,
            transition="blend",
            transition_seconds=0.25,
            assembly_intercut=True,
            assembly_intercut_min_intensity=0.70,
            assembly_intercut_anticipation_frames=1,
        ),
    )
    stress_cfg.upscale.trim_handles = True
    stress_cfg.upscale.trim_margin_frames = 3
    stress_proj = Project(stress_root, stress_cfg)
    fps_cycle = (12.0, 16.0, 24.0, 30.0)
    trans_cycle = ("cut", "blend", "whip", "flash")
    shots: list[Shot] = []
    source_infos: dict[str, media.MediaInfo | None] = {}
    t = 0.0
    for idx in range(120):
        dur = 2.0 if idx % 3 else 3.0
        src_fps = fps_cycle[idx % len(fps_cycle)]
        clip_frames = round(5.5 * src_fps)
        sid = f"s{idx + 1:03d}"
        is_lipsync = idx % 7 == 0
        is_continue = idx > 0 and idx % 11 == 0 and not is_lipsync
        shots.append(
            Shot(
                id=sid,
                index=idx,
                start=t,
                end=t + dur,
                num_frames=round((dur + 1.5) * 24),
                type=ShotType.LIPSYNC if is_lipsync else ShotType.PERFORMANCE,
                section=f"sec_{idx // 12}",
                setting=f"set_{idx // 6}",
                intensity=0.90 if (idx // 6) % 2 == 0 else 0.45,
                continuity=ContinuityMode.CONTINUE if is_continue else ContinuityMode.CUT,
                transition_in=trans_cycle[idx % len(trans_cycle)],
                audio_slice=AudioSlice(
                    path=f"assets/audio/{sid}.wav",
                    start=max(0.0, t - 0.5),
                    end=t + dur + 1.0,
                    head_handle=0.0 if is_continue else 0.5,
                ),
                video=AssetState(
                    status=AssetStatus.PASSED,
                    selected_attempt=1,
                    attempts_allowed=1,
                    attempts=[
                        Attempt(
                            number=1,
                            strategy=RetryStrategy.INITIAL,
                            seed=idx + 1,
                            prompt="p",
                            path=f"assets/videos/{sid}_v01.mp4",
                            actual_fps=src_fps,
                            qc=QCReport(passed=True, score=0.9),
                        )
                    ],
                ),
                review=Review(decision=ReviewDecision.APPROVED),
            )
        )
        source_infos[sid] = media.MediaInfo(
            duration=clip_frames / src_fps,
            width=128,
            height=128,
            fps=src_fps,
            nb_frames=clip_frames,
            has_audio=False,
        )
        t += dur

    stress_analysis = Analysis(
        duration=t,
        tempo_bpm=120.0,
        beats=[0.5 * k for k in range(1, int(t * 2))],
        bars=[2.0 * k for k in range(int(t // 2))],
        bar_intensity=[0.85] * int(t // 2),
        vocal_windows=[],
    )
    stress_proj.save_analysis(stress_analysis)
    stress_manifest = Manifest(
        title="Stress120",
        duration=t,
        fps=24,
        visual_bible=VisualBible(concept="c", style="s", palette="p", lighting="l"),
        shots=shots,
    )

    t0 = time.monotonic()
    windows = assemble.plan_upscale_windows(
        stress_proj, stress_manifest, source_infos, force=True, margin_frames=3
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"120-shot plan_upscale_windows took too long: {elapsed:.2f}s"
    assert len(windows) == 120
    trimmed_count = 0
    for s in shots:
        win = windows[s.id]
        info = source_infos[s.id]
        assert info is not None and info.nb_frames is not None
        if win is not None:
            trimmed_count += 1
            assert 0 <= win.start_frame < win.start_frame + win.frames <= info.nb_frames
            assert win.frames >= assemble._MIN_TRIMMED_UPSCALE_FRAMES
            assert info.nb_frames - win.frames >= assemble._MIN_TRIM_SAVED_FRAMES
    assert trimmed_count == 120, f"Expected all 120 shots trimmed, got {trimmed_count}"


def test_pre_upscale_windows_cover_coverage_group_intercuts_without_assembly_intercut(
    tmp_path: Path,
) -> None:
    """Coverage groups intercut at assembly even with assembly_intercut off and no analysis.

    Regression: pre-upscale planning only simulated intercutting when ``assembly_intercut`` was
    on, so coverage sub-clips fell outside the trimmed windows and assembled from the raw,
    non-upscaled source.
    """
    from mvdirector import assemble
    from mvdirector.config import ProjectConfig, VideoConfig
    from mvdirector.models import (
        AssetState,
        AssetStatus,
        Attempt,
        AudioSlice,
        Manifest,
        QCReport,
        RetryStrategy,
        Review,
        ReviewDecision,
        Shot,
        ShotType,
        VisualBible,
    )
    from mvdirector.project import Project

    root = tmp_path / "proj_coverage_windows"
    cfg = ProjectConfig(
        title="Coverage Windows",
        video=VideoConfig(width=128, height=128, fps=24, transition="cut"),
    )
    assert cfg.video.assembly_intercut is False
    cfg.upscale.trim_handles = True
    cfg.upscale.trim_margin_frames = 0
    proj = Project(root, cfg)
    assert not (root / "analysis.json").exists()

    shots: list[Shot] = []
    for idx in range(3):
        sid = f"s{idx + 1:03d}"
        start = 2.0 * idx
        vid_rel = f"assets/videos/{sid}_v01.mp4"
        _make_encoded_counter_clip(
            proj.path(vid_rel), fps=24, num_frames=72, base_rgb=(60 + 60 * idx, 90, 90)
        )
        shots.append(
            Shot(
                id=sid,
                index=idx,
                start=start,
                end=start + 2.0,
                num_frames=72,
                type=ShotType.BROLL,
                section="Chorus 1",
                intensity=0.95,
                coverage_group="cov_001",
                coverage_cut_times=[1.0, 2.0, 3.0, 4.0, 5.0] if idx == 0 else [],
                audio_slice=AudioSlice(
                    path=f"assets/audio/{sid}.wav",
                    start=max(0.0, start - 0.5),
                    end=start + 2.5,
                    head_handle=min(0.5, start),
                ),
                video=AssetState(
                    status=AssetStatus.PASSED,
                    selected_attempt=1,
                    attempts_allowed=2,
                    attempts=[
                        Attempt(
                            number=1,
                            strategy=RetryStrategy.INITIAL,
                            seed=idx + 1,
                            prompt=sid,
                            path=vid_rel,
                            qc=QCReport(passed=True, score=0.9),
                        )
                    ],
                ),
                review=Review(decision=ReviewDecision.APPROVED),
            )
        )
    # A trailing non-coverage shot so the group is not the closing finale.
    shots.append(
        shots[0].model_copy(
            update={
                "id": "s004",
                "index": 3,
                "start": 6.0,
                "end": 8.0,
                "coverage_group": None,
                "coverage_cut_times": [],
                "audio_slice": AudioSlice(
                    path="assets/audio/s004.wav", start=5.5, end=8.5, head_handle=0.5
                ),
            }
        )
    )
    manifest = Manifest(
        title="Coverage Windows",
        duration=8.0,
        fps=24,
        visual_bible=VisualBible(concept="c", style="s", palette="p", lighting="l"),
        shots=shots,
    )
    rate = assemble.effective_frame_rate(manifest, cfg.video)
    raw_plans = assemble.plan_clips(proj, manifest, force=True, draft=True)
    sub_plans = assemble.intercut_plans(raw_plans, manifest, None, fps_rate=rate)
    assert len(sub_plans) > len(raw_plans), "coverage group should intercut without analysis"
    borrowed = [p for p in sub_plans if (p.source_shot_id or p.shot_id) != p.shot_id]
    assert borrowed, "expected sub-clips sourced from another coverage take"

    source_infos = {s.id: media.probe(proj.path(s.video.attempts[0].path)) for s in shots}
    windows = assemble.plan_upscale_windows(proj, manifest, source_infos, force=True)
    upscaled = Path("upscaled.mp4")
    for plan in sub_plans:
        parent = plan.source_shot_id or plan.shot_id
        win = windows.get(parent)
        rebased = assemble._apply_upscaled_window_to_plan(plan, upscaled, win, rate)
        assert rebased.source == upscaled, (
            f"{plan.shot_id} (from {parent}) falls outside its upscale window {win}"
        )


@needs_ffmpeg
@pytest.mark.parametrize(
    ("aspect_label", "src_w", "src_h", "out_w", "out_h"),
    [
        ("16x9", 160, 90, 320, 180),
        ("9x16", 90, 160, 180, 320),
    ],
    ids=["landscape-16x9", "vertical-9x16"],
)
def test_e2e_multi_take_coverage_mandatory_slice_before_vsr_and_assembly_sync(
    tmp_path: Path,
    aspect_label: str,
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
) -> None:
    """E2E: coverage takes slice before VSR even with trim_handles=False across 16:9 & 9:16."""
    import numpy as np

    from mvdirector import assemble
    from mvdirector.config import ProjectConfig, VideoConfig
    from mvdirector.models import (
        Analysis,
        AssetState,
        AssetStatus,
        Attempt,
        AudioSlice,
        Manifest,
        QCReport,
        RetryStrategy,
        Review,
        ReviewDecision,
        Shot,
        ShotType,
        VisualBible,
    )
    from mvdirector.planning.coverage import apply_multi_take_coverage
    from mvdirector.project import Project

    root = tmp_path / f"proj_cov_e2e_{aspect_label}"
    mix_path = root / "inputs" / "mix.wav"
    total_dur = 12.6
    _write_silent_wav(mix_path, duration=total_dur)

    # Deliberately leave upscale.trim_handles=False (mvdirector default) to verify the mandatory
    # slice-before-VSR guard for multi-take coverage takes!
    cfg = ProjectConfig(
        title=f"Coverage E2E {aspect_label}",
        inputs={"mix": "inputs/mix.wav"},
        video=VideoConfig(
            width=out_w,
            height=out_h,
            fps=24,
            transition="cut",
            multi_take_coverage=True,
            multi_take_max_seconds=3.5,
            handle_seconds=0.25,
            assembly_intercut=True,
            assembly_intercut_min_intensity=0.70,
            assembly_intercut_anticipation_frames=1,
        ),
    )
    assert cfg.upscale.trim_handles is False
    cfg.upscale.trim_margin_frames = 2
    proj = Project(root, cfg)
    (root / "workflows").mkdir(parents=True, exist_ok=True)
    write_upscale_workflow(proj)
    cfg.comfy.workflows["upscale"] = "upscale.bindings.json"
    tpl = load_templates(proj, ["upscale"])["upscale"]

    analysis = Analysis(
        duration=total_dur,
        tempo_bpm=128.0,
        beats=[round(0.46875 * k, 4) for k in range(1, 27)],
        bars=[round(1.875 * k, 4) for k in range(7)],
        bar_intensity=[0.45, 0.92, 0.92, 0.92, 0.92, 0.92, 0.40],
        vocal_windows=[],
    )
    proj.save_analysis(analysis)

    def _raw(idx: int, s: float, e: float, sec: str, stype: ShotType, inten: float) -> Shot:
        sid = f"s{idx:03d}"
        return Shot(
            id=sid,
            index=idx - 1,
            start=s,
            end=e,
            section=sec,
            setting="Stage",
            type=stype,
            intensity=inten,
            audio_slice=AudioSlice(
                path=f"assets/audio_slices/{sid}.wav", start=s, end=e, head_handle=0.0
            ),
            num_frames=round((e - s) * 24),
        )

    raw_shots = [
        _raw(1, 0.0, 3.0, "Verse 1", ShotType.LIPSYNC, 0.45),
        _raw(2, 3.0, 4.1, "Chorus 1", ShotType.PERFORMANCE, 0.92),
        _raw(3, 4.1, 5.2, "Chorus 1", ShotType.PERFORMANCE, 0.92),
        _raw(4, 5.2, 6.3, "Chorus 1", ShotType.PERFORMANCE, 0.92),
        _raw(5, 6.3, 7.4, "Chorus 1", ShotType.PERFORMANCE, 0.92),
        _raw(6, 7.4, 8.5, "Chorus 1", ShotType.PERFORMANCE, 0.92),
        _raw(7, 8.5, 9.6, "Chorus 1", ShotType.PERFORMANCE, 0.92),
        _raw(8, 9.6, total_dur, "Outro", ShotType.BROLL, 0.40),
    ]
    cov_shots = apply_multi_take_coverage(raw_shots, cfg.video, analysis=analysis, fps_rate=24)
    assert len(cov_shots) == 4  # 1 lipsync + 2 coverage takes (3.3s each) + 1 outro

    # Encode 5.0s (120-frame) raw clips for every shot (simulating billing-floor + handle surplus).
    palette = [(210, 50, 50), (40, 195, 70), (50, 90, 220), (210, 175, 45)]
    ready_shots: list[Shot] = []
    for idx, shot in enumerate(cov_shots):
        vid_rel = f"assets/videos/{shot.id}_v01.mp4"
        _make_encoded_counter_clip(
            proj.path(vid_rel),
            fps=24,
            num_frames=120,
            base_rgb=palette[idx % len(palette)],
            width=src_w,
            height=src_h,
        )
        ready_shots.append(
            shot.model_copy(
                update={
                    "video": AssetState(
                        status=AssetStatus.PASSED,
                        selected_attempt=1,
                        attempts_allowed=2,
                        attempts=[
                            Attempt(
                                number=1,
                                strategy=RetryStrategy.INITIAL,
                                seed=idx + 1,
                                prompt=shot.id,
                                path=vid_rel,
                                qc=QCReport(passed=True, score=0.92),
                            )
                        ],
                    ),
                    "review": Review(decision=ReviewDecision.APPROVED),
                }
            )
        )
    manifest = Manifest(
        title=f"Coverage E2E {aspect_label}",
        duration=total_dur,
        fps=24,
        visual_bible=VisualBible(concept="c", style="s", palette="p", lighting="l"),
        shots=ready_shots,
    )
    proj.save_manifest(manifest)

    uploaded_frame_counts: dict[str, int] = {}
    last_uploaded: list[Path] = []

    class _ScaleUpscalerStub(_SerialStubClient):
        def upload(self, path: Path) -> str:
            p = Path(path)
            last_uploaded.append(p)
            info = media.probe(p)
            shot_key = p.stem.split("_")[0]
            uploaded_frame_counts[shot_key] = info.nb_frames or 0
            return super().upload(p)

        def run(self, graph: dict[str, Any], output: Any, destination: Path) -> Path:
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Perform real FFmpeg 2x scale to target out_w x out_h preserving exact frame count.
            media.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-i",
                    str(last_uploaded[-1].resolve()),
                    "-vf",
                    f"scale={out_w}:{out_h}:flags=lanczos",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "10",
                    "-pix_fmt",
                    "yuv420p",
                    "-an",
                    str(destination.resolve()),
                ]
            )
            return destination

    upscale.upscale_videos(
        proj,
        manifest,
        _ScaleUpscalerStub(_Probe(), b""),  # type: ignore[arg-type]
        tpl,
        width=out_w,
        height=out_h,
        max_concurrency=1,
    )

    # Coverage takes (s002, s003) MUST be sliced before VSR (< 120 raw frames) even though
    # trim_handles=False; standalone non-coverage shots (s001, s004) stay untrimmed (120f).
    cov_ids = [s.id for s in manifest.shots if s.coverage_group is not None]
    assert len(cov_ids) == 2
    for s in manifest.shots:
        if s.id in cov_ids:
            assert s.video.upscaled_window is not None
            assert uploaded_frame_counts[s.id] == s.video.upscaled_window.frames
            assert uploaded_frame_counts[s.id] < 90, (
                f"Coverage take {s.id} upscaled too many frames: {uploaded_frame_counts[s.id]}"
            )
        else:
            assert s.video.upscaled_window is None
            assert uploaded_frame_counts[s.id] == 120

    # Assemble both draft (raw) and final (pre-sliced upscaled) and compare frame-for-frame.
    draft_mp4 = root / "output" / "draft.mp4"
    final_mp4 = root / "output" / "final.mp4"
    assemble.assemble(proj, manifest, draft_mp4, force=True, draft=True, width=out_w, height=out_h)
    assemble.assemble(proj, manifest, final_mp4, force=True, draft=False, width=out_w, height=out_h)

    expected_frames = round(total_dur * 24)
    final_info = media.probe(final_mp4)
    assert final_info.width == out_w and final_info.height == out_h
    assert final_info.has_audio is True
    assert abs(final_info.duration - total_dur) < 0.06

    draft_frames = _decode_rgb_frames(draft_mp4, width=out_w, height=out_h)
    final_frames = _decode_rgb_frames(final_mp4, width=out_w, height=out_h)
    assert len(draft_frames) == len(final_frames) == expected_frames
    max_mad = float(
        np.abs(draft_frames.astype(np.int16) - final_frames.astype(np.int16))
        .mean(axis=(1, 2, 3))
        .max()
    )
    assert max_mad < 3.5, f"Draft vs pre-sliced upscaled RGB mismatch: max_mad={max_mad:.2f}"


@needs_ffmpeg
def test_disjoint_segment_pre_vsr_slicing_and_zero_frame_skip_guard(tmp_path: Path) -> None:
    """Disjoint spans upscale ONLY used segments (zero middle-gap VSR); 0-frame takes skip."""
    import numpy as np
    from pydantic import ValidationError

    from mvdirector import assemble
    from mvdirector.config import ProjectConfig, VideoConfig
    from mvdirector.models import (
        Analysis,
        AssetState,
        AssetStatus,
        Attempt,
        AudioSlice,
        CutFeatures,
        Manifest,
        QCReport,
        RetryStrategy,
        Review,
        ReviewDecision,
        Shot,
        ShotType,
        UpscaleSegment,
        UpscaleWindow,
        VisualBible,
    )
    from mvdirector.project import Project

    # 1. Verify UpscaleWindow.segments strict invariants reject malformed segment layouts.
    with pytest.raises(ValidationError):
        UpscaleWindow(
            start_frame=0,
            frames=48,
            source_fps=24.0,
            segments=[
                UpscaleSegment(start_frame=0, frames=24, dest_frame=0),
                UpscaleSegment(start_frame=20, frames=24, dest_frame=24),  # overlaps!
            ],
        )
    with pytest.raises(ValidationError):
        UpscaleWindow(
            start_frame=0,
            frames=48,
            source_fps=24.0,
            segments=[
                UpscaleSegment(start_frame=0, frames=24, dest_frame=0),
                UpscaleSegment(start_frame=60, frames=24, dest_frame=30),  # bad dest_frame
            ],
        )

    # 2. Build a real FFmpeg project where:
    #    - s001 (0..3s) has tail_cutaway_at_seconds=1.5 borrowing the tail of s002 (a 6.0s / 144f
    #      B-roll clip whose own short intercut uses frames [12..36) while the tail cutaway
    #      borrows frames [108..144) -> 72 unused interior frames [36..108) skipped!).
    #    - s003 (last shot, 5..8s) is completely trimmed away by hit_aligned_ending (tail_start=5.0)
    #      so s003 contributes 0 frames and MUST be skipped with 0 VSR calls!
    root = tmp_path / "proj_disjoint_and_skip"
    mix_path = root / "inputs" / "mix.wav"
    _write_silent_wav(mix_path, duration=8.0)

    cfg = ProjectConfig(
        title="Disjoint & Zero-Frame Skip",
        inputs={"mix": "inputs/mix.wav"},
        video=VideoConfig(
            width=128,
            height=128,
            fps=24,
            transition="cut",
            hit_aligned_ending=True,
        ),
    )
    cfg.upscale.trim_handles = True
    cfg.upscale.trim_margin_frames = 0
    proj = Project(root, cfg)
    (root / "workflows").mkdir(parents=True, exist_ok=True)
    write_upscale_workflow(proj)
    cfg.comfy.workflows["upscale"] = "upscale.bindings.json"
    tpl = load_templates(proj, ["upscale"])["upscale"]

    # tail_start=5.0 with strong beat at 5.0 trims s003 (5.0..8.0) completely -> 0 frames used!
    analysis = Analysis(
        duration=8.0,
        tempo_bpm=120.0,
        beats=[0.5 * k for k in range(1, 16)],
        bars=[2.0 * k for k in range(4)],
        bar_intensity=[0.7, 0.8, 0.6, 0.2],
        vocal_windows=[],
        cut_features=CutFeatures(
            tail_start=5.0,
            beat_strength=[0.2] * 9 + [0.95] + [0.1] * 5,
            beat_crash=[0.0] * 15,
            cadences=[5.0],
        ),
    )
    proj.save_analysis(analysis)

    def _ready_shot(
        sid: str,
        idx: int,
        start: float,
        end: float,
        stype: ShotType,
        num_clip_frames: int,
        rgb: tuple[int, int, int],
        *,
        head_h: float = 0.5,
        tail_cutaway_at: float | None = None,
        tail_cutaway_src: str | None = None,
    ) -> Shot:
        vid_rel = f"assets/videos/{sid}_v01.mp4"
        _make_encoded_counter_clip(
            proj.path(vid_rel), fps=24, num_frames=num_clip_frames, base_rgb=rgb
        )
        return Shot(
            id=sid,
            index=idx,
            start=start,
            end=end,
            num_frames=num_clip_frames,
            type=stype,
            section="Chorus" if idx < 2 else "Outro",
            setting="Stage",
            intensity=0.8 if idx < 2 else 0.2,
            tail_cutaway_at_seconds=tail_cutaway_at,
            tail_cutaway_source_shot_id=tail_cutaway_src,
            audio_slice=AudioSlice(
                path=f"assets/audio/{sid}.wav",
                start=max(0.0, start - head_h),
                end=end + 0.5,
                head_handle=head_h,
            ),
            video=AssetState(
                status=AssetStatus.PASSED,
                selected_attempt=1,
                attempts_allowed=2,
                attempts=[
                    Attempt(
                        number=1,
                        strategy=RetryStrategy.INITIAL,
                        seed=idx + 1,
                        prompt=sid,
                        path=vid_rel,
                        qc=QCReport(passed=True, score=0.9),
                    )
                ],
            ),
            review=Review(decision=ReviewDecision.APPROVED),
        )

    # s001 (0..3s) cuts to s002's tail at 1.5s (borrowing 36f from end of s002's 4.0s=96f nominal
    # span, i.e., offset +2.5s = raw frames [72..108)).
    # Meanwhile s002 itself is 3.0..5.0s (Wait: to create a disjoint gap inside s002, let s002 play
    # [0..36) from its own slot at head_h=0.0, and let s001 borrow from s002 at tail offset!).
    # In apply_tail_cutaway_plans: off = (cover.frames - tail_f)/rate when cover.frames >= 2*tail_f.
    # For s002 (3.0..5.0s -> 48f) and tail_f=24f (s001 cut at 2.0s): cover.frames(48) >= 2*24 ->
    # off = 1.0s = 24f. If we instead give s002 a longer 6.0s=144f clip and test disjoint spans
    # directly with _window_from_frame_spans + upscale_videos via s001 cutaway + hit_aligned_ending:
    s001 = _ready_shot(
        "s001",
        0,
        0.0,
        3.0,
        ShotType.LIPSYNC,
        120,
        (210, 50, 50),
        head_h=0.5,
        tail_cutaway_at=2.0,
        tail_cutaway_src="s002",
    )
    s002 = _ready_shot("s002", 1, 3.0, 5.0, ShotType.BROLL, 144, (40, 190, 70), head_h=0.0)
    s003 = _ready_shot("s003", 2, 5.0, 8.0, ShotType.BROLL, 120, (50, 80, 210), head_h=0.5)
    manifest = Manifest(
        title="Disjoint & Zero-Frame Skip",
        duration=8.0,
        fps=24,
        visual_bible=VisualBible(concept="c", style="s", palette="p", lighting="l"),
        shots=[s001, s002, s003],
    )
    proj.save_manifest(manifest)

    # First verify disjoint _window_from_frame_spans skips a 48-frame interior gap cleanly.
    disjoint_win = assemble._window_from_frame_spans(
        [(0.5, False, 24), (3.5, False, 24)],
        fps=24,
        source_fps=24.0,
        clip_frames=144,
        margin_frames=0,
        allow_disjoint=True,
    )
    assert disjoint_win is not None
    assert len(disjoint_win.segments) == 2
    assert disjoint_win.frames == 48  # ONLY 24 + 24 used frames (zero 48-frame gap upscaled!)
    assert disjoint_win.segments[0].start_frame == 12
    assert disjoint_win.segments[0].dest_frame == 0
    assert disjoint_win.segments[1].start_frame == 84
    assert disjoint_win.segments[1].dest_frame == 24

    # Verify upscale_videos skips 0-frame s003 completely AND executes multi-segment VSR cleanly!
    uploaded_by_shot: dict[str, list[int]] = {}
    last_uploaded: list[Path] = []

    class _DisjointEchoClient(_SerialStubClient):
        def upload(self, path: Path) -> str:
            p = Path(path)
            last_uploaded.append(p)
            info = media.probe(p)
            sid = p.stem.split("_")[0]
            uploaded_by_shot.setdefault(sid, []).append(info.nb_frames or 0)
            return super().upload(p)

        def run(self, graph: dict[str, Any], output: Any, destination: Path) -> Path:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(last_uploaded[-1].read_bytes())
            return destination

    upscale.upscale_videos(
        proj,
        manifest,
        _DisjointEchoClient(_Probe(), b""),  # type: ignore[arg-type]
        tpl,
        width=128,
        height=128,
        max_concurrency=1,
    )
    # s003 was trimmed to 0 frames by hit_aligned_ending -> MUST have 0 VSR calls!
    assert "s003" not in uploaded_by_shot
    assert manifest.shots[2].video.upscaled_path is None

    # Now directly test multi-segment VSR + packed assembly parity on s002 using disjoint_win:
    # Patch plan_upscale_windows to return disjoint_win for s002 and verify upscale_videos
    # runs TWO separate VSR passes of 24 frames each (never uploading the 48 unused middle frames)
    # and _apply_upscaled_window_to_plan rebases BOTH spans frame-exact!
    uploaded_seg_frames: list[int] = []

    class _SegOnlyClient(_SerialStubClient):
        def upload(self, path: Path) -> str:
            p = Path(path)
            last_uploaded.append(p)
            uploaded_seg_frames.append(media.probe(p).nb_frames or 0)
            return super().upload(p)

        def run(self, graph: dict[str, Any], output: Any, destination: Path) -> Path:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(last_uploaded[-1].read_bytes())
            return destination

    orig_plan_windows = upscale.plan_upscale_windows
    try:
        upscale.plan_upscale_windows = lambda *a, **kw: {"s002": disjoint_win}  # type: ignore[assignment]
        upscale.upscale_videos(
            proj,
            manifest,
            _SegOnlyClient(_Probe(), b""),  # type: ignore[arg-type]
            tpl,
            shot_ids=["s002"],
            overwrite=True,
            width=128,
            height=128,
            max_concurrency=1,
        )
    finally:
        upscale.plan_upscale_windows = orig_plan_windows

    assert uploaded_seg_frames == [24, 24]
    up_s2 = proj.path(manifest.shots[1].video.upscaled_path)
    assert media.probe(up_s2).nb_frames == 48  # exact sum of 24 + 24, zero middle gap frames!

    # Compare FFmpeg clip extraction of BOTH disjoint spans from raw 144f vs packed 48f upscaled!
    raw_s2 = proj.path(manifest.shots[1].video.attempts[0].path)
    for span_idx, in_sec in enumerate((0.5, 3.5)):
        raw_plan = assemble.ClipPlan(
            shot_id=f"s002_sp{span_idx}",
            frames=24,
            source=raw_s2,
            is_video=True,
            head_handle=in_sec,
            tail_handle=0.0,
        )
        up_plan = assemble._apply_upscaled_window_to_plan(
            raw_plan, up_s2, disjoint_win, assemble.Fraction(24, 1)
        )
        assert up_plan.source == up_s2
        raw_out = root / f"raw_sp{span_idx}.mp4"
        up_out = root / f"up_sp{span_idx}.mp4"
        media.run(assemble.clip_command(raw_plan, raw_out, 128, 128, 24))
        media.run(assemble.clip_command(up_plan, up_out, 128, 128, 24))
        f_raw = _decode_rgb_frames(raw_out)
        f_up = _decode_rgb_frames(up_out)
        assert len(f_raw) == len(f_up) == 24
        mad = float(
            np.abs(f_raw.astype(np.int16) - f_up.astype(np.int16)).mean(axis=(1, 2, 3)).max()
        )
        assert mad < 2.5, f"Disjoint segment {span_idx} frame mismatch: max_mad={mad:.2f}"

    # Adversarial: corrupted model_construct segments fall back cleanly to raw source.
    bad_seg_win = UpscaleWindow.model_construct(
        start_frame=0,
        frames=48,
        margin_head=0,
        margin_tail=0,
        source_fps=24.0,
        segments=[
            UpscaleSegment.model_construct(start_frame=0, frames=24, dest_frame=0),
            UpscaleSegment.model_construct(start_frame=10, frames=24, dest_frame=24),
        ],
    )
    probe_plan = assemble.ClipPlan(
        shot_id="s002_adv", frames=24, source=raw_s2, is_video=True, head_handle=0.5
    )
    assert (
        assemble._apply_upscaled_window_to_plan(
            probe_plan, up_s2, bad_seg_win, assemble.Fraction(24, 1)
        )
        is probe_plan
    )

    # Adversarial: _concat_upscaled_chunks rejects invalid/non-finite/bool FPS.
    from mvdirector.errors import MediaToolError

    for bad_fps in (0.0, -24.0, float("nan"), float("inf"), 999.0, True):
        with pytest.raises(MediaToolError):
            upscale._concat_upscaled_chunks(
                [raw_s2],
                raw_s2,
                root / "bad_fps.mp4",
                fps=bad_fps,  # type: ignore[arg-type]
                has_audio=False,
            )


@needs_ffmpeg
def test_qa_cross_fps_16fps_disjoint_segments_and_200_shot_coverage_stress(
    tmp_path: Path,
) -> None:
    """QA: 16fps->24fps disjoint-segment VSR parity + 200-shot coverage burst stress."""
    import time

    import numpy as np

    from mvdirector import assemble
    from mvdirector.config import VideoConfig
    from mvdirector.models import AudioSlice, Shot, ShotType
    from mvdirector.planning.coverage import apply_multi_take_coverage

    # 1. Cross-FPS (16fps source on 24fps timeline) disjoint segments: [0.5s..1.5s) & [4.0s..5.0s)
    #    out of a 6.0s (96f @ 16fps) clip -> skips 40 unused middle frames!
    src_16 = tmp_path / "src_16fps.mp4"
    _make_encoded_counter_clip(src_16, fps=16, num_frames=96, base_rgb=(70, 150, 210))
    win_16 = assemble._window_from_frame_spans(
        [(0.5, False, 24), (4.0, False, 24)],
        fps=24,
        source_fps=16.0,
        clip_frames=96,
        margin_frames=2,
        allow_disjoint=True,
    )
    assert win_16 is not None
    assert len(win_16.segments) == 2
    assert win_16.frames < 50  # strictly skips the unused middle gap!

    seg_clips = [
        media.with_window(src_16, tmp_path / "trim_cache", seg.start_frame, seg.frames)
        for seg in win_16.segments
    ]
    packed_16 = tmp_path / "packed_16fps.mp4"
    upscale._concat_upscaled_chunks(seg_clips, src_16, packed_16, fps=16.0, has_audio=False)
    assert media.probe(packed_16).nb_frames == win_16.frames

    for idx, in_sec in enumerate((0.5, 4.0)):
        raw_p = assemble.ClipPlan(
            shot_id=f"c16_{idx}", frames=24, source=src_16, is_video=True, head_handle=in_sec
        )
        up_p = assemble._apply_upscaled_window_to_plan(
            raw_p, packed_16, win_16, assemble.Fraction(24, 1)
        )
        assert up_p.source == packed_16
        raw_out = tmp_path / f"raw16_{idx}.mp4"
        up_out = tmp_path / f"up16_{idx}.mp4"
        media.run(assemble.clip_command(raw_p, raw_out, 128, 128, 24))
        media.run(assemble.clip_command(up_p, up_out, 128, 128, 24))
        f_raw = _decode_rgb_frames(raw_out)
        f_up = _decode_rgb_frames(up_out)
        assert len(f_raw) == len(f_up) == 24
        mad = float(
            np.abs(f_raw.astype(np.int16) - f_up.astype(np.int16)).mean(axis=(1, 2, 3)).max()
        )
        assert mad < 2.5, f"16fps disjoint segment {idx} mismatch: max_mad={mad:.2f}"

    # 2. Stress test: 200 rapid-cut 1.1s shots across alternating sections under 3.5s cap.
    t = 0.0
    stress_shots: list[Shot] = []
    for i in range(200):
        dur = 1.1 if i % 10 != 0 else 2.6
        sec = f"Chorus {(i // 20) + 1}" if dur < 1.8 else f"Verse {(i // 20) + 1}"
        sid = f"s{i + 1:03d}"
        stress_shots.append(
            Shot(
                id=sid,
                index=i,
                start=round(t, 4),
                end=round(t + dur, 4),
                section=sec,
                setting="Main Stage",
                type=ShotType.LIPSYNC if i % 10 == 0 else ShotType.PERFORMANCE,
                intensity=0.92 if dur < 1.8 else 0.45,
                audio_slice=AudioSlice(
                    path=f"assets/audio/{sid}.wav",
                    start=round(t, 4),
                    end=round(t + dur, 4),
                    head_handle=0.0,
                ),
                num_frames=round(dur * 24),
            )
        )
        t = round(t + dur, 4)

    t0 = time.monotonic()
    consolidated = apply_multi_take_coverage(
        stress_shots,
        VideoConfig(
            multi_take_coverage=True,
            multi_take_max_seconds=3.5,
            handle_seconds=0.25,
            transition="cut",
        ),
        fps_rate=24,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"200-shot coverage consolidation too slow: {elapsed:.2f}s"
    assert len(consolidated) < len(stress_shots)
    assert sum(s.duration for s in consolidated) == pytest.approx(t, abs=1e-2)
    for s in consolidated:
        if s.coverage_group is not None:
            assert s.duration <= 3.5 + 1e-4
            assert (s.audio_slice.end - s.audio_slice.start) <= 3.5 + 1e-3
            assert len(s.coverage_cut_times) <= 32
        elif s.type is ShotType.LIPSYNC:
            assert s.coverage_group is None


@needs_ffmpeg
def test_chunked_disjoint_segments_conserve_exact_frame_count_and_insane_fps_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunking a long disjoint segment preserves exact frame counts (zero dest_frame drift)."""
    import numpy as np

    from mvdirector import assemble
    from mvdirector.config import ProjectConfig, VideoConfig
    from mvdirector.models import (
        AssetState,
        AssetStatus,
        Attempt,
        AudioSlice,
        Manifest,
        QCReport,
        RetryStrategy,
        Review,
        ReviewDecision,
        Shot,
        ShotType,
        VisualBible,
    )
    from mvdirector.project import Project

    root = tmp_path / "proj_chunked_disjoint"
    cfg = ProjectConfig(
        title="Chunked Disjoint Segment",
        video=VideoConfig(width=128, height=128, fps=24, transition="cut"),
    )
    cfg.upscale.trim_handles = True
    cfg.upscale.trim_margin_frames = 0
    cfg.upscale.max_chunk_seconds = 1.5
    proj = Project(root, cfg)
    (root / "workflows").mkdir(parents=True, exist_ok=True)
    write_upscale_workflow(proj)
    cfg.comfy.workflows["upscale"] = "upscale.bindings.json"
    tpl = load_templates(proj, ["upscale"])["upscale"]

    # 16fps 200f clip; seg0 = 97f (6.0625s -> 5 chunks under 1.5s), gap = 47f, seg1 = 24f.
    # Timestamp-based _split_chunk previously drifted +2f on seg0 and shifted seg1 out of sync.
    vid_rel = "assets/videos/s001_v01.mp4"
    raw_src = proj.path(vid_rel)
    _make_encoded_counter_clip(raw_src, fps=16, num_frames=200, base_rgb=(60, 140, 210))
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=12.5,
        num_frames=200,
        type=ShotType.BROLL,
        section="Chorus",
        setting="Stage",
        intensity=0.85,
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=12.5, head_handle=0.0),
        video=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts_allowed=2,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="s001",
                    path=vid_rel,
                    qc=QCReport(passed=True, score=0.9),
                )
            ],
        ),
        review=Review(decision=ReviewDecision.APPROVED),
    )
    manifest = Manifest(
        title="Chunked Disjoint Segment",
        duration=12.5,
        fps=24,
        visual_bible=VisualBible(concept="c", style="s", palette="p", lighting="l"),
        shots=[shot],
    )
    proj.save_manifest(manifest)

    # Spans on 16fps clip: [0..97) (~144 timeline frames @ 24fps) and [144..168) (9.0s, 36f).
    disjoint_win = assemble._window_from_frame_spans(
        [(0.0, False, 144), (9.0, False, 36)],
        fps=24,
        source_fps=16.0,
        clip_frames=200,
        margin_frames=0,
        allow_disjoint=True,
    )
    assert disjoint_win is not None and len(disjoint_win.segments) == 2
    assert disjoint_win.segments[0].frames == 97

    uploaded_counts: list[int] = []
    last_uploaded: list[Path] = []

    class _ChunkEchoClient(_SerialStubClient):
        def upload(self, path: Path) -> str:
            p = Path(path)
            last_uploaded.append(p)
            uploaded_counts.append(media.probe(p).nb_frames or 0)
            return super().upload(p)

        def run(self, graph: dict[str, Any], output: Any, destination: Path) -> Path:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(last_uploaded[-1].read_bytes())
            return destination

    monkeypatch.setattr(upscale, "plan_upscale_windows", lambda *a, **kw: {"s001": disjoint_win})
    # Also verify an insane probed chunk FPS (> _MAX_SANE_FPS) falls back cleanly to job.source_fps.
    real_probe_info = upscale._probe_info

    def _corrupt_chunk_probe(path: Path) -> media.MediaInfo | None:
        info = real_probe_info(path)
        if info is not None and path.name.startswith("chunk_") and path.name.endswith("_out.mp4"):
            return media.MediaInfo(
                duration=info.duration,
                width=info.width,
                height=info.height,
                fps=1000.0,
                has_audio=info.has_audio,
                nb_frames=info.nb_frames,
            )
        return info

    monkeypatch.setattr(upscale, "_probe_info", _corrupt_chunk_probe)
    upscale.upscale_videos(
        proj,
        manifest,
        _ChunkEchoClient(_Probe(), b""),  # type: ignore[arg-type]
        tpl,
        width=128,
        height=128,
        max_concurrency=1,
    )

    assert len(uploaded_counts) > 2
    assert sum(uploaded_counts) == disjoint_win.frames
    up_path = proj.path(manifest.shots[0].video.upscaled_path)
    assert media.probe(up_path).nb_frames == disjoint_win.frames

    # Segment 1 must remain frame-exact (zero shift from chunked segment 0).
    raw_p1 = assemble.ClipPlan(
        shot_id="s001_seg1", frames=36, source=raw_src, is_video=True, head_handle=9.0
    )
    up_p1 = assemble._apply_upscaled_window_to_plan(
        raw_p1, up_path, disjoint_win, assemble.Fraction(24, 1)
    )
    assert up_p1.source == up_path
    r_out = root / "raw_seg1.mp4"
    u_out = root / "up_seg1.mp4"
    media.run(assemble.clip_command(raw_p1, r_out, 128, 128, 24))
    media.run(assemble.clip_command(up_p1, u_out, 128, 128, 24))
    f_raw = _decode_rgb_frames(r_out)
    f_up = _decode_rgb_frames(u_out)
    assert len(f_raw) == len(f_up) == 36
    mad = float(np.abs(f_raw.astype(np.int16) - f_up.astype(np.int16)).mean(axis=(1, 2, 3)).max())
    assert mad < 2.5, f"Chunked disjoint segment 1 drifted out of sync: max_mad={mad:.2f}"
