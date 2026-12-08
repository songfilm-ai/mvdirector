# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Phase 3 GPU compute & transport optimizations for mvdirector."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mvdirector import api, media
from mvdirector.config import ComfyConfig
from mvdirector.generation import upscale
from mvdirector.generation.runner import RunBudget, ShotRunner, load_templates
from mvdirector.models import AssetKind, ContinuityMode
from tests.conftest import needs_ffmpeg, write_upscale_workflow
from tests.test_upscale_concurrency import _Probe, _ready_shots, _StubClient


def test_sort_batch_for_cache_defaults_true() -> None:
    assert ComfyConfig().sort_batch_for_cache is True


def test_sort_batch_for_cache_applies_to_wave_1_and_beyond(
    project, analysis, sample_png, sample_mp4
) -> None:
    """Wave 1+ shots in a sequential run should also be cache-sorted when enabled."""
    manifest, _ = _ready_shots(project, analysis, sample_png, sample_mp4)
    # Keep 4 shots: s0 & s2 are CUT roots (wave 0), s1 & s3 CONTINUE from them (wave 1).
    shots = manifest.shots[:4]
    shots[0].continuity = ContinuityMode.CUT
    shots[1].continuity = ContinuityMode.CONTINUE
    shots[1].setting = "z_room"
    shots[2].continuity = ContinuityMode.CUT
    shots[3].continuity = ContinuityMode.CONTINUE
    shots[3].setting = "a_room"
    manifest.shots = shots
    project.save_manifest(manifest)

    seen_waves: list[list[str]] = []
    project.config.comfy.sort_batch_for_cache = True
    project.config.comfy.max_concurrency = 1

    class _DummyComfy:
        def free_memory(self) -> None:
            pass

    runner = ShotRunner(
        project=project,
        manifest=manifest,
        comfy=_DummyComfy(),  # type: ignore[arg-type]
        templates={},
        gates=None,  # type: ignore[arg-type]
        policy=None,  # type: ignore[arg-type]
        budget=RunBudget(10),
    )
    orig_sort = runner._sort_for_cache

    def _spy_sort(wave_shots: list[Any], *args: Any, **kwargs: Any) -> list[Any]:
        seen_waves.append([s.id for s in wave_shots])
        return orig_sort(wave_shots, *args, **kwargs)

    runner._sort_for_cache = _spy_sort  # type: ignore[method-assign]
    runner._run_asset = lambda *_a, **_kw: None  # type: ignore[method-assign]

    runner.run([AssetKind.STILL])
    assert len(seen_waves) == 2
    assert set(seen_waves[0]) == {shots[0].id, shots[2].id}
    assert set(seen_waves[1]) == {shots[1].id, shots[3].id}


def test_api_upscale_skips_gpu_lease_when_all_shots_already_upscaled(
    project, analysis, sample_png, sample_mp4
) -> None:
    """When every shot already has a valid upscaled_key, api.upscale must not lease a GPU."""
    manifest, _ = _ready_shots(project, analysis, sample_png, sample_mp4)
    manifest.shots = manifest.shots[:2]
    project.save_manifest(manifest)

    lease_calls = 0
    ping_calls = 0
    probe = _Probe()

    class _CountingClient(_StubClient):
        def ping(self) -> dict[str, Any]:
            nonlocal ping_calls
            ping_calls += 1
            return {"ok": True}

    class _CountingProvider:
        @contextmanager
        def lease(self, _project: Any) -> Iterator[Any]:
            nonlocal lease_calls
            lease_calls += 1
            yield _CountingClient(probe, sample_mp4)

    provider = _CountingProvider()
    first = api.upscale(project, comfy_provider=provider, max_concurrency=1)  # type: ignore[arg-type]
    assert len(first) == 2
    assert lease_calls == 1
    assert ping_calls == 1

    # Second run: every shot already has a valid upscaled_key -> 0 GPU leases & 0 pings.
    second = api.upscale(project, comfy_provider=provider, max_concurrency=1)  # type: ignore[arg-type]
    assert second == []
    assert lease_calls == 1
    assert ping_calls == 1


def test_upscale_deduplicates_identical_uploads_per_client(
    project, analysis, sample_png, sample_mp4
) -> None:
    """Shared reference still/audio inputs across shots should only upload once per client."""
    manifest, _ = _ready_shots(project, analysis, sample_png, sample_mp4)
    manifest.shots = manifest.shots[:3]

    wf_dir = project.root / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    graph = {
        "1": {"class_type": "LoadVideo", "inputs": {"video": "v.mp4"}},
        "2": {"class_type": "LoadImage", "inputs": {"image": "ref.png"}},
        "3": {"class_type": "SaveVideo", "inputs": {"video": ["1", 0]}},
    }
    bindings = {
        "workflow": "upscale_img.api.json",
        "inputs": {
            "video": [{"node": "1", "field": "video"}],
            "image": [{"node": "2", "field": "image"}],
        },
        "required": ["video"],
        "output": {"node": "3", "extensions": [".mp4"]},
    }
    (wf_dir / "upscale_img.api.json").write_text(json.dumps(graph), encoding="utf-8")
    (wf_dir / "upscale_img.bindings.json").write_text(json.dumps(bindings), encoding="utf-8")
    project.config.comfy.workflows["upscale"] = "upscale_img.bindings.json"
    tpl = load_templates(project, ["upscale"])["upscale"]

    # Point all 3 shots at the exact same still image on disk.
    shared_still_path = project.root / "assets" / "shared_still.png"
    shared_still_path.parent.mkdir(parents=True, exist_ok=True)
    shared_still_path.write_bytes(sample_png)
    shared_still = project.rel(shared_still_path)
    for shot in manifest.shots:
        assert shot.still.selected is not None
        shot.still.selected.path = shared_still
    project.save_manifest(manifest)

    uploaded_paths: list[Path] = []
    probe = _Probe()

    class _UploadSpyClient(_StubClient):
        def upload(self, path: Path) -> str:
            uploaded_paths.append(Path(path).resolve())
            return super().upload(path)

    client = _UploadSpyClient(probe, sample_mp4)
    out = upscale.upscale_videos(
        project,
        manifest,
        client,  # type: ignore[arg-type]
        tpl,
        max_concurrency=1,
    )
    assert len(out) == 3
    assert uploaded_paths.count(shared_still_path.resolve()) == 1


@needs_ffmpeg
def test_upscale_parallelizes_chunks_across_pooled_provider_in_order(
    project, analysis, sample_png, sample_mp4, monkeypatch
) -> None:
    """When max_chunk_seconds splits a clip and workers > 1, chunks run concurrently in order."""
    manifest, _ = _ready_shots(project, analysis, sample_png, sample_mp4)
    manifest.shots = manifest.shots[:1]
    write_upscale_workflow(project)
    project.config.comfy.workflows["upscale"] = "upscale.bindings.json"
    project.config.upscale.max_chunk_seconds = 1.0
    tpl = load_templates(project, ["upscale"])["upscale"]
    project.save_manifest(manifest)

    # Pretend the clip is 2.5s so it splits into 3 chunks without waiting on long FFmpeg encodes.
    orig_probe = media.probe

    def _fake_probe(path: Path) -> media.MediaInfo:
        info = orig_probe(path)
        return media.MediaInfo(
            duration=2.5,
            width=info.width,
            height=info.height,
            fps=info.fps or 24.0,
            nb_frames=60,
            has_audio=info.has_audio,
        )

    monkeypatch.setattr(media, "probe", _fake_probe)
    monkeypatch.setattr(
        upscale,
        "_split_chunk",
        lambda src, dst, *_a, **_kw: dst.write_bytes(sample_mp4),
    )

    concat_order: list[str] = []

    def _fake_concat(chunks: list[Path], _src: Path, dst: Path, **_kw: Any) -> Path:
        concat_order.extend(p.name for p in chunks)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(sample_mp4)
        return dst

    monkeypatch.setattr(upscale, "_concat_upscaled_chunks", _fake_concat)

    in_flight = 0
    max_in_flight = 0
    lock = threading.Lock()
    barrier = threading.Barrier(2, timeout=5.0)
    probe = _Probe()

    class _ConcurrentChunkClient(_StubClient):
        def run(self, graph: dict[str, Any], output: Any, destination: Path) -> Path:
            nonlocal in_flight, max_in_flight
            with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                try:
                    barrier.wait()
                except threading.BrokenBarrierError:
                    time.sleep(0.05)
                return super().run(graph, output, destination)
            finally:
                with lock:
                    in_flight -= 1

    class _PooledProvider:
        @contextmanager
        def lease(self, _project: Any) -> Iterator[Any]:
            yield _ConcurrentChunkClient(probe, sample_mp4)

    out = upscale.upscale_videos(
        project,
        manifest,
        None,
        tpl,
        max_concurrency=2,
        comfy_provider=_PooledProvider(),  # type: ignore[arg-type]
    )
    assert len(out) == 1
    assert max_in_flight >= 2
    assert concat_order == ["chunk_000_out.mp4", "chunk_001_out.mp4", "chunk_002_out.mp4"]
