# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Shared fixtures: synthetic audio, a ready-made project and a fake ComfyUI server."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# Cap BLAS/Accelerate/OpenMP/Numba/OpenCV/Torch thread pools unconditionally before importing
# NumPy/SciPy/Numba so parallel pytest workers never oversubscribe local or CI runner cores.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "OPENCV_NUM_THREADS",
    "TORCH_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

# Lower scheduling priority on local developer machines so test runs stay responsive for
# interactive apps without slowing down CI runners.
if hasattr(os, "nice") and os.environ.get("CI", "").strip().lower() not in {"1", "true", "yes"}:
    try:
        _nice_delta = 10 - os.nice(0)
        if _nice_delta > 0:
            os.nice(_nice_delta)
    except OSError:
        pass

# Isolate Numba's on-disk JIT cache per xdist worker (avoids cross-process cache races/segfaults).
# If MVD_NUMBA_SEED_CACHE points to a pre-warmed cache directory (e.g. restored in CI), seed each
# worker's isolated cache directory from it so workers skip cold JIT compilation safely.
if os.environ.get("PYTEST_XDIST_WORKER") and "NUMBA_CACHE_DIR" not in os.environ:
    _worker_numba_dir = os.path.join(tempfile.gettempdir(), f"mvd-numba-cache-{os.getpid()}")
    _seed_cache = os.environ.get("MVD_NUMBA_SEED_CACHE")
    if _seed_cache and os.path.isdir(_seed_cache) and not os.path.exists(_worker_numba_dir):
        try:
            shutil.copytree(_seed_cache, _worker_numba_dir)
        except OSError:
            shutil.rmtree(_worker_numba_dir, ignore_errors=True)
    os.environ["NUMBA_CACHE_DIR"] = _worker_numba_dir

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from mvdirector.config import ProjectConfig  # noqa: E402
from mvdirector.errors import ConfigError, ProjectLocked  # noqa: E402
from mvdirector.models import Analysis, LyricLine, Manifest, TimeSpan  # noqa: E402
from mvdirector.project import Project  # noqa: E402
from mvdirector.qc.factory import QualityGates  # noqa: E402
from mvdirector.qc.image import ImageQC  # noqa: E402
from mvdirector.qc.video import VideoQC  # noqa: E402

# Block heavy optional ML/DSP extras during unit/offline tests so local dev environments with
# optional extras installed match CI's fast deterministic CPU fallbacks (e.g. faster-whisper,
# blind_rt60, mosqito, torchcrepe, silero_vad, beat_this, transformers). Tests that inject fake
# modules via ``monkeypatch.setitem(sys.modules, ...)`` still take precedence over ``meta_path``.
# Set ``MVD_TEST_ALLOW_ML=1`` to opt out.
_OPTIONAL_ML_PACKAGES = frozenset(
    {
        "beat_this",
        "blind_rt60",
        "faster_whisper",
        "mosqito",
        "silero_vad",
        "torchcrepe",
        "transformers",
    }
)


class _OptionalMLBlocker:
    """Block imports of heavy optional ML/DSP packages unless explicitly stubbed in sys.modules."""

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname.split(".", 1)[0] in _OPTIONAL_ML_PACKAGES:
            raise ModuleNotFoundError(f"Blocked optional ML package in tests: {fullname}")
        return None


if os.environ.get("MVD_TEST_ALLOW_ML") != "1":
    if not any(type(f).__name__ == "_OptionalMLBlocker" for f in sys.meta_path):
        sys.meta_path.insert(0, _OptionalMLBlocker())
    if not getattr(importlib.util.find_spec, "_mvd_ml_filtered", False):
        _orig_find_spec = importlib.util.find_spec

        def _filtered_find_spec(name: str, package: str | None = None) -> Any:
            top = name.split(".", 1)[0]
            if top in _OPTIONAL_ML_PACKAGES and name not in sys.modules and top not in sys.modules:
                return None
            return _orig_find_spec(name, package)

        _filtered_find_spec._mvd_ml_filtered = True  # type: ignore[attr-defined]
        importlib.util.find_spec = _filtered_find_spec  # type: ignore[assignment]


def _default_local_xdist_workers() -> int | None:
    """Cap ``pytest -n auto`` locally so full runs leave cores free for interactive apps."""
    if os.environ.get("PYTEST_XDIST_AUTO_NUM_WORKERS", "").strip():
        return None
    if os.environ.get("CI", "").strip().lower() in {"1", "true", "yes"}:
        return None
    cpus = os.cpu_count() or 2
    return max(1, min(4, cpus // 2))


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers(config: pytest.Config) -> int | None:
    del config
    return _default_local_xdist_workers()


TEST_DURATIONS_PATH = Path(__file__).with_name(".test_durations.json")
# Assumed cost of a test missing from the durations file (new tests are usually fast unit tests).
_DEFAULT_TEST_SECONDS = 0.02


def _load_test_durations(path: Path = TEST_DURATIONS_PATH) -> dict[str, float]:
    """Return ``{nodeid: seconds}`` from the committed durations file, or ``{}`` if unusable."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    durations: dict[str, float] = {}
    for key, value in raw.items():
        if isinstance(key, str) and isinstance(value, int | float) and value >= 0:
            durations[key] = float(value)
    return durations


def _assign_shards(nodeids: list[str], total: int, durations: dict[str, float]) -> list[int]:
    """Deterministically assign each test to a shard (0-based), balancing recorded durations.

    Longest-processing-time-first greedy packing: tests are placed heaviest first onto the
    currently lightest shard. Ties break on collection position and shard index, so every
    xdist worker computes the identical partition. With no recorded durations every test
    costs the same and this degrades to an even split.
    """
    order = sorted(
        range(len(nodeids)),
        key=lambda pos: (-durations.get(nodeids[pos], _DEFAULT_TEST_SECONDS), pos),
    )
    loads = [0.0] * total
    counts = [0] * total
    assignment = [0] * len(nodeids)
    for pos in order:
        shard = min(range(total), key=lambda s: (loads[s], counts[s], s))
        assignment[pos] = shard
        loads[shard] += durations.get(nodeids[pos], _DEFAULT_TEST_SECONDS)
        counts[shard] += 1
    return assignment


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Optionally run a deterministic, duration-balanced shard when ``MVD_TEST_SHARD=i/n`` is set.

    Shards are balanced with ``tests/.test_durations.json``; refresh it with
    ``MVD_STORE_DURATIONS=1 pytest -n 4 --dist worksteal`` after adding or reshaping slow tests.
    """
    raw = os.environ.get("MVD_TEST_SHARD", "").strip()
    if not raw:
        return
    parts = raw.split("/")
    if len(parts) != 2 or not all(p.isascii() and p.isdigit() for p in parts):
        raise pytest.UsageError(f"MVD_TEST_SHARD must be 'index/total' (e.g. '1/3'), got {raw!r}")
    index, total = int(parts[0]), int(parts[1])
    if total < 1 or not (1 <= index <= total):
        raise pytest.UsageError(
            f"MVD_TEST_SHARD index must be between 1 and total (got {index}/{total})"
        )
    nodeids = [getattr(item, "nodeid", str(item)) for item in items]
    assignment = _assign_shards(nodeids, total, _load_test_durations())
    selected: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item, shard in zip(items, assignment):
        if shard == index - 1:
            selected.append(item)
        else:
            deselected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected


_recorded_durations: dict[str, float] = {}


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Accumulate setup + call + teardown time per test when ``MVD_STORE_DURATIONS=1``."""
    if os.environ.get("MVD_STORE_DURATIONS") == "1":
        _recorded_durations[report.nodeid] = (
            _recorded_durations.get(report.nodeid, 0.0) + report.duration
        )


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Write ``tests/.test_durations.json`` from the controller after a full recorded run."""
    del exitstatus
    if os.environ.get("MVD_STORE_DURATIONS") != "1" or hasattr(session.config, "workerinput"):
        return
    if not _recorded_durations:
        return
    # Fast tests share the default cost, so only record the ones that move shard balance.
    payload = {
        nodeid: round(seconds, 2)
        for nodeid, seconds in sorted(_recorded_durations.items())
        if seconds >= 0.05
    }
    TEST_DURATIONS_PATH.write_text(json.dumps(payload, indent=0) + "\n", encoding="utf-8")


_TEST_MEDIA_RUN_TIMEOUT_SECONDS = 60.0


@pytest.fixture(scope="session", autouse=True)
def _bound_test_media_run_timeout() -> Iterator[None]:
    """Cap unbounded ``media.run()`` calls during tests so a wedged tool fails fast."""
    from mvdirector import media

    real_run = media.run

    def _bounded_run(
        cmd: list[str], *, timeout: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        effective_timeout = _TEST_MEDIA_RUN_TIMEOUT_SECONDS if timeout is None else timeout
        return real_run(cmd, timeout=effective_timeout)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(media, "run", _bounded_run)
        yield


@pytest.fixture
def skip_stem_and_gut_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Send ``analyze_project`` down its logged "skipped" paths for blind gut and stem autopsy.

    Those two DSP passes cost several CPU-seconds per analysis. Use this only in tests that
    assert nothing about them or about planning decisions derived from them.
    """
    from mvdirector.audio import blind_gut, stem_autopsy

    def _skip(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("skipped by the skip_stem_and_gut_passes test fixture")

    monkeypatch.setattr(blind_gut, "analyze_blind_gut", _skip)
    monkeypatch.setattr(stem_autopsy, "analyze_stem_autopsy", _skip)


SR = 22050
BPM = 120.0
SONG_SECONDS = 24.0

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def click_track(seconds: float = SONG_SECONDS, bpm: float = BPM) -> np.ndarray:
    """A drum-like track: one decaying noise burst per beat."""
    rng = np.random.default_rng(0)
    samples = np.zeros(int(seconds * SR), dtype=np.float32)
    decay = np.exp(-np.arange(1024) / 150.0)
    for beat in np.arange(0.0, seconds - 0.1, 60.0 / bpm):
        start = int(beat * SR)
        samples[start : start + 1024] += (rng.standard_normal(1024) * decay).astype(np.float32)
    return samples


def vocal_track(spans: list[tuple[float, float]], seconds: float = SONG_SECONDS) -> np.ndarray:
    time = np.arange(int(seconds * SR)) / SR
    samples = np.zeros_like(time, dtype=np.float32)
    for start, end in spans:
        mask = (time >= start) & (time < end)
        samples[mask] = 0.5 * np.sin(2 * np.pi * 220 * time[mask])
    return samples


@pytest.fixture
def analysis() -> Analysis:
    """A hand-built 24 s analysis at 120 BPM: bars every 2 s, singing from 4 s to 16 s."""
    beats = [round(0.5 * i, 3) for i in range(48)]
    bars = beats[::4]
    return Analysis(
        duration=SONG_SECONDS,
        tempo_bpm=BPM,
        beats=beats,
        bars=bars,
        bar_intensity=[0.4] * 4 + [1.0] * 4 + [0.6] * 4,
        vocal_windows=[TimeSpan(start=4.0, end=16.0)],
        lyric_lines=[
            LyricLine(text="first line", start=4.0, end=8.0, timing_source="aligned"),
            LyricLine(text="second line", start=8.0, end=12.0, timing_source="aligned"),
            LyricLine(text="third line", start=12.0, end=16.0, timing_source="aligned"),
        ],
    )


WORKFLOW_GRAPH = {
    "1": {"class_type": "Prompt", "inputs": {"text": "", "negative": ""}},
    "2": {
        "class_type": "Sampler",
        "inputs": {"seed": 0, "steps": 20, "width": 0, "height": 0, "length": 0, "fps": 0},
    },
    "3": {
        "class_type": "Load",
        "inputs": {
            "image": "",
            "audio": "",
            "profile": "",
            "three_quarter": "",
            "face": "",
            "set": "",
        },
    },
    "9": {"class_type": "Save", "inputs": {"prefix": "out"}},
}


def write_workflows(
    folder: Path, names: dict[str, str], still_extra: dict[str, str] | None = None
) -> None:
    """Write a toy workflow and bindings for each logical name -> output extension.

    ``still_extra`` adds optional parameters (name -> field on node 3) to the ``still`` workflow.
    """
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "graph.api.json").write_text(json.dumps(WORKFLOW_GRAPH))
    for name, extension in names.items():
        bindings: dict[str, Any] = {
            "workflow": "graph.api.json",
            "inputs": {
                "positive_prompt": [{"node": "1", "field": "text"}],
                "negative_prompt": [{"node": "1", "field": "negative"}],
                "seed": [{"node": "2", "field": "seed"}],
                "steps": [{"node": "2", "field": "steps"}],
                "width": [{"node": "2", "field": "width"}],
                "height": [{"node": "2", "field": "height"}],
                "num_frames": [{"node": "2", "field": "length"}],
                "fps": [{"node": "2", "field": "fps"}],
                "image": [{"node": "3", "field": "image"}],
                "reference_image": [{"node": "3", "field": "image"}],
                "audio": [{"node": "3", "field": "audio"}],
            },
            "required": ["positive_prompt", "seed"],
            "output": {"node": "9", "extensions": [extension]},
        }
        if name == "still":
            for param, field in (still_extra or {}).items():
                bindings["inputs"][param] = [{"node": "3", "field": field}]
        (folder / f"{name}.bindings.json").write_text(json.dumps(bindings))


def write_upscale_workflow(
    project: Project,
    *,
    extra_inputs: dict[str, list[dict[str, str]]] | None = None,
    length: int = 0,
) -> None:
    """Write graph.api.json and upscale.bindings.json taking a `video` input (not registered).

    ``length`` > 0 is set on node 2 so FakeComfy returns an .mp4 output. Register the workflow
    with ``project.config.comfy.workflows["upscale"] = "upscale.bindings.json"``.
    """
    graph = copy.deepcopy(WORKFLOW_GRAPH)
    graph["3"]["inputs"]["video"] = ""
    if length:
        graph["2"]["inputs"]["length"] = length
    wf_dir = project.path("workflows")
    (wf_dir / "graph.api.json").write_text(json.dumps(graph))
    inputs = {"video": [{"node": "3", "field": "video"}], **(extra_inputs or {})}
    (wf_dir / "upscale.bindings.json").write_text(
        json.dumps(
            {
                "workflow": "graph.api.json",
                "inputs": inputs,
                "required": ["video"],
                "output": {"node": "9", "extensions": [".mp4"]},
            }
        )
    )


@pytest.fixture
def project(tmp_path: Path) -> Project:
    """A project on disk with synthetic audio, toy workflows and the LLM switched off."""
    root = tmp_path / "song"
    (root / "inputs").mkdir(parents=True)
    sf.write(root / "inputs" / "mix.wav", click_track(), SR)
    sf.write(root / "inputs" / "vocals.wav", vocal_track([(4.0, 16.0)]), SR)
    (root / "inputs" / "lyrics.txt").write_text("[Verse]\nfirst line\nsecond line\nthird line\n")
    (root / "inputs" / "style.md").write_text("Synthwave, neon city at night.")
    names = {"t2i": ".png", "still": ".png", "lipsync": ".mp4", "i2v": ".mp4"}
    write_workflows(root / "workflows", names)
    config = ProjectConfig(title="Test Song")
    config.llm.enabled = False
    config.planning.max_lipsync_share = None  # most tests expect every sung shot on camera
    config.comfy.base_url = "http://comfy.test"
    config.comfy.poll_interval = 0.0
    config.comfy.workflows = {name: f"{name}.bindings.json" for name in names}
    (root / "project.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
    return Project.open(root)


@pytest.fixture(scope="session")
def sample_png(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    path = tmp_path_factory.mktemp("media") / "still.png"
    noise = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    Image.fromarray(noise).save(path)
    return path.read_bytes()


@pytest.fixture(scope="session")
def sample_mp4(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    if os.environ.get("PYTEST_XDIST_WORKER"):
        shared_path = tmp_path_factory.getbasetemp().parent / "mvd_shared_sample.mp4"
        if shared_path.is_file() and shared_path.stat().st_size > 0:
            return shared_path.read_bytes()
        tmp_out = shared_path.with_name(f"mvd_shared_sample.{os.getpid()}.mp4")
    else:
        shared_path = tmp_path_factory.mktemp("media") / "clip.mp4"
        tmp_out = shared_path
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=1280x720:r=24:d=9",
            "-threads",
            "1",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(tmp_out),
        ],
        check=True,
        timeout=_TEST_MEDIA_RUN_TIMEOUT_SECONDS,
    )
    if tmp_out != shared_path:
        try:
            os.replace(tmp_out, shared_path)
        except OSError:
            tmp_out.unlink(missing_ok=True)
    return shared_path.read_bytes()


def offline_gates(config: ProjectConfig) -> QualityGates:
    """Real image/video QC without the native MediaPipe backends.

    ``build_quality_gates`` loads MediaPipe, which needs libEGL on Linux; CI runners lack it, so
    tests that only need QC wiring use these gates (face checks are recorded as skipped).
    """
    return QualityGates(
        image=ImageQC(
            config.qc,
            config.video,
            None,
            None,
            opening_seconds=config.planning.opening_seconds,
        ),
        video=VideoQC(
            config.qc,
            config.video,
            None,
            None,
            None,
            opening_seconds=config.planning.opening_seconds,
        ),
        face_analyzer=None,
    )


class FakeComfy:
    """In-memory stand-in for ComfyUI's HTTP API, usable as an httpx transport."""

    def __init__(self, png: bytes = b"", mp4: bytes = b"") -> None:
        self.png, self.mp4 = png, mp4
        self.queued: list[dict[str, Any]] = []
        self.uploads: list[str] = []
        self.upload_files: list[str] = []  # original filenames, in upload order
        self.free_calls: list[dict[str, Any]] = []
        self.interrupt_calls: list[dict[str, Any]] = []
        self.history_delete_calls: list[dict[str, Any]] = []
        self.fail_next_jobs = 0

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/system_stats":
            return httpx.Response(200, json={"system": {}})
        if path == "/free":
            self.free_calls.append(json.loads(request.content))
            return httpx.Response(200, json={})
        if path == "/interrupt":
            self.interrupt_calls.append(json.loads(request.content) if request.content else {})
            return httpx.Response(200, json={})
        if path == "/history" and request.method == "POST":
            self.history_delete_calls.append(json.loads(request.content) if request.content else {})
            return httpx.Response(200, json={})
        if path == "/upload/image":
            name = f"upload_{len(self.uploads)}"
            self.uploads.append(name)
            match = re.search(rb'filename="([^"]+)"', request.content)
            self.upload_files.append(match.group(1).decode() if match else "")
            return httpx.Response(200, json={"name": name, "subfolder": "mvdirector"})
        if path == "/prompt":
            self.queued.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": f"p{len(self.queued)}"})
        if path.startswith("/history/"):
            prompt_id = path.rsplit("/", 1)[1]
            if self.fail_next_jobs > 0:
                self.fail_next_jobs -= 1
                status = {
                    "status_str": "error",
                    "completed": False,
                    "messages": [
                        [
                            "execution_error",
                            {
                                "node_id": "2",
                                "node_type": "Sampler",
                                "exception_message": "out of memory",
                            },
                        ]
                    ],
                }
                return httpx.Response(200, json={prompt_id: {"status": status, "outputs": {}}})
            graph = self.queued[int(prompt_id[1:]) - 1]
            extension = ".mp4" if graph["2"]["inputs"]["length"] else ".png"
            entry = {
                "status": {"status_str": "success", "completed": True},
                "outputs": {
                    "9": {
                        "images": [
                            {"filename": f"out{extension}", "subfolder": "", "type": "output"}
                        ]
                    }
                },
            }
            return httpx.Response(200, json={prompt_id: entry})
        if path == "/view":
            is_video = request.url.params["filename"].endswith(".mp4")
            return httpx.Response(200, content=self.mp4 if is_video else self.png)
        return httpx.Response(404)


class MemoryState:
    """A database-style StateStore: documents in memory, lock owned by a flag."""

    def __init__(self) -> None:
        self.analysis: Analysis | None = None
        self.manifest: Manifest | None = None
        self.held = False

    def load_analysis(self) -> Analysis:
        if self.analysis is None:
            raise ConfigError("no analysis")
        return self.analysis

    def save_analysis(self, analysis: Analysis) -> None:
        self.analysis = analysis

    def load_manifest(self) -> Manifest:
        if self.manifest is None:
            raise ConfigError("no manifest")
        return self.manifest.model_copy(deep=True)

    def save_manifest(self, manifest: Manifest) -> None:
        self.manifest = manifest.model_copy(deep=True)

    def has_manifest(self) -> bool:
        return self.manifest is not None

    @property
    def project_id(self) -> str:
        return "db-key-42"

    @property
    def is_locked(self) -> bool:
        return self.held

    @contextmanager
    def lock(self) -> Iterator[None]:
        if self.held:
            raise ProjectLocked("held by another job")
        self.held = True
        try:
            yield
        finally:
            self.held = False


class RecordingStorage:
    """An AssetStorage that records pull() and push() calls instead of moving files."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def pull(self) -> None:
        self.events.append("pull")

    def push(self) -> None:
        self.events.append("push")
