# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for parallel base set plate generation, dependency ordering, and error/cancel bounds."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from mvdirector.comfy.client import ComfyClient
from mvdirector.errors import ComfyCancelledError, ComfyJobError
from mvdirector.generation import plates
from mvdirector.generation.runner import RunBudget, load_templates
from mvdirector.models import SetDesign
from mvdirector.planning.planner import build_manifest


def _make_concurrent_comfy(
    sample_png: bytes,
    *,
    delay_seconds: float = 0.04,
    fail_on_token: str | None = None,
) -> tuple[ComfyClient, dict[str, Any]]:
    state: dict[str, Any] = {
        "in_flight": 0,
        "peak_in_flight": 0,
        "prompts": [],
        "seeds": [],
        "uploads": [],
    }
    lock = threading.Lock()
    seq = {"n": 0}
    queued_prompts: dict[str, str] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/upload/image":
            with lock:
                state["uploads"].append(request.url)
            return httpx.Response(200, json={"name": f"ref_{len(state['uploads'])}.png"})
        if path == "/prompt":
            import json

            payload = json.loads(request.content.decode("utf-8"))["prompt"]
            text = str(payload.get("1", {}).get("inputs", {}).get("text", ""))
            seed = payload.get("2", {}).get("inputs", {}).get("seed")
            with lock:
                seq["n"] += 1
                pid = f"p_{seq['n']}"
                state["in_flight"] += 1
                state["peak_in_flight"] = max(state["peak_in_flight"], state["in_flight"])
                state["prompts"].append(text)
                state["seeds"].append(seed)
                queued_prompts[pid] = text
            return httpx.Response(200, json={"prompt_id": pid})
        if path.startswith("/history/"):
            pid = path.rsplit("/", 1)[-1]
            time.sleep(delay_seconds)
            with lock:
                state["in_flight"] = max(0, state["in_flight"] - 1)
                prompt_text = queued_prompts.get(pid, "")
            if fail_on_token and fail_on_token in prompt_text:
                return httpx.Response(
                    200,
                    json={
                        pid: {
                            "status": {
                                "status_str": "error",
                                "messages": [["execution_error", {"exception_message": "boom"}]],
                            },
                            "outputs": {},
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    pid: {
                        "status": {"completed": True},
                        "outputs": {
                            "9": {
                                "images": [
                                    {"filename": f"{pid}.png", "subfolder": "", "type": "output"}
                                ]
                            }
                        },
                    }
                },
            )
        if path == "/view":
            return httpx.Response(200, content=sample_png)
        if path in ("/interrupt", "/queue", "/history"):
            return httpx.Response(200, json={})
        return httpx.Response(404)

    cfg = None
    from mvdirector.config import ComfyConfig

    cfg = ComfyConfig(poll_interval=0.001, request_timeout=10.0, job_timeout=30.0)
    client = ComfyClient(cfg, transport=httpx.MockTransport(_handler), sleep=lambda _: None)
    return client, state


def test_generate_candidates_parallelizes_base_sets_bounded_by_max_concurrency(
    project, analysis, sample_png
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    # 9 diverse independent sets across genres/environments with count=1
    manifest.visual_bible.settings = [
        SetDesign(name=f"Location {i:02d}", description=f"distinct empty room {i}")
        for i in range(9)
    ]
    project.config.comfy.max_concurrency = 4
    templates = load_templates(project, ["t2i", "still"])

    comfy, state = _make_concurrent_comfy(sample_png, delay_seconds=0.05)
    try:
        results = plates.generate_candidates(
            project, manifest, comfy, templates, set_name=None, count=1
        )
    finally:
        comfy.close()

    assert list(results.keys()) == [f"Location {i:02d}" for i in range(9)]
    assert all(len(paths) == 1 and paths[0].is_file() for paths in results.values())
    assert state["peak_in_flight"] > 1
    assert state["peak_in_flight"] <= 4
    # Deterministic seeds match sequential indexing: seed + 1000 + scene_index * 100
    expected_seeds = {project.config.seed + 1000 + i * 100 for i in range(9)}
    assert set(state["seeds"]) == expected_seeds


def test_generate_candidates_bounds_outer_times_inner_concurrency_when_count_gt_1(
    project, analysis, sample_png
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.visual_bible.settings = [
        SetDesign(name=f"Chamber {i}", description=f"unique architecture {i}") for i in range(4)
    ]
    project.config.comfy.max_concurrency = 3
    templates = load_templates(project, ["t2i", "still"])

    comfy, state = _make_concurrent_comfy(sample_png, delay_seconds=0.04)
    try:
        results = plates.generate_candidates(
            project, manifest, comfy, templates, set_name=None, count=3
        )
    finally:
        comfy.close()

    assert len(results) == 4
    assert all(len(paths) == 3 for paths in results.values())
    assert state["peak_in_flight"] > 1
    assert state["peak_in_flight"] <= 3


def test_generate_candidates_derived_sets_run_after_base_wave_and_style_ref_parallelizes(
    project, analysis, tmp_path, sample_png
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    parent_img = tmp_path / "locked_parent.png"
    Image.new("RGB", (64, 36), "teal").save(parent_img)

    manifest.visual_bible.settings = [
        SetDesign(
            name="Derived After Base",
            description="evening transformation",
            parent_set="Locked Base",
        ),
        SetDesign(name="Base One", description="sunlit courtyard"),
        SetDesign(name="Base Two", description="granite hallway"),
        SetDesign(name="Locked Base", description="harbor pier"),
        SetDesign(
            name="Deferred Derived",
            description="waiting on unlocked parent",
            parent_set="Base One",
        ),
    ]
    plates.lock_plate(project, manifest, parent_img, "Locked Base")
    project.config.comfy.max_concurrency = 4
    templates = load_templates(project, ["t2i", "still"])

    call_order: list[str] = []
    order_lock = threading.Lock()
    orig_render = plates.render_candidate_batch

    def _spy_render(**kwargs: Any) -> list[Path]:
        with order_lock:
            call_order.append(str(kwargs["prefix"]))
        return orig_render(**kwargs)

    comfy, state = _make_concurrent_comfy(sample_png, delay_seconds=0.02)
    old_render = plates.render_candidate_batch
    plates.render_candidate_batch = _spy_render  # type: ignore[assignment]
    try:
        results = plates.generate_candidates(
            project, manifest, comfy, templates, set_name=None, count=1
        )
    finally:
        plates.render_candidate_batch = old_render  # type: ignore[assignment]
        comfy.close()

    # Deferred Derived skipped cleanly; base sets ran before Derived After Base; order preserved.
    assert list(results.keys()) == ["Base One", "Base Two", "Locked Base", "Derived After Base"]
    assert call_order.index("derived_after_base") > max(
        call_order.index("base_one"),
        call_order.index("base_two"),
        call_order.index("locked_base"),
    )

    # style_ref runs all sets in parallel (including derived entries) using the uploaded style ref.
    style_img = tmp_path / "style_ref.png"
    Image.new("RGB", (64, 36), "gold").save(style_img)
    comfy_style, style_state = _make_concurrent_comfy(sample_png, delay_seconds=0.04)
    try:
        style_results = plates.generate_candidates(
            project,
            manifest,
            comfy_style,
            templates,
            set_name=None,
            count=1,
            style_ref=style_img,
        )
    finally:
        comfy_style.close()
    assert len(style_results) == 5
    assert style_state["peak_in_flight"] > 1
    assert style_state["peak_in_flight"] <= 4


def test_generate_candidates_parallel_propagates_error_and_cancellation(
    project, analysis, sample_png
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.visual_bible.settings = [
        SetDesign(name=f"Set {i}", description=f"location token_{i}") for i in range(6)
    ]
    project.config.comfy.max_concurrency = 4
    templates = load_templates(project, ["t2i", "still"])

    # 1. Error in one set aborts batch cleanly
    comfy_err, _ = _make_concurrent_comfy(sample_png, delay_seconds=0.02, fail_on_token="token_2")
    try:
        with pytest.raises(ComfyJobError):
            plates.generate_candidates(
                project, manifest, comfy_err, templates, set_name=None, count=1
            )
    finally:
        comfy_err.close()

    # 2. Pre-set cancel_event raises ComfyCancelledError before launching work
    cancel_ev = threading.Event()
    cancel_ev.set()
    comfy_can, can_state = _make_concurrent_comfy(sample_png, delay_seconds=0.02)
    try:
        with pytest.raises(ComfyCancelledError):
            plates.generate_candidates(
                project,
                manifest,
                comfy_can,
                templates,
                set_name=None,
                count=1,
                cancel_event=cancel_ev,
                budget=RunBudget(10),
            )
        assert can_state["prompts"] == []
    finally:
        comfy_can.close()


def test_generate_dual_plate_candidates_parallelizes_and_locks_thread_safely(
    project, analysis, sample_png
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.visual_bible.settings = [
        SetDesign(name=f"Stage {i}", description=f"empty performance hall {i}") for i in range(4)
    ]
    project.config.comfy.max_concurrency = 4
    templates = load_templates(project, ["t2i", "still"])

    comfy, state = _make_concurrent_comfy(sample_png, delay_seconds=0.03)
    try:
        dual = plates.generate_dual_plate_candidates(
            project, manifest, comfy, templates, set_name=None, count=1, lock=True
        )
    finally:
        comfy.close()

    assert list(dual.keys()) == [f"Stage {i}" for i in range(4)]
    assert state["peak_in_flight"] > 1
    assert state["peak_in_flight"] <= 4
    for i in range(4):
        scene = manifest.visual_bible.find_set(f"Stage {i}")
        assert scene is not None
        assert scene.plate is not None and project.path(scene.plate).is_file()
        assert scene.spot_path is not None and project.path(scene.spot_path).is_file()


def test_parallel_scene_wave_waits_for_workers_and_preserves_error_priority() -> None:
    from mvdirector.errors import BudgetExceeded

    both_started = threading.Barrier(2, timeout=2.0)

    def _worker(item: int, _conc: int, _cancel: threading.Event | None) -> int:
        both_started.wait()
        if item == 0:
            raise BudgetExceeded("budget cap reached")
        time.sleep(0.05)
        raise RuntimeError("real failure from sibling worker")

    with pytest.raises(RuntimeError, match="real failure from sibling worker"):
        plates._run_parallel_scene_wave(
            [0, 1],
            _worker,
            max_concurrency=2,
            cancel_event=None,
            cancel_message="cancelled",
        )
