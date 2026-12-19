# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Concurrency and merge-safety tests for lock-free shot generation, repair, and upscale."""

from __future__ import annotations

import threading
from contextlib import contextmanager

import pytest

from mvdirector import api
from mvdirector.comfy.client import ComfyClient
from mvdirector.errors import ComfyCancelledError, ProjectLocked
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    QCReport,
    RetryStrategy,
    ShotType,
)
from mvdirector.planning.planner import build_manifest
from mvdirector.project import Project
from tests.conftest import FakeComfy, MemoryState, needs_ffmpeg, write_upscale_workflow


def _passed_state(project: Project, shot, kind: AssetKind, data: bytes, attempt_num: int = 1):
    path = project.asset_path(shot, kind, attempt_num)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    attempt = Attempt(
        number=attempt_num,
        strategy=RetryStrategy.INITIAL,
        seed=attempt_num,
        prompt="baseline prompt",
        path=project.rel(path),
        qc=QCReport(passed=True, score=0.9),
    )
    return AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=attempt_num,
        attempts_allowed=4,
        attempts=[attempt],
    )


class _GatedProvider:
    """ComfyEndpointProvider whose transport pauses inside GPU execution to expose races."""

    def __init__(
        self,
        fake: FakeComfy,
        *,
        on_prompt_entered: threading.Event | None = None,
        release_prompt: threading.Event | None = None,
    ) -> None:
        self._fake = fake
        self._on_entered = on_prompt_entered
        self._release = release_prompt

    @contextmanager
    def lease(self, proj: Project):
        base_transport = self._fake.transport()
        on_entered = self._on_entered
        release = self._release

        import httpx

        class _GateTransport(httpx.BaseTransport):
            def handle_request(self, request: httpx.Request) -> httpx.Response:
                if request.method == "POST" and request.url.path.endswith("/prompt"):
                    if on_entered is not None:
                        on_entered.set()
                    if release is not None:
                        release.wait(10.0)
                return base_transport.handle_request(request)

        with ComfyClient(
            proj.config.comfy,
            transport=_GateTransport(),
            sleep=lambda _: None,
        ) as client:
            yield client


def test_lock_free_generate_preserves_concurrent_edits_and_avoids_project_locked(
    project: Project, analysis, sample_png: bytes, sample_mp4: bytes
) -> None:
    project.config.llm.enabled = False
    project.config.qc.vision_enabled = False
    project.config.qc.on_missing_dependency = "skip"
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    assert len(manifest.shots) >= 2
    for s in manifest.shots:
        s.type = ShotType.BROLL
    project.save_manifest(manifest)

    s0, s1 = manifest.shots[0].id, manifest.shots[1].id
    in_gpu = threading.Event()
    release_gpu = threading.Event()
    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    provider = _GatedProvider(fake, on_prompt_entered=in_gpu, release_prompt=release_gpu)

    errors: list[BaseException] = []

    def _run_gen() -> None:
        try:
            api.generate(
                project,
                kinds=[AssetKind.STILL],
                shots=[s0],
                skip_preflight=True,
                comfy_provider=provider,
                hold_project_lock=False,
            )
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=_run_gen)
    worker.start()
    try:
        assert in_gpu.wait(10.0), "GPU render did not start"
        # Project lock must NOT be held during GPU execution.
        assert not project.is_locked

        # Concurrent user edit on another shot AND on s0's untouched motion_prompt must succeed.
        with project.edit_manifest() as live:
            live.shot(s1).still_prompt = "edited shot 2 while shot 1 rendered"
            live.shot(s0).motion_prompt = "edited motion prompt while still rendered"
            live.visual_bible.rules.append("Preserve concurrent bible rule")
    finally:
        release_gpu.set()
        worker.join(15.0)

    assert not errors, errors
    final = project.load_manifest()
    assert final.shot(s0).still.status is AssetStatus.PASSED
    assert final.shot(s0).still.selected_attempt == 1
    assert final.shot(s0).motion_prompt == "edited motion prompt while still rendered"
    assert final.shot(s1).still_prompt == "edited shot 2 while shot 1 rendered"
    assert "Preserve concurrent bible rule" in final.visual_bible.rules
    assert final.total_generations >= 1


def test_parallel_disjoint_shot_generates_merge_cleanly(
    project: Project, analysis, sample_png: bytes, sample_mp4: bytes
) -> None:
    project.config.llm.enabled = False
    project.config.qc.vision_enabled = False
    project.config.qc.on_missing_dependency = "skip"
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    assert len(manifest.shots) >= 2
    for s in manifest.shots:
        s.type = ShotType.BROLL
    project.save_manifest(manifest)

    s0, s1 = manifest.shots[0].id, manifest.shots[1].id
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def _run_one(sid: str) -> None:
        try:
            fake = FakeComfy(png=sample_png, mp4=sample_mp4)
            entered = threading.Event()
            release = threading.Event()

            def _sync() -> None:
                if entered.wait(10.0):
                    barrier.wait(10.0)
                    release.set()

            sync_t = threading.Thread(target=_sync)
            sync_t.start()
            try:
                api.generate(
                    project,
                    kinds=[AssetKind.STILL],
                    shots=[sid],
                    skip_preflight=True,
                    comfy_provider=_GatedProvider(
                        fake, on_prompt_entered=entered, release_prompt=release
                    ),
                    hold_project_lock=False,
                )
            finally:
                release.set()
                sync_t.join(5.0)
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=_run_one, args=(s0,))
    t1 = threading.Thread(target=_run_one, args=(s1,))
    t0.start()
    t1.start()
    t0.join(20.0)
    t1.join(20.0)

    assert not errors, errors
    final = project.load_manifest()
    assert final.shot(s0).still.status is AssetStatus.PASSED
    assert final.shot(s1).still.status is AssetStatus.PASSED
    assert final.total_generations == 2


def test_lock_free_regenerate_still_rollback_preserves_other_shot_edits(
    project: Project, analysis, sample_png: bytes, sample_mp4: bytes
) -> None:
    project.config.llm.enabled = False
    project.config.qc.vision_enabled = False
    project.config.qc.on_missing_dependency = "skip"
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    assert len(manifest.shots) >= 2
    for s in manifest.shots:
        s.type = ShotType.BROLL
    s0, s1 = manifest.shots[0].id, manifest.shots[1].id
    manifest.shot(s0).still = _passed_state(project, manifest.shot(s0), AssetKind.STILL, sample_png)
    project.save_manifest(manifest)

    in_gpu = threading.Event()
    release_gpu = threading.Event()
    cancel_ev = threading.Event()
    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    provider = _GatedProvider(fake, on_prompt_entered=in_gpu, release_prompt=release_gpu)

    caught: list[BaseException] = []

    def _run_regen() -> None:
        try:
            api.regenerate_still(
                project,
                s0,
                strategy="recreate",
                instruction="try warmer lighting",
                skip_preflight=True,
                comfy_provider=provider,
                cancel_event=cancel_ev,
                hold_project_lock=False,
            )
        except BaseException as exc:
            caught.append(exc)

    t = threading.Thread(target=_run_regen)
    t.start()
    try:
        assert in_gpu.wait(10.0)
        assert not project.is_locked
        with project.edit_manifest() as live:
            live.shot(s1).still_prompt = "concurrent edit on s1 must survive s0 rollback"
        cancel_ev.set()
    finally:
        release_gpu.set()
        t.join(15.0)

    assert caught and isinstance(caught[0], ComfyCancelledError)
    final = project.load_manifest()
    # s0 rolled back to prior attempt 1, and s1's concurrent edit was preserved!
    assert final.shot(s0).still.selected_attempt == 1
    assert final.shot(s0).still.status is AssetStatus.PASSED
    assert final.shot(s1).still_prompt == "concurrent edit on s1 must survive s0 rollback"


@needs_ffmpeg
@pytest.mark.parametrize("prior_upscale_referenced", [False, True])
def test_lock_free_upscale_preserves_edits_and_discards_stale_take(
    project: Project,
    analysis,
    sample_png: bytes,
    sample_mp4: bytes,
    prior_upscale_referenced: bool,
) -> None:
    write_upscale_workflow(project, length=16)
    project.config.comfy.workflows["upscale"] = "upscale.bindings.json"
    project.config.llm.enabled = False
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    assert len(manifest.shots) >= 2
    s0, s1 = manifest.shots[0].id, manifest.shots[1].id
    for sid in (s0, s1):
        sh = manifest.shot(sid)
        sh.still = _passed_state(project, sh, AssetKind.STILL, sample_png)
        sh.video = _passed_state(project, sh, AssetKind.VIDEO, sample_mp4)
    project.save_manifest(manifest)

    in_gpu = threading.Event()
    release_gpu = threading.Event()
    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    provider = _GatedProvider(fake, on_prompt_entered=in_gpu, release_prompt=release_gpu)

    errors: list[BaseException] = []

    def _run_up() -> None:
        try:
            api.upscale(
                project,
                shots=[s0],
                force=True,
                width=1920,
                height=1080,
                comfy_provider=provider,
                hold_project_lock=False,
            )
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=_run_up)
    t.start()
    try:
        assert in_gpu.wait(10.0)
        assert not project.is_locked
        # User switches s0 to a different take AND edits s1 while upscale is in flight.
        with project.edit_manifest() as live:
            live.shot(s1).motion_prompt = "edited during upscale"
            live.shot(s0).video.selected_attempt = 2
            if prior_upscale_referenced:
                # A previous upscale of attempt 1 is still recorded on the shot.
                live.shot(s0).video.upscaled_path = project.rel(project.upscaled_video_path(s0, 1))
    finally:
        release_gpu.set()
        t.join(15.0)

    assert not errors, errors
    final = project.load_manifest()
    assert final.shot(s1).motion_prompt == "edited during upscale"
    assert final.shot(s0).video.selected_attempt == 2
    stale_file = project.upscaled_video_path(s0, 1)
    if prior_upscale_referenced:
        # Never delete a file the live manifest still points at.
        assert final.shot(s0).video.upscaled_path == project.rel(stale_file)
        assert stale_file.exists()
    else:
        # Stale upscale for attempt 1 must NOT be attached when selected_attempt moved to 2.
        assert final.shot(s0).video.upscaled_path is None
        assert not stale_file.exists()


def test_default_hold_project_lock_remains_backwards_compatible(
    project: Project, analysis, sample_png: bytes, sample_mp4: bytes
) -> None:
    state = MemoryState()
    project.config.llm.enabled = False
    project.config.qc.vision_enabled = False
    project.config.qc.on_missing_dependency = "skip"
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    for s in manifest.shots:
        s.type = ShotType.BROLL
    state.save_manifest(manifest)
    custom = Project(project.root, project.config, state=state)

    in_gpu = threading.Event()
    release_gpu = threading.Event()
    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    provider = _GatedProvider(fake, on_prompt_entered=in_gpu, release_prompt=release_gpu)

    errors: list[BaseException] = []

    def _run_default() -> None:
        try:
            api.generate(
                custom,
                kinds=[AssetKind.STILL],
                shots=[manifest.shots[0].id],
                skip_preflight=True,
                comfy_provider=provider,
            )
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=_run_default)
    t.start()
    try:
        assert in_gpu.wait(10.0)
        with pytest.raises(ProjectLocked), custom.run_lock():
            pass
    finally:
        release_gpu.set()
        t.join(15.0)

    assert not errors, errors


def test_acquire_run_lock_and_merge_shot_updates_boundary_validation(
    project: Project, analysis
) -> None:
    """Non-finite/bool wait_seconds fail cleanly and unknown shot IDs are harmless no-ops."""
    state = MemoryState()
    project.config.llm.enabled = False
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    state.save_manifest(manifest)
    custom = Project(project.root, project.config, state=state)

    for bad_wait in (float("nan"), float("inf"), float("-inf"), True, False):
        with (
            pytest.raises(ValueError, match="wait_seconds must be a finite number"),
            custom.acquire_run_lock(wait_seconds=bad_wait),  # type: ignore[arg-type]
        ):
            pass
        with pytest.raises(ValueError, match="lock_wait_seconds must be a finite number"):
            custom.merge_shot_updates(
                {manifest.shots[0].id: {"still_prompt": "x"}},
                lock_wait_seconds=bad_wait,  # type: ignore[arg-type]
            )

    before_prompts = [s.still_prompt for s in custom.load_manifest().shots]
    # Updating a deleted/non-existent shot ID must not crash or corrupt surviving shots.
    merged = custom.merge_shot_updates(
        {"s_deleted_999": {"still_prompt": "ghost"}},
        push_assets=False,
    )
    assert [s.still_prompt for s in merged.shots] == before_prompts


def test_merge_shot_updates_rejects_shot_id_rewrites(project: Project, analysis) -> None:
    """A field update can never rename a shot, so ids stay unique and traversal-free."""
    project.config.llm.enabled = False
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    project.save_manifest(manifest)
    ids = [s.id for s in manifest.shots]
    assert len(ids) >= 2

    for bad_id in (ids[1], "../../escape"):
        with pytest.raises(ValueError, match="Shot id is immutable"):
            project.merge_shot_updates({ids[0]: {"id": bad_id}}, push_assets=False)
    # Re-stating the same id is harmless.
    project.merge_shot_updates({ids[0]: {"id": ids[0], "still_prompt": "ok"}}, push_assets=False)

    final = project.load_manifest()
    assert [s.id for s in final.shots] == ids
    assert final.shot(ids[0]).still_prompt == "ok"
    assert not project.is_locked


def test_acquire_run_lock_contention_timeout_and_release(project: Project) -> None:
    """Waiting gives up with ProjectLocked after the deadline and always releases the lock."""
    with (
        project.run_lock(),
        pytest.raises(ProjectLocked),
        project.acquire_run_lock(wait_seconds=0.2),
    ):
        pass
    assert not project.is_locked

    with pytest.raises(RuntimeError), project.acquire_run_lock(wait_seconds=1.0):
        assert project.is_locked
        raise RuntimeError("body failure")
    assert not project.is_locked

    with project.acquire_run_lock(wait_seconds=-1.0):
        assert project.is_locked
    assert not project.is_locked


def test_concurrent_merges_lose_no_updates(project: Project, analysis) -> None:
    """Many threads merging into the on-disk manifest never drop generation counts."""
    project.config.llm.enabled = False
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    project.save_manifest(manifest)
    ids = [s.id for s in manifest.shots]
    threads_n, per_thread = 8, 10
    errors: list[BaseException] = []

    def _worker(index: int) -> None:
        sid = ids[index % len(ids)]
        try:
            for step in range(per_thread):
                project.merge_shot_updates(
                    {sid: {"still_prompt": f"w{index}-{step}"}},
                    total_generations_delta=1,
                    push_assets=False,
                )
        except BaseException as exc:
            errors.append(exc)

    workers = [threading.Thread(target=_worker, args=(i,)) for i in range(threads_n)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(60.0)

    assert not errors, errors[:3]
    final = project.load_manifest()
    assert final.total_generations == manifest.total_generations + threads_n * per_thread
    assert [s.id for s in final.shots] == ids
    assert not project.is_locked
