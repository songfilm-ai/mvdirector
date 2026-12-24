# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Concurrent selective upscaling: bounded workers, safe manifest writes, clean failure."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from mvdirector.comfy.provider import StaticComfyProvider
from mvdirector.errors import ConfigError
from mvdirector.generation import upscale
from mvdirector.generation.runner import load_templates
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    QCReport,
    RetryStrategy,
    ReviewDecision,
)
from mvdirector.planning.planner import build_manifest
from tests.conftest import write_upscale_workflow


class _Probe:
    """Counts how many upscale jobs are in flight at once, across every stub client.

    With ``target`` set, each job holds until that many jobs have overlapped once (bounded by a
    timeout), so the peak does not depend on how fast a loaded CI runner starts worker threads.
    """

    def __init__(self, target: int = 0) -> None:
        self.lock = threading.Condition()
        self.active = 0
        self.peak = 0
        self.started = 0
        self.per_client: dict[str, int] = {}
        self._target = target

    def enter(self, client_name: str) -> None:
        with self.lock:
            self.active += 1
            self.started += 1
            self.peak = max(self.peak, self.active)
            self.per_client[client_name] = self.per_client.get(client_name, 0) + 1
            self.lock.notify_all()
            self.lock.wait_for(lambda: self.peak >= self._target, timeout=5.0)

    def leave(self) -> None:
        with self.lock:
            self.active -= 1


class _StubClient:
    # Long enough for concurrent runs to overlap observably; serial tests can set it to 0.
    delay_seconds = 0.15

    def __init__(
        self, probe: _Probe, mp4: bytes, name: str = "primary", *, fail_first: bool = False
    ) -> None:
        self._probe, self._mp4, self.name = probe, mp4, name
        self._fail_first = fail_first
        self._failed = False
        self._fail_lock = threading.Lock()

    def upload(self, path: Path) -> str:
        return f"uploaded_{Path(path).name}"

    def run(self, graph: dict[str, Any], output: Any, destination: Path) -> Path:
        self._probe.enter(self.name)
        try:
            with self._fail_lock:
                should_fail = self._fail_first and not self._failed
                self._failed = self._failed or should_fail
            if should_fail:
                raise RuntimeError("comfy exploded")
            if self.delay_seconds:
                time.sleep(self.delay_seconds)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(self._mp4)
            return destination
        finally:
            self._probe.leave()


class _PooledProvider:
    """Hands out a distinct stub client per lease, like a serverless endpoint pool."""

    def __init__(self, probe: _Probe, mp4: bytes) -> None:
        self._probe, self._mp4 = probe, mp4
        self.leases = 0
        self.releases = 0

    @contextmanager
    def lease(self, project: Any) -> Any:
        self.leases += 1
        client = _StubClient(self._probe, self._mp4, name=f"leased-{self.leases}")
        try:
            yield client
        finally:
            self.releases += 1


def _ready_shots(project, analysis, sample_png, sample_mp4):  # type: ignore[no-untyped-def]
    project.config.video.max_clip_seconds = 4.0
    project.config.review.mode = "strict"
    write_upscale_workflow(project)
    project.config.comfy.workflows["upscale"] = "upscale.bindings.json"
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    assert len(manifest.shots) >= 4
    for idx, shot in enumerate(manifest.shots, start=1):
        for kind, payload in ((AssetKind.STILL, sample_png), (AssetKind.VIDEO, sample_mp4)):
            path = project.asset_path(shot, kind, 1)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            state = AssetState(
                status=AssetStatus.PASSED,
                selected_attempt=1,
                attempts_allowed=4,
                attempts=[
                    Attempt(
                        number=1,
                        strategy=RetryStrategy.INITIAL,
                        seed=idx,
                        prompt=f"{kind.value} {shot.id}",
                        path=project.rel(path),
                        qc=QCReport(passed=True, score=0.9),
                    )
                ],
            )
            if kind is AssetKind.STILL:
                shot.still = state
            else:
                shot.video = state
        shot.review.decision = ReviewDecision.APPROVED
    project.save_manifest(manifest)
    return manifest, load_templates(project, ["upscale"])["upscale"]


@pytest.mark.parametrize(
    ("explicit", "config_value", "expected_peak"),
    [(3, None, 3), (None, 2, 2), (1, None, 1)],
    ids=["explicit-3", "config-default-2", "sequential-1"],
)
def test_upscale_respects_the_concurrency_cap_and_keeps_the_manifest_consistent(
    project, analysis, sample_png, sample_mp4, explicit, config_value, expected_peak
) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    if config_value is not None:
        project.config.comfy.max_concurrency = config_value
    probe = _Probe(target=expected_peak)
    done: list[tuple[str, int, int]] = []

    out = upscale.upscale_videos(
        project,
        manifest,
        _StubClient(probe, sample_mp4),  # type: ignore[arg-type]
        tpl,
        max_concurrency=explicit,
        on_shot_done=lambda sid, n, total: done.append((sid, n, total)),
    )

    total = len(manifest.shots)
    assert probe.peak == expected_peak
    assert probe.started == total
    # Results come back in shot order whatever order the jobs finished in.
    assert [p.name for p in out] == [f"{s.id}_a01_upscaled.mp4" for s in manifest.shots]
    # Progress is reported one shot at a time with a rising count.
    assert [n for _, n, _ in done] == list(range(1, total + 1))
    assert {t for _, _, t in done} == {total}
    assert {sid for sid, _, _ in done} == {s.id for s in manifest.shots}
    # Every upscale was saved to disk, not just to the in-memory manifest.
    saved = project.load_manifest()
    for shot in saved.shots:
        assert shot.video.upscaled_path == f"assets/videos/{shot.id}_a01_upscaled.mp4"
        assert shot.video.upscaled_from_attempt == 1


def test_upscale_failure_stops_new_shots_and_raises_the_first_error(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    probe = _Probe()

    with pytest.raises(RuntimeError, match="comfy exploded"):
        upscale.upscale_videos(
            project,
            manifest,
            _StubClient(probe, sample_mp4, fail_first=True),  # type: ignore[arg-type]
            tpl,
            max_concurrency=2,
        )

    # One job failed and one was already running beside it; nothing else was started.
    assert probe.started == 2
    saved = project.load_manifest()
    done = [s for s in saved.shots if s.video.upscaled_path]
    assert len(done) < len(saved.shots)
    for shot in done:  # whatever finished is intact and on disk
        assert project.path(shot.video.upscaled_path).is_file()


def test_pooled_provider_gets_one_lease_per_extra_worker_and_releases_them(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    # Hold each job until three overlap so the peak does not depend on thread start-up timing.
    probe = _Probe(target=3)
    provider = _PooledProvider(probe, sample_mp4)

    upscale.upscale_videos(
        project,
        manifest,
        _StubClient(probe, sample_mp4),  # type: ignore[arg-type]
        tpl,
        max_concurrency=3,
        comfy_provider=provider,  # type: ignore[arg-type]
    )

    assert provider.leases == 2  # the primary client plus two leased extras
    assert provider.releases == 2
    assert set(probe.per_client) == {"primary", "leased-1", "leased-2"}
    assert probe.peak == 3


def test_static_provider_shares_the_primary_client_and_leases_nothing(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    probe = _Probe()

    class _CountingStatic(StaticComfyProvider):
        leases = 0

        def lease(self, project: Any) -> Any:
            type(self).leases += 1
            return super().lease(project)

    upscale.upscale_videos(
        project,
        manifest,
        _StubClient(probe, sample_mp4),  # type: ignore[arg-type]
        tpl,
        max_concurrency=3,
        comfy_provider=_CountingStatic(),
    )

    assert _CountingStatic.leases == 0
    assert set(probe.per_client) == {"primary"}


@pytest.mark.parametrize("bad", [0, -1, True, 2.5])
def test_upscale_rejects_an_invalid_concurrency(
    project, analysis, sample_png, sample_mp4, bad
) -> None:
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    with pytest.raises(ConfigError, match="max_concurrency"):
        upscale.upscale_videos(
            project,
            manifest,
            _StubClient(_Probe(), sample_mp4),  # type: ignore[arg-type]
            tpl,
            max_concurrency=bad,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(("ready", "expected_leases"), [(0, 0), (1, 0), (2, 1)])
def test_pooled_provider_leases_only_for_shots_that_need_upscaling(
    project, analysis, sample_png, sample_mp4, ready, expected_leases
) -> None:
    """Endpoints are leased for real work only, never for idle workers above the job count."""
    manifest, tpl = _ready_shots(project, analysis, sample_png, sample_mp4)
    for shot in manifest.shots[ready:]:
        shot.video.selected_attempt = None  # nothing selected: skipped without a job
    project.save_manifest(manifest)
    probe = _Probe()
    provider = _PooledProvider(probe, sample_mp4)

    done = upscale.upscale_videos(
        project,
        manifest,
        _StubClient(probe, sample_mp4),  # type: ignore[arg-type]
        tpl,
        max_concurrency=8,
        comfy_provider=provider,  # type: ignore[arg-type]
    )

    assert len(done) == ready
    assert provider.leases == expected_leases
    assert provider.releases == expected_leases
