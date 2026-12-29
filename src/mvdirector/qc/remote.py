# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Model- and vendor-agnostic hook for offloading deterministic local QC checks."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from mvdirector.config import QCConfig, VideoConfig
from mvdirector.models import CheckResult, Manifest, Shot
from mvdirector.qc.faces import Face, FaceAnalyzer, MouthTracker
from mvdirector.qc.lipsync import LipSyncScorer

if TYPE_CHECKING:
    from mvdirector.planning.compiled import CompiledAttempt


@dataclass(frozen=True)
class LocalQCBackends:
    """In-process face, mouth and lip-sync backends used when a remote executor declines a job."""

    faces: FaceAnalyzer | None = None
    mouth: MouthTracker | None = None
    scorer: LipSyncScorer | None = None


@dataclass(frozen=True)
class RemoteImageQCResult:
    """Deterministic image QC results produced locally or by a remote worker."""

    checks: list[CheckResult]
    deferred_faces: list[Face] | None = None


@dataclass(frozen=True)
class RemoteVideoQCResult:
    """Deterministic video QC results and sampled frames for downstream vision grading."""

    checks: list[CheckResult]
    vision_frames: list[Path | np.ndarray] = field(default_factory=list)
    pending_vlm_samples: list[tuple[np.ndarray, list[Face]]] | None = None
    early_technical_fail: bool = False


@runtime_checkable
class RemoteLocalQCExecutor(Protocol):
    """Capability interface for executing deterministic image/video QC outside the host process.

    ``qc_config`` and ``video_config`` are the exact in-memory settings the host's gates were
    built with (including runtime overrides never written to ``project.yaml``); a remote worker
    must grade with them, not with whatever configuration it reloads from disk. Return ``None``
    to decline, and the host runs the same checks in-process.
    """

    def evaluate_image_local(
        self,
        *,
        path: Path,
        shot: Shot,
        manifest: Manifest,
        reference_image: Path | None,
        reference_images: list[Path],
        expected_size: tuple[int, int] | None,
        margin: float,
        effective_pass: float,
        qc_config: QCConfig,
        video_config: VideoConfig,
        compiled: CompiledAttempt | None = None,
    ) -> RemoteImageQCResult | None: ...

    def evaluate_video_local(
        self,
        *,
        path: Path,
        shot: Shot,
        manifest: Manifest,
        audio_slice: Path,
        reference_image: Path | None,
        reference_images: list[Path],
        expected_size: tuple[int, int] | None,
        prev_tail_frames: list[np.ndarray] | None,
        beat_times: list[float] | None,
        preroll_seconds: float,
        tempo_bpm: float | None,
        genre: str | None,
        margin: float,
        effective_pass: float,
        qc_config: QCConfig,
        video_config: VideoConfig,
        qc_check_plugins: Sequence[str],
        compiled: CompiledAttempt | None = None,
        outputs_audio: bool = False,
    ) -> RemoteVideoQCResult | None: ...


_REMOTE_LOCAL_QC: ContextVar[RemoteLocalQCExecutor | None] = ContextVar(
    "_REMOTE_LOCAL_QC", default=None
)


def get_remote_local_qc() -> RemoteLocalQCExecutor | None:
    """Return the active remote local-QC executor for the current execution context, if any."""
    return _REMOTE_LOCAL_QC.get()


@contextmanager
def use_remote_local_qc(
    executor: RemoteLocalQCExecutor | None,
) -> Iterator[RemoteLocalQCExecutor | None]:
    """Bind a remote local-QC executor for the duration of a generation or QC run."""
    token = _REMOTE_LOCAL_QC.set(executor)
    try:
        yield executor
    finally:
        _REMOTE_LOCAL_QC.reset(token)
