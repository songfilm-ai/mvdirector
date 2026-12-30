# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Assemble the quality gates from config, handling optional dependencies in one place."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from mvdirector.config import ProjectConfig
from mvdirector.errors import DependencyMissing
from mvdirector.llm import LLMClient
from mvdirector.qc.faces import (
    FaceAnalyzer,
    InsightFaceAnalyzer,
    MediaPipeFaceAnalyzer,
    MediaPipeMouthTracker,
    MouthTracker,
    StillFaceLandmarker,
)
from mvdirector.qc.hands import HandDetector, MediaPipeHandDetector
from mvdirector.qc.image import ImageQC
from mvdirector.qc.lipsync import LipSyncScorer
from mvdirector.qc.remote import LocalQCBackends, RemoteLocalQCExecutor, get_remote_local_qc
from mvdirector.qc.syncnet import StableSyncNetScorer
from mvdirector.qc.video import VideoQC
from mvdirector.qc.vision import VisionJudge

log = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass(frozen=True)
class QualityGates:
    image: ImageQC
    video: VideoQC
    face_analyzer: FaceAnalyzer | None
    mouth_tracker: MouthTracker | None = None
    lipsync_scorer: LipSyncScorer | None = None
    hand_detector: HandDetector | None = None
    hand_crop_enabled: bool = False
    vision_enabled: bool = False
    vision_identity_enabled: bool = False
    face_backend: str = "mediapipe"
    lipsync_backend: str = "mediapipe"
    vision_reason: str | None = None
    qc_check_plugins: tuple[str, ...] = ()
    remote_local_qc_active: bool = False
    remote_local_qc: RemoteLocalQCExecutor | None = None
    local_fallback: _LazyLocalBackends | None = None

    def close(self) -> None:
        """Release native resources held by the QC backends (a no-op for fakes)."""
        for component in (
            self.lipsync_scorer,
            self.face_analyzer,
            self.mouth_tracker,
            self.hand_detector,
            self.image,
            self.video,
            self.remote_local_qc,
            self.local_fallback,
        ):
            closer = getattr(component, "close", None)
            if callable(closer):
                closer()

    def check_summary(self) -> tuple[list[str], list[tuple[str, str]]]:
        """Return ``(active_checks, skipped_checks_with_reason)`` for run startup reporting."""
        active = ["dimensions", "sharpness", "duration", "temporal"]
        skipped: list[tuple[str, str]] = []
        has_faces = self.face_analyzer is not None or self.remote_local_qc_active
        has_lipsync = (
            self.lipsync_scorer is not None
            or self.mouth_tracker is not None
            or self.remote_local_qc_active
        )
        if has_faces:
            active.extend(["face_present", "face_framing", "no_people"])
        else:
            skipped.append(
                (
                    "face_present, face_framing, no_people",
                    f"{self.face_backend} unavailable",
                )
            )
        if has_lipsync:
            active.extend(["face_presence", "lipsync"])
        else:
            skipped.append(("face_presence, lipsync", f"{self.lipsync_backend} unavailable"))
        if self.face_backend == "insightface" and has_faces:
            active.append("identity")
        elif self.face_backend == "mediapipe":
            if has_faces and self.vision_enabled and self.vision_identity_enabled:
                active.append("identity")
            elif not has_faces:
                skipped.append(("identity", "mediapipe unavailable"))
            elif not self.vision_enabled:
                skipped.append(
                    (
                        "identity",
                        "mediapipe omits face embeddings; "
                        f"{self.vision_reason or 'vision checks disabled'}",
                    )
                )
            else:
                skipped.append(
                    (
                        "identity",
                        "mediapipe omits face embeddings and qc.vision_identity is false",
                    )
                )
        else:
            skipped.append(("identity", "insightface unavailable"))
        if self.vision_enabled:
            active.extend(["vision_spec", "vision_artifacts", "vision_character"])
        else:
            skipped.append(
                (
                    "vision_spec, vision_artifacts, vision_character",
                    self.vision_reason or "vision checks disabled",
                )
            )
        if self.hand_crop_enabled:
            if not self.vision_enabled:
                skipped.append(
                    ("hand_anatomy_crop", self.vision_reason or "vision checks disabled")
                )
            elif self.hand_detector is not None or self.remote_local_qc_active:
                active.append("hand_anatomy_crop")
            else:
                skipped.append(("hand_anatomy_crop", "mediapipe hand landmarker unavailable"))
        if self.qc_check_plugins:
            active.extend(self.qc_check_plugins)
        return active, skipped


def _optional(factory: Callable[[], T], policy: str) -> T | None:
    try:
        return factory()
    except DependencyMissing as exc:
        if policy == "fail":
            raise
        log.warning("%s The related checks will be recorded as skipped.", exc)
        return None


def _build_local_backends(
    config: ProjectConfig,
) -> tuple[FaceAnalyzer | None, MouthTracker | None, LipSyncScorer | None]:
    """Instantiate the in-process face, mouth and lip-sync backends ``config`` selects."""
    policy = config.qc.on_missing_dependency
    face_cls: Callable[[], FaceAnalyzer] = (
        InsightFaceAnalyzer if config.qc.face_backend == "insightface" else MediaPipeFaceAnalyzer
    )
    faces: FaceAnalyzer | None = _optional(face_cls, policy)
    mouth: MouthTracker | None = None
    scorer: LipSyncScorer | None = None
    try:
        if config.qc.lipsync_backend == "stable_syncnet":
            model_path = (
                Path(config.qc.syncnet_model_path) if config.qc.syncnet_model_path else None
            )
            shared_mp = faces if isinstance(faces, MediaPipeFaceAnalyzer) else None
            scorer = _optional(
                lambda: StableSyncNetScorer(
                    model_path=model_path,
                    device=config.qc.syncnet_device,
                    face_analyzer=shared_mp,
                ),
                policy,
            )
        else:
            mouth = _optional(MediaPipeMouthTracker, policy)
    except Exception:
        closer = getattr(faces, "close", None)
        if callable(closer):
            closer()
        raise
    return faces, mouth, scorer


class _LazyLocalBackends:
    """Builds the in-process QC backends on first use, for when a remote executor declines.

    With a remote executor bound, the host skips loading face/lip-sync models up front. A remote
    call that returns ``None`` (endpoint down, storage unsupported, transient error) must still be
    graded by the same deterministic checks, so the fallback loads them here, once, on demand.
    """

    def __init__(self, config: ProjectConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._backends: LocalQCBackends | None = None
        self._closed = False

    def get(self) -> LocalQCBackends:
        with self._lock:
            if self._closed:
                raise RuntimeError("local QC fallback backends already closed")
            if self._backends is None:
                faces, mouth, scorer = _build_local_backends(self._config)
                self._backends = LocalQCBackends(faces=faces, mouth=mouth, scorer=scorer)
            return self._backends

    def close(self) -> None:
        with self._lock:
            self._closed = True
            backends, self._backends = self._backends, None
        if backends is None:
            return
        for component in (backends.scorer, backends.faces, backends.mouth):
            closer = getattr(component, "close", None)
            if callable(closer):
                closer()


def build_quality_gates(config: ProjectConfig, llm: LLMClient | None) -> QualityGates:
    remote = get_remote_local_qc()
    faces: FaceAnalyzer | None = None
    mouth: MouthTracker | None = None
    scorer: LipSyncScorer | None = None
    lazy_local: _LazyLocalBackends | None = None
    if remote is None:
        faces, mouth, scorer = _build_local_backends(config)
    else:
        lazy_local = _LazyLocalBackends(config)
    vision = (
        VisionJudge(
            llm,
            blind_observer=config.qc.vision_blind_observer,
            extra_learned_rules=config.planning.learned_rules,
        )
        if (llm is not None and config.qc.vision_enabled)
        else None
    )
    vision_reason: str | None = None
    if vision is None:
        vision_reason = "llm.enabled is false" if llm is None else "qc.vision_enabled is false"
        log.warning("Vision checks are off (%s).", vision_reason)
    hand_detector: HandDetector | None = None
    if config.qc.image.hand_crop_check and vision is not None and remote is None:
        try:
            hand_detector = _optional(
                lambda: MediaPipeHandDetector(
                    max_hands=min(8, max(4, config.qc.image.hand_crop_max_crops)),
                    require_available=True,
                ),
                config.qc.on_missing_dependency,
            )
        except Exception:
            for component in (scorer, faces, mouth):
                closer = getattr(component, "close", None)
                if callable(closer):
                    closer()
            raise
    return QualityGates(
        image=ImageQC(
            config.qc,
            config.video,
            faces,
            vision,
            opening_seconds=config.planning.opening_seconds,
            remote_local_qc=remote,
            local_fallback=lazy_local.get if lazy_local is not None else None,
            hand_detector=hand_detector,
            face_landmarker=(mouth if isinstance(mouth, StillFaceLandmarker) else None),
        ),
        video=VideoQC(
            config.qc,
            config.video,
            faces,
            mouth,
            vision,
            lipsync_scorer=scorer,
            qc_check_plugins=config.plugins.qc_checks,
            opening_seconds=config.planning.opening_seconds,
            remote_local_qc=remote,
            local_fallback=lazy_local.get if lazy_local is not None else None,
        ),
        face_analyzer=faces,
        mouth_tracker=mouth,
        lipsync_scorer=scorer,
        hand_detector=hand_detector,
        hand_crop_enabled=config.qc.image.hand_crop_check,
        vision_enabled=vision is not None,
        vision_identity_enabled=config.qc.vision_identity,
        face_backend=config.qc.face_backend,
        lipsync_backend=config.qc.lipsync_backend,
        vision_reason=vision_reason,
        qc_check_plugins=tuple(dict.fromkeys(config.plugins.qc_checks)),
        remote_local_qc_active=remote is not None,
        remote_local_qc=remote,
        local_fallback=lazy_local,
    )
