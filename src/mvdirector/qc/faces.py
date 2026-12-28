# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Face analysis behind small protocols, with optional-dependency implementations.

The QC checks depend only on the protocols, so tests use fakes and the heavy
libraries (insightface, mediapipe) are needed only when the checks really run.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar, runtime_checkable

import httpx
import numpy as np
from PIL import Image

from mvdirector.errors import DependencyMissing
from mvdirector.qc.common import download_cached_model

log = logging.getLogger(__name__)
_ModelT = TypeVar("_ModelT")

_FACE_DETECTOR_MODEL = (
    "blaze_face_full_range.tflite",
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_full_range/float16/1/blaze_face_full_range.tflite",
)
_FACE_LANDMARKER_MODEL = (
    "face_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task",
)


def _mediapipe_cache_dir() -> Path:
    override = os.environ.get("MVD_MEDIAPIPE_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return base / "mvdirector" / "mediapipe"


def _ensure_mediapipe_model(filename: str, url: str, model_path: Path | None = None) -> Path:
    return download_cached_model(
        filename,
        url,
        _mediapipe_cache_dir(),
        model_path=model_path,
        label="MediaPipe model",
        env_var="MVD_MEDIAPIPE_CACHE_DIR",
        timeout=60.0,
        client_factory=httpx.Client,
    )


def _load_mediapipe_model(
    create: Callable[[Path], _ModelT], filename: str, url: str, model_path: Path | None
) -> tuple[_ModelT, Path]:
    """Resolve a model file and build the task, re-downloading a corrupt cached copy once."""
    resolved = _ensure_mediapipe_model(filename, url, model_path=model_path)
    try:
        return create(resolved), resolved
    except (RuntimeError, ValueError, OSError) as exc:
        if model_path is not None:
            raise DependencyMissing(
                f"MediaPipe could not load the model file {resolved}: {exc}"
            ) from exc
        log.warning(
            "Cached MediaPipe model %s failed to load (%s); downloading again", resolved, exc
        )
        try:
            resolved.unlink(missing_ok=True)
        except OSError as unlink_exc:
            raise DependencyMissing(
                f"Cached MediaPipe model {resolved} failed to load ({exc}) and could not be "
                f"removed ({unlink_exc}). Delete or replace it, or set "
                "qc.on_missing_dependency: skip in project.yaml."
            ) from exc
        resolved = _ensure_mediapipe_model(filename, url)
        try:
            return create(resolved), resolved
        except (RuntimeError, ValueError, OSError) as retry_exc:
            with contextlib.suppress(OSError):
                resolved.unlink(missing_ok=True)
            raise DependencyMissing(
                f"MediaPipe could not load the freshly downloaded model {resolved}: {retry_exc}. "
                "Retry, or set qc.on_missing_dependency: skip in project.yaml."
            ) from retry_exc


def _import_mediapipe_tasks(feature: str) -> tuple[Any, Any, Any]:
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        _ = mp.Image, mp.ImageFormat, vision.FaceDetector, vision.FaceLandmarker
        return mp, BaseOptions, vision
    except (ImportError, AttributeError) as exc:
        raise DependencyMissing(
            f"mediapipe with the Tasks Vision API ({feature}) is not available. "
            "Install the 'qc' extra to enable face/lip-sync checks, or set "
            "qc.on_missing_dependency: skip in project.yaml."
        ) from exc


def _validate_rgb_image(image: np.ndarray) -> bool:
    """Validate an HxWx3 RGB array; return False if empty, raise ValueError if malformed."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an HxWx3 RGB image, got shape {image.shape}")
    return image.shape[0] > 0 and image.shape[1] > 0


def _to_mp_image(mp_module: Any, image: np.ndarray) -> Any:
    rgb = np.ascontiguousarray(image, dtype=np.uint8)
    return mp_module.Image(image_format=mp_module.ImageFormat.SRGB, data=rgb)


@dataclass(frozen=True)
class Face:
    height_fraction: float  # face box height / frame height
    embedding: np.ndarray | None = None  # L2-normalized identity vector, when available
    bbox: tuple[int, int, int, int] | None = None  # (x1, y1, x2, y2) in frame pixels, when known
    confidence: float | None = None  # detector confidence in [0, 1], when reported


class FaceAnalyzer(Protocol):
    def faces(self, image: np.ndarray) -> list[Face]:
        """Faces in an RGB image, largest first."""


class MouthTracker(Protocol):
    def track(self, frames: list[np.ndarray]) -> np.ndarray:
        """Mouth opening per frame (lip gap / face height); NaN where no face is found."""


@dataclass(frozen=True)
class StillFaceReadiness:
    """Deterministic Frame-1 mouth openness and horizontal head yaw for one detected face."""

    mouth_openness: float
    yaw_deg: float | None = None
    face_height_fraction: float = 0.0


@runtime_checkable
class StillFaceLandmarker(Protocol):
    """Protocol for single-image face landmark readiness inspection (mouth gap and head yaw)."""

    def analyze_still(self, image: np.ndarray, *, max_faces: int = 1) -> list[StillFaceReadiness]:
        """Return detected face readiness measurements for an HxWx3 RGB still, largest first."""


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator > 0 else 0.0


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


class IdentityReference:
    """Identity anchor images (and averaged lead embedding) for a shot's visible cast.

    Given several images (the face and angled panels of a reference sheet), it averages their
    embeddings. A single frontal image under-scores a correct face seen at an angle; the average
    over several angles is a steadier target. For multi-character shots, ``character_references``
    retains per-character reference panels in visible-cast order so vision identity QC can run
    per-frame 1-to-1 bipartite matching across every visible performer.
    """

    def __init__(
        self,
        analyzer: FaceAnalyzer | None,
        reference_images: Path | list[Path],
        *,
        character_references: Sequence[tuple[str, Sequence[Path]]] | None = None,
    ) -> None:
        self._analyzer = analyzer
        base_paths = (
            [reference_images] if isinstance(reference_images, Path) else list(reference_images)
        )
        normalized_chars: list[tuple[str, list[Path]]] = []
        if character_references:
            for label, paths in character_references:
                cleaned = [p for p in paths]
                if cleaned:
                    normalized_chars.append((str(label), cleaned))
        self._character_references: list[tuple[str, list[Path]]] = normalized_chars
        # Keep .paths strictly lead-only for backward compatibility with InsightFace embeddings
        # and RemoteLocalQCExecutor (which reconstructs IdentityReference(faces, reference.paths)).
        if base_paths:
            self._paths = base_paths
        elif normalized_chars:
            self._paths = list(normalized_chars[0][1])
        else:
            self._paths = []
        self._embedding: np.ndarray | None = None
        self._lock = threading.Lock()

    def bind_analyzer(self, analyzer: FaceAnalyzer | None) -> IdentityReference:
        """Attach ``analyzer`` if this reference was built without one (remote-QC hosts)."""
        if analyzer is not None and self._analyzer is None:
            with self._lock:
                if self._analyzer is None:
                    self._analyzer = analyzer
        return self

    @property
    def paths(self) -> list[Path]:
        """Reference images, most reliable identity anchor first (face, front, three-quarter)."""
        return list(self._paths)

    @property
    def character_references(self) -> list[tuple[str, list[Path]]]:
        """Per-character reference panels in visible-cast order."""
        if self._character_references:
            return [(label, list(paths)) for label, paths in self._character_references]
        if self._paths:
            return [("", list(self._paths))]
        return []

    @property
    def is_multi_character(self) -> bool:
        """True when references for 2+ distinct characters are attached to this shot."""
        return len(self._character_references) >= 2

    @property
    def embedding(self) -> np.ndarray:
        cached = self._embedding
        if cached is not None:
            return cached
        with self._lock:
            if self._embedding is None:
                if self._analyzer is None:
                    raise ValueError("Face analyzer unavailable for computing identity embeddings")
                lead_paths = (
                    self._character_references[0][1] if self._character_references else self._paths
                )
                vectors = []
                for path in lead_paths:
                    faces = self._analyzer.faces(load_rgb(path))
                    if faces and faces[0].embedding is not None:
                        vector = np.asarray(faces[0].embedding, dtype=np.float64)
                        vectors.append(vector / max(float(np.linalg.norm(vector)), 1e-12))
                if not vectors:
                    names = ", ".join(path.name for path in lead_paths)
                    raise ValueError(f"No face found in the reference image(s): {names}")
                mean = np.mean(vectors, axis=0)
                self._embedding = mean / max(float(np.linalg.norm(mean)), 1e-12)
            return self._embedding

    def similarity(self, face: Face) -> float | None:
        if face.embedding is None:
            return None
        return cosine_similarity(self.embedding, face.embedding)


class MediaPipeFaceAnalyzer:
    """Commercially permissive (Apache-2.0) FaceAnalyzer using MediaPipe Face Detector.

    Detects faces and measures ``height_fraction`` for ``face_present`` and ``face_framing``
    without non-commercial embedding weights (leaving identity checks to ``vision_character``).
    """

    def __init__(self, model_path: Path | None = None) -> None:
        mp, base_options_cls, vision = _import_mediapipe_tasks("FaceDetector")
        self._mp = mp

        def create(path: Path) -> Any:
            options = vision.FaceDetectorOptions(
                base_options=base_options_cls(model_asset_path=str(path)),
                running_mode=vision.RunningMode.IMAGE,
                min_detection_confidence=0.5,
            )
            return vision.FaceDetector.create_from_options(options)

        self._detector, _ = _load_mediapipe_model(create, *_FACE_DETECTOR_MODEL, model_path)
        self._closed = False
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._detector.close()

    def __enter__(self) -> MediaPipeFaceAnalyzer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def faces(self, image: np.ndarray) -> list[Face]:
        with self._lock:
            if self._closed:
                raise RuntimeError("MediaPipeFaceAnalyzer has been closed")
        if not _validate_rgb_image(image):
            return []
        frame_height, frame_width = image.shape[0], image.shape[1]
        mp_image = _to_mp_image(self._mp, image)
        with self._lock:
            if self._closed:
                raise RuntimeError("MediaPipeFaceAnalyzer has been closed")
            result = self._detector.detect(mp_image)
        found: list[Face] = []
        for detection in result.detections or []:
            box = detection.bounding_box
            height_fraction = float(np.clip(box.height / frame_height, 0.0, 1.0))
            if height_fraction <= 0:
                continue
            bbox: tuple[int, int, int, int] | None = None
            origin_x = getattr(box, "origin_x", None)
            origin_y = getattr(box, "origin_y", None)
            box_w = getattr(box, "width", None)
            if origin_x is not None and origin_y is not None and box_w is not None:
                x1 = max(0, min(frame_width, int(round(origin_x))))
                y1 = max(0, min(frame_height, int(round(origin_y))))
                x2 = max(x1, min(frame_width, int(round(origin_x + box_w))))
                y2 = max(y1, min(frame_height, int(round(origin_y + box.height))))
                if x2 > x1 and y2 > y1:
                    bbox = (x1, y1, x2, y2)
            cats = getattr(detection, "categories", None) or []
            raw_score = getattr(cats[0], "score", None) if cats else None
            conf = float(raw_score) if raw_score is not None else None
            found.append(
                Face(height_fraction=height_fraction, embedding=None, bbox=bbox, confidence=conf)
            )
        return sorted(found, key=lambda face: face.height_fraction, reverse=True)


class InsightFaceAnalyzer:
    """FaceAnalyzer using insightface's buffalo_l models on CPU (non-commercial weights)."""

    def __init__(self) -> None:
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise DependencyMissing(
                "insightface is not installed. Install the 'insightface' extra to enable "
                "InsightFace embedding checks."
            ) from exc
        self._app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self._app.prepare(ctx_id=-1, det_size=(640, 640))
        self._lock = threading.Lock()

    def faces(self, image: np.ndarray) -> list[Face]:
        if not _validate_rgb_image(image):
            return []
        height, width = image.shape[0], image.shape[1]
        bgr = image[:, :, ::-1]
        with self._lock:
            detected = self._app.get(bgr)
        found = []
        for f in detected:  # insightface expects BGR
            x1 = max(0, min(width, int(round(float(f.bbox[0])))))
            y1 = max(0, min(height, int(round(float(f.bbox[1])))))
            x2 = max(x1, min(width, int(round(float(f.bbox[2])))))
            y2 = max(y1, min(height, int(round(float(f.bbox[3])))))
            height_fraction = float(np.clip(float(f.bbox[3] - f.bbox[1]) / height, 0.0, 1.0))
            embedding = np.asarray(f.normed_embedding) if f.normed_embedding is not None else None
            found.append(
                Face(
                    height_fraction=height_fraction,
                    embedding=embedding,
                    bbox=(x1, y1, x2, y2) if (x2 > x1 and y2 > y1) else None,
                )
            )
        return sorted(found, key=lambda face: face.height_fraction, reverse=True)


def _yaw_deg_from_matrix(matrix: Any) -> float | None:
    """Extract horizontal head yaw (degrees, 0 = frontal) from a 4x4 facial transform matrix."""
    try:
        mat = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if mat.ndim != 2 or mat.shape[0] < 3 or mat.shape[1] < 3:
        return None
    m02, m22 = float(mat[0, 2]), float(mat[2, 2])
    if not (math.isfinite(m02) and math.isfinite(m22)) or (abs(m02) <= 1e-9 and abs(m22) <= 1e-9):
        return None
    return float(math.degrees(math.atan2(m02, m22)))


def _extract_still_readiness(result: Any, *, max_faces: int) -> list[StillFaceReadiness]:
    """Convert a MediaPipe FaceLandmarker result into largest-first StillFaceReadiness entries."""
    face_landmarks = getattr(result, "face_landmarks", None) or []
    matrices = getattr(result, "facial_transformation_matrixes", None) or []
    found: list[StillFaceReadiness] = []
    for idx, points in enumerate(face_landmarks):
        meas = MediaPipeMouthTracker._mouth_measurement(points)
        if meas is None:
            continue
        _, openness = meas
        if not math.isfinite(openness) or openness < 0.0:
            continue
        chin_y = float(points[MediaPipeMouthTracker._CHIN].y)
        forehead_y = float(points[MediaPipeMouthTracker._FOREHEAD].y)
        face_h = float(np.clip(abs(chin_y - forehead_y), 0.0, 1.0))
        yaw_deg = _yaw_deg_from_matrix(matrices[idx]) if idx < len(matrices) else None
        found.append(StillFaceReadiness(float(openness), yaw_deg, face_h))
    found.sort(key=lambda item: item.face_height_fraction, reverse=True)
    return found[: max(1, int(max_faces))]


def _create_still_landmarker(vision: Any, base_options_cls: Any, path: Path, num_faces: int) -> Any:
    return vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=base_options_cls(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=num_faces,
            output_facial_transformation_matrixes=True,
        )
    )


class MediaPipeStillFaceLandmarker:
    """Single-image MediaPipe FaceLandmarker measuring Frame-1 mouth gap and head yaw."""

    def __init__(
        self,
        *,
        max_faces: int = 4,
        model_path: Path | None = None,
        require_available: bool = False,
    ) -> None:
        self._max_faces = max(1, min(4, int(max_faces)))
        self._mp: Any = None
        self._landmarker: Any = None
        self._closed = False
        self._lock = threading.Lock()
        self.unavailable_reason: str | None = None
        try:
            mp, base_options_cls, vision = _import_mediapipe_tasks("FaceLandmarker")
            self._mp = mp
            self._landmarker, _ = _load_mediapipe_model(
                lambda p: _create_still_landmarker(vision, base_options_cls, p, self._max_faces),
                *_FACE_LANDMARKER_MODEL,
                model_path,
            )
        except (DependencyMissing, OSError, RuntimeError, ValueError) as exc:
            if require_available:
                if isinstance(exc, DependencyMissing):
                    raise
                raise DependencyMissing(f"MediaPipe FaceLandmarker failed to load: {exc}") from exc
            self.unavailable_reason = str(exc)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            landmarker, self._landmarker = self._landmarker, None
        if landmarker is not None:
            with contextlib.suppress(Exception):
                landmarker.close()

    def __enter__(self) -> MediaPipeStillFaceLandmarker:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def analyze_still(self, image: np.ndarray, *, max_faces: int = 1) -> list[StillFaceReadiness]:
        if not _validate_rgb_image(image):
            return []
        with self._lock:
            if self._closed or self._landmarker is None or self._mp is None:
                return []
            result = self._landmarker.detect(_to_mp_image(self._mp, image))
        return _extract_still_readiness(result, max_faces=max_faces)


class MediaPipeMouthTracker:
    """MouthTracker using MediaPipe Face Landmarker."""

    # Face Landmarker landmark indices: inner upper/lower lip, forehead top, chin, nose tip.
    _UPPER_LIP, _LOWER_LIP, _FOREHEAD, _CHIN, _CENTER = 13, 14, 10, 152, 1
    # Standard MediaPipe outer-lip contour indices for normalized mouth bounding box estimation.
    _MOUTH_OUTER_INDICES: tuple[int, ...] = (
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
        291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
    )  # fmt: skip

    def __init__(self, model_path: Path | None = None) -> None:
        mp, base_options_cls, vision = _import_mediapipe_tasks("FaceLandmarker")
        self._mp = mp
        self._base_options_cls = base_options_cls
        self._vision = vision
        self._still_lock = threading.Lock()
        self._still_landmarker: Any = None
        self._closed = False
        self._local = threading.local()

        def probe(path: Path) -> Path:
            # Open the landmarker once so a corrupt cached model fails here, not mid-run.
            with vision.FaceLandmarker.create_from_options(self._options(path, 1)):
                return path

        _, self._model_path = _load_mediapipe_model(probe, *_FACE_LANDMARKER_MODEL, model_path)

    def close(self) -> None:
        with self._still_lock:
            self._closed = True
            landmarker, self._still_landmarker = self._still_landmarker, None
        if landmarker is not None:
            with contextlib.suppress(Exception):
                landmarker.close()

    def __enter__(self) -> MediaPipeMouthTracker:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def analyze_still(self, image: np.ndarray, *, max_faces: int = 1) -> list[StillFaceReadiness]:
        """Inspect one still frame for Frame-1 mouth openness and horizontal head yaw."""
        if not _validate_rgb_image(image):
            return []
        with self._still_lock:
            if self._closed:
                return []
            if self._still_landmarker is None:
                self._still_landmarker = _create_still_landmarker(
                    self._vision, self._base_options_cls, self._model_path, 4
                )
            result = self._still_landmarker.detect(_to_mp_image(self._mp, image))
        return _extract_still_readiness(result, max_faces=max_faces)

    @property
    def last_mouth_box(self) -> tuple[float, float, float, float] | None:
        return getattr(self._local, "last_mouth_box", None)

    @last_mouth_box.setter
    def last_mouth_box(self, value: tuple[float, float, float, float] | None) -> None:
        self._local.last_mouth_box = value

    def _options(self, path: Path, num_faces: int) -> Any:
        return self._vision.FaceLandmarkerOptions(
            base_options=self._base_options_cls(model_asset_path=str(path)),
            running_mode=self._vision.RunningMode.VIDEO,
            num_faces=num_faces,
        )

    @classmethod
    def _mouth_measurement(cls, points: list[Any]) -> tuple[float, float] | None:
        if len(points) <= cls._CHIN:
            return None
        chin_y = points[cls._CHIN].y
        forehead_y = points[cls._FOREHEAD].y
        upper_y = points[cls._UPPER_LIP].y
        lower_y = points[cls._LOWER_LIP].y
        center_x = points[cls._CENTER].x
        if None in (chin_y, forehead_y, upper_y, lower_y, center_x):
            return None
        if not all(
            math.isfinite(float(v)) for v in (chin_y, forehead_y, upper_y, lower_y, center_x)
        ):
            return None
        face_height = abs(float(chin_y) - float(forehead_y))
        if face_height <= 0.0:
            return None
        lip_gap = abs(float(lower_y) - float(upper_y))
        return float(center_x), float(lip_gap / face_height)

    @classmethod
    def _mouth_box_from_landmarks(cls, pts: list[Any]) -> tuple[float, float, float, float] | None:
        if len(pts) <= max(cls._MOUTH_OUTER_INDICES):
            return None
        coords = [(pts[i].x, pts[i].y) for i in cls._MOUTH_OUTER_INDICES]
        if any(x is None or y is None for x, y in coords):
            return None
        xs, ys = [float(x) for x, _ in coords], [float(y) for _, y in coords]
        if not (all(np.isfinite(xs)) and all(np.isfinite(ys))):
            return None
        mnx, mxx, mny, mxy = min(xs), max(xs), min(ys), max(ys)
        if mxx <= mnx or mxy <= mny:
            return None
        px, py = max(0.015, (mxx - mnx) * 0.25), max(0.015, (mxy - mny) * 0.45)
        x1, y1, x2, y2 = (
            max(0.0, mnx - px),
            max(0.0, mny - py),
            min(1.0, mxx + px),
            min(1.0, mxy + py),
        )  # noqa: E501
        if x2 <= x1 or y2 <= y1:
            return None
        return (round(x1, 4), round(y1, 4), round(x2 - x1, 4), round(y2 - y1, 4))

    def track(self, frames: list[np.ndarray]) -> np.ndarray:
        return self.track_all(frames, max_faces=1)[0]

    def track_all(self, frames: list[np.ndarray], max_faces: int = 2) -> list[np.ndarray]:
        """Track up to ``max_faces`` mouths across frames, ordered stably across frames."""
        limit = max(1, max_faces)
        tracks = [np.full(len(frames), np.nan) for _ in range(limit)]
        self.last_mouth_box = None
        if not frames:
            return tracks[:1]
        anchors: list[float | None] = [None] * limit
        slot_boxes: list[list[tuple[float, float, float, float]]] = [[] for _ in range(limit)]
        options = self._options(self._model_path, limit)
        with self._vision.FaceLandmarker.create_from_options(options) as landmarker:
            for index, frame in enumerate(frames):
                if not _validate_rgb_image(frame):
                    continue
                # VIDEO mode requires strictly monotonically increasing timestamps in milliseconds.
                result = landmarker.detect_for_video(_to_mp_image(self._mp, frame), index * 33)
                if not result.face_landmarks:
                    continue
                detections = []
                for face in result.face_landmarks:
                    m = self._mouth_measurement(face)
                    if m is not None:
                        detections.append((m[0], m[1], self._mouth_box_from_landmarks(face)))
                detections.sort(key=lambda item: item[0])
                if limit == 1:
                    if detections:
                        tracks[0][index] = detections[0][1]
                        if detections[0][2] is not None:
                            slot_boxes[0].append(detections[0][2])
                    continue
                used: set[int] = set()
                for x_pos, openness, mbox in detections:
                    initialized = [
                        (i, anchors[i])
                        for i in range(limit)
                        if i not in used and anchors[i] is not None
                    ]
                    if initialized:
                        slot = min(initialized, key=lambda pair: abs(x_pos - pair[1]))[0]  # type: ignore[operator]
                        if abs(x_pos - anchors[slot]) > 0.25:  # type: ignore[operator]
                            empty = next(
                                (i for i in range(limit) if i not in used and anchors[i] is None),
                                None,
                            )
                            if empty is not None:
                                slot = empty
                    else:
                        slot = next((i for i in range(limit) if i not in used), -1)
                        if slot < 0:
                            continue
                    used.add(slot)
                    anchors[slot] = x_pos
                    tracks[slot][index] = openness
                    if mbox is not None:
                        slot_boxes[slot].append(mbox)
        primary_boxes = next((boxes for boxes in slot_boxes if boxes), [])
        if primary_boxes:
            mx, my, mw, mh = (float(np.median([b[i] for b in primary_boxes])) for i in range(4))
            cx, cy = max(0.0, min(1.0, mx)), max(0.0, min(1.0, my))
            self.last_mouth_box = (
                round(cx, 4),
                round(cy, 4),
                round(max(0.01, min(1.0 - cx, mw)), 4),
                round(max(0.01, min(1.0 - cy, mh)), 4),
            )
        active = [t for t, a in zip(tracks, anchors) if a is not None]
        return active or tracks[:1]


def derive_mouth_box_from_face_bbox(
    bbox: tuple[int, int, int, int] | None, fw: int, fh: int
) -> tuple[float, float, float, float] | None:
    """Estimate normalized ``(x, y, w, h)`` mouth box from pixel face ``(x1, y1, x2, y2)``."""
    if bbox is None or fw <= 0 or fh <= 0:
        return None
    x1, y1, x2, y2 = bbox
    face_w, face_h = x2 - x1, y2 - y1
    if face_w <= 0 or face_h <= 0:
        return None
    mx1, my1 = (
        max(0.0, min(1.0, (x1 + face_w * 0.22) / fw)),
        max(0.0, min(1.0, (y1 + face_h * 0.64) / fh)),
    )  # noqa: E501
    mx2, my2 = (
        max(mx1, min(1.0, (x1 + face_w * 0.78) / fw)),
        max(my1, min(1.0, (y1 + face_h * 0.90) / fh)),
    )  # noqa: E501
    if mx2 <= mx1 or my2 <= my1:
        return None
    return (round(mx1, 4), round(my1, 4), round(mx2 - mx1, 4), round(my2 - my1, 4))
