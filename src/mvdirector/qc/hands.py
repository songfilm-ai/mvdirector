# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Native-resolution hand localization and cropping for pause-test still QC.

Full-frame Vision QC downscales stills to ``MAX_IMAGE_SIDE`` (1024 px), leaving hands on
medium/wide shots too small to verify finger count, thumb side, knuckles, and nail placement.
This module locates hand regions on the native-resolution image and extracts square-padded
1:1 pixel crops behind a small :class:`HandDetector` protocol so tests and alternate backends
(e.g. pose keypoints or stylized detectors) can plug in cleanly.
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from mvdirector.errors import DependencyMissing
from mvdirector.qc.faces import _load_mediapipe_model, _validate_rgb_image

log = logging.getLogger(__name__)

_HAND_LANDMARKER_MODEL = (
    "hand_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task",
)
_DEFAULT_PAD_RATIO = 0.45
_DEFAULT_DEDUP_IOU = 0.55
# Frames at least this large are also scanned as overlapping tiles (small hands on wide shots).
_TILE_MIN_SIDE = 640
# Crops are enlarged to at least this side before the VLM sees them (see enlarge_crop_for_judge).
_JUDGE_MIN_CROP_SIDE = 448


@dataclass(frozen=True)
class HandBox:
    """Pixel-space bounding box of one detected hand on the native-resolution still."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float | None = None
    source: str = "hand_landmarker"

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def max_side(self) -> int:
        return max(self.width, self.height)

    @property
    def area(self) -> int:
        return self.width * self.height


class HandDetector(Protocol):
    """Protocol for detecting pixel-space hand boxes on an HxWx3 RGB still."""

    def detect(self, image: np.ndarray) -> list[HandBox]: ...


def _contained_fraction(inner: HandBox, outer: HandBox) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer``."""
    ix = max(0, min(inner.x2, outer.x2) - max(inner.x1, outer.x1))
    iy = max(0, min(inner.y2, outer.y2) - max(inner.y1, outer.y1))
    return (ix * iy) / float(inner.area) if inner.area > 0 else 0.0


def _touches_interior_tile_edge(
    box: HandBox, ox: int, oy: int, tile_w: int, tile_h: int, img_w: int, img_h: int
) -> bool:
    """True when ``box`` touches a tile edge that is not also the frame edge (likely truncated)."""
    margin = 2
    return (
        (ox > 0 and box.x1 <= ox + margin)
        or (oy > 0 and box.y1 <= oy + margin)
        or (ox + tile_w < img_w and box.x2 >= ox + tile_w - margin)
        or (oy + tile_h < img_h and box.y2 >= oy + tile_h - margin)
    )


def _box_iou(a: HandBox, b: HandBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    return inter / float(union) if union > 0 else 0.0


def crop_hand_boxes(
    image: np.ndarray,
    boxes: Sequence[HandBox],
    *,
    pad_ratio: float = _DEFAULT_PAD_RATIO,
    min_box_px: int = 32,
    max_crops: int = 4,
    dedup_iou: float = _DEFAULT_DEDUP_IOU,
) -> list[tuple[HandBox, np.ndarray]]:
    """Extract square-padded native-resolution RGB crops for detected hands.

    Sorts detections by area descending, drops boxes smaller than ``min_box_px`` or heavily
    overlapping an already-kept box (``IoU >= dedup_iou``), and pads each kept box into a square
    crop clamped to image bounds without resizing.
    """
    if not _validate_rgb_image(image):
        return []
    if (
        isinstance(min_box_px, bool)
        or isinstance(max_crops, bool)
        or isinstance(pad_ratio, bool)
        or isinstance(dedup_iou, bool)
        or not math.isfinite(pad_ratio)
        or not math.isfinite(dedup_iou)
        or pad_ratio < 0.0
        or dedup_iou <= 0.0
        or dedup_iou > 1.0
        or max_crops < 1
    ):
        return []

    img_h, img_w = int(image.shape[0]), int(image.shape[1])
    min_side = max(1, int(min_box_px))
    min_short_side = max(8, min_side // 4)
    clamped: list[HandBox] = []
    for box in boxes:
        x1 = max(0, min(img_w, int(box.x1)))
        y1 = max(0, min(img_h, int(box.y1)))
        x2 = max(0, min(img_w, int(box.x2)))
        y2 = max(0, min(img_h, int(box.y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        cbox = HandBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=box.confidence, source=box.source)
        if cbox.max_side >= min_side and min(cbox.width, cbox.height) >= min_short_side:
            clamped.append(cbox)

    def _sort_key(b: HandBox) -> tuple[int, float]:
        conf = (
            float(b.confidence)
            if (b.confidence is not None and math.isfinite(float(b.confidence)))
            else -1.0
        )
        return (b.area, conf)

    clamped.sort(key=_sort_key, reverse=True)
    kept: list[HandBox] = []
    for cand in clamped:
        if any(_box_iou(cand, prev) >= dedup_iou for prev in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_crops:
            break

    crops: list[tuple[HandBox, np.ndarray]] = []
    for box in kept:
        cx = 0.5 * (box.x1 + box.x2)
        cy = 0.5 * (box.y1 + box.y2)
        side = int(math.ceil(box.max_side * (1.0 + 2.0 * pad_ratio)))
        side = max(box.max_side, min(side, max(img_w, img_h)))
        half = side / 2.0
        rx1 = max(0, int(math.floor(cx - half)))
        ry1 = max(0, int(math.floor(cy - half)))
        rx2 = min(img_w, int(math.ceil(cx + half)))
        ry2 = min(img_h, int(math.ceil(cy + half)))
        if rx2 <= rx1 or ry2 <= ry1:
            continue
        crop = np.ascontiguousarray(image[ry1:ry2, rx1:rx2])
        crops.append((box, crop))
    return crops


class MediaPipeHandDetector:
    """Lazy MediaPipe Tasks ``HandLandmarker`` backend returning pixel-space :class:`HandBox`es."""

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        max_hands: int = 4,
        min_confidence: float = 0.45,
        require_available: bool = False,
    ) -> None:
        self._model_path = model_path
        self._max_hands = max(1, min(8, int(max_hands)))
        self._min_confidence = max(0.05, min(0.99, float(min_confidence)))
        self._lock = threading.Lock()
        self._landmarker: Any = None
        self._unavailable_reason: str | None = None
        self._closed = False
        if require_available and self._ensure_landmarker() is None:
            raise DependencyMissing(
                self._unavailable_reason or "mediapipe HandLandmarker unavailable"
            )

    def __enter__(self) -> MediaPipeHandDetector:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def unavailable_reason(self) -> str | None:
        with self._lock:
            return self._unavailable_reason

    def _ensure_landmarker(self) -> Any | None:
        with self._lock:
            if self._closed:
                return None
            if self._landmarker is not None:
                return self._landmarker
            if self._unavailable_reason is not None:
                return None
            try:
                import mediapipe as mp
                from mediapipe.tasks.python import BaseOptions, vision

                _ = mp.Image, mp.ImageFormat, vision.HandLandmarker, vision.HandLandmarkerOptions
            except (ImportError, AttributeError) as exc:
                self._unavailable_reason = f"mediapipe HandLandmarker unavailable: {exc}"
                log.warning("Hand-crop detector disabled: %s", self._unavailable_reason)
                return None

            def _create(resolved: Path) -> Any:
                opts = vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(resolved)),
                    num_hands=self._max_hands,
                    min_hand_detection_confidence=self._min_confidence,
                    min_hand_presence_confidence=self._min_confidence,
                )
                return vision.HandLandmarker.create_from_options(opts)

            try:
                self._landmarker, _ = _load_mediapipe_model(
                    _create,
                    _HAND_LANDMARKER_MODEL[0],
                    _HAND_LANDMARKER_MODEL[1],
                    self._model_path,
                )
            except (DependencyMissing, OSError, RuntimeError, ValueError) as exc:
                self._unavailable_reason = str(exc)
                log.warning("Hand-crop detector disabled: %s", exc)
                return None
            return self._landmarker

    def detect(self, image: np.ndarray) -> list[HandBox]:
        """Detect hands on the full frame, then on overlapping tiles for small hands.

        MediaPipe's palm detector runs on a small resize of whatever it is given, so hands that
        are only a few percent of a wide frame are often missed on the full image. Large frames
        are therefore also scanned as a 2x2 grid of overlapping 2/3-size tiles (any hand smaller
        than a third of the frame fits whole inside one tile); tile hits that touch an interior
        tile edge or are already covered by a kept box are dropped.
        """
        if not _validate_rgb_image(image):
            return []
        if self._ensure_landmarker() is None:
            return []
        rgb = np.ascontiguousarray(image, dtype=np.uint8)
        img_h, img_w = int(rgb.shape[0]), int(rgb.shape[1])
        found = self._detect_region(rgb, 0, 0)
        if found is None:
            return []
        boxes = list(found)
        if max(img_w, img_h) < _TILE_MIN_SIDE:
            return boxes
        tile_w, tile_h = (2 * img_w) // 3, (2 * img_h) // 3
        for oy in (0, img_h - tile_h):
            for ox in (0, img_w - tile_w):
                tile = np.ascontiguousarray(rgb[oy : oy + tile_h, ox : ox + tile_w])
                tile_boxes = self._detect_region(tile, ox, oy)
                if tile_boxes is None:
                    return boxes
                for cand in tile_boxes:
                    if _touches_interior_tile_edge(cand, ox, oy, tile_w, tile_h, img_w, img_h):
                        continue
                    if any(_contained_fraction(cand, kept) >= 0.6 for kept in boxes):
                        continue
                    boxes.append(cand)
        return boxes

    def _detect_region(self, rgb: np.ndarray, ox: int, oy: int) -> list[HandBox] | None:
        """Run the landmarker on ``rgb`` and return boxes offset by ``(ox, oy)``.

        Returns ``None`` once the detector is closed so callers stop scanning tiles.
        """
        import mediapipe as mp

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            if self._closed or self._landmarker is None:
                return None
            try:
                result = self._landmarker.detect(mp_img)
            except (RuntimeError, ValueError) as exc:
                log.warning("Hand-crop detector failed on frame: %s", exc)
                return []
        hand_lms_list = getattr(result, "hand_landmarks", None) or []
        handedness_list = getattr(result, "handedness", None) or []
        img_h, img_w = int(rgb.shape[0]), int(rgb.shape[1])
        boxes: list[HandBox] = []
        for idx, lms in enumerate(hand_lms_list):
            xs = [float(lm.x) * img_w for lm in lms if math.isfinite(float(lm.x))]
            ys = [float(lm.y) * img_h for lm in lms if math.isfinite(float(lm.y))]
            if not xs or not ys:
                continue
            x1 = max(0, min(img_w, int(math.floor(min(xs)))))
            y1 = max(0, min(img_h, int(math.floor(min(ys)))))
            x2 = max(0, min(img_w, int(math.ceil(max(xs)))))
            y2 = max(0, min(img_h, int(math.ceil(max(ys)))))
            if x2 <= x1 or y2 <= y1:
                continue
            conf: float | None = None
            if idx < len(handedness_list) and handedness_list[idx]:
                raw_score = getattr(handedness_list[idx][0], "score", None)
                if isinstance(raw_score, (int, float)) and math.isfinite(float(raw_score)):
                    conf = round(float(raw_score), 4)
            boxes.append(HandBox(x1=x1 + ox, y1=y1 + oy, x2=x2 + ox, y2=y2 + oy, confidence=conf))
        return boxes

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._landmarker is not None:
                with contextlib.suppress(Exception):
                    self._landmarker.close()
                self._landmarker = None


def enlarge_crop_for_judge(crop: np.ndarray, *, min_side: int = _JUDGE_MIN_CROP_SIDE) -> np.ndarray:
    """Upscale a small native-resolution hand crop (Lanczos) so its longer side is ``min_side``.

    Image encoding only ever downscales, so a 32 px hand would otherwise reach the vision judge
    as a ~50 px thumbnail with too few pixels to judge knuckles, nails or finger count.
    """
    arr = np.asarray(crop)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
        return arr
    h, w = int(arr.shape[0]), int(arr.shape[1])
    longest = max(h, w)
    if longest >= min_side:
        return arr
    scale = min_side / float(longest)
    from PIL import Image

    pil = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8)).convert("RGB")
    resized = pil.resize(
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        Image.Resampling.LANCZOS,
    )
    return np.asarray(resized, dtype=np.uint8)
