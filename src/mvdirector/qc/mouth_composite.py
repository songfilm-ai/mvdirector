# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Feathered lower-face (mouth + chin) compositing for opt-in lip-sync rescue takes."""

from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from mvdirector import media
from mvdirector.errors import DependencyMissing, MediaToolError
from mvdirector.qc.color_drift import ColorAffine, fit_color_drift_affine
from mvdirector.qc.faces import MediaPipeMouthTracker, _to_mp_image, _validate_rgb_image

log = logging.getLogger(__name__)

# Lower-face landmarks strictly below eyes/nose bridge: subnasale, lower cheeks, lips, jaw/chin.
_LOWER_FACE_INDICES = (
    164, 98, 327, 205, 425, 207, 427, 214, 434, 172, 136, 150, 149,
    176, 148, 152, 377, 400, 378, 379, 365, 397, 61, 291, 0, 17,
)  # fmt: skip
_EYE_BOTTOM_INDICES = (145, 153, 374, 380)
_FOREHEAD_INDEX, _CHIN_INDEX = 10, 152
_MAX_OCCLUSION_INTERP_GAP = 2


@dataclass(frozen=True)
class MouthCompositeResult:
    output_path: Path
    frames_total: int
    frames_composited: int
    frames_fallback: int
    used_fallback_only: bool = False


class LowerFaceLandmarker(Protocol):
    def detect_polygons(self, frames: Sequence[np.ndarray]) -> list[np.ndarray | None]: ...


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    pts = sorted({(float(p[0]), float(p[1])) for p in points})
    if len(pts) <= 2:
        return np.asarray(pts, dtype=np.float64)

    def _build(seq: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        h: list[tuple[float, float]] = []
        for p in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) <= (
                h[-1][1] - h[-2][1]
            ) * (p[0] - h[-2][0]):  # noqa: E501
                h.pop()
            h.append(p)
        return h[:-1]

    return np.asarray(_build(pts) + _build(list(reversed(pts))), dtype=np.float64)


class MediaPipeLowerFaceLandmarker(MediaPipeMouthTracker):
    """LowerFaceLandmarker reusing MediaPipeMouthTracker's Face Landmarker lifecycle."""

    @property
    def last_eye_ceilings(self) -> list[int | None]:
        return getattr(self._local, "last_eye_ceilings", [])

    @classmethod
    def _eye_bottom_px(cls, pts: Sequence[Any], h: int) -> int | None:
        if len(pts) <= max(*_EYE_BOTTOM_INDICES) or h < 8:
            return None
        eyes = [float(pts[i].y) for i in _EYE_BOTTOM_INDICES if pts[i].y is not None]
        eyes = [y for y in eyes if math.isfinite(y)]
        return max(0, min(h, int(math.ceil(max(eyes) * h)))) if eyes else None

    @classmethod
    def _polygon_from_landmarks(cls, pts: Sequence[Any], w: int, h: int) -> np.ndarray | None:
        if len(pts) <= max(*_LOWER_FACE_INDICES, *_EYE_BOTTOM_INDICES) or min(w, h) < 8:
            return None
        eye_px = cls._eye_bottom_px(pts, h)
        fh, ch = pts[_FOREHEAD_INDEX].y, pts[_CHIN_INDEX].y
        face_h = abs(float(ch) - float(fh)) if None not in (fh, ch) else 0.25
        pad = max(0.02, (face_h if math.isfinite(face_h) else 0.25) * 0.05) * h
        min_y = (eye_px + pad) if eye_px is not None else 0.0
        coords: list[tuple[float, float]] = []
        for idx in _LOWER_FACE_INDICES:
            px, py = pts[idx].x, pts[idx].y
            if px is None or py is None:
                return None
            fx, fy = float(px), float(py)
            if not (math.isfinite(fx) and math.isfinite(fy)):
                return None
            coords.append((max(0.0, min(w - 1.0, fx * w)), max(min_y, min(h - 1.0, fy * h))))
        hull = _convex_hull_2d(np.asarray(coords, dtype=np.float64))
        return hull if hull.shape[0] >= 3 else None

    def detect_polygons(self, frames: Sequence[np.ndarray]) -> list[np.ndarray | None]:
        out: list[np.ndarray | None] = [None] * len(frames)
        ceilings: list[int | None] = [None] * len(frames)
        self._local.last_eye_ceilings = ceilings
        if not frames:
            return out
        with self._vision.FaceLandmarker.create_from_options(
            self._options(self._model_path, 1)
        ) as lm:
            for idx, fr in enumerate(frames):
                if _validate_rgb_image(fr):
                    res = lm.detect_for_video(_to_mp_image(self._mp, fr), idx * 33)
                    if res.face_landmarks:
                        lm0 = res.face_landmarks[0]
                        ceilings[idx] = self._eye_bottom_px(lm0, fr.shape[0])
                        out[idx] = self._polygon_from_landmarks(lm0, fr.shape[1], fr.shape[0])
        return out


def _to_rgb_uint8(frame: np.ndarray, w: int | None = None, h: int | None = None) -> np.ndarray:
    arr = np.asarray(frame)
    same_size = w is None or arr.shape[:2] == (h, w)
    if arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8 and same_size:
        return arr
    img = Image.fromarray(arr).convert("RGB")
    if w and h and img.size != (w, h):
        img = img.resize((w, h), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def _rasterize_feathered_mask(
    poly: np.ndarray | None, w: int, h: int, feather: float, *, eye_bottom_px: int | None = None
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    if poly is None or poly.ndim != 2 or poly.shape[0] < 3 or poly.shape[1] != 2:
        return None
    if not bool(np.all(np.isfinite(poly))):
        return None
    x1 = max(0, min(w - 1, int(math.floor(float(np.min(poly[:, 0]))))))
    y1 = max(0, min(h - 1, int(math.floor(float(np.min(poly[:, 1]))))))
    x2 = max(x1, min(w, int(math.ceil(float(np.max(poly[:, 0]))))))
    y2 = max(y1, min(h, int(math.ceil(float(np.max(poly[:, 1]))))))
    if (x2 - x1) < 6 or (y2 - y1) < 6:
        return None
    ok = not isinstance(feather, bool) and math.isfinite(feather)
    fpx = max(
        2.0,
        min(24.0, min(x2 - x1, y2 - y1) * (max(0.01, min(0.35, float(feather))) if ok else 0.08)),
    )  # noqa: E501
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon([(float(p[0]), float(p[1])) for p in poly], fill=255)
    alpha = np.asarray(mask.filter(ImageFilter.GaussianBlur(radius=fpx)), dtype=np.float32) / 255.0
    if eye_bottom_px is not None and eye_bottom_px > 0:
        alpha[: min(h, int(eye_bottom_px)), :] = 0.0
    pad = int(math.ceil(fpx * 1.5))
    return alpha, (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad))


def _blend_with_mask(
    base: np.ndarray,
    rescue: np.ndarray,
    alpha: np.ndarray,
    roi: tuple[int, int, int, int],
    affine: ColorAffine | None = None,
) -> np.ndarray:
    rx1, ry1, rx2, ry2 = roi
    aff = affine or fit_color_drift_affine([rescue[ry1:ry2, rx1:rx2]], [base[ry1:ry2, rx1:rx2]])
    a = alpha[:, :, None]
    out = a * aff.apply(rescue).astype(np.float32) + (1.0 - a) * base.astype(np.float32)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def composite_lower_face_frame(
    base_frame: np.ndarray,
    rescue_frame: np.ndarray,
    polygon: np.ndarray | None,
    *,
    feather_ratio: float = 0.08,
    affine: ColorAffine | None = None,
    eye_bottom_px: int | None = None,
) -> tuple[np.ndarray, bool]:
    """Composite feathered, color-matched lower face from ``rescue_frame`` onto ``base_frame``."""
    base_rgb = _to_rgb_uint8(base_frame)
    h, w = base_rgb.shape[:2]
    resized = _to_rgb_uint8(rescue_frame, w, h)
    raster = _rasterize_feathered_mask(polygon, w, h, feather_ratio, eye_bottom_px=eye_bottom_px)
    return (
        (_blend_with_mask(base_rgb, resized, raster[0], raster[1], affine), True)
        if raster
        else (resized, False)
    )  # noqa: E501


def composite_lower_face_sequence(
    base_frames: Sequence[np.ndarray],
    rescue_frames: Sequence[np.ndarray],
    landmarker: LowerFaceLandmarker,
    *,
    feather_ratio: float = 0.08,
) -> tuple[list[np.ndarray], int, int]:
    """Composite rescue frames onto ``base_frames`` with short-gap bridging and EMA smoothing."""
    if not rescue_frames:
        return [], 0, 0
    if not base_frames:
        return [_to_rgb_uint8(f) for f in rescue_frames], 0, len(rescue_frames)
    bases = [
        _to_rgb_uint8(base_frames[min(i, len(base_frames) - 1)]) for i in range(len(rescue_frames))
    ]
    polys = landmarker.detect_polygons(bases)
    raw_ceilings = getattr(landmarker, "last_eye_ceilings", None)
    ceilings = (
        raw_ceilings
        if (isinstance(raw_ceilings, list) and len(raw_ceilings) == len(bases))
        else [None] * len(bases)
    )  # noqa: E501
    rasters: list[tuple[np.ndarray, tuple[int, int, int, int]] | None] = [
        _rasterize_feathered_mask(p, b.shape[1], b.shape[0], feather_ratio, eye_bottom_px=c)
        for b, p, c in zip(bases, polys, ceilings)
    ]
    n, i = len(rasters), 0
    while i < n:
        if rasters[i] is not None:
            i += 1
            continue
        start = i
        while i < n and rasters[i] is None:
            i += 1
        if 0 < i - start <= _MAX_OCCLUSION_INTERP_GAP and start > 0 and i < n:
            left, right = rasters[start - 1], rasters[i]
            if left and right and left[0].shape == right[0].shape:
                lr, rr = left[1], right[1]
                roi = (min(lr[0], rr[0]), min(lr[1], rr[1]), max(lr[2], rr[2]), max(lr[3], rr[3]))
                for step in range(1, i - start + 1):
                    t = step / float(i - start + 1)
                    rasters[start + step - 1] = ((1.0 - t) * left[0] + t * right[0], roi)

    out, composited, fallback, prev_alpha = [], 0, 0, None
    for base_fr, rescue_fr, raster in zip(bases, rescue_frames, rasters):
        resized = _to_rgb_uint8(rescue_fr, base_fr.shape[1], base_fr.shape[0])
        if raster is None:
            out.append(resized)
            fallback, prev_alpha = fallback + 1, None
            continue
        alpha, roi = raster
        if prev_alpha is not None and prev_alpha.shape == alpha.shape:
            alpha = 0.75 * alpha + 0.25 * prev_alpha
        prev_alpha = alpha
        out.append(_blend_with_mask(base_fr, resized, alpha, roi))
        composited += 1
    return out, composited, fallback


def _encode_frames_to_mp4(
    frames: Sequence[np.ndarray], output: Path, *, fps: float, audio_source: Path | None = None
) -> None:
    if not frames:
        raise MediaToolError("Cannot encode an empty frame sequence.")
    safe_fps = fps if (math.isfinite(fps) and 1.0 <= fps <= 240.0) else 24.0
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".mvd_mouth_", suffix=".mp4", dir=output.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with tempfile.TemporaryDirectory(prefix="mvd_mouth_frames_") as tmp_dir:
            fdir = Path(tmp_dir)
            for idx, frame in enumerate(frames):
                Image.fromarray(frame).convert("RGB").save(fdir / f"f_{idx:06d}.png")
            a_in, a_out = [], ["-an"]
            if audio_source and audio_source.is_file() and not audio_source.is_symlink():
                try:
                    if media.probe(audio_source).has_audio:
                        a_in = ["-protocol_whitelist", "file", "-i", str(audio_source.resolve())]
                        a_out = ["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"]
                except MediaToolError:
                    pass
            fps_arg = f"{safe_fps:.6f}".rstrip("0").rstrip(".")
            v_enc = [a for a in media.encode_args_for("libx264") if a != "-an"]
            s_f = "scale=trunc(iw/2)*2:trunc(ih/2)*2:flags=accurate_rnd"
            vf = f"{s_f},{media.SDR_BT709_RGB_TO_YUV_FILTER},{media.SDR_BT709_SETPARAMS_FILTER}"
            media.run([
                "ffmpeg", "-y", "-v", "error", "-protocol_whitelist", "file",
                "-framerate", fps_arg, "-i", str((fdir / "f_%06d.png").resolve()),
                *a_in, "-map", "0:v:0", "-vf", vf, *v_enc, *a_out,
                "-movflags", "+faststart", str(tmp_path.resolve()),
            ])  # fmt: skip
        os.replace(tmp_path, output)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def composite_lipsync_rescue_video(
    base_video: Path,
    rescue_video: Path,
    output_video: Path,
    *,
    landmarker: LowerFaceLandmarker | None = None,
    feather_ratio: float = 0.08,
    preserve_audio_from: Path | None = None,
) -> MouthCompositeResult:
    """Composite lower-face motion from ``rescue_video`` onto ``base_video`` and write MP4."""
    for label, p in (("base_video", base_video), ("rescue_video", rescue_video)):
        if not p.is_file() or p.is_symlink():
            raise MediaToolError(f"{label} must be an existing regular file: {p}")
    if output_video.is_symlink():
        raise MediaToolError(f"output_video must not be a symlink: {output_video}")

    def _fallback(total: int) -> MouthCompositeResult:
        if output_video.resolve() != rescue_video.resolve():
            output_video.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".mvd_fb_", suffix=".mp4", dir=output_video.parent)
            os.close(fd)
            try:
                shutil.copyfile(rescue_video, tmp)
                os.replace(tmp, output_video)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
        return MouthCompositeResult(output_video, total, 0, total, used_fallback_only=True)

    active_lm = landmarker
    if active_lm is None:
        try:
            active_lm = MediaPipeLowerFaceLandmarker()
        except DependencyMissing as exc:
            log.warning("Skipping feathered mouth composite (MediaPipe unavailable): %s", exc)
            return _fallback(0)

    b_info, r_info = media.probe(base_video), media.probe(rescue_video)
    raw_w = b_info.width or r_info.width or 512
    target_w, target_fps = max(2, raw_w - (raw_w % 2)), r_info.fps or b_info.fps or 24.0
    base_fps = target_fps if (b_info.fps and abs(b_info.fps - target_fps) > 0.5) else None
    base_fr = media.extract_frames(base_video, target_w, fps=base_fps)
    rescue_fr = media.extract_frames(rescue_video, target_w)
    if not rescue_fr or len(base_fr) < len(rescue_fr) * 0.85:
        log.warning("Base clip too short (%d vs %d); keeping rescue.", len(base_fr), len(rescue_fr))
        return _fallback(len(rescue_fr))
    out_fr, comp_n, fb_n = composite_lower_face_sequence(
        base_fr, rescue_fr, active_lm, feather_ratio=feather_ratio
    )
    if comp_n == 0:
        log.warning("Feathered mouth composite detected 0 faces; keeping rescue clip.")
        return _fallback(len(rescue_fr))
    aud = preserve_audio_from or rescue_video
    _encode_frames_to_mp4(out_fr, output_video, fps=target_fps, audio_source=aud)
    return MouthCompositeResult(output_video, len(out_fr), comp_n, fb_n, False)
