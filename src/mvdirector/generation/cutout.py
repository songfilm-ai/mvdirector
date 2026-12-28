# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Model-agnostic background cutout contracts, neutral-grey compositing, and clutter detection."""

from __future__ import annotations

import hashlib
import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from PIL import Image, ImageOps, PngImagePlugin

from mvdirector.errors import ConfigError
from mvdirector.generation.candidates import atomic_save_png
from mvdirector.project import Project

log = logging.getLogger(__name__)


CUTOUT_SOURCE_DIGEST_KEY = "mvd_cutout_source_sha256"
_DIGEST_CACHE: dict[tuple[str, int, int], str] = {}
_DIGEST_LOCK = threading.Lock()


def _source_digest(source_path: Path) -> str:
    """SHA-256 of the source asset's bytes, cached by (path, size, mtime_ns)."""
    st = source_path.stat()
    key = (str(source_path), st.st_size, st.st_mtime_ns)
    with _DIGEST_LOCK:
        cached = _DIGEST_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with source_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    with _DIGEST_LOCK:
        if len(_DIGEST_CACHE) > 4096:
            _DIGEST_CACHE.clear()
        _DIGEST_CACHE[key] = digest
    return digest


def _recorded_source_digest(cutout_path: Path) -> str | None:
    """Source digest stored in a derived cutout PNG by ``save_derived_cutout``, if any."""
    with Image.open(cutout_path) as img:
        text = getattr(img, "text", None) or {}
        value = text.get(CUTOUT_SOURCE_DIGEST_KEY)
    return value if isinstance(value, str) and value else None


NEUTRAL_GREY_RGB: tuple[int, int, int] = (235, 235, 235)
NEUTRAL_GREY_HEX: str = "#EBEBEB"
CUTOUT_SUBDIR: str = "cutouts"
CUTOUT_SUFFIX: str = "_cutout.png"
MAX_CUTOUT_PIXELS: int = 40_000_000
MAX_CUTOUT_EDGE: int = 4096

_CLUTTER_WORK_MAX_EDGE = 256
_PLAIN_COLOR_P85_MAX = 28.0
_PLAIN_EDGE_MEAN_MAX = 8.5
_PLAIN_GRADIENT_STD_MAX = 20.0
_PLAIN_GRADIENT_EDGE_MAX = 6.0
_ALLOWED_ASSET_ROOTS: tuple[str, ...] = ("reference", "props")


@runtime_checkable
class BackgroundRemovalHook(Protocol):
    """Model-agnostic hook isolating a foreground subject onto a neutral cutout."""

    def remove_background(
        self,
        image: Image.Image,
        *,
        background_rgb: tuple[int, int, int] = NEUTRAL_GREY_RGB,
    ) -> Image.Image: ...


@dataclass(frozen=True)
class BackgroundAnalysis:
    """Result of perimeter background clutter analysis on an uploaded reference image."""

    is_cluttered: bool
    recommend_clean_background: bool
    border_color_spread: float
    border_edge_density: float
    border_std: float
    reason: str


def _validate_rgb_tuple(background_rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    if not isinstance(background_rgb, tuple) or len(background_rgb) != 3:
        raise ConfigError(
            f"background_rgb must be a 3-tuple of ints in 0..255, got {background_rgb!r}."
        )
    for ch in background_rgb:
        if isinstance(ch, bool) or not isinstance(ch, int) or not (0 <= ch <= 255):
            raise ConfigError(
                f"background_rgb channels must be integers in 0..255, got {background_rgb!r}."
            )
    return background_rgb


def _validate_image_dimensions(image: Image.Image, *, max_pixels: int, label: str) -> None:
    if isinstance(max_pixels, bool) or not isinstance(max_pixels, int) or max_pixels <= 0:
        raise ConfigError(f"max_pixels must be a positive integer, got {max_pixels!r}.")
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ConfigError(f"{label} has invalid dimensions: {width}x{height}.")
    if width * height > max_pixels:
        raise ConfigError(
            f"{label} ({width}x{height} = {width * height} px) exceeds pixel limit ({max_pixels})."
        )


def _has_alpha(image: Image.Image) -> bool:
    return image.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in image.info


def composite_cutout_on_neutral_grey(
    image: Image.Image,
    *,
    alpha_mask: Image.Image | None = None,
    background_rgb: tuple[int, int, int] = NEUTRAL_GREY_RGB,
    max_pixels: int = MAX_CUTOUT_PIXELS,
) -> Image.Image:
    """Composite a foreground cutout onto flat neutral light grey (``#EBEBEB``), stripping EXIF."""
    if not isinstance(image, Image.Image):
        raise ConfigError(f"Expected a PIL Image, got {type(image).__name__}.")
    bg = _validate_rgb_tuple(background_rgb)
    _validate_image_dimensions(image, max_pixels=max_pixels, label="Cutout image")

    upright = ImageOps.exif_transpose(image)
    _validate_image_dimensions(upright, max_pixels=max_pixels, label="Cutout image")
    size = upright.size

    if alpha_mask is not None:
        if not isinstance(alpha_mask, Image.Image):
            raise ConfigError(
                f"Expected alpha_mask to be a PIL Image, got {type(alpha_mask).__name__}."
            )
        _validate_image_dimensions(alpha_mask, max_pixels=max_pixels, label="Alpha mask")
        mask_l = ImageOps.exif_transpose(alpha_mask).convert("L")
        if mask_l.size != size:
            mask_l = mask_l.resize(size, resample=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", size, bg)
        canvas.paste(upright.convert("RGB"), (0, 0), mask_l)
        canvas.info.clear()
        return canvas

    if _has_alpha(upright):
        bg_rgba = Image.new("RGBA", size, (*bg, 255))
        src = Image.alpha_composite(bg_rgba, upright.convert("RGBA")).convert("RGB")
    else:
        src = upright.convert("RGB")
    clean = Image.new("RGB", size)
    clean.paste(src)
    clean.info.clear()
    return clean


def apply_background_removal(
    image: Image.Image,
    hook: BackgroundRemovalHook,
    *,
    background_rgb: tuple[int, int, int] = NEUTRAL_GREY_RGB,
    max_edge: int = MAX_CUTOUT_EDGE,
    max_pixels: int = MAX_CUTOUT_PIXELS,
) -> Image.Image:
    """Strip EXIF, enforce size bounds, invoke ``hook``, and composite onto flat neutral grey."""
    if not isinstance(image, Image.Image):
        raise ConfigError(f"Expected a PIL Image, got {type(image).__name__}.")
    if isinstance(max_edge, bool) or not isinstance(max_edge, int) or max_edge < 16:
        raise ConfigError(f"max_edge must be an integer >= 16, got {max_edge!r}.")
    bg = _validate_rgb_tuple(background_rgb)
    _validate_image_dimensions(image, max_pixels=max_pixels, label="Source image")

    upright = ImageOps.exif_transpose(image)
    _validate_image_dimensions(upright, max_pixels=max_pixels, label="Source image")
    clean_input = Image.new("RGB", upright.size)
    clean_input.paste(upright.convert("RGB"))
    clean_input.info.clear()
    if max(clean_input.size) > max_edge:
        clean_input = ImageOps.contain(
            clean_input, (max_edge, max_edge), method=Image.Resampling.LANCZOS
        )
        clean_input.info.clear()

    raw_output = hook.remove_background(clean_input, background_rgb=bg)
    if not isinstance(raw_output, Image.Image):
        raise ConfigError(
            f"Background removal hook must return a PIL Image, got {type(raw_output).__name__}."
        )
    return composite_cutout_on_neutral_grey(raw_output, background_rgb=bg, max_pixels=max_pixels)


def analyze_background_clutter(
    image: Image.Image, *, max_pixels: int = MAX_CUTOUT_PIXELS
) -> BackgroundAnalysis:
    """Estimate whether ``image`` has a cluttered background vs. a plain studio backdrop."""
    if not isinstance(image, Image.Image):
        raise ConfigError(f"Expected a PIL Image, got {type(image).__name__}.")
    _validate_image_dimensions(image, max_pixels=max_pixels, label="Image")

    upright = ImageOps.exif_transpose(image)
    w0, h0 = upright.size
    if w0 < 16 or h0 < 16:
        return BackgroundAnalysis(
            False, False, 0.0, 0.0, 0.0, "image_too_small_for_backdrop_analysis"
        )

    work = (
        ImageOps.contain(
            upright, (_CLUTTER_WORK_MAX_EDGE, _CLUTTER_WORK_MAX_EDGE), Image.Resampling.BILINEAR
        )
        if max(w0, h0) > _CLUTTER_WORK_MAX_EDGE
        else upright
    )
    w, h = work.size
    bh = max(2, int(round(h * 0.10)))
    bw = max(2, int(round(w * 0.10)))
    side_y = max(bh + 1, int(round(h * 0.75)))
    cx = max(2, int(round(w * 0.12)))
    cy = min(h - 1, max(side_y, int(round(h * 0.85))))

    if _has_alpha(work):
        rgba = np.asarray(work.convert("RGBA"), dtype=np.float32)
        alpha_border = np.concatenate(
            [
                rgba[:bh, :, 3].reshape(-1),
                rgba[bh:side_y, :bw, 3].reshape(-1),
                rgba[bh:side_y, w - bw :, 3].reshape(-1),
            ]
        )
        if alpha_border.size > 0 and float(np.mean(alpha_border < 128.0)) >= 0.60:
            return BackgroundAnalysis(
                False, False, 0.0, 0.0, 0.0, "transparent_background_detected"
            )

    arr = np.asarray(work.convert("RGB"), dtype=np.float32)
    border = np.concatenate(
        [
            arr[:bh, :, :].reshape(-1, 3),
            arr[bh:side_y, :bw, :].reshape(-1, 3),
            arr[bh:side_y, w - bw :, :].reshape(-1, 3),
            arr[cy:, :cx, :].reshape(-1, 3),
            arr[cy:, w - cx :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    med = np.median(border, axis=0)
    color_p85 = float(np.percentile(np.max(np.abs(border - med), axis=1), 85))
    border_std = float(np.mean(np.std(border, axis=0)))
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    def _edge(patch: np.ndarray) -> float:
        if patch.shape[0] < 2 or patch.shape[1] < 2:
            return 0.0
        return 0.5 * (
            float(np.mean(np.abs(np.diff(patch, axis=1))))
            + float(np.mean(np.abs(np.diff(patch, axis=0))))
        )

    edge_density = (
        _edge(luma[:bh, :]) + _edge(luma[:side_y, :bw]) + _edge(luma[:side_y, w - bw :])
    ) / 3.0
    if not all(math.isfinite(v) for v in (color_p85, edge_density, border_std)):
        return BackgroundAnalysis(False, False, 0.0, 0.0, 0.0, "non_finite_metrics")

    is_plain = (color_p85 <= _PLAIN_COLOR_P85_MAX and edge_density <= _PLAIN_EDGE_MEAN_MAX) or (
        border_std <= _PLAIN_GRADIENT_STD_MAX and edge_density <= _PLAIN_GRADIENT_EDGE_MAX
    )
    is_cluttered = not is_plain
    return BackgroundAnalysis(
        is_cluttered=is_cluttered,
        recommend_clean_background=is_cluttered,
        border_color_spread=round(color_p85, 2),
        border_edge_density=round(edge_density, 2),
        border_std=round(border_std, 2),
        reason="cluttered_background_detected" if is_cluttered else "plain_backdrop_detected",
    )


def is_cluttered_background(image: Image.Image, *, max_pixels: int = MAX_CUTOUT_PIXELS) -> bool:
    """Return ``True`` when ``image`` has a cluttered background rather than a plain backdrop."""
    return analyze_background_clutter(image, max_pixels=max_pixels).is_cluttered


def derived_cutout_path(asset_path: Path) -> Path:
    """Return the deterministic sibling ``cutouts/<stem>_cutout.png`` path for ``asset_path``."""
    if asset_path.stem.endswith("_cutout") and asset_path.parent.name == CUTOUT_SUBDIR:
        return asset_path
    return asset_path.parent / CUTOUT_SUBDIR / f"{asset_path.stem}{CUTOUT_SUFFIX}"


def _walk_no_symlink_under(root: Path, rel_parts: tuple[str, ...]) -> Path | None:
    cur = root
    for part in rel_parts:
        if not part or part in (".", "..") or "\x00" in part or "/" in part or "\\" in part:
            return None
        cur = cur / part
        try:
            if cur.is_symlink():
                return None
        except OSError:
            return None
    return cur


def _relative_parts_under_root(
    project_root: Path, resolved_root: Path, path: Path
) -> tuple[str, ...] | None:
    if not path.is_absolute():
        parts = path.parts
        return None if any(p in ("", ".", "..") for p in parts) else parts
    for base in (resolved_root, project_root):
        try:
            parts = path.relative_to(base).parts
        except ValueError:
            continue
        if parts and not any(p in ("", ".", "..") for p in parts):
            return parts
    return None


def _validated_asset_and_cutout_paths(
    project_root: Path, asset_path: Path
) -> tuple[Path, Path] | None:
    """Validate that ``asset_path`` and its cutout stay inside ``assets/{reference,props}``."""
    try:
        resolved_root = project_root.resolve()
    except OSError:
        return None
    rel_parts = _relative_parts_under_root(project_root, resolved_root, asset_path)
    if (
        rel_parts is None
        or len(rel_parts) < 3
        or rel_parts[0] != "assets"
        or rel_parts[1] not in _ALLOWED_ASSET_ROOTS
    ):
        return None
    checked_asset = _walk_no_symlink_under(resolved_root, rel_parts)
    if checked_asset is None:
        return None
    allowed_root = (resolved_root / "assets" / rel_parts[1]).resolve()
    try:
        resolved_asset = checked_asset.resolve()
    except OSError:
        return None
    if not resolved_asset.is_relative_to(allowed_root) or resolved_asset == allowed_root:
        return None

    cutout_path = derived_cutout_path(checked_asset)
    cutout_rel = _relative_parts_under_root(resolved_root, resolved_root, cutout_path)
    if cutout_rel is None or len(cutout_rel) < 4:
        return None
    checked_cutout = _walk_no_symlink_under(resolved_root, cutout_rel)
    if checked_cutout is None:
        return None
    try:
        if not checked_cutout.resolve().is_relative_to(allowed_root):
            return None
    except OSError:
        return None
    return resolved_asset, checked_cutout


def save_derived_cutout(
    project_root: Path,
    asset_path: Path,
    cutout_image: Image.Image,
    *,
    background_rgb: tuple[int, int, int] = NEUTRAL_GREY_RGB,
) -> Path:
    """Atomically persist a derived neutral-grey cutout without altering ``asset_path``."""
    validated = _validated_asset_and_cutout_paths(project_root, asset_path)
    if validated is None:
        raise ConfigError(
            f"Refusing to save derived cutout outside contained project assets: {asset_path}"
        )
    cutout_path = validated[1]
    if cutout_path.parent.is_symlink():
        raise ConfigError(f"Refusing to write derived cutout through symlink: {cutout_path.parent}")
    cutout_path.parent.mkdir(parents=True, exist_ok=True)
    if cutout_path.is_symlink():
        raise ConfigError(f"Refusing to overwrite symlinked derived cutout: {cutout_path}")
    source_path = validated[0]
    info = PngImagePlugin.PngInfo()
    info.add_text(CUTOUT_SOURCE_DIGEST_KEY, _source_digest(source_path))
    composited = composite_cutout_on_neutral_grey(cutout_image, background_rgb=background_rgb)
    try:
        atomic_save_png(composited, cutout_path, pnginfo=info)
    finally:
        composited.close()
    return cutout_path


def remove_derived_cutout(project_root: Path, asset_path: Path) -> Path | None:
    """Delete any stale derived cutout for ``asset_path`` if safely contained; return its path."""
    validated = _validated_asset_and_cutout_paths(project_root, asset_path)
    if validated is None:
        return None
    _, cutout_path = validated
    try:
        if cutout_path.is_symlink() or not cutout_path.is_file():
            return None
        cutout_path.unlink(missing_ok=True)
        return cutout_path
    except OSError:
        return None


def resolve_conditioning_asset_path(project: Project, asset_path: Path) -> Path:
    """Return the safely contained derived cutout when present, else ``asset_path``."""
    validated = _validated_asset_and_cutout_paths(project.root, asset_path)
    if validated is None:
        return asset_path
    source_path, cutout_path = validated
    try:
        if cutout_path.is_symlink() or not cutout_path.is_file():
            return asset_path
        # A source replaced by any writer that did not call remove_derived_cutout (an API
        # upload, a manual copy) must never be conditioned through its predecessor's cutout.
        # Bind by content, not mtime: object-storage pulls rewrite mtimes in arbitrary order.
        recorded = _recorded_source_digest(cutout_path)
        if recorded is None or recorded != _source_digest(source_path):
            log.info(
                "Ignoring derived cutout %s: it does not match its current source", cutout_path
            )
            return asset_path
    except (OSError, ValueError, Image.DecompressionBombError):
        return asset_path
    return cutout_path
