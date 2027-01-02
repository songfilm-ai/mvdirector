# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Character reference sheets: the identity anchors that stills are built from and checked against.

A sheet is one image with four panels (front, profile, three-quarter and face detail) on a plain
background. It is cut into panels so each can be used on its own: the front panel is the reference
image for stills, and the face and angled panels give the identity check several angles.

The first sheet is generated from the written appearance. Sheets for other wardrobe states are
edits of the first, changing only the clothes, so it is the same person in every costume.
"""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import stat
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, cast

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from mvdirector import media
from mvdirector.audio.stems import atomic_copy
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import ReferenceConfig
from mvdirector.errors import ComfyCancelledError, ConfigError, LLMError, MediaToolError, MVDError
from mvdirector.generation.candidates import (
    atomic_save_png,
    ensure_upload_audio_track,
    load_rgb_candidate,
    render_candidate_batch,
)
from mvdirector.generation.cutout import remove_derived_cutout
from mvdirector.models import (
    COLUMNS_PANEL_NAMES,
    HEADLESS_3PANEL_NAMES,
    PANEL_NAMES,
    Character,
    Manifest,
    ReferenceLayout,
    ReferenceSet,
)
from mvdirector.planning import prompts
from mvdirector.planning.resolver import is_manifest_realistic_style, is_realistic_visual_style
from mvdirector.planning.segmenter import frames_for
from mvdirector.planning.wardrobe import compute_state_sheet_negative_terms
from mvdirector.project import Project, require_safe_id
from mvdirector.qc.vision import (
    MAX_AUDIT_SOURCE_PHOTOS as MAX_AUDIT_SOURCE_PHOTOS,
)
from mvdirector.qc.vision import (
    PortraitMedium,
    SourcePortraitMediumVerdict,
    normalize_portrait_photos,
    reject_symlink_ancestors,
    validate_audit_source_photos,
)
from mvdirector.store import atomic_write, path_is_file

if TYPE_CHECKING:
    from mvdirector.generation.runner import RunBudget
    from mvdirector.qc.faces import Face, FaceAnalyzer
    from mvdirector.qc.vision import VisionJudge, VisionVerdict

log = logging.getLogger(__name__)

# Allowed width/height ratios, to catch an image that is not a sheet in the configured layout.
REFERENCE_LAYOUTS: tuple[ReferenceLayout, ...] = ("row", "grid", "columns", "headless_3panel")
_LOCK_LAYOUT_CHOICES: frozenset[str] = frozenset((*REFERENCE_LAYOUTS, "auto"))
_ASPECT_RANGE: dict[str, tuple[float, float]] = {
    "row": (1.6, 10.0),
    "grid": (0.75, 1.35),
    "columns": (1.1, 2.2),
    "headless_3panel": (1.1, 2.2),
}
_ALLOWED_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".webm", ".mkv"})
SEED_ANGLE_NAMES = ("front", "profile", "side", "three_quarter", "face", "back")
SEED_GRID_PANEL_NAMES = ("front", "profile", "back", "face")
_ALLOWED_SHEET_PANEL_NAMES: frozenset[str] = frozenset(
    (*PANEL_NAMES, *COLUMNS_PANEL_NAMES, *HEADLESS_3PANEL_NAMES, *SEED_GRID_PANEL_NAMES)
)
MAX_SEED_PHOTOS = 10
_TURNAROUND_ANGLES = ("0°", "90°", "180°", "270°", "360°")
_DEFAULT_TURNAROUND_BORDER_FRACTION = 0.08
_DEFAULT_TURNAROUND_MAX_BORDER_DIFF = 12.0
_DEFAULT_TURNAROUND_MIN_VISION_SCORE = 0.70
DEFAULT_UPLOAD_MEDIUM_MIN_CONFIDENCE = 0.65
_MAX_TURNAROUND_SIDECAR_BYTES = 256 * 1024
_MAX_SHEET_META_SIDECAR_BYTES = 16 * 1024

UploadDomainRecommendation = Literal["preserve_original", "restyle_all_angles", "unknown"]
PostCompositionAuditStatus = Literal["unverified", "passed", "warning", "skipped"]
_VALID_POST_COMPOSITION_STATUSES: frozenset[str] = frozenset(
    {"unverified", "passed", "warning", "skipped"}
)


@dataclass(frozen=True)
class UploadStyleDomainCheckResult:
    """Typed comparison of uploaded portrait rendering domain against project visual style."""

    uploaded_medium: PortraitMedium = "unknown"
    confidence: float = 0.0
    style_summary: str = ""
    reason: str = ""
    target_is_realistic: bool = True
    mismatch_detected: bool = False
    recommendation: UploadDomainRecommendation = "unknown"
    recommended_preserve_uploaded_angles: bool | None = None
    warning: str | None = None
    skipped: bool = False
    skip_reason: str | None = None


@dataclass(frozen=True)
class ReferenceSheetPostCompositionResult:
    """Typed provenance and optional consistency-audit result after post-audit panel paste."""

    sheet_path: Path
    sidecar_path: Path
    panels_replaced_post_audit: bool
    replaced_panels: tuple[str, ...]
    passed: bool
    pre_replacement_passed: bool | None
    post_composition_audit: PostCompositionAuditStatus
    verdict: VisionVerdict | None = None
    warnings: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class _SheetMetadata:
    layout: ReferenceLayout
    panel_names: tuple[str, ...] | None = None


def sheet_metadata_sidecar_path(image_path: Path) -> Path:
    """Return the ``<image>.layout.json`` sidecar path recording a sheet's layout metadata."""
    return image_path.with_name(f"{image_path.name}.layout.json")


@dataclass(frozen=True)
class SeedReferenceResult:
    reference: ReferenceSet | None
    sheet: Path | None
    panels: dict[str, Path]
    candidates: list[Path]
    mode: Literal["direct", "generate"]
    layout: str
    domain_check: UploadStyleDomainCheckResult | None = None


def _estimate_studio_background(arr: np.ndarray) -> np.ndarray | None:
    """Return studio background RGB when the sheet perimeter is uniform, else None."""
    height, width = arr.shape[:2]
    if height < 32 or width < 32:
        return None
    border = np.concatenate(
        [
            arr[:2, :, :].reshape(-1, 3),
            arr[-2:, :, :].reshape(-1, 3),
            arr[:, :2, :].reshape(-1, 3),
            arr[:, -2:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg = np.median(border, axis=0)
    mad = float(np.median(np.abs(border - bg)))
    p75 = float(np.percentile(np.max(np.abs(border - bg), axis=1), 75))
    if mad > 10.0 or p75 > 20.0:
        return None
    return bg


def _find_clean_seam(
    fg_mask: np.ndarray,
    *,
    axis: int,
    nominal: int,
    search_radius: int,
    span_start: int,
    span_end: int,
) -> int:
    """Find the cleanest background gutter near ``nominal`` along ``axis`` (0=x, 1=y)."""
    limit = fg_mask.shape[1] if axis == 0 else fg_mask.shape[0]
    lo = max(1, nominal - search_radius)
    hi = min(limit - 1, nominal + search_radius)
    if lo >= hi:
        return nominal
    if axis == 0:
        profile = fg_mask[span_start:span_end, lo : hi + 1].mean(axis=0)
    else:
        profile = fg_mask[lo : hi + 1, span_start:span_end].mean(axis=1)
    nom_idx = nominal - lo
    if float(profile[nom_idx]) <= 0.01:
        return nominal

    clean_indices = np.flatnonzero(profile <= 0.01)
    if clean_indices.size > 0:
        runs: list[tuple[int, int]] = []
        start = int(clean_indices[0])
        prev = start
        for raw_idx in clean_indices[1:]:
            idx = int(raw_idx)
            if idx == prev + 1:
                prev = idx
            else:
                runs.append((start, prev))
                start = prev = idx
        runs.append((start, prev))

        def _score(run: tuple[int, int]) -> tuple[int, int, int]:
            r_start, r_end = run
            r_len = r_end - r_start + 1
            mid = (r_start + r_end) // 2
            dist = abs((lo + mid) - nominal)
            return (1 if r_len >= 3 else 0, -dist, r_len)

        best_start, best_end = max(runs, key=_score)
        return lo + (best_start + best_end) // 2

    best_idx = int(np.argmin(profile))
    if float(profile[best_idx]) < float(profile[nom_idx]) * 0.5:
        return lo + best_idx
    return nominal


def _trim_edge_bleed_bounds(
    fg_panel: np.ndarray,
    *,
    trim_left: bool,
    trim_right: bool,
    trim_top: bool,
    trim_bottom: bool,
) -> tuple[int, int, int, int]:
    """Trim narrow disconnected edge-bleed bands near interior panel seams."""
    ph, pw = fg_panel.shape[:2]
    x0, y0, x1, y1 = 0, 0, pw, ph
    if pw < 64 or ph < 64:
        return (x0, y0, x1, y1)

    def _find_edge_cut(profile: np.ndarray, max_scan: int, gap_len: int) -> int:
        if max_scan <= gap_len:
            return 0
        # Scan inward for a clean background gap separating an outer sliver from the subject.
        for g_start in range(1, max_scan + 1):
            g_end = g_start + gap_len
            if g_end >= len(profile):
                break
            if not bool(np.all(profile[g_start:g_end] <= 0.008)):
                continue
            outer_bleed = bool(np.any(profile[:g_start] > 0.02))
            if not outer_bleed:
                return 0
            interior_cols = int(np.sum(profile[g_end:] > 0.05))
            if interior_cols >= max(6, len(profile) // 16):
                return g_start + gap_len // 2
            return 0
        return 0

    col_fg = fg_panel.mean(axis=0)
    row_fg = fg_panel.mean(axis=1)
    max_x = max(4, int(pw * 0.10))
    max_y = max(4, int(ph * 0.10))
    gap_x = max(3, pw // 80)
    gap_y = max(3, ph // 80)

    if trim_left:
        cut = _find_edge_cut(col_fg, max_x, gap_x)
        if pw - cut >= int(pw * 0.65):
            x0 += cut
    if trim_right:
        cut = _find_edge_cut(col_fg[::-1], max_x, gap_x)
        if (x1 - cut) - x0 >= int(pw * 0.65):
            x1 -= cut
    if trim_top:
        cut = _find_edge_cut(row_fg, max_y, gap_y)
        if ph - cut >= int(ph * 0.65):
            y0 += cut
    if trim_bottom:
        cut = _find_edge_cut(row_fg[::-1], max_y, gap_y)
        if (y1 - cut) - y0 >= int(ph * 0.65):
            y1 -= cut
    return (x0, y0, x1, y1)


def split_sheet(
    image: Image.Image,
    layout: str,
    inset: float,
    *,
    panel_names: tuple[str, ...] | None = None,
    panel_bounds: Mapping[str, tuple[int, int, int, int]] | None = None,
    detect_gutters: bool = True,
) -> dict[str, Image.Image]:
    """Cut a multi-panel reference sheet into individual angle panels.

    ``row`` is four panels left to right (front, profile, three_quarter, face). ``grid`` is a 2x2
    grid read left to right, top to bottom. ``columns`` has two stacked headshots on the left
    (face, profile) and full-height front and back columns across the center and right.
    ``headless_3panel`` has three equal full-height neck-down columns (front, side, back).
    ``inset`` trims that share of each panel on every side to drop dividers and labels.
    When ``panel_bounds`` is supplied, crops those explicit ``(left, top, right, bottom)`` boxes.
    Otherwise, on uniform studio-background sheets with ``detect_gutters=True``, shifts seams
    onto nearby background gutters and trims narrow disconnected edge-bleed slivers.
    """
    expected_count = 3 if layout == "headless_3panel" else 4
    if panel_names is not None and len(panel_names) != expected_count:
        raise ConfigError(
            f"Expected {expected_count} panel names for '{layout}' sheet, got {len(panel_names)}."
        )
    if isinstance(inset, bool) or not isinstance(inset, (int, float)):
        raise ConfigError(f"panel_inset must be a finite number in [0.0, 0.5), got {inset!r}.")
    inset_val = float(inset)
    if not math.isfinite(inset_val) or inset_val < 0.0 or inset_val >= 0.5:
        raise ConfigError(f"panel_inset must be in [0.0, 0.5), got {inset!r}.")
    width, height = image.size
    if layout == "row":
        names: tuple[str, ...] = panel_names or PANEL_NAMES
    elif layout == "grid":
        names = panel_names or PANEL_NAMES
    elif layout == "columns":
        names = panel_names or COLUMNS_PANEL_NAMES
    elif layout == "headless_3panel":
        names = panel_names or HEADLESS_3PANEL_NAMES
    else:
        raise ConfigError(
            f"Unknown sheet layout '{layout}'. Use 'row', 'grid', 'columns' or 'headless_3panel'."
        )

    if panel_bounds is not None:
        panels: dict[str, Image.Image] = {}
        for name in names:
            if name not in panel_bounds:
                raise ConfigError(f"Missing explicit panel_bounds entry for '{name}'.")
            raw_box = panel_bounds[name]
            if not isinstance(raw_box, (tuple, list)) or len(raw_box) != 4:
                raise ConfigError(
                    f"Invalid panel_bounds for '{name}': expected 4 integers, got {raw_box!r}."
                )
            if any(isinstance(coord, bool) or not isinstance(coord, int) for coord in raw_box):
                raise ConfigError(
                    f"Invalid panel_bounds for '{name}': coordinates must be integers, got "
                    f"{raw_box!r}."
                )
            left, top, right, bottom = raw_box
            if (
                left < 0
                or top < 0
                or right > width
                or bottom > height
                or right <= left
                or bottom <= top
            ):
                raise ConfigError(
                    f"Invalid panel_bounds for '{name}': {(left, top, right, bottom)} "
                    f"for sheet ({width}x{height})."
                )
            dx, dy = int((right - left) * inset_val), int((bottom - top) * inset_val)
            if right - dx <= left + dx or bottom - dy <= top + dy:
                raise ConfigError(
                    f"Reference sheet ({width}x{height}) is too small for layout '{layout}' "
                    f"with panel_inset={inset_val}."
                )
            panels[name] = image.crop((left + dx, top + dy, right - dx, bottom - dy))
        return panels

    fg_mask: np.ndarray | None = None
    if detect_gutters and width >= 32 and height >= 32:
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        bg = _estimate_studio_background(arr)
        if bg is not None:
            fg_mask = np.max(np.abs(arr - bg), axis=2) > 22.0

    def _seam_x(nom: int, cell_w: int, y0: int = 0, y1: int = height) -> int:
        if fg_mask is None:
            return nom
        radius = min(max(0, (cell_w - 2) // 2), max(4, int(cell_w * 0.25)))
        if radius < 1:
            return nom
        return _find_clean_seam(
            fg_mask,
            axis=0,
            nominal=nom,
            search_radius=radius,
            span_start=y0,
            span_end=y1,
        )

    def _seam_y(nom: int, cell_h: int, x0: int = 0, x1: int = width) -> int:
        if fg_mask is None:
            return nom
        radius = min(max(0, (cell_h - 2) // 2), max(4, int(cell_h * 0.25)))
        if radius < 1:
            return nom
        return _find_clean_seam(
            fg_mask,
            axis=1,
            nominal=nom,
            search_radius=radius,
            span_start=x0,
            span_end=x1,
        )

    if layout == "row":
        xs = [
            0,
            _seam_x(width // 4, width // 4),
            _seam_x(2 * width // 4, width // 4),
            _seam_x(3 * width // 4, width // 4),
            width,
        ]
        cells = [(xs[i], 0, xs[i + 1], height) for i in range(4)]
        seam_flags = [(i > 0, i < 3, False, False) for i in range(4)]
    elif layout == "grid":
        mx = _seam_x(width // 2, width // 2)
        my = _seam_y(height // 2, height // 2)
        xs_g = [0, mx, width]
        ys_g = [0, my, height]
        cells = [(xs_g[x], ys_g[y], xs_g[x + 1], ys_g[y + 1]) for y in range(2) for x in range(2)]
        seam_flags = [(x > 0, x < 1, y > 0, y < 1) for y in range(2) for x in range(2)]
    elif layout == "columns":
        c1 = _seam_x(width // 3, width // 3)
        c2 = _seam_x(2 * width // 3, width // 3)
        mid = _seam_y(height // 2, height // 2, x0=0, x1=c1)
        cells = [
            (0, 0, c1, mid),
            (0, mid, c1, height),
            (c1, 0, c2, height),
            (c2, 0, width, height),
        ]
        seam_flags = [
            (False, True, False, True),
            (False, True, True, False),
            (True, True, False, False),
            (True, False, False, False),
        ]
    else:  # headless_3panel
        c1 = _seam_x(width // 3, width // 3)
        c2 = _seam_x(2 * width // 3, width // 3)
        xs_3 = [0, c1, c2, width]
        cells = [(xs_3[i], 0, xs_3[i + 1], height) for i in range(3)]
        seam_flags = [(i > 0, i < 2, False, False) for i in range(3)]

    panels = {}
    for name, (left, top, right, bottom), (tl, tr, tt, tb) in zip(names, cells, seam_flags):
        dx, dy = int((right - left) * inset_val), int((bottom - top) * inset_val)
        if right - dx <= left + dx or bottom - dy <= top + dy:
            raise ConfigError(
                f"Reference sheet ({width}x{height}) is too small for layout '{layout}' "
                f"with panel_inset={inset_val}."
            )
        cl, ct, cr, cb = left + dx, top + dy, right - dx, bottom - dy
        if fg_mask is not None and inset_val <= 0.05:
            tx0, ty0, tx1, ty1 = _trim_edge_bleed_bounds(
                fg_mask[ct:cb, cl:cr],
                trim_left=tl,
                trim_right=tr,
                trim_top=tt,
                trim_bottom=tb,
            )
            cl, ct, cr, cb = cl + tx0, ct + ty0, cl + tx1, ct + ty1
        panels[name] = image.crop((cl, ct, cr, cb))
    return panels


# A dedicated face/headshot panel shows a face at least this tall relative to the panel.
_MIN_FACE_PANEL_HEIGHT_FRACTION = 0.18
# Head-and-shoulders box used when the face panel must be re-cropped from the front figure.
_FACE_RECROP_WIDTH_SCALE = 2.2
_FACE_RECROP_HEIGHT_SCALE = 2.6


@dataclass(frozen=True)
class _PanelFaces:
    count: int
    largest: Face | None


def assign_grid_panels_by_content(
    panels: Mapping[str, Image.Image],
    *,
    analyzer: FaceAnalyzer | None = None,
) -> tuple[dict[str, Image.Image], list[str]]:
    """Rebind positionally split grid panels to their slots by what each crop shows.

    Image models do not reliably place the angles where the layout asks (a back or profile+back
    figure in the face quadrant, two figures in one cell), and a blind positional split then feeds
    back-of-head crops into identity slots. Using face detection on each crop:

    * ``face`` takes the single-figure crop with the largest face (at least
      ``_MIN_FACE_PANEL_HEIGHT_FRACTION`` of the panel). With no such crop it is re-cropped
      head-and-shoulders from the front figure, or dropped when no face is found at all.
    * ``back`` (when the layout has one) takes a crop with no detectable face.
    * ``front`` takes a remaining crop that shows a face; other slots keep their order.
    * A crop with more than one face is never bound to an identity slot; a multi-figure ``front``
      rejects the sheet with ``ConfigError``.

    Returns the rebound panels and human-readable warnings. When no analyzer can be built, or no
    face is found in any crop (for example a stylized character the detector cannot read), the
    panels are returned unchanged with a warning, so this never makes a sheet worse.
    """
    names = list(panels)
    if len(names) < 2 or "face" not in names:
        return dict(panels), []
    owned_analyzer = None
    if analyzer is None:
        try:
            from mvdirector.qc.faces import MediaPipeFaceAnalyzer

            owned_analyzer = MediaPipeFaceAnalyzer()
        except Exception as exc:  # noqa: BLE001 - optional dependency or model download failure
            return dict(panels), [f"panel check skipped: face analyzer unavailable ({exc})"]
        analyzer = owned_analyzer
    try:
        found: dict[str, _PanelFaces] = {}
        for name in names:
            faces = analyzer.faces(np.asarray(panels[name].convert("RGB")))
            found[name] = _PanelFaces(count=len(faces), largest=faces[0] if faces else None)
    finally:
        if owned_analyzer is not None:
            owned_analyzer.close()

    if all(f.count == 0 for f in found.values()):
        return dict(panels), ["panel check skipped: no face detected in any panel"]

    warnings: list[str] = []
    multi = {n for n, f in found.items() if f.count > 1}
    for n in names:
        if n in multi:
            warnings.append(f"'{n}' quadrant shows {found[n].count} figures")

    def _hf(n: str) -> float:
        largest = found[n].largest
        return largest.height_fraction if largest is not None else 0.0

    unassigned = [n for n in names if n not in multi]
    assigned: dict[str, str] = {}  # slot -> source quadrant

    face_candidates = [
        n for n in unassigned if found[n].count == 1 and _hf(n) >= _MIN_FACE_PANEL_HEIGHT_FRACTION
    ]
    if face_candidates:
        best = max(face_candidates, key=_hf)
        assigned["face"] = best
        unassigned.remove(best)

    if "back" in names:
        faceless = [n for n in unassigned if found[n].count == 0]
        if faceless:
            # Prefer the quadrant the layout intended, then the profile cell, then any.
            order = {"back": 0, "profile": 1}
            pick = min(faceless, key=lambda n: (order.get(n, 2), names.index(n)))
            assigned["back"] = pick
            unassigned.remove(pick)

    if "front" in names:
        with_face = [n for n in unassigned if found[n].count == 1]
        if with_face:
            pick = "front" if "front" in with_face else max(with_face, key=_hf)
            assigned["front"] = pick
            unassigned.remove(pick)
        elif "front" in multi:
            raise ConfigError(
                "The turnaround sheet's front panel shows more than one figure; regenerate it."
            )

    for slot in names:
        if slot in assigned or slot == "face":
            continue
        if slot in unassigned:
            assigned[slot] = slot
            unassigned.remove(slot)
        elif unassigned:
            assigned[slot] = unassigned.pop(0)

    out: dict[str, Image.Image] = {}
    for slot in names:
        if slot == "face" and "face" not in assigned:
            front_src = assigned.get("front")
            front_face = found[front_src].largest if front_src is not None else None
            if front_src is not None and front_face is not None and front_face.bbox is not None:
                out["face"] = _recrop_head(panels[front_src], front_face.bbox)
                warnings.append(f"'face' re-cropped from the '{front_src}' quadrant figure")
            else:
                warnings.append("'face' dropped: no single-figure close-up face found")
            continue
        src = assigned.get(slot)
        if src is None:
            warnings.append(f"'{slot}' dropped: no usable single-figure quadrant")
            continue
        if src != slot:
            warnings.append(f"'{slot}' rebound from the '{src}' quadrant")
        out[slot] = panels[src]
    return {slot: out[slot] for slot in names if slot in out}, warnings


def _recrop_head(image: Image.Image, bbox: tuple[int, int, int, int]) -> Image.Image:
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half_w = (x2 - x1) * _FACE_RECROP_WIDTH_SCALE / 2.0
    half_h = (y2 - y1) * _FACE_RECROP_HEIGHT_SCALE / 2.0
    left = max(0, int(round(cx - half_w)))
    top = max(0, int(round(cy - half_h * 0.8)))
    right = min(image.width, int(round(cx + half_w)))
    bottom = min(image.height, int(round(cy + half_h * 1.2)))
    if right - left < 16 or bottom - top < 16:
        return image.copy()
    return image.crop((left, top, right, bottom))


def _resolve_character(manifest: Manifest, character_id: str | None) -> tuple[str | None, Any]:
    if character_id is not None:
        require_safe_id(character_id, "character id")
        if not manifest.characters:
            raise ConfigError("This manifest has a single character; omit --character.")
        resolved = manifest.resolve_character_id(character_id)
        if resolved is None:
            choices = ", ".join(manifest.characters)
            raise ConfigError(f"Unknown character '{character_id}'. Choices: {choices}.")
        return resolved, manifest.characters[resolved]
    if manifest.characters:
        primary_id = manifest.primary_character_id()
        assert primary_id is not None
        return primary_id, manifest.characters[primary_id]
    return None, manifest.character


def is_base_state(
    manifest: Manifest, state_id: str | None, character_id: str | None = None
) -> bool:
    _, character = _resolve_character(manifest, character_id)
    wardrobe = character.wardrobe_ids
    return state_id is None or not wardrobe or state_id == wardrobe[0]


def missing_used_wardrobe_states(
    manifest: Manifest,
    *,
    shot_ids: Sequence[str] | None = None,
) -> list[tuple[str | None, str]]:
    """Return ``(character_id, state_id)`` for declared non-base wardrobe states used in shots.

    Only returns states whose character already has a locked base reference sheet (since later
    wardrobe sheets are generated as edits of the locked base sheet) and that do not yet have
    their own locked reference sheet. Preserves first-seen order in ``manifest.shots``.
    """
    target_ids = set(shot_ids) if shot_ids is not None else None
    seen: set[tuple[str | None, str]] = set()
    missing: list[tuple[str | None, str]] = []

    def _maybe_add(char_id: str | None, char: Character, state_id: str | None) -> None:
        if not state_id:
            return
        wardrobe_ids = char.wardrobe_ids
        if not wardrobe_ids or state_id == wardrobe_ids[0] or state_id not in wardrobe_ids:
            return
        if char.default_reference is None or state_id in char.references:
            return
        key = (char_id, state_id)
        if key not in seen:
            seen.add(key)
            missing.append(key)

    for shot in manifest.shots:
        if target_ids is not None and shot.id not in target_ids:
            continue
        if not shot.type.shows_singer:
            continue
        if manifest.characters:
            for char_id, char, state_id in manifest.visible_characters(shot):
                _maybe_add(char_id, char, state_id)
        else:
            _maybe_add(None, manifest.character, shot.wardrobe)
    return missing


def _check_state(manifest: Manifest, state_id: str | None, character_id: str | None = None) -> None:
    if state_id is not None:
        require_safe_id(state_id, "wardrobe state")
    _, character = _resolve_character(manifest, character_id)
    wardrobe = character.wardrobe_ids
    if state_id is not None and wardrobe and state_id not in wardrobe:
        raise ConfigError(f"Unknown wardrobe state '{state_id}'. Choices: {', '.join(wardrobe)}.")
    if state_id is not None and not wardrobe:
        raise ConfigError("This character has no wardrobe states; omit --state.")


def target_state(
    manifest: Manifest, state_id: str | None, character_id: str | None
) -> tuple[str | None, Any, str, str]:
    char_id, character = _resolve_character(manifest, character_id)
    _check_state(manifest, state_id, character_id)
    key = require_safe_id(character.reference_key(state_id), "wardrobe state")
    prefix = (
        f"{char_id}_{key}"
        if (char_id and (len(manifest.characters) > 1 or character_id is not None))
        else key
    )
    return char_id, character, key, prefix


def _seed_offset(manifest: Manifest, char_id: str | None, character: Any, key: str) -> int:
    char_offset = (
        list(manifest.characters).index(char_id) * 1000
        if char_id and char_id in manifest.characters
        else 0
    )
    return (
        char_offset
        + (character.wardrobe_ids.index(key) if key in character.wardrobe_ids else 0) * 100
    )


def uses_still_workflow(
    manifest: Manifest,
    state_id: str | None,
    character_id: str | None = None,
    *,
    from_character: str | None = None,
) -> bool:
    """Return True when generating this sheet edits an existing reference via ``still``."""
    if not is_base_state(manifest, state_id, character_id):
        return True
    _, character = _resolve_character(manifest, character_id)
    return from_character is not None or character.parent_character is not None


def generate_candidates(
    project: Project,
    manifest: Manifest,
    comfy: ComfyClient,
    templates: dict[str, WorkflowTemplate],
    state_id: str | None,
    count: int,
    character_id: str | None = None,
    *,
    from_character: str | None = None,
    cancel_event: threading.Event | None = None,
    budget: RunBudget | None = None,
) -> list[Path]:
    """Render ``count`` candidate sheets for a person to choose from.

    The base sheet comes from the ``t2i`` workflow, or edits another character's locked base sheet
    via ``still`` when ``from_character`` (or ``character.parent_character``) is set. Sheets for
    later wardrobe states are edits of this character's locked base sheet via ``still``.
    """
    char_id, character, key, prefix = target_state(manifest, state_id, character_id)
    config = project.config.reference
    if not character.appearance.strip():
        raise ConfigError(
            "The manifest has no character appearance. Add one under 'character' in "
            "manifest.json, or run `mvd plan` with the LLM enabled."
        )
    width, height = config.size()
    negative = prompts.merge_negative_prompt(
        f"{manifest.visual_bible.negative_prompt}, {prompts.SHEET_NEGATIVE}".strip(", "),
        compute_state_sheet_negative_terms(character, key),
    )
    base_params: dict[str, Any] = {
        "negative_prompt": negative,
        "width": width,
        "height": height,
    }

    if is_base_state(manifest, state_id, character_id):
        source_char_id = (
            from_character if from_character is not None else character.parent_character
        )
        if source_char_id is not None:
            if not source_char_id.strip():
                raise ConfigError("Provide a non-empty character id for --from-character.")
            src_id, src_char = _resolve_character(manifest, source_char_id)
            if src_id == char_id:
                raise ConfigError(f"Character '{char_id}' cannot derive from itself.")
            template = templates.get("still")
            if template is None:
                raise ConfigError("A 'still' workflow is required to derive a character sheet.")
            if not template.accepts("reference_image"):
                raise ConfigError(
                    f"Workflow '{template.name}' must bind 'reference_image' to derive a "
                    f"character sheet from '{src_id}'."
                )
            src_ref = src_char.default_reference
            if src_ref is None or src_ref.sheet is None:
                raise ConfigError(
                    f"Lock the base sheet for '{src_id}' before deriving '{char_id}': "
                    f"`mvd reference generate --character {src_id}`, then "
                    f"`mvd reference lock <image> --character {src_id}`."
                )
            src_sheet_path = project.path(src_ref.sheet)
            if not src_sheet_path.is_file():
                raise ConfigError(
                    f"Locked reference sheet for '{src_id}' is missing: {src_ref.sheet}"
                )
            params = {
                **base_params,
                "positive_prompt": prompts.derived_sheet_prompt(
                    manifest, config.layout, character_id=char_id, background=config.background
                ),
                "reference_image": comfy.upload(src_sheet_path),
            }
        else:
            template = templates.get("t2i")
            if template is None:
                raise ConfigError(
                    "A 't2i' workflow is required to generate a base reference sheet."
                )
            params = {
                **base_params,
                "positive_prompt": prompts.sheet_prompt(
                    manifest, config.layout, character_id=char_id, background=config.background
                ),
            }
    else:
        if from_character is not None:
            raise ConfigError(
                "Omit --from-character when generating a later wardrobe state "
                "(it edits this character's own base sheet)."
            )
        template = templates.get("still")
        if template is None:
            raise ConfigError(
                "A 'still' workflow is required to generate later wardrobe reference sheets."
            )
        if template.accepts("reference_image"):
            base = character.default_reference
            if base is None or base.sheet is None:
                char_flag = (
                    f" --character {char_id}" if char_id and len(manifest.characters) > 1 else ""
                )
                raise ConfigError(
                    f"Lock the base sheet before '{state_id}': "
                    f"`mvd reference generate{char_flag}`, then "
                    f"`mvd reference lock <image>{char_flag}`. Later costumes are edits of it."
                )
            base_sheet_path = project.path(base.sheet)
            if not base_sheet_path.is_file():
                raise ConfigError(f"Locked base reference sheet is missing: {base.sheet}")
            params = {
                **base_params,
                "positive_prompt": prompts.state_sheet_prompt(
                    manifest, key, config.layout, character_id=char_id, background=config.background
                ),
                "reference_image": comfy.upload(base_sheet_path),
            }
        else:
            params = {
                **base_params,
                "positive_prompt": prompts.sheet_prompt(
                    manifest,
                    config.layout,
                    state_id=key,
                    character_id=char_id,
                    background=config.background,
                ),
            }

    preserve_identity = not is_base_state(manifest, state_id, character_id) or (
        from_character is not None or character.parent_character is not None
    )
    variant_params = (
        [
            {"positive_prompt": prompt}
            for prompt in prompts.reference_candidate_prompts(
                str(params["positive_prompt"]),
                count,
                preserve_identity=preserve_identity,
                headless=config.layout == "headless_3panel",
                has_locked_details=bool(character.pinned()),
                is_realistic=is_manifest_realistic_style(manifest),
            )
        ]
        if count > 1
        else None
    )
    offset = _seed_offset(manifest, char_id, character, key)
    candidates = render_candidate_batch(
        comfy=comfy,
        template=template,
        base_params=params,
        base_seed=project.config.seed + offset,
        count=count,
        folder=project.reference_dir,
        prefix=prefix,
        label=f"Reference for '{prefix}'",
        variant_params=variant_params,
        max_concurrency=project.config.comfy.max_concurrency,
        cancel_event=cancel_event,
        budget=budget,
    )
    for candidate in candidates:
        _write_sheet_metadata_sidecar(candidate, config.layout)
    return candidates


def _existing_reference(
    manifest: Manifest,
    character: Any,
    key: str,
    state_id: str | None,
    character_id: str | None,
) -> ReferenceSet | None:
    return character.references.get(key) or (
        character.default_reference if is_base_state(manifest, state_id, character_id) else None
    )


def turnaround_qc_sidecar_path(video_path: Path) -> Path:
    """Return the ``<candidate>.qc.json`` sidecar path next to a turnaround video candidate."""
    return video_path.with_name(f"{video_path.name}.qc.json")


def reference_sheet_qc_sidecar_path(image_path: Path) -> Path:
    """Return the ``<image>.qc.json`` sidecar path next to a character reference sheet."""
    return turnaround_qc_sidecar_path(image_path)


def _qc_sidecar_paths(asset_path: Path) -> tuple[Path, ...]:
    canonical = reference_sheet_qc_sidecar_path(asset_path)
    legacy = asset_path.with_suffix(".qc.json")
    return (canonical,) if legacy == canonical else (canonical, legacy)


def _check_writable_sidecar_path(sidecar: Path) -> Path:
    try:
        for parent in sidecar.parents:
            if parent == parent.parent:
                break
            try:
                os.lstat(parent)
            except FileNotFoundError:
                continue
            reject_symlink_ancestors(parent / sidecar.name, "reference QC sidecar")
            break
        st = os.lstat(sidecar)
    except FileNotFoundError:
        return sidecar
    except OSError as exc:
        raise ConfigError(f"Could not inspect reference QC sidecar {sidecar}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ConfigError(f"Refusing to overwrite symlinked reference QC sidecar: {sidecar}")
    if not stat.S_ISREG(st.st_mode):
        raise ConfigError(f"Reference QC sidecar is not a regular file: {sidecar}")
    return sidecar


def _check_writable_qc_sidecar(asset_path: Path) -> Path:
    paths = _qc_sidecar_paths(asset_path)
    for sidecar in paths:
        _check_writable_sidecar_path(sidecar)
    return paths[0]


def _unlink_qc_sidecar(sidecar: Path, *, project: Project | None = None) -> None:
    _check_writable_sidecar_path(sidecar)
    try:
        sidecar.unlink(missing_ok=True)
    except OSError as exc:
        raise ConfigError(f"Could not remove reference QC sidecar {sidecar}: {exc}") from exc
    storage = getattr(project, "storage", None) if project is not None else None
    delete_fn = getattr(storage, "delete_object", None) or getattr(storage, "delete_file", None)
    if project is None or not callable(delete_fn):
        return
    try:
        rel = project.rel(sidecar)
    except (ConfigError, ValueError):
        return
    try:
        delete_fn(rel)
    except Exception as exc:  # noqa: BLE001 - best-effort remote sidecar cleanup
        log.warning("Could not delete remote QC sidecar %s: %s", rel, exc)


def _remove_qc_sidecar(asset_path: Path, *, project: Project | None = None) -> None:
    """Remove canonical and legacy ``.qc.json`` sidecars locally and via remote storage."""
    for sidecar in _qc_sidecar_paths(asset_path):
        _unlink_qc_sidecar(sidecar, project=project)


def _read_qc_json(
    sidecar: Path, *, strict: bool = False
) -> tuple[str | None, dict[str, Any] | None]:
    return _read_json_sidecar(
        sidecar,
        label="reference QC sidecar",
        max_bytes=_MAX_TURNAROUND_SIDECAR_BYTES,
        strict=strict,
        error_cls=ConfigError,
    )


def _read_qc_sidecar_pair(
    image_path: Path, *, strict: bool = False
) -> tuple[str | None, dict[str, Any] | None]:
    for idx, sidecar in enumerate(_qc_sidecar_paths(image_path)):
        raw_text, parsed = _read_qc_json(sidecar, strict=strict)
        if parsed is not None:
            return raw_text, parsed
        if idx == 0:
            try:
                os.lstat(sidecar)
            except OSError:
                continue
            return raw_text, parsed
    return None, None


def _validate_sheet_path(sheet_path: Path, *, require_file: bool = True) -> Path:
    target = Path(sheet_path)
    reject_symlink_ancestors(target, "reference sheet")
    if target.is_symlink():
        raise ConfigError(f"Refusing to access symlinked reference sheet: {target}")
    if require_file and not path_is_file(target):
        raise ConfigError(f"Reference sheet image not found: {target}")
    return target


def read_reference_sheet_qc_sidecar(image_path: Path) -> dict[str, Any] | None:
    """Safely read ``<image>.qc.json`` (or legacy ``.qc.json``), refusing symlinks."""
    return _read_qc_sidecar_pair(_validate_sheet_path(image_path, require_file=False))[1]


def _sync_locked_sheet_qc_sidecar(
    src_image: Path,
    dest_sheet: Path,
    *,
    allow_copy: bool,
    preserve_in_place: bool | None = None,
    src_sidecar_text: str | None = None,
    project: Project | None = None,
) -> None:
    dest_sidecar = _check_writable_qc_sidecar(dest_sheet)
    if src_image.resolve() == dest_sheet.resolve():
        if not (allow_copy if preserve_in_place is None else preserve_in_place):
            _remove_qc_sidecar(dest_sheet, project=project)
        return
    if allow_copy and src_sidecar_text is not None:
        atomic_write(dest_sidecar, src_sidecar_text)
        for legacy in _qc_sidecar_paths(dest_sheet)[1:]:
            _unlink_qc_sidecar(legacy, project=project)
    else:
        _remove_qc_sidecar(dest_sheet, project=project)


def measure_turnaround_camera_stability(
    frames: Sequence[np.ndarray],
    *,
    border_fraction: float = _DEFAULT_TURNAROUND_BORDER_FRACTION,
    max_mean_diff: float = _DEFAULT_TURNAROUND_MAX_BORDER_DIFF,
) -> tuple[bool, float]:
    """Measure outer-border pixel stability across turnaround frames to verify a static camera.

    Returns ``(passed, max_border_mean_abs_diff)`` on the 0–255 pixel scale.
    """
    if (
        isinstance(border_fraction, bool)
        or not math.isfinite(border_fraction)
        or not (0.0 < border_fraction < 0.5)
    ):
        raise ConfigError(
            f"border_fraction must be a finite float in (0.0, 0.5), got {border_fraction!r}."
        )
    if isinstance(max_mean_diff, bool) or not math.isfinite(max_mean_diff) or max_mean_diff < 0.0:
        raise ConfigError(
            f"max_mean_diff must be a non-negative finite float, got {max_mean_diff!r}."
        )
    if len(frames) < 2:
        return True, 0.0

    first = np.asarray(frames[0])
    if first.ndim < 2 or first.shape[0] == 0 or first.shape[1] == 0:
        return False, 255.0
    height, width = int(first.shape[0]), int(first.shape[1])
    bh = max(1, int(round(height * border_fraction)))
    bw = max(1, int(round(width * border_fraction)))

    mask = np.zeros((height, width), dtype=bool)
    mask[:bh, :] = True
    mask[-bh:, :] = True
    mask[:, :bw] = True
    mask[:, -bw:] = True

    base = first[mask].astype(np.float32)
    worst_diff = 0.0
    for frame in frames[1:]:
        arr = np.asarray(frame)
        if arr.shape != first.shape:
            return False, 255.0
        diff = float(np.mean(np.abs(arr[mask].astype(np.float32) - base)))
        if diff > worst_diff:
            worst_diff = diff
    return worst_diff <= max_mean_diff, worst_diff


def _turnaround_qc_score(
    *,
    camera_stable: bool,
    border_diff: float,
    max_border_diff: float,
    vision_summary: dict[str, Any] | None,
) -> float:
    """Compute a normalized [0.0, 1.0] QC score from turnaround vision & camera-stability data."""
    if max_border_diff <= 0.0:
        camera_score = 1.0 if camera_stable else 0.0
    elif camera_stable:
        camera_score = max(0.7, 1.0 - 0.3 * (border_diff / max_border_diff))
    else:
        camera_score = max(0.0, min(0.45, 0.45 * (max_border_diff / max(border_diff, 1e-6))))

    if (
        isinstance(vision_summary, dict)
        and isinstance(vision_summary.get("spec_match"), (int, float))
        and not isinstance(vision_summary.get("spec_match"), bool)
        and isinstance(vision_summary.get("artifact_free"), (int, float))
        and not isinstance(vision_summary.get("artifact_free"), bool)
    ):
        components = [float(vision_summary["spec_match"]), float(vision_summary["artifact_free"])]
        char_match = vision_summary.get("character_match")
        if isinstance(char_match, (int, float)) and not isinstance(char_match, bool):
            components.append(float(char_match))
        vision_avg = sum(components) / len(components)
        raw = vision_avg if camera_stable else min(vision_avg * 0.5, camera_score)
    else:
        raw = camera_score
    return round(max(0.0, min(1.0, raw)), 4)


def _read_json_sidecar(
    sidecar: Path,
    *,
    label: str,
    max_bytes: int,
    strict: bool,
    error_cls: type[MVDError] = MVDError,
) -> tuple[str | None, dict[str, Any] | None]:
    """Safely read a regular, bounded JSON object sidecar, always refusing symlinks."""
    try:
        st = os.lstat(sidecar)
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        if strict:
            raise error_cls(f"Could not inspect {label} {sidecar}: {exc}") from exc
        return None, None

    if stat.S_ISLNK(st.st_mode):
        raise error_cls(f"Refusing to read symlinked {label}: {sidecar}")
    if not stat.S_ISREG(st.st_mode):
        if strict:
            raise error_cls(f"{label.capitalize()} is not a regular file: {sidecar}")
        return None, None
    if st.st_size > max_bytes:
        if strict:
            raise error_cls(
                f"{label.capitalize()} exceeds {max_bytes} byte limit "
                f"({st.st_size} bytes): {sidecar}"
            )
        log.warning("Skipping oversized %s (%d bytes): %s", label, st.st_size, sidecar)
        return None, None

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(sidecar, flags)
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        is_symlink = exc.errno == errno.ELOOP
        if not is_symlink:
            try:
                is_symlink = sidecar.is_symlink()
            except OSError:
                is_symlink = False
        if is_symlink:
            raise error_cls(f"Refusing to read symlinked {label}: {sidecar}") from exc
        if strict:
            raise error_cls(f"Could not read {label} {sidecar}: {exc}") from exc
        return None, None
    try:
        fd_st = os.fstat(fd)
        if not stat.S_ISREG(fd_st.st_mode):
            if strict:
                raise error_cls(f"{label.capitalize()} is not a regular file: {sidecar}")
            return None, None
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw_bytes = fh.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)

    if len(raw_bytes) > max_bytes:
        if strict:
            raise error_cls(f"{label.capitalize()} exceeds {max_bytes} byte limit: {sidecar}")
        log.warning("Skipping oversized %s: %s", label, sidecar)
        return None, None

    try:
        raw_text = raw_bytes.decode("utf-8")
        parsed = json.loads(raw_text)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None, None
    if not isinstance(parsed, dict):
        return None, None
    return raw_text, parsed


def _read_turnaround_sidecar(
    sidecar: Path, *, force: bool
) -> tuple[str | None, dict[str, Any] | None]:
    """Safely read a regular, bounded turnaround ``.qc.json`` sidecar, rejecting symlinks."""
    return _read_json_sidecar(
        sidecar,
        label="turnaround QC sidecar",
        max_bytes=_MAX_TURNAROUND_SIDECAR_BYTES,
        strict=not force,
        error_cls=MVDError,
    )


def _read_sheet_metadata_sidecar(image_path: Path) -> _SheetMetadata | None:
    """Read validated sheet layout metadata from ``<image>.layout.json`` if present."""
    sidecar = sheet_metadata_sidecar_path(image_path)
    _, parsed = _read_json_sidecar(
        sidecar,
        label="reference layout sidecar",
        max_bytes=_MAX_SHEET_META_SIDECAR_BYTES,
        strict=False,
        error_cls=ConfigError,
    )
    if parsed is None:
        return None
    raw_layout = parsed.get("layout")
    if not isinstance(raw_layout, str) or raw_layout not in _ASPECT_RANGE:
        log.warning(
            "Ignoring reference layout sidecar %s with unrecognized layout %r",
            sidecar,
            raw_layout,
        )
        return None
    layout = cast(ReferenceLayout, raw_layout)
    expected_count = 3 if layout == "headless_3panel" else 4
    panel_names: tuple[str, ...] | None = None
    raw_names = parsed.get("panel_names")
    if raw_names is not None:
        if (
            isinstance(raw_names, list)
            and len(raw_names) == expected_count
            and all(isinstance(n, str) and n in _ALLOWED_SHEET_PANEL_NAMES for n in raw_names)
            and len(set(raw_names)) == expected_count
        ):
            panel_names = tuple(raw_names)
        else:
            log.warning(
                "Ignoring invalid panel_names in reference layout sidecar %s: %r",
                sidecar,
                raw_names,
            )
    return _SheetMetadata(layout=layout, panel_names=panel_names)


def recorded_sheet_layout(image_path: Path) -> ReferenceLayout | None:
    """Return the layout recorded in ``<image>.layout.json`` for a candidate sheet, if any."""
    meta = _read_sheet_metadata_sidecar(image_path)
    return meta.layout if meta is not None else None


def _check_writable_sheet_sidecar(image_path: Path) -> Path:
    """Return ``<image>.layout.json`` after verifying it is neither a symlink nor a non-file."""
    sidecar = sheet_metadata_sidecar_path(image_path)
    try:
        st = os.lstat(sidecar)
    except FileNotFoundError:
        return sidecar
    except OSError as exc:
        raise ConfigError(f"Could not inspect reference layout sidecar {sidecar}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ConfigError(f"Refusing to overwrite symlinked reference layout sidecar: {sidecar}")
    if not stat.S_ISREG(st.st_mode):
        raise ConfigError(f"Reference layout sidecar is not a regular file: {sidecar}")
    return sidecar


def _write_sheet_metadata_sidecar(
    image_path: Path,
    layout: ReferenceLayout,
    *,
    panel_names: tuple[str, ...] | None = None,
) -> Path:
    """Atomically persist ``<image>.layout.json`` next to a reference sheet or candidate."""
    sidecar = _check_writable_sheet_sidecar(image_path)
    payload: dict[str, Any] = {"layout": layout}
    if panel_names is not None:
        payload["panel_names"] = list(panel_names)
    atomic_write(sidecar, json.dumps(payload, indent=2) + "\n")
    return sidecar


def _remove_sheet_metadata_sidecar(image_path: Path) -> None:
    """Remove any stale ``<image>.layout.json`` sidecar, refusing symlinks."""
    sidecar = _check_writable_sheet_sidecar(image_path)
    try:
        sidecar.unlink(missing_ok=True)
    except OSError as exc:
        raise ConfigError(f"Could not remove reference layout sidecar {sidecar}: {exc}") from exc


def _manifest_sheet_metadata(
    project: Project,
    image: Path,
    existing: ReferenceSet | None,
) -> _SheetMetadata | None:
    """Return persisted manifest layout metadata when re-locking an already-locked sheet."""
    if existing is None or not existing.sheet or existing.layout is None:
        return None
    try:
        same_sheet = image.resolve() == project.path(existing.sheet).resolve()
    except (OSError, ConfigError):
        return None
    if not same_sheet:
        return None
    expected_count = 3 if existing.layout == "headless_3panel" else 4
    keys = tuple(existing.panels)
    panel_names = (
        keys
        if len(keys) == expected_count and all(k in _ALLOWED_SHEET_PANEL_NAMES for k in keys)
        else None
    )
    return _SheetMetadata(layout=existing.layout, panel_names=panel_names)


def _validate_lock_layout(layout: str | None) -> str | None:
    """Validate an optional ``layout`` argument passed to ``lock_reference``."""
    if layout is None:
        return None
    if not isinstance(layout, str) or layout not in _LOCK_LAYOUT_CHOICES:
        allowed = ", ".join((*REFERENCE_LAYOUTS, "auto"))
        raise ConfigError(f"Unknown sheet layout {layout!r}. Use one of: {allowed}.")
    return layout


def _resolve_lock_layout(
    *,
    requested_layout: str | None,
    config_layout: ReferenceLayout,
    sheet_size: tuple[int, int],
    image_name: str,
    sidecar: _SheetMetadata | None,
    panel_bounds: Mapping[str, tuple[int, int, int, int]] | None,
) -> tuple[ReferenceLayout, tuple[str, ...] | None]:
    """Resolve effective sheet layout and optional panel names, validating aspect ratio."""
    width, height = sheet_size
    ratio = width / height

    def _sidecar_names(target_layout: ReferenceLayout) -> tuple[str, ...] | None:
        if sidecar is None or sidecar.layout != target_layout or sidecar.panel_names is None:
            return None
        if panel_bounds is not None and set(panel_bounds) != set(sidecar.panel_names):
            return None
        return sidecar.panel_names

    if requested_layout != "auto":
        effective = (
            cast(ReferenceLayout, requested_layout)
            if requested_layout is not None
            else (sidecar.layout if sidecar is not None else config_layout)
        )
        low, high = _ASPECT_RANGE[effective]
        if not low <= ratio <= high:
            raise ConfigError(
                f"{image_name} is {width}x{height}, which does not look like a "
                f"'{effective}' sheet. Check reference.layout in project.yaml, pass "
                "--layout, or pass --single if this is one portrait and not a four-panel sheet."
            )
        return effective, _sidecar_names(effective)

    # requested_layout == "auto"
    if sidecar is not None:
        low, high = _ASPECT_RANGE[sidecar.layout]
        if low <= ratio <= high:
            return sidecar.layout, _sidecar_names(sidecar.layout)
        raise ConfigError(
            f"{image_name} is {width}x{height}, which does not look like its recorded "
            f"'{sidecar.layout}' sheet layout. Pass an explicit --layout, or pass --single "
            "if this is one portrait and not a four-panel sheet."
        )

    cfg_low, cfg_high = _ASPECT_RANGE[config_layout]
    if cfg_low <= ratio <= cfg_high:
        return config_layout, None

    matches = [
        name
        for name in REFERENCE_LAYOUTS
        if _ASPECT_RANGE[name][0] <= ratio <= _ASPECT_RANGE[name][1]
    ]
    if len(matches) == 1:
        return matches[0], None
    if len(matches) > 1:
        choices = ", ".join(f"'{m}'" for m in matches)
        raise ConfigError(
            f"{image_name} is {width}x{height} (aspect {ratio:.2f}), which matches multiple "
            f"sheet layouts ({choices}) and does not match project layout '{config_layout}'. "
            "Pass an explicit --layout, or pass --single if this is one portrait."
        )
    raise ConfigError(
        f"{image_name} is {width}x{height}, which does not look like any supported reference "
        "sheet layout. Pass --single if this is one portrait and not a multi-panel sheet."
    )


def evaluate_turnaround_candidate(
    video_path: Path,
    character: Character,
    manifest: Manifest,
    vision_judge: VisionJudge | None = None,
    *,
    reference_image: Path | None = None,
    max_border_diff: float = _DEFAULT_TURNAROUND_MAX_BORDER_DIFF,
    min_vision_score: float = _DEFAULT_TURNAROUND_MIN_VISION_SCORE,
) -> dict[str, Any]:
    """Extract 5 evenly spaced turnaround frames, run static-camera + Vision QC, and save JSON."""
    sample_fps: float | None = None
    try:
        duration = media.probe(video_path).duration
    except MediaToolError:
        duration = 0.0
    if math.isfinite(duration) and duration > 5.0:
        sample_fps = max(0.05, round(10.0 / duration, 4))
    all_frames = media.extract_frames(video_path, width=512, fps=sample_fps)
    if not all_frames:
        raise MVDError(f"No frames could be extracted from turnaround video: {video_path}")
    count = len(_TURNAROUND_ANGLES)
    if len(all_frames) <= count:
        indices = [min(len(all_frames) - 1, idx) for idx in range(count)]
    else:
        indices = [round(idx * (len(all_frames) - 1) / (count - 1)) for idx in range(count)]
    sampled = [all_frames[idx] for idx in indices]
    frames_by_angle = dict(zip(_TURNAROUND_ANGLES, sampled))

    camera_stable, border_diff = measure_turnaround_camera_stability(
        sampled, max_mean_diff=max_border_diff
    )
    issues: list[str] = []
    if not camera_stable:
        issues.append(
            f"Camera not static across turnaround (outer border diff {border_diff:.2f} > "
            f"{max_border_diff:.2f})"
        )

    vision_summary: dict[str, Any] | None = None
    vision_passed = True
    if vision_judge is not None and vision_judge.disabled_reason is None:
        try:
            verdict = vision_judge.judge_turnaround_video(
                frames_by_angle,
                character,
                manifest,
                reference_image=reference_image,
            )
        except LLMError as exc:
            log.warning("Turnaround vision QC skipped for %s: %s", video_path.name, exc)
            vision_summary = {"skipped": True, "error": str(exc)}
        else:
            vision_passed = (
                verdict.spec_match >= min_vision_score
                and verdict.artifact_free >= min_vision_score
                and (verdict.character_match is None or verdict.character_match >= min_vision_score)
            )
            vision_summary = {
                "passed": vision_passed,
                "spec_match": verdict.spec_match,
                "artifact_free": verdict.artifact_free,
                "character_match": verdict.character_match,
                "issues": list(verdict.issues),
                "fix": verdict.fix,
            }
            if not vision_passed:
                if verdict.issues:
                    issues.extend(verdict.issues)
                else:
                    char_note = (
                        f", character={verdict.character_match:.2f}"
                        if verdict.character_match is not None
                        else ""
                    )
                    issues.append(
                        f"Vision turnaround QC below {min_vision_score:.2f} "
                        f"(spec={verdict.spec_match:.2f}, artifacts={verdict.artifact_free:.2f}"
                        f"{char_note})"
                    )

    score = _turnaround_qc_score(
        camera_stable=bool(camera_stable),
        border_diff=border_diff,
        max_border_diff=max_border_diff,
        vision_summary=vision_summary,
    )
    summary: dict[str, Any] = {
        "video": video_path.name,
        "passed": bool(camera_stable and vision_passed),
        "score": score,
        "camera_stable": bool(camera_stable),
        "border_diff": round(border_diff, 4),
        "max_border_diff": max_border_diff,
        "angles_sampled": list(frames_by_angle),
        "vision": vision_summary,
        "issues": issues,
    }
    sidecar = turnaround_qc_sidecar_path(video_path)
    atomic_write(sidecar, json.dumps(summary, indent=2) + "\n")
    return summary


def generate_video_candidates(
    project: Project,
    manifest: Manifest,
    comfy: ComfyClient,
    templates: dict[str, WorkflowTemplate],
    state_id: str | None,
    count: int,
    character_id: str | None = None,
    *,
    vision_judge: VisionJudge | None = None,
    cancel_event: threading.Event | None = None,
    budget: RunBudget | None = None,
) -> list[Path]:
    """Render ``count`` silent character turnaround reference videos from a locked sheet."""
    char_id, character, key, prefix = target_state(manifest, state_id, character_id)
    ref_set = _existing_reference(manifest, character, key, state_id, character_id)
    if ref_set is None or not ref_set.sheet:
        char_flag = f" --character {char_id}" if char_id and len(manifest.characters) > 1 else ""
        state_flag = f" --state {state_id}" if state_id else ""
        raise ConfigError(
            f"Lock the reference sheet for '{prefix}' first: "
            f"`mvd reference lock <image>{char_flag}{state_flag}`."
        )
    sheet_path = project.path(ref_set.sheet)
    raw_w, raw_h = load_rgb_candidate(sheet_path, "Reference").size
    width = max(2, raw_w - (raw_w % 2))
    height = max(2, raw_h - (raw_h % 2))

    template = templates.get("ref_video") or templates.get("i2v")
    if template is None:
        raise ConfigError("Configure 'ref_video' or 'i2v' under comfy.workflows in project.yaml.")
    video_cfg = project.config.video
    clip_seconds = min(4.0, video_cfg.max_clip_seconds)
    num_frames = frames_for(
        clip_seconds, video_cfg.fps, video_cfg.frame_multiple, video_cfg.frame_offset
    )
    chained = False
    negative = prompts.merge_negative_prompt(
        f"{manifest.visual_bible.negative_prompt}, {prompts.SHEET_NEGATIVE}".strip(", "),
        compute_state_sheet_negative_terms(character, key),
    )
    params: dict[str, Any] = {
        "negative_prompt": negative,
        "image": comfy.upload(sheet_path),
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "duration": round(clip_seconds, 3),
        "fps": video_cfg.fps,
    }
    if not is_base_state(manifest, state_id, character_id):
        base = character.default_reference
        if base is not None and base.video and template.accepts("reference_video"):
            base_video_path = project.path(base.video)
            if base_video_path.is_file():
                params["reference_video"] = comfy.upload(
                    ensure_upload_audio_track(project, base_video_path)
                )
                chained = True
    params["positive_prompt"] = prompts.reference_video_prompt(
        manifest,
        state_id=key,
        character_id=char_id,
        layout=ref_set.layout or project.config.reference.layout,
        background=project.config.reference.background,
        chained_from_base=chained,
    )
    offset = _seed_offset(manifest, char_id, character, key) + 50
    candidates = render_candidate_batch(
        comfy=comfy,
        template=template,
        base_params=params,
        base_seed=project.config.seed + offset,
        count=count,
        folder=project.reference_dir,
        prefix=f"{prefix}_video",
        label=f"Reference video for '{prefix}'",
        extension=".mp4",
        max_concurrency=project.config.comfy.max_concurrency,
        cancel_event=cancel_event,
        budget=budget,
    )
    if vision_judge is not None:
        for candidate in candidates:
            if cancel_event is not None and cancel_event.is_set():
                raise ComfyCancelledError("Reference video generation cancelled.")
            evaluate_turnaround_candidate(
                candidate,
                character,
                manifest,
                vision_judge,
                reference_image=sheet_path,
            )
    return candidates


def lock_reference_video(
    project: Project,
    manifest: Manifest,
    video_path: Path,
    state_id: str | None = None,
    character_id: str | None = None,
    *,
    force: bool = False,
) -> str:
    """Copy a chosen turnaround reference video into the project and record it on the state."""
    if not path_is_file(video_path):
        raise ConfigError(f"Reference video not found: {video_path}")
    suffix = video_path.suffix.lower()
    if suffix not in _ALLOWED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(_ALLOWED_VIDEO_EXTENSIONS))
        raise ConfigError(
            f"Unsupported reference video extension {suffix!r}; expected one of: {allowed}."
        )
    info = media.probe(video_path)
    if info.width is None or info.height is None:
        raise ConfigError(f"Reference video has no video stream: {video_path}")
    sidecar = turnaround_qc_sidecar_path(video_path)
    sidecar_text, qc_data = _read_turnaround_sidecar(sidecar, force=force)
    if not force and isinstance(qc_data, dict) and qc_data.get("passed") is False:
        raw_issues = qc_data.get("issues")
        issue_list = (
            [str(item).strip() for item in raw_issues if str(item).strip()]
            if isinstance(raw_issues, list)
            else []
        )
        detail = "; ".join(issue_list) if issue_list else "QC sidecar reported passed=false"
        raise MVDError(
            f"Turnaround QC failed for {video_path.name}: {detail}. "
            "Pass --force (force=True) to lock anyway."
        )
    char_id, character, key, prefix = target_state(manifest, state_id, character_id)
    ref_set = _existing_reference(manifest, character, key, state_id, character_id)
    if ref_set is None:
        raise ConfigError(
            f"Lock the reference sheet for '{prefix}' before locking a reference video."
        )
    project.reference_dir.mkdir(parents=True, exist_ok=True)
    dest = project.path(Path("assets") / "reference" / f"{prefix}_video{suffix}")
    dest_sidecar = turnaround_qc_sidecar_path(dest)
    if video_path.resolve() != dest.resolve():
        atomic_copy(video_path, dest)
        if sidecar_text is not None:
            if dest_sidecar.is_symlink():
                raise MVDError(
                    f"Refusing to overwrite symlinked turnaround QC sidecar: {dest_sidecar}"
                )
            atomic_write(dest_sidecar, sidecar_text)
        elif not dest_sidecar.is_symlink() and dest_sidecar.exists():
            dest_sidecar.unlink(missing_ok=True)
    rel = project.rel(dest)
    ref_set.video = rel
    if (char_id is None or char_id == manifest.primary_character_id()) and (
        manifest.character is not character
    ):
        mirror = manifest.character.references.get(key)
        if mirror is not None:
            mirror.video = rel
    return rel


def lock_reference(
    project: Project,
    manifest: Manifest,
    image: Path,
    state_id: str | None = None,
    split: bool = True,
    character_id: str | None = None,
    *,
    panel_bounds: Mapping[str, tuple[int, int, int, int]] | None = None,
    inset: float | None = None,
    layout: str | None = None,
) -> ReferenceSet:
    """Copy the chosen sheet into the project, cut it into panels and record it.

    With ``split`` false the image is kept whole and used as the front reference, for a single
    portrait or photo that is not a four-panel sheet. Optional ``panel_bounds`` and ``inset``
    allow explicit UI recropping without altering default behavior. Optional ``layout`` overrides
    the sheet layout (``'row'``, ``'grid'``, ``'columns'``, ``'headless_3panel'``, or ``'auto'``);
    when omitted, uses the candidate's ``<image>.layout.json`` sidecar if present or falls back to
    ``project.config.reference.layout``.
    """
    requested_layout = _validate_lock_layout(layout)
    sheet = load_rgb_candidate(image, "Reference")
    char_id, character, key, prefix = target_state(manifest, state_id, character_id)
    config = project.config.reference
    existing = character.references.get(key)

    effective_layout: ReferenceLayout | None = None
    effective_panel_names: tuple[str, ...] | None = None
    cropped_panels: dict[str, Image.Image] = {}
    if split:
        sidecar = _read_sheet_metadata_sidecar(image) or _manifest_sheet_metadata(
            project, image, existing
        )
        effective_layout, effective_panel_names = _resolve_lock_layout(
            requested_layout=requested_layout,
            config_layout=config.layout,
            sheet_size=sheet.size,
            image_name=image.name,
            sidecar=sidecar,
            panel_bounds=panel_bounds,
        )
        effective_inset = config.panel_inset if inset is None else inset
        cropped_panels = split_sheet(
            sheet,
            effective_layout,
            effective_inset,
            panel_names=effective_panel_names,
            panel_bounds=panel_bounds,
        )

    sheet_path = project.path(Path("assets") / "reference" / f"{prefix}_sheet.png")
    _check_writable_sheet_sidecar(sheet_path)
    _check_writable_qc_sidecar(sheet_path)
    allow_qc_copy = split and panel_bounds is None
    src_qc_text = (
        _read_qc_sidecar_pair(image, strict=False)[0]
        if allow_qc_copy and image.resolve() != sheet_path.resolve()
        else None
    )

    project.reference_dir.mkdir(parents=True, exist_ok=True)
    atomic_save_png(sheet, sheet_path)
    remove_derived_cutout(project.root, sheet_path)
    panels: dict[str, str] = {}
    if split:
        assert effective_layout is not None
        panel_dir = project.path(Path("assets") / "reference" / prefix)
        panel_dir.mkdir(parents=True, exist_ok=True)
        for name, crop in cropped_panels.items():
            path = project.path(Path("assets") / "reference" / prefix / f"{prefix}_{name}.png")
            atomic_save_png(crop, path)
            remove_derived_cutout(project.root, path)
            panels[name] = project.rel(path)
        _write_sheet_metadata_sidecar(
            sheet_path, effective_layout, panel_names=effective_panel_names
        )
    else:
        _remove_sheet_metadata_sidecar(sheet_path)
    _sync_locked_sheet_qc_sidecar(
        image,
        sheet_path,
        allow_copy=allow_qc_copy,
        preserve_in_place=split,
        src_sidecar_text=src_qc_text,
        project=project,
    )
    reference = ReferenceSet(
        sheet=project.rel(sheet_path),
        panels=panels,
        video=existing.video if existing else None,
        layout=effective_layout if split else None,
    )
    character.references[key] = reference
    if (char_id is None or char_id == manifest.primary_character_id()) and (
        manifest.character is not character
    ):
        manifest.character.references[key] = reference
    return reference


def _mirror_primary_reference(
    manifest: Manifest, char_id: str | None, character: Any, key: str, reference: ReferenceSet
) -> None:
    if (char_id is None or char_id == manifest.primary_character_id()) and (
        manifest.character is not character
    ):
        manifest.character.references[key] = reference


def _load_seed_photo(photo: Path, label: str) -> Image.Image:
    """Load a seed photo upright (EXIF orientation applied) as metadata-free RGB pixels.

    Phone photos store their rotation in EXIF and often carry GPS/camera tags; the pixels are
    rotated upright and copied onto a fresh image so no metadata reaches disk or ComfyUI.
    """
    image = Path(photo)
    if not path_is_file(image):
        raise ConfigError(f"{label} image not found: {image}")
    try:
        with Image.open(image) as opened:
            upright = ImageOps.exif_transpose(opened).convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ConfigError(f"{label} image could not be opened: {image} ({exc})") from exc
    clean = Image.new("RGB", upright.size)
    clean.paste(upright)
    return clean


def _normalize_seed_angle(raw: str) -> str:
    cleaned = (
        raw.strip()
        .lower()
        .replace("3/4", "three_quarter")
        .replace("-", "_")
        .replace(" ", "_")
        .replace("/", "_")
    )
    aliases = {"rear": "back", "3_4": "three_quarter"}
    normalized = aliases.get(cleaned, cleaned)
    if normalized not in SEED_ANGLE_NAMES:
        allowed = ", ".join(SEED_ANGLE_NAMES)
        raise ConfigError(f"Unknown seed photo angle {raw!r}; expected one of: {allowed}.")
    return normalized


def normalize_seed_angles(angles: Sequence[str] | None, photo_count: int) -> list[str] | None:
    """Validate one angle per seed photo and return them normalized (``None`` when not given)."""
    if angles is None:
        return None
    if len(angles) != photo_count:
        raise ConfigError(
            f"Expected {photo_count} angle(s) matching the provided photos, got {len(angles)}."
        )
    normalized: list[str] = []
    for raw_angle in angles:
        norm = _normalize_seed_angle(raw_angle)
        if norm in normalized:
            raise ConfigError(f"Duplicate seed photo angle: {norm!r}.")
        normalized.append(norm)
    return normalized


def _compose_photo_grid(
    images: Sequence[Image.Image],
    size: tuple[int, int],
    *,
    background: str = "white",
    grid: tuple[int, int] | None = None,
) -> Image.Image:
    """Arrange 1–10 photos into an aspect-preserving studio grid with neutral dividers."""
    if grid is not None:
        cols, rows = grid
    elif len(images) <= 4:
        cols, rows = 2, 2
    elif len(images) <= 6:
        cols, rows = 3, 2
    elif len(images) <= 8:
        cols, rows = 4, 2
    else:
        cols, rows = 5, 2

    width, height = size
    fill = (128, 128, 128) if background == "grey" else (255, 255, 255)
    canvas = Image.new("RGB", (width, height), fill)
    draw = ImageDraw.Draw(canvas)

    for idx, img in enumerate(images[: cols * rows]):
        col = idx % cols
        row = idx // cols
        x0 = col * width // cols
        y0 = row * height // rows
        x1 = (col + 1) * width // cols
        y1 = (row + 1) * height // rows
        cell_w, cell_h = x1 - x0, y1 - y0
        pad = max(4, min(cell_w, cell_h) // 40)
        fitted = ImageOps.contain(
            img,
            (max(1, cell_w - 2 * pad), max(1, cell_h - 2 * pad)),
            method=Image.Resampling.LANCZOS,
        )
        px = x0 + (cell_w - fitted.width) // 2
        py = y0 + (cell_h - fitted.height) // 2
        canvas.paste(fitted, (px, py))

    divider = (180, 180, 180)
    line_w = max(2, min(width, height) // 300)
    for col in range(1, cols):
        x = col * width // cols
        draw.line([(x, 0), (x, height)], fill=divider, width=line_w)
    for row in range(1, rows):
        y = row * height // rows
        draw.line([(0, y), (width, y)], fill=divider, width=line_w)
    return canvas


def _available_ref_slots(template: WorkflowTemplate) -> list[str]:
    slots: list[str] = []
    seen_targets: set[tuple[str, str]] = set()
    candidates = [
        "reference_image",
        *(f"reference_image_{n}" for n in range(2, MAX_SEED_PHOTOS + 1)),
    ]
    for param in candidates:
        if not template.accepts(param):
            continue
        targets = {(t.node, t.field) for t in template.bindings.inputs.get(param, ())}
        if not targets or not targets.isdisjoint(seen_targets):
            continue
        seen_targets.update(targets)
        slots.append(param)
    return slots


_QC_SCORE_KEYS: tuple[str, ...] = ("score", "spec_match", "artifact_free", "character_match")
_RESTYLE_RECOMMENDATION_SUFFIX = (
    "Restyling all turnaround angles into the project's visual style is recommended to avoid a "
    "mixed-domain turnaround sheet (you can still opt in to preserve original uploads verbatim "
    "if intended)."
)


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _validate_unit_float(value: float, label: str) -> float:
    if not _is_finite_number(value) or not (0.0 <= float(value) <= 1.0):
        raise ConfigError(f"{label} must be a finite float in [0.0, 1.0], got {value!r}.")
    return float(value)


def _normalize_replaced_panels(replaced_panels: Sequence[str]) -> tuple[str, ...]:
    if isinstance(
        replaced_panels, (str, bytes, bytearray, memoryview, os.PathLike)
    ) or not isinstance(replaced_panels, Sequence):
        raise ConfigError("replaced_panels must be a non-empty sequence of panel names.")
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in replaced_panels:
        if not isinstance(raw, str):
            raise ConfigError(f"Invalid panel name {raw!r}; expected a string.")
        norm = (
            raw.strip().lower().replace("3/4", "three_quarter").replace("-", "_").replace(" ", "_")
        )
        if norm not in _ALLOWED_SHEET_PANEL_NAMES:
            allowed = ", ".join(sorted(_ALLOWED_SHEET_PANEL_NAMES))
            raise ConfigError(f"Unknown reference panel name {raw!r} (expected one of: {allowed}).")
        if norm not in seen:
            seen.add(norm)
            normalized.append(norm)
    if not normalized:
        raise ConfigError("replaced_panels must contain at least one panel name.")
    return tuple(normalized)


def _resolve_target_is_realistic(
    *,
    manifest: Manifest | None = None,
    style_texts: Sequence[str | None] | None = None,
    is_realistic_style: bool | None = None,
) -> bool:
    if isinstance(style_texts, (bytes, bytearray, memoryview)):
        raise ConfigError("style_texts must be a sequence of strings, not bytes.")
    texts: Sequence[str | None] = (
        (style_texts,) if isinstance(style_texts, str) else (style_texts or ())
    )
    if is_realistic_style is not None:
        return bool(is_realistic_style)
    if manifest is not None:
        if manifest.visual_bible.is_realistic_style is not None:
            return bool(manifest.visual_bible.is_realistic_style)
        return is_realistic_visual_style(manifest.visual_bible.style, *texts)
    return is_realistic_visual_style(*texts)


def _verdict_meets_threshold(verdict: VisionVerdict, threshold: float) -> bool:
    return (
        verdict.spec_match >= threshold
        and verdict.artifact_free >= threshold
        and (verdict.character_match is None or verdict.character_match >= threshold)
    )


def _reference_verdict_avg_score(verdict: VisionVerdict) -> float:
    parts = [float(verdict.spec_match), float(verdict.artifact_free)]
    if verdict.character_match is not None:
        parts.append(float(verdict.character_match))
    return round(max(0.0, min(1.0, sum(parts) / len(parts))), 4)


def classify_source_portrait_medium(
    photos: Path | Sequence[Path], *, judge: VisionJudge | None = None
) -> SourcePortraitMediumVerdict | None:
    """Classify uploaded portrait(s) as photorealistic vs. stylized, failing open if unavailable."""
    validated = normalize_portrait_photos(photos)
    if judge is None or getattr(judge, "disabled_reason", None) is not None:
        return None
    try:
        return judge.classify_source_portrait_medium(validated)
    except LLMError as exc:
        log.warning("Source portrait medium classification skipped: %s", exc)
        return None


def check_upload_style_domain_mismatch(
    photos: Path | Sequence[Path],
    *,
    manifest: Manifest | None = None,
    style_texts: Sequence[str | None] | None = None,
    is_realistic_style: bool | None = None,
    judge: VisionJudge | None = None,
    min_confidence: float = DEFAULT_UPLOAD_MEDIUM_MIN_CONFIDENCE,
    skip_reason: str | None = None,
) -> UploadStyleDomainCheckResult:
    """Compare uploaded portrait medium against the project's visual realism target (fails open)."""
    threshold = _validate_unit_float(min_confidence, "min_confidence")
    validated = normalize_portrait_photos(photos)
    target_real = _resolve_target_is_realistic(
        manifest=manifest, style_texts=style_texts, is_realistic_style=is_realistic_style
    )
    if judge is None or getattr(judge, "disabled_reason", None) is not None:
        why = (
            skip_reason or "vision judge unavailable"
            if judge is None
            else str(judge.disabled_reason)
        )
        return UploadStyleDomainCheckResult(
            target_is_realistic=target_real, skipped=True, skip_reason=why
        )

    # Classify per photo for multi-uploads so mixed stylized + real sets never hide as unknown.
    verdicts: list[SourcePortraitMediumVerdict] = []
    last_error: str | None = None
    batches = [validated] if len(validated) == 1 else [[p] for p in validated]
    for batch in batches:
        try:
            verdicts.append(judge.classify_source_portrait_medium(batch))
        except LLMError as exc:
            log.warning("Source portrait domain check skipped: %s", exc)
            last_error = str(exc)
    if not verdicts:
        return UploadStyleDomainCheckResult(
            target_is_realistic=target_real,
            skipped=True,
            skip_reason=last_error or "vision classification unavailable",
        )

    confident_real = [
        v for v in verdicts if v.medium == "photorealistic" and v.confidence >= threshold
    ]
    confident_stylized = [
        v for v in verdicts if v.medium == "stylized" and v.confidence >= threshold
    ]
    if mismatches := (confident_stylized if target_real else confident_real):
        lead = max(mismatches, key=lambda v: v.confidence)
        detail = f" ({lead.style_summary})" if lead.style_summary else ""
        if confident_real and confident_stylized:
            prefix = (
                "Uploaded character portraits mix photorealistic and stylized/non-photographic "
                f"images{detail}."
            )
        elif lead.medium == "stylized":
            prefix = (
                f"Uploaded character portrait appears stylized/non-photographic{detail}, "
                "while this project targets a realistic live-action visual style."
            )
        else:
            prefix = (
                f"Uploaded character portrait appears photorealistic{detail}, "
                "while this project targets a stylized visual style."
            )
        return UploadStyleDomainCheckResult(
            uploaded_medium=lead.medium,
            confidence=lead.confidence,
            style_summary=lead.style_summary,
            reason=lead.reason,
            target_is_realistic=target_real,
            mismatch_detected=True,
            recommendation="restyle_all_angles",
            recommended_preserve_uploaded_angles=False,
            warning=f"{prefix} {_RESTYLE_RECOMMENDATION_SUFFIX}",
        )

    lead = max(verdicts, key=lambda v: v.confidence)
    all_photo_match = (
        target_real and last_error is None and len(confident_real) == len(verdicts) == len(batches)
    )
    return UploadStyleDomainCheckResult(
        uploaded_medium=lead.medium,
        confidence=lead.confidence,
        style_summary=lead.style_summary,
        reason=lead.reason,
        target_is_realistic=target_real,
        recommendation="preserve_original" if all_photo_match else "unknown",
        recommended_preserve_uploaded_angles=True if all_photo_match else None,
    )


def _validate_auditable_sheet(
    sheet_path: Path, *, layout: str, min_score: float
) -> tuple[Path, float]:
    threshold = _validate_unit_float(min_score, "min_score")
    if layout not in _ASPECT_RANGE:
        allowed = ", ".join(sorted(_ASPECT_RANGE))
        raise ConfigError(f"Unsupported reference sheet layout {layout!r} (expected: {allowed}).")
    target = _validate_sheet_path(sheet_path)
    load_rgb_candidate(target, "Reference sheet").close()
    return target, threshold


def _clean_str_list(raw: Any) -> list[str]:
    return [str(i).strip() for i in raw if str(i).strip()] if isinstance(raw, list) else []


def mark_reference_sheet_panels_replaced(
    sheet_path: Path,
    replaced_panels: Sequence[str],
    *,
    source_sidecar_path: Path | None = None,
    post_composition_verdict: VisionVerdict | None = None,
    post_composition_passed: bool | None = None,
    post_composition_status: PostCompositionAuditStatus | None = None,
    min_score: float = _DEFAULT_TURNAROUND_MIN_VISION_SCORE,
    warnings: Sequence[str] = (),
    write_sidecar: bool = True,
) -> ReferenceSheetPostCompositionResult:
    """Record post-audit verbatim panel replacement in ``<sheet>.qc.json``.

    Invalidates any stale ``passed: true`` badge unless ``post_composition_verdict`` explicitly
    verified the recomposed sheet.
    """
    threshold = _validate_unit_float(min_score, "min_score")
    norm_panels = _normalize_replaced_panels(replaced_panels)
    if (
        post_composition_status is not None
        and post_composition_status not in _VALID_POST_COMPOSITION_STATUSES
    ):
        allowed = ", ".join(sorted(_VALID_POST_COMPOSITION_STATUSES))
        raise ConfigError(
            f"Unsupported post_composition_status {post_composition_status!r} "
            f"(expected: {allowed})."
        )
    target = _validate_sheet_path(sheet_path)
    sidecar = (
        _check_writable_qc_sidecar(target)
        if write_sidecar
        else reference_sheet_qc_sidecar_path(target)
    )
    if source_sidecar_path is not None:
        prior = Path(source_sidecar_path)
        reject_symlink_ancestors(prior, "source reference QC sidecar")
        existing = dict(_read_qc_json(prior, strict=True)[1] or {})
    else:
        existing = dict(_read_qc_sidecar_pair(target, strict=True)[1] or {})

    base: dict[str, Any] = {} if existing.get("panels_replaced_post_audit") is True else existing
    pre_passed = (
        existing["pre_replacement_passed"]
        if isinstance(existing.get("pre_replacement_passed"), bool)
        else (base["passed"] if isinstance(base.get("passed"), bool) else None)
    )
    raw_pre = existing.get("pre_replacement_scores")
    score_src = raw_pre if isinstance(raw_pre, dict) else base
    pre_scores = {
        k: round(float(score_src[k]), 4)
        for k in _QC_SCORE_KEYS
        if _is_finite_number(score_src.get(k))
    }
    raw_pre_score = existing.get("pre_replacement_score", pre_scores.get("score"))
    pre_score = float(raw_pre_score) if _is_finite_number(raw_pre_score) else None

    panel_text = ", ".join(norm_panels)
    clean_warnings = [w.strip() for w in warnings if isinstance(w, str) and w.strip()]
    payload: dict[str, Any] = dict(existing)
    if post_composition_verdict is None:
        if post_composition_passed is True or post_composition_status == "passed":
            raise ConfigError(
                "Cannot mark post-composition audit as passed without a post_composition_verdict."
            )
        status: PostCompositionAuditStatus = post_composition_status or "unverified"
        passed, issues = False, _clean_str_list(existing.get("issues"))
        if not clean_warnings:
            tail = (
                "the recomposed sheet has not passed post-composition consistency verification."
                if status == "unverified"
                else "post-composition consistency check was skipped."
            )
            clean_warnings.append(
                f"Panels ({panel_text}) were replaced verbatim after candidate Vision QC; {tail}"
            )
        for key in (*_QC_SCORE_KEYS, "fix"):
            payload.pop(key, None)
        reason = clean_warnings[0]
    else:
        v = post_composition_verdict
        verdict_passed = _verdict_meets_threshold(v, threshold)
        if post_composition_passed is True and not verdict_passed:
            raise ConfigError(
                "Cannot mark post-composition audit as passed when scores are below min_score."
            )
        computed_passed = verdict_passed and (post_composition_passed is not False)
        status = post_composition_status or ("passed" if computed_passed else "warning")
        if status == "passed" and not computed_passed:
            raise ConfigError(
                "post_composition_status='passed' conflicts with post_composition_passed=False."
            )
        passed, issues = computed_passed and status == "passed", _clean_str_list(v.issues)
        if not passed and not clean_warnings:
            detail = "; ".join(issues) if issues else (v.fix or "cross-panel mismatch detected")
            clean_warnings.append(
                f"Post-composition consistency check flagged panels ({panel_text}): {detail}"
            )
        reason = (
            ("; ".join(issues) if issues else clean_warnings[0])
            if not passed
            else (
                (v.observed_summary or "").strip()
                or f"Recomposed sheet verified consistent after replacing: {panel_text}."
            )
        )
        payload.update(
            score=_reference_verdict_avg_score(v),
            spec_match=round(float(v.spec_match), 4),
            artifact_free=round(float(v.artifact_free), 4),
            character_match=(
                round(float(v.character_match), 4) if v.character_match is not None else None
            ),
            fix=str(v.fix or ""),
        )

    payload.update(
        passed=passed,
        issues=issues,
        reason=reason,
        panels_replaced_post_audit=True,
        replaced_panels=list(norm_panels),
        pre_replacement_passed=pre_passed,
        pre_replacement_score=pre_score,
        post_composition_audit=status,
        warnings=list(clean_warnings),
    )
    if pre_scores:
        payload["pre_replacement_scores"] = pre_scores
    if write_sidecar:
        atomic_write(sidecar, json.dumps(payload, indent=2) + "\n")
        for legacy in _qc_sidecar_paths(target)[1:]:
            _unlink_qc_sidecar(legacy)
    return ReferenceSheetPostCompositionResult(
        sheet_path=target,
        sidecar_path=sidecar,
        panels_replaced_post_audit=True,
        replaced_panels=norm_panels,
        passed=passed,
        pre_replacement_passed=pre_passed,
        post_composition_audit=status,
        verdict=post_composition_verdict,
        warnings=tuple(clean_warnings),
        issues=tuple(issues),
    )


def audit_post_composition_reference_sheet(
    sheet_path: Path,
    manifest: Manifest,
    replaced_panels: Sequence[str],
    *,
    judge: VisionJudge | None = None,
    character_id: str | None = None,
    state_id: str | None = None,
    layout: str = "row",
    min_score: float = _DEFAULT_TURNAROUND_MIN_VISION_SCORE,
    source_sidecar_path: Path | None = None,
    write_sidecar: bool = True,
    skip_reason: str | None = None,
) -> ReferenceSheetPostCompositionResult:
    """Run a single-pass, non-retrying consistency check after verbatim panel replacement."""
    target, threshold = _validate_auditable_sheet(sheet_path, layout=layout, min_score=min_score)
    norm_panels = _normalize_replaced_panels(replaced_panels)
    _, character = _resolve_character(manifest, character_id)
    verdict, post_passed, skip_why = None, None, None
    status: PostCompositionAuditStatus = "skipped"
    if judge is None or getattr(judge, "disabled_reason", None) is not None:
        skip_why = (
            skip_reason or "vision judge unavailable"
            if judge is None
            else str(judge.disabled_reason)
        )
    else:
        try:
            verdict = judge.audit_post_composition_sheet(
                target, character, manifest, norm_panels, state_id=state_id, layout=layout
            )
        except LLMError as exc:
            log.warning(
                "Post-composition reference sheet audit skipped for %s: %s", target.name, exc
            )
            skip_why = str(exc)
        else:
            post_passed = _verdict_meets_threshold(verdict, threshold)
            status = "passed" if post_passed else "warning"

    advisory = (
        [
            f"Panels ({', '.join(norm_panels)}) were replaced verbatim after candidate Vision QC; "
            f"post-composition consistency check was skipped ({skip_why})."
        ]
        if skip_why is not None
        else []
    )
    return mark_reference_sheet_panels_replaced(
        target,
        norm_panels,
        source_sidecar_path=source_sidecar_path,
        post_composition_verdict=verdict,
        post_composition_passed=post_passed,
        post_composition_status=status,
        min_score=threshold,
        warnings=advisory,
        write_sidecar=write_sidecar,
    )


def audit_reference_sheet(
    sheet_path: Path,
    manifest: Manifest,
    *,
    judge: VisionJudge,
    character_id: str | None = None,
    state_id: str | None = None,
    layout: str = "row",
    min_score: float = 0.70,
    source_photos: Sequence[Path] | None = None,
) -> tuple[bool, VisionVerdict]:
    """Audit a candidate character reference sheet for cross-panel and source-photo continuity.

    Catches headwear/hood contradictions (e.g. hood up on profile panels and off on front/close-up
    panels), mismatched accessories, garment-layer drift, panel artifacts, and (when uploaded
    ``source_photos`` are supplied) facial identity drift against the ground-truth source photo(s).
    """
    target, threshold = _validate_auditable_sheet(sheet_path, layout=layout, min_score=min_score)
    validated_sources = validate_audit_source_photos(source_photos)
    _, character = _resolve_character(manifest, character_id)
    judge_kwargs: dict[str, Any] = {
        "state_id": state_id,
        "layout": layout,
    }
    if validated_sources:
        judge_kwargs["source_photos"] = validated_sources
    verdict = judge.judge_reference_sheet(
        target,
        character,
        manifest,
        **judge_kwargs,
    )
    char_ok = (
        verdict.character_match is not None and verdict.character_match >= threshold
        if validated_sources
        else (verdict.character_match is None or verdict.character_match >= threshold)
    )
    passed = verdict.spec_match >= threshold and verdict.artifact_free >= threshold and char_ok
    return passed, verdict


def seed_from_photos(
    project: Project,
    manifest: Manifest,
    photos: Sequence[Path],
    *,
    angles: Sequence[str] | None = None,
    state_id: str | None = None,
    character_id: str | None = None,
    mode: Literal["direct", "generate"] = "direct",
    layout: Literal["row", "grid", "columns", "headless_3panel"] | None = None,
    include_back: bool = True,
    count: int = 1,
    lock: bool = True,
    comfy: ComfyClient | None = None,
    templates: dict[str, WorkflowTemplate] | None = None,
    check_upload_domain: bool = False,
    vision_judge: VisionJudge | None = None,
    vision_skip_reason: str | None = None,
    cancel_event: threading.Event | None = None,
    budget: RunBudget | None = None,
) -> SeedReferenceResult:
    """Seed a character reference sheet from 1–10 real photos (direct or ComfyUI synthesis)."""
    if mode not in ("direct", "generate"):
        raise ConfigError(f"Unknown seed mode {mode!r}; expected 'direct' or 'generate'.")
    if isinstance(count, bool) or count < 1:
        raise ConfigError(f"Candidate count must be >= 1, got {count}.")
    if not photos:
        raise ConfigError("Provide at least 1 reference photo (up to 10).")
    if len(photos) > MAX_SEED_PHOTOS:
        raise ConfigError(
            f"At most {MAX_SEED_PHOTOS} seed photos are supported, got {len(photos)}."
        )

    normalized_angles = normalize_seed_angles(angles, len(photos))

    char_id, character, key, prefix = target_state(manifest, state_id, character_id)
    config = project.config.reference
    loaded_images = [
        _load_seed_photo(Path(photo), f"Seed photo #{idx + 1}") for idx, photo in enumerate(photos)
    ]
    domain_check: UploadStyleDomainCheckResult | None = None
    if check_upload_domain:
        domain_check = check_upload_style_domain_mismatch(
            list(photos)[:MAX_AUDIT_SOURCE_PHOTOS],
            manifest=manifest,
            judge=vision_judge,
            skip_reason=vision_skip_reason,
        )
        if domain_check.mismatch_detected and domain_check.warning:
            log.warning("Seeded reference %s: %s", prefix, domain_check.warning)

    if mode == "direct":
        effective_layout = layout or "grid"
        if effective_layout not in ("row", "grid", "columns", "headless_3panel"):
            raise ConfigError(
                f"Unknown sheet layout '{effective_layout}'. "
                "Use 'row', 'grid', 'columns' or 'headless_3panel'."
            )
        if effective_layout == "headless_3panel":
            default_order: tuple[str, ...] = HEADLESS_3PANEL_NAMES
        elif effective_layout == "columns":
            default_order = ("front", "profile", "face", "back", "three_quarter")
        else:
            default_order = ("front", "profile", "three_quarter", "face", "back")
        sheet_path = project.path(Path("assets") / "reference" / f"{prefix}_sheet.png")
        _check_writable_sheet_sidecar(sheet_path)
        _check_writable_qc_sidecar(sheet_path)
        project.reference_dir.mkdir(parents=True, exist_ok=True)
        panel_dir = project.path(Path("assets") / "reference" / prefix)
        panel_dir.mkdir(parents=True, exist_ok=True)

        panel_rel_map: dict[str, str] = {}
        panel_paths: dict[str, Path] = {}
        for idx, img in enumerate(loaded_images):
            angle_name = (
                normalized_angles[idx]
                if normalized_angles is not None
                else (default_order[idx] if idx < len(default_order) else None)
            )
            if angle_name is None:
                continue
            dst = project.path(Path("assets") / "reference" / prefix / f"{prefix}_{angle_name}.png")
            atomic_save_png(img, dst)
            remove_derived_cutout(project.root, dst)
            panel_rel_map[angle_name] = project.rel(dst)
            panel_paths[angle_name] = dst

        grid: tuple[int, int] | None = None
        direct_sheet_layout: ReferenceLayout | None = None
        if effective_layout == "headless_3panel" and len(loaded_images) <= 3:
            sheet_size = (
                config.size()
                if config.layout == "headless_3panel"
                else ReferenceConfig(layout="headless_3panel").size()
            )
            grid = (3, 1)
            direct_sheet_layout = "headless_3panel"
        elif len(loaded_images) <= 4:
            sheet_size = (
                config.size() if config.layout == "grid" else ReferenceConfig(layout="grid").size()
            )
            direct_sheet_layout = "grid"
        else:
            cols = (len(loaded_images) + 1) // 2
            sheet_size = (cols * 512, 1024)
        sheet_img = _compose_photo_grid(
            loaded_images, sheet_size, background=config.background, grid=grid
        )
        atomic_save_png(sheet_img, sheet_path)
        remove_derived_cutout(project.root, sheet_path)
        if direct_sheet_layout is not None:
            _write_sheet_metadata_sidecar(sheet_path, direct_sheet_layout)
        else:
            _remove_sheet_metadata_sidecar(sheet_path)
        _remove_qc_sidecar(sheet_path, project=project)

        reference: ReferenceSet | None = None
        if lock:
            existing = character.references.get(key)
            reference = ReferenceSet(
                sheet=project.rel(sheet_path),
                panels=panel_rel_map,
                video=existing.video if existing else None,
                layout=direct_sheet_layout,
            )
            character.references[key] = reference
            _mirror_primary_reference(manifest, char_id, character, key, reference)
        return SeedReferenceResult(
            reference=reference,
            sheet=sheet_path,
            panels=panel_paths,
            candidates=[],
            mode="direct",
            layout=effective_layout,
            domain_check=domain_check,
        )

    # mode == "generate": synthesize locked 4-panel turnaround via ComfyUI `still` edit
    still_tpl = (templates or {}).get("still")
    if still_tpl is None:
        raise ConfigError("A 'still' workflow is required to generate a seeded reference sheet.")
    if not still_tpl.accepts("reference_image"):
        raise ConfigError(
            f"Workflow '{still_tpl.name}' must bind 'reference_image' to seed from photos."
        )
    if comfy is None:
        raise ConfigError("A ComfyUI client is required when mode='generate'.")

    effective_layout = layout or ("columns" if include_back else config.layout)
    if effective_layout not in ("row", "grid", "columns", "headless_3panel"):
        raise ConfigError(
            f"Unknown sheet layout '{effective_layout}'. "
            "Use 'row', 'grid', 'columns' or 'headless_3panel'."
        )
    width, height = (
        config.size()
        if effective_layout == config.layout
        else ReferenceConfig(layout=effective_layout).size()
    )
    negative = prompts.merge_negative_prompt(
        f"{manifest.visual_bible.negative_prompt}, {prompts.SHEET_NEGATIVE}".strip(", "),
        [
            *manifest.visual_bible.exclusions,
            *compute_state_sheet_negative_terms(character, key),
        ],
    )
    params: dict[str, Any] = {
        "positive_prompt": prompts.seed_sheet_prompt(
            manifest,
            effective_layout,
            state_id=key,
            character_id=char_id,
            background=config.background,
            photo_count=len(loaded_images),
            include_back=include_back,
            include_grid_back=(effective_layout == "grid" and include_back),
        ),
        "negative_prompt": negative,
        "width": width,
        "height": height,
    }
    slots = _available_ref_slots(still_tpl)
    project.reference_dir.mkdir(parents=True, exist_ok=True)
    if len(loaded_images) <= len(slots):
        # Upload re-encoded, metadata-free copies: never the user's original files (EXIF/GPS).
        for number, (slot, img) in enumerate(zip(slots, loaded_images), start=1):
            clean_path = project.path(
                Path("assets") / "reference" / f"{prefix}_seed_photo_{number}.png"
            )
            atomic_save_png(img, clean_path)
            params[slot] = comfy.upload(clean_path)
    else:
        collage = _compose_photo_grid(loaded_images, (1536, 1536), background=config.background)
        collage_path = project.path(Path("assets") / "reference" / f"{prefix}_seed_input.png")
        atomic_save_png(collage, collage_path)
        params["reference_image"] = comfy.upload(collage_path)

    offset = _seed_offset(manifest, char_id, character, key) + 25
    candidates = render_candidate_batch(
        comfy=comfy,
        template=still_tpl,
        base_params=params,
        base_seed=project.config.seed + offset,
        count=count,
        folder=project.reference_dir,
        prefix=f"{prefix}_seed",
        label=f"Seeded reference for '{prefix}'",
        max_concurrency=project.config.comfy.max_concurrency,
        cancel_event=cancel_event,
        budget=budget,
    )

    panel_names = SEED_GRID_PANEL_NAMES if (effective_layout == "grid" and include_back) else None
    typed_layout = cast(ReferenceLayout, effective_layout)
    for candidate in candidates:
        _write_sheet_metadata_sidecar(candidate, typed_layout, panel_names=panel_names)

    if not lock:
        return SeedReferenceResult(
            reference=None,
            sheet=None,
            panels={},
            candidates=candidates,
            mode="generate",
            layout=effective_layout,
            domain_check=domain_check,
        )

    chosen = load_rgb_candidate(candidates[0], "Seeded reference")
    low, high = _ASPECT_RANGE[effective_layout]
    ratio = chosen.width / chosen.height
    if not low <= ratio <= high:
        raise ConfigError(
            f"{candidates[0].name} is {chosen.width}x{chosen.height}, which does not match "
            f"'{effective_layout}' layout aspect ratio ({low}..{high})."
        )
    sheet_path = project.path(Path("assets") / "reference" / f"{prefix}_sheet.png")
    _check_writable_sheet_sidecar(sheet_path)
    _check_writable_qc_sidecar(sheet_path)
    src_qc_text = (
        _read_qc_sidecar_pair(candidates[0], strict=False)[0]
        if candidates[0].resolve() != sheet_path.resolve()
        else None
    )
    split_panels = split_sheet(
        chosen, effective_layout, config.panel_inset, panel_names=panel_names
    )
    if effective_layout == "grid":
        split_panels, panel_warnings = assign_grid_panels_by_content(split_panels)
        for warning in panel_warnings:
            log.warning("Seeded reference %s: %s", prefix, warning)

    project.reference_dir.mkdir(parents=True, exist_ok=True)
    atomic_save_png(chosen, sheet_path)
    remove_derived_cutout(project.root, sheet_path)
    _write_sheet_metadata_sidecar(sheet_path, typed_layout, panel_names=panel_names)
    _sync_locked_sheet_qc_sidecar(
        candidates[0],
        sheet_path,
        allow_copy=True,
        src_sidecar_text=src_qc_text,
        project=project,
    )

    panel_dir = project.path(Path("assets") / "reference" / prefix)
    panel_dir.mkdir(parents=True, exist_ok=True)
    panel_rel_map = {}
    panel_paths = {}
    for name, crop in split_panels.items():
        path = project.path(Path("assets") / "reference" / prefix / f"{prefix}_{name}.png")
        atomic_save_png(crop, path)
        remove_derived_cutout(project.root, path)
        panel_rel_map[name] = project.rel(path)
        panel_paths[name] = path

    existing = character.references.get(key)
    reference = ReferenceSet(
        sheet=project.rel(sheet_path),
        panels=panel_rel_map,
        video=existing.video if existing else None,
        layout=typed_layout,
    )
    character.references[key] = reference
    _mirror_primary_reference(manifest, char_id, character, key, reference)
    return SeedReferenceResult(
        reference=reference,
        sheet=sheet_path,
        panels=panel_paths,
        candidates=candidates,
        mode="generate",
        layout=effective_layout,
        domain_check=domain_check,
    )
