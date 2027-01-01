# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Deterministic full-bleed perimeter artifact detector for still QC.

Detects unintended outer-margin framing artifacts without ML dependencies:
  1. Uniform / near-black horizontal, vertical, or full-perimeter border bars.
  2. Symmetric rounded-corner dark masks (distinct from smooth optical vignettes).
  3. Film-edge sprocket / perforation border strips confined to outer margins.
  4. Narrow high-saturation chromatic edge bars along the outer perimeter.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image

from mvdirector.models import CheckResult, CheckStatus
from mvdirector.qc.scoring import skipped

SideName = Literal["top", "bottom", "left", "right"]
BorderArtifactKind = Literal[
    "perimeter_border",
    "letterbox_bars",
    "pillarbox_bars",
    "edge_bar",
    "rounded_corner_mask",
    "film_sprocket_strip",
    "chromatic_edge_bar",
]

EDGE_BORDER_REPAIR_INSTRUCTION = (
    "Extend the existing scene imagery seamlessly to all four outer edges as a "
    "full-bleed edge-to-edge frame, replacing outer borders, rounded corner masks, "
    "sprocket strips, or colored edge bars with matching natural background texture "
    "and lighting."
)

_MIN_SIDE_PX = 48
_ANALYSIS_MAX_SIDE = 640
_SIDES: tuple[SideName, ...] = ("top", "bottom", "left", "right")


@dataclass(frozen=True)
class _UniformBarCandidate:
    side: SideName
    depth: int
    depth_frac: float
    color: np.ndarray
    luma: float
    bar_std: float
    aligned_frac: float
    step_med: float
    interior_diff: float
    tight_aligned_frac: float


@dataclass(frozen=True)
class EdgeBorderFinding:
    """One detected perimeter artifact family with affected sides and depth."""

    kind: BorderArtifactKind
    sides: tuple[str, ...]
    depth_frac: float
    detail: str


@dataclass(frozen=True)
class EdgeBorderAnalysis:
    """Aggregated deterministic perimeter analysis for a single RGB image."""

    findings: tuple[EdgeBorderFinding, ...]
    score: float
    max_depth_frac: float
    metrics: dict[str, float]

    @property
    def has_artifact(self) -> bool:
        return bool(self.findings)

    @property
    def artifact_kinds(self) -> tuple[BorderArtifactKind, ...]:
        return tuple(f.kind for f in self.findings)

    @property
    def detail(self) -> str:
        return "; ".join(f.detail for f in self.findings)


def _prepare_rgb_luma(image: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Normalize an image array into bounded-size float32 RGB + Rec.601 luma."""
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim not in (2, 3) or min(arr.shape[:2]) < _MIN_SIDE_PX:
        return None
    if (arr.ndim == 3 and arr.shape[2] not in (3, 4)) or not np.all(np.isfinite(arr)):
        return None
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if arr.size and float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0 else 1.0
        uint8 = np.clip(np.rint(arr * scale), 0.0, 255.0).astype(np.uint8)
    else:
        uint8 = np.clip(arr, 0, 255).astype(np.uint8)
    pil = Image.fromarray(uint8).convert("RGB")
    w, h = pil.size
    if max(w, h) > _ANALYSIS_MAX_SIDE:
        ratio = _ANALYSIS_MAX_SIDE / float(max(w, h))
        new_size = (
            max(_MIN_SIDE_PX, int(round(w * ratio))),
            max(_MIN_SIDE_PX, int(round(h * ratio))),
        )
        pil = pil.resize(new_size, Image.Resampling.BILINEAR)
    rgb = np.asarray(pil, dtype=np.float32)
    return rgb, 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _orient_side(arr: np.ndarray, side: SideName) -> np.ndarray:
    """Orient ``arr`` so axis 0 walks inward from ``side`` and axis 1 runs along the edge."""
    if side == "top":
        return arr
    if side == "bottom":
        return arr[::-1, ...]
    swapped = np.swapaxes(arr, 0, 1)
    return swapped if side == "left" else swapped[::-1, ...]


def _aligned_fraction(transition_mask: np.ndarray, target_d: int, tol: int) -> float:
    """Fraction of span columns whose first True transition occurs within ``target_d ± tol``."""
    has_hit = np.any(transition_mask, axis=0)
    return float(np.mean(has_hit & (np.abs(np.argmax(transition_mask, axis=0) - target_d) <= tol)))


def _scan_sides(
    arr: np.ndarray,
    detector: Callable[[np.ndarray], float | None],
    kind: BorderArtifactKind,
    label: str,
) -> EdgeBorderFinding | None:
    hits = [(s, d) for s in _SIDES if (d := detector(_orient_side(arr, s))) is not None]
    if not hits:
        return None
    sides, max_d = tuple(s for s, _ in hits), max(d for _, d in hits)
    return EdgeBorderFinding(kind, sides, max_d, f"{label} on {', '.join(sides)} ({max_d:.1%})")


def _measure_uniform_bar(
    rgb_view: np.ndarray, side: SideName, *, max_depth_frac: float
) -> _UniformBarCandidate | None:
    """Detect a contiguous uniform bar from row 0 with a ruler-straight step cliff."""
    depth_dim, span_dim = rgb_view.shape[:2]
    max_d = min(depth_dim - 8, max(6, int(round(max_depth_frac * depth_dim))))
    min_d = max(3, int(round(0.008 * depth_dim)))
    if max_d <= min_d:
        return None
    margin = int(round(0.08 * span_dim)) if span_dim >= 32 else 0
    span_sl = slice(margin, span_dim - margin)
    band = rgb_view[:max_d, span_sl, :]
    c0 = np.median(band[: min(3, band.shape[0])], axis=(0, 1))
    diff0 = np.max(np.abs(band - c0), axis=2)
    uniform = (np.percentile(diff0, 85, axis=1) <= 16.0) & (np.mean(np.std(band, axis=1), 1) <= 9.5)
    stops = np.flatnonzero(~uniform)
    if not bool(uniform[0]) or stops.size == 0:
        return None
    depth = int(stops[0])
    if depth < min_d or depth + 6 >= depth_dim:
        return None

    search_end = min(depth_dim, depth + max(12, int(round(0.04 * depth_dim))))
    depart = np.max(np.abs(rgb_view[:search_end, span_sl, :] - c0), axis=2) >= 18.0
    has_jump = np.any(depart, axis=0)
    if float(np.mean(has_jump)) < 0.55:
        return None
    seam_d = int(round(float(np.median(np.argmax(depart, axis=0)[has_jump]))))
    if not (min_d <= seam_d <= max_d) or seam_d + 5 >= depth_dim:
        return None

    aligned = _aligned_fraction(depart, seam_d, max(2, int(round(0.006 * depth_dim))))
    tight = _aligned_fraction(depart, seam_d, max(1, int(round(0.004 * depth_dim))))
    if aligned < 0.55:
        return None

    post_lo, post_hi = min(depth_dim - 1, seam_d + 1), min(depth_dim, seam_d + 7)
    step_col = np.max(np.max(np.abs(rgb_view[post_lo:post_hi, span_sl, :] - c0), axis=2), axis=0)
    step_med = float(np.median(step_col))
    if float(np.mean(step_col >= 18.0)) < 0.55 or step_med < 20.0:
        return None

    # Local cliff across seam_d rejects smooth 1D gradients / folded drapery without a step edge.
    pre_seam = np.median(rgb_view[max(0, seam_d - 3) : seam_d, span_sl, :], axis=0)
    cliff_zone = rgb_view[post_lo : min(depth_dim, seam_d + 5), span_sl, :]
    cliff_med = float(
        np.median(np.max(np.max(np.abs(cliff_zone - pre_seam[None, :, :]), axis=2), axis=0))
    )
    if cliff_med < 16.0 or (cliff_med / max(step_med, 1.0)) < 0.60:
        return None

    int_hi = min(depth_dim, seam_d + max(16, int(round(0.12 * depth_dim))))
    int_diff = float(
        np.median(
            np.max(np.abs(rgb_view[min(depth_dim - 1, seam_d + 2) : int_hi, span_sl, :] - c0), 2)
        )
    )
    if int_diff < 18.0:
        return None

    return _UniformBarCandidate(
        side=side,
        depth=seam_d,
        depth_frac=seam_d / float(depth_dim),
        color=c0,
        luma=float(0.299 * c0[0] + 0.587 * c0[1] + 0.114 * c0[2]),
        bar_std=float(np.mean(np.std(band[: max(1, min(depth, seam_d))], axis=(0, 1)))),
        aligned_frac=aligned,
        step_med=step_med,
        interior_diff=int_diff,
        tight_aligned_frac=tight,
    )


def _detect_uniform_bars(
    rgb: np.ndarray, *, chromatic_sides: frozenset[str] = frozenset()
) -> tuple[list[EdgeBorderFinding], dict[SideName, _UniformBarCandidate]]:
    """Detect letterbox, pillarbox, full perimeter borders, and razor-sharp single-side bars."""
    h, w = rgb.shape[:2]
    long_is_horizontal = w >= h
    candidates: dict[SideName, _UniformBarCandidate] = {}
    for side in _SIDES:
        is_long_axis = (
            side in ("left", "right") if long_is_horizontal else side in ("top", "bottom")
        )
        max_frac = 0.38 if is_long_axis else 0.25
        if cand := _measure_uniform_bar(_orient_side(rgb, side), side, max_depth_frac=max_frac):
            candidates[side] = cand

    def _pair_ok(a_s: SideName, b_s: SideName) -> bool:
        if a_s not in candidates or b_s not in candidates:
            return False
        a, b = candidates[a_s], candidates[b_s]
        ratio = min(a.depth_frac, b.depth_frac) / max(a.depth_frac, b.depth_frac, 1e-6)
        return (
            float(np.max(np.abs(a.color - b.color))) <= 22.0
            and ratio >= 0.35
            and min(a.aligned_frac, b.aligned_frac) >= 0.65
        )

    findings: list[EdgeBorderFinding] = []
    used: set[SideName] = set()
    tb, lr = _pair_ok("top", "bottom"), _pair_ok("left", "right")

    if len(candidates) >= 3 and (tb or lr):
        cands = list(candidates.values())
        best = max(
            ([c for c in cands if float(np.max(np.abs(c.color - a.color))) <= 24.0] for a in cands),
            key=len,
        )
        if len(best) >= 3:
            sides = tuple(c.side for c in best)
            max_d = max(c.depth_frac for c in best)
            used.update(c.side for c in best)
            detail = (
                f"unintended uniform perimeter border on {', '.join(sides)} (up to {max_d:.1%})"
            )
            findings.append(EdgeBorderFinding("perimeter_border", sides, max_d, detail))

    pair_specs: tuple[tuple[bool, SideName, SideName, BorderArtifactKind, str], ...] = (
        (tb, "top", "bottom", "letterbox_bars", "unintended horizontal letterbox bars"),
        (lr, "left", "right", "pillarbox_bars", "unintended vertical pillarbox bars"),
    )
    for matched, a_s, b_s, kind, label in pair_specs:
        if not matched or {a_s, b_s} <= used:
            continue
        used.update((a_s, b_s))
        if {a_s, b_s} <= chromatic_sides:
            continue
        max_d = max(candidates[a_s].depth_frac, candidates[b_s].depth_frac)
        findings.append(EdgeBorderFinding(kind, (a_s, b_s), max_d, f"{label} ({max_d:.1%})"))

    singles = [
        c
        for side, c in candidates.items()
        if side not in used
        and side not in chromatic_sides
        and (c.luma <= 14.0 or c.luma >= 245.0)
        and c.depth_frac <= 0.065
        and c.bar_std <= 3.5
        and c.tight_aligned_frac >= 0.85
        and c.step_med >= 32.0
        and c.interior_diff >= 30.0
    ]
    if singles:
        sides, max_d = tuple(c.side for c in singles), max(c.depth_frac for c in singles)
        detail = f"unintended uniform edge border strip on {', '.join(sides)} ({max_d:.1%})"
        findings.append(EdgeBorderFinding("edge_bar", sides, max_d, detail))
    return findings, candidates


def _detect_rounded_corner_mask(
    luma: np.ndarray, uniform_candidates: dict[SideName, _UniformBarCandidate]
) -> EdgeBorderFinding | None:
    """Detect symmetric opaque dark rounded-corner cutouts (rejecting smooth lens vignettes)."""
    h, w = luma.shape
    min_dim = min(h, w)
    insets = {
        s: (c.depth if (c := uniform_candidates.get(s)) and c.luma <= 25.0 else 0) for s in _SIDES
    }
    top_d, bot_d, left_d, right_d = insets["top"], insets["bottom"], insets["left"], insets["right"]
    inner_h, inner_w = h - top_d - bot_d, w - left_d - right_d
    max_t = min(int(round(0.22 * min_dim)), inner_h // 3, inner_w // 3)
    min_t = max(3, int(round(0.008 * min_dim)))
    if inner_h < 32 or inner_w < 32 or max_t <= min_t + 5:
        return None

    corners = (
        ("top_left", top_d, left_d, 1, 1),
        ("top_right", top_d, w - 1 - right_d, 1, -1),
        ("bottom_left", h - 1 - bot_d, left_d, -1, 1),
        ("bottom_right", h - 1 - bot_d, w - 1 - right_d, -1, -1),
    )
    ts, r_win = np.arange(max_t), max(3, int(round(0.018 * min_dim)))
    max_rise_w = max(5, int(round(0.048 * min_dim)))

    matched: list[tuple[str, int, float]] = []
    for name, y0, x0, dy, dx in corners:
        ys, xs = y0 + dy * ts, x0 + dx * ts
        diag = (
            luma[ys, xs]
            + luma[ys, np.clip(xs + dx, 0, w - 1)]
            + luma[np.clip(ys + dy, 0, h - 1), xs]
        ) / 3.0
        l_apex = float(np.median(diag[:2]))
        jump = float(np.percentile(diag[max(4, max_t // 3) :], 75)) - l_apex
        if l_apex > 24.0 or jump < 28.0:
            continue
        t15 = int(np.argmax(diag >= l_apex + 0.15 * jump))
        t50 = int(np.argmax(diag >= l_apex + 0.50 * jump))
        t85 = int(np.argmax(diag >= l_apex + 0.85 * jump))
        if t50 < min_t or t50 >= max_t - 4 or t15 < 2 or diag[t15 - 1] > 24.0:
            continue
        step_ratio = float(diag[min(max_t - 1, t50 + r_win)] - diag[max(0, t50 - r_win)]) / jump
        if max(0, t85 - t15) > max_rise_w or step_ratio < 0.55:
            continue

        # Explicit indexed 2D corner triangle strictly outside the quarter-circle tangent.
        lim = max(2, int(round(1.5 * t15)))
        gy, gx = np.mgrid[0 : min(lim + 1, inner_h), 0 : min(lim + 1, inner_w)]
        tri = (gy + gx) <= lim
        wedge = luma[y0 + dy * gy[tri], x0 + dx * gx[tri]]
        if (
            wedge.size < 4
            or float(np.median(wedge)) > 20.0
            or float(np.std(wedge)) > 8.0
            or float(np.mean(wedge <= 26.0)) < 0.85
        ):
            continue
        matched.append((name, t50, l_apex))

    if len(matched) < 3:
        return None
    t_vals = [t for _, t, _ in matched]
    if (max(t_vals) / max(min(t_vals), 1)) > 1.75 and (max(t_vals) - min(t_vals)) > max(
        4, int(round(0.03 * min_dim))
    ):
        return None

    # Confirm edge midpoints at the same shallow inset are bright (ruling out dark perimeters).
    med_t = int(round(float(np.median(t_vals))))
    off, apex_ref = max(2, int(round(0.55 * med_t))), float(np.median([a for _, _, a in matched]))
    mid_y, mid_x = top_d + inner_h // 2, left_d + inner_w // 2
    hw, hh = max(8, min(32, inner_w // 8)), max(8, min(32, inner_h // 8))
    b_end, r_end = max(1, h - bot_d - off), max(1, w - right_d - off)
    patches = (
        luma[
            min(h - 1, top_d + off) : min(h, top_d + off + 3), max(0, mid_x - hw) : mid_x + hw + 1
        ],
        luma[max(0, b_end - 3) : b_end, max(0, mid_x - hw) : mid_x + hw + 1],
        luma[
            max(0, mid_y - hh) : mid_y + hh + 1, min(w - 1, left_d + off) : min(w, left_d + off + 3)
        ],
        luma[max(0, mid_y - hh) : mid_y + hh + 1, max(0, r_end - 3) : r_end],
    )
    if sum(1 for p in patches if p.size > 0 and float(np.median(p)) >= apex_ref + 25.0) < 3:
        return None

    radius_frac = min(0.5, (med_t / 0.2929) / float(min_dim))
    detail = (
        f"unintended rounded dark corner film-frame mask "
        f"({len(matched)}/4 corners, ~{radius_frac:.0%} corner radius)"
    )
    return EdgeBorderFinding(
        "rounded_corner_mask", tuple(n for n, _, _ in matched), radius_frac, detail
    )


def _detect_sprocket_on_side(luma_view: np.ndarray) -> float | None:
    """Return strip depth fraction if ``luma_view`` starts with periodic film sprockets."""
    depth_dim, span_dim = luma_view.shape
    max_d = min(depth_dim - 10, max(12, int(round(0.14 * depth_dim))))
    min_d = max(5, int(round(0.015 * depth_dim)))
    if max_d <= min_d or span_dim < 48:
        return None

    q25, q50, q92 = (
        np.percentile(luma_view[: min(depth_dim, max_d + 4), :], q, 1) for q in (25, 50, 92)
    )
    in_carrier = (q25 <= 46.0) & (q50 <= 78.0)
    start_k = 0 if bool(in_carrier[0]) else (1 if bool(in_carrier[1]) else -1)
    if float(np.min(q25[:3])) > 44.0 or start_k < 0:
        return None
    carrier_end = start_k
    while carrier_end < max_d and bool(in_carrier[carrier_end]):
        carrier_end += 1
    if not (min_d <= carrier_end < max_d):
        return None

    mod_rows = np.flatnonzero((q92[:carrier_end] - q25[:carrier_end]) >= 45.0)
    if mod_rows.size < max(2, int(round(0.005 * depth_dim))):
        return None
    prof_raw = np.mean(luma_view[int(mod_rows[0]) : int(mod_rows[-1]) + 1, :], axis=0)
    prof = np.convolve(prof_raw, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
    low_v, high_v = float(np.percentile(prof, 25)), float(np.percentile(prof, 92))
    if low_v > 46.0 or (high_v - low_v) < 45.0 or float(np.mean(prof <= 48.0)) < 0.28:
        return None

    bits = (prof >= low_v + 0.5 * (high_v - low_v)).astype(np.int8)
    diffs = np.diff(np.concatenate(([0], bits, [0])))
    min_w, max_w = max(2, int(round(0.008 * span_dim))), max(4, int(round(0.18 * span_dim)))
    runs = [
        (0.5 * (s + e), float(e - s))
        for s, e in zip(np.flatnonzero(diffs == 1), np.flatnonzero(diffs == -1))
        if min_w <= (e - s) <= max_w
    ]
    if not (4 <= len(runs) <= 32) or (runs[-1][0] - runs[0][0]) / float(span_dim) < 0.50:
        return None

    spacings = np.diff(np.asarray([c for c, _ in runs], dtype=np.float64))
    widths = np.asarray([w for _, w in runs], dtype=np.float64)
    mean_sp, mean_w, duty = (
        float(np.mean(spacings)),
        float(np.mean(widths)),
        float(np.sum(widths)) / span_dim,
    )
    if (
        mean_sp <= 0.0
        or (float(np.std(spacings)) / mean_sp) > 0.22
        or mean_w <= 0.0
        or (float(np.std(widths)) / mean_w) > 0.35
        or not (0.08 <= duty <= 0.65)
    ):
        return None

    # Strip confinement: reject repeating structures (windows, fences) extending inward.
    ref_lo = min(depth_dim - 2, carrier_end + max(3, int(round(0.012 * depth_dim))))
    inner = np.mean(
        luma_view[ref_lo : min(depth_dim, ref_lo + max(6, int(round(0.03 * depth_dim)))), :], 0
    )
    a, b = prof - float(np.mean(prof)), inner - float(np.mean(inner))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom > 1e-6 and (float(np.dot(a, b)) / denom) >= 0.50:
        return None
    return carrier_end / float(depth_dim)


def _detect_chromatic_bar_on_side(rgb_view: np.ndarray) -> float | None:
    """Return depth fraction if ``rgb_view`` starts with a narrow high-saturation edge bar."""
    depth_dim, span_dim = rgb_view.shape[:2]
    max_d = min(depth_dim - 10, max(6, int(round(0.08 * depth_dim))))
    min_d = max(3, int(round(0.006 * depth_dim)))
    if max_d <= min_d:
        return None
    search_d = min(depth_dim, max_d + max(14, int(round(0.08 * depth_dim))))
    margin = int(round(0.06 * span_dim)) if span_dim >= 32 else 0
    band = rgb_view[:search_d, margin : span_dim - margin, :]
    cmax, cmin = np.max(band, axis=2), np.min(band, axis=2)
    sat = np.where(cmax > 1.0, (cmax - cmin) / np.maximum(cmax, 1.0), 0.0)
    val = cmax / 255.0
    tol = max(2, int(round(0.006 * depth_dim)))

    # Mode 1: single-hue high-saturation edge bar with a sharp, ruler-straight RGB cliff.
    c0 = np.median(band[: min(3, search_d)], axis=(0, 1))
    in_u = (
        (np.median(sat, axis=1) >= 0.62)
        & (np.mean((sat >= 0.55) & (val >= 0.28), axis=1) >= 0.78)
        & (np.median(np.mean(np.abs(band - c0), axis=2), axis=1) <= 32.0)
    )
    stops_u = np.flatnonzero(~in_u)
    if bool(in_u[0]) and stops_u.size > 0:
        d = int(stops_u[0])
        if (
            min_d <= d <= max_d
            and d + 6 < search_d
            and float(np.median(sat[:d])) >= 0.65
            and float(np.median(val[:d])) >= 0.30
            and float(np.mean(np.std(band[:d], axis=(0, 1)))) <= 22.0
        ):
            post_rgb = band[d + 1 : min(search_d, d + 7)]
            pre_seam = np.median(band[max(0, d - 3) : d], axis=0)
            step_col = np.max(np.mean(np.abs(post_rgb - c0), axis=2), axis=0)
            cliff_col = np.max(np.mean(np.abs(post_rgb - pre_seam[None, :, :]), axis=2), axis=0)
            depart = np.mean(np.abs(band[: min(search_d, d + 12)] - c0), axis=2) >= 28.0
            int_hi = min(search_d, d + max(12, int(round(0.08 * depth_dim))))
            int_diff = float(np.median(np.mean(np.abs(band[d + 2 : int_hi] - c0), axis=2)))
            if (
                float(np.median(step_col)) >= 38.0
                and float(np.median(cliff_col)) >= 28.0
                and float(np.mean(step_col >= 28.0)) >= 0.75
                and _aligned_fraction(depart, d, tol) >= 0.75
                and int_diff >= 35.0
            ):
                return d / float(depth_dim)

    # Mode 2: narrow (<=5%) multi-hue/prism chromatic strip with straight saturation/hue cliff.
    max_prism_d = max(4, int(round(0.05 * depth_dim)))
    in_v = (np.median(sat, axis=1) >= 0.72) & (np.mean((sat >= 0.65) & (val >= 0.32), 1) >= 0.80)
    stops_v = np.flatnonzero(~in_v)
    if bool(in_v[0]) and stops_v.size > 0:
        d = int(stops_v[0])
        if min_d <= d <= max_prism_d and d + 6 < search_d:
            post_lo, post_hi = d + 1, min(search_d, d + 7)
            sat_drop = np.median(sat[:d], axis=0) - np.median(sat[post_lo:post_hi], axis=0)
            rgb_jump = np.mean(
                np.abs(
                    np.median(band[post_lo:post_hi], axis=0) - np.median(band[max(0, d - 2) : d], 0)
                ),
                axis=1,
            )
            sat_cliff = (
                float(np.median(sat_drop)) >= 0.35 and float(np.mean(sat_drop >= 0.25)) >= 0.80
            )
            hue_cliff = (
                float(np.median(sat_drop)) >= 0.15
                and float(np.median(rgb_jump)) >= 55.0
                and float(np.mean(rgb_jump >= 40.0)) >= 0.80
            )
            if sat_cliff or hue_cliff:
                drop_mask = sat[: min(search_d, d + 10)] < (float(np.median(sat[:d])) - 0.18)
                if _aligned_fraction(drop_mask, d, tol) >= 0.80:
                    return d / float(depth_dim)
    return None


def analyze_edge_borders(image: np.ndarray) -> EdgeBorderAnalysis | None:
    """Run all deterministic full-bleed perimeter artifact detectors on an RGB image."""
    prepared = _prepare_rgb_luma(image)
    if prepared is None:
        return None
    rgb, luma = prepared

    chromatic = _scan_sides(
        rgb,
        _detect_chromatic_bar_on_side,
        "chromatic_edge_bar",
        "unintended high-saturation chromatic edge bar",
    )
    chromatic_sides = frozenset(chromatic.sides) if chromatic else frozenset()
    uniform_findings, uniform_cands = _detect_uniform_bars(rgb, chromatic_sides=chromatic_sides)
    rounded = _detect_rounded_corner_mask(luma, uniform_cands)
    sprocket = _scan_sides(
        luma,
        _detect_sprocket_on_side,
        "film_sprocket_strip",
        "unintended film-edge sprocket border strip",
    )

    findings = [*uniform_findings, *(f for f in (rounded, sprocket, chromatic) if f is not None)]
    max_depth = max((f.depth_frac for f in findings), default=0.0)
    if not findings:
        score = 1.0
    else:
        penalty = min(1.0, 0.55 + 0.15 * (len(findings) - 1) + min(0.30, max_depth * 1.5))
        score = round(max(0.0, 1.0 - penalty), 4)

    metrics = {
        "edge_border_score": score,
        "edge_border_uniform_bars": float(len(uniform_findings)),
        "edge_border_rounded_corners": 1.0 if rounded is not None else 0.0,
        "edge_border_sprockets": 1.0 if sprocket is not None else 0.0,
        "edge_border_chromatic_bars": 1.0 if chromatic is not None else 0.0,
        "edge_border_max_depth_frac": round(max_depth, 4),
    }
    return EdgeBorderAnalysis(tuple(findings), score, max_depth, metrics)


def edge_border_check(
    image: np.ndarray,
    *,
    hard: bool = False,
    letterbox_aspect: str = "none",
    framing_device: bool = False,
) -> CheckResult:
    """Build the deterministic ``edge_border`` ``CheckResult`` with configured exemptions."""
    if (letterbox_aspect or "none").strip().lower() != "none":
        return skipped("edge_border", f"explicit letterbox_aspect={letterbox_aspect!r} configured")
    if framing_device:
        return skipped("edge_border", "intentional framing-device overlay configured on shot")
    analysis = analyze_edge_borders(image)
    if analysis is None:
        return skipped("edge_border", "image too small or degenerate for perimeter border analysis")
    failed = analysis.has_artifact
    return CheckResult(
        name="edge_border",
        status=CheckStatus.FAILED if failed else CheckStatus.PASSED,
        hard=hard,
        weight=0.0,
        score=analysis.score,
        detail=analysis.detail if failed else "",
        fix_hint=EDGE_BORDER_REPAIR_INSTRUCTION if failed else None,
        repair_scope="localized_inpaint" if failed else None,
        metrics=analysis.metrics,
    )
