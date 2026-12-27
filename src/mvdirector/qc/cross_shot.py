# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Post-stills cross-shot scale continuity QC via labeled contact sheets.

Single-shot Vision QC evaluates one frame at a time and cannot reliably spot gradual scale drift
across cuts (for example, an intimate room slowly expanding into a cathedral-sized hall, a
freestanding fixture doubling in height, or a recurring prop shrinking/inflating across scenes).
This module groups approved stills by ``setting`` and by recurring ``prop_id``, composites clean
aspect-preserving labeled contact sheets, and invokes one batched VLM call per group to flag
outlier shots before video generation spend.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from pydantic import Field

from mvdirector.errors import ImagesNotSupportedError, LLMError
from mvdirector.models import (
    AssetStatus,
    Attempt,
    CheckResult,
    CheckStatus,
    Manifest,
    QCReport,
    Shot,
    StrictModel,
)
from mvdirector.qc.common import is_transient_vision_error
from mvdirector.qc.vision import CrossShotScaleOutlier, CrossShotScaleVerdict, VisionJudge
from mvdirector.store import path_is_file

log = logging.getLogger(__name__)

_DEFAULT_TILE_WIDTH = 512
_DEFAULT_TILE_HEIGHT = 288
_BANNER_HEIGHT = 28
_MAX_TILES_PER_SHEET = 6
_TRANSIENT_DELAYS = (1.5, 4.0)


@dataclass(frozen=True)
class ScaleAuditGroup:
    """One setting or recurring-prop cohort of stills to inspect side-by-side for scale drift."""

    kind: Literal["setting", "prop"]
    key: str
    label: str
    scale_anchor: str
    shots: tuple[tuple[str, Path], ...]


class CrossShotGroupResult(StrictModel):
    """Cross-shot scale audit verdict for one setting or recurring-prop group."""

    kind: Literal["setting", "prop"]
    key: str
    label: str
    shot_ids: list[str] = Field(default_factory=list)
    consistent: bool = True
    score: float = Field(default=1.0, ge=0.0, le=1.0)
    summary: str = ""
    outliers: list[CrossShotScaleOutlier] = Field(default_factory=list)
    skipped_reason: str = ""
    contact_sheet_paths: list[str] = Field(default_factory=list)


class CrossShotScaleAuditReport(StrictModel):
    """Aggregate report across all audited setting and recurring-prop cohorts."""

    groups: list[CrossShotGroupResult] = Field(default_factory=list)
    flagged_shot_ids: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.flagged_shot_ids


def _resolve_project_still_path(project_root: Path, rel_or_path: str | None) -> Path | None:
    """Resolve an attempt still path strictly inside ``project_root`` (rejecting escapes)."""
    if not rel_or_path or not isinstance(rel_or_path, str):
        return None
    raw = rel_or_path.strip()
    if not raw or "\x00" in raw:
        return None
    root = project_root.resolve()
    candidate = Path(raw)
    if candidate.is_absolute():
        return None
    try:
        resolved = (root / candidate).resolve()
    except OSError:
        return None
    if not resolved.is_relative_to(root):
        return None
    return resolved if path_is_file(resolved) else None


def _select_still_attempt(shot: Shot, *, require_approved: bool) -> Attempt | None:
    """Return the active still attempt eligible for cross-shot scale inspection."""
    if require_approved and not (
        shot.still.status is AssetStatus.PASSED or shot.still.is_reviewer_approved
    ):
        return None
    chosen = shot.still.selected
    if chosen is not None and chosen.path:
        return chosen
    for attempt in reversed(shot.still.attempts):
        if (
            attempt.path
            and attempt.error is None
            and (not require_approved or (attempt.qc is not None and attempt.qc.passed))
        ):
            return attempt
    return None


def group_stills_for_scale_audit(
    manifest: Manifest,
    project_root: Path,
    *,
    settings: Collection[str] | None = None,
    props: Collection[str] | None = None,
    require_approved: bool = True,
) -> list[ScaleAuditGroup]:
    """Group eligible stills by normalized ``setting`` and recurring ``prop_id``."""
    setting_filter = (
        {s.strip().casefold() for s in settings if s and s.strip()} if settings else None
    )
    prop_filter = {p.strip().casefold() for p in props if p and p.strip()} if props else None

    set_design_by_key = {
        s.name.strip().casefold(): s for s in manifest.visual_bible.settings if s.name.strip()
    }
    prop_design_by_key = {p.id.strip().casefold(): p for p in manifest.visual_bible.props}

    by_setting: dict[str, list[tuple[str, Path]]] = {}
    setting_labels: dict[str, str] = {}
    by_prop: dict[str, list[tuple[str, Path]]] = {}

    for shot in manifest.shots:
        attempt = _select_still_attempt(shot, require_approved=require_approved)
        if attempt is None:
            continue
        still_path = _resolve_project_still_path(project_root, attempt.path)
        if still_path is None:
            continue

        raw_setting = (shot.setting or "").strip()
        if raw_setting:
            s_key = raw_setting.casefold()
            if setting_filter is None or s_key in setting_filter:
                setting_labels.setdefault(s_key, raw_setting)
                by_setting.setdefault(s_key, []).append((shot.id, still_path))

        for raw_pid in shot.props:
            p_key = (raw_pid or "").strip().casefold()
            if not p_key:
                continue
            if prop_filter is not None and p_key not in prop_filter:
                continue
            by_prop.setdefault(p_key, []).append((shot.id, still_path))

    groups: list[ScaleAuditGroup] = []
    for s_key, items in by_setting.items():
        if len(items) < 2:
            continue
        sd = set_design_by_key.get(s_key)
        anchor = ""
        if sd is not None:
            anchor = sd.scale_bounds.strip() or sd.description.strip()
        groups.append(
            ScaleAuditGroup(
                kind="setting",
                key=s_key,
                label=sd.name.strip()
                if sd is not None and sd.name.strip()
                else setting_labels[s_key],
                scale_anchor=anchor[:240],
                shots=tuple(items),
            )
        )

    for p_key, items in by_prop.items():
        if len(items) < 2:
            continue
        pd = prop_design_by_key.get(p_key)
        label = pd.name.strip() if pd is not None and pd.name.strip() else p_key
        anchor = ""
        if pd is not None:
            parts = [p for p in (pd.scale_anchor.strip(), pd.description.strip()) if p]
            anchor = "; ".join(parts)
        groups.append(
            ScaleAuditGroup(
                kind="prop",
                key=p_key,
                label=label,
                scale_anchor=anchor[:240],
                shots=tuple(items),
            )
        )

    return groups


def chunk_group_tiles(
    tiles: Sequence[tuple[str, Path]], *, max_tiles: int = _MAX_TILES_PER_SHEET
) -> list[list[tuple[str, Path]]]:
    """Split large cohorts into ``<= max_tiles`` sheets while pinning tile #0 as anchor."""
    if not tiles:
        return []
    cap = (
        max(2, min(9, int(max_tiles))) if not isinstance(max_tiles, bool) else _MAX_TILES_PER_SHEET
    )
    items = list(tiles)
    if len(items) <= cap:
        return [items]
    anchor = items[0]
    step = cap - 1
    chunks: list[list[tuple[str, Path]]] = []
    for start in range(1, len(items), step):
        batch = items[start : start + step]
        if batch:
            chunks.append([anchor, *batch])
    return chunks


def build_scale_contact_sheet(
    tiles: Sequence[tuple[str, Path]],
    *,
    tile_width: int = _DEFAULT_TILE_WIDTH,
    tile_height: int = _DEFAULT_TILE_HEIGHT,
) -> np.ndarray:
    """Composite aspect-preserving labeled still tiles into an RGB contact-sheet array.

    Every tile preserves its exact native aspect ratio (letterboxed inside a dark neutral canvas)
    so the sheet never introduces artificial stretch or distortion during scale auditing.
    """
    if not tiles:
        raise ValueError("Cannot build a contact sheet from an empty tile list.")
    tw = max(128, min(1024, int(tile_width)))
    th = max(72, min(1024, int(tile_height)))
    n = len(tiles)
    cols = 2 if n <= 4 else 3
    rows = int(math.ceil(n / float(cols)))
    cell_h = th + _BANNER_HEIGHT
    gap = 6
    canvas_w = cols * tw + (cols + 1) * gap
    canvas_h = rows * cell_h + (rows + 1) * gap

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)

    for idx, (shot_id, img_path) in enumerate(tiles):
        r, c = divmod(idx, cols)
        ox = gap + c * (tw + gap)
        oy = gap + r * (cell_h + gap)
        # High-contrast label banner with exact shot_id
        draw.rectangle((ox, oy, ox + tw - 1, oy + _BANNER_HEIGHT - 1), fill=(32, 34, 42))
        label = f"TILE {idx + 1}: {shot_id}"
        if idx == 0:
            label = f"{label} (ANCHOR)"
        draw.text((ox + 8, oy + 8), label, fill=(242, 244, 248))

        with Image.open(img_path) as opened:
            rgb = opened.convert("RGB")
            fitted = ImageOps.pad(
                rgb, (tw, th), method=Image.Resampling.LANCZOS, color=(12, 12, 16)
            )
        canvas.paste(fitted, (ox, oy + _BANNER_HEIGHT))

    return np.ascontiguousarray(np.asarray(canvas, dtype=np.uint8))


def _apply_group_qc_to_manifest(
    manifest: Manifest,
    result: CrossShotGroupResult,
    *,
    hard_min: float,
    attach_director_notes: bool,
) -> None:
    """Record an advisory ``cross_shot_scale`` CheckResult on audited shots' selected stills."""
    outlier_by_shot: dict[str, list[CrossShotScaleOutlier]] = {}
    for out in result.outliers:
        outlier_by_shot.setdefault(out.shot_id, []).append(out)

    shot_map = {s.id: s for s in manifest.shots}
    for sid in result.shot_ids:
        shot = shot_map.get(sid)
        if shot is None:
            continue
        attempt = shot.still.selected
        if attempt is None:
            continue
        if attempt.qc is None:
            attempt.qc = QCReport(passed=True, score=1.0, checks=[])

        shot_outliers = outlier_by_shot.get(sid, [])
        check_name = "cross_shot_scale"
        # Preserve prior cross_shot_scale failures from another group (e.g. setting + prop)
        existing = next((c for c in attempt.qc.checks if c.name == check_name), None)
        if shot_outliers:
            detail_parts = [
                f"{result.kind} '{result.label}' [{o.drift_kind}]: {o.reason or 'scale drift'}"
                for o in shot_outliers
            ]
            fixes = [o.fix for o in shot_outliers if o.fix]
            new_detail = "; ".join(detail_parts)
            new_fix = "; ".join(dict.fromkeys(fixes)) or (
                f"Match {result.kind} '{result.label}' scale to anchor shot {result.shot_ids[0]}."
            )
            eff_score = min(result.score, max(0.0, hard_min - 0.15))
            if existing is not None:
                merged_detail = (
                    f"{existing.detail}; {new_detail}"
                    if existing.detail and existing.status is CheckStatus.FAILED
                    else new_detail
                )
                merged_fix = (
                    f"{existing.fix_hint}; {new_fix}"
                    if existing.fix_hint and existing.status is CheckStatus.FAILED
                    else new_fix
                )
                existing.status = CheckStatus.FAILED
                existing.score = (
                    min(existing.score, eff_score) if existing.score is not None else eff_score
                )
                existing.detail = merged_detail
                existing.fix_hint = merged_fix
                existing.metrics["cross_shot_outliers"] = existing.metrics.get(
                    "cross_shot_outliers", 0.0
                ) + float(len(shot_outliers))
            else:
                attempt.qc.checks.append(
                    CheckResult(
                        name=check_name,
                        status=CheckStatus.FAILED,
                        hard=False,
                        weight=0.0,
                        score=round(eff_score, 4),
                        detail=new_detail,
                        fix_hint=new_fix,
                        metrics={
                            "cross_shot_score": round(result.score, 4),
                            "cross_shot_outliers": float(len(shot_outliers)),
                        },
                    )
                )
            if attach_director_notes:
                note = f"Cross-shot scale drift: {new_detail} ({new_fix})"
                existing_note = (shot.still.director_note or "").strip()
                if note not in existing_note:
                    shot.still.director_note = (
                        f"{existing_note} | {note}" if existing_note else note
                    )
        elif existing is None:
            attempt.qc.checks.append(
                CheckResult(
                    name=check_name,
                    status=CheckStatus.PASSED,
                    hard=False,
                    weight=0.0,
                    score=round(result.score, 4),
                    detail=(
                        f"Consistent across {result.kind} '{result.label}' "
                        f"({len(result.shot_ids)} shots)"
                    ),
                    metrics={
                        "cross_shot_score": round(result.score, 4),
                        "cross_shot_outliers": 0.0,
                    },
                )
            )


def run_cross_shot_scale_audit(
    manifest: Manifest,
    project_root: Path,
    judge: VisionJudge | None,
    *,
    settings: Collection[str] | None = None,
    props: Collection[str] | None = None,
    require_approved: bool = True,
    hard_min: float = 0.65,
    transient_retries: int = 2,
    apply_qc_checks: bool = False,
    attach_director_notes: bool = False,
    save_sheets_dir: Path | None = None,
) -> CrossShotScaleAuditReport:
    """Audit approved stills grouped by setting and recurring prop for cross-shot scale drift."""
    groups = group_stills_for_scale_audit(
        manifest,
        project_root,
        settings=settings,
        props=props,
        require_approved=require_approved,
    )
    if not groups:
        return CrossShotScaleAuditReport()

    resolved_save_dir: Path | None = None
    if save_sheets_dir is not None:
        root = project_root.resolve()
        candidate = (
            save_sheets_dir.resolve()
            if save_sheets_dir.is_absolute()
            else (root / save_sheets_dir).resolve()
        )
        if not candidate.is_relative_to(root):
            raise ValueError(
                f"save_sheets_dir {save_sheets_dir!r} must stay inside project root {root}."
            )
        candidate.mkdir(parents=True, exist_ok=True)
        resolved_save_dir = candidate

    results: list[CrossShotGroupResult] = []
    flagged_set: set[str] = set()
    max_attempts = max(1, 1 + max(0, int(transient_retries)))

    for group in groups:
        all_shot_ids = [sid for sid, _ in group.shots]
        if judge is None:
            results.append(
                CrossShotGroupResult(
                    kind=group.kind,
                    key=group.key,
                    label=group.label,
                    shot_ids=all_shot_ids,
                    skipped_reason="no vision judge configured",
                )
            )
            continue
        if judge.disabled_reason:
            results.append(
                CrossShotGroupResult(
                    kind=group.kind,
                    key=group.key,
                    label=group.label,
                    shot_ids=all_shot_ids,
                    skipped_reason=f"vision judge disabled: {judge.disabled_reason}",
                )
            )
            continue

        chunks = chunk_group_tiles(group.shots)
        sheet_paths: list[str] = []
        chunk_verdicts: list[CrossShotScaleVerdict] = []
        skip_reason = ""

        for c_idx, chunk in enumerate(chunks, start=1):
            try:
                sheet = build_scale_contact_sheet(chunk)
            except (OSError, ValueError) as exc:
                skip_reason = f"could not build contact sheet: {exc}"
                break

            if resolved_save_dir is not None:
                safe_key = "".join(
                    ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in group.key
                )[:48]
                out_png = resolved_save_dir / f"scale_{group.kind}_{safe_key}_{c_idx:02d}.png"
                Image.fromarray(sheet).save(out_png, format="PNG")
                sheet_paths.append(str(out_png.relative_to(project_root.resolve())))

            chunk_ids = [sid for sid, _ in chunk]
            verdict: CrossShotScaleVerdict | None = None
            for attempt_idx in range(max_attempts):
                try:
                    verdict = judge.judge_cross_shot_scale(
                        sheet,
                        group_kind=group.kind,
                        group_label=group.label,
                        shot_ids=chunk_ids,
                        scale_anchor=group.scale_anchor,
                    )
                    break
                except ImagesNotSupportedError as exc:
                    skip_reason = str(exc)
                    break
                except LLMError as exc:
                    if is_transient_vision_error(exc) and attempt_idx + 1 < max_attempts:
                        delay = _TRANSIENT_DELAYS[min(attempt_idx, len(_TRANSIENT_DELAYS) - 1)]
                        time.sleep(delay)
                        continue
                    skip_reason = f"vision judge unavailable: {exc}"
                    break
            if verdict is None:
                if not skip_reason:
                    skip_reason = "vision judge returned no verdict"
                break
            chunk_verdicts.append(verdict)

        if skip_reason and not chunk_verdicts:
            results.append(
                CrossShotGroupResult(
                    kind=group.kind,
                    key=group.key,
                    label=group.label,
                    shot_ids=all_shot_ids,
                    skipped_reason=skip_reason,
                    contact_sheet_paths=sheet_paths,
                )
            )
            continue

        dedup_outliers: dict[tuple[str, str], CrossShotScaleOutlier] = {}
        for v in chunk_verdicts:
            for o in v.outliers:
                dedup_outliers.setdefault((o.shot_id, o.drift_kind), o)
        outliers = list(dedup_outliers.values())
        min_score = round(min(v.score for v in chunk_verdicts), 4)
        consistent = (
            all(v.consistent for v in chunk_verdicts) and not outliers and min_score >= hard_min
        )
        summaries = [v.summary for v in chunk_verdicts if v.summary]
        group_res = CrossShotGroupResult(
            kind=group.kind,
            key=group.key,
            label=group.label,
            shot_ids=all_shot_ids,
            consistent=consistent,
            score=min_score,
            summary=" | ".join(dict.fromkeys(summaries)),
            outliers=outliers,
            skipped_reason=skip_reason,
            contact_sheet_paths=sheet_paths,
        )
        for o in outliers:
            flagged_set.add(o.shot_id)
        if apply_qc_checks or attach_director_notes:
            _apply_group_qc_to_manifest(
                manifest,
                group_res,
                hard_min=hard_min,
                attach_director_notes=attach_director_notes,
            )
        results.append(group_res)

    ordered_flagged = [s.id for s in manifest.shots if s.id in flagged_set]
    return CrossShotScaleAuditReport(groups=results, flagged_shot_ids=ordered_flagged)
