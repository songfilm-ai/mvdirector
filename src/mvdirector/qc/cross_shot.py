# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Post-stills cross-shot scale continuity QC via labeled contact sheets."""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import time
import unicodedata
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import Field

from mvdirector.errors import ImagesNotSupportedError, LLMError, LLMUnavailableError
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

_BANNER_HEIGHT = 34
_TILE_GAP = 6
_MAX_TILES_PER_SHEET = 6
_TRANSIENT_DELAYS = (1.5, 4.0)
_CHECK_NAME = "cross_shot_scale"
_DIRECTOR_NOTE_PREFIX = "Cross-shot scale drift:"


@dataclass(frozen=True)
class ScaleAuditShot:
    """One eligible still attempt included in a cross-shot scale cohort."""

    shot_id: str
    attempt_number: int
    path: Path


@dataclass(frozen=True)
class ScaleAuditGroup:
    """One setting or recurring-prop cohort of stills to inspect side-by-side for scale drift."""

    kind: Literal["setting", "prop"]
    key: str
    label: str
    scale_anchor: str
    shots: tuple[ScaleAuditShot, ...]


class CrossShotGroupResult(StrictModel):
    """Cross-shot scale audit verdict for one setting or recurring-prop group."""

    kind: Literal["setting", "prop"]
    key: str
    label: str
    shot_ids: list[str] = Field(default_factory=list)
    audited_shot_ids: list[str] = Field(default_factory=list)
    audited_attempts: dict[str, int] = Field(default_factory=dict)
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
        """True iff no shot was flagged and every evaluated group passed consistently."""
        if self.flagged_shot_ids:
            return False
        return all(
            g.consistent or (bool(g.skipped_reason) and not g.audited_shot_ids) for g in self.groups
        )

    @property
    def has_audited_groups(self) -> bool:
        """True when at least one group received a Vision QC verdict."""
        return any(bool(g.audited_shot_ids) for g in self.groups)


def _norm_key(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().casefold()


def _resolve_project_still_path(project_root: Path, rel_or_path: str | None) -> Path | None:
    if not rel_or_path or not isinstance(rel_or_path, str):
        return None
    raw = rel_or_path.strip()
    if not raw or "\x00" in raw or Path(raw).is_absolute():
        return None
    root = project_root.resolve()
    try:
        resolved = (root / raw).resolve()
    except OSError:
        return None
    return resolved if resolved.is_relative_to(root) and path_is_file(resolved) else None


def _select_still_attempt(shot: Shot, *, require_approved: bool) -> Attempt | None:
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
    focus_shot_ids: Collection[str] | None = None,
    require_approved: bool = True,
) -> list[ScaleAuditGroup]:
    """Group eligible stills by canonical ``setting`` and recurring ``prop_id``."""
    bible = manifest.visual_bible
    setting_filter = (
        {
            _norm_key(ms.name if (ms := bible.find_set(raw)) is not None else raw)
            for raw in settings
            if raw and raw.strip()
        }
        if settings is not None
        else None
    )
    prop_filter = (
        {
            _norm_key(mp.id if (mp := bible.find_prop(raw)) is not None else raw)
            for raw in props
            if raw and raw.strip()
        }
        if props is not None
        else None
    )
    focus_set = set(focus_shot_ids) if focus_shot_ids is not None else None

    by_setting: dict[str, list[ScaleAuditShot]] = {}
    setting_seen: dict[str, set[str]] = {}
    setting_meta: dict[str, tuple[str, object | None]] = {}
    by_prop: dict[str, list[ScaleAuditShot]] = {}
    prop_seen: dict[str, set[str]] = {}
    prop_designs: dict[str, object] = {}

    for shot in manifest.shots:
        attempt = _select_still_attempt(shot, require_approved=require_approved)
        path = _resolve_project_still_path(project_root, attempt.path) if attempt else None
        if attempt is None or path is None:
            continue
        entry = ScaleAuditShot(shot.id, attempt.number, path)
        if raw_setting := (shot.setting or "").strip():
            m_set = bible.find_set(raw_setting)
            label = m_set.name.strip() if m_set and m_set.name.strip() else raw_setting
            s_key = _norm_key(label)
            if (setting_filter is None or s_key in setting_filter) and shot.id not in (
                seen_s := setting_seen.setdefault(s_key, set())
            ):
                seen_s.add(shot.id)
                setting_meta.setdefault(s_key, (label, m_set))
                by_setting.setdefault(s_key, []).append(entry)
        for raw_pid in shot.props:
            if not (cleaned := (raw_pid or "").strip()):
                continue
            m_prop = bible.find_prop(cleaned)
            p_key = _norm_key(m_prop.id if m_prop else cleaned)
            if (
                p_key
                and (prop_filter is None or p_key in prop_filter)
                and shot.id not in (seen_p := prop_seen.setdefault(p_key, set()))
            ):
                seen_p.add(shot.id)
                if m_prop is not None:
                    prop_designs.setdefault(p_key, m_prop)
                by_prop.setdefault(p_key, []).append(entry)

    def _keep(items: list[ScaleAuditShot]) -> bool:
        return len(items) >= 2 and (focus_set is None or any(x.shot_id in focus_set for x in items))

    groups: list[ScaleAuditGroup] = []
    for s_key, items in by_setting.items():
        if not _keep(items):
            continue
        label, sd = setting_meta[s_key]
        anchor = (
            (
                str(getattr(sd, "scale_bounds", "") or "").strip()
                or str(getattr(sd, "description", "") or "").strip()
            )
            if sd
            else ""
        )
        groups.append(ScaleAuditGroup("setting", s_key, label, anchor[:240], tuple(items)))

    for p_key, items in by_prop.items():
        if not _keep(items):
            continue
        pd = prop_designs.get(p_key)
        raw_name = str(getattr(pd, "name", "") or "").strip() if pd else ""
        anchor = (
            "; ".join(
                p
                for p in (
                    str(getattr(pd, "scale_anchor", "") or "").strip(),
                    str(getattr(pd, "description", "") or "").strip(),
                )
                if p
            )
            if pd
            else ""
        )
        groups.append(ScaleAuditGroup("prop", p_key, raw_name or p_key, anchor[:240], tuple(items)))
    return groups


def chunk_group_tiles(
    tiles: Sequence[ScaleAuditShot], *, max_tiles: int = _MAX_TILES_PER_SHEET
) -> list[list[ScaleAuditShot]]:
    """Split large cohorts into ``<= max_tiles`` sheets while pinning tile #0 as anchor."""
    if not tiles:
        return []
    cap = (
        max(2, min(9, int(max_tiles))) if not isinstance(max_tiles, bool) else _MAX_TILES_PER_SHEET
    )
    items = list(tiles)
    if len(items) <= cap:
        return [items]
    anchor, step = items[0], cap - 1
    return [[anchor, *items[start : start + step]] for start in range(1, len(items), step)]


def _load_banner_font() -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=18)
    except TypeError:
        return ImageFont.load_default()


def _resolve_tile_layout(
    sample_size: tuple[int, int],
    tile_count: int,
    *,
    tile_width: int | None,
    tile_height: int | None,
) -> tuple[int, int, int]:
    """Choose ``(tile_w, tile_h, cols)`` tailored to cohort aspect ratio within 1024px max side."""
    if tile_width is not None or tile_height is not None:
        tw = max(128, min(1024, int(tile_width if tile_width is not None else 500)))
        th = max(72, min(1024, int(tile_height if tile_height is not None else 282)))
        return tw, th, (2 if tile_count <= 4 else 3)
    ratio = max(1, sample_size[0]) / float(max(1, sample_size[1]))
    if ratio > 1.15:
        return 500, 282, (2 if tile_count <= 6 else 3)
    if ratio < 0.87:
        return 320, 468, (2 if tile_count in (1, 2, 4) else 3)
    return 320, 320, (2 if tile_count <= 4 else 3)


def build_scale_contact_sheet(
    tiles: Sequence[ScaleAuditShot | tuple[str, Path]],
    *,
    tile_width: int | None = None,
    tile_height: int | None = None,
) -> np.ndarray:
    """Composite EXIF-normalized, aspect-preserving labeled tiles into an RGB contact sheet."""
    if not tiles:
        raise ValueError("Cannot build a contact sheet from an empty tile list.")
    loaded: list[tuple[str, Image.Image]] = []
    for t in tiles:
        sid, path = (t.shot_id, t.path) if isinstance(t, ScaleAuditShot) else t
        with Image.open(path) as opened:
            loaded.append((sid, ImageOps.exif_transpose(opened).convert("RGB")))

    tw, th, cols = _resolve_tile_layout(
        loaded[0][1].size, len(loaded), tile_width=tile_width, tile_height=tile_height
    )
    rows = int(math.ceil(len(loaded) / float(cols)))
    cell_h, gap = th + _BANNER_HEIGHT, _TILE_GAP
    canvas = Image.new(
        "RGB", (cols * tw + (cols + 1) * gap, rows * cell_h + (rows + 1) * gap), (18, 18, 22)
    )
    draw = ImageDraw.Draw(canvas)
    font = _load_banner_font()

    for idx, (shot_id, rgb) in enumerate(loaded):
        r, c = divmod(idx, cols)
        ox, oy = gap + c * (tw + gap), gap + r * (cell_h + gap)
        draw.rectangle((ox, oy, ox + tw - 1, oy + _BANNER_HEIGHT - 1), fill=(28, 30, 38))
        label = f"TILE {idx + 1}: {shot_id}" + (" (ANCHOR)" if idx == 0 else "")
        draw.text((ox + 8, oy + 7), label, fill=(248, 250, 252), font=font)
        fitted = ImageOps.pad(rgb, (tw, th), method=Image.Resampling.LANCZOS, color=(12, 12, 16))
        canvas.paste(fitted, (ox, oy + _BANNER_HEIGHT))
    return np.ascontiguousarray(np.asarray(canvas, dtype=np.uint8))


def _find_attempt(shot: Shot, attempt_number: int | None) -> Attempt | None:
    if attempt_number is not None:
        return next((att for att in shot.still.attempts if att.number == attempt_number), None)
    return shot.still.selected


def _upsert_cross_shot_check(attempt: Attempt, check: CheckResult) -> None:
    if attempt.qc is None:
        attempt.qc = QCReport(passed=True, score=1.0, checks=[])
    for idx, existing in enumerate(attempt.qc.checks):
        if existing.name == _CHECK_NAME:
            attempt.qc.checks[idx] = check
            return
    attempt.qc.checks.append(check)


def _update_director_note(shot: Shot, note_body: str | None) -> bool:
    raw = (shot.still.director_note or "").strip()
    kept = [
        p.strip()
        for p in raw.split(" | ")
        if p.strip() and not p.strip().startswith(_DIRECTOR_NOTE_PREFIX)
    ]
    if note_body:
        kept.append(f"{_DIRECTOR_NOTE_PREFIX} {note_body}")
    new_note = " | ".join(kept) or None
    if new_note == (shot.still.director_note or None):
        return False
    shot.still.director_note = new_note
    return True


def apply_cross_shot_audit_report(
    manifest: Manifest,
    report: CrossShotScaleAuditReport,
    *,
    hard_min: float = 0.65,
    apply_qc_checks: bool = False,
    attach_director_notes: bool = False,
    target_shot_ids: Collection[str] | None = None,
) -> bool:
    """Idempotently apply aggregated cross-shot audit results onto ``manifest``."""
    if not (apply_qc_checks or attach_director_notes) or not report.groups:
        return False
    target_filter = set(target_shot_ids) if target_shot_ids is not None else None
    shot_map = {s.id: s for s in manifest.shots}

    audited_groups_by_key: dict[tuple[str, int | None], list[CrossShotGroupResult]] = {}
    outliers_by_key: dict[
        tuple[str, int | None], list[tuple[CrossShotGroupResult, CrossShotScaleOutlier]]
    ] = {}
    group_failures_by_key: dict[tuple[str, int | None], list[CrossShotGroupResult]] = {}
    unaudited_by_key: dict[tuple[str, int | None], list[str]] = {}

    for grp in report.groups:
        audited_set = set(grp.audited_shot_ids)
        grp_outlier_shots = {o.shot_id for o in grp.outliers}
        for sid in grp.shot_ids:
            if target_filter is not None and sid not in target_filter:
                continue
            key = (sid, grp.audited_attempts.get(sid))
            if sid in audited_set:
                audited_groups_by_key.setdefault(key, []).append(grp)
                outliers_by_key.setdefault(key, []).extend(
                    (grp, out) for out in grp.outliers if out.shot_id == sid
                )
                if not grp.consistent and sid not in grp_outlier_shots and not grp.outliers:
                    group_failures_by_key.setdefault(key, []).append(grp)
            elif grp.skipped_reason and grp.audited_shot_ids:
                unaudited_by_key.setdefault(key, []).append(
                    f"{grp.kind} '{grp.label}': {grp.skipped_reason}"
                )

    changed = False
    for sid, att_num in dict.fromkeys([*audited_groups_by_key, *unaudited_by_key]):
        shot = shot_map.get(sid)
        attempt = _find_attempt(shot, att_num) if shot is not None else None
        if shot is None or attempt is None:
            continue
        shot_groups = audited_groups_by_key.get((sid, att_num), [])
        shot_outliers = outliers_by_key.get((sid, att_num), [])
        group_failures = group_failures_by_key.get((sid, att_num), [])
        unaudited = unaudited_by_key.get((sid, att_num), [])

        if not shot_groups:
            if apply_qc_checks and unaudited:
                detail = f"Unaudited due to partial failure ({'; '.join(unaudited)})"
                _upsert_cross_shot_check(
                    attempt,
                    CheckResult(
                        name=_CHECK_NAME,
                        status=CheckStatus.SKIPPED,
                        hard=False,
                        weight=0.0,
                        detail=detail,
                    ),
                )
                changed = True
            continue

        min_score = round(min(g.score for g in shot_groups), 4)
        if shot_outliers or group_failures:
            details = [
                f"{g.kind} '{g.label}' [{o.drift_kind}]: {o.reason or 'scale drift'}"
                for g, o in shot_outliers
            ]
            fixes = [
                o.fix or f"Match {g.kind} '{g.label}' scale to anchor shot {g.shot_ids[0]}."
                for g, o in shot_outliers
                if o.fix or g.shot_ids
            ]
            for g in group_failures:
                reason = g.summary or g.skipped_reason or f"score {g.score:.2f} < {hard_min}"
                details.append(f"{g.kind} '{g.label}' [group_inconsistent]: {reason}")
                if g.shot_ids:
                    fixes.append(
                        f"Review {g.kind} '{g.label}' scale consistency against anchor "
                        f"shot {g.shot_ids[0]}."
                    )
            dedup_detail = "; ".join(dict.fromkeys(details))
            dedup_fix = "; ".join(dict.fromkeys(fixes))
            if apply_qc_checks:
                _upsert_cross_shot_check(
                    attempt,
                    CheckResult(
                        name=_CHECK_NAME,
                        status=CheckStatus.FAILED,
                        hard=False,
                        weight=0.0,
                        score=round(min(min_score, max(0.0, hard_min - 0.15)), 4),
                        detail=dedup_detail,
                        fix_hint=dedup_fix,
                        metrics={
                            "cross_shot_score": min_score,
                            "cross_shot_outliers": float(len(shot_outliers)),
                        },
                    ),
                )
                changed = True
            if attach_director_notes:
                note_body = f"{dedup_detail} ({dedup_fix})" if dedup_fix else dedup_detail
                changed = _update_director_note(shot, note_body) or changed
        else:
            if apply_qc_checks:
                labels = ", ".join(dict.fromkeys(f"{g.kind} '{g.label}'" for g in shot_groups))
                _upsert_cross_shot_check(
                    attempt,
                    CheckResult(
                        name=_CHECK_NAME,
                        status=CheckStatus.PASSED,
                        hard=False,
                        weight=0.0,
                        score=min_score,
                        detail=f"Consistent across {labels}",
                        metrics={"cross_shot_score": min_score, "cross_shot_outliers": 0.0},
                    ),
                )
                changed = True
            if attach_director_notes:
                changed = _update_director_note(shot, None) or changed
    return changed


def _safe_sheet_output_path(save_dir: Path, kind: str, key: str, chunk_idx: int) -> Path:
    prefix = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in key)[:36]
    digest = hashlib.sha256(f"{kind}:{key}".encode()).hexdigest()[:10]
    candidate = (save_dir / f"scale_{kind}_{prefix}_{digest}_{chunk_idx:02d}.png").resolve()
    if not candidate.is_relative_to(save_dir):
        raise ValueError(f"Contact sheet path {candidate!r} escapes {save_dir!r}.")
    return candidate


def _skipped_group_result(
    group: ScaleAuditGroup, reason: str, sheet_paths: list[str] | None = None
) -> CrossShotGroupResult:
    return CrossShotGroupResult(
        kind=group.kind,
        key=group.key,
        label=group.label,
        shot_ids=[item.shot_id for item in group.shots],
        audited_attempts={item.shot_id: item.attempt_number for item in group.shots},
        skipped_reason=reason,
        contact_sheet_paths=sheet_paths or [],
    )


def run_cross_shot_scale_audit(
    manifest: Manifest,
    project_root: Path,
    judge: VisionJudge | None,
    *,
    settings: Collection[str] | None = None,
    props: Collection[str] | None = None,
    focus_shot_ids: Collection[str] | None = None,
    target_shot_ids: Collection[str] | None = None,
    require_approved: bool = True,
    hard_min: float = 0.65,
    transient_retries: int = 2,
    apply_qc_checks: bool = False,
    attach_director_notes: bool = False,
    save_sheets_dir: Path | None = None,
    cancel_event: threading.Event | None = None,
) -> CrossShotScaleAuditReport:
    """Audit approved stills grouped by setting and recurring prop for cross-shot scale drift."""
    groups = group_stills_for_scale_audit(
        manifest,
        project_root,
        settings=settings,
        props=props,
        focus_shot_ids=focus_shot_ids,
        require_approved=require_approved,
    )
    if not groups:
        return CrossShotScaleAuditReport()

    resolved_root = project_root.resolve()
    resolved_save_dir: Path | None = None
    if save_sheets_dir is not None:
        candidate = (
            save_sheets_dir.resolve()
            if save_sheets_dir.is_absolute()
            else (resolved_root / save_sheets_dir).resolve()
        )
        if not candidate.is_relative_to(resolved_root):
            raise ValueError(
                f"save_sheets_dir {save_sheets_dir!r} must stay inside project root "
                f"{resolved_root}."
            )
        candidate.mkdir(parents=True, exist_ok=True)
        resolved_save_dir = candidate

    results: list[CrossShotGroupResult] = []
    flagged_set: set[str] = set()
    max_attempts = max(1, 1 + max(0, int(transient_retries)))

    for group in groups:
        if cancel_event is not None and cancel_event.is_set():
            results.append(_skipped_group_result(group, "cancelled"))
            continue
        if judge is None:
            results.append(_skipped_group_result(group, "no vision judge configured"))
            continue
        if judge.disabled_reason:
            results.append(
                _skipped_group_result(group, f"vision judge disabled: {judge.disabled_reason}")
            )
            continue

        sheet_paths: list[str] = []
        chunk_verdicts: list[CrossShotScaleVerdict] = []
        audited_ids: list[str] = []
        audited_seen: set[str] = set()
        skip_reason = ""

        for c_idx, chunk in enumerate(chunk_group_tiles(group.shots), start=1):
            if cancel_event is not None and cancel_event.is_set():
                skip_reason = "cancelled"
                break
            if judge.disabled_reason:
                skip_reason = f"vision judge disabled: {judge.disabled_reason}"
                break
            try:
                sheet = build_scale_contact_sheet(chunk)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                skip_reason = f"could not build contact sheet: {exc}"
                break
            if resolved_save_dir is not None:
                out_png = _safe_sheet_output_path(resolved_save_dir, group.kind, group.key, c_idx)
                Image.fromarray(sheet).save(out_png, format="PNG")
                sheet_paths.append(str(out_png.relative_to(resolved_root)))

            chunk_ids = [item.shot_id for item in chunk]
            verdict: CrossShotScaleVerdict | None = None
            for attempt_idx in range(max_attempts):
                if cancel_event is not None and cancel_event.is_set():
                    skip_reason = "cancelled"
                    break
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
                    reason = f"the model does not accept images ({exc})"
                    judge.disable(reason, unsupported_images=True)
                    skip_reason = reason
                    break
                except LLMError as exc:
                    if is_transient_vision_error(exc) and attempt_idx + 1 < max_attempts:
                        delay = _TRANSIENT_DELAYS[min(attempt_idx, len(_TRANSIENT_DELAYS) - 1)]
                        if cancel_event is not None and cancel_event.wait(delay):
                            skip_reason = "cancelled"
                            break
                        if cancel_event is None:
                            time.sleep(delay)
                        continue
                    if isinstance(exc, LLMUnavailableError) and not is_transient_vision_error(exc):
                        judge.record_unavailable(str(exc))
                    skip_reason = f"vision judge unavailable: {exc}"
                    break
            if verdict is None:
                skip_reason = skip_reason or "vision judge returned no verdict"
                break
            chunk_verdicts.append(verdict)
            for sid in chunk_ids:
                if sid not in audited_seen:
                    audited_seen.add(sid)
                    audited_ids.append(sid)

        if skip_reason and not chunk_verdicts:
            results.append(_skipped_group_result(group, skip_reason, sheet_paths))
            continue

        dedup_outliers: dict[tuple[str, str], CrossShotScaleOutlier] = {}
        for v in chunk_verdicts:
            for o in v.outliers:
                dedup_outliers.setdefault((o.shot_id, o.drift_kind), o)
        outliers = list(dedup_outliers.values())
        min_score = round(min(v.score for v in chunk_verdicts), 4)
        consistent = (
            not skip_reason
            and all(v.consistent for v in chunk_verdicts)
            and not outliers
            and min_score >= hard_min
        )
        results.append(
            CrossShotGroupResult(
                kind=group.kind,
                key=group.key,
                label=group.label,
                shot_ids=[item.shot_id for item in group.shots],
                audited_shot_ids=audited_ids,
                audited_attempts={item.shot_id: item.attempt_number for item in group.shots},
                consistent=consistent,
                score=min_score,
                summary=" | ".join(dict.fromkeys(v.summary for v in chunk_verdicts if v.summary)),
                outliers=outliers,
                skipped_reason=skip_reason,
                contact_sheet_paths=sheet_paths,
            )
        )
        flagged_set.update(o.shot_id for o in outliers)

    report = CrossShotScaleAuditReport(
        groups=results,
        flagged_shot_ids=[s.id for s in manifest.shots if s.id in flagged_set],
    )
    if apply_qc_checks or attach_director_notes:
        apply_cross_shot_audit_report(
            manifest,
            report,
            hard_min=hard_min,
            apply_qc_checks=apply_qc_checks,
            attach_director_notes=attach_director_notes,
            target_shot_ids=target_shot_ids,
        )
    return report
