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
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import Field

from mvdirector.errors import (
    ComfyCancelledError,
    ImagesNotSupportedError,
    LLMError,
    LLMUnavailableError,
)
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
from mvdirector.qc.common import _format_vision_error_reason, is_transient_vision_error
from mvdirector.qc.vision import CrossShotScaleOutlier, CrossShotScaleVerdict, VisionJudge
from mvdirector.store import path_is_file

log = logging.getLogger(__name__)
_BANNER_H, _TILE_GAP, _MAX_TILES = 34, 6, 6
_RETRY_DELAYS = (1.5, 4.0)
_CHECK_NAME = "cross_shot_scale"
_NOTE_PREFIX = "Cross-shot scale drift:"
_MAX_NOTE_CHARS = 1200


@dataclass(frozen=True)
class ScaleAuditShot:
    shot_id: str
    attempt_number: int
    path: Path


@dataclass(frozen=True)
class ScaleAuditGroup:
    kind: Literal["setting", "prop"]
    key: str
    label: str
    scale_anchor: str
    shots: tuple[ScaleAuditShot, ...]


class CrossShotGroupResult(StrictModel):
    kind: Literal["setting", "prop"]
    key: str
    label: str
    shot_ids: list[str] = Field(default_factory=list)
    audited_shot_ids: list[str] = Field(default_factory=list)
    audited_attempts: dict[str, int] = Field(default_factory=dict)
    group_failure_shot_ids: list[str] = Field(default_factory=list)
    shot_scores: dict[str, float] = Field(default_factory=dict)
    consistent: bool = True
    score: float = Field(default=1.0, ge=0.0, le=1.0)
    summary: str = ""
    outliers: list[CrossShotScaleOutlier] = Field(default_factory=list)
    skipped_reason: str = ""
    contact_sheet_paths: list[str] = Field(default_factory=list)


class CrossShotScaleAuditReport(StrictModel):
    groups: list[CrossShotGroupResult] = Field(default_factory=list)
    flagged_shot_ids: list[str] = Field(default_factory=list)
    partial_scope: bool = False

    @property
    def passed(self) -> bool:
        return not self.flagged_shot_ids and all(
            g.consistent or (bool(g.skipped_reason) and not g.audited_shot_ids) for g in self.groups
        )

    @property
    def has_audited_groups(self) -> bool:
        return any(bool(g.audited_shot_ids) for g in self.groups)


@dataclass
class _ShotBucket:
    groups: list[CrossShotGroupResult] = field(default_factory=list)
    outliers: list[tuple[CrossShotGroupResult, CrossShotScaleOutlier]] = field(default_factory=list)
    group_fails: list[CrossShotGroupResult] = field(default_factory=list)
    unaudited: list[str] = field(default_factory=list)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().casefold()


def _select_still_attempt(shot: Shot, *, require_approved: bool) -> Attempt | None:
    if require_approved and not (
        shot.still.status is AssetStatus.PASSED or shot.still.is_reviewer_approved
    ):
        return None
    if shot.still.selected is not None and shot.still.selected.path:
        return shot.still.selected
    return next(
        (
            a
            for a in reversed(shot.still.attempts)
            if a.number > shot.still.superseded_through
            and a.path
            and a.error is None
            and (not require_approved or (a.qc is not None and a.qc.passed))
        ),
        None,
    )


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
    bible, root = manifest.visual_bible, project_root.resolve()
    s_filt = (
        {_norm(ms.name if (ms := bible.find_set(r)) else r) for r in settings if r and r.strip()}
        if settings is not None
        else None
    )
    p_filt = (
        {_norm(mp.id if (mp := bible.find_prop(r)) else r) for r in props if r and r.strip()}
        if props is not None
        else None
    )
    focus = set(focus_shot_ids) if focus_shot_ids is not None else None
    cohorts: dict[
        tuple[Literal["setting", "prop"], str], tuple[str, str, list[ScaleAuditShot]]
    ] = {}
    seen_shots: dict[tuple[str, str], set[str]] = {}

    for shot in manifest.shots:
        att = _select_still_attempt(shot, require_approved=require_approved)
        raw = att.path.strip() if (att and isinstance(att.path, str)) else ""
        if att is None or not raw or "\x00" in raw or Path(raw).is_absolute():
            continue
        try:
            path = (root / raw).resolve()
        except OSError:
            continue
        if not (path.is_relative_to(root) and path_is_file(path)):
            continue
        entry = ScaleAuditShot(shot.id, att.number, path)
        items: list[tuple[Literal["setting", "prop"], str, str, str, set[str] | None]] = []
        if raw_s := (shot.setting or "").strip():
            ms = bible.find_set(raw_s)
            lbl = ms.name.strip() if ms and ms.name.strip() else raw_s
            items.append(("setting", _norm(lbl), lbl, ms.description.strip() if ms else "", s_filt))
        for raw_p in shot.props:
            if cp := (raw_p or "").strip():
                mp = bible.find_prop(cp)
                pk = _norm(mp.id if mp else cp)
                items.append(
                    (
                        "prop",
                        pk,
                        (mp.name.strip() if mp else "") or pk,
                        mp.description.strip() if mp else "",
                        p_filt,
                    )
                )
        for kind, key, lbl, anchor, filt in items:
            if (
                key
                and (filt is None or key in filt)
                and shot.id not in (s := seen_shots.setdefault((kind, key), set()))
            ):
                s.add(shot.id)
                cohorts.setdefault((kind, key), (lbl, anchor[:240], []))[2].append(entry)

    ordered = sorted(cohorts.items(), key=lambda kv: 0 if kv[0][0] == "setting" else 1)
    return [
        ScaleAuditGroup(kind, key, lbl, anchor, tuple(xs))
        for (kind, key), (lbl, anchor, xs) in ordered
        if len(xs) >= 2 and (focus is None or any(x.shot_id in focus for x in xs))
    ]


def chunk_group_tiles(
    tiles: Sequence[ScaleAuditShot], *, max_tiles: int = _MAX_TILES
) -> list[list[ScaleAuditShot]]:
    """Split large cohorts into ``<= max_tiles`` sheets while pinning tile #0 as anchor."""
    if not tiles:
        return []
    cap = max(2, min(9, int(max_tiles))) if not isinstance(max_tiles, bool) else _MAX_TILES
    items = list(tiles)
    if len(items) <= cap:
        return [items]
    anchor, step = items[0], cap - 1
    return [[anchor, *items[i : i + step]] for i in range(1, len(items), step)]


def build_scale_contact_sheet(
    tiles: Sequence[ScaleAuditShot | tuple[str, Path]],
    *,
    tile_width: int | None = None,
    tile_height: int | None = None,
) -> np.ndarray:
    """Composite EXIF-normalized, aspect-preserving labeled tiles into an RGB contact sheet."""
    if not tiles:
        raise ValueError("Cannot build a contact sheet from an empty tile list.")
    loaded = []
    for t in tiles:
        sid, path = (t.shot_id, t.path) if isinstance(t, ScaleAuditShot) else t
        with Image.open(path) as opened:
            loaded.append((sid, ImageOps.exif_transpose(opened).convert("RGB")))
    n = len(loaded)
    if tile_width is not None or tile_height is not None:
        tw, th, cols = (
            max(128, min(1024, int(tile_width or 500))),
            max(72, min(1024, int(tile_height or 282))),
            (2 if n <= 4 else 3),
        )
    else:
        ratio = max(1, loaded[0][1].size[0]) / float(max(1, loaded[0][1].size[1]))
        tw, th, cols = (
            (500, 282, 2 if n <= 6 else 3)
            if ratio > 1.15
            else (
                (320, 468, 2 if n in (1, 2, 4) else 3)
                if ratio < 0.87
                else (320, 320, 2 if n <= 4 else 3)
            )
        )
    rows, cell_h, gap = int(math.ceil(n / float(cols))), th + _BANNER_H, _TILE_GAP
    canvas = Image.new(
        "RGB", (cols * tw + (cols + 1) * gap, rows * cell_h + (rows + 1) * gap), (18, 18, 22)
    )
    draw, max_w = ImageDraw.Draw(canvas), max(40, tw - 16)
    fonts: list[Any] = []
    for sz in (18, 14, 12):
        try:
            fonts.append(ImageFont.load_default(size=sz))
        except TypeError:
            fonts.append(ImageFont.load_default())
    for idx, (sid, rgb) in enumerate(loaded):
        r, c = divmod(idx, cols)
        ox, oy = gap + c * (tw + gap), gap + r * (cell_h + gap)
        draw.rectangle((ox, oy, ox + tw - 1, oy + _BANNER_H - 1), fill=(28, 30, 38))
        raw_lbl = f"TILE {idx + 1}: {sid}" + (" (ANCHOR)" if idx == 0 else "")
        font = next((f for f in fonts if draw.textlength(raw_lbl, font=f) <= max_w), fonts[-1])
        lbl = (
            raw_lbl
            if draw.textlength(raw_lbl, font=font) <= max_w
            else raw_lbl.replace(" (ANCHOR)", " [A]")
        )
        while len(lbl) > 6 and draw.textlength(lbl, font=font) > max_w:
            lbl = lbl[:-2] + "…"
        draw.text((ox + 8, oy + 7), lbl, fill=(248, 250, 252), font=font)
        canvas.paste(
            ImageOps.pad(rgb, (tw, th), method=Image.Resampling.LANCZOS, color=(12, 12, 16)),
            (ox, oy + _BANNER_H),
        )
    return np.ascontiguousarray(np.asarray(canvas, dtype=np.uint8))


def _set_check(att: Attempt, status: CheckStatus, detail: str, **kw: Any) -> None:
    if att.qc is None:
        att.qc = QCReport(passed=True, score=1.0, checks=[])
    chk = CheckResult(name=_CHECK_NAME, status=status, hard=False, weight=0.0, detail=detail, **kw)
    for i, existing in enumerate(att.qc.checks):
        if existing.name == _CHECK_NAME:
            att.qc.checks[i] = chk
            return
    att.qc.checks.append(chk)


def _clean_field(text: str) -> str:
    raw = "".join(c if (c >= " " and c != "\x7f") else " " for c in text)
    return " ".join(raw.replace(" | ", ", ").replace("|", ",").replace(";", ",").split())


def _keep_unaudited(detail: str, prefixes: set[str]) -> list[str]:
    return [
        s
        for r in detail.split("; ")
        if (s := r.strip()) and not any(s.startswith(f"{p} ") for p in prefixes)
    ]


def _update_note(shot: Shot, body: str | None, *, preserve: set[str] | None = None) -> bool:
    kept, prior = [], []
    for raw in (shot.still.director_note or "").strip().split(" | "):
        if not (part := raw.strip()):
            continue
        if part.startswith(_NOTE_PREFIX):
            if preserve is not None:
                prior.extend(_keep_unaudited(part.removeprefix(_NOTE_PREFIX).strip(), preserve))
        else:
            kept.append(part)
    if merged := list(dict.fromkeys([*prior, *([body] if body else [])])):
        kept.append(f"{_NOTE_PREFIX} {'; '.join(merged)[:_MAX_NOTE_CHARS]}")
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
    t_filt = set(target_shot_ids) if target_shot_ids is not None else None
    shots_by_id = {s.id: s for s in manifest.shots}
    buckets: dict[tuple[str, int | None], _ShotBucket] = {}

    for grp in report.groups:
        a_set, f_set = set(grp.audited_shot_ids), set(grp.group_failure_shot_ids)
        o_shots = {o.shot_id for o in grp.outliers}
        for sid in grp.shot_ids:
            if t_filt is not None and sid not in t_filt:
                continue
            b = buckets.setdefault((sid, grp.audited_attempts.get(sid)), _ShotBucket())
            if sid in a_set:
                b.groups.append(grp)
                b.outliers.extend((grp, o) for o in grp.outliers if o.shot_id == sid)
                if sid in f_set or (not grp.consistent and not grp.outliers and sid not in o_shots):
                    b.group_fails.append(grp)
            elif grp.skipped_reason and grp.audited_shot_ids:
                b.unaudited.append(f"{grp.kind} '{grp.label}': {grp.skipped_reason}")

    changed = False
    for (sid, att_num), b in buckets.items():
        shot = shots_by_id.get(sid)
        att = (
            next((a for a in shot.still.attempts if a.number == att_num), None)
            if (shot is not None and att_num is not None)
            else (shot.still.selected if shot else None)
        )
        if shot is None or att is None:
            continue
        prev = next((c for c in att.qc.checks if c.name == _CHECK_NAME), None) if att.qc else None
        active = _select_still_attempt(shot, require_approved=False)
        is_sel = active is not None and active.number == att.number

        if not b.groups:
            if (
                apply_qc_checks
                and b.unaudited
                and not (report.partial_scope and prev and prev.status is CheckStatus.FAILED)
            ):
                _set_check(
                    att,
                    CheckStatus.SKIPPED,
                    f"Unaudited due to partial failure ({'; '.join(b.unaudited)})",
                )
                changed = True
            continue

        prefixes = {f"{g.kind} '{g.label}'" for g in b.groups}
        prior_det = (
            _keep_unaudited(prev.detail, prefixes)
            if (report.partial_scope and prev and prev.status is CheckStatus.FAILED and prev.detail)
            else []
        )
        prior_score = prev.score if (prior_det and prev) else None
        prior_fix = (prev.fix_hint or "") if (prior_det and prev) else ""

        min_score = round(min(g.shot_scores.get(sid, g.score) for g in b.groups), 4)
        new_det = [
            f"{g.kind} '{g.label}' [{o.drift_kind}]: {_clean_field(o.reason) or 'scale drift'}"
            for g, o in b.outliers
        ] + [
            f"{g.kind} '{g.label}' [group_inconsistent]: "
            f"{_clean_field(g.summary) or f'score {g.score:.2f} < {hard_min}'}"
            for g in b.group_fails
        ]
        new_fix = [
            _clean_field(o.fix)
            or f"Match {g.kind} '{g.label}' scale to anchor shot {g.shot_ids[0]}."
            for g, o in b.outliers
            if o.fix or g.shot_ids
        ] + [
            f"Review {g.kind} '{g.label}' scale against shot {g.shot_ids[0]}."
            for g in b.group_fails
            if g.shot_ids
        ]
        all_det = list(dict.fromkeys([*prior_det, *new_det]))
        all_fix = list(dict.fromkeys([*([prior_fix] if prior_fix else []), *new_fix]))
        preserve = prefixes if report.partial_scope else None

        if all_det:
            eff = round(min(min_score, max(0.0, hard_min - 0.15)), 4)
            eff = round(min(eff, prior_score), 4) if prior_score is not None else eff
            m_score = round(min(min_score, eff), 4) if prior_score is not None else min_score
            if apply_qc_checks:
                _set_check(
                    att,
                    CheckStatus.FAILED,
                    "; ".join(all_det),
                    score=eff,
                    fix_hint="; ".join(all_fix),
                    metrics={
                        "cross_shot_score": m_score,
                        "cross_shot_outliers": float(len(b.outliers)),
                    },
                )
                changed = True
            entries = [
                f"{d} ({_clean_field(f)})" if f else d
                for d, f in zip(new_det, new_fix + [""] * len(new_det), strict=False)
            ]
            note_body: str | None = "; ".join(dict.fromkeys(entries)) or None
        else:
            if apply_qc_checks:
                lbls = ", ".join(dict.fromkeys(f"{g.kind} '{g.label}'" for g in b.groups))
                _set_check(
                    att,
                    CheckStatus.PASSED,
                    f"Consistent across {lbls}",
                    score=min_score,
                    metrics={"cross_shot_score": min_score, "cross_shot_outliers": 0.0},
                )
                changed = True
            note_body = None
        if attach_director_notes and is_sel:
            changed = _update_note(shot, note_body, preserve=preserve) or changed
    return changed


def _group_result(g: ScaleAuditGroup, **extra: Any) -> CrossShotGroupResult:
    return CrossShotGroupResult(
        kind=g.kind,
        key=g.key,
        label=g.label,
        shot_ids=[x.shot_id for x in g.shots],
        audited_attempts={x.shot_id: x.attempt_number for x in g.shots},
        **extra,
    )


def _skip_guard(judge: VisionJudge | None, cancel: threading.Event | None) -> str:
    if cancel is not None and cancel.is_set():
        return "cancelled"
    if judge is None:
        return "no vision judge configured"
    return f"vision judge disabled: {judge.disabled_reason}" if judge.disabled_reason else ""


def _judge_chunk(
    judge: VisionJudge,
    sheet: np.ndarray,
    group: ScaleAuditGroup,
    chunk_ids: list[str],
    *,
    max_attempts: int,
    cancel_event: threading.Event | None,
) -> tuple[CrossShotScaleVerdict | None, str]:
    for idx in range(max_attempts):
        if cancel_event is not None and cancel_event.is_set():
            return None, "cancelled"
        try:
            v = judge.judge_cross_shot_scale(
                sheet,
                group_kind=group.kind,
                group_label=group.label,
                shot_ids=chunk_ids,
                scale_anchor=group.scale_anchor,
            )
            return v, ""
        except ImagesNotSupportedError as exc:
            reason = f"the model does not accept images ({_format_vision_error_reason(str(exc))})"
            judge.disable(reason, unsupported_images=True)
            return None, reason
        except LLMError as exc:
            if is_transient_vision_error(exc) and idx + 1 < max_attempts:
                delay = _RETRY_DELAYS[min(idx, len(_RETRY_DELAYS) - 1)]
                if cancel_event is not None and cancel_event.wait(delay):
                    return None, "cancelled"
                if cancel_event is None:
                    time.sleep(delay)
                continue
            if isinstance(exc, LLMUnavailableError) and not is_transient_vision_error(exc):
                judge.record_unavailable(str(exc))
            return None, f"vision judge unavailable: {_format_vision_error_reason(str(exc))}"
    return None, "vision judge returned no verdict"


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
    skip_signatures: set[tuple[str, str, tuple[tuple[str, int], ...]]] | None = None,
) -> CrossShotScaleAuditReport:
    """Audit approved stills grouped by setting and recurring prop for cross-shot scale drift."""
    partial = settings is not None or props is not None or focus_shot_ids is not None
    focus = set(focus_shot_ids) if focus_shot_ids is not None else None
    groups = group_stills_for_scale_audit(
        manifest,
        project_root,
        settings=settings,
        props=props,
        focus_shot_ids=focus_shot_ids,
        require_approved=require_approved,
    )
    if not groups:
        return CrossShotScaleAuditReport(partial_scope=partial)

    root = project_root.resolve()
    save_dir: Path | None = None
    if save_sheets_dir is not None:
        cand = (
            save_sheets_dir.resolve()
            if save_sheets_dir.is_absolute()
            else (root / save_sheets_dir).resolve()
        )
        if not cand.is_relative_to(root):
            raise ValueError(f"save_sheets_dir {save_sheets_dir!r} escapes project root {root}.")
        cand.mkdir(parents=True, exist_ok=True)
        save_dir = cand

    results: list[CrossShotGroupResult] = []
    flagged: set[str] = set()
    max_attempts = max(1, 1 + max(0, int(transient_retries)))

    for group in groups:
        sig = (group.kind, group.key, tuple((x.shot_id, x.attempt_number) for x in group.shots))
        if skip_signatures is not None and sig in skip_signatures:
            continue
        if guard := _skip_guard(judge, cancel_event):
            results.append(_group_result(group, skipped_reason=guard))
            continue
        assert judge is not None

        chunks = chunk_group_tiles(group.shots)
        if focus is not None:
            chunks = [c for c in chunks if any(x.shot_id in focus for x in c)]
        sheets: list[str] = []
        verdicts: list[CrossShotScaleVerdict] = []
        audited_map: dict[str, None] = {}
        fail_map: dict[str, None] = {}
        shot_scores: dict[str, float] = {}
        skip_reason = ""
        for c_idx, chunk in enumerate(chunks, start=1):
            if skip_reason := _skip_guard(judge, cancel_event):
                break
            try:
                sheet = build_scale_contact_sheet(chunk)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                skip_reason = (
                    f"could not build contact sheet: {_format_vision_error_reason(str(exc))}"
                )
                break
            if save_dir is not None:
                pref = "".join(c if c.isalnum() or c in "-_" else "_" for c in group.key)[:36]
                digest = hashlib.sha256(f"{group.kind}:{group.key}".encode()).hexdigest()[:10]
                out_png = (
                    save_dir / f"scale_{group.kind}_{pref}_{digest}_{c_idx:02d}.png"
                ).resolve()
                if not out_png.is_relative_to(save_dir):
                    raise ValueError(f"Contact sheet path {out_png!r} escapes {save_dir!r}.")
                Image.fromarray(sheet).save(out_png, format="PNG")
                sheets.append(str(out_png.relative_to(root)))
            c_ids = [x.shot_id for x in chunk]
            verdict, skip_reason = _judge_chunk(
                judge, sheet, group, c_ids, max_attempts=max_attempts, cancel_event=cancel_event
            )
            if verdict is None:
                break
            verdicts.append(verdict)
            o_ids = {o.shot_id for o in verdict.outliers}
            c_bad = not verdict.consistent or verdict.score < hard_min or bool(o_ids)
            peer = max(verdict.score, min(1.0, hard_min + 0.20)) if o_ids else verdict.score
            for sid in c_ids:
                audited_map[sid] = None
                sv = verdict.score if (sid in o_ids or not o_ids) else peer
                shot_scores[sid] = round(min(shot_scores.get(sid, 1.0), sv), 4)
                if c_bad and not o_ids:
                    fail_map[sid] = None

        if skip_reason and not verdicts:
            results.append(
                _group_result(group, skipped_reason=skip_reason, contact_sheet_paths=sheets)
            )
            continue
        if skip_signatures is not None and not skip_reason:
            skip_signatures.add(sig)

        outliers = list(
            {(o.shot_id, o.drift_kind): o for v in verdicts for o in v.outliers}.values()
        )
        min_score = round(min(v.score for v in verdicts), 4)
        results.append(
            _group_result(
                group,
                audited_shot_ids=list(audited_map),
                group_failure_shot_ids=list(fail_map),
                shot_scores=shot_scores,
                consistent=all(v.consistent for v in verdicts)
                and not outliers
                and not fail_map
                and min_score >= hard_min,
                score=min_score,
                summary="; ".join(dict.fromkeys(v.summary for v in verdicts if v.summary)),
                outliers=outliers,
                skipped_reason=skip_reason,
                contact_sheet_paths=sheets,
            )
        )
        flagged.update(o.shot_id for o in outliers)

    report = CrossShotScaleAuditReport(
        groups=results,
        flagged_shot_ids=[s.id for s in manifest.shots if s.id in flagged],
        partial_scope=partial,
    )
    apply_cross_shot_audit_report(
        manifest,
        report,
        hard_min=hard_min,
        apply_qc_checks=apply_qc_checks,
        attach_director_notes=attach_director_notes,
        target_shot_ids=target_shot_ids,
    )
    return report


def run_post_stills_scale_audit(
    project: Any,
    manifest: Manifest,
    judge: VisionJudge,
    *,
    wave_shot_ids: Sequence[str],
    locked_shots: Sequence[str] | None,
    hold_project_lock: bool,
    persist_fn: Callable[[], Any],
    emit_warning: Callable[[str], None],
    audited_sigs: set[tuple[str, str, tuple[tuple[str, int], ...]]],
    cancel_event: threading.Event | None = None,
) -> None:
    """Advisory post-stills hook for ``api.generate``: audits wave cohorts before video spend."""
    if cancel_event is not None and cancel_event.is_set():
        return
    try:
        qc_cfg = project.config.qc
        scope = (
            wave_shot_ids
            if (locked_shots is not None or len(wave_shot_ids) < len(manifest.shots))
            else None
        )
        view = manifest
        if not hold_project_lock:
            try:
                disk: Manifest = project.load_manifest()
                live = {s.id: s for s in manifest.shots if s.id in set(wave_shot_ids)}
                disk.shots = [live.get(s.id, s) for s in disk.shots]
                view = disk
            except Exception:
                view = manifest
        report = run_cross_shot_scale_audit(
            view,
            project.root,
            judge,
            focus_shot_ids=scope,
            hard_min=qc_cfg.cross_shot_hard_min,
            transient_retries=qc_cfg.vision_transient_retries,
            cancel_event=cancel_event,
            skip_signatures=audited_sigs,
        )
        if report.has_audited_groups and apply_cross_shot_audit_report(
            manifest,
            report,
            hard_min=qc_cfg.cross_shot_hard_min,
            apply_qc_checks=True,
            target_shot_ids=scope,
        ):
            persist_fn()
        if report.flagged_shot_ids:
            ids = ", ".join(report.flagged_shot_ids)
            msg = f"Cross-shot scale flagged {len(report.flagged_shot_ids)} outlier(s): {ids}"
        elif not report.passed:
            msg = "Cross-shot scale flagged inconsistent cohort(s): " + ", ".join(
                f"{g.kind} '{g.label}'" for g in report.groups if not g.consistent
            )
        else:
            return
        log.warning("%s", msg)
        emit_warning(msg)
    except ComfyCancelledError:
        raise
    except Exception as exc:
        log.warning("Advisory cross-shot scale audit failed: %s", exc)
        emit_warning(f"Cross-shot scale audit skipped: {_format_vision_error_reason(str(exc))}")
