# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Deterministic prompt snapshots and noise-aware multi-seed canary ship gates."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mvdirector.bench.canary_corpus import CanaryTrackSpec, build_canary_corpus
from mvdirector.bench.prompt_lint import (
    MOTION_MAX_WORDS,
    STILL_MAX_WORDS,
    LintReport,
    lint_manifest_prompts,
    summarize_reports,
)
from mvdirector.models import Manifest, Shot
from mvdirector.store import atomic_write


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


@dataclass(frozen=True)
class ShotPromptSnapshot:
    """Captured still and motion prompts for one shot."""

    shot_id: str
    shot_type: str
    framing: str
    section: str
    still_prompt: str
    motion_prompt: str
    still_words: int
    motion_words: int
    still_sha: str
    motion_sha: str


@dataclass(frozen=True)
class TrackPromptSnapshot:
    """Captured prompts and static lint metrics for one canary track."""

    track_id: str
    title: str
    genre_bucket: str
    split: str
    is_gothic: bool
    shots: list[ShotPromptSnapshot]
    lint_summary: dict[str, object]


@dataclass(frozen=True)
class CorpusPromptSnapshot:
    """Frozen corpus-wide prompt snapshot for baseline vs. candidate comparison."""

    version: str
    tracks: list[TrackPromptSnapshot]
    summary: dict[str, object]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "summary": self.summary,
            "tracks": [
                {
                    "track_id": t.track_id,
                    "title": t.title,
                    "genre_bucket": t.genre_bucket,
                    "split": t.split,
                    "is_gothic": t.is_gothic,
                    "lint_summary": t.lint_summary,
                    "shots": [asdict(s) for s in t.shots],
                }
                for t in self.tracks
            ],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n")

    @classmethod
    def load(cls, path: Path) -> CorpusPromptSnapshot:
        raw = json.loads(path.read_text(encoding="utf-8"))
        tracks = [
            TrackPromptSnapshot(
                track_id=str(t["track_id"]),
                title=str(t["title"]),
                genre_bucket=str(t["genre_bucket"]),
                split=str(t["split"]),
                is_gothic=bool(t["is_gothic"]),
                lint_summary=dict(t["lint_summary"]),
                shots=[ShotPromptSnapshot(**s) for s in t["shots"]],
            )
            for t in raw["tracks"]
        ]
        return cls(
            version=str(raw["version"]),
            tracks=tracks,
            summary=dict(raw["summary"]),
        )


def snapshot_manifest(
    manifest: Manifest,
    *,
    track_id: str,
    genre_bucket: str = "general",
    split: str = "tuning",
    is_gothic: bool = False,
    compose_still: Callable[[Manifest, Shot], str] | None = None,
    compose_motion: Callable[[Manifest, Shot], str] | None = None,
    max_still_words: int = STILL_MAX_WORDS,
    max_motion_words: int = MOTION_MAX_WORDS,
) -> tuple[TrackPromptSnapshot, LintReport]:
    """Capture composed still/motion prompts and static lint findings for one manifest."""
    if compose_still is None or compose_motion is None:
        from mvdirector.planning import prompts as _prompts

        compose_still = compose_still or (lambda m, s: _prompts.compose_still_prompt(m, s))
        compose_motion = compose_motion or (lambda m, s: _prompts.compose_motion_prompt(m, s))

    composed: dict[str, tuple[str, str]] = {}
    shot_snaps: list[ShotPromptSnapshot] = []
    for shot in manifest.shots:
        still_p = compose_still(manifest, shot)
        motion_p = compose_motion(manifest, shot)
        composed[shot.id] = (still_p, motion_p)
        shot_snaps.append(
            ShotPromptSnapshot(
                shot_id=shot.id,
                shot_type=shot.type.value,
                framing=shot.framing.value,
                section=shot.section or "",
                still_prompt=still_p,
                motion_prompt=motion_p,
                still_words=_word_count(still_p),
                motion_words=_word_count(motion_p),
                still_sha=_sha256_short(still_p),
                motion_sha=_sha256_short(motion_p),
            )
        )

    report = lint_manifest_prompts(
        manifest,
        composed_by_shot=composed,
        max_still_words=max_still_words,
        max_motion_words=max_motion_words,
    )
    snap = TrackPromptSnapshot(
        track_id=track_id,
        title=manifest.title or track_id,
        genre_bucket=genre_bucket,
        split=split,
        is_gothic=is_gothic,
        shots=shot_snaps,
        lint_summary=report.to_dict(),
    )
    return snap, report


def snapshot_corpus(
    *,
    version: str,
    corpus: Sequence[tuple[CanaryTrackSpec, Manifest]] | None = None,
    compose_still: Callable[[Manifest, Shot], str] | None = None,
    compose_motion: Callable[[Manifest, Shot], str] | None = None,
    include_typed_fields: bool = False,
) -> CorpusPromptSnapshot:
    """Capture a complete deterministic prompt snapshot across the canary corpus."""
    items = (
        list(corpus)
        if corpus is not None
        else build_canary_corpus(include_typed_fields=include_typed_fields)
    )
    track_snaps: list[TrackPromptSnapshot] = []
    reports: list[LintReport] = []
    for spec, manifest in items:
        snap, report = snapshot_manifest(
            manifest,
            track_id=spec.track_id,
            genre_bucket=spec.genre_bucket,
            split=spec.split,
            is_gothic=spec.is_gothic,
            compose_still=compose_still,
            compose_motion=compose_motion,
        )
        track_snaps.append(snap)
        reports.append(report)

    summary = summarize_reports(reports)
    gothic_reports = [r for s, r in zip(track_snaps, reports) if s.is_gothic]
    held_out_reports = [r for s, r in zip(track_snaps, reports) if s.split == "held_out"]
    summary["gothic_tracks"] = len(gothic_reports)
    summary["gothic_errors"] = sum(r.error_count for r in gothic_reports)
    summary["held_out_tracks"] = len(held_out_reports)
    summary["held_out_errors"] = sum(r.error_count for r in held_out_reports)
    return CorpusPromptSnapshot(version=version, tracks=track_snaps, summary=summary)


def compare_snapshots(
    baseline: CorpusPromptSnapshot,
    candidate: CorpusPromptSnapshot,
) -> dict[str, Any]:
    """Compare a frozen baseline snapshot against a candidate prompt pipeline snapshot."""
    base_by_id = {t.track_id: t for t in baseline.tracks}
    cand_by_id = {t.track_id: t for t in candidate.tracks}
    changed_shots = 0
    total_compared = 0
    per_track: list[dict[str, Any]] = []

    for tid, cand in cand_by_id.items():
        base = base_by_id.get(tid)
        if base is None:
            continue
        base_shots = {s.shot_id: s for s in base.shots}
        track_changed = 0
        for cs in cand.shots:
            bs = base_shots.get(cs.shot_id)
            if bs is None:
                continue
            total_compared += 1
            if bs.still_sha != cs.still_sha or bs.motion_sha != cs.motion_sha:
                changed_shots += 1
                track_changed += 1
        per_track.append(
            {
                "track_id": tid,
                "genre_bucket": cand.genre_bucket,
                "split": cand.split,
                "is_gothic": cand.is_gothic,
                "changed_shots": track_changed,
                "baseline_errors": base.lint_summary.get("error_count", 0),
                "candidate_errors": cand.lint_summary.get("error_count", 0),
                "baseline_warnings": base.lint_summary.get("warning_count", 0),
                "candidate_warnings": cand.lint_summary.get("warning_count", 0),
                "baseline_still_words_mean": base.lint_summary.get("still_words_mean", 0.0),
                "candidate_still_words_mean": cand.lint_summary.get("still_words_mean", 0.0),
                "baseline_motion_words_mean": base.lint_summary.get("motion_words_mean", 0.0),
                "candidate_motion_words_mean": cand.lint_summary.get("motion_words_mean", 0.0),
            }
        )

    return {
        "baseline_version": baseline.version,
        "candidate_version": candidate.version,
        "total_compared_shots": total_compared,
        "changed_shots": changed_shots,
        "baseline_summary": baseline.summary,
        "candidate_summary": candidate.summary,
        "per_track": per_track,
    }


# --- Noise-aware multi-seed canary ship gate ----------------------------------


@dataclass(frozen=True)
class SeedMetricSample:
    """One paired baseline vs. candidate evaluation measurement for a (track, shot, seed)."""

    track_id: str
    shot_id: str
    genre_bucket: str
    split: str
    seed: int
    baseline_score: float
    candidate_score: float
    baseline_passed: bool = True
    candidate_passed: bool = True
    baseline_framing_err: float = 0.0
    candidate_framing_err: float = 0.0
    cluster_tag: str = ""


@dataclass(frozen=True)
class EvalGateThresholds:
    """Noise-aware multi-seed tolerances for canary ship gates."""

    min_seeds_per_shot: int = 3
    min_score_lift: float = 0.03
    min_relative_pass_lift: float = 0.05
    min_reproducible_seeds: int = 2
    max_bucket_score_drop: float = 0.03
    max_bucket_error_rate_rise: float = 0.04
    min_blind_ab_pairs: int = 30
    min_blind_ab_win_rate: float = 0.60
    target_lift_sigma_multiplier: float = 2.0


@dataclass
class EvalGateDecision:
    """Structured result of evaluating a candidate against noise-aware canary gates."""

    passed: bool
    reasons: list[str] = field(default_factory=list)
    mean_baseline_score: float = 0.0
    mean_candidate_score: float = 0.0
    mean_score_delta: float = 0.0
    seeds_with_target_lift: int = 0
    bucket_regressions: dict[str, dict[str, Any]] = field(default_factory=dict)
    held_out_regression: bool = False
    blind_ab_win_rate: float | None = None
    target_cluster_lift: float | None = None
    target_cluster_required_lift: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _noise_band(bands: Mapping[str, float], key: str, default: float) -> float:
    """Return a positive finite noise band for ``key``, else ``default`` (never fail open)."""
    raw = bands.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    value = float(raw)
    return value if math.isfinite(value) and value > 0.0 else default


def _baseline_seed_std(samples: Sequence[SeedMetricSample]) -> float:
    """Estimate seed-to-seed baseline score standard deviation across seeds."""
    per_seed: dict[int, list[float]] = defaultdict(list)
    for item in samples:
        per_seed[item.seed].append(item.baseline_score)
    seed_means = [sum(vals) / len(vals) for vals in per_seed.values() if vals]
    if len(seed_means) < 2:
        return 0.0
    mean = sum(seed_means) / len(seed_means)
    variance = sum((x - mean) ** 2 for x in seed_means) / (len(seed_means) - 1)
    return variance**0.5


def evaluate_canary_gate(
    samples: Sequence[SeedMetricSample],
    *,
    thresholds: EvalGateThresholds = EvalGateThresholds(),
    blind_ab_wins: int | None = None,
    blind_ab_total: int | None = None,
    require_target_lift: bool = True,
    baseline_seed_std_by_bucket: Mapping[str, float] | None = None,
    target_cluster: str | None = None,
) -> EvalGateDecision:
    """Evaluate paired multi-seed canary metrics with noise-aware tolerance bands.

    A genre bucket or held-out split fails only when regression exceeds its measured
    noise band (or ``max_bucket_score_drop`` / ``max_bucket_error_rate_rise``)
    reproduced across at least ``min_reproducible_seeds`` seeds. When ``target_cluster``
    is supplied, the targeted cluster's rubric lift must exceed
    ``target_lift_sigma_multiplier * baseline_seed_sigma`` (default ``2.0x``).
    """
    if not samples:
        return EvalGateDecision(passed=False, reasons=["No evaluation samples provided."])
    if not all(
        math.isfinite(value)
        for s in samples
        for value in (
            s.baseline_score,
            s.candidate_score,
            s.baseline_framing_err,
            s.candidate_framing_err,
        )
    ):
        # NaN/inf comparisons are always False, which would silently skip regression checks.
        return EvalGateDecision(
            passed=False, reasons=["Evaluation samples contain non-finite metric values."]
        )

    # Verify minimum seeds per shot.
    seeds_by_shot: dict[tuple[str, str], set[int]] = defaultdict(set)
    for s in samples:
        seeds_by_shot[(s.track_id, s.shot_id)].add(s.seed)

    reasons: list[str] = []
    under_seeded = [
        f"{tid}:{sid}({len(seeds)})"
        for (tid, sid), seeds in sorted(seeds_by_shot.items())
        if len(seeds) < thresholds.min_seeds_per_shot
    ]
    if under_seeded:
        reasons.append(
            f"Shots below min_seeds_per_shot={thresholds.min_seeds_per_shot}: "
            + ", ".join(under_seeded[:5])
        )

    mean_base = sum(s.baseline_score for s in samples) / len(samples)
    mean_cand = sum(s.candidate_score for s in samples) / len(samples)
    mean_delta = mean_cand - mean_base

    # Check per-seed lift reproducibility.
    by_seed: dict[int, list[SeedMetricSample]] = defaultdict(list)
    for s in samples:
        by_seed[s.seed].append(s)

    seeds_with_lift = 0
    for seed_samples in by_seed.values():
        s_base = sum(x.baseline_score for x in seed_samples) / len(seed_samples)
        s_cand = sum(x.candidate_score for x in seed_samples) / len(seed_samples)
        p_base = sum(1 for x in seed_samples if x.baseline_passed) / len(seed_samples)
        p_cand = sum(1 for x in seed_samples if x.candidate_passed) / len(seed_samples)
        rel_pass_lift = ((p_cand - p_base) / p_base) if p_base > 0 else (1.0 if p_cand > 0 else 0.0)
        if (
            s_cand - s_base
        ) >= thresholds.min_score_lift or rel_pass_lift >= thresholds.min_relative_pass_lift:
            seeds_with_lift += 1

    blind_rate: float | None = None
    blind_passes = False
    if blind_ab_wins is not None and blind_ab_total is not None and blind_ab_total > 0:
        blind_rate = blind_ab_wins / blind_ab_total
        blind_passes = (
            blind_ab_total >= thresholds.min_blind_ab_pairs
            and blind_rate >= thresholds.min_blind_ab_win_rate
        )

    if require_target_lift and not (
        seeds_with_lift >= thresholds.min_reproducible_seeds or blind_passes
    ):
        reasons.append(
            f"Target improvement not reproduced on >= {thresholds.min_reproducible_seeds} seeds "
            f"(lifted_seeds={seeds_with_lift}, mean_delta={mean_delta:+.4f}, "
            f"blind_ab={blind_rate if blind_rate is not None else 'n/a'})."
        )

    # Check genre-bucket and held-out split non-regression (reproduced on >=2 seeds).
    def _check_group(
        group_samples: Sequence[SeedMetricSample],
        *,
        max_drop_limit: float,
    ) -> tuple[bool, int, float, float]:
        per_seed: dict[int, list[SeedMetricSample]] = defaultdict(list)
        for item in group_samples:
            per_seed[item.seed].append(item)
        regressed_seeds = 0
        worst_drop = 0.0
        worst_err_rise = 0.0
        for seed_items in per_seed.values():
            drop = sum(x.baseline_score - x.candidate_score for x in seed_items) / len(seed_items)
            err_rise = sum(
                x.candidate_framing_err - x.baseline_framing_err for x in seed_items
            ) / len(seed_items)
            worst_drop = max(worst_drop, drop)
            worst_err_rise = max(worst_err_rise, err_rise)
            if drop > max_drop_limit or err_rise > thresholds.max_bucket_error_rate_rise:
                regressed_seeds += 1
        return (
            regressed_seeds >= thresholds.min_reproducible_seeds,
            regressed_seeds,
            round(worst_drop, 4),
            round(worst_err_rise, 4),
        )

    by_bucket: dict[str, list[SeedMetricSample]] = defaultdict(list)
    held_out_items: list[SeedMetricSample] = []
    for s in samples:
        by_bucket[s.genre_bucket].append(s)
        if s.split == "held_out":
            held_out_items.append(s)

    noise_bands = baseline_seed_std_by_bucket or {}
    bucket_regressions: dict[str, dict[str, Any]] = {}
    for bucket, items in sorted(by_bucket.items()):
        bucket_limit = _noise_band(noise_bands, bucket, thresholds.max_bucket_score_drop)
        failed, reg_seeds, worst_drop, worst_err = _check_group(items, max_drop_limit=bucket_limit)
        if failed:
            bucket_regressions[bucket] = {
                "regressed_seeds": reg_seeds,
                "worst_score_drop": worst_drop,
                "worst_error_rate_rise": worst_err,
                "noise_band": round(bucket_limit, 4),
            }
            reasons.append(
                f"Genre bucket {bucket!r} regressed on {reg_seeds} seeds "
                f"(drop={worst_drop:.3f} > band={bucket_limit:.3f}, err_rise={worst_err:.3f})."
            )

    held_out_regression = False
    if held_out_items:
        ho_limit = _noise_band(noise_bands, "held_out", thresholds.max_bucket_score_drop)
        ho_failed, ho_seeds, ho_drop, ho_err = _check_group(held_out_items, max_drop_limit=ho_limit)
        if ho_failed:
            held_out_regression = True
            reasons.append(
                f"Held-out split regressed on {ho_seeds} seeds "
                f"(drop={ho_drop:.3f}, err_rise={ho_err:.3f})."
            )

    target_cluster_lift: float | None = None
    target_cluster_required: float | None = None
    if target_cluster:
        targeted = [
            s
            for s in samples
            if s.cluster_tag == target_cluster
            or s.genre_bucket == target_cluster
            or s.track_id == target_cluster
        ]
        if not targeted:
            reasons.append(f"No evaluation samples matched target_cluster={target_cluster!r}.")
        else:
            lift = sum(s.candidate_score - s.baseline_score for s in targeted) / len(targeted)
            sigma = _noise_band(noise_bands, target_cluster, 0.0)
            if sigma <= 0.0:
                sigma = _baseline_seed_std(targeted)
            required = max(
                thresholds.target_lift_sigma_multiplier * sigma,
                thresholds.min_score_lift if sigma <= 0.0 else 0.0,
            )
            target_cluster_lift = round(lift, 4)
            target_cluster_required = round(required, 4)
            if lift <= required:
                reasons.append(
                    f"Targeted cluster {target_cluster!r} lift {lift:+.4f} did not exceed "
                    f"{thresholds.target_lift_sigma_multiplier:.1f}x baseline seed std-dev "
                    f"(required > {required:.4f}, sigma={sigma:.4f})."
                )

    return EvalGateDecision(
        passed=not reasons,
        reasons=reasons,
        mean_baseline_score=round(mean_base, 4),
        mean_candidate_score=round(mean_cand, 4),
        mean_score_delta=round(mean_delta, 4),
        seeds_with_target_lift=seeds_with_lift,
        bucket_regressions=bucket_regressions,
        held_out_regression=held_out_regression,
        blind_ab_win_rate=round(blind_rate, 4) if blind_rate is not None else None,
        target_cluster_lift=target_cluster_lift,
        target_cluster_required_lift=target_cluster_required,
    )


def load_gate_samples(path: Path) -> list[SeedMetricSample]:
    """Load paired evaluation metric samples from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    items: Sequence[Mapping[str, Any]] = raw["samples"] if isinstance(raw, dict) else raw
    return [SeedMetricSample(**dict(item)) for item in items]
