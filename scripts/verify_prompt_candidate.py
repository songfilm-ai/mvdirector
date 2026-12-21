# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Canary ship gate verifying prompt-pipeline candidates before PR review.

Runs deterministic static linting across the 15-song genre-balanced canary corpus
(requiring 0 errors and 0 new warnings) plus optional multi-seed rubric scoring
against stored per-genre baseline noise bands (failing if any genre bucket
regresses beyond its noise band on >=2 seeds, and passing only when the targeted
cluster improves by >2x baseline seed standard deviation).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mvdirector.bench.canary_corpus import (
    build_canary_corpus,
    build_compiler_regression_corpus,
)
from mvdirector.bench.prompt_snapshots import (
    EvalGateDecision,
    EvalGateThresholds,
    evaluate_canary_gate,
    load_gate_samples,
)
from mvdirector.models import AssetKind
from mvdirector.planning.compiled import compile_shot_for_qc, resolve_shot_staging
from mvdirector.planning.prompt_lint import (
    check_shot_invariants,
    lint_budget_clamps,
    lint_manifest_prompts,
    summarize_reports,
)

DEFAULT_NOISE_BANDS_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "mvdirector"
    / "bench"
    / "baselines"
    / "v2_0_noise_bands.json"
)
DEFAULT_COMPILER_BASELINE_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "mvdirector"
    / "bench"
    / "baselines"
    / "v2_3_compiler_baseline.json"
)


@dataclass
class CandidateVerificationResult:
    """Full canary verification scorecard attached to candidate PRs."""

    passed: bool
    static_lint_summary: dict[str, object]
    static_passed: bool
    reasons: list[str] = field(default_factory=list)
    vlm_gate: dict[str, Any] | None = None
    compiler_checks: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"## Prompt Candidate Verification Scorecard — **{status}**",
            "",
            "### 1. Static Canary + Regression Corpus Lint",
            f"- Manifests: `{self.static_lint_summary.get('manifests', 0)}`",
            f"- Shots: `{self.static_lint_summary.get('total_shots', 0)}`",
            f"- Errors: `{self.static_lint_summary.get('error_count', 0)}` (required `0`)",
            f"- Warnings: `{self.static_lint_summary.get('warning_count', 0)}`",
            f"- Still words mean/max: `{self.static_lint_summary.get('still_words_mean', 0)}` / "
            f"`{self.static_lint_summary.get('still_words_max', 0)}`",
            f"- Motion words mean/max: `{self.static_lint_summary.get('motion_words_mean', 0)}` / "
            f"`{self.static_lint_summary.get('motion_words_max', 0)}`",
        ]
        if self.compiler_checks:
            gov_drops = self.compiler_checks.get("governed_budget_drops", 0)
            tot_drops = self.compiler_checks.get("total_budget_drops", 0)
            mismatches = self.compiler_checks.get("staging_mismatches", 0)
            missing_reg = self.compiler_checks.get("missing_regression_spec_shots", 0)
            lines.extend(
                [
                    "",
                    "### 2. CompiledAttempt & Budget Checks",
                    f"- Governed budget drops: `{gov_drops}`",
                    f"- Total budget drops: `{tot_drops}`",
                    f"- Staging-vs-Compiled mismatches: `{mismatches}`",
                    f"- Missing regression ShotSpec count: `{missing_reg}`",
                ]
            )
        if self.vlm_gate is not None:
            lines.extend(
                [
                    "",
                    "### 3. Multi-Seed Rubric Ship Gate",
                    f"- Passed: `{self.vlm_gate.get('passed')}`",
                    f"- Mean score delta: `{self.vlm_gate.get('mean_score_delta', 0):+.4f}`",
                    f"- Target cluster lift: `{self.vlm_gate.get('target_cluster_lift')}` "
                    f"(required > `{self.vlm_gate.get('target_cluster_required_lift')}`)",
                    f"- Bucket regressions: `{len(self.vlm_gate.get('bucket_regressions') or {})}`",
                ]
            )
        if self.reasons:
            lines.extend(["", "### Blocking Reasons"])
            for reason in self.reasons:
                lines.append(f"- {reason}")
        return "\n".join(lines)


def load_noise_bands(path: Path) -> tuple[dict[str, float], float]:
    """Load per-genre baseline seed std-devs and sigma multiplier from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Noise bands JSON must be an object.")
    buckets_raw = raw.get("buckets", raw)
    if not isinstance(buckets_raw, dict):
        raise ValueError("Noise bands 'buckets' field must be an object.")
    buckets: dict[str, float] = {}
    for k, v in buckets_raw.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"Noise band for {k!r} must be a non-negative finite number.")
        val = float(v)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Noise band for {k!r} must be a non-negative finite number.")
        buckets[str(k)] = val
    raw_mult = raw.get("sigma_multiplier", 2.0)
    if isinstance(raw_mult, bool) or not isinstance(raw_mult, (int, float)):
        raise ValueError("sigma_multiplier must be a positive finite number.")
    multiplier = float(raw_mult)
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError("sigma_multiplier must be a positive finite number.")
    return buckets, multiplier


def verify_prompt_candidate(
    *,
    samples_path: Path | None = None,
    noise_bands_path: Path | None = None,
    target_cluster: str | None = None,
    min_seeds: int = 2,
    max_warnings: int = 0,
    include_typed_fields: bool = True,
    include_regression_corpus: bool = True,
) -> CandidateVerificationResult:
    """Execute static canary + regression corpus lint, compiler checks, and optional rubric gate."""
    canary_corpus = list(build_canary_corpus(include_typed_fields=include_typed_fields))
    regression_corpus = (
        list(build_compiler_regression_corpus()) if include_regression_corpus else []
    )
    corpus = [*canary_corpus, *regression_corpus]
    reports = [
        lint_manifest_prompts(manifest, include_bible=True, include_asset_prompts=True)
        for _, manifest in corpus
    ]
    summary = summarize_reports(reports)
    error_count = int(summary["error_count"])  # type: ignore[arg-type]
    warning_count = int(summary["warning_count"])  # type: ignore[arg-type]

    governed_budget_drops = 0
    total_budget_drops = 0
    staging_mismatches = 0
    invariant_errors = 0
    missing_regression_spec_shots = sum(
        1 for _, manifest in regression_corpus for shot in manifest.shots if shot.spec is None
    )
    for _, manifest in corpus:
        for shot in manifest.shots:
            staging = resolve_shot_staging(manifest, shot)
            for kind in (AssetKind.STILL, AssetKind.VIDEO):
                compiled = compile_shot_for_qc(manifest, shot, kind=kind)
                if (
                    compiled.framing != staging.framing
                    or compiled.is_rear != staging.is_rear
                    or compiled.is_silhouette != staging.is_silhouette
                    or compiled.is_hands_detail != staging.is_hands_detail
                    or compiled.somber_vocal_mood != staging.somber_vocal_mood
                ):
                    staging_mismatches += 1
                total_budget_drops += len(compiled.budget_drops)
                for code in compiled.budget_drops:
                    if "governed" in code:
                        governed_budget_drops += 1
                inv_issues = check_shot_invariants(manifest, shot, compiled)
                invariant_errors += sum(1 for item in inv_issues if item.severity == "error")
                # Also exercise lint_budget_clamps contract.
                _ = lint_budget_clamps(shot.id, ())

    compiler_checks: dict[str, Any] = {
        "governed_budget_drops": governed_budget_drops,
        "total_budget_drops": total_budget_drops,
        "staging_mismatches": staging_mismatches,
        "missing_regression_spec_shots": missing_regression_spec_shots,
        "invariant_errors": invariant_errors,
    }

    reasons: list[str] = []
    if error_count > 0:
        reasons.append(
            f"Static canary lint failed with {error_count} error(s): {summary['by_rule']}"
        )
    if warning_count > max_warnings:
        reasons.append(
            f"Static canary lint produced {warning_count} warning(s) "
            f"(budget <= {max_warnings}): {summary['by_rule']}"
        )
    if governed_budget_drops > 0:
        reasons.append(f"Priority prompt budget dropped {governed_budget_drops} governed clause(s)")
    if staging_mismatches > 0:
        reasons.append(
            f"Staging-vs-CompiledAttempt mismatch detected on {staging_mismatches} shot(s)"
        )
    if missing_regression_spec_shots > 0:
        reasons.append(
            f"Expected typed ShotSpec on all regression shots, found "
            f"{missing_regression_spec_shots} missing"
        )
    if invariant_errors > 0:
        reasons.append(f"check_shot_invariants failed with {invariant_errors} error(s)")
    static_passed = not reasons

    vlm_dict: dict[str, Any] | None = None
    vlm_passed = True
    if samples_path is not None:
        samples = load_gate_samples(samples_path)
        if noise_bands_path is not None and not noise_bands_path.is_file():
            # An explicitly requested baseline must exist; never silently drop noise bands.
            raise FileNotFoundError(f"Noise bands file not found: {noise_bands_path}")
        bands_file = noise_bands_path or (
            DEFAULT_NOISE_BANDS_PATH if DEFAULT_NOISE_BANDS_PATH.is_file() else None
        )
        noise_bands: dict[str, float] = {}
        sigma_mult = 2.0
        if bands_file is not None:
            noise_bands, sigma_mult = load_noise_bands(bands_file)
        thresholds = EvalGateThresholds(
            min_seeds_per_shot=max(1, int(min_seeds)),
            target_lift_sigma_multiplier=sigma_mult,
        )
        decision: EvalGateDecision = evaluate_canary_gate(
            samples,
            thresholds=thresholds,
            require_target_lift=True,
            baseline_seed_std_by_bucket=noise_bands,
            target_cluster=target_cluster,
        )
        vlm_dict = decision.to_dict()
        vlm_passed = decision.passed
        reasons.extend(decision.reasons)

    return CandidateVerificationResult(
        passed=static_passed and vlm_passed,
        static_lint_summary=summary,
        static_passed=static_passed,
        reasons=reasons,
        vlm_gate=vlm_dict,
        compiler_checks=compiler_checks,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples",
        type=Path,
        default=None,
        help="Optional paired multi-seed rubric samples JSON.",
    )
    parser.add_argument(
        "--noise-bands",
        type=Path,
        default=None,
        help="Optional per-genre baseline seed std-dev JSON (defaults to v2.0.0 baseline).",
    )
    parser.add_argument(
        "--target-cluster",
        type=str,
        default=None,
        help="Targeted cluster tag or genre bucket required to lift >2x baseline seed std-dev.",
    )
    parser.add_argument(
        "--min-seeds",
        type=int,
        default=2,
        help="Minimum seeds per shot required for rubric scoring (default: 2).",
    )
    parser.add_argument(
        "--max-warnings",
        type=int,
        default=0,
        help="Maximum static lint warnings permitted on the canary corpus (default: 0).",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON scorecard.")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown scorecard.")
    args = parser.parse_args(argv)
    if args.min_seeds < 1:
        print("verify_prompt_candidate: --min-seeds must be >= 1", file=sys.stderr)
        return 2
    if args.max_warnings < 0:
        print("verify_prompt_candidate: --max-warnings must be >= 0", file=sys.stderr)
        return 2

    try:
        result = verify_prompt_candidate(
            samples_path=args.samples,
            noise_bands_path=args.noise_bands,
            target_cluster=args.target_cluster,
            min_seeds=args.min_seeds,
            max_warnings=args.max_warnings,
        )
    except FileNotFoundError as exc:
        print(f"verify_prompt_candidate: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.to_markdown())
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
