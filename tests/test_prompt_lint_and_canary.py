# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit tests for Sprint 1 static prompt linter, canary corpus, snapshots, and eval gates."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from mvdirector.bench.canary_corpus import (
    CANARY_TRACKS,
    build_canary_corpus,
    build_canary_manifest,
    build_suno_canary_brief_specs,
    load_song_sheet_tracks,
)
from mvdirector.bench.prompt_lint import lint_shot_prompts
from mvdirector.bench.prompt_snapshots import (
    CorpusPromptSnapshot,
    EvalGateThresholds,
    SeedMetricSample,
    compare_snapshots,
    evaluate_canary_gate,
    snapshot_corpus,
)
from mvdirector.models import Framing, ShotType


def test_canary_corpus_balance_and_gothic_coverage() -> None:
    assert len(CANARY_TRACKS) == 15
    tuning = [t for t in CANARY_TRACKS if t.split == "tuning"]
    held_out = [t for t in CANARY_TRACKS if t.split == "held_out"]
    gothic = [t for t in CANARY_TRACKS if t.is_gothic]
    assert len(tuning) == 10
    assert len(held_out) == 5
    assert len(gothic) == 3
    assert sum(1 for t in gothic if t.split == "tuning") == 2
    assert sum(1 for t in gothic if t.split == "held_out") == 1
    assert len({t.genre_bucket for t in CANARY_TRACKS}) >= 10

    corpus = build_canary_corpus()
    assert len(corpus) == 15
    assert all(len(m.shots) == 6 for _, m in corpus)

    briefs = build_suno_canary_brief_specs()
    assert len(briefs) == 15
    assert all(b["idea"] for b in briefs)


def test_prompt_linter_catches_all_contradiction_and_hygiene_classes() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[0])
    shot = manifest.shots[0]  # exterior Boardwalk Pier

    bad_still = (
        "Wide shot close-up of a performer in medium_close framing with [PIN:k1] "
        "bright midday sunlight and midnight darkness beneath a chandelier. "
        "Diegetic environmental typography reading 'HELLO' with no text overlays. "
        "Section style override [verse]: extra text. Slow push-in-in. broken join."
    )
    bad_motion = (
        "Locked-off camera as camera orbits fast. Keep lips naturally closed while "
        "singing open-mouthed lyrics [BOOKEND:OPEN] with camera_move drift."
    )
    issues = lint_shot_prompts(manifest, shot, still_prompt=bad_still, motion_prompt=bad_motion)
    rules = {i.rule for i in issues}
    assert "contradictory_framing" in rules
    assert "raw_enum_leak" in rules
    assert "bracket_meta_tag_leak" in rules
    assert "contradictory_lighting" in rules
    assert "exterior_indoor_fixture_conflict" in rules
    assert "diegetic_text_clash" in rules
    assert "cross_section_rule_leak" in rules
    assert "broken_scrubber_grammar" in rules
    assert "contradictory_camera_motion" in rules
    assert "contradictory_mouth_state" in rules


def test_prompt_linter_clean_prompt_passes_without_false_positives() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[8])  # gothic waltz
    shot = manifest.shots[1]  # interior conservatory lipsync
    still = (
        "Medium close-up of Lead standing inside the vaulted conservatory. "
        "Warm beeswax taper highlights catch dark velvet textures and silver trim. "
        "Natural expressive face clearly visible."
    )
    motion = (
        "Lead sings expressively toward lens with subtle head movement and natural breath. "
        "Gentle slow push-in along the aisle."
    )
    issues = lint_shot_prompts(manifest, shot, still_prompt=still, motion_prompt=motion)
    assert issues == []


def test_prompt_linter_flags_lipsync_wide_framing() -> None:
    from mvdirector.models import update_shot_spec

    manifest = build_canary_manifest(CANARY_TRACKS[0])
    wide_lip = manifest.shots[1].model_copy(deep=True)
    wide_lip.type = ShotType.LIPSYNC
    update_shot_spec(wide_lip, framing=Framing.WIDE)
    issues = lint_shot_prompts(
        manifest,
        wide_lip,
        still_prompt="Performer standing on sunlit pier.",
        motion_prompt="Performer sings steadily.",
    )
    assert any(i.rule == "lipsync_framing_violation" for i in issues)


def test_noise_aware_canary_gate_requires_reproducible_lift_and_tolerates_noise() -> None:
    # 3 seeds per shot, target lift reproduced on all 3 seeds, single-seed dip on gothic ignored.
    samples: list[SeedMetricSample] = []
    for seed in (1, 2, 3):
        samples.append(
            SeedMetricSample(
                track_id="t1",
                shot_id="s1",
                genre_bucket="pop",
                split="tuning",
                seed=seed,
                baseline_score=0.70,
                candidate_score=0.76,
            )
        )
        # Gothic dips >0.03 on seed 1 ONLY (single-seed variance -> should NOT fail gate).
        gothic_cand = 0.72 if seed == 1 else 0.81
        samples.append(
            SeedMetricSample(
                track_id="t2",
                shot_id="s1",
                genre_bucket="gothic",
                split="held_out",
                seed=seed,
                baseline_score=0.77,
                candidate_score=gothic_cand,
            )
        )
    decision = evaluate_canary_gate(samples, thresholds=EvalGateThresholds(min_seeds_per_shot=3))
    assert decision.passed is True
    assert decision.bucket_regressions == {}
    assert decision.held_out_regression is False

    # Now make gothic regress >0.03 on 2 seeds -> gate MUST fail!
    regressed = [
        SeedMetricSample(
            track_id=s.track_id,
            shot_id=s.shot_id,
            genre_bucket=s.genre_bucket,
            split=s.split,
            seed=s.seed,
            baseline_score=s.baseline_score,
            candidate_score=(
                0.70 if s.genre_bucket == "gothic" and s.seed in (1, 2) else s.candidate_score
            ),
        )
        for s in samples
    ]
    bad_decision = evaluate_canary_gate(regressed)
    assert bad_decision.passed is False
    assert "gothic" in bad_decision.bucket_regressions
    assert bad_decision.held_out_regression is True


def test_frozen_v1_baseline_exists_and_compares_cleanly() -> None:
    baseline_path = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "mvdirector"
        / "bench"
        / "baselines"
        / "v1_prompt_baseline.json"
    )
    assert baseline_path.is_file()
    base = CorpusPromptSnapshot.load(baseline_path)
    assert len(base.tracks) == 15
    assert base.summary["gothic_tracks"] == 3
    assert base.summary["held_out_tracks"] == 5

    cand = snapshot_corpus(version="check")
    diff = compare_snapshots(base, cand)
    assert diff["total_compared_shots"] == 90


def test_load_song_sheet_tracks_parses_style_and_lyrics(tmp_path: Path) -> None:
    sheet = tmp_path / "songs.txt"
    sheet.write_text(
        "1. Solar Drift\n"
        "STYLE PROMPT · 124 BPM\n"
        "Upbeat synthpop, bright guitar, female vocal\n"
        "[Verse 1]\n"
        "Lights across the water\n"
        "2. Iron Vault\n"
        "STYLE PROMPT · 98 BPM\n"
        "Dark baroque industrial, cello, baritone vocal\n"
        "[Verse 1]\n"
        "Echoes in the stone\n",
        encoding="utf-8",
    )
    tracks = load_song_sheet_tracks(sheet)
    assert len(tracks) == 2
    assert tracks[0].title == "Solar Drift"
    assert tracks[0].bpm_label == "124 BPM"
    assert "bright guitar" in tracks[0].style_prompt
    assert "Lights across the water" in tracks[0].lyrics
    assert tracks[1].title == "Iron Vault"


def test_count_prompt_regexes_script_runs_cleanly() -> None:
    script = Path(__file__).resolve().parent.parent / "scripts" / "count_prompt_regexes.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"total"' in proc.stdout
