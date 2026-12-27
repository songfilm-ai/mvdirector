# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for genre/BPM lip-sync planning, word-boundary snapping, and LLM fail-fast."""

from __future__ import annotations

from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from mvdirector.audio.genre import blended_profile, profile_for
from mvdirector.config import ProjectConfig, VideoConfig
from mvdirector.errors import LLMQuotaError, LLMUnavailableError
from mvdirector.llm.base import ContentBlock, ReasoningEffort
from mvdirector.models import (
    AlignmentWarning,
    Analysis,
    AudioSlice,
    GenreInference,
    Manifest,
    Shot,
    ShotType,
    TimeSpan,
)
from mvdirector.planning.planner import (
    _direct_shots,
    _resolve_lipsync_budget,
    _thin_lipsync,
    build_manifest,
)
from mvdirector.planning.segmenter import cut_points, shift_cuts_off_words


def _shot(
    index: int,
    section: str,
    *,
    duration: float = 4.0,
    shot_type: ShotType = ShotType.LIPSYNC,
    intensity: float = 0.5,
    lyrics: str = "spoken line here",
) -> Shot:
    start = index * duration
    end = start + duration
    return Shot(
        id=f"s{index + 1:03d}",
        index=index,
        start=start,
        end=end,
        section=section,
        type=shot_type,
        intensity=intensity,
        lyrics=lyrics,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/s{index + 1:03d}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        num_frames=int(duration * 24) + 1,
    )


def _analysis_for(
    *,
    genre: str,
    tempo_bpm: float = 96.0,
    duration: float = 24.0,
    alignment_warnings: list[AlignmentWarning] | None = None,
) -> Analysis:
    beat_step = 60.0 / tempo_bpm
    beats = [round(i * beat_step, 4) for i in range(int(duration / beat_step) + 1)]
    bars = beats[::4]
    bar_intensity = [0.55 for _ in bars]
    return Analysis(
        duration=duration,
        tempo_bpm=tempo_bpm,
        beats=beats,
        bars=bars,
        bar_intensity=bar_intensity,
        vocal_windows=[TimeSpan(start=0.0, end=duration)],
        genre=GenreInference(genre=genre, source="inferred", confidence=0.85),  # type: ignore[arg-type]
        alignment_warnings=alignment_warnings or [],
    )


def test_genre_profiles_expose_lipsync_and_word_snap_policies_through_blending() -> None:
    hiphop = profile_for("hiphop")
    pop = profile_for("pop")
    ballad = profile_for("ballad")
    edm = profile_for("edm")

    assert hiphop.lipsync_verse_min_share == pytest.approx(0.45)
    assert hiphop.lipsync_max_share_floor == pytest.approx(0.60)
    assert hiphop.word_snap_max_beat_fraction == pytest.approx(0.20)

    assert pop.lipsync_verse_min_share == pytest.approx(0.30)
    assert pop.lipsync_max_share_floor is None
    assert pop.word_snap_max_beat_fraction == pytest.approx(0.12)

    assert ballad.lipsync_verse_min_share == pytest.approx(0.25)
    assert ballad.word_snap_max_beat_fraction == pytest.approx(0.20)

    assert edm.lipsync_verse_min_share == 0.0
    assert edm.lipsync_max_share_floor is None
    assert edm.word_snap_max_beat_fraction == 0.0

    # Blending drive must preserve genre-level lip-sync and word-snap policy.
    blended = blended_profile("hiphop", 0.9)
    assert blended.lipsync_verse_min_share == hiphop.lipsync_verse_min_share
    assert blended.lipsync_max_share_floor == hiphop.lipsync_max_share_floor
    assert blended.word_snap_max_beat_fraction == hiphop.word_snap_max_beat_fraction


def test_resolve_lipsync_budget_lifts_default_for_hiphop_and_respects_user_override() -> None:
    dense_verse_shots = [
        _shot(i, "verse" if i < 10 else "chorus", intensity=0.45 + 0.02 * i) for i in range(16)
    ]

    # Stock default (0.35) AND legacy pre-v2.7 default (0.45) lift to 0.60 for hiphop.
    cfg_default = ProjectConfig()
    max_share, verse_floor = _resolve_lipsync_budget(
        cfg_default,
        _analysis_for(genre="hiphop"),
        dense_verse_shots,
        allow_action_performance=True,
    )
    assert max_share == pytest.approx(0.60)
    assert verse_floor == pytest.approx(0.45)

    cfg_legacy = ProjectConfig()
    cfg_legacy.planning.max_lipsync_share = 0.45
    max_legacy_hiphop, _ = _resolve_lipsync_budget(
        cfg_legacy,
        _analysis_for(genre="hiphop"),
        dense_verse_shots,
        allow_action_performance=True,
    )
    assert max_legacy_hiphop == pytest.approx(0.60)
    max_legacy_ballad, _ = _resolve_lipsync_budget(
        cfg_legacy,
        _analysis_for(genre="ballad"),
        dense_verse_shots,
        allow_action_performance=True,
    )
    assert max_legacy_ballad == pytest.approx(0.45)

    # Explicit user override (e.g. 0.25 or 0.0) is never silently raised.
    cfg_explicit = ProjectConfig()
    cfg_explicit.planning.max_lipsync_share = 0.25
    max_explicit, _ = _resolve_lipsync_budget(
        cfg_explicit,
        _analysis_for(genre="hiphop"),
        dense_verse_shots,
        allow_action_performance=True,
    )
    assert max_explicit == pytest.approx(0.25)

    cfg_zero = ProjectConfig()
    cfg_zero.planning.max_lipsync_share = 0.0
    max_zero, floor_zero = _resolve_lipsync_budget(
        cfg_zero,
        _analysis_for(genre="hiphop"),
        dense_verse_shots,
        allow_action_performance=True,
    )
    assert (max_zero, floor_zero) == (0.0, 0.0)

    # Dense non-hook vocals on pop lift verse_min_share from 0.30 -> 0.35 without lifting max_share.
    max_pop, floor_pop = _resolve_lipsync_budget(
        cfg_default,
        _analysis_for(genre="pop"),
        dense_verse_shots,
        allow_action_performance=True,
    )
    assert max_pop == pytest.approx(0.35)
    assert floor_pop == pytest.approx(0.35)

    # Ballads stay at the 0.35 hybrid/narrative default (never auto-lifted to 0.60).
    max_ballad, _ = _resolve_lipsync_budget(
        cfg_default,
        _analysis_for(genre="ballad"),
        dense_verse_shots,
        allow_action_performance=True,
    )
    assert max_ballad == pytest.approx(0.35)

    # Negative boundary: EDM keeps 0.0 verse floor even when non-hook shots have vocals.
    max_edm, floor_edm = _resolve_lipsync_budget(
        cfg_default,
        _analysis_for(genre="edm"),
        dense_verse_shots,
        allow_action_performance=True,
    )
    assert max_edm == pytest.approx(0.35)
    assert floor_edm == 0.0


def test_thin_lipsync_preserves_every_verse_block_and_thins_empty_tails_first() -> None:
    # Three distinct verses (reusing the generic section name "verse") separated by choruses,
    # including an empty-lyric vocal-tail shot inside Chorus 1 and an instrumental Chorus 2.
    shots: list[Shot] = []
    idx = 0
    # Verse 1 (4 lyric shots, low intensity so naive global sorting would wipe them first)
    for k in range(4):
        shots.append(_shot(idx, "verse", intensity=0.20 + 0.01 * k, lyrics=f"verse one line {k}"))
        idx += 1
    # Chorus 1 (5 lyric shots + 1 empty-lyric vocal-tail shot)
    for k in range(5):
        shots.append(_shot(idx, "chorus", intensity=0.80 + 0.01 * k, lyrics=f"hook line {k}"))
        idx += 1
    shots.append(_shot(idx, "chorus", intensity=0.95, lyrics=""))
    empty_chorus_tail = shots[-1]
    idx += 1
    # Verse 2 (4 lyric shots)
    for k in range(4):
        shots.append(_shot(idx, "verse", intensity=0.30 + 0.01 * k, lyrics=f"verse two line {k}"))
        idx += 1
    # Instrumental Chorus 2 (BROLL — must still separate Verse 2 and Verse 3 blocks!)
    for _ in range(2):
        shots.append(_shot(idx, "chorus", shot_type=ShotType.BROLL, intensity=0.70, lyrics=""))
        idx += 1
    # Verse 3 (4 lyric shots)
    for k in range(4):
        shots.append(_shot(idx, "verse", intensity=0.40 + 0.01 * k, lyrics=f"verse three line {k}"))
        idx += 1

    _thin_lipsync(
        shots,
        max_share=0.60,
        allow_action_performance=True,
        verse_min_share=0.45,
    )

    # Empty-lyric chorus tail must be thinned ahead of lyric-bearing verse shots.
    assert empty_chorus_tail.type is not ShotType.LIPSYNC

    # Every contiguous verse block must keep at least ceil(4 * 0.45) == 2 lip-sync shots.
    v1_lipsync = sum(1 for s in shots[0:4] if s.type is ShotType.LIPSYNC)
    v2_lipsync = sum(1 for s in shots[10:14] if s.type is ShotType.LIPSYNC)
    v3_lipsync = sum(1 for s in shots[16:20] if s.type is ShotType.LIPSYNC)
    assert v1_lipsync >= 2
    assert v2_lipsync >= 2
    assert v3_lipsync >= 2

    # Overall lip-sync duration still stays within the 0.60 share ceiling.
    total_dur = sum(s.duration for s in shots)
    lipsync_dur = sum(s.duration for s in shots if s.type is ShotType.LIPSYNC)
    assert lipsync_dur / total_dur <= 0.60 + 1e-6

    # Long 5-shot chorus run was broken with an interior PERFORMANCE shot (no 4+ run left).
    c1_types = [s.type for s in shots[4:9]]
    assert ShotType.PERFORMANCE in c1_types


def test_thin_lipsync_hook_run_break_counts_toward_budget_without_double_thinning() -> None:
    # 12 shots: 6 verse + 6 chorus. Breaking the 6-shot chorus run converts 1 chorus shot
    # to PERFORMANCE; that reduction counts toward the 0.50 cap so verses don't lose an extra shot.
    shots = [_shot(i, "verse", intensity=0.35, lyrics=f"v{i}") for i in range(6)] + [
        _shot(6 + i, "chorus", intensity=0.85, lyrics=f"c{i}") for i in range(6)
    ]
    _thin_lipsync(shots, max_share=0.50, allow_action_performance=True, verse_min_share=0.25)

    lipsync_count = sum(1 for s in shots if s.type is ShotType.LIPSYNC)
    # Exactly 6/12 (0.50) kept on camera rather than double-thinned to 5/12.
    assert lipsync_count == 6
    assert any(s.type is ShotType.PERFORMANCE for s in shots[6:12])


@pytest.mark.parametrize("genre", ["hiphop", "ballad", "pop"])
def test_shift_cuts_off_words_nudges_split_words_for_lyric_driven_genres(genre: str) -> None:
    analysis = _analysis_for(
        genre=genre,
        tempo_bpm=90.0,  # beat = 0.667s; 0.12*beat = 80ms, 0.20*beat = 133ms -> capped at 120ms
        duration=16.0,
        alignment_warnings=[
            AlignmentWarning(
                kind="boundary_word_cut",
                start=7.94,
                end=8.24,
                detail="cut splits word",
            )
        ],
    )
    video = VideoConfig(min_clip_seconds=3.0, max_clip_seconds=6.0)
    points = [0.0, 4.0, 8.0, 12.0, 16.0]

    shifted = shift_cuts_off_words(points, analysis, video)
    # Closer edge is 7.94 (60 ms shift <= 80 ms pop / 120 ms hiphop & ballad).
    assert shifted[2] == pytest.approx(7.94, abs=1e-3)
    # Unrelated cuts stay untouched.
    assert shifted[1] == 4.0
    assert shifted[3] == 12.0


@pytest.mark.parametrize("genre", ["edm", "rock", "dance_pop"])
def test_shift_cuts_off_words_leaves_drum_driven_genres_quantized(genre: str) -> None:
    analysis = _analysis_for(
        genre=genre,
        tempo_bpm=128.0,
        duration=16.0,
        alignment_warnings=[
            AlignmentWarning(
                kind="boundary_word_cut",
                start=7.95,
                end=8.20,
                detail="cut splits word",
            )
        ],
    )
    video = VideoConfig(min_clip_seconds=3.0, max_clip_seconds=6.0)
    points = [0.0, 4.0, 8.0, 12.0, 16.0]

    assert shift_cuts_off_words(points, analysis, video) == points


def test_shift_cuts_off_words_respects_bpm_window_locks_protected_and_clip_bounds() -> None:
    video = VideoConfig(min_clip_seconds=3.0, max_clip_seconds=6.0)
    points = [0.0, 4.0, 8.0, 12.0, 16.0]

    # At 180 BPM, hiphop max_shift = min(0.12, (60/180)*0.20) = 0.0667s -> 90ms shift rejected.
    fast_analysis = _analysis_for(
        genre="hiphop",
        tempo_bpm=180.0,
        duration=16.0,
        alignment_warnings=[
            AlignmentWarning(
                kind="boundary_word_cut",
                start=7.91,
                end=8.25,
                detail="cut splits word",
            )
        ],
    )
    assert shift_cuts_off_words(points, fast_analysis, video) == points

    # At 90 BPM, 90ms shift is allowed unless the boundary is protected or locked.
    slow_analysis = _analysis_for(
        genre="hiphop",
        tempo_bpm=90.0,
        duration=16.0,
        alignment_warnings=fast_analysis.alignment_warnings,
    )
    assert shift_cuts_off_words(points, slow_analysis, video)[2] == pytest.approx(7.91, abs=1e-3)
    assert shift_cuts_off_words(points, slow_analysis, video, protected={8.0}) == points
    assert (
        shift_cuts_off_words(
            points,
            slow_analysis,
            video,
            locks=[TimeSpan(start=7.80, end=8.10)],
        )
        == points
    )

    # Must not violate min_clip_seconds on the left clip.
    tight_points = [0.0, 4.95, 8.0, 12.0, 16.0]
    assert shift_cuts_off_words(tight_points, slow_analysis, video) == tight_points

    # Must not shift onto the interior of a neighboring word span.
    neighbor_words = [
        TimeSpan(start=7.70, end=7.96),
        TimeSpan(start=7.91, end=8.10),
    ]
    assert shift_cuts_off_words(points, slow_analysis, video, word_spans=neighbor_words)[
        2
    ] == pytest.approx(8.10, abs=1e-3)


def test_cut_points_applies_word_snap_when_alignment_warnings_exist() -> None:
    analysis = _analysis_for(
        genre="hiphop",
        tempo_bpm=90.0,
        duration=16.0,
    )
    video = VideoConfig(min_clip_seconds=3.0, max_clip_seconds=6.0)
    base_cuts = cut_points(analysis, video)
    assert len(base_cuts) >= 3
    interior = base_cuts[1]

    analysis_with_warning = analysis.model_copy(
        update={
            "alignment_warnings": [
                AlignmentWarning(
                    kind="boundary_word_cut",
                    start=round(interior - 0.05, 3),
                    end=round(interior + 0.25, 3),
                    detail="cut splits word",
                )
            ]
        }
    )
    snapped_cuts = cut_points(analysis_with_warning, video)
    assert snapped_cuts[1] == pytest.approx(round(interior - 0.05, 3), abs=1e-3)


def test_direct_shots_fails_fast_when_mid_plan_llm_unavailability_degrades_over_quarter() -> None:
    _T = TypeVar("_T", bound=BaseModel)

    class _FailAfterFirstBatchLLM:
        def __init__(self, fail_after: int) -> None:
            self.calls = 0
            self.fail_after = fail_after

        def complete_json(
            self,
            *,
            system: str,
            content: list[ContentBlock],
            schema: type[_T],
            cache_system: bool = False,
            max_tokens: int | None = None,
            reasoning_effort: ReasoningEffort | None = None,
        ) -> _T:
            del system, content, cache_system, max_tokens, reasoning_effort
            self.calls += 1
            if self.calls > self.fail_after:
                raise LLMQuotaError("Provider quota limit reached mid-plan")
            reply: Any = schema.model_validate({"shots": []})
            return reply

    config = ProjectConfig()
    config.llm.shots_per_request = 2
    analysis = _analysis_for(genre="hiphop", duration=32.0)

    # 8 shots, batch size 2 -> fails on batch 2 -> 6/8 (75%) degraded -> raises LLMUnavailableError.
    manifest_fail = Manifest(
        title="Test Track",
        duration=32.0,
        fps=24,
        shots=[_shot(i, "verse", lyrics=f"line {i}") for i in range(8)],
    )
    with pytest.raises(LLMUnavailableError, match="6/8 shots"):
        _direct_shots(
            manifest_fail,
            config,
            _FailAfterFirstBatchLLM(fail_after=1),
            analysis=analysis,
            style_text="cinematic",
        )

    # Small tail failure (2/8 == 25%, not > 25%) still completes cleanly.
    manifest_tail = Manifest(
        title="Test Track",
        duration=32.0,
        fps=24,
        shots=[_shot(i, "verse", lyrics=f"line {i}") for i in range(8)],
    )
    _direct_shots(
        manifest_tail,
        config,
        _FailAfterFirstBatchLLM(fail_after=3),
        analysis=analysis,
        style_text="cinematic",
    )
    assert all(s.still_prompt for s in manifest_tail.shots)

    # Intentional offline mode (llm=None) never triggers the unavailability abort.
    manifest_offline = build_manifest(config, analysis, "line 1\nline 2", "cinematic", llm=None)
    assert len(manifest_offline.shots) > 0


# --------------------------------------------------------------------------- Tier 1 tests


def test_tuning_aligns_with_genre_and_preserves_scored_mode_on_hiphop() -> None:
    from mvdirector import tuning as tuning_mod

    hiphop_analysis = _analysis_for(genre="hiphop", tempo_bpm=92.0, duration=32.0)
    profile = tuning_mod.profile_track(analysis=hiphop_analysis)
    assert profile.rap_or_fast_vocal is True

    # Legacy bars mode still moves to phrases and lifts max_lipsync_share to 0.60 (not 0.35).
    cfg_bars = ProjectConfig()
    tuned_bars, _ = tuning_mod.tune_config_for_planning(cfg_bars, hiphop_analysis)
    assert tuned_bars.video.cut_mode == "phrases"
    assert tuned_bars.planning.max_lipsync_share == pytest.approx(0.60)

    # Scored mode is NOT downgraded to phrases on rap/hiphop because word snapping handles it.
    cfg_scored = ProjectConfig()
    cfg_scored.video.cut_mode = "scored"
    tuned_scored, _ = tuning_mod.tune_config_for_planning(cfg_scored, hiphop_analysis)
    assert tuned_scored.video.cut_mode == "scored"
    assert tuned_scored.planning.max_lipsync_share == pytest.approx(0.60)

    # Explicit custom max_lipsync_share is preserved unless force=True.
    cfg_custom = ProjectConfig()
    cfg_custom.planning.max_lipsync_share = 0.25
    tuned_custom, _ = tuning_mod.tune_config_for_planning(cfg_custom, hiphop_analysis)
    assert tuned_custom.planning.max_lipsync_share == pytest.approx(0.25)

    # EDM genre marks drop_or_chop_heavy and caps max_lipsync_share at 0.35.
    edm_analysis = _analysis_for(genre="edm", tempo_bpm=128.0, duration=32.0)
    edm_profile = tuning_mod.profile_track(analysis=edm_analysis)
    assert edm_profile.drop_or_chop_heavy is True
    tuned_edm, _ = tuning_mod.tune_config_for_planning(ProjectConfig(), edm_analysis)
    assert tuned_edm.planning.max_lipsync_share == pytest.approx(0.35)


def test_shot_syllable_rate_and_per_shot_vocal_density_thinning_priority() -> None:
    from mvdirector import tuning as tuning_mod

    assert tuning_mod.shot_syllable_rate("", 4.0) == 0.0
    assert tuning_mod.shot_syllable_rate("hello world", 0.0) == 0.0
    assert tuning_mod.shot_syllable_rate("hello world", float("nan")) == 0.0
    dense_text = "running through the static every millisecond spitting rhythm automatic tonight"
    assert tuning_mod.shot_syllable_rate(dense_text, 4.0) >= 4.0
    assert tuning_mod.shot_syllable_rate("夜空を走る光のように", 2.0) >= 4.0

    # Dense verse shot (lower intensity) stays on camera over sparse shot (higher intensity).
    sparse_loud = _shot(0, "verse", duration=4.0, intensity=0.65, lyrics="oh yeah")
    dense_quiet = _shot(1, "verse", duration=4.0, intensity=0.35, lyrics=dense_text)
    chorus_a = _shot(2, "chorus", duration=4.0, intensity=0.85, lyrics="hook line one")
    chorus_b = _shot(3, "chorus", duration=4.0, intensity=0.90, lyrics="hook line two")
    shots = [sparse_loud, dense_quiet, chorus_a, chorus_b]

    _thin_lipsync(shots, max_share=0.75, allow_action_performance=False, verse_min_share=0.0)
    assert sparse_loud.type is not ShotType.LIPSYNC
    assert dense_quiet.type is ShotType.LIPSYNC


def test_adaptive_lipsync_params_prevents_blur_cycle_slip_and_onbeat_decoy_collisions() -> None:
    import numpy as np

    from mvdirector.qc import lipsync

    # Fast rap (>= 4.5 syl/s) at 120 BPM (beat=0.5s):
    # - smooth_width drops to 1
    # - max_lag_seconds caps below half a syllable period (~0.10s at 5.0 syl/s)
    # - on-beat shifts (1.0, 1.5, 2.0) are nudged off-beat!
    max_lag, smooth_w, shifts = lipsync.adaptive_lipsync_params(
        0.25, tempo_bpm=120.0, syllables_per_second=5.0, base_decoy_shifts=(1.0, 1.5, 2.0)
    )
    assert smooth_w == 1
    assert max_lag == pytest.approx(0.10, abs=1e-3)
    beat_s = 60.0 / 120.0
    assert len(shifts) == 3
    for s in shifts:
        frac = abs((s / beat_s) - round(s / beat_s))
        assert frac >= 0.18, f"shift {s}s still landed near a beat multiple at 120 BPM"

    # Moderate-fast vocal (3.5 syl/s) uses width=2; slow ballad (1.5 syl/s) uses 3 + uncapped.
    _, w_mid, _ = lipsync.adaptive_lipsync_params(0.25, syllables_per_second=3.5)
    lag_slow, w_slow, shifts_slow = lipsync.adaptive_lipsync_params(
        0.25, tempo_bpm=None, syllables_per_second=1.5, base_decoy_shifts=(1.0, 2.0)
    )
    assert w_mid == 2
    assert w_slow == 3
    assert lag_slow == pytest.approx(0.25)
    assert shifts_slow == (1.0, 2.0)

    # Rapid alternating mouth/envelope signal preserves higher correlation with smooth_width=1.
    rapid = np.tile([0.0, 1.0], 24).astype(np.float64)
    r_sharp = lipsync.measure_sync(rapid, rapid, max_lag_frames=2, smooth_width=1)
    r_blurred = lipsync.measure_sync(rapid, rapid, max_lag_frames=2, smooth_width=3)
    assert r_sharp.correlation > 0.99
    assert r_sharp.correlation >= r_blurred.correlation


def test_beat_motion_sync_scales_lag_window_with_tempo_bpm() -> None:
    import numpy as np

    from mvdirector.qc.continuity import measure_beat_motion_sync

    fps = 24.0
    bpm = 160.0  # beat = 0.375s -> default lag window capped to 0.45 * 0.375 = 0.16875s
    beat_s = 60.0 / bpm
    beats = [round(i * beat_s, 4) for i in range(1, 10)]
    frames = [np.full((32, 32, 3), 200 if (i % 9 == 0) else 40, dtype=np.uint8) for i in range(96)]
    rep = measure_beat_motion_sync(frames, fps, beats, tempo_bpm=bpm, permutations=10, seed=0)
    assert abs(rep.best_lag_seconds) <= 0.45 * beat_s + (1.0 / fps)

    # Non-finite/zero tempo falls back safely without raising.
    rep_bad = measure_beat_motion_sync(
        frames, fps, beats, tempo_bpm=float("nan"), permutations=5, seed=0
    )
    assert rep_bad.correlation >= 0.0


# --------------------------------------------------------------------------- Tier 2 tests


def test_auto_transition_seconds_and_intercut_plans_adapt_to_bpm_genre_and_lyrics(
    tmp_path: Any,
) -> None:
    from mvdirector.assemble import ClipPlan, intercut_plans
    from mvdirector.planning.scored_cutter import auto_transition_seconds

    video = VideoConfig(transition_seconds=0.0)
    # Explicit user transition_seconds always wins.
    explicit_video = VideoConfig(transition_seconds=0.42)
    assert (
        auto_transition_seconds(explicit_video, transition="flash", tempo_bpm=150.0, genre="edm")
        == 0.42
    )

    # Without tempo, preserves legacy 0.33s default.
    assert auto_transition_seconds(video) == pytest.approx(0.33)

    # Fast EDM flash is crisp (~0.12s); slow ballad blend is lyrical (~0.90s > pop blend).
    edm_flash = auto_transition_seconds(video, transition="flash", tempo_bpm=150.0, genre="edm")
    ballad_blend = auto_transition_seconds(
        video, transition="blend", tempo_bpm=68.0, genre="ballad"
    )
    pop_blend = auto_transition_seconds(video, transition="blend", tempo_bpm=120.0, genre="pop")
    whip = auto_transition_seconds(video, transition="whip", tempo_bpm=120.0, genre="rock")
    assert 0.10 <= edm_flash <= 0.15
    assert ballad_blend > pop_blend
    assert 0.15 <= whip <= 0.35

    # Intercut gating: ballad raises floor to 0.90; hiphop skips dense-lyric shots (>= 3.5 syl/s).
    clip_a = tmp_path / "a.mp4"
    clip_b = tmp_path / "b.mp4"
    clip_a.write_bytes(b"a")
    clip_b.write_bytes(b"b")
    dense_line = "running through the static every millisecond spitting rhythm automatic tonight"
    shots_ballad = [
        _shot(0, "chorus", duration=4.0, shot_type=ShotType.PERFORMANCE, intensity=0.78),
        _shot(1, "chorus", duration=4.0, shot_type=ShotType.PERFORMANCE, intensity=0.78),
    ]
    plans_ballad = [
        ClipPlan("s001", 96, clip_a, True, 0.0),
        ClipPlan("s002", 96, clip_b, True, 0.0),
    ]
    manifest_ballad = Manifest(title="B", duration=8.0, fps=24, shots=shots_ballad)
    ballad_analysis = _analysis_for(genre="ballad", tempo_bpm=72.0, duration=8.0)
    assert intercut_plans(plans_ballad, manifest_ballad, ballad_analysis) == plans_ballad

    shots_hiphop_dense = [
        _shot(
            0,
            "verse",
            duration=4.0,
            shot_type=ShotType.PERFORMANCE,
            intensity=0.85,
            lyrics=dense_line,
        ),
        _shot(
            1,
            "verse",
            duration=4.0,
            shot_type=ShotType.PERFORMANCE,
            intensity=0.85,
            lyrics=dense_line,
        ),
    ]
    manifest_hh = Manifest(title="H", duration=8.0, fps=24, shots=shots_hiphop_dense)
    hh_analysis = _analysis_for(genre="hiphop", tempo_bpm=96.0, duration=8.0)
    assert intercut_plans(plans_ballad, manifest_hh, hh_analysis) == plans_ballad


def test_alignment_qa_thresholds_calibrate_for_genre_and_vocal_density() -> None:
    from mvdirector.audio.alignment_qa import alignment_thresholds_for

    hh_v, hh_c = alignment_thresholds_for(genre="hiphop")
    fast_v, fast_c = alignment_thresholds_for(genre="pop", syllables_per_second=5.2)
    bal_v, bal_c = alignment_thresholds_for(genre="ballad")
    rock_v, rock_c = alignment_thresholds_for(genre="rock")
    pop_v, pop_c = alignment_thresholds_for(genre="pop", syllables_per_second=2.5)

    assert (hh_v, hh_c) == (0.09, 0.82)
    assert (fast_v, fast_c) == (0.09, 0.82)
    assert bal_v > pop_v > rock_v > hh_v
    assert bal_c < pop_c < rock_c < hh_c


def test_planner_pace_asl_scale_progression_and_director_prompt_use_genre_and_density() -> None:
    from mvdirector.models import Framing
    from mvdirector.planning.planner import (
        _ask_for_batch,
        _default_asl_for_section,
        _default_scale_progression,
        pace_label,
    )

    # Backward-compatible 1-arg pace_label plus genre/BPM refinement.
    assert [pace_label(v) for v in (0.1, 0.5, 0.9)] == ["calm", "moderate", "high"]
    assert pace_label(0.85, tempo_bpm=70.0, genre="ballad") == "sweeping"
    assert pace_label(0.85, tempo_bpm=140.0, genre="edm") == "kinetic"

    # Ballad holds longer ASL than rock/dance_pop at the same BPM and honors floor_seconds=2.5;
    # dense rap enforces >= 2.2s floor even on fast choruses.
    assert _default_asl_for_section(
        "chorus", 120.0, 0.7, genre="ballad"
    ) > _default_asl_for_section("chorus", 120.0, 0.7, genre="dance_pop")
    assert _default_asl_for_section("verse", 120.0, 0.4, genre="ballad") > _default_asl_for_section(
        "verse", 120.0, 0.4, genre="rock"
    )
    assert _default_asl_for_section("chorus", 160.0, 0.9, genre="ballad") >= 2.5
    assert (
        _default_asl_for_section("chorus", 160.0, 0.9, genre="hiphop", syllables_per_second=5.0)
        >= 2.2
    )

    # Scale progression adapts to hiphop/fast-vocal and EDM drops.
    assert _default_scale_progression("verse", genre="hiphop")[0] is Framing.MEDIUM
    assert _default_scale_progression("chorus", genre="edm") == [
        Framing.WIDE,
        Framing.MEDIUM,
        Framing.WIDE,
        Framing.MEDIUM_CLOSE,
    ]

    # Director batch prompt surfaces vocal_density and rapid delivery guidance for fast lipsync.
    _T = TypeVar("_T", bound=BaseModel)
    captured_prompts: list[str] = []

    class _CaptureLLM:
        def complete_json(
            self,
            *,
            system: str,
            content: list[ContentBlock],
            schema: type[_T],
            cache_system: bool = False,
            max_tokens: int | None = None,
            reasoning_effort: ReasoningEffort | None = None,
        ) -> _T:
            del system, cache_system, max_tokens, reasoning_effort
            captured_prompts.append(
                "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
            )
            reply: Any = schema.model_validate({"shots": []})
            return reply

    dense_line = "running through the static every millisecond spitting rhythm automatic tonight"
    s1 = _shot(
        0, "verse", duration=4.0, shot_type=ShotType.LIPSYNC, intensity=0.7, lyrics=dense_line
    )
    manifest = Manifest(title="Track", duration=4.0, fps=24, shots=[s1])
    _ask_for_batch(
        manifest,
        [s1],
        0,
        None,
        None,
        _CaptureLLM(),
        analysis=_analysis_for(genre="hiphop", tempo_bpm=96.0, duration=4.0),
        style_text="style",
    )
    assert len(captured_prompts) == 1
    assert "vocal_density=" in captured_prompts[0]
    assert "RAPID VOCAL DELIVERY GUIDANCE" in captured_prompts[0]


def test_video_qc_temporal_thresholds_modulate_for_ballad_vs_kinetic_genres() -> None:
    from mvdirector.config import VideoQCConfig
    from mvdirector.qc.video import _temporal_thresholds

    cfg = VideoQCConfig()
    bal_static, bal_flicker = _temporal_thresholds(
        cfg, genre="ballad", tempo_bpm=70.0, intensity=0.3
    )
    edm_static, edm_flicker = _temporal_thresholds(
        cfg, genre="edm", tempo_bpm=136.0, intensity=0.85
    )
    pop_static, pop_flicker = _temporal_thresholds(cfg, genre="pop", tempo_bpm=112.0, intensity=0.5)

    assert bal_static < cfg.static_max_motion
    assert bal_flicker < cfg.flicker_bad
    assert edm_static == pytest.approx(cfg.static_max_motion)
    assert edm_flicker > cfg.flicker_bad
    assert (pop_static, pop_flicker) == (cfg.static_max_motion, cfg.flicker_bad)


# --------------------------------------------------------------------------- Tier 3 tests


def test_generation_i2v_fps_protects_fast_action_and_best_attempt_uses_beat_motion_bonus() -> None:
    from mvdirector.generation.runner import ShotRunner
    from mvdirector.models import (
        AssetState,
        Attempt,
        CheckResult,
        CheckStatus,
        QCReport,
        RetryStrategy,
    )

    video_cfg = VideoConfig(fps=24, i2v_fps=12)
    fast_action = _shot(0, "chorus", duration=4.0, shot_type=ShotType.PERFORMANCE, intensity=0.85)
    calm_broll = _shot(1, "verse", duration=4.0, shot_type=ShotType.BROLL, intensity=0.35)

    # Fast high-energy EDM/140 BPM action skips half-rate i2v_fps to prevent VFI smear.
    fps_fast, _ = ShotRunner._effective_video_grid(
        fast_action, video_cfg, tempo_bpm=140.0, genre="edm"
    )
    fps_calm, _ = ShotRunner._effective_video_grid(
        calm_broll, video_cfg, tempo_bpm=140.0, genre="edm"
    )
    assert fps_fast == 24
    assert fps_calm == 12

    # Beat-motion tie-break lifts better-synced passing take, never overriding a hard failure.
    a1 = Attempt(
        number=1,
        seed=1,
        strategy=RetryStrategy.INITIAL,
        prompt="take one",
        path="a1.mp4",
        qc=QCReport(
            passed=True,
            score=0.80,
            checks=[
                CheckResult(
                    name="beat_motion",
                    status=CheckStatus.PASSED,
                    hard=False,
                    metrics={"z_score": 0.2},
                )
            ],
        ),
    )
    a2 = Attempt(
        number=2,
        seed=2,
        strategy=RetryStrategy.NEW_SEED,
        prompt="take two",
        path="a2.mp4",
        qc=QCReport(
            passed=True,
            score=0.78,
            checks=[
                CheckResult(
                    name="beat_motion",
                    status=CheckStatus.PASSED,
                    hard=False,
                    metrics={"z_score": 2.8},
                )
            ],
        ),
    )
    a_hard_fail = Attempt(
        number=3,
        seed=3,
        strategy=RetryStrategy.NEW_SEED,
        prompt="take three",
        path="a3.mp4",
        qc=QCReport(
            passed=False,
            score=0.95,
            checks=[
                CheckResult(name="temporal", status=CheckStatus.FAILED, hard=True, score=0.0),
                CheckResult(
                    name="beat_motion",
                    status=CheckStatus.PASSED,
                    hard=False,
                    metrics={"z_score": 5.0},
                ),
            ],
        ),
    )
    state = AssetState(attempts=[a1, a2, a_hard_fail])
    assert state.best_attempt(beat_motion_bonus=0.0) is a1
    assert state.best_attempt(beat_motion_bonus=0.05) is a2


def test_beat_scaled_foley_params_adapts_to_tempo_and_dense_vocals() -> None:
    from mvdirector.audio.foley import beat_scaled_foley_params

    fade_fast, duck_fast, gain_fast, gap_fast = beat_scaled_foley_params(
        tempo_bpm=150.0, syllables_per_second=1.5
    )
    fade_slow, duck_slow, gain_slow, gap_slow = beat_scaled_foley_params(
        tempo_bpm=70.0, syllables_per_second=1.5
    )
    assert fade_fast < fade_slow
    assert gap_fast < gap_slow
    assert (duck_fast, gain_fast) == (-6.0, 0.0)
    assert (duck_slow, gain_slow) == (-6.0, 0.0)

    # Dense vocal (>= 3.5 syl/s) attenuates SFX gain (-4 dB) and softens music ducking (>= -2.5 dB).
    _, duck_dense, gain_dense, _ = beat_scaled_foley_params(
        tempo_bpm=96.0, syllables_per_second=4.8, base_duck_db=-8.0, base_gain_db=0.0
    )
    assert gain_dense == pytest.approx(-4.0)
    assert duck_dense == pytest.approx(-2.5)
