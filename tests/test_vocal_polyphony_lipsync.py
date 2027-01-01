# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit, boundary, adversarial, and end-to-end tests for vocal polyphony lip-sync routing."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from mvdirector.audio import analysis as audio_mod
from mvdirector.bench import lipsync as lipsync_bench
from mvdirector.config import PlanningConfig, ProjectConfig, VideoConfig
from mvdirector.models import (
    BOTH_VOICES,
    Analysis,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    Framing,
    LyricLine,
    Manifest,
    MouthStateMode,
    QCReport,
    RetryStrategy,
    ReviewReason,
    Shot,
    ShotType,
    TimeSpan,
    VideoRole,
    VisualBible,
    VocalTurn,
    update_shot_spec,
)
from mvdirector.planning import planner
from mvdirector.project import Project
from mvdirector.review.policy import review_reasons

SR = audio_mod.ANALYSIS_SR
REPO_ROOT = Path(__file__).resolve().parents[1]


def _harmonic_voice(
    t: np.ndarray,
    f0_hz: float,
    *,
    rolloff: float = 1.2,
    amp: float = 0.45,
) -> np.ndarray:
    """Synthesize a rich harmonic vocal tone for genre- and song-agnostic DSP tests."""
    sig = np.zeros_like(t, dtype=np.float64)
    for k in range(1, 9):
        sig += (k ** (-rolloff)) * np.sin(2.0 * np.pi * (f0_hz * k) * t)
    peak = max(float(np.max(np.abs(sig))), 1e-9)
    return (amp * sig / peak).astype(np.float32)


def _make_solo_localized_harmony_audio() -> np.ndarray:
    """Clean solo verses (0.5-4.5s, 10.5-15.0s) with a competing 5th harmony chorus (5.0-10.0s)."""
    t = np.arange(int(16.0 * SR), dtype=np.float64) / SR
    samples = np.zeros_like(t, dtype=np.float32)
    v1 = (t >= 0.5) & (t < 4.5)
    ch = (t >= 5.0) & (t < 10.0)
    v2 = (t >= 10.5) & (t < 15.0)
    samples[v1] = _harmonic_voice(t[v1], 220.0, rolloff=1.1)
    samples[ch] = 0.65 * (
        _harmonic_voice(t[ch], 220.0, rolloff=1.1) + _harmonic_voice(t[ch], 330.0, rolloff=1.1)
    )
    samples[v2] = _harmonic_voice(t[v2], 228.0, rolloff=1.1)
    return samples


def _make_grid_analysis(
    n_bars: int,
    *,
    bar_sec: float = 2.0,
    sections: list[str] | None = None,
    polyphonic_windows: list[TimeSpan] | None = None,
    vocal_turns: list[VocalTurn] | None = None,
    lyric_tags_inferred: bool = False,
) -> Analysis:
    duration = n_bars * bar_sec
    bars = [round(i * bar_sec, 3) for i in range(n_bars)]
    beats = [round(i * (bar_sec / 4.0), 3) for i in range(n_bars * 4)]
    sec_list = sections if sections is not None else ["Verse 1"] * n_bars
    lyric_lines = [
        LyricLine(
            text=f"Sung line number {i + 1}",
            section=sec_list[i],
            start=round(i * bar_sec + 0.05, 3),
            end=round((i + 1) * bar_sec - 0.05, 3),
            timing_source="aligned",
        )
        for i in range(n_bars)
    ]
    return Analysis(
        duration=duration,
        tempo_bpm=round(240.0 / bar_sec, 2),
        beats=beats,
        bars=bars,
        bar_intensity=[0.65] * n_bars,
        vocal_windows=[TimeSpan(start=0.0, end=duration)],
        vocal_turns=vocal_turns or [],
        polyphonic_windows=polyphonic_windows or [],
        lyric_lines=lyric_lines,
        lyric_tags_inferred=lyric_tags_inferred,
    )


def _make_shot(
    idx: int,
    start: float,
    end: float,
    *,
    section: str = "Verse 1",
    shot_type: ShotType = ShotType.LIPSYNC,
    user_locked_type: bool = False,
    singers: list[str] | None = None,
) -> Shot:
    return Shot(
        id=f"s{idx + 1:03d}",
        index=idx,
        start=start,
        end=end,
        type=shot_type,
        framing=Framing.CLOSE_UP if shot_type is ShotType.LIPSYNC else Framing.MEDIUM,
        section=section,
        lyrics=f"Sung line {idx + 1}",
        intensity=0.7,
        singers=list(singers or []),
        user_locked_type=user_locked_type,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/s{idx + 1:03d}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        num_frames=49,
        still=AssetState(attempts_allowed=2),
        video=AssetState(attempts_allowed=2),
    )


# --------------------------------------------------------------------------- schema & model


def test_analysis_schema_includes_polyphonic_windows_and_loads_legacy() -> None:
    committed = json.loads((REPO_ROOT / "schemas" / "analysis.schema.json").read_text("utf-8"))
    generated = Analysis.model_json_schema()
    assert committed == generated
    assert "polyphonic_windows" in committed["properties"]

    legacy_payload: dict[str, Any] = {
        "schema_version": 1,
        "duration": 10.0,
        "tempo_bpm": 120.0,
        "beats": [0.0, 0.5, 1.0],
        "bars": [0.0, 2.0, 4.0],
        "bar_intensity": [0.5, 0.5, 0.5],
        "vocal_windows": [{"start": 0.0, "end": 10.0}],
    }
    parsed = Analysis.model_validate(legacy_payload)
    assert parsed.polyphonic_windows == []


# --------------------------------------------------------------------------- DSP detection


def test_detect_polyphonic_windows_catches_localized_harmony_without_polluting_vocal_turns() -> (
    None
):
    samples = _make_solo_localized_harmony_audio()
    turns, poly = audio_mod._detect_vocal_turns_and_polyphonic_windows(samples, SR)
    standalone = audio_mod.detect_polyphonic_vocal_windows(samples, SR)

    assert turns == []
    assert poly == standalone
    assert len(poly) == 1
    assert poly[0].start == pytest.approx(5.0, abs=0.45)
    assert poly[0].end == pytest.approx(10.0, abs=0.45)


def test_detect_polyphonic_windows_rejects_unison_octave_and_quiet_backing_pads() -> None:
    t = np.arange(int(14.0 * SR), dtype=np.float64) / SR
    v1 = (t >= 0.5) & (t < 4.5)
    mid = (t >= 5.0) & (t < 9.5)
    v2 = (t >= 10.0) & (t < 13.5)

    # 1. Pure solo voice
    solo = np.zeros_like(t, dtype=np.float32)
    solo[v1] = _harmonic_voice(t[v1], 220.0)
    solo[mid] = _harmonic_voice(t[mid], 235.0)
    solo[v2] = _harmonic_voice(t[v2], 225.0)
    assert audio_mod.detect_polyphonic_vocal_windows(solo, SR) == []

    # 2. Unison / chorus detuned double-track (< 2.0 st apart: 220 Hz + 224 Hz)
    unison = np.zeros_like(t, dtype=np.float32)
    unison[v1] = _harmonic_voice(t[v1], 220.0)
    unison[mid] = 0.65 * (_harmonic_voice(t[mid], 220.0) + _harmonic_voice(t[mid], 224.0))
    unison[v2] = _harmonic_voice(t[v2], 220.0)
    assert audio_mod.detect_polyphonic_vocal_windows(unison, SR) == []

    # 3. Octave double-track (+12 st: 220 + 440 Hz and -12 st: 260 + 130 Hz)
    oct_up = np.zeros_like(t, dtype=np.float32)
    oct_up[v1] = _harmonic_voice(t[v1], 220.0)
    oct_up[mid] = 0.65 * (_harmonic_voice(t[mid], 220.0) + _harmonic_voice(t[mid], 440.0))
    oct_up[v2] = _harmonic_voice(t[v2], 220.0)
    assert audio_mod.detect_polyphonic_vocal_windows(oct_up, SR) == []

    oct_down = np.zeros_like(t, dtype=np.float32)
    oct_down[v1] = _harmonic_voice(t[v1], 260.0)
    oct_down[mid] = 0.65 * (_harmonic_voice(t[mid], 260.0) + _harmonic_voice(t[mid], 130.0))
    oct_down[v2] = _harmonic_voice(t[v2], 260.0)
    assert audio_mod.detect_polyphonic_vocal_windows(oct_down, SR) == []

    # 4. Quiet subordinate backing pad (-12 dB below lead: amp ratio ~0.25)
    quiet_pad = np.zeros_like(t, dtype=np.float32)
    quiet_pad[v1] = _harmonic_voice(t[v1], 220.0, amp=0.45)
    quiet_pad[mid] = _harmonic_voice(t[mid], 220.0, amp=0.45) + _harmonic_voice(
        t[mid], 330.0, amp=0.10
    )
    quiet_pad[v2] = _harmonic_voice(t[v2], 220.0, amp=0.45)
    assert audio_mod.detect_polyphonic_vocal_windows(quiet_pad, SR) == []


def test_detect_polyphonic_windows_rejects_brief_reverb_overlap_and_out_of_window_bleed() -> None:
    t = np.arange(int(12.0 * SR), dtype=np.float64) / SR
    samples = np.zeros_like(t, dtype=np.float32)
    v1 = (t >= 0.5) & (t < 5.0)
    # Brief 0.25s note-transition overlap (reverb tail) — well under 0.75s minimum.
    tail = (t >= 5.0) & (t < 5.25)
    v2 = (t >= 5.25) & (t < 10.5)
    samples[v1] = _harmonic_voice(t[v1], 210.0)
    samples[tail] = 0.65 * (_harmonic_voice(t[tail], 210.0) + _harmonic_voice(t[tail], 315.0))
    samples[v2] = _harmonic_voice(t[v2], 260.0)
    assert audio_mod.detect_polyphonic_vocal_windows(samples, SR) == []

    # Instrumental chord bleed outside active_windows must not register as vocal polyphony.
    bleed_audio = _make_solo_localized_harmony_audio()
    sung_only_verses = [TimeSpan(start=0.5, end=4.5), TimeSpan(start=10.5, end=15.0)]
    assert (
        audio_mod.detect_polyphonic_vocal_windows(bleed_audio, SR, active_windows=sung_only_verses)
        == []
    )


def test_detect_polyphonic_windows_protects_stacked_single_singer_and_isolates_severe_bridge() -> (
    None
):
    # Case A: Uniformly harmony-stacked single-singer track (85% stacked) -> returns [].
    t = np.arange(int(16.0 * SR), dtype=np.float64) / SR
    uniform_stack = np.zeros_like(t, dtype=np.float32)
    active = (t >= 0.5) & (t < 15.5)
    uniform_stack[active] = 0.65 * (
        _harmonic_voice(t[active], 220.0) + _harmonic_voice(t[active], 330.0)
    )
    assert (
        audio_mod.detect_polyphonic_vocal_windows(uniform_stack, SR, has_multiple_voices=False)
        == []
    )

    # Case B: Clean verses (30%) + moderate harmony stack (50%, -7 dB harmony) + extreme
    # equal-level bridge collision (20%, 0 dB harmony) -> Pass 2 isolates ONLY the bridge!
    t2 = np.arange(int(20.0 * SR), dtype=np.float64) / SR
    mixed = np.zeros_like(t2, dtype=np.float32)
    clean_v = (t2 >= 0.5) & (t2 < 6.0)
    mod_ch = (t2 >= 6.5) & (t2 < 15.5)
    extreme_br = (t2 >= 16.0) & (t2 < 19.5)
    mixed[clean_v] = _harmonic_voice(t2[clean_v], 220.0, amp=0.45)
    mixed[mod_ch] = _harmonic_voice(t2[mod_ch], 220.0, amp=0.45) + _harmonic_voice(
        t2[mod_ch], 330.0, amp=0.22
    )
    mixed[extreme_br] = 0.55 * (
        _harmonic_voice(t2[extreme_br], 220.0, amp=0.45)
        + _harmonic_voice(t2[extreme_br], 330.0, amp=0.45)
    )
    windows = audio_mod.detect_polyphonic_vocal_windows(mixed, SR, has_multiple_voices=False)
    assert len(windows) == 1
    assert windows[0].start >= 15.5
    assert windows[0].end <= 20.0


def test_detect_polyphonic_windows_merges_multi_voice_turns_and_solo_overlaps() -> None:
    # Octave-unison duet (acoustically masked from comb) + overlapping solo turns.
    silent = np.zeros(int(12.0 * SR), dtype=np.float32)
    turns = [
        VocalTurn(start=1.0, end=4.0, voice="voice_1", median_f0_hz=130.0),
        VocalTurn(start=3.0, end=6.0, voice="voice_2", median_f0_hz=280.0),
        VocalTurn(start=7.0, end=10.0, voice=BOTH_VOICES, median_f0_hz=None),
    ]
    spans = audio_mod.detect_polyphonic_vocal_windows(
        silent, SR, vocal_turns=turns, has_multiple_voices=True
    )
    assert len(spans) == 2
    assert spans[0] == TimeSpan(start=3.0, end=4.0)
    assert spans[1] == TimeSpan(start=7.0, end=10.0)


def test_detect_polyphonic_windows_handles_malformed_and_degenerate_inputs() -> None:
    nan_arr = np.array([np.nan] * 4096 + [0.4] * 4096, dtype=np.float32)
    inf_arr = np.array([np.inf] * 4096 + [-np.inf] * 4096, dtype=np.float32)
    short_arr = np.ones(512, dtype=np.float32)
    stereo = np.zeros((2, 8192), dtype=np.float32)
    valid = _make_solo_localized_harmony_audio()

    assert audio_mod.detect_polyphonic_vocal_windows(nan_arr, SR) == []
    assert audio_mod.detect_polyphonic_vocal_windows(inf_arr, SR) == []
    assert audio_mod.detect_polyphonic_vocal_windows(short_arr, SR) == []
    assert audio_mod.detect_polyphonic_vocal_windows(stereo, SR) == []
    assert audio_mod.detect_polyphonic_vocal_windows(valid, 2000) == []
    assert audio_mod.detect_polyphonic_vocal_windows(valid, True) == []  # type: ignore[arg-type]
    assert audio_mod.detect_polyphonic_vocal_windows(valid, SR, active_windows=[]) == []
    # Unsorted / overlapping active_windows still work cleanly.
    spans = audio_mod.detect_polyphonic_vocal_windows(
        valid,
        SR,
        active_windows=[
            TimeSpan(start=8.0, end=15.0),
            TimeSpan(start=0.0, end=9.0),
        ],
    )
    assert len(spans) == 1


def test_single_pass_polyphony_runs_fast_on_real_two_minute_vocal_signal() -> None:
    # Real non-zero 120s harmonic vocal track (does NOT short-circuit on silence).
    t = np.arange(int(120.0 * SR), dtype=np.float64) / SR
    samples = _harmonic_voice(t, 220.0, amp=0.40)
    chorus = (t >= 30.0) & (t < 45.0)
    samples[chorus] = 0.65 * (_harmonic_voice(t[chorus], 220.0) + _harmonic_voice(t[chorus], 330.0))
    t0 = time.perf_counter()
    turns, poly = audio_mod._detect_vocal_turns_and_polyphonic_windows(samples, SR)
    elapsed = time.perf_counter() - t0

    assert turns == []
    assert any(w.overlap(30.0, 45.0) >= 12.0 for w in poly)
    assert elapsed < 5.0, f"Single-pass 120s vocal analysis took {elapsed:.2f}s"


# --------------------------------------------------------------------------- planner & end-to-end


def test_build_manifest_pre_thinning_preserves_budget_and_no_fallback() -> None:
    # 12 bars x 2s = 24s: bars 0-3 Verse 1 (clean), bars 4-7 Chorus (polyphonic), bars 8-11 Verse 2.
    sections = ["Verse 1"] * 4 + ["Chorus"] * 4 + ["Verse 2"] * 4
    poly_spans = [TimeSpan(start=8.0, end=16.0)]
    analysis = _make_grid_analysis(
        12, bar_sec=2.0, sections=sections, polyphonic_windows=poly_spans
    )
    config = ProjectConfig(
        planning=PlanningConfig(max_lipsync_share=0.50),
        video=VideoConfig(min_clip_seconds=2.0, max_clip_seconds=2.0, cut_mode="bars"),
    )
    lyrics_text = "\n".join(f"[{sec}]\nSung line number {i + 1}" for i, sec in enumerate(sections))
    milestones: list[tuple[str, dict[str, Any]]] = []

    manifest = planner.build_manifest(
        config,
        analysis,
        lyrics_text,
        "Dramatic moody neon cinematography",
        llm=None,
        on_milestone=lambda k, p: milestones.append((k, dict(p))),
    )

    shot_milestone = dict(milestones)["shot_planning"]
    assert shot_milestone["polyphonic_demoted"] >= 4

    poly_shots = [s for s in manifest.shots if s.start >= 8.0 and s.end <= 16.0]
    clean_shots = [s for s in manifest.shots if s.end <= 8.0 or s.start >= 16.0]
    assert poly_shots
    for shot in poly_shots:
        # Localized harmony-collision chorus MUST be demoted (no blanket hook exemption).
        assert shot.type is ShotType.PERFORMANCE
        assert shot.lock_mouth is True
        assert shot.singers == []
        assert shot.requires_audio_input is False
        assert shot.video_role is not VideoRole.VOCAL_LIPSYNC_CLOSEUP
        assert shot.spec is not None and shot.spec.mouth_state is MouthStateMode.CLOSED
        # Never pollute runtime fallback_from during planning!
        assert shot.fallback_from is None

        # Verify review/policy.py does NOT flag demoted planned shots with ReviewReason.FALLBACK.
        shot.video.status = AssetStatus.PASSED
        shot.video.attempts = [
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                path="assets/videos/ok.mp4",
                seed=1,
                prompt="test",
                qc=QCReport(passed=True, score=0.95),
            )
        ]
        shot.video.selected_attempt = 1
        reasons = review_reasons(shot, manifest, config)
        assert ReviewReason.FALLBACK not in reasons

    # bench/lipsync.py must not include polyphonically demoted planned shots as lip-sync fallbacks.
    bench_selected = lipsync_bench._singing_shots(manifest.shots)
    assert all(s not in bench_selected for s in poly_shots)

    # Pre-thinning demotion preserves max_lipsync_share (0.50 -> ~12s) on clean monophonic shots!
    lipsync_dur = sum(s.duration for s in manifest.shots if s.type is ShotType.LIPSYNC)
    assert lipsync_dur >= 10.0, f"Budget inverted: only {lipsync_dur:.1f}s LIPSYNC out of 12s cap"
    assert all(s in clean_shots for s in manifest.shots if s.type is ShotType.LIPSYNC)


def test_single_singer_stacked_vocal_track_protected_on_thinned_pop_song() -> None:
    # 16 bars: 10 Chorus/Hook bars + 6 Verse bars, ALL covered by polyphonic_windows (100% stack).
    # With max_lipsync_share=0.75, hooks make up >50% of thinned LIPSYNC shots (8 hooks + 4 verses)
    # — the exact scenario where post-thinning hook-exclusion denominators wipe out every verse.
    sections = ["Verse 1"] * 3 + ["Chorus"] * 5 + ["Verse 2"] * 3 + ["Chorus"] * 5
    clean_analysis = _make_grid_analysis(16, bar_sec=2.0, sections=sections)
    stacked_analysis = clean_analysis.model_copy(
        update={"polyphonic_windows": [TimeSpan(start=0.0, end=32.0)]}
    )
    config = ProjectConfig(
        planning=PlanningConfig(max_lipsync_share=0.75),
        video=VideoConfig(min_clip_seconds=2.0, max_clip_seconds=2.0, cut_mode="bars"),
    )
    lyrics_text = "\n".join(f"[{sec}]\nLine {i + 1}" for i, sec in enumerate(sections))
    milestones: list[tuple[str, dict[str, Any]]] = []

    baseline = planner.build_manifest(
        config, clean_analysis, lyrics_text, "Upbeat studio pop lighting", llm=None
    )
    manifest = planner.build_manifest(
        config,
        stacked_analysis,
        lyrics_text,
        "Upbeat studio pop lighting",
        llm=None,
        on_milestone=lambda k, p: milestones.append((k, dict(p))),
    )

    assert dict(milestones)["shot_planning"]["polyphonic_demoted"] == 0
    assert [s.type for s in manifest.shots] == [s.type for s in baseline.shots]
    verse_lipsync = [
        s for s in manifest.shots if s.type is ShotType.LIPSYNC and "Verse" in (s.section or "")
    ]
    assert len(verse_lipsync) >= 2, "Stacked-vocal single-singer track must not lose verse lip-sync"


def test_duet_preserves_two_shot_chorus_while_demoting_overlapping_solo_shot() -> None:
    # Two-voice duet with 2 singing cast members:
    # - 0-4s: [Verse 1: Aria] (clean voice_1) -> stays LIPSYNC
    # - 4-8s: [Verse 2: Aria] (explicit solo tag overlapping polyphonic window) -> DEMOTED
    # - 8-12s: [Chorus: Both] (BOTH_VOICES) -> preserved as 2-singer LIPSYNC two-shot
    # - 12-16s: [Verse 3: Bram] (clean voice_2) -> stays LIPSYNC
    sections = ["Verse 1: Aria", "Verse 2: Aria", "Chorus: Both", "Verse 3: Bram"]
    vocal_turns = [
        VocalTurn(start=0.0, end=4.0, voice="voice_1", median_f0_hz=135.0),
        VocalTurn(start=4.0, end=12.0, voice=BOTH_VOICES, median_f0_hz=None),
        VocalTurn(start=12.0, end=16.0, voice="voice_2", median_f0_hz=285.0),
    ]
    analysis = _make_grid_analysis(
        4,
        bar_sec=4.0,
        sections=sections,
        vocal_turns=vocal_turns,
        polyphonic_windows=[TimeSpan(start=4.0, end=12.0)],
    )
    manifest = Manifest(
        title="Duet Test",
        duration=16.0,
        fps=24,
        characters={
            "aria": Character(name="Aria", appearance="lead singer in dark jacket"),
            "bram": Character(name="Bram", appearance="co-lead singer in light coat"),
        },
        visual_bible=VisualBible(concept="Stage duet", style="Cinematic", lighting="Warm"),
    )
    config = ProjectConfig(
        planning=PlanningConfig(max_lipsync_share=1.0, vocals="multi"),
        video=VideoConfig(min_clip_seconds=4.0, max_clip_seconds=4.0, cut_mode="bars"),
    )
    lyrics_text = "\n".join(f"[{sec}]\nSung line {i + 1}" for i, sec in enumerate(sections))

    result = planner.direct_manifest_shots(
        manifest, config, analysis, lyrics_text, "Stage duet", llm=None
    )

    by_sec = {s.section: s for s in result.shots}
    assert by_sec["Verse 1: Aria"].type is ShotType.LIPSYNC
    assert by_sec["Verse 2: Aria"].type is ShotType.PERFORMANCE
    assert by_sec["Verse 2: Aria"].lock_mouth is True
    assert by_sec["Verse 2: Aria"].fallback_from is None
    assert by_sec["Chorus: Both"].type is ShotType.LIPSYNC
    assert len(by_sec["Chorus: Both"].singers) == 2
    assert by_sec["Verse 3: Bram"].type is ShotType.LIPSYNC


def test_multi_voice_track_with_single_cast_still_demotes_and_keeps_one_lipsync() -> None:
    # Multi-voice choir/ensemble (all shots polyphonic) forced to 1 cast member / vocals="solo":
    # Single-singer >50% suppression MUST NOT disable demotion, while the non-zero floor keeps 1.
    vocal_turns = [VocalTurn(start=0.0, end=12.0, voice=BOTH_VOICES, median_f0_hz=None)]
    analysis = _make_grid_analysis(
        3,
        bar_sec=4.0,
        sections=["Chorus", "Chorus", "Chorus"],
        vocal_turns=vocal_turns,
        polyphonic_windows=[TimeSpan(start=0.5, end=4.0), TimeSpan(start=4.0, end=12.0)],
    )
    shots = [
        _make_shot(0, 0.0, 4.0, section="Chorus"),  # 3.5s overlap (87.5% — least polyphonic!)
        _make_shot(1, 4.0, 8.0, section="Chorus"),  # 4.0s overlap (100%)
        _make_shot(2, 8.0, 12.0, section="Chorus"),  # 4.0s overlap (100%)
    ]
    chars = {"lead": Character(name="Lead", appearance="singer in stage coat")}

    demoted, guard_active = planner._demote_polyphonic_solo_lipsync(
        shots, analysis, chars, {}, solo_vocals=True
    )

    assert guard_active is True
    assert demoted == 2
    assert shots[0].type is ShotType.LIPSYNC  # least-polyphonic shot preserved
    assert shots[1].type is ShotType.PERFORMANCE
    assert shots[2].type is ShotType.PERFORMANCE


def test_overlapping_windows_no_double_count_edge_bleed_and_user_locked_type() -> None:
    # Duplicate/overlapping polyphonic_windows [1.0, 1.3] x 3 must count as 0.3s union (not 0.9s).
    analysis = _make_grid_analysis(
        4,
        bar_sec=3.0,
        polyphonic_windows=[
            TimeSpan(start=1.0, end=1.3),
            TimeSpan(start=1.0, end=1.3),
            TimeSpan(start=1.0, end=1.3),
            TimeSpan(start=3.0, end=6.0),
        ],
    )
    shots = [
        _make_shot(0, 0.0, 3.0),  # 0.3s edge/tiny overlap -> keep LIPSYNC
        _make_shot(1, 3.0, 6.0, user_locked_type=True),  # user locked -> keep LIPSYNC
        _make_shot(2, 6.0, 9.0),  # clean -> keep LIPSYNC
        _make_shot(3, 9.0, 12.0),  # clean -> keep LIPSYNC
    ]
    demoted, _ = planner._demote_polyphonic_solo_lipsync(shots, analysis, {}, {})
    assert demoted == 0
    assert all(s.type is ShotType.LIPSYNC for s in shots)

    # Unlocking shot 1 allows demotion, while shot 0 (0.3s union overlap) still stays LIPSYNC.
    shots[1].user_locked_type = False
    demoted2, _ = planner._demote_polyphonic_solo_lipsync(shots, analysis, {}, {})
    assert demoted2 == 1
    assert shots[0].type is ShotType.LIPSYNC
    assert shots[1].type is ShotType.PERFORMANCE


def test_max_broll_share_zero_and_legacy_turn_fallback_and_musical_cues() -> None:
    # Legacy analysis.json (polyphonic_windows=[]) with overlapping distinct solo turns.
    analysis = _make_grid_analysis(
        4,
        bar_sec=3.0,
        sections=["Verse 1", "Bridge", "Verse 2", "Outro"],
        vocal_turns=[
            VocalTurn(start=0.0, end=6.0, voice="voice_1", median_f0_hz=140.0),
            VocalTurn(start=3.0, end=12.0, voice="voice_2", median_f0_hz=280.0),
        ],
        polyphonic_windows=[],
    )
    config = ProjectConfig(
        planning=PlanningConfig(max_lipsync_share=0.50, max_broll_share=0.0, vocals="solo"),
        video=VideoConfig(min_clip_seconds=3.0, max_clip_seconds=3.0, cut_mode="bars"),
    )
    manifest = planner.build_manifest(
        config,
        analysis,
        "[Verse 1]\nA\n[Bridge]\nB\n[Verse 2]\nC\n[Outro]\nD",
        "Crisp documentary realism",
        llm=None,
    )
    # Zero BROLL shots because max_broll_share=0.0, and bridge (3-6s overlap) is PERFORMANCE.
    assert not any(s.type is ShotType.BROLL for s in manifest.shots)
    bridge = next(s for s in manifest.shots if s.section == "Bridge")
    assert bridge.type is ShotType.PERFORMANCE
    assert bridge.lock_mouth is True
    assert bridge.fallback_from is None

    # Musical cues emit vocal_polyphony on demoted PERFORMANCE shots, not on LIPSYNC shots.
    bridge_cues = planner._collect_shot_musical_cues(bridge, analysis)
    assert any("vocal_polyphony:" in c for c in bridge_cues.cues)
    clean_ls = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    clean_cues = planner._collect_shot_musical_cues(clean_ls, analysis)
    assert not any("vocal_polyphony:" in c for c in clean_cues.cues)


def test_direct_shots_backstop_demotes_solo_lipsync_and_respects_stacked_guard() -> None:
    analysis = _make_grid_analysis(
        3,
        bar_sec=3.0,
        polyphonic_windows=[TimeSpan(start=3.0, end=6.0)],
    )
    shot0 = _make_shot(0, 0.0, 3.0)
    shot1 = _make_shot(1, 3.0, 6.0)
    shot2 = _make_shot(2, 6.0, 9.0)
    update_shot_spec(shot1, mouth_state=MouthStateMode.SINGING)
    manifest = Manifest(
        title="Backstop",
        duration=9.0,
        fps=24,
        visual_bible=VisualBible(concept="Solo", style="Film", lighting="Soft"),
        shots=[shot0, shot1, shot2],
    )
    backstop_count = planner._direct_shots(
        manifest, ProjectConfig(), llm=None, analysis=analysis, solo_vocals=True
    )
    assert backstop_count == 1
    assert shot1.type is ShotType.PERFORMANCE
    assert shot1.lock_mouth is True
    assert shot1.fallback_from is None
    assert shot1.spec is not None and shot1.spec.mouth_state is MouthStateMode.CLOSED
    assert shot0.type is ShotType.LIPSYNC
    assert shot2.type is ShotType.LIPSYNC

    # Direct caller on a single-singer >50% stacked track must NOT wipe out LIPSYNC shots.
    stacked_analysis = _make_grid_analysis(
        3, bar_sec=3.0, polyphonic_windows=[TimeSpan(start=0.0, end=9.0)]
    )
    stacked_shots = [_make_shot(0, 0.0, 3.0), _make_shot(1, 3.0, 6.0), _make_shot(2, 6.0, 9.0)]
    stacked_manifest = Manifest(
        title="Stacked Direct",
        duration=9.0,
        fps=24,
        visual_bible=VisualBible(concept="Solo", style="Film", lighting="Soft"),
        shots=stacked_shots,
    )
    assert (
        planner._direct_shots(
            stacked_manifest, ProjectConfig(), llm=None, analysis=stacked_analysis, solo_vocals=True
        )
        == 0
    )
    assert all(s.type is ShotType.LIPSYNC for s in stacked_shots)


def test_end_to_end_analyze_project_to_build_manifest(
    tmp_path: Path, skip_stem_and_gut_passes: None
) -> None:
    del skip_stem_and_gut_passes
    # Full end-to-end audio-file -> analyze_project -> build_manifest pipeline.
    proj_dir = tmp_path / "poly_song"
    (proj_dir / "inputs").mkdir(parents=True)
    vocals = _make_solo_localized_harmony_audio()
    # Simple pulse mix with vocals so beat tracking succeeds deterministically.
    t = np.arange(len(vocals), dtype=np.float64) / SR
    beats_env = np.exp(-((t % 0.5) * 20.0)).astype(np.float32) * 0.15
    mix = np.clip(vocals + beats_env * np.sin(2.0 * np.pi * 110.0 * t).astype(np.float32), -1, 1)
    sf.write(proj_dir / "inputs" / "mix.wav", mix, SR)
    sf.write(proj_dir / "inputs" / "vocals.wav", vocals, SR)
    lyrics_text = (
        "[Verse 1]\nWalking down the quiet street tonight\n"
        "[Chorus]\nVoices rising up in bright harmony\n"
        "[Verse 2]\nFootsteps fading under amber light\n"
    )
    (proj_dir / "inputs" / "lyrics.txt").write_text(lyrics_text, encoding="utf-8")
    (proj_dir / "inputs" / "style.md").write_text(
        "Cinematic realism, shallow depth of field.", encoding="utf-8"
    )
    cfg = ProjectConfig(
        title="Polyphony E2E",
        planning=PlanningConfig(max_lipsync_share=0.60),
        video=VideoConfig(min_clip_seconds=2.0, max_clip_seconds=3.0, cut_mode="bars"),
    )
    project = Project(proj_dir, cfg)
    analysis = audio_mod.analyze_project(project)

    assert analysis.vocal_turns == []
    assert any(w.overlap(5.0, 10.0) >= 3.5 for w in analysis.polyphonic_windows)

    manifest = planner.build_manifest(
        cfg,
        analysis,
        lyrics_text,
        "Cinematic realism, shallow depth of field.",
        llm=None,
    )
    # Every shot fully inside the harmonized chorus (5.5-9.5s) must be demoted off LIPSYNC.
    inner_chorus = [s for s in manifest.shots if s.start >= 5.2 and s.end <= 9.8]
    assert inner_chorus
    assert all(s.type is not ShotType.LIPSYNC for s in inner_chorus)
    assert all(s.fallback_from is None for s in manifest.shots)
    # Clean verses still retain LIPSYNC shots.
    assert any(s.type is ShotType.LIPSYNC for s in manifest.shots)


def test_adversarial_parameters_and_large_turn_sweep_stay_bounded() -> None:
    valid = _make_solo_localized_harmony_audio()
    assert audio_mod.detect_polyphonic_vocal_windows(valid, SR, base_threshold=float("nan")) == []
    assert audio_mod.detect_polyphonic_vocal_windows(valid, SR, min_duration=float("inf")) == []
    assert isinstance(
        audio_mod.detect_polyphonic_vocal_windows(valid, SR, merge_gap=-5.0, min_voiced_frames=0),
        list,
    )

    # 5,000 non-overlapping solo turns must run in milliseconds (O(N log N), not quadratic).
    many_turns = [
        VocalTurn(
            start=float(i * 2),
            end=float(i * 2 + 1),
            voice="voice_1" if i % 2 == 0 else "voice_2",
            median_f0_hz=150.0 if i % 2 == 0 else 280.0,
        )
        for i in range(5000)
    ]
    t0 = time.perf_counter()
    spans = audio_mod._polyphonic_spans_from_turns(many_turns)
    elapsed = time.perf_counter() - t0
    assert spans == []
    assert elapsed < 0.5, f"Turn overlap sweep took {elapsed:.2f}s on 5,000 turns"


def test_llm_direction_receives_vocal_polyphony_cue_and_cannot_revert_demoted_shot() -> None:
    sections = ["Verse 1", "Chorus", "Verse 2"]
    analysis = _make_grid_analysis(
        3,
        bar_sec=3.0,
        sections=sections,
        polyphonic_windows=[TimeSpan(start=3.0, end=6.0)],
    )
    seen_prompts: list[str] = []

    class _StubLLM:
        def complete_json(
            self,
            *,
            system: str,
            content: Any,
            schema: Any,
        ) -> Any:
            del system
            seen_prompts.append(str(content))
            return schema.model_validate(
                {
                    "shots": [
                        {
                            "id": "s001",
                            "type": "lipsync",
                            "framing": "close_up",
                            "setting": "Stage",
                            "still_prompt": "Performer facing camera on warm lit stage.",
                            "motion_prompt": "Performer sings calmly to lens.",
                        },
                        {
                            "id": "s002",
                            # Attempt to revert demoted PERFORMANCE shot back to lipsync.
                            "type": "lipsync",
                            "framing": "medium",
                            "setting": "Stage",
                            "still_prompt": "Performer framed medium on stage under soft lights.",
                            "motion_prompt": "Performer shifts weight slowly under spotlights.",
                        },
                        {
                            "id": "s003",
                            "type": "lipsync",
                            "framing": "close_up",
                            "setting": "Stage",
                            "still_prompt": "Performer looking straight into lens.",
                            "motion_prompt": "Performer sings the closing phrase steadily.",
                        },
                    ]
                }
            )

    manifest = Manifest(
        title="LLM Cue Guard",
        duration=9.0,
        fps=24,
        visual_bible=VisualBible(concept="Live stage", style="Film", lighting="Warm"),
    )
    config = ProjectConfig(
        # Standard lip-sync budget (< 0.90) so background polyphonic_windows demotion is active.
        planning=PlanningConfig(max_lipsync_share=0.70),
        video=VideoConfig(min_clip_seconds=3.0, max_clip_seconds=3.0, cut_mode="bars"),
    )
    result = planner.direct_manifest_shots(
        manifest,
        config,
        analysis,
        "[Verse 1]\nA\n[Chorus]\nB\n[Verse 2]\nC",
        "Film look",
        llm=_StubLLM(),  # type: ignore[arg-type]
    )
    assert any("vocal_polyphony:" in prompt for prompt in seen_prompts)
    chorus_shot = result.shots[1]
    assert chorus_shot.type is ShotType.PERFORMANCE
    assert chorus_shot.lock_mouth is True
    assert chorus_shot.fallback_from is None
    assert chorus_shot.spec is not None and chorus_shot.spec.mouth_state is MouthStateMode.CLOSED
