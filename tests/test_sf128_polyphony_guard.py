# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for vocal-polyphony lip-sync guardrails (SF-128)."""

from __future__ import annotations

from typing import Any

import pytest

from mvdirector.audio import lyrics as lyrics_mod
from mvdirector.config import PlanningConfig, ProjectConfig, VideoConfig
from mvdirector.models import (
    BOTH_VOICES,
    Analysis,
    AudioSlice,
    Character,
    Framing,
    LyricLine,
    Manifest,
    Shot,
    ShotType,
    TimeSpan,
    VisualBible,
    VocalTurn,
)
from mvdirector.planning import planner


def _grid_analysis(
    n_bars: int,
    *,
    bar_sec: float = 2.0,
    sections: list[str] | None = None,
    vocal_turns: list[VocalTurn] | None = None,
    polyphonic_windows: list[TimeSpan] | None = None,
) -> Analysis:
    duration = round(n_bars * bar_sec, 3)
    bars = [round(i * bar_sec, 3) for i in range(n_bars)]
    beats = [round(i * (bar_sec / 4.0), 3) for i in range(n_bars * 4)]
    sec_list = sections or ["Verse 1"] * n_bars
    lyric_lines = [
        LyricLine(
            text=f"Lyric phrase {i + 1}",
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
        vocal_turns=list(vocal_turns or []),
        polyphonic_windows=list(polyphonic_windows or []),
        lyric_lines=lyric_lines,
    )


def _lyrics_from_sections(sections: list[str]) -> str:
    lines: list[str] = []
    prev: str | None = None
    for idx, sec in enumerate(sections):
        if sec != prev:
            lines.append(f"[{sec}]")
            prev = sec
        lines.append(f"Lyric phrase {idx + 1}")
    return "\n".join(lines)


def _trio_cast() -> dict[str, Character]:
    return {
        "maya": Character(name="Maya Vance", appearance="lead vocalist in tailored slate coat"),
        "devon": Character(name="Devon Park", appearance="co-lead vocalist in burgundy jacket"),
        "kai": Character(name="Kai Sato", appearance="third vocalist in cream linen overshirt"),
    }


def _make_shot(
    index: int,
    start: float,
    end: float,
    *,
    section: str,
    shot_type: ShotType = ShotType.LIPSYNC,
) -> Shot:
    return Shot(
        id=f"s{index + 1:03d}",
        index=index,
        start=start,
        end=end,
        type=shot_type,
        framing=Framing.MEDIUM_CLOSE,
        section=section,
        lyrics=f"Sung line {index + 1}",
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/s{index + 1:03d}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        num_frames=max(1, round((end - start) * 24)),
    )


# ---------------------------------------------------------------------------
# 1. Comma-separated multi-singer & ensemble section header parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "expected_cues", "expected_cast"),
    [
        (
            "[Final Chorus: Maya, Devon and Kai]",
            {"maya", "devon", "kai"},
            ["maya", "devon", "kai"],
        ),
        (
            "[Final Chorus: Maya, Devon, and Kai]",
            {"maya", "devon", "kai"},
            ["maya", "devon", "kai"],
        ),
        (
            "[Chorus 3: Maya, Devon, Kai, soaring strings]",
            {"maya", "devon", "kai"},
            ["maya", "devon", "kai"],
        ),
        (
            "[Chorus: Singer 1, Singer 2 and Singer 3]",
            {"singer 1", "singer 2", "singer 3"},
            ["maya", "devon", "kai"],
        ),
        (
            "[Bridge: Maya, turning gently to Devon, soft piano]",
            {"maya"},
            ["maya"],
        ),
        (
            "[Verse 1: Devon, warm and low, sung softly]",
            {"devon"},
            ["devon"],
        ),
        (
            "[Chorus: Maya and Devon, together]",
            {"maya", "devon"},
            ["maya", "devon"],
        ),
        (
            "[Bridge: All]",
            None,
            ["maya", "devon", "kai"],
        ),
    ],
)
def test_comma_separated_multi_singer_headers_parse_all_singers_and_ignore_stage_notes(
    header: str,
    expected_cues: set[str] | None,
    expected_cast: list[str],
) -> None:
    cast = _trio_cast()
    assert lyrics_mod.section_singers(header) == expected_cues
    shot = _make_shot(0, 0.0, 3.0, section=header.strip("[]"))
    assert planner._section_singers_for_shot(shot, cast) == expected_cast


def test_resolve_shot_singers_preserves_trio_ensemble_under_single_cluster_diarization() -> None:
    cast = _trio_cast()
    voice_map = {"voice_1": "maya", "voice_2": "devon"}
    diar_v1 = _grid_analysis(
        2,
        bar_sec=3.0,
        sections=["Final Chorus: Maya, Devon and Kai"] * 2,
        vocal_turns=[VocalTurn(start=0.0, end=6.0, voice="voice_1", median_f0_hz=175.0)],
        polyphonic_windows=[TimeSpan(start=0.0, end=6.0)],
    )
    shot = _make_shot(0, 0.0, 3.0, section="Final Chorus: Maya, Devon and Kai")
    assert planner.resolve_shot_singers(shot, diar_v1, cast, voice_map) == [
        "maya",
        "devon",
        "kai",
    ]

    # 2-person named chorus overlapping polyphonic_windows also stays 2-singer ensemble.
    duet_shot = _make_shot(1, 3.0, 6.0, section="Chorus: Maya & Devon")
    assert planner.resolve_shot_singers(duet_shot, diar_v1, cast, voice_map) == [
        "maya",
        "devon",
    ]


# ---------------------------------------------------------------------------
# 2. "Every sung line" (max_lipsync_share=None / >= 0.90) & stacked multi-singer verses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_share", [None, 0.90, 0.95, 1.0])
def test_every_sung_line_preserves_trio_stacked_verses_and_ensemble_final_chorus(
    max_share: float | None,
) -> None:
    """3-vocalist rap/musical track with double-tracked verses + ensemble final chorus."""
    sections = (
        ["Verse 1: Maya"] * 4
        + ["Verse 2: Devon"] * 4
        + ["Verse 3: Kai"] * 4
        + ["Final Chorus: Maya, Devon and Kai"] * 4
    )
    # 75% of each solo verse has studio vocal doubles / hype ad-libs; final chorus is 100% ensemble.
    poly_windows = [
        TimeSpan(start=0.0, end=6.0),  # 3/4 of Verse 1
        TimeSpan(start=8.0, end=14.0),  # 3/4 of Verse 2
        TimeSpan(start=16.0, end=22.0),  # 3/4 of Verse 3
        TimeSpan(start=24.0, end=32.0),  # 4/4 of Final Chorus
    ]
    # Include diarization turns with single-cluster voice_1 bleeding into part of the final chorus
    # AND BOTH_VOICES on the rest, mirroring live Showcase diarizer outputs.
    vocal_turns = [
        VocalTurn(start=0.0, end=8.0, voice="voice_1", median_f0_hz=230.0),
        VocalTurn(start=8.0, end=16.0, voice="voice_2", median_f0_hz=125.0),
        VocalTurn(start=16.0, end=24.0, voice="voice_3", median_f0_hz=165.0),
        VocalTurn(start=24.0, end=28.0, voice="voice_1", median_f0_hz=225.0),
        VocalTurn(start=28.0, end=32.0, voice=BOTH_VOICES, median_f0_hz=None),
    ]
    analysis = _grid_analysis(
        16,
        bar_sec=2.0,
        sections=sections,
        vocal_turns=vocal_turns,
        polyphonic_windows=poly_windows,
    )
    manifest = Manifest(
        title="Posse Ensemble Test",
        duration=32.0,
        fps=24,
        characters=_trio_cast(),
        visual_bible=VisualBible(concept="Ensemble performance", style="Cinema", lighting="Neon"),
    )
    config = ProjectConfig(
        planning=PlanningConfig(max_lipsync_share=max_share, vocals="multi"),
        video=VideoConfig(min_clip_seconds=2.0, max_clip_seconds=2.0, cut_mode="bars"),
    )
    milestones: list[tuple[str, dict[str, Any]]] = []
    result = planner.direct_manifest_shots(
        manifest,
        config,
        analysis,
        _lyrics_from_sections(sections),
        "High-energy studio performance",
        llm=None,
        on_milestone=lambda k, p: milestones.append((k, dict(p))),
    )

    assert dict(milestones)["shot_planning"]["polyphonic_demoted"] == 0
    if max_share is None or max_share >= 1.0:
        assert all(s.type is ShotType.LIPSYNC for s in result.shots)
    else:
        # Thinning may trim 1-2 shots to stay near 0.90/0.95, never mass-demoting verses/choruses.
        lipsync_share = sum(s.duration for s in result.shots if s.type is ShotType.LIPSYNC) / 32.0
        assert lipsync_share >= max_share - 0.15
    final_chorus = [s for s in result.shots if s.section == "Final Chorus: Maya, Devon and Kai"]
    assert len(final_chorus) == 4
    for shot in final_chorus:
        assert shot.type is ShotType.LIPSYNC
        assert set(shot.singers) == {"maya", "devon", "kai"}


def test_every_sung_line_preserves_solo_choir_backed_pop_chorus_while_089_still_demotes() -> None:
    """Single-singer track with backing-harmony chorus: >= 0.90/None keeps chorus; 0.89 demotes."""
    sections = ["Verse 1"] * 4 + ["Chorus"] * 4 + ["Verse 2"] * 4
    analysis = _grid_analysis(
        12,
        bar_sec=2.0,
        sections=sections,
        polyphonic_windows=[TimeSpan(start=8.0, end=16.0)],
    )
    lyrics_text = _lyrics_from_sections(sections)

    for high_share in (None, 0.90):
        cfg_high = ProjectConfig(
            planning=PlanningConfig(max_lipsync_share=high_share),
            video=VideoConfig(min_clip_seconds=2.0, max_clip_seconds=2.0, cut_mode="bars"),
        )
        res_high = planner.build_manifest(
            cfg_high, analysis, lyrics_text, "Glossy stadium pop", llm=None
        )
        chorus_high = [s for s in res_high.shots if s.section == "Chorus"]
        assert chorus_high and all(s.type is ShotType.LIPSYNC for s in chorus_high)

    # Just below _HIGH_LIPSYNC_SHARE_BYPASS (0.89): localized backing-harmony chorus still demotes.
    cfg_below = ProjectConfig(
        planning=PlanningConfig(max_lipsync_share=0.89),
        video=VideoConfig(min_clip_seconds=2.0, max_clip_seconds=2.0, cut_mode="bars"),
    )
    res_below = planner.build_manifest(
        cfg_below, analysis, lyrics_text, "Glossy stadium pop", llm=None
    )
    chorus_below = [s for s in res_below.shots if s.section == "Chorus"]
    assert chorus_below and all(s.type is ShotType.PERFORMANCE for s in chorus_below)


# ---------------------------------------------------------------------------
# 3. Per-section stacked-vocal protection on multi-singer tracks (even on lower budgets!)
# ---------------------------------------------------------------------------


def test_per_section_stacked_verse_protected_while_isolated_duet_clash_demotes_on_low_budget() -> (
    None
):
    """On a multi-singer track with max_lipsync_share=0.65:
    - [Verse 1: Maya] has 3/4 shots (75% > 50%) with ad-lib/double polyphony -> PROTECTED
    - [Verse 2: Devon] has 1/4 shot (25% <= 50%) colliding with BOTH_VOICES -> ONLY THAT 1 DEMOTES
    - [Chorus: Maya & Devon] (explicit 2-singer chorus) -> PROTECTED as 2-singer LIPSYNC
    """
    sections = ["Verse 1: Maya"] * 4 + ["Verse 2: Devon"] * 4 + ["Chorus: Maya & Devon"] * 4
    # Solo sections: 8 shots (16s). Polyphonic solo: 3 in Verse 1 (6s) + 1 in Verse 2 (2s) = 8s
    # (exact 50.0% -> NOT > 50% track-wide), so per-section protection specifically rescues
    # Verse 1 (75%) while Verse 2's single colliding bar (25%) still demotes cleanly!
    vocal_turns = [
        VocalTurn(start=0.0, end=8.0, voice="voice_1", median_f0_hz=235.0),
        VocalTurn(start=8.0, end=14.0, voice="voice_2", median_f0_hz=120.0),
        VocalTurn(start=14.0, end=24.0, voice=BOTH_VOICES, median_f0_hz=None),
    ]
    poly_windows = [
        TimeSpan(start=0.0, end=6.0),  # 3/4 of Verse 1: Maya (stacked doubles/ad-libs)
        TimeSpan(start=14.0, end=24.0),  # last bar of Verse 2: Devon + Chorus
    ]
    analysis = _grid_analysis(
        12,
        bar_sec=2.0,
        sections=sections,
        vocal_turns=vocal_turns,
        polyphonic_windows=poly_windows,
    )
    cast = {
        "maya": Character(name="Maya", appearance="lead singer in cobalt coat"),
        "devon": Character(name="Devon", appearance="co-lead singer in charcoal jacket"),
    }
    manifest = Manifest(
        title="Mixed Stacked And Clash",
        duration=24.0,
        fps=24,
        characters=cast,
        visual_bible=VisualBible(concept="Dual vocal", style="Atmospheric film", lighting="Moody"),
    )
    config = ProjectConfig(
        planning=PlanningConfig(max_lipsync_share=0.65, vocals="multi"),
        video=VideoConfig(min_clip_seconds=2.0, max_clip_seconds=2.0, cut_mode="bars"),
    )
    milestones: list[tuple[str, dict[str, Any]]] = []
    result = planner.direct_manifest_shots(
        manifest,
        config,
        analysis,
        _lyrics_from_sections(sections),
        "Atmospheric dual vocal",
        llm=None,
        on_milestone=lambda k, p: milestones.append((k, dict(p))),
    )

    # Only the 1 colliding bar at the end of Verse 2 was polyphonically demoted (0 in Verse 1).
    assert dict(milestones)["shot_planning"]["polyphonic_demoted"] == 1

    verse1 = [s for s in result.shots if s.section == "Verse 1: Maya"]
    verse2 = [s for s in result.shots if s.section == "Verse 2: Devon"]
    chorus = [s for s in result.shots if s.section == "Chorus: Maya & Devon"]

    # Per-section stacked protection kept Verse 1 singing (no polyphonic wipeout).
    assert sum(1 for s in verse1 if s.type is ShotType.LIPSYNC) >= 2
    # Isolated colliding bar in Verse 2 still demoted cleanly to mouth-locked PERFORMANCE.
    assert verse2[-1].type is ShotType.PERFORMANCE and verse2[-1].lock_mouth is True

    # Direct pre-direction check confirms 0 Verse 1 shots and only Verse 2's colliding bar demote.
    direct_shots = [
        _make_shot(i, i * 2.0, (i + 1) * 2.0, section=sec) for i, sec in enumerate(sections)
    ]
    demoted, guard_active = planner._demote_polyphonic_solo_lipsync(
        direct_shots,
        analysis,
        cast,
        {"voice_1": "maya", "voice_2": "devon"},
        lyrics_text=_lyrics_from_sections(sections),
        max_lipsync_share=0.65,
    )
    assert guard_active is True
    assert demoted == 1
    assert all(s.type is ShotType.LIPSYNC for s in direct_shots[:4])
    assert all(s.type is ShotType.LIPSYNC for s in direct_shots[4:7])
    assert direct_shots[7].type is ShotType.PERFORMANCE and direct_shots[7].lock_mouth is True
    assert all(s.type is ShotType.LIPSYNC for s in direct_shots[8:12])

    # Explicit 2-singer chorus retains 2-singer LIPSYNC across its kept hook shots.
    chorus_lipsync = [s for s in chorus if s.type is ShotType.LIPSYNC]
    assert len(chorus_lipsync) >= 2
    assert all(set(s.singers) == {"maya", "devon"} for s in chorus_lipsync)


def test_multi_singer_track_level_stacked_vocals_protected_even_on_default_budget() -> None:
    """When >50% of solo LIPSYNC duration across a multi-singer track is double-tracked,
    stacked-vocal protection applies track-wide instead of being bypassed by multi-voice evidence.
    """
    sections = ["Verse 1: Maya"] * 4 + ["Verse 2: Devon"] * 4 + ["Chorus: Maya & Devon"] * 4
    vocal_turns = [
        VocalTurn(start=0.0, end=8.0, voice="voice_1", median_f0_hz=230.0),
        VocalTurn(start=8.0, end=16.0, voice="voice_2", median_f0_hz=125.0),
        VocalTurn(start=16.0, end=24.0, voice=BOTH_VOICES, median_f0_hz=None),
    ]
    # 75% of solo verses (6/8 shots) + 100% of chorus have studio doubles.
    poly_windows = [
        TimeSpan(start=0.0, end=6.0),
        TimeSpan(start=8.0, end=14.0),
        TimeSpan(start=16.0, end=24.0),
    ]
    analysis = _grid_analysis(
        12,
        bar_sec=2.0,
        sections=sections,
        vocal_turns=vocal_turns,
        polyphonic_windows=poly_windows,
    )
    cast = {
        "maya": Character(name="Maya", appearance="singer in silver vest"),
        "devon": Character(name="Devon", appearance="singer in dark trench"),
    }
    shots = [_make_shot(i, i * 2.0, (i + 1) * 2.0, section=sec) for i, sec in enumerate(sections)]
    demoted, guard_active = planner._demote_polyphonic_solo_lipsync(
        shots,
        analysis,
        cast,
        {"voice_1": "maya", "voice_2": "devon"},
        lyrics_text=_lyrics_from_sections(sections),
        max_lipsync_share=0.35,
    )
    assert demoted == 0
    assert guard_active is False
    assert all(s.type is ShotType.LIPSYNC for s in shots)


# ---------------------------------------------------------------------------
# 4. Post-direction backstop parity (direct _direct_shots & reconcile helper)
# ---------------------------------------------------------------------------


def test_direct_shots_backstop_honors_every_sung_line_stacked_sections_and_ensembles() -> None:
    sections = ["Verse 1: Maya"] * 3 + ["Final Chorus: Maya, Devon and Kai"] * 2
    analysis = _grid_analysis(
        5,
        bar_sec=2.0,
        sections=sections,
        vocal_turns=[
            VocalTurn(start=0.0, end=6.0, voice="voice_1", median_f0_hz=230.0),
            VocalTurn(start=6.0, end=10.0, voice=BOTH_VOICES, median_f0_hz=None),
        ],
        polyphonic_windows=[TimeSpan(start=0.0, end=10.0)],
    )
    shots = [_make_shot(i, i * 2.0, (i + 1) * 2.0, section=sec) for i, sec in enumerate(sections)]
    manifest = Manifest(
        title="Backstop Parity",
        duration=10.0,
        fps=24,
        characters=_trio_cast(),
        visual_bible=VisualBible(concept="Live trio", style="Cinema", lighting="Warm"),
        shots=shots,
    )
    cfg = ProjectConfig(
        planning=PlanningConfig(max_lipsync_share=None, vocals="multi"),
        video=VideoConfig(min_clip_seconds=2.0, max_clip_seconds=2.0, cut_mode="bars"),
    )
    backstop_demoted = planner._direct_shots(
        manifest,
        cfg,
        llm=None,
        analysis=analysis,
        voice_map={"voice_1": "maya", "voice_2": "devon"},
        solo_vocals=False,
        lyrics_text=_lyrics_from_sections(sections),
    )
    assert backstop_demoted == 0
    assert all(s.type is ShotType.LIPSYNC for s in manifest.shots)

    # Direct reconcile helper must also exempt explicit ensemble & stacked-section shots.
    for ensemble_header in ("Final Chorus: Maya, Devon and Kai", "Bridge: All"):
        ensemble_shot = _make_shot(0, 6.0, 8.0, section=ensemble_header)
        ensemble_shot.singers = ["maya"]  # even if only 1 lead is framed on camera!
        assert (
            planner.reconcile_polyphonic_solo_lipsync_shot(
                ensemble_shot,
                analysis=analysis,
                poly_spans=[TimeSpan(start=6.0, end=8.0)],
                has_other_lipsync=True,
                characters=_trio_cast(),
                solo_vocals=False,
            )
            is False
        )
        assert ensemble_shot.type is ShotType.LIPSYNC

    stacked_shot = _make_shot(1, 0.0, 2.0, section="Verse 1: Maya")
    stacked_shot.singers = ["maya"]
    assert (
        planner.reconcile_polyphonic_solo_lipsync_shot(
            stacked_shot,
            analysis=analysis,
            poly_spans=[TimeSpan(start=0.0, end=2.0)],
            has_other_lipsync=True,
            exempt_sections={"Verse 1: Maya"},
            characters=_trio_cast(),
            solo_vocals=False,
        )
        is False
    )
    assert stacked_shot.type is ShotType.LIPSYNC


def test_negative_boundary_genuine_two_lead_duet_clash_on_low_budget_still_demotes() -> None:
    """Negative boundary: non-stacked duet at max_lipsync_share=0.35 still demotes true clash."""
    sections = [
        "Verse 1: Maya",
        "Verse 1: Maya",
        "Bridge: Maya",  # 1-shot colliding section where BOTH_VOICES overlap!
        "Verse 2: Devon",
        "Verse 2: Devon",
        "Chorus: Maya & Devon",
    ]
    vocal_turns = [
        VocalTurn(start=0.0, end=4.0, voice="voice_1", median_f0_hz=235.0),
        VocalTurn(start=4.0, end=6.0, voice=BOTH_VOICES, median_f0_hz=None),
        VocalTurn(start=6.0, end=10.0, voice="voice_2", median_f0_hz=120.0),
        VocalTurn(start=10.0, end=12.0, voice=BOTH_VOICES, median_f0_hz=None),
    ]
    analysis = _grid_analysis(
        6,
        bar_sec=2.0,
        sections=sections,
        vocal_turns=vocal_turns,
        polyphonic_windows=[TimeSpan(start=4.0, end=6.0), TimeSpan(start=10.0, end=12.0)],
    )
    cast = {
        "maya": Character(name="Maya", appearance="singer in olive coat"),
        "devon": Character(name="Devon", appearance="singer in navy sweater"),
    }
    shots = [_make_shot(i, i * 2.0, (i + 1) * 2.0, section=sec) for i, sec in enumerate(sections)]
    demoted, guard_active = planner._demote_polyphonic_solo_lipsync(
        shots,
        analysis,
        cast,
        {"voice_1": "maya", "voice_2": "devon"},
        lyrics_text=_lyrics_from_sections(sections),
        max_lipsync_share=0.35,
    )
    assert guard_active is True
    assert demoted == 1
    assert shots[2].type is ShotType.PERFORMANCE and shots[2].lock_mouth is True
    assert shots[5].type is ShotType.LIPSYNC  # explicit 2-singer chorus preserved


def test_negative_boundary_solo_cast_choir_chorus_still_demotes_on_low_budget() -> None:
    """With 1 cast character on a low budget, '[Chorus: Choir]' cannot frame a cast ensemble."""
    sections = ["Verse 1"] * 4 + ["Chorus: Choir"] * 2 + ["Verse 2"] * 4
    analysis = _grid_analysis(
        10,
        bar_sec=2.0,
        sections=sections,
        polyphonic_windows=[TimeSpan(start=8.0, end=12.0)],
    )
    solo_cast = {"maya": Character(name="Maya", appearance="solo indie vocalist in black denim")}
    shots = [_make_shot(i, i * 2.0, (i + 1) * 2.0, section=sec) for i, sec in enumerate(sections)]
    demoted, guard_active = planner._demote_polyphonic_solo_lipsync(
        shots,
        analysis,
        solo_cast,
        lyrics_text=_lyrics_from_sections(sections),
        max_lipsync_share=0.35,
    )
    assert guard_active is True
    assert demoted == 2
    assert all(s.type is ShotType.PERFORMANCE and s.lock_mouth for s in shots[4:6])


@pytest.mark.parametrize("ensemble_header", ["Chorus: Choir", "Chorus: All"])
def test_negative_boundary_solo_artist_empty_characters_choir_chorus_demotes_via_build_manifest(
    ensemble_header: str,
) -> None:
    """Single-artist manifests leave ``manifest.characters == {}``; choir/all choruses must
    still demote to mouth-locked PERFORMANCE on low budgets instead of hitting ensemble bypass.
    """
    sections = ["Verse 1"] * 4 + [ensemble_header] * 2 + ["Verse 2"] * 4
    analysis = _grid_analysis(
        10,
        bar_sec=2.0,
        sections=sections,
        polyphonic_windows=[TimeSpan(start=8.0, end=12.0)],
    )
    cfg = ProjectConfig(
        planning=PlanningConfig(max_lipsync_share=0.35),
        video=VideoConfig(min_clip_seconds=2.0, max_clip_seconds=2.0, cut_mode="bars"),
    )
    manifest = planner.build_manifest(
        cfg, analysis, _lyrics_from_sections(sections), "Intimate solo acoustic session", llm=None
    )
    assert manifest.characters == {}
    choir_shots = [s for s in manifest.shots if s.section == ensemble_header]
    assert len(choir_shots) == 2
    assert all(s.type is ShotType.PERFORMANCE and s.lock_mouth is True for s in choir_shots)

    # Backstop reconcile must also demote when characters={} (single-artist manifest).
    backstop_shot = _make_shot(4, 8.0, 10.0, section=ensemble_header)
    assert (
        planner.reconcile_polyphonic_solo_lipsync_shot(
            backstop_shot,
            analysis=analysis,
            poly_spans=[TimeSpan(start=8.0, end=12.0)],
            has_other_lipsync=True,
            characters={},
            solo_vocals=False,
        )
        is True
    )
    assert backstop_shot.type is ShotType.PERFORMANCE and backstop_shot.lock_mouth is True


@pytest.mark.parametrize(
    "header",
    ["Instrumental: Maya, Devon and Kai", "Interlude: Maya & Devon"],
)
def test_negative_boundary_instrumental_header_with_multiple_cast_names_not_ensemble(
    header: str,
) -> None:
    """Instrumental/interlude headers mentioning multiple cast names must not count as ensembles."""
    cast = _trio_cast()
    assert planner._section_named_singers(header, cast) == []
    assert planner._is_explicit_ensemble_section(header, cast) is False
    # Non-instrumental possessive label with performance note still resolves via fallback.
    assert planner._section_named_singers("Maya's Verse: softly", cast) == ["maya"]


@pytest.mark.parametrize(
    "header", ["Verse: Maya, Live", "Verse 2: Maya, Acoustic", "Hook: Devon, Reprise"]
)
def test_capitalised_performance_note_is_not_a_second_ensemble_singer(header: str) -> None:
    """A capitalised note after one named singer must not make a solo section an ensemble."""
    cast = _trio_cast()
    assert planner._is_explicit_ensemble_section(header, cast) is False
    assert planner._is_explicit_ensemble_section("Chorus: Maya, Devon and Kai", cast) is True
    assert planner._is_explicit_ensemble_section("Final Chorus: All", cast) is True
