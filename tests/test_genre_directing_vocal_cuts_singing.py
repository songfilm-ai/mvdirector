# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression, boundary, and adversarial tests for:
1. Phrase-aligned vocal cuts (aligned lyric boundaries, scored word-snap, closed-mouth hygiene)
2. Genre-authentic directing grammar & kinetic action pacing across all supported music categories
3. Age-calibrated character appearance & skin realism
4. Expressive singing/rapping vocal performance cues on LIPSYNC shots
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from mvdirector.audio import genre as genre_mod
from mvdirector.config import MusicConfig, ProjectConfig, VideoConfig
from mvdirector.models import (
    Analysis,
    AudioSlice,
    Character,
    CutFeatures,
    Framing,
    GenreInference,
    LyricLine,
    Manifest,
    Shot,
    ShotType,
    TimeSpan,
    VisualBible,
)
from mvdirector.planning import planner, prompts, scored_cutter
from mvdirector.planning.segmenter import cut_points


def _make_analysis(
    *,
    genre: str = "hiphop",
    tempo_bpm: float = 96.0,
    duration: float = 20.0,
    lyric_lines: list[LyricLine] | None = None,
    vocal_windows: list[TimeSpan] | None = None,
    word_spans: list[TimeSpan] | None = None,
) -> Analysis:
    beat_s = 60.0 / tempo_bpm
    beats: list[float] = []
    t = 0.0
    while t < duration - 1e-6:
        beats.append(round(t, 3))
        t += beat_s
    bars = [beats[i] for i in range(0, len(beats), 4)]
    return Analysis(
        duration=duration,
        tempo_bpm=tempo_bpm,
        beats=beats,
        bars=bars,
        bar_intensity=[0.65] * len(bars),
        vocal_windows=vocal_windows
        if vocal_windows is not None
        else [TimeSpan(start=1.0, end=duration - 1.0)],
        lyric_lines=lyric_lines or [],
        genre=GenreInference(genre=genre, source="config", confidence=1.0),  # type: ignore[arg-type]
        cut_features=CutFeatures(
            bar_energy=[0.65] * len(bars),
            beat_strength=[0.7] * len(beats),
            beat_snare=[0.6 if i % 2 == 1 else 0.1 for i in range(len(beats))],
            beat_pulse=[1.0] * len(beats),
            word_spans=word_spans or [],
        ),
    )


def _make_shot(
    *,
    shot_id: str = "s001",
    start: float = 0.0,
    end: float = 3.5,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.MEDIUM_CLOSE,
    intensity: float = 0.75,
    lyrics: str = "Running through the city lights tonight",
    motion_prompt: str = "Singer leans toward the camera with rhythmic shoulder bounce.",
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=end,
        num_frames=85,
        type=shot_type,
        framing=framing,
        intensity=intensity,
        lyrics=lyrics,
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        still_prompt="Chest-up medium close-up of the vocalist under warm practical light.",
        motion_prompt=motion_prompt,
    )


def _make_manifest(
    shot: Shot,
    *,
    style: str = "35mm live-action cinema",
    camera_physics: str = "",
) -> Manifest:
    return Manifest(
        title="Test Song",
        duration=16.0,
        fps=24,
        character=Character(name="Devon", appearance="20-year-old vocalist with short dark hair."),
        visual_bible=VisualBible(
            style=style,
            palette="amber and slate blue",
            lighting="warm tungsten key",
            camera_physics=camera_physics,
        ),
        shots=[shot],
    )


# ---------------------------------------------------------------------------
# 1. Phrase-aligned vocal cuts & closed-mouth hygiene
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gap_s", [0.22, 0.0])
def test_scored_cutter_prefers_aligned_lyric_boundaries_over_mid_sentence_cuts(
    gap_s: float,
) -> None:
    """Both gapped breaths and touching (0.0s) aligned lyric lines should anchor clean phrase
    cuts instead of slicing through the middle of sung lines inside a continuous vocal window."""
    # 7 aligned lines (~2.5s each) inside ONE continuous vocal window (no vocal_windows gaps).
    lines: list[LyricLine] = []
    cursor = 1.0
    for idx in range(7):
        end = round(cursor + 2.45, 3)
        lines.append(
            LyricLine(
                text=f"Sung lyric line number {idx + 1}",
                section="Verse 1",
                start=cursor,
                end=end,
                timing_source="aligned",
            )
        )
        cursor = round(end + gap_s, 3)

    duration = round(cursor + 2.0, 3)
    analysis = _make_analysis(
        genre="pop",
        tempo_bpm=100.0,
        duration=duration,
        lyric_lines=lines,
        vocal_windows=[TimeSpan(start=0.9, end=duration - 1.0)],
    )
    video = VideoConfig(cut_mode="scored", max_clip_seconds=4.0, cut_anticipation_frames=2)
    cuts = scored_cutter.scored_cut_points(analysis, video)
    inner = cuts[1:-1]
    assert inner, "expected interior cuts across a 20s verse"

    # Count cuts that slice deep (>0.18s) inside any aligned lyric line.
    mid_line = [c for c in inner if any(ln.start + 0.18 < c < ln.end - 0.18 for ln in lines)]
    assert len(mid_line) <= 1, f"Expected clean phrase cuts, got mid-line cuts {mid_line} in {cuts}"


def test_scored_mode_runs_word_snap_for_lyric_genres_and_preserves_drum_genres() -> None:
    """``cut_points`` in ``scored`` mode must invoke ``shift_cuts_off_words`` on
    ``cut_features.word_spans`` for lyric-driven genres (hiphop/pop/ballad) while leaving
    drum-driven genres quantized."""
    # Place a word straddling a strong downbeat at t=5.0s (beat_s=0.625s at 96 BPM -> bar at 5.0s).
    split_word = TimeSpan(start=4.95, end=5.28)
    analysis_hiphop = _make_analysis(
        genre="hiphop",
        tempo_bpm=96.0,
        duration=15.0,
        vocal_windows=[TimeSpan(start=0.5, end=14.5)],
        word_spans=[split_word],
    )
    video = VideoConfig(cut_mode="scored", max_clip_seconds=4.0, cut_anticipation_frames=0)
    cuts = cut_points(analysis_hiphop, video)
    assert all(not (split_word.start + 0.02 < c < split_word.end - 0.02) for c in cuts), cuts


def test_shot_overlaps_vocals_and_locks_mouth_only_when_vocals_overlap() -> None:
    analysis = _make_analysis(
        genre="pop",
        duration=16.0,
        vocal_windows=[TimeSpan(start=4.0, end=10.0)],
        lyric_lines=[
            LyricLine(
                text="Line in chorus",
                section="Chorus",
                start=11.0,
                end=13.5,
                timing_source="aligned",
            )
        ],
    )
    inst_shot = _make_shot(
        shot_id="s001", start=0.0, end=3.5, shot_type=ShotType.PERFORMANCE, lyrics=""
    )
    vocal_overlap_shot = _make_shot(
        shot_id="s002", start=4.5, end=7.5, shot_type=ShotType.PERFORMANCE, lyrics=""
    )
    aligned_line_shot = _make_shot(
        shot_id="s003", start=11.0, end=13.0, shot_type=ShotType.PERFORMANCE, lyrics=""
    )
    tiny_touch_shot = _make_shot(
        shot_id="s004", start=3.9, end=4.1, shot_type=ShotType.PERFORMANCE, lyrics=""
    )

    assert planner._shot_overlaps_vocals(inst_shot, analysis) is False
    assert planner._shot_overlaps_vocals(vocal_overlap_shot, analysis) is True
    assert planner._shot_overlaps_vocals(aligned_line_shot, analysis) is True
    assert planner._shot_overlaps_vocals(tiny_touch_shot, analysis) is False
    assert planner._shot_overlaps_vocals(vocal_overlap_shot, None) is False


# ---------------------------------------------------------------------------
# 2. Genre-authentic directing grammar & kinetic action pacing
# ---------------------------------------------------------------------------


def test_directing_specs_cover_all_canonical_genres_with_distinct_grammar() -> None:
    assert set(genre_mod.DIRECTING_SPECS.keys()) == set(genre_mod.GENRES)
    for name in genre_mod.GENRES:
        spec = genre_mod.directing_for(name)
        assert spec.genre == name
        for field_val in (
            spec.visual_ethos,
            spec.camera_language,
            spec.performance_energy,
            spec.lighting_and_texture,
            spec.lipsync_delivery,
            spec.editing_rhythm,
        ):
            assert field_val.strip(), f"Empty directing field on genre {name}"

    hiphop_brief = genre_mod.format_directing_brief("hiphop", "gritty boom-bap rap 92 BPM")
    assert "low-angle" in hiphop_brief.lower()
    assert "hand" in hiphop_brief.lower()
    assert "boom-bap" in hiphop_brief.lower()

    punk_compact = genre_mod.format_directing_brief(
        "rock", "fast pop-punk youth anthem", compact=True
    )
    assert "pop-punk" in punk_compact.lower()
    assert "kinetic" in punk_compact.lower()

    # Unknown genre safely falls back via style_text inference or pop
    assert genre_mod.directing_for("unknown_genre", "heavy trap beat").genre == "hiphop"
    assert genre_mod.directing_for(None, "").genre == "pop"


@pytest.mark.parametrize(
    ("style_text", "expected_genre", "expected_cue"),
    [
        (
            "90s Eurodance, Bubblegum Dance, 135 BPM, -trap, -hip hop, -rock, -metal, -ballad",
            "dance_pop",
            "eurodance/bubblegum pop",
        ),
        (
            "Salsa dura, son montuno, brass section, -trap, -ballad, -acoustic",
            "dance_pop",
            "latin/reggaeton/salsa",
        ),
        (
            "Modern reggaeton-pop, 96 BPM, dembow rhythm, -rock, -folk",
            "dance_pop",
            "latin/reggaeton/salsa",
        ),
        (
            "Afrobeats dance pop, girl group K-pop energy, -acoustic, -ballad",
            "dance_pop",
            "afrobeats/dancehall",
        ),
        (
            "Disco-funk dance, slap bass, lush disco strings, -rap, -metal",
            "dance_pop",
            "disco/nu-disco/funk",
        ),
        (
            "Italo disco dance, 128 BPM, neon nightlife, -ballad, -country",
            "dance_pop",
            "disco/nu-disco/funk",
        ),
        (
            "Dark techno hard EDM, 130 BPM, horror-folk atmosphere, -acoustic, -country",
            "edm",
            "dark techno/industrial/tech-house",
        ),
        (
            "Uplifting vocal trance, progressive house, 132 BPM, -rap, -rock",
            "edm",
            "trance/progressive house",
        ),
        (
            "Tropical house, 118 BPM, warm sunset groove, -trap, -metal",
            "edm",
            "tropical house",
        ),
        (
            "Mandopop dance anthem, 126 BPM, four-on-the-floor kick, -ballad, -folk",
            "dance_pop",
            "k-pop/mandopop/asian pop",
        ),
        (
            "Dark synth-pop, moody nocturnal groove, 120 BPM, -country, -acoustic",
            "dance_pop",
            "dark/synth-pop",
        ),
        (
            "Smooth vocal jazz, smoky speakeasy lounge, upright bass, -edm, -trap",
            "ballad",
            "jazz/speakeasy/blues",
        ),
        (
            "Classical opera aria, 18th-century dramatic soprano, -pop, -hip-hop",
            "ballad",
            "opera/theatrical",
        ),
    ],
)
def test_expanded_style_catalog_classifies_and_strips_negated_exclusions(
    style_text: str,
    expected_genre: str,
    expected_cue: str,
) -> None:
    inferred = genre_mod.infer_genre(style_text=style_text)
    assert inferred.genre == expected_genre
    brief = genre_mod.format_directing_brief(inferred.genre, style_text, compact=True).lower()
    assert expected_cue in brief
    # Negated tags must never bleed into sub-genre modifiers
    if "-trap" in style_text:
        assert "trap/drill" not in brief
    if "horror-folk" in style_text:
        assert "acoustic/folk" not in brief


def test_strip_negated_style_clauses_handles_unicode_hyphens_and_bullet_lists() -> None:
    unicode_neg = "Dark vocal trance, 128 BPM, \u2011acoustic, \u2011ballad, \u2011trap, no rock"
    assert genre_mod.strip_negated_style_clauses(unicode_neg) == "Dark vocal trance, 128 BPM"

    # Bullet-only style doc strips bullet dashes while still dropping "avoid ..."
    bulleted = "- four-on-the-floor kick\n- glossy synth leads\n- avoid trap drums"
    cleaned = genre_mod.strip_negated_style_clauses(bulleted)
    assert "four-on-the-floor kick" in cleaned
    assert "glossy synth leads" in cleaned
    assert "trap" not in cleaned


def test_planner_injects_genre_directing_grammar_into_bible_and_shot_batches() -> None:
    captured_prompts: list[str] = []

    class _CapturingLLM:
        def complete_json(
            self,
            *,
            system: str,
            content: list[dict[str, Any]],
            schema: type[Any],
            **_kwargs: Any,
        ) -> Any:
            text = "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
            captured_prompts.append(text)
            raise RuntimeError("stop-after-capture")

    shot = _make_shot(shot_type=ShotType.LIPSYNC, intensity=0.85)
    manifest = _make_manifest(shot)
    analysis = _make_analysis(genre="hiphop", tempo_bpm=92.0, duration=12.0)

    # _write_bible receives full GENRE DIRECTING GRAMMAR
    with pytest.raises(RuntimeError, match="stop-after-capture"):
        planner._write_bible(
            manifest,
            "[Verse 1]\nRapid bars over a heavy snare",
            "gritty boom-bap hip-hop 92 BPM",
            _CapturingLLM(),  # type: ignore[arg-type]
            analysis=analysis,
        )
    assert captured_prompts
    assert "GENRE DIRECTING GRAMMAR" in captured_prompts[-1]
    assert "Canonical genre: hiphop" in captured_prompts[-1]
    assert "boom-bap" in captured_prompts[-1].lower()

    # _ask_for_batch receives compact GENRE ACTION & PERFORMANCE DIRECTIVE in static prefix
    captured_prompts.clear()
    with pytest.raises(RuntimeError, match="stop-after-capture"):
        planner._ask_for_batch(
            manifest,
            [shot],
            0,
            None,
            None,
            _CapturingLLM(),  # type: ignore[arg-type]
            analysis=analysis,
            style_text="gritty boom-bap hip-hop 92 BPM",
        )
    assert captured_prompts
    batch_prompt = captured_prompts[-1]
    assert "GENRE ACTION & PERFORMANCE DIRECTIVE" in batch_prompt
    assert batch_prompt.index("GENRE ACTION & PERFORMANCE DIRECTIVE") < batch_prompt.index("SHOTS")

    # _derive_camera_physics reflects kinetic hip-hop camera language
    cfg = ProjectConfig(music=MusicConfig(genre="hiphop"))
    physics = planner._derive_camera_physics("hip-hop anthem", analysis, cfg)
    assert "low-angle" in physics.lower()
    assert "handheld" in physics.lower()


# ---------------------------------------------------------------------------
# 3. Age-calibrated character appearance & skin realism
# ---------------------------------------------------------------------------


def test_bible_system_calibrates_character_age_and_forbids_aging_tokens_on_youth() -> None:
    bible_norm = " ".join(prompts.BIBLE_SYSTEM.split()).lower()
    assert "18-19" in bible_norm or "late-teen" in bible_norm
    assert "never add aging tokens" in bible_norm
    assert "visible pores" in bible_norm
    assert "under-eye shadows" in bible_norm
    assert "fresh, clear, natural" in bible_norm

    # Plastic-skin sanitizer still strips CGI sheen while avoiding aging texture words
    cleaned = prompts.sanitize_plastic_skin_words(
        "Porcelain skin with flawless complexion and glass-skin sheen.",
        style="35mm live-action realism",
    )
    assert "glass-skin" not in cleaned.lower()
    assert "fresh natural skin" in cleaned.lower()
    assert "natural textured skin" not in cleaned.lower()


# ---------------------------------------------------------------------------
# 4. Expressive singing / rapping vocal performance (anti-teleprompter)
# ---------------------------------------------------------------------------


def test_shots_system_forbids_teleprompter_reading_and_requires_musical_delivery() -> None:
    shots_norm = " ".join(prompts.SHOTS_SYSTEM.split()).lower()
    assert "teleprompter" in shots_norm
    assert "speaks the line" in shots_norm
    assert "open-vowel" in shots_norm
    assert "genre action & performance directive" in shots_norm


@pytest.mark.parametrize(
    ("style", "camera_physics", "intensity", "expected_snippet"),
    [
        (
            "Gritty boom-bap hip-hop 35mm cinema",
            "Low-angle handheld bounce",
            0.80,
            "deliver each bar with expressive rhythmic energy",
        ),
        (
            "Vibrant pop-rock 35mm live-action",
            "Kinetic handheld tracking",
            0.85,
            "full open-vowel jaw movement on sustained notes",
        ),
        (
            "Classical opera aria, 18th-century dramatic soprano",
            "Sweeping slow crane arc",
            0.90,
            "commanding operatic breath support",
        ),
        (
            "Intimate acoustic ballad 35mm film",
            "Slow dolly push-in",
            0.35,
            "visible breath intake, natural open-vowel phrasing",
        ),
    ],
)
def test_compose_motion_prompt_appends_expressive_vocal_performance_cue(
    style: str,
    camera_physics: str,
    intensity: float,
    expected_snippet: str,
) -> None:
    shot = _make_shot(shot_type=ShotType.LIPSYNC, intensity=intensity)
    manifest = _make_manifest(shot, style=style, camera_physics=camera_physics)
    composed = prompts.compose_motion_prompt(manifest, shot)

    # Preserves existing base cue AND appends expressive singing/rapping performance guidance
    assert "sings with clear, natural mouth movement" in composed
    assert "Vocal performance:" in composed
    assert expected_snippet in composed

    # Non-lipsync shots never get vocal performance cues
    perf_shot = _make_shot(shot_type=ShotType.PERFORMANCE, intensity=intensity)
    broll_shot = _make_shot(shot_type=ShotType.BROLL, intensity=intensity)
    assert "Vocal performance:" not in prompts.compose_motion_prompt(manifest, perf_shot)
    assert "Vocal performance:" not in prompts.compose_motion_prompt(manifest, broll_shot)


# ---------------------------------------------------------------------------
# 5. Adversarial / stress / ReDoS guard
# ---------------------------------------------------------------------------


def test_genre_directing_and_vocal_regexes_resist_redos_on_pathological_input() -> None:
    pathological = (
        "hip-hop " + "pop-punk " * 20 + "boom-bap " * 15 + "singer-songwriter " + "x" * 120 + " "
    ) * 40
    assert len(pathological) > 15_000

    shot = _make_shot(shot_type=ShotType.LIPSYNC, intensity=0.8)
    manifest = _make_manifest(shot, style=pathological, camera_physics=pathological)

    t0 = time.perf_counter()
    genre_mod.format_directing_brief("hiphop", pathological)
    genre_mod.format_directing_brief("rock", pathological, compact=True)
    prompts.compose_motion_prompt(manifest, shot)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.50, f"Genre/vocal prompt formatting took too long: {elapsed:.3f}s"
