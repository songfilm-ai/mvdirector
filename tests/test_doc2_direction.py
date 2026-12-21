# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit and integration tests for Doc 2 direction and planning (M3)."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from mvdirector.audio import stem_autopsy as sa
from mvdirector.config import ProjectConfig
from mvdirector.errors import LLMError
from mvdirector.llm.base import LLMClient
from mvdirector.models import (
    Analysis,
    BlindGutProfile,
    CutFeatures,
    EmotionalGravityAnchor,
    FatigueZone,
    Framing,
    LyricLine,
    Manifest,
    PhysicalTemperature,
    SectionBeat,
    SetupBlueprintSlot,
    Shot,
    ShotType,
    SongInterpretation,
    StemAutopsyEvent,
    StemAutopsyReport,
    TimeSpan,
    VideoStyle,
    VisualBible,
    VocalTurn,
)
from mvdirector.planning import prompts, scored_cutter
from mvdirector.planning.planner import (
    AudioListeningNotes,
    BibleReply,
    CharacterReply,
    SectionBeatReply,
    SetReply,
    SetupBlueprintReply,
    ShotBatchReply,
    ShotCreative,
    SongInterpretationReply,
    WardrobeReply,
    _default_setup_for_section,
    _enforce_section_scale_progression,
    _scrub_literal_traps,
    build_manifest,
)


def _beats_bars(duration: float, bpm: float = 120.0) -> tuple[list[float], list[float]]:
    beat_s = 60.0 / bpm
    beats: list[float] = []
    t = 0.0
    while t < duration - 1e-6:
        beats.append(round(t, 3))
        t += beat_s
    return beats, beats[::4]


def _make_analysis(
    *,
    duration: float = 112.0,
    bpm: float = 120.0,
    with_sections: bool = True,
    with_cut_features: bool = True,
    with_blind_gut: bool = True,
    with_stem_autopsy: bool = True,
    fatigue_severity: float = 0.85,
    fatigue_span: tuple[float, float] = (64.0, 84.0),
) -> Analysis:
    beats, bars = _beats_bars(duration, bpm)
    bar_intensity = [0.35 if b < 40.0 else (0.85 if b < 64.0 else 0.72) for b in bars]
    lyric_lines: list[LyricLine] = []
    vocal_windows: list[TimeSpan] = []
    if with_sections and duration >= 90.0:
        sections = [
            ("Intro", 0.0, 16.0, "static hum behind the glass"),
            ("Verse 1", 16.0, 40.0, "Hold the static until the glass gives way"),
            ("Chorus 1", 40.0, 64.0, "We count the seconds in neon shadow"),
            ("Verse 2", 64.0, 88.0, "driving through the rain in empty lanes"),
            ("Bridge", 88.0, 100.0, "Nobody answers when the siren fades"),
            ("Final Chorus", 100.0, duration, "Hold the static until the glass gives way"),
        ]
        for sec, s0, s1, txt in sections:
            if sec != "Intro":
                vocal_windows.append(TimeSpan(start=s0, end=min(duration, s1)))
                lyric_lines.append(
                    LyricLine(
                        text=txt,
                        section=sec,
                        start=s0,
                        end=min(duration, s1),
                        timing_source="aligned",
                    )
                )
    elif with_sections:
        vocal_windows = [TimeSpan(start=4.0, end=max(6.0, duration - 4.0))]
        lyric_lines = [
            LyricLine(
                text="Hold the static until the glass gives way",
                section="Verse 1",
                start=4.0,
                end=max(6.0, duration - 4.0),
                timing_source="aligned",
            )
        ]

    cut_features = None
    if with_cut_features:
        slopes = [0.0] + [bar_intensity[i] - bar_intensity[i - 1] for i in range(1, len(bars))]
        cut_features = CutFeatures(
            bar_energy=bar_intensity,
            bar_energy_slope=slopes,
            bar_onset_density=[0.4 for _ in bars],
            beat_strength=[0.8 for _ in beats],
            beat_snare=[0.5 for _ in beats],
            novelty_boundaries=[16.0, 40.0, 64.0, 88.0, 100.0] if duration >= 102.0 else [4.0],
            drum_mutes=[TimeSpan(start=90.0, end=94.0)] if duration >= 96.0 else [],
            bass_entries=[40.0, 100.0] if duration >= 102.0 else [8.0],
            chord_changes=[42.0, 92.0] if duration >= 96.0 else [10.0],
            build_spans=[TimeSpan(start=36.0, end=40.0)] if duration >= 42.0 else [],
        )

    blind_gut = None
    if with_blind_gut:
        fz_s, fz_e = fatigue_span
        fz = (
            [
                FatigueZone(
                    start_sec=fz_s,
                    end_sec=min(duration, fz_e),
                    severity=fatigue_severity,
                    cause="high_ssm_repetition_low_spectral_flux",
                    director_flag="requires_visual_escalation_or_perspective_flip",
                )
            ]
            if fz_e <= duration
            else []
        )
        blind_gut = BlindGutProfile(
            duration_sec=duration,
            physical_temperature=PhysicalTemperature(
                sensory_coordinates={
                    "temperature_warm_to_cold": 0.4,
                    "space_dry_to_wet": 0.5,
                    "texture_glossy_to_gritty": 0.2,
                    "scale_intimate_to_massive": 0.6,
                }
            ),
            emotional_gravity_anchors=[
                EmotionalGravityAnchor(
                    timestamp_sec=min(duration - 1.0, 48.0),
                    prominence_z=2.6,
                    primary_drivers=["loudness_surge"],
                    role="primary_spine",
                )
            ],
            fatigue_zones=fz,
        )

    stem_autopsy = None
    if with_stem_autopsy and duration >= 96.0:
        events = [
            StemAutopsyEvent(
                event_id="evt_breath",
                stem="vocals",
                type="vocal_breath_intake",
                audio_start_sec=15.8,
                audio_end_sec=16.05,
                visual_trigger_sec=15.7167,
                director_cue="push_tight_closeup",
                layer="performance_and_framing",
                editorial_lock=False,
            ),
            StemAutopsyEvent(
                event_id="evt_bass",
                stem="bass",
                type="sub_bass_impact",
                audio_start_sec=40.0,
                audio_end_sec=48.0,
                visual_trigger_sec=39.9167,
                director_cue="low_angle_wide_lens_dolly_push",
                layer="camera_weight_and_lens",
                editorial_lock=False,
            ),
            StemAutopsyEvent(
                event_id="evt_ostinato",
                stem="harmony_fx",
                type="harmonic_ostinato_entry",
                audio_start_sec=66.0,
                audio_end_sec=82.0,
                visual_trigger_sec=66.0,
                director_cue="internal_frame_motion_or_light_flicker",
                layer="lighting_and_atmosphere",
                editorial_lock=False,
                fatigue_override=fatigue_severity > 0.70,
            ),
            StemAutopsyEvent(
                event_id="evt_drop",
                stem="drums",
                type="drum_dropout_void",
                audio_start_sec=90.0,
                audio_end_sec=94.0,
                visual_trigger_sec=89.9167,
                director_cue="suppress_cuts_enforce_camera_glide",
                layer="edit_cadence",
                editorial_lock=True,
            ),
            StemAutopsyEvent(
                event_id="evt_vuln",
                stem="vocals",
                type="vocal_vulnerability_peak",
                audio_start_sec=92.0,
                audio_end_sec=96.0,
                visual_trigger_sec=91.9167,
                director_cue="lock_unbroken_eyeline",
                layer="performance_and_framing",
                editorial_lock=True,
            ),
            StemAutopsyEvent(
                event_id="evt_pivot",
                stem="harmony_fx",
                type="harmonic_pivot_cue",
                audio_start_sec=92.0,
                audio_end_sec=95.0,
                visual_trigger_sec=91.9167,
                director_cue="color_temperature_or_lighting_setup_shift",
                layer="lighting_and_atmosphere",
                editorial_lock=False,
            ),
        ]
        stem_autopsy = StemAutopsyReport(
            track_id="doc2_test",
            bpm=bpm,
            target_fps=24,
            pre_beat_anticipation_frames=2,
            events=events,
            fatigue_override_zones=list(blind_gut.fatigue_zones) if blind_gut else [],
        )

    return Analysis(
        duration=duration,
        tempo_bpm=bpm,
        beats=beats,
        bars=bars,
        bar_intensity=bar_intensity,
        vocal_windows=vocal_windows,
        lyric_lines=lyric_lines,
        cut_features=cut_features,
        blind_gut=blind_gut,
        stem_autopsy=stem_autopsy,
    )


class _StubDoc2LLM:
    def __init__(self, bible_payload: dict[str, Any], *, allow_cuts: bool = False) -> None:
        self.bible_payload = bible_payload
        self.allow_cuts = allow_cuts
        self.calls: list[tuple[str, str, str]] = []

    def complete_json(
        self, *, system: str, content: list[dict[str, Any]], schema: type[Any]
    ) -> Any:
        prompt_text = "\n".join(str(b.get("text", "")) for b in content)
        self.calls.append((schema.__name__, system, prompt_text))
        if schema is BibleReply:
            return BibleReply.model_validate(self.bible_payload)
        assert schema is ShotBatchReply
        shots: list[ShotCreative] = []
        for line in prompt_text.splitlines():
            m_id = re.search(r"- id=(s\d+)", line)
            if not m_id:
                continue
            sid = m_id.group(1)
            m_type = re.search(r"type=(lipsync|performance|broll)", line)
            stype = ShotType(m_type.group(1)) if m_type else ShotType.BROLL
            shots.append(
                ShotCreative(
                    id=sid,
                    type=stype,
                    framing=Framing.CLOSE_UP,
                    setting="Hallway",
                    still_prompt=f"Frame {sid}, driving through the rain at midnight.",
                    motion_prompt="Steady camera push.",
                    allow_cuts=self.allow_cuts,
                    visual_setup="E" if "burn" in self.bible_payload.get("style", "") else "",
                )
            )
        return ShotBatchReply(shots=shots)


def test_doc2_models_strict_validation_and_defaults() -> None:
    slot = SetupBlueprintSlot(setup=" A ", section="Intro", start_sec=0.0, end_sec=16.0, energy=4)
    assert slot.setup == "A"
    with pytest.raises(ValidationError):
        SetupBlueprintSlot(setup="   ")
    with pytest.raises(ValidationError):
        SetupBlueprintSlot(setup="A", start_sec=10.0, end_sec=5.0)
    with pytest.raises(ValidationError):
        SetupBlueprintSlot(setup="A", energy=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SetupBlueprintSlot(setup="A", energy=float("nan"))

    with pytest.raises(ValidationError):
        SectionBeat(section="Verse 1", target_asl_sec=0.0)
    with pytest.raises(ValidationError):
        SectionBeat(section="Verse 1", target_asl_sec=True)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        VisualBible(escalation_anchor_sec=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VisualBible(escalation_anchor_sec=float("inf"))

    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        type=ShotType.BROLL,
        audio_slice={"path": "a.wav", "start": 0.0, "end": 4.0, "head_handle": 0.0},
        num_frames=97,
    )
    assert shot.anchor_line == ""
    assert shot.visual_setup == ""
    assert shot.music_direction_cues == []
    assert shot.pre_beat_anticipation_frames == 0
    with pytest.raises(ValidationError):
        Shot(
            id="s001",
            index=0,
            start=0.0,
            end=4.0,
            type=ShotType.BROLL,
            pre_beat_anticipation_frames=4,
            audio_slice={"path": "a.wav", "start": 0.0, "end": 4.0, "head_handle": 0.0},
            num_frames=97,
        )
    with pytest.raises(ValidationError):
        Shot(
            id="s001",
            index=0,
            start=0.0,
            end=4.0,
            type=ShotType.BROLL,
            pre_beat_anticipation_frames=True,  # type: ignore[arg-type]
            audio_slice={"path": "a.wav", "start": 0.0, "end": 4.0, "head_handle": 0.0},
            num_frames=97,
        )


def test_prompts_preserve_invariants_and_surface_doc2_fields() -> None:
    assert "up to 3" in prompts.bible_system_prompt(prompts.BIBLE_SYSTEM, 3)
    assert "up to 5" in prompts.bible_system_prompt(prompts.BIBLE_SYSTEM, 5)
    for field in ("is_realistic_style", "lighting_polarity", "is_exterior", "dominant_hues"):
        assert field in prompts.BIBLE_SYSTEM
    assert "is_realistic_style" in prompts.VISUAL_BIBLE_SYSTEM
    assert "ShotSpec" in prompts.SHOTS_SYSTEM
    assert "ShotSpec" in prompts.VISUAL_SHOTS_SYSTEM

    analysis = _make_analysis(duration=112.0)
    lyrics = "[Verse 1]\nHold the static\n[Chorus 1]\nNeon shadow\n"
    llm = _StubDoc2LLM(
        {
            "style": "Neon noir",
            "palette": "cobalt, amber",
            "lighting": "low key",
            "negative_prompt": "blurry",
            "settings": [{"name": "Hallway", "description": "narrow hallway"}],
            "interpretation": None,
        }
    )
    manifest = build_manifest(ProjectConfig(title="OrderCheck"), analysis, lyrics, "Neon", llm=llm)
    assert manifest.visual_bible.interpretation is None
    bible_user_prompt = llm.calls[0][2]
    between = bible_user_prompt.split("SONG SECTIONS, IN ORDER:")[1].split("LYRICS:")[0]
    assert [ln.strip() for ln in between.strip().splitlines()] == ["- Verse 1", "- Chorus 1"]


def test_90s_escalation_anchor_and_fatigue_zone_handling() -> None:
    long_analysis = _make_analysis(duration=112.0, fatigue_severity=0.88, fatigue_span=(64.0, 84.0))
    m_rule = build_manifest(ProjectConfig(title="Long"), long_analysis, "", "Synth", llm=None)
    assert m_rule.visual_bible.escalation_anchor_sec is not None
    assert 0.0 < m_rule.visual_bible.escalation_anchor_sec <= 90.0

    # Oversized LLM anchor (>90s) must be clamped/resolved into <=90s.
    llm = _StubDoc2LLM(
        {
            "style": "Synth",
            "palette": "cobalt, amber",
            "lighting": "hard",
            "negative_prompt": "blurry",
            "escalation_anchor_sec": 105.0,
            "settings": [{"name": "Hallway", "description": "hall"}],
        }
    )
    m_llm = build_manifest(ProjectConfig(title="LongLLM"), long_analysis, "", "Synth", llm=llm)
    assert m_llm.visual_bible.escalation_anchor_sec is not None
    assert 0.0 < m_llm.visual_bible.escalation_anchor_sec <= 90.0

    # Short <90s track avoids false escalation anchor requirement.
    short_analysis = _make_analysis(duration=60.0, fatigue_span=(10.0, 20.0))
    m_short = build_manifest(ProjectConfig(title="Short"), short_analysis, "", "Pop", llm=None)
    assert m_short.visual_bible.escalation_anchor_sec is None
    assert Manifest.model_validate_json(m_rule.model_dump_json()) == m_rule


def test_cue_wiring_editorial_locks_and_broll_safety() -> None:
    analysis = _make_analysis(duration=112.0)
    cfg = ProjectConfig(title="CueLock")
    cfg.planning.allow_multicut_shots = True
    cfg.planning.video_style = VideoStyle.VISUAL

    llm = _StubDoc2LLM(
        {
            "style": "Neon",
            "palette": "cobalt, amber",
            "lighting": "contrast",
            "negative_prompt": "blurry",
            "settings": [{"name": "Hallway", "description": "hall"}],
        },
        allow_cuts=True,
    )
    manifest = build_manifest(cfg, analysis, "", "Neon", llm=llm)
    assert all(s.type is ShotType.BROLL for s in manifest.shots)

    # Editorial lock overrides allow_cuts=True on dropout/vuln spans [89.9, 96.0], others True.
    locked = [s for s in manifest.shots if s.start < 96.0 and s.end > 90.0]
    unlocked = [s for s in manifest.shots if s.end <= 88.0 and s.start >= 16.0]
    assert locked and unlocked
    assert all(not s.allow_cuts for s in locked)
    assert any(s.allow_cuts for s in unlocked)

    # Rule-based BROLL cues keep "uninhabited" and never inject "no people".
    m_rule = build_manifest(
        ProjectConfig(title="RuleVisual", planning={"video_style": "visual"}),
        analysis,
        "",
        "Neon",
        llm=None,
    )
    for s in m_rule.shots:
        assert "no people" not in s.still_prompt.lower()
        assert "uninhabited" in s.still_prompt.lower()


def test_step4_literal_traps_anchor_lines_mute_test_and_instrumental_safety() -> None:
    analysis = _make_analysis(duration=112.0)
    lyrics = "\n".join(ln.text for ln in analysis.lyric_lines)
    llm = _StubDoc2LLM(
        {
            "style": "Neon",
            "palette": "cobalt, amber",
            "lighting": "rim",
            "negative_prompt": "blurry",
            "dominant_hues": ["cobalt", "amber", "crimson", "emerald", "violet"],
            "settings": [{"name": "Hallway", "description": "hall"}],
            "interpretation": {
                "meaning": "Isolation",
                "tone": "tense",
                "music_feel": "driving",
                "visual_motifs": ["doorway"],
                "literal_traps": ["driving through the rain"],
                "lyric_music_friction": "Bright synth over lonely confession.",
                "anchor_lines": [
                    "Hold the static until the glass gives way",
                    "We count the seconds in neon shadow",
                    "Nobody answers when the siren fades",
                ],
                "napkin_motif": "Silhouette in narrow sodium doorway",
                "section_beats": [],
            },
        }
    )
    manifest = build_manifest(ProjectConfig(title="Step4"), analysis, lyrics, "Neon", llm=llm)
    assert len(manifest.visual_bible.dominant_hues) == 3
    assert all("driving through the rain" not in s.still_prompt.lower() for s in manifest.shots)
    tagged = [s for s in manifest.shots if s.anchor_line]
    assert tagged
    assert any(s.framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE) for s in tagged)

    # Instrumental track keeps literal_traps=[] and anchor_lines=[] and zero LIPSYNC shots.
    inst = _make_analysis(duration=60.0, with_sections=False, with_stem_autopsy=False)
    m_inst = build_manifest(ProjectConfig(title="Inst"), inst, "", "Instrumental", llm=None)
    assert all(s.type is not ShotType.LIPSYNC for s in m_inst.shots)
    assert m_inst.visual_bible.interpretation is not None
    assert m_inst.visual_bible.interpretation.literal_traps == []
    assert m_inst.visual_bible.interpretation.anchor_lines == []


def test_setup_45s_guard_camera_physics_and_subversion() -> None:
    analysis = _make_analysis(duration=112.0)
    burn_llm = _StubDoc2LLM(
        {
            "style": "burn",
            "palette": "cobalt, amber",
            "lighting": "hard",
            "negative_prompt": "blurry",
            "settings": [{"name": "Hallway", "description": "hall"}],
            "setup_blueprint": [
                {"setup": "A", "start_sec": 0.0, "end_sec": 10.0, "energy": 3},
                {"setup": "B", "start_sec": 10.0, "end_sec": 20.0, "energy": 5},
                {"setup": "C", "start_sec": 20.0, "end_sec": 30.0, "energy": 6},
                {"setup": "D", "start_sec": 30.0, "end_sec": 40.0, "energy": 8},
                {"setup": "E", "start_sec": 40.0, "end_sec": 44.0, "energy": 9},
            ],
        }
    )
    manifest = build_manifest(ProjectConfig(title="Burn"), analysis, "", "Synth", llm=burn_llm)
    early_setups = {s.visual_setup for s in manifest.shots if s.end <= 45.0 and s.visual_setup}
    late_setups = {s.visual_setup for s in manifest.shots if s.start > 45.0 and s.visual_setup}
    assert len(early_setups) <= 2
    assert late_setups - early_setups

    # Subversion & custom hues preserved verbatim.
    sub_llm = _StubDoc2LLM(
        {
            "style": "Metal",
            "palette": "pastel",
            "lighting": "sunlit",
            "negative_prompt": "blurry",
            "dominant_hues": ["pastel pink", "sky blue"],
            "camera_physics": "Locked symmetrical dolly.",
            "deliberate_subversion": "Heavy metal shot in sun-drenched pastel symmetry.",
            "settings": [{"name": "Hallway", "description": "hall"}],
        }
    )
    m_sub = build_manifest(ProjectConfig(title="Subvert"), analysis, "", "Metal", llm=sub_llm)
    assert m_sub.visual_bible.deliberate_subversion.startswith("Heavy metal")
    assert m_sub.visual_bible.dominant_hues == ["pastel pink", "sky blue"]


def test_step7_bpm_pacing_asl_retiming_scale_progression_and_scored_cutter(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Neutral style "Pop" still gives faster ASL at 142 BPM than 74 BPM.
    fast = _make_analysis(duration=100.0, bpm=142.0)
    slow = _make_analysis(duration=100.0, bpm=74.0)
    m_fast = build_manifest(ProjectConfig(title="Fast"), fast, "", "Pop", llm=None)
    m_slow = build_manifest(ProjectConfig(title="Slow"), slow, "", "Pop", llm=None)
    mean_fast = sum(s.duration for s in m_fast.shots) / len(m_fast.shots)
    mean_slow = sum(s.duration for s in m_slow.shots) / len(m_slow.shots)
    assert mean_fast < mean_slow

    # Explicit target_asl_sec + shot_scale_progression enforcement when LLM flattens framing.
    long_120 = _make_analysis(duration=120.0, bpm=120.0)
    asl_llm = _StubDoc2LLM(
        {
            "style": "Pop",
            "palette": "cobalt, amber",
            "lighting": "rim",
            "negative_prompt": "blurry",
            "settings": [{"name": "Hallway", "description": "hall"}],
            "interpretation": {
                "meaning": "Contrast",
                "section_beats": [
                    {
                        "section": "Verse 1",
                        "target_asl_sec": 3.8,
                        "shot_scale_progression": ["wide", "medium", "medium_close", "close_up"],
                        "visual_setup": "A",
                    },
                    {
                        "section": "Final Chorus",
                        "target_asl_sec": 1.5,
                        "shot_scale_progression": ["wide", "medium_close", "close_up"],
                        "visual_setup": "E",
                    },
                ],
            },
        }
    )
    with caplog.at_level(logging.INFO, logger="mvdirector.planning.planner"):
        m_asl = build_manifest(ProjectConfig(title="ASL"), long_120, "", "Pop", llm=asl_llm)
    v1 = [s for s in m_asl.shots if s.section == "Verse 1"]
    fc = [s for s in m_asl.shots if s.section == "Final Chorus"]
    assert v1 and fc
    assert (sum(s.duration for s in v1) / len(v1)) > (sum(s.duration for s in fc) / len(fc))
    assert any(1 <= s.pre_beat_anticipation_frames <= 3 for s in m_asl.shots)
    assert m_asl.shots[0].pre_beat_anticipation_frames == 0

    # scored_cutter integrates fatigue_zones & editorial_lock cleanly.
    cfg_scored = ProjectConfig(title="Scored")
    cfg_scored.video.cut_mode = "scored"
    cuts = scored_cutter.scored_cut_points(fast, cfg_scored.video)
    assert cuts[0] == 0.0 and cuts[-1] == pytest.approx(fast.duration, abs=0.05)
    ctx_locked = scored_cutter._context(fast, cfg_scored.video, "auto")
    ctx_unlocked = scored_cutter._context(
        fast.model_copy(update={"stem_autopsy": None, "blind_gut": None}),
        cfg_scored.video,
        "auto",
    )
    assert ctx_locked is not None and ctx_unlocked is not None
    sigs = scored_cutter._structure_signals(ctx_locked)
    assert any(kind == "fatigue" for _, kind in sigs)
    sal_locked = scored_cutter._candidate_salience(ctx_locked, [91.5], ctx_locked.base, {})
    sal_unlocked = scored_cutter._candidate_salience(ctx_unlocked, [91.5], ctx_unlocked.base, {})
    assert sal_locked[0] < sal_unlocked[0]


def test_setup_blueprint_46s_to_80s_sectionless_never_burns_cde_before_45s(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="mvdirector.planning.planner"):
        for dur in (48.0, 56.0, 60.0, 64.0, 80.0):
            inst = _make_analysis(
                duration=dur,
                with_sections=False,
                with_cut_features=False,
                with_blind_gut=False,
                with_stem_autopsy=False,
            )
            manifest = build_manifest(
                ProjectConfig(title=f"Inst{int(dur)}"), inst, "", "ambient", llm=None
            )
            bp = manifest.visual_bible.setup_blueprint
            assert bp
            assert all(slot.end_sec > slot.start_sec for slot in bp)
            assert all(slot.start_sec >= 45.0 for slot in bp if slot.setup in ("C", "D", "E"))
            assert any(slot.end_sec > 45.0 for slot in bp)
            early_setups = {
                s.visual_setup for s in manifest.shots if s.end <= 45.0 and s.visual_setup
            }
            assert len(early_setups) <= 2

        short_inst = _make_analysis(
            duration=45.0,
            with_sections=False,
            with_cut_features=False,
            with_blind_gut=False,
            with_stem_autopsy=False,
        )
        m_short = build_manifest(ProjectConfig(title="Inst45"), short_inst, "", "ambient", llm=None)
        assert [slot.setup for slot in m_short.visual_bible.setup_blueprint] == ["A", "B"]
    assert "Early 45s setup burn detected" not in caplog.text


def test_early_burn_guard_resyncs_visual_bible_setup_blueprint() -> None:
    analysis = _make_analysis(
        duration=64.0,
        with_sections=False,
        with_cut_features=False,
        with_blind_gut=False,
        with_stem_autopsy=False,
    )

    class _CyclicBurnLLM(_StubDoc2LLM):
        def complete_json(
            self, *, system: str, content: list[dict[str, Any]], schema: type[Any]
        ) -> Any:
            reply = super().complete_json(system=system, content=content, schema=schema)
            if isinstance(reply, ShotBatchReply):
                tiers = ("A", "B", "C", "D", "E")
                for idx, item in enumerate(reply.shots):
                    item.visual_setup = tiers[idx % len(tiers)]
            return reply

    burn_llm = _CyclicBurnLLM(
        {
            "style": "Neon",
            "palette": "cobalt, amber",
            "lighting": "hard",
            "negative_prompt": "blurry",
            "settings": [{"name": "Hallway", "description": "hall"}],
            "setup_blueprint": [
                {"setup": "A", "start_sec": 0.0, "end_sec": 8.0, "energy": 3},
                {"setup": "B", "start_sec": 8.0, "end_sec": 16.0, "energy": 5},
                {"setup": "C", "start_sec": 16.0, "end_sec": 26.0, "energy": 6},
                {"setup": "D", "start_sec": 26.0, "end_sec": 36.0, "energy": 8},
                {"setup": "E", "start_sec": 36.0, "end_sec": 44.0, "energy": 9},
            ],
        }
    )
    manifest = build_manifest(ProjectConfig(title="SyncBurn"), analysis, "", "Neon", llm=burn_llm)
    bp = manifest.visual_bible.setup_blueprint
    assert all(slot.start_sec >= 45.0 for slot in bp if slot.setup in ("C", "D", "E"))
    assert any(slot.end_sec > 45.0 for slot in bp)
    early_setups = {s.visual_setup for s in manifest.shots if s.end <= 45.0 and s.visual_setup}
    late_setups = {s.visual_setup for s in manifest.shots if s.start > 45.0 and s.visual_setup}
    assert early_setups <= {"A", "B"}
    assert late_setups - early_setups
    for shot in manifest.shots:
        mid = 0.5 * (shot.start + shot.end)
        matching_slots = [s for s in bp if s.start_sec - 1e-6 <= mid <= s.end_sec + 1e-6]
        assert matching_slots
        assert shot.visual_setup == matching_slots[0].setup


def test_instrumental_track_clears_llm_hallucinated_traps_and_anchor_lines() -> None:
    inst = _make_analysis(
        duration=48.0,
        with_sections=False,
        with_cut_features=False,
        with_blind_gut=False,
        with_stem_autopsy=False,
    )

    class _HallucinatingInstLLM(_StubDoc2LLM):
        def complete_json(
            self, *, system: str, content: list[dict[str, Any]], schema: type[Any]
        ) -> Any:
            reply = super().complete_json(system=system, content=content, schema=schema)
            if isinstance(reply, ShotBatchReply):
                for item in reply.shots:
                    item.anchor_line = "phantom sung line"
            return reply

    llm = _HallucinatingInstLLM(
        {
            "style": "Ambient",
            "palette": "slate, silver",
            "lighting": "soft",
            "negative_prompt": "blurry",
            "settings": [{"name": "Hallway", "description": "hall"}],
            "interpretation": {
                "meaning": "Instrumental reflection.",
                "literal_traps": ["walking in rain"],
                "anchor_lines": ["phantom sung line"],
            },
        }
    )
    manifest = build_manifest(ProjectConfig(title="InstLLM"), inst, "", "ambient", llm=llm)
    interp = manifest.visual_bible.interpretation
    assert interp is not None
    assert interp.literal_traps == []
    assert interp.anchor_lines == []
    assert all(s.anchor_line == "" for s in manifest.shots)
    assert all(
        "hero_anchor_line: direct eyeline napkin silhouette" not in s.music_direction_cues
        for s in manifest.shots
    )


def test_early_fatigue_zone_toggles_ab_without_breaking_45s_rationing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    analysis = _make_analysis(
        duration=64.0,
        with_sections=False,
        with_cut_features=False,
        with_blind_gut=True,
        with_stem_autopsy=False,
        fatigue_severity=0.85,
        fatigue_span=(10.0, 20.0),
    )
    with caplog.at_level(logging.WARNING, logger="mvdirector.planning.planner"):
        manifest = build_manifest(
            ProjectConfig(title="EarlyFatigue"), analysis, "", "ambient", llm=None
        )
    early = [s for s in manifest.shots if s.end <= 45.0]
    early_setups = {s.visual_setup for s in early if s.visual_setup}
    assert len(early_setups) <= 2
    assert early_setups <= {"A", "B"}
    overlapping = [s for s in early if min(s.end, 20.0) > max(s.start, 10.0)]
    assert overlapping
    assert all(s.visual_setup != manifest.shots[0].visual_setup for s in overlapping)
    assert all(
        "fatigue_zone_escalation: perspective flip and setup shift" in s.music_direction_cues
        for s in overlapping
    )
    assert "exceeding 2 risks visual burnout" not in caplog.text


def test_scrub_literal_traps_punctuation_and_mid_sentence_grammar() -> None:
    out_punct = _scrub_literal_traps(
        "Medium close-up of the singer crying on the floor in cold blue light.",
        ["Crying on the floor!"],
        "Single backlit figure in doorway.",
    )
    assert "crying on the floor" not in out_punct.lower()
    assert out_punct == (
        "Medium close-up of the singer single backlit figure in doorway in cold blue light."
    )

    out_mid = _scrub_literal_traps(
        "Slow push while driving through the rain down the avenue.",
        ["driving through the rain"],
        "Single backlit figure in doorway.",
    )
    assert out_mid == "Slow push while single backlit figure in doorway down the avenue."

    out_start = _scrub_literal_traps(
        "Driving through the rain at midnight.",
        ["driving through the rain"],
        "single backlit figure in doorway.",
    )
    assert out_start == "Single backlit figure in doorway at midnight."


def test_asl_retiming_deep_copies_asset_state() -> None:
    analysis = _make_analysis(
        duration=40.0,
        bpm=140.0,
        with_sections=True,
        with_cut_features=False,
        with_blind_gut=False,
        with_stem_autopsy=False,
    )
    cfg = ProjectConfig(title="DeepCopyASL")
    cfg.planning.opening_seconds = 2.0
    cfg.retry.opening_extra_attempts = 2
    cfg.retry.max_attempts = 2
    llm = _StubDoc2LLM(
        {
            "style": "Pop",
            "palette": "cobalt, amber",
            "lighting": "rim",
            "negative_prompt": "blurry",
            "settings": [{"name": "Hallway", "description": "hall"}],
            "interpretation": {
                "meaning": "Fast cuts",
                "section_beats": [
                    {
                        "section": "Verse 1",
                        "target_asl_sec": 2.0,
                        "shot_scale_progression": ["wide", "medium", "close_up"],
                        "visual_setup": "A",
                    }
                ],
            },
        }
    )
    manifest = build_manifest(cfg, analysis, "", "Pop", llm=llm)
    verse_shots = [s for s in manifest.shots if s.section == "Verse 1"]
    assert len(verse_shots) >= 4
    s0, s1 = verse_shots[0], verse_shots[1]
    assert s0.still is not s1.still
    assert s0.video is not s1.video
    assert s0.still.attempts is not s1.still.attempts
    assert s0.still.attempts_allowed == 4
    assert s1.still.attempts_allowed == 2
    s0.still.attempts_allowed = 99
    assert s1.still.attempts_allowed == 2


def test_duet_lipsync_scale_progression_clamps_close_up_to_medium_close() -> None:
    beats, bars = _beats_bars(24.0, 120.0)
    duet_analysis = Analysis(
        duration=24.0,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=[0.6] * len(bars),
        vocal_windows=[TimeSpan(start=0.2, end=23.5)],
        vocal_turns=[
            VocalTurn(start=0.2, end=23.5, voice="both", median_f0_hz=None),
        ],
        lyric_lines=[
            LyricLine(
                text="Sing together in the hall",
                section="Chorus: Both",
                start=0.5,
                end=12.0,
                timing_source="aligned",
            ),
            LyricLine(
                text="Hold the light until dawn",
                section="Chorus: Both",
                start=12.5,
                end=23.0,
                timing_source="aligned",
            ),
        ],
    )

    bible = VisualBible(
        interpretation=build_manifest(
            ProjectConfig(title="Tmp"),
            duet_analysis,
            "",
            "Pop",
            llm=None,
        ).visual_bible.interpretation
    )
    assert bible.interpretation is not None
    bible.interpretation.section_beats = [
        SectionBeat(
            section="Chorus: Both",
            target_asl_sec=4.0,
            shot_scale_progression=[Framing.WIDE, Framing.MEDIUM, Framing.CLOSE_UP],
            visual_setup="B",
        )
    ]
    shots = [
        Shot(
            id=f"s{i + 1:03d}",
            index=i,
            start=i * 8.0,
            end=(i + 1) * 8.0,
            section="Chorus: Both",
            type=ShotType.LIPSYNC,
            framing=Framing.MEDIUM_CLOSE,
            singers=["elias", "odalie"],
            characters=["elias", "odalie"],
            still_prompt="Medium close-up two-shot of Elias and Odalie singing together.",
            audio_slice={
                "path": f"assets/audio_slices/s{i + 1:03d}.wav",
                "start": 0.0,
                "end": 8.0,
                "head_handle": 0.0,
            },
            num_frames=193,
        )
        for i in range(3)
    ]
    _enforce_section_scale_progression(shots, bible, Framing.MEDIUM_CLOSE)
    assert all(s.framing is not Framing.CLOSE_UP for s in shots)
    assert shots[-1].framing is Framing.MEDIUM_CLOSE


def _make_custom_sectioned_analysis(
    duration: float, spans: list[tuple[str, float, float]]
) -> Analysis:
    beats, bars = _beats_bars(duration, 120.0)
    bar_intensity = [0.5] * len(bars)
    lyric_lines = [
        LyricLine(
            text=f"{sec} lyric line",
            section=sec,
            start=s0,
            end=s1,
            timing_source="aligned",
        )
        for sec, s0, s1 in spans
    ]
    vocal_windows = [TimeSpan(start=s0, end=s1) for sec, s0, s1 in spans if sec != "Intro"]
    return Analysis(
        duration=duration,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=bar_intensity,
        vocal_windows=vocal_windows,
        lyric_lines=lyric_lines,
    )


def test_sectioned_90s_track_syncs_blueprint_section_beats_and_uses_all_setups() -> None:
    assert _default_setup_for_section("Outro", 70.0, 90.0) == "E"
    assert _default_setup_for_section("Bridge", 65.0, 90.0) == "D"
    assert _default_setup_for_section("Chorus 2", 50.0, 90.0) == "C"

    analysis = _make_custom_sectioned_analysis(
        90.0,
        [
            ("Intro", 0.0, 10.0),
            ("Verse 1", 10.0, 20.0),
            ("Chorus 1", 20.0, 35.0),
            ("Verse 2", 35.0, 50.0),
            ("Chorus 2", 50.0, 70.0),
            ("Outro", 70.0, 90.0),
        ],
    )
    manifest = build_manifest(ProjectConfig(title="Sectioned90"), analysis, "", "Pop", llm=None)
    bp = manifest.visual_bible.setup_blueprint
    assert [slot.setup for slot in bp] == ["A", "B", "C", "D", "E"]
    outro_beat = manifest.visual_bible.find_section_beat("Outro")
    assert outro_beat is not None
    assert outro_beat.visual_setup == "E"
    assert {s.visual_setup for s in manifest.shots} == {"A", "B", "C", "D", "E"}
    for shot in manifest.shots:
        mid = 0.5 * (shot.start + shot.end)
        matching = [
            slot.setup for slot in bp if slot.start_sec - 1e-6 <= mid <= slot.end_sec + 1e-6
        ]
        assert matching and shot.visual_setup == matching[0]


def test_sectioned_56s_track_syncs_outro_and_emits_no_early_burn_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    analysis = _make_custom_sectioned_analysis(
        56.0,
        [
            ("Intro", 0.0, 12.0),
            ("Verse 1", 12.0, 28.0),
            ("Chorus 1", 28.0, 44.0),
            ("Outro", 44.0, 56.0),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="mvdirector.planning.planner"):
        manifest = build_manifest(ProjectConfig(title="Sectioned56"), analysis, "", "Pop", llm=None)
    assert "Early 45s setup burn detected" not in caplog.text
    bp = manifest.visual_bible.setup_blueprint
    outro_beat = manifest.visual_bible.find_section_beat("Outro")
    assert outro_beat is not None
    outro_mid_slots = [
        slot.setup for slot in bp if slot.start_sec - 1e-6 <= 50.0 <= slot.end_sec + 1e-6
    ]
    assert outro_mid_slots and outro_beat.visual_setup == outro_mid_slots[0]
    assert outro_beat.visual_setup in {"C", "D", "E"}
    assert {s.visual_setup for s in manifest.shots if s.end <= 45.0} <= {"A", "B"}
    for shot in manifest.shots:
        mid = 0.5 * (shot.start + shot.end)
        matching = [
            slot.setup for slot in bp if slot.start_sec - 1e-6 <= mid <= slot.end_sec + 1e-6
        ]
        assert matching and shot.visual_setup == matching[0]


def test_early_burn_guard_catches_cde_two_codes_and_preserves_valid_blueprint() -> None:
    analysis = _make_analysis(
        duration=64.0,
        with_sections=False,
        with_cut_features=False,
        with_blind_gut=False,
        with_stem_autopsy=False,
    )

    class _EarlyTwoCodeBurnLLM(_StubDoc2LLM):
        def complete_json(
            self, *, system: str, content: list[dict[str, Any]], schema: type[Any]
        ) -> Any:
            reply = super().complete_json(system=system, content=content, schema=schema)
            if isinstance(reply, ShotBatchReply):
                for idx, item in enumerate(reply.shots):
                    if idx < 2:
                        item.visual_setup = "A"
                    elif idx < 5:
                        item.visual_setup = "E"
                    else:
                        item.visual_setup = "D"
            return reply

    llm = _EarlyTwoCodeBurnLLM(
        {
            "style": "Neon",
            "palette": "cobalt, amber",
            "lighting": "hard",
            "negative_prompt": "blurry",
            "settings": [{"name": "Hallway", "description": "hall"}],
            "setup_blueprint": [
                {"setup": "A", "start_sec": 0.0, "end_sec": 22.5, "energy": 3},
                {"setup": "B", "start_sec": 22.5, "end_sec": 45.0, "energy": 5},
                {"setup": "C", "start_sec": 45.0, "end_sec": 55.0, "energy": 7},
                {"setup": "D", "start_sec": 55.0, "end_sec": 64.0, "energy": 9},
            ],
        }
    )
    manifest = build_manifest(ProjectConfig(title="TwoCodeBurn"), analysis, "", "Neon", llm=llm)
    bp = manifest.visual_bible.setup_blueprint
    assert [slot.setup for slot in bp] == ["A", "B", "C", "D"]
    early_setups = {s.visual_setup for s in manifest.shots if s.end <= 45.0 and s.visual_setup}
    assert not (early_setups & {"C", "D", "E"})
    assert early_setups <= {"A", "B"}
    for shot in manifest.shots:
        mid = 0.5 * (shot.start + shot.end)
        matching = [
            slot.setup for slot in bp if slot.start_sec - 1e-6 <= mid <= slot.end_sec + 1e-6
        ]
        assert matching and shot.visual_setup == matching[0]


class _FixedSetupLLM(_StubDoc2LLM):
    def __init__(self, bible_payload: dict[str, Any], setup_for_id: dict[str, str] | str) -> None:
        super().__init__(bible_payload)
        self.setup_for_id = setup_for_id

    def complete_json(
        self, *, system: str, content: list[dict[str, Any]], schema: type[Any]
    ) -> Any:
        reply = super().complete_json(system=system, content=content, schema=schema)
        if isinstance(reply, ShotBatchReply):
            for item in reply.shots:
                if isinstance(self.setup_for_id, str):
                    item.visual_setup = self.setup_for_id
                else:
                    item.visual_setup = self.setup_for_id.get(item.id, item.visual_setup)
        return reply


def test_45s_boundary_exact_start_transitions_post_45s_shot() -> None:
    analysis = _make_analysis(
        duration=50.0,
        bpm=120.0,
        with_sections=False,
        with_cut_features=False,
        with_blind_gut=False,
        with_stem_autopsy=False,
    )
    llm = _FixedSetupLLM(
        {
            "style": "Neon",
            "palette": "cobalt, amber",
            "lighting": "hard",
            "negative_prompt": "blurry",
            "settings": [{"name": "Hallway", "description": "hall"}],
            "setup_blueprint": [
                {"setup": "A", "start_sec": 0.0, "end_sec": 22.5, "energy": 3},
                {"setup": "B", "start_sec": 22.5, "end_sec": 45.0, "energy": 5},
                {"setup": "C", "start_sec": 45.0, "end_sec": 50.0, "energy": 8},
            ],
        },
        "A",
    )
    manifest = build_manifest(ProjectConfig(title="Exact45Boundary"), analysis, "", "Neon", llm=llm)
    post_45 = [s for s in manifest.shots if s.start >= 45.0 - 1e-6]
    assert post_45 and post_45[0].start == pytest.approx(45.0)
    assert {s.visual_setup for s in post_45} == {"C"}
    assert {s.visual_setup for s in manifest.shots if s.end <= 45.0 + 1e-6} <= {"A", "B"}


@pytest.mark.parametrize(
    ("duration", "bpm"),
    [(46.0, 120.0), (48.0, 120.0), (50.0, 80.0)],
)
def test_45s_straddling_tail_all_a_llm_transitions_final_shot(duration: float, bpm: float) -> None:
    analysis = _make_analysis(
        duration=duration,
        bpm=bpm,
        with_sections=False,
        with_cut_features=False,
        with_blind_gut=False,
        with_stem_autopsy=False,
    )
    llm = _FixedSetupLLM(
        {
            "style": "Neon",
            "palette": "cobalt, amber",
            "lighting": "hard",
            "negative_prompt": "blurry",
            "settings": [{"name": "Hallway", "description": "hall"}],
            "setup_blueprint": [
                {"setup": "A", "start_sec": 0.0, "end_sec": 22.5, "energy": 3},
                {"setup": "B", "start_sec": 22.5, "end_sec": 45.0, "energy": 5},
                {"setup": "C", "start_sec": 45.0, "end_sec": duration, "energy": 8},
            ],
        },
        "A",
    )
    manifest = build_manifest(
        ProjectConfig(title=f"Straddle{int(duration)}_{int(bpm)}"),
        analysis,
        "",
        "Neon",
        llm=llm,
    )
    tail = [s for s in manifest.shots if s.end > 45.0 + 1e-6]
    assert tail
    assert tail[-1].visual_setup not in {"", "A", "B"}
    assert {s.visual_setup for s in manifest.shots if s.end <= 45.0 + 1e-6} <= {"A", "B"}


def test_straddling_40_to_48s_shot_clamped_out_of_premature_e_and_fatigue() -> None:
    analysis = _make_analysis(
        duration=64.0,
        bpm=120.0,
        with_sections=False,
        with_cut_features=False,
        with_blind_gut=False,
        with_stem_autopsy=False,
    )
    llm = _FixedSetupLLM(
        {
            "style": "Neon",
            "palette": "cobalt, amber",
            "lighting": "hard",
            "negative_prompt": "blurry",
            "settings": [{"name": "Hallway", "description": "hall"}],
            "setup_blueprint": [
                {"setup": "A", "start_sec": 0.0, "end_sec": 22.5, "energy": 3},
                {"setup": "B", "start_sec": 22.5, "end_sec": 45.0, "energy": 5},
                {"setup": "C", "start_sec": 45.0, "end_sec": 55.0, "energy": 7},
                {"setup": "D", "start_sec": 55.0, "end_sec": 64.0, "energy": 9},
            ],
        },
        {
            "s001": "A",
            "s002": "A",
            "s003": "A",
            "s004": "B",
            "s005": "B",
            "s006": "E",
            "s007": "D",
            "s008": "D",
        },
    )
    manifest = build_manifest(ProjectConfig(title="ClampStraddleE"), analysis, "", "Neon", llm=llm)
    s006 = next(s for s in manifest.shots if s.id == "s006")
    assert s006.start == pytest.approx(40.0)
    assert s006.end == pytest.approx(48.0)
    assert s006.visual_setup in {"A", "B"}

    # Early fatigue zone straddling 45s toggles within A/B rather than injecting C before 45s.
    fz_analysis = _make_analysis(
        duration=64.0,
        bpm=120.0,
        with_sections=False,
        with_cut_features=False,
        with_blind_gut=True,
        with_stem_autopsy=False,
        fatigue_severity=0.85,
        fatigue_span=(42.0, 48.0),
    )
    m_fz = build_manifest(
        ProjectConfig(title="StraddleFatigue"), fz_analysis, "", "ambient", llm=None
    )
    s006_fz = next(s for s in m_fz.shots if s.id == "s006")
    assert s006_fz.visual_setup in {"A", "B"}
    assert (
        "fatigue_zone_escalation: perspective flip and setup shift" in s006_fz.music_direction_cues
    )


def test_editorial_locks_prevent_interior_cuts_across_cut_modes_and_asl_retiming() -> None:
    dur = 90.0
    bpm = 140.0
    beats, bars = _beats_bars(dur, bpm)
    lock_events = [
        StemAutopsyEvent(
            event_id="evt_lock_drop",
            stem="drums",
            type="drum_dropout_void",
            audio_start_sec=40.0,
            audio_end_sec=44.0,
            visual_trigger_sec=39.917,
            director_cue="suppress_cuts_enforce_camera_glide",
            layer="edit_cadence",
            editorial_lock=True,
        ),
        StemAutopsyEvent(
            event_id="evt_lock_vuln",
            stem="vocals",
            type="vocal_vulnerability_peak",
            audio_start_sec=60.75,
            audio_end_sec=62.51,
            visual_trigger_sec=60.667,
            director_cue="lock_unbroken_eyeline",
            layer="performance_and_framing",
            editorial_lock=True,
        ),
    ]
    analysis = Analysis(
        duration=dur,
        tempo_bpm=bpm,
        beats=beats,
        bars=bars,
        bar_intensity=[0.6] * len(bars),
        vocal_windows=[TimeSpan(start=12.0, end=80.0)],
        lyric_lines=[
            LyricLine(
                text="Hold the verse",
                section="Verse 1",
                start=12.0,
                end=39.0,
                timing_source="aligned",
            ),
            LyricLine(
                text="Silent heart",
                section="Chorus 1",
                start=39.0,
                end=68.0,
                timing_source="aligned",
            ),
            LyricLine(
                text="Outro fade",
                section="Outro",
                start=68.0,
                end=88.0,
                timing_source="aligned",
            ),
        ],
        stem_autopsy=StemAutopsyReport(
            track_id="lock_test",
            bpm=bpm,
            target_fps=24,
            pre_beat_anticipation_frames=2,
            events=lock_events,
        ),
    )

    def _assert_locks_uncut(manifest: Manifest) -> None:
        cuts = [s.end for s in manifest.shots[:-1]]
        for ls, le in ((40.0, 44.0), (60.75, 62.51)):
            interior = [c for c in cuts if ls + 0.05 < c < le - 0.05]
            assert interior == [], f"Unexpected interior cuts {interior} inside [{ls}, {le}]"
            overlapping = [s for s in manifest.shots if min(s.end, le) > max(s.start, ls) + 1e-3]
            assert overlapping
            assert all(not s.allow_cuts for s in overlapping)

    for genre in ("pop", "rock", "edm", "ballad"):
        cfg_scored = ProjectConfig(title=f"ScoredLock_{genre}")
        cfg_scored.video.cut_mode = "scored"
        cfg_scored.planning.allow_multicut_shots = True
        cfg_scored.music.genre = genre
        _assert_locks_uncut(build_manifest(cfg_scored, analysis, "", "Neon", llm=None))

    for mode in ("bars", "phrases"):
        cfg = ProjectConfig(title=f"Lock_{mode}")
        cfg.video.cut_mode = mode
        cfg.video.phrase_dp_slicing = mode == "phrases"
        cfg.video.prefer_vocal_onset = True
        _assert_locks_uncut(build_manifest(cfg, analysis, "", "Neon", llm=None))

    asl_llm = _StubDoc2LLM(
        {
            "style": "Neon",
            "palette": "cobalt, amber",
            "lighting": "rim",
            "negative_prompt": "blurry",
            "settings": [{"name": "Hallway", "description": "hall"}],
            "interpretation": {
                "meaning": "Hold locks under fast ASL.",
                "section_beats": [
                    {
                        "section": "Chorus 1",
                        "target_asl_sec": 1.8,
                        "shot_scale_progression": ["wide", "medium", "close_up"],
                        "visual_setup": "B",
                    }
                ],
            },
        },
        allow_cuts=True,
    )
    cfg_asl = ProjectConfig(title="LockASL")
    cfg_asl.video.cut_mode = "bars"
    _assert_locks_uncut(build_manifest(cfg_asl, analysis, "", "Neon", llm=asl_llm))


def test_duet_handoff_preserved_inside_editorial_lock_and_asl_retiming() -> None:
    dur = 32.0
    bpm = 140.0
    beats, bars = _beats_bars(dur, bpm)
    duet_analysis = Analysis(
        duration=dur,
        tempo_bpm=bpm,
        beats=beats,
        bars=bars,
        bar_intensity=[0.65] * len(bars),
        vocal_windows=[
            TimeSpan(start=0.5, end=11.8),
            TimeSpan(start=12.2, end=23.5),
            TimeSpan(start=24.0, end=31.5),
        ],
        vocal_turns=[
            VocalTurn(start=0.5, end=11.8, voice="voice_1", median_f0_hz=130.0),
            VocalTurn(start=12.2, end=23.5, voice="voice_2", median_f0_hz=230.0),
            VocalTurn(start=24.0, end=31.5, voice="voice_1", median_f0_hz=135.0),
        ],
        lyric_lines=[
            LyricLine(
                text="Elias sings first",
                section="Verse 1: Elias",
                start=0.5,
                end=11.8,
                timing_source="aligned",
            ),
            LyricLine(
                text="Odalie answers now",
                section="Verse 2: Odalie",
                start=12.2,
                end=23.5,
                timing_source="aligned",
            ),
            LyricLine(
                text="Elias closes strong",
                section="Chorus: Elias",
                start=24.0,
                end=31.5,
                timing_source="aligned",
            ),
        ],
        stem_autopsy=StemAutopsyReport(
            track_id="duet_lock",
            bpm=bpm,
            target_fps=24,
            pre_beat_anticipation_frames=2,
            events=[
                StemAutopsyEvent(
                    event_id="evt_duet_drop",
                    stem="drums",
                    type="drum_dropout_void",
                    audio_start_sec=10.0,
                    audio_end_sec=14.0,
                    visual_trigger_sec=9.917,
                    director_cue="suppress_cuts_enforce_camera_glide",
                    layer="edit_cadence",
                    editorial_lock=True,
                ),
                StemAutopsyEvent(
                    event_id="evt_duet_vuln",
                    stem="vocals",
                    type="vocal_vulnerability_peak",
                    audio_start_sec=25.0,
                    audio_end_sec=27.5,
                    visual_trigger_sec=24.917,
                    director_cue="lock_unbroken_eyeline",
                    layer="performance_and_framing",
                    editorial_lock=True,
                ),
            ],
        ),
    )
    duet_llm = _StubDoc2LLM(
        {
            "style": "Neon",
            "palette": "cobalt, amber",
            "lighting": "rim",
            "negative_prompt": "blurry",
            "characters": [
                {
                    "id": "elias",
                    "name": "Elias",
                    "appearance": "Male singer in dark coat.",
                    "wardrobe": [{"id": "coat", "description": "Dark coat."}],
                },
                {
                    "id": "odalie",
                    "name": "Odalie",
                    "appearance": "Female singer in silver jacket.",
                    "wardrobe": [{"id": "jacket", "description": "Silver jacket."}],
                },
            ],
            "settings": [{"name": "Hallway", "description": "hall"}],
            "interpretation": {
                "meaning": "Duet handoff across locked dropout.",
                "section_beats": [
                    {
                        "section": "Verse 1: Elias",
                        "target_asl_sec": 1.6,
                        "shot_scale_progression": ["wide", "medium", "close_up"],
                        "visual_setup": "A",
                    },
                    {
                        "section": "Verse 2: Odalie",
                        "target_asl_sec": 1.6,
                        "shot_scale_progression": ["wide", "medium", "close_up"],
                        "visual_setup": "B",
                    },
                ],
            },
        }
    )
    for mode in ("bars", "scored"):
        cfg = ProjectConfig(title=f"DuetLock_{mode}")
        cfg.video.cut_mode = mode
        cfg.planning.video_style = VideoStyle.LIPSYNC
        cfg.planning.max_lipsync_share = None
        manifest = build_manifest(cfg, duet_analysis, "", "Neon", llm=duet_llm)
        cuts = [s.end for s in manifest.shots[:-1]]
        handoff_cuts = [c for c in cuts if 11.6 <= c <= 12.4]
        assert len(handoff_cuts) == 1
        handoff_t = handoff_cuts[0]
        # No non-handoff cuts inside [10.0, handoff_t], [handoff_t, 14.0], or [25.0, 27.5].
        for ls, le in ((10.0, handoff_t), (handoff_t, 14.0), (25.0, 27.5)):
            assert [c for c in cuts if ls + 0.05 < c < le - 0.05] == []
        pre_lipsync = [
            s for s in manifest.shots if s.end <= handoff_t + 1e-3 and s.type.shows_singer
        ]
        mid_lipsync = [
            s
            for s in manifest.shots
            if s.start >= handoff_t - 1e-3 and s.end <= 24.0 + 1e-3 and s.type.shows_singer
        ]
        assert pre_lipsync and all(s.character == "elias" for s in pre_lipsync)
        assert mid_lipsync and all(s.character == "odalie" for s in mid_lipsync)


def test_short_track_clears_out_of_bounds_escalation_anchor_and_45s_rule_promotes_setup_c(
    caplog: pytest.LogCaptureFixture,
) -> None:
    for dur in (44.9, 45.0):
        short_a = _make_analysis(
            duration=dur,
            with_sections=False,
            with_cut_features=False,
            with_blind_gut=False,
            with_stem_autopsy=False,
        )
        llm = _StubDoc2LLM(
            {
                "style": "Neon",
                "palette": "cobalt, amber",
                "lighting": "hard",
                "negative_prompt": "blurry",
                "settings": [{"name": "Hallway", "description": "hall"}],
                "escalation_anchor_sec": 86.0,
            }
        )
        m_short = build_manifest(ProjectConfig(title=f"Short{dur}"), short_a, "", "Neon", llm=llm)
        assert m_short.visual_bible.escalation_anchor_sec is None

    analysis_45_1 = _make_analysis(
        duration=45.1,
        bpm=120.0,
        with_sections=False,
        with_cut_features=False,
        with_blind_gut=False,
        with_stem_autopsy=False,
    )
    with caplog.at_level(logging.WARNING, logger="mvdirector.planning.planner"):
        for mode in ("bars", "scored"):
            cfg = ProjectConfig(title=f"Rule45_1_{mode}")
            cfg.video.cut_mode = mode
            m_45_1 = build_manifest(cfg, analysis_45_1, "", "Neon", llm=None)
            assert [s.setup for s in m_45_1.visual_bible.setup_blueprint] == ["A", "B", "C"]
            assert m_45_1.shots[-1].visual_setup == "C"
            assert m_45_1.visual_bible.escalation_anchor_sec is None
    assert "Early 45s setup burn detected" not in caplog.text


def test_editorial_locks_equal_to_max_clip_tail_start_and_adjacent_locks() -> None:
    def _lock_analysis(
        dur: float,
        spans: list[tuple[float, float]],
        *,
        tail_start: float | None = None,
    ) -> Analysis:
        beats, bars = _beats_bars(dur, 120.0)
        events = [
            StemAutopsyEvent(
                event_id=f"evt_lock_{i}",
                stem="drums",
                type="drum_dropout_void",
                audio_start_sec=ls,
                audio_end_sec=le,
                visual_trigger_sec=max(0.0, round(ls - 2 / 24, 3)),
                director_cue="suppress_cuts_enforce_camera_glide",
                layer="edit_cadence",
                editorial_lock=True,
            )
            for i, (ls, le) in enumerate(spans)
        ]
        return Analysis(
            duration=dur,
            tempo_bpm=120.0,
            beats=beats,
            bars=bars,
            bar_intensity=[0.6] * len(bars),
            vocal_windows=[],
            cut_features=(
                CutFeatures(bar_energy=[0.6] * len(bars), tail_start=tail_start)
                if tail_start is not None
                else None
            ),
            stem_autopsy=StemAutopsyReport(
                track_id="lock_edge_test",
                bpm=120.0,
                target_fps=24,
                pre_beat_anticipation_frames=2,
                events=events,
            ),
        )

    def _assert_clean_locks(
        manifest: Manifest, spans: list[tuple[float, float]], max_clip: float
    ) -> None:
        cuts = [s.end for s in manifest.shots[:-1]]
        assert all(s.duration <= max_clip + 1e-6 for s in manifest.shots)
        for ls, le in spans:
            interior = [c for c in cuts if ls + 0.05 < c < le - 0.05]
            assert interior == [], f"Unexpected interior cuts {interior} inside [{ls}, {le}]"
            overlapping = [s for s in manifest.shots if min(s.end, le) > max(s.start, ls) + 1e-3]
            assert overlapping and all(not s.allow_cuts for s in overlapping)

    # 1A: Exact max_clip locks (default 8.0s 4-bar @ 120 BPM and 6.0s 3-bar) across modes.
    for lock_dur, max_clip in ((8.0, None), (6.0, 6.0)):
        spans = [(16.0, 16.0 + lock_dur)]
        a_exact = _lock_analysis(40.0, spans)
        for mode in ("scored", "bars", "phrases"):
            cfg = ProjectConfig(title=f"ExactLock_{lock_dur}_{mode}")
            cfg.video.cut_mode = mode
            cfg.video.phrase_dp_slicing = mode == "phrases"
            if max_clip is not None:
                cfg.video.max_clip_seconds = max_clip
            _assert_clean_locks(
                build_manifest(cfg, a_exact, "", "Neon", llm=None),
                spans,
                cfg.video.max_clip_seconds,
            )

    # 1B: CutFeatures.tail_start inside editorial lock is demoted in scored mode.
    a_tail = _lock_analysis(60.0, [(40.0, 44.0)], tail_start=42.0)
    cfg_tail = ProjectConfig(title="TailInsideLock")
    cfg_tail.video.cut_mode = "scored"
    _assert_clean_locks(
        build_manifest(cfg_tail, a_tail, "", "Neon", llm=None),
        [(40.0, 44.0)],
        cfg_tail.video.max_clip_seconds,
    )

    # 1C: Adjacent locks in bars mode never inject bridge cuts inside an adjacent lock.
    for adj_spans in (
        [(16.0, 18.0), (18.4, 20.4)],
        [(16.0, 18.0), (18.4, 23.4)],
        [(16.0, 19.5), (19.8, 23.0)],
    ):
        a_adj = _lock_analysis(32.0, adj_spans)
        cfg_adj = ProjectConfig(title="AdjacentLocksBars")
        cfg_adj.video.cut_mode = "bars"
        cfg_adj.video.max_clip_seconds = 6.0
        _assert_clean_locks(
            build_manifest(cfg_adj, a_adj, "", "Neon", llm=None),
            adj_spans,
            cfg_adj.video.max_clip_seconds,
        )


def test_editorial_lock_corner_cases_onbar_tail_touching_and_min_clip() -> None:
    from mvdirector.planning.segmenter import editorial_lock_spans

    def _mk_analysis(
        dur: float,
        spans: list[tuple[float, float]],
        *,
        tail_start: float | None = None,
        chorus_at: float | None = None,
    ) -> Analysis:
        beats, bars = _beats_bars(dur, 120.0)
        events = [
            StemAutopsyEvent(
                event_id=f"evt_corner_{i}",
                stem="drums",
                type="drum_dropout_void",
                audio_start_sec=ls,
                audio_end_sec=le,
                visual_trigger_sec=max(0.0, round(ls - 2 / 24, 3)),
                director_cue="suppress_cuts_enforce_camera_glide",
                layer="edit_cadence",
                editorial_lock=True,
            )
            for i, (ls, le) in enumerate(spans)
        ]
        lyrics = (
            [
                LyricLine(text="verse line", start=2.0, end=14.0, section="Verse 1"),
                LyricLine(text="chorus line", start=chorus_at, end=dur - 2.0, section="Chorus"),
            ]
            if chorus_at is not None
            else []
        )
        return Analysis(
            duration=dur,
            tempo_bpm=120.0,
            beats=beats,
            bars=bars,
            bar_intensity=[0.6] * len(bars),
            vocal_windows=[],
            lyric_lines=lyrics,
            cut_features=(
                CutFeatures(bar_energy=[0.6] * len(bars), tail_start=tail_start)
                if tail_start is not None
                else None
            ),
            stem_autopsy=StemAutopsyReport(
                track_id="lock_corner_test",
                bpm=120.0,
                target_fps=24,
                pre_beat_anticipation_frames=2,
                events=events,
            ),
        )

    def _assert_locks_respected(
        manifest: Manifest,
        spans: list[tuple[float, float]],
        max_clip: float,
        *,
        min_clip: float | None = None,
    ) -> None:
        cuts = [s.end for s in manifest.shots[:-1]]
        assert all(s.duration <= max_clip + 1e-6 for s in manifest.shots)
        if min_clip is not None:
            assert all(s.duration >= min_clip - 1e-6 for s in manifest.shots), [
                (s.id, s.start, s.end, s.duration) for s in manifest.shots
            ]
        for ls, le in spans:
            interior = [c for c in cuts if ls + 0.05 < c < le - 0.05]
            assert interior == [], f"Unexpected interior cuts {interior} inside [{ls}, {le}]"
            overlapping = [s for s in manifest.shots if min(s.end, le) > max(s.start, ls) + 1e-3]
            assert overlapping and all(not s.allow_cuts for s in overlapping)

    # Bug 1: Filtered DP fallback must never fall back to unfiltered _run_dp(inner).
    for lock_span in ([(17.0, 24.5)], [(16.3, 24.3)]):
        a_dp = _mk_analysis(40.0, lock_span, chorus_at=16.0)
        cfg_dp = ProjectConfig(title=f"LockDPFallback_{lock_span[0][0]}")
        cfg_dp.video.cut_mode = "scored"
        cfg_dp.music.genre = "ballad"
        _assert_locks_respected(
            build_manifest(cfg_dp, a_dp, "", "Neon", llm=None),
            lock_span,
            cfg_dp.video.max_clip_seconds,
        )

    # Bug 2: CutFeatures.tail_start preceding an editorial lock in scored mode.
    for tail_s in (34.0, 36.0):
        a_tail = _mk_analysis(50.0, [(40.0, 44.0)], tail_start=tail_s)
        cfg_tail = ProjectConfig(title=f"TailBeforeLock_{tail_s}")
        cfg_tail.video.cut_mode = "scored"
        _assert_locks_respected(
            build_manifest(cfg_tail, a_tail, "", "Neon", llm=None),
            [(40.0, 44.0)],
            cfg_tail.video.max_clip_seconds,
        )

    # Bug 3: Touching locks remain distinct (overlapping locks still merge).
    touching_spans = [(16.0, 18.0), (18.0, 24.0)]
    a_touch = _mk_analysis(40.0, touching_spans)
    assert editorial_lock_spans(a_touch) == [
        TimeSpan(start=16.0, end=18.0),
        TimeSpan(start=18.0, end=24.0),
    ]
    a_overlap = _mk_analysis(40.0, [(16.0, 18.5), (18.0, 20.0)])
    assert editorial_lock_spans(a_overlap) == [TimeSpan(start=16.0, end=20.0)]
    for mode in ("bars", "phrases", "scored"):
        cfg_touch = ProjectConfig(title=f"TouchingLocks_{mode}")
        cfg_touch.video.cut_mode = mode
        cfg_touch.video.phrase_dp_slicing = mode == "phrases"
        cfg_touch.video.max_clip_seconds = 6.0
        _assert_locks_respected(
            build_manifest(cfg_touch, a_touch, "", "Neon", llm=None),
            touching_spans,
            cfg_touch.video.max_clip_seconds,
            min_clip=cfg_touch.video.min_clip_seconds if mode != "scored" else None,
        )

    # Bug 4: Exact 6.0s lock [16.0, 22.0] in bars mode respects both min_clip and max_clip.
    a_6s = _mk_analysis(40.0, [(16.0, 22.0)])
    cfg_6s = ProjectConfig(title="Bars6sLockMinClip")
    cfg_6s.video.cut_mode = "bars"
    cfg_6s.video.max_clip_seconds = 6.0
    cfg_6s.video.min_clip_seconds = 2.5
    m_6s = build_manifest(cfg_6s, a_6s, "", "Neon", llm=None)
    _assert_locks_respected(m_6s, [(16.0, 22.0)], 6.0, min_clip=2.5)
    cuts_6s = [0.0, *(s.end for s in m_6s.shots)]
    assert cuts_6s[4:7] == [16.0, 22.0, 28.0]


def test_editorial_lock_1ms_5ms_and_asymmetric_end_stubs() -> None:
    from mvdirector.planning.segmenter import _absorb_lock_stubs, _split_preserving_locks

    def _mk_lock_analysis(
        dur: float,
        bpm: float,
        spans: list[tuple[float, float]],
        *,
        tail_start: float | None = None,
        chorus_at: float | None = None,
        vocal_turns: Sequence[tuple[float, float, str]] = (),
    ) -> Analysis:
        beats, bars = _beats_bars(dur, bpm)
        events = [
            StemAutopsyEvent(
                event_id=f"evt_r5_{i}",
                stem="drums",
                type="drum_dropout_void",
                audio_start_sec=ls,
                audio_end_sec=le,
                visual_trigger_sec=max(0.0, round(ls - 2 / 24, 3)),
                director_cue="suppress_cuts_enforce_camera_glide",
                layer="edit_cadence",
                editorial_lock=True,
            )
            for i, (ls, le) in enumerate(spans)
        ]
        lyrics = (
            [
                LyricLine(text="verse line", start=2.0, end=chorus_at - 1.0, section="Verse 1"),
                LyricLine(text="chorus line", start=chorus_at, end=dur - 2.0, section="Chorus"),
            ]
            if chorus_at is not None
            else []
        )
        return Analysis(
            duration=dur,
            tempo_bpm=bpm,
            beats=beats,
            bars=bars,
            bar_intensity=[0.6] * len(bars),
            vocal_windows=[],
            vocal_turns=[VocalTurn(start=s, end=e, voice=v) for s, e, v in vocal_turns],
            lyric_lines=lyrics,
            cut_features=(
                CutFeatures(bar_energy=[0.6] * len(bars), tail_start=tail_start)
                if tail_start is not None
                else None
            ),
            stem_autopsy=StemAutopsyReport(
                track_id="lock_r5_test",
                bpm=bpm,
                target_fps=24,
                pre_beat_anticipation_frames=2,
                events=events,
            ),
        )

    def _assert_strict_locks(
        manifest: Manifest,
        spans: list[tuple[float, float]],
        max_clip: float,
        *,
        min_clip: float | None = None,
    ) -> None:
        cuts = [s.end for s in manifest.shots[:-1]]
        assert all(s.duration <= max_clip + 1e-6 for s in manifest.shots), [
            (s.id, s.start, s.end, s.duration) for s in manifest.shots
        ]
        if min_clip is not None:
            assert all(s.duration >= min_clip - 1e-6 for s in manifest.shots), [
                (s.id, s.start, s.end, s.duration) for s in manifest.shots
            ]
        for ls, le in spans:
            interior = [c for c in cuts if ls + 1e-3 < c < le - 1e-3]
            assert interior == [], f"Unexpected interior cuts {interior} inside [{ls}, {le}]"
            overlapping = [s for s in manifest.shots if min(s.end, le) > max(s.start, ls) + 1e-3]
            assert overlapping and all(not s.allow_cuts for s in overlapping)

    # Defect 1a: Direct _split_preserving_locks with 1ms-offset max_clip lock.
    direct = _split_preserving_locks(10.0, 16.5, 6.0, [TimeSpan(start=10.001, end=16.001)])
    assert [round(x, 3) for x in direct] == [10.001, 16.001, 16.5]

    # Defect 1b: 1ms-offset max_clip locks in bars, scored Bug 1 fallback, and scored Bug 2 tail.
    cfg_bars = ProjectConfig(title="Bars1ms")
    cfg_bars.video.cut_mode = "bars"
    cfg_bars.video.max_clip_seconds = 6.0
    cfg_bars.video.min_clip_seconds = 2.5
    m_bars_1ms = build_manifest(
        cfg_bars, _mk_lock_analysis(40.0, 120.0, [(16.001, 22.001)]), "", "Neon", llm=None
    )
    _assert_strict_locks(m_bars_1ms, [(16.001, 22.001)], 6.0, min_clip=2.5)
    assert [0.0, *(s.end for s in m_bars_1ms.shots)][3:7] == [12.0, 16.001, 22.001, 28.0]

    cfg_b1 = ProjectConfig(title="ScoredB1_1ms")
    cfg_b1.video.cut_mode = "scored"
    cfg_b1.music.genre = "ballad"
    _assert_strict_locks(
        build_manifest(
            cfg_b1,
            _mk_lock_analysis(32.0, 110.0, [(15.274, 23.274)], chorus_at=15.273),
            "",
            "Neon",
            llm=None,
        ),
        [(15.274, 23.274)],
        cfg_b1.video.max_clip_seconds,
    )

    cfg_tail = ProjectConfig(title="ScoredTail_1ms")
    cfg_tail.video.cut_mode = "scored"
    _assert_strict_locks(
        build_manifest(
            cfg_tail,
            _mk_lock_analysis(46.0, 120.0, [(34.001, 42.001)], tail_start=34.0),
            "",
            "Neon",
            llm=None,
        ),
        [(34.001, 42.001)],
        cfg_tail.video.max_clip_seconds,
    )

    # Defect 1c: 5ms-offset locks across bars, phrases_dp, and scored (1e-3 interior tolerance).
    for span in ((16.005, 22.005), (15.995, 21.995)):
        for mode in ("bars", "phrases", "scored"):
            cfg_5ms = ProjectConfig(title=f"Lock5ms_{span[0]}_{mode}")
            cfg_5ms.video.cut_mode = mode
            cfg_5ms.video.phrase_dp_slicing = mode == "phrases"
            cfg_5ms.video.max_clip_seconds = 6.0
            cfg_5ms.video.min_clip_seconds = 2.5
            _assert_strict_locks(
                build_manifest(
                    cfg_5ms, _mk_lock_analysis(40.0, 120.0, [span]), "", "Neon", llm=None
                ),
                [span],
                6.0,
                min_clip=2.5 if mode != "scored" else None,
            )

    # Defect 2a: Asymmetric end stub before song end ([34.0, 38.0] on dur=40.0).
    m_end_stub = build_manifest(
        cfg_bars, _mk_lock_analysis(40.0, 120.0, [(34.0, 38.0)]), "", "Neon", llm=None
    )
    _assert_strict_locks(m_end_stub, [(34.0, 38.0)], 6.0, min_clip=2.5)
    assert [0.0, *(s.end for s in m_end_stub.shots)][-3:] == [28.0, 34.0, 40.0]

    # Defect 2b: Asymmetric end stub before protected duet handoff ([18.0, 22.0] before 24.0).
    m_duet_stub = build_manifest(
        cfg_bars,
        _mk_lock_analysis(
            40.0,
            120.0,
            [(18.0, 22.0)],
            vocal_turns=[(0.0, 23.8, "voice_1"), (24.2, 38.0, "voice_2")],
        ),
        "",
        "Neon",
        llm=None,
    )
    _assert_strict_locks(m_duet_stub, [(18.0, 22.0)], 6.0, min_clip=2.5)
    assert [0.0, *(s.end for s in m_duet_stub.shots)][3:7] == [12.0, 18.0, 24.0, 28.0]

    # Defect 2c: Symmetric start-stub & shift-assisted swap in _absorb_lock_stubs.
    a_24 = _mk_lock_analysis(24.0, 120.0, [])
    assert _absorb_lock_stubs(
        [0.0, 6.0, 12.0, 14.0, 20.0, 24.0],
        a_24,
        cfg_bars.video,
        [TimeSpan(start=14.0, end=18.0)],
        {12.0},
        [],
    ) == [0.0, 6.0, 12.0, 18.0, 24.0]
    res_shift_left = _absorb_lock_stubs(
        [0.0, 4.0, 10.0, 16.0, 22.0, 24.0],
        a_24,
        cfg_bars.video,
        [TimeSpan(start=18.0, end=22.0)],
        set(),
        [],
    )
    assert all(
        2.5 - 1e-6 <= b - a <= 6.0 + 1e-6 for a, b in zip(res_shift_left[:-1], res_shift_left[1:])
    )
    assert not any(18.0 + 1e-3 < c < 22.0 - 1e-3 for c in res_shift_left)


def test_descending_scale_progression_preserved_and_widened_prose_reconciled() -> None:
    """Bug #5: Pull-back scale progressions must not be reversed and widened prompts stay synced."""
    bible = VisualBible(
        interpretation=build_manifest(
            ProjectConfig(title="Tmp"),
            Analysis(
                duration=20.0,
                tempo_bpm=120.0,
                beats=[0.0, 0.5],
                bars=[0.0],
                bar_intensity=[0.5],
                vocal_windows=[],
            ),
            "",
            "Pop",
            llm=None,
        ).visual_bible.interpretation
    )
    assert bible.interpretation is not None
    bible.interpretation.section_beats = [
        SectionBeat(
            section="Outro",
            target_asl_sec=4.0,
            shot_scale_progression=[
                Framing.CLOSE_UP,
                Framing.MEDIUM_CLOSE,
                Framing.MEDIUM,
                Framing.WIDE,
            ],
            visual_setup="E",
        )
    ]
    shots = [
        Shot(
            id=f"s{i + 1:03d}",
            index=i,
            start=i * 4.0,
            end=(i + 1) * 4.0,
            section="Outro",
            type=ShotType.PERFORMANCE,
            framing=Framing.CLOSE_UP,
            still_prompt="Close-up of the singer standing in the doorway.",
            audio_slice={
                "path": f"assets/audio_slices/s{i + 1:03d}.wav",
                "start": 0.0,
                "end": 4.0,
                "head_handle": 0.0,
            },
            num_frames=97,
        )
        for i in range(4)
    ]
    _enforce_section_scale_progression(shots, bible, Framing.MEDIUM_CLOSE)
    assert [s.framing for s in shots] == [
        Framing.CLOSE_UP,
        Framing.MEDIUM_CLOSE,
        Framing.MEDIUM,
        Framing.WIDE,
    ]
    assert shots[-1].spec is not None and shots[-1].spec.framing is Framing.WIDE
    rendered_last = prompts.compose_still_prompt(
        Manifest(title="Scale", duration=16.0, fps=24, visual_bible=bible, shots=shots),
        shots[-1],
    )
    assert rendered_last.startswith("Wide shot")
    assert "close-up" not in rendered_last.lower()


def test_scrub_literal_traps_single_pass_avoids_double_substitution() -> None:
    """Bug #6: Overlapping traps + shared napkin_motif word must not double-substitute."""
    out = _scrub_literal_traps(
        "Frame s001, driving through the rain at midnight.",
        ["driving through the rain", "rain"],
        "Silhouette in neon rain.",
    )
    assert out.lower().count("silhouette in neon") == 1


def test_mid_batch_llm_error_and_scored_without_cut_features() -> None:
    """Gap: Partial LLM batch failure + scored_cutter with cut_features=None keeps Doc 2 guards."""
    beats = [round(i * 0.5, 3) for i in range(200)]
    bars = beats[::4]
    analysis = Analysis(
        duration=100.0,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=[0.5] * len(bars),
        vocal_windows=[TimeSpan(start=10.0, end=85.0)],
        lyric_lines=[
            LyricLine(
                text="Hold the static",
                section="Verse 1",
                start=10.0,
                end=45.0,
                timing_source="aligned",
            ),
            LyricLine(
                text="We count the seconds",
                section="Chorus 1",
                start=45.0,
                end=85.0,
                timing_source="aligned",
            ),
        ],
        cut_features=None,
        blind_gut=BlindGutProfile(
            duration_sec=100.0,
            physical_temperature=PhysicalTemperature(),
            fatigue_zones=[FatigueZone(start_sec=50.0, end_sec=75.0, severity=0.85)],
        ),
        stem_autopsy=StemAutopsyReport(
            track_id="partial_llm",
            bpm=120.0,
            target_fps=24,
            pre_beat_anticipation_frames=2,
            events=[
                StemAutopsyEvent(
                    event_id="evt_001",
                    stem="drums",
                    type="drum_dropout_void",
                    audio_start_sec=60.0,
                    audio_end_sec=64.0,
                    visual_trigger_sec=59.917,
                    director_cue="suppress_cuts_enforce_camera_glide",
                    layer="edit_cadence",
                    editorial_lock=True,
                )
            ],
            fatigue_override_zones=[FatigueZone(start_sec=50.0, end_sec=75.0, severity=0.85)],
        ),
    )

    class _PartialFailLLM:
        def __init__(self) -> None:
            self.batch_calls = 0

        def complete_json(
            self, *, system: str, content: list[dict[str, Any]], schema: type[Any]
        ) -> Any:
            if schema is BibleReply:
                return BibleReply.model_validate(
                    {
                        "style": "Neon",
                        "palette": "cobalt, amber",
                        "lighting": "rim",
                        "negative_prompt": "blurry",
                        "settings": [{"name": "Hallway", "description": "hall"}],
                        "interpretation": {
                            "meaning": "Test",
                            "anchor_lines": ["Hold the static", "We count the seconds"],
                            "literal_traps": ["neon glare"],
                        },
                    }
                )
            self.batch_calls += 1
            if self.batch_calls >= 2:
                raise LLMError("batch 2 malformed json")
            return ShotBatchReply(shots=[])

    cfg = ProjectConfig(title="PartialLLM")
    cfg.video.cut_mode = "scored"
    cfg.llm.shots_per_request = 4
    manifest = build_manifest(cfg, analysis, "", "Neon", llm=_PartialFailLLM())  # type: ignore[arg-type]
    assert manifest.visual_bible.escalation_anchor_sec is not None
    assert manifest.visual_bible.escalation_anchor_sec <= 90.0
    cuts = [s.end for s in manifest.shots[:-1]]
    assert not any(60.0 + 1e-3 < c < 64.0 - 1e-3 for c in cuts)

    pts = scored_cutter.scored_cut_points(analysis, cfg.video)
    assert pts[0] == 0.0 and pts[-1] == 100.0


def test_narrative_doc2_scored_transitions_and_unsorted_beats_in_stem_autopsy() -> None:
    """Gap: VideoStyle.NARRATIVE + scored blend transitions + unsorted/non-finite beats."""
    sr = 44100
    dur = 96.0
    t = np.arange(int(dur * sr), dtype=np.float64) / sr
    bass_mono = np.where((t >= 40.0) & (t < 44.0), 0.4, 0.05) * np.sin(2 * np.pi * 45.0 * t)
    bass = np.column_stack([bass_mono, bass_mono]).astype(np.float64)
    rep = sa.analyze_stem_autopsy(
        {"bass": bass},
        sr=sr,
        beats=[10.0, -1.0, float("nan"), 0.5, 10.0, 2.0],
        downbeats=[8.0, float("inf"), 0.0, 4.0],
        bpm=120.0,
        use_ml=False,
    )
    assert StemAutopsyReport.model_validate(rep.model_dump()) == rep

    beats = [round(i * 0.5, 3) for i in range(int(dur * 2))]
    bars = beats[::4]
    analysis = Analysis(
        duration=dur,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=[0.4 if b < 48.0 else 0.85 for b in bars],
        vocal_windows=[TimeSpan(start=10.0, end=80.0)],
        lyric_lines=[
            LyricLine(
                text="Quiet start",
                section="Verse 1",
                start=10.0,
                end=48.0,
                timing_source="aligned",
            ),
            LyricLine(
                text="Rising flame",
                section="Chorus 1",
                start=48.0,
                end=80.0,
                timing_source="aligned",
            ),
        ],
        cut_features=CutFeatures(
            bar_energy=[0.4 if b < 48.0 else 0.85 for b in bars],
            beat_strength=[0.2 if b < 48.0 else 0.9 for b in beats],
            beat_harmonic_change=[0.7 if i % 8 == 0 else 0.1 for i in range(len(beats))],
            chord_changes=[12.0, 48.0],
            cadences=[48.0],
            tail_start=88.0,
        ),
        stem_autopsy=rep,
    )
    cfg = ProjectConfig(title="NarrativeDoc2")
    cfg.planning.video_style = VideoStyle.NARRATIVE
    cfg.video.cut_mode = "scored"
    cfg.music.genre = "ballad"
    manifest = build_manifest(cfg, analysis, "", "Acoustic ballad", llm=None)
    assert all(s.type is ShotType.PERFORMANCE for s in manifest.shots)
    assert manifest.visual_bible.escalation_anchor_sec is not None
    assert manifest.visual_bible.escalation_anchor_sec <= 90.0
    assert any(s.transition_in == "blend" for s in manifest.shots[1:])


def test_r2_bug3_mixed_and_arch_scale_progressions_preserved() -> None:
    """R2 Bug #3: Arch [WIDE, CLOSE_UP, WIDE] and mixed [WIDE, CLOSE_UP, MEDIUM] arcs enforced."""
    bible = VisualBible(
        interpretation=build_manifest(
            ProjectConfig(title="Tmp"),
            Analysis(
                duration=20.0,
                tempo_bpm=120.0,
                beats=[0.0, 0.5],
                bars=[0.0],
                bar_intensity=[0.5],
                vocal_windows=[],
            ),
            "",
            "Pop",
            llm=None,
        ).visual_bible.interpretation
    )
    assert bible.interpretation is not None

    # 3A: Arch progression [WIDE, CLOSE_UP, WIDE] must not be truncated by dict.fromkeys.
    bible.interpretation.section_beats = [
        SectionBeat(
            section="Chorus 1",
            target_asl_sec=4.0,
            shot_scale_progression=[Framing.WIDE, Framing.CLOSE_UP, Framing.WIDE],
            visual_setup="B",
        )
    ]
    arch_shots = [
        Shot(
            id=f"s{i + 1:03d}",
            index=i,
            start=i * 4.0,
            end=(i + 1) * 4.0,
            section="Chorus 1",
            type=ShotType.PERFORMANCE,
            framing=Framing.CLOSE_UP,
            still_prompt="Close-up of the singer standing in the doorway.",
            audio_slice={
                "path": f"assets/audio_slices/s{i + 1:03d}.wav",
                "start": 0.0,
                "end": 4.0,
                "head_handle": 0.0,
            },
            num_frames=97,
        )
        for i in range(3)
    ]
    _enforce_section_scale_progression(arch_shots, bible, Framing.MEDIUM_CLOSE)
    assert [s.framing for s in arch_shots] == [Framing.WIDE, Framing.CLOSE_UP, Framing.WIDE]

    # 3B: Peak-and-release [WIDE, CLOSE_UP, MEDIUM] must not skip monotonic
    # [WIDE, WIDE, MEDIUM, MEDIUM].
    bible.interpretation.section_beats = [
        SectionBeat(
            section="Bridge",
            target_asl_sec=4.0,
            shot_scale_progression=[Framing.WIDE, Framing.CLOSE_UP, Framing.MEDIUM],
            visual_setup="D",
        )
    ]
    mono_shots = [
        Shot(
            id=f"s{i + 1:03d}",
            index=i,
            start=i * 4.0,
            end=(i + 1) * 4.0,
            section="Bridge",
            type=ShotType.PERFORMANCE,
            framing=f,
            still_prompt="Medium shot of the singer.",
            audio_slice={
                "path": f"assets/audio_slices/s{i + 1:03d}.wav",
                "start": 0.0,
                "end": 4.0,
                "head_handle": 0.0,
            },
            num_frames=97,
        )
        for i, f in enumerate([Framing.WIDE, Framing.WIDE, Framing.MEDIUM, Framing.MEDIUM])
    ]
    _enforce_section_scale_progression(mono_shots, bible, Framing.MEDIUM_CLOSE)
    assert Framing.CLOSE_UP in [s.framing for s in mono_shots]


def test_r2_bug4_framing_reconciliation_syncs_motion_prompt_and_broll_still_prompt() -> None:
    """R2 Bug #4: motion_prompt and BROLL prompts stay synced without human crops on BROLL."""
    beats = [round(i * 0.5, 3) for i in range(40)]
    bars = beats[::4]
    analysis = Analysis(
        duration=20.0,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=[0.6] * len(bars),
        vocal_windows=[TimeSpan(start=0.5, end=19.5)],
        lyric_lines=[
            LyricLine(
                text="Hold the static until the glass gives way",
                section="Chorus 1",
                start=0.5,
                end=19.5,
                timing_source="aligned",
            )
        ],
    )

    class _WideOnLipsyncLLM:
        def complete_json(
            self, *, system: str, content: list[dict[str, Any]], schema: type[Any]
        ) -> Any:
            del system
            prompt_text = "\n".join(str(b.get("text", "")) for b in content)
            if schema is BibleReply:
                return BibleReply.model_validate(
                    {
                        "style": "Pop",
                        "palette": "cobalt, amber",
                        "lighting": "rim",
                        "negative_prompt": "blurry",
                        "settings": [{"name": "Hallway", "description": "hall"}],
                        "interpretation": {
                            "meaning": "Test",
                            "section_beats": [
                                {
                                    "section": "Chorus 1",
                                    "target_asl_sec": 4.0,
                                    "shot_scale_progression": ["wide", "medium_close"],
                                    "visual_setup": "A",
                                }
                            ],
                        },
                    }
                )
            shots: list[ShotCreative] = []
            for line in prompt_text.splitlines():
                m = re.search(r"- id=(s\d+)", line)
                if not m:
                    continue
                shots.append(
                    ShotCreative(
                        id=m.group(1),
                        type=ShotType.LIPSYNC,
                        framing=Framing.WIDE,
                        setting="Hallway",
                        still_prompt="Wide shot of the singer standing in the doorway.",
                        motion_prompt="Wide shot tracking along the singer from head to toe.",
                    )
                )
            return ShotBatchReply(shots=shots)

    cfg = ProjectConfig(title="MotionReconcile")
    cfg.planning.lipsync_widest_framing = Framing.MEDIUM_CLOSE
    manifest = build_manifest(cfg, analysis, "", "Pop", llm=_WideOnLipsyncLLM())  # type: ignore[arg-type]
    assert all("wide shot" not in s.still_prompt.lower() for s in manifest.shots)
    assert all("wide shot" not in s.motion_prompt.lower() for s in manifest.shots)

    # 4B: _enforce_section_scale_progression widening BROLL & PERFORMANCE reconciles both prompts.
    bible = VisualBible(interpretation=manifest.visual_bible.interpretation)
    assert bible.interpretation is not None
    bible.interpretation.section_beats = [
        SectionBeat(
            section="Outro",
            target_asl_sec=4.0,
            shot_scale_progression=[Framing.CLOSE_UP, Framing.WIDE],
            visual_setup="E",
        )
    ]
    shots = [
        Shot(
            id="s001",
            index=0,
            start=0.0,
            end=4.0,
            section="Outro",
            type=ShotType.PERFORMANCE,
            framing=Framing.CLOSE_UP,
            still_prompt="Close-up of the singer standing in the doorway.",
            motion_prompt="Close-up slow push-in on the singer's face.",
            audio_slice={
                "path": "assets/audio_slices/s001.wav",
                "start": 0.0,
                "end": 4.0,
                "head_handle": 0.0,
            },
            num_frames=97,
        ),
        Shot(
            id="s002",
            index=1,
            start=4.0,
            end=8.0,
            section="Outro",
            type=ShotType.BROLL,
            framing=Framing.CLOSE_UP,
            still_prompt="Close-up of a cracked teacup on the counter, uninhabited.",
            motion_prompt="Close-up drift across the teacup.",
            audio_slice={
                "path": "assets/audio_slices/s002.wav",
                "start": 4.0,
                "end": 8.0,
                "head_handle": 0.0,
            },
            num_frames=97,
        ),
    ]
    _enforce_section_scale_progression(shots, bible, Framing.MEDIUM_CLOSE)
    assert shots[1].framing is Framing.WIDE
    assert shots[1].spec is not None and shots[1].spec.framing is Framing.WIDE
    broll_manifest = Manifest(
        title="BrollScale", duration=8.0, fps=24, visual_bible=bible, shots=shots
    )
    rendered_still = prompts.compose_still_prompt(broll_manifest, shots[1])
    rendered_motion = prompts.compose_motion_prompt(broll_manifest, shots[1])
    assert rendered_still.startswith("Wide shot")
    assert "close-up" not in rendered_still.lower()
    assert "uninhabited" in rendered_still.lower()
    for human_crop in ("full-body", "head-and-shoulders", "waist up", "chest up"):
        assert human_crop not in rendered_still.lower()
        assert human_crop not in rendered_motion.lower()


def test_r3_bug2_reconcile_framing_prose_waist_up_and_tight_crop_transitions() -> None:
    """R3 Bug #2: Widening MEDIUM->WIDE and clamping CLOSE_UP->MEDIUM_CLOSE reconcile crops."""
    bible = VisualBible(
        style="cinematic 35mm",
        palette="cobalt, amber",
        lighting="warm key",
        interpretation=SongInterpretation(
            section_beats=[
                SectionBeat(
                    section="Outro",
                    shot_scale_progression=[Framing.CLOSE_UP, Framing.WIDE],
                )
            ]
        ),
    )
    shots = [
        Shot(
            id="s001",
            index=0,
            start=0.0,
            end=4.0,
            section="Outro",
            type=ShotType.PERFORMANCE,
            framing=Framing.CLOSE_UP,
            still_prompt="Close-up of the singer in the hallway.",
            motion_prompt="Close-up slow push-in.",
            audio_slice={"path": "a.wav", "start": 0.0, "end": 4.0, "head_handle": 0.0},
            num_frames=97,
        ),
        Shot(
            id="s002",
            index=1,
            start=4.0,
            end=8.0,
            section="Outro",
            type=ShotType.PERFORMANCE,
            framing=Framing.MEDIUM,
            still_prompt="From the waist up, the singer leans on the rail.",
            motion_prompt="From the waist up, the camera tracks right.",
            audio_slice={"path": "b.wav", "start": 4.0, "end": 8.0, "head_handle": 0.0},
            num_frames=97,
        ),
    ]
    _enforce_section_scale_progression(shots, bible, Framing.MEDIUM_CLOSE)
    assert shots[1].framing is Framing.WIDE
    assert shots[1].spec is not None and shots[1].spec.framing is Framing.WIDE

    manifest = Manifest(title="CropCheck", duration=8.0, fps=24, visual_bible=bible, shots=shots)
    composed = prompts.compose_still_prompt(manifest, shots[1])
    composed_motion = prompts.compose_motion_prompt(manifest, shots[1])
    assert "waist up" not in composed.lower()
    assert "waist up" not in composed_motion.lower()

    # CLOSE_UP -> MEDIUM_CLOSE rendering must not leave "Head-and-shoulders" behind.
    from mvdirector.models import update_shot_spec

    duet_shot = shots[0].model_copy(deep=True)
    update_shot_spec(
        duet_shot,
        framing=Framing.MEDIUM_CLOSE,
        still_scene="Head-and-shoulders shot of Alice and Bob singing together.",
    )
    duet_text = prompts.compose_still_prompt(manifest, duet_shot)
    assert "head-and-shoulders" not in duet_text.lower()
    assert duet_text.startswith("Medium close-up")

    # WIDE -> CLOSE_UP renders head-and-shoulders and strips lower-crop prose cleanly.
    tight_shot = shots[0].model_copy(deep=True)
    update_shot_spec(
        tight_shot,
        framing=Framing.CLOSE_UP,
        still_scene="From the waist up, the singer walks.",
    )
    tight_text = prompts.compose_still_prompt(manifest, tight_shot)
    assert tight_text.startswith("Close-up")
    assert "waist up" not in tight_text.lower()

    # CLOSE_UP -> MEDIUM renders waist-up and strips tight head-and-shoulders prose.
    med_shot = shots[0].model_copy(deep=True)
    update_shot_spec(
        med_shot,
        framing=Framing.MEDIUM,
        still_scene="Head-and-shoulders of the singer at the window.",
    )
    med_text = prompts.compose_still_prompt(manifest, med_shot)
    assert med_text.startswith("Medium shot")
    assert "head-and-shoulders" not in med_text.lower()

    # BROLL (shows_singer=False) renders framing cleanly without injecting human crops into scene.
    for target in (Framing.WIDE, Framing.MEDIUM, Framing.MEDIUM_CLOSE, Framing.CLOSE_UP):
        broll_shot = shots[0].model_copy(
            deep=True,
            update={"type": ShotType.BROLL, "character": None, "characters": [], "singers": []},
        )
        update_shot_spec(
            broll_shot,
            framing=target,
            still_scene="Close-up of a teacup on the sill.",
        )
        broll_out = prompts.compose_still_prompt(manifest, broll_shot)
        for human_crop in ("full-body", "head-and-shoulders", "waist up", "chest up"):
            assert human_crop not in broll_out.lower()


class _WidenedThenHeroTightLLM(LLMClient):
    supports_audio = False

    def complete_json(  # type: ignore[override]
        self, *, system: str, content: list[dict[str, Any]], schema: type[Any]
    ) -> Any:
        if schema is AudioListeningNotes:
            return AudioListeningNotes(meter_and_groove="4/4", atmosphere_and_subtext="tense")
        if schema is BibleReply:
            return BibleReply(
                interpretation=SongInterpretationReply(
                    meaning="Conflict in neon alley",
                    tone="tense",
                    music_feel="steady 120 BPM",
                    visual_motifs=["backlit doorway"],
                    literal_traps=[],
                    lyric_music_friction="quiet voice over heavy synth",
                    anchor_lines=["hold the quiet light", "walk into the rain"],
                    napkin_motif="lone figure in doorway",
                    section_beats=[
                        SectionBeatReply(
                            section="Intro",
                            emotion="restrained",
                            visual_beat="Opening frame",
                            camera_energy="slow drift",
                            target_asl_sec=4.0,
                            shot_scale_progression=[Framing.WIDE, Framing.MEDIUM],
                            visual_setup="A",
                        ),
                    ],
                ),
                appearance="dark hair",
                invariants="silver ring",
                style="cinematic 35mm",
                palette="cobalt, amber",
                lighting="backlit rain",
                dominant_hues=["cobalt blue", "warm amber"],
                camera_physics="slow dolly",
                deliberate_subversion="",
                setup_blueprint=[
                    SetupBlueprintReply(
                        setup="A",
                        section="Intro",
                        sections=["Intro"],
                        start_sec=0.0,
                        end_sec=8.0,
                        energy=4,
                    )
                ],
                escalation_anchor_sec=None,
                negative_prompt="blurry",
                settings=[
                    SetReply(
                        name="Neon Alley",
                        sections=["Intro"],
                        description="Wet neon alley",
                    )
                ],
                props=[],
                concept="alley",
                characters=[
                    CharacterReply(
                        id="elena",
                        name="Elena",
                        appearance="dark hair",
                        wardrobe=[WardrobeReply(id="coat", description="black coat")],
                    )
                ],
            )
        if schema is ShotBatchReply:
            return ShotBatchReply(
                shots=[
                    ShotCreative(
                        id="s001",
                        type=ShotType.PERFORMANCE,
                        framing=Framing.MEDIUM,
                        setting="Neon Alley",
                        still_prompt="From the waist up, Elena leans on the rail.",
                        motion_prompt="From the waist up, Elena moves slowly.",
                        character="elena",
                        anchor_line="hold the quiet light",
                        visual_setup="A",
                    ),
                    ShotCreative(
                        id="s002",
                        type=ShotType.PERFORMANCE,
                        framing=Framing.MEDIUM,
                        setting="Neon Alley",
                        still_prompt="Medium shot of Elena looking down the alley.",
                        motion_prompt="Medium shot, slow drift.",
                        character="elena",
                        visual_setup="A",
                    ),
                ]
            )
        raise AssertionError(f"Unexpected schema {schema}")


def test_r4_bug1_standalone_full_body_roundtrip_contradiction_in_build_manifest() -> None:
    """Widening MEDIUM->WIDE creates standalone 'Full-body', which hero_tight fails to rewrite."""
    cfg = ProjectConfig(title="R4MinorRepro")
    cfg.video.cut_mode = "bars"
    cfg.video.min_clip_seconds = 2.0
    cfg.video.max_clip_seconds = 6.0
    cfg.planning.video_style = VideoStyle.NARRATIVE

    beats, bars = _beats_bars(8.0, 120.0)
    analysis = Analysis(
        duration=8.0,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=[0.9, 0.9, 0.3, 0.3],
        vocal_windows=[],
        lyric_lines=[
            LyricLine(
                text="hold the quiet light",
                section="Intro",
                start=0.0,
                end=4.0,
                timing_source="aligned",
            ),
            LyricLine(
                text="walk into the rain",
                section="Intro",
                start=4.0,
                end=8.0,
                timing_source="aligned",
            ),
        ],
    )

    manifest = build_manifest(
        cfg,
        analysis,
        "[Intro]\nhold the quiet light\nwalk into the rain\n",
        "cinematic noir",
        _WidenedThenHeroTightLLM(),
    )
    hero = manifest.shots[0]
    assert hero.framing is Framing.MEDIUM_CLOSE

    still_composed = prompts.compose_still_prompt(manifest, hero)
    motion_composed = prompts.compose_motion_prompt(manifest, hero)

    assert "full-body" not in hero.still_prompt.lower()
    assert "full-body" not in hero.motion_prompt.lower()
    assert "full-body" not in still_composed.lower()
    assert "full-body" not in motion_composed.lower()


def test_r4_bug1_reconcile_narrowing_standalone_full_body_across_tighter_framings() -> None:
    """Narrowing standalone 'Full-body' prose strips full-body at render time."""
    from mvdirector.models import update_shot_spec
    from mvdirector.planning.renderer import _scrub_prose_framing

    bible = VisualBible(style="cinematic 35mm", palette="cobalt", lighting="backlit")
    base_shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        section="Intro",
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="Full-body, Elena leans on the rail.",
        motion_prompt="Full-body, Elena moves slowly.",
        audio_slice={"path": "a.wav", "start": 0.0, "end": 4.0, "head_handle": 0.0},
        num_frames=97,
    )
    manifest = Manifest(
        title="NarrowCheck", duration=4.0, fps=24, visual_bible=bible, shots=[base_shot]
    )

    for target, expected_prefix in (
        (Framing.MEDIUM, "Medium shot"),
        (Framing.MEDIUM_CLOSE, "Medium close-up"),
        (Framing.CLOSE_UP, "Close-up"),
    ):
        shot = base_shot.model_copy(deep=True)
        update_shot_spec(shot, framing=target, still_scene="Full-body, Elena leans on the rail.")
        rendered = prompts.compose_still_prompt(manifest, shot)
        assert "full-body" not in rendered.lower()
        assert rendered.startswith(expected_prefix)

        update_shot_spec(
            shot, framing=target, still_scene="Elena stands in a full-body silhouette."
        )
        rendered_mid = prompts.compose_still_prompt(manifest, shot)
        assert "full-body" not in rendered_mid.lower()
        assert rendered_mid.startswith(expected_prefix)

    broll_clean = _scrub_prose_framing("Full-body shot of an empty alley.")
    assert "full-body" not in broll_clean.lower()
    assert "head-and-shoulders" not in broll_clean.lower()
    assert "empty alley" in broll_clean.lower()

    broll_bare = _scrub_prose_framing("Full-body view of an empty alley.")
    for human_crop in ("full-body", "head-and-shoulders", "waist up", "chest up"):
        assert human_crop not in broll_bare.lower()
