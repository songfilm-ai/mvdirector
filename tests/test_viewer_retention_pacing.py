# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for viewer-retention pacing rules and hit-aligned ending cuts."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from mvdirector import assemble as assemble_mod
from mvdirector import media
from mvdirector.config import PlanningConfig, ProjectConfig, VideoConfig, VideoStyle
from mvdirector.models import (
    MANIFEST_SCHEMA_VERSION,
    Analysis,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    CutFeatures,
    FaceVisibilityMode,
    Framing,
    LyricLine,
    Manifest,
    ProjectMode,
    RetryStrategy,
    ReviewDecision,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    TimeSpan,
    VisualBible,
)
from mvdirector.planning.planner import (
    OPENING_FACE_DEADLINE_SECONDS,
    OPENING_VOCAL_DEADLINE_SECONDS,
    PRE_CHORUS_CUTAWAY_MAX_SECONDS,
    _ask_for_batch,
    _cap_pre_chorus_cutaways,
    _enforce_viewer_retention_pacing,
    _first_chorus_start_seconds,
    _first_vocal_onset_seconds,
    _has_faceless_opening_text,
    _shot_shows_visible_face,
    _thin_lipsync,
    direct_manifest_shots,
)
from mvdirector.project import Project
from tests.conftest import needs_ffmpeg


def _make_shot(
    idx: int,
    start: float,
    end: float,
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    section: str = "Verse 1",
    framing: Framing = Framing.MEDIUM,
    face_visibility: FaceVisibilityMode = FaceVisibilityMode.THREE_QUARTER,
    still_scene: str = "",
    still_prompt: str = "",
    lyrics: str = "",
    diegetic_text: str | None = None,
) -> Shot:
    sid = f"s{idx + 1:03d}"
    return Shot(
        id=sid,
        index=idx,
        start=start,
        end=end,
        num_frames=max(9, int(round((end - start) * 24))),
        type=shot_type,
        section=section,
        framing=framing,
        setting="neon studio",
        lyrics=lyrics,
        still_prompt=still_prompt or still_scene,
        motion_prompt="Subtle camera drift across the scene.",
        spec=ShotSpec(
            framing=framing,
            face_visibility=face_visibility,
            still_scene=still_scene,
            diegetic_text=diegetic_text,
        ),
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{sid}.wav", start=start, end=end, head_handle=0.0
        ),
    )


def _make_manifest(
    shots: list[Shot],
    *,
    duration: float | None = None,
    with_character: bool = True,
) -> Manifest:
    dur = duration if duration is not None else max((s.end for s in shots), default=30.0)
    char = (
        Character(name="Maya Lin", appearance="Lead vocalist in charcoal coat")
        if with_character
        else Character()
    )
    return Manifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        title="retention-test",
        mode=ProjectMode.STANDARD,
        duration=dur,
        fps=24,
        character=char,
        visual_bible=VisualBible(
            style="cinematic film grain, moody tungsten lighting",
            settings=[SetDesign(name="neon studio", description="Dark rehearsal room")],
        ),
        shots=shots,
    )


def _make_analysis(
    *,
    duration: float = 40.0,
    vocal_windows: list[TimeSpan] | None = None,
    lyric_lines: list[LyricLine] | None = None,
    sections: list[tuple[float, str]] | None = None,
    beats: list[float] | None = None,
    cut_features: CutFeatures | None = None,
) -> Analysis:
    resolved_lines = list(lyric_lines) if lyric_lines is not None else []
    if sections and not resolved_lines:
        for i, (st, lbl) in enumerate(sections):
            nxt = sections[i + 1][0] if i + 1 < len(sections) else duration
            resolved_lines.append(
                LyricLine(
                    text=f"Line for {lbl}",
                    section=lbl,
                    start=st,
                    end=min(duration, max(st + 0.5, nxt - 0.1)),
                    timing_source="aligned",
                )
            )
    bars = [round(i * 2.0, 3) for i in range(max(1, int(duration // 2)))]
    return Analysis(
        duration=duration,
        tempo_bpm=120.0,
        beats=beats if beats is not None else [round(i * 0.5, 3) for i in range(int(duration * 2))],
        bars=bars,
        bar_intensity=[0.5] * len(bars),
        vocal_windows=vocal_windows if vocal_windows is not None else [],
        lyric_lines=resolved_lines,
        cut_features=cut_features,
    )


# ------------------------------------------------------------------ 1. Opening face <= 5s


def test_enforces_visible_face_within_first_5s_for_faceless_broll_opening() -> None:
    shots = [
        _make_shot(
            0,
            0.0,
            2.4,
            shot_type=ShotType.BROLL,
            face_visibility=FaceVisibilityMode.NONE,
            still_scene="Raindrops streaking across an empty streetlamp",
        ),
        _make_shot(
            1,
            2.4,
            4.6,
            shot_type=ShotType.BROLL,
            face_visibility=FaceVisibilityMode.NONE,
            still_scene="Title card glowing over an abstract void",
            diegetic_text="MIDNIGHT PULSE",
        ),
        _make_shot(
            2,
            4.6,
            5.6,
            shot_type=ShotType.BROLL,
            face_visibility=FaceVisibilityMode.NONE,
            still_scene="Raindrops pooling on dark pavement",
        ),
        _make_shot(
            3,
            5.6,
            8.4,
            shot_type=ShotType.LIPSYNC,
            face_visibility=FaceVisibilityMode.FRONTAL,
            still_scene="Maya Lin singing under warm tungsten key light",
            lyrics="Hold the signal steady",
        ),
    ]
    manifest = _make_manifest(shots, duration=30.0)
    analysis = _make_analysis(
        duration=30.0,
        vocal_windows=[TimeSpan(start=5.6, end=12.0)],
        lyric_lines=[
            LyricLine(
                text="Hold the signal steady",
                section="Verse 1",
                start=5.6,
                end=8.4,
                timing_source="aligned",
            ),
            LyricLine(
                text="Chorus hook",
                section="Chorus 1",
                start=18.0,
                end=24.0,
                timing_source="aligned",
            ),
        ],
    )
    cfg = ProjectConfig(planning=PlanningConfig(video_style=VideoStyle.LIPSYNC))

    _enforce_viewer_retention_pacing(manifest, cfg, analysis)

    opening_5s = [s for s in manifest.shots if s.start < OPENING_FACE_DEADLINE_SECONDS - 1e-6]
    assert any(_shot_shows_visible_face(s) for s in opening_5s)
    assert manifest.shots[0].type is ShotType.PERFORMANCE
    assert manifest.shots[0].spec is not None
    assert manifest.shots[0].spec.diegetic_text is None


def test_enforces_visible_face_when_opening_is_rear_or_abstract_performance() -> None:
    shots = [
        _make_shot(
            0,
            0.0,
            3.2,
            shot_type=ShotType.PERFORMANCE,
            framing=Framing.WIDE,
            face_visibility=FaceVisibilityMode.REAR,
            still_scene="Rear silhouette walking into fog with title card text overlay",
        ),
        _make_shot(
            1,
            3.2,
            6.5,
            shot_type=ShotType.PERFORMANCE,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
            still_scene="Close-up of hands resting on piano keys",
        ),
    ]
    manifest = _make_manifest(shots, duration=24.0)
    cfg = ProjectConfig(planning=PlanningConfig(video_style=VideoStyle.NARRATIVE))

    _enforce_viewer_retention_pacing(manifest, cfg, _make_analysis(duration=24.0))

    assert _shot_shows_visible_face(manifest.shots[0])
    assert manifest.shots[0].spec is not None
    assert manifest.shots[0].spec.face_visibility is FaceVisibilityMode.THREE_QUARTER
    assert "title card" not in manifest.shots[0].spec.still_scene.lower()


def test_visual_style_exempt_from_face_singing_and_cutaway_rules() -> None:
    shots = [
        _make_shot(
            0,
            0.0,
            4.5,
            shot_type=ShotType.BROLL,
            face_visibility=FaceVisibilityMode.NONE,
            still_scene="Abstract ink waves swirling in empty void",
        ),
        _make_shot(
            1,
            4.5,
            9.5,
            shot_type=ShotType.BROLL,
            face_visibility=FaceVisibilityMode.NONE,
            still_scene="Slow pan over volcanic basalt arches",
        ),
    ]
    manifest = _make_manifest(shots, duration=30.0, with_character=False)
    analysis = _make_analysis(
        duration=30.0,
        vocal_windows=[TimeSpan(start=1.5, end=12.0)],
        sections=[(0.0, "Intro"), (16.0, "Chorus 1")],
    )
    cfg = ProjectConfig(planning=PlanningConfig(video_style=VideoStyle.VISUAL))

    _enforce_viewer_retention_pacing(manifest, cfg, analysis)

    assert [s.type for s in manifest.shots] == [ShotType.BROLL, ShotType.BROLL]
    assert manifest.shots[0].duration == pytest.approx(4.5, abs=0.05)


# ------------------------------------------------------------------ 2. Active singing <= 10s


def test_enforces_active_singing_by_10s_when_vocals_enter_early() -> None:
    shots = [
        _make_shot(0, 0.0, 3.0, shot_type=ShotType.PERFORMANCE, still_scene="Performer enters"),
        _make_shot(
            1,
            3.0,
            6.5,
            shot_type=ShotType.PERFORMANCE,
            still_scene="Performer looks at lens",
            lyrics="First line enters right here",
        ),
        _make_shot(2, 6.5, 10.5, shot_type=ShotType.PERFORMANCE, still_scene="Performer turns"),
        _make_shot(3, 10.5, 15.0, shot_type=ShotType.LIPSYNC, lyrics="Later chorus line"),
    ]
    manifest = _make_manifest(shots, duration=30.0)
    analysis = _make_analysis(
        duration=30.0,
        vocal_windows=[TimeSpan(start=3.2, end=14.0)],
        lyric_lines=[
            LyricLine(
                text="First line enters right here",
                section="Verse 1",
                start=3.2,
                end=6.4,
                timing_source="aligned",
            ),
            LyricLine(
                text="Later chorus line",
                section="Chorus 1",
                start=10.5,
                end=15.0,
                timing_source="aligned",
            ),
        ],
    )
    cfg = ProjectConfig(planning=PlanningConfig(video_style=VideoStyle.LIPSYNC))

    _enforce_viewer_retention_pacing(manifest, cfg, analysis)

    open_10s = [s for s in manifest.shots if s.start < OPENING_VOCAL_DEADLINE_SECONDS - 1e-6]
    assert any(s.type is ShotType.LIPSYNC for s in open_10s)
    assert manifest.shots[1].type is ShotType.LIPSYNC
    assert manifest.shots[1].requires_audio_input is True


def test_instrumental_intro_18s_and_hallucinated_line_do_not_force_early_singing() -> None:
    shots = [
        _make_shot(
            0, 0.0, 4.0, shot_type=ShotType.PERFORMANCE, still_scene="Acoustic guitar intro"
        ),
        _make_shot(1, 4.0, 9.0, shot_type=ShotType.PERFORMANCE, still_scene="Singer listening"),
        _make_shot(2, 9.0, 18.0, shot_type=ShotType.PERFORMANCE, still_scene="Band groove builds"),
        _make_shot(3, 18.0, 23.0, shot_type=ShotType.LIPSYNC, lyrics="Vocals finally begin"),
    ]
    manifest = _make_manifest(shots, duration=35.0)
    # Hallucinated aligned lyric at 2.0s outside actual vocal_windows [18.0..30.0] must be ignored.
    analysis = _make_analysis(
        duration=35.0,
        vocal_windows=[TimeSpan(start=18.0, end=30.0)],
        lyric_lines=[
            LyricLine(text="phantom noise", start=2.0, end=3.5, timing_source="aligned"),
            LyricLine(text="Vocals finally begin", start=18.0, end=22.0, timing_source="aligned"),
        ],
        sections=[(0.0, "Intro"), (18.0, "Verse 1"), (26.0, "Chorus 1")],
    )
    cfg = ProjectConfig(planning=PlanningConfig(video_style=VideoStyle.LIPSYNC))

    assert _first_vocal_onset_seconds(analysis, manifest.shots) == pytest.approx(18.0)
    _enforce_viewer_retention_pacing(manifest, cfg, analysis)
    assert all(s.type is ShotType.PERFORMANCE for s in manifest.shots[:3])


def test_purely_instrumental_track_and_narrative_style_not_forced_to_lipsync() -> None:
    for style in (VideoStyle.LIPSYNC, VideoStyle.NARRATIVE):
        shots = [
            _make_shot(0, 0.0, 4.0, shot_type=ShotType.PERFORMANCE),
            _make_shot(1, 4.0, 9.0, shot_type=ShotType.PERFORMANCE),
            _make_shot(2, 9.0, 15.0, shot_type=ShotType.PERFORMANCE),
        ]
        manifest = _make_manifest(shots, duration=20.0)
        analysis = _make_analysis(duration=20.0, vocal_windows=[], lyric_lines=[])
        cfg = ProjectConfig(planning=PlanningConfig(video_style=style))
        _enforce_viewer_retention_pacing(manifest, cfg, analysis)
        assert all(s.type is ShotType.PERFORMANCE for s in manifest.shots)


def test_thin_lipsync_protects_opening_10s_singing_shot() -> None:
    shots = [
        _make_shot(0, 0.0, 4.0, shot_type=ShotType.LIPSYNC, section="Verse 1", lyrics="Line one"),
        _make_shot(1, 4.0, 8.0, shot_type=ShotType.LIPSYNC, section="Verse 1", lyrics="Line two"),
        _make_shot(2, 16.0, 20.0, shot_type=ShotType.LIPSYNC, section="Chorus 1", lyrics="Hook 1"),
        _make_shot(3, 20.0, 24.0, shot_type=ShotType.LIPSYNC, section="Chorus 1", lyrics="Hook 2"),
        _make_shot(4, 24.0, 28.0, shot_type=ShotType.LIPSYNC, section="Chorus 1", lyrics="Hook 3"),
    ]
    _thin_lipsync(
        shots,
        max_share=0.45,
        protect_opening_before=OPENING_VOCAL_DEADLINE_SECONDS,
    )
    assert any(s.type is ShotType.LIPSYNC and s.start < 10.0 for s in shots)


# -------------------------------------------------- 3. Pre-chorus cutaway cap <= 2.5s


def test_caps_pre_chorus_cutaways_via_split_and_leaves_post_chorus_intact() -> None:
    shots = [
        _make_shot(0, 0.0, 3.0, shot_type=ShotType.PERFORMANCE, section="Verse 1"),
        _make_shot(
            1,
            3.0,
            7.5,
            shot_type=ShotType.BROLL,
            section="Verse 1",
            face_visibility=FaceVisibilityMode.NONE,
            still_scene="Empty subway corridor with fluorescent flicker",
        ),
        _make_shot(2, 7.5, 11.5, shot_type=ShotType.LIPSYNC, section="Verse 1", lyrics="Sing"),
        _make_shot(3, 18.0, 22.0, shot_type=ShotType.LIPSYNC, section="Chorus 1", lyrics="Chorus"),
        _make_shot(
            4,
            22.0,
            26.5,
            shot_type=ShotType.BROLL,
            section="Chorus 1",
            face_visibility=FaceVisibilityMode.NONE,
            still_scene="Wide skyline sweep after chorus begins",
        ),
    ]
    shots[1].props = ["vintage subway sign"]
    manifest = _make_manifest(shots, duration=30.0)
    analysis = _make_analysis(
        duration=30.0,
        sections=[(0.0, "Verse 1"), (18.0, "Chorus 1")],
        vocal_windows=[TimeSpan(start=7.5, end=22.0)],
    )
    cfg = ProjectConfig(
        planning=PlanningConfig(video_style=VideoStyle.LIPSYNC),
        video=VideoConfig(max_clip_seconds=4.0),
    )

    adjusted = _cap_pre_chorus_cutaways(manifest, cfg, analysis)

    assert adjusted == 1
    pre_broll = [s for s in manifest.shots if s.type is ShotType.BROLL and s.start < 18.0]
    assert pre_broll and all(s.duration <= PRE_CHORUS_CUTAWAY_MAX_SECONDS + 1e-3 for s in pre_broll)
    split_tails = [s for s in manifest.shots if "_pc" in s.id]
    assert len(split_tails) == 1
    assert split_tails[0].type is ShotType.PERFORMANCE
    assert split_tails[0].duration >= 1.5
    assert split_tails[0].props == []
    # Post-chorus cutaway at 22.0..26.5s is NOT capped.
    post_broll = [s for s in manifest.shots if s.type is ShotType.BROLL and s.start >= 18.0]
    assert len(post_broll) == 1 and post_broll[0].duration == pytest.approx(4.5, abs=0.05)


def test_pre_chorus_short_unsplittable_broll_promotes_to_performance() -> None:
    shots = [
        _make_shot(0, 0.0, 3.0, shot_type=ShotType.LIPSYNC, section="Verse 1", lyrics="Sing"),
        _make_shot(
            1,
            3.0,
            5.9,
            shot_type=ShotType.BROLL,
            section="Verse 1",
            face_visibility=FaceVisibilityMode.NONE,
        ),
        _make_shot(2, 5.9, 10.0, shot_type=ShotType.LIPSYNC, section="Verse 1", lyrics="More"),
    ]
    manifest = _make_manifest(shots, duration=24.0)
    analysis = _make_analysis(duration=24.0, sections=[(0.0, "Verse 1"), (14.0, "Chorus 1")])
    cfg = ProjectConfig(planning=PlanningConfig(video_style=VideoStyle.LIPSYNC))

    adjusted = _cap_pre_chorus_cutaways(manifest, cfg, analysis)
    assert adjusted == 1
    assert manifest.shots[1].type is ShotType.PERFORMANCE


def test_first_chorus_start_handles_cold_open_and_single_section_fallback() -> None:
    cold_analysis = _make_analysis(duration=60.0, sections=[(0.0, "Chorus 1"), (20.0, "Verse 1")])
    assert _first_chorus_start_seconds(cold_analysis) == 0.0

    no_chorus = _make_analysis(duration=60.0, sections=[(0.0, "Verse 1"), (30.0, "Verse 2")])
    fallback = _first_chorus_start_seconds(no_chorus)
    assert fallback is not None and 15.0 <= fallback <= 30.0


# -------------------------------------------------- 4. Prompt & Outro Hit-Aligned Ending


def test_batch_prompt_and_outro_direction_enforce_retention_and_hit_aligned_ending() -> None:
    shots = [
        _make_shot(0, 0.0, 4.0, shot_type=ShotType.PERFORMANCE, section="Intro"),
        _make_shot(1, 4.0, 8.0, shot_type=ShotType.LIPSYNC, section="Verse 1", lyrics="Wake up"),
        _make_shot(2, 8.0, 12.0, shot_type=ShotType.PERFORMANCE, section="Outro"),
    ]
    manifest = _make_manifest(shots, duration=12.0)
    analysis = _make_analysis(
        duration=12.0,
        vocal_windows=[TimeSpan(start=4.0, end=8.0)],
        sections=[(0.0, "Intro"), (8.0, "Outro")],
        cut_features=CutFeatures(tail_start=8.0),
    )
    captured_prompts: list[str] = []

    class _StubLLM:
        def complete_json(self, *, system: str, content: list[dict], schema: type, **_kw):
            text = "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
            captured_prompts.append(f"{system}\n{text}")
            return schema.model_validate(
                {
                    "shots": [
                        {
                            "id": s.id,
                            "type": s.type.value,
                            "framing": s.framing.value,
                            "setting": "neon studio",
                            "still_scene": "Maya Lin clearly lit under studio key light",
                            "motion_action": "Subtle natural movement ending cleanly on the beat",
                            "face_visibility": "frontal",
                        }
                        for s in shots
                    ]
                }
            )

    cfg = ProjectConfig(planning=PlanningConfig(video_style=VideoStyle.LIPSYNC))
    _ask_for_batch(
        manifest,
        shots,
        0,
        None,
        None,
        _StubLLM(),
        analysis=analysis,
        video_style=VideoStyle.LIPSYNC,
    )
    assert captured_prompts
    prompt_txt = captured_prompts[0].lower()
    assert "0:05" in prompt_txt
    assert "0:10" in prompt_txt
    assert "2.5s" in prompt_txt
    assert "final musical hit" in prompt_txt

    # Verify direct_manifest_shots replaces lingering static outro hold cue with hit-aligned cut.
    direct_manifest_shots(manifest, cfg, analysis, "Wake up", "cinematic film grain", _StubLLM())
    assert (
        "lingering atmospheric camera hold" not in (manifest.shots[-1].motion_prompt or "").lower()
    )


# ------------------------------------------------------------------ 5. Assemble Hit-Aligned Ending


def test_resolve_hit_aligned_end_respects_beats_and_never_clips_vocals() -> None:
    # Dead outro tail from 10.0..15.0s with strong final crash beat at 11.5s; vocals end at 9.2s.
    beats = [round(i * 0.5, 2) for i in range(30)]
    strength = [0.2] * len(beats)
    crash = [0.0] * len(beats)
    idx_11_5 = beats.index(11.5)
    crash[idx_11_5] = 0.85
    analysis = _make_analysis(
        duration=15.0,
        beats=beats,
        vocal_windows=[TimeSpan(start=1.0, end=9.2)],
        cut_features=CutFeatures(
            tail_start=10.0,
            beat_strength=strength,
            beat_crash=crash,
            cadences=[11.5],
        ),
    )
    assert assemble_mod.resolve_hit_aligned_end_seconds(analysis, 15.0) == pytest.approx(11.5)

    # Active vocal tail continuing to 14.4s MUST NOT be clipped!
    vocal_to_end = _make_analysis(
        duration=15.0,
        beats=beats,
        vocal_windows=[TimeSpan(start=1.0, end=14.4)],
        cut_features=CutFeatures(tail_start=10.0, beat_strength=strength, beat_crash=crash),
    )
    assert assemble_mod.resolve_hit_aligned_end_seconds(vocal_to_end, 15.0) is None

    # Song with no decaying tail (tail_start=None) returns None.
    no_tail = _make_analysis(duration=15.0, beats=beats, cut_features=CutFeatures(tail_start=None))
    assert assemble_mod.resolve_hit_aligned_end_seconds(no_tail, 15.0) is None


@needs_ffmpeg
@pytest.mark.parametrize("tp_guard", [False, True])
def test_assemble_hit_aligned_ending_trims_video_and_audio_end_to_end(
    tmp_path: Path, tp_guard: bool
) -> None:
    """Composed end-to-end FFmpeg assembly verifies clean hit-aligned ending trim."""
    proj_dir = tmp_path / f"hit_end_{int(tp_guard)}"
    cfg = ProjectConfig(
        video=VideoConfig(
            fps=24,
            width=320,
            height=180,
            hit_aligned_ending=True,
            audio_true_peak_guard=tp_guard,
            emit_timeline=False,
        ),
    )
    proj_dir.mkdir(parents=True, exist_ok=True)
    project = Project(proj_dir, cfg)

    # Create a 6.0s mix WAV (440 Hz tone -> quiet tail after 4.5s) and two 3.0s shot MP4 clips.
    sr = 44100
    t = np.linspace(0.0, 6.0, sr * 6, endpoint=False)
    env = np.where(t <= 4.5, 0.25, 0.01)
    audio = (env * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    mix_path = project.root / "inputs" / "mix.wav"
    mix_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(mix_path, audio, sr)
    project.config.inputs.mix = "inputs/mix.wav"

    shots: list[Shot] = []
    for idx, (st, en, color) in enumerate([(0.0, 3.0, "0x336699"), (3.0, 6.0, "0x994433")]):
        clip_rel = f"assets/videos/s{idx + 1:03d}_v1.mp4"
        clip_abs = project.root / clip_rel
        clip_abs.parent.mkdir(parents=True, exist_ok=True)
        media.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=320x180:r=24:d={en - st:.2f}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(clip_abs),
            ]
        )
        still_rel = f"assets/stills/s{idx + 1:03d}_v1.png"
        still_abs = project.root / still_rel
        still_abs.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (320, 180), (90, 110, 130)).save(still_abs)
        s = _make_shot(idx, st, en, shot_type=ShotType.PERFORMANCE)
        s.review.decision = ReviewDecision.APPROVED
        s.still = AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            accepted_by_reviewer=True,
            attempts=[
                Attempt(
                    number=1,
                    path=still_rel,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="still",
                )
            ],
        )
        s.video = AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            accepted_by_reviewer=True,
            attempts=[
                Attempt(
                    number=1,
                    path=clip_rel,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="video",
                )
            ],
        )
        shots.append(s)

    manifest = _make_manifest(shots, duration=6.0)
    beats = [round(i * 0.5, 2) for i in range(12)]
    strength = [0.2] * len(beats)
    crash = [0.0] * len(beats)
    crash[beats.index(4.5)] = 0.9
    analysis = _make_analysis(
        duration=6.0,
        beats=beats,
        vocal_windows=[TimeSpan(start=0.5, end=3.2)],
        cut_features=CutFeatures(
            tail_start=4.0, beat_strength=strength, beat_crash=crash, cadences=[4.5]
        ),
    )
    (project.root / "analysis.json").write_text(
        json.dumps(analysis.model_dump(mode="json")), encoding="utf-8"
    )
    project.save_manifest(manifest)

    out_mp4 = assemble_mod.assemble(project, manifest, project.root / "output" / "final.mp4")
    assert out_mp4.is_file()
    probed = media.probe(out_mp4)
    # Trimmed cleanly to final hit at 4.5s rather than holding full 6.0s dead outro tail.
    assert probed.duration == pytest.approx(4.5, abs=0.18)

    # Disabling hit_aligned_ending preserves full 6.0s duration.
    project.config.video.hit_aligned_ending = False
    full_mp4 = assemble_mod.assemble(project, manifest, project.root / "output" / "full.mp4")
    assert media.probe(full_mp4).duration == pytest.approx(6.0, abs=0.2)


def test_opening_face_enforcer_rewrites_obscured_and_hands_detail_and_respects_user_lock() -> None:
    """Obscured/hands-detail openings rewrite still_scene cleanly; user_locked_type is honored."""
    from mvdirector.models import AssetKind
    from mvdirector.planning.compiled import compile_shot_for_qc
    from mvdirector.planning.prompt_lint import lint_shot_prompts

    obscured_shot = _make_shot(
        0,
        0.0,
        3.5,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        face_visibility=FaceVisibilityMode.OBSCURED,
        still_scene="Maya Lin wearing a mask with face hidden in deep shadow",
    )
    hands_shot = _make_shot(
        0,
        0.0,
        3.5,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        face_visibility=FaceVisibilityMode.HANDS_DETAIL,
        still_scene="Close-up of hands resting on piano keys",
    )
    cfg = ProjectConfig(planning=PlanningConfig(video_style=VideoStyle.NARRATIVE))
    for s in (obscured_shot, hands_shot):
        m = _make_manifest([s], duration=20.0)
        _enforce_viewer_retention_pacing(m, cfg, _make_analysis(duration=20.0))
        assert _shot_shows_visible_face(s)
        c_still = compile_shot_for_qc(m, s, kind=AssetKind.STILL)
        c_vid = compile_shot_for_qc(m, s, kind=AssetKind.VIDEO)
        errors = [
            f
            for f in lint_shot_prompts(
                m, s, still_prompt=c_still.generator_prompt, motion_prompt=c_vid.generator_prompt
            )
            if f.severity == "error"
        ]
        assert errors == []

    # Creator-locked BROLL opening must not have its type overridden.
    locked_broll = _make_shot(
        0,
        0.0,
        2.5,
        shot_type=ShotType.BROLL,
        face_visibility=FaceVisibilityMode.NONE,
        still_scene="Raindrops streaking across neon glass",
    )
    locked_broll.user_locked_type = True
    m_locked = _make_manifest([locked_broll], duration=20.0)
    _enforce_viewer_retention_pacing(
        m_locked, ProjectConfig(planning=PlanningConfig(video_style=VideoStyle.LIPSYNC)), None
    )
    assert locked_broll.type is ShotType.BROLL


def test_hit_aligned_ending_respects_word_spans_and_avoids_flash_frame_sliver() -> None:
    """word_spans protect sung tails and <0.25s trailing clip slivers are dropped cleanly."""
    from fractions import Fraction

    beats = [round(i * 0.5, 2) for i in range(30)]
    crash = [0.0] * len(beats)
    crash[beats.index(11.5)] = 0.9
    an_words = _make_analysis(
        duration=15.0,
        beats=beats,
        vocal_windows=[],
        cut_features=CutFeatures(
            tail_start=10.0,
            beat_strength=[0.2] * len(beats),
            beat_crash=crash,
            word_spans=[TimeSpan(start=1.0, end=14.5)],
        ),
    )
    assert assemble_mod.resolve_hit_aligned_end_seconds(an_words, 15.0) is None

    # Hit landing 1 frame into s002 drops the 1-frame flash tail cleanly.
    sliver_beats = [round(i * 0.5, 2) for i in range(12)]
    sliver_beats[6] = 3.05
    sliver_crash = [0.0] * len(sliver_beats)
    sliver_crash[6] = 0.9
    an_sliver = _make_analysis(
        duration=6.0,
        beats=sliver_beats,
        vocal_windows=[TimeSpan(start=0.5, end=2.0)],
        cut_features=CutFeatures(
            tail_start=3.0, beat_strength=[0.2] * len(sliver_beats), beat_crash=sliver_crash
        ),
    )
    p1 = assemble_mod.ClipPlan(
        shot_id="s001", frames=72, source=None, is_video=False, head_handle=0.0, sync_delay=0.0
    )
    p2 = assemble_mod.ClipPlan(
        shot_id="s002", frames=72, source=None, is_video=False, head_handle=0.0, sync_delay=0.0
    )
    trimmed, trimmed_n = assemble_mod._apply_hit_aligned_ending(
        [p1, p2], an_sliver, Fraction(24, 1), enabled=True
    )
    assert [(p.shot_id, p.frames) for p in trimmed] == [("s001", 72)]
    assert trimmed_n == 72


def test_has_faceless_opening_text_word_boundaries_and_phrases() -> None:
    """Zero-regex faceless opening matcher catches normalized phrases without partial-word hits."""
    for positive in (
        "Title card glowing over dark backdrop",
        "OPENING-TITLE in neon sans-serif",
        "Floating text   overlay across mist",
        "Swirling abstract waves in twilight",
        "Minimal abstract wave of light",
        "Empty darkness before dawn",
        "Fade from black into rehearsal room",
        "Solid black screen",
    ):
        assert _has_faceless_opening_text(positive) is True, positive

    for negative in (
        "",
        None,
        "Untitled card resting on a wooden piano",
        "Solid blackbird perched near the studio window",
        "Lead vocalist lit by warm tungsten key light",
        "Abstract painter smiling beside a canvas",
    ):
        assert _has_faceless_opening_text(negative) is False, repr(negative)
