# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for Round 15 splitter, Doc 2 guards, shared camera parser, and auto-tune."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from mvdirector import api as mvd_api
from mvdirector.config import CONFIG_FILENAME, ProjectConfig, load_config
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetState,
    AudioSlice,
    CameraAnglePreset,
    CameraMove,
    Character,
    FaceVisibilityMode,
    Framing,
    LyricLine,
    Manifest,
    MouthStateMode,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    TimeSpan,
    TrackProfile,
    VideoStyle,
    VisualBible,
    update_shot_spec,
)
from mvdirector.planning import compiled as compiler_mod
from mvdirector.planning import planner, prompts, renderer, resolver
from mvdirector.planning.planner import ShotCreative
from mvdirector.project import Project


def _make_shot(
    shot_id: str,
    index: int,
    start: float,
    end: float,
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    section: str = "Verse 1",
    setting: str = "Timber Hall",
    character: str | None = "lead",
    characters: list[str] | None = None,
    camera_angle: str = "eye_level",
    camera_side: str = "left",
    still_prompt: str = "Performer standing inside Timber Hall.",
    motion_prompt: str = "Subtle breathing as warm light shifts.",
    spec: ShotSpec | None = None,
) -> Shot:
    return Shot(
        id=shot_id,
        index=index,
        start=start,
        end=end,
        type=shot_type,
        framing=framing,
        section=section,
        setting=setting,
        character=character,
        characters=characters if characters is not None else ([character] if character else []),
        camera_angle=camera_angle,
        camera_side=camera_side,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        audio_slice=AudioSlice(
            start=start,
            end=end,
            head_handle=0.0,
            path=f"assets/audio_slices/{shot_id}.wav",
        ),
        num_frames=max(9, int(round((end - start) * 24))),
        still=AssetState(attempts_allowed=3),
        video=AssetState(attempts_allowed=3),
        spec=spec,
    )


def _sample_bible() -> VisualBible:
    return VisualBible(
        style="Naturalistic 35mm cinema.",
        settings=[
            SetDesign(
                name="Timber Hall",
                description="Warm wooden recital hall with tall windows.",
                lighting="Warm tungsten side light.",
                is_exterior=False,
            ),
            SetDesign(
                name="Harbor Pier",
                description="Weathered wooden pier overlooking open water at dusk.",
                lighting="Cool blue-hour ambient light.",
                is_exterior=True,
            ),
        ],
    )


def test_static_insert_splitter_never_clones_lipsync_or_adjacent_still_or_stacks_cues() -> None:
    """Split static detail inserts produce fresh, contrasting non-singing companions."""
    bible = _sample_bible()
    s1 = _make_shot(
        "s001",
        0,
        0.0,
        4.0,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        camera_angle="overhead",
        still_prompt="Overhead close-up of hands resting on brass keys.",
        motion_prompt="Fingertips press gently on the keys.",
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            camera_angle=CameraAnglePreset.OVERHEAD,
            camera_move=CameraMove.STATIC,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
            mouth_state=MouthStateMode.CLOSED,
            still_scene="Hands resting on brass keys.",
            motion_action="Fingertips press gently on the keys.",
            is_tight_insert=True,
        ),
    )
    s2 = _make_shot(
        "s002",
        1,
        4.0,
        7.5,
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        camera_angle="low_angle",
        still_prompt="Maya singing intensely beside a grand piano inside Timber Hall.",
        motion_prompt="Maya sings expressively on the downbeats with rhythmic nods.",
        spec=ShotSpec(
            framing=Framing.MEDIUM_CLOSE,
            camera_angle=CameraAnglePreset.LOW_ANGLE,
            camera_move=CameraMove.SLOW_PUSH_IN,
            face_visibility=FaceVisibilityMode.FRONTAL,
            mouth_state=MouthStateMode.SINGING,
            still_scene="Maya singing intensely beside a grand piano inside Timber Hall.",
            motion_action="Maya nods firmly on the downbeats.",
        ),
    )
    manifest = Manifest(
        title="Split Test",
        duration=10.0,
        fps=24,
        visual_bible=bible,
        characters={"lead": Character(name="Maya (Lead Vocalist)")},
        shots=[s1, s2],
    )
    analysis = Analysis(
        duration=10.0,
        tempo_bpm=120.0,
        beats=[round(i * 0.5, 2) for i in range(21)],
        bars=[0.0, 2.0, 4.0, 6.0, 8.0],
        bar_intensity=[0.5, 0.7, 0.8, 0.6, 0.5],
        vocal_windows=[],
        lyric_lines=[],
    )
    cfg = ProjectConfig(title="Split Test")
    created_ids: set[str] = set()
    splits = planner._shorten_overlong_static_inserts(
        manifest, cfg, analysis, created_ids=created_ids
    )
    assert splits == 1
    assert len(manifest.shots) == 3
    comp = manifest.shots[1]
    assert comp.id == "s001_b"
    assert comp.type is ShotType.PERFORMANCE
    assert comp.lock_mouth is True
    assert comp.spec is not None
    assert comp.spec.mouth_state is MouthStateMode.CLOSED
    # Must never clone s002's still_prompt or singing/lipsync prose
    assert comp.still_prompt != s2.still_prompt
    assert "sing" not in comp.motion_prompt.lower()
    assert "Lead Vocalist" not in comp.still_prompt
    assert "Maya" in comp.still_prompt
    # Angle contrasts with both overhead s001 and low_angle s002
    assert comp.spec.camera_angle is CameraAnglePreset.EYE_LEVEL
    # Short companion (<= 2.0s) stays STATIC without conflicting camera cues
    planner._apply_doc2_guards(manifest, cfg, analysis, {})
    compiled = compiler_mod.compile_shot_for_qc(
        manifest, comp, kind=AssetKind.VIDEO
    ).generator_prompt
    assert "Color temperature and lighting pivot" not in comp.still_prompt
    assert "dolly" not in compiled.lower()


def test_static_insert_companion_exterior_grammar_and_broll_path() -> None:
    bible = _sample_bible()
    broll_insert = _make_shot(
        "s010",
        0,
        0.0,
        4.2,
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        setting="Harbor Pier",
        character=None,
        characters=[],
        camera_angle="overhead",
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            camera_angle=CameraAnglePreset.OVERHEAD,
            camera_move=CameraMove.STATIC,
            face_visibility=FaceVisibilityMode.NONE,
            mouth_state=MouthStateMode.NONE,
            still_scene="Rain ripples across dark pier planks.",
            motion_action="Water drops ring outward.",
            is_tight_insert=True,
        ),
    )
    ext_duo = _make_shot(
        "s011",
        1,
        4.2,
        8.4,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        setting="Harbor Pier",
        character="a",
        characters=["a", "b"],
        camera_angle="overhead",
        camera_side="right",
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            camera_angle=CameraAnglePreset.OVERHEAD,
            camera_move=CameraMove.STATIC,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
            mouth_state=MouthStateMode.CLOSED,
            still_scene="Hands gripping guitar neck.",
            motion_action="Fingers fret chords.",
            is_tight_insert=True,
        ),
    )
    manifest = Manifest(
        title="Exterior Test",
        duration=9.0,
        fps=24,
        visual_bible=bible,
        characters={"a": Character(name="Maya"), "b": Character(name="Devon")},
        shots=[broll_insert, ext_duo],
    )
    comp_broll = planner._build_static_insert_companion(
        broll_insert,
        manifest,
        comp_id="s010_b",
        group_id="cov_1",
        comp_duration=2.0,
        attempt_budget=3,
    )
    assert comp_broll.type is ShotType.BROLL
    assert (
        comp_broll.spec is not None and comp_broll.spec.face_visibility is FaceVisibilityMode.NONE
    )

    comp_duo = planner._build_static_insert_companion(
        ext_duo, manifest, comp_id="s011_b", group_id="cov_2", comp_duration=2.1, attempt_budget=3
    )
    assert comp_duo.spec is not None
    assert "Maya and Devon pause in composed focus at Harbor Pier" in comp_duo.spec.still_scene
    assert comp_duo.camera_side == "right"  # 180-degree axis preserved for multi-character shots


def test_hands_detail_clamps_to_static_and_strips_conflicting_camera_prose() -> None:
    bible = _sample_bible()
    for motion in (
        "Gentle lateral glide across the surface while fingertips tap the rim.",
        "Slow orbit around the keys as fingers press.",
        "Camera follows her fingers across the frets.",
        "Camera rises above the wooden keyboard as fingers settle.",
        "Zoom in on fingers tapping brass keys.",
        "Tracks alongside her hands as fingers move.",
    ):
        shot = _make_shot("s020", 0, 0.0, 2.0, spec=None)
        planner._apply_creative(
            shot,
            ShotCreative(
                id="s020",
                type="performance",
                still_prompt="Close-up of hands resting on brass keys.",
                motion_prompt=motion,
                camera_move="slow_push_in",
                face_visibility=FaceVisibilityMode.HANDS_DETAIL.value,
                setting="Timber Hall",
            ),
            bible,
        )
        assert shot.spec is not None
        assert shot.spec.camera_move is CameraMove.STATIC
        assert not renderer._prose_moves_camera(shot.spec.motion_action), motion


def test_shared_camera_phrase_parser_parity_across_resolver_renderer_and_planner() -> None:
    """Resolver, renderer, and planner share one detector with zero cross-module divergence."""
    dummy = _make_shot("s030", 0, 0.0, 3.0, spec=None)

    positive_cases = [
        ("Slow push-in as she breathes.", CameraMove.SLOW_PUSH_IN, "She breathes."),
        (
            "The camera slowly glides forward as mist clears.",
            CameraMove.SLOW_PUSH_IN,
            "Mist clears.",
        ),
        ("The camera travels backward as doors close.", CameraMove.SLOW_PULL_BACK, "Doors close."),
        ("The camera circles her as sparks fall.", CameraMove.ORBIT, "Sparks fall."),
        ("Slow orbit around the keys as fingers press.", CameraMove.ORBIT, "Fingers press."),
        ("Arcing around the hands as fingers tap.", CameraMove.ORBIT, "Fingers tap."),
        (
            "Gentle lateral glide across the rooftop while rain falls.",
            CameraMove.TRACK_LATERAL,
            "Rain falls.",
        ),
        (
            "The camera follows her across the stage as lights dim.",
            CameraMove.TRACK_LATERAL,
            "Lights dim.",
        ),
        ("Tracks alongside her hands as fingers move.", CameraMove.TRACK_LATERAL, "Fingers move."),
        ("Camera pans to left across the room as she turns.", CameraMove.PAN_LEFT, "She turns."),
        ("Camera pans from left to right as lights shift.", CameraMove.PAN_RIGHT, "Lights shift."),
        ("Tilt up of the cliff face as fog lifts.", CameraMove.TILT_UP, "Fog lifts."),
        ("The camera rises slowly as dust settles.", CameraMove.CRANE_RISE, "Dust settles."),
        ("Fluid descending crane move as lights dim.", CameraMove.CRANE_DROP, "Lights dim."),
        ("Slow handheld drift as she steps back.", CameraMove.HANDHELD_SUBTLE, "She steps back."),
        (
            "Without hesitation the camera pushes in as she turns.",
            CameraMove.SLOW_PUSH_IN,
            "Without hesitation as she turns.",
        ),
    ]
    for prose, expected_move, expected_clean in positive_cases:
        assert resolver.parse_camera_move(prose) is expected_move, prose
        assert (
            resolver._infer_camera_move_from_text_optional(dummy, motion_text=prose)
            is expected_move
        ), prose
        assert renderer._prose_moves_camera(prose) is True, prose
        assert planner._clean_spec_motion_action(prose) == expected_clean, prose

    negated_cases = [
        "No push-in, pan left.",
        "Without a push-in or pull-back, she inhales.",
        "The camera does not zoom in while she breathes.",
        "The camera doesn't dolly out as rain falls.",
        "Camera avoids pushing in.",
        "No tilting, panning, or zooming in.",
        "No dollying or panning left.",
    ]
    for prose in negated_cases:
        assert resolver.parse_camera_move(prose) is None, prose
        assert resolver._infer_camera_move_from_text_optional(dummy, motion_text=prose) is None, (
            prose
        )
        assert renderer._prose_moves_camera(prose) is False, prose

    # Physical subject actions and anatomy tilts must NEVER trigger false camera moves
    preserved_actions = [
        "She slowly pulls back her sleeves as wind blows.",
        "She gently pulls away from him as lights dim.",
        "He softly pushes in the brass key as the latch clicks.",
        "She avoids pulling away as he reaches out.",
        "Without pulling away from the microphone, she inhales.",
        "She gently tilts up Devon's chin as rain falls.",
        "Their heads lift in a gentle tilt up toward the skylight.",
        "The dancers trace a slow orbit around the bonfire.",
        "Planets in slow orbit glow above the skyline.",
        "He lifts the iron pan left on the stove as steam rises.",
    ]
    for prose in preserved_actions:
        assert resolver.parse_camera_move(prose) is None, prose
        assert resolver._infer_camera_move_from_text_optional(dummy, motion_text=prose) is None, (
            prose
        )
        assert renderer._prose_moves_camera(prose) is False, prose
        assert planner._clean_spec_motion_action(prose) == prose, prose


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "He nods with rhythmic precision, brows lifting on 'smiling' at the phrase end.",
            (
                "He nods with rhythmic precision, brows lifting on the stressed beat "
                "at the phrase end."
            ),
        ),
        (
            'Chin tilts upward during "I\'m falling" as eyes narrow.',
            "Chin tilts upward on the stressed beat as eyes narrow.",
        ),
        (
            "Shoulders settle when hitting the word 'goodbye' in rhythm.",
            "Shoulders settle when accenting the stressed beat in rhythm.",
        ),
        (
            "He leans forward, accenting 'burn' and 'rise'.",
            "He leans forward, accenting the stressed beat.",
        ),
        (
            "He nods on 'one', on 'two', and on 'three'.",
            "He nods on the stressed beat.",
        ),
        (
            "He nods on 'burn', and during 'rise' he lifts his arms.",
            "He nods on the stressed beat, and on the next beat he lifts his arms.",
        ),
        (
            "She nods on 'runnin'' in rhythm.",
            "She nods on the stressed beat in rhythm.",
        ),
        (
            "She steps on 'em and taps the performers' shoulders.",
            "She steps on 'em and taps the performers' shoulders.",
        ),
        (
            "He leans on '90s crates beside the performers' amps.",
            "He leans on '90s crates beside the performers' amps.",
        ),
        (
            'He nods on "fire. She whispers "burn" softly.',
            'He nods on "fire. She whispers "burn" softly.',
        ),
        (
            "Keep lips naturally closed as she turns.",
            "She turns.",
        ),
        (
            "He quietly keeps his mouth closed as rain falls.",
            "Rain falls.",
        ),
        (
            "Maya turns, keep mouth closed.",
            "Maya turns.",
        ),
        (
            "She leans in from the chest up as sparks rise.",
            "She leans in as sparks rise.",
        ),
        (
            "Close-up of Maya turning toward the window.",
            "Maya turning toward the window.",
        ),
    ],
)
def test_prose_sanitizer_handles_real_llm_prompt_patterns(raw: str, expected: str) -> None:
    assert planner._clean_spec_motion_action(raw) == expected


def test_prose_sanitizer_stays_linear_on_adversarial_inputs() -> None:
    for adversarial in (
        "gentle " * 3000 + "walks across the room.",
        "He nods on " + ", ".join(f"'w{i}'" for i in range(300)) + " as she breathes.",
        "() never pull away, " * 2000 + "softly.",
        "a" * 20000 + "ly push in",
        "a" * 20000 + " mouth closed",
        "He nods on '" + "a" * 10000 + " " + "b" * 10000,
    ):
        t0 = time.perf_counter()
        planner._clean_spec_motion_action(adversarial)
        assert time.perf_counter() - t0 < 0.25


def test_system_prompts_encode_generalized_r15_rules() -> None:
    assert "NEVER quote or cite" in prompts.SHOTS_SYSTEM
    assert "gentle lateral glide" in prompts.SHOTS_SYSTEM
    assert "dedicate a set to it" in prompts.BIBLE_SYSTEM
    assert "quoted lyric words/phrases" in prompts.REWRITE_SYSTEM
    assert "quoted lyric words/phrases" in prompts.REWRITE_CLEAN_SLATE_SYSTEM


def _make_rap_project_dir(tmp_path: Path, name: str, *, auto_tune: bool = True) -> Path:
    proj_dir = tmp_path / name
    (proj_dir / "inputs").mkdir(parents=True)
    lyrics_text = (
        "[Verse 1]\n"
        + "\n".join(
            f"Rapid rhythmic cadence line number {i} keeps flowing fast on every bar"
            for i in range(1, 25)
        )
        + "\n[Chorus]\n"
        + "\n".join(f"Strong anthem hook repeating across bar {i}" for i in range(1, 9))
        + "\n"
    )
    (proj_dir / "inputs" / "lyrics.txt").write_text(lyrics_text, encoding="utf-8")
    (proj_dir / "inputs" / "style.md").write_text(
        "Boom-bap hip-hop vocal performance at 94 BPM.\n", encoding="utf-8"
    )
    (proj_dir / CONFIG_FILENAME).write_text(
        f"title: Rap Track\n"
        f"auto_tune: {'true' if auto_tune else 'false'}\n"
        f"llm:\n  enabled: false\n"
        f"inputs:\n  lyrics: inputs/lyrics.txt\n  style: inputs/style.md\n"
        f"planning:\n  max_lipsync_share: 0.45\n",
        encoding="utf-8",
    )
    cfg = load_config(proj_dir / CONFIG_FILENAME)
    proj = Project(root=proj_dir, config=cfg)
    lyric_lines = [
        LyricLine(
            start=round(i * 1.5, 2),
            end=round((i + 1) * 1.5, 2),
            text=f"Rapid rhythmic cadence line number {i} keeps flowing fast on every bar",
            section="Verse 1" if i < 16 else "Chorus",
        )
        for i in range(24)
    ]
    analysis = Analysis(
        duration=36.0,
        tempo_bpm=94.0,
        beats=[round(t * 0.638, 3) for t in range(57)],
        bars=[round(t * 2.553, 3) for t in range(15)],
        bar_intensity=[0.65] * 15,
        vocal_windows=[TimeSpan(start=0.0, end=36.0)],
        lyric_lines=lyric_lines,
        track_profile=TrackProfile(rap_or_fast_vocal=True),
    )
    proj.save_analysis(analysis)
    return proj_dir


def test_plan_autotune_writeback_scopes_and_failure_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full-plan writeback, treatment-phase non-mutation, transient style override safety,
    symlink protection, and manifest preservation when project.yaml writeback fails."""
    # 1. phase="treatment" must NOT lock max_lipsync_share on disk; phase="shots" does.
    treat_dir = _make_rap_project_dir(tmp_path, "rap_treatment")
    mvd_api.plan(treat_dir, overwrite=True, phase="treatment")
    assert load_config(treat_dir / CONFIG_FILENAME).planning.max_lipsync_share == pytest.approx(
        0.45
    )

    planned_proj, _ = mvd_api.plan(treat_dir, overwrite=True, phase="shots")
    assert planned_proj.config.planning.max_lipsync_share == pytest.approx(0.60)
    assert load_config(treat_dir / CONFIG_FILENAME).planning.max_lipsync_share == pytest.approx(
        0.60
    )

    # 2. Matching video_style persists 0.60; transient different video_style does not mutate disk.
    match_dir = _make_rap_project_dir(tmp_path, "rap_matching")
    mvd_api.plan(match_dir, overwrite=True, video_style=VideoStyle.LIPSYNC)
    assert load_config(match_dir / CONFIG_FILENAME).planning.max_lipsync_share == pytest.approx(
        0.60
    )

    override_dir = _make_rap_project_dir(tmp_path, "rap_override")
    mvd_api.plan(override_dir, overwrite=True, video_style=VideoStyle.NARRATIVE)
    assert load_config(override_dir / CONFIG_FILENAME).planning.max_lipsync_share == pytest.approx(
        0.45
    )

    # 3. auto_tune=False, custom user share, in-memory override, and symlink do not mutate disk.
    notune_dir = _make_rap_project_dir(tmp_path, "rap_notune", auto_tune=False)
    mvd_api.plan(notune_dir, overwrite=True)
    assert load_config(notune_dir / CONFIG_FILENAME).planning.max_lipsync_share == pytest.approx(
        0.45
    )

    inmem_dir = _make_rap_project_dir(tmp_path, "rap_inmem")
    inmem_proj = Project.open(inmem_dir)
    inmem_proj.config.planning.max_lipsync_share = 0.25
    mvd_api.plan(inmem_proj, overwrite=True)
    assert load_config(inmem_dir / CONFIG_FILENAME).planning.max_lipsync_share == pytest.approx(
        0.45
    )

    sym_dir = _make_rap_project_dir(tmp_path, "rap_symlink")
    real_yaml = tmp_path / "external_project.yaml"
    real_yaml.write_text((sym_dir / CONFIG_FILENAME).read_text(encoding="utf-8"), encoding="utf-8")
    (sym_dir / CONFIG_FILENAME).unlink()
    (sym_dir / CONFIG_FILENAME).symlink_to(real_yaml)
    mvd_api.plan(sym_dir, overwrite=True)
    assert load_config(real_yaml).planning.max_lipsync_share == pytest.approx(0.45)

    # 4. Failing project.yaml writeback never discards saved manifest.json.
    fail_dir = _make_rap_project_dir(tmp_path, "rap_write_fail")
    from mvdirector import tuning as tuning_mod

    monkeypatch.setattr(
        tuning_mod,
        "apply_adjustments_to_yaml",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("read-only")),
    )
    out_proj, manifest = mvd_api.plan(fail_dir, overwrite=True)
    assert len(manifest.shots) > 0
    assert out_proj.manifest_path.exists()
    assert load_config(fail_dir / CONFIG_FILENAME).planning.max_lipsync_share == pytest.approx(0.45)


def test_doc2_guards_do_not_stack_multiple_or_contradictory_cues() -> None:
    """Doc 2 guards avoid stacking cues and never append camera motion onto STATIC shots."""
    bible = _sample_bible()
    shot = _make_shot(
        "s040",
        0,
        0.0,
        1.7,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM_CLOSE,
        spec=ShotSpec(
            framing=Framing.MEDIUM_CLOSE,
            camera_angle=CameraAnglePreset.EYE_LEVEL,
            camera_move=CameraMove.STATIC,
            face_visibility=FaceVisibilityMode.THREE_QUARTER,
            mouth_state=MouthStateMode.CLOSED,
            still_scene="Performer standing inside Timber Hall.",
            motion_action="Subtle breathing as light shifts.",
        ),
    )
    update_shot_spec(shot)
    manifest = Manifest(title="Doc2 Test", duration=6.0, fps=24, visual_bible=bible, shots=[shot])
    analysis = Analysis(
        duration=6.0,
        tempo_bpm=120.0,
        beats=[0.0, 0.5, 1.0, 1.5, 2.0],
        bars=[0.0, 2.0, 4.0],
        bar_intensity=[0.95, 0.9, 0.8],
        vocal_windows=[],
        lyric_lines=[],
    )
    planner._apply_doc2_guards(manifest, ProjectConfig(title="Doc2 Test"), analysis, {})
    compiled = compiler_mod.compile_shot_for_qc(
        manifest, shot, kind=AssetKind.VIDEO
    ).generator_prompt
    assert "Steady locked-off camera" in compiled
    assert "dolly" not in compiled.lower()
    assert "push-in" not in compiled.lower()
