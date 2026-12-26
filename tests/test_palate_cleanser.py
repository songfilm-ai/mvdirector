# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Palate-cleanser cutaways at hard transitions and hero vocal angle anchoring."""

from __future__ import annotations

from typing import Any

from mvdirector.config import PlanningConfig, ProjectConfig
from mvdirector.models import (
    Analysis,
    AssetState,
    AudioSlice,
    CameraAnglePreset,
    Character,
    FaceVisibilityMode,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    TimeSpan,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import planner


def _shot(sid: str, start: float, end: float, **kw: Any) -> Shot:
    spec = kw.pop("spec", None)
    return Shot(
        id=sid,
        index=0,
        start=start,
        end=end,
        type=kw.pop("type", ShotType.PERFORMANCE),
        framing=kw.pop("framing", Framing.MEDIUM),
        section=kw.pop("section", "Verse 1"),
        setting="Loft",
        wardrobe=kw.pop("wardrobe", "day"),
        still_prompt="She stands in the loft.",
        motion_prompt="She turns slowly.",
        spec=spec,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{sid}.wav", start=start, end=end, head_handle=0.0
        ),
        num_frames=int((end - start) * 24),
        still=AssetState(attempts_allowed=3),
        video=AssetState(attempts_allowed=2),
        **kw,
    )


def _manifest(shots: list[Shot]) -> Manifest:
    return Manifest(
        title="t",
        duration=shots[-1].end,
        fps=24,
        character=Character(
            appearance="x",
            wardrobe=[
                WardrobeState(id="day", description="denim jacket"),
                WardrobeState(id="night", description="black gown"),
            ],
        ),
        visual_bible=VisualBible(
            settings=[SetDesign(name="Loft", description="a dusty brick loft with tall windows")]
        ),
        shots=shots,
    )


def _analysis(duration: float, beats: list[float] | None = None) -> Analysis:
    return Analysis(
        duration=duration,
        tempo_bpm=120.0,
        beats=beats if beats is not None else [i * 0.5 for i in range(int(duration * 2))],
        bars=[0.0],
        bar_intensity=[0.5],
        vocal_windows=[TimeSpan(start=0.0, end=duration)],
    )


def _config(**planning: Any) -> ProjectConfig:
    cfg = ProjectConfig(title="t")
    cfg.planning = PlanningConfig(palate_cleanser=True, **planning)
    return cfg


def _contiguous(shots: list[Shot]) -> bool:
    return all(abs(a.end - b.start) < 1e-6 for a, b in zip(shots, shots[1:]))


def test_wardrobe_change_carves_the_cutaway_from_the_previous_performance_tail() -> None:
    shots = [_shot("s001", 0.0, 6.0), _shot("s002", 6.0, 12.0, wardrobe="night")]
    manifest = _manifest(shots)
    inserted = planner._insert_palate_cleansers(manifest, _config(), _analysis(60.0))
    assert inserted == 1
    assert [s.id for s in manifest.shots] == ["s001", "s002_pc", "s002"]
    pc = manifest.shots[1]
    assert pc.type is ShotType.BROLL and pc.characters == [] and pc.character is None
    assert (pc.start, pc.end) == (4.0, 6.0)
    assert manifest.shots[0].end == 4.0 and manifest.shots[2].start == 6.0
    assert pc.audio_slice.path == "assets/audio_slices/s002_pc.wav"
    assert [s.index for s in manifest.shots] == [0, 1, 2]
    assert _contiguous(manifest.shots) and manifest.shots[-1].end == 12.0


def test_after_a_lipsync_shot_the_cutaway_takes_the_next_shot_head() -> None:
    shots = [
        _shot("s001", 0.0, 6.0, type=ShotType.LIPSYNC),
        _shot("s002", 6.0, 12.0, wardrobe="night"),
    ]
    manifest = _manifest(shots)
    assert planner._insert_palate_cleansers(manifest, _config(), _analysis(60.0)) == 1
    pc = manifest.shots[1]
    assert (pc.start, pc.end) == (6.0, 8.0)
    assert manifest.shots[0].end == 6.0 and manifest.shots[2].start == 8.0


def test_cutaway_is_a_clean_set_plate_and_inherits_no_singer_state() -> None:
    shots = [
        _shot("s001", 0.0, 6.0, type=ShotType.LIPSYNC),
        _shot(
            "s002",
            6.0,
            12.0,
            wardrobe="night",
            lyrics="I walk alone tonight",
            sfx_path="assets/sfx/door.wav",
            raw_override={"motion": "hand-written prompt"},
            visual_setup="B",
        ),
    ]
    manifest = _manifest(shots)
    assert planner._insert_palate_cleansers(manifest, _config(), _analysis(60.0)) == 1
    pc, cur = manifest.shots[1], manifest.shots[2]
    assert not pc.lyrics and pc.sfx_path is None and pc.end_frame_path is None
    assert pc.raw_override is None and pc.vocal_dynamics is None and pc.wardrobe is None
    # Step-6 setup tier, not prose (the early-setup burnout check counts these).
    assert pc.visual_setup == "B"
    assert pc.framing is Framing.MEDIUM and pc.spec is not None
    assert pc.spec.face_visibility is FaceVisibilityMode.NONE
    assert pc.still_prompt and pc.still_prompt == pc.spec.still_scene
    assert cur.continuity.value == "cut"
    assert cur.lyrics == "I walk alone tonight" and cur.sfx_path == "assets/sfx/door.wav"
    assert cur.raw_override is not None and cur.raw_override.motion == "hand-written prompt"


def test_chained_soft_and_media_locked_boundaries_are_skipped() -> None:
    from mvdirector.models import ContinuityMode

    for kw in (
        {"transition_in": "flash"},
        {"continuity": ContinuityMode.CONTINUE},
    ):
        shots = [_shot("s001", 0.0, 6.0), _shot("s002", 6.0, 12.0, wardrobe="night", **kw)]
        assert planner._insert_palate_cleansers(_manifest(shots), _config(), _analysis(60.0)) == 0
    # A donor pinned to a first-last frame or driving video keeps its full span.
    shots = [
        _shot("s001", 0.0, 6.0, end_frame_path="assets/frames/s001_end.png"),
        _shot("s002", 6.0, 12.0, wardrobe="night", driving_video="assets/drive/s002.mp4"),
    ]
    assert planner._insert_palate_cleansers(_manifest(shots), _config(), _analysis(60.0)) == 0
    # A gap between the shots is not a hard cut.
    shots = [_shot("s001", 0.0, 5.0), _shot("s002", 6.0, 12.0, wardrobe="night")]
    assert planner._insert_palate_cleansers(_manifest(shots), _config(), _analysis(60.0)) == 0


def test_respects_max_broll_share_and_dedups_ids() -> None:
    shots = [_shot("s001", 0.0, 6.0), _shot("s002", 6.0, 12.0, wardrobe="night")]
    assert (
        planner._insert_palate_cleansers(
            _manifest(shots), _config(max_broll_share=0.0), _analysis(60.0)
        )
        == 0
    )
    shots = [
        _shot("s001", 0.0, 6.0),
        _shot("s002", 6.0, 12.0, wardrobe="night"),
        _shot("s002_pc", 12.0, 18.0),
    ]
    manifest = _manifest(shots)
    assert planner._insert_palate_cleansers(manifest, _config(), _analysis(60.0)) >= 1
    ids = [s.id for s in manifest.shots]
    assert len(ids) == len(set(ids)) and "s002_pc2" in ids


def test_lipsync_donor_keeps_a_vocal_floor_and_its_timed_lyrics() -> None:
    from mvdirector.models import LyricLine

    shots = [
        _shot("s001", 0.0, 6.0, type=ShotType.LIPSYNC),
        _shot("s002", 6.0, 9.5, type=ShotType.LIPSYNC, wardrobe="night"),
    ]
    # 3.5s - 2s leaves 1.5s of singing: under the 2s floor, so no cutaway.
    assert planner._insert_palate_cleansers(_manifest(shots), _config(), _analysis(60.0)) == 0
    shots = [
        _shot("s001", 0.0, 6.0, type=ShotType.LIPSYNC),
        _shot("s002", 6.0, 12.0, type=ShotType.LIPSYNC, wardrobe="night", lyrics="a / b"),
    ]
    analysis = _analysis(60.0)
    analysis.lyric_lines = [
        LyricLine(text="a", start=6.2, end=7.4),
        LyricLine(text="b", start=9.0, end=11.0),
    ]
    manifest = _manifest(shots)
    assert planner._insert_palate_cleansers(manifest, _config(), analysis) == 1
    assert manifest.shots[2].lyrics == "b"


def test_cut_snaps_back_to_a_beat() -> None:
    shots = [
        _shot("s001", 0.0, 6.0, type=ShotType.LIPSYNC),
        _shot("s002", 6.0, 12.0, wardrobe="night"),
    ]
    manifest = _manifest(shots)
    planner._insert_palate_cleansers(manifest, _config(), _analysis(60.0, beats=[6.0, 7.3, 9.0]))
    assert manifest.shots[1].end == 7.3


def test_hard_close_up_angle_switch_triggers() -> None:
    a = _shot(
        "s001",
        0.0,
        6.0,
        framing=Framing.CLOSE_UP,
        spec=ShotSpec(face_visibility=FaceVisibilityMode.FRONTAL),
    )
    b = _shot(
        "s002",
        6.0,
        12.0,
        framing=Framing.CLOSE_UP,
        spec=ShotSpec(face_visibility=FaceVisibilityMode.PROFILE),
    )
    manifest = _manifest([a, b])
    assert planner._insert_palate_cleansers(manifest, _config(), _analysis(60.0)) == 1


def test_locked_hook_and_short_shots_are_untouched() -> None:
    shots = [
        _shot("s001", 0.0, 6.0, type=ShotType.LIPSYNC),
        _shot("s002", 6.0, 12.0, wardrobe="night", section="Chorus"),
        _shot("s003", 12.0, 18.0, wardrobe="day", user_locked_type=True),
        _shot("s004", 18.0, 20.5, wardrobe="night"),
    ]
    manifest = _manifest(shots)
    assert planner._insert_palate_cleansers(manifest, _config(), _analysis(60.0)) == 0
    assert [s.id for s in manifest.shots] == ["s001", "s002", "s003", "s004"]


def test_ordinary_coverage_cuts_do_not_trigger() -> None:
    def pair(fa, fb, va=None, vb=None):
        a = _shot(
            "s001",
            0.0,
            6.0,
            framing=Framing.CLOSE_UP,
            spec=ShotSpec(face_visibility=fa, camera_angle=va),
        )
        b = _shot(
            "s002",
            6.0,
            12.0,
            framing=Framing.CLOSE_UP,
            spec=ShotSpec(face_visibility=fb, camera_angle=vb),
        )
        return planner._insert_palate_cleansers(_manifest([a, b]), _config(), _analysis(60.0))

    F, T = FaceVisibilityMode.FRONTAL, FaceVisibilityMode.THREE_QUARTER
    assert pair(F, T) == 0  # a 45-degree cut is normal close-up coverage
    assert pair(T, T, CameraAnglePreset.EYE_LEVEL, None) == 0
    assert pair(F, FaceVisibilityMode.REAR) == 1
    assert pair(FaceVisibilityMode.SILHOUETTE, F) == 1
    assert pair(T, T, CameraAnglePreset.LOW_ANGLE, CameraAnglePreset.OVERHEAD) == 1


def test_unset_wardrobe_reads_as_the_first_declared_state() -> None:
    shots = [_shot("s001", 0.0, 6.0, wardrobe=None), _shot("s002", 6.0, 12.0, wardrobe="night")]
    assert planner._insert_palate_cleansers(_manifest(shots), _config(), _analysis(60.0)) == 1


def test_share_cap_limits_conversions() -> None:
    shots = [
        _shot(f"s{i + 1:03d}", i * 6.0, i * 6.0 + 6.0, wardrobe="day" if i % 2 == 0 else "night")
        for i in range(6)
    ]
    manifest = _manifest(shots)
    inserted = planner._insert_palate_cleansers(
        manifest, _config(palate_cleanser_max_share=0.06), _analysis(36.0)
    )
    assert inserted == 1  # 0.06 * 36s = 2.16s budget
    assert _contiguous(manifest.shots)


def test_hero_vocal_extreme_angles_are_anchored() -> None:
    long_profile = _shot(
        "s001",
        0.0,
        5.0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        spec=ShotSpec(
            face_visibility=FaceVisibilityMode.PROFILE, camera_angle=CameraAnglePreset.OVERHEAD
        ),
    )
    short_profile = _shot(
        "s002",
        5.0,
        7.0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        spec=ShotSpec(face_visibility=FaceVisibilityMode.PROFILE),
    )
    locked = _shot(
        "s003",
        7.0,
        12.0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        user_locked_type=True,
        spec=ShotSpec(face_visibility=FaceVisibilityMode.REAR),
    )
    assert planner._anchor_hero_vocal_angles([long_profile, short_profile, locked], 2.5) == 1
    assert long_profile.spec is not None
    assert long_profile.spec.face_visibility is FaceVisibilityMode.THREE_QUARTER
    assert long_profile.spec.camera_angle is CameraAnglePreset.EYE_LEVEL
    assert short_profile.spec is not None
    assert short_profile.spec.face_visibility is FaceVisibilityMode.PROFILE
    assert locked.spec is not None and locked.spec.face_visibility is FaceVisibilityMode.REAR


def test_anchoring_only_changes_the_extreme_part_and_frontal_for_duets() -> None:
    angle_only = _shot(
        "s001",
        0.0,
        5.0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        spec=ShotSpec(
            face_visibility=FaceVisibilityMode.FRONTAL,
            camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ),
    )
    duet = _shot(
        "s002",
        5.0,
        10.0,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        singers=["a", "b"],
        spec=ShotSpec(face_visibility=FaceVisibilityMode.PROFILE),
    )
    raw = _shot(
        "s003",
        10.0,
        15.0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        raw_override={"still": "my own prompt", "bypass_structured_render": True},
        spec=ShotSpec(face_visibility=FaceVisibilityMode.REAR),
    )
    assert planner._anchor_hero_vocal_angles([angle_only, duet, raw], 2.5) == 2
    assert angle_only.spec is not None
    assert angle_only.spec.face_visibility is FaceVisibilityMode.FRONTAL
    assert angle_only.camera_angle == "eye-level frontal"
    assert duet.spec is not None and duet.spec.face_visibility is FaceVisibilityMode.FRONTAL
    assert raw.spec is not None and raw.spec.face_visibility is FaceVisibilityMode.REAR


def test_config_rejects_booleans_for_numbers_and_strings_for_the_flag() -> None:
    import pydantic
    import pytest

    for field in (
        "palate_cleanser_seconds",
        "palate_cleanser_max_share",
        "hero_vocal_max_extreme_angle_seconds",
    ):
        with pytest.raises(pydantic.ValidationError):
            PlanningConfig(**{field: True})
    with pytest.raises(pydantic.ValidationError):
        PlanningConfig(palate_cleanser="yes")


def test_config_is_off_by_default() -> None:
    cfg = PlanningConfig()
    assert cfg.palate_cleanser is False
    assert cfg.palate_cleanser_seconds == 2.0
    assert cfg.palate_cleanser_max_share == 0.12


def test_manifest_with_cutaway_round_trips() -> None:
    shots = [_shot("s001", 0.0, 6.0), _shot("s002", 6.0, 12.0, wardrobe="night")]
    manifest = _manifest(shots)
    planner._insert_palate_cleansers(manifest, _config(), _analysis(60.0))
    again = Manifest.model_validate_json(manifest.model_dump_json())
    assert [s.id for s in again.shots] == ["s001", "s002_pc", "s002"]


def test_direct_manifest_shots_gives_cutaways_roles_and_lint_clean_prompts(
    analysis: Analysis, monkeypatch: Any
) -> None:
    """End to end: the pass runs inside shot direction, before role inference and prompt lint."""
    from mvdirector.planning.planner import build_treatment, direct_manifest_shots
    from mvdirector.planning.prompt_lint import lint_manifest_prompts

    config = ProjectConfig()
    config.planning = PlanningConfig(palate_cleanser=True, palate_cleanser_max_share=0.3)
    # Force a trigger at every eligible boundary: this test is about where the pass runs.
    monkeypatch.setattr(planner, "_palate_trigger", lambda *_: "wardrobe")
    lyrics = "[Verse 1]\nwalking through the rain\n[Chorus]\nlights across the water"
    treatment = build_treatment(config, analysis, lyrics, "Moody film", llm=None)
    manifest = direct_manifest_shots(treatment, config, analysis, lyrics, "Moody film", llm=None)
    cutaways = [s for s in manifest.shots if "_pc" in s.id]
    assert cutaways, [(s.id, s.type, s.duration) for s in manifest.shots]
    for pc in cutaways:
        assert pc.type is ShotType.BROLL
        assert pc.image_role is not None and pc.video_role is not None
    assert _contiguous(manifest.shots)
    report = lint_manifest_prompts(manifest, analysis=analysis)
    pc_errors = [i for i in report.issues if i.severity == "error" and "_pc" in (i.shot_id or "")]
    assert pc_errors == []


def test_reframe_continuity_resets_to_cut_when_carving_from_previous_shot() -> None:
    from mvdirector.models import ContinuityMode

    shots = [
        _shot("s001", 0.0, 6.0, type=ShotType.PERFORMANCE, wardrobe="day"),
        _shot(
            "s002",
            6.0,
            12.0,
            type=ShotType.PERFORMANCE,
            wardrobe="night",
            continuity=ContinuityMode.REFRAME,
        ),
    ]
    manifest = _manifest(shots)
    assert planner._insert_palate_cleansers(manifest, _config(), _analysis(60.0)) == 1
    assert [s.id for s in manifest.shots] == ["s001", "s002_pc", "s002"]
    assert manifest.shots[2].continuity is ContinuityMode.CUT


def test_solo_character_name_is_stripped_from_uninhabited_palate_cutaway() -> None:
    shots = [_shot("s001", 0.0, 6.0), _shot("s002", 6.0, 12.0, wardrobe="night")]
    manifest = Manifest(
        title="solo",
        duration=12.0,
        fps=24,
        character=Character(
            name="Zephyr",
            appearance="short dark hair",
            wardrobe=[
                WardrobeState(id="day", description="denim jacket"),
                WardrobeState(id="night", description="black coat"),
            ],
        ),
        visual_bible=VisualBible(
            settings=[
                SetDesign(
                    name="Loft",
                    description="Zephyr standing beside tall brick arches",
                    set_dressing=["Zephyr holding a lantern", "weathered oak table"],
                )
            ]
        ),
        shots=shots,
    )
    assert planner._insert_palate_cleansers(manifest, _config(), _analysis(60.0)) == 1
    pc = manifest.shots[1]
    assert "zephyr" not in pc.still_prompt.lower()
    assert "weathered oak table" in pc.still_prompt.lower()


def test_direct_shots_anchors_solo_and_duet_hero_vocals_and_clears_ots_shoulder(
    monkeypatch: Any,
) -> None:
    from mvdirector.models import LyricLine, VocalTurn
    from mvdirector.planning import prompts
    from mvdirector.planning.planner import ShotCreative, _direct_shots

    cfg = _config(hero_vocal_max_extreme_angle_seconds=2.5)
    base_analysis = _analysis(30.0)
    base_analysis.lyric_lines = [LyricLine(text="singing through the storm", start=0.2, end=10.0)]

    # 1. Single-character manifest (manifest.characters empty): must still anchor & clear OTS.
    solo_manifest = Manifest(
        title="solo",
        duration=30.0,
        fps=24,
        character=Character(
            name="Maya",
            appearance="short dark hair",
            wardrobe=[WardrobeState(id="day", description="jacket")],
        ),
        visual_bible=VisualBible(settings=[SetDesign(name="Loft", description="brick loft")]),
        shots=[
            _shot(
                "s001",
                0.0,
                5.0,
                type=ShotType.LIPSYNC,
                framing=Framing.CLOSE_UP,
                lyrics="singing through the storm",
            ),
            _shot(
                "s002",
                5.0,
                10.0,
                type=ShotType.LIPSYNC,
                framing=Framing.CLOSE_UP,
                lyrics="singing through the storm",
            ),
        ],
    )
    monkeypatch.setattr(
        planner,
        "_ask_for_batch",
        lambda *a, **kw: {
            "s001": ShotCreative(
                id="s001",
                type=ShotType.LIPSYNC,
                framing=Framing.CLOSE_UP,
                setting="Loft",
                camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
                ots_shoulder="left",
                face_visibility=FaceVisibilityMode.PROFILE,
                still_prompt="Maya singing intensely in the loft.",
                motion_prompt="Maya sings the line with subtle head motion.",
            ),
            "s002": ShotCreative(
                id="s002",
                type=ShotType.LIPSYNC,
                framing=Framing.CLOSE_UP,
                setting="Loft",
                camera_angle=CameraAnglePreset.EYE_LEVEL,
                face_visibility=FaceVisibilityMode.FRONTAL,
                still_prompt="Maya singing in the loft.",
                motion_prompt="Maya sings smoothly.",
            ),
        },
    )
    _direct_shots(solo_manifest, cfg, llm=object(), analysis=base_analysis, solo_vocals=True)
    solo_s1 = solo_manifest.shots[0]
    assert solo_s1.spec is not None
    assert solo_s1.spec.face_visibility is FaceVisibilityMode.THREE_QUARTER
    assert solo_s1.spec.camera_angle is CameraAnglePreset.EYE_LEVEL
    assert solo_s1.ots_shoulder == ""
    assert (
        "over-the-left-shoulder" not in prompts.compose_still_prompt(solo_manifest, solo_s1).lower()
    )

    # 2. Multi-character duet: must resolve FRONTAL (not THREE_QUARTER) and clear ots_shoulder.
    duet_manifest = Manifest(
        title="duet",
        duration=30.0,
        fps=24,
        character=Character(name="Maya", appearance="short dark hair"),
        characters={
            "maya": Character(
                name="Maya",
                appearance="short dark hair",
                wardrobe=[WardrobeState(id="day", description="jacket")],
            ),
            "leo": Character(
                name="Leo",
                appearance="tall curly hair",
                wardrobe=[WardrobeState(id="day", description="coat")],
            ),
        },
        visual_bible=VisualBible(settings=[SetDesign(name="Loft", description="brick loft")]),
        shots=[
            _shot(
                "s001",
                0.0,
                5.0,
                type=ShotType.LIPSYNC,
                framing=Framing.MEDIUM_CLOSE,
                lyrics="singing through the storm",
            ),
            _shot(
                "s002",
                5.0,
                10.0,
                type=ShotType.LIPSYNC,
                framing=Framing.CLOSE_UP,
                lyrics="singing through the storm",
            ),
        ],
    )
    duet_analysis = _analysis(30.0)
    duet_analysis.lyric_lines = [LyricLine(text="singing through the storm", start=0.2, end=10.0)]
    duet_analysis.vocal_turns = [
        VocalTurn(start=0.0, end=5.0, voice="both"),
        VocalTurn(start=5.0, end=10.0, voice="voice_1"),
    ]
    monkeypatch.setattr(
        planner,
        "_ask_for_batch",
        lambda *a, **kw: {
            "s001": ShotCreative(
                id="s001",
                type=ShotType.LIPSYNC,
                framing=Framing.MEDIUM_CLOSE,
                setting="Loft",
                character="maya",
                characters=["maya", "leo"],
                camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
                ots_shoulder="right",
                face_visibility=FaceVisibilityMode.PROFILE,
                still_prompt="Maya and Leo singing together in the loft.",
                motion_prompt="Maya and Leo sing in harmony.",
            ),
            "s002": ShotCreative(
                id="s002",
                type=ShotType.LIPSYNC,
                framing=Framing.CLOSE_UP,
                setting="Loft",
                character="maya",
                camera_angle=CameraAnglePreset.EYE_LEVEL,
                face_visibility=FaceVisibilityMode.FRONTAL,
                still_prompt="Maya singing in the loft.",
                motion_prompt="Maya sings smoothly.",
            ),
        },
    )
    _direct_shots(
        duet_manifest,
        cfg,
        llm=object(),
        analysis=duet_analysis,
        voice_map={"voice_1": "maya", "voice_2": "leo"},
        solo_vocals=False,
    )
    duet_s1 = duet_manifest.shots[0]
    assert duet_s1.spec is not None
    assert duet_s1.spec.face_visibility is FaceVisibilityMode.FRONTAL
    assert duet_s1.spec.camera_angle is CameraAnglePreset.EYE_LEVEL
    assert duet_s1.ots_shoulder == ""
    assert (
        "over-the-right-shoulder"
        not in prompts.compose_still_prompt(duet_manifest, duet_s1).lower()
    )
