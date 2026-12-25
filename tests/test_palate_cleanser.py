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


def test_wardrobe_change_inserts_a_two_second_cutaway_before_the_new_state() -> None:
    shots = [_shot("s001", 0.0, 6.0), _shot("s002", 6.0, 12.0, wardrobe="night")]
    manifest = _manifest(shots)
    inserted = planner._insert_palate_cleansers(manifest, _config(), _analysis(60.0))
    assert inserted == 1
    ids = [s.id for s in manifest.shots]
    assert ids == ["s001", "s002_pc", "s002"]
    pc = manifest.shots[1]
    assert pc.type is ShotType.BROLL and pc.characters == [] and pc.character is None
    assert (pc.start, pc.end) == (6.0, 8.0)
    assert "brick loft" in pc.still_prompt
    assert pc.audio_slice.path == "assets/audio_slices/s002_pc.wav"
    assert manifest.shots[2].start == 8.0 and manifest.shots[2].end == 12.0
    assert [s.index for s in manifest.shots] == [0, 1, 2]
    assert _contiguous(manifest.shots)
    assert manifest.shots[-1].end == 12.0


def test_cutaway_inherits_no_singer_state_and_takes_the_boundary_transition() -> None:
    from mvdirector.models import ContinuityMode

    shots = [
        _shot("s001", 0.0, 6.0),
        _shot(
            "s002",
            6.0,
            12.0,
            wardrobe="night",
            lyrics="I walk alone tonight",
            sfx_path="assets/sfx/door.wav",
            end_frame_path="assets/frames/s002_end.png",
            raw_override={"motion": "hand-written prompt"},
            transition_in="flash",
            continuity=ContinuityMode.CONTINUE,
        ),
    ]
    manifest = _manifest(shots)
    assert planner._insert_palate_cleansers(manifest, _config(), _analysis(60.0)) == 1
    pc, cur = manifest.shots[1], manifest.shots[2]
    assert not pc.lyrics and pc.sfx_path is None and pc.end_frame_path is None
    assert pc.raw_override is None and pc.vocal_dynamics is None and pc.wardrobe is None
    assert pc.transition_in == "flash" and cur.transition_in is None
    assert cur.continuity is ContinuityMode.CUT
    # The singer's own state stays on the singer shot.
    assert cur.lyrics == "I walk alone tonight" and cur.sfx_path == "assets/sfx/door.wav"
    assert cur.raw_override is not None and cur.raw_override.motion == "hand-written prompt"


def test_cut_snaps_back_to_a_beat() -> None:
    shots = [_shot("s001", 0.0, 6.0), _shot("s002", 6.0, 12.0, wardrobe="night")]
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
        _shot("s001", 0.0, 6.0),
        _shot("s002", 6.0, 12.0, wardrobe="night", section="Chorus"),
        _shot("s003", 12.0, 18.0, wardrobe="day", user_locked_type=True),
        _shot("s004", 18.0, 20.5, wardrobe="night"),
    ]
    manifest = _manifest(shots)
    assert planner._insert_palate_cleansers(manifest, _config(), _analysis(60.0)) == 0
    assert [s.id for s in manifest.shots] == ["s001", "s002", "s003", "s004"]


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
