# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Cut 2 tests: one-way ShotSpec cutover, typed ShotCreative, duration splitting, and invariants."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from mvdirector.bench.canary_corpus import CANARY_TRACKS, build_canary_manifest
from mvdirector.comfy.profiles import ProfileCapabilities
from mvdirector.config import ProfileEntryConfig, ProjectConfig
from mvdirector.models import (
    Analysis,
    AssetKind,
    AudioSlice,
    CameraAnglePreset,
    CameraMove,
    Character,
    FaceVisibilityMode,
    Framing,
    IdentityAnchorMode,
    Manifest,
    MouthStateMode,
    PropDesign,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
    update_shot_spec,
)
from mvdirector.planning import planner
from mvdirector.planning.compiled import (
    CompiledAttempt,
    compile_shot_for_qc,
    migrate_legacy_shot,
)
from mvdirector.planning.prompt_lint import check_shot_invariants
from mvdirector.planning.resolver import parse_camera_angle_preset, parse_camera_move
from mvdirector.project import Project


def _make_shot(
    shot_id: str = "s001",
    index: int = 0,
    start: float = 0.0,
    end: float = 4.0,
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    section: str = "Verse 1",
    setting: str = "Station Hall",
    still_prompt: str = "Performer stands beneath tall arched windows.",
    motion_prompt: str = "Gentle shift of weight as light drifts.",
    spec: ShotSpec | None = None,
    character: str | None = "lead",
    characters: list[str] | None = None,
    props: list[str] | None = None,
) -> Shot:
    return Shot(
        id=shot_id,
        index=index,
        start=start,
        end=end,
        section=section,
        type=shot_type,
        framing=framing,
        setting=setting,
        character=character if shot_type.shows_singer else None,
        characters=(
            characters if characters is not None else (["lead"] if shot_type.shows_singer else [])
        ),
        props=props or [],
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        spec=spec,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        num_frames=int(round((end - start) * 24)),
    )


def _make_manifest(shots: list[Shot]) -> Manifest:
    return Manifest(
        title="Cut 2 Generic Test",
        duration=max((s.end for s in shots), default=12.0),
        fps=24,
        character=Character(
            name="Morgan",
            appearance="Vocalist in a dark wool coat",
            wardrobe=[WardrobeState(id="coat", description="Dark charcoal wool coat")],
        ),
        characters={
            "lead": Character(
                name="Morgan",
                appearance="Vocalist in a dark wool coat",
                wardrobe=[WardrobeState(id="coat", description="Dark charcoal wool coat")],
            ),
            "guest": Character(
                name="Devon",
                appearance="Guitarist in a tan canvas jacket",
                wardrobe=[WardrobeState(id="jacket", description="Tan canvas jacket")],
            ),
        },
        visual_bible=VisualBible(
            style="35mm naturalistic cinema",
            palette="amber tungsten and cool slate",
            lighting="soft practical window key",
            settings=[
                SetDesign(
                    name="Station Hall",
                    description="Vaulted brick hall with rain-streaked skylights.",
                )
            ],
            props=[
                PropDesign(
                    id="brass_metronome",
                    name="tarnished brass metronome",
                    description="weighted pyramid metronome with worn wood casing",
                    sections=["Verse 1", "Chorus"],
                )
            ],
        ),
        shots=shots,
    )


# ---------------------------------------------------------------------------
# 2a. ShotCreative typed enum coercion & schema deduplication
# ---------------------------------------------------------------------------


def test_shot_creative_typed_enums_coercion_and_schema_dedup() -> None:
    schema = planner.ShotCreative.model_json_schema()
    props = schema.get("properties", {})
    assert "still_scene" in props and "motion_action" in props
    assert "still_prompt" not in props
    assert "motion_prompt" not in props

    # Tolerant coercion from legacy string phrasings.
    sc = planner.ShotCreative.model_validate(
        {
            "id": "s001",
            "type": "performance",
            "framing": "medium",
            "setting": "Station Hall",
            "still_prompt": "Performer waits near the bench.",
            "motion_prompt": "Slow dolly push toward the bench.",
            "camera_angle": "low three-quarter",
            "camera_move": "slow dolly in",
            "face_visibility": "three-quarter",
        }
    )
    assert sc.still_scene == "Performer waits near the bench."
    assert sc.motion_action == "Slow dolly push toward the bench."
    assert sc.camera_angle is CameraAnglePreset.LOW_ANGLE
    assert sc.camera_move is CameraMove.SLOW_PUSH_IN
    assert sc.face_visibility is FaceVisibilityMode.THREE_QUARTER

    # Negative boundary: substrings like "stillness", "panel", "soundtrack" must NOT false-match.
    assert parse_camera_move("A heavy stillness settles over the wooden panel.") is None
    assert parse_camera_move("The distant soundtrack echoes across the hall.") is None
    assert parse_camera_angle_preset("bird's-eye aerial view") is CameraAnglePreset.OVERHEAD
    assert parse_camera_angle_preset("canted dutch tilt") is CameraAnglePreset.DUTCH_TILT


# ---------------------------------------------------------------------------
# 2b. One-way v1->v2 backfill, update_shot_spec, merge_shot_updates, B-roll cutaway
# ---------------------------------------------------------------------------


def test_legacy_v1_manifest_backfills_on_direct_model_validate_and_preserves_v2(
    tmp_path: Path,
) -> None:
    legacy_payload = {
        "title": "Legacy V1 Track",
        "duration": 8.0,
        "fps": 24,
        "visual_bible": {
            "style": "35mm cinema",
            "palette": "warm amber",
            "lighting": "soft key",
            "settings": [{"name": "Hall", "description": "Brick hall"}],
        },
        "shots": [
            {
                "id": "s001",
                "index": 0,
                "start": 0.0,
                "end": 4.0,
                "type": "performance",
                "framing": "wide",
                "setting": "Hall",
                "camera_angle": "rear over-the-shoulder",
                "still_prompt": "Wide view from behind as the singer looks down the corridor.",
                "motion_prompt": "Lateral tracking shot along the corridor.",
                "audio_slice": {"path": "a.wav", "start": 0.0, "end": 4.0, "head_handle": 0.0},
                "num_frames": 96,
            },
            {
                "id": "s002",
                "index": 1,
                "start": 4.0,
                "end": 8.0,
                "type": "performance",
                "framing": "medium",
                "setting": "Hall",
                "still_prompt": "Legacy export text that differs from v2 spec.",
                "motion_prompt": "Legacy motion text.",
                "spec": {
                    "framing": "close_up",
                    "camera_angle": "low_angle",
                    "camera_move": "static",
                    "face_visibility": "profile",
                    "still_scene": "Authoritative v2 scene prose.",
                    "motion_action": "Authoritative v2 motion prose.",
                },
                "audio_slice": {"path": "b.wav", "start": 4.0, "end": 8.0, "head_handle": 0.0},
                "num_frames": 96,
            },
        ],
    }

    # Direct Manifest.model_validate / model_validate_json covers all 35 Enterprise loaders.
    loaded_direct = Manifest.model_validate_json(json.dumps(legacy_payload))
    s1, s2 = loaded_direct.shots
    assert s1.spec is not None
    assert s1.spec.face_visibility is FaceVisibilityMode.REAR
    assert s1.spec.framing is Framing.WIDE
    assert s1.spec.camera_move is CameraMove.TRACK_LATERAL

    # Existing v2 shot is NEVER overwritten by legacy export fields (no bidirectional mirror).
    assert s2.spec is not None
    assert s2.spec.framing is Framing.CLOSE_UP
    assert s2.spec.face_visibility is FaceVisibilityMode.PROFILE
    assert s2.spec.still_scene == "Authoritative v2 scene prose."

    # Project.load_manifest produces the exact same one-way backfill.
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    proj = Project(root=proj_dir, config=ProjectConfig(title="Legacy V1 Track"))
    proj.manifest_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    loaded_proj = proj.load_manifest()
    assert loaded_proj.shots[0].spec is not None
    assert loaded_proj.shots[0].spec.face_visibility is FaceVisibilityMode.REAR
    assert loaded_proj.shots[1].spec is not None
    assert loaded_proj.shots[1].spec.still_scene == "Authoritative v2 scene prose."


def test_update_shot_spec_syncs_one_way_and_validates() -> None:
    shot = _make_shot(
        still_prompt="Initial scene.",
        motion_prompt="Initial motion.",
        spec=ShotSpec(
            framing=Framing.MEDIUM,
            camera_move=CameraMove.STATIC,
            still_scene="Initial scene.",
            motion_action="Initial motion.",
        ),
    )
    old_spec = shot.spec
    new_spec = update_shot_spec(
        shot,
        framing=Framing.CLOSE_UP,
        camera_move=CameraMove.SLOW_PUSH_IN,
        still_scene="Updated portrait scene by the rain window.",
        motion_action="Gentle head turn toward the glass.",
    )
    assert new_spec is not old_spec
    assert shot.spec is new_spec
    assert shot.framing is Framing.CLOSE_UP
    assert shot.still_prompt == "Updated portrait scene by the rain window."
    assert shot.motion_prompt == "Gentle head turn toward the glass."
    # Export fields never contain compiled prefixes or setting boilerplate.
    assert not shot.still_prompt.startswith("Close-up,")

    # Invalid enum values fail validation cleanly via ShotSpec.model_validate.
    with pytest.raises(ValueError):
        update_shot_spec(shot, framing="not_a_framing")  # type: ignore[arg-type]


def test_merge_shot_updates_forwards_top_level_fields_into_spec(tmp_path: Path) -> None:
    shot = _make_shot()
    manifest = _make_manifest([shot])
    proj_dir = tmp_path / "merge_proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    proj = Project(root=proj_dir, config=ProjectConfig(title="Merge"))
    proj.save_manifest(manifest)

    merged = proj.merge_shot_updates(
        {
            "s001": {
                "framing": "close_up",
                "still_prompt": "Updated studio scene prose.",
                "motion_prompt": "Subtle breath in still air.",
            }
        }
    )
    updated = merged.shot("s001")
    assert updated.framing is Framing.CLOSE_UP
    assert updated.spec is not None
    assert updated.spec.framing is Framing.CLOSE_UP
    assert updated.spec.still_scene == "Updated studio scene prose."
    assert updated.spec.motion_action == "Subtle breath in still air."


def test_apply_rule_based_cutaway_always_stages_resting_broll_props() -> None:
    shot = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        props=["brass_metronome"],
    )
    manifest = _make_manifest([shot])
    # Even when set movement depicts a live crowd (collective_atmosphere=True), B-roll props
    # must stay resting untouched (never "in motion" with unanchored disembodied hands).
    manifest.visual_bible.settings[0].movement = "cheering crowd swaying in the distance"
    planner.apply_rule_based_cutaway(
        shot,
        manifest.visual_bible,
        characters=manifest.characters,
    )
    assert shot.type is ShotType.BROLL
    assert shot.spec is not None
    assert shot.spec.face_visibility is FaceVisibilityMode.NONE
    assert "resting" in shot.spec.still_scene.lower()
    assert "in motion" not in shot.spec.still_scene.lower()
    assert "in motion" not in shot.spec.motion_action.lower()


# ---------------------------------------------------------------------------
# 2c. Plan-time beat-locked splitting for overlong HANDS_DETAIL / static inserts
# ---------------------------------------------------------------------------


def _beat_analysis(duration: float = 16.0, bpm: float = 120.0) -> Analysis:
    step = 60.0 / bpm
    beats = [round(i * step, 3) for i in range(int(duration / step) + 1)]
    bars = beats[::4]
    return Analysis(
        duration=duration,
        tempo_bpm=bpm,
        beats=beats,
        bars=bars,
        bar_intensity=[0.5] * max(1, len(bars)),
        vocal_windows=[],
    )


def test_shorten_overlong_hands_detail_option1_extends_neighbor_on_beat() -> None:
    s1 = _make_shot("s001", 0, 0.0, 2.5, shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
    s2 = _make_shot(
        "s002",
        1,
        2.5,
        8.0,  # 5.5s HANDS_DETAIL (> 3.0s cap)
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="Gloved hands adjusting the brass metronome dial.",
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
            camera_move=CameraMove.STATIC,
            still_scene="Gloved hands adjusting the brass metronome dial.",
            motion_action="Fingers turn the small brass screw steadily.",
            is_tight_insert=True,
        ),
    )
    s3 = _make_shot("s003", 2, 8.0, 12.0, shot_type=ShotType.PERFORMANCE, framing=Framing.WIDE)
    manifest = _make_manifest([s1, s2, s3])
    cfg = ProjectConfig()
    cfg.video.max_clip_seconds = 6.0
    analysis = _beat_analysis(12.0, bpm=120.0)

    planner._shorten_overlong_static_inserts(manifest, cfg, analysis)
    assert len(manifest.shots) == 3
    assert s2.duration <= 3.0 + 1e-6
    assert s2.duration >= 1.5 - 1e-6
    # Continuous timeline preserved without gaps or overlaps.
    assert s1.end == pytest.approx(s2.start)
    assert s2.end == pytest.approx(s3.start)
    assert s1.duration <= cfg.video.max_clip_seconds + 1e-6
    assert s3.duration <= cfg.video.max_clip_seconds + 1e-6
    # Boundary landed on an analysis beat.
    assert any(abs(s2.start - b) < 1e-3 for b in analysis.beats)


def test_shorten_overlong_hands_detail_option2a_enables_allow_cuts_when_supported() -> None:
    # Neighbors are already at max_clip_seconds so Option 1 cannot absorb time.
    s1 = _make_shot("s001", 0, 0.0, 6.0, shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
    s2 = _make_shot(
        "s002",
        1,
        6.0,
        12.0,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
            camera_move=CameraMove.STATIC,
            still_scene="Hands resting beside the metronome.",
            motion_action="Fingers tap once on the wood.",
            is_tight_insert=True,
        ),
    )
    manifest = _make_manifest([s1, s2])
    cfg = ProjectConfig()
    cfg.video.max_clip_seconds = 6.0
    cfg.profiles["i2v"] = ProfileEntryConfig(
        workflow="i2v.json",
        capabilities=ProfileCapabilities(
            modality="video",
            supports_internal_cuts=True,
            max_static_insert_seconds=3.0,
        ),
    )

    planner._shorten_overlong_static_inserts(manifest, cfg, _beat_analysis(12.0))
    assert len(manifest.shots) == 2
    assert s2.allow_cuts is True


def test_shorten_overlong_hands_detail_option2b_splits_into_coverage_group() -> None:
    s1 = _make_shot("s001", 0, 0.0, 6.0, shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
    s2 = _make_shot(
        "s002",
        1,
        6.0,
        12.0,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
            camera_move=CameraMove.STATIC,
            still_scene="Hands turning a rusted brass key in a lock.",
            motion_action="Thumb turns the key gently.",
            is_tight_insert=True,
        ),
    )
    manifest = _make_manifest([s1, s2])
    cfg = ProjectConfig()
    cfg.video.max_clip_seconds = 6.0
    cfg.profiles["i2v"] = ProfileEntryConfig(
        workflow="i2v.json",
        capabilities=ProfileCapabilities(
            modality="video",
            supports_internal_cuts=False,
            max_static_insert_seconds=3.0,
        ),
    )

    planner._shorten_overlong_static_inserts(manifest, cfg, _beat_analysis(12.0))
    assert len(manifest.shots) == 3
    hands_shot = next(s for s in manifest.shots if s.id == "s002")
    companion = manifest.shots[-1]
    assert hands_shot.duration <= 3.0 + 1e-6
    assert companion.duration >= 1.5 - 1e-6
    assert hands_shot.coverage_group
    assert companion.coverage_group == hands_shot.coverage_group
    assert hands_shot.coverage_cut_times
    assert (
        companion.spec is not None
        and companion.spec.face_visibility is not FaceVisibilityMode.HANDS_DETAIL
    )
    # Exact continuous timeline across all 3 shots.
    assert manifest.shots[0].start == pytest.approx(0.0)
    assert manifest.shots[0].end == pytest.approx(manifest.shots[1].start)
    assert manifest.shots[1].end == pytest.approx(manifest.shots[2].start)
    assert manifest.shots[2].end == pytest.approx(12.0)


def test_shorten_overlong_static_inserts_ignores_short_lipsync_and_ordinary_broll() -> None:
    short_hands = _make_shot(
        "s001",
        0,
        0.0,
        2.5,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
            camera_move=CameraMove.STATIC,
            still_scene="Hands holding a ticket stub.",
            motion_action="Fingers fold the edge.",
        ),
    )
    long_lipsync = _make_shot(
        "s002",
        1,
        2.5,
        8.0,
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            face_visibility=FaceVisibilityMode.FRONTAL,
            camera_move=CameraMove.STATIC,
            still_scene="Singer faces camera in warm key light.",
            motion_action="Sings steadily into the lens.",
        ),
    )
    ordinary_broll = _make_shot(
        "s003",
        2,
        8.0,
        13.5,
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        still_prompt="Rain streaks down a glass station window.",
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            face_visibility=FaceVisibilityMode.NONE,
            camera_move=CameraMove.STATIC,
            still_scene="Rain streaks down a glass station window.",
            motion_action="Droplets slide slowly down the pane.",
            is_tight_insert=True,
        ),
    )
    manifest = _make_manifest([short_hands, long_lipsync, ordinary_broll])
    planner._shorten_overlong_static_inserts(manifest, ProjectConfig(), _beat_analysis(13.5))
    assert [s.id for s in manifest.shots] == ["s001", "s002", "s003"]
    assert short_hands.duration == pytest.approx(2.5)
    assert long_lipsync.duration == pytest.approx(5.5)
    assert ordinary_broll.duration == pytest.approx(5.5)


# ---------------------------------------------------------------------------
# 2c. Consolidated check_shot_invariants + AST prompt-writer CI check
# ---------------------------------------------------------------------------


def test_check_shot_invariants_passes_clean_shots_and_catches_all_violations() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    for shot in manifest.shots:
        compiled = compile_shot_for_qc(manifest, shot, kind=AssetKind.STILL)
        issues = check_shot_invariants(manifest, shot, compiled)
        assert [i for i in issues if i.severity == "error"] == [], f"{shot.id}: {issues}"

    # 1. Framing inequality + missing leading label + governed budget drop + audio jargon.
    shot = _make_shot("s010", 0, 0.0, 3.0, shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP)
    shot.lyrics = ""
    shot.wardrobe = "nonexistent_wardrobe"
    other_lip = _make_shot(
        "s009", 1, 3.0, 6.0, shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP
    )
    other_lip.lyrics = "Hold the light"
    bad_manifest = _make_manifest([shot, other_lip])
    bad_compiled = CompiledAttempt(
        shot_id=shot.id,
        kind=AssetKind.STILL,
        shot_type=ShotType.LIPSYNC,
        framing=Framing.WIDE,
        camera_move=CameraMove.ORBIT,
        face_visibility=FaceVisibilityMode.REAR,
        mouth_state=MouthStateMode.CLOSED,
        generator_prompt="Random scene without framing label synced on the snare hit.",
        budget_drops=["prompt_budget:budget:framing->governed_over_budget"],
    )
    caps = ProfileCapabilities(modality="video", supports_camera_motion=False)
    issues = check_shot_invariants(
        bad_manifest,
        shot,
        bad_compiled,
        caps,
        lipsync_widest=Framing.MEDIUM_CLOSE,
    )
    rules = {i.rule for i in issues}
    assert "invariant_compiled_framing_mismatch" in rules
    assert "invariant_missing_framing_label" in rules
    assert "invariant_lipsync_framing_floor" in rules
    assert "invariant_lipsync_face_visibility" in rules
    assert "invariant_lipsync_mouth_state" in rules
    assert "invariant_lipsync_missing_lyrics" in rules
    assert "invariant_stationary_camera_capability" in rules
    assert "invariant_invalid_wardrobe" in rules
    assert "governed_over_budget" in rules
    assert "audio_jargon_in_visual_prompt" in rules

    # 2. HANDS_DETAIL duration cap + face anchor leak + camera move + mouth state.
    hands_shot = _make_shot(
        "s011", 1, 3.0, 8.5, shot_type=ShotType.PERFORMANCE, framing=Framing.CLOSE_UP
    )
    update_shot_spec(
        hands_shot,
        face_visibility=FaceVisibilityMode.HANDS_DETAIL,
        identity_anchor_mode=IdentityAnchorMode.FULL,
    )
    hands_compiled = CompiledAttempt(
        shot_id=hands_shot.id,
        kind=AssetKind.VIDEO,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        camera_move=CameraMove.SLOW_PULL_BACK,
        face_visibility=FaceVisibilityMode.HANDS_DETAIL,
        mouth_state=MouthStateMode.SINGING,
        is_hands_detail=True,
        bound_ref_roles=["reference_image", "reference_face"],
        generator_prompt="Close-up of hands pulling away. Always: sharp jawline.",
    )
    hands_issues = check_shot_invariants(
        _make_manifest([hands_shot]),
        hands_shot,
        hands_compiled,
        ProfileCapabilities(modality="video", max_static_insert_seconds=3.0),
    )
    hands_rules = {i.rule for i in hands_issues}
    assert "invariant_hands_detail_anchor_leak" in hands_rules
    assert "invariant_hands_detail_mouth" in hands_rules
    assert "invariant_hands_detail_camera" in hands_rules
    assert "invariant_hands_detail_duration_cap" in hands_rules

    # 3. BROLL no-character & resting-prop invariant.
    broll_shot = _make_shot(
        "s012",
        2,
        8.5,
        11.0,
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        props=["brass_metronome"],
    )
    broll_compiled = CompiledAttempt(
        shot_id=broll_shot.id,
        kind=AssetKind.STILL,
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        face_visibility=FaceVisibilityMode.NONE,
        bound_ref_roles=["reference_image"],
        still_scene="Morgan watches the brass metronome in motion on the desk.",
        generator_prompt="Close-up. Morgan watches the brass metronome in motion on the desk.",
    )
    broll_rules = {
        i.rule
        for i in check_shot_invariants(_make_manifest([broll_shot]), broll_shot, broll_compiled)
    }
    assert "invariant_broll_character_ref" in broll_rules
    assert "invariant_broll_unbound_cast" in broll_rules
    assert "invariant_broll_prop_not_resting" in broll_rules


def test_check_prompt_writers_passes_repo_and_catches_illegal_mutations(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "check_prompt_writers.py"

    # 1. Real repository must pass cleanly.
    ok = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
    assert ok.returncode == 0, ok.stdout + ok.stderr

    # 2. Synthetic violations must be caught; update_shot_spec and spec-inclusive model_copy pass.
    src_dir = tmp_path / "src" / "mvdirector" / "generation"
    src_dir.mkdir(parents=True)
    bad_file = src_dir / "runner.py"
    bad_file.write_text(
        "\n".join(
            [
                "def bad(shot, prompt):",
                "    shot.still_prompt = 'direct write'",
                "    shot.framing = 'wide'",
                "    shot.model_copy(update={'framing': 'close_up'})",
                "    prompt = f'{prompt} extra tail'",
                "    return prompt",
                "",
                "def good(shot):",
                "    update_shot_spec(shot, framing='wide', still_scene='clean')",
                "    shot.model_copy(update={'framing': 'close_up', 'spec': shot.spec})",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    bad = subprocess.run(
        [sys.executable, str(script), "--root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 1
    out = bad.stdout + bad.stderr
    assert "direct assignment to '.still_prompt'" in out
    assert "direct assignment to '.framing'" in out
    assert "without 'spec'" in out
    assert "post-render string concatenation" in out
    assert "good" not in out


def test_migrate_legacy_shot_handles_edge_cases() -> None:
    s = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up of fingers tapping a wooden desk, face out of frame.",
        motion_prompt="Steady hold.",
    )
    spec = migrate_legacy_shot(s)
    assert spec.face_visibility is FaceVisibilityMode.HANDS_DETAIL
    assert spec.is_tight_insert is True


def _find_regex_redos_hazards(pattern: str | re.Pattern[str], flags: int = 0) -> list[str]:
    """Deterministically inspect a compiled regex AST for ReDoS / superlinear structures."""
    re_parser: Any = importlib.import_module("re._parser")
    pat_str = pattern.pattern if isinstance(pattern, re.Pattern) else pattern
    pat_flags = pattern.flags if isinstance(pattern, re.Pattern) else flags
    parsed = re_parser.parse(pat_str, pat_flags)

    disjoint_category_pairs = frozenset(
        {
            frozenset({re_parser.CATEGORY_SPACE, re_parser.CATEGORY_NOT_SPACE}),
            frozenset({re_parser.CATEGORY_WORD, re_parser.CATEGORY_NOT_WORD}),
            frozenset({re_parser.CATEGORY_DIGIT, re_parser.CATEGORY_NOT_DIGIT}),
            frozenset({re_parser.CATEGORY_WORD, re_parser.CATEGORY_SPACE}),
            frozenset({re_parser.CATEGORY_DIGIT, re_parser.CATEGORY_SPACE}),
        }
    )

    def _single_category(node: tuple[Any, Any]) -> Any | None:
        op, av = node
        if op == re_parser.CATEGORY:
            return av
        if op == re_parser.IN and len(av) == 1 and av[0][0] == re_parser.CATEGORY:
            return av[0][1]
        return None

    def _literal_matches_category(ch: str, cat: Any) -> bool:
        if cat == re_parser.CATEGORY_SPACE:
            return ch.isspace()
        if cat == re_parser.CATEGORY_NOT_SPACE:
            return not ch.isspace()
        if cat == re_parser.CATEGORY_DIGIT:
            return bool(re.match(r"\d", ch))
        if cat == re_parser.CATEGORY_NOT_DIGIT:
            return not bool(re.match(r"\d", ch))
        if cat == re_parser.CATEGORY_WORD:
            return bool(re.match(r"\w", ch))
        if cat == re_parser.CATEGORY_NOT_WORD:
            return not bool(re.match(r"\w", ch))
        return True

    def _literal_matches_in(codepoint: int, in_items: Any) -> bool:
        negated = bool(in_items and in_items[0][0] == re_parser.NEGATE)
        candidates = {chr(codepoint)}
        if pat_flags & re.IGNORECASE:
            candidates.add(chr(codepoint).lower())
            candidates.add(chr(codepoint).upper())
        matched = False
        for item_op, item_av in in_items:
            if item_op == re_parser.NEGATE:
                continue
            if item_op == re_parser.LITERAL:
                if any(ord(c) == item_av for c in candidates):
                    matched = True
                    break
            elif item_op == re_parser.RANGE:
                lo, hi = item_av
                if any(lo <= ord(c) <= hi for c in candidates):
                    matched = True
                    break
            elif item_op == re_parser.CATEGORY:
                if any(_literal_matches_category(c, item_av) for c in candidates):
                    matched = True
                    break
            else:
                return True
        return (not matched) if negated else matched

    def _can_match_same_char(node_a: tuple[Any, Any], node_b: tuple[Any, Any]) -> bool:
        op_a, av_a = node_a
        op_b, av_b = node_b
        if op_a == re_parser.ANY or op_b == re_parser.ANY:
            return True
        cat_a = _single_category(node_a)
        cat_b = _single_category(node_b)
        if cat_a is not None and cat_b is not None:
            return frozenset({cat_a, cat_b}) not in disjoint_category_pairs
        if (op_a, av_a) == (op_b, av_b):
            return True
        if op_a == re_parser.LITERAL and cat_b is not None:
            return _literal_matches_category(chr(av_a), cat_b)
        if op_b == re_parser.LITERAL and cat_a is not None:
            return _literal_matches_category(chr(av_b), cat_a)
        if op_a == re_parser.LITERAL and op_b == re_parser.IN:
            return _literal_matches_in(av_a, av_b)
        if op_b == re_parser.LITERAL and op_a == re_parser.IN:
            return _literal_matches_in(av_b, av_a)
        return op_a in (re_parser.IN, re_parser.CATEGORY) and op_b in (
            re_parser.IN,
            re_parser.CATEGORY,
        )

    repeat_ops = (re_parser.MAX_REPEAT, re_parser.MIN_REPEAT, re_parser.POSSESSIVE_REPEAT)

    def _unwrap_unbounded_sub(node: tuple[Any, Any]) -> list[Any] | None:
        cur: tuple[Any, Any] = node
        while cur[0] == re_parser.SUBPATTERN:
            inner = list(cur[1][3])
            if len(inner) != 1:
                return None
            cur = inner[0]
        if cur[0] in repeat_ops and cur[1][1] == re_parser.MAXREPEAT:
            return list(cur[1][2])
        return None

    hazards: list[str] = []

    def _walk(nodes: Any, *, in_unbounded: bool = False, finite_product: int = 1) -> None:
        items = list(nodes)
        for idx, (op, av) in enumerate(items):
            cur_unbounded = _unwrap_unbounded_sub((op, av))
            if cur_unbounded is not None and idx + 1 < len(items):
                nxt_unbounded = _unwrap_unbounded_sub(items[idx + 1])
                if nxt_unbounded is not None:
                    if len(cur_unbounded) == 1 and len(nxt_unbounded) == 1:
                        if _can_match_same_char(cur_unbounded[0], nxt_unbounded[0]):
                            hazards.append("adjacent overlapping unbounded quantifiers")
                    else:
                        hazards.append("adjacent compound unbounded quantifiers")
            if op in repeat_ops:
                _mn, mx, sub = av
                if mx == re_parser.MAXREPEAT:
                    if in_unbounded:
                        hazards.append("nested unbounded quantifier")
                    _walk(sub, in_unbounded=True, finite_product=finite_product)
                else:
                    if mx > 64:
                        hazards.append(f"excessive finite quantifier bound ({mx})")
                    next_prod = finite_product * max(1, mx)
                    if finite_product > 1 and mx > 1 and next_prod > 16:
                        hazards.append(f"excessive nested finite quantifier product ({next_prod})")
                    if mx > 1:
                        sub_items = list(sub)
                        if len(sub_items) == 1 and _unwrap_unbounded_sub(sub_items[0]) is not None:
                            hazards.append(
                                "unbounded quantifier repeated finitely without separator"
                            )
                        elif len(sub_items) >= 2:
                            first_u = _unwrap_unbounded_sub(sub_items[0])
                            last_u = _unwrap_unbounded_sub(sub_items[-1])
                            if (
                                first_u is not None
                                and last_u is not None
                                and (
                                    len(first_u) != 1
                                    or len(last_u) != 1
                                    or _can_match_same_char(first_u[0], last_u[0])
                                )
                            ):
                                hazards.append(
                                    "finitely repeated group with overlapping unbounded edges"
                                )
                    _walk(sub, in_unbounded=in_unbounded, finite_product=next_prod)
            elif op == re_parser.BRANCH:
                if in_unbounded:
                    hazards.append("alternation inside unbounded quantifier")
                for branch in av[1]:
                    _walk(branch, in_unbounded=in_unbounded, finite_product=finite_product)
            elif op == re_parser.ATOMIC_GROUP:
                _walk(av, in_unbounded=in_unbounded, finite_product=finite_product)
            elif op == re_parser.SUBPATTERN:
                _walk(av[3], in_unbounded=in_unbounded, finite_product=finite_product)
            elif op in (re_parser.ASSERT, re_parser.ASSERT_NOT):
                _walk(av[1], in_unbounded=in_unbounded, finite_product=finite_product)
            elif op == re_parser.GROUPREF and in_unbounded:
                hazards.append("backreference inside unbounded quantifier")
            elif op == re_parser.ANY and (in_unbounded or finite_product > 1):
                hazards.append("wildcard ANY inside repeating group")

    _walk(parsed)
    # Unanchored leading unbounded run followed by more pattern: re.search/sub restart at every
    # position inside the run and rescan it, so a long non-matching run costs O(n^2).
    top = list(parsed)
    sequences = (
        [list(b) for b in top[0][1][1]]
        if len(top) == 1 and top[0][0] == re_parser.BRANCH
        else [top]
    )
    for seq in sequences:
        if len(seq) > 1 and _unwrap_unbounded_sub(seq[0]) is not None:
            hazards.append("unanchored leading unbounded quantifier (quadratic search restarts)")
    return hazards


def test_qa_cut2_split_unique_audio_slice_no_lipsync_stretch_long_id_and_redos() -> None:
    """QA Pass 1 regressions: unique audio slice, no LIPSYNC stretch, long IDs, ReDoS linearity."""
    from mvdirector.planning import renderer
    from mvdirector.planning.renderer import _scrub_prose_body_crops, _scrub_prose_framing

    # 1. HANDS_DETAIL boxed between two LIPSYNC shots must NOT stretch a LIPSYNC neighbor;
    #    must split via Option 2b with a unique companion audio_slice.path and safe <=64-char IDs.
    long_id = "s_" + "a" * 54
    lip_prev = _make_shot("s001", 0, 0.0, 3.0, shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP)
    lip_prev.lyrics = "Line one"
    hands = _make_shot(
        long_id,
        1,
        3.0,
        9.0,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
            camera_move=CameraMove.STATIC,
            still_scene="Gloved hands turning a brass lock.",
            motion_action="Fingers turn the latch.",
            is_tight_insert=True,
        ),
    )
    lip_next = _make_shot(
        "s003", 2, 9.0, 12.0, shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP
    )
    lip_next.lyrics = "Line two"
    manifest = _make_manifest([lip_prev, hands, lip_next])
    planner._shorten_overlong_static_inserts(manifest, ProjectConfig(), _beat_analysis(12.0))
    assert len(manifest.shots) == 4
    assert lip_prev.duration == pytest.approx(3.0)
    assert lip_next.duration == pytest.approx(3.0)
    comp = manifest.shots[2]
    assert len(comp.id) <= 64
    assert comp.coverage_group is not None
    assert len(comp.coverage_group) <= 64
    assert comp.audio_slice.path != hands.audio_slice.path
    assert comp.audio_slice.path.endswith(f"{comp.id}.wav")

    # 2. Single-shot overlong HANDS_DETAIL manifest with empty beats splits safely with no crash.
    solo = _make_shot(
        "s099",
        0,
        0.0,
        6.0,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
            camera_move=CameraMove.STATIC,
            still_scene="Hands resting on keys.",
            motion_action="Fingers press softly.",
        ),
    )
    solo_manifest = _make_manifest([solo])
    planner._shorten_overlong_static_inserts(solo_manifest, ProjectConfig(), analysis=None)
    assert len(solo_manifest.shots) == 2
    assert solo_manifest.shots[0].end == pytest.approx(solo_manifest.shots[1].start)
    assert solo_manifest.shots[1].audio_slice.path != solo_manifest.shots[0].audio_slice.path

    # 3. update_shot_spec rejects unknown/mass-assignment fields via StrictModel extra='forbid'.
    with pytest.raises(ValueError):
        update_shot_spec(solo, injected_field="evil")

    # 4. Deterministic ReDoS structural AST audit (zero wall-clock ratio flakiness under CI load):
    #    every compiled regex invoked by _scrub_prose_framing / _scrub_prose_body_crops must be
    #    free of nested unbounded quantifiers, alternation/backref repeats, or overlapping runs.
    scrub_regexes = (
        ("_SCHEMA_ENUM_RE", renderer._SCHEMA_ENUM_RE),
        ("_PROSE_FRAMING_SENTENCE_RE", renderer._PROSE_FRAMING_SENTENCE_RE),
        ("_PROSE_FRAMING_LEAD_RE", renderer._PROSE_FRAMING_LEAD_RE),
        ("_PROSE_FRAMING_INLINE_RE", renderer._PROSE_FRAMING_INLINE_RE),
        ("_POSSESSIVE_PRE_RE", renderer._POSSESSIVE_PRE_RE),
        ("_PROSE_BODY_CROP_RE", renderer._PROSE_BODY_CROP_RE),
        ("_PROSE_COLLARBONE_CROP_RE", renderer._PROSE_COLLARBONE_CROP_RE),
        ("_MULTI_SPACE_RE", renderer._MULTI_SPACE_RE),
        ("_SENTENCE_CAP_RE", renderer._SENTENCE_CAP_RE),
    )
    for name, compiled in scrub_regexes:
        hazards = _find_regex_redos_hazards(compiled)
        assert not hazards, f"{name} contains ReDoS hazard(s): {hazards}"

    # Also audit any inline re.<op>("...", ...) calls inside the scrubbing functions themselves
    # (e.g. re.sub(r"\s+([,.;!?])", ...) inside _scrub_prose_body_crops).
    inline_patterns: list[tuple[str, str]] = []
    for fn in (_scrub_prose_framing, _scrub_prose_body_crops):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "re"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                inline_patterns.append((fn.__name__, node.args[0].value))
    assert inline_patterns, "Expected inline regex audit to discover _scrub_prose_body_crops call"
    for fn_name, raw_pat in inline_patterns:
        hazards = _find_regex_redos_hazards(raw_pat)
        assert not hazards, f"Inline regex {raw_pat!r} in {fn_name} has ReDoS hazard(s): {hazards}"

    # Non-vacuous self-test: structural AST checker MUST flag catastrophic & polynomial patterns
    # while accepting bounded linear patterns.
    catastrophic_patterns = (
        r"(a+)+$",
        r"(a+?)+$",
        r"([a-z]+|[a-z]+)+$",
        r"(?:a|ab)+$",
        r"(a+){2,}$",
        r"(a+){2,5}$",
        r"(a+){5}$",
        r"(a+)(a+)x",
        r"[a-z]+a+x",
        r"\w+a+x",
        r"\s+ +x",
        r"(?:\w+\s*)+x",
        r"(?:a|aa)+$",
        r"(?:wide\s+)+smile",
        r"(\S+\s+)+collar",
        r"(a)(?:\1)+$",
        r"\s+\s+x",
        r"\w+\w+x",
        r"(?:.*a)+$",
        r"(?:a{1,5}){1,5}$",
        r"\s+([,.;!?])",
        r"x|\s+y",
        r"(?>(a+)+)$",
        r"(?:(a+)+)++$",
    )
    for bad in catastrophic_patterns:
        assert _find_regex_redos_hazards(bad), f"AST checker failed to reject ReDoS pattern {bad!r}"
    linear_patterns = (
        r"\bwide\s+(?:shot|view)\b",
        r"(?:\S+\s+){1,5}collarbone",
        r"[^.!?]{0,40}[.!?]",
        r"(?<!\s)\s+([,.;!?])",
        r"\s+",
    )
    for good in linear_patterns:
        assert not _find_regex_redos_hazards(good), f"False positive on linear pattern {good!r}"

    # 5. Functional execution on long adversarial inputs: preserve legitimate prose, strip true
    #    framing/body-crop prefixes cleanly, and verify idempotence.
    adversarial_cases = (
        ("from just above ", "soft-spun ", "collar", 1500, "soft-spun collar"),
        ("", "wide ", "smile", 2000, "wide smile"),
        ("", "full-body ", "silhouette", 1500, "silhouette"),
        ("framed from the ", "upper ", "edge", 1500, "upper edge"),
        ("Performer's ", "head and shoulders ", "glow.", 500, "head and shoulders glow."),
    )
    for prefix, unit, suffix, reps, expected_tail in adversarial_cases:
        text = prefix + unit * reps + suffix
        scrubbed_framing = _scrub_prose_framing(text)
        scrubbed_crops = _scrub_prose_body_crops(text)
        assert scrubbed_framing.lower().endswith(expected_tail)
        assert scrubbed_crops.lower().endswith(expected_tail)
        # Idempotent under repeated scrubbing.
        assert _scrub_prose_framing(scrubbed_framing) == scrubbed_framing
        assert _scrub_prose_body_crops(scrubbed_crops) == scrubbed_crops

    # Long whitespace runs (with and without trailing punctuation) keep exact outputs through the
    # run-anchored inline space-before-punctuation scrub.
    long_ws = " " * 5000
    assert _scrub_prose_body_crops("a" + long_ws + "b") == "A b"
    assert _scrub_prose_body_crops("a" + long_ws + ", b" + long_ws + "!") == "A, b!"
    assert _scrub_prose_body_crops("a \t\n ; b .") == "A; b."
    assert _scrub_prose_framing("Wide shot: rain" + long_ws + ". Close-up: eyes" + long_ws) == (
        "Rain. Eyes"
    )
    # Repeated framing-lead sentences exercise the O(1) possessive guard path cleanly.
    repeated_leads = "Wide shot: neon rain falls. " * 250
    cleaned_leads = _scrub_prose_framing(repeated_leads)
    assert cleaned_leads.startswith("Neon rain falls.")
    assert "wide shot" not in cleaned_leads.lower()
    assert cleaned_leads.count("Neon rain falls.") == 250
    # Possessive anatomical phrasing & long/Unicode/multi-space names remain intact while
    # empty/whitespace/Unicode prose is handled cleanly.
    assert _scrub_prose_framing("") == ""
    assert _scrub_prose_framing("   \t\n  ") == ""
    for preserved in (
        "Performer's head and shoulders glow.",
        "Alexandrina's head and shoulders glow.",
        "Alexandrina\u2019s head and shoulders glow.",
        "Christopher's wide smile.",
        "Christopher-Bartholomew's head and shoulders silhouette.",
    ):
        assert _scrub_prose_framing(preserved) == preserved
    assert (
        _scrub_prose_framing("Wide shot: Alexandrina's head and shoulders glow.")
        == "Alexandrina's head and shoulders glow."
    )
    assert (
        _scrub_prose_framing("Wide shot: caf\u00e9 lights shimmer.") == "Caf\u00e9 lights shimmer."
    )
    # Verify exact equivalence of the bounded lookback guard against full-prefix matching across
    # long whitespace runs and word-boundary edge cases ("this" vs "his", "xtheir" vs "their").
    for sample in (
        "their" + " " * 24,
        "this" + " " * 24,
        "xtheir" + " " * 24,
        "Alexandrina's" + " " * 24,
        "Alexandrina\u2019s\t\n ",
    ):
        ws = len(sample)
        while ws > 0 and sample[ws - 1].isspace():
            ws -= 1
        bounded = bool(renderer._POSSESSIVE_PRE_RE.search(sample[max(0, ws - 16) : ws] + " "))
        full = bool(renderer._POSSESSIVE_PRE_RE.search(sample))
        assert bounded is full, f"Bounded possessive guard diverged on {sample!r}"
