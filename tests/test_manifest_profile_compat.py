# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Backward/forward manifest compatibility and validation for capability-routing fields."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from mvdirector.models import (
    MANIFEST_SCHEMA_VERSION,
    AssetKind,
    AssetState,
    Attempt,
    AudioSlice,
    ImageRole,
    Manifest,
    PaletteMode,
    RetryStrategy,
    Shot,
    ShotType,
    VideoRole,
)
from mvdirector.project import Project

ROOT = Path(__file__).resolve().parent.parent

_SHOT_PROFILE_KEYS = (
    "image_role",
    "video_role",
    "palette_mode",
    "anchor_asset_ids",
    "requires_audio_input",
    "requires_multi_image_ref",
    "requires_first_last_frame",
    "requires_layout_sketch",
    "image_profile_override",
    "video_profile_override",
    "image_profile",
    "video_profile",
    "post_recolor_mask",
    "post_recolor_hex",
)

_ATTEMPT_PROFILE_KEYS = (
    "profile_id",
    "render_seconds",
    "actual_fps",
    "actual_duration_sec",
    "has_audio",
)


def _make_shot(**overrides: Any) -> Shot:
    payload: dict[str, Any] = {
        "id": "s001",
        "index": 0,
        "start": 0.0,
        "end": 3.0,
        "type": ShotType.LIPSYNC,
        "audio_slice": AudioSlice(
            path="assets/audio_slices/s001.wav",
            start=0.0,
            end=3.0,
            head_handle=0.0,
        ),
        "num_frames": 73,
    }
    payload.update(overrides)
    return Shot(**payload)


def _make_attempt(**overrides: Any) -> Attempt:
    payload: dict[str, Any] = {
        "number": 1,
        "strategy": RetryStrategy.INITIAL,
        "seed": 42,
        "prompt": "Singer under neon light.",
    }
    payload.update(overrides)
    return Attempt(**payload)


# ------------------------------------------------------------------ backward compatibility


def test_example_manifest_loads_without_migration() -> None:
    raw = (ROOT / "examples" / "manifest.example.json").read_text(encoding="utf-8")
    manifest = Manifest.model_validate_json(raw)
    assert manifest.schema_version == MANIFEST_SCHEMA_VERSION == 1
    assert len(manifest.shots) >= 2

    for shot in manifest.shots:
        assert shot.image_role is None
        assert shot.video_role is None
        assert shot.palette_mode is None
        assert shot.anchor_asset_ids == []
        assert shot.requires_audio_input is False
        assert shot.requires_multi_image_ref is False
        assert shot.requires_first_last_frame is False
        assert shot.requires_layout_sketch is False
        assert shot.image_profile_override is None
        assert shot.video_profile_override is None
        assert shot.image_profile is None
        assert shot.video_profile is None
        assert shot.post_recolor_mask is None
        assert shot.post_recolor_hex is None

        for attempt in (*shot.still.attempts, *shot.video.attempts):
            assert attempt.profile_id is None
            assert attempt.render_seconds is None
            assert attempt.actual_fps is None
            assert attempt.actual_duration_sec is None
            assert attempt.has_audio is None


def test_pre_profile_manifest_fixture_loads_via_project(project: Project) -> None:
    legacy_payload = {
        "schema_version": 1,
        "title": "Legacy Fixture",
        "duration": 6.0,
        "fps": 24,
        "shots": [
            {
                "id": "s001",
                "index": 0,
                "start": 0.0,
                "end": 3.0,
                "type": "lipsync",
                "audio_slice": {
                    "path": "assets/audio_slices/s001.wav",
                    "start": 0.0,
                    "end": 3.0,
                    "head_handle": 0.0,
                },
                "num_frames": 73,
                "still": {
                    "status": "passed",
                    "selected_attempt": 1,
                    "attempts": [
                        {
                            "number": 1,
                            "strategy": "initial",
                            "seed": 11,
                            "prompt": "Close-up portrait.",
                            "path": "assets/stills/s001_a01.png",
                        }
                    ],
                },
                "video": {
                    "status": "passed",
                    "selected_attempt": 1,
                    "attempts": [
                        {
                            "number": 1,
                            "strategy": "initial",
                            "seed": 22,
                            "prompt": "Singing directly to camera.",
                            "path": "assets/videos/s001_a01.mp4",
                        }
                    ],
                },
            }
        ],
    }
    project.manifest_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    loaded = project.load_manifest()
    assert loaded.schema_version == 1
    assert loaded.shots[0].image_role is None
    assert loaded.shots[0].video.attempts[0].profile_id is None
    assert loaded.shots[0].video.attempts[0].has_audio is None


# ------------------------------------------------------------------ forward compatibility


def test_saving_legacy_manifest_omits_all_unset_profile_fields(project: Project) -> None:
    raw = (ROOT / "examples" / "manifest.example.json").read_text(encoding="utf-8")
    manifest = Manifest.model_validate_json(raw)

    dumped = manifest.model_dump(mode="json")
    for shot_dict in dumped["shots"]:
        for key in _SHOT_PROFILE_KEYS:
            assert key not in shot_dict, f"Unexpected default Shot key {key!r} serialized"
        for asset_key in ("still", "video"):
            for attempt_dict in shot_dict[asset_key]["attempts"]:
                for key in _ATTEMPT_PROFILE_KEYS:
                    assert key not in attempt_dict, (
                        f"Unexpected default Attempt key {key!r} serialized"
                    )

    project.save_manifest(manifest)
    persisted = json.loads(project.manifest_path.read_text(encoding="utf-8"))
    for shot_dict in persisted["shots"]:
        for key in _SHOT_PROFILE_KEYS:
            assert key not in shot_dict
        for asset_key in ("still", "video"):
            for attempt_dict in shot_dict[asset_key]["attempts"]:
                for key in _ATTEMPT_PROFILE_KEYS:
                    assert key not in attempt_dict


def test_partial_profile_fields_serialize_only_non_default_values() -> None:
    shot = _make_shot(
        image_role=ImageRole.SCENE_STILL,
        requires_audio_input=True,
        video=AssetState(
            attempts=[
                _make_attempt(profile_id="ltx_lipsync", has_audio=False),
            ]
        ),
    )
    dumped = shot.model_dump(mode="json")
    assert dumped["image_role"] == "scene_still"
    assert dumped["requires_audio_input"] is True
    for omitted in set(_SHOT_PROFILE_KEYS) - {"image_role", "requires_audio_input"}:
        assert omitted not in dumped

    attempt_dump = dumped["video"]["attempts"][0]
    assert attempt_dump["profile_id"] == "ltx_lipsync"
    # False is an explicit non-None observation and must survive serialization.
    assert attempt_dump["has_audio"] is False
    for omitted in set(_ATTEMPT_PROFILE_KEYS) - {"profile_id", "has_audio"}:
        assert omitted not in attempt_dump


# ------------------------------------------------------------------ round-trip persistence


@pytest.mark.parametrize("role", list(ImageRole))
def test_image_role_round_trips(role: ImageRole) -> None:
    shot = _make_shot(image_role=role)
    restored = Shot.model_validate_json(shot.model_dump_json())
    assert restored.image_role is role


@pytest.mark.parametrize("role", list(VideoRole))
def test_video_role_round_trips(role: VideoRole) -> None:
    shot = _make_shot(video_role=role)
    restored = Shot.model_validate_json(shot.model_dump_json())
    assert restored.video_role is role


@pytest.mark.parametrize(
    ("raw_mode", "expected"),
    [
        ("GRAY", PaletteMode.GRAY),
        ("  Blue ", PaletteMode.BLUE),
        ("WaRm", PaletteMode.WARM),
        ("memory", PaletteMode.MEMORY),
        (PaletteMode.BLUE, PaletteMode.BLUE),
    ],
)
def test_palette_mode_normalizes_and_round_trips(
    raw_mode: str | PaletteMode, expected: PaletteMode
) -> None:
    shot = _make_shot(palette_mode=raw_mode)
    assert shot.palette_mode is expected
    restored = Shot.model_validate_json(shot.model_dump_json())
    assert restored.palette_mode is expected


def test_populated_shot_and_attempt_fields_round_trip(project: Project) -> None:
    still_attempt = _make_attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        profile_id="qwen_edit_still",
        render_seconds=0.0,
    )
    video_attempt = _make_attempt(
        number=2,
        strategy=RetryStrategy.ESCALATE_PROFILE,
        profile_id="r2v_audiolock_lipsync",
        render_seconds=18.425,
        actual_fps=23.976,
        actual_duration_sec=0.0,
        has_audio=True,
        path="assets/videos/s001_a02.mp4",
    )
    shot = _make_shot(
        image_role=ImageRole.SHEET_EDIT,
        video_role=VideoRole.MULTI_REF_PERFORMANCE,
        palette_mode="GRAY",
        anchor_asset_ids=[
            "hero_sheet",
            "prop-01",
            "assets/reference/cape_front.png",
            "assets/plates/stage_v1.0.png",
        ],
        requires_audio_input=True,
        requires_multi_image_ref=True,
        requires_first_last_frame=True,
        requires_layout_sketch=True,
        image_profile_override="qwen_edit_still",
        video_profile_override="r2v_audiolock_lipsync",
        image_profile="qwen_edit_still",
        video_profile="r2v_audiolock_lipsync",
        post_recolor_mask="assets/masks/coat.png",
        post_recolor_hex=" #1a2B3c ",
        still=AssetState(attempts=[still_attempt], selected_attempt=1),
        video=AssetState(attempts=[video_attempt], selected_attempt=2),
    )
    manifest = Manifest(title="Profile Round-Trip", duration=3.0, fps=24, shots=[shot])

    project.save_manifest(manifest)
    reloaded = project.load_manifest()
    assert reloaded == manifest

    reloaded_shot = reloaded.shots[0]
    assert reloaded_shot.image_role is ImageRole.SHEET_EDIT
    assert reloaded_shot.video_role is VideoRole.MULTI_REF_PERFORMANCE
    assert reloaded_shot.palette_mode is PaletteMode.GRAY
    assert reloaded_shot.anchor_asset_ids == [
        "hero_sheet",
        "prop-01",
        "assets/reference/cape_front.png",
        "assets/plates/stage_v1.0.png",
    ]
    assert reloaded_shot.requires_audio_input is True
    assert reloaded_shot.requires_multi_image_ref is True
    assert reloaded_shot.requires_first_last_frame is True
    assert reloaded_shot.requires_layout_sketch is True
    assert reloaded_shot.image_profile_override == "qwen_edit_still"
    assert reloaded_shot.video_profile_override == "r2v_audiolock_lipsync"
    assert reloaded_shot.image_profile == "qwen_edit_still"
    assert reloaded_shot.video_profile == "r2v_audiolock_lipsync"
    assert reloaded_shot.post_recolor_mask == "assets/masks/coat.png"
    assert reloaded_shot.post_recolor_hex == "#1a2B3c"

    reloaded_still = reloaded_shot.asset(AssetKind.STILL).attempts[0]
    assert reloaded_still.profile_id == "qwen_edit_still"
    assert reloaded_still.render_seconds == 0.0
    assert reloaded_still.actual_fps is None

    reloaded_video = reloaded_shot.asset(AssetKind.VIDEO).attempts[0]
    assert reloaded_video.strategy is RetryStrategy.ESCALATE_PROFILE
    assert reloaded_video.profile_id == "r2v_audiolock_lipsync"
    assert reloaded_video.render_seconds == pytest.approx(18.425)
    assert reloaded_video.actual_fps == pytest.approx(23.976)
    assert reloaded_video.actual_duration_sec == 0.0
    assert reloaded_video.has_audio is True


# ------------------------------------------------------------------ invalid input rejections


@pytest.mark.parametrize(
    "bad_anchor",
    [
        "",
        "   ",
        ".",
        "..",
        "../escape.png",
        "assets/../secret.png",
        "assets/./ref.png",
        "assets\\ref.png",
        "a\\b",
        "/etc/passwd",
        "/assets/ref.png",
        "C:/ref.png",
        "foo:bar/baz.png",
        "hero\n",
        "hero\x00",
        "assets/a\t.png",
        "assets/a\x7f.png",
        "-flag",
        "hero@1",
        "assets/bad name.png",
        "assets/bad$char.png",
    ],
)
def test_anchor_asset_ids_rejects_traversal_and_unsafe_values(bad_anchor: str) -> None:
    with pytest.raises(ValidationError):
        _make_shot(anchor_asset_ids=[bad_anchor])


def test_anchor_asset_ids_rejects_non_string_element() -> None:
    with pytest.raises(ValidationError):
        Shot.model_validate(
            {
                "id": "s001",
                "index": 0,
                "start": 0.0,
                "end": 2.0,
                "type": "lipsync",
                "anchor_asset_ids": [123],
                "audio_slice": {
                    "path": "assets/audio_slices/s001.wav",
                    "start": 0.0,
                    "end": 2.0,
                    "head_handle": 0.0,
                },
                "num_frames": 49,
            }
        )


@pytest.mark.parametrize(
    "bad_hex",
    [
        "",
        "FF00AA",
        "#FFF",
        "#12345",
        "#1234567",
        "#GGGGGG",
        "#112233\n",
        "#112233\t",
        "#112233\x00",
        "#112233\x7f",
    ],
)
def test_post_recolor_hex_rejects_invalid_values(bad_hex: str) -> None:
    with pytest.raises(ValidationError):
        _make_shot(post_recolor_hex=bad_hex)


@pytest.mark.parametrize(
    "bad_mask",
    [
        "../mask.png",
        "assets/../mask.png",
        "/tmp/mask.png",
        "C:/mask.png",
        "assets/mask\n.png",
        "assets/mask\x00.png",
        "assets/mask\x7f.png",
    ],
)
def test_post_recolor_mask_rejects_traversal_and_control_chars(bad_mask: str) -> None:
    with pytest.raises(ValidationError):
        _make_shot(post_recolor_mask=bad_mask)


@pytest.mark.parametrize(
    "field",
    [
        "image_profile_override",
        "video_profile_override",
        "image_profile",
        "video_profile",
    ],
)
@pytest.mark.parametrize(
    "bad_id", ["", "../bad", "bad/id", "-leading", "has space", "bad\nid", "valid\n"]
)
def test_shot_profile_id_fields_reject_unsafe_ids(field: str, bad_id: str) -> None:
    with pytest.raises(ValidationError):
        _make_shot(**{field: bad_id})


@pytest.mark.parametrize(
    "bad_id", ["", "../bad", "bad/id", "-leading", "has space", "bad\nid", "valid\n"]
)
def test_attempt_profile_id_rejects_unsafe_ids(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        _make_attempt(profile_id=bad_id)


@pytest.mark.parametrize("bad_mode", ["", "neon", "red", 123])
def test_palette_mode_rejects_unknown_values(bad_mode: Any) -> None:
    with pytest.raises(ValidationError):
        _make_shot(palette_mode=bad_mode)


@pytest.mark.parametrize(
    "flag_field",
    [
        "requires_audio_input",
        "requires_multi_image_ref",
        "requires_first_last_frame",
        "requires_layout_sketch",
    ],
)
@pytest.mark.parametrize("bad_bool", [1, 0, "true", "false", None])
def test_shot_capability_flags_reject_non_bools(flag_field: str, bad_bool: Any) -> None:
    with pytest.raises(ValidationError):
        _make_shot(**{flag_field: bad_bool})


@pytest.mark.parametrize("bad_bool", [1, 0, "true", "false"])
def test_attempt_has_audio_rejects_non_bools(bad_bool: Any) -> None:
    with pytest.raises(ValidationError):
        _make_attempt(has_audio=bad_bool)


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("render_seconds", True),
        ("render_seconds", False),
        ("render_seconds", -0.001),
        ("render_seconds", float("nan")),
        ("render_seconds", float("inf")),
        ("render_seconds", float("-inf")),
        ("actual_fps", True),
        ("actual_fps", False),
        ("actual_fps", 0.0),
        ("actual_fps", -24.0),
        ("actual_fps", float("nan")),
        ("actual_fps", float("inf")),
        ("actual_fps", float("-inf")),
        ("actual_duration_sec", True),
        ("actual_duration_sec", False),
        ("actual_duration_sec", -0.1),
        ("actual_duration_sec", float("nan")),
        ("actual_duration_sec", float("inf")),
        ("actual_duration_sec", float("-inf")),
    ],
)
def test_attempt_telemetry_rejects_bools_nan_inf_and_out_of_range(
    field: str, bad_value: Any
) -> None:
    with pytest.raises(ValidationError):
        _make_attempt(**{field: bad_value})


def test_shot_and_attempt_still_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _make_shot(unknown_profile_field="nope")
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _make_attempt(unknown_telemetry_field=1.0)


# ------------------------------------------------------------------ schema parity


def test_manifest_schema_matches_committed_json() -> None:
    committed = json.loads((ROOT / "schemas" / "manifest.schema.json").read_text(encoding="utf-8"))
    generated = Manifest.model_json_schema()
    assert committed == generated

    shot_props = committed["$defs"]["Shot"]["properties"]
    for key in _SHOT_PROFILE_KEYS:
        assert key in shot_props

    attempt_props = committed["$defs"]["Attempt"]["properties"]
    for key in _ATTEMPT_PROFILE_KEYS:
        assert key in attempt_props
