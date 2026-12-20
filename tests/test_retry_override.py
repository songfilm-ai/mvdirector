# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Cut 3 tests: RetryOverride, structured RetryAction, driving_video_prompt, and AST kind gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.profiles import ProfileCapabilities
from mvdirector.config import ProjectConfig, RetryConfig
from mvdirector.generation import reference
from mvdirector.generation.runner import RunBudget, ShotRunner, load_templates
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    CameraMove,
    Character,
    CheckResult,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    PropDesign,
    QCReport,
    RawPromptOverride,
    RetryOverride,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning.compiled import get_active_compiled_attempt, render_compiled_attempt
from mvdirector.planning.prompts import compose_end_frame_prompt
from mvdirector.planning.resolver import (
    effective_retry_override,
    effective_shot_motion_action,
    resolve_shot_intent,
)
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryAction, RetryPolicy, is_conditioning_or_structural_failure
from mvdirector.review import policy as review_policy
from tests.conftest import FakeComfy
from tests.test_pipeline import ScriptedGate


def _make_manifest(
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    props: list[str] | None = None,
    camera_move: CameraMove = CameraMove.SLOW_PUSH_IN,
) -> tuple[Manifest, Shot]:
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=3.5,
        num_frames=85,
        section="Verse 1",
        type=shot_type,
        framing=framing,
        setting="Stone Courtyard",
        character="lead" if shot_type.shows_singer else None,
        characters=["lead"] if shot_type.shows_singer else [],
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        wardrobe="default" if shot_type.shows_singer else None,
        props=list(props or []),
        still_prompt="Performer stands beside a weathered stone arch at dusk.",
        motion_prompt="Performer glances across the courtyard as mist drifts past.",
        spec=ShotSpec(
            framing=framing,
            camera_move=camera_move,
            face_visibility=(
                FaceVisibilityMode.FRONTAL if shot_type.shows_singer else FaceVisibilityMode.NONE
            ),
            still_scene="Performer stands beside a weathered stone arch at dusk.",
            motion_action="Performer glances across the courtyard as mist drifts past.",
            prop_focus=list(props or []),
        ),
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=3.5, head_handle=0.0),
        still=AssetState(attempts_allowed=4),
        video=AssetState(attempts_allowed=4),
    )
    manifest = Manifest(
        title="Test Song",
        duration=12.0,
        fps=24,
        character=Character(
            name="Lead",
            appearance="Warm brown eyes, short dark curls.",
            wardrobe=[WardrobeState(id="default", description="Charcoal wool coat.")],
        ),
        visual_bible=VisualBible(
            style="35mm naturalistic cinema",
            palette="cool twilight blue and warm amber",
            settings=[
                SetDesign(
                    name="Stone Courtyard",
                    description="Cobblestone courtyard with wrought-iron archway.",
                    plate="assets/sets/courtyard_wide.png",
                    panels={
                        "wide": "assets/sets/courtyard_wide.png",
                        "reverse": "assets/sets/courtyard_reverse.png",
                    },
                    spot_path="assets/sets/courtyard_spot.png",
                )
            ],
            props=[
                PropDesign(
                    id="prop_lantern",
                    name="brass lantern",
                    description="Small tarnished brass lantern.",
                    plate="assets/props/lantern.png",
                ),
                PropDesign(
                    id="prop_satchel",
                    name="canvas satchel",
                    description="Worn olive canvas shoulder satchel.",
                    plate="assets/props/satchel.png",
                ),
            ],
        ),
        shots=[shot],
    )
    return manifest, shot


def _failed_qc(
    check_name: str,
    detail: str,
    *,
    fix_hint: str | None = None,
    metrics: dict[str, float] | None = None,
) -> QCReport:
    return QCReport(
        passed=False,
        score=0.35,
        checks=[
            CheckResult(
                name=check_name,
                status=CheckStatus.FAILED,
                score=0.35,
                hard=True,
                detail=detail,
                fix_hint=fix_hint,
                metrics=metrics or {},
            )
        ],
    )


# --------------------------------------------------------------------------- Model & merge tests


def test_retry_override_validation_merge_and_serialization() -> None:
    with pytest.raises(ValidationError):
        RetryOverride(unbind_props=["../escape"])
    with pytest.raises(ValidationError, match="drop_plate=True and plate_angle"):
        RetryOverride(drop_plate=True, plate_angle="reverse")

    # LLM JSON nulls on RetryAction reason / bool flags coerce cleanly without crashing.
    null_action = RetryAction.model_validate(
        {
            "drop_plate": True,
            "reason": None,
            "restart_still": None,
            "escalate_profile": None,
        }
    )
    assert null_action.drop_plate is True
    assert null_action.reason == ""
    assert null_action.restart_still is False
    assert null_action.escalate_profile is False

    base = RetryOverride(
        unbind_props=["prop_lantern", "PROP_LANTERN"],
        drop_plate=True,
        framing=Framing.MEDIUM_CLOSE,
    )
    assert base.unbind_props == ["prop_lantern"]
    assert not base.is_empty()

    # Sticky drop_plate survives a second patch that only unbinds another prop.
    merged = base.merge(RetryOverride(unbind_props=["prop_satchel"]))
    assert merged.unbind_props == ["prop_lantern", "prop_satchel"]
    assert merged.drop_plate is True
    assert merged.framing is Framing.MEDIUM_CLOSE

    # Explicit plate_angle replaces sticky drop_plate.
    replaced = merged.merge(RetryOverride(plate_angle="reverse"))
    assert replaced.drop_plate is False
    assert replaced.plate_angle == "reverse"

    # Empty or None overrides are omitted on serialization (rolling-deploy safety).
    empty_state = AssetState(retry_override=RetryOverride())
    assert "retry_override" not in empty_state.model_dump()
    _, shot = _make_manifest()
    assert "driving_video_prompt" not in shot.model_dump()


def test_shot_modality_validator_enforces_still_vs_video_override_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from mvdirector.models import validate_retry_override_for_kind

    _, shot = _make_manifest()

    # 1. Write-time validation strictly rejects disallowed modality fields.
    with pytest.raises(ValueError, match="still.retry_override"):
        validate_retry_override_for_kind(
            AssetKind.STILL, RetryOverride(camera_move=CameraMove.STATIC), shot_id=shot.id
        )
    for bad_ov in (
        RetryOverride(drop_plate=True),
        RetryOverride(plate_angle="reverse"),
        RetryOverride(framing=Framing.WIDE),
        RetryOverride(face_visibility=FaceVisibilityMode.PROFILE),
    ):
        with pytest.raises(ValueError, match="video.retry_override"):
            validate_retry_override_for_kind(AssetKind.VIDEO, bad_ov, shot_id=shot.id)

    # 2. Load-time validation warns and strips disallowed fields rather than bricking a manifest,
    # preserving valid co-located fields (like unbind_props) or clearing empty overrides to None.
    with caplog.at_level("WARNING", logger="mvdirector.models"):
        loaded_still = Shot.model_validate(
            {
                **shot.model_dump(),
                "still": {
                    **shot.still.model_dump(),
                    "retry_override": {
                        "camera_move": "static",
                        "unbind_props": ["prop_lantern"],
                    },
                },
            }
        )
    assert loaded_still.still.retry_override is not None
    assert loaded_still.still.retry_override.camera_move is None
    assert loaded_still.still.retry_override.unbind_props == ["prop_lantern"]
    assert "still.retry_override" in caplog.text

    for bad_field in (
        {"drop_plate": True},
        {"plate_angle": "reverse"},
        {"framing": "wide"},
        {"face_visibility": "profile"},
    ):
        caplog.clear()
        with caplog.at_level("WARNING", logger="mvdirector.models"):
            loaded_video = Shot.model_validate(
                {
                    **shot.model_dump(),
                    "video": {
                        **shot.video.model_dump(),
                        "retry_override": bad_field,
                    },
                }
            )
        assert loaded_video.video.retry_override is None
        assert "video.retry_override" in caplog.text

    # Valid video fields survive alongside stripped Frame-1 fields on load.
    loaded_mixed = Shot.model_validate(
        {
            **shot.model_dump(),
            "video": {
                **shot.video.model_dump(),
                "retry_override": {
                    "drop_plate": True,
                    "framing": "wide",
                    "unbind_props": ["prop_satchel"],
                    "camera_move": "static",
                },
            },
        }
    )
    assert loaded_mixed.video.retry_override is not None
    assert loaded_mixed.video.retry_override.drop_plate is False
    assert loaded_mixed.video.retry_override.framing is None
    assert loaded_mixed.video.retry_override.unbind_props == ["prop_satchel"]
    assert loaded_mixed.video.retry_override.camera_move is CameraMove.STATIC


def test_kind_precedence_and_end_frame_video_resolution() -> None:
    manifest, shot = _make_manifest(props=["prop_lantern", "prop_satchel"])
    shot.still.retry_override = RetryOverride(
        unbind_props=["prop_lantern"],
        drop_plate=True,
        framing=Framing.MEDIUM_CLOSE,
    )
    shot.video.retry_override = RetryOverride(
        unbind_props=["prop_satchel"],
        camera_move=CameraMove.STATIC,
    )
    shot.video.prompt_override = "Performer holds steady gaze while courtyard mist settles."

    # kind=None and kind=STILL inherit ONLY still.retry_override (never video overrides).
    from mvdirector.planning.compiled import shot_staging_without_manifest

    light_staging = shot_staging_without_manifest(shot)
    assert light_staging.framing is Framing.MEDIUM_CLOSE

    for kind in (None, AssetKind.STILL):
        eff = effective_retry_override(shot, kind=kind)
        assert eff is not None
        assert eff.unbind_props == ["prop_lantern"]
        assert eff.camera_move is None

        resolved = resolve_shot_intent(manifest, shot, kind=kind)
        assert resolved.drop_plate is True
        assert resolved.framing is Framing.MEDIUM_CLOSE
        assert resolved.camera_move is CameraMove.SLOW_PUSH_IN
        assert [p.id for p in resolved.props] == ["prop_satchel"]
        assert "mist settles" not in resolved.motion_action

    # kind=VIDEO layers video.retry_override + video.prompt_override on top of still base.
    resolved_video = resolve_shot_intent(manifest, shot, kind=AssetKind.VIDEO)
    assert resolved_video.drop_plate is True
    assert resolved_video.camera_move is CameraMove.STATIC
    assert resolved_video.unbind_props == ["prop_lantern", "prop_satchel"]
    assert resolved_video.props == []
    assert "mist settles" in resolved_video.motion_action

    # End-frame prompt resolves as VIDEO so unbound video props do not reappear in Frame N.
    end_prompt = compose_end_frame_prompt(manifest, shot)
    assert "canvas satchel" not in end_prompt.lower()
    assert "brass lantern" not in end_prompt.lower()


def test_driving_video_prompt_precedence_and_legacy_relight_backfill() -> None:
    manifest, shot = _make_manifest()
    long_relight = " ".join(["Relight the live performance with crisp amber rim illumination"] * 8)
    assert len(long_relight) > 350

    # Load-time backfill migrates legacy relit shots stored in video.prompt_override.
    legacy_payload = shot.model_dump()
    legacy_payload["driving_video"] = "assets/driving/s001.mp4"
    legacy_payload["video"]["prompt_override"] = long_relight
    legacy_payload["video"]["attempts"] = [
        {
            "number": 1,
            "strategy": "initial",
            "seed": 1,
            "prompt": long_relight,
            "params": {"relight_prompt": long_relight},
        }
    ]
    migrated = Shot.model_validate(legacy_payload)
    assert migrated.driving_video_prompt == long_relight
    assert migrated.video.prompt_override is None
    assert effective_shot_motion_action(migrated) == long_relight

    # Resolved motion action preserves driving_video_prompt without 280-char truncation.
    resolved = resolve_shot_intent(manifest, migrated, kind=AssetKind.VIDEO)
    assert len(resolved.motion_action) > 350
    assert "crisp amber rim illumination" in resolved.motion_action

    # video.prompt_override still takes precedence over driving_video_prompt when set.
    migrated.video.prompt_override = "Focused retry override on driving clip."
    resolved_override = resolve_shot_intent(manifest, migrated, kind=AssetKind.VIDEO)
    assert resolved_override.motion_action == "Focused retry override on driving clip."


def test_asset_reset_and_reviewer_rejection_override_rules() -> None:
    manifest, shot = _make_manifest(props=["prop_lantern"])
    shot.still.retry_override = RetryOverride(drop_plate=True)
    shot.still.prompt_override = "Stale retry still rewrite."
    shot.video.retry_override = RetryOverride(camera_move=CameraMove.STATIC)
    shot.video.prompt_override = "Stale retry video rewrite."

    # keep_override=True keeps retry_override while always clearing prompt_override.
    shot.still.reset(3, keep_override=True)
    assert shot.still.prompt_override is None
    assert shot.still.retry_override is not None and shot.still.retry_override.drop_plate is True

    # Default reset clears both prompt_override and retry_override.
    shot.video.reset(3)
    assert shot.video.prompt_override is None
    assert shot.video.retry_override is None

    # Reviewer rejection clears stale retry overrides on both assets.
    shot.still.status = AssetStatus.PASSED
    shot.still.retry_override = RetryOverride(drop_plate=True)
    shot.still.prompt_override = "Old rewrite"
    shot.video.status = AssetStatus.PASSED
    shot.video.retry_override = RetryOverride(camera_move=CameraMove.STATIC)
    shot.video.prompt_override = "Old video rewrite"
    review_policy.reject(manifest, shot.id, "try a cleaner take", AssetKind.STILL, ProjectConfig())
    assert shot.still.prompt_override is None
    assert shot.still.retry_override is None
    assert shot.video.prompt_override is None
    assert shot.video.retry_override is None


# --------------------------------------------------------------------------- Retry engine tests


@pytest.mark.parametrize(
    ("kind", "detail"),
    [
        (AssetKind.STILL, "Unwanted duplicate hero prop appears twice on the table."),
        (AssetKind.STILL, "Location plate geometry contradicts the action direction."),
        (
            AssetKind.VIDEO,
            "Camera pull-back morphed the architecture and revealed an extra figure.",
        ),
    ],
)
def test_conditioning_failures_preempt_repair_still_and_new_seed(
    kind: AssetKind, detail: str
) -> None:
    _, shot = _make_manifest(props=["prop_lantern"])
    qc = _failed_qc("vision_spec", detail)
    assert is_conditioning_or_structural_failure(qc, kind) is True

    state = shot.asset(kind)
    state.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=11,
            prompt="base",
            path="assets/stills/s001_01.png"
            if kind is AssetKind.STILL
            else "assets/videos/s001_01.mp4",
            qc=qc,
        )
    )
    policy = RetryPolicy(
        RetryConfig(
            in_place_repair=True,
            strategies=[RetryStrategy.NEW_SEED, RetryStrategy.REWRITE_PROMPT],
        ),
        project_seed=7,
        llm=None,
    )
    plan = policy.preview_plan(shot, kind, can_repair=True)
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT

    # Must not loop back into REWRITE_PROMPT immediately on the next attempt.
    state.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.REWRITE_PROMPT,
            seed=22,
            prompt="patched",
            path=state.attempts[0].path,
            qc=qc,
        )
    )
    next_plan = policy.preview_plan(shot, kind, can_repair=True)
    assert next_plan.strategy is not RetryStrategy.REWRITE_PROMPT


def test_prose_rejection_preserves_valid_retry_override_levers_and_screens_safety() -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        props=["prop_lantern"],
    )
    shot.video.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="base",
            qc=_failed_qc("vision_spec", "Unwanted prop persists and subject grins."),
        )
    )
    fake_llm = MagicMock()
    # Closed-mouth trespass prose on LIPSYNC must be dropped while valid unbind_props survives.
    fake_llm.complete_json.return_value = RetryAction(
        unbind_props=["prop_lantern"],
        camera_move=CameraMove.STATIC,
        motion_action="Keep lips closed and solemn while singing.",
    )
    policy = RetryPolicy(RetryConfig(), project_seed=5, llm=fake_llm)
    plan = policy.prepare(shot, AssetKind.VIDEO, manifest=manifest)
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT
    assert shot.video.prompt_override is None
    assert shot.video.retry_override is not None
    assert shot.video.retry_override.unbind_props == ["prop_lantern"]
    assert shot.video.retry_override.camera_move is CameraMove.STATIC
    assert "retry_override.unbind_props" in shot.field_edit_counts
    assert "retry_override.camera_move" in shot.field_edit_counts

    # Mixed-patch safety test: unsafe prose alongside a valid enum override is blocked,
    # while the safe enum override still survives.
    manifest2, shot2 = _make_manifest(framing=Framing.MEDIUM)
    shot2.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="base",
            qc=_failed_qc("vision_spec", "Location plate geometry mismatch."),
        )
    )
    fake_llm2 = MagicMock()
    fake_llm2.complete_json.return_value = RetryAction(
        drop_plate=True,
        still_scene="Forbidden unsafe_token scene staging.",
    )

    def _safety_checker(text: str) -> None:
        if "unsafe_token" in text.lower():
            raise RuntimeError("blocked by content safety policy")

    policy2 = RetryPolicy(RetryConfig(), project_seed=9, llm=fake_llm2)
    plan2 = policy2.prepare(
        shot2,
        AssetKind.STILL,
        manifest=manifest2,
        content_safety_checker=_safety_checker,
    )
    assert plan2.strategy is RetryStrategy.REWRITE_PROMPT
    assert shot2.still.prompt_override is None
    assert shot2.still.retry_override is not None and shot2.still.retry_override.drop_plate is True


def test_user_owned_raw_override_blocks_autonomous_retry_mutations() -> None:
    manifest, shot = _make_manifest(props=["prop_lantern"])
    shot.raw_override = RawPromptOverride(
        still="User authored still prompt verbatim.",
        motion="User authored motion prompt verbatim.",
        bypass_structured_render=True,
    )
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="User authored still prompt verbatim.",
            qc=_failed_qc("vision_spec", "Unwanted duplicate hero prop appears."),
        )
    )
    fake_llm = MagicMock()
    policy = RetryPolicy(RetryConfig(), project_seed=3, llm=fake_llm)
    plan = policy.prepare(shot, AssetKind.STILL, manifest=manifest)
    assert plan.strategy is RetryStrategy.NEW_SEED
    assert shot.still.prompt_override is None
    assert shot.still.retry_override is None
    fake_llm.complete_json.assert_not_called()


def test_capabilities_block_non_static_video_camera_move_override() -> None:
    manifest, shot = _make_manifest(camera_move=CameraMove.STATIC)
    shot.video.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="base",
            qc=_failed_qc("temporal", "Clip looks almost static."),
        )
    )
    fake_llm = MagicMock()
    fake_llm.complete_json.return_value = RetryAction(camera_move=CameraMove.ORBIT)
    policy = RetryPolicy(RetryConfig(), project_seed=12, llm=fake_llm)
    caps = ProfileCapabilities(modality="video", supports_camera_motion=False)
    plan = policy.prepare(shot, AssetKind.VIDEO, manifest=manifest, capabilities=caps)
    assert plan.strategy is RetryStrategy.NEW_SEED
    assert shot.video.retry_override is None


# --------------------------------------------------------------------------- Runner integration


def test_runner_honors_video_retry_override_plate_drop_and_restart_still(
    project: Project, tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    manifest, shot = _make_manifest(props=["prop_lantern"])
    manifest.shots[0].audio_slice.path = "assets/audio/s001.wav"
    audio_path = project.path("assets/audio/s001.wav")
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")

    for rel in (
        "assets/sets/courtyard_wide.png",
        "assets/sets/courtyard_reverse.png",
        "assets/sets/courtyard_spot.png",
        "assets/props/lantern.png",
    ):
        p = project.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(sample_png)

    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(sample_png)
    reference.lock_reference(project, manifest, sheet)

    observed_compiled_in_client: list[tuple[str, bool, list[str]]] = []
    base_comfy = FakeComfy(png=sample_png, mp4=sample_mp4)
    comfy = ComfyClient(
        project.config.comfy, transport=base_comfy.transport(), sleep=lambda _: None
    )
    orig_run = comfy.run

    def _spy_run(*args: Any, **kwargs: Any) -> Any:
        active = get_active_compiled_attempt()
        if active is not None:
            observed_compiled_in_client.append(
                (active.shot_id, active.drop_plate, list(active.unbind_props))
            )
        return orig_run(*args, **kwargs)

    comfy.run = _spy_run  # type: ignore[method-assign]
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])

    # 1. Verify _plate_for honors drop_plate and plate_angle overrides directly.
    plate_tpl = MagicMock()
    plate_tpl.accepts.side_effect = lambda name: name in ("set_image", "set_spot_image")
    plate_tpl.bindings.inputs = {
        "set_image": [MagicMock(node="10", field="image")],
        "set_spot_image": [MagicMock(node="11", field="image")],
    }
    gates = QualityGates(
        image=ScriptedGate([True, True]),  # type: ignore[arg-type]
        video=ScriptedGate([False, True]),  # type: ignore[arg-type]
        face_analyzer=None,
    )
    fake_llm = MagicMock()
    fake_llm.complete_json.return_value = RetryAction(
        unbind_props=["prop_lantern"],
        camera_move=CameraMove.STATIC,
        motion_action="Performer stands calm while twilight mist drifts softly.",
    )
    project.config.retry.strategies = [RetryStrategy.REWRITE_PROMPT]
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=fake_llm)
    runner = ShotRunner(project, manifest, comfy, gates, policy, templates, RunBudget(10))

    shot.still.retry_override = RetryOverride(plate_angle="reverse")
    plate_rev = runner._plate_for(shot, template=plate_tpl)
    assert plate_rev is not None and plate_rev.name == "courtyard_reverse.png"
    assert runner._spot_plate_for(shot, plate_tpl) is not None

    shot.still.retry_override = RetryOverride(drop_plate=True)
    assert runner._plate_for(shot, template=plate_tpl) is None
    assert runner._spot_plate_for(shot, plate_tpl) is None

    # 2. Run still + video: video attempt 1 fails -> RetryAction unbinds prop_lantern and sets
    #    camera_move=STATIC -> video attempt 2 prompt, end frame, and ContextVar reflect both!
    runner.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s001"])
    assert shot.still.status is AssetStatus.PASSED
    assert shot.video.status is AssetStatus.PASSED
    assert len(shot.video.attempts) == 2
    assert shot.video.retry_override is not None
    assert shot.video.retry_override.unbind_props == ["prop_lantern"]
    assert shot.video.retry_override.camera_move is CameraMove.STATIC
    assert "twilight mist drifts softly" in shot.video.attempts[1].prompt
    assert "brass lantern" not in compose_end_frame_prompt(manifest, shot).lower()
    assert ("s001", True, ["prop_lantern"]) in observed_compiled_in_client

    # 3. Verify restart_still=True handoff populates shot.still.director_note and preserves
    #    shot.still.retry_override while clearing shot.video.retry_override.
    manifest2, shot2 = _make_manifest(props=["prop_lantern"])
    manifest2.shots[0].audio_slice.path = "assets/audio/s001.wav"
    reference.lock_reference(project, manifest2, sheet)
    shot2.still.retry_override = RetryOverride(framing=Framing.MEDIUM_CLOSE)
    shot2.video.retry_override = RetryOverride(camera_move=CameraMove.STATIC)

    restart_llm = MagicMock()
    restart_llm.complete_json.side_effect = [
        RetryAction(restart_still=True, restart_note="Plate slope runs downhill; drop plate."),
        RetryAction(drop_plate=True),
    ]
    gates2 = QualityGates(
        image=ScriptedGate([True, True]),  # type: ignore[arg-type]
        video=ScriptedGate([False, True]),  # type: ignore[arg-type]
        face_analyzer=None,
    )
    project.config.retry.max_still_restarts = 1
    runner2 = ShotRunner(
        project,
        manifest2,
        ComfyClient(project.config.comfy, transport=base_comfy.transport(), sleep=lambda _: None),
        gates2,
        RetryPolicy(project.config.retry, project.config.seed, llm=restart_llm),
        templates,
        RunBudget(12),
    )
    runner2.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=["s001"])
    assert shot2.still_restarts == 1
    assert shot2.still.status is AssetStatus.PASSED
    assert shot2.video.status is AssetStatus.PASSED
    assert shot2.still.retry_override is not None
    assert shot2.still.retry_override.framing is Framing.MEDIUM_CLOSE
    assert shot2.still.retry_override.drop_plate is True
    assert shot2.video.retry_override is None


def test_check_prompt_writers_flags_missing_kind_kwarg_on_video_paths(tmp_path: Path) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "check_prompt_writers.py"
    spec = importlib.util.spec_from_file_location("check_prompt_writers", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    bad_runner = tmp_path / "src" / "mvdirector" / "generation" / "runner.py"
    bad_runner.parent.mkdir(parents=True)
    bad_runner.write_text(
        "def f(manifest, shot):\n    return resolve_shot_intent(manifest, shot)\n",
        encoding="utf-8",
    )
    bad_qc = tmp_path / "src" / "mvdirector" / "qc" / "video.py"
    bad_qc.parent.mkdir(parents=True)
    bad_qc.write_text(
        "def g(manifest, shot):\n    return compile_shot_for_qc(manifest, shot)\n",
        encoding="utf-8",
    )
    _, violations = mod.scan_tree(tmp_path, ["src/mvdirector"])
    assert len(violations) == 2
    assert all("must pass explicit 'kind=' keyword" in msg for _, _, msg in violations)

    # CompiledAttempt digest changes whenever drop_plate/plate_angle/unbind_props change.
    manifest, shot = _make_manifest(props=["prop_lantern"])
    c_base = render_compiled_attempt(
        manifest,
        shot,
        resolve_shot_intent(manifest, shot, kind=AssetKind.STILL),
        kind=AssetKind.STILL,
    )
    shot.still.retry_override = RetryOverride(drop_plate=True, unbind_props=["prop_lantern"])
    c_patched = render_compiled_attempt(
        manifest,
        shot,
        resolve_shot_intent(manifest, shot, kind=AssetKind.STILL),
        kind=AssetKind.STILL,
    )
    assert c_base.resolved_intent_digest != c_patched.resolved_intent_digest


def test_multi_piece_wardrobe_survives_tight_dialect_budgets_without_mid_phrase_clipping() -> None:
    """Multi-piece wardrobe + identity survives tight word/char budgets intact without slicing."""
    from mvdirector.comfy.profiles import PromptDialectSpec
    from mvdirector.models import CameraAnglePreset, MouthStateMode
    from mvdirector.planning.resolver import ResolveContext

    wardrobe_desc = (
        "crisp rolled-sleeve ivory dress shirt, narrow charcoal silk necktie, "
        "and worn brown leather suspenders over pleated wool trousers"
    )
    lead = Character(
        name="Elena",
        appearance="early-30s performer with dark curly hair and sharp amber eyes",
        invariants="dark curly hair, sharp amber eyes, thin silver lapel pin",
        wardrobe=[WardrobeState(id="vest_off", description=wardrobe_desc)],
    )
    vb = VisualBible(
        concept="A dimly lit rehearsal hall before curtain call.",
        style="35mm naturalistic cinema with crisp practical tungsten highlights",
        palette="warm tungsten amber, deep charcoal, muted ivory",
        lighting="warm overhead theater footlights and soft rim bounce",
        settings=[
            SetDesign(
                name="Rehearsal Hall",
                description=(
                    "Wide timber-floored rehearsal room with tall arched windows, stacked "
                    "wooden chairs, velvet stage curtains, and antique music stands."
                ),
            )
        ],
    )
    verbose_scene = (
        "Elena leans calmly against the scratched wooden rehearsal table beside tall arched "
        "windows while shafts of warm afternoon dust drift across the floorboards, holding "
        "her posture poised and focused as distant stage curtains sway gently behind her "
        "under flickering tungsten fixtures across the quiet empty hall"
    )
    shot = Shot(
        id="s040",
        index=0,
        start=0.0,
        end=4.0,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        setting="Rehearsal Hall",
        character="lead",
        characters=["lead"],
        wardrobe="vest_off",
        still_prompt=verbose_scene,
        motion_prompt=(
            "Elena turns her head slowly toward the tall window as warm dust drifts across "
            "the wooden rehearsal floor and tungsten overhead lights shimmer across her collar."
        ),
        spec=ShotSpec(
            framing=Framing.MEDIUM,
            camera_angle=CameraAnglePreset.EYE_LEVEL,
            camera_move=CameraMove.SLOW_PUSH_IN,
            face_visibility=FaceVisibilityMode.THREE_QUARTER,
            mouth_state=MouthStateMode.CLOSED,
            still_scene=verbose_scene,
            motion_action=(
                "Elena turns her head slowly toward the tall window as warm dust drifts across "
                "the wooden rehearsal floor and tungsten overhead lights shimmer across her collar."
            ),
        ),
        audio_slice=AudioSlice(path="assets/audio/s040.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
        still=AssetState(attempts_allowed=3),
        video=AssetState(attempts_allowed=3),
    )
    manifest = Manifest(
        title="Wardrobe Budget Survival",
        duration=10.0,
        fps=24,
        character=lead,
        characters={"lead": lead},
        visual_bible=vb,
        shots=[shot],
    )

    # 1. Tight cloud/edit still dialect budgets (115w / 950c and 125w / 1500c): full multi-piece
    # wardrobe survives completely unclipped (shirt, necktie, AND suspenders all present).
    for still_words, max_chars in ((115, 950), (125, 1500)):
        dialect = PromptDialectSpec(
            still_word_budget=still_words,
            motion_word_budget=45,
            max_prompt_chars=max_chars,
            identity_anchor_mode="minimal",
        )
        ctx = ResolveContext(dialect=dialect)
        resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL, context=ctx)
        compiled = render_compiled_attempt(
            manifest, shot, resolved, kind=AssetKind.STILL, dialect=dialect
        )
        assert len(compiled.generator_prompt) <= max_chars
        assert "rolled-sleeve ivory dress shirt" in compiled.generator_prompt
        assert "narrow charcoal silk necktie" in compiled.generator_prompt
        assert "worn brown leather suspenders" in compiled.generator_prompt
        assert not any("governed_over_budget" in entry for entry in compiled.budget_drops)

    # 2. Extreme squeeze (35 words): identity/wardrobe is NEVER sliced mid-phrase between
    # shirtsleeves and suspenders — it stays 100% whole or drops whole with a ClampRecord.
    extreme_dialect = PromptDialectSpec(
        still_word_budget=35,
        max_prompt_chars=300,
        identity_anchor_mode="minimal",
    )
    resolved_sq = resolve_shot_intent(
        manifest, shot, kind=AssetKind.STILL, context=ResolveContext(dialect=extreme_dialect)
    )
    compiled_sq = render_compiled_attempt(
        manifest, shot, resolved_sq, kind=AssetKind.STILL, dialect=extreme_dialect
    )
    has_shirt = "rolled-sleeve ivory dress shirt" in compiled_sq.generator_prompt
    has_suspenders = "worn brown leather suspenders" in compiled_sq.generator_prompt
    assert has_shirt == has_suspenders, (
        f"Wardrobe was clipped mid-phrase under extreme budget: {compiled_sq.generator_prompt!r}"
    )


def test_legacy_v1_backfill_syncs_shot_framing_and_respects_lipsync_floor() -> None:
    """Legacy spec=None load backfill keeps shot.framing synced and never widens LIPSYNC past MC."""
    from mvdirector.planning.compiled import compile_shot_for_qc
    from mvdirector.planning.prompt_lint import check_shot_invariants

    # 1. Legacy non-lipsync shot whose prose says "Wide shot" while stale framing says medium_close:
    # backfill reconciles spec.framing to WIDE AND syncs shot.framing so invariants stay clean.
    perf_raw = {
        "id": "s001",
        "index": 0,
        "start": 0.0,
        "end": 4.0,
        "type": "performance",
        "framing": "medium_close",
        "still_prompt": "Wide shot of a misty mountain road stretching beneath pale clouds.",
        "motion_prompt": "Mist drifts slowly across the mountain road.",
        "audio_slice": {
            "path": "assets/audio/s001.wav",
            "start": 0.0,
            "end": 4.0,
            "head_handle": 0.0,
        },
        "num_frames": 97,
        "still": {"attempts_allowed": 2},
        "video": {"attempts_allowed": 2},
    }
    # 2. Legacy LIPSYNC shot whose prose mentions "waist-up" while framing is medium_close:
    # backfill must NOT widen LIPSYNC past MEDIUM_CLOSE.
    lip_raw = {
        "id": "s002",
        "index": 1,
        "start": 4.0,
        "end": 8.0,
        "type": "lipsync",
        "framing": "medium_close",
        "lyrics": "Hold the line through the storm",
        "still_prompt": "Singer framed waist-up in a candlelit timber room facing the lens.",
        "motion_prompt": "Singer delivers the chorus directly to the camera.",
        "audio_slice": {
            "path": "assets/audio/s002.wav",
            "start": 4.0,
            "end": 8.0,
            "head_handle": 0.0,
        },
        "num_frames": 97,
        "still": {"attempts_allowed": 2},
        "video": {"attempts_allowed": 2},
    }
    # 2b. Legacy MEDIUM LIPSYNC shot whose prose mentions "wide shot" must stay MEDIUM
    # (never widened to WIDE on migration).
    lip_med_raw = {
        "id": "s003",
        "index": 2,
        "start": 8.0,
        "end": 12.0,
        "type": "lipsync",
        "framing": "medium",
        "lyrics": "Stand tall against the night",
        "still_prompt": "Wide shot of singer performing on a dimly lit brick alley stage.",
        "motion_prompt": "Singer delivers the bridge while stepping slightly forward.",
        "audio_slice": {
            "path": "assets/audio/s003.wav",
            "start": 8.0,
            "end": 12.0,
            "head_handle": 0.0,
        },
        "num_frames": 97,
        "still": {"attempts_allowed": 2},
        "video": {"attempts_allowed": 2},
    }
    manifest = Manifest.model_validate(
        {
            "title": "Legacy Backfill Sync",
            "duration": 12.0,
            "fps": 24,
            "shots": [perf_raw, lip_raw, lip_med_raw],
        }
    )
    s1, s2, s3 = manifest.shots
    assert s1.spec is not None and s1.spec.framing is Framing.WIDE
    assert s1.framing is Framing.WIDE
    assert s2.spec is not None and s2.spec.framing is Framing.MEDIUM_CLOSE
    assert s2.framing is Framing.MEDIUM_CLOSE
    assert s3.spec is not None and s3.spec.framing is Framing.MEDIUM
    assert s3.framing is Framing.MEDIUM

    for sh in (s1, s2, s3):
        ca = compile_shot_for_qc(manifest, sh, kind=AssetKind.STILL)
        err_rules = [
            i.rule
            for i in check_shot_invariants(
                manifest,
                sh,
                ca,
                lipsync_widest=(Framing.MEDIUM if sh.id == "s003" else Framing.MEDIUM_CLOSE),
            )
            if i.severity == "error"
        ]
        assert "invariant_framing_sync" not in err_rules
        assert "invariant_lipsync_framing_floor" not in err_rules

    # 3. Existing v2 HANDS_DETAIL shot carrying non-static camera_move clamps cleanly to STATIC
    # in resolve_shot_intent so check_shot_invariants passes without rejecting retries.
    from mvdirector.models import update_shot_spec

    hands_manifest, hands_shot = _make_manifest(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        camera_move=CameraMove.SLOW_PUSH_IN,
    )
    update_shot_spec(
        hands_shot,
        face_visibility=FaceVisibilityMode.HANDS_DETAIL,
        camera_move=CameraMove.SLOW_PUSH_IN,
    )
    hands_ca = compile_shot_for_qc(hands_manifest, hands_shot, kind=AssetKind.VIDEO)
    assert hands_ca.camera_move is CameraMove.STATIC
    assert any("camera_move" in c for c in hands_ca.clamps)
    hands_errs = [
        i.rule
        for i in check_shot_invariants(hands_manifest, hands_shot, hands_ca)
        if i.severity == "error"
    ]
    assert "invariant_hands_detail_camera" not in hands_errs
