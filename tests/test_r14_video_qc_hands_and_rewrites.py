# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for hands-only framing lock, lip-sync rewrite guards,
section-wide cutaway prop deduplication, somber expression register, and Frame-1 video QC."""

from __future__ import annotations

from unittest.mock import MagicMock

from mvdirector.config import RetryConfig
from mvdirector.models import (
    AssetKind,
    AssetState,
    Attempt,
    AudioSlice,
    CameraMove,
    Character,
    CheckResult,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MouthStateMode,
    PropDesign,
    QCReport,
    RetryStrategy,
    SectionBeat,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    SongInterpretation,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.planning.planner import apply_rule_based_cutaway
from mvdirector.planning.renderer import render_motion_prompt
from mvdirector.planning.resolver import resolve_shot_intent
from mvdirector.qc import vision
from mvdirector.retry import RetryAction, RetryPolicy


def _make_manifest(
    shots: list[Shot],
    *,
    tone: str = "Resolute, weighted, urgent, dignified",
    section_emotion: str = "defiance",
    props: list[PropDesign] | None = None,
) -> Manifest:
    return Manifest(
        title="Test Song",
        duration=120.0,
        fps=24,
        character=Character(
            name="The Singer",
            appearance="Lean performer with short hair and round eyeglasses.",
            invariants="Clean-shaven, thin round glasses, and a silver ring on the right hand.",
        ),
        visual_bible=VisualBible(
            style="Grounded 16mm live-action film.",
            interpretation=SongInterpretation(
                meaning="Resilience under pressure.",
                tone=tone,
                music_feel="Mid-tempo rhythmic groove",
                section_beats=[
                    SectionBeat(
                        section="Verse 2",
                        emotion=section_emotion,
                        visual_beat="Quiet focus in an atmospheric location.",
                    )
                ],
            ),
            settings=[
                SetDesign(
                    name="Rainy Pier",
                    sections=["Verse 2"],
                    description="Empty timber pier stretching into dark coastal mist.",
                    set_dressing=["weathered timber pilings", "coiled mooring ropes"],
                )
            ],
            props=props
            or [
                PropDesign(
                    id="journal",
                    name="Leather Journal",
                    description="A small plain brown leather journal with unmarked pages.",
                    sections=["Verse 2"],
                ),
                PropDesign(
                    id="compass",
                    name="Brass Compass",
                    description="An antique brass pocket compass on a short chain.",
                    sections=["Verse 2"],
                ),
            ],
        ),
        shots=shots,
    )


def _make_shot(
    shot_id: str,
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    section: str = "Verse 2",
    framing: Framing = Framing.CLOSE_UP,
    still_prompt: str = "",
    motion_prompt: str = "",
    props: list[str] | None = None,
    spec: ShotSpec | None = None,
    lock_mouth: bool = False,
) -> Shot:
    return Shot(
        id=shot_id,
        index=1,
        start=0.0,
        end=4.0,
        audio_slice=AudioSlice(path="assets/audio/s.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
        type=shot_type,
        section=section,
        framing=framing,
        setting="Rainy Pier",
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        props=props or [],
        spec=spec,
        lock_mouth=lock_mouth,
    )


# ---------------------------------------------------------------------------
# 1. Hands-only inserts lock camera, omit closed-mouth clause & facial invariants
# ---------------------------------------------------------------------------


def test_hands_detail_insert_locks_camera_and_strips_face_triggers() -> None:
    shot = _make_shot(
        "s010",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt=(
            "The Singer's hand, silver ring glinting, sets two worn wooden mallets "
            "onto the wet planks."
        ),
        motion_prompt=(
            "Fingers release the mallets and withdraw, leaving them resting on the timber."
        ),
        lock_mouth=True,
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            camera_move=CameraMove.SLOW_PULL_BACK,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
        ),
    )
    manifest = _make_manifest([shot])
    resolved = resolve_shot_intent(manifest, shot)

    assert resolved.face_visibility is FaceVisibilityMode.HANDS_DETAIL
    assert resolved.camera_move is CameraMove.STATIC
    assert resolved.mouth_state is MouthStateMode.NONE

    motion_text = render_motion_prompt(resolved)
    low = motion_text.lower()
    assert "pull-back" not in low
    assert "mouth remains closed" not in low
    assert "clean-shaven" not in low
    assert "glasses" not in low
    assert "tightly locked on the hands" in low


def test_hands_detail_inferred_from_possessive_lead_without_spec() -> None:
    shot = _make_shot(
        "s011",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="Her calloused fingers gently close the brass locket on the wooden desk.",
        motion_prompt="Slow steady pull-back as fingers release the clasp.",
        lock_mouth=True,
    )
    manifest = _make_manifest([shot])
    resolved = resolve_shot_intent(manifest, shot)

    assert resolved.face_visibility is FaceVisibilityMode.HANDS_DETAIL
    assert resolved.camera_move is CameraMove.STATIC
    assert resolved.mouth_state is MouthStateMode.NONE


def test_rear_view_performance_suppresses_closed_mouth_and_frontal_invariants() -> None:
    shot = _make_shot(
        "s012",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="Seen from behind, The Singer walks away down the empty pier toward the fog.",
        motion_prompt="Walks steadily forward away from camera.",
        lock_mouth=True,
    )
    manifest = _make_manifest([shot])
    resolved = resolve_shot_intent(manifest, shot)
    assert resolved.face_visibility is FaceVisibilityMode.REAR
    assert resolved.mouth_state is MouthStateMode.NONE
    motion_text = render_motion_prompt(resolved).lower()
    assert "mouth remains closed" not in motion_text
    assert "clean-shaven" not in motion_text
    assert "glasses" not in motion_text


# ---------------------------------------------------------------------------
# 2. B-roll focal-prop framing retention
# ---------------------------------------------------------------------------


def test_broll_motion_prompt_retains_focal_props_inside_frame() -> None:
    shot = _make_shot(
        "s015",
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        still_prompt="A brass compass rests on wet timber planks under coastal fog.",
        motion_prompt="Mist drifts slowly across the pier while the compass lies still.",
        props=["compass"],
        spec=ShotSpec(framing=Framing.MEDIUM, camera_move=CameraMove.SLOW_PULL_BACK),
    )
    manifest = _make_manifest([shot])
    resolved = resolve_shot_intent(manifest, shot)
    rendered = render_motion_prompt(resolved)
    assert "Keep the Brass Compass clearly visible inside the frame throughout." in rendered


# ---------------------------------------------------------------------------
# 3. LIPSYNC closed-mouth directive stripping & rewrite invariants
# ---------------------------------------------------------------------------


def test_strip_closed_mouth_directives_for_lipsync_preserves_unsmiling_tone() -> None:
    raw = (
        "His expression stays serious, resolute and dignified, jaw set, "
        "lips closed or only lightly parted as he speaks, no smile, no wide-open mouth."
    )
    cleaned = prompts.strip_closed_mouth_directives_for_lipsync(raw)
    low = cleaned.lower()
    assert "lips closed" not in low
    assert "lightly parted" not in low
    assert "no wide-open mouth" not in low
    assert "serious, resolute and dignified" in low
    assert "jaw set" in low
    assert "no smile" in low


def test_strip_closed_mouth_directives_handles_leading_keep_clause() -> None:
    cleaned = prompts.strip_closed_mouth_directives_for_lipsync(
        "Keep lips closed, eyes steady on the lens."
    )
    assert cleaned == "Eyes steady on the lens."


def test_lipsync_smile_rewrite_injects_invariant_and_strips_closed_mouth() -> None:
    shot = _make_shot(
        "s006",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="The Singer faces the lens in the dim harbor alley.",
        motion_prompt="Nods on the beat while singing to the lens.",
    )
    failed_qc = QCReport(
        score=0.65,
        passed=False,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                score=0.42,
                hard=True,
                detail="Toothy smile in frames 3-4 contradicts the resolute emotional tone.",
                fix_hint="Maintain a serious, unsmiling expression.",
            )
        ],
    )
    state = AssetState(
        attempts=[
            Attempt(
                number=1,
                seed=100,
                prompt=shot.motion_prompt,
                strategy=RetryStrategy.INITIAL,
                qc=failed_qc,
            )
        ]
    )
    shot.video = state
    fake_llm = MagicMock()
    fake_llm.complete_json.return_value = RetryAction(
        motion_action=("Serious expression, jaw set, lips closed as he sings, no smile.")
    )
    policy = RetryPolicy(RetryConfig(), project_seed=42, llm=fake_llm)
    plan = policy.prepare(shot, AssetKind.VIDEO)

    sent_request = fake_llm.complete_json.call_args.kwargs["content"][0]["text"]
    assert "never write 'lips closed'" in sent_request.lower()
    # Closed-mouth trespass prose is rejected outright so it can never enter LIPSYNC overrides.
    assert shot.video.prompt_override is None
    assert plan.strategy is RetryStrategy.NEW_SEED

    # Valid serious vocal prose without closed-mouth trespass is accepted cleanly.
    fake_llm.complete_json.return_value = RetryAction(
        motion_action="Serious unsmiling vocal expression with firm brow and steady singing."
    )
    plan_ok = policy.prepare(shot, AssetKind.VIDEO)
    assert plan_ok.strategy is RetryStrategy.REWRITE_PROMPT
    assert shot.video.prompt_override is not None
    assert "lips closed" not in shot.video.prompt_override.lower()
    assert "serious unsmiling" in shot.video.prompt_override.lower()


def test_lipsync_resolver_sanitizes_overridden_closed_mouth_directives() -> None:
    shot = _make_shot(
        "s007",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="The Singer faces the lens.",
        motion_prompt="Sings intensely.",
    )
    shot.video.prompt_override = "Jaw set, keep mouth closed, no smile. Steady locked-off camera."
    manifest = _make_manifest([shot])
    resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.VIDEO)
    assert "mouth closed" not in resolved.motion_action.lower()
    assert "no smile" in resolved.motion_action.lower()


def test_hands_detail_rewrite_injects_locked_framing_invariant() -> None:
    shot = _make_shot(
        "s054",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="The Singer's hand sets two keys onto the stone step.",
        motion_prompt="Fingers release the keys and withdraw.",
    )
    failed_qc = QCReport(
        score=0.30,
        passed=False,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                score=0.15,
                hard=True,
                detail=(
                    "Frames 4-5 show a visible face and torso violating the hands-only close-up."
                ),
            )
        ],
    )
    state = AssetState(
        attempts=[
            Attempt(
                number=1,
                seed=100,
                prompt=shot.motion_prompt,
                strategy=RetryStrategy.INITIAL,
                qc=failed_qc,
            )
        ]
    )
    shot.video = state
    fake_llm = MagicMock()
    fake_llm.complete_json.return_value = RetryAction(
        camera_move=CameraMove.STATIC,
        motion_action="Fingers release the two keys onto the stone step and gently withdraw.",
    )
    policy = RetryPolicy(RetryConfig(), project_seed=42, llm=fake_llm)
    plan = policy.prepare(shot, AssetKind.VIDEO)
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT
    sent_request = fake_llm.complete_json.call_args.kwargs["content"][0]["text"]
    assert "never pull back, zoom out, or tilt up to reveal a face" in sent_request.lower()


# ---------------------------------------------------------------------------
# 4. Somber/resolute vocal mood expansion & upbeat opt-out
# ---------------------------------------------------------------------------


def test_somber_vocal_mood_covers_resolute_defiant_and_preserves_upbeat_opt_out() -> None:
    shot = _make_shot(
        "s049",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="The Singer faces the lens under heavy clouds.",
        motion_prompt="Delivers the chorus with fierce intensity.",
    )
    defiant_manifest = _make_manifest(
        [shot],
        tone="Resolute, weighted, urgent, dignified",
        section_emotion="triumphant defiance",
    )
    assert prompts.is_somber_vocal_mood(defiant_manifest, shot) is True

    upbeat_manifest = _make_manifest(
        [shot],
        tone="Joyful, celebratory, upbeat summer energy",
        section_emotion="euphoric celebration",
    )
    assert prompts.is_somber_vocal_mood(upbeat_manifest, shot) is False

    smiling_shot = _make_shot(
        "s050",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="The Singer smiles warmly into the lens.",
        motion_prompt="Sings with a warm smile.",
    )
    assert prompts.is_somber_vocal_mood(defiant_manifest, smiling_shot) is False


# ---------------------------------------------------------------------------
# 5. Section-wide cutaway prop deduplication
# ---------------------------------------------------------------------------


def test_cutaway_prop_dedup_falls_back_to_architectural_shot_when_section_props_exhausted() -> None:
    s_broll = _make_shot("s040", shot_type=ShotType.BROLL, props=["journal"])
    s_target = _make_shot(
        "s044",
        shot_type=ShotType.LIPSYNC,
        still_prompt="The Singer faces the lens.",
        motion_prompt="Sings steadily.",
    )
    manifest = _make_manifest(
        [s_broll, s_target],
        props=[
            PropDesign(
                id="journal",
                name="Leather Journal",
                description="Plain brown leather journal.",
                sections=["Verse 2"],
            )
        ],
    )
    apply_rule_based_cutaway(
        s_target,
        manifest.visual_bible,
        allow_bible_prop_lookup=True,
        avoid_prop_ids=["journal"],
    )
    assert s_target.props == []
    assert "leather journal" not in s_target.still_prompt.lower()
    assert (
        "timber pilings" in s_target.still_prompt.lower()
        or "rainy pier" in s_target.still_prompt.lower()
    )


# ---------------------------------------------------------------------------
# 6. Vision QC Frame-1 camera-angle & framing inheritance + still smile rubric
# ---------------------------------------------------------------------------


def test_vision_video_scope_exempts_frame1_camera_angle_and_allows_lipsync_articulation() -> None:
    assert "static camera angle, elevation, or horizon tilt" in vision._VIDEO_SCOPE_NOTE
    assert "static framing distance/scale/crop" in vision._VIDEO_SCOPE_NOTE
    assert "normal open-mouth singing/rapping articulation is expected" in vision._VIDEO_SCOPE_NOTE
    assert "static camera angle/elevation/horizon tilt" in vision._VIDEO_OBSERVER_NOTE
    assert "on both" in vision._SYSTEM and "opening stills and video frames" in vision._SYSTEM


# ---------------------------------------------------------------------------
# QA audit regressions (closed-mouth sentence removal / somber-mood false positives)
# ---------------------------------------------------------------------------


def test_strip_closed_mouth_directives_leaves_no_orphan_punctuation_or_conjunctions() -> None:
    strip = prompts.strip_closed_mouth_directives_for_lipsync
    assert strip("Keep her lips closed as she sings. Steady locked-off camera.") == (
        "Steady locked-off camera."
    )
    assert strip("Mouth stays closed. He raps the verse.") == "He raps the verse."
    assert strip("The shutter closed; mouth remains closed.") == "The shutter closed."
    assert strip("She sings with mouth shut and eyes steady, then turns.") == (
        "She sings with eyes steady, then turns."
    )
    assert strip("He raps hard and mouth shut.") == "He raps hard."
    # Non-mouth "closed" stays untouched.
    assert strip("Closed doors behind her; she sings softly.") == (
        "Closed doors behind her; she sings softly."
    )
    assert strip("He sings with eyes closed.") == "He sings with eyes closed."


def test_somber_mood_ignores_physical_gravity_and_weighted_objects() -> None:
    for text in (
        "gravity-defying leap",
        "zero gravity float",
        "anti-gravity boots",
        "weighted vest",
    ):
        assert not prompts._SOMBER_MOOD_RE.search(text), text
    for text in ("weighted, resolute", "a sense of gravity", "quiet gravitas", "tense"):
        assert prompts._SOMBER_MOOD_RE.search(text), text
