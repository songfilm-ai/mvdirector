# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for SF-29 Items 1-3:
1. Solo close-up cast hygiene (declared manifest characters only), seated occluded-limb guard,
   and solo Vision QC parity.
2. Affirmative still prompt hygiene and typed DefectTag.POSE_MISMATCH pose-gravity escalation.
3. Structured BPM/energy/MotionFacts LIPSYNC freeze hygiene & grounded upper-body rhythm.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from mvdirector.comfy.profiles import (
    ProfileCapabilities,
    ProfileMetadata,
    ResolvedProfile,
)
from mvdirector.comfy.router import ProfileRouter
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.config import ProjectConfig, RetryConfig
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    CameraAnglePreset,
    Character,
    CheckResult,
    CheckStatus,
    ContinuityMode,
    DefectTag,
    FaceVisibilityMode,
    Framing,
    LyricLine,
    Manifest,
    MotionFacts,
    PropDesign,
    QCReport,
    RetryStrategy,
    SetDesign,
    SetWeather,
    Shot,
    ShotSpec,
    ShotType,
    TimeSpan,
    VisualBible,
    VocalDynamics,
    WardrobeState,
    shot_prose_fingerprint,
)
from mvdirector.planning import glitch_guard, planner, prompts
from mvdirector.planning.planner import ShotBatchReply, ShotCreative
from mvdirector.planning.renderer import (
    composited_surface_clause,
    render_motion_prompt,
    render_still_prompt,
    weather_clause_text,
)
from mvdirector.planning.resolver import resolve_shot_intent
from mvdirector.project import Project
from mvdirector.qc.vision import VisionJudge
from mvdirector.retry import (
    POSE_GRAVITY_REPAIR_INSTRUCTION,
    RetryAction,
    RetryPolicy,
    has_consecutive_pose_mismatch,
    has_pose_mismatch_failure,
)


def _make_manifest(
    shots: list[Shot],
    *,
    style: str = "35mm indie live-action drama",
    weather: SetWeather | None = SetWeather.DRY,
    multi_cast: bool = True,
) -> Manifest:
    chars: dict[str, Character] = {
        "lead": Character(
            name="Maya Park",
            appearance="Vocalist in tailored navy coat.",
            role_aliases=["the lead singer"],
            wardrobe=[WardrobeState(id="base", description="Tailored navy coat.")],
        )
    }
    if multi_cast:
        chars["co_lead"] = Character(
            name="Devon Park",
            appearance="Guitarist in rust corduroy jacket.",
            role_aliases=["the guitarist"],
            wardrobe=[WardrobeState(id="base", description="Rust corduroy jacket.")],
        )
        chars["keys"] = Character(
            name="Sora Lin",
            appearance="Keyboardist in cream knit sweater.",
            role_aliases=["the pianist"],
            wardrobe=[WardrobeState(id="base", description="Cream knit sweater.")],
        )
    return Manifest(
        title="SF-29 Generalization Study",
        duration=max((s.end for s in shots), default=8.0),
        fps=24,
        characters=chars,
        visual_bible=VisualBible(
            style=style,
            lighting="warm tungsten studio light",
            settings=[
                SetDesign(
                    name="Rehearsal Room",
                    description="Timber studio room with warm lamps.",
                    is_exterior=weather is not None,
                    weather=weather,
                )
            ],
            props=[
                PropDesign(id="vintage_mic", name="Vintage Microphone", description="Chrome mic")
            ],
        ),
        shots=shots,
    )


def _make_shot(
    shot_id: str = "s001",
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.CLOSE_UP,
    character: str = "lead",
    characters: list[str] | None = None,
    still_scene: str = "Maya Park sings directly into the warm studio light.",
    motion_action: str = "Maya Park sings with expressive eye focus.",
    camera_angle: CameraAnglePreset = CameraAnglePreset.EYE_LEVEL,
    face_visibility: FaceVisibilityMode = FaceVisibilityMode.FRONTAL,
    ots_shoulder: str = "",
    expected_extra_faces: bool | None = None,
    background_crowd_receding: bool = False,
    intensity: float = 0.65,
    vocal_dynamics: VocalDynamics | None = None,
    motion_facts: MotionFacts | None = None,
    approved_still: bool = False,
) -> Shot:
    char_list = list(characters) if characters is not None else [character]
    facts = motion_facts or MotionFacts(
        prose_hash=shot_prose_fingerprint(still_scene, motion_action),
    )
    if motion_facts is not None and not motion_facts.prose_hash:
        facts = motion_facts.model_copy(
            update={"prose_hash": shot_prose_fingerprint(still_scene, motion_action)}
        )
    spec = ShotSpec(
        framing=framing,
        camera_angle=camera_angle,
        face_visibility=face_visibility,
        still_scene=still_scene,
        motion_action=motion_action,
        expected_extra_faces=expected_extra_faces,
        background_crowd_receding=background_crowd_receding,
        motion_facts=facts,
    )
    still_state = AssetState(
        status=AssetStatus.PASSED if approved_still else AssetStatus.PENDING,
        selected_attempt=1 if approved_still else None,
        accepted_by_reviewer=approved_still,
    )
    return Shot(
        id=shot_id,
        index=0,
        start=0.0,
        end=4.0,
        type=shot_type,
        framing=framing,
        continuity=ContinuityMode.CUT,
        section="Verse 1",
        setting="Rehearsal Room",
        character=character,
        characters=char_list,
        singers=[character] if shot_type is ShotType.LIPSYNC else [],
        intensity=intensity,
        vocal_dynamics=vocal_dynamics,
        camera_angle=camera_angle.value,
        ots_shoulder=ots_shoulder,  # type: ignore[arg-type]
        still_prompt=still_scene,
        motion_prompt=motion_action,
        spec=spec,
        still=still_state,
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav", start=0.0, end=4.0, head_handle=0.0
        ),
        num_frames=97,
    )


def _pose_mismatch_qc() -> QCReport:
    return QCReport(
        passed=False,
        score=0.45,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.45,
                detail="Subject holds stiff neutral standing turnaround stance.",
                fix_hint="Stage dynamic mid-step lean with raised shoulders.",
                defect_tags=[DefectTag.POSE_MISMATCH],
                repair_scope="structural_regenerate",
            )
        ],
    )


# ---------------------------------------------------------------------------
# Item 1: Solo close-up cast hygiene, occluded-limb guard, and solo Vision QC
# ---------------------------------------------------------------------------


def test_solo_closeup_strips_leaked_uncast_manifest_characters_without_word_lists() -> None:
    """Uncast declared characters/aliases are stripped from solo close_up; shared surname safe."""
    leaked = _make_shot(
        "s001",
        framing=Framing.CLOSE_UP,
        characters=["lead"],
        still_scene=(
            "Maya Park sings with warm eye contact, while Devon watches from the doorway. "
            "Sora's blurred shoulder lingers near the corner. The guitarist leans in back."
        ),
    )
    manifest = _make_manifest([leaked], multi_cast=True)
    resolved = resolve_shot_intent(manifest, leaked, kind=AssetKind.STILL)
    assert "Maya Park sings with warm eye contact" in resolved.still_scene
    assert "Devon" not in resolved.still_scene
    assert "Sora" not in resolved.still_scene
    assert "guitarist" not in resolved.still_scene

    # Negative boundaries: multi-cast, medium framing, expected_extra_faces, and OTS are untouched.
    duet_cu = _make_shot(
        "s002",
        framing=Framing.CLOSE_UP,
        characters=["lead", "co_lead"],
        still_scene="Maya Park sings, while Devon listens nearby.",
    )
    assert (
        "Devon"
        in resolve_shot_intent(_make_manifest([duet_cu]), duet_cu, kind=AssetKind.STILL).still_scene
    )

    extra_ok = _make_shot(
        "s003",
        framing=Framing.CLOSE_UP,
        characters=["lead"],
        expected_extra_faces=True,
        still_scene="Maya Park sings forward, while Devon watches behind.",
    )
    assert (
        "Devon"
        in resolve_shot_intent(
            _make_manifest([extra_ok]), extra_ok, kind=AssetKind.STILL
        ).still_scene
    )

    ots_cu = _make_shot(
        "s004",
        framing=Framing.CLOSE_UP,
        characters=["lead"],
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ots_shoulder="left",
        still_scene="Maya Park sings forward, Devon's shoulder in the corner.",
    )
    assert (
        "Devon"
        in resolve_shot_intent(_make_manifest([ots_cu]), ots_cu, kind=AssetKind.STILL).still_scene
    )

    # Single clause mentioning both active and uncast never empties still_scene.
    single_clause = _make_shot(
        "s005",
        framing=Framing.CLOSE_UP,
        characters=["lead"],
        still_scene="Maya Park glances past Devon in soft tungsten light.",
    )
    assert resolve_shot_intent(
        _make_manifest([single_clause]), single_clause, kind=AssetKind.STILL
    ).still_scene

    # Shared first names and multi-word active role-alias lead tokens must not shield uncast names.
    shared_first_shot = _make_shot(
        "s006",
        framing=Framing.CLOSE_UP,
        characters=["lead"],
        still_scene=(
            "Maya Lin sings warmly into the condenser mic. "
            "Maya Park plays lead guitar by a young oak desk."
        ),
    )
    shared_manifest = _make_manifest([shared_first_shot], multi_cast=False)
    shared_manifest.characters["lead"] = Character(
        name="Maya Lin",
        appearance="Vocalist in tailored navy coat.",
        role_aliases=["the lead singer", "young woman"],
        wardrobe=[WardrobeState(id="base", description="Tailored navy coat.")],
    )
    shared_manifest.characters["co_lead"] = Character(
        name="Maya Park",
        appearance="Guitarist in rust jacket.",
        role_aliases=["the guitarist"],
        wardrobe=[WardrobeState(id="base", description="Rust jacket.")],
    )
    shared_resolved = resolve_shot_intent(shared_manifest, shared_first_shot, kind=AssetKind.STILL)
    assert "Maya Lin" in shared_resolved.still_scene
    assert "Maya Park" not in shared_resolved.still_scene


def test_solo_vision_qc_parity_guard_and_negative_boundaries() -> None:
    """Solo shots emit Solo cast parity rejecting blurred heads/clones; crowds/OTS/BROLL exempt."""
    solo = _make_shot("s001", characters=["lead"], approved_still=True)
    manifest = _make_manifest([solo], multi_cast=False)

    still_spec = VisionJudge.specification(solo, manifest, kind=AssetKind.STILL)
    assert "Solo cast parity: ONLY 1 performer (Maya Park)" in still_spec
    assert "blurred foreground head" in still_spec
    assert "subject_count" in still_spec

    # Approved-Frame-1 solo video emits temporal delta parity instead of static Frame-1 check.
    vid_spec = VisionJudge.specification(solo, manifest, kind=AssetKind.VIDEO)
    assert "Temporal solo parity (frames 2 -> N only):" in vid_spec
    assert "Solo cast parity:" not in vid_spec

    # Negative boundaries: expected_extra_faces, receding crowd, OTS, crowd prose, hands, BROLL.
    for exempt_shot in (
        _make_shot("e1", characters=["lead"], expected_extra_faces=True),
        _make_shot("e2", characters=["lead"], background_crowd_receding=True),
        _make_shot(
            "e3",
            characters=["lead"],
            camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
            ots_shoulder="left",
        ),
        _make_shot(
            "e4", characters=["lead"], still_scene="Maya Park sings before a cheering crowd."
        ),
        _make_shot(
            "e5",
            shot_type=ShotType.PERFORMANCE,
            characters=["lead"],
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
        ),
        _make_shot("e6", shot_type=ShotType.BROLL, characters=[]),
    ):
        spec_txt = VisionJudge.specification(
            exempt_shot, _make_manifest([exempt_shot], multi_cast=False), kind=AssetKind.STILL
        )
        assert "Solo cast parity:" not in spec_txt, exempt_shot.id


# ---------------------------------------------------------------------------
# Item 2: Affirmative still prompt hygiene & typed POSE_MISMATCH escalation
# ---------------------------------------------------------------------------


def test_upstream_still_templates_use_affirmative_wording_without_negative_noun_leaks() -> None:
    """Upstream still templates and rewrite prompts avoid 'no <object>' negative-noun leaks."""
    duet = _make_shot(
        "s001",
        framing=Framing.MEDIUM,
        characters=["lead", "co_lead"],
        still_scene="Maya Park and Devon Park trade guitars under studio lamps.",
    )
    manifest = _make_manifest([duet], weather=SetWeather.DRY)
    resolved = resolve_shot_intent(manifest, duet, kind=AssetKind.STILL)
    still_prompt = render_still_prompt(resolved)
    assert "sole figures in frame" in still_prompt
    assert "no duplicates/extras" not in still_prompt
    assert "no extras" not in still_prompt
    assert "dry weather with crisp dry surfaces" in weather_clause_text(
        SetWeather.DRY, shows_people=True
    )
    assert "no rain" not in weather_clause_text(SetWeather.DRY, shows_people=True)

    for surface in ("screen", "mirror", "sign"):
        for vid in (False, True):
            clause = composited_surface_clause(surface, video=vid)  # type: ignore[arg-type]
            assert "no text" not in clause.lower()
            assert "no painted" not in clause.lower()
            assert "no letters" not in clause.lower()

    prop_text = prompts.prop_prompt(manifest, "vintage_mic")
    assert "no hands" not in prop_text.lower()
    assert "no people" not in prop_text.lower()
    assert "Isolated standalone object" in prop_text

    # Planner & rewrite system prompts stay affirmative and under 600 words.
    assert len(prompts.BIBLE_SYSTEM.split()) < 600
    assert len(prompts.SHOTS_SYSTEM.split()) < 600
    assert "chair backrest" in prompts.SHOTS_SYSTEM.lower()
    assert "affirmatively" in prompts.SHOTS_SYSTEM.lower()
    assert "AFFIRMATIVE" in prompts.REWRITE_SYSTEM
    assert "POSE_MISMATCH" in prompts.REWRITE_SYSTEM
    assert "AFFIRMATIVE" in prompts.REWRITE_CLEAN_SLATE_SYSTEM


def test_pose_gravity_escalation_driven_strictly_by_typed_defect_tag() -> None:
    """Consecutive DefectTag.POSE_MISMATCH escalates cleanly (profile -> repair -> rewrite)."""
    shot = _make_shot("s001", framing=Framing.MEDIUM)
    pose_qc = _pose_mismatch_qc()

    # Prose-only 'stiff cutout pose' WITHOUT DefectTag.POSE_MISMATCH must NOT trigger!
    prose_only_qc = QCReport(
        passed=False,
        score=0.45,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.45,
                detail="Stiff neutral cutout standing pose from turnaround sheet.",
                defect_tags=[],
            )
        ],
    )
    assert has_pose_mismatch_failure(prose_only_qc) is False
    assert has_pose_mismatch_failure(pose_qc) is True

    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=7, llm=None)

    # 1. Single POSE_MISMATCH: NOT consecutive -> can_repair_still stays False, rewrites prompt.
    shot.still.attempts = [
        Attempt(
            number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p1", path="a1.png", qc=pose_qc
        )
    ]
    assert has_consecutive_pose_mismatch(shot.still) is False
    assert policy.can_repair_still(shot.still) is False
    plan1 = policy.preview_plan(shot, AssetKind.STILL, can_repair=True, available_escalation=None)
    assert plan1.strategy is RetryStrategy.REWRITE_PROMPT

    # 2. Two consecutive POSE_MISMATCH with alternate profile available -> ESCALATE_PROFILE!
    shot.still.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.REWRITE_PROMPT,
            seed=2,
            prompt="p2",
            path="a2.png",
            qc=pose_qc,
        )
    )
    assert has_consecutive_pose_mismatch(shot.still) is True
    plan_esc = policy.preview_plan(
        shot, AssetKind.STILL, can_repair=True, available_escalation="still_alt"
    )
    assert plan_esc.strategy is RetryStrategy.ESCALATE_PROFILE
    assert plan_esc.target_profile_id == "still_alt"

    # 3. Two consecutive POSE_MISMATCH with NO alternate profile -> REPAIR_STILL pose restage!
    plan_rep = policy.preview_plan(
        shot, AssetKind.STILL, can_repair=True, available_escalation=None
    )
    assert plan_rep.strategy is RetryStrategy.REPAIR_STILL
    assert plan_rep.repair_instruction == POSE_GRAVITY_REPAIR_INSTRUCTION

    # 3b. After pose-gravity REPAIR_STILL fails and REWRITE_PROMPT also fails, do NOT oscillate
    # back into REPAIR_STILL a second time in the same cycle (progress cleanly to NEW_SEED).
    shot.still.attempts.append(
        Attempt(
            number=3,
            strategy=RetryStrategy.REPAIR_STILL,
            seed=3,
            prompt="p3",
            path="a3.png",
            qc=pose_qc,
        )
    )
    plan_after_rep = policy.preview_plan(
        shot, AssetKind.STILL, can_repair=True, available_escalation=None
    )
    assert plan_after_rep.strategy is RetryStrategy.REWRITE_PROMPT
    assert plan_after_rep.structural_simplify is True
    shot.still.attempts.append(
        Attempt(
            number=4,
            strategy=RetryStrategy.REWRITE_PROMPT,
            seed=4,
            prompt="p4",
            path="a4.png",
            qc=pose_qc,
        )
    )
    plan_after_rew = policy.preview_plan(
        shot, AssetKind.STILL, can_repair=True, available_escalation=None
    )
    assert plan_after_rew.strategy is RetryStrategy.NEW_SEED

    # 4. If can_repair=False (or in_place_repair=False) -> structural REWRITE_PROMPT!
    shot.still.attempts = shot.still.attempts[:2]
    plan_rew = policy.preview_plan(
        shot, AssetKind.STILL, can_repair=False, available_escalation=None
    )
    assert plan_rew.strategy is RetryStrategy.REWRITE_PROMPT
    assert plan_rew.structural_simplify is True

    # 5. Negative boundary: 2 consecutive FRAMING failures do NOT trigger pose-gravity escalation.
    framing_qc = QCReport(
        passed=False,
        score=0.45,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.45,
                defect_tags=[DefectTag.FRAMING],
                repair_scope="structural_regenerate",
            )
        ],
    )
    shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p1",
            path="a1.png",
            qc=framing_qc,
        ),
        Attempt(
            number=2,
            strategy=RetryStrategy.REWRITE_PROMPT,
            seed=2,
            prompt="p2",
            path="a2.png",
            qc=framing_qc,
        ),
    ]
    assert has_consecutive_pose_mismatch(shot.still) is False
    plan_non_pose = policy.preview_plan(
        shot, AssetKind.STILL, can_repair=True, available_escalation=None
    )
    assert plan_non_pose.strategy is not RetryStrategy.REPAIR_STILL


def test_runner_available_escalation_finds_alt_image_profile_on_pose_streak() -> None:
    """ShotRunner._available_escalation surfaces alternate ref-capable profile on pose streak."""
    shot = _make_shot("s001", framing=Framing.MEDIUM)
    pose_qc = _pose_mismatch_qc()
    shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p1",
            path="a1.png",
            profile_id="still_primary",
            qc=pose_qc,
        ),
        Attempt(
            number=2,
            strategy=RetryStrategy.REWRITE_PROMPT,
            seed=2,
            prompt="p2",
            path="a2.png",
            profile_id="still_primary",
            qc=pose_qc,
        ),
    ]
    manifest = _make_manifest([shot], multi_cast=False)

    def _mk_prof(pid: str, *, accepts_ref: bool = True) -> ResolvedProfile:
        inputs = {"reference_image": [{"node": "1", "field": "image"}]} if accepts_ref else {}
        tpl = WorkflowTemplate(
            pid,
            WorkflowBindings(workflow=f"{pid}.json", inputs=inputs),
            {"1": {"inputs": {}}},
        )
        meta = ProfileMetadata(
            capabilities=ProfileCapabilities(modality="image"),
        )
        return ResolvedProfile(profile_id=pid, template=tpl, metadata=meta)

    primary = _mk_prof("still_primary", accepts_ref=True)
    draft_img = _mk_prof("draft_still", accepts_ref=True)
    t2i_no_ref = _mk_prof("t2i_only", accepts_ref=False)
    alt_ref = _mk_prof("still_alt_model", accepts_ref=True)
    router = ProfileRouter(
        profiles={
            "still_primary": primary,
            "draft_still": draft_img,
            "t2i_only": t2i_no_ref,
            "still_alt_model": alt_ref,
        },
    )
    runner = ShotRunner(
        project=Project(root=MagicMock(), config=ProjectConfig()),
        manifest=manifest,
        comfy=MagicMock(),
        gates=MagicMock(),
        policy=RetryPolicy(RetryConfig(), project_seed=1, llm=None),
        templates={},
        budget=RunBudget(limit=10),
    )
    runner._router = router
    # Skips visited primary, draft_still, and ref-less t2i_only -> selects still_alt_model!
    assert runner._available_escalation(shot, AssetKind.STILL, primary) == "still_alt_model"

    # Multi-character still skips single-ref alternate profile without reference_image_2!
    duet_shot = _make_shot("s002", framing=Framing.MEDIUM, characters=["lead", "co_lead"])
    duet_shot.still.attempts = list(shot.still.attempts)
    duet_manifest = _make_manifest([duet_shot], multi_cast=True)
    runner_duet = ShotRunner(
        project=Project(root=MagicMock(), config=ProjectConfig()),
        manifest=duet_manifest,
        comfy=MagicMock(),
        gates=MagicMock(),
        policy=RetryPolicy(RetryConfig(), project_seed=1, llm=None),
        templates={},
        budget=RunBudget(limit=10),
    )
    runner_duet._router = router
    assert runner_duet._available_escalation(duet_shot, AssetKind.STILL, primary) is None


# ---------------------------------------------------------------------------
# Item 3: Structured BPM/energy/MotionFacts LIPSYNC freeze hygiene & rhythm
# ---------------------------------------------------------------------------


def test_vocal_dynamics_tempo_and_renderer_rhythm_clause_across_upbeat_vs_ballad() -> None:
    """Upbeat/frozen-facts LIPSYNC shots get grounded rhythm; intimate ballads stay calm."""
    with pytest.raises(ValueError):
        VocalDynamics(tempo_bpm=True)  # type: ignore[arg-type]
    assert "tempo_bpm" not in VocalDynamics().model_dump()
    assert VocalDynamics(tempo_bpm=122.0).model_dump()["tempo_bpm"] == pytest.approx(122.0)

    # 1. Upbeat rhythmic track (122 BPM, moderate/high energy) -> open-eyed grounded rhythm cue!
    upbeat_shot = _make_shot(
        "s001",
        intensity=0.72,
        vocal_dynamics=VocalDynamics(
            delivery_regime="normal",
            effort_tier="moderate",
            intensity=0.72,
            tempo_bpm=122.0,
        ),
    )
    m_upbeat = _make_manifest([upbeat_shot], style="Neon synth-pop live-action", multi_cast=False)
    upbeat_motion = render_motion_prompt(
        resolve_shot_intent(m_upbeat, upbeat_shot, kind=AssetKind.VIDEO)
    )
    assert "Eyes open and engaged with grounded, beat-locked upper-body rhythm" in upbeat_motion

    # 2. Normal singing shot with MotionFacts(head_moves=False, travel='none') -> living poise!
    frozen_facts_shot = _make_shot(
        "s002",
        intensity=0.50,
        vocal_dynamics=VocalDynamics(
            delivery_regime="normal", effort_tier="moderate", intensity=0.50
        ),
        motion_facts=MotionFacts(prose_hash="", head_moves=False, travel="none"),
    )
    m_frozen = _make_manifest([frozen_facts_shot], style="3D stylized musical", multi_cast=False)
    frozen_motion = render_motion_prompt(
        resolve_shot_intent(m_frozen, frozen_facts_shot, kind=AssetKind.VIDEO)
    )
    assert "Eyes open with natural breath phrasing and living upper-body poise" in frozen_motion

    # 3. Negative boundary: intimate whisper ballad does NOT get upbeat rhythm bounce!
    ballad_shot = _make_shot(
        "s003",
        intensity=0.22,
        vocal_dynamics=VocalDynamics(
            delivery_regime="whisper",
            effort_tier="intimate",
            intensity=0.22,
            tempo_bpm=68.0,
        ),
        motion_facts=MotionFacts(prose_hash="", head_moves=False, travel="none"),
    )
    m_ballad = _make_manifest([ballad_shot], style="Intimate acoustic ballad", multi_cast=False)
    ballad_motion = render_motion_prompt(
        resolve_shot_intent(m_ballad, ballad_shot, kind=AssetKind.VIDEO)
    )
    assert "beat-locked upper-body rhythm" not in ballad_motion
    assert "living upper-body poise" not in ballad_motion

    # 4. Negative boundary: non-singing PERFORMANCE shot does NOT get vocal rhythm cue.
    perf_shot = _make_shot(
        "s004",
        shot_type=ShotType.PERFORMANCE,
        intensity=0.85,
        vocal_dynamics=VocalDynamics(intensity=0.85, tempo_bpm=130.0),
    )
    perf_motion = render_motion_prompt(
        resolve_shot_intent(
            _make_manifest([perf_shot], multi_cast=False), perf_shot, kind=AssetKind.VIDEO
        )
    )
    assert "beat-locked upper-body rhythm" not in perf_motion


def test_planner_persists_tempo_bpm_and_steers_upbeat_batches_and_retries() -> None:
    """Planner persists tempo_bpm onto VocalDynamics, steers upbeat batches, and guides retries."""
    captured_batches: list[str] = []

    class _BatchStub:
        def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any, **kw):
            del system, kw
            if schema is ShotBatchReply:
                captured_batches.append(
                    "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
                )
                return ShotBatchReply(
                    shots=[
                        ShotCreative(
                            id="s001",
                            type=ShotType.LIPSYNC,
                            framing=Framing.MEDIUM_CLOSE,
                            setting="Rehearsal Room",
                            character="lead",
                            characters=["lead"],
                            still_scene="Maya Park faces the camera in warm studio light.",
                            motion_action="Maya Park nods gently on the beat while singing.",
                        )
                    ]
                )
            return schema.model_validate({})

    upbeat_analysis = Analysis(
        duration=4.0,
        tempo_bpm=126.0,
        beats=[round(i * (60.0 / 126.0), 3) for i in range(9)],
        bars=[0.0, 1.905],
        bar_intensity=[0.78, 0.82],
        vocal_windows=[TimeSpan(start=0.0, end=4.0)],
        lyric_lines=[LyricLine(text="Rhythmic chorus hook", start=0.0, end=4.0, section="Chorus")],
    )
    manifest = _make_manifest([], multi_cast=False)
    cfg = ProjectConfig()
    cfg.planning.max_lipsync_share = None
    cfg.video.min_clip_seconds = 3.0
    cfg.video.max_clip_seconds = 4.0

    result = planner.direct_manifest_shots(
        manifest,
        cfg,
        upbeat_analysis,
        "[Chorus]\nRhythmic chorus hook\n",
        "Upbeat driving indie dance",
        _BatchStub(),  # type: ignore[arg-type]
    )
    assert captured_batches
    assert "UPBEAT / RHYTHMIC LIP-SYNC GUIDANCE" in captured_batches[0]
    assert result.shots[0].vocal_dynamics is not None
    assert result.shots[0].vocal_dynamics.tempo_bpm == pytest.approx(126.0)

    # RetryPolicy injects POSE_MISMATCH dynamic-pose invariant & upbeat LIPSYNC rhythm invariant.
    captured_retry_prompts: list[str] = []

    class _RetryLLMStub:
        def complete_json(self, system: str, content: list[dict[str, Any]], schema: Any, **kw):
            del system, kw
            captured_retry_prompts.append(
                "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
            )
            return RetryAction(reason="test")

    retry_policy = RetryPolicy(RetryConfig(), project_seed=3, llm=_RetryLLMStub())  # type: ignore[arg-type]

    still_shot = _make_shot("s001", framing=Framing.MEDIUM)
    still_shot.still.attempts = [
        Attempt(
            number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p", qc=_pose_mismatch_qc()
        )
    ]
    retry_policy._propose_retry_action(still_shot, AssetKind.STILL, still_shot.still)
    assert any(
        "POSE_MISMATCH recovery:" in p and "affirmative" in p for p in captured_retry_prompts
    )

    captured_retry_prompts.clear()
    vid_shot = _make_shot(
        "s002",
        intensity=0.75,
        vocal_dynamics=VocalDynamics(delivery_regime="normal", intensity=0.75, tempo_bpm=124.0),
    )
    vid_shot.video.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            qc=QCReport(
                passed=False,
                score=0.45,
                checks=[
                    CheckResult(
                        name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.45
                    )
                ],
            ),
        )
    ]
    retry_policy._propose_retry_action(vid_shot, AssetKind.VIDEO, vid_shot.video)
    assert any("Upbeat/rhythmic LIPSYNC shot:" in p for p in captured_retry_prompts)

    # Glitch guard rhythmic-gesture rewrite no longer emits 'composed stillness'.
    gg_shot = _make_shot(
        "s003",
        framing=Framing.CLOSE_UP,
        motion_facts=MotionFacts(prose_hash="", rhythmic_gesture=True),
    )
    findings = glitch_guard.lint_shot_intent(
        _make_manifest([gg_shot], multi_cast=False),
        gg_shot,
    )
    gesture_findings = [f for f in findings if f.rule_id == "tight_vocal_rhythmic_gesture"]
    assert gesture_findings
    assert "composed stillness" not in gesture_findings[0].rewrite_guidance.lower()
    assert "grounded, open-eyed upper-body rhythm" in gesture_findings[0].rewrite_guidance.lower()


def test_solo_closeup_strip_ignores_lowercase_words_that_match_uncast_names() -> None:
    """Names that are also ordinary words only strip when the prose spells them as a name."""
    shot = _make_shot(
        "s001",
        framing=Framing.CLOSE_UP,
        characters=["lead"],
        still_scene=(
            "Maya Park tilts her chin, eyes that will not look away, rose petals drifting past. "
            "Will watches from the doorway. Rose waits beside the amp."
        ),
    )
    manifest = _make_manifest([shot], multi_cast=True)
    manifest.characters["will"] = Character(name="Will Harper", appearance="Drummer in denim.")
    manifest.characters["rose"] = Character(name="Rose", appearance="Bassist in a velvet coat.")
    still = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL).still_scene
    assert "eyes that will not look away" in still
    assert "rose petals drifting past" in still
    assert "Will watches" not in still
    assert "Rose waits" not in still
    # Role aliases stay case-insensitive descriptors.
    aliased = _make_shot(
        "s002",
        framing=Framing.CLOSE_UP,
        characters=["lead"],
        still_scene="Maya Park sings, The Guitarist tuning in the corner.",
    )
    assert "Guitarist" not in (
        resolve_shot_intent(_make_manifest([aliased]), aliased, kind=AssetKind.STILL).still_scene
    )
