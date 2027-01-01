# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for SF-145 (mvdirector launch-scoped):
1. Deterministic safe listener-staging guard + structured pre-render warning on multi-person
   solo-singer LIPSYNC shots.
2. Hardened over-the-shoulder (OTS) anti-cloning prompt composition, 3+ person OTS restriction,
   and Vision QC anti-cloning guard.
"""

from __future__ import annotations

from typing import Any

import pytest

from mvdirector import api
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.config import PlanningConfig, ProjectConfig, VideoConfig
from mvdirector.generation.preflight import (
    ListenerBleedWarning,
    check_assets,
    check_solo_lipsync_listener_bleed_risk,
)
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetState,
    AssetStatus,
    AudioSlice,
    CameraAnglePreset,
    Character,
    ContinuityMode,
    FaceVisibilityMode,
    Framing,
    LyricLine,
    Manifest,
    MotionFacts,
    RawPromptOverride,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    TimeSpan,
    VisualBible,
    WardrobeState,
    has_safe_silent_listener_staging,
    shot_prose_fingerprint,
)
from mvdirector.planning import planner, prompt_lint, prompts
from mvdirector.planning.planner import ShotBatchReply, ShotCreative, validate_manifest_vocalists
from mvdirector.planning.telemetry import PromptQualityEvent
from mvdirector.qc.vision import (
    _BLIND_AUDITOR_SYSTEM,
    _BLIND_OBSERVER_SYSTEM,
    _FORENSIC_TELLS_RUBRIC,
    VisionJudge,
)


def _make_cast(size: int) -> dict[str, Character]:
    roster = [
        ("lead", "Sora", "Lead vocalist in tailored indigo trench coat."),
        ("co_lead", "Mateo", "Co-vocalist in warm ochre suede jacket."),
        ("synth", "Nadia", "Keyboardist in crisp ivory turtleneck."),
        ("bass", "Toby", "Bassist in dark olive utility overshirt."),
    ]
    return {
        cid: Character(
            name=name,
            appearance=app,
            wardrobe=[WardrobeState(id="base", description=app)],
        )
        for cid, name, app in roster[:size]
    }


def _make_manifest(
    shots: list[Shot],
    *,
    cast_size: int = 3,
    style: str = "35mm live-action concert film",
) -> Manifest:
    return Manifest(
        title="Ensemble Staging Study",
        duration=max((s.end for s in shots), default=8.0),
        fps=24,
        characters=_make_cast(cast_size),
        visual_bible=VisualBible(
            style=style,
            lighting="warm practical tungsten key light",
            settings=[SetDesign(name="Studio Loft", description="Brick loft with brass lamps.")],
        ),
        shots=shots,
    )


def _make_shot(
    shot_id: str = "s001",
    *,
    index: int = 0,
    start: float = 0.0,
    end: float = 4.0,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.MEDIUM_CLOSE,
    section: str = "Bridge: Sora",
    character: str = "lead",
    characters: list[str] | None = None,
    singers: list[str] | None = None,
    still_scene: str = "Sora stands beside Mateo facing the camera under warm lamps.",
    motion_action: str = "Sora sings calmly with steady eye contact.",
    camera_angle: CameraAnglePreset = CameraAnglePreset.EYE_LEVEL,
    ots_shoulder: str = "",
    lock_mouth: bool = False,
    user_locked_type: bool = False,
    raw_override: RawPromptOverride | None = None,
    approved_still: bool = False,
) -> Shot:
    char_list = list(characters) if characters is not None else [character]
    singer_list = (
        list(singers)
        if singers is not None
        else ([character] if shot_type is ShotType.LIPSYNC else [])
    )
    spec = ShotSpec(
        framing=framing,
        camera_angle=camera_angle,
        face_visibility=FaceVisibilityMode.FRONTAL
        if shot_type is ShotType.LIPSYNC
        else FaceVisibilityMode.THREE_QUARTER,
        still_scene=still_scene,
        motion_action=motion_action,
        motion_facts=MotionFacts(
            prose_hash=shot_prose_fingerprint(still_scene, motion_action),
        ),
    )
    still_state = AssetState(
        status=AssetStatus.PASSED if approved_still else AssetStatus.PENDING,
        selected_attempt=1 if approved_still else None,
        accepted_by_reviewer=approved_still,
    )
    return Shot(
        id=shot_id,
        index=index,
        start=start,
        end=end,
        type=shot_type,
        framing=framing,
        continuity=ContinuityMode.CUT,
        section=section,
        setting="Studio Loft",
        character=character,
        characters=char_list,
        singers=singer_list,
        camera_angle=camera_angle.value,
        ots_shoulder=ots_shoulder,  # type: ignore[arg-type]
        lock_mouth=lock_mouth,
        user_locked_type=user_locked_type,
        still_prompt=still_scene,
        motion_prompt=motion_action,
        spec=spec,
        raw_override=raw_override,
        still=still_state,
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav", start=start, end=end, head_handle=0.0
        ),
        num_frames=97,
    )


# ---------------------------------------------------------------------------
# 1. Deterministic safe listener-staging guard across ALL solo sections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("section", "style"),
    [
        ("Bridge: Sora", "35mm live-action indie film"),
        ("Chorus: Sora", "Stylized 3D CG theatrical animation"),
        ("Outro: Sora", "Hand-painted anime film"),
        ("Intro: Sora", "Anamorphic concert documentary"),
    ],
)
def test_validate_manifest_vocalists_steers_unsafe_solo_lipsync_listeners_outside_verses(
    section: str,
    style: str,
) -> None:
    """Any solo-vocalist multi-person LIPSYNC shot (not only verses) enforces safe staging."""
    s_unmentioned = _make_shot(
        "s001",
        section=section,
        characters=["lead", "co_lead"],
        still_scene="Sora stands under soft spotlights looking directly ahead.",
    )
    s_named = _make_shot(
        "s002",
        index=1,
        start=4.0,
        end=8.0,
        section=section,
        characters=["lead", "co_lead"],
        still_scene="Sora stands beside Mateo in the studio loft under warm lamps.",
    )
    manifest = _make_manifest([s_unmentioned, s_named], cast_size=2, style=style)

    notes = validate_manifest_vocalists(manifest)
    assert notes

    # Unmentioned co-star is clamped to single-performer framing.
    assert s_unmentioned.characters == ["lead"]
    assert s_unmentioned.singers == ["lead"]

    # Named silent listener is steered to safe side-profile staging with valid motion_facts hash.
    assert s_named.characters == ["lead", "co_lead"]
    assert s_named.singers == ["lead"]
    assert s_named.spec is not None
    assert has_safe_silent_listener_staging(s_named, silent_listener_count=1)
    assert "side profile" in s_named.spec.still_scene.lower()
    assert s_named.spec.motion_facts is not None
    assert s_named.spec.motion_facts.prose_hash == shot_prose_fingerprint(
        s_named.spec.still_scene, s_named.spec.motion_action
    )
    assert (
        prompt_lint.lint_shot_prompts(
            manifest,
            s_named,
            still_prompt=prompts.compose_still_prompt(manifest, s_named),
            motion_prompt=prompts.compose_motion_prompt(manifest, s_named),
        )
        == []
    )
    # Zero remaining bleed risk and strictly idempotent on second pass.
    assert check_solo_lipsync_listener_bleed_risk(manifest) == []
    assert validate_manifest_vocalists(manifest) == []


def test_direct_manifest_shots_emits_batch_solo_guard_on_bridge_and_plan_lint_event_on_locked() -> (
    None
):
    """Non-verse solo shots receive batch staging guidance; locked unsafe shots emit plan_lint."""
    captured_batches: list[str] = []
    events: list[PromptQualityEvent] = []

    class _BridgeLLM:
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
                            setting="Studio Loft",
                            character="lead",
                            characters=["lead", "co_lead"],
                            still_scene="Sora stands next to Mateo looking toward camera.",
                            motion_action="Sora delivers the bridge phrase cleanly.",
                        ),
                    ]
                )
            return schema.model_validate({})

    analysis = Analysis(
        duration=4.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(9)],
        bars=[0.0, 2.0],
        bar_intensity=[0.6, 0.7],
        vocal_windows=[TimeSpan(start=0.0, end=4.0)],
        lyric_lines=[LyricLine(text="Bridge phrase", start=0.0, end=4.0, section="Bridge: Sora")],
    )
    manifest = _make_manifest([], cast_size=2)
    cfg = ProjectConfig(
        planning=PlanningConfig(max_lipsync_share=None, vocals="multi"),
        video=VideoConfig(min_clip_seconds=3.0, max_clip_seconds=4.0),
    )
    result = planner.direct_manifest_shots(
        manifest,
        cfg,
        analysis,
        "[Bridge: Sora]\nBridge phrase\n",
        "Intimate acoustic loft performance",
        _BridgeLLM(),  # type: ignore[arg-type]
        prompt_event_sink=events.append,
    )
    assert captured_batches
    assert "solo vocal: prefer single-performer framing" in captured_batches[0]
    assert check_solo_lipsync_listener_bleed_risk(result) == []

    # Now lock an unsafe multi-person solo LIPSYNC shot directly and re-run _direct_shots:
    # post-plan lint reports a structured solo_lipsync_listener_bleed warning event.
    locked = _make_shot(
        "s001",
        section="Bridge: Sora",
        characters=["lead", "co_lead"],
        singers=["lead"],
        user_locked_type=True,
    )
    m_locked = _make_manifest([locked], cast_size=2)
    events.clear()
    planner._direct_shots(
        m_locked,
        cfg,
        llm=_BridgeLLM(),  # type: ignore[arg-type]
        analysis=analysis,
        solo_vocals=False,
        prompt_event_sink=events.append,
    )
    assert any(
        e.rule_or_check == "solo_lipsync_listener_bleed" and e.shot_id == "s001" for e in events
    )


# ---------------------------------------------------------------------------
# 2. Structured pre-render warning & negative boundaries (no false positives)
# ---------------------------------------------------------------------------


def test_preflight_listener_bleed_warning_catches_user_switched_performance_to_lipsync(
    project: Any,
) -> None:
    """User switching a multi-person PERFORMANCE shot to LIPSYNC triggers structured warning."""
    # Start as multi-person PERFORMANCE (singers=[]), then user manually switches type -> LIPSYNC.
    switched = _make_shot(
        "s001",
        shot_type=ShotType.PERFORMANCE,
        section="Chorus",
        character="lead",
        characters=["lead", "co_lead", "synth"],
        singers=[],
        still_scene="Sora, Mateo, and Nadia stand side by side facing forward.",
    )
    switched.type = ShotType.LIPSYNC  # user manual toggle (singers still [])

    manifest = _make_manifest([switched], cast_size=4)
    warnings = check_solo_lipsync_listener_bleed_risk(manifest)
    assert len(warnings) == 1
    w = warnings[0]
    assert isinstance(w, ListenerBleedWarning)
    assert w.shot_id == "s001"
    assert w.active_singer == "lead"
    assert w.silent_listeners == ("co_lead", "synth")
    assert w.framing == "medium_close"
    assert w.section == "Chorus"
    assert "Mateo, Nadia" in w.message
    assert w.fix_guidance
    as_dict = w.to_dict()
    assert as_dict["shot_id"] == "s001"
    assert as_dict["silent_listeners"] == ["co_lead", "synth"]

    # Exported via api module as well.
    assert api.check_solo_lipsync_listener_bleed_risk(manifest) == warnings
    assert api.ListenerBleedWarning is ListenerBleedWarning

    # Integrated into check_assets preflight warnings (non-blocking) and respects shot_ids.
    dummy_tpl = WorkflowTemplate(
        "lipsync",
        WorkflowBindings(workflow="w.json", inputs={"image": [{"node": "1", "field": "image"}]}),
        {"1": {"inputs": {"image": ""}}},
    )
    res_all = check_assets(project, manifest, {"lipsync": dummy_tpl}, kinds=[AssetKind.VIDEO])
    assert any("s001" in msg and "lip-sync bleed" in msg for msg in res_all.warnings)
    res_other = check_assets(
        project, manifest, {"lipsync": dummy_tpl}, shot_ids=["s999"], kinds=[AssetKind.VIDEO]
    )
    assert not any("lip-sync bleed" in msg for msg in res_other.warnings)


def test_preflight_listener_bleed_has_zero_false_positives_on_safe_or_non_solo_shots() -> None:
    """Safe listener staging, ensembles, solo shots, and PERFORMANCE never false-positive."""
    shots = [
        # 1. 2-person OTS shoulder staging (safe for 1 silent listener).
        _make_shot(
            "s001",
            characters=["lead", "co_lead"],
            singers=["lead"],
            camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
            ots_shoulder="left",
        ),
        # 2. 2-person back-turned / side-profile staging in prose.
        _make_shot(
            "s002",
            index=1,
            characters=["lead", "co_lead"],
            singers=["lead"],
            still_scene="Sora sings to camera while Mateo stands turned away in soft profile.",
        ),
        # 3. 3-person shot where silent listeners are blurred out of focus in the background.
        _make_shot(
            "s003",
            index=2,
            characters=["lead", "co_lead", "synth"],
            singers=["lead"],
            still_scene="Sora sings forward with Mateo and Nadia blurred in the background.",
        ),
        # 4. Raw override with turned-away listener.
        _make_shot(
            "s004",
            index=3,
            characters=["lead", "co_lead"],
            singers=["lead"],
            still_scene="Frontal stale prose",
            raw_override=RawPromptOverride(
                still="Sora faces camera while Mateo stands with back turned in foreground.",
                bypass_structured_render=True,
            ),
        ),
        # 5. Multi-singer ensemble (len(singers) >= 2).
        _make_shot(
            "s005",
            index=4,
            characters=["lead", "co_lead", "synth"],
            singers=["lead", "co_lead", "synth"],
            still_scene="Sora, Mateo, and Nadia sing together toward camera.",
        ),
        # 6. Solo shot inside a 4-piece band (len(visible_characters) == 1).
        _make_shot(
            "s006",
            index=5,
            characters=["lead"],
            singers=["lead"],
        ),
        # 7. PERFORMANCE shot with multiple frontal bandmates.
        _make_shot(
            "s007",
            index=6,
            shot_type=ShotType.PERFORMANCE,
            characters=["lead", "co_lead", "synth", "bass"],
            singers=[],
        ),
        # 8. Mouth-locked LIPSYNC shot.
        _make_shot(
            "s008",
            index=7,
            characters=["lead", "co_lead"],
            singers=["lead"],
            lock_mouth=True,
        ),
    ]
    manifest = _make_manifest(shots, cast_size=4)
    assert check_solo_lipsync_listener_bleed_risk(manifest) == []

    # Solo-cast manifest (1 character total) also returns zero warnings.
    solo_manifest = _make_manifest(
        [_make_shot("s009", characters=["lead"], singers=["lead"])], cast_size=1
    )
    assert check_solo_lipsync_listener_bleed_risk(solo_manifest) == []

    # Contrast: 3-person solo LIPSYNC with OTS alone (including OTS phrasing in still_scene,
    # with NO side-profile/background staging for the 2nd listener) MUST still flag risk because
    # OTS only hides 1 foreground shoulder!
    crowded_ots = _make_shot(
        "s010",
        characters=["lead", "co_lead", "synth"],
        singers=["lead"],
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ots_shoulder="left",
        still_scene="Over-the-shoulder past Mateo toward Sora and Nadia facing forward.",
    )
    assert not has_safe_silent_listener_staging(crowded_ots, silent_listener_count=2)
    m_crowded = _make_manifest([crowded_ots], cast_size=3)
    flagged = check_solo_lipsync_listener_bleed_risk(m_crowded)
    assert len(flagged) == 1 and flagged[0].shot_id == "s010"

    # Legacy shot.still.prompt_override with safe listener staging is respected cleanly.
    override_safe = _make_shot(
        "s011",
        characters=["lead", "co_lead"],
        singers=["lead"],
        still_scene="Sora and Mateo face the camera side by side.",
    )
    override_safe.still.prompt_override = "Sora sings forward while Mateo is in soft profile."
    assert has_safe_silent_listener_staging(override_safe, silent_listener_count=1)
    assert (
        check_solo_lipsync_listener_bleed_risk(_make_manifest([override_safe], cast_size=2)) == []
    )


# ---------------------------------------------------------------------------
# 3. Hardened OTS anti-cloning prompt composition & 3+ person OTS guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "style",
    [
        "35mm live-action drama",
        "Stylized 3D CG animated film",
        "Cel-shaded anime illustration",
    ],
)
def test_ots_still_prompt_anchors_foreground_shoulder_without_cloning_or_lint_issues(
    style: str,
) -> None:
    """2-person and 1-person OTS prompts emit affirmative anti-cloning staging clauses."""
    # 2-person OTS shot: foreground shoulder anchored to listener Mateo, midground to Sora.
    ots_duet = _make_shot(
        "s001",
        characters=["lead", "co_lead"],
        singers=["lead"],
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ots_shoulder="left",
        still_scene="Sora sings softly under amber lamps across the rehearsal room.",
    )
    manifest_duet = _make_manifest([ots_duet], cast_size=2, style=style)
    duet_prompt = prompts.compose_still_prompt(manifest_duet, ots_duet)
    assert "Over-the-shoulder staging (2 distinct people total):" in duet_prompt
    assert "back of Mateo's head and shoulder at the foreground left edge" in duet_prompt
    assert "toward Sora in the midground" in duet_prompt
    assert "each named person appears exactly once" in duet_prompt
    assert (
        prompt_lint.lint_shot_prompts(
            manifest_duet,
            ots_duet,
            still_prompt=duet_prompt,
            motion_prompt=prompts.compose_motion_prompt(manifest_duet, ots_duet),
        )
        == []
    )

    # 2-person OTS shot where the silent listener appears first in shot.characters still anchors
    # the foreground shoulder to the silent listener (never turning the active singer away).
    ots_reordered = _make_shot(
        "s001b",
        character="co_lead",
        characters=["co_lead", "lead"],
        singers=["lead"],
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ots_shoulder="left",
        still_scene="Sora sings softly under amber lamps across the rehearsal room.",
    )
    manifest_reordered = _make_manifest([ots_reordered], cast_size=2, style=style)
    reordered_prompt = prompts.compose_still_prompt(manifest_reordered, ots_reordered)
    assert "back of Mateo's head and shoulder at the foreground left edge" in reordered_prompt
    assert "toward Sora in the midground" in reordered_prompt
    reordered_spec = VisionJudge.specification(
        ots_reordered, manifest_reordered, kind=AssetKind.STILL
    )
    assert "foreground OTS shoulder belongs solely to Mateo" in reordered_spec
    assert "toward Sora in the midground" in reordered_spec

    # 1-person OTS shot: foreground shoulder anchored to anonymous distinct silhouette.
    ots_solo = _make_shot(
        "s002",
        characters=["lead"],
        singers=["lead"],
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ots_shoulder="right",
        still_scene="Sora looks across the sunlit corridor singing quietly.",
    )
    manifest_solo = _make_manifest([ots_solo], cast_size=1, style=style)
    solo_prompt = prompts.compose_still_prompt(manifest_solo, ots_solo)
    assert "anonymous dark out-of-focus shoulder at the foreground right edge" in solo_prompt
    assert "sole named subject" in solo_prompt

    # Non-OTS shot emits no over-the-shoulder staging clause.
    normal = _make_shot("s003", characters=["lead"], singers=["lead"])
    normal_prompt = prompts.compose_still_prompt(_make_manifest([normal], cast_size=1), normal)
    assert "Over-the-shoulder staging" not in normal_prompt


def test_crowded_three_plus_person_ots_guard_clears_ots_and_respects_user_locks() -> None:
    """3+ person shots clear OTS framing in validate_manifest_vocalists; 2-person & locked keep."""
    # 1. 3-person PERFORMANCE with OTS -> cleared to eye_level.
    perf_trio = _make_shot(
        "s001",
        shot_type=ShotType.PERFORMANCE,
        section="Chorus",
        characters=["lead", "co_lead", "synth"],
        singers=[],
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ots_shoulder="left",
    )
    # 2. 2-person ensemble shot expanding to 4-piece band unison finale -> OTS cleared after expand.
    finale_expand = _make_shot(
        "s002",
        index=1,
        section="Final Chorus: Unison",
        characters=["lead", "co_lead"],
        singers=["lead", "co_lead"],
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ots_shoulder="right",
    )
    # 3. 3-person solo LIPSYNC with OTS -> clears OTS AND steers silent listeners cleanly.
    solo_trio = _make_shot(
        "s003",
        index=2,
        section="Bridge: Sora",
        characters=["lead", "co_lead", "synth"],
        singers=["lead"],
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ots_shoulder="left",
        still_scene="Sora sings beside Mateo and Nadia in the loft.",
    )
    # 4. 2-person OTS shot -> preserved!
    ots_duet = _make_shot(
        "s004",
        index=3,
        section="Verse 1: Sora",
        characters=["lead", "co_lead"],
        singers=["lead"],
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ots_shoulder="left",
    )
    # 5. User-locked 3-person OTS -> preserved!
    locked_trio = _make_shot(
        "s005",
        index=4,
        shot_type=ShotType.PERFORMANCE,
        characters=["lead", "co_lead", "synth"],
        singers=[],
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ots_shoulder="right",
        user_locked_type=True,
    )
    manifest = _make_manifest(
        [perf_trio, finale_expand, solo_trio, ots_duet, locked_trio], cast_size=4
    )
    notes = validate_manifest_vocalists(manifest)
    assert notes

    assert perf_trio.ots_shoulder == ""
    assert perf_trio.spec is not None and perf_trio.spec.camera_angle is CameraAnglePreset.EYE_LEVEL
    assert finale_expand.ots_shoulder == ""
    assert len(finale_expand.characters) == 4
    assert solo_trio.ots_shoulder == ""
    assert solo_trio.spec is not None and "side profile" in solo_trio.spec.still_scene.lower()
    assert ots_duet.ots_shoulder == "left"
    assert locked_trio.ots_shoulder == "right"
    assert validate_manifest_vocalists(manifest) == []


# ---------------------------------------------------------------------------
# 4. Vision QC OTS anti-cloning rubric & specification + SHOTS_SYSTEM budget
# ---------------------------------------------------------------------------


def test_vision_qc_and_planner_prompts_enforce_ots_anti_cloning() -> None:
    """Vision QC rubric, observer/auditor prompts, and OTS still spec check foreground cloning."""
    forensic = " ".join(_FORENSIC_TELLS_RUBRIC.lower().split())
    observer = " ".join(_BLIND_OBSERVER_SYSTEM.lower().split())
    auditor = " ".join(_BLIND_AUDITOR_SYSTEM.lower().split())
    assert "over-the-shoulder (ots) foreground cloning" in forensic
    assert "foreground over-the-shoulder silhouette cloning" in observer
    assert "foreground over-the-shoulder silhouette duplicating" in auditor

    # 2-person OTS still emits cast-anchored anti-cloning check.
    ots_duet = _make_shot(
        "s001",
        characters=["lead", "co_lead"],
        singers=["lead"],
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ots_shoulder="left",
        approved_still=True,
    )
    manifest_duet = _make_manifest([ots_duet], cast_size=2)
    still_spec = VisionJudge.specification(ots_duet, manifest_duet, kind=AssetKind.STILL)
    assert "Over-the-shoulder anti-cloning check:" in still_spec
    assert "EXACTLY 2 distinct people" in still_spec
    assert "Mateo" in still_spec and "Sora" in still_spec
    assert "subject_count" in still_spec

    # Approved-Frame-1 video delta skips static Frame-1 OTS layout check.
    approved_vid_spec = VisionJudge.specification(ots_duet, manifest_duet, kind=AssetKind.VIDEO)
    assert "Over-the-shoulder anti-cloning check:" not in approved_vid_spec

    # 1-person OTS still checks anonymous distinct foreground shoulder.
    ots_solo = _make_shot(
        "s002",
        characters=["lead"],
        singers=["lead"],
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        ots_shoulder="right",
    )
    solo_spec = VisionJudge.specification(
        ots_solo, _make_manifest([ots_solo], cast_size=1), kind=AssetKind.STILL
    )
    assert "anonymous dark foreground figure distinct from Sora" in solo_spec

    # Non-OTS still does not emit OTS anti-cloning check.
    plain = _make_shot("s003", characters=["lead", "co_lead"], singers=["lead", "co_lead"])
    plain_spec = VisionJudge.specification(
        plain, _make_manifest([plain], cast_size=2), kind=AssetKind.STILL
    )
    assert "Over-the-shoulder anti-cloning check:" not in plain_spec

    # SHOTS_SYSTEM includes OTS & silent-listener guidance and stays under 600 words.
    shots_sys = " ".join(prompts.SHOTS_SYSTEM.lower().split())
    assert len(prompts.SHOTS_SYSTEM.split()) < 600
    assert "2-person shots only" in shots_sys
    assert "silent listeners away" in shots_sys
