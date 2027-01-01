# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for SF-28: vocal effort scaling, somber smile guard,
prop condition invariants, B-roll prop/still reference routing, and still physical plausibility QC.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mvdirector.comfy.profiles import PromptDialectSpec
from mvdirector.comfy.workflow import Binding, OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.config import ProjectConfig, RetryConfig
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MouthStateMode,
    MusicalFeatures,
    PropDesign,
    PropState,
    QCReport,
    RetryOverride,
    RetryStrategy,
    SectionBeat,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    SongInterpretation,
    StemAutopsyEvent,
    StemAutopsyReport,
    TimeSpan,
    VisualBible,
    VocalDynamics,
    VocalSustainSpan,
    WardrobeState,
    effective_vocal_effort_tier,
)
from mvdirector.planning import prompts
from mvdirector.planning.planner import PropReply, _collect_shot_musical_cues
from mvdirector.planning.renderer import (
    _render_props_clause,
    _render_singing_mouth_clause,
    _render_vocal_effort_clause,
    render_motion_prompt_detailed,
    render_still_prompt_with_report,
)
from mvdirector.planning.resolver import ResolvedShotIntent, resolve_shot_intent
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.vision import (
    _BLIND_AUDITOR_SYSTEM,
    _BLIND_OBSERVER_SYSTEM,
    _SYSTEM,
    VisionJudge,
    hero_prop_names,
    hero_prop_rubric,
)
from mvdirector.retry import RetryAction, RetryPolicy, is_vocal_effort_failure


def _make_analysis(
    *,
    bar_intensity: list[float],
    mode: str | None = "minor",
    key: str | None = "D minor",
    brightness: str = "warm",
    percussiveness: str = "melodic",
    stem_events: list[StemAutopsyEvent] | None = None,
    sustains: list[VocalSustainSpan] | None = None,
) -> Analysis:
    n = len(bar_intensity)
    bars = [float(i * 2.0) for i in range(n)]
    duration = float(n * 2.0)
    return Analysis(
        duration=duration,
        tempo_bpm=120.0,
        beats=[float(i * 0.5) for i in range(n * 4)],
        bars=bars,
        bar_intensity=bar_intensity,
        vocal_windows=[TimeSpan(start=0.0, end=duration)],
        vocal_sustains=sustains or [],
        musical_features=(
            MusicalFeatures(
                key=key,
                mode=mode,  # type: ignore[arg-type]
                brightness=brightness,  # type: ignore[arg-type]
                percussiveness=percussiveness,  # type: ignore[arg-type]
            )
            if (mode is not None or key is not None)
            else None
        ),
        stem_autopsy=StemAutopsyReport(events=stem_events) if stem_events else None,
    )


def _make_shot(
    shot_id: str = "s01",
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    start: float = 0.0,
    end: float = 4.0,
    intensity: float = 0.5,
    framing: Framing = Framing.MEDIUM_CLOSE,
    vocal_dynamics: VocalDynamics | None = None,
    smile_intended: bool | None = None,
    props: list[str] | None = None,
    prop_states: dict[str, str] | None = None,
    still_scene: str = "Performer framed in a sunlit rehearsal studio.",
    motion_action: str = "Performer leans forward smoothly while singing.",
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=end,
        num_frames=97,
        type=shot_type,
        framing=framing,
        setting="Main Stage",
        character="lead" if shot_type.shows_singer else None,
        characters=["lead"] if shot_type.shows_singer else [],
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        props=props or [],
        prop_states=prop_states or {},
        intensity=intensity,
        lyrics="hold on through the storm" if shot_type is ShotType.LIPSYNC else "",
        vocal_dynamics=vocal_dynamics,
        still_prompt=still_scene,
        motion_prompt=motion_action,
        spec=ShotSpec(
            framing=framing,
            face_visibility=(
                FaceVisibilityMode.FRONTAL if shot_type.shows_singer else FaceVisibilityMode.NONE
            ),
            still_scene=still_scene,
            motion_action=motion_action,
            smile_intended=smile_intended,
        ),
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
    )


def _make_manifest(
    shots: list[Shot],
    *,
    props: list[PropDesign] | None = None,
) -> Manifest:
    lead = Character(
        name="Sora",
        appearance="performer in late twenties with short dark hair and tailored coat",
        wardrobe=[WardrobeState(id="base", description="tailored wool coat over slate shirt")],
    )
    return Manifest(
        title="Synthetic Multi-Genre Track",
        duration=max((s.end for s in shots), default=12.0),
        fps=24,
        character=lead,
        characters={"lead": lead},
        visual_bible=VisualBible(
            style="Naturalistic 35mm cinema photography",
            palette="amber, deep slate, muted ivory",
            lighting="warm practical tungsten key with soft skylight fill",
            settings=[
                SetDesign(
                    name="Main Stage",
                    description="Aged timber concert hall with weathered plaster walls.",
                    lighting="warm practical tungsten key",
                )
            ],
            props=props or [],
        ),
        shots=shots,
    )


# ---------------------------------------------------------------------------
# 1. Normalized per-shot RMS/peak effort tier fallback & somber smile guard
# ---------------------------------------------------------------------------


def test_normalized_rms_peak_vocal_effort_tier_fallback_without_stem_autopsy() -> None:
    analysis = _make_analysis(
        bar_intensity=[0.18, 0.22, 0.48, 0.54, 0.84, 0.92],
        mode="minor",
        key="E minor",
        brightness="dark",
        percussiveness="melodic",
    )
    intimate_shot = _make_shot("s01", start=0.0, end=4.0, intensity=0.20)
    moderate_shot = _make_shot("s02", start=4.0, end=8.0, intensity=0.51)
    peak_shot = _make_shot("s03", start=8.0, end=12.0, intensity=0.88)

    b_int = _collect_shot_musical_cues(intimate_shot, analysis)
    b_mod = _collect_shot_musical_cues(moderate_shot, analysis)
    b_peak = _collect_shot_musical_cues(peak_shot, analysis)

    assert b_int.vocal_dynamics is not None
    assert b_int.vocal_dynamics.delivery_regime == "normal"
    assert b_int.vocal_dynamics.effort_tier == "intimate"
    assert b_int.vocal_dynamics.minor_key_somber is True

    assert b_mod.vocal_dynamics is not None
    assert b_mod.vocal_dynamics.delivery_regime == "normal"
    assert b_mod.vocal_dynamics.effort_tier == "moderate"

    assert b_peak.vocal_dynamics is not None
    assert b_peak.vocal_dynamics.delivery_regime == "normal"
    assert b_peak.vocal_dynamics.effort_tier == "belt_peak"
    assert b_peak.vocal_dynamics.minor_key_somber is True


def test_discrete_stem_autopsy_regime_takes_precedence_over_rms_fallback() -> None:
    events = [
        StemAutopsyEvent(
            event_id="ev_whisper",
            stem="vocals",
            type="vocal_delivery_regime",
            audio_start_sec=0.0,
            audio_end_sec=4.0,
            visual_trigger_sec=0.0,
            director_cue="intimate whisper close",
        ),
        StemAutopsyEvent(
            event_id="ev_belt",
            stem="vocals",
            type="vocal_delivery_regime",
            audio_start_sec=4.0,
            audio_end_sec=8.0,
            visual_trigger_sec=4.0,
            director_cue="full belt hero climax",
        ),
    ]
    analysis = _make_analysis(
        bar_intensity=[0.60, 0.60, 0.45, 0.45],
        mode="major",
        key="C major",
        stem_events=events,
    )
    whisper_shot = _make_shot("s01", start=0.0, end=4.0, intensity=0.60)
    belt_shot = _make_shot("s02", start=4.0, end=8.0, intensity=0.45)

    w_vd = _collect_shot_musical_cues(whisper_shot, analysis).vocal_dynamics
    b_vd = _collect_shot_musical_cues(belt_shot, analysis).vocal_dynamics
    assert w_vd is not None and w_vd.delivery_regime == "whisper" and w_vd.effort_tier == "intimate"
    assert b_vd is not None and b_vd.delivery_regime == "belt" and b_vd.effort_tier == "belt_peak"
    assert w_vd.minor_key_somber is False


@pytest.mark.parametrize(
    ("mode", "key", "brightness", "percussiveness", "expected_somber"),
    [
        ("minor", "A minor", "dark", "ambient", True),
        ("minor", "F# minor", "warm", "melodic", True),
        ("minor", "C minor", "balanced", "rhythmic", True),
        (None, "G minor", "warm", "melodic", True),
        ("major", "G major", "warm", "melodic", False),
        ("minor", "B minor", "bright", "percussive", False),
        ("minor", "D minor", "bright", "rhythmic", False),
    ],
)
def test_structured_musical_features_minor_key_somber_matrix(
    mode: str | None,
    key: str | None,
    brightness: str,
    percussiveness: str,
    expected_somber: bool,
) -> None:
    analysis = _make_analysis(
        bar_intensity=[0.85, 0.90, 0.88, 0.92],
        mode=mode,
        key=key,
        brightness=brightness,
        percussiveness=percussiveness,
    )
    shot = _make_shot("s01", start=0.0, end=4.0, intensity=0.88)
    vd = _collect_shot_musical_cues(shot, analysis).vocal_dynamics
    assert vd is not None
    assert vd.minor_key_somber is expected_somber


def test_somber_minor_peak_smile_guard_respects_smile_intended_override() -> None:
    # Minor-key belt_peak with smile_intended=None -> activates somber smile guard.
    peak_vd = VocalDynamics(
        delivery_regime="normal",
        effort_tier="belt_peak",
        minor_key_somber=True,
        intensity=0.88,
    )
    guarded_shot = _make_shot("s01", intensity=0.88, vocal_dynamics=peak_vd, smile_intended=None)
    manifest = _make_manifest([guarded_shot])
    somber, source = prompts.resolve_somber_vocal_mood(manifest, guarded_shot)
    assert somber is True
    assert source == "vocal_dynamics.minor_key_peak"

    resolved_guarded = resolve_shot_intent(manifest, guarded_shot, kind=AssetKind.VIDEO)
    assert resolved_guarded.somber_vocal_mood is True
    assert "wide smile" in resolved_guarded.negative_terms
    motion_guarded = prompts.compose_motion_prompt(manifest, guarded_shot)
    assert "Serious, unsmiling focus." in motion_guarded
    assert (
        "Visible jaw and neck tension, furrowed brow, chest-shoulder breath lift." in motion_guarded
    )

    # Explicit smile_intended=True MUST exempt even a minor-key belt_peak shot.
    smiling_shot = _make_shot("s02", intensity=0.88, vocal_dynamics=peak_vd, smile_intended=True)
    manifest_smile = _make_manifest([smiling_shot])
    somber_smile, src_smile = prompts.resolve_somber_vocal_mood(
        manifest_smile, smiling_shot, smile_intended=True
    )
    assert somber_smile is False
    assert src_smile == "shot.spec.smile_intended"
    resolved_smile = resolve_shot_intent(manifest_smile, smiling_shot, kind=AssetKind.VIDEO)
    assert resolved_smile.somber_vocal_mood is False
    assert "wide smile" not in resolved_smile.negative_terms
    assert "Serious, unsmiling focus." not in prompts.compose_motion_prompt(
        manifest_smile, smiling_shot
    )

    # Moderate minor-key shot (non-peak) does NOT fire the peak smile guard.
    mod_vd = VocalDynamics(
        delivery_regime="normal",
        effort_tier="moderate",
        minor_key_somber=True,
        intensity=0.50,
    )
    mod_shot = _make_shot("s03", intensity=0.50, vocal_dynamics=mod_vd, smile_intended=None)
    assert prompts.resolve_somber_vocal_mood(_make_manifest([mod_shot]), mod_shot) == (
        False,
        "default",
    )


def test_hands_free_vocal_effort_cues_respect_tiers_visibility_and_45w_budget() -> None:
    for tier, expected_phrase in (
        ("intimate", "Soft jaw release, gentle brow tension, quiet collarbone breath."),
        ("moderate", "Active jaw phrasing, subtle brow lift, steady shoulder breath."),
        ("belt_peak", "Visible jaw and neck tension, furrowed brow, chest-shoulder breath lift."),
    ):
        intent = ResolvedShotIntent(
            shot_id="s01",
            shot_type=ShotType.LIPSYNC,
            framing=Framing.MEDIUM_CLOSE,
            mouth_state=MouthStateMode.SINGING,
            vocal_dynamics=VocalDynamics(
                delivery_regime="normal",
                effort_tier=tier,  # type: ignore[arg-type]
                intensity=0.5,
            ),
        )
        assert _render_vocal_effort_clause(intent) == expected_phrase
        # Hands-free guarantee: effort clause never mentions hand gestures.
        assert "hand" not in expected_phrase.lower()

    # Hidden face visibilities emit no vocal effort face cues.
    for hidden in (
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
        FaceVisibilityMode.OBSCURED,
        FaceVisibilityMode.HANDS_DETAIL,
        FaceVisibilityMode.NONE,
    ):
        hid_intent = ResolvedShotIntent(
            shot_id="s_hid",
            shot_type=ShotType.LIPSYNC,
            framing=Framing.MEDIUM_CLOSE,
            face_visibility=hidden,
            mouth_state=MouthStateMode.SINGING,
            vocal_dynamics=VocalDynamics(effort_tier="belt_peak", intensity=0.9),
        )
        assert _render_vocal_effort_clause(hid_intent) == ""
        assert _render_singing_mouth_clause(hid_intent) == (
            "Performer sings naturally in sync with the vocal phrasing."
        )

    # Tight 45w lipsync dialect preserves reference tags without eviction.
    shot = _make_shot(
        "s01",
        intensity=0.90,
        vocal_dynamics=VocalDynamics(
            delivery_regime="belt",
            effort_tier="belt_peak",
            breath_intake=True,
            vulnerability_peak=True,
            minor_key_somber=True,
            intensity=0.90,
        ),
    )
    manifest = _make_manifest([shot])
    dialect_45w = PromptDialectSpec(
        motion_word_budget=45, reference_notation="tags", append_av_lyrics_tag=True
    )
    prompt_45w = prompts.compose_motion_prompt(
        manifest,
        shot,
        dialect=dialect_45w,
        bound_references=["reference_image"],
        has_audio_video=True,
    )
    assert "@image1" in prompt_45w and "@video1" in prompt_45w and "@image2" in prompt_45w


# ---------------------------------------------------------------------------
# 2. Intensity-boosted retry routing for flat / frozen vocal delivery
# ---------------------------------------------------------------------------


def test_vocal_effort_boost_retry_escalates_tier_and_merges_cleanly() -> None:
    shot = _make_shot(
        "s01",
        intensity=0.50,
        vocal_dynamics=VocalDynamics(
            delivery_regime="normal",
            effort_tier="moderate",
            minor_key_somber=True,
            intensity=0.50,
        ),
    )
    manifest = _make_manifest([shot])
    frozen_qc = QCReport(
        passed=False,
        score=0.35,
        checks=[
            CheckResult(
                name="temporal",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.0,
                detail=(
                    "clip is almost static (upper face remained frozen; lip-sync waiver withheld)"
                ),
                metrics={"upper_face_blocked_waiver": 1.0},
            )
        ],
    )
    assert is_vocal_effort_failure(shot, frozen_qc) is True
    assert (
        is_vocal_effort_failure(_make_shot("s_broll", shot_type=ShotType.BROLL), frozen_qc) is False
    )

    shot.video.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=11,
            prompt="initial",
            path="videos/s01_01.mp4",
            qc=frozen_qc,
        )
    )
    policy = RetryPolicy(RetryConfig(), project_seed=7, llm=None)
    plan = policy.prepare(shot, AssetKind.VIDEO, manifest=manifest)
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT
    assert shot.video.retry_override is not None
    assert shot.video.retry_override.vocal_effort_boost is True

    # Structured vitality_blocked_waiver metric also triggers REWRITE_PROMPT + boost even
    # when detail text does not say "almost static".
    shot_vitality = _make_shot(
        "s_vit",
        intensity=0.65,
        vocal_dynamics=VocalDynamics(effort_tier="moderate", intensity=0.65),
    )
    vitality_qc = QCReport(
        passed=False,
        score=0.40,
        checks=[
            CheckResult(
                name="temporal",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.2,
                detail="upper face vitality below floor",
                metrics={"vitality_blocked_waiver": 1.0},
            )
        ],
    )
    shot_vitality.video.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=19,
            prompt="initial",
            path="videos/s_vit_01.mp4",
            qc=vitality_qc,
        )
    )
    vit_plan = policy.prepare(
        shot_vitality, AssetKind.VIDEO, manifest=_make_manifest([shot_vitality])
    )
    assert vit_plan.strategy is RetryStrategy.REWRITE_PROMPT
    assert shot_vitality.video.retry_override is not None
    assert shot_vitality.video.retry_override.vocal_effort_boost is True

    # Resolved video intent escalates moderate -> belt_peak with breath_intake + somber guard.
    resolved_boosted = resolve_shot_intent(manifest, shot, kind=AssetKind.VIDEO)
    assert resolved_boosted.vocal_dynamics is not None
    assert effective_vocal_effort_tier(resolved_boosted.vocal_dynamics) == "belt_peak"
    assert resolved_boosted.vocal_dynamics.breath_intake is True
    assert resolved_boosted.somber_vocal_mood is True

    # Intimate tier boosts one step to moderate (not straight to belt_peak).
    intimate_shot = _make_shot(
        "s02",
        intensity=0.20,
        vocal_dynamics=VocalDynamics(
            delivery_regime="whisper", effort_tier="intimate", intensity=0.2
        ),
    )
    intimate_shot.video.retry_override = RetryOverride(vocal_effort_boost=True)
    res_int = resolve_shot_intent(
        _make_manifest([intimate_shot]), intimate_shot, kind=AssetKind.VIDEO
    )
    assert res_int.vocal_dynamics is not None
    assert effective_vocal_effort_tier(res_int.vocal_dynamics) == "moderate"

    # RetryOverride merge preserves vocal_effort_boost across subsequent patches.
    merged = RetryOverride(vocal_effort_boost=True).merge(RetryOverride(flf2v_static_pin=True))
    assert merged.vocal_effort_boost is True and merged.flf2v_static_pin is True
    assert RetryAction(vocal_effort_boost=True).vocal_effort_boost is True


# ---------------------------------------------------------------------------
# 3. PropDesign.condition_invariant, prompt guidance, and rendering
# ---------------------------------------------------------------------------


def test_prop_condition_invariant_model_planner_and_prompt_rendering() -> None:
    prop = PropDesign(
        id="concert_harp",
        name="Concert Harp",
        description="Carved maple concert harp with brass tuning pins.",
        scale_anchor="tall floor-standing instrument reaching shoulder height",
        condition_invariant="intact polished maple lacquer and taut clean strings",
    )
    dumped = prop.model_dump()
    assert dumped["condition_invariant"] == "intact polished maple lacquer and taut clean strings"

    plain_prop = PropDesign(id="tea_cup", name="Porcelain Cup", description="White ceramic cup.")
    assert "condition_invariant" not in plain_prop.model_dump()

    # PropReply coerces condition_invariant and PropDesign normalizes whitespace cleanly.
    reply = PropReply(
        id="brass_trumpet",
        name="Brass Trumpet",
        description="Compact brass horn.",
        condition_invariant="  polished lacquered brass with intact valves  ",
    )
    normalized_prop = PropDesign(
        id=reply.id,
        name=reply.name,
        description=reply.description,
        condition_invariant=reply.condition_invariant,
    )
    assert normalized_prop.condition_invariant == "polished lacquered brass with intact valves"

    # System prompts steer planner & director to honor condition_invariant.
    for sys_prompt in (
        prompts.BIBLE_SYSTEM,
        prompts.VISUAL_BIBLE_SYSTEM,
        prompts.SHOTS_SYSTEM,
        prompts.VISUAL_SHOTS_SYSTEM,
    ):
        assert "condition_invariant" in sys_prompt

    # Rendering emits condition_invariant on non-transforming props (even with bound ref).
    broll_shot = _make_shot(
        "s_broll",
        shot_type=ShotType.BROLL,
        props=["concert_harp"],
        still_scene="Close detail of the Concert Harp resting near a weathered stone arch.",
    )
    manifest = _make_manifest([broll_shot], props=[prop])
    resolved = resolve_shot_intent(manifest, broll_shot, kind=AssetKind.STILL)
    assert resolved.props[0].condition_invariant == prop.condition_invariant
    prompt_text, _ = render_still_prompt_with_report(
        resolved,
        bound_references=["prop_image"],
        bound_prop_names={"prop_image": "Concert Harp"},
    )
    assert "intact polished maple lacquer and taut clean strings" in prompt_text

    # Transforming prop in an explicit state uses state instead of overriding with static condition.
    transforming = prop.model_copy(
        update={
            "states": [PropState(id="unstrung", description="strings snapped and loosened")],
        }
    )
    state_shot = _make_shot(
        "s_state",
        shot_type=ShotType.BROLL,
        props=["concert_harp"],
        prop_states={"concert_harp": "unstrung"},
        still_scene="Concert Harp resting on the timber stage.",
    )
    res_state = resolve_shot_intent(
        _make_manifest([state_shot], props=[transforming]), state_shot, kind=AssetKind.STILL
    )
    prompt_state, _ = render_still_prompt_with_report(res_state)
    assert "strings snapped and loosened" in prompt_state
    assert "intact polished maple lacquer" not in prompt_state


# ---------------------------------------------------------------------------
# 4. B-roll cutaway routing: locked prop plate OR first approved performance still
# ---------------------------------------------------------------------------


def _build_runner(tmp_path: Path, manifest: Manifest) -> tuple[Project, ShotRunner]:
    cfg = ProjectConfig(title=manifest.title)
    proj = Project(tmp_path, cfg)
    proj.save_manifest(manifest)
    t2i_tpl = WorkflowTemplate(
        name="t2i",
        graph={"1": {"inputs": {"text": ""}}},
        bindings=WorkflowBindings(
            workflow="t2i.api.json",
            inputs={"positive_prompt": [Binding(node="1", field="text")]},
            required=["positive_prompt"],
            output=OutputSpec(node="1", extensions=[".png"]),
        ),
    )
    still_tpl = WorkflowTemplate(
        name="still",
        graph={"1": {"inputs": {"text": ""}}, "2": {"inputs": {"image": ""}}},
        bindings=WorkflowBindings(
            workflow="still.api.json",
            inputs={
                "positive_prompt": [Binding(node="1", field="text")],
                "prop_image": [Binding(node="2", field="image")],
            },
            required=["positive_prompt"],
            output=OutputSpec(node="1", extensions=[".png"]),
        ),
    )
    runner = ShotRunner(
        proj,
        manifest,
        comfy=None,  # type: ignore[arg-type]
        gates=QualityGates(image=None, video=None, face_analyzer=None),  # type: ignore[arg-type]
        policy=RetryPolicy(RetryConfig(), project_seed=1, llm=None),
        templates={"t2i": t2i_tpl, "still": still_tpl},
        budget=RunBudget(10),
    )
    return proj, runner


def test_broll_routes_locked_prop_plate_or_first_approved_performance_still(tmp_path: Path) -> None:
    prop = PropDesign(
        id="vintage_organ",
        name="Vintage Organ",
        description="Walnut cabinet organ with ivory manuals.",
        condition_invariant="clean intact keys and polished walnut casing",
    )
    perf_shot = _make_shot(
        "s01",
        shot_type=ShotType.PERFORMANCE,
        props=["vintage_organ"],
        still_scene="Performer seated at the Vintage Organ in the hall.",
    )
    broll_shot = _make_shot(
        "s02",
        shot_type=ShotType.BROLL,
        props=["vintage_organ"],
        still_scene="Detail view of the Vintage Organ manuals under warm stage light.",
    )
    manifest = _make_manifest([perf_shot, broll_shot], props=[prop])
    proj, runner = _build_runner(tmp_path, manifest)

    # Create approved performance still on disk (no locked prop.plate yet).
    perf_still_rel = "stills/s01_01.png"
    perf_still_path = proj.path(perf_still_rel)
    perf_still_path.parent.mkdir(parents=True, exist_ok=True)
    perf_still_path.write_bytes(b"fake-png")
    perf_shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                path=perf_still_rel,
            )
        ],
    )

    # 1. No prop.plate -> B-roll cutaway receives the first approved PERFORMANCE still,
    #    and legacy template routing upgrades from t2i (no prop slots) to still (has prop_image).
    refs_fallback = runner._prop_paths(broll_shot, for_qc=True)
    assert refs_fallback == [("Vintage Organ", perf_still_path)]
    assert runner._legacy_still_template(broll_shot, refs_fallback).name == "still"
    assert runner._legacy_still_template(broll_shot, []).name == "t2i"

    # 2. Duplicate path prevention when two props share the same approved PERFORMANCE still.
    second_prop = PropDesign(
        id="brass_lamp",
        name="Brass Lamp",
        description="Warm stage lamp on the organ console.",
    )
    manifest.visual_bible.props.append(second_prop)
    perf_shot.props.append("brass_lamp")
    broll_shot.props.append("brass_lamp")
    deduped = runner._prop_paths(broll_shot, for_qc=True)
    assert len(deduped) == 1
    assert deduped[0][1] == perf_still_path
    broll_shot.props.remove("brass_lamp")
    perf_shot.props.remove("brass_lamp")

    # 3. When locked prop.plate exists -> locked prop.plate takes precedence!
    plate_rel = "assets/props/vintage_organ.png"
    plate_path = proj.path(plate_rel)
    plate_path.parent.mkdir(parents=True, exist_ok=True)
    plate_path.write_bytes(b"fake-plate")
    prop.plate = plate_rel
    refs_locked = runner._prop_paths(broll_shot, for_qc=True)
    assert refs_locked == [("Vintage Organ", plate_path)]

    # 4. Unbound via RetryOverride -> neither plate nor performance still is routed.
    broll_shot.still.retry_override = RetryOverride(unbind_props=["vintage_organ"])
    assert runner._prop_paths(broll_shot, for_qc=True) == []

    # 5. One-sided ad-hoc prop state on a non-stateful prop does not match a stateless still.
    broll_shot.still.retry_override = None
    prop.plate = None
    broll_shot.prop_states = {"vintage_organ": "charred"}
    assert runner._prop_paths(broll_shot, for_qc=True) == []
    broll_shot.prop_states = {}
    perf_shot.prop_states = {"vintage_organ": "charred"}
    assert runner._prop_paths(broll_shot, for_qc=True) == []
    broll_shot.prop_states = {"vintage_organ": "charred"}
    assert runner._prop_paths(broll_shot, for_qc=True) == [("Vintage Organ", perf_still_path)]


# ---------------------------------------------------------------------------
# 5. Vision QC physical plausibility rubric & locked prop condition audit
# ---------------------------------------------------------------------------


def test_vision_qc_includes_physical_plausibility_and_locked_prop_condition() -> None:
    prop = PropDesign(
        id="analog_synth",
        name="Analog Synthesizer",
        description="Brushed aluminum keyboard chassis with rotary knobs.",
        condition_invariant="clean unmarred chassis and evenly aligned keys",
    )
    broll_shot = _make_shot(
        "s_broll",
        shot_type=ShotType.BROLL,
        props=["analog_synth"],
        still_scene="Close detail of the Analog Synthesizer resting on a dark studio desk.",
    )
    manifest = _make_manifest([broll_shot], props=[prop])

    assert hero_prop_names(manifest, broll_shot) == ["Analog Synthesizer"]
    rubric = hero_prop_rubric(["Analog Synthesizer"])
    assert "locked surface condition" in rubric
    assert "material" in rubric.lower()

    spec_still = VisionJudge.specification(broll_shot, manifest, kind=AssetKind.STILL)
    assert "Locked condition: clean unmarred chassis and evenly aligned keys" in spec_still
    assert "Physical plausibility audit (still)" in spec_still
    assert "repeating mechanical geometry" in spec_still
    assert "solid non-combustible surface" in spec_still
    assert "substituting unrelated textures" in spec_still

    # System rubrics (direct + blind observer + blind auditor) reinforce all 3 physical checks.
    for prompt_txt in (_SYSTEM, _BLIND_OBSERVER_SYSTEM, _BLIND_AUDITOR_SYSTEM):
        normalized = " ".join(prompt_txt.lower().split())
        assert "repeating mechanical geometry" in normalized
        assert "impossible ignition" in normalized
        assert "substituted material textures" in normalized

    # Vocal vitality rubric reflects normalized effort_tier even when delivery_regime == "normal".
    peak_shot = _make_shot(
        "s_peak",
        shot_type=ShotType.LIPSYNC,
        intensity=0.60,
        vocal_dynamics=VocalDynamics(
            delivery_regime="normal",
            effort_tier="belt_peak",
            intensity=0.60,
        ),
    )
    spec_video = VisionJudge.specification(
        peak_shot, _make_manifest([peak_shot]), kind=AssetKind.VIDEO
    )
    assert "high-energy belted delivery" in spec_video
    assert "jaw/neck tension" in spec_video


# ---------------------------------------------------------------------------
# 6. Bucket B regressions (transforming prop QC, upbeat boost, compact packer, SHOTS_SYSTEM)
# ---------------------------------------------------------------------------


def test_transforming_prop_active_state_overrides_condition_invariant_in_vision_spec() -> None:
    prop = PropDesign(
        id="signal_lantern",
        name="Signal Lantern",
        description="Brass ship lantern with thick glass chimney.",
        condition_invariant="clean intact glass and polished brass housing",
        states=[
            PropState(id="intact", description="unlit with clean intact glass"),
            PropState(id="cracked", description="smoked soot-blackened shattered glass"),
        ],
    )
    active_state_shot = _make_shot(
        "s_cracked",
        shot_type=ShotType.BROLL,
        props=["signal_lantern"],
        prop_states={"signal_lantern": "cracked"},
        still_scene="Close view of the Signal Lantern after the impact.",
    )
    base_shot = _make_shot(
        "s_base",
        shot_type=ShotType.BROLL,
        props=["signal_lantern"],
        still_scene="Close view of the Signal Lantern on the wooden dock.",
    )
    manifest = _make_manifest([base_shot, active_state_shot], props=[prop])

    spec_active = VisionJudge.specification(active_state_shot, manifest, kind=AssetKind.STILL)
    assert "Active state: smoked soot-blackened shattered glass" in spec_active
    assert "Locked condition: clean intact glass and polished brass housing" not in spec_active

    spec_base = VisionJudge.specification(base_shot, manifest, kind=AssetKind.STILL)
    assert "Locked condition: clean intact glass and polished brass housing" in spec_base


@pytest.mark.parametrize(
    ("section_beats", "tone"),
    [
        ([SectionBeat(section="Chorus", emotion="joyful celebratory release")], ""),
        ([], "upbeat celebratory radiant pop anthem"),
    ],
)
def test_vocal_effort_boost_respects_explicit_upbeat_section_beat_and_tone(
    section_beats: list[SectionBeat],
    tone: str,
) -> None:
    shot = _make_shot(
        "s_upbeat",
        intensity=0.55,
        vocal_dynamics=VocalDynamics(
            delivery_regime="normal",
            effort_tier="moderate",
            minor_key_somber=True,
            intensity=0.55,
        ),
    )
    shot.section = "Chorus"
    shot.video.retry_override = RetryOverride(vocal_effort_boost=True)
    manifest = _make_manifest([shot])
    manifest.visual_bible.interpretation = SongInterpretation(
        tone=tone,
        section_beats=section_beats,
    )

    resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.VIDEO)
    assert resolved.vocal_dynamics is not None
    assert effective_vocal_effort_tier(resolved.vocal_dynamics) == "belt_peak"
    assert resolved.somber_vocal_mood is False


def test_compact_props_clause_omits_condition_invariant_and_shots_system_keeps_english() -> None:
    assert "in English" in prompts.SHOTS_SYSTEM
    assert len(prompts.SHOTS_SYSTEM.split()) < 600

    prop = PropDesign(
        id="grand_cello",
        name="Grand Cello",
        description="Hand-carved spruce cello with ebony pegs.",
        scale_anchor="tall wooden body resting beside the seated player's knee",
        condition_invariant="glossy unmarred varnish and taut clean strings",
    )
    shot = _make_shot(
        "s_broll",
        shot_type=ShotType.BROLL,
        props=["grand_cello"],
        still_scene="Detail view of the Grand Cello inside a sunlit hall.",
    )
    resolved = resolve_shot_intent(_make_manifest([shot], props=[prop]), shot, kind=AssetKind.STILL)
    full_clause = _render_props_clause(resolved, scene_text=resolved.still_scene, compact=False)
    compact_clause = _render_props_clause(resolved, scene_text=resolved.still_scene, compact=True)
    assert "glossy unmarred varnish and taut clean strings" in full_clause
    assert "glossy unmarred varnish and taut clean strings" not in compact_clause

    # render_motion_prompt_detailed emits _render_vocal_effort_clause cleanly on standard budget.
    peak_shot = _make_shot(
        "s_peak",
        intensity=0.88,
        vocal_dynamics=VocalDynamics(
            delivery_regime="normal",
            effort_tier="belt_peak",
            minor_key_somber=True,
            intensity=0.88,
        ),
    )
    resolved_vid = resolve_shot_intent(_make_manifest([peak_shot]), peak_shot, kind=AssetKind.VIDEO)
    motion_prompt, _, _ = render_motion_prompt_detailed(resolved_vid)
    assert (
        "Visible jaw and neck tension, furrowed brow, chest-shoulder breath lift." in motion_prompt
    )
    assert "Serious, unsmiling focus." in motion_prompt
