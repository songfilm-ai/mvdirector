# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for SF-30: exhausted best_attempt ranking, polyphony toggle, continuity, and guards."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from mvdirector.config import PlanningConfig, ProjectConfig, VideoConfig
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetState,
    Attempt,
    AudioSlice,
    CameraMove,
    Character,
    CheckResult,
    CheckStatus,
    CutFeatures,
    FaceVisibilityMode,
    Framing,
    LyricLine,
    Manifest,
    MouthStateMode,
    PropDesign,
    PropPlacement,
    QCReport,
    RetryStrategy,
    SectionBeat,
    SetDesign,
    Shot,
    ShotType,
    SongInterpretation,
    TimeSpan,
    VisualBible,
    current_motion_facts,
    shot_prose_fingerprint,
    update_shot_spec,
)
from mvdirector.planning import planner, prompt_audit, prompt_lint, scored_cutter
from mvdirector.planning.compiled import compile_shot_for_qc
from mvdirector.planning.prompt_intent import MotionFactsReply
from mvdirector.planning.prop_continuity import (
    apply_prop_placement_continuity,
    find_prop_placement_jumps,
)
from mvdirector.planning.renderer import render_motion_prompt, render_still_prompt
from mvdirector.planning.resolver import ResolveContext, resolve_shot_intent


def _attempt(
    num: int,
    *,
    passed: bool,
    score: float,
    checks: list[CheckResult],
    regressed: bool = False,
) -> Attempt:
    return Attempt(
        number=num,
        strategy=RetryStrategy.INITIAL if num == 1 else RetryStrategy.NEW_SEED,
        seed=num,
        prompt=f"p{num}",
        path=f"assets/videos/s001_v{num:02d}.mp4",
        regressed=regressed,
        qc=QCReport(passed=passed, score=score, checks=checks),
    )


def _shot(
    shot_id: str = "s001",
    index: int = 0,
    *,
    start: float = 0.0,
    end: float = 4.0,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    setting: str = "Warehouse Loft",
    section: str = "Verse 1",
    character: str | None = "lead",
    characters: list[str] | None = None,
    props: list[str] | None = None,
    still_scene: str = "Performer leans beside tall factory windows at dusk.",
    motion_action: str = "Subtle shoulder sway as warm light drifts across the floor.",
    camera_move: CameraMove = CameraMove.STATIC,
    camera_side: str = "",
    face_visibility: FaceVisibilityMode | None = None,
    is_flashback: bool = False,
    allow_cuts: bool = False,
    prop_placements: dict[str, PropPlacement] | None = None,
    motion_facts: dict[str, Any] | None = None,
) -> Shot:
    shot = Shot(
        id=shot_id,
        index=index,
        start=start,
        end=end,
        num_frames=97,
        type=shot_type,
        framing=framing,
        section=section,
        setting=setting,
        character=character if shot_type.shows_singer else None,
        characters=(
            list(characters)
            if characters is not None
            else ([character] if (shot_type.shows_singer and character) else [])
        ),
        props=list(props or []),
        prop_placements=dict(prop_placements or {}),
        camera_side=camera_side,  # type: ignore[arg-type]
        is_flashback=is_flashback,
        allow_cuts=allow_cuts,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav", start=start, end=end, head_handle=0.0
        ),
    )
    vis = (
        face_visibility
        if face_visibility is not None
        else (FaceVisibilityMode.FRONTAL if shot_type.shows_singer else FaceVisibilityMode.NONE)
    )
    update_shot_spec(
        shot,
        framing=framing,
        camera_move=camera_move,
        face_visibility=vis,
        mouth_state=(
            MouthStateMode.SINGING
            if shot_type is ShotType.LIPSYNC
            else (MouthStateMode.CLOSED if shot_type.shows_singer else MouthStateMode.NONE)
        ),
        still_scene=still_scene,
        motion_action=motion_action,
    )
    if motion_facts and shot.spec is not None:
        stamped = MotionFactsReply.model_validate(motion_facts).to_facts(
            shot.spec.still_scene, shot.spec.motion_action
        )
        update_shot_spec(shot, motion_facts=stamped)
    return shot


def _manifest(
    shots: list[Shot],
    *,
    props: list[PropDesign] | None = None,
    sets: list[SetDesign] | None = None,
    section_beats: list[SectionBeat] | None = None,
    tone: str = "",
) -> Manifest:
    return Manifest(
        title="Arbitrary Indie Track",
        duration=max((s.end for s in shots), default=32.0),
        fps=24,
        visual_bible=VisualBible(
            style="35mm naturalistic cinema",
            palette="warm ochre and muted slate",
            settings=sets
            or [
                SetDesign(
                    name="Warehouse Loft",
                    description="Sunlit brick warehouse loft with tall arched windows.",
                    set_dressing=["wooden workbench", "brass floor lamp", "stacked crates"],
                ),
                SetDesign(
                    name="Coastal Pier",
                    description="Weathered timber pier overlooking calm dusk water.",
                    is_exterior=True,
                ),
            ],
            props=props or [],
            interpretation=SongInterpretation(
                tone=tone,
                visual_motifs=[
                    "drifting dust motes in window light",
                    "rippling harbor reflections",
                ],
                section_beats=section_beats or [],
            ),
        ),
        characters={
            "lead": Character(name="Jordan", appearance="Musician in a worn canvas jacket.")
        },
        shots=shots,
    )


# ---------------------------------------------------------------------------
# 1. Exhausted best_attempt() ranking
# ---------------------------------------------------------------------------


def test_best_attempt_prioritizes_lipsync_vitality_artifacts_over_minor_vision_spec() -> None:
    clean_minor_spec = _attempt(
        1,
        passed=False,
        score=0.65,
        checks=[
            CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.88),
            CheckResult(name="upper_face_vitality", status=CheckStatus.PASSED, score=0.86),
            CheckResult(name="vision_artifacts", status=CheckStatus.PASSED, score=0.92),
            CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.52),
        ],
    )
    bad_lipsync = _attempt(
        2,
        passed=False,
        score=0.73,
        checks=[
            CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=False, score=0.21),
            CheckResult(name="upper_face_vitality", status=CheckStatus.PASSED, score=0.84),
            CheckResult(name="vision_artifacts", status=CheckStatus.PASSED, score=0.90),
            CheckResult(name="vision_spec", status=CheckStatus.PASSED, score=0.90),
        ],
    )
    frozen_vitality = _attempt(
        3,
        passed=False,
        score=0.74,
        checks=[
            CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.86),
            CheckResult(
                name="upper_face_vitality",
                status=CheckStatus.PASSED,
                score=0.25,
                metrics={"advisory_alert": 1.0},
            ),
            CheckResult(name="vision_artifacts", status=CheckStatus.PASSED, score=0.90),
            CheckResult(name="vision_spec", status=CheckStatus.PASSED, score=0.92),
        ],
    )
    bad_artifacts = _attempt(
        4,
        passed=False,
        score=0.72,
        checks=[
            CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.87),
            CheckResult(name="upper_face_vitality", status=CheckStatus.PASSED, score=0.85),
            CheckResult(name="vision_artifacts", status=CheckStatus.FAILED, hard=False, score=0.32),
            CheckResult(name="vision_spec", status=CheckStatus.PASSED, score=0.91),
        ],
    )
    state = AssetState(attempts=[bad_lipsync, frozen_vitality, bad_artifacts, clean_minor_spec])
    best = state.best_attempt()
    assert best is not None and best.number == 1


def test_best_attempt_keeps_clean_pass_highest_and_penalizes_fatal_hard_failures() -> None:
    clean_pass = _attempt(
        1,
        passed=True,
        score=0.71,
        checks=[
            CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.78),
            CheckResult(name="vision_artifacts", status=CheckStatus.PASSED, score=0.80),
            CheckResult(name="vision_spec", status=CheckStatus.PASSED, score=0.74),
        ],
    )
    high_failed = _attempt(
        2,
        passed=False,
        score=0.84,
        checks=[
            CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.95),
            CheckResult(name="vision_artifacts", status=CheckStatus.PASSED, score=0.96),
            CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.55),
        ],
    )
    assert AssetState(attempts=[high_failed, clean_pass]).best_attempt() is clean_pass

    # Fatal hard failures (wrong duration, unverified vision, catastrophic vision_spec < 0.35)
    # must rank below a verified minor vision_spec nitpick.
    minor_spec = _attempt(
        1,
        passed=False,
        score=0.60,
        checks=[
            CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.80),
            CheckResult(name="vision_artifacts", status=CheckStatus.PASSED, score=0.85),
            CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.48),
        ],
    )
    bad_duration = _attempt(
        2,
        passed=False,
        score=0.82,
        checks=[
            CheckResult(name="duration", status=CheckStatus.FAILED, hard=True, score=0.0),
            CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.95),
        ],
    )
    unverified_vision = _attempt(
        3,
        passed=False,
        score=0.85,
        checks=[
            CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.95),
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=None,
                metrics={"vision_unverified": 1.0},
            ),
        ],
    )
    catastrophic_spec = _attempt(
        4,
        passed=False,
        score=0.79,
        checks=[
            CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.95),
            CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.15),
        ],
    )
    best = AssetState(
        attempts=[bad_duration, unverified_vision, catastrophic_spec, minor_spec]
    ).best_attempt()
    assert best is not None and best.number == 1


# ---------------------------------------------------------------------------
# 2. PlanningConfig.suppress_polyphonic_lipsync toggle
# ---------------------------------------------------------------------------


def test_suppress_polyphonic_lipsync_config_gates_demotion_and_backstop() -> None:
    assert PlanningConfig().suppress_polyphonic_lipsync is True
    with pytest.raises(ValidationError):
        PlanningConfig.model_validate({"suppress_polyphonic_lipsync": "false"})

    n_bars = 8
    bar_sec = 2.0
    bars = [round(i * bar_sec, 3) for i in range(n_bars)]
    beats = [round(i * 0.5, 3) for i in range(n_bars * 4)]
    sections = ["Verse 1"] * 4 + ["Chorus"] * 4
    analysis = Analysis(
        duration=n_bars * bar_sec,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=[0.5] * 4 + [0.85] * 4,
        vocal_windows=[TimeSpan(start=0.0, end=n_bars * bar_sec)],
        polyphonic_windows=[TimeSpan(start=8.0, end=16.0)],
        lyric_lines=[
            LyricLine(
                text=f"Sung line {i + 1}",
                section=sections[i],
                start=round(i * bar_sec + 0.05, 3),
                end=round((i + 1) * bar_sec - 0.05, 3),
                timing_source="aligned",
            )
            for i in range(n_bars)
        ],
    )

    cfg_suppress = ProjectConfig()
    cfg_suppress.video.max_clip_seconds = 2.5
    cfg_suppress.video.min_clip_seconds = 2.0
    # Use a standard non-"Every sung line" budget (< 0.90) so the suppress_polyphonic_lipsync
    # toggle is exercised rather than the high-lip-sync bypass (SF-128).
    cfg_suppress.planning.max_lipsync_share = 0.75
    cfg_suppress.planning.suppress_polyphonic_lipsync = True
    manifest_sup = planner.build_manifest(cfg_suppress, analysis, "", "indie rock", llm=None)
    chorus_sup = [s for s in manifest_sup.shots if s.start >= 8.0]
    assert chorus_sup and all(s.type is ShotType.PERFORMANCE for s in chorus_sup)

    cfg_keep = cfg_suppress.model_copy(deep=True)
    cfg_keep.planning.suppress_polyphonic_lipsync = False
    manifest_keep = planner.build_manifest(cfg_keep, analysis, "", "indie rock", llm=None)
    chorus_keep = [s for s in manifest_keep.shots if s.start >= 8.0]
    assert chorus_keep and all(s.type is ShotType.LIPSYNC for s in chorus_keep)


# ---------------------------------------------------------------------------
# 3A. Carried/mounted prop placement continuity
# ---------------------------------------------------------------------------


def test_prop_placement_continuity_inherits_stabilizes_blips_and_preserves_pickups() -> None:
    prop = PropDesign(id="acoustic_guitar", name="Acoustic Guitar", description="Spruce guitar.")
    # Same-set performer run with:
    # - s001: carried
    # - s002: broll cutaway (normalized to resting without disturbing performer state)
    # - s003: omitted placement -> inherits carried
    # - s004: single-shot blip resting -> stabilized to carried because s005 is carried
    # - s005: carried
    # - s006: new set -> resting (intentional set change)
    # - s007: same new set -> mounted (intentional pickup)
    # - s008: same new set -> mounted
    shots = [
        _shot(
            "s001",
            0,
            start=0,
            end=3,
            props=["acoustic_guitar"],
            prop_placements={"acoustic_guitar": PropPlacement.CARRIED},
        ),
        _shot(
            "s002",
            1,
            start=3,
            end=5,
            shot_type=ShotType.BROLL,
            props=["acoustic_guitar"],
            prop_placements={"acoustic_guitar": PropPlacement.CARRIED},
        ),
        _shot("s003", 2, start=5, end=8, props=["acoustic_guitar"]),
        _shot(
            "s004",
            3,
            start=8,
            end=11,
            props=["acoustic_guitar"],
            prop_placements={"acoustic_guitar": PropPlacement.RESTING},
        ),
        _shot(
            "s005",
            4,
            start=11,
            end=14,
            props=["acoustic_guitar"],
            prop_placements={"acoustic_guitar": PropPlacement.CARRIED},
        ),
        _shot(
            "s006",
            5,
            start=14,
            end=17,
            setting="Coastal Pier",
            props=["acoustic_guitar"],
            prop_placements={"acoustic_guitar": PropPlacement.RESTING},
        ),
        _shot(
            "s007",
            6,
            start=17,
            end=20,
            setting="Coastal Pier",
            props=["acoustic_guitar"],
            prop_placements={"acoustic_guitar": PropPlacement.MOUNTED},
        ),
        _shot(
            "s008",
            7,
            start=20,
            end=23,
            setting="Coastal Pier",
            props=["acoustic_guitar"],
            prop_placements={"acoustic_guitar": PropPlacement.MOUNTED},
        ),
    ]
    manifest = _manifest(shots, props=[prop])
    assert len(find_prop_placement_jumps(manifest)) == 1
    stats = apply_prop_placement_continuity(manifest)
    assert stats.broll_normalized == ["s002"]
    assert stats.placements_inherited == ["s003"]
    assert stats.blips_stabilized == ["s004"]
    assert manifest.shot("s002").prop_placements["acoustic_guitar"] is PropPlacement.RESTING
    assert manifest.shot("s003").prop_placements["acoustic_guitar"] is PropPlacement.CARRIED
    assert manifest.shot("s004").prop_placements["acoustic_guitar"] is PropPlacement.CARRIED
    assert manifest.shot("s006").prop_placements["acoustic_guitar"] is PropPlacement.RESTING
    assert manifest.shot("s007").prop_placements["acoustic_guitar"] is PropPlacement.MOUNTED
    assert find_prop_placement_jumps(manifest) == []


def test_shot_creative_keeps_only_typed_prop_placements() -> None:
    creative = planner.ShotCreative(
        id="s001",
        type=ShotType.PERFORMANCE,
        setting="Warehouse Loft",
        still_scene="Musician stands by windows.",
        motion_action="Strums steadily.",
        prop_placements={
            "guitar": "Mounted",
            "lantern": " carried ",
            "amp": PropPlacement.RESTING,
            "bad": "flying",
            "": "resting",
            "drum": 3,
        },
    )
    assert creative.prop_placements == {
        "guitar": PropPlacement.MOUNTED,
        "lantern": PropPlacement.CARRIED,
        "amp": PropPlacement.RESTING,
    }


# ---------------------------------------------------------------------------
# 3B. Climactic chorus tightening in scored_cutter.py
# ---------------------------------------------------------------------------


def test_scored_cutter_tightens_climactic_chorus_when_asl_lags_target_asl_sec() -> None:
    n_bars = 16
    bar_sec = 2.0  # 120 BPM, 4 beats/bar
    bars = [round(i * bar_sec, 3) for i in range(n_bars)]
    beats = [round(i * 0.5, 3) for i in range(n_bars * 4)]
    sections = ["Verse 1"] * 8 + ["Chorus"] * 8
    bar_energy = [0.35] * 8 + [0.90] * 8
    analysis = Analysis(
        duration=n_bars * bar_sec,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=bar_energy,
        vocal_windows=[TimeSpan(start=0.5, end=31.5)],
        lyric_lines=[
            LyricLine(
                text=f"Line {i + 1}",
                section=sections[i],
                start=round(i * bar_sec + 0.05, 3),
                end=round((i + 1) * bar_sec - 0.05, 3),
                timing_source="aligned",
            )
            for i in range(n_bars)
        ],
        cut_features=CutFeatures(
            bar_energy=bar_energy,
            beat_strength=[0.4] * 32 + [0.85] * 32,
            bar_onset_density=[0.3] * 8 + [0.8] * 8,
        ),
    )
    video = VideoConfig(cut_mode="scored", max_clip_seconds=8.0, pacing_scale=2.2)
    baseline = scored_cutter.scored_cut_points(analysis, video, genre_override="pop")
    tightened = scored_cutter.scored_cut_points(
        analysis,
        video,
        genre_override="pop",
        section_target_asl={"Verse 1": 5.0, "Chorus": 2.0},
    )
    base_chorus = [t for t in baseline if t >= 15.9]
    tight_chorus = [t for t in tightened if t >= 15.9]
    assert len(tight_chorus) > len(base_chorus)
    for a, b in zip(tightened[:-1], tightened[1:]):
        assert b - a >= 1.45  # respects standalone motion floor


# ---------------------------------------------------------------------------
# 3C. Off-center / rule-of-thirds blocking on wide PERFORMANCE shots
# ---------------------------------------------------------------------------


def test_wide_performance_still_emits_off_center_rule_of_thirds_blocking() -> None:
    wide_perf = _shot(
        "s001",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        camera_side="left",
        still_scene="Musician stands on weathered planks beside wooden posts.",
    )
    manifest = _manifest([wide_perf])
    rendered = render_still_prompt(
        resolve_shot_intent(manifest, wide_perf, context=ResolveContext())
    )
    assert "rule-of-thirds" in rendered.lower()
    assert "right third" in rendered.lower()

    # Deliberate symmetry in prose suppresses automatic off-center cue.
    sym_perf = _shot(
        "s002",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_scene="Musician stands dead-center in a symmetrical corridor.",
    )
    sym_rendered = render_still_prompt(
        resolve_shot_intent(_manifest([sym_perf]), sym_perf, context=ResolveContext())
    )
    assert "rule-of-thirds" not in sym_rendered.lower()

    # LIPSYNC / BROLL must not emit wide performance blocking cue.
    broll = _shot("s003", shot_type=ShotType.BROLL, framing=Framing.WIDE)
    broll_rendered = render_still_prompt(
        resolve_shot_intent(_manifest([broll]), broll, context=ResolveContext())
    )
    assert "rule-of-thirds" not in broll_rendered.lower()


# ---------------------------------------------------------------------------
# 3D. Diversify rule-based B-roll fallbacks
# ---------------------------------------------------------------------------


def test_rule_based_broll_fallbacks_diversify_across_consecutive_shots() -> None:
    manifest = _manifest([])
    stills: list[str] = []
    motions: list[str] = []
    moves: list[CameraMove | None] = []
    for idx in range(3):
        broll = _shot(
            f"s{idx + 1:03d}",
            idx,
            start=idx * 4.0,
            end=(idx + 1) * 4.0,
            shot_type=ShotType.BROLL,
            framing=Framing.MEDIUM,
        )
        planner.apply_rule_based_cutaway(broll, bible=manifest.visual_bible, variant=idx)
        assert broll.spec is not None
        stills.append(broll.spec.still_scene)
        motions.append(broll.spec.motion_action)
        moves.append(broll.spec.camera_move)
        resolved = resolve_shot_intent(manifest, broll, context=ResolveContext())
        issues = prompt_lint.lint_shot_prompts(
            manifest,
            broll,
            still_prompt=render_still_prompt(resolved),
            motion_prompt=render_motion_prompt(resolved),
        )
        assert [i for i in issues if i.severity == "error"] == []
    assert len(set(stills)) == 3
    assert len(set(motions)) == 3
    assert len(set(moves)) == 3


# ---------------------------------------------------------------------------
# 3E. Exempt manifest.visual_bible.props from audio_jargon_in_visual_prompt
# ---------------------------------------------------------------------------


def test_audio_jargon_lint_exempts_declared_bible_props_only() -> None:
    # Use a jargon term ("808 sub") NOT covered by _ONSCREEN_INSTRUMENT_CONTEXT_RE so we verify
    # the bible-prop exemption itself (flagged without prop, exempted with prop).
    shot = _shot(
        "s001",
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        still_scene="Close view of the weathered 808 sub resting on wooden boards.",
        motion_action="Warm dust drifts past the 808 sub enclosure.",
    )
    sub_prop = PropDesign(id="808_sub", name="Vintage 808 Sub Speaker", description="Wood cabinet.")
    issues_without_prop = prompt_lint.lint_shot_prompts(
        _manifest([shot], props=[]),
        shot,
        still_prompt=shot.still_prompt,
        motion_prompt=shot.motion_prompt,
    )
    assert any(i.rule == "audio_jargon_in_visual_prompt" for i in issues_without_prop)

    manifest_with_prop = _manifest([shot], props=[sub_prop])
    issues_exempt = prompt_lint.lint_shot_prompts(
        manifest_with_prop,
        shot,
        still_prompt=shot.still_prompt,
        motion_prompt=shot.motion_prompt,
    )
    assert all(i.rule != "audio_jargon_in_visual_prompt" for i in issues_exempt)
    compiled_att = compile_shot_for_qc(manifest_with_prop, shot, kind=AssetKind.VIDEO)
    assert all(
        i.rule != "audio_jargon_in_visual_prompt"
        for i in prompt_lint.check_shot_invariants(manifest_with_prop, shot, compiled_att)
    )

    # An exempted prop early in a prompt must NOT mask real audio jargon later in the same prompt.
    mixed_shot = _shot(
        "s001b",
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        still_scene="Close view of the 808 sub resting on wooden boards.",
        motion_action="Warm dust drifts past the 808 sub with a heavy sidechain pump.",
    )
    mixed_issues = prompt_lint.lint_shot_prompts(
        _manifest([mixed_shot], props=[sub_prop]),
        mixed_shot,
        still_prompt=mixed_shot.still_prompt,
        motion_prompt=mixed_shot.motion_prompt,
    )
    assert any(i.rule == "audio_jargon_in_visual_prompt" for i in mixed_issues)

    # Generic single-word props ("Hat", "Film Roll") must NOT exempt multi-word jargon
    # ("hi-hat roll", "snare roll") via sub-token matching.
    for prop_id, prop_name, motion_action in (
        ("film_roll", "Film Roll", "Turns sharply on the snare roll across the floor."),
        ("hat", "Black Hat", "Lights pulse sharply on the hi-hat roll."),
    ):
        jargon_shot = _shot(
            "s002",
            shot_type=ShotType.PERFORMANCE,
            still_scene="Performer waits beside tall windows.",
            motion_action=motion_action,
        )
        unrelated_manifest = _manifest(
            [jargon_shot], props=[PropDesign(id=prop_id, name=prop_name, description="Prop.")]
        )
        issues_flagged = prompt_lint.lint_shot_prompts(
            unrelated_manifest,
            jargon_shot,
            still_prompt=jargon_shot.still_prompt,
            motion_prompt=jargon_shot.motion_prompt,
        )
        assert any(i.rule == "audio_jargon_in_visual_prompt" for i in issues_flagged)


# ---------------------------------------------------------------------------
# 4. Zero-dictionary motion/continuity guards (MotionFacts + renderer + audit)
# ---------------------------------------------------------------------------


def test_typed_motion_facts_and_locked_broll_prop_anchor_and_prompt_audit() -> None:
    prop = PropDesign(id="brass_lantern", name="Brass Lantern", description="Glass oil lamp.")
    broll_prop = _shot(
        "s001",
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        props=["brass_lantern"],
        camera_move=CameraMove.STATIC,
        still_scene="Brass lantern resting on the workbench.",
        motion_action="The lantern glides smoothly across the workbench.",
        motion_facts={"static_prop_moves": True, "liquid_or_multi_stage": True},
    )
    doorway_shot = _shot(
        "s002",
        index=1,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        camera_move=CameraMove.SLOW_PUSH_IN,
        section="Verse 1",
        still_scene="Performer beams cheerfully by the narrow doorway.",
        motion_action="Pushes steadily through the narrow doorway into the hall.",
        motion_facts={"doorway_parallax": True, "mood_mismatch": True},
    )
    manifest = _manifest(
        [broll_prop, doorway_shot],
        props=[prop],
        section_beats=[SectionBeat(section="Verse 1", emotion="quiet grief")],
        tone="melancholic acoustic folk",
    )

    # Renderer anchors resting props on locked-off B-roll with declared props.
    broll_motion = render_motion_prompt(
        resolve_shot_intent(manifest, broll_prop, context=ResolveContext())
    )
    assert "completely stationary" in broll_motion.lower()

    # Typed lint checks fire cleanly from fresh MotionFacts.
    broll_rules = {
        i.rule
        for i in prompt_lint.lint_shot_prompts(
            manifest,
            broll_prop,
            still_prompt=broll_prop.still_prompt,
            motion_prompt=broll_prop.motion_prompt,
        )
    }
    assert {"broll_static_prop_drift", "liquid_or_multi_stage_motion"} <= broll_rules

    door_rules = {
        i.rule
        for i in prompt_lint.lint_shot_prompts(
            manifest,
            doorway_shot,
            still_prompt=doorway_shot.still_prompt,
            motion_prompt=doorway_shot.motion_prompt,
        )
    }
    assert {"doorway_parallax_hazard", "mood_tone_mismatch"} <= door_rules

    # Editing prose retires stale MotionFacts automatically.
    assert current_motion_facts(broll_prop.spec) is not None
    update_shot_spec(broll_prop, motion_action="Soft dust drifts in golden light.")
    assert current_motion_facts(broll_prop.spec) is None

    # LLM-as-parser audit verifies verbatim quotes and persists findings with prose_hash.
    class _AuditLLM:
        def complete_json(
            self, *, system: str, content: list[dict[str, Any]], schema: Any, **_: Any
        ) -> Any:
            del system, content
            return schema.model_validate(
                {
                    "prompts": [
                        {
                            "id": "s002",
                            "kind": "motion",
                            "claims": [
                                {
                                    "axis": "doorway_parallax",
                                    "value": "doorway_parallax",
                                    "quote": "Pushes steadily through the narrow doorway",
                                },
                                {
                                    "axis": "liquid_or_multi_stage",
                                    "value": "liquid_or_multi_stage",
                                    "quote": "hallucinated quote not in prompt",
                                },
                            ],
                        },
                        {
                            "id": "s002",
                            "kind": "still",
                            "claims": [
                                {
                                    "axis": "mood_mismatch",
                                    "value": "mood_mismatch",
                                    "quote": "Performer beams cheerfully",
                                }
                            ],
                        },
                    ]
                }
            )

    report = prompt_audit.audit_composed_prompts(manifest, _AuditLLM(), rewrite=False)  # type: ignore[arg-type]
    found_axes = {c.axis for c in report.conflicts}
    assert found_axes == {"doorway_parallax", "mood_mismatch"}
    persisted_codes = {f.code for f in doorway_shot.prompt_audit_findings}
    assert persisted_codes == {"doorway_parallax_hazard", "mood_tone_mismatch"}
    assert all(
        f.prose_hash
        == shot_prose_fingerprint(doorway_shot.spec.still_scene, doorway_shot.spec.motion_action)  # type: ignore[union-attr]
        for f in doorway_shot.prompt_audit_findings
    )


def test_sf30_stress_and_adversarial_boundaries() -> None:
    import time

    # 1. Adversarial 1-char prop name must NOT falsely exempt audio jargon via substring match.
    jargon_shot = _shot(
        "s001",
        shot_type=ShotType.PERFORMANCE,
        still_scene="Performer waits in dim room.",
        motion_action="Turns sharply on the snare roll.",
    )
    single_char_prop = PropDesign(id="a", name="A", description="Letter block.")
    issues = prompt_lint.lint_shot_prompts(
        _manifest([jargon_shot], props=[single_char_prop]),
        jargon_shot,
        still_prompt=jargon_shot.still_prompt,
        motion_prompt=jargon_shot.motion_prompt,
    )
    assert any(i.rule == "audio_jargon_in_visual_prompt" for i in issues)

    # 2. Adversarial section_target_asl values (NaN, inf, bool, negative) never crash cutter.
    bars = [round(i * 2.0, 3) for i in range(16)]
    beats = [round(i * 0.5, 3) for i in range(64)]
    analysis = Analysis(
        duration=32.0,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=[0.4] * 8 + [0.9] * 8,
        vocal_windows=[TimeSpan(start=0.5, end=31.5)],
        lyric_lines=[
            LyricLine(
                text=f"L{i}",
                section="Verse" if i < 8 else "Chorus",
                start=i * 2.0 + 0.05,
                end=(i + 1) * 2.0 - 0.05,
                timing_source="aligned",
            )
            for i in range(16)
        ],
        cut_features=CutFeatures(
            bar_energy=[0.4] * 8 + [0.9] * 8,
            beat_strength=[0.5] * 64,
            bar_onset_density=[0.5] * 16,
        ),
    )
    bad_asl: dict[str, Any] = {
        "Chorus": float("nan"),
        "Verse": True,
        "Bridge": -3.0,
        "Outro": float("inf"),
    }
    cuts = scored_cutter.scored_cut_points(
        analysis, VideoConfig(cut_mode="scored"), genre_override="pop", section_target_asl=bad_asl
    )
    assert cuts[0] == 0.0 and cuts[-1] == 32.0

    # 3. Stress: 120-shot prop continuity + best_attempt ranking stays fast (< 1.0s).
    prop = PropDesign(id="lantern", name="Brass Lantern", description="Glass lantern.")
    many_shots = [
        _shot(
            f"s{i + 1:03d}",
            i,
            start=i * 2.0,
            end=(i + 1) * 2.0,
            props=["lantern"],
            prop_placements=(
                {"lantern": PropPlacement.RESTING if i % 15 == 8 else PropPlacement.CARRIED}
                if i % 3 != 1
                else {}
            ),
        )
        for i in range(120)
    ]
    big_manifest = _manifest(many_shots, props=[prop])
    t0 = time.perf_counter()
    stats = apply_prop_placement_continuity(big_manifest)
    jumps_after = find_prop_placement_jumps(big_manifest)
    elapsed = time.perf_counter() - t0
    assert stats.blips_stabilized
    assert jumps_after == []
    assert elapsed < 1.0

    # 4. Adversarial beat_motion_bonus (NaN / negative) + negative cutaway variant.
    st = AssetState(
        attempts=[
            _attempt(
                1,
                passed=False,
                score=0.70,
                checks=[
                    CheckResult(
                        name="beat_motion",
                        status=CheckStatus.PASSED,
                        metrics={"z_score": 2.5},
                    )
                ],
            )
        ]
    )
    assert st.best_attempt(beat_motion_bonus=float("nan")) is not None
    assert st.best_attempt(beat_motion_bonus=float("inf")) is not None
    assert st.best_attempt(beat_motion_bonus=-5.0) is not None
    broll = _shot("s999", 0, shot_type=ShotType.BROLL)
    planner.apply_rule_based_cutaway(broll, bible=big_manifest.visual_bible, variant=-5)
    assert broll.spec is not None and broll.spec.still_scene

    # 5. Regression guards from blind peer review:
    # (a) Pre-Chorus before Chorus 1 must NOT shadow Chorus target_asl lookup.
    assert (
        scored_cutter._lookup_section_target_asl(
            "Chorus", {"Pre-Chorus": 3.5, "Post-Chorus": 4.0, "Chorus 1": 1.8}
        )
        == 1.8
    )
    # (b) Alternating A->B->A->B->A placement blips stabilize completely in one pass.
    alt_shots = [
        _shot(
            f"a{i + 1:02d}",
            i,
            start=i * 2.0,
            end=(i + 1) * 2.0,
            props=["lantern"],
            prop_placements={
                "lantern": PropPlacement.RESTING if i % 2 == 1 else PropPlacement.CARRIED
            },
        )
        for i in range(5)
    ]
    alt_manifest = _manifest(alt_shots, props=[prop])
    apply_prop_placement_continuity(alt_manifest)
    assert find_prop_placement_jumps(alt_manifest) == []
    assert all(s.prop_placements["lantern"] is PropPlacement.CARRIED for s in alt_manifest.shots)
    # (c) camera_side="center" suppresses contradictory off-center rule-of-thirds blocking.
    centered_wide = _shot(
        "c01",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        camera_side="center",
        still_scene="Musician stands on weathered planks beside wooden posts.",
    )
    centered_rendered = render_still_prompt(
        resolve_shot_intent(_manifest([centered_wide]), centered_wide, context=ResolveContext())
    )
    assert "rule-of-thirds" not in centered_rendered.lower()
    # (d) STATIC shot does not trigger doorway_parallax audit conflict.
    static_door = _shot(
        "d01",
        camera_move=CameraMove.STATIC,
        motion_action="Pushes steadily through the narrow doorway into the hall.",
    )
    assert (
        prompt_audit.find_motion_hazard_conflicts(
            static_door,
            "motion",
            static_door.motion_prompt,
            static_door.motion_prompt,
            [
                (
                    "doorway_parallax",
                    "doorway_parallax",
                    "Pushes steadily through the narrow doorway",
                )
            ],
        )
        == []
    )
    # (e) Unscored vision_spec hard failure (score=None) stays fatal (not minor nitpick).
    unscored_spec = _attempt(
        1,
        passed=False,
        score=0.80,
        checks=[CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True, score=None)],
    )
    verified_minor = _attempt(
        2,
        passed=False,
        score=0.60,
        checks=[CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.50)],
    )
    assert AssetState(attempts=[unscored_spec, verified_minor]).best_attempt() is verified_minor
