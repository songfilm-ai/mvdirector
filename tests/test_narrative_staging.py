# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for narrative staging, blocking, and action framing."""

from __future__ import annotations

from typing import Any

from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    SectionBeat,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.planning import planner, prompts
from mvdirector.planning.planner import (
    SectionBeatReply,
    ShotCreative,
    SongInterpretationReply,
    _ask_for_batch,
    _build_interpretation,
    _enforce_framing_readability_and_cuts,
    _thin_lipsync,
    singing_share,
)


def _shot(
    index: int,
    section: str,
    intensity: float,
    kind: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.MEDIUM_CLOSE,
    duration: float = 3.5,
    *,
    setting: str = "Station",
    camera_angle: str = "eye-level",
    camera_side: str = "center",
    lyrics: str = "Running down the platform edge",
    still_prompt: str = "The traveler standing on the station platform.",
    motion_prompt: str = "Gentle push-in.",
) -> Shot:
    start = round(index * duration, 3)
    end = round(start + duration, 3)
    return Shot(
        id=f"s{index + 1:03d}",
        index=index,
        start=start,
        end=end,
        type=kind,
        framing=framing,
        setting=setting,
        section=section,
        intensity=intensity,
        camera_angle=camera_angle,
        camera_side=camera_side,
        lyrics=lyrics,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        audio_slice=AudioSlice(path="a.wav", start=start, end=end, head_handle=0.0),
        num_frames=85,
    )


def test_thin_lipsync_action_performance_unlocks_sung_story_action_and_breaks_long_chorus() -> None:
    specs = [
        ("Verse 1", 0.30),
        ("Verse 1", 0.35),
        ("Verse 1", 0.45),
        ("Verse 1", 0.50),
        ("Pre-Chorus", 0.60),
        ("Pre-Chorus", 0.68),
        ("Chorus", 0.85),
        ("Chorus", 0.88),
        ("Chorus", 0.90),
        ("Chorus", 0.92),
        ("Chorus", 0.95),
        ("Verse 2", 0.40),
        ("Verse 2", 0.58),
        ("Verse 2", 0.64),
        ("Bridge", 0.48),
        ("Bridge", 0.62),
        ("Final Chorus", 0.92),
        ("Final Chorus", 0.96),
        ("Outro", 0.35),
        ("Outro", 0.30),
    ]
    shots = [
        _shot(i, sec, inten, framing=Framing.MEDIUM, camera_angle="")
        for i, (sec, inten) in enumerate(specs)
    ]
    _thin_lipsync(shots, 0.45, allow_action_performance=True)

    # Produces both character-free BROLL punctuation and mouth-locked PERFORMANCE action beats.
    broll_shots = [s for s in shots if s.type is ShotType.BROLL]
    perf_shots = [s for s in shots if s.type is ShotType.PERFORMANCE]
    assert broll_shots
    assert perf_shots
    assert all(s.lock_mouth for s in perf_shots)
    assert all(s.framing is Framing.WIDE for s in perf_shots)

    # Pure BROLL cutaways stay bounded rather than replacing every thinned vocal shot.
    total_dur = sum(s.duration for s in shots)
    assert sum(s.duration for s in broll_shots) <= 0.26 * total_dur
    assert singing_share(shots) <= 0.55

    # The 5-shot Chorus (indices 6..10) keeps its hook landing (6) as LIPSYNC while breaking the
    # run with an interior wide PERFORMANCE action beat; the final sung shot stays LIPSYNC.
    assert shots[6].type is ShotType.LIPSYNC
    assert any(shots[i].type is ShotType.PERFORMANCE for i in range(7, 10))
    assert shots[-1].type is ShotType.LIPSYNC

    # Negative boundary: default allow_action_performance=False never creates PERFORMANCE shots.
    default_shots = [
        _shot(i, sec, inten, framing=Framing.MEDIUM, camera_angle="")
        for i, (sec, inten) in enumerate(specs)
    ]
    _thin_lipsync(default_shots, 0.45)
    assert all(s.type is not ShotType.PERFORMANCE for s in default_shots)

    # Negative boundary: max_share=1.0 preserves 100% LIPSYNC even with action performance enabled.
    uncapped = [
        _shot(i, sec, inten, framing=Framing.MEDIUM, camera_angle="")
        for i, (sec, inten) in enumerate(specs)
    ]
    _thin_lipsync(uncapped, 1.0, allow_action_performance=True)
    assert all(s.type is ShotType.LIPSYNC for s in uncapped)

    # Negative boundary: sparse-vocal track (only 4 LIPSYNC shots, well under cap) keeps all 4.
    sparse = [_shot(i, "Inst", 0.4, ShotType.PERFORMANCE, Framing.WIDE) for i in range(16)]
    sparse += [
        _shot(16 + i, "Hook", 0.8, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle="")
        for i in range(4)
    ]
    _thin_lipsync(sparse, 0.45, allow_action_performance=True)
    assert sum(1 for s in sparse if s.type is ShotType.LIPSYNC) == 4


def test_thin_lipsync_action_performance_respects_duet_singer_floors() -> None:
    specs = [("Chorus: Singer A", 0.9)] * 4 + [("Chorus: Singer B", 0.9)] * 4
    shots = [
        _shot(i, sec, inten, framing=Framing.MEDIUM, camera_angle="")
        for i, (sec, inten) in enumerate(specs)
    ]
    singer = {s.id: ("a" if s.section.endswith("A") else "b") for s in shots}
    _thin_lipsync(shots, 0.45, lambda s: singer[s.id], allow_action_performance=True)
    for who in ("a", "b"):
        kept = [s for s in shots if singer[s.id] == who and s.type is ShotType.LIPSYNC]
        assert len(kept) >= 2


def test_break_long_runs_bypasses_high_vocal_share_and_under_budget_plans() -> None:
    # 1. High-vocal-share (0.95 and exact 0.90 boundary): never force run-breaking PERFORMANCE.
    specs = (
        [("Verse 1", 0.40)] * 5
        + [("Chorus", 0.90)] * 6
        + [("Verse 2", 0.45)] * 5
        + [("Final Chorus", 0.95)] * 4
    )
    for high_cap in (0.90, 0.95):
        shots = [
            _shot(i, sec, inten, framing=Framing.MEDIUM, camera_angle="")
            for i, (sec, inten) in enumerate(specs)
        ]
        _thin_lipsync(shots, high_cap, allow_action_performance=True)
        # Chorus runs stay 100% LIPSYNC with zero mouth-locked PERFORMANCE inserts.
        chorus_shots = [s for s in shots if "Chorus" in (s.section or "")]
        assert all(s.type is ShotType.LIPSYNC and not s.lock_mouth for s in chorus_shots)
        assert all(s.type is not ShotType.PERFORMANCE for s in shots)

    # 2. Under-budget (excess <= 0): 5-shot chorus & 5-shot verse runs remain 100% LIPSYNC.
    under_budget = (
        [_shot(i, "Intro", 0.25, ShotType.BROLL, Framing.WIDE, lyrics="") for i in range(6)]
        + [
            _shot(6 + i, "Verse 1", 0.45, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle="")
            for i in range(5)
        ]
        + [
            _shot(11 + i, "Chorus", 0.90, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle="")
            for i in range(5)
        ]
        + [_shot(16 + i, "Outro", 0.25, ShotType.BROLL, Framing.WIDE, lyrics="") for i in range(4)]
    )
    # 10/20 = 0.50 sung share; both exact 0.50 and generous 0.65 caps have excess <= 0.
    for cap in (0.50, 0.65):
        probe = [s.model_copy(deep=True) for s in under_budget]
        _thin_lipsync(probe, cap, allow_action_performance=True)
        assert sum(1 for s in probe if s.type is ShotType.LIPSYNC) == 10
        assert all(not s.lock_mouth for s in probe)

    # 3. Stops run-breaking as soon as excess drops to <= 0 (does not break a second run).
    two_choruses = (
        [_shot(i, "Intro", 0.25, ShotType.BROLL, Framing.WIDE, lyrics="") for i in range(4)]
        + [
            _shot(4 + i, "Chorus 1", 0.90, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle="")
            for i in range(5)
        ]
        + [_shot(9, "Interlude", 0.30, ShotType.BROLL, Framing.WIDE, lyrics="")]
        + [
            _shot(10 + i, "Chorus 2", 0.92, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle="")
            for i in range(5)
        ]
        + [_shot(15, "Outro", 0.25, ShotType.BROLL, Framing.WIDE, lyrics="")]
    )
    # 10/16 sung = 0.625; cap=0.5625 -> excess is exactly 1 shot (9/16).
    _thin_lipsync(two_choruses, 9 / 16, allow_action_performance=True)
    perf_in_c1 = [s for s in two_choruses[4:9] if s.type is ShotType.PERFORMANCE]
    perf_in_c2 = [s for s in two_choruses[10:15] if s.type is ShotType.PERFORMANCE]
    assert len(perf_in_c1) == 1
    assert len(perf_in_c2) == 0


def test_break_long_runs_protects_chorus_drops_and_frontal_closeups() -> None:
    from mvdirector.models import FaceVisibilityMode, ShotSpec

    # 1. Cross-section run where idx+2 lands directly on a Chorus / Beat Drop / Japanese hook:
    #    chorus drop is NEVER locked even under a tight cap.
    for drop_name in ("Chorus", "Final Chorus", "Chorus Drop", "Beat Drop", "サビ"):
        cross_run = [
            _shot(0, "Verse 1", 0.40, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle=""),
            _shot(1, "Verse 1", 0.45, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle=""),
            _shot(2, drop_name, 0.92, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle=""),
            _shot(3, drop_name, 0.90, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle=""),
            _shot(4, drop_name, 0.88, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle=""),
            _shot(5, "Outro", 0.40, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle=""),
        ]
        # Force Verse 1 shots to user_locked_type so Step 2 leaves the cross-section run intact
        # and Step 3 (_break_long_runs(hooks_only=False)) hits pick = idx + 2 = drop shot!
        cross_run[0].user_locked_type = True
        cross_run[1].user_locked_type = True
        _thin_lipsync(cross_run, 0.45, allow_action_performance=True)
        assert cross_run[2].type is ShotType.LIPSYNC, drop_name
        assert cross_run[2].lock_mouth is False, drop_name

    # Chorus with a non-vocal BROLL pickup before the first sung chorus drop shot.
    pickup_run = [
        _shot(0, "Chorus", 0.70, ShotType.BROLL, Framing.WIDE, lyrics=""),
        _shot(1, "Chorus", 0.92, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle=""),
        _shot(2, "Chorus", 0.90, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle=""),
        _shot(3, "Chorus", 0.88, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle=""),
        _shot(4, "Chorus", 0.85, ShotType.LIPSYNC, Framing.MEDIUM, camera_angle=""),
    ]
    _thin_lipsync(pickup_run, 0.45, allow_action_performance=True)
    assert pickup_run[1].type is ShotType.LIPSYNC
    assert pickup_run[1].lock_mouth is False

    # 2. Frontal close_up and medium_close vocal shots (typed ShotSpec and legacy framing)
    #    are never mouth-locked by _break_long_runs; non-frontal shots remain eligible.
    frontal_chorus = [
        _shot(i, "Chorus", 0.90, ShotType.LIPSYNC, Framing.CLOSE_UP, camera_angle="eye-level")
        for i in range(6)
    ]
    for s in frontal_chorus:
        s.spec = ShotSpec(framing=Framing.CLOSE_UP, face_visibility=FaceVisibilityMode.FRONTAL)
    _thin_lipsync(frontal_chorus, 0.45, allow_action_performance=True)
    assert all(s.type is ShotType.LIPSYNC and not s.lock_mouth for s in frontal_chorus)

    frontal_mc = [
        _shot(i, "Chorus", 0.90, ShotType.LIPSYNC, Framing.MEDIUM_CLOSE, camera_angle="eye-level")
        for i in range(6)
    ]
    _thin_lipsync(frontal_mc, 0.45, allow_action_performance=True)
    assert all(s.type is ShotType.LIPSYNC and not s.lock_mouth for s in frontal_mc)

    # Negative boundary: non-frontal profile medium_close interior shot IS eligible for action
    # performance conversion (and keeps non-frontal staging).
    mixed_vis = [
        _shot(i, "Chorus", 0.90, ShotType.LIPSYNC, Framing.MEDIUM_CLOSE, camera_angle="eye-level")
        for i in range(5)
    ]
    mixed_vis[2].spec = ShotSpec(
        framing=Framing.MEDIUM_CLOSE, face_visibility=FaceVisibilityMode.PROFILE
    )
    _thin_lipsync(mixed_vis, 0.45, allow_action_performance=True)
    assert mixed_vis[2].type is ShotType.PERFORMANCE
    assert mixed_vis[2].lock_mouth is True
    assert mixed_vis[2].spec.face_visibility is FaceVisibilityMode.PROFILE


def test_hybrid_plans_confine_auto_performance_to_wide_or_non_frontal_end_to_end() -> None:
    from mvdirector.config import PlanningConfig, ProjectConfig
    from mvdirector.models import (
        Analysis,
        FaceVisibilityMode,
        LyricLine,
        TimeSpan,
        VideoStyle,
    )

    bars = [i * 2.0 for i in range(32)]
    bar_intensity = [0.40] * 12 + [0.90] * 12 + [0.45] * 8
    analysis = Analysis(
        duration=64.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(128)],
        bars=bars,
        bar_intensity=bar_intensity,
        vocal_windows=[TimeSpan(start=0.0, end=64.0)],
        lyric_lines=[
            LyricLine(
                text=f"Verse line {i}",
                start=i * 4.0,
                end=(i + 1) * 4.0,
                section="Verse 1",
            )
            for i in range(6)
        ]
        + [
            LyricLine(
                text=f"Chorus hook {i}",
                start=24.0 + i * 4.0,
                end=28.0 + i * 4.0,
                section="Chorus",
            )
            for i in range(6)
        ]
        + [
            LyricLine(
                text=f"Verse two {i}",
                start=48.0 + i * 4.0,
                end=52.0 + i * 4.0,
                section="Verse 2",
            )
            for i in range(4)
        ],
    )

    # Hybrid plans (0.35, 0.50, 0.70): every automatic lock_mouth PERFORMANCE shot is wide or
    # non-frontal (never frontal close_up/medium_close), and chorus drop stays LIPSYNC.
    for cap in (0.35, 0.50, 0.70):
        cfg = ProjectConfig(
            planning=PlanningConfig(video_style=VideoStyle.LIPSYNC, max_lipsync_share=cap)
        )
        manifest = planner.build_manifest(cfg, analysis, lyrics_text="", style_text="", llm=None)
        chorus_shots = [s for s in manifest.shots if s.section == "Chorus"]
        assert chorus_shots and chorus_shots[0].type is ShotType.LIPSYNC
        assert chorus_shots[0].lock_mouth is False
        for s in manifest.shots:
            if s.type is ShotType.PERFORMANCE and s.lock_mouth:
                assert s.spec is not None
                is_frontal_tight = (
                    s.spec.framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
                    and s.spec.face_visibility is FaceVisibilityMode.FRONTAL
                )
                assert not is_frontal_tight, (cap, s.id, s.spec.framing, s.spec.face_visibility)

    # High-vocal-share (0.95): chorus stays 100% LIPSYNC with zero forced PERFORMANCE inserts.
    cfg_high = ProjectConfig(
        planning=PlanningConfig(video_style=VideoStyle.LIPSYNC, max_lipsync_share=0.95)
    )
    m_high = planner.build_manifest(cfg_high, analysis, lyrics_text="", style_text="", llm=None)
    chorus_high = [s for s in m_high.shots if s.section == "Chorus"]
    assert chorus_high and all(s.type is ShotType.LIPSYNC and not s.lock_mouth for s in chorus_high)

    # LLM creative guard: frontal close_up on lock_mouth PERFORMANCE in a lipsync plan is confined
    # to wide/non-frontal, while pure narrative (has_other_lipsync=False) keeps tight close-up.
    cast = {"lead": Character(name="Lead", appearance="singer")}
    auto_perf = _shot(
        0, "Chorus", 0.90, ShotType.PERFORMANCE, Framing.WIDE, lyrics="Soaring chorus line"
    )
    auto_perf.lock_mouth = True
    frontal_cu = ShotCreative(
        id=auto_perf.id,
        type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        face_visibility=FaceVisibilityMode.FRONTAL,
        setting="Stage",
        still_scene="Lead stands quietly under warm stage lights.",
        motion_action="Lead shifts weight gently.",
    )
    planner._apply_creative(
        auto_perf, frontal_cu, VisualBible(), characters=cast, has_other_lipsync=True
    )
    assert auto_perf.framing is Framing.WIDE
    assert auto_perf.spec is not None
    assert auto_perf.spec.face_visibility is FaceVisibilityMode.THREE_QUARTER

    # Non-frontal profile close-up on lock_mouth PERFORMANCE is preserved as non-frontal framing.
    profile_perf = _shot(
        1, "Chorus", 0.90, ShotType.PERFORMANCE, Framing.WIDE, lyrics="Soaring chorus line"
    )
    profile_perf.lock_mouth = True
    profile_cu = frontal_cu.model_copy(
        update={"id": profile_perf.id, "face_visibility": FaceVisibilityMode.PROFILE}
    )
    planner._apply_creative(
        profile_perf, profile_cu, VisualBible(), characters=cast, has_other_lipsync=True
    )
    assert profile_perf.framing is Framing.CLOSE_UP
    assert profile_perf.spec is not None
    assert profile_perf.spec.face_visibility is FaceVisibilityMode.PROFILE

    # Pure narrative (has_other_lipsync=False) preserves frontal close-up reaction shots.
    narr_perf = _shot(
        2, "Verse 1", 0.40, ShotType.PERFORMANCE, Framing.CLOSE_UP, lyrics="Quiet verse line"
    )
    narr_perf.lock_mouth = True
    narr_cu = frontal_cu.model_copy(update={"id": narr_perf.id})
    planner._apply_creative(
        narr_perf, narr_cu, VisualBible(), characters=cast, has_other_lipsync=False
    )
    assert narr_perf.framing is Framing.CLOSE_UP
    assert narr_perf.spec is not None
    assert narr_perf.spec.face_visibility is FaceVisibilityMode.FRONTAL

    # Post-direction vocal-overlap mouth-lock guard: a lyric-less PERFORMANCE shot overlapping
    # brief vocals in a lipsync plan cannot remain a frontal close-up once lock_mouth is enabled.
    import re as _re

    from mvdirector.config import VideoConfig

    overlap_analysis = Analysis(
        duration=32.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(64)],
        bars=[i * 2.0 for i in range(16)],
        bar_intensity=[0.5] * 16,
        vocal_windows=[TimeSpan(start=0.0, end=8.0), TimeSpan(start=8.0, end=8.6)],
        lyric_lines=[LyricLine(text="Chorus line", start=0.0, end=8.0, section="Chorus")],
    )

    class _FrontalPerfLLM:
        def complete_json(self, *, system: str, content: list[Any], schema: Any, **kwargs: Any):
            del system, kwargs
            if schema.__name__ == "ShotBatchReply":
                text = "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
                ids = _re.findall(r"- id=(s\d+)", text)
                return schema.model_validate(
                    {
                        "shots": [
                            {
                                "id": sid,
                                "type": "performance",
                                "framing": "close_up",
                                "face_visibility": "frontal",
                                "setting": "Stage",
                                "still_scene": "Lead stands quietly under stage light.",
                                "motion_action": "Lead breathes steadily.",
                            }
                            for sid in ids
                        ]
                    }
                )
            return schema.model_validate({})

    m_overlap = Manifest(
        title="OverlapGuard",
        duration=32.0,
        fps=24,
        character=Character(name="Lead", appearance="singer"),
        visual_bible=VisualBible(style="35mm film", settings=[]),
    )
    cfg_overlap = ProjectConfig(
        planning=PlanningConfig(video_style=VideoStyle.LIPSYNC, max_lipsync_share=0.50),
        video=VideoConfig(min_clip_seconds=3.0, max_clip_seconds=4.0),
    )
    res_overlap = planner.direct_manifest_shots(
        m_overlap,
        cfg_overlap,
        overlap_analysis,
        "",
        "",
        _FrontalPerfLLM(),  # type: ignore[arg-type]
    )
    locked_perfs = [s for s in res_overlap.shots if s.type is ShotType.PERFORMANCE and s.lock_mouth]
    assert locked_perfs
    for s in locked_perfs:
        assert not planner._is_frontal_tight_vocal_shot(s), (s.id, s.framing, s.spec)


def test_post_direction_guards_and_non_frontal_predicates_preserve_confinement() -> None:
    import re as _re

    from mvdirector.config import PlanningConfig, ProjectConfig, VideoConfig
    from mvdirector.models import (
        Analysis,
        CameraAnglePreset,
        FaceVisibilityMode,
        LyricLine,
        ShotSpec,
        SongInterpretation,
        TimeSpan,
        VideoStyle,
    )

    # 1. Partial ShotSpec (framing=None / face_visibility=None) and OTS/overhead staging.
    partial_cu = _shot(0, "Chorus", 0.9, ShotType.LIPSYNC, Framing.CLOSE_UP, camera_angle="")
    partial_cu.spec = ShotSpec(face_visibility=FaceVisibilityMode.FRONTAL)
    assert planner._is_frontal_tight_vocal_shot(partial_cu) is True

    partial_profile = _shot(
        1, "Chorus", 0.9, ShotType.LIPSYNC, Framing.MEDIUM_CLOSE, camera_angle="side profile"
    )
    partial_profile.spec = ShotSpec(framing=Framing.MEDIUM_CLOSE, face_visibility=None)
    assert planner._is_non_frontal_shot(partial_profile) is True
    assert planner._is_frontal_tight_vocal_shot(partial_profile) is False

    ots_cu = _shot(
        2, "Chorus", 0.85, ShotType.PERFORMANCE, Framing.CLOSE_UP, camera_angle="over_the_shoulder"
    )
    ots_cu.ots_shoulder = "left"
    ots_cu.spec = ShotSpec(
        framing=Framing.CLOSE_UP,
        camera_angle=CameraAnglePreset.OVER_THE_SHOULDER,
        face_visibility=FaceVisibilityMode.FRONTAL,
    )
    assert planner._is_non_frontal_shot(ots_cu) is True
    assert planner._is_frontal_tight_vocal_shot(ots_cu) is False

    overhead_cu = _shot(
        3, "Chorus", 0.85, ShotType.PERFORMANCE, Framing.CLOSE_UP, camera_angle="overhead"
    )
    overhead_cu.spec = ShotSpec(
        framing=Framing.CLOSE_UP,
        camera_angle=CameraAnglePreset.OVERHEAD,
        face_visibility=FaceVisibilityMode.FRONTAL,
    )
    assert planner._is_non_frontal_shot(overhead_cu) is True

    short_none_fv = _shot(4, "Verse 1", 0.7, ShotType.LIPSYNC, Framing.MEDIUM, duration=1.2)
    short_none_fv.spec = ShotSpec(framing=Framing.MEDIUM, face_visibility=None)
    planner._confine_auto_performance_framing(short_none_fv)
    assert short_none_fv.framing is Framing.MEDIUM
    assert short_none_fv.spec is not None
    assert short_none_fv.spec.face_visibility is FaceVisibilityMode.THREE_QUARTER

    # 2. Rule-based fallback preserves coverage_group framing while keeping non-frontal visibility.
    cov_perf = _shot(5, "Chorus", 0.9, ShotType.PERFORMANCE, Framing.CLOSE_UP)
    cov_perf.lock_mouth = True
    cov_perf.coverage_group = "cov_001"
    planner._apply_rule_based(cov_perf)
    assert cov_perf.framing is Framing.CLOSE_UP
    assert cov_perf.spec is not None
    assert cov_perf.spec.face_visibility is FaceVisibilityMode.THREE_QUARTER

    # 3. _apply_creative post-reconciler guard: if facial micro-details tighten wide -> medium_close
    #    on a hybrid lock_mouth PERFORMANCE shot, shift face_visibility to THREE_QUARTER.
    cast = {"lead": Character(name="Lead", appearance="singer")}
    reconcile_perf = _shot(
        6, "Chorus", 0.85, ShotType.PERFORMANCE, Framing.WIDE, lyrics="Running through rain"
    )
    reconcile_perf.lock_mouth = True
    reconcile_creative = ShotCreative(
        id=reconcile_perf.id,
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        face_visibility=FaceVisibilityMode.FRONTAL,
        setting="Platform",
        still_scene="Their face centered in warm light, silver earrings catching amber glow.",
        motion_action="Lead holds still as light shifts.",
    )
    planner._apply_creative(
        reconcile_perf, reconcile_creative, VisualBible(), characters=cast, has_other_lipsync=True
    )
    assert reconcile_perf.framing is Framing.MEDIUM_CLOSE
    assert reconcile_perf.spec is not None
    assert reconcile_perf.spec.face_visibility is FaceVisibilityMode.THREE_QUARTER
    assert not planner._is_frontal_tight_vocal_shot(reconcile_perf)

    # Pure narrative keeps frontal tight reaction close-up even after reconciler tightening.
    narr_reconcile = _shot(
        7, "Verse 1", 0.40, ShotType.PERFORMANCE, Framing.WIDE, lyrics="Quiet reflection"
    )
    narr_reconcile.lock_mouth = True
    planner._apply_creative(
        narr_reconcile,
        reconcile_creative.model_copy(update={"id": narr_reconcile.id}),
        VisualBible(),
        characters=cast,
        has_other_lipsync=False,
    )
    assert narr_reconcile.framing is Framing.MEDIUM_CLOSE
    assert narr_reconcile.spec is not None
    assert narr_reconcile.spec.face_visibility is FaceVisibilityMode.FRONTAL

    # 4. _enforce_framing_readability_and_cuts:
    #    - Step 1 (<1.5s WIDE) tightens hybrid frontal lock_mouth PERFORMANCE to
    #      MEDIUM+THREE_QUARTER while pure narrative still tightens to MEDIUM_CLOSE.
    #    - Step 2 (jump-cut breaker) never steps frontal MEDIUM lock_mouth PERFORMANCE
    #      tighter to MEDIUM_CLOSE.
    hybrid_reads = [
        _shot(0, "Chorus", 0.85, ShotType.LIPSYNC, Framing.CLOSE_UP, duration=3.0),
        _shot(
            1,
            "Chorus",
            0.85,
            ShotType.PERFORMANCE,
            Framing.WIDE,
            duration=1.2,
            camera_angle="eye-level",
        ),
        _shot(
            2,
            "Chorus",
            0.85,
            ShotType.PERFORMANCE,
            Framing.MEDIUM,
            duration=3.0,
            camera_angle="low angle",
            camera_side="center",
        ),
        _shot(
            3,
            "Chorus",
            0.85,
            ShotType.PERFORMANCE,
            Framing.MEDIUM,
            duration=3.0,
            camera_angle="low angle",
            camera_side="center",
        ),
        _shot(
            4,
            "Chorus",
            0.85,
            ShotType.PERFORMANCE,
            Framing.WIDE,
            duration=3.0,
            camera_angle="high angle",
            camera_side="left",
        ),
    ]
    for s in hybrid_reads[1:]:
        s.lock_mouth = True
    hybrid_reads[1].spec = ShotSpec(
        framing=Framing.WIDE, face_visibility=FaceVisibilityMode.FRONTAL
    )
    hybrid_reads[2].spec = ShotSpec(
        framing=Framing.MEDIUM, face_visibility=FaceVisibilityMode.FRONTAL
    )
    hybrid_reads[3].spec = ShotSpec(
        framing=Framing.MEDIUM, face_visibility=FaceVisibilityMode.FRONTAL
    )
    hybrid_reads[3].start = hybrid_reads[2].end
    hybrid_reads[3].end = hybrid_reads[3].start + 3.0
    _enforce_framing_readability_and_cuts(hybrid_reads, Framing.MEDIUM_CLOSE)
    assert hybrid_reads[1].framing is Framing.MEDIUM
    assert hybrid_reads[1].spec is not None
    assert hybrid_reads[1].spec.face_visibility is FaceVisibilityMode.THREE_QUARTER
    assert not planner._is_frontal_tight_vocal_shot(hybrid_reads[3])

    narr_short = [
        _shot(
            0,
            "Verse 1",
            0.60,
            ShotType.PERFORMANCE,
            Framing.WIDE,
            duration=1.2,
            camera_angle="eye-level",
        )
    ]
    narr_short[0].lock_mouth = True
    narr_short[0].spec = ShotSpec(framing=Framing.WIDE, face_visibility=FaceVisibilityMode.FRONTAL)
    _enforce_framing_readability_and_cuts(narr_short, Framing.MEDIUM_CLOSE)
    assert narr_short[0].framing is Framing.MEDIUM_CLOSE

    # 5. End-to-end direct_manifest_shots: obedient LLM returning wide+frontal on lock_mouth
    #    PERFORMANCE must not be re-tightened to frontal close_up/medium_close by Doc-2
    #    section scale progression or anchor-line hero tightening.
    bars = [i * 2.0 for i in range(24)]
    analysis_e2e = Analysis(
        duration=48.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(96)],
        bars=bars,
        bar_intensity=[0.4] * 8 + [0.9] * 12 + [0.4] * 4,
        vocal_windows=[TimeSpan(start=0.0, end=48.0)],
        lyric_lines=[
            LyricLine(text=f"Verse {i}", start=i * 4.0, end=(i + 1) * 4.0, section="Verse 1")
            for i in range(4)
        ]
        + [
            LyricLine(
                text=f"Chorus hook {i}",
                start=16.0 + i * 4.0,
                end=20.0 + i * 4.0,
                section="Chorus",
            )
            for i in range(6)
        ]
        + [
            LyricLine(
                text=f"Outro {i}",
                start=40.0 + i * 4.0,
                end=44.0 + i * 4.0,
                section="Outro",
            )
            for i in range(2)
        ],
    )

    class _ObedientWideLLM:
        def complete_json(self, *, system: str, content: list[Any], schema: Any, **kwargs: Any):
            del system, kwargs
            if schema.__name__ != "ShotBatchReply":
                return schema.model_validate({})
            text = "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
            out_shots = []
            for line in text.splitlines():
                m = _re.search(r"- id=(s\d+).*type=(\w+)", line)
                if not m:
                    continue
                sid, stype = m.group(1), m.group(2)
                if stype == "performance":
                    out_shots.append(
                        {
                            "id": sid,
                            "type": "performance",
                            "framing": "wide",
                            "face_visibility": "frontal",
                            "setting": "Stage",
                            "still_scene": "Lead walks across the lit stage.",
                            "motion_action": "Lead crosses the floor smoothly.",
                        }
                    )
                elif stype == "lipsync":
                    out_shots.append(
                        {
                            "id": sid,
                            "type": "lipsync",
                            "framing": "medium_close",
                            "face_visibility": "frontal",
                            "setting": "Stage",
                            "still_scene": "Lead stands in warm stage light.",
                            "motion_action": "Lead sings with expressive poise.",
                        }
                    )
                else:
                    out_shots.append(
                        {
                            "id": sid,
                            "type": "broll",
                            "framing": "wide",
                            "face_visibility": "none",
                            "setting": "Stage",
                            "still_scene": "Empty stage floor bathed in warm light.",
                            "motion_action": "Light beams drift across empty floor.",
                        }
                    )
            return schema.model_validate({"shots": out_shots})

    bible_e2e = VisualBible(
        style="35mm film",
        interpretation=SongInterpretation(
            anchor_lines=["Chorus hook 2"],
            section_beats=[
                SectionBeat(
                    section="Chorus",
                    shot_scale_progression=[Framing.WIDE, Framing.MEDIUM_CLOSE, Framing.CLOSE_UP],
                )
            ],
        ),
    )
    m_e2e = Manifest(
        title="Doc2Confinement",
        duration=48.0,
        fps=24,
        character=Character(name="Lead", appearance="singer"),
        visual_bible=bible_e2e,
    )
    cfg_e2e = ProjectConfig(
        planning=PlanningConfig(video_style=VideoStyle.LIPSYNC, max_lipsync_share=0.50),
        video=VideoConfig(min_clip_seconds=3.5, max_clip_seconds=4.5),
    )
    res_e2e = planner.direct_manifest_shots(
        m_e2e,
        cfg_e2e,
        analysis_e2e,
        "",
        "",
        _ObedientWideLLM(),  # type: ignore[arg-type]
    )
    locked_e2e = [s for s in res_e2e.shots if s.type is ShotType.PERFORMANCE and s.lock_mouth]
    assert locked_e2e
    for s in locked_e2e:
        assert not planner._is_frontal_tight_vocal_shot(s), (s.id, s.framing, s.spec)


def test_apply_creative_locks_mouth_on_sung_performance_shots_only() -> None:
    cast = {"traveler": Character(name="Traveler", appearance="20s courier")}
    sung_perf = _shot(
        0, "Chorus", 0.85, kind=ShotType.PERFORMANCE, lyrics="Chasing the midnight express"
    )
    creative = ShotCreative(
        id=sung_perf.id,
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        setting="Station",
        still_prompt="Wide shot of the Traveler sprinting across a sunlit station concourse.",
        motion_prompt="Dynamic lateral tracking shot following the sprint.",
    )
    planner._apply_creative(sung_perf, creative, VisualBible(), characters=cast)
    assert sung_perf.type is ShotType.PERFORMANCE
    assert sung_perf.lock_mouth is True

    manifest = Manifest(
        title="Action Test",
        duration=4.0,
        fps=24,
        character=cast["traveler"],
        shots=[sung_perf],
    )
    motion = prompts.compose_motion_prompt(manifest, sung_perf)
    assert "mouth remains closed; no singing" in motion.lower()

    # Instrumental performance shot with no lyrics leaves lock_mouth False.
    inst_perf = _shot(1, "Intro", 0.4, kind=ShotType.PERFORMANCE, lyrics="")
    creative_inst = creative.model_copy(update={"id": inst_perf.id})
    planner._apply_creative(inst_perf, creative_inst, VisualBible(), characters=cast)
    assert inst_perf.lock_mouth is False


def test_enforce_framing_widens_boxed_performance_shots_and_reconciles_prompts() -> None:
    shots = [
        _shot(0, "Chorus", 0.8, ShotType.LIPSYNC, Framing.MEDIUM_CLOSE, duration=3.0),
        _shot(
            1,
            "Chorus",
            0.85,
            ShotType.PERFORMANCE,
            Framing.MEDIUM_CLOSE,
            duration=3.2,
            camera_angle="low three-quarter",
            camera_side="left",
            still_prompt="Medium close-up of the traveler from the chest up gripping a rail.",
        ),
        _shot(2, "Chorus", 0.85, ShotType.LIPSYNC, Framing.CLOSE_UP, duration=3.0),
    ]
    _enforce_framing_readability_and_cuts(shots, Framing.MEDIUM_CLOSE)
    assert shots[0].framing is Framing.MEDIUM_CLOSE
    assert shots[1].framing is Framing.WIDE
    assert shots[1].spec is not None and shots[1].spec.framing is Framing.WIDE
    from mvdirector.models import Manifest
    from mvdirector.planning import prompts

    rendered_wide = prompts.compose_still_prompt(
        Manifest(title="T", duration=10.0, fps=24, shots=shots), shots[1]
    )
    assert rendered_wide.startswith("Wide shot")
    assert "from the chest up" not in rendered_wide.lower()
    assert shots[2].framing is Framing.CLOSE_UP

    # Calm ballad performance beat (intensity < 0.45) steps gently to MEDIUM rather than WIDE.
    calm_ballad = [
        _shot(0, "Verse 1", 0.25, ShotType.LIPSYNC, Framing.CLOSE_UP, duration=3.5),
        _shot(
            1,
            "Verse 1",
            0.25,
            ShotType.PERFORMANCE,
            Framing.MEDIUM_CLOSE,
            duration=3.5,
            camera_angle="side three-quarter",
            camera_side="left",
            still_prompt="Medium close-up of the pianist from the chest up by a window.",
        ),
        _shot(2, "Verse 1", 0.30, ShotType.LIPSYNC, Framing.CLOSE_UP, duration=3.5),
    ]
    _enforce_framing_readability_and_cuts(calm_ballad, Framing.MEDIUM_CLOSE)
    assert calm_ballad[1].framing is Framing.MEDIUM

    # Negative boundary: pure narrative video (no LIPSYNC shots) keeps tight performance shots.
    narrative_only = [
        _shot(0, "Verse 1", 0.4, ShotType.PERFORMANCE, Framing.CLOSE_UP, duration=3.0),
        _shot(
            1,
            "Verse 1",
            0.4,
            ShotType.PERFORMANCE,
            Framing.MEDIUM_CLOSE,
            duration=3.2,
            camera_angle="low three-quarter",
            camera_side="right",
        ),
        _shot(2, "Verse 1", 0.4, ShotType.PERFORMANCE, Framing.CLOSE_UP, duration=3.0),
    ]
    _enforce_framing_readability_and_cuts(narrative_only, Framing.MEDIUM_CLOSE)
    assert narrative_only[1].framing is Framing.MEDIUM_CLOSE

    # Negative boundary: minimal stub shots with empty camera_angle are untouched.
    stub_shots = [
        _shot(0, "Chorus", 0.8, ShotType.LIPSYNC, Framing.MEDIUM_CLOSE, camera_angle=""),
        _shot(1, "Chorus", 0.85, ShotType.PERFORMANCE, Framing.MEDIUM_CLOSE, camera_angle=""),
        _shot(2, "Chorus", 0.85, ShotType.LIPSYNC, Framing.CLOSE_UP, camera_angle=""),
    ]
    _enforce_framing_readability_and_cuts(stub_shots, Framing.MEDIUM_CLOSE)
    assert stub_shots[1].framing is Framing.MEDIUM_CLOSE

    # Negative boundary: non-boxed tight PERFORMANCE shot flanked by WIDE and MEDIUM is skipped
    # rather than widened into an accidental same-framing jump cut.
    flanked = [
        _shot(0, "V1", 0.7, ShotType.LIPSYNC, Framing.MEDIUM_CLOSE, duration=3.0),
        _shot(1, "V1", 0.7, ShotType.PERFORMANCE, Framing.WIDE, duration=3.0),
        _shot(2, "V1", 0.7, ShotType.PERFORMANCE, Framing.MEDIUM_CLOSE, duration=3.0),
        _shot(3, "V1", 0.7, ShotType.PERFORMANCE, Framing.MEDIUM, duration=3.0),
        _shot(4, "V1", 0.7, ShotType.PERFORMANCE, Framing.CLOSE_UP, duration=3.0),
        _shot(5, "V1", 0.7, ShotType.PERFORMANCE, Framing.CLOSE_UP, duration=3.0),
    ]
    _enforce_framing_readability_and_cuts(flanked, Framing.MEDIUM_CLOSE)
    assert flanked[2].framing is Framing.MEDIUM_CLOSE


def test_section_beat_blocking_round_trips_and_surfaces_in_shot_batch_prompt() -> None:
    # Backward compatibility: older manifests without 'blocking' deserialize cleanly.
    legacy = SectionBeat.model_validate({"section": "Verse 1", "emotion": "quiet"})
    assert legacy.blocking == ""

    raw = SongInterpretationReply(
        meaning="A journey to reunite across a fractured city.",
        tone="urgent and hopeful",
        section_beats=[
            SectionBeatReply(
                section="Chorus",
                emotion="determined",
                visual_beat="Protagonist hurries along a rain-slicked train platform.",
                blocking=(
                    "Protagonist alone on platform A; companion watches from across the tracks."
                ),
                camera_energy="handheld tracking",
            ),
            SectionBeatReply(section="Outro", blocking=None),  # type: ignore[arg-type]
        ],
    )
    interp = _build_interpretation(raw)
    assert interp is not None
    assert interp.section_beats[0].blocking.startswith("Protagonist alone")
    assert interp.section_beats[1].blocking == ""

    captured: list[str] = []

    class _StubLLM:
        def complete_json(self, system: str, content: list[Any], schema: Any) -> Any:
            del system
            captured.append(" ".join(str(p.get("text", "")) for p in content))
            return schema.model_validate({"shots": []})

    shot = _shot(0, "Chorus", 0.9, ShotType.LIPSYNC)
    manifest = Manifest(
        title="Blocking Test",
        duration=4.0,
        fps=24,
        character=Character(name="Lead", appearance="20s singer"),
        visual_bible=VisualBible(interpretation=interp),
        shots=[shot],
    )
    _ask_for_batch(
        manifest,
        [shot],
        offset=0,
        current_wardrobe=None,
        cast_wardrobes=None,
        llm=_StubLLM(),  # type: ignore[arg-type]
    )
    assert len(captured) == 1
    expected = (
        "blocking: Protagonist alone on platform A; companion watches from across the tracks."
    )
    assert expected in captured[0]
