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
    still_prompt: str = "Medium close-up of the traveler from the chest up.",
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
    shots = [_shot(i, sec, inten) for i, (sec, inten) in enumerate(specs)]
    _thin_lipsync(shots, 0.45, allow_action_performance=True)

    # Produces both character-free BROLL punctuation and mouth-locked PERFORMANCE action beats.
    broll_shots = [s for s in shots if s.type is ShotType.BROLL]
    perf_shots = [s for s in shots if s.type is ShotType.PERFORMANCE]
    assert broll_shots
    assert perf_shots
    assert all(s.lock_mouth for s in perf_shots)

    # Pure BROLL cutaways stay bounded rather than replacing every thinned vocal shot.
    total_dur = sum(s.duration for s in shots)
    assert sum(s.duration for s in broll_shots) <= 0.26 * total_dur
    assert singing_share(shots) <= 0.55

    # The 5-shot Chorus (indices 6..10) keeps its hook landing (6) as LIPSYNC while breaking the
    # run with an interior PERFORMANCE action beat; the final sung shot stays LIPSYNC.
    assert shots[6].type is ShotType.LIPSYNC
    assert any(shots[i].type is ShotType.PERFORMANCE for i in range(7, 10))
    assert shots[-1].type is ShotType.LIPSYNC

    # Negative boundary: default allow_action_performance=False never creates PERFORMANCE shots.
    default_shots = [_shot(i, sec, inten) for i, (sec, inten) in enumerate(specs)]
    _thin_lipsync(default_shots, 0.45)
    assert all(s.type is not ShotType.PERFORMANCE for s in default_shots)

    # Negative boundary: max_share=1.0 preserves 100% LIPSYNC even with action performance enabled.
    uncapped = [_shot(i, sec, inten) for i, (sec, inten) in enumerate(specs)]
    _thin_lipsync(uncapped, 1.0, allow_action_performance=True)
    assert all(s.type is ShotType.LIPSYNC for s in uncapped)

    # Negative boundary: sparse-vocal track (only 4 LIPSYNC shots, well under cap) keeps all 4.
    sparse = [_shot(i, "Inst", 0.4, ShotType.PERFORMANCE, Framing.WIDE) for i in range(16)]
    sparse += [_shot(16 + i, "Hook", 0.8, ShotType.LIPSYNC) for i in range(4)]
    _thin_lipsync(sparse, 0.45, allow_action_performance=True)
    assert sum(1 for s in sparse if s.type is ShotType.LIPSYNC) == 4


def test_thin_lipsync_action_performance_respects_duet_singer_floors() -> None:
    specs = [("Chorus: Singer A", 0.9)] * 4 + [("Chorus: Singer B", 0.9)] * 4
    shots = [_shot(i, sec, inten) for i, (sec, inten) in enumerate(specs)]
    singer = {s.id: ("a" if s.section.endswith("A") else "b") for s in shots}
    _thin_lipsync(shots, 0.45, lambda s: singer[s.id], allow_action_performance=True)
    for who in ("a", "b"):
        kept = [s for s in shots if singer[s.id] == who and s.type is ShotType.LIPSYNC]
        assert len(kept) >= 2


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
    assert "mouth relaxed and closed" in motion.lower()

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
    assert "from the chest up" not in shots[1].still_prompt.lower()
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


def test_bible_and_shot_prompts_encode_narrative_staging_and_prop_hygiene() -> None:
    bible_norm = " ".join(prompts.BIBLE_SYSTEM.split()).lower()
    shots_norm = " ".join(prompts.SHOTS_SYSTEM.split()).lower()
    visual_shots_norm = " ".join(prompts.VISUAL_SHOTS_SYSTEM.split()).lower()

    assert "never cross out concrete story locations" in bible_norm
    assert "blocking: character spatial staging" in bible_norm
    assert "honor every distinct story location explicitly requested" in bible_norm
    assert "recurring non-singing story figure, antagonist, or creature" in bible_norm
    assert "exact silhouette geometry" in bible_norm

    assert "strictly honor each section's 'blocking' cue" in shots_norm
    assert "contrast 'performance' clearly against tight camera-facing 'lipsync'" in shots_norm
    assert "large environmental or moving action props" in shots_norm
    assert "lipsync" not in visual_shots_norm
