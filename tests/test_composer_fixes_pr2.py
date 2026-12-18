# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Synthetic regression and boundary tests for composer fixes (#5, #6, #7, #8, #9)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.config import ProjectConfig
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    Analysis,
    AudioSlice,
    Character,
    Framing,
    LyricLine,
    Manifest,
    ReferenceSet,
    SetDesign,
    Shot,
    ShotType,
    TimeSpan,
    VideoRole,
    VisualBible,
    VocalTurn,
    WardrobeState,
)
from mvdirector.planning import planner, prompts
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy
from tests.conftest import FakeComfy
from tests.test_pipeline import ScriptedGate


def _make_shot(
    *,
    shot_id: str = "s001",
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    start: float = 0.0,
    end: float = 4.0,
    lyrics: str = "",
    still_prompt: str = "Medium shot of a performer standing near a rain-streaked window.",
    motion_prompt: str = "Gentle breathing as rain slides down the glass.",
    lock_mouth: bool = False,
    character: str | None = "lead",
    characters: list[str] | None = None,
    singers: list[str] | None = None,
    wardrobe: str | None = "main",
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=end,
        num_frames=max(25, int(round((end - start) * 24))),
        type=shot_type,
        framing=framing,
        setting="Studio",
        lyrics=lyrics,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        lock_mouth=lock_mouth,
        character=character if shot_type.shows_singer else None,
        characters=list(characters) if characters is not None else [],
        singers=list(singers)
        if singers is not None
        else (["lead"] if shot_type is ShotType.LIPSYNC else []),
        wardrobe=wardrobe if shot_type.shows_singer else None,
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav", start=start, end=end, head_handle=0.0
        ),
    )


def _make_manifest(
    shots: list[Shot],
    *,
    characters: dict[str, Character] | None = None,
    style: str = "cinematic 35mm naturalistic film photography",
) -> Manifest:
    return Manifest(
        title="Synthetic Track",
        duration=60.0,
        fps=24,
        visual_bible=VisualBible(
            style=style,
            palette="slate gray and warm tungsten",
            lighting="soft window key light",
            settings=[SetDesign(name="Studio", description="Quiet loft room with tall windows.")],
        ),
        characters=characters
        if characters is not None
        else {
            "lead": Character(
                name="Nadia",
                appearance=(
                    "Woman in her late twenties with dark wavy hair, warm brown eyes, "
                    "sharp jawline, and light freckles across her nose."
                ),
                wardrobe=[
                    WardrobeState(
                        id="main",
                        description=(
                            "Tailored navy wool jacket over a crisp ivory collared shirt with "
                            "rolled linen cuffs, burgundy silk tie, brass suspenders, brass "
                            "wristwatch, and dark pleated trousers."
                        ),
                    )
                ],
                invariants=(
                    "dark wavy hair pinned back loosely, "
                    "silver signet ring on right hand, "
                    "thin scar above left eyebrow"
                ),
            )
        },
        shots=shots,
    )


# ---------------------------------------------------------------------------
# #7: Singing instructions on a lyric-less lip-sync shot
# ---------------------------------------------------------------------------


def test_reconcile_lyricless_lipsync_demotes_no_overlap_and_closed_mouth_hum() -> None:
    analysis = Analysis(
        duration=30.0,
        tempo_bpm=100.0,
        beats=[0.5 * i for i in range(60)],
        bars=[2.0 * i for i in range(15)],
        bar_intensity=[0.5] * 15,
        vocal_windows=[TimeSpan(start=2.0, end=8.0)],
        vocal_turns=[VocalTurn(start=10.0, end=14.0, voice="voice_a")],
        lyric_lines=[
            LyricLine(text="First sung line", start=2.0, end=8.0, timing_source="aligned")
        ],
    )

    # (a) Lyric-less shot in instrumental gap with zero vocal overlap -> demoted.
    gap_shot = _make_shot(
        shot_id="s010",
        shot_type=ShotType.LIPSYNC,
        start=18.0,
        end=22.0,
        lyrics="",
        motion_prompt="Slow push-in as she gazes out the window.",
    )
    gap_shot.video_role = VideoRole.VOCAL_LIPSYNC_CLOSEUP
    gap_shot.requires_audio_input = True
    assert (
        planner.reconcile_lyricless_lipsync_shot(
            gap_shot, analysis=analysis, has_other_lipsync=True
        )
        is True
    )
    assert gap_shot.type is ShotType.PERFORMANCE
    assert gap_shot.singers == []
    assert gap_shot.lock_mouth is True
    assert gap_shot.requires_audio_input is False
    assert gap_shot.video_role is None

    # Negative boundary (a1): empty lyrics overlapping a vocal window (ad-lib) stays LIPSYNC.
    adlib_window = _make_shot(
        shot_id="s011",
        shot_type=ShotType.LIPSYNC,
        start=3.0,
        end=6.0,
        lyrics="",
        motion_prompt="Sways smoothly with warm expression.",
    )
    assert (
        planner.reconcile_lyricless_lipsync_shot(
            adlib_window, analysis=analysis, has_other_lipsync=True
        )
        is False
    )
    assert adlib_window.type is ShotType.LIPSYNC

    # Negative boundary (a2): empty lyrics overlapping a vocal turn stays LIPSYNC.
    adlib_turn = _make_shot(
        shot_id="s012",
        shot_type=ShotType.LIPSYNC,
        start=11.0,
        end=13.5,
        lyrics="",
        motion_prompt="Breathes into the vocal phrase.",
    )
    assert (
        planner.reconcile_lyricless_lipsync_shot(
            adlib_turn, analysis=analysis, has_other_lipsync=True
        )
        is False
    )
    assert adlib_turn.type is ShotType.LIPSYNC

    # Negative boundary (a3): track with NO lyrics/vocal windows/turns is never demoted by (a).
    empty_analysis = Analysis(
        duration=20.0,
        tempo_bpm=100.0,
        beats=[0.5 * i for i in range(40)],
        bars=[2.0 * i for i in range(10)],
        bar_intensity=[0.5] * 10,
        vocal_windows=[],
        vocal_turns=[],
        lyric_lines=[],
    )
    no_data_shot = _make_shot(
        shot_id="s013",
        shot_type=ShotType.LIPSYNC,
        start=4.0,
        end=8.0,
        lyrics="",
        motion_prompt="Looks steadily at camera.",
    )
    assert (
        planner.reconcile_lyricless_lipsync_shot(
            no_data_shot, analysis=empty_analysis, has_other_lipsync=True
        )
        is False
    )
    assert no_data_shot.type is ShotType.LIPSYNC

    # (b) Empty lyrics + explicit closed-mouth / hum prose -> demoted even without analysis.
    hum_shot = _make_shot(
        shot_id="s014",
        shot_type=ShotType.LIPSYNC,
        start=4.0,
        end=8.0,
        lyrics="",
        motion_prompt="Mouth closed in a hum, swaying gently beside the window.",
    )
    assert (
        planner.reconcile_lyricless_lipsync_shot(hum_shot, analysis=None, has_other_lipsync=True)
        is True
    )
    assert hum_shot.type is ShotType.PERFORMANCE
    assert hum_shot.lock_mouth is True
    assert hum_shot.singers == []

    # Negative boundary (b1): sole LIPSYNC shot is never demoted (has_other_lipsync=False).
    sole_hum = _make_shot(
        shot_id="s015",
        shot_type=ShotType.LIPSYNC,
        start=18.0,
        end=22.0,
        lyrics="",
        motion_prompt="Hums softly with lips closed.",
    )
    assert (
        planner.reconcile_lyricless_lipsync_shot(
            sole_hum, analysis=analysis, has_other_lipsync=False
        )
        is False
    )
    assert sole_hum.type is ShotType.LIPSYNC

    # Negative boundary (b2): non-vocal environmental hum does NOT trigger closed-mouth demotion.
    env_hum = _make_shot(
        shot_id="s016",
        shot_type=ShotType.LIPSYNC,
        start=3.0,
        end=6.0,
        lyrics="",
        motion_prompt="The neon sign hums softly overhead as she looks forward.",
    )
    assert (
        planner.reconcile_lyricless_lipsync_shot(env_hum, analysis=None, has_other_lipsync=True)
        is False
    )
    assert env_hum.type is ShotType.LIPSYNC


def _make_ref_template(name: str, params: list[str]) -> WorkflowTemplate:
    inputs: dict[str, list[dict[str, str]]] = {
        "positive_prompt": [{"node": "6", "field": "text"}],
        "negative_prompt": [{"node": "7", "field": "text"}],
        "seed": [{"node": "3", "field": "seed"}],
        "width": [{"node": "5", "field": "width"}],
        "height": [{"node": "5", "field": "height"}],
    }
    graph: dict[str, Any] = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "stub.png"}},
        "2": {"class_type": "Sampler", "inputs": {"length": 0}},
        "3": {"class_type": "KSampler", "inputs": {"seed": 0}},
        "5": {"class_type": "EmptyLatent", "inputs": {"width": 512, "height": 512}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
    }
    for idx, param in enumerate(params, start=10):
        nid = str(idx)
        graph[nid] = {"class_type": "LoadImage", "inputs": {"image": f"{param}.png"}}
        inputs[param] = [{"node": nid, "field": "image"}]
        graph["9"]["inputs"][f"link_{param}"] = [nid, 0]
    bindings = WorkflowBindings.model_validate({"workflow": "w.json", "inputs": inputs})
    return WorkflowTemplate(name, bindings, graph)


def test_runner_never_binds_face_panel_on_hands_detail_or_macro_insert(
    tmp_path: Path, sample_png: bytes
) -> None:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    project = Project(proj_dir, ProjectConfig())
    for rel in (
        "assets/refs/lead_front.png",
        "assets/refs/lead_face.png",
        "assets/refs/lead_profile.png",
        "assets/refs/lead_3q.png",
        "assets/refs/co_front.png",
        "assets/refs/co_face.png",
    ):
        p = project.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(sample_png)

    lead = Character(
        name="Nadia",
        appearance="Woman with dark wavy hair and warm brown eyes.",
        wardrobe=[WardrobeState(id="main", description="Linen shirt with rolled cuffs.")],
        references={
            "main": ReferenceSet(
                sheet="assets/refs/lead_front.png",
                panels={
                    "front": "assets/refs/lead_front.png",
                    "face": "assets/refs/lead_face.png",
                    "profile": "assets/refs/lead_profile.png",
                    "three_quarter": "assets/refs/lead_3q.png",
                },
            )
        },
    )
    co = Character(
        name="Sam",
        appearance="Man in a wool coat.",
        references={
            "base": ReferenceSet(
                sheet="assets/refs/co_front.png",
                panels={"front": "assets/refs/co_front.png", "face": "assets/refs/co_face.png"},
            )
        },
    )

    # Test solo hands-only (MEDIUM framing too!), two-character hands-only, macro insert,
    # and portrait LIPSYNC negative boundary.
    hands_cu = _make_shot(
        shot_id="s001",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="Tight close-up of Nadia's hands clasping a leather journal.",
    )
    hands_medium_unreconciled = _make_shot(
        shot_id="s002",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt="Close-up of hands resting on worn piano keys.",
    )
    hands_duet = _make_shot(
        shot_id="s003",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        character="lead",
        characters=["lead", "co"],
        still_prompt="Close-up insert of Nadia and Sam's hands exchanging a brass key.",
    )
    macro_insert = _make_shot(
        shot_id="s004",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="Extreme macro detail of a silver cufflink catching candlelight.",
    )
    portrait_lipsync = _make_shot(
        shot_id="s005",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        lyrics="Hold the melody",
        still_prompt="Close-up portrait of Nadia singing softly into the light.",
    )
    manifest = _make_manifest(
        [hands_cu, hands_medium_unreconciled, hands_duet, macro_insert, portrait_lipsync],
        characters={"lead": lead, "co": co},
    )

    tpl_full = _make_ref_template(
        "still_full",
        [
            "reference_image",
            "reference_face",
            "reference_profile",
            "reference_three_quarter",
            "reference_image_2",
            "reference_image_2_face",
        ],
    )
    tpl_solo_fallback = _make_ref_template(
        "still_solo_fallback", ["reference_image", "reference_image_2"]
    )
    tpl_single_ref = _make_ref_template("still_single", ["reference_image"])

    fake = FakeComfy(png=sample_png)
    gates = QualityGates(
        image=ScriptedGate([True]),  # type: ignore[arg-type]
        video=ScriptedGate([True]),  # type: ignore[arg-type]
        face_analyzer=None,
    )
    with ComfyClient(
        project.config.comfy, transport=fake.transport(), sleep=lambda _: None
    ) as comfy:
        runner = ShotRunner(
            project,
            manifest,
            comfy,
            gates,
            RetryPolicy(project.config.retry, project.config.seed, llm=None),
            {"t2i": tpl_full, "still": tpl_full},
            RunBudget(10),
            max_concurrency=1,
        )

        for non_face_shot in (hands_cu, hands_medium_unreconciled, hands_duet, macro_insert):
            for tpl in (tpl_full, tpl_solo_fallback, tpl_single_ref):
                refs = runner._still_reference_paths(non_face_shot, None, template=tpl)
                roles = [role for _, role, _ in refs]
                paths = [p.name for _, _, p in refs]
                assert "reference_face" not in roles, (non_face_shot.id, roles)
                assert "reference_image_2_face" not in roles, (non_face_shot.id, roles)
                assert "reference_profile" not in roles, (non_face_shot.id, roles)
                assert "reference_three_quarter" not in roles, (non_face_shot.id, roles)
                assert "lead_face.png" not in paths, (non_face_shot.id, paths)
                assert "co_face.png" not in paths, (non_face_shot.id, paths)

        # Negative boundary: normal portrait LIPSYNC close-up DOES bind the face panel.
        portrait_refs = runner._still_reference_paths(portrait_lipsync, None, template=tpl_full)
        assert any(role == "reference_face" for _, role, _ in portrait_refs)
        portrait_fallback = runner._still_reference_paths(
            portrait_lipsync, None, template=tpl_solo_fallback
        )
        assert any(role == "reference_face" for _, role, _ in portrait_fallback)


def test_broll_motion_set_reference_omits_place_the_performers() -> None:
    broll_shot = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="Steam rising from a ceramic teacup on a weathered cedar table.",
        motion_prompt="A locked-off hold as steam curls gently upward in morning light.",
    )
    manifest = _make_manifest(shots=[broll_shot])

    motion = prompts.compose_motion_prompt(
        manifest,
        broll_shot,
        bound_references=["set_image"],
    )
    assert "for the performers" not in motion.lower()
    assert "the first attached reference image shows the location environment." in motion.lower()
    assert "continuous camera drift" not in motion.lower()
    assert "steady locked-off camera" in motion.lower()

    # Performer shots distinguish set_image as location environment for the performers.
    perf_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt="Medium view of the guitarist tuning beside the cedar table.",
        motion_prompt="Slow dolly push-in as fingers adjust the tuning pegs.",
    )
    manifest.shots = [perf_shot]
    perf_motion = prompts.compose_motion_prompt(
        manifest,
        perf_shot,
        bound_references=["reference_image", "set_image"],
    )
    assert "location environment for the performers" in perf_motion.lower()


def test_is_rear_view_and_is_silhouette_ignore_ots_props_glances_and_bg_figures() -> None:
    # Over-the-shoulder shot looking at a visible facing subject is NOT face-hidden rear view.
    assert not prompts.is_rear_view_prompt(
        "Over-shoulder view from behind Daniel's left shoulder at frame edge. "
        "Across the table Claire leans forward, eyes locked on him, lips pressed."
    )
    # Instrument/hair rising over a shoulder on a profile shot is NOT rear view.
    assert not prompts.is_rear_view_prompt(
        "Close-up side angle: Omar in profile facing screen right, jaw set, "
        "the neck of a mandolin rising over his shoulder from the strap on his back."
    )
    # Glancing toward the lens over a shoulder is NOT face-hidden rear view.
    assert not prompts.is_rear_view_prompt(
        "Medium shot of Hana turning and glancing up toward the lens over her shoulder."
    )
    # Genuine back-of-head / rear-view shots MUST still return True.
    assert prompts.is_rear_view_prompt(
        "Wide shot from behind as the singer walks away down the hallway, back to camera."
    )
    assert prompts.is_rear_view_prompt(
        "Rear three-quarter angle showing the back of her head as she faces the empty auditorium."
    )

    # Secondary figures silhouetted behind a front-lit lead must NOT trigger full-shot silhouette.
    assert not prompts.is_silhouette_prompt(
        "Slightly low medium shot: Nori stands front-center grinning toward the lens. "
        "Two bandmates stand as soft silhouettes behind her shoulders."
    )
    assert not prompts.is_silhouette_prompt(
        "The singer stands in warm spotlight while dancers appear as dark silhouettes "
        "in the background."
    )
    # Genuine primary-subject silhouettes MUST still return True.
    assert prompts.is_silhouette_prompt(
        "Close-up symmetrical frame on two figures in stark silhouette profile against glass."
    )
    assert prompts.is_silhouette_prompt(
        "The violinist stands silhouetted against the tall cathedral window."
    )


def test_prop_humanization_plural_props_clean_recap_and_character_label_sanitization() -> None:
    from mvdirector.models import PropDesign

    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt=(
            "Side three-quarter view from chest height of Mei-Lin holding a brass lantern, "
            "which sits beside a pair of stoneware mugs on the timber counter."
        ),
        motion_prompt="She sets the lantern down gently.",
    )
    shot.camera_angle = "side three-quarter"
    shot.props = ["stoneware_mugs", "brass_lantern"]
    char = Character(
        name="Mei-Lin (梅琳), lead vocalist",
        appearance="A woman in her late 20s with short dark hair.",
        invariants="small silver hoop earrings",
    )
    manifest = _make_manifest(
        shots=[shot],
        characters={"lead": char},
    )
    manifest.visual_bible.props = [
        PropDesign(
            id="stoneware_mugs",
            name="Pair of stoneware mugs",
            description="Two identical speckled stoneware mugs, 9 cm tall.",
        ),
        PropDesign(
            id="brass_lantern",
            name="Brass storm lantern",
            description="A weathered brass storm lantern, 22 cm tall.",
        ),
    ]
    shot.character = "lead"
    shot.characters = ["lead"]

    still = prompts.compose_still_prompt(
        manifest,
        shot,
        plate_attached=True,
        props_attached=True,
        bound_references=["reference_image", "set_image", "prop_image", "prop_image_2"],
        bound_prop_names={"prop_image": "stoneware_mugs", "prop_image_2": "brass_lantern"},
    )
    motion = prompts.compose_motion_prompt(
        manifest,
        shot,
        bound_references=["reference_image", "set_image", "prop_image"],
        bound_prop_names={"prop_image": "stoneware_mugs"},
    )

    # Snake-case prop IDs must be humanized; paired props must not be forced singular.
    assert "stoneware_mugs" not in still
    assert "brass_lantern" not in still
    assert "stoneware_mugs" not in motion
    assert "Pair of stoneware mugs" in still
    assert "Render a single instance" not in still
    assert "Pair of stoneware mugs singular" not in still
    # Clean display name drops parenthetical CJK & role gloss from visual prompts.
    assert "梅琳" not in still
    assert "梅琳" not in motion
    assert "lead vocalist" not in still
    assert "Mei-Lin" in still
    # Recap tail must not end on dangling "which sits;" or similar mid-clause fragments.
    assert "which sits;" not in still
    assert "which sits." not in still


def test_closed_lips_adjective_first_and_between_phrase_breath_demotion() -> None:
    assert prompts.is_closed_mouth_hum_motion("She hums with closed lips as rain hits glass.")
    assert prompts.is_closed_mouth_hum_motion("He holds sealed lips while nodding to the pulse.")

    # Lyric-less lipsync shot with adjective-first closed lips in motion or still is demoted.
    shot_hum = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="Chest-up view of the singer with lips softly closed in a hum.",
        motion_prompt="Slow lateral glide. She hums with closed lips, eyes steady.",
        lyrics="",
    )
    shot_hum.id = "s002"
    assert planner.reconcile_lyricless_lipsync_shot(shot_hum, has_other_lipsync=True) is True
    assert shot_hum.type is ShotType.PERFORMANCE
    assert shot_hum.lock_mouth is True

    # Lyric-less lipsync shot explicitly catching breath between phrases is also demoted.
    shot_breath = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="Low frontal chest-up view of the vocalist on stage.",
        motion_prompt="His chest heaves as he catches his breath between phrases.",
        lyrics="",
    )
    shot_breath.id = "s003"
    assert planner.reconcile_lyricless_lipsync_shot(shot_breath, has_other_lipsync=True) is True
    assert shot_breath.type is ShotType.PERFORMANCE
    assert shot_breath.lock_mouth is True


def test_lyrics_chained_and_multiline_bracket_tags_and_solo_backing_call_response() -> None:
    from mvdirector import tuning
    from mvdirector.audio.lyrics import extract_section_tags, parse_lyrics

    raw_lyrics = (
        "[Intro: jangly electric guitar, fast acoustic strumming,\n"
        "electronic texture fading in]\n"
        "[Drop] [Heavy Bass]\n"
        "[Snap] [Snap]\n"
        "[Verse 1]\n"
        "Walking down the quiet avenue\n"
        "[Post-Chorus] [Call & Response]\n"
        "Every shadow fades to blue\n"
        "[Fade out] [End]\n"
    )
    parsed = parse_lyrics(raw_lyrics)
    texts = [line.text for line in parsed]
    assert texts == ["Walking down the quiet avenue", "Every shadow fades to blue"]
    assert all("[" not in t and "]" not in t for t in texts)
    tags = extract_section_tags(raw_lyrics)
    assert any("Intro: jangly electric guitar" in t and "fading in" in t for t in tags)
    assert "Drop" in tags and "Heavy Bass" in tags

    # Single-gender pop track with call-and-response backing/crowd vocals stays solo (not duet).
    solo_pop = tuning.profile_track(
        style_text=(
            "late-90s dance-pop, 98 BPM groove, bright synth hooks, "
            "female lead vocal, stacked harmonies, call and response backing vocals"
        ),
        lyrics_text="[Verse 1]\nMeet me on the avenue tonight\n[Chorus]\nUnder neon city light",
    )
    assert solo_pop.vocal_mode == "solo"

    # True male/female call-and-response duet still detects duet.
    true_duet = tuning.profile_track(
        style_text=(
            "90s eurodance, 134 BPM, female lead vocal, deep male hype vocal, "
            "call-and-response chorus"
        ),
        lyrics_text="[Verse 1]\nStep onto the floor\n[Chorus]\nGive me more",
    )
    assert true_duet.vocal_mode == "duet"
