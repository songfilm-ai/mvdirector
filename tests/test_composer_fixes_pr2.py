# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Synthetic regression and boundary tests for composer fixes (#5, #6, #7, #8, #9)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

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
from mvdirector.planning.prompt_intent import (
    FaceVisibility,
    MouthState,
    find_clause_conflicts,
)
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
# #5: Clipped descriptions
# ---------------------------------------------------------------------------


def test_trim_sentence_to_budget_prefers_clause_boundary_and_strips_dangling_words() -> None:
    sentence = (
        "Musician in his early thirties with close-cropped dark curls, warm hazel eyes, "
        "weathered olive skin, and a firm square jawline."
    )
    trimmed = prompts._trim_sentence_to_budget(sentence, 108)
    assert len(trimmed) <= 108
    assert trimmed.endswith(".")
    assert "and a firm" not in trimmed.lower()
    assert trimmed == (
        "Musician in his early thirties with close-cropped dark curls, warm hazel eyes, "
        "weathered olive skin."
    )

    # Word-boundary fallback without commas still strips dangling trailing function words.
    no_comma = "Tailored wool coat featuring brass buttons and a soft velvet collar with fine trim."
    trimmed_word = prompts._trim_sentence_to_budget(no_comma, 50)
    assert len(trimmed_word) <= 50
    assert trimmed_word.endswith(".")
    last_word = trimmed_word.rstrip(".").split()[-1].lower()
    assert last_word not in prompts._TRAILING_DANGLING_WORDS

    # Unbalanced parenthesis or quote is never left open.
    paren = 'Performer in a dark wool coat (with stitched lapels and "vintage" brass buttons).'
    trimmed_paren = prompts._trim_sentence_to_budget(paren, 48)
    assert len(trimmed_paren) <= 48
    assert trimmed_paren.count("(") == trimmed_paren.count(")")
    assert trimmed_paren.count('"') % 2 == 0


def test_compact_identity_anchor_preserves_appearance_wardrobe_and_never_truncates_pinned() -> None:
    long_pinned = [
        "small silver star stud in left ear",
        "woven crimson bracelet on right wrist",
        "thin vertical scar beside left brow",
        "tarnished copper locket resting above the collarbone",
    ]
    char = Character(
        name="Devon",
        appearance=(
            "Performer in their early thirties with dark curls, warm brown eyes, olive skin, "
            "high cheekbones, and steady gaze across the frame, tall slender posture and calm "
            "presence under practical stage lights."
        ),
        wardrobe=[
            WardrobeState(
                id="stage",
                description=(
                    "Structured charcoal wool jacket over a crisp white collared shirt, "
                    "deep burgundy silk tie, antique brass suspenders, and tailored dark trousers."
                ),
            )
        ],
        invariants=", ".join(long_pinned),
    )
    anchor = prompts._compact_identity_anchor(char, "stage", framing=Framing.MEDIUM)
    # Appearance keeps generous (~160 char) clause-bounded detail without broken stubs.
    assert "high cheekbones" in anchor
    assert not anchor.endswith("and.")
    # Distinctive wardrobe items (tie, suspenders, collar, jacket) are all retained.
    assert "charcoal wool jacket" in anchor
    assert "white collared shirt" in anchor
    assert "burgundy silk tie" in anchor
    assert "antique brass suspenders" in anchor
    # Pinned "Always:" details are NEVER truncated.
    for detail in long_pinned:
        assert detail in anchor


# ---------------------------------------------------------------------------
# #6: Broken grammar after scrubbing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("An dark charcoal-grey dress.", "A dark charcoal-grey dress."),
        ("a orange coat with brass buttons.", "an orange coat with brass buttons."),
        ("An tailored wool coat, , and.", "A tailored wool coat."),
        ("Natural skin, unretouched and.", "Natural skin, unretouched."),
        ("Tailored coat, and.", "Tailored coat."),
        ("Dark jacket with .", "Dark jacket."),
        ("with .", "."),
        (
            "A LED panel and a M-16 prop and an USB cable.",
            "An LED panel and an M-16 prop and a USB cable.",
        ),
        ("An uniform jacket and a hour glass.", "A uniform jacket and an hour glass."),
        ("A X-ray slide and an U-turn sign.", "An X-ray slide and a U-turn sign."),
        ("An European train and a honest gaze.", "A European train and an honest gaze."),
        ("An unique brooch and an one-piece suit.", "A unique brooch and a one-piece suit."),
    ],
)
def test_cleanup_scrubbed_text_repairs_articles_and_dangling_grammar(
    raw: str, expected: str
) -> None:
    assert prompts._cleanup_scrubbed_text(raw) == expected


@pytest.mark.parametrize(
    "valid_phrase",
    [
        "An hour later, an honest heir enters a university hall.",
        "An honor guard in a uniform stands beside a unique European arch.",
        "An uninhabited corridor with an unidentified silhouette.",
        "A one-shot take inside an LED-lit studio with a USB recorder and an MRI monitor.",
        "A RED dress hangs near Room A and Room B.",
        "The camera slowly pushes in.",
        "The neon tube flickers on.",
        "A distant train passes by.",
        "Morning light shines through.",
        "Hold still ... breathe softly.",
    ],
)
def test_cleanup_scrubbed_text_preserves_valid_english_and_exceptions(valid_phrase: str) -> None:
    assert prompts._cleanup_scrubbed_text(valid_phrase) == valid_phrase


def test_scrubbers_produce_grammatical_output_end_to_end() -> None:
    # Lower-body length-modifier stripping fixes "An ankle-length dark..." -> "A dark...".
    wardrobe = "An ankle-length dark charcoal-grey dress, and worn leather boots."
    cleaned_wardrobe = prompts.scrub_lower_body_wardrobe(wardrobe, include_waist=True)
    assert cleaned_wardrobe == "A dark charcoal-grey dress"

    # Plastic-skin negative-phrase stripping leaves no dangling "and.".
    skin = "Natural matte skin, unretouched and no airbrushing."
    cleaned_skin = prompts.sanitize_plastic_skin_words(skin, style="35mm live-action film")
    assert cleaned_skin == "Natural matte skin, unretouched."

    # Frontal facial scrubbing leaves no stray commas or dangling conjunctions.
    face_desc = "Tall singer with dark hair, warm brown eyes, and a linen shirt."
    cleaned_face = prompts.scrub_frontal_facial_details(face_desc)
    assert ", ," not in cleaned_face
    assert "and." not in cleaned_face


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


def test_lipsync_mouth_conflict_scrubbing_and_manual_edit_fallback() -> None:
    # Genuine LIPSYNC shot with lyrics: closed-mouth / hum phrasing is scrubbed cleanly.
    scrubbed_1 = prompts.scrub_lipsync_mouth_conflicts(
        "Mouth closed in a hum, she sways gently beside the window."
    )
    assert "mouth closed" not in scrubbed_1.lower()
    assert "hum" not in scrubbed_1.lower()
    assert scrubbed_1 == "She sways gently beside the window."

    scrubbed_2 = prompts.scrub_lipsync_mouth_conflicts(
        "She hums softly with lips closed while turning toward the lamp."
    )
    assert "hums" not in scrubbed_2.lower()
    assert "lips closed" not in scrubbed_2.lower()
    assert "sings" in scrubbed_2.lower()

    scrubbed_3 = prompts.scrub_lipsync_mouth_conflicts(
        "Leans forward with lips pressed shut under warm light."
    )
    assert "lips pressed shut" not in scrubbed_3.lower()
    assert "warm light" in scrubbed_3

    # Non-singing listener's closed mouth is preserved in a duet/two-shot.
    listener_line = prompts.scrub_lipsync_mouth_conflicts(
        "Nadia sings softly while Jordan listens with his mouth gently closed."
    )
    assert "mouth gently closed" in listener_line.lower()

    # Genuine LIPSYNC shot with lyrics + contradictory hum prose never mixes both in final prompt.
    sung_shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        lyrics="Under silver lantern light",
        motion_prompt="Mouth closed in a hum as she sways gently.",
    )
    sung_manifest = _make_manifest([sung_shot])
    sung_intent, sung_clauses = prompts.compose_motion_clauses(sung_manifest, sung_shot)
    sung_prompt = prompts.compose_motion_prompt(sung_manifest, sung_shot)
    assert sung_intent.mouth is MouthState.SINGING
    assert not find_clause_conflicts(sung_intent, sung_clauses)
    assert "sings with clear, natural mouth movement" in sung_prompt
    assert "mouth closed" not in sung_prompt.lower()

    # Manual manifest edit: lyric-less LIPSYNC shot with explicit closed-mouth/hum prose
    # resolves MouthState.CLOSED with zero singing instructions and zero conflicts.
    manual_hum = _make_shot(
        shot_type=ShotType.LIPSYNC,
        lyrics="",
        motion_prompt="Closed-mouth hum beside the rain-streaked glass.",
    )
    manual_manifest = _make_manifest([manual_hum])
    hum_intent, hum_clauses = prompts.compose_motion_clauses(manual_manifest, manual_hum)
    hum_prompt = prompts.compose_motion_prompt(manual_manifest, manual_hum)
    assert hum_intent.mouth is MouthState.CLOSED
    assert not find_clause_conflicts(hum_intent, hum_clauses)
    assert "sings with clear, natural mouth movement" not in hum_prompt
    assert "Vocal performance:" not in hum_prompt
    assert "Closed-mouth hum" in hum_prompt


# ---------------------------------------------------------------------------
# #8: Hand-only / macro-detail close-ups
# ---------------------------------------------------------------------------


def test_hands_only_and_non_facial_macro_intent_scrubbing_and_motion_mouth() -> None:
    hands_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        lock_mouth=True,
        still_prompt=(
            "Tight close-up of Nadia's hands turning a weathered brass key on a wooden table."
        ),
        motion_prompt="Fingers turn the key slowly across the wood grain.",
    )
    manifest = _make_manifest([hands_shot])

    # 1. StillIntent marks face HIDDEN and non-facial detail.
    still_intent = prompts.resolve_still_intent(manifest, hands_shot)
    assert still_intent.face is FaceVisibility.HIDDEN
    assert still_intent.non_portrait_performance is True
    assert still_intent.non_facial_detail is True

    # 2. Both anchored (with refs) and unanchored still prompts scrub facial + hair details
    #    while preserving hand/wrist/sleeve/cuff/ring/watch details.
    for refs in (None, ["reference_image", "set_image"]):
        still_prompt = prompts.compose_still_prompt(
            manifest, hands_shot, plate_attached=bool(refs), bound_references=refs
        )
        low = still_prompt.lower()
        for forbidden in ("dark wavy hair", "brown eyes", "jawline", "freckles", "eyebrow"):
            assert forbidden not in low, (
                f"Unexpected facial/hair detail {forbidden!r} in: {still_prompt}"
            )
        assert "rolled linen cuffs" in low
        assert "brass wristwatch" in low
        assert "silver signet ring on right hand" in low

    # 3. MotionIntent sets MouthState.FREE (no "mouth" injected!) and pinned motion clauses
    #    drop hair/eyebrow details while keeping the signet ring on right hand.
    motion_intent, motion_clauses = prompts.compose_motion_clauses(manifest, hands_shot)
    motion_prompt = prompts.compose_motion_prompt(manifest, hands_shot)
    assert motion_intent.mouth is MouthState.FREE
    assert not find_clause_conflicts(motion_intent, motion_clauses)
    assert "mouth" not in motion_prompt.lower()
    assert "dark wavy hair" not in motion_prompt.lower()
    assert "left eyebrow" not in motion_prompt.lower()
    assert "silver signet ring on right hand" in motion_prompt.lower()

    # 4. Non-facial macro insert (without hands keyword) also hides face and suppresses mouth lock.
    macro_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        lock_mouth=True,
        still_prompt="Extreme macro detail of a brass pocket watch resting against a wool sleeve.",
        motion_prompt="Second hand ticks steadily under warm lamplight.",
    )
    macro_manifest = _make_manifest([macro_shot])
    macro_still_intent = prompts.resolve_still_intent(macro_manifest, macro_shot)
    assert macro_still_intent.face is FaceVisibility.HIDDEN
    assert macro_still_intent.non_facial_detail is True
    assert prompts.resolve_motion_intent(macro_manifest, macro_shot).mouth is MouthState.FREE
    assert "mouth" not in prompts.compose_motion_prompt(macro_manifest, macro_shot).lower()

    # Negative boundary: facial macro keeps face UNCONSTRAINED and lock_mouth CLOSED.
    eye_macro = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        lock_mouth=True,
        still_prompt="Extreme macro close-up of Nadia's eye widening in warm lamplight.",
        motion_prompt="Pupil contracts subtly as a shadow passes.",
    )
    eye_manifest = _make_manifest([eye_macro])
    eye_intent = prompts.resolve_still_intent(eye_manifest, eye_macro)
    assert eye_intent.non_facial_detail is False
    assert eye_intent.face is FaceVisibility.UNCONSTRAINED
    assert prompts.resolve_motion_intent(eye_manifest, eye_macro).mouth is MouthState.CLOSED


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


# ---------------------------------------------------------------------------
# #9: Beat words read as props
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("motion", "forbidden_token"),
    [
        ("Her head tilts slightly on the snare.", "snare"),
        ("Shoulders lift on each snare in the dim corridor.", "snare"),
        ("Boots step forward with the kick.", "kick"),
        ("Fingers tap the rail on the hi-hat.", "hi-hat"),
        ("Head nods gently to the kick and snare.", "snare"),
        ("Glance shifts sharply on the rimshot.", "rimshot"),
        ("Glance shifts sharply on the rim shot.", "rim shot"),
        ("Chest rises steadily on the bass drum.", "bass drum"),
        ("Shoulders dip on every crisp snare.", "snare"),
    ],
)
def test_scrub_audio_arrangement_cues_rewrites_bare_percussion_beats(
    motion: str, forbidden_token: str
) -> None:
    scrubbed = prompts.scrub_audio_arrangement_cues(
        motion,
        visual_context="Medium portrait of a solo vocalist standing by a rainy window.",
    )
    assert forbidden_token not in scrubbed.lower()
    assert "on the beat" in scrubbed.lower()


def test_scrub_audio_arrangement_cues_preserves_on_camera_drummer_and_dance_kicks() -> None:
    # Negative boundary 1: on-camera drummer / percussion keeps snare, hi-hat, bass drum, rimshot.
    drummer_ctx = "Wide shot of a studio drummer behind a vintage drum kit with hi-hat and snare."
    for line in (
        "Sticks land crisply on the snare and hi-hat.",
        "Pedal drives on the bass drum while sticks click on the rimshot.",
    ):
        assert prompts.scrub_audio_arrangement_cues(line, visual_context=drummer_ctx) == line

    # Negative boundary 2: non-beat physical dance/action kick is untouched.
    dance_motion = "The dancer spins cleanly and lands with a sharp kick across the floor."
    assert (
        prompts.scrub_audio_arrangement_cues(
            dance_motion, visual_context="Wide shot of a solo dancer on a dark wood stage."
        )
        == dance_motion
    )


def test_qa_audit_adversarial_edge_cases_and_linear_regex_time() -> None:
    import time

    # Plural/bare vocal hum conjugation and environmental hum preservation.
    assert (
        prompts.scrub_lipsync_mouth_conflicts("They hum softly with lips closed.") == "They sing."
    )
    assert prompts.scrub_lipsync_mouth_conflicts("Mouth closed, hums quietly.") == "Sings quietly."
    assert (
        prompts.scrub_lipsync_mouth_conflicts("Humming softly in a closed-mouth hum.")
        == "Singing softly."
    )
    assert (
        prompts.scrub_lipsync_mouth_conflicts("The neon sign hums softly overhead.")
        == "The neon sign hums softly overhead."
    )

    # Dangling conjunction at end of string without terminal period is stripped cleanly.
    assert (
        prompts.sanitize_plastic_skin_words(
            "Natural skin, unretouched and no airbrushing", style="35mm live-action film"
        )
        == "Natural skin, unretouched"
    )

    # Adversarial large inputs complete cleanly in linear time (no ReDoS).
    for payload in (
        ("and, " * 4000) + ".",
        ("with " * 4000) + ".",
        ("on the crisp snare and kick " * 1000),
        ("hums softly gently " * 1000 + "with her lips open"),
        ("a" * 20000),
    ):
        t0 = time.perf_counter()
        prompts._cleanup_scrubbed_text(payload)
        prompts.scrub_audio_arrangement_cues(payload)
        prompts.scrub_lipsync_mouth_conflicts(payload)
        prompts.is_closed_mouth_hum_motion(payload)
        prompts._trim_sentence_to_budget(payload, 160)
        prompts.scrub_head_and_facial_details(payload)
        assert (time.perf_counter() - t0) < 1.0
