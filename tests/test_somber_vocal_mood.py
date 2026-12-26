# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""End-to-end and boundary tests for unified somber vocal-mood smile resolution."""

from __future__ import annotations

import ast
import time
from pathlib import Path

import pytest

from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MouthStateMode,
    RawPromptOverride,
    SectionBeat,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    SongInterpretation,
    VisualBible,
    WardrobeState,
    update_shot_spec,
)
from mvdirector.planning import compiled as compiled_mod
from mvdirector.planning import planner, prompts, resolver
from mvdirector.qc.vision import _SYSTEM, _VIDEO_SCOPE_NOTE, VisionJudge


def _somber_manifest(
    shots: list[Shot] | None = None,
    *,
    tone: str = "Somber, grave, and resolute",
    section_beats: list[SectionBeat] | None = None,
) -> Manifest:
    beats = (
        section_beats
        if section_beats is not None
        else [
            SectionBeat(section="Verse 1", emotion="Quiet grief and solemn longing"),
            SectionBeat(section="Chorus", emotion="Heavy sorrow and resolute ache"),
        ]
    )
    return Manifest(
        title="Test Track",
        duration=12.0,
        fps=24,
        characters={
            "lead": Character(
                name="Mara",
                appearance="Woman in her late 20s with dark curly hair and brown eyes.",
                wardrobe=[WardrobeState(id="base", description="Dark wool coat over black knit.")],
            )
        },
        visual_bible=VisualBible(
            style="35mm naturalistic cinema",
            palette="Muted slate blue and warm tungsten",
            settings=[
                SetDesign(
                    name="Rainy Street",
                    description="Empty cobblestone street with wet reflections.",
                    lighting="Overcast twilight",
                    is_exterior=True,
                )
            ],
            interpretation=SongInterpretation(tone=tone, section_beats=beats),
        ),
        shots=shots or [],
    )


def _lipsync_shot(
    shot_id: str = "s001",
    *,
    section: str = "Verse 1",
    still_scene: str = "Mara faces the camera under overcast light.",
    motion_action: str = "Sings earnestly into the lens.",
    smile_intended: bool | None = None,
    with_spec: bool = True,
) -> Shot:
    spec = (
        ShotSpec(
            framing=Framing.MEDIUM_CLOSE,
            face_visibility=FaceVisibilityMode.FRONTAL,
            mouth_state=MouthStateMode.SINGING,
            still_scene=still_scene,
            motion_action=motion_action,
            smile_intended=smile_intended,
        )
        if with_spec
        else None
    )
    return Shot(
        id=shot_id,
        index=0,
        start=0.0,
        end=4.0,
        num_frames=96,
        audio_slice=AudioSlice(path=f"audio/{shot_id}.wav", start=0.0, end=4.0, head_handle=0.0),
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        section=section,
        setting="Rainy Street",
        character="lead",
        still_prompt=still_scene,
        motion_prompt=motion_action,
        spec=spec,
    )


# ---------------------------------------------------------------------------
# 1. Minimal legacy prose fallback (when ShotSpec.smile_intended is None)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "A faint smile breaks through.",
        "Smiling through tears under soft rain.",
        "She grins softly at the doorway.",
        "She smiled briefly before turning.",
        "He grinned in quiet relief.",
        "She smiles back into the lens.",
        "She smiles without hesitation.",
        "No tears, warm smile.",
        "Not a broad grin, just a faint smile breaks through.",
        "Deep smile lines frame a faint smile.",
    ],
)
def test_has_intended_smile_cue_positive_cases(text: str) -> None:
    assert prompts.has_intended_smile_cue(text) is True, text


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "Steady solemn gaze under heavy clouds.",
        # Basic negation & contractions
        "No warm smile.",
        "Without a gentle smile.",
        "Never smiling on this verse.",
        "Not even a faint grin.",
        "Cannot smile through the rain.",
        "She doesn't smile.",
        "She doesn\u2019t smile.",
        "Isn't smiling.",
        "Non-smiling expression.",
        "Unsmiling resolute gaze.",
        # Basic suppression
        "She fights back a smile.",
        "Holding back a faint grin.",
        "Suppresses a smile.",
        "Suppressed grin under dim light.",
        # Non-expression compounds / suffixes
        "Smile-free expression.",
        "(smile-free) expression.",
        "\u201cno smile\u201d under dim light.",
        "[not smiling] into the lens.",
        "Grin-less portrait.",
        "Deep smile lines around weathered eyes.",
    ],
)
def test_has_intended_smile_cue_negative_and_suppressed_cases(text: str) -> None:
    assert prompts.has_intended_smile_cue(text) is False, text


# ---------------------------------------------------------------------------
# 2. Strict precedence ladder, cross-field isolation & section-beat matching
# ---------------------------------------------------------------------------


def test_precedence_ladder_and_trace_entry() -> None:
    manifest = _somber_manifest()

    # (1) smile_intended=True overrides somber section AND suppressed prose.
    shot_true = _lipsync_shot(
        still_scene="She fights back a smile in the rain.",
        motion_action="Solemn steady gaze.",
        smile_intended=True,
    )
    res_true = resolver.resolve_shot_intent(manifest, shot_true, kind=AssetKind.STILL)
    assert res_true.somber_vocal_mood is False
    assert prompts.is_somber_vocal_mood(manifest, shot_true) is False
    trace_true = [t for t in res_true.trace if t.axis == "somber_vocal_mood"]
    assert len(trace_true) == 1
    assert trace_true[0].value == "false"
    assert trace_true[0].source == "shot.spec.smile_intended"

    # (2) smile_intended=False overrides positive smile prose.
    shot_false = _lipsync_shot(
        still_scene="A warm smile breaks through.",
        motion_action="Smiling softly into the camera.",
        smile_intended=False,
    )
    res_false = resolver.resolve_shot_intent(manifest, shot_false, kind=AssetKind.STILL)
    assert res_false.somber_vocal_mood is True
    assert prompts.is_somber_vocal_mood(manifest, shot_false) is True
    trace_false = [t for t in res_false.trace if t.axis == "somber_vocal_mood"]
    assert trace_false[0].value == "true"
    assert trace_false[0].source == "shot.spec.smile_intended"

    # (3) smile_intended=None + intended prose -> False via shot.prose.smile_cue.
    shot_prose = _lipsync_shot(
        still_scene="A faint smile breaks through.",
        motion_action="Sings softly.",
        smile_intended=None,
    )
    res_prose = resolver.resolve_shot_intent(manifest, shot_prose, kind=AssetKind.STILL)
    assert res_prose.somber_vocal_mood is False
    trace_prose = [t for t in res_prose.trace if t.axis == "somber_vocal_mood"]
    assert trace_prose[0].value == "false"
    assert trace_prose[0].source == "shot.prose.smile_cue"

    # (4) smile_intended=None + suppressed prose -> falls through to somber section_beat.
    shot_suppressed = _lipsync_shot(
        still_scene="She fights back a smile.",
        motion_action="Sings with quiet ache.",
        smile_intended=None,
    )
    res_sup = resolver.resolve_shot_intent(manifest, shot_suppressed, kind=AssetKind.STILL)
    assert res_sup.somber_vocal_mood is True
    trace_sup = [t for t in res_sup.trace if t.axis == "somber_vocal_mood"]
    assert trace_sup[0].value == "true"
    assert trace_sup[0].source == "section_beat"


def test_per_field_isolation_prevents_cross_field_negation_bleed() -> None:
    manifest = _somber_manifest()
    shot = _lipsync_shot(
        still_scene="Eyes steady, no",
        motion_action="Smiling softly while singing.",
        smile_intended=None,
    )
    res = resolver.resolve_shot_intent(manifest, shot, kind=AssetKind.STILL)
    assert res.somber_vocal_mood is False
    assert prompts.is_somber_vocal_mood(manifest, shot) is False


def test_section_beat_exact_match_prevents_chorus_shadowing_final_chorus() -> None:
    manifest = _somber_manifest(
        tone="Somber and brooding",
        section_beats=[
            SectionBeat(section="Chorus", emotion="Heavy grief and solemn ache"),
            SectionBeat(section="Final Chorus", emotion="Euphoric, joyful release"),
        ],
    )
    shot = _lipsync_shot(
        section="Final Chorus",
        still_scene="Mara looks up into warm sunrise light.",
        motion_action="Sings out with open arms.",
    )
    somber, source = prompts.resolve_somber_vocal_mood(manifest, shot)
    assert somber is False
    assert source == "section_beat"
    assert (
        resolver.resolve_shot_intent(manifest, shot, kind=AssetKind.STILL).somber_vocal_mood
        is False
    )


def test_negated_upbeat_in_section_beat_and_tone_with_modifiers() -> None:
    manifest = _somber_manifest(
        tone="Somber anthem, not a happy celebration",
        section_beats=[
            SectionBeat(section="Verse 1", emotion="Quiet grief without any joy."),
        ],
    )
    shot = _lipsync_shot(section="Verse 1")
    assert prompts.is_somber_vocal_mood(manifest, shot) is True
    assert (
        resolver.resolve_shot_intent(manifest, shot, kind=AssetKind.STILL).somber_vocal_mood is True
    )


# ---------------------------------------------------------------------------
# 3. Effective prose overrides, overlays, raw_override & kind isolation
# ---------------------------------------------------------------------------


def test_overrides_overlays_raw_override_and_kind_isolation() -> None:
    manifest = _somber_manifest()

    # Still prompt_override adding a smile disables somber gate.
    shot = _lipsync_shot(still_scene="Serious gaze.", motion_action="Sings steadily.")
    shot.still.prompt_override = "A gentle smile breaks through under streetlight."
    assert (
        resolver.resolve_shot_intent(manifest, shot, kind=AssetKind.STILL).somber_vocal_mood
        is False
    )

    # Still prompt_override removing a smile re-enables somber gate even if spec had one.
    shot2 = _lipsync_shot(
        still_scene="A warm smile lights her face.", motion_action="Sings steadily."
    )
    shot2.still.prompt_override = "Solemn expression, without a warm smile."
    assert (
        resolver.resolve_shot_intent(manifest, shot2, kind=AssetKind.STILL).somber_vocal_mood
        is True
    )

    # Video prompt_override applies ONLY on AssetKind.VIDEO and does not leak to STILL.
    shot3 = _lipsync_shot(still_scene="Solemn gaze.", motion_action="Sings steadily.")
    shot3.video.prompt_override = "A faint smile breaks through as she sings."
    assert (
        resolver.resolve_shot_intent(manifest, shot3, kind=AssetKind.STILL).somber_vocal_mood
        is True
    )
    assert (
        resolver.resolve_shot_intent(manifest, shot3, kind=AssetKind.VIDEO).somber_vocal_mood
        is False
    )

    # Overlay adding a smile is honored.
    shot4 = _lipsync_shot(still_scene="Solemn gaze.", motion_action="Sings steadily.")
    overlay = resolver.PromptOverlay(
        source="director_note",
        still_scene_append="A subtle smile softens her face.",
    )
    res_ov = resolver.resolve_shot_intent(manifest, shot4, kind=AssetKind.STILL, overlays=[overlay])
    assert res_ov.somber_vocal_mood is False

    # RawPromptOverride is honored.
    shot5 = _lipsync_shot(still_scene="Solemn gaze.", motion_action="Sings steadily.")
    shot5.raw_override = RawPromptOverride(
        still="Close portrait of Mara smiling warmly in soft dusk.",
        bypass_structured_render=True,
    )
    assert (
        resolver.resolve_shot_intent(manifest, shot5, kind=AssetKind.STILL).somber_vocal_mood
        is False
    )

    # Whitespace-only RawPromptOverride falls through to effective still_base.
    shot5b = _lipsync_shot(
        still_scene="A warm smile breaks through.", motion_action="Sings steadily."
    )
    shot5b.raw_override = RawPromptOverride(still="   ", bypass_structured_render=True)
    assert (
        resolver.resolve_shot_intent(manifest, shot5b, kind=AssetKind.STILL).somber_vocal_mood
        is False
    )

    # Stale shot.still_prompt does NOT override updated spec.still_scene.
    shot6 = _lipsync_shot(still_scene="Solemn gaze.", motion_action="Sings steadily.")
    shot6.still_prompt = "Old stale prompt with a warm smile."
    assert (
        resolver.resolve_shot_intent(manifest, shot6, kind=AssetKind.STILL).somber_vocal_mood
        is True
    )


def test_staging_and_compiled_parity_for_planned_shots() -> None:
    manifest = _somber_manifest()
    for still_scene, expected in [
        ("A faint smile breaks through.", False),
        ("She fights back a smile.", True),
        ("Without a wide toothy grin.", True),
    ]:
        shot = _lipsync_shot(still_scene=still_scene)
        staging = compiled_mod.resolve_shot_staging(manifest, shot)
        comp_still = compiled_mod.compile_shot_for_qc(manifest, shot, kind=AssetKind.STILL)
        comp_video = compiled_mod.compile_shot_for_qc(manifest, shot, kind=AssetKind.VIDEO)
        assert staging.somber_vocal_mood is expected
        assert comp_still.somber_vocal_mood is expected
        assert comp_video.somber_vocal_mood is expected


# ---------------------------------------------------------------------------
# 4. Legacy migration (compiled.py:migrate_legacy_shot)
# ---------------------------------------------------------------------------


def test_migrate_legacy_shot_leaves_smile_intended_none_and_stays_dynamic() -> None:
    manifest = _somber_manifest()

    for prompt_text in (
        "She fights back a smile in the rain.",
        "He holds back a grin while singing.",
        "Without a warm smile, intense stare.",
    ):
        legacy = _lipsync_shot(
            still_scene=prompt_text, motion_action="Sings steadily.", with_spec=False
        )
        migrated = compiled_mod.migrate_legacy_shot(legacy)
        assert migrated.smile_intended is None
        assert (
            resolver.resolve_shot_intent(manifest, legacy, kind=AssetKind.STILL).somber_vocal_mood
            is True
        )

    pos_legacy = _lipsync_shot(
        still_scene="A bittersweet smile breaks through.",
        motion_action="Sings steadily.",
        with_spec=False,
    )
    migrated_pos = compiled_mod.migrate_legacy_shot(pos_legacy)
    assert migrated_pos.smile_intended is None
    assert (
        resolver.resolve_shot_intent(manifest, pos_legacy, kind=AssetKind.STILL).somber_vocal_mood
        is False
    )

    update_shot_spec(pos_legacy, still_scene="Solemn unsmiling gaze in the twilight.")
    assert pos_legacy.spec is not None and pos_legacy.spec.smile_intended is None
    assert (
        resolver.resolve_shot_intent(manifest, pos_legacy, kind=AssetKind.STILL).somber_vocal_mood
        is True
    )


# ---------------------------------------------------------------------------
# 5. Composed Planner -> Resolver -> CompiledAttempt -> VisionJudge flow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_val", "expected"),
    [
        (None, None),
        ("", None),
        ("null", None),
        ("None", None),
        (True, True),
        (False, False),
        ("true", True),
        ("YES", True),
        ("1", True),
        ("false", False),
        ("No", False),
        ("0", False),
        ("maybe", None),
        (123, None),
    ],
)
def test_shot_creative_smile_intended_coercion(raw_val: object, expected: bool | None) -> None:
    creative = planner.ShotCreative.model_validate(
        {
            "id": "s001",
            "type": "lipsync",
            "framing": "medium_close",
            "setting": "Rainy Street",
            "still_scene": "Mara faces the camera.",
            "motion_action": "Sings earnestly.",
            "smile_intended": raw_val,
        }
    )
    assert creative.smile_intended is expected


def test_composed_planner_to_compiled_to_vision_judge_flow() -> None:
    manifest = _somber_manifest()
    bible = manifest.visual_bible
    chars = manifest.characters

    # Case A: Planner emits suppressed smile ("fights back a smile") with smile_intended=None.
    shot_sup_none = _lipsync_shot("s001", still_scene="Placeholder.", motion_action="Placeholder.")
    creative_sup_none = planner.ShotCreative(
        id="s001",
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        setting="Rainy Street",
        still_scene="Mara fights back a smile in the rain.",
        motion_action="Sings earnestly while holding back a grin.",
        smile_intended=None,
    )
    planner._apply_creative(shot_sup_none, creative_sup_none, bible, characters=chars)
    assert shot_sup_none.spec is not None
    assert shot_sup_none.spec.smile_intended is None
    for kind in (AssetKind.STILL, AssetKind.VIDEO):
        comp = compiled_mod.compile_shot_for_qc(manifest, shot_sup_none, kind=kind)
        assert comp.somber_vocal_mood is True
        assert "big grin" in comp.negative_prompt.lower()
        spec_text = VisionJudge.specification(shot_sup_none, manifest, compiled=comp, kind=kind)
        assert "Expression register" in spec_text

    # Case B: Planner emits explicit smile_intended=False (authoritative over prose).
    shot_sup_typed = _lipsync_shot("s002", still_scene="Placeholder.", motion_action="Placeholder.")
    creative_sup_typed = planner.ShotCreative(
        id="s002",
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        setting="Rainy Street",
        still_scene="Mara hides a wry smile beneath heavy clouds.",
        motion_action="Sings earnestly into the lens.",
        smile_intended=False,
    )
    planner._apply_creative(shot_sup_typed, creative_sup_typed, bible, characters=chars)
    assert shot_sup_typed.spec is not None
    assert shot_sup_typed.spec.smile_intended is False
    comp_sup_typed = compiled_mod.compile_shot_for_qc(
        manifest, shot_sup_typed, kind=AssetKind.VIDEO
    )
    assert comp_sup_typed.somber_vocal_mood is True
    assert "Expression register" in VisionJudge.specification(
        shot_sup_typed, manifest, compiled=comp_sup_typed, kind=AssetKind.VIDEO
    )

    # Case C: Planner emits explicit smile_intended=True -> somber gate omitted.
    shot_smile = _lipsync_shot("s003", still_scene="Placeholder.", motion_action="Placeholder.")
    creative_smile = planner.ShotCreative(
        id="s003",
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        setting="Rainy Street",
        still_scene="A bittersweet smile breaks through on Mara's face.",
        motion_action="Sings softly while smiling through tears.",
        smile_intended=True,
    )
    planner._apply_creative(shot_smile, creative_smile, bible, characters=chars)
    assert shot_smile.spec is not None
    assert shot_smile.spec.smile_intended is True
    for kind in (AssetKind.STILL, AssetKind.VIDEO):
        comp = compiled_mod.compile_shot_for_qc(manifest, shot_smile, kind=kind)
        assert comp.somber_vocal_mood is False
        assert "big grin" not in comp.negative_prompt.lower()
        assert "wide smile" not in comp.negative_prompt.lower()
        spec_text = VisionJudge.specification(shot_smile, manifest, compiled=comp, kind=kind)
        assert "Emotional tone:" in spec_text
        assert "Expression register" not in spec_text

    # Digest changes when somber_vocal_mood flips.
    comp_smile_true = compiled_mod.compile_shot_for_qc(manifest, shot_smile, kind=AssetKind.STILL)
    update_shot_spec(shot_smile, smile_intended=False)
    comp_smile_false = compiled_mod.compile_shot_for_qc(manifest, shot_smile, kind=AssetKind.STILL)
    assert comp_smile_true.resolved_intent_digest != comp_smile_false.resolved_intent_digest

    # Case D: B-roll ignores stray smile_intended boolean from ShotCreative.
    broll_shot = Shot(
        id="s004",
        index=1,
        start=4.0,
        end=8.0,
        num_frames=96,
        audio_slice=AudioSlice(path="audio/s004.wav", start=4.0, end=8.0, head_handle=0.0),
        type=ShotType.BROLL,
        framing=Framing.WIDE,
        section="Verse 1",
        setting="Rainy Street",
    )
    broll_creative = planner.ShotCreative(
        id="s004",
        type=ShotType.BROLL,
        framing=Framing.WIDE,
        setting="Rainy Street",
        still_scene="Wet cobblestones reflecting twilight streetlights.",
        motion_action="Rain ripples across puddles.",
        smile_intended=True,
    )
    planner._apply_creative(broll_shot, broll_creative, bible, characters=chars)
    assert broll_shot.spec is not None
    assert broll_shot.spec.smile_intended is None

    # Case E: ShotCreative JSON schema exposes smile_intended for the LLM.
    assert "smile_intended" in planner.ShotCreative.model_json_schema()["properties"]

    # Case F: Empty-scene lipsync->broll conversion clears stray smile_intended.
    empty_shot = _lipsync_shot(
        "s005",
        still_scene="Empty sunlit hallway with wooden benches, no people visible.",
        motion_action="Dust motes drift through quiet morning air.",
        smile_intended=True,
    )
    converted = planner.reconcile_empty_scene_lipsync_shot(
        empty_shot, characters=chars, has_other_lipsync=True
    )
    assert converted is True
    assert empty_shot.type is ShotType.BROLL
    assert empty_shot.spec is not None and empty_shot.spec.smile_intended is None


def test_vision_rubrics_gate_smile_penalties_strictly_on_expression_register() -> None:
    video_note = " ".join(_VIDEO_SCOPE_NOTE.split())
    system_note = " ".join(_SYSTEM.split())
    assert "when 'Expression register' calls for" in video_note
    assert "when no somber 'Expression register' restriction is present" in video_note
    assert (
        "honor that requested expression instead of penalizing it against 'Emotional tone'"
        in video_note
    )
    assert "When no somber 'Expression register' restriction is present" in system_note
    assert "penalizing it against 'Emotional tone'" in system_note
    assert "smile_intended" in prompts.SHOTS_SYSTEM
    assert len(prompts.SHOTS_SYSTEM.split()) < 600


# ---------------------------------------------------------------------------
# 6. Architectural boundary & adversarial performance checks
# ---------------------------------------------------------------------------


def test_smile_predicates_never_imported_outside_planning() -> None:
    src_root = Path(__file__).resolve().parent.parent / "src" / "mvdirector"
    banned = {
        "has_intended_smile_cue",
        "resolve_somber_vocal_mood",
        "is_somber_vocal_mood",
        "prose_requests_smile",
        "shot_requests_smile",
    }
    violations: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        rel = path.relative_to(src_root)
        if rel.parts[0] == "planning":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in banned:
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.Attribute) and node.attr in banned:
                violations.append(f"{rel}:{node.lineno}: .{node.attr}")
    assert violations == []


def test_has_intended_smile_cue_linear_time_on_adversarial_long_input() -> None:
    adversarial_clauses = (
        ("without a wide " * 4000)
        + "toothy grin; "
        + ("not " + "smile " * 4000)
        + ". "
        + ("smile-free " * 2000)
    )
    t0 = time.perf_counter()
    result = prompts.has_intended_smile_cue(adversarial_clauses)
    elapsed = time.perf_counter() - t0
    assert result is False
    assert elapsed < 0.25, f"Expected O(n) runtime, took {elapsed:.3f}s"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Negation only governs a nearby smile token.
        ("she glances back and smiles", True),
        ("looks back over her shoulder with a warm smile", True),
        ("she never looks away from the camera and smiles", True),
        ("fights back the urge, then smiles", True),
        ("not even a faint smile", False),
        ("no warm smile", False),
        ("never once smiling", False),
        # "back" suppresses only in the "fights/holds back a smile" construction.
        ("fights back a smile", False),
        ("holds back her smile", False),
        ("suppressing a grin", False),
    ],
)
def test_smile_cue_negation_is_local_to_the_smile(text: str, expected: bool) -> None:
    assert prompts.has_intended_smile_cue(text) is expected
