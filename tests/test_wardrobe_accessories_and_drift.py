# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit, E2E compiler, QC, linter, adversarial, and stress tests for wardrobe accessories."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from mvdirector.comfy.profiles import PromptDialectSpec
from mvdirector.generation import reference
from mvdirector.generation.runner import ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetState,
    AudioSlice,
    Character,
    Framing,
    Manifest,
    PropDesign,
    RawPromptOverride,
    ReferenceSet,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.planning.compiled import compile_shot_for_qc
from mvdirector.planning.planner import WardrobeReply
from mvdirector.planning.prompt_lint import (
    check_shot_invariants,
    lint_manifest_prompts,
    lint_shot_prompts,
    lint_visual_bible,
)
from mvdirector.planning.renderer import render_negative_prompt
from mvdirector.planning.resolver import ResolveContext, resolve_shot_intent
from mvdirector.planning.wardrobe import (
    MAX_TRANSITION_NEGATIVE_TERMS,
    absent_accessories_for_state,
    compute_per_character_absent_accessories,
    compute_state_sheet_negative_terms,
    compute_transition_negative_terms,
    extract_head_noun,
    is_accessory_affirmatively_mentioned,
    normalize_accessory_phrase,
)
from mvdirector.qc import vision
from mvdirector.qc.vision import VisionJudge, VisionVerdict

ROOT = Path(__file__).resolve().parent.parent


def _base_manifest(
    *,
    character: Character | None = None,
    characters: dict[str, Character] | None = None,
    props: list[PropDesign] | None = None,
    shots: list[Shot] | None = None,
    negative_prompt: str = "blurry, watermark",
) -> Manifest:
    bible = VisualBible(
        style="35mm live-action cinema with natural film grain.",
        palette="Warm amber and cool slate tones.",
        negative_prompt=negative_prompt,
        settings=[
            SetDesign(
                name="Hallway",
                description="Quiet wooden corridor with tall windows.",
                is_exterior=False,
                lighting="Soft afternoon window light.",
            )
        ],
        props=props or [],
    )
    if characters:
        pid = next(iter(characters))
        return Manifest(
            title="Test Song",
            duration=30.0,
            fps=24,
            visual_bible=bible,
            characters=characters,
            primary_character=pid,
            character=characters[pid],
            shots=shots or [],
        )
    default_char = Character(
        name="Nora",
        appearance="Woman in her late 20s with long dark wavy hair and warm brown eyes.",
        invariants="Small scar above left eyebrow.",
        wardrobe=[
            WardrobeState(
                id="arrival",
                description="Fitted navy wool coat over ivory linen dress.",
                accessories=["camel wool coat", "brass hairpins"],
            ),
            WardrobeState(
                id="indoors",
                description="Ivory linen dress with thin black straps, loose hair, no hairpins.",
                accessories=[],
            ),
        ],
    )
    return Manifest(
        title="Test Song",
        duration=30.0,
        fps=24,
        visual_bible=bible,
        character=character or default_char,
        shots=shots or [],
    )


def _shot(
    shot_id: str,
    *,
    start: float = 0.0,
    end: float = 4.0,
    shot_type: ShotType = ShotType.PERFORMANCE,
    wardrobe: str | None = None,
    character: str | None = None,
    characters: list[str] | None = None,
    character_wardrobes: dict[str, str] | None = None,
    props: list[str] | None = None,
    still_scene: str = "Nora stands by the tall window looking toward the light.",
    motion_action: str = "She breathes slowly and shifts her gaze toward the window.",
    framing: Framing = Framing.MEDIUM,
    still_override: str | None = None,
    video_override: str | None = None,
    raw_override: RawPromptOverride | None = None,
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=end,
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav", start=start, end=end, head_handle=0.0
        ),
        num_frames=97,
        type=shot_type,
        section="verse_1",
        setting="Hallway",
        wardrobe=wardrobe,
        character=character,
        characters=characters or [],
        character_wardrobes=character_wardrobes or {},
        props=props or [],
        framing=framing,
        still_prompt=still_scene,
        motion_prompt=motion_action,
        still=AssetState(prompt_override=still_override),
        video=AssetState(prompt_override=video_override),
        raw_override=raw_override,
        spec=ShotSpec(framing=framing, still_scene=still_scene, motion_action=motion_action),
    )


def test_wardrobe_state_accessories_validation_and_sanitization() -> None:
    bidi = "\u202ebrass\u200b hairpins\x07"
    ws = WardrobeState(
        id="bundled",
        description="Heavy wool coat.",
        accessories=f" {bidi} , Brass Hairpins ; velvet beret\nleather gloves ",  # type: ignore[arg-type]
    )
    assert ws.accessories == ["brass hairpins", "velvet beret", "leather gloves"]
    assert WardrobeState(id="plain", description="Shirt.", accessories=None).accessories == []  # type: ignore[arg-type]
    capped = WardrobeState(
        id="many",
        description="Outfit.",
        accessories=[f"item_{i}_" + ("x" * 100) for i in range(25)],
    )
    assert len(capped.accessories) == 16 and all(len(x) <= 80 for x in capped.accessories)
    with pytest.raises(ValueError, match="strings"):
        WardrobeState(id="bad", description="Outfit.", accessories=[123])  # type: ignore[list-item]


def test_legacy_manifest_compatibility_and_schema_sync() -> None:
    assert (
        WardrobeState.model_validate({"id": "base", "description": "Linen shirt."}).accessories
        == []
    )
    c_empty = Character(
        name="Nora",
        appearance="Dark wavy hair.",
        wardrobe=[WardrobeState(id="s1", description="Linen shirt.")],
    )
    assert c_empty.describe("s1") == "Dark wavy hair. Wearing: Linen shirt."
    c_acc = Character(
        name="Nora",
        appearance="Dark wavy hair.",
        wardrobe=[
            WardrobeState(
                id="s1", description="Linen shirt.", accessories=["brass hairpins", "silk scarf"]
            )
        ],
    )
    assert c_acc.state_accessories(None) == ["brass hairpins", "silk scarf"]
    assert "brass hairpins" in c_acc.describe("s1") and "silk scarf" in c_acc.describe("s1")
    committed = json.loads((ROOT / "schemas/manifest.schema.json").read_text(encoding="utf-8"))
    assert committed == Manifest.model_json_schema()
    assert "accessories" in committed["$defs"]["WardrobeState"]["properties"]


def test_planner_wardrobe_reply_coerces_accessories() -> None:
    reply = WardrobeReply.model_validate(
        {
            "id": "winter_coat",
            "description": "Long dark coat.",
            "accessories": "wool scarf; knit beanie, leather gloves",
        }
    )
    assert reply.accessories == ["wool scarf", "knit beanie", "leather gloves"]
    assert (
        WardrobeReply.model_validate(
            {"id": "plain", "description": "Tee.", "accessories": None}
        ).accessories
        == []
    )


def test_negation_aware_and_word_boundary_matching() -> None:
    assert not is_accessory_affirmatively_mentioned("brass hairpins", "Loose hair, no hairpins.")
    assert not is_accessory_affirmatively_mentioned(
        "camel wool coat", "Linen dress without coat or scarf."
    )
    assert not is_accessory_affirmatively_mentioned("velvet beret", "Her velvet beret is absent.")
    assert not is_accessory_affirmatively_mentioned(
        "hat", "She noticed that what shattered was glass."
    )
    assert is_accessory_affirmatively_mentioned(
        "brass hairpins", "She unclips a hairpin from her bun."
    )
    assert is_accessory_affirmatively_mentioned(
        "camel wool coat", "She slips off her coat over a chair."
    )
    assert is_accessory_affirmatively_mentioned("felt hat", "Without a scarf, she holds her hat.")
    assert is_accessory_affirmatively_mentioned("brass hairpins", "A single hair-pin gleams.")
    assert is_accessory_affirmatively_mentioned("silk scarves", "She adjusts her scarf.")
    assert is_accessory_affirmatively_mentioned("round glasses", "Wearing glasses by the desk.")
    assert normalize_accessory_phrase("a pair of brass hairpins") == "brass hairpins"
    assert extract_head_noun("silver nose ring") == "ring"
    assert extract_head_noun("round sunglasses") == "sunglasses"
    assert is_accessory_affirmatively_mentioned(
        "brass hairpins", "Without a coat, Nora's brass hairpin gleams in the window light."
    )
    assert not is_accessory_affirmatively_mentioned(
        "brass hairpins", "Simple dress without coat, scarf, or brass hairpins."
    )


def test_default_state_never_self_negates_when_shot_wardrobe_is_none() -> None:
    s1 = _shot("s01", wardrobe=None, still_scene="Nora gazes calmly down the corridor.")
    manifest = _base_manifest(shots=[s1])
    assert absent_accessories_for_state(manifest.character, None) == []
    assert compute_transition_negative_terms(manifest, s1) == []


def test_previous_state_first_ordering_and_cap() -> None:
    char = Character(
        name="Devon",
        appearance="Short cropped hair.",
        wardrobe=[
            WardrobeState(
                id="s1",
                description="Outdoor.",
                accessories=["fedora hat", "trench coat", "wool scarf", "leather gloves"],
            ),
            WardrobeState(
                id="s2",
                description="Stage.",
                accessories=["tinted sunglasses", "silver cuff", "velvet cape"],
            ),
            WardrobeState(
                id="s3", description="Plain dark sweater, no outerwear or eyewear.", accessories=[]
            ),
        ],
    )
    shots = [
        _shot("s01", start=0.0, end=4.0, wardrobe="s1", still_scene="Devon walks down a lane."),
        _shot(
            "s02", start=4.0, end=8.0, wardrobe="s2", still_scene="Devon stands under spotlights."
        ),
        _shot("s03", start=8.0, end=12.0, wardrobe="s3", still_scene="Devon sits in a quiet room."),
    ]
    terms = compute_transition_negative_terms(_base_manifest(character=char, shots=shots), shots[2])
    assert len(terms) == MAX_TRANSITION_NEGATIVE_TERMS
    assert terms[:3] == ["tinted sunglasses", "silver cuff", "velvet cape"]


def test_same_noun_replacement_and_generic_head_noun_safety() -> None:
    char = Character(
        name="Mara",
        appearance="Short bob hair.",
        wardrobe=[
            WardrobeState(
                id="outdoor",
                description="Red wool coat.",
                accessories=["red wool coat", "silver nose ring", "brass hairpins"],
            ),
            WardrobeState(
                id="rain",
                description="Black rain coat, loose hair, no hairpins.",
                accessories=["black rain coat"],
            ),
        ],
    )
    shot = _shot("s01", wardrobe="rain", still_scene="Mara walks along a wet boulevard.")
    terms = compute_transition_negative_terms(_base_manifest(character=char, shots=[shot]), shot)
    assert "red wool coat" in terms and "coat" not in terms
    assert "silver nose ring" in terms and "ring" not in terms
    assert "brass hairpins" in terms and "hairpin" in terms


def test_legacy_description_absence_cues_fallback() -> None:
    char = Character(
        name="Soren",
        appearance="Tall figure with pale hair.",
        wardrobe=[
            WardrobeState(
                id="cloaked", description="Heavy dark cloak and silver brooch over tunic."
            ),
            WardrobeState(id="bare", description="Linen tunic, no cloak or silver brooch."),
        ],
    )
    shot = _shot("s01", wardrobe="bare", still_scene="Soren stands quietly beside a stone wall.")
    terms = compute_transition_negative_terms(_base_manifest(character=char, shots=[shot]), shot)
    assert "cloak" in terms and "silver brooch" in terms


def test_compiler_boundary_integration_safety_and_dialects() -> None:
    s1 = _shot("s01", wardrobe="arrival", still_scene="Nora steps into the corridor.")
    s2 = _shot("s02", wardrobe="indoors", still_scene="Nora leans by the window in stillness.")
    manifest = _base_manifest(shots=[s1, s2])
    resolved = resolve_shot_intent(manifest, s2, context=ResolveContext(), kind=AssetKind.STILL)
    assert {"brass hairpins", "hairpin", "camel wool coat"} <= set(resolved.negative_terms)
    compiled = compile_shot_for_qc(manifest, s2, kind=AssetKind.STILL)
    assert (
        "brass hairpins" in compiled.negative_prompt
        and "camel wool coat" in compiled.negative_prompt
    )
    assert render_negative_prompt(resolved, dialect=PromptDialectSpec(negative_style="none")) == ""
    sent_neg = render_negative_prompt(
        resolved, dialect=PromptDialectSpec(negative_style="sentences")
    )
    assert sent_neg.startswith("Avoid:") and "brass hairpins" in sent_neg

    c_pos = Character(
        name="Nora",
        appearance="Long dark hair.",
        wardrobe=[
            WardrobeState(
                id="stage",
                description="Ivory linen dress.",
                accessories=["brass hairpins", "leather boots"],
            )
        ],
    )
    s_cu = _shot("s03", wardrobe="stage", framing=Framing.CLOSE_UP, still_scene="Nora gazes ahead.")
    res_cu = resolve_shot_intent(
        _base_manifest(character=c_pos, shots=[s_cu]),
        s_cu,
        context=ResolveContext(),
        kind=AssetKind.STILL,
    )
    assert "brass hairpins" in res_cu.characters[0].wardrobe
    assert "boots" not in res_cu.characters[0].wardrobe.lower()

    def _safety(text: str) -> None:
        if "forbidden_token" in text.lower():
            raise ValueError("Blocked by safety policy")

    c_bad = Character(
        name="Nora",
        appearance="Dark hair.",
        wardrobe=[
            WardrobeState(id="s1", description="Dress.", accessories=["forbidden_token brooch"]),
            WardrobeState(id="s2", description="Plain dress.", accessories=[]),
        ],
    )
    s_act, s_tr = _shot("b1", wardrobe="s1"), _shot("b2", wardrobe="s2")
    m_bad = _base_manifest(character=c_bad, shots=[s_act, s_tr])
    for target in (s_act, s_tr):
        with pytest.raises(ValueError, match="safety policy"):
            resolve_shot_intent(
                m_bad,
                target,
                context=ResolveContext(content_safety_checker=_safety),
                kind=AssetKind.STILL,
            )


def test_self_negation_suppressed_across_spec_overrides_props_and_broll() -> None:
    prop_pin = PropDesign(
        id="vanity_pin", name="Brass Hairpin", description="Brass hairpin on vanity."
    )
    s_spec = _shot(
        "s01", wardrobe="indoors", still_scene="Nora unclips a hairpin from her loose hair."
    )
    s_motion = _shot(
        "s02",
        wardrobe="indoors",
        still_scene="Nora stands by doorway.",
        motion_action="She slips off her coat.",
    )
    s_override = _shot(
        "s03",
        wardrobe="indoors",
        still_scene="Nora stands by doorway.",
        still_override="Nora holds her camel wool coat folded over one forearm.",
        raw_override=RawPromptOverride(
            still="Nora holds her camel wool coat and lifts one brass hairpin."
        ),
    )
    s_prop = _shot(
        "s04", wardrobe="indoors", props=["vanity_pin"], still_scene="Nora gazes at the vanity."
    )
    s_broll = _shot(
        "s05",
        shot_type=ShotType.BROLL,
        wardrobe="indoors",
        still_scene="Sunlight drifts across hallway.",
    )
    manifest = _base_manifest(
        props=[prop_pin], shots=[s_spec, s_motion, s_override, s_prop, s_broll]
    )

    neg_spec = resolve_shot_intent(
        manifest, s_spec, context=ResolveContext(), kind=AssetKind.STILL
    ).negative_terms
    assert (
        "brass hairpins" not in neg_spec
        and "hairpin" not in neg_spec
        and "camel wool coat" in neg_spec
    )
    neg_mot = resolve_shot_intent(
        manifest, s_motion, context=ResolveContext(), kind=AssetKind.VIDEO
    ).negative_terms
    assert "camel wool coat" not in neg_mot and "coat" not in neg_mot
    neg_ov = resolve_shot_intent(
        manifest, s_override, context=ResolveContext(), kind=AssetKind.STILL
    ).negative_terms
    assert not ({"camel wool coat", "coat", "brass hairpins", "hairpin"} & set(neg_ov))
    neg_prop = resolve_shot_intent(
        manifest, s_prop, context=ResolveContext(), kind=AssetKind.STILL
    ).negative_terms
    assert "brass hairpins" not in neg_prop and "hairpin" not in neg_prop
    neg_br = resolve_shot_intent(
        manifest, s_broll, context=ResolveContext(), kind=AssetKind.STILL
    ).negative_terms
    assert "brass hairpins" not in neg_br and "camel wool coat" not in neg_br

    # Overriding out an accidental accessory mention in stale still_prompt restores negatives.
    s_edited = _shot(
        "s06",
        wardrobe="indoors",
        still_scene="Nora wears brass hairpins by the doorway.",
        still_override="Nora stands quietly by the doorway with loose dark hair.",
    )
    neg_ed = resolve_shot_intent(
        _base_manifest(shots=[s_edited]), s_edited, context=ResolveContext(), kind=AssetKind.STILL
    ).negative_terms
    assert "brass hairpins" in neg_ed and "hairpin" in neg_ed


def test_multicharacter_suppresses_global_erasure_but_preserves_per_char_vision_qc() -> None:
    char_a = Character(
        name="Elena",
        appearance="Dark braided hair.",
        wardrobe=[
            WardrobeState(id="study", description="Tweed blazer.", accessories=["round glasses"]),
            WardrobeState(
                id="evening", description="Simple silk dress, no glasses.", accessories=[]
            ),
        ],
    )
    char_b = Character(
        name="Tomas",
        appearance="Curly auburn hair.",
        wardrobe=[
            WardrobeState(
                id="default", description="Charcoal cardigan.", accessories=["wire-rim glasses"]
            )
        ],
    )
    two_shot = _shot(
        "s01",
        character="elena",
        characters=["elena", "tomas"],
        wardrobe="evening",
        character_wardrobes={"elena": "evening", "tomas": "default"},
        still_scene="Elena and Tomas stand side by side talking quietly.",
    )
    manifest = _base_manifest(characters={"elena": char_a, "tomas": char_b}, shots=[two_shot])
    resolved = resolve_shot_intent(
        manifest, two_shot, context=ResolveContext(), kind=AssetKind.STILL
    )
    assert all("glass" not in term.lower() for term in resolved.negative_terms)
    assert compute_per_character_absent_accessories(
        manifest, two_shot, active_still=two_shot.still_prompt
    ) == [("Elena", "evening", ["round glasses"])]
    spec = vision._build_shot_dynamic_spec(two_shot, manifest, kind=AssetKind.STILL)
    assert "Absent accessories for Elena in wardrobe 'evening'" in spec
    assert (
        "must NOT appear on Elena" in spec
        and "round glasses" in spec
        and "wire-rim glasses" in spec
    )


def test_reference_sheet_prompts_and_state_sheet_negatives() -> None:
    manifest = _base_manifest()
    assert "brass hairpins" in prompts.sheet_prompt(manifest, "grid", state_id="arrival")
    sheet_negs = compute_state_sheet_negative_terms(manifest.character, "indoors")
    assert {"brass hairpins", "hairpin", "camel wool coat", "coat"} <= set(sheet_negs)
    assert compute_state_sheet_negative_terms(manifest.character, "arrival") == []

    c_extra = Character(
        name="Nora",
        appearance="Long dark hair.",
        wardrobe=[
            WardrobeState(id="base", description="Dark wool coat.", accessories=["brass hairpins"]),
            WardrobeState(id="stage", description="Ivory dress.", accessories=["silver cuff"]),
        ],
    )
    assert "silver cuff" in prompts.state_sheet_prompt(
        _base_manifest(character=c_extra), "stage", "grid"
    )


def test_reference_generate_candidates_injects_state_sheet_negatives(
    project: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    manifest = _base_manifest()
    base_sheet = project.reference_dir / "base.png"
    base_sheet.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), (240, 240, 240)).save(base_sheet)
    manifest.character.references["arrival"] = ReferenceSet(sheet=project.rel(base_sheet))
    captured: list[dict[str, Any]] = []

    class _Tpl:
        name = "still"

        def accepts(self, key: str) -> bool:
            return key in ("reference_image", "positive_prompt", "negative_prompt")

    class _Comfy:
        def upload(self, path: Path) -> str:
            return path.name

    def _fake_batch(*, base_params: dict[str, Any], **_kw: Any) -> list[Path]:
        captured.append(dict(base_params))
        out = tmp_path / "cand_01.png"
        Image.new("RGB", (512, 512), (220, 220, 220)).save(out)
        return [out]

    monkeypatch.setattr(reference, "render_candidate_batch", _fake_batch)
    reference.generate_candidates(
        project,
        manifest,
        _Comfy(),
        {"still": _Tpl()},
        state_id="indoors",
        count=1,  # type: ignore[arg-type,dict-item]
    )
    neg = str(captured[0]["negative_prompt"])
    assert all(tok in neg for tok in ("brass hairpins", "hairpin", "camel wool coat", "coat"))


def test_runner_legacy_hat_guard_and_fallback_negatives(project: Any) -> None:
    char = Character(
        name="Nora",
        appearance="Long dark hair.",
        wardrobe=[
            WardrobeState(
                id="hat_on", description="Wool coat and felt fedora.", accessories=["felt fedora"]
            ),
            WardrobeState(
                id="hat_off", description="Wool coat, bareheaded, hat off.", accessories=[]
            ),
        ],
    )
    s_hold = _shot(
        "s01", wardrobe="hat_off", still_scene="Nora stands bareheaded, holding her felt fedora."
    )
    s_plain = _shot(
        "s02", wardrobe="hat_off", still_scene="Nora stands quietly under a streetlamp."
    )
    manifest = _base_manifest(character=char, shots=[s_hold, s_plain])
    runner = ShotRunner(
        project, manifest, comfy=None, templates={}, gates=None, policy=None, budget=None
    )  # type: ignore[arg-type]
    assert not (
        {"hat", "cap", "beanie", "fedora", "headwear"}
        & set(runner._still_extra_negative_terms(s_hold))
    )
    neg_plain = runner._still_negative_prompt(s_plain)
    assert "felt fedora" in neg_plain and "fedora" in neg_plain


def test_vision_qc_approved_frame1_delta_and_turnaround_audits(tmp_path: Path) -> None:
    from PIL import Image

    s1 = _shot("s01", wardrobe="arrival", still_scene="Nora enters the corridor.")
    s2 = _shot("s02", wardrobe="indoors", still_scene="Nora stands by the tall window.")
    s2.still.reviewer_approved = True
    manifest = _base_manifest(shots=[s1, s2])

    still_spec = vision._build_shot_dynamic_spec(s2, manifest, kind=AssetKind.STILL)
    assert (
        "Absent accessories for Nora in wardrobe 'indoors'" in still_spec
        and "brass hairpins" in still_spec
    )
    vid_spec = vision._build_shot_dynamic_spec(s2, manifest, kind=AssetKind.VIDEO)
    assert (
        "Temporal absent accessories for Nora in wardrobe 'indoors'" in vid_spec
        and "frames 2 -> N only" in vid_spec
    )
    assert (
        "absent wardrobe-state" in vision._SYSTEM
        and "absent wardrobe-state" in vision._BLIND_AUDITOR_SYSTEM
    )
    assert (
        "absent accessory" in vision._TURNAROUND_SHEET_SYSTEM
        and "absent" in vision._TURNAROUND_VIDEO_SYSTEM
    )

    img_path = tmp_path / "sheet.png"
    Image.new("RGB", (64, 64), (240, 240, 240)).save(img_path)
    captured: list[str] = []

    class _FakeLLM:
        def complete_json(
            self, system: str, content: list[dict[str, Any]], schema: Any, **_kw: Any
        ) -> Any:
            captured.append(
                "\n".join(b.get("text", "") for b in content if b.get("type") == "text")
            )
            return VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)

    judge = VisionJudge(_FakeLLM())  # type: ignore[arg-type]
    judge.judge_reference_sheet(img_path, manifest.character, manifest, state_id="indoors")
    assert "Absent accessories for this state" in captured[-1] and "brass hairpins" in captured[-1]
    judge.judge_turnaround_video(
        {"front": img_path}, manifest.character, manifest, state_id="indoors"
    )
    assert (
        "Absent accessories for state 'indoors'" in captured[-1]
        and "brass hairpins" in captured[-1]
    )


def test_lint_visual_bible_flags_invariant_vs_accessory_conflict() -> None:
    c_bad = Character(
        name="Nora",
        appearance="Long dark hair.",
        invariants="Small scar above left eyebrow, brass hairpins.",
        wardrobe=[
            WardrobeState(id="s1", description="Dress.", accessories=["brass hairpins"]),
            WardrobeState(id="s2", description="Dress, no hairpins.", accessories=[]),
        ],
    )
    assert "bible_invariant_wardrobe_accessory_conflict" in [
        i.rule for i in lint_visual_bible(_base_manifest(character=c_bad))
    ]
    assert "bible_invariant_wardrobe_accessory_conflict" not in [
        i.rule for i in lint_visual_bible(_base_manifest())
    ]


def test_wardrobe_token_drift_catches_real_drift_and_avoids_false_positives() -> None:
    prop_guitar = PropDesign(
        id="guitar", name="Acoustic Guitar", description="Wide woven guitar strap."
    )
    char = Character(
        name="Nora",
        appearance="Woman with straight dark hair and brown eyes.",
        invariants="Small scar above left eyebrow.",
        wardrobe=[
            WardrobeState(
                id="stage",
                description=(
                    "Sleeveless ivory linen dress with thin black straps and fitted wool coat."
                ),
            )
        ],
    )
    drifts = [
        _shot(
            "s01", wardrobe="stage", still_scene="Nora adjusts the wide red strap on her shoulder."
        ),
        _shot(
            "s02",
            wardrobe="stage",
            still_scene="Nora stands in a long-sleeved dress beneath an oversized denim coat.",
        ),
        _shot(
            "s03",
            wardrobe="stage",
            still_scene="Nora tilts her head as curly hair frames her cheek.",
        ),
    ]
    cleans = [
        _shot(
            "s04",
            wardrobe="stage",
            still_scene="The sky is red. Coat billows gently in the breeze.",
        ),
        _shot(
            "s05",
            wardrobe="stage",
            still_scene="Nora wears her cream linen dress with slender ebony straps.",
        ),
        _shot(
            "s06",
            wardrobe="stage",
            still_scene="Nora stands in her wet wool coat and sunlit dress with windblown hair.",
        ),
        _shot(
            "s07",
            wardrobe="stage",
            props=["guitar"],
            still_scene="Nora slings a wide guitar strap across her shoulder.",
        ),
        _shot("s08", wardrobe="stage", still_scene="Nora steps indoors without a red coat."),
        _shot(
            "s09", wardrobe="stage", still_scene="Nora takes off a red jacket and drapes it aside."
        ),
    ]
    manifest = _base_manifest(character=char, props=[prop_guitar], shots=[*drifts, *cleans])

    def _hits(s: Shot) -> list[str]:
        return [
            i.snippet
            for i in lint_shot_prompts(
                manifest, s, still_prompt=s.still_prompt, motion_prompt=s.motion_prompt
            )
            if i.rule == "wardrobe_token_drift"
        ]

    assert any("strap" in x and "wide" in x for x in _hits(drifts[0]))
    assert any("strap" in x and "red" in x for x in _hits(drifts[0]))
    assert any("sleeve" in x for x in _hits(drifts[1])) and any(
        "coat" in x for x in _hits(drifts[1])
    )
    assert any("hair" in x and "curly" in x for x in _hits(drifts[2]))
    for clean in cleans:
        assert _hits(clean) == [], f"Unexpected drift on {clean.id}"


def test_cross_shot_wardrobe_drift_and_multichar_ambiguity_guard() -> None:
    char = Character(
        name="Nora",
        appearance="Dark hair.",
        wardrobe=[WardrobeState(id="plain", description="Simple dark trousers.")],
    )
    s1 = _shot("s01", wardrobe="plain", still_scene="Nora stands with hands near her brown belt.")
    s2 = _shot("s02", wardrobe="plain", still_scene="Nora walks along the hall in a blue belt.")
    m = _base_manifest(character=char, shots=[s1, s2])
    rep = lint_manifest_prompts(
        m, composed_by_shot={s.id: (s.still_prompt, s.motion_prompt) for s in m.shots}
    )
    drift = [i for i in rep.issues if i.rule == "wardrobe_token_drift"]
    assert len(drift) == 1 and drift[0].shot_id == "s02" and "earlier shot s01" in drift[0].message

    c1 = Character(
        name="Elena",
        appearance="Dark hair.",
        wardrobe=[WardrobeState(id="w1", description="Red wool coat.")],
    )
    c2 = Character(
        name="Tomas",
        appearance="Light hair.",
        wardrobe=[WardrobeState(id="w1", description="Black wool coat.")],
    )
    two = _shot(
        "m01",
        character="elena",
        characters=["elena", "tomas"],
        still_scene="Elena speaks while Tomas adjusts his black coat.",
    )
    m2 = _base_manifest(characters={"elena": c1, "tomas": c2}, shots=[two])
    assert [
        i
        for i in lint_shot_prompts(
            m2, two, still_prompt=two.still_prompt, motion_prompt=two.motion_prompt
        )
        if i.rule == "wardrobe_token_drift"
    ] == []


def test_check_shot_invariants_self_negated_prompt_item() -> None:
    s_tr = _shot(
        "s01", wardrobe="indoors", still_scene="Nora unclips a brass hairpin from her hair."
    )
    manifest = _base_manifest(shots=[s_tr])
    compiled_ok = compile_shot_for_qc(manifest, s_tr, kind=AssetKind.STILL)
    assert not any(
        i.rule == "self_negated_prompt_item"
        for i in check_shot_invariants(manifest, s_tr, compiled_ok)
    )
    tampered = compiled_ok.model_copy(
        update={"negative_prompt": f"{compiled_ok.negative_prompt}, brass hairpins"}
    )
    assert any(
        i.rule == "self_negated_prompt_item" and i.severity == "error"
        for i in check_shot_invariants(manifest, s_tr, tampered)
    )


def test_adversarial_redos_and_stress_performance() -> None:
    evil = ("without " + "a-b-" * 200 + ", ") * 10 + "brass hairpins"
    t0 = time.monotonic()
    for _ in range(50):
        is_accessory_affirmatively_mentioned("brass hairpins", evil)
    assert time.monotonic() - t0 < 0.5

    c1 = Character(
        name="Elena",
        appearance="Long wavy dark hair.",
        invariants="Freckles across nose.",
        wardrobe=[
            WardrobeState(
                id="coat_on",
                description="Tailored navy coat and ivory dress.",
                accessories=["navy coat", "brass hairpins"],
            ),
            WardrobeState(
                id="coat_off",
                description="Ivory dress with thin black straps, no coat, no hairpins.",
                accessories=[],
            ),
        ],
    )
    c2 = Character(
        name="Tomas",
        appearance="Short auburn hair.",
        wardrobe=[
            WardrobeState(
                id="stage",
                description="Charcoal jacket and dark trousers.",
                accessories=["silver watch"],
            )
        ],
    )
    shots = [
        _shot(
            f"s{i:02d}",
            start=float(i * 3),
            end=float((i + 1) * 3),
            character="elena",
            characters=["elena", "tomas"] if i % 3 == 0 else ["elena"],
            wardrobe="coat_on" if i < 30 else "coat_off",
            character_wardrobes={"elena": "coat_on" if i < 30 else "coat_off", "tomas": "stage"},
            still_scene="Elena slips off her coat near the doorway."
            if i == 30
            else "Elena looks calmly down the hall.",
        )
        for i in range(60)
    ]
    manifest = _base_manifest(characters={"elena": c1, "tomas": c2}, shots=shots)
    t1 = time.monotonic()
    for s in manifest.shots:
        compiled = compile_shot_for_qc(manifest, s, kind=AssetKind.STILL)
        assert not any(
            i.rule == "self_negated_prompt_item"
            for i in check_shot_invariants(manifest, s, compiled)
        )
        _ = vision._build_shot_dynamic_spec(s, manifest, kind=AssetKind.STILL, compiled=compiled)
    rep = lint_manifest_prompts(
        manifest,
        composed_by_shot={s.id: (s.still_prompt, s.motion_prompt) for s in manifest.shots},
        include_bible=True,
    )
    assert rep.error_count == 0 and not any(i.rule == "wardrobe_token_drift" for i in rep.issues)
    assert time.monotonic() - t1 < 5.0
