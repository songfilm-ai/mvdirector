# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for SF-131 PR 1: typed WardrobeState.upper_body with staleness guard,
MotionFacts-driven hand_invariants gating, scrub-before-merge, and prompt hygiene."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mvdirector.models import (
    ActionZone,
    AssetKind,
    AudioSlice,
    Character,
    FaceVisibilityMode,
    Framing,
    IdentityAnchorMode,
    Manifest,
    MotionFacts,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
    shot_prose_fingerprint,
    wardrobe_source_fingerprint,
)
from mvdirector.planning.planner import (
    BibleReply,
    CharacterReply,
    SetReply,
    WardrobeReply,
    _write_bible,
)
from mvdirector.planning.prompt_lint import lint_shot_prompts
from mvdirector.planning.renderer import _polish_hygiene, render_still_prompt
from mvdirector.planning.resolver import (
    CharacterRenderInfo,
    ResolveContext,
    ResolvedShotIntent,
    resolve_shot_intent,
)
from mvdirector.planning.wardrobe import absent_accessories_for_state, wardrobe_text_for_framing
from mvdirector.qc.vision import _build_specification

ROOT = Path(__file__).resolve().parent.parent


def _make_manifest(
    *,
    framing: Framing = Framing.CLOSE_UP,
    camera_side: str = "",
    appearance: str = "Woman in her early 30s with olive skin and wavy dark hair.",
    wardrobe_desc: str = (
        "Floor-length midnight-blue velvet gown with a high structured collar and glowing "
        "hem that trails across the floor, braided silver belt, black leather boots."
    ),
    upper_body: str = (
        "Midnight-blue velvet gown bodice with high structured collar, sheer sleeves, "
        "silver filigree choker, and crescent earrings"
    ),
    upper_body_source_hash: str = "",
    accessories: list[str] | None = None,
    invariants: str = "faint scar near left temple, leather boots",
    hand_invariants: str = "three thin brass rings on right hand",
    still_scene: str = "Performer looks calmly toward the lens under warm window light.",
    motion_facts: MotionFacts | None = None,
    face_visibility: FaceVisibilityMode = FaceVisibilityMode.FRONTAL,
    style: str = "Naturalistic 35mm cinema with tactile grain.",
) -> tuple[Manifest, Shot]:
    acc = (
        accessories
        if accessories is not None
        else ["silver filigree choker", "crescent earrings", "studded belt"]
    )
    char = Character(
        name="Elena",
        appearance=appearance,
        invariants=invariants,
        hand_invariants=hand_invariants,
        wardrobe=[
            WardrobeState(
                id="base",
                description=wardrobe_desc,
                upper_body=upper_body,
                upper_body_source_hash=upper_body_source_hash,
                accessories=acc,
            )
        ],
    )
    spec = ShotSpec(
        framing=framing,
        face_visibility=face_visibility,
        still_scene=still_scene,
        motion_action="Subtle breath and calm eye contact.",
        motion_facts=motion_facts,
    )
    shot = Shot(
        id="s01",
        index=0,
        start=0.0,
        end=4.0,
        audio_slice=AudioSlice(path="assets/audio/s01.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
        type=ShotType.LIPSYNC,
        framing=framing,
        camera_side=camera_side,  # type: ignore[arg-type]
        section="Verse 1",
        setting="Studio",
        character="lead",
        characters=["lead"],
        singers=["lead"],
        still_prompt=still_scene,
        motion_prompt="Subtle breath and calm eye contact.",
        spec=spec,
    )
    manifest = Manifest(
        title="Typed Framing Wardrobe Study",
        duration=4.0,
        fps=24,
        character=char,
        characters={"lead": char},
        visual_bible=VisualBible(
            style=style,
            palette="Warm amber and cool slate shadows.",
            lighting="Soft directional window key light.",
            settings=[SetDesign(name="Studio", description="Quiet wooden loft with tall windows.")],
        ),
        shots=[shot],
    )
    return manifest, shot


# =============================================================================
# 1. camera_side == "center" suppression
# =============================================================================


@pytest.mark.parametrize(
    ("camera_side", "expected", "forbidden"),
    [
        ("left", "camera on left side", "camera on center side"),
        ("right", "camera on right side", "camera on center side"),
        ("center", None, "camera on center side"),
        ("", None, "camera on "),
    ],
)
def test_camera_side_only_emits_left_or_right(
    camera_side: str, expected: str | None, forbidden: str
) -> None:
    manifest, shot = _make_manifest(framing=Framing.MEDIUM, camera_side=camera_side)
    resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL)
    prompt = render_still_prompt(resolved)
    assert forbidden not in prompt.lower()
    if expected is not None:
        assert expected in prompt.lower()


# =============================================================================
# 2. Typed WardrobeState.upper_body, staleness guard, schema parity & Vision QC
# =============================================================================


def test_wardrobe_upper_body_schema_validation_and_staleness_guard() -> None:
    # Schema parity: manifest.schema.json exposes upper_body & upper_body_source_hash
    committed = json.loads((ROOT / "schemas" / "manifest.schema.json").read_text(encoding="utf-8"))
    assert committed == Manifest.model_json_schema()
    ws_props = committed["$defs"]["WardrobeState"]["properties"]
    assert "upper_body" in ws_props
    assert "upper_body_source_hash" in ws_props

    # Sanitization & None coercion on both WardrobeState and WardrobeReply
    ws_manual = WardrobeState(
        id="base",
        description="Floor-length crimson kimono with wooden geta sandals.",
        upper_body="  \u202eCrimson silk kimono collar\x07 with gold obi lapels  ",
    )
    assert ws_manual.upper_body == "Crimson silk kimono collar with gold obi lapels"
    # Manual upper_body (no hash) is honored directly
    assert ws_manual.valid_upper_body() == ws_manual.upper_body

    # Planner-stamped hash matches -> valid
    desc = "Floor-length velvet gown, leather boots."
    acc = ["silver choker", "studded belt"]
    ws_stamped = WardrobeState(
        id="base",
        description=desc,
        upper_body="Velvet gown bodice with structured collar and silver choker",
        upper_body_source_hash=wardrobe_source_fingerprint(desc, acc),
        accessories=acc,
    )
    assert ws_stamped.valid_upper_body() == ws_stamped.upper_body

    # UI/API edit to description invalidates stale planner-generated upper_body
    ws_stamped.description = "Crisp white oxford shirt with rolled sleeves."
    assert ws_stamped.valid_upper_body() == ""

    # UI/API edit to accessories also invalidates stale planner-generated upper_body
    ws_acc = WardrobeState(
        id="base",
        description=desc,
        upper_body="Velvet gown bodice with structured collar and silver choker",
        upper_body_source_hash=wardrobe_source_fingerprint(desc, acc),
        accessories=list(acc),
    )
    ws_acc.accessories = ["amber pendant"]
    assert ws_acc.valid_upper_body() == ""

    # WardrobeReply coerces null and list upper_body cleanly via _coerce_text
    reply = WardrobeReply.model_validate(
        {"id": "stage", "description": "Wool jacket.", "upper_body": None}
    )
    assert reply.upper_body == ""
    reply_list = WardrobeReply.model_validate(
        {
            "id": "stage",
            "description": "Wool jacket.",
            "upper_body": ["velvet bodice", "pearl studs"],
        }
    )
    assert "velvet bodice" in reply_list.upper_body and "pearl studs" in reply_list.upper_body

    # Legacy manifest dict deserializes cleanly and omits empty upper_body fields on dump
    legacy = WardrobeState.model_validate({"id": "old", "description": "Linen tunic."})
    assert legacy.upper_body == "" and legacy.upper_body_source_hash == ""
    dumped_legacy = legacy.model_dump()
    assert "upper_body" not in dumped_legacy and "upper_body_source_hash" not in dumped_legacy
    dumped_populated = ws_manual.model_dump()
    assert dumped_populated["upper_body"] == ws_manual.upper_body
    assert "upper_body_source_hash" not in dumped_populated


@pytest.mark.parametrize("framing", [Framing.CLOSE_UP, Framing.MEDIUM_CLOSE])
def test_tight_framing_uses_typed_upper_body_directly_without_prose_parsing(
    framing: Framing,
) -> None:
    manifest, shot = _make_manifest(
        framing=framing,
        wardrobe_desc=(
            "Floor-length midnight-blue velvet gown with glowing hem trailing across the floor, "
            "braided silver belt, and black leather boots."
        ),
        upper_body=(
            "Crisp white oxford collar under midnight-blue velvet bodice, flat cap, "
            "and silver filigree choker"
        ),
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(pin_character_details=True),
    )
    char = resolved.characters[0]
    prompt = render_still_prompt(resolved)

    # Exact typed upper_body is emitted verbatim (even with terms like "oxford" / "flat cap")
    assert char.wardrobe == (
        "Crisp white oxford collar under midnight-blue velvet bodice, flat cap, "
        "and silver filigree choker"
    )
    assert char.wardrobe in prompt
    for forbidden in ("floor-length", "hem", "trails across the floor", "belt", "boots"):
        assert forbidden not in prompt.lower()
    assert "accessories:" not in prompt.lower()
    assert ".," not in prompt
    # Single accessories list stays intact on CharacterRenderInfo for transition negatives
    assert char.accessories == ["silver filigree choker", "crescent earrings", "studded belt"]


def test_medium_and_wide_keep_full_wardrobe_description_not_upper_body() -> None:
    for framing in (Framing.MEDIUM, Framing.WIDE):
        manifest, shot = _make_manifest(framing=framing)
        shot.type = ShotType.PERFORMANCE
        shot.singers = []
        resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL)
        assert resolved.framing is framing
        wardrobe = resolved.characters[0].wardrobe.lower()
        assert "floor-length" in wardrobe
        assert "boots" in wardrobe
        assert "silver filigree choker" in wardrobe
        assert "accessories:" not in wardrobe


def test_stale_upper_body_after_ui_description_edit_falls_back_to_new_description() -> None:
    old_desc = "Floor-length velvet gown with lace collar and black boots."
    acc = ["silver choker"]
    manifest, shot = _make_manifest(
        framing=Framing.CLOSE_UP,
        wardrobe_desc=old_desc,
        upper_body="Velvet gown bodice with lace collar and silver choker",
        upper_body_source_hash=wardrobe_source_fingerprint(old_desc, acc),
        accessories=acc,
    )
    # Simulate Studio UI / Enterprise mutating wardrobe.description directly
    assert manifest.character is not None
    manifest.character.wardrobe[
        0
    ].description = (
        "Tailored saffron linen blazer with brass lapel pin, dark trousers, leather boots."
    )
    resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL)
    wardrobe = resolved.characters[0].wardrobe.lower()
    assert "saffron linen blazer with brass lapel pin" in wardrobe
    assert "velvet gown" not in wardrobe
    assert "trousers" not in wardrobe
    assert "boots" not in wardrobe
    assert "silver choker" in wardrobe
    assert "accessories:" not in wardrobe


def test_legacy_empty_upper_body_uses_scrub_before_merge_without_accessories_label() -> None:
    # Multi-clause legacy description + mixed accessories -> scrubs lower-body clauses and
    # off-frame accessories separately before merging without emitting an "Accessories:" label.
    manifest, shot = _make_manifest(
        framing=Framing.CLOSE_UP,
        wardrobe_desc="Structured linen jacket, dark trousers, and scuffed boots.",
        upper_body="",
        accessories=["brass hairpins", "silk neck scarf", "leather boots"],
    )
    resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL)
    prompt = render_still_prompt(resolved)
    assert (
        resolved.characters[0].wardrobe
        == "Structured linen jacket; brass hairpins, silk neck scarf"
    )
    assert "wearing Structured linen jacket; brass hairpins, silk neck scarf" in prompt
    assert "wearing accessories:" not in prompt.lower()
    assert ".," not in prompt
    for forbidden in ("trousers", "boots"):
        assert forbidden not in prompt.lower()

    # Single-clause mixed legacy description (no upper_body) must NOT be deleted wholesale
    # (allow_empty=False preserves upper garment), while lower-body accessories still drop.
    m_single, s_single = _make_manifest(
        framing=Framing.CLOSE_UP,
        wardrobe_desc="Red leather jacket over a white tee and black jeans.",
        upper_body="",
        accessories=["silver choker", "leather boots"],
    )
    r_single = resolve_shot_intent(m_single, s_single, kind=AssetKind.STILL)
    p_single = render_still_prompt(r_single)
    assert (
        r_single.characters[0].wardrobe
        == "Red leather jacket over a white tee and black jeans; silver choker"
    )
    assert "red leather jacket" in p_single.lower()
    assert "leather boots" not in p_single.lower()
    assert "accessories:" not in p_single.lower()

    # Empty description + mixed accessories -> keeps only visible chest-up accessories cleanly.
    m_acc, s_acc = _make_manifest(
        framing=Framing.CLOSE_UP,
        wardrobe_desc="",
        upper_body="",
        accessories=["brass hairpins", "silk neck scarf", "leather boots"],
    )
    r_acc = resolve_shot_intent(m_acc, s_acc, kind=AssetKind.STILL)
    p_acc = render_still_prompt(r_acc)
    assert r_acc.characters[0].wardrobe == "brass hairpins, silk neck scarf"
    assert "wearing brass hairpins, silk neck scarf" in p_acc
    assert "wearing accessories:" not in p_acc.lower()

    # Empty description + lower-body-only accessories -> omits wearing clause cleanly.
    m2, s2 = _make_manifest(
        framing=Framing.CLOSE_UP,
        wardrobe_desc="",
        upper_body="",
        accessories=["leather boots", "studded belt"],
    )
    r2 = resolve_shot_intent(m2, s2, kind=AssetKind.STILL)
    p2 = render_still_prompt(r2)
    assert r2.characters[0].wardrobe == ""
    assert "wearing " not in p2.lower()


def test_vision_qc_consumes_valid_upper_body_on_tight_shots_and_falls_back_when_stale() -> None:
    desc = "Floor-length velvet gown with high collar and black boots."
    acc = ["silver filigree choker", "studded belt"]
    upper = "Midnight-blue velvet bodice with high structured collar and silver filigree choker"
    manifest, shot = _make_manifest(
        framing=Framing.CLOSE_UP,
        wardrobe_desc=desc,
        upper_body=upper,
        upper_body_source_hash=wardrobe_source_fingerprint(desc, acc),
        accessories=acc,
    )
    # Add second state so absent_accessories_for_state still reads single accessories list
    assert manifest.character is not None
    manifest.character.wardrobe.append(
        WardrobeState(
            id="rehearsal",
            description="Grey cotton hoodie and sneakers.",
            upper_body="Grey cotton hoodie collar and knit beanie",
            accessories=["knit beanie"],
        )
    )
    assert absent_accessories_for_state(manifest.character, "base") == ["knit beanie"]

    spec_tight = _build_specification(shot, manifest, kind=AssetKind.STILL)
    assert upper in spec_tight
    assert "floor-length" not in spec_tight.lower()

    # Mutate description without updating upper_body -> Vision QC falls back to new description
    manifest.character.wardrobe[
        0
    ].description = "Tailored emerald corduroy jacket with brass buttons, leather boots."
    spec_stale = _build_specification(shot, manifest, kind=AssetKind.STILL)
    assert "emerald corduroy jacket" in spec_stale.lower()
    assert "midnight-blue velvet bodice" not in spec_stale.lower()

    # MEDIUM framing uses full description, not upper_body
    m_med, s_med = _make_manifest(framing=Framing.MEDIUM)
    spec_med = _build_specification(s_med, m_med, kind=AssetKind.STILL)
    assert "floor-length" in spec_med.lower()

    # 2-cast CLOSE_UP uses valid upper_body for secondary cast & per-character binding matrix
    partner = Character(
        name="Mateo",
        appearance="Tall guitarist in his early 30s with curly dark hair.",
        wardrobe=[
            WardrobeState(
                id="base",
                description="Charcoal overcoat, indigo trousers, leather boots.",
                upper_body="Charcoal overcoat lapels over ribbed cream turtleneck",
            )
        ],
    )
    m2, s2 = _make_manifest(framing=Framing.CLOSE_UP)
    m2.characters["partner"] = partner
    s2.characters = ["lead", "partner"]
    spec_duet = _build_specification(s2, m2, kind=AssetKind.STILL)
    assert "Charcoal overcoat lapels over ribbed cream turtleneck" in spec_duet
    assert "indigo trousers" not in spec_duet.lower()

    # Empty description + lower-body-only accessories on CLOSE_UP: Vision QC matches resolver
    # (no lower-body leak and no dangling empty "Wardrobe state 'base' for this shot: " line)
    m_low, s_low = _make_manifest(
        framing=Framing.CLOSE_UP,
        wardrobe_desc="",
        upper_body="",
        accessories=["leather boots", "studded belt"],
    )
    spec_low = _build_specification(s_low, m_low, kind=AssetKind.STILL)
    assert "Wardrobe state 'base' for this shot:" not in spec_low
    assert "leather boots" not in spec_low.lower()

    # Single-clause mixed legacy description (no upper_body) is preserved intact in Vision QC
    # (matches main's allow_empty=False behavior so un-replanned projects never lose the outfit)
    m_mix, s_mix = _make_manifest(
        framing=Framing.CLOSE_UP,
        wardrobe_desc="Charcoal ribbed tank top and dark jeans.",
        upper_body="",
        accessories=[],
    )
    spec_mix = _build_specification(s_mix, m_mix, kind=AssetKind.STILL)
    assert (
        "Wardrobe state 'base' for this shot: Charcoal ribbed tank top and dark jeans." in spec_mix
    )

    # Legacy multi-clause description + chest-up/lower-body accessories: Vision QC scrubs
    # before merging with no "Accessories:" prefix leak (matching wardrobe_text_for_framing)
    m_acc, s_acc = _make_manifest(
        framing=Framing.CLOSE_UP,
        wardrobe_desc="Structured linen jacket, dark trousers, and scuffed boots.",
        upper_body="",
        accessories=["brass hairpins", "silk neck scarf", "leather boots"],
    )
    spec_acc = _build_specification(s_acc, m_acc, kind=AssetKind.STILL)
    assert (
        "Wardrobe state 'base' for this shot: Structured linen jacket; "
        "brass hairpins, silk neck scarf"
    ) in spec_acc
    assert "Accessories:" not in spec_acc


def test_wardrobe_text_for_framing_handles_none_and_empty() -> None:
    assert wardrobe_text_for_framing(None, framing=Framing.CLOSE_UP) == ""
    ws = WardrobeState(id="base", description="Structured silk blouse.", upper_body="")
    assert wardrobe_text_for_framing(ws, framing=Framing.MEDIUM) == "Structured silk blouse."


def test_planner_write_bible_stamps_upper_body_source_hash_and_invalidates_on_edit() -> None:
    class _StubLLM:
        def complete_json(self, *, system, content, schema):  # type: ignore[no-untyped-def]
            assert schema is BibleReply
            return BibleReply(
                style="Naturalistic 35mm cinema.",
                palette="Warm amber and cool slate.",
                lighting="Soft directional window light.",
                negative_prompt="blurry, watermark",
                settings=[SetReply(name="Loft", description="Quiet wooden loft.")],
                characters=[
                    CharacterReply(
                        id="lead",
                        name="Elena",
                        appearance="Adult vocalist in her early 30s.",
                        wardrobe=[
                            WardrobeReply(
                                id="stage",
                                description=(
                                    "Floor-length emerald silk gown with velvet collar "
                                    "and ankle boots."
                                ),
                                upper_body="Emerald silk bodice with velvet collar and pearl studs",
                                accessories=["pearl studs", "ankle boots"],
                            ),
                            WardrobeReply(
                                id="plain",
                                description="Simple linen tunic.",
                                upper_body="",
                            ),
                        ],
                    )
                ],
            )

    manifest = Manifest(title="Planner Hash Test", duration=4.0, fps=24)
    _write_bible(manifest, "[Verse 1]\nhello", "warm indie folk", _StubLLM())  # type: ignore[arg-type]
    stage = manifest.character.wardrobe[0]
    plain = manifest.character.wardrobe[1]
    assert stage.upper_body == "Emerald silk bodice with velvet collar and pearl studs"
    assert stage.upper_body_source_hash == wardrobe_source_fingerprint(
        stage.description, stage.accessories
    )
    assert stage.valid_upper_body() == stage.upper_body
    # Empty upper_body gets no hash
    assert plain.upper_body == "" and plain.upper_body_source_hash == ""
    # Mutating description invalidates the stamped hash
    stage.description = "Tailored charcoal blazer."
    assert stage.valid_upper_body() == ""


# =============================================================================
# 3. MotionFacts-driven hand_invariants gating (zero prose regexes)
# =============================================================================


def test_hand_invariants_gated_strictly_by_valid_motion_facts() -> None:
    scene = "Performer gazes softly toward the lens in warm side light."
    motion = "Subtle breath and calm eye contact."
    valid_hash = shot_prose_fingerprint(scene, motion)

    # 1. Explicit hands_in_frame=False omits hand_invariants
    mf_false = MotionFacts(hands_in_frame=False, prose_hash=valid_hash)
    m1, s1 = _make_manifest(framing=Framing.CLOSE_UP, still_scene=scene, motion_facts=mf_false)
    r1 = resolve_shot_intent(
        m1, s1, kind=AssetKind.STILL, context=ResolveContext(pin_character_details=True)
    )
    assert "brass rings" not in r1.characters[0].invariants.lower()
    assert "faint scar near left temple" in r1.characters[0].invariants.lower()

    # 2. Valid action_zone=FACE with hands_in_frame=None omits hand_invariants on CLOSE_UP still
    mf_face = MotionFacts(hands_in_frame=None, action_zone=ActionZone.FACE, prose_hash=valid_hash)
    m2, s2 = _make_manifest(framing=Framing.CLOSE_UP, still_scene=scene, motion_facts=mf_face)
    r2 = resolve_shot_intent(
        m2, s2, kind=AssetKind.STILL, context=ResolveContext(pin_character_details=True)
    )
    assert "brass rings" not in r2.characters[0].invariants.lower()

    # 3. Explicit hands_in_frame=True keeps hand_invariants even when action_zone=FACE
    mf_true = MotionFacts(hands_in_frame=True, action_zone=ActionZone.FACE, prose_hash=valid_hash)
    m3, s3 = _make_manifest(framing=Framing.CLOSE_UP, still_scene=scene, motion_facts=mf_true)
    r3 = resolve_shot_intent(
        m3, s3, kind=AssetKind.STILL, context=ResolveContext(pin_character_details=True)
    )
    assert "brass rings" in r3.characters[0].invariants.lower()

    # 4. Absent OR stale motion_facts keeps main's behavior (hand_invariants kept)
    m4, s4 = _make_manifest(framing=Framing.CLOSE_UP, still_scene=scene, motion_facts=None)
    r4 = resolve_shot_intent(
        m4, s4, kind=AssetKind.STILL, context=ResolveContext(pin_character_details=True)
    )
    assert "brass rings" in r4.characters[0].invariants.lower()

    mf_stale = MotionFacts(
        hands_in_frame=False, action_zone=ActionZone.FACE, prose_hash="0000000000000000"
    )
    m5, s5 = _make_manifest(framing=Framing.CLOSE_UP, still_scene=scene, motion_facts=mf_stale)
    r5 = resolve_shot_intent(
        m5, s5, kind=AssetKind.STILL, context=ResolveContext(pin_character_details=True)
    )
    assert "brass rings" in r5.characters[0].invariants.lower()

    # 5. action_zone=FACE + hands_in_frame=None suppresses ONLY on CLOSE_UP + STILL (not on
    #    MEDIUM_CLOSE, MEDIUM, VIDEO, or HANDS_DETAIL)
    for framing, kind, face_vis in (
        (Framing.MEDIUM_CLOSE, AssetKind.STILL, FaceVisibilityMode.FRONTAL),
        (Framing.MEDIUM, AssetKind.STILL, FaceVisibilityMode.FRONTAL),
        (Framing.CLOSE_UP, AssetKind.VIDEO, FaceVisibilityMode.FRONTAL),
        (Framing.CLOSE_UP, AssetKind.STILL, FaceVisibilityMode.HANDS_DETAIL),
    ):
        mf_z = MotionFacts(hands_in_frame=None, action_zone=ActionZone.FACE, prose_hash=valid_hash)
        mz, sz = _make_manifest(
            framing=framing,
            still_scene=scene,
            motion_facts=mf_z,
            face_visibility=face_vis,
        )
        if framing is Framing.MEDIUM or face_vis is FaceVisibilityMode.HANDS_DETAIL:
            sz.type = ShotType.PERFORMANCE
            sz.singers = []
        rz = resolve_shot_intent(
            mz, sz, kind=kind, context=ResolveContext(pin_character_details=True)
        )
        assert "brass rings" in rz.characters[0].invariants.lower(), (framing, kind, face_vis)


# =============================================================================
# 4. Renderer defense-in-depth punctuation & prompt_lint backstops
# =============================================================================


def test_renderer_defense_in_depth_strips_accessories_label_and_period_comma_joins() -> None:
    direct = ResolvedShotIntent(
        shot_id="s_direct",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        camera_side="center",
        still_scene="Performer stands on Main St., at dusk under amber streetlamps.",
        identity_anchor_mode=IdentityAnchorMode.FULL,
        characters=[
            CharacterRenderInfo(
                id="lead",
                name="Elena",
                appearance="Woman with dark wavy hair.",
                wardrobe="Accessories: silver filigree choker, crescent earrings.",
                invariants="faint scar near left temple.",
            )
        ],
    )
    out = render_still_prompt(direct)
    assert "camera on center side" not in out.lower()
    assert "wearing accessories:" not in out.lower()
    assert "wearing silver filigree choker, crescent earrings" in out
    assert "dark wavy hair, wearing" in out
    assert ".," not in out.replace("St.,", "")
    assert "Main St., at dusk" in out

    assert _polish_hygiene("Woman with dark hair.., wearing silk scarf.") == (
        "Woman with dark hair, wearing silk scarf."
    )
    assert _polish_hygiene("Saying No., turning away.") == "Saying No, turning away."


def test_minimal_mode_period_terminated_clauses_pass_lint_without_period_comma_joins() -> None:
    manifest, shot = _make_manifest(framing=Framing.CLOSE_UP)
    direct = ResolvedShotIntent(
        shot_id="s_minimal",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_scene="Performer gazes toward the lens in warm window light.",
        identity_anchor_mode=IdentityAnchorMode.MINIMAL,
        characters=[
            CharacterRenderInfo(
                id="lead",
                name="Elena",
                appearance="Woman with dark wavy hair.",
                wardrobe="Structured ivory collar.",
                invariants="faint scar near left temple.",
            )
        ],
    )
    out = render_still_prompt(direct)
    assert ".," not in out and ".;" not in out
    issues = lint_shot_prompts(manifest, shot, still_prompt=out, motion_prompt="")
    assert not any("period_comma_join" in i.message for i in issues)


def test_prompt_lint_flags_new_grammar_defects_without_flagging_abbreviations() -> None:
    manifest, shot = _make_manifest(framing=Framing.MEDIUM)
    bad_still = (
        "Medium shot, camera on center side. "
        "Elena: Woman with dark hair., wearing Accessories: silver choker."
    )
    issues = lint_shot_prompts(manifest, shot, still_prompt=bad_still, motion_prompt="")
    msgs = [i.message for i in issues if i.rule == "broken_scrubber_grammar"]
    assert any("camera_on_center_side" in m for m in msgs)
    assert any("wearing_accessories_label" in m for m in msgs)
    assert any("period_comma_join" in m for m in msgs)

    clean_still = (
        "Medium shot of Dr., J., and Elena walking down Main St., Ave., near Mt., "
        "with warm 35mm grain, e.g., amber lamps, 5.8 aperture feel."
    )
    clean_issues = lint_shot_prompts(manifest, shot, still_prompt=clean_still, motion_prompt="")
    assert not any("period_comma_join" in i.message for i in clean_issues)
