# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for SF-131 PR 4: solo-shot exact whole-phrase trait deduplication
against still_scene, with multi-cast safety and near-identical negative boundaries."""

from __future__ import annotations

import pytest

from mvdirector.comfy.profiles import PromptDialectSpec
from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    FaceVisibilityMode,
    Framing,
    IdentityAnchorMode,
    Manifest,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning.renderer import render_still_prompt_with_report
from mvdirector.planning.resolver import ResolveContext, resolve_shot_intent


def _make_scene_dedup_manifest(
    *,
    still_scene: str,
    appearance: str = (
        "adult vocalist in her early 30s, warm olive complexion, warm hazel eyes, "
        "and long wavy auburn hair"
    ),
    invariants: str = (
        "Same hazel eyes and silver crescent earring; long wavy auburn hair; "
        "faint scar near left temple"
    ),
    wardrobe_desc: str = "tailored midnight-blue velvet jacket over ivory silk blouse",
    co_star: Character | None = None,
    framing: Framing = Framing.MEDIUM_CLOSE,
) -> tuple[Manifest, Shot]:
    lead = Character(
        name="Elena",
        appearance=appearance,
        invariants=invariants,
        wardrobe=[WardrobeState(id="base", description=wardrobe_desc)],
    )
    chars: dict[str, Character] = {"lead": lead}
    cids = ["lead"]
    if co_star is not None:
        chars["co_star"] = co_star
        cids.append("co_star")
    shot = Shot(
        id="s01",
        index=0,
        start=0.0,
        end=4.0,
        audio_slice=AudioSlice(path="assets/audio/s01.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
        type=ShotType.LIPSYNC,
        framing=framing,
        section="Verse 1",
        setting="Studio",
        character="lead",
        characters=cids,
        singers=["lead"],
        still_prompt=still_scene,
        motion_prompt="Performer breathes steadily.",
        spec=ShotSpec(
            framing=framing,
            face_visibility=FaceVisibilityMode.FRONTAL,
            still_scene=still_scene,
            motion_action="Performer breathes steadily.",
        ),
    )
    manifest = Manifest(
        title="Scene Dedup Study",
        duration=4.0,
        fps=24,
        character=lead,
        characters=chars,
        visual_bible=VisualBible(
            style="Naturalistic 35mm cinema with tactile grain.",
            palette="Warm amber highlights and cool slate shadows.",
            lighting="Soft directional window key light.",
            settings=[SetDesign(name="Studio", description="Quiet wooden loft with tall windows.")],
        ),
        shots=[shot],
    )
    return manifest, shot


# =============================================================================
# 1. Positive solo-shot deduplication (appearance & invariants vs. still_scene)
# =============================================================================


@pytest.mark.parametrize(
    ("mode", "ref_attached"),
    [(IdentityAnchorMode.FULL, False), (IdentityAnchorMode.MINIMAL, True)],
)
def test_solo_shot_drops_appearance_and_invariant_traits_stated_in_scene(
    mode: IdentityAnchorMode,
    ref_attached: bool,
) -> None:
    scene = (
        "Elena glances sideways toward the tall glass, her warm hazel eyes catching the "
        "morning light as long wavy auburn hair frames the faint scar near left temple."
    )
    manifest, shot = _make_scene_dedup_manifest(still_scene=scene)
    dialect = PromptDialectSpec(still_word_budget=135, identity_anchor_mode=mode)
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(
            dialect=dialect, reference_attached=ref_attached, pin_character_details=True
        ),
    )
    prompt, _ = render_still_prompt_with_report(
        resolved,
        dialect=dialect,
        bound_references=["reference_image"] if ref_attached else None,
    )
    low = prompt.lower()
    # Traits already stated in still_scene appear ONCE (in scene), not repeated 2-3x
    assert low.count("warm hazel eyes") == 1
    assert low.count("hazel eyes") == 1
    assert low.count("long wavy auburn hair") == 1
    assert low.count("faint scar near left temple") == 1
    # Unstated traits survive cleanly
    assert "adult vocalist in her early 30s" in low
    assert "warm olive complexion" in low
    assert "always: silver crescent earring" in low


def test_solo_shot_omits_always_when_all_invariants_already_in_scene() -> None:
    scene = (
        "Elena gazes calmly into the lens, the small scar on her left cheek and "
        "silver crescent earring catching soft window light."
    )
    manifest, shot = _make_scene_dedup_manifest(
        still_scene=scene,
        appearance="adult vocalist in her early 30s, olive skin",
        invariants="small scar on her left cheek; silver crescent earring",
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(pin_character_details=True),
    )
    prompt, _ = render_still_prompt_with_report(resolved)
    assert "Always:" not in prompt
    assert prompt.lower().count("small scar on her left cheek") == 1
    assert prompt.lower().count("silver crescent earring") == 1


def test_solo_scene_dedup_preserves_single_clause_persona_and_never_touches_wardrobe() -> None:
    scene = (
        "Elena adjusts her tailored midnight-blue velvet jacket while dark cropped hair "
        "catches the cool corridor glow."
    )
    manifest, shot = _make_scene_dedup_manifest(
        still_scene=scene,
        appearance="composed adult vocalist in their late 20s with dark cropped hair",
        invariants="dark cropped hair and silver signet ring on left hand",
        wardrobe_desc="tailored midnight-blue velvet jacket over ivory silk blouse",
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(pin_character_details=True),
    )
    prompt, _ = render_still_prompt_with_report(resolved)
    # Single-clause appearance keeps age/persona intact (never deleted by substring match)
    assert "composed adult vocalist in their late 20s with dark cropped hair" in prompt
    # Duplicate invariant phrase dropped; unique ring kept
    assert "Always: silver signet ring on left hand" in prompt
    # Wardrobe is NOT deduplicated against still_scene
    assert "wearing tailored midnight-blue velvet jacket over ivory silk blouse" in prompt


# =============================================================================
# 2. Negative-boundary tests (near-identical traits MUST both survive!)
# =============================================================================


@pytest.mark.parametrize(
    ("scene", "appearance", "invariants", "must_keep_in_char"),
    [
        # 1. Laterality mismatch: left vs right
        (
            "Elena turns slowly, a faint scar on left cheek catching side light.",
            "adult vocalist in her early 30s, warm olive skin",
            "faint scar on right cheek",
            ["faint scar on right cheek"],
        ),
        # 2. Same material/color on different items
        (
            "Elena laughs softly as her silver hoop earrings shimmer in tungsten glow.",
            "adult vocalist in her early 30s, warm olive skin",
            "silver ring on left hand",
            ["silver ring on left hand"],
        ),
        # 3. Cross-clause stitched tokens (no bag-of-words false drop)
        (
            "Elena raises her gold ring on left hand beside the silver chain on right wrist.",
            "adult vocalist in her early 30s, warm olive skin",
            "silver ring on left wrist",
            ["silver ring on left wrist"],
        ),
        # 4. Homonyms in scene ("olive tree", "pale sunlight", "short pause")
        (
            "Elena stands beneath an olive tree in pale sunlight during a short pause.",
            "adult vocalist in her early 30s, pale, olive skin, short dark hair",
            "tiny amber stud",
            ["olive skin", "short dark hair", "pale", "tiny amber stud"],
        ),
        # 5. Distinct color modifier on same anatomy + hyphenated color/compound modifiers
        (
            "Elena lifts a rose-gold ring near a vase while light-brown hair and blue-gray eyes "
            "reflect a warm amber-lit hallway.",
            "adult vocalist in her early 30s, brown hair, gray eyes, warm amber",
            "gold ring; brown hair",
            ["gold ring", "brown hair", "gray eyes", "warm amber"],
        ),
        # 6. Single-word >=7-char scene homonyms must NEVER strip real character traits
        (
            "Elena leans on the bar beside rows of crystal wine glasses, slender birch trees "
            "visible past a weathered wooden pier.",
            "adult vocalist in her early 30s, glasses, slender, weathered",
            "glasses; faint scar on left cheek",
            ["glasses", "slender", "weathered", "faint scar on left cheek"],
        ),
    ],
)
def test_near_identical_distinct_traits_both_survive_scene_dedup(
    scene: str,
    appearance: str,
    invariants: str,
    must_keep_in_char: list[str],
) -> None:
    manifest, shot = _make_scene_dedup_manifest(
        still_scene=scene,
        appearance=appearance,
        invariants=invariants,
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(pin_character_details=True),
    )
    prompt, _ = render_still_prompt_with_report(resolved)
    low = prompt.lower()
    for trait in must_keep_in_char:
        assert trait in low, f"Distinct trait {trait!r} was wrongly dropped: {prompt}"


# =============================================================================
# 3. Multi-cast safety (scene dedup disabled when >= 2 characters in frame)
# =============================================================================


def test_multicast_never_strips_costar_traits_mentioned_in_scene() -> None:
    co_star = Character(
        name="Mateo",
        appearance="tall guitarist in his early 30s, wavy dark hair, warm amber eyes",
        invariants="wavy dark hair; silver cuff on left wrist",
        wardrobe=[WardrobeState(id="base", description="charcoal wool coat")],
    )
    scene = (
        "Elena steps beside Mateo, her wavy dark hair catching side light as "
        "a silver cuff on left wrist glints near the stand."
    )
    manifest, shot = _make_scene_dedup_manifest(
        still_scene=scene,
        appearance="adult vocalist in her early 30s, wavy dark hair, hazel eyes",
        invariants="silver crescent earring",
        co_star=co_star,
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(pin_character_details=True),
    )
    prompt, _ = render_still_prompt_with_report(resolved)
    # Mateo's traits stay anchored on Mateo (not stripped because Elena/scene mentioned them)
    assert "Mateo: tall guitarist in his early 30s, wavy dark hair, warm amber eyes" in prompt
    assert "Always: silver cuff on left wrist" in prompt
    # Elena's traits stay anchored on Elena as well on multi-cast shots
    assert "Elena: adult vocalist in her early 30s, wavy dark hair, hazel eyes" in prompt


# =============================================================================
# 4. Blind-review regression cases (compact path, short-inv anti-regression,
#    clause-0 grammar, no-op punctuation fidelity, >80-char bio safety)
# =============================================================================


def test_scene_dedup_fires_before_compact_allocation_on_tight_115w_budget() -> None:
    scene = (
        "Elena leans calmly against the rain-streaked glass, her warm hazel eyes steady as "
        "long wavy auburn hair catches soft practical tungsten light beside the arched ironwork."
    )
    manifest, shot = _make_scene_dedup_manifest(
        still_scene=scene,
        appearance=(
            "adult vocalist in her early 30s with warm olive complexion, high cheekbones, "
            "warm hazel eyes, delicate freckles across her nose, long wavy auburn hair"
        ),
        invariants=(
            "warm hazel eyes; long wavy auburn hair; silver crescent earring; "
            "faint scar near left temple; braided copper bracelet"
        ),
        wardrobe_desc=(
            "Tailored midnight-blue velvet gown with a high structured collar, "
            "sheer pleated bell sleeves, fitted satin bodice, braided silk trim, "
            "layered chiffon shoulder cape, and embroidered silver cuffs."
        ),
    )
    manifest.visual_bible.style = (
        "Naturalistic 35mm cinema with tactile analog grain, shallow anamorphic optical depth, "
        "and subtle practical halation across textured interior surfaces while preserving crisp "
        "skin micro-detail."
    )
    manifest.visual_bible.palette = (
        "Deep midnight indigo and salt-washed teal shadows balanced against warm amber practical "
        "tungsten highlights and muted antique gold metallic accents throughout."
    )
    manifest.visual_bible.lighting = (
        "Late evening: warm practical tungsten sconce key light raking obliquely across the "
        "cheekbones with cool moonlight filling the rain-streaked glass rafters."
    )
    dialect = PromptDialectSpec(still_word_budget=100)
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(
            dialect=dialect,
            plate_attached=True,
            reference_attached=False,
            pin_character_details=True,
        ),
    )
    prompt, clamps = render_still_prompt_with_report(
        resolved, dialect=dialect, bound_references=["set_image"]
    )
    assert any(c.axis == "budget:character" and c.constraint == "prompt_compacted" for c in clamps)
    assert not any(c.axis == "budget:invariants" for c in clamps)
    # Scene-covered traits are NOT duplicated; freed compact room preserves unique pinned traits
    assert prompt.lower().count("warm hazel eyes") == 1
    assert prompt.lower().count("long wavy auburn hair") == 1
    assert "silver crescent earring" in prompt.lower()
    assert "faint scar near left temple" in prompt.lower()
    assert "braided copper bracelet" in prompt.lower()


def test_dropped_scene_appearance_clause_does_not_reexpose_short_invariant() -> None:
    scene = "Elena turns toward the lamp, her long dark braids catching cool rain."
    manifest, shot = _make_scene_dedup_manifest(
        still_scene=scene,
        appearance="adult vocalist in her early 30s, long dark braids, warm hazel eyes",
        invariants="braids; silver signet ring",
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(pin_character_details=True),
    )
    prompt, _ = render_still_prompt_with_report(resolved)
    assert "Always: silver signet ring" in prompt
    assert "Always: braids" not in prompt


@pytest.mark.parametrize(
    ("mode", "ref_attached"),
    [(IdentityAnchorMode.FULL, False), (IdentityAnchorMode.MINIMAL, True)],
)
def test_clause_zero_drop_strips_leading_with_or_and_and_handles_all_dropped(
    mode: IdentityAnchorMode,
    ref_attached: bool,
) -> None:
    # Dropping clause 0 strips dangling "with " from promoted clause 1
    m1, s1 = _make_scene_dedup_manifest(
        still_scene="Her dark cropped hair catches cool corridor light as Elena pauses.",
        appearance="dark cropped hair, with warm hazel eyes",
        invariants="",
    )
    d = PromptDialectSpec(still_word_budget=135, identity_anchor_mode=mode)
    r1 = resolve_shot_intent(
        m1,
        s1,
        kind=AssetKind.STILL,
        context=ResolveContext(dialect=d, reference_attached=ref_attached),
    )
    p1, _ = render_still_prompt_with_report(
        r1, dialect=d, bound_references=["reference_image"] if ref_attached else None
    )
    assert "elena: with " not in p1.lower()
    assert "elena (with " not in p1.lower()
    assert "warm hazel eyes" in p1.lower()

    # Dropping ALL appearance clauses still renders clean "Elena wearing ..." in FULL & MINIMAL
    m2, s2 = _make_scene_dedup_manifest(
        still_scene="Her dark cropped hair and warm hazel eyes catch corridor light.",
        appearance="dark cropped hair, and warm hazel eyes",
        invariants="",
    )
    r2 = resolve_shot_intent(
        m2,
        s2,
        kind=AssetKind.STILL,
        context=ResolveContext(dialect=d, reference_attached=ref_attached),
    )
    p2, _ = render_still_prompt_with_report(
        r2, dialect=d, bound_references=["reference_image"] if ref_attached else None
    )
    assert "elena wearing tailored midnight-blue velvet jacket" in p2.lower()


def test_noop_punctuation_single_pass_invariants_and_long_single_clause_bio() -> None:
    # 1. Non-matching solo FULL preserves original '.'/';' punctuation in appearance
    m1, s1 = _make_scene_dedup_manifest(
        still_scene="Elena pauses quietly beside the frosted windowpane.",
        appearance="Adult vocalist in her late 20s. Sharp cheekbones; warm olive skin",
        invariants="Same: matching silver cuffs on both wrists",
    )
    r1 = resolve_shot_intent(
        m1, s1, kind=AssetKind.STILL, context=ResolveContext(pin_character_details=True)
    )
    p1, _ = render_still_prompt_with_report(r1)
    assert "Adult vocalist in her late 20s. Sharp cheekbones; warm olive skin" in p1
    # 2. Single-pass invariant parsing preserves semantic "matching" on solo shots
    assert "Always: matching silver cuffs on both wrists" in p1

    # 3. >80-char single-clause bio is NOT falsely dropped when only its first 80 chars match
    long_bio = (
        "composed adult vocalist in their late 20s with dark cropped hair and warm hazel eyes "
        "and a silver nose stud"
    )
    m2, s2 = _make_scene_dedup_manifest(
        still_scene=(
            "A composed adult vocalist in their late 20s with dark cropped hair and "
            "warm hazel gaze turns slowly."
        ),
        appearance=long_bio,
        invariants="",
    )
    r2 = resolve_shot_intent(m2, s2, kind=AssetKind.STILL)
    p2, _ = render_still_prompt_with_report(r2)
    assert "silver nose stud" in p2.lower()
