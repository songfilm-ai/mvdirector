# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for SF-131 PR 3: two-pass compact_text budget packer, mode-aware
character/style compaction, one-pass net-cost invariants/appearance allocation, and UAT
overflow fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mvdirector.bench.canary_corpus import (
    CANARY_TRACKS,
    build_canary_manifest,
    build_compiler_regression_corpus,
)
from mvdirector.comfy.profiles import PromptDialectSpec
from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    FaceVisibilityMode,
    Framing,
    IdentityAnchorMode,
    Manifest,
    PaletteMode,
    PropDesign,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import renderer as renderer_mod
from mvdirector.planning.compiled import CompiledAttempt, render_compiled_attempt
from mvdirector.planning.prompt_lint import check_shot_invariants, lint_shot_prompts
from mvdirector.planning.renderer import (
    BudgetClause,
    _allocate_appearance_and_invariants,
    _condense_clauses,
    _render_character_clause_detailed,
    _still_extra_char_words,
    fit_prompt_budget_with_report,
    render_motion_prompt_with_report,
    render_still_prompt_detailed,
    render_still_prompt_with_report,
)
from mvdirector.planning.resolver import PromptOverlay, ResolveContext, resolve_shot_intent

ROOT = Path(__file__).resolve().parent.parent


def _uat_manifest(
    *,
    framing: Framing = Framing.CLOSE_UP,
    n_chars: int = 1,
    palette_mode: PaletteMode | None = None,
    style: str = (
        "Naturalistic 35mm cinema with tactile analog grain, shallow anamorphic optical depth, "
        "and subtle practical halation across textured interior surfaces while preserving crisp "
        "skin micro-detail."
    ),
    palette: str = (
        "Deep midnight indigo and salt-washed teal shadows balanced against warm amber practical "
        "tungsten highlights and muted antique gold metallic accents throughout."
    ),
) -> tuple[Manifest, Shot]:
    """UAT-sized overflow fixture (30w appearance, 40w wardrobe + accessories, verbose
    invariants, 34w scene, 26w prop description, 59w Style/Palette) that overflows 115-140w
    budgets without two-pass compaction."""
    c1 = Character(
        name="Elena",
        appearance=(
            "adult vocalist in her early 30s with warm olive complexion, high cheekbones, "
            "warm hazel eyes, delicate freckles across her nose, and long wavy auburn hair "
            "falling past her shoulders"
        ),
        invariants=(
            "Same hazel eyes and silver crescent earring; long wavy auburn hair; "
            "faint scar near left temple"
        ),
        wardrobe=[
            WardrobeState(
                id="base",
                description=(
                    "Floor-length midnight-blue velvet gown with a high structured collar, "
                    "sheer pleated bell sleeves, fitted satin bodice, and a glowing silver "
                    "embroidered hem that trails across the floor, paired with black leather "
                    "ankle boots."
                ),
                upper_body=(
                    "Midnight-blue velvet gown bodice with high structured collar, "
                    "sheer pleated bell sleeves, silver filigree choker, and crescent earrings"
                ),
                accessories=["silver filigree choker", "crescent earrings", "studded leather belt"],
            )
        ],
    )
    c2 = Character(
        name="Mateo",
        appearance=(
            "tall guitarist in his early 30s with curly dark hair, warm bronze skin, "
            "dark amber eyes, and short trimmed beard"
        ),
        invariants="Same dark amber eyes and braided leather cuff; small notch in right eyebrow",
        wardrobe=[
            WardrobeState(
                id="base",
                description=(
                    "Tailored charcoal wool overcoat with wide peak lapels over a ribbed cream "
                    "knit turtleneck, indigo trousers, and scuffed oxblood derby boots."
                ),
                upper_body=(
                    "Tailored charcoal wool overcoat lapels over ribbed cream knit turtleneck "
                    "with brass lapel pin"
                ),
                accessories=["brass lapel pin"],
            )
        ],
    )
    c3 = Character(
        name="Sora",
        appearance=(
            "poised cellist in her late 20s with sleek jet-black bob, porcelain skin, "
            "sharp cheekbones, and dark espresso eyes"
        ),
        invariants="Same sleek jet-black bob and thin platinum nose stud",
        wardrobe=[
            WardrobeState(
                id="base",
                description=(
                    "Structured oxblood linen blazer with notched silk collar over a dark "
                    "charcoal blouse, pleated wide-leg trousers, and matte black loafers."
                ),
                upper_body=(
                    "Structured oxblood linen blazer with notched silk collar over dark "
                    "charcoal blouse and pearl drop earrings"
                ),
                accessories=["pearl drop earrings"],
            )
        ],
    )
    all_chars = {"c1": c1, "c2": c2, "c3": c3}
    cids = list(all_chars)[:n_chars]
    scene = (
        "She grips the weathered brass microphone stand with steady poise beside the "
        "rain-streaked conservatory glass, leaning gently forward toward the lens as cool "
        "evening mist drifts behind the arched ironwork."
    )
    prop = PropDesign(
        id="lantern",
        name="Brass Maritime Lantern",
        description=(
            "A heavy 30 cm octagonal weathered brass storm lantern with ribbed glass globe, "
            "soot-darkened vent cap, coiled wire bail handle, and warm glowing oil wick."
        ),
    )
    shot_type = ShotType.PERFORMANCE if framing is Framing.WIDE else ShotType.LIPSYNC
    shot = Shot(
        id="s01",
        index=0,
        start=0.0,
        end=4.0,
        audio_slice=AudioSlice(path="assets/audio/s01.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
        type=shot_type,
        framing=framing,
        section="Verse 1",
        setting="Conservatory",
        character="c1",
        characters=cids,
        singers=["c1"] if shot_type is ShotType.LIPSYNC else [],
        props=["lantern"],
        palette_mode=palette_mode,
        still_prompt=scene,
        motion_prompt="Performer breathes steadily and leans slightly toward the lens.",
        spec=ShotSpec(
            framing=framing,
            face_visibility=FaceVisibilityMode.FRONTAL,
            still_scene=scene,
            motion_action="Performer breathes steadily and leans slightly toward the lens.",
        ),
    )
    manifest = Manifest(
        title="UAT Overflow Study",
        duration=4.0,
        fps=24,
        character=c1,
        characters=all_chars,
        visual_bible=VisualBible(
            style=style,
            palette=palette,
            lighting=(
                "Late evening: warm practical tungsten sconce key light raking obliquely "
                "across the cheekbones with cool moonlight filling the glass rafters."
            ),
            settings=[
                SetDesign(
                    name="Conservatory",
                    description=(
                        "Vaulted Victorian iron-and-glass conservatory lined with rain-streaked "
                        "arched panes, mossy limestone floor tiles, and overgrown potted ferns."
                    ),
                )
            ],
            props=[prop],
        ),
        shots=[shot],
    )
    return manifest, shot


def _compile_uat(
    manifest: Manifest,
    shot: Shot,
    *,
    budget: int = 115,
    plated: bool = True,
    ref_attached: bool = True,
    n_chars: int = 1,
    props_attached: bool = True,
    fallback_wardrobe: bool = False,
    overlays: list[PromptOverlay] | None = None,
) -> CompiledAttempt:
    dialect = PromptDialectSpec(still_word_budget=budget)
    refs = (
        ["reference_image" if i == 0 else f"reference_image_{i + 1}" for i in range(n_chars)]
        if ref_attached
        else []
    )
    if plated:
        refs.append("set_image")
    if props_attached:
        refs.append("prop_image")
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        overlays=overlays or (),
        context=ResolveContext(
            dialect=dialect,
            plate_attached=plated,
            props_attached=props_attached,
            reference_attached=ref_attached,
            pin_character_details=True,
        ),
    )
    return render_compiled_attempt(
        manifest,
        shot,
        resolved,
        kind=AssetKind.STILL,
        bound_ref_roles=refs,
        bound_prop_names={"prop_image": "Brass Maritime Lantern"} if props_attached else None,
        dialect=dialect,
        fallback_wardrobe=fallback_wardrobe,
    )


# 1. Exact fast-path parity when no clause sets compact_text (motion & baseline)


def test_single_pass_fast_path_preserves_exact_behavior_without_compact_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When no BudgetClause sets compact_text, _fit_two_pass_budget is never called."""

    def _forbid_two_pass(*_args: object, **_kwargs: object) -> tuple[str, list[object]]:
        raise AssertionError("_fit_two_pass_budget must not run without compact_text")

    monkeypatch.setattr(renderer_mod, "_fit_two_pass_budget", _forbid_two_pass)
    clauses = [
        BudgetClause("Steady locked-off camera.", "governed", "camera_move"),
        BudgetClause(
            "Performer leans forward across the counter lifting a weathered brass compass "
            "toward the amber lantern light while mist drifts past tall arched windows.",
            "action",
            "motion_action",
        ),
        BudgetClause(
            "Single continuous shot preserving opening frame identity and setting.",
            "setting",
            "continuity",
        ),
    ]
    out, clamps = fit_prompt_budget_with_report(clauses, max_words=20)
    # Single-pass trims action FIRST (to 17w), leaving 0w so continuity is dropped.
    assert "Steady locked-off camera." in out
    assert "Single continuous shot" not in out
    assert any(
        c.axis == "budget:motion_action" and c.clamped_to.startswith("trimmed:") for c in clamps
    )
    assert any(c.axis == "budget:continuity" and c.clamped_to == "dropped" for c in clamps)
    assert not any(c.constraint == "prompt_compacted" for c in clamps)


def test_canary_motion_prompts_match_v2_3_compiler_baseline_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All canary & regression motion prompts bypass _fit_two_pass_budget (byte-identical)."""

    def _forbid_two_pass(*_args: object, **_kwargs: object) -> tuple[str, list[object]]:
        raise AssertionError("_fit_two_pass_budget must never run on motion prompts")

    monkeypatch.setattr(renderer_mod, "_fit_two_pass_budget", _forbid_two_pass)
    baseline = json.loads(
        (ROOT / "src/mvdirector/bench/baselines/v2_3_compiler_baseline.json").read_text(
            encoding="utf-8"
        )
    )
    manifests = [build_canary_manifest(t, include_typed_fields=True) for t in CANARY_TRACKS]
    manifests.extend(m for _, m in build_compiler_regression_corpus())
    word_counts: list[int] = []
    for manifest in manifests:
        for shot in manifest.shots:
            resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.VIDEO)
            prompt, clamps = render_motion_prompt_with_report(resolved)
            word_counts.append(len(prompt.split()))
            assert not any(c.constraint == "prompt_compacted" for c in clamps)
            assert not any(c.clamped_to == "governed_over_budget" for c in clamps)
    assert len(word_counts) >= 99 and max(word_counts) <= baseline["motion_words_max"]


# 2. Two-pass packer mechanics (all-or-nothing upgrades, tier order, no unplated style bloat)


def test_two_pass_upgrades_are_all_or_nothing_and_respect_upgrade_max_words() -> None:
    clauses = [
        BudgetClause("Medium close-up.", "governed", "framing"),
        BudgetClause(
            "Elena walks calmly across the stone courtyard lifting a weathered brass lantern.",
            "action",
            "scene",
        ),
        BudgetClause(
            "Setting: " + " ".join(["stone"] * 18) + " hall.",
            "environment",
            "setting",
            compact_text="Setting: vaulted stone hall.",
        ),
        BudgetClause(
            "Style: " + " ".join(["grainy"] * 20) + " cinema.",
            "setting",
            "style",
            compact_text="Style: 35mm cinema.",
            upgrade_max_words=22,
        ),
    ]
    out, clamps = fit_prompt_budget_with_report(clauses, max_words=38)
    assert "Setting: " + " ".join(["stone"] * 18) + " hall." in out
    assert "Style: 35mm cinema." in out and "grainy" not in out
    comp = [c for c in clamps if c.constraint == "prompt_compacted"]
    assert len(comp) == 1 and comp[0].axis == "budget:style"
    assert not any(c.constraint == "prompt_budget" for c in clamps)

    # Full style needs +23w (total 35w), only 25w budget -> stays strictly at compact_text
    out2, clamps2 = fit_prompt_budget_with_report(
        [
            BudgetClause("Close-up.", "governed", "framing"),
            BudgetClause("Elena listens beside the dark wooden door.", "action", "scene"),
            BudgetClause(
                "Style: " + " ".join(f"w{i}" for i in range(25)) + " look.",
                "setting",
                "style",
                compact_text="Style: 35mm tactile cinema.",
            ),
        ],
        max_words=25,
    )
    assert "Style: 35mm tactile cinema." in out2 and "w0" not in out2
    assert any(c.axis == "budget:style" and c.constraint == "prompt_compacted" for c in clamps2)


# 3. Structural-split clause condenser & one-pass net-cost appearance/invariants


def test_condense_clauses_splits_structurally_without_mid_phrase_adjective_cuts() -> None:
    cases = [
        (
            "Deep midnight indigo and salt-washed teal shadows balanced against warm amber "
            "practical tungsten highlights and muted antique gold metallic accents throughout.",
            10,
            "Deep midnight indigo and salt-washed teal shadows",
        ),
        (
            "Midnight-blue velvet gown with a high structured collar and sheer bell sleeves.",
            10,
            "Midnight-blue velvet gown",
        ),
        (
            "Midnight-blue velvet gown with a high structured collar and sheer bell sleeves.",
            12,
            "Midnight-blue velvet gown with a high structured collar and sheer bell sleeves",
        ),
        (
            "Naturalistic 35mm cinema with tactile analog grain, shallow anamorphic optical depth.",
            10,
            "Naturalistic 35mm cinema with tactile analog grain",
        ),
    ]
    for raw, cap, expected in cases:
        assert _condense_clauses(raw, max_words=cap) == expected


def test_net_cost_allocation_passes_stress_and_canary_regression_fixtures() -> None:
    # 1. Stress fixture (FULL, combined_cap=27 incl. 1w 'Always:' label):
    #    Every pinned trait (incl. scar) survives, zero duplicate 'hazel eyes'.
    stress_app, stress_inv, inv_comp = _allocate_appearance_and_invariants(
        (
            "adult vocalist in her early 30s with warm olive complexion, high cheekbones, "
            "warm hazel eyes, delicate freckles across her nose, and long wavy auburn hair"
        ),
        (
            "Same hazel eyes and silver crescent earring; "
            "long wavy auburn hair; faint scar near left temple"
        ),
        combined_cap=27,
        clause0_cap=12,
    )
    assert inv_comp is False
    assert (
        stress_app == "adult vocalist in her early 30s with warm olive complexion, high cheekbones"
    )
    assert (
        stress_inv
        == "hazel eyes, silver crescent earring, long wavy auburn hair, faint scar near left temple"
    )
    assert len(stress_app.split()) + 1 + len(stress_inv.split()) == 27

    # 2. Canary fixture (canary_corpus.py:916-917):
    #    Single-clause appearance keeps age/persona intact; 'dark cropped hair' stated once.
    canary_app, canary_inv, canary_comp = _allocate_appearance_and_invariants(
        "composed adult vocalist in their late 20s with dark cropped hair",
        "dark cropped hair and silver signet ring on left hand",
        combined_cap=27,
        clause0_cap=12,
    )
    assert canary_comp is False
    assert canary_app == "composed adult vocalist in their late 20s with dark cropped hair"
    assert canary_inv == "silver signet ring on left hand"

    # 3. Oversized invariants + clause 0 exceeding combined_cap compacts invariants & flags it.
    over_app, over_inv, over_comp = _allocate_appearance_and_invariants(
        "adult vocalist in her early 30s with warm olive complexion",
        (
            "silver crescent earring; faint scar near left temple; "
            "braided copper wrist cuff; small turquoise collar brooch; "
            "tiny star tattoo behind right ear; dark emerald ring on index finger"
        ),
        combined_cap=22,
        clause0_cap=10,
    )
    assert over_comp is True
    assert over_app == "adult vocalist in her early 30s with warm olive complexion"
    assert len(over_app.split()) + (1 + len(over_inv.split()) if over_inv else 0) <= 22

    # 4. Leading colon boilerplate ("Always: hazel eyes; Same: silver ring") is stripped cleanly
    col_app, col_inv, _ = _allocate_appearance_and_invariants(
        "woman with warm hazel eyes",
        "Always: hazel eyes; Same: silver crescent earring",
        combined_cap=20,
        clause0_cap=10,
    )
    assert col_app == "woman with warm hazel eyes"
    assert col_inv == "silver crescent earring"
    assert "always:" not in col_inv.lower()


def test_full_solo_extra_char_words_gated_on_base_words_ge_80() -> None:
    manifest, shot = _uat_manifest(framing=Framing.CLOSE_UP, n_chars=1)
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(reference_attached=False, pin_character_details=True),
    )
    assert resolved.identity_anchor_mode is IdentityAnchorMode.FULL
    assert _still_extra_char_words(resolved, base_words=115) == 28
    assert _still_extra_char_words(resolved, base_words=135) == 28
    # Ultra-tight test dialects (<80w) stay strictly bounded with zero bonus
    assert _still_extra_char_words(resolved, base_words=35) == 0


# 4. Checked-in UAT-sized overflow matrix (real reference_image roles)


@pytest.mark.parametrize("budget", [115, 135, 140])
@pytest.mark.parametrize("plated", [True, False], ids=["plated", "unplated"])
@pytest.mark.parametrize("ref_attached", [False, True], ids=["full_noref", "minimal_ref"])
def test_uat_overflow_solo_matrix_preserves_scene_character_env_and_style(
    budget: int,
    plated: bool,
    ref_attached: bool,
) -> None:
    manifest, shot = _uat_manifest(
        framing=Framing.CLOSE_UP if plated else Framing.MEDIUM_CLOSE,
        n_chars=1,
        palette_mode=PaletteMode.WARM,
    )
    compiled = _compile_uat(manifest, shot, budget=budget, plated=plated, ref_attached=ref_attached)
    prompt = compiled.generator_prompt
    if budget == 115:
        assert compiled.budget_compactions, f"Expected compaction at 115w: {prompt}"
    assert [d for d in compiled.budget_drops if "expression" not in d and "cue" not in d] == []
    assert (
        "She grips the weathered brass microphone stand with steady poise beside the "
        "rain-streaked conservatory glass, leaning gently forward toward the lens as cool "
        "evening mist drifts behind the arched ironwork."
    ) in prompt
    assert "Elena" in prompt and "faint scar near left temple" in prompt
    assert "Brass Maritime Lantern" in prompt and "Lighting:" in prompt
    if not plated:
        assert "Setting:" in prompt
    assert "Style:" in prompt and "Palette:" in prompt
    assert "Color tone: warm amber-golden color grading" in prompt
    assert "floor-length" not in prompt.lower() and "accessories:" not in prompt.lower()
    assert ".," not in prompt
    assert compiled.effective_word_budget is not None
    assert len(prompt.split()) <= compiled.effective_word_budget
    assert check_shot_invariants(manifest, shot, compiled) == []


@pytest.mark.parametrize(
    ("framing", "n_chars", "plated", "fallback_wardrobe"),
    [
        (Framing.CLOSE_UP, 1, True, True),
        (Framing.MEDIUM, 1, True, True),
        (Framing.MEDIUM, 2, True, False),
        (Framing.MEDIUM, 2, False, False),
        (Framing.WIDE, 3, True, False),
        (Framing.WIDE, 3, False, False),
    ],
)
def test_uat_overflow_multicast_and_fallback_wardrobe_at_115w(
    framing: Framing,
    n_chars: int,
    plated: bool,
    fallback_wardrobe: bool,
) -> None:
    manifest, shot = _uat_manifest(framing=framing, n_chars=n_chars)
    compiled = _compile_uat(
        manifest, shot, n_chars=n_chars, plated=plated, fallback_wardrobe=fallback_wardrobe
    )
    prompt = compiled.generator_prompt
    assert compiled.budget_compactions
    assert [d for d in compiled.budget_drops if "expression" not in d and "cue" not in d] == []
    assert "weathered brass microphone stand" in prompt and "arched ironwork" in prompt
    assert "Style:" in prompt and "Palette:" in prompt and "Lighting:" in prompt
    if not plated:
        assert "Setting:" in prompt
    if fallback_wardrobe:
        assert "sheer pleated bell sleeves" in prompt.lower()
    assert compiled.effective_word_budget is not None
    assert len(prompt.split()) <= compiled.effective_word_budget
    assert check_shot_invariants(manifest, shot, compiled) == []


@pytest.mark.parametrize(
    ("style", "palette"),
    [
        (
            "Hand-drawn 2D cel animation with crisp ink linework, expressive brush shadows, "
            "and sunlit watercolor background washes across every frame.",
            "Cerulean sky blue and coral dusk rose contrasted with warm parchment highlights "
            "and charcoal ink contours.",
        ),
        (
            "Tactile stop-motion puppet cinematography with handcrafted felt textures, "
            "miniature practical bulbs, and shallow macro lens depth.",
            "Burnt sienna wool and mossy sage shadows paired with honeyed tungsten highlights "
            "and weathered brass accents.",
        ),
    ],
)
def test_uat_overflow_generalizes_across_stylized_and_animated_visual_bibles(
    style: str,
    palette: str,
) -> None:
    manifest, shot = _uat_manifest(framing=Framing.MEDIUM_CLOSE, style=style, palette=palette)
    compiled = _compile_uat(manifest, shot, plated=False)
    prompt = compiled.generator_prompt
    assert "Style:" in prompt and "Palette:" in prompt
    assert "Setting:" in prompt and "Lighting:" in prompt and "arched ironwork" in prompt
    assert check_shot_invariants(manifest, shot, compiled) == []


def test_check_shot_invariants_validates_effective_word_budget_and_keeps_plain_lint_at_150() -> (
    None
):
    manifest, shot = _uat_manifest(framing=Framing.MEDIUM, n_chars=2)
    compiled = _compile_uat(manifest, shot, budget=180, n_chars=2, props_attached=False)
    assert compiled.effective_word_budget == 230
    assert check_shot_invariants(manifest, shot, compiled) == []

    over_compiled = compiled.model_copy(
        update={
            "generator_prompt": "Medium shot, face clearly visible. " + ("word " * 240),
            "effective_word_budget": 120,
        }
    )
    assert any(
        i.rule == "still_word_budget_overrun"
        for i in check_shot_invariants(manifest, shot, over_compiled)
    )
    assert any(
        i.rule == "still_word_budget_overrun"
        for i in lint_shot_prompts(
            manifest, shot, still_prompt="Medium shot. " + ("word " * 155), motion_prompt=""
        )
    )


def test_render_still_prompt_detailed_and_with_report_match_exactly() -> None:
    manifest, shot = _uat_manifest(framing=Framing.CLOSE_UP, n_chars=1)
    dialect, refs = PromptDialectSpec(still_word_budget=115), ["reference_image", "set_image"]
    for pin, expected_budget in ((True, 137), (False, 127)):
        ctx = ResolveContext(
            dialect=dialect, reference_attached=True, plate_attached=True, pin_character_details=pin
        )
        res = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL, context=ctx)
        p1, c1 = render_still_prompt_with_report(res, dialect=dialect, bound_references=refs)
        p2, c2, budget = render_still_prompt_detailed(res, dialect=dialect, bound_references=refs)
        assert p1 == p2 and c1 == c2 and budget == expected_budget


# 5. Blind-review regression & boundary tests


def test_tier_priority_prevents_setting_from_evicting_action_or_environment() -> None:
    scene_30 = " ".join(f"action{i}" for i in range(1, 31))
    clauses = [
        BudgetClause("Close-up portrait, eye-level lens, face visible.", "governed", "framing"),
        BudgetClause("Picture 1 defines Elena's face and outfit.", "refs", "refs"),
        BudgetClause(
            "Elena: tall adult vocalist with long wavy auburn hair and velvet gown.",
            "identity",
            "character",
            compact_text="Elena: adult vocalist wearing velvet gown.",
        ),
        BudgetClause(scene_30, "action", "scene"),
        BudgetClause(
            "Lighting: warm tungsten key light raking across cheekbones.",
            "setting",
            "lighting",
            compact_text="Lighting: warm tungsten key.",
        ),
        BudgetClause(
            "Style: 35mm cinema with fine halation and cool slate shadows.",
            "setting",
            "style",
            compact_text="Style: 35mm cinema, fine halation.",
        ),
    ]
    out, clamps = fit_prompt_budget_with_report(clauses, max_words=40)
    assert "action1" in out and not any(
        c.axis == "budget:scene" and c.clamped_to == "dropped" for c in clamps
    )

    env_clauses = [
        BudgetClause("Medium shot, eye-level lens.", "governed", "framing"),
        BudgetClause("Performer pauses by the glass.", "action", "scene"),
        BudgetClause(
            "Setting: cavernous timber conservatory with rain-streaked windows and wet flagstones.",
            "environment",
            "setting",
            compact_text="Setting: rain-streaked timber conservatory with wet slate flagstones.",
        ),
        BudgetClause(
            "Style: 35mm cinema with fine grain and warm highlights.",
            "setting",
            "style",
            compact_text="Style: 35mm cinema, fine grain.",
        ),
    ]
    env_out, env_clamps = fit_prompt_budget_with_report(env_clauses, max_words=18)
    assert "Setting:" in env_out and not any(
        c.axis == "budget:setting" and c.clamped_to == "dropped" for c in env_clamps
    )

    manifest, shot = _uat_manifest(framing=Framing.CLOSE_UP, n_chars=1)
    assert shot.spec is not None
    shot.spec.mirror_staging = True
    shot.spec.diegetic_text = "OPEN LATE"
    compiled = _compile_uat(manifest, shot)
    assert "weathered brass microphone stand" in compiled.generator_prompt
    assert not any("budget:scene->dropped" in d for d in compiled.budget_drops)


def test_pass2_upgrade_order_max_chars_and_pass3_flavor() -> None:
    clauses = [
        BudgetClause("Medium shot.", "governed", "framing"),
        BudgetClause(
            "Character full description with eight words total here.",
            "identity",
            "character",
            compact_text="Character compact.",
        ),
        BudgetClause(
            "Setting full description with eight words total here.",
            "environment",
            "setting",
            compact_text="Setting compact.",
        ),
        BudgetClause(
            "Style full description with eight words total here.",
            "setting",
            "style",
            compact_text="Style compact.",
        ),
        BudgetClause(
            "Flavor cue text with extra words.",
            "flavor",
            "cue",
            compact_text="Flavor short.",
        ),
    ]
    out_env, _ = fit_prompt_budget_with_report(clauses, max_words=15)
    assert "Setting full description" in out_env and "Character compact." in out_env
    assert "Style compact." in out_env
    out_id, _ = fit_prompt_budget_with_report(clauses, max_words=21)
    assert "Setting full description" in out_id and "Character full description" in out_id
    assert "Style compact." in out_id
    out_flav, clamps_flav = fit_prompt_budget_with_report(clauses, max_words=23)
    assert "Flavor short." in out_flav
    assert any(c.axis == "budget:cue" and c.constraint == "prompt_compacted" for c in clamps_flav)
    out_chars, _ = fit_prompt_budget_with_report(clauses, max_words=50, max_chars=90)
    assert len(out_chars) <= 90


def test_net_cost_allocation_on_app_clause_1_and_post_eviction_guard() -> None:
    app, inv, comp = _allocate_appearance_and_invariants(
        "adult vocalist in early 30s, long dark braids",
        "long dark braids",
        combined_cap=9,
        clause0_cap=6,
    )
    assert comp is False and app == "adult vocalist in early 30s, long dark braids" and inv == ""

    app2, inv2, comp2 = _allocate_appearance_and_invariants(
        "adult vocalist in her early 30s with warm olive complexion, high cheekbones, dimpled chin",
        "faint scar near left temple",
        combined_cap=14,
        clause0_cap=10,
    )
    assert comp2 is True and inv2 == ""
    assert "high cheekbones" not in app2 and "dimpled chin" not in app2


def test_minimal_compact_never_exceeds_full_when_unpinned_and_preserves_demeanor_and_scale() -> (
    None
):
    manifest, shot = _uat_manifest(framing=Framing.CLOSE_UP, n_chars=1)
    assert manifest.character is not None
    w0 = manifest.character.wardrobe[0]
    w0.description, w0.accessories = "Midnight-blue velvet gown with a high structured collar.", []
    ctx = ResolveContext(reference_attached=True, pin_character_details=False)
    resolved = resolve_shot_intent(manifest, shot, kind=AssetKind.STILL, context=ctx)
    full_c, _ = _render_character_clause_detailed(resolved, compact=False)
    comp_c, _ = _render_character_clause_detailed(resolved, compact=True)
    assert len(comp_c.split()) <= len(full_c.split())

    m2, s2 = _uat_manifest(framing=Framing.CLOSE_UP, n_chars=1)
    ov = PromptOverlay(
        source="qc_retry",
        priority=2,
        character_demeanor="defiant fierce intensity with clenched jaw",
    )
    assert "defiant fierce intensity" in _compile_uat(m2, s2, overlays=[ov]).generator_prompt

    m3, s3 = _uat_manifest(framing=Framing.WIDE, n_chars=2)
    chars3 = list(m3.characters.values())
    chars3[0].scale_anchor, chars3[1].scale_anchor = "petite 5'1\" frame", "towering 6'5\" frame"
    p3 = _compile_uat(m3, s3, n_chars=2, props_attached=False).generator_prompt
    assert "petite 5'1\" frame" in p3 and "towering 6'5\" frame" in p3


def test_condense_clauses_adversarial_structural_boundaries() -> None:
    assert (
        _condense_clauses(
            "tall slim young man with black and silver braided dreadlocks "
            "falling past his shoulders",
            max_words=8,
        )
        == "tall slim young man"
    )
    out2 = _condense_clauses(
        "Distressed vintage black and white checkered wool tailored blazer over an ivory shirt",
        max_words=8,
    )
    assert "blazer" in out2 and out2 != "Distressed vintage black"
    out3 = _condense_clauses(
        "35mm cinema (shot on anamorphic lenses with heavy halation)", max_words=6
    )
    assert out3.count("(") == out3.count(")")
    out4 = _condense_clauses(
        "ivory silk shirt tucked under dark woven suspenders with brass clips", max_words=6
    )
    assert out4 == "ivory silk shirt" and not out4.endswith("tucked")
    out5 = _condense_clauses(
        "Late evening: warm practical tungsten sconce key light raking obliquely across the "
        "cheekbones with cool moonlight spilling through wet leaded conservatory glass.",
        max_words=11,
    )
    assert "across the cheekbones" in out5 and not out5.endswith("raking obliquely")
    # Morphological past-participle / -ly / copula guards without any participle word list
    for raw, cap, expected in (
        (
            "Midnight-blue velvet gown lined with crimson satin and trimmed with delicate lace",
            10,
            "Midnight-blue velvet gown lined with crimson satin",
        ),
        (
            "Structured wool coat accented with brass buttons or paired with leather gloves",
            9,
            "Structured wool coat accented with brass buttons",
        ),
        (
            "Naturalistic 35mm film richly accented with practical halation and deep grain",
            6,
            "Naturalistic 35mm film",
        ),
        (
            "Indigo velvet tapestry studded with turquoise beads over weathered oak planks",
            5,
            "Indigo velvet tapestry",
        ),
        (
            "The vaulted conservatory is bathed in cool moonlight and warm amber glow",
            4,
            "The vaulted conservatory",
        ),
        # Negative noun-boundary checks: never strip -ed/-eed/-ing nouns before prepositions
        (
            "A carved wooden bed with tarnished brass posts and sheer canopy",
            5,
            "A carved wooden bed",
        ),
        ("Warm amber tweed with brushed nickel collar pins and dark trim", 5, "Warm amber tweed"),
        (
            "Silver filigree earring with tiny sapphire drop and delicate chain",
            5,
            "Silver filigree earring",
        ),
        (
            "Soft golden lighting against dark rain-slicked brick alley walls",
            5,
            "Soft golden lighting",
        ),
    ):
        assert _condense_clauses(raw, max_words=cap) == expected
    lead_p = _condense_clauses(
        "(shot on vintage anamorphic lenses with heavy practical halation) 35mm cinema", max_words=6
    )
    assert lead_p.count("(") == lead_p.count(")")


def test_bicolor_invariants_survive_lead_stripping_and_negative_net_cost_minimal() -> None:
    # Boilerplate lead stripped BEFORE balanced 'and' split -> bicolor invariants stay whole
    m, s = _uat_manifest(framing=Framing.MEDIUM, n_chars=1)
    assert m.character is not None
    m.character.appearance = "tall vocalist with sleek black hair, warm brown eyes"
    m.character.invariants = (
        "Same black and white checkered bandana; Always gold and silver hoop earrings"
    )
    comp = _compile_uat(m, s, budget=180, plated=True, ref_attached=False, props_attached=False)
    assert "black and white checkered bandana" in comp.generator_prompt.lower()
    assert "gold and silver hoop earrings" in comp.generator_prompt.lower()
    # Negative-net-cost appearance clause covering remaining invariants obeys compact <= full
    m2, s2 = _uat_manifest(framing=Framing.CLOSE_UP, n_chars=1)
    assert m2.character is not None
    m2.character.appearance = (
        "tall woman in dark overcoat, warm hazel eyes, delicate freckles, long wavy auburn hair"
    )
    m2.character.invariants = "warm hazel eyes; delicate freckles; long wavy auburn hair"
    m2.character.wardrobe[0].upper_body = "dark wool coat"
    r2 = resolve_shot_intent(
        m2,
        s2,
        kind=AssetKind.STILL,
        context=ResolveContext(reference_attached=True, pin_character_details=True),
    )
    full2, _ = _render_character_clause_detailed(r2, compact=False)
    comp2, _ = _render_character_clause_detailed(r2, compact=True)
    assert len(comp2.split()) <= len(full2.split())


def test_compiled_attempt_legacy_deserialization_video_overrun_and_user_owned_exemption() -> None:
    legacy = CompiledAttempt.model_validate(
        {
            "shot_id": "s01",
            "kind": "still",
            "shot_type": "lipsync",
            "framing": "medium",
            "generator_prompt": "Medium shot of Elena.",
        }
    )
    assert legacy.budget_compactions == [] and legacy.effective_word_budget is None
    manifest, shot = _uat_manifest(framing=Framing.MEDIUM, n_chars=1)
    over_video = CompiledAttempt(
        shot_id=shot.id,
        kind=AssetKind.VIDEO,
        shot_type=shot.type,
        framing=shot.framing,
        generator_prompt="Slow dolly forward. " + ("word " * 110),
        effective_word_budget=90,
    )
    assert any(
        i.rule == "motion_word_budget_overrun"
        for i in check_shot_invariants(manifest, shot, over_video)
    )
    user_still = CompiledAttempt(
        shot_id=shot.id,
        kind=AssetKind.STILL,
        shot_type=shot.type,
        framing=shot.framing,
        generator_prompt="Medium shot. " + ("word " * 220),
        effective_word_budget=115,
        user_owned=True,
    )
    assert not any(
        i.rule == "still_word_budget_overrun"
        for i in check_shot_invariants(manifest, shot, user_still)
    )
    # Exact <80w boundary: 79w disables compact_sections & FULL reserve; 80w enables both
    for b_val, expect_comp, expect_extra in ((79, False, 0), (80, True, 28)):
        d_b = PromptDialectSpec(still_word_budget=b_val)
        r_b = resolve_shot_intent(
            manifest,
            shot,
            kind=AssetKind.STILL,
            context=ResolveContext(
                dialect=d_b, reference_attached=False, pin_character_details=True
            ),
        )
        assert _still_extra_char_words(r_b, base_words=b_val) == expect_extra
        _, c_b, _ = render_still_prompt_detailed(r_b, dialect=d_b)
        assert any(c.constraint == "prompt_compacted" for c in c_b) is expect_comp


def test_medium_wide_compaction_only_uses_upper_body_with_matching_body_sheet() -> None:
    manifest, shot = _uat_manifest(framing=Framing.WIDE, n_chars=2)
    chars = list(manifest.characters.values())
    chars[0].wardrobe[0].description = "Velvet tunic, crimson pleated skirt, tall lace-up boots."
    chars[0].wardrobe[0].upper_body = "Velvet tunic collar"
    chars[0].wardrobe[0].accessories = []
    chars[1].wardrobe[0].description = "Charcoal coat, indigo trousers, oxblood derby boots."
    chars[1].wardrobe[0].upper_body = "Charcoal coat lapels"
    chars[1].wardrobe[0].accessories = []
    # 1. FULL no-ref on WIDE never substitutes upper_body
    res_full = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(reference_attached=False, pin_character_details=True),
    )
    assert (
        "crimson pleated skirt"
        in _render_character_clause_detailed(res_full, compact=True)[0].lower()
    )
    # 2. MINIMAL + fallback_wardrobe or face/profile/3Q refs never substitute upper_body
    res_min = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(reference_attached=True, pin_character_details=True),
    )
    for fb, refs in (
        (True, ["reference_image", "reference_image_2"]),
        (False, ["reference_face", "reference_profile"]),
        (False, ["reference_three_quarter"]),
    ):
        txt = _render_character_clause_detailed(
            res_min, fallback_wardrobe=fb, bound_references=refs, compact=True
        )[0].lower()
        assert "crimson pleated skirt" in txt and "indigo trousers" in txt
    # 3. Per-slot mixed refs: slot 0 body sheet + slot 1 face-only (and vice versa)
    mix_a = _render_character_clause_detailed(
        res_min, bound_references=["reference_image", "reference_image_2_face"], compact=True
    )[0].lower()
    assert "velvet tunic collar" in mix_a and "crimson pleated skirt" not in mix_a
    assert "indigo trousers" in mix_a
    mix_b = _render_character_clause_detailed(
        res_min, bound_references=["reference_face", "reference_image_2"], compact=True
    )[0].lower()
    assert "crimson pleated skirt" in mix_b and "charcoal coat lapels" in mix_b
    assert "indigo trousers" not in mix_b
