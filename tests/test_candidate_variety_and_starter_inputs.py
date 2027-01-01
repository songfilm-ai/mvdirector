# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for starter placeholder-input filtering and Cast & World candidate variety."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from mvdirector import api
from mvdirector.comfy.client import ComfyClient
from mvdirector.config import ComfyConfig
from mvdirector.errors import ConfigError
from mvdirector.generation import candidates as candidates_mod
from mvdirector.generation import plates as plates_mod
from mvdirector.generation import reference as reference_mod
from mvdirector.generation.runner import load_templates
from mvdirector.models import (
    Analysis,
    Character,
    ReferenceSet,
    SetDesign,
    VideoStyle,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.planning.planner import build_manifest
from mvdirector.tuning import is_starter_input, is_starter_input_text


class _CapturingLLM:
    """Minimal stub LLM recording all user messages passed to complete_json."""

    def __init__(self) -> None:
        self.user_messages: list[str] = []

    def complete_json(
        self,
        *,
        system: str,
        content: list[dict[str, Any]],
        schema: Any,
    ) -> Any:
        text_parts = [
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        self.user_messages.append("\n".join(text_parts))
        name = getattr(schema, "__name__", "")
        if name == "BibleReply":
            return schema.model_validate(
                {
                    "concept": "Visual journey driven by the instrumental pulse.",
                    "style": "35mm cinematic color film, tactile grain",
                    "palette": "deep slate blue, warm tungsten gold",
                    "lighting": "high-contrast practical sidelight",
                    "negative_prompt": "blurry, watermark, distorted hands",
                    "interpretation": {
                        "song_meaning": "An atmospheric instrumental journey driven by rhythm.",
                        "emotional_arc": "Builds from quiet tension to kinetic release.",
                        "dominant_motifs": ["rain-slicked glass", "sodium streetlights"],
                        "section_beats": [],
                    },
                    "settings": [
                        {
                            "name": "Glass Conservatory",
                            "description": "Empty iron-and-glass greenhouse at dusk.",
                        }
                    ],
                    "characters": [
                        {
                            "id": "lead",
                            "name": "Soloist",
                            "appearance": "Mid-20s performer in a tailored wool coat.",
                            "wardrobe": [
                                {"id": "main", "description": "Tailored charcoal wool coat"}
                            ],
                        }
                    ],
                }
            )
        if name == "ShotBatchReply":
            return schema.model_validate({"shots": []})
        return schema.model_validate({})


def _capture_comfy(sample_png: bytes) -> tuple[ComfyClient, list[tuple[str, int]]]:
    recorded: list[tuple[str, int]] = []
    seq = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/upload/image":
            return httpx.Response(200, json={"name": "uploaded_ref.png"})
        if path == "/prompt":
            payload = json.loads(request.content.decode("utf-8"))["prompt"]
            text = str(payload.get("1", {}).get("inputs", {}).get("text", ""))
            seed = int(payload.get("2", {}).get("inputs", {}).get("seed", 0))
            recorded.append((text, seed))
            seq["n"] += 1
            return httpx.Response(200, json={"prompt_id": f"p_{seq['n']}"})
        if path.startswith("/history/"):
            pid = path.rsplit("/", 1)[-1]
            return httpx.Response(
                200,
                json={
                    pid: {
                        "status": {"completed": True},
                        "outputs": {
                            "9": {
                                "images": [
                                    {"filename": f"{pid}.png", "subfolder": "", "type": "output"}
                                ]
                            }
                        },
                    }
                },
            )
        if path == "/view":
            return httpx.Response(200, content=sample_png)
        return httpx.Response(200, json={})

    cfg = ComfyConfig(poll_interval=0.001, request_timeout=10.0, job_timeout=30.0)
    client = ComfyClient(cfg, transport=httpx.MockTransport(_handler), sleep=lambda _: None)
    return client, recorded


def test_is_starter_input_text_matches_templates_and_allows_real_songs(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj"
    api.init_project(proj_dir)
    lyrics_path = proj_dir / "inputs" / "lyrics.txt"
    style_path = proj_dir / "inputs" / "style.md"

    lyrics_raw = lyrics_path.read_text(encoding="utf-8")
    style_raw = style_path.read_text(encoding="utf-8")

    assert is_starter_input(lyrics_path, "lyrics.txt") is True
    assert is_starter_input(style_path, "style.md") is True
    assert is_starter_input_text("\ufeff" + lyrics_raw.replace("\n", "\r\n") + "\n ", "lyrics.txt")
    assert is_starter_input_text(style_raw + "\n", "style.md")

    # Genuine lyrics mentioning similar words must NOT be treated as starter placeholder.
    real_lyrics = (
        "[Verse 1]\nReplace this silence with a louder sound\nPaste the skyline on my windshield\n"
    )
    assert is_starter_input_text(real_lyrics, "lyrics.txt") is False
    assert is_starter_input_text("Dreamy shoegaze with warm analog tape haze", "style.md") is False


@pytest.mark.usefixtures("skip_stem_and_gut_passes")
def test_analyze_ignores_unmodified_starter_lyrics(project: Any) -> None:
    # Overwrite lyrics.txt back with the unmodified CLI starter template.
    proj = project
    starter_dir = proj.root.parent / "fresh_template"
    api.init_project(starter_dir)
    (proj.root / "inputs" / "lyrics.txt").write_text(
        (starter_dir / "inputs" / "lyrics.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    _, analyzed = api.analyze(proj.root)
    assert analyzed.lyric_lines == []


def test_plan_and_build_manifest_strip_starter_placeholder_inputs(
    project: Any, analysis: Analysis
) -> None:
    proj = project
    starter_dir = proj.root.parent / "fresh_template_plan"
    api.init_project(starter_dir)
    starter_lyrics = (starter_dir / "inputs" / "lyrics.txt").read_text(encoding="utf-8")
    starter_style = (starter_dir / "inputs" / "style.md").read_text(encoding="utf-8")

    llm = _CapturingLLM()
    build_manifest(
        proj.config,
        analysis,
        starter_lyrics,
        starter_style,
        llm,  # type: ignore[arg-type]
    )

    assert llm.user_messages, "Expected BibleReply prompt to be sent to LLM"
    bible_prompt = llm.user_messages[0]
    assert "Replace this file with your lyrics" not in bible_prompt
    assert "Paste the same lyrics" not in bible_prompt
    assert "Replace this with your brief" not in bible_prompt
    assert "(none provided" in bible_prompt


@pytest.mark.usefixtures("skip_stem_and_gut_passes")
def test_plan_api_strips_starter_lyrics_on_disk(
    project: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = project
    starter_dir = proj.root.parent / "fresh_template_api"
    api.init_project(starter_dir)
    (proj.root / "inputs" / "lyrics.txt").write_text(
        (starter_dir / "inputs" / "lyrics.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (proj.root / "inputs" / "style.md").write_text(
        (starter_dir / "inputs" / "style.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    api.analyze(proj.root)

    llm = _CapturingLLM()
    monkeypatch.setattr(api, "_build_project_llm", lambda *_args, **_kwargs: llm)
    api.plan(proj.root, overwrite=True, video_style=VideoStyle.LIPSYNC)

    assert llm.user_messages
    assert "Replace this file" not in llm.user_messages[0]
    assert "Replace this with your brief" not in llm.user_messages[0]


def test_candidate_prompt_helpers_preserve_canonical_first_and_diversify_rest() -> None:
    base_plate = "Empty coastal lighthouse interior at twilight, 35mm film"
    assert prompts.plate_candidate_prompts(base_plate, 1) == [base_plate]
    plate_variants = prompts.plate_candidate_prompts(base_plate, 4)
    assert len(plate_variants) == 4
    assert plate_variants[0] == base_plate
    assert len(set(plate_variants)) == 4
    for variant in plate_variants[1:]:
        assert variant.startswith(f"{base_plate}.")
        assert "empty" in variant.lower()

    base_char = "4-panel studio turnaround sheet of an indie drummer"
    assert prompts.reference_candidate_prompts(base_char, 1) == [base_char]
    base_variants = prompts.reference_candidate_prompts(base_char, 3, preserve_identity=False)
    assert base_variants[0] == base_char
    assert len(set(base_variants)) == 3
    assert "casting" in base_variants[1].lower()

    locked_variants = prompts.reference_candidate_prompts(base_char, 3, preserve_identity=True)
    assert locked_variants[0] == base_char
    assert len(set(locked_variants)) == 3
    assert "exact same face and identity locked" in locked_variants[1].lower()
    assert locked_variants[1] != base_variants[1]


def test_plates_and_references_send_distinct_prompts_for_ab_candidates(
    project: Any, analysis: Analysis, sample_png: bytes
) -> None:
    proj = project
    manifest = build_manifest(
        proj.config,
        analysis,
        "[Verse 1]\nEchoes across the canyon",
        "Music style: desert folk\nVisual direction: sun-bleached 16mm cinematography",
        None,
    )
    manifest.visual_bible.settings = [
        SetDesign(
            name="Canyon Overlook",
            description="Red sandstone ridge overlooking an arid basin",
        )
    ]
    manifest.characters = {
        "lead": Character(
            name="Lead",
            appearance="Late-20s guitarist with weathered denim jacket",
            wardrobe=[
                WardrobeState(id="base", description="Weathered indigo denim jacket"),
                WardrobeState(id="encore", description="Embroidered black stage shirt"),
            ],
        )
    }
    proj.save_manifest(manifest)

    from mvdirector.retry import knuth_seed

    # 1. Plates: Candidate 1 is canonical, Candidate 2 gets art-direction variety + distinct seed.
    comfy_plates, recorded_plates = _capture_comfy(sample_png)
    templates = load_templates(proj, ["t2i", "still"])
    paths = plates_mod.generate_candidates(
        proj, manifest, comfy_plates, templates["t2i"], "Canyon Overlook", count=2
    )
    assert len(paths["Canyon Overlook"]) == 2
    assert len(recorded_plates) == 2
    assert recorded_plates[0][0] != recorded_plates[1][0]
    assert knuth_seed(recorded_plates[0][1], 1) == recorded_plates[1][1]
    assert all(0 < seed < 2**31 - 1 for _, seed in recorded_plates)
    assert "Alternate art-direction take:" not in recorded_plates[0][0]
    assert "Alternate art-direction take:" in recorded_plates[1][0]

    # 2. Base character reference: #1 canonical, #2 gets alternate casting/styling.
    comfy_ref, recorded_ref = _capture_comfy(sample_png)
    ref_paths = reference_mod.generate_candidates(
        proj, manifest, comfy_ref, templates, state_id=None, count=2, character_id="lead"
    )
    assert len(ref_paths) == 2
    assert recorded_ref[0][0] != recorded_ref[1][0]
    assert knuth_seed(recorded_ref[0][1], 1) == recorded_ref[1][1]
    assert all(0 < seed < 2**31 - 1 for _, seed in recorded_ref)
    assert "Alternate casting and styling take:" in recorded_ref[1][0]

    # 3. Derived wardrobe state: Candidate 2 keeps identity locked while varying wardrobe styling.
    locked_sheet = proj.reference_dir / "lead_locked.png"
    Image.new("RGB", (64, 64), (120, 120, 120)).save(locked_sheet)
    manifest.characters["lead"].references["base"] = ReferenceSet(sheet=proj.rel(locked_sheet))
    comfy_state, recorded_state = _capture_comfy(sample_png)
    state_paths = reference_mod.generate_candidates(
        proj, manifest, comfy_state, templates, state_id="encore", count=2, character_id="lead"
    )
    assert len(state_paths) == 2
    assert recorded_state[0][0] != recorded_state[1][0]
    assert "exact same face and identity locked" in recorded_state[1][0].lower()


def test_render_candidate_batch_rejects_mismatched_variant_params(
    project: Any, sample_png: bytes
) -> None:
    proj = project
    templates = load_templates(proj, ["t2i"])
    comfy, _ = _capture_comfy(sample_png)
    with pytest.raises(ConfigError, match="variant_params length"):
        candidates_mod.render_candidate_batch(
            comfy=comfy,
            template=templates["t2i"],
            base_params={
                "positive_prompt": "test",
                "negative_prompt": "",
                "width": 64,
                "height": 64,
            },
            base_seed=1,
            count=2,
            folder=proj.plates_dir,
            prefix="mismatch",
            label="Test",
            variant_params=[{"positive_prompt": "only one"}],
        )


def test_starter_input_template_rejects_path_traversal_and_handles_load() -> None:
    for bad_name in ("../project.yaml", "../../__init__.py", "/etc/passwd", "lyrics.txt\x00"):
        assert is_starter_input_text("anything", bad_name) is False

    # High-volume / large-input stress check stays fast and returns False cleanly.
    big_text = ("Echoes across the valley\n" * 4000).strip()
    for _ in range(500):
        assert is_starter_input_text(big_text, "lyrics.txt") is False


def test_derived_plate_preserves_layout_under_concurrent_candidate_stress(
    project: Any, analysis: Analysis, sample_png: bytes
) -> None:
    proj = project
    manifest = build_manifest(
        proj.config,
        analysis,
        "[Verse 1]\nTides turning at twilight",
        "Music style: ambient electronica\nVisual direction: minimalist architectural 35mm",
        None,
    )
    parent_plate = proj.plates_dir / "harbor_locked.png"
    parent_plate.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (40, 60, 80)).save(parent_plate)

    manifest.visual_bible.settings = [
        SetDesign(
            name="Harbor Pier",
            description="Empty weathered timber pier",
            plate=proj.rel(parent_plate),
        ),
        SetDesign(
            name="Harbor Pier Dusk",
            description="Same pier bathed in twilight fog",
            parent_set="Harbor Pier",
        ),
        *[
            SetDesign(name=f"Gallery {i:02d}", description=f"Empty exhibition hall {i}")
            for i in range(6)
        ],
    ]
    proj.config.comfy.max_concurrency = 8
    proj.save_manifest(manifest)

    comfy, recorded = _capture_comfy(sample_png)
    templates = load_templates(proj, ["t2i", "still"])
    try:
        # 1. Derived set with parent_set preserves architectural perspective on Candidate 2+.
        derived_res = plates_mod.generate_candidates(
            proj, manifest, comfy, templates, set_name="Harbor Pier Dusk", count=3
        )
        assert len(derived_res["Harbor Pier Dusk"]) == 3
        derived_prompts = [p for p, _ in recorded[:3]]
        assert "Alternate atmospheric lighting take:" not in derived_prompts[0]
        assert "exact camera perspective and room architecture locked" in derived_prompts[1]
        assert "exact camera perspective and room architecture locked" in derived_prompts[2]
        assert derived_prompts[1] != derived_prompts[2]

        # 2. High-concurrency stress across 6 independent sets x 4 candidates = 24 jobs.
        recorded.clear()
        stress_res = plates_mod.generate_candidates(
            proj, manifest, comfy, templates, set_name=None, count=4
        )
        assert len(stress_res) == 8  # 7 base + 1 derived
        assert all(len(v) == 4 for v in stress_res.values())
        assert len(recorded) == 32
    finally:
        comfy.close()

    # Large-count cycling never raises and keeps Candidate 1 canonical.
    cycled = prompts.plate_candidate_prompts("Empty atrium", 25)
    assert len(cycled) == 25
    assert cycled[0] == "Empty atrium"
    assert len(set(cycled)) == 4


def test_spot_plate_variants_from_wide_keep_reference_lighting_and_grade() -> None:
    """A spot edited from its wide plate must cut with it: no angle or tonal-contrast takes."""
    base = "Create an intimate close-up performance spot photograph from INSIDE the room"
    variants = prompts.plate_candidate_prompts(base, 4, match_reference=True)
    assert variants[0] == base
    assert len(set(variants)) == 4
    for variant in variants[1:]:
        lower = variant.lower()
        assert "color grade exactly matched" in lower
        assert "warm-to-cool" not in lower
        assert "off-axis" not in lower
        assert "contrasting atmospheric" not in lower


def test_dual_spot_plates_from_wide_use_reference_matched_variants(
    project: Any, analysis: Analysis, sample_png: bytes
) -> None:
    proj = project
    manifest = build_manifest(proj.config, analysis, "[Verse]\nDust on the road", "", None)
    manifest.visual_bible.settings = [
        SetDesign(name="Diner", description="Chrome roadside diner with neon signage")
    ]
    proj.save_manifest(manifest)
    comfy, recorded = _capture_comfy(sample_png)
    templates = load_templates(proj, ["t2i", "still"])
    plates_mod.generate_dual_plate_candidates(proj, manifest, comfy, templates, "Diner", count=2)
    spot_prompts = [p for p, _seed in recorded if "close-up performance spot" in p]
    wide_prompts = [p for p, _seed in recorded if p.startswith("Wide establishing")]
    assert len(spot_prompts) == 2 and len(wide_prompts) == 2
    assert "from INSIDE the exact empty location" in spot_prompts[0]
    assert "Alternate spot framing take:" in spot_prompts[1]
    assert "Alternate art-direction take:" not in spot_prompts[1]
    assert "Alternate art-direction take:" in wide_prompts[1]


def test_reference_variants_honor_pinned_details_and_headless_layout() -> None:
    base = "Turnaround sheet. Always: shaved head, scar over left eyebrow."
    guarded = prompts.reference_candidate_prompts(base, 3, has_locked_details=True)
    assert guarded[0] == base
    for variant in guarded[1:]:
        assert variant.endswith("Never alter any locked detail stated above.")
    unguarded = prompts.reference_candidate_prompts(base, 3)
    assert all("Never alter any locked detail" not in v for v in unguarded)

    headless = prompts.reference_candidate_prompts(base, 4, headless=True)
    assert headless[0] == base
    assert len(set(headless)) == 4
    for variant in headless[1:]:
        lower = variant.removeprefix(base).lower()
        assert "facial" not in lower and "face" not in lower and "hair" not in lower
        assert "no head visible" in lower


def test_reference_generation_passes_pinned_guard_and_headless_layout(
    project: Any, analysis: Analysis, sample_png: bytes
) -> None:
    proj = project
    manifest = build_manifest(proj.config, analysis, "[Verse]\nNorthern lights", "", None)
    manifest.characters = {
        "lead": Character(
            name="Lead",
            appearance="Early-30s singer",
            invariants="shaved head, scar over left eyebrow",
            wardrobe=[WardrobeState(id="base", description="Black wool overcoat")],
        )
    }
    proj.save_manifest(manifest)
    templates = load_templates(proj, ["t2i", "still"])

    comfy, recorded = _capture_comfy(sample_png)
    reference_mod.generate_candidates(
        proj, manifest, comfy, templates, state_id=None, count=2, character_id="lead"
    )
    assert "Never alter any locked detail stated above." in recorded[1][0]
    assert "Never alter any locked detail" not in recorded[0][0]

    proj.config.reference.layout = "headless_3panel"
    comfy_h, recorded_h = _capture_comfy(sample_png)
    reference_mod.generate_candidates(
        proj, manifest, comfy_h, templates, state_id=None, count=2, character_id="lead"
    )
    assert "no head visible" in recorded_h[1][0]
    assert "facial bone structure" not in recorded_h[1][0]


@pytest.mark.parametrize(
    ("style", "is_realistic"),
    [
        ("Gritty 35mm live-action cinema", True),
        ("Stylized 3D CG animated feature", False),
        ("Painterly gouache storybook illustration", False),
        ("19th-century period drama on 16mm film", True),
    ],
)
def test_reference_candidate_prompts_front_loading_style_awareness_and_punctuation(
    style: str, is_realistic: bool
) -> None:
    """Option 2+ directives front-load cleanly after layout header across diverse styles."""
    from mvdirector.models import Manifest, VisualBible

    lead = Character(
        name="Soloist",
        appearance="Performer with dark eyes and medium build.",
        invariants="Silver ring on left thumb.",
        wardrobe=[
            WardrobeState(
                id="base",
                description="Layered wool coat. High collar and scuffed leather boots.",
            ),
            WardrobeState(
                id="encore",
                description="Tailored velvet jacket. Embroidered cuffs and dark trousers.",
            ),
        ],
    )
    co = Character(
        name="Companion",
        appearance="Performer with short wavy hair.",
        parent_character="lead",
        wardrobe=[WardrobeState(id="base", description="Structured linen vest and dark boots.")],
    )
    manifest = Manifest(
        title="Generalized Styling Test",
        duration=12.0,
        fps=24,
        character=lead,
        characters={"lead": lead, "co": co},
        visual_bible=VisualBible(style=style, is_realistic_style=is_realistic),
    )

    # 1) Base sheet_prompt across layouts: layout header stays at token 1, directive front-loaded
    #    ahead of appearance/wardrobe, locked-details guard stays at very end.
    for layout in ("grid", "row", "columns"):
        base_sheet = prompts.sheet_prompt(manifest, layout, state_id="base", character_id="lead")
        variants = prompts.reference_candidate_prompts(
            base_sheet,
            4,
            preserve_identity=False,
            has_locked_details=True,
            is_realistic=is_realistic,
        )
        assert variants[0] == base_sheet
        assert len(set(variants)) == 4
        layout_prefix = prompts.PANEL_LAYOUT[layout]
        for cand in variants[1:]:
            assert cand.startswith(f"{layout_prefix} (")
            take_pos = cand.index("Alternate casting and styling take:")
            appear_pos = cand.index("Performer with dark eyes")
            assert take_pos < appear_pos
            assert cand.endswith("Never alter any locked detail stated above.")
            assert ".." not in cand and ".," not in cand and "  " not in cand
            assert "editorial" not in cand.lower()
            if not is_realistic:
                assert "Natural skin texture" not in cand

    # 2) Multi-sentence wardrobe in state_sheet_prompt is NEVER split mid-wear.
    state_base = prompts.state_sheet_prompt(manifest, "encore", "grid", character_id="lead")
    state_variants = prompts.reference_candidate_prompts(
        state_base,
        4,
        preserve_identity=True,
        has_locked_details=True,
        is_realistic=is_realistic,
    )
    assert state_variants[0] == state_base
    assert len(set(state_variants)) == 4
    for cand in state_variants[1:]:
        assert "Tailored velvet jacket. Embroidered cuffs and dark trousers" in cand
        assert cand.endswith("Never alter any locked detail stated above.")
        assert cand.index("Alternate styling take:") < cand.index("Style:")
        assert ".." not in cand and ".," not in cand and "  " not in cand
        if is_realistic:
            assert "keep the exact same face and identity locked from the reference" in cand.lower()
        else:
            assert "structural facial identity" in cand.lower()
            assert "target visual style" in cand.lower()
            assert "exact same face and identity locked" not in cand.lower()
            assert "Natural skin texture" not in cand

    # 3) derived_sheet_prompt front-loads cleanly right after its fixed lead clause.
    derived_base = prompts.derived_sheet_prompt(
        manifest, "grid", state_id="base", character_id="co"
    )
    derived_variants = prompts.reference_candidate_prompts(
        derived_base, 3, preserve_identity=True, is_realistic=is_realistic
    )
    assert derived_variants[0] == derived_base
    for cand in derived_variants[1:]:
        assert cand.startswith("Edit reference into ")
        assert cand.index("Alternate styling take:") < cand.index("Performer with short wavy hair")
        assert ".." not in cand and ".," not in cand and "  " not in cand


def test_reference_candidate_prompts_edge_cases_and_seed_from_photos_no_casting_drift(
    project: Any, analysis: Analysis, tmp_path: Path, sample_png: bytes
) -> None:
    """Empty/punctuation base prompts stay clean; seed_from_photos omits base-casting drift."""
    from mvdirector.retry import knuth_seed

    # count <= 1 returns [base_prompt] unchanged
    assert prompts.reference_candidate_prompts("Custom prompt", 1) == ["Custom prompt"]
    assert prompts.reference_candidate_prompts("", 1) == [""]

    # Empty, whitespace, and trailing-punctuation inputs produce zero `..` / `.,` artifacts.
    for weird_base in ("", "   ", "Custom sheet.,", "Custom sheet.."):
        out = prompts.reference_candidate_prompts(weird_base, 3, has_locked_details=True)
        assert out[0] == weird_base
        for cand in out[1:]:
            assert cand.endswith("Never alter any locked detail stated above.")
            assert ".." not in cand and ".," not in cand and "  " not in cand
            assert not cand.startswith(".")

    # Headless sheet_prompt front-loads after header and stays free of face/facial/hair terms.
    manifest = build_manifest(project.config, analysis, "[Verse]\nOpen road", "", None)
    manifest.characters = {
        "lead": Character(
            name="Lead",
            appearance="Performer with dark jacket",
            wardrobe=[WardrobeState(id="base", description="Structured matte overcoat")],
        )
    }
    manifest.character = manifest.characters["lead"]
    h_base = prompts.sheet_prompt(manifest, "headless_3panel", state_id="base", character_id="lead")
    h_variants = prompts.reference_candidate_prompts(h_base, 4, headless=True)
    assert h_variants[0] == h_base
    assert len(set(h_variants)) == 4
    for cand in h_variants[1:]:
        assert cand.startswith(f"{prompts.PANEL_LAYOUT['headless_3panel']} (")
        assert cand.index("Alternate wardrobe take:") < cand.index("Performer with dark jacket")
        # Extract only the inserted directive to verify zero face/facial/hair tokens.
        take_start = cand.index("Alternate wardrobe take:")
        take_end = cand.index("Performer with dark jacket")
        directive_lower = cand[take_start:take_end].lower()
        assert "face" not in directive_lower
        assert "facial" not in directive_lower
        assert "hair" not in directive_lower
        assert "no head visible" in directive_lower

    # seed_from_photos(mode="generate", count=2) disperses seeds with knuth_seed and never injects
    # base-casting divergence prompts (uploaded photos own the likeness).
    photo = tmp_path / "seed_photo.png"
    Image.new("RGB", (256, 256), (150, 120, 100)).save(photo)
    templates = load_templates(project, ["still"])
    comfy, recorded = _capture_comfy(sample_png)
    res = reference_mod.seed_from_photos(
        project,
        manifest,
        [photo],
        character_id="lead",
        mode="generate",
        layout="columns",
        count=2,
        lock=False,
        comfy=comfy,
        templates=templates,
    )
    assert len(res.candidates) == 2
    assert len(recorded) == 2
    assert knuth_seed(recorded[0][1], 1) == recorded[1][1]
    assert all("Alternate casting and styling take:" not in p for p, _ in recorded)


def test_transcription_ignores_starter_lyrics_as_whisper_vocab_hint(
    project: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importlib import resources

    from mvdirector.audio import lyrics as lyrics_mod

    proj = project
    starter = (resources.files("mvdirector") / "templates" / "inputs" / "lyrics.txt").read_text(
        "utf-8"
    )
    lyrics_rel = proj.config.inputs.lyrics or "inputs/lyrics.txt"
    proj.config.inputs.lyrics = lyrics_rel
    lyrics_file = proj.path(lyrics_rel)
    lyrics_file.parent.mkdir(parents=True, exist_ok=True)

    captured: list[str | None] = []

    class _FakeTranscriber:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs.get("initial_prompt"))

        def transcribe(self, _path: Path) -> Any:
            return type("R", (), {"words": []})()

    monkeypatch.setattr(lyrics_mod, "WhisperTranscriber", _FakeTranscriber)
    monkeypatch.setattr(proj, "input_path", lambda *_a, **_k: lyrics_file)
    proj.config.inputs.word_timestamps = None

    lyrics_file.write_text(starter, encoding="utf-8")
    lyrics_mod.load_or_transcribe_words(proj)
    assert captured[-1] is None

    lyrics_file.write_text("[Verse]\nNorthern lights over frozen harbor\n", encoding="utf-8")
    lyrics_mod.load_or_transcribe_words(proj)
    assert captured[-1] and "harbor" in captured[-1]
