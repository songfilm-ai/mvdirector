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

    # 1. Plates: Candidate 1 is canonical, Candidate 2 gets art-direction variety + distinct seed.
    comfy_plates, recorded_plates = _capture_comfy(sample_png)
    templates = load_templates(proj, ["t2i", "still"])
    paths = plates_mod.generate_candidates(
        proj, manifest, comfy_plates, templates["t2i"], "Canyon Overlook", count=2
    )
    assert len(paths["Canyon Overlook"]) == 2
    assert len(recorded_plates) == 2
    assert recorded_plates[0][0] != recorded_plates[1][0]
    assert recorded_plates[0][1] + 1 == recorded_plates[1][1]
    assert "Alternate art-direction take:" not in recorded_plates[0][0]
    assert "Alternate art-direction take:" in recorded_plates[1][0]

    # 2. Base character reference: #1 canonical, #2 gets alternate casting/styling.
    comfy_ref, recorded_ref = _capture_comfy(sample_png)
    ref_paths = reference_mod.generate_candidates(
        proj, manifest, comfy_ref, templates, state_id=None, count=2, character_id="lead"
    )
    assert len(ref_paths) == 2
    assert recorded_ref[0][0] != recorded_ref[1][0]
    assert recorded_ref[0][1] + 1 == recorded_ref[1][1]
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
