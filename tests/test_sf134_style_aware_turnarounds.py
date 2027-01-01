# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for SF-134: typed-first realism helper, style-aware turnaround prompts, and QC."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from mvdirector import api
from mvdirector.comfy.client import ComfyClient
from mvdirector.generation import reference
from mvdirector.generation.runner import load_templates
from mvdirector.models import Character, Manifest, VisualBible, WardrobeState
from mvdirector.planning import (
    is_manifest_realistic_style as planning_is_manifest_realistic_style,
)
from mvdirector.planning import (
    is_realistic_visual_style as planning_is_realistic_visual_style,
)
from mvdirector.planning import prompts
from mvdirector.planning.resolver import (
    _infer_is_realistic,
    is_manifest_realistic_style,
    is_realistic_visual_style,
)
from mvdirector.qc.vision import (
    _TURNAROUND_SHEET_SYSTEM,
    _TURNAROUND_VIDEO_SYSTEM,
    VisionJudge,
    VisionVerdict,
)
from tests.conftest import FakeComfy


def _make_manifest(
    *,
    style: str,
    is_realistic_style: bool | None = None,
) -> Manifest:
    lead = Character(
        name="Vocalist",
        appearance="Performer in late 20s with wavy chestnut hair and hazel eyes.",
        invariants="Small star tattoo behind left ear.",
        wardrobe=[
            WardrobeState(id="stage", description="Structured tailored coat over dark knit top."),
            WardrobeState(id="encore", description="Sleek monochrome jumpsuit with metallic belt."),
        ],
    )
    co = Character(
        name="Duet Partner",
        appearance="Performer in early 30s with close-cropped dark hair.",
        parent_character="lead",
        wardrobe=[WardrobeState(id="stage", description="Crisp collared shirt and wide trousers.")],
    )
    return Manifest(
        title="Style Continuity Track",
        duration=16.0,
        fps=24,
        character=lead,
        characters={"lead": lead, "co": co},
        visual_bible=VisualBible(
            style=style,
            is_realistic_style=is_realistic_style,
        ),
    )


class _RecordingLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self,
        system: str,
        content: list[dict[str, Any]],
        schema: Any,
        **kwargs: Any,
    ) -> VisionVerdict:
        del schema, kwargs
        self.calls.append({"system": system, "content": list(content)})
        return VisionVerdict(
            observed_summary="Uniform turnaround matching the requested look.",
            spec_match=0.92,
            artifact_free=0.94,
            character_match=0.93,
        )


def test_public_realism_helper_exports_and_typed_first_precedence() -> None:
    """Canonical realism helpers are exported publicly and honor typed booleans strictly."""
    assert api.is_realistic_visual_style is is_realistic_visual_style
    assert api.is_manifest_realistic_style is is_manifest_realistic_style
    assert planning_is_realistic_visual_style is is_realistic_visual_style
    assert planning_is_manifest_realistic_style is is_manifest_realistic_style

    # Typed True overrides arbitrary stylized prose.
    assert is_realistic_visual_style("anime cel animation watercolor", is_realistic_style=True)
    assert is_realistic_visual_style("claymation stop-motion", is_realistic_style=True)

    # Typed False overrides photographic prose, unlisted mediums, non-English prose, and blanks.
    assert not is_realistic_visual_style("35mm live-action cinema", is_realistic_style=False)
    assert not is_realistic_visual_style("ukiyo-e woodblock print", is_realistic_style=False)
    assert not is_realistic_visual_style("水墨画", is_realistic_style=False)
    assert not is_realistic_visual_style("", None, is_realistic_style=False)

    # Legacy None fallback: compact substring check, defaults realistic on empty/live-action.
    assert is_realistic_visual_style(None, "", "   ") is True
    assert is_realistic_visual_style("handheld 35mm live-action cinema") is True
    assert is_realistic_visual_style("warm lighting", "studio anime aesthetic") is False
    assert is_realistic_visual_style("hand-painted watercolor illustration") is False
    assert is_realistic_visual_style("stop-motion claymation diorama") is False
    assert is_realistic_visual_style("3D\nrender", "pixel   art") is False

    # Manifest wrapper and legacy _infer_is_realistic delegate stay in lockstep.
    m_typed_stylized = _make_manifest(style="Stylized 3D CG feature film", is_realistic_style=False)
    m_typed_real = _make_manifest(style="no anime, gritty live-action", is_realistic_style=True)
    m_legacy_anime = _make_manifest(style="90s anime cel animation", is_realistic_style=None)
    assert is_manifest_realistic_style(m_typed_stylized) is False
    assert _infer_is_realistic(m_typed_stylized) is False
    assert is_manifest_realistic_style(m_typed_real) is True
    assert _infer_is_realistic(m_typed_real) is True
    assert is_manifest_realistic_style(m_legacy_anime) is False
    assert _infer_is_realistic(m_legacy_anime) is False


@pytest.mark.parametrize(
    ("style", "is_realistic_style", "expect_realistic"),
    [
        ("35mm live-action cinema", True, True),
        ("Stylized 3D CG animation", False, False),
        ("Painterly oil on canvas brushwork", False, False),
        ("Cel-shaded graphic novel aesthetic", False, False),
        ("Hand-painted watercolor diorama", None, False),
    ],
)
def test_all_turnaround_prompts_propagate_style_gate_skin_texture_and_reword_identity(
    style: str,
    is_realistic_style: bool | None,
    expect_realistic: bool,
) -> None:
    """All 5 sheet/video prompt builders propagate Style:, gate skin texture, and stay clean."""
    manifest = _make_manifest(style=style, is_realistic_style=is_realistic_style)

    built = {
        "sheet": prompts.sheet_prompt(manifest, "grid", state_id="stage", character_id="lead"),
        "derived": prompts.derived_sheet_prompt(
            manifest, "grid", state_id="stage", character_id="co"
        ),
        "state": prompts.state_sheet_prompt(manifest, "encore", "grid", character_id="lead"),
        "seed": prompts.seed_sheet_prompt(
            manifest, "grid", state_id="stage", character_id="lead", include_grid_back=False
        ),
        "video": prompts.reference_video_prompt(
            manifest, state_id="stage", character_id="lead", layout="grid"
        ),
    }

    expected_style_clause = f"Style: {style}."
    for name, text in built.items():
        assert expected_style_clause in text, f"{name} missing Style: clause: {text}"
        assert ".." not in text, f"{name} contains double period: {text}"
        assert ".," not in text, f"{name} contains period-comma: {text}"
        assert "  " not in text, f"{name} contains double space: {text}"
        if expect_realistic:
            assert "Natural skin texture." in text, f"{name} missing skin texture on realistic"
        else:
            assert "Natural skin texture." not in text, f"{name} leaked skin texture on stylized"
            assert "consistent stylized rendering" in text.lower()

    # Identity wording distinguishes structural identity from surface rendering on stylized styles.
    for key in ("derived", "state", "seed"):
        lower = built[key].lower()
        if expect_realistic:
            assert "structural facial identity" not in lower
        else:
            assert "structural facial identity" in lower
            assert "bone structure, proportions, eye color, hair silhouette" in lower
            assert "target visual style" in lower
            assert "preserving exact face and hair" not in lower
            assert "matching exact identity" not in lower


def test_turnaround_prompts_empty_style_punctuation_and_headless_layout() -> None:
    """Empty styles omit Style:, trailing punctuation is cleaned, and headless omits face cues."""
    empty_manifest = _make_manifest(style="   ", is_realistic_style=True)
    for text in (
        prompts.sheet_prompt(empty_manifest, "row"),
        prompts.derived_sheet_prompt(empty_manifest, "row", character_id="co"),
        prompts.state_sheet_prompt(empty_manifest, "encore", "row"),
        prompts.seed_sheet_prompt(empty_manifest, "row"),
        prompts.reference_video_prompt(empty_manifest, layout="row"),
    ):
        assert "Style:" not in text
        assert ".." not in text
        assert "  " not in text
        assert "Natural skin texture." in text

    punct_manifest = _make_manifest(style="Stylized 3D CG animation.,.", is_realistic_style=False)
    sheet = prompts.sheet_prompt(punct_manifest, "grid")
    assert "Style: Stylized 3D CG animation." in sheet
    assert ".." not in sheet
    assert ".," not in sheet

    multiline_manifest = _make_manifest(
        style="Stylized 3D CG,\n  matte finish . ", is_realistic_style=False
    )
    multiline_sheet = prompts.sheet_prompt(multiline_manifest, "grid")
    assert "Style: Stylized 3D CG, matte finish." in multiline_sheet
    assert "\n" not in multiline_sheet
    assert "  " not in multiline_sheet

    # Headless 3-panel on stylized style emits Style:, omits face & skin texture phrasing.
    for text in (
        prompts.sheet_prompt(punct_manifest, "headless_3panel"),
        prompts.derived_sheet_prompt(punct_manifest, "headless_3panel", character_id="co"),
        prompts.state_sheet_prompt(punct_manifest, "encore", "headless_3panel"),
        prompts.seed_sheet_prompt(punct_manifest, "headless_3panel"),
        prompts.reference_video_prompt(punct_manifest, layout="headless_3panel"),
    ):
        assert "Style: Stylized 3D CG animation." in text
        assert "Natural skin texture." not in text
        assert "No face appears in any panel." in text
        assert "structural facial identity" not in text.lower()
        assert ".." not in text


def test_reference_candidate_prompts_and_generate_candidates_stylized_wiring(
    project, tmp_path: Path, sample_png: bytes
) -> None:
    """Candidate variants respect stylized identity wording when preserve_identity=True."""
    base = "2x2 turnaround sheet. Style: Stylized 3D CG animation."

    real_variants = prompts.reference_candidate_prompts(
        base, 3, preserve_identity=True, is_realistic=True
    )
    assert real_variants[0] == base
    assert "exact same face and identity locked" in real_variants[1].lower()

    stylized_variants = prompts.reference_candidate_prompts(
        base, 3, preserve_identity=True, is_realistic=False
    )
    assert stylized_variants[0] == base
    for variant in stylized_variants[1:]:
        assert variant.startswith(f"{base} Alternate styling take:")
        lower = variant.lower()
        assert "structural facial identity" in lower
        assert "target visual style" in lower
        assert "exact same face and identity locked" not in lower

    # End-to-end wiring through reference.generate_candidates() for secondary wardrobe state.
    manifest = _make_manifest(style="Stylized 3D CG animation", is_realistic_style=False)
    row_sheet = tmp_path / "base_sheet.png"
    Image.new("RGB", (2048, 896), (180, 140, 120)).save(row_sheet)
    reference.lock_reference(project, manifest, row_sheet, state_id="stage", character_id="lead")

    fake = FakeComfy(png=sample_png)
    templates = load_templates(project, ["t2i", "still"])
    with ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None) as c:
        reference.generate_candidates(
            project, manifest, c, templates, "encore", count=2, character_id="lead"
        )
    assert len(fake.queued) == 2
    p0 = fake.queued[0]["1"]["inputs"]["text"]
    p1 = fake.queued[1]["1"]["inputs"]["text"]
    assert "Style: Stylized 3D CG animation." in p0
    assert "Natural skin texture." not in p0
    assert "structural facial identity" in p1.lower()
    assert "exact same face and identity locked" not in p1.lower()


def test_turnaround_sheet_and_video_qc_prompts_are_style_aware(tmp_path: Path) -> None:
    """Turnaround QC requires cross-panel medium uniformity and exempts stylized translation."""
    # Static rubric checks
    sheet_sys = _TURNAROUND_SHEET_SYSTEM.lower()
    assert "uniform rendering medium and surface finish" in sheet_sys
    assert "cross-panel rendering-domain splits" in sheet_sys
    assert "intentional rendering-medium / art-style translation" in sheet_sys
    assert "non-photographic skin texture" in sheet_sys
    assert "waxy/plastic skin (in realistic styles)" in sheet_sys

    video_sys = _TURNAROUND_VIDEO_SYSTEM.lower()
    assert "waxy/plastic skin" in video_sys
    assert "(in realistic styles)" in video_sys
    assert "uniform rendering medium and surface finish" in video_sys

    sheet_path = tmp_path / "sheet.png"
    source_path = tmp_path / "source.png"
    Image.new("RGB", (512, 512), (140, 160, 180)).save(sheet_path)
    Image.new("RGB", (256, 256), (180, 120, 90)).save(source_path)

    # 1) Stylized turnaround sheet audit with uploaded source photo
    stylized_manifest = _make_manifest(
        style="Painterly oil-on-canvas animation", is_realistic_style=False
    )
    llm_stylized = _RecordingLLM()
    judge_stylized = VisionJudge(llm_stylized)  # type: ignore[arg-type]
    judge_stylized.judge_reference_sheet(
        sheet_path,
        stylized_manifest.characters["lead"],
        stylized_manifest,
        state_id="stage",
        layout="grid",
        source_photos=[source_path],
    )
    stylized_spec = "\n".join(
        b["text"] for b in llm_stylized.calls[0]["content"] if b.get("type") == "text"
    ).lower()
    assert "uniform across every panel" in stylized_spec
    assert "target look is stylized" in stylized_spec
    assert "do not penalize intentional rendering-medium or art-style translation" in stylized_spec
    assert "structural identity" in stylized_spec

    # 2) Realistic turnaround sheet audit with uploaded source photo keeps strict realistic check
    real_manifest = _make_manifest(style="35mm live-action cinema", is_realistic_style=True)
    llm_real = _RecordingLLM()
    judge_real = VisionJudge(llm_real)  # type: ignore[arg-type]
    judge_real.judge_reference_sheet(
        sheet_path,
        real_manifest.characters["lead"],
        real_manifest,
        state_id="stage",
        layout="grid",
        source_photos=[source_path],
    )
    real_spec = "\n".join(
        b["text"] for b in llm_real.calls[0]["content"] if b.get("type") == "text"
    ).lower()
    assert "uniform across every panel" in real_spec
    assert "target look is stylized" not in real_spec

    # 3) Turnaround video QC sends stylized note only for stylized manifests
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    judge_stylized.judge_turnaround_video(
        {"front": frame}, stylized_manifest.characters["lead"], stylized_manifest
    )
    stylized_vid_spec = "\n".join(
        b["text"] for b in llm_stylized.calls[1]["content"] if b.get("type") == "text"
    ).lower()
    assert "style mode: stylized" in stylized_vid_spec
    assert "non-photographic skin texture" in stylized_vid_spec

    judge_real.judge_turnaround_video(
        {"front": frame}, real_manifest.characters["lead"], real_manifest
    )
    real_vid_spec = "\n".join(
        b["text"] for b in llm_real.calls[1]["content"] if b.get("type") == "text"
    ).lower()
    assert "style mode: stylized" not in real_vid_spec

    # 4) Stylized sheet audit without source photos or with whitespace style still emits
    #    Style mode: stylized and omits blank Look: lines.
    ws_stylized = _make_manifest(style="   ", is_realistic_style=False)
    llm_ws = _RecordingLLM()
    judge_ws = VisionJudge(llm_ws)  # type: ignore[arg-type]
    judge_ws.judge_reference_sheet(
        sheet_path, ws_stylized.characters["lead"], ws_stylized, state_id="stage", layout="grid"
    )
    ws_sheet_spec = "\n".join(
        b["text"] for b in llm_ws.calls[0]["content"] if b.get("type") == "text"
    )
    assert "Look:" not in ws_sheet_spec
    assert "Style mode: stylized" in ws_sheet_spec

    judge_ws.judge_turnaround_video({"front": frame}, ws_stylized.characters["lead"], ws_stylized)
    ws_vid_spec = "\n".join(
        b["text"] for b in llm_ws.calls[1]["content"] if b.get("type") == "text"
    )
    assert "Look:" not in ws_vid_spec
    assert "Style mode: stylized" in ws_vid_spec


@pytest.mark.parametrize(
    ("style", "expected"),
    [
        ("35mm live action, no anime or cartoon elements", True),
        ("Gritty realism, non-anime, avoid cartoon looks", True),
        ("Live action without claymation or puppet inserts", True),
        ("Anime feature, no live action", False),
        ("Photoreal, no anime. Cartoon title cards", False),
        ("Stop-motion claymation", False),
    ],
)
def test_legacy_realism_fallback_ignores_negated_style_markers(style: str, expected: bool) -> None:
    """Negated markers ("no anime", "non-anime", "avoid cartoon") must not flip a live-action
    style to stylized when the typed ``is_realistic_style`` flag is unset."""
    from mvdirector.planning.resolver import is_realistic_visual_style

    assert is_realistic_visual_style(style) is expected
    assert is_realistic_visual_style(style, is_realistic_style=not expected) is (not expected)
