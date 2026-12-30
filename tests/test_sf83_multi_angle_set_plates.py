# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for SF-83: multi-angle set photo uploads, verbatim turnaround preservation, and QC."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from mvdirector import api
from mvdirector.comfy.client import ComfyClient
from mvdirector.errors import ConfigError
from mvdirector.generation import plates
from mvdirector.generation.reference import split_sheet
from mvdirector.generation.runner import RunBudget, ShotRunner, load_templates
from mvdirector.models import (
    PLATE_ANGLE_NAMES,
    AssetKind,
    AudioSlice,
    Character,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.planning.planner import build_manifest
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.image import ImageQC
from mvdirector.qc.vision import VisionJudge, VisionVerdict, _BlindObservation
from mvdirector.retry import RetryPolicy
from tests.conftest import FakeComfy, write_workflows


def _write_solid_png(
    path: Path, color: tuple[int, int, int], size: tuple[int, int] = (128, 72)
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def _quadrant_sheet_png(path: Path, colors: tuple[tuple[int, int, int], ...]) -> Path:
    """Create a 2x2 sheet with distinct solid colors in wide, reverse, side, detail quadrants."""
    img = Image.new("RGB", (256, 144))
    w, h = 128, 72
    coords = [(0, 0), (w, 0), (0, h), (w, h)]
    for (ox, oy), col in zip(coords, colors):
        img.paste(Image.new("RGB", (w, h), col), (ox, oy))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


class _RecordingLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
        self.calls.append({"system": system, "content": content, "schema": schema})
        if schema is _BlindObservation:
            return _BlindObservation(
                people_count=1,
                framing="medium",
                subjects="Performer in the room",
                setting="Interior room matching attached set angle plate",
                props_and_objects="none",
                artifacts_or_text=["background wall plaque inherited from set plate"],
                temporal_changes="steady",
            )
        return VisionVerdict(spec_match=0.92, artifact_free=0.92, character_match=0.92)


def test_set_design_panel_sources_validation_and_serialization() -> None:
    """SetDesign validates panel_sources strictly and omits empty maps when serializing."""
    plain = SetDesign(name="Gallery", description="Stone hall")
    dumped = plain.model_dump(mode="json")
    assert "panel_sources" not in dumped
    assert plain.has_user_photo_plate() is False
    assert plain.has_user_photo_plate("reverse") is False

    normalized = SetDesign(
        name="Gallery",
        description="Stone hall",
        plate="assets/plates/ai_gallery.png",
        plate_is_user_photo=False,
        panel_sources={"Wide": "ORIGINAL", " reverse ": "ai_generated"},  # type: ignore[dict-item]
    )
    assert normalized.panel_sources == {"wide": "original", "reverse": "ai_generated"}
    assert normalized.has_user_photo_plate("wide") is True
    assert normalized.has_user_photo_plate("reverse") is False
    # Unangled check respects plate_is_user_photo=False when primary plate is set.
    assert normalized.has_user_photo_plate() is False

    panel_only = SetDesign(
        name="Gallery",
        description="Stone hall",
        plate=None,
        plate_is_user_photo=False,
        panel_sources={"reverse": "original"},
    )
    assert panel_only.has_user_photo_plate() is True
    assert panel_only.has_user_photo_plate("reverse") is True

    with pytest.raises(ValidationError, match="Unknown plate angle"):
        SetDesign(name="Gallery", panel_sources={"../escape": "original"})  # type: ignore[dict-item]

    with pytest.raises(ValidationError, match="Unknown plate angle"):
        SetDesign(name="Gallery", panel_sources={"overhead": "original"})  # type: ignore[dict-item]

    with pytest.raises(ValidationError, match="Invalid panel_sources value"):
        SetDesign(name="Gallery", panel_sources={"wide": "edited"})  # type: ignore[dict-item]


def test_lock_plate_panel_multi_angle_and_sheet_roundtrip(
    project: Any, analysis: Any, tmp_path: Path
) -> None:
    """Locking 1-4 angle photos preserves earlier angles, sets provenance, and keeps grid order."""
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.visual_bible.settings = [SetDesign(name="Atrium", description="Sunlit glass atrium.")]

    with pytest.raises(ConfigError, match="Unknown plate angle"):
        plates.lock_plate_panel(
            project,
            manifest,
            _write_solid_png(tmp_path / "bad.png", (10, 20, 30)),
            "Atrium",
            "aerial",
        )

    # Uploading reverse first sets both panels['reverse'] and fallback scene.plate.
    rev_src = _write_solid_png(tmp_path / "rev.png", (20, 200, 40))
    plates.lock_plate_panel(project, manifest, rev_src, "Atrium", "reverse", is_user_photo=True)
    scene = manifest.visual_bible.find_set("Atrium")
    assert scene is not None
    assert scene.panels == {"reverse": "assets/plates/atrium/atrium_reverse.png"}
    assert scene.panel_sources == {"reverse": "original"}
    assert scene.plate == "assets/plates/atrium/atrium_reverse.png"
    assert scene.plate_is_user_photo is True
    assert scene.sheet is None  # Only 1 angle locked so far

    # Uploading wide promotes scene.plate to wide and composes a 2x2 sheet in canonical order.
    wide_src = _write_solid_png(tmp_path / "wide.png", (220, 30, 30))
    side_src = _write_solid_png(tmp_path / "side.png", (30, 60, 220))
    detail_src = _write_solid_png(tmp_path / "detail.png", (230, 210, 30))
    plates.lock_plate_panel(project, manifest, wide_src, "Atrium", "wide", is_user_photo=True)
    plates.lock_plate_panel(project, manifest, side_src, "Atrium", "side", is_user_photo=True)
    plates.lock_plate_panel(project, manifest, detail_src, "Atrium", "detail", is_user_photo=True)

    assert scene.plate == "assets/plates/atrium/atrium_wide.png"
    assert set(scene.panels) == set(PLATE_ANGLE_NAMES)
    assert scene.panel_sources == {a: "original" for a in PLATE_ANGLE_NAMES}
    assert scene.sheet is not None and project.path(scene.sheet).is_file()

    # Roundtrip split_sheet: wide(red), reverse(green), side(blue), detail(yellow).
    with Image.open(project.path(scene.sheet)) as sheet_im:
        crops = split_sheet(
            sheet_im.convert("RGB"),
            "grid",
            0.05,
            panel_names=PLATE_ANGLE_NAMES,
            detect_gutters=False,
        )
    expected_rgb = {
        "wide": (220, 30, 30),
        "reverse": (20, 200, 40),
        "side": (30, 60, 220),
        "detail": (230, 210, 30),
    }
    for angle, target_rgb in expected_rgb.items():
        cx, cy = crops[angle].width // 2, crops[angle].height // 2
        px = crops[angle].getpixel((cx, cy))
        assert isinstance(px, tuple)
        assert all(abs(px[i] - target_rgb[i]) <= 5 for i in range(3)), (angle, px, target_rgb)


def test_generate_turnaround_preserves_uploaded_angles_and_bypasses_gpu_when_complete(
    project: Any, analysis: Any, tmp_path: Path
) -> None:
    """Turnaround keeps uploaded angles verbatim, fills missing ones, and skips GPU if full."""
    write_workflows(project.path("workflows"), {"t2i": ".png", "still": ".png"})
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.visual_bible.settings = [SetDesign(name="Studio Loft", description="Brick room.")]

    # Upload 2 real angles: wide (red) and reverse (green).
    plates.lock_plate_panel(
        project,
        manifest,
        _write_solid_png(tmp_path / "u_wide.png", (210, 25, 25)),
        "Studio Loft",
        "wide",
        is_user_photo=True,
    )
    plates.lock_plate_panel(
        project,
        manifest,
        _write_solid_png(tmp_path / "u_rev.png", (25, 210, 25)),
        "Studio Loft",
        "reverse",
        is_user_photo=True,
    )
    scene = manifest.visual_bible.find_set("Studio Loft")
    assert scene is not None
    orig_wide_bytes = project.path(scene.panels["wide"]).read_bytes()
    orig_rev_bytes = project.path(scene.panels["reverse"]).read_bytes()

    # FakeComfy returns a 2x2 AI sheet with distinct colors for all 4 quadrants.
    ai_sheet_path = _quadrant_sheet_png(
        tmp_path / "ai_sheet.png",
        ((10, 10, 10), (20, 20, 20), (40, 80, 220), (220, 180, 40)),
    )
    fake = FakeComfy(png=ai_sheet_path.read_bytes())
    comfy = ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)
    templates = load_templates(project, ["still"])

    res = plates.generate_turnaround(
        project,
        manifest,
        comfy,
        templates,
        "Studio Loft",
        count=1,
        lock=True,
        preserve_uploaded_angles=True,
    )
    assert len(fake.queued) == 1
    assert set(res.panels) == set(PLATE_ANGLE_NAMES)
    # Uploaded wide & reverse panels remain byte-for-byte verbatim.
    assert project.path(scene.panels["wide"]).read_bytes() == orig_wide_bytes
    assert project.path(scene.panels["reverse"]).read_bytes() == orig_rev_bytes
    assert scene.panel_sources == {
        "wide": "original",
        "reverse": "original",
        "side": "ai_generated",
        "detail": "ai_generated",
    }
    assert scene.plate_is_user_photo is True

    # Re-composed 2x2 sheet preserves red/green originals in top row + blue/gold AI in bottom row.
    assert scene.sheet is not None
    with Image.open(project.path(scene.sheet)) as composed:
        crops = split_sheet(
            composed.convert("RGB"),
            "grid",
            0.05,
            panel_names=PLATE_ANGLE_NAMES,
            detect_gutters=False,
        )
    for angle, target in (
        ("wide", (210, 25, 25)),
        ("reverse", (25, 210, 25)),
        ("side", (40, 80, 220)),
        ("detail", (220, 180, 40)),
    ):
        px = crops[angle].getpixel((crops[angle].width // 2, crops[angle].height // 2))
        assert isinstance(px, tuple)
        assert all(abs(px[i] - target[i]) <= 8 for i in range(3)), (angle, px, target)

    # Uploading the last 2 angles as originals lets generate_plate_turnaround bypass GPU.
    plates.lock_plate_panel(
        project,
        manifest,
        _write_solid_png(tmp_path / "u_side.png", (30, 50, 230)),
        "Studio Loft",
        "side",
        is_user_photo=True,
    )
    plates.lock_plate_panel(
        project,
        manifest,
        _write_solid_png(tmp_path / "u_detail.png", (235, 200, 30)),
        "Studio Loft",
        "detail",
        is_user_photo=True,
    )
    project.save_manifest(manifest)

    class _ExplodingProvider:
        def lease(self, _proj: Any) -> Any:
            raise AssertionError("GPU lease must not be called when all 4 original angles exist")

    direct_res = api.generate_plate_turnaround(
        project.root,
        "Studio Loft",
        lock=True,
        preserve_uploaded_angles=True,
        comfy_provider=_ExplodingProvider(),  # type: ignore[arg-type]
    )
    assert direct_res.sheet is not None
    reloaded = project.load_manifest().visual_bible.find_set("Studio Loft")
    assert reloaded is not None
    assert reloaded.panel_sources == {a: "original" for a in PLATE_ANGLE_NAMES}
    assert reloaded.plate_is_user_photo is True

    # Explicit preserve_uploaded_angles=False replaces all 4 panels with AI-generated crops.
    plates.lock_turnaround(
        project, manifest, ai_sheet_path, "Studio Loft", preserve_uploaded_angles=False
    )
    assert scene.panel_sources == {a: "ai_generated" for a in PLATE_ANGLE_NAMES}
    assert scene.plate_is_user_photo is False


def test_lock_turnaround_ignores_symlinked_original_panel(
    project: Any, analysis: Any, tmp_path: Path
) -> None:
    """Symlinked panel files must never be read or preserved during turnaround locking."""
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    outside = _write_solid_png(tmp_path / "secret_outside.png", (250, 0, 250))
    link_rel = "assets/plates/uploaded_symlink_wide.png"
    link_path = project.root / link_rel
    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(outside)

    manifest.visual_bible.settings = [
        SetDesign(
            name="Vault",
            description="Concrete vault",
            plate=link_rel,
            plate_is_user_photo=True,
            panels={"wide": link_rel},
            panel_sources={"wide": "original"},
        )
    ]
    ai_sheet = _quadrant_sheet_png(
        tmp_path / "vault_ai.png",
        ((50, 60, 70), (60, 70, 80), (70, 80, 90), (80, 90, 100)),
    )
    scene = plates.lock_turnaround(
        project, manifest, ai_sheet, "Vault", preserve_uploaded_angles=True
    )
    assert scene.panel_sources["wide"] == "ai_generated"
    assert scene.plate_is_user_photo is False
    assert not project.path(scene.panels["wide"]).is_symlink()


def test_vision_qc_applies_user_photo_exemptions_across_all_uploaded_set_angles(
    project: Any,
) -> None:
    """Vision QC applies user-photo precedence for reverse/side/detail uploaded angles too."""
    still = _write_solid_png(
        project.path("assets/stills/s00_01.png"), (110, 100, 90), size=(1280, 720)
    )
    rev_plate = _write_solid_png(
        project.path("assets/plates/hall/hall_reverse.png"), (30, 180, 60), size=(1280, 720)
    )
    detail_plate = _write_solid_png(
        project.path("assets/plates/hall/hall_detail.png"), (200, 180, 30), size=(1280, 720)
    )
    wide_ai_plate = _write_solid_png(
        project.path("assets/plates/hall/hall_wide.png"), (70, 70, 70), size=(1280, 720)
    )

    # Even if wide is AI (plate_is_user_photo=False) and ONLY reverse & detail are user photos,
    # shots attaching reverse or detail still get real uploaded-photo Vision QC precedence.
    shot_rev = Shot(
        index=0,
        id="s00",
        start=0.0,
        end=4.0,
        num_frames=96,
        audio_slice=AudioSlice(start=0.0, end=4.0, head_handle=0.0, path="assets/s00.wav"),
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        setting="Main Hall",
        plate_angle="reverse",
        characters=["lead"],
        still_prompt="Reverse angle of performer facing the back wall of Main Hall.",
        motion_prompt="Subtle movement.",
    )
    shot_detail = Shot(
        index=1,
        id="s01",
        start=4.0,
        end=8.0,
        num_frames=96,
        audio_slice=AudioSlice(start=4.0, end=8.0, head_handle=0.0, path="assets/s01.wav"),
        type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        setting="Main Hall",
        plate_angle="detail",
        still_prompt="Close-up architectural detail of the Main Hall wall fixture.",
        motion_prompt="Gentle camera drift.",
    )
    shot_wide_ai = Shot(
        index=2,
        id="s02",
        start=8.0,
        end=12.0,
        num_frames=96,
        audio_slice=AudioSlice(start=8.0, end=12.0, head_handle=0.0, path="assets/s02.wav"),
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        setting="Main Hall",
        plate_angle="wide",
        characters=["lead"],
        still_prompt="Wide shot of Main Hall.",
        motion_prompt="Slow dolly.",
    )
    manifest = Manifest(
        title="Multi Angle QC",
        duration=12.0,
        fps=24,
        character=Character(name="Lead", appearance="jacket"),
        characters={"lead": Character(name="Lead", appearance="jacket")},
        visual_bible=VisualBible(
            style="live-action",
            exclusions=["no windows", "no text", "no posters"],
            rules=["Never show windows.", "Never show text."],
            settings=[
                SetDesign(
                    name="Main Hall",
                    sections=["verse_1"],
                    description="Bare windowless room.",
                    plate=project.rel(wide_ai_plate),
                    plate_is_user_photo=False,
                    panels={
                        "wide": project.rel(wide_ai_plate),
                        "reverse": project.rel(rev_plate),
                        "detail": project.rel(detail_plate),
                    },
                    panel_sources={
                        "wide": "ai_generated",
                        "reverse": "original",
                        "detail": "original",
                    },
                )
            ],
        ),
        shots=[shot_rev, shot_detail, shot_wide_ai],
    )

    for blind_mode in (False, True):
        llm = _RecordingLLM()
        judge = VisionJudge(llm, blind_observer=blind_mode)  # type: ignore[arg-type]
        iqc = ImageQC(project.config.qc, project.config.video, None, judge)
        runner = ShotRunner(
            project,
            manifest,
            ComfyClient(project.config.comfy),
            QualityGates(image=iqc, video=None, face_analyzer=None),
            RetryPolicy(project.config.retry, project.config.seed, llm=None),
            {},
            RunBudget(5),
        )

        # Reverse & detail uploaded angles receive real creator-uploaded photo precedence.
        for target_shot in (shot_rev, shot_detail):
            llm.calls.clear()
            report = runner._check(target_shot, AssetKind.STILL, still)
            assert report.passed is True
            auditor_call = llm.calls[-1]
            all_text = "\n".join(
                b["text"] for b in auditor_call["content"] if b.get("type") == "text"
            )
            assert "real creator-uploaded location photograph" in all_text

        # AI-only wide angle (when plate_is_user_photo=False) does not falsely claim creator photo.
        llm.calls.clear()
        report_wide = runner._check(shot_wide_ai, AssetKind.STILL, still)
        assert report_wide.passed is True
        wide_text = "\n".join(
            b["text"] for b in llm.calls[-1]["content"] if b.get("type") == "text"
        )
        assert "real creator-uploaded location photograph" not in wide_text
        assert "REFERENCE SET PLATE" in wide_text or "Set-plate ground truth" in wide_text


def test_non_wide_uploads_do_not_alias_wide_or_bypass_missing_wide_synthesis(
    project: Any, analysis: Any, tmp_path: Path
) -> None:
    """Uploading reverse/side/detail without wide must not clone reverse into wide."""
    write_workflows(project.path("workflows"), {"t2i": ".png", "still": ".png"})
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.visual_bible.settings = [
        SetDesign(name="Library", description="Wood-paneled library.")
    ]

    rev_src = _write_solid_png(tmp_path / "rev.png", (20, 210, 40))
    side_src = _write_solid_png(tmp_path / "side.png", (30, 50, 220))
    detail_src = _write_solid_png(tmp_path / "detail.png", (230, 200, 30))

    plates.lock_plate_panel(project, manifest, rev_src, "Library", "reverse", is_user_photo=True)
    plates.lock_plate_panel(project, manifest, side_src, "Library", "side", is_user_photo=True)
    plates.lock_plate_panel(project, manifest, detail_src, "Library", "detail", is_user_photo=True)

    scene = manifest.visual_bible.find_set("Library")
    assert scene is not None
    assert "wide" not in scene.panels
    assert "wide" not in scene.panel_sources
    assert set(scene.panels) == {"reverse", "side", "detail"}
    assert plates.compose_direct_turnaround_if_complete(project, manifest, "Library") is None

    orig_rev_bytes = project.path(scene.panels["reverse"]).read_bytes()
    orig_side_bytes = project.path(scene.panels["side"]).read_bytes()
    orig_detail_bytes = project.path(scene.panels["detail"]).read_bytes()

    ai_sheet = _quadrant_sheet_png(
        tmp_path / "lib_ai.png",
        ((220, 30, 30), (10, 10, 10), (15, 15, 15), (20, 20, 20)),
    )
    fake = FakeComfy(png=ai_sheet.read_bytes())
    comfy = ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)
    templates = load_templates(project, ["still"])

    plates.generate_turnaround(
        project, manifest, comfy, templates, "Library", preserve_uploaded_angles=True
    )
    assert len(fake.queued) == 1
    assert scene.panel_sources == {
        "wide": "ai_generated",
        "reverse": "original",
        "side": "original",
        "detail": "original",
    }
    assert project.path(scene.panels["reverse"]).read_bytes() == orig_rev_bytes
    assert project.path(scene.panels["side"]).read_bytes() == orig_side_bytes
    assert project.path(scene.panels["detail"]).read_bytes() == orig_detail_bytes
    assert scene.panels["wide"] != scene.panels["reverse"]
    with Image.open(project.path(scene.panels["wide"])) as wide_im:
        px = wide_im.convert("RGB").getpixel((wide_im.width // 2, wide_im.height // 2))
        assert isinstance(px, tuple)
        assert all(abs(px[i] - (220, 30, 30)[i]) <= 8 for i in range(3)), px


def test_mixed_provenance_lock_panel_turnaround_and_edit_preserve_primary_flag(
    project: Any, analysis: Any, tmp_path: Path
) -> None:
    """Uploading a secondary photo onto an AI primary plate keeps plate_is_user_photo=False."""
    write_workflows(project.path("workflows"), {"t2i": ".png", "still": ".png"})
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.visual_bible.settings = [SetDesign(name="Lobby", description="Marble lobby.")]

    ai_wide = _write_solid_png(tmp_path / "ai_wide.png", (70, 70, 70))
    real_rev = _write_solid_png(tmp_path / "real_rev.png", (40, 190, 80))
    plates.lock_plate(project, manifest, ai_wide, "Lobby", is_user_photo=False)
    plates.lock_plate_panel(project, manifest, real_rev, "Lobby", "reverse", is_user_photo=True)

    scene = manifest.visual_bible.find_set("Lobby")
    assert scene is not None
    assert scene.plate_is_user_photo is False
    assert scene.panel_sources == {"wide": "ai_generated", "reverse": "original"}
    assert scene.has_user_photo_plate("reverse") is True
    assert scene.has_user_photo_plate("wide") is False
    assert scene.has_user_photo_plate(None) is False

    ai_sheet = _quadrant_sheet_png(
        tmp_path / "lobby_ai.png",
        ((60, 60, 60), (10, 10, 10), (80, 90, 100), (110, 120, 130)),
    )
    plates.lock_turnaround(project, manifest, ai_sheet, "Lobby", preserve_uploaded_angles=True)
    assert scene.plate_is_user_photo is False
    assert scene.panel_sources["reverse"] == "original"
    assert scene.panel_sources["wide"] == "ai_generated"
    assert scene.has_user_photo_plate("reverse") is True
    assert scene.has_user_photo_plate("wide") is False

    # Editing an uploaded wide panel flips wide and primary provenance to AI while keeping reverse.
    real_wide = _write_solid_png(tmp_path / "real_wide.png", (200, 40, 40))
    plates.lock_plate_panel(project, manifest, real_wide, "Lobby", "wide", is_user_photo=True)
    assert scene.plate_is_user_photo is True
    fake = FakeComfy(png=_write_solid_png(tmp_path / "edited.png", (90, 90, 90)).read_bytes())
    comfy = ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)
    templates = load_templates(project, ["still"])
    plates.edit_plate(
        project, manifest, comfy, templates, "Lobby", "dim practical sconces", angle="wide"
    )
    assert scene.panel_sources["wide"] == "ai_generated"
    assert scene.panel_sources["reverse"] == "original"
    assert scene.plate_is_user_photo is False
    assert scene.has_user_photo_plate("wide") is False
    assert scene.has_user_photo_plate("reverse") is True


def test_in_project_symlinks_rejected_and_lock_false_direct_turnaround_non_destructive(
    project: Any, analysis: Any, tmp_path: Path
) -> None:
    """In-project symlinks are rejected before resolution, and lock=False preserves locked sheet."""
    assert "lock_plate_panel" in api.__all__
    with pytest.raises(ConfigError, match="Unknown plate angle"):
        plates.normalize_plate_angle(None)  # type: ignore[arg-type]

    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    real_inside = _write_solid_png(project.path("assets/plates/other.png"), (250, 0, 250))
    in_root_link_rel = "assets/plates/in_root_link.png"
    in_root_link = project.root / in_root_link_rel
    in_root_link.parent.mkdir(parents=True, exist_ok=True)
    in_root_link.symlink_to(real_inside)

    real_dir = project.root / "assets" / "plates" / "real_subdir"
    real_dir.mkdir(parents=True, exist_ok=True)
    _write_solid_png(real_dir / "nested.png", (10, 250, 250))
    dir_link = project.root / "assets" / "plates" / "linked_subdir"
    dir_link.symlink_to(real_dir)

    assert plates._safe_project_file(project, in_root_link_rel) is None
    assert plates._safe_project_file(project, "assets/plates/linked_subdir/nested.png") is None

    manifest.visual_bible.settings = [
        SetDesign(
            name="Cellar",
            description="Stone cellar",
            plate=in_root_link_rel,
            plate_is_user_photo=True,
            panels={"wide": in_root_link_rel},
            panel_sources={"wide": "original"},
        )
    ]
    ai_sheet = _quadrant_sheet_png(
        tmp_path / "cellar_ai.png",
        ((50, 60, 70), (60, 70, 80), (70, 80, 90), (80, 90, 100)),
    )
    scene = plates.lock_turnaround(
        project, manifest, ai_sheet, "Cellar", preserve_uploaded_angles=True
    )
    assert scene.panel_sources["wide"] == "ai_generated"
    assert scene.plate_is_user_photo is False
    assert scene.plate == scene.panels["wide"]
    assert not (project.root / scene.plate).is_symlink()

    # Upload all 4 real angles, lock sheet, then verify lock=False does not overwrite locked sheet.
    for angle, color in (
        ("wide", (210, 30, 30)),
        ("reverse", (30, 210, 30)),
        ("side", (30, 30, 210)),
        ("detail", (210, 210, 30)),
    ):
        plates.lock_plate_panel(
            project,
            manifest,
            _write_solid_png(tmp_path / f"cellar_{angle}.png", color),
            "Cellar",
            angle,
            is_user_photo=True,
        )
    assert scene.sheet is not None
    locked_sheet_path = project.path(scene.sheet)
    locked_sheet_path.write_bytes(b"sentinel-locked-sheet")
    preview = plates.compose_direct_turnaround_if_complete(project, manifest, "Cellar", lock=False)
    assert preview is not None
    assert preview.candidates[0] != locked_sheet_path
    assert preview.candidates[0].is_file()
    assert locked_sheet_path.read_bytes() == b"sentinel-locked-sheet"
    assert preview.sheet == scene.sheet


def test_vision_qc_fallback_to_ai_primary_plate_does_not_inherit_missing_panel_provenance(
    project: Any,
) -> None:
    """When shot.plate_angle panel is missing and runner falls back to AI plate, QC sees AI."""
    still = _write_solid_png(
        project.path("assets/stills/s00_01.png"), (110, 100, 90), size=(1280, 720)
    )
    ai_primary = _write_solid_png(
        project.path("assets/plates/hall.png"), (70, 70, 70), size=(1280, 720)
    )
    shot = Shot(
        index=0,
        id="s00",
        start=0.0,
        end=4.0,
        num_frames=96,
        audio_slice=AudioSlice(start=0.0, end=4.0, head_handle=0.0, path="assets/s00.wav"),
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        setting="Main Hall",
        plate_angle="reverse",
        characters=["lead"],
        still_prompt="Reverse shot in Main Hall.",
        motion_prompt="Subtle movement.",
    )
    manifest = Manifest(
        title="Fallback QC",
        duration=4.0,
        fps=24,
        character=Character(name="Lead", appearance="jacket"),
        characters={"lead": Character(name="Lead", appearance="jacket")},
        visual_bible=VisualBible(
            style="live-action",
            exclusions=["no windows", "no text"],
            rules=["Never show windows."],
            settings=[
                SetDesign(
                    name="Main Hall",
                    sections=["verse_1"],
                    description="Bare hall.",
                    plate=project.rel(ai_primary),
                    plate_is_user_photo=False,
                    panels={"reverse": "assets/plates/main_hall/missing_reverse.png"},
                    panel_sources={"reverse": "original"},
                )
            ],
        ),
        shots=[shot],
    )
    llm = _RecordingLLM()
    judge = VisionJudge(llm)  # type: ignore[arg-type]
    iqc = ImageQC(project.config.qc, project.config.video, None, judge)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy),
        QualityGates(image=iqc, video=None, face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {},
        RunBudget(5),
    )
    report = runner._check(shot, AssetKind.STILL, still)
    assert report.passed is True
    all_text = "\n".join(b["text"] for b in llm.calls[-1]["content"] if b.get("type") == "text")
    assert "real creator-uploaded location photograph" not in all_text
