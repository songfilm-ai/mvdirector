# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for model-agnostic neutral-grey cutout helpers, clutter detection, and ComfyUI probing."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

from mvdirector import api
from mvdirector.comfy.client import (
    ComfyClient,
    node_accepts_input,
    node_input_names,
    prune_unsupported_node_inputs,
)
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.config import ComfyConfig, ProjectConfig
from mvdirector.errors import ConfigError
from mvdirector.generation import props as props_mod
from mvdirector.generation import reference as ref_mod
from mvdirector.generation.cutout import (
    NEUTRAL_GREY_HEX,
    NEUTRAL_GREY_RGB,
    BackgroundRemovalHook,
    analyze_background_clutter,
    apply_background_removal,
    composite_cutout_on_neutral_grey,
    derived_cutout_path,
    is_cluttered_background,
    remove_derived_cutout,
    resolve_conditioning_asset_path,
    save_derived_cutout,
)
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    PropDesign,
    ReferenceSet,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy


class _StubCutoutHook:
    """Synthetic model-agnostic cutout hook returning an RGBA image with a centered subject."""

    def __init__(self) -> None:
        self.seen_sizes: list[tuple[int, int]] = []
        self.seen_exif: list[bool] = []
        self.seen_bg: list[tuple[int, int, int]] = []

    def remove_background(
        self,
        image: Image.Image,
        *,
        background_rgb: tuple[int, int, int] = NEUTRAL_GREY_RGB,
    ) -> Image.Image:
        self.seen_sizes.append(image.size)
        self.seen_exif.append(bool(image.info.get("exif")))
        self.seen_bg.append(background_rgb)
        w, h = image.size
        rgba = image.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.uint8).copy()
        alpha = np.zeros((h, w), dtype=np.uint8)
        alpha[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 255
        arr[:, :, 3] = alpha
        return Image.fromarray(arr, mode="RGBA")


def _image_with_exif_orientation_6() -> Image.Image:
    """Create a 40x20 RGB image carrying EXIF Orientation=6 (90° CW -> 20x40 upright)."""
    base = Image.new("RGB", (40, 20), (180, 40, 40))
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: Rotate 90 CW
    exif[0x010F] = "TestCamera"
    buf = io.BytesIO()
    base.save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)
    return Image.open(buf)


# ------------------------------------------------------------------ 1. Compositing & Hook


def test_composite_cutout_on_neutral_grey_rgba_and_alpha_mask() -> None:
    assert NEUTRAL_GREY_RGB == (235, 235, 235)
    assert NEUTRAL_GREY_HEX == "#EBEBEB"

    # RGBA foreground (red center on transparent outer border).
    rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    for y in range(20, 44):
        for x in range(20, 44):
            rgba.putpixel((x, y), (200, 30, 30, 255))
    rgba.info["comment"] = "should-be-stripped"

    out = composite_cutout_on_neutral_grey(rgba)
    assert out.mode == "RGB"
    assert out.size == (64, 64)
    assert out.info == {}
    assert out.getpixel((0, 0)) == NEUTRAL_GREY_RGB
    assert out.getpixel((32, 32)) == (200, 30, 30)
    # Caller input is untouched.
    assert rgba.mode == "RGBA"
    assert rgba.info.get("comment") == "should-be-stripped"

    # Explicit alpha_mask (different size -> cleanly resized to match RGB image).
    rgb = Image.new("RGB", (64, 64), (20, 120, 220))
    mask = Image.new("L", (32, 32), 0)
    for y in range(8, 24):
        for x in range(8, 24):
            mask.putpixel((x, y), 255)
    masked = composite_cutout_on_neutral_grey(rgb, alpha_mask=mask)
    assert masked.mode == "RGB"
    assert masked.getpixel((0, 0)) == NEUTRAL_GREY_RGB
    assert masked.getpixel((32, 32)) == (20, 120, 220)


def test_apply_background_removal_strips_exif_caps_edge_and_validates() -> None:
    hook = _StubCutoutHook()
    assert isinstance(hook, BackgroundRemovalHook)

    oriented = _image_with_exif_orientation_6()
    try:
        cutout = apply_background_removal(oriented, hook, max_edge=32)
    finally:
        oriented.close()

    # Orientation=6 transposes 40x20 -> 20x40, then max_edge=32 scales to 16x32.
    assert hook.seen_sizes == [(16, 32)]
    assert hook.seen_exif == [False]
    assert hook.seen_bg == [NEUTRAL_GREY_RGB]
    assert cutout.mode == "RGB"
    assert cutout.size == (16, 32)
    assert cutout.info == {}
    assert cutout.getpixel((0, 0)) == NEUTRAL_GREY_RGB
    assert cutout.getpixel((8, 16)) != NEUTRAL_GREY_RGB

    # Validation guards: pixel-bomb cap, invalid rgb, boolean channels, non-Image return.
    small = Image.new("RGB", (32, 32), (10, 20, 30))
    with pytest.raises(ConfigError, match="pixel limit"):
        composite_cutout_on_neutral_grey(small, max_pixels=100)
    with pytest.raises(ConfigError, match="background_rgb"):
        composite_cutout_on_neutral_grey(small, background_rgb=(True, 0, 0))  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="background_rgb"):
        composite_cutout_on_neutral_grey(small, background_rgb=(300, 0, 0))

    class _BadHook:
        def remove_background(
            self,
            image: Image.Image,
            *,
            background_rgb: tuple[int, int, int] = NEUTRAL_GREY_RGB,
        ) -> Any:
            return "not-an-image"

    with pytest.raises(ConfigError, match="PIL Image"):
        apply_background_removal(small, _BadHook())  # type: ignore[arg-type]


# ------------------------------------------------------------------ 2. Background Clutter


def test_background_clutter_distinguishes_plain_backdrops_from_cluttered_scenes() -> None:
    # 1. Plain neutral studio grey backdrop with a colorful subject & torso exiting bottom center.
    studio_portrait = np.full((256, 256, 3), 235, dtype=np.uint8)
    # Head in center + colorful striped shirt touching bottom center (x=80..176, y=170..256).
    studio_portrait[50:150, 90:166] = (185, 145, 120)
    for x in range(70, 186):
        studio_portrait[150:256, x] = (220, 30, 30) if (x // 4) % 2 == 0 else (30, 40, 200)
    res_studio = analyze_background_clutter(Image.fromarray(studio_portrait, mode="RGB"))
    assert res_studio.is_cluttered is False
    assert res_studio.recommend_clean_background is False
    assert res_studio.reason == "plain_backdrop_detected"

    # 2. Smooth studio cyclorama gradient (soft lighting falloff).
    grad_y = np.linspace(240, 190, 256, dtype=np.uint8)[:, None, None]
    studio_grad = np.broadcast_to(grad_y, (256, 256, 3)).copy()
    assert is_cluttered_background(Image.fromarray(studio_grad, mode="RGB")) is False

    # 3. Transparent PNG already cut out -> plain backdrop.
    transparent = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    for y in range(32, 96):
        for x in range(32, 96):
            transparent.putpixel((x, y), (140, 90, 70, 255))
    res_alpha = analyze_background_clutter(transparent)
    assert res_alpha.is_cluttered is False
    assert res_alpha.reason == "transparent_background_detected"

    # 4. Cluttered room / bookshelves / high-frequency scene around the perimeter.
    rng = np.random.default_rng(74)
    cluttered = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    res_cluttered = analyze_background_clutter(Image.fromarray(cluttered, mode="RGB"))
    assert res_cluttered.is_cluttered is True
    assert res_cluttered.recommend_clean_background is True
    assert res_cluttered.reason == "cluttered_background_detected"

    # 5. Structured indoor/outdoor split background (bright window left, dark brick right).
    split_scene = np.zeros((256, 256, 3), dtype=np.uint8)
    split_scene[:, :128] = (240, 235, 210)
    split_scene[:, 128:] = (45, 35, 30)
    for y in range(0, 256, 12):
        split_scene[y : y + 2, 128:] = (160, 90, 60)
    assert is_cluttered_background(Image.fromarray(split_scene, mode="RGB")) is True

    # 6. Tiny image fails safe to False.
    assert is_cluttered_background(Image.new("RGB", (8, 8), (120, 80, 40))) is False


# ------------------------------------------------------------------ 3. Storage Containment


def test_derived_cutout_storage_containment_and_symlink_blocking(tmp_path: Path) -> None:
    proj_dir = api.init_project(tmp_path / "cutout_proj")
    project = Project(proj_dir, ProjectConfig())

    panel = proj_dir / "assets" / "reference" / "lead_base" / "lead_base_front.png"
    panel.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (180, 50, 50)).save(panel)

    # Before cutout exists, conditioning resolves to original.
    assert resolve_conditioning_asset_path(project, panel) == panel

    # Save derived cutout -> original stays untouched, conditioning resolves to cutout.
    cutout_rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    for y in range(16, 48):
        for x in range(16, 48):
            cutout_rgba.putpixel((x, y), (180, 50, 50, 255))
    saved = save_derived_cutout(proj_dir, panel, cutout_rgba)
    assert saved == derived_cutout_path(panel)
    assert saved.is_file()
    assert resolve_conditioning_asset_path(project, panel) == saved

    with Image.open(panel) as orig_img, Image.open(saved) as cut_img:
        assert orig_img.getpixel((0, 0)) == (180, 50, 50)
        assert cut_img.getpixel((0, 0)) == NEUTRAL_GREY_RGB

    # Removal cleans up derived cutout and falls back to original.
    removed = remove_derived_cutout(proj_dir, panel)
    assert removed == saved
    assert not saved.exists()
    assert resolve_conditioning_asset_path(project, panel) == panel

    # Reject outside allowed roots (assets/plates, inputs/, path traversal).
    plate = proj_dir / "assets" / "plates" / "room.png"
    plate.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), (90, 90, 90)).save(plate)
    with pytest.raises(ConfigError, match="outside contained project assets"):
        save_derived_cutout(proj_dir, plate, cutout_rgba)

    escape = proj_dir / "assets" / "reference" / ".." / ".." / "evil.png"
    with pytest.raises(ConfigError, match="outside contained project assets"):
        save_derived_cutout(proj_dir, escape, cutout_rgba)

    # Reject symlinked cutouts/ directory and symlinked cutout files.
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_img = outside / "leaked.png"
    Image.new("RGB", (32, 32), (10, 200, 10)).save(outside_img)

    cutout_dir = panel.parent / "cutouts"
    cutout_dir.mkdir(parents=True, exist_ok=True)
    symlink_cutout = cutout_dir / f"{panel.stem}_cutout.png"
    symlink_cutout.symlink_to(outside_img)
    assert resolve_conditioning_asset_path(project, panel) == panel
    with pytest.raises(ConfigError, match="outside contained project assets"):
        save_derived_cutout(proj_dir, panel, cutout_rgba)
    assert remove_derived_cutout(proj_dir, panel) is None
    symlink_cutout.unlink()

    # Symlinked cutouts directory itself must also be refused.
    cutout_dir.rmdir()
    cutout_dir.symlink_to(outside)
    assert resolve_conditioning_asset_path(project, panel) == panel
    with pytest.raises(ConfigError, match="outside contained project assets"):
        save_derived_cutout(proj_dir, panel, cutout_rgba)


# ------------------------------------------------------------------ 4. Composed ShotRunner


def test_shot_runner_prefers_derived_cutouts_and_lock_invalidates_stale(tmp_path: Path) -> None:
    proj_dir = api.init_project(tmp_path / "runner_cutout_proj")
    project = Project(proj_dir, ProjectConfig())

    # Prepare character panels + prop plate with originals.
    front = proj_dir / "assets" / "reference" / "lead_base" / "lead_base_front.png"
    face = proj_dir / "assets" / "reference" / "lead_base" / "lead_base_face.png"
    prop_plate = proj_dir / "assets" / "props" / "guitar.png"
    front.parent.mkdir(parents=True, exist_ok=True)
    prop_plate.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (100, 20, 20)).save(front)
    Image.new("RGB", (64, 64), (20, 100, 20)).save(face)
    Image.new("RGB", (64, 64), (20, 20, 100)).save(prop_plate)

    front_cutout = save_derived_cutout(
        proj_dir, front, Image.new("RGB", (64, 64), NEUTRAL_GREY_RGB)
    )
    face_cutout = save_derived_cutout(proj_dir, face, Image.new("RGB", (64, 64), NEUTRAL_GREY_RGB))
    prop_cutout = save_derived_cutout(
        proj_dir, prop_plate, Image.new("RGB", (64, 64), NEUTRAL_GREY_RGB)
    )

    lead = Character(
        name="Lead",
        appearance="performer",
        references={
            "base": ReferenceSet(
                sheet=project.rel(front),
                panels={"front": project.rel(front), "face": project.rel(face)},
            )
        },
    )
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt="Lead holding guitar under warm spotlight",
        motion_prompt="slow push in",
        props=["guitar"],
        audio_slice=AudioSlice(path="assets/audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
    )
    manifest = Manifest(
        title="Cutout Conditioning Test",
        duration=4.0,
        fps=24,
        character=lead,
        characters={"lead": lead},
        visual_bible=VisualBible(
            style="live action",
            props=[PropDesign(id="guitar", name="Vintage Guitar", plate=project.rel(prop_plate))],
        ),
        shots=[shot],
    )

    bindings = WorkflowBindings.model_validate(
        {
            "workflow": "still.api.json",
            "inputs": {
                "positive_prompt": [{"node": "1", "field": "text"}],
                "reference_image": [{"node": "2", "field": "image"}],
                "reference_face": [{"node": "3", "field": "image"}],
                "prop_image": [{"node": "4", "field": "image"}],
            },
            "output": {"node": "5", "extensions": [".png"]},
        }
    )
    graph = {
        "1": {"class_type": "Prompt", "inputs": {"text": ""}},
        "2": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "3": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "4": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "5": {"class_type": "SaveImage", "inputs": {}},
    }
    template = WorkflowTemplate("still", bindings, graph)

    runner = ShotRunner(
        project=project,
        manifest=manifest,
        comfy=None,  # type: ignore[arg-type]
        gates=QualityGates(image=None, video=None, face_analyzer=None),  # type: ignore[arg-type]
        policy=RetryPolicy(project.config.retry, project.config.seed, None),
        templates={"still": template},
        budget=RunBudget(5),
    )

    prop_refs = runner._prop_paths(shot, for_qc=False)
    assert prop_refs == [("Vintage Guitar", prop_cutout)]
    # QC lookup and Vision QC extra references still see the verbatim original prop plate.
    assert runner._prop_paths(shot, for_qc=True) == [("Vintage Guitar", prop_plate)]
    assert ("Prop: Vintage Guitar", prop_plate) in runner._extra_reference_images(
        shot, prop_refs=prop_refs
    )
    assert ("Prop: Vintage Guitar", prop_plate) in runner._extra_reference_images(shot)

    still_refs = runner._collect_reference_paths(
        shot, template, None, require_primary_reference=True, prop_refs=prop_refs
    )
    ref_map = {param: path for param, _, path in still_refs}
    assert ref_map["reference_image"] == front_cutout
    assert ref_map["reference_face"] == face_cutout
    # Manifest paths remain verbatim originals.
    assert manifest.characters["lead"].references["base"].panels["front"] == project.rel(front)
    assert manifest.visual_bible.props[0].plate == project.rel(prop_plate)

    # Re-locking a prop or reference overwrites the original and removes any stale cutout.
    replacement = tmp_path / "new_prop.png"
    Image.new("RGB", (64, 64), (50, 200, 150)).save(replacement)
    props_mod.lock_prop(project, manifest, replacement, "guitar")
    assert not prop_cutout.exists()
    assert runner._prop_paths(shot, for_qc=False) == [("Vintage Guitar", prop_plate)]

    sheet_path = proj_dir / "assets" / "reference" / "lead_base_sheet.png"
    Image.new("RGB", (64, 64), (80, 80, 80)).save(sheet_path)
    sheet_cutout = save_derived_cutout(
        proj_dir, sheet_path, Image.new("RGB", (64, 64), NEUTRAL_GREY_RGB)
    )
    assert sheet_cutout.is_file()
    ref_mod.lock_reference(project, manifest, replacement, split=False, character_id="lead")
    assert not sheet_cutout.exists()


# ------------------------------------------------------------------ 5. ComfyUI Feature Detection


def test_comfy_node_input_feature_detection_and_pruning() -> None:
    info_modern: dict[str, Any] = {
        "RemoveBackground": {
            "input": {
                "required": {"model": ["BG_MODEL"], "image": ["IMAGE"]},
                "optional": {"resolution": ["INT", {"default": 1024}]},
            }
        }
    }
    info_legacy: dict[str, Any] = {
        "RemoveBackground": {
            "input": {
                "required": {"model": ["BG_MODEL"], "image": ["IMAGE"]},
            }
        }
    }

    assert node_input_names(info_modern, "RemoveBackground") == frozenset(
        {"model", "image", "resolution"}
    )
    assert node_accepts_input(info_modern, "RemoveBackground", "resolution") is True
    assert node_accepts_input(info_legacy, "RemoveBackground", "resolution") is False
    assert node_accepts_input(info_legacy, "MissingNode", "resolution") is False

    base_graph: dict[str, Any] = {
        "3": {
            "class_type": "RemoveBackground",
            "inputs": {"model": ["2", 0], "image": ["1", 0], "resolution": 1024},
        }
    }
    kept = prune_unsupported_node_inputs(
        base_graph, info_modern, optional_inputs={"RemoveBackground": ("resolution",)}
    )
    assert kept["3"]["inputs"]["resolution"] == 1024

    stripped = prune_unsupported_node_inputs(
        base_graph, info_legacy, optional_inputs={"RemoveBackground": ("resolution",)}
    )
    assert "resolution" not in stripped["3"]["inputs"]
    # Original input dict is never mutated.
    assert base_graph["3"]["inputs"]["resolution"] == 1024

    # Live ComfyClient.node_supports_input over mocked HTTP transport.
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/object_info/RemoveBackground":
            return httpx.Response(200, content=json.dumps(info_legacy).encode("utf-8"))
        return httpx.Response(404)

    with ComfyClient(
        ComfyConfig(base_url="http://comfy.test:8188"),
        transport=httpx.MockTransport(_handler),
    ) as client:
        assert client.node_supports_input("RemoveBackground", "resolution") is False
        assert client.node_supports_input("RemoveBackground", "image") is True


def test_concurrent_derived_cutout_writes_and_null_byte_rejection(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    proj_dir = api.init_project(tmp_path / "stress_cutout")
    project = Project(proj_dir, ProjectConfig())
    panel = proj_dir / "assets" / "reference" / "lead_base" / "lead_base_front.png"
    panel.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (100, 100, 100)).save(panel)

    def _worker(idx: int) -> bool:
        img = Image.new("RGB", (64, 64), (idx % 256, 235, 235))
        saved = save_derived_cutout(proj_dir, panel, img)
        resolved = resolve_conditioning_asset_path(project, panel)
        with Image.open(resolved) as loaded:
            return saved == resolved and loaded.size == (64, 64)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(24)))
    assert all(results)

    # Null-byte path injection rejected cleanly.
    with pytest.raises(ConfigError, match="outside contained"):
        save_derived_cutout(
            proj_dir,
            proj_dir / "assets" / "reference" / "bad\x00name.png",
            Image.new("RGB", (16, 16)),
        )


def test_cutout_is_bound_to_source_content_not_mtime(tmp_path: Path) -> None:
    """Cutouts follow source content: a replaced source is never conditioned via an old cutout,
    and arbitrary mtimes (object-storage pulls in any order) never disable a matching cutout."""
    import os

    proj_dir = api.init_project(tmp_path / "stale_proj")
    project = Project(proj_dir, ProjectConfig())
    panel = proj_dir / "assets" / "reference" / "lead_base" / "lead_base_front.png"
    panel.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (180, 50, 50)).save(panel)
    saved = save_derived_cutout(proj_dir, panel, Image.new("RGBA", (64, 64), (180, 50, 50, 255)))
    assert resolve_conditioning_asset_path(project, panel) == saved

    # A pull that writes the source after the cutout (newer mtime, same bytes) keeps it valid.
    cut_ns = saved.stat().st_mtime_ns
    os.utime(panel, ns=(cut_ns + 5_000_000_000, cut_ns + 5_000_000_000))
    assert resolve_conditioning_asset_path(project, panel) == saved

    # Another writer replaces the source without remove_derived_cutout: fall back to the original,
    # even though the stale cutout is now the newer file.
    Image.new("RGB", (64, 64), (20, 90, 200)).save(panel)
    src_ns = panel.stat().st_mtime_ns
    os.utime(saved, ns=(src_ns + 5_000_000_000, src_ns + 5_000_000_000))
    assert resolve_conditioning_asset_path(project, panel) == panel

    # Re-deriving for the new source makes the cutout current again.
    fresh = save_derived_cutout(proj_dir, panel, Image.new("RGBA", (64, 64), (20, 90, 200, 255)))
    assert resolve_conditioning_asset_path(project, panel) == fresh

    # A cutout written without the source digest (not by save_derived_cutout) is never trusted.
    Image.new("RGB", (64, 64), (235, 235, 235)).save(fresh)
    assert resolve_conditioning_asset_path(project, panel) == panel
