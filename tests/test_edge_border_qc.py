# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for deterministic full-bleed edge/border QC and repair-first retry routing (SF-120)."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter
from pydantic import ValidationError

from mvdirector import calibrate
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import (
    ImageQCConfig,
    ProjectConfig,
    QCConfig,
    RetryConfig,
    VideoConfig,
    load_config,
)
from mvdirector.generation.runner import RunBudget, ShotRunner, _filter_repair_directives
from mvdirector.models import (
    AssetKind,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    DefectTag,
    Framing,
    Manifest,
    QCReport,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
)
from mvdirector.planning.compiled import compile_shot_for_qc
from mvdirector.qc.borders import (
    EDGE_BORDER_REPAIR_INSTRUCTION,
    analyze_edge_borders,
    edge_border_check,
)
from mvdirector.qc.faces import Face
from mvdirector.qc.image import ImageQC
from mvdirector.qc.vision import VisionJudge, VisionVerdict
from mvdirector.retry import (
    _REPAIRABLE_STILL_CHECKS,
    RetryPolicy,
    edge_border_repair_instruction,
    is_edge_border_only_failure,
)

# ---------------------------------------------------------------------------
# Synthetic image builders (song- and style-agnostic)
# ---------------------------------------------------------------------------


def _make_natural_scene(width: int = 1280, height: int = 720, seed: int = 42) -> np.ndarray:
    """Synthesize a textured full-bleed outdoor/indoor scene with natural lighting and grain."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn, xn = yy / float(height), xx / float(width)
    img = np.zeros((height, width, 3), dtype=np.float32)
    sky = yn < 0.42
    img[sky, 0] = 70.0 + 60.0 * (yn[sky] / 0.42)
    img[sky, 1] = 130.0 + 50.0 * (yn[sky] / 0.42)
    img[sky, 2] = 215.0 - 25.0 * (yn[sky] / 0.42)
    ground = ~sky
    img[ground, 0] = 95.0 + 50.0 * np.sin(xn[ground] * 5.0) + 30.0 * (yn[ground] - 0.42)
    img[ground, 1] = 85.0 + 35.0 * np.cos(xn[ground] * 4.0)
    img[ground, 2] = 75.0 + 25.0 * np.sin(yn[ground] * 8.0)
    img += rng.normal(0.0, 12.0, size=(height, width, 3))
    r2 = ((xn - 0.5) / 0.25) ** 2 + ((yn - 0.55) / 0.32) ** 2
    img += np.exp(-r2)[..., None] * np.array([65.0, 45.0, 30.0], dtype=np.float32)
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _apply_rounded_mask(
    base: np.ndarray, *, radius: int = 80, blur: float = 0.0, border: int = 0, bg: int = 5
) -> np.ndarray:
    h, w = base.shape[:2]
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [border, border, w - 1 - border, h - 1 - border], radius=radius, fill=255
    )
    if blur > 0.0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=blur))
    alpha = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
    out = base.astype(np.float32) * alpha + float(bg) * (1.0 - alpha)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _apply_radial_vignette(base: np.ndarray, *, strength: float, power: float) -> np.ndarray:
    h, w = base.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - w / 2.0) / (w / 2.0)
    yn = (yy - h / 2.0) / (h / 2.0)
    r = np.sqrt((xn**2 + yn**2) / 2.0)
    mask = np.clip(1.0 - strength * (r**power), 0.02, 1.0)
    return np.clip(base.astype(np.float32) * mask[..., None], 0.0, 255.0).astype(np.uint8)


def _save_png(path: Path, rgb: np.ndarray) -> Path:
    Image.fromarray(rgb).save(path)
    return path


def _make_manifest_and_shot(
    *,
    shot_type: ShotType = ShotType.BROLL,
    framing_device: bool = False,
) -> tuple[Manifest, Shot]:
    char = Character(name="Lead", appearance="performer in dark wool coat")
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        type=shot_type,
        framing=Framing.MEDIUM_CLOSE if shot_type.shows_singer else Framing.WIDE,
        setting="Stage",
        character="lead" if shot_type.shows_singer else None,
        characters=["lead"] if shot_type.shows_singer else [],
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        still_prompt="Atmospheric establishing frame across an architectural hall.",
        motion_prompt="Subtle ambient drift.",
        spec=ShotSpec(
            framing=Framing.MEDIUM_CLOSE if shot_type.shows_singer else Framing.WIDE,
            framing_device=framing_device,
            still_scene="Atmospheric establishing frame across an architectural hall.",
            motion_action="Subtle ambient drift.",
        ),
        audio_slice=AudioSlice(path="audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
    )
    manifest = Manifest(
        title="Generalized Border Test",
        duration=4.0,
        fps=24,
        character=char,
        characters={"lead": char},
        visual_bible=VisualBible(
            style="naturalistic widescreen cinema",
            settings=[SetDesign(name="Stage", description="Open architectural hall")],
        ),
        shots=[shot],
    )
    return manifest, shot


class _CountingVisionLLM:
    def __init__(self, verdict: VisionVerdict | None = None) -> None:
        self.calls = 0
        self._verdict = verdict or VisionVerdict(
            spec_match=0.92, artifact_free=0.90, character_match=0.90, issues=[], fix=""
        )

    def complete_json(
        self, *, system: str, content: list[dict[str, Any]], schema: Any, **kwargs: Any
    ) -> Any:
        del system, content, schema, kwargs
        self.calls += 1
        return self._verdict


class _StubFaces:
    def __init__(self, faces: list[Face]) -> None:
        self._faces = faces

    def faces(self, image: np.ndarray) -> list[Face]:
        del image
        return list(self._faces)


# ---------------------------------------------------------------------------
# 1. Config, model & calibration schema tests
# ---------------------------------------------------------------------------


def test_edge_border_config_defaults_validation_and_template(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = ImageQCConfig()
    assert cfg.edge_border_check is True
    assert cfg.edge_border_hard is False

    for bad_bool in ("true", "false", 1, 0, None):
        with pytest.raises(ValidationError):
            ImageQCConfig(edge_border_check=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            ImageQCConfig(edge_border_hard=bad_bool)  # type: ignore[arg-type]

    monkeypatch.delenv("COMFY_URL", raising=False)
    monkeypatch.delenv("MVD_LLM_URL", raising=False)
    template_res = resources.files("mvdirector") / "templates" / "project.yaml"
    template_text = template_res.read_text(encoding="utf-8")
    assert "edge_border_check: true" in template_text
    assert "edge_border_hard: false" in template_text
    with resources.as_file(template_res) as tpl_path:
        loaded = load_config(tpl_path, environ={})
    assert loaded.qc.image.edge_border_check is True
    assert loaded.qc.image.edge_border_hard is False

    for metric in (
        "edge_border_score",
        "edge_border_uniform_bars",
        "edge_border_rounded_corners",
        "edge_border_sprockets",
        "edge_border_chromatic_bars",
        "edge_border_max_depth_frac",
    ):
        assert metric in calibrate._IGNORED_METRICS


def test_shot_spec_framing_device_validation_serialization_and_compile() -> None:
    spec_default = ShotSpec(framing=Framing.WIDE)
    assert spec_default.framing_device is False
    assert "framing_device" not in spec_default.model_dump()

    spec_on = ShotSpec(framing=Framing.WIDE, framing_device=True)
    assert spec_on.framing_device is True
    assert spec_on.model_dump()["framing_device"] is True

    for bad in ("true", 1, 0, None):
        with pytest.raises(ValidationError):
            ShotSpec(framing=Framing.WIDE, framing_device=bad)  # type: ignore[arg-type]

    manifest, shot = _make_manifest_and_shot(framing_device=True)
    compiled = compile_shot_for_qc(manifest, shot, kind=AssetKind.STILL)
    assert compiled.framing_device is True


# ---------------------------------------------------------------------------
# 2. Positive artifact detection tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("width", "height"),
    [(640, 360), (832, 480), (1280, 720), (1920, 1080)],
)
def test_detects_uniform_black_perimeter_frame_across_resolutions(width: int, height: int) -> None:
    img = _make_natural_scene(width, height, seed=10)
    bw = max(8, int(round(0.025 * width)))
    bh = max(8, int(round(0.03 * height)))
    img[:bh, :] = 4
    img[-bh:, :] = 4
    img[:, :bw] = 4
    img[:, -bw:] = 4

    analysis = analyze_edge_borders(img)
    assert analysis is not None and analysis.has_artifact
    assert "perimeter_border" in analysis.artifact_kinds
    assert analysis.score < 0.5
    assert analysis.metrics["edge_border_uniform_bars"] >= 1.0


def test_detects_uniform_light_matte_perimeter_frame() -> None:
    rng = np.random.default_rng(14)
    base = _make_natural_scene(seed=14)
    matte = np.clip(
        np.full_like(base, [238, 232, 220], dtype=np.float32) + rng.normal(0.0, 2.0, base.shape),
        0,
        255,
    ).astype(np.uint8)
    matte[28:-28, 36:-36] = base[28:-28, 36:-36]

    analysis = analyze_edge_borders(matte)
    assert analysis is not None and analysis.has_artifact
    assert "perimeter_border" in analysis.artifact_kinds


def test_detects_vertical_pillarbox_bars_noisy_and_vertical_aspect() -> None:
    rng = np.random.default_rng(21)
    base = _make_natural_scene(seed=21)

    # 4:3 inside 16:9 with slight VAE noise
    im_43 = base.copy()
    im_43[:, :160] = np.clip(rng.normal(6.0, 2.0, (720, 160, 3)), 0, 255).astype(np.uint8)
    im_43[:, -160:] = np.clip(rng.normal(6.0, 2.0, (720, 160, 3)), 0, 255).astype(np.uint8)
    res_43 = analyze_edge_borders(im_43)
    assert res_43 is not None and "pillarbox_bars" in res_43.artifact_kinds

    # 9:16 vertical inside 16:9
    im_916 = base.copy()
    im_916[:, :436] = 2
    im_916[:, -436:] = 2
    res_916 = analyze_edge_borders(im_916)
    assert res_916 is not None and "pillarbox_bars" in res_916.artifact_kinds


def test_detects_horizontal_letterbox_bars_including_soft_seam_and_dark_subject() -> None:
    base = _make_natural_scene(seed=31)

    # Standard 2.39:1 letterbox with subtle VAE blur
    im_lb = base.copy()
    im_lb[:88, :] = 4
    im_lb[-88:, :] = 4
    im_soft = np.asarray(Image.fromarray(im_lb).filter(ImageFilter.GaussianBlur(1.5)))
    res_soft = analyze_edge_borders(im_soft)
    assert res_soft is not None and "letterbox_bars" in res_soft.artifact_kinds

    # Dark foreground subject overlapping 25% of the bottom letterbox seam
    im_coat = im_lb.copy()
    im_coat[380:632, 480:800] = 5
    res_coat = analyze_edge_borders(im_coat)
    assert res_coat is not None and "letterbox_bars" in res_coat.artifact_kinds

    # Single-side narrow razor-sharp dead-black strip
    im_single = base.copy()
    im_single[:, :20] = 2
    res_single = analyze_edge_borders(im_single)
    assert res_single is not None and "edge_bar" in res_single.artifact_kinds

    # 16:9 widescreen baked inside a 9:16 portrait canvas (~34% top/bottom letterbox bars)
    portrait_lb = _make_natural_scene(width=720, height=1280, seed=32)
    portrait_lb[:436, :] = 3
    portrait_lb[-436:, :] = 3
    res_portrait_lb = analyze_edge_borders(portrait_lb)
    assert res_portrait_lb is not None and "letterbox_bars" in res_portrait_lb.artifact_kinds


def test_detects_rounded_black_corner_film_frame_masks() -> None:
    base = _make_natural_scene(seed=41)

    # Crisp and softly feathered rounded corners
    for blur in (0.0, 2.5, 5.0):
        masked = _apply_rounded_mask(base, radius=85, blur=blur, bg=5)
        res = analyze_edge_borders(masked)
        assert res is not None and "rounded_corner_mask" in res.artifact_kinds, f"blur={blur}"
        assert res.metrics["edge_border_rounded_corners"] == 1.0

    # Combined thin outer black border + rounded inner corners (including compact 96x96 bounds)
    combo = _apply_rounded_mask(base, radius=72, blur=1.0, border=16, bg=4)
    res_combo = analyze_edge_borders(combo)
    assert res_combo is not None
    assert "perimeter_border" in res_combo.artifact_kinds
    assert "rounded_corner_mask" in res_combo.artifact_kinds

    small_masked = _apply_rounded_mask(_make_natural_scene(96, 96, seed=44), radius=24, bg=4)
    res_small = analyze_edge_borders(small_masked)
    assert res_small is not None and "rounded_corner_mask" in res_small.artifact_kinds


def test_detects_film_edge_sprocket_strips() -> None:
    base = _make_natural_scene(seed=51)

    # Bilateral 35mm vertical sprocket borders
    im_35 = base.copy()
    im_35[:, :76] = 10
    im_35[:, -76:] = 10
    for y in range(28, 700, 78):
        im_35[y : y + 34, 18:56] = 235
        im_35[y : y + 34, -56:-18] = 235
    res_35 = analyze_edge_borders(im_35)
    assert res_35 is not None and "film_sprocket_strip" in res_35.artifact_kinds
    assert res_35.metrics["edge_border_sprockets"] == 1.0

    # Unilateral left-only analog film strip with warm amber ticks
    im_s8 = base.copy()
    im_s8[:, :64] = 12
    for y in range(36, 680, 110):
        im_s8[y : y + 42, 16:46] = [220, 160, 70]
    res_s8 = analyze_edge_borders(im_s8)
    assert res_s8 is not None and "film_sprocket_strip" in res_s8.artifact_kinds

    # Horizontal top + bottom sprocket strips
    im_h = base.copy()
    im_h[:56, :] = 8
    im_h[-56:, :] = 8
    for x in range(30, 1250, 90):
        im_h[12:40, x : x + 40] = 230
        im_h[-40:-12, x : x + 40] = 230
    res_h = analyze_edge_borders(im_h)
    assert res_h is not None and "film_sprocket_strip" in res_h.artifact_kinds


def test_detects_high_saturation_chromatic_edge_bars() -> None:
    base = _make_natural_scene(seed=61)

    # Bilateral magenta bars (classified cleanly as chromatic, not duplicate pillarbox)
    im_mag = base.copy()
    im_mag[:, :18] = [245, 15, 220]
    im_mag[:, -18:] = [245, 15, 220]
    res_mag = analyze_edge_borders(im_mag)
    assert res_mag is not None and res_mag.artifact_kinds == ("chromatic_edge_bar",)
    assert res_mag.metrics["edge_border_chromatic_bars"] == 1.0

    # Single-side cyan bar at bottom
    im_cyan = base.copy()
    im_cyan[-24:, :] = [10, 240, 245]
    res_cyan = analyze_edge_borders(im_cyan)
    assert res_cyan is not None and "chromatic_edge_bar" in res_cyan.artifact_kinds

    # Vivid red edge bar directly over bright blue sky
    im_red = base.copy()
    im_red[:20, :] = [245, 15, 20]
    res_red = analyze_edge_borders(im_red)
    assert res_red is not None and "chromatic_edge_bar" in res_red.artifact_kinds

    # Narrow multi-hue RGB prism strip at top
    im_prism = base.copy()
    im_prism[0:6, :] = [245, 10, 20]
    im_prism[6:12, :] = [20, 240, 30]
    im_prism[12:18, :] = [15, 30, 245]
    res_prism = analyze_edge_borders(im_prism)
    assert res_prism is not None and "chromatic_edge_bar" in res_prism.artifact_kinds


# ---------------------------------------------------------------------------
# 3. Negative boundary tests (zero false positives)
# ---------------------------------------------------------------------------


def test_negative_chiaroscuro_silhouette_and_smooth_optical_vignettes() -> None:
    rng = np.random.default_rng(71)
    h, w = 720, 1280
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Low-key chiaroscuro night scene
    glow = np.exp(-((((xx / w) - 0.5) / 0.30) ** 2 + (((yy / h) - 0.5) / 0.33) ** 2) * 1.4)
    chiaro = np.zeros((h, w, 3), dtype=np.float32)
    chiaro[..., 0] = 10.0 + 165.0 * glow + 6.0 * np.sin(xx / 40.0)
    chiaro[..., 1] = 8.0 + 115.0 * glow + 4.0 * np.cos(yy / 35.0)
    chiaro[..., 2] = 12.0 + 60.0 * glow
    chiaro += rng.normal(0.0, 4.5, chiaro.shape)
    res_chiaro = analyze_edge_borders(np.clip(chiaro, 0, 255).astype(np.uint8))
    assert res_chiaro is not None and not res_chiaro.has_artifact

    # Backlit silhouette with dark curved foreground framing
    sil = np.zeros((h, w, 3), dtype=np.float32)
    back = np.exp(-((((xx / w) - 0.5) / 0.38) ** 2 + (((yy / h) - 0.42) / 0.36) ** 2))
    sil[..., 0] = 12.0 + 230.0 * back
    sil[..., 1] = 10.0 + 160.0 * back
    sil[..., 2] = 18.0 + 90.0 * back
    head = ((xx - 640.0) ** 2 + (yy - 270.0) ** 2) < 95.0**2
    body = (np.abs(xx - 640.0) < (140.0 + 0.35 * np.maximum(0.0, yy - 350.0))) & (yy >= 340.0)
    curved_edge = xx < (90.0 + 45.0 * np.sin(yy / 75.0))
    sil[head | body | curved_edge] = 8.0
    sil += rng.normal(0.0, 3.5, sil.shape)
    res_sil = analyze_edge_borders(np.clip(sil, 0, 255).astype(np.uint8))
    assert res_sil is not None and not res_sil.has_artifact

    # Smooth radial optical lens vignettes (moderate, strong quadratic, aggressive cubic)
    base = _make_natural_scene(seed=72)
    for strength, power in ((0.70, 2.0), (0.94, 2.0), (0.96, 3.0), (0.96, 4.0)):
        vig = _apply_radial_vignette(base, strength=strength, power=power)
        res_vig = analyze_edge_borders(vig)
        assert res_vig is not None and not res_vig.has_artifact, (
            f"false positive on smooth vignette strength={strength}, "
            f"power={power}: {res_vig.detail}"
        )


def test_negative_colorful_scenes_studio_backdrops_and_natural_edges() -> None:
    rng = np.random.default_rng(81)
    h, w = 720, 1280
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = _make_natural_scene(seed=82)

    # Full-bleed natural outdoor scene
    res_base = analyze_edge_borders(base)
    assert res_base is not None and not res_base.has_artifact

    # Solid-backdrop studio shots (black, white, mid-gray, white/black studio sweeps + subject)
    subj = ((xx - 640.0) / 180.0) ** 2 + ((yy - 400.0) / 260.0) ** 2 < 1.0
    studio_white = np.full((h, w, 3), 220, dtype=np.uint8)
    studio_white[subj] = [90, 60, 50]
    studio_black = np.full((h, w, 3), 6, dtype=np.uint8)
    studio_black[subj] = [180, 140, 120]
    for label, im in (
        ("solid_black", np.full((h, w, 3), 5, dtype=np.uint8)),
        ("solid_white", np.full((h, w, 3), 248, dtype=np.uint8)),
        ("solid_gray", np.full((h, w, 3), 128, dtype=np.uint8)),
        ("studio_white_sweep", studio_white),
        ("studio_black_portrait", studio_black),
    ):
        res = analyze_edge_borders(im)
        assert res is not None and not res.has_artifact, f"{label}: {res.detail}"

    # Stage neon lighting washes & smooth neon edge gradient
    stage = base.astype(np.float32) * 0.45
    left_wash = np.exp(-((xx / 180.0) ** 2))
    right_wash = np.exp(-(((w - xx) / 160.0) ** 2))
    stage[..., 0] += 220.0 * left_wash + 30.0 * right_wash
    stage[..., 1] += 20.0 * left_wash + 210.0 * right_wash
    stage[..., 2] += 200.0 * left_wash + 230.0 * right_wash
    assert not analyze_edge_borders(np.clip(stage, 0, 255).astype(np.uint8)).has_artifact  # type: ignore[union-attr]

    grad_l = base.astype(np.float32)
    alpha = np.clip(1.0 - xx / 95.0, 0.0, 1.0)[..., None]
    grad_l = grad_l * (1.0 - alpha) + np.array([245.0, 20.0, 220.0]) * alpha
    assert not analyze_edge_borders(np.clip(grad_l, 0, 255).astype(np.uint8)).has_artifact  # type: ignore[union-attr]

    # Vivid natural blue sky + green grass
    vivid = np.zeros((h, w, 3), dtype=np.float32)
    vivid[:250, :] = [15, 130, 245]
    vivid[250:540, :] = [140, 120, 110]
    vivid[540:, :] = [20, 200, 40]
    vivid += rng.normal(0.0, 6.0, vivid.shape)
    assert not analyze_edge_borders(np.clip(vivid, 0, 255).astype(np.uint8)).has_artifact  # type: ignore[union-attr]

    # Natural dark shadow at one edge & theater draped curtains
    shadow_l = base.astype(np.float32) * np.clip((xx - 110.0) / 80.0, 0.12, 1.0)[..., None]
    assert not analyze_edge_borders(np.clip(shadow_l, 0, 255).astype(np.uint8)).has_artifact  # type: ignore[union-attr]

    theater = base.astype(np.float32)
    fold = 18.0 + 12.0 * np.sin(xx / 10.0)
    curtain_rgb = np.stack([fold * 1.4, fold * 0.4, fold * 0.5], axis=-1)
    theater[xx < (140.0 + 25.0 * np.sin(yy / 55.0))] = curtain_rgb[
        xx < (140.0 + 25.0 * np.sin(yy / 55.0))
    ]
    theater[xx > (1140.0 + 25.0 * np.cos(yy / 60.0))] = curtain_rgb[
        xx > (1140.0 + 25.0 * np.cos(yy / 60.0))
    ]
    assert not analyze_edge_borders(np.clip(theater, 0, 255).astype(np.uint8)).has_artifact  # type: ignore[union-attr]

    # Repeating architectural windows extending inward (must NOT trigger film sprockets)
    bldg = base.copy()
    bldg[:, :240] = 18
    for y in range(30, 690, 75):
        for x in range(20, 210, 48):
            bldg[y : y + 32, x : x + 26] = 230
    assert not analyze_edge_borders(bldg).has_artifact  # type: ignore[union-attr]

    # Tiny or non-finite image skips gracefully
    tiny_res = edge_border_check(np.zeros((24, 24, 3), dtype=np.uint8), hard=True)
    assert tiny_res.status is CheckStatus.SKIPPED
    nan_arr = np.full((128, 128, 3), np.nan, dtype=np.float32)
    assert edge_border_check(nan_arr, hard=True).status is CheckStatus.SKIPPED


# ---------------------------------------------------------------------------
# 4. Exemptions & ImageQC.evaluate integration tests
# ---------------------------------------------------------------------------


def test_image_qc_exemptions_for_letterbox_aspect_framing_device_and_disable(
    tmp_path: Path,
) -> None:
    base = _make_natural_scene(seed=91)
    lb_img = base.copy()
    lb_img[:92, :] = 3
    lb_img[-92:, :] = 3
    still_path = _save_png(tmp_path / "letterboxed.png", lb_img)
    manifest, shot = _make_manifest_and_shot(shot_type=ShotType.BROLL)

    # 1. Explicit video.letterbox_aspect != "none" skips edge_border cleanly
    for aspect in ("21:9", "2.39:1"):
        iqc_lb = ImageQC(
            QCConfig(image=ImageQCConfig(edge_border_hard=True)),
            VideoConfig(width=1280, height=720, letterbox_aspect=aspect),
            face_analyzer=None,
            vision=None,
        )
        rep = iqc_lb.evaluate(still_path, shot, manifest, reference=None)
        eb = next(c for c in rep.checks if c.name == "edge_border")
        assert eb.status is CheckStatus.SKIPPED
        assert aspect in eb.detail
        assert rep.passed is True

    # 2. Intentional ShotSpec.framing_device=True skips edge_border even on rounded corner mask
    rounded_path = _save_png(tmp_path / "rounded.png", _apply_rounded_mask(base, radius=90, blur=1))
    manifest_fd, shot_fd = _make_manifest_and_shot(shot_type=ShotType.BROLL, framing_device=True)
    iqc_fd = ImageQC(
        QCConfig(image=ImageQCConfig(edge_border_hard=True)),
        VideoConfig(width=1280, height=720),
        face_analyzer=None,
        vision=None,
    )
    rep_fd = iqc_fd.evaluate(rounded_path, shot_fd, manifest_fd, reference=None)
    eb_fd = next(c for c in rep_fd.checks if c.name == "edge_border")
    assert eb_fd.status is CheckStatus.SKIPPED
    assert "framing-device" in eb_fd.detail
    assert rep_fd.passed is True

    # 3. edge_border_check=False omits the check altogether
    iqc_off = ImageQC(
        QCConfig(image=ImageQCConfig(edge_border_check=False, edge_border_hard=True)),
        VideoConfig(width=1280, height=720),
        face_analyzer=None,
        vision=None,
    )
    rep_off = iqc_off.evaluate(still_path, shot, manifest, reference=None)
    assert all(c.name != "edge_border" for c in rep_off.checks)
    assert rep_off.passed is True


def test_image_qc_advisory_vs_hard_gate_and_vision_fast_fail(tmp_path: Path) -> None:
    base = _make_natural_scene(seed=95)
    bordered = base.copy()
    bordered[:, :160] = 3
    bordered[:, -160:] = 3
    bordered_path = _save_png(tmp_path / "pillarbox.png", bordered)
    clean_path = _save_png(tmp_path / "clean.png", base)

    manifest, shot = _make_manifest_and_shot(shot_type=ShotType.PERFORMANCE)
    faces = _StubFaces([Face(height_fraction=0.30, embedding=None)])

    # Advisory default (edge_border_hard=False): reports failure but passes still & runs Vision QC.
    llm_adv = _CountingVisionLLM()
    iqc_adv = ImageQC(
        QCConfig(image=ImageQCConfig(edge_border_check=True, edge_border_hard=False)),
        VideoConfig(width=1280, height=720),
        face_analyzer=faces,
        vision=VisionJudge(llm_adv),  # type: ignore[arg-type]
    )
    rep_adv = iqc_adv.evaluate(bordered_path, shot, manifest, reference=None)
    eb_adv = next(c for c in rep_adv.checks if c.name == "edge_border")
    assert eb_adv.status is CheckStatus.FAILED
    assert eb_adv.hard is False and eb_adv.weight == 0.0
    assert eb_adv.repair_scope == "localized_inpaint"
    assert eb_adv.fix_hint == EDGE_BORDER_REPAIR_INSTRUCTION
    assert rep_adv.passed is True
    assert llm_adv.calls == 1

    # Hard mode (edge_border_hard=True): rejects bordered still and fast-fails before VLM spend.
    llm_hard = _CountingVisionLLM()
    iqc_hard = ImageQC(
        QCConfig(
            skip_vision_on_hard_fail=True,
            image=ImageQCConfig(edge_border_check=True, edge_border_hard=True),
        ),
        VideoConfig(width=1280, height=720),
        face_analyzer=faces,
        vision=VisionJudge(llm_hard),  # type: ignore[arg-type]
    )
    rep_hard = iqc_hard.evaluate(bordered_path, shot, manifest, reference=None)
    eb_hard = next(c for c in rep_hard.checks if c.name == "edge_border")
    assert eb_hard.status is CheckStatus.FAILED and eb_hard.hard is True
    assert rep_hard.passed is False
    assert llm_hard.calls == 0
    assert any(c.name == "vision_fast_failed" for c in rep_hard.checks)

    # Clean full-bleed still passes hard mode cleanly and invokes Vision QC.
    rep_clean = iqc_hard.evaluate(clean_path, shot, manifest, reference=None)
    eb_clean = next(c for c in rep_clean.checks if c.name == "edge_border")
    assert eb_clean.status is CheckStatus.PASSED
    assert rep_clean.passed is True
    assert llm_hard.calls == 1


# ---------------------------------------------------------------------------
# 5. Repair-first retry routing & composed runner prompt tests
# ---------------------------------------------------------------------------


def _border_fail_check(
    *, hard: bool = True, fix_hint: str | None = EDGE_BORDER_REPAIR_INSTRUCTION
) -> CheckResult:
    return CheckResult(
        name="edge_border",
        status=CheckStatus.FAILED,
        hard=hard,
        weight=0.0,
        score=0.25,
        detail="unintended rounded dark corner film-frame mask (4/4 corners, ~11% corner radius)",
        fix_hint=fix_hint,
        repair_scope="localized_inpaint",
    )


def test_retry_routes_border_only_failure_to_repair_still_with_edge_extension_guidance() -> None:
    assert "edge_border" in _REPAIRABLE_STILL_CHECKS
    _, shot = _make_manifest_and_shot(shot_type=ShotType.PERFORMANCE)
    qc = QCReport(
        passed=False,
        score=0.65,
        checks=[
            CheckResult(name="dimensions", status=CheckStatus.PASSED, hard=True),
            CheckResult(name="sharpness", status=CheckStatus.PASSED, score=0.95),
            _border_fail_check(hard=True),
        ],
    )
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path="assets/stills/s001_a01.png",
            qc=qc,
        )
    )

    assert is_edge_border_only_failure(qc) is True
    assert edge_border_repair_instruction(qc) == EDGE_BORDER_REPAIR_INSTRUCTION

    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=7, llm=None)
    assert policy.can_repair_still(shot.still) is True
    plan = policy.prepare(shot, AssetKind.STILL, can_repair=True)
    assert plan.strategy is RetryStrategy.REPAIR_STILL
    assert plan.repair_instruction == EDGE_BORDER_REPAIR_INSTRUCTION

    # Fallback instruction still populated even if check omitted fix_hint.
    qc_no_hint = QCReport(passed=False, score=0.65, checks=[_border_fail_check(fix_hint=None)])
    assert edge_border_repair_instruction(qc_no_hint) == EDGE_BORDER_REPAIR_INSTRUCTION

    # Verify instruction survives runner's _filter_repair_directives cleanly (no clipped clauses).
    filtered = _filter_repair_directives([EDGE_BORDER_REPAIR_INSTRUCTION], compiled=None)
    assert filtered == [EDGE_BORDER_REPAIR_INSTRUCTION]

    # Consecutive second REPAIR_STILL after a failed border repair falls back to regeneration.
    shot.still.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.REPAIR_STILL,
            seed=2,
            prompt="p2",
            path="assets/stills/s001_a02.png",
            qc=qc,
        )
    )
    assert policy.can_repair_still(shot.still) is False
    plan3 = policy.prepare(shot, AssetKind.STILL, can_repair=True)
    assert plan3.strategy is not RetryStrategy.REPAIR_STILL

    # Opt-out: in_place_repair=False does not route autonomously to REPAIR_STILL.
    shot_opt_out = shot.model_copy(deep=True)
    shot_opt_out.still.attempts = shot.still.attempts[:1]
    policy_off = RetryPolicy(RetryConfig(in_place_repair=False), project_seed=7, llm=None)
    assert policy_off.can_repair_still(shot_opt_out.still) is False


def test_retry_rerolls_when_border_fails_alongside_structural_or_face_defects() -> None:
    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=11, llm=None)
    structural_cases = [
        CheckResult(
            name="vision_spec",
            status=CheckStatus.FAILED,
            hard=True,
            score=0.35,
            detail="Camera is eye-level instead of overhead.",
            fix_hint="Shoot from directly overhead.",
            repair_scope="structural_regenerate",
            defect_tags=[DefectTag.CAMERA_ANGLE],
        ),
        CheckResult(
            name="face_present",
            status=CheckStatus.FAILED,
            hard=True,
            detail="no face detected",
            fix_hint="Show the performer facing the camera.",
        ),
        CheckResult(
            name="face_framing",
            status=CheckStatus.FAILED,
            hard=True,
            score=0.2,
            detail="face too small",
            fix_hint="Frame tighter on the performer.",
        ),
    ]
    for structural_check in structural_cases:
        _, shot = _make_manifest_and_shot(shot_type=ShotType.LIPSYNC)
        qc = QCReport(
            passed=False,
            score=0.30,
            checks=[_border_fail_check(hard=True), structural_check],
        )
        shot.still.attempts.append(
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                path="assets/stills/s001_a01.png",
                qc=qc,
            )
        )
        assert is_edge_border_only_failure(qc) is False
        assert edge_border_repair_instruction(qc) is None
        assert policy.can_repair_still(shot.still) is False
        plan = policy.prepare(shot, AssetKind.STILL, can_repair=True)
        assert plan.strategy is not RetryStrategy.REPAIR_STILL


def test_retry_allows_repair_when_border_pairs_with_localized_artifact_only() -> None:
    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=13, llm=None)
    _, shot = _make_manifest_and_shot(shot_type=ShotType.PERFORMANCE)
    qc = QCReport(
        passed=False,
        score=0.55,
        checks=[
            _border_fail_check(hard=True),
            CheckResult(
                name="vision_artifacts",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.45,
                detail="Smudged sleeve cuff.",
                fix_hint="Render a clean stitched sleeve cuff.",
                repair_scope="localized_inpaint",
            ),
        ],
    )
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path="assets/stills/s001_a01.png",
            qc=qc,
        )
    )
    assert is_edge_border_only_failure(qc) is False
    assert policy.can_repair_still(shot.still) is True
    plan = policy.prepare(shot, AssetKind.STILL, can_repair=True)
    assert plan.strategy is RetryStrategy.REPAIR_STILL
    # Combined repair lets runner merge both fix_hints instead of dropping the localized hint.
    assert plan.repair_instruction is None


def test_runner_resolve_and_prepare_composed_repair_prompt_for_border_only_failure(
    project: Any,
) -> None:
    """Composed runner path injects full-bleed edge edit while keeping auto anti-regression."""
    manifest, shot = _make_manifest_and_shot(shot_type=ShotType.BROLL)
    still_rel = "assets/stills/s001_a01.png"
    still_abs = project.path(still_rel)
    still_abs.parent.mkdir(parents=True, exist_ok=True)
    _save_png(still_abs, _make_natural_scene(640, 360, seed=5))

    qc = QCReport(passed=False, score=0.65, checks=[_border_fail_check(hard=True)])
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="initial",
            path=still_rel,
            qc=qc,
        )
    )

    cfg: ProjectConfig = project.config
    cfg.retry.in_place_repair = True
    policy = RetryPolicy(cfg.retry, cfg.seed, llm=None)
    plan = policy.prepare(shot, AssetKind.STILL, can_repair=True)
    assert plan.strategy is RetryStrategy.REPAIR_STILL
    assert plan.repair_instruction == EDGE_BORDER_REPAIR_INSTRUCTION

    prev_attempt, repair_instr, has_explicit = ShotRunner._resolve_prev_attempt(
        shot, AssetKind.STILL, plan
    )
    assert prev_attempt is shot.still.attempts[0]
    assert repair_instr == EDGE_BORDER_REPAIR_INSTRUCTION
    assert has_explicit is False  # preserves strict autonomous anti-regression guard

    templates = {
        name: WorkflowTemplate.load(name, project.path(cfg.comfy.workflows_dir) / fname)
        for name, fname in cfg.comfy.workflows.items()
    }
    runner = ShotRunner(
        project,
        manifest,
        comfy=None,  # type: ignore[arg-type]
        gates=None,  # type: ignore[arg-type]
        policy=policy,
        templates=templates,
        budget=RunBudget(10),
    )
    prepared = runner._prepare_attempt_render(
        shot,
        AssetKind.STILL,
        plan,
        previous_attempt=prev_attempt,
        repair_instruction=repair_instr,
        has_explicit_instruction=has_explicit,
    )
    assert prepared.has_explicit_instruction is False
    assert prepared.repair_source == still_abs
    assert "full-bleed edge-to-edge frame" in prepared.attempt.prompt
    assert "Apply ONLY this edit:" in prepared.attempt.prompt
