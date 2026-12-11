# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for M5/M7 ergonomics, turnaround QC, dual plates, letterbox, markup, and MCP bootstrap."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from mvdirector import api, assemble, cli, media
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.errors import ConfigError, MVDError
from mvdirector.generation import plates, reference
from mvdirector.generation.runner import load_templates
from mvdirector.mcp.server import BOOTSTRAP_RESOURCE_URI, SKILL_RESOURCE_URI, MCPServer
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    Character,
    Framing,
    QCReport,
    RetryStrategy,
    SetDesign,
    ShotType,
    WardrobeState,
)
from mvdirector.planning.planner import build_manifest
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.vision import VisionVerdict
from mvdirector.review import policy as review_policy
from tests.conftest import FakeComfy, needs_ffmpeg
from tests.test_api_stages import _LeaseRecorder
from tests.test_pipeline import ScriptedGate


def _make_sheet(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (2048, 896), (240, 240, 240))
    img.save(path)
    return path


def _make_solid_png(
    path: Path, color: tuple[int, int, int] = (120, 140, 160), size: tuple[int, int] = (128, 96)
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def _patch_passing_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        api,
        "build_quality_gates",
        lambda _cfg, _llm: QualityGates(
            image=ScriptedGate([True]),
            video=ScriptedGate([True]),
            face_analyzer=None,
        ),
    )


# ------------------------------------------------------------------ M5: turnaround QC & --force


class _StubTurnaroundJudge:
    def __init__(self, verdict: VisionVerdict) -> None:
        self.verdict = verdict
        self.disabled_reason: str | None = None
        self.calls: list[dict] = []

    def judge_turnaround_video(
        self, frames_by_angle, character, manifest, *, reference_image=None
    ) -> VisionVerdict:
        self.calls.append(
            {
                "angles": list(frames_by_angle),
                "character": character.name,
                "reference_image": reference_image,
            }
        )
        return self.verdict


def test_measure_turnaround_camera_stability_static_vs_moving() -> None:
    # Static gray outer border with moving bright subject in the center.
    static_frames = []
    for i in range(5):
        frame = np.full((100, 100, 3), 128, dtype=np.uint8)
        frame[30:70, 20 + i * 5 : 40 + i * 5] = (230, 50, 50)
        static_frames.append(frame)
    passed, diff = reference.measure_turnaround_camera_stability(static_frames)
    assert passed is True
    assert diff == pytest.approx(0.0)

    # Outer border changes dramatically (camera pan / scene cut).
    moving_frames = list(static_frames)
    shifted = np.full((100, 100, 3), 240, dtype=np.uint8)
    moving_frames[3] = shifted
    passed_bad, diff_bad = reference.measure_turnaround_camera_stability(moving_frames)
    assert passed_bad is False
    assert diff_bad > 50.0

    # Single frame is trivially stable; shape mismatch fails cleanly.
    assert reference.measure_turnaround_camera_stability([static_frames[0]]) == (True, 0.0)
    mismatch_ok, mismatch_diff = reference.measure_turnaround_camera_stability(
        [static_frames[0], np.zeros((64, 64, 3), dtype=np.uint8)]
    )
    assert mismatch_ok is False
    assert mismatch_diff == 255.0


def test_turnaround_qc_sidecar_and_prelock_guard(
    project, analysis, sample_mp4, tmp_path, monkeypatch
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.character = Character(
        name="Nova",
        appearance="Singer in silver jacket",
        wardrobe=[WardrobeState(id="base", description="Silver jacket")],
    )
    reference.lock_reference(project, manifest, _make_sheet(tmp_path / "sheet.png"))
    project.save_manifest(manifest)

    frames = [np.full((64, 64, 3), 120, dtype=np.uint8) for _ in range(10)]
    monkeypatch.setattr(media, "extract_frames", lambda _p, width=512, fps=None: frames)

    # Generate candidate with failing Vision QC -> writes .qc.json sidecar with passed=False.
    failing_judge = _StubTurnaroundJudge(
        VisionVerdict(
            spec_match=0.9,
            artifact_free=0.85,
            character_match=0.35,
            issues=["Hair length shifts in 180-degree view"],
            fix="Keep hair length identical across angles",
        )
    )
    fake = FakeComfy(mp4=sample_mp4)
    with ComfyClient(
        project.config.comfy, transport=fake.transport(), sleep=lambda _: None
    ) as comfy:
        templates = load_templates(project, ["i2v"])
        candidates = reference.generate_video_candidates(
            project,
            manifest,
            comfy,
            templates,
            state_id=None,
            count=1,
            vision_judge=failing_judge,  # type: ignore[arg-type]
        )

    cand = candidates[0]
    sidecar = reference.turnaround_qc_sidecar_path(cand)
    assert sidecar.name == f"{cand.name}.qc.json"
    assert sidecar.is_file()
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["passed"] is False
    assert payload["score"] == pytest.approx((0.9 + 0.85 + 0.35) / 3, abs=1e-4)
    assert 0.0 <= payload["score"] <= 1.0
    assert payload["camera_stable"] is True
    assert payload["angles_sampled"] == ["0°", "90°", "180°", "270°", "360°"]
    assert failing_judge.calls[0]["angles"] == ["0°", "90°", "180°", "270°", "360°"]
    assert any("Hair length" in issue for issue in payload["issues"])

    # Locking without force raises MVDError explaining the turnaround QC failure.
    with pytest.raises(MVDError, match="Turnaround QC failed.*Hair length.*--force"):
        reference.lock_reference_video(project, manifest, cand)

    # Locking with force=True succeeds AND copies the .qc.json sidecar alongside locked video.
    locked = reference.lock_reference_video(project, manifest, cand, force=True)
    assert locked == "assets/reference/base_video.mp4"
    locked_sidecar = reference.turnaround_qc_sidecar_path(project.path(locked))
    assert locked_sidecar.is_file()
    locked_payload = json.loads(locked_sidecar.read_text(encoding="utf-8"))
    assert locked_payload["score"] == payload["score"]
    assert locked_payload["passed"] is False

    # Vision-free and unstable-camera scoring stay normalized in [0.0, 1.0].
    no_vision_static = reference.evaluate_turnaround_candidate(
        cand, manifest.character, manifest, vision_judge=None
    )
    assert no_vision_static["passed"] is True
    assert no_vision_static["score"] == pytest.approx(1.0)

    moving_frames = [np.full((64, 64, 3), 20 + i * 25, dtype=np.uint8) for i in range(10)]
    monkeypatch.setattr(media, "extract_frames", lambda _p, width=512, fps=None: moving_frames)
    unstable_with_vision = reference.evaluate_turnaround_candidate(
        cand,
        manifest.character,
        manifest,
        _StubTurnaroundJudge(
            VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
        ),  # type: ignore[arg-type]
    )
    assert unstable_with_vision["camera_stable"] is False
    assert 0.0 <= unstable_with_vision["score"] < 0.5

    # Restore failing sidecar before CLI tests below.
    sidecar.write_text(json.dumps(payload), encoding="utf-8")

    runner = CliRunner()
    res_fail = runner.invoke(
        cli.app, ["reference", "lock-video", str(cand), "--project", str(project.root)]
    )
    assert res_fail.exit_code == 1
    assert "Turnaround QC failed" in res_fail.output

    res_force = runner.invoke(
        cli.app,
        ["reference", "lock-video", str(cand), "--project", str(project.root), "--force"],
    )
    assert res_force.exit_code == 0, res_force.output
    assert "Locked reference video:" in res_force.output

    # Symlinked .qc.json sidecar is rejected unconditionally (both force=False and force=True).
    target_secret = tmp_path / "secret.json"
    target_secret.write_text(json.dumps({"passed": True, "score": 0.99}), encoding="utf-8")
    sym_video = tmp_path / "sym_cand.mp4"
    sym_video.write_bytes(sample_mp4)
    sym_sidecar = reference.turnaround_qc_sidecar_path(sym_video)
    sym_sidecar.symlink_to(target_secret)
    with pytest.raises(MVDError, match="symlink"):
        reference.lock_reference_video(project, manifest, sym_video)
    with pytest.raises(MVDError, match="symlink"):
        reference.lock_reference_video(project, manifest, sym_video, force=True)

    # Oversized (>256 KiB) .qc.json sidecar is rejected without force and skipped with force=True.
    big_video = tmp_path / "big_cand.mp4"
    big_video.write_bytes(sample_mp4)
    big_sidecar = reference.turnaround_qc_sidecar_path(big_video)
    big_sidecar.write_text("{" + " " * (260 * 1024) + "}", encoding="utf-8")
    with pytest.raises(MVDError, match="byte limit"):
        reference.lock_reference_video(project, manifest, big_video)
    reference.lock_reference_video(project, manifest, big_video, force=True)
    # Stale sidecar from earlier lock is cleared rather than copied from the oversized file.
    assert not locked_sidecar.exists()


# ------------------------------------------------------------------ M5: --canary & M3 optional wfs


def test_select_canary_shot_priority_and_conflicts(project, analysis) -> None:
    project.config.video.max_clip_seconds = 4.0
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    # Give every shot distinct types/framings to test priority tiers cleanly.
    assert len(manifest.shots) >= 4
    s0, s1, s2, s3 = manifest.shots[:4]
    s0.type, s0.framing = ShotType.BROLL, Framing.WIDE
    s1.type, s1.framing = ShotType.LIPSYNC, Framing.WIDE
    s2.type, s2.framing = ShotType.LIPSYNC, Framing.CLOSE_UP
    s3.type, s3.framing = ShotType.LIPSYNC, Framing.MEDIUM_CLOSE

    def _approve_still(shot) -> None:
        shot.still = AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path=f"assets/stills/{shot.id}_01.png",
                    qc=QCReport(passed=True, score=0.9),
                )
            ],
        )

    # Without any approved stills yet, prefers first LIPSYNC close-up over b-roll/wide.
    assert api.select_canary_shot(manifest) == s2.id

    # Approve wide LIPSYNC still only -> selects wide LIPSYNC (has approved still).
    _approve_still(s1)
    assert api.select_canary_shot(manifest) == s1.id

    # Approve close-up LIPSYNC still -> close-up LIPSYNC wins over wide LIPSYNC.
    _approve_still(s2)
    assert api.select_canary_shot(manifest) == s2.id

    # Conflicting --canary + --shot fails cleanly.
    project.save_manifest(manifest)
    with pytest.raises(ConfigError, match="Cannot combine --canary"):
        api.generate(project.root, [AssetKind.VIDEO], shots=[s0.id], canary=True)

    res = CliRunner().invoke(
        cli.app,
        ["videos", "--project", str(project.root), "--canary", "--shot", s0.id],
    )
    assert res.exit_code == 1
    assert "Cannot combine --canary" in res.output


def test_api_generate_loads_optional_m3_workflows_when_present(
    project, analysis, sample_png, sample_mp4, monkeypatch
) -> None:
    project.config.llm.enabled = False
    project.config.skin_fix.enabled = True
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = manifest.shots[0]
    shot.type = ShotType.BROLL
    project.save_manifest(manifest)

    # Add optional workflows backed by valid bindings files.
    wf_dir = project.root / project.config.comfy.workflows_dir
    for opt_name, src_name in (
        ("skin_fix", "t2i.bindings.json"),
        ("hero_video", "i2v.bindings.json"),
        ("broll_video", "i2v.bindings.json"),
        ("draft_video", "i2v.bindings.json"),
    ):
        (wf_dir / f"{opt_name}.bindings.json").write_text(
            (wf_dir / src_name).read_text(encoding="utf-8"), encoding="utf-8"
        )
        project.config.comfy.workflows[opt_name] = f"{opt_name}.bindings.json"

    loaded_names: list[list[str]] = []
    real_load = api.load_templates

    def _spy_load(proj, names):
        loaded_names.append(list(names))
        return real_load(proj, names)

    monkeypatch.setattr(api, "load_templates", _spy_load)
    _patch_passing_gates(monkeypatch)
    provider = _LeaseRecorder(FakeComfy(png=sample_png, mp4=sample_mp4))
    api.generate(
        project,
        [AssetKind.STILL, AssetKind.VIDEO],
        shots=[shot.id],
        skip_preflight=True,
        comfy_provider=provider,
    )
    assert loaded_names
    assert "skin_fix" in loaded_names[0]
    assert {"hero_video", "broll_video", "draft_video"} <= set(loaded_names[0])


# ------------------------------------------------------------------ M5: reject --remember


def test_sanitize_learned_rule_and_reject_remember(project, analysis) -> None:
    assert review_policy.sanitize_learned_rule("   \n\t  ") is None
    assert review_policy.sanitize_learned_rule("Keep\x07\n  hands\tsteady!") == "Keep hands steady!"
    long_text = "x" * 300
    sanitized = review_policy.sanitize_learned_rule(long_text)
    assert sanitized is not None and len(sanitized) == 200

    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot_id = manifest.shots[0].id

    # remember=False does not mutate learned_rules.
    review_policy.reject(
        manifest, shot_id, "Avoid harsh rim light", AssetKind.VIDEO, project.config
    )
    assert manifest.visual_bible.learned_rules == []

    # remember=True appends and deduplicates case-insensitively.
    review_policy.reject(
        manifest, shot_id, "  Keep\ncollar closed  ", AssetKind.VIDEO, project.config, remember=True
    )
    review_policy.reject(
        manifest, shot_id, "keep collar closed", AssetKind.VIDEO, project.config, remember=True
    )
    assert manifest.visual_bible.learned_rules == ["Keep collar closed"]

    # Cap at 20 distinct rules.
    for idx in range(25):
        review_policy.reject(
            manifest,
            shot_id,
            f"Unique production rule number {idx}",
            AssetKind.VIDEO,
            project.config,
            remember=True,
        )
    assert len(manifest.visual_bible.learned_rules) == 20

    # CLI wiring: mvd reject --remember persists to manifest.
    fresh_manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    project.save_manifest(fresh_manifest)
    res = CliRunner().invoke(
        cli.app,
        [
            "reject",
            fresh_manifest.shots[0].id,
            "--note",
            "Keep matte skin texture",
            "--remember",
            "--project",
            str(project.root),
        ],
    )
    assert res.exit_code == 0, res.output
    reloaded = project.load_manifest()
    assert reloaded.visual_bible.learned_rules == ["Keep matte skin texture"]


# ------------------------------------------------------------------ M5: letterbox_filter & assemble


def test_letterbox_filter_math_and_validation() -> None:
    assert assemble.letterbox_filter(1920, 1080, "none") is None
    assert assemble.letterbox_filter(1920, 1080, "") is None
    assert assemble.letterbox_filter(2560, 1080, "21:9") is None

    f_21_9 = assemble.letterbox_filter(1920, 1080, "21:9")
    assert f_21_9 == (
        "drawbox=x=0:y=0:w=iw:h=129:color=black:t=fill,"
        "drawbox=x=0:y=ih-129:w=iw:h=129:color=black:t=fill"
    )
    f_239 = assemble.letterbox_filter(1920, 1080, "2.39:1")
    assert f_239 == (
        "drawbox=x=0:y=0:w=iw:h=138:color=black:t=fill,"
        "drawbox=x=0:y=ih-138:w=iw:h=138:color=black:t=fill"
    )

    with pytest.raises(ConfigError, match="Unsupported letterbox_aspect"):
        assemble.letterbox_filter(1920, 1080, "4:3")


def test_assemble_applies_letterbox_preserving_16_9_dimensions(project, analysis, tmp_path) -> None:
    project.config.video.width = 320
    project.config.video.height = 180
    project.config.video.letterbox_aspect = "2.39:1"
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.shots = manifest.shots[:1]
    manifest.shots[0].start = 0.0
    manifest.shots[0].end = 0.5
    still_path = _make_solid_png(
        project.asset_path(manifest.shots[0], AssetKind.STILL, 1),
        color=(220, 220, 220),
        size=(320, 180),
    )
    manifest.shots[0].still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="bright",
                path=project.rel(still_path),
                qc=QCReport(passed=True, score=0.95),
            )
        ],
    )

    cmd = assemble.clip_command(
        assemble.ClipPlan("s001", 12, still_path, False, 0.0),
        tmp_path / "c.mp4",
        320,
        180,
        24,
        letterbox_aspect="2.39:1",
    )
    vf_arg = cmd[cmd.index("-vf") + 1]
    assert "drawbox=x=0:y=0:w=iw:h=23:color=black:t=fill" in vf_arg

    out = assemble.assemble(project, manifest, tmp_path / "letterboxed.mp4", force=True)
    info = media.probe(out)
    assert info.width == 320 and info.height == 180

    frame_png = tmp_path / "check_frame.png"
    media.extract_frame_at_index(out, 0, frame_png)
    arr = np.asarray(Image.open(frame_png).convert("RGB"))
    # Top and bottom matte bars must be pure black; center remains bright gray.
    assert arr[:15, :, :].mean() < 5.0
    assert arr[-15:, :, :].mean() < 5.0
    assert arr[90, 160, :].mean() > 180.0


# ------------------------------------------------------------------ M3 + M5: plates_image & --dual


def test_plates_prefers_plates_image_and_dual_plates_sets_spot_path(
    project, analysis, sample_png, tmp_path
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.visual_bible.settings = [
        SetDesign(name="Velvet Lounge", description="dimly lit jazz lounge with brick walls")
    ]
    project.save_manifest(manifest)

    # Configure a dedicated plates_image workflow and verify generate_candidates prefers it.
    wf_dir = project.root / project.config.comfy.workflows_dir
    (wf_dir / "plates_image.bindings.json").write_text(
        (wf_dir / "t2i.bindings.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    project.config.comfy.workflows["plates_image"] = "plates_image.bindings.json"
    plates_tpl = WorkflowTemplate.load(
        "plates_image", wf_dir / "plates_image.bindings.json", root=project.root
    )
    t2i_tpl = WorkflowTemplate.load("t2i", wf_dir / "t2i.bindings.json", root=project.root)
    still_tpl = WorkflowTemplate.load("still", wf_dir / "still.bindings.json", root=project.root)

    used_templates: list[str] = []
    real_render = plates.render_candidate_batch

    def _spy_render(**kwargs):
        used_templates.append(kwargs["template"].name)
        return real_render(**kwargs)

    fake = FakeComfy(png=sample_png)
    with ComfyClient(
        project.config.comfy, transport=fake.transport(), sleep=lambda _: None
    ) as comfy:
        orig = plates.render_candidate_batch
        plates.render_candidate_batch = _spy_render  # type: ignore[assignment]
        try:
            plates.generate_candidates(
                project,
                manifest,
                comfy,
                {"plates_image": plates_tpl, "t2i": t2i_tpl, "still": still_tpl},
                "Velvet Lounge",
                count=1,
            )
            assert used_templates == ["plates_image"]

            used_templates.clear()
            dual = plates.generate_dual_plate_candidates(
                project,
                manifest,
                comfy,
                {"plates_image": plates_tpl, "t2i": t2i_tpl, "still": still_tpl},
                "Velvet Lounge",
                count=1,
                lock=True,
            )
        finally:
            plates.render_candidate_batch = orig  # type: ignore[assignment]

    assert used_templates == ["plates_image", "still"]
    res = dual["Velvet Lounge"]
    assert len(res.wide_candidates) == 1 and len(res.spot_candidates) == 1
    scene = manifest.visual_bible.find_set("Velvet Lounge")
    assert scene is not None
    assert scene.plate == "assets/plates/velvet_lounge.png"
    assert scene.spot_path == "assets/plates/velvet_lounge_spot.png"
    assert project.path(scene.spot_path).is_file()

    # CLI: mvd plates lock --spot stores spot_path, and --dual rejects --style-ref.
    wide_in = _make_solid_png(tmp_path / "wide_in.png", color=(40, 40, 40))
    spot_in = _make_solid_png(tmp_path / "spot_in.png", color=(90, 90, 90))
    runner = CliRunner()
    bad = runner.invoke(
        cli.app,
        [
            "plates",
            "generate",
            "--dual",
            "--style-ref",
            str(wide_in),
            "--project",
            str(project.root),
        ],
    )
    assert bad.exit_code == 1
    assert "--dual cannot be combined" in bad.output

    lock_res = runner.invoke(
        cli.app,
        [
            "plates",
            "lock",
            str(wide_in),
            "--spot",
            str(spot_in),
            "--set",
            "Velvet Lounge",
            "--project",
            str(project.root),
        ],
    )
    assert lock_res.exit_code == 0, lock_res.output
    reloaded = project.load_manifest()
    reloaded_scene = reloaded.visual_bible.find_set("Velvet Lounge")
    assert reloaded_scene is not None
    assert reloaded_scene.spot_path == "assets/plates/velvet_lounge_spot.png"


# ------------------------------------------------------------------ M7: markup/mask & repair-still


def test_render_markup_and_mask_outputs_and_validation(tmp_path: Path) -> None:
    pytest.importorskip("streamlit")
    from mvdirector.review import app as review_app

    still = _make_solid_png(tmp_path / "still.png", color=(80, 120, 160), size=(200, 100))
    out_dir = tmp_path / "repairs"
    mask_path, markup_path = review_app.render_markup_and_mask(
        still, cx=0.5, cy=0.5, radius=0.25, out_dir=out_dir, shot_id="s001"
    )
    assert mask_path == out_dir / "s001_mask.png"
    assert markup_path == out_dir / "s001_markup.png"
    assert mask_path.is_file() and markup_path.is_file()

    mask_img = Image.open(mask_path)
    assert mask_img.mode == "L"
    mask_arr = np.asarray(mask_img)
    assert mask_arr[50, 100] == 255  # circle center is white
    assert mask_arr[0, 0] == 0  # corner outside circle is black

    markup_img = Image.open(markup_path)
    assert markup_img.mode == "RGB"
    markup_arr = np.asarray(markup_img)
    # Center stays original color; circle circumference has red pixels.
    assert tuple(int(c) for c in markup_arr[50, 100]) == (80, 120, 160)
    red_pixels = (markup_arr[:, :, 0] > 220) & (markup_arr[:, :, 1] < 80)
    assert int(red_pixels.sum()) > 20

    with pytest.raises(ConfigError, match="Invalid shot id"):
        review_app.render_markup_and_mask(
            still, cx=0.5, cy=0.5, radius=0.2, out_dir=out_dir, shot_id="../escape"
        )
    with pytest.raises(ConfigError, match="must be in"):
        review_app.render_markup_and_mask(
            still, cx=0.5, cy=0.5, radius=0.0, out_dir=out_dir, shot_id="s001"
        )


def test_repair_still_stages_and_validates_mask_and_markup(
    project, analysis, sample_png, tmp_path, monkeypatch
) -> None:
    project.config.llm.enabled = False
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    reference.lock_reference(project, manifest, _make_sheet(tmp_path / "sheet.png"))
    still_file = project.asset_path(shot, AssetKind.STILL, 1)
    still_file.parent.mkdir(parents=True, exist_ok=True)
    still_file.write_bytes(sample_png)
    shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="initial",
                path=project.rel(still_file),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )
    project.save_manifest(manifest)

    ext_mask = _make_solid_png(tmp_path / "ext_mask.png", color=(255, 255, 255), size=(64, 64))
    ext_markup = _make_solid_png(tmp_path / "ext_markup.png", color=(255, 0, 0), size=(64, 64))

    # Reject non-image files, traversal, and mask/markup on recreate.
    bad_file = tmp_path / "not_an_image.txt"
    bad_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ConfigError, match="could not be opened"):
        api.repair_still(project.root, shot.id, mask=bad_file)
    with pytest.raises(ConfigError, match="path traversal"):
        api.repair_still(project.root, shot.id, mask=Path("../outside.png"))
    with pytest.raises(ConfigError, match="only supported with strategy='repair'"):
        api.regenerate_still(project.root, shot.id, strategy="recreate", mask=ext_mask)

    _patch_passing_gates(monkeypatch)
    fake = FakeComfy(png=sample_png)
    provider = _LeaseRecorder(fake)
    res = api.repair_still(
        project.root,
        shot.id,
        instruction="fix hand",
        mask=ext_mask,
        markup=ext_markup,
        comfy_provider=provider,
    )
    updated_shot = res.manifest.shot(shot.id)
    repair_attempt = updated_shot.still.attempts[-1]
    assert repair_attempt.strategy is RetryStrategy.REPAIR_STILL
    assert repair_attempt.params["repair_mask"] == f"assets/repairs/{shot.id}_mask.png"
    assert repair_attempt.params["repair_markup"] == f"assets/repairs/{shot.id}_markup.png"
    assert project.path(f"assets/repairs/{shot.id}_mask.png").is_file()
    assert project.path(f"assets/repairs/{shot.id}_markup.png").is_file()
    # One-shot repair overrides are cleared after consumption by ShotRunner.
    assert "repair_mask" not in updated_shot.still.param_overrides
    assert "repair_markup" not in updated_shot.still.param_overrides

    # In-project mask path resolves directly without duplicating and omits markup.
    in_proj_mask = project.path(f"assets/repairs/{shot.id}_mask.png")
    res2 = api.repair_still(
        project.root,
        shot.id,
        instruction="fix hand again",
        mask=in_proj_mask,
        comfy_provider=provider,
    )
    repair_attempt2 = res2.manifest.shot(shot.id).still.attempts[-1]
    assert repair_attempt2.params["repair_mask"] == f"assets/repairs/{shot.id}_mask.png"
    assert "repair_markup" not in repair_attempt2.params


# ------------------------------------------------------------------ M7: MCP mvdirector://bootstrap


def test_mcp_bootstrap_resource_listed_and_readable(tmp_path: Path) -> None:
    server = MCPServer(allowed_roots=[tmp_path])

    res_list = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "resources/list"})
    assert res_list is not None
    uris = [item["uri"] for item in res_list["result"]["resources"]]
    assert uris == [SKILL_RESOURCE_URI, BOOTSTRAP_RESOURCE_URI]

    res_read = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "resources/read",
            "params": {"uri": BOOTSTRAP_RESOURCE_URI},
        }
    )
    assert res_read is not None
    content = res_read["result"]["contents"][0]
    assert content["uri"] == BOOTSTRAP_RESOURCE_URI
    assert content["mimeType"] == "text/markdown"
    text = content["text"]
    for needle in (
        "/system_stats",
        "/object_info",
        "slot_priority",
        "lead_first",
        "set_first",
        "job_timeout",
        "mvd validate",
        "--canary",
    ):
        assert needle in text

    # The JSON bindings example in BOOTSTRAP.md must validate against WorkflowBindings.
    import re

    from mvdirector.comfy.workflow import WorkflowBindings

    json_blocks = re.findall(r"```json\s*\n(.*?)\n\s*```", text, flags=re.DOTALL)
    assert json_blocks, "Expected a JSON bindings example in BOOTSTRAP.md"
    parsed_bindings = WorkflowBindings.model_validate_json(json_blocks[0])
    assert parsed_bindings.slot_priority == "lead_first"
    assert parsed_bindings.job_timeout == 900.0


def test_evaluate_turnaround_candidate_bounds_fps_on_long_videos(
    project, analysis, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.character = Character(name="Nova", appearance="Silver jacket")
    vid = tmp_path / "long_turnaround.mp4"
    vid.write_bytes(b"fake")

    seen_fps: list[float | None] = []
    frames = [np.full((32, 32, 3), 120, dtype=np.uint8) for _ in range(8)]

    def _fake_extract(_p: Path, width: int = 512, fps: float | None = None):
        del width
        seen_fps.append(fps)
        return frames

    monkeypatch.setattr(media, "extract_frames", _fake_extract)

    # Long video (> 5s) passes a bounded fps (~10 / duration).
    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(duration=60.0, width=512, height=512, fps=24.0, has_audio=False),
    )
    reference.evaluate_turnaround_candidate(vid, manifest.character, manifest, vision_judge=None)
    assert seen_fps[-1] is not None and 0.05 <= seen_fps[-1] <= 0.25

    # Short video (<= 5s) leaves fps=None.
    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(duration=4.0, width=512, height=512, fps=24.0, has_audio=False),
    )
    reference.evaluate_turnaround_candidate(vid, manifest.character, manifest, vision_judge=None)
    assert seen_fps[-1] is None


@needs_ffmpeg
def test_still_fallback_applies_smooth_motion_instead_of_frozen_frame(
    project, analysis, tmp_path: Path
) -> None:
    """Draft/force fallback to a still image renders smooth subtle zoom rather than a freeze."""
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = manifest.shots[0]
    shot.start = 0.0
    shot.end = 2.0
    still_path = project.asset_path(shot, AssetKind.STILL, 1)
    still_path.parent.mkdir(parents=True, exist_ok=True)
    # Textured gradient + crisp geometric pattern so subtle zoom is cleanly measurable.
    img = Image.new("RGB", (320, 180))
    for y in range(180):
        for x in range(320):
            img.putpixel((x, y), ((x * 3) % 255, (y * 5) % 255, ((x + y) * 2) % 255))
    img.save(still_path)
    shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="textured frame",
                path=project.rel(still_path),
                qc=QCReport(passed=True, score=0.95),
            )
        ],
    )
    manifest.shots = [shot]
    manifest.duration = 2.0
    project.save_manifest(manifest)

    out = assemble.assemble(
        project, manifest, tmp_path / "moving_still.mp4", force=True, draft=True
    )
    f0 = tmp_path / "f0.png"
    f_last = tmp_path / "f_last.png"
    media.extract_frame_at_index(out, 0, f0)
    media.extract_frame_at_index(out, 40, f_last)
    a0 = np.asarray(Image.open(f0).convert("RGB"), dtype=np.float32)
    a1 = np.asarray(Image.open(f_last).convert("RGB"), dtype=np.float32)
    assert float(np.mean(np.abs(a1 - a0))) > 2.0
