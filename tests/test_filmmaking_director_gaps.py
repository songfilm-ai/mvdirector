# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for in-place plate editing, 180-degree axis rules, set dressing, and previz stills."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from mvdirector import api
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.errors import ConfigError
from mvdirector.generation import plates as plates_mod
from mvdirector.generation import previz as previz_mod
from mvdirector.generation.runner import ShotRunner
from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.planning import planner, prompts
from mvdirector.planning.previz import BlockingActor, CameraKeyframe, PrevizPlan
from mvdirector.project import Project


def _png_bytes(color: tuple[int, int, int] = (90, 120, 150)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_shot(
    shot_id: str,
    index: int,
    *,
    setting: str = "Studio Booth",
    framing: Framing = Framing.MEDIUM,
    camera_side: str = "",
    look_direction: str = "",
    ots_shoulder: str = "",
    characters: list[str] | None = None,
) -> Shot:
    return Shot(
        id=shot_id,
        index=index,
        type=ShotType.PERFORMANCE,
        section="verse_1",
        start=float(index * 3),
        end=float((index + 1) * 3),
        framing=framing,
        setting=setting,
        still_prompt="Subject standing in soft practical light.",
        motion_prompt="Subtle breathing and gentle weight shift.",
        camera_side=camera_side,  # type: ignore[arg-type]
        look_direction=look_direction,  # type: ignore[arg-type]
        ots_shoulder=ots_shoulder,  # type: ignore[arg-type]
        characters=list(characters or []),
        audio_slice=AudioSlice(
            path=f"audio/slices/{shot_id}.wav",
            start=float(index * 3),
            end=float((index + 1) * 3),
            head_handle=0.0,
        ),
        num_frames=49,
    )


def _make_manifest(settings: list[SetDesign] | None = None) -> Manifest:
    return Manifest(
        title="Test Project",
        duration=12.0,
        fps=24,
        character=Character(name="Alex", appearance="short dark hair, charcoal jacket"),
        visual_bible=VisualBible(
            concept="Two musicians trade lines across an intimate studio room.",
            style="35mm anamorphic film photography, warm tungsten practicals",
            palette="amber and slate blue",
            lighting="soft key from side window",
            settings=settings
            or [
                SetDesign(
                    name="Corner Cafe",
                    sections=["verse_1"],
                    description=(
                        "Wooden corner table by a fogged glass window with worn tile floor."
                    ),
                    set_dressing=["ceramic coffee mugs", "brass tabletop lamp", "folded menus"],
                    movement="Measured dolly moves along the booth aisle.",
                )
            ],
        ),
        shots=[_make_shot("s001", 0, setting="Corner Cafe")],
    )


class _StubComfy:
    def __init__(self) -> None:
        self.uploads: list[str] = []
        self.runs: list[dict[str, Any]] = []

    def upload(self, path: Path) -> str:
        name = f"uploaded_{len(self.uploads)}_{path.name}"
        self.uploads.append(name)
        return name

    def run(
        self,
        graph: dict[str, Any],
        output: Any,
        destination: Path,
        *,
        cancel_event: Any = None,
    ) -> Path:
        self.runs.append(graph)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(_png_bytes((180, 140, 100)))
        return destination


def _still_template(*, accept_mask: bool = True, accept_markup: bool = True) -> WorkflowTemplate:
    inputs: dict[str, list[dict[str, Any]]] = {
        "positive_prompt": [{"node": "1", "field": "text"}],
        "negative_prompt": [{"node": "2", "field": "text"}],
        "seed": [{"node": "3", "field": "seed"}],
        "width": [{"node": "4", "field": "width"}],
        "height": [{"node": "4", "field": "height"}],
        "reference_image": [{"node": "5", "field": "image"}],
    }
    graph: dict[str, Any] = {
        "1": {"inputs": {"text": ""}},
        "2": {"inputs": {"text": ""}},
        "3": {"inputs": {"seed": 0}},
        "4": {"inputs": {"width": 64, "height": 64}},
        "5": {"inputs": {"image": ""}},
        "9": {"inputs": {}},
    }
    if accept_mask:
        inputs["mask_image"] = [{"node": "6", "field": "image"}]
        graph["6"] = {"inputs": {"image": ""}}
    if accept_markup:
        inputs["markup_image"] = [{"node": "7", "field": "image"}]
        graph["7"] = {"inputs": {"image": ""}}
    bindings = WorkflowBindings.model_validate(
        {"workflow": "still_edit.api.json", "output": {"node": "9"}, "inputs": inputs}
    )
    return WorkflowTemplate(name="still_edit", bindings=bindings, graph=graph)


# ------------------------------------------------------------------ set_dressing


def test_set_dressing_normalizes_and_flows_into_plate_prompt() -> None:
    scene = SetDesign(
        name="Jazz Lounge",
        description="Low brick room with velvet booth and brass sconces.",
        set_dressing=["  brass sconces  ", "glassware on coaster", "GLASSWARE ON COASTER", ""],
    )
    assert scene.set_dressing == ["brass sconces", "glassware on coaster"]

    manifest = _make_manifest([scene])
    prompt = prompts.plate_prompt(manifest, "Jazz Lounge")
    # "brass sconces" already appears in description, so only missing dressing is appended.
    assert "Persistent set dressing in place: glassware on coaster." in prompt
    assert prompt.lower().count("brass sconces") == 1


def test_set_reply_coerces_null_set_dressing() -> None:
    reply = planner.SetReply.model_validate({"name": "Rooftop", "set_dressing": None})
    assert reply.set_dressing == []


# ------------------------------------------------------------------ 180-degree axis & SRS


def test_check_and_repair_axis_continuity_across_srs_and_ots() -> None:
    # 1. Alternating solo shot-reverse-shot with identical off-camera look_direction -> flagged.
    a_cu = _make_shot(
        "s001",
        0,
        setting="Library Desk",
        framing=Framing.CLOSE_UP,
        look_direction="screen_right",
        characters=["lead"],
    )
    b_cu_bad = _make_shot(
        "s002",
        1,
        setting="Library Desk",
        framing=Framing.CLOSE_UP,
        look_direction="screen_right",
        characters=["partner"],
    )
    warnings = planner.check_axis_continuity([a_cu, b_cu_bad])
    assert len(warnings) == 1
    assert "look_direction='screen_right'" in warnings[0]
    assert "screen_left" in warnings[0]

    # Complementary eyelines pass cleanly.
    b_cu_good = _make_shot(
        "s002",
        1,
        setting="Library Desk",
        framing=Framing.CLOSE_UP,
        look_direction="screen_left",
        characters=["partner"],
    )
    assert planner.check_axis_continuity([a_cu, b_cu_good]) == []

    # Direct-to-camera or wide bridge does not false-positive.
    b_cam = _make_shot(
        "s002c",
        1,
        setting="Library Desk",
        framing=Framing.CLOSE_UP,
        look_direction="camera",
        characters=["partner"],
    )
    assert planner.check_axis_continuity([a_cu, b_cam]) == []

    # 2. Same-cast OTS shoulder flip -> flagged.
    ots_left = _make_shot(
        "s003",
        2,
        setting="Library Desk",
        framing=Framing.MEDIUM_CLOSE,
        ots_shoulder="left",
        characters=["lead", "partner"],
    )
    ots_right = _make_shot(
        "s004",
        3,
        setting="Library Desk",
        framing=Framing.MEDIUM_CLOSE,
        ots_shoulder="right",
        characters=["lead", "partner"],
    )
    ots_warnings = planner.check_axis_continuity([ots_left, ots_right])
    assert len(ots_warnings) == 1
    assert "ots_shoulder" in ots_warnings[0]

    # 3. Deterministic repair resolves multi-char camera_side, SRS look_direction, and OTS flips.
    shots = [a_cu, b_cu_bad, ots_left, ots_right]
    repairs = planner.repair_axis_continuity(shots)
    assert len(repairs) == 2
    assert b_cu_bad.look_direction == "screen_left"
    assert ots_right.ots_shoulder == "left"
    assert planner.check_axis_continuity(shots) == []


def test_shot_creative_tolerates_look_direction_and_ots_shoulder_variants() -> None:
    creative = planner.ShotCreative.model_validate(
        {
            "id": "s001",
            "type": "performance",
            "framing": "medium_close",
            "setting": "Corner Cafe",
            "still_prompt": "Performer at booth.",
            "motion_prompt": "Gentle glance.",
            "look_direction": "Frame-Right",
            "ots_shoulder": "left shoulder",
        }
    )
    assert creative.look_direction == "screen_right"
    assert creative.ots_shoulder == "left"


# ------------------------------------------------------------------ in-place plate edit


def test_edit_plate_edits_locked_plate_and_angle_panel_in_place(
    project: Project, tmp_path: Path
) -> None:
    manifest = _make_manifest()
    source_img = tmp_path / "initial_plate.png"
    source_img.write_bytes(_png_bytes((40, 60, 80)))
    plates_mod.lock_plate(project, manifest, source_img, "Corner Cafe")

    mask_img = tmp_path / "mask.png"
    mask_img.write_bytes(_png_bytes((255, 255, 255)))
    comfy = _StubComfy()
    tpl = _still_template(accept_mask=True, accept_markup=False)

    res = plates_mod.edit_plate(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        {"still": tpl},
        "Corner Cafe",
        "Move the tabletop lamp slightly toward the foreground edge",
        count=1,
        mask=mask_img,
        lock=True,
    )
    assert res.set_name == "Corner Cafe"
    assert res.angle is None
    assert len(res.candidates) == 1
    assert res.plate == "assets/plates/corner_cafe.png"
    assert len(comfy.runs) == 1
    prompt_text = comfy.runs[0]["1"]["inputs"]["text"]
    assert "Move the tabletop lamp slightly toward the foreground edge" in prompt_text
    assert "Keep everything else in the frame identical" in prompt_text
    assert comfy.runs[0]["5"]["inputs"]["image"].startswith("uploaded_")
    assert comfy.runs[0]["6"]["inputs"]["image"].startswith("uploaded_")

    # Angle-specific panel edit updates only the requested panel.
    rev_path = project.path("assets/plates/corner_cafe/corner_cafe_reverse.png")
    rev_path.parent.mkdir(parents=True, exist_ok=True)
    rev_path.write_bytes(_png_bytes((10, 20, 30)))
    manifest.visual_bible.settings[0].panels["reverse"] = project.rel(rev_path)

    res_angle = plates_mod.edit_plate(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        {"still": tpl},
        "Corner Cafe",
        "Shift the chairs two feet back from the window",
        angle="reverse",
        lock=True,
    )
    assert res_angle.angle == "reverse"
    assert res_angle.panels["reverse"] == "assets/plates/corner_cafe/corner_cafe_reverse.png"


def test_edit_plate_rejects_invalid_inputs(project: Project) -> None:
    manifest = _make_manifest()
    comfy = _StubComfy()
    tpl = _still_template()

    with pytest.raises(ConfigError, match="non-empty instruction"):
        plates_mod.edit_plate(project, manifest, comfy, {"still": tpl}, "Corner Cafe", "   ")  # type: ignore[arg-type]

    with pytest.raises(ConfigError, match="Unknown plate angle"):
        plates_mod.edit_plate(
            project,
            manifest,
            comfy,  # type: ignore[arg-type]
            {"still": tpl},
            "Corner Cafe",
            "Move chair",
            angle="overhead",
        )

    with pytest.raises(ConfigError, match="Lock a plate"):
        plates_mod.edit_plate(
            project,
            manifest,
            comfy,  # type: ignore[arg-type]
            {"still": tpl},
            "Corner Cafe",
            "Move chair",
        )


# ------------------------------------------------------------------ previz_frame -> still framing


def test_previz_frame_saved_and_used_as_still_framing_guide(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _make_manifest()
    shot = manifest.shots[0]
    plan = PrevizPlan(
        actors=[
            BlockingActor(
                id="lead",
                shape="figure",
                color=(80, 140, 220),
                position=(0.0, 0.0, 0.0),
                scale=(0.5, 1.7, 0.35),
            )
        ],
        camera=[
            CameraKeyframe(time=0.0, eye=(0.0, 1.4, 3.2), look_at=(0.0, 1.1, 0.0), fov_deg=46.0)
        ],
        stand_in_mapping="Blue figure is Alex seated near the window.",
    )

    def _fake_render_video(
        _plan: PrevizPlan,
        dst: Path,
        _duration: float,
        _fps: int,
        *,
        width: int,
        height: int,
        depth_pass: bool = False,
    ) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"fake-mp4")
        return dst

    monkeypatch.setattr(previz_mod, "render_blocking_video", _fake_render_video)
    monkeypatch.setattr(previz_mod.media, "ensure_audio_track", lambda src, dst: dst)

    previz_mod._render_and_save_plan(project, shot, plan)
    assert shot.previz_frame is not None
    frame_path = project.path(shot.previz_frame)
    assert frame_path.is_file()

    # ShotRunner falls back to previz_frame when manual sketch_image is absent.
    runner = ShotRunner.__new__(ShotRunner)
    runner._project = project  # type: ignore[attr-defined]
    assert runner._sketch_for(shot) == frame_path

    # Manual sketch_image takes precedence over previz_frame.
    manual_sketch = project.path("assets/sketches/s001.png")
    manual_sketch.parent.mkdir(parents=True, exist_ok=True)
    manual_sketch.write_bytes(_png_bytes((200, 200, 200)))
    shot.sketch_image = project.rel(manual_sketch)
    assert runner._sketch_for(shot) == manual_sketch


def test_previz_frame_rejects_path_traversal() -> None:
    with pytest.raises(ValidationError):
        Shot(
            id="s001",
            index=0,
            type=ShotType.PERFORMANCE,
            section="verse_1",
            start=0.0,
            end=3.0,
            framing=Framing.MEDIUM,
            setting="Corner Cafe",
            still_prompt="Test",
            motion_prompt="Test",
            previz_frame="../escape.png",
            audio_slice=AudioSlice(
                path="audio/slices/s001.wav", start=0.0, end=3.0, head_handle=0.0
            ),
            num_frames=49,
        )


def test_api_exports_edit_plate() -> None:
    assert "edit_plate" in api.__all__
    assert "PlateEditResult" in api.__all__
    committed = json.loads(
        (Path(__file__).resolve().parents[1] / "schemas" / "manifest.schema.json").read_text(
            encoding="utf-8"
        )
    )
    assert "set_dressing" in committed["$defs"]["SetDesign"]["properties"]
    assert "look_direction" in committed["$defs"]["Shot"]["properties"]
    assert "ots_shoulder" in committed["$defs"]["Shot"]["properties"]
    assert "previz_frame" in committed["$defs"]["Shot"]["properties"]


def test_sketch_guidance_uses_previz_mapping_only_when_previz_frame_is_bound(
    project: Project,
) -> None:
    shot = _make_shot("s001", 0)
    frame = project.path("assets/previz/s001_frame.png")
    frame.parent.mkdir(parents=True, exist_ok=True)
    frame.write_bytes(_png_bytes())
    shot.previz_frame = project.rel(frame)
    shot.previz_mapping = "Blue figure is Alex."
    runner = ShotRunner.__new__(ShotRunner)
    runner._project = project  # type: ignore[attr-defined]

    assert runner._sketch_guidance_for(shot, ("sketch_image", "sketch_image", frame)) == (
        "Blue figure is Alex."
    )
    # Not bound (workflow had no free slot) -> no stand-in mapping text.
    assert runner._sketch_guidance_for(shot, None) is None
    # A stale/missing manual sketch_image path must not suppress the previz mapping.
    shot.sketch_image = "assets/sketches/missing.png"
    assert runner._sketch_for(shot) == frame
    assert runner._sketch_guidance_for(shot, ("sketch_image", "sketch_image", frame)) == (
        "Blue figure is Alex."
    )
    # Manual guidance always wins.
    shot.sketch_guidance = "Keep subject on the left third."
    assert runner._sketch_guidance_for(shot, None) == "Keep subject on the left third."


def test_axis_metadata_reaches_still_prompt_after_repair() -> None:
    manifest = _make_manifest()
    look = "screen_right"
    a = _make_shot("s001", 0, setting="Corner Cafe", look_direction=look, characters=["a"])
    b = _make_shot("s002", 1, setting="Corner Cafe", look_direction=look, characters=["b"])
    manifest.shots = [a, b]
    planner.repair_axis_continuity(manifest.shots)
    assert b.look_direction == "screen_left"
    prompt_b = prompts.compose_still_prompt(manifest, b)
    assert "screen-left" in prompt_b
    assert "screen-right" not in prompt_b

    b.ots_shoulder = "right"
    assert "over-the-right-shoulder" in prompts.compose_still_prompt(manifest, b)

    # Planner prose that already states the direction is not duplicated.
    b.still_prompt = "Bea glances toward screen left over the right shoulder of Alex."
    prompt_dup = prompts.compose_still_prompt(manifest, b)
    assert "Eyeline:" not in prompt_dup
    assert "Over-the-shoulder framing past" not in prompt_dup


def test_previz_context_includes_eyeline_and_ots_metadata() -> None:
    from mvdirector.planning import previz as previz_planning

    manifest = _make_manifest()
    shot = manifest.shots[0]
    shot.look_direction = "screen_left"
    shot.ots_shoulder = "left"
    text = previz_planning._shot_previz_prompt(shot, manifest)
    assert "subject_look=screen_left" in text
    assert "ots_shoulder=left" in text


def test_edit_plate_warns_when_mask_not_supported(
    project: Project, caplog: pytest.LogCaptureFixture
) -> None:
    manifest = _make_manifest()
    plate = project.path("assets/plates/corner_cafe.png")
    plate.parent.mkdir(parents=True, exist_ok=True)
    plate.write_bytes(_png_bytes())
    manifest.visual_bible.settings[0].plate = project.rel(plate)
    mask = project.path("inputs/mask.png")
    mask.parent.mkdir(parents=True, exist_ok=True)
    mask.write_bytes(_png_bytes((255, 255, 255)))
    comfy = _StubComfy()
    with caplog.at_level("WARNING"):
        plates_mod.edit_plate(
            project,
            manifest,
            comfy,  # type: ignore[arg-type]
            _still_template(accept_mask=False),
            "Corner Cafe",
            "Move the lamp forward",
            mask=mask,
            lock=False,
        )
    assert "no mask_image input" in caplog.text
