# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit and boundary tests for reference routing (Fix 2b), repair/retry routing (Fix 3),
and separate bounded infrastructure retries (Fix 5).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from mvdirector import media
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.router import ProfileRouter
from mvdirector.comfy.workflow import OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.config import (
    ProfileEscalationRule,
    ProjectConfig,
    RetryConfig,
    RoutingConfig,
    RoutingRuleConfig,
)
from mvdirector.errors import ComfyJobError, ComfyTimeoutError
from mvdirector.generation.runner import (
    _MAX_INFRA_RETRIES_PER_SHOT,
    RunBudget,
    ShotRunner,
    _dedup_repair_phrases,
    _is_transient_error,
    _strip_qc_check_prefix,
)
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    DefectTag,
    Framing,
    Manifest,
    PropDesign,
    QCReport,
    ReferenceSet,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotType,
    VideoRole,
    VisualBible,
    WardrobeState,
)
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy
from tests.conftest import FakeComfy
from tests.test_pipeline import ScriptedGate


def _gates(image: Any = None, video: Any = None) -> QualityGates:
    return QualityGates(
        image=image or ScriptedGate([True]),  # type: ignore[arg-type]
        video=video or ScriptedGate([True]),  # type: ignore[arg-type]
        face_analyzer=None,
    )


def _write_png(path: Path, color: tuple[int, int, int] = (120, 140, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path)
    return path


def _make_template(
    name: str,
    ref_params: list[str],
    *,
    slot_priority: str = "lead_first",
    extra_params: list[str] | None = None,
    with_video_length: bool = False,
) -> WorkflowTemplate:
    inputs: dict[str, list[dict[str, str]]] = {
        "positive_prompt": [{"node": "6", "field": "text"}],
        "negative_prompt": [{"node": "7", "field": "text"}],
        "seed": [{"node": "3", "field": "seed"}],
        "width": [{"node": "5", "field": "width"}],
        "height": [{"node": "5", "field": "height"}],
    }
    if with_video_length:
        inputs["image"] = [{"node": "1", "field": "image"}]
        inputs["num_frames"] = [{"node": "2", "field": "length"}]
    for p in extra_params or []:
        inputs[p] = [{"node": "2", "field": p}]
    graph: dict[str, Any] = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "stub.png"}},
        "2": {"class_type": "Sampler", "inputs": {"length": 17 if with_video_length else 0}},
        "3": {"class_type": "KSampler", "inputs": {"seed": 0}},
        "5": {"class_type": "EmptyLatent", "inputs": {"width": 512, "height": 512}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
    }
    for idx, param in enumerate(ref_params, start=10):
        nid = str(idx)
        graph[nid] = {"class_type": "LoadImage", "inputs": {"image": f"{param}.png"}}
        inputs[param] = [{"node": nid, "field": "image"}]
        graph["9"]["inputs"][f"link_{param}"] = [nid, 0]
    bindings = WorkflowBindings.model_validate(
        {"workflow": "w.json", "inputs": inputs, "slot_priority": slot_priority}
    )
    return WorkflowTemplate(name, bindings, graph)


def _setup_ref_manifest(project: Any, *, sample_png: bytes) -> tuple[Manifest, dict[str, Path]]:
    paths = {
        "lead_front": _write_png(project.path("assets/ref/lead_front.png"), (200, 50, 50)),
        "lead_face": _write_png(project.path("assets/ref/lead_face.png"), (210, 60, 60)),
        "lead_back": _write_png(project.path("assets/ref/lead_back.png"), (190, 40, 40)),
        "lead_profile": _write_png(project.path("assets/ref/lead_profile.png"), (180, 45, 45)),
        "lead_3q": _write_png(project.path("assets/ref/lead_3q.png"), (170, 55, 55)),
        "sec_front": _write_png(project.path("assets/ref/sec_front.png"), (50, 200, 50)),
        "sec_face": _write_png(project.path("assets/ref/sec_face.png"), (60, 210, 60)),
        "sec_back": _write_png(project.path("assets/ref/sec_back.png"), (40, 190, 40)),
        "set_plate": _write_png(project.path("assets/plates/club.png"), (50, 50, 200)),
        "set_spot": _write_png(project.path("assets/plates/club_spot.png"), (55, 55, 205)),
        "set_detail": _write_png(project.path("assets/plates/club_detail.png"), (60, 60, 210)),
        "prop_watch": _write_png(project.path("assets/props/watch.png"), (220, 180, 40)),
    }
    lead = Character(
        name="Elena",
        appearance="Tall performer in black wool trench coat.",
        wardrobe=[WardrobeState(id="main", description="Black wool trench coat.")],
        references={
            "main": ReferenceSet(
                sheet=project.rel(paths["lead_front"]),
                panels={
                    "front": project.rel(paths["lead_front"]),
                    "face": project.rel(paths["lead_face"]),
                    "back": project.rel(paths["lead_back"]),
                    "profile": project.rel(paths["lead_profile"]),
                    "three_quarter": project.rel(paths["lead_3q"]),
                },
            )
        },
    )
    sec = Character(
        name="Mateo",
        appearance="Drummer in denim jacket.",
        wardrobe=[WardrobeState(id="main", description="Denim jacket.")],
        references={
            "main": ReferenceSet(
                sheet=project.rel(paths["sec_front"]),
                panels={
                    "front": project.rel(paths["sec_front"]),
                    "face": project.rel(paths["sec_face"]),
                    "back": project.rel(paths["sec_back"]),
                },
            )
        },
    )
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=3.0,
        num_frames=73,
        type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        setting="Jazz Club",
        wardrobe="main",
        character="lead",
        characters=["lead"],
        props=["watch"],
        still_prompt="Close-up portrait of Elena holding the Brass Watch.",
        motion_prompt="Subtle camera drift.",
        audio_slice=AudioSlice(path="inputs/mix.wav", start=0.0, end=3.0, head_handle=0.0),
        still=AssetState(attempts_allowed=2),
    )
    manifest = Manifest(
        title="Test Track",
        duration=3.0,
        fps=24,
        character=lead,
        characters={"lead": lead, "sec": sec},
        visual_bible=VisualBible(
            style="35mm neo-noir cinema",
            settings=[
                SetDesign(
                    name="Jazz Club",
                    description="Dim brick cellar with brass sconces.",
                    plate=project.rel(paths["set_plate"]),
                    spot_path=project.rel(paths["set_spot"]),
                    panels={"wide": project.rel(paths["set_plate"])},
                )
            ],
            props=[
                PropDesign(
                    id="watch",
                    name="Brass Watch",
                    description="Tarnished pocket watch on a chain.",
                    plate=project.rel(paths["prop_watch"]),
                )
            ],
        ),
        shots=[shot],
    )
    project.save_manifest(manifest)
    return manifest, paths


# ------------------------------------------------------------------ Fix 2b: Reference routing


@pytest.mark.parametrize(
    ("still_prompt", "framing", "expected_primary_key"),
    [
        ("Back view of Elena walking away toward the velvet curtain.", Framing.MEDIUM, "lead_back"),
        ("Shot from the back as she climbs the iron staircase.", Framing.WIDE, "lead_back"),
        ("Over her left shoulder toward the glowing window.", Framing.MEDIUM_CLOSE, "lead_back"),
        ("Wide shot: Elena stands as a dark backlit silhouette.", Framing.WIDE, "lead_front"),
        (
            "Wide establishing view of the desert canyon, tiny distant figure on the ridge.",
            Framing.WIDE,
            "lead_front",
        ),
        (
            "Close-up insert of gloved fingers opening the Brass Watch, face out of frame.",
            Framing.CLOSE_UP,
            "lead_front",
        ),
        (
            "Extreme macro close-up of rain beading on the Brass Watch.",
            Framing.CLOSE_UP,
            "lead_front",
        ),
        ("Tight detail shot of leather boots on wet asphalt.", Framing.MEDIUM_CLOSE, "lead_front"),
    ],
)
def test_non_frontal_and_insert_shots_drop_frontal_face_references(
    project: Any,
    sample_png: bytes,
    still_prompt: str,
    framing: Framing,
    expected_primary_key: str,
) -> None:
    manifest, paths = _setup_ref_manifest(project, sample_png=sample_png)
    shot = manifest.shots[0]
    shot.type = ShotType.PERFORMANCE
    shot.framing = framing
    shot.still_prompt = still_prompt
    shot.spec = None
    shot.characters = ["lead", "sec"]

    multi_tpl = _make_template(
        "still",
        [
            "reference_image",
            "reference_face",
            "reference_profile",
            "reference_three_quarter",
            "set_image",
            "reference_image_2",
            "reference_image_2_face",
            "prop_image",
        ],
    )
    dual_tpl = _make_template(
        "still_dual",
        ["reference_image", "reference_image_2", "set_image", "prop_image"],
    )
    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        _gates(),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": multi_tpl, "still": multi_tpl},
        RunBudget(10),
    )

    refs = runner._still_reference_paths(shot, paths["set_plate"], template=multi_tpl)
    params = [p for p, _, _ in refs]
    roles = [r for _, r, _ in refs]
    assert "reference_face" not in params
    assert "reference_face" not in roles
    assert "reference_image_2_face" not in params
    assert refs[0] == ("reference_image", "reference_image", paths[expected_primary_key])

    # Single-character dual-slot template must also never inject face.png into reference_image_2.
    shot.characters = ["lead"]
    dual_refs = runner._still_reference_paths(shot, paths["set_plate"], template=dual_tpl)
    assert all(role != "reference_face" for _, role, _ in dual_refs)
    assert all(p != paths["lead_face"] for _, _, p in dual_refs)


def test_tight_object_insert_prioritizes_prop_plate_and_drops_wide_room_plate(
    project: Any, sample_png: bytes
) -> None:
    manifest, paths = _setup_ref_manifest(project, sample_png=sample_png)
    project.config.comfy.reference_notation = "tags"

    # Case 1: PERFORMANCE tight prop insert drops wide room set_image & set_spot_image,
    # drops face.png, and keeps reference indices aligned with actual workflow slot order
    # (reference_image -> slot 1 / @image1, prop_image -> slot 2 / @image2).
    from mvdirector.models import FaceVisibilityMode, update_shot_spec

    perf_shot = manifest.shots[0]
    perf_shot.type = ShotType.PERFORMANCE
    update_shot_spec(
        perf_shot,
        framing=Framing.CLOSE_UP,
        face_visibility=FaceVisibilityMode.HANDS_DETAIL,
        is_tight_insert=True,
        still_scene="Tight detail shot of gloved fingers holding the Brass Watch.",
    )

    still_tpl = _make_template(
        "still",
        [
            "reference_image",
            "reference_face",
            "set_image",
            "set_spot_image",
            "prop_image",
        ],
    )
    # Also test colliding set_image and prop_image node in Case 2 (B-roll insert).
    broll_tpl = _make_template("t2i", ["set_image", "set_spot_image", "prop_image"])
    broll_tpl.bindings.inputs["prop_image"] = list(broll_tpl.bindings.inputs["set_image"])

    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        _gates(),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": broll_tpl, "still": still_tpl},
        RunBudget(10),
    )

    runner.run([AssetKind.STILL], shot_ids=[perf_shot.id])
    perf_graph = fake.queued[0]
    upload_map = {
        f"mvdirector/{name}": fname
        for name, fname in zip(fake.uploads, fake.upload_files, strict=True)
    }
    # Node 10 = reference_image (lead_front), 11 = reference_face (pruned),
    # 12 = set_image (pruned), 13 = set_spot_image (pruned), 14 = prop_image (watch.png).
    assert upload_map[perf_graph["10"]["inputs"]["image"]] == "lead_front.png"
    assert upload_map[perf_graph["14"]["inputs"]["image"]] == "watch.png"
    assert "11" not in perf_graph
    assert "12" not in perf_graph
    assert "13" not in perf_graph

    perf_prompt = perf_shot.still.attempts[0].prompt
    assert "@image1 shows Elena's appearance" in perf_prompt
    assert "@image2 shows the hero prop (Brass Watch)" in perf_prompt
    assert "spatial spot plate" not in perf_prompt

    # Case 2: BROLL tight object insert drops wide room set_image so prop_image wins.
    from mvdirector.models import ShotSpec

    broll_insert = perf_shot.model_copy(
        update={
            "id": "s002",
            "index": 1,
            "type": ShotType.BROLL,
            "framing": Framing.CLOSE_UP,
            "character": None,
            "characters": [],
            "still_prompt": "Close-up insert of the Brass Watch resting on dark oak.",
            "spec": ShotSpec(
                framing=Framing.CLOSE_UP,
                face_visibility=FaceVisibilityMode.NONE,
                is_tight_insert=True,
                still_scene="Close-up insert of the Brass Watch resting on dark oak.",
            ),
            "still": AssetState(attempts_allowed=2),
        }
    )
    manifest.shots.append(broll_insert)
    runner.run([AssetKind.STILL], shot_ids=[broll_insert.id])
    upload_map_broll = {
        f"mvdirector/{name}": fname
        for name, fname in zip(fake.uploads, fake.upload_files, strict=True)
    }
    broll_graph = fake.queued[1]
    assert upload_map_broll[broll_graph["10"]["inputs"]["image"]] == "watch.png"
    assert "11" not in broll_graph  # set_spot_image dropped
    assert "@image1 shows the hero prop (Brass Watch)" in broll_insert.still.attempts[0].prompt
    assert "Setting: Jazz Club." in broll_insert.still.attempts[0].prompt
    assert "Dim brick cellar" not in broll_insert.still.attempts[0].prompt


def test_reference_routing_negative_boundaries_preserve_face_and_set_plates(
    project: Any, sample_png: bytes
) -> None:
    manifest, paths = _setup_ref_manifest(project, sample_png=sample_png)
    tpl = _make_template(
        "still",
        ["reference_image", "reference_face", "set_image", "prop_image"],
    )
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(
            project.config.comfy,
            transport=FakeComfy(png=sample_png).transport(),
            sleep=lambda _: None,
        ),
        _gates(),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": tpl, "still": tpl},
        RunBudget(10),
    )

    from mvdirector.models import FaceVisibilityMode, ShotSpec

    # 1. Frontal portrait holding a prop MUST keep reference_face AND set_image.
    portrait = manifest.shots[0].model_copy(
        update={
            "type": ShotType.PERFORMANCE,
            "framing": Framing.CLOSE_UP,
            "still_prompt": "Close-up portrait of Elena's face beside the Brass Watch.",
            "spec": ShotSpec(
                framing=Framing.CLOSE_UP,
                face_visibility=FaceVisibilityMode.FRONTAL,
                still_scene="Close-up portrait of Elena's face beside the Brass Watch.",
            ),
        }
    )
    refs_portrait = runner._still_reference_paths(portrait, paths["set_plate"], template=tpl)
    assert [p for p, _, _ in refs_portrait] == ["reference_image", "reference_face", "set_image"]

    # 2. Lip-sync close-up mentioning hands/prop MUST keep reference_face AND set_image.
    lipsync = manifest.shots[0].model_copy(
        update={
            "type": ShotType.LIPSYNC,
            "framing": Framing.CLOSE_UP,
            "still_prompt": "Close-up of Elena singing while fingers hold the Brass Watch.",
            "spec": ShotSpec(
                framing=Framing.CLOSE_UP,
                face_visibility=FaceVisibilityMode.FRONTAL,
                still_scene="Close-up of Elena singing while fingers hold the Brass Watch.",
            ),
        }
    )
    refs_ls = runner._still_reference_paths(lipsync, paths["set_plate"], template=tpl)
    assert [p for p, _, _ in refs_ls] == ["reference_image", "reference_face", "set_image"]

    # 3. Backlit frontal shot ("rim light from behind") MUST keep reference_face.
    backlit = manifest.shots[0].model_copy(
        update={
            "type": ShotType.PERFORMANCE,
            "framing": Framing.CLOSE_UP,
            "still_prompt": (
                "Close-up frontal portrait: warm rim light from behind traces her hair."
            ),
            "spec": ShotSpec(
                framing=Framing.CLOSE_UP,
                face_visibility=FaceVisibilityMode.FRONTAL,
                still_scene=(
                    "Close-up frontal portrait: warm rim light from behind traces her hair."
                ),
            ),
        }
    )
    refs_backlit = runner._still_reference_paths(backlit, paths["set_plate"], template=tpl)
    assert [p for p, _, _ in refs_backlit] == ["reference_image", "reference_face", "set_image"]

    # 4. Wide establishing BROLL shot MUST keep set_image.
    broll_wide = manifest.shots[0].model_copy(
        update={
            "type": ShotType.BROLL,
            "framing": Framing.WIDE,
            "character": None,
            "characters": [],
            "still_prompt": "Wide establishing view of the empty jazz club.",
            "spec": ShotSpec(
                framing=Framing.WIDE,
                face_visibility=FaceVisibilityMode.NONE,
                still_scene="Wide establishing view of the empty jazz club.",
            ),
        }
    )
    refs_broll = runner._still_reference_paths(broll_wide, paths["set_plate"], template=tpl)
    assert [p for p, _, _ in refs_broll] == ["set_image"]

    # 5. Explicit shot.plate_angle == "detail" preserves dedicated detail turnaround panel.
    manifest.visual_bible.settings[0].panels["detail"] = project.rel(paths["set_detail"])
    explicit_detail = manifest.shots[0].model_copy(
        update={
            "type": ShotType.BROLL,
            "framing": Framing.CLOSE_UP,
            "plate_angle": "detail",
            "character": None,
            "characters": [],
            "still_prompt": "Close-up detail shot of the Brass Watch on the bar.",
            "spec": ShotSpec(
                framing=Framing.CLOSE_UP,
                face_visibility=FaceVisibilityMode.NONE,
                is_tight_insert=True,
                still_scene="Close-up detail shot of the Brass Watch on the bar.",
            ),
        }
    )
    refs_detail = runner._still_reference_paths(explicit_detail, paths["set_detail"], template=tpl)
    assert refs_detail == [("set_image", "set_image", paths["set_detail"])]


# ---------------------------------------------------------------- Fix 3: Repair & Retry routing


def test_repair_still_dedups_hints_strips_prefixes_and_avoids_negative_issue_pollution(
    project: Any, sample_png: bytes
) -> None:
    assert _strip_qc_check_prefix("vision_spec: Fix collar seam") == "Fix collar seam"
    assert _strip_qc_check_prefix("vision_artifacts: face_present: Relax left hand") == (
        "Relax left hand"
    )
    assert _strip_qc_check_prefix("Jacket: tighten sleeve cuff") == "Jacket: tighten sleeve cuff"
    assert _dedup_repair_phrases(
        [
            "vision_spec: Fix left hand fingers.",
            "fix left hand fingers",
            "vision_artifacts: Smooth lapel fold",
        ]
    ) == ["Fix left hand fingers.", "Smooth lapel fold"]

    manifest, paths = _setup_ref_manifest(project, sample_png=sample_png)
    project.config.llm.enabled = False
    project.config.retry.in_place_repair = True
    shot = manifest.shots[0]
    a1_path = project.asset_path(shot, AssetKind.STILL, 1)
    _write_png(a1_path)
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path=project.rel(a1_path),
            qc=QCReport(
                passed=False,
                score=0.55,
                checks=[
                    CheckResult(
                        name="vision_artifacts",
                        status=CheckStatus.FAILED,
                        hard=False,
                        detail="Six fingers appear instead of five on the right hand.",
                        fix_hint=(
                            "vision_artifacts: Render five natural relaxed fingers on right hand."
                        ),
                    ),
                    CheckResult(
                        name="vision_spec",
                        status=CheckStatus.FAILED,
                        hard=True,
                        detail="Brass Watch has a blue dial instead of tarnished brass.",
                        fix_hint="render five natural relaxed fingers on right hand",
                    ),
                ],
            ),
        )
    )
    shot.still.attempts_allowed = 3

    still_tpl = _make_template("still", ["reference_image", "set_image"])
    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        _gates(),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": still_tpl, "still": still_tpl},
        RunBudget(10),
    )
    runner.run([AssetKind.STILL], shot_ids=[shot.id])

    repaired = shot.still.attempts[-1]
    assert repaired.strategy is RetryStrategy.REPAIR_STILL
    assert "Apply ONLY this edit: Render five natural relaxed fingers on right hand." in (
        repaired.prompt
    )
    # Deduplicated: phrase should appear only once, no internal check prefixes, no "X instead of Y".
    assert repaired.prompt.lower().count("render five natural relaxed fingers") == 1
    assert "vision_artifacts:" not in repaired.prompt
    assert "vision_spec:" not in repaired.prompt
    assert "instead of" not in repaired.prompt

    # Fallback when no fix_hints exist strips internal check prefixes from issues.
    shot.still.status = AssetStatus.PENDING
    shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path=project.rel(a1_path),
            qc=QCReport(
                passed=False,
                score=0.55,
                checks=[
                    CheckResult(
                        name="vision_artifacts",
                        status=CheckStatus.FAILED,
                        hard=False,
                        detail="Smudged pocket watch chain",
                        fix_hint=None,
                    )
                ],
            ),
        )
    ]
    runner.run([AssetKind.STILL], shot_ids=[shot.id])
    fallback_prompt = shot.still.attempts[-1].prompt
    assert "Fix ONLY these defects: Smudged pocket watch chain." in fallback_prompt
    assert "vision_artifacts:" not in fallback_prompt


@pytest.mark.parametrize(
    ("check_name", "detail", "fix_hint", "defect_tags", "repair_scope"),
    [
        # 1. Cutout / stiff front-facing pose
        (
            "vision_spec",
            "Subject looks like a pasted cutout in a stiff front-facing pose.",
            "Integrate figure naturally in mid-action.",
            [DefectTag.POSE_MISMATCH],
            None,
        ),
        (
            "vision_spec",
            "Character copied the reference sheet pose rather than walking.",
            None,
            [DefectTag.POSE_MISMATCH],
            None,
        ),
        # 2. Wrong framing distance / camera elevation
        (
            "vision_spec",
            "Wrong camera elevation: eye-level instead of high overhead view.",
            None,
            [DefectTag.CAMERA_ANGLE],
            None,
        ),
        (
            "vision_spec",
            "Close-up shot instead of wide establishing shot.",
            None,
            [DefectTag.FRAMING],
            None,
        ),
        (
            "vision_spec",
            "Subject's feet are cut off at the bottom edge of the full-body frame.",
            None,
            [DefectTag.FRAMING],
            None,
        ),
        # 3. Silhouette lighting polarity inversion
        (
            "vision_spec",
            "Character's face is brightly lit instead of dark silhouette.",
            None,
            [DefectTag.SILHOUETTE_POLARITY],
            None,
        ),
        (
            "vision_spec",
            "Silhouette is front-lit with visible facial features.",
            None,
            [DefectTag.SILHOUETTE_POLARITY],
            None,
        ),
        # 4. Duplicate / missing character (even under vision_artifacts / vision_character)
        (
            "vision_artifacts",
            "Duplicate character appears standing behind the performer.",
            None,
            [DefectTag.SUBJECT_COUNT],
            None,
        ),
        (
            "vision_character",
            "Lead singer is missing from the frame.",
            None,
            [DefectTag.SUBJECT_COUNT],
            None,
        ),
        # 5. Structural repair_scope directive
        (
            "vision_spec",
            "Staging mismatch.",
            "Pull the camera back to a wide shot.",
            [],
            "structural_regenerate",
        ),
    ],
)
def test_structural_failures_route_to_rewrite_prompt_not_in_place_repair(
    check_name: str,
    detail: str,
    fix_hint: str | None,
    defect_tags: list[DefectTag],
    repair_scope: Any,
) -> None:
    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=99, llm=None)
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=3.0,
        num_frames=73,
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="Wide high-angle view of the performer on stage.",
        motion_prompt="Slow crane.",
        audio_slice=AudioSlice(path="a.wav", start=0.0, end=3.0, head_handle=0.0),
    )
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt=shot.still_prompt,
            path="assets/stills/s001_a01.png",
            qc=QCReport(
                passed=False,
                score=0.45,
                checks=[
                    CheckResult(
                        name=check_name,
                        status=CheckStatus.FAILED,
                        hard=True,
                        score=0.45,
                        detail=detail,
                        fix_hint=fix_hint,
                        defect_tags=defect_tags,
                        repair_scope=repair_scope,
                    )
                ],
            ),
        )
    )
    assert policy.can_repair_still(shot.still) is False
    plan = policy.prepare(shot, AssetKind.STILL, can_repair=True)
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT


def test_localized_defects_with_intact_framing_still_route_to_repair_still() -> None:
    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=99, llm=None)
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=3.0,
        num_frames=73,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="Medium close-up of performer holding a brass lantern.",
        motion_prompt="Subtle breath.",
        audio_slice=AudioSlice(path="a.wav", start=0.0, end=3.0, head_handle=0.0),
    )
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt=shot.still_prompt,
            path="assets/stills/s001_a01.png",
            qc=QCReport(
                passed=False,
                score=0.62,
                checks=[
                    CheckResult(
                        name="vision_artifacts",
                        status=CheckStatus.FAILED,
                        hard=False,
                        score=0.62,
                        detail="Extra finger on hand holding the lantern handle.",
                        fix_hint="Keep exact framing and render five natural fingers on hand.",
                    )
                ],
            ),
        )
    )
    assert policy.can_repair_still(shot.still) is True
    plan = policy.prepare(shot, AssetKind.STILL, can_repair=True)
    assert plan.strategy is RetryStrategy.REPAIR_STILL


# ---------------------------------------------------------------- Fix 5: Separate infra retries


def test_is_transient_error_classifies_worker_crashes_vs_deterministic_errors() -> None:
    for transient in (
        "ComfyUI job timed out after 1800s",
        "RunPod worker crashed mid-execution",
        "Worker died unexpectedly",
        "Pod terminated by host",
        "GET /view returned 503",
        "POST /prompt returned 502: Bad Gateway",
        "httpx.ReadError while polling history",
        "Connection reset by peer",
    ):
        assert _is_transient_error(transient), transient

    for deterministic in (
        "ComfyUI rejected the workflow: invalid node 10",
        "ComfyUI job failed: RuntimeError: CUDA out of memory",
        "POST /prompt returned 500: Internal Server Error",
        "ComfyUI returned an unsafe output path: ../secret.png",
    ):
        assert not _is_transient_error(deterministic), deterministic


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_infra_crashes_do_not_consume_visual_qc_attempts_and_respect_cap(
    project: Any, sample_png: bytes, max_concurrency: int
) -> None:
    manifest, _ = _setup_ref_manifest(project, sample_png=sample_png)
    project.config.retry.in_place_repair = False

    # Shot 1: attempts_allowed=2; hits 3 infra crashes, then 1 QC fail, then passes on QC #2!
    s_recover = manifest.shots[0]
    s_recover.still.attempts_allowed = 2

    # Shot 2: attempts_allowed=10; hits endless infra crashes -> bounded stop at infra retry cap.
    s_bounded = s_recover.model_copy(
        update={
            "id": "s002",
            "index": 1,
            "still": AssetState(attempts_allowed=10),
        }
    )
    manifest.shots.append(s_bounded)
    project.save_manifest(manifest)

    calls: dict[str, int] = {}

    class _InfraFlakyComfy:
        def ping(self) -> dict[str, object]:
            return {"system": {}, "devices": []}

        def free_memory(self) -> None:
            return None

        def upload(self, path: Path) -> str:
            return f"uploaded_{path.name}"

        def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
            sid = destination.name.split("_")[0]
            calls[sid] = calls.get(sid, 0) + 1
            n = calls[sid]
            if sid == "s001" and n <= 3:
                errs = [
                    ComfyTimeoutError(1800.0, f"t-{n}"),
                    ComfyJobError("RunPod worker crashed during ComfyUI run"),
                    ComfyJobError("GET /view returned 503"),
                ]
                raise errs[n - 1]
            if sid == "s002":
                raise ComfyJobError("Worker died unexpectedly (502 Bad Gateway)")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(sample_png)
            return destination

    class _Shot1FailOnceGate:
        def __init__(self) -> None:
            self.evals = 0

        def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
            self.evals += 1
            if self.evals == 1:
                return QCReport(
                    passed=False,
                    score=0.5,
                    checks=[
                        CheckResult(
                            name="vision_spec",
                            status=CheckStatus.FAILED,
                            hard=True,
                            detail="Missing lantern glow.",
                        )
                    ],
                )
            return QCReport(passed=True, score=0.95, checks=[])

    still_tpl = _make_template("still", ["reference_image", "set_image"])
    gates = _gates(image=_Shot1FailOnceGate())
    runner = ShotRunner(
        project,
        manifest,
        _InfraFlakyComfy(),  # type: ignore[arg-type]
        gates,
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": still_tpl, "still": still_tpl},
        RunBudget(50),
        max_concurrency=max_concurrency,
    )
    runner.run([AssetKind.STILL], shot_ids=["s001", "s002"])

    # s001 had attempts_allowed=2, survived 3 infra crashes + 1 QC failure + 1 QC pass = 5 attempts!
    assert s_recover.still.status is AssetStatus.PASSED
    assert len(s_recover.still.attempts) == 5
    assert sum(1 for a in s_recover.still.attempts if a.error is not None) == 3
    assert sum(1 for a in s_recover.still.attempts if a.qc is not None) == 2

    # s002 had attempts_allowed=10, but stopped cleanly at 1 + _MAX_INFRA_RETRIES_PER_SHOT.
    assert s_bounded.still.status is AssetStatus.EXHAUSTED
    assert len(s_bounded.still.attempts) == _MAX_INFRA_RETRIES_PER_SHOT + 1
    assert all(a.error is not None for a in s_bounded.still.attempts)


def test_infra_error_during_auto_repair_preserves_repair_eligibility_and_source(
    project: Any, sample_png: bytes
) -> None:
    manifest, _ = _setup_ref_manifest(project, sample_png=sample_png)
    project.config.retry.in_place_repair = True
    shot = manifest.shots[0]
    shot.still.attempts_allowed = 2

    calls = 0

    class _RepairFlakyComfy:
        def ping(self) -> dict[str, object]:
            return {"system": {}, "devices": []}

        def free_memory(self) -> None:
            return None

        def upload(self, path: Path) -> str:
            return f"uploaded_{path.name}"

        def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ComfyJobError("RunPod worker crashed during repair")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(sample_png)
            return destination

    class _FailFirstPassSecondGate:
        def __init__(self) -> None:
            self.n = 0

        def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
            self.n += 1
            if self.n == 1:
                return QCReport(
                    passed=False,
                    score=0.6,
                    checks=[
                        CheckResult(
                            name="vision_artifacts",
                            status=CheckStatus.FAILED,
                            hard=False,
                            detail="Warped cuff button.",
                            fix_hint="Cleanly render the brass cuff button.",
                        )
                    ],
                )
            return QCReport(passed=True, score=0.95, checks=[])

    still_tpl = _make_template("still", ["reference_image", "set_image"])
    runner = ShotRunner(
        project,
        manifest,
        _RepairFlakyComfy(),  # type: ignore[arg-type]
        _gates(image=_FailFirstPassSecondGate()),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": still_tpl, "still": still_tpl},
        RunBudget(10),
        max_concurrency=1,
    )
    runner.run([AssetKind.STILL], shot_ids=[shot.id])

    assert shot.still.status is AssetStatus.PASSED
    assert [a.strategy for a in shot.still.attempts] == [
        RetryStrategy.INITIAL,
        RetryStrategy.REPAIR_STILL,
        RetryStrategy.REPAIR_STILL,
    ]
    assert shot.still.attempts[1].error is not None
    assert shot.still.attempts[2].error is None


def test_tight_object_insert_uses_word_boundaries_for_short_names_and_props(
    project: Any, sample_png: bytes
) -> None:
    # Short character name ("Al") must not falsely match inside "metallic" and block insert routing,
    # while short prop noun ("ring") must not falsely match inside "staring".
    manifest, _ = _setup_ref_manifest(project, sample_png=sample_png)
    manifest.character.name = "Al"
    manifest.characters = {}
    manifest.visual_bible.props = [
        PropDesign(id="brass_key", name="Brass Key", description="Ornamental brass key"),
        PropDesign(id="gold_ring", name="Gold Ring", description="Engraved gold ring"),
    ]
    shot_metallic = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=3.0,
        num_frames=73,
        type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        setting="Main Stage",
        still_prompt="Tight framing on a weathered brass key resting on a metallic tray.",
        motion_prompt="Slow focus pull.",
        props=["brass_key"],
        audio_slice=AudioSlice(
            path="assets/audio_slices/s001.wav", start=0.0, end=3.0, head_handle=0.0
        ),
    )
    shot_staring = Shot(
        id="s002",
        index=1,
        start=3.0,
        end=6.0,
        num_frames=73,
        type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        setting="Main Stage",
        still_prompt="Quiet mood, staring into warm tungsten light across an open stage.",
        motion_prompt="Slow breath.",
        props=["gold_ring"],
        audio_slice=AudioSlice(
            path="assets/audio_slices/s002.wav", start=3.0, end=6.0, head_handle=0.0
        ),
    )
    manifest.shots = [shot_metallic, shot_staring]
    still_tpl = _make_template("still", ["reference_image", "set_image"])
    fake = FakeComfy(png=sample_png)
    with ComfyClient(
        project.config.comfy, transport=fake.transport(), sleep=lambda _: None
    ) as comfy:
        runner = ShotRunner(
            project,
            manifest,
            comfy,
            _gates(),
            RetryPolicy(project.config.retry, project.config.seed, llm=None),
            {"t2i": still_tpl, "still": still_tpl},
            RunBudget(10),
            max_concurrency=1,
        )
        assert runner._is_tight_object_insert(shot_metallic, shot_metallic.still_prompt) is True
        assert runner._is_tight_object_insert(shot_staring, shot_staring.still_prompt) is False


def _make_video_profile_template(
    name: str,
    *,
    require_audio: bool = False,
    accept_audio: bool = False,
    outputs_audio: bool = False,
) -> WorkflowTemplate:
    inputs: dict[str, list[dict[str, str]]] = {
        "positive_prompt": [{"node": "6", "field": "text"}],
        "negative_prompt": [{"node": "7", "field": "text"}],
        "image": [{"node": "1", "field": "image"}],
        "seed": [{"node": "3", "field": "seed"}],
        "width": [{"node": "5", "field": "width"}],
        "height": [{"node": "5", "field": "height"}],
        "num_frames": [{"node": "2", "field": "length"}],
    }
    required = ["positive_prompt", "image", "seed", "num_frames"]
    cap_inputs = ["single_still"]
    if accept_audio or require_audio:
        inputs["audio"] = [{"node": "4", "field": "audio"}]
        cap_inputs.append("audio_stem")
    if require_audio:
        required.append("audio")
    graph: dict[str, Any] = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "stub.png"}},
        "2": {"class_type": "Sampler", "inputs": {"length": 17}},
        "3": {"class_type": "KSampler", "inputs": {"seed": 0}},
        "4": {"class_type": "LoadAudio", "inputs": {"audio": "stub.wav"}},
        "5": {"class_type": "EmptyLatent", "inputs": {"width": 512, "height": 512}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "9": {"class_type": "SaveVideo", "inputs": {"images": ["2", 0]}},
    }
    bindings = WorkflowBindings.model_validate(
        {
            "workflow": "w.json",
            "inputs": inputs,
            "required": required,
            "output": {"node": "9", "extensions": [".mp4"]},
            "profile": {
                "id": name,
                "capabilities": {
                    "modality": "video",
                    "inputs": cap_inputs,
                    "outputs_audio": outputs_audio,
                },
            },
        }
    )
    return WorkflowTemplate(name, bindings, graph)


def test_non_audio_shot_never_escalates_or_locks_onto_audio_only_profile(
    project: Any, sample_png: bytes
) -> None:
    manifest, _ = _setup_ref_manifest(project, sample_png=sample_png)
    perf_shot = manifest.shots[0]
    perf_shot.type = ShotType.PERFORMANCE
    perf_shot.framing = Framing.MEDIUM
    perf_shot.still_prompt = "Medium shot of Elena standing in the jazz club."
    perf_shot.still.status = AssetStatus.PASSED
    still_path = project.asset_path(perf_shot, AssetKind.STILL, 1)
    _write_png(still_path)
    perf_shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path=project.rel(still_path),
            qc=QCReport(passed=True, score=0.95),
        )
    ]
    perf_shot.still.selected_attempt = 1

    # Seed historical bad state: a non-audio shot previously escalated to an audio-only profile
    # (lipsync_rescue) and had strategy_reset_through=0.
    perf_shot.video = AssetState(
        status=AssetStatus.PENDING,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="m1",
                path="assets/videos/s001_a01.mp4",
                profile_id="i2v",
                qc=QCReport(
                    passed=False,
                    score=0.4,
                    checks=[
                        CheckResult(
                            name="vision_character",
                            status=CheckStatus.FAILED,
                            hard=True,
                            detail="Character drift.",
                        )
                    ],
                ),
            ),
            Attempt(
                number=2,
                strategy=RetryStrategy.ESCALATE_PROFILE,
                seed=2,
                prompt="m2",
                path="assets/videos/s001_a02.mp4",
                profile_id="lipsync_rescue",
                qc=QCReport(
                    passed=False,
                    score=0.45,
                    checks=[
                        CheckResult(
                            name="vision_artifacts",
                            status=CheckStatus.FAILED,
                            hard=True,
                            detail="Lip deformation on silent shot.",
                        )
                    ],
                ),
            ),
        ],
    )

    templates = {
        "still": _make_template("still", ["reference_image", "set_image"]),
        "i2v": _make_video_profile_template("i2v"),
        "i2v_hero": _make_video_profile_template("i2v_hero"),
        "lipsync": _make_video_profile_template("lipsync", require_audio=True, outputs_audio=True),
        "lipsync_rescue": _make_video_profile_template(
            "lipsync_rescue", require_audio=True, outputs_audio=True
        ),
    }
    project.config.retry.profile_escalations = [
        ProfileEscalationRule(
            from_profile="*",
            on_failed_checks=["lipsync", "vision_character", "vision_artifacts", "vision_spec"],
            to_profiles=["lipsync_rescue"],
            min_failures=1,
        )
    ]
    router = ProfileRouter.from_templates(templates, project.config)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(
            project.config.comfy,
            transport=FakeComfy(png=sample_png, mp4=b"vid").transport(),
            sleep=lambda _: None,
        ),
        _gates(),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(10),
        router=router,
    )

    # 1. Effective audio requirement is False on performance shot.
    assert router.effective_requires_audio(perf_shot, AssetKind.VIDEO) is False
    assert router.is_audio_only_profile(router.profiles["lipsync_rescue"]) is True
    assert router.is_audio_only_profile(router.profiles["i2v"]) is False

    # 2. _resolve_profile MUST NOT stay locked onto historical lipsync_rescue escalation.
    resolved = runner._resolve_profile(perf_shot, AssetKind.VIDEO)
    assert resolved is not None and resolved.profile_id == "i2v"

    # 3. _available_escalation MUST skip audio-only lipsync_rescue on non-audio shots.
    assert runner._available_escalation(perf_shot, AssetKind.VIDEO, resolved) is None

    # 4. If a non-audio fallback profile follows an audio-only one, escalation picks it cleanly.
    project.config.retry.profile_escalations = [
        ProfileEscalationRule(
            from_profile="*",
            on_failed_checks=["lipsync", "vision_character", "vision_artifacts"],
            to_profiles=["lipsync_rescue", "i2v_hero"],
            min_failures=1,
        )
    ]
    assert runner._available_escalation(perf_shot, AssetKind.VIDEO, resolved) == "i2v_hero"

    # 5. A genuine LIPSYNC shot CAN still escalate to lipsync_rescue.
    ls_shot = perf_shot.model_copy(
        update={
            "id": "s002",
            "type": ShotType.LIPSYNC,
            "video": AssetState(
                status=AssetStatus.PENDING,
                attempts_allowed=4,
                attempts=[
                    Attempt(
                        number=1,
                        strategy=RetryStrategy.INITIAL,
                        seed=1,
                        prompt="m",
                        path="assets/videos/s002_a01.mp4",
                        profile_id="lipsync",
                        qc=QCReport(
                            passed=False,
                            score=0.3,
                            checks=[
                                CheckResult(
                                    name="lipsync",
                                    status=CheckStatus.FAILED,
                                    hard=True,
                                    detail="Out of sync.",
                                )
                            ],
                        ),
                    )
                ],
            ),
        }
    )
    ls_resolved = runner._resolve_profile(ls_shot, AssetKind.VIDEO)
    assert ls_resolved is not None and ls_resolved.profile_id == "lipsync"
    assert runner._available_escalation(ls_shot, AssetKind.VIDEO, ls_resolved) == "lipsync_rescue"


def test_explicit_override_and_strategy_reset_clear_historical_escalation_lock(
    project: Any, sample_png: bytes
) -> None:
    manifest, _ = _setup_ref_manifest(project, sample_png=sample_png)
    shot = manifest.shots[0]
    shot.type = ShotType.LIPSYNC
    shot.video = AssetState(
        status=AssetStatus.PENDING,
        attempts_allowed=6,
        strategy_reset_through=2,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="m1",
                path="a1.mp4",
                profile_id="lipsync",
                qc=QCReport(
                    passed=False,
                    score=0.3,
                    checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True)],
                ),
            ),
            Attempt(
                number=2,
                strategy=RetryStrategy.ESCALATE_PROFILE,
                seed=2,
                prompt="m2",
                path="a2.mp4",
                profile_id="lipsync_rescue",
                qc=QCReport(
                    passed=False,
                    score=0.4,
                    checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True)],
                ),
            ),
        ],
    )
    templates = {
        "still": _make_template("still", ["reference_image", "set_image"]),
        "i2v": _make_video_profile_template("i2v"),
        "lipsync": _make_video_profile_template("lipsync", require_audio=True, outputs_audio=True),
        "lipsync_rescue": _make_video_profile_template(
            "lipsync_rescue", require_audio=True, outputs_audio=True
        ),
    }
    project.config.retry.profile_escalations = [
        ProfileEscalationRule(
            from_profile="lipsync",
            on_failed_checks=["lipsync"],
            to_profiles=["lipsync_rescue"],
            min_failures=1,
        )
    ]
    router = ProfileRouter.from_templates(templates, project.config)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(
            project.config.comfy,
            transport=FakeComfy(png=sample_png, mp4=b"vid").transport(),
            sleep=lambda _: None,
        ),
        _gates(),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(10),
        router=router,
    )

    # Pre-reset ESCALATE_PROFILE does not lock post-reset resolution or pre-populate visited.
    resolved = runner._resolve_profile(shot, AssetKind.VIDEO)
    assert resolved is not None and resolved.profile_id == "lipsync"
    assert runner._available_escalation(shot, AssetKind.VIDEO, resolved) is None

    # Explicit per-shot video_profile_override wins even if an active escalation exists.
    shot.video.strategy_reset_through = 0
    shot.video_profile_override = "lipsync"
    resolved_override = runner._resolve_profile(shot, AssetKind.VIDEO)
    assert resolved_override is not None and resolved_override.profile_id == "lipsync"


@pytest.mark.parametrize("max_concurrency", [1, 2])
def test_recreate_motion_after_prior_infra_exhaustion_executes_new_attempt_on_non_audio_profile(
    project: Any, sample_png: bytes, monkeypatch: pytest.MonkeyPatch, max_concurrency: int
) -> None:
    manifest, _ = _setup_ref_manifest(project, sample_png=sample_png)
    shot = manifest.shots[0]
    shot.type = ShotType.PERFORMANCE
    shot.framing = Framing.MEDIUM
    shot.still_prompt = "Medium shot of Elena standing near the piano."
    shot.motion_prompt = "Slow camera push in while Elena turns toward the keys."
    shot.still.status = AssetStatus.PASSED
    still_path = project.asset_path(shot, AssetKind.STILL, 1)
    _write_png(still_path)
    shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path=project.rel(still_path),
            qc=QCReport(passed=True, score=0.95),
        )
    ]
    shot.still.selected_attempt = 1

    # Simulate shot s001 state after Co-Director "Recreate Motion":
    # 7 historical attempts (#1-#3 QC failures including a prior lipsync_rescue escalation,
    # #4-#7 transient infra errors), status reset to "pending", attempts_allowed bumped to 8,
    # and strategy_reset_through=0.
    qc_fail = QCReport(
        passed=False,
        score=0.4,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                detail="Motion mismatch.",
            )
        ],
    )
    shot.video = AssetState(
        status=AssetStatus.PENDING,
        attempts_allowed=8,
        strategy_reset_through=0,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="m1",
                path="assets/videos/s001_a01.mp4",
                profile_id="i2v",
                qc=qc_fail,
            ),
            Attempt(
                number=2,
                strategy=RetryStrategy.ESCALATE_PROFILE,
                seed=2,
                prompt="m2",
                path="assets/videos/s001_a02.mp4",
                profile_id="lipsync_rescue",
                qc=qc_fail,
            ),
            Attempt(
                number=3,
                strategy=RetryStrategy.REWRITE_PROMPT,
                seed=3,
                prompt="m3",
                path="assets/videos/s001_a03.mp4",
                profile_id="lipsync_rescue",
                qc=qc_fail,
            ),
            *[
                Attempt(
                    number=n,
                    strategy=RetryStrategy.ADJUST_PARAMS,
                    seed=n,
                    prompt="m4",
                    profile_id="lipsync_rescue",
                    error="RunPod worker crashed during execution",
                )
                for n in range(4, 8)
            ],
        ],
    )
    project.save_manifest(manifest)

    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(duration=3.0, width=512, height=512, fps=24.0, has_audio=False),
    )

    templates = {
        "still": _make_template("still", ["reference_image", "set_image"]),
        "i2v": _make_video_profile_template("i2v"),
        "lipsync": _make_video_profile_template("lipsync", require_audio=True, outputs_audio=True),
        "lipsync_rescue": _make_video_profile_template(
            "lipsync_rescue", require_audio=True, outputs_audio=True
        ),
    }
    project.config.retry.profile_escalations = [
        ProfileEscalationRule(
            from_profile="*",
            on_failed_checks=["lipsync", "vision_character", "vision_artifacts", "vision_spec"],
            to_profiles=["lipsync_rescue"],
            min_failures=1,
        )
    ]
    router = ProfileRouter.from_templates(templates, project.config)

    # First attempt of the recreated run hits 1 transient infra error, second succeeds!
    calls = 0

    class _RecreateComfy:
        def ping(self) -> dict[str, object]:
            return {"system": {}, "devices": []}

        def free_memory(self) -> None:
            return None

        def upload(self, path: Path) -> str:
            return f"uploaded_{path.name}"

        def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ComfyJobError("GET /view returned 503")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"mp4bytes")
            return destination

    runner = ShotRunner(
        project,
        manifest,
        _RecreateComfy(),  # type: ignore[arg-type]
        _gates(),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates,
        RunBudget(10),
        max_concurrency=max_concurrency,
        router=router,
    )
    runner.run([AssetKind.VIDEO], shot_ids=[shot.id])

    assert shot.video.status is AssetStatus.PASSED
    assert len(shot.video.attempts) == 9
    assert shot.video.attempts[7].error is not None
    assert shot.video.attempts[7].profile_id == "i2v"
    assert shot.video.attempts[8].error is None
    assert shot.video.attempts[8].profile_id == "i2v"
    assert shot.video_profile == "i2v"


def test_mix_audio_choreography_profile_stays_routable_while_vocal_lipsync_blocked() -> None:
    def _choreo_template() -> WorkflowTemplate:
        bindings = WorkflowBindings.model_validate(
            {
                "workflow": "w.json",
                "inputs": {
                    "positive_prompt": [{"node": "6", "field": "text"}],
                    "image": [{"node": "1", "field": "image"}],
                    "audio": [{"node": "4", "field": "audio"}],
                    "seed": [{"node": "3", "field": "seed"}],
                    "num_frames": [{"node": "2", "field": "length"}],
                },
                "required": ["positive_prompt", "image", "audio", "seed", "num_frames"],
                "output": {"node": "9", "extensions": [".mp4"]},
                "profile": {
                    "id": "dance_choreo",
                    "capabilities": {
                        "modality": "video",
                        "inputs": ["single_still", "audio_stem"],
                        "outputs_audio": False,
                        "audio_source": "mix",
                    },
                },
            }
        )
        return WorkflowTemplate("dance_choreo", bindings, {})

    templates = {
        "i2v": _make_video_profile_template("i2v"),
        "dance_choreo": _choreo_template(),
        "lipsync_rescue": _make_video_profile_template(
            "lipsync_rescue", require_audio=True, outputs_audio=True
        ),
    }
    routing = RoutingConfig(
        rules=[
            RoutingRuleConfig(modality="video", roles=["dance_sequence"], profile="dance_choreo"),
            RoutingRuleConfig(
                modality="video", roles=["high_energy_cut"], profile="lipsync_rescue"
            ),
            RoutingRuleConfig(modality="video", profile="i2v"),
        ]
    )
    router = ProfileRouter(
        ProfileRouter.from_templates(templates, ProjectConfig()).profiles,
        routing=routing,
        has_explicit_profiles=True,
    )
    dance_shot = Shot(
        id="s_dance",
        index=0,
        start=0.0,
        end=4.0,
        num_frames=97,
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        video_role=VideoRole.DANCE_SEQUENCE,
        audio_slice=AudioSlice(path="a.wav", start=0.0, end=4.0, head_handle=0.0),
    )
    perf_shot = Shot(
        id="s_perf",
        index=1,
        start=4.0,
        end=8.0,
        num_frames=97,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        video_role=VideoRole.HIGH_ENERGY_CUT,
        audio_slice=AudioSlice(path="a.wav", start=4.0, end=8.0, head_handle=0.0),
    )

    assert router.is_audio_only_profile(router.profiles["dance_choreo"]) is False
    assert router.is_audio_only_profile(router.profiles["lipsync_rescue"]) is True
    assert router.resolve(dance_shot, AssetKind.VIDEO).profile_id == "dance_choreo"
    assert router.resolve(perf_shot, AssetKind.VIDEO).profile_id == "i2v"
