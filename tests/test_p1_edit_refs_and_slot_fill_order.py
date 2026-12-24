# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for PR-W2.1 (P1): 4-tier reference fill order and Edit Frame (REPAIR_STILL) references."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetStatus,
    Attempt,
    Character,
    Framing,
    PropDesign,
    QCReport,
    ReferenceSet,
    RetryStrategy,
    SetDesign,
    ShotType,
)
from mvdirector.planning.planner import build_manifest
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy
from tests.conftest import FakeComfy


class _AlwaysPassGate:
    def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
        del args, kwargs
        return QCReport(passed=True, score=0.95, checks=[])


def _write_png(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path, format="PNG")
    return path


def _make_aliased_10slot_template() -> WorkflowTemplate:
    """10-image autogrow template mirroring aliased lead-first face slots (480/479/478)."""
    graph: dict[str, Any] = {
        "2": {"class_type": "Sampler", "inputs": {"length": 0}},
        "4": {"class_type": "PromptNode", "inputs": {"text": ""}},
        "11": {"class_type": "SizeNode", "inputs": {"width": 1024, "height": 576}},
        "12": {"class_type": "SeedNode", "inputs": {"seed": 0}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["50", 0]}},
        "470": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "471": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "476": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "477": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "478": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "479": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "480": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "473": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "474": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "475": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "50": {
            "class_type": "MultiImageStillNode",
            "inputs": {
                "images.image0": ["470", 0],
                "images.image1": ["471", 0],
                "images.image2": ["476", 0],
                "images.image3": ["477", 0],
                "images.image4": ["478", 0],
                "images.image5": ["479", 0],
                "images.image6": ["480", 0],
                "images.image7": ["473", 0],
                "images.image8": ["474", 0],
                "images.image9": ["475", 0],
            },
        },
    }
    bindings = WorkflowBindings.model_validate(
        {
            "workflow": "aliased10.api.json",
            "inputs": {
                "positive_prompt": [{"node": "4", "field": "text"}],
                "seed": [{"node": "12", "field": "seed"}],
                "width": [{"node": "11", "field": "width"}],
                "height": [{"node": "11", "field": "height"}],
                "reference_image": [{"node": "470", "field": "image"}],
                "reference_image_2": [{"node": "471", "field": "image"}],
                "reference_image_3": [{"node": "476", "field": "image"}],
                "reference_image_4": [{"node": "477", "field": "image"}],
                "reference_image_5": [{"node": "478", "field": "image"}],
                "reference_image_6": [{"node": "479", "field": "image"}],
                "reference_image_7": [{"node": "480", "field": "image"}],
                # Lead-first aliased face slots sharing nodes 480/479/478 with bodies 7/6/5.
                "reference_face": [{"node": "480", "field": "image"}],
                "reference_image_2_face": [{"node": "479", "field": "image"}],
                "reference_image_3_face": [{"node": "478", "field": "image"}],
                "set_image": [{"node": "473", "field": "image"}],
                "prop_image": [{"node": "474", "field": "image"}],
                "prop_image_2": [{"node": "475", "field": "image"}],
            },
            "required": ["positive_prompt", "seed"],
            "output": {"node": "9", "extensions": [".png"]},
        }
    )
    return WorkflowTemplate("aliased10", bindings, graph)


def _seed_cast(project: Any, count: int) -> dict[str, Character]:
    names = ["Nadia", "Mateo", "Sora", "Kofi", "Elena", "Tariq", "Lina"]
    chars: dict[str, Character] = {}
    for idx in range(count):
        cid = f"c{idx + 1}"
        front = _write_png(project.path(f"assets/reference/{cid}_front.png"), (30 * idx, 60, 120))
        face = _write_png(project.path(f"assets/reference/{cid}_face.png"), (30 * idx, 160, 220))
        chars[cid] = Character(
            name=names[idx],
            appearance=f"Performer {names[idx]} in stage outfit #{idx + 1}",
            references={
                "base": ReferenceSet(
                    sheet=project.rel(front),
                    panels={"front": project.rel(front), "face": project.rel(face)},
                )
            },
        )
    return chars


def test_four_tier_fill_order_preserves_all_bodies_set_and_props_on_5_to_7_person_medium_shots(
    project: Any, analysis: Any, sample_png: bytes
) -> None:
    """5-, 6-, and 7-person medium shots bind ALL character bodies, set, and props before faces."""
    manifest = build_manifest(project.config, analysis, "lyrics", "cinematic live-action", llm=None)
    manifest.characters = _seed_cast(project, 7)
    manifest.character = manifest.characters["c1"]
    set_plate = _write_png(project.path("assets/plates/stage_hall.png"), (80, 120, 80))
    prop_mic = _write_png(project.path("assets/props/vintage_mic.png"), (180, 140, 40))
    manifest.visual_bible.settings = [
        SetDesign(name="Stage Hall", description="Warm stage hall", plate=project.rel(set_plate))
    ]
    manifest.visual_bible.props = [
        PropDesign(
            id="mic",
            name="Vintage Mic",
            description="Chrome condenser microphone",
            plate=project.rel(prop_mic),
        )
    ]

    tpl = _make_aliased_10slot_template()
    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=_AlwaysPassGate(), video=_AlwaysPassGate(), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": tpl, "still": tpl},
        RunBudget(10),
    )

    shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    shot.framing = Framing.MEDIUM
    shot.setting = "Stage Hall"
    shot.props = ["mic"]
    shot.still_prompt = "Group performs around the Vintage Mic under warm lights."
    shot.spec = None

    # 3-person shot: all 3 bodies + set + all 3 lead-first faces fit cleanly.
    shot.characters = ["c1", "c2", "c3"]
    refs_3 = runner._still_reference_paths(
        shot, set_plate, template=tpl, prop_refs=runner._prop_paths(shot)
    )
    params_3 = [p for p, _, _ in refs_3]
    assert set(params_3) == {
        "reference_image",
        "reference_image_2",
        "reference_image_3",
        "reference_face",
        "reference_image_2_face",
        "reference_image_3_face",
        "set_image",
    }

    # 5-person shot: ALL 5 bodies (including c5 on node 478!) win over c3 face (also 478);
    # c1 face (480) & c2 face (479) still fit in remaining unused slots!
    shot.characters = ["c1", "c2", "c3", "c4", "c5"]
    refs_5 = runner._still_reference_paths(
        shot, set_plate, template=tpl, prop_refs=runner._prop_paths(shot)
    )
    params_5 = [p for p, _, _ in refs_5]
    for body_slot in (
        "reference_image",
        "reference_image_2",
        "reference_image_3",
        "reference_image_4",
        "reference_image_5",
    ):
        assert body_slot in params_5
    assert "reference_face" in params_5
    assert "reference_image_2_face" in params_5
    assert "reference_image_3_face" not in params_5
    assert "set_image" in params_5

    # 6-person shot: ALL 6 bodies (470..479) win; only c1 lead face (480) stays bound.
    shot.characters = ["c1", "c2", "c3", "c4", "c5", "c6"]
    refs_6 = runner._still_reference_paths(
        shot, set_plate, template=tpl, prop_refs=runner._prop_paths(shot)
    )
    params_6 = [p for p, _, _ in refs_6]
    for i in range(2, 7):
        assert f"reference_image_{i}" in params_6
    assert "reference_face" in params_6
    assert "reference_image_2_face" not in params_6
    assert "reference_image_3_face" not in params_6

    # 7-person shot: ALL 7 bodies occupy 470..480; 0 faces displace any body.
    shot.characters = ["c1", "c2", "c3", "c4", "c5", "c6", "c7"]
    refs_7 = runner._still_reference_paths(
        shot, set_plate, template=tpl, prop_refs=runner._prop_paths(shot)
    )
    params_7 = [p for p, _, _ in refs_7]
    assert "reference_image" in params_7
    for i in range(2, 8):
        assert f"reference_image_{i}" in params_7
    assert "reference_face" not in params_7
    assert "reference_image_2_face" not in params_7
    assert "reference_image_3_face" not in params_7
    assert "set_image" in params_7


def test_four_tier_fill_order_reserves_prop_slot_before_aliased_face_panel(
    project: Any, analysis: Any, sample_png: bytes
) -> None:
    """When a prop slot aliases onto a face slot, Tier 3 props win over Tier 4 face panels."""
    manifest = build_manifest(project.config, analysis, "lyrics", "cinematic", llm=None)
    manifest.characters = _seed_cast(project, 2)
    manifest.character = manifest.characters["c1"]
    prop_key = _write_png(project.path("assets/props/brass_key.png"), (200, 180, 30))
    manifest.visual_bible.props = [
        PropDesign(
            id="key",
            name="Brass Key",
            description="Ornate brass key",
            plate=project.rel(prop_key),
        )
    ]

    graph = {
        "2": {"class_type": "Sampler", "inputs": {"length": 0}},
        "4": {"class_type": "PromptNode", "inputs": {"text": ""}},
        "12": {"class_type": "SeedNode", "inputs": {"seed": 0}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["50", 0]}},
        "10": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "11": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "12_img": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "50": {
            "class_type": "MultiImageStillNode",
            "inputs": {
                "images.image0": ["10", 0],
                "images.image1": ["11", 0],
                "images.image2": ["12_img", 0],
            },
        },
    }
    bindings = WorkflowBindings.model_validate(
        {
            "workflow": "prop_face_alias.api.json",
            "inputs": {
                "positive_prompt": [{"node": "4", "field": "text"}],
                "seed": [{"node": "12", "field": "seed"}],
                "reference_image": [{"node": "10", "field": "image"}],
                "reference_image_2": [{"node": "11", "field": "image"}],
                # Both prop_image and reference_face share node 12_img; prop MUST win!
                "prop_image": [{"node": "12_img", "field": "image"}],
                "reference_face": [{"node": "12_img", "field": "image"}],
                "reference_image_2_face": [{"node": "12_img", "field": "image"}],
            },
            "required": ["positive_prompt", "seed"],
            "output": {"node": "9", "extensions": [".png"]},
        }
    )
    tpl = WorkflowTemplate("prop_face_alias", bindings, graph)

    shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    shot.framing = Framing.MEDIUM
    shot.characters = ["c1", "c2"]
    shot.props = ["key"]
    shot.still_prompt = "Nadia hands the Brass Key to Mateo."
    shot.spec = None

    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=_AlwaysPassGate(), video=_AlwaysPassGate(), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": tpl, "still": tpl},
        RunBudget(10),
    )
    runner.run([AssetKind.STILL], shot_ids=[shot.id])
    assert "brass_key.png" in fake.upload_files
    assert "c1_face.png" not in fake.upload_files


def test_repair_still_preserves_char_set_prop_refs_and_syncs_image_indices(
    project: Any, analysis: Any, sample_png: bytes
) -> None:
    """REPAIR_STILL keeps repair_source in slot 1, attaches char/set/prop refs, syncs @imageN."""
    manifest = build_manifest(project.config, analysis, "lyrics", "cinematic", llm=None)
    manifest.characters = _seed_cast(project, 2)
    manifest.character = manifest.characters["c1"]
    set_plate = _write_png(project.path("assets/plates/loft.png"), (70, 90, 110))
    prop_lamp = _write_png(project.path("assets/props/amber_lamp.png"), (220, 150, 40))
    manifest.visual_bible.settings = [
        SetDesign(name="Loft", description="Brick loft", plate=project.rel(set_plate))
    ]
    manifest.visual_bible.props = [
        PropDesign(
            id="lamp",
            name="Amber Lamp",
            description="Warm glass table lamp",
            plate=project.rel(prop_lamp),
        )
    ]

    tpl = _make_aliased_10slot_template()
    project.config.comfy.reference_notation = "tags"

    shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    shot.framing = Framing.MEDIUM_CLOSE
    shot.setting = "Loft"
    shot.characters = ["c1", "c2"]
    shot.props = ["lamp"]
    shot.still_prompt = "Nadia and Mateo stand beside the Amber Lamp in the Loft."
    shot.spec = None

    prior_rel = f"assets/stills/{shot.id}_a1.png"
    _write_png(project.path(prior_rel), (10, 20, 30))
    shot.still.status = AssetStatus.PENDING
    shot.still.selected_attempt = 1
    shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=11,
            prompt="initial",
            path=prior_rel,
        )
    ]
    shot.still.pending_strategy = RetryStrategy.REPAIR_STILL
    shot.still.repair_instruction = "Fix Mateo's jacket collar and brighten the Amber Lamp."
    shot.still.attempts_allowed = 2

    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=_AlwaysPassGate(), video=_AlwaysPassGate(), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": tpl, "still": tpl, "still_edit": tpl},
        RunBudget(10),
    )

    runner.run([AssetKind.STILL], shot_ids=[shot.id])
    repaired = shot.still.attempts[-1]
    assert repaired.strategy is RetryStrategy.REPAIR_STILL

    # Repair source stays in slot 1 (470), while c1/c2 bodies, set plate, prop, and faces attach.
    # Assert EXACT upload count (7, no duplicate prop upload or phantom prop_image_2!).
    assert len(fake.upload_files) == 7
    assert fake.upload_files.count("amber_lamp.png") == 1
    uploaded = set(fake.upload_files)
    assert uploaded == {
        f"{shot.id}_a1.png",
        "c1_front.png",
        "c2_front.png",
        "loft.png",
        "amber_lamp.png",
        "c1_face.png",
        "c2_face.png",
    }
    # Assert rendered autogrow graph inputs map 1:1 with bound_ref_roles and @image1..@image7.
    queued_graph = fake.queued[0]
    loader_inputs = queued_graph["50"]["inputs"]
    assert sorted(loader_inputs.keys()) == [f"images.image{i}" for i in range(7)]
    assert "475" not in queued_graph  # prop_image_2 pruned, no phantom duplicate prop!

    # Prompt indices (@image1..@imageN) stay synchronized with compacted autogrow graph slot order:
    # 470=repair_source (@image1), 471=c1 body (@image2), 476=c2 body (@image3),
    # 479=c2 face (@image4), 480=c1 face (@image5), 473=set (@image6), 474=prop (@image7).
    prompt = repaired.prompt
    assert "@image1 shows the current rendered frame to edit" in prompt
    assert "@image2 shows Nadia's appearance and wardrobe" in prompt
    assert "@image3 shows Mateo's appearance and wardrobe" in prompt
    assert "@image4 shows Mateo's close-up facial features" in prompt
    assert "@image5 shows Nadia's close-up facial features" in prompt
    assert "@image6 shows the location environment" in prompt
    assert "@image7 shows the hero prop (Amber Lamp)" in prompt


def test_repair_still_edge_cases_max_chars_set_first_markup_fallback_and_single_slot(
    project: Any, analysis: Any, sample_png: bytes
) -> None:
    """Verify REPAIR_STILL under max_prompt_chars, set_first, autogrow markup, fallback wardrobe."""
    from mvdirector.models import WardrobeState

    manifest = build_manifest(project.config, analysis, "lyrics", "cinematic", llm=None)
    manifest.characters = _seed_cast(project, 2)
    # Add a custom wardrobe state with no dedicated locked sheet to verify fallback_wardrobe!
    manifest.characters["c1"].wardrobe = [
        WardrobeState(id="base", description="dark tailored suit"),
        WardrobeState(id="gala", description="silver sequined blazer"),
    ]
    manifest.character = manifest.characters["c1"]
    set_plate = _write_png(project.path("assets/plates/loft.png"), (70, 90, 110))
    prop_lamp = _write_png(project.path("assets/props/amber_lamp.png"), (220, 150, 40))
    manifest.visual_bible.settings = [
        SetDesign(name="Loft", description="Brick loft", plate=project.rel(set_plate))
    ]
    manifest.visual_bible.props = [
        PropDesign(
            id="lamp",
            name="Amber Lamp",
            description="Warm glass table lamp",
            plate=project.rel(prop_lamp),
        )
    ]

    tpl = _make_aliased_10slot_template()
    project.config.comfy.reference_notation = "tags"

    # 1. max_prompt_chars budget drops lowest-tier refs cleanly instead of slicing mid-legend,
    #    keeping uploaded slots and @image1..@imageN 1:1 synced, AND respects fallback_wardrobe.
    shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    shot.framing = Framing.MEDIUM_CLOSE
    shot.setting = "Loft"
    shot.wardrobe = "gala"
    shot.characters = ["c1", "c2"]
    shot.props = ["lamp"]
    shot.sketch_image = "assets/sketches/ignored_sketch.png"
    shot.sketch_guidance = "keep wide composition"
    _write_png(project.path(shot.sketch_image), (255, 255, 0))
    shot.still_prompt = "Nadia and Mateo beside the Amber Lamp in the Loft."
    shot.spec = None

    prior_rel = f"assets/stills/{shot.id}_a1.png"
    _write_png(project.path(prior_rel), (10, 20, 30))
    shot.still.status = AssetStatus.PENDING
    shot.still.selected_attempt = 1
    shot.still.attempts = [
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=11, prompt="init", path=prior_rel)
    ]
    shot.still.pending_strategy = RetryStrategy.REPAIR_STILL
    shot.still.repair_instruction = "Brighten the lamp glow slightly."
    shot.still.attempts_allowed = 2

    project.config.comfy.max_prompt_chars = 360
    fake_budget = FakeComfy(png=sample_png)
    runner_budget = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake_budget.transport(), sleep=lambda _: None),
        QualityGates(image=_AlwaysPassGate(), video=_AlwaysPassGate(), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": tpl, "still": tpl, "still_edit": tpl},
        RunBudget(10),
    )
    runner_budget.run([AssetKind.STILL], shot_ids=[shot.id])
    repaired_budget = shot.still.attempts[-1]
    assert len(repaired_budget.prompt) <= 360
    # Sketch image must NEVER be uploaded during REPAIR_STILL.
    assert "ignored_sketch.png" not in fake_budget.upload_files
    # Every uploaded slot in the compacted graph must have a matching @imageN tag (1:1 sync!).
    n_slots = len(fake_budget.queued[0]["50"]["inputs"])
    assert n_slots == len(fake_budget.upload_files)
    for idx in range(1, n_slots + 1):
        assert f"@image{idx}" in repaired_budget.prompt
    assert f"@image{n_slots + 1}" not in repaired_budget.prompt
    # Fallback wardrobe uses "face and hair (wearing the outfit described above)".
    if n_slots >= 2:
        assert "face and hair (wearing the outfit described above)" in repaired_budget.prompt

    # 2. slot_priority="set_first" template keeps repair_source in slot 1 (skips set_image!).
    project.config.comfy.max_prompt_chars = None
    sf_data = tpl.bindings.model_dump(mode="json")
    sf_data["slot_priority"] = "set_first"
    sf_data["inputs"]["set_image"] = [{"node": "469", "field": "image"}]
    set_first_bindings = WorkflowBindings.model_validate(sf_data)
    set_first_graph = {
        **tpl.graph,
        "469": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "50": {
            "class_type": "MultiRefSampler",
            "inputs": {
                "images.image0": ["469", 0],
                "images.image1": ["470", 0],
                "images.image2": ["471", 0],
                "images.image3": ["476", 0],
                "images.image4": ["474", 0],
                "prompt": "",
                "seed": 0,
            },
        },
    }
    set_first_tpl = WorkflowTemplate(
        name="set_first_edit", bindings=set_first_bindings, graph=set_first_graph
    )
    shot.still.status = AssetStatus.PENDING
    shot.still.pending_strategy = RetryStrategy.REPAIR_STILL
    shot.still.attempts_allowed = 3
    fake_sf = FakeComfy(png=sample_png)
    runner_sf = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake_sf.transport(), sleep=lambda _: None),
        QualityGates(image=_AlwaysPassGate(), video=_AlwaysPassGate(), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": set_first_tpl, "still": set_first_tpl, "still_edit": set_first_tpl},
        RunBudget(10),
    )
    runner_sf.run([AssetKind.STILL], shot_ids=[shot.id])
    assert "loft.png" not in fake_sf.upload_files
    assert fake_sf.queued[0]["50"]["inputs"]["images.image0"] == ["470", 0]

    # 3. Single-slot edit template emits no spurious legend and binds only repair_source.
    single_bindings = WorkflowBindings.model_validate(
        {
            "workflow": "single_edit.api.json",
            "inputs": {
                "positive_prompt": [{"node": "4", "field": "text"}],
                "seed": [{"node": "12", "field": "seed"}],
                "image": [{"node": "1", "field": "image"}],
            },
            "required": ["positive_prompt", "seed"],
            "output": {"node": "9", "extensions": [".png"]},
        }
    )
    single_graph = {
        "1": {"class_type": "LoadImage", "inputs": {"image": ""}},
        "4": {"class_type": "PromptNode", "inputs": {"text": ""}},
        "12": {"class_type": "SeedNode", "inputs": {"seed": 0}},
        "2": {"class_type": "SingleEdit", "inputs": {"image": ["1", 0], "length": 0}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
    }
    single_tpl = WorkflowTemplate(name="single_edit", bindings=single_bindings, graph=single_graph)
    shot.still.status = AssetStatus.PENDING
    shot.still.pending_strategy = RetryStrategy.REPAIR_STILL
    shot.still.attempts_allowed = 4
    fake_single = FakeComfy(png=sample_png)
    runner_single = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake_single.transport(), sleep=lambda _: None),
        QualityGates(image=_AlwaysPassGate(), video=_AlwaysPassGate(), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": single_tpl, "still": single_tpl, "still_edit": single_tpl},
        RunBudget(10),
    )
    runner_single.run([AssetKind.STILL], shot_ids=[shot.id])
    assert len(fake_single.upload_files) == 1
    assert "@image1" not in shot.still.attempts[-1].prompt

    # 4. Autogrow markup_image slot stays synchronized in prompt indices without shifting chars.
    markup_rel = "assets/stills/markup_overlay.png"
    _write_png(project.path(markup_rel), (255, 0, 0))
    mk_data = tpl.bindings.model_dump(mode="json")
    mk_data["inputs"]["markup_image"] = [{"node": "471", "field": "image"}]
    markup_bindings = WorkflowBindings.model_validate(mk_data)
    markup_tpl = WorkflowTemplate(
        name="markup_edit", bindings=markup_bindings, graph=dict(tpl.graph)
    )
    shot.still.status = AssetStatus.PENDING
    shot.still.pending_strategy = RetryStrategy.REPAIR_STILL
    shot.still.param_overrides = {"repair_markup": markup_rel}
    shot.still.attempts_allowed = 5
    fake_mk = FakeComfy(png=sample_png)
    runner_mk = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake_mk.transport(), sleep=lambda _: None),
        QualityGates(image=_AlwaysPassGate(), video=_AlwaysPassGate(), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": markup_tpl, "still": markup_tpl, "still_edit": markup_tpl},
        RunBudget(10),
    )
    runner_mk.run([AssetKind.STILL], shot_ids=[shot.id])
    mk_prompt = shot.still.attempts[-1].prompt
    assert fake_mk.upload_files.count("markup_overlay.png") == 1
    assert "@image2 shows the annotated edit markup" in mk_prompt
    n_mk_slots = len(fake_mk.queued[0]["50"]["inputs"])
    assert n_mk_slots == len(fake_mk.upload_files)
    for idx in range(1, n_mk_slots + 1):
        assert f"@image{idx}" in mk_prompt
    assert f"@image{n_mk_slots + 1}" not in mk_prompt

    # 5. Autogrow markup_image AFTER a droppable c1 slot + tight max_prompt_chars (350):
    #    after dropping c1/c2/set/props/faces, @image2 MUST describe markup_image (never stale c1).
    mk_after_data = tpl.bindings.model_dump(mode="json")
    mk_after_data["inputs"]["markup_image"] = [{"node": "476", "field": "image"}]
    mk_after_tpl = WorkflowTemplate(
        name="markup_after_c1",
        bindings=WorkflowBindings.model_validate(mk_after_data),
        graph=dict(tpl.graph),
    )
    project.config.comfy.max_prompt_chars = 350
    shot.still.status = AssetStatus.PENDING
    shot.still.pending_strategy = RetryStrategy.REPAIR_STILL
    shot.still.param_overrides = {"repair_markup": markup_rel}
    shot.still.attempts_allowed = 6
    fake_mk_tight = FakeComfy(png=sample_png)
    runner_mk_tight = ShotRunner(
        project,
        manifest,
        ComfyClient(
            project.config.comfy, transport=fake_mk_tight.transport(), sleep=lambda _: None
        ),
        QualityGates(image=_AlwaysPassGate(), video=_AlwaysPassGate(), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": mk_after_tpl, "still": mk_after_tpl, "still_edit": mk_after_tpl},
        RunBudget(10),
    )
    runner_mk_tight.run([AssetKind.STILL], shot_ids=[shot.id])
    tight_prompt = shot.still.attempts[-1].prompt
    assert len(tight_prompt) <= 350
    assert len(fake_mk_tight.upload_files) == 2
    assert "markup_overlay.png" in fake_mk_tight.upload_files
    assert "c1_front.png" not in fake_mk_tight.upload_files
    assert "@image1 shows the current rendered frame to edit" in tight_prompt
    assert "@image2 shows the annotated edit markup" in tight_prompt
    assert "@image3" not in tight_prompt
