# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for preceding-shot lighting anchor pass-through on still generation (SF-20)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from mvdirector.comfy.workflow import (
    OPTIONAL_FILE_PARAMS,
    Binding,
    OutputSpec,
    WorkflowBindings,
    WorkflowTemplate,
    is_optional_file_param,
)
from mvdirector.config import ProjectConfig
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    ContinuityMode,
    Framing,
    Manifest,
    QCReport,
    ReferenceSet,
    RetryOverride,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning.renderer import (
    _ENV_REF_ROLES,
    render_still_prompt,
    still_ref_role_description,
)
from mvdirector.planning.resolver import ResolveContext, resolve_shot_intent
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import AttemptPlan, RetryPolicy


class _RecordingComfy:
    def __init__(self) -> None:
        self.uploads: list[Path] = []
        self.runs: list[tuple[dict[str, Any], Path]] = []

    def upload(self, path: Path) -> str:
        self.uploads.append(path)
        return f"up_{len(self.uploads)}_{path.name}"

    def run(
        self,
        graph: dict[str, Any],
        output: OutputSpec,
        destination: Path,
        *,
        job_timeout: float | None = None,
    ) -> Path:
        del output, job_timeout
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"png-bytes")
        self.runs.append((graph, destination))
        return destination

    def free_memory(self) -> None:
        pass


class _PassGate:
    def evaluate(self, path: Path, shot: Shot, *args: Any, **kwargs: Any) -> QCReport:
        del path, shot, args, kwargs
        return QCReport(passed=True, score=0.95, checks=[])


def _make_gates() -> QualityGates:
    return QualityGates(
        image=_PassGate(),  # type: ignore[arg-type]
        video=_PassGate(),  # type: ignore[arg-type]
        face_analyzer=None,
    )


def _make_shot(
    shot_id: str,
    idx: int,
    *,
    section: str = "Chorus",
    setting: str = "Harbor Hall",
    is_flashback: bool = False,
    continuity: ContinuityMode = ContinuityMode.CUT,
    drop_plate: bool = False,
    anchor_asset_ids: list[str] | None = None,
    sketch_image: str | None = None,
    characters: list[str] | None = None,
    still_state: AssetState | None = None,
) -> Shot:
    start = float(idx * 3)
    return Shot(
        id=shot_id,
        index=idx,
        start=start,
        end=start + 3.0,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        section=section,
        setting=setting,
        is_flashback=is_flashback,
        continuity=continuity,
        anchor_asset_ids=anchor_asset_ids or [],
        sketch_image=sketch_image,
        character="lead",
        characters=characters if characters is not None else ["lead"],
        still_prompt="Performer stands under warm lantern light.",
        motion_prompt="Performer sways gently.",
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=start,
            end=start + 3.0,
            head_handle=0.0,
        ),
        num_frames=49,
        still=still_state
        or AssetState(
            attempts_allowed=1,
            retry_override=RetryOverride(drop_plate=True) if drop_plate else None,
        ),
        video=AssetState(attempts_allowed=1),
        spec=ShotSpec(
            framing=Framing.MEDIUM,
            still_scene="Performer stands under warm lantern light.",
            motion_action="Performer sways gently.",
        ),
    )


def _setup_project(
    tmp_path: Path,
    *,
    section_continuity_lock: bool = True,
    enforce_approved_anchors: bool = False,
) -> tuple[Project, str, str]:
    cfg = ProjectConfig()
    cfg.planning.section_continuity_lock = section_continuity_lock
    cfg.routing.enforce_approved_anchors = enforce_approved_anchors
    cfg.comfy.reference_notation = "tags"
    project = Project(tmp_path, cfg)

    lead_rel = "assets/reference/lead_front.png"
    lead_path = project.path(lead_rel)
    lead_path.parent.mkdir(parents=True, exist_ok=True)
    lead_path.write_bytes(b"lead-front")

    co_rel = "assets/reference/co_front.png"
    co_path = project.path(co_rel)
    co_path.write_bytes(b"co-front")

    plate_rel = "assets/plates/harbor_hall.png"
    plate_path = project.path(plate_rel)
    plate_path.parent.mkdir(parents=True, exist_ok=True)
    plate_path.write_bytes(b"plate-bytes")

    return project, lead_rel, plate_rel


def _make_manifest(
    shots: list[Shot],
    lead_rel: str,
    plate_rel: str,
    *,
    co_rel: str = "assets/reference/co_front.png",
) -> Manifest:
    lead = Character(
        name="Elena",
        appearance="Dark coat",
        wardrobe=[WardrobeState(id="base", description="Dark wool coat")],
        references={"base": ReferenceSet(panels={"front": lead_rel})},
    )
    co_star = Character(
        name="Marcus",
        appearance="Blue jacket",
        wardrobe=[WardrobeState(id="base", description="Blue canvas jacket")],
        references={"base": ReferenceSet(panels={"front": co_rel})},
    )
    return Manifest(
        title="Anchor Test",
        duration=float(max(1, len(shots)) * 3),
        fps=24,
        character=lead,
        characters={"lead": lead, "co_star": co_star},
        primary_character="lead",
        visual_bible=VisualBible(
            settings=[
                SetDesign(
                    name="Harbor Hall",
                    description="Stone hall with lanterns.",
                    plate=plate_rel,
                )
            ],
        ),
        shots=shots,
    )


def _make_autogrow_still_template(
    *,
    include_lighting_anchor: bool = False,
    include_grade_ref: bool = False,
    extra_ref_slots: tuple[int, ...] = (2, 3),
) -> WorkflowTemplate:
    inputs: dict[str, list[Binding]] = {
        "positive_prompt": [Binding(node="1", field="text")],
        "negative_prompt": [Binding(node="1", field="negative")],
        "seed": [Binding(node="2", field="seed")],
        "width": [Binding(node="2", field="width")],
        "height": [Binding(node="2", field="height")],
        "reference_image": [Binding(node="10", field="image")],
        "set_image": [Binding(node="12", field="image")],
    }
    graph: dict[str, Any] = {
        "1": {
            "class_type": "MultiImageTextEncode",
            "inputs": {
                "text": "",
                "negative": "",
                "images.image_1": ["10", 0],
                "images.image_2": ["12", 0],
            },
        },
        "2": {"class_type": "Sampler", "inputs": {"seed": 1, "width": 1024, "height": 576}},
        "10": {"class_type": "LoadImage", "inputs": {"image": "placeholder_lead.png"}},
        "12": {"class_type": "LoadImage", "inputs": {"image": "placeholder_set.png"}},
        "99": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
    }
    slot_idx = 2
    for ref_num in extra_ref_slots:
        slot_idx += 1
        node_id = str(10 + ref_num + 10)
        inputs[f"reference_image_{ref_num}"] = [Binding(node=node_id, field="image")]
        graph[node_id] = {
            "class_type": "LoadImage",
            "inputs": {"image": f"placeholder_ref_{ref_num}.png"},
        }
        graph["1"]["inputs"][f"images.image_{slot_idx}"] = [node_id, 0]

    if include_lighting_anchor:
        slot_idx += 1
        inputs["lighting_anchor_image"] = [Binding(node="40", field="image")]
        graph["40"] = {"class_type": "LoadImage", "inputs": {"image": "placeholder_anchor.png"}}
        graph["1"]["inputs"][f"images.image_{slot_idx}"] = ["40", 0]

    if include_grade_ref:
        slot_idx += 1
        inputs["grade_ref_image"] = [Binding(node="41", field="image")]
        graph["41"] = {"class_type": "LoadImage", "inputs": {"image": "placeholder_grade.png"}}
        graph["1"]["inputs"][f"images.image_{slot_idx}"] = ["41", 0]

    bindings = WorkflowBindings.model_validate(
        {
            "workflow": "still.json",
            "inputs": inputs,
            "required": ["positive_prompt", "seed"],
            "output": {"node": "99", "extensions": [".png"]},
        }
    )
    return WorkflowTemplate("still", bindings, graph)


def _make_runner(
    project: Project,
    manifest: Manifest,
    template: WorkflowTemplate,
    comfy: _RecordingComfy | None = None,
) -> tuple[ShotRunner, _RecordingComfy]:
    client = comfy or _RecordingComfy()
    templates = {"still": template, "t2i": template, "video": template}
    runner = ShotRunner(
        project,
        manifest,
        client,  # type: ignore[arg-type]
        _make_gates(),
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(10),
        max_concurrency=1,
    )
    return runner, client


def test_workflow_optional_file_param_and_renderer_role() -> None:
    assert "lighting_anchor_image" in OPTIONAL_FILE_PARAMS
    assert is_optional_file_param("lighting_anchor_image") is True
    desc = still_ref_role_description("lighting_anchor_image")
    assert desc is not None
    assert "lighting" in desc.lower()
    assert "color temperature" in desc.lower()
    assert "lighting_anchor_image" in _ENV_REF_ROLES

    tpl = _make_autogrow_still_template(include_lighting_anchor=True, extra_ref_slots=())
    rendered = tpl.render(
        {
            "positive_prompt": "hello",
            "negative_prompt": "",
            "seed": 42,
            "width": 1024,
            "height": 576,
            "reference_image": "lead.png",
            "set_image": "set.png",
        }
    )
    # Unused lighting_anchor_image loader node ("40") is cleanly pruned from the graph.
    assert "40" not in rendered

    # Renderer treats lighting_anchor_image as an environment ref, omitting backdrop warning.
    manifest = _make_manifest([_make_shot("s001", 0)], "a/lead.png", "a/set.png")
    res = resolve_shot_intent(
        manifest,
        manifest.shots[0],
        kind=AssetKind.STILL,
        context=ResolveContext(plate_attached=False, reference_attached=True),
    )
    prompt = render_still_prompt(
        res,
        bound_references=["reference_image", "lighting_anchor_image"],
        reference_notation="tags",
    )
    assert "@image2 shows the preceding shot's approved still" in prompt
    assert "not the reference backdrop" not in prompt


def test_lighting_anchor_inactive_when_section_continuity_lock_disabled(tmp_path: Path) -> None:
    project, lead_rel, plate_rel = _setup_project(tmp_path, section_continuity_lock=False)
    prev_rel = "assets/stills/s001_a01.png"
    prev_path = project.path(prev_rel)
    prev_path.parent.mkdir(parents=True, exist_ok=True)
    prev_path.write_bytes(b"s001-still")

    s1 = _make_shot(
        "s001",
        0,
        still_state=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path=prev_rel,
                )
            ],
        ),
    )
    s2 = _make_shot("s002", 1)
    manifest = _make_manifest([s1, s2], lead_rel, plate_rel)
    tpl = _make_autogrow_still_template(include_lighting_anchor=True)
    runner, comfy = _make_runner(project, manifest, tpl)

    assert runner._preceding_lighting_anchor_for(s2, tpl) is None
    runner.run([AssetKind.STILL], shot_ids=["s002"])
    assert prev_path not in comfy.uploads


def test_lighting_anchor_slot_precedence_and_target_avoidance(tmp_path: Path) -> None:
    project, lead_rel, plate_rel = _setup_project(tmp_path, section_continuity_lock=True)
    prev_rel = "assets/stills/s001_a01.png"
    prev_path = project.path(prev_rel)
    prev_path.parent.mkdir(parents=True, exist_ok=True)
    prev_path.write_bytes(b"s001-still")

    s1 = _make_shot(
        "s001",
        0,
        still_state=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path=prev_rel,
                )
            ],
        ),
    )
    s2 = _make_shot("s002", 1)
    manifest = _make_manifest([s1, s2], lead_rel, plate_rel)

    # 1. Prefers dedicated lighting_anchor_image over grade_ref_image and reference_image_2..10.
    tpl_all = _make_autogrow_still_template(
        include_lighting_anchor=True, include_grade_ref=True, extra_ref_slots=(2, 3)
    )
    runner_all, _ = _make_runner(project, manifest, tpl_all)
    assert runner_all._preceding_lighting_anchor_for(s2, tpl_all) == (
        "lighting_anchor_image",
        "lighting_anchor_image",
        prev_path,
    )

    # 2. Falls back to grade_ref_image when lighting_anchor_image is absent.
    tpl_grade = _make_autogrow_still_template(
        include_lighting_anchor=False, include_grade_ref=True, extra_ref_slots=(2, 3)
    )
    runner_grade, _ = _make_runner(project, manifest, tpl_grade)
    assert runner_grade._preceding_lighting_anchor_for(s2, tpl_grade) == (
        "grade_ref_image",
        "lighting_anchor_image",
        prev_path,
    )

    # 3. Falls back to first free reference_image_2..10, skipping occupied used_targets.
    tpl_refs = _make_autogrow_still_template(
        include_lighting_anchor=False, include_grade_ref=False, extra_ref_slots=(2, 3)
    )
    runner_refs, _ = _make_runner(project, manifest, tpl_refs)
    used_ref2 = runner_refs._targets_for_params(tpl_refs, ("reference_image_2",))
    assert runner_refs._preceding_lighting_anchor_for(s2, tpl_refs, used_targets=used_ref2) == (
        "reference_image_3",
        "lighting_anchor_image",
        prev_path,
    )

    # 4. Returns None when all candidate slots are already occupied.
    used_all = runner_refs._targets_for_params(tpl_refs, ("reference_image_2", "reference_image_3"))
    assert runner_refs._preceding_lighting_anchor_for(s2, tpl_refs, used_targets=used_all) is None


def test_lighting_anchor_skip_conditions(tmp_path: Path) -> None:
    project, lead_rel, plate_rel = _setup_project(tmp_path, section_continuity_lock=True)
    prev_rel = "assets/stills/s001_a01.png"
    prev_path = project.path(prev_rel)
    prev_path.parent.mkdir(parents=True, exist_ok=True)
    prev_path.write_bytes(b"s001-still")

    s1 = _make_shot(
        "s001",
        0,
        still_state=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path=prev_rel,
                )
            ],
        ),
    )
    s_flashback = _make_shot("s002", 1, is_flashback=True)
    s_continue = _make_shot("s003", 2, continuity=ContinuityMode.CONTINUE)
    s_drop_plate = _make_shot("s004", 3, drop_plate=True)
    s_anchored = _make_shot("s005", 4, anchor_asset_ids=["approved_hero_1"])
    s_plain = _make_shot("s006", 5)
    s_no_section = _make_shot("s007", 6, section="")

    manifest = _make_manifest(
        [s1, s_flashback, s_continue, s_drop_plate, s_anchored, s_plain, s_no_section],
        lead_rel,
        plate_rel,
    )
    tpl = _make_autogrow_still_template(include_lighting_anchor=True)
    runner, _ = _make_runner(project, manifest, tpl)

    assert runner._preceding_lighting_anchor_for(s_flashback, tpl) is None
    assert runner._preceding_lighting_anchor_for(s_continue, tpl) is None
    assert runner._preceding_lighting_anchor_for(s_drop_plate, tpl) is None
    assert runner._preceding_lighting_anchor_for(s_anchored, tpl) is None
    assert runner._preceding_lighting_anchor_for(s_no_section, tpl) is None
    assert runner._preceding_lighting_anchor_for(s_plain, tpl) == (
        "lighting_anchor_image",
        "lighting_anchor_image",
        prev_path,
    )

    # Global enforce_approved_anchors=True without per-shot anchor_asset_ids keeps pass-through.
    project.config.routing.enforce_approved_anchors = True
    assert runner._preceding_lighting_anchor_for(s_plain, tpl) == (
        "lighting_anchor_image",
        "lighting_anchor_image",
        prev_path,
    )
    assert runner._preceding_lighting_anchor_for(s_anchored, tpl) is None


def test_lighting_anchor_section_setting_flashback_approval_and_symlink_safety(
    tmp_path: Path,
) -> None:
    project, lead_rel, plate_rel = _setup_project(tmp_path, section_continuity_lock=True)
    outside_dir = tmp_path.parent / f"{tmp_path.name}_outside"
    outside_dir.mkdir(parents=True, exist_ok=True)
    outside_file = outside_dir / "secret.png"
    outside_file.write_bytes(b"outside")

    def _mk_still(rel: str, *, passed: bool = True, reviewer_approved: bool = False) -> AssetState:
        p = project.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(rel.encode("utf-8"))
        return AssetState(
            status=AssetStatus.PASSED if passed else AssetStatus.EXHAUSTED,
            reviewer_approved=reviewer_approved,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path=rel,
                )
            ],
        )

    s_verse1 = _make_shot(
        "s001",
        0,
        section="Verse 1",
        setting="Harbor Hall",
        still_state=_mk_still("assets/stills/s001_a01.png"),
    )
    s_chorus_anchor = _make_shot(
        "s002",
        1,
        section="Chorus: Lead",
        setting="Harbor Hall",
        still_state=_mk_still("assets/stills/s002_a01.png", passed=False, reviewer_approved=True),
    )
    s_chorus_other_room = _make_shot(
        "s003",
        2,
        section="Chorus: Lead",
        setting="Alley",
        still_state=_mk_still("assets/stills/s003_a01.png"),
    )
    s_chorus_flashback = _make_shot(
        "s004",
        3,
        section="Chorus: Lead",
        setting="Harbor Hall",
        is_flashback=True,
        still_state=_mk_still("assets/stills/s004_a01.png"),
    )
    # Symlink escaping project root should be safely ignored, falling back to s002.
    symlink_rel = "assets/stills/s005_a01.png"
    symlink_path = project.root / symlink_rel
    symlink_path.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(outside_file, symlink_path)
    s_chorus_escape = _make_shot(
        "s005",
        4,
        section="Chorus: Lead",
        setting="Harbor Hall",
        still_state=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path=symlink_rel,
                )
            ],
        ),
    )
    s_chorus_target = _make_shot("s006", 5, section="Chorus", setting="  harbor hall ")
    s_after_chorus_verse = _make_shot("s007", 6, section="Verse 1", setting="Harbor Hall")

    manifest = _make_manifest(
        [
            s_verse1,
            s_chorus_anchor,
            s_chorus_other_room,
            s_chorus_flashback,
            s_chorus_escape,
            s_chorus_target,
            s_after_chorus_verse,
        ],
        lead_rel,
        plate_rel,
    )
    tpl = _make_autogrow_still_template(include_lighting_anchor=True)
    runner, _ = _make_runner(project, manifest, tpl)

    # s006 skips s005 (symlink escape), s004 (flashback), s003 (different setting) and picks s002!
    assert runner._preceding_lighting_anchor_for(s_chorus_target, tpl) == (
        "lighting_anchor_image",
        "lighting_anchor_image",
        project.path("assets/stills/s002_a01.png"),
    )
    # s007 is Verse 1 separated by Chorus run -> break stops scan across intervening section.
    assert runner._preceding_lighting_anchor_for(s_after_chorus_verse, tpl) is None


def test_lighting_anchor_deduplicates_sketch_image_and_existing_paths(tmp_path: Path) -> None:
    project, lead_rel, plate_rel = _setup_project(tmp_path, section_continuity_lock=True)
    prev_rel = "assets/stills/s001_a01.png"
    prev_path = project.path(prev_rel)
    prev_path.parent.mkdir(parents=True, exist_ok=True)
    prev_path.write_bytes(b"s001-still")

    s1 = _make_shot(
        "s001",
        0,
        still_state=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path=prev_rel,
                )
            ],
        ),
    )
    # Enterprise SameRoomChainingStateStore may inject s001's still into shot.sketch_image.
    s2 = _make_shot("s002", 1, sketch_image=prev_rel)
    manifest = _make_manifest([s1, s2], lead_rel, plate_rel)
    tpl = _make_autogrow_still_template(include_lighting_anchor=True, extra_ref_slots=(2, 3))
    runner, comfy = _make_runner(project, manifest, tpl)

    # Direct helper dedup against existing_paths
    assert runner._preceding_lighting_anchor_for(s2, tpl, existing_paths={prev_path}) is None

    # End-to-end runner uploads prev_path only once (as sketch_binding), never twice.
    runner.run([AssetKind.STILL], shot_ids=["s002"])
    assert comfy.uploads.count(prev_path) == 1
    assert "40" not in comfy.runs[0][0]


def test_lighting_anchor_end_to_end_runner_autogrow_compaction_and_repair_skip(
    tmp_path: Path,
) -> None:
    project, lead_rel, plate_rel = _setup_project(tmp_path, section_continuity_lock=True)
    prev_rel = "assets/stills/s001_a01.png"
    prev_path = project.path(prev_rel)
    prev_path.parent.mkdir(parents=True, exist_ok=True)
    prev_path.write_bytes(b"s001-still")

    s1 = _make_shot(
        "s001",
        0,
        still_state=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path=prev_rel,
                )
            ],
        ),
    )
    # 1. Solo shot on workflow with reference_image_2 and reference_image_3:
    #    reference_image_2 ("22") receives the lighting anchor and unused reference_image_3 ("23")
    #    is pruned, leaving images.image_1..image_3 aligned 1:1 with bound_ref_roles.
    s2 = _make_shot("s002", 1, characters=["lead"])
    manifest = _make_manifest([s1, s2], lead_rel, plate_rel)
    tpl = _make_autogrow_still_template(
        include_lighting_anchor=False,
        include_grade_ref=False,
        extra_ref_slots=(2, 3),
    )
    runner, comfy = _make_runner(project, manifest, tpl)
    runner.run([AssetKind.STILL], shot_ids=["s002"])

    assert len(comfy.runs) == 1
    graph, _ = comfy.runs[0]
    assert "23" not in graph
    assert graph["1"]["inputs"]["images.image_1"] == ["10", 0]
    assert graph["1"]["inputs"]["images.image_2"] == ["12", 0]
    assert graph["1"]["inputs"]["images.image_3"] == ["22", 0]
    assert "s001_a01.png" in graph["22"]["inputs"]["image"]

    prompt_text = graph["1"]["inputs"]["text"]
    assert "@image1 shows Elena's appearance and wardrobe" in prompt_text
    assert "@image2 shows the location environment for the performers" in prompt_text
    assert (
        "@image3 shows the preceding shot's approved still for lighting, color temperature, "
        "and atmosphere continuity"
    ) in prompt_text

    # 2. Duo shot occupies reference_image_2 ("22") with co_star, so lighting anchor advances to
    #    reference_image_3 ("23") and bound_ref_roles + @image4 match autogrow images.image_4.
    s2_duo = _make_shot("s002_duo", 1, characters=["lead", "co_star"])
    manifest_duo = _make_manifest([s1, s2_duo], lead_rel, plate_rel)
    runner_duo, comfy_duo = _make_runner(project, manifest_duo, tpl)
    prepared_duo = runner_duo._prepare_attempt_render(
        s2_duo,
        AssetKind.STILL,
        AttemptPlan(number=1, strategy=RetryStrategy.INITIAL, seed=1),
    )
    assert prepared_duo.compiled is not None
    assert prepared_duo.compiled.bound_ref_roles == [
        "reference_image",
        "set_image",
        "reference_image_2",
        "lighting_anchor_image",
    ]
    runner_duo.run([AssetKind.STILL], shot_ids=["s002_duo"])
    duo_graph, _ = comfy_duo.runs[0]
    assert duo_graph["1"]["inputs"]["images.image_1"] == ["10", 0]
    assert duo_graph["1"]["inputs"]["images.image_2"] == ["12", 0]
    assert duo_graph["1"]["inputs"]["images.image_3"] == ["22", 0]
    assert duo_graph["1"]["inputs"]["images.image_4"] == ["23", 0]
    assert "s001_a01.png" in duo_graph["23"]["inputs"]["image"]
    assert "@image4 shows the preceding shot's approved still" in duo_graph["1"]["inputs"]["text"]

    # 3. REPAIR_STILL must NOT attach preceding lighting anchor.
    s3_src_rel = "assets/stills/s003_a01.png"
    s3_src_path = project.path(s3_src_rel)
    s3_src_path.write_bytes(b"s003-prev")
    s3_repair = _make_shot(
        "s003",
        2,
        still_state=AssetState(
            attempts_allowed=2,
            pending_strategy=RetryStrategy.REPAIR_STILL,
            repair_instruction="Fix hand grip",
            repair_source_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path=s3_src_rel,
                    qc=QCReport(passed=False, score=0.4, checks=[]),
                )
            ],
        ),
    )
    manifest2 = _make_manifest([s1, s3_repair], lead_rel, plate_rel)
    runner2, comfy2 = _make_runner(project, manifest2, tpl)
    prepared = runner2._prepare_attempt_render(
        s3_repair,
        AssetKind.STILL,
        AttemptPlan(number=2, strategy=RetryStrategy.REPAIR_STILL, seed=2),
        previous_attempt=s3_repair.still.attempts[0],
        repair_instruction="Fix hand grip",
        has_explicit_instruction=True,
    )
    assert all(role != "lighting_anchor_image" for _, role, _ in prepared.still_refs)
    assert len(comfy2.runs) == 0


def test_lighting_anchor_skips_corrupted_paths_and_flashback_section_transitions(
    tmp_path: Path,
) -> None:
    project, lead_rel, plate_rel = _setup_project(tmp_path, section_continuity_lock=True)

    def _mk_still(rel: str) -> AssetState:
        p = project.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(rel.encode("utf-8"))
        return AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path=rel,
                )
            ],
        )

    def _mk_raw_still(raw_path: str) -> AssetState:
        return AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path=raw_path,
                )
            ],
        )

    # Symlink loop + directory + NUL + absolute path + missing + ENAMETOOLONG component.
    stills_dir = project.root / "assets" / "stills"
    stills_dir.mkdir(parents=True, exist_ok=True)
    loop_a = stills_dir / "loop_a.png"
    loop_b = stills_dir / "loop_b.png"
    os.symlink(loop_b, loop_a)
    os.symlink(loop_a, loop_b)
    (stills_dir / "subdir").mkdir(exist_ok=True)

    s_valid = _make_shot(
        "s001",
        0,
        section="Chorus",
        setting="Harbor Hall",
        still_state=_mk_still("assets/stills/s001_a01.png"),
    )
    # Flashback in a different section must not break the surrounding Chorus run.
    s_flashback_other_sec = _make_shot(
        "s002",
        1,
        section="Bridge",
        setting="Alley",
        is_flashback=True,
        still_state=_mk_still("assets/stills/s002_a01.png"),
    )
    s_loop = _make_shot(
        "s003",
        2,
        section="Chorus",
        setting="Harbor Hall",
        still_state=_mk_raw_still("assets/stills/loop_a.png"),
    )
    s_nul = _make_shot(
        "s004",
        3,
        section="Chorus",
        setting="Harbor Hall",
        still_state=_mk_raw_still("assets/stills/\x00bad.png"),
    )
    s_abs = _make_shot(
        "s005",
        4,
        section="Chorus",
        setting="Harbor Hall",
        still_state=_mk_raw_still("/etc/passwd"),
    )
    s_dir = _make_shot(
        "s006",
        5,
        section="Chorus",
        setting="Harbor Hall",
        still_state=_mk_raw_still("assets/stills/subdir"),
    )
    s_missing = _make_shot(
        "s007",
        6,
        section="Chorus",
        setting="Harbor Hall",
        still_state=_mk_raw_still("assets/stills/missing.png"),
    )
    s_overlong = _make_shot(
        "s008",
        7,
        section="Chorus",
        setting="Harbor Hall",
        still_state=_mk_raw_still(f"assets/stills/{'x' * 5000}.png"),
    )
    s_target = _make_shot("s009", 8, section="Chorus", setting="Harbor Hall")

    manifest = _make_manifest(
        [
            s_valid,
            s_flashback_other_sec,
            s_loop,
            s_nul,
            s_abs,
            s_dir,
            s_missing,
            s_overlong,
            s_target,
        ],
        lead_rel,
        plate_rel,
    )
    tpl = _make_autogrow_still_template(include_lighting_anchor=True)
    runner, _ = _make_runner(project, manifest, tpl)

    assert runner._preceding_lighting_anchor_for(s_target, tpl) == (
        "lighting_anchor_image",
        "lighting_anchor_image",
        project.path("assets/stills/s001_a01.png"),
    )


def test_lighting_anchor_empty_setting_does_not_match_named_setting(tmp_path: Path) -> None:
    project, lead_rel, plate_rel = _setup_project(tmp_path, section_continuity_lock=True)
    prev_rel = "assets/stills/s001_a01.png"
    prev_path = project.path(prev_rel)
    prev_path.parent.mkdir(parents=True, exist_ok=True)
    prev_path.write_bytes(b"s001-still")

    s_named = _make_shot(
        "s001",
        0,
        section="Verse 1",
        setting="Harbor Hall",
        still_state=AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path=prev_rel,
                )
            ],
        ),
    )
    s_unset_setting = _make_shot("s002", 1, section="Verse 1", setting="")
    manifest = _make_manifest([s_named, s_unset_setting], lead_rel, plate_rel)
    tpl = _make_autogrow_still_template(include_lighting_anchor=True)
    runner, _ = _make_runner(project, manifest, tpl)

    assert runner._preceding_lighting_anchor_for(s_unset_setting, tpl) is None
