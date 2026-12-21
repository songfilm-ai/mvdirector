# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for multi-member band/ensemble reference bindings in Still/Video runner."""

from __future__ import annotations

from pathlib import Path

from mvdirector.comfy.profiles import (
    ProfileCapabilities,
    ProfileMetadata,
    ResolutionSpec,
    ResolvedProfile,
)
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.config import VideoConfig
from mvdirector.generation.preflight import check_assets
from mvdirector.generation.runner import RunBudget, ShotRunner, resolve_still_size
from mvdirector.models import (
    DEFAULT_MAX_SIMULTANEOUS_MEMBERS,
    MAX_SIMULTANEOUS_MEMBERS,
    WIDE_ENSEMBLE_MIN_MEMBERS,
    WIDE_ENSEMBLE_STILL_SIZE,
    AssetKind,
    Attempt,
    Character,
    Framing,
    ReferenceSet,
    RetryStrategy,
    ShotType,
)
from mvdirector.planning.planner import _direct_shots, build_manifest


def _make_still_template(ref_params: list[str]) -> WorkflowTemplate:
    graph = {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "2": {"class_type": "KSampler", "inputs": {"seed": 1}},
        "9": {"class_type": "SaveImage", "inputs": {}},
    }
    inputs: dict[str, list[dict[str, str]]] = {
        "positive_prompt": [{"node": "1", "field": "text"}],
        "seed": [{"node": "2", "field": "seed"}],
    }
    for idx, param in enumerate(ref_params, start=10):
        node_id = str(idx)
        graph[node_id] = {"class_type": "LoadImage", "inputs": {"image": ""}}
        inputs[param] = [{"node": node_id, "field": "image"}]
    bindings = {
        "workflow": "stub.api.json",
        "inputs": inputs,
        "required": ["positive_prompt"],
        "output": {"node": "9", "extensions": [".png"]},
    }
    return WorkflowTemplate(
        name="still",
        graph=graph,
        bindings=WorkflowBindings.model_validate(bindings),
    )


def test_still_references_bind_three_band_members(project, analysis):
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    ref_dir = project.reference_dir
    ref_dir.mkdir(parents=True, exist_ok=True)

    chars: dict[str, Character] = {}
    for cid, role in (("lead", "Lead Singer"), ("guitarist", "Guitarist"), ("alto", "Alto")):
        sheet = ref_dir / f"{cid}_base_sheet.png"
        sheet.write_bytes(b"png")
        chars[cid] = Character(
            name=role,
            appearance=f"{role} appearance",
            references={"base": ReferenceSet(sheet=project.rel(sheet), panels={})},
        )
    manifest.characters = chars
    manifest.character = chars["lead"]

    shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    shot.characters = ["lead", "guitarist", "alto"]

    # Workflow accepting 3 character references binds all 3 in visible order
    tpl_3 = _make_still_template(["reference_image", "reference_image_2", "reference_image_3"])
    runner_3 = ShotRunner(
        project=project,
        manifest=manifest,
        comfy=None,  # type: ignore[arg-type]
        gates=None,  # type: ignore[arg-type]
        policy=None,  # type: ignore[arg-type]
        templates={"still": tpl_3},
        budget=RunBudget(limit=10),
    )
    refs_3 = runner_3._still_reference_paths(shot, plate=None)
    assert [name for name, _, _ in refs_3] == [
        "reference_image",
        "reference_image_2",
        "reference_image_3",
    ]
    assert [Path(p).name for _, _, p in refs_3] == [
        "lead_base_sheet.png",
        "guitarist_base_sheet.png",
        "alto_base_sheet.png",
    ]

    # Workflow accepting only 2 character references gracefully binds the first 2
    tpl_2 = _make_still_template(["reference_image", "reference_image_2"])
    runner_2 = ShotRunner(
        project=project,
        manifest=manifest,
        comfy=None,  # type: ignore[arg-type]
        gates=None,  # type: ignore[arg-type]
        policy=None,  # type: ignore[arg-type]
        templates={"still": tpl_2},
        budget=RunBudget(limit=10),
    )
    refs_2 = runner_2._still_reference_paths(shot, plate=None)
    assert [name for name, _, _ in refs_2] == ["reference_image", "reference_image_2"]

    # Missing secondary file on disk is skipped cleanly rather than raising FileNotFoundError
    (ref_dir / "guitarist_base_sheet.png").unlink()
    refs_missing = runner_3._still_reference_paths(shot, plate=None)
    assert [name for name, _, _ in refs_missing] == ["reference_image", "reference_image_3"]


def test_workflow_render_drops_unused_higher_band_reference_loaders() -> None:
    tpl = _make_still_template(
        ["reference_image", "reference_image_2", "reference_image_3", "reference_image_4"]
    )
    # Attach consumer links so we verify upstream links are also cleaned up.
    tpl._graph["9"]["inputs"] = {
        "ref1": ["10", 0],
        "ref2": ["11", 0],
        "ref3": ["12", 0],
        "ref4": ["13", 0],
    }

    solo_graph = tpl.render({"positive_prompt": "solo", "reference_image": "lead.png"})
    assert "10" in solo_graph
    assert "11" not in solo_graph
    assert "12" not in solo_graph
    assert "13" not in solo_graph
    assert solo_graph["9"]["inputs"] == {"ref1": ["10", 0]}

    trio_graph = tpl.render(
        {
            "positive_prompt": "trio",
            "reference_image": "lead.png",
            "reference_image_2": "g.png",
            "reference_image_3": "a.png",
        }
    )
    assert {"10", "11", "12"}.issubset(trio_graph)
    assert "13" not in trio_graph


def test_compose_still_prompt_numbers_three_plus_band_refs_and_plate(project, analysis) -> None:
    from mvdirector.planning import prompts

    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    chars: dict[str, Character] = {
        "lead": Character(name="Lead Singer", appearance="Lead look."),
        "guitarist": Character(name="Guitarist", appearance="Guitarist look."),
        "alto": Character(name="Alto", appearance="Alto look."),
    }
    manifest.characters = chars
    manifest.character = chars["lead"]
    shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    shot.characters = ["lead", "guitarist", "alto"]

    bound = ["reference_image", "reference_image_2", "reference_image_3", "set_image"]
    tagged = prompts.compose_still_prompt(
        manifest, shot, plate_attached=True, reference_notation="tags", bound_references=bound
    )
    assert "@image1 shows Lead Singer's appearance" in tagged
    assert "@image2 shows Guitarist's appearance" in tagged
    assert "@image3 shows Alto's appearance" in tagged
    assert "@image4 shows the location environment" in tagged

    prose = prompts.compose_still_prompt(
        manifest, shot, plate_attached=True, reference_notation="prose", bound_references=bound
    )
    assert "first reference image shows" not in prose
    assert "Picture 1 defines Lead Singer's appearance" in prose
    assert "Picture 2 defines Guitarist's appearance" in prose
    assert "Picture 3 defines Alto's appearance" in prose
    assert "Picture 4 defines the location environment" in prose

    # Sparse binding (member 2 has no ref, member 3 has ref): still labels Alto correctly.
    sparse = prompts.compose_still_prompt(
        manifest,
        shot,
        plate_attached=False,
        reference_notation="prose",
        bound_references=["reference_image", "reference_image_3"],
    )
    assert "second reference image shows" not in sparse
    assert "Picture 1 defines Lead Singer's appearance" in sparse
    assert "Picture 2 defines Alto's appearance" in sparse


def test_extra_reference_param_rejects_trailing_newline_and_unicode_digits() -> None:
    from mvdirector.comfy.workflow import is_optional_file_param

    for invalid in (
        "reference_image_0",
        "reference_image_1",
        "reference_image_2\n",
        "reference_image_٢",
    ):
        assert is_optional_file_param(invalid) is False
    assert is_optional_file_param("reference_image_2") is True


def _populate_band(project, manifest, count: int) -> list[str]:
    ref_dir = project.reference_dir
    ref_dir.mkdir(parents=True, exist_ok=True)
    chars: dict[str, Character] = {}
    ids: list[str] = []
    for idx in range(1, count + 1):
        cid = f"member_{idx}"
        ids.append(cid)
        sheet = ref_dir / f"{cid}_base_sheet.png"
        sheet.write_bytes(b"png")
        chars[cid] = Character(
            name=f"Member {idx}",
            appearance=f"Member {idx} look.",
            references={"base": ReferenceSet(sheet=project.rel(sheet), panels={})},
        )
    manifest.characters = chars
    manifest.character = chars[ids[0]]
    return ids


def test_resolve_still_size_enforces_1536x864_for_6_to_7_person_wide_shots(
    project, analysis
) -> None:
    assert DEFAULT_MAX_SIMULTANEOUS_MEMBERS == 5
    assert MAX_SIMULTANEOUS_MEMBERS == 7
    assert WIDE_ENSEMBLE_MIN_MEMBERS == 6
    assert WIDE_ENSEMBLE_STILL_SIZE == (1536, 864)

    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    ids = _populate_band(project, manifest, 7)
    shot = next(s for s in manifest.shots if s.type is ShotType.PERFORMANCE)
    shot.framing = Framing.WIDE
    if shot.spec is not None:
        shot.spec = shot.spec.model_copy(update={"framing": Framing.WIDE})

    flux_profile = ResolvedProfile(
        profile_id="multiref_edit",
        template=_make_still_template(
            ["reference_image", *(f"reference_image_{n}" for n in range(2, 8))]
        ),
        metadata=ProfileMetadata(
            id="multiref_edit",
            capabilities=ProfileCapabilities(modality="image", inputs={"multi_image_ref"}),
            resolution=ResolutionSpec(size_multiple=16, min_dim=512, max_long_edge=2048),
        ),
    )

    video_720 = VideoConfig(width=1280, height=720, draft_width=896, draft_height=512)

    # Up to 5 members stays at standard/draft resolution.
    shot.characters = ids[:5]
    assert resolve_still_size(shot, manifest, video_720, profile=flux_profile, draft=False) == (
        1280,
        720,
    )
    assert resolve_still_size(shot, manifest, video_720, profile=flux_profile, draft=True) == (
        896,
        512,
    )

    # 6 and 7 members in a wide shot enforce 1536x864 (including in draft mode).
    for n in (6, 7):
        shot.characters = ids[:n]
        assert resolve_still_size(shot, manifest, video_720, profile=flux_profile, draft=False) == (
            1536,
            864,
        )
        assert resolve_still_size(shot, manifest, video_720, profile=flux_profile, draft=True) == (
            1536,
            864,
        )

    # Non-wide framing does not trigger wide-shot override.
    shot.framing = Framing.MEDIUM
    if shot.spec is not None:
        shot.spec = shot.spec.model_copy(update={"framing": Framing.MEDIUM})
    assert resolve_still_size(shot, manifest, video_720, profile=flux_profile, draft=False) == (
        1280,
        720,
    )

    # Higher-than-1536x864 native resolution (1080p, snapped to profile mod-16) is preserved.
    shot.framing = Framing.WIDE
    if shot.spec is not None:
        shot.spec = shot.spec.model_copy(update={"framing": Framing.WIDE})
    video_1080 = VideoConfig(width=1920, height=1080)
    assert resolve_still_size(shot, manifest, video_1080, profile=flux_profile, draft=False) == (
        1920,
        1072,
    )

    # Portrait 9:16 enforces 864x1536.
    video_portrait = VideoConfig(width=720, height=1280, draft_width=512, draft_height=896)
    assert resolve_still_size(shot, manifest, video_portrait, profile=flux_profile, draft=True) == (
        864,
        1536,
    )

    # Square 1:1 scales proportionally without distorting aspect ratio.
    video_square = VideoConfig(width=1024, height=1024)
    assert resolve_still_size(shot, manifest, video_square, profile=flux_profile, draft=False) == (
        1536,
        1536,
    )

    # B-roll wide shots are unaffected even with a 7-member cast.
    shot.type = ShotType.BROLL
    assert resolve_still_size(shot, manifest, video_720, profile=flux_profile, draft=False) == (
        1280,
        720,
    )


def test_runner_caps_simultaneous_refs_at_7_and_passes_1536x864_to_comfy_and_qc(
    project, analysis, tmp_path: Path
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    ids = _populate_band(project, manifest, 9)
    shot = next(s for s in manifest.shots if s.type is ShotType.PERFORMANCE)
    shot.framing = Framing.WIDE
    if shot.spec is not None:
        shot.spec = shot.spec.model_copy(update={"framing": Framing.WIDE})
    shot.characters = ids  # 9 members exceeds hard ceiling of 7

    ref_slots = ["reference_image", *(f"reference_image_{n}" for n in range(2, 10))]
    tpl = _make_still_template(ref_slots)
    tpl._graph["3"] = {"class_type": "EmptyLatentImage", "inputs": {"width": 1280, "height": 720}}
    tpl.bindings.inputs["width"] = [type(tpl.bindings.inputs["seed"][0])(node="3", field="width")]
    tpl.bindings.inputs["height"] = [type(tpl.bindings.inputs["seed"][0])(node="3", field="height")]

    submitted_graphs: list[dict] = []
    qc_expected_sizes: list[tuple[int, int] | None] = []

    class _FakeComfy:
        def upload(self, path: Path) -> str:
            return path.name

    class _FakeImageQC:
        def evaluate(self, path, shot, manifest, identity, **kwargs):
            qc_expected_sizes.append(kwargs.get("expected_size"))
            return None

    class _FakeGates:
        image = _FakeImageQC()
        face_analyzer = None

    runner = ShotRunner(
        project=project,
        manifest=manifest,
        comfy=_FakeComfy(),  # type: ignore[arg-type]
        gates=_FakeGates(),  # type: ignore[arg-type]
        policy=None,  # type: ignore[arg-type]
        templates={"still": tpl},
        budget=RunBudget(limit=10),
    )

    # Binding caps at 7 simultaneous references even if template exposes 9 slots.
    refs = runner._still_reference_paths(shot, plate=None)
    assert len(refs) == MAX_SIMULTANEOUS_MEMBERS
    assert [name for name, _, _ in refs] == [
        "reference_image",
        "reference_image_2",
        "reference_image_3",
        "reference_image_4",
        "reference_image_5",
        "reference_image_6",
        "reference_image_7",
    ]

    # _generate_still passes width=1536, height=864 into the rendered graph.
    runner._run_comfy = lambda graph, output, dest, **kw: submitted_graphs.append(graph)  # type: ignore[method-assign]
    attempt = Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=42, prompt="wide band shot")
    runner._generate_still(shot, attempt, tmp_path / "out.png", refs, [])
    assert submitted_graphs[-1]["3"]["inputs"]["width"] == 1536
    assert submitted_graphs[-1]["3"]["inputs"]["height"] == 864

    # _check passes expected_size=(1536, 864) to ImageQC even when not in draft mode.
    runner._check(shot, AssetKind.STILL, tmp_path / "out.png")
    assert qc_expected_sizes == [(1536, 864)]


def test_preflight_blocks_over_7_simultaneous_but_allows_larger_collective_subgroups(
    project, analysis
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    ids = _populate_band(project, manifest, 9)
    singer_shots = [s for s in manifest.shots if s.type.shows_singer]
    assert len(singer_shots) >= 2

    # 9-member collective cut into subgroups of <=5 members per shot passes preflight.
    for idx, s in enumerate(singer_shots):
        subgroup = ids[:5] if idx % 2 == 0 else ids[4:9]
        s.character = subgroup[0]
        s.characters = subgroup
    tpl = _make_still_template(["reference_image", *(f"reference_image_{n}" for n in range(2, 8))])
    ok_res = check_assets(project, manifest, {"still": tpl})
    assert not any("simultaneous characters" in p for p in ok_res.problems)

    # Putting 8 members into a single shot fails preflight.
    singer_shots[0].characters = ids[:8]
    bad_res = check_assets(project, manifest, {"still": tpl})
    assert any("exceeding the hard ceiling of 7" in p for p in bad_res.problems)


def test_planner_caps_simultaneous_members_at_7_and_promotes_6_to_7_to_wide(
    project, analysis
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    ids = _populate_band(project, manifest, 9)
    perf_shot = next(s for s in manifest.shots if s.type is ShotType.PERFORMANCE)
    perf_shot.setting = (
        manifest.visual_bible.settings[0].name if manifest.visual_bible.settings else ""
    )

    class _FakeLLM:
        supports_audio = False

        def complete_json(self, *, system, content, schema):
            items = []
            for s in manifest.shots:
                if s.id == perf_shot.id:
                    items.append(
                        {
                            "id": s.id,
                            "type": "performance",
                            "framing": "medium",
                            "setting": perf_shot.setting,
                            "character": ids[0],
                            "characters": ids,  # 9 members
                            "still_prompt": "All nine band members performing together on stage.",
                            "motion_prompt": "Slow dolly across the band.",
                        }
                    )
                else:
                    items.append(
                        {
                            "id": s.id,
                            "type": s.type.value,
                            "framing": s.framing.value,
                            "setting": perf_shot.setting,
                            "character": ids[0] if s.type.shows_singer else None,
                            "characters": [ids[0]] if s.type.shows_singer else [],
                            "still_prompt": "Lead performer on stage."
                            if s.type.shows_singer
                            else "Empty stage lights.",
                            "motion_prompt": "Subtle camera hold.",
                        }
                    )
            return schema.model_validate({"shots": items})

    _direct_shots(
        manifest,
        project.config,
        _FakeLLM(),  # type: ignore[arg-type]
        analysis=analysis,
        style_text="style",
    )
    assert len(perf_shot.characters) == MAX_SIMULTANEOUS_MEMBERS
    assert perf_shot.framing is Framing.WIDE
    # Collective roster stays intact (all 9 members preserved).
    assert len(manifest.characters) == 9
