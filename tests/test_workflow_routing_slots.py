# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for M3, M4, M6, and M7-hook workflow routing, slot priority, chunked upscale, and R2V."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

from mvdirector import media
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.workflow import (
    OPTIONAL_FILE_PARAMS,
    OutputSpec,
    WorkflowBindings,
    WorkflowTemplate,
    is_optional_file_param,
)
from mvdirector.config import ComfyConfig
from mvdirector.errors import ComfyJobError, ConfigError
from mvdirector.generation import draft_grid, preflight, upscale
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    Character,
    ContinuityMode,
    Framing,
    PropDesign,
    QCReport,
    ReferenceSet,
    RetryStrategy,
    ReviewDecision,
    SetDesign,
    ShotType,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.planning.planner import build_manifest
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy
from tests.conftest import WORKFLOW_GRAPH, FakeComfy, needs_ffmpeg
from tests.test_pipeline import ScriptedGate


def _write_png(path: Path, color: tuple[int, int, int] = (120, 140, 180)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path)
    return path


def _make_video_mp4(path: Path, *, duration: float = 3.0, with_audio: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s=160x96:r=24:d={duration:.2f}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration:.2f}"])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if with_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path


def _make_template(
    name: str,
    file_params: list[str],
    *,
    scalar_params: list[str] | None = None,
    slot_priority: str = "lead_first",
    job_timeout: float | None = None,
    min_chain_steps: int | None = None,
    single_pass_chain: bool = False,
    default_steps: int = 20,
    with_video_length: bool = False,
    required: list[str] | None = None,
    output_ext: str | None = None,
) -> WorkflowTemplate:
    ext = output_ext or (".mp4" if with_video_length else ".png")
    inputs: dict[str, list[dict[str, str]]] = {
        "positive_prompt": [{"node": "6", "field": "text"}],
        "negative_prompt": [{"node": "7", "field": "text"}],
        "seed": [{"node": "3", "field": "seed"}],
        "steps": [{"node": "3", "field": "steps"}],
        "width": [{"node": "5", "field": "width"}],
        "height": [{"node": "5", "field": "height"}],
    }
    graph: dict[str, Any] = {
        "2": {"class_type": "Sampler", "inputs": {"length": 25 if with_video_length else 0}},
        "3": {"class_type": "KSampler", "inputs": {"seed": 0, "steps": default_steps}},
        "5": {"class_type": "EmptyLatent", "inputs": {"width": 512, "height": 512}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "workflow_tag": name}},
    }
    if with_video_length:
        inputs["num_frames"] = [{"node": "2", "field": "length"}]
        inputs["fps"] = [{"node": "2", "field": "fps"}]
        graph["2"]["inputs"]["fps"] = 24
    for sp in scalar_params or []:
        inputs[sp] = [{"node": "2", "field": sp}]
        graph["2"]["inputs"][sp] = 0
    for idx, param in enumerate(file_params, start=10):
        nid = str(idx)
        cls_type = "LoadVideo" if "video" in param else "LoadImage"
        field = "audio" if param == "audio" else ("video" if "video" in param else "image")
        graph[nid] = {"class_type": cls_type, "inputs": {field: f"default_{param}"}}
        inputs[param] = [{"node": nid, "field": field}]
        graph["9"]["inputs"][f"link_{param}"] = [nid, 0]

    raw_bindings: dict[str, Any] = {
        "workflow": "w.json",
        "inputs": inputs,
        "required": required if required is not None else ["positive_prompt", "seed"],
        "output": {"node": "9", "extensions": [ext]},
        "slot_priority": slot_priority,
        "single_pass_chain": single_pass_chain,
    }
    if job_timeout is not None:
        raw_bindings["job_timeout"] = job_timeout
    if min_chain_steps is not None:
        raw_bindings["min_chain_steps"] = min_chain_steps
    bindings = WorkflowBindings.model_validate(raw_bindings)
    return WorkflowTemplate(name, bindings, graph)


class _TimeoutRecordingClient(ComfyClient):
    """ComfyClient subclass that records every job_timeout passed to run()."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.recorded_timeouts: list[float | None] = []

    def run(
        self,
        graph: dict[str, Any],
        output: OutputSpec,
        destination: Path,
        *,
        partial_execution_targets: list[str] | None = None,
        job_timeout: float | None = None,
    ) -> Path:
        self.recorded_timeouts.append(job_timeout)
        return super().run(
            graph,
            output,
            destination,
            partial_execution_targets=partial_execution_targets,
            job_timeout=job_timeout,
        )


class _ScoredGate:
    """Scripted QC gate returning explicit QCReports in sequence."""

    def __init__(self, reports: list[QCReport]) -> None:
        self._reports = list(reports)
        self._idx = 0

    def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
        rep = self._reports[min(self._idx, len(self._reports) - 1)]
        self._idx += 1
        return rep


# --------------------------------------------------------------------------- 1. workflow.py


def test_workflow_bindings_new_fields_and_optional_file_pruning() -> None:
    b = WorkflowBindings.model_validate(
        {
            "workflow": "w.json",
            "inputs": {},
            "job_timeout": 3600.0,
            "slot_priority": "set_first",
            "min_chain_steps": 12,
            "single_pass_chain": True,
        }
    )
    assert b.job_timeout == 3600.0
    assert b.slot_priority == "set_first"
    assert b.min_chain_steps == 12
    assert b.single_pass_chain is True

    for bad_timeout in (0, -10.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValidationError):
            WorkflowBindings.model_validate(
                {"workflow": "w.json", "inputs": {}, "job_timeout": bad_timeout}
            )
    for bad_steps in (0, -1, True, False):
        with pytest.raises(ValidationError):
            WorkflowBindings.model_validate(
                {"workflow": "w.json", "inputs": {}, "min_chain_steps": bad_steps}
            )
    with pytest.raises(ValidationError):
        WorkflowBindings.model_validate(
            {"workflow": "w.json", "inputs": {}, "slot_priority": "unknown"}
        )

    for name in (
        "grade_ref_image",
        "driving_video",
        "context_video",
        "set_spot_image",
        "mask_image",
        "reference_video_1",
        "reference_video_2",
        "reference_video_12",
        "keyframe_image_1",
        "keyframe_image_10",
    ):
        assert is_optional_file_param(name) is True
    for name in (
        "grade_ref_image",
        "driving_video",
        "context_video",
        "set_spot_image",
        "mask_image",
    ):
        assert name in OPTIONAL_FILE_PARAMS
    for bad_name in (
        "reference_video_0",
        "reference_video_1\n",
        "keyframe_image_0",
        "keyframe_image_1\n",
        "motion_speed",
        "lora_strength",
        "skip_inline_upscale",
    ):
        assert is_optional_file_param(bad_name) is False

    tpl = _make_template(
        "r2v",
        [
            "image",
            "grade_ref_image",
            "driving_video",
            "context_video",
            "set_spot_image",
            "mask_image",
            "reference_video_1",
            "reference_video_2",
            "keyframe_image_1",
            "keyframe_image_2",
        ],
        scalar_params=["motion_speed", "lora_strength", "skip_inline_upscale"],
        with_video_length=True,
    )
    rendered = tpl.render(
        {
            "positive_prompt": "walk",
            "seed": 1,
            "image": "start.png",
            "reference_video_1": "char1.mp4",
            "keyframe_image_1": "kf1.png",
            "motion_speed": 1.25,
            "lora_strength": 0.4,
            "skip_inline_upscale": True,
        }
    )
    # Bound loaders survive; unbound optional loaders are pruned.
    assert "10" in rendered  # image
    assert "16" in rendered  # reference_video_1
    assert "18" in rendered  # keyframe_image_1
    for pruned_id in ("11", "12", "13", "14", "15", "17", "19"):
        assert pruned_id not in rendered
    assert rendered["2"]["inputs"]["motion_speed"] == 1.25
    assert rendered["2"]["inputs"]["lora_strength"] == 0.4
    assert rendered["2"]["inputs"]["skip_inline_upscale"] is True


# --------------------------------------------------------------------------- 2. client.py


def test_comfy_client_per_workflow_job_timeout_override_and_validation(tmp_path: Path) -> None:
    polls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p_slow"})
        if request.url.path.startswith("/history/"):
            polls += 1
            if polls >= 5:
                return httpx.Response(
                    200,
                    json={
                        "p_slow": {
                            "status": {"status_str": "success", "completed": True},
                            "outputs": {"9": {"images": [{"filename": "ok.png"}]}},
                        }
                    },
                )
            return httpx.Response(200, json={})
        if request.url.path == "/view":
            return httpx.Response(200, content=b"PNG")
        return httpx.Response(200, json={})

    cfg = ComfyConfig(
        base_url="http://comfy.test",
        poll_interval=1.0,
        job_timeout=10.0,
        cleanup_after_download=False,
    )
    with ComfyClient(cfg, transport=httpx.MockTransport(handler), sleep=lambda _: None) as client:
        # Short override times out before poll 5 and reports the overridden timeout.
        with pytest.raises(ComfyJobError, match="timed out after 2s"):
            client.run(WORKFLOW_GRAPH, OutputSpec(node="9"), tmp_path / "a.png", job_timeout=2.0)

        # Longer override allows completion even when config.job_timeout is tiny.
        polls = 0
        cfg_tiny = ComfyConfig(
            base_url="http://comfy.test",
            poll_interval=1.0,
            job_timeout=1.0,
            cleanup_after_download=False,
        )
        with ComfyClient(
            cfg_tiny, transport=httpx.MockTransport(handler), sleep=lambda _: None
        ) as c2:
            out = c2.run(WORKFLOW_GRAPH, OutputSpec(node="9"), tmp_path / "b.png", job_timeout=20.0)
            assert out.read_bytes() == b"PNG"

        # Invalid job_timeout values fail fast with ConfigError.
        for bad in (0.0, -3.0, float("nan"), float("inf"), True):
            with pytest.raises(ConfigError, match="job_timeout"):
                client.wait("p_slow", job_timeout=bad)  # type: ignore[arg-type]
            with pytest.raises(ConfigError, match="job_timeout"):
                client.run(
                    WORKFLOW_GRAPH,
                    OutputSpec(node="9"),
                    tmp_path / "c.png",
                    job_timeout=bad,  # type: ignore[arg-type]
                )


# --------------------------------------------------------------------------- 3. M3 routing & speed


def test_split_video_routing_motion_speed_and_job_timeout(
    project, analysis, sample_png, sample_mp4
) -> None:
    project.config.planning.opening_seconds = 6.0
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)

    still_tpl = _make_template("still", ["reference_image"], job_timeout=111.0)
    t2i_tpl = _make_template("t2i", [], job_timeout=112.0)
    lipsync_tpl = _make_template(
        "lipsync",
        ["image", "audio"],
        scalar_params=["motion_speed"],
        with_video_length=True,
        job_timeout=222.0,
    )
    i2v_tpl = _make_template(
        "i2v",
        ["image"],
        scalar_params=["motion_speed"],
        with_video_length=True,
        job_timeout=333.0,
    )
    hero_no_audio = _make_template(
        "hero_video",
        ["image"],
        scalar_params=["motion_speed"],
        with_video_length=True,
        job_timeout=999.0,
    )
    hero_with_audio = _make_template(
        "hero_video",
        ["image", "audio"],
        scalar_params=["motion_speed"],
        with_video_length=True,
        job_timeout=888.0,
    )
    broll_tpl = _make_template(
        "broll_video",
        ["image"],
        scalar_params=["motion_speed"],
        with_video_length=True,
        job_timeout=444.0,
    )
    draft_no_audio = _make_template(
        "draft_video",
        ["image"],
        with_video_length=True,
        job_timeout=555.0,
    )
    draft_with_av = _make_template(
        "draft_video",
        ["image", "audio_video"],
        with_video_length=True,
        job_timeout=666.0,
    )

    # Set up shots covering every routing path.
    shots = manifest.shots
    opening_lipsync = shots[0].model_copy(
        update={"id": "s_open_lip", "start": 0.0, "end": 4.0, "type": ShotType.LIPSYNC}
    )
    hero_perf = shots[0].model_copy(
        update={
            "id": "s_hero_perf",
            "start": 10.0,
            "end": 14.0,
            "type": ShotType.PERFORMANCE,
            "workflow_class": "hero",
            "motion_speed": 1.35,
        }
    )
    broll_shot = shots[0].model_copy(
        update={"id": "s_broll", "start": 14.0, "end": 18.0, "type": ShotType.BROLL}
    )
    broll_tagged_perf = shots[0].model_copy(
        update={
            "id": "s_broll_tag",
            "start": 18.0,
            "end": 20.0,
            "type": ShotType.PERFORMANCE,
            "workflow_class": "broll",
        }
    )
    std_perf = shots[0].model_copy(
        update={"id": "s_std_perf", "start": 20.0, "end": 22.0, "type": ShotType.PERFORMANCE}
    )
    std_lipsync = shots[0].model_copy(
        update={"id": "s_std_lip", "start": 22.0, "end": 24.0, "type": ShotType.LIPSYNC}
    )
    manifest.shots = [
        opening_lipsync,
        hero_perf,
        broll_shot,
        broll_tagged_perf,
        std_perf,
        std_lipsync,
    ]
    for s in manifest.shots:
        still_p = project.asset_path(s, AssetKind.STILL, 1)
        still_p.parent.mkdir(parents=True, exist_ok=True)
        still_p.write_bytes(sample_png)
        s.still = AssetState(
            status=AssetStatus.PASSED,
            selected_attempt=1,
            attempts_allowed=4,
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="still",
                    path=project.rel(still_p),
                    qc=QCReport(passed=True, score=0.9),
                )
            ],
        )

    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    client = _TimeoutRecordingClient(
        project.config.comfy, transport=fake.transport(), sleep=lambda _: None
    )
    templates_no_audio_hero = {
        "t2i": t2i_tpl,
        "still": still_tpl,
        "lipsync": lipsync_tpl,
        "i2v": i2v_tpl,
        "hero_video": hero_no_audio,
        "broll_video": broll_tpl,
        "draft_video": draft_no_audio,
    }
    runner = ShotRunner(
        project,
        manifest,
        client,
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates_no_audio_hero,
        RunBudget(20),
        draft=False,
    )

    # Opening LIPSYNC must NOT use hero_video without audio -> falls back to lipsync.
    assert runner._video_template(opening_lipsync).name == "lipsync"
    # Hero PERFORMANCE uses hero_video.
    assert runner._video_template(hero_perf).name == "hero_video"
    # BROLL and workflow_class='broll' use broll_video.
    assert runner._video_template(broll_shot).name == "broll_video"
    assert runner._video_template(broll_tagged_perf).name == "broll_video"
    # Standard shots fall back to i2v / lipsync.
    assert runner._video_template(std_perf).name == "i2v"
    assert runner._video_template(std_lipsync).name == "lipsync"

    # Run hero_perf end-to-end and verify motion_speed + per-workflow job_timeout forwarding.
    runner.run([AssetKind.VIDEO], shot_ids=[hero_perf.id])
    assert fake.queued[0]["9"]["inputs"]["workflow_tag"] == "hero_video"
    assert fake.queued[0]["2"]["inputs"]["motion_speed"] == 1.35
    assert client.recorded_timeouts == [999.0]

    # When hero_video binds audio, opening LIPSYNC uses hero_video.
    runner._templates["hero_video"] = hero_with_audio
    assert runner._video_template(opening_lipsync).name == "hero_video"

    # Draft mode with draft_video lacking audio: PERFORMANCE -> draft_video, LIPSYNC -> lipsync.
    draft_runner = ShotRunner(
        project,
        manifest,
        client,
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        templates_no_audio_hero,
        RunBudget(20),
        draft=True,
    )
    assert draft_runner._video_template(hero_perf).name == "draft_video"
    assert draft_runner._video_template(std_lipsync).name == "lipsync"

    # Draft mode with draft_video binding audio_video: LIPSYNC -> draft_video.
    draft_runner._templates["draft_video"] = draft_with_av
    assert draft_runner._video_template(std_lipsync).name == "draft_video"


# --------------------------------------------------------------------------- 4. M4 set_first


def test_slot_priority_set_first_orders_slots_and_prompt_notes(
    project, analysis, sample_png
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    lead_front = _write_png(project.path("assets/reference/lead_front.png"))
    sec_front = _write_png(project.path("assets/reference/sec_front.png"))
    set_plate = _write_png(project.path("assets/plates/studio.png"))
    prop_img = _write_png(project.path("assets/props/watch.png"))

    manifest.characters = {
        "lead": Character(
            name="Aria",
            appearance="Tall singer",
            references={"base": ReferenceSet(sheet=project.rel(lead_front))},
        ),
        "duo": Character(
            name="Kai",
            appearance="Guitarist",
            references={"base": ReferenceSet(sheet=project.rel(sec_front))},
        ),
    }
    manifest.character = manifest.characters["lead"]
    manifest.visual_bible.settings = [
        SetDesign(name="Studio", description="Loft", plate=project.rel(set_plate))
    ]
    manifest.visual_bible.props = [
        PropDesign(
            id="watch",
            name="Pocket Watch",
            description="Brass",
            plate=project.rel(prop_img),
        )
    ]

    shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    shot.setting = "Studio"
    shot.characters = ["lead", "duo"]
    shot.props = ["watch"]
    shot.still_prompt = "Aria and Kai hold the Pocket Watch in the loft."

    still_tpl = _make_template(
        "still",
        ["set_image", "reference_image", "reference_image_2", "prop_image"],
        slot_priority="set_first",
    )
    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": still_tpl, "still": still_tpl},
        RunBudget(10),
    )

    # Prose notation: Picture 1 = location, Picture 2 = Aria, Picture 3 = Kai, Picture 4 = Watch.
    project.config.comfy.reference_notation = "prose"
    runner.run([AssetKind.STILL], shot_ids=[shot.id])
    prose_prompt = shot.still.attempts[0].prompt
    assert "The first reference image shows the location" in prose_prompt
    assert "The second reference image shows the singer" in prose_prompt
    assert "Picture 1 defines only the empty location" in prose_prompt
    assert "Picture 2 defines Aria's appearance" in prose_prompt
    assert "Picture 3 defines Kai's appearance" in prose_prompt
    assert "Picture 4 defines Pocket Watch's design" in prose_prompt

    # Tags notation: @image1 = location, @image2 = singer, @image3 = secondary, @image4 = prop.
    shot.still.reset(4)
    project.config.comfy.reference_notation = "tags"
    runner.run([AssetKind.STILL], shot_ids=[shot.id])
    tags_prompt = shot.still.attempts[-1].prompt
    assert "@image1 shows the location" in tags_prompt
    assert "@image2 shows the singer" in tags_prompt
    assert "@image3 shows the secondary performer" in tags_prompt
    assert "@image4 shows the hero prop (Pocket Watch)" in tags_prompt


# --------------------------------------------------------------------------- 5. M4 skin_fix


def test_skin_fix_pass_adopts_passing_and_rejects_regression_and_skips_broll_and_repair(
    project, analysis, sample_png
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    lead_front = _write_png(project.path("assets/reference/lead_front.png"))
    manifest.character.references["base"] = ReferenceSet(sheet=project.rel(lead_front))

    project.config.skin_fix.enabled = True
    project.config.skin_fix.strength_by_framing["close_up"] = 0.42

    still_tpl = _make_template("still", ["reference_image"], job_timeout=100.0)
    t2i_tpl = _make_template("t2i", [], job_timeout=100.0)
    skin_tpl = _make_template(
        "skin_fix",
        ["image"],
        scalar_params=["lora_strength"],
        job_timeout=777.0,
    )

    singer_shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    singer_shot.framing = Framing.CLOSE_UP
    broll_shot = next(s for s in manifest.shots if s.id != singer_shot.id)
    broll_shot.type = ShotType.BROLL

    # Case 1: skin_fix passes QC with score drop == 0.05 (exact boundary) -> ADOPTED.
    orig_bytes = b"ORIG_PNG_BYTES"
    fixed_bytes = b"FIXED_PNG_BYTES"
    payloads = [orig_bytes, fixed_bytes]
    call_idx = 0

    class _SeqFakeComfy(FakeComfy):
        def _handle(self, request: httpx.Request) -> httpx.Response:
            nonlocal call_idx
            if request.url.path == "/view":
                data = payloads[min(call_idx, len(payloads) - 1)]
                call_idx += 1
                return httpx.Response(200, content=data)
            return super()._handle(request)

    fake_adopt = _SeqFakeComfy(png=orig_bytes)
    client_adopt = _TimeoutRecordingClient(
        project.config.comfy, transport=fake_adopt.transport(), sleep=lambda _: None
    )
    runner_adopt = ShotRunner(
        project,
        manifest,
        client_adopt,
        QualityGates(
            image=_ScoredGate(
                [QCReport(passed=True, score=0.90), QCReport(passed=True, score=0.85)]
            ),
            video=ScriptedGate([True]),
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": t2i_tpl, "still": still_tpl, "skin_fix": skin_tpl},
        RunBudget(10),
    )
    runner_adopt.run([AssetKind.STILL], shot_ids=[singer_shot.id])
    assert len(fake_adopt.queued) == 2
    assert fake_adopt.queued[1]["9"]["inputs"]["workflow_tag"] == "skin_fix"
    assert fake_adopt.queued[1]["2"]["inputs"]["lora_strength"] == pytest.approx(0.42)
    assert client_adopt.recorded_timeouts == [100.0, 777.0]
    attempt = singer_shot.still.selected
    assert attempt is not None and attempt.path is not None
    assert project.path(attempt.path).read_bytes() == fixed_bytes
    assert attempt.qc is not None and attempt.qc.score == pytest.approx(0.85)
    assert attempt.params["skin_fix"] is True

    # Case 2: skin_fix regresses by > 0.05 (0.90 -> 0.80) -> REJECTED, original preserved!
    singer_shot.still.reset(4)
    call_idx = 0
    fake_reg = _SeqFakeComfy(png=orig_bytes)
    runner_reg = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake_reg.transport(), sleep=lambda _: None),
        QualityGates(
            image=_ScoredGate(
                [QCReport(passed=True, score=0.90), QCReport(passed=True, score=0.80)]
            ),
            video=ScriptedGate([True]),
            face_analyzer=None,
        ),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": t2i_tpl, "still": still_tpl, "skin_fix": skin_tpl},
        RunBudget(10),
    )
    runner_reg.run([AssetKind.STILL], shot_ids=[singer_shot.id])
    assert len(fake_reg.queued) == 2
    kept = singer_shot.still.selected
    assert kept is not None and kept.path is not None
    assert project.path(kept.path).read_bytes() == orig_bytes
    assert kept.qc is not None and kept.qc.score == pytest.approx(0.90)
    assert "skin_fix" not in kept.params

    # Case 3: B-roll shot skips skin_fix completely (only 1 ComfyUI job).
    fake_broll = FakeComfy(png=sample_png)
    runner_broll = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake_broll.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": t2i_tpl, "still": still_tpl, "skin_fix": skin_tpl},
        RunBudget(10),
    )
    runner_broll.run([AssetKind.STILL], shot_ids=[broll_shot.id])
    assert len(fake_broll.queued) == 1

    # Case 4: REPAIR_STILL skips skin_fix completely (only 1 ComfyUI job).
    singer_shot.still.reset(4)
    singer_shot.still.pending_strategy = RetryStrategy.REPAIR_STILL
    singer_shot.still.repair_instruction = "remove stray hair"
    singer_shot.still.repair_source_attempt = kept.number
    fake_rep = FakeComfy(png=sample_png)
    runner_rep = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake_rep.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": t2i_tpl, "still": still_tpl, "skin_fix": skin_tpl},
        RunBudget(10),
    )
    runner_rep.run([AssetKind.STILL], shot_ids=[singer_shot.id])
    assert len(fake_rep.queued) == 1

    # Case 5: skin_fix template without an 'image' binding returns early cleanly (1 ComfyUI job).
    singer_shot.still.reset(4)
    skin_no_image_tpl = _make_template("skin_fix", [], scalar_params=["lora_strength"])
    fake_no_img = FakeComfy(png=orig_bytes)
    runner_no_img = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake_no_img.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": t2i_tpl, "still": still_tpl, "skin_fix": skin_no_image_tpl},
        RunBudget(10),
    )
    runner_no_img.run([AssetKind.STILL], shot_ids=[singer_shot.id])
    assert len(fake_no_img.queued) == 1
    assert singer_shot.still.selected is not None
    assert "skin_fix" not in singer_shot.still.selected.params


# --------------------------------------------------------------------------- 6. M6 R2V + state


@needs_ffmpeg
def test_m6_simultaneous_r2v_bindings_spot_grade_driving_and_tags(
    project, analysis, sample_png
) -> None:
    project.config.comfy.reference_notation = "tags"
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)

    lead_front = _write_png(project.path("assets/reference/lead_front.png"))
    sec_front = _write_png(project.path("assets/reference/sec_front.png"))
    lead_vid = _make_video_mp4(project.path("assets/reference/lead_turn.mp4"), duration=1.0)
    sec_vid = _make_video_mp4(project.path("assets/reference/sec_turn.mp4"), duration=1.0)
    set_plate = _write_png(project.path("assets/plates/club.png"))
    spot_plate = _write_png(project.path("assets/plates/club_spot.png"))
    grade_ref = _write_png(project.path("inputs/grade_ref.png"))
    previz_vid = _make_video_mp4(project.path("assets/previz/s_previz.mp4"), duration=1.0)
    driving_vid = _make_video_mp4(project.path("assets/previz/s_drive.mp4"), duration=1.0)

    manifest.characters = {
        "lead": Character(
            name="Aria",
            appearance="Singer",
            references={
                "base": ReferenceSet(sheet=project.rel(lead_front), video=project.rel(lead_vid))
            },
        ),
        "duo": Character(
            name="Kai",
            appearance="Guitarist",
            references={
                "base": ReferenceSet(sheet=project.rel(sec_front), video=project.rel(sec_vid))
            },
        ),
    }
    manifest.character = manifest.characters["lead"]
    manifest.visual_bible.settings = [
        SetDesign(
            name="Club",
            description="Dark club",
            plate=project.rel(set_plate),
            spot_path=project.rel(spot_plate),
        )
    ]

    shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    shot.setting = "Club"
    shot.characters = ["lead", "duo"]
    shot.previz_video = project.rel(previz_vid)
    shot.driving_video = project.rel(driving_vid)

    still_tpl = _make_template("still", ["reference_image", "set_image", "set_spot_image"])
    r2v_tpl = _make_template(
        "lipsync",
        [
            "image",
            "reference_image",
            "set_image",
            "reference_image_2",
            "set_spot_image",
            "grade_ref_image",
            "audio_video",
            "reference_video_1",
            "reference_video_2",
            "previz_video",
            "driving_video",
        ],
        with_video_length=True,
    )

    fake = FakeComfy(png=sample_png, mp4=lead_vid.read_bytes())
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": still_tpl, "still": still_tpl, "lipsync": r2v_tpl, "i2v": r2v_tpl},
        RunBudget(10),
    )

    runner.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=[shot.id])

    # Still bound set_spot_image and emitted @image tag for it.
    assert "club_spot.png" in fake.upload_files
    still_prompt = shot.still.attempts[0].prompt
    assert "@image3 shows the spatial spot plate" in still_prompt

    # Video bound ALL image + video slots simultaneously and emitted ordered @imageN / @videoN tags.
    vid_graph = fake.queued[1]
    assert grade_ref.name in fake.upload_files
    assert "lead_turn.mp4" in fake.upload_files
    assert "sec_turn.mp4" in fake.upload_files
    assert "s_previz.mp4" in fake.upload_files
    retimed_name = f"{shot.id}_retimed.mp4"
    assert retimed_name in fake.upload_files
    retimed_idx = fake.upload_files.index(retimed_name)
    assert vid_graph["20"]["inputs"]["video"] == f"mvdirector/{fake.uploads[retimed_idx]}"
    assert driving_vid.exists()
    # Nodes 10..20 correspond to the 11 file_params declared in r2v_tpl; none should be pruned!
    for nid in [str(i) for i in range(10, 21)]:
        assert nid in vid_graph

    motion_prompt = shot.video.attempts[0].prompt
    assert "Animate starting from @image1." in motion_prompt
    assert "@image2 shows the singer" in motion_prompt
    assert "@image3 shows the location" in motion_prompt
    assert "@image4 shows the secondary performer" in motion_prompt
    assert "@image5 shows the spatial spot plate" in motion_prompt
    assert "@image6 shows the color grade reference" in motion_prompt
    assert "in time with the vocal in @video1" in motion_prompt
    assert "@video2 shows Aria's turnaround reference video" in motion_prompt
    assert "@video3 shows Kai's turnaround reference video" in motion_prompt
    assert "@video4 is the previz blocking video" in motion_prompt
    assert "@video5 is the driving motion video" in motion_prompt


@needs_ffmpeg
def test_m6_continue_context_video_drops_wide_set_and_enforces_chain_guardrails(
    project, analysis, sample_png
) -> None:
    project.config.video.continue_context_seconds = 1.0
    project.config.comfy.reference_notation = "tags"
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)

    lead_front = _write_png(project.path("assets/reference/lead_front.png"))
    set_plate = _write_png(project.path("assets/plates/hall.png"))
    spot_plate = _write_png(project.path("assets/plates/hall_spot.png"))
    manifest.character.references["base"] = ReferenceSet(sheet=project.rel(lead_front))
    manifest.visual_bible.settings = [
        SetDesign(
            name="Hall",
            description="Great hall",
            plate=project.rel(set_plate),
            spot_path=project.rel(spot_plate),
        )
    ]

    s1, s2 = manifest.shots[0], manifest.shots[1]
    s1.type = ShotType.PERFORMANCE
    s2.type = ShotType.PERFORMANCE
    s1.setting = "Hall"
    s2.setting = "Hall"
    s2.continuity = ContinuityMode.CONTINUE

    # Pre-seed s1's locked video clip (3s).
    s1_still = project.asset_path(s1, AssetKind.STILL, 1)
    _write_png(s1_still)
    s1.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="s1",
                path=project.rel(s1_still),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )
    s1_vid = _make_video_mp4(project.asset_path(s1, AssetKind.VIDEO, 1), duration=3.0)
    s1.video = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="s1v",
                path=project.rel(s1_vid),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )

    # Low default_steps=4 with min_chain_steps=12 and single_pass_chain=True.
    chain_tpl = _make_template(
        "i2v",
        ["image", "reference_image", "set_image", "set_spot_image", "context_video"],
        scalar_params=["skip_inline_upscale"],
        default_steps=4,
        min_chain_steps=12,
        single_pass_chain=True,
        with_video_length=True,
    )
    fake = FakeComfy(png=sample_png, mp4=s1_vid.read_bytes())
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": chain_tpl, "still": chain_tpl, "lipsync": chain_tpl, "i2v": chain_tpl},
        RunBudget(10),
    )

    runner.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=[s2.id])
    assert len(fake.queued) == 1
    vid_graph = fake.queued[0]

    # context_video (node 14) and set_spot_image (node 13) bound; wide set_image (node 12) pruned!
    assert "14" in vid_graph
    assert "13" in vid_graph
    assert "12" not in vid_graph
    assert "hall.png" not in fake.upload_files
    assert "hall_spot.png" in fake.upload_files
    # Latent-chain guardrails enforced!
    assert vid_graph["3"]["inputs"]["steps"] == 12
    assert vid_graph["2"]["inputs"]["skip_inline_upscale"] is True
    assert (
        "@video1 provides the preceding shot's trailing context video"
        in s2.video.attempts[0].prompt
    )

    # Verify default floor of 8 when min_chain_steps is None, and higher steps (20) are preserved.
    s2.video.reset(4)
    chain_tpl_default = _make_template(
        "i2v",
        ["image", "context_video"],
        default_steps=4,
        min_chain_steps=None,
        single_pass_chain=False,
        with_video_length=True,
    )
    runner._templates["i2v"] = chain_tpl_default
    runner.run([AssetKind.VIDEO], shot_ids=[s2.id])
    assert fake.queued[-1]["3"]["inputs"]["steps"] == 8

    s2.video.reset(4)
    s2.video.param_overrides["steps"] = 20
    runner.run([AssetKind.VIDEO], shot_ids=[s2.id])
    assert fake.queued[-1]["3"]["inputs"]["steps"] == 20


@needs_ffmpeg
def test_m6_base_turnaround_reuse_for_states_avoids_outfit_bleed(
    project, analysis, sample_png
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    base_sheet = _write_png(project.path("assets/reference/base_sheet.png"))
    state_sheet = _write_png(project.path("assets/reference/rain_sheet.png"))
    base_vid = _make_video_mp4(project.path("assets/reference/base_turn.mp4"), duration=1.0)
    state_vid = _make_video_mp4(project.path("assets/reference/rain_turn.mp4"), duration=1.0)

    manifest.character = Character(
        name="Kira",
        appearance="Silver ponytail",
        wardrobe=[
            WardrobeState(id="scifi", description="Black techwear"),
            WardrobeState(id="rain", description="Yellow raincoat"),
        ],
        references={
            "scifi": ReferenceSet(sheet=project.rel(base_sheet), video=project.rel(base_vid)),
            "rain": ReferenceSet(sheet=project.rel(state_sheet), video=None),
        },
    )

    shot = next(s for s in manifest.shots if s.type is ShotType.PERFORMANCE)
    shot.wardrobe = "rain"
    still_p = _write_png(project.asset_path(shot, AssetKind.STILL, 1))
    shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="s",
                path=project.rel(still_p),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )

    vid_tpl = _make_template("i2v", ["image", "reference_video"], with_video_length=True)
    # 1) reuse_base_turnaround_for_states=False: binds NO reference_video (no outfit bleed!).
    project.config.reference.reuse_base_turnaround_for_states = False
    fake1 = FakeComfy(png=sample_png, mp4=base_vid.read_bytes())
    runner1 = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake1.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": vid_tpl, "still": vid_tpl, "lipsync": vid_tpl, "i2v": vid_tpl},
        RunBudget(10),
    )
    runner1.run([AssetKind.VIDEO], shot_ids=[shot.id])
    assert "base_turn.mp4" not in fake1.upload_files
    assert "11" not in fake1.queued[0]  # reference_video pruned!

    # 2) reuse_base_turnaround_for_states=True: binds base video + appends facial-priority cue!
    shot.video.reset(4)
    project.config.reference.reuse_base_turnaround_for_states = True
    fake2 = FakeComfy(png=sample_png, mp4=base_vid.read_bytes())
    runner2 = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake2.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": vid_tpl, "still": vid_tpl, "lipsync": vid_tpl, "i2v": vid_tpl},
        RunBudget(10),
    )
    runner2.run([AssetKind.VIDEO], shot_ids=[shot.id])
    assert "base_turn.mp4" in fake2.upload_files
    assert "11" in fake2.queued[0]
    prompt2 = shot.video.attempts[-1].prompt
    assert "facial identity" in prompt2.lower()
    assert "state reference sheet" in prompt2.lower()

    # 3) When state HAS its own reference_video, use state video directly (no base reuse cue).
    shot.video.reset(4)
    manifest.character.references["rain"].video = project.rel(state_vid)
    fake3 = FakeComfy(png=sample_png, mp4=base_vid.read_bytes())
    runner3 = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake3.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": vid_tpl, "still": vid_tpl, "lipsync": vid_tpl, "i2v": vid_tpl},
        RunBudget(10),
    )
    runner3.run([AssetKind.VIDEO], shot_ids=[shot.id])
    assert "rain_turn.mp4" in fake3.upload_files
    assert "base_turn.mp4" not in fake3.upload_files
    assert "state reference sheet" not in shot.video.attempts[-1].prompt.lower()


# --------------------------------------------------------------------------- 7. M7 repair hooks


def test_m7_repair_mask_and_markup_binding_cleanup_and_path_validation(
    project, analysis, sample_png
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    orig_still = _write_png(project.asset_path(shot, AssetKind.STILL, 1))
    mask_file = _write_png(project.path("assets/stills/repair_mask.png"))
    markup_file = _write_png(project.path("assets/stills/repair_markup.png"))

    shot.still = AssetState(
        status=AssetStatus.PENDING,
        attempts_allowed=4,
        selected_attempt=None,
        pending_strategy=RetryStrategy.REPAIR_STILL,
        repair_instruction="fix left hand",
        repair_source_attempt=1,
        param_overrides={
            "repair_mask": project.rel(mask_file),
            "repair_markup": project.rel(markup_file),
        },
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="orig",
                path=project.rel(orig_still),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )

    # Template with reference_image + mask_image (no markup_image): markup replaces unmarked still!
    still_tpl = _make_template("still", ["reference_image", "mask_image"])
    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": still_tpl, "still": still_tpl},
        RunBudget(10),
    )
    runner.run([AssetKind.STILL], shot_ids=[shot.id])

    assert "repair_mask.png" in fake.upload_files
    assert "repair_markup.png" in fake.upload_files
    assert orig_still.name not in fake.upload_files
    assert "11" in fake.queued[0]  # mask_image bound
    assert "repair_mask" not in shot.still.param_overrides
    assert "repair_markup" not in shot.still.param_overrides

    # Template with explicit markup_image pairs BOTH clean source still AND markup_image!
    for base_slot in ("reference_image", "image"):
        shot.still.reset(4)
        shot.still.pending_strategy = RetryStrategy.REPAIR_STILL
        shot.still.repair_source_attempt = 1
        shot.still.param_overrides["repair_markup"] = project.rel(markup_file)
        tpl_markup = _make_template("still", [base_slot, "markup_image"])
        fake2 = FakeComfy(png=sample_png)
        runner2 = ShotRunner(
            project,
            manifest,
            ComfyClient(project.config.comfy, transport=fake2.transport(), sleep=lambda _: None),
            QualityGates(
                image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None
            ),
            RetryPolicy(project.config.retry, project.config.seed, llm=None),
            {"t2i": tpl_markup, "still": tpl_markup},
            RunBudget(10),
        )
        runner2.run([AssetKind.STILL], shot_ids=[shot.id])
        assert fake2.upload_files == ["repair_markup.png", orig_still.name]
        assert fake2.queued[0]["11"]["inputs"]["image"].endswith("upload_0")  # markup_image
        assert fake2.queued[0]["10"]["inputs"]["image"].endswith("upload_1")  # clean source still
        assert "repair_markup" not in shot.still.param_overrides

    # Path traversal in repair_mask / repair_markup is rejected with ConfigError.
    for bad_key, bad_val in (
        ("repair_mask", "../escape.png"),
        ("repair_markup", "/etc/passwd"),
    ):
        shot.still.reset(4)
        shot.still.pending_strategy = RetryStrategy.REPAIR_STILL
        shot.still.repair_source_attempt = 1
        shot.still.param_overrides[bad_key] = bad_val
        with pytest.raises(ConfigError):
            runner.run([AssetKind.STILL], shot_ids=[shot.id])
        assert bad_key not in shot.still.param_overrides


# --------------------------------------------------------------------------- 8. M4 chunked upscale


@needs_ffmpeg
def test_chunked_upscale_balanced_splits_audio_remux_timeout_and_cache_invalidation(
    project, analysis, sample_png
) -> None:
    project.config.review.mode = "strict"
    project.config.upscale.max_chunk_seconds = 4.0

    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = manifest.shots[0]
    still_p = _write_png(project.asset_path(shot, AssetKind.STILL, 1))
    shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="s",
                path=project.rel(still_p),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )
    # 9s clip with max_chunk_seconds=4.0 -> ceil(9/4)=3 balanced ~3.0s chunks (with audio!).
    src_vid = _make_video_mp4(
        project.asset_path(shot, AssetKind.VIDEO, 1), duration=9.0, with_audio=True
    )
    shot.video = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="motion",
                path=project.rel(src_vid),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )
    shot.review.decision = ReviewDecision.APPROVED

    # Build a fake ComfyUI that echoes back each uploaded chunk's MP4 (stripped of audio to prove
    # _concat_upscaled_chunks re-muxes original audio!).
    chunk_durations: list[float] = []
    echo_chunk = _make_video_mp4(project.path("assets/cache/echo_chunk.mp4"), duration=3.0)
    echo_bytes = echo_chunk.read_bytes()

    class _ChunkFakeComfy(FakeComfy):
        def _handle(self, request: httpx.Request) -> httpx.Response:
            return super()._handle(request)

    class _ChunkClient(_TimeoutRecordingClient):
        def upload(
            self,
            path: Path,
            subfolder: str | None = None,
            *,
            content_addressed: bool | None = None,
        ) -> str:
            if path.suffix == ".mp4":
                chunk_durations.append(media.probe(path).duration)
            return super().upload(path, subfolder=subfolder, content_addressed=content_addressed)

    upscale_tpl = _make_template(
        "upscale",
        ["video"],
        with_video_length=True,
        required=["video"],
        job_timeout=1234.0,
    )
    fake = _ChunkFakeComfy(mp4=echo_bytes)
    client = _ChunkClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)

    out = upscale.upscale_videos(project, manifest, client, upscale_tpl, shot_ids=[shot.id])
    assert len(out) == 1
    assert len(fake.queued) == 3  # 3 balanced chunks!
    assert all(2.5 <= d <= 3.5 for d in chunk_durations), chunk_durations
    assert client.recorded_timeouts == [1234.0, 1234.0, 1234.0]
    out_info = media.probe(out[0])
    assert out_info.has_audio is True
    assert out_info.fps == pytest.approx(24.0, abs=0.5)
    assert out_info.duration == pytest.approx(9.0, abs=0.5)
    key_4s = shot.video.upscaled_key

    # Same max_chunk_seconds=4.0 is idempotent (0 new ComfyUI jobs).
    out2 = upscale.upscale_videos(project, manifest, client, upscale_tpl, shot_ids=[shot.id])
    assert out2 == [] and len(fake.queued) == 3

    # Changing max_chunk_seconds invalidates upscaled_key and triggers re-upscale.
    project.config.upscale.max_chunk_seconds = 5.0
    out3 = upscale.upscale_videos(project, manifest, client, upscale_tpl, shot_ids=[shot.id])
    assert len(out3) == 1
    assert shot.video.upscaled_key != key_4s
    assert len(fake.queued) == 5  # 3 + 2 chunks (ceil(9/5) == 2)!


# --------------------------------------------------------------------------- 9. M6 draft_grid


@needs_ffmpeg
def test_draft_grid_binds_keyframe_image_slots_prunes_unused_and_forwards_timeout(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    # 4 shots in one Chorus section -> 2x2 sheet, 4 keyframes bound, slots 5..10 pruned.
    base = manifest.shots[0]
    manifest.shots = [
        base.model_copy(
            deep=True,
            update={
                "id": f"s{i + 1:03d}",
                "index": i,
                "start": float(i * 2),
                "end": float((i + 1) * 2),
                "section": "Chorus",
                "type": ShotType.PERFORMANCE,
            },
        )
        for i in range(4)
    ]
    for s in manifest.shots:
        s.audio_slice.start = s.start
        s.audio_slice.end = s.end
        s.audio_slice.head_handle = 0.0

    sheet_tpl = _make_template("t2i", [], job_timeout=321.0)
    kf_params = ["image", *(f"keyframe_image_{n}" for n in range(1, 11))]
    r2v_tpl = _make_template(
        "r2v",
        kf_params,
        with_video_length=True,
        required=["positive_prompt", "image", "seed"],
        job_timeout=654.0,
    )

    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    client = _TimeoutRecordingClient(
        project.config.comfy, transport=fake.transport(), sleep=lambda _: None
    )
    results = draft_grid.generate_section_sheet(
        project,
        manifest,
        client,
        {"t2i": sheet_tpl, "still": sheet_tpl, "r2v": r2v_tpl},
        section="Chorus",
        mode="both",
        draft=True,
    )
    assert len(results) == 1
    assert client.recorded_timeouts == [321.0, 654.0]
    r2v_graph = fake.queued[1]
    # Node 10 = image, nodes 11..14 = keyframe_image_1..4, nodes 15..20 = keyframe_image_5..10.
    for bound_id in ("10", "11", "12", "13", "14"):
        assert bound_id in r2v_graph
    for pruned_id in ("15", "16", "17", "18", "19", "20"):
        assert pruned_id not in r2v_graph


# --------------------------------------------------------------------------- 10. M3 preflight


def test_preflight_validates_optional_workflows_and_warns_missing_lipsync_audio(
    project, analysis
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    lead_front = _write_png(project.path("assets/reference/lead_front.png"))
    manifest.character.references["base"] = ReferenceSet(sheet=project.rel(lead_front))

    still_tpl = _make_template("still", ["reference_image"])
    lipsync_tpl = _make_template("lipsync", ["image", "audio"], with_video_length=True)
    i2v_tpl = _make_template("i2v", ["image"], with_video_length=True)
    hero_no_audio = _make_template("hero_video", ["image"], with_video_length=True)
    draft_no_audio = _make_template("draft_video", ["image"], with_video_length=True)
    broll_tpl = _make_template("broll_video", ["image"], with_video_length=True)
    skin_no_image = _make_template("skin_fix", [])
    plates_tpl = _make_template("plates_image", [])

    res = preflight.check_assets(
        project,
        manifest,
        {
            "still": still_tpl,
            "lipsync": lipsync_tpl,
            "i2v": i2v_tpl,
            "hero_video": hero_no_audio,
            "draft_video": draft_no_audio,
            "broll_video": broll_tpl,
            "skin_fix": skin_no_image,
            "plates_image": plates_tpl,
        },
    )
    assert any("hero_video" in w and "lipsync" in w for w in res.warnings)
    assert any("draft_video" in w and "lipsync" in w for w in res.warnings)
    assert any("skin_fix" in w and "image" in w for w in res.warnings)
    assert res.problems == []

    # When hero_video and draft_video bind audio/audio_video, no lipsync-fallback warnings appear.
    hero_with_audio = _make_template("hero_video", ["image", "audio"], with_video_length=True)
    draft_with_av = _make_template("draft_video", ["image", "audio_video"], with_video_length=True)
    skin_valid = _make_template("skin_fix", ["image"])
    res_clean = preflight.check_assets(
        project,
        manifest,
        {
            "still": still_tpl,
            "lipsync": lipsync_tpl,
            "i2v": i2v_tpl,
            "hero_video": hero_with_audio,
            "draft_video": draft_with_av,
            "broll_video": broll_tpl,
            "skin_fix": skin_valid,
            "plates_image": plates_tpl,
        },
    )
    assert not any("hero_video" in w or "draft_video" in w for w in res_clean.warnings)
    assert res_clean.problems == []

    # Broken optional workflow reports binding error in preflight.problems.
    broken_graph = json.loads(json.dumps(WORKFLOW_GRAPH))
    broken_bindings = WorkflowBindings.model_validate(
        {
            "workflow": "graph.api.json",
            "inputs": {"image": [{"node": "999", "field": "image"}]},
        }
    )
    broken_hero = WorkflowTemplate("hero_video", broken_bindings, broken_graph)
    res_broken = preflight.check_assets(
        project,
        manifest,
        {"still": still_tpl, "lipsync": lipsync_tpl, "i2v": i2v_tpl, "hero_video": broken_hero},
    )
    assert any("hero_video" in p and "999" in p for p in res_broken.problems)

    # skin_fix.enabled without loaded skin_fix workflow emits warning.
    project.config.skin_fix.enabled = True
    res_no_skin = preflight.check_assets(
        project,
        manifest,
        {"still": still_tpl, "lipsync": lipsync_tpl, "i2v": i2v_tpl},
    )
    assert any("skin_fix" in w for w in res_no_skin.warnings)


def test_driving_video_path_traversal_rejected(project, analysis) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = manifest.shots[0]
    r2v_tpl = _make_template("i2v", ["image", "driving_video"], with_video_length=True)
    fake = FakeComfy()
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": r2v_tpl, "still": r2v_tpl, "lipsync": r2v_tpl, "i2v": r2v_tpl},
        RunBudget(10),
    )
    # Bypass model validator via object.__setattr__ to verify runner boundary defense-in-depth.
    for bad in ("../escape.mp4", "/tmp/evil.mp4"):
        object.__setattr__(shot, "driving_video", bad)
        with pytest.raises(ConfigError):
            runner._driving_video_for(shot, r2v_tpl)


@needs_ffmpeg
def test_chunked_upscale_silent_clip_without_audio_stream(project, analysis, sample_png) -> None:
    project.config.review.mode = "strict"
    project.config.upscale.max_chunk_seconds = 2.0
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = manifest.shots[0]
    still_p = _write_png(project.asset_path(shot, AssetKind.STILL, 1))
    shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="s",
                path=project.rel(still_p),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )
    # 5s silent clip with max_chunk_seconds=2.0 -> 3 chunks, output remains silent.
    src_vid = _make_video_mp4(
        project.asset_path(shot, AssetKind.VIDEO, 1), duration=5.0, with_audio=False
    )
    shot.video = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="motion",
                path=project.rel(src_vid),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )
    shot.review.decision = ReviewDecision.APPROVED
    echo_chunk = _make_video_mp4(project.path("assets/cache/echo_silent.mp4"), duration=1.67)
    upscale_tpl = _make_template("upscale", ["video"], with_video_length=True, required=["video"])
    fake = FakeComfy(mp4=echo_chunk.read_bytes())
    client = ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)
    out = upscale.upscale_videos(project, manifest, client, upscale_tpl, shot_ids=[shot.id])
    assert len(out) == 1
    assert len(fake.queued) == 3
    out_info = media.probe(out[0])
    assert out_info.has_audio is False
    assert out_info.duration == pytest.approx(5.0, abs=0.5)
    # Silent chunk inputs must not leak temp-hashed copies into permanent project audio cache.
    audio_cache = project.path("assets/cache/audio")
    assert not audio_cache.exists() or not list(audio_cache.rglob("*.mp4"))


@needs_ffmpeg
def test_chunked_upscale_omits_audio_past_audio_slice_duration(
    project, analysis, sample_png
) -> None:
    project.config.review.mode = "strict"
    project.config.upscale.max_chunk_seconds = 2.0
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = manifest.shots[0]
    still_p = _write_png(project.asset_path(shot, AssetKind.STILL, 1))
    shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="s",
                path=project.rel(still_p),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )
    # 5s video split into 3 chunks (~1.67s each), but shot audio slice is only 2.0s long:
    # chunks 0 & 1 get sliced audio, chunk 2 (start ~3.33s) MUST omit audio instead of
    # falling back to the un-sliced shot.audio_slice.path from t=0.
    short_audio = project.path("assets/audio/short_slice.wav")
    short_audio.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.0",
            str(short_audio),
        ],
        check=True,
    )
    shot.audio_slice.path = project.rel(short_audio)
    src_vid = _make_video_mp4(
        project.asset_path(shot, AssetKind.VIDEO, 1), duration=5.0, with_audio=True
    )
    shot.video = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts_allowed=4,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="motion",
                path=project.rel(src_vid),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )
    shot.review.decision = ReviewDecision.APPROVED
    echo_chunk = _make_video_mp4(
        project.path("assets/cache/echo_short_audio.mp4"), duration=1.67, with_audio=True
    )
    upscale_tpl = _make_template(
        "upscale", ["video", "audio"], with_video_length=True, required=["video"]
    )
    fake = FakeComfy(mp4=echo_chunk.read_bytes())
    client = ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)
    out = upscale.upscale_videos(project, manifest, client, upscale_tpl, shot_ids=[shot.id])
    assert len(out) == 1
    assert len(fake.queued) == 3
    # Node "11" is the optional "audio" loader node from _make_template("upscale", ...).
    assert "11" in fake.queued[0]
    assert "11" in fake.queued[1]
    assert "11" not in fake.queued[2]
    assert short_audio.name not in fake.upload_files


def test_repair_still_preserves_mask_and_markup_across_transient_retry(
    project, analysis, sample_png
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    orig_still = _write_png(project.asset_path(shot, AssetKind.STILL, 1))
    mask_file = _write_png(project.path("assets/stills/transient_mask.png"))
    markup_file = _write_png(project.path("assets/stills/transient_markup.png"))

    shot.still = AssetState(
        status=AssetStatus.PENDING,
        attempts_allowed=4,
        selected_attempt=None,
        pending_strategy=RetryStrategy.REPAIR_STILL,
        repair_instruction="fix collar seam",
        repair_source_attempt=1,
        param_overrides={
            "repair_mask": project.rel(mask_file),
            "repair_markup": project.rel(markup_file),
        },
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="orig",
                path=project.rel(orig_still),
                qc=QCReport(passed=True, score=0.9),
            )
        ],
    )

    still_tpl = _make_template("still", ["reference_image", "mask_image", "markup_image"])
    fake = FakeComfy(png=sample_png)
    fake.fail_next_jobs = 1
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": still_tpl, "still": still_tpl},
        RunBudget(10),
    )
    runner.run([AssetKind.STILL], shot_ids=[shot.id])

    assert shot.still.status is AssetStatus.PASSED
    assert len(shot.still.attempts) == 3
    assert shot.still.attempts[1].error is not None
    assert shot.still.attempts[1].strategy is RetryStrategy.REPAIR_STILL
    assert shot.still.attempts[2].error is None
    assert shot.still.attempts[2].strategy is RetryStrategy.REPAIR_STILL
    # Both the errored attempt and the retry bound mask_image ("11") and markup_image ("12").
    assert len(fake.queued) == 2
    for graph in fake.queued:
        assert "11" in graph  # mask_image
        assert "12" in graph  # markup_image
    assert shot.still.attempts[2].params["repair_mask"] == project.rel(mask_file)
    assert shot.still.attempts[2].params["repair_markup"] == project.rel(markup_file)
    # Cleared once the repair succeeded.
    assert "repair_mask" not in shot.still.param_overrides
    assert "repair_markup" not in shot.still.param_overrides


def test_explicit_workflow_class_overrides_opening_and_broll_fallbacks(
    project, analysis, sample_png, sample_mp4
) -> None:
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    project.config.planning.opening_seconds = 10.0
    opening_shot = manifest.shots[0]
    opening_shot.start = 0.0
    opening_shot.end = 3.0
    opening_shot.type = ShotType.PERFORMANCE

    broll_shot = manifest.shots[1]
    broll_shot.start = 20.0
    broll_shot.end = 24.0
    broll_shot.type = ShotType.BROLL

    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {
            "t2i": _make_template("t2i", []),
            "still": _make_template("still", ["reference_image"]),
            "lipsync": _make_template("lipsync", ["image", "audio"], with_video_length=True),
            "i2v": _make_template("i2v", ["image"], with_video_length=True),
            "hero_video": _make_template("hero_video", ["image", "audio"], with_video_length=True),
            "broll_video": _make_template("broll_video", ["image"], with_video_length=True),
        },
        RunBudget(10),
    )

    # Default (unset) uses implicit opening -> hero_video and BROLL -> broll_video.
    opening_shot.workflow_class = ""
    broll_shot.workflow_class = ""
    assert runner._video_template(opening_shot).name == "hero_video"
    assert runner._video_template(broll_shot).name == "broll_video"

    # Explicit "standard" overrides implicit opening-hero and BROLL routing.
    opening_shot.workflow_class = "standard"
    broll_shot.workflow_class = "standard"
    assert runner._video_template(opening_shot).name == "i2v"
    assert runner._video_template(broll_shot).name == "i2v"

    # Explicit "broll" on opening shot overrides implicit opening-hero routing.
    opening_shot.workflow_class = "broll"
    assert runner._video_template(opening_shot).name == "broll_video"

    # Explicit "hero" on BROLL shot overrides implicit BROLL routing.
    broll_shot.workflow_class = "hero"
    assert runner._video_template(broll_shot).name == "hero_video"


def test_runner_propagates_planning_learned_rules_into_still_and_motion_prompts(
    project, analysis, sample_png, sample_mp4
) -> None:
    project.config.planning.learned_rules = [
        "Keep microphone stand out of close-up foreground",
        "Preserve natural matte skin texture",
    ]
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.visual_bible.learned_rules = ["preserve natural matte skin texture"]
    shot = manifest.shots[0]
    shot.type = ShotType.BROLL

    t2i_tpl = _make_template("t2i", [])
    i2v_tpl = _make_template("i2v", ["image"], with_video_length=True)
    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": t2i_tpl, "still": t2i_tpl, "i2v": i2v_tpl, "lipsync": i2v_tpl},
        RunBudget(10),
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=[shot.id])

    assert len(fake.queued) == 2
    for graph in fake.queued:
        prompt_text = graph["6"]["inputs"]["text"]
        assert "Keep microphone stand out of close-up foreground" in prompt_text
        assert prompt_text.lower().count("preserve natural matte skin texture") == 1
    assert manifest.visual_bible.learned_rules == ["preserve natural matte skin texture"]


def test_effective_wide_prompt_on_closeup_shot_skips_face_panel_and_size_anchor(
    project, analysis, sample_png
) -> None:
    """Case A: an explicit wide prompt on a CLOSE_UP shot must never upload the macro face panel."""
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    front_img = _write_png(project.path("assets/reference/lead_front.png"))
    face_img = _write_png(project.path("assets/reference/lead_face.png"))
    manifest.characters = {
        "lead": Character(
            name="Aria",
            appearance="Tall singer",
            references={
                "base": ReferenceSet(
                    panels={"front": project.rel(front_img), "face": project.rel(face_img)}
                )
            },
        )
    }
    manifest.character = manifest.characters["lead"]
    project.config.reference.closeup_face_panel = True

    shot = next(s for s in manifest.shots if s.type is ShotType.PERFORMANCE)
    shot.framing = Framing.CLOSE_UP
    shot.still_prompt = (
        "High oblique wide architectural view of a grand stone atrium, "
        "one solitary tiny full-body figure standing near the mosaic floor."
    )

    still_tpl = _make_template("still", ["reference_image", "reference_image_2"])
    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": still_tpl, "still": still_tpl},
        RunBudget(10),
    )

    refs = runner._collect_reference_paths(
        shot, still_tpl, plate=None, require_primary_reference=True
    )
    assert [(param, path) for param, _role, path in refs] == [("reference_image", front_img)]

    runner.run([AssetKind.STILL], shot_ids=[shot.id])
    prompt_text = shot.still.attempts[0].prompt
    assert prompts.CLOSE_UP_SIZE_ANCHOR not in prompt_text
    assert "True wide environmental framing" in prompt_text


def test_distant_wide_shot_preserves_lead_first_slots_and_reinforces_scale_note(
    project, analysis, sample_png
) -> None:
    """Case B: distant wide shots keep slot wiring coherent and reinforce background placement."""
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    front_img = _write_png(project.path("assets/reference/lead_front.png"))
    face_img = _write_png(project.path("assets/reference/lead_face.png"))
    plate_img = _write_png(project.path("assets/plates/hall.png"))
    manifest.characters = {
        "lead": Character(
            name="Aria",
            appearance="Tall singer",
            references={
                "base": ReferenceSet(
                    panels={"front": project.rel(front_img), "face": project.rel(face_img)}
                )
            },
        )
    }
    manifest.character = manifest.characters["lead"]
    manifest.visual_bible.settings = [
        SetDesign(name="Hall", description="Empty hall", plate=project.rel(plate_img))
    ]

    still_tpl = _make_template(
        "still",
        ["reference_image", "set_image", "reference_face"],
        slot_priority="lead_first",
    )
    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": still_tpl, "still": still_tpl},
        RunBudget(10),
    )

    distant_shot = next(s for s in manifest.shots if s.type is ShotType.PERFORMANCE)
    distant_shot.setting = "Hall"
    distant_shot.framing = Framing.WIDE
    distant_shot.still_prompt = (
        "Wide shot of an empty lecture hall, distant seated figure resting at a far back-row desk."
    )

    project.config.comfy.reference_notation = "tags"
    distant_refs = runner._collect_reference_paths(
        distant_shot, still_tpl, plate=plate_img, require_primary_reference=True
    )
    assert [param for param, _role, _path in distant_refs] == ["reference_image", "set_image"]

    runner.run([AssetKind.STILL], shot_ids=[distant_shot.id])
    tags_prompt = distant_shot.still.attempts[0].prompt
    assert "@image1 shows the singer" in tags_prompt
    assert "@image2 shows the location" in tags_prompt
    assert "render the character small and integrated far in the background scene" in tags_prompt
    assert "never as a large foreground figure" in tags_prompt
    assert "keeping the foreground unobstructed" in tags_prompt

    # Prose notation also preserves slot order and includes the reinforced Picture N placement note.
    distant_shot.still.reset(4)
    project.config.comfy.reference_notation = "prose"
    runner.run([AssetKind.STILL], shot_ids=[distant_shot.id])
    prose_prompt = distant_shot.still.attempts[-1].prompt
    assert "The first reference image shows the singer" in prose_prompt
    assert "The second reference image shows the location" in prose_prompt
    assert "Picture 1 defines Aria's appearance" in prose_prompt
    assert "never as a large foreground figure" in prose_prompt


def test_multichar_effective_wide_skips_secondary_face_and_preserves_lower_wardrobe(
    project, analysis, sample_png
) -> None:
    """Multi-character effective_wide skips reference_image_2_face and passes WIDE to _look."""
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    lead_front = _write_png(project.path("assets/reference/lead_front.png"))
    lead_face = _write_png(project.path("assets/reference/lead_face.png"))
    sec_front = _write_png(project.path("assets/reference/sec_front.png"))
    sec_face = _write_png(project.path("assets/reference/sec_face.png"))
    manifest.characters = {
        "lead": Character(
            name="Aria",
            appearance="Amber eyes, dark wool coat, black boots.",
            references={
                "base": ReferenceSet(
                    panels={"front": project.rel(lead_front), "face": project.rel(lead_face)}
                )
            },
        ),
        "duo": Character(
            name="Kai",
            appearance="Blue eyes, charcoal jacket, brown boots.",
            references={
                "base": ReferenceSet(
                    panels={"front": project.rel(sec_front), "face": project.rel(sec_face)}
                )
            },
        ),
    }
    manifest.character = manifest.characters["lead"]

    shot = next(s for s in manifest.shots if s.type is ShotType.PERFORMANCE)
    shot.framing = Framing.CLOSE_UP
    shot.characters = ["lead", "duo"]
    shot.still_prompt = (
        "High oblique wide architectural view of a stone plaza, "
        "two tiny distant performers standing near the fountain."
    )

    still_tpl = _make_template(
        "still",
        ["reference_image", "reference_image_2", "reference_image_2_face"],
    )
    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": still_tpl, "still": still_tpl},
        RunBudget(10),
    )

    refs = runner._collect_reference_paths(
        shot, still_tpl, plate=None, require_primary_reference=True
    )
    assert [(p, path) for p, _r, path in refs] == [
        ("reference_image", lead_front),
        ("reference_image_2", sec_front),
    ]

    composed = prompts.compose_still_prompt(manifest, shot)
    assert "black boots" in composed
    assert "brown boots" in composed
    assert "Amber eyes" not in composed
    assert "Blue eyes" not in composed
