# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for ShotRunner profile batching, DAG affinity, anchors, escalation, and leasing."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from mvdirector import media
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.profiles import (
    ProfileCapabilities,
    ProfileMetadata,
    PromptDialectSpec,
    ResolutionSpec,
    ResourceSpec,
    TemporalSpec,
)
from mvdirector.comfy.provider import ComfyEndpointProvider, ProfileAwareComfyProvider
from mvdirector.comfy.router import ProfileRouter
from mvdirector.comfy.workflow import Binding, OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.config import (
    PolicyConfig,
    ProfileEscalationRule,
    RoutingConfig,
    RoutingRuleConfig,
)
from mvdirector.errors import ComfyJobError, ConfigError
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    ContinuityMode,
    Framing,
    ImageRole,
    Manifest,
    QCReport,
    ReferenceSet,
    RetryStrategy,
    Shot,
    ShotType,
    VideoRole,
    VisualBible,
)
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy


class _RecordingComfy:
    """Thread-safe fake ComfyClient recording graphs, uploads, and free_memory calls."""

    def __init__(
        self,
        name: str = "primary",
        *,
        on_run: Callable[[dict[str, Any], OutputSpec, Path, str], None] | None = None,
    ) -> None:
        self.name = name
        self._lock = threading.Lock()
        self.runs: list[tuple[dict[str, Any], Path, int]] = []
        self.uploads: list[Path] = []
        self.free_calls: int = 0
        self._on_run = on_run

    def upload(self, path: Path) -> str:
        with self._lock:
            self.uploads.append(path)
            return f"remote_{len(self.uploads)}_{path.name}"

    def run(
        self,
        graph: dict[str, Any],
        output: OutputSpec,
        destination: Path,
        *,
        job_timeout: float | None = None,
    ) -> Path:
        if self._on_run is not None:
            self._on_run(graph, output, destination, self.name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"fake-media")
        with self._lock:
            self.runs.append((graph, destination, threading.get_ident()))
        return destination

    def free_memory(self) -> None:
        with self._lock:
            self.free_calls += 1


class _StubGate:
    """Thread-safe stub QC gate driven by an optional per-call verdict callback."""

    def __init__(
        self,
        evaluator: Callable[[Path, Shot], QCReport] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._evaluator = evaluator
        self.calls: list[str] = []

    def evaluate(self, path: Path, shot: Shot, *args: Any, **kwargs: Any) -> QCReport:
        with self._lock:
            self.calls.append(shot.id)
        if self._evaluator is not None:
            return self._evaluator(path, shot)
        return QCReport(passed=True, score=0.9, checks=[])


def _make_gates(
    image_eval: Callable[[Path, Shot], QCReport] | None = None,
    video_eval: Callable[[Path, Shot], QCReport] | None = None,
) -> QualityGates:
    return QualityGates(
        image=_StubGate(image_eval),  # type: ignore[arg-type]
        video=_StubGate(video_eval),  # type: ignore[arg-type]
        face_analyzer=None,
    )


def _make_template(
    name: str,
    *,
    modality: str = "video",
    inputs_caps: set[str] | None = None,
    supports_nag: bool = True,
    requires_latent_size: bool = False,
    temporal: TemporalSpec | None = None,
    resolution: ResolutionSpec | None = None,
    prompt_dialect: PromptDialectSpec | None = None,
    resources: ResourceSpec | None = None,
    extra_bindings: dict[str, list[Binding]] | None = None,
    required: list[str] | None = None,
) -> WorkflowTemplate:
    ext = ".png" if modality == "image" else ".mp4"
    inputs: dict[str, list[Binding]] = {
        "positive_prompt": [Binding(node="1", field="text")],
        "negative_prompt": [Binding(node="1", field="negative")],
        "nag_enabled": [Binding(node="1", field="nag_enabled")],
        "seed": [Binding(node="2", field="seed")],
        "width": [Binding(node="2", field="width")],
        "height": [Binding(node="2", field="height")],
    }
    if modality == "image":
        inputs["reference_image"] = [Binding(node="3", field="reference_image")]
        inputs["image"] = [Binding(node="3", field="image")]
        inputs["previous_frame"] = [Binding(node="3", field="previous_frame")]
    else:
        inputs["image"] = [Binding(node="3", field="image")]
        inputs["num_frames"] = [Binding(node="2", field="num_frames")]
        inputs["fps"] = [Binding(node="2", field="fps")]
        inputs["duration"] = [Binding(node="2", field="duration")]
    if extra_bindings:
        inputs.update(extra_bindings)

    graph: dict[str, Any] = {
        "1": {"class_type": "Prompt", "inputs": {"text": "", "negative": "", "nag_enabled": True}},
        "2": {
            "class_type": "Sampler",
            "inputs": {
                "seed": 0,
                "width": 0,
                "height": 0,
                "num_frames": 0,
                "fps": 0,
                "duration": 0.0,
                "latent_width": 0,
                "latent_height": 0,
                "steps": 20,
            },
        },
        "3": {
            "class_type": "Load",
            "inputs": {
                "image": "",
                "reference_image": "",
                "previous_frame": "",
                "audio": "",
                "mask_image": "",
                "lora_strength": 0.0,
            },
        },
        "9": {"class_type": "Save", "inputs": {}},
    }
    meta = ProfileMetadata(
        id=name,
        capabilities=ProfileCapabilities(
            modality=modality,  # type: ignore[arg-type]
            inputs=set(inputs_caps or set()),  # type: ignore[arg-type]
            outputs_audio=bool({"audio_stem", "audio_video"} & set(inputs_caps or set())),
            supports_nag=supports_nag,
            requires_latent_size=requires_latent_size,
        ),
        temporal=temporal or TemporalSpec(),
        resolution=resolution or ResolutionSpec(),
        prompt_dialect=prompt_dialect or PromptDialectSpec(),
        resources=resources or ResourceSpec(),
    )
    bindings = WorkflowBindings(
        workflow=f"{name}.api.json",
        inputs=inputs,
        required=required if required is not None else ["positive_prompt", "seed"],
        output=OutputSpec(node="9", extensions=[ext]),
        profile=meta,
    )
    return WorkflowTemplate(name, bindings, graph)


def _make_shot(
    shot_id: str,
    index: int,
    start: float = 0.0,
    end: float = 3.0,
    **overrides: Any,
) -> Shot:
    payload: dict[str, Any] = {
        "id": shot_id,
        "index": index,
        "start": start,
        "end": end,
        "type": ShotType.PERFORMANCE,
        "framing": Framing.MEDIUM,
        "still_prompt": "Medium shot of the singer.",
        "motion_prompt": "The singer sways smoothly.",
        "audio_slice": AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        "num_frames": 73,
        "still": AssetState(attempts_allowed=2),
        "video": AssetState(attempts_allowed=3),
    }
    payload.update(overrides)
    return Shot(**payload)


def _setup_ref(project: Project) -> None:
    ref_rel = "assets/reference/front.png"
    project.path("assets/reference").mkdir(parents=True, exist_ok=True)
    project.path(ref_rel).write_bytes(b"png")
    project.config.comfy.cache_enabled = False


def _make_manifest(shots: list[Shot]) -> Manifest:
    return Manifest(
        title="RunnerTest",
        duration=max((s.end for s in shots), default=4.0),
        fps=24,
        character=Character(
            name="Elias",
            appearance="Dark curls.",
            references={"base": ReferenceSet(sheet="assets/reference/front.png")},
        ),
        visual_bible=VisualBible(
            style="editorial film",
            negative_prompt="blurry, watermark",
        ),
        shots=shots,
    )


# ------------------------------------------------------------------ sorting & sequential free_mem


def test_sort_for_cache_batches_by_profile_and_sequential_frees_only_on_switch(
    project: Project,
) -> None:
    _setup_ref(project)
    project.config.comfy.sort_batch_for_cache = True
    templates = {
        "still_a": _make_template("still_a", modality="image", inputs_caps={"single_still"}),
        "still_b": _make_template("still_b", modality="image", inputs_caps={"single_still"}),
        "vid_a": _make_template("vid_a", modality="video", inputs_caps={"single_still"}),
        "vid_b": _make_template("vid_b", modality="video", inputs_caps={"single_still"}),
    }
    project.config.routing = RoutingConfig(
        rules=[
            RoutingRuleConfig(modality="image", roles=["scene_still"], profile="still_a"),
            RoutingRuleConfig(modality="image", roles=["draft_still"], profile="still_b"),
            RoutingRuleConfig(modality="video", roles=["high_energy_cut"], profile="vid_a"),
            RoutingRuleConfig(modality="video", roles=["atmospheric_cutaway"], profile="vid_b"),
        ]
    )
    shots = [
        _make_shot(
            "s001",
            0,
            0.0,
            2.0,
            image_role=ImageRole.DRAFT_STILL,
            video_role=VideoRole.ATMOSPHERIC_CUTAWAY,
        ),
        _make_shot(
            "s002",
            1,
            2.0,
            4.0,
            image_role=ImageRole.SCENE_STILL,
            video_role=VideoRole.HIGH_ENERGY_CUT,
        ),
        _make_shot(
            "s003",
            2,
            4.0,
            6.0,
            image_role=ImageRole.DRAFT_STILL,
            video_role=VideoRole.ATMOSPHERIC_CUTAWAY,
        ),
    ]
    manifest = _make_manifest(shots)
    comfy = _RecordingComfy()
    router = ProfileRouter.from_templates(templates, project.config)

    sorted_stills = ShotRunner._sort_for_cache(shots, AssetKind.STILL, router=router)
    assert [s.id for s in sorted_stills] == ["s001", "s003", "s002"]
    sorted_vids = ShotRunner._sort_for_cache(
        shots, AssetKind.VIDEO, video=project.config.video, router=router
    )
    assert [s.id for s in sorted_vids] == ["s002", "s001", "s003"]

    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        _make_gates(),
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(20),
        max_concurrency=1,
        router=router,
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO])

    # Renders: still_b(s001), still_b(s003), still_a(s002) -> 1 transition (Shot 1 profile first);
    # phase boundary still->video -> 1 transition (NO double-fire on first video);
    # vid_a(s002), vid_b(s001), vid_b(s003) -> 1 transition. Total = 3.
    assert [dest.name for _, dest, _ in comfy.runs] == [
        "s001_a01.png",
        "s003_a01.png",
        "s002_a01.png",
        "s002_a01.mp4",
        "s001_a01.mp4",
        "s003_a01.mp4",
    ]
    assert comfy.free_calls == 3


# ------------------------------------------------------------------ parallel DAG affinity


def test_parallel_dag_prefers_matching_profile_on_worker_thread(project: Project) -> None:
    _setup_ref(project)
    project.config.comfy.sort_batch_for_cache = False
    templates = {
        "prof_a": _make_template("prof_a", modality="image", inputs_caps={"single_still"}),
        "prof_b": _make_template("prof_b", modality="image", inputs_caps={"single_still"}),
    }
    s1_unblocked = threading.Event()
    start_order: list[str] = []
    start_lock = threading.Lock()

    def _on_run(graph: dict[str, Any], output: OutputSpec, dest: Path, client_name: str) -> None:
        shot_id = dest.name.split("_")[0]
        with start_lock:
            start_order.append(shot_id)
        if shot_id == "s001":
            assert s1_unblocked.wait(timeout=5.0)
        elif shot_id == "s003":
            s1_unblocked.set()

    # Order: s1(prof_a), s2(prof_b), s4(prof_a), s3(prof_b).
    # Worker 1 takes s1(prof_a) and waits; Worker 2 takes s2(prof_b), finishes, then skips
    # s4(prof_a) at index 0 of ready_queue to pick s3(prof_b) by profile affinity!
    shots = [
        _make_shot("s001", 0, image_profile_override="prof_a"),
        _make_shot("s002", 1, image_profile_override="prof_b"),
        _make_shot("s004", 2, image_profile_override="prof_a"),
        _make_shot("s003", 3, image_profile_override="prof_b"),
    ]
    manifest = _make_manifest(shots)
    comfy = _RecordingComfy(on_run=_on_run)
    router = ProfileRouter.from_templates(templates, project.config)

    class _PoolProvider(ComfyEndpointProvider):
        @contextmanager
        def lease(self, proj: Project) -> Iterator[ComfyClient]:
            yield comfy  # type: ignore[misc]

    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        _make_gates(),
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(10),
        max_concurrency=2,
        comfy_provider=_PoolProvider(),
        router=router,
    )
    runner.run([AssetKind.STILL])

    threads = {dest.name.split("_")[0]: tid for _, dest, tid in comfy.runs}
    assert threads["s002"] == threads["s003"]
    assert start_order.index("s003") < start_order.index("s004")


# ------------------------------------------------------------------ approved anchors & REFRAME


def test_approved_anchors_suppress_reframe_chaining_and_validate_paths(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_ref(project)
    anchor_rel = "assets/anchors/approved_pose.png"
    project.path("assets/anchors").mkdir(parents=True, exist_ok=True)
    project.path(anchor_rel).write_bytes(b"anchor")

    prev_vid_rel = "assets/videos/s001_a01.mp4"
    project.path("assets/videos").mkdir(parents=True, exist_ok=True)
    project.path(prev_vid_rel).write_bytes(b"mp4")

    handoff_png = project.path("assets/stills/s001_handoff.png")
    handoff_png.parent.mkdir(parents=True, exist_ok=True)
    handoff_png.write_bytes(b"handoff")
    monkeypatch.setattr(media, "extract_frame_at_index", lambda v, i, dst: handoff_png)

    templates = {
        "still": _make_template("still", modality="image", inputs_caps={"single_still"}),
    }

    def _run_reframe(shot: Shot, *, enforce_flag: bool) -> list[Path]:
        project.config.routing.enforce_approved_anchors = enforce_flag
        s1 = _make_shot(
            "s001",
            0,
            0.0,
            2.0,
            still=AssetState(
                status=AssetStatus.PASSED,
                selected_attempt=1,
                attempts=[
                    Attempt(
                        number=1,
                        strategy=RetryStrategy.INITIAL,
                        seed=1,
                        prompt="p",
                        path="assets/stills/s001_a01.png",
                    )
                ],
            ),
            video=AssetState(
                status=AssetStatus.PASSED,
                selected_attempt=1,
                attempts=[
                    Attempt(
                        number=1,
                        strategy=RetryStrategy.INITIAL,
                        seed=1,
                        prompt="p",
                        path=prev_vid_rel,
                    )
                ],
            ),
        )
        manifest = _make_manifest([s1, shot])
        comfy = _RecordingComfy()
        runner = ShotRunner(
            project,
            manifest,
            comfy,  # type: ignore[arg-type]
            _make_gates(),
            RetryPolicy(project.config.retry, 1, None),
            templates,
            RunBudget(10),
            max_concurrency=1,
        )
        runner.run([AssetKind.STILL], shot_ids=[shot.id])
        return comfy.uploads

    # Control: REFRAME without anchors uploads previous_frame.
    plain_reframe = _make_shot("s002", 1, 2.0, 4.0, continuity=ContinuityMode.REFRAME)
    assert handoff_png in _run_reframe(plain_reframe, enforce_flag=False)

    # enforce_approved_anchors=True suppresses previous_frame chaining.
    enforced_reframe = _make_shot("s002", 1, 2.0, 4.0, continuity=ContinuityMode.REFRAME)
    assert handoff_png not in _run_reframe(enforced_reframe, enforce_flag=True)

    # shot.anchor_asset_ids suppresses previous_frame chaining; plain IDs do not require files,
    # while relative paths with '/' are resolved via project.path().
    pinned_reframe = _make_shot(
        "s002",
        1,
        2.0,
        4.0,
        continuity=ContinuityMode.REFRAME,
        anchor_asset_ids=["logical_hero_id", anchor_rel],
    )
    assert handoff_png not in _run_reframe(pinned_reframe, enforce_flag=False)

    # Traversal inside anchor_asset_ids (if injected via model_construct) fails via project.path().
    bad_anchor = Shot.model_construct(
        id="s002",
        index=1,
        start=2.0,
        end=4.0,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        continuity=ContinuityMode.REFRAME,
        anchor_asset_ids=["../outside.png"],
        audio_slice=AudioSlice(
            path="assets/audio_slices/s002.wav", start=2.0, end=4.0, head_handle=0.0
        ),
        num_frames=49,
        still=AssetState(attempts_allowed=1),
        video=AssetState(attempts_allowed=1),
    )
    with pytest.raises(ConfigError, match="project folder"):
        _run_reframe(bad_anchor, enforce_flag=False)


# ------------------------------------------------------------------ provenance & declarative run


def test_provenance_and_declarative_execution_zero_model_spaghetti(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_ref(project)
    # Use completely arbitrary profile IDs ("alpha_img", "beta_vid") to prove behavior is purely
    # declarative from ProfileMetadata, with zero hardcoded model-name substring branches.
    templates = {
        "alpha_img": _make_template(
            "alpha_img",
            modality="image",
            inputs_caps={"single_still"},
            resolution=ResolutionSpec(size_multiple=64),
            prompt_dialect=PromptDialectSpec(
                still_cue="Crisp photographic detail.",
                reference_notation="tags",
                negative_style="sentences",
            ),
        ),
        "beta_vid": _make_template(
            "beta_vid",
            modality="video",
            inputs_caps={"single_still", "audio_stem"},
            supports_nag=False,
            requires_latent_size=True,
            temporal=TemporalSpec(native_fps=25, quantizer="8n+1"),
            resolution=ResolutionSpec(size_multiple=64),
            prompt_dialect=PromptDialectSpec(
                still_cue="Crisp photographic detail.",
                reference_notation="tags",
                negative_style="sentences",
                disable_negative_when_distilled=True,
            ),
            extra_bindings={
                "audio": [Binding(node="3", field="audio")],
                "latent_width": [Binding(node="2", field="latent_width")],
                "latent_height": [Binding(node="2", field="latent_height")],
            },
        ),
        "gamma_silent": _make_template(
            "gamma_silent",
            modality="video",
            inputs_caps={"single_still"},
        ),
    }
    project.config.routing = RoutingConfig(
        rules=[
            RoutingRuleConfig(modality="image", profile="alpha_img"),
            RoutingRuleConfig(modality="video", requires_audio=True, profile="beta_vid"),
            RoutingRuleConfig(modality="video", requires_audio=False, profile="gamma_silent"),
        ]
    )

    monkeypatch.setattr(
        media,
        "probe",
        lambda path: media.MediaInfo(
            duration=3.04, width=1280, height=720, fps=25.0, has_audio=True
        ),
    )

    # Shot 1: close-up LIPSYNC -> beta_vid (NAG off, negative stripped, latent size, 8n+1@25fps).
    # Shot 2: wide LIPSYNC with HIGH_ENERGY_CUT -> Lip-Sync Skip Rule routes to gamma_silent and
    # MUST NOT slice or upload audio (neither template nor QC needs upload audio).
    s1 = _make_shot(
        "s001",
        0,
        0.0,
        3.0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        video_role=VideoRole.VOCAL_LIPSYNC_CLOSEUP,
    )
    s2 = _make_shot(
        "s002",
        1,
        3.0,
        6.0,
        type=ShotType.LIPSYNC,
        framing=Framing.WIDE,
        video_role=VideoRole.HIGH_ENERGY_CUT,
    )
    manifest = _make_manifest([s1, s2])
    comfy = _RecordingComfy()
    router = ProfileRouter.from_templates(templates, project.config)

    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        _make_gates(),
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(10),
        max_concurrency=1,
        router=router,
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO])

    # Provenance & Shot Artifact Contract.
    assert s1.image_profile == "alpha_img"
    assert s1.video_profile == "beta_vid"
    s1_still_att = s1.still.attempts[0]
    assert s1_still_att.profile_id == "alpha_img"
    assert s1_still_att.render_seconds is not None and s1_still_att.render_seconds >= 0.0

    s1_vid_att = s1.video.attempts[0]
    assert s1_vid_att.profile_id == "beta_vid"
    assert s1_vid_att.render_seconds is not None and s1_vid_att.render_seconds >= 0.0
    assert s1_vid_att.actual_fps == pytest.approx(25.0)
    assert s1_vid_att.actual_duration_sec == pytest.approx(3.04)
    assert s1_vid_att.has_audio is True

    # Declarative graph verification:
    still_graph = comfy.runs[0][0]
    assert still_graph["1"]["inputs"]["negative"].startswith("Avoid: ")
    assert still_graph["2"]["inputs"]["width"] % 64 == 0
    assert still_graph["2"]["inputs"]["height"] % 64 == 0

    vid1_graph = comfy.runs[2][0]
    assert vid1_graph["1"]["inputs"]["nag_enabled"] is False
    assert vid1_graph["1"]["inputs"]["negative"] == ""  # disable_negative_when_distilled
    assert vid1_graph["2"]["inputs"]["fps"] == 25
    assert (vid1_graph["2"]["inputs"]["num_frames"] - 1) % 8 == 0
    assert vid1_graph["2"]["inputs"]["latent_width"] > 0
    assert vid1_graph["2"]["inputs"]["latent_height"] > 0
    assert vid1_graph["3"]["inputs"]["audio"].startswith("remote_")

    # Shot 2 skipped lip-sync -> routed to gamma_silent and did NOT upload audio!
    assert s2.video_profile == "gamma_silent"
    vid2_graph = comfy.runs[3][0]
    assert vid2_graph["3"]["inputs"]["audio"] == ""
    assert not any(p.name == "s002.wav" for p in comfy.uploads)


# ------------------------------------------------------------------ escalation, rescue & fallback


def test_cross_profile_escalation_persists_through_subsequent_retries(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_ref(project)
    templates = {
        "still": _make_template("still", modality="image", inputs_caps={"single_still"}),
        "prof_a": _make_template(
            "prof_a", modality="video", inputs_caps={"single_still", "audio_stem"}
        ),
        "prof_b": _make_template(
            "prof_b", modality="video", inputs_caps={"single_still", "audio_stem"}
        ),
        "prof_c": _make_template(
            "prof_c", modality="video", inputs_caps={"single_still", "audio_stem"}
        ),
    }
    project.config.policy = PolicyConfig(blocked_profiles=["prof_b"])
    project.config.routing = RoutingConfig(
        rules=[RoutingRuleConfig(modality="video", profile="prof_a")]
    )
    project.config.retry.profile_escalations = [
        ProfileEscalationRule(
            from_profile="prof_a",
            on_failed_checks=["lipsync"],
            to_profiles=["prof_b", "prof_c"],
            min_failures=1,
        )
    ]

    monkeypatch.setattr(
        media,
        "probe",
        lambda path: media.MediaInfo(
            duration=3.0, width=1280, height=720, fps=24.0, has_audio=True
        ),
    )

    video_calls = 0

    def _video_eval(path: Path, shot: Shot) -> QCReport:
        nonlocal video_calls
        video_calls += 1
        # Fail attempt 1 (prof_a) and attempt 2 (prof_c), pass attempt 3 (stays on prof_c!).
        if video_calls < 3:
            return QCReport(
                passed=False,
                score=0.3,
                checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED, score=0.1)],
            )
        return QCReport(
            passed=True,
            score=0.9,
            checks=[CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.9)],
        )

    shot = _make_shot(
        "s001",
        0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        video=AssetState(attempts_allowed=3),
    )
    manifest = _make_manifest([shot])
    comfy = _RecordingComfy()
    router = ProfileRouter.from_templates(templates, project.config)

    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        _make_gates(video_eval=_video_eval),
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(10),
        max_concurrency=1,
        router=router,
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO])

    attempts = shot.video.attempts
    assert [a.profile_id for a in attempts] == ["prof_a", "prof_c", "prof_c"]
    assert attempts[1].strategy is RetryStrategy.ESCALATE_PROFILE
    assert attempts[2].strategy is not RetryStrategy.ESCALATE_PROFILE
    assert shot.video_profile == "prof_c"
    assert shot.video.status is AssetStatus.PASSED


def test_legacy_lipsync_rescue_and_fallback_role_and_cutaway_snapshot_consistency(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_ref(project)
    templates = {
        "still": _make_template("still", modality="image", inputs_caps={"single_still"}),
        "t2i": _make_template("t2i", modality="image", inputs_caps=set()),
        "lipsync": _make_template(
            "lipsync",
            modality="video",
            inputs_caps={"single_still", "audio_stem"},
            supports_nag=False,
        ),
        "lipsync_rescue": _make_template(
            "lipsync_rescue",
            modality="video",
            inputs_caps={"single_still", "audio_stem"},
            supports_nag=True,
        ),
        "i2v": _make_template("i2v", modality="video", inputs_caps={"single_still"}),
    }
    project.config.retry.profile_escalations = []  # auto-synthesize legacy lipsync_rescue rule
    project.config.qc.lipsync_backend = "stable_syncnet"
    project.config.qc.video.lipsync_severe_hard_min = 0.35

    monkeypatch.setattr(
        media,
        "probe",
        lambda path: media.MediaInfo(
            duration=3.0, width=1280, height=720, fps=24.0, has_audio=True
        ),
    )

    calls = 0

    def _video_eval(path: Path, shot: Shot) -> QCReport:
        nonlocal calls
        calls += 1
        if calls == 1:
            return QCReport(
                passed=False,
                score=0.2,
                checks=[
                    CheckResult(
                        name="lipsync",
                        status=CheckStatus.FAILED,
                        hard=True,
                        score=0.1,
                        metrics={"correlation": 0.10},
                    )
                ],
            )
        return QCReport(passed=True, score=0.9, checks=[])

    shot = _make_shot(
        "s001",
        0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        video=AssetState(attempts_allowed=2),
    )
    manifest = _make_manifest([shot])
    comfy = _RecordingComfy()
    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        _make_gates(video_eval=_video_eval),
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(10),
        max_concurrency=1,
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO])
    assert [a.profile_id for a in shot.video.attempts] == ["lipsync", "lipsync_rescue"]
    assert shot.video.attempts[1].strategy is RetryStrategy.ESCALATE_PROFILE

    # _fall_back_to_performance clears requires_audio_input and updates video_role.
    perf_shot = _make_shot(
        "s002",
        1,
        type=ShotType.LIPSYNC,
        requires_audio_input=True,
        video_role=VideoRole.VOCAL_LIPSYNC_CLOSEUP,
        image_role=ImageRole.SCENE_STILL,
        image_profile="still",
        video_profile="lipsync",
    )
    manifest2 = _make_manifest([perf_shot])
    runner2 = ShotRunner(
        project,
        manifest2,
        comfy,  # type: ignore[arg-type]
        _make_gates(),
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(10),
        max_concurrency=1,
    )
    assert runner2._fall_back_to_performance(perf_shot, perf_shot.video) is True
    assert perf_shot.type is ShotType.PERFORMANCE
    assert perf_shot.requires_audio_input is False
    assert perf_shot.video_role is VideoRole.MULTI_REF_PERFORMANCE

    # _begin_cutaway_rescue + _restore_cutaway_rescue snapshot & restore roles and profiles.
    cut_shot = _make_shot(
        "s003",
        2,
        type=ShotType.LIPSYNC,
        requires_audio_input=True,
        image_role=ImageRole.SHEET_EDIT,
        video_role=VideoRole.VOCAL_LIPSYNC_CLOSEUP,
        image_profile="still",
        video_profile="lipsync",
    )
    manifest3 = _make_manifest([cut_shot])
    runner3 = ShotRunner(
        project,
        manifest3,
        comfy,  # type: ignore[arg-type]
        _make_gates(),
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(10),
        max_concurrency=1,
    )
    ctx = runner3._begin_cutaway_rescue(cut_shot, cut_shot.video, on_fail="fallback_to_performance")
    assert ctx is not None
    assert cut_shot.image_role is ImageRole.SCENE_STILL
    assert cut_shot.video_role is VideoRole.ATMOSPHERIC_CUTAWAY
    assert cut_shot.requires_audio_input is False
    assert cut_shot.image_profile is None and cut_shot.video_profile is None

    runner3._restore_cutaway_rescue(ctx)
    assert cut_shot.type is ShotType.LIPSYNC
    assert cut_shot.image_role is ImageRole.SHEET_EDIT
    assert cut_shot.video_role is VideoRole.VOCAL_LIPSYNC_CLOSEUP
    assert cut_shot.requires_audio_input is True
    assert cut_shot.image_profile == "still"
    assert cut_shot.video_profile == "lipsync"


# ------------------------------------------------------------------ ProfileAwareComfyProvider


def test_profile_aware_provider_leases_across_sequential_skinfix_restart_escalation_and_dag(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_ref(project)
    templates = {
        "still": _make_template(
            "still",
            modality="image",
            inputs_caps={"single_still"},
            resources=ResourceSpec(vram_class="24gb"),
        ),
        "skin_fix": _make_template(
            "skin_fix",
            modality="image",
            inputs_caps={"single_still"},
            resources=ResourceSpec(vram_class="24gb"),
            extra_bindings={"lora_strength": [Binding(node="3", field="lora_strength")]},
        ),
        "vid_p1": _make_template(
            "vid_p1",
            modality="video",
            inputs_caps={"single_still", "audio_stem"},
            resources=ResourceSpec(vram_class="48gb"),
        ),
        "vid_p2": _make_template(
            "vid_p2",
            modality="video",
            inputs_caps={"single_still", "audio_stem"},
            resources=ResourceSpec(vram_class="80gb"),
        ),
    }
    project.config.skin_fix.enabled = True
    project.config.routing = RoutingConfig(
        rules=[
            RoutingRuleConfig(modality="image", profile="still"),
            RoutingRuleConfig(modality="video", profile="vid_p1"),
        ]
    )
    project.config.retry.profile_escalations = [
        ProfileEscalationRule(
            from_profile="vid_p1",
            on_failed_checks=["lipsync"],
            to_profiles=["vid_p2"],
            min_failures=1,
        )
    ]

    monkeypatch.setattr(
        media,
        "probe",
        lambda path: media.MediaInfo(
            duration=3.0, width=1280, height=720, fps=24.0, has_audio=True
        ),
    )

    class _RecordingProfileProvider(ProfileAwareComfyProvider):
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.leases: list[tuple[str, str]] = []
            self.legacy_leases: int = 0
            self.comfy = _RecordingComfy("leased")

        @contextmanager
        def lease(self, proj: Project) -> Iterator[ComfyClient]:
            with self._lock:
                self.legacy_leases += 1
            yield self.comfy  # type: ignore[misc]

        @contextmanager
        def lease_for_profile(
            self, proj: Project, *, profile_id: str, vram_class: str
        ) -> Iterator[ComfyClient]:
            with self._lock:
                self.leases.append((profile_id, vram_class))
            yield self.comfy  # type: ignore[misc]

    # Sequential run: still (24gb) -> skin_fix (24gb) -> vid_p1 (48gb) fails vision_character hard
    # -> recursive still restart (still 24gb + skin_fix 24gb) -> vid_p1 (48gb) fails lipsync
    # -> ESCALATE_PROFILE mid-shot switches lease to vid_p2 (80gb) and passes!
    vid_calls = 0

    def _video_eval(path: Path, shot: Shot) -> QCReport:
        nonlocal vid_calls
        vid_calls += 1
        if vid_calls == 1:
            return QCReport(
                passed=False,
                score=0.2,
                checks=[CheckResult(name="vision_character", status=CheckStatus.FAILED, hard=True)],
            )
        if vid_calls == 2:
            return QCReport(
                passed=False,
                score=0.3,
                checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED, score=0.1)],
            )
        return QCReport(passed=True, score=0.95, checks=[])

    provider = _RecordingProfileProvider()
    shot = _make_shot(
        "s001",
        0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still=AssetState(attempts_allowed=2),
        video=AssetState(attempts_allowed=3),
    )
    manifest = _make_manifest([shot])
    router = ProfileRouter.from_templates(templates, project.config)

    runner = ShotRunner(
        project,
        manifest,
        _RecordingComfy("unused"),  # type: ignore[arg-type]
        _make_gates(video_eval=_video_eval),
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(20),
        max_concurrency=1,
        comfy_provider=provider,
        router=router,
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO])

    assert provider.legacy_leases == 0
    assert provider.leases == [
        ("still", "24gb"),
        ("skin_fix", "24gb"),
        ("vid_p1", "48gb"),
        ("still", "24gb"),
        ("skin_fix", "24gb"),
        ("vid_p1", "48gb"),
        ("vid_p2", "80gb"),
    ]

    # Parallel DAG run with ProfileAwareComfyProvider also leases per profile/vram_class.
    dag_provider = _RecordingProfileProvider()
    s_a = _make_shot("s001", 0, still=AssetState(attempts_allowed=1))
    s_b = _make_shot("s002", 1, still=AssetState(attempts_allowed=1))
    dag_manifest = _make_manifest([s_a, s_b])
    dag_runner = ShotRunner(
        project,
        dag_manifest,
        _RecordingComfy("unused"),  # type: ignore[arg-type]
        _make_gates(),
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(10),
        max_concurrency=2,
        comfy_provider=dag_provider,
        router=router,
    )
    dag_runner.run([AssetKind.STILL])
    assert sorted(dag_provider.leases) == [
        ("skin_fix", "24gb"),
        ("skin_fix", "24gb"),
        ("still", "24gb"),
        ("still", "24gb"),
    ]


def test_legacy_comfy_endpoint_provider_preserved_in_sequential_and_parallel(
    project: Project,
) -> None:
    _setup_ref(project)
    templates = {
        "still": _make_template("still", modality="image", inputs_caps={"single_still"}),
    }

    class _LegacyProvider(ComfyEndpointProvider):
        def __init__(self) -> None:
            self.leases: int = 0
            self.extra_comfy = _RecordingComfy("extra")

        @contextmanager
        def lease(self, proj: Project) -> Iterator[ComfyClient]:
            self.leases += 1
            yield self.extra_comfy  # type: ignore[misc]

    # Sequential run uses primary client directly with ZERO extra leases.
    seq_provider = _LegacyProvider()
    primary = _RecordingComfy("primary")
    s1 = _make_shot("s001", 0, still=AssetState(attempts_allowed=1))
    runner_seq = ShotRunner(
        project,
        _make_manifest([s1]),
        primary,  # type: ignore[arg-type]
        _make_gates(),
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(5),
        max_concurrency=1,
        comfy_provider=seq_provider,
    )
    runner_seq.run([AssetKind.STILL])
    assert seq_provider.leases == 0
    assert len(primary.runs) == 1


def test_single_slot_profile_provider_never_overlaps_on_skinfix_and_broll_rescue(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_ref(project)
    templates = {
        "still": _make_template(
            "still",
            modality="image",
            inputs_caps={"single_still"},
            resources=ResourceSpec(vram_class="24gb"),
        ),
        "t2i": _make_template(
            "t2i",
            modality="image",
            inputs_caps=set(),
            resources=ResourceSpec(vram_class="24gb"),
        ),
        "skin_fix": _make_template(
            "skin_fix",
            modality="image",
            inputs_caps={"single_still"},
            resources=ResourceSpec(vram_class="24gb"),
            extra_bindings={"lora_strength": [Binding(node="3", field="lora_strength")]},
        ),
        "lipsync": _make_template(
            "lipsync",
            modality="video",
            inputs_caps={"single_still", "audio_stem"},
            resources=ResourceSpec(vram_class="48gb"),
        ),
        "i2v": _make_template(
            "i2v",
            modality="video",
            inputs_caps={"single_still"},
            resources=ResourceSpec(vram_class="48gb"),
        ),
    }
    project.config.skin_fix.enabled = True
    project.config.retry.lipsync_fallback = True
    project.config.retry.lipsync_fallback_mode = "broll"
    project.config.retry.keep_vision_passing_lipsync = False

    monkeypatch.setattr(
        media,
        "probe",
        lambda path: media.MediaInfo(
            duration=3.0, width=1280, height=720, fps=24.0, has_audio=True
        ),
    )

    class _StrictSingleSlotProvider(ProfileAwareComfyProvider):
        def __init__(self) -> None:
            self._slot = threading.Semaphore(1)
            self.leases: list[tuple[str, str]] = []
            self.comfy = _RecordingComfy("single-slot")

        @contextmanager
        def lease(self, proj: Project) -> Iterator[ComfyClient]:
            raise AssertionError("legacy lease() should not be called")
            yield self.comfy  # type: ignore[misc]

        @contextmanager
        def lease_for_profile(
            self, proj: Project, *, profile_id: str, vram_class: str
        ) -> Iterator[ComfyClient]:
            if not self._slot.acquire(blocking=False):
                raise RuntimeError(
                    f"Overlapping lease_for_profile({profile_id!r}, {vram_class!r}) "
                    "on single-slot provider"
                )
            try:
                self.leases.append((profile_id, vram_class))
                yield self.comfy  # type: ignore[misc]
            finally:
                self._slot.release()

    def _video_eval(path: Path, shot: Shot) -> QCReport:
        if shot.type is ShotType.LIPSYNC:
            return QCReport(
                passed=False,
                score=0.2,
                checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True)],
            )
        return QCReport(passed=True, score=0.95, checks=[])

    provider = _StrictSingleSlotProvider()
    shot = _make_shot(
        "s001",
        0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still=AssetState(attempts_allowed=1),
        video=AssetState(attempts_allowed=1),
    )
    manifest = _make_manifest([shot])
    runner = ShotRunner(
        project,
        manifest,
        _RecordingComfy("unused"),  # type: ignore[arg-type]
        _make_gates(video_eval=_video_eval),
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(10),
        max_concurrency=1,
        comfy_provider=provider,
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO])

    assert shot.type is ShotType.BROLL
    assert shot.video.status is AssetStatus.PASSED
    # Still + skin_fix -> lipsync fails & releases before broll rescue still -> i2v video.
    assert provider.leases == [
        ("still", "24gb"),
        ("skin_fix", "24gb"),
        ("lipsync", "48gb"),
        ("t2i", "24gb"),
        ("i2v", "48gb"),
    ]


def test_errored_escalation_attempt_retries_same_target_profile(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_ref(project)
    templates = {
        "still": _make_template("still", modality="image", inputs_caps={"single_still"}),
        "prof_a": _make_template(
            "prof_a", modality="video", inputs_caps={"single_still", "audio_stem"}
        ),
        "prof_b": _make_template(
            "prof_b", modality="video", inputs_caps={"single_still", "audio_stem"}
        ),
        "prof_c": _make_template(
            "prof_c", modality="video", inputs_caps={"single_still", "audio_stem"}
        ),
    }
    project.config.routing = RoutingConfig(
        rules=[RoutingRuleConfig(modality="video", profile="prof_a")]
    )
    project.config.retry.profile_escalations = [
        ProfileEscalationRule(
            from_profile="prof_a",
            on_failed_checks=["lipsync"],
            to_profiles=["prof_b", "prof_c"],
            min_failures=1,
        )
    ]

    monkeypatch.setattr(
        media,
        "probe",
        lambda path: media.MediaInfo(
            duration=3.0, width=1280, height=720, fps=24.0, has_audio=True
        ),
    )

    vid_run_count = 0

    def _on_run(graph: dict[str, Any], output: OutputSpec, dest: Path, client_name: str) -> None:
        nonlocal vid_run_count
        if dest.suffix == ".mp4":
            vid_run_count += 1
            if vid_run_count == 2:
                raise ComfyJobError("transient timeout on prof_b")

    def _video_eval(path: Path, shot: Shot) -> QCReport:
        if len(shot.video.attempts) == 0:
            return QCReport(
                passed=False,
                score=0.25,
                checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED, score=0.1)],
            )
        return QCReport(
            passed=True,
            score=0.92,
            checks=[CheckResult(name="lipsync", status=CheckStatus.PASSED, score=0.92)],
        )

    shot = _make_shot(
        "s001",
        0,
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        video=AssetState(attempts_allowed=3),
    )
    manifest = _make_manifest([shot])
    comfy = _RecordingComfy(on_run=_on_run)
    router = ProfileRouter.from_templates(templates, project.config)

    runner = ShotRunner(
        project,
        manifest,
        comfy,  # type: ignore[arg-type]
        _make_gates(video_eval=_video_eval),
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(10),
        max_concurrency=1,
        router=router,
    )
    runner.run([AssetKind.STILL, AssetKind.VIDEO])

    attempts = shot.video.attempts
    assert [a.profile_id for a in attempts] == ["prof_a", "prof_b", "prof_b"]
    assert attempts[1].strategy is RetryStrategy.ESCALATE_PROFILE
    assert attempts[1].error is not None
    assert attempts[2].strategy is RetryStrategy.ESCALATE_PROFILE
    assert attempts[2].error is None
    assert shot.video_profile == "prof_b"
    assert shot.video.status is AssetStatus.PASSED
