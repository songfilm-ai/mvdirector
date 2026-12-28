# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for SF-55 M1: expressive Frame-1 still staging and generic video_params_hook."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import pytest

from mvdirector import api
from mvdirector.comfy.profiles import (
    ProfileCapabilities,
    ProfileMetadata,
    PromptDialectSpec,
    TemporalSpec,
)
from mvdirector.comfy.workflow import Binding, OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.config import ProjectConfig
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    FaceVisibilityMode,
    Framing,
    IdentityAnchorMode,
    Manifest,
    MouthStateMode,
    QCReport,
    RawPromptOverride,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    VocalDynamics,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.planning.compiled import compile_shot_for_qc
from mvdirector.planning.prompt_lint import check_shot_invariants, lint_shot_prompts
from mvdirector.planning.renderer import (
    DEFAULT_STILL_FIELD_ORDER,
    _render_singing_still_expression_clause,
    render_still_prompt_with_report,
)
from mvdirector.planning.resolver import (
    ResolveContext,
    ResolvedShotIntent,
    resolve_shot_intent,
)
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy


def _make_manifest(
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.MEDIUM_CLOSE,
    intensity: float = 0.5,
    vocal_dynamics: VocalDynamics | None = None,
    face_visibility: FaceVisibilityMode | None = FaceVisibilityMode.FRONTAL,
    lock_mouth: bool = False,
    style: str = "Naturalistic 35mm cinema photography with tactile grain.",
    set_description: str = (
        "Dimly lit timber rehearsal room with tall industrial windows, acoustic "
        "wall panels, worn floorboards, and brass floor lamps in the background."
    ),
    lighting: str = "Warm tungsten practical lamps balanced against cool evening window fill.",
) -> tuple[Manifest, Shot]:
    lead = Character(
        name="Jordan",
        appearance="person in late twenties with dark curly hair, expressive eyes, warm olive skin",
        invariants="thin silver ring on left hand",
        wardrobe=[
            WardrobeState(
                id="base",
                description="structured charcoal wool jacket over a crisp slate linen shirt",
            )
        ],
    )
    shot = Shot(
        id="s01",
        index=0,
        start=0.0,
        end=4.0,
        num_frames=97,
        type=shot_type,
        framing=framing,
        setting="Rehearsal Room",
        character="lead" if shot_type.shows_singer else None,
        characters=["lead"] if shot_type.shows_singer else [],
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        intensity=intensity,
        lock_mouth=lock_mouth,
        vocal_dynamics=vocal_dynamics,
        still_prompt="Performer framed near the upright piano.",
        motion_prompt="Performer sings steadily while leaning slightly toward the microphone.",
        spec=ShotSpec(
            framing=framing,
            face_visibility=face_visibility,
            still_scene="Performer stands beside a vintage upright piano in a quiet corner.",
            motion_action="Performer sings steadily while leaning slightly toward the microphone.",
        ),
        audio_slice=AudioSlice(
            path="assets/audio_slices/s01.wav",
            start=0.0,
            end=4.0,
            head_handle=0.0,
        ),
    )
    manifest = Manifest(
        title="Expressive Staging Test",
        duration=12.0,
        fps=24,
        character=lead,
        characters={"lead": lead},
        visual_bible=VisualBible(
            style=style,
            palette="warm amber, deep slate, muted charcoal",
            lighting=lighting,
            settings=[
                SetDesign(
                    name="Rehearsal Room",
                    description=set_description,
                    lighting=lighting,
                )
            ],
        ),
        shots=[shot],
    )
    return manifest, shot


def test_singing_still_expression_tiers_and_lint_clean_across_styles() -> None:
    """Belt, whisper, and normal tiers emit poised upper-face staging and pass static lint."""
    belt_explicit = ResolvedShotIntent(
        shot_id="s_belt",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        mouth_state=MouthStateMode.SINGING,
        vocal_dynamics=VocalDynamics(delivery_regime="belt", intensity=0.55),
    )
    assert (
        _render_singing_still_expression_clause(belt_explicit)
        == "Lifted brows, alert expressive eyes, poise."
    )

    belt_threshold = ResolvedShotIntent(
        shot_id="s_belt_int",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        mouth_state=MouthStateMode.SINGING,
        vocal_dynamics=VocalDynamics(delivery_regime="normal", intensity=0.72),
    )
    assert (
        _render_singing_still_expression_clause(belt_threshold)
        == "Lifted brows, alert expressive eyes, poise."
    )

    whisper_explicit = ResolvedShotIntent(
        shot_id="s_whisper",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        mouth_state=MouthStateMode.SINGING,
        vocal_dynamics=VocalDynamics(delivery_regime="whisper", intensity=0.60),
    )
    assert (
        _render_singing_still_expression_clause(whisper_explicit)
        == "Softened brows, intimate gaze, gentle poise."
    )

    whisper_threshold = ResolvedShotIntent(
        shot_id="s_whisper_int",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        mouth_state=MouthStateMode.SINGING,
        vocal_dynamics=VocalDynamics(delivery_regime="normal", intensity=0.31),
    )
    assert (
        _render_singing_still_expression_clause(whisper_threshold)
        == "Softened brows, intimate gaze, gentle poise."
    )

    normal_mid = ResolvedShotIntent(
        shot_id="s_norm",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM,
        mouth_state=MouthStateMode.SINGING,
        vocal_dynamics=VocalDynamics(delivery_regime="normal", intensity=0.50),
    )
    assert (
        _render_singing_still_expression_clause(normal_mid)
        == "Engaged expressive eyes, subtle brow lift."
    )

    for shot_int, expected in (
        (0.85, "Lifted brows, alert expressive eyes, poise."),
        (0.20, "Softened brows, intimate gaze, gentle poise."),
        (0.50, "Engaged expressive eyes, subtle brow lift."),
    ):
        no_vd = ResolvedShotIntent(
            shot_id="s_fallback",
            shot_type=ShotType.LIPSYNC,
            framing=Framing.MEDIUM_CLOSE,
            shot_intensity=shot_int,
        )
        assert _render_singing_still_expression_clause(no_vd) == expected

    # End-to-end across diverse visual styles (live-action, stylized animation, monochrome)
    regimes: tuple[tuple[Literal["belt", "whisper", "normal"], float, str], ...] = (
        ("belt", 0.90, "Lifted brows, alert expressive eyes, poise."),
        ("whisper", 0.20, "Softened brows, intimate gaze, gentle poise."),
        ("normal", 0.55, "Engaged expressive eyes, subtle brow lift."),
    )
    for style_label in (
        "Naturalistic 35mm cinema photography",
        "Hand-painted watercolor animation with expressive cel ink lines",
        "High-contrast monochrome film noir with crisp silver halide grain",
    ):
        for regime, intensity, expected_clause in regimes:
            manifest, shot = _make_manifest(
                style=style_label,
                intensity=intensity,
                vocal_dynamics=VocalDynamics(delivery_regime=regime, intensity=intensity),
            )
            still_p = prompts.compose_still_prompt(manifest, shot)
            motion_p = prompts.compose_motion_prompt(manifest, shot)
            assert expected_clause in still_p
            issues = lint_shot_prompts(manifest, shot, still_prompt=still_p, motion_prompt=motion_p)
            assert issues == [], f"Unexpected lint issues for {style_label}/{regime}: {issues}"
            compiled = compile_shot_for_qc(manifest, shot, kind=AssetKind.STILL)
            inv_issues = check_shot_invariants(manifest, shot, compiled)
            assert inv_issues == []


def _make_belt_intent(
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    face_visibility: FaceVisibilityMode = FaceVisibilityMode.FRONTAL,
    mouth_state: MouthStateMode = MouthStateMode.SINGING,
    is_tight_insert: bool = False,
    is_distant_subject: bool = False,
    is_uninhabited_broll: bool = False,
    is_face_obscured: bool = False,
) -> ResolvedShotIntent:
    return ResolvedShotIntent(
        shot_id="s_ex",
        shot_type=shot_type,
        framing=Framing.CLOSE_UP,
        face_visibility=face_visibility,
        mouth_state=mouth_state,
        is_tight_insert=is_tight_insert,
        is_distant_subject=is_distant_subject,
        is_uninhabited_broll=is_uninhabited_broll,
        is_face_obscured=is_face_obscured,
        vocal_dynamics=VocalDynamics(delivery_regime="belt", intensity=0.95),
    )


def test_singing_still_expression_exclusions_and_raw_override() -> None:
    """All exclusion guards suppress expressive Frame-1 still staging cleanly."""
    for non_lipsync in (ShotType.PERFORMANCE, ShotType.BROLL):
        assert (
            _render_singing_still_expression_clause(_make_belt_intent(shot_type=non_lipsync)) == ""
        )

    for hidden_vis in (
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
        FaceVisibilityMode.HANDS_DETAIL,
        FaceVisibilityMode.OBSCURED,
        FaceVisibilityMode.NONE,
    ):
        assert (
            _render_singing_still_expression_clause(_make_belt_intent(face_visibility=hidden_vis))
            == ""
        )

    assert (
        _render_singing_still_expression_clause(
            _make_belt_intent(mouth_state=MouthStateMode.CLOSED)
        )
        == ""
    )
    assert _render_singing_still_expression_clause(_make_belt_intent(is_tight_insert=True)) == ""
    assert _render_singing_still_expression_clause(_make_belt_intent(is_distant_subject=True)) == ""
    assert (
        _render_singing_still_expression_clause(_make_belt_intent(is_uninhabited_broll=True)) == ""
    )
    assert _render_singing_still_expression_clause(_make_belt_intent(is_face_obscured=True)) == ""

    assert (
        _render_singing_still_expression_clause(
            _make_belt_intent(),
            bound_references=["repair_source", "reference_image"],
        )
        == ""
    )

    # End-to-end lock_mouth=True via resolve_shot_intent + render_still_prompt_with_report
    manifest, locked_shot = _make_manifest(
        lock_mouth=True,
        vocal_dynamics=VocalDynamics(delivery_regime="belt", intensity=0.95),
    )
    resolved_locked = resolve_shot_intent(manifest, locked_shot, kind=AssetKind.STILL)
    prompt_locked, _ = render_still_prompt_with_report(resolved_locked)
    assert "Lifted brows" not in prompt_locked

    # End-to-end raw_still_override bypasses expression injection
    raw_shot = locked_shot.model_copy(deep=True)
    raw_shot.lock_mouth = False
    raw_shot.raw_override = RawPromptOverride(
        still="Exact bespoke still prompt.",
        bypass_structured_render=True,
    )
    resolved_raw = resolve_shot_intent(manifest, raw_shot, kind=AssetKind.STILL)
    prompt_raw, _ = render_still_prompt_with_report(resolved_raw)
    assert prompt_raw == "Exact bespoke still prompt."


def test_singing_still_expression_field_order_and_tight_115w_non_eviction() -> None:
    """'expression' sits after 'character' at tier='flavor' and never evicts setting/lighting."""
    char_idx = DEFAULT_STILL_FIELD_ORDER.index("character")
    expr_idx = DEFAULT_STILL_FIELD_ORDER.index("expression")
    assert expr_idx == char_idx + 1

    # Construct a dense scene + long setting + lighting leaving zero room for flavor under 115w.
    manifest, shot = _make_manifest(
        framing=Framing.MEDIUM,
        intensity=0.90,
        vocal_dynamics=VocalDynamics(delivery_regime="belt", intensity=0.90),
        set_description=(
            "Sprawling sunlit stone conservatory with arched iron-framed skylights, "
            "weathered mosaic tiles, potted olive trees along the gallery, tall "
            "limestone columns, and distant harbor mist visible through tall paned glass"
        ),
        lighting=(
            "Late afternoon oblique golden sunlight streaming across the stone floor "
            "with crisp architectural shadows and cool ambient sky fill"
        ),
    )
    shot.spec = ShotSpec(
        framing=Framing.MEDIUM,
        face_visibility=FaceVisibilityMode.FRONTAL,
        still_scene=(
            "Performer stands beside a carved wooden music stand holding sheet pages, "
            "leaning slightly toward the sunlit gallery windows while mist drifts slowly "
            "across the distant stone courtyard outside the glass arches and ironwork."
        ),
        motion_action="Performer sings steadily toward the sunlit window.",
    )
    tight_dialect = PromptDialectSpec(
        identity_anchor_mode=IdentityAnchorMode.MINIMAL,
        still_word_budget=115,
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        context=ResolveContext(dialect=tight_dialect, reference_attached=True),
    )
    prompt, clamps = render_still_prompt_with_report(
        resolved,
        dialect=tight_dialect,
        bound_references=["reference_image"],
    )
    dropped_axes = {c.axis for c in clamps}
    assert "budget:setting" not in dropped_axes
    assert "budget:lighting" not in dropped_axes
    assert "conservatory" in prompt.lower()
    assert "oblique golden sunlight" in prompt.lower()

    relaxed_dialect = PromptDialectSpec(
        identity_anchor_mode=IdentityAnchorMode.MINIMAL,
        still_word_budget=180,
    )
    prompt_relaxed, clamps_relaxed = render_still_prompt_with_report(
        resolved,
        dialect=relaxed_dialect,
        bound_references=["reference_image"],
    )
    assert not clamps_relaxed
    assert "Jordan" in prompt_relaxed
    assert "Lifted brows, alert expressive eyes, poise." in prompt_relaxed
    assert prompt_relaxed.index("Jordan") < prompt_relaxed.index(
        "Lifted brows, alert expressive eyes, poise."
    )


class _StubComfy:
    """Fake ComfyClient capturing rendered graphs without touching a server."""

    def __init__(self) -> None:
        self.graphs: list[dict[str, Any]] = []
        self.uploads: list[Path] = []

    def ping(self) -> None:
        return None

    def upload(self, path: Path) -> str:
        self.uploads.append(path)
        return f"uploaded_{len(self.uploads)}_{path.name}"

    def run(
        self,
        graph: dict[str, Any],
        output: OutputSpec,
        destination: Path,
        *,
        job_timeout: float | None = None,
    ) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"fake-mp4")
        self.graphs.append(graph)
        return destination

    def free_memory(self) -> None:
        return None


class _PassGate:
    def evaluate(self, *_args: Any, **_kwargs: Any) -> QCReport:
        return QCReport(passed=True, score=0.95, checks=[])

    def check_summary(self) -> tuple[list[str], list[tuple[str, str]]]:
        return (["stub"], [])

    def close(self) -> None:
        return None


def _make_video_template(*, extra_inputs: tuple[str, ...] = ()) -> WorkflowTemplate:
    inputs: dict[str, list[Binding]] = {
        "positive_prompt": [Binding(node="1", field="text")],
        "negative_prompt": [Binding(node="2", field="text")],
        "seed": [Binding(node="3", field="seed")],
        "image": [Binding(node="4", field="image")],
        "width": [Binding(node="5", field="width")],
        "height": [Binding(node="5", field="height")],
        "num_frames": [Binding(node="6", field="num_frames")],
        "duration": [Binding(node="7", field="duration")],
        "fps": [Binding(node="8", field="fps")],
        "audio": [Binding(node="9", field="audio")],
        "steps": [Binding(node="10", field="steps")],
        "motion_speed": [Binding(node="11", field="motion_speed")],
        "reference_image": [Binding(node="12", field="image")],
        "prop_image_1": [Binding(node="13", field="image")],
    }
    graph: dict[str, Any] = {
        "1": {"inputs": {"text": ""}},
        "2": {"inputs": {"text": ""}},
        "3": {"inputs": {"seed": 0}},
        "4": {"inputs": {"image": ""}},
        "5": {"inputs": {"width": 1280, "height": 704}},
        "6": {"inputs": {"num_frames": 97}},
        "7": {"inputs": {"duration": 4.0}},
        "8": {"inputs": {"fps": 24}},
        "9": {"inputs": {"audio": ""}},
        "10": {"inputs": {"steps": 4}},
        "11": {"inputs": {"motion_speed": 1.0}},
        "12": {"inputs": {"image": ""}},
        "13": {"inputs": {"image": ""}},
    }
    next_id = 20
    for key in extra_inputs:
        nid = str(next_id)
        next_id += 1
        inputs[key] = [Binding(node=nid, field=key)]
        graph[nid] = {"inputs": {key: "default"}}

    bindings = WorkflowBindings(
        workflow="lipsync.api.json",
        inputs=inputs,
        output=OutputSpec(node="6", extensions=[".mp4"]),
        defaults={"steps": 4},
        profile=ProfileMetadata(
            id="lipsync",
            capabilities=ProfileCapabilities(
                modality="video",
                inputs={"single_still", "audio_stem"},
                outputs_audio=False,
            ),
            temporal=TemporalSpec(native_fps=24, max_duration_sec=10.0),
        ),
    )
    return WorkflowTemplate("lipsync", bindings, graph)


def _setup_video_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Project, Manifest, Shot, Path]:
    proj_dir = tmp_path / "proj"
    api.init_project(proj_dir)
    proj = Project.open(proj_dir)

    still_rel = "assets/stills/s01_001.png"
    still_abs = proj.path(still_rel)
    still_abs.parent.mkdir(parents=True, exist_ok=True)
    still_abs.write_bytes(b"fake-png")

    audio_rel = "assets/audio_slices/s01.wav"
    audio_abs = proj.path(audio_rel)
    audio_abs.parent.mkdir(parents=True, exist_ok=True)
    audio_abs.write_bytes(b"fake-wav")

    manifest, shot = _make_manifest(
        intensity=0.9,
        vocal_dynamics=VocalDynamics(delivery_regime="belt", intensity=0.9),
    )
    shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=11,
                prompt="still p",
                path=still_rel,
            )
        ],
    )
    shot.audio_slice = AudioSlice(path=audio_rel, start=0.0, end=4.0, head_handle=0.0)
    proj.save_manifest(manifest)

    dst = proj.path("assets/videos/s01_001.mp4")

    monkeypatch.setattr(
        ShotRunner,
        "_ensure_conditioning_audio",
        lambda self, _shot, **_k: audio_abs,
    )
    return proj, manifest, shot, dst


def test_video_params_hook_injection_precedence_reserved_and_nan_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """ShotRunner._generate_video enforces reserved keys, retry_params precedence, NaN safety."""
    proj, manifest, shot, dst = _setup_video_project(tmp_path, monkeypatch)
    comfy = _StubComfy()
    tpl = _make_video_template(
        extra_inputs=(
            "schedule_mix_steps",
            "schedule_mix_alpha",
            "extra_flag",
            "bad_nan",
            "bad_inf",
        )
    )
    gates = QualityGates(image=_PassGate(), video=_PassGate(), face_analyzer=None)  # type: ignore[arg-type]

    seen_params_snapshot: dict[str, Any] = {}

    def _hook(
        hook_shot: Shot,
        hook_tpl: WorkflowTemplate,
        current_params: Mapping[str, Any],
    ) -> dict[str, Any]:
        seen_params_snapshot.update(current_params)
        return {
            # Valid accepted params
            "schedule_mix_alpha": 0.5,
            "extra_flag": True,
            # Must NOT override retry_params already in params
            "schedule_mix_steps": 3,
            # Must NOT apply reserved keys or prefixes even when template accepts them
            "seed": 99999,
            "positive_prompt": "hijacked",
            "steps": 99,
            "motion_speed": 2.5,
            "reference_image": "evil.png",
            "prop_image_1": "evil_prop.png",
            # Must NOT apply unaccepted key or None
            "unregistered_key": 123,
            "extra_none": None,
            # Must reject non-finite floats even when accepted by template
            "bad_nan": float("nan"),
            "bad_inf": float("inf"),
        }

    runner = ShotRunner(
        proj,
        manifest,
        comfy,  # type: ignore[arg-type]
        gates,
        RetryPolicy(ProjectConfig().retry, ProjectConfig().seed, None),
        {"lipsync": tpl},
        RunBudget(10),
        video_params_hook=_hook,
    )
    attempt = Attempt(
        number=1,
        strategy=RetryStrategy.ADJUST_PARAMS,
        seed=42,
        prompt="motion p",
        params={"schedule_mix_steps": 4},
    )
    with caplog.at_level(logging.WARNING):
        runner._generate_video(shot, attempt, dst, prop_refs=[], client=comfy, profile=None)  # type: ignore[arg-type]

    assert len(comfy.graphs) == 1
    graph = comfy.graphs[0]
    assert seen_params_snapshot["seed"] == 42
    # Injected values applied
    assert graph["21"]["inputs"]["schedule_mix_alpha"] == 0.5
    assert graph["22"]["inputs"]["extra_flag"] is True
    # retry_params took precedence over hook
    assert graph["20"]["inputs"]["schedule_mix_steps"] == 4
    # Non-finite floats left at template defaults
    assert graph["23"]["inputs"]["bad_nan"] == "default"
    assert graph["24"]["inputs"]["bad_inf"] == "default"
    # Reserved keys/prefixes left untouched
    assert graph["3"]["inputs"]["seed"] == 42
    assert graph["1"]["inputs"]["text"] == "motion p"
    assert graph["10"]["inputs"]["steps"] == 4
    assert graph["11"]["inputs"]["motion_speed"] == 1.0
    assert graph["12"]["inputs"]["image"] == ""
    assert graph["13"]["inputs"]["image"] == ""
    assert "non-finite float" in caplog.text


def test_video_params_hook_fail_open_on_exception_and_bad_return(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Hook exceptions or non-mapping return values log a warning and fail open."""
    proj, manifest, shot, dst = _setup_video_project(tmp_path, monkeypatch)
    tpl = _make_video_template(extra_inputs=("schedule_mix_steps",))
    gates = QualityGates(image=_PassGate(), video=_PassGate(), face_analyzer=None)  # type: ignore[arg-type]

    def _boom_hook(*_a: Any) -> dict[str, Any]:
        raise RuntimeError("hook exploded")

    comfy_exc = _StubComfy()
    runner_exc = ShotRunner(
        proj,
        manifest,
        comfy_exc,  # type: ignore[arg-type]
        gates,
        RetryPolicy(ProjectConfig().retry, ProjectConfig().seed, None),
        {"lipsync": tpl},
        RunBudget(10),
        video_params_hook=_boom_hook,
    )
    attempt = Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=7, prompt="motion p")
    with caplog.at_level(logging.WARNING):
        runner_exc._generate_video(shot, attempt, dst, prop_refs=[], client=comfy_exc)  # type: ignore[arg-type]
    assert len(comfy_exc.graphs) == 1
    assert "video_params_hook failed" in caplog.text

    def _bad_type_hook(*_a: Any) -> Any:
        return [("schedule_mix_steps", 3)]

    comfy_bad = _StubComfy()
    runner_bad = ShotRunner(
        proj,
        manifest,
        comfy_bad,  # type: ignore[arg-type]
        gates,
        RetryPolicy(ProjectConfig().retry, ProjectConfig().seed, None),
        {"lipsync": tpl},
        RunBudget(10),
        video_params_hook=_bad_type_hook,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        runner_bad._generate_video(shot, attempt, dst, prop_refs=[], client=comfy_bad)  # type: ignore[arg-type]
    assert len(comfy_bad.graphs) == 1
    assert "instead of Mapping" in caplog.text


def test_api_generate_forwards_video_params_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """api.generate accepts video_params_hook and forwards it to ShotRunner._generate_video."""
    proj_dir = tmp_path / "api_proj"
    api.init_project(proj_dir)
    proj = Project.open(proj_dir)

    still_rel = "assets/stills/s01_001.png"
    still_abs = proj.path(still_rel)
    still_abs.parent.mkdir(parents=True, exist_ok=True)
    still_abs.write_bytes(b"fake-png")

    audio_rel = "assets/audio_slices/s01.wav"
    audio_abs = proj.path(audio_rel)
    audio_abs.parent.mkdir(parents=True, exist_ok=True)
    audio_abs.write_bytes(b"fake-wav")

    manifest, shot = _make_manifest(
        intensity=0.88,
        vocal_dynamics=VocalDynamics(delivery_regime="belt", intensity=0.88),
    )
    shot.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=11,
                prompt="still p",
                path=still_rel,
            )
        ],
    )
    shot.video = AssetState(attempts_allowed=2)
    shot.audio_slice = AudioSlice(path=audio_rel, start=0.0, end=4.0, head_handle=0.0)
    proj.save_manifest(manifest)

    tpl = _make_video_template(extra_inputs=("schedule_mix_steps", "schedule_mix_alpha"))
    comfy = _StubComfy()

    class _FakeProvider:
        def lease(self, _proj: Project) -> Any:
            return nullcontext(comfy)

    monkeypatch.setattr(
        api,
        "_load_templates_and_router",
        lambda *_a, **_k: ({"lipsync": tpl}, None),
    )
    monkeypatch.setattr(
        api,
        "build_quality_gates",
        lambda *_a, **_k: QualityGates(image=_PassGate(), video=_PassGate(), face_analyzer=None),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(ShotRunner, "_ensure_conditioning_audio", lambda self, _s, **_k: audio_abs)
    # Hermetic: no language model, so the pre-generation LLM ping never touches the network.
    monkeypatch.setattr(api, "_build_project_llm", lambda *_a, **_k: None)

    hook_calls: list[str] = []

    def _api_hook(
        hook_shot: Shot,
        hook_tpl: WorkflowTemplate,
        _current: Mapping[str, Any],
    ) -> dict[str, Any]:
        hook_calls.append(hook_shot.id)
        if hook_tpl.accepts("schedule_mix_steps") and hook_tpl.accepts("schedule_mix_alpha"):
            return {"schedule_mix_steps": 3, "schedule_mix_alpha": 0.5}
        return {}

    result = api.generate(
        proj_dir,
        [AssetKind.VIDEO],
        shots=["s01"],
        skip_preflight=True,
        comfy_provider=_FakeProvider(),  # type: ignore[arg-type]
        video_params_hook=_api_hook,
    )
    assert hook_calls == ["s01"]
    assert len(comfy.graphs) == 1
    assert comfy.graphs[0]["20"]["inputs"]["schedule_mix_steps"] == 3
    assert comfy.graphs[0]["21"]["inputs"]["schedule_mix_alpha"] == 0.5
    assert result.manifest.shot("s01").video.status is AssetStatus.PASSED
