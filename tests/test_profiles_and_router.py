# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for profile envelopes, quantizers, workflow profiles, router, roles, and dialects."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from mvdirector.comfy.profiles import (
    QUANTIZERS,
    ProfileCapabilities,
    ProfileMetadata,
    PromptDialectSpec,
    ResolutionSpec,
    ResolvedProfile,
    ResourceSpec,
    TemporalSpec,
    frames_for,
    quantize_frames,
    snap_size,
)
from mvdirector.comfy.router import PolicyFilter, ProfileRouter, load_profile_registry
from mvdirector.comfy.workflow import Binding, OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.config import (
    PolicyConfig,
    ProfileEntryConfig,
    ProfileEscalationRule,
    ProjectConfig,
    RoutingConfig,
    RoutingRuleConfig,
    VideoConfig,
)
from mvdirector.errors import ConfigError
from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    Framing,
    ImageRole,
    Manifest,
    PaletteMode,
    Shot,
    ShotType,
    VideoRole,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.planning.planner import infer_shot_roles
from mvdirector.project import Project

ROOT = Path(__file__).resolve().parent.parent
BUNDLED_WORKFLOWS_DIR = ROOT / "src" / "mvdirector" / "templates" / "workflows"


def _make_shot(**overrides: Any) -> Shot:
    payload: dict[str, Any] = {
        "id": "s001",
        "index": 0,
        "start": 10.0,
        "end": 13.0,
        "type": ShotType.LIPSYNC,
        "framing": Framing.CLOSE_UP,
        "still_prompt": "Close-up of the singer in cobalt light.",
        "motion_prompt": "The singer performs with subtle head motion.",
        "audio_slice": AudioSlice(
            path="assets/audio_slices/s001.wav",
            start=10.0,
            end=13.0,
            head_handle=0.0,
        ),
        "num_frames": 73,
    }
    payload.update(overrides)
    return Shot(**payload)


def _make_template(
    name: str,
    *,
    inputs: dict[str, list[Binding]] | None = None,
    extensions: list[str] | None = None,
    workflow: str = "graph.api.json",
    profile: ProfileMetadata | None = None,
) -> WorkflowTemplate:
    bindings = WorkflowBindings(
        workflow=workflow,
        inputs=inputs
        or {
            "positive_prompt": [Binding(node="1", field="text")],
            "seed": [Binding(node="2", field="seed")],
        },
        output=OutputSpec(node="9", extensions=extensions or [".png"]),
        profile=profile,
    )
    return WorkflowTemplate(name, bindings, graph={})


def _make_resolved(
    profile_id: str,
    *,
    modality: str = "video",
    inputs: set[str] | None = None,
    outputs_audio: bool | None = None,
    audio_source: str = "default",
    supports_nag: bool = True,
    temporal: TemporalSpec | None = None,
    resolution: ResolutionSpec | None = None,
    prompt_dialect: PromptDialectSpec | None = None,
    resources: ResourceSpec | None = None,
    extensions: dict[str, Any] | None = None,
) -> ResolvedProfile:
    cap_inputs = set(inputs or set())
    if outputs_audio is None:
        outputs_audio = bool({"audio_stem", "audio_video"} & cap_inputs)
    meta = ProfileMetadata(
        id=profile_id,
        capabilities=ProfileCapabilities(
            modality=modality,  # type: ignore[arg-type]
            inputs=cap_inputs,  # type: ignore[arg-type]
            outputs_audio=outputs_audio,
            audio_source=audio_source,  # type: ignore[arg-type]
            supports_nag=supports_nag,
        ),
        temporal=temporal or TemporalSpec(),
        resolution=resolution or ResolutionSpec(),
        prompt_dialect=prompt_dialect or PromptDialectSpec(),
        resources=resources or ResourceSpec(),
        extensions=extensions or {},
    )
    ext = ".png" if modality == "image" else ".mp4"
    return ResolvedProfile(
        profile_id=profile_id,
        template=_make_template(profile_id, extensions=[ext], profile=meta),
        metadata=meta,
    )


# ------------------------------------------------------------------ quantizers & frame math


def test_quantizer_registry_covers_all_canonical_names() -> None:
    assert set(QUANTIZERS) == {"exact", "4n+1", "8n+1", "17k+5", "fixed", "linear"}


@pytest.mark.parametrize(
    ("quantizer", "duration", "fps", "kwargs", "expected"),
    [
        ("exact", 2.0, 24, {}, 48),
        ("exact", 0.0, 24, {}, 1),
        ("4n+1", 2.0, 24, {}, frames_for(2.0, 24, 4, 1)),
        ("8n+1", 3.0, 24, {}, 73),
        ("17k+5", 2.0, 24, {}, frames_for(2.0, 24, 17, 5)),
        ("fixed", 4.5, 24, {"fixed_frames": 81}, 81),
        ("linear", 2.0, 24, {"frame_multiple": 6, "frame_offset": 2}, frames_for(2.0, 24, 6, 2)),
        ("linear", 2.0, 24, {}, 49),  # fallback_multiple=8, fallback_offset=1
    ],
)
def test_quantize_frames_all_modes(
    quantizer: str,
    duration: float,
    fps: int,
    kwargs: dict[str, Any],
    expected: int,
) -> None:
    spec = TemporalSpec(quantizer=quantizer, **kwargs)  # type: ignore[arg-type]
    assert quantize_frames(duration, fps, spec) == expected


def test_quantize_frames_clamps_min_max_duration_and_negative_zero() -> None:
    spec = TemporalSpec(quantizer="exact", min_duration_sec=1.5, max_duration_sec=5.0)
    assert quantize_frames(0.0, 24, spec) == 36
    assert quantize_frames(-2.0, 24, spec) == 36
    assert quantize_frames(12.0, 24, spec) == 120

    linear_zero = quantize_frames(-1.0, 24, TemporalSpec(quantizer="linear"))
    assert linear_zero == 9


@pytest.mark.parametrize(
    ("duration", "fps", "spec"),
    [
        (float("nan"), 24, TemporalSpec(quantizer="exact")),
        (float("inf"), 24, TemporalSpec(quantizer="exact")),
        (float("-inf"), 24, TemporalSpec(quantizer="exact")),
        (True, 24, TemporalSpec(quantizer="exact")),
        (2.0, 0, TemporalSpec(quantizer="exact")),
        (2.0, -24, TemporalSpec(quantizer="exact")),
        (2.0, True, TemporalSpec(quantizer="exact")),
        (2.0, 24, TemporalSpec(quantizer="fixed", fixed_frames=None)),
    ],
)
def test_quantize_frames_rejects_invalid_inputs(
    duration: Any, fps: Any, spec: TemporalSpec
) -> None:
    with pytest.raises(ConfigError):
        quantize_frames(duration, fps, spec)


def test_resolved_profile_effective_fps_and_quantize_frames() -> None:
    video_cfg = VideoConfig(fps=24, i2v_fps=12, frame_multiple=8, frame_offset=1)

    native_25 = _make_resolved(
        "lipsync_25fps", temporal=TemporalSpec(native_fps=25, quantizer="exact")
    )
    assert native_25.effective_fps(video_cfg, is_lipsync=False) == 25
    assert native_25.quantize_frames(2.0, video_cfg, is_lipsync=True) == 50

    generic_video = _make_resolved("generic_vid", temporal=TemporalSpec(quantizer="linear"))
    assert generic_video.effective_fps(video_cfg, is_lipsync=False) == 12
    assert generic_video.effective_fps(video_cfg, is_lipsync=True) == 24
    assert generic_video.effective_fps(None) == 24


# ------------------------------------------------------------------ size resolution & digest


def test_resolve_size_draft_overrides_and_edge_bounds() -> None:
    profile = _make_resolved(
        "i2v",
        resolution=ResolutionSpec(size_multiple=64, min_dim=512, max_long_edge=1920),
    )

    # Explicit draft_width / draft_height returned verbatim (skipping min_dim & size_multiple).
    cfg_explicit_draft = VideoConfig(
        width=1280,
        height=720,
        draft_width=500,
        draft_height=280,
        size_multiple=64,
    )
    assert profile.resolve_size(1280, 720, draft=True, fallback_video_cfg=cfg_explicit_draft) == (
        500,
        280,
    )

    # draft=True skips min_dim and honors fallback size_multiple=1 when set.
    cfg_draft_mult1 = VideoConfig(width=640, height=360, size_multiple=1)
    assert profile.resolve_size(640, 360, draft=True, fallback_video_cfg=cfg_draft_mult1) == (
        320,
        180,
    )

    # Non-draft upscales below min_dim proportionally and snaps without exceeding max_long_edge.
    upscaled = profile.resolve_size(320, 180, draft=False)
    assert min(upscaled) >= 512
    assert upscaled[0] % 64 == 0 and upscaled[1] % 64 == 0
    assert max(upscaled) <= 1920

    # Downscales above max_long_edge / max_short_edge with even floor and snaps within cap.
    capped = _make_resolved(
        "capped",
        resolution=ResolutionSpec(size_multiple=64, max_short_edge=720, max_long_edge=1280),
    )
    w, h = capped.resolve_size(2560, 1440, draft=False)
    assert max(w, h) <= 1280
    assert min(w, h) <= 720
    assert w % 64 == 0 and h % 64 == 0
    assert snap_size(1280, 720, 64) == (1280, 704)


def test_workflow_template_digest_is_deterministic_with_multi_item_inputs_set() -> None:
    items = ("single_still", "multi_image_ref", "audio_stem", "first_last_frame", "layout_sketch")
    tpl_a = _make_template(
        "r2v",
        extensions=[".mp4"],
        profile=ProfileMetadata(
            capabilities=ProfileCapabilities(modality="video", inputs=set(items)),
        ),
    )
    tpl_b = _make_template(
        "r2v",
        extensions=[".mp4"],
        profile=ProfileMetadata(
            capabilities=ProfileCapabilities(modality="video", inputs=set(reversed(items))),
        ),
    )
    assert tpl_a.digest() == tpl_b.digest()
    dumped = tpl_a.bindings.model_dump(mode="json")
    assert dumped["profile"]["capabilities"]["inputs"] == sorted(items)


# ------------------------------------------------------------------ metadata & config validation


def test_profile_and_routing_models_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProfileMetadata(unknown_field="x")  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProfileCapabilities(modality="image", extra_cap=True)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        TemporalSpec(extra_temp=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ResolutionSpec(extra_res=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        PromptDialectSpec(extra_dialect=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ResourceSpec(extra_res=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProfileEntryConfig(workflow="a.bindings.json", unknown=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RoutingRuleConfig(profile="p1", unknown=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        PolicyConfig(unknown=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProfileEscalationRule(
            from_profile="*",
            on_failed_checks=["lipsync"],
            to_profiles=["p2"],
            unknown=1,  # type: ignore[call-arg]
        )


@pytest.mark.parametrize(
    "bad_workflow",
    [
        "",
        "   ",
        "../outside.bindings.json",
        "/abs/wf.bindings.json",
        "wf\n.bindings.json",
        "a\x00b",
    ],
)
def test_profile_entry_workflow_rejects_traversal_blank_and_control_chars(
    bad_workflow: str,
) -> None:
    with pytest.raises(ValidationError):
        ProfileEntryConfig(workflow=bad_workflow)


@pytest.mark.parametrize("bad_id", ["", "../bad", "bad/id", "-dash", "bad id", "valid\n"])
def test_safe_id_enforced_across_profile_and_routing_configs(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        ProfileMetadata(id=bad_id)
    with pytest.raises(ValidationError):
        RoutingRuleConfig(profile=bad_id)
    with pytest.raises(ValidationError):
        RoutingRuleConfig(profile="valid", roles=[bad_id])
    with pytest.raises(ValidationError):
        PolicyConfig(blocked_profiles=[bad_id])
    with pytest.raises(ValidationError):
        PolicyConfig(allowed_profiles=[bad_id])
    with pytest.raises(ValidationError):
        ProfileEscalationRule(
            from_profile=bad_id,
            on_failed_checks=["lipsync"],
            to_profiles=["valid"],
        )
    with pytest.raises(ValidationError):
        ProfileEscalationRule(
            from_profile="*",
            on_failed_checks=["lipsync"],
            to_profiles=[bad_id],
        )
    with pytest.raises(ValidationError):
        ProjectConfig(profiles={bad_id: ProfileEntryConfig(workflow="a.bindings.json")})


def test_bool_and_bounds_validations_across_specs() -> None:
    with pytest.raises(ValidationError):
        TemporalSpec(native_fps=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TemporalSpec(min_duration_sec=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TemporalSpec(min_duration_sec=5.0, max_duration_sec=2.0)

    with pytest.raises(ValidationError):
        ResolutionSpec(size_multiple=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ResolutionSpec(max_short_edge=1280, max_long_edge=720)
    with pytest.raises(ValidationError):
        ResolutionSpec(aspect_presets={"square": (True, 512)})  # type: ignore[dict-item]
    with pytest.raises(ValidationError):
        ResolutionSpec(aspect_presets={"": (512, 512)})
    with pytest.raises(ValidationError):
        ResolutionSpec(aspect_presets={"tiny": (1, 512)})

    with pytest.raises(ValidationError):
        PromptDialectSpec(max_prompt_chars=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RoutingRuleConfig(profile="p1", min_intensity=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RoutingRuleConfig(profile="p1", min_intensity=0.8, max_intensity=0.3)
    with pytest.raises(ValidationError):
        ProfileEscalationRule(
            from_profile="*",
            on_failed_checks=["lipsync"],
            to_profiles=["p2"],
            min_failures=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        VideoConfig(step_down_fps=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VideoConfig(paper_grain_strength=False)  # type: ignore[arg-type]


def test_routing_rule_unknown_target_profile_rejected() -> None:
    with pytest.raises(ValidationError, match="not defined in profiles or comfy.workflows"):
        ProjectConfig(
            routing=RoutingConfig(
                rules=[RoutingRuleConfig(modality="video", profile="nonexistent_profile")]
            )
        )


def test_profile_metadata_merge_override_preserves_unset_fields() -> None:
    base = ProfileMetadata(
        id="base_video",
        capabilities=ProfileCapabilities(
            modality="video",
            inputs={"single_still", "audio_stem"},
            outputs_audio=True,
            supports_nag=False,
        ),
        temporal=TemporalSpec(native_fps=24, quantizer="8n+1", min_duration_sec=1.0),
        resolution=ResolutionSpec(size_multiple=64, min_dim=256, max_long_edge=1920),
        prompt_dialect=PromptDialectSpec(
            motion_cue="Continuous physical motion.", disable_negative_when_distilled=True
        ),
        resources=ResourceSpec(vram_class="48gb"),
        extensions={"custom_flag": True, "keep_me": "yes"},
    )
    override = ProfileMetadata(
        temporal=TemporalSpec(max_duration_sec=12.0),
        resources=ResourceSpec(vram_class="80gb"),
        extensions={"custom_flag": False},
    )
    merged = base.merge_override(override)
    assert merged.id == "base_video"
    assert merged.temporal.native_fps == 24
    assert merged.temporal.quantizer == "8n+1"
    assert merged.temporal.max_duration_sec == 12.0
    assert merged.resolution.size_multiple == 64
    assert merged.prompt_dialect.motion_cue == "Continuous physical motion."
    assert merged.resources.vram_class == "80gb"
    assert merged.extensions == {"custom_flag": False, "keep_me": "yes"}


# ------------------------------------------------------------------ effective_profile


def test_effective_profile_infers_legacy_capabilities_and_model_hints() -> None:
    b = [Binding(node="1", field="f")]

    still_tpl = _make_template(
        "still",
        inputs={
            "positive_prompt": b,
            "reference_image": b,
            "set_image": b,
            "sketch_image": b,
            "mask_image": b,
        },
        extensions=[".png"],
    )
    still_meta = still_tpl.effective_profile()
    assert still_meta.capabilities is not None
    assert still_meta.capabilities.modality == "image"
    assert still_meta.capabilities.inputs == {
        "single_still",
        "edit_source",
        "multi_image_ref",
        "layout_sketch",
        "inpaint_mask",
    }
    assert still_meta.capabilities.outputs_audio is False

    hero_tpl = _make_template(
        "hero_video",
        workflow="hero_video.api.json",
        inputs={"image": b, "end_image": b, "num_frames": b, "fps": b},
        extensions=[".mp4"],
    )
    hero_meta = hero_tpl.effective_profile()
    assert hero_meta.capabilities is not None
    assert hero_meta.capabilities.modality == "video"
    assert hero_meta.capabilities.inputs == {"single_still", "first_last_frame"}
    assert hero_meta.capabilities.supports_nag is True
    assert hero_meta.resolution.size_multiple is None

    lipsync_tpl = _make_template(
        "lipsync",
        workflow="audio_driven.api.json",
        inputs={"image": b, "audio": b, "num_frames": b},
        extensions=[".mp4"],
    )
    ls_meta = lipsync_tpl.effective_profile()
    assert ls_meta.capabilities is not None
    assert ls_meta.capabilities.outputs_audio is True
    # Grid, NAG support and latent sizing are never guessed from workflow names.
    assert ls_meta.capabilities.supports_nag is True
    assert ls_meta.capabilities.requires_latent_size is False
    assert ls_meta.resolution.size_multiple is None

    duet_tpl = _make_template(
        "lipsync_duet",
        workflow="duet.api.json",
        inputs={"image": b, "audio": b, "audio_2": b, "mask_1": b, "mask_2": b, "driving_video": b},
        extensions=[".mp4"],
    )
    duet_meta = duet_tpl.effective_profile()
    assert duet_meta.capabilities is not None
    assert duet_meta.capabilities.requires_latent_size is False
    assert {"single_still", "audio_stem", "duet_audio_masks", "driving_video"}.issubset(
        duet_meta.capabilities.inputs
    )


def test_effective_profile_ignores_workflow_names_and_honors_explicit_profile() -> None:
    b = [Binding(node="1", field="f")]
    inputs = {"image": b, "audio": b, "num_frames": b}
    plain = _make_template("lipsync", workflow="any_vendor_lipsync.api.json", inputs=inputs)
    renamed = _make_template("other", workflow="something_else.api.json", inputs=inputs)
    assert plain.effective_profile().model_dump(
        exclude={"id"}
    ) == renamed.effective_profile().model_dump(exclude={"id"})

    explicit = WorkflowTemplate(
        "lipsync",
        WorkflowBindings.model_validate(
            {
                "workflow": "lipsync.api.json",
                "inputs": {
                    "image": [{"node": "1", "field": "f"}],
                    "audio": [{"node": "1", "field": "f"}],
                },
                "output": {"node": "9", "extensions": [".mp4"]},
                "profile": {
                    "capabilities": {
                        "modality": "video",
                        "inputs": ["single_still", "audio_stem"],
                        "supports_nag": False,
                        "requires_latent_size": True,
                    },
                    "resolution": {"size_multiple": 64},
                },
            }
        ),
        graph={},
    )
    meta = explicit.effective_profile()
    assert meta.capabilities is not None
    assert meta.capabilities.supports_nag is False
    assert meta.capabilities.requires_latent_size is True
    assert meta.resolution.size_multiple == 64
    # An explicit capability block declares its inputs exactly.
    assert meta.capabilities.inputs == {"single_still", "audio_stem"}


@pytest.mark.parametrize(
    ("filename", "modality", "inputs"),
    [
        ("t2i.bindings.json", "image", set()),
        ("still.bindings.json", "image", {"single_still", "multi_image_ref", "edit_source"}),
        ("lipsync.bindings.json", "video", {"single_still", "audio_stem"}),
        ("i2v.bindings.json", "video", {"single_still"}),
    ],
)
def test_starter_bindings_are_model_neutral(filename: str, modality: str, inputs: set[str]) -> None:
    raw = (BUNDLED_WORKFLOWS_DIR / filename).read_text(encoding="utf-8")
    bindings = WorkflowBindings.model_validate_json(raw)
    assert bindings.profile is not None
    stem = filename.removesuffix(".bindings.json")
    meta = WorkflowTemplate(stem, bindings, graph={}).effective_profile()
    assert meta.id == stem
    assert meta.capabilities is not None
    assert meta.capabilities.modality == modality
    assert meta.capabilities.inputs == inputs
    # Starters defer grids and prompt wording to project.yaml and declare no extension metadata.
    assert meta.resolution.size_multiple is None
    assert meta.prompt_dialect.still_cue is None and meta.prompt_dialect.motion_cue is None
    assert meta.extensions == {}


def test_bundled_workflow_folder_ships_starters_plus_listed_legacy_files() -> None:
    from mvdirector.compat.legacy import LEGACY_TEMPLATE_FILES

    shipped = {p.name for p in BUNDLED_WORKFLOWS_DIR.glob("*.bindings.json")}
    starters = {
        "i2v.bindings.json",
        "lipsync.bindings.json",
        "still.bindings.json",
        "t2i.bindings.json",
    }
    # Every non-starter template must be a deprecated legacy file tracked for 2.0 removal.
    assert shipped == starters | set(LEGACY_TEMPLATE_FILES)


# ------------------------------------------------------------------ PolicyFilter & ProfileRouter


def test_policy_filter_enforces_hardware_lists_and_external_hook() -> None:
    p_small = _make_resolved(
        "p_small",
        resources=ResourceSpec(vram_class="24gb"),
        extensions={"group": "alpha"},
    )
    p_mid = _make_resolved(
        "p_mid",
        resources=ResourceSpec(vram_class="48gb"),
        extensions={"group": "beta"},
    )
    p_large = _make_resolved(
        "p_large",
        resources=ResourceSpec(vram_class="80gb"),
        extensions={"group": "gamma"},
    )

    # Permissive defaults allow all three.
    default_filter = PolicyFilter()
    assert all(default_filter.allows(p) for p in (p_small, p_mid, p_large))

    assert not PolicyFilter(PolicyConfig(max_vram_class="48gb")).allows(p_large)
    assert PolicyFilter(PolicyConfig(max_vram_class="48gb")).allows(p_mid)

    assert not PolicyFilter(PolicyConfig(blocked_profiles=["p_small"])).allows(p_small)
    allow_only = PolicyFilter(PolicyConfig(allowed_profiles=["p_small"]))
    assert allow_only.allows(p_small)
    assert not allow_only.allows(p_mid)

    hook_filter = PolicyFilter(
        profile_filter=lambda p: "beta excluded" if p.extensions.get("group") == "beta" else None
    )
    assert hook_filter.allows(p_small)
    assert not hook_filter.allows(p_mid)
    assert hook_filter.rejection_reason(p_mid) == "beta excluded"


def test_router_ordered_rules_precedence_and_still_only_multi_ref_check() -> None:
    still_single = _make_resolved("still_single", modality="image", inputs={"single_still"})
    still_multi = _make_resolved(
        "still_multi", modality="image", inputs={"single_still", "multi_image_ref"}
    )
    vid_i2v = _make_resolved("vid_i2v", modality="video", inputs={"single_still"})
    vid_ls = _make_resolved(
        "vid_ls", modality="video", inputs={"single_still", "audio_stem"}, outputs_audio=True
    )

    routing = RoutingConfig(
        rules=[
            RoutingRuleConfig(
                modality="image",
                roles=["scene_still"],
                profile="still_single",
            ),
            RoutingRuleConfig(
                modality="image",
                roles=["scene_still"],
                profile="still_multi",
            ),
            RoutingRuleConfig(
                modality="video",
                min_intensity=0.8,
                style_tags=["synthwave"],
                requires_audio=False,
                profile="vid_i2v",
            ),
        ]
    )
    router = ProfileRouter(
        {
            "still_single": still_single,
            "still_multi": still_multi,
            "vid_i2v": vid_i2v,
            "vid_ls": vid_ls,
        },
        routing=routing,
        has_explicit_profiles=True,
    )

    # requires_multi_image_ref=True skips still_single (lacks capability) and hits still_multi,
    # whereas VIDEO resolution does NOT enforce requires_multi_image_ref.
    multi_shot = _make_shot(
        type=ShotType.PERFORMANCE,
        image_role=ImageRole.SCENE_STILL,
        video_role=VideoRole.HIGH_ENERGY_CUT,
        requires_multi_image_ref=True,
        intensity=0.9,
    )
    assert router.resolve(multi_shot, AssetKind.STILL).profile_id == "still_multi"
    assert (
        router.resolve(multi_shot, AssetKind.VIDEO, style_tags_context="Dark synthwave").profile_id
        == "vid_i2v"
    )


def test_router_lipsync_skip_rule_and_legacy_preservation() -> None:
    profiles = {
        "lipsync": _make_resolved(
            "lipsync", modality="video", inputs={"single_still", "audio_stem"}
        ),
        "i2v": _make_resolved("i2v", modality="video", inputs={"single_still"}),
    }

    # Legacy mode (no video_role, no explicit profiles, no rules): WIDE LIPSYNC keeps audio!
    legacy_router = ProfileRouter(profiles)
    wide_legacy = _make_shot(type=ShotType.LIPSYNC, framing=Framing.WIDE)
    assert legacy_router.resolve(wide_legacy, AssetKind.VIDEO).profile_id == "lipsync"

    # Active skip rule (video_role set or explicit profiles): wide, rear-view, silhouette,
    # non-vocal, and mouth-hidden VideoRoles route to non-lipsync i2v.
    active_router = ProfileRouter(profiles, has_explicit_profiles=True)
    for shot in (
        _make_shot(
            type=ShotType.LIPSYNC,
            framing=Framing.WIDE,
            video_role=VideoRole.VOCAL_LIPSYNC_CLOSEUP,
        ),
        _make_shot(
            type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
            still_prompt="Over the shoulder view from behind.",
            video_role=VideoRole.VOCAL_LIPSYNC_CLOSEUP,
        ),
        _make_shot(
            type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
            still_prompt="Backlit silhouette against neon rain.",
            video_role=VideoRole.VOCAL_LIPSYNC_CLOSEUP,
        ),
        _make_shot(type=ShotType.PERFORMANCE, framing=Framing.CLOSE_UP),
        _make_shot(
            type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
            video_role=VideoRole.HIGH_ENERGY_CUT,
        ),
        _make_shot(
            type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
            video_role=VideoRole.FIRST_LAST_HERO,
        ),
    ):
        assert active_router.resolve(shot, AssetKind.VIDEO).profile_id == "i2v"

    # Disabling skip_lipsync_when_mouth_hidden keeps lip-sync audio requirement.
    no_skip_router = ProfileRouter(
        profiles,
        routing=RoutingConfig(skip_lipsync_when_mouth_hidden=False),
        has_explicit_profiles=True,
    )
    assert no_skip_router.resolve(wide_legacy, AssetKind.VIDEO).profile_id == "lipsync"


def test_router_per_shot_override_validation_and_exclusion() -> None:
    profiles = {
        "still": _make_resolved("still", modality="image", inputs={"single_still"}),
        "blocked_still": _make_resolved(
            "blocked_still",
            modality="image",
            inputs={"single_still"},
            extensions={"blocked": True},
        ),
        "i2v": _make_resolved("i2v", modality="video", inputs={"single_still"}),
    }
    router = ProfileRouter(
        profiles,
        profile_filter=lambda p: "blocked externally" if p.extensions.get("blocked") else None,
    )

    with pytest.raises(ConfigError, match="not defined"):
        router.resolve(_make_shot(image_profile_override="missing"), AssetKind.STILL)

    with pytest.raises(ConfigError, match="blocked by policy"):
        router.resolve(_make_shot(image_profile_override="blocked_still"), AssetKind.STILL)

    with pytest.raises(ConfigError, match="capabilities"):
        router.resolve(_make_shot(video_profile_override="still"), AssetKind.VIDEO)

    # Excluding the override falls through to normal resolution.
    resolved = router.resolve(
        _make_shot(image_profile_override="blocked_still"),
        AssetKind.STILL,
        exclude_profiles={"blocked_still"},
    )
    assert resolved.profile_id == "still"


def test_router_legacy_slot_precedence_matches_historic_order() -> None:
    profiles = {
        "still": _make_resolved("still", modality="image", inputs={"single_still"}),
        "t2i": _make_resolved("t2i", modality="image", inputs=set()),
        "lipsync_duet": _make_resolved(
            "lipsync_duet",
            modality="video",
            inputs={"single_still", "audio_stem", "duet_audio_masks"},
        ),
        "draft_video": _make_resolved("draft_video", modality="video", inputs={"single_still"}),
        "hero_video": _make_resolved("hero_video", modality="video", inputs={"single_still"}),
        "broll_video": _make_resolved("broll_video", modality="video", inputs={"single_still"}),
        "lipsync": _make_resolved(
            "lipsync", modality="video", inputs={"single_still", "audio_stem"}
        ),
        "i2v": _make_resolved("i2v", modality="video", inputs={"single_still"}),
    }
    router = ProfileRouter(profiles, opening_seconds=8.0)

    # Still slots: singer -> still, broll -> t2i.
    assert (
        router.resolve(_make_shot(type=ShotType.PERFORMANCE), AssetKind.STILL).profile_id == "still"
    )
    assert router.resolve(_make_shot(type=ShotType.BROLL), AssetKind.STILL).profile_id == "t2i"

    # Duet lipsync beats draft/hero.
    duet = _make_shot(start=1.0, end=4.0, type=ShotType.LIPSYNC, singers=["elias", "odalie"])
    assert router.resolve(duet, AssetKind.VIDEO, draft=True).profile_id == "lipsync_duet"

    # Draft video on non-lipsync; lipsync jumps past draft_video lacking audio -> lipsync.
    perf_shot = _make_shot(start=1.0, end=4.0, type=ShotType.PERFORMANCE)
    assert router.resolve(perf_shot, AssetKind.VIDEO, draft=True).profile_id == "draft_video"
    solo_ls = _make_shot(start=1.0, end=4.0, type=ShotType.LIPSYNC)
    assert router.resolve(solo_ls, AssetKind.VIDEO, draft=True).profile_id == "lipsync"

    # Opening shot (non-lipsync) -> hero_video; broll -> broll_video; standard non-opening -> i2v.
    assert router.resolve(perf_shot, AssetKind.VIDEO, draft=False).profile_id == "hero_video"
    assert (
        router.resolve(
            _make_shot(start=12.0, end=15.0, type=ShotType.BROLL), AssetKind.VIDEO
        ).profile_id
        == "broll_video"
    )
    assert (
        router.resolve(
            _make_shot(start=12.0, end=15.0, type=ShotType.PERFORMANCE), AssetKind.VIDEO
        ).profile_id
        == "i2v"
    )


def test_load_profile_registry_merges_config_overrides(project: Project) -> None:
    project.config.profiles["custom_ls"] = ProfileEntryConfig(
        workflow="lipsync",
        resources=ResourceSpec(vram_class="80gb"),
        extensions={"custom_key": "custom_val"},
    )
    registry = load_profile_registry(project)
    assert "custom_ls" in registry
    assert registry["custom_ls"].resources.vram_class == "80gb"
    assert registry["custom_ls"].extensions == {"custom_key": "custom_val"}
    assert "audio_stem" in registry["custom_ls"].capabilities.inputs


# ------------------------------------------------------------------ planner roles & prompt dialects


def test_infer_shot_roles_derives_roles_and_multi_ref_without_model_names() -> None:
    # Solo singer with has_anchors=True must NOT force requires_multi_image_ref.
    solo_ls = infer_shot_roles(
        _make_shot(type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP, characters=["elias"]),
        has_vocals=True,
        has_anchors=True,
    )
    assert solo_ls.image_role is ImageRole.SCENE_STILL
    assert solo_ls.video_role is VideoRole.VOCAL_LIPSYNC_CLOSEUP
    assert solo_ls.requires_audio_input is True
    assert solo_ls.requires_multi_image_ref is False

    # Multi-character or props sets requires_multi_image_ref=True.
    two_shot = infer_shot_roles(
        _make_shot(
            type=ShotType.PERFORMANCE,
            framing=Framing.MEDIUM,
            characters=["elias", "odalie"],
            intensity=0.5,
        ),
        has_vocals=False,
        has_anchors=True,
    )
    assert two_shot.requires_multi_image_ref is True
    assert two_shot.video_role is VideoRole.MULTI_REF_PERFORMANCE

    # Wide / rear-view / silhouette / no-vocals LIPSYNC does NOT become VOCAL_LIPSYNC_CLOSEUP.
    for variant in (
        _make_shot(type=ShotType.LIPSYNC, framing=Framing.WIDE),
        _make_shot(
            type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
            still_prompt="Over the shoulder view from behind.",
        ),
        _make_shot(
            type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
            still_prompt="Dark silhouette against stage strobes.",
        ),
    ):
        inferred = infer_shot_roles(variant, has_vocals=True, has_anchors=False)
        assert inferred.video_role is not VideoRole.VOCAL_LIPSYNC_CLOSEUP
        assert inferred.requires_audio_input is False

    # End frame -> FIRST_LAST_HERO; sketch on b-roll -> ILLUSTRATED_KEYFRAME; reverse -> PLATE.
    flf = infer_shot_roles(
        _make_shot(
            type=ShotType.BROLL,
            framing=Framing.WIDE,
            setting="Stage",
            end_frame_path="assets/end/s001.png",
            intensity=0.8,
        )
    )
    assert flf.image_role is ImageRole.LOCATION_PLATE
    assert flf.video_role is VideoRole.FIRST_LAST_HERO
    assert flf.requires_first_last_frame is True

    sketch_broll = infer_shot_roles(
        _make_shot(
            type=ShotType.BROLL,
            sketch_image="assets/sketches/s001.png",
            intensity=0.3,
        )
    )
    assert sketch_broll.image_role is ImageRole.ILLUSTRATED_KEYFRAME
    assert sketch_broll.video_role is VideoRole.ATMOSPHERIC_CUTAWAY
    assert sketch_broll.requires_layout_sketch is True

    reverse = infer_shot_roles(_make_shot(plate_angle="reverse", driving_video="assets/drive.mp4"))
    assert reverse.image_role is ImageRole.PLATE_REVERSE_EDIT
    assert reverse.video_role is VideoRole.POSE_CONTROLLED_ACTION


def test_prompt_dialects_palette_cues_and_negative_formatting() -> None:
    manifest = Manifest(
        title="Dialect Test",
        duration=10.0,
        fps=24,
        character=Character(name="Elias", appearance="Dark curls."),
        visual_bible=VisualBible(style="film noir", palette="cobalt", lighting="rim light"),
    )
    shot = _make_shot(palette_mode=PaletteMode.MEMORY)
    dialect = PromptDialectSpec(
        still_cue="Lock subject identity cleanly.",
        motion_cue="Follow rhythmic motion beats smoothly.",
        reference_notation="tags",
        negative_style="sentences",
        disable_negative_when_distilled=True,
    )

    still_prompt = prompts.compose_still_prompt(
        manifest,
        shot,
        plate_attached=True,
        bound_references=["reference_image", "set_image"],
        dialect=dialect,
    )
    assert "@image1" in still_prompt
    assert "nostalgic" in still_prompt.lower()
    assert "#" not in still_prompt
    assert still_prompt.endswith("Lock subject identity cleanly.")
    assert "rhythmic motion beats" not in still_prompt

    motion_prompt = prompts.compose_motion_prompt(
        manifest,
        shot,
        has_audio_video=True,
        dialect=dialect,
    )
    assert "@image1" in motion_prompt
    assert "@video1" in motion_prompt
    assert "nostalgic" in motion_prompt.lower()
    assert motion_prompt.endswith("Follow rhythmic motion beats smoothly.")

    # Negative prompt formatting modes & empty-input guards.
    assert prompts.format_negative_prompt("blurry, watermark") == "blurry, watermark"
    assert (
        prompts.format_negative_prompt(
            "blurry, watermark",
            dialect=PromptDialectSpec(negative_style="keywords"),
        )
        == "blurry, watermark"
    )
    assert (
        prompts.format_negative_prompt(
            "blurry, watermark",
            dialect=PromptDialectSpec(negative_style="sentences"),
        )
        == "Avoid: blurry, watermark."
    )
    assert (
        prompts.format_negative_prompt(
            " , . , ",
            dialect=PromptDialectSpec(negative_style="sentences"),
        )
        == ""
    )
    assert (
        prompts.format_negative_prompt(
            "blurry, watermark",
            dialect=PromptDialectSpec(negative_style="none"),
        )
        == ""
    )
    distilled_dialect = PromptDialectSpec(
        negative_style="sentences", disable_negative_when_distilled=True
    )
    assert (
        prompts.format_negative_prompt(
            "blurry", dialect=distilled_dialect, supports_nag=True, is_distilled=True
        )
        == ""
    )
    assert (
        prompts.format_negative_prompt(
            "blurry", dialect=distilled_dialect, supports_nag=False, is_distilled=False
        )
        == ""
    )
    assert (
        prompts.format_negative_prompt(
            "blurry", dialect=distilled_dialect, supports_nag=True, is_distilled=False
        )
        == "Avoid: blurry."
    )


def test_explicit_lipsync_shot_with_stale_multi_ref_role_routes_to_lipsync() -> None:
    """Visible-mouth ShotType.LIPSYNC never routes to silent i2v due to stale video_role."""
    profiles = {
        "lipsync": _make_resolved(
            "lipsync",
            modality="video",
            inputs={"single_still", "audio_stem"},
            outputs_audio=True,
        ),
        "choreo_mix": _make_resolved(
            "choreo_mix",
            modality="video",
            inputs={"single_still", "audio_stem"},
            outputs_audio=False,
            audio_source="mix",
        ),
        "i2v": _make_resolved("i2v", modality="video", inputs={"single_still"}),
    }
    router = ProfileRouter(
        profiles,
        routing=RoutingConfig(
            skip_lipsync_when_mouth_hidden=True,
            rules=[
                RoutingRuleConfig(
                    modality="video",
                    roles=["multi_ref_performance"],
                    profile="choreo_mix",
                ),
                RoutingRuleConfig(
                    modality="video",
                    roles=["multi_ref_performance"],
                    profile="i2v",
                ),
            ],
        ),
        has_explicit_profiles=True,
    )

    # 1. Explicit ShotType.LIPSYNC close/medium-close with stale MULTI_REF_PERFORMANCE role
    # must route to audio-driven lipsync, NOT silent i2v or mix-conditioned choreo_mix.
    stale_ls = _make_shot(
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="Medium close-up portrait of the singer under warm key light.",
        video_role=VideoRole.MULTI_REF_PERFORMANCE,
    )
    assert router.effective_requires_audio(stale_ls, AssetKind.VIDEO) is True
    assert router.resolve(stale_ls, AssetKind.VIDEO).profile_id == "lipsync"

    # 2. Negative control: hidden-mouth LIPSYNC (wide / rear / silhouette) keeps its role
    # and routes to the matching non-lipsync profile rather than audio lipsync.
    wide_ls = _make_shot(
        type=ShotType.LIPSYNC,
        framing=Framing.WIDE,
        video_role=VideoRole.MULTI_REF_PERFORMANCE,
    )
    assert router.effective_requires_audio(wide_ls, AssetKind.VIDEO) is False
    assert router.resolve(wide_ls, AssetKind.VIDEO).profile_id == "choreo_mix"


def test_pre_2_0_gating_keys_migrate_or_drop_instead_of_bricking_old_files(caplog) -> None:  # type: ignore[no-untyped-def]
    meta = ProfileMetadata.model_validate(
        {
            "id": "ltx_i2v",
            "resources": {"vram_class": "48gb", "cost_tier": "hero"},
            "license": {"name": "LTX-2 Community License", "commercial_safe": True},
        }
    )
    assert meta.extensions["cost_tier"] == "hero"
    assert meta.extensions["license"]["name"] == "LTX-2 Community License"
    assert meta.resources.vram_class == "48gb"
    # Explicit extensions win over migrated legacy values.
    meta2 = ProfileMetadata.model_validate(
        {"id": "x", "license": {"name": "old"}, "extensions": {"license": {"name": "new"}}}
    )
    assert meta2.extensions["license"] == {"name": "new"}

    policy = PolicyConfig.model_validate(
        {
            "commercial_only": True,
            "territory": "US",
            "max_cost_tier": "draft",
            "max_vram_class": "48gb",
        }
    )
    assert policy.max_vram_class == "48gb"
    assert "commercial_only" not in policy.model_dump()

    entry = ProfileEntryConfig.model_validate(
        {
            "workflow": "x.bindings.json",
            "license": {"name": "a"},
            "resources": {"cost_tier": "hero"},
        }
    )
    assert entry.extensions is not None and entry.extensions["license"] == {"name": "a"}
    assert any("pre-2.0" in r.message or "removed policy keys" in r.message for r in caplog.records)

    # Unknown keys are still rejected (strictness preserved).
    with pytest.raises(ValidationError):
        PolicyConfig.model_validate({"commercial_onlyy": True})


def test_bootstrap_guide_does_not_tell_agents_to_write_removed_license_block() -> None:
    from importlib import resources as _res

    text = (_res.files("mvdirector") / "mcp" / "BOOTSTRAP.md").read_text(encoding="utf-8")
    assert "profile.license" not in text
    assert "profile.extensions" in text
