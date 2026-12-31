# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Declarative workflow profile envelopes, temporal/spatial quantizers, and capabilities."""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from pydantic import (
    BaseModel,
    Field,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from mvdirector.compat import legacy as _legacy_compat
from mvdirector.errors import ConfigError
from mvdirector.models import (
    IdentityAnchorMode,
    StrictModel,
    _reject_bool_number,
    apply_legacy_prompt_profile,
    validate_prompt_cue,
    validate_safe_id,
)

if TYPE_CHECKING:
    from mvdirector.comfy.workflow import WorkflowTemplate
    from mvdirector.config import VideoConfig

_SNAP_ASPECT_TOLERANCE = 0.03

QuantizerName = Literal["exact", "4n+1", "8n+1", "17k+5", "fixed", "linear"]

ProfileCapabilityInput = Literal[
    "single_still",
    "first_last_frame",
    "multi_image_ref",
    "audio_stem",
    "audio_video",
    "duet_audio_masks",
    "layout_sketch",
    "reference_video",
    "driving_video",
    "inpaint_mask",
    "edit_source",
]


def frames_for(duration: float, fps: int, multiple: int, offset: int) -> int:
    """Smallest frame count of the form ``multiple * n + offset`` covering ``duration``."""
    needed = math.ceil(duration * fps - 1e-6)
    steps = max(1, math.ceil((needed - offset) / multiple))
    return multiple * steps + offset


def snap_size(
    width: int, height: int, multiple: int, tolerance: float = _SNAP_ASPECT_TOLERANCE
) -> tuple[int, int]:
    """The (width, height) on the ``multiple`` grid closest to the request.

    Candidates must keep the aspect ratio within ``tolerance``; when none does, each side is
    rounded to the grid on its own.
    """
    if multiple <= 1:
        return (width, height)
    ratio = width / height
    best: tuple[int, tuple[int, int]] | None = None
    first = max(multiple, (width // multiple - 4) * multiple)
    for w in range(first, width + 4 * multiple + 1, multiple):
        center = round(w / ratio / multiple)
        for h in (max(multiple, (center + k) * multiple) for k in (-1, 0, 1)):
            if abs(w / h / ratio - 1) > tolerance:
                continue
            distance = abs(w - width) + abs(h - height)
            if best is None or distance < best[0]:
                best = (distance, (w, h))
    if best is not None:
        return best[1]
    return (
        max(multiple, round(width / multiple) * multiple),
        max(multiple, round(height / multiple) * multiple),
    )


class ProfileCapabilities(StrictModel):
    """Declared modality, supported inputs, and execution capabilities of a workflow profile."""

    modality: Literal["image", "video"]
    inputs: set[ProfileCapabilityInput] = Field(default_factory=set)
    outputs_audio: bool = False
    supports_nag: bool = True
    requires_latent_size: bool = False
    audio_source: Literal["default", "vocals", "mix"] = "default"
    supports_internal_cuts: bool = False
    supports_camera_motion: bool = True
    max_internal_cuts_per_sec: float = Field(
        default=0.5,
        gt=0.0,
        le=2.0,
        allow_inf_nan=False,
        description=(
            "Maximum beat-timestamped internal sub-cuts per second when "
            "supports_internal_cuts is enabled (prevents fast-forward strobe pacing)."
        ),
    )
    max_static_insert_seconds: float = Field(
        default=3.0,
        gt=0.0,
        le=30.0,
        allow_inf_nan=False,
        description=(
            "Maximum duration (seconds) for hands-only or static macro detail inserts before "
            "plan-time beat-locked splitting shortens or intercuts the shot."
        ),
    )

    @field_validator("max_internal_cuts_per_sec", "max_static_insert_seconds", mode="before")
    @classmethod
    def _no_bool_max_cuts(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @field_serializer("inputs")
    def _serialize_inputs(self, value: set[ProfileCapabilityInput]) -> list[str]:
        return sorted(self.inputs)


class TemporalSpec(StrictModel):
    """Frame-rate, frame-count quantization, and clip-duration bounds for a video profile."""

    native_fps: int | None = Field(default=None, ge=1)
    quantizer: QuantizerName = "linear"
    frame_multiple: int | None = Field(default=None, ge=1)
    frame_offset: int | None = Field(default=None, ge=0)
    fixed_frames: int | None = Field(default=None, ge=1)
    min_duration_sec: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    max_duration_sec: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    max_coverage_take_sec: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Optional recommended maximum duration in seconds for each consolidated "
            "multi-take coverage clip on this workflow profile."
        ),
    )
    audio_vae_offset_seconds: float | None = Field(
        default=None, ge=-0.25, le=0.25, allow_inf_nan=False
    )

    @field_validator("quantizer", mode="before")
    @classmethod
    def _normalize_quantizer(cls, value: Any) -> Any:
        if isinstance(value, str):
            return _legacy_compat.normalize_quantizer_alias(value.strip())
        return value

    @field_validator(
        "native_fps",
        "frame_multiple",
        "frame_offset",
        "fixed_frames",
        "min_duration_sec",
        "max_duration_sec",
        "max_coverage_take_sec",
        "audio_vae_offset_seconds",
        mode="before",
    )
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @model_validator(mode="after")
    def _check_duration_bounds(self) -> TemporalSpec:
        if (
            self.min_duration_sec is not None
            and self.max_duration_sec is not None
            and self.max_duration_sec < self.min_duration_sec
        ):
            raise ValueError(
                f"temporal.max_duration_sec ({self.max_duration_sec}) must be >= "
                f"temporal.min_duration_sec ({self.min_duration_sec})."
            )
        return self


class ResolutionSpec(StrictModel):
    """Spatial grid, edge bounds, and aspect presets supported by a workflow profile."""

    size_multiple: int | None = Field(default=None, ge=1)
    min_dim: int | None = Field(default=None, ge=2)
    max_short_edge: int | None = Field(default=None, ge=2)
    max_long_edge: int | None = Field(default=None, ge=2)
    aspect_presets: dict[str, tuple[int, int]] = Field(default_factory=dict)

    @field_validator("size_multiple", "min_dim", "max_short_edge", "max_long_edge", mode="before")
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @field_validator("aspect_presets", mode="before")
    @classmethod
    def _check_aspect_presets_before(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise ValueError("resolution.aspect_presets must be a mapping.")
        cleaned: dict[str, Any] = {}
        for key, dims in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("resolution.aspect_presets keys must be non-empty strings.")
            if not isinstance(dims, (list, tuple)) or len(dims) != 2:
                raise ValueError(
                    f"resolution.aspect_presets[{key!r}] must be a (width, height) tuple."
                )
            if any(isinstance(dim, bool) for dim in dims):
                raise ValueError(
                    f"resolution.aspect_presets[{key!r}] dimensions must be integers, not booleans."
                )
            cleaned[key.strip()] = dims
        return cleaned

    @field_validator("aspect_presets")
    @classmethod
    def _check_aspect_presets_bounds(
        cls, value: dict[str, tuple[int, int]]
    ) -> dict[str, tuple[int, int]]:
        for key, (w, h) in value.items():
            if w < 2 or h < 2:
                raise ValueError(
                    f"resolution.aspect_presets[{key!r}] dimensions must be >= 2, got {(w, h)}."
                )
        return value

    @model_validator(mode="after")
    def _check_edge_bounds(self) -> ResolutionSpec:
        if (
            self.max_short_edge is not None
            and self.max_long_edge is not None
            and self.max_long_edge < self.max_short_edge
        ):
            raise ValueError(
                f"resolution.max_long_edge ({self.max_long_edge}) must be >= "
                f"resolution.max_short_edge ({self.max_short_edge})."
            )
        return self


class PromptDialectSpec(StrictModel):
    """Vendor-agnostic prompt formatting preferences declared by a workflow profile.

    Controls clause ordering, adaptive word/char budgets, negative formatting,
    optional frame suffixes, and render-time ``weak_at`` degradation rules.
    """

    still_cue: str | None = None
    motion_cue: str | None = None
    reference_notation: Literal["prose", "tags"] | None = None
    negative_style: Literal["keywords", "sentences", "none"] = "keywords"
    disable_negative_when_distilled: bool = False
    max_prompt_chars: int | None = Field(default=None, ge=120, le=8000)
    max_negative_chars: int | None = Field(default=None, ge=0, le=4000)
    field_order: list[str] = Field(
        default_factory=list,
        description=(
            "Optional clause ordering for still rendering "
            "(e.g. framing, scene, character, setting, lighting, style, refs, cue)."
        ),
    )
    still_word_budget: int = Field(
        default=135,
        ge=30,
        le=300,
        description="Target soft word budget for rendered still prompts.",
    )
    motion_word_budget: int = Field(
        default=60,
        ge=15,
        le=180,
        description="Target soft word budget for rendered motion prompts.",
    )
    frame_suffix: str | None = Field(
        default=None,
        description="Optional framing suffix template (supports '{aspect}' placeholder).",
    )
    suppress_no_text_when_diegetic: bool = Field(
        default=True,
        description=(
            "Omit 'no text overlays' phrases from frame_suffix/negatives when diegetic_text is set."
        ),
    )
    identity_anchor_mode: IdentityAnchorMode | None = Field(
        default=None,
        description="Optional default identity anchor density when a reference sheet is attached.",
    )
    weak_at: list[str] = Field(
        default_factory=list,
        description="Capability weaknesses triggering clean render-time prompt degradation.",
    )
    prompt_expansion_mode: str | None = Field(
        default=None,
        description="Optional generic prompt-expansion mode passed through by workflow adapters.",
    )
    drop_prompt_on_audio_lipsync: bool = Field(
        default=False,
        description="When True, audio-driven lipsync adapters omit text prompt payloads.",
    )
    append_av_lyrics_tag: bool = Field(
        default=False,
        description="When True, audio-video adapters append aligned lyric context outside prose.",
    )

    @model_validator(mode="before")
    @classmethod
    def _legacy_prompt_profile(cls, data: Any) -> Any:
        return apply_legacy_prompt_profile(
            data, "prompt_dialect", still_key="still_cue", motion_key="motion_cue"
        )

    @property
    def prompt_profile(self) -> str:
        """Deprecated read-only view of the removed field."""
        return _legacy_compat.prompt_profile_for_cues(self.still_cue, self.motion_cue)

    @field_validator("still_cue", "motion_cue", "frame_suffix")
    @classmethod
    def _check_cue(cls, value: str | None) -> str | None:
        return validate_prompt_cue(value)

    @field_validator(
        "max_prompt_chars",
        "max_negative_chars",
        "still_word_budget",
        "motion_word_budget",
        mode="before",
    )
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)


_legacy_log = logging.getLogger("mvdirector.comfy.profiles")


def _migrate_legacy_gating(value: Any) -> Any:
    """Move pre-2.0 ``license`` / ``resources.cost_tier`` metadata under ``extensions``.

    mvdirector 2.0 no longer enforces licensing or cost tiers; hosts read them from
    ``profile.extensions`` through a profile filter hook. Migrating (instead of rejecting) keeps
    older or operator-customized bindings files loadable and keeps host gating effective.
    """
    if not isinstance(value, Mapping):
        return value
    has_license = "license" in value
    resources = value.get("resources")
    has_cost = isinstance(resources, Mapping) and "cost_tier" in resources
    if not has_license and not has_cost:
        return value
    data = dict(value)
    ext_raw = data.get("extensions")
    ext = dict(ext_raw) if isinstance(ext_raw, Mapping) else {}
    if has_license:
        legacy_license = data.pop("license")
        ext.setdefault("license", legacy_license)
    if has_cost:
        res = dict(resources)  # type: ignore[arg-type]
        ext.setdefault("cost_tier", res.pop("cost_tier"))
        data["resources"] = res
    data["extensions"] = ext
    _legacy_log.warning(
        "Profile %r uses pre-2.0 license/cost_tier fields; moved them under profile.extensions "
        "(mvdirector no longer enforces them).",
        data.get("id"),
    )
    return data


class ResourceSpec(StrictModel):
    """Hardware metadata for endpoint affinity and VRAM filtering."""

    vram_class: Literal["24gb", "48gb", "80gb"] = "48gb"
    gpu_families: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _drop_legacy_cost_tier(cls, value: Any) -> Any:
        # Standalone ResourceSpec (no parent extensions to migrate into): ignore the removed key.
        if isinstance(value, Mapping) and "cost_tier" in value:
            return {k: v for k, v in value.items() if k != "cost_tier"}
        return value


_SubModelT = TypeVar("_SubModelT", bound=BaseModel)


def _merge_submodel(base: _SubModelT, override: _SubModelT) -> _SubModelT:
    if not override.model_fields_set:
        return base.model_copy(deep=True)
    data = {name: copy.deepcopy(getattr(base, name)) for name in type(base).model_fields}
    for name in override.model_fields_set:
        data[name] = copy.deepcopy(getattr(override, name))
    return type(base).model_validate(data)


class ProfileMetadata(StrictModel):
    """Declarative metadata envelope attached to workflow bindings or profile overrides."""

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_license(cls, value: Any) -> Any:
        return _migrate_legacy_gating(value)

    id: str | None = None
    capabilities: ProfileCapabilities | None = None
    temporal: TemporalSpec = Field(default_factory=TemporalSpec)
    resolution: ResolutionSpec = Field(default_factory=ResolutionSpec)
    prompt_dialect: PromptDialectSpec = Field(default_factory=PromptDialectSpec)
    resources: ResourceSpec = Field(default_factory=ResourceSpec)
    extensions: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Opaque caller-defined metadata bag passed through untouched to external "
            "profile_filter hooks."
        ),
    )

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str | None) -> str | None:
        return validate_safe_id(value, "profile id") if value is not None else None

    def merge_override(self, override: ProfileMetadata) -> ProfileMetadata:
        """Overlay explicitly set fields from ``override`` onto a copy of ``self``."""
        updates: dict[str, Any] = {}
        for field_name in override.model_fields_set:
            if field_name == "id":
                updates["id"] = override.id
            elif field_name == "capabilities":
                if override.capabilities is None:
                    updates["capabilities"] = None
                elif self.capabilities is None:
                    updates["capabilities"] = override.capabilities.model_copy(deep=True)
                else:
                    updates["capabilities"] = _merge_submodel(
                        self.capabilities, override.capabilities
                    )
            elif field_name in (
                "temporal",
                "resolution",
                "prompt_dialect",
                "resources",
            ):
                updates[field_name] = _merge_submodel(
                    getattr(self, field_name), getattr(override, field_name)
                )
            elif field_name == "extensions":
                merged_ext = copy.deepcopy(self.extensions)
                merged_ext.update(copy.deepcopy(override.extensions))
                updates["extensions"] = merged_ext
        return self.model_copy(update=updates, deep=True)


def _quantize_exact(
    duration: float,
    fps: int,
    spec: TemporalSpec,
    *,
    fallback_multiple: int = 8,
    fallback_offset: int = 1,
) -> int:
    return max(1, math.ceil(duration * fps - 1e-6))


def _quantize_4n_plus_1(
    duration: float,
    fps: int,
    spec: TemporalSpec,
    *,
    fallback_multiple: int = 8,
    fallback_offset: int = 1,
) -> int:
    return frames_for(duration, fps, 4, 1)


def _quantize_8n_plus_1(
    duration: float,
    fps: int,
    spec: TemporalSpec,
    *,
    fallback_multiple: int = 8,
    fallback_offset: int = 1,
) -> int:
    return frames_for(duration, fps, 8, 1)


def _quantize_17k_plus_5(
    duration: float,
    fps: int,
    spec: TemporalSpec,
    *,
    fallback_multiple: int = 8,
    fallback_offset: int = 1,
) -> int:
    return frames_for(duration, fps, 17, 5)


def _quantize_fixed(
    duration: float,
    fps: int,
    spec: TemporalSpec,
    *,
    fallback_multiple: int = 8,
    fallback_offset: int = 1,
) -> int:
    if spec.fixed_frames is None or spec.fixed_frames < 1:
        raise ConfigError("TemporalSpec with quantizer='fixed' requires fixed_frames >= 1.")
    return spec.fixed_frames


def _quantize_linear(
    duration: float,
    fps: int,
    spec: TemporalSpec,
    *,
    fallback_multiple: int = 8,
    fallback_offset: int = 1,
) -> int:
    multiple = spec.frame_multiple if spec.frame_multiple is not None else fallback_multiple
    offset = spec.frame_offset if spec.frame_offset is not None else fallback_offset
    if multiple < 1 or offset < 0:
        raise ConfigError(
            f"Invalid linear frame grid: frame_multiple={multiple}, frame_offset={offset}."
        )
    return frames_for(duration, fps, multiple, offset)


QUANTIZERS: dict[QuantizerName, Callable[..., int]] = {
    "exact": _quantize_exact,
    "4n+1": _quantize_4n_plus_1,
    "8n+1": _quantize_8n_plus_1,
    "17k+5": _quantize_17k_plus_5,
    "fixed": _quantize_fixed,
    "linear": _quantize_linear,
}


def quantize_frames(
    duration: float,
    fps: int,
    spec: TemporalSpec,
    *,
    fallback_multiple: int = 8,
    fallback_offset: int = 1,
) -> int:
    """Quantize ``duration`` seconds at ``fps`` onto the frame grid declared by ``spec``."""
    if isinstance(duration, bool) or not math.isfinite(duration):
        raise ConfigError(f"Invalid clip duration {duration!r}: expected a finite number.")
    if isinstance(fps, bool) or fps < 1:
        raise ConfigError(f"Invalid frame rate {fps!r}: expected an integer >= 1.")
    clamped = max(0.0, float(duration))
    if spec.min_duration_sec is not None:
        clamped = max(clamped, spec.min_duration_sec)
    if spec.max_duration_sec is not None:
        clamped = min(clamped, spec.max_duration_sec)
    quantizer_fn = QUANTIZERS[spec.quantizer]
    return quantizer_fn(
        clamped,
        fps,
        spec,
        fallback_multiple=fallback_multiple,
        fallback_offset=fallback_offset,
    )


def _clamp_to_grid(
    sw: int,
    sh: int,
    target_w: int,
    target_h: int,
    multiple: int,
    max_long: int | None,
    max_short: int | None,
) -> tuple[int, int]:
    def _fits(cw: int, ch: int) -> bool:
        if max_long is not None and max(cw, ch) > max_long:
            return False
        return not (max_short is not None and min(cw, ch) > max_short)

    if _fits(sw, sh):
        return (sw, sh)

    ratio = target_w / target_h
    cap_w = max_long if target_w >= target_h else max_short
    cap_h = max_short if target_w >= target_h else max_long
    if max_long is not None:
        cap_w = min(cap_w, max_long) if cap_w is not None else max_long
        cap_h = min(cap_h, max_long) if cap_h is not None else max_long

    max_grid_w = (cap_w // multiple) * multiple if cap_w is not None else sw
    max_grid_h = (cap_h // multiple) * multiple if cap_h is not None else sh
    if max_grid_w < multiple or max_grid_h < multiple:
        ew = max(2, (min(sw, cap_w) // 2) * 2) if cap_w is not None else max(2, (sw // 2) * 2)
        eh = max(2, (min(sh, cap_h) // 2) * 2) if cap_h is not None else max(2, (sh // 2) * 2)
        return (ew, eh)

    best_tol: tuple[int, tuple[int, int]] | None = None
    best_any: tuple[float, int, tuple[int, int]] | None = None
    start_w = max(multiple, (min(target_w, max_grid_w) // multiple - 4) * multiple)
    for cw in range(start_w, max_grid_w + 1, multiple):
        center = round(cw / ratio / multiple)
        for ch in (max(multiple, min(max_grid_h, (center + k) * multiple)) for k in (-1, 0, 1)):
            if not _fits(cw, ch):
                continue
            dist = abs(cw - target_w) + abs(ch - target_h)
            err = abs(cw / ch / ratio - 1)
            if err <= _SNAP_ASPECT_TOLERANCE and (best_tol is None or dist < best_tol[0]):
                best_tol = (dist, (cw, ch))
            if best_any is None or (err, dist) < (best_any[0], best_any[1]):
                best_any = (err, dist, (cw, ch))
    if best_tol is not None:
        return best_tol[1]
    if best_any is not None:
        return best_any[2]
    return (max_grid_w, max_grid_h)


@dataclass(frozen=True)
class ResolvedProfile:
    """Resolved workflow template paired with its validated capability metadata."""

    profile_id: str
    template: WorkflowTemplate
    metadata: ProfileMetadata

    def __post_init__(self) -> None:
        if self.metadata.capabilities is None:
            raise ConfigError(f"Profile {self.profile_id!r} is missing capabilities metadata.")

    @property
    def capabilities(self) -> ProfileCapabilities:
        assert self.metadata.capabilities is not None
        return self.metadata.capabilities

    @property
    def temporal(self) -> TemporalSpec:
        return self.metadata.temporal

    @property
    def resolution(self) -> ResolutionSpec:
        return self.metadata.resolution

    @property
    def prompt_dialect(self) -> PromptDialectSpec:
        return self.metadata.prompt_dialect

    @property
    def resources(self) -> ResourceSpec:
        return self.metadata.resources

    @property
    def extensions(self) -> dict[str, Any]:
        return self.metadata.extensions

    def effective_fps(
        self, fallback_video_cfg: VideoConfig | None = None, *, is_lipsync: bool = False
    ) -> int:
        if self.temporal.native_fps is not None:
            return self.temporal.native_fps
        if fallback_video_cfg is not None:
            if (
                not is_lipsync
                and fallback_video_cfg.i2v_fps is not None
                and fallback_video_cfg.i2v_fps < fallback_video_cfg.fps
            ):
                return fallback_video_cfg.i2v_fps
            return fallback_video_cfg.fps
        return 24

    def quantize_frames(
        self,
        duration_sec: float,
        fallback_video_cfg: VideoConfig | None = None,
        *,
        is_lipsync: bool = False,
    ) -> int:
        fps = self.effective_fps(fallback_video_cfg, is_lipsync=is_lipsync)
        fallback_multiple = (
            fallback_video_cfg.frame_multiple if fallback_video_cfg is not None else 8
        )
        fallback_offset = fallback_video_cfg.frame_offset if fallback_video_cfg is not None else 1
        return quantize_frames(
            duration_sec,
            fps,
            self.temporal,
            fallback_multiple=fallback_multiple,
            fallback_offset=fallback_offset,
        )

    def _downscale_to_edge_caps(self, w: int, h: int) -> tuple[int, int]:
        """Proportionally downscale ``(w, h)`` to satisfy ``max_long_edge`` / ``max_short_edge``."""
        max_long = self.resolution.max_long_edge
        max_short = self.resolution.max_short_edge
        downscale = 1.0
        long_edge = max(w, h)
        short_edge = min(w, h)
        if max_long is not None and long_edge > max_long:
            downscale = min(downscale, max_long / long_edge)
        if max_short is not None and short_edge > max_short:
            downscale = min(downscale, max_short / short_edge)
        if downscale < 1.0:
            w = max(2, (math.floor(w * downscale) // 2) * 2)
            h = max(2, (math.floor(h * downscale) // 2) * 2)
        return (w, h)

    def _snap_to_grid(self, w: int, h: int, snap_mult: int) -> tuple[int, int]:
        """Snap ``(w, h)`` onto ``snap_mult`` while respecting the profile's edge caps."""
        if snap_mult > 1 and (w % snap_mult != 0 or h % snap_mult != 0):
            sw, sh = snap_size(w, h, snap_mult)
            return _clamp_to_grid(
                sw,
                sh,
                w,
                h,
                snap_mult,
                self.resolution.max_long_edge,
                self.resolution.max_short_edge,
            )
        return (w, h)

    def resolve_size(
        self,
        width: int,
        height: int,
        *,
        draft: bool = False,
        fallback_video_cfg: VideoConfig | None = None,
    ) -> tuple[int, int]:
        if (
            fallback_video_cfg is not None
            and draft
            and fallback_video_cfg.draft_width is not None
            and fallback_video_cfg.draft_height is not None
        ):
            return (fallback_video_cfg.draft_width, fallback_video_cfg.draft_height)

        if fallback_video_cfg is not None:
            w, h = fallback_video_cfg.generation_size(draft=draft)
        else:
            w, h = (width, height)

        max_long = self.resolution.max_long_edge
        max_short = self.resolution.max_short_edge
        w, h = self._downscale_to_edge_caps(w, h)

        if (
            not draft
            and self.resolution.min_dim is not None
            and min(w, h) < self.resolution.min_dim
        ):
            upscale = self.resolution.min_dim / min(w, h)
            if max_long is not None:
                upscale = min(upscale, max_long / max(w, h))
            if max_short is not None:
                upscale = min(upscale, max_short / min(w, h))
            if upscale > 1.0:
                w = max(2, ((math.ceil(w * upscale - 1e-9) + 1) // 2) * 2)
                h = max(2, ((math.ceil(h * upscale - 1e-9) + 1) // 2) * 2)
                if max_long is not None and max(w, h) > max_long:
                    cap = max(2, (max_long // 2) * 2)
                    if w >= h:
                        w = min(w, cap)
                    else:
                        h = min(h, cap)
                if max_short is not None and min(w, h) > max_short:
                    cap = max(2, (max_short // 2) * 2)
                    if w <= h:
                        w = min(w, cap)
                    else:
                        h = min(h, cap)

        if fallback_video_cfg is not None and draft and fallback_video_cfg.size_multiple == 1:
            snap_mult = 1
        else:
            snap_mult = self.resolution.size_multiple or (
                fallback_video_cfg.size_multiple if fallback_video_cfg is not None else 1
            )

        return self._snap_to_grid(w, h, snap_mult)

    def resolve_render_size(
        self,
        width: int,
        height: int,
        *,
        draft: bool = False,
        fallback_video_cfg: VideoConfig | None = None,
    ) -> tuple[int, int]:
        """Resolve ``(width, height)`` and enforce the profile's edge bounds & ``size_multiple``.

        Unlike ``resolve_size`` (which returns explicit ``draft_width``/``draft_height``
        verbatim for backward compatibility), this enforces ``resolution.max_long_edge`` /
        ``resolution.max_short_edge`` and snaps off-grid dimensions onto the profile's declared
        ``resolution.size_multiple`` so a coarse-grid workflow does not silently truncate one
        axis and break aspect-ratio QC.
        """
        raw_w, raw_h = self.resolve_size(
            width, height, draft=draft, fallback_video_cfg=fallback_video_cfg
        )
        w, h = self._downscale_to_edge_caps(raw_w, raw_h)
        snap_mult = self.resolution.size_multiple
        if snap_mult is None and (w, h) != (raw_w, raw_h) and fallback_video_cfg is not None:
            snap_mult = fallback_video_cfg.size_multiple
        return self._snap_to_grid(w, h, snap_mult or 1)

    def satisfies(
        self,
        *,
        modality: Literal["image", "video"] | None = None,
        requires_audio: bool = False,
        required_inputs: Collection[str] = (),
    ) -> bool:
        if modality is not None and self.capabilities.modality != modality:
            return False
        if requires_audio and not ({"audio_stem", "audio_video"} & self.capabilities.inputs):
            return False
        return set(required_inputs).issubset(self.capabilities.inputs)
