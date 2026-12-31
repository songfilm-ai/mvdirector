# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Policy filtering and capability-based workflow profile routing."""

from __future__ import annotations

import contextvars
import errno
import logging
import os
import re
import stat
import unicodedata
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from mvdirector.comfy.profiles import ProfileMetadata, ResolvedProfile, _merge_submodel
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.config import (
    PolicyConfig,
    ProfileEntryConfig,
    ProjectConfig,
    RoutingConfig,
    RoutingRuleConfig,
    VideoConfig,
)
from mvdirector.errors import ConfigError
from mvdirector.models import (
    DEFAULT_OPENING_SECONDS,
    MOUTH_HIDDEN_VIDEO_ROLES,
    AssetKind,
    Framing,
    Manifest,
    Shot,
    ShotType,
    VideoRole,
    validate_safe_id,
)
from mvdirector.planning.compiled import shot_staging_hides_mouth
from mvdirector.project import Project

log = logging.getLogger(__name__)

_MOUTH_HIDDEN_VIDEO_ROLES = MOUTH_HIDDEN_VIDEO_ROLES


ProfileFilterHook = Callable[[ResolvedProfile], str | None]

_ACTIVE_PROFILE_FILTER: contextvars.ContextVar[ProfileFilterHook | None] = contextvars.ContextVar(
    "mvdirector_profile_filter",
    default=None,
)


def current_profile_filter() -> ProfileFilterHook | None:
    """Return the active context-scoped :data:`ProfileFilterHook`, or ``None``."""
    return _ACTIVE_PROFILE_FILTER.get()


@contextmanager
def use_profile_filter(profile_filter: ProfileFilterHook | None) -> Iterator[None]:
    """Bind an external :data:`ProfileFilterHook` for the duration of a block.

    External callers (such as commercial or multi-tenant hosts) can use this hook to enforce
    their own licensing, territory, revenue, or cost-tier rules against ``profile.extensions``
    without storing gating or pricing logic inside ``mvdirector``.
    """
    token = _ACTIVE_PROFILE_FILTER.set(profile_filter)
    try:
        yield
    finally:
        _ACTIVE_PROFILE_FILTER.reset(token)


class PolicyFilter:
    """Enforces hardware VRAM, allow/block lists, and an optional external ``profile_filter``."""

    VRAM_RANK: dict[str, int] = {"24gb": 1, "48gb": 2, "80gb": 3}

    def __init__(
        self,
        policy: PolicyConfig | None = None,
        *,
        profile_filter: ProfileFilterHook | None = None,
    ) -> None:
        self._policy = policy or PolicyConfig()
        self._profile_filter = profile_filter

    @property
    def policy(self) -> PolicyConfig:
        return self._policy

    @property
    def profile_filter(self) -> ProfileFilterHook | None:
        return self._profile_filter

    def rejection_reason(self, profile: ResolvedProfile) -> str | None:
        """Return a rejection reason if ``profile`` violates policy, else ``None``."""
        pid = profile.profile_id
        if self._policy.allowed_profiles and pid not in self._policy.allowed_profiles:
            return f"profile {pid!r} is not in policy.allowed_profiles"
        if pid in self._policy.blocked_profiles:
            return f"profile {pid!r} is blocked by policy.blocked_profiles"

        if self._policy.max_vram_class is not None:
            prof_vram = profile.resources.vram_class
            if self.VRAM_RANK[prof_vram] > self.VRAM_RANK[self._policy.max_vram_class]:
                return (
                    f"vram_class {prof_vram!r} exceeds policy.max_vram_class "
                    f"{self._policy.max_vram_class!r}"
                )

        hook = (
            self._profile_filter if self._profile_filter is not None else current_profile_filter()
        )
        if hook is not None:
            reason = hook(profile)
            if reason is not None:
                return reason
        return None

    def allows(self, profile: ResolvedProfile) -> bool:
        """True when ``profile`` satisfies every policy constraint."""
        return self.rejection_reason(profile) is None


def _merge_entry_override(
    base: ProfileMetadata, entry: ProfileEntryConfig, *, pid: str
) -> ProfileMetadata:
    override_kwargs: dict[str, Any] = {"id": pid}
    for section in (
        "capabilities",
        "temporal",
        "resolution",
        "prompt_dialect",
        "resources",
        "extensions",
    ):
        value = getattr(entry, section)
        if value is not None:
            override_kwargs[section] = value
    return base.merge_override(ProfileMetadata(**override_kwargs))


def load_profile_registry(
    project: Project, names: Iterable[str] | None = None
) -> dict[str, ResolvedProfile]:
    """Load workflow templates from ``comfy.workflows`` and ``project.config.profiles``."""
    comfy = project.config.comfy
    profiles_cfg = project.config.profiles
    requested_names = list(comfy.workflows) if names is None else list(names)

    registry: dict[str, ResolvedProfile] = {}
    for name in requested_names:
        if name in comfy.workflows:
            bindings_path = project.path(Path(comfy.workflows_dir) / comfy.workflows[name])
            template = WorkflowTemplate.load(
                name, bindings_path, root=project.root, environ=project.environ()
            )
            meta = template.effective_profile(profile_id=name)
            registry[name] = ResolvedProfile(profile_id=name, template=template, metadata=meta)
        elif name not in profiles_cfg:
            raise ConfigError(f"comfy.workflows has no entry for '{name}'")

    for pid, entry in profiles_cfg.items():
        direct_path = project.path(Path(comfy.workflows_dir) / entry.workflow)
        if entry.workflow in comfy.workflows and not direct_path.is_file():
            bindings_path = project.path(
                Path(comfy.workflows_dir) / comfy.workflows[entry.workflow]
            )
        else:
            bindings_path = direct_path
        template = WorkflowTemplate.load(
            pid, bindings_path, root=project.root, environ=project.environ()
        )
        base_meta = template.effective_profile(profile_id=pid)
        merged_meta = _merge_entry_override(base_meta, entry, pid=pid)
        registry[pid] = ResolvedProfile(profile_id=pid, template=template, metadata=merged_meta)

    return registry


_MAX_BINDING_JSON_BYTES = 2_000_000


def hydrate_workflow_profile_capabilities(
    config: ProjectConfig,
    project_root: Path | None,
) -> ProjectConfig:
    """Hydrate ``config.profiles`` capabilities from referenced workflow ``.bindings.json`` files.

    Planning stages (``build_manifest`` / ``direct_manifest_shots``) inspect ``config.profiles`` to
    learn profile capabilities such as ``supports_camera_motion`` without loading full workflow
    graphs. Callers that configure workflows via ``config.comfy.workflows`` or leave
    ``ProfileEntryConfig.capabilities`` unset would otherwise miss binding-level capability flags.
    """
    if project_root is None:
        return config
    raw_wf_dir = str(config.comfy.workflows_dir or "").strip()
    if not raw_wf_dir or "\x00" in raw_wf_dir or any(ord(ch) < 32 for ch in raw_wf_dir):
        return config
    try:
        root_resolved = project_root.resolve(strict=False)
        wf_dir = (project_root / raw_wf_dir).resolve(strict=False)
        wf_dir.relative_to(root_resolved)
        if not wf_dir.is_dir():
            return config
    except (OSError, ValueError):
        return config

    def _load_binding_profile_fields(raw_ref: str) -> tuple[Any, Any]:
        ref = (raw_ref or "").strip()
        if not ref or "\x00" in ref or any(ord(ch) < 32 for ch in ref) or "\\" in ref:
            return (None, None)
        try:
            candidate = wf_dir / ref
            if ref in config.comfy.workflows and not candidate.is_file():
                mapped = str(config.comfy.workflows[ref] or "").strip()
                if (
                    not mapped
                    or "\x00" in mapped
                    or any(ord(ch) < 32 for ch in mapped)
                    or "\\" in mapped
                ):
                    return (None, None)
                candidate = wf_dir / mapped
            if candidate.is_symlink():
                return (None, None)
            resolved = candidate.resolve(strict=False)
            resolved.relative_to(wf_dir)
            if not resolved.is_file() or resolved.stat().st_size > _MAX_BINDING_JSON_BYTES:
                return (None, None)
        except (OSError, ValueError):
            return (None, None)
        try:
            bindings = WorkflowBindings.model_validate_json(resolved.read_text(encoding="utf-8"))
        except Exception as exc:
            log.debug("Skipping capability hydration for %s: %s", resolved.name, exc)
            return (None, None)
        if bindings.profile is None:
            return (None, None)
        caps = (
            bindings.profile.capabilities.model_copy(deep=True)
            if bindings.profile.capabilities is not None
            else None
        )
        temporal = (
            bindings.profile.temporal.model_copy(deep=True)
            if "temporal" in bindings.profile.model_fields_set
            else None
        )
        return (caps, temporal)

    updated_profiles: dict[str, ProfileEntryConfig] = dict(config.profiles)
    changed = False

    for pid, entry in list(updated_profiles.items()):
        caps_missing = entry.capabilities is None
        temporal_needs_hydrate = (
            entry.temporal is None or "max_coverage_take_sec" not in entry.temporal.model_fields_set
        )
        if not caps_missing and not temporal_needs_hydrate:
            continue
        caps, temporal = _load_binding_profile_fields(entry.workflow)
        updates: dict[str, Any] = {}
        if caps_missing and caps is not None:
            updates["capabilities"] = caps
        if temporal is not None:
            if entry.temporal is None:
                updates["temporal"] = temporal
            else:
                merged_temporal = _merge_submodel(temporal, entry.temporal)
                if merged_temporal != entry.temporal:
                    updates["temporal"] = merged_temporal
        if updates:
            updated_profiles[pid] = entry.model_copy(update=updates)
            changed = True

    for slot, wf_name in config.comfy.workflows.items():
        if slot in updated_profiles:
            continue
        caps, temporal = _load_binding_profile_fields(wf_name)
        if caps is not None or temporal is not None:
            updated_profiles[slot] = ProfileEntryConfig(
                workflow=wf_name,
                capabilities=caps,
                temporal=temporal,
            )
            changed = True

    if not changed:
        return config
    return config.model_copy(update={"profiles": updated_profiles})


def _style_tags_match(tags: list[str], context: str) -> bool:
    if not tags:
        return True
    ctx_lower = context.casefold().strip()
    if not ctx_lower:
        return False
    for raw_tag in tags:
        tag = raw_tag.strip().casefold()
        if not tag:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(tag)}(?![a-z0-9])", ctx_lower):
            return True
    return False


def _kind_modality(kind: AssetKind) -> Literal["image", "video"]:
    return "image" if kind is AssetKind.STILL else "video"


class ProfileRouter:
    """Routes shots to capability-compatible, policy-compliant ``ResolvedProfile`` instances."""

    def __init__(
        self,
        profiles: Mapping[str, ResolvedProfile],
        routing: RoutingConfig | None = None,
        policy: PolicyConfig | None = None,
        *,
        profile_filter: ProfileFilterHook | None = None,
        video_config: VideoConfig | None = None,
        opening_seconds: float = DEFAULT_OPENING_SECONDS,
        has_explicit_profiles: bool = False,
    ) -> None:
        self._profiles: dict[str, ResolvedProfile] = dict(profiles)
        self._routing: RoutingConfig = routing or RoutingConfig()
        self._policy_filter: PolicyFilter = PolicyFilter(policy, profile_filter=profile_filter)
        self._video_config: VideoConfig | None = video_config
        self._opening_seconds: float = opening_seconds
        self._has_explicit_profiles: bool = has_explicit_profiles

    @classmethod
    def from_templates(
        cls,
        templates: Mapping[str, WorkflowTemplate],
        config: ProjectConfig,
        *,
        profile_filter: ProfileFilterHook | None = None,
    ) -> ProfileRouter:
        """Synthesize a ``ProfileRouter`` from templates and ``ProjectConfig``."""
        profiles: dict[str, ResolvedProfile] = {}
        for pid, tpl in templates.items():
            meta = tpl.effective_profile(profile_id=pid)
            if pid in config.profiles:
                meta = _merge_entry_override(meta, config.profiles[pid], pid=pid)
            profiles[pid] = ResolvedProfile(profile_id=pid, template=tpl, metadata=meta)
        return cls(
            profiles,
            routing=config.routing,
            policy=config.policy,
            profile_filter=profile_filter,
            video_config=config.video,
            opening_seconds=config.planning.opening_seconds,
            has_explicit_profiles=bool(config.profiles),
        )

    @property
    def profiles(self) -> dict[str, ResolvedProfile]:
        return dict(self._profiles)

    @property
    def templates(self) -> dict[str, WorkflowTemplate]:
        return {pid: prof.template for pid, prof in self._profiles.items()}

    @property
    def policy_filter(self) -> PolicyFilter:
        return self._policy_filter

    @property
    def routing(self) -> RoutingConfig:
        return self._routing

    def allows(self, profile_id: str) -> bool:
        """True if ``profile_id`` is registered and permitted by policy."""
        profile = self._profiles.get(profile_id)
        if profile is None:
            return False
        return self._policy_filter.allows(profile)

    def effective_requires_audio(self, shot: Shot, kind: AssetKind) -> bool:
        """Determine whether ``shot`` requires audio-conditioned video generation."""
        if kind is not AssetKind.VIDEO:
            return False
        if shot.type is ShotType.BROLL:
            return False
        if shot.type is not ShotType.LIPSYNC and shot.video_role is VideoRole.VOCAL_LIPSYNC_CLOSEUP:
            return False
        base_requires_audio = shot.type is ShotType.LIPSYNC or shot.requires_audio_input
        skip_active = self._routing.skip_lipsync_when_mouth_hidden and (
            shot.video_role is not None or self._has_explicit_profiles or bool(self._routing.rules)
        )
        if not skip_active:
            return base_requires_audio
        user_owned = bool(
            shot.raw_override is not None and shot.raw_override.bypass_structured_render
        )
        still_ov = None if user_owned else shot.still.retry_override
        effective_framing = (
            still_ov.framing
            if still_ov is not None and still_ov.framing is not None
            else (
                shot.spec.framing
                if shot.spec is not None and shot.spec.framing is not None
                else shot.framing
            )
        )
        if (
            effective_framing is Framing.WIDE
            or shot_staging_hides_mouth(shot)
            or (shot.type is not ShotType.LIPSYNC and not shot.requires_audio_input)
            or shot.video_role in _MOUTH_HIDDEN_VIDEO_ROLES
        ):
            return False
        return base_requires_audio

    @staticmethod
    def requires_audio_input(profile: ResolvedProfile) -> bool:
        """True when ``profile`` strictly requires an audio input binding."""
        if profile.capabilities.modality != "video":
            return False
        return bool(set(profile.template.bindings.required) & {"audio", "audio_2", "audio_video"})

    @classmethod
    def is_audio_only_profile(cls, profile: ResolvedProfile) -> bool:
        """True when ``profile`` is a lip-sync / vocal-audio-driven video workflow.

        Mix-conditioned silent choreography/motion workflows (``audio_source == 'mix'`` or
        non-vocal ``outputs_audio == False``) are not lip-sync-only profiles, so non-lip-sync
        dance shots can still route to them.
        """
        if profile.capabilities.modality != "video":
            return False
        caps = profile.capabilities
        if caps.audio_source == "mix":
            return False
        if "duet_audio_masks" in caps.inputs:
            return True
        has_audio_input = bool({"audio_stem", "audio_video"} & caps.inputs)
        if not has_audio_input and not cls.requires_audio_input(profile):
            return False
        return caps.outputs_audio or caps.audio_source == "vocals"

    def satisfies_shot(
        self,
        profile: ResolvedProfile,
        shot: Shot,
        kind: AssetKind,
        *,
        effective_requires_audio: bool | None = None,
        strict_optional_caps: bool = True,
        allow_audio_only: bool = True,
        static_pin_active: bool | None = None,
    ) -> bool:
        """True if ``profile`` meets ``shot``'s modality, audio, and optional input needs."""
        req_audio = (
            False
            if kind is AssetKind.STILL
            else (
                self.effective_requires_audio(shot, kind)
                if effective_requires_audio is None
                else effective_requires_audio
            )
        )
        if kind is AssetKind.VIDEO and req_audio and profile.capabilities.audio_source == "mix":
            return False
        if (
            kind is AssetKind.VIDEO
            and not req_audio
            and not allow_audio_only
            and self.is_audio_only_profile(profile)
        ):
            return False
        required_inputs: list[str] = []
        if strict_optional_caps:
            if kind is AssetKind.VIDEO:
                if self._shot_requires_flf(shot, static_pin_active=static_pin_active):
                    required_inputs.append("first_last_frame")
                if bool((shot.driving_video or "").strip()):
                    required_inputs.append("driving_video")
            if kind is AssetKind.STILL:
                if shot.requires_layout_sketch:
                    required_inputs.append("layout_sketch")
                if shot.requires_multi_image_ref:
                    required_inputs.append("multi_image_ref")
        return profile.satisfies(
            modality=_kind_modality(kind),
            requires_audio=req_audio,
            required_inputs=required_inputs,
        )

    @staticmethod
    def _effective_video_role(shot: Shot, *, effective_requires_audio: bool) -> VideoRole | None:
        role = shot.video_role
        if (
            shot.type is ShotType.LIPSYNC
            and effective_requires_audio
            and role is VideoRole.MULTI_REF_PERFORMANCE
        ):
            return VideoRole.VOCAL_LIPSYNC_CLOSEUP
        return role

    def _rule_matches(
        self,
        rule: RoutingRuleConfig,
        shot: Shot,
        kind: AssetKind,
        *,
        draft: bool,
        effective_requires_audio: bool,
        is_duet: bool,
        style_tags_context: str,
        static_pin_active: bool | None = None,
    ) -> bool:
        if rule.modality is not None and rule.modality != _kind_modality(kind):
            return False
        if rule.roles:
            effective_vid_role = self._effective_video_role(
                shot, effective_requires_audio=effective_requires_audio
            )
            shot_role = (
                shot.image_role.value
                if kind is AssetKind.STILL and shot.image_role is not None
                else (
                    effective_vid_role.value
                    if kind is AssetKind.VIDEO and effective_vid_role is not None
                    else None
                )
            )
            if shot_role is None or shot_role not in rule.roles:
                return False
        if rule.shot_types and shot.type not in rule.shot_types:
            return False
        if rule.framings and shot.framing not in rule.framings:
            return False
        if rule.draft is not None and draft != rule.draft:
            return False
        if rule.min_intensity is not None and shot.intensity < rule.min_intensity:
            return False
        if rule.max_intensity is not None and shot.intensity > rule.max_intensity:
            return False
        if rule.style_tags and not _style_tags_match(rule.style_tags, style_tags_context):
            return False
        if rule.requires_audio is not None and effective_requires_audio != rule.requires_audio:
            return False
        if rule.requires_first_last is not None:
            has_flf = self._shot_requires_flf(shot, static_pin_active=static_pin_active)
            if has_flf != rule.requires_first_last:
                return False
        if rule.is_duet is not None and is_duet != rule.is_duet:
            return False
        return not (rule.workflow_classes and shot.workflow_class not in rule.workflow_classes)

    def _usable_slot(
        self,
        slot_name: str,
        shot: Shot,
        kind: AssetKind,
        *,
        excluded: set[str],
        effective_requires_audio: bool,
        strict_optional_caps: bool = False,
        allow_audio_only: bool = True,
        static_pin_active: bool | None = None,
    ) -> ResolvedProfile | None:
        profile = self._profiles.get(slot_name)
        if profile is None or slot_name in excluded:
            return None
        if not self._policy_filter.allows(profile):
            return None
        if kind is AssetKind.STILL and not self._required_still_inputs_available(profile, shot):
            return None
        if not self.satisfies_shot(
            profile,
            shot,
            kind,
            effective_requires_audio=effective_requires_audio,
            strict_optional_caps=strict_optional_caps,
            allow_audio_only=allow_audio_only,
            static_pin_active=static_pin_active,
        ):
            return None
        return profile

    def _select_legacy_lipsync(
        self,
        shot: Shot,
        *,
        excluded: set[str],
        is_duet: bool,
    ) -> ResolvedProfile | None:
        lipsync_prof = self._usable_slot(
            "lipsync",
            shot,
            AssetKind.VIDEO,
            excluded=excluded,
            effective_requires_audio=True,
            strict_optional_caps=False,
        )
        if lipsync_prof is None:
            return None
        if is_duet and "duet_audio_masks" not in lipsync_prof.capabilities.inputs:
            rescue_prof = self._usable_slot(
                "lipsync_rescue",
                shot,
                AssetKind.VIDEO,
                excluded=excluded,
                effective_requires_audio=True,
                strict_optional_caps=False,
            )
            if rescue_prof is not None and "duet_audio_masks" in rescue_prof.capabilities.inputs:
                return rescue_prof
        return lipsync_prof

    @staticmethod
    def _required_still_inputs_available(profile: ResolvedProfile, shot: Shot) -> bool:
        """True if shot-supplied still inputs required by ``profile`` are available."""
        required = set(profile.template.bindings.required)
        if "reference_image" in required and not shot.type.shows_singer:
            return bool((shot.sketch_image or "").strip())
        return True

    @staticmethod
    def _required_inputs_available(
        profile: ResolvedProfile,
        *,
        has_driving_video: bool,
        has_end_guide: bool,
    ) -> bool:
        """True if shot-supplied optional inputs required by ``profile`` are present."""
        required = set(profile.template.bindings.required)
        if "driving_video" in required and not has_driving_video:
            return False
        return not ("end_image" in required and not has_end_guide)

    @staticmethod
    def _pin_ok(shot: Shot, static_pin_active: bool | None) -> bool:
        if static_pin_active is not None:
            return bool(static_pin_active)
        ov = shot.video.retry_override
        if not ((ov is not None and ov.flf2v_static_pin) or shot.flf2v_static_pin):
            return False
        from mvdirector.planning.prompts import is_locked_off_non_locomotion_shot

        return is_locked_off_non_locomotion_shot(shot)

    @classmethod
    def _shot_requires_flf(cls, shot: Shot, *, static_pin_active: bool | None = None) -> bool:
        end_ok = bool((shot.end_frame_path or "").strip())
        return shot.requires_first_last_frame or end_ok or cls._pin_ok(shot, static_pin_active)

    @classmethod
    def _shot_has_end_guide(cls, shot: Shot, *, static_pin_active: bool | None = None) -> bool:
        end_or_zoom = bool((shot.end_frame_path or "").strip()) or (
            shot.camera_path_zoom is not None and not shot.type.shows_singer
        )
        return end_or_zoom or cls._pin_ok(shot, static_pin_active)

    def _resolve_legacy(
        self,
        shot: Shot,
        kind: AssetKind,
        *,
        draft: bool,
        excluded: set[str],
        effective_requires_audio: bool,
        is_duet: bool,
        static_pin_active: bool | None = None,
    ) -> ResolvedProfile | None:
        if kind is AssetKind.STILL:
            order = ("still", "t2i") if shot.type.shows_singer else ("t2i", "still")
            for slot_name in order:
                cand = self._usable_slot(
                    slot_name,
                    shot,
                    kind,
                    excluded=excluded,
                    effective_requires_audio=False,
                    strict_optional_caps=False,
                )
                if cand is not None:
                    return cand
            return None

        is_lipsync = effective_requires_audio
        has_driving_video = bool((shot.driving_video or "").strip())
        has_end_guide = self._shot_has_end_guide(shot, static_pin_active=static_pin_active)

        # Explicit per-shot driving video routes to a motion-transfer slot when available.
        if has_driving_video:
            mt_prof = self._usable_slot(
                "motion_transfer",
                shot,
                AssetKind.VIDEO,
                excluded=excluded,
                effective_requires_audio=False,
                strict_optional_caps=False,
            )
            if mt_prof is not None and "driving_video" in mt_prof.capabilities.inputs:
                return mt_prof

        if is_lipsync and is_duet:
            duet_prof = self._usable_slot(
                "lipsync_duet",
                shot,
                AssetKind.VIDEO,
                excluded=excluded,
                effective_requires_audio=True,
                strict_optional_caps=False,
            )
            if duet_prof is not None:
                return duet_prof

        # Non-lipsync shots with an explicit end frame (or non-singer zoom path guide)
        # route to a first+last-frame workflow slot when configured.
        if not is_lipsync and has_end_guide:
            flf_prof = self._usable_slot(
                "flf2v",
                shot,
                AssetKind.VIDEO,
                excluded=excluded,
                effective_requires_audio=False,
                strict_optional_caps=False,
            )
            if flf_prof is not None and "first_last_frame" in flf_prof.capabilities.inputs:
                return flf_prof

        if draft:
            draft_prof = self._usable_slot(
                "draft_video",
                shot,
                AssetKind.VIDEO,
                excluded=excluded,
                effective_requires_audio=False,
                strict_optional_caps=False,
            )
            if draft_prof is not None:
                if not is_lipsync or self.satisfies_shot(
                    draft_prof,
                    shot,
                    AssetKind.VIDEO,
                    effective_requires_audio=True,
                    strict_optional_caps=False,
                ):
                    return draft_prof
                return self._select_legacy_lipsync(shot, excluded=excluded, is_duet=is_duet)

        # Non-lipsync dance choreography shots route to a dedicated dance slot when configured
        # and every required workflow input (e.g. driving_video or end_image) is available.
        effective_vid_role = self._effective_video_role(
            shot, effective_requires_audio=effective_requires_audio
        )
        if not is_lipsync and effective_vid_role is VideoRole.DANCE_SEQUENCE:
            dance_prof = self._usable_slot(
                "dance",
                shot,
                AssetKind.VIDEO,
                excluded=excluded,
                effective_requires_audio=False,
                strict_optional_caps=False,
            )
            if dance_prof is not None and self._required_inputs_available(
                dance_prof,
                has_driving_video=has_driving_video,
                has_end_guide=has_end_guide,
            ):
                return dance_prof

        is_hero = shot.workflow_class == "hero" or (
            not shot.workflow_class and shot.is_opening_at(self._opening_seconds)
        )
        if is_hero:
            hero_prof = self._usable_slot(
                "hero_video",
                shot,
                AssetKind.VIDEO,
                excluded=excluded,
                effective_requires_audio=False,
                strict_optional_caps=False,
            )
            if hero_prof is not None:
                if not is_lipsync or self.satisfies_shot(
                    hero_prof,
                    shot,
                    AssetKind.VIDEO,
                    effective_requires_audio=True,
                    strict_optional_caps=False,
                ):
                    return hero_prof
                return self._select_legacy_lipsync(shot, excluded=excluded, is_duet=is_duet)

        is_broll = shot.workflow_class == "broll" or (
            not shot.workflow_class and shot.type is ShotType.BROLL
        )
        if is_broll:
            broll_prof = self._usable_slot(
                "broll_video",
                shot,
                AssetKind.VIDEO,
                excluded=excluded,
                effective_requires_audio=False,
                strict_optional_caps=False,
            )
            if broll_prof is not None:
                if not is_lipsync or self.satisfies_shot(
                    broll_prof,
                    shot,
                    AssetKind.VIDEO,
                    effective_requires_audio=True,
                    strict_optional_caps=False,
                ):
                    return broll_prof
                return self._select_legacy_lipsync(shot, excluded=excluded, is_duet=is_duet)

        if is_lipsync:
            return self._select_legacy_lipsync(shot, excluded=excluded, is_duet=is_duet)

        return self._usable_slot(
            "i2v",
            shot,
            AssetKind.VIDEO,
            excluded=excluded,
            effective_requires_audio=False,
            strict_optional_caps=False,
        )

    def _scan_fallback(
        self,
        shot: Shot,
        kind: AssetKind,
        *,
        excluded: set[str],
        effective_requires_audio: bool,
        static_pin_active: bool | None = None,
    ) -> ResolvedProfile | None:
        has_driving_video = bool((shot.driving_video or "").strip())
        has_end_guide = self._shot_has_end_guide(shot, static_pin_active=static_pin_active)
        candidates: list[tuple[tuple[int, int, int], ResolvedProfile]] = []
        for idx, (pid, profile) in enumerate(self._profiles.items()):
            if pid in excluded or not self._policy_filter.allows(profile):
                continue
            if kind is AssetKind.STILL and not self._required_still_inputs_available(profile, shot):
                continue
            if kind is AssetKind.VIDEO and not self._required_inputs_available(
                profile,
                has_driving_video=has_driving_video,
                has_end_guide=has_end_guide,
            ):
                continue
            if not self.satisfies_shot(
                profile,
                shot,
                kind,
                effective_requires_audio=effective_requires_audio,
                strict_optional_caps=False,
                static_pin_active=static_pin_active,
            ):
                continue
            strict_ok = self.satisfies_shot(
                profile,
                shot,
                kind,
                effective_requires_audio=effective_requires_audio,
                strict_optional_caps=True,
                static_pin_active=static_pin_active,
            )
            audio_match = (
                0
                if (
                    kind is AssetKind.VIDEO
                    and not effective_requires_audio
                    and not profile.capabilities.outputs_audio
                )
                else (1 if kind is AssetKind.VIDEO and not effective_requires_audio else 0)
            )
            candidates.append(((0 if strict_ok else 1, audio_match, idx), profile))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    def _rejection_summary(
        self,
        shot: Shot,
        kind: AssetKind,
        *,
        excluded: set[str],
        effective_requires_audio: bool,
    ) -> str:
        if not self._profiles:
            return "no workflow profiles registered"
        details: list[str] = []
        expected_modality = _kind_modality(kind)
        for pid, profile in self._profiles.items():
            if pid in excluded:
                details.append(f"{pid}: excluded")
            elif (policy_reason := self._policy_filter.rejection_reason(profile)) is not None:
                details.append(f"{pid}: {policy_reason}")
            elif profile.capabilities.modality != expected_modality:
                details.append(
                    f"{pid}: modality {profile.capabilities.modality!r} != {expected_modality!r}"
                )
            elif kind is AssetKind.STILL and not self._required_still_inputs_available(
                profile, shot
            ):
                details.append(f"{pid}: requires reference_image (unavailable for non-singer shot)")
            elif effective_requires_audio and not (
                {"audio_stem", "audio_video"} & profile.capabilities.inputs
            ):
                details.append(f"{pid}: missing audio input capability")
            else:
                details.append(f"{pid}: missing required shot capabilities")
        return "; ".join(details)

    def _validate_explicit_profile(
        self,
        profile_id: str,
        label: str,
        shot: Shot,
        kind: AssetKind,
        *,
        effective_requires_audio: bool,
        static_pin_active: bool | None = None,
    ) -> ResolvedProfile:
        candidate = self._profiles.get(profile_id)
        if candidate is None:
            raise ConfigError(f"{label} {profile_id!r} for shot {shot.id!r} is not defined.")
        policy_reason = self._policy_filter.rejection_reason(candidate)
        if policy_reason is not None:
            raise ConfigError(
                f"{label} {profile_id!r} for shot {shot.id!r} blocked by policy: {policy_reason}"
            )
        if not self.satisfies_shot(
            candidate,
            shot,
            kind,
            effective_requires_audio=effective_requires_audio,
            strict_optional_caps=True,
            static_pin_active=static_pin_active,
        ):
            raise ConfigError(
                f"{label} {profile_id!r} does not satisfy {kind.value} capabilities "
                f"for shot {shot.id!r}."
            )
        return candidate

    def resolve(
        self,
        shot: Shot,
        kind: AssetKind,
        *,
        draft: bool = False,
        exclude_profiles: Collection[str] = (),
        is_duet_lipsync: bool | None = None,
        style_tags_context: str = "",
        target_profile_override: str | None = None,
        manifest: Manifest | None = None,
        static_pin_active: bool | None = None,
    ) -> ResolvedProfile:
        """Select the best permitted ``ResolvedProfile`` for ``shot`` and ``kind``."""
        excluded = set(exclude_profiles)
        req_audio = self.effective_requires_audio(shot, kind)
        if is_duet_lipsync is not None:
            is_duet = is_duet_lipsync
        elif manifest is not None:
            is_duet = len(manifest.singing_characters(shot)) >= 2
        else:
            is_duet = len(shot.singers) >= 2

        if target_profile_override is not None:
            return self._validate_explicit_profile(
                target_profile_override,
                "Target profile override",
                shot,
                kind,
                effective_requires_audio=req_audio,
                static_pin_active=static_pin_active,
            )

        shot_override = (
            shot.image_profile_override if kind is AssetKind.STILL else shot.video_profile_override
        )
        if shot_override is not None and shot_override not in excluded:
            return self._validate_explicit_profile(
                shot_override,
                f"Shot {kind.value}_profile_override",
                shot,
                kind,
                effective_requires_audio=req_audio,
                static_pin_active=static_pin_active,
            )

        for rule in self._routing.rules:
            if not self._rule_matches(
                rule,
                shot,
                kind,
                draft=draft,
                effective_requires_audio=req_audio,
                is_duet=is_duet,
                style_tags_context=style_tags_context,
                static_pin_active=static_pin_active,
            ):
                continue
            cand = self._usable_slot(
                rule.profile,
                shot,
                kind,
                excluded=excluded,
                effective_requires_audio=req_audio,
                strict_optional_caps=True,
                allow_audio_only=(req_audio or rule.requires_audio is False),
                static_pin_active=static_pin_active,
            )
            if cand is not None:
                return cand

        legacy = self._resolve_legacy(
            shot,
            kind,
            draft=draft,
            excluded=excluded,
            effective_requires_audio=req_audio,
            is_duet=is_duet,
            static_pin_active=static_pin_active,
        )
        if legacy is not None:
            return legacy

        scanned = self._scan_fallback(
            shot,
            kind,
            excluded=excluded,
            effective_requires_audio=req_audio,
            static_pin_active=static_pin_active,
        )
        if scanned is not None:
            return scanned

        reasons = self._rejection_summary(
            shot,
            kind,
            excluded=excluded,
            effective_requires_audio=req_audio,
        )
        raise ConfigError(
            f"No permitted {kind.value} profile matches shot {shot.id!r} "
            f"(requires_audio={req_audio}): {reasons}"
        )


@dataclass(frozen=True)
class BundledProfileInfo:
    """Summary of one bundled workflow profile template evaluated against a policy."""

    profile_id: str
    bindings_file: str
    description: str
    metadata: ProfileMetadata
    allowed: bool
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "bindings_file": self.bindings_file,
            "description": self.description,
            "allowed": self.allowed,
            "rejection_reason": self.rejection_reason,
            "profile": self.metadata.model_dump(mode="json"),
        }


_MAX_BINDINGS_FILE_BYTES = 1024 * 1024
_SYMLINK_ERRNOS = frozenset(
    err
    for err in (
        errno.ELOOP,
        getattr(errno, "EMLINK", -1),
        getattr(errno, "EFTYPE", -1),
    )
    if err >= 0
)


def _escape_unsafe_char(ch: str) -> str:
    code = ord(ch)
    if code <= 0xFF:
        return f"\\x{code:02x}"
    if code <= 0xFFFF:
        return f"\\u{code:04x}"
    return f"\\U{code:08x}"


def _single_line_reason(exc: BaseException) -> str:
    collapsed = " ".join(str(exc).splitlines())
    return "".join(
        _escape_unsafe_char(ch) if unicodedata.category(ch) in {"Cc", "Cf"} else ch
        for ch in collapsed
    )


def _is_symlink_safe(path: Path) -> bool:
    try:
        return path.is_symlink()
    except OSError:
        return False


def _read_regular_bytes(path: Path) -> bytes | None:
    """Read bytes from a regular, non-symlinked, size-bounded ``Path`` using ``O_NOFOLLOW``."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        log.warning(
            "Skipping unreadable bindings file %r: %s",
            path.name,
            _single_line_reason(exc),
        )
        return None
    if stat.S_ISLNK(st.st_mode):
        log.warning("Skipping symlinked bindings file %r.", path.name)
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    if st.st_size > _MAX_BINDINGS_FILE_BYTES:
        log.warning(
            "Skipping oversized bindings file %r (larger than %d bytes).",
            path.name,
            _MAX_BINDINGS_FILE_BYTES,
        )
        return None

    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno in _SYMLINK_ERRNOS or _is_symlink_safe(path):
            log.warning("Skipping symlinked bindings file %r.", path.name)
        elif exc.errno != errno.ENOENT:
            log.warning(
                "Skipping unreadable bindings file %r: %s",
                path.name,
                _single_line_reason(exc),
            )
        return None

    try:
        fd_st = os.fstat(fd)
        if not stat.S_ISREG(fd_st.st_mode):
            return None
        if fd_st.st_size > _MAX_BINDINGS_FILE_BYTES:
            log.warning(
                "Skipping oversized bindings file %r (larger than %d bytes).",
                path.name,
                _MAX_BINDINGS_FILE_BYTES,
            )
            return None
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            return handle.read(_MAX_BINDINGS_FILE_BYTES + 1)
    except OSError as exc:
        log.warning(
            "Skipping unreadable bindings file %r: %s",
            path.name,
            _single_line_reason(exc),
        )
        return None
    finally:
        if fd >= 0:
            os.close(fd)


def _read_bindings_entry(entry: Any) -> str | None:
    """Read a regular, non-symlinked, size-bounded ``*.bindings.json`` entry.

    Returns ``None`` when ``entry`` should be skipped (symlink, non-regular file such as a
    directory or FIFO, oversized file, unreadable file, or non-UTF-8 content).
    """
    if isinstance(entry, Path):
        raw = _read_regular_bytes(entry)
        if raw is None:
            return None
    else:
        try:
            if not entry.is_file():
                return None
            with entry.open("rb") as handle:
                raw = handle.read(_MAX_BINDINGS_FILE_BYTES + 1)
        except OSError as exc:
            log.warning(
                "Skipping unreadable bindings file %r: %s",
                entry.name,
                _single_line_reason(exc),
            )
            return None

    if len(raw) > _MAX_BINDINGS_FILE_BYTES:
        log.warning(
            "Skipping oversized bindings file %r (larger than %d bytes).",
            entry.name,
            _MAX_BINDINGS_FILE_BYTES,
        )
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        log.warning("Skipping invalid bindings file %r: %s", entry.name, _single_line_reason(exc))
        return None


def list_bundled_profiles(
    policy: PolicyConfig | None = None,
    *,
    profile_filter: ProfileFilterHook | None = None,
    modality: Literal["image", "video"] | None = None,
    directory: Path | None = None,
) -> list[BundledProfileInfo]:
    """Load ``*.bindings.json`` profiles and evaluate their policy status.

    Reads the starter bindings shipped with the package, or every bindings file in
    ``directory`` when one is given (for example a project's ``workflows`` folder).
    Symlinks and non-regular files are skipped without following links; unreadable,
    oversized, or invalid bindings files are logged as warnings and skipped so remaining
    valid profiles are still returned.
    """
    policy_filter = PolicyFilter(policy, profile_filter=profile_filter)
    wf_dir: Any
    if directory is None:
        wf_dir = resources.files("mvdirector") / "templates" / "workflows"
    else:
        try:
            is_dir = directory.is_dir()
        except OSError as exc:
            raise ConfigError(f"Could not inspect profile directory {directory}: {exc}") from exc
        if not is_dir:
            raise ConfigError(f"Profile directory {directory} does not exist or is not a folder.")
        wf_dir = directory
    try:
        entries = sorted(
            (entry for entry in wf_dir.iterdir() if entry.name.endswith(".bindings.json")),
            key=lambda entry: entry.name,
        )
    except OSError as exc:
        raise ConfigError(f"Could not read profile directory {wf_dir}: {exc}") from exc
    results: list[BundledProfileInfo] = []
    for entry in entries:
        text = _read_bindings_entry(entry)
        if text is None:
            continue
        stem = entry.name.removesuffix(".bindings.json")
        try:
            bindings = WorkflowBindings.model_validate_json(text)
            template = WorkflowTemplate(stem, bindings, graph={})
            meta = template.effective_profile(profile_id=stem)
        except (ConfigError, ValueError) as exc:
            log.warning(
                "Skipping invalid bindings file %r: %s",
                entry.name,
                _single_line_reason(exc),
            )
            continue
        pid = meta.id or stem
        if not pid:
            log.warning(
                "Skipping invalid bindings file %r: empty profile id.",
                entry.name,
            )
            continue
        try:
            # A filename-derived id is printed verbatim by `mvd profiles`; hold it to the same
            # safe-id rule as an explicit `profile.id` so a crafted filename in an untrusted
            # folder cannot inject terminal escape sequences.
            validate_safe_id(pid, "profile id")
        except ValueError as exc:
            log.warning(
                "Skipping invalid bindings file %r: %s",
                entry.name,
                _single_line_reason(exc),
            )
            continue
        if modality is not None and (
            meta.capabilities is None or meta.capabilities.modality != modality
        ):
            continue
        resolved = ResolvedProfile(profile_id=pid, template=template, metadata=meta)
        reason = policy_filter.rejection_reason(resolved)
        results.append(
            BundledProfileInfo(
                profile_id=pid,
                bindings_file=entry.name,
                description=bindings.description,
                metadata=meta,
                allowed=reason is None,
                rejection_reason=reason,
            )
        )
    return results
