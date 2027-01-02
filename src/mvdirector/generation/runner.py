# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The generate -> quality-check -> retry loop for stills and videos.

For each shot and asset kind the runner keeps generating until an attempt passes QC
or the attempt allowance is used up, saving the manifest after every attempt so a
run can be interrupted and resumed at any point.
"""

from __future__ import annotations

import contextvars
import hashlib
import inspect
import json
import logging
import math
import os
import re
import sys
import tempfile
import threading
import time
import unicodedata
import weakref
from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NamedTuple

from mvdirector import assemble, media, plugins
from mvdirector.comfy.cache import ComfyRenderCache, canonical_graph_key, file_sha256
from mvdirector.comfy.client import ComfyClient, call_comfy_run
from mvdirector.comfy.profiles import PromptDialectSpec, ResolvedProfile
from mvdirector.comfy.provider import (
    ComfyEndpointProvider,
    ProfileAwareComfyProvider,
    ShotAwareComfyProvider,
    StaticComfyProvider,
)
from mvdirector.comfy.router import ProfileRouter
from mvdirector.comfy.workflow import OutputSpec, WorkflowTemplate
from mvdirector.config import ProfileEscalationRule, VideoConfig, validate_max_concurrency
from mvdirector.errors import (
    BudgetExceeded,
    ComfyCancelledError,
    ComfyJobError,
    ConfigError,
    MediaToolError,
    MVDError,
    WorkflowBindingError,
)
from mvdirector.generation import plates
from mvdirector.generation.candidates import ensure_upload_audio_track
from mvdirector.generation.cutout import resolve_conditioning_asset_path
from mvdirector.generation.driving_retiming import retime_driving_video_for_shot
from mvdirector.llm.base import CallTelemetry, collect_call_telemetry
from mvdirector.models import (
    BASE_STATE,
    MAX_SIMULTANEOUS_MEMBERS,
    TEMPORAL_DEFECT_TAGS,
    WIDE_ENSEMBLE_MIN_MEMBERS,
    WIDE_ENSEMBLE_STILL_SIZE,
    Analysis,
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    CameraMove,
    Character,
    CheckResult,
    CheckStatus,
    ContinuityMode,
    ConversionLockReason,
    DefectTag,
    Framing,
    ImageRole,
    Manifest,
    ModelLimitInfo,
    PropDesign,
    QCReport,
    ReferenceSet,
    RescueOption,
    RescueSuggestion,
    RetryOverride,
    RetryStrategy,
    Review,
    ReviewDecision,
    Shot,
    ShotSpec,
    ShotType,
    VideoRole,
    VideoStyle,
    current_motion_facts,
    update_shot_spec,
)
from mvdirector.planning import prompts
from mvdirector.planning.compiled import (
    CompiledAttempt,
    append_prompt_outcome,
    build_attempt_outcome_record,
    render_compiled_attempt,
    resolve_shot_staging,
    staging_from_resolved,
    use_active_compiled_attempt,
)
from mvdirector.planning.planner import apply_rule_based_cutaway
from mvdirector.planning.renderer import has_character_ref, render_reference_legend
from mvdirector.planning.resolver import (
    ResolveContext,
    ResolvedShotIntent,
    compute_pre_onset_silence_seconds,
    effective_retry_override,
    effective_shot_motion_action,
    effective_shot_still_scene,
    resolve_shot_intent,
    shot_overlaps_vocal_sustain,
)
from mvdirector.planning.section_lock import _section_key
from mvdirector.planning.segmenter import frames_for
from mvdirector.planning.telemetry import (
    PromptEventSink,
    PromptQualityEvent,
    classify_routing_error,
    compute_vocal_coverage,
    emit_prompt_event,
    sanitize_enum_token,
    sanitize_rule_slug,
)
from mvdirector.project import Project, compute_shot_field_diff, require_safe_id
from mvdirector.qc.faces import IdentityReference, load_rgb
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.image import check_end_frame_framing_parity
from mvdirector.qc.tiebreaker import (
    PreEscalationTieBreakerRequest,
    TieBreakerHook,
    apply_tie_breaker_verdict,
    estimate_tie_breaker_cost,
    invoke_tie_breaker,
    is_lipsync_only_failure,
    keep_vision_after_lipsync_failure,
)
from mvdirector.retry import (
    AttemptPlan,
    RetryPolicy,
    classify_video_lipsync_failure,
    detect_model_limit,
    evaluate_flf2v_static_pin,
    has_consecutive_pose_mismatch,
    is_advisory_check,
    is_camera_or_framing_drift_failure,
    is_complex_timing_or_prop_motion,
    is_content_refusal_error,
    is_escalation_chain_exhausted,
    is_hero_shot,
    is_vision_unretryable_failure,
    is_vision_unverified_check,
    is_visual_motion_failure,
    model_limit_info,
    select_escalation_profile,
)
from mvdirector.store import atomic_write, path_is_file

log = logging.getLogger(__name__)

_WIDE_ASPECT_TOLERANCE = 0.03
_MAX_INFRA_RETRIES_PER_SHOT = 3
_QC_CHECK_PREFIX_RE = re.compile(
    r"^(?:[a-z]+(?:_[a-z0-9]+)+|lipsync|temporal|resolution|exposure|sharpness|motion)\s*:\s*"
)
_EXTRA_REAR_VIEW_RE = re.compile(
    r"\b(?:"
    r"back[\s-]+(?:view|angle|shot|perspective)"
    r"|rear\s+perspective"
    r"|(?:seen|viewed|filmed|framed|shot|captured|photographed)\s+from\s+the\s+back"
    r"|looking\s+at\s+(?:the\s+|his\s+|her\s+|their\s+)?back"
    r")\b",
    re.IGNORECASE,
)
_OBJECT_INSERT_CUE_RE = re.compile(
    r"\b(?:"
    r"insert(?:\s+shot)?"
    r"|detail(?:\s+(?:shot|view|frame|framing))?"
    r"|(?:object|prop)\s+close[\s-]?up"
    r"|close[\s-]?up\s+insert"
    r")\b",
    re.IGNORECASE,
)
_FACE_EXPLICITLY_EXCLUDED_RE = re.compile(
    r"\b(?:"
    r"no\s+face\s+visible"
    r"|without\s+(?:showing\s+)?(?:the\s+|his\s+|her\s+|their\s+)?face"
    r"|face\s+(?:out\s+of\s+(?:the\s+)?(?:frame|view|shot)"
    r"|off[\s-]?(?:camera|screen|frame)|unseen|hidden|not\s+(?:visible|shown))"
    r")\b",
    re.IGNORECASE,
)
_PERSON_SUBJECT_RE = re.compile(
    r"\b(?:singer|performer|vocalist|musician|player|character|person|figure|man|woman|"
    r"girl|boy|child|kid|dancer|she|he|they|her|his|their)\b",
    re.IGNORECASE,
)


def _strip_qc_check_prefix(text: str) -> str:
    """Strip internal QC check-name prefixes (e.g. ``vision_spec: ``) without touching prose."""
    cleaned = " ".join(text.split())
    while True:
        updated = _QC_CHECK_PREFIX_RE.sub("", cleaned, count=1).strip()
        if updated == cleaned:
            return cleaned
        cleaned = updated


def _dedup_repair_phrases(items: Iterable[str]) -> list[str]:
    """Order-preserving normalized deduplication with internal check-prefix stripping."""
    deduped: list[str] = []
    seen: set[str] = set()
    for raw in items:
        for clause in str(raw).split(";"):
            cleaned = _strip_qc_check_prefix(clause)
            if not cleaned:
                continue
            key = cleaned.rstrip(".!?").casefold()
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(cleaned)
    return deduped


def _has_unnegated_face_focus(text: str) -> bool:
    """True when ``text`` contains a non-negated, in-frame face/portrait focus cue."""
    return prompts.has_unnegated_face_focus(text)


def is_tight_object_insert(
    manifest: Manifest | None,
    shot: Shot,
    raw_still: str = "",
    *,
    staging: Any | None = None,
    resolved: ResolvedShotIntent | None = None,
    overlay_hook: Any | None = None,
) -> bool:
    """True when ``shot`` is a tight prop/object/hands insert with no frontal face focus."""
    if shot.type is ShotType.LIPSYNC:
        return False
    eff_staging = (
        staging
        if staging is not None
        else (
            staging_from_resolved(shot, resolved)
            if resolved is not None
            else (
                resolve_shot_staging(manifest, shot, overlay_hook=overlay_hook)
                if manifest is not None
                else None
            )
        )
    )
    if eff_staging is None:
        return False
    if eff_staging.is_hands_detail or eff_staging.is_tight_insert:
        return True
    if (
        eff_staging.framing is Framing.WIDE
        or eff_staging.is_distant
        or eff_staging.is_overhead_wide
    ):
        return False
    raw = (
        (resolved.still_scene if resolved is not None and resolved.still_scene else "")
        or raw_still
        or (shot.spec.still_scene if shot.spec is not None and shot.spec.still_scene else "")
        or shot.still.prompt_override
        or shot.still_prompt
        or ""
    ).strip()
    if _has_unnegated_face_focus(raw):
        return False
    if shot.type is ShotType.BROLL:
        return bool(eff_staging.framing is Framing.CLOSE_UP or _OBJECT_INSERT_CUE_RE.search(raw))
    if eff_staging.framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE) and (
        _OBJECT_INSERT_CUE_RE.search(raw) or _FACE_EXPLICITLY_EXCLUDED_RE.search(raw)
    ):
        return True
    if (
        eff_staging.framing is Framing.CLOSE_UP
        and shot.props
        and not _PERSON_SUBJECT_RE.search(raw)
        and manifest is not None
    ):
        char_names = [
            c.name.strip().casefold()
            for _, c, _ in manifest.visible_characters(shot)
            if c.name and c.name.strip()
        ]
        low = raw.casefold()
        if not any(re.search(rf"\b{re.escape(name)}\b", low) for name in char_names):
            for prop in manifest.visual_bible.resolve_props(shot.props):
                terms, head_noun = prompts._prop_search_terms(prop.name, prop.id)
                if any(
                    re.search(rf"\b{re.escape(t)}\b", low)
                    for t in (*terms, *([head_noun] if head_noun else []))
                ):
                    return True
    return False


_WIDE_ACTION_POSE_RE = re.compile(
    r"\b(?:jump(?:s|ing|ed)?|leap(?:s|ing|ed|t)?|bound(?:s|ing|ed)?|spring(?:s|ing)?|sprang|"
    r"mid[\s-]?air|mid[\s-]?leap|run(?:s|ning)?|ran|sprint(?:s|ing|ed)?|dash(?:es|ing|ed)?|"
    r"danc(?:e|es|ing|ed)|twirl(?:s|ing|ed)?|spin(?:s|ning)?|lung(?:e|es|ing|ed)|climbs?|"
    r"climbing|strid(?:e|es|ing)|walk(?:s|ing|ed)\s+(?:toward|away|through|across|into|down|up)|"
    r"charg(?:e|es|ing)|vault(?:s|ing|ed)?)\b",
    re.IGNORECASE,
)


_REPAIR_OVERRIDE_CLAUSE_RE = re.compile(
    r"\b(?:"
    r"pull\s+back\s+to\s+a\s+(?:true\s+)?(?:wide|medium|full)\b|"
    r"frame\s+tighter\b|"
    r"(?:switch|change|reframe|crop)\s+(?:to\s+)?(?:a\s+)?"
    r"(?:close[- ]?up|medium[- ]?close|medium|wide)\s+shot\b|"
    r"(?:zoom|dolly|pan|tilt|track|orbit|crane)\s+"
    r"(?:in|out|left|right|up|down|back|forward|around)\b"
    r")",
    re.IGNORECASE,
)


def _filter_repair_directives(
    phrases: Sequence[str],
    compiled: CompiledAttempt | None,
) -> list[str]:
    """Filter QC hints/issues for ``REPAIR_STILL`` against ``compiled`` invariants."""
    cleaned: list[str] = []
    is_lipsync = compiled is not None and compiled.shot_type is ShotType.LIPSYNC
    for phrase in phrases:
        text = phrase.strip()
        if not text:
            continue
        if is_lipsync:
            text = prompts.strip_closed_mouth_directives_for_lipsync(text).strip()
        if not text:
            continue
        # Strip clauses asking to override composition/framing/camera move during an in-place edit.
        kept_clauses: list[str] = []
        for sub in re.split(r"(?<=[.;!?])\s+", text):
            sub_clean = sub.strip()
            if not sub_clean or _REPAIR_OVERRIDE_CLAUSE_RE.search(sub_clean):
                continue
            kept_clauses.append(sub_clean)
        rejoined = " ".join(kept_clauses).strip(" ,;")
        if rejoined:
            cleaned.append(rejoined)
    return cleaned


def resolve_still_size(
    shot: Shot,
    manifest: Manifest,
    video: VideoConfig,
    *,
    profile: ResolvedProfile | None = None,
    draft: bool = False,
    framing: Framing | None = None,
) -> tuple[int, int]:
    """Resolve still ``(width, height)``, enforcing 1536x864 on 6-7 person wide shots."""
    if profile is not None:
        width, height = profile.resolve_render_size(
            video.width, video.height, draft=draft, fallback_video_cfg=video
        )
    else:
        width, height = video.generation_size(draft=draft)

    effective_framing = (
        framing if framing is not None else resolve_shot_staging(manifest, shot).framing
    )
    if not shot.type.shows_singer or effective_framing is not Framing.WIDE:
        return (width, height)
    if len(manifest.visible_characters(shot)) < WIDE_ENSEMBLE_MIN_MEMBERS:
        return (width, height)

    min_long, min_short = WIDE_ENSEMBLE_STILL_SIZE
    is_landscape = video.width >= video.height
    req_w, req_h = (min_long, min_short) if is_landscape else (min_short, min_long)
    if width >= req_w and height >= req_h:
        return (width, height)

    project_aspect = video.width / max(1, video.height)
    target_aspect = req_w / req_h
    if abs(project_aspect - target_aspect) / target_aspect <= _WIDE_ASPECT_TOLERANCE:
        target_w, target_h = req_w, req_h
    else:
        scale = max(req_w / max(1, video.width), req_h / max(1, video.height))
        target_w = max(2, ((math.ceil(video.width * scale - 1e-9) + 1) // 2) * 2)
        target_h = max(2, ((math.ceil(video.height * scale - 1e-9) + 1) // 2) * 2)

    if profile is not None:
        return profile.resolve_render_size(target_w, target_h, draft=False, fallback_video_cfg=None)
    return (target_w, target_h)


@dataclass(frozen=True)
class RunEvent:
    """One structured progress event from a generation run.

    ``kind`` is one of ``warning`` (preflight problems, in ``message``), ``qc_summary`` (the
    active and skipped checks, before any GPU time is spent), ``phase_started``,
    ``attempt_started``, ``attempt_finished``, ``asset_passed``, ``shot_converted``,
    ``asset_exhausted``, ``asset_restarted`` (a video ran out of attempts and, with
    ``retry.keep_still_on_video_fail`` false, both the still and the video went back to pending
    for the next run) and ``run_finished``. Anything building a UI or persisting progress
    subscribes to these instead of parsing log lines.
    """

    kind: str
    asset: str = ""  # "still" or "video"
    shot_id: str = ""
    attempt: int = 0
    strategy: str = ""
    passed: bool | None = None
    score: float | None = None
    issues: list[str] = field(default_factory=list)
    error: str | None = None
    generations_used: int = 0
    message: str = ""  # human-readable text for ``warning`` events
    active_checks: list[str] = field(default_factory=list)  # ``qc_summary`` only
    skipped_checks: list[tuple[str, str]] = field(default_factory=list)  # (names, reason)


RunObserver = Callable[[RunEvent], None]
VideoParamsHook = Callable[[Shot, WorkflowTemplate, Mapping[str, Any]], Mapping[str, Any] | None]

_RESERVED_VIDEO_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "positive_prompt",
        "negative_prompt",
        "nag_enabled",
        "lyrics",
        "seed",
        "image",
        "width",
        "height",
        "latent_width",
        "latent_height",
        "num_frames",
        "duration",
        "fps",
        "audio",
        "audio_2",
        "audio_video",
        "end_image",
        "driving_video",
        "previz_video",
        "previz_depth_video",
        "set_spot_image",
        "grade_ref_image",
        "set_image",
        "draft_grid_image",
        "mask_1",
        "mask_2",
        "context_video",
        "lock_mouth",
        "detect_face",
        "speaker_mode",
        "motion_speed",
        "steps",
        "skip_inline_upscale",
    }
)
_RESERVED_VIDEO_PARAM_PREFIXES: tuple[str, ...] = ("reference_", "prop_image")


def _is_numeric_template_param(template: WorkflowTemplate, key: str) -> bool:
    """True when ``key`` binds to a numeric (int/float, non-bool) default or graph input."""
    bindings = getattr(template, "bindings", None)
    if bindings is None:
        return False
    defaults = getattr(bindings, "defaults", None)
    if isinstance(defaults, Mapping):
        default_val = defaults.get(key)
        if isinstance(default_val, (int, float)) and not isinstance(default_val, bool):
            return True
    inputs = getattr(bindings, "inputs", None)
    graph = getattr(template, "graph", None)
    if not isinstance(inputs, Mapping) or not isinstance(graph, Mapping):
        return False
    for target in inputs.get(key, ()):
        node_id = getattr(target, "node", None)
        field_name = getattr(target, "field", None)
        if node_id is None or field_name is None:
            continue
        node = graph.get(str(node_id))
        if not isinstance(node, Mapping):
            continue
        node_inputs = node.get("inputs")
        if not isinstance(node_inputs, Mapping):
            continue
        bound_val = node_inputs.get(field_name)
        if isinstance(bound_val, (int, float)) and not isinstance(bound_val, bool):
            return True
    return False


def _validate_optional_positive_seconds(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ConfigError(f"{name} must be a finite number > 0, got {value!r}.")
    return float(value)


class RunBudget:
    """Caps generations, GPU time, and wall-clock time per run so runaway loops stop cleanly."""

    def __init__(
        self,
        limit: int,
        *,
        max_gpu_seconds: float | None = None,
        max_wall_seconds: float | None = None,
    ) -> None:
        self.limit = limit
        self.max_gpu_seconds = _validate_optional_positive_seconds(
            max_gpu_seconds, "max_gpu_seconds"
        )
        self.max_wall_seconds = _validate_optional_positive_seconds(
            max_wall_seconds, "max_wall_seconds"
        )
        self._used = 0
        self._gpu_seconds_used = 0.0
        self._start_wall = time.monotonic()
        self._lock = threading.Lock()

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @used.setter
    def used(self, value: int) -> None:
        with self._lock:
            self._used = value

    @property
    def gpu_seconds_used(self) -> float:
        with self._lock:
            return self._gpu_seconds_used

    def record_gpu_seconds(self, seconds: float) -> float:
        """Record elapsed GPU render seconds and return the cumulative total."""
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            return self.gpu_seconds_used
        added = max(0.0, float(seconds)) if math.isfinite(seconds) else 0.0
        with self._lock:
            self._gpu_seconds_used += added
            return self._gpu_seconds_used

    def consume(self) -> int:
        with self._lock:
            if self._used >= self.limit:
                raise BudgetExceeded(
                    f"Reached the limit of {self.limit} generations for this run "
                    "(retry.max_generations_per_run). Progress is saved; run again to continue."
                )
            if self.max_gpu_seconds is not None and self._gpu_seconds_used >= self.max_gpu_seconds:
                raise BudgetExceeded(
                    f"Reached the GPU time limit of {self.max_gpu_seconds:g}s for this run "
                    f"(used {self._gpu_seconds_used:.1f}s). "
                    "Progress is saved; run again to continue."
                )
            if (
                self.max_wall_seconds is not None
                and (time.monotonic() - self._start_wall) >= self.max_wall_seconds
            ):
                raise BudgetExceeded(
                    f"Reached the wall-clock time limit of {self.max_wall_seconds:g}s for this "
                    "run. Progress is saved; run again to continue."
                )
            self._used += 1
            return self._used

    def refund(self) -> None:
        """Return one reserved slot when endpoint acquisition fails before an attempt starts."""
        with self._lock:
            if self._used > 0:
                self._used -= 1


class _CombinedCancelEvent(threading.Event):
    """Threading event that reports set when either an internal abort or caller cancel fires."""

    def __init__(self, abort_event: threading.Event, caller_event: threading.Event) -> None:
        super().__init__()
        self._abort_event = abort_event
        self._caller_event = caller_event

    def is_set(self) -> bool:
        return super().is_set() or self._abort_event.is_set() or self._caller_event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        super().wait(timeout=timeout)
        return self.is_set()


_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_PREFIXED_ID_RE = re.compile(
    r"(?i)\b(job|prompt|task|request|req|worker|pid)([_:=#\s-]+)(?:[0-9a-fA-F]{4,}|\d+)\b"
)
_HEX_TOKEN_RE = re.compile(r"\b(?:0x)?[0-9a-fA-F]{8,}\b")
_LONG_NUM_ID_RE = re.compile(r"\b\d{4,}\b")
_DETERMINISTIC_ERROR_PREFIXES = (
    "ComfyUI rejected the workflow:",
    "ComfyUI returned an unsafe output path:",
    "Invalid ComfyUI ",
    "exceeds the ",
)
_DETERMINISTIC_LIMIT_RE = re.compile(
    r"\bexceeds\s+the\s+\d+(?:\.\d+)?\s*(?:[KMGT]?i?B|bytes?)\b",
    re.IGNORECASE,
)
_TRANSIENT_ERROR_RE = re.compile(
    r"(?i)(?:"
    r"\btimed?[\s_-]+out\b"
    r"|(?<!['\"/\\])(?:\btimeout(?:error)?|(?-i:(?<=[a-z])Timeout(?:Error)?))\b(?!['\"/\\]|\.\w)"
    r"|\b(?:ETIMEDOUT|ECONNRESET|ECONNREFUSED|EPIPE|EHOSTUNREACH|ENETUNREACH)\b"
    r"|\bunreachable\b"
    r"|\bcould\s+not\s+reach\b"
    r"|\bconnect(?:ion)?[\s_-]*(?:reset|refused|aborted|closed|dropped|lost|broken|interrupted|timed?[\s_-]+out|timeout|failed|error)(?:error)?\b"
    r"|\bclosed\s+connection\b"
    r"|\bserver\s+disconnected\b"
    r"|\breset\s+by\s+peer\b"
    r"|\bbroken[\s_-]*pipe(?:error)?\b"
    r"|\bremote[\s_-]*(?:disconnected|protocol[\s_-]*error)\b"
    r"|\b(?:read|write|pool|connect|transport)[\s_-]*error\b"
    r"|\b(?:chunkedencodingerror|incompleteread)\b"
    r"|\b(?:worker|pod)[\s_-]*(?:crashed|died|lost|exited|terminated|unavailable|execution[\s_-]*(?:failed|error))\b"
    r"|\b(?:serverless|remote)[\s_-]+(?:worker|job|pod|endpoint)[\s_-]+(?:crashed|died|lost|terminated|unavailable|failed|error)\b"
    r"|\bexecution[\s_-]*error\b"
    r"|\btemporary\s+failure\s+in\s+name\s+resolution\b"
    r"|\btemporarily\s+unavailable\b"
    r"|\bservice\s+unavailable\b"
    r"|\bbad\s+gateway\b"
    r"|\bgateway[\s_-]+time[\s_-]*out\b"
    r"|\btoo\s+many\s+requests\b"
    r"|\brate[\s-]*limit(?:ed|ing)?\b"
    r"|(?:HTTP(?:/\d+(?:\.\d+)?)?(?:\s+error)?|HTTPStatusError|status(?:\s+code)?|http_status|status_code|returned)(?:\s*[:=]\s*|\s+)(?:429|502|503|504)\b"
    r"|\b(?:429|502|503|504)(?:\s*[:,-]\s*|\s+)(?:too\s+many\s+requests|bad\s+gateway|service\s+unavailable|gateway[\s_-]+time[\s_-]*out)\b"
    r")"
)


def _is_transient_error(msg: str) -> bool:
    """True when an attempt error represents a transient timeout or network/gateway failure."""
    stripped = msg.lstrip()
    if stripped.startswith(_DETERMINISTIC_ERROR_PREFIXES) or _DETERMINISTIC_LIMIT_RE.search(
        stripped
    ):
        return False
    return bool(_TRANSIENT_ERROR_RE.search(msg))


def _normalize_error_for_dedup(msg: str) -> str:
    """Strip transient UUIDs, hex tokens, and numeric job IDs for repeated-error detection."""
    cleaned = _UUID_RE.sub("<id>", msg)
    cleaned = _PREFIXED_ID_RE.sub(r"\1\2<id>", cleaned)
    cleaned = _HEX_TOKEN_RE.sub("<hex>", cleaned)
    cleaned = _LONG_NUM_ID_RE.sub("<num>", cleaned)
    return " ".join(cleaned.split())


_VISION_CHECK_NAMES = frozenset({"vision_spec", "vision_artifacts", "vision_character"})


def _check_is_frame1_defect(check: CheckResult) -> bool:
    """True when Vision QC explicitly marked this failure as baked into Frame 1."""
    if check.present_in_frame1 is not None:
        return check.present_in_frame1
    return check.metrics.get("frame1_defect", 0.0) >= 0.5


def _find_frame1_defect_check(failed_checks: Sequence[CheckResult]) -> CheckResult | None:
    """Return a hard-failed vision check whose defect is already baked into Frame 1."""
    for check in failed_checks:
        if is_vision_unverified_check(check):
            continue
        if check.hard and check.name in _VISION_CHECK_NAMES and _check_is_frame1_defect(check):
            return check
    return None


def _is_approved_frame1_only_failure(shot: Shot, kind: AssetKind, attempt: Attempt) -> bool:
    """True when a video attempt failed solely on a defect baked into a reviewer-approved Frame 1.

    Retrying a video model with new seeds, prompt rewrites, or profile escalations cannot erase
    static traits locked into an already-approved starting still. Rejects mixed failures that
    also carry non-Frame-1 vision issues, direction-beat misses/reversals, or mechanical failures.
    """
    if (
        kind is not AssetKind.VIDEO
        or not shot.still.is_reviewer_approved
        or shot.continuity is ContinuityMode.CONTINUE
        or attempt.error is not None
        or attempt.qc is None
        or attempt.qc.passed
    ):
        return False
    failed_hard = [c for c in attempt.qc.failed_checks if c.hard]
    if not failed_hard:
        return False
    for check in failed_hard:
        if check.name not in _VISION_CHECK_NAMES or is_vision_unverified_check(check):
            return False
        if (
            check.metrics.get("beats_missed", 0.0) >= 0.5
            or check.metrics.get("beats_reversed", 0.0) >= 0.5
        ):
            return False
        if not _check_is_frame1_defect(check):
            return False
        if any(tag in TEMPORAL_DEFECT_TAGS for tag in check.defect_tags):
            return False
    return True


@dataclass
class _UploadTable:
    """Per-client upload cache and remote-name -> local-file mapping for graph caching."""

    uploads: dict[tuple[Path, int, int], str] = field(default_factory=dict)
    uploaded_local: dict[str, Path] = field(default_factory=dict)
    uploaded_digests: dict[str, str] = field(default_factory=dict)
    in_flight: dict[tuple[Path, int, int], threading.Event] = field(default_factory=dict)


@dataclass
class _PreparedAttempt:
    """Inputs computed once before dispatching one ComfyUI render."""

    shot: Shot
    kind: AssetKind
    plan: AttemptPlan
    attempt: Attempt
    destination: Path
    prev_attempt: Attempt | None
    has_explicit_instruction: bool
    still_refs: list[tuple[str, str, Path]] = field(default_factory=list)
    still_targets: set[tuple[str, str]] = field(default_factory=set)
    prop_refs: list[tuple[str, Path]] = field(default_factory=list)
    repair_source: Path | None = None
    video_refs: list[tuple[str, str, Path]] = field(default_factory=list)
    video_targets: set[tuple[str, str]] = field(default_factory=set)
    video_spot_plate: Path | None = None
    video_grade_ref: Path | None = None
    video_char_ref_videos: list[tuple[str, str, Path, bool]] = field(default_factory=list)
    video_driving: Path | None = None
    video_context_source: tuple[Shot, Path, int] | None = None
    profile: ResolvedProfile | None = None
    compiled: CompiledAttempt | None = None


class _CutawayShotSnapshot(NamedTuple):
    """Complete mutable shot snapshot captured before cutaway rescue for lossless rollback."""

    fallback_from: ShotType | None
    type: ShotType
    continuity: ContinuityMode
    setting: str
    framing: Framing
    camera_angle: str
    look_direction: Literal["", "screen_left", "screen_right", "camera"]
    ots_shoulder: Literal["", "left", "right"]
    props: list[str]
    allow_cuts: bool
    lock_mouth: bool
    character: str | None
    characters: list[str]
    singers: list[str]
    wardrobe: str | None
    character_wardrobes: dict[str, str]
    still_prompt: str
    motion_prompt: str
    spec: ShotSpec | None
    still: AssetState
    image_role: ImageRole | None
    video_role: VideoRole | None
    requires_audio_input: bool
    image_profile: str | None
    video_profile: str | None
    composited_surface: Literal["screen", "mirror", "sign"] | None = None


def _apply_cutaway_snapshot(shot: Shot, snap: _CutawayShotSnapshot) -> None:
    """Restore every mutable field captured in ``snap`` onto ``shot``."""
    shot.fallback_from = snap.fallback_from
    shot.type = snap.type
    shot.continuity = snap.continuity
    shot.setting = snap.setting
    shot.camera_angle = snap.camera_angle
    shot.look_direction = snap.look_direction
    shot.ots_shoulder = snap.ots_shoulder
    shot.props = list(snap.props)
    shot.allow_cuts = snap.allow_cuts
    shot.lock_mouth = snap.lock_mouth
    shot.character = snap.character
    shot.characters = list(snap.characters)
    shot.singers = list(snap.singers)
    shot.wardrobe = snap.wardrobe
    shot.character_wardrobes = dict(snap.character_wardrobes)
    if snap.spec is not None:
        shot.spec = snap.spec.model_copy(deep=True)
        update_shot_spec(
            shot,
            framing=snap.framing,
            still_scene=snap.spec.still_scene,
            motion_action=snap.spec.motion_action,
        )
    else:
        update_shot_spec(
            shot,
            framing=snap.framing,
            still_scene=snap.still_prompt,
            motion_action=snap.motion_prompt,
        )
    shot.still = snap.still.model_copy(deep=True)
    shot.image_role = snap.image_role
    shot.video_role = snap.video_role
    shot.requires_audio_input = snap.requires_audio_input
    shot.image_profile = snap.image_profile
    shot.video_profile = snap.video_profile
    shot.composited_surface = snap.composited_surface


@dataclass
class _CutawayRescueContext:
    """Rollback state while a lip-sync shot generates its rescue b-roll still."""

    shot: Shot
    video_state: AssetState
    snapshot: _CutawayShotSnapshot
    on_fail: str  # "keep_passed_video" or "fallback_to_performance"
    passed_attempt: Attempt | None = None
    restored: bool = False


@dataclass
class _SkinFixJob:
    """Deferred GPU skin_fix refinement for a still that already passed initial QC."""

    prepared: _PreparedAttempt
    cutaway_rescue: _CutawayRescueContext | None
    skin_dst: Path | None = None
    strength: float = 0.3
    error: str | None = None


@dataclass
class _WorkItem:
    """One unit of work queued for a GPU worker in the pipelined DAG runner."""

    shot: Shot
    kind: AssetKind
    cutaway_rescue: _CutawayRescueContext | None = None
    skin_fix: _SkinFixJob | None = None


@dataclass
class _QCJob:
    """One completed GPU render handed off to the parallel QC pool."""

    prepared: _PreparedAttempt
    cutaway_rescue: _CutawayRescueContext | None = None
    skin_fix: _SkinFixJob | None = None


_MAX_QC_WORKERS = 16


def load_templates(project: Project, names: Iterable[str]) -> dict[str, WorkflowTemplate]:
    comfy = project.config.comfy
    templates = {}
    for name in names:
        if name not in comfy.workflows:
            raise ConfigError(f"comfy.workflows has no entry for '{name}'")
        bindings_path = project.path(Path(comfy.workflows_dir) / comfy.workflows[name])
        templates[name] = WorkflowTemplate.load(
            name, bindings_path, root=project.root, environ=project.environ()
        )
    return templates


def _read_stamp(marker: Path) -> dict[str, Any] | None:
    """What an audio slice was cut from, or None when it is missing or unreadable."""
    try:
        stamp = json.loads(marker.read_text("utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return stamp if isinstance(stamp, dict) else None


class ShotRunner:
    def __init__(
        self,
        project: Project,
        manifest: Manifest,
        comfy: ComfyClient,
        gates: QualityGates,
        policy: RetryPolicy,
        templates: dict[str, WorkflowTemplate],
        budget: RunBudget,
        observer: RunObserver | None = None,
        draft: bool = False,
        *,
        max_concurrency: int | None = None,
        comfy_provider: ComfyEndpointProvider | None = None,
        router: ProfileRouter | None = None,
        cancel_event: threading.Event | None = None,
        force_end_frame: bool = False,
        overlay_hook: Any | None = None,
        prompt_event_sink: PromptEventSink | None = None,
        attempt_cost_estimator: Callable[[Shot, AssetKind, Attempt, ResolvedProfile | None], float]
        | None = None,
        qc_llm_cost_estimator: Callable[[CallTelemetry], float] | None = None,
        pre_escalation_tie_breaker: TieBreakerHook | None = None,
        merge_on_save: bool = False,
        content_safety_checker: Callable[[str], None] | None = None,
        shot_video_profiles: Mapping[str, ResolvedProfile] | None = None,
        on_phase_complete: Callable[[AssetKind, Sequence[str], Callable[[], Any]], None]
        | None = None,
        video_params_hook: VideoParamsHook | None = None,
    ) -> None:
        raw_concurrency = (
            project.config.comfy.max_concurrency if max_concurrency is None else max_concurrency
        )
        self._max_concurrency = validate_max_concurrency(raw_concurrency)
        self._project = project
        self._manifest = manifest
        self._comfy = comfy
        self._comfy_provider = comfy_provider
        self._gates = gates
        self._policy = policy
        self._templates = templates
        self._budget = budget
        self._observer = observer
        self._draft = draft
        self._force_end_frame = bool(force_end_frame)
        self._overlay_hook = overlay_hook
        self._content_safety_checker = content_safety_checker
        self._prompt_event_sink = prompt_event_sink
        self._on_phase_complete = on_phase_complete
        self._video_params_hook = video_params_hook
        self._attempt_cost_estimator = attempt_cost_estimator
        self._qc_llm_cost_estimator = qc_llm_cost_estimator
        self._pre_escalation_tie_breaker = pre_escalation_tie_breaker
        self._shot_video_profiles: dict[str, ResolvedProfile] = (
            dict(shot_video_profiles) if shot_video_profiles else {}
        )
        self._observed_qc_llm_cost_by_key: dict[tuple[str, AssetKind], float] = {}
        self._merge_on_save = bool(merge_on_save)
        self._shot_baselines: dict[str, dict[str, Any]] = (
            {s.id: s.model_dump(mode="json") for s in manifest.shots} if self._merge_on_save else {}
        )
        self._unflushed_generations = 0
        self._touched_shot_ids: set[str] = set()
        self._emitted_qc_cost_by_shot: dict[str, float] = {
            s.id: round(float(s.qc_retry_cost_usd), 6)
            for s in manifest.shots
            if not isinstance(getattr(s, "qc_retry_cost_usd", 0.0), bool)
            and isinstance(getattr(s, "qc_retry_cost_usd", 0.0), (int, float))
            and math.isfinite(float(s.qc_retry_cost_usd))
            and float(s.qc_retry_cost_usd) > 0.0
        }
        self._router = (
            router
            if router is not None
            else self._build_router_from_templates(templates, project.config)
        )
        self._known_template_slots: set[str] = set(templates)
        self._last_rendered_profile_id: str | None = None

        primary_table = _UploadTable()
        self._primary_upload_table = primary_table
        self._uploads = primary_table.uploads
        self._uploaded_local = primary_table.uploaded_local
        self._uploaded_digests = primary_table.uploaded_digests
        self._upload_tables: weakref.WeakKeyDictionary[Any, _UploadTable] = (
            weakref.WeakKeyDictionary()
        )
        # Keep a strong reference alongside the table so GC + allocator address reuse cannot
        # map a newly allocated non-weakrefable client (e.g. a different pod) onto stale uploads.
        self._unweakref_upload_tables: dict[int, tuple[Any, _UploadTable]] = {}
        with suppress(TypeError):
            self._upload_tables[comfy] = primary_table

        self._file_hashes: dict[tuple[Path, int, int], str] = {}
        self._identities: dict[tuple[tuple[str, tuple[str, ...]], ...], IdentityReference] = {}
        self._warned: set[str] = set()
        self._analysis_beats: list[float] | None = None
        self._analysis_cache: Analysis | None = None
        self._analysis_loaded: bool = False
        self._cache: ComfyRenderCache | None = (
            ComfyRenderCache(project.path(".comfy_cache"))
            if project.config.comfy.cache_enabled
            else None
        )

        # All runner locks are independent leaf locks (never nested inside each other) to
        # guarantee deadlock freedom while GPU renders and QC/Vision calls run in parallel.
        self._manifest_lock = threading.RLock()
        self._observer_lock = threading.Lock()
        self._upload_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._client_pool_lock = threading.Lock()
        self._media_cache_lock = threading.Lock()
        self._primary_busy = False
        self._caller_cancel_event = cancel_event
        self._abort_event = threading.Event()
        self._inflight_cancel_event = threading.Event()
        self._effective_cancel: threading.Event = (
            _CombinedCancelEvent(self._inflight_cancel_event, cancel_event)
            if cancel_event is not None
            else self._inflight_cancel_event
        )
        self._relay_active = False

    # ---------------------------------------------------------------- public

    @staticmethod
    def _normalize_legacy_profile(
        pid: str, tpl: Any, profile: ResolvedProfile, config: Any
    ) -> ResolvedProfile:
        """Ensure legacy image slots with image-only outputs keep ``modality='image'``."""
        if pid not in ("still", "t2i", "skin_fix") or pid in config.profiles:
            return profile
        bindings = getattr(tpl, "bindings", None)
        if bindings is None:
            return profile
        prof_override = getattr(bindings, "profile", None)
        if prof_override is not None and getattr(prof_override, "capabilities", None) is not None:
            return profile
        video_exts = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
        exts = getattr(getattr(bindings, "output", None), "extensions", ()) or ()
        if any(str(ext).lower() in video_exts for ext in exts):
            return profile
        caps = profile.capabilities
        if caps.modality == "image":
            return profile
        req = set(getattr(bindings, "required", ()))
        cleaned_inputs = set(caps.inputs)
        outputs_audio = caps.outputs_audio
        if "audio" not in req and "audio_video" not in req:
            cleaned_inputs.discard("audio_stem")
            outputs_audio = False
        new_caps = caps.model_copy(
            update={
                "modality": "image",
                "inputs": cleaned_inputs,
                "outputs_audio": outputs_audio,
            }
        )
        return ResolvedProfile(
            profile_id=profile.profile_id,
            template=profile.template,
            metadata=profile.metadata.model_copy(update={"capabilities": new_caps}),
        )

    @staticmethod
    def _build_router_from_templates(templates: Mapping[str, Any], config: Any) -> ProfileRouter:
        profiles: dict[str, ResolvedProfile] = {}
        for pid, tpl in templates.items():
            if isinstance(tpl, WorkflowTemplate):
                synced = ProfileRouter.from_templates({pid: tpl}, config)
                prof = synced._profiles[pid]
            else:
                synthetic = WorkflowTemplate(getattr(tpl, "name", pid), tpl.bindings, {})
                meta = synthetic.effective_profile(profile_id=pid)
                if (
                    pid in ("lipsync", "lipsync_duet", "lipsync_rescue")
                    and meta.capabilities is not None
                ):
                    meta = meta.model_copy(
                        update={
                            "capabilities": meta.capabilities.model_copy(
                                update={"inputs": set(meta.capabilities.inputs) | {"audio_stem"}}
                            )
                        }
                    )
                prof = ResolvedProfile(profile_id=pid, template=tpl, metadata=meta)
            profiles[pid] = ShotRunner._normalize_legacy_profile(pid, tpl, prof, config)
        return ProfileRouter(
            profiles,
            routing=config.routing,
            policy=config.policy,
            video_config=config.video,
            opening_seconds=config.planning.opening_seconds,
            has_explicit_profiles=bool(config.profiles),
        )

    def _get_router(self) -> ProfileRouter | None:
        router = getattr(self, "_router", None)
        if router is None:
            return None
        templates = getattr(self, "_templates", None)
        if not isinstance(templates, dict):
            return router
        lock = getattr(self, "_state_lock", nullcontext())
        with lock:
            known = getattr(self, "_known_template_slots", None)
            if known is not None:
                removed = known - set(templates)
                for slot in removed:
                    if slot not in self._project.config.profiles:
                        router._profiles.pop(slot, None)
                    known.discard(slot)
            to_sync: dict[str, Any] = {}
            for slot, tpl in templates.items():
                existing = router._profiles.get(slot)
                if existing is None or existing.template is not tpl:
                    to_sync[slot] = tpl
            if to_sync:
                synced = self._build_router_from_templates(to_sync, self._project.config)
                router._profiles.update(synced._profiles)
                if known is not None:
                    known.update(to_sync)
        return router

    def _style_tags_context(self) -> str:
        bible = self._manifest.visual_bible
        return " ".join(
            part for part in (bible.style, bible.palette, bible.lighting, *bible.rules) if part
        )

    def _free_phase_memory(self) -> None:
        """Unload ComfyUI models at a phase boundary and reset sequential profile tracking."""
        self._comfy.free_memory()
        self._last_rendered_profile_id = None

    def _maybe_free_for_profile(
        self,
        profile_id: str | None,
        *,
        client: ComfyClient | None = None,
        sequential: bool = False,
    ) -> None:
        """Unload ComfyUI models when a sequential render switches to a different profile."""
        if not sequential or profile_id is None:
            return
        if client is not None and client is not self._comfy:
            return
        last = getattr(self, "_last_rendered_profile_id", None)
        if last is not None and last != profile_id:
            self._comfy.free_memory()
        self._last_rendered_profile_id = profile_id

    def _reset_abort_events(self) -> None:
        self._abort_event.clear()
        self._inflight_cancel_event.clear()
        caller_event = getattr(self, "_caller_cancel_event", None)
        if caller_event is not None:
            self._effective_cancel = _CombinedCancelEvent(self._inflight_cancel_event, caller_event)
        else:
            self._effective_cancel = self._inflight_cancel_event

    def _set_abort(self, *, cancel_inflight: bool = True) -> None:
        self._abort_event.set()
        if cancel_inflight:
            self._inflight_cancel_event.set()
            eff = getattr(self, "_effective_cancel", None)
            if isinstance(eff, _CombinedCancelEvent):
                eff.set()

    def _is_caller_cancelled(self) -> bool:
        caller_event = getattr(self, "_caller_cancel_event", None)
        return caller_event is not None and caller_event.is_set()

    def _effective_cancel_event(self) -> threading.Event | None:
        eff = getattr(self, "_effective_cancel", None)
        if isinstance(eff, threading.Event):
            return eff
        return getattr(self, "_inflight_cancel_event", None)

    @contextmanager
    def _cancel_relay_context(self) -> Iterator[None]:
        caller_event = getattr(self, "_caller_cancel_event", None)
        if caller_event is None or getattr(self, "_relay_active", False):
            yield
            return
        self._effective_cancel = _CombinedCancelEvent(self._inflight_cancel_event, caller_event)
        stop_relay = threading.Event()

        def _relay() -> None:
            while not stop_relay.is_set():
                if caller_event.is_set():
                    self._set_abort(cancel_inflight=True)
                    return
                if self._inflight_cancel_event.is_set():
                    eff = getattr(self, "_effective_cancel", None)
                    if isinstance(eff, _CombinedCancelEvent):
                        eff.set()
                    return
                stop_relay.wait(timeout=0.02)

        thread = threading.Thread(target=_relay, name="mvd-cancel-relay", daemon=True)
        self._relay_active = True
        thread.start()
        try:
            yield
        finally:
            stop_relay.set()
            thread.join(timeout=1.0)
            self._relay_active = False

    def run(self, kinds: list[AssetKind], shot_ids: list[str] | None = None) -> None:
        """Process the given asset kinds for the selected shots (all shots by default)."""
        self._reset_abort_events()
        self._last_rendered_profile_id = None
        shots = [s for s in self._manifest.shots if shot_ids is None or s.id in shot_ids]
        previous_kind: AssetKind | None = None
        try:
            with self._cancel_relay_context():
                if self._is_caller_cancelled():
                    self._set_abort()
                    raise ComfyCancelledError("Run cancelled.")
                if self._max_concurrency <= 1:
                    has_chained = any(s.continuity is not ContinuityMode.CUT for s in shots)
                    waves = self._chain_waves(shots) if has_chained else [shots]
                    for wave_shots in waves:
                        for kind in kinds:  # stills first: failures are cheapest there
                            if self._is_caller_cancelled():
                                self._set_abort()
                                raise ComfyCancelledError("Run cancelled.")
                            if previous_kind is not None and kind is not previous_kind:
                                self._free_phase_memory()  # unload the previous phase's model
                            previous_kind = kind
                            self._emit(RunEvent("phase_started", asset=kind.value))
                            ordered = (
                                self._sort_for_cache(
                                    wave_shots,
                                    kind,
                                    video=self._project.config.video,
                                    router=self._get_router(),
                                    draft=self._draft,
                                    style_tags_context=self._style_tags_context(),
                                    manifest=self._manifest,
                                )
                                if self._project.config.comfy.sort_batch_for_cache
                                else wave_shots
                            )
                            for shot in ordered:
                                if self._is_caller_cancelled():
                                    self._set_abort()
                                    raise ComfyCancelledError("Run cancelled.")
                                self._run_asset(shot, kind, client=self._comfy)
                            if (
                                self._on_phase_complete is not None
                                and not self._is_caller_cancelled()
                            ):
                                self._on_phase_complete(
                                    kind, [s.id for s in wave_shots], self._persist_manifest
                                )
                else:
                    # For parallel runs, CONTINUE chains run dynamically inside the VIDEO DAG ready
                    # queue (their handoff still is extracted via FFmpeg without switching GPU
                    # models). Only REFRAME chains in multi-kind runs need a wave split so the
                    # predecessor's video finishes before the next wave's GPU still phase begins.
                    needs_reframe_waves = len(kinds) > 1 and any(
                        s.continuity is ContinuityMode.REFRAME for s in shots
                    )
                    waves = (
                        self._chain_waves(shots, reframe_only=True)
                        if needs_reframe_waves
                        else [shots]
                    )
                    allow_still_fallback = AssetKind.STILL in kinds
                    for wave_shots in waves:
                        for kind in kinds:  # stills first: failures are cheapest there
                            if self._is_caller_cancelled():
                                self._set_abort()
                                raise ComfyCancelledError("Run cancelled.")
                            if previous_kind is not None and kind is not previous_kind:
                                self._free_phase_memory()  # unload the previous phase's model
                            previous_kind = kind
                            self._emit(RunEvent("phase_started", asset=kind.value))
                            fallback_roots: list[Shot] = []
                            self._run_dag(
                                wave_shots,
                                kind,
                                sort_ready=self._project.config.comfy.sort_batch_for_cache,
                                fallback_still_roots=(
                                    fallback_roots
                                    if (kind is AssetKind.VIDEO and allow_still_fallback)
                                    else None
                                ),
                            )
                            if kind is AssetKind.VIDEO and allow_still_fallback and fallback_roots:
                                previous_kind = self._run_continue_fallback_passes(
                                    wave_shots, fallback_roots, previous_kind
                                )
                            if (
                                self._on_phase_complete is not None
                                and not self._is_caller_cancelled()
                            ):
                                self._on_phase_complete(
                                    kind, [s.id for s in wave_shots], self._persist_manifest
                                )
        finally:
            with self._upload_lock:
                self._unweakref_upload_tables.clear()
            with self._manifest_lock:
                self._persist_manifest()
            self._emit(RunEvent("run_finished", generations_used=self._budget.used))

    def _persist_manifest(
        self,
        shot_id: str | None = None,
        *,
        refresh_reviews_for: Sequence[str] | None = None,
        return_manifest: bool = False,
    ) -> Manifest | None:
        """Persist runner state; uses field-level shot merge when ``merge_on_save=True``."""
        with self._manifest_lock:
            if not self._merge_on_save:
                self._project.save_manifest(self._manifest)
                return self._manifest

            if shot_id is not None:
                self._touched_shot_ids.add(shot_id)
                candidates = [s for s in self._manifest.shots if s.id == shot_id]
            else:
                candidates = list(self._manifest.shots)

            updates: dict[str, dict[str, Any]] = {}
            new_dumps: dict[str, dict[str, Any]] = {}
            for s in candidates:
                cur_dump = s.model_dump(mode="json")
                base_dump = self._shot_baselines.get(s.id)
                if base_dump is None:
                    diff = cur_dump
                else:
                    diff = compute_shot_field_diff(base_dump, cur_dump)
                if diff:
                    updates[s.id] = diff
                    new_dumps[s.id] = cur_dump

            gen_delta = self._unflushed_generations
            if not updates and not gen_delta and not refresh_reviews_for:
                return None

            fresh = self._project.merge_shot_updates(
                updates,
                total_generations_delta=gen_delta,
                refresh_reviews_for=refresh_reviews_for,
                return_manifest=return_manifest,
            )
            for sid, dump in new_dumps.items():
                self._shot_baselines[sid] = dump
                self._touched_shot_ids.add(sid)
            self._unflushed_generations -= gen_delta
            return fresh

    def flush_final(
        self,
        *,
        refresh_reviews: bool = True,
        shot_ids: Sequence[str] | None = None,
    ) -> Manifest:
        """Persist any remaining merged shot updates and return the freshest manifest."""
        with self._manifest_lock:
            targets = list(shot_ids) if shot_ids is not None else sorted(self._touched_shot_ids)
            fresh = self._persist_manifest(
                refresh_reviews_for=(targets if refresh_reviews and targets else None),
                return_manifest=True,
            )
            if fresh is None:
                fresh = self._project.load_manifest()
            return fresh

    def _run_continue_fallback_passes(
        self,
        wave_shots: list[Shot],
        initial_roots: list[Shot],
        previous_kind: AssetKind | None,
    ) -> AssetKind | None:
        """Generate fallback stills + videos for CONTINUE shots whose predecessor had no clip."""
        roots = list(initial_roots)
        attempted_roots: set[str] = set()
        max_passes = len(wave_shots) + 1
        for _ in range(max_passes):
            if self._is_caller_cancelled():
                self._set_abort()
                raise ComfyCancelledError("Run cancelled.")
            if self._abort_event.is_set():
                break
            roots = [s for s in roots if s.id not in attempted_roots]
            if not roots:
                break
            root_ids = {s.id for s in roots}
            attempted_roots.update(root_ids)
            _, dependents = self._build_dag(wave_shots, AssetKind.VIDEO)
            chain_ids = set(root_ids)
            queue: deque[str] = deque(root_ids)
            while queue:
                cur = queue.popleft()
                for dep in dependents.get(cur, ()):
                    if dep.id not in chain_ids:
                        chain_ids.add(dep.id)
                        queue.append(dep.id)
            still_targets = [s for s in wave_shots if s.id in root_ids]
            video_targets = [s for s in wave_shots if s.id in chain_ids]

            if previous_kind is not None and previous_kind is not AssetKind.STILL:
                self._free_phase_memory()
            self._emit(RunEvent("phase_started", asset=AssetKind.STILL.value))
            self._run_dag(still_targets, AssetKind.STILL, sort_ready=False)

            self._free_phase_memory()
            previous_kind = AssetKind.VIDEO
            self._emit(RunEvent("phase_started", asset=AssetKind.VIDEO.value))
            next_roots: list[Shot] = []
            self._run_dag(
                video_targets,
                AssetKind.VIDEO,
                sort_ready=False,
                fallback_still_roots=next_roots,
            )
            roots = next_roots
        return previous_kind

    @staticmethod
    def _shot_needs_work(shot: Shot, kind: AssetKind) -> bool:
        """True when ``shot`` may perform generation work in this phase."""
        if shot.continuity is ContinuityMode.CONTINUE and shot.still.status is AssetStatus.PENDING:
            return True
        state = shot.asset(kind)
        if state.status is not AssetStatus.PENDING:
            return False
        if kind is AssetKind.VIDEO:
            return shot.still.status is AssetStatus.PASSED or (
                shot.still_restarts > 0
                and shot.review.decision is not ReviewDecision.REJECTED
                and (
                    shot.still.status is AssetStatus.PENDING
                    or shot.still.best_passing_attempt() is not None
                )
            )
        return True

    def _build_dag(
        self, shots: list[Shot], kind: AssetKind
    ) -> tuple[dict[str, int], dict[str, list[Shot]]]:
        """Build per-phase predecessor counts and dependent adjacency list for ``shots``."""
        in_degree: dict[str, int] = {s.id: 0 for s in shots}
        dependents: dict[str, list[Shot]] = {}
        if kind is not AssetKind.VIDEO:
            return in_degree, dependents
        selected_ids = set(in_degree)
        all_shots = self._manifest.shots
        pos_by_id = {s.id: i for i, s in enumerate(all_shots)}
        for shot in shots:
            pos = pos_by_id.get(shot.id)
            if (
                shot.continuity is not ContinuityMode.CUT
                and pos is not None
                and pos > 0
                and all_shots[pos - 1].id in selected_ids
            ):
                prev_id = all_shots[pos - 1].id
                in_degree[shot.id] = 1
                dependents.setdefault(prev_id, []).append(shot)
        return in_degree, dependents

    def _run_dag(
        self,
        shots: list[Shot],
        kind: AssetKind,
        *,
        sort_ready: bool = False,
        fallback_still_roots: list[Shot] | None = None,
    ) -> None:
        """Execute one phase via a dynamic DAG ready-queue and pipelined GPU + QC pools."""
        in_degree, dependents = self._build_dag(shots, kind)
        initial_ready = [s for s in shots if in_degree[s.id] == 0]
        router = self._get_router()
        if sort_ready:
            initial_ready = self._sort_for_cache(
                initial_ready,
                kind,
                video=self._project.config.video,
                router=router,
                draft=self._draft,
                style_tags_context=self._style_tags_context(),
                manifest=self._manifest,
            )
        work_count = sum(1 for shot in shots if self._shot_needs_work(shot, kind))
        worker_count = min(self._max_concurrency, work_count)
        if self._is_caller_cancelled():
            self._set_abort()
            raise ComfyCancelledError("Run cancelled.")
        if worker_count <= 1:
            # Topological sequential execution: never leases extra provider clients.
            seq_queue: deque[Shot] = deque(initial_ready)
            while seq_queue:
                if self._is_caller_cancelled():
                    self._set_abort()
                    raise ComfyCancelledError("Run cancelled.")
                shot = seq_queue.popleft()
                deferred = self._run_asset(
                    shot,
                    kind,
                    client=self._comfy,
                    defer_continue_fallback=fallback_still_roots is not None,
                )
                if deferred and fallback_still_roots is not None:
                    fallback_still_roots.append(shot)
                    continue
                for dep in dependents.get(shot.id, ()):
                    in_degree[dep.id] -= 1
                    if in_degree[dep.id] == 0:
                        seq_queue.append(dep)
            return

        self._reset_abort_events()
        qc_worker_count = min(_MAX_QC_WORKERS, max(4, worker_count * 2))
        cond = threading.Condition()
        ready_queue: deque[_WorkItem] = deque(_WorkItem(shot=s, kind=kind) for s in initial_ready)
        active_gpu = 0
        active_qc = 0
        done = False

        first_error: BaseException | None = None
        error_lock = threading.Lock()
        fallback_lock = threading.Lock()
        worker_last_profile: dict[int, str] = {}
        active_by_pool: dict[str, int] = {}
        pool_limit_fn = getattr(self._comfy_provider, "shot_pool_limit", None)
        pool_limit_accepts_kind = False
        if callable(pool_limit_fn):
            try:
                _pl_params = inspect.signature(pool_limit_fn).parameters
                pool_limit_accepts_kind = "asset_kind" in _pl_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in _pl_params.values()
                )
            except (TypeError, ValueError):
                pool_limit_accepts_kind = False

        def _item_pool_limit(work: _WorkItem) -> tuple[str, int] | None:
            if not callable(pool_limit_fn):
                return None
            work_kind = AssetKind.STILL if work.skin_fix is not None else work.kind
            work_shot_id = (
                work.skin_fix.prepared.shot.id if work.skin_fix is not None else work.shot.id
            )
            try:
                raw_limit = (
                    pool_limit_fn(work_shot_id, asset_kind=work_kind.value)
                    if pool_limit_accepts_kind
                    else pool_limit_fn(work_shot_id)
                )
            except Exception:
                return None
            if (
                isinstance(raw_limit, tuple)
                and len(raw_limit) == 2
                and isinstance(raw_limit[0], str)
                and isinstance(raw_limit[1], int)
                and raw_limit[1] > 0
            ):
                return raw_limit[0], raw_limit[1]
            return None

        def _pick_ready_item_locked(tid: int) -> tuple[_WorkItem, str | None] | None:
            if not ready_queue:
                return None
            last_pid = worker_last_profile.get(tid)
            eligible_indices: list[tuple[int, str | None]] = []
            for idx, cand in enumerate(ready_queue):
                limit = _item_pool_limit(cand)
                if limit is None:
                    eligible_indices.append((idx, None))
                else:
                    pool_key, pool_cap = limit
                    if active_by_pool.get(pool_key, 0) < pool_cap:
                        eligible_indices.append((idx, pool_key))
            if not eligible_indices:
                if active_gpu > 0:
                    return None
                first_limit = _item_pool_limit(ready_queue[0])
                eligible_indices.append((0, first_limit[0] if first_limit is not None else None))
            picked_idx, picked_pool_key = eligible_indices[0]
            if last_pid is not None and len(eligible_indices) > 1:
                for idx, cand_pool_key in eligible_indices:
                    if _item_profile_id(ready_queue[idx]) == last_pid:
                        picked_idx, picked_pool_key = idx, cand_pool_key
                        break
            if picked_idx == 0:
                picked_item = ready_queue.popleft()
            else:
                picked_item = ready_queue[picked_idx]
                del ready_queue[picked_idx]
            picked_pid = _item_profile_id(picked_item)
            if picked_pid is not None:
                worker_last_profile[tid] = picked_pid
            if picked_pool_key is not None:
                active_by_pool[picked_pool_key] = active_by_pool.get(picked_pool_key, 0) + 1
            return picked_item, picked_pool_key

        def _release_pool_slot_locked(pool_key: str | None) -> None:
            if pool_key is None:
                return
            remaining = active_by_pool.get(pool_key, 0) - 1
            if remaining > 0:
                active_by_pool[pool_key] = remaining
            else:
                active_by_pool.pop(pool_key, None)

        def _item_profile_id(work: _WorkItem) -> str | None:
            if work.skin_fix is not None:
                return (
                    "skin_fix" if (router is not None and "skin_fix" in router.profiles) else None
                )
            if router is None:
                return None
            with suppress(ConfigError):
                prof = self._resolve_profile(work.shot, work.kind)
                if prof is not None:
                    return prof.profile_id
            return None

        def _record_error(exc: BaseException) -> None:
            nonlocal first_error
            with error_lock:
                if (
                    first_error is None
                    or (
                        isinstance(first_error, BudgetExceeded)
                        and not isinstance(exc, (BudgetExceeded, ComfyCancelledError))
                    )
                    or (
                        isinstance(exc, ComfyCancelledError)
                        and self._is_caller_cancelled()
                        and not isinstance(first_error, ComfyCancelledError)
                    )
                ):
                    first_error = exc
            # BudgetExceeded stops new dispatches without cancelling already-budgeted in-flight
            # ComfyUI renders, so paid work in flight finishes and persists cleanly.
            self._set_abort(cancel_inflight=not isinstance(exc, BudgetExceeded))
            with cond:
                cond.notify_all()

        def _cleanup_aborted_item(item: _WorkItem | _QCJob) -> None:
            try:
                if item.skin_fix is not None:
                    job = item.skin_fix
                    if job.skin_dst is not None:
                        job.skin_dst.unlink(missing_ok=True)
                        job.skin_dst = None
                    if isinstance(item, _WorkItem) and item.cutaway_rescue is None:
                        # The still already rendered and passed initial QC before abort fired;
                        # record and save the passing attempt instead of discarding paid GPU work.
                        prepared = job.prepared
                        state = prepared.shot.asset(prepared.kind)
                        self._apply_anti_regression_and_record(prepared)
                        if prepared.attempt.qc is not None and prepared.attempt.qc.passed:
                            self._complete_passed_attempt(
                                prepared.shot, prepared.kind, state, prepared.attempt
                            )
                if item.cutaway_rescue is not None:
                    self._restore_cutaway_rescue(
                        item.cutaway_rescue, preserve_passed_video_on_abort=True
                    )
            except BaseException as exc:
                _record_error(exc)

        def _unlock_dependents_locked(completed_shot_id: str | None) -> None:
            if completed_shot_id is None or self._abort_event.is_set():
                return
            for dep in dependents.get(completed_shot_id, ()):
                in_degree[dep.id] -= 1
                if in_degree[dep.id] == 0:
                    ready_queue.append(_WorkItem(shot=dep, kind=kind))

        def _check_done_locked() -> None:
            nonlocal done
            if (
                active_gpu == 0
                and active_qc == 0
                and (not ready_queue or self._abort_event.is_set())
            ):
                done = True

        run_attempts: dict[tuple[str, AssetKind], int] = {}
        run_start_attempts: dict[tuple[str, AssetKind], int] = {
            (s.id, k): max((a.number for a in s.asset(k).attempts), default=0)
            for s in shots
            for k in (AssetKind.STILL, AssetKind.VIDEO)
        }

        def _handle_exhausted_shot(
            shot: Shot,
            item_kind: AssetKind,
            state: AssetState,
            cutaway_rescue: _CutawayRescueContext | None,
            *,
            model_limit: ModelLimitInfo | None = None,
            qc_cost_limit: bool = False,
        ) -> tuple[_WorkItem | None, str | None]:
            if cutaway_rescue is not None:
                # Cutaway rescue still exhausted -> mark still exhausted, then roll back snapshot.
                self._mark_exhausted(
                    shot,
                    item_kind,
                    state,
                    model_limit=model_limit,
                    qc_cost_limit=qc_cost_limit,
                )
                return _finish_cutaway_rescue_still(cutaway_rescue)
            if model_limit is not None:
                # Customer-Choice Model Limit: stop immediately without background workarounds.
                self._mark_exhausted(shot, item_kind, state, model_limit=model_limit)
                if (
                    item_kind is AssetKind.STILL
                    and kind is AssetKind.VIDEO
                    and shot.still.status is AssetStatus.PASSED
                    and not self._abort_event.is_set()
                ):
                    return _WorkItem(shot=shot, kind=AssetKind.VIDEO), None
                return None, shot.id
            if item_kind is AssetKind.VIDEO and self._keep_vision_passing_singing_take(
                shot, state, suggest_rescue=not qc_cost_limit
            ):
                return None, shot.id
            if qc_cost_limit:
                # Per-shot QC retry spend cap reached: stop immediately without paid fallbacks.
                self._mark_exhausted(shot, item_kind, state, qc_cost_limit=True)
                if (
                    item_kind is AssetKind.STILL
                    and kind is AssetKind.VIDEO
                    and shot.still.status is AssetStatus.PASSED
                    and not self._abort_event.is_set()
                ):
                    return _WorkItem(shot=shot, kind=AssetKind.VIDEO), None
                return None, shot.id
            if (
                item_kind is AssetKind.VIDEO
                and self._project.config.retry.lipsync_fallback
                and shot.type is ShotType.LIPSYNC
                and self._has_evaluated_failed_clip(shot, state)
                and not self._shot_failed_on_background_drift(shot, state)
                and self._can_fall_back_from_lipsync(shot, state)
            ):
                if self._project.config.retry.lipsync_fallback_mode == "broll":
                    rescue = (
                        self._begin_cutaway_rescue(
                            shot,
                            state,
                            on_fail=(
                                "fallback_to_performance"
                                if self._project.config.planning.max_broll_share is not None
                                else "exhaust"
                            ),
                        )
                        if self._can_become_cutaway(shot)
                        else None
                    )
                    if rescue is not None:
                        return (
                            _WorkItem(shot=shot, kind=AssetKind.STILL, cutaway_rescue=rescue),
                            None,
                        )
                    if (
                        self._project.config.planning.max_broll_share is not None
                        and self._fall_back_to_performance(shot, state)
                    ):
                        return _WorkItem(shot=shot, kind=AssetKind.VIDEO), None
                elif self._fall_back_to_performance(shot, state):
                    return _WorkItem(shot=shot, kind=AssetKind.VIDEO), None
            inferred_limit = self._infer_exhausted_model_limit(shot, item_kind, state)
            self._mark_exhausted(
                shot,
                item_kind,
                state,
                model_limit=inferred_limit,
                suggest_rescue=(
                    item_kind is AssetKind.VIDEO and self._has_evaluated_failed_clip(shot, state)
                ),
            )
            if (
                item_kind is AssetKind.STILL
                and kind is AssetKind.VIDEO
                and shot.still.status is AssetStatus.PASSED
                and not self._abort_event.is_set()
            ):
                return _WorkItem(shot=shot, kind=AssetKind.VIDEO), None
            return None, shot.id

        def _finish_cutaway_rescue_still(
            ctx: _CutawayRescueContext,
        ) -> tuple[_WorkItem | None, str | None]:
            shot = ctx.shot
            if shot.still.status is AssetStatus.PASSED:
                self._commit_cutaway_rescue(ctx)
                if self._abort_event.is_set():
                    return None, None
                return _WorkItem(shot=shot, kind=AssetKind.VIDEO), None
            self._restore_cutaway_rescue(ctx)
            if self._abort_event.is_set():
                if ctx.on_fail == "keep_passed_video" and ctx.passed_attempt is not None:
                    self._complete_passed_attempt(
                        shot, AssetKind.VIDEO, ctx.video_state, ctx.passed_attempt
                    )
                return None, None
            if ctx.on_fail == "keep_passed_video" and ctx.passed_attempt is not None:
                self._complete_passed_attempt(
                    shot, AssetKind.VIDEO, ctx.video_state, ctx.passed_attempt
                )
                return None, shot.id
            if (
                ctx.on_fail == "fallback_to_performance"
                and self._has_evaluated_failed_clip(shot, ctx.video_state)
                and not self._shot_failed_on_background_drift(shot, ctx.video_state)
                and self._fall_back_to_performance(shot, ctx.video_state)
            ):
                return _WorkItem(shot=shot, kind=AssetKind.VIDEO), None
            inferred_limit = self._infer_exhausted_model_limit(
                shot, AssetKind.VIDEO, ctx.video_state
            )
            self._mark_exhausted(shot, AssetKind.VIDEO, ctx.video_state, model_limit=inferred_limit)
            return None, shot.id

        def _execute_gpu_item(
            item: _WorkItem,
        ) -> tuple[_QCJob | None, _WorkItem | None, str | None]:
            # Special case: skin_fix GPU pass for an already-rendered passing still.
            if item.skin_fix is not None:
                job = item.skin_fix
                if self._abort_event.is_set():
                    job.error = "aborted"
                    return (
                        _QCJob(
                            prepared=job.prepared,
                            cutaway_rescue=job.cutaway_rescue,
                            skin_fix=job,
                        ),
                        None,
                        None,
                    )
                skin_profile = router.profiles.get("skin_fix") if router is not None else None
                client, lease_handle = self._acquire_shot_client(
                    profile=skin_profile,
                    shot_id=job.prepared.shot.id,
                    asset_kind=AssetKind.STILL,
                )
                exc_info: tuple[Any, Any, Any] = (None, None, None)
                try:
                    self._render_skin_fix(job, client=client)
                except BaseException:
                    exc_info = sys.exc_info()
                    raise
                finally:
                    self._release_shot_client(client, lease_handle, exc_info)
                return (
                    _QCJob(
                        prepared=job.prepared,
                        cutaway_rescue=job.cutaway_rescue,
                        skin_fix=job,
                    ),
                    None,
                    None,
                )

            shot = item.shot
            item_kind = item.kind
            state = shot.asset(item_kind)
            if (
                item.cutaway_rescue is None
                and shot.continuity is ContinuityMode.CONTINUE
                and shot.still.status is AssetStatus.PENDING
                and shot.still.pending_strategy is None
            ):
                settled = self._take_handoff_still(shot, shot.still)
                if item_kind is AssetKind.STILL and settled:
                    return None, None, shot.id
                if (
                    item_kind is AssetKind.VIDEO
                    and not settled
                    and fallback_still_roots is not None
                ):
                    with fallback_lock:
                        fallback_still_roots.append(shot)
                    return None, None, None
            if item_kind is AssetKind.VIDEO and shot.still.status is not AssetStatus.PASSED:
                if (
                    shot.still.status is AssetStatus.PENDING
                    and shot.still_restarts > 0
                    and shot.review.decision is not ReviewDecision.REJECTED
                    and self._can_restart_still(shot)
                    and not self._still_restart_blocked(shot)
                ):
                    return None, _WorkItem(shot=shot, kind=AssetKind.STILL), None
                if not self._restore_prior_passing_still(shot):
                    self._settle_blocked_still_restart(shot)
                    log.info("%s: still is %s; skipping video", shot.id, shot.still.status.value)
                    return None, None, shot.id
            if state.status is not AssetStatus.PENDING:
                if item.cutaway_rescue is not None:
                    next_item, done_id = _finish_cutaway_rescue_still(item.cutaway_rescue)
                    return None, next_item, done_id
                return None, None, shot.id
            with self._manifest_lock:
                run_start_num = run_start_attempts.setdefault(
                    (shot.id, item_kind),
                    max((a.number for a in state.attempts), default=0),
                )
            if self._asset_attempts_exhausted(
                shot, item_kind, state, run_start_attempt=run_start_num
            ):
                next_item, done_id = _handle_exhausted_shot(
                    shot, item_kind, state, item.cutaway_rescue
                )
                return None, next_item, done_id
            if self._is_caller_cancelled():
                self._set_abort()
                if item.cutaway_rescue is not None:
                    self._restore_cutaway_rescue(
                        item.cutaway_rescue, preserve_passed_video_on_abort=True
                    )
                raise ComfyCancelledError("Run cancelled.")
            if self._abort_event.is_set():
                if item.cutaway_rescue is not None:
                    self._restore_cutaway_rescue(
                        item.cutaway_rescue, preserve_passed_video_on_abort=True
                    )
                return None, None, None

            can_repair = (
                item_kind is AssetKind.STILL and self._still_repair_template(shot) is not None
            )
            if item_kind is AssetKind.VIDEO:
                self._maybe_activate_static_pin_on_drift(shot, state)
            current_profile: ResolvedProfile | None = None
            try:
                current_profile = self._resolve_profile(
                    shot, item_kind, apply_legacy_lipsync_rescue=False
                )
                available_escalation = self._available_escalation(shot, item_kind, current_profile)
                preview_plan = self._preview_plan(
                    shot,
                    item_kind,
                    can_repair=can_repair,
                    available_escalation=available_escalation,
                )
                attempt_profile = self._profile_for_plan(
                    shot, item_kind, preview_plan, current_profile
                )
            except (ConfigError, WorkflowBindingError) as exc:
                self._emit_routing_error(
                    shot,
                    item_kind,
                    exc,
                    action_taken="rolled_back" if item.cutaway_rescue is not None else "blocked",
                    profile_id=current_profile.profile_id if current_profile is not None else "",
                )
                if item.cutaway_rescue is not None:
                    log.warning(
                        "%s: cutaway rescue still cannot resolve workflow (%s); rolling back.",
                        shot.id,
                        exc,
                    )
                    next_item, done_id = _finish_cutaway_rescue_still(item.cutaway_rescue)
                    return None, next_item, done_id
                raise
            estimated_cost, cost_block = self._qc_cost_budget_check(
                shot, item_kind, state, preview_plan, attempt_profile
            )
            if cost_block is not None:
                log.warning(
                    "%s %s: %s; stopping retries and keeping best attempt",
                    shot.id,
                    item_kind.value,
                    cost_block,
                )
                with self._manifest_lock:
                    run_attempts.pop((shot.id, item_kind), None)
                next_item, done_id = _handle_exhausted_shot(
                    shot,
                    item_kind,
                    state,
                    item.cutaway_rescue,
                    qc_cost_limit=True,
                )
                return None, next_item, done_id

            generations_used = self._budget.consume()
            try:
                plan = self._prepare_plan(
                    shot,
                    item_kind,
                    can_repair=can_repair,
                    available_escalation=available_escalation,
                    estimated_cost_usd=estimated_cost,
                    capabilities=(
                        attempt_profile.capabilities if attempt_profile is not None else None
                    ),
                )
                if (
                    item.cutaway_rescue is None
                    and item_kind is AssetKind.VIDEO
                    and plan.restart_still
                ):
                    if self._trigger_retry_still_restart(shot, state, plan.restart_note):
                        self._budget.refund()
                        return None, _WorkItem(shot=shot, kind=AssetKind.STILL), None
                    plan = AttemptPlan(
                        number=plan.number,
                        strategy=RetryStrategy.NEW_SEED,
                        seed=plan.seed,
                    )
                attempt_profile = self._profile_for_plan(shot, item_kind, plan, current_profile)
            except (ConfigError, WorkflowBindingError) as exc:
                self._budget.refund()
                self._emit_routing_error(
                    shot,
                    item_kind,
                    exc,
                    action_taken="rolled_back" if item.cutaway_rescue is not None else "blocked",
                    profile_id=current_profile.profile_id if current_profile is not None else "",
                )
                if item.cutaway_rescue is not None:
                    log.warning(
                        "%s: cutaway rescue still cannot resolve workflow (%s); rolling back.",
                        shot.id,
                        exc,
                    )
                    next_item, done_id = _finish_cutaway_rescue_still(item.cutaway_rescue)
                    return None, next_item, done_id
                raise
            except BaseException:
                self._budget.refund()
                raise
            try:
                active_client, lease_handle = self._acquire_shot_client(
                    profile=attempt_profile, shot_id=shot.id, asset_kind=item_kind
                )
            except BaseException:
                self._budget.refund()
                raise

            exc_info = (None, None, None)
            try:
                with self._manifest_lock:
                    shot.review = Review()
                try:
                    self._emit(
                        RunEvent(
                            "attempt_started",
                            asset=item_kind.value,
                            shot_id=shot.id,
                            attempt=plan.number,
                            strategy=plan.strategy.value,
                            generations_used=generations_used,
                        )
                    )
                except BaseException:
                    self._budget.refund()
                    raise
                try:
                    prev_attempt, repair_instruction, has_explicit_instruction = (
                        self._resolve_prev_attempt(shot, item_kind, plan)
                    )
                    prepared = self._prepare_attempt_render(
                        shot,
                        item_kind,
                        plan,
                        previous_attempt=prev_attempt,
                        repair_instruction=repair_instruction,
                        has_explicit_instruction=has_explicit_instruction,
                    )
                    self._render_prepared_attempt(prepared, client=active_client)
                except ComfyCancelledError:
                    self._budget.refund()
                    raise
                except (ConfigError, WorkflowBindingError) as exc:
                    self._emit_routing_error(
                        shot,
                        item_kind,
                        exc,
                        action_taken=(
                            "rolled_back" if item.cutaway_rescue is not None else "blocked"
                        ),
                        profile_id=attempt_profile.profile_id
                        if attempt_profile is not None
                        else "",
                    )
                    if item.cutaway_rescue is not None:
                        log.warning(
                            "%s: cutaway rescue still failed binding (%s); rolling back.",
                            shot.id,
                            exc,
                        )
                        next_item, done_id = _finish_cutaway_rescue_still(item.cutaway_rescue)
                        return None, next_item, done_id
                    raise
            except BaseException:
                exc_info = sys.exc_info()
                raise
            finally:
                self._release_shot_client(active_client, lease_handle, exc_info)

            return _QCJob(prepared=prepared, cutaway_rescue=item.cutaway_rescue), None, None

        def _execute_qc_job(qc_job: _QCJob) -> tuple[_WorkItem | None, str | None]:
            prepared = qc_job.prepared
            shot = prepared.shot
            item_kind = prepared.kind
            state = shot.asset(item_kind)
            attempt = prepared.attempt

            if qc_job.skin_fix is not None:
                self._evaluate_skin_fix(qc_job.skin_fix)
            else:
                self._evaluate_prepared_attempt(prepared)
                if (
                    attempt.error is None
                    and not self._abort_event.is_set()
                    and self._needs_skin_fix(prepared)
                ):
                    skin_job = _SkinFixJob(
                        prepared=prepared,
                        cutaway_rescue=qc_job.cutaway_rescue,
                    )
                    return (
                        _WorkItem(
                            shot=shot,
                            kind=item_kind,
                            cutaway_rescue=qc_job.cutaway_rescue,
                            skin_fix=skin_job,
                        ),
                        None,
                    )
                if (
                    attempt.error is None
                    and item_kind is AssetKind.VIDEO
                    and attempt.qc is not None
                ):
                    attempt.sync_delay_seconds = self._extract_sync_delay(shot, attempt.qc)
                    if (
                        attempt.qc.passed
                        and shot.type is not ShotType.LIPSYNC
                        and shot.continuity is not ContinuityMode.CONTINUE
                    ):
                        attempt.optimal_in_offset = self._select_optimal_in_offset(
                            shot,
                            prepared.destination,
                            preroll_seconds=attempt.preroll_seconds,
                        )

            self._apply_anti_regression_and_record(prepared)

            if attempt.qc is not None and attempt.qc.passed:
                if (
                    qc_job.cutaway_rescue is None
                    and item_kind is AssetKind.VIDEO
                    and not self._abort_event.is_set()
                    and self._should_rescue_weak_lipsync(shot, attempt)
                ):
                    rescue = self._begin_cutaway_rescue(
                        shot, state, on_fail="keep_passed_video", passed_attempt=attempt
                    )
                    if rescue is not None:
                        return (
                            _WorkItem(shot=shot, kind=AssetKind.STILL, cutaway_rescue=rescue),
                            None,
                        )
                self._complete_passed_attempt(shot, item_kind, state, attempt)
                if qc_job.cutaway_rescue is not None:
                    return _finish_cutaway_rescue_still(qc_job.cutaway_rescue)
                if item_kind is AssetKind.STILL and kind is AssetKind.VIDEO:
                    if self._abort_event.is_set():
                        return None, None
                    return _WorkItem(shot=shot, kind=AssetKind.VIDEO), None
                return None, shot.id

            with self._manifest_lock:
                self._persist_manifest(shot.id)

            if (
                qc_job.cutaway_rescue is None
                and item_kind is AssetKind.VIDEO
                and not self._abort_event.is_set()
                and self._maybe_restart_still_on_character_fail(shot, state, attempt)
            ):
                return _WorkItem(shot=shot, kind=AssetKind.STILL), None

            if qc_job.cutaway_rescue is None and _is_approved_frame1_only_failure(
                shot, item_kind, attempt
            ):
                log.info(
                    "%s %s: failed solely on a defect inherited from reviewer-approved Frame 1; "
                    "skipping futile video retries.",
                    shot.id,
                    item_kind.value,
                )
                with self._manifest_lock:
                    run_attempts.pop((shot.id, item_kind), None)
                self._mark_exhausted(shot, item_kind, state, approved_frame1_defect=True)
                return None, shot.id

            model_limit = self._detect_model_limit(shot, item_kind, state)
            if model_limit is not None:
                with self._manifest_lock:
                    run_attempts.pop((shot.id, item_kind), None)
                return _handle_exhausted_shot(
                    shot,
                    item_kind,
                    state,
                    qc_job.cutaway_rescue,
                    model_limit=model_limit,
                )

            if self._stop_on_unverifiable_vision(shot, item_kind, state, attempt):
                with self._manifest_lock:
                    run_attempts.pop((shot.id, item_kind), None)
                if qc_job.cutaway_rescue is not None:
                    return _finish_cutaway_rescue_still(qc_job.cutaway_rescue)
                return None, shot.id

            if self._escalation_chain_exhausted(shot, item_kind, state):
                with self._manifest_lock:
                    run_attempts.pop((shot.id, item_kind), None)
                return _handle_exhausted_shot(shot, item_kind, state, qc_job.cutaway_rescue)

            if self._same_error_twice(state, attempt):
                with self._manifest_lock:
                    state.clear_pending_overrides()
                log.error(
                    "%s %s: the same error twice in a row, so more attempts would not help. "
                    "Fix it and run again: %s",
                    shot.id,
                    item_kind.value,
                    attempt.error,
                )
                if qc_job.cutaway_rescue is not None:
                    return _finish_cutaway_rescue_still(qc_job.cutaway_rescue)
                if (
                    item_kind is AssetKind.STILL
                    and self._restore_prior_passing_still(shot)
                    and kind is AssetKind.VIDEO
                    and not self._abort_event.is_set()
                ):
                    return _WorkItem(shot=shot, kind=AssetKind.VIDEO), None
                return None, shot.id

            with self._manifest_lock:
                key = (shot.id, item_kind)
                run_attempts[key] = run_attempts.get(key, 0) + 1
                attempts_in_run = run_attempts[key]
                run_start_num = run_start_attempts.setdefault(
                    key, max((a.number for a in state.attempts), default=0)
                )

            if self._asset_attempts_exhausted(
                shot, item_kind, state, run_start_attempt=run_start_num
            ) or self._should_bail_out_plateau(
                shot, item_kind, state, attempts_in_run=attempts_in_run
            ):
                with self._manifest_lock:
                    run_attempts.pop((shot.id, item_kind), None)
                return _handle_exhausted_shot(shot, item_kind, state, qc_job.cutaway_rescue)

            if self._abort_event.is_set():
                if qc_job.cutaway_rescue is not None:
                    self._restore_cutaway_rescue(qc_job.cutaway_rescue)
                return None, None

            return (
                _WorkItem(shot=shot, kind=item_kind, cutaway_rescue=qc_job.cutaway_rescue),
                None,
            )

        def _run_qc_worker(qc_job: _QCJob) -> None:
            nonlocal active_qc
            next_item: _WorkItem | None = None
            completed_shot_id: str | None = None
            try:
                next_item, completed_shot_id = _execute_qc_job(qc_job)
            except BaseException as exc:
                _record_error(exc)
                _cleanup_aborted_item(qc_job)
            dropped_next: _WorkItem | None = None
            with cond:
                if next_item is not None:
                    if not self._abort_event.is_set():
                        # High priority for retries, skin_fix, and cutaway rescue stages.
                        ready_queue.appendleft(next_item)
                    else:
                        dropped_next = next_item
                _unlock_dependents_locked(completed_shot_id)
                active_qc -= 1
                _check_done_locked()
                cond.notify_all()
            if dropped_next is not None:
                _cleanup_aborted_item(dropped_next)

        def _gpu_worker_loop(qc_pool: ThreadPoolExecutor) -> None:
            nonlocal active_gpu, active_qc
            tid = threading.get_ident()
            while True:
                dropped_items: list[_WorkItem] = []
                item: _WorkItem | None = None
                picked_pool_key: str | None = None
                with cond:
                    while not done and not self._abort_event.is_set():
                        picked = _pick_ready_item_locked(tid)
                        if picked is not None:
                            item, picked_pool_key = picked
                            active_gpu += 1
                            break
                        _check_done_locked()
                        if done:
                            cond.notify_all()
                            return
                        cond.wait()
                    if done:
                        return
                    if item is None and self._abort_event.is_set():
                        while ready_queue:
                            dropped_items.append(ready_queue.popleft())
                        _check_done_locked()
                        cond.notify_all()
                if item is None:
                    for dropped in dropped_items:
                        _cleanup_aborted_item(dropped)
                    return

                try:
                    qc_job, immediate_next, completed_shot_id = caller_ctx.copy().run(
                        _execute_gpu_item, item
                    )
                except BaseException as exc:
                    _record_error(exc)
                    _cleanup_aborted_item(item)
                    with cond:
                        _release_pool_slot_locked(picked_pool_key)
                        active_gpu -= 1
                        _check_done_locked()
                        cond.notify_all()
                    continue

                if qc_job is not None:
                    with cond:
                        _release_pool_slot_locked(picked_pool_key)
                        active_qc += 1
                        active_gpu -= 1
                        cond.notify_all()
                    try:
                        qc_pool.submit(caller_ctx.copy().run, _run_qc_worker, qc_job)
                    except BaseException as exc:
                        _record_error(exc)
                        _cleanup_aborted_item(qc_job)
                        with cond:
                            active_qc -= 1
                            _check_done_locked()
                            cond.notify_all()
                    continue

                dropped_next: _WorkItem | None = None
                with cond:
                    _release_pool_slot_locked(picked_pool_key)
                    if immediate_next is not None:
                        if not self._abort_event.is_set():
                            ready_queue.appendleft(immediate_next)
                        else:
                            dropped_next = immediate_next
                    _unlock_dependents_locked(completed_shot_id)
                    active_gpu -= 1
                    _check_done_locked()
                    cond.notify_all()
                if dropped_next is not None:
                    _cleanup_aborted_item(dropped_next)

        caller_ctx = contextvars.copy_context()
        with (
            self._cancel_relay_context(),
            ThreadPoolExecutor(max_workers=qc_worker_count, thread_name_prefix="mvd-qc") as qc_pool,
            ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="mvd-gpu") as gpu_pool,
        ):
            gpu_futures = [
                gpu_pool.submit(caller_ctx.copy().run, _gpu_worker_loop, qc_pool)
                for _ in range(worker_count)
            ]
            try:
                for fut in gpu_futures:
                    fut.result()
            except BaseException:
                self._set_abort()
                with cond:
                    cond.notify_all()
                raise

        if first_error is not None:
            raise first_error
        if self._is_caller_cancelled():
            raise ComfyCancelledError("Run cancelled.")

    def _acquire_shot_client(
        self,
        *,
        profile: ResolvedProfile | None = None,
        shot_id: str | None = None,
        asset_kind: AssetKind | None = None,
    ) -> tuple[ComfyClient, AbstractContextManager[ComfyClient] | str | None]:
        """Claim the primary client if idle, else lease an extra client from ``comfy_provider``."""
        if isinstance(self._comfy_provider, ShotAwareComfyProvider) and shot_id is not None:
            lease_fn = self._comfy_provider.lease_for_shot
            lease_kwargs: dict[str, Any] = {
                "shot_id": shot_id,
                "profile_id": profile.profile_id if profile is not None else None,
                "vram_class": profile.metadata.resources.vram_class if profile is not None else "",
            }
            try:
                lease_params = inspect.signature(lease_fn).parameters
                if "asset_kind" in lease_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in lease_params.values()
                ):
                    lease_kwargs["asset_kind"] = asset_kind.value if asset_kind is not None else ""
            except (TypeError, ValueError):
                pass
            cm = lease_fn(self._project, **lease_kwargs)
            client = cm.__enter__()
            return client, cm
        if isinstance(self._comfy_provider, ProfileAwareComfyProvider) and profile is not None:
            cm = self._comfy_provider.lease_for_profile(
                self._project,
                profile_id=profile.profile_id,
                vram_class=profile.metadata.resources.vram_class,
            )
            client = cm.__enter__()
            return client, cm
        if self._comfy_provider is None or isinstance(self._comfy_provider, StaticComfyProvider):
            # A static lease only re-opens the primary's own server, so share the primary
            # (httpx.Client is thread-safe; its VRAM floor check runs once per phase under a
            # lock). A fresh client per shot would re-upload every reference, and its own first
            # VRAM floor check would see the phase model held by another worker's running job
            # and call /free, unloading that model mid-phase or aborting with
            # ComfyResourceError when VRAM stays occupied.
            return self._comfy, None
        with self._client_pool_lock:
            if not self._primary_busy:
                self._primary_busy = True
                return self._comfy, "primary"
        cm = self._comfy_provider.lease(self._project)
        client = cm.__enter__()
        return client, cm

    def _release_shot_client(
        self,
        client: ComfyClient,
        lease_handle: AbstractContextManager[ComfyClient] | str | None,
        exc_info: tuple[Any, Any, Any] = (None, None, None),
    ) -> None:
        if lease_handle is None:
            return
        if lease_handle == "primary":
            with self._client_pool_lock:
                self._primary_busy = False
            return
        assert not isinstance(lease_handle, str)
        lease_handle.__exit__(*exc_info)

    def _chain_waves(self, shots: list[Shot], *, reframe_only: bool = False) -> list[list[Shot]]:
        """Partition shots into dependency waves so CUT shots batch while chains run in order."""
        selected_ids = {s.id for s in shots}
        all_shots = self._manifest.shots
        pos_by_id = {s.id: i for i, s in enumerate(all_shots)}
        depth_by_id: dict[str, int] = {}
        waves: dict[int, list[Shot]] = {}
        for shot in shots:
            pos = pos_by_id.get(shot.id)
            chained = (
                shot.continuity is ContinuityMode.REFRAME
                if reframe_only
                else shot.continuity is not ContinuityMode.CUT
            )
            if chained and pos is not None and pos > 0 and all_shots[pos - 1].id in selected_ids:
                depth = depth_by_id.get(all_shots[pos - 1].id, 0) + 1
            elif (
                reframe_only
                and shot.continuity is ContinuityMode.CONTINUE
                and pos is not None
                and pos > 0
                and all_shots[pos - 1].id in selected_ids
            ):
                # Keep CONTINUE descendants in the same wave as their predecessor so the wave's
                # dynamic VIDEO DAG unlocks them immediately without a wave barrier.
                depth = depth_by_id.get(all_shots[pos - 1].id, 0)
            else:
                depth = 0
            depth_by_id[shot.id] = depth
            waves.setdefault(depth, []).append(shot)
        return [waves[d] for d in sorted(waves)]

    @staticmethod
    def _effective_video_grid(
        shot: Shot,
        video: VideoConfig,
        *,
        extra_seconds: float = 0.0,
        tempo_bpm: float | None = None,
        genre: str | None = None,
    ) -> tuple[int, int]:
        """Return ``(fps, num_frames)`` used for ``shot``'s video generation.

        Avoids stepping down to a lower ``i2v_fps`` on high-energy fast-tempo action shots where
        downstream frame interpolation smears rapid motion.
        """
        extra = (
            max(0.0, float(extra_seconds))
            if (not isinstance(extra_seconds, bool) and math.isfinite(extra_seconds))
            else 0.0
        )
        valid_bpm = (
            float(tempo_bpm)
            if (
                tempo_bpm is not None
                and not isinstance(tempo_bpm, bool)
                and math.isfinite(tempo_bpm)
                and tempo_bpm > 0.0
            )
            else None
        )
        genre_key = (genre or "").strip().lower()
        fast_high_energy = shot.intensity >= 0.75 and (
            (valid_bpm is not None and valid_bpm >= 130.0)
            or genre_key in ("edm", "rock", "dance_pop")
        )
        if (
            shot.type is not ShotType.LIPSYNC
            and not fast_high_energy
            and video.i2v_fps is not None
            and video.i2v_fps < video.fps
        ):
            clip_duration = max(0.0, shot.audio_slice.end - shot.audio_slice.start) + extra
            return (
                video.i2v_fps,
                frames_for(clip_duration, video.i2v_fps, video.frame_multiple, video.frame_offset),
            )
        if extra > 0.0:
            clip_duration = max(0.0, shot.audio_slice.end - shot.audio_slice.start) + extra
            return (
                video.fps,
                frames_for(clip_duration, video.fps, video.frame_multiple, video.frame_offset),
            )
        return (video.fps, shot.num_frames)

    @staticmethod
    def _effective_i2v_preroll(
        shot: Shot,
        *,
        still: Attempt | None,
        video: VideoConfig,
        effective_requires_audio: bool,
        driving_video: Path | None,
        context_source: tuple[Shot, Path, int] | None,
        clip_duration: float,
        active_profile: ResolvedProfile | None,
    ) -> float:
        """Compute safe leading pre-roll seconds for non-lipsync, non-handoff I2V clips."""
        configured = video.i2v_preroll_seconds
        if configured <= 0.0:
            return 0.0
        if (
            effective_requires_audio
            or shot.type is ShotType.LIPSYNC
            or shot.allow_cuts
            or driving_video is not None
            or context_source is not None
        ):
            return 0.0
        used_handoff = (
            shot.index > 0
            and shot.continuity is ContinuityMode.CONTINUE
            and still is not None
            and still.strategy is RetryStrategy.HANDOFF
        )
        if used_handoff:
            return 0.0
        preroll = float(configured)
        if active_profile is not None and active_profile.temporal.max_duration_sec is not None:
            headroom = max(0.0, float(active_profile.temporal.max_duration_sec) - clip_duration)
            preroll = min(preroll, headroom)
        return round(max(0.0, preroll), 4)

    @staticmethod
    def _video_frame_bucket(num_frames: int) -> int:
        """Round ``num_frames`` to a 16-frame shape bucket to keep torch.compile caches warm."""
        clamped = max(1, int(num_frames))
        return ((clamped + 15) // 16) * 16

    @staticmethod
    def _sort_for_cache(
        shots: list[Shot],
        kind: AssetKind,
        *,
        video: VideoConfig | None = None,
        router: ProfileRouter | None = None,
        draft: bool = False,
        style_tags_context: str = "",
        manifest: Manifest | None = None,
    ) -> list[Shot]:
        """Group independent shots by profile/shape-bucket/setting to keep ComfyUI caches warm.

        Inspired by ``tysonfarrington-cmyk/xenoform`` (``final_tier.py``) and
        ``tsondo/musicvision`` (``assets/consistency.py``).
        """

        def _resolved(s: Shot) -> ResolvedProfile | None:
            if router is None:
                return None
            with suppress(ConfigError):
                return router.resolve(
                    s,
                    kind,
                    draft=draft,
                    style_tags_context=style_tags_context,
                    manifest=manifest,
                )
            return None

        if kind is AssetKind.STILL:
            shot_pids: dict[int, str] = {}
            first_index_by_pid: dict[str, int] = {}
            for s in shots:
                prof = _resolved(s)
                pid = (
                    prof.profile_id
                    if prof is not None
                    else ("still" if s.type.shows_singer else "t2i")
                )
                shot_pids[id(s)] = pid
                prev_first = first_index_by_pid.get(pid)
                if prev_first is None or s.index < prev_first:
                    first_index_by_pid[pid] = s.index

            # Group by model profile to keep weights warm (zero extra checkpoint swaps) while
            # ordering profile groups by their earliest shot index so Shot 1's profile always
            # renders first, and preserving song/timeline order within each profile.
            return sorted(
                shots,
                key=lambda s: (first_index_by_pid[shot_pids[id(s)]], shot_pids[id(s)], s.index),
            )

        def _video_key(s: Shot) -> tuple[Any, ...]:
            prof = _resolved(s)
            if prof is not None:
                pid = prof.profile_id
                is_lip = (
                    router.effective_requires_audio(s, AssetKind.VIDEO)
                    if router is not None
                    else s.type is ShotType.LIPSYNC
                )
                clip_duration = max(0.0, s.audio_slice.end - s.audio_slice.start)
                frames = prof.quantize_frames(
                    clip_duration, fallback_video_cfg=video, is_lipsync=is_lip
                )
                bucket = ShotRunner._video_frame_bucket(frames)
            else:
                pid = "lipsync" if s.type is ShotType.LIPSYNC else "i2v"
                bucket = ShotRunner._video_frame_bucket(
                    ShotRunner._effective_video_grid(s, video)[1]
                    if video is not None
                    else s.num_frames
                )
            return (
                pid,
                0 if s.type is ShotType.LIPSYNC else 1,
                bucket,
                s.setting,
                s.motion_prompt[:48],
                s.index,
            )

        return sorted(shots, key=_video_key)

    def _emit(self, event: RunEvent) -> None:
        if self._observer is not None:
            with self._observer_lock:
                self._observer(event)

    # --------------------------------------------------------------- private

    def _reference_set(self, shot: Shot) -> ReferenceSet | None:
        """The reference sheet for the shot's character and wardrobe state, else the base sheet."""
        character = self._manifest.shot_character(shot)
        reference = character.reference_for(shot.wardrobe)
        warn_key = f"{shot.character or ''}:{shot.wardrobe or ''}"
        if reference is not None and shot.wardrobe and shot.wardrobe not in character.references:
            should_warn = False
            with self._state_lock:
                if warn_key not in self._warned:
                    self._warned.add(warn_key)
                    should_warn = True
            if should_warn:
                log.warning(
                    "No reference sheet for wardrobe state '%s'; using the base sheet instead.",
                    shot.wardrobe,
                )
        return reference

    def _identity_for(self, shot: Shot) -> IdentityReference | None:
        """Identity reference built from every visible character's reference sheet, cached."""
        if self._gates.face_analyzer is None and not getattr(
            self._gates, "remote_local_qc_active", False
        ):
            return None
        char_entries: list[tuple[str, tuple[str, ...]]] = []
        # Union visible_characters and singing_characters (deduped by cid, preserving visible order)
        # so multi-singer shots where shot.singers adds a co-singer still check every singer.
        cast_entries: list[tuple[str | None, Any, str | None]] = []
        seen_cids: set[str | None] = set()
        for entry in (
            *self._manifest.visible_characters(shot),
            *self._manifest.singing_characters(shot),
        ):
            if entry[0] not in seen_cids:
                seen_cids.add(entry[0])
                cast_entries.append(entry)
        if cast_entries:
            # Keep existing single-character missing-wardrobe warning behavior for the lead.
            self._reference_set(shot)
            for idx, (cid, char, wardrobe_id) in enumerate(cast_entries, start=1):
                ref = char.reference_for(wardrobe_id)
                if ref is None:
                    continue
                imgs = tuple(ref.identity_images())
                if imgs:
                    label = (char.name or cid or f"Character {idx}").strip()
                    char_entries.append((label, imgs))
        else:
            reference = self._reference_set(shot)
            if reference is not None:
                imgs = tuple(reference.identity_images())
                if imgs:
                    char_entries.append(("", imgs))
        if not char_entries:
            return None
        cache_key = tuple(char_entries)
        with self._state_lock:
            identity = self._identities.get(cache_key)
            if identity is None:
                resolved_chars = [
                    (label, [self._project.path(path) for path in imgs])
                    for label, imgs in char_entries
                ]
                lead_paths = resolved_chars[0][1]
                identity = IdentityReference(
                    self._gates.face_analyzer,
                    lead_paths,
                    character_references=resolved_chars if len(resolved_chars) >= 2 else None,
                )
                self._identities[cache_key] = identity
            return identity

    def _resolve_set_plate_path(
        self,
        shot: Shot,
        *,
        angle_override: str | None = None,
    ) -> tuple[str, Path] | None:
        """Resolve the locked/uploaded set plate on disk for ``shot.setting``, if any."""
        scene = self._manifest.visual_bible.find_set(shot.setting)
        if scene is None:
            return None
        angle = angle_override or plates.select_plate_angle(shot, scene)
        candidates: list[str] = []
        if angle and angle in scene.panels:
            candidates.append(scene.panels[angle])
        if scene.plate:
            candidates.append(scene.plate)
        if "wide" in scene.panels:
            candidates.append(scene.panels["wide"])
        candidates.extend(scene.panels.values())
        for rel in dict.fromkeys(candidates):
            path = self._project.path(rel)
            if path.is_file():
                return (scene.name or shot.setting or "set", path)
        return None

    def _plate_for(
        self,
        shot: Shot,
        template: WorkflowTemplate | None = None,
        *,
        resolved: ResolvedShotIntent | None = None,
    ) -> Path | None:
        """The shot's set plate when the target workflow accepts ``set_image`` and one exists."""
        drop_plate = (
            bool(resolved.drop_plate)
            if resolved is not None
            else bool(shot.still.retry_override and shot.still.retry_override.drop_plate)
        )
        if drop_plate:
            return None
        active_template = template
        if active_template is None:
            router = self._get_router()
            if router is not None:
                with suppress(ConfigError):
                    active_template = router.resolve(
                        shot,
                        AssetKind.STILL,
                        draft=getattr(self, "_draft", False),
                        style_tags_context=self._style_tags_context(),
                        manifest=self._manifest,
                    ).template
            if active_template is None:
                active_template = self._templates.get("still")
        if active_template is None or not active_template.accepts("set_image"):
            return None
        if template is None and not shot.type.shows_singer:
            return None
        angle_override = (
            resolved.plate_angle
            if resolved is not None
            else (shot.still.retry_override.plate_angle if shot.still.retry_override else None)
        )
        found = self._resolve_set_plate_path(shot, angle_override=angle_override)
        return found[1] if found is not None else None

    def _sketch_for(self, shot: Shot) -> Path | None:
        if shot.sketch_image:
            path = self._project.path(shot.sketch_image)
            if path.is_file():
                return path
        if shot.previz_frame:
            previz_path = self._project.path(shot.previz_frame)
            if previz_path.is_file():
                return previz_path
        return None

    def _sketch_guidance_for(
        self, shot: Shot, sketch_binding: tuple[str, str, Path] | None
    ) -> str | None:
        """Manual sketch guidance, else previz stand-in mapping when the previz frame is bound."""
        manual = shot.sketch_guidance.strip()
        if manual:
            return manual
        if sketch_binding is None or not shot.previz_frame:
            return None
        if sketch_binding[2] != self._project.path(shot.previz_frame):
            return None
        return shot.previz_mapping.strip() or None

    def _sketch_binding(
        self,
        shot: Shot,
        template: WorkflowTemplate,
        existing_refs: list[tuple[str, str, Path]],
    ) -> tuple[str, str, Path] | None:
        sketch = self._sketch_for(shot)
        if sketch is None:
            return None
        used_params = {param for param, _, _ in existing_refs}
        used_targets = {
            (t.node, t.field)
            for param in used_params
            for t in template.bindings.inputs.get(param, ())
        }

        def _is_free(param: str) -> bool:
            if param in used_params or not template.accepts(param):
                return False
            targets = {(t.node, t.field) for t in template.bindings.inputs.get(param, ())}
            return bool(targets) and targets.isdisjoint(used_targets)

        if _is_free("sketch_image"):
            return ("sketch_image", "sketch_image", sketch)
        if not shot.type.shows_singer and _is_free("reference_image"):
            return ("reference_image", "sketch_image", sketch)
        for idx in range(2, 11):
            slot = f"reference_image_{idx}"
            if _is_free(slot):
                return (slot, "sketch_image", sketch)
        return None

    def _suppressed_prop_ids_from_prior_failures(self, shot: Shot) -> set[str]:
        """Auto-unbind prop refs after 2+ still failures citing prop conflict or duplication."""
        resolved_props = self._manifest.visual_bible.resolve_props(shot.props)
        if not resolved_props:
            return set()
        after_fallback = shot.fallback_from is not None and shot.type is ShotType.BROLL
        prior = [
            a
            for a in shot.still.pass_attempts(after_fallback=after_fallback)
            if a.number > shot.still.strategy_reset_through
            and a.error is None
            and a.qc is not None
            and not a.qc.passed
        ]
        if not prior:
            return set()
        # On tight close-ups where a prior still failed face_framing for being pulled too wide
        # ("needs at least ..."), drop prop references on subsequent retries so waist/body-scale
        # props do not pull the camera back out of close-up framing.
        if (
            shot.framing is Framing.CLOSE_UP
            and shot.type.shows_singer
            and any(
                c.name == "face_framing" and "needs at least" in (c.detail or "").lower()
                for attempt in prior
                if attempt.qc is not None
                for c in attempt.qc.failed_checks
            )
        ):
            return {prop.id for prop in resolved_props}
        if len(prior) < 2:
            return set()
        single_prop = len(resolved_props) == 1
        suppressed: set[str] = set()
        for prop in resolved_props:
            terms, head_noun = prompts._prop_search_terms(prop.name, prop.id)
            match_terms = list(dict.fromkeys([*terms, *([head_noun] if head_noun else [])]))
            hits = 0
            for attempt in prior:
                assert attempt.qc is not None
                prop_dup_checks = [
                    c
                    for c in attempt.qc.failed_checks
                    if not is_vision_unverified_check(c)
                    and not is_advisory_check(c)
                    and DefectTag.PROP_DUPLICATION in c.defect_tags
                ]
                if not prop_dup_checks:
                    continue
                joined = "; ".join(c.detail for c in prop_dup_checks if c.detail)
                mentions_prop = bool(joined) and any(
                    re.search(rf"\b{re.escape(term)}(?:e?s)?\b", joined, re.IGNORECASE)
                    for term in match_terms
                )
                if mentions_prop or single_prop:
                    hits += 1
            if hits >= 2:
                suppressed.add(prop.id)
        return suppressed

    def _approved_prop_performance_still(self, prop: PropDesign, shot: Shot) -> Path | None:
        """First approved performance (or lipsync) still featuring ``prop`` for B-roll grounding."""
        want_raw = shot.prop_states.get(prop.id)
        want_state = prop.state_index(want_raw)
        for preferred_type in (ShotType.PERFORMANCE, ShotType.LIPSYNC):
            for other in self._manifest.shots:
                if other.id == shot.id or other.type is not preferred_type or other.is_flashback:
                    continue
                if (
                    other.still.status is not AssetStatus.PASSED
                    and not other.still.is_reviewer_approved
                ):
                    continue
                other_prop_ids = {
                    p.id for p in self._manifest.visual_bible.resolve_props(other.props)
                }
                if prop.id not in other_prop_ids:
                    continue
                other_raw = other.prop_states.get(prop.id)
                other_state = prop.state_index(other_raw)
                if prop.states:
                    eff_want = 0 if want_state is None else want_state
                    eff_other = 0 if other_state is None else other_state
                    if eff_want != eff_other:
                        continue
                elif (want_raw or "").strip().lower() != (other_raw or "").strip().lower():
                    continue
                attempt = (
                    other.still.selected
                    if (other.still.selected is not None and other.still.selected.path)
                    else (other.still.best_attempt() or other.still.active_attempt())
                )
                if attempt is None or not attempt.path:
                    continue
                with suppress(ConfigError):
                    cand = self._project.path(attempt.path)
                    if cand.is_file():
                        return cand
        return None

    def _legacy_still_template(
        self,
        shot: Shot,
        prop_refs: Sequence[tuple[str, Path]],
    ) -> WorkflowTemplate:
        """Choose legacy ``still`` vs ``t2i`` template; prefer ``still`` for prop-bound B-roll."""
        if shot.type.shows_singer:
            return self._templates["still"]
        t2i_tpl = self._templates["t2i"]
        still_cand = self._templates.get("still")
        if (
            prop_refs
            and not self._prop_slot_names(t2i_tpl)
            and still_cand is not None
            and bool(self._prop_slot_names(still_cand))
            and "reference_image" not in still_cand.bindings.required
        ):
            return still_cand
        return t2i_tpl

    def _prop_paths(
        self,
        shot: Shot,
        *,
        for_qc: bool = False,
        suppress_retry_conflicts: bool = True,
        resolved: ResolvedShotIntent | None = None,
        kind: AssetKind | None = None,
    ) -> list[tuple[str, Path]]:
        """Locked prop refs for ``shot.props``, sorted by ``prop_focus`` then scene mention."""
        still_text = (
            resolved.still_scene
            if resolved is not None and resolved.still_scene
            else effective_shot_still_scene(shot)
        )
        motion_text = (
            resolved.motion_action
            if resolved is not None and resolved.motion_action
            else effective_shot_motion_action(shot)
        )
        haystack = f"{still_text}\n{motion_text}".casefold()
        focus_tokens = [
            f.strip().casefold()
            for f in (
                resolved.prop_focus
                if resolved is not None
                else (shot.spec.prop_focus if shot.spec is not None else ())
            )
            if f and f.strip()
        ]
        eff_ov = effective_retry_override(shot, kind=kind)
        explicit_unbound = {
            pid.strip().lower()
            for pid in (
                resolved.unbind_props
                if resolved is not None
                else (eff_ov.unbind_props if eff_ov is not None else ())
            )
            if pid and pid.strip()
        }
        suppressed_ids = (
            set()
            if (for_qc or not suppress_retry_conflicts)
            else self._suppressed_prop_ids_from_prior_failures(shot)
        )
        candidates: list[tuple[tuple[int, int, int, int], str, Path]] = []
        for orig_idx, prop in enumerate(self._manifest.visual_bible.resolve_props(shot.props)):
            if prop.id.strip().lower() in explicit_unbound:
                continue
            if prompts.is_prop_excluded_or_destroyed(prop.name, prop.id, still_text):
                continue
            if prop.id in suppressed_ids:
                log.info(
                    "%s: auto-unbinding prop reference %r for still retry after repeated "
                    "prop-conflict or duplication QC failures",
                    shot.id,
                    prop.id,
                )
                continue
            path: Path | None = None
            if prop.plate:
                with suppress(ConfigError):
                    cand = self._project.path(prop.plate)
                    if cand.is_file():
                        path = cand
            if path is None and shot.type is ShotType.BROLL:
                path = self._approved_prop_performance_still(prop, shot)
            if path is None:
                continue
            if not for_qc:
                path = resolve_conditioning_asset_path(self._project, path)
            terms = [
                t
                for t in dict.fromkeys(
                    (
                        prop.name.strip().casefold(),
                        prop.id.replace("_", " ").strip().casefold(),
                        prop.id.strip().casefold(),
                    )
                )
                if t
            ]
            focus_pos: int | None = None
            for idx_f, tok in enumerate(focus_tokens):
                if tok in terms or any(t in tok or tok in t for t in terms):
                    focus_pos = idx_f
                    break
            first_pos: int | None = None
            for term in terms:
                if term.replace(" ", "").isalnum():
                    match = re.search(rf"\b{re.escape(term)}\b", haystack)
                    pos = match.start() if match else -1
                else:
                    pos = haystack.find(term)
                if pos >= 0 and (first_pos is None or pos < first_pos):
                    first_pos = pos
            rank = (
                0 if focus_pos is not None else 1,
                focus_pos or 0,
                0 if first_pos is not None else 1,
                first_pos or orig_idx,
            )
            candidates.append((rank, prop.name, path))
        candidates.sort(key=lambda item: item[0])
        deduped: list[tuple[str, Path]] = []
        seen_paths: set[Path] = set()
        for _, name, path in candidates:
            if path in seen_paths:
                continue
            seen_paths.add(path)
            deduped.append((name, path))
        return deduped

    def _active_prop_ids(
        self,
        shot: Shot,
        *,
        resolved: ResolvedShotIntent | None = None,
        suppress_retry_conflicts: bool = True,
        kind: AssetKind | None = None,
    ) -> list[str]:
        """Active prop IDs for this attempt (including text-only props, excluding unbound ones)."""
        still_text = (
            resolved.still_scene
            if resolved is not None and resolved.still_scene
            else effective_shot_still_scene(shot)
        )
        eff_ov = effective_retry_override(shot, kind=kind)
        explicit_unbound = {
            pid.strip().lower()
            for pid in (
                resolved.unbind_props
                if resolved is not None
                else (eff_ov.unbind_props if eff_ov is not None else ())
            )
            if pid and pid.strip()
        }
        suppressed_ids = (
            self._suppressed_prop_ids_from_prior_failures(shot)
            if suppress_retry_conflicts
            else set()
        )
        active: list[str] = []
        for prop in self._manifest.visual_bible.resolve_props(shot.props):
            if prop.id.strip().lower() in explicit_unbound:
                continue
            if prompts.is_prop_excluded_or_destroyed(prop.name, prop.id, still_text):
                continue
            if prop.id in suppressed_ids:
                continue
            active.append(prop.id)
        return active

    @staticmethod
    def _prop_slot_names(template: WorkflowTemplate) -> list[str]:
        slots: list[tuple[int, str]] = []
        for name in template.bindings.inputs:
            if name == "prop_image":
                slots.append((1, name))
            elif name.startswith("prop_image_"):
                suffix = name[len("prop_image_") :]
                if suffix.isascii() and suffix.isdigit() and not suffix.startswith("0"):
                    slot_num = int(suffix)
                    if slot_num >= 2:
                        slots.append((slot_num, name))
        slots.sort(key=lambda item: item[0])
        return [name for _, name in slots]

    @staticmethod
    def _targets_for_params(
        template: WorkflowTemplate, param_names: Iterable[str]
    ) -> set[tuple[str, str]]:
        return {
            (t.node, t.field)
            for param in param_names
            for t in template.bindings.inputs.get(param, ())
        }

    def _collect_prop_refs(
        self,
        template: WorkflowTemplate,
        prop_refs: list[tuple[str, Path]],
        *,
        exclude_param: str | None = None,
        used_targets: set[tuple[str, str]] | None = None,
    ) -> tuple[list[tuple[str, str, Path]], dict[str, str]]:
        """Bind ``prop_refs`` onto available ``prop_image`` / ``prop_image_N`` slots."""
        if not prop_refs:
            return [], {}
        slots = self._prop_slot_names(template)
        if not slots:
            return [], {}
        seen_targets = set(used_targets or ())
        bound: list[tuple[str, str, Path]] = []
        bound_names: dict[str, str] = {}
        prop_iter = iter(prop_refs)
        for slot in slots:
            if not self._has_distinct_ref_target(
                template, slot, exclude_param=exclude_param, used_targets=seen_targets
            ):
                continue
            try:
                prop_name, prop_path = next(prop_iter)
            except StopIteration:
                break
            bound.append((slot, slot, prop_path))
            bound_names[slot] = prop_name
            seen_targets.update((t.node, t.field) for t in template.bindings.inputs.get(slot, ()))
        return bound, bound_names

    def _attach_prop_refs(
        self,
        params: dict[str, Any],
        template: WorkflowTemplate,
        prop_refs: list[tuple[str, Path]],
        *,
        client: ComfyClient | None = None,
        exclude_param: str | None = None,
        used_targets: set[tuple[str, str]] | None = None,
    ) -> None:
        prop_slots = set(self._prop_slot_names(template))
        effective_targets = set(used_targets or ()) | self._targets_for_params(
            template, (param for param in params if param not in prop_slots)
        )
        bound, _ = self._collect_prop_refs(
            template,
            prop_refs,
            exclude_param=exclude_param,
            used_targets=effective_targets,
        )
        for param, _, path in bound:
            if param not in params:
                params[param] = self._upload(path, client=client)

    def _previz_for(self, shot: Shot, template: WorkflowTemplate) -> Path | None:
        if not shot.previz_video or not template.accepts("previz_video"):
            return None
        path = self._project.path(shot.previz_video)
        return path if path.is_file() else None

    def _previz_depth_for(self, shot: Shot, template: WorkflowTemplate) -> Path | None:
        if not shot.previz_depth_video or not template.accepts("previz_depth_video"):
            return None
        path = self._project.path(shot.previz_depth_video)
        return path if path.is_file() else None

    def _spot_plate_for(
        self,
        shot: Shot,
        template: WorkflowTemplate,
        *,
        exclude_param: str | None = None,
        used_targets: set[tuple[str, str]] | None = None,
        resolved: ResolvedShotIntent | None = None,
    ) -> Path | None:
        drop_plate = (
            bool(resolved.drop_plate)
            if resolved is not None
            else bool(shot.still.retry_override and shot.still.retry_override.drop_plate)
        )
        if drop_plate:
            return None
        if not self._has_distinct_ref_target(
            template, "set_spot_image", exclude_param=exclude_param, used_targets=used_targets
        ):
            return None
        scene = self._manifest.visual_bible.find_set(shot.setting)
        if scene is None or not scene.spot_path:
            return None
        path = self._project.path(scene.spot_path)
        return path if path.is_file() else None

    def _grade_ref_for(
        self,
        template: WorkflowTemplate,
        *,
        exclude_param: str | None = None,
        used_targets: set[tuple[str, str]] | None = None,
    ) -> Path | None:
        if not self._has_distinct_ref_target(
            template, "grade_ref_image", exclude_param=exclude_param, used_targets=used_targets
        ):
            return None
        for rel in (
            "inputs/grade_ref.png",
            "inputs/grade_ref.jpg",
            "inputs/grade_ref.jpeg",
            "inputs/grade_ref.webp",
            "assets/grade_ref.png",
            "assets/grade_ref.jpg",
            "assets/grade_ref.jpeg",
            "assets/grade_ref.webp",
        ):
            path = self._project.path(rel)
            if path.is_file():
                return path
        return None

    def _preceding_lighting_anchor_for(
        self,
        shot: Shot,
        template: WorkflowTemplate,
        *,
        used_targets: set[tuple[str, str]] | None = None,
        existing_paths: Collection[Path] | None = None,
    ) -> tuple[str, str, Path] | None:
        """Return ``(slot_param, "lighting_anchor_image", path)`` from the nearest prior shot.

        Active only when ``planning.section_continuity_lock`` is enabled, keeping lighting,
        color temperature, and atmosphere consistent across cuts within one section run.
        """
        if not self._project.config.planning.section_continuity_lock:
            return None
        if shot.is_flashback or shot.continuity is ContinuityMode.CONTINUE:
            return None
        if shot.still.retry_override and shot.still.retry_override.drop_plate:
            return None
        anchors_enforced = self._project.config.routing.enforce_approved_anchors or bool(
            shot.anchor_asset_ids
        )
        if anchors_enforced and shot.anchor_asset_ids:
            return None

        cur_section = _section_key(shot)
        if not cur_section:
            return None
        shots = self._manifest.shots
        pos = next((i for i, item in enumerate(shots) if item.id == shot.id), None)
        if pos is None or pos <= 0:
            return None

        cur_setting = unicodedata.normalize("NFKC", shot.setting or "").strip().casefold()
        dedup_paths: set[Path] = set()
        if existing_paths:
            for existing in existing_paths:
                with suppress(OSError, RuntimeError, ValueError):
                    dedup_paths.add(existing.resolve())

        anchor_path: Path | None = None
        for prev in reversed(shots[:pos]):
            if prev.is_flashback:
                continue
            if _section_key(prev) != cur_section:
                break
            prev_setting = unicodedata.normalize("NFKC", prev.setting or "").strip().casefold()
            if prev_setting != cur_setting:
                continue
            if prev.still.status is not AssetStatus.PASSED and not prev.still.is_reviewer_approved:
                continue
            attempt = (
                prev.still.selected
                if (prev.still.selected is not None and prev.still.selected.path)
                else (prev.still.best_attempt() or prev.still.active_attempt())
            )
            if attempt is None or not attempt.path:
                continue
            try:
                candidate = self._project.path(attempt.path)
            except ConfigError as exc:
                log.warning(
                    "%s: skipping unsafe preceding lighting anchor path %r from %s: %s",
                    shot.id,
                    attempt.path,
                    prev.id,
                    exc,
                )
                continue
            if not path_is_file(candidate):
                continue
            if candidate.resolve() in dedup_paths:
                return None
            anchor_path = candidate
            break

        if anchor_path is None:
            return None

        candidate_slots = (
            "lighting_anchor_image",
            "grade_ref_image",
            *(f"reference_image_{idx}" for idx in range(2, 11)),
        )
        for slot in candidate_slots:
            if self._has_distinct_ref_target(template, slot, used_targets=used_targets):
                return (slot, "lighting_anchor_image", anchor_path)
        return None

    def _driving_video_for(self, shot: Shot, template: WorkflowTemplate) -> Path | None:
        if not shot.driving_video or not template.accepts("driving_video"):
            return None
        path = self._project.path(shot.driving_video)
        return path if path.is_file() else None

    @staticmethod
    def _ref_video_slot_names(template: WorkflowTemplate) -> list[str]:
        slots: list[tuple[int, int, str]] = []
        for name in template.bindings.inputs:
            if name == "reference_video":
                slots.append((1, 0, name))
            elif name.startswith("reference_video_"):
                suffix = name[len("reference_video_") :]
                if suffix.isascii() and suffix.isdigit() and not suffix.startswith("0"):
                    slot_num = int(suffix)
                    if slot_num >= 1:
                        slots.append((slot_num, 1, name))
        slots.sort(key=lambda item: (item[0], item[1]))
        return [name for _, _, name in slots]

    def _resolve_character_ref_video(
        self, character: Character, state_id: str | None
    ) -> tuple[Path | None, bool]:
        """Resolve turnaround video for ``character`` in ``state_id`` without outfit bleed."""
        default_key = character.wardrobe[0].id if character.wardrobe else BASE_STATE
        is_non_default_state = bool(state_id and state_id != default_key and state_id != BASE_STATE)
        if is_non_default_state:
            assert state_id is not None
            state_ref = character.references.get(state_id)
            if state_ref is not None and state_ref.video:
                path = self._project.path(state_ref.video)
                if path.is_file():
                    return path, False
            if (
                state_ref is not None
                and self._project.config.reference.reuse_base_turnaround_for_states
            ):
                base_ref = character.default_reference
                if base_ref is not None and base_ref.video:
                    base_path = self._project.path(base_ref.video)
                    if base_path.is_file():
                        return base_path, True
            return None, False
        ref = character.reference_for(state_id)
        if ref is not None and ref.video:
            path = self._project.path(ref.video)
            if path.is_file():
                return path, False
        return None, False

    def _collect_character_ref_videos(
        self,
        shot: Shot,
        template: WorkflowTemplate,
        *,
        effective_requires_audio: bool | None = None,
    ) -> list[tuple[str, str, Path, bool]]:
        """Ordered ``(slot_param, label, video_path, reused_base_for_state)`` for visible cast."""
        if not shot.type.shows_singer:
            return []
        slots = self._ref_video_slot_names(template)
        if not slots:
            return []
        used_targets: set[tuple[str, str]] = set()
        if self._video_uses_audio_video(
            shot, template, effective_requires_audio=effective_requires_audio
        ):
            used_targets.update(self._targets_for_params(template, ("audio_video",)))
        available_slots: list[str] = []
        for slot in slots:
            if self._has_distinct_ref_target(template, slot, used_targets=used_targets):
                available_slots.append(slot)
                used_targets.update(self._targets_for_params(template, (slot,)))
        if not available_slots:
            return []
        bound: list[tuple[str, str, Path, bool]] = []
        slot_iter = iter(available_slots)
        for cid, char, state_id in self._manifest.visible_characters(shot):
            vpath, reused_base = self._resolve_character_ref_video(char, state_id)
            if vpath is None:
                continue
            try:
                slot = next(slot_iter)
            except StopIteration:
                break
            label = char.name or cid or "the performer"
            bound.append((slot, label, vpath, reused_base))
        return bound

    def _context_video_source(
        self, shot: Shot, template: WorkflowTemplate
    ) -> tuple[Shot, Path, int] | None:
        if (
            shot.continuity is not ContinuityMode.CONTINUE
            or self._project.config.video.continue_context_seconds <= 0.0
            or not template.accepts("context_video")
        ):
            return None
        prev = self._previous_shot(shot)
        tail = self._played_tail(prev) if prev is not None else None
        if prev is None or tail is None:
            return None
        video_path, last_idx, _ = tail
        return prev, video_path, last_idx

    def _extract_context_video(self, prev: Shot, video_path: Path, last_idx: int) -> Path:
        """Extract trailing ``continue_context_seconds`` from ``prev``'s clip via FFmpeg."""
        ctx_seconds = float(self._project.config.video.continue_context_seconds)
        source_fps = float(
            assemble.effective_frame_rate(self._manifest, self._project.config.video)
        )
        try:
            info = media.probe(video_path)
        except MediaToolError:
            probed_dur = 0.0
        else:
            probed_dur = info.duration
            if info.fps is not None and info.fps > 0:
                source_fps = info.fps
        tail_end = (last_idx + 1) / max(source_fps, 1.0)
        if probed_dur > 0.0:
            tail_end = min(probed_dur, tail_end)
            if tail_end <= 0.05:
                tail_end = probed_dur
        ctx_dur = max(0.05, min(tail_end, ctx_seconds) if tail_end > 0.0 else ctx_seconds)
        ctx_start = max(0.0, tail_end - ctx_dur) if tail_end > 0.0 else 0.0

        stat = video_path.stat()
        key = hashlib.sha256(
            f"{video_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|"
            f"{ctx_start:.4f}|{ctx_dur:.4f}".encode()
        ).hexdigest()[:12]
        safe_prev_id = require_safe_id(prev.id, "shot id")
        dst = self._project.path(f"assets/cache/context/{safe_prev_id}_{key}.mp4")
        with self._media_cache_lock:
            if dst.is_file() and dst.stat().st_size > 0:
                return dst
            dst.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.stem}.", suffix=".mp4", dir=dst.parent)
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                media.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-protocol_whitelist",
                        "file",
                        "-ss",
                        f"{ctx_start:.4f}",
                        "-t",
                        f"{ctx_dur:.4f}",
                        "-i",
                        str(video_path.resolve()),
                        "-map",
                        "0:v:0",
                        "-map",
                        "0:a:0?",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "16",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "128k",
                        "-movflags",
                        "+faststart",
                        str(tmp_path.resolve()),
                    ]
                )
                os.replace(tmp_path, dst)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
        return dst

    @staticmethod
    def _resolve_effective_steps(template: WorkflowTemplate, params: dict[str, Any]) -> int:
        raw: Any = params.get("steps")
        if raw is None:
            raw = template.bindings.defaults.get("steps")
        if raw is None:
            targets = template.bindings.inputs.get("steps") or []
            for target in targets:
                node = template.graph.get(target.node)
                if isinstance(node, dict):
                    val = (node.get("inputs") or {}).get(target.field)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        raw = val
                        break
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
            return max(0, int(raw))
        return 0

    def _previous_shot(self, shot: Shot) -> Shot | None:
        shots = self._manifest.shots
        pos = next((i for i, item in enumerate(shots) if item.id == shot.id), None)
        return shots[pos - 1] if pos is not None and pos > 0 else None

    def _played_tail(self, prev: Shot) -> tuple[Path, int, Attempt] | None:
        """``(clip, index of its last frame played at assembly, attempt)`` for ``prev``.

        Uses assembly's own timing (lip-sync delay, a dropped handoff seam frame), so chained
        shots continue from exactly the frame viewers see last.

        Credits & Attribution:
            Trim-aware cross-shot handoff frame chaining inspired by
            ``GeekatplayStudio/ComfyUI-Music-to-Video`` (``nodes.py``) and
            ``afj176/open-cinema-studio`` (``app/studio.py``).
        """
        prev_video = prev.video.selected or prev.video.best_attempt()
        if prev_video is None or not prev_video.path:
            return None
        video_path = self._project.path(prev_video.path)
        if not video_path.is_file():
            return None
        timing = assemble.clip_timing(
            prev,
            prev_video,
            prev.still.selected or prev.still.best_attempt(),
            sync_delay_compensation=self._project.config.video.sync_delay_compensation,
        )
        rate = assemble.effective_frame_rate(self._manifest, self._project.config.video)
        frames = assemble.frame_counts([prev], rate)[0]
        source_fps: float = float(rate)
        candidate_fps: float | None = None
        if (
            prev_video.actual_fps is not None
            and not isinstance(prev_video.actual_fps, bool)
            and math.isfinite(prev_video.actual_fps)
            and prev_video.actual_fps > 0.0
        ):
            candidate_fps = float(prev_video.actual_fps)
        else:
            with suppress(MediaToolError, OSError):
                probed = media.probe(video_path)
                if (
                    probed.fps is not None
                    and not isinstance(probed.fps, bool)
                    and math.isfinite(probed.fps)
                    and probed.fps > 0.0
                ):
                    candidate_fps = float(probed.fps)
        if candidate_fps is not None and abs(candidate_fps - float(rate)) > 0.5:
            source_fps = candidate_fps
        last_idx = timing.last_played_frame(frames, rate, source_fps)
        return video_path, last_idx, prev_video

    def _previous_handoff_frame(self, shot: Shot) -> Path | None:
        """The previous clip's last played frame, used as a ``reframe`` shot's reference."""
        prev = self._previous_shot(shot)
        tail = self._played_tail(prev) if prev is not None else None
        if prev is None or tail is None:
            return None
        video_path, frame_index, _ = tail
        safe_prev_id = require_safe_id(prev.id, "shot id")
        handoff_dst = self._project.path(f"assets/stills/{safe_prev_id}_handoff.png")
        return media.extract_frame_at_index(video_path, frame_index, handoff_dst)

    def _take_handoff_still(self, shot: Shot, state: AssetState) -> bool:
        """Make a ``continue`` shot's still the previous clip's last played frame.

        Returns True when the still is settled here: handed off, or deferred until the previous
        shot has a clip to continue from. Returns False when the still has to be generated
        normally instead, which makes this join a plain cut.
        """
        prev = self._previous_shot(shot)
        if prev is None:
            return False
        if state.director_note:
            log.warning(
                "%s: a reviewer asked for changes to this continuation still; it gets a newly "
                "generated still, so the join with %s renders as a cut.",
                shot.id,
                prev.id,
            )
            return False
        if prev.video.status is AssetStatus.PENDING:
            # Not final yet: even an existing take may still be retried or replaced.
            log.warning(
                "%s: continuity 'continue' waits for %s's clip; this still will be that clip's "
                "last frame once its video is finished (`mvd videos` or `mvd run`).",
                shot.id,
                prev.id,
            )
            return True
        tail = self._played_tail(prev)
        if tail is None:
            log.warning(
                "%s: %s has no usable clip to continue from; this shot gets a newly generated "
                "still, so the join renders as a cut.",
                shot.id,
                prev.id,
            )
            return False
        video_path, frame_index, prev_video = tail
        if any(
            a.strategy is RetryStrategy.HANDOFF
            and a.params.get("handoff_source") == prev_video.path
            for a in state.attempts
        ):
            # Handing off the same frame again would only repeat the attempt that was sent back.
            log.warning(
                "%s: the handoff frame from %s's current clip was already used and sent back; "
                "this shot gets a newly generated still, so the join renders as a cut. "
                "Re-render %s's video to continue from a new frame.",
                shot.id,
                prev.id,
                prev.id,
            )
            return False
        number = len(state.attempts) + 1
        destination = self._project.asset_path(shot, AssetKind.STILL, number)
        media.extract_frame_at_index(video_path, frame_index, destination)
        # The clip starts directly from the handoff frame: align the audio slice to shot.start
        # (zero head handle) so frame 0 is the handoff boundary and stays locked to the audio.
        attempt = Attempt(
            number=number,
            strategy=RetryStrategy.HANDOFF,
            seed=0,
            prompt="(continued from previous shot handoff frame)",
            params={"handoff_source": prev_video.path, "handoff_frame": frame_index},
            path=self._project.rel(destination),
            qc=QCReport(passed=True, score=1.0),
            rendered_shot_type=shot.type,
        )
        with self._manifest_lock:
            shot.audio_slice.start = round(shot.start, 3)
            shot.audio_slice.head_handle = 0.0
            state.attempts.append(attempt)
            state.status = AssetStatus.PASSED
            state.selected_attempt = number
            state.reviewer_reset = False
            self._persist_manifest(shot.id)
        self._emit(
            RunEvent("asset_passed", asset=AssetKind.STILL.value, shot_id=shot.id, attempt=number)
        )
        return True

    @staticmethod
    def _resolve_prev_attempt(
        shot: Shot, kind: AssetKind, plan: AttemptPlan
    ) -> tuple[Attempt | None, str | None, bool]:
        state = shot.asset(kind)
        explicit_instruction = state.repair_instruction
        has_explicit_instruction = bool(explicit_instruction and explicit_instruction.strip())
        repair_instruction = (
            explicit_instruction if has_explicit_instruction else plan.repair_instruction
        )
        prev_attempt = None
        if plan.strategy is RetryStrategy.REPAIR_STILL and state.repair_source_attempt is not None:
            prev_attempt = next(
                (a for a in state.attempts if a.number == state.repair_source_attempt),
                None,
            )
        if prev_attempt is None and state.attempts:
            if plan.strategy is RetryStrategy.REPAIR_STILL:
                prev_attempt = next(
                    (a for a in reversed(state.attempts) if a.path is not None),
                    state.attempts[-1],
                )
            else:
                prev_attempt = state.attempts[-1]
        return prev_attempt, repair_instruction, has_explicit_instruction

    @staticmethod
    def _is_infra_error_attempt(attempt: Attempt) -> bool:
        return attempt.error is not None and _is_transient_error(attempt.error)

    @staticmethod
    def _infra_retry_budget_exhausted(
        shot: Shot,
        kind: AssetKind,
        state: AssetState,
        *,
        run_start_attempt: int = 0,
    ) -> tuple[bool, int]:
        """Return ``(infra_cap_reached, qc_consumed_count)`` for the active run and cycle.

        Transient worker/execution infra errors are tracked under ``_MAX_INFRA_RETRIES_PER_SHOT``
        (allowing 1 initial + up to 3 infra retries = 4 infra failures within the current run) so
        infra failures never consume ``state.attempts_allowed`` visual QC retry attempts while
        keeping infinite infra loops impossible and ensuring user/Co-Director regenerations always
        receive a fresh infra retry budget.
        """
        after_fallback = shot.fallback_from is not None and (
            kind is AssetKind.VIDEO or shot.type is ShotType.BROLL
        )
        live = state.pass_attempts(after_fallback=after_fallback)
        infra_floor = max(state.strategy_reset_through, run_start_attempt)
        infra_in_run = sum(
            1 for a in live if a.number > infra_floor and ShotRunner._is_infra_error_attempt(a)
        )
        cycle_infra = sum(
            1
            for a in live
            if a.number > state.strategy_reset_through and ShotRunner._is_infra_error_attempt(a)
        )
        qc_consumed = len(state.attempts) - cycle_infra
        return (infra_in_run > _MAX_INFRA_RETRIES_PER_SHOT), qc_consumed

    def _asset_attempts_exhausted(
        self,
        shot: Shot,
        kind: AssetKind,
        state: AssetState,
        *,
        run_start_attempt: int = 0,
    ) -> bool:
        infra_exhausted, qc_consumed = self._infra_retry_budget_exhausted(
            shot, kind, state, run_start_attempt=run_start_attempt
        )
        if infra_exhausted:
            log.warning(
                "%s %s: transient infrastructure error limit reached (%d infra retries); "
                "stopping retries",
                shot.id,
                kind.value,
                _MAX_INFRA_RETRIES_PER_SHOT,
            )
            return True
        if qc_consumed < state.attempts_allowed:
            return False
        # Allow up to 2 extra hero-escalation VIDEO slots when a hero shot still has an eligible
        # ``hero_only=True`` profile tier remaining (never overrides explicit 1-attempt caps or
        # interactive redos, and never steals a slot for pending_strategy / director_note).
        rules = self._project.config.retry.profile_escalations
        hero_rules = [r for r in rules if getattr(r, "hero_only", False)]
        cycle_budget = state.attempts_allowed - state.strategy_reset_through
        max_vid = self._project.config.retry.max_video_attempts
        if (
            kind is AssetKind.VIDEO
            and hero_rules
            and self._project.config.retry.max_attempts > 1
            and (max_vid is None or max_vid > 1)
            and cycle_budget > 1
            and state.pending_strategy is None
            and not (state.director_note and state.director_note.strip())
            and qc_consumed < state.attempts_allowed + 2
            and is_hero_shot(shot, opening_seconds=self._project.config.planning.opening_seconds)
            and not self._escalation_chain_exhausted(shot, kind, state)
        ):
            with suppress(ConfigError):
                cur_prof = self._resolve_profile(shot, kind, apply_legacy_lipsync_rescue=False)
                nxt_pid = self._available_escalation(shot, kind, cur_prof)
                if nxt_pid is not None and any(nxt_pid in r.to_profiles for r in hero_rules):
                    return False
        return True

    @staticmethod
    def _same_error_twice(state: AssetState, attempt: Attempt) -> bool:
        if attempt.error is None or len(state.attempts) <= 1:
            return False
        if _is_transient_error(attempt.error):
            return False
        prev_error = state.attempts[-2].error
        if prev_error is None or _is_transient_error(prev_error):
            return False
        return _normalize_error_for_dedup(prev_error) == _normalize_error_for_dedup(attempt.error)

    def _apply_anti_regression_and_record(self, prepared: _PreparedAttempt) -> None:
        shot = prepared.shot
        kind = prepared.kind
        plan = prepared.plan
        attempt = prepared.attempt
        prev_attempt = prepared.prev_attempt
        state = shot.asset(kind)
        # Anti-regression guard for targeted in-place still repair
        # (inspired by afj176/open-cinema-studio studio.py:_repair_frame).
        if (
            plan.strategy is RetryStrategy.REPAIR_STILL
            and prev_attempt is not None
            and prev_attempt.qc is not None
            and attempt.qc is not None
            and not attempt.qc.passed
        ):
            if prepared.has_explicit_instruction and not prev_attempt.qc.passed:
                regressed = (
                    attempt.qc.has_hard_failure and not prev_attempt.qc.has_hard_failure
                ) or attempt.qc.score < prev_attempt.qc.score
            else:
                old_failed = {c.name for c in prev_attempt.qc.failed_checks}
                new_failed = {c.name for c in attempt.qc.failed_checks}
                improved = new_failed <= old_failed and len(attempt.qc.issues) < len(
                    prev_attempt.qc.issues
                )
                regressed = not improved
            if regressed:
                attempt.regressed = True
                log.info(
                    "%s still repair did not improve on attempt %d (%s -> %s); "
                    "excluding regressed repair from best_attempt selection",
                    shot.id,
                    prev_attempt.number,
                    len(prev_attempt.qc.issues),
                    len(attempt.qc.issues),
                )
        with self._manifest_lock:
            had_prior_evaluated = any(a.error is None for a in state.attempts)
            if attempt.error is None or plan.strategy is not RetryStrategy.REPAIR_STILL:
                state.clear_pending_overrides()
            if attempt.error is None:
                state.reviewer_reset = False
            state.attempts.append(attempt)
            self._manifest.total_generations += 1
            if self._merge_on_save:
                self._unflushed_generations += 1
                self._touched_shot_ids.add(shot.id)
        if attempt.error is None and had_prior_evaluated:
            retry_cost = self._estimate_attempt_cost(shot, kind, attempt, prepared.profile)
            if retry_cost > 0.0:
                with self._manifest_lock:
                    self._record_qc_retry_cost(shot, retry_cost)
        self._emit(
            RunEvent(
                "attempt_finished",
                asset=kind.value,
                shot_id=shot.id,
                attempt=attempt.number,
                strategy=attempt.strategy.value,
                passed=attempt.qc.passed if attempt.qc else None,
                score=attempt.qc.score if attempt.qc else None,
                issues=attempt.qc.issues if attempt.qc else [],
                error=attempt.error,
                generations_used=self._budget.used,
            )
        )
        self._emit_qc_retry_telemetry(shot, kind, attempt, profile=prepared.profile)

    def _estimate_attempt_cost(
        self,
        shot: Shot,
        kind: AssetKind,
        attempt: Attempt,
        profile: ResolvedProfile | None,
    ) -> float:
        """Estimate USD cost for one attempt via ``attempt_cost_estimator``, fail-open to 0.0."""
        cost_estimator = getattr(self, "_attempt_cost_estimator", None)
        if cost_estimator is None:
            return 0.0
        try:
            est = cost_estimator(shot, kind, attempt, profile)
        except Exception as exc:  # noqa: BLE001
            log.debug("attempt_cost_estimator failed on %s: %s", shot.id, exc)
            return 0.0
        if (
            isinstance(est, (int, float))
            and not isinstance(est, bool)
            and math.isfinite(float(est))
            and float(est) > 0.0
        ):
            return round(float(est), 6)
        return 0.0

    def _estimate_projected_kind_cost(
        self,
        shot: Shot,
        kind: AssetKind,
        *,
        strategy: RetryStrategy = RetryStrategy.NEW_SEED,
        profile: ResolvedProfile | None = None,
    ) -> float:
        if getattr(self, "_attempt_cost_estimator", None) is None:
            return 0.0
        resolved_profile = profile
        if resolved_profile is None:
            with suppress(ConfigError):
                resolved_profile = self._resolve_profile(
                    shot, kind, apply_legacy_lipsync_rescue=False
                )
        state = shot.asset(kind)
        provisional = Attempt(
            number=len(state.attempts) + 1,
            strategy=strategy,
            seed=0,
            prompt="",
            profile_id=resolved_profile.profile_id if resolved_profile is not None else None,
        )
        return self._estimate_attempt_cost(shot, kind, provisional, resolved_profile)

    def _profile_for_plan(
        self,
        shot: Shot,
        kind: AssetKind,
        plan: AttemptPlan,
        current_profile: ResolvedProfile | None,
    ) -> ResolvedProfile | None:
        if plan.strategy is RetryStrategy.REPAIR_STILL:
            return self._still_repair_profile(shot) or current_profile
        if plan.target_profile_id is not None:
            return self._resolve_profile(shot, kind, target_profile_override=plan.target_profile_id)
        return current_profile

    @staticmethod
    def _is_autonomous_qc_retry(
        shot: Shot,
        kind: AssetKind,
        state: AssetState,
        plan: AttemptPlan,
    ) -> bool:
        """True when ``plan`` is an automatic QC retry (not an initial render or human redo)."""
        if state.pending_strategy is not None:
            return False
        after_fallback = shot.fallback_from is not None and (
            kind is AssetKind.VIDEO or shot.type is ShotType.BROLL
        )
        live = state.pass_attempts(after_fallback=after_fallback)
        reset_floor = max(state.strategy_reset_through, state.superseded_through)
        has_post_reset_attempt = any(
            a.error is None and a.number > reset_floor for a in state.attempts
        )
        if state.reviewer_reset and not has_post_reset_attempt:
            return False
        if shot.review.decision is ReviewDecision.REJECTED and not has_post_reset_attempt:
            return False
        if (
            kind is AssetKind.VIDEO
            and shot.still_restarts == 0
            and state.superseded_through > 0
            and shot.review.decision is ReviewDecision.APPROVED
            and not has_post_reset_attempt
        ):
            return False
        if plan.strategy is RetryStrategy.HANDOFF:
            return False
        if plan.strategy is RetryStrategy.INITIAL:
            is_auto_reset = (
                kind is AssetKind.VIDEO and shot.still_restarts > 0
            ) or shot.fallback_from is not None
            return is_auto_reset and any(a.error is None for a in state.attempts)
        return has_post_reset_attempt or any(a.error is None for a in live)

    def _preview_plan(
        self,
        shot: Shot,
        kind: AssetKind,
        *,
        can_repair: bool,
        available_escalation: str | None,
    ) -> AttemptPlan:
        if isinstance(self._policy, RetryPolicy):
            return self._policy.preview_plan(
                shot,
                kind,
                can_repair=can_repair,
                available_escalation=available_escalation,
            )
        preview_fn = getattr(self._policy, "preview_plan", None)
        if callable(preview_fn):
            res = preview_fn(
                shot,
                kind,
                can_repair=can_repair,
                available_escalation=available_escalation,
            )
            if isinstance(res, AttemptPlan):
                return res
        return RetryPolicy(
            self._project.config.retry, self._project.config.seed, llm=None
        ).preview_plan(
            shot,
            kind,
            can_repair=can_repair,
            available_escalation=available_escalation,
        )

    def _can_afford_qc_retry(
        self,
        shot: Shot,
        *,
        estimated_cost_usd: float = 0.0,
    ) -> tuple[bool, str]:
        if isinstance(self._policy, RetryPolicy):
            return self._policy.can_afford_qc_retry(shot, estimated_cost_usd=estimated_cost_usd)
        check_fn = getattr(self._policy, "can_afford_qc_retry", None)
        if callable(check_fn):
            res = check_fn(shot, estimated_cost_usd=estimated_cost_usd)
            if (
                isinstance(res, tuple)
                and len(res) == 2
                and isinstance(res[0], bool)
                and isinstance(res[1], str)
            ):
                return res
        return RetryPolicy(
            self._project.config.retry, self._project.config.seed, llm=None
        ).can_afford_qc_retry(shot, estimated_cost_usd=estimated_cost_usd)

    def _record_qc_retry_cost(self, shot: Shot, cost_usd: float) -> float:
        if isinstance(self._policy, RetryPolicy):
            return self._policy.record_qc_retry_cost(shot, cost_usd)
        return RetryPolicy(
            self._project.config.retry, self._project.config.seed, llm=None
        ).record_qc_retry_cost(shot, cost_usd)

    def _estimate_qc_llm_cost(self, records: Sequence[CallTelemetry]) -> float:
        """Sum validated USD cost across QC/retry LLM calls via ``qc_llm_cost_estimator``."""
        estimator = getattr(self, "_qc_llm_cost_estimator", None)
        if estimator is None or not records:
            return 0.0
        total = 0.0
        for rec in records:
            try:
                est = estimator(rec)
            except Exception as exc:  # noqa: BLE001
                log.debug("qc_llm_cost_estimator failed: %s", exc)
                continue
            if (
                isinstance(est, (int, float))
                and not isinstance(est, bool)
                and math.isfinite(float(est))
                and float(est) > 0.0
            ):
                total += float(est)
        return round(total, 6) if math.isfinite(total) and total > 0.0 else 0.0

    def _record_qc_llm_spend(
        self,
        shot: Shot,
        kind: AssetKind,
        records: Sequence[CallTelemetry],
        *,
        update_observation: bool = True,
    ) -> float:
        """Accrue measured QC/rewrite LLM spend onto ``Shot.qc_retry_cost_usd``."""
        cost = self._estimate_qc_llm_cost(records)
        if cost <= 0.0:
            return 0.0
        with self._manifest_lock:
            self._record_qc_retry_cost(shot, cost)
            if self._merge_on_save:
                self._touched_shot_ids.add(shot.id)
        if update_observation:
            state_lock = getattr(self, "_state_lock", None)
            obs_map = getattr(self, "_observed_qc_llm_cost_by_key", None)
            if obs_map is not None:
                if state_lock is not None:
                    with state_lock:
                        obs_map[(shot.id, kind)] = cost
                else:
                    obs_map[(shot.id, kind)] = cost
        return cost

    def _projected_qc_llm_cost(self, shot: Shot, kind: AssetKind) -> float:
        """Last observed per-check QC LLM spend for ``(shot, kind)``, or 0.0 if none."""
        if getattr(self, "_qc_llm_cost_estimator", None) is None:
            return 0.0
        obs_map = getattr(self, "_observed_qc_llm_cost_by_key", None)
        if obs_map is None:
            return 0.0
        state_lock = getattr(self, "_state_lock", None)
        if state_lock is not None:
            with state_lock:
                return float(obs_map.get((shot.id, kind), 0.0))
        return float(obs_map.get((shot.id, kind), 0.0))

    def _qc_cost_budget_check(
        self,
        shot: Shot,
        kind: AssetKind,
        state: AssetState,
        plan: AttemptPlan,
        attempt_profile: ResolvedProfile | None,
    ) -> tuple[float, str | None]:
        """Return ``(estimated_cost_usd, block_reason)`` for a planned attempt."""
        if not self._is_autonomous_qc_retry(shot, kind, state, plan):
            return 0.0, None
        provisional = Attempt(
            number=plan.number,
            strategy=plan.strategy,
            seed=plan.seed,
            prompt="",
            profile_id=attempt_profile.profile_id if attempt_profile is not None else None,
        )
        render_est = self._estimate_attempt_cost(shot, kind, provisional, attempt_profile)
        llm_est = self._projected_qc_llm_cost(shot, kind)
        estimated = round(render_est + llm_est, 6)
        ok, reason = self._can_afford_qc_retry(shot, estimated_cost_usd=estimated)
        return estimated, (None if ok else reason)

    def _can_afford_still_restart(self, shot: Shot) -> bool:
        still_est = self._estimate_projected_kind_cost(
            shot, AssetKind.STILL
        ) + self._projected_qc_llm_cost(shot, AssetKind.STILL)
        video_est = self._estimate_projected_kind_cost(
            shot, AssetKind.VIDEO
        ) + self._projected_qc_llm_cost(shot, AssetKind.VIDEO)
        ok, reason = self._can_afford_qc_retry(
            shot, estimated_cost_usd=round(still_est + video_est, 6)
        )
        if not ok:
            log.warning("%s: skipping automatic still restart (%s)", shot.id, reason)
        return ok

    def _can_afford_fallback_conversion(self, shot: Shot, *, prefer_broll: bool) -> bool:
        if prefer_broll:
            probe_shot = shot.model_copy(
                update={
                    "fallback_from": shot.type,
                    "type": ShotType.BROLL,
                    "character": None,
                    "characters": [],
                    "singers": [],
                    "wardrobe": None,
                    "character_wardrobes": {},
                    "requires_audio_input": False,
                    "image_role": ImageRole.SCENE_STILL,
                    "video_role": VideoRole.ATMOSPHERIC_CUTAWAY,
                    "image_profile": None,
                    "video_profile": None,
                    "still": AssetState(),
                    "video": AssetState(),
                }
            )
            still_est = self._estimate_projected_kind_cost(
                probe_shot, AssetKind.STILL
            ) + self._projected_qc_llm_cost(shot, AssetKind.STILL)
            video_est = self._estimate_projected_kind_cost(
                probe_shot, AssetKind.VIDEO
            ) + self._projected_qc_llm_cost(shot, AssetKind.VIDEO)
            total_est = round(still_est + video_est, 6)
        else:
            probe_shot = shot.model_copy(
                update={
                    "fallback_from": shot.type,
                    "type": ShotType.PERFORMANCE,
                    "singers": [],
                    "requires_audio_input": False,
                    "video_role": VideoRole.MULTI_REF_PERFORMANCE,
                    "video": AssetState(),
                }
            )
            total_est = round(
                self._estimate_projected_kind_cost(probe_shot, AssetKind.VIDEO)
                + self._projected_qc_llm_cost(shot, AssetKind.VIDEO),
                6,
            )
        ok, reason = self._can_afford_qc_retry(shot, estimated_cost_usd=total_est)
        if not ok:
            log.warning("%s: skipping lip-sync fallback (%s)", shot.id, reason)
        return ok

    def _profile_telemetry_tags(
        self, profile: ResolvedProfile | None, profile_id: str = ""
    ) -> tuple[str, str, str]:
        pid = sanitize_enum_token(profile.profile_id if profile is not None else profile_id)
        dialect_id = ""
        model_family = ""
        if profile is not None:
            exts = profile.metadata.extensions or {}
            dialect_id = sanitize_enum_token(
                exts.get("dialect_id") or getattr(profile.metadata, "id", None) or pid
            )
            model_family = sanitize_enum_token(exts.get("model_family") or exts.get("family") or "")
        return pid, dialect_id, model_family

    def _emit_clamps_telemetry(
        self,
        shot: Shot,
        kind: AssetKind,
        resolved: ResolvedShotIntent,
        *,
        profile: ResolvedProfile | None,
        attempt_n: int,
    ) -> None:
        if self._prompt_event_sink is None or not resolved.clamps:
            return
        pid, dialect_id, model_family = self._profile_telemetry_tags(profile)
        modality: Literal["still", "motion"] = "still" if kind is AssetKind.STILL else "motion"
        for clamp in resolved.clamps:
            ev = PromptQualityEvent(
                stage="clamp",
                modality=modality,
                shot_id=sanitize_enum_token(shot.id) or "shot",
                shot_type=shot.type.value,
                profile_id=pid,
                dialect_id=dialect_id,
                model_family=model_family,
                rule_or_check=sanitize_rule_slug(f"{clamp.constraint}:{clamp.axis}"),
                severity="info",
                action_taken="clamped",
                before_value=sanitize_enum_token(clamp.requested),
                after_value=sanitize_enum_token(clamp.clamped_to),
                attempt_n=max(0, attempt_n),
                metadata={"axis": sanitize_enum_token(clamp.axis)},
            )
            emit_prompt_event(self._prompt_event_sink, ev)

    def _emit_qc_retry_telemetry(
        self,
        shot: Shot,
        kind: AssetKind,
        attempt: Attempt,
        *,
        profile: ResolvedProfile | None = None,
        exhausted: bool = False,
    ) -> None:
        if self._prompt_event_sink is None:
            return
        qc = attempt.qc
        if not exhausted and qc is None:
            return
        pid, dialect_id, model_family = self._profile_telemetry_tags(
            profile, profile_id=attempt.profile_id or ""
        )
        modality: Literal["still", "motion"] = "still" if kind is AssetKind.STILL else "motion"
        meta: dict[str, str | int | float | bool] = {
            "strategy": sanitize_enum_token(attempt.strategy.value),
        }
        if shot.type is ShotType.LIPSYNC:
            has_lyrics, _, bucket = compute_vocal_coverage(shot, self._load_analysis_cached())
            meta["has_lyrics"] = has_lyrics
            meta["vocal_coverage_bucket"] = bucket
        current_cum = max(0.0, float(getattr(shot, "qc_retry_cost_usd", 0.0) or 0.0))
        state_lock = getattr(self, "_state_lock", None)
        emitted_map = getattr(self, "_emitted_qc_cost_by_shot", None)
        if state_lock is not None and emitted_map is not None:
            with state_lock:
                prev_cum = emitted_map.get(shot.id, 0.0)
                cost_delta = max(0.0, current_cum - prev_cum)
                if current_cum > prev_cum:
                    emitted_map[shot.id] = current_cum
        else:
            cost_delta = current_cum
        is_first_pass_ok = qc is not None and qc.passed and attempt.number <= 1
        if cost_delta <= 0.0 and not exhausted and not is_first_pass_ok:
            est = self._estimate_attempt_cost(shot, kind, attempt, profile)
            if est > 0.0:
                cost_delta = est
        if exhausted:
            failed = list(qc.failed_checks) if qc is not None else []
            checks = [sanitize_rule_slug(c.name) for c in failed] or ["qc_exhausted"]
            per_check_cost = round(cost_delta / len(checks), 6) if cost_delta > 0.0 else 0.0
            for check_name in checks:
                ev = PromptQualityEvent(
                    stage="qc_retry",
                    modality=modality,
                    shot_id=sanitize_enum_token(shot.id) or "shot",
                    shot_type=shot.type.value,
                    profile_id=pid,
                    dialect_id=dialect_id,
                    model_family=model_family,
                    rule_or_check=check_name,
                    severity="error",
                    action_taken="exhausted",
                    attempt_n=max(0, attempt.number),
                    cost_delta_usd=per_check_cost,
                    metadata=meta,
                )
                emit_prompt_event(self._prompt_event_sink, ev)
            return
        assert qc is not None
        if qc.passed:
            is_first_pass = attempt.number <= 1
            ev = PromptQualityEvent(
                stage="qc_retry",
                modality=modality,
                shot_id=sanitize_enum_token(shot.id) or "shot",
                shot_type=shot.type.value,
                profile_id=pid,
                dialect_id=dialect_id,
                model_family=model_family,
                rule_or_check="first_pass_qc_passed" if is_first_pass else "qc_passed",
                severity="info",
                action_taken="reported" if is_first_pass else "retried_passed",
                attempt_n=max(0, attempt.number),
                cost_delta_usd=round(cost_delta, 6),
                metadata=meta,
            )
            emit_prompt_event(self._prompt_event_sink, ev)
        else:
            checks = [sanitize_rule_slug(c.name) for c in qc.failed_checks] or ["qc_failed"]
            per_check_cost = round(cost_delta / len(checks), 6) if cost_delta > 0.0 else 0.0
            for check_name in checks:
                ev = PromptQualityEvent(
                    stage="qc_retry",
                    modality=modality,
                    shot_id=sanitize_enum_token(shot.id) or "shot",
                    shot_type=shot.type.value,
                    profile_id=pid,
                    dialect_id=dialect_id,
                    model_family=model_family,
                    rule_or_check=check_name,
                    severity="warning",
                    action_taken="retried_failed",
                    attempt_n=max(0, attempt.number),
                    cost_delta_usd=per_check_cost,
                    metadata=meta,
                )
                emit_prompt_event(self._prompt_event_sink, ev)

    def _emit_routing_error(
        self,
        shot: Shot,
        kind: AssetKind,
        exc: BaseException,
        *,
        action_taken: Literal["blocked", "rolled_back"] = "blocked",
        profile_id: str = "",
    ) -> None:
        if self._prompt_event_sink is None:
            return
        code = classify_routing_error(exc)
        ev = PromptQualityEvent(
            stage="routing_error",
            modality="still" if kind is AssetKind.STILL else "motion",
            shot_id=sanitize_enum_token(shot.id) or "shot",
            shot_type=shot.type.value,
            profile_id=sanitize_enum_token(profile_id),
            rule_or_check=code,
            severity="error",
            action_taken=action_taken,
        )
        emit_prompt_event(self._prompt_event_sink, ev)

    def _passes_end_frame_parity(self, shot: Shot, start_path: Path, end_path: Path) -> bool:
        if not self._project.config.video.end_frame_framing_parity_guard:
            return True
        try:
            start_rgb = load_rgb(start_path)
        except Exception:  # noqa: BLE001 — non-image test stubs skip parity check
            return True
        try:
            end_rgb = load_rgb(end_path)
        except Exception as exc:  # noqa: BLE001
            log.warning("Shot %s: unreadable auto end-frame (%s); rejecting.", shot.id, exc)
            return False
        parity = check_end_frame_framing_parity(
            start_rgb, end_rgb,
            locomotion=prompts.is_locomotion_shot(shot), face_analyzer=self._gates.face_analyzer,
        )  # fmt: skip
        if parity.status is CheckStatus.FAILED:
            log.warning("Shot %s: rejected end-frame mismatch (%s); I2V.", shot.id, parity.detail)
        return parity.status is not CheckStatus.FAILED

    def _has_usable_flf2v_workflow(self, shot: Shot) -> bool:
        """True when a policy-allowed video profile for ``shot`` supports ``first_last_frame``."""
        router = self._get_router()
        if router is not None:
            pid = (shot.video_profile_override or "").strip()
            cands = (
                [(pid, router.profiles[pid])] if pid in router.profiles
                else ([] if pid else list(router.profiles.items()))
            )  # fmt: skip
            return any(
                p.capabilities.modality == "video"
                and router.allows(k)
                and "first_last_frame" in p.capabilities.inputs
                and "driving_video" not in p.template.bindings.required
                for k, p in cands
            )
        tpl = self._templates.get("flf2v")
        return tpl is not None and tpl.accepts("end_image")

    def _can_flf2v_static_pin(self, shot: Shot) -> bool:
        r = self._get_router()
        return self._has_usable_flf2v_workflow(shot) and not (
            r is not None and r.effective_requires_audio(shot, AssetKind.VIDEO)
        )

    def _is_static_pin_active(self, shot: Shot) -> bool:
        if not self._can_flf2v_static_pin(shot):
            return False
        cap = self._project.config.video.flf2v_static_pin_max_share
        with self._manifest_lock:
            ov = shot.video.retry_override
            req = shot.flf2v_static_pin or bool(ov and ov.flf2v_static_pin)
            return req and evaluate_flf2v_static_pin(shot, self._manifest, max_share=cap)[0]

    def _maybe_activate_static_pin_on_drift(self, shot: Shot, state: AssetState) -> bool:
        cfg = self._project.config.video
        if not cfg.flf2v_static_pin_on_drift or not self._can_flf2v_static_pin(shot):
            return False
        prior = [
            a for a in state.pass_attempts(after_fallback=shot.fallback_from is not None)
            if a.number > state.strategy_reset_through and a.error is None
        ]  # fmt: skip
        if not prior or not is_camera_or_framing_drift_failure(prior[-1].qc):
            return False
        with self._manifest_lock:
            existing = shot.video.retry_override
            if existing is not None and existing.flf2v_static_pin:
                return True
            cap = cfg.flf2v_static_pin_max_share
            ok, reason = evaluate_flf2v_static_pin(shot, self._manifest, max_share=cap)
            if not ok:
                log.info("%s video: skipping FLF2V static pin on drift (%s)", shot.id, reason)
                return False
            patch = RetryOverride(camera_move=CameraMove.STATIC, flf2v_static_pin=True)
            shot.video.retry_override = existing.merge(patch) if existing is not None else patch
            self._persist_manifest(shot.id)
        log.info("%s video: camera drift on locked-off shot; activating FLF2V static pin.", shot.id)
        return True

    def generate_end_frame(
        self,
        shot: Shot,
        *,
        start_still_attempt: Attempt | None = None,
        client: ComfyClient | None = None,
        force: bool = False,
    ) -> Path | None:
        """Synthesize (or force-overwrite) the FLF2V target end-frame still for ``shot``."""
        attempt = start_still_attempt or shot.still.active_attempt()
        if attempt is None:
            return None
        end_path = self._maybe_generate_end_frame(
            shot, start_still_attempt=attempt, client=client, force=force
        )
        if end_path is not None:
            with self._manifest_lock:
                self._persist_manifest(shot.id)
        return end_path

    def _maybe_generate_end_frame(
        self,
        shot: Shot,
        *,
        start_still_attempt: Attempt,
        client: ComfyClient | None = None,
        force: bool = False,
    ) -> Path | None:
        """Optionally synthesize a target end-pose still for FLF2V-eligible non-lipsync shots."""
        if not self._project.config.video.auto_generate_end_frames:
            return None
        if self._abort_event.is_set() or self._is_caller_cancelled():
            return None
        if (shot.driving_video or "").strip():
            return None
        if not force and (shot.end_frame_path or "").strip():
            return None
        if (
            not force
            and not shot.requires_first_last_frame
            and shot.duration < prompts.MIN_AUTO_FLF2V_SECONDS - 1e-6
        ):
            log.info(
                "Shot %s: skipping auto end-frame generation (duration %.2fs < %.1fs).",
                shot.id,
                shot.duration,
                prompts.MIN_AUTO_FLF2V_SECONDS,
            )
            return None
        high_drift_eligible = (
            self._project.config.video.auto_end_frame_high_drift
            and prompts.is_high_drift_flf2v_candidate(shot)
        )
        if not (
            shot.requires_first_last_frame
            or shot.video_role in (VideoRole.FIRST_LAST_HERO, VideoRole.DANCE_SEQUENCE)
            or high_drift_eligible
        ):
            return None
        router = self._get_router()
        if router is not None:
            if router.effective_requires_audio(shot, AssetKind.VIDEO):
                return None
        elif shot.type is ShotType.LIPSYNC or shot.requires_audio_input:
            return None
        if not self._has_usable_flf2v_workflow(shot):
            return None
        if not start_still_attempt.path:
            return None
        start_path = self._project.path(start_still_attempt.path)
        if not start_path.is_file():
            return None
        repair_profile = self._still_repair_profile(shot)
        repair_template = (
            repair_profile.template
            if repair_profile is not None
            else self._still_repair_template(shot)
        )
        if repair_template is None:
            return None
        try:
            self._budget.consume()
        except BudgetExceeded:
            log.info(
                "Shot %s: skipping auto end-frame generation (generation budget exhausted).",
                shot.id,
            )
            return None

        safe_shot_id = require_safe_id(shot.id, "shot id")
        end_dst = self._project.path(f"assets/stills/{safe_shot_id}_end.png")
        render_dst = (
            self._project.path(f"assets/stills/{safe_shot_id}_end.tmp.png")
            if end_dst.exists()
            else end_dst
        )
        end_notation = (
            repair_profile.prompt_dialect.reference_notation
            if (
                repair_profile is not None
                and repair_profile.prompt_dialect.reference_notation is not None
            )
            else self._project.config.comfy.reference_notation
        )
        end_prompt = prompts.compose_end_frame_prompt(
            self._manifest,
            shot,
            dialect=repair_profile.prompt_dialect if repair_profile is not None else None,
            capabilities=repair_profile.capabilities if repair_profile is not None else None,
            reference_notation=end_notation,
            overlay_hook=getattr(self, "_overlay_hook", None),
        )
        end_attempt = Attempt(
            number=start_still_attempt.number,
            seed=(start_still_attempt.seed + 10_007) % (2**31 - 1) or 1,
            prompt=end_prompt,
            strategy=RetryStrategy.REPAIR_STILL,
            profile_id=repair_profile.profile_id if repair_profile is not None else None,
            rendered_shot_type=shot.type,
        )
        leased_client: ComfyClient | None = None
        lease_handle: AbstractContextManager[ComfyClient] | str | None = None
        if client is None:
            try:
                leased_client, lease_handle = self._acquire_shot_client(
                    profile=repair_profile, shot_id=shot.id, asset_kind=AssetKind.STILL
                )
            except BaseException:
                self._budget.refund()
                raise
        active_client = client if client is not None else leased_client
        exc_info: tuple[Any, Any, Any] = (None, None, None)
        try:
            self._generate_still(
                shot,
                end_attempt,
                render_dst,
                still_refs=[],
                prop_refs=[],
                repair_source=start_path,
                client=active_client,
                profile=repair_profile,
            )
        except ComfyCancelledError:
            self._budget.refund()
            render_dst.unlink(missing_ok=True)
            exc_info = sys.exc_info()
            raise
        except (ComfyJobError, MediaToolError, ConfigError, OSError) as exc:
            log.warning(
                "Shot %s: auto end-frame generation failed (%s); falling back to single-still I2V.",
                shot.id,
                exc,
            )
            render_dst.unlink(missing_ok=True)
            return None
        except BaseException:
            render_dst.unlink(missing_ok=True)
            exc_info = sys.exc_info()
            raise
        finally:
            if leased_client is not None:
                self._release_shot_client(leased_client, lease_handle, exc_info)
        if not render_dst.is_file():
            return None
        if not self._passes_end_frame_parity(shot, start_path, render_dst):
            render_dst.unlink(missing_ok=True)
            return None
        if render_dst != end_dst:
            render_dst.replace(end_dst)
        if not end_dst.is_file():
            return None
        rel_end = self._project.rel(end_dst)
        with self._manifest_lock:
            shot.end_frame_path = rel_end
            shot.requires_first_last_frame = True
        log.info("Shot %s: synthesized FLF2V end-frame still at %s", shot.id, rel_end)
        return end_dst

    def _complete_passed_attempt(
        self,
        shot: Shot,
        kind: AssetKind,
        state: AssetState,
        attempt: Attempt,
        *,
        client: ComfyClient | None = None,
    ) -> None:
        with self._manifest_lock:
            state.status = AssetStatus.PASSED
            state.selected_attempt = attempt.number
            state.exhausted_reason = None
            state.model_limit = None
            state.suggested_rescue = None
            self._persist_manifest(shot.id)
        if kind is AssetKind.STILL:
            end_path = self._maybe_generate_end_frame(
                shot,
                start_still_attempt=attempt,
                client=client,
                force=self._force_end_frame,
            )
            if end_path is not None:
                with self._manifest_lock:
                    self._persist_manifest(shot.id)
        self._emit(
            RunEvent(
                "asset_passed",
                asset=kind.value,
                shot_id=shot.id,
                attempt=attempt.number,
            )
        )

    def _run_asset(
        self,
        shot: Shot,
        kind: AssetKind,
        *,
        client: ComfyClient | None = None,
        defer_continue_fallback: bool = False,
    ) -> bool:
        """Process one shot sequentially. Returns True only if CONTINUE handoff needs fallback."""
        if self._is_caller_cancelled():
            self._set_abort()
            raise ComfyCancelledError("Run cancelled.")
        if self._abort_event.is_set():
            return False
        state = shot.asset(kind)
        if (
            shot.continuity is ContinuityMode.CONTINUE
            and shot.still.status is AssetStatus.PENDING
            and shot.still.pending_strategy is None
        ):
            # A one-take continuation's still is the previous clip's last played frame. The video
            # phase takes it as well, for stills an earlier still-only run had to defer.
            settled = self._take_handoff_still(shot, shot.still)
            if kind is AssetKind.STILL and settled:
                return False
            if kind is AssetKind.VIDEO and not settled and defer_continue_fallback:
                return True
        if kind is AssetKind.VIDEO and shot.still.status is not AssetStatus.PASSED:
            if (
                shot.still.status is AssetStatus.PENDING
                and shot.still_restarts > 0
                and shot.review.decision is not ReviewDecision.REJECTED
                and self._can_restart_still(shot)
                and not self._still_restart_blocked(shot)
            ):
                is_profile_aware_client = isinstance(
                    self._comfy_provider, (ProfileAwareComfyProvider, ShotAwareComfyProvider)
                )
                self._run_asset(
                    shot,
                    AssetKind.STILL,
                    client=None if is_profile_aware_client else client,
                )
            if shot.still.status is not AssetStatus.PASSED and not (
                self._restore_prior_passing_still(shot)
            ):
                self._settle_blocked_still_restart(shot)
            if shot.still.status is not AssetStatus.PASSED:
                # Never spend video time on a still that has not passed QC or been accepted.
                log.info("%s: still is %s; skipping video", shot.id, shot.still.status.value)
                return False
        is_profile_aware = isinstance(
            self._comfy_provider, (ProfileAwareComfyProvider, ShotAwareComfyProvider)
        )
        active_client: ComfyClient | None = None if is_profile_aware else client
        lease_handle: AbstractContextManager[ComfyClient] | str | None = None
        leased_profile_id: str | None = None
        exc_info: tuple[Any, Any, Any] = (None, None, None)
        attempts_this_call = 0
        run_start_num = max((a.number for a in state.attempts), default=0)
        try:
            while state.status is AssetStatus.PENDING:
                if self._is_caller_cancelled():
                    self._set_abort()
                    raise ComfyCancelledError("Run cancelled.")
                if self._abort_event.is_set():
                    break
                model_limit = self._detect_model_limit(shot, kind, state)
                if model_limit is not None:
                    self._mark_exhausted(shot, kind, state, model_limit=model_limit)
                    break
                if (
                    self._asset_attempts_exhausted(
                        shot, kind, state, run_start_attempt=run_start_num
                    )
                    or self._should_bail_out_plateau(
                        shot, kind, state, attempts_in_run=attempts_this_call
                    )
                    or self._escalation_chain_exhausted(shot, kind, state)
                ):
                    if kind is AssetKind.VIDEO and self._keep_vision_passing_singing_take(
                        shot, state
                    ):
                        break
                    if kind is AssetKind.VIDEO:
                        if (
                            is_profile_aware
                            and lease_handle is not None
                            and active_client is not None
                        ):
                            self._release_shot_client(active_client, lease_handle)
                            active_client = None
                            lease_handle = None
                            leased_profile_id = None
                        if self._fall_back_from_lipsync(
                            shot, state, client=None if is_profile_aware else active_client
                        ):
                            attempts_this_call = 0
                            continue
                    inferred_limit = self._infer_exhausted_model_limit(shot, kind, state)
                    self._mark_exhausted(
                        shot,
                        kind,
                        state,
                        model_limit=inferred_limit,
                        suggest_rescue=(
                            kind is AssetKind.VIDEO and self._has_evaluated_failed_clip(shot, state)
                        ),
                    )
                    break
                can_repair = (
                    kind is AssetKind.STILL and self._still_repair_template(shot) is not None
                )
                if kind is AssetKind.VIDEO:
                    self._maybe_activate_static_pin_on_drift(shot, state)
                current_profile = self._resolve_profile(
                    shot, kind, apply_legacy_lipsync_rescue=False
                )
                available_escalation = self._available_escalation(shot, kind, current_profile)
                preview_plan = self._preview_plan(
                    shot,
                    kind,
                    can_repair=can_repair,
                    available_escalation=available_escalation,
                )
                attempt_profile = self._profile_for_plan(shot, kind, preview_plan, current_profile)
                estimated_cost, cost_block = self._qc_cost_budget_check(
                    shot, kind, state, preview_plan, attempt_profile
                )
                if cost_block is not None:
                    log.warning(
                        "%s %s: %s; stopping retries and keeping best attempt",
                        shot.id,
                        kind.value,
                        cost_block,
                    )
                    if kind is AssetKind.VIDEO and self._keep_vision_passing_singing_take(
                        shot, state, suggest_rescue=False
                    ):
                        break
                    self._mark_exhausted(shot, kind, state, qc_cost_limit=True)
                    break
                generations_used = self._budget.consume()
                budget_refunded = False
                try:
                    plan = self._prepare_plan(
                        shot,
                        kind,
                        can_repair=can_repair,
                        available_escalation=available_escalation,
                        estimated_cost_usd=estimated_cost,
                        capabilities=(
                            attempt_profile.capabilities if attempt_profile is not None else None
                        ),
                    )
                    if kind is AssetKind.VIDEO and plan.restart_still:
                        if self._trigger_retry_still_restart(shot, state, plan.restart_note):
                            self._budget.refund()
                            budget_refunded = True
                            if (
                                is_profile_aware
                                and lease_handle is not None
                                and active_client is not None
                            ):
                                self._release_shot_client(active_client, lease_handle)
                                active_client = None
                                lease_handle = None
                                leased_profile_id = None
                            self._run_asset(
                                shot,
                                AssetKind.STILL,
                                client=None if is_profile_aware else active_client,
                            )
                            if shot.still.status is not AssetStatus.PASSED:
                                break
                            attempts_this_call = 0
                            continue
                        plan = AttemptPlan(
                            number=plan.number,
                            strategy=RetryStrategy.NEW_SEED,
                            seed=plan.seed,
                        )
                    attempt_profile = self._profile_for_plan(shot, kind, plan, current_profile)
                except BaseException:
                    if not budget_refunded:
                        self._budget.refund()
                    raise
                desired_pid = attempt_profile.profile_id if attempt_profile is not None else None
                if active_client is None or (
                    is_profile_aware
                    and desired_pid is not None
                    and leased_profile_id != desired_pid
                ):
                    if lease_handle is not None and active_client is not None:
                        self._release_shot_client(active_client, lease_handle)
                        active_client = None
                        lease_handle = None
                        leased_profile_id = None
                    try:
                        active_client, lease_handle = self._acquire_shot_client(
                            profile=attempt_profile, shot_id=shot.id, asset_kind=kind
                        )
                        leased_profile_id = desired_pid
                    except BaseException:
                        self._budget.refund()
                        raise
                with self._manifest_lock:
                    shot.review = Review()  # any earlier review no longer describes this shot
                try:
                    self._emit(
                        RunEvent(
                            "attempt_started",
                            asset=kind.value,
                            shot_id=shot.id,
                            attempt=plan.number,
                            strategy=plan.strategy.value,
                            generations_used=generations_used,
                        )
                    )
                except BaseException:
                    # An observer that stops the run here (MCP cooperative cancel raises on
                    # attempt_started) does so before anything is queued on the GPU, so the
                    # reserved slot was never spent.
                    self._budget.refund()
                    raise
                try:
                    prev_attempt, repair_instruction, has_explicit_instruction = (
                        self._resolve_prev_attempt(shot, kind, plan)
                    )
                    prepared = self._prepare_attempt_render(
                        shot,
                        kind,
                        plan,
                        previous_attempt=prev_attempt,
                        repair_instruction=repair_instruction,
                        has_explicit_instruction=has_explicit_instruction,
                    )
                    self._render_prepared_attempt(prepared, client=active_client, sequential=True)
                except ComfyCancelledError:
                    self._budget.refund()
                    raise
                self._evaluate_prepared_attempt(prepared)
                attempt = prepared.attempt
                if attempt.error is None:
                    if self._needs_skin_fix(prepared):
                        if (
                            is_profile_aware
                            and lease_handle is not None
                            and active_client is not None
                        ):
                            self._release_shot_client(active_client, lease_handle)
                            active_client = None
                            lease_handle = None
                            leased_profile_id = None
                        try:
                            self._maybe_apply_skin_fix(
                                shot,
                                attempt,
                                prepared.destination,
                                client=None if is_profile_aware else active_client,
                                sequential=True,
                            )
                        except ComfyCancelledError:
                            self._apply_anti_regression_and_record(prepared)
                            if attempt.qc is not None and attempt.qc.passed:
                                self._complete_passed_attempt(shot, kind, state, attempt)
                            raise
                    if kind is AssetKind.VIDEO and attempt.qc is not None:
                        attempt.sync_delay_seconds = self._extract_sync_delay(shot, attempt.qc)
                        if (
                            attempt.qc.passed
                            and shot.type is not ShotType.LIPSYNC
                            and shot.continuity is not ContinuityMode.CONTINUE
                        ):
                            attempt.optimal_in_offset = self._select_optimal_in_offset(
                                shot, prepared.destination
                            )
                self._apply_anti_regression_and_record(prepared)
                attempts_this_call += 1
                if attempt.qc is not None and attempt.qc.passed:
                    # Smart Cutaway Rescue: if lip-sync correlation is critically low on an
                    # advisory pass and smart_cutaway_rescue is enabled, convert to a b-roll
                    # cutaway instead of keeping a poor mouth-sync clip
                    # (inspired by VisualFrisson/ComfyUI-OneShotMV).
                    if kind is AssetKind.VIDEO and self._should_rescue_weak_lipsync(shot, attempt):
                        if (
                            is_profile_aware
                            and lease_handle is not None
                            and active_client is not None
                        ):
                            self._release_shot_client(active_client, lease_handle)
                            active_client = None
                            lease_handle = None
                            leased_profile_id = None
                        if self._convert_lipsync_to_broll(
                            shot, state, client=None if is_profile_aware else active_client
                        ):
                            attempts_this_call = 0
                            continue
                    self._complete_passed_attempt(
                        shot,
                        kind,
                        state,
                        attempt,
                        client=None if is_profile_aware else active_client,
                    )
                else:
                    with self._manifest_lock:
                        self._persist_manifest(shot.id)
                    if (
                        kind is AssetKind.VIDEO
                        and not self._abort_event.is_set()
                        and self._maybe_restart_still_on_character_fail(shot, state, attempt)
                    ):
                        if (
                            is_profile_aware
                            and lease_handle is not None
                            and active_client is not None
                        ):
                            self._release_shot_client(active_client, lease_handle)
                            active_client = None
                            lease_handle = None
                            leased_profile_id = None
                        self._run_asset(
                            shot,
                            AssetKind.STILL,
                            client=None if is_profile_aware else active_client,
                        )
                        if shot.still.status is not AssetStatus.PASSED:
                            break
                        continue
                    if _is_approved_frame1_only_failure(shot, kind, attempt):
                        log.info(
                            "%s %s: failed solely on a defect inherited from reviewer-approved "
                            "Frame 1; skipping futile video retries.",
                            shot.id,
                            kind.value,
                        )
                        self._mark_exhausted(shot, kind, state, approved_frame1_defect=True)
                        break
                model_limit = self._detect_model_limit(shot, kind, state)
                if model_limit is not None:
                    self._mark_exhausted(shot, kind, state, model_limit=model_limit)
                    break
                if self._stop_on_unverifiable_vision(shot, kind, state, attempt):
                    break
                if self._escalation_chain_exhausted(shot, kind, state):
                    self._mark_exhausted(shot, kind, state)
                    break
                if self._same_error_twice(state, attempt):
                    # A different seed or prompt cannot fix a missing model or a dead network,
                    # so stop here and leave the shot pending for the next run.
                    with self._manifest_lock:
                        state.clear_pending_overrides()
                    log.error(
                        "%s %s: the same error twice in a row, so more attempts would not help. "
                        "Fix it and run again: %s",
                        shot.id,
                        kind.value,
                        attempt.error,
                    )
                    if kind is AssetKind.STILL:
                        self._restore_prior_passing_still(shot)
                    break
        except ComfyCancelledError:
            self._set_abort()
            exc_info = sys.exc_info()
            raise
        except BaseException:
            exc_info = sys.exc_info()
            raise
        finally:
            if active_client is not None and lease_handle is not None:
                self._release_shot_client(active_client, lease_handle, exc_info)
        return False

    def _prepare_attempt_render(
        self,
        shot: Shot,
        kind: AssetKind,
        plan: AttemptPlan,
        *,
        previous_attempt: Attempt | None = None,
        repair_instruction: str | None = None,
        has_explicit_instruction: bool = False,
    ) -> _PreparedAttempt:
        state = shot.asset(kind)
        router = self._get_router()
        profile = self._resolve_profile(shot, kind, target_profile_override=plan.target_profile_id)
        if kind is AssetKind.STILL and plan.strategy is RetryStrategy.REPAIR_STILL:
            repair_profile = self._still_repair_profile(shot)
            if repair_profile is not None:
                profile = repair_profile
        notation = (
            profile.prompt_dialect.reference_notation
            if (profile is not None and profile.prompt_dialect.reference_notation is not None)
            else self._project.config.comfy.reference_notation
        )
        max_chars = (
            profile.prompt_dialect.max_prompt_chars
            if (profile is not None and profile.prompt_dialect.max_prompt_chars is not None)
            else self._project.config.comfy.max_prompt_chars
        )
        base_dialect = profile.prompt_dialect if profile is not None else None
        effective_dialect = (
            base_dialect.model_copy(update={"max_prompt_chars": max_chars})
            if (
                base_dialect is not None
                and max_chars is not None
                and base_dialect.max_prompt_chars is None
            )
            else (
                PromptDialectSpec(max_prompt_chars=max_chars)
                if (base_dialect is None and max_chars is not None)
                else base_dialect
            )
        )
        capabilities = profile.capabilities if profile is not None else None
        still_refs: list[tuple[str, str, Path]] = []
        still_targets: set[tuple[str, str]] = set()
        video_refs: list[tuple[str, str, Path]] = []
        video_targets: set[tuple[str, str]] = set()
        video_spot_plate: Path | None = None
        video_grade_ref: Path | None = None
        video_char_ref_videos: list[tuple[str, str, Path, bool]] = []
        video_driving: Path | None = None
        video_context_source: tuple[Shot, Path, int] | None = None

        # Step 2 (pre-binding): resolve post-profile intent so reference binding obeys clamps.
        lipsync_widest = self._project.config.planning.lipsync_widest_framing
        suppressed_prop_ids = (
            tuple(sorted(self._suppressed_prop_ids_from_prior_failures(shot)))
            if kind is AssetKind.STILL
            else ()
        )
        pre_onset_sec, sustained_vowel = self._shot_vocal_timing_context(shot)
        pre_ctx = ResolveContext(
            capabilities=capabilities,
            dialect=effective_dialect,
            pin_character_details=self._project.config.planning.pin_character_details,
            lipsync_widest_framing=lipsync_widest,
            extra_learned_rules=self._project.config.planning.learned_rules,
            suppressed_prop_ids=suppressed_prop_ids,
            pre_onset_silence_seconds=pre_onset_sec,
            sustained_vowel=sustained_vowel,
            content_safety_checker=self._content_safety_checker,
        )
        resolved_pre = resolve_shot_intent(
            self._manifest,
            shot,
            kind=kind,
            overlay_hook=getattr(self, "_overlay_hook", None),
            context=pre_ctx,
        )
        prop_refs = self._prop_paths(
            shot,
            suppress_retry_conflicts=(kind is AssetKind.STILL),
            resolved=resolved_pre,
            kind=kind,
        )
        active_prop_ids = self._active_prop_ids(
            shot,
            resolved=resolved_pre,
            suppress_retry_conflicts=(kind is AssetKind.STILL),
            kind=kind,
        )
        compiled: CompiledAttempt | None = None
        repair_source: Path | None = None
        if kind is AssetKind.STILL:
            repair_tpl = (
                (profile.template if profile is not None else self._still_repair_template(shot))
                if plan.strategy is RetryStrategy.REPAIR_STILL
                else None
            )
            if (
                plan.strategy is RetryStrategy.REPAIR_STILL
                and previous_attempt is not None
                and previous_attempt.path
                and repair_tpl is not None
            ):
                candidate = self._project.path(previous_attempt.path)
                if candidate.is_file():
                    repair_source = candidate
            if repair_source is not None and repair_tpl is not None:
                repair_plate = self._plate_for(shot, template=repair_tpl, resolved=resolved_pre)
                repair_excluded_targets: set[tuple[str, str]] = set()
                raw_mask_pre = shot.still.param_overrides.get("repair_mask")
                raw_markup_pre = shot.still.param_overrides.get("repair_markup")
                if (
                    isinstance(raw_mask_pre, str)
                    and raw_mask_pre
                    and repair_tpl.accepts("mask_image")
                ):
                    with suppress(ConfigError):
                        if self._project.path(raw_mask_pre).is_file():
                            repair_excluded_targets.update(
                                self._targets_for_params(repair_tpl, ("mask_image",))
                            )
                repair_markup_autogrow_path: Path | None = None
                if (
                    isinstance(raw_markup_pre, str)
                    and raw_markup_pre
                    and repair_tpl.accepts("markup_image")
                ):
                    with suppress(ConfigError):
                        markup_cand = self._project.path(raw_markup_pre)
                        if markup_cand.is_file():
                            if "markup_image" in repair_tpl.autogrow_image_slot_index():
                                repair_markup_autogrow_path = markup_cand
                            else:
                                repair_excluded_targets.update(
                                    self._targets_for_params(repair_tpl, ("markup_image",))
                                )
                still_refs, bound_prop_names = self._repair_reference_paths(
                    shot,
                    repair_tpl,
                    repair_source,
                    plate=repair_plate,
                    prop_refs=prop_refs,
                    resolved=resolved_pre,
                    extra_used_targets=repair_excluded_targets,
                    markup_ref=repair_markup_autogrow_path,
                )
                repair_bound_roles = [role for _, role, _ in still_refs]
                humanized_prop_names = (
                    prompts._humanize_bound_prop_names(self._manifest, bound_prop_names)
                    if bound_prop_names
                    else None
                )
                compiled = render_compiled_attempt(
                    self._manifest,
                    shot,
                    resolved_pre,
                    kind=AssetKind.STILL,
                    bound_ref_roles=repair_bound_roles,
                    bound_prop_ids=active_prop_ids,
                    bound_prop_names=humanized_prop_names,
                    dialect=effective_dialect,
                    capabilities=capabilities,
                    reference_notation=notation,
                    prompt_cue=self._project.config.comfy.still_prompt_cue,
                    extra_negative_terms=self._still_extra_negative_terms(shot, resolved_pre),
                    pre_onset_silence_min_seconds=(
                        self._project.config.qc.image.lipsync_still_pre_onset_silence_min_seconds
                    ),
                )
                cleaned_instruction = (repair_instruction or "").strip()
                if cleaned_instruction:
                    filtered_instr = _filter_repair_directives([cleaned_instruction], compiled)
                    eff_instr = filtered_instr[0] if filtered_instr else cleaned_instruction
                    base_prompt = (
                        "Keep the exact composition, framing, lighting, pose, and character "
                        "identity from the input image. Apply ONLY this edit: "
                        f"{eff_instr}"
                    )
                elif (
                    previous_attempt is not None
                    and previous_attempt.qc is not None
                    and (previous_attempt.qc.issues or not previous_attempt.qc.passed)
                ):
                    deduped_hints = _filter_repair_directives(
                        _dedup_repair_phrases(previous_attempt.qc.fix_hints),
                        compiled,
                    )
                    if deduped_hints:
                        if len(deduped_hints) == 1:
                            hints_text = deduped_hints[0]
                        else:
                            hints_text = " ".join(
                                h if h.endswith((".", "!", "?")) else f"{h}." for h in deduped_hints
                            )
                        # Always use affirmative fix_hints alone when available so negative
                        # "X instead of Y" issue descriptions do not pollute positive-only edits.
                        base_prompt = (
                            "Keep the exact composition, framing, lighting, pose, and character "
                            f"identity from the input image. Apply ONLY this edit: {hints_text}"
                        ).strip()
                    else:
                        deduped_issues = _filter_repair_directives(
                            _dedup_repair_phrases(previous_attempt.qc.issues),
                            compiled,
                        )
                        issues_text = "; ".join(deduped_issues) or "visual defects"
                        base_prompt = (
                            "Keep the exact composition, framing, lighting, pose, and character "
                            f"identity from the input image. Fix ONLY these defects: {issues_text}."
                        ).strip()
                else:
                    base_prompt = (
                        "Keep the exact composition, framing, lighting, pose, and character "
                        "identity from the input image. Refine image quality and fix any subtle "
                        "visual artifacts."
                    )
                visible_repair_chars = [c for _, c, _ in self._manifest.visible_characters(shot)][
                    :MAX_SIMULTANEOUS_MEMBERS
                ]
                lead_repair_char = (
                    visible_repair_chars[0]
                    if visible_repair_chars
                    else self._manifest.shot_character(shot)
                )
                repair_fallback_wardrobe = prompts.uses_fallback_wardrobe_sheet(
                    lead_repair_char, shot.wardrobe
                )

                def _build_repair_legend(
                    active_refs: list[tuple[str, str, Path]],
                    active_props: dict[str, str],
                ) -> str:
                    if len(active_refs) <= 1:
                        return ""
                    roles = [role for _, role, _ in active_refs]
                    h_props = (
                        prompts._humanize_bound_prop_names(self._manifest, active_props)
                        if active_props
                        else None
                    )
                    return render_reference_legend(
                        roles,
                        bound_prop_names=h_props,
                        notation=notation,
                        fallback_wardrobe=repair_fallback_wardrobe,
                        shows_performers=shot.type.shows_singer,
                        characters=visible_repair_chars,
                        plate_attached=any(r == "set_image" for r in roles),
                    )

                def _join_repair_prompt(directive: str, legend: str) -> str:
                    if not legend:
                        return directive.strip()
                    sep = "" if directive.endswith((".", "!", "?")) else "."
                    end_p = "" if legend.endswith((".", "!", "?")) else "."
                    return f"{directive}{sep} {legend}{end_p}".strip()

                def _drop_priority_key(item: tuple[str, str, Path]) -> tuple[int, int]:
                    """Drop order for max_chars: faces -> props -> set -> trailing chars."""
                    _p, role, _path = item
                    if role in ("repair_source", "markup_image"):
                        return (0, 0)
                    if role == "reference_face" or role.endswith("_face"):
                        return (4, 0)
                    if role == "prop_image" or role.startswith("prop_image_"):
                        return (3, 0)
                    if role == "set_image":
                        return (2, 0)
                    if role.startswith("reference_image_"):
                        tail = role.removeprefix("reference_image_")
                        return (1, int(tail) if tail.isdigit() else 99)
                    return (1, 0)

                ref_legend = _build_repair_legend(still_refs, bound_prop_names)
                prompt = _join_repair_prompt(base_prompt, ref_legend)
                if max_chars is not None and len(prompt) > max_chars:
                    # Reserve space for the edit directive and full reference legend so
                    # @imageN / Picture N indices stay strictly 1:1 with uploaded slots.
                    min_directive_budget = min(len(base_prompt), max(48, max_chars // 2))
                    fitted = False
                    while len(still_refs) > 1 and ref_legend:
                        avail_directive = max_chars - len(ref_legend) - 3
                        if avail_directive >= min_directive_budget:
                            trimmed_base = prompts.fit_prompt_budget(base_prompt, avail_directive)
                            candidate_prompt = _join_repair_prompt(trimmed_base, ref_legend)
                            if len(candidate_prompt) <= max_chars:
                                prompt = candidate_prompt
                                fitted = True
                                break
                        # Drop the lowest-priority optional ref (faces -> props -> set -> chars).
                        droppable = [
                            (idx, item)
                            for idx, item in enumerate(still_refs)
                            if item[1] not in ("repair_source", "markup_image")
                        ]
                        if not droppable:
                            break
                        drop_idx, dropped_item = max(
                            droppable, key=lambda pair: (_drop_priority_key(pair[1]), pair[0])
                        )
                        still_refs = [
                            item for idx, item in enumerate(still_refs) if idx != drop_idx
                        ]
                        bound_prop_names.pop(dropped_item[1], None)
                        ref_legend = _build_repair_legend(still_refs, bound_prop_names)
                    if not fitted:
                        # Always rebuild from the post-drop ref_legend (never the stale pre-loop
                        # prompt) so remaining non-droppable refs (e.g. markup_image) stay synced.
                        if ref_legend and max_chars - len(ref_legend) - 3 >= 24:
                            trimmed_base = prompts.fit_prompt_budget(
                                base_prompt, max_chars - len(ref_legend) - 3
                            )
                            candidate_prompt = _join_repair_prompt(trimmed_base, ref_legend)
                            if len(candidate_prompt) <= max_chars:
                                prompt = candidate_prompt
                                fitted = True
                        if not fitted:
                            prompt = prompts.fit_prompt_budget(
                                _join_repair_prompt(base_prompt, ref_legend), max_chars
                            )
                if self._content_safety_checker is not None:
                    self._content_safety_checker(prompt)
                repair_bound_roles = [role for _, role, _ in still_refs]
                prop_slots = set(self._prop_slot_names(repair_tpl))
                still_targets = self._targets_for_params(
                    repair_tpl,
                    (param for param, _, _ in still_refs if param not in prop_slots),
                )
                compiled = compiled.model_copy(
                    update={"generator_prompt": prompt, "bound_ref_roles": repair_bound_roles}
                )
            else:
                still_tpl = (
                    profile.template
                    if profile is not None
                    else self._legacy_still_template(shot, prop_refs)
                )
                is_tight_insert = self._is_tight_object_insert(shot, resolved=resolved_pre)
                plate = self._plate_for(shot, template=still_tpl, resolved=resolved_pre)
                still_refs = self._still_reference_paths(
                    shot, plate, template=still_tpl, resolved=resolved_pre, prop_refs=prop_refs
                )
                anchors_enforced = self._project.config.routing.enforce_approved_anchors or bool(
                    shot.anchor_asset_ids
                )
                if (
                    not anchors_enforced
                    and shot.continuity is ContinuityMode.REFRAME
                    and still_tpl.accepts("previous_frame")
                ):
                    handoff = self._previous_handoff_frame(shot)
                    if handoff is not None:
                        still_refs = [*still_refs, ("previous_frame", "previous_frame", handoff)]
                still_targets = self._targets_for_params(
                    still_tpl, (param for param, _, _ in still_refs)
                )
                bound_props, bound_prop_names = self._collect_prop_refs(
                    still_tpl, prop_refs, used_targets=still_targets
                )
                # Always preserve workflow binding slot order so Picture 1 / @image1 matches
                # slot 1 in the rendered graph (never invert prop_image ahead of reference_image).
                if bound_props:
                    still_refs = [*still_refs, *bound_props]
                sketch_binding = self._sketch_binding(shot, still_tpl, still_refs)
                if sketch_binding is not None:
                    still_refs = [*still_refs, sketch_binding]
                    still_targets.update(self._targets_for_params(still_tpl, (sketch_binding[0],)))
                still_all_targets = still_targets | self._targets_for_params(
                    still_tpl, (p for p, _, _ in bound_props)
                )
                still_spot_plate = (
                    None
                    if is_tight_insert
                    else self._spot_plate_for(
                        shot,
                        still_tpl,
                        used_targets=still_all_targets,
                        resolved=resolved_pre,
                    )
                )
                if still_spot_plate is not None:
                    still_refs = [
                        *still_refs,
                        ("set_spot_image", "set_spot_image", still_spot_plate),
                    ]
                    spot_targets = self._targets_for_params(still_tpl, ("set_spot_image",))
                    still_targets.update(spot_targets)
                    still_all_targets.update(spot_targets)
                lighting_anchor = self._preceding_lighting_anchor_for(
                    shot,
                    still_tpl,
                    used_targets=still_all_targets,
                    existing_paths=[path for _, _, path in still_refs],
                )
                if lighting_anchor is not None:
                    still_refs = [*still_refs, lighting_anchor]
                    still_targets.update(self._targets_for_params(still_tpl, (lighting_anchor[0],)))
                # Align prompt role order with the workflow graph's compacted autogrow
                # ``images.image*`` slot indices so Picture 1..N never scrambles on 2-3 char
                # shots with set plates or props.
                still_refs = still_tpl.order_reference_triples(still_refs)
                bound_ref_roles = [role for _, role, _ in still_refs]
                plate_attached = any(role == "set_image" for _, role, _ in still_refs)
                ref_attached = has_character_ref(bound_ref_roles)
                still_ctx = ResolveContext(
                    capabilities=capabilities,
                    dialect=effective_dialect,
                    plate_attached=plate_attached,
                    props_attached=bool(bound_props),
                    reference_attached=ref_attached,
                    pin_character_details=self._project.config.planning.pin_character_details,
                    lipsync_widest_framing=lipsync_widest,
                    extra_learned_rules=self._project.config.planning.learned_rules,
                    suppressed_prop_ids=suppressed_prop_ids,
                    pre_onset_silence_seconds=pre_onset_sec,
                    sustained_vowel=sustained_vowel,
                    content_safety_checker=self._content_safety_checker,
                )
                resolved_still = resolve_shot_intent(
                    self._manifest,
                    shot,
                    kind=AssetKind.STILL,
                    overlay_hook=getattr(self, "_overlay_hook", None),
                    context=still_ctx,
                )
                self._emit_clamps_telemetry(
                    shot,
                    AssetKind.STILL,
                    resolved_still,
                    profile=profile,
                    attempt_n=plan.number,
                )
                lead_char = self._manifest.shot_character(shot) if shot.type.shows_singer else None
                fallback_wardrobe = bool(
                    lead_char is not None
                    and prompts.uses_fallback_wardrobe_sheet(lead_char, shot.wardrobe)
                )
                sketch_guidance_text = self._sketch_guidance_for(shot, sketch_binding) or ""
                if sketch_guidance_text and self._content_safety_checker is not None:
                    self._content_safety_checker(sketch_guidance_text)
                compiled = render_compiled_attempt(
                    self._manifest,
                    shot,
                    resolved_still,
                    kind=AssetKind.STILL,
                    bound_ref_roles=bound_ref_roles,
                    bound_prop_ids=active_prop_ids,
                    bound_prop_names=bound_prop_names or None,
                    dialect=effective_dialect,
                    capabilities=capabilities,
                    reference_notation=notation,
                    fallback_wardrobe=fallback_wardrobe,
                    sketch_guidance=sketch_guidance_text,
                    prompt_cue=self._project.config.comfy.still_prompt_cue,
                    extra_negative_terms=self._still_extra_negative_terms(shot, resolved_still),
                    pre_onset_silence_min_seconds=(
                        self._project.config.qc.image.lipsync_still_pre_onset_silence_min_seconds
                    ),
                )
                prompt = compiled.generator_prompt
        else:
            video_template = profile.template if profile is not None else self._video_template(shot)
            effective_requires_audio = (
                router.effective_requires_audio(shot, AssetKind.VIDEO)
                if router is not None
                else (shot.type is ShotType.LIPSYNC or shot.requires_audio_input)
            )
            video_context_source = self._context_video_source(shot, video_template)
            video_refs = self._video_reference_paths(
                shot,
                video_template,
                drop_wide_set_image=video_context_source is not None,
                resolved=resolved_pre,
                prop_refs=prop_refs,
            )
            video_targets = self._targets_for_params(
                video_template, ("image", *(param for param, _, _ in video_refs))
            )
            bound_props, bound_prop_names = self._collect_prop_refs(
                video_template,
                prop_refs,
                exclude_param="image",
                used_targets=video_targets,
            )
            if bound_props:
                # Preserve workflow slot order (lead > set > secondaries > props > draft_grid_image)
                # so reference indices in the motion prompt match actual bound video graph slots.
                grid_idx = next(
                    (i for i, (_, role, _) in enumerate(video_refs) if role == "draft_grid_image"),
                    len(video_refs),
                )
                video_refs = [
                    *video_refs[:grid_idx],
                    *bound_props,
                    *video_refs[grid_idx:],
                ]
            video_all_targets = video_targets | self._targets_for_params(
                video_template, (p for p, _, _ in bound_props)
            )
            video_spot_plate = self._spot_plate_for(
                shot,
                video_template,
                exclude_param="image",
                used_targets=video_all_targets,
                resolved=resolved_pre,
            )
            if video_spot_plate is not None:
                spot_targets = self._targets_for_params(video_template, ("set_spot_image",))
                video_targets.update(spot_targets)
                video_all_targets.update(spot_targets)
            video_grade_ref = self._grade_ref_for(
                video_template, exclude_param="image", used_targets=video_all_targets
            )
            if video_grade_ref is not None:
                grade_targets = self._targets_for_params(video_template, ("grade_ref_image",))
                video_targets.update(grade_targets)
                video_all_targets.update(grade_targets)
            video_char_ref_videos = self._collect_character_ref_videos(
                shot, video_template, effective_requires_audio=effective_requires_audio
            )
            video_refs = video_template.order_reference_triples(video_refs)
            video_role_triples = list(video_refs)
            if video_spot_plate is not None:
                video_role_triples.append(("set_spot_image", "set_spot_image", video_spot_plate))
            if video_grade_ref is not None:
                video_role_triples.append(("grade_ref_image", "grade_ref_image", video_grade_ref))
            video_ref_roles: list[str] = [
                role for _, role, _ in video_template.order_reference_triples(video_role_triples)
            ]
            previz = self._previz_for(shot, video_template)
            if previz is not None:
                video_ref_roles.append("previz_video")
            video_driving = self._driving_video_for(shot, video_template)
            if video_driving is not None:
                video_ref_roles.append("driving_video")
            if video_context_source is not None:
                video_ref_roles.append("context_video")
            uses_audio_video = self._video_uses_audio_video(
                shot, video_template, effective_requires_audio=effective_requires_audio
            )
            profile_supports_cuts = (
                profile.capabilities.supports_internal_cuts if profile is not None else False
            )
            if (
                profile_supports_cuts
                and shot.internal_cuts
                and shot.type is not ShotType.LIPSYNC
                and not shot.singers
            ):
                shot.allow_cuts = True
            video_ctx = ResolveContext(
                capabilities=capabilities,
                dialect=effective_dialect,
                reference_attached=(
                    has_character_ref(video_ref_roles) or bool(video_char_ref_videos)
                ),
                pin_character_details=self._project.config.planning.pin_character_details,
                lipsync_widest_framing=lipsync_widest,
                extra_learned_rules=self._project.config.planning.learned_rules,
                pre_onset_silence_seconds=pre_onset_sec,
                sustained_vowel=sustained_vowel,
                content_safety_checker=self._content_safety_checker,
            )
            resolved_motion = resolve_shot_intent(
                self._manifest,
                shot,
                kind=AssetKind.VIDEO,
                overlay_hook=getattr(self, "_overlay_hook", None),
                context=video_ctx,
            )
            self._emit_clamps_telemetry(
                shot,
                AssetKind.VIDEO,
                resolved_motion,
                profile=profile,
                attempt_n=plan.number,
            )
            compiled = render_compiled_attempt(
                self._manifest,
                shot,
                resolved_motion,
                kind=AssetKind.VIDEO,
                bound_ref_roles=video_ref_roles,
                bound_prop_ids=active_prop_ids,
                bound_prop_names=bound_prop_names or None,
                dialect=effective_dialect,
                capabilities=capabilities,
                reference_notation=notation,
                video_config=self._project.config.video,
                has_audio_video=uses_audio_video,
                prompt_cue=self._project.config.comfy.motion_prompt_cue,
                char_ref_videos=[
                    (char_label, reused_base)
                    for _, char_label, _, reused_base in video_char_ref_videos
                ],
            )
            prompt = compiled.generator_prompt
        profile_id = profile.profile_id if profile is not None else None
        if profile_id is not None:
            with getattr(self, "_manifest_lock", nullcontext()):
                if kind is AssetKind.STILL:
                    shot.image_profile = profile_id
                else:
                    shot.video_profile = profile_id
        attempt = Attempt(
            number=plan.number,
            strategy=plan.strategy,
            seed=plan.seed,
            prompt=prompt,
            params=dict(state.param_overrides),
            profile_id=profile_id,
            rendered_shot_type=shot.type,
            resolved_intent_digest=(
                compiled.resolved_intent_digest if compiled is not None else None
            ),
        )
        destination = self._project.asset_path(shot, kind, plan.number)
        return _PreparedAttempt(
            shot=shot,
            kind=kind,
            plan=plan,
            attempt=attempt,
            destination=destination,
            prev_attempt=previous_attempt,
            has_explicit_instruction=has_explicit_instruction,
            still_refs=still_refs,
            still_targets=still_targets,
            prop_refs=prop_refs,
            repair_source=repair_source,
            video_refs=video_refs,
            video_targets=video_targets,
            video_spot_plate=video_spot_plate,
            video_grade_ref=video_grade_ref,
            video_char_ref_videos=video_char_ref_videos,
            video_driving=video_driving,
            video_context_source=video_context_source,
            profile=profile,
            compiled=compiled,
        )

    def _render_prepared_attempt(
        self,
        prepared: _PreparedAttempt,
        *,
        client: ComfyClient | None = None,
        sequential: bool = False,
    ) -> None:
        shot = prepared.shot
        kind = prepared.kind
        plan = prepared.plan
        attempt = prepared.attempt
        state = shot.asset(kind)
        log.info("%s %s attempt %d (%s)", shot.id, kind.value, plan.number, plan.strategy.value)
        profile = prepared.profile
        self._maybe_free_for_profile(
            profile.profile_id if profile is not None else None,
            client=client,
            sequential=sequential,
        )
        t0 = time.monotonic()
        try:
            with use_active_compiled_attempt(prepared.compiled):
                if kind is AssetKind.STILL:
                    self._generate_still(
                        shot,
                        attempt,
                        prepared.destination,
                        prepared.still_refs,
                        prepared.prop_refs,
                        repair_source=prepared.repair_source,
                        used_targets=prepared.still_targets,
                        client=client,
                        profile=profile,
                        compiled=prepared.compiled,
                    )
                else:
                    self._generate_video(
                        shot,
                        attempt,
                        prepared.destination,
                        prepared.prop_refs,
                        video_refs=prepared.video_refs,
                        used_targets=prepared.video_targets,
                        spot_plate=prepared.video_spot_plate,
                        grade_ref=prepared.video_grade_ref,
                        char_ref_videos=prepared.video_char_ref_videos,
                        driving_video=prepared.video_driving,
                        context_source=prepared.video_context_source,
                        client=client,
                        profile=profile,
                        compiled=prepared.compiled,
                    )
                    self._maybe_apply_feathered_mouth_composite(
                        shot, attempt, prepared.destination, profile=profile
                    )
        except ConfigError:
            if plan.strategy is RetryStrategy.REPAIR_STILL:
                with self._manifest_lock:
                    state.param_overrides.pop("repair_mask", None)
                    state.param_overrides.pop("repair_markup", None)
            raise
        except (ComfyJobError, MediaToolError) as exc:
            # The job itself failed. Record it and let the retry loop try again.
            log.warning("%s %s attempt %d errored: %s", shot.id, kind.value, plan.number, exc)
            attempt.error = str(exc)
        finally:
            attempt.render_seconds = round(max(0.0, time.monotonic() - t0), 3)

    def _evaluate_prepared_attempt(self, prepared: _PreparedAttempt) -> None:
        attempt = prepared.attempt
        if attempt.error is not None:
            return
        shot = prepared.shot
        kind = prepared.kind
        plan = prepared.plan
        try:
            attempt.path = self._project.rel(prepared.destination)
            attempt.qc = self._check(
                shot,
                kind,
                prepared.destination,
                profile=prepared.profile,
                preroll_seconds=attempt.preroll_seconds,
                compiled=prepared.compiled,
                prop_refs=prepared.prop_refs,
            )
        except (ComfyJobError, MediaToolError) as exc:
            log.warning("%s %s attempt %d errored: %s", shot.id, kind.value, plan.number, exc)
            attempt.error = str(exc)
            return
        if kind is AssetKind.VIDEO and attempt.qc is not None:
            attempt.qc = self._maybe_run_pre_escalation_tie_breaker(
                shot,
                prepared.destination,
                attempt.qc,
                attempt_number=plan.number,
                profile=prepared.profile,
            )
        if attempt.qc is not None:
            append_prompt_outcome(
                self._project.root,
                build_attempt_outcome_record(
                    shot,
                    kind,
                    attempt_number=attempt.number,
                    compiled=prepared.compiled,
                    qc=attempt.qc,
                ),
            )
        if kind is AssetKind.VIDEO and attempt.error is None:
            try:
                info = media.probe(prepared.destination)
            except (MediaToolError, OSError):
                info = None
            if info is not None:
                if (
                    info.fps is not None
                    and not isinstance(info.fps, bool)
                    and math.isfinite(info.fps)
                    and info.fps > 0.0
                ):
                    attempt.actual_fps = float(info.fps)
                if (
                    info.duration is not None
                    and not isinstance(info.duration, bool)
                    and math.isfinite(info.duration)
                    and info.duration >= 0.0
                ):
                    attempt.actual_duration_sec = float(info.duration)
                if isinstance(info.has_audio, bool):
                    attempt.has_audio = info.has_audio
                if (
                    info.width is not None
                    and info.height is not None
                    and not isinstance(info.width, bool)
                    and not isinstance(info.height, bool)
                    and info.width > 0
                    and info.height > 0
                ):
                    attempt.output_width = int(info.width)
                    attempt.output_height = int(info.height)
                    if attempt.native_width is None:
                        attempt.native_width = attempt.output_width
                    if attempt.native_height is None:
                        attempt.native_height = attempt.output_height
                    attempt.is_upscaled = bool(
                        attempt.output_width > attempt.native_width
                        or attempt.output_height > attempt.native_height
                    )
        outcome = "passed" if attempt.qc.passed else "failed: " + "; ".join(attempt.qc.issues)
        log.info(
            "%s %s attempt %d QC %.2f %s",
            shot.id,
            kind.value,
            plan.number,
            attempt.qc.score,
            outcome,
        )

    @staticmethod
    def _extract_sync_delay(shot: Shot, report: QCReport) -> float:
        """Clamp trusted lip-sync playback offset safely within the shot's audio handles."""
        from mvdirector.qc import lipsync as lipsync_mod

        sync_check = next((c for c in report.checks if c.name == "lipsync"), None)
        if sync_check is None or not lipsync_mod.is_trusted_sync_delay_metrics(sync_check.metrics):
            return 0.0
        raw_delay = sync_check.metrics.get("sync_delay_seconds")
        if (
            raw_delay is None
            or isinstance(raw_delay, bool)
            or not isinstance(raw_delay, (int, float))
            or not math.isfinite(float(raw_delay))
        ):
            return 0.0
        head = max(0.0, shot.audio_slice.head_handle)
        tail = max(0.0, shot.audio_slice.end - shot.end)
        return round(max(-head, min(tail, float(raw_delay))), 4)

    def _select_optimal_in_offset(
        self, shot: Shot, video_path: Path, *, preroll_seconds: float = 0.0
    ) -> float:
        """Run optional clip_selector plugin on non-lipsync videos, clamped to handles."""
        retime_enabled = (
            shot.driving_video_retime
            if shot.driving_video_retime is not None
            else self._project.config.video.driving_video_retime
        )
        if bool((shot.driving_video or "").strip()) and retime_enabled:
            return 0.0
        selector_name = self._project.config.plugins.clip_selector
        if (
            not selector_name
            or shot.type is ShotType.LIPSYNC
            or shot.continuity is ContinuityMode.CONTINUE
        ):
            return 0.0
        head = max(0.0, shot.audio_slice.head_handle)
        tail = max(0.0, shot.audio_slice.end - shot.end)
        preroll = (
            max(0.0, float(preroll_seconds))
            if (not isinstance(preroll_seconds, bool) and math.isfinite(preroll_seconds))
            else 0.0
        )
        if head <= 0.0 and tail <= 0.0:
            return 0.0
        try:
            fn = plugins.load_plugin(plugins.CLIP_SELECTORS_GROUP, selector_name)
            # Pass effective head (head + preroll) so the selector centers its window after
            # discarded pre-roll, then clamp to [-head, tail] so it never backs into pre-roll.
            raw = fn(video_path, shot, self._project.config.video.fps, head + preroll, tail)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise TypeError(f"clip_selector {selector_name!r} returned {type(raw).__name__}")
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError("non-finite offset")
            return round(max(-head, min(tail, val)), 4)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Clip selector plugin %r failed on %s (%s); using offset 0.0.",
                selector_name,
                shot.id,
                exc,
            )
            return 0.0

    @staticmethod
    def _has_distinct_ref_target(
        template: WorkflowTemplate,
        param: str,
        *,
        exclude_param: str | None = None,
        used_targets: set[tuple[str, str]] | None = None,
    ) -> bool:
        if not template.accepts(param):
            return False
        targets = {(t.node, t.field) for t in template.bindings.inputs.get(param, ())}
        if not targets:
            return False
        if exclude_param is not None:
            excluded = {(t.node, t.field) for t in template.bindings.inputs.get(exclude_param, ())}
            if not targets.isdisjoint(excluded):
                return False
        return not (used_targets and not targets.isdisjoint(used_targets))

    def _is_tight_object_insert(
        self,
        shot: Shot,
        raw_still: str = "",
        *,
        resolved: ResolvedShotIntent | None = None,
    ) -> bool:
        """True when ``shot`` is a tight prop/object/hands insert with no frontal face focus."""
        return is_tight_object_insert(
            getattr(self, "_manifest", None),
            shot,
            raw_still,
            resolved=resolved,
            overlay_hook=getattr(self, "_overlay_hook", None),
        )

    def _should_drop_wide_plate(
        self,
        shot: Shot,
        raw_still: str,
        plate: Path | None,
        *,
        resolved: ResolvedShotIntent | None = None,
    ) -> bool:
        """True when ``plate`` is a wide establishing room plate on a tight object/detail insert."""
        if plate is None or not self._is_tight_object_insert(shot, raw_still, resolved=resolved):
            return False
        manifest = getattr(self, "_manifest", None)
        scene = manifest.visual_bible.find_set(shot.setting) if manifest is not None else None
        if scene is not None:
            detail_rel = scene.panels.get("detail")
            if (
                shot.plate_angle == "detail"
                and detail_rel
                and self._project.path(detail_rel).resolve() == plate.resolve()
            ):
                return False
        return True

    def _collect_reference_paths(
        self,
        shot: Shot,
        template: WorkflowTemplate,
        plate: Path | None,
        *,
        require_primary_reference: bool,
        exclude_param: str | None = None,
        resolved: ResolvedShotIntent | None = None,
        prop_refs: Sequence[tuple[str, Path]] = (),
    ) -> list[tuple[str, str, Path]]:
        """Ordered ``(binding_param, prompt_role, path)`` triples uploaded to ``template``.

        Enforces a deterministic 4-tier allocation order so aliased face slots never crowd out
        character bodies, set plates, or props on 5-7 person shots:
        1. All visible character bodies (``reference_image``, ``reference_image_2..7``)
        2. Set plate (``set_image``; or first when ``slot_priority == "set_first"``)
        3. Props (``prop_image*`` targets reserved before face panels claim remaining slots)
        4. Character extra & face panels (``reference_face``, ``reference_image_2_face..``)
        Finally reorders bound triples via ``template.order_reference_triples`` to match the
        workflow's compacted autogrow image slot order.
        """
        refs: list[tuple[str, str, Path]] = []
        used_targets: set[tuple[str, str]] = set()

        staging = (
            staging_from_resolved(shot, resolved)
            if resolved is not None
            else resolve_shot_staging(
                self._manifest, shot, overlay_hook=getattr(self, "_overlay_hook", None)
            )
        )
        raw_still = (
            (resolved.still_scene if resolved is not None and resolved.still_scene else "")
            or effective_shot_still_scene(shot)
        ).strip()
        effective_plate = (
            None
            if self._should_drop_wide_plate(shot, raw_still, plate, resolved=resolved)
            else plate
        )

        def _append_ref(param: str, role: str, path: Path) -> None:
            refs.append((param, role, path))
            used_targets.update((t.node, t.field) for t in template.bindings.inputs.get(param, ()))

        def _append_set_plate() -> None:
            if effective_plate is not None and self._has_distinct_ref_target(
                template, "set_image", exclude_param=exclude_param, used_targets=used_targets
            ):
                _append_ref("set_image", "set_image", effective_plate)

        singer_text = raw_still if shot.type.shows_singer else ""
        is_rear_view = shot.type.shows_singer and staging.is_rear
        is_profile_view = shot.type.shows_singer and not is_rear_view and staging.is_profile
        is_hands_detail = (
            shot.type.shows_singer and shot.type is not ShotType.LIPSYNC and staging.is_hands_detail
        )
        is_silhouette = shot.type.shows_singer and staging.is_silhouette
        is_tight_insert = self._is_tight_object_insert(shot, raw_still, resolved=resolved)
        is_face_obscured = shot.type.shows_singer and staging.is_face_obscured
        is_overhead_wide = shot.type.shows_singer and staging.is_overhead_wide
        is_three_quarter = (
            shot.type.shows_singer
            and not is_rear_view
            and not is_profile_view
            and not is_hands_detail
            and not is_silhouette
            and not is_tight_insert
            and staging.is_three_quarter
        )
        effective_wide = staging.framing is Framing.WIDE
        is_dynamic_action_wide = bool(
            shot.type.shows_singer
            and effective_wide
            and not is_rear_view
            and not is_profile_view
            and not is_silhouette
            and not is_tight_insert
            and not is_overhead_wide
            and not is_face_obscured
            and _WIDE_ACTION_POSE_RE.search(singer_text)
        )
        set_first = template.bindings.slot_priority == "set_first"
        if set_first:
            _append_set_plate()

        if shot.type.shows_singer:
            reference = self._reference_set(shot)
            front = reference.panel("front") if reference else None
            visible_chars = self._manifest.visible_characters(shot)
            char_summary = " ".join(f"{c.name} {c.appearance}" for _, c, _ in visible_chars)
            stylized_headroom_cu = (
                staging.framing is Framing.CLOSE_UP
                and prompts.has_stylized_proportions(
                    self._manifest.visual_bible.style, char_summary
                )
                and prompts.requests_headroom(
                    self._manifest.visual_bible.style,
                    self._manifest.visual_bible.rules,
                    singer_text,
                )
            )
            avoid_frontal_face = (
                is_rear_view
                or is_profile_view
                or is_hands_detail
                or is_silhouette
                or is_tight_insert
                or is_face_obscured
                or is_overhead_wide
            )
            front_path: Path | None = None
            lead_used_face_as_primary = False
            lead_ref_idx: int | None = None

            def _first_existing_panel(
                ref_set: ReferenceSet | None, names: tuple[str, ...]
            ) -> str | None:
                if ref_set is None:
                    return None
                for panel_name in names:
                    rel = ref_set.panel(panel_name)
                    if rel is not None and self._project.path(rel).is_file():
                        return rel
                return None

            # --- Tier 1: ALL visible character bodies (lead + secondaries) ---
            skip_portrait_on_hands_detail = is_hands_detail and not require_primary_reference
            if not skip_portrait_on_hands_detail and self._has_distinct_ref_target(
                template, "reference_image", exclude_param=exclude_param, used_targets=used_targets
            ):
                if reference is None or front is None:
                    if require_primary_reference:
                        raise ConfigError(
                            "No reference sheet is locked. Run `mvd reference generate` and "
                            "`mvd reference lock <image>` before generating stills."
                        )
                else:
                    face_rel = reference.panel("face")
                    use_face = (
                        not avoid_frontal_face
                        and not stylized_headroom_cu
                        and not effective_wide
                        and not is_three_quarter
                        and len(visible_chars) == 1
                        and self._project.config.reference.closeup_face_panel
                        and staging.framing is Framing.CLOSE_UP
                        and not self._has_distinct_ref_target(
                            template, "reference_face", exclude_param=exclude_param
                        )
                        and face_rel is not None
                        and self._project.path(face_rel).is_file()
                    )
                    if is_rear_view:
                        primary_panel = (
                            _first_existing_panel(reference, ("back", "profile", "side", "front"))
                            or front
                        )
                    elif is_profile_view:
                        primary_panel = (
                            _first_existing_panel(
                                reference, ("profile", "side", "three_quarter", "front")
                            )
                            or front
                        )
                    elif (
                        (is_face_obscured or is_overhead_wide)
                        and not is_tight_insert
                        and not is_hands_detail
                    ):
                        primary_panel = (
                            _first_existing_panel(
                                reference, ("three_quarter", "profile", "side", "back", "front")
                            )
                            or front
                        )
                    elif use_face and face_rel is not None:
                        primary_panel = face_rel
                        lead_used_face_as_primary = True
                    elif is_three_quarter or is_dynamic_action_wide:
                        primary_panel = (
                            _first_existing_panel(reference, ("three_quarter", "front")) or front
                        )
                    else:
                        primary_panel = front
                    candidate_front = self._project.path(primary_panel)
                    if require_primary_reference or candidate_front.is_file():
                        front_path = candidate_front
                        lead_ref_idx = len(refs)
                        _append_ref(
                            "reference_image",
                            "reference_image",
                            resolve_conditioning_asset_path(self._project, front_path),
                        )

            visible = list(visible_chars)
            if len(visible) > MAX_SIMULTANEOUS_MEMBERS:
                log.warning(
                    "%s: shot lists %d visible characters; capping simultaneous bound "
                    "references at hard ceiling %d",
                    shot.id,
                    len(visible),
                    MAX_SIMULTANEOUS_MEMBERS,
                )
                visible = visible[:MAX_SIMULTANEOUS_MEMBERS]

            secondary_bound: list[tuple[int, ReferenceSet | None, Path | None]] = []
            if len(visible) > 1:
                for idx, (_, sec_char, sec_state) in enumerate(visible[1:], start=2):
                    param = f"reference_image_{idx}"
                    if skip_portrait_on_hands_detail:
                        continue
                    sec_ref = sec_char.reference_for(sec_state)
                    sec_path: Path | None = None
                    if self._has_distinct_ref_target(
                        template,
                        param,
                        exclude_param=exclude_param,
                        used_targets=used_targets,
                    ):
                        if is_rear_view:
                            sec_panel = _first_existing_panel(
                                sec_ref, ("back", "profile", "side", "front")
                            )
                        elif is_profile_view:
                            sec_panel = _first_existing_panel(
                                sec_ref, ("profile", "side", "three_quarter", "front")
                            )
                        elif is_face_obscured or is_overhead_wide or is_dynamic_action_wide:
                            sec_panel = _first_existing_panel(
                                sec_ref, ("three_quarter", "profile", "side", "back", "front")
                            )
                        else:
                            sec_panel = sec_ref.panel("front") if sec_ref else None
                        if sec_panel is not None:
                            candidate = self._project.path(sec_panel)
                            if candidate.is_file():
                                sec_path = candidate
                                _append_ref(
                                    param,
                                    param,
                                    resolve_conditioning_asset_path(self._project, sec_path),
                                )
                    secondary_bound.append((idx, sec_ref, sec_path))

            # --- Tier 2: Set plate ---
            if not set_first:
                _append_set_plate()

            # --- Tier 3: Reserve prop targets so Tier 4 faces never crowd out props ---
            face_used_targets = set(used_targets)
            if prop_refs:
                reserved_props, _ = self._collect_prop_refs(
                    template,
                    list(prop_refs),
                    exclude_param=exclude_param,
                    used_targets=used_targets,
                )
                face_used_targets.update(
                    self._targets_for_params(template, (p for p, _, _ in reserved_props))
                )

            def _append_face_ref(param: str, role: str, path: Path) -> None:
                _append_ref(param, role, path)
                face_used_targets.update(
                    (t.node, t.field) for t in template.bindings.inputs.get(param, ())
                )

            # --- Tier 4: Character extra & face panels into remaining unused targets ---
            has_face_ref = lead_used_face_as_primary
            if reference is not None:
                if (
                    is_silhouette
                    or is_hands_detail
                    or is_tight_insert
                    or is_overhead_wide
                    or is_face_obscured
                    or (
                        effective_wide
                        and (
                            effective_plate is not None
                            or len(visible_chars) > 1
                            or is_dynamic_action_wide
                        )
                    )
                ):
                    extra_panels: tuple[str, ...] = ()
                elif len(visible_chars) > 1:
                    extra_panels = (
                        ("face",)
                        if (
                            not avoid_frontal_face
                            and not stylized_headroom_cu
                            and self._has_distinct_ref_target(
                                template, "reference_image_2_face", exclude_param=exclude_param
                            )
                        )
                        else ()
                    )
                elif avoid_frontal_face or effective_wide or stylized_headroom_cu:
                    extra_panels = ("profile", "three_quarter")
                elif staging.framing is Framing.CLOSE_UP:
                    extra_panels = ("three_quarter", "face")
                else:
                    extra_panels = ("profile", "three_quarter", "face")
                for name in extra_panels:
                    path = reference.panel(name)
                    param = f"reference_{name}"
                    if path and self._has_distinct_ref_target(
                        template,
                        param,
                        exclude_param=exclude_param,
                        used_targets=face_used_targets,
                    ):
                        panel_path = self._project.path(path)
                        same_as_primary = (
                            front_path is not None and panel_path.resolve() == front_path.resolve()
                        )
                        if panel_path.is_file() and not same_as_primary:
                            _append_face_ref(
                                param,
                                param,
                                resolve_conditioning_asset_path(self._project, panel_path),
                            )
                            if name == "face":
                                has_face_ref = True

            if (
                len(visible) == 1
                and reference is not None
                and self._has_distinct_ref_target(
                    template,
                    "reference_image_2",
                    exclude_param=exclude_param,
                    used_targets=face_used_targets,
                )
                and not avoid_frontal_face
                and not stylized_headroom_cu
                and not effective_wide
            ):
                if lead_used_face_as_primary and front is not None:
                    wardrobe_front_path = self._project.path(front)
                    same_as_primary = (
                        front_path is not None
                        and wardrobe_front_path.resolve() == front_path.resolve()
                    )
                    if not same_as_primary and wardrobe_front_path.is_file():
                        if lead_ref_idx is not None:
                            p_param, _, p_path = refs[lead_ref_idx]
                            refs[lead_ref_idx] = (p_param, "reference_face", p_path)
                        _append_face_ref(
                            "reference_image_2",
                            "reference_image",
                            resolve_conditioning_asset_path(self._project, wardrobe_front_path),
                        )
                elif not has_face_ref:
                    face = reference.panel("face")
                    if face:
                        face_path = self._project.path(face)
                        same_as_front = (
                            front_path is not None and face_path.resolve() == front_path.resolve()
                        )
                        if not same_as_front and face_path.is_file():
                            _append_face_ref(
                                "reference_image_2",
                                "reference_face",
                                resolve_conditioning_asset_path(self._project, face_path),
                            )

            for idx, sec_ref, sec_path in secondary_bound:
                face_param = f"reference_image_{idx}_face"
                if (
                    not avoid_frontal_face
                    and not effective_wide
                    and sec_ref is not None
                    and self._has_distinct_ref_target(
                        template,
                        face_param,
                        exclude_param=exclude_param,
                        used_targets=face_used_targets,
                    )
                ):
                    sec_face = sec_ref.panel("face")
                    if sec_face is not None:
                        sec_face_path = self._project.path(sec_face)
                        same_as_primary = (
                            sec_path is not None and sec_face_path.resolve() == sec_path.resolve()
                        )
                        if not same_as_primary and sec_face_path.is_file():
                            _append_face_ref(
                                face_param,
                                face_param,
                                resolve_conditioning_asset_path(self._project, sec_face_path),
                            )
        else:
            if not set_first:
                _append_set_plate()

        # Preserve canonical non-autogrow presentation order (lead + lead panels -> set ->
        # secondary body + face pairs) while keeping the strict 4-tier target allocation above;
        # autogrow workflows then re-sort into exact compacted graph slot order.
        def _presentation_rank(item: tuple[int, tuple[str, str, Path]]) -> tuple[int, int, int]:
            orig_idx, (param, role, _) = item
            if param == "set_image":
                return (0 if set_first else 3, 0, orig_idx)
            if param == "reference_image":
                return (1, 0, orig_idx)
            if param in ("reference_profile", "reference_three_quarter", "reference_face"):
                return (2, 0, orig_idx)
            if param == "reference_image_2" and role in ("reference_image", "reference_face"):
                return (2, 1, orig_idx)
            if param.startswith("reference_image_"):
                tail = param.removeprefix("reference_image_")
                if tail.endswith("_face") and tail[:-5].isdigit():
                    return (4, int(tail[:-5]) * 2 + 1, orig_idx)
                if tail.isdigit():
                    return (4, int(tail) * 2, orig_idx)
            return (5, 0, orig_idx)

        ordered_refs = [triple for _, triple in sorted(enumerate(refs), key=_presentation_rank)]
        return template.order_reference_triples(ordered_refs)

    def _repair_reference_paths(
        self,
        shot: Shot,
        template: WorkflowTemplate,
        repair_source: Path,
        *,
        plate: Path | None,
        prop_refs: Sequence[tuple[str, Path]] = (),
        resolved: ResolvedShotIntent | None = None,
        extra_used_targets: set[tuple[str, str]] | None = None,
        markup_ref: Path | None = None,
    ) -> tuple[list[tuple[str, str, Path]], dict[str, str]]:
        """Bind ``repair_source`` in slot 1 plus char, set, prop, and face refs in 4-tier order."""
        refs: list[tuple[str, str, Path]] = []
        used_targets: set[tuple[str, str]] = set(extra_used_targets or ())

        primary_param = (
            "reference_image"
            if template.accepts("reference_image")
            else ("image" if template.accepts("image") else None)
        )
        slot_map = template.autogrow_image_slot_index()
        primary_slot_idx = slot_map.get(primary_param) if primary_param is not None else None

        def _slot_allowed(param: str) -> bool:
            """Prevent secondary refs from preceding ``repair_source`` in autogrow slot order."""
            if primary_slot_idx is None:
                return True
            cand_idx = slot_map.get(param)
            return cand_idx is None or cand_idx >= primary_slot_idx

        if primary_param is not None:
            refs.append((primary_param, "repair_source", repair_source))
        for p_name in ("reference_image", "image"):
            if template.accepts(p_name):
                used_targets.update(
                    (t.node, t.field) for t in template.bindings.inputs.get(p_name, ())
                )

        def _append_ref(param: str, role: str, path: Path) -> None:
            refs.append((param, role, path))
            used_targets.update((t.node, t.field) for t in template.bindings.inputs.get(param, ()))

        if (
            markup_ref is not None
            and template.accepts("markup_image")
            and _slot_allowed("markup_image")
            and self._has_distinct_ref_target(
                template, "markup_image", exclude_param="image", used_targets=used_targets
            )
        ):
            _append_ref("markup_image", "markup_image", markup_ref)

        staging = (
            staging_from_resolved(shot, resolved)
            if resolved is not None
            else resolve_shot_staging(
                self._manifest, shot, overlay_hook=getattr(self, "_overlay_hook", None)
            )
        )
        raw_still = (
            (resolved.still_scene if resolved is not None and resolved.still_scene else "")
            or effective_shot_still_scene(shot)
        ).strip()
        effective_plate = (
            None
            if self._should_drop_wide_plate(shot, raw_still, plate, resolved=resolved)
            else plate
        )
        is_rear_view = shot.type.shows_singer and staging.is_rear
        is_profile_view = shot.type.shows_singer and not is_rear_view and staging.is_profile
        is_hands_detail = (
            shot.type.shows_singer and shot.type is not ShotType.LIPSYNC and staging.is_hands_detail
        )
        is_silhouette = shot.type.shows_singer and staging.is_silhouette
        is_tight_insert = self._is_tight_object_insert(shot, raw_still, resolved=resolved)
        is_face_obscured = shot.type.shows_singer and staging.is_face_obscured
        is_overhead_wide = shot.type.shows_singer and staging.is_overhead_wide
        effective_wide = staging.framing is Framing.WIDE
        avoid_frontal_face = (
            is_rear_view
            or is_profile_view
            or is_hands_detail
            or is_silhouette
            or is_tight_insert
            or is_face_obscured
            or is_overhead_wide
        )

        def _first_panel(ref_set: ReferenceSet | None, names: tuple[str, ...]) -> str | None:
            if ref_set is None:
                return None
            for pname in names:
                rel = ref_set.panel(pname)
                if rel is not None and self._project.path(rel).is_file():
                    return rel
            return None

        # Tier 1: All visible character bodies into remaining reference_image_2..10 slots.
        bound_char_bodies: list[tuple[int, ReferenceSet | None, Path | None]] = []
        if shot.type.shows_singer and not is_hands_detail:
            visible_chars = self._manifest.visible_characters(shot)[:MAX_SIMULTANEOUS_MEMBERS]
            candidate_body_slots = [f"reference_image_{i}" for i in range(2, 11)]
            for idx, (_, ch, st) in enumerate(visible_chars, start=1):
                ref_set = ch.reference_for(st)
                if is_rear_view:
                    panel = _first_panel(ref_set, ("back", "profile", "side", "front"))
                elif is_profile_view:
                    panel = _first_panel(ref_set, ("profile", "side", "three_quarter", "front"))
                elif is_face_obscured or is_overhead_wide:
                    panel = _first_panel(
                        ref_set, ("three_quarter", "profile", "side", "back", "front")
                    )
                else:
                    panel = ref_set.panel("front") if ref_set else None
                body_path: Path | None = None
                if panel is not None:
                    cand = self._project.path(panel)
                    if cand.is_file():
                        for slot in candidate_body_slots:
                            if _slot_allowed(slot) and self._has_distinct_ref_target(
                                template, slot, exclude_param="image", used_targets=used_targets
                            ):
                                semantic_role = (
                                    "reference_image" if idx == 1 else f"reference_image_{idx}"
                                )
                                _append_ref(
                                    slot,
                                    semantic_role,
                                    resolve_conditioning_asset_path(self._project, cand),
                                )
                                body_path = cand
                                break
                bound_char_bodies.append((idx, ref_set, body_path))

        # Tier 2: Set plate (skip on set_first canvas workflows where set_image precedes slot 1).
        if (
            effective_plate is not None
            and template.bindings.slot_priority != "set_first"
            and _slot_allowed("set_image")
            and self._has_distinct_ref_target(
                template, "set_image", exclude_param="image", used_targets=used_targets
            )
        ):
            _append_ref("set_image", "set_image", effective_plate)

        # Tier 3: Props (restricted to slots that do not precede repair_source).
        prop_blocked = set(used_targets)
        for p_slot in self._prop_slot_names(template):
            if not _slot_allowed(p_slot):
                prop_blocked.update(
                    (t.node, t.field) for t in template.bindings.inputs.get(p_slot, ())
                )
        bound_props, bound_prop_names = self._collect_prop_refs(
            template, list(prop_refs), exclude_param="image", used_targets=prop_blocked
        )
        for p_param, p_role, p_path in bound_props:
            _append_ref(p_param, p_role, p_path)

        # Tier 4: Character face panels into any remaining unused targets.
        if shot.type.shows_singer and not avoid_frontal_face and not effective_wide:
            for idx, ref_set, body_path in bound_char_bodies:
                if ref_set is None:
                    continue
                face_param = "reference_face" if idx == 1 else f"reference_image_{idx}_face"
                if not _slot_allowed(face_param) or not self._has_distinct_ref_target(
                    template, face_param, exclude_param="image", used_targets=used_targets
                ):
                    continue
                face_rel = ref_set.panel("face")
                if face_rel is None:
                    continue
                face_path = self._project.path(face_rel)
                same_as_body = body_path is not None and face_path.resolve() == body_path.resolve()
                if face_path.is_file() and not same_as_body:
                    _append_ref(
                        face_param,
                        face_param,
                        resolve_conditioning_asset_path(self._project, face_path),
                    )

        return template.order_reference_triples(refs), bound_prop_names

    def _still_reference_paths(
        self,
        shot: Shot,
        plate: Path | None,
        *,
        template: WorkflowTemplate | None = None,
        resolved: ResolvedShotIntent | None = None,
        prop_refs: Sequence[tuple[str, Path]] = (),
    ) -> list[tuple[str, str, Path]]:
        """Ordered ``(binding_param, prompt_role, path)`` triples uploaded to the still template."""
        active_template = template
        if active_template is None:
            prof = self._resolve_profile(shot, AssetKind.STILL)
            if prof is not None:
                active_template = prof.template
            elif shot.type.shows_singer:
                active_template = self._templates["still"]
            else:
                active_template = self._templates.get("t2i") or self._templates["still"]
        return self._collect_reference_paths(
            shot,
            active_template,
            plate,
            require_primary_reference=shot.type.shows_singer,
            resolved=resolved,
            prop_refs=prop_refs,
        )

    def _video_reference_paths(
        self,
        shot: Shot,
        template: WorkflowTemplate,
        *,
        drop_wide_set_image: bool = False,
        resolved: ResolvedShotIntent | None = None,
        prop_refs: Sequence[tuple[str, Path]] = (),
    ) -> list[tuple[str, str, Path]]:
        """Optional R2V character/scene reference triples uploaded to ``lipsync`` / ``i2v``."""
        plate = (
            None
            if drop_wide_set_image
            else self._plate_for(shot, template=template, resolved=resolved)
        )
        refs = self._collect_reference_paths(
            shot,
            template,
            plate,
            require_primary_reference=False,
            exclude_param="image",
            resolved=resolved,
            prop_refs=prop_refs,
        )
        if shot.draft_grid_sheet:
            sheet_path = self._project.path(shot.draft_grid_sheet)
            if sheet_path.is_file():
                used_params = {param for param, _, _ in refs} | {"image"}
                used_targets = {
                    (t.node, t.field)
                    for param in used_params
                    for t in template.bindings.inputs.get(param, ())
                }

                def _is_free(param: str) -> bool:
                    if param in used_params or not template.accepts(param):
                        return False
                    targets = {(t.node, t.field) for t in template.bindings.inputs.get(param, ())}
                    return bool(targets) and targets.isdisjoint(used_targets)

                if _is_free("draft_grid_image"):
                    refs.append(("draft_grid_image", "draft_grid_image", sheet_path))
                elif shot.allow_cuts:
                    for idx in range(2, 11):
                        slot = f"reference_image_{idx}"
                        if _is_free(slot):
                            refs.append((slot, "draft_grid_image", sheet_path))
                            break
        return refs

    def _missing_required_still_asset(self, shot: Shot, template: WorkflowTemplate) -> str | None:
        """Return the required shot-specific still asset name missing on disk, if any."""
        required = set(template.bindings.required)
        if "reference_image" in required and not shot.type.shows_singer:
            sketch = (shot.sketch_image or "").strip()
            has_sketch_fallback = False
            if sketch and not template.accepts("sketch_image"):
                try:
                    has_sketch_fallback = self._project.path(sketch).is_file()
                except (ConfigError, OSError):
                    has_sketch_fallback = False
            if not has_sketch_fallback:
                return "reference_image"
        return None

    def _missing_required_video_asset(self, shot: Shot, template: WorkflowTemplate) -> str | None:
        """Return the required shot-specific video asset name missing on disk, if any."""
        required = set(template.bindings.required)
        if "driving_video" in required and self._driving_video_for(shot, template) is None:
            return "driving_video"
        if "end_image" in required:
            end_frame = (shot.end_frame_path or "").strip()
            has_end_file = bool(end_frame) and self._project.path(end_frame).is_file()
            still = shot.still.selected
            has_zoom_guide = (
                shot.camera_path_zoom is not None
                and not shot.type.shows_singer
                and still is not None
                and still.path is not None
                and self._project.path(still.path).is_file()
            )
            still_ok = bool(still and still.path and self._project.path(still.path).is_file())
            has_pin = still_ok and self._is_static_pin_active(shot)
            if not (has_end_file or has_zoom_guide or has_pin):
                return "end_image"
        return None

    def _resolve_profile(
        self,
        shot: Shot,
        kind: AssetKind,
        *,
        target_profile_override: str | None = None,
        apply_legacy_lipsync_rescue: bool = True,
    ) -> ResolvedProfile | None:
        router = self._get_router()
        if router is None:
            return None
        after_fallback = shot.fallback_from is not None and (
            kind is AssetKind.VIDEO or shot.type is ShotType.BROLL
        )
        state = shot.asset(kind)
        shot_override = (
            shot.image_profile_override if kind is AssetKind.STILL else shot.video_profile_override
        )
        effective_override = target_profile_override
        if effective_override is None and shot_override is None:
            prior = state.pass_attempts(after_fallback=after_fallback)
            req_audio = router.effective_requires_audio(shot, kind)
            for prev in reversed(prior):
                if prev.number <= state.strategy_reset_through:
                    break
                if (
                    prev.strategy is RetryStrategy.ESCALATE_PROFILE
                    and prev.profile_id
                    and prev.error is None
                ):
                    cand_prof = router.profiles.get(prev.profile_id)
                    if (
                        cand_prof is not None
                        and router.allows(prev.profile_id)
                        and router.satisfies_shot(
                            cand_prof,
                            shot,
                            kind,
                            effective_requires_audio=req_audio,
                            allow_audio_only=req_audio,
                            static_pin_active=False,
                        )
                    ):
                        effective_override = prev.profile_id
                    break
        draft = getattr(self, "_draft", False)
        style_ctx = self._style_tags_context()
        pin_active = kind is AssetKind.VIDEO and self._is_static_pin_active(shot)
        if pin_active and effective_override is not None:
            ov_prof = router.profiles.get(effective_override)
            if ov_prof is None or "first_last_frame" not in ov_prof.capabilities.inputs:
                pin_active = False
        if (
            kind is AssetKind.VIDEO
            and effective_override is None
            and shot_override is None
            and not pin_active
            and shot.id in self._shot_video_profiles
        ):
            primary = self._shot_video_profiles[shot.id]
        else:
            primary = router.resolve(
                shot,
                kind,
                draft=draft,
                style_tags_context=style_ctx,
                target_profile_override=effective_override,
                manifest=self._manifest,
                static_pin_active=pin_active if kind is AssetKind.VIDEO else None,
            )
        if (
            kind is AssetKind.STILL
            and effective_override is None
            and shot.image_profile_override is None
        ):
            excluded_still: set[str] = set()
            while (
                missing_still := self._missing_required_still_asset(shot, primary.template)
            ) is not None:
                log.warning(
                    "Shot %s: profile %r requires %s but input is unavailable; falling back.",
                    shot.id,
                    primary.profile_id,
                    missing_still,
                )
                excluded_still.add(primary.profile_id)
                try:
                    primary = router.resolve(
                        shot,
                        kind,
                        draft=draft,
                        exclude_profiles=excluded_still,
                        style_tags_context=style_ctx,
                        manifest=self._manifest,
                    )
                except ConfigError:
                    break
        if (
            kind is AssetKind.VIDEO
            and effective_override is None
            and shot.video_profile_override is None
        ):
            excluded: set[str] = set()
            while (
                missing := self._missing_required_video_asset(shot, primary.template)
            ) is not None:
                log.warning(
                    "Shot %s: profile %r requires %s but file is missing on disk; falling back.",
                    shot.id,
                    primary.profile_id,
                    missing,
                )
                excluded.add(primary.profile_id)
                try:
                    primary = router.resolve(
                        shot,
                        kind,
                        draft=draft,
                        exclude_profiles=excluded,
                        style_tags_context=style_ctx,
                        manifest=self._manifest,
                        static_pin_active=pin_active,
                    )
                except ConfigError:
                    break
        if (
            apply_legacy_lipsync_rescue
            and kind is AssetKind.VIDEO
            and effective_override is None
            and not self._project.config.retry.profile_escalations
            and "lipsync_rescue" in router.profiles
            and router.effective_requires_audio(shot, kind)
        ):
            is_duet_lipsync = len(self._manifest.singing_characters(shot)) >= 2
            if (
                not is_duet_lipsync
                and self._has_severe_lipsync_failure(shot)
                and not primary.capabilities.supports_nag
                and router.allows("lipsync_rescue")
            ):
                rescue = router.profiles["lipsync_rescue"]
                if router.satisfies_shot(rescue, shot, kind):
                    return rescue
        return primary

    def _prepare_plan(
        self,
        shot: Shot,
        kind: AssetKind,
        *,
        can_repair: bool,
        available_escalation: str | None,
        estimated_cost_usd: float = 0.0,
        capabilities: Any = None,
    ) -> Any:
        prop_context: tuple[str, ...] = ()
        if kind is AssetKind.STILL and shot.props:
            prop_context = tuple(
                f"{p.name}: {p.description}" if p.description else p.name
                for p in self._manifest.visual_bible.resolve_props(shot.props)
            )
        kwargs: dict[str, Any] = {"can_repair": can_repair}
        if available_escalation is not None:
            kwargs["available_escalation"] = available_escalation
        if prop_context:
            kwargs["prop_context"] = prop_context
        if estimated_cost_usd > 0.0:
            kwargs["estimated_cost_usd"] = estimated_cost_usd
        if type(self._policy) is RetryPolicy:
            retry_cfg = self._project.config.retry
            can_restart = (
                kind is AssetKind.VIDEO
                and not shot.still.is_reviewer_approved
                and shot.still_restarts < retry_cfg.max_still_restarts
                and self._can_afford_still_restart(shot)
            )
            kwargs["can_restart_still"] = can_restart
            kwargs["manifest"] = self._manifest
            kwargs["capabilities"] = capabilities
            kwargs["content_safety_checker"] = self._content_safety_checker
            kwargs["lipsync_widest_framing"] = self._project.config.planning.lipsync_widest_framing
        with collect_call_telemetry() as llm_records:
            try:
                return self._policy.prepare(shot, kind, **kwargs)
            finally:
                self._record_qc_llm_spend(shot, kind, llm_records, update_observation=False)

    def _trigger_retry_still_restart(
        self,
        shot: Shot,
        state: AssetState,
        note: str | None,
    ) -> bool:
        """Restart the still from a video RetryAction ``restart_still=True`` handoff."""
        retry = self._project.config.retry
        if shot.still.is_reviewer_approved or shot.still_restarts >= retry.max_still_restarts:
            return False
        if not self._can_afford_still_restart(shot):
            return False
        with self._manifest_lock:
            if shot.still.is_reviewer_approved or shot.still_restarts >= retry.max_still_restarts:
                return False
            shot.still_restarts += 1
            still_budget = self._project.config.attempt_budget(shot.start, kind=AssetKind.STILL)
            video_budget = self._project.config.attempt_budget(shot.start, kind=AssetKind.VIDEO)
            clean_note = (note or "").strip() or "Video retry requested Frame 1 regeneration."
            shot.still.reset(still_budget, note=clean_note, keep_override=True)
            state.reset(video_budget, supersede=True)
            self._persist_manifest(shot.id)
        self._emit(
            RunEvent(
                "asset_restarted",
                asset=AssetKind.VIDEO.value,
                shot_id=shot.id,
                attempt=len(state.attempts),
                generations_used=self._budget.used,
            )
        )
        log.warning(
            "%s video retry requested still restart (%s); restarting from a new still "
            "(restart %d/%d)",
            shot.id,
            clean_note,
            shot.still_restarts,
            retry.max_still_restarts,
        )
        return True

    def _available_escalation(
        self,
        shot: Shot,
        kind: AssetKind,
        current_profile: ResolvedProfile | None,
    ) -> str | None:
        router = self._get_router()
        if router is None or current_profile is None:
            return None
        after_fallback = shot.fallback_from is not None and (
            kind is AssetKind.VIDEO or shot.type is ShotType.BROLL
        )
        rules = list(self._project.config.retry.profile_escalations)
        if (
            not rules
            and kind is AssetKind.VIDEO
            and "lipsync_rescue" in router.profiles
            and router.effective_requires_audio(shot, kind)
        ):
            is_duet_lipsync = len(self._manifest.singing_characters(shot)) >= 2
            if (
                not is_duet_lipsync
                and self._has_severe_lipsync_failure(shot)
                and not current_profile.capabilities.supports_nag
            ):
                rules = [
                    ProfileEscalationRule(
                        from_profile=current_profile.profile_id,
                        on_failed_checks=["lipsync", "silence_mouth_closure"],
                        to_profiles=["lipsync_rescue"],
                        min_failures=1,
                    )
                ]
        pose_gravity = kind is AssetKind.STILL and has_consecutive_pose_mismatch(
            shot.asset(kind), after_fallback=after_fallback
        )
        if not rules and not pose_gravity:
            return None
        req_audio = router.effective_requires_audio(shot, kind)
        state = shot.asset(kind)

        def _escalation_eligible(pid: str) -> bool:
            prof = router.profiles.get(pid)
            if prof is None or not router.satisfies_shot(
                prof,
                shot,
                kind,
                effective_requires_audio=req_audio,
                allow_audio_only=req_audio,
            ):
                return False
            if state.pending_strategy is None:
                est = self._estimate_projected_kind_cost(
                    shot, kind, strategy=RetryStrategy.ESCALATE_PROFILE, profile=prof
                )
                ok, _ = self._can_afford_qc_retry(shot, estimated_cost_usd=est)
                if not ok:
                    return False
            return True

        selected = (
            select_escalation_profile(
                state,
                rules,
                current_profile.profile_id,
                router.profiles.keys(),
                after_fallback=after_fallback,
                policy_allows=router.allows,
                capability_check=_escalation_eligible,
                is_hero=is_hero_shot(
                    shot, opening_seconds=self._project.config.planning.opening_seconds
                ),
            )
            if rules
            else None
        )
        if selected is not None or not pose_gravity:
            return selected

        # Consecutive POSE_MISMATCH stills (neutral turnaround pose gravity): escalate to an
        # alternate eligible image profile when no explicit escalation rule matched.
        prior_cycle = [
            a
            for a in state.pass_attempts(after_fallback=after_fallback)
            if a.number > state.strategy_reset_through
        ]
        visited = {
            a.profile_id
            for a in prior_cycle
            if a.profile_id is not None and (a.error is None or is_content_refusal_error(a.error))
        }
        visited.add(current_profile.profile_id)
        multi_cast = shot.type.shows_singer and len(self._manifest.visible_characters(shot)) >= 2
        for pid, prof in router.profiles.items():
            if pid in visited or prof.capabilities.modality != "image":
                continue
            if pid.startswith(("draft", "skin_fix", "upscale", "plates")):
                continue
            if shot.type.shows_singer and not prof.template.accepts("reference_image"):
                continue
            if multi_cast and not prof.template.accepts("reference_image_2"):
                continue
            if router.allows(pid) and _escalation_eligible(pid):
                return pid
        return None

    def _escalation_chain_exhausted(
        self,
        shot: Shot,
        kind: AssetKind,
        state: AssetState,
    ) -> bool:
        """True when an ``exhaust_after_chain`` escalation sequence finished without a pass."""
        if state.pending_strategy is not None or (
            state.director_note and state.director_note.strip()
        ):
            return False
        rules = self._project.config.retry.profile_escalations
        if not any(rule.exhaust_after_chain for rule in rules):
            return False
        router = self._get_router()
        if router is None:
            return False
        with suppress(ConfigError):
            current_profile = self._resolve_profile(shot, kind, apply_legacy_lipsync_rescue=False)
            current_pid = current_profile.profile_id if current_profile is not None else None
            after_fallback = shot.fallback_from is not None and (
                kind is AssetKind.VIDEO or shot.type is ShotType.BROLL
            )
            req_audio = router.effective_requires_audio(shot, kind)
            return is_escalation_chain_exhausted(
                state,
                rules,
                current_pid,
                router.profiles.keys(),
                after_fallback=after_fallback,
                policy_allows=router.allows,
                capability_check=lambda pid: (
                    (prof := router.profiles.get(pid)) is not None
                    and router.satisfies_shot(
                        prof,
                        shot,
                        kind,
                        effective_requires_audio=req_audio,
                        allow_audio_only=req_audio,
                    )
                ),
                is_hero=is_hero_shot(
                    shot, opening_seconds=self._project.config.planning.opening_seconds
                ),
            )
        return False

    def _still_repair_profile(self, shot: Shot) -> ResolvedProfile | None:
        router = self._get_router()
        if router is None:
            return None
        draft = getattr(self, "_draft", False)
        style_ctx = self._style_tags_context()
        with suppress(ConfigError):
            primary = router.resolve(
                shot,
                AssetKind.STILL,
                draft=draft,
                style_tags_context=style_ctx,
                manifest=self._manifest,
            )
            if primary.template.accepts("reference_image") or primary.template.accepts("image"):
                return primary
        fallback_order = ("still", "t2i") if shot.type.shows_singer else ("t2i", "still")
        for pid in (*fallback_order, *router.profiles):
            prof = router.profiles.get(pid)
            if (
                prof is not None
                and prof.capabilities.modality == "image"
                and router.allows(pid)
                and (prof.template.accepts("reference_image") or prof.template.accepts("image"))
            ):
                return prof
        return None

    def _still_repair_template(self, shot: Shot) -> WorkflowTemplate | None:
        """Workflow template capable of in-place still editing (``reference_image`` / ``image``)."""
        prof = self._still_repair_profile(shot)
        if prof is not None:
            return prof.template
        if self._get_router() is not None:
            return None
        if shot.type.shows_singer:
            tpl = self._templates.get("still")
            return (
                tpl
                if tpl is not None and (tpl.accepts("reference_image") or tpl.accepts("image"))
                else None
            )
        t2i = self._templates.get("t2i")
        if t2i is not None and (t2i.accepts("reference_image") or t2i.accepts("image")):
            return t2i
        still = self._templates.get("still")
        if still is not None and (still.accepts("reference_image") or still.accepts("image")):
            return still
        return None

    _HAT_OFF_RE = re.compile(
        r"\b(?:bareheaded|hat[- ]?off|without (?:a |his |her |their )?(?:hat|cap|beanie|fedora)|"
        r"no (?:hat|cap|beanie|fedora)|removed (?:his |her |their )?(?:hat|cap|beanie|fedora))\b",
        re.IGNORECASE,
    )
    _HOOD_DOWN_RE = re.compile(
        r"\b(?:hood[- ]?down|without (?:a |his |her |their )?hood|no hood|"
        r"lowered hood|unhooded)\b",
        re.IGNORECASE,
    )

    def _still_extra_negative_terms(
        self, shot: Shot, resolved: ResolvedShotIntent | None = None
    ) -> list[str]:
        """Still-only structural negative terms appended inside ``render_compiled_attempt``."""
        staging = (
            staging_from_resolved(shot, resolved)
            if resolved is not None
            else resolve_shot_staging(
                self._manifest, shot, overlay_hook=getattr(self, "_overlay_hook", None)
            )
        )
        raw_still = (
            resolved.still_scene if resolved is not None and resolved.still_scene else ""
        ) or effective_shot_still_scene(shot)
        parts: list[str] = list(prompts.extract_negative_exclusions(raw_still))
        if resolved.is_uninhabited_broll if resolved is not None else shot.type is ShotType.BROLL:
            parts.extend(["people", "human figures", "faces"])
        else:
            parts.extend(["vertically squashed body", "stubby legs", "oversized head"])
            if shot.type is not ShotType.LIPSYNC and staging.is_rear:
                parts.extend(["frontal face", "looking at camera"])
            from mvdirector.planning.wardrobe import (
                contains_whole_phrase,
                resolve_character_state,
                shot_prose_context,
            )

            char = self._manifest.character_for(shot.character)
            state = resolve_character_state(char, shot.wardrobe) if char is not None else None
            combined_wardrobe = (
                f"{state.id} {state.description} {raw_still}" if state else raw_still
            )
            prose_ctx = shot_prose_context(
                self._manifest,
                shot,
                still=raw_still,
                motion=resolved.motion_action if resolved is not None else "",
                include_active_accessories=True,
            )
            hat_terms = ("hat", "cap", "beanie", "fedora", "headwear")
            if self._HAT_OFF_RE.search(combined_wardrobe) and not any(
                contains_whole_phrase(t, prose_ctx) for t in hat_terms
            ):
                parts.extend(hat_terms)
            if self._HOOD_DOWN_RE.search(combined_wardrobe) and not contains_whole_phrase(
                "hood", prose_ctx
            ):
                parts.extend(["raised hood", "hood up", "hooded head"])
        return parts

    def _still_negative_prompt(self, shot: Shot, *, profile: ResolvedProfile | None = None) -> str:
        from mvdirector.planning.wardrobe import compute_transition_negative_terms

        parts = [
            self._manifest.visual_bible.negative_prompt,
            *self._still_extra_negative_terms(shot),
            *compute_transition_negative_terms(self._manifest, shot),
        ]
        combined = ", ".join(p.strip(", ") for p in parts if p and p.strip(", "))
        merged = prompts.merge_negative_prompt(combined, self._manifest.visual_bible.exclusions)
        active_profile = profile
        if active_profile is None and self._get_router() is not None:
            with suppress(ConfigError):
                active_profile = self._resolve_profile(shot, AssetKind.STILL)
        if active_profile is not None:
            return prompts.format_negative_prompt(
                merged,
                dialect=active_profile.prompt_dialect,
                supports_nag=active_profile.capabilities.supports_nag,
            )
        return merged

    @staticmethod
    def _sanitize_retry_params(template: WorkflowTemplate, attempt: Attempt) -> dict[str, Any]:
        """Adapt ``ADJUST_PARAMS`` overrides to the active workflow's safe parameter range.

        Distilled workflows (few-step or manual-sigma schedules) either degrade at ``steps=40``
        or use schedule/audio parameters instead of step count.
        """
        raw = dict(attempt.params)
        if attempt.strategy is not RetryStrategy.ADJUST_PARAMS:
            return raw
        if "steps" in raw and template.accepts("steps"):
            default_steps = template.bindings.defaults.get("steps")
            req_steps = raw["steps"]
            if (
                isinstance(default_steps, int)
                and not isinstance(default_steps, bool)
                and 0 < default_steps <= 12
                and isinstance(req_steps, int)
                and not isinstance(req_steps, bool)
            ):
                # Cap distilled workflows (<=12 default steps) to modest +2..1.5x bump.
                max_steps = max(default_steps + 2, int(round(default_steps * 1.5)))
                raw["steps"] = min(req_steps, max_steps)
        if template.accepts("audio_scale") and "audio_scale" not in raw:
            base_scale = template.bindings.defaults.get("audio_scale", 1.0)
            if isinstance(base_scale, (int, float)) and not isinstance(base_scale, bool):
                raw["audio_scale"] = round(min(1.3, float(base_scale) + 0.15), 2)
        if template.accepts("stage2_sigmas") and "stage2_sigmas" not in raw:
            raw["stage2_sigmas"] = "0.90, 0.7250, 0.4219, 0.0"
        return raw

    def _generate_still(
        self,
        shot: Shot,
        attempt: Attempt,
        destination: Path,
        still_refs: list[tuple[str, str, Path]],
        prop_refs: list[tuple[str, Path]],
        *,
        repair_source: Path | None = None,
        used_targets: set[tuple[str, str]] | None = None,
        client: ComfyClient | None = None,
        profile: ResolvedProfile | None = None,
        compiled: CompiledAttempt | None = None,
    ) -> None:
        active_profile = profile
        if active_profile is None:
            if repair_source is not None:
                active_profile = self._still_repair_profile(shot)
            else:
                active_profile = self._resolve_profile(
                    shot, AssetKind.STILL, target_profile_override=attempt.profile_id
                )
        width, height = self._still_target_size(
            shot, active_profile, framing=compiled.framing if compiled is not None else None
        )
        neg_prompt = (
            compiled.negative_prompt
            if compiled is not None
            else self._still_negative_prompt(shot, profile=active_profile)
        )
        params: dict[str, Any] = {
            "positive_prompt": attempt.prompt,
            "negative_prompt": neg_prompt,
            "seed": attempt.seed,
            "width": width,
            "height": height,
            **attempt.params,
        }
        if repair_source is not None:
            template = (
                active_profile.template
                if active_profile is not None
                else self._still_repair_template(shot)
            )
            assert template is not None  # guarded in _attempt
            params.update(self._sanitize_retry_params(template, attempt))
        elif active_profile is not None:
            template = active_profile.template
            params.update(self._sanitize_retry_params(template, attempt))
        else:
            template = self._legacy_still_template(shot, prop_refs)
            params.update(self._sanitize_retry_params(template, attempt))
        raw_mask = params.pop("repair_mask", None)
        raw_markup = params.pop("repair_markup", None)
        if repair_source is not None:
            if raw_mask is None:
                raw_mask = shot.still.param_overrides.get("repair_mask")
            if raw_markup is None:
                raw_markup = shot.still.param_overrides.get("repair_markup")
            if raw_mask is not None and raw_mask != "":
                if not isinstance(raw_mask, str):
                    raise ConfigError(
                        f"repair_mask must be a relative path string, got {raw_mask!r}"
                    )
                mask_path = self._project.path(raw_mask)
                if mask_path.is_file() and template.accepts("mask_image"):
                    params["mask_image"] = self._upload(mask_path, client=client)
            substituted_markup = False
            if raw_markup is not None and raw_markup != "":
                if not isinstance(raw_markup, str):
                    raise ConfigError(
                        f"repair_markup must be a relative path string, got {raw_markup!r}"
                    )
                markup_path = self._project.path(raw_markup)
                if markup_path.is_file():
                    uploaded_markup = self._upload(markup_path, client=client)
                    if template.accepts("markup_image"):
                        params["markup_image"] = uploaded_markup
                    else:
                        substituted_markup = True
                        if template.accepts("image"):
                            params["image"] = uploaded_markup
                        if template.accepts("reference_image"):
                            params["reference_image"] = uploaded_markup
            if not substituted_markup:
                uploaded_source = self._upload(repair_source, client=client)
                if template.accepts("reference_image"):
                    params["reference_image"] = uploaded_source
                if template.accepts("image"):
                    params["image"] = uploaded_source
            for param, role, ref_path in still_refs:
                if role == "repair_source" or param in params:
                    continue
                params[param] = self._upload(ref_path, client=client)
        else:
            for param, _, ref_path in still_refs:
                params[param] = self._upload(ref_path, client=client)
        anchors_enforced = self._project.config.routing.enforce_approved_anchors or bool(
            shot.anchor_asset_ids
        )
        if anchors_enforced and shot.anchor_asset_ids:
            for anchor_id in shot.anchor_asset_ids:
                if "/" in anchor_id:
                    self._project.path(anchor_id)
        if (
            repair_source is None
            and not anchors_enforced
            and shot.continuity is ContinuityMode.REFRAME
            and template.accepts("previous_frame")
            and "previous_frame" not in params
        ):
            handoff = self._previous_handoff_frame(shot)
            if handoff is not None:
                params["previous_frame"] = self._upload(handoff, client=client)
        if repair_source is None:
            self._attach_prop_refs(
                params,
                template,
                prop_refs,
                client=client,
                exclude_param="image",
                used_targets=used_targets,
            )
        self._run_comfy(
            template.render(params),
            template.bindings.output,
            destination,
            client=client,
            job_timeout=template.bindings.job_timeout,
        )

    def _needs_skin_fix(self, prepared: _PreparedAttempt) -> bool:
        """True when an approved singer still qualifies for 1-pass skin_fix refinement."""
        skin_cfg = self._project.config.skin_fix
        shot = prepared.shot
        attempt = prepared.attempt
        if (
            prepared.kind is not AssetKind.STILL
            or prepared.plan.strategy in (RetryStrategy.REPAIR_STILL, RetryStrategy.HANDOFF)
            or not skin_cfg.enabled
            or not shot.type.shows_singer
            or "skin_fix" not in self._templates
            or attempt.qc is None
            or not attempt.qc.passed
            or not prepared.destination.is_file()
        ):
            return False
        skin_template = self._templates["skin_fix"]
        if not skin_template.accepts("image"):
            log.warning(
                "%s skipping skin_fix: workflow 'skin_fix' has no 'image' binding",
                shot.id,
            )
            return False
        return True

    def _still_target_size(
        self,
        shot: Shot,
        profile: ResolvedProfile | None,
        *,
        framing: Framing | None = None,
    ) -> tuple[int, int]:
        return resolve_still_size(
            shot,
            self._manifest,
            self._project.config.video,
            profile=profile,
            draft=self._draft,
            framing=framing,
        )

    def _render_skin_fix(
        self,
        job: _SkinFixJob,
        *,
        client: ComfyClient | None = None,
        sequential: bool = False,
    ) -> None:
        """Run the GPU render portion of skin_fix into a temp file on disk."""
        prepared = job.prepared
        shot = prepared.shot
        attempt = prepared.attempt
        destination = prepared.destination
        skin_cfg = self._project.config.skin_fix
        router = self._get_router()
        skin_profile = router.profiles.get("skin_fix") if router is not None else None
        skin_template = (
            skin_profile.template if skin_profile is not None else self._templates["skin_fix"]
        )
        effective_framing = (
            prepared.compiled.framing
            if prepared.compiled is not None
            else resolve_shot_staging(
                self._manifest, shot, overlay_hook=getattr(self, "_overlay_hook", None)
            ).framing
        )
        width, height = self._still_target_size(shot, skin_profile, framing=effective_framing)
        strength = float(skin_cfg.strength_by_framing.get(effective_framing.value, 0.3))
        job.strength = strength
        params: dict[str, Any] = {
            "image": self._upload(destination, client=client),
            "positive_prompt": attempt.prompt,
            "negative_prompt": self._still_negative_prompt(shot, profile=skin_profile),
            "seed": attempt.seed,
            "width": width,
            "height": height,
        }
        if skin_template.accepts("lora_strength"):
            params["lora_strength"] = strength
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{destination.stem}_skinfix.",
            suffix=destination.suffix or ".png",
            dir=destination.parent,
        )
        os.close(fd)
        skin_dst = Path(tmp_name)
        job.skin_dst = skin_dst
        self._maybe_free_for_profile(
            skin_profile.profile_id if skin_profile is not None else "skin_fix",
            client=client,
            sequential=sequential,
        )
        try:
            self._run_comfy(
                skin_template.render(params),
                skin_template.bindings.output,
                skin_dst,
                client=client,
                job_timeout=skin_template.bindings.job_timeout,
            )
        except (ComfyJobError, MediaToolError) as exc:
            skin_dst.unlink(missing_ok=True)
            job.skin_dst = None
            job.error = str(exc)
            log.warning(
                "%s still skin_fix errored (%s); keeping original approved still", shot.id, exc
            )
        except BaseException:
            skin_dst.unlink(missing_ok=True)
            job.skin_dst = None
            raise

    def _evaluate_skin_fix(self, job: _SkinFixJob) -> None:
        """Run QC on the rendered skin_fix candidate and adopt or reject it."""
        skin_dst = job.skin_dst
        if skin_dst is None or job.error is not None:
            return
        prepared = job.prepared
        shot = prepared.shot
        attempt = prepared.attempt
        destination = prepared.destination
        router = self._get_router()
        skin_profile = router.profiles.get("skin_fix") if router is not None else None
        skin_template = (
            skin_profile.template if skin_profile is not None else self._templates["skin_fix"]
        )
        assert attempt.qc is not None
        try:
            skin_qc = self._check(
                shot,
                AssetKind.STILL,
                skin_dst,
                profile=skin_profile,
                compiled=prepared.compiled,
                prop_refs=prepared.prop_refs,
            )
            orig_qc = attempt.qc
            if skin_qc.passed and (orig_qc.score - skin_qc.score) <= 0.05 + 1e-9:
                os.replace(skin_dst, destination)
                job.skin_dst = None
                attempt.qc = skin_qc
                attempt.params["skin_fix"] = True
                if skin_template.accepts("lora_strength"):
                    attempt.params["skin_fix_lora_strength"] = job.strength
                log.info(
                    "%s still skin_fix adopted (QC %.2f -> %.2f, lora_strength=%.2f)",
                    shot.id,
                    orig_qc.score,
                    skin_qc.score,
                    job.strength,
                )
            else:
                skin_dst.unlink(missing_ok=True)
                job.skin_dst = None
                log.info(
                    "%s still skin_fix rejected (passed=%s, QC %.2f -> %.2f); keeping original",
                    shot.id,
                    skin_qc.passed,
                    orig_qc.score,
                    skin_qc.score,
                )
        except (ComfyJobError, MediaToolError) as exc:
            skin_dst.unlink(missing_ok=True)
            job.skin_dst = None
            log.warning(
                "%s still skin_fix errored (%s); keeping original approved still", shot.id, exc
            )
        except BaseException:
            skin_dst.unlink(missing_ok=True)
            job.skin_dst = None
            raise

    def _maybe_apply_skin_fix(
        self,
        shot: Shot,
        attempt: Attempt,
        destination: Path,
        *,
        client: ComfyClient | None = None,
        sequential: bool = False,
    ) -> None:
        """Run optional 1-pass skin_fix refinement on an approved singer still with QC guard."""
        prepared = _PreparedAttempt(
            shot=shot,
            kind=AssetKind.STILL,
            plan=AttemptPlan(number=attempt.number, strategy=attempt.strategy, seed=attempt.seed),
            attempt=attempt,
            destination=destination,
            prev_attempt=None,
            has_explicit_instruction=False,
        )
        if not self._needs_skin_fix(prepared):
            return
        job = _SkinFixJob(prepared=prepared, cutaway_rescue=None)
        if isinstance(
            getattr(self, "_comfy_provider", None),
            (ProfileAwareComfyProvider, ShotAwareComfyProvider),
        ):
            router = self._get_router()
            skin_profile = router.profiles.get("skin_fix") if router is not None else None
            skin_client, skin_lease = self._acquire_shot_client(
                profile=skin_profile, shot_id=shot.id, asset_kind=AssetKind.STILL
            )
            exc_info: tuple[Any, Any, Any] = (None, None, None)
            try:
                self._render_skin_fix(job, client=skin_client, sequential=False)
            except BaseException:
                exc_info = sys.exc_info()
                raise
            finally:
                self._release_shot_client(skin_client, skin_lease, exc_info)
        else:
            self._render_skin_fix(job, client=client, sequential=sequential)
        self._evaluate_skin_fix(job)

    @staticmethod
    def _template_supports_lipsync_audio(template: WorkflowTemplate) -> bool:
        return template.accepts("audio") or template.accepts("audio_video")

    @staticmethod
    def _profile_latent_max_area(profile: ResolvedProfile | None) -> int:
        """Resolve optional native-latent pixel-area cap from profile extensions."""
        if profile is not None:
            raw = profile.extensions.get("native_latent_max_area")
            if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 256 * 256:
                return raw
        return 832 * 480

    @staticmethod
    def _profile_latent_multiple(profile: ResolvedProfile | None) -> int:
        """Grid multiple for native latent dims (at least 16, respecting profile size_multiple)."""
        if profile is not None:
            mult = profile.resolution.size_multiple
            if isinstance(mult, int) and not isinstance(mult, bool) and mult > 1:
                return math.lcm(16, mult)
        return 16

    @staticmethod
    def _profile_emits_native_latent(profile: ResolvedProfile | None) -> bool:
        """True when a latent-sized workflow outputs directly at native latent dimensions."""
        if profile is None:
            return False
        uses_latent = profile.capabilities.requires_latent_size or (
            profile.template.accepts("latent_width") and profile.template.accepts("latent_height")
        )
        if not uses_latent:
            return False
        raw = profile.extensions.get("emit_native_latent")
        if isinstance(raw, bool):
            return raw
        return not (profile.template.accepts("width") and profile.template.accepts("height"))

    def _video_expected_size(self, profile: ResolvedProfile | None) -> tuple[int, int] | None:
        """Resolve expected rendered video dimensions for VideoQC technical size validation."""
        video = self._project.config.video
        if profile is not None and self._profile_emits_native_latent(profile):
            base_w, base_h = profile.resolve_render_size(
                video.width, video.height, draft=self._draft, fallback_video_cfg=video
            )
            return self._compute_native_latent_size(
                base_w,
                base_h,
                max_area=self._profile_latent_max_area(profile),
                multiple=self._profile_latent_multiple(profile),
            )
        if self._draft:
            return (
                profile.resolve_render_size(
                    video.width, video.height, draft=True, fallback_video_cfg=video
                )
                if profile is not None
                else video.generation_size(draft=True)
            )
        return None

    @staticmethod
    def _compute_native_latent_size(
        width: int, height: int, *, max_area: int = 832 * 480, multiple: int = 16
    ) -> tuple[int, int]:
        """Compute aspect-preserving mod-16 native latent dimensions capped at 480p area.

        Prevents 9:16 portrait or 1:1 square projects from rendering inside a hardcoded
        832x480 landscape latent and stretching during post-decode upscale.
        """
        safe_w = max(multiple, int(width))
        safe_h = max(multiple, int(height))
        area = safe_w * safe_h
        scale = math.sqrt(max_area / area) if area > max_area else 1.0
        lat_w = max(256, int(round((safe_w * scale) / multiple)) * multiple)
        lat_h = max(256, int(round((safe_h * scale) / multiple)) * multiple)
        return (lat_w, lat_h)

    def _generate_duet_speaker_masks(self, shot: Shot, still_path: Path) -> tuple[Path, Path]:
        """Build left/right spatial masks isolating two simultaneous singers from ``still_path``."""
        import numpy as np
        from PIL import Image

        from mvdirector.generation.candidates import atomic_save_png

        safe_shot_id = require_safe_id(shot.id, "shot id")
        mask_1_path = self._project.path(f"assets/stills/{safe_shot_id}_mask_1.png")
        mask_2_path = self._project.path(f"assets/stills/{safe_shot_id}_mask_2.png")

        with Image.open(still_path) as opened:
            img_rgb = opened.convert("RGB")
            w, h = img_rgb.size
            arr = np.asarray(img_rgb)

        split_x = w // 2
        analyzer = self._gates.face_analyzer
        if analyzer is not None:
            try:
                detected = analyzer.faces(arr)
                bboxes = [f.bbox for f in detected if f.bbox is not None]
                if len(bboxes) >= 2:
                    # Pick the two largest faces by area, then sort left-to-right.
                    top_two = sorted(
                        bboxes,
                        key=lambda b: max(0, b[2] - b[0]) * max(0, b[3] - b[1]),
                        reverse=True,
                    )[:2]
                    centers = sorted((b[0] + b[2]) * 0.5 for b in top_two)
                    mid = int(round((centers[0] + centers[1]) * 0.5))
                    split_x = max(1, min(w - 1, mid))
            except Exception as exc:  # noqa: BLE001 - fall back cleanly to frame midpoint
                log.debug(
                    "%s: face-based duet mask split failed (%s); using midpoint", shot.id, exc
                )

        m1 = np.zeros((h, w), dtype=np.uint8)
        m2 = np.zeros((h, w), dtype=np.uint8)
        m1[:, :split_x] = 255
        m2[:, split_x:] = 255
        atomic_save_png(Image.fromarray(m1, mode="L").convert("RGB"), mask_1_path)
        atomic_save_png(Image.fromarray(m2, mode="L").convert("RGB"), mask_2_path)
        return mask_1_path, mask_2_path

    @staticmethod
    def _has_duet_masks(template: WorkflowTemplate) -> bool:
        return (
            template.accepts("audio_2")
            and template.accepts("mask_1")
            and template.accepts("mask_2")
        )

    def _select_lipsync_template(self, shot: Shot, *, is_duet_lipsync: bool) -> WorkflowTemplate:
        ls_tpl = self._templates["lipsync"]
        ls_meta = ls_tpl.effective_profile(profile_id="lipsync")
        ls_caps = ls_meta.capabilities
        if is_duet_lipsync and ls_caps is not None and "duet_audio_masks" not in ls_caps.inputs:
            rescue_tpl = self._templates.get("lipsync_rescue")
            if (
                rescue_tpl is not None
                and self._template_supports_lipsync_audio(rescue_tpl)
                and self._has_duet_masks(rescue_tpl)
            ):
                return rescue_tpl
        if (
            not is_duet_lipsync
            and self._has_severe_lipsync_failure(shot)
            and ls_caps is not None
            and not ls_caps.supports_nag
        ):
            rescue_tpl = self._templates.get("lipsync_rescue")
            if rescue_tpl is not None and self._template_supports_lipsync_audio(rescue_tpl):
                return rescue_tpl
        return ls_tpl

    def _video_template(self, shot: Shot) -> WorkflowTemplate:
        prof = self._resolve_profile(shot, AssetKind.VIDEO)
        if prof is not None:
            return prof.template
        is_lipsync = shot.type is ShotType.LIPSYNC or shot.requires_audio_input
        is_duet_lipsync = is_lipsync and len(self._manifest.singing_characters(shot)) >= 2
        if is_duet_lipsync:
            duet_tpl = self._templates.get("lipsync_duet")
            if duet_tpl is not None and self._template_supports_lipsync_audio(duet_tpl):
                return duet_tpl
        if getattr(self, "_draft", False) and "draft_video" in self._templates:
            draft_tpl = self._templates["draft_video"]
            if not is_lipsync or self._template_supports_lipsync_audio(draft_tpl):
                return draft_tpl
            return self._select_lipsync_template(shot, is_duet_lipsync=is_duet_lipsync)
        is_hero = shot.workflow_class == "hero" or (
            not shot.workflow_class
            and shot.is_opening_at(self._project.config.planning.opening_seconds)
        )
        if is_hero and "hero_video" in self._templates:
            hero_tpl = self._templates["hero_video"]
            if not is_lipsync or self._template_supports_lipsync_audio(hero_tpl):
                return hero_tpl
            return self._select_lipsync_template(shot, is_duet_lipsync=is_duet_lipsync)
        is_broll = shot.workflow_class == "broll" or (
            not shot.workflow_class and shot.type is ShotType.BROLL
        )
        if is_broll and "broll_video" in self._templates:
            broll_tpl = self._templates["broll_video"]
            if not is_lipsync or self._template_supports_lipsync_audio(broll_tpl):
                return broll_tpl
            return self._select_lipsync_template(shot, is_duet_lipsync=is_duet_lipsync)
        if is_lipsync:
            return self._select_lipsync_template(shot, is_duet_lipsync=is_duet_lipsync)
        flf = self._templates.get("flf2v")
        if flf and flf.accepts("end_image") and (
            (shot.end_frame_path or "").strip() or self._is_static_pin_active(shot)
        ):  # fmt: skip
            return flf
        return self._templates["i2v"]

    def _has_severe_lipsync_failure(self, shot: Shot) -> bool:
        """True when a prior video attempt failed lip-sync severely under SyncNet or vitality QC."""
        severe_floor = self._project.config.qc.video.lipsync_severe_hard_min
        for prev in shot.video.pass_attempts(after_fallback=shot.fallback_from is not None):
            if prev.qc is None or prev.qc.passed:
                continue
            for chk in prev.qc.failed_checks:
                if chk.name == "silence_mouth_closure" and chk.hard:
                    return True
                if chk.name == "lipsync":
                    corr = chk.metrics.get("correlation")
                    if (
                        self._project.config.qc.lipsync_backend == "stable_syncnet"
                        and severe_floor > 0.0
                        and corr is not None
                        and corr < severe_floor
                    ):
                        return True
        return False

    @staticmethod
    def _video_uses_audio_video(
        shot: Shot,
        template: WorkflowTemplate,
        *,
        effective_requires_audio: bool | None = None,
    ) -> bool:
        req_audio = (
            effective_requires_audio
            if effective_requires_audio is not None
            else (shot.type is ShotType.LIPSYNC or shot.requires_audio_input)
        )
        return (
            req_audio and template.accepts("audio_video")
        ) or "audio_video" in template.bindings.required

    def _generate_video(
        self,
        shot: Shot,
        attempt: Attempt,
        destination: Path,
        prop_refs: list[tuple[str, Path]],
        *,
        video_refs: list[tuple[str, str, Path]] | None = None,
        used_targets: set[tuple[str, str]] | None = None,
        spot_plate: Path | None = None,
        grade_ref: Path | None = None,
        char_ref_videos: list[tuple[str, str, Path, bool]] | None = None,
        driving_video: Path | None = None,
        context_source: tuple[Shot, Path, int] | None = None,
        client: ComfyClient | None = None,
        profile: ResolvedProfile | None = None,
        compiled: CompiledAttempt | None = None,
    ) -> None:
        video = self._project.config.video
        still = shot.still.selected
        assert still is not None and still.path is not None  # guarded in _run_asset
        still_path = self._project.path(still.path)
        clip_duration = round(shot.audio_slice.end - shot.audio_slice.start, 3)
        router = self._get_router()
        active_profile = profile
        if active_profile is None:
            active_profile = self._resolve_profile(
                shot, AssetKind.VIDEO, target_profile_override=attempt.profile_id
            )
        template = (
            active_profile.template if active_profile is not None else self._video_template(shot)
        )
        effective_requires_audio = (
            router.effective_requires_audio(shot, AssetKind.VIDEO)
            if router is not None
            else (shot.type is ShotType.LIPSYNC or shot.requires_audio_input)
        )
        preroll_s = self._effective_i2v_preroll(
            shot,
            still=still,
            video=video,
            effective_requires_audio=effective_requires_audio,
            driving_video=driving_video,
            context_source=context_source,
            clip_duration=clip_duration,
            active_profile=active_profile,
        )
        render_duration = round(clip_duration + preroll_s, 3)
        if active_profile is not None:
            width, height = active_profile.resolve_render_size(
                video.width, video.height, draft=self._draft, fallback_video_cfg=video
            )
            gen_fps = active_profile.effective_fps(video, is_lipsync=effective_requires_audio)
            gen_frames = active_profile.quantize_frames(
                render_duration,
                fallback_video_cfg=video,
                is_lipsync=effective_requires_audio,
            )
        else:
            width, height = video.generation_size(draft=self._draft)
            tempo_bpm, genre_name = self._analysis_tempo_and_genre()
            gen_fps, gen_frames = self._effective_video_grid(
                shot, video, extra_seconds=preroll_s, tempo_bpm=tempo_bpm, genre=genre_name
            )
        if preroll_s > 0.0:
            actual_grid_sec = gen_frames / max(gen_fps, 1)
            preroll_s = round(max(0.0, min(preroll_s, actual_grid_sec - clip_duration)), 4)
        attempt.preroll_seconds = preroll_s
        # When audio_mirror_pad extends the vocal slice to cover the quantized (e.g. 8n+1) frame
        # grid, pass the padded grid duration so workflow audio trimmers do not chop the
        # mirror-padded tail back down to render_duration.
        workflow_duration = (
            round(max(render_duration, gen_frames / max(gen_fps, 1)), 3)
            if video.audio_mirror_pad and template.accepts("num_frames")
            else render_duration
        )
        allow_nag = active_profile.capabilities.supports_nag if active_profile is not None else True
        if compiled is not None:
            neg_prompt = compiled.negative_prompt
        else:
            fallback_compiled = render_compiled_attempt(
                self._manifest,
                shot,
                resolve_shot_intent(
                    self._manifest,
                    shot,
                    kind=AssetKind.VIDEO,
                    overlay_hook=getattr(self, "_overlay_hook", None),
                    context=ResolveContext(
                        capabilities=active_profile.capabilities
                        if active_profile is not None
                        else None,
                        dialect=active_profile.prompt_dialect
                        if active_profile is not None
                        else None,
                        lipsync_widest_framing=self._project.config.planning.lipsync_widest_framing,
                    ),
                ),
                kind=AssetKind.VIDEO,
                dialect=active_profile.prompt_dialect if active_profile is not None else None,
                capabilities=active_profile.capabilities if active_profile is not None else None,
            )
            neg_prompt = fallback_compiled.negative_prompt
        retry_params = self._sanitize_retry_params(template, attempt)
        params: dict[str, Any] = {
            "positive_prompt": attempt.prompt,
            "negative_prompt": neg_prompt,
            "nag_enabled": bool(
                allow_nag and self._project.config.comfy.nag_enabled and neg_prompt.strip()
            ),
            "lyrics": shot.lyrics,
            "seed": attempt.seed,
            "image": self._upload(still_path, client=client),
            "width": width,
            "height": height,
            "num_frames": gen_frames,
            "duration": workflow_duration,
            "fps": gen_fps,
            **retry_params,
        }
        needs_latent = (
            active_profile is not None and active_profile.capabilities.requires_latent_size
        ) or (template.accepts("latent_width") and template.accepts("latent_height"))
        if needs_latent:
            lat_w, lat_h = self._compute_native_latent_size(
                width,
                height,
                max_area=self._profile_latent_max_area(active_profile),
                multiple=self._profile_latent_multiple(active_profile),
            )
            if template.accepts("latent_width") and template.accepts("latent_height"):
                params.setdefault("latent_width", lat_w)
                params.setdefault("latent_height", lat_h)
            if self._profile_emits_native_latent(active_profile):
                if "width" not in retry_params:
                    params["width"] = lat_w
                if "height" not in retry_params:
                    params["height"] = lat_h
        # Record true native diffusion dimensions strictly from bound parameters (never assuming
        # latent_w/h on workflows that only bind width/height, or draft size on fixed-res graphs).
        if template.accepts("latent_width") and template.accepts("latent_height"):
            attempt.native_width = int(params["latent_width"])
            attempt.native_height = int(params["latent_height"])
        elif template.accepts("width") and template.accepts("height"):
            attempt.native_width = int(params["width"])
            attempt.native_height = int(params["height"])
        else:
            attempt.native_width = None
            attempt.native_height = None
        if shot.motion_speed is not None and template.accepts("motion_speed"):
            params.setdefault("motion_speed", float(shot.motion_speed))
        for param, _, ref_path in video_refs or ():
            params[param] = self._upload(ref_path, client=client)
        if (effective_requires_audio or "audio" in template.bindings.required) and (
            template.accepts("audio") or template.accepts("audio_2")
        ):
            audio_path = (
                self._ensure_conditioning_audio(shot, profile=active_profile)
                if effective_requires_audio
                else self._ensure_audio_slice(shot, profile=active_profile)
            )
            uploaded_audio = self._upload(audio_path, client=client)
            if template.accepts("audio"):
                params["audio"] = uploaded_audio
            is_duet_lipsync = (
                effective_requires_audio and len(self._manifest.singing_characters(shot)) >= 2
            )
            if template.accepts("audio_2") and (
                is_duet_lipsync or "audio_2" in template.bindings.required
            ):
                params["audio_2"] = uploaded_audio
            if (
                template.accepts("mask_1")
                and template.accepts("mask_2")
                and (
                    is_duet_lipsync
                    or "mask_1" in template.bindings.required
                    or "mask_2" in template.bindings.required
                )
            ):
                mask_1_path, mask_2_path = self._generate_duet_speaker_masks(shot, still_path)
                params["mask_1"] = self._upload(mask_1_path, client=client)
                params["mask_2"] = self._upload(mask_2_path, client=client)
                if template.accepts("speaker_mode"):
                    params["speaker_mode"] = "two_speakers"
        if self._video_uses_audio_video(
            shot, template, effective_requires_audio=effective_requires_audio
        ):
            params["audio_video"] = self._upload(
                self._ensure_audio_video_slice(shot, profile=active_profile), client=client
            )
        resolved_char_videos = (
            char_ref_videos
            if char_ref_videos is not None
            else self._collect_character_ref_videos(
                shot, template, effective_requires_audio=effective_requires_audio
            )
        )
        for ref_slot, _label, ref_video_path, _reused in resolved_char_videos:
            params[ref_slot] = self._upload(self._with_audio(ref_video_path), client=client)
        if template.accepts("end_image"):
            if shot.end_frame_path:
                end_path = self._project.path(shot.end_frame_path)
                if end_path.is_file():
                    params["end_image"] = self._upload(end_path, client=client)
            elif self._is_static_pin_active(shot) and still_path.is_file():
                params["end_image"] = self._upload(still_path, client=client)
                attempt.params["flf2v_static_pin"] = True
            elif (
                shot.camera_path_zoom is not None
                and not shot.type.shows_singer
                and still_path.is_file()
            ):
                # Zoomed-crop end guide for empty wide camera moves (disabled on human shots
                # to prevent pose-freezing; inspired by afj176/open-cinema-studio).
                safe_shot_id = require_safe_id(shot.id, "shot id")
                guide_dst = self._project.path(f"assets/stills/{safe_shot_id}_path_guide.png")
                media.zoom_crop_image(still_path, guide_dst, zoom_factor=shot.camera_path_zoom)
                params["end_image"] = self._upload(guide_dst, client=client)
        self._attach_prop_refs(
            params,
            template,
            prop_refs,
            client=client,
            exclude_param="image",
            used_targets=used_targets,
        )
        bound_targets = set(used_targets or ()) | self._targets_for_params(template, params.keys())
        resolved_spot = (
            spot_plate
            if spot_plate is not None
            else self._spot_plate_for(
                shot, template, exclude_param="image", used_targets=bound_targets
            )
        )
        if resolved_spot is not None and "set_spot_image" not in params:
            params["set_spot_image"] = self._upload(resolved_spot, client=client)
            bound_targets.update(self._targets_for_params(template, ("set_spot_image",)))
        resolved_grade = (
            grade_ref
            if grade_ref is not None
            else self._grade_ref_for(template, exclude_param="image", used_targets=bound_targets)
        )
        if resolved_grade is not None and "grade_ref_image" not in params:
            params["grade_ref_image"] = self._upload(resolved_grade, client=client)
        previz = self._previz_for(shot, template)
        if previz is not None:
            params["previz_video"] = self._upload(self._with_audio(previz), client=client)
        previz_depth = self._previz_depth_for(shot, template)
        if previz_depth is not None:
            params["previz_depth_video"] = self._upload(
                self._with_audio(previz_depth), client=client
            )
        resolved_driving = (
            driving_video if driving_video is not None else self._driving_video_for(shot, template)
        )
        if resolved_driving is not None:
            retime_enabled = (
                shot.driving_video_retime
                if shot.driving_video_retime is not None
                else video.driving_video_retime
            )
            if retime_enabled:
                try:
                    driving_upload_path, _retime_plan = retime_driving_video_for_shot(
                        self._project,
                        shot,
                        resolved_driving,
                        analysis=self._load_analysis_cached(),
                        gen_fps=gen_fps,
                        gen_frames=gen_frames,
                    )
                except (MediaToolError, OSError, ValueError) as exc:
                    log.warning(
                        "Failed to retime driving video for %s (%s); using original with audio.",
                        shot.id,
                        exc,
                    )
                    driving_upload_path = self._with_audio(resolved_driving)
            else:
                driving_upload_path = self._with_audio(resolved_driving)
            params["driving_video"] = self._upload(driving_upload_path, client=client)
            if template.accepts("lock_mouth"):
                params["lock_mouth"] = bool(shot.lock_mouth)
            if template.accepts("detect_face"):
                params["detect_face"] = "disable" if shot.lock_mouth else "enable"
        resolved_context = (
            context_source
            if context_source is not None
            else self._context_video_source(shot, template)
        )
        if resolved_context is not None:
            prev_shot, prev_video_path, last_idx = resolved_context
            ctx_path = self._extract_context_video(prev_shot, prev_video_path, last_idx)
            params["context_video"] = self._upload(self._with_audio(ctx_path), client=client)
            if template.accepts("steps"):
                floor_steps = template.bindings.min_chain_steps or 8
                current_steps = self._resolve_effective_steps(template, params)
                params["steps"] = max(current_steps, floor_steps)
            if template.bindings.single_pass_chain and template.accepts("skip_inline_upscale"):
                params["skip_inline_upscale"] = True
        if self._video_params_hook is not None:
            try:
                extra_params = self._video_params_hook(shot, template, dict(params))
            except Exception as exc:  # noqa: BLE001
                log.warning(
                    "video_params_hook failed for shot %s (%s); continuing with defaults.",
                    shot.id,
                    exc,
                )
                extra_params = None
            if extra_params is not None and not isinstance(extra_params, Mapping):
                log.warning(
                    "video_params_hook for shot %s returned %s instead of Mapping; ignoring.",
                    shot.id,
                    type(extra_params).__name__,
                )
                extra_params = None
            if extra_params:
                for key, val in extra_params.items():
                    if not isinstance(key, str) or not key:
                        continue
                    if (
                        key in params
                        or key in _RESERVED_VIDEO_PARAM_KEYS
                        or key.startswith(_RESERVED_VIDEO_PARAM_PREFIXES)
                    ):
                        continue
                    if not template.accepts(key) or val is None:
                        continue
                    if isinstance(val, float) and not math.isfinite(val):
                        log.warning(
                            "video_params_hook for shot %s emitted non-finite float %r for %r; "
                            "ignoring.",
                            shot.id,
                            val,
                            key,
                        )
                        continue
                    if isinstance(val, bool) and _is_numeric_template_param(template, key):
                        log.warning(
                            "video_params_hook for shot %s emitted boolean %r for numeric "
                            "parameter %r; ignoring.",
                            shot.id,
                            val,
                            key,
                        )
                        continue
                    params[key] = val
        self._run_comfy(
            template.render(params),
            template.bindings.output,
            destination,
            client=client,
            job_timeout=template.bindings.job_timeout,
        )

    def _best_prior_video_for_mouth_composite(self, shot: Shot, current_num: int) -> Path | None:
        """Select the strongest current-pass non-rescue video take on disk as upper-face base."""
        best: tuple[float, int, Path] | None = None
        for prev in shot.video._current_pass():
            if prev.number == current_num or not prev.path or prev.error is not None:
                continue
            if prev.regressed or str(prev.profile_id or "").strip().lower() == "lipsync_rescue":
                continue
            if prev.qc and any(
                c.status is CheckStatus.FAILED and c.name not in ("lipsync", "mouth_leak")
                for c in prev.qc.checks
            ):
                continue
            try:
                resolved = self._project.path(prev.path)
            except MVDError:
                continue
            if not resolved.is_file() or resolved.is_symlink():
                continue
            v_sc = [
                c.score
                for c in (prev.qc.checks if prev.qc else ())
                if c.name.startswith("vision_") and c.score is not None and math.isfinite(c.score)
            ]
            rank = sum(v_sc) / len(v_sc) if v_sc else (prev.qc.score if prev.qc else 0.0)
            if best is None or (rank, prev.number) > best[:2]:
                best = (rank, prev.number, resolved)
        return best[2] if best else None

    def _maybe_apply_feathered_mouth_composite(
        self, shot: Shot, attempt: Attempt, dest: Path, *, profile: ResolvedProfile | None = None
    ) -> None:
        """Apply opt-in feathered mouth/chin rescue compositing onto the best prior clip."""
        if not getattr(
            self._project.config.video, "lipsync_rescue_feathered_mouth_composite", False
        ):
            return
        pid = (profile.profile_id if profile else (attempt.profile_id or "")).strip().lower()
        if pid != "lipsync_rescue" or not dest.is_file():
            return
        base_path = self._best_prior_video_for_mouth_composite(shot, attempt.number)
        if base_path is None:
            return
        from mvdirector.errors import DependencyMissing
        from mvdirector.qc.mouth_composite import composite_lipsync_rescue_video

        try:
            res = composite_lipsync_rescue_video(base_path, dest, dest, preserve_audio_from=dest)
            if not res.used_fallback_only and res.frames_composited > 0:
                attempt.params["feathered_mouth_composite"] = True
                attempt.params["feathered_mouth_composite_frames"] = res.frames_composited
                log.info(
                    "%s: feathered mouth composite (%d/%d frames) over %s",
                    shot.id,
                    res.frames_composited,
                    res.frames_total,
                    base_path.name,
                )
        except (DependencyMissing, MediaToolError, OSError, ValueError) as exc:
            log.warning("%s: mouth composite failed (%s); keeping rescue clip.", shot.id, exc)

    def _with_audio(self, video_path: Path) -> Path:
        """``video_path``, or a cached copy of it with a silent audio track to upload instead."""
        with self._media_cache_lock:
            return ensure_upload_audio_track(self._project, video_path)

    def _run_comfy(
        self,
        graph: dict[str, Any],
        output: OutputSpec,
        destination: Path,
        *,
        client: ComfyClient | None = None,
        job_timeout: float | None = None,
    ) -> Path:
        """Render ``graph``, using the content-addressed cache when it can.

        The cache is an optimization, so none of its failure modes may change the outcome of a
        render. `canonical_graph_key` rejects a non-finite float in the graph and `store` rejects
        an empty or symlinked source, both with a bare `ValueError` that `_attempt` does not
        catch (it handles only ComfyJobError/MediaToolError) — so a cache problem used to abort
        the entire run with a traceback, discarding every shot's progress, even though the render
        itself had succeeded. Each cache interaction is now best-effort and logged.
        """
        active_client = self._comfy if client is None else client
        cache_lock = getattr(self, "_cache_lock", nullcontext())
        key: str | None = None
        if self._cache is not None:
            if hasattr(self, "_upload_lock") and hasattr(self, "_primary_upload_table"):
                table = self._upload_table_for(active_client)
                with self._upload_lock:
                    uploaded_local = dict(table.uploaded_local)
                    uploaded_digests = dict(table.uploaded_digests)
            else:
                uploaded_local = self._uploaded_local
                uploaded_digests = self._uploaded_digests
            try:
                key = canonical_graph_key(
                    graph,
                    uploaded_local,
                    uploaded_digests=uploaded_digests,
                    output_node=output.node,
                    extensions=tuple(output.extensions),
                )
            except (ValueError, OSError) as exc:
                log.warning("Skipping ComfyUI cache for this render (unusable key): %s", exc)
            if key is not None:
                try:
                    with cache_lock:
                        hit = self._cache.lookup(key, destination)
                    if hit:
                        return destination
                except (ValueError, OSError) as exc:
                    log.warning("ComfyUI cache lookup failed; rendering instead: %s", exc)
        render_t0 = time.monotonic()
        try:
            result = call_comfy_run(
                active_client,
                graph,
                output,
                destination,
                job_timeout=job_timeout,
                cancel_event=self._effective_cancel_event(),
            )
        finally:
            budget = getattr(self, "_budget", None)
            record_fn = getattr(budget, "record_gpu_seconds", None)
            if callable(record_fn):
                record_fn(time.monotonic() - render_t0)
        if self._cache is not None and key is not None:
            try:
                with cache_lock:
                    self._cache.store(key, result)
            except (ValueError, OSError) as exc:
                log.warning("Could not cache render %s: %s", result.name, exc)
        return result

    def _extra_reference_images(
        self,
        shot: Shot,
        *,
        prop_refs: Sequence[tuple[str, Path]] | None = None,
    ) -> list[tuple[str, Path]]:
        """Reference sheets for the set plate, secondary visible performers, and bound props.

        Places the shared set plate first so VLM prompt-cache prefixes stay reusable across
        consecutive shots in the same physical set. Always forwards the locked set plate to
        Vision QC — even when generation dropped the wide plate on close-ups or via
        ``drop_plate=True`` retry overrides — so real background fixtures, windows, and signage
        are verified against the physical location instead of misclassified as hallucinations.
        """
        extras: list[tuple[str, Path]] = []
        set_plate = self._resolve_set_plate_path(
            shot,
            angle_override=(
                shot.still.retry_override.plate_angle if shot.still.retry_override else None
            ),
        )
        if set_plate is not None:
            set_label, plate_path = set_plate
            extras.append((f"Set: {set_label}", plate_path))
        if shot.type.shows_singer:
            for sec_id, sec_char, sec_state in self._manifest.visible_characters(shot)[1:]:
                sec_ref = sec_char.reference_for(sec_state)
                sec_sheet = (sec_ref.sheet or sec_ref.panel("front")) if sec_ref else None
                if sec_sheet:
                    sec_path = self._project.path(sec_sheet)
                    if sec_path.is_file():
                        label = sec_char.name or sec_id or "performer"
                        extras.append((f"Character: {label}", sec_path))
        if prop_refs is not None:
            qc_by_name = dict(self._prop_paths(shot, for_qc=True, suppress_retry_conflicts=False))
            active_props = [
                (prop_name, qc_by_name.get(prop_name, prop_path))
                for prop_name, prop_path in prop_refs
            ]
        else:
            active_props = self._prop_paths(shot, for_qc=True, suppress_retry_conflicts=True)
        for prop_name, prop_path in active_props:
            extras.append((f"Prop: {prop_name}", prop_path))
        referenced = {name for name, _ in active_props}
        for prop in self._manifest.visual_bible.resolve_props(shot.props):
            if prop.plate or prop.name in referenced:
                continue
            establishing = self._establishing_prop_still(shot, prop.id)
            if establishing is not None:
                extras.append((f"Prop: {prop.name} (establishing still)", establishing))
        return extras

    def _establishing_prop_still(self, shot: Shot, prop_id: str) -> Path | None:
        """The first reviewer-approved still showing ``prop_id`` before ``shot`` (QC-only ref).

        A hero prop without a locked plate is checked against the frame that established it, so
        Vision QC can catch a reinvented silhouette or scale on later cuts.
        """
        earlier = sorted(
            (
                s
                for s in self._manifest.shots
                if s.id != shot.id
                and (s.start, s.index) < (shot.start, shot.index)
                and prop_id in s.props
                and not s.is_flashback
                and s.still.is_reviewer_approved
            ),
            key=lambda s: (s.start, s.index),
        )
        for candidate in earlier:
            attempt = candidate.still.active_attempt()
            if attempt is None or not attempt.path:
                continue
            path = self._project.path(attempt.path)
            if path.is_file():
                return path
        return None

    def _check(
        self,
        shot: Shot,
        kind: AssetKind,
        path: Path,
        *,
        profile: ResolvedProfile | None = None,
        preroll_seconds: float = 0.0,
        compiled: CompiledAttempt | None = None,
        prop_refs: Sequence[tuple[str, Path]] | None = None,
    ) -> QCReport:
        # The vision judge sees the whole reference sheet (every angle). It gets the image as a
        # path, so it works even when face analysis is unavailable.
        reference = self._reference_set(shot) if shot.type.shows_singer else None
        sheet = reference.sheet or reference.panel("front") if reference else None
        ref_candidate = self._project.path(sheet) if sheet else None
        reference_image = (
            ref_candidate if (ref_candidate is not None and ref_candidate.is_file()) else None
        )
        extra_references = self._extra_reference_images(shot, prop_refs=prop_refs)
        identity = self._identity_for(shot)
        if kind is AssetKind.STILL:
            eff_framing = (
                compiled.framing
                if compiled is not None
                else resolve_shot_staging(
                    self._manifest, shot, overlay_hook=getattr(self, "_overlay_hook", None)
                ).framing
            )
            still_size = self._still_target_size(shot, profile, framing=eff_framing)
            wide_ensemble_override = (
                shot.type.shows_singer
                and eff_framing is Framing.WIDE
                and len(self._manifest.visible_characters(shot)) >= WIDE_ENSEMBLE_MIN_MEMBERS
            )
            expected_size = still_size if (self._draft or wide_ensemble_override) else None
        else:
            expected_size = self._video_expected_size(profile)
        if kind is AssetKind.STILL:
            still_extra_kw: dict[str, Any] = {}
            if shot.type is ShotType.LIPSYNC:
                has_compiled_onset = (
                    compiled is not None and compiled.pre_onset_silence_seconds is not None
                )
                if not has_compiled_onset:
                    pre_onset_sec, _ = self._shot_vocal_timing_context(shot)
                    min_sil = (
                        self._project.config.qc.image.lipsync_still_pre_onset_silence_min_seconds
                    )
                    if pre_onset_sec is not None and math.isfinite(pre_onset_sec):
                        still_extra_kw["pre_onset_silence"] = pre_onset_sec >= min_sil
                slice_rel = (shot.audio_slice.path or "").strip() if shot.audio_slice else ""
                if slice_rel:
                    with suppress(ConfigError):
                        cand = self._project.path(slice_rel)
                        if cand.is_file():
                            still_extra_kw["audio_slice"] = cand
            with collect_call_telemetry() as llm_records:
                try:
                    return self._gates.image.evaluate(
                        path,
                        shot,
                        self._manifest,
                        identity,
                        reference_image=reference_image,
                        extra_references=extra_references or None,
                        expected_size=expected_size,
                        compiled=compiled,
                        **still_extra_kw,
                    )
                finally:
                    self._record_qc_llm_spend(shot, kind, llm_records)
        tempo_bpm, genre_name = self._analysis_tempo_and_genre()
        profile_supports_camera_motion = (
            profile.capabilities.supports_camera_motion if profile is not None else True
        )
        profile_outputs_audio = (
            bool(profile.capabilities.outputs_audio) if profile is not None else False
        )
        keep_vision: AbstractContextManager[Any] = (
            keep_vision_after_lipsync_failure()
            if getattr(self, "_pre_escalation_tie_breaker", None) is not None
            and shot.type is ShotType.LIPSYNC
            else nullcontext()
        )
        with collect_call_telemetry() as llm_records, keep_vision:
            try:
                return self._gates.video.evaluate(
                    path,
                    shot,
                    self._manifest,
                    self._ensure_qc_audio_slice(shot, profile=profile),
                    identity,
                    reference_image=reference_image,
                    extra_references=extra_references or None,
                    expected_size=expected_size,
                    prev_tail_frames=self._previous_tail_frames(shot),
                    beat_times=self._beats_for_shot(shot),
                    preroll_seconds=preroll_seconds,
                    tempo_bpm=tempo_bpm,
                    genre=genre_name,
                    supports_camera_motion=profile_supports_camera_motion,
                    compiled=compiled,
                    outputs_audio=profile_outputs_audio,
                )
            finally:
                self._record_qc_llm_spend(shot, kind, llm_records)

    def _effective_video_pass_score(self, shot: Shot) -> float:
        """The pass bar ``VideoGate`` graded ``shot`` against (incl. the opening-hook margin)."""
        qc_cfg = self._project.config.qc
        margin = float(qc_cfg.opening_threshold_margin)
        if margin > 0.0 and shot.is_opening_at(self._project.config.planning.opening_seconds):
            return min(1.0, float(qc_cfg.pass_score) + margin)
        return float(qc_cfg.pass_score)

    def _maybe_run_pre_escalation_tie_breaker(
        self,
        shot: Shot,
        clip_path: Path,
        prior_report: QCReport,
        *,
        attempt_number: int,
        profile: ResolvedProfile | None = None,
    ) -> QCReport:
        """Invoke the optional pre-escalation lip-sync tie-breaker before GPU retry/fallback."""
        hook = getattr(self, "_pre_escalation_tie_breaker", None)
        if hook is None or shot.type is not ShotType.LIPSYNC:
            return prior_report
        qc_cfg = self._project.config.qc
        pass_score = self._effective_video_pass_score(shot)
        if not is_lipsync_only_failure(prior_report, weights=qc_cfg.weights, pass_score=pass_score):
            return prior_report
        projected_cost = estimate_tie_breaker_cost(hook)
        can_afford, reason = self._can_afford_qc_retry(shot, estimated_cost_usd=projected_cost)
        if not can_afford:
            log.warning("%s: skipping pre-escalation lip-sync tie-breaker (%s)", shot.id, reason)
            return prior_report
        try:
            audio_slice = self._ensure_qc_audio_slice(shot, profile=profile)
        except (MediaToolError, ConfigError, OSError) as exc:
            log.debug("%s: tie-breaker skipped (audio slice unavailable: %s)", shot.id, exc)
            return prior_report
        if not clip_path.is_file() or not audio_slice.is_file():
            return prior_report

        request = PreEscalationTieBreakerRequest(
            clip_path=clip_path,
            audio_slice=audio_slice,
            prior_report=prior_report,
            shot=shot,
            manifest=self._manifest,
            attempt_number=attempt_number,
            expected_singers=max(1, len(self._manifest.singing_characters(shot))),
        )
        result = invoke_tie_breaker(hook, request)
        if result.cost_usd > 0.0:
            with self._manifest_lock:
                self._record_qc_retry_cost(shot, result.cost_usd)
                if self._merge_on_save:
                    self._touched_shot_ids.add(shot.id)

        updated = apply_tie_breaker_verdict(
            prior_report,
            result,
            weights=qc_cfg.weights,
            pass_score=pass_score,
        )
        if result.verdict == "pass" and updated.passed:
            log.info(
                "%s video attempt %d rescued by pre-escalation lip-sync tie-breaker "
                "(score %.2f -> %.2f, cost $%.4f)",
                shot.id,
                attempt_number,
                prior_report.score,
                updated.score,
                result.cost_usd,
            )
        elif result.verdict == "fail":
            log.info(
                "%s video attempt %d lip-sync failure confirmed by tie-breaker (cost $%.4f)",
                shot.id,
                attempt_number,
                result.cost_usd,
            )

        if self._prompt_event_sink is not None:
            pid, dialect_id, model_family = self._profile_telemetry_tags(profile)
            tb_cost_delta = 0.0
            if result.cost_usd > 0.0:
                state_lock = getattr(self, "_state_lock", None)
                emitted_map = getattr(self, "_emitted_qc_cost_by_shot", None)
                current_cum = max(0.0, float(getattr(shot, "qc_retry_cost_usd", 0.0) or 0.0))
                if state_lock is not None and emitted_map is not None:
                    with state_lock:
                        prev_cum = emitted_map.get(shot.id, 0.0)
                        tb_cost_delta = round(
                            min(result.cost_usd, max(0.0, current_cum - prev_cum)), 6
                        )
                        if tb_cost_delta > 0.0:
                            emitted_map[shot.id] = round(prev_cum + tb_cost_delta, 6)
                else:
                    tb_cost_delta = result.cost_usd
            action = (
                "retried_passed"
                if result.verdict == "pass" and updated.passed
                else ("retried_failed" if result.verdict == "fail" else "reported")
            )
            meta: dict[str, str | int | float | bool] = {"verdict": result.verdict}
            if result.provider_name:
                meta["provider"] = result.provider_name
            if result.confidence is not None:
                meta["confidence"] = result.confidence
            emit_prompt_event(
                self._prompt_event_sink,
                PromptQualityEvent(
                    stage="qc_retry",
                    modality="motion",
                    shot_id=sanitize_enum_token(shot.id) or "shot",
                    shot_type=shot.type.value,
                    profile_id=pid,
                    dialect_id=dialect_id,
                    model_family=model_family,
                    rule_or_check="lipsync_tiebreaker",
                    severity="info" if action == "retried_passed" else "warning",
                    action_taken=action,
                    attempt_n=max(0, attempt_number),
                    cost_delta_usd=tb_cost_delta,
                    metadata=meta,
                ),
            )
        return updated

    def _previous_tail_frames(self, shot: Shot) -> list[Any] | None:
        """Last 4 played frames of the previous shot when auditing a CONTINUE seam."""
        still = shot.still.selected
        if (
            shot.continuity is not ContinuityMode.CONTINUE
            or still is None
            or still.strategy is not RetryStrategy.HANDOFF
        ):
            return None  # without a handoff still the join is a plain cut, not a seam
        prev = self._previous_shot(shot)
        tail = self._played_tail(prev) if prev is not None else None
        if tail is None:
            return None
        video_path, last_index, _ = tail
        try:
            frames = media.extract_frames(video_path, 128)
        except MediaToolError:
            return None
        end_idx = min(len(frames), last_index + 1)
        return frames[max(0, end_idx - 4) : end_idx] or None

    def _shot_vocal_timing_context(self, shot: Shot) -> tuple[float | None, bool | None]:
        """Resolve ``(pre_onset_silence_seconds, sustained_vowel)`` for LIPSYNC shots."""
        if shot.type is not ShotType.LIPSYNC:
            return None, None
        vd = shot.vocal_dynamics
        pre_onset = vd.pre_onset_silence_seconds if vd is not None else None
        if vd is not None and vd.pre_onset_silence_seconds is not None:
            return pre_onset, vd.sustained_vowel
        sustained: bool | None = True if (vd is not None and vd.sustained_vowel) else None
        analysis = self._load_analysis_cached()
        if analysis is not None:
            if pre_onset is None:
                pre_onset = compute_pre_onset_silence_seconds(shot, analysis)
            if sustained is None:
                sustained = shot_overlaps_vocal_sustain(shot, analysis)
        return pre_onset, sustained

    def _analysis_tempo_and_genre(self) -> tuple[float | None, str | None]:
        """Return cached ``(tempo_bpm, genre)`` from ``analysis.json`` / ``music.genre``."""
        analysis = self._load_analysis_cached()
        tempo: float | None = None
        if analysis is not None and math.isfinite(analysis.tempo_bpm) and analysis.tempo_bpm > 0.0:
            tempo = float(analysis.tempo_bpm)
        override = self._project.config.music.genre
        if override and override != "auto":
            return tempo, override
        if analysis is not None and analysis.genre is not None:
            return tempo, analysis.genre.genre
        return tempo, None

    def _load_analysis_cached(self) -> Analysis | None:
        """Load and cache ``analysis.json`` under ``_state_lock``, returning ``None`` if absent."""
        lock = getattr(self, "_state_lock", nullcontext())
        with lock:
            if not getattr(self, "_analysis_loaded", False):
                try:
                    self._analysis_cache = self._project.load_analysis()
                except Exception:  # noqa: BLE001
                    self._analysis_cache = None
                self._analysis_loaded = True
            return getattr(self, "_analysis_cache", None)

    def _beats_for_shot(self, shot: Shot) -> list[float] | None:
        """Beat timestamps relative to ``shot.audio_slice.start`` for beat-motion telemetry."""
        with self._state_lock:
            if self._analysis_beats is None:
                try:
                    self._analysis_beats = list(self._project.load_analysis().beats)
                except Exception:  # noqa: BLE001
                    self._analysis_beats = []
            beats = self._analysis_beats
        if not beats:
            return None
        start = shot.audio_slice.start
        end = shot.audio_slice.end
        rel = [round(b - start, 4) for b in beats if start <= b <= end]
        return rel if len(rel) >= 2 else None

    @staticmethod
    def _conversion_lock_reason(shot: Shot) -> ConversionLockReason | None:
        """Return why automatic shot-type conversion is blocked for ``shot``, or ``None``."""
        still_locked = shot.still.is_reviewer_approved
        type_locked = shot.user_locked_type
        if still_locked and type_locked:
            return "both"
        if still_locked:
            return "reviewer_approved_still"
        if type_locked:
            return "user_locked_type"
        return None

    def _cutaway_slot_available(self, shot: Shot) -> bool:
        """True if turning ``shot`` into ``broll`` respects ``max_broll_share`` and run limits."""
        with getattr(self, "_manifest_lock", nullcontext()):
            shots = self._manifest.shots
            pos = next((i for i, item in enumerate(shots) if item.id == shot.id), None)
            if pos is None:
                return False
            planning_cfg = self._project.config.planning
            if planning_cfg.video_style is not VideoStyle.VISUAL and (
                planning_cfg.max_broll_share is not None
            ):
                if planning_cfg.max_broll_share <= 0.0:
                    return False
                total_dur = sum(s.duration for s in shots)
                if total_dur > 0.0:
                    broll_dur = sum(
                        s.duration for s in shots if s.type is ShotType.BROLL and s.id != shot.id
                    )
                    if (broll_dur + shot.duration) > (
                        planning_cfg.max_broll_share * total_dur + 1e-6
                    ):
                        return False
            run = 1
            for step in (-1, 1):
                at = pos + step
                while 0 <= at < len(shots) and shots[at].type is ShotType.BROLL:
                    run += 1
                    at += step
            return run <= 2

    def _can_become_cutaway(self, shot: Shot) -> bool:
        """True if turning ``shot`` into ``broll`` is unlocked and respects b-roll limits."""
        if self._conversion_lock_reason(shot) is not None:
            return False
        return self._cutaway_slot_available(shot)

    def _should_rescue_weak_lipsync(self, shot: Shot, attempt: Attempt) -> bool:
        """True when smart_cutaway_rescue should replace a weak lip-sync take with a cutaway."""
        retry_cfg = self._project.config.retry
        if not retry_cfg.smart_cutaway_rescue or shot.type is not ShotType.LIPSYNC:
            return False
        if self._conversion_lock_reason(shot) is not None:
            return False
        if attempt.qc is None:
            return False
        sync_check = next((c for c in attempt.qc.checks if c.name == "lipsync"), None)
        if sync_check is None or "correlation" not in sync_check.metrics:
            return False
        return sync_check.metrics["correlation"] < retry_cfg.smart_cutaway_max_correlation

    def _can_fall_back_to_performance(self, shot: Shot) -> bool:
        router = self._get_router()
        if router is None:
            return "i2v" in self._templates
        probe_shot = shot.model_copy(
            update={
                "type": ShotType.PERFORMANCE,
                "singers": [],
                "requires_audio_input": False,
                "video_role": VideoRole.MULTI_REF_PERFORMANCE,
            }
        )
        try:
            router.resolve(
                probe_shot,
                AssetKind.VIDEO,
                draft=getattr(self, "_draft", False),
                style_tags_context=self._style_tags_context(),
                manifest=self._manifest,
            )
            return True
        except ConfigError:
            return False

    def _can_fall_back_to_broll(self, shot: Shot) -> bool:
        router = self._get_router()
        if router is None:
            return "t2i" in self._templates and "i2v" in self._templates
        probe_shot = shot.model_copy(
            update={
                "type": ShotType.BROLL,
                "character": None,
                "characters": [],
                "singers": [],
                "wardrobe": None,
                "character_wardrobes": {},
                "requires_audio_input": False,
                "image_role": ImageRole.SCENE_STILL,
                "video_role": VideoRole.ATMOSPHERIC_CUTAWAY,
            }
        )
        draft = getattr(self, "_draft", False)
        style_ctx = self._style_tags_context()
        try:
            still_prof = router.resolve(
                probe_shot,
                AssetKind.STILL,
                draft=draft,
                style_tags_context=style_ctx,
                manifest=self._manifest,
            )
            if self._missing_required_still_asset(probe_shot, still_prof.template) is not None:
                return False
            router.resolve(
                probe_shot,
                AssetKind.VIDEO,
                draft=draft,
                style_tags_context=style_ctx,
                manifest=self._manifest,
            )
            return True
        except ConfigError:
            return False

    def _is_lead_vocal_lipsync_shot(self, shot: Shot) -> bool:
        """True when a lip-sync shot sits over active lead vocals or explicit singers."""
        if shot.type is not ShotType.LIPSYNC:
            return False
        if shot.singers:
            return True
        analysis = self._load_analysis_cached()
        if analysis is None:
            return False
        if any(w.overlap(shot.start, shot.end) > 0.0 for w in analysis.vocal_windows):
            return True
        if analysis.stems is not None:
            for track in analysis.stems.stems:
                if track.role in ("lead_vocals", "vocals") and any(
                    span.overlap(shot.start, shot.end) > 0.0 for span in track.active_spans
                ):
                    return True
        return False

    @staticmethod
    def _has_evaluated_failed_clip(shot: Shot, state: AssetState) -> bool:
        """True when the current pass has at least one produced, QC-evaluated failed clip."""
        after_fallback = shot.fallback_from is not None
        return any(
            a.number > state.strategy_reset_through
            and a.error is None
            and a.qc is not None
            and not a.qc.passed
            for a in state.pass_attempts(after_fallback=after_fallback)
        )

    def _shot_failed_on_background_drift(self, shot: Shot, state: AssetState) -> bool:
        """True when the latest evaluated pass attempt failed purely on background drift."""
        after_fallback = shot.fallback_from is not None
        evaluated = [
            a
            for a in state.pass_attempts(after_fallback=after_fallback)
            if a.number > state.strategy_reset_through and a.error is None and a.qc is not None
        ]
        if not evaluated:
            return False
        return classify_video_lipsync_failure(evaluated[-1].qc) == "background_drift"

    def _infer_exhausted_model_limit(
        self, shot: Shot, kind: AssetKind, state: AssetState
    ) -> ModelLimitInfo | None:
        """Attach ModelLimitInfo when retries exhaust on persistent motion/lipsync limits."""
        if kind is not AssetKind.VIDEO:
            return None
        after_fallback = shot.fallback_from is not None
        evaluated = [
            a
            for a in state.pass_attempts(after_fallback=after_fallback)
            if a.number > state.strategy_reset_through and a.error is None and a.qc is not None
        ]
        if not evaluated:
            return None
        if shot.type is not ShotType.LIPSYNC:
            return self._infer_complex_motion_limit(shot, evaluated)
        failure_kind = classify_video_lipsync_failure(evaluated[-1].qc)
        if failure_kind == "background_drift":
            return model_limit_info("background_drift")
        if failure_kind in ("lipsync_tracking", "mixed") and (
            self._is_lead_vocal_lipsync_shot(shot)
            or self._project.config.retry.lipsync_fallback_mode == "broll"
        ):
            return model_limit_info("lipsync_tracking")
        return self._infer_complex_motion_limit(shot, evaluated)

    @staticmethod
    def _infer_complex_motion_limit(shot: Shot, evaluated: list[Attempt]) -> ModelLimitInfo | None:
        if len(evaluated) < 2 or not all(is_visual_motion_failure(a.qc) for a in evaluated[-2:]):
            return None
        if is_complex_timing_or_prop_motion(shot)[0]:
            return model_limit_info("complex_timing_or_prop_manipulation")
        if shot.video.prompt_override and shot.spec is not None:
            orig_facts = current_motion_facts(shot.spec)
            if orig_facts is not None and orig_facts.complex_prop_or_timing is True:
                return model_limit_info("complex_timing_or_prop_manipulation")
        return None

    def _can_fall_back_from_lipsync(self, shot: Shot, state: AssetState | None = None) -> bool:
        video_state = shot.video if state is None else state
        if self._conversion_lock_reason(shot) is not None or not self._has_evaluated_failed_clip(
            shot, video_state
        ):
            return False
        wants_broll = self._project.config.retry.lipsync_fallback_mode == "broll"
        if wants_broll and self._can_become_cutaway(shot):
            return self._can_fall_back_to_broll(shot) and self._can_afford_fallback_conversion(
                shot, prefer_broll=True
            )
        if wants_broll and self._project.config.planning.max_broll_share is None:
            return False
        return self._can_fall_back_to_performance(shot) and self._can_afford_fallback_conversion(
            shot, prefer_broll=False
        )

    def _build_suggested_rescue(
        self,
        shot: Shot,
        kind: AssetKind,
        state: AssetState,
        *,
        best: Attempt | None,
    ) -> RescueSuggestion | None:
        """Build an opt-in rescue suggestion when creator locks blocked automatic conversion."""
        if (
            kind is not AssetKind.VIDEO
            or shot.type is not ShotType.LIPSYNC
            or not self._project.config.retry.lipsync_fallback
            or self._shot_failed_on_background_drift(shot, state)
        ):
            return None
        lock = self._conversion_lock_reason(shot)
        if lock is None:
            return None
        conversion_options: list[RescueOption] = []
        if self._can_fall_back_to_performance(shot):
            conversion_options.append("switch_to_performance")
        if self._can_fall_back_to_broll(shot):
            conversion_options.append("convert_to_cutaway")
        if not conversion_options:
            return None
        options: list[RescueOption] = (
            ["keep_best_take", *conversion_options]
            if best is not None
            else list(conversion_options)
        )
        wants_broll = self._project.config.retry.lipsync_fallback_mode == "broll"
        if best is not None:
            recommended: RescueOption = "keep_best_take"
        elif wants_broll and "convert_to_cutaway" in options and self._cutaway_slot_available(shot):
            recommended = "convert_to_cutaway"
        elif "switch_to_performance" in options:
            recommended = "switch_to_performance"
        else:
            recommended = options[0]
        lock_desc = {
            "reviewer_approved_still": "its storyboard frame is reviewer-approved",
            "user_locked_type": "its shot type is creator-locked",
            "both": "both its storyboard frame and shot type are creator-locked",
        }[lock]
        return RescueSuggestion(
            blocked_by=lock,
            suggested_options=options,
            recommended=recommended,
            reason=(
                f"Automatic shot-type conversion was skipped because {lock_desc}. "
                "Choose whether to keep the best rendered take or convert explicitly."
            ),
        )

    def _can_restart_still(self, shot: Shot) -> bool:
        router = self._get_router()
        if router is None:
            still_template_key = "still" if shot.type.shows_singer else "t2i"
            return still_template_key in self._templates
        try:
            router.resolve(
                shot,
                AssetKind.STILL,
                draft=getattr(self, "_draft", False),
                style_tags_context=self._style_tags_context(),
                manifest=self._manifest,
            )
            return True
        except ConfigError:
            return False

    def _begin_cutaway_rescue(
        self,
        shot: Shot,
        state: AssetState,
        *,
        on_fail: str,
        passed_attempt: Attempt | None = None,
    ) -> _CutawayRescueContext | None:
        """Reserve a cutaway slot under ``_manifest_lock`` and snapshot ``shot`` for rollback."""
        if self._conversion_lock_reason(shot) is not None:
            return None
        if not self._can_afford_fallback_conversion(shot, prefer_broll=True):
            return None
        with self._manifest_lock:
            if (
                self._conversion_lock_reason(shot) is not None
                or not self._can_become_cutaway(shot)
                or not self._can_fall_back_to_broll(shot)
            ):
                return None
            # Snapshot mutable shot fields so a failed cutaway still or exception rolls back
            # cleanly. Mutating shot.type to BROLL under _manifest_lock also reserves this
            # slot against adjacent parallel workers checking the 2-cutaway run cap.
            snapshot = _CutawayShotSnapshot(
                fallback_from=shot.fallback_from,
                type=shot.type,
                continuity=shot.continuity,
                setting=shot.setting,
                framing=shot.framing,
                camera_angle=shot.camera_angle,
                look_direction=shot.look_direction,
                ots_shoulder=shot.ots_shoulder,
                props=list(shot.props),
                allow_cuts=shot.allow_cuts,
                lock_mouth=shot.lock_mouth,
                character=shot.character,
                characters=list(shot.characters),
                singers=list(shot.singers),
                wardrobe=shot.wardrobe,
                character_wardrobes=dict(shot.character_wardrobes),
                still_prompt=shot.still_prompt,
                motion_prompt=shot.motion_prompt,
                spec=shot.spec.model_copy(deep=True) if shot.spec is not None else None,
                still=shot.still.model_copy(deep=True),
                image_role=shot.image_role,
                video_role=shot.video_role,
                requires_audio_input=shot.requires_audio_input,
                image_profile=shot.image_profile,
                video_profile=shot.video_profile,
                composited_surface=shot.composited_surface,
            )
            try:
                shot.fallback_from, shot.type = shot.type, ShotType.BROLL
                shot.continuity = ContinuityMode.CUT
                shot.character = None
                shot.characters = []
                shot.singers = []
                shot.wardrobe = None
                shot.character_wardrobes = {}
                shot.image_role = ImageRole.SCENE_STILL
                shot.video_role = VideoRole.ATMOSPHERIC_CUTAWAY
                shot.requires_audio_input = False
                shot.image_profile = None
                shot.video_profile = None
                cast = dict(self._manifest.characters)
                if not cast and (
                    self._manifest.character.name.strip()
                    or self._manifest.character.appearance.strip()
                ):
                    cast = {"lead": self._manifest.character}
                avoid_props: list[str] = []
                shot_idx = next(
                    (i for i, s in enumerate(self._manifest.shots) if s.id == shot.id),
                    -1,
                )
                sec_key = (shot.section or "").strip().casefold()
                for idx, other in enumerate(self._manifest.shots):
                    if idx == shot_idx or other.type is not ShotType.BROLL or not other.props:
                        continue
                    same_section = (
                        bool(sec_key) and (other.section or "").strip().casefold() == sec_key
                    )
                    adjacent = shot_idx >= 0 and abs(idx - shot_idx) == 1
                    if same_section or adjacent:
                        avoid_props.extend(other.props)
                apply_rule_based_cutaway(
                    shot,
                    self._manifest.visual_bible,
                    characters=cast or None,
                    allow_bible_prop_lookup=True,
                    avoid_prop_ids=avoid_props or None,
                )
                shot.still.reset(
                    self._project.config.attempt_budget(shot.start, kind=AssetKind.STILL)
                )
                shot.still.prompt_override = None
                shot.still.param_overrides = {}
            except BaseException:
                _apply_cutaway_snapshot(shot, snapshot)
                raise
            return _CutawayRescueContext(
                shot=shot,
                video_state=state,
                snapshot=snapshot,
                on_fail=on_fail,
                passed_attempt=passed_attempt,
            )

    def _restore_cutaway_rescue(
        self,
        ctx: _CutawayRescueContext,
        *,
        preserve_passed_video_on_abort: bool = False,
    ) -> None:
        """Idempotently roll back a cutaway rescue snapshot."""
        should_complete = False
        with self._manifest_lock:
            if ctx.restored:
                return
            ctx.restored = True
            _apply_cutaway_snapshot(ctx.shot, ctx.snapshot)
            should_complete = (
                preserve_passed_video_on_abort
                and ctx.on_fail == "keep_passed_video"
                and ctx.passed_attempt is not None
                and ctx.video_state.status is AssetStatus.PENDING
            )
        if should_complete and ctx.passed_attempt is not None:
            self._complete_passed_attempt(
                ctx.shot, AssetKind.VIDEO, ctx.video_state, ctx.passed_attempt
            )

    def _commit_cutaway_rescue(self, ctx: _CutawayRescueContext) -> None:
        """Finalize conversion to b-roll after the cutaway still passes QC."""
        shot = ctx.shot
        state = ctx.video_state
        with self._manifest_lock:
            ctx.restored = True  # committed; must not roll back
            # The lip-sync clips animate the replaced singer still, not the new cutaway.
            state.reset(
                self._project.config.attempt_budget(shot.start, kind=AssetKind.VIDEO),
                supersede=True,
            )
            state.prompt_override = None
            state.param_overrides = {}
            shot.review = Review()
            self._persist_manifest(shot.id)
        log.warning(
            "%s: weak/exhausted lip-sync rescued as a b-roll cutaway (within 2-cutaway limit)",
            shot.id,
        )
        self._emit(RunEvent("shot_converted", shot_id=shot.id, asset=AssetKind.VIDEO.value))

    def _convert_lipsync_to_broll(
        self,
        shot: Shot,
        state: AssetState,
        *,
        client: ComfyClient | None = None,
    ) -> bool:
        """Convert a weak or exhausted singing shot into a cutaway if within the cutaway run cap.

        Credits & Attribution:
            Smart Cutaway rescue prioritizing weak-lip-sync singing shots inspired by
            ``VisualFrisson/ComfyUI-OneShotMV`` (``fv/broll.py``).
        """
        passed_attempt = (
            state.attempts[-1]
            if state.attempts and state.attempts[-1].qc and state.attempts[-1].qc.passed
            else None
        )
        ctx = self._begin_cutaway_rescue(
            shot, state, on_fail="keep_passed_video", passed_attempt=passed_attempt
        )
        if ctx is None:
            return False
        try:
            self._run_asset(shot, AssetKind.STILL, client=client)
        except (ConfigError, WorkflowBindingError) as exc:
            self._emit_routing_error(shot, AssetKind.STILL, exc, action_taken="rolled_back")
            log.warning(
                "%s: cutaway rescue still failed workflow resolution (%s); rolling back.",
                shot.id,
                exc,
            )
            self._restore_cutaway_rescue(ctx)
            return False
        except BaseException:
            self._restore_cutaway_rescue(ctx, preserve_passed_video_on_abort=True)
            raise
        if shot.still.status is not AssetStatus.PASSED:
            self._restore_cutaway_rescue(ctx)
            return False
        self._commit_cutaway_rescue(ctx)
        return True

    def _keep_vision_passing_singing_take(
        self, shot: Shot, state: AssetState, *, suggest_rescue: bool = True
    ) -> bool:
        """Keep an exhausted singing shot's best take that failed only the lip-sync check.

        The mouth-vs-vocal measurement misreads soft, whispered and reverb-heavy vocals
        (correlation 0.00 on clips a person judges in sync), so when Vision QC passed a take
        that lip-sync alone rejected, falling back to a non-singing shot would throw away the
        better clip. The take is selected and the shot goes to review instead.
        """
        if not self._project.config.retry.keep_vision_passing_lipsync:
            return False
        with self._manifest_lock:
            if shot.type is not ShotType.LIPSYNC:
                return False
            take = state.best_lipsync_only_failure()
            if take is None:
                return False
            # Do not silently keep a severely out-of-sync SyncNet take (corr < severe_hard_min).
            severe_floor = self._project.config.qc.video.lipsync_severe_hard_min
            if (
                self._project.config.qc.lipsync_backend == "stable_syncnet"
                and severe_floor > 0.0
                and take.qc is not None
            ):
                ls_chk = next((c for c in take.qc.checks if c.name == "lipsync"), None)
                corr = ls_chk.metrics.get("correlation") if ls_chk is not None else None
                if corr is not None and corr < severe_floor:
                    return False
            state.status = AssetStatus.EXHAUSTED
            state.selected_attempt = take.number
            state.clear_pending_overrides()
            state.reviewer_reset = False
            state.suggested_rescue = (
                self._build_suggested_rescue(shot, AssetKind.VIDEO, state, best=take)
                if suggest_rescue
                else None
            )
            self._persist_manifest(shot.id)
        log.warning(
            "%s: lip-sync QC rejected every take, but attempt %d passed Vision QC, so it is kept "
            "as a singing take for review instead of falling back to a non-singing shot",
            shot.id,
            take.number,
        )
        self._emit(
            RunEvent(
                "asset_exhausted",
                asset=AssetKind.VIDEO.value,
                shot_id=shot.id,
                attempt=take.number,
                generations_used=self._budget.used,
            )
        )
        return True

    def _fall_back_from_lipsync(
        self,
        shot: Shot,
        state: AssetState,
        *,
        client: ComfyClient | None = None,
    ) -> bool:
        """Convert an exhausted singing shot to b-roll or performance per fallback config."""
        if (
            not self._project.config.retry.lipsync_fallback
            or shot.type is not ShotType.LIPSYNC
            or not self._has_evaluated_failed_clip(shot, state)
            or self._shot_failed_on_background_drift(shot, state)
            or not self._can_fall_back_from_lipsync(shot, state)
        ):
            return False
        if self._project.config.retry.lipsync_fallback_mode == "broll":
            if self._can_become_cutaway(shot) and self._convert_lipsync_to_broll(
                shot, state, client=client
            ):
                return True
            if self._project.config.planning.max_broll_share is not None:
                return self._fall_back_to_performance(shot, state)
            return False
        return self._fall_back_to_performance(shot, state)

    def _fall_back_to_performance(self, shot: Shot, state: AssetState) -> bool:
        """Turn a singing shot that could not be made into one where the singer is not singing.

        The still stays; the video is rendered again as a performance shot, which needs no
        lip-sync and so does not depend on the face being tracked. Earlier attempts stay in
        the history.
        """
        if (
            not self._project.config.retry.lipsync_fallback
            or shot.type is not ShotType.LIPSYNC
            or self._conversion_lock_reason(shot) is not None
            or not self._can_fall_back_to_performance(shot)
            or not self._can_afford_fallback_conversion(shot, prefer_broll=False)
        ):
            return False
        with self._manifest_lock:
            if self._conversion_lock_reason(shot) is not None:
                return False
            shot.fallback_from, shot.type = shot.type, ShotType.PERFORMANCE
            shot.singers = []
            shot.lock_mouth = True
            shot.requires_audio_input = False
            shot.video_role = VideoRole.MULTI_REF_PERFORMANCE
            from mvdirector.models import MouthStateMode

            update_shot_spec(
                shot,
                motion_action="The singer moves naturally with the music.",
                mouth_state=MouthStateMode.CLOSED,
            )
            # Retire the lip-sync takes: they are not candidates for the performance shot, and
            # an INITIAL take opened after an earlier still replacement would otherwise be read
            # as the fallback boundary, pulling a lip-sync clip into the performance pass.
            state.reset(
                self._project.config.attempt_budget(shot.start, kind=AssetKind.VIDEO),
                supersede=True,
            )
            state.prompt_override = None
            state.param_overrides = {}
            shot.review = Review()
            self._persist_manifest(shot.id)
        log.warning(
            "%s: no usable lip-sync video, so it is now a performance shot (the singer on "
            "camera, not singing)",
            shot.id,
        )
        self._emit(RunEvent("shot_converted", shot_id=shot.id, asset=AssetKind.VIDEO.value))
        return True

    def _maybe_restart_still_on_character_fail(
        self, shot: Shot, state: AssetState, attempt: Attempt
    ) -> bool:
        """Restart from a regenerated still when video attempt 1 fails character or frame-1 QC."""
        retry = self._project.config.retry
        if (
            not (retry.restart_still_on_character_fail or retry.restart_still_on_frame1_defect)
            or not self._can_restart_still(shot)
            or attempt.error is not None
            or attempt.qc is None
            or attempt.qc.passed
            or shot.continuity is ContinuityMode.CONTINUE
        ):
            return False
        after_fallback = shot.fallback_from is not None
        non_infra_attempts = sum(
            1
            for a in state.pass_attempts(after_fallback=after_fallback)
            if not self._is_infra_error_attempt(a)
        )
        if non_infra_attempts != 1:
            return False
        char_fail = (
            next(
                (c for c in attempt.qc.failed_checks if c.name == "vision_character" and c.hard),
                None,
            )
            if retry.restart_still_on_character_fail
            else None
        )
        frame1_fail = (
            _find_frame1_defect_check(attempt.qc.failed_checks)
            if (
                char_fail is None
                and retry.restart_still_on_frame1_defect
                and not shot.still.is_reviewer_approved
            )
            else None
        )
        trigger_check = char_fail or frame1_fail
        if trigger_check is None:
            return False
        is_char_restart = char_fail is not None
        if not self._can_afford_still_restart(shot):
            return False
        with self._manifest_lock:
            # A reviewer-approved still is a human decision: never wipe it automatically, even
            # when the video fails on character/identity checks.
            if shot.still.is_reviewer_approved:
                return False
            if shot.still_restarts >= retry.max_still_restarts:
                return False
            shot.still_restarts += 1
            still_budget = self._project.config.attempt_budget(shot.start, kind=AssetKind.STILL)
            video_budget = self._project.config.attempt_budget(shot.start, kind=AssetKind.VIDEO)
            shot.still.reset(still_budget, keep_override=True)
            note_parts = [
                part.strip()
                for part in (trigger_check.detail, trigger_check.fix_hint or "")
                if part and part.strip()
            ]
            if note_parts:
                prefix = (
                    "Video attempt 1 failed character likeness; fix in still: "
                    if is_char_restart
                    else "Video attempt 1 failed due to a defect already present in frame 1; "
                    "fix in still: "
                )
                shot.still.director_note = prefix + " ".join(note_parts)
            state.reset(video_budget, supersede=True)
            self._persist_manifest(shot.id)
        self._emit(
            RunEvent(
                "asset_restarted",
                asset=AssetKind.VIDEO.value,
                shot_id=shot.id,
                attempt=attempt.number,
                generations_used=self._budget.used,
            )
        )
        log.warning(
            "%s video attempt 1 failed %s (%s); restarting from a new still (restart %d/%d)",
            shot.id,
            "vision_character" if is_char_restart else f"frame-1 {trigger_check.name}",
            trigger_check.detail or ("character mismatch" if is_char_restart else "frame-1 defect"),
            shot.still_restarts,
            retry.max_still_restarts,
        )
        return True

    def _should_bail_out_plateau(
        self,
        shot: Shot,
        kind: AssetKind,
        state: AssetState,
        *,
        attempts_in_run: int,
    ) -> bool:
        """Stop retrying early when all strategies have been tried and QC is stuck in a plateau."""
        if attempts_in_run < 2:
            return False
        if state.pending_strategy is not None or (
            state.director_note and state.director_note.strip()
        ):
            return False
        after_fallback = shot.fallback_from is not None and (
            kind is AssetKind.VIDEO or shot.type is ShotType.BROLL
        )
        can_repair = kind is AssetKind.STILL and self._still_repair_template(shot) is not None
        if can_repair and self._policy.can_repair_still(state, after_fallback=after_fallback):
            return False
        with suppress(ConfigError):
            current_profile = self._resolve_profile(shot, kind, apply_legacy_lipsync_rescue=False)
            available_escalation = self._available_escalation(shot, kind, current_profile)
            if available_escalation is not None:
                return False
            # Let the hard per-shot USD cap take precedence over soft plateau/diminishing bailout
            # so exhausted_reason="qc_cost_limit" is recorded and paid fallbacks stay blocked.
            if self._project.config.retry.max_qc_cost_per_shot_usd is not None:
                preview_plan = self._preview_plan(
                    shot,
                    kind,
                    can_repair=can_repair,
                    available_escalation=available_escalation,
                )
                attempt_profile = self._profile_for_plan(shot, kind, preview_plan, current_profile)
                _, cost_block = self._qc_cost_budget_check(
                    shot, kind, state, preview_plan, attempt_profile
                )
                if cost_block is not None:
                    return False
        diminishing_fn = (
            self._policy.is_diminishing_return
            if isinstance(self._policy, RetryPolicy)
            else getattr(self._policy, "is_diminishing_return", None)
        )
        if (
            kind is AssetKind.VIDEO
            and callable(diminishing_fn)
            and diminishing_fn(state, kind, after_fallback=after_fallback) is True
        ):
            log.warning(
                "%s %s: diminishing QC return detected after %d attempts (score gain below "
                "threshold); stopping retries early and selecting best attempt",
                shot.id,
                kind.value,
                len(state.attempts),
            )
            return True
        if not self._policy.is_plateaued(state, after_fallback=after_fallback):
            return False
        log.warning(
            "%s %s: QC plateau detected after %d attempts (same hard failures with no score "
            "gain); stopping retries early and selecting best attempt",
            shot.id,
            kind.value,
            len(state.attempts),
        )
        return True

    def _prior_passing_still_for_restart(self, shot: Shot) -> Attempt | None:
        """Return the highest-scoring live QC-passed still attempt on disk, if any."""
        if shot.still_restarts <= 0 or shot.review.decision is ReviewDecision.REJECTED:
            return None
        passing = [
            a
            for a in shot.still._live(shot.still.attempts)
            if a.error is None
            and a.qc is not None
            and a.qc.passed
            and a.path
            and self._project.path(a.path).is_file()
        ]
        if not passing:
            return None
        return max(passing, key=lambda a: (a.qc.score, a.number))  # type: ignore[union-attr]

    def _settle_blocked_still_restart(self, shot: Shot) -> bool:
        """Send a still whose automatic restart can no longer run to review.

        After a still restart, the video waits for the new still to pass. When that restart is
        blocked for a lasting reason (its attempts are used up or a model limit was hit) and no
        earlier still passed QC, the still used to stay ``PENDING`` forever: never retried, never
        exhausted, never queued for review, so the video was stranded too. Marking it
        ``EXHAUSTED`` (best attempt kept) puts the shot in the review queue, where a person can
        accept a still or reject the shot. A failed still is never auto-passed: videos only
        render from stills that passed QC or were accepted by a reviewer.

        A repeated identical error (a missing model, a dead endpoint) deliberately stays
        ``PENDING`` so the next run retries once the environment is fixed.
        """
        still = shot.still
        if still.status is not AssetStatus.PENDING or shot.still_restarts <= 0:
            return False
        if shot.review.decision is ReviewDecision.REJECTED:
            return False  # a rejected shot is regenerated by the reject flow, not re-reviewed
        if not still.attempts or self._same_error_twice(still, still.attempts[-1]):
            return False
        model_limit = self._detect_model_limit(shot, AssetKind.STILL, still)
        attempts_used_up = self._asset_attempts_exhausted(
            shot,
            AssetKind.STILL,
            still,
            run_start_attempt=still.strategy_reset_through,
        )
        if model_limit is None and not attempts_used_up:
            return False
        self._mark_exhausted(shot, AssetKind.STILL, still, model_limit=model_limit)
        return True

    def _still_restart_blocked(self, shot: Shot) -> bool:
        """True when an automatic still restart already hit a stopping condition."""
        still_state = shot.still
        if still_state.attempts and self._same_error_twice(still_state, still_state.attempts[-1]):
            return True
        if self._detect_model_limit(shot, AssetKind.STILL, still_state) is not None:
            return True
        return self._asset_attempts_exhausted(
            shot,
            AssetKind.STILL,
            still_state,
            run_start_attempt=still_state.strategy_reset_through,
        )

    def _restore_prior_passing_still(self, shot: Shot) -> bool:
        """Restore a prior QC-passed still when an automatic still restart fails."""
        if shot.still_restarts <= 0 or shot.still.status is AssetStatus.PASSED:
            return False
        prior = self._prior_passing_still_for_restart(shot)
        if prior is None:
            return False
        with self._manifest_lock:
            shot.still.status = AssetStatus.PASSED
            shot.still.selected_attempt = prior.number
            shot.still.director_note = None
            shot.still.clear_pending_overrides()
            shot.still.reviewer_reset = False
            shot.still_restarts = max(
                shot.still_restarts, self._project.config.retry.max_still_restarts
            )
            self._persist_manifest(shot.id)
        log.warning(
            "%s still restart failed; restoring prior QC-passed still attempt %d (%s) "
            "so video can proceed",
            shot.id,
            prior.number,
            prior.path,
        )
        self._emit(
            RunEvent(
                "asset_passed",
                asset=AssetKind.STILL.value,
                shot_id=shot.id,
                attempt=prior.number,
            )
        )
        return True

    def _detect_model_limit(
        self, shot: Shot, kind: AssetKind, state: AssetState
    ) -> ModelLimitInfo | None:
        after_fallback = shot.fallback_from is not None and (
            kind is AssetKind.VIDEO or shot.type is ShotType.BROLL
        )
        info = detect_model_limit(state, after_fallback=after_fallback)
        if info is not None:
            log.warning(
                "%s %s: detected persistent %s limit (%s) after 2 consecutive failures; "
                "stopping retries for customer choice",
                shot.id,
                kind.value,
                info.label,
                info.category,
            )
        return info

    def _stop_on_unverifiable_vision(
        self, shot: Shot, kind: AssetKind, state: AssetState, attempt: Attempt
    ) -> bool:
        """Send the asset to review when vision QC is off for the run and nothing else failed.

        A new generation would hit the same disabled judge and fail the same way, so further
        attempts only burn generation budget. Returns True when the asset was marked exhausted.
        """
        if attempt.error is not None or not is_vision_unretryable_failure(attempt.qc):
            return False
        log.warning(
            "%s %s: vision checks are off for this run, so further attempts cannot be verified; "
            "keeping it for review. Fix the vision model (`mvd llm-check` tests it) and generate "
            "this shot again.",
            shot.id,
            kind.value,
        )
        self._mark_exhausted(shot, kind, state, vision_unverified=True)
        return True

    def _mark_exhausted(
        self,
        shot: Shot,
        kind: AssetKind,
        state: AssetState,
        *,
        model_limit: ModelLimitInfo | None = None,
        vision_unverified: bool = False,
        qc_cost_limit: bool = False,
        approved_frame1_defect: bool = False,
        suggest_rescue: bool = False,
    ) -> None:
        if kind is AssetKind.STILL and self._restore_prior_passing_still(shot):
            return
        _, genre_name = self._analysis_tempo_and_genre()
        bm_bonus = (
            0.05
            if (
                kind is AssetKind.VIDEO
                and shot.type is not ShotType.LIPSYNC
                and genre_name in ("edm", "dance_pop", "hiphop")
            )
            else 0.0
        )
        retry = self._project.config.retry
        pre_wants_restart = (
            model_limit is None
            and not vision_unverified
            and not qc_cost_limit
            and not approved_frame1_defect
            and kind is AssetKind.VIDEO
            and not retry.keep_still_on_video_fail
            and not shot.still.is_reviewer_approved
        )
        can_afford_restart = (
            self._can_afford_still_restart(shot)
            if pre_wants_restart and shot.still_restarts < retry.max_still_restarts
            else False
        )
        with self._manifest_lock:
            best = state.best_attempt(beat_motion_bonus=bm_bonus)
            suggested_rescue = (
                self._build_suggested_rescue(shot, kind, state, best=best)
                if (
                    suggest_rescue
                    and not vision_unverified
                    and not qc_cost_limit
                    and not approved_frame1_defect
                )
                else None
            )
            state.status = AssetStatus.EXHAUSTED
            state.selected_attempt = best.number if best else None
            state.exhausted_reason = (
                "model_limit"
                if model_limit is not None
                else "vision_unverified"
                if vision_unverified
                else "qc_cost_limit"
                if qc_cost_limit
                else "approved_frame1_defect"
                if approved_frame1_defect
                else "creator_locked_conversion"
                if suggested_rescue is not None
                else None
            )
            state.model_limit = model_limit
            state.suggested_rescue = suggested_rescue
            state.clear_pending_overrides()
            state.reviewer_reset = False
            wants_restart = pre_wants_restart and not shot.still.is_reviewer_approved
            restart_from_still = (
                wants_restart
                and shot.still_restarts < retry.max_still_restarts
                and can_afford_restart
            )
            if restart_from_still:
                # Re-render the still from scratch. The clips made from the old still no longer
                # match it, so the video goes back to pending as well and follows once the new
                # still passes; left EXHAUSTED, it would never be rendered from the new still.
                # Capped, so a shot that keeps failing goes to review instead of cycling.
                shot.still_restarts += 1
                still_budget = self._project.config.attempt_budget(shot.start, kind=AssetKind.STILL)
                video_budget = self._project.config.attempt_budget(shot.start, kind=AssetKind.VIDEO)
                shot.still.reset(still_budget, keep_override=True)
                state.reset(video_budget, supersede=True)
            self._persist_manifest(shot.id)
        # A restart is not an exhaustion: the shot is pending again, not queued for review.
        self._emit(
            RunEvent(
                "asset_restarted" if restart_from_still else "asset_exhausted",
                asset=kind.value,
                shot_id=shot.id,
                attempt=best.number if best else 0,
                generations_used=self._budget.used,
            )
        )
        if not restart_from_still and best is not None:
            self._emit_qc_retry_telemetry(shot, kind, best, exhausted=True)
        if restart_from_still:
            outcome = "regenerating the still, then the video (retry.keep_still_on_video_fail)"
        elif approved_frame1_defect and best:
            outcome = (
                "defect inherited from reviewer-approved Frame 1; "
                f"keeping attempt {best.number} for review"
            )
        elif qc_cost_limit and best:
            outcome = (
                f"retry.max_qc_cost_per_shot_usd ({retry.max_qc_cost_per_shot_usd:.2f}) reached; "
                f"keeping attempt {best.number} for review"
            )
        elif (
            wants_restart
            and not can_afford_restart
            and shot.still_restarts < retry.max_still_restarts
            and best
        ):
            outcome = (
                f"still restart skipped (retry.max_qc_cost_per_shot_usd="
                f"{retry.max_qc_cost_per_shot_usd:.2f}); keeping attempt {best.number} for review"
            )
        elif wants_restart and best:
            outcome = (
                f"retry.max_still_restarts ({retry.max_still_restarts}) reached; "
                f"keeping attempt {best.number} for review"
            )
        elif best:
            outcome = f"keeping attempt {best.number} for review"
        else:
            outcome = "nothing usable was produced"
        log.warning(
            "%s %s exhausted after %d attempts; %s",
            shot.id,
            kind.value,
            len(state.attempts),
            outcome,
        )

    def _effective_mute_spans(self, shot: Shot) -> list[tuple[float, float]]:
        """Song-timeline spans silenced inside ``shot.audio_slice`` to prevent duet voice bleed."""
        with self._manifest_lock:
            if shot.type is not ShotType.LIPSYNC:
                return []
            s_start, s_end = shot.audio_slice.start, shot.audio_slice.end
            spans: list[tuple[float, float]] = [
                (max(s_start, m.start), min(s_end, m.end))
                for m in shot.audio_slice.mute_spans
                if min(s_end, m.end) - max(s_start, m.start) >= 0.01
            ]
            # Also guard adjacent-shot singer handoffs on older manifests that predate mute_spans.
            active = self._manifest.active_singer_ids(shot)
            if len(self._manifest.characters) > 1 and active:
                shots = self._manifest.shots
                pos = next((i for i, item in enumerate(shots) if item.id == shot.id), None)
                if pos is not None:
                    if pos > 0 and s_start < shot.start:
                        prev = shots[pos - 1]
                        prev_singers = self._manifest.active_singer_ids(prev) or (
                            {rc}
                            if prev.character
                            and (rc := self._manifest.resolve_character_id(prev.character))
                            else set()
                        )
                        if prev_singers and prev_singers != active:
                            spans.append((s_start, shot.start))
                    if pos + 1 < len(shots) and s_end > shot.end:
                        nxt = shots[pos + 1]
                        next_singers = self._manifest.active_singer_ids(nxt) or (
                            {rc}
                            if nxt.character
                            and (rc := self._manifest.resolve_character_id(nxt.character))
                            else set()
                        )
                        if next_singers and next_singers != active:
                            spans.append((shot.end, s_end))
        if not spans:
            return []
        ordered = sorted(spans)
        merged: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
        for a, b in ordered[1:]:
            if a <= merged[-1][1] + 0.01:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        return [(round(a, 4), round(b, 4)) for a, b in merged if b - a >= 0.01]

    def _resolve_audio_slice_params(
        self, shot: Shot, *, profile: ResolvedProfile | None = None
    ) -> tuple[Path, Path | None, ConfigError | None, list[tuple[float, float]], float, float]:
        """Resolve slice path, source audio, mute spans, VAE offset, and target duration."""
        path = self._project.path(shot.audio_slice.path)
        inputs, source = (
            self._project.config.inputs,
            self._project.config.video.lipsync_audio_source,
        )
        video_cfg = self._project.config.video
        active_profile = profile
        router = self._get_router()
        if active_profile is None and router is not None:
            with suppress(ConfigError):
                active_profile = self._resolve_profile(shot, AssetKind.VIDEO)
        profile_audio_source = (
            active_profile.capabilities.audio_source if active_profile is not None else "default"
        )
        if profile_audio_source == "mix":
            use_vocals = False
        elif profile_audio_source == "vocals":
            use_vocals = True
        else:
            use_vocals = source == "vocals" and (
                shot.type is ShotType.LIPSYNC
                or shot.requires_audio_input
                or bool(inputs.vocals and self._project.path(inputs.vocals).is_file())
            )
        chosen_rel = inputs.vocals if use_vocals else inputs.mix
        chosen_label = "vocals" if use_vocals else "mix"
        source_path: Path | None = None
        source_err: ConfigError | None = None
        try:
            source_path = self._project.input_path(chosen_rel, chosen_label)
        except ConfigError as exc:
            source_err = exc
        mute_spans = [] if profile_audio_source == "mix" else self._effective_mute_spans(shot)
        if active_profile is not None:
            is_lipsync = (
                router.effective_requires_audio(shot, AssetKind.VIDEO)
                if router is not None
                else (shot.type is ShotType.LIPSYNC or shot.requires_audio_input)
            )
            clip_duration = max(0.0, shot.audio_slice.end - shot.audio_slice.start)
            gen_fps = active_profile.effective_fps(video_cfg, is_lipsync=is_lipsync)
            gen_frames = active_profile.quantize_frames(
                clip_duration, fallback_video_cfg=video_cfg, is_lipsync=is_lipsync
            )
            vae_offset = (
                active_profile.temporal.audio_vae_offset_seconds
                if active_profile.temporal.audio_vae_offset_seconds is not None
                else video_cfg.audio_vae_offset_seconds
            )
        else:
            tempo_bpm, genre_name = self._analysis_tempo_and_genre()
            gen_fps, gen_frames = self._effective_video_grid(
                shot, video_cfg, tempo_bpm=tempo_bpm, genre=genre_name
            )
            vae_offset = video_cfg.audio_vae_offset_seconds
        target_dur = round(gen_frames / max(gen_fps, 1), 6)
        return path, source_path, source_err, mute_spans, float(vae_offset), target_dur

    def _ensure_audio_slice(self, shot: Shot, *, profile: ResolvedProfile | None = None) -> Path:
        """The shot's audio slice, cut again whenever its timing or its source audio changed.

        A sidecar next to the slice records what it was cut from. A slice left over from an
        earlier plan (other start and end), or from another mix, is not reused: it would feed
        the lip-sync workflow and the lip-sync check audio from the wrong part of the song.
        """
        path, source_path, source_err, mute_spans, vae_offset, target_dur = (
            self._resolve_audio_slice_params(shot, profile=profile)
        )
        if source_path is None:
            if path.is_file():
                return path  # the source audio is gone; keep the slice that was already cut
            assert source_err is not None
            raise source_err
        video_cfg = self._project.config.video
        source_stat = source_path.stat()
        stamp: dict[str, Any] = {
            "source": source_path.name,
            "source_size": source_stat.st_size,
            "source_mtime_ns": source_stat.st_mtime_ns,
            "start": round(shot.audio_slice.start, 4),
            "end": round(shot.audio_slice.end, 4),
            "vae_offset": round(vae_offset, 6),
            "mirror_pad": video_cfg.audio_mirror_pad,
            "target_duration": target_dur,
        }
        if mute_spans:
            stamp["mute_spans"] = [list(span) for span in mute_spans]
        marker = path.with_name(f"{path.name}.json")
        with self._media_cache_lock:
            if not path.is_file() or _read_stamp(marker) != stamp:
                media.prepare_audio_slice(
                    source_path,
                    path,
                    shot.audio_slice.start,
                    shot.audio_slice.end,
                    target_duration=target_dur if video_cfg.audio_mirror_pad else None,
                    vae_offset_seconds=vae_offset,
                    mirror_pad=video_cfg.audio_mirror_pad,
                )
                if mute_spans:
                    # Align relative mute offsets with prepare_audio_slice's VAE-shifted start.
                    effective_slice_start = shot.audio_slice.start + vae_offset
                    rel_mutes = [
                        (a - effective_slice_start, b - effective_slice_start)
                        for a, b in mute_spans
                    ]
                    # If the slice end itself was muted (duet handoff) and mirror-padded, keep the
                    # padded overrun region muted too so foreign vocals are never mirrored back in.
                    slice_len = shot.audio_slice.end - shot.audio_slice.start
                    if (
                        video_cfg.audio_mirror_pad
                        and target_dur > slice_len
                        and any(b >= slice_len - 0.02 for _, b in rel_mutes)
                    ):
                        rel_mutes.append((slice_len, target_dur))
                    media.mute_audio_spans(path, rel_mutes)
                atomic_write(marker, json.dumps(stamp))
        return path

    def _ensure_qc_audio_slice(self, shot: Shot, *, profile: ResolvedProfile | None = None) -> Path:
        """Unshifted master-timeline audio slice for video QC and sync-delay estimation.

        Generation slices may be pre-shifted by ``audio_vae_offset_seconds`` so the workflow's
        output lands on the master timeline. QC must evaluate clips against unshifted master
        timing (``vae_offset_seconds=0.0``, ``mirror_pad=False``) so 0-lag clips measure 0.0s
        rather than ``+vae_offset``. When ``abs(vae_offset) <= 1e-6``, reuses ``shot.audio_slice``
        directly without extra I/O; otherwise caches a stamped ``<stem>.qc.wav`` sidecar.
        """
        path, source_path, source_err, mute_spans, vae_offset, _ = self._resolve_audio_slice_params(
            shot, profile=profile
        )
        if abs(vae_offset) <= 1e-6:
            return self._ensure_audio_slice(shot, profile=profile)
        qc_path = path.with_name(f"{path.stem}.qc{path.suffix or '.wav'}")
        if source_path is None:
            if qc_path.is_file():
                return qc_path
            if path.is_file():
                return path
            assert source_err is not None
            raise source_err
        source_stat = source_path.stat()
        stamp: dict[str, Any] = {
            "source": source_path.name,
            "source_size": source_stat.st_size,
            "source_mtime_ns": source_stat.st_mtime_ns,
            "start": round(shot.audio_slice.start, 4),
            "end": round(shot.audio_slice.end, 4),
            "vae_offset": 0.0,
            "mirror_pad": False,
        }
        if mute_spans:
            stamp["mute_spans"] = [list(span) for span in mute_spans]
        marker = qc_path.with_name(f"{qc_path.name}.json")
        with self._media_cache_lock:
            if not qc_path.is_file() or _read_stamp(marker) != stamp:
                media.prepare_audio_slice(
                    source_path,
                    qc_path,
                    shot.audio_slice.start,
                    shot.audio_slice.end,
                    target_duration=None,
                    vae_offset_seconds=0.0,
                    mirror_pad=False,
                )
                if mute_spans:
                    rel_mutes = [
                        (a - shot.audio_slice.start, b - shot.audio_slice.start)
                        for a, b in mute_spans
                    ]
                    media.mute_audio_spans(qc_path, rel_mutes)
                atomic_write(marker, json.dumps(stamp))
        return qc_path

    def _ensure_conditioning_audio(
        self, shot: Shot, *, profile: ResolvedProfile | None = None
    ) -> Path:
        """Conditioned vocal slice for lip-sync generation; QC still scores the original slice."""
        raw_path = (
            self._ensure_audio_slice(shot)
            if profile is None
            else self._ensure_audio_slice(shot, profile=profile)
        )
        plugin_name = self._project.config.plugins.audio_conditioner
        if not plugin_name or not (shot.type is ShotType.LIPSYNC or shot.requires_audio_input):
            return raw_path
        try:
            fn = plugins.load_plugin(plugins.AUDIO_CONDITIONERS_GROUP, plugin_name)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Audio conditioner plugin %r unavailable (%s); using raw slice.", plugin_name, exc
            )
            return raw_path
        cond_path = raw_path.with_name(f"{raw_path.stem}.cond{raw_path.suffix}")
        project_root = self._project.root.resolve()
        cond_resolved = cond_path.resolve()
        raw_stat = raw_path.stat()
        stamp: dict[str, Any] = {
            "raw_size": raw_stat.st_size,
            "raw_mtime_ns": raw_stat.st_mtime_ns,
            "plugin": plugin_name,
            "version": plugins.plugin_version(fn),
        }
        marker = cond_path.with_name(f"{cond_path.name}.json")
        if (
            not cond_path.is_symlink()
            and cond_resolved.is_relative_to(project_root)
            and cond_resolved.is_file()
            and cond_resolved.stat().st_size > 0
            and _read_stamp(marker) == stamp
        ):
            return cond_path
        try:
            if cond_path.is_symlink():
                raise ValueError(f"Conditioned audio path must not be a symlink: {cond_path}")
            analysis = None
            with suppress(Exception):
                analysis = self._project.load_analysis()
            out = fn(raw_path, cond_path, shot, analysis)
            if out is None:
                candidate = cond_path
            elif isinstance(out, (str, os.PathLike)):
                candidate = Path(out)
            else:
                raise TypeError(
                    f"audio_conditioner {plugin_name!r} returned invalid path type "
                    f"{type(out).__name__}"
                )
            resolved = candidate.resolve()
            if not resolved.is_relative_to(project_root):
                raise ValueError(
                    f"audio_conditioner {plugin_name!r} returned path outside project root: "
                    f"{candidate}"
                )
            if not resolved.is_file() or resolved.stat().st_size <= 0:
                raise OSError(f"audio_conditioner {plugin_name!r} did not write a non-empty file")
            if resolved == cond_path.resolve():
                atomic_write(marker, json.dumps(stamp))
                return cond_path
            marker.unlink(missing_ok=True)
            return resolved
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Audio conditioner plugin %r failed on %s (%s); falling back to raw slice.",
                plugin_name,
                shot.id,
                exc,
            )
            return raw_path

    def _ensure_audio_video_slice(
        self, shot: Shot, *, profile: ResolvedProfile | None = None
    ) -> Path:
        wav_path = (
            self._ensure_conditioning_audio(shot, profile=profile)
            if (shot.type is ShotType.LIPSYNC or shot.requires_audio_input)
            else (
                self._ensure_audio_slice(shot)
                if profile is None
                else self._ensure_audio_slice(shot, profile=profile)
            )
        )
        mp4_path = self._project.audio_video_slice_path(shot.id)
        wav_stat = wav_path.stat()
        wav_resolved = wav_path.resolve()
        project_root = self._project.root.resolve()
        wav_key = (
            wav_resolved.relative_to(project_root).as_posix()
            if wav_resolved.is_relative_to(project_root)
            else str(wav_resolved)
        )
        fps = (
            profile.effective_fps(self._project.config.video, is_lipsync=True)
            if profile is not None
            else self._project.config.video.fps
        )
        stamp: dict[str, Any] = {
            "wav_path": wav_key,
            "wav_size": wav_stat.st_size,
            "wav_mtime_ns": wav_stat.st_mtime_ns,
            "fps": fps,
        }
        marker = mp4_path.with_name(f"{mp4_path.name}.json")
        with self._media_cache_lock:
            if not mp4_path.is_file() or _read_stamp(marker) != stamp:
                media.audio_to_black_video(wav_path, mp4_path, fps=fps)
                atomic_write(marker, json.dumps(stamp))
        return mp4_path

    def _upload_table_for(self, client: ComfyClient) -> _UploadTable:
        if client is self._comfy:
            return self._primary_upload_table
        with self._upload_lock:
            try:
                table = self._upload_tables.get(client)
                if table is None:
                    table = _UploadTable()
                    self._upload_tables[client] = table
                return table
            except TypeError:
                entry = self._unweakref_upload_tables.get(id(client))
                if entry is None:
                    table = _UploadTable()
                    self._unweakref_upload_tables[id(client)] = (client, table)
                    return table
                return entry[1]

    def _upload(self, path: Path, *, client: ComfyClient | None = None) -> str:
        if not path.is_file():
            raise ConfigError(f"Asset file not found for upload: {path}")
        active_client = self._comfy if client is None else client
        st = path.stat()
        cache_key = (path, st.st_size, st.st_mtime_ns)
        table = self._upload_table_for(active_client)
        while True:
            with self._upload_lock:
                existing = table.uploads.get(cache_key)
                if existing is not None:
                    return existing
                waiter = table.in_flight.get(cache_key)
                if waiter is None:
                    owner_event = threading.Event()
                    table.in_flight[cache_key] = owner_event
                    break
            waiter.wait()

        try:
            remote = active_client.upload(path)
            digest: str | None = None
            if self._cache is not None:
                with self._upload_lock:
                    digest = self._file_hashes.get(cache_key)
                if digest is None:
                    digest = file_sha256(path)
            with self._upload_lock:
                table.uploads[cache_key] = remote
                table.uploaded_local[remote] = path
                if digest is not None:
                    self._file_hashes[cache_key] = digest
                    table.uploaded_digests[remote] = digest
            return remote
        finally:
            with self._upload_lock:
                table.in_flight.pop(cache_key, None)
            owner_event.set()
