# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Service layer: every pipeline stage as a plain function.

The CLI is a thin front end over these functions, and other programs (notebooks, workers, web
services) can call them directly. Functions take a project folder, raise `MVDError` on failure,
and return data instead of printing. Progress is reported through callbacks, never `print`.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import threading
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from mvdirector import assemble as assemble_mod
from mvdirector import calibrate as calibrate_mod
from mvdirector import media, mix_assemble
from mvdirector import report as report_mod
from mvdirector import setup as setup_mod
from mvdirector import tuning as tuning_mod
from mvdirector.audio.analysis import analyze_project
from mvdirector.audio.broadcast_qa import BroadcastAudioReport, analyze_broadcast_audio
from mvdirector.audio.lyrics import Transcriber
from mvdirector.audio.mix_analysis import analyze_mix_project
from mvdirector.audio.prepare import PrepareResult, prepare_project
from mvdirector.audio.stems import StemSeparator
from mvdirector.captions import (
    DEFAULT_MAX_CHARS_PER_LINE,
    DEFAULT_MAX_LINES,
    DEFAULT_MIN_CHAPTER_SECONDS,
    VALID_CAPTION_FORMATS,
    CaptionCue,
    CaptionExportResult,
    CaptionFormat,
    SongChapter,
    read_project_user_lyrics,
    write_caption_sidecars,
)
from mvdirector.cleanup import CleanupPlan, apply_cleanup, plan_cleanup
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.profiles import ProfileMetadata, ResolvedProfile
from mvdirector.comfy.provider import ComfyEndpointProvider, StaticComfyProvider
from mvdirector.comfy.router import (
    BundledProfileInfo,
    ProfileFilterHook,
    ProfileRouter,
    hydrate_workflow_profile_capabilities,
    load_profile_registry,
    use_profile_filter,
)
from mvdirector.comfy.router import (
    list_bundled_profiles as _list_bundled_profiles,
)
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import (
    CONFIG_FILENAME,
    LLMConfig,
    PolicyConfig,
    ProjectConfig,
    ReviewMode,
    load_config,
    resolve_qc_profile_preset,
    validate_max_concurrency,
)
from mvdirector.errors import BudgetExceeded, ConfigError, LLMError, MVDError
from mvdirector.generation import draft_grid as draft_grid_mod
from mvdirector.generation import plates as plates_mod
from mvdirector.generation import previz as previz_mod
from mvdirector.generation import props as props_mod
from mvdirector.generation import reference as reference_mod
from mvdirector.generation import upscale as upscale_mod
from mvdirector.generation.candidates import atomic_save_png, load_rgb_candidate
from mvdirector.generation.draft_grid import DraftGridResult
from mvdirector.generation.plates import DualPlateResult, PlateEditResult, PlateTurnaroundResult
from mvdirector.generation.preflight import (
    CoverageFinding,
    ListenerBleedWarning,
    check_assets,
    check_solo_lipsync_listener_bleed_risk,
    lint_reference_coverage,
)
from mvdirector.generation.reference import (
    PostCompositionAuditStatus,
    ReferenceSheetPostCompositionResult,
    SeedReferenceResult,
    UploadDomainRecommendation,
    UploadStyleDomainCheckResult,
    mark_reference_sheet_panels_replaced,
    read_reference_sheet_qc_sidecar,
)
from mvdirector.generation.runner import (
    RunBudget,
    RunEvent,
    ShotRunner,
    VideoParamsHook,
    load_templates,
)
from mvdirector.llm import LLMClient, build_llm
from mvdirector.llm.base import CallTelemetry
from mvdirector.llm.check import LLMCheckResult, ping_llm, run_llm_check
from mvdirector.llm.http import redact_url
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetStatus,
    Attempt,
    ContinuityMode,
    Framing,
    Manifest,
    ProjectMode,
    ReferenceSet,
    RetryStrategy,
    Review,
    ReviewDecision,
    SetDesign,
    Shot,
    ShotType,
    TrackProfile,
    VideoStyle,
    normalize_exclusions,
    validate_relative_asset_path,
)
from mvdirector.planning import previz as previz_plan_mod
from mvdirector.planning.brief import ensure_writable, generate_brief, write_brief
from mvdirector.planning.compiled import (
    append_prompt_outcome,
    build_human_review_outcome_record,
)
from mvdirector.planning.mix_planner import build_mix_manifest
from mvdirector.planning.planner import (
    build_manifest,
    build_treatment,
    direct_manifest_shots,
)
from mvdirector.planning.prompt_repair import repair_manifest_prompts
from mvdirector.planning.resolver import is_manifest_realistic_style, is_realistic_visual_style
from mvdirector.planning.telemetry import PromptEventSink
from mvdirector.post import (
    PostAssembleCallable,
    PostAssembleHook,
    PostAssembleResult,
    run_post_assemble_hooks,
)
from mvdirector.project import Project, require_safe_id
from mvdirector.qc.cross_shot import (
    CrossShotScaleAuditReport,
    apply_cross_shot_audit_report,
    run_cross_shot_scale_audit,
    run_post_stills_scale_audit,
)
from mvdirector.qc.factory import build_quality_gates
from mvdirector.qc.tiebreaker import TieBreakerHook
from mvdirector.qc.vision import (
    PortraitMedium,
    SourcePortraitMediumVerdict,
    VisionJudge,
    VisionVerdict,
)
from mvdirector.report import AttemptBucketStats, AttemptStatsSummary
from mvdirector.retry import RetryPolicy
from mvdirector.review import policy as review_policy
from mvdirector.shot_edit import (
    DEFAULT_MIN_MERGED_SHOT_SECONDS,
    MergeDirection,
    ShotMergeError,
    ShotMergeResult,
    merge_or_delete_shot_in_manifest,
    resolve_max_merged_shot_seconds,
)
from mvdirector.store import path_is_file
from mvdirector.timeline import (
    Timeline,
    build_timeline,
    timeline_is_stale_for,
    timeline_sidecar_path,
    video_fingerprint,
    write_timeline,
)

__all__ = [
    # types
    "AttemptBucketStats",
    "AttemptStatsSummary",
    "BriefResult",
    "BroadcastAudioReport",
    "CaptionCue",
    "CaptionExportResult",
    "CleanupPlan",
    "ComfyWiringReport",
    "CoverageFinding",
    "DraftGridResult",
    "DualPlateResult",
    "EnvironmentReport",
    "GenerateResult",
    "LLMCheckOutcome",
    "ListenerBleedWarning",
    "MergeDirection",
    "Observer",
    "PlateEditResult",
    "PlateTurnaroundResult",
    "PortraitMedium",
    "PostCompositionAuditStatus",
    "PrepareResult",
    "ProjectRef",
    "ReferenceSheetPostCompositionResult",
    "SeedReferenceResult",
    "SetupOptions",
    "ShotMergeError",
    "ShotMergeResult",
    "SongChapter",
    "SourcePortraitMediumVerdict",
    "BundledProfileInfo",
    "TuneResult",
    "UploadDomainRecommendation",
    "UploadStyleDomainCheckResult",
    "ValidationCheck",
    # stages
    "analyze",
    "approve",
    "assemble",
    "attach_shot_sketch",
    "attempt_stats",
    "audio_qc",
    "audit_cross_shot_stills",
    "audit_post_composition_reference_sheet",
    "audit_reference_sheet",
    "brief",
    "calibrate",
    "check_comfy_wiring",
    "check_llm",
    "check_solo_lipsync_listener_bleed_risk",
    "check_upload_style_domain_mismatch",
    "classify_source_portrait_medium",
    "clean",
    "export_captions",
    "export_schemas",
    "export_timeline",
    "edit_plate",
    "generate",
    "generate_draft_grid",
    "generate_dual_plates",
    "generate_plate_turnaround",
    "generate_plates",
    "generate_previz",
    "generate_props",
    "generate_reference_candidates",
    "generate_reference_videos",
    "init_project",
    "inspect_environment",
    "is_manifest_realistic_style",
    "is_realistic_visual_style",
    "lint_assets",
    "list_bundled_profiles",
    "ProfileFilterHook",
    "use_profile_filter",
    "load_status",
    "lock_dual_plates",
    "lock_plate",
    "lock_plate_panel",
    "lock_plate_turnaround",
    "lock_previz",
    "lock_prop",
    "lock_reference",
    "lock_reference_video",
    "mark_reference_sheet_panels_replaced",
    "merge_or_delete_shot",
    "open_project",
    "plan",
    "plan_shots_from_treatment",
    "plan_treatment",
    "post_assemble",
    "prepare",
    "qc_report",
    "read_reference_sheet_qc_sidecar",
    "refine_previz",
    "regenerate_still",
    "reject",
    "repair_still",
    "seed_reference_from_photos",
    "select_canary_shot",
    "setup_project",
    "status_counts",
    "tune",
    "upscale",
    "validate_project",
    "verify_llm_config",
]

log = logging.getLogger(__name__)

Observer = Callable[[RunEvent], None]
ProjectRef = Path | Project
"""A project folder, or a `Project` already wired to custom state and storage."""


def _lease(
    project: Project, provider: ComfyEndpointProvider | None
) -> AbstractContextManager[ComfyClient]:
    return (provider or StaticComfyProvider()).lease(project)


@contextmanager
def _close_llm(llm: LLMClient | None) -> Iterator[LLMClient | None]:
    try:
        yield llm
    finally:
        closer = getattr(llm, "close", None)
        if callable(closer):
            closer()


def _build_project_llm(project: Project, config: LLMConfig | None = None) -> LLMClient | None:
    target = config or project.config.llm
    if project._dotenv:
        return build_llm(target, environ=project.environ())
    return build_llm(target)


@contextmanager
def _open_qc_llm(project: Project, primary_llm: LLMClient | None) -> Iterator[LLMClient | None]:
    """Yield dedicated ``qc.llm`` (or ``primary_llm``) when Vision QC is enabled, else ``None``."""
    if not project.config.qc.vision_enabled:
        yield None
        return
    qc_cfg = project.config.qc.llm
    if qc_cfg is None:
        yield primary_llm
        return
    with _close_llm(_build_project_llm(project, qc_cfg)) as qc_llm:
        yield qc_llm


@contextmanager
def _optional_qc_judge(
    project: Project, llm_client: LLMClient | None = None
) -> Iterator[tuple[VisionJudge | None, str | None]]:
    """Yield ``(VisionJudge | None, skip_reason | None)``, failing open if LLM setup fails."""
    rules = project.config.planning.learned_rules
    if llm_client is not None:
        yield VisionJudge(llm_client, extra_learned_rules=rules), None
        return
    if not project.config.qc.vision_enabled:
        yield None, "vision QC is disabled"
        return
    try:
        qc_llm = _build_project_llm(project, project.config.qc.llm or project.config.llm)
    except (ConfigError, LLMError) as exc:
        log.warning("Optional vision QC unavailable: %s", exc)
        yield None, str(exc)
        return
    with _close_llm(qc_llm) as client:
        if client is None:
            yield None, "no vision-capable LLM configured"
            return
        yield VisionJudge(client, extra_learned_rules=rules), None


@contextmanager
def _open_retry_llm(
    project: Project,
    primary_llm: LLMClient | None,
    qc_llm: LLMClient | None = None,
) -> Iterator[LLMClient | None]:
    """Yield dedicated ``retry.llm`` (reusing primary/QC client when identical), else primary."""
    retry_cfg = project.config.retry.llm
    if retry_cfg is None:
        yield primary_llm
        return
    if primary_llm is not None and retry_cfg == project.config.llm:
        yield primary_llm
        return
    if (
        qc_llm is not None
        and project.config.qc.llm is not None
        and retry_cfg == project.config.qc.llm
    ):
        yield qc_llm
        return
    with _close_llm(_build_project_llm(project, retry_cfg)) as retry_llm:
        yield retry_llm


def _resolve_audio_llm_config(config: ProjectConfig) -> LLMConfig | None:
    """Return the audio-capable LLM config for native MP3 listening, or None if not configured."""
    if config.planning.audio_listen == "never":
        return None
    if config.planning.audio_llm is not None:
        return config.planning.audio_llm if config.planning.audio_llm.enabled else None
    qc_cfg = config.qc.llm
    if qc_cfg is not None and qc_cfg.enabled and qc_cfg.provider == "gemini":
        return qc_cfg
    return None


def open_project(
    project_dir: ProjectRef, review_mode: ReviewMode | None = None, *, pull: bool = True
) -> Project:
    """Open a project folder, optionally overriding `review.mode` for the returned project.

    Pass an already-built `Project` (for example one wired to a database `StateStore` and an
    object-store `AssetStorage`) to run any stage against custom persistence. A review-mode
    override never changes the `Project` you passed in; the returned project carries a copy of
    its config. `pull=False` skips `AssetStorage.pull()` for stages that only touch state.
    """
    project = project_dir if isinstance(project_dir, Project) else Project.open(project_dir)
    if pull:
        project.storage.pull()
    if review_mode is not None and project.config.review.mode != review_mode:
        config = project.config.model_copy(deep=True)
        config.review.mode = review_mode
        project = Project(
            project.root,
            config,
            state=project.state,
            storage=project.storage,
            dotenv=project._dotenv,
        )
    return project


def _with_mode(project: Project, mode: ProjectMode | None) -> Project:
    if mode is not None and project.config.mode != mode:
        config = project.config.model_copy(deep=True)
        config.mode = mode
        return Project(
            project.root,
            config,
            state=project.state,
            storage=project.storage,
            dotenv=project._dotenv,
        )
    return project


def _resolve_tracklist_arg(project: Project, tracklist: Path | None) -> Path | None:
    if tracklist is None:
        return None
    if path_is_file(tracklist):
        return tracklist
    if not tracklist.is_absolute():
        return project.path(tracklist)
    return tracklist


# --- setup ------------------------------------------------------------------------------------

_STARTER_MIX_TRACKLIST = {
    "title": "My Mix",
    "source": "weaveshift",
    "tracks": [
        {
            "start": "00:00",
            "title": "Opening Horizon",
            "bpm": 122.0,
            "mood_tags": ["atmospheric", "deep"],
            "genre_tags": ["melodic house"],
        },
        {
            "start": "04:00",
            "title": "Kinetic Pulse",
            "bpm": 126.0,
            "mood_tags": ["driving", "hypnotic"],
            "genre_tags": ["progressive techno"],
        },
        {
            "start": "08:00",
            "title": "Afterglow Drift",
            "bpm": 124.0,
            "mood_tags": ["warm", "expansive"],
            "genre_tags": ["electronica"],
        },
    ],
}


#: Platform and tooling debris that must never be copied into a user's new project. An editable
#: install serves `templates/` straight from the source checkout, so whatever Finder, Windows
#: Explorer or Python left lying there would otherwise land in every `mvd init`.
_JUNK_TEMPLATE_NAMES = (
    ".DS_Store",
    "Thumbs.db",
    "desktop.ini",
    "__pycache__",
    ".ipynb_checkpoints",
)


def _ignore_junk_files(_directory: str, names: list[str]) -> set[str]:
    return {
        name
        for name in names
        if name in _JUNK_TEMPLATE_NAMES or name.startswith("._") or name.endswith(".pyc")
    }


def _patch_nested_yaml_section(
    text: str, section: str, subsection: str, updates: Mapping[str, Any]
) -> str:
    """Merge ``updates`` into ``section.subsection`` preserving comments, CRLF, and YAML scalars."""
    lines = text.splitlines(keepends=True)
    sec_start: int | None = None
    sec_end = len(lines)
    for idx, raw in enumerate(lines):
        stripped = raw.rstrip("\r\n")
        if sec_start is None:
            m = tuning_mod._TOP_SECTION_HEADER_RE.match(stripped)
            if m and m.group(1) == section:
                sec_start = idx
        elif tuning_mod._TOP_LEVEL_KEY_RE.match(stripped):
            sec_end = idx
            break
    if sec_start is None:
        raise ConfigError(f"Starter project.yaml is missing a top-level '{section}:' section.")

    # Locate direct-child subsection inside `section:` (e.g. `  image:` or `  video:`).
    indent = "  "
    sub_prefix = f"{indent}{subsection}:"
    sub_start: int | None = None
    sub_end = sec_end
    for idx in range(sec_start + 1, sec_end):
        body, _ = tuning_mod._split_line_ending(lines[idx])
        if sub_start is None:
            if body.startswith(sub_prefix) and (
                len(body) == len(sub_prefix) or body[len(sub_prefix)] in (" ", "\t", "#")
            ):
                sub_start = idx
        else:
            s = body.strip()
            if s and not s.startswith("#"):
                lead = body[: len(body) - len(body.lstrip(" \t"))]
                if len(lead) <= len(indent):
                    sub_end = idx
                    break

    sub_indent = f"{indent}  "
    if sub_start is not None:
        # Update existing keys in place and insert missing ones at the end of the subsection.
        seen: set[str] = set()
        for idx in range(sub_start + 1, sub_end):
            body, nl = tuning_mod._split_line_ending(lines[idx])
            for key, val in updates.items():
                kp = f"{sub_indent}{key}:"
                if body.startswith(kp) and (len(body) == len(kp) or body[len(kp)] in (" ", "\t")):
                    _, comment = tuning_mod._split_yaml_inline_comment(body[len(kp) :])
                    fmt = tuning_mod.format_yaml_scalar(val)
                    lines[idx] = (
                        f"{sub_indent}{key}: {fmt}{tuning_mod._format_comment_suffix(comment)}{nl}"
                    )
                    seen.add(key)
                    break
        insert_at = sub_end
        while insert_at > sub_start + 1 and not lines[insert_at - 1].strip():
            insert_at -= 1
        missing = [
            f"{sub_indent}{k}: {tuning_mod.format_yaml_scalar(v)}\n"
            for k, v in updates.items()
            if k not in seen
        ]
        lines[insert_at:insert_at] = missing
        return "".join(lines)

    # Subsection absent: append cleanly before trailing blank lines of `section:`.
    insert_at = sec_end
    while insert_at > sec_start + 1 and not lines[insert_at - 1].strip():
        insert_at -= 1
    block = [f"{indent}{subsection}:\n"] + [
        f"{sub_indent}{k}: {tuning_mod.format_yaml_scalar(v)}\n" for k, v in updates.items()
    ]
    lines[insert_at:insert_at] = block
    return "".join(lines)


def _patch_qc_profile_yaml(cfg_text: str, qc_preset: Mapping[str, Any]) -> str:
    """Apply a QC baseline profile to starter ``project.yaml`` while preserving all comments."""
    updated = cfg_text
    for key, val in qc_preset.items():
        if isinstance(val, Mapping):
            updated = _patch_nested_yaml_section(updated, "qc", key, val)
        else:
            updated = tuning_mod.update_yaml_scalar(
                updated, "qc", key, tuning_mod.format_yaml_scalar(val)
            )
    return updated


def init_project(
    directory: Path,
    *,
    mode: ProjectMode = ProjectMode.STANDARD,
    qc_profile: str | None = None,
) -> Path:
    """Create a project folder with a starter config and workflow binding examples."""
    qc_preset = resolve_qc_profile_preset(qc_profile) if qc_profile is not None else None
    if directory.exists() and not directory.is_dir():
        raise MVDError(f"{directory} already exists and is not a directory")
    if os.path.lexists(directory / CONFIG_FILENAME):
        raise MVDError(f"{directory} already contains {CONFIG_FILENAME}")
    template_root = resources.files("mvdirector") / "templates"

    # Pre-validate patched starter YAML in memory (strictly isolated from ambient os.environ)
    # BEFORE creating any folders or files on disk so a bad preset never leaves a partial project.
    patched_cfg_text: str | None = None
    if qc_preset is not None or mode is ProjectMode.MIX:
        import yaml
        from pydantic import ValidationError

        starter_text = (template_root / CONFIG_FILENAME).read_text(encoding="utf-8")
        if mode is ProjectMode.MIX:
            starter_text = starter_text.replace("mode: standard", "mode: mix", 1)
            starter_text = starter_text.replace(
                "tracklist: null", "tracklist: inputs/tracklist.json", 1
            )
        if qc_preset is not None:
            starter_text = _patch_qc_profile_yaml(starter_text, qc_preset)
            parsed = yaml.safe_load(starter_text) or {}
            try:
                ProjectConfig.model_validate(parsed, context={"environ": {}})
            except ValidationError as exc:
                raise ConfigError(f"Invalid QC profile configuration:\n{exc}") from exc
        patched_cfg_text = starter_text

    kept: list[str] = []

    def _copy_unless_present(src: str, dst: str) -> str:
        # People often run `mvd init` inside the folder that already holds their song, so a file
        # they made (inputs/lyrics.txt, style.md, a tuned *.bindings.json) always wins over the
        # placeholder template instead of being silently overwritten.
        if os.path.lexists(dst):
            kept.append(os.path.relpath(dst, directory))
            return dst
        return shutil.copy2(src, dst)

    with resources.as_file(template_root) as source:
        shutil.copytree(
            source,
            directory,
            dirs_exist_ok=True,
            ignore=_ignore_junk_files,
            copy_function=_copy_unless_present,
        )
    if kept:
        log.info("Kept existing file(s) instead of the starter template: %s", ", ".join(kept))
    for folder in ("inputs", "assets", "output"):
        (directory / folder).mkdir(exist_ok=True)
    if patched_cfg_text is not None:
        (directory / CONFIG_FILENAME).write_text(patched_cfg_text, encoding="utf-8")
    if mode is ProjectMode.MIX:
        tracklist_file = directory / "inputs" / "tracklist.json"
        if not os.path.lexists(tracklist_file):
            tracklist_file.write_text(
                json.dumps(_STARTER_MIX_TRACKLIST, indent=2) + "\n", encoding="utf-8"
            )
    return directory


ComfyWiringReport = setup_mod.ComfyWiringReport
EnvironmentReport = setup_mod.EnvironmentReport
SetupOptions = setup_mod.SetupOptions


def inspect_environment(
    *,
    comfy_url: str | None = None,
    comfy_token_env: str | None = None,
    comfy_headers: dict[str, str] | None = None,
    ollama_url: str | None = None,
    environ: Mapping[str, str] | None = None,
    project_dir: Path | None = None,
    check_nodes: bool = False,
) -> EnvironmentReport:
    """Inspect local tools, Python extras, Ollama, and ComfyUI readiness."""
    return setup_mod.inspect_environment(
        comfy_url=comfy_url,
        comfy_token_env=comfy_token_env,
        comfy_headers=comfy_headers,
        ollama_url=ollama_url,
        environ=environ,
        project_dir=project_dir,
        check_nodes=check_nodes,
    )


def verify_llm_config(
    config: LLMConfig,
    *,
    check_vision: bool = True,
    environ: Mapping[str, str] | None = None,
) -> LLMCheckResult:
    """Run a live JSON (+ optional vision) sanity check against an ``LLMConfig``."""
    return setup_mod.verify_llm_config(config, check_vision=check_vision, environ=environ)


def check_comfy_wiring(project_dir: Path) -> ComfyWiringReport:
    """Verify ComfyUI reachability, node registry, and exported workflow bindings."""
    return setup_mod.check_comfy_wiring(project_dir)


def setup_project(
    directory: Path,
    options: SetupOptions,
    *,
    mode: ProjectMode = ProjectMode.STANDARD,
) -> Path:
    """Initialize ``directory`` if needed and apply ``options`` to its ``project.yaml``."""
    setup_mod.validate_setup_options(options)
    if not (directory / CONFIG_FILENAME).exists():
        init_project(directory, mode=options.mode or mode)
    setup_mod.apply_setup_config(directory, options)
    return directory


@dataclass
class ValidationCheck:
    label: str
    problem: str | None = None

    @property
    def ok(self) -> bool:
        return self.problem is None


def validate_project(
    project_dir: ProjectRef,
    comfy_provider: ComfyEndpointProvider | None = None,
) -> list[ValidationCheck]:
    """Check tools, workflow bindings and the ComfyUI connection before spending GPU time."""
    project = open_project(project_dir)
    checks: list[ValidationCheck] = []

    def attempt(label: str, action: Callable[[], object]) -> None:
        try:
            action()
            checks.append(ValidationCheck(label))
        except MVDError as exc:
            checks.append(ValidationCheck(label, str(exc)))

    for tool in ("ffmpeg", "ffprobe"):
        attempt(tool, partial(media.require_tool, tool))
    if project.config.mode is ProjectMode.MIX:
        workflow_names = ["t2i"] if project.config.mix.visual_source == "stills" else ["t2i", "i2v"]
    elif project.config.planning.video_style is VideoStyle.VISUAL:
        workflow_names = ["t2i", "i2v"]
    elif project.config.planning.video_style is VideoStyle.NARRATIVE:
        workflow_names = ["t2i", "still", "i2v"]
    else:
        workflow_names = list(project.config.comfy.workflows)
    loaded_templates = {}
    for name in workflow_names:
        try:
            loaded = load_templates(project, [name])
            loaded_templates.update(loaded)
            checks.append(ValidationCheck(f"workflow '{name}'"))
        except MVDError as exc:
            checks.append(ValidationCheck(f"workflow '{name}'", str(exc)))

    live_wf_checks: list[ValidationCheck] = []

    def ping_and_probe() -> None:
        with _lease(project, comfy_provider) as comfy:
            comfy.ping()
            # Live /object_info node/model validation when server exposes /object_info
            # (inspired by VisualFrisson/ComfyUI-OneShotMV setup_check.py).
            info_fn = getattr(comfy, "object_info", None)
            if callable(info_fn):
                try:
                    info = info_fn()
                except MVDError:
                    info = {}
                if isinstance(info, dict) and info:
                    for wf_name, tpl in loaded_templates.items():
                        bound_targets = {
                            (str(t.node), t.field)
                            for targets in tpl.bindings.inputs.values()
                            for t in targets
                        }
                        issues = comfy.validate_graph_live(
                            tpl.graph, object_info=info, skip_inputs=bound_targets
                        )
                        if issues:
                            live_wf_checks.append(
                                ValidationCheck(
                                    f"ComfyUI dependencies for '{wf_name}'",
                                    "; ".join(issues[:5]),
                                )
                            )

    attempt(f"ComfyUI at {redact_url(project.config.comfy.base_url)}", ping_and_probe)
    checks.extend(live_wf_checks)
    llm_config = project.config.llm
    if llm_config.enabled:

        def _check_llm_config() -> None:
            with _close_llm(_build_project_llm(project, llm_config)):
                pass

        attempt(
            f"LLM settings ({llm_config.provider}, {llm_config.model}); `mvd llm-check` tests them",
            _check_llm_config,
        )
    qc_extra = project.config.qc.llm if project.config.qc.vision_enabled else None
    retry_extra = project.config.retry.llm
    if retry_extra is not None and retry_extra in (llm_config, qc_extra):
        retry_extra = None
    audio_extra = _resolve_audio_llm_config(project.config)
    extra_llms: list[tuple[str, LLMConfig | None]] = [
        ("Vision QC LLM", qc_extra),
        ("Retry LLM", retry_extra),
        ("Audio listen LLM", audio_extra if audio_extra is not qc_extra else None),
    ]
    for label_prefix, extra_cfg in extra_llms:
        if extra_cfg is not None and extra_cfg.enabled:

            def _check_extra(cfg: LLMConfig = extra_cfg) -> None:
                with _close_llm(_build_project_llm(project, cfg)):
                    pass

            attempt(
                f"{label_prefix} settings ({extra_cfg.provider}, {extra_cfg.model})",
                _check_extra,
            )
    return checks


@dataclass
class LLMCheckOutcome:
    provider: str
    model: str
    enabled: bool
    vision_needed: bool = False
    tested_images: bool = False
    result: LLMCheckResult | None = None
    qc_provider: str | None = None
    qc_model: str | None = None
    qc_result: LLMCheckResult | None = None
    retry_provider: str | None = None
    retry_model: str | None = None
    retry_result: LLMCheckResult | None = None

    @property
    def vision_failed(self) -> bool:
        r = self.qc_result if self.qc_result is not None else self.result
        return bool(r and self.tested_images and r.vision not in ("skipped", "ok"))

    @property
    def ok(self) -> bool:
        primary_ok = not self.enabled or bool(self.result and self.result.json_ok)
        qc_ok = self.qc_result is None or bool(self.qc_result.json_ok)
        retry_ok = self.retry_result is None or bool(self.retry_result.json_ok)
        return primary_ok and qc_ok and retry_ok and not self.vision_failed


def check_llm(project_dir: ProjectRef, skip_image: bool = False) -> LLMCheckOutcome:
    """Test the configured model(s): credentials, JSON output and image input."""
    project = open_project(project_dir)
    config = project.config.llm
    qc_cfg = project.config.qc.llm
    retry_cfg = project.config.retry.llm
    outcome = LLMCheckOutcome(config.provider, config.model, config.enabled)
    qc_explicitly_disabled = qc_cfg is not None and not qc_cfg.enabled
    outcome.vision_needed = project.config.qc.vision_enabled and not qc_explicitly_disabled
    outcome.tested_images = outcome.vision_needed and not skip_image
    if config.enabled:
        with _close_llm(_build_project_llm(project, config)) as client:
            if client is None:  # build_llm returns None only for a disabled model, handled above
                raise MVDError("No language model is configured.")
            test_primary_vision = outcome.tested_images and qc_cfg is None
            outcome.result = run_llm_check(client, check_vision=test_primary_vision)
    if qc_cfg is not None and qc_cfg.enabled and outcome.vision_needed:
        outcome.qc_provider = qc_cfg.provider
        outcome.qc_model = qc_cfg.model
        with _close_llm(_build_project_llm(project, qc_cfg)) as qc_client:
            if qc_client is not None:
                outcome.qc_result = run_llm_check(qc_client, check_vision=outcome.tested_images)
    if (
        retry_cfg is not None
        and retry_cfg.enabled
        and retry_cfg != config
        and not (
            qc_cfg is not None and qc_cfg.enabled and outcome.vision_needed and retry_cfg == qc_cfg
        )
    ):
        outcome.retry_provider = retry_cfg.provider
        outcome.retry_model = retry_cfg.model
        with _close_llm(_build_project_llm(project, retry_cfg)) as retry_client:
            if retry_client is not None:
                outcome.retry_result = run_llm_check(retry_client, check_vision=False)
    return outcome


# --- planning ---------------------------------------------------------------------------------

_UNSET = object()


def prepare(
    project_dir: ProjectRef,
    audio: Path | Sequence[Path] | None = None,
    *,
    overwrite: bool = False,
    separator: StemSeparator | None = None,
    transcriber: Transcriber | None = None,
    llm: LLMClient | None | object = _UNSET,
) -> PrepareResult:
    """Prepare a project from audio files or Suno/DAW stem packs (.zip, folders, or loose stems)."""
    project = open_project(project_dir)
    if llm is _UNSET:
        with _close_llm(_build_project_llm(project)) as owned_llm:
            return prepare_project(
                project,
                audio=audio,
                overwrite=overwrite,
                separator=separator,
                transcriber=transcriber,
                llm=owned_llm,
            )
    return prepare_project(
        project,
        audio=audio,
        overwrite=overwrite,
        separator=separator,
        transcriber=transcriber,
        llm=llm,  # type: ignore[arg-type]
    )


@dataclass(frozen=True)
class TuneResult:
    profile: TrackProfile
    adjustments: list[tuning_mod.Adjustment]
    applied_to_yaml: bool
    report: str


def analyze(
    project_dir: ProjectRef,
    *,
    apply_tuning: bool = False,
    mode: ProjectMode | None = None,
    tracklist: Path | None = None,
    transcriber: Transcriber | None = None,
) -> tuple[Project, Analysis]:
    """Analyze the audio: beats, bars, vocal activity, lyric timing, profile, or mix chapters."""
    project = _with_mode(open_project(project_dir), mode)
    resolved_tracklist = _resolve_tracklist_arg(project, tracklist)
    if project.config.mode is not ProjectMode.MIX and resolved_tracklist is not None:
        raise ConfigError(
            "--tracklist requires mix mode (--mode mix or mode: mix in project.yaml)."
        )
    # Hold the run lock across analysis and save, like `plan` and `tune`: `plan` reads and
    # rewrites analysis.json under it, so an unlocked analyze running beside it (two MCP
    # background jobs, or a CLI analyze during a run) could swap the analysis mid-plan and leave
    # the manifest built from a different beat grid than the one on disk. Taking it up front
    # fails fast with ProjectLocked instead of after minutes of audio analysis.
    with project.run_lock():
        if project.config.mode is ProjectMode.MIX:
            analysis = analyze_mix_project(project, tracklist_override=resolved_tracklist)
            project.save_analysis(analysis)
            return project, analysis
        analysis = analyze_project(project, transcriber=transcriber)
        project.save_analysis(analysis)
        if apply_tuning and analysis.track_profile is not None:
            from mvdirector.audio import genre as genre_mod

            resolved_genre = genre_mod.resolve_genre_name(analysis, project.config.music.genre)
            adjustments = tuning_mod.recommend_adjustments(
                project.config, analysis.track_profile, genre=resolved_genre
            )
            if tuning_mod.apply_adjustments_to_yaml(project.root / CONFIG_FILENAME, adjustments):
                project = Project.open(project.root, state=project.state, storage=project.storage)
    return project, analysis


def tune(
    project_dir: ProjectRef,
    *,
    apply: bool = False,
    force: bool = False,
) -> TuneResult:
    """Profile track characteristics from lyrics, style, and analysis, and tune project.yaml."""
    project = open_project(project_dir, pull=False)
    lyrics_text, style_text = tuning_mod.read_optional_project_inputs(project)
    try:
        analysis: Analysis | None = project.load_analysis()
    except MVDError:
        analysis = None
    profile = tuning_mod.profile_track(
        lyrics_text=lyrics_text,
        style_text=style_text,
        title_hint=project.config.title,
        analysis=analysis,
    )
    from mvdirector.audio import genre as genre_mod

    resolved_genre = (
        genre_mod.resolve_genre_name(analysis, project.config.music.genre)
        if analysis is not None or project.config.music.genre != "auto"
        else None
    )
    adjustments = tuning_mod.recommend_adjustments(
        project.config, profile, force=force, genre=resolved_genre
    )
    wrote_yaml = False
    if apply and any(adj.applied for adj in adjustments):
        with project.run_lock():
            project = open_project(project_dir, pull=False)
            adjustments = tuning_mod.recommend_adjustments(
                project.config, profile, force=force, genre=resolved_genre
            )
            if any(adj.applied for adj in adjustments):
                tuning_mod.apply_adjustments_to_yaml(project.root / CONFIG_FILENAME, adjustments)
                wrote_yaml = True
    report = tuning_mod.render_tune_report(profile, adjustments, applied_to_yaml=wrote_yaml)
    return TuneResult(
        profile=profile,
        adjustments=adjustments,
        applied_to_yaml=wrote_yaml,
        report=report,
    )


@dataclass
class BriefResult:
    lyrics_path: Path
    style_path: Path
    suno_style: str


def brief(
    project_dir: ProjectRef,
    idea: str,
    duration: int | None = None,
    vibe: str | None = None,
    overwrite: bool = False,
    *,
    exclusions: Sequence[str] | None = None,
    do_not_show: Sequence[str] | None = None,
) -> BriefResult:
    """Draft Suno-ready lyrics.txt and style.md from a concept."""
    project = open_project(project_dir)
    ensure_writable(project, overwrite=overwrite)
    merged_exclusions = normalize_exclusions(
        [
            *project.config.inputs.exclusions,
            *(exclusions or ()),
            *(do_not_show or ()),
        ]
    )
    with _close_llm(_build_project_llm(project)) as llm:
        generated = generate_brief(
            idea,
            llm=llm,
            duration_seconds=duration,
            vibe=vibe,
            exclusions=merged_exclusions,
        )
    with project.run_lock():
        ensure_writable(project, overwrite=overwrite)  # re-check: another job may have written
        lyrics_path, style_path = write_brief(
            project,
            generated,
            overwrite=overwrite,
            exclusions=merged_exclusions,
        )
        project.storage.push()
    return BriefResult(lyrics_path, style_path, generated.suno_style)


def _read_text_input(path: Path, label: str) -> str:
    try:
        return path.read_text("utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Could not read {label} file {path}: {exc}") from exc


PlanPhase = Literal["full", "treatment", "shots"]


def plan(
    project_dir: ProjectRef,
    overwrite: bool = False,
    *,
    mode: ProjectMode | None = None,
    tracklist: Path | None = None,
    video_style: VideoStyle | None = None,
    exclusions: Sequence[str] | None = None,
    do_not_show: Sequence[str] | None = None,
    on_milestone: Callable[[str, dict[str, Any]], None] | None = None,
    phase: PlanPhase = "full",
    prompt_event_sink: PromptEventSink | None = None,
) -> tuple[Project, Manifest]:
    """Create the shot manifest (or just the pre-shot treatment / shots from treatment)."""
    if phase not in ("full", "treatment", "shots"):
        raise ConfigError(
            f"Unsupported plan phase {phase!r}; expected 'full', 'treatment', or 'shots'."
        )
    project = _with_mode(open_project(project_dir), mode)
    merged_exclusions = normalize_exclusions([*(exclusions or ()), *(do_not_show or ())])
    with project.run_lock():
        if phase == "shots":
            if not project.state.has_manifest():
                raise MVDError("No treatment manifest found. Run plan_treatment first.")
        elif project.state.has_manifest() and not overwrite:
            raise MVDError("manifest.json already exists. Pass --overwrite to replace it.")
        inputs = project.config.inputs
        standard_tune_ctx: tuple[Analysis, str, str] | None = None
        if project.config.mode is ProjectMode.MIX:
            if phase != "full":
                raise ConfigError(f"Plan phase {phase!r} applies to standard mode, not mix mode.")
            if video_style is not None:
                raise ConfigError("--style / video_style applies to standard mode, not mix mode.")
            resolved_tracklist = _resolve_tracklist_arg(project, tracklist)
            if resolved_tracklist is not None:
                analysis = analyze_mix_project(project, tracklist_override=resolved_tracklist)
                project.save_analysis(analysis)
            else:
                analysis = project.load_analysis()
            style_text = ""
            if inputs.style:
                style_path = project.path(inputs.style)
                if style_path.is_file():
                    style_text = _read_text_input(style_path, "style")
                    if tuning_mod.is_starter_input_text(style_text, "style.md"):
                        log.info("Ignoring unmodified starter %s in mix plan.", style_path.name)
                        style_text = ""
            with _close_llm(_build_project_llm(project)) as llm:
                manifest = build_mix_manifest(
                    project.config,
                    analysis,
                    style_text,
                    llm,
                    exclusions=merged_exclusions,
                )
                repair_manifest_prompts(
                    manifest,
                    config=project.config,
                    llm=llm,
                    prompt_event_sink=prompt_event_sink,
                )
        else:
            if tracklist is not None:
                raise ConfigError(
                    "--tracklist requires mix mode (--mode mix or mode: mix in project.yaml)."
                )
            plan_config = hydrate_workflow_profile_capabilities(project.config, project.root)
            if video_style is not None:
                plan_config = plan_config.model_copy(deep=True)
                plan_config.planning.video_style = video_style
            mix_candidate = project.path(inputs.mix) if inputs.mix else None
            mix_path = mix_candidate if (mix_candidate and mix_candidate.is_file()) else None
            if plan_config.planning.video_style is VideoStyle.LIPSYNC:
                lyrics_text = _read_text_input(
                    project.input_path(inputs.lyrics, "lyrics"), "lyrics"
                )
            else:
                lyrics_candidate = project.path(inputs.lyrics) if inputs.lyrics else None
                lyrics_text = (
                    _read_text_input(lyrics_candidate, "lyrics")
                    if lyrics_candidate is not None and lyrics_candidate.is_file()
                    else ""
                )
            if tuning_mod.is_starter_input_text(lyrics_text, "lyrics.txt"):
                log.info(
                    "Ignoring unmodified starter lyrics template; "
                    "planning without placeholder lyrics."
                )
                lyrics_text = ""
            style_text = _read_text_input(project.input_path(inputs.style, "style"), "style")
            if tuning_mod.is_starter_input_text(style_text, "style.md"):
                log.info(
                    "Ignoring unmodified starter style template; "
                    "planning without placeholder brief."
                )
                style_text = ""
            analysis = project.load_analysis()
            shots_llm_cfg = plan_config.planning.shots_llm
            with ExitStack() as llm_stack:
                llm = llm_stack.enter_context(
                    _close_llm(_build_project_llm(project, plan_config.llm))
                )
                shots_llm = (
                    llm_stack.enter_context(_close_llm(_build_project_llm(project, shots_llm_cfg)))
                    if (shots_llm_cfg is not None and shots_llm_cfg.enabled)
                    else None
                )
                if phase == "shots":
                    existing = project.load_manifest()
                    manifest = direct_manifest_shots(
                        existing,
                        plan_config,
                        analysis,
                        lyrics_text,
                        style_text,
                        shots_llm if shots_llm is not None else llm,
                        exclusions=merged_exclusions,
                        on_milestone=on_milestone,
                        prompt_event_sink=prompt_event_sink,
                    )
                else:
                    wants_audio_listen = (
                        llm is not None
                        and mix_path is not None
                        and plan_config.planning.audio_listen != "never"
                        and (
                            plan_config.planning.audio_listen == "always"
                            or not getattr(llm, "supports_audio", False)
                        )
                    )
                    audio_cfg = (
                        _resolve_audio_llm_config(plan_config) if wants_audio_listen else None
                    )
                    audio_ctx = (
                        _close_llm(_build_project_llm(project, audio_cfg))
                        if audio_cfg is not None
                        else nullcontext(None)
                    )
                    with audio_ctx as audio_llm:
                        if phase == "treatment":
                            manifest = build_treatment(
                                plan_config,
                                analysis,
                                lyrics_text,
                                style_text,
                                llm,
                                mix_path=mix_path,
                                audio_llm=audio_llm,
                                exclusions=merged_exclusions,
                                on_milestone=on_milestone,
                            )
                        else:
                            manifest = build_manifest(
                                plan_config,
                                analysis,
                                lyrics_text,
                                style_text,
                                llm,
                                shots_llm=shots_llm,
                                mix_path=mix_path,
                                audio_llm=audio_llm,
                                exclusions=merged_exclusions,
                                on_milestone=on_milestone,
                                prompt_event_sink=prompt_event_sink,
                            )
            is_transient_style_override = (
                video_style is not None and video_style is not project.config.planning.video_style
            )
            if phase != "treatment" and not is_transient_style_override and plan_config.auto_tune:
                standard_tune_ctx = (analysis, lyrics_text, style_text)
        project.save_manifest(manifest)
        # Persist auto-tuned planning.max_lipsync_share only after manifest.json is safely saved,
        # only when shots were planned (never during treatment-only), and only without a transient
        # one-shot video_style override so disk config is never clobbered or prematurely locked.
        if standard_tune_ctx is not None:
            tune_analysis, tune_lyrics, tune_style = standard_tune_ctx
            cfg_path = project.root / CONFIG_FILENAME
            try:
                if cfg_path.is_file() and not cfg_path.is_symlink():
                    disk_cfg = load_config(cfg_path)
                    same_inputs = (
                        disk_cfg.auto_tune
                        and disk_cfg.mode is ProjectMode.STANDARD
                        and (
                            disk_cfg.planning.max_lipsync_share,
                            disk_cfg.planning.video_style,
                            disk_cfg.music.genre,
                            disk_cfg.title,
                            disk_cfg.inputs.lyrics,
                            disk_cfg.inputs.style,
                            disk_cfg.inputs.mix,
                        )
                        == (
                            plan_config.planning.max_lipsync_share,
                            plan_config.planning.video_style,
                            plan_config.music.genre,
                            plan_config.title,
                            plan_config.inputs.lyrics,
                            plan_config.inputs.style,
                            plan_config.inputs.mix,
                        )
                    )
                    if same_inputs:
                        _, disk_tuned = tuning_mod.tune_config_for_planning(
                            disk_cfg, tune_analysis, lyrics_text=tune_lyrics, style_text=tune_style
                        )
                        share_adjs = [
                            a
                            for a in disk_tuned
                            if a.applied and a.key == "planning.max_lipsync_share"
                        ]
                        if share_adjs and tuning_mod.apply_adjustments_to_yaml(
                            cfg_path, share_adjs
                        ):
                            project.config.planning.max_lipsync_share = share_adjs[0].recommended
            except (ConfigError, OSError) as exc:
                log.warning(
                    "Could not persist auto-tuned planning.max_lipsync_share to %s: %s",
                    cfg_path,
                    exc,
                )
    return project, manifest


def plan_treatment(
    project_dir: ProjectRef,
    overwrite: bool = False,
    *,
    video_style: VideoStyle | None = None,
    exclusions: Sequence[str] | None = None,
    do_not_show: Sequence[str] | None = None,
    on_milestone: Callable[[str, dict[str, Any]], None] | None = None,
) -> tuple[Project, Manifest]:
    """Draft only the visual bible, story arc, cast, and sets before directing individual shots."""
    return plan(
        project_dir,
        overwrite=overwrite,
        video_style=video_style,
        exclusions=exclusions,
        do_not_show=do_not_show,
        on_milestone=on_milestone,
        phase="treatment",
    )


def plan_shots_from_treatment(
    project_dir: ProjectRef,
    *,
    video_style: VideoStyle | None = None,
    exclusions: Sequence[str] | None = None,
    do_not_show: Sequence[str] | None = None,
    on_milestone: Callable[[str, dict[str, Any]], None] | None = None,
    prompt_event_sink: PromptEventSink | None = None,
) -> tuple[Project, Manifest]:
    """Direct beat-locked shots using the project's existing approved treatment manifest."""
    return plan(
        project_dir,
        overwrite=True,
        video_style=video_style,
        exclusions=exclusions,
        do_not_show=do_not_show,
        on_milestone=on_milestone,
        phase="shots",
        prompt_event_sink=prompt_event_sink,
    )


# --- references, plates, props, previz --------------------------------------------------------


def _build_run_budget(
    project: Project,
    *,
    max_gpu_seconds: float | None = None,
    max_wall_seconds: float | None = None,
) -> RunBudget:
    retry_cfg = project.config.retry
    effective_gpu = (
        max_gpu_seconds if max_gpu_seconds is not None else retry_cfg.max_gpu_seconds_per_run
    )
    effective_wall = (
        max_wall_seconds if max_wall_seconds is not None else retry_cfg.max_wall_seconds_per_run
    )
    return RunBudget(
        retry_cfg.max_generations_per_run,
        max_gpu_seconds=effective_gpu,
        max_wall_seconds=effective_wall,
    )


def generate_reference_candidates(
    project_dir: ProjectRef,
    state: str | None = None,
    character: str | None = None,
    from_character: str | None = None,
    count: int | None = None,
    comfy_provider: ComfyEndpointProvider | None = None,
    *,
    cancel_event: threading.Event | None = None,
    max_gpu_seconds: float | None = None,
    max_wall_seconds: float | None = None,
) -> list[Path]:
    """Generate candidate reference sheets (front, profile, 3/4 and face panels)."""
    project = open_project(project_dir)
    manifest = project.load_manifest()
    needs_still = reference_mod.uses_still_workflow(
        manifest, state, character, from_character=from_character
    )
    templates = load_templates(project, ["still"] if needs_still else ["t2i"])
    budget = _build_run_budget(
        project, max_gpu_seconds=max_gpu_seconds, max_wall_seconds=max_wall_seconds
    )
    with project.run_lock(), _lease(project, comfy_provider) as comfy:
        manifest = project.load_manifest()
        result = reference_mod.generate_candidates(
            project,
            manifest,
            comfy,
            templates,
            state,
            project.config.reference.candidates if count is None else count,
            character_id=character,
            from_character=from_character,
            cancel_event=cancel_event,
            budget=budget,
        )
    project.storage.push()  # candidates are not in the manifest yet; publish them now
    return result


def lock_reference(
    project_dir: ProjectRef,
    image: Path,
    state: str | None = None,
    character: str | None = None,
    single: bool = False,
    *,
    panel_bounds: Mapping[str, tuple[int, int, int, int]] | None = None,
    inset: float | None = None,
    layout: str | None = None,
) -> ReferenceSet:
    """Lock a reference sheet, cut it into panels, and use it for this wardrobe state.

    When ``layout`` is omitted (``None``), uses the candidate's ``<image>.layout.json`` sidecar
    if present or falls back to ``project.config.reference.layout``. Pass an explicit layout
    (``'row'``, ``'grid'``, ``'columns'``, or ``'headless_3panel'``) to override, or ``'auto'``
    to infer an unambiguous sheet layout from metadata or aspect ratio.
    """
    project = open_project(project_dir)
    with project.edit_manifest() as manifest:
        return reference_mod.lock_reference(
            project,
            manifest,
            image,
            state,
            split=not single,
            character_id=character,
            panel_bounds=panel_bounds,
            inset=inset,
            layout=layout,
        )


def audit_cross_shot_stills(
    project_dir: ProjectRef,
    *,
    settings: Sequence[str] | None = None,
    props: Sequence[str] | None = None,
    require_approved: bool = True,
    apply_qc_checks: bool = False,
    attach_director_notes: bool = False,
    save_sheets_dir: Path | None = None,
    llm_client: LLMClient | None = None,
    cancel_event: threading.Event | None = None,
) -> CrossShotScaleAuditReport:
    """Audit approved stills grouped by setting and recurring prop for cross-shot scale drift."""
    project = open_project(project_dir)
    snapshot, qc_cfg = project.load_manifest(), project.config.qc
    with (
        (
            nullcontext(llm_client)
            if llm_client is not None
            else _close_llm(_build_project_llm(project))
        ) as llm,
        nullcontext(llm_client) if llm_client is not None else _open_qc_llm(project, llm) as qc_llm,
    ):
        if qc_llm is None:
            raise ConfigError("A vision-capable LLM is required for cross-shot scale auditing.")
        report = run_cross_shot_scale_audit(
            snapshot,
            project.root,
            VisionJudge(qc_llm),
            settings=settings,
            props=props,
            require_approved=require_approved,
            hard_min=qc_cfg.cross_shot_hard_min,
            transient_retries=qc_cfg.vision_transient_retries,
            save_sheets_dir=save_sheets_dir,
            cancel_event=cancel_event,
        )
    if (apply_qc_checks or attach_director_notes) and report.has_audited_groups:
        with project.edit_manifest_metadata(lock_wait_seconds=15.0) as fresh:
            apply_cross_shot_audit_report(
                fresh,
                report,
                hard_min=qc_cfg.cross_shot_hard_min,
                apply_qc_checks=apply_qc_checks,
                attach_director_notes=attach_director_notes,
            )
    return report


def audit_reference_sheet(
    project_dir: ProjectRef,
    image: Path,
    *,
    state: str | None = None,
    character: str | None = None,
    min_score: float = 0.70,
    llm_client: LLMClient | None = None,
    source_photos: Sequence[Path] | None = None,
) -> tuple[bool, VisionVerdict]:
    """Audit a candidate character reference sheet for cross-panel and source-photo continuity."""
    project = open_project(project_dir)
    manifest = project.load_manifest()
    # Describe the sheet to the judge by its recorded layout (e.g. a 2x2 grid turnaround on a
    # default 'row' project), falling back to the project layout.
    sheet_layout = (
        reference_mod.recorded_sheet_layout(Path(image)) or project.config.reference.layout
    )
    if llm_client is not None:
        judge = VisionJudge(llm_client, extra_learned_rules=project.config.planning.learned_rules)
        return reference_mod.audit_reference_sheet(
            image,
            manifest,
            judge=judge,
            character_id=character,
            state_id=state,
            layout=sheet_layout,
            min_score=min_score,
            source_photos=source_photos,
        )
    with _close_llm(_build_project_llm(project)) as llm, _open_qc_llm(project, llm) as qc_llm:
        if qc_llm is None:
            raise ConfigError("A vision-capable LLM is required to audit reference sheets.")
        judge = VisionJudge(qc_llm, extra_learned_rules=project.config.planning.learned_rules)
        return reference_mod.audit_reference_sheet(
            image,
            manifest,
            judge=judge,
            character_id=character,
            state_id=state,
            layout=sheet_layout,
            min_score=min_score,
            source_photos=source_photos,
        )


def classify_source_portrait_medium(
    project_dir: ProjectRef,
    photos: Path | Sequence[Path],
    *,
    llm_client: LLMClient | None = None,
) -> SourcePortraitMediumVerdict | None:
    """Classify uploaded character portrait(s) as photorealistic vs. stylized (fails open)."""
    project = open_project(project_dir)
    with _optional_qc_judge(project, llm_client) as (judge, _):
        return reference_mod.classify_source_portrait_medium(photos, judge=judge)


def check_upload_style_domain_mismatch(
    project_dir: ProjectRef,
    photos: Path | Sequence[Path],
    *,
    style_texts: Sequence[str | None] | None = None,
    is_realistic_style: bool | None = None,
    min_confidence: float = reference_mod.DEFAULT_UPLOAD_MEDIUM_MIN_CONFIDENCE,
    llm_client: LLMClient | None = None,
) -> UploadStyleDomainCheckResult:
    """Compare uploaded portrait medium against the project's realism target (fails open)."""
    project = open_project(project_dir)
    manifest = project.load_manifest() if project.state.has_manifest() else None
    with _optional_qc_judge(project, llm_client) as (judge, skip_reason):
        return reference_mod.check_upload_style_domain_mismatch(
            photos,
            manifest=manifest,
            style_texts=style_texts,
            is_realistic_style=is_realistic_style,
            judge=judge,
            min_confidence=min_confidence,
            skip_reason=skip_reason,
        )


def audit_post_composition_reference_sheet(
    project_dir: ProjectRef,
    image: Path,
    replaced_panels: Sequence[str],
    *,
    state: str | None = None,
    character: str | None = None,
    min_score: float = 0.70,
    source_sidecar_path: Path | None = None,
    write_sidecar: bool = True,
    llm_client: LLMClient | None = None,
) -> ReferenceSheetPostCompositionResult:
    """Run a single-pass, non-retrying consistency check after verbatim panel replacement."""
    project = open_project(project_dir)
    manifest = project.load_manifest()
    target = Path(image)
    reference_mod.reject_symlink_ancestors(target, "reference sheet")
    if target.is_symlink():
        raise ConfigError(f"Refusing to audit symlinked reference sheet: {target}")
    sheet_layout = reference_mod.recorded_sheet_layout(target) or project.config.reference.layout
    with _optional_qc_judge(project, llm_client) as (judge, skip_reason):
        return reference_mod.audit_post_composition_reference_sheet(
            target,
            manifest,
            replaced_panels,
            judge=judge,
            character_id=character,
            state_id=state,
            layout=sheet_layout,
            min_score=min_score,
            source_sidecar_path=source_sidecar_path,
            write_sidecar=write_sidecar,
            skip_reason=skip_reason,
        )


def _run_seed_domain_check(
    project: Project,
    manifest: Manifest,
    photos: Sequence[Path],
    llm_client: LLMClient | None,
) -> UploadStyleDomainCheckResult:
    with _optional_qc_judge(project, llm_client) as (judge, skip_reason):
        check = reference_mod.check_upload_style_domain_mismatch(
            list(photos)[: reference_mod.MAX_AUDIT_SOURCE_PHOTOS],
            manifest=manifest,
            judge=judge,
            skip_reason=skip_reason,
        )
    if check.mismatch_detected and check.warning:
        log.warning("Seeded reference domain warning: %s", check.warning)
    return check


def seed_reference_from_photos(
    project_dir: ProjectRef,
    photos: Sequence[Path],
    *,
    angles: Sequence[str] | None = None,
    state: str | None = None,
    character: str | None = None,
    mode: Literal["direct", "generate"] = "direct",
    layout: Literal["row", "grid", "columns", "headless_3panel"] | None = None,
    include_back: bool = True,
    count: int = 1,
    lock: bool = True,
    comfy_provider: ComfyEndpointProvider | None = None,
    check_upload_domain: bool = False,
    llm_client: LLMClient | None = None,
    cancel_event: threading.Event | None = None,
    max_gpu_seconds: float | None = None,
    max_wall_seconds: float | None = None,
) -> SeedReferenceResult:
    """Seed a character reference sheet from 1–10 angle photos (direct or ComfyUI synthesis)."""
    if mode not in ("direct", "generate"):
        raise ConfigError(f"Unknown seed mode {mode!r}; expected 'direct' or 'generate'.")
    if isinstance(count, bool) or count < 1:
        raise ConfigError(f"Candidate count must be >= 1, got {count}.")
    if not photos or len(photos) > reference_mod.MAX_SEED_PHOTOS:
        raise ConfigError(
            f"Provide 1 to {reference_mod.MAX_SEED_PHOTOS} seed photos, got {len(photos)}."
        )
    reference_mod.normalize_seed_angles(angles, len(photos))
    for idx, photo in enumerate(photos):
        load_rgb_candidate(Path(photo), f"Seed photo #{idx + 1}")

    project = open_project(project_dir)
    domain_check: UploadStyleDomainCheckResult | None = None
    if mode == "direct":
        if check_upload_domain:
            snapshot = project.load_manifest()
            reference_mod.target_state(snapshot, state, character)
            domain_check = _run_seed_domain_check(project, snapshot, photos, llm_client)
        with project.edit_manifest() as manifest:
            result = reference_mod.seed_from_photos(
                project,
                manifest,
                photos,
                angles=angles,
                state_id=state,
                character_id=character,
                mode="direct",
                layout=layout,
                include_back=include_back,
                count=count,
                lock=lock,
            )
        return replace(result, domain_check=domain_check) if domain_check is not None else result

    manifest = project.load_manifest()
    reference_mod.target_state(manifest, state, character)
    templates = load_templates(project, ["still"])
    if not templates["still"].accepts("reference_image"):
        raise ConfigError(
            f"Workflow '{templates['still'].name}' must bind 'reference_image' to seed from photos."
        )
    if check_upload_domain:
        domain_check = _run_seed_domain_check(project, manifest, photos, llm_client)
    budget = _build_run_budget(
        project, max_gpu_seconds=max_gpu_seconds, max_wall_seconds=max_wall_seconds
    )
    with project.run_lock(), _lease(project, comfy_provider) as comfy:
        manifest = project.load_manifest()
        result = reference_mod.seed_from_photos(
            project,
            manifest,
            photos,
            angles=angles,
            state_id=state,
            character_id=character,
            mode="generate",
            layout=layout,
            include_back=include_back,
            count=count,
            lock=lock,
            comfy=comfy,
            templates=templates,
            cancel_event=cancel_event,
            budget=budget,
        )
        if domain_check is not None:
            result = replace(result, domain_check=domain_check)
        if lock:
            project.save_manifest(manifest)
            return result
    project.storage.push()
    return result


def _workflow_bindings_exist(project: Project, name: str) -> bool:
    """True when ``name`` is configured in ``comfy.workflows`` and its bindings file exists."""
    rel = project.config.comfy.workflows.get(name)
    if not rel:
        return False
    try:
        return project.path(Path(project.config.comfy.workflows_dir) / rel).is_file()
    except ConfigError:
        return False


def _optional_workflow_loadable(project: Project, name: str) -> bool:
    """True when optional workflow ``name`` has loadable bindings and its referenced graph file."""
    rel = project.config.comfy.workflows.get(name)
    if not rel:
        return False
    try:
        bindings_path = project.path(Path(project.config.comfy.workflows_dir) / rel)
        if not bindings_path.is_file():
            return False
        WorkflowTemplate.load(name, bindings_path, root=project.root, environ=project.environ())
        return True
    except (MVDError, OSError):
        return False


def generate_reference_videos(
    project_dir: ProjectRef,
    state: str | None = None,
    character: str | None = None,
    count: int | None = None,
    comfy_provider: ComfyEndpointProvider | None = None,
    *,
    vision_judge: VisionJudge | None = None,
    cancel_event: threading.Event | None = None,
    max_gpu_seconds: float | None = None,
    max_wall_seconds: float | None = None,
) -> list[Path]:
    """Generate candidate silent turnaround reference videos from a locked sheet."""
    project = open_project(project_dir)
    manifest = project.load_manifest()
    workflow_name = "ref_video" if "ref_video" in project.config.comfy.workflows else "i2v"
    templates = load_templates(project, [workflow_name])
    budget = _build_run_budget(
        project, max_gpu_seconds=max_gpu_seconds, max_wall_seconds=max_wall_seconds
    )
    if vision_judge is not None:
        with project.run_lock(), _lease(project, comfy_provider) as comfy:
            manifest = project.load_manifest()
            result = reference_mod.generate_video_candidates(
                project,
                manifest,
                comfy,
                templates,
                state,
                project.config.reference.video_candidates if count is None else count,
                character_id=character,
                vision_judge=vision_judge,
                cancel_event=cancel_event,
                budget=budget,
            )
    else:
        with _close_llm(_build_project_llm(project)) as llm, _open_qc_llm(project, llm) as qc_llm:
            judge = (
                VisionJudge(
                    qc_llm,
                    blind_observer=project.config.qc.vision_blind_observer,
                    extra_learned_rules=project.config.planning.learned_rules,
                )
                if qc_llm is not None
                else None
            )
            with project.run_lock(), _lease(project, comfy_provider) as comfy:
                manifest = project.load_manifest()
                result = reference_mod.generate_video_candidates(
                    project,
                    manifest,
                    comfy,
                    templates,
                    state,
                    project.config.reference.video_candidates if count is None else count,
                    character_id=character,
                    vision_judge=judge,
                    cancel_event=cancel_event,
                    budget=budget,
                )
    project.storage.push()  # candidates are not in the manifest yet; publish them now
    return result


def lock_reference_video(
    project_dir: ProjectRef,
    video: Path,
    state: str | None = None,
    character: str | None = None,
    *,
    force: bool = False,
) -> str:
    """Lock a silent turnaround reference video for this character/wardrobe state."""
    project = open_project(project_dir)
    with project.edit_manifest() as manifest:
        return reference_mod.lock_reference_video(
            project, manifest, video, state, character_id=character, force=force
        )


def generate_plates(
    project_dir: ProjectRef,
    set_name: str | None = None,
    style_ref: Path | None = None,
    embed_set: str | None = None,
    from_set: str | None = None,
    count: int | None = None,
    comfy_provider: ComfyEndpointProvider | None = None,
    *,
    cancel_event: threading.Event | None = None,
    max_gpu_seconds: float | None = None,
    max_wall_seconds: float | None = None,
) -> dict[str, list[Path]]:
    """Generate candidate images of the empty sets."""
    project = open_project(project_dir)
    manifest = project.load_manifest()
    target_scene = manifest.visual_bible.find_set(set_name) if set_name is not None else None
    needs_still = (
        style_ref is not None
        or embed_set is not None
        or from_set is not None
        or (
            bool(target_scene and target_scene.parent_set)
            if set_name is not None
            else any(s.parent_set for s in manifest.visual_bible.settings)
        )
    )
    base_name = "plates_image" if _workflow_bindings_exist(project, "plates_image") else "t2i"
    wf_names = [base_name, "still"] if needs_still else [base_name]
    templates = load_templates(project, wf_names)
    budget = _build_run_budget(
        project, max_gpu_seconds=max_gpu_seconds, max_wall_seconds=max_wall_seconds
    )
    with project.run_lock(), _lease(project, comfy_provider) as comfy:
        manifest = project.load_manifest()
        result = plates_mod.generate_candidates(
            project,
            manifest,
            comfy,
            templates if (needs_still or base_name == "plates_image") else templates[base_name],
            set_name,
            project.config.plates.candidates if count is None else count,
            style_ref=style_ref,
            embed_set=embed_set,
            from_set=from_set,
            cancel_event=cancel_event,
            budget=budget,
        )
    project.storage.push()  # candidates are not in the manifest yet; publish them now
    return result


def generate_dual_plates(
    project_dir: ProjectRef,
    set_name: str | None = None,
    count: int | None = None,
    *,
    lock: bool = False,
    comfy_provider: ComfyEndpointProvider | None = None,
    cancel_event: threading.Event | None = None,
    max_gpu_seconds: float | None = None,
    max_wall_seconds: float | None = None,
) -> dict[str, DualPlateResult]:
    """Generate paired wide-room + close-up spot plate candidates for one or every set."""
    project = open_project(project_dir)
    manifest = project.load_manifest()
    base_name = "plates_image" if _workflow_bindings_exist(project, "plates_image") else "t2i"
    wf_names = [base_name]
    if _workflow_bindings_exist(project, "still"):
        wf_names.append("still")
    templates = load_templates(project, wf_names)
    cand_count = project.config.plates.candidates if count is None else count
    budget = _build_run_budget(
        project, max_gpu_seconds=max_gpu_seconds, max_wall_seconds=max_wall_seconds
    )
    with project.run_lock(), _lease(project, comfy_provider) as comfy:
        manifest = project.load_manifest()
        result = plates_mod.generate_dual_plate_candidates(
            project,
            manifest,
            comfy,
            templates,
            set_name,
            cand_count,
            lock=lock,
            cancel_event=cancel_event,
            budget=budget,
        )
        if lock:
            project.save_manifest(manifest)
            return result
    project.storage.push()
    return result


def lock_plate(
    project_dir: ProjectRef,
    image: Path,
    set_name: str,
    *,
    spot: Path | None = None,
    is_user_photo: bool = False,
) -> Path:
    """Lock an image as a set's plate (and optional close-up spot plate on ``spot_path``)."""
    project = open_project(project_dir)
    with project.edit_manifest() as manifest:
        locked = plates_mod.lock_plate(
            project, manifest, image, set_name, is_user_photo=is_user_photo
        )
        if spot is not None:
            plates_mod.lock_spot_plate(project, manifest, spot, set_name)
        return locked


def lock_plate_panel(
    project_dir: ProjectRef,
    image: Path,
    set_name: str,
    angle: str,
    *,
    is_user_photo: bool = False,
    compose_sheet: bool = True,
) -> Path:
    """Lock a single angle image (wide, reverse, side, detail) onto a set's turnaround panels."""
    project = open_project(project_dir)
    with project.edit_manifest() as manifest:
        return plates_mod.lock_plate_panel(
            project,
            manifest,
            image,
            set_name,
            angle,
            is_user_photo=is_user_photo,
            compose_sheet=compose_sheet,
        )


def lock_dual_plates(
    project_dir: ProjectRef,
    wide_image: Path,
    spot_image: Path,
    set_name: str,
) -> SetDesign:
    """Lock paired wide-room and close-up spot plates onto ``set_name``."""
    project = open_project(project_dir)
    with project.edit_manifest() as manifest:
        return plates_mod.lock_dual_plates(project, manifest, wide_image, spot_image, set_name)


def generate_plate_turnaround(
    project_dir: ProjectRef,
    set_name: str,
    *,
    count: int = 1,
    lock: bool = True,
    inset: float = 0.012,
    preserve_uploaded_angles: bool = True,
    comfy_provider: ComfyEndpointProvider | None = None,
    cancel_event: threading.Event | None = None,
    max_gpu_seconds: float | None = None,
    max_wall_seconds: float | None = None,
) -> PlateTurnaroundResult:
    """Generate a 2x2 multi-angle turnaround sheet from an approved set plate.

    When ``preserve_uploaded_angles=True`` and all 4 angles are already creator-uploaded
    originals on disk, composes the 2x2 sheet locally with zero GPU lease.
    """
    if isinstance(inset, bool) or not 0.0 <= inset < 0.2:
        raise ConfigError(f"Turnaround panel inset must be in [0.0, 0.2), got {inset!r}.")
    if isinstance(count, bool) or count < 1:
        raise ConfigError(f"Plate turnaround candidate count must be >= 1, got {count}.")

    project = open_project(project_dir)
    manifest = project.load_manifest()
    scene = plates_mod.find_set(manifest, set_name)

    if preserve_uploaded_angles:
        with project.run_lock():
            fresh_manifest = project.load_manifest()
            direct_result = plates_mod.compose_direct_turnaround_if_complete(
                project, fresh_manifest, set_name, lock=lock
            )
            if direct_result is not None:
                if lock:
                    project.save_manifest(fresh_manifest)
                project.storage.push()
                return direct_result
            manifest = fresh_manifest
            scene = plates_mod.find_set(manifest, set_name)

    seed_rel = scene.plate or scene.panel()
    if not seed_rel:
        raise ConfigError(
            f"Lock a plate for '{scene.name}' before generating a turnaround: "
            f'`mvd plates lock <image> --set "{scene.name}"`.'
        )
    if not project.path(seed_rel).is_file():
        raise ConfigError(f"Plate file for '{scene.name}' is missing: {seed_rel}")
    templates = load_templates(project, ["still"])
    plates_mod.resolve_ref_workflow(templates, f"generate turnaround for '{scene.name}'")
    budget = _build_run_budget(
        project, max_gpu_seconds=max_gpu_seconds, max_wall_seconds=max_wall_seconds
    )

    with project.run_lock(), _lease(project, comfy_provider) as comfy:
        manifest = project.load_manifest()
        result = plates_mod.generate_turnaround(
            project,
            manifest,
            comfy,
            templates,
            set_name,
            count=count,
            lock=lock,
            inset=inset,
            preserve_uploaded_angles=preserve_uploaded_angles,
            cancel_event=cancel_event,
            budget=budget,
        )
        if lock:
            project.save_manifest(manifest)
            return result
    project.storage.push()
    return result


def edit_plate(
    project_dir: ProjectRef,
    set_name: str,
    instruction: str,
    *,
    angle: str | None = None,
    count: int = 1,
    lock: bool = True,
    mask: Path | None = None,
    markup: Path | None = None,
    comfy_provider: ComfyEndpointProvider | None = None,
    cancel_event: threading.Event | None = None,
    max_gpu_seconds: float | None = None,
    max_wall_seconds: float | None = None,
) -> PlateEditResult:
    """Edit an existing locked set plate (or turnaround angle panel) in place."""
    if isinstance(count, bool) or count < 1:
        raise ConfigError(f"Plate edit candidate count must be >= 1, got {count}.")
    if not instruction or not instruction.strip():
        raise ConfigError("Provide a non-empty instruction for in-place plate editing.")

    project = open_project(project_dir)
    manifest = project.load_manifest()
    scene = plates_mod.find_set(manifest, set_name)
    if angle is not None and angle.strip():
        norm_angle = angle.strip().lower()
        source_rel = scene.panels.get(norm_angle)
        if not source_rel:
            raise ConfigError(
                f"No locked '{norm_angle}' turnaround panel exists for set '{scene.name}'."
            )
    else:
        source_rel = scene.plate
        if not source_rel:
            raise ConfigError(
                f"Lock a plate for '{scene.name}' before editing it in place: "
                f'`mvd plates lock <image> --set "{scene.name}"`.'
            )
    if not project.path(source_rel).is_file():
        raise ConfigError(f"Plate file for '{scene.name}' is missing: {source_rel}")

    templates = load_templates(project, ["still"])
    plates_mod.resolve_ref_workflow(templates, f"edit plate '{scene.name}' in place")
    budget = _build_run_budget(
        project, max_gpu_seconds=max_gpu_seconds, max_wall_seconds=max_wall_seconds
    )

    with project.run_lock(), _lease(project, comfy_provider) as comfy:
        manifest = project.load_manifest()
        result = plates_mod.edit_plate(
            project,
            manifest,
            comfy,
            templates,
            set_name,
            instruction,
            count=count,
            angle=angle,
            mask=mask,
            markup=markup,
            lock=lock,
            cancel_event=cancel_event,
            budget=budget,
        )
        if lock:
            project.save_manifest(manifest)
    project.storage.push()
    return result


def lock_plate_turnaround(
    project_dir: ProjectRef,
    image: Path,
    set_name: str,
    *,
    inset: float = 0.012,
    preserve_uploaded_angles: bool = True,
) -> SetDesign:
    """Lock a 2x2 multi-angle set turnaround sheet and crop its 4 angle panels."""
    project = open_project(project_dir)
    with project.edit_manifest() as manifest:
        return plates_mod.lock_turnaround(
            project,
            manifest,
            Path(image),
            set_name,
            inset=inset,
            preserve_uploaded_angles=preserve_uploaded_angles,
        )


def generate_props(
    project_dir: ProjectRef,
    prop: str | None = None,
    count: int | None = None,
    comfy_provider: ComfyEndpointProvider | None = None,
    *,
    cancel_event: threading.Event | None = None,
    max_gpu_seconds: float | None = None,
    max_wall_seconds: float | None = None,
) -> dict[str, list[Path]]:
    """Generate candidate two-angle reference sheets for recurring hero props."""
    project = open_project(project_dir)
    manifest = project.load_manifest()
    template = load_templates(project, ["t2i"])["t2i"]
    budget = _build_run_budget(
        project, max_gpu_seconds=max_gpu_seconds, max_wall_seconds=max_wall_seconds
    )
    with project.run_lock(), _lease(project, comfy_provider) as comfy:
        manifest = project.load_manifest()
        result = props_mod.generate_candidates(
            project,
            manifest,
            comfy,
            template,
            prop,
            project.config.props.candidates if count is None else count,
            cancel_event=cancel_event,
            budget=budget,
        )
    project.storage.push()  # candidates are not in the manifest yet; publish them now
    return result


def lock_prop(project_dir: ProjectRef, image: Path, prop: str) -> Path:
    """Lock a two-angle prop sheet, used as a reference on shots containing that prop."""
    project = open_project(project_dir)
    with project.edit_manifest() as manifest:
        return props_mod.lock_prop(project, manifest, image, prop)


def generate_previz(
    project_dir: ProjectRef, shot_ids: list[str] | None = None, overwrite: bool = False
) -> list[Path]:
    """Plan and render flat-shaded 3D blocking previz MP4s for selected shots."""
    project = open_project(project_dir)
    with _close_llm(_build_project_llm(project)) as llm, project.edit_manifest() as manifest:
        return previz_mod.generate_previz(
            project, manifest, llm, shot_ids=shot_ids, overwrite=overwrite
        )


def lock_previz(
    project_dir: ProjectRef, video: Path, shot_id: str, mapping: str | None = None
) -> Path:
    """Attach a custom 3D blocking video to a shot."""
    project = open_project(project_dir)
    with project.edit_manifest() as manifest:
        return previz_mod.lock_previz(project, manifest, video, shot_id, mapping=mapping)


def refine_previz(project_dir: ProjectRef, shot_id: str, feedback: str) -> Path:
    """Refine a shot's 3D blocking plan with LLM feedback and re-render its previz MP4."""
    project = open_project(project_dir)
    with _close_llm(_build_project_llm(project)) as llm, project.edit_manifest() as manifest:
        return previz_mod.refine_previz_shot(project, manifest, llm, shot_id, feedback)


def attach_shot_sketch(
    project_dir: ProjectRef,
    shot_id: str,
    image: Path | None = None,
    *,
    clear: bool = False,
    analyze_with_llm: bool = False,
    reset_still: bool = False,
) -> Path | None:
    """Attach (or clear) a rough framing sketch image on a shot."""
    project = open_project(project_dir)
    manifest = project.load_manifest()
    _require_known_shots(manifest, [shot_id])
    if clear:
        with project.edit_manifest() as locked_manifest:
            shot = locked_manifest.shot(shot_id)
            shot.sketch_image = None
            shot.sketch_guidance = ""
            if reset_still:
                still_budget = project.config.attempt_budget(shot.start, kind=AssetKind.STILL)
                video_budget = project.config.attempt_budget(shot.start, kind=AssetKind.VIDEO)
                shot.still_restarts = 0
                shot.still.reset(still_budget, supersede=True, reviewer_reset=True)
                shot.video.reset(video_budget, supersede=True, reviewer_reset=True)
        return None
    if image is None:
        raise ConfigError("Provide a sketch image path or pass clear=True.")
    sketch_img = load_rgb_candidate(Path(image), "Sketch")
    dst = project.sketch_path(shot_id)
    atomic_save_png(sketch_img, dst)

    guidance = ""
    if analyze_with_llm:
        # Ask the model before taking the project lock so a slow request never blocks other jobs.
        with _close_llm(_build_project_llm(project)) as llm:
            if llm is not None:
                guidance = previz_plan_mod.describe_sketch_blocking(
                    manifest.shot(shot_id), manifest, dst, llm
                )
    with project.edit_manifest() as locked_manifest:
        shot = locked_manifest.shot(shot_id)
        replacing = shot.sketch_image is not None
        shot.sketch_image = project.rel(dst)
        if guidance:
            shot.sketch_guidance = guidance
        elif replacing:
            # The old guidance described the replaced sketch, not this one.
            shot.sketch_guidance = ""
        if reset_still:
            still_budget = project.config.attempt_budget(shot.start, kind=AssetKind.STILL)
            video_budget = project.config.attempt_budget(shot.start, kind=AssetKind.VIDEO)
            shot.still_restarts = 0
            shot.still.reset(still_budget, supersede=True, reviewer_reset=True)
            shot.video.reset(video_budget, supersede=True, reviewer_reset=True)
    return dst


# --- generation -------------------------------------------------------------------------------


@dataclass
class GenerateResult:
    project: Project
    manifest: Manifest
    active_checks: list[str] = field(default_factory=list)
    skipped_checks: list[tuple[str, str]] = field(default_factory=list)
    budget_message: str | None = None


def _require_known_shots(manifest: Manifest, shots: Sequence[str]) -> None:
    """Fail on shot ids the manifest does not have instead of silently doing nothing.

    A mistyped ``--shot s01`` (for ``s001``) used to filter the run down to zero shots and exit
    successfully, which reads as "done" while no work was attempted.
    """
    known = {shot.id for shot in manifest.shots}
    unknown = [sid for sid in dict.fromkeys(shots) if sid not in known]
    if unknown:
        listed = ", ".join(repr(sid) for sid in unknown[:10])
        more = f" (and {len(unknown) - 10} more)" if len(unknown) > 10 else ""
        raise MVDError(f"No shot with id {listed}{more} in the manifest.")


def _resolve_target_shots(
    manifest: Manifest,
    shots: list[str] | None,
    chapters: list[str] | None,
) -> list[str] | None:
    if shots is not None:
        _require_known_shots(manifest, shots)
    if chapters is None:
        return list(shots) if shots is not None else None
    if manifest.mode is not ProjectMode.MIX:
        raise MVDError("--chapter is only supported on mix-mode projects.")
    try:
        chapter_shots = manifest.shots_for_chapters(chapters)
    except KeyError as exc:
        raise MVDError(str(exc)) from exc
    if shots is None:
        return chapter_shots
    combined = list(shots)
    seen = set(combined)
    combined.extend(sid for sid in chapter_shots if sid not in seen)
    return combined


def select_canary_shot(manifest: Manifest) -> str:
    """Pick 1 representative hero shot for a fast pre-batch canary smoke test.

    Prefers the first ``LIPSYNC`` close-up/medium-close shot with an approved still (or any
    ``LIPSYNC`` shot with a still), falling back to the first renderable shot.
    """
    if not manifest.shots:
        raise MVDError("Manifest has no shots to select a canary shot from.")

    def _has_approved_still(shot: Shot) -> bool:
        return (
            shot.still.status is AssetStatus.PASSED or shot.still.accepted_by_reviewer
        ) and shot.still.active_attempt() is not None

    def _has_any_still(shot: Shot) -> bool:
        return shot.still.active_attempt() is not None

    close_framings = (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
    tiers: tuple[Callable[[Shot], bool], ...] = (
        lambda s: (
            s.type is ShotType.LIPSYNC and s.framing in close_framings and _has_approved_still(s)
        ),
        lambda s: s.type is ShotType.LIPSYNC and _has_approved_still(s),
        lambda s: s.type is ShotType.LIPSYNC and s.framing in close_framings and _has_any_still(s),
        lambda s: s.type is ShotType.LIPSYNC and _has_any_still(s),
        lambda s: _has_approved_still(s),
        lambda s: _has_any_still(s),
        lambda s: s.type is ShotType.LIPSYNC and s.framing in close_framings,
        lambda s: s.type is ShotType.LIPSYNC,
    )
    for pred in tiers:
        for shot in manifest.shots:
            if pred(shot):
                return shot.id
    return manifest.shots[0].id


def _append_profile_workflow_names(
    project: Project,
    names: list[str],
    active_shots: list[Shot],
    kinds: list[AssetKind],
) -> None:
    """Append ``comfy.workflows`` keys referenced by rules, escalations, overrides, and audio."""
    workflows = project.config.comfy.workflows
    profiles_cfg = project.config.profiles

    def _add_if_workflow(candidate: str | None) -> None:
        if (
            candidate
            and candidate not in names
            and candidate in workflows
            and candidate not in profiles_cfg
        ):
            names.append(candidate)

    def _profile_modality(candidate: str) -> str | None:
        if candidate in modality_cache:
            return modality_cache[candidate]
        mod: str | None = None
        if candidate in profiles_cfg:
            caps = profiles_cfg[candidate].capabilities
            mod = caps.modality if caps is not None else None
        elif candidate in workflows:
            try:
                bindings_path = project.path(
                    Path(project.config.comfy.workflows_dir) / workflows[candidate]
                )
                tpl = WorkflowTemplate.load(
                    candidate, bindings_path, root=project.root, environ=project.environ()
                )
                meta = tpl.effective_profile(profile_id=candidate)
                prof = ShotRunner._normalize_legacy_profile(
                    candidate,
                    tpl,
                    ResolvedProfile(profile_id=candidate, template=tpl, metadata=meta),
                    project.config,
                )
                mod = prof.capabilities.modality
            except Exception:  # noqa: BLE001
                mod = None
        if mod is None:
            if candidate in ("still", "t2i", "skin_fix"):
                mod = "image"
            elif candidate in (
                "i2v",
                "lipsync",
                "lipsync_duet",
                "lipsync_rescue",
                "hero_video",
                "broll_video",
                "draft_video",
                "motion_transfer",
                "flf2v",
                "dance",
            ):
                mod = "video"
        modality_cache[candidate] = mod
        return mod

    modality_cache: dict[str, str | None] = {}
    if AssetKind.VIDEO in kinds and any(s.requires_audio_input for s in active_shots):
        _add_if_workflow("lipsync")
    kind_modalities = {"image" if k is AssetKind.STILL else "video" for k in kinds}
    for rule in project.config.routing.rules:
        if rule.modality is None or rule.modality in kind_modalities:
            _add_if_workflow(rule.profile)
    for esc in project.config.retry.profile_escalations:
        if esc.from_profile != "*":
            from_mod = _profile_modality(esc.from_profile)
            if from_mod is not None and from_mod not in kind_modalities:
                continue
            _add_if_workflow(esc.from_profile)
        for target in esc.to_profiles:
            target_mod = _profile_modality(target)
            if target_mod is None or target_mod in kind_modalities:
                _add_if_workflow(target)
    for shot in active_shots:
        if AssetKind.STILL in kinds:
            _add_if_workflow(shot.image_profile_override)
        if AssetKind.VIDEO in kinds:
            _add_if_workflow(shot.video_profile_override)


def _load_templates_and_router(
    project: Project,
    names: list[str],
) -> tuple[dict[str, WorkflowTemplate], ProfileRouter]:
    """Load configured workflow templates and assemble the run's ``ProfileRouter``."""
    workflows = project.config.comfy.workflows
    profiles_cfg = project.config.profiles
    workflow_names: list[str] = []
    for name in names:
        if (name in workflows or name not in profiles_cfg) and name not in workflow_names:
            workflow_names.append(name)
    loaded_workflows = load_templates(project, workflow_names) if workflow_names else {}
    registry: dict[str, ResolvedProfile] = {}
    for name, tpl in loaded_workflows.items():
        meta = (
            tpl.effective_profile(profile_id=name)
            if hasattr(tpl, "effective_profile")
            else ProfileMetadata(id=name)
        )
        registry[name] = ShotRunner._normalize_legacy_profile(
            name,
            tpl,
            ResolvedProfile(profile_id=name, template=tpl, metadata=meta),
            project.config,
        )
    if profiles_cfg:
        registry.update(load_profile_registry(project, names=()))
    router = ProfileRouter(
        registry,
        routing=project.config.routing,
        policy=project.config.policy,
        video_config=project.config.video,
        opening_seconds=project.config.planning.opening_seconds,
        has_explicit_profiles=bool(profiles_cfg),
    )
    return dict(router.templates), router


def _resolve_still_repair_template(
    router: ProfileRouter,
    templates: dict[str, WorkflowTemplate],
    shot: Shot,
    manifest: Manifest,
    *,
    draft: bool,
) -> WorkflowTemplate:
    """Resolve a repair-capable still template or raise ``ConfigError``."""
    repair_tpl: WorkflowTemplate | None = None
    try:
        resolved_still = router.resolve(shot, AssetKind.STILL, draft=draft, manifest=manifest)
    except ConfigError:
        resolved_still = None
    if resolved_still is not None and resolved_still.template.accepts("reference_image"):
        repair_tpl = resolved_still.template
    elif shot.type.shows_singer and manifest.mode is not ProjectMode.MIX:
        repair_tpl = templates.get("still")
    else:
        t2i = templates.get("t2i")
        repair_tpl = (
            t2i if (t2i is not None and t2i.accepts("reference_image")) else templates.get("still")
        )
    if repair_tpl is None or not repair_tpl.accepts("reference_image"):
        raise ConfigError(
            f"{shot.id}: cannot repair still because no configured still workflow "
            "accepts 'reference_image'."
        )
    return repair_tpl


def _has_pending_generation_work(shots: Sequence[Shot], kinds: Sequence[AssetKind]) -> bool:
    """Return True when at least one selected shot has pending work for ``kinds``."""
    has_still = AssetKind.STILL in kinds
    for shot in shots:
        for kind in kinds:
            if kind is AssetKind.STILL:
                if shot.still.status is AssetStatus.PENDING:
                    return True
            elif shot.video.status is AssetStatus.PENDING and (
                has_still
                or shot.still.status is AssetStatus.PASSED
                or (
                    shot.continuity is ContinuityMode.CONTINUE
                    and shot.still.status is AssetStatus.PENDING
                )
                or (
                    shot.still_restarts > 0
                    and shot.review.decision is not ReviewDecision.REJECTED
                    and (
                        shot.still.status is AssetStatus.PENDING
                        or shot.still.best_passing_attempt() is not None
                    )
                )
            ):
                return True
    return False


def generate(
    project_dir: ProjectRef,
    kinds: list[AssetKind],
    shots: list[str] | None = None,
    review_mode: ReviewMode | None = None,
    skip_preflight: bool = False,
    draft: bool = False,
    observer: Observer | None = None,
    comfy_provider: ComfyEndpointProvider | None = None,
    *,
    chapters: list[str] | None = None,
    max_concurrency: int | None = None,
    canary: bool = False,
    cancel_event: threading.Event | None = None,
    max_gpu_seconds: float | None = None,
    max_wall_seconds: float | None = None,
    force_end_frame: bool = False,
    overlay_hook: Any | None = None,
    prompt_event_sink: PromptEventSink | None = None,
    attempt_cost_estimator: Callable[..., float] | None = None,
    qc_llm_cost_estimator: Callable[[CallTelemetry], float] | None = None,
    pre_escalation_tie_breaker: TieBreakerHook | None = None,
    hold_project_lock: bool = True,
    shot_workflow_overrides: Mapping[str, str] | None = None,
    video_params_hook: VideoParamsHook | None = None,
) -> GenerateResult:
    """Generate and quality-check stills and/or videos, retrying failures automatically.

    `observer` receives every `RunEvent`: preflight `warning`s and the `qc_summary` before any
    GPU time is spent, then the per-attempt events of the run. It is the one stream to persist.

    The writer lock is taken before the ComfyUI endpoint is leased, so a provider that waits
    for capacity does so while holding the lock. The manifest is reloaded under the lock, so
    changes made by another job during preflight are never overwritten.

    With ``hold_project_lock=False`` the lock is held only for brief manifest reads and
    field-level merges (see ``Project.merge_shot_updates``), so other writers can edit the
    project while GPU work runs. The caller must then keep overlapping runs off the same shots
    and keep ``clean(delete=True)`` from running until the run finishes, because files a run has
    written but not yet recorded look orphaned.
    """

    def emit(event: RunEvent) -> None:
        if observer is not None:
            observer(event)

    if canary and (shots is not None or chapters is not None):
        raise ConfigError("Cannot combine --canary with --shot or --chapter.")
    if shot_workflow_overrides:
        for raw_wf in shot_workflow_overrides.values():
            wf_name = str(raw_wf).strip()
            if wf_name and (
                "/" in wf_name
                or "\\" in wf_name
                or ".." in wf_name
                or "\x00" in wf_name
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in wf_name)
            ):
                raise ConfigError(f"Unsafe shot workflow override filename: {wf_name!r}")

    project = open_project(project_dir, review_mode)
    effective_concurrency = validate_max_concurrency(
        project.config.comfy.max_concurrency if max_concurrency is None else max_concurrency
    )
    manifest = project.load_manifest()
    selected_shots = (
        [select_canary_shot(manifest)]
        if canary
        else _resolve_target_shots(manifest, shots, chapters)
    )

    effective_kinds = list(kinds)
    if manifest.mode is ProjectMode.MIX and project.config.mix.visual_source == "stills":
        if effective_kinds == [AssetKind.VIDEO]:
            raise MVDError(
                "mix.visual_source is 'stills'; set mix.visual_source: clips in project.yaml "
                "to generate video clips."
            )
        effective_kinds = [k for k in effective_kinds if k is not AssetKind.VIDEO]

    with (
        _close_llm(_build_project_llm(project)) as llm,
        _open_qc_llm(project, llm) as qc_llm,
        _open_retry_llm(project, llm, qc_llm) as retry_llm,
    ):
        active_shots = [
            s for s in manifest.shots if selected_shots is None or s.id in selected_shots
        ]
        needs_still_for_repair = (
            AssetKind.STILL in effective_kinds
            and any(s.still.pending_strategy is RetryStrategy.REPAIR_STILL for s in active_shots)
            and _workflow_bindings_exist(project, "still")
        )
        has_profiles_cfg = bool(project.config.profiles)
        if manifest.mode is ProjectMode.MIX:
            names = (
                ["t2i"]
                if (
                    AssetKind.STILL in effective_kinds
                    and (not has_profiles_cfg or _workflow_bindings_exist(project, "t2i"))
                )
                else []
            )
            if needs_still_for_repair:
                names.append("still")
            if AssetKind.VIDEO in effective_kinds and (
                not has_profiles_cfg or _workflow_bindings_exist(project, "i2v")
            ):
                names.append("i2v")
        else:
            names = []
            if AssetKind.STILL in effective_kinds:
                if (
                    not active_shots
                    or needs_still_for_repair
                    or any(s.type.shows_singer for s in active_shots)
                ) and (not has_profiles_cfg or _workflow_bindings_exist(project, "still")):
                    names.append("still")
                if (not active_shots or any(not s.type.shows_singer for s in active_shots)) and (
                    not has_profiles_cfg or _workflow_bindings_exist(project, "t2i")
                ):
                    names.append("t2i")
            if AssetKind.VIDEO in effective_kinds:
                has_lipsync = any(s.type is ShotType.LIPSYNC for s in active_shots)
                if has_lipsync and (
                    not has_profiles_cfg or _workflow_bindings_exist(project, "lipsync")
                ):
                    names.append("lipsync")
                if not has_profiles_cfg or _workflow_bindings_exist(project, "i2v"):
                    names.append("i2v")
                retry_cfg = project.config.retry
                wants_broll_rescue = has_lipsync and (
                    retry_cfg.smart_cutaway_rescue or retry_cfg.lipsync_fallback
                )
                if (
                    wants_broll_rescue
                    and "t2i" not in names
                    and _optional_workflow_loadable(project, "t2i")
                ):
                    names.append("t2i")
        _append_profile_workflow_names(project, names, active_shots, effective_kinds)
        if (
            AssetKind.STILL in effective_kinds
            and project.config.skin_fix.enabled
            and "skin_fix" not in names
            and _workflow_bindings_exist(project, "skin_fix")
        ):
            names.append("skin_fix")
        if (
            AssetKind.STILL in effective_kinds
            and project.config.video.auto_generate_end_frames
            and "flf2v" not in names
            and _workflow_bindings_exist(project, "flf2v")
        ):
            names.append("flf2v")
        if AssetKind.VIDEO in effective_kinds:
            for opt_video_wf in (
                "hero_video",
                "broll_video",
                "draft_video",
                "lipsync_duet",
                "lipsync_rescue",
                "motion_transfer",
                "flf2v",
                "dance",
            ):
                if opt_video_wf not in names and _workflow_bindings_exist(project, opt_video_wf):
                    names.append(opt_video_wf)
        templates, router = _load_templates_and_router(project, names)
        shot_video_profiles: dict[str, ResolvedProfile] = {}
        if shot_workflow_overrides and AssetKind.VIDEO in effective_kinds:
            loaded_override_profiles: dict[str, ResolvedProfile] = {}
            wf_dir = Path(project.config.comfy.workflows_dir)
            for raw_sid, raw_wf in shot_workflow_overrides.items():
                sid = str(raw_sid).strip()
                wf_name = str(raw_wf).strip()
                if not sid or not wf_name:
                    continue
                if (
                    "/" in wf_name
                    or "\\" in wf_name
                    or ".." in wf_name
                    or "\x00" in wf_name
                    or any(ord(ch) < 32 or ord(ch) == 127 for ch in wf_name)
                ):
                    raise ConfigError(f"Unsafe shot workflow override filename: {wf_name!r}")
                prof = loaded_override_profiles.get(wf_name)
                if prof is None:
                    slot_key = wf_name.removesuffix(".bindings.json").removesuffix(".json")
                    bindings_path = project.path(wf_dir / wf_name)
                    if bindings_path.is_file():
                        tpl = WorkflowTemplate.load(
                            slot_key,
                            bindings_path,
                            root=project.root,
                            environ=project.environ(),
                        )
                        meta = (
                            tpl.effective_profile(profile_id=slot_key)
                            if hasattr(tpl, "effective_profile")
                            else ProfileMetadata(id=slot_key)
                        )
                        prof = ShotRunner._normalize_legacy_profile(
                            slot_key,
                            tpl,
                            ResolvedProfile(profile_id=slot_key, template=tpl, metadata=meta),
                            project.config,
                        )
                    elif router is not None and slot_key in router.profiles:
                        prof = router.profiles[slot_key]
                    else:
                        log.warning(
                            "Shot workflow override %r for shot %s not found at %s; "
                            "falling back to router default.",
                            wf_name,
                            sid,
                            bindings_path,
                        )
                        continue
                    loaded_override_profiles[wf_name] = prof
                shot_video_profiles[sid] = prof
        if manifest.mode is not ProjectMode.MIX and (
            AssetKind.STILL in effective_kinds or AssetKind.VIDEO in effective_kinds
        ):
            ready = check_assets(
                project, manifest, templates, selected_shots, kinds=effective_kinds
            )
            for warning in ready.warnings:
                emit(RunEvent("warning", message=f"Warning: {warning}"))
            if skip_preflight:
                for problem in ready.problems:
                    emit(RunEvent("warning", message=f"Skipping check: {problem}"))
            else:
                ready.raise_if_blocked()
        if _has_pending_generation_work(active_shots, effective_kinds):
            for label, active_llm, disable_hint in (
                ("language model", llm, "set llm.enabled: false to run without a model"),
                (
                    "Vision QC language model",
                    qc_llm if qc_llm is not llm else None,
                    "set qc.vision_enabled: false (or remove qc.llm) to run without Vision QC",
                ),
                (
                    "retry language model",
                    retry_llm if (retry_llm is not llm and retry_llm is not qc_llm) else None,
                    "remove retry.llm (or set retry.llm.enabled: false) to use default retries",
                ),
            ):
                if active_llm is not None:
                    # Fail before any GPU time is spent, not as a stream of skipped checks
                    # afterwards.
                    try:
                        ping_llm(active_llm)
                    except LLMError as exc:
                        raise LLMError(
                            f"The {label} is not usable: {exc}\nFix it (`mvd llm-check` tests the "
                            f"settings), or {disable_hint}."
                        ) from exc
        result = GenerateResult(project, manifest)
        gates = build_quality_gates(project.config, qc_llm)
        try:
            result.active_checks, result.skipped_checks = gates.check_summary()
            emit(
                RunEvent(
                    "qc_summary",
                    active_checks=result.active_checks,
                    skipped_checks=result.skipped_checks,
                )
            )
            policy = RetryPolicy(project.config.retry, project.config.seed, retry_llm)
            budget = _build_run_budget(
                project, max_gpu_seconds=max_gpu_seconds, max_wall_seconds=max_wall_seconds
            )
            effective_provider: ComfyEndpointProvider = comfy_provider or StaticComfyProvider()
            lock_cm = project.run_lock() if hold_project_lock else nullcontext()
            with lock_cm, effective_provider.lease(project) as comfy:
                if hold_project_lock:
                    manifest = result.manifest = project.load_manifest()
                else:
                    with project.acquire_run_lock(wait_seconds=15.0):
                        manifest = result.manifest = project.load_manifest()
                locked_shots = (
                    [select_canary_shot(manifest)]
                    if canary
                    else _resolve_target_shots(manifest, shots, chapters)
                )
                comfy.ping()
                on_phase_complete = None
                if (
                    project.config.qc.cross_shot_continuity
                    and AssetKind.STILL in effective_kinds
                    and not draft
                    and not canary
                    and qc_llm is not None
                    and project.config.qc.vision_enabled
                ):
                    shared = getattr(gates.image, "_vision", None)
                    judge = shared if isinstance(shared, VisionJudge) else VisionJudge(qc_llm)
                    sigs: set[tuple[str, str, tuple[tuple[str, int], ...]]] = set()
                    on_phase_complete = lambda k, ids, persist: (  # noqa: E731
                        run_post_stills_scale_audit(
                            project,
                            manifest,
                            judge,
                            wave_shot_ids=ids,
                            locked_shots=locked_shots,
                            hold_project_lock=hold_project_lock,
                            persist_fn=persist,
                            emit_warning=lambda m: emit(RunEvent("warning", message=m)),
                            audited_sigs=sigs,
                            cancel_event=cancel_event,
                        )
                        if k is AssetKind.STILL
                        else None
                    )

                runner = ShotRunner(
                    project,
                    manifest,
                    comfy,
                    gates,
                    policy,
                    templates,
                    budget,
                    observer=observer,
                    draft=draft,
                    max_concurrency=effective_concurrency,
                    comfy_provider=effective_provider,
                    router=router,
                    cancel_event=cancel_event,
                    force_end_frame=force_end_frame,
                    overlay_hook=overlay_hook,
                    prompt_event_sink=prompt_event_sink,
                    attempt_cost_estimator=attempt_cost_estimator,
                    qc_llm_cost_estimator=qc_llm_cost_estimator,
                    pre_escalation_tie_breaker=pre_escalation_tie_breaker,
                    merge_on_save=not hold_project_lock,
                    shot_video_profiles=shot_video_profiles or None,
                    on_phase_complete=on_phase_complete,
                    video_params_hook=video_params_hook,
                )
                try:
                    runner.run(effective_kinds, locked_shots)
                except BudgetExceeded as exc:
                    result.budget_message = str(exc)
                finally:
                    if hold_project_lock:
                        _save_after_run(project, manifest)
                    else:
                        _flush_merged_after_run(runner, result, shot_ids=locked_shots)
        finally:
            gates.close()
        return result


def _resolve_repair_image(project: Project, raw_path: Path, label: str) -> tuple[Path, bool]:
    """Validate an existing repair image path, preventing project-relative path traversal.

    Returns ``(resolved_path, is_inside_project)``.
    """
    if "\x00" in str(raw_path):
        raise ConfigError(f"Invalid {label} path: must not contain NUL bytes.")
    src = Path(raw_path)
    try:
        if not src.is_absolute():
            if ".." in src.parts:
                raise ConfigError(
                    f"Invalid {label} path '{raw_path}': relative path traversal ('..') "
                    "is not allowed."
                )
            if path_is_file(src):
                resolved = src.resolve()
            else:
                candidate = project.path(src)
                if not path_is_file(candidate):
                    raise ConfigError(f"{label} image not found: {raw_path}")
                resolved = candidate.resolve()
        else:
            if not path_is_file(src):
                raise ConfigError(f"{label} image not found: {raw_path}")
            resolved = src.resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        raise ConfigError(f"Invalid {label} path '{raw_path}': {exc}") from exc

    # Decode upfront so non-images or corrupt files fail immediately before acquiring locks.
    load_rgb_candidate(resolved, label)
    project_root = project.root.resolve()
    inside = resolved.is_relative_to(project_root) and not src.is_symlink()
    return resolved, inside


def _stage_repair_artifact(
    project: Project,
    shot_id: str,
    resolved: Path,
    *,
    inside_project: bool,
    suffix: Literal["mask", "markup"],
) -> str:
    """Return a validated project-relative path for a repair mask or markup PNG."""
    safe_id = require_safe_id(shot_id, "shot id")
    if inside_project:
        rel = project.rel(resolved)
        # Re-verify through project.path() and model relative-path rules.
        project.path(rel)
        validated = validate_relative_asset_path(rel, f"repair_{suffix}")
        if not validated:
            raise ConfigError(f"Invalid repair {suffix} path: {resolved}")
        return validated
    img = load_rgb_candidate(resolved, f"Repair {suffix}")
    dst = project.path(Path("assets") / "repairs" / f"{safe_id}_{suffix}.png")
    atomic_save_png(img, dst)
    validated = validate_relative_asset_path(project.rel(dst), f"repair_{suffix}")
    if not validated:
        raise ConfigError(f"Invalid repair {suffix} path: {dst}")
    return validated


def _resolve_repair_still_source(project: Project, shot: Shot) -> Attempt:
    """Return the active still attempt on disk, falling back for deferred rejections."""
    source = shot.still.active_attempt()
    if (
        source is None or not source.path or not project.path(source.path).is_file()
    ) and shot.review.decision is ReviewDecision.REJECTED:
        source = next(
            (a for a in reversed(shot.still.attempts) if a.path and project.path(a.path).is_file()),
            None,
        )
    if source is None or not source.path or not project.path(source.path).is_file():
        raise ConfigError(f"{shot.id}: no active still image on disk to repair.")
    return source


def regenerate_still(
    project_dir: ProjectRef,
    shot_id: str,
    *,
    strategy: Literal["repair", "recreate"] = "recreate",
    instruction: str = "",
    prompt_override: str | None = None,
    attempts: int | None = None,
    review_mode: ReviewMode | None = None,
    skip_preflight: bool = False,
    draft: bool = False,
    observer: Observer | None = None,
    comfy_provider: ComfyEndpointProvider | None = None,
    max_concurrency: int | None = None,
    mask: Path | None = None,
    markup: Path | None = None,
    cancel_event: threading.Event | None = None,
    max_gpu_seconds: float | None = None,
    max_wall_seconds: float | None = None,
    force_end_frame: bool = False,
    overlay_hook: Any | None = None,
    prompt_event_sink: PromptEventSink | None = None,
    attempt_cost_estimator: Callable[..., float] | None = None,
    qc_llm_cost_estimator: Callable[[CallTelemetry], float] | None = None,
    hold_project_lock: bool = True,
) -> GenerateResult:
    """Explicitly repair a shot's active still in place or recreate it from scratch."""

    def emit(event: RunEvent) -> None:
        if observer is not None:
            observer(event)

    if strategy not in ("repair", "recreate"):
        raise ConfigError(
            f"Invalid still regeneration strategy {strategy!r}; expected 'repair' or 'recreate'."
        )
    if strategy != "repair" and (mask is not None or markup is not None):
        raise ConfigError("--mask and --markup are only supported with strategy='repair'.")
    try:
        cleaned_instruction = review_policy._checked_note(instruction)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if prompt_override is not None and "\x00" in prompt_override:
        raise ConfigError("prompt_override must not contain NUL bytes.")
    if attempts is not None and (isinstance(attempts, bool) or attempts < 1):
        raise ConfigError("attempts must be an integer >= 1.")

    project = open_project(project_dir, review_mode)
    effective_concurrency = validate_max_concurrency(
        project.config.comfy.max_concurrency if max_concurrency is None else max_concurrency
    )
    manifest = project.load_manifest()
    _require_known_shots(manifest, [shot_id])
    shot = manifest.shot(shot_id)

    resolved_mask = (
        _resolve_repair_image(project, mask, "Repair mask") if mask is not None else None
    )
    resolved_markup = (
        _resolve_repair_image(project, markup, "Repair markup") if markup is not None else None
    )

    has_profiles_cfg = bool(project.config.profiles)
    if strategy == "repair":
        _resolve_repair_still_source(project, shot)
        if manifest.mode is ProjectMode.MIX:
            names = (
                ["t2i"]
                if (not has_profiles_cfg or _workflow_bindings_exist(project, "t2i"))
                else []
            )
            if _workflow_bindings_exist(project, "still"):
                names.append("still")
        elif shot.type.shows_singer:
            names = (
                ["still"]
                if (not has_profiles_cfg or _workflow_bindings_exist(project, "still"))
                else []
            )
        else:
            names = (
                ["t2i"]
                if (not has_profiles_cfg or _workflow_bindings_exist(project, "t2i"))
                else []
            )
            if _workflow_bindings_exist(project, "still"):
                names.append("still")
    else:
        if manifest.mode is ProjectMode.MIX:
            names = (
                ["t2i"]
                if (not has_profiles_cfg or _workflow_bindings_exist(project, "t2i"))
                else []
            )
        else:
            slot = "still" if shot.type.shows_singer else "t2i"
            names = (
                [slot] if (not has_profiles_cfg or _workflow_bindings_exist(project, slot)) else []
            )
    _append_profile_workflow_names(project, names, [shot], [AssetKind.STILL])
    if (
        project.config.skin_fix.enabled
        and "skin_fix" not in names
        and _workflow_bindings_exist(project, "skin_fix")
    ):
        names.append("skin_fix")
    if (
        project.config.video.auto_generate_end_frames
        and "flf2v" not in names
        and _workflow_bindings_exist(project, "flf2v")
    ):
        names.append("flf2v")

    with (
        _close_llm(_build_project_llm(project)) as llm,
        _open_qc_llm(project, llm) as qc_llm,
        _open_retry_llm(project, llm, qc_llm) as retry_llm,
    ):
        templates, router = _load_templates_and_router(project, names)
        if strategy == "repair":
            _resolve_still_repair_template(router, templates, shot, manifest, draft=draft)
        else:
            router.resolve(shot, AssetKind.STILL, draft=draft, manifest=manifest)
            if manifest.mode is not ProjectMode.MIX:
                ready = check_assets(
                    project, manifest, templates, [shot_id], kinds=[AssetKind.STILL]
                )
                for warning in ready.warnings:
                    emit(RunEvent("warning", message=f"Warning: {warning}"))
                if skip_preflight:
                    for problem in ready.problems:
                        emit(RunEvent("warning", message=f"Skipping check: {problem}"))
                else:
                    ready.raise_if_blocked()
        for label, active_llm, disable_hint in (
            ("language model", llm, "set llm.enabled: false to run without a model"),
            (
                "Vision QC language model",
                qc_llm if qc_llm is not llm else None,
                "set qc.vision_enabled: false (or remove qc.llm) to run without Vision QC",
            ),
            (
                "retry language model",
                retry_llm if (retry_llm is not llm and retry_llm is not qc_llm) else None,
                "remove retry.llm (or set retry.llm.enabled: false) to use default retries",
            ),
        ):
            if active_llm is not None:
                try:
                    ping_llm(active_llm)
                except LLMError as exc:
                    raise LLMError(
                        f"The {label} is not usable: {exc}\nFix it (`mvd llm-check` tests the "
                        f"settings), or {disable_hint}."
                    ) from exc
        result = GenerateResult(project, manifest)
        gates = build_quality_gates(project.config, qc_llm)
        try:
            result.active_checks, result.skipped_checks = gates.check_summary()
            emit(
                RunEvent(
                    "qc_summary",
                    active_checks=result.active_checks,
                    skipped_checks=result.skipped_checks,
                )
            )
            policy = RetryPolicy(project.config.retry, project.config.seed, retry_llm)
            budget = _build_run_budget(
                project, max_gpu_seconds=max_gpu_seconds, max_wall_seconds=max_wall_seconds
            )
            effective_provider: ComfyEndpointProvider = comfy_provider or StaticComfyProvider()
            lock_cm = project.run_lock() if hold_project_lock else nullcontext()
            with lock_cm, effective_provider.lease(project) as comfy:
                if not hold_project_lock:
                    comfy.ping()
                manifest = result.manifest = project.load_manifest()
                target_shot = manifest.shot(shot_id)
                if strategy == "repair":
                    _resolve_still_repair_template(
                        router, templates, target_shot, manifest, draft=draft
                    )
                else:
                    router.resolve(target_shot, AssetKind.STILL, draft=draft, manifest=manifest)
                shot_index = next(i for i, item in enumerate(manifest.shots) if item.id == shot_id)
                shot_snapshot = target_shot.model_copy(deep=True)
                attempts_before = len(target_shot.still.attempts)
                staged_repair_paths: list[str] = []
                if strategy == "repair":
                    locked_source = _resolve_repair_still_source(project, target_shot)
                    source_number = locked_source.number
                    target_shot.still.reset(
                        attempts if attempts is not None else 1,
                        keep_override=True,
                        reviewer_reset=True,
                    )
                    target_shot.still.pending_strategy = RetryStrategy.REPAIR_STILL
                    target_shot.still.repair_instruction = cleaned_instruction or None
                    target_shot.still.repair_source_attempt = source_number
                    if resolved_mask is not None:
                        staged_mask = _stage_repair_artifact(
                            project,
                            shot_id,
                            resolved_mask[0],
                            inside_project=resolved_mask[1],
                            suffix="mask",
                        )
                        target_shot.still.param_overrides["repair_mask"] = staged_mask
                        staged_repair_paths.append(staged_mask)
                    else:
                        target_shot.still.param_overrides.pop("repair_mask", None)
                    if resolved_markup is not None:
                        staged_markup = _stage_repair_artifact(
                            project,
                            shot_id,
                            resolved_markup[0],
                            inside_project=resolved_markup[1],
                            suffix="markup",
                        )
                        target_shot.still.param_overrides["repair_markup"] = staged_markup
                        staged_repair_paths.append(staged_markup)
                    else:
                        target_shot.still.param_overrides.pop("repair_markup", None)
                else:
                    extra = (
                        attempts
                        if attempts is not None
                        else project.config.attempt_budget(target_shot.start, kind=AssetKind.STILL)
                    )
                    target_shot.still_restarts = 0
                    target_shot.still.reset(
                        extra,
                        note=cleaned_instruction or None,
                        supersede=True,
                        reviewer_reset=True,
                    )
                    target_shot.still.prompt_override = None
                    target_shot.still.param_overrides = {}
                    target_shot.still.pending_strategy = (
                        RetryStrategy.REWRITE_PROMPT
                        if cleaned_instruction
                        else RetryStrategy.NEW_SEED
                    )
                if prompt_override is not None and prompt_override.strip():
                    from mvdirector.models import update_shot_spec

                    cleaned_override = prompt_override.strip()
                    update_shot_spec(target_shot, still_scene=cleaned_override)
                target_shot.video.reset(
                    project.config.attempt_budget(target_shot.start, kind=AssetKind.VIDEO),
                    supersede=True,
                    reviewer_reset=True,
                )
                target_shot.review = Review()
                pre_rollback_dump: dict[str, Any] | None = None
                if not hold_project_lock:
                    from mvdirector.project import compute_shot_field_diff

                    pre_rollback_dump = target_shot.model_dump(mode="json")
                    prep_diff = compute_shot_field_diff(
                        shot_snapshot.model_dump(mode="json"),
                        pre_rollback_dump,
                    )
                    if prep_diff or staged_repair_paths:
                        project.merge_shot_updates(
                            {shot_id: prep_diff} if prep_diff else {},
                            push_assets=bool(staged_repair_paths),
                            extra_asset_paths=staged_repair_paths or None,
                        )
                if hold_project_lock:
                    comfy.ping()
                runner = ShotRunner(
                    project,
                    manifest,
                    comfy,
                    gates,
                    policy,
                    templates,
                    budget,
                    observer=observer,
                    draft=draft,
                    max_concurrency=effective_concurrency,
                    comfy_provider=effective_provider,
                    router=router,
                    cancel_event=cancel_event,
                    force_end_frame=force_end_frame,
                    overlay_hook=overlay_hook,
                    prompt_event_sink=prompt_event_sink,
                    attempt_cost_estimator=attempt_cost_estimator,
                    qc_llm_cost_estimator=qc_llm_cost_estimator,
                    merge_on_save=not hold_project_lock,
                )
                rolled_back = False
                failed_dump: dict[str, Any] | None = None
                try:
                    runner.run([AssetKind.STILL], [shot_id])
                except BudgetExceeded as exc:
                    result.budget_message = str(exc)
                    if len(target_shot.still.attempts) == attempts_before:
                        failed_dump = target_shot.model_dump(mode="json")
                        manifest.shots[shot_index] = shot_snapshot
                        rolled_back = True
                except BaseException:
                    if len(target_shot.still.attempts) == attempts_before:
                        failed_dump = target_shot.model_dump(mode="json")
                        manifest.shots[shot_index] = shot_snapshot
                        rolled_back = True
                    raise
                finally:
                    if hold_project_lock:
                        _save_after_run(project, manifest)
                    elif rolled_back:
                        baselines = [d for d in (pre_rollback_dump, failed_dump) if d is not None]
                        _restore_shot_after_failed_run(
                            project,
                            result,
                            shot_id,
                            shot_snapshot,
                            rollback_baselines=baselines,
                        )
                    else:
                        _flush_merged_after_run(runner, result, shot_ids=[shot_id])
        finally:
            gates.close()
        return result


def repair_still(
    project_dir: ProjectRef,
    shot_id: str,
    instruction: str = "",
    *,
    prompt_override: str | None = None,
    attempts: int | None = None,
    review_mode: ReviewMode | None = None,
    skip_preflight: bool = False,
    draft: bool = False,
    observer: Observer | None = None,
    comfy_provider: ComfyEndpointProvider | None = None,
    max_concurrency: int | None = None,
    mask: Path | None = None,
    markup: Path | None = None,
    cancel_event: threading.Event | None = None,
    max_gpu_seconds: float | None = None,
    max_wall_seconds: float | None = None,
    force_end_frame: bool = False,
    overlay_hook: Any | None = None,
    prompt_event_sink: PromptEventSink | None = None,
    attempt_cost_estimator: Callable[..., float] | None = None,
    qc_llm_cost_estimator: Callable[[CallTelemetry], float] | None = None,
    hold_project_lock: bool = True,
) -> GenerateResult:
    """Repair a shot's active still frame in place via ``RetryStrategy.REPAIR_STILL``."""
    return regenerate_still(
        project_dir,
        shot_id,
        strategy="repair",
        instruction=instruction,
        prompt_override=prompt_override,
        attempts=attempts,
        review_mode=review_mode,
        skip_preflight=skip_preflight,
        draft=draft,
        observer=observer,
        comfy_provider=comfy_provider,
        max_concurrency=max_concurrency,
        mask=mask,
        markup=markup,
        cancel_event=cancel_event,
        max_gpu_seconds=max_gpu_seconds,
        max_wall_seconds=max_wall_seconds,
        force_end_frame=force_end_frame,
        overlay_hook=overlay_hook,
        prompt_event_sink=prompt_event_sink,
        attempt_cost_estimator=attempt_cost_estimator,
        qc_llm_cost_estimator=qc_llm_cost_estimator,
        hold_project_lock=hold_project_lock,
    )


def generate_draft_grid(
    project_dir: ProjectRef,
    *,
    section: str | None = None,
    shots: list[str] | None = None,
    layout: Literal["auto", "2x2", "3x2"] = "auto",
    mode: Literal["sheet", "stills", "r2v", "both"] = "stills",
    draft: bool = True,
    overwrite: bool = False,
    apply_to_shots: bool = True,
    run_qc: bool = False,
    comfy_provider: ComfyEndpointProvider | None = None,
) -> list[DraftGridResult]:
    """Generate per-section 2x2/3x2 storyboard contact sheets (slice to stills and/or R2V)."""
    if layout not in ("auto", "2x2", "3x2"):
        raise ConfigError(f"Unknown draft_grid layout {layout!r}; use 'auto', '2x2', or '3x2'.")
    if mode not in ("sheet", "stills", "r2v", "both"):
        raise ConfigError(
            f"Unknown draft_grid mode {mode!r}; use 'sheet', 'stills', 'r2v', or 'both'."
        )

    project = open_project(project_dir)
    manifest = project.load_manifest()
    if shots is not None:
        _require_known_shots(manifest, shots)
    max_panels = 4 if layout == "2x2" else 6
    chunks = draft_grid_mod.group_section_shots(
        manifest, section=section, shot_ids=shots, max_panels=max_panels
    )
    available_names = [
        name
        for name in ("t2i", "still", "r2v", "lipsync", "i2v")
        if name in project.config.comfy.workflows
    ]
    templates = load_templates(project, available_names)
    if "t2i" not in templates and "still" not in templates:
        raise ConfigError("A 'still' or 't2i' workflow is required for draft_grid.")
    if mode in ("r2v", "both"):
        draft_grid_mod.select_r2v_template(templates, [s for _, grp in chunks for s in grp])

    qc_cfg = project.config.qc.llm or project.config.llm
    llm_ctx = (
        _close_llm(_build_project_llm(project, qc_cfg))
        if (run_qc and project.config.qc.vision_enabled)
        else nullcontext(None)
    )
    with llm_ctx as llm:
        gates = build_quality_gates(project.config, llm) if run_qc else None
        try:
            with project.run_lock(), _lease(project, comfy_provider) as comfy:
                manifest = project.load_manifest()
                try:
                    return draft_grid_mod.generate_section_sheet(
                        project,
                        manifest,
                        comfy,
                        templates,
                        section=section,
                        shot_ids=shots,
                        layout=layout,
                        mode=mode,
                        draft=draft,
                        overwrite=overwrite,
                        apply_to_shots=apply_to_shots,
                        gates=gates,
                    )
                finally:
                    # Keep sections that finished even when a later section fails.
                    _save_after_run(project, manifest)
        finally:
            if gates is not None:
                gates.close()


def _save_after_run(project: Project, manifest: Manifest) -> None:
    """Persist the manifest after a run without letting a failed save hide the run's error."""
    in_flight = sys.exc_info()[1]  # set when called from a `finally` during a failing run
    review_policy.refresh_reviews(manifest, project.config)
    try:
        project.save_manifest(manifest)
    except Exception:
        if in_flight is None:  # nothing else went wrong, so the save failure is the news
            raise
        log.exception("Could not save the manifest after a failed run")


def _flush_merged_after_run(
    runner: ShotRunner,
    result: GenerateResult,
    *,
    shot_ids: list[str] | None = None,
) -> None:
    """Merge only touched shots after a lock-free run without hiding an in-flight error."""
    in_flight = sys.exc_info()[1]
    try:
        result.manifest = runner.flush_final(refresh_reviews=True, shot_ids=shot_ids)
    except Exception:
        if in_flight is None:
            raise
        log.exception("Could not merge shot updates into manifest after a failed run")


def _restore_shot_after_failed_run(
    project: Project,
    result: GenerateResult,
    shot_id: str,
    shot_snapshot: Shot,
    *,
    rollback_baselines: Sequence[Mapping[str, Any]],
) -> None:
    """Restore only ``shot_id`` via merge when a lock-free regeneration fails before any attempt."""
    if not rollback_baselines:
        raise ValueError("rollback_baselines must contain at least one baseline dump")
    in_flight = sys.exc_info()[1]
    try:
        from mvdirector.project import compute_shot_field_diff

        snapshot_dump = shot_snapshot.model_dump(mode="json")
        restore_update: dict[str, Any] = {}
        for baseline in rollback_baselines:
            part = compute_shot_field_diff(baseline, snapshot_dump)
            for key, val in part.items():
                if (
                    key in ("still", "video")
                    and isinstance(val, dict)
                    and isinstance(restore_update.get(key), dict)
                ):
                    restore_update[key].update(val)
                else:
                    restore_update[key] = val
        shot_updates = {shot_id: restore_update} if restore_update else {}
        result.manifest = project.merge_shot_updates(
            shot_updates,
            refresh_reviews_for=[shot_id],
            push_assets=False,
        )
    except Exception:
        if in_flight is None:
            raise
        log.exception("Could not restore shot %s after a failed run", shot_id)


def upscale(
    project_dir: ProjectRef,
    shots: list[str] | None = None,
    force: bool = False,
    overwrite: bool = False,
    comfy_provider: ComfyEndpointProvider | None = None,
    *,
    width: int | None = None,
    height: int | None = None,
    on_shot_done: Callable[[str, int, int], None] | None = None,
    max_concurrency: int | None = None,
    cancel_event: threading.Event | None = None,
    max_gpu_seconds: float | None = None,
    max_wall_seconds: float | None = None,
    hold_project_lock: bool = True,
) -> list[Path]:
    """Upscale winning/approved draft clips through the optional 'upscale' workflow.

    ``max_concurrency`` (default ``comfy.max_concurrency``) upscales several shots at once; each
    extra worker leases its own endpoint from ``comfy_provider`` when that provider is pooled.
    """
    project = open_project(project_dir)
    if "upscale" not in project.config.comfy.workflows:
        raise MVDError(
            "No 'upscale' workflow configured. Add comfy.workflows.upscale in project.yaml."
        )
    template = load_templates(project, ["upscale"])["upscale"]
    budget = _build_run_budget(
        project, max_gpu_seconds=max_gpu_seconds, max_wall_seconds=max_wall_seconds
    )
    lock_cm = project.run_lock() if hold_project_lock else nullcontext()
    with lock_cm:
        if hold_project_lock:
            manifest = project.load_manifest()
        else:
            with project.acquire_run_lock(wait_seconds=15.0):
                manifest = project.load_manifest()
        if shots is not None:
            _require_known_shots(manifest, shots)
        return upscale_mod.upscale_videos(
            project,
            manifest,
            None,
            template,
            shot_ids=shots,
            force=force,
            overwrite=overwrite,
            width=width,
            height=height,
            on_shot_done=on_shot_done,
            max_concurrency=max_concurrency,
            comfy_provider=comfy_provider,
            cancel_event=cancel_event,
            budget=budget,
            ping_primary=True,
            merge_on_save=not hold_project_lock,
        )


# --- status and review ------------------------------------------------------------------------


def load_status(
    project_dir: ProjectRef, review_mode: ReviewMode | None = None, refresh: bool = True
) -> tuple[Project, Manifest]:
    """Load a project and manifest, refreshing review queues unless `refresh` is false."""
    project = open_project(project_dir, review_mode, pull=False)
    manifest = project.load_manifest()
    if refresh:
        review_policy.refresh_reviews(manifest, project.config)
    return project, manifest


def approve(
    project_dir: ProjectRef,
    shot_ids: list[str] | None = None,
    still: bool = False,
    *,
    chapters: list[str] | None = None,
) -> None:
    """Approve shots (or chapters in mix mode), or accept an exhausted still."""

    def _apply(manifest: Manifest, project: Project) -> None:
        if shot_ids is None and chapters is None:
            raise MVDError("Pass at least one shot id or --chapter to approve.")
        targets = _resolve_target_shots(manifest, shot_ids, chapters) or []
        if still:
            for sid in targets:
                review_policy.accept_still(manifest, sid)
                append_prompt_outcome(
                    project.root,
                    build_human_review_outcome_record(
                        manifest.shot(sid), AssetKind.STILL, decision="approved"
                    ),
                )
        else:
            stills_only = review_policy.uses_stills_only(manifest, project.config)
            review_kind = AssetKind.STILL if stills_only else AssetKind.VIDEO
            for sid in targets:
                review_policy.approve(manifest, sid, stills_only=stills_only)
                append_prompt_outcome(
                    project.root,
                    build_human_review_outcome_record(
                        manifest.shot(sid), review_kind, decision="approved"
                    ),
                )

    _decide(project_dir, _apply)


def reject(
    project_dir: ProjectRef,
    shot_id: str,
    note: str,
    target: AssetKind = AssetKind.VIDEO,
    *,
    remember: bool = False,
    attempts: int | None = None,
) -> None:
    """Reject a shot and send it back for regeneration with the reviewer's note."""

    def _apply(manifest: Manifest, project: Project) -> None:
        # Capture active attempt metadata before reject() resets the asset state.
        record = build_human_review_outcome_record(
            manifest.shot(shot_id), target, decision="rejected", note=note
        )
        review_policy.reject(
            manifest,
            shot_id,
            note,
            target,
            project.config,
            remember=remember,
            attempts=attempts,
        )
        append_prompt_outcome(project.root, record)

    _decide(project_dir, _apply)


def clean(
    project_dir: ProjectRef,
    *,
    delete: bool = False,
    retention_days: int | None = None,
) -> CleanupPlan:
    """Plan, and with ``delete=True`` carry out, the removal of generations no longer needed.

    Deleting takes the run lock, so it cannot overlap a run that is still writing.
    """
    project = open_project(project_dir)
    if not delete:
        return plan_cleanup(project, project.load_manifest(), retention_days=retention_days)
    with project.run_lock():
        manifest = project.load_manifest()
        plan = plan_cleanup(project, manifest, retention_days=retention_days)
        if plan.files:
            apply_cleanup(project, manifest, plan)
            project.save_manifest(manifest)
    return plan


def _decide(project_dir: ProjectRef, action: Callable[[Manifest, Project], object]) -> None:
    project = open_project(project_dir, pull=False)
    try:
        with project.edit_manifest_metadata() as manifest:
            action(manifest, project)
    except (KeyError, ValueError) as exc:
        raise MVDError(str(exc)) from exc


def _safe_title(title: str) -> str:
    chars: list[str] = []
    for ch in unicodedata.normalize("NFC", title):
        if ch.isalnum() or (
            chars and chars[-1] != "_" and unicodedata.category(ch).startswith("M")
        ):
            chars.append(ch)
        else:
            chars.append("_")
    return "".join(chars).strip("_")[:120].strip("_") or "video"


# The muxer always writes an MP4/QuickTime container, so only those names are accepted.
_ASSEMBLE_OUTPUT_SUFFIXES = frozenset({".mp4", ".m4v", ".mov"})


def _enclosing_project_root(path: Path) -> Path | None:
    """The nearest ancestor of ``path`` holding a ``project.yaml``, if any."""
    for parent in path.parents:
        if path_is_file(parent / CONFIG_FILENAME):
            return parent
    return None


def _validate_assemble_output(project: Project, target: Path) -> Path:
    """Reject an output that would clobber project state, inputs, or generated clips.

    The final mux is renamed over ``target`` and its temp file is created in ``target.parent``,
    so an unchecked ``-o manifest.json`` / ``inputs/mix.wav`` replaced that file with MP4 bytes,
    and an existing directory only failed (as an unhandled IsADirectoryError) after the whole
    render had run. Inside any mvdirector project only files under its ``output/`` folder may be
    overwritten; anywhere else a new or existing ``.mp4``/``.m4v``/``.mov`` file is fine.
    """
    try:
        resolved = target.expanduser().resolve()
    except (OSError, RuntimeError) as exc:
        raise ConfigError(f"Invalid output path '{target}': {exc}") from exc
    if resolved.suffix.lower() not in _ASSEMBLE_OUTPUT_SUFFIXES:
        allowed = ", ".join(sorted(_ASSEMBLE_OUTPUT_SUFFIXES))
        raise ConfigError(f"Output '{target}' must be a video file ending in one of: {allowed}.")
    try:
        is_dir = resolved.is_dir()
        exists = resolved.exists()
    except OSError as exc:
        raise ConfigError(f"Invalid output path '{target}': {exc}") from exc
    if is_dir:
        raise ConfigError(f"Output '{target}' is a directory; pass a file name such as video.mp4.")
    if exists:
        owner = (
            project.root
            if resolved.is_relative_to(project.root)
            else _enclosing_project_root(resolved)
        )
        if owner is not None and not resolved.is_relative_to(owner / "output"):
            raise ConfigError(
                f"Refusing to overwrite existing project file '{resolved}'. Write the final cut "
                f"into {owner / 'output'} or choose a new file name."
            )
    return resolved


def assemble(
    project_dir: ProjectRef,
    output: Path | None = None,
    force: bool = False,
    review_mode: ReviewMode | None = None,
    *,
    draft: bool = False,
    width: int | None = None,
    height: int | None = None,
    chapters: list[str] | None = None,
    rebuild_cache: bool = False,
    reclaim_disk: Callable[[int], Any] | None = None,
    prune_segments_after_mux: bool = False,
) -> Path:
    """Join the approved clips (or cached mix chapters) and lay the original mix over them."""
    project = open_project(project_dir, review_mode)
    manifest = project.load_manifest()
    safe_title = _safe_title(manifest.title)
    suffix = "_draft" if (force or draft) else ""
    target = _validate_assemble_output(
        project, output or project.output_dir / f"{safe_title}{suffix}.mp4"
    )
    if manifest.mode is ProjectMode.MIX:
        if project.config.video.emit_timeline:
            log.info(
                "video.emit_timeline is ignored in mix mode (declarative timeline export currently "
                "applies to standard-mode projects)."
            )
        result = mix_assemble.assemble_mix(
            project,
            manifest,
            target,
            force=force,
            draft=draft,
            width=width,
            height=height,
            chapters=chapters,
            rebuild_cache=rebuild_cache,
            reclaim_disk=reclaim_disk,
            prune_segments_after_mux=prune_segments_after_mux,
        )
    else:
        if chapters is not None or rebuild_cache:
            raise MVDError("--chapter and --rebuild-cache are only supported on mix-mode projects.")
        result = assemble_mod.assemble(
            project, manifest, target, force=force, draft=draft, width=width, height=height
        )
    project.storage.push()  # the final cut is not referenced by the manifest
    return result


def export_timeline(
    project_dir: ProjectRef,
    output: Path | None = None,
    *,
    force: bool = False,
    draft: bool = False,
    width: int | None = None,
    height: int | None = None,
    review_mode: ReviewMode | None = None,
) -> Path:
    """Export a versioned, framework-independent ``timeline.json`` matching ``mvd assemble``."""
    project = open_project(project_dir, review_mode, pull=False)
    manifest = project.load_manifest()
    analysis: Analysis | None = None
    with suppress(MVDError):
        analysis = project.load_analysis()
    safe_title = _safe_title(manifest.title)
    suffix = "_draft" if (force or draft) else ""
    target = output or project.output_dir / f"{safe_title}{suffix}.timeline.json"
    timeline = build_timeline(
        project,
        manifest,
        analysis,
        force=force,
        draft=draft,
        width=width,
        height=height,
    )
    return write_timeline(timeline, target, project_root=project.root)


def export_captions(
    project_dir: ProjectRef,
    output: Path | None = None,
    *,
    formats: Sequence[CaptionFormat] = ("srt", "vtt", "chapters"),
    intro_offset_seconds: float = 0.0,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
    max_lines: int = DEFAULT_MAX_LINES,
    min_chapter_seconds: float = DEFAULT_MIN_CHAPTER_SECONDS,
    draft: bool = False,
    review_mode: ReviewMode | None = None,
) -> CaptionExportResult:
    """Export optional non-burned ``.srt``/``.vtt`` captions and YouTube ``.chapters.txt``."""
    requested = {str(fmt).strip().lower() for fmt in formats}
    invalid = sorted(requested - VALID_CAPTION_FORMATS)
    if invalid:
        allowed = ", ".join(sorted(VALID_CAPTION_FORMATS))
        raise ConfigError(
            f"Unsupported caption export format(s): {', '.join(invalid)}. Expected: {allowed}."
        )
    if not requested:
        raise ConfigError("At least one format ('srt', 'vtt', 'chapters') must be requested.")

    project = open_project(project_dir, review_mode, pull=False)
    manifest: Manifest | None = None
    with suppress(MVDError):
        manifest = project.load_manifest()
    analysis: Analysis | None = None
    with suppress(MVDError):
        analysis = project.load_analysis()
    if analysis is None and manifest is None:
        raise MVDError("No analysis.json or manifest.json found; run analyze or plan first.")

    title_base = manifest.title if manifest is not None else project.config.title
    safe_title = _safe_title(title_base)
    suffix = "_draft" if draft else ""
    if output is not None:
        target_base = output if output.is_absolute() else (project.root / output)
    else:
        target_base = project.output_dir / f"{safe_title}{suffix}.mp4"

    return write_caption_sidecars(
        target_base,
        analysis,
        manifest=manifest,
        project_root=project.root,
        intro_offset_seconds=intro_offset_seconds,
        emit_srt="srt" in requested,
        emit_vtt="vtt" in requested,
        emit_chapters="chapters" in requested,
        max_chars_per_line=max_chars_per_line,
        max_lines=max_lines,
        min_chapter_seconds=min_chapter_seconds,
        user_lyrics=read_project_user_lyrics(project),
    )


def post_assemble(
    project_dir: ProjectRef,
    *,
    input_video: Path | None = None,
    output: Path | None = None,
    timeline_path: Path | None = None,
    rebuild_timeline: bool = False,
    hooks: Sequence[str] | None = None,
    hook_callables: Sequence[tuple[str, PostAssembleHook | PostAssembleCallable]] = (),
    options: Mapping[str, Any] | None = None,
    force: bool = False,
    draft: bool = False,
    review_mode: ReviewMode | None = None,
) -> PostAssembleResult:
    """Run registered ``mvdirector.post_assemble`` hooks using the exported ``timeline.json``."""
    from pydantic import ValidationError

    from mvdirector.post import _ensure_inside_root

    project = open_project(project_dir, review_mode, pull=False)
    manifest = project.load_manifest()
    analysis: Analysis | None = None
    with suppress(MVDError):
        analysis = project.load_analysis()
    safe_title = _safe_title(manifest.title)
    suffix = "_draft" if (force or draft) else ""
    in_video = input_video or (project.output_dir / f"{safe_title}{suffix}.mp4")
    out_video = output or (project.output_dir / f"{safe_title}{suffix}_post.mp4")

    # Validate input_video confinement & existence before creating or touching timeline sidecars.
    in_resolved = _ensure_inside_root(project.root, in_video, "input_video")
    if not path_is_file(in_resolved):
        raise MVDError(f"Post-assembly input video not found: {in_resolved}")

    def _load_existing_timeline(candidate: Path, label: str) -> tuple[Timeline, Path]:
        tl_resolved = _ensure_inside_root(project.root, candidate, label)
        if not path_is_file(tl_resolved):
            raise ConfigError(f"{label} not found: {tl_resolved}")
        try:
            raw_json = tl_resolved.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ConfigError(f"Could not read {label} {tl_resolved}: {exc}") from exc
        try:
            return Timeline.model_validate_json(raw_json), tl_resolved
        except ValidationError as exc:
            raise ConfigError(f"Invalid timeline JSON in {tl_resolved}:\n{exc}") from exc

    if timeline_path is not None:
        timeline, tl_path = _load_existing_timeline(timeline_path, "timeline_path")
        if timeline_is_stale_for(timeline, in_resolved):
            log.warning(
                "Timeline %s was written for a different render than %s; hooks may misalign.",
                tl_path,
                in_resolved,
            )
    else:
        tl_target = timeline_sidecar_path(in_resolved)
        reuse: tuple[Timeline, Path] | None = None
        if not rebuild_timeline and path_is_file(tl_target):
            reuse = _load_existing_timeline(tl_target, "timeline sidecar")
            if timeline_is_stale_for(reuse[0], in_resolved):
                log.info("Timeline sidecar %s is stale for %s; rebuilding.", tl_target, in_resolved)
                reuse = None
        if reuse is not None:
            timeline, tl_path = reuse
        else:
            timeline = build_timeline(project, manifest, analysis, force=force, draft=draft)
            timeline = timeline.model_copy(update={"source_video": video_fingerprint(in_resolved)})
            tl_path = write_timeline(timeline, tl_target, project_root=project.root)

    active_hook_names = (
        list(hooks) if hooks is not None else list(project.config.plugins.post_assemble)
    )
    return run_post_assemble_hooks(
        project_root=project.root,
        timeline=timeline,
        timeline_path=tl_path,
        input_video=in_resolved,
        output_video=out_video,
        manifest=manifest,
        analysis=analysis,
        hook_names=active_hook_names,
        hooks=hook_callables,
        options=options,
    )


# --- reports ----------------------------------------------------------------------------------


def audio_qc(project_dir: ProjectRef, audio_path: Path | None = None) -> BroadcastAudioReport:
    """Measure broadcast loudness (LUFS), 4x True Peak, and splice clicks on the project mix."""
    project = open_project(project_dir, pull=False)
    target = (
        audio_path
        if audio_path is not None
        else project.input_path(project.config.inputs.mix, "mix")
    )
    boundary_times: list[float] | None = []
    drum_onsets: list[float] = []
    with suppress(MVDError):
        # Single-song tracks have no splice joins; check chapter boundaries only when present.
        analysis = project.load_analysis()
        drum_onsets = list(analysis.beats)
        if analysis.chapters:
            boundary_times = [ch.start for ch in analysis.chapters if ch.start > 0.0]
    return analyze_broadcast_audio(
        target,
        boundary_times=boundary_times,
        drum_onset_times=drum_onsets,
    )


def lint_assets(
    project_dir: ProjectRef,
    *,
    min_shots: int = 3,
    min_sections: int = 2,
    undeclared_min_shots: int = 3,
    undeclared_min_sections: int = 3,
) -> list[CoverageFinding]:
    """Detect recurring objects, places, or performers in shot prompts lacking a locked asset."""
    manifest = open_project(project_dir, pull=False).load_manifest()
    return lint_reference_coverage(
        manifest,
        min_shots=min_shots,
        min_sections=min_sections,
        undeclared_min_shots=undeclared_min_shots,
        undeclared_min_sections=undeclared_min_sections,
    )


def attempt_stats(source: ProjectRef | Manifest) -> AttemptStatsSummary:
    """Compute retry, attempt-multiplier, and human-rejection statistics for a project."""
    manifest = (
        source if isinstance(source, Manifest) else open_project(source, pull=False).load_manifest()
    )
    return report_mod.attempt_stats(manifest)


def qc_report(project_dir: ProjectRef, markdown: bool = False, *, by_profile: bool = False) -> str:
    """Count, per check, how many attempts passed, failed or were skipped, and why."""
    manifest = open_project(project_dir, pull=False).load_manifest()
    by_profile_tallies = report_mod.summarize_by_profile(manifest) if by_profile else None
    summary_text = report_mod.render(
        report_mod.summarize(manifest), markdown=markdown, by_profile=by_profile_tallies
    ).rstrip()
    stats_text = report_mod.render_attempt_stats(
        report_mod.attempt_stats(manifest), markdown=markdown
    )
    return f"{summary_text}\n\n{stats_text}"


def calibrate(
    project_dir: ProjectRef, labels: Path | None = None, *, by_profile: bool = False
) -> str:
    """Suggest QC thresholds from attempts labeled good or bad."""
    manifest = open_project(project_dir, pull=False).load_manifest()
    found = (
        calibrate_mod.load_labels(labels) if labels else calibrate_mod.labels_from_reviews(manifest)
    )
    if not found:
        raise MVDError(
            "No labels. Approve or reject shots in the review UI, or pass --labels with a "
            "CSV of shot,kind,attempt,label rows."
        )
    if by_profile:
        return calibrate_mod.render_by_profile(
            calibrate_mod.suggest_by_profile(manifest, found), len(found)
        )
    samples = calibrate_mod.collect_samples(manifest, found)
    return calibrate_mod.render(calibrate_mod.suggest(samples), len(found))


def export_schemas(directory: Path) -> list[Path]:
    """Write JSON Schemas for manifest.json, analysis.json, and timeline.json."""
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, model in (("manifest", Manifest), ("analysis", Analysis), ("timeline", Timeline)):
        path = directory / f"{name}.schema.json"
        path.write_text(json.dumps(model.model_json_schema(), indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


def status_counts(manifest: Manifest) -> dict[str, Counter[str]]:
    """Per-check passed/failed/skipped counts across every attempt."""
    check_counts: dict[str, Counter[str]] = {}
    for shot in manifest.shots:
        for state in (shot.still, shot.video):
            for attempt in state.attempts:
                if attempt.qc is None:
                    continue
                for check in attempt.qc.checks:
                    check_counts.setdefault(check.name, Counter())[check.status.value] += 1
    return check_counts


def list_bundled_profiles(
    policy: PolicyConfig | None = None,
    *,
    profile_filter: ProfileFilterHook | None = None,
    modality: Literal["image", "video"] | None = None,
    directory: Path | None = None,
) -> list[BundledProfileInfo]:
    """List workflow profiles with policy status (VRAM, allow/block lists, and external filter).

    Uses the packaged starter bindings, or every regular, non-symlinked ``*.bindings.json``
    in ``directory``, skipping invalid or oversized files with a warning.
    """
    return _list_bundled_profiles(
        policy, profile_filter=profile_filter, modality=modality, directory=directory
    )


def merge_or_delete_shot(
    project_dir: ProjectRef,
    shot_id: str,
    *,
    merge_into: MergeDirection | None = None,
    min_shot_seconds: float | None = None,
    max_shot_seconds: float | None = None,
) -> tuple[Manifest, ShotMergeResult]:
    """Delete ``shot_id`` from a project's manifest and fold its duration into a neighbor.

    Acquires the project run lock, validates bounds and invariants, invalidates only the
    affected neighbor's video clip (preserving its still and every untouched shot), cleans up
    dangling manifest references, and saves the validated manifest atomically.
    """
    project = open_project(project_dir, pull=False)
    resolved_min = DEFAULT_MIN_MERGED_SHOT_SECONDS if min_shot_seconds is None else min_shot_seconds
    resolved_max = resolve_max_merged_shot_seconds(
        project.config, max_shot_seconds=max_shot_seconds
    )

    def _video_budget_for_start(start_s: float) -> int:
        return project.config.attempt_budget(start_s, kind=AssetKind.VIDEO)

    video_cfg = project.config.video
    with project.run_lock():
        manifest = project.load_manifest()
        updated, result = merge_or_delete_shot_in_manifest(
            manifest,
            shot_id,
            merge_into=merge_into,
            min_shot_seconds=resolved_min,
            max_shot_seconds=resolved_max,
            video_attempt_budget=_video_budget_for_start,
            handle_seconds=video_cfg.handle_seconds,
            frame_multiple=video_cfg.frame_multiple,
            frame_offset=video_cfg.frame_offset,
        )
        project.state.save_manifest(updated)
    return updated, result
