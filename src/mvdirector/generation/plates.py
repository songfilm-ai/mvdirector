# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Set plates: one approved image of each empty location, used as a second reference for stills.

A text description of a set is read fresh every time, so the same room comes out differently in
each shot. A plate is generated once, approved by a person, and then supplied to the still
workflow as an image, so the layout, lighting and color grade stay fixed.
"""

from __future__ import annotations

import contextvars
import hashlib
import logging
import re
import threading
import unicodedata
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from PIL import Image

from mvdirector.comfy.client import ComfyClient, linked_cancel_event
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import validate_max_concurrency
from mvdirector.errors import BudgetExceeded, ComfyCancelledError, ConfigError, MVDError
from mvdirector.generation.candidates import (
    atomic_save_png,
    load_rgb_candidate,
    render_candidate_batch,
)
from mvdirector.generation.reference import split_sheet
from mvdirector.models import (
    PLATE_ANGLE_NAMES,
    Framing,
    Manifest,
    PlatePanelSource,
    SetDesign,
    Shot,
    ShotType,
    ascii_fold,
    validate_relative_asset_path,
)
from mvdirector.planning import prompts
from mvdirector.project import Project

if TYPE_CHECKING:
    from mvdirector.generation.runner import RunBudget

log = logging.getLogger(__name__)

_T = TypeVar("_T")
_R = TypeVar("_R")


def _run_parallel_scene_wave(
    items: list[_T],
    worker_fn: Callable[[_T, int, threading.Event | None], _R],
    *,
    max_concurrency: int,
    cancel_event: threading.Event | None,
    cancel_message: str,
    thread_prefix: str = "mvd-plates",
) -> list[_R]:
    """Execute independent per-set tasks in parallel bounded by ``max_concurrency``."""
    if not items:
        return []
    effective_concurrency = validate_max_concurrency(max_concurrency)
    if cancel_event is not None and cancel_event.is_set():
        raise ComfyCancelledError(cancel_message)

    if effective_concurrency <= 1 or len(items) <= 1:
        seq_out: list[_R] = []
        for item in items:
            if cancel_event is not None and cancel_event.is_set():
                raise ComfyCancelledError(cancel_message)
            seq_out.append(worker_fn(item, effective_concurrency, cancel_event))
        return seq_out

    outer_workers = min(effective_concurrency, len(items))
    inner_concurrency = max(1, effective_concurrency // outer_workers)
    abort_event = threading.Event()
    first_error: BaseException | None = None
    error_lock = threading.Lock()

    def _record_err(exc: BaseException) -> None:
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
                    and cancel_event is not None
                    and cancel_event.is_set()
                    and not isinstance(first_error, ComfyCancelledError)
                )
            ):
                first_error = exc
        abort_event.set()

    with linked_cancel_event(abort_event, cancel_event) as effective_cancel:

        def _run_one(pos: int, item: _T) -> tuple[int, _R] | None:
            if cancel_event is not None and cancel_event.is_set():
                err = ComfyCancelledError(cancel_message)
                _record_err(err)
                raise err
            if abort_event.is_set():
                return None
            try:
                res = worker_fn(item, inner_concurrency, effective_cancel)
            except BaseException as exc:
                _record_err(exc)
                raise
            return pos, res

        caller_ctx = contextvars.copy_context()
        ordered: list[_R | None] = [None] * len(items)
        with ThreadPoolExecutor(
            max_workers=outer_workers, thread_name_prefix=thread_prefix
        ) as pool:
            futures = [
                pool.submit(caller_ctx.copy().run, _run_one, pos, item)
                for pos, item in enumerate(items)
            ]
            try:
                for fut in as_completed(futures):
                    if abort_event.is_set():
                        for pending in futures:
                            pending.cancel()
                    if not fut.cancelled():
                        res = fut.result()
                        if res is not None:
                            pos, val = res
                            ordered[pos] = val
            except BaseException as exc:
                _record_err(exc)
                for pending in futures:
                    pending.cancel()

    if first_error is not None:
        raise first_error
    if cancel_event is not None and cancel_event.is_set():
        raise ComfyCancelledError(cancel_message)
    return [val for val in ordered if val is not None]


_TURNAROUND_ASPECT_RANGE = (0.45, 2.5)
_REVERSE_ANGLE_RE = re.compile(
    r"\b(?:reverse(?:\s+(?:angle|shot|view))?|from\s+behind|"
    r"over[\s-]+(?:the[\s-]+)?(?:[a-z]+'s\s+)?shoulder|looking\s+back|"
    r"opposite\s+(?:side|wall|direction)|behind\s+(?:the\s+)?(?:singer|performer|subject))\b",
    re.IGNORECASE,
)
_SIDE_ANGLE_RE = re.compile(
    r"\b(?:side\s+(?:angle|view|profile)|profile\s+(?:shot|view|angle)|"
    r"lateral|90[\s-]*degree|from\s+the\s+side)\b",
    re.IGNORECASE,
)
_DETAIL_ANGLE_RE = re.compile(
    r"\b(?:detail(?:\s+shot)?|macro|insert\s+shot|architectural\s+detail|"
    r"close[\s-]*up\s+(?:of|on)\s+(?:the\s+)?(?:wall|door|window|floor|texture|surface|"
    r"fixture|table|object))\b",
    re.IGNORECASE,
)
_WIDE_ANGLE_RE = re.compile(
    r"\b(?:wide\s+(?:shot|angle|establishing)|establishing\s+shot|full\s+room)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PlateTurnaroundResult:
    set_name: str
    candidates: list[Path]
    sheet: str | None = None
    panels: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DualPlateResult:
    set_name: str
    wide_candidates: list[Path]
    spot_candidates: list[Path]
    plate: str | None = None
    spot_path: str | None = None


@dataclass(frozen=True)
class PlateEditResult:
    set_name: str
    candidates: list[Path]
    angle: str | None = None
    plate: str | None = None
    panels: dict[str, str] = field(default_factory=dict)


def plate_slug(name: str) -> str:
    """A collision-safe ASCII filename stem (<= 64 chars) for a set name across any script."""
    cleaned = unicodedata.normalize("NFKC", name).strip()
    stem = re.sub(r"[^a-z0-9]+", "_", ascii_fold(cleaned).lower()).strip("_") or "set"
    if all(ord(ch) < 128 for ch in cleaned) and len(stem) <= 64:
        return stem
    digest = hashlib.sha256(cleaned.casefold().encode("utf-8")).hexdigest()[:6]
    return f"{stem[:57].rstrip('_') or 'set'}_{digest}"


def find_set(manifest: Manifest, name: str) -> SetDesign:
    scene = manifest.visual_bible.find_set(name)
    if scene is None:
        names = ", ".join(s.name for s in manifest.visual_bible.settings) or "(none)"
        raise ConfigError(f"No set named '{name}'. Sets in the bible: {names}")
    return scene


def resolve_ref_workflow(
    templates: dict[str, WorkflowTemplate], label: str
) -> tuple[WorkflowTemplate, str]:
    edit_template = templates.get("still")
    if edit_template is None:
        raise ConfigError(f"A 'still' workflow is required to {label}.")
    ref_param = (
        "reference_image"
        if edit_template.accepts("reference_image")
        else ("set_image" if edit_template.accepts("set_image") else None)
    )
    if ref_param is None:
        raise ConfigError(
            f"Workflow '{edit_template.name}' must bind 'reference_image' or 'set_image' "
            f"to {label}."
        )
    return edit_template, ref_param


def _select_base_plate_template(templates: dict[str, WorkflowTemplate]) -> WorkflowTemplate:
    """Prefer dedicated ``plates_image`` workflow when configured, else ``t2i`` or ``still``."""
    chosen = templates.get("plates_image") or templates.get("t2i") or templates.get("still")
    if chosen is None:
        raise ConfigError("A 'plates_image' or 't2i' workflow is required to generate set plates.")
    return chosen


def generate_candidates(
    project: Project,
    manifest: Manifest,
    comfy: ComfyClient,
    template: WorkflowTemplate | dict[str, WorkflowTemplate],
    set_name: str | None,
    count: int,
    *,
    style_ref: Path | None = None,
    embed_set: str | None = None,
    from_set: str | None = None,
    cancel_event: threading.Event | None = None,
    budget: RunBudget | None = None,
) -> dict[str, list[Path]]:
    """Render ``count`` candidate plates for one set, or for every set, keyed by set name.

    Pass ``style_ref`` to seed the visual style from an existing image, ``embed_set`` (with
    ``set_name``) to compose another set's locked plate inside a screen/diorama in the new set,
    or ``from_set`` (or ``scene.parent_set``) to edit that parent set's locked plate.
    """
    bible, video = manifest.visual_bible, project.config.video
    if not bible.settings:
        raise ConfigError("The visual bible has no sets. Run `mvd plan` with the LLM enabled.")
    if sum(opt is not None for opt in (style_ref, embed_set, from_set)) > 1:
        raise ConfigError("Pass either --style-ref, --embed-set, or --from-set, not multiple.")
    normalized_set_name = set_name.strip() if isinstance(set_name, str) else ""
    if embed_set is not None:
        if not embed_set.strip():
            raise ConfigError("Provide a non-empty set name for --embed-set.")
        if not normalized_set_name:
            raise ConfigError("Pass --set when using --embed-set so only the target set uses it.")
    if from_set is not None:
        if not from_set.strip():
            raise ConfigError("Provide a non-empty set name for --from-set.")
        if not normalized_set_name:
            raise ConfigError("Pass --set when using --from-set so only the target set is edited.")
    templates = template if isinstance(template, dict) else {"t2i": template, "still": template}
    t2i = _select_base_plate_template(templates)
    if normalized_set_name:
        scenes = [find_set(manifest, normalized_set_name)]
    else:
        # Process base sets before derived sets so multi-set runs generate all ready base plates
        # cleanly even when derived sets still wait on a locked parent plate.
        scenes = sorted(bible.settings, key=lambda s: bool(s.parent_set))
    base_negative = prompts.merge_negative_prompt(bible.negative_prompt, bible.exclusions)
    negative = f"{base_negative}, {prompts.PLATE_NEGATIVE}".strip(", ")

    effective_concurrency = validate_max_concurrency(project.config.comfy.max_concurrency)
    uploaded_style_ref: str | None = None
    style_template: WorkflowTemplate | None = None
    style_param: str | None = None
    if style_ref is not None:
        load_rgb_candidate(style_ref, "Style reference")
        style_template, style_param = resolve_ref_workflow(templates, "use --style-ref")
        uploaded_style_ref = comfy.upload(style_ref)

    def _prepare_scene_task(
        scene_index: int, scene: SetDesign
    ) -> tuple[int, SetDesign, WorkflowTemplate, dict[str, Any]] | None:
        if embed_set is not None:
            embedded = find_set(manifest, embed_set)
            if embedded is scene:
                raise ConfigError(f"Set '{scene.name}' cannot embed itself.")
            if not embedded.plate:
                raise ConfigError(
                    f"Lock a plate for '{embedded.name}' before embedding it in '{scene.name}': "
                    f'`mvd plates lock <image> --set "{embedded.name}"`.'
                )
            embedded_path = project.path(embedded.plate)
            if not embedded_path.is_file():
                raise ConfigError(f"Plate file for '{embedded.name}' is missing: {embedded.plate}")
            chosen_template, ref_param = resolve_ref_workflow(
                templates, f"embed '{embedded.name}' into '{scene.name}'"
            )
            base_params = {
                "positive_prompt": prompts.plate_embed_prompt(manifest, scene.name, embedded.name),
                "negative_prompt": negative,
                "width": video.width,
                "height": video.height,
                ref_param: comfy.upload(embedded_path),
            }
            return scene_index, scene, chosen_template, base_params
        if style_template is not None and style_param is not None and uploaded_style_ref:
            chosen_template = style_template
            base_params = {
                "positive_prompt": prompts.plate_style_prompt(manifest, scene.name),
                "negative_prompt": negative,
                "width": video.width,
                "height": video.height,
                style_param: uploaded_style_ref,
            }
            return scene_index, scene, chosen_template, base_params
        if source_name := (from_set or scene.parent_set):
            parent = find_set(manifest, source_name)
            if parent is scene:
                raise ConfigError(f"Set '{scene.name}' cannot derive from itself.")
            if not parent.plate:
                if not normalized_set_name and from_set is None:
                    deferred_derived.append((scene.name, parent.name))
                    return None
                raise ConfigError(
                    f"Lock a plate for '{parent.name}' before deriving '{scene.name}': "
                    f'`mvd plates lock <image> --set "{parent.name}"`.'
                )
            parent_plate_path = project.path(parent.plate)
            if not parent_plate_path.is_file():
                raise ConfigError(f"Plate file for '{parent.name}' is missing: {parent.plate}")
            chosen_template, ref_param = resolve_ref_workflow(
                templates, f"derive plate '{scene.name}' from '{parent.name}'"
            )
            base_params = {
                "positive_prompt": prompts.plate_edit_prompt(manifest, scene.name, parent.name),
                "negative_prompt": negative,
                "width": video.width,
                "height": video.height,
                ref_param: comfy.upload(parent_plate_path),
            }
            return scene_index, scene, chosen_template, base_params
        return (
            scene_index,
            scene,
            t2i,
            {
                "positive_prompt": prompts.plate_prompt(manifest, scene.name),
                "negative_prompt": negative,
                "width": video.width,
                "height": video.height,
            },
        )

    def _run_task(
        task: tuple[int, SetDesign, WorkflowTemplate, dict[str, Any]],
        task_concurrency: int,
        task_cancel: threading.Event | None,
    ) -> tuple[int, list[Path]]:
        scene_index, scene, chosen_template, base_params = task
        preserve_layout = bool(from_set or scene.parent_set) and embed_set is None
        variant_params = (
            [
                {"positive_prompt": prompt}
                for prompt in prompts.plate_candidate_prompts(
                    str(base_params["positive_prompt"]),
                    count,
                    preserve_layout=preserve_layout,
                )
            ]
            if count > 1
            else None
        )
        paths = render_candidate_batch(
            comfy=comfy,
            template=chosen_template,
            base_params=base_params,
            base_seed=project.config.seed + 1000 + scene_index * 100,
            count=count,
            folder=project.plates_dir,
            prefix=plate_slug(scene.name),
            label=f"Plate for '{scene.name}'",
            variant_params=variant_params,
            max_concurrency=task_concurrency,
            cancel_event=task_cancel,
            budget=budget,
        )
        return scene_index, paths

    results_by_index: dict[int, list[Path]] = {}
    deferred_derived: list[tuple[str, str]] = []
    if style_template is not None or normalized_set_name:
        wave_tasks: list[tuple[int, SetDesign, WorkflowTemplate, dict[str, Any]]] = []
        for scene_index, scene in enumerate(scenes):
            if cancel_event is not None and cancel_event.is_set():
                raise ComfyCancelledError("Plate generation cancelled.")
            prepared = _prepare_scene_task(scene_index, scene)
            if prepared is not None:
                wave_tasks.append(prepared)
        for idx, paths in _run_parallel_scene_wave(
            wave_tasks,
            _run_task,
            max_concurrency=effective_concurrency,
            cancel_event=cancel_event,
            cancel_message="Plate generation cancelled.",
        ):
            results_by_index[idx] = paths
    else:
        base_tasks: list[tuple[int, SetDesign, WorkflowTemplate, dict[str, Any]]] = []
        derived_indices: list[tuple[int, SetDesign]] = []
        for scene_index, scene in enumerate(scenes):
            if cancel_event is not None and cancel_event.is_set():
                raise ComfyCancelledError("Plate generation cancelled.")
            if scene.parent_set:
                derived_indices.append((scene_index, scene))
            else:
                prepared = _prepare_scene_task(scene_index, scene)
                if prepared is not None:
                    base_tasks.append(prepared)

        for idx, paths in _run_parallel_scene_wave(
            base_tasks,
            _run_task,
            max_concurrency=effective_concurrency,
            cancel_event=cancel_event,
            cancel_message="Plate generation cancelled.",
        ):
            results_by_index[idx] = paths

        derived_tasks: list[tuple[int, SetDesign, WorkflowTemplate, dict[str, Any]]] = []
        for scene_index, scene in derived_indices:
            if cancel_event is not None and cancel_event.is_set():
                raise ComfyCancelledError("Plate generation cancelled.")
            prepared = _prepare_scene_task(scene_index, scene)
            if prepared is not None:
                derived_tasks.append(prepared)

        for idx, paths in _run_parallel_scene_wave(
            derived_tasks,
            _run_task,
            max_concurrency=effective_concurrency,
            cancel_event=cancel_event,
            cancel_message="Plate generation cancelled.",
        ):
            results_by_index[idx] = paths

    results = {
        scene.name: results_by_index[idx]
        for idx, scene in enumerate(scenes)
        if idx in results_by_index
    }
    if not results and deferred_derived:
        child_name, parent_name = deferred_derived[0]
        raise ConfigError(
            f"Lock a plate for '{parent_name}' before deriving '{child_name}': "
            f'`mvd plates lock <image> --set "{parent_name}"`.'
        )
    return results


def normalize_plate_angle(angle: str) -> str:
    """Validate and normalize a set plate angle name against ``PLATE_ANGLE_NAMES``."""
    if not isinstance(angle, str):
        allowed = ", ".join(PLATE_ANGLE_NAMES)
        raise ConfigError(f"Unknown plate angle {angle!r}; expected one of: {allowed}.")
    norm = angle.strip().lower()
    if norm not in PLATE_ANGLE_NAMES:
        allowed = ", ".join(PLATE_ANGLE_NAMES)
        raise ConfigError(f"Unknown plate angle {angle!r}; expected one of: {allowed}.")
    return norm


def _safe_project_file(project: Project, rel_path: str | None) -> Path | None:
    """Return a regular, non-symlink file path contained within ``project.root``, or None."""
    if not rel_path or not isinstance(rel_path, str) or not rel_path.strip():
        return None
    raw = Path(rel_path.strip())
    if raw.is_absolute() or ".." in raw.parts:
        return None
    # Inspect the unresolved path and every ancestor beneath project.root before resolving,
    # since project.path() resolves symlinks internally and would hide in-project symlinks.
    root = project.root
    try:
        cur = root / raw
        while cur != root and cur != cur.parent:
            if cur.is_symlink():
                return None
            cur = cur.parent
        resolved = project.path(raw)
        return resolved if resolved.is_file() else None
    except (MVDError, OSError, ValueError):
        return None


def compose_plate_turnaround_sheet(
    panel_images: Mapping[str, Image.Image],
    *,
    max_cell_side: int = 1024,
) -> Image.Image:
    """Compose a 2x2 plate turnaround sheet in canonical ``PLATE_ANGLE_NAMES`` grid order.

    Quadrant order matches ``split_sheet(..., 'grid', panel_names=PLATE_ANGLE_NAMES)``:
    top-left ``wide``, top-right ``reverse``, bottom-left ``side``, bottom-right ``detail``.
    """
    valid: dict[str, Image.Image] = {}
    for angle in PLATE_ANGLE_NAMES:
        img = panel_images.get(angle)
        if img is not None:
            valid[angle] = img.convert("RGB")
    if not valid:
        raise ConfigError("At least one plate panel image is required to compose a 2x2 sheet.")

    anchor = valid.get("wide") or next(iter(valid.values()))
    max_w = max(im.width for im in valid.values())
    max_h = max(im.height for im in valid.values())
    # Preserve the anchor panel's aspect ratio for uniform quadrants without distortion.
    anchor_ratio = max(0.45, min(2.5, anchor.width / max(1, anchor.height)))
    if max_w / max(1, max_h) >= anchor_ratio:
        cell_w = min(max_w, max_cell_side)
        cell_h = max(64, int(round(cell_w / anchor_ratio)))
    else:
        cell_h = min(max_h, max_cell_side)
        cell_w = max(64, int(round(cell_h * anchor_ratio)))
    if max(cell_w, cell_h) > max_cell_side:
        scale = max_cell_side / max(cell_w, cell_h)
        cell_w = max(64, int(round(cell_w * scale)))
        cell_h = max(64, int(round(cell_h * scale)))
    cell_w = max(64, cell_w - (cell_w % 2))
    cell_h = max(64, cell_h - (cell_h % 2))

    sheet = Image.new("RGB", (cell_w * 2, cell_h * 2), (18, 17, 15))
    offsets = {
        "wide": (0, 0),
        "reverse": (cell_w, 0),
        "side": (0, cell_h),
        "detail": (cell_w, cell_h),
    }
    for angle in PLATE_ANGLE_NAMES:
        src = valid.get(angle)
        if src is None:
            continue
        scale = min(cell_w / max(1, src.width), cell_h / max(1, src.height))
        new_w = max(1, min(cell_w, int(round(src.width * scale))))
        new_h = max(1, min(cell_h, int(round(src.height * scale))))
        resized = (
            src
            if (src.width == new_w and src.height == new_h)
            else src.resize((new_w, new_h), Image.Resampling.LANCZOS)
        )
        ox, oy = offsets[angle]
        sheet.paste(resized, (ox + (cell_w - new_w) // 2, oy + (cell_h - new_h) // 2))
    return sheet


def _preserved_original_angles(project: Project, scene: SetDesign) -> dict[str, str]:
    """Return existing creator-uploaded angle panel paths that exist as regular project files."""
    preserved: dict[str, str] = {}
    for angle in PLATE_ANGLE_NAMES:
        if scene.panel_sources.get(angle) == "original":
            rel = scene.panels.get(angle)
            if rel and _safe_project_file(project, rel) is not None:
                preserved[angle] = rel
    # Legacy single-photo upload compatibility (plate_is_user_photo=True before panel_sources).
    if (
        scene.plate_is_user_photo
        and "wide" not in preserved
        and scene.panel_sources.get("wide") != "ai_generated"
        and scene.plate
        and not any(a != "wide" and p == scene.plate for a, p in scene.panels.items())
        and _safe_project_file(project, scene.plate) is not None
    ):
        preserved["wide"] = scene.plate
    return preserved


def compose_direct_turnaround_if_complete(
    project: Project,
    manifest: Manifest,
    set_name: str,
    *,
    lock: bool = True,
) -> PlateTurnaroundResult | None:
    """Bypass GPU synthesis when all 4 angles are already creator-uploaded originals on disk."""
    scene = find_set(manifest, set_name)
    preserved = _preserved_original_angles(project, scene)
    if not all(angle in preserved for angle in PLATE_ANGLE_NAMES):
        return None
    loaded: dict[str, Image.Image] = {}
    for angle in PLATE_ANGLE_NAMES:
        path = _safe_project_file(project, preserved[angle])
        if path is None:
            return None
        try:
            loaded[angle] = load_rgb_candidate(path, f"Uploaded {angle} plate")
        except (ConfigError, OSError, ValueError):
            return None

    sheet_img = compose_plate_turnaround_sheet(loaded)
    slug = plate_slug(scene.name)
    project.plates_dir.mkdir(parents=True, exist_ok=True)
    sheet_name = f"{slug}_sheet.png" if lock else f"{slug}_turnaround_candidate_01.png"
    sheet_path = project.path(Path("assets") / "plates" / sheet_name)
    atomic_save_png(sheet_img, sheet_path)
    sheet_rel = project.rel(sheet_path)
    if lock:
        scene.sheet = sheet_rel
        scene.panels = {angle: preserved[angle] for angle in PLATE_ANGLE_NAMES}
        scene.panel_sources = {angle: "original" for angle in PLATE_ANGLE_NAMES}
        if (
            scene.plate is None
            or not scene.plate_is_user_photo
            or _safe_project_file(project, scene.plate) is None
        ):
            scene.plate = scene.panels["wide"]
        scene.plate_is_user_photo = True
    return PlateTurnaroundResult(
        set_name=scene.name,
        candidates=[sheet_path],
        sheet=scene.sheet,
        panels=dict(scene.panels)
        if lock
        else {angle: preserved[angle] for angle in PLATE_ANGLE_NAMES},
    )


def lock_plate(
    project: Project,
    manifest: Manifest,
    image: Path,
    set_name: str,
    *,
    is_user_photo: bool = False,
) -> Path:
    """Copy the chosen image into the project and record it on the set."""
    plate = load_rgb_candidate(image, "Plate")
    scene = find_set(manifest, set_name)
    project.plates_dir.mkdir(parents=True, exist_ok=True)
    locked = project.path(Path("assets") / "plates" / f"{plate_slug(scene.name)}.png")
    atomic_save_png(plate, locked)
    scene.plate = project.rel(locked)
    scene.plate_is_user_photo = bool(is_user_photo)
    if scene.sheet or scene.panels or scene.panel_sources:
        scene.sheet = None
        scene.panels = {}
        scene.panel_sources = {}
    return locked


def lock_plate_panel(
    project: Project,
    manifest: Manifest,
    image: Path,
    set_name: str,
    angle: str,
    *,
    is_user_photo: bool = False,
    compose_sheet: bool = True,
) -> Path:
    """Lock a single angle photo/render into ``scene.panels[angle]`` with provenance."""
    norm_angle = normalize_plate_angle(angle)
    panel_img = load_rgb_candidate(image, f"Plate ({norm_angle})")
    scene = find_set(manifest, set_name)
    slug = plate_slug(scene.name)
    panel_dir = project.path(Path("assets") / "plates" / slug)
    panel_dir.mkdir(parents=True, exist_ok=True)
    panel_path = panel_dir / f"{slug}_{norm_angle}.png"
    atomic_save_png(panel_img, panel_path)
    rel = project.rel(panel_path)

    # Upgrade legacy single-photo plate seamlessly when adding a second angle.
    if (
        norm_angle != "wide"
        and "wide" not in scene.panels
        and scene.plate
        and not any(a != "wide" and p == scene.plate for a, p in scene.panels.items())
        and _safe_project_file(project, scene.plate) is not None
    ):
        scene.panels["wide"] = scene.plate
        scene.panel_sources.setdefault(
            "wide", "original" if scene.plate_is_user_photo else "ai_generated"
        )

    prev_panel = scene.panels.get(norm_angle)
    scene.panels[norm_angle] = rel
    scene.panel_sources[norm_angle] = "original" if is_user_photo else "ai_generated"
    if norm_angle == "wide" or not scene.plate or scene.plate == prev_panel:
        scene.plate = rel
        scene.plate_is_user_photo = bool(is_user_photo)

    if compose_sheet:
        readable: dict[str, Image.Image] = {}
        for cand_angle in PLATE_ANGLE_NAMES:
            cand_path = _safe_project_file(project, scene.panels.get(cand_angle))
            if cand_path is None:
                continue
            try:
                readable[cand_angle] = load_rgb_candidate(cand_path, f"Plate ({cand_angle})")
            except (ConfigError, OSError, ValueError):
                continue
        if len(readable) >= 2:
            sheet_img = compose_plate_turnaround_sheet(readable)
            sheet_path = project.path(Path("assets") / "plates" / f"{slug}_sheet.png")
            atomic_save_png(sheet_img, sheet_path)
            scene.sheet = project.rel(sheet_path)
    return panel_path


def lock_spot_plate(project: Project, manifest: Manifest, image: Path, set_name: str) -> Path:
    """Copy the chosen close-up spot plate into the project and record ``SetDesign.spot_path``."""
    spot = load_rgb_candidate(image, "Spot plate")
    scene = find_set(manifest, set_name)
    project.plates_dir.mkdir(parents=True, exist_ok=True)
    locked = project.path(Path("assets") / "plates" / f"{plate_slug(scene.name)}_spot.png")
    atomic_save_png(spot, locked)
    rel = validate_relative_asset_path(project.rel(locked), "spot_path")
    if not rel:
        raise ConfigError(f"Could not compute valid relative spot_path for set '{scene.name}'.")
    scene.spot_path = rel
    return locked


def lock_dual_plates(
    project: Project,
    manifest: Manifest,
    wide_image: Path,
    spot_image: Path,
    set_name: str,
) -> SetDesign:
    """Lock both the wide room plate and close-up spot plate onto ``set_name``."""
    scene = find_set(manifest, set_name)
    lock_plate(project, manifest, wide_image, scene.name)
    lock_spot_plate(project, manifest, spot_image, scene.name)
    return scene


def plate_spot_prompt(manifest: Manifest, set_name: str, *, from_wide: bool = False) -> str:
    """Build a close-up performance-spot plate prompt matching the empty location."""
    base = prompts.plate_prompt(manifest, set_name)
    if from_wide:
        lead = (
            "Create an intimate close-up performance spot photograph from INSIDE the exact empty "
            "location shown in the reference image, matching its architecture, practical light "
            "sources, surface patina, and color grade at chest-to-head-height background depth."
        )
    else:
        lead = (
            "Intimate close-up performance spot photograph of the hero background area inside "
            "this empty location at chest-to-head-height depth, shallow optical falloff."
        )
    return f"{lead} {base}"


def generate_dual_plate_candidates(
    project: Project,
    manifest: Manifest,
    comfy: ComfyClient,
    template: WorkflowTemplate | dict[str, WorkflowTemplate],
    set_name: str | None,
    count: int,
    *,
    lock: bool = False,
    cancel_event: threading.Event | None = None,
    budget: RunBudget | None = None,
) -> dict[str, DualPlateResult]:
    """Generate paired wide-room + close-up spot plate candidates for one or every set."""
    bible, video = manifest.visual_bible, project.config.video
    if not bible.settings:
        raise ConfigError("The visual bible has no sets. Run `mvd plan` with the LLM enabled.")
    templates = template if isinstance(template, dict) else {"t2i": template, "still": template}
    base_tpl = _select_base_plate_template(templates)
    spot_edit_tpl: WorkflowTemplate | None = None
    spot_ref_param: str | None = None
    if "still" in templates:
        still_tpl = templates["still"]
        if still_tpl.accepts("reference_image"):
            spot_edit_tpl, spot_ref_param = still_tpl, "reference_image"
        elif still_tpl.accepts("set_image"):
            spot_edit_tpl, spot_ref_param = still_tpl, "set_image"

    scenes = [find_set(manifest, set_name)] if set_name else bible.settings
    base_negative = prompts.merge_negative_prompt(bible.negative_prompt, bible.exclusions)
    negative = f"{base_negative}, {prompts.PLATE_NEGATIVE}".strip(", ")

    effective_concurrency = validate_max_concurrency(project.config.comfy.max_concurrency)
    lock_guard = threading.Lock()

    def _run_dual_scene(
        item: tuple[int, SetDesign],
        task_concurrency: int,
        task_cancel: threading.Event | None,
    ) -> tuple[str, DualPlateResult]:
        scene_index, scene = item
        slug = plate_slug(scene.name)
        wide_params = {
            "positive_prompt": (
                f"Wide establishing room photograph showing the full empty space. "
                f"{prompts.plate_prompt(manifest, scene.name)}"
            ),
            "negative_prompt": negative,
            "width": video.width,
            "height": video.height,
        }
        wide_variant_params = (
            [
                {"positive_prompt": prompt}
                for prompt in prompts.plate_candidate_prompts(
                    str(wide_params["positive_prompt"]), count
                )
            ]
            if count > 1
            else None
        )
        wide_candidates = render_candidate_batch(
            comfy=comfy,
            template=base_tpl,
            base_params=wide_params,
            base_seed=project.config.seed + 1000 + scene_index * 100,
            count=count,
            folder=project.plates_dir,
            prefix=f"{slug}_wide",
            label=f"Wide plate for '{scene.name}'",
            variant_params=wide_variant_params,
            max_concurrency=task_concurrency,
            cancel_event=task_cancel,
            budget=budget,
        )
        if task_cancel is not None and task_cancel.is_set():
            raise ComfyCancelledError("Dual plate generation cancelled.")
        if spot_edit_tpl is not None and spot_ref_param is not None:
            spot_tpl = spot_edit_tpl
            spot_params = {
                "positive_prompt": plate_spot_prompt(manifest, scene.name, from_wide=True),
                "negative_prompt": negative,
                "width": video.width,
                "height": video.height,
                spot_ref_param: comfy.upload(wide_candidates[0]),
            }
        else:
            spot_tpl = base_tpl
            spot_params = {
                "positive_prompt": plate_spot_prompt(manifest, scene.name, from_wide=False),
                "negative_prompt": negative,
                "width": video.width,
                "height": video.height,
            }
        spot_variant_params = (
            [
                {"positive_prompt": prompt}
                for prompt in prompts.plate_candidate_prompts(
                    str(spot_params["positive_prompt"]),
                    count,
                    match_reference=spot_tpl is spot_edit_tpl,
                )
            ]
            if count > 1
            else None
        )
        spot_candidates = render_candidate_batch(
            comfy=comfy,
            template=spot_tpl,
            base_params=spot_params,
            base_seed=project.config.seed + 1050 + scene_index * 100,
            count=count,
            folder=project.plates_dir,
            prefix=f"{slug}_spot",
            label=f"Spot plate for '{scene.name}'",
            variant_params=spot_variant_params,
            max_concurrency=task_concurrency,
            cancel_event=task_cancel,
            budget=budget,
        )
        if task_cancel is not None and task_cancel.is_set():
            raise ComfyCancelledError("Dual plate generation cancelled.")
        if lock:
            with lock_guard:
                lock_dual_plates(
                    project, manifest, wide_candidates[0], spot_candidates[0], scene.name
                )
                locked_plate = scene.plate
                locked_spot = scene.spot_path
        else:
            locked_plate = None
            locked_spot = None
        return scene.name, DualPlateResult(
            set_name=scene.name,
            wide_candidates=wide_candidates,
            spot_candidates=spot_candidates,
            plate=locked_plate,
            spot_path=locked_spot,
        )

    wave_out = _run_parallel_scene_wave(
        list(enumerate(scenes)),
        _run_dual_scene,
        max_concurrency=effective_concurrency,
        cancel_event=cancel_event,
        cancel_message="Dual plate generation cancelled.",
        thread_prefix="mvd-dual-plates",
    )
    return dict(wave_out)


def select_plate_angle(shot: Shot, scene: SetDesign | None = None) -> str | None:
    """Pick the turnaround panel angle matching ``shot``'s override, prompt cues, or framing."""
    del scene  # reserved for future per-set angle metadata
    if shot.plate_angle is not None:
        return shot.plate_angle
    raw = (shot.still.prompt_override or shot.still_prompt).strip()
    if _REVERSE_ANGLE_RE.search(raw):
        return "reverse"
    if _SIDE_ANGLE_RE.search(raw):
        return "side"
    if _DETAIL_ANGLE_RE.search(raw) or (
        shot.type is ShotType.BROLL and shot.framing is Framing.CLOSE_UP
    ):
        return "detail"
    if _WIDE_ANGLE_RE.search(raw) or shot.framing is Framing.WIDE:
        return "wide"
    return None


def lock_turnaround(
    project: Project,
    manifest: Manifest,
    image: Path,
    set_name: str,
    *,
    inset: float = 0.012,
    preserve_uploaded_angles: bool = True,
) -> SetDesign:
    """Save a 2x2 multi-angle set turnaround sheet and crop its 4 angle panels.

    When ``preserve_uploaded_angles=True``, any creator-uploaded original angle panels
    already bound to the set are kept verbatim (with ``panel_sources[angle] = 'original'``)
    and only missing/non-original angles are populated from ``image``, then the 2x2 sheet
    is re-composed so its quadrants match the preserved originals + synthesized angles.
    """
    if isinstance(inset, bool) or not 0.0 <= inset < 0.2:
        raise ConfigError(f"Turnaround panel inset must be in [0.0, 0.2), got {inset!r}.")
    sheet = load_rgb_candidate(image, "Plate turnaround")
    scene = find_set(manifest, set_name)
    low, high = _TURNAROUND_ASPECT_RANGE
    ratio = sheet.width / sheet.height
    if not low <= ratio <= high:
        raise ConfigError(
            f"{image.name} is {sheet.width}x{sheet.height}, whose aspect ratio ({ratio:.2f}) "
            f"is outside the supported 2x2 plate turnaround range ({low}..{high})."
        )

    preserved = _preserved_original_angles(project, scene) if preserve_uploaded_angles else {}
    slug = plate_slug(scene.name)
    project.plates_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = project.path(Path("assets") / "plates" / f"{slug}_sheet.png")
    panel_dir = project.path(Path("assets") / "plates" / slug)
    panel_dir.mkdir(parents=True, exist_ok=True)

    cropped = split_sheet(sheet, "grid", inset, panel_names=PLATE_ANGLE_NAMES, detect_gutters=False)
    panels: dict[str, str] = {}
    panel_sources: dict[str, PlatePanelSource] = {}
    sheet_images: dict[str, Image.Image] = {}
    kept_any_original = False

    for angle, crop in cropped.items():
        if angle in preserved:
            orig_path = _safe_project_file(project, preserved[angle])
            if orig_path is not None:
                try:
                    sheet_images[angle] = load_rgb_candidate(orig_path, f"Uploaded {angle} plate")
                    panels[angle] = preserved[angle]
                    panel_sources[angle] = "original"
                    kept_any_original = True
                    continue
                except (ConfigError, OSError, ValueError) as exc:
                    log.warning(
                        "Could not read preserved %s plate for '%s' (%s); falling back to "
                        "turnaround crop: %s",
                        angle,
                        scene.name,
                        orig_path,
                        exc,
                    )
        panel_path = project.path(Path("assets") / "plates" / slug / f"{slug}_{angle}.png")
        atomic_save_png(crop, panel_path)
        panels[angle] = project.rel(panel_path)
        panel_sources[angle] = "ai_generated"
        sheet_images[angle] = crop

    final_sheet = compose_plate_turnaround_sheet(sheet_images) if kept_any_original else sheet
    atomic_save_png(final_sheet, sheet_path)
    scene.sheet = project.rel(sheet_path)
    scene.panels = panels
    scene.panel_sources = panel_sources
    if (
        scene.plate is None or _safe_project_file(project, scene.plate) is None
    ) and "wide" in panels:
        scene.plate = panels["wide"]
    matched_plate_angle = next((a for a, p in panels.items() if p == scene.plate), None)
    if matched_plate_angle is not None:
        scene.plate_is_user_photo = panel_sources.get(matched_plate_angle) == "original"
    elif not preserve_uploaded_angles:
        scene.plate_is_user_photo = False
    else:
        scene.plate_is_user_photo = bool(
            scene.plate_is_user_photo and _safe_project_file(project, scene.plate) is not None
        )
    return scene


def generate_turnaround(
    project: Project,
    manifest: Manifest,
    comfy: ComfyClient,
    templates: dict[str, WorkflowTemplate] | WorkflowTemplate,
    set_name: str,
    count: int = 1,
    *,
    lock: bool = True,
    inset: float = 0.012,
    preserve_uploaded_angles: bool = True,
    cancel_event: threading.Event | None = None,
    budget: RunBudget | None = None,
) -> PlateTurnaroundResult:
    """Generate a 2x2 multi-angle turnaround sheet from an approved set plate.

    When ``preserve_uploaded_angles=True``, any creator-uploaded original angles are kept
    verbatim and only missing angles are synthesized (skipping GPU synthesis completely when
    all 4 angles are already uploaded originals).
    """
    if isinstance(inset, bool) or not 0.0 <= inset < 0.2:
        raise ConfigError(f"Turnaround panel inset must be in [0.0, 0.2), got {inset!r}.")
    bible, video = manifest.visual_bible, project.config.video
    scene = find_set(manifest, set_name)

    if preserve_uploaded_angles:
        direct_result = compose_direct_turnaround_if_complete(
            project, manifest, scene.name, lock=lock
        )
        if direct_result is not None:
            return direct_result

    seed_rel = scene.plate or scene.panel()
    if not seed_rel:
        raise ConfigError(
            f"Lock a plate for '{scene.name}' before generating a turnaround: "
            f'`mvd plates lock <image> --set "{scene.name}"`.'
        )
    plate_path = project.path(seed_rel)
    if not plate_path.is_file():
        raise ConfigError(f"Plate file for '{scene.name}' is missing: {seed_rel}")
    tpl_map = templates if isinstance(templates, dict) else {"still": templates}
    still_tpl, ref_param = resolve_ref_workflow(tpl_map, f"generate turnaround for '{scene.name}'")
    base_negative = prompts.merge_negative_prompt(bible.negative_prompt, bible.exclusions)
    negative = f"{base_negative}, {prompts.PLATE_TURNAROUND_NEGATIVE}".strip(", ")
    scene_index = next((i for i, item in enumerate(bible.settings) if item.name == scene.name), 0)
    base_params = {
        "positive_prompt": prompts.plate_turnaround_prompt(manifest, scene.name),
        "negative_prompt": negative,
        "width": video.width,
        "height": video.height,
        ref_param: comfy.upload(plate_path),
    }
    candidates = render_candidate_batch(
        comfy=comfy,
        template=still_tpl,
        base_params=base_params,
        base_seed=project.config.seed + 1500 + scene_index * 100,
        count=count,
        folder=project.plates_dir,
        prefix=f"{plate_slug(scene.name)}_turnaround",
        label=f"Plate turnaround for '{scene.name}'",
        max_concurrency=project.config.comfy.max_concurrency,
        cancel_event=cancel_event,
        budget=budget,
    )
    if lock:
        lock_turnaround(
            project,
            manifest,
            candidates[0],
            scene.name,
            inset=inset,
            preserve_uploaded_angles=preserve_uploaded_angles,
        )
    return PlateTurnaroundResult(
        set_name=scene.name,
        candidates=candidates,
        sheet=scene.sheet,
        panels=dict(scene.panels),
    )


def edit_plate(
    project: Project,
    manifest: Manifest,
    comfy: ComfyClient,
    templates: dict[str, WorkflowTemplate] | WorkflowTemplate,
    set_name: str,
    instruction: str,
    count: int = 1,
    *,
    angle: str | None = None,
    mask: Path | None = None,
    markup: Path | None = None,
    lock: bool = True,
    cancel_event: threading.Event | None = None,
    budget: RunBudget | None = None,
) -> PlateEditResult:
    """Edit an existing locked set plate (or turnaround angle panel) in place.

    Preserves the existing location's architecture, camera perspective, and lighting while
    applying only the requested blocking/object change via the image-edit workflow.
    """
    if isinstance(count, bool) or count < 1:
        raise ConfigError(f"Plate edit candidate count must be >= 1, got {count}.")
    cleaned_instruction = instruction.strip()
    if not cleaned_instruction:
        raise ConfigError("Provide a non-empty instruction for in-place plate editing.")

    normalized_angle: str | None = None
    if angle is not None and angle.strip():
        normalized_angle = normalize_plate_angle(angle)

    bible, video = manifest.visual_bible, project.config.video
    scene = find_set(manifest, set_name)
    if normalized_angle is not None:
        source_rel = scene.panels.get(normalized_angle)
        if not source_rel:
            raise ConfigError(
                f"No locked '{normalized_angle}' turnaround panel exists for set '{scene.name}'. "
                "Generate or lock a plate turnaround first."
            )
    else:
        source_rel = scene.plate
        if not source_rel:
            raise ConfigError(
                f"Lock a plate for '{scene.name}' before editing it in place: "
                f'`mvd plates lock <image> --set "{scene.name}"`.'
            )

    source_path = project.path(source_rel)
    if not source_path.is_file():
        raise ConfigError(f"Plate file for '{scene.name}' is missing: {source_rel}")

    tpl_map = templates if isinstance(templates, dict) else {"still": templates}
    still_tpl, ref_param = resolve_ref_workflow(tpl_map, f"edit plate '{scene.name}' in place")
    base_negative = prompts.merge_negative_prompt(bible.negative_prompt, bible.exclusions)
    negative = f"{base_negative}, {prompts.PLATE_NEGATIVE}".strip(", ")

    base_params: dict[str, Any] = {
        "positive_prompt": prompts.plate_inplace_edit_prompt(
            manifest,
            scene.name,
            cleaned_instruction,
            angle=normalized_angle,
        ),
        "negative_prompt": negative,
        "width": video.width,
        "height": video.height,
    }
    if mask is not None:
        load_rgb_candidate(mask, "Plate edit mask")
        if still_tpl.accepts("mask_image"):
            base_params["mask_image"] = comfy.upload(mask)
        else:
            log.warning(
                "Workflow '%s' has no mask_image input; editing plate '%s' without the mask.",
                still_tpl.name,
                scene.name,
            )

    substituted_markup = False
    if markup is not None:
        load_rgb_candidate(markup, "Plate edit markup")
        uploaded_markup = comfy.upload(markup)
        if still_tpl.accepts("markup_image"):
            base_params["markup_image"] = uploaded_markup
        else:
            base_params[ref_param] = uploaded_markup
            substituted_markup = True
    if not substituted_markup:
        base_params[ref_param] = comfy.upload(source_path)

    slug = plate_slug(scene.name)
    scene_index = next((i for i, item in enumerate(bible.settings) if item.name == scene.name), 0)
    prefix = f"{slug}_{normalized_angle}_edit" if normalized_angle else f"{slug}_edit"
    candidates = render_candidate_batch(
        comfy=comfy,
        template=still_tpl,
        base_params=base_params,
        base_seed=project.config.seed + 1700 + scene_index * 100,
        count=count,
        folder=project.plates_dir,
        prefix=prefix,
        label=f"In-place plate edit for '{scene.name}'",
        max_concurrency=project.config.comfy.max_concurrency,
        cancel_event=cancel_event,
        budget=budget,
    )

    if lock:
        if normalized_angle is not None:
            edited_img = load_rgb_candidate(candidates[0], "Edited plate panel")
            panel_dir = project.path(Path("assets") / "plates" / slug)
            panel_dir.mkdir(parents=True, exist_ok=True)
            panel_path = panel_dir / f"{slug}_{normalized_angle}.png"
            atomic_save_png(edited_img, panel_path)
            rel_panel = project.rel(panel_path)
            old_panel = scene.panels.get(normalized_angle)
            scene.panels[normalized_angle] = rel_panel
            scene.panel_sources[normalized_angle] = "ai_generated"
            if scene.plate == old_panel or (normalized_angle == "wide" and scene.plate is None):
                scene.plate = rel_panel
                scene.plate_is_user_photo = False
        else:
            lock_plate(project, manifest, candidates[0], scene.name)

    return PlateEditResult(
        set_name=scene.name,
        candidates=candidates,
        angle=normalized_angle,
        plate=scene.plate,
        panels=dict(scene.panels),
    )
