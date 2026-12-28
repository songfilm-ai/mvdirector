# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Workflow templates: a ComfyUI graph exported in API format plus a bindings file.

The pipeline never hard-codes node ids. A bindings file maps logical parameter names
(``positive_prompt``, ``seed``, ``image`` ...) onto ``node id + input field`` pairs in
your own exported workflow, so workflows can be swapped or upgraded without code changes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, field_validator

from mvdirector.comfy.profiles import (
    ProfileCapabilities,
    ProfileCapabilityInput,
    ProfileMetadata,
    ResolutionSpec,
    TemporalSpec,
)
from mvdirector.compat import legacy as _legacy_compat
from mvdirector.config import expand_env
from mvdirector.errors import ConfigError, WorkflowBindingError

log = logging.getLogger(__name__)

# Per-shot reference files. A shot often has none (no plate, no prop), so a binding for one of
# these that receives no value is cut out of the graph instead of keeping whatever file the
# export happened to name.
OPTIONAL_FILE_PARAMS = frozenset(
    {
        "reference_profile",
        "reference_three_quarter",
        "reference_face",
        "reference_image_2",
        "set_image",
        "set_spot_image",
        "prop_image",
        "prop_image_2",
        "audio_video",
        "reference_video",
        "previz_video",
        "previz_depth_video",
        "driving_video",
        "context_video",
        "end_image",
        "previous_frame",
        "draft_grid_image",
        "sketch_image",
        "grade_ref_image",
        "lighting_anchor_image",
        "mask_image",
        "markup_image",
        "audio_2",
        "mask_1",
        "mask_2",
    }
)


_EXTRA_REF_IMAGE_RE = re.compile(r"^reference_image_([1-9][0-9]*)\Z")
_EXTRA_PROP_IMAGE_RE = re.compile(r"^prop_image_([1-9][0-9]*)\Z")
_EXTRA_REF_FACE_RE = re.compile(r"^reference_image_([1-9][0-9]*)_face\Z")
_EXTRA_REF_VIDEO_RE = re.compile(r"^reference_video_([1-9][0-9]*)\Z")
_EXTRA_KEYFRAME_RE = re.compile(r"^keyframe_image_([1-9][0-9]*)\Z")


def is_optional_file_param(name: str) -> bool:
    """True when ``name`` is an optional per-shot file input whose unused loader should drop."""
    if name in OPTIONAL_FILE_PARAMS:
        return True
    for pattern in (_EXTRA_REF_IMAGE_RE, _EXTRA_PROP_IMAGE_RE, _EXTRA_REF_FACE_RE):
        match = pattern.match(name)
        if match is not None and int(match.group(1)) >= 2:
            return True
    for pattern in (_EXTRA_REF_VIDEO_RE, _EXTRA_KEYFRAME_RE):
        match = pattern.match(name)
        if match is not None and int(match.group(1)) >= 1:
            return True
    return False


class Binding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node: str
    field: str


class OutputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node: str | None = Field(
        default=None, description="Node whose output to download; any node if omitted."
    )
    extensions: list[str] = Field(default_factory=lambda: [".png"])


class WorkflowBindings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = ""
    workflow: str = Field(description="API-format workflow JSON, relative to this file.")
    inputs: dict[str, list[Binding]]
    required: list[str] = Field(default_factory=list)
    defaults: dict[str, Any] = Field(default_factory=dict)
    output: OutputSpec = Field(default_factory=OutputSpec)
    job_timeout: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Optional per-workflow HTTP poll timeout in seconds overriding comfy.job_timeout."
        ),
    )
    slot_priority: Literal["lead_first", "set_first"] = Field(
        default="lead_first",
        description=(
            "Reference slot ordering for multi-image editors: 'lead_first' (default) or "
            "'set_first' (canvas-first editors placing set_image in slot 1)."
        ),
    )
    min_chain_steps: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Minimum sampling steps enforced when latent-context chaining binds context_video."
        ),
    )
    single_pass_chain: bool = Field(
        default=False,
        description=(
            "When true and context_video is bound on a CONTINUE shot, pass "
            "skip_inline_upscale=True if declared in bindings.inputs."
        ),
    )
    profile: ProfileMetadata | None = Field(
        default=None,
        description=(
            "Optional declarative capability, temporal, resolution, dialect, resource, and "
            "license metadata."
        ),
    )

    @field_validator("job_timeout", "min_chain_steps", mode="before")
    @classmethod
    def _reject_bool_for_number(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must be a number, not a boolean.")
        return value


class WorkflowTemplate:
    def __init__(self, name: str, bindings: WorkflowBindings, graph: dict[str, Any]) -> None:
        self.name = name
        self.bindings = bindings
        self._graph = graph

    @classmethod
    def load(
        cls,
        name: str,
        bindings_path: Path,
        root: Path | None = None,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> WorkflowTemplate:
        if not bindings_path.is_file():
            raise WorkflowBindingError(
                f"Bindings file for workflow '{name}' not found: {bindings_path}"
            )
        allowed_root = (root or bindings_path.parent).resolve()
        if root is not None and not bindings_path.resolve().is_relative_to(allowed_root):
            raise WorkflowBindingError(
                f"Bindings file for workflow '{name}' escapes the project folder ({allowed_root})."
            )
        try:
            bindings = WorkflowBindings.model_validate_json(bindings_path.read_text("utf-8"))
            bindings.defaults = expand_env(bindings.defaults, environ=environ)
        except (ValidationError, ConfigError, OSError, UnicodeDecodeError) as exc:
            raise WorkflowBindingError(f"Invalid bindings file {bindings_path}:\n{exc}") from exc
        raw_workflow = Path(bindings.workflow)
        if raw_workflow.is_absolute():
            raise WorkflowBindingError(
                f"Workflow '{name}' path '{bindings.workflow}' must be relative."
            )
        graph_path = (bindings_path.parent / raw_workflow).resolve()
        if not graph_path.is_relative_to(allowed_root):
            raise WorkflowBindingError(
                f"Workflow '{name}' path '{bindings.workflow}' escapes the workflows folder "
                f"({allowed_root})."
            )
        if not graph_path.is_file():
            raise WorkflowBindingError(
                f"Workflow '{name}' points at {graph_path}, which does not exist. Export your "
                "workflow from ComfyUI with 'Save (API Format)' and place it there."
            )
        try:
            graph = json.loads(graph_path.read_text("utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
            raise WorkflowBindingError(f"{graph_path} is not valid JSON: {exc}") from exc
        except RecursionError:
            raise WorkflowBindingError(f"{graph_path} nests JSON too deeply to parse.") from None
        if not isinstance(graph, dict):
            raise WorkflowBindingError(
                f"{graph_path} must hold a JSON object of ComfyUI nodes, "
                f"got {type(graph).__name__}."
            )
        template = cls(name, bindings, graph)
        problems = template.problems()
        if problems:
            raise WorkflowBindingError(
                f"Workflow '{name}' has binding problems:\n- " + "\n- ".join(problems)
            )
        return template

    @property
    def graph(self) -> dict[str, Any]:
        """Return a shallow read view of the raw workflow graph."""
        return self._graph

    def accepts(self, param: str) -> bool:
        """True if the workflow has a binding for ``param``."""
        return param in self.bindings.inputs

    def autogrow_image_slot_index(self) -> dict[str, int]:
        """Map bound input param names to their autogrow ``images.image*`` slot index.

        Collapses constant switch branches first so dead alternate branches never mix
        incompatible 0-based / 1-based slot numbers into the active encoder, then picks
        the primary autogrow node with the most mapped bindings. Walks backward from each
        autogrow multi-image input (``images.image0..N`` or ``images.image_1..N``) through
        intermediate graph links (such as image resize or scale nodes) back to the loader
        nodes bound by ``self.bindings.inputs``. Returns an empty dict when the workflow
        graph does not use autogrow image inputs.
        """
        node_to_params: dict[str, list[str]] = {}
        for param, targets in self.bindings.inputs.items():
            for target in targets:
                node_to_params.setdefault(target.node, []).append(param)

        active_graph = self._graph
        has_switch = any(
            isinstance(node, dict) and str(node.get("class_type", "")) in _SWITCH_CLASS_TYPES
            for node in self._graph.values()
        )
        if has_switch:
            active_graph = copy.deepcopy(self._graph)
            for param, value in self.bindings.defaults.items():
                for target in self.bindings.inputs.get(param, ()):
                    if target.node in active_graph and isinstance(active_graph[target.node], dict):
                        active_graph[target.node].setdefault("inputs", {})[target.field] = value
            active_graph = prune_switch_branches(
                active_graph, output_node=self.bindings.output.node
            )

        best_slots: dict[str, int] = {}
        best_rank: tuple[int, int, str] = (-1, 0, "")
        for node_id, node in active_graph.items():
            if not isinstance(node, dict):
                continue
            inputs = node.get("inputs")
            if not isinstance(inputs, dict):
                continue
            for pattern, _, _ in _AUTOGROW_IMAGE_KEY_SPECS:
                node_slots: dict[str, int] = {}
                for key, val in inputs.items():
                    match = pattern.match(key)
                    if match is None:
                        continue
                    slot_idx = int(match.group(1))
                    if not (isinstance(val, list) and len(val) >= 1 and isinstance(val[0], str)):
                        continue
                    # BFS backward through upstream nodes (e.g. ImageScale -> LoadImage).
                    queue: deque[str] = deque([val[0]])
                    seen: set[str] = set()
                    while queue:
                        cur = queue.popleft()
                        if cur in seen:
                            continue
                        seen.add(cur)
                        for bound_param in node_to_params.get(cur, ()):
                            prev = node_slots.get(bound_param)
                            if prev is None or slot_idx < prev:
                                node_slots[bound_param] = slot_idx
                        upstream = active_graph.get(cur)
                        if not isinstance(upstream, dict):
                            continue
                        up_inputs = upstream.get("inputs")
                        if not isinstance(up_inputs, dict):
                            continue
                        for up_val in up_inputs.values():
                            if (
                                isinstance(up_val, list)
                                and len(up_val) >= 1
                                and isinstance(up_val[0], str)
                                and up_val[0] not in seen
                            ):
                                queue.append(up_val[0])
                if node_slots:
                    rank = (len(node_slots), -sum(node_slots.values()), str(node_id))
                    if rank > best_rank:
                        best_rank = rank
                        best_slots = node_slots
        return best_slots

    def order_reference_triples(
        self, refs: Sequence[tuple[str, str, Path]]
    ) -> list[tuple[str, str, Path]]:
        """Sort autogrow ``(param, role, path)`` triples to match compacted graph slot order.

        Permutes only matched autogrow entries across their existing positions so non-autogrow
        params (such as dedicated ``set_image`` or ``draft_grid_image`` bindings) retain their
        declared relative order. Guarantees prompt slot tags (``Picture 1..N`` / ``@image1..N``)
        match the exact image index order delivered to multi-image nodes after optional loader
        pruning and compaction. No-op when fewer than 2 triples bind to autogrow image inputs.
        """
        if len(refs) < 2:
            return list(refs)
        slot_map = self.autogrow_image_slot_index()
        if not slot_map:
            return list(refs)
        matched_positions = [i for i, (param, _, _) in enumerate(refs) if param in slot_map]
        if len(matched_positions) < 2:
            return list(refs)
        sorted_positions = sorted(
            matched_positions,
            key=lambda pos: (slot_map[refs[pos][0]], pos),
        )
        out = list(refs)
        for dest_pos, src_pos in zip(matched_positions, sorted_positions, strict=True):
            out[dest_pos] = refs[src_pos]
        return out

    def effective_profile(self, *, profile_id: str | None = None) -> ProfileMetadata:
        """Return effective ``ProfileMetadata`` combining inferred and explicit metadata."""
        inputs = self.bindings.inputs
        video_exts = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
        image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
        lower_exts = {ext.lower() for ext in self.bindings.output.extensions}
        has_video_ext = bool(lower_exts & video_exts)
        has_image_ext = bool(lower_exts & image_exts)
        has_video_input = any(k in inputs for k in ("num_frames", "fps", "audio", "audio_video"))
        if has_video_ext:
            modality: Literal["image", "video"] = "video"
        elif has_image_ext:
            modality = "image"
        else:
            modality = "video" if has_video_input else "image"

        inferred_inputs: set[ProfileCapabilityInput] = set()
        if modality == "video" and "image" in inputs:
            inferred_inputs.add("single_still")
        if modality == "image" and ("reference_image" in inputs or "image" in inputs):
            inferred_inputs.update(("single_still", "edit_source"))
        if "end_image" in inputs:
            inferred_inputs.add("first_last_frame")
        if any(
            k in inputs
            for k in (
                "reference_image_2",
                "set_image",
                "prop_image",
                "prop_image_2",
                "draft_grid_image",
            )
        ):
            inferred_inputs.add("multi_image_ref")
        if "audio" in inputs:
            inferred_inputs.add("audio_stem")
        if "audio_video" in inputs:
            inferred_inputs.add("audio_video")
        if all(k in inputs for k in ("audio_2", "mask_1", "mask_2")):
            inferred_inputs.add("duet_audio_masks")
        if "sketch_image" in inputs:
            inferred_inputs.add("layout_sketch")
        if (
            "reference_video" in inputs
            or "video" in inputs
            or any(_EXTRA_REF_VIDEO_RE.match(k) for k in inputs)
        ):
            inferred_inputs.add("reference_video")
        if "driving_video" in inputs:
            inferred_inputs.add("driving_video")
        if "mask_image" in inputs:
            inferred_inputs.add("inpaint_mask")

        outputs_audio = "audio_stem" in inferred_inputs or "audio_video" in inferred_inputs

        def _baseline(hints: dict[str, Any]) -> ProfileMetadata:
            return ProfileMetadata(
                capabilities=ProfileCapabilities(
                    modality=modality,
                    inputs=inferred_inputs,
                    outputs_audio=outputs_audio,
                    supports_nag=bool(hints.get("supports_nag", True)),
                    requires_latent_size=bool(hints.get("requires_latent_size", False)),
                ),
                temporal=TemporalSpec(),
                resolution=ResolutionSpec(size_multiple=hints.get("size_multiple")),
            )

        result = self._apply_profile_override(_baseline({}))
        # Deprecated: pre-1.3 engines guessed some capabilities from workflow names. Keep that
        # fallback below explicit metadata so existing bindings behave the same, and warn
        # whenever it still changes the outcome.
        hints = _legacy_compat.workflow_name_hints(
            self.name, self.bindings.workflow, self.bindings.inputs
        )
        if hints:
            hinted = self._apply_profile_override(_baseline(hints))
            if hinted != result:
                _legacy_compat.warn_once(
                    f"workflow-name-hints:{self.name}:{self.bindings.workflow}",
                    f"workflow {self.name!r} ({self.bindings.workflow!r}) relies on capabilities "
                    "inferred from its file name; declare resolution.size_multiple, "
                    "capabilities.supports_nag and capabilities.requires_latent_size in its "
                    "bindings 'profile' block instead.",
                )
                result = hinted

        resolved_id = profile_id or result.id or self.name
        return result.model_copy(update={"id": resolved_id})

    def _apply_profile_override(self, baseline: ProfileMetadata) -> ProfileMetadata:
        override = self.bindings.profile
        if override is None:
            return baseline
        if override.capabilities is None and "capabilities" in override.model_fields_set:
            cleaned_fields = {
                k: getattr(override, k) for k in override.model_fields_set if k != "capabilities"
            }
            result = baseline.merge_override(ProfileMetadata(**cleaned_fields))
        else:
            result = baseline.merge_override(override)
        if override.capabilities is not None and result.capabilities is not None:
            result = result.model_copy(
                update={
                    "capabilities": result.capabilities.model_copy(
                        update={
                            "modality": override.capabilities.modality,
                            "inputs": set(override.capabilities.inputs),
                        }
                    )
                }
            )
        return result

    def problems(self) -> list[str]:
        """Human-readable mismatches between bindings and graph; empty when consistent."""
        found: list[str] = []
        if "nodes" in self._graph and "links" in self._graph:
            return ["Workflow is in UI format. Re-export it with 'Save (API Format)'."]
        for param, targets in self.bindings.inputs.items():
            for target in targets:
                node = self._graph.get(target.node)
                if not isinstance(node, dict):
                    found.append(f"'{param}' is bound to node {target.node}, which does not exist")
                else:
                    raw_inputs = node.get("inputs")
                    node_inputs = raw_inputs if isinstance(raw_inputs, dict) else {}
                    if target.field not in node_inputs:
                        available = ", ".join(sorted(node_inputs)) or "none"
                        found.append(
                            f"'{param}' is bound to node {target.node} "
                            f"({node.get('class_type', '?')}), which has no input "
                            f"'{target.field}' (available: {available})"
                        )
        for param in self.bindings.required:
            if param not in self.bindings.inputs:
                found.append(f"Required parameter '{param}' has no binding")
        output_node = self.bindings.output.node
        if output_node is not None and output_node not in self._graph:
            found.append(f"Output node {output_node} does not exist")
        return found

    def digest(self) -> str:
        """Short hash of this template's graph and bindings, for "is the result still valid?".

        Changes when the workflow graph or its bindings (inputs, defaults, output) change, so a
        cached result made by an older version of the workflow is recognized as stale.
        """
        canonical = json.dumps(
            {"graph": self._graph, "bindings": self.bindings.model_dump(mode="json")},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def render(self, params: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of the graph with ``params`` (over ``defaults``) written in.

        Parameters the workflow has no binding for are ignored, so one caller can serve
        workflows with different capabilities. Missing required parameters are an error.
        """
        values = {**self.bindings.defaults, **{k: v for k, v in params.items() if v is not None}}
        missing = [name for name in self.bindings.required if name not in values]
        if missing:
            raise WorkflowBindingError(
                f"Workflow '{self.name}' is missing required parameters: {', '.join(missing)}"
            )
        graph = copy.deepcopy(self._graph)
        for param, value in values.items():
            targets = self.bindings.inputs.get(param)
            if targets is None:
                log.debug("Workflow '%s' has no binding for '%s'; ignored", self.name, param)
                continue
            for target in targets:
                graph[target.node]["inputs"][target.field] = value
        bound_nodes = {
            target.node for param in values for target in self.bindings.inputs.get(param, ())
        }
        protected_nodes = set(bound_nodes)
        if self.bindings.output.node:
            protected_nodes.add(self.bindings.output.node)
        for param in self.bindings.inputs.keys() - values.keys():
            # On video workflows ("image" supplies the starting still), an unbound optional
            # "reference_image" or "audio" loader (e.g. b-roll or non-lipsync shots) should be
            # pruned. Likewise on upscale/V2V workflows ("video" supplies the source clip),
            # unbound optional "audio" or "image" loaders should be pruned.
            optional_loader = (
                is_optional_file_param(param)
                or (param in ("reference_image", "audio") and "image" in values)
                or (param in ("audio", "image") and "video" in values)
            )
            if optional_loader and param not in self.bindings.required:
                for target in self.bindings.inputs[param]:
                    if target.node not in bound_nodes:
                        _drop_loader(graph, target.node, protected_nodes=protected_nodes)
        _compact_autogrow_image_inputs(graph)
        return prune_switch_branches(graph, output_node=self.bindings.output.node)


_SWITCH_CLASS_TYPES = frozenset({"ComfySwitchNode", "Switch", "BooleanSwitch"})
_OUTPUT_CLASS_HINTS = ("Save", "Preview", "VideoCombine")


def prune_switch_branches(
    graph: dict[str, Any], *, output_node: str | None = None
) -> dict[str, Any]:
    """Collapse constant ``ComfySwitchNode`` branches and prune unreachable dead loaders.

    Allows a single unified ComfyUI workflow to serve multiple modes (e.g. ``i2v``, ``flf2v``,
    ``lipsync``) without ComfyUI failing on unused dummy ``LoadImage`` / ``LoadAudio`` nodes.

    Credits & Attribution:
        Static ``ComfySwitchNode`` collapsing and backward reachability pruning inspired by
        ``hexeosis-prime/nightshift``
        (https://github.com/hexeosis-prime/nightshift — ``nightshift/workflows.py``).
    """
    has_switch = any(
        str(node.get("class_type", "")) in _SWITCH_CLASS_TYPES
        for node in graph.values()
        if isinstance(node, dict)
    )
    if not has_switch:
        return graph

    resolved = copy.deepcopy(graph)
    rewire: dict[str, Any] = {}
    for node_id, node in list(resolved.items()):
        if not isinstance(node, dict):
            continue
        if str(node.get("class_type", "")) not in _SWITCH_CLASS_TYPES:
            continue
        inputs = node.get("inputs", {})
        cond = inputs.get("switch")
        if cond is None:
            cond = inputs.get("boolean")
        if not isinstance(cond, bool):
            continue
        chosen = inputs.get("on_true") if cond else inputs.get("on_false")
        if chosen is not None:
            rewire[node_id] = chosen

    if not rewire:
        return resolved

    # Follow chained switches to their final non-switch source.
    def _resolve_target(val: Any, seen: set[str]) -> Any:
        if isinstance(val, list) and len(val) >= 1 and isinstance(val[0], str):
            src = val[0]
            if src in rewire and src not in seen:
                return _resolve_target(rewire[src], seen | {src})
        return val

    for node in resolved.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs", {})
        for field, val in list(inputs.items()):
            inputs[field] = _resolve_target(val, set())
    for sw_id in rewire:
        resolved.pop(sw_id, None)

    # Walk backward from output nodes to keep only reachable nodes.
    roots: list[str] = []
    if output_node is not None and output_node in resolved:
        roots.append(output_node)
    else:
        for node_id, node in resolved.items():
            ctype = str(node.get("class_type", ""))
            if any(hint in ctype for hint in _OUTPUT_CLASS_HINTS):
                roots.append(node_id)
    if not roots:
        return resolved

    reachable: set[str] = set()
    stack = list(roots)
    while stack:
        cur = stack.pop()
        if cur in reachable or cur not in resolved:
            continue
        reachable.add(cur)
        for val in resolved[cur].get("inputs", {}).values():
            if isinstance(val, list) and len(val) >= 1 and isinstance(val[0], str):
                stack.append(val[0])
    return {nid: node for nid, node in resolved.items() if nid in reachable}


def convert_ui_workflow(ui_graph: dict[str, Any], object_info: dict[str, Any]) -> dict[str, Any]:
    """Convert a standard ComfyUI UI-format workflow (``nodes``/``links``) to API prompt format.

    Uses ComfyUI's ``/object_info`` metadata to map positional ``widgets_values`` onto named input
    fields while resolving graph links.

    Credits & Attribution:
        Clean-room UI-to-API workflow conversion concept inspired by ``Edakuban/VocaVid``
        (https://github.com/Edakuban/VocaVid — ``VocaVid/comfy.py``).
    """
    if "nodes" not in ui_graph or "links" not in ui_graph:
        return copy.deepcopy(ui_graph)

    links_by_id: dict[int, tuple[str, int]] = {}
    raw_links = ui_graph.get("links")
    for link in raw_links if isinstance(raw_links, list) else []:
        if isinstance(link, list) and len(link) >= 4:
            try:
                links_by_id[int(link[0])] = (str(link[1]), int(link[2]))
            except (TypeError, ValueError):
                continue
        elif isinstance(link, dict):
            # Newer ComfyUI frontend exports can serialize links as objects.
            lid = link.get("id")
            origin_id = link.get("origin_id")
            origin_slot = link.get("origin_slot")
            if lid is not None and origin_id is not None and origin_slot is not None:
                try:
                    links_by_id[int(lid)] = (str(origin_id), int(origin_slot))
                except (TypeError, ValueError):
                    continue

    api_graph: dict[str, Any] = {}
    raw_nodes = ui_graph.get("nodes")
    for node in raw_nodes if isinstance(raw_nodes, list) else []:
        if not isinstance(node, dict):
            continue
        # Skip muted (mode=2) or bypassed (mode=4) UI nodes.
        if node.get("mode") in (2, 4):
            continue
        raw_id = node.get("id")
        if raw_id is None:
            continue
        node_id = str(raw_id)
        class_type = str(node.get("type", ""))
        if not class_type:
            continue
        inputs: dict[str, Any] = {}
        linked_names: set[str] = set()
        for inp in node.get("inputs", []) or []:
            if not isinstance(inp, dict):
                continue
            name = str(inp.get("name", ""))
            link_id = inp.get("link")
            if name and link_id is not None:
                try:
                    parsed_link = int(link_id)
                except (TypeError, ValueError):
                    continue
                if parsed_link in links_by_id:
                    src_id, src_slot = links_by_id[parsed_link]
                    inputs[name] = [src_id, src_slot]
                    linked_names.add(name)

        raw_widgets = node.get("widgets_values")
        if isinstance(raw_widgets, dict):
            for k, v in raw_widgets.items():
                if str(k) not in linked_names:
                    inputs[str(k)] = v
            api_graph[node_id] = {"class_type": class_type, "inputs": inputs}
            continue
        widgets = list(raw_widgets) if isinstance(raw_widgets, list) else []
        meta = object_info.get(class_type, {})
        meta_inputs = meta.get("input", {}) if isinstance(meta, dict) else {}
        ordered_specs: list[tuple[str, Any]] = []
        for group in ("required", "optional"):
            section = meta_inputs.get(group, {})
            if isinstance(section, dict):
                ordered_specs.extend(section.items())

        w_idx = 0
        for field_name, spec in ordered_specs:
            if field_name in linked_names:
                continue
            if not isinstance(spec, list) or not spec:
                continue
            kind = spec[0]
            is_widget = isinstance(kind, list) or kind in (
                "INT",
                "FLOAT",
                "STRING",
                "BOOLEAN",
                "COMBO",
            )
            if not is_widget:
                continue
            if w_idx >= len(widgets):
                break
            inputs[field_name] = widgets[w_idx]
            w_idx += 1
            # ComfyUI adds an implicit control_after_generate widget after seed ints (or any INT
            # input whose /object_info spec declares control_after_generate: true).
            spec_opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            has_control = field_name in ("seed", "noise_seed") or bool(
                spec_opts.get("control_after_generate")
            )
            if (
                kind == "INT"
                and has_control
                and w_idx < len(widgets)
                and widgets[w_idx] in ("fixed", "increment", "decrement", "randomize")
            ):
                w_idx += 1

        api_graph[node_id] = {"class_type": class_type, "inputs": inputs}
    return api_graph


_AUTOGROW_IMAGE_KEY_SPECS: tuple[tuple[re.Pattern[str], str, int], ...] = (
    (re.compile(r"^images\.image_([1-9][0-9]*)\Z"), "images.image_", 1),
    (re.compile(r"^images\.image([0-9]+)\Z"), "images.image", 0),
)


def _compact_autogrow_image_inputs(graph: dict[str, Any]) -> None:
    """Renumber autogrow image slots contiguously after pruning optional loaders.

    Supports both 1-based underscored slots (``images.image_1``, ``images.image_2``, ...) and
    0-based slots (``images.image0``, ``images.image1``, ...) used by autogrow multi-image
    text-encoder and reference-latent nodes. Compacting after ``_drop_loader`` ensures
    dropping an unused middle slot (e.g. ``reference_image_2`` on a solo shot with ``set_image``)
    leaves no gaps and keeps indices aligned with prompt references.
    """
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for pattern, prefix, start_idx in _AUTOGROW_IMAGE_KEY_SPECS:
            numbered: list[tuple[int, str, Any]] = []
            for key, val in list(inputs.items()):
                match = pattern.match(key)
                if match is not None:
                    numbered.append((int(match.group(1)), key, val))
            if not numbered:
                continue
            numbered.sort(key=lambda item: item[0])
            expected = list(range(start_idx, start_idx + len(numbered)))
            if [item[0] for item in numbered] == expected:
                continue
            for _, key, _ in numbered:
                del inputs[key]
            for new_idx, (_, _, val) in enumerate(numbered, start=start_idx):
                inputs[f"{prefix}{new_idx}"] = val


def _is_autogrow_input_key(key: str) -> bool:
    return any(pattern.match(key) is not None for pattern, _, _ in _AUTOGROW_IMAGE_KEY_SPECS)


def _is_orphaned_unary_image_node(
    node: dict[str, Any],
    dropped_fields: Sequence[str],
    *,
    ignore_link_fields: set[str] | None = None,
) -> bool:
    """True when ``node`` is an intermediate unary image transform left without its image input."""
    if "image" not in dropped_fields:
        return False
    ctype = str(node.get("class_type", ""))
    if "Load" in ctype or any(hint in ctype for hint in _OUTPUT_CLASS_HINTS):
        return False
    inputs = node.get("inputs")
    if not isinstance(inputs, dict):
        return False
    # Never prune autogrow multi-image consumers or nodes that still receive other graph links.
    if any(_is_autogrow_input_key(key) for key in inputs):
        return False
    ignored = ignore_link_fields or set()
    return not any(
        key not in ignored and isinstance(val, list) and len(val) >= 1 and isinstance(val[0], str)
        for key, val in inputs.items()
    )


def _node_only_feeds_autogrow_slots(
    graph: dict[str, Any],
    node_id: str,
    *,
    protected_nodes: set[str],
    visiting: set[str] | None = None,
) -> bool:
    """True when every downstream path from ``node_id`` terminates solely at autogrow slots."""
    seen = visiting if visiting is not None else set()
    if node_id in seen:
        return False
    seen.add(node_id)
    found_consumer = False
    for other_id, other in graph.items():
        if not isinstance(other, dict):
            continue
        inputs = other.get("inputs")
        if not isinstance(inputs, dict):
            continue
        matched_fields = [
            name
            for name, val in inputs.items()
            if isinstance(val, list) and len(val) >= 1 and val[0] == node_id
        ]
        if not matched_fields:
            continue
        found_consumer = True
        for field_name in matched_fields:
            if _is_autogrow_input_key(field_name):
                continue
            if (
                field_name == "image"
                and other_id not in protected_nodes
                and _is_orphaned_unary_image_node(
                    other, [field_name], ignore_link_fields={field_name}
                )
                and _node_only_feeds_autogrow_slots(
                    graph, other_id, protected_nodes=protected_nodes, visiting=seen
                )
            ):
                continue
            return False
    return found_consumer


def _drop_loader(
    graph: dict[str, Any],
    node_id: str,
    *,
    protected_nodes: set[str] | None = None,
) -> None:
    """Remove a ``Load...`` node, orphaned autogrow-only unary image transforms, and their links.

    The consuming input has to be optional in ComfyUI (for example one slot of a multi-image
    input); a fixed input left without a link is reported by ComfyUI when the job is queued.
    """
    node = graph.get(node_id)
    if not isinstance(node, dict) or "Load" not in str(node.get("class_type", "")):
        return
    protected = protected_nodes or set()
    to_remove: deque[str] = deque([node_id])
    removed: set[str] = set()
    while to_remove:
        cur_id = to_remove.popleft()
        if cur_id in removed or cur_id not in graph:
            continue
        removed.add(cur_id)
        del graph[cur_id]
        for other_id, other in list(graph.items()):
            if other_id in removed or not isinstance(other, dict):
                continue
            inputs = other.get("inputs")
            if not isinstance(inputs, dict):
                continue
            dropped_fields = [
                n for n, v in inputs.items() if isinstance(v, list) and v[:1] == [cur_id]
            ]
            if not dropped_fields:
                continue
            for name in dropped_fields:
                del inputs[name]
            if (
                other_id not in protected
                and _is_orphaned_unary_image_node(other, dropped_fields)
                and _node_only_feeds_autogrow_slots(graph, other_id, protected_nodes=protected)
            ):
                to_remove.append(other_id)
