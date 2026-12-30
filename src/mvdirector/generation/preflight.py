# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Check, before any still is generated, that the assets it depends on are locked.

A series stays consistent when every character sheet and location plate is approved before the
first generation. A missing asset otherwise shows up as a run of failed or inconsistent stills.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.errors import ConfigError
from mvdirector.models import (
    DEFAULT_MAX_SIMULTANEOUS_MEMBERS,
    MAX_SIMULTANEOUS_MEMBERS,
    AssetKind,
    FaceVisibilityMode,
    Manifest,
    ShotType,
    ascii_fold,
)
from mvdirector.project import Project


@dataclass
class PreflightResult:
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def raise_if_blocked(self) -> None:
        if self.problems:
            raise ConfigError(
                "Assets are not ready for stills:\n- "
                + "\n- ".join(self.problems)
                + "\nFix these, or pass --skip-preflight to continue with fallbacks."
            )


_EXTRA_PROP_BINDING_RE = re.compile(r"^prop_image_([1-9][0-9]*)\Z")


def _accepts_prop_binding(template: WorkflowTemplate | None) -> bool:
    if template is None:
        return False
    if template.accepts("prop_image"):
        return True
    return any(
        _EXTRA_PROP_BINDING_RE.match(name) and int(name.rsplit("_", 1)[1]) >= 2
        for name in template.bindings.inputs
    )


def check_assets(
    project: Project,
    manifest: Manifest,
    templates: dict[str, WorkflowTemplate],
    shot_ids: list[str] | None = None,
    kinds: Sequence[AssetKind] | None = None,
) -> PreflightResult:
    """List what is missing for the selected shots (all shots by default)."""
    result = PreflightResult()
    check_stills = kinds is None or AssetKind.STILL in kinds
    check_videos = kinds is None or AssetKind.VIDEO in kinds
    character, bible = manifest.character, manifest.visual_bible
    shots = [s for s in manifest.shots if shot_ids is None or s.id in shot_ids]
    singer = [s for s in shots if s.type.shows_singer]

    still = templates.get("still")
    lipsync = templates.get("lipsync")
    i2v = templates.get("i2v")
    hero_video = templates.get("hero_video")
    broll_video = templates.get("broll_video")
    draft_video = templates.get("draft_video")
    skin_fix = templates.get("skin_fix")
    plates_image = templates.get("plates_image")
    video_templates = [
        t for t in (lipsync, i2v, hero_video, broll_video, draft_video) if t is not None
    ]
    needs_ref = (
        check_stills
        and (
            (still is None and not video_templates)
            or (still is not None and still.accepts("reference_image"))
        )
    ) or (check_videos and any("reference_image" in t.bindings.required for t in video_templates))
    if len(manifest.characters) > 1:
        used_by_char: dict[str, set[str]] = {}
        for s in singer:
            visible_chars = manifest.visible_characters(s)
            if len(visible_chars) > MAX_SIMULTANEOUS_MEMBERS:
                result.problems.append(
                    f"Shot '{s.id}' lists {len(visible_chars)} simultaneous characters, "
                    f"exceeding the hard ceiling of {MAX_SIMULTANEOUS_MEMBERS} members per frame "
                    f"(up to {DEFAULT_MAX_SIMULTANEOUS_MEMBERS} recommended for fast, rock-solid "
                    "identity and room for set plate + props). For larger collectives, cut "
                    "between solos, duets, and 3-5 person subgroups."
                )
            for cid, _char, state_id in visible_chars:
                if cid:
                    used_by_char.setdefault(cid, set())
                    if state_id:
                        used_by_char[cid].add(state_id)
        for char_id, char in manifest.characters.items():
            if char_id not in used_by_char:
                continue
            if needs_ref:
                if char.default_reference is None:
                    result.problems.append(
                        f"No reference sheet is locked for '{char_id}'. Run `mvd reference "
                        f"generate --character {char_id}`, then `mvd reference lock <image> "
                        f"--character {char_id}`."
                    )
                for state in char.states_without_reference(used_by_char[char_id]):
                    result.problems.append(
                        f"No reference sheet for '{char_id}' wardrobe state '{state}'. Run "
                        f"`mvd reference generate --character {char_id} --state {state}`, then "
                        f"`mvd reference lock <image> --character {char_id} --state {state}`."
                    )
            for key, reference in char.references.items():
                for path in [reference.sheet, *reference.panels.values()]:
                    if path and not project.path(path).is_file():
                        result.problems.append(
                            f"Reference file for '{char_id}:{key}' is missing: {path}"
                        )
    else:
        if singer and needs_ref:
            if character.default_reference is None:
                result.problems.append(
                    "No reference sheet is locked. Run `mvd reference generate`, then "
                    "`mvd reference lock <image>`."
                )
            used = {s.wardrobe for s in singer if s.wardrobe}
            for state in character.states_without_reference(used):
                result.problems.append(
                    f"No reference sheet for wardrobe state '{state}'. Run `mvd reference generate "
                    f"--state {state}`, then `mvd reference lock <image> --state {state}`."
                )
        if singer:
            for key, reference in character.references.items():
                for path in [reference.sheet, *reference.panels.values()]:
                    if path and not project.path(path).is_file():
                        result.problems.append(f"Reference file for '{key}' is missing: {path}")
    active_plate_candidates = (still, *video_templates) if check_stills else tuple(video_templates)
    plate_templates = [
        t for t in active_plate_candidates if t is not None and t.accepts("set_image")
    ]
    if check_stills and still is not None and still.accepts("set_image"):
        for name in sorted({s.setting for s in singer if s.setting}):
            scene = bible.find_set(name)
            if scene is None:
                continue
            if not scene.plate and not scene.panels:
                result.problems.append(
                    f"No plate for set '{scene.name}'. Run `mvd plates generate --set "
                    f'"{scene.name}"`, then `mvd plates lock <image> --set "{scene.name}"`.'
                )
            else:
                for path in [scene.plate, scene.sheet, *scene.panels.values()]:
                    if path and not project.path(path).is_file():
                        result.problems.append(
                            f"Plate file for set '{scene.name}' is missing: {path}"
                        )
    elif plate_templates:
        require_video_plate = check_videos and any(
            "set_image" in t.bindings.required for t in video_templates
        )
        for name in sorted({s.setting for s in shots if s.setting}):
            scene = bible.find_set(name)
            if scene is None:
                continue
            if require_video_plate and not scene.plate and not scene.panels:
                result.problems.append(
                    f"No plate for set '{scene.name}'. Run `mvd plates generate --set "
                    f'"{scene.name}"`, then `mvd plates lock <image> --set "{scene.name}"`.'
                )
            else:
                for path in [scene.plate, scene.sheet, *scene.panels.values()]:
                    if path and not project.path(path).is_file():
                        result.problems.append(
                            f"Plate file for set '{scene.name}' is missing: {path}"
                        )
    elif check_stills:
        plated = [s.name for s in bible.settings if s.plate or s.panels]
        if plated:
            result.warnings.append(
                f"Plates are locked for {', '.join(plated)}, but the 'still' workflow has no "
                "'set_image' binding, so they will not be used."
            )
    if check_stills or plate_templates:
        for s in shots:
            if s.plate_angle and s.setting:
                scene = bible.find_set(s.setting)
                if scene is not None and scene.panels:
                    panel_rel = scene.panels.get(s.plate_angle)
                    if not panel_rel or not project.path(panel_rel).is_file():
                        result.problems.append(
                            f"Turnaround plate angle '{s.plate_angle}' for shot '{s.id}' in set "
                            f"'{scene.name}' is missing."
                        )
    t2i = templates.get("t2i")
    if check_stills:
        for s in shots:
            if not s.sketch_image:
                continue
            if not project.path(s.sketch_image).is_file():
                result.problems.append(f"Sketch image for '{s.id}' is missing: {s.sketch_image}")
                continue
            tpl = still if s.type.shows_singer else t2i
            if tpl is not None and not (
                tpl.accepts("sketch_image")
                or (not s.type.shows_singer and tpl.accepts("reference_image"))
                or any(tpl.accepts(f"reference_image_{n}") for n in range(2, 11))
                or s.sketch_guidance.strip()
            ):
                result.warnings.append(
                    f"Shot '{s.id}' has sketch_image ({s.sketch_image}), but workflow '{tpl.name}' "
                    "has no sketch_image or extra reference_image slot and no sketch_guidance text."
                )
        prop_queries = [
            q
            for s in shots
            if s.props
            for q in s.props
            if _accepts_prop_binding(still if s.type.shows_singer else t2i)
        ]
        if prop_queries:
            for prop in bible.resolve_props(prop_queries):
                if not prop.plate:
                    result.problems.append(
                        f"No sheet locked for prop '{prop.name}'. Run `mvd props generate --prop "
                        f'"{prop.id}"`, then `mvd props lock <image> --prop "{prop.id}"`.'
                    )
                elif not project.path(prop.plate).is_file():
                    result.problems.append(f"Prop sheet for '{prop.name}' is missing: {prop.plate}")
        else:
            locked_props = [p.name for p in bible.props if p.plate]
            prop_bound = any(_accepts_prop_binding(t) for t in (still, t2i))
            if locked_props and not prop_bound:
                result.warnings.append(
                    f"Prop sheets are locked for {', '.join(locked_props)}, but the workflow has "
                    "no 'prop_image' binding, so they will not be used."
                )

    optional_workflows: tuple[tuple[str, WorkflowTemplate | None], ...] = (
        ("hero_video", hero_video),
        ("broll_video", broll_video),
        ("draft_video", draft_video),
        ("skin_fix", skin_fix),
        ("plates_image", plates_image),
    )
    for wf_name, tpl in optional_workflows:
        if tpl is None:
            continue
        for problem in tpl.problems():
            result.problems.append(f"Optional workflow '{wf_name}' has a binding error: {problem}")

    has_lipsync = any(s.type is ShotType.LIPSYNC for s in shots)
    if check_videos:
        for wf_name, tpl in (("hero_video", hero_video), ("draft_video", draft_video)):
            if (
                tpl is not None
                and has_lipsync
                and not (tpl.accepts("audio") or tpl.accepts("audio_video"))
            ):
                result.warnings.append(
                    f"Optional workflow '{wf_name}' has no 'audio' or 'audio_video' binding, "
                    "so lip-sync singing shots will fall back to 'lipsync'."
                )
        if broll_video is not None and not (
            broll_video.accepts("image") or broll_video.accepts("positive_prompt")
        ):
            result.warnings.append(
                "Optional workflow 'broll_video' has neither an 'image' nor a 'positive_prompt' "
                "binding."
            )
        non_frontal_faces = frozenset(
            {
                FaceVisibilityMode.REAR,
                FaceVisibilityMode.SILHOUETTE,
                FaceVisibilityMode.OBSCURED,
                FaceVisibilityMode.HANDS_DETAIL,
                FaceVisibilityMode.NONE,
            }
        )
        lipsync_framings = set(project.config.qc.video.lipsync_framings)
        for s in shots:
            if s.type is not ShotType.LIPSYNC:
                continue
            if len(manifest.characters) > 1 and not s.characters and not s.character:
                result.warnings.append(
                    f"Lip-sync shot '{s.id}' has no assigned character binding; video generation "
                    "will fall back to the primary roster member."
                )
            if lipsync_framings and s.framing not in lipsync_framings:
                result.warnings.append(
                    f"Lip-sync shot '{s.id}' uses '{s.framing.value}' framing, which is outside "
                    "measurable lip-sync framings."
                )
            if s.spec is not None and s.spec.face_visibility in non_frontal_faces:
                result.warnings.append(
                    f"Lip-sync shot '{s.id}' has face_visibility='{s.spec.face_visibility.value}', "
                    "which obscures the singing mouth."
                )
    if check_stills:
        if skin_fix is not None and not skin_fix.accepts("image"):
            result.warnings.append(
                "Optional workflow 'skin_fix' has no 'image' binding, so approved stills cannot be "
                "refined by it."
            )
        if project.config.skin_fix.enabled and skin_fix is None:
            result.warnings.append(
                "skin_fix.enabled is true, but no 'skin_fix' workflow is loaded; the skin-fix pass "
                "will be skipped."
            )
    if plates_image is not None and not plates_image.accepts("positive_prompt"):
        result.warnings.append("Optional workflow 'plates_image' has no 'positive_prompt' binding.")
    return result


# ------------------------------------------------------------------------- reference coverage lint

_WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")
_LEADING_ARTICLE_RE = re.compile(r"^(?:a|an|the)\s+")
_SINGULAR_KEEP = frozenset({"lens", "series", "species"})


@dataclass(frozen=True)
class CoverageFinding:
    noun: str
    count: int
    sections: list[str]
    shot_ids: list[str]
    suggested_command: str
    entity_kind: Literal["prop", "set", "character"] = "prop"
    declared: bool = False
    locked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _singularize(word: str) -> str:
    if len(word) <= 3 or word in _SINGULAR_KEEP or not (word[-1].isalpha() and word[-2].isalpha()):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "zes", "sses")) and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _normalize_phrase(text: str) -> str:
    folded = ascii_fold(text).lower()
    words = _WORD_RE.findall(folded)
    if not words:
        return ""
    return " ".join(_singularize(w) for w in words)


def _normalize_object_label(raw: str) -> str:
    cleaned = raw.replace("_", " ").strip()
    if not cleaned:
        return ""
    folded = _LEADING_ARTICLE_RE.sub("", ascii_fold(cleaned).lower().strip())
    norm = _normalize_phrase(folded)
    return norm if len(norm) >= 2 else ""


def _clean_display_label(raw: str) -> str:
    return "".join(ch for ch in raw if ord(ch) >= 32 and ord(ch) != 127).strip()


def _safe_prop_slug(noun: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_fold(noun).lower()).strip("_")
    return slug or "prop"


@dataclass
class _DeclaredEntity:
    kind: Literal["prop", "set", "character"]
    key: str
    display_name: str
    aliases: set[str]
    raw_keys: set[str]
    alias_words: set[str]
    coverage_texts: tuple[str, ...]
    coverage_words: set[str]
    locked: bool
    suggested_command: str


@dataclass
class _NormalizedShot:
    shot_id: str
    section: str
    setting: str
    props: list[str]
    prop_focus: list[str]
    focal_objects: list[str]
    characters: list[str]
    text: str
    still_override: str = ""
    spec_still_scene: str = ""


def _as_dict_list(value: Any) -> list[Mapping[str, Any]]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [item for item in value if isinstance(item, Mapping)]
    return []


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [item.strip() for item in value if isinstance(item, str) and item.strip()]
    return []


def _opt_str(mapping: Mapping[str, Any] | Any, key: str) -> str:
    if not isinstance(mapping, Mapping):
        return ""
    val = mapping.get(key)
    return val.strip() if isinstance(val, str) else ""


def _build_entity_coverage(
    parts: Sequence[str],
    aliases: set[str],
) -> tuple[set[str], tuple[str, ...], set[str]]:
    alias_words = {word for alias in aliases for word in alias.split()}
    seen_texts: set[str] = set()
    coverage_texts: list[str] = []
    coverage_words: set[str] = set(alias_words)
    for raw in (*aliases, *parts):
        if not raw:
            continue
        norm = _normalize_phrase(raw.replace("_", " "))
        if not norm:
            continue
        padded = f" {norm} "
        if padded not in seen_texts:
            seen_texts.add(padded)
            coverage_texts.append(padded)
            coverage_words.update(norm.split())
    return alias_words, tuple(coverage_texts), coverage_words


def _object_matches_entity(norm_obj: str, entity: _DeclaredEntity) -> bool:
    if norm_obj in entity.aliases:
        return True
    padded = f" {norm_obj} "
    if any(padded in text for text in entity.coverage_texts):
        return True
    if " " in norm_obj:
        words = norm_obj.split()
        if words[-1] in entity.alias_words and all(w in entity.coverage_words for w in words):
            return True
    return False


def _extract_inputs(
    manifest: Manifest | Mapping[str, Any],
) -> tuple[list[_NormalizedShot], list[_DeclaredEntity]]:
    entities: list[_DeclaredEntity] = []
    shots_out: list[_NormalizedShot] = []

    if isinstance(manifest, Manifest):
        chars = (
            dict(manifest.characters)
            if manifest.characters
            else (
                {"lead": manifest.character}
                if manifest.character.name or manifest.character.appearance
                else {}
            )
        )
        single_unnamed = not manifest.characters
        for cid, char in chars.items():
            locked = char.default_reference is not None or any(
                bool(ref.sheet or ref.panels) for ref in char.references.values()
            )
            role_aliases = _as_str_list(getattr(char, "role_aliases", ()))
            aliases = {
                norm
                for v in (cid.replace("_", " "), char.name, *role_aliases)
                if v and (norm := _normalize_phrase(v))
            }
            raw_keys = {v.strip().casefold() for v in (cid, char.name) if v and v.strip()}
            desc_parts = [
                char.name,
                char.appearance,
                char.all_invariants,
                *(
                    part
                    for w in char.wardrobe
                    for part in (w.id, w.description, *w.accessories)
                    if part
                ),
            ]
            alias_words, coverage_texts, coverage_words = _build_entity_coverage(
                desc_parts, aliases
            )
            cmd = (
                "mvd reference generate"
                if single_unnamed
                else f"mvd reference generate --character {shlex.quote(cid)}"
            )
            entities.append(
                _DeclaredEntity(
                    kind="character",
                    key=cid,
                    display_name=char.name or cid,
                    aliases=aliases,
                    raw_keys=raw_keys,
                    alias_words=alias_words,
                    coverage_texts=coverage_texts,
                    coverage_words=coverage_words,
                    locked=locked,
                    suggested_command=cmd,
                )
            )
        for scene in manifest.visual_bible.settings:
            locked = bool(scene.plate or scene.panels)
            aliases = {_normalize_phrase(scene.name)} - {""}
            raw_keys = {scene.name.strip().casefold()} - {""}
            desc_parts = [scene.name, scene.description, *(scene.set_dressing or ())]
            alias_words, coverage_texts, coverage_words = _build_entity_coverage(
                desc_parts, aliases
            )
            entities.append(
                _DeclaredEntity(
                    kind="set",
                    key=scene.name,
                    display_name=scene.name,
                    aliases=aliases,
                    raw_keys=raw_keys,
                    alias_words=alias_words,
                    coverage_texts=coverage_texts,
                    coverage_words=coverage_words,
                    locked=locked,
                    suggested_command=f"mvd plates generate --set {shlex.quote(scene.name)}",
                )
            )
        for prop in manifest.visual_bible.props:
            locked = bool(prop.plate)
            aliases = {
                norm
                for v in (prop.id.replace("_", " "), prop.name)
                if v and (norm := _normalize_phrase(v))
            }
            raw_keys = {v.strip().casefold() for v in (prop.id, prop.name) if v and v.strip()}
            alias_words, coverage_texts, coverage_words = _build_entity_coverage(
                [prop.name, prop.description], aliases
            )
            entities.append(
                _DeclaredEntity(
                    kind="prop",
                    key=prop.id,
                    display_name=prop.name,
                    aliases=aliases,
                    raw_keys=raw_keys,
                    alias_words=alias_words,
                    coverage_texts=coverage_texts,
                    coverage_words=coverage_words,
                    locked=locked,
                    suggested_command=f"mvd props generate --prop {shlex.quote(prop.id)}",
                )
            )
        for shot in manifest.shots:
            still_override = (shot.still.prompt_override or "").strip()
            spec = shot.spec
            still_parts = [
                still_override or shot.still_prompt,
                shot.sketch_guidance,
            ]
            text_parts = [
                *still_parts,
                shot.video.prompt_override or shot.motion_prompt,
                shot.previz_mapping,
            ]
            char_ids = list(shot.characters)
            if shot.character and shot.character not in char_ids:
                char_ids.insert(0, shot.character)
            shots_out.append(
                _NormalizedShot(
                    shot_id=shot.id,
                    section=(shot.section or "").strip(),
                    setting=shot.setting.strip(),
                    props=list(shot.props),
                    prop_focus=list(spec.prop_focus) if spec is not None else [],
                    focal_objects=list(spec.focal_objects) if spec is not None else [],
                    characters=char_ids,
                    text="\n".join(p for p in text_parts if p),
                    still_override=still_override,
                    spec_still_scene=(spec.still_scene or "").strip() if spec is not None else "",
                )
            )
        return shots_out, entities

    # Mapping[str, Any] adapter (compatible with shot_lint.py dicts)
    raw_chars = manifest.get("characters")
    char_items: list[tuple[str, Mapping[str, Any], bool]] = []
    if isinstance(raw_chars, Mapping) and raw_chars:
        for cid, cdata in raw_chars.items():
            if isinstance(cdata, Mapping):
                char_items.append((str(cid), cdata, False))
    elif isinstance(raw_chars, Sequence) and not isinstance(raw_chars, (str, bytes)):
        for cdata in raw_chars:
            if isinstance(cdata, Mapping):
                cid = str(cdata.get("id") or cdata.get("name") or "character")
                char_items.append((cid, cdata, False))
    elif isinstance(manifest.get("character"), Mapping):
        cdata = manifest["character"]
        if cdata.get("name") or cdata.get("appearance"):
            char_items.append(("lead", cdata, True))

    for cid, cdata, single_unnamed in char_items:
        refs = cdata.get("references")
        locked = False
        if isinstance(refs, Mapping):
            locked = any(
                isinstance(r, Mapping) and bool(r.get("sheet") or r.get("panels"))
                for r in refs.values()
            )
        cname = _opt_str(cdata, "name")
        role_aliases = _as_str_list(cdata.get("role_aliases"))
        aliases = {
            norm
            for v in (cid.replace("_", " "), cname, *role_aliases)
            if v and (norm := _normalize_phrase(v))
        }
        raw_keys = {v.strip().casefold() for v in (cid, cname) if v and v.strip()}
        wardrobe_parts: list[str] = []
        for w in _as_dict_list(cdata.get("wardrobe")):
            for field_name in ("id", "name", "description"):
                val = _opt_str(w, field_name)
                if val:
                    wardrobe_parts.append(val)
            wardrobe_parts.extend(_as_str_list(w.get("accessories")))
        desc_parts = [
            cname,
            _opt_str(cdata, "appearance"),
            _opt_str(cdata, "invariants"),
            *wardrobe_parts,
        ]
        alias_words, coverage_texts, coverage_words = _build_entity_coverage(desc_parts, aliases)
        cmd = (
            "mvd reference generate"
            if single_unnamed
            else f"mvd reference generate --character {shlex.quote(cid)}"
        )
        entities.append(
            _DeclaredEntity(
                kind="character",
                key=cid,
                display_name=cname or cid,
                aliases=aliases,
                raw_keys=raw_keys,
                alias_words=alias_words,
                coverage_texts=coverage_texts,
                coverage_words=coverage_words,
                locked=locked,
                suggested_command=cmd,
            )
        )

    vb = manifest.get("visual_bible")
    vb_map = vb if isinstance(vb, Mapping) else {}
    for sdata in _as_dict_list(vb_map.get("settings")):
        sname = _opt_str(sdata, "name")
        if not sname:
            continue
        locked = bool(sdata.get("plate") or sdata.get("panels"))
        aliases = {_normalize_phrase(sname)} - {""}
        raw_keys = {sname.casefold()}
        dressing_items = _as_str_list(sdata.get("set_dressing"))
        sdesc = _opt_str(sdata, "description")
        alias_words, coverage_texts, coverage_words = _build_entity_coverage(
            [sname, sdesc, *dressing_items], aliases
        )
        entities.append(
            _DeclaredEntity(
                kind="set",
                key=sname,
                display_name=sname,
                aliases=aliases,
                raw_keys=raw_keys,
                alias_words=alias_words,
                coverage_texts=coverage_texts,
                coverage_words=coverage_words,
                locked=locked,
                suggested_command=f"mvd plates generate --set {shlex.quote(sname)}",
            )
        )
    for pdata in _as_dict_list(vb_map.get("props")):
        pid = _opt_str(pdata, "id")
        pname = _opt_str(pdata, "name")
        pid = pid or pname
        pname = pname or pid
        if not pid and not pname:
            continue
        locked = bool(pdata.get("plate"))
        aliases = {
            norm for v in (pid.replace("_", " "), pname) if v and (norm := _normalize_phrase(v))
        }
        raw_keys = {v.casefold() for v in (pid, pname) if v}
        pdesc = _opt_str(pdata, "description")
        alias_words, coverage_texts, coverage_words = _build_entity_coverage(
            [pname, pdesc], aliases
        )
        entities.append(
            _DeclaredEntity(
                kind="prop",
                key=pid,
                display_name=pname,
                aliases=aliases,
                raw_keys=raw_keys,
                alias_words=alias_words,
                coverage_texts=coverage_texts,
                coverage_words=coverage_words,
                locked=locked,
                suggested_command=f"mvd props generate --prop {shlex.quote(pid)}",
            )
        )

    for idx, sdata in enumerate(_as_dict_list(manifest.get("shots")), start=1):
        sid = _opt_str(sdata, "id") or f"s{idx:03d}"
        still_obj = sdata.get("still")
        video_obj = sdata.get("video")
        spec_obj = sdata.get("spec")
        spec_map = spec_obj if isinstance(spec_obj, Mapping) else {}
        still_override = _opt_str(still_obj, "prompt_override")
        video_override = _opt_str(video_obj, "prompt_override")
        spec_still_scene = _opt_str(spec_map, "still_scene")
        still_parts = [
            still_override or _opt_str(sdata, "still_prompt"),
            _opt_str(sdata, "description"),
            _opt_str(sdata, "sketch_guidance"),
            _opt_str(sdata, "prompt"),
        ]
        text_parts = [
            *still_parts,
            video_override or _opt_str(sdata, "motion_prompt"),
            _opt_str(sdata, "continuity_note"),
            _opt_str(sdata, "previz_mapping"),
        ]
        prop_list = _as_str_list(sdata.get("props"))
        prop_focus = _as_str_list(spec_map.get("prop_focus"))
        focal_objects = [
            *_as_str_list(spec_map.get("focal_objects")),
            *_as_str_list(sdata.get("focal_objects")),
        ]
        char_list = _as_str_list(sdata.get("characters"))
        primary_char = _opt_str(sdata, "character")
        if primary_char and primary_char not in char_list:
            char_list.insert(0, primary_char)
        shots_out.append(
            _NormalizedShot(
                shot_id=sid,
                section=_opt_str(sdata, "section"),
                setting=_opt_str(sdata, "setting"),
                props=prop_list,
                prop_focus=prop_focus,
                focal_objects=focal_objects,
                characters=char_list,
                text="\n".join(p for p in text_parts if p),
                still_override=still_override,
                spec_still_scene=spec_still_scene,
            )
        )
    return shots_out, entities


def lint_reference_coverage(
    manifest: Manifest | Mapping[str, Any],
    *,
    min_shots: int = 3,
    min_sections: int = 2,
    undeclared_min_shots: int = 3,
    undeclared_min_sections: int = 3,
) -> list[CoverageFinding]:
    """Flag recurring objects, places, or performers lacking a locked visual reference.

    Zero-LLM deterministic check over structured shot bindings (``ShotSpec.focal_objects``,
    ``shot.props``, ``shot.setting``, ``shot.characters``) and declared ``visual_bible``
    metadata, reported with shot IDs and a suggested ``mvd props`` / ``mvd plates`` command.

    A declared-but-unlocked character, set, or prop is reported once it appears in at least
    ``min_shots`` shots *or* across at least ``min_sections`` distinct song sections. An
    undeclared recurring object (from ``ShotSpec.focal_objects`` or undeclared ``shot.props``)
    or undeclared ``shot.setting`` must recur across at least ``undeclared_min_shots`` shots
    *and* at least ``undeclared_min_sections`` distinct sections.
    """
    for name, value in (
        ("min_shots", min_shots),
        ("min_sections", min_sections),
        ("undeclared_min_shots", undeclared_min_shots),
        ("undeclared_min_sections", undeclared_min_sections),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigError(f"{name} must be a positive integer, got {value!r}.")

    shots, entities = _extract_inputs(manifest)
    if not shots:
        return []

    unlocked_entities = [entity for entity in entities if not entity.locked]
    declared_set_aliases: set[str] = {
        alias for entity in entities if entity.kind == "set" for alias in entity.aliases
    }
    declared_set_raw_keys: set[str] = {
        rk for entity in entities if entity.kind == "set" for rk in entity.raw_keys
    }

    entity_shots: dict[tuple[str, str], list[str]] = {}
    entity_sections: dict[tuple[str, str], list[str]] = {}
    undeclared_prop_shots: dict[str, list[str]] = {}
    undeclared_prop_sections: dict[str, list[str]] = {}
    undeclared_set_shots: dict[str, list[str]] = {}
    undeclared_set_sections: dict[str, list[str]] = {}
    undeclared_set_display: dict[str, str] = {}

    def _record(
        bucket_shots: dict[Any, list[str]],
        bucket_sections: dict[Any, list[str]],
        key: Any,
        shot_id: str,
        section: str,
    ) -> None:
        slist = bucket_shots.setdefault(key, [])
        if shot_id not in slist:
            slist.append(shot_id)
        if section:
            seclist = bucket_sections.setdefault(key, [])
            if section not in seclist:
                seclist.append(section)

    for shot in shots:
        norm_text = _normalize_phrase(shot.text)
        padded_norm_text = f" {norm_text} " if norm_text else ""
        explicit_prop_raw = {
            p.strip().casefold() for p in (*shot.props, *shot.prop_focus) if p.strip()
        }
        norm_prop_refs = {
            norm for p in (*shot.props, *shot.prop_focus) if (norm := _normalize_object_label(p))
        }
        norm_setting = _normalize_phrase(shot.setting)
        raw_setting_key = shot.setting.strip().casefold()
        norm_char_refs = {
            norm for c in shot.characters if (norm := _normalize_phrase(c.replace("_", " ")))
        }
        raw_char_keys = {c.strip().casefold() for c in shot.characters if c.strip()}

        # Guard ShotSpec.focal_objects against stale still.prompt_override edits: when the user
        # replaced the still prompt with different text, keep a focal object only if it (or its
        # head word) still appears in the override text. Explicit shot.props always remain active.
        override_norm = _normalize_phrase(shot.still_override) if shot.still_override else ""
        spec_scene_norm = _normalize_phrase(shot.spec_still_scene) if shot.spec_still_scene else ""
        override_stale = bool(override_norm and override_norm != spec_scene_norm)
        padded_override = f" {override_norm} " if override_stale else ""

        active_focal_objs: set[str] = set()
        for raw_obj in shot.focal_objects:
            norm_obj = _normalize_object_label(raw_obj)
            if not norm_obj:
                continue
            if override_stale:
                head = norm_obj.rsplit(" ", 1)[-1]
                if f" {norm_obj} " not in padded_override and not (
                    len(head) >= 3 and f" {head} " in padded_override
                ):
                    continue
            active_focal_objs.add(norm_obj)

        for entity in unlocked_entities:
            ekey = (entity.kind, entity.key)
            explicitly_referenced = (
                (
                    entity.kind == "prop"
                    and (
                        bool(explicit_prop_raw & entity.raw_keys)
                        or bool(norm_prop_refs & entity.aliases)
                        or any(_object_matches_entity(obj, entity) for obj in active_focal_objs)
                    )
                )
                or (
                    entity.kind == "set"
                    and (
                        (bool(raw_setting_key) and raw_setting_key in entity.raw_keys)
                        or (bool(norm_setting) and norm_setting in entity.aliases)
                    )
                )
                or (
                    entity.kind == "character"
                    and (
                        bool(raw_char_keys & entity.raw_keys)
                        or bool(norm_char_refs & entity.aliases)
                    )
                )
            )
            mentioned_in_text = any(
                f" {alias} " in padded_norm_text for alias in entity.aliases if len(alias) >= 3
            )
            if explicitly_referenced or mentioned_in_text:
                _record(entity_shots, entity_sections, ekey, shot.shot_id, shot.section)

        if (
            norm_setting
            and norm_setting not in declared_set_aliases
            and raw_setting_key not in declared_set_raw_keys
        ):
            clean_set = _clean_display_label(shot.setting) or norm_setting
            undeclared_set_display.setdefault(norm_setting, clean_set)
            _record(
                undeclared_set_shots,
                undeclared_set_sections,
                norm_setting,
                shot.shot_id,
                shot.section,
            )

        for cand in active_focal_objs | norm_prop_refs:
            if any(_object_matches_entity(cand, entity) for entity in entities):
                continue
            _record(
                undeclared_prop_shots,
                undeclared_prop_sections,
                cand,
                shot.shot_id,
                shot.section,
            )

    findings: list[CoverageFinding] = []
    for entity in unlocked_entities:
        ekey = (entity.kind, entity.key)
        sids = entity_shots.get(ekey, [])
        secs = entity_sections.get(ekey, [])
        if len(sids) >= min_shots or len(secs) >= min_sections:
            findings.append(
                CoverageFinding(
                    noun=entity.display_name,
                    count=len(sids),
                    sections=secs,
                    shot_ids=sids,
                    suggested_command=entity.suggested_command,
                    entity_kind=entity.kind,
                    declared=True,
                    locked=False,
                )
            )

    qualifying_sets = {
        norm_set: sids
        for norm_set, sids in undeclared_set_shots.items()
        if len(sids) >= undeclared_min_shots
        and len(undeclared_set_sections.get(norm_set, [])) >= undeclared_min_sections
    }
    for norm_set, sids in qualifying_sets.items():
        display_set = undeclared_set_display.get(norm_set, norm_set)
        findings.append(
            CoverageFinding(
                noun=display_set,
                count=len(sids),
                sections=undeclared_set_sections.get(norm_set, []),
                shot_ids=sids,
                suggested_command=f"mvd plates generate --set {shlex.quote(display_set)}",
                entity_kind="set",
                declared=False,
                locked=False,
            )
        )

    qualifying_props = {
        cand: sids
        for cand, sids in undeclared_prop_shots.items()
        if len(sids) >= undeclared_min_shots
        and len(undeclared_prop_sections.get(cand, [])) >= undeclared_min_sections
    }
    # Suppress redundant single-word head nouns when a multi-word object covers a superset of
    # the same shots (e.g. "brass lantern" suppresses redundant "lantern"), and avoid duplicating
    # a qualifying undeclared set already reported above.
    suppressed_props: set[str] = set()
    for cand, sids in qualifying_props.items():
        set_sids = qualifying_sets.get(cand)
        if set_sids is not None and set(sids) <= set(set_sids):
            suppressed_props.add(cand)
            continue
        if " " not in cand:
            continue
        head = cand.rsplit(" ", 1)[-1]
        head_sids = qualifying_props.get(head)
        if head_sids is not None and set(head_sids) <= set(sids):
            suppressed_props.add(head)

    for cand, sids in qualifying_props.items():
        if cand in suppressed_props:
            continue
        findings.append(
            CoverageFinding(
                noun=cand,
                count=len(sids),
                sections=undeclared_prop_sections.get(cand, []),
                shot_ids=sids,
                suggested_command=f"mvd props generate --prop {shlex.quote(_safe_prop_slug(cand))}",
                entity_kind="prop",
                declared=False,
                locked=False,
            )
        )

    findings.sort(key=lambda f: (-f.count, -len(f.sections), f.noun))
    return findings
