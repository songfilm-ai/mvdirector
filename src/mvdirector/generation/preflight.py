# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Check, before any still is generated, that the assets it depends on are locked.

A series stays consistent when every character sheet and location plate is approved before the
first generation. A missing asset otherwise shows up as a run of failed or inconsistent stills.
"""

from __future__ import annotations

import hashlib
import re
import shlex
import unicodedata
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
    has_safe_silent_listener_staging,
    sanitize_prompt_text,
)
from mvdirector.project import Project


@dataclass(frozen=True)
class ListenerBleedWarning:
    """Pre-render warning for a multi-person solo-singer LIPSYNC shot with frontal listener risk."""

    shot_id: str
    active_singer: str
    silent_listeners: tuple[str, ...]
    framing: str
    section: str
    message: str
    fix_guidance: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot_id": self.shot_id,
            "active_singer": self.active_singer,
            "silent_listeners": list(self.silent_listeners),
            "framing": self.framing,
            "section": self.section,
            "message": self.message,
            "fix_guidance": self.fix_guidance,
        }


def check_solo_lipsync_listener_bleed_risk(
    manifest: Manifest,
    shot_ids: Sequence[str] | None = None,
) -> list[ListenerBleedWarning]:
    """Flag multi-person solo-singer ``LIPSYNC`` shots lacking safe silent-listener staging.

    Audio-driven lip-sync models animate every frontal face in frame. Any ``LIPSYNC`` shot with
    1 active singer and 1+ additional visible cast members (including shots switched manually
    from ``PERFORMANCE`` to ``LIPSYNC``) is flagged unless the silent listener(s) are staged away
    from frontal camera view (over-the-shoulder on a 2-person shot, back turned, soft profile, or
    out-of-focus background).
    """
    if len(manifest.characters) < 2:
        return []
    allowed_ids = set(shot_ids) if shot_ids is not None else None
    warnings: list[ListenerBleedWarning] = []
    for shot in manifest.shots:
        if allowed_ids is not None and shot.id not in allowed_ids:
            continue
        if shot.type is not ShotType.LIPSYNC or shot.lock_mouth:
            continue
        visible = manifest.visible_characters(shot)
        visible_ids = [cid for cid, _char, _state in visible if cid]
        if len(visible_ids) <= 1:
            continue
        singing = manifest.singing_characters(shot)
        singer_ids = [cid for cid, _char, _state in singing if cid]
        if len(singer_ids) != 1:
            continue
        active_singer = singer_ids[0]
        silent_listeners = tuple(cid for cid in visible_ids if cid != active_singer)
        if not silent_listeners:
            continue
        if has_safe_silent_listener_staging(shot, silent_listener_count=len(silent_listeners)):
            continue
        singer_name = manifest.characters[active_singer].name or active_singer
        listener_names = ", ".join(manifest.characters[cid].name or cid for cid in silent_listeners)
        if len(silent_listeners) == 1:
            fix_guidance = (
                f"Frame '{shot.id}' as a solo single on {singer_name}, stage {listener_names} "
                "turned away / in soft profile / over-the-shoulder, switch to PERFORMANCE, or add "
                f"{listener_names} to shot.singers if singing together."
            )
        else:
            fix_guidance = (
                f"Frame '{shot.id}' as a solo single on {singer_name}, turn silent listeners "
                f"({listener_names}) away / in soft profile / out-of-focus background, switch to "
                "PERFORMANCE, or add co-singers to shot.singers if singing together."
            )
        message = (
            f"Lip-sync shot '{shot.id}' features solo singer {singer_name} with visible silent "
            f"listener(s) ({listener_names}) without safe listener staging; frontal listener "
            f"faces risk audio lip-sync bleed. {fix_guidance}"
        )
        warnings.append(
            ListenerBleedWarning(
                shot_id=shot.id,
                active_singer=active_singer,
                silent_listeners=silent_listeners,
                framing=shot.framing.value,
                section=shot.section or "",
                message=message,
                fix_guidance=fix_guidance,
            )
        )
    return warnings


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
    if check_stills or check_videos:
        for bleed_warning in check_solo_lipsync_listener_bleed_risk(manifest, shot_ids=shot_ids):
            result.warnings.append(bleed_warning.message)
    return result


# ------------------------------------------------------------------------- reference coverage lint

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_LEADING_ARTICLE_RE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)
_ANSI_CSI_RE = re.compile(r"(?:\x1b\[|\x9b)[0-9;?]*[ -/]*[@-~]")
_NEGATION_CLAUSE_RE = re.compile(
    r"\b(?:no|not|without|never|neither|nor|lacking|missing|absent)\b[^,.;:!?()\[\]\n]*",
    re.IGNORECASE,
)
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
    if (
        not word.isascii()
        or len(word) <= 3
        or word in _SINGULAR_KEEP
        or not (word[-1].isalpha() and word[-2].isalpha())
    ):
        return word
    if word == "lenses":
        return "lens"
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "zes", "sses")) and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is", "as")):
        return word[:-1]
    return word


def _normalize_phrase(text: str) -> str:
    folded = unicodedata.normalize("NFC", ascii_fold(text)).casefold()
    words = _WORD_RE.findall(folded)
    if not words:
        return ""
    return " ".join(_singularize(w) for w in words)


def _clean_display_label(raw: str, *, max_chars: int = 160) -> str:
    stripped = _ANSI_CSI_RE.sub(" ", raw)
    return sanitize_prompt_text(stripped, max_chars=max_chars)


def _strip_negation_clauses(text: str) -> str:
    return _NEGATION_CLAUSE_RE.sub(" ", text)


def _normalize_object_label(raw: str) -> str:
    cleaned = _clean_display_label(raw, max_chars=120).replace("_", " ").replace("-", " ").strip()
    if not cleaned:
        return ""
    stripped = _LEADING_ARTICLE_RE.sub("", cleaned).strip()
    norm = _normalize_phrase(stripped)
    return norm if (len(norm) >= 2 or (norm and not norm.isascii())) else ""


def _display_object_label(raw: str, norm_key: str) -> str:
    cleaned = _clean_display_label(raw, max_chars=80).replace("_", " ").strip()
    cleaned = " ".join(_LEADING_ARTICLE_RE.sub("", cleaned).split())
    if not cleaned or cleaned.isascii():
        return norm_key
    return cleaned


def _safe_prop_slug(noun: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_fold(noun).lower()).strip("_")
    if slug:
        return slug
    digest = hashlib.sha1(noun.encode("utf-8")).hexdigest()[:8]
    return f"prop_{digest}"


@dataclass
class _DeclaredEntity:
    kind: Literal["prop", "set", "character"]
    key: str
    display_name: str
    aliases: set[str]
    raw_keys: set[str]
    alias_words: set[str]
    affirmative_texts: tuple[str, ...]
    affirmative_words: set[str]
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
    shows_singer: bool = True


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
    affirmative_parts: Sequence[str],
    aliases: set[str],
    *,
    strip_negations: bool = False,
) -> tuple[set[str], tuple[str, ...], set[str]]:
    alias_words = {word for alias in aliases for word in alias.split()}
    seen_texts: set[str] = set()
    affirmative_texts: list[str] = []
    affirmative_words: set[str] = set(alias_words)
    for alias in aliases:
        padded_alias = f" {alias} "
        if padded_alias not in seen_texts:
            seen_texts.add(padded_alias)
            affirmative_texts.append(padded_alias)
    for raw in affirmative_parts:
        if not raw:
            continue
        source = _strip_negation_clauses(raw) if strip_negations else raw
        norm = _normalize_phrase(source)
        if not norm:
            continue
        padded = f" {norm} "
        if padded not in seen_texts:
            seen_texts.add(padded)
            affirmative_texts.append(padded)
            affirmative_words.update(norm.split())
    return alias_words, tuple(affirmative_texts), affirmative_words


def _object_matches_entity(norm_obj: str, entity: _DeclaredEntity) -> bool:
    if norm_obj in entity.aliases:
        return True
    if entity.kind == "prop":
        words = norm_obj.split()
        return (
            bool(words)
            and words[-1] in entity.alias_words
            and all(w in entity.affirmative_words for w in words)
        )
    padded = f" {norm_obj} "
    return any(padded in text for text in entity.affirmative_texts)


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
            clean_cid = _clean_display_label(cid) or cid
            clean_cname = _clean_display_label(char.name) if char.name else ""
            locked = char.default_reference is not None or any(
                bool(ref.sheet or ref.panels) for ref in char.references.values()
            )
            role_aliases = _as_str_list(getattr(char, "role_aliases", ()))
            aliases = {
                norm
                for v in (clean_cid, clean_cname, *role_aliases)
                if v and (norm := _normalize_phrase(v))
            }
            raw_keys = {
                v.strip().casefold()
                for v in (cid, clean_cid, char.name, clean_cname)
                if v and v.strip()
            }
            desc_parts = [
                char.appearance,
                char.all_invariants,
                *(
                    part
                    for w in char.wardrobe
                    for part in (w.id, w.description, *w.accessories)
                    if part
                ),
            ]
            alias_words, affirmative_texts, affirmative_words = _build_entity_coverage(
                desc_parts, aliases, strip_negations=True
            )
            cmd = (
                "mvd reference generate"
                if single_unnamed
                else f"mvd reference generate --character {shlex.quote(clean_cid)}"
            )
            entities.append(
                _DeclaredEntity(
                    kind="character",
                    key=clean_cid,
                    display_name=clean_cname or clean_cid,
                    aliases=aliases,
                    raw_keys=raw_keys,
                    alias_words=alias_words,
                    affirmative_texts=affirmative_texts,
                    affirmative_words=affirmative_words,
                    locked=locked,
                    suggested_command=cmd,
                )
            )
        for scene in manifest.visual_bible.settings:
            clean_sname = _clean_display_label(scene.name)
            if not clean_sname:
                continue
            locked = bool(scene.plate or scene.panels)
            aliases = {_normalize_phrase(clean_sname)} - {""}
            raw_keys = {v.strip().casefold() for v in (scene.name, clean_sname) if v and v.strip()}
            # Scope set object coverage strictly to aliases + explicit set_dressing items.
            alias_words, affirmative_texts, affirmative_words = _build_entity_coverage(
                list(scene.set_dressing or ()), aliases
            )
            entities.append(
                _DeclaredEntity(
                    kind="set",
                    key=clean_sname,
                    display_name=clean_sname,
                    aliases=aliases,
                    raw_keys=raw_keys,
                    alias_words=alias_words,
                    affirmative_texts=affirmative_texts,
                    affirmative_words=affirmative_words,
                    locked=locked,
                    suggested_command=f"mvd plates generate --set {shlex.quote(clean_sname)}",
                )
            )
        for prop in manifest.visual_bible.props:
            clean_pid = _clean_display_label(prop.id)
            clean_pname = _clean_display_label(prop.name) or clean_pid
            clean_pid = clean_pid or clean_pname
            if not clean_pid:
                continue
            locked = bool(prop.plate)
            aliases = {
                norm for v in (clean_pid, clean_pname) if v and (norm := _normalize_phrase(v))
            }
            raw_keys = {
                v.strip().casefold()
                for v in (prop.id, prop.name, clean_pid, clean_pname)
                if v and v.strip()
            }
            alias_words, affirmative_texts, affirmative_words = _build_entity_coverage(
                [prop.description], aliases, strip_negations=True
            )
            entities.append(
                _DeclaredEntity(
                    kind="prop",
                    key=clean_pid,
                    display_name=clean_pname,
                    aliases=aliases,
                    raw_keys=raw_keys,
                    alias_words=alias_words,
                    affirmative_texts=affirmative_texts,
                    affirmative_words=affirmative_words,
                    locked=locked,
                    suggested_command=f"mvd props generate --prop {shlex.quote(clean_pid)}",
                )
            )
        for shot in manifest.shots:
            raw_ov = getattr(shot, "raw_override", None)
            raw_still_ov = (
                raw_ov.still.strip()
                if raw_ov is not None
                and bool(getattr(raw_ov, "bypass_structured_render", False))
                and isinstance(getattr(raw_ov, "still", None), str)
                and raw_ov.still.strip()
                else ""
            )
            still_override = raw_still_ov or (shot.still.prompt_override or "").strip()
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
                    shows_singer=bool(shot.type.shows_singer),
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
                cid = _opt_str(cdata, "id") or _opt_str(cdata, "name") or "character"
                char_items.append((cid, cdata, False))
    elif isinstance(manifest.get("character"), Mapping):
        cdata = manifest["character"]
        if cdata.get("name") or cdata.get("appearance"):
            char_items.append(("lead", cdata, True))

    for cid, cdata, single_unnamed in char_items:
        clean_cid = _clean_display_label(cid) or "character"
        refs = cdata.get("references")
        locked = False
        if isinstance(refs, Mapping):
            locked = any(
                isinstance(r, Mapping) and bool(r.get("sheet") or r.get("panels"))
                for r in refs.values()
            )
        raw_cname = _opt_str(cdata, "name")
        clean_cname = _clean_display_label(raw_cname) if raw_cname else ""
        role_aliases = _as_str_list(cdata.get("role_aliases"))
        aliases = {
            norm
            for v in (clean_cid, clean_cname, *role_aliases)
            if v and (norm := _normalize_phrase(v))
        }
        raw_keys = {
            v.strip().casefold()
            for v in (cid, clean_cid, raw_cname, clean_cname)
            if v and v.strip()
        }
        wardrobe_parts: list[str] = []
        for w in _as_dict_list(cdata.get("wardrobe")):
            for field_name in ("id", "name", "description"):
                val = _opt_str(w, field_name)
                if val:
                    wardrobe_parts.append(val)
            wardrobe_parts.extend(_as_str_list(w.get("accessories")))
        desc_parts = [
            _opt_str(cdata, "appearance"),
            _opt_str(cdata, "invariants"),
            *wardrobe_parts,
        ]
        alias_words, affirmative_texts, affirmative_words = _build_entity_coverage(
            desc_parts, aliases, strip_negations=True
        )
        cmd = (
            "mvd reference generate"
            if single_unnamed
            else f"mvd reference generate --character {shlex.quote(clean_cid)}"
        )
        entities.append(
            _DeclaredEntity(
                kind="character",
                key=clean_cid,
                display_name=clean_cname or clean_cid,
                aliases=aliases,
                raw_keys=raw_keys,
                alias_words=alias_words,
                affirmative_texts=affirmative_texts,
                affirmative_words=affirmative_words,
                locked=locked,
                suggested_command=cmd,
            )
        )

    vb = manifest.get("visual_bible")
    vb_map = vb if isinstance(vb, Mapping) else {}
    for sdata in _as_dict_list(vb_map.get("settings")):
        raw_sname = _opt_str(sdata, "name")
        clean_sname = _clean_display_label(raw_sname)
        if not clean_sname:
            continue
        locked = bool(sdata.get("plate") or sdata.get("panels"))
        aliases = {_normalize_phrase(clean_sname)} - {""}
        raw_keys = {v.casefold() for v in (raw_sname, clean_sname) if v}
        dressing_items = _as_str_list(sdata.get("set_dressing"))
        alias_words, affirmative_texts, affirmative_words = _build_entity_coverage(
            dressing_items, aliases
        )
        entities.append(
            _DeclaredEntity(
                kind="set",
                key=clean_sname,
                display_name=clean_sname,
                aliases=aliases,
                raw_keys=raw_keys,
                alias_words=alias_words,
                affirmative_texts=affirmative_texts,
                affirmative_words=affirmative_words,
                locked=locked,
                suggested_command=f"mvd plates generate --set {shlex.quote(clean_sname)}",
            )
        )
    for pdata in _as_dict_list(vb_map.get("props")):
        raw_pid = _opt_str(pdata, "id")
        raw_pname = _opt_str(pdata, "name")
        clean_pid = _clean_display_label(raw_pid)
        clean_pname = _clean_display_label(raw_pname)
        clean_pid = clean_pid or clean_pname
        clean_pname = clean_pname or clean_pid
        if not clean_pid:
            continue
        locked = bool(pdata.get("plate"))
        aliases = {norm for v in (clean_pid, clean_pname) if v and (norm := _normalize_phrase(v))}
        raw_keys = {v.casefold() for v in (raw_pid, raw_pname, clean_pid, clean_pname) if v}
        pdesc = _opt_str(pdata, "description")
        alias_words, affirmative_texts, affirmative_words = _build_entity_coverage(
            [pdesc], aliases, strip_negations=True
        )
        entities.append(
            _DeclaredEntity(
                kind="prop",
                key=clean_pid,
                display_name=clean_pname,
                aliases=aliases,
                raw_keys=raw_keys,
                alias_words=alias_words,
                affirmative_texts=affirmative_texts,
                affirmative_words=affirmative_words,
                locked=locked,
                suggested_command=f"mvd props generate --prop {shlex.quote(clean_pid)}",
            )
        )

    for idx, sdata in enumerate(_as_dict_list(manifest.get("shots")), start=1):
        sid = _clean_display_label(_opt_str(sdata, "id")) or f"s{idx:03d}"
        still_obj = sdata.get("still")
        video_obj = sdata.get("video")
        spec_obj = sdata.get("spec")
        raw_ov_obj = sdata.get("raw_override")
        spec_map = spec_obj if isinstance(spec_obj, Mapping) else {}
        raw_still_ov = (
            _opt_str(raw_ov_obj, "still")
            if isinstance(raw_ov_obj, Mapping)
            and raw_ov_obj.get("bypass_structured_render") is True
            else ""
        )
        still_override = raw_still_ov or _opt_str(still_obj, "prompt_override")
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
        shot_type_norm = _opt_str(sdata, "type").casefold()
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
                shows_singer=shot_type_norm != "broll",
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
    locked_props = [entity for entity in entities if entity.locked and entity.kind == "prop"]
    locked_sets = [entity for entity in entities if entity.locked and entity.kind == "set"]
    locked_chars = [entity for entity in entities if entity.locked and entity.kind == "character"]
    total_char_entities = sum(1 for entity in entities if entity.kind == "character")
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
    undeclared_prop_display: dict[str, str] = {}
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

    def _mentioned_in_text(entity: _DeclaredEntity, padded_text: str) -> bool:
        return any(
            f" {alias} " in padded_text
            for alias in entity.aliases
            if len(alias) >= 3 or (not alias.isascii() and len(alias) >= 2)
        )

    for shot in shots:
        norm_text = _normalize_phrase(shot.text)
        padded_norm_text = f" {norm_text} " if norm_text else ""
        explicit_prop_raw = {
            p.strip().casefold() for p in (*shot.props, *shot.prop_focus) if p.strip()
        }
        norm_prop_refs: dict[str, str] = {}
        for raw_prop in (*shot.props, *shot.prop_focus):
            norm_p = _normalize_object_label(raw_prop)
            if norm_p and norm_p not in norm_prop_refs:
                norm_prop_refs[norm_p] = _display_object_label(raw_prop, norm_p)
        norm_setting = _normalize_phrase(shot.setting)
        raw_setting_key = shot.setting.strip().casefold()
        norm_char_refs = {norm for c in shot.characters if (norm := _normalize_phrase(c))}
        raw_char_keys = {c.strip().casefold() for c in shot.characters if c.strip()}

        # Guard ShotSpec.focal_objects against stale still.prompt_override or raw_override.still:
        # when an override replaces the still scene with different text, keep a focal object only
        # if it (or its head token) still appears in the override text. Explicit shot.props always
        # stay active because the workflow binds them directly.
        override_norm = _normalize_phrase(shot.still_override) if shot.still_override else ""
        spec_scene_norm = _normalize_phrase(shot.spec_still_scene) if shot.spec_still_scene else ""
        override_stale = bool(override_norm and override_norm != spec_scene_norm)
        padded_override = f" {override_norm} " if override_stale else ""

        active_focal_objs: dict[str, str] = {}
        for raw_obj in shot.focal_objects:
            norm_obj = _normalize_object_label(raw_obj)
            if not norm_obj:
                continue
            if override_stale:
                head = norm_obj.rsplit(" ", 1)[-1]
                head_ok = len(head) >= 3 or (not head.isascii() and len(head) >= 2)
                if f" {norm_obj} " not in padded_override and not (
                    head_ok and f" {head} " in padded_override
                ):
                    continue
            if norm_obj not in active_focal_objs:
                active_focal_objs[norm_obj] = _display_object_label(raw_obj, norm_obj)

        all_prop_cands: dict[str, str] = {**norm_prop_refs, **active_focal_objs}
        recorded_unlocked: list[_DeclaredEntity] = []
        for entity in unlocked_entities:
            ekey = (entity.kind, entity.key)
            explicitly_referenced = (
                (
                    entity.kind == "prop"
                    and (
                        bool(explicit_prop_raw & entity.raw_keys)
                        or any(_object_matches_entity(obj, entity) for obj in all_prop_cands)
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
            if explicitly_referenced or _mentioned_in_text(entity, padded_norm_text):
                _record(entity_shots, entity_sections, ekey, shot.shot_id, shot.section)
                recorded_unlocked.append(entity)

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

        # Build the exact set of entities allowed to suppress undeclared prop findings on THIS
        # shot: locked props (globally declared), locked sets/characters active on this shot, and
        # unlocked entities ONLY when they were recorded on this shot (preventing silent drops).
        suppressing_entities: list[_DeclaredEntity] = list(locked_props)
        for entity in locked_sets:
            if (
                (bool(raw_setting_key) and raw_setting_key in entity.raw_keys)
                or (bool(norm_setting) and norm_setting in entity.aliases)
                or _mentioned_in_text(entity, padded_norm_text)
            ):
                suppressing_entities.append(entity)
        for entity in locked_chars:
            if (
                bool(raw_char_keys & entity.raw_keys)
                or bool(norm_char_refs & entity.aliases)
                or _mentioned_in_text(entity, padded_norm_text)
                or (total_char_entities == 1 and shot.shows_singer)
            ):
                suppressing_entities.append(entity)
        suppressing_entities.extend(recorded_unlocked)

        for cand, display_label in all_prop_cands.items():
            if any(_object_matches_entity(cand, entity) for entity in suppressing_entities):
                continue
            undeclared_prop_display.setdefault(cand, display_label)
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
        display_prop = undeclared_prop_display.get(cand, cand)
        findings.append(
            CoverageFinding(
                noun=display_prop,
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
