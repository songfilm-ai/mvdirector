# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Pure, regex-free helpers for state-bound wardrobe accessories and transition negatives."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import NamedTuple

from mvdirector import models as _m
from mvdirector.models import Character, Framing, Manifest, PropDesign, Shot, WardrobeState

MAX_TRANSITION_NEGATIVE_TERMS = 6
_MAX_TERM_CHARS = 80
_DASH_TABLE = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
    }
)


def _dedup(items: Iterable[str], limit: int = 0) -> list[str]:
    out: dict[str, str] = {}
    for item in items:
        if item:
            out.setdefault(item.casefold(), item)
    values = list(out.values())
    return values[:limit] if limit > 0 else values


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def normalize_accessory_phrase(text: str) -> str:
    """Normalize dashes, punctuation, and whitespace for a typed accessory string."""
    cleaned = _m.sanitize_prompt_text(text or "", max_chars=_MAX_TERM_CHARS).translate(_DASH_TABLE)
    return " ".join(cleaned.strip(" ,;.").split())


def contains_whole_phrase(phrase: str, text: str) -> bool:
    """Return True when ``phrase`` appears case-insensitively as a whole phrase in ``text``."""
    needle = normalize_accessory_phrase(phrase).casefold()
    haystack = " ".join((text or "").translate(_DASH_TABLE).split()).casefold()
    if not needle or not haystack:
        return False
    nlen = len(needle)
    hlen = len(haystack)
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx < 0:
            return False
        left_ok = idx == 0 or not _is_word_char(haystack[idx - 1])
        right_ok = (idx + nlen) == hlen or not _is_word_char(haystack[idx + nlen])
        if left_ok and right_ok:
            return True
        start = idx + 1


def resolve_character_state(character: Character, state_id: str | None) -> WardrobeState | None:
    """Resolve ``state_id`` on ``character``, defaulting ``None``/``'base'`` to ``wardrobe[0]``."""
    if not character.wardrobe:
        return None
    found = character.state(state_id) if (state_id and state_id != _m.BASE_STATE) else None
    return found or character.wardrobe[0]


def wardrobe_text_for_framing(
    state: WardrobeState | None,
    *,
    framing: Framing,
) -> str:
    """Resolve wardrobe prose for ``framing``, preferring valid typed ``upper_body`` on tight shots.

    On ``CLOSE_UP`` and ``MEDIUM_CLOSE``, uses ``state.valid_upper_body()`` directly (complete
    chest-up look including chest-up/headwear accessories) with zero prose parsing. When
    ``upper_body`` is absent or stale, falls back to the small legacy lower-body scrub on
    ``description`` (with ``allow_empty=False`` to preserve single-clause mixed outfits on
    legacy manifests) and each item of ``accessories`` (with ``allow_empty=True`` to drop
    off-frame accessories) separately before merging so no ``Accessories:`` label leaks into
    ``wearing ...``.
    """
    if state is None:
        return ""
    if framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
        typed_upper = state.valid_upper_body()
        if typed_upper:
            return typed_upper
        from mvdirector.planning.prompts import scrub_lower_body_wardrobe

        include_waist = framing is Framing.CLOSE_UP
        base = (
            scrub_lower_body_wardrobe(
                state.description, include_waist=include_waist, allow_empty=False
            )
            if state.description.strip()
            else ""
        )
        visible_acc = [
            cleaned
            for acc in state.accessories
            if (
                cleaned := scrub_lower_body_wardrobe(
                    acc, include_waist=include_waist, allow_empty=True
                )
            )
        ]
        if visible_acc:
            return merge_active_accessories_into_description(base.rstrip(".;, "), visible_acc)
        return base
    base = state.description.strip()
    if state.accessories:
        return merge_active_accessories_into_description(base.rstrip(".;, "), state.accessories)
    return base


def merge_active_accessories_into_description(description: str, accessories: Sequence[str]) -> str:
    """Append active ``accessories`` not already mentioned in ``description``."""
    base = (description or "").strip()
    missing = [
        item.strip()
        for item in accessories
        if item.strip() and not contains_whole_phrase(item, base)
    ]
    if not missing:
        return base
    joined = ", ".join(missing)
    if not base:
        return joined
    return (
        f"{base} Accessories: {joined}." if base.endswith((".", "!", "?")) else f"{base}; {joined}"
    )


def absent_accessories_for_state(
    character: Character, state_id: str | None, *, previous_state_id: str | None = None
) -> list[str]:
    """Return typed accessories absent in ``state_id`` (previous state first, then other states).

    Computed as a pure set difference over declared ``WardrobeState.accessories``:
    ``(previous_state.accessories + other_states.accessories) - active_state.accessories``.
    """
    active = resolve_character_state(character, state_id)
    if active is None or len(character.wardrobe) < 2:
        return []
    prev = character.state(previous_state_id) if previous_state_id != active.id else None
    others = ([prev] if prev else []) + [
        w for w in character.wardrobe if w.id != active.id and w is not prev
    ]
    active_keys = {
        norm.casefold() for raw in active.accessories if (norm := normalize_accessory_phrase(raw))
    }
    return _dedup(
        norm
        for ws in others
        for raw in ws.accessories
        if (norm := normalize_accessory_phrase(raw)) and norm.casefold() not in active_keys
    )


def _char_active_traits(character: Character, state: WardrobeState | None) -> str:
    """Active character text that must never be negated (appearance, invariants, active items)."""
    parts = [
        character.appearance,
        character.invariants,
        ", ".join(state.accessories) if state and state.accessories else "",
    ]
    return " . ".join(p.strip() for p in parts if p and p.strip())


def shot_prose_context(
    manifest: Manifest,
    shot: Shot,
    *,
    props: Sequence[PropDesign] | None = None,
    still: str = "",
    motion: str = "",
    raw_still: str | None = None,
    raw_motion: str | None = None,
    include_active_accessories: bool = False,
) -> str:
    """Build effective shot prose + bound props context respecting override precedence."""
    ov, sp = shot.raw_override, shot.spec
    bov = ov if (ov is not None and ov.bypass_structured_render) else None
    s = raw_still or (bov.still if bov else None) or still or shot.still.prompt_override
    m = raw_motion or (bov.motion if bov else None) or motion or shot.video.prompt_override
    eff_s = (s or (sp.still_scene if sp else "") or shot.still_prompt).strip()
    eff_m = (m or (sp.motion_action if sp else "") or shot.motion_prompt).strip()
    plist = manifest.visual_bible.resolve_props(shot.props) if props is None else props
    chunks = [eff_s, eff_m]
    chunks.extend(f"{p.name}. {p.description}" for p in plist if p.name or p.description)
    if include_active_accessories:
        for _, char, wid in manifest.visible_characters(shot):
            chunks.append(_char_active_traits(char, resolve_character_state(char, wid)))
    return " . ".join(c.strip() for c in chunks if c and c.strip())


def _visible_absent(manifest: Manifest, shot: Shot) -> list[tuple[str, str, list[str], str]]:
    idx = next((i for i, s in enumerate(manifest.shots) if s.id == shot.id), 0)
    prior = [s for s in reversed(manifest.shots[:idx]) if s.type.shows_singer]
    out: list[tuple[str, str, list[str], str]] = []
    for cid, char, wid in manifest.visible_characters(shot):
        st = resolve_character_state(char, wid)
        prev_id: str | None = None
        for ps in prior:
            for pc, pch, pw in manifest.visible_characters(ps):
                if pc == cid and pch is char and (pst := resolve_character_state(char, pw)):
                    prev_id = pst.id
                    break
            if prev_id:
                break
        absent = absent_accessories_for_state(char, st.id, previous_state_id=prev_id) if st else []
        out.append(
            (
                char.name.strip() or cid or "the character",
                st.id if st else "",
                absent,
                _char_active_traits(char, st),
            )
        )
    return out


def compute_state_sheet_negative_terms(
    character: Character, state_id: str | None, *, max_terms: int = MAX_TRANSITION_NEGATIVE_TERMS
) -> list[str]:
    """Compute guarded transition negatives for generating a character reference sheet."""
    st = resolve_character_state(character, state_id) if max_terms > 0 else None
    if st is None:
        return []
    base_id = character.wardrobe[0].id if character.wardrobe else None
    prev_id = base_id if base_id != st.id else None
    absent = absent_accessories_for_state(character, st.id, previous_state_id=prev_id)
    own_traits = _char_active_traits(character, st)
    return _dedup(
        (item for item in absent if not contains_whole_phrase(item, own_traits)),
        limit=max_terms,
    )


def compute_transition_negative_terms(
    manifest: Manifest,
    shot: Shot,
    *,
    props: Sequence[PropDesign] | None = None,
    still_text: str = "",
    motion_text: str = "",
    raw_still_override: str | None = None,
    raw_motion_override: str | None = None,
    max_terms: int = MAX_TRANSITION_NEGATIVE_TERMS,
) -> list[str]:
    """Compute guarded shot-scoped wardrobe transition negative terms from state diffs."""
    if max_terms <= 0 or not shot.type.shows_singer:
        return []
    entries = _visible_absent(manifest, shot)
    if not entries:
        return []
    prose_ctx = shot_prose_context(
        manifest,
        shot,
        props=props,
        still=still_text,
        motion=motion_text,
        raw_still=raw_still_override,
        raw_motion=raw_motion_override,
    )
    kept: list[str] = []
    for i, (_, _, absent, own_traits) in enumerate(entries):
        if not absent:
            continue
        costar_traits = [traits for j, (_, _, _, traits) in enumerate(entries) if j != i and traits]
        suppress_ctx = " . ".join(part for part in (prose_ctx, *costar_traits) if part)
        for item in absent:
            if contains_whole_phrase(item, own_traits):
                continue
            if suppress_ctx and contains_whole_phrase(item, suppress_ctx):
                continue
            kept.append(item)
    return _dedup(kept, limit=max_terms)


def compute_per_character_absent_accessories(
    manifest: Manifest,
    shot: Shot,
    *,
    active_still: str = "",
    active_motion: str = "",
    props: Sequence[PropDesign] | None = None,
    max_per_character: int = MAX_TRANSITION_NEGATIVE_TERMS,
) -> list[tuple[str, str, list[str]]]:
    """Return ``(char_label, state_id, absent_items)`` per visible character for Vision QC."""
    if not shot.type.shows_singer or max_per_character <= 0:
        return []
    entries = _visible_absent(manifest, shot)
    if not entries:
        return []
    prose_ctx = shot_prose_context(
        manifest, shot, props=props, still=active_still, motion=active_motion
    )
    out: list[tuple[str, str, list[str]]] = []
    for label, sid, absent, own_traits in entries:
        kept = [
            item
            for item in absent
            if not contains_whole_phrase(item, prose_ctx)
            and not contains_whole_phrase(item, own_traits)
        ]
        if kept:
            out.append((label, sid, kept[:max_per_character]))
    return out


class InvariantAccessoryConflict(NamedTuple):
    accessory: str
    present_states: tuple[str, ...]
    absent_states: tuple[str, ...]


def find_invariant_accessory_conflicts(character: Character) -> list[InvariantAccessoryConflict]:
    """Detect typed accessories in ``character.invariants`` absent in at least one state."""
    inv = (character.invariants or "").strip()
    if not inv or len(character.wardrobe) < 2:
        return []
    all_items = _dedup(
        norm
        for ws in character.wardrobe
        for raw in ws.accessories
        if (norm := normalize_accessory_phrase(raw))
    )
    conflicts: list[InvariantAccessoryConflict] = []
    for item in all_items:
        if not contains_whole_phrase(item, inv):
            continue
        item_key = item.casefold()
        pres = [
            w.id
            for w in character.wardrobe
            if any(normalize_accessory_phrase(a).casefold() == item_key for a in w.accessories)
        ]
        abs_ = [w.id for w in character.wardrobe if w.id not in pres]
        if pres and abs_:
            conflicts.append(InvariantAccessoryConflict(item, tuple(pres), tuple(abs_)))
    return conflicts
