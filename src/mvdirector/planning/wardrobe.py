# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Pure helpers for state-bound wardrobe accessories, transition negatives, and token drift."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

from mvdirector import models as _m
from mvdirector.models import Character, Manifest, PropDesign, Shot, WardrobeState

MAX_TRANSITION_NEGATIVE_TERMS = 6
_MAX_TERM_CHARS = 80
_LEADING_DET_RE = re.compile(
    r"^(?:(?:a|an|the|his|her|their|my|our|matching|single)\s+|(?:pair|pairs|set|sets)\s+of\s+)+",
    re.I,
)
_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]+")
_CLAUSE_SPLIT_RE = re.compile(r"[.!?;:\n\r]+")
_ABSENCE_PREFIX_RE = re.compile(
    r"\b(?:no|without|minus|free\s+of|stripped\s+of|devoid\s+of|absent|lacking|missing|"
    r"not\s+(?:wearing|holding|carrying|showing|having|in)|never\s+(?:wears?|wearing|holds?|holding))\b",
    re.I,
)
_POSITIVE_BREAK_RE = re.compile(
    r"\b(?:wears?|wearing|wore|holds?|holding|held|removes?|removing|removed|unclips?|unclipping|"
    r"takes?\s+off|taking\s+off|slips?\s+off|slipping\s+off|pulls?\s+(?:off|out|free)|"
    r"pulling\s+(?:off|out|free)|drapes?|draping|sets?\s+down|setting\s+down|carries|carry|carrying|"
    r"puts?\s+on|putting\s+on|adjusts?|adjusting|keeps?|keeping|clutches?|clutching|grips?|gripping|"
    r"tucks?|tucking|tosses?|tossing|hands?|handing|with\s+(?:a|an|the|his|her|their))\b",
    re.I,
)
_POST_ABSENCE_RE = re.compile(r"^\s*(?:is|are|was|were)?\s*(?:absent|missing|omitted|gone)\b", re.I)
_COMMA_NEW_CLAUSE_RE = re.compile(
    r",\s*(?:(?:she|he|they|character|singer|performer)\b|[A-Z][a-z]+(?:'s|\b))"
)
_EXPLICIT_ABSENCE_RE = re.compile(r"\b(?:no|without)\s+([^,.;:!?\n\r]{3,60})", re.I)
_COORD_SPLIT_RE = re.compile(r"\s+(?:or|and|nor)\s+", re.I)
_WORD_OR_SEP_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*|[,;:.!?()\[\]]")


def _w(raw: str) -> frozenset[str]:
    return frozenset(raw.split())


def _dedup(items: Iterable[str], limit: int = 0) -> list[str]:
    out: dict[str, str] = {}
    for x in items:
        if x:
            out.setdefault(x.casefold(), x)
    return list(out.values())[: limit or None]


_PLURALE_TANTUM = _w(
    "glasses sunglasses eyeglasses spectacles goggles trousers pants jeans shorts leggings "
    "tights overalls suspenders braces headphones earbuds"
)
_IRREGULAR_VES = {"scarves": "scarf", "halves": "half", "leaves": "leaf", "knives": "knife"}
_IE_PLURALS = _w("beanies hoodies booties scrunchies neckties bowties onesies ties")
_COMPOUND_PREFIXES = _w("hair head ear neck wrist sun eye rain over waist bow ankle nose")
_GENERIC_HEADS = _w(
    "top set pair piece item band line layer trim strap tie ring pin clip wrap wear style look "
    "cloth fabric metal leather wood glass gold silver brass silk wool cotton denim lace velvet"
)
_STOPWORDS = _w(
    "a an the his her their my our and or but in on at to of for by from with without no not "
    "never is are was were be been being has have had wear wears wearing worn hold holds holding "
    "she he they it this that these those some any all very more most still only just now then "
    "here there over under into onto across through beside near around behind above below between "
    "against while as if when"
)
_NON_SPECIFIC_HEADS = _GENERIC_HEADS | _STOPWORDS


def _singularize(word: str) -> str:
    low = word.lower().strip("-")
    if len(low) <= 3 or low in _PLURALE_TANTUM:
        return low
    if low in _IRREGULAR_VES:
        return _IRREGULAR_VES[low]
    if low in _IE_PLURALS:
        return low[:-1]
    if low.endswith(("ches", "shes", "xes", "zes", "sses")) and len(low) > 4:
        return low[:-2]
    if low.endswith("ies") and len(low) > 4:
        return low[:-3] + "y"
    return low[:-1] if low.endswith("s") and not low.endswith(("ss", "us", "is")) else low


def normalize_accessory_phrase(text: str) -> str:
    """Strip determiners, normalize dashes/whitespace, and bound accessory phrase length."""
    cleaned = _DASH_RE.sub("-", _m.sanitize_prompt_text(text or "", max_chars=_MAX_TERM_CHARS))
    return " ".join(_LEADING_DET_RE.sub("", cleaned.strip(" ,;.")).strip(" ,;.").split())


def extract_head_noun(phrase: str) -> str:
    """Return the normalized singular trailing head noun of ``phrase``."""
    if not (norm := normalize_accessory_phrase(phrase)):
        return ""
    parts = [p for p in norm.split()[-1].lower().split("-") if p]
    return "-".join([*parts[:-1], _singularize(parts[-1])]) if parts else ""


def _word_fragment(word: str) -> str:
    base = _singularize(word)
    if not base:
        return ""
    if "-" in base and len(parts := [p for p in base.split("-") if p]) >= 2:
        frags = [re.escape(p) for p in parts[:-1]] + [_word_fragment(parts[-1])]
        return (r"[-\s]?" if parts[0] in _COMPOUND_PREFIXES else r"[-\s]+").join(frags)
    if base in _PLURALE_TANTUM:
        pat = re.escape(base)
    elif base in _IRREGULAR_VES.values():
        pat = f"(?:{re.escape(base)}|{re.escape(base[:-1])}ves)"
    elif base.endswith(("ch", "sh", "x", "z", "ss")):
        pat = f"{re.escape(base)}(?:es)?"
    elif len(base) > 3 and (
        base.endswith("ie") or (base.endswith("y") and base[-2] not in "aeiou")
    ):
        pat = f"{re.escape(base[:-2] if base.endswith('ie') else base[:-1])}(?:y|ie|ies)"
    else:
        pat = f"{re.escape(base)}s?"
    for prefix in _COMPOUND_PREFIXES:
        if base.startswith(prefix) and len(base) - len(prefix) >= 3:
            return f"{re.escape(prefix)}[-\\s]?{_word_fragment(base[len(prefix) :])}"
    return pat


def _phrase_regex(phrase: str) -> re.Pattern[str] | None:
    words = normalize_accessory_phrase(phrase).split()
    if not words:
        return None
    if len(words) == 2 and words[0].lower() in _COMPOUND_PREFIXES:
        body = f"{re.escape(words[0].lower())}[-\\s]?{_word_fragment(words[1])}"
    else:
        body = r"[-\s]+".join(_word_fragment(w) for w in words)
    return re.compile(rf"\b{body}\b", re.I)


def _is_negated(clause: str, start: int, end: int) -> bool:
    if _POST_ABSENCE_RE.search(clause[end : end + 28]):
        return True
    if not (absence := list(_ABSENCE_PREFIX_RE.finditer(clause[:start]))):
        return False
    after = clause[absence[-1].end() : start]
    return not (
        _POSITIVE_BREAK_RE.search(after) or ("," in after and _COMMA_NEW_CLAUSE_RE.search(after))
    )


def _specific_head(phrase: str) -> str:
    h = extract_head_noun(phrase)
    return h if len(h) >= 3 and h != phrase.lower() and h not in _NON_SPECIFIC_HEADS else ""


def is_accessory_affirmatively_mentioned(
    accessory: str, text: str, *, match_head_noun: bool = True
) -> bool:
    """Return True if ``accessory`` (or its head noun) appears affirmatively in ``text``."""
    norm = normalize_accessory_phrase(accessory) if (accessory and text) else ""
    if not norm:
        return False
    pats = [p for p in (_phrase_regex(norm),) if p is not None]
    if match_head_noun and (head := _specific_head(norm)) and (hp := _phrase_regex(head)):
        pats.append(hp)
    return any(
        not _is_negated(c, m.start(), m.end())
        for c in _CLAUSE_SPLIT_RE.split(text)
        if c.strip()
        for pat in pats
        for m in pat.finditer(c)
    )


def _has(item: str, text: str, head: bool = False) -> bool:
    return is_accessory_affirmatively_mentioned(item, text, match_head_noun=head)


def resolve_character_state(character: Character, state_id: str | None) -> WardrobeState | None:
    """Resolve ``state_id`` on ``character``, defaulting ``None``/``'base'`` to ``wardrobe[0]``."""
    if not character.wardrobe:
        return None
    found = character.state(state_id) if (state_id and state_id != _m.BASE_STATE) else None
    return found or character.wardrobe[0]


def merge_active_accessories_into_description(description: str, accessories: Sequence[str]) -> str:
    """Append active ``accessories`` not already affirmatively mentioned in ``description``."""
    base = (description or "").strip()
    missing = [item.strip() for item in accessories if item.strip() and not _has(item, base)]
    if not missing:
        return base
    joined = ", ".join(missing)
    if not base:
        return joined
    return (
        f"{base} Accessories: {joined}." if base.endswith((".", "!", "?")) else f"{base}; {joined}"
    )


def _extract_legacy_absent_cues(
    active: WardrobeState, others: Sequence[WardrobeState]
) -> list[str]:
    other_descs = " . ".join(w.description for w in others if w.description)
    if not active.description or not other_descs.strip():
        return []
    found: list[str] = []
    for match in _EXPLICIT_ABSENCE_RE.finditer(active.description):
        for chunk in _COORD_SPLIT_RE.split(match.group(1)):
            words = normalize_accessory_phrase(chunk).split()[:3]
            while words and words[-1].lower() in _STOPWORDS:
                words.pop()
            cand = " ".join(words).strip()
            if len(cand) >= 3 and cand.lower() not in _STOPWORDS and _has(cand, other_descs):
                found.append(cand)
    return _dedup(found)


def absent_accessories_for_state(
    character: Character, state_id: str | None, *, previous_state_id: str | None = None
) -> list[str]:
    """Return state-bound accessories absent in ``state_id``, ordered previous-state-first."""
    active = resolve_character_state(character, state_id)
    if active is None or len(character.wardrobe) < 2:
        return []
    prev = character.state(previous_state_id) if previous_state_id != active.id else None
    others = ([prev] if prev else []) + [
        w for w in character.wardrobe if w.id != active.id and w is not prev
    ]
    active_txt = f"{active.description} . {', '.join(active.accessories)}"
    absent = _dedup(
        norm
        for ws in others
        for raw in ws.accessories
        if (norm := normalize_accessory_phrase(raw)) and not _has(norm, active_txt)
    )
    return absent or _extract_legacy_absent_cues(active, others)


def _char_ctx(c: Character, st: WardrobeState | None) -> str:
    parts = [
        c.appearance,
        c.invariants,
        *((st.description, ", ".join(st.accessories)) if st else ()),
    ]
    return " . ".join(p.strip() for p in parts if p and p.strip())


def shot_affirmative_context(
    manifest: Manifest,
    shot: Shot,
    *,
    props: Sequence[PropDesign] | None = None,
    still: str = "",
    motion: str = "",
    raw_still: str | None = None,
    raw_motion: str | None = None,
    include_characters: bool = False,
) -> str:
    """Build effective affirmative shot context respecting override precedence."""
    ov, sp = shot.raw_override, shot.spec
    bov = ov if (ov is not None and ov.bypass_structured_render) else None
    s = raw_still or (bov.still if bov else None) or still or shot.still.prompt_override
    m = raw_motion or (bov.motion if bov else None) or motion or shot.video.prompt_override
    eff_s = (s or (sp.still_scene if sp else "") or shot.still_prompt).strip()
    eff_m = (m or (sp.motion_action if sp else "") or shot.motion_prompt).strip()
    plist = manifest.visual_bible.resolve_props(shot.props) if props is None else props
    chunks = [eff_s, eff_m]
    chunks.extend(f"{p.name}. {p.description}" for p in plist if p.name or p.description)
    if include_characters:
        for _, c, w in manifest.visible_characters(shot):
            chunks.append(_char_ctx(c, resolve_character_state(c, w)))
    return " . ".join(c.strip() for c in chunks if c and c.strip())


def _visible_absent(manifest: Manifest, shot: Shot) -> list[tuple[str, str, list[str], str]]:
    idx = next((i for i, s in enumerate(manifest.shots) if s.id == shot.id), 0)
    prior = [s for s in reversed(manifest.shots[:idx]) if s.type.shows_singer]
    out: list[tuple[str, str, list[str], str]] = []
    for cid, c, wid in manifest.visible_characters(shot):
        st = resolve_character_state(c, wid)
        prev_id: str | None = None
        for ps in prior:
            for pc, pch, pw in manifest.visible_characters(ps):
                if pc == cid and pch is c and (pst := resolve_character_state(c, pw)):
                    prev_id = pst.id
                    break
            if prev_id:
                break
        absent = absent_accessories_for_state(c, st.id, previous_state_id=prev_id) if st else []
        out.append(
            (
                c.name.strip() or cid or "the character",
                st.id if st else "",
                absent,
                _char_ctx(c, st),
            )
        )
    return out


def _guard_and_cap(groups: Sequence[tuple[Sequence[str], str, str]], max_terms: int) -> list[str]:
    phrases, heads = [], []
    for absent, own_ctx, suppress_ctx in groups:
        for phrase in absent:
            if (suppress_ctx and _has(phrase, suppress_ctx, True)) or _has(phrase, own_ctx):
                continue
            phrases.append(phrase)
            if len(phrase.split()) >= 2 and (h := _specific_head(phrase)) and not _has(h, own_ctx):
                heads.append(h)
    return _dedup((*phrases, *heads), limit=max_terms)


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
    return _guard_and_cap([(absent, _char_ctx(character, st), "")], max_terms) if absent else []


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
    """Compute guarded shot-scoped wardrobe transition negative terms."""
    if max_terms <= 0 or not shot.type.shows_singer:
        return []
    entries = _visible_absent(manifest, shot)
    if not entries:
        return []
    prose = shot_affirmative_context(
        manifest,
        shot,
        props=props,
        still=still_text,
        motion=motion_text,
        raw_still=raw_still_override,
        raw_motion=raw_motion_override,
    )
    groups = []
    for i, (_, _, absent, own) in enumerate(entries):
        if absent:
            others = [c for j, (_, _, _, c) in enumerate(entries) if j != i and c]
            groups.append((absent, own, " . ".join([prose, *others])))
    return _guard_and_cap(groups, max_terms) if groups else []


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
    ctx = shot_affirmative_context(
        manifest, shot, props=props, still=active_still, motion=active_motion
    )
    out: list[tuple[str, str, list[str]]] = []
    for label, sid, absent, own in entries:
        kept = [p for p in absent if not _has(p, ctx, True) and not _has(p, own)]
        if kept:
            out.append((label, sid, kept[:max_per_character]))
    return out


def find_self_negated_negative_terms(
    manifest: Manifest,
    shot: Shot,
    *,
    negative_prompt: str,
    still_scene: str,
    motion_action: str,
    generator_prompt: str,
) -> list[str]:
    """Return tracked wardrobe/prop terms in ``negative_prompt`` depicted in the shot."""
    if not shot.type.shows_singer or not negative_prompt.strip():
        return []
    raw_all = [p.name for p in manifest.visual_bible.resolve_props(shot.props)]
    for _, c, _ in manifest.visible_characters(shot):
        raw_all.extend(r for ws in c.wardrobe for r in ws.accessories)
    tracked: set[str] = set()
    for raw in raw_all:
        if n := normalize_accessory_phrase(raw):
            tracked.add(n.casefold())
            if len(h := extract_head_noun(n)) >= 3:
                tracked.add(h.casefold())
    if not tracked:
        return []
    raw_neg = negative_prompt.strip()
    raw_neg = raw_neg[6:].strip() if raw_neg.lower().startswith("avoid:") else raw_neg
    sm = f"{still_scene} . {motion_action}"
    hits = []
    for chunk in raw_neg.split(","):
        term = normalize_accessory_phrase(chunk)
        if (
            term
            and term.casefold() in tracked
            and (_has(term, sm, True) or _has(term, generator_prompt))
        ):
            hits.append(term)
    return _dedup(hits)


class InvariantAccessoryConflict(NamedTuple):
    accessory: str
    present_states: tuple[str, ...]
    absent_states: tuple[str, ...]


def find_invariant_accessory_conflicts(character: Character) -> list[InvariantAccessoryConflict]:
    """Detect accessories in ``character.invariants`` that are absent in at least one state."""
    inv = (character.invariants or "").strip()
    if not inv or len(character.wardrobe) < 2:
        return []
    raw_items: list[str] = []
    for ws in character.wardrobe:
        others = [o for o in character.wardrobe if o.id != ws.id]
        raw_items.extend((*ws.accessories, *_extract_legacy_absent_cues(ws, others)))
    conflicts: list[InvariantAccessoryConflict] = []
    for item in _dedup(normalize_accessory_phrase(r) for r in raw_items):
        if not _has(item, inv):
            continue
        pres = [
            w.id
            for w in character.wardrobe
            if _has(item, f"{w.description} . {', '.join(w.accessories)}")
        ]
        abs_ = [w.id for w in character.wardrobe if w.id not in pres]
        if pres and abs_:
            conflicts.append(InvariantAccessoryConflict(item, tuple(pres), tuple(abs_)))
    return conflicts


# Generalized wardrobe & identity token drift (closed universal construction axes).

_AXIS_TABLE = (
    "width:narrow=thin slender narrow fine slim delicate spaghetti skinny;width:wide=wide thick "
    "broad heavy chunky wide-cut wide-brim;length:none=sleeveless strapless collarless brimless;"
    "length:short=short cropped mini short-sleeved cap-sleeved elbow-length knee-length "
    "waist-length chin-length jaw-length bob-length buzz-cut pixie;length:mid=midi mid-length "
    "mid-calf three-quarter-sleeved shoulder-length;length:long=long floor-length ankle-length "
    "full-length maxi long-sleeved trailing;fit:fitted=fitted tight form-fitting tailored "
    "structured snug;fit:loose=loose oversized baggy boxy relaxed;neckline:high=high-neck "
    "high-necked turtleneck mock-neck mock-necked crew-neck crewneck;neckline:open=low-cut "
    "plunging scoop-neck scoop-necked v-neck v-necked off-shoulder off-the-shoulder halter;"
    "color:black=black ebony obsidian jet onyx pitch-black coal;color:white=white ivory cream "
    "chalk pearl off-white bone snow-white;color:gray=gray grey charcoal slate ash silver pewter "
    "graphite gunmetal;color:red=red crimson scarlet burgundy maroon wine oxblood ruby garnet "
    "brick-red;color:pink=pink rose blush magenta fuchsia coral mauve;color:orange=orange "
    "terracotta tangerine apricot burnt-orange rust;color:yellow=yellow gold golden mustard lemon "
    "saffron canary brass champagne;color:green=green emerald olive sage forest moss jade mint "
    "pine;color:blue=blue navy cobalt indigo azure sapphire sky-blue midnight-blue cyan;"
    "color:purple=purple violet plum lavender lilac amethyst;color:brown=brown tan camel beige "
    "taupe chestnut mahogany espresso chocolate umber walnut cognac caramel sand;"
    "fabric:leather=leather suede patent-leather faux-leather;fabric:denim=denim chambray;"
    "fabric:wool=wool woolen tweed felt cashmere flannel knit knitted;fabric:silk=silk satin "
    "chiffon organza;fabric:velvet=velvet corduroy;fabric:linen_cotton=linen cotton canvas twill "
    "jersey;fabric:lace_mesh=lace mesh tulle sheer;fabric:metallic=sequined sequin metallic "
    "brocade;pattern:striped=striped pinstripe pinstriped;pattern:floral=floral flowered;"
    "pattern:plaid=plaid tartan checkered checked gingham;pattern:polka=polka-dot spotted;"
    "pattern:solid=solid-color unpatterned;hair_texture:straight=straight sleek;"
    "hair_texture:wavy=wavy;hair_texture:curly=curly coiled tightly-coiled ringlet ringlets"
)
_COMPOUND_TABLE = (
    "sleeve:length:none=sleeveless;sleeve:length:short=short-sleeved cap-sleeved;"
    "sleeve:length:mid=three-quarter-sleeved;sleeve:length:long=long-sleeved;"
    "strap:length:none=strapless;collar:length:none=collarless;"
    "neckline:neckline:high=turtleneck high-neck high-necked mock-neck mock-necked crew-neck;"
    "neckline:neckline:open=v-neck v-necked scoop-neck scoop-necked off-shoulder off-the-shoulder"
)


def _load_map(table: str) -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    for r in table.split(";"):
        h, v = r.split("=", 1)
        out.update(dict.fromkeys(v.split(), tuple(h.split(":"))))
    return out


_TOKEN_TO_AXIS, _COMPOUND_ATTRS = _load_map(_AXIS_TABLE), _load_map(_COMPOUND_TABLE)
_HAIR_NOUNS = _w("hair braid ponytail bun bangs fringe locks curls waves")
_UNIVERSAL_PARTS = _w(
    "strap sleeve collar neckline hem cuff lapel hair braid ponytail bun coat jacket dress gown "
    "shirt blouse sweater trousers pants skirt vest cloak cape scarf hat hood belt glove boot "
    "shoe glasses sunglasses"
)
_BENIGN_MODS = _w(
    "dark light pale deep bright soft muted rich vivid warm cool faded worn weathered vintage "
    "simple plain classic clean crisp wet damp dry dusty muddy windblown billowing flowing "
    "sunlit shadowed wrinkled creased torn frayed glowing shimmering matte glossy textured "
    "embroidered pleated ruffled buttoned unbuttoned open closed single double matching bare"
)
_BREAK_WORDS = _STOPWORDS | _w(
    "yet so who which whose where stands standing sits sitting walks walking runs running turns "
    "turning looks looking sings singing leans leaning steps stepping moves moving hangs hanging "
    "rests resting falls falling billows catches catching shows showing"
)


_SKIP_HEADS = _BENIGN_MODS | _BREAK_WORDS | frozenset(_TOKEN_TO_AXIS)


class WardrobeDriftFinding(NamedTuple):
    shot_id: str
    noun: str
    axis: str
    expected_bucket: str
    expected_token: str
    actual_bucket: str
    actual_token: str
    source_label: str


def _extract_attrs(text: str, prop_nouns: frozenset[str]) -> dict[tuple[str, str], dict[str, str]]:
    obs: dict[tuple[str, str], dict[str, str]] = {}
    if not text or not text.strip():
        return obs
    for clause in _CLAUSE_SPLIT_RE.split(text):
        toks = list(_WORD_OR_SEP_RE.finditer(clause)) if clause.strip() else []
        for tm in toks:
            low = tm.group(0).lower()
            if low in _COMPOUND_ATTRS and not _is_negated(clause, tm.start(), tm.end()):
                part, axis, bucket = _COMPOUND_ATTRS[low]
                obs.setdefault((part, axis), {}).setdefault(bucket, low)
        for idx, tm in enumerate(toks):
            tok, low = tm.group(0), tm.group(0).lower()
            if not tok[0].isalpha() or len(low) < 3 or low in _SKIP_HEADS:
                continue
            attrs, qual, j = [], None, idx - 1
            while j >= 0 and idx - j <= 5:
                pt, pl = toks[j].group(0), toks[j].group(0).lower()
                if not pt[0].isalpha() or pl in _BREAK_WORDS:
                    break
                if pl in _TOKEN_TO_AXIS:
                    ax, bk = _TOKEN_TO_AXIS[pl]
                    attrs.append((ax, bk, pl))
                elif pl not in _BENIGN_MODS:
                    if j == idx - 1 and (pl in prop_nouns or len(pl) >= 3):
                        qual = _singularize(pl)
                    else:
                        break
                j -= 1
            if not attrs or _is_negated(clause, toks[max(0, j + 1)].start(), tm.end()):
                continue
            head = _singularize(low)
            key = f"{qual} {head}" if qual else head
            for axis, bucket, mod in attrs:
                if axis != "hair_texture" or head in _HAIR_NOUNS:
                    obs.setdefault((key, axis), {}).setdefault(bucket, mod)
    return obs


def _prop_nouns(manifest: Manifest) -> frozenset[str]:
    names = " ".join(p.name for p in manifest.visual_bible.props if p.name)
    return frozenset(
        _singularize(w) for w in re.findall(r"[A-Za-z]{3,}", names) if w.lower() not in _SKIP_HEADS
    )


def find_wardrobe_token_drift(
    manifest: Manifest, shot: Shot, *, still_text: str, skip_transition: bool = False
) -> list[WardrobeDriftFinding]:
    """Compare ``still_text`` against canonical wardrobe/appearance attributes for ``shot``."""
    if not shot.type.shows_singer or skip_transition or not still_text.strip():
        return []
    visible, pn = manifest.visible_characters(shot), _prop_nouns(manifest)
    shot_obs = _extract_attrs(still_text, pn)
    if not visible or not shot_obs:
        return []
    per_char = []
    for cid, char, wid in visible:
        st = resolve_character_state(char, wid)
        ctx = _char_ctx(char, st)
        owned = {
            _singularize(t) for t in re.findall(r"[A-Za-z]{3,}", ctx) if t.lower() not in _STOPWORDS
        }
        per_char.append(
            (st.id if st else (char.name or cid or "character"), _extract_attrs(ctx, pn), owned)
        )
    findings, seen = [], set()
    for (noun, axis), shot_buckets in shot_obs.items():
        base = noun.split()[-1]
        if len(per_char) > 1:
            targets = [
                (lb, c) for lb, c, o in per_char if base in o or any(n == noun for n, _ in c)
            ]
            if len(targets) != 1:
                continue
        else:
            targets = [(per_char[0][0], per_char[0][1])]
        for label, canon in targets:
            if not (expected := canon.get((noun, axis))):
                continue
            exp_b, exp_t = next(iter(expected.items()))
            for act_b, act_t in shot_buckets.items():
                if act_b not in expected and (noun, axis, act_b) not in seen:
                    seen.add((noun, axis, act_b))
                    src = f"canonical wardrobe/appearance ({label})"
                    findings.append(
                        WardrobeDriftFinding(shot.id, noun, axis, exp_b, exp_t, act_b, act_t, src)
                    )
    return findings


def find_cross_shot_wardrobe_drift(
    manifest: Manifest,
    *,
    still_text_by_shot: Mapping[str, str],
    transition_shot_ids: frozenset[str] = frozenset(),
) -> list[WardrobeDriftFinding]:
    """Detect conflicting attributes across solo shots in the same character wardrobe state."""
    pn = _prop_nouns(manifest)
    anchors: dict[tuple[str, str], dict[tuple[str, str], tuple[str, str, str]]] = {}
    cache: dict[tuple[str, str], dict[tuple[str, str], dict[str, str]]] = {}
    findings: list[WardrobeDriftFinding] = []
    for shot in manifest.shots:
        txt = still_text_by_shot.get(shot.id, "")
        vis = (
            manifest.visible_characters(shot)
            if (shot.type.shows_singer and shot.id not in transition_shot_ids and txt.strip())
            else []
        )
        if len(vis) != 1:
            continue
        cid, char, wid = vis[0]
        st = resolve_character_state(char, wid)
        skey = (cid or "lead", st.id if st else _m.BASE_STATE)
        canon = cache.setdefault(skey, _extract_attrs(_char_ctx(char, st), pn))
        c_nouns, st_anch = {n for n, _ in canon}, anchors.setdefault(skey, {})
        for (noun, axis), buckets in _extract_attrs(txt, pn).items():
            if (noun, axis) in canon or (noun not in c_nouns and noun not in _UNIVERSAL_PARTS):
                continue
            bkt, tok = next(iter(buckets.items()))
            if (prior := st_anch.get((noun, axis))) is None:
                st_anch[(noun, axis)] = (shot.id, bkt, tok)
            elif bkt != prior[1]:
                src = f"earlier shot {prior[0]} ({skey[1]})"
                findings.append(
                    WardrobeDriftFinding(shot.id, noun, axis, prior[1], prior[2], bkt, tok, src)
                )
    return findings
