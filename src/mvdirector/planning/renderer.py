# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Deterministic, dialect-driven prompt renderer (Stage 3: Render).

Compiles a ``ResolvedShotIntent`` and optional ``PromptDialectSpec`` into clean,
budgeted, contradiction-free still, motion, end-frame, and negative prompts.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mvdirector.models import (
    AssetKind,
    CameraAnglePreset,
    CameraMove,
    FaceVisibilityMode,
    Framing,
    IdentityAnchorMode,
    MouthStateMode,
    SetWeather,
    ShotType,
    allows_receding_rear_crowd,
    effective_vocal_effort_tier,
    sanitize_prompt_text,
)
from mvdirector.planning.resolver import (
    ClampRecord,
    ResolvedShotIntent,
    find_camera_move_matches,
    has_empty_of_people_phrase,
)
from mvdirector.planning.wardrobe import _DASH_TABLE as _WARDROBE_DASH_TABLE
from mvdirector.planning.wardrobe import contains_whole_phrase

if TYPE_CHECKING:
    from mvdirector.comfy.profiles import PromptDialectSpec

DEFAULT_STILL_FIELD_ORDER: tuple[str, ...] = (
    "framing",
    "mouth_state",
    "scene",
    "blocking",
    "ots_staging",
    "rear_crowd",
    "inhabited_background",
    "mirror",
    "composited_surface",
    "refs",
    "character",
    "expression",
    "props",
    "setting",
    "lighting",
    "style",
    "diegetic",
    "preservation",
    "rules",
    "cue",
)

PRE_ONSET_SILENCE_MIN_SECONDS = 0.15

_FRAMING_PHRASES: dict[Framing, str] = {
    Framing.CLOSE_UP: "Close-up",
    Framing.MEDIUM_CLOSE: "Medium close-up",
    Framing.MEDIUM: "Medium shot",
    Framing.WIDE: "Wide shot",
}

_ANGLE_PHRASES: dict[CameraAnglePreset, str] = {
    CameraAnglePreset.EYE_LEVEL: "",
    CameraAnglePreset.LOW_ANGLE: "low-angle perspective",
    CameraAnglePreset.HIGH_ANGLE: "high-angle perspective",
    CameraAnglePreset.OVER_THE_SHOULDER: "over-the-shoulder perspective",
    CameraAnglePreset.DUTCH_TILT: "subtle dutch tilt",
    CameraAnglePreset.OVERHEAD: "overhead top-down perspective",
    CameraAnglePreset.WORMS_EYE: "dramatic worm's-eye perspective",
}

_FACE_VISIBILITY_PHRASES: dict[FaceVisibilityMode, str] = {
    FaceVisibilityMode.FRONTAL: "face clearly visible",
    FaceVisibilityMode.THREE_QUARTER: "three-quarter view",
    FaceVisibilityMode.PROFILE: "side profile view",
    FaceVisibilityMode.REAR: "seen from behind",
    FaceVisibilityMode.SILHOUETTE: "backlit silhouette",
    FaceVisibilityMode.OBSCURED: "face partially obscured",
    FaceVisibilityMode.HANDS_DETAIL: "focused on hands and detail",
    FaceVisibilityMode.NONE: "",
}

_CAMERA_MOVE_PHRASES: dict[CameraMove, str] = {
    CameraMove.STATIC: "Steady locked-off camera.",
    CameraMove.SLOW_PUSH_IN: "Slow steady camera push-in.",
    CameraMove.SLOW_PULL_BACK: "Slow steady camera pull-back.",
    CameraMove.PAN_LEFT: "Smooth camera pan left.",
    CameraMove.PAN_RIGHT: "Smooth camera pan right.",
    CameraMove.TILT_UP: "Smooth camera tilt upward.",
    CameraMove.TILT_DOWN: "Smooth camera tilt downward.",
    CameraMove.TRACK_LATERAL: "Smooth lateral tracking camera move.",
    CameraMove.ORBIT: "Measured arcing camera orbit around subject.",
    CameraMove.HANDHELD_SUBTLE: "Subtle grounded handheld camera movement.",
    CameraMove.CRANE_RISE: "Fluid rising crane move.",
    CameraMove.CRANE_DROP: "Fluid descending crane move.",
}

# Lower-body or full-height staging cues that can pull an image generator out to medium/wide
# framing when paired with a tight close-up framing directive.
_CLOSEUP_LOWER_BODY_STAGING_RE = re.compile(
    r"\b(?:"
    r"stand(?:s|ing)?\s+tall"
    r"|full[- ]body"
    r"|head[- ]to[- ]toe"
    r"|(?:at|by|on|near|across|around|over)\s+(?:his|her|their|the)\s+"
    r"(?:waist|hip|hips|knees?|thighs?|ankles?|feet)"
    r"|(?:crossed|poised|held|resting|slung|strapped|hanging)\s+low\b"
    r"|kneel(?:s|ing)?"
    r"|crouch(?:es|ing)?"
    r")\b",
    re.IGNORECASE,
)

# General background crowd / ensemble references where multi-reference image models tend to
# clone the foreground performer's outfit or accessories onto background extras.
_BACKGROUND_CROWD_RE = re.compile(
    r"\b(?:"
    r"crowds?"
    r"|crowded"
    r"|bystanders?"
    r"|passersby"
    r"|onlookers?"
    r"|spectators?"
    r"|audiences?"
    r"|patrons?"
    r"|(?:cheering|screaming|adoring|concert|crowd\s+of|rowdy|ecstatic|enthusiastic)\s+fans"
    r"|partygoers?"
    r"|clubgoers?"
    r"|shoppers?"
    r"|tourists?"
    r"|choir"
    r"|bartenders?"
    r"|waiters?"
    r"|waitress(?:es)?"
    r"|baristas?"
    r"|congregations?"
    r"|neighbors?"
    r"|workers?"
    r"|commuters?"
    r"|marchers?"
    r"|dancers?"
    r"|guests?"
    r"|villagers?"
    r"|pedestrians?"
    r"|extras"
    r"|background\s+(?:figures?|people|silhouettes?)"
    r"|(?:faceless|shadowed|silhouetted|distant)\s+"
    r"(?:(?:dark|anonymous|backlit|blurred|dim)\s+)?(?:figures|people|silhouettes)"
    r"|column\s+of\s+(?:people|figures?|neighbors?|workers?|marchers?)"
    r")\b",
    re.IGNORECASE,
)

_INFERRED_CAMERA_SOURCES = frozenset({"inferred_motion", "default"})
_PROSE_STATIC_CAMERA_RE = re.compile(
    r"\b(?:steady|static|locked[- ]off|stationary|still|fixed|tripod[- ]locked)\s+camera\b"
    r"|\bcamera\s+(?:holds?|stays?|remains?)\s+(?:steady|still|static|locked|stable)\b",
    re.IGNORECASE,
)


def _prose_moves_camera(action: str) -> bool:
    """True when ``action`` contains unnegated camera-travel wording."""
    return bool(find_camera_move_matches(action or "", include_static=False))


def _camera_move_is_soft_static(resolved: ResolvedShotIntent) -> bool:
    """True when STATIC was only inferred/defaulted, never typed, overlaid or capability-clamped."""
    if resolved.camera_move is not CameraMove.STATIC:
        return False
    if any(c.axis == "camera_move" for c in resolved.clamps):
        return False
    source = next((t.source for t in resolved.trace if t.axis == "camera_move"), "default")
    return source in _INFERRED_CAMERA_SOURCES


def _should_suppress_camera_clause(resolved: ResolvedShotIntent, text: str) -> bool:
    """Suppress governed STATIC clause when soft-static meets moving prose or static repeats it."""
    if resolved.camera_move is not CameraMove.STATIC or any(
        c.axis == "camera_move" for c in resolved.clamps
    ):
        return False
    if _PROSE_STATIC_CAMERA_RE.search(text or ""):
        return True
    return _camera_move_is_soft_static(resolved) and _prose_moves_camera(text)


# Tiny permanent prose-hygiene regex floor (strictly bounded, never a patchwork of contradictions).
_MULTI_SPACE_RE = re.compile(r"\s+")
_SENTENCE_CAP_RE = re.compile(r"(^|[.!?]\s+)([a-z])")
_DOUBLE_PUNCT_RE = re.compile(r"(?<!\.)([,;!?])\s*[,;!?]+|(?<!\.)\.\.(?!\.)")
_PERIOD_COMMA_JOIN_RE = re.compile(r"(?<!\.)\.\s*([,;])")
_PUNCT_SAFE_ABBREVS = frozenset(
    {
        "dr.",
        "mr.",
        "ms.",
        "mrs.",
        "st.",
        "jr.",
        "sr.",
        "ave.",
        "blvd.",
        "rd.",
        "inc.",
        "ltd.",
        "co.",
        "corp.",
        "mt.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
    }
)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,;!?]|\.(?!\.\.))")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_BRACKET_TAG_RE = re.compile(r"\[(?:PIN:[^\]]+|BOOKEND:[^\]]+|Diegetic\s+Typography)\]", re.I)
_NO_TEXT_CLAUSE_RE = re.compile(
    r",?\s*\bno\s+(?:text\s+overlays?|readable\s+text|text|subtitles|signage)\b",
    re.IGNORECASE,
)
_DUPLICATE_FRAMING_LEAD_RE = re.compile(
    r"^(?:extreme\s+wide|establishing\s+wide|wide\s+shot|full[- ]body\s+shot|"
    r"medium\s+close[- ]up|medium\s+shot|close[- ]up)(?:\s+shot)?(?:\s+of)?[,:\s-]+",
    re.IGNORECASE,
)
_SENTENCE_START = r"(?:^|(?<=[.!?])\s+)"
_POSSESSIVE_PRE_RE = re.compile(
    r"(?:\b(?:his|her|their|my|our|your)|[A-Za-z0-9]['\u2019]s)\s+\Z",
    re.IGNORECASE,
)
_FRAMING_LABEL = (
    r"(?:(?:extreme|tight|macro)\s+close[- ]up(?:\s+(?:shot|macro|view|frame))?|"
    r"close[- ]up(?:\s+(?:macro|shot|view|frame))?|"
    r"medium\s+close[- ]up(?:\s+(?:shot|view|frame))?|"
    r"medium\s+close(?:\s+(?:shot|view|frame))?|"
    r"extreme\s+wide(?:\s+(?:shot|view|frame))?|"
    r"(?:one[- ]point(?:\s+perspective)?|symmetrical|low[- ]angle|high[- ]angle|"
    r"static|locked[- ]off|overhead|establishing)\s+wide(?:\s+(?:shot|view|frame))?|"
    r"wide[- ]angle(?:\s+head[- ]and[- ]shoulders)?\s+(?:shot|view|frame)|"
    r"(?:establishing\s+)?wide\s+"
    r"(?:(?:establishing|static|locked|still|steady|slow|cinematic|aerial)\s+){0,2}(?:shot|view|frame)|"
    r"bird['\u2019]?s[- ]eye\s+(?:view|shot|frame)|"
    r"vast\s+panoramic\s+(?:vista|view|shot)|"
    r"establishing\s+(?:shot|view|frame)|"
    r"full[- ]body(?:\s+(?:shot|view|frame))?|"
    r"long\s+shot|mid[- ]shot|medium\s+(?:wide\s+)?(?:shot|view|frame)|"
    r"(?:waist|chest)[- ]up(?:\s+(?:shot|view|frame))?|"
    r"head[- ]and[- ]shoulders(?:\s+(?:shot|portrait|view|frame))?|"
    r"tight\s+portrait|detail\s+(?:shot|view)|insert(?:\s+(?:shot|view)|(?=\s+of\b)))"
)
# Legacy prose often restates (or contradicts) the governed framing: "Framing is close_up.",
# "A wide shot of the chamber...". The typed axis owns framing, so these labels are removed.
_PROSE_FRAMING_SENTENCE_RE = re.compile(
    _SENTENCE_START + r"(?:the\s+)?framing\s+is\s+[^.!?]{0,40}[.!?]", re.IGNORECASE
)
_PROSE_FRAMING_LEAD_RE = re.compile(
    _SENTENCE_START
    + r"(?:(?:a|an|the)\s+)?(?:(?:slow|static|steady|tight|intimate|sweeping|dramatic)\s+)?"
    + _FRAMING_LABEL
    + r"(?:\s+(?:of|showing|featuring|on|capturing))?[,:\s-]+",
    re.IGNORECASE,
)
_PROSE_FRAMING_INLINE_RE = re.compile(
    r"\b(?:(?:a|an|the)\s+)?" + _FRAMING_LABEL + r"\s+framing\b[,]?\s*", re.IGNORECASE
)
# Body-crop clauses owned by Framing; stripped from both still & motion prose (while preserving
# possessive anatomical references such as "his/her/their/performer's head and shoulders").
_PROSE_BODY_CROP_RE = re.compile(
    r"(?:\b(?:framed|cropped)\s+)?\bfrom\s+(?:(?:the|his|her|their)\s+)?"
    r"(?:upper\s+)?(?:waist|chest)\s+up\b[,]?\s*"
    r"|\bframed\s+head[- ]and[- ]shoulders\b[,]?\s*"
    r"|\bhead[- ]and[- ]shoulders\s+(?:shot|portrait|framing|view|crop)\b[,]?\s*"
    r"|\bfull[- ]body(?:\s+(?:shot|view|frame|framing))?\b[,]?\s*",
    re.IGNORECASE,
)
_PROSE_COLLARBONE_CROP_RE = re.compile(
    r"(?:\b(?:framed|cropped)\s+)?\bfrom\s+just\s+above\s+"
    r"(?:\S+\s+){1,5}to\s+"
    r"(?:\S+\s+){0,4}collarbone\b[,]?\s*",
    re.IGNORECASE,
)


def _scrub_prose_body_crops(text: str) -> str:
    """Drop explicit body-crop phrases owned by ``Framing`` while keeping possessive anatomy."""
    if not text:
        return text
    out = _PROSE_BODY_CROP_RE.sub("", text)
    if "collarbone" in out.lower():
        out = _PROSE_COLLARBONE_CROP_RE.sub("", out)
    # ``(?<!\s)`` anchors each attempt at the start of a whitespace run, so a long run that is
    # not followed by punctuation is scanned once (O(n)) instead of once per start (O(n^2)).
    out = re.sub(r"(?<!\s)\s+([,.;!?])", r"\1", out)
    out = _MULTI_SPACE_RE.sub(" ", out).strip(" ,;:-")
    return _SENTENCE_CAP_RE.sub(lambda m: m.group(1) + m.group(2).upper(), out)


def _scrub_prose_framing(text: str) -> str:
    """Drop prose framing labels so the governed framing clause is the single source of truth."""
    if not text:
        return text
    out = _PROSE_FRAMING_SENTENCE_RE.sub(" ", humanize_schema_enums(text))

    def _lead(match: re.Match[str]) -> str:
        # Guard possessive anatomical "His head and shoulders..." if ever at sentence start.
        # Inspect only a bounded lookback before the trailing whitespace to stay O(1) per match.
        pos = match.start()
        if pos > 0 and out[pos - 1].isspace():
            ws = pos
            while ws > 0 and out[ws - 1].isspace():
                ws -= 1
            if _POSSESSIVE_PRE_RE.search(out[max(0, ws - 16) : ws] + " "):
                return match.group(0)
        return " " if pos > 0 else ""

    out = _PROSE_FRAMING_LEAD_RE.sub(_lead, out)
    out = _PROSE_FRAMING_INLINE_RE.sub("", out)
    out = _scrub_prose_body_crops(out)
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    # Re-capitalize sentence starts exposed by the removal.
    return _SENTENCE_CAP_RE.sub(lambda m: m.group(1) + m.group(2).upper(), out)


_DANGLING_TAIL_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?:"
    r"a|an|the|in|on|at|by|for|with|of|and|or|but|nor|as|to|from|into|onto|upon|"
    r"toward|towards|through|throughout|across|along|around|amid|among|against|"
    r"above|below|beneath|beside|between|beyond|near|under|underneath|over|within|"
    r"during|without|via|while|when|where|until|because|though|although|whereas|"
    r"unless|that|which|who|whose|his|her|their|its|my|our|your"
    r")\s*\Z",
    re.IGNORECASE,
)
# Incomplete trailing subordinate clause left by a mid-clause word cut (e.g. "...to the lens
# while mist" or "...across the floor when the fog"). Preserves valid participial clauses such as
# "while singing" and prepositional time phrases such as "before dawn".
_DANGLING_SUBORDINATE_TAIL_RE = re.compile(
    r"(?:,\s*|\s)(?:while|when|where|because|though|although|whereas|unless)\s+"
    r"(?:(?:a|an|the|his|her|their|its|this|that|these|those|my|our|your)\s+)?"
    r"(?!\w+ing\b)[A-Za-z][A-Za-z'-]*\s*\Z",
    re.IGNORECASE,
)
_WEAK_SPIN_RE = re.compile(r"\b(?:rapid|fast|full[- ]body)\s+spin(?:ning)?\b", re.IGNORECASE)
_WEAK_HANDOFF_RE = re.compile(r"\b(?:passes?|hands?\s+over|tosses?)\b", re.IGNORECASE)
_WEAK_MIRROR_RE = re.compile(r"\b(?:mirror\s+reflection|reflected\s+in\s+the\s+mirror)\b", re.I)


def _ensure_period(clause: str) -> str:
    text = clause.strip()
    if not text:
        return ""
    if text[-1] in ".!?":
        return text
    return f"{text}."


_ENUM_HUMAN_OVERRIDES: dict[str, str] = {
    "close_up": "close-up",
    "medium_close": "medium close-up",
    "extreme_close_up": "extreme close-up",
    "over_the_shoulder": "over-the-shoulder",
    "slow_push_in": "slow push-in",
    "slow_pull_back": "slow pull-back",
    "eye_level": "eye-level",
    "worms_eye": "worm's-eye",
}
_SCHEMA_ENUM_WORDS: dict[str, str] = {
    member.value: _ENUM_HUMAN_OVERRIDES.get(member.value, member.value.replace("_", " "))
    for enum_cls in (
        Framing,
        CameraMove,
        CameraAnglePreset,
        FaceVisibilityMode,
        MouthStateMode,
        ShotType,
    )
    for member in enum_cls
    if "_" in member.value
}
_SCHEMA_ENUM_WORDS.update({k: v for k, v in _ENUM_HUMAN_OVERRIDES.items()})
_SCHEMA_ENUM_RE = re.compile(
    r"\b("
    + "|".join(sorted((re.escape(k) for k in _SCHEMA_ENUM_WORDS), key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)


def humanize_schema_enums(text: str) -> str:
    """Rewrite raw snake_case schema values (``medium_close``) leaked by prose into plain words."""

    def _sub(match: re.Match[str]) -> str:
        word = _SCHEMA_ENUM_WORDS[match.group(1).lower()]
        return word[:1].upper() + word[1:] if match.group(1)[:1].isupper() else word

    return _SCHEMA_ENUM_RE.sub(_sub, text)


def is_safe_period_comma_abbrev(text: str, dot_index: int) -> bool:
    """True when ``text[dot_index]`` ends an abbreviation/initial (``St.,``, ``Dr.,``, ``J.,``)."""
    start = dot_index
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    token = text[start : dot_index + 1].lstrip("([\"'\u2018\u201c")
    if not token.endswith("."):
        return False
    if token.lower() in _PUNCT_SAFE_ABBREVS:
        return True
    if len(token) == 2 and token[0].isalpha() and token[0].isupper():
        return True
    return len(token) >= 4 and token[-2].isalpha() and token[-3] == "."


def _clean_period_comma_joins(text: str) -> str:
    """Replace malformed ``.,`` / ``.;`` joins while preserving abbreviations like ``St.,``."""
    if "." not in text:
        return text

    def _sub(match: re.Match[str]) -> str:
        if is_safe_period_comma_abbrev(text, match.start()):
            return match.group(0)
        return match.group(1)

    return _PERIOD_COMMA_JOIN_RE.sub(_sub, text)


def _polish_hygiene(text: str) -> str:
    cleaned = _CTRL_CHARS_RE.sub(" ", text)
    cleaned = humanize_schema_enums(cleaned)
    cleaned = _BRACKET_TAG_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _DOUBLE_PUNCT_RE.sub(lambda m: m.group(1) or ".", cleaned)
    cleaned = _clean_period_comma_joins(cleaned)
    cleaned = _DOUBLE_PUNCT_RE.sub(lambda m: m.group(1) or ".", cleaned)
    return cleaned.strip()


def trim_prompt_cleanly(text: str, max_chars: int) -> str:
    """Trim text cleanly at sentence or word boundaries without leaving dangling articles."""
    cleaned = _polish_hygiene(text)
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[:max_chars]
    # Prefer cutting at the last complete sentence boundary if it preserves >= 55% of budget.
    for sep in (". ", "! ", "? "):
        idx = window.rfind(sep)
        if idx >= int(max_chars * 0.55):
            return window[: idx + 1].strip()
    raw_cut = window[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    cut = _strip_dangling_tail(raw_cut) or raw_cut
    return _ensure_period(cut) if cut else _ensure_period(cleaned[: max_chars - 1].strip())


def _strip_dangling_tail(text: str) -> str:
    """Repeatedly drop trailing function words and truncated subordinate fragments."""
    prev = None
    out = text.rstrip(" ,;:-")
    while out != prev:
        prev = out
        candidate = _DANGLING_SUBORDINATE_TAIL_RE.sub("", out).rstrip(" ,;:-")
        if candidate:
            out = candidate
        candidate = _DANGLING_TAIL_RE.sub("", out).rstrip(" ,;:-")
        if candidate:
            out = candidate
    return out


def _trim_words_cleanly(text: str, max_words: int) -> str:
    """Bound ``text`` to ``max_words``, preferring complete sentences or clauses that fit."""
    words = text.split()
    if len(words) <= max_words:
        return text
    head = " ".join(words[:max_words])
    min_keep = max(1, int(max_words * 0.55))
    for sep in (". ", "! ", "? "):
        idx = head.rfind(sep)
        if idx >= 0 and len(head[: idx + 1].split()) >= min_keep:
            return head[: idx + 1].strip()
    if head.endswith((".", "!", "?")) and len(words) > max_words:
        return head
    for sep in ("; ", ", "):
        idx = head.rfind(sep)
        if idx >= 0 and len(head[:idx].split()) >= min_keep:
            clause_cut = _strip_dangling_tail(head[:idx])
            if clause_cut:
                return _ensure_period(clause_cut)
    trimmed = _strip_dangling_tail(head)
    return _ensure_period(trimmed) if trimmed else _ensure_period(head)


BudgetTier = Literal["governed", "refs", "identity", "action", "environment", "setting", "flavor"]

_BUDGET_TIER_RANK: dict[BudgetTier, int] = {
    "governed": 0,
    "refs": 1,
    "identity": 2,
    "action": 3,
    "environment": 4,
    "setting": 5,
    "flavor": 6,
}
# Pass 2 all-or-nothing upgrade priority: action first, then unplated environment, then identity,
# then setting (plated lighting + style).
_UPGRADE_TIER_RANK: dict[BudgetTier, int] = {
    "governed": 0,
    "refs": 1,
    "action": 2,
    "environment": 3,
    "identity": 4,
    "setting": 5,
    "flavor": 6,
}


@dataclass(frozen=True)
class BudgetClause:
    """One prompt clause annotated with its eviction priority tier and optional compact form."""

    text: str
    tier: BudgetTier
    label: str = ""
    compact_text: str = ""
    upgrade_max_words: int | None = None


@dataclass
class _NormalizedClause:
    idx: int
    tier: BudgetTier
    label: str
    full_clause: str
    full_words: int
    compact_clause: str = ""
    compact_words: int = 0
    upgrade_max_words: int | None = None


def _try_trim_clause(
    clause: str,
    *,
    tier: BudgetTier,
    has_admitted: bool,
    rem_words: int,
    rem_chars: int | None,
) -> str | None:
    """Trim an oversized action/environment (or sole) clause into remaining budget cleanly."""
    can_trim = (
        (tier in ("action", "environment") or not has_admitted)
        and rem_words >= (1 if not has_admitted else 6)
        and (rem_chars is None or rem_chars >= (12 if not has_admitted else 36))
    )
    if not can_trim:
        return None
    trimmed = _trim_words_cleanly(clause, rem_words)
    if rem_chars is not None and len(trimmed) > rem_chars:
        trimmed = trim_prompt_cleanly(trimmed, rem_chars)
    is_bare_header = has_admitted and trimmed.rstrip(".!?").lower() in {
        "setting:",
        "setting",
        "lighting:",
        "lighting",
    }
    if not (trimmed and not is_bare_header and len(trimmed.split()) <= rem_words):
        return None
    return trimmed if (rem_chars is None or len(trimmed) <= rem_chars) else None


def _fit_two_pass_budget(
    normalized: list[_NormalizedClause],
    *,
    effective_max_words: int,
    effective_max_chars: int | None,
) -> tuple[str, list[ClampRecord]]:
    """Two-pass budget packer: Pass 1 floors -> Pass 1b trim -> Pass 2 upgrades -> Pass 3 flavor."""
    clamps: list[ClampRecord] = []
    admitted: dict[int, tuple[_NormalizedClause, str, int, bool]] = {}
    word_total = 0
    char_total = 0

    def _rec(
        label: str,
        req: str,
        to: str,
        reason: str,
        c: Literal["prompt_budget", "prompt_compacted"] = "prompt_budget",
    ) -> None:
        clamps.append(
            ClampRecord(
                axis=f"budget:{label}", requested=req, clamped_to=to, constraint=c, reason=reason
            )
        )

    def _fits(w: int, c: int, sep: int, cap_w: int = effective_max_words) -> bool:
        return (word_total + w) <= cap_w and (
            effective_max_chars is None or (char_total + c + sep) <= effective_max_chars
        )

    non_flavor = sorted(
        (item for item in normalized if item.tier != "flavor"),
        key=lambda item: (_BUDGET_TIER_RANK[item.tier], item.idx),
    )
    flavor_items = [item for item in normalized if item.tier == "flavor"]

    # Group non-flavor clauses by tier rank so trimmable higher-priority tiers (action,
    # environment) resolve before lower-priority tiers (setting) can consume remaining words.
    tier_groups: list[list[_NormalizedClause]] = []
    for item in non_flavor:
        if (
            not tier_groups
            or _BUDGET_TIER_RANK[tier_groups[-1][0].tier] != _BUDGET_TIER_RANK[item.tier]
        ):
            tier_groups.append([item])
        else:
            tier_groups[-1].append(item)

    # Pass 1: admit compact floors (or full text when no compact_text is set) strictly tier by tier.
    for group in tier_groups:
        tier_deferred: list[_NormalizedClause] = []
        for item in group:
            use_compact = bool(item.compact_clause)
            floor_clause = item.compact_clause if use_compact else item.full_clause
            floor_words = item.compact_words if use_compact else item.full_words
            sep = 1 if admitted else 0
            if _fits(floor_words, len(floor_clause), sep):
                admitted[item.idx] = (item, floor_clause, floor_words, use_compact)
                word_total += floor_words
                char_total += len(floor_clause) + sep
            elif item.tier == "governed":
                cap_str = f"{effective_max_words}w/{effective_max_chars or 'unbounded'}c"
                _rec(
                    item.label,
                    f"{floor_words}w/{len(floor_clause)}c",
                    "governed_over_budget",
                    f"Governed clause {item.label!r} ({floor_words}w/{len(floor_clause)}c) "
                    f"exceeded budget ({cap_str}).",
                )
                if not admitted:
                    trimmed = _trim_words_cleanly(floor_clause, effective_max_words)
                    if effective_max_chars is not None and len(trimmed) > effective_max_chars:
                        trimmed = trim_prompt_cleanly(trimmed, effective_max_chars)
                    if trimmed:
                        tw = len(trimmed.split())
                        admitted[item.idx] = (item, trimmed, tw, False)
                        word_total, char_total = tw, len(trimmed)
            else:
                tier_deferred.append(item)

        # Cleanly trim unadmitted trimmable clauses (action/environment/sole) before lower tiers.
        cap_str = f"{effective_max_words}w/{effective_max_chars or 'unbounded'}c"
        for item in tier_deferred:
            floor_clause = item.compact_clause or item.full_clause
            sep = 1 if admitted else 0
            rem_chars = (
                (effective_max_chars - char_total - sep)
                if effective_max_chars is not None
                else None
            )
            trimmed_deferred = _try_trim_clause(
                floor_clause,
                tier=item.tier,
                has_admitted=bool(admitted),
                rem_words=effective_max_words - word_total,
                rem_chars=rem_chars,
            )
            if trimmed_deferred is not None:
                tw = len(trimmed_deferred.split())
                admitted[item.idx] = (item, trimmed_deferred, tw, False)
                word_total += tw
                char_total += len(trimmed_deferred) + sep
                _rec(
                    item.label,
                    f"{item.full_words}w",
                    f"trimmed:{tw}w",
                    f"Trimmed {item.tier} clause {item.label!r} ({item.full_words}w -> {tw}w) "
                    f"to fit {cap_str}.",
                )
            else:
                _rec(
                    item.label,
                    f"{item.full_words}w",
                    "dropped",
                    f"Dropped {item.tier} clause {item.label!r} ({item.full_words}w) "
                    f"to fit {cap_str} budget.",
                )

    # Pass 2: all-or-nothing upgrades from compact_clause -> full_clause.
    for item, active_clause, active_words, _ in sorted(
        (entry for entry in admitted.values() if entry[3]),
        key=lambda entry: (_UPGRADE_TIER_RANK[entry[0].tier], entry[0].idx),
    ):
        delta_w = item.full_words - active_words
        delta_c = len(item.full_clause) - len(active_clause)
        cap_w = (
            min(effective_max_words, item.upgrade_max_words)
            if (item.upgrade_max_words is not None and delta_w > 0)
            else effective_max_words
        )
        if _fits(delta_w, delta_c, 0, cap_w=cap_w):
            admitted[item.idx] = (item, item.full_clause, item.full_words, False)
            word_total += delta_w
            char_total += delta_c
        else:
            _rec(
                item.label,
                f"{item.full_words}w",
                f"compacted:{active_words}w",
                f"Compacted {item.tier} clause {item.label!r} "
                f"({item.full_words}w -> {active_words}w) within {cap_w}w budget.",
                "prompt_compacted",
            )

    # Pass 3: admit flavor clauses with whatever budget remains.
    for item in flavor_items:
        sep = 1 if admitted else 0
        if _fits(item.full_words, len(item.full_clause), sep):
            admitted[item.idx] = (item, item.full_clause, item.full_words, False)
            word_total += item.full_words
            char_total += len(item.full_clause) + sep
        elif item.compact_clause and _fits(item.compact_words, len(item.compact_clause), sep):
            admitted[item.idx] = (item, item.compact_clause, item.compact_words, True)
            word_total += item.compact_words
            char_total += len(item.compact_clause) + sep
            _rec(
                item.label,
                f"{item.full_words}w",
                f"compacted:{item.compact_words}w",
                f"Compacted flavor clause {item.label!r} "
                f"({item.full_words}w -> {item.compact_words}w).",
                "prompt_compacted",
            )
        else:
            _rec(
                item.label,
                f"{item.full_words}w",
                "dropped",
                f"Dropped flavor clause {item.label!r} ({item.full_words}w).",
            )

    joined = _polish_hygiene(" ".join(admitted[k][1] for k in sorted(admitted)))
    if effective_max_chars is not None and len(joined) > effective_max_chars:
        joined = trim_prompt_cleanly(joined, effective_max_chars)
    return joined, clamps


def fit_prompt_budget_with_report(
    clauses: Sequence[BudgetClause | str],
    *,
    max_words: int,
    max_chars: int | None = None,
) -> tuple[str, list[ClampRecord]]:
    """Pack clauses by priority tier within word and char budgets, reporting every drop.

    Priority order: ``governed`` > ``refs`` > ``identity`` > ``action`` > ``setting`` > ``flavor``.
    Admitted clauses are emitted in their original natural display order. Governed clauses are
    never evicted by lower-tier prose; if governed clauses alone exceed ``max_words`` or
    ``max_chars``, a ``governed_over_budget`` ``ClampRecord`` is emitted without exceeding
    ``max_chars``. When any clause sets a shorter ``compact_text``, a two-pass packer admits
    compact floors first and then performs all-or-nothing upgrades; when no clause sets
    ``compact_text``, the original single-pass packer executes unchanged.
    """
    effective_max_words = max(1, int(max_words))
    effective_max_chars: int | None = (
        int(max_chars) if max_chars is not None and int(max_chars) > 0 else None
    )

    normalized: list[tuple[int, BudgetTier, str, str, int]] = []
    rich_normalized: list[_NormalizedClause] = []
    has_tiers = False
    has_compact = False
    for raw_item in clauses:
        if isinstance(raw_item, BudgetClause):
            has_tiers = True
            raw_text = raw_item.text
            tier: BudgetTier = raw_item.tier
            label = raw_item.label or raw_item.tier
            raw_compact = raw_item.compact_text
            upgrade_max = raw_item.upgrade_max_words
        else:
            raw_text = raw_item
            tier = "action"
            label = "clause"
            raw_compact = ""
            upgrade_max = None
        clause = _polish_hygiene(raw_text)
        if not clause:
            continue
        clause = _ensure_period(clause)
        words = len(clause.split())
        idx = len(normalized)
        normalized.append((idx, tier, label, clause, words))

        compact_clause = ""
        compact_words = 0
        if raw_compact:
            cleaned_c = _polish_hygiene(raw_compact)
            if cleaned_c:
                cleaned_c = _ensure_period(cleaned_c)
                cw = len(cleaned_c.split())
                if cw < words or (
                    effective_max_chars is not None and cw == words and len(cleaned_c) < len(clause)
                ):
                    compact_clause = cleaned_c
                    compact_words = cw
                    has_compact = True
        rich_normalized.append(
            _NormalizedClause(
                idx=idx,
                tier=tier,
                label=label,
                full_clause=clause,
                full_words=words,
                compact_clause=compact_clause,
                compact_words=compact_words,
                upgrade_max_words=upgrade_max,
            )
        )

    if not normalized:
        return "", []

    if has_tiers and has_compact:
        return _fit_two_pass_budget(
            rich_normalized,
            effective_max_words=effective_max_words,
            effective_max_chars=effective_max_chars,
        )

    clamps: list[ClampRecord] = []
    if not has_tiers:
        # Backward-compatible sequential packing for bare list[str] callers.
        kept_seq: list[str] = []
        word_total = 0
        for _, _, label, clause, words in normalized:
            if kept_seq and word_total + words > effective_max_words:
                clamps.append(
                    ClampRecord(
                        axis=f"budget:{label}",
                        requested=f"{words}w",
                        clamped_to="dropped",
                        constraint="prompt_budget",
                        reason=f"Dropped clause ({words}w) to fit {effective_max_words}w budget.",
                    )
                )
                continue
            kept_seq.append(clause)
            word_total += words
        joined = _polish_hygiene(" ".join(kept_seq))
        if word_total > effective_max_words:
            joined = _trim_words_cleanly(joined, effective_max_words)
        if effective_max_chars is not None and len(joined) > effective_max_chars:
            joined = trim_prompt_cleanly(joined, effective_max_chars)
        return joined, clamps

    # Priority-ordered admission preserving original display order on output.
    ordered_by_priority = sorted(
        normalized,
        key=lambda item: (_BUDGET_TIER_RANK[item[1]], item[0]),
    )
    admitted: list[tuple[int, BudgetTier, str, str, int]] = []
    word_total = 0
    char_total = 0

    for item in ordered_by_priority:
        idx, tier, label, clause, words = item
        sep_chars = 1 if admitted else 0
        added_chars = len(clause) + sep_chars
        fits_words = (word_total + words) <= effective_max_words
        fits_chars = (
            effective_max_chars is None or (char_total + added_chars) <= effective_max_chars
        )

        if fits_words and fits_chars:
            admitted.append(item)
            word_total += words
            char_total += added_chars
            continue

        if tier == "governed":
            clamps.append(
                ClampRecord(
                    axis=f"budget:{label}",
                    requested=f"{words}w/{len(clause)}c",
                    clamped_to="governed_over_budget",
                    constraint="prompt_budget",
                    reason=(
                        f"Governed clause {label!r} ({words}w/{len(clause)}c) exceeded "
                        f"budget ({effective_max_words}w/{effective_max_chars or 'unbounded'}c)."
                    ),
                )
            )
            if not admitted:
                # Never return an empty prompt when even the first governed clause is oversized.
                trimmed = _trim_words_cleanly(clause, effective_max_words)
                if effective_max_chars is not None and len(trimmed) > effective_max_chars:
                    trimmed = trim_prompt_cleanly(trimmed, effective_max_chars)
                if trimmed:
                    admitted.append((idx, tier, label, trimmed, len(trimmed.split())))
                    word_total = len(trimmed.split())
                    char_total = len(trimmed)
            continue

        # Trim oversized action/environment clauses (or the sole clause when nothing is admitted)
        # to fit the remaining budget rather than discarding the entire scene or setting/lighting.
        rem_words = effective_max_words - word_total
        rem_chars = (
            (effective_max_chars - char_total - sep_chars)
            if effective_max_chars is not None
            else None
        )
        can_trim = (
            (tier in ("action", "environment") or not admitted)
            and rem_words >= (1 if not admitted else 6)
            and (rem_chars is None or rem_chars >= (12 if not admitted else 36))
        )
        if can_trim:
            trimmed = _trim_words_cleanly(clause, rem_words)
            if rem_chars is not None and len(trimmed) > rem_chars:
                trimmed = trim_prompt_cleanly(trimmed, rem_chars)
            trimmed_words = len(trimmed.split())
            is_bare_header = bool(admitted) and trimmed.rstrip(".!?").lower() in (
                "setting:",
                "setting",
                "lighting:",
                "lighting",
            )
            if (
                trimmed
                and not is_bare_header
                and trimmed_words <= rem_words
                and (rem_chars is None or len(trimmed) <= rem_chars)
            ):
                admitted.append((idx, tier, label, trimmed, trimmed_words))
                word_total += trimmed_words
                char_total += len(trimmed) + sep_chars
                clamps.append(
                    ClampRecord(
                        axis=f"budget:{label}",
                        requested=f"{words}w",
                        clamped_to=f"trimmed:{trimmed_words}w",
                        constraint="prompt_budget",
                        reason=(
                            f"Trimmed {tier} clause {label!r} ({words}w -> {trimmed_words}w) "
                            f"to fit remaining {effective_max_words}w/"
                            f"{effective_max_chars or 'unbounded'}c budget."
                        ),
                    )
                )
                continue

        clamps.append(
            ClampRecord(
                axis=f"budget:{label}",
                requested=f"{words}w",
                clamped_to="dropped",
                constraint="prompt_budget",
                reason=(
                    f"Dropped {tier} clause {label!r} ({words}w) to preserve higher-priority "
                    f"clauses within {effective_max_words}w/"
                    f"{effective_max_chars or 'unbounded'}c budget."
                ),
            )
        )

    admitted.sort(key=lambda item: item[0])
    joined = _polish_hygiene(" ".join(item[3] for item in admitted))
    if effective_max_chars is not None and len(joined) > effective_max_chars:
        joined = trim_prompt_cleanly(joined, effective_max_chars)
    return joined, clamps


def fit_prompt_budget(
    clauses: Sequence[BudgetClause | str],
    *,
    max_words: int,
    max_chars: int | None = None,
) -> str:
    """Assemble priority-ordered clauses within word and character budgets cleanly."""
    joined, _ = fit_prompt_budget_with_report(clauses, max_words=max_words, max_chars=max_chars)
    return joined


_ORDINALS: tuple[str, ...] = (
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
)


def still_ref_role_description(
    role_name: str,
    *,
    prop_name: str | None = None,
    fallback_wardrobe: bool = False,
    shows_performers: bool = True,
    characters: Sequence[object] = (),
    hands_detail: bool = False,
) -> str | None:
    """Describe one attached reference slot using its exact bound workflow role name."""

    def _char_name(slot_index: int) -> str | None:
        if 0 <= slot_index < len(characters):
            name = getattr(characters[slot_index], "name", "")
            if isinstance(name, str) and name.strip():
                return name.strip()
        return None

    if role_name == "repair_source":
        return (
            "the current rendered frame to edit (preserve its composition, framing, "
            "lighting, and unchanged regions)"
        )
    if role_name == "markup_image":
        return "the annotated edit markup showing the exact regions to modify"
    if role_name == "reference_image":
        cname = _char_name(0)
        if hands_detail:
            label = f"{cname}'s" if cname else "the subject's"
            return (
                f"{label} appearance (skin tone and sleeve/wrist detail only; "
                "hands-only framing with face and head out of frame)"
            )
        if fallback_wardrobe:
            label = f"{cname}'s" if cname else "the subject's"
            return f"{label} face and hair (wearing the outfit described above)"
        if cname:
            return f"{cname}'s appearance and wardrobe"
        return "the performer's identity and wardrobe"
    if role_name == "reference_face":
        cname = _char_name(0)
        if cname:
            return f"{cname}'s close-up facial features and likeness"
        return "the performer's exact close-up facial features and likeness"
    if role_name == "reference_profile":
        cname = _char_name(0)
        if cname:
            return f"{cname}'s side profile view"
        return "the performer's side profile view"
    if role_name == "reference_three_quarter":
        cname = _char_name(0)
        if cname:
            return f"{cname}'s three-quarter view"
        return "the performer's three-quarter view"
    if role_name == "set_image":
        return (
            "the location environment for the performers"
            if shows_performers
            else "the location environment"
        )
    if role_name == "previous_frame":
        return "the previous shot's ending frame for scene and lighting continuity"
    if role_name == "sketch_image":
        return "the rough spatial composition layout sketch"
    if role_name == "set_spot_image":
        return "the spatial spot plate for location lighting and placement"
    if role_name == "grade_ref_image":
        return "the color grade reference (match palette, contrast, and tonal look)"
    if role_name == "lighting_anchor_image":
        return (
            "the preceding shot's approved still for lighting, color temperature, and "
            "atmosphere continuity"
        )
    if role_name.startswith("reference_image_") and role_name.endswith("_face"):
        idx_str = role_name.removeprefix("reference_image_").removesuffix("_face")
        slot_num = int(idx_str) - 1 if idx_str.isdigit() else -1
        cname = _char_name(slot_num)
        if cname:
            return f"{cname}'s close-up facial features"
        return f"performer #{idx_str}'s close-up facial features"
    if role_name.startswith("reference_image_"):
        idx_str = role_name.removeprefix("reference_image_")
        slot_num = int(idx_str) - 1 if idx_str.isdigit() else -1
        cname = _char_name(slot_num)
        if hands_detail:
            label = f"{cname}'s" if cname else f"performer #{idx_str}'s"
            return (
                f"{label} appearance (skin tone and sleeve/wrist detail only; "
                "hands-only framing with face and head out of frame)"
            )
        if cname:
            return f"{cname}'s appearance and wardrobe"
        return f"performer #{idx_str}'s face, hair, and wardrobe"
    if role_name.startswith("reference_face_"):
        idx_str = role_name.removeprefix("reference_face_")
        slot_num = int(idx_str) - 1 if idx_str.isdigit() else -1
        cname = _char_name(slot_num)
        if cname:
            return f"{cname}'s close-up facial features"
        return f"performer #{idx_str}'s close-up facial features"
    if role_name == "prop_image" or role_name.startswith("prop_image_"):
        if prop_name:
            return f"the hero prop ({prop_name})"
        return "the hero prop"
    return None


_ENV_REF_ROLES = frozenset(
    {"set_image", "set_spot_image", "previous_frame", "lighting_anchor_image"}
)
_CHAR_IMAGE_REF_PREFIXES = (
    "reference_image",
    "reference_face",
    "reference_profile",
    "reference_three_quarter",
)
_CHAR_REF_PREFIXES = (*_CHAR_IMAGE_REF_PREFIXES, "reference_video")


def _is_char_image_ref(role: str) -> bool:
    return role.startswith(_CHAR_IMAGE_REF_PREFIXES)


def has_character_ref(bound_references: Sequence[str] | None) -> bool:
    """True when ``bound_references`` contains at least one character identity reference role."""
    if not bound_references:
        return False
    return any(role.startswith(_CHAR_REF_PREFIXES) for role in bound_references)


def _render_references(
    bound_references: Sequence[str] | None,
    *,
    bound_prop_names: Mapping[str, str] | None,
    notation: str,
    shows_performers: bool,
    fallback_wardrobe: bool = False,
    sketch_guidance: str = "",
    characters: Sequence[object] = (),
    for_motion: bool = False,
    plate_attached: bool = False,
    hands_detail: bool = False,
    has_setting_clause: bool = False,
) -> str:
    clean_sketch = sketch_guidance.strip()
    active: list[tuple[str, str]] = []
    has_previz = False
    has_set_ref = False
    has_char_ref = False
    has_env_ref = plate_attached
    for role in bound_references or ():
        if role == "previz_video":
            has_previz = True
            continue
        if role == "set_image":
            has_set_ref = True
        if role in _ENV_REF_ROLES:
            has_env_ref = True
        if _is_char_image_ref(role):
            has_char_ref = True
        prop_name = (bound_prop_names or {}).get(role)
        desc = still_ref_role_description(
            role,
            prop_name=prop_name,
            fallback_wardrobe=fallback_wardrobe,
            shows_performers=shows_performers,
            characters=characters,
            hands_detail=hands_detail,
        )
        if desc is not None:
            active.append((role, desc))

    extra_notes: list[str] = []
    if has_previz and for_motion:
        extra_notes.append("Use the previz reference video to define the pacing and camera motion.")

    if not active:
        if not for_motion and plate_attached:
            extra_notes.append("The attached location plate defines the location environment.")
        if not for_motion and clean_sketch:
            extra_notes.append(f"Framing and blocking guide (from rough sketch): {clean_sketch}.")
        return " ".join(extra_notes)

    if (
        not for_motion
        and notation == "prose"
        and len(active) == 1
        and active[0][0] == "sketch_image"
    ):
        if clean_sketch:
            return f"Framing and blocking guide (from rough sketch): {clean_sketch}."
        return (
            "Match framing, camera angle, and subject blocking to the attached rough "
            "composition sketch."
        )

    parts: list[str] = []
    for slot_idx, (role, desc) in enumerate(active, start=1):
        if for_motion and notation == "prose":
            ord_label = _ORDINALS[slot_idx - 1] if slot_idx <= len(_ORDINALS) else f"#{slot_idx}"
            tag = f"The {ord_label} attached reference image"
            verb = "shows"
        elif notation == "tags":
            tag = f"@image{slot_idx}"
            verb = "shows"
        else:
            tag = f"Picture {slot_idx}"
            verb = "defines"
        if role == "sketch_image" and clean_sketch:
            parts.append(f"{tag} {verb} {desc}")
            extra_notes.append(f"Framing and blocking guide (from rough sketch): {clean_sketch}.")
        else:
            parts.append(f"{tag} {verb} {desc}")

    joined = "; ".join(parts)
    if not for_motion and plate_attached and not has_set_ref:
        extra_notes.append("The attached location plate defines the location environment.")
    if (
        not for_motion
        and has_char_ref
        and not has_env_ref
        and not hands_detail
        and has_setting_clause
    ):
        subject_label = "subjects" if len(characters) >= 2 else "subject"
        extra_notes.append(
            f"Place {subject_label} in the described setting, not the reference backdrop."
        )
    if not for_motion and clean_sketch and not any(r == "sketch_image" for r, _ in active):
        extra_notes.append(f"Framing and blocking guide (from rough sketch): {clean_sketch}.")
    if extra_notes:
        return f"{_ensure_period(joined)} {' '.join(extra_notes)}".strip()
    return joined


def render_reference_legend(
    bound_references: Sequence[str] | None,
    *,
    bound_prop_names: Mapping[str, str] | None = None,
    notation: str = "prose",
    shows_performers: bool = True,
    fallback_wardrobe: bool = False,
    characters: Sequence[object] = (),
    plate_attached: bool = False,
    hands_detail: bool = False,
) -> str:
    """Render an index-synchronized reference legend (``Picture 1..N`` or ``@image1..N``)."""
    return _render_references(
        bound_references,
        bound_prop_names=bound_prop_names,
        notation=notation,
        shows_performers=shows_performers,
        fallback_wardrobe=fallback_wardrobe,
        characters=characters,
        for_motion=False,
        plate_attached=plate_attached,
        hands_detail=hands_detail,
        has_setting_clause=False,
    )


def _render_frame_suffix(
    dialect: PromptDialectSpec | None,
    *,
    aspect: str,
    has_diegetic_text: bool,
) -> str:
    if dialect is None or not dialect.frame_suffix:
        return ""
    rendered = dialect.frame_suffix.replace("{aspect}", aspect)
    if has_diegetic_text and dialect.suppress_no_text_when_diegetic:
        rendered = _NO_TEXT_CLAUSE_RE.sub("", rendered)
        rendered = re.sub(r"\(\s*,\s*", "(", rendered)
        rendered = re.sub(r",\s*\)", ")", rendered)
        rendered = re.sub(r"\(\s*\)", "", rendered)
    return _polish_hygiene(rendered)


def _apply_weak_at_degradation(text: str, weak_at: Sequence[str]) -> str:
    if not text or not weak_at:
        return text
    weak_set = {w.strip().lower() for w in weak_at}
    out = text
    if "rapid_spin" in weak_set:
        out = _WEAK_SPIN_RE.sub("controlled quarter-turn", out)
    if "fine_hand_object_handoff" in weak_set:
        out = _WEAK_HANDOFF_RE.sub("holds steadily", out)
    if "mirror_reflection" in weak_set:
        out = _WEAK_MIRROR_RE.sub("framed beside matte glass", out)
    return _polish_hygiene(out)


_APPEARANCE_ABBREVS = frozenset({"dr.", "mr.", "ms.", "mrs.", "st.", "jr.", "sr."})


def _split_appearance_clauses(cleaned: str) -> list[str]:
    """Split appearance text on top-level commas, semicolons, and sentence periods."""
    clauses: list[str] = []
    cur: list[str] = []
    paren_depth = 0
    for raw_tok in cleaned.split():
        if paren_depth > 0 or "(" in raw_tok or ")" in raw_tok:
            cur.append(raw_tok)
            paren_depth = max(0, paren_depth + raw_tok.count("(") - raw_tok.count(")"))
            if paren_depth == 0 and raw_tok.endswith((",", ";")):
                cur[-1] = raw_tok.rstrip(",;")
                if not cur[-1]:
                    cur.pop()
                if cur:
                    clauses.append(" ".join(cur))
                    cur = []
                continue
            if paren_depth > 0:
                continue
        else:
            parts = raw_tok.replace(";", ",").split(",")
            for idx, part in enumerate(parts):
                if part:
                    cur.append(part)
                if idx < len(parts) - 1 and cur:
                    clauses.append(" ".join(cur))
                    cur = []
        if paren_depth == 0 and cur and cur[-1].endswith("."):
            tok = cur[-1]
            bare = tok.lstrip("([\"'")
            is_abbrev = bare.lower() in _APPEARANCE_ABBREVS
            is_initial = (
                len(bare) >= 2 and bare[-2].isupper() and (len(bare) == 2 or bare[-3] == ".")
            )
            if not is_abbrev and not is_initial:
                stripped = tok.rstrip(".")
                if stripped:
                    cur[-1] = stripped
                else:
                    cur.pop()
                if cur:
                    clauses.append(" ".join(cur))
                    cur = []
    if cur:
        clauses.append(" ".join(cur))
    return [c.strip() for c in clauses if c.strip()]


_STRUCTURAL_JOINER_RE = re.compile(
    r"\s+(?:(?:and|or)\s+)?(?:with|over|under|beneath|against|wearing|featuring)\b",
    re.IGNORECASE,
)
_PREPOSITION_LEAD_WORDS = frozenset({"with", "over", "under", "beneath", "against"})
_COPULA_TAIL_WORDS = frozenset({"is", "are", "was", "were"})
_DET_PRE_WORDS = frozenset({"a", "an", "the", "his", "her", "their", "its", "my", "our", "your"})
_AND_JOIN_RE = re.compile(r"\s+and\s+", re.IGNORECASE)
_AND_FUNC_WORDS: frozenset[str] = frozenset(
    w
    for line in (
        "a an the with over under beneath against in on at of by",
        "for to from across through into onto around beside along and or",
    )
    for w in line.split()
)
_INVARIANT_LEAD_WORDS: frozenset[str] = frozenset(
    {"same", "always", "keep", "consistent", "identical", "matching"}
)


def _strip_invariant_lead(text: str) -> str:
    s = text.strip()
    if ":" in s and s.split(":", 1)[0].strip().lower() in _INVARIANT_LEAD_WORDS:
        return s.split(":", 1)[1].lstrip()
    parts = s.split(None, 1)
    return parts[1].lstrip() if len(parts) == 2 and parts[0].lower() in _INVARIANT_LEAD_WORDS else s


def _paren_depths(text: str) -> list[int]:
    depths: list[int] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        depths.append(depth)
    return depths


def _balance_unclosed_parens(head: str) -> str:
    """Drop an unclosed trailing parenthetical (or unmatched leading '(') after raw slicing."""
    out = head
    while out.count("(") > out.count(")"):
        pos = out.rfind("(")
        trimmed = out[:pos].rstrip(" ,;:-") if pos > 0 else ""
        out = trimmed if trimmed else out[pos + 1 :].lstrip()
    return out


def _split_and_balanced(text: str, *, min_side_words: int = 2) -> list[str]:
    """Split ``text`` on top-level ``' and '`` when both halves have enough content words."""
    if _AND_JOIN_RE.search(text) is None:
        return [text]
    depths = _paren_depths(text) if "(" in text else None
    out: list[str] = []
    cursor = 0
    for m in _AND_JOIN_RE.finditer(text):
        if depths is not None and depths[m.start()] > 0:
            continue
        left, right = text[cursor : m.start()].strip(), text[m.end() :].strip()
        if any(
            sum(1 for w in side.split() if w.strip(".,;:()\"'").lower() not in _AND_FUNC_WORDS)
            < min_side_words
            for side in (left, right)
        ):
            continue
        out.append(left)
        cursor = m.end()
    if tail := text[cursor:].strip():
        out.append(tail)
    return out or [text]


def _split_structural_subphrases(clause: str) -> list[str]:
    """Split a comma-less clause at top-level structural joiners preserving joiners."""
    depths = _paren_depths(clause) if "(" in clause else None
    starts = [
        m.start()
        for m in _STRUCTURAL_JOINER_RE.finditer(clause)
        if depths is None or depths[m.start()] == 0
    ]
    if not starts:
        return [clause.strip()]
    bounds = [0, *starts, len(clause)]
    return [clause[a:b].strip() for a, b in zip(bounds, bounds[1:]) if clause[a:b].strip()]


def _strip_condense_tail(text: str, *, dropped_next: str = "") -> str:
    """Trim dangling function words, copulas, and past participles before a dropped preposition."""
    out = _strip_dangling_tail(text) or text.rstrip(" ,;:-")
    lead_toks = [t for t in dropped_next.lower().split()[:2] if t not in ("and", "or")]
    tokens = out.split()
    if lead_toks and lead_toks[0] in _PREPOSITION_LEAD_WORDS and len(tokens) >= 2:
        last = tokens[-1].strip(".,;:'\"()").lower()
        prev_tok = tokens[-2].strip(".,;:'\"()").lower()
        if (
            len(last) >= 5
            and last.endswith("ed")
            and not last.endswith(("eed", "bed", "shed", "sled"))
            and prev_tok not in _DET_PRE_WORDS
        ):
            tokens.pop()
            if (
                len(tokens) >= 2
                and (adv := tokens[-1].strip(".,;:'\"()").lower()).endswith("ly")
                and len(adv) >= 5
            ):
                tokens.pop()
            out = _strip_dangling_tail(" ".join(tokens)) or " ".join(tokens).rstrip(" ,;:-")
            tokens = out.split()
    while len(tokens) >= 2 and tokens[-1].strip(".,;:'\"()").lower() in _COPULA_TAIL_WORDS:
        tokens.pop()
        out = _strip_dangling_tail(" ".join(tokens)) or " ".join(tokens).rstrip(" ,;:-")
        tokens = out.split()
    return out


def _condense_clauses(text: str, *, max_words: int = 14, soft_slack: int = 4) -> str:
    """Keep leading clauses within ``max_words``, splitting clause 0 only on structural joiners."""
    cleaned = " ".join(text.split()).strip().rstrip(".;,")
    if not cleaned:
        return ""
    words = cleaned.split()
    if len(words) <= max_words:
        return cleaned
    clauses = _split_appearance_clauses(cleaned)
    picked: list[str] = []
    used_words = 0
    for clause in clauses:
        cw = len(clause.split())
        if picked and used_words + cw > max_words:
            break
        if not picked and cw > max_words:
            subphrases = _split_structural_subphrases(clause)
            sub_picked: list[str] = []
            sub_used = 0
            for sub in subphrases:
                sw = len(sub.split())
                if sub_picked and sub_used + sw > max_words:
                    break
                if not sub_picked and sw > max_words + soft_slack:
                    break
                sub_picked.append(sub)
                sub_used += sw
            if sub_picked:
                next_sub = subphrases[len(sub_picked)] if len(sub_picked) < len(subphrases) else ""
                joined_sub = " ".join(sub_picked).rstrip(",;:")
                return _strip_condense_tail(joined_sub, dropped_next=next_sub) or joined_sub
            if cw <= max_words + soft_slack:
                return clause.rstrip(",;:")
            head = _balance_unclosed_parens(" ".join(clause.split()[:max_words]).rstrip(",;:"))
            return _strip_condense_tail(head) or head
        picked.append(clause)
        used_words += cw
    if picked:
        return ", ".join(picked)
    head = _balance_unclosed_parens(" ".join(words[:max_words]).rstrip(",;:"))
    return _strip_condense_tail(head) or head


def _condense_appearance_anchor(text: str, *, max_words: int = 14) -> str:
    """Keep concise distinguishing appearance traits without mid-clause truncation."""
    return _condense_clauses(text, max_words=max_words)


def _split_invariant_phrases(text: str) -> list[str]:
    """Split pinned invariants on ``;,.`` and balanced ``and``, stripping boilerplate leads."""
    raw = _clean_char_piece(text)
    if not raw:
        return []
    phrases: list[str] = []
    seen: set[str] = set()
    for seg in _split_appearance_clauses(raw):
        stripped_seg = _strip_invariant_lead(seg).strip(" .,;:")
        if not stripped_seg:
            continue
        for p_idx, piece in enumerate(_split_and_balanced(stripped_seg, min_side_words=2)):
            cleaned = (_strip_invariant_lead(piece) if p_idx > 0 else piece.strip()).strip(" .,;:")
            if not cleaned:
                continue
            key = cleaned.casefold()
            if key not in seen:
                seen.add(key)
                phrases.append(cleaned)
    return phrases


def _strip_scene_lead(text: str, words: tuple[str, ...] = ("and", "with")) -> str:
    parts = text.strip().split(None, 1)
    if len(parts) == 2 and parts[0].lower() in words:
        return parts[1].strip()
    return text.strip()


def _is_scene_dedup_eligible(phrase: str) -> bool:
    """Require multi-word phrases (>=2 words) to avoid single-word scene homonyms."""
    return len(phrase.split()) >= 2


def _is_scene_word_char(ch: str) -> bool:
    """Treat hyphens as word-internal so 'rose-gold ring' never matches 'gold ring'."""
    return ch.isalnum() or ch in ("_", "-")


def _contains_scene_whole_phrase(phrase: str, scene_text: str) -> bool:
    """Case-insensitive exact whole-phrase match against ``scene_text`` without 80-char cutoff."""
    cleaned = sanitize_prompt_text(phrase or "", max_chars=0).translate(_WARDROBE_DASH_TABLE)
    needle = " ".join(cleaned.strip(" ,;.").split()).casefold()
    haystack = " ".join((scene_text or "").translate(_WARDROBE_DASH_TABLE).split()).casefold()
    if not needle or not haystack:
        return False
    nlen, hlen = len(needle), len(haystack)
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx < 0:
            return False
        left_ok = idx == 0 or not _is_scene_word_char(haystack[idx - 1])
        right_ok = (idx + nlen) == hlen or not _is_scene_word_char(haystack[idx + nlen])
        if left_ok and right_ok:
            return True
        start = idx + 1


def _dedup_appearance_against_scene(appearance: str, scene_text: str) -> tuple[str, str]:
    """Drop standalone appearance clauses already stated verbatim in solo ``scene_text``.

    Returns ``(kept_appearance, dropped_clauses_text)``; preserves original punctuation when no
    clause is dropped, and hands dropped clauses back so short invariants covered by them are
    never re-exposed in ``Always:``.
    """
    raw = _clean_char_piece(appearance)
    if not raw or not scene_text:
        return raw, ""
    clauses = _split_appearance_clauses(raw)
    kept: list[str] = []
    dropped: list[str] = []
    dropped_first = False
    for idx, clause in enumerate(clauses):
        probe = _strip_scene_lead(clause)
        if (
            probe
            and _is_scene_dedup_eligible(probe)
            and _contains_scene_whole_phrase(probe, scene_text)
        ):
            dropped.append(probe)
            if idx == 0:
                dropped_first = True
            continue
        kept.append(clause)
    if not dropped:
        return raw, ""
    if kept and dropped_first:
        kept[0] = _strip_scene_lead(kept[0])
    elif kept and _strip_scene_lead(raw, ("and",)) == raw:
        kept[0] = _strip_scene_lead(kept[0], ("and",))
    return ", ".join(c for c in kept if c), ", ".join(dropped)


def _dedup_invariants_against_text(
    invariants: str,
    emitted_text: str,
    *,
    inv_phrases: Sequence[str] | None = None,
) -> str:
    """Drop invariant phrases already contained whole-phrase inside ``emitted_text``."""
    phrases = list(inv_phrases) if inv_phrases is not None else _split_invariant_phrases(invariants)
    return ", ".join(
        p for p in phrases if not emitted_text or not contains_whole_phrase(p, emitted_text)
    )


def _allocate_appearance_and_invariants(
    appearance: str,
    invariants: str,
    *,
    combined_cap: int,
    clause0_cap: int,
    max_app_words: int | None = None,
    inv_phrases: Sequence[str] | None = None,
) -> tuple[str, str, bool]:
    """One-pass net-cost allocation keeping pinned invariants intact and deduplicated."""
    parsed_inv = (
        list(inv_phrases) if inv_phrases is not None else _split_invariant_phrases(invariants)
    )
    app_clauses = _split_appearance_clauses(_clean_char_piece(appearance)) if appearance else []

    def _total_words(kept_app: Sequence[str], rem_inv: Sequence[str]) -> int:
        app_w = sum(len(c.split()) for c in kept_app)
        inv_w = (1 + sum(len(p.split()) for p in rem_inv)) if rem_inv else 0
        return app_w + inv_w

    kept_app: list[str] = []
    remaining_inv = list(parsed_inv)
    invariants_compacted = False

    if app_clauses:
        clause0 = _condense_clauses(app_clauses[0], max_words=clause0_cap)
        if clause0:
            kept_app.append(clause0)
            remaining_inv = [p for p in remaining_inv if not contains_whole_phrase(p, clause0)]

    # Guard: if clause 0 + remaining pinned invariants already exceed combined_cap, compact
    # invariants at phrase boundaries so the floor stays bounded and reports compaction.
    if remaining_inv and _total_words(kept_app, remaining_inv) > combined_cap:
        app0_w = sum(len(c.split()) for c in kept_app)
        inv_budget = max(0, combined_cap - app0_w - 1)
        fitted_inv: list[str] = []
        used_inv = 0
        for phrase in remaining_inv:
            pw = len(phrase.split())
            if used_inv + pw <= inv_budget:
                fitted_inv.append(phrase)
                used_inv += pw
        if len(fitted_inv) < len(remaining_inv):
            invariants_compacted = True
        remaining_inv = fitted_inv

    if not invariants_compacted:
        app_w = sum(len(c.split()) for c in kept_app)
        cur_total = _total_words(kept_app, remaining_inv)
        for clause in app_clauses[1:]:
            cw = len(clause.split())
            candidate_inv = [p for p in remaining_inv if not contains_whole_phrase(p, clause)]
            new_total = _total_words([*kept_app, clause], candidate_inv)
            if max_app_words is not None and new_total > cur_total and app_w + cw > max_app_words:
                break
            if new_total <= combined_cap:
                kept_app.append(clause)
                app_w += cw
                remaining_inv = candidate_inv
                cur_total = new_total
            else:
                break

    return ", ".join(kept_app), ", ".join(remaining_inv), invariants_compacted


def _still_extra_char_words(resolved: ResolvedShotIntent, *, base_words: int = 135) -> int:
    """Scale still word budget for multi-character casts and solo identity anchors."""
    n = len(resolved.characters)
    if n >= 2:
        return 35 * (n - 1) + 15
    if n == 1 and resolved.face_visibility not in (
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
    ):
        char0 = resolved.characters[0]
        if resolved.identity_anchor_mode is IdentityAnchorMode.MINIMAL:
            extra = 12 if char0.appearance else 0
            if char0.invariants:
                extra += min(len(char0.invariants.split()), 10)
            return extra
        if resolved.identity_anchor_mode is IdentityAnchorMode.FULL and base_words >= 80:
            extra = 18 if char0.appearance else 0
            if char0.invariants:
                extra += min(len(char0.invariants.split()), 10)
            return extra
    return 0


def _clean_char_piece(text: str) -> str:
    """Strip trailing clause-breaking punctuation while keeping ``?``/``!`` and leading ``.``."""
    return text.strip().rstrip(".,;: ")


def _clean_wardrobe_for_wearing(text: str) -> str:
    """Strip redundant ``Accessories:`` label and trailing punctuation before ``wearing ``."""
    cleaned = text.strip()
    if ":" in cleaned:
        head, tail = cleaned.split(":", 1)
        if head.strip().lower() == "accessories":
            cleaned = tail.lstrip()
    return _clean_char_piece(cleaned)


def _has_body_sheet_for_slot(bound_references: Sequence[str] | None, char_idx: int) -> bool:
    """True when ``bound_references`` includes a full-body turnaround sheet for ``char_idx``."""
    if not bound_references:
        return False
    expected = "reference_image" if char_idx == 0 else f"reference_image_{char_idx + 1}"
    return expected in bound_references


def _render_character_clause_detailed(
    resolved: ResolvedShotIntent,
    *,
    scene_text: str = "",
    fallback_wardrobe: bool = False,
    bound_references: Sequence[str] | None = None,
    compact: bool = False,
) -> tuple[str, bool]:
    if not resolved.characters or resolved.identity_anchor_mode is IdentityAnchorMode.NONE:
        return "", False
    face_hidden = resolved.face_visibility in (
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
    )
    is_silhouette = resolved.face_visibility is FaceVisibilityMode.SILHOUETTE
    is_full = resolved.identity_anchor_mode is IdentityAnchorMode.FULL
    solo = len(resolved.characters) == 1
    max_app_words = 14 if solo else 12
    compact_app_cap: int | None = None
    if compact:
        if solo:
            if is_full:
                combined_cap = 27
                clause0_cap = 12
                compact_wardrobe_cap = 14 if fallback_wardrobe else 10
            else:
                combined_cap = 18 if fallback_wardrobe else 22
                clause0_cap = 8
                compact_app_cap = 10
                compact_wardrobe_cap = 14 if fallback_wardrobe else 10
        else:
            combined_cap = 18 if is_full else 16
            clause0_cap = 10 if is_full else 8
            compact_app_cap = None if is_full else 8
            compact_wardrobe_cap = 12 if fallback_wardrobe else 8
    segments: list[str] = []
    display_names: list[str] = []
    any_inv_compacted = False
    is_tight_framing = resolved.framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
    for char_idx, char in enumerate(resolved.characters):
        raw_name = (char.name or "").strip()
        label = (
            raw_name[0].upper() + raw_name[1:] if raw_name and raw_name[0].islower() else raw_name
        )
        if label:
            display_names.append(label)
        pieces: list[str] = []
        clean_app = (
            _clean_char_piece(char.appearance) if (char.appearance and not face_hidden) else ""
        )
        clean_wardrobe = (
            _clean_wardrobe_for_wearing(char.wardrobe)
            if (char.wardrobe and not is_silhouette)
            else ""
        )
        clean_inv = (
            _clean_char_piece(char.invariants) if (char.invariants and not face_hidden) else ""
        )
        inv_phrases = _split_invariant_phrases(clean_inv) if clean_inv else []
        if solo and scene_text:
            dropped_app = ""
            if clean_app:
                clean_app, dropped_app = _dedup_appearance_against_scene(clean_app, scene_text)
            if inv_phrases:
                inv_phrases = [
                    p
                    for p in inv_phrases
                    if not (
                        (
                            _is_scene_dedup_eligible(p)
                            and _contains_scene_whole_phrase(p, scene_text)
                        )
                        or (dropped_app and contains_whole_phrase(p, dropped_app))
                    )
                ]
        if compact:
            out_app, out_inv, inv_comp = _allocate_appearance_and_invariants(
                clean_app,
                clean_inv,
                combined_cap=combined_cap,
                clause0_cap=clause0_cap,
                max_app_words=compact_app_cap,
                inv_phrases=inv_phrases,
            )
            if inv_comp:
                any_inv_compacted = True
            wardrobe_src = clean_wardrobe
            # On MEDIUM/WIDE, never substitute chest-up upper_body when FULL no-ref,
            # fallback_wardrobe=True, or no matching full-body turnaround sheet is bound.
            if (
                not is_tight_framing
                and not is_full
                and not fallback_wardrobe
                and char.wardrobe_upper_body
                and _has_body_sheet_for_slot(bound_references, char_idx)
            ):
                clean_upper = _clean_wardrobe_for_wearing(char.wardrobe_upper_body)
                if clean_upper and len(clean_upper.split()) < len(clean_wardrobe.split()):
                    wardrobe_src = clean_upper
            out_wardrobe = (
                _condense_clauses(wardrobe_src, max_words=compact_wardrobe_cap)
                if wardrobe_src
                else ""
            )
        elif is_full:
            out_app = clean_app
            out_wardrobe = clean_wardrobe
            out_inv = (
                _dedup_invariants_against_text(clean_inv, out_app, inv_phrases=inv_phrases)
                if inv_phrases
                else ""
            )
        else:
            out_app = _condense_clauses(clean_app, max_words=max_app_words) if clean_app else ""
            out_wardrobe = clean_wardrobe
            out_inv = (
                _dedup_invariants_against_text(clean_inv, out_app, inv_phrases=inv_phrases)
                if inv_phrases
                else ""
            )

        if is_full:
            if out_app:
                pieces.append(f"{label}: {out_app}" if label else out_app)
            if out_wardrobe:
                pieces.append(
                    f"{label} wearing {out_wardrobe}"
                    if (label and not pieces)
                    else f"wearing {out_wardrobe}"
                )
            elif label and not pieces:
                pieces.append(label)
        else:
            if out_app and out_wardrobe:
                pieces.append(
                    f"{label} ({out_app}), wearing {out_wardrobe}"
                    if label
                    else f"{out_app}, wearing {out_wardrobe}"
                )
            elif out_wardrobe:
                pieces.append(
                    f"{label} wearing {out_wardrobe}" if label else f"wearing {out_wardrobe}"
                )
            elif out_app:
                pieces.append(f"{label}: {out_app}" if label else out_app)
            elif label and (face_hidden or out_inv):
                pieces.append(label)
        if out_inv:
            pieces.append(f"Always: {out_inv}")
        emitted_char_text = f"{' '.join(pieces)} {scene_text}".lower()
        clean_scale = _clean_char_piece(char.scale_anchor) if char.scale_anchor else ""
        if (
            clean_scale
            and resolved.framing in (Framing.MEDIUM, Framing.WIDE)
            and not resolved.is_tight_insert
            and resolved.face_visibility is not FaceVisibilityMode.HANDS_DETAIL
            and clean_scale.lower() not in emitted_char_text
        ):
            out_scale = _condense_clauses(clean_scale, max_words=4) if compact else clean_scale
            if out_scale:
                pieces.append(f"scale: {out_scale}")
        clean_demeanor = (
            _clean_char_piece(char.demeanor) if (char.demeanor and not is_silhouette) else ""
        )
        if clean_demeanor:
            out_demeanor = (
                _condense_clauses(clean_demeanor, max_words=6) if compact else clean_demeanor
            )
            if out_demeanor:
                pieces.append(f"demeanor: {out_demeanor}")
        if pieces:
            segments.append(", ".join(pieces))
    joined = "; ".join(segments)
    if not joined:
        return "", any_inv_compacted
    if (
        len(resolved.characters) >= 2
        and resolved.face_visibility is not FaceVisibilityMode.HANDS_DETAIL
    ):
        names_str = ", ".join(display_names) if display_names else ""
        if resolved.inhabited_background or _BACKGROUND_CROWD_RE.search(scene_text):
            prefix = (
                f"All {len(resolved.characters)} named foreground performers ({names_str}): "
                if names_str
                else f"All {len(resolved.characters)} named foreground performers: "
            )
        elif face_hidden:
            prefix = (
                f"Exactly {len(resolved.characters)} distinct performers "
                f"({names_str}, sole figures in frame): "
                if names_str
                else f"Exactly {len(resolved.characters)} distinct performers "
                "(sole figures in frame): "
            )
        else:
            prefix = (
                f"Exactly {len(resolved.characters)} performers "
                f"({names_str}, sole figures in frame): "
                if names_str
                else f"Exactly {len(resolved.characters)} performers (sole figures in frame): "
            )
        return prefix + joined, any_inv_compacted
    return joined, any_inv_compacted


def _render_character_clause(
    resolved: ResolvedShotIntent,
    *,
    scene_text: str = "",
    fallback_wardrobe: bool = False,
) -> str:
    clause, _ = _render_character_clause_detailed(
        resolved,
        scene_text=scene_text,
        fallback_wardrobe=fallback_wardrobe,
        compact=False,
    )
    return clause


_DETERMINER_RE = re.compile(
    r"^(?:a|an|the|this|that|these|those|his|her|their|its|my|our|your|some|one|two|three|"
    r"four|five|several|many|a\s+pair\s+of|\d+)\b",
    re.IGNORECASE,
)


CLOSE_UP_BACKGROUND_CUE = "background softly out of focus behind the subject"

# One weather/wetness state per set, worded the same on wide shots and close-ups so a rainy wide
# never cuts to a dry-haired close-up. ``people`` adds what the weather does to the performer.
_WEATHER_TEXT: dict[SetWeather, tuple[str, str]] = {
    SetWeather.DRY: ("dry weather with crisp dry surfaces", ""),
    SetWeather.POST_RAIN_WET: (
        "just after rain: wet reflective ground under an overcast sky, no falling rain",
        "hair and shoulders lightly damp",
    ),
    SetWeather.RAINING: (
        "steady rain falling",
        "hair wet with sheen, clothing darkened and damp at the shoulders",
    ),
    SetWeather.SNOWING: ("light snow falling", "snowflakes settling on hair and shoulders"),
    SetWeather.FOGGY: ("low fog hanging in the air", ""),
}


def weather_clause_text(weather: SetWeather | None, *, shows_people: bool) -> str:
    """Fixed weather wording for a set, plus its effect on people when they are in frame."""
    if weather is None:
        return ""
    scene, people = _WEATHER_TEXT[weather]
    return f"{scene}, {people}" if shows_people and people else scene


def _prop_with_article(name: str, is_plural: bool) -> str:
    """Prefix a prop name with a grammatical article unless it already carries a determiner."""
    clean = name.strip()
    if not clean or _DETERMINER_RE.match(clean):
        return clean
    if is_plural:
        return f"the {clean}"
    article = "an" if clean[0].lower() in "aeiou" else "a"
    return f"{article} {clean}"


_PROP_STOP_WORDS = frozenset(
    {
        "a", "an", "the", "of", "with", "and", "or", "in", "on", "for", "from", "his", "her",
        "their", "its", "my", "our", "your", "old", "new", "big", "small", "worn", "plain", "pair",
    }
)  # fmt: skip


def _word_tokens(text: str) -> list[str]:
    """Extract lowercase alphanumeric word tokens without adding a regex."""
    return "".join(ch if ch.isalnum() else " " for ch in text.lower()).split()


def _token_matches(token: str, pool: set[str]) -> bool:
    """Case-insensitive singular/plural token match against ``pool``."""
    if token in pool:
        return True
    if len(token) >= 4:
        if f"{token}s" in pool or f"{token}es" in pool:
            return True
        if token.endswith("s") and len(token) >= 5 and token[:-1] in pool:
            return True
        if token.endswith("es") and len(token) >= 6 and token[:-2] in pool:
            return True
    return False


def _prop_mentioned_in_scene(prop_name: str, prop_id: str, scene_text: str) -> bool:
    """True when ``scene_text`` already names the prop (by name, id, or head noun)."""
    if not scene_text:
        return False
    scene_low = scene_text.lower()
    scene_toks = set(_word_tokens(scene_text))
    for candidate in (prop_name, prop_id.replace("_", " ")):
        clean = candidate.strip().lower()
        if not clean:
            continue
        if " " in clean and clean in scene_low:
            return True
        content = [t for t in _word_tokens(clean) if t not in _PROP_STOP_WORDS]
        if not content:
            continue
        head = content[-1]
        if len(head) >= 4 and _token_matches(head, scene_toks):
            return True
        if len(content) >= 2 and sum(1 for t in content if _token_matches(t, scene_toks)) >= 2:
            return True
    return False


def _render_props_clause(
    resolved: ResolvedShotIntent,
    *,
    bound_references: Sequence[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    scene_text: str = "",
    compact: bool = False,
) -> str:
    if not resolved.props:
        return ""
    bound_prop_roles = [
        r for r in (bound_references or ()) if r == "prop_image" or r.startswith("prop_image_")
    ]
    named_bound: set[str] = set()
    if bound_prop_names:
        for role in bound_prop_roles:
            val = (bound_prop_names.get(role) or "").strip().lower()
            if val:
                named_bound.add(val)
    scene_toks = set(_word_tokens(scene_text)) if scene_text else set()
    items: list[str] = []
    for idx, prop in enumerate(resolved.props):
        prop_keys = {
            prop.name.strip().lower(),
            prop.id.strip().lower(),
            prop.id.replace("_", " ").strip().lower(),
        }
        named_in_refs = bool(named_bound and bool(prop_keys & named_bound))
        has_bound_ref = bool(named_in_refs or (not named_bound and idx < len(bound_prop_roles)))
        in_scene = _prop_mentioned_in_scene(prop.name, prop.id, scene_text)
        anchor = _prop_with_article(prop.name, prop.is_plural)
        raw_scale_note = prop.scale_anchor.strip()
        raw_cond_note = prop.condition_invariant.strip()

        def _scale_for(emitted_detail: str, note: str = raw_scale_note) -> str:
            if not note:
                return ""
            needle = note.lower()
            if needle in emitted_detail.lower() or needle in scene_text.lower():
                return ""
            return note

        if compact:
            if prop.state:
                short_state = _condense_clauses(prop.state, max_words=8)
                items.append(f"{anchor}, now {short_state}" if short_state else anchor)
            elif not (named_in_refs and in_scene):
                items.append(anchor)
            continue

        def _notes_for(
            emitted_detail: str,
            s_note: str = raw_scale_note,
            c_note: str = raw_cond_note,
        ) -> list[str]:
            notes: list[str] = []
            low_emitted = emitted_detail.lower()
            low_scene = scene_text.lower()
            for note in (s_note, c_note):
                if not note:
                    continue
                needle = note.lower()
                if needle in low_emitted or needle in low_scene:
                    continue
                notes.append(note)
            return notes

        if prop.state:
            # A transforming hero prop: hold the reference's silhouette and scale, change only
            # its state, so the generator never reinvents the object between cuts.
            if has_bound_ref:
                sn = _scale_for("")
                scale_part = f" ({sn})" if sn else ""
                items.append(
                    f"{anchor}{scale_part}, now {prop.state}, same silhouette, scale and resting "
                    "surface"
                )
            else:
                sn = _scale_for(prop.description)
                detail_parts = [p for p in (prop.description, sn) if p]
                detail_str = "; ".join(detail_parts)
                items.append(
                    f"{anchor} ({detail_str}), now {prop.state}"
                    if detail_str
                    else f"{anchor}, now {prop.state}"
                )
            continue
        if named_in_refs and in_scene:
            notes = _notes_for("")
            if notes:
                items.append(f"{anchor} ({'; '.join(notes)})")
            continue
        if has_bound_ref:
            notes = _notes_for("")
            items.append(f"{anchor} ({'; '.join(notes)})" if notes else anchor)
        elif in_scene:
            if not prop.description:
                notes = _notes_for("")
                items.append(f"{anchor} ({'; '.join(notes)})" if notes else anchor)
            else:
                name_toks = set(_word_tokens(prop.name))
                desc_toks = [
                    t
                    for t in _word_tokens(prop.description)
                    if len(t) >= 4 and t not in _PROP_STOP_WORDS and t not in name_toks
                ]
                overlap = sum(1 for t in set(desc_toks) if _token_matches(t, scene_toks))
                if overlap >= 2:
                    notes = _notes_for("")
                    items.append(f"{anchor} ({'; '.join(notes)})" if notes else anchor)
                elif len(prop.description.split()) > 8:
                    short_desc = _condense_appearance_anchor(prop.description, max_words=8)
                    parts_in = [short_desc, *_notes_for(short_desc)]
                    items.append(f"{anchor} ({'; '.join(parts_in)})" if parts_in else anchor)
                else:
                    parts_in = [prop.description, *_notes_for(prop.description)]
                    items.append(f"{anchor} ({'; '.join(parts_in)})")
        elif prop.description:
            parts_in = [prop.description, *_notes_for(prop.description)]
            items.append(f"{anchor} ({'; '.join(parts_in)})")
        else:
            notes = _notes_for("")
            items.append(f"{prop.name} ({'; '.join(notes)})" if notes else prop.name)
    return ("Featured props: " + "; ".join(items)) if items else ""


_BROLL_PERF_STYLE_RE = re.compile(
    r"(?<!high[- ])\b(?:"
    r"performances?|performers?|vocalists?|singers?|rappers?|dancers?|musicians?|"
    r"frontm[ae]n|bandmates?|lip[- ]?sync|singing|rapping|vocals?|choreograph\w*|"
    r"onstage|stage\s+presence|crowds?|audiences?|"
    r"(?:the\s+|full\s+|ensemble\s+|main\s+)?cast\s+(?:members?|performers?|blocking|wardrobe)|"
    r"actors?|characters?|protagonists?"
    r")\b",
    re.IGNORECASE,
)
_BROLL_PALETTE_LEAK_RE = re.compile(
    r"\b(?:"
    r"(?P<garment>overcoats?|trench\s*coats?|raincoats?|coats?\b(?!\s+(?:of|the|a|an)\b)|"
    r"jackets?|blazers?|parkas?|hoodies?|sweaters?|cardigans?|vests?|waistcoats?|suits?|"
    r"tuxedos?|gowns?|dresses?|skirts?|blouses?|shirts?|shirtsleeves?|t[- ]?shirts?|tees?|"
    r"jeans?|trousers?|pants?|shoes?|boots?|oxfords?|sneakers?|heels?|hats?|caps?|scarf|"
    r"scarves|gloves?|neckties?|bow[- ]?ties?|wardrobe|outfits?|attire|costumes?|clothing|"
    r"garments?|sleeves?|collars?|lapels?)"
    r"|(?P<instrument>guitars?|pianos?|drums?|snares?|cymbals?|violins?|cellos?|trumpets?|"
    r"saxophones?|flutes?|harps?|banjos?|ukuleles?|keyboards?|synths?|synthesizers?|"
    r"microphones?|mics?|tambourines?|accordions?|harmonicas?|trombones?|clarinets?|"
    r"tubas?|drumsticks?|percussion)"
    r")\b",
    re.IGNORECASE,
)


def _split_sentences_plain(text: str) -> list[str]:
    """Split text into sentences on '.', '!', '?' boundaries while preserving punctuation."""
    out: list[str] = []
    cur: list[str] = []
    for idx, ch in enumerate(text):
        cur.append(ch)
        if ch in ".!?" and (idx + 1 == len(text) or text[idx + 1].isspace()):
            seg = "".join(cur).strip()
            if seg:
                out.append(seg)
            cur = []
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


def _sanitize_uninhabited_style(style: str) -> str:
    """Drop sentences describing vocal/performance energy from uninhabited B-roll style text."""
    raw = (style or "").strip()
    if not raw or not _BROLL_PERF_STYLE_RE.search(raw):
        return raw
    kept = [s for s in _split_sentences_plain(raw) if not _BROLL_PERF_STYLE_RE.search(s)]
    return " ".join(kept).strip()


def _sanitize_uninhabited_palette(palette: str, active_prop_tokens: set[str]) -> str:
    """Drop palette clauses mentioning garments or unbound instruments on uninhabited B-roll."""
    raw = (palette or "").strip()
    if not raw or not _BROLL_PALETTE_LEAK_RE.search(raw):
        return raw

    def _clause_leaks(clause: str) -> bool:
        for match in _BROLL_PALETTE_LEAK_RE.finditer(clause):
            sub_toks = _word_tokens(match.group(0))
            if not sub_toks or not all(_token_matches(sub, active_prop_tokens) for sub in sub_toks):
                return True
        return False

    kept_sentences: list[str] = []
    dropped_any = False
    for sent in _split_sentences_plain(raw):
        had_period = sent.endswith(".")
        body = sent[:-1] if had_period else sent
        clauses = [c.strip() for c in body.replace(";", ",").split(",") if c.strip()]
        kept_clauses: list[str] = []
        for clause in clauses:
            if _clause_leaks(clause):
                dropped_any = True
                continue
            kept_clauses.append(clause)
        if not kept_clauses:
            continue
        cleaned_clauses: list[str] = []
        for idx, clause in enumerate(kept_clauses):
            low = clause.lower()
            if idx == 0 and (low.startswith("and ") or low.startswith("with ")):
                clause = clause.split(None, 1)[1].strip()
                if clause and clause[0].islower() and sent[0].isupper():
                    clause = clause[0].upper() + clause[1:]
            cleaned_clauses.append(clause)
        rebuilt = ", ".join(c for c in cleaned_clauses if c).strip(" ,;:")
        if rebuilt:
            if had_period and not rebuilt.endswith("."):
                rebuilt += "."
            kept_sentences.append(rebuilt)
    if not dropped_any:
        return raw
    return " ".join(kept_sentences).strip()


_STILL_SECTION_TIERS: dict[str, BudgetTier] = {
    "framing": "governed",
    "mouth_state": "governed",
    "ots_staging": "governed",
    "rear_crowd": "governed",
    "inhabited_background": "governed",
    "mirror": "governed",
    "composited_surface": "governed",
    "diegetic": "governed",
    "preservation": "governed",
    "refs": "refs",
    "character": "identity",
    "expression": "flavor",
    "props": "identity",
    "scene": "action",
    "setting": "setting",
    "lighting": "setting",
    "style": "setting",
    "rules": "flavor",
    "cue": "flavor",
}


def _should_align_receding_rear_crowd(resolved: ResolvedShotIntent) -> bool:
    """True when a non-OTS rear-view non-lipsync singer shot opts into receding-crowd alignment."""
    return resolved.background_crowd_receding and allows_receding_rear_crowd(
        resolved.shot_type,
        resolved.face_visibility,
        resolved.camera_angle,
        resolved.ots_shoulder,
    )


def inhabited_background_clause(resolved: ResolvedShotIntent) -> str:
    """Affirmative shallow-DOF background-extras clause for communal narrative shots."""
    if not resolved.inhabited_background or _should_align_receding_rear_crowd(resolved):
        return ""
    if resolved.characters:
        subject_noun = (
            "foreground subjects" if len(resolved.characters) > 1 else "foreground subject"
        )
        return (
            "Soft-focus anonymous background figures inhabit the distant depth plane in varied "
            f"everyday attire distinct from the sharply focused {subject_noun}."
        )
    return (
        "Soft-focus anonymous background figures and distant silhouettes naturally inhabit the "
        "depth plane of the space."
    )


def composited_surface_clause(
    surface: Literal["screen", "mirror", "sign"] | None, *, video: bool = False
) -> str:
    """Keep a designated surface blank/neutral using purely affirmative visual wording."""
    if surface == "screen":
        return (
            "Keep the display or screen surface powered off, smoothly blank, and unlit "
            "(uniform dark neutral glass) throughout the shot."
            if video
            else "The visible monitor, phone, or display glass is powered off, smoothly blank, "
            "and unlit (uniform dark neutral glass)."
        )
    if surface == "mirror":
        return (
            "Keep the mirror glass smooth, clean, and blank as a uniform matte-dark empty "
            "surface inside the frame throughout the shot."
            if video
            else "The visible mirror glass is clean, smooth, plain neutral dark glass showing "
            "a uniform matte-dark empty surface inside the frame."
        )
    if surface == "sign":
        return (
            "Keep the sign or board surface cleanly blank and unmarked (plain solid empty "
            "surface) throughout the shot."
            if video
            else "The visible sign, placard, or board surface is completely blank and unmarked "
            "(plain solid empty surface)."
        )
    return ""


def ots_anti_cloning_clause(resolved: ResolvedShotIntent) -> str:
    """Anchor foreground OTS shoulder framing so midground cast never clones into the foreground."""
    is_ots = resolved.camera_angle is CameraAnglePreset.OVER_THE_SHOULDER or bool(
        resolved.ots_shoulder
    )
    if not is_ots or not resolved.shot_type.shows_singer or not resolved.characters:
        return ""
    side = (
        f"foreground {resolved.ots_shoulder} edge"
        if resolved.ots_shoulder in ("left", "right")
        else "foreground edge"
    )
    if len(resolved.characters) == 1:
        mg_name = (resolved.characters[0].name or "").strip() or "the midground subject"
        return (
            f"Over-the-shoulder staging: frame an anonymous dark out-of-focus shoulder at the "
            f"{side} in distinct silhouette and clothing from {mg_name}, looking past it toward "
            f"{mg_name} in the midground as the sole named subject."
        )
    chars = resolved.characters
    fg_idx = next(
        (idx for idx in range(len(chars) - 1, -1, -1) if not chars[idx].is_singer),
        len(chars) - 1,
    )
    fg_name = (chars[fg_idx].name or "").strip() or "the foreground listener"
    mg_names = [
        (c.name or "").strip()
        for idx, c in enumerate(chars)
        if idx != fg_idx and (c.name or "").strip()
    ]
    if not mg_names:
        mg_label = "the midground subject"
    elif len(mg_names) == 1:
        mg_label = mg_names[0]
    elif len(mg_names) == 2:
        mg_label = f"{mg_names[0]} and {mg_names[1]}"
    else:
        mg_label = f"{', '.join(mg_names[:-1])}, and {mg_names[-1]}"
    total = len(resolved.characters)
    return (
        f"Over-the-shoulder staging ({total} distinct people total): frame only the back of "
        f"{fg_name}'s head and shoulder at the {side}, facing away from camera, looking past "
        f"{fg_name} toward {mg_label} in the midground so each named person appears exactly once."
    )


def mirror_staging_clause(reflection_view: str, *, video: bool) -> str:
    """Paired optical staging for a performer before a mirror: foreground, glass and reflection."""
    if not reflection_view:
        return ""
    if video:
        return (
            "The reflection in the mirror moves exactly in sync with the performer, left-right "
            "reversed, and stays inside the mirror frame throughout."
        )
    return (
        "Mirror staging: the performer stands in front of the mirror, outside its frame, with "
        f"the mirror's edges visible; the glass holds their reflection, left-right reversed, "
        f"showing {reflection_view}, matching their pose and light."
    )


def _render_compact_style_clause(
    effective_style: str,
    effective_palette: str,
    palette_mode_cue: str,
) -> str:
    """Compact ~16-22w Style/Palette digest always preserving per-shot ``Color tone:`` whole."""
    pieces: list[str] = []
    if effective_style:
        short_style = _condense_clauses(effective_style, max_words=10)
        if short_style:
            pieces.append(f"Style: {short_style}")
    if effective_palette:
        short_palette = _condense_clauses(effective_palette, max_words=10)
        if short_palette:
            pieces.append(f"Palette: {short_palette}")
    if palette_mode_cue:
        pieces.append(f"Color tone: {palette_mode_cue}")
    return ". ".join(pieces)


def render_still_prompt_detailed(
    resolved: ResolvedShotIntent,
    *,
    dialect: PromptDialectSpec | None = None,
    bound_references: Sequence[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    reference_notation: str | None = None,
    fallback_wardrobe: bool = False,
    sketch_guidance: str = "",
    prompt_cue: str | None = None,
    aspect: str = "16:9",
    end_frame_note: str = "",
    pre_onset_silence_min_seconds: float = PRE_ONSET_SILENCE_MIN_SECONDS,
) -> tuple[str, list[ClampRecord], int]:
    """Compile a ``ResolvedShotIntent`` into ``(prompt, clamps, effective_word_budget)``."""
    base_words = dialect.still_word_budget if dialect is not None else 135
    cleaned_end_note = _polish_hygiene(end_frame_note) if end_frame_note else ""
    extra_char_words = _still_extra_char_words(resolved, base_words=base_words)
    end_note_reserve = 25 if cleaned_end_note else 0
    non_unplated_budget = base_words + extra_char_words + end_note_reserve
    max_words = non_unplated_budget
    max_chars = dialect.max_prompt_chars if dialect is not None else None
    weak_at = dialect.weak_at if dialect is not None else ()

    # Explicit raw override bypasses structured re-synthesis (still sanitized & char-capped).
    if resolved.raw_still_override:
        raw_out = _polish_hygiene(resolved.raw_still_override)
        if cleaned_end_note:
            raw_out = f"{_ensure_period(raw_out)} {_ensure_period(cleaned_end_note)}".strip()
        return (trim_prompt_cleanly(raw_out, max_chars) if max_chars else raw_out), [], max_words

    notation = (
        (dialect.reference_notation if dialect is not None and dialect.reference_notation else None)
        or reference_notation
        or "prose"
    )

    # 1. Framing + angle + camera axis + face visibility (emitted ONCE, never duplicated).
    framing_parts = [_FRAMING_PHRASES[resolved.framing]]
    angle_phrase = _ANGLE_PHRASES.get(resolved.camera_angle, "")
    if angle_phrase:
        framing_parts.append(angle_phrase)
    if resolved.ots_shoulder:
        framing_parts.append(f"over-the-{resolved.ots_shoulder}-shoulder")
    cam_side = resolved.camera_side.strip().lower()
    if cam_side in ("left", "right"):
        framing_parts.append(f"camera on {cam_side} side")
    if resolved.look_direction:
        look_lbl = resolved.look_direction.replace("_", "-")
        framing_parts.append(f"looking {look_lbl}")
    face_phrase = _FACE_VISIBILITY_PHRASES.get(resolved.face_visibility, "")
    if resolved.shot_type is ShotType.LIPSYNC and face_phrase:
        framing_parts.append(f"{face_phrase}, mouth unobstructed")
    elif face_phrase and resolved.shot_type.shows_singer:
        framing_parts.append(face_phrase)
    framing_clause = ", ".join(framing_parts)

    # 2. Scene prose (strip redundant leading framing label so framing appears once).
    scene_text = _scrub_prose_framing(
        _DUPLICATE_FRAMING_LEAD_RE.sub("", resolved.still_scene).strip()
    )
    if scene_text and scene_text[0].islower():
        scene_text = scene_text[0].upper() + scene_text[1:]
    scene_text = _apply_weak_at_degradation(scene_text, weak_at)
    if resolved.atmosphere_cue:
        scene_text = f"{_ensure_period(scene_text)} {resolved.atmosphere_cue}".strip()

    closeup_lower_body_conflict = (
        resolved.framing is Framing.CLOSE_UP
        and resolved.shot_type.shows_singer
        and bool(_CLOSEUP_LOWER_BODY_STAGING_RE.search(scene_text))
    )
    if closeup_lower_body_conflict:
        framing_clause = (
            f"{framing_clause}, tight head-and-shoulders portrait cropped at the upper chest "
            "with the face prominent in the upper frame"
        )
    if resolved.is_uninhabited_broll and not has_empty_of_people_phrase(scene_text):
        framing_clause = f"{framing_clause}, uninhabited empty scene with no people"

    # 3. Character, props, setting, lighting, style/palette, references, diegetic, suffix, cue.
    character_clause, _ = _render_character_clause_detailed(
        resolved,
        scene_text=scene_text,
        fallback_wardrobe=fallback_wardrobe,
        bound_references=bound_references,
        compact=False,
    )
    compact_character_clause, compact_inv_trimmed = _render_character_clause_detailed(
        resolved,
        scene_text=scene_text,
        fallback_wardrobe=fallback_wardrobe,
        bound_references=bound_references,
        compact=True,
    )
    props_unbound_on_closeup = (
        resolved.framing is Framing.CLOSE_UP
        and resolved.shot_type.shows_singer
        and bound_references is not None
        and not any(r.startswith("prop_image") for r in bound_references)
    )
    props_clause = (
        ""
        if (closeup_lower_body_conflict and props_unbound_on_closeup)
        else _render_props_clause(
            resolved,
            bound_references=bound_references,
            bound_prop_names=bound_prop_names,
            scene_text=scene_text,
        )
    )
    compact_props_clause = (
        ""
        if (closeup_lower_body_conflict and props_unbound_on_closeup)
        else _render_props_clause(
            resolved,
            bound_references=bound_references,
            bound_prop_names=bound_prop_names,
            scene_text=scene_text,
            compact=True,
        )
    )

    has_set_plate = resolved.plate_attached or bool(
        bound_references and "set_image" in bound_references
    )
    setting_clause = ""
    if not has_set_plate:
        if resolved.framing is Framing.CLOSE_UP and (
            resolved.shot_type is ShotType.BROLL
            or resolved.face_visibility is FaceVisibilityMode.HANDS_DETAIL
            or resolved.is_tight_insert
        ):
            if resolved.set_name:
                setting_clause = f"Setting: {resolved.set_name}"
        elif (
            resolved.framing is Framing.CLOSE_UP
            and resolved.shot_type.shows_singer
            and resolved.set_name
        ):
            # A face-led close-up only needs the place, not the wide vista's whole layout,
            # which pushes models to flatten depth and cram far rows behind the face.
            setting_clause = f"Setting: {resolved.set_name}, {CLOSE_UP_BACKGROUND_CUE}"
        elif resolved.set_description:
            setting_clause = f"Setting: {resolved.set_description}"
        elif resolved.set_name:
            setting_clause = f"Setting: {resolved.set_name}"
    if (
        resolved.set_scale_bounds
        and resolved.framing in (Framing.MEDIUM, Framing.WIDE)
        and not resolved.is_tight_insert
        and resolved.face_visibility is not FaceVisibilityMode.HANDS_DETAIL
    ):
        if setting_clause:
            if resolved.set_scale_bounds.lower() not in setting_clause.lower():
                setting_clause = f"{setting_clause}; scale bounds: {resolved.set_scale_bounds}"
        elif has_set_plate:
            setting_clause = f"Scale bounds: {resolved.set_scale_bounds}"
    if (
        resolved.monumental_scale
        and not resolved.is_tight_insert
        and resolved.face_visibility is not FaceVisibilityMode.HANDS_DETAIL
    ):
        monumental_note = (
            "vast spatial depth with subtle atmospheric perspective haze and clear "
            "foreground-to-background scale references"
        )
        setting_clause = (
            f"{setting_clause}; {monumental_note}"
            if setting_clause
            else f"Scale depth: {monumental_note}"
        )

    compact_setting_clause = ""
    if setting_clause:
        if setting_clause.startswith("Setting: "):
            short_set = _condense_clauses(setting_clause.removeprefix("Setting: "), max_words=14)
            compact_setting_clause = f"Setting: {short_set}" if short_set else ""
        else:
            compact_setting_clause = _condense_clauses(setting_clause, max_words=14)

    lighting_clause = f"Lighting: {resolved.lighting_text}" if resolved.lighting_text else ""
    compact_lighting_clause = ""
    if resolved.lighting_text:
        short_light = _condense_clauses(resolved.lighting_text, max_words=11)
        compact_lighting_clause = f"Lighting: {short_light}" if short_light else ""
    weather_text = weather_clause_text(
        resolved.set_weather, shows_people=resolved.shot_type.shows_singer
    )
    if weather_text:
        lighting_clause = (
            f"{lighting_clause}; {weather_text}" if lighting_clause else f"Weather: {weather_text}"
        )
        compact_lighting_clause = (
            f"{compact_lighting_clause}; {weather_text}"
            if compact_lighting_clause
            else f"Weather: {weather_text}"
        )

    effective_style = resolved.style
    effective_palette = resolved.palette
    if resolved.is_uninhabited_broll:
        effective_style = _sanitize_uninhabited_style(effective_style)
        active_prop_tokens: set[str] = set()
        bound_prop_roles = [
            r for r in (bound_references or ()) if r == "prop_image" or r.startswith("prop_image_")
        ]
        if bound_prop_names and (bound_prop_roles or bound_references is None):
            for role, pname in bound_prop_names.items():
                if (bound_references is None or role in bound_prop_roles) and pname:
                    active_prop_tokens.update(_word_tokens(pname))
        elif bound_prop_roles:
            for prop in resolved.props[: len(bound_prop_roles)]:
                active_prop_tokens.update(_word_tokens(prop.name))
                active_prop_tokens.update(_word_tokens(prop.id.replace("_", " ")))
        else:
            for prop in resolved.props:
                active_prop_tokens.update(_word_tokens(prop.name))
                active_prop_tokens.update(_word_tokens(prop.id.replace("_", " ")))
        effective_palette = _sanitize_uninhabited_palette(effective_palette, active_prop_tokens)

    style_pieces: list[str] = []
    if effective_style:
        style_pieces.append(f"Style: {effective_style}")
    if effective_palette:
        style_pieces.append(f"Palette: {effective_palette}")
    if resolved.palette_mode_cue:
        style_pieces.append(f"Color tone: {resolved.palette_mode_cue}")
    style_clause = ". ".join(style_pieces)
    compact_style_clause = _render_compact_style_clause(
        effective_style, effective_palette, resolved.palette_mode_cue
    )

    hands_detail = resolved.face_visibility is FaceVisibilityMode.HANDS_DETAIL
    allow_backdrop_note = bool(setting_clause) and base_words >= 80
    refs_clause = _render_references(
        bound_references,
        bound_prop_names=bound_prop_names,
        notation=notation,
        shows_performers=resolved.shot_type.shows_singer,
        fallback_wardrobe=fallback_wardrobe,
        sketch_guidance=sketch_guidance,
        characters=resolved.characters,
        for_motion=False,
        plate_attached=resolved.plate_attached,
        hands_detail=hands_detail,
        has_setting_clause=allow_backdrop_note,
    )
    has_character_ref = bool(
        bound_references and any(_is_char_image_ref(r) for r in bound_references)
    )
    has_env_ref = resolved.plate_attached or bool(
        bound_references and any(r in _ENV_REF_ROLES for r in bound_references)
    )
    emits_backdrop_note = bool(
        has_character_ref and not has_env_ref and not hands_detail and allow_backdrop_note
    )
    if (
        resolved.shot_type.shows_singer
        and has_character_ref
        and not resolved.inhabited_background
        and _BACKGROUND_CROWD_RE.search(scene_text)
    ):
        anti_clone = (
            "Background figures remain anonymous backlit silhouettes distinct from the "
            "foreground subject."
            if resolved.background_crowd_silhouetted
            else (
                "Background figures wear varied everyday attire distinct from the foreground "
                "subject."
            )
        )
        refs_clause = (
            f"{_ensure_period(refs_clause)} {anti_clone}".strip() if refs_clause else anti_clone
        )

    unplated_reserve = 0
    if not has_set_plate and setting_clause and base_words >= 80:
        unplated_reserve = min(len(setting_clause.split()), 24)
        if emits_backdrop_note:
            unplated_reserve += 10
    max_words += unplated_reserve

    # Blank screen/sign reservation takes precedence over diegetic_text so prompts never
    # simultaneously ask for quoted lettering and a blank unmarked surface.
    suppress_diegetic = resolved.composited_surface in ("screen", "sign")
    diegetic_clause = ""
    if resolved.diegetic_text and not suppress_diegetic:
        diegetic_clause = (
            f"Diegetic environmental typography: physically render the exact quoted text "
            f'"{resolved.diegetic_text}" integrated naturally into the physical set.'
        )

    effective_cue = (
        prompt_cue
        if prompt_cue is not None
        else (dialect.still_cue if dialect is not None else None)
    )
    frame_suffix = _render_frame_suffix(
        dialect,
        aspect=aspect,
        has_diegetic_text=bool(resolved.diegetic_text and not suppress_diegetic),
    )
    cue_clause = " ".join(p for p in (effective_cue, frame_suffix) if p)

    rules_clause = (
        "Production rules: " + "; ".join(resolved.active_rules[:3]) if resolved.active_rules else ""
    )

    rear_crowd_clause = (
        "Background figures ahead are also seen from behind, facing and moving away in the "
        "same direction."
        if _should_align_receding_rear_crowd(resolved)
        else ""
    )
    inhabited_bg_clause = (
        "" if "repair_source" in (bound_references or ()) else inhabited_background_clause(resolved)
    )
    still_mouth_clause = (
        ""
        if cleaned_end_note
        else _render_pre_onset_still_mouth_clause(
            resolved, min_silence_seconds=pre_onset_silence_min_seconds
        )
    )
    wide_perf_blocking_clause = ""
    if (
        resolved.shot_type is ShotType.PERFORMANCE
        and resolved.framing is Framing.WIDE
        and not resolved.is_tight_insert
        and resolved.face_visibility is not FaceVisibilityMode.HANDS_DETAIL
        and len(resolved.characters) <= 1
        and resolved.camera_side != "center"
        and "repair_source" not in (bound_references or ())
        and not any(tok in scene_text.lower() for tok in ("center", "symmetr", "third"))
    ):
        _side_cues = {
            "left": (
                "Off-center rule-of-thirds blocking with the performer in the right third "
                "and open depth to the left."
            ),
            "right": (
                "Off-center rule-of-thirds blocking with the performer in the left third "
                "and open depth to the right."
            ),
        }
        wide_perf_blocking_clause = _side_cues.get(
            resolved.camera_side or "",
            "Off-center rule-of-thirds blocking with balanced negative space rather than "
            "dead-center symmetry.",
        )

    sections: dict[str, str] = {
        "framing": framing_clause,
        "mouth_state": still_mouth_clause,
        "scene": scene_text,
        "blocking": wide_perf_blocking_clause,
        "ots_staging": ots_anti_cloning_clause(resolved),
        "rear_crowd": rear_crowd_clause,
        "inhabited_background": inhabited_bg_clause,
        "mirror": (
            ""
            if resolved.composited_surface == "mirror"
            else mirror_staging_clause(resolved.mirror_reflection_view, video=False)
        ),
        "composited_surface": composited_surface_clause(resolved.composited_surface, video=False),
        "character": character_clause,
        "expression": _render_singing_still_expression_clause(
            resolved, bound_references=bound_references
        ),
        "props": props_clause,
        "setting": setting_clause,
        "lighting": lighting_clause,
        "style": style_clause,
        "rules": rules_clause,
        "refs": refs_clause,
        "diegetic": diegetic_clause,
        "preservation": resolved.preservation_clause,
        "cue": cue_clause,
    }

    compact_sections: dict[str, str] = (
        {
            "character": compact_character_clause,
            "props": compact_props_clause,
            "setting": compact_setting_clause,
            "lighting": compact_lighting_clause,
            "style": compact_style_clause,
        }
        if base_words >= 80
        else {}
    )
    upgrade_caps: dict[str, int] = {
        # Unplated setting/backdrop reserves never subsidize expanding verbose Style/Palette essays.
        "style": non_unplated_budget,
    }

    order = (
        tuple(dialect.field_order)
        if (dialect and dialect.field_order)
        else DEFAULT_STILL_FIELD_ORDER
    )
    ordered_clauses: list[BudgetClause] = []
    seen_keys: set[str] = set()
    for key in (*order, *DEFAULT_STILL_FIELD_ORDER):
        if key in seen_keys or key not in sections:
            continue
        seen_keys.add(key)
        if sections[key]:
            tier = (
                "environment"
                if (not has_set_plate and key in ("setting", "lighting"))
                else _STILL_SECTION_TIERS.get(key, "flavor")
            )
            ordered_clauses.append(
                BudgetClause(
                    text=sections[key],
                    tier=tier,
                    label=key,
                    compact_text=compact_sections.get(key, ""),
                    upgrade_max_words=upgrade_caps.get(key),
                )
            )
    if cleaned_end_note:
        ordered_clauses.append(
            BudgetClause(
                text=cleaned_end_note,
                tier="governed",
                label="end_frame",
            )
        )

    rendered, clamps = fit_prompt_budget_with_report(
        ordered_clauses, max_words=max_words, max_chars=max_chars
    )
    if compact_inv_trimmed and any(
        c.axis == "budget:character" and c.constraint == "prompt_compacted" for c in clamps
    ):
        clamps.append(
            ClampRecord(
                axis="budget:invariants",
                requested="pinned",
                clamped_to="compacted:clause_boundary",
                constraint="prompt_compacted",
                reason=(
                    "Compacted pinned character invariants at phrase boundaries because "
                    "clause 0 + pinned invariants exceeded the character floor budget."
                ),
            )
        )
    return rendered, clamps, max_words


def render_still_prompt_with_report(
    resolved: ResolvedShotIntent,
    *,
    dialect: PromptDialectSpec | None = None,
    bound_references: Sequence[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    reference_notation: str | None = None,
    fallback_wardrobe: bool = False,
    sketch_guidance: str = "",
    prompt_cue: str | None = None,
    aspect: str = "16:9",
    end_frame_note: str = "",
    pre_onset_silence_min_seconds: float = PRE_ONSET_SILENCE_MIN_SECONDS,
) -> tuple[str, list[ClampRecord]]:
    """Compile a ``ResolvedShotIntent`` into a priority-budgeted still prompt + drop report."""
    rendered, clamps, _ = render_still_prompt_detailed(
        resolved,
        dialect=dialect,
        bound_references=bound_references,
        bound_prop_names=bound_prop_names,
        reference_notation=reference_notation,
        fallback_wardrobe=fallback_wardrobe,
        sketch_guidance=sketch_guidance,
        prompt_cue=prompt_cue,
        aspect=aspect,
        end_frame_note=end_frame_note,
        pre_onset_silence_min_seconds=pre_onset_silence_min_seconds,
    )
    return rendered, clamps


def render_still_prompt(
    resolved: ResolvedShotIntent,
    *,
    dialect: PromptDialectSpec | None = None,
    bound_references: Sequence[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    reference_notation: str | None = None,
    fallback_wardrobe: bool = False,
    sketch_guidance: str = "",
    prompt_cue: str | None = None,
    aspect: str = "16:9",
    pre_onset_silence_min_seconds: float = PRE_ONSET_SILENCE_MIN_SECONDS,
) -> str:
    """Compile a ``ResolvedShotIntent`` into a budgeted, contradiction-free still prompt."""
    rendered, _ = render_still_prompt_with_report(
        resolved,
        dialect=dialect,
        bound_references=bound_references,
        bound_prop_names=bound_prop_names,
        reference_notation=reference_notation,
        fallback_wardrobe=fallback_wardrobe,
        sketch_guidance=sketch_guidance,
        prompt_cue=prompt_cue,
        aspect=aspect,
        pre_onset_silence_min_seconds=pre_onset_silence_min_seconds,
    )
    return rendered


_HIDDEN_VOCAL_FACE_VISIBILITIES = frozenset(
    {
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
        FaceVisibilityMode.HANDS_DETAIL,
        FaceVisibilityMode.OBSCURED,
        FaceVisibilityMode.NONE,
    }
)


def _hands_reported_out_of_tight_vocal_frame(resolved: ResolvedShotIntent) -> bool:
    """True when facts report no hands in a close-up / medium-close singer frame.

    Without an explicit hands-out cue, I2V and avatar models tend to raise a fist or gesture
    into a tight vocal frame on the beat.
    """
    facts = resolved.motion_facts
    return (
        facts is not None
        and facts.hands_in_frame is False
        and not resolved.user_owned
        and resolved.shot_type.shows_singer
        and resolved.framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
        and resolved.face_visibility not in _HIDDEN_VOCAL_FACE_VISIBILITIES
    )


def _render_singing_still_expression_clause(
    resolved: ResolvedShotIntent,
    *,
    bound_references: Sequence[str] | None = None,
) -> str:
    """Compact upper-face + poised staging for expressive Frame-1 lip-sync stills.

    Drives brows and eyes according to vocal delivery regime/intensity while keeping
    the mouth relaxed and poised (avoiding wide-open jaw cues) so vocal-onset and
    silent-lead-in clips preserve lip-sync alignment.
    """
    if (
        resolved.shot_type is not ShotType.LIPSYNC
        or resolved.face_visibility in _HIDDEN_VOCAL_FACE_VISIBILITIES
        or resolved.is_face_obscured
        or resolved.mouth_state is MouthStateMode.CLOSED
        or resolved.is_tight_insert
        or resolved.is_distant_subject
        or resolved.is_uninhabited_broll
        or "repair_source" in (bound_references or ())
    ):
        return ""
    tier = effective_vocal_effort_tier(resolved.vocal_dynamics, resolved.shot_intensity)
    if tier == "belt_peak":
        return "Lifted brows, alert expressive eyes, poise."
    if tier == "intimate":
        return "Softened brows, intimate gaze, gentle poise."
    return "Engaged expressive eyes, subtle brow lift."


def _render_singing_mouth_clause(resolved: ResolvedShotIntent) -> str:
    """Compact governed singing + energy-matched acting clause derived purely from shot state.

    Kept to 11-12 words so governed clauses never crowd out ``@image1`` / ``@video1`` / ``@image2``
    reference tags on tight 45-word lipsync dialects even with ``pin_character_details=True``.
    """
    base_sync = "Performer sings naturally in sync with the vocal phrasing."
    if resolved.face_visibility in _HIDDEN_VOCAL_FACE_VISIBILITIES:
        return base_sync
    tier = effective_vocal_effort_tier(resolved.vocal_dynamics, resolved.shot_intensity)
    if tier == "intimate":
        return "Performer sings quietly in sync: soft eyes, gentle brow, subtle breath."
    if tier == "belt_peak":
        facts = resolved.motion_facts
        if facts is not None and facts.head_moves:
            # The action already moves the head; stacking "head drive" amplifies gesture pops.
            return "Performer belts in sync: lifted brows, expressive eyes, breath."
        return "Performer belts in sync: lifted brows, expressive eyes, breath, head drive."
    return f"{base_sync} Engaged eyes, brows."


def _needs_pre_onset_resting_mouth(
    resolved: ResolvedShotIntent,
    *,
    min_silence_seconds: float = PRE_ONSET_SILENCE_MIN_SECONDS,
) -> bool:
    """True when a LIPSYNC still starts in pre-vocal silence and needs a resting mouth on Frame 1.

    Mid-phrase cuts (``pre_onset_silence_seconds < min_silence_seconds`` or unknown) return
    ``False`` so expressive Frame-1 staging remains allowed when vocals are already active.
    """
    if resolved.shot_type is not ShotType.LIPSYNC:
        return False
    if resolved.face_visibility in _HIDDEN_VOCAL_FACE_VISIBILITIES:
        return False
    if resolved.mouth_state is MouthStateMode.CLOSED:
        return True
    vd = resolved.vocal_dynamics
    if vd is None or vd.pre_onset_silence_seconds is None:
        return False
    eff_min = (
        float(min_silence_seconds)
        if (
            not isinstance(min_silence_seconds, bool)
            and math.isfinite(min_silence_seconds)
            and min_silence_seconds >= 0.0
        )
        else PRE_ONSET_SILENCE_MIN_SECONDS
    )
    return math.isfinite(vd.pre_onset_silence_seconds) and vd.pre_onset_silence_seconds >= eff_min


def _render_pre_onset_still_mouth_clause(
    resolved: ResolvedShotIntent,
    *,
    min_silence_seconds: float = PRE_ONSET_SILENCE_MIN_SECONDS,
) -> str:
    """Affirmative resting-mouth Frame-1 cue for pre-onset silent LIPSYNC stills."""
    if not _needs_pre_onset_resting_mouth(resolved, min_silence_seconds=min_silence_seconds):
        return ""
    if len(resolved.characters) >= 2:
        return "All performers' lips gently closed in relaxed resting expressions."
    return "Lips gently closed in a relaxed resting expression."


def _render_sustained_vowel_clause(resolved: ResolvedShotIntent) -> str:
    """Open-vowel motion cue for on-camera LIPSYNC shots overlapping sustained held vocal notes."""
    if (
        resolved.shot_type is not ShotType.LIPSYNC
        or resolved.mouth_state is not MouthStateMode.SINGING
        or resolved.face_visibility in _HIDDEN_VOCAL_FACE_VISIBILITIES
    ):
        return ""
    vd = resolved.vocal_dynamics
    if vd is None or not vd.sustained_vowel:
        return ""
    return (
        "Keep mouth smoothly open through the sustained note without closing early or pursing lips."
    )


def _render_vocal_acting_modifiers(resolved: ResolvedShotIntent) -> str:
    """Optional phrase-level vocal cues emitted in ``tier='action'`` after ``motion_action``."""
    if resolved.face_visibility in _HIDDEN_VOCAL_FACE_VISIBILITIES:
        return ""
    vd = resolved.vocal_dynamics
    if vd is None:
        return ""
    parts: list[str] = []
    if vd.breath_intake:
        parts.append("Visible breath intake.")
    if vd.vulnerability_peak:
        parts.append("Unbroken emotional eye focus.")
    return " ".join(parts)


def _render_vocal_effort_clause(resolved: ResolvedShotIntent) -> str:
    """Hands-free physical vocal effort cues matched to the structured RMS/peak effort tier.

    Emitted in ``tier='action'`` after ``vocal_acting`` so ultra-tight 45-word dialects keep
    reference tags and governed clauses first while standard budgets get rich jaw/neck/brow/breath
    effort direction without invoking hand gestures.
    """
    if (
        resolved.shot_type is not ShotType.LIPSYNC
        or resolved.mouth_state is not MouthStateMode.SINGING
        or resolved.face_visibility in _HIDDEN_VOCAL_FACE_VISIBILITIES
    ):
        return ""
    vd = resolved.vocal_dynamics
    if vd is None or (vd.effort_tier is None and vd.delivery_regime == "normal"):
        return ""
    tier = effective_vocal_effort_tier(vd, resolved.shot_intensity)
    if tier == "belt_peak":
        cue = "Visible jaw and neck tension, furrowed brow, chest-shoulder breath lift."
        if resolved.somber_vocal_mood:
            cue = f"{cue} Serious, unsmiling focus."
        return cue
    if tier == "intimate":
        return "Soft jaw release, gentle brow tension, quiet collarbone breath."
    return "Active jaw phrasing, subtle brow lift, steady shoulder breath."


def _render_vocal_rhythm_clause(resolved: ResolvedShotIntent) -> str:
    """Grounded open-eyed upper-body rhythm cue driven strictly by structured tempo/energy/facts.

    Uses ``VocalDynamics.tempo_bpm``, ``shot_intensity``, ``effective_vocal_effort_tier()``, and
    typed ``MotionFacts`` (zero stillness-verb dictionaries or genre keyword lists) so upbeat or
    rigidly held lip-sync shots stay alive without forcing bounce onto intimate ballads.
    """
    if (
        resolved.shot_type is not ShotType.LIPSYNC
        or resolved.mouth_state is not MouthStateMode.SINGING
        or resolved.face_visibility in _HIDDEN_VOCAL_FACE_VISIBILITIES
    ):
        return ""
    vd = resolved.vocal_dynamics
    tier = effective_vocal_effort_tier(vd, resolved.shot_intensity)
    if tier == "intimate":
        return ""
    bpm = vd.tempo_bpm if vd is not None else None
    is_upbeat_rhythmic = bpm is not None and (
        (bpm >= 105.0 and resolved.shot_intensity >= 0.45)
        or (bpm >= 118.0 and resolved.shot_intensity >= 0.35)
    )
    if is_upbeat_rhythmic:
        return (
            "Eyes open and engaged with grounded, beat-locked upper-body rhythm and natural "
            "head phrasing."
        )
    facts = resolved.motion_facts
    if facts is not None and facts.head_moves is False and facts.travel == "none":
        return "Eyes open with natural breath phrasing and living upper-body poise."
    return ""


def render_motion_prompt_detailed(
    resolved: ResolvedShotIntent,
    *,
    dialect: PromptDialectSpec | None = None,
    bound_references: Sequence[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    reference_notation: str | None = None,
    has_audio_video: bool = False,
    include_lyrics: bool = False,
    single_take: bool = True,
    prompt_cue: str | None = None,
    char_ref_videos: Sequence[tuple[str, bool]] = (),
) -> tuple[str, list[ClampRecord], int]:
    """Compile a ``ResolvedShotIntent`` into ``(motion_prompt, clamps, effective_word_budget)``."""
    base_words = dialect.motion_word_budget if dialect is not None else 60
    total_ref_count = len(bound_references or ()) + len(char_ref_videos)
    extra_ref_words = 10 * total_ref_count if total_ref_count > 3 else 0
    max_words = base_words + extra_ref_words
    max_chars = dialect.max_prompt_chars if dialect is not None else None
    weak_at = dialect.weak_at if dialect is not None else ()

    if resolved.raw_motion_override:
        raw_out = _polish_hygiene(resolved.raw_motion_override)
        return (trim_prompt_cleanly(raw_out, max_chars) if max_chars else raw_out), [], max_words

    clauses: list[BudgetClause] = []

    # 1. Bounded subject action prose (softened by weak_at capabilities if declared).
    action = _scrub_prose_body_crops(_apply_weak_at_degradation(resolved.motion_action, weak_at))
    if action:
        clauses.append(BudgetClause(text=action, tier="action", label="motion_action"))

    # 2. Typed vocal/mouth clause (governed — never evicted by prose/lyrics).
    if resolved.mouth_state is MouthStateMode.SINGING:
        clauses.append(
            BudgetClause(
                text=_render_singing_mouth_clause(resolved),
                tier="governed",
                label="mouth_state",
            )
        )
        if _hands_reported_out_of_tight_vocal_frame(resolved):
            clauses.append(
                BudgetClause(
                    text="Hands relaxed, out of frame.", tier="action", label="composed_hands"
                )
            )
        sustained_cue = _render_sustained_vowel_clause(resolved)
        if sustained_cue:
            clauses.append(BudgetClause(text=sustained_cue, tier="action", label="sustained_vowel"))
        acting_mods = _render_vocal_acting_modifiers(resolved)
        if acting_mods:
            clauses.append(BudgetClause(text=acting_mods, tier="action", label="vocal_acting"))
        effort_cue = _render_vocal_effort_clause(resolved)
        if effort_cue:
            clauses.append(BudgetClause(text=effort_cue, tier="action", label="vocal_effort"))
        rhythm_cue = _render_vocal_rhythm_clause(resolved)
        if rhythm_cue:
            clauses.append(BudgetClause(text=rhythm_cue, tier="action", label="vocal_rhythm"))
        if resolved.lyrics and (
            has_audio_video
            or include_lyrics
            or (dialect is not None and dialect.append_av_lyrics_tag)
        ):
            safe_lyrics = resolved.lyrics.replace('"', "'").replace(" / ", " ... ")
            clauses.append(
                BudgetClause(
                    text=f'The song lyrics are: "{safe_lyrics}".',
                    tier="action",
                    label="lyrics",
                )
            )
        if resolved.beat_rest_note:
            clauses.append(
                BudgetClause(text=resolved.beat_rest_note, tier="action", label="beat_rest")
            )
    elif resolved.mouth_state is MouthStateMode.SUBTLE_HUM:
        clauses.append(
            BudgetClause(
                text="Performer moves gently with subtle relaxed lip phrasing.",
                tier="governed",
                label="mouth_state",
            )
        )
    elif (
        resolved.mouth_state is MouthStateMode.CLOSED
        and resolved.shot_type.shows_singer
        and resolved.face_visibility
        not in (FaceVisibilityMode.HANDS_DETAIL, FaceVisibilityMode.REAR)
    ):
        if len(resolved.characters) >= 2:
            clauses.append(
                BudgetClause(
                    text="Keep all subjects' mouths relaxed and closed throughout.",
                    tier="governed",
                    label="mouth_state",
                )
            )
        else:
            clauses.append(
                BudgetClause(
                    text="Mouth remains closed; no singing.",
                    tier="governed",
                    label="mouth_state",
                )
            )

    if resolved.face_visibility is FaceVisibilityMode.HANDS_DETAIL:
        clauses.append(
            BudgetClause(
                text=(
                    "Keep framing tightly locked on the hands and focal object from the opening "
                    "frame; do not pull back or tilt up to reveal any face or torso."
                ),
                tier="governed",
                label="hands_detail_lock",
            )
        )
    elif resolved.shot_type is ShotType.BROLL and resolved.props:
        prop_names = ", ".join(p.name.strip() for p in resolved.props[:2] if p.name.strip())
        if prop_names:
            clauses.append(
                BudgetClause(
                    text=f"Keep the {prop_names} clearly visible inside the frame throughout.",
                    tier="governed",
                    label="broll_prop_lock",
                )
            )
    if resolved.mirror_reflection_view and resolved.composited_surface != "mirror":
        clauses.append(
            BudgetClause(
                text=mirror_staging_clause(resolved.mirror_reflection_view, video=True),
                tier="governed",
                label="mirror_reflection_sync",
            )
        )
    if resolved.composited_surface is not None:
        clauses.append(
            BudgetClause(
                text=composited_surface_clause(resolved.composited_surface, video=True),
                tier="governed",
                label="composited_surface",
            )
        )
    if _should_align_receding_rear_crowd(resolved):
        clauses.append(
            BudgetClause(
                text=(
                    "Background figures ahead remain seen from behind, moving away in the "
                    "same direction."
                ),
                tier="governed",
                label="rear_crowd_direction",
            )
        )

    # 3. Single governed camera move clause (never contradicts static/dynamic).
    cam_clause = _CAMERA_MOVE_PHRASES.get(resolved.camera_move, "")
    if cam_clause and _should_suppress_camera_clause(resolved, action):
        # Prose already owns the camera axis: never contradict it or repeat it.
        cam_clause = ""
    if cam_clause:
        clauses.append(BudgetClause(text=cam_clause, tier="governed", label="camera_move"))

    # 4. Reference bindings (refs priority — includes spot, grade, char turnarounds, previz,
    #    driving, and trailing context video so runner never concatenates post-render text).
    notation = (
        (dialect.reference_notation if dialect is not None and dialect.reference_notation else None)
        or reference_notation
        or "prose"
    )
    if notation == "tags" and (bound_references or has_audio_video or char_ref_videos):
        if has_audio_video:
            clauses.append(
                BudgetClause(
                    text="Animate starting from @image1 in time with the vocal in @video1.",
                    tier="refs",
                    label="refs_start",
                )
            )
        else:
            clauses.append(
                BudgetClause(
                    text="Animate starting from @image1.",
                    tier="refs",
                    label="refs_start",
                )
            )
        img_parts: list[str] = []
        vid_parts: list[str] = []
        img_slot = 1
        vid_slot = 1 if has_audio_video else 0
        for char_label, reused_base in char_ref_videos:
            vid_slot += 1
            if reused_base:
                vid_parts.append(
                    f"@video{vid_slot} shows {char_label}'s turnaround reference video: "
                    f"prioritize facial identity and natural movement from @video{vid_slot} "
                    "while wearing the outfit shown in the state reference sheet and @image1"
                )
            else:
                vid_parts.append(
                    f"@video{vid_slot} shows {char_label}'s turnaround reference video: "
                    "match their facial identity, hair, and natural movement"
                )
        for role in bound_references or ():
            if role == "previz_video":
                vid_slot += 1
                vid_parts.append(
                    f"@video{vid_slot} is the previz blocking video: follow its camera "
                    "movement, timing, and staging"
                )
                continue
            if role == "driving_video":
                vid_slot += 1
                vid_parts.append(
                    f"@video{vid_slot} is the driving motion video: follow its motion "
                    "trajectory and timing"
                )
                continue
            if role == "context_video":
                vid_slot += 1
                vid_parts.append(
                    f"@video{vid_slot} provides the preceding shot's trailing context video: "
                    "continue seamlessly from its motion, lighting, and room geometry"
                )
                continue
            if role == "reference_video" or role.startswith("reference_video_"):
                vid_slot += 1
                idx_s = role.removeprefix("reference_video_") if "_" in role else "1"
                c_idx = int(idx_s) - 1 if idx_s.isdigit() else 0
                cname = (
                    resolved.characters[c_idx].name
                    if 0 <= c_idx < len(resolved.characters) and resolved.characters[c_idx].name
                    else f"performer #{c_idx + 1}"
                )
                vid_parts.append(f"@video{vid_slot} shows {cname}'s turnaround reference video")
                continue
            desc = still_ref_role_description(
                role,
                prop_name=(bound_prop_names or {}).get(role),
                shows_performers=resolved.shot_type.shows_singer,
                characters=resolved.characters,
                hands_detail=(resolved.face_visibility is FaceVisibilityMode.HANDS_DETAIL),
            )
            if desc is None:
                continue
            img_slot += 1
            img_parts.append(f"@image{img_slot} shows {desc}")
        if img_parts:
            clauses.append(BudgetClause(text="; ".join(img_parts), tier="refs", label="refs_img"))
        if vid_parts:
            clauses.append(BudgetClause(text="; ".join(vid_parts), tier="refs", label="refs_vid"))
        if bound_references and "previz_video" in bound_references and resolved.previz_mapping:
            clauses.append(
                BudgetClause(
                    text=f"Stand-in mapping: {resolved.previz_mapping}",
                    tier="refs",
                    label="previz_mapping",
                )
            )
    elif bound_references or char_ref_videos:
        extra_video_notes: list[str] = []
        image_only_roles: list[str] = []
        for role in bound_references or ():
            if role == "driving_video":
                extra_video_notes.append(
                    "Follow the motion trajectory and timing from the attached driving video."
                )
            elif role == "context_video":
                extra_video_notes.append(
                    "Continue seamlessly from the motion, lighting, and room geometry of the "
                    "preceding context video."
                )
            else:
                image_only_roles.append(role)
        for char_label, reused_base in char_ref_videos:
            if reused_base:
                extra_video_notes.append(
                    f"Prioritize {char_label}'s facial identity and natural movement from the "
                    "base turnaround reference video while wearing the outfit shown in the "
                    "state reference sheet."
                )
        refs_clause = _render_references(
            image_only_roles,
            bound_prop_names=bound_prop_names,
            notation=notation,
            shows_performers=resolved.shot_type.shows_singer,
            characters=resolved.characters,
            for_motion=True,
            hands_detail=(resolved.face_visibility is FaceVisibilityMode.HANDS_DETAIL),
        )
        if refs_clause:
            clauses.append(BudgetClause(text=refs_clause, tier="refs", label="refs"))
        if extra_video_notes:
            clauses.append(
                BudgetClause(text=" ".join(extra_video_notes), tier="refs", label="refs_video")
            )
        if bound_references and "previz_video" in bound_references and resolved.previz_mapping:
            clauses.append(
                BudgetClause(
                    text=f"Stand-in mapping: {resolved.previz_mapping}",
                    tier="refs",
                    label="previz_mapping",
                )
            )

    if resolved.palette_mode_cue:
        clauses.append(
            BudgetClause(
                text=f"Maintain {resolved.palette_mode_cue}.",
                tier="flavor",
                label="palette_mode",
            )
        )
    if (
        resolved.shot_type is ShotType.BROLL
        and resolved.camera_move is CameraMove.STATIC
        and resolved.props
    ):
        clauses.append(
            BudgetClause(
                text=(
                    "Keep foreground prop(s) completely stationary and rigidly grounded in place; "
                    "animate only subtle ambient light or atmosphere."
                ),
                tier="flavor",
                label="broll_static_prop_anchor",
            )
        )
    if (
        resolved.monumental_scale
        and resolved.framing is Framing.WIDE
        and resolved.shot_type is not ShotType.LIPSYNC
    ):
        clauses.append(
            BudgetClause(
                text="Measured, weighty motion proportional to the monumental scale.",
                tier="flavor",
                label="monumental_scale",
            )
        )

    if (
        resolved.shot_type.shows_singer
        and resolved.face_visibility is not FaceVisibilityMode.HANDS_DETAIL
    ):
        hide_frontal_invariants = resolved.face_visibility in (
            FaceVisibilityMode.REAR,
            FaceVisibilityMode.SILHOUETTE,
        )
        pinned: list[str] = []
        if hide_frontal_invariants:
            from mvdirector.planning.prompts import scrub_frontal_facial_details

            for c in resolved.characters:
                if not c.invariants.strip():
                    continue
                scrubbed = scrub_frontal_facial_details(
                    c.invariants.strip(), preserve_accessories=False
                ).strip()
                if scrubbed:
                    pinned.append(scrubbed)
        else:
            pinned = [c.invariants.strip() for c in resolved.characters if c.invariants.strip()]
        if pinned:
            clauses.append(
                BudgetClause(
                    text=f"Always: {'; '.join(dict.fromkeys(pinned))}",
                    tier="governed",
                    label="invariants",
                )
            )

    # 5. Optional active rules + continuity + dialect motion cue.
    if resolved.active_rules:
        clauses.append(
            BudgetClause(text=" ".join(resolved.active_rules[:3]), tier="flavor", label="rules")
        )
    if resolved.allow_cuts:
        clauses.append(
            BudgetClause(
                text=(
                    "Hard cuts between distinct camera angles preserving opening frame identity "
                    "and setting."
                ),
                tier="setting",
                label="continuity",
            )
        )
    elif single_take:
        clauses.append(
            BudgetClause(
                text="Single continuous shot preserving opening frame identity and setting.",
                tier="setting",
                label="continuity",
            )
        )
    effective_cue = (
        prompt_cue
        if prompt_cue is not None
        else (dialect.motion_cue if dialect is not None else None)
    )
    if effective_cue:
        clauses.append(BudgetClause(text=effective_cue, tier="flavor", label="cue"))

    rendered, clamps = fit_prompt_budget_with_report(
        clauses, max_words=max_words, max_chars=max_chars
    )
    return rendered, clamps, max_words


def render_motion_prompt_with_report(
    resolved: ResolvedShotIntent,
    *,
    dialect: PromptDialectSpec | None = None,
    bound_references: Sequence[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    reference_notation: str | None = None,
    has_audio_video: bool = False,
    include_lyrics: bool = False,
    single_take: bool = True,
    prompt_cue: str | None = None,
    char_ref_videos: Sequence[tuple[str, bool]] = (),
) -> tuple[str, list[ClampRecord]]:
    """Compile a ``ResolvedShotIntent`` into a priority-budgeted motion prompt + drop report."""
    rendered, clamps, _ = render_motion_prompt_detailed(
        resolved,
        dialect=dialect,
        bound_references=bound_references,
        bound_prop_names=bound_prop_names,
        reference_notation=reference_notation,
        has_audio_video=has_audio_video,
        include_lyrics=include_lyrics,
        single_take=single_take,
        prompt_cue=prompt_cue,
        char_ref_videos=char_ref_videos,
    )
    return rendered, clamps


def render_motion_prompt(
    resolved: ResolvedShotIntent,
    *,
    dialect: PromptDialectSpec | None = None,
    bound_references: Sequence[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    reference_notation: str | None = None,
    has_audio_video: bool = False,
    include_lyrics: bool = False,
    single_take: bool = True,
    prompt_cue: str | None = None,
    char_ref_videos: Sequence[tuple[str, bool]] = (),
) -> str:
    """Compile a ``ResolvedShotIntent`` into a tight, budgeted (35-70w) motion prompt."""
    rendered, _ = render_motion_prompt_with_report(
        resolved,
        dialect=dialect,
        bound_references=bound_references,
        bound_prop_names=bound_prop_names,
        reference_notation=reference_notation,
        has_audio_video=has_audio_video,
        include_lyrics=include_lyrics,
        single_take=single_take,
        prompt_cue=prompt_cue,
        char_ref_videos=char_ref_videos,
    )
    return rendered


def render_semantic_qc_prompt(
    resolved: ResolvedShotIntent,
    *,
    kind: AssetKind | None = None,
) -> str:
    """Render a slot-free semantic description for Vision QC (zero ``@imageN`` / ``Picture N``)."""
    parts: list[str] = []
    framing_label = _FRAMING_PHRASES.get(resolved.framing, resolved.framing.value)
    angle_phrase = _ANGLE_PHRASES.get(resolved.camera_angle, "")
    face_phrase = _FACE_VISIBILITY_PHRASES.get(resolved.face_visibility, "")
    header = ", ".join(p for p in (framing_label, angle_phrase, face_phrase) if p)
    if header:
        parts.append(_ensure_period(header))
    if resolved.raw_still_override:
        parts.append(_ensure_period(_polish_hygiene(resolved.raw_still_override)))
    elif resolved.still_scene:
        parts.append(_ensure_period(_polish_hygiene(resolved.still_scene)))
    bg_note = inhabited_background_clause(resolved)
    if bg_note and not resolved.raw_still_override:
        parts.append(_ensure_period(bg_note))
    if kind is not AssetKind.STILL:
        if resolved.raw_motion_override:
            parts.append(_ensure_period(_polish_hygiene(resolved.raw_motion_override)))
        else:
            motion_text = _polish_hygiene(resolved.motion_action) if resolved.motion_action else ""
            if motion_text:
                parts.append(_ensure_period(motion_text))
            cam_phrase = _CAMERA_MOVE_PHRASES.get(resolved.camera_move, "")
            if cam_phrase and _should_suppress_camera_clause(resolved, motion_text):
                cam_phrase = ""
            if cam_phrase:
                parts.append(_ensure_period(cam_phrase))
    if resolved.diegetic_text and resolved.composited_surface not in ("screen", "sign"):
        parts.append(f'Diegetic text: "{resolved.diegetic_text}".')
    return _polish_hygiene(" ".join(parts))


def render_end_frame_prompt(
    resolved: ResolvedShotIntent,
    *,
    dialect: PromptDialectSpec | None = None,
    bound_references: Sequence[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    reference_notation: str | None = None,
    locomotion: bool | None = None,
) -> str:
    """Compile a coherent end-frame still prompt for first-last-frame video workflows."""
    if resolved.motion_action:
        from mvdirector.planning.prompts import is_locomotion_text

        is_loco = is_locomotion_text(resolved.motion_action) if locomotion is None else locomotion
        parity_note = (
            "Keep the exact same set, lighting, horizon line, and camera framing as Frame 1 "
            "while the subject advances cleanly along the locomotion path."
            if is_loco
            else "Match Frame 1 camera distance, framing scale, set layout, wardrobe, and lighting."
        )
        ending_note = (
            f"End-frame moment completing the motion: {resolved.motion_action}. {parity_note}"
        )
    else:
        ending_note = (
            "End-frame moment holding consistent camera distance, framing, wardrobe, and location."
        )
    rendered, _ = render_still_prompt_with_report(
        resolved,
        dialect=dialect,
        bound_references=bound_references,
        bound_prop_names=bound_prop_names,
        reference_notation=reference_notation,
        end_frame_note=ending_note,
    )
    return rendered


def render_negative_prompt(
    resolved: ResolvedShotIntent,
    *,
    dialect: PromptDialectSpec | None = None,
    extra_terms: Sequence[str] = (),
    is_distilled: bool = False,
) -> str:
    """Format negative prompt according to dialect rules and diegetic-text exemptions."""
    if dialect is not None:
        if dialect.negative_style == "none":
            return ""
        if is_distilled and dialect.disable_negative_when_distilled:
            return ""

    terms: list[str] = []
    seen: set[str] = set()
    suppress_text = bool(
        resolved.diegetic_text
        and resolved.composited_surface not in ("screen", "sign")
        and (dialect is None or dialect.suppress_no_text_when_diegetic)
    )

    for raw in (*resolved.negative_terms, *extra_terms):
        cleaned = _polish_hygiene(raw).strip(" ,;.")
        if not cleaned:
            continue
        low = cleaned.lower()
        if suppress_text and any(k in low for k in ("text", "subtitle", "lettering", "signage")):
            continue
        if low not in seen:
            seen.add(low)
            terms.append(cleaned)

    if not terms:
        return ""
    if resolved.is_uninhabited_broll:
        for term in ("people", "person", "performer", "human figure"):
            if term not in seen:
                seen.add(term)
                terms.append(term)
    if dialect is not None and dialect.negative_style == "sentences":
        out = "Avoid: " + ", ".join(terms) + "."
    else:
        out = ", ".join(terms)
    max_neg = dialect.max_negative_chars if dialect is not None else None
    if max_neg is not None and max_neg > 0 and len(out) > max_neg:
        out = trim_prompt_cleanly(out, max_neg)
    return out
