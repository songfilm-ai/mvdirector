# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Consolidated plan-time prompt linting and two-pass self-healing orchestrator.

Pass A (deterministic, zero LLM tokens):
- Enforces typed ``ShotSpec`` lip-sync invariants without relaxing Tier 0 rules.
- Reuses shipped lip-sync vocal-coverage and stationary-motion helpers.
- Strips prose-axis trespass and post-sanitizer grammar defects cleanly.
- Deduplicates repeated negative tokens and compiled clauses, enforcing budgets
  on sentence boundaries.
- Diversifies runs of identical framing on consecutive stationary lip-sync shots.

Pass B (consolidated LLM repair under one shared budget):
- Merges remaining error-severity lint findings, glitch-guard findings, and
  prose-caused composed-prompt audit conflicts into a single ``rewrite_flagged_shots``
  batch capped by ``config.planning.llm_repair_budget`` (default 1 round, <=12 shots).
- Re-lints every rewritten shot and rolls back atomically if its error count does
  not strictly decrease or if a Tier 0-owned field was altered.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from mvdirector.generation.preflight import CoverageFinding, lint_reference_coverage
from mvdirector.llm import LLMClient
from mvdirector.models import (
    CameraMove,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MouthStateMode,
    Shot,
    ShotSpec,
    ShotType,
    VideoRole,
    update_shot_spec,
)
from mvdirector.planning import prompts
from mvdirector.planning.glitch_guard import (
    GlitchFinding,
    lint_manifest_glitches,
    lint_shot_glitches,
    lint_shot_intent,
    rewrite_flagged_shots,
)
from mvdirector.planning.prompt_audit import (
    PromptAuditReport,
    PromptConflict,
    audit_composed_prompts,
    conflict_to_glitch_finding,
    persist_audit_findings,
)
from mvdirector.planning.prompt_intent import PromptLabels
from mvdirector.planning.prompt_lint import (
    _BRACKET_META_TAG_RE,
    _CAMERA_DYNAMIC_RE,
    _CAMERA_STATIC_RE,
    _CLAUSE_PREPOSITIONS,
    _DANGLING_ARTICLE_RE,
    _FRAMING_ANY_RE,
    _MID_WORD_TRUNCATION_RE,
    _MOUTH_CLOSED_RE,
    _MOUTH_HIDING_VISIBILITY,
    _MOUTH_SINGING_RE,
    _ORPHAN_PREP_FRAGMENT_RE,
    _PERIOD_LOWER_RE,
    _PROSE_LIGHTING_POLARITY_RE,
    _RAW_SNAKE_ENUM_RE,
    _SENTENCE_SPLIT_RE,
    MOTION_MAX_WORDS,
    STILL_MAX_WORDS,
    LintIssue,
    LintReport,
    detect_wardrobe_look_mismatch,
    find_closed_mouth_vocal_leak,
    lint_manifest_prompts,
    lint_shot_prompts,
    scrub_closed_mouth_vocal_leaks,
)
from mvdirector.planning.prop_continuity import (
    clear_held_prop_regressions,
    restore_held_prop_regressions,
    shot_held_prop_regressions,
)
from mvdirector.planning.renderer import (
    _CLOSEUP_LOWER_BODY_STAGING_RE,
    is_safe_period_comma_abbrev,
)
from mvdirector.planning.telemetry import (
    PromptEventModality,
    PromptEventSink,
    PromptQualityEvent,
    compute_vocal_coverage,
    emit_prompt_event,
    sanitize_enum_token,
    sanitize_rule_slug,
)

if TYPE_CHECKING:
    from mvdirector.config import ProjectConfig
    from mvdirector.models import Analysis

log = logging.getLogger(__name__)

_FRAMING_ORDER: tuple[Framing, ...] = (
    Framing.CLOSE_UP,
    Framing.MEDIUM_CLOSE,
    Framing.MEDIUM,
    Framing.WIDE,
)

_DOUBLED_HYPHEN_RE = re.compile(r"\b([a-z]+)-(in|out|up|back)-\2\b", re.IGNORECASE)
_SPACE_PUNCT_RE = re.compile(r"\s+([,.;!?])")
_MULTI_PUNCT_RE = re.compile(r"([,;!?])\s*[,;!?]+|(?<!\.)\.\.(?!\.)")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Minimal helper tuples for span-aware framing-trespass stripping (head nouns, articles,
# passive framing introducers).
_FRAMING_HEAD_NOUNS: tuple[str, ...] = ("shot", "framing")
_FRAMING_ARTICLES: tuple[str, ...] = ("a", "an", "the")
_FRAMING_INTRO_PARTICIPLES: tuple[str, ...] = ("framed", "captured")
_VOCAL_EMPTY_CONNECTOR_CLAUSE_RE = re.compile(
    r",\s*(?:(?:while|as|when|and|or|but)\s*)?,",
    re.IGNORECASE,
)
_VOCAL_WHILE_WITH_RE = re.compile(r"\b(?:while|as|when)\s+with\b", re.IGNORECASE)
_VOCAL_DOUBLE_CONNECTOR_ING_RE = re.compile(
    r"\b(?:(?:while|as|when)\s+(?:and|or)|(?:and|or)\s+(?:while|as|when))(?=\s+[a-z]+ing\b)",
    re.IGNORECASE,
)
_VOCAL_DOUBLE_CONNECTOR_FINITE_RE = re.compile(
    r"\b(?:(?:while|as|when)\s+(and|or)|(and|or)\s+(?:while|as|when))\b",
    re.IGNORECASE,
)
_VOCAL_COMMA_SUBORD_RE = re.compile(r",\s+(while|as)\b", re.IGNORECASE)
_VOCAL_LEADING_CONNECTOR_RE = re.compile(
    r"^(?:[,;:\s]*)(?:(?:while|as|when|and|or|but|with)\s*[,;:]\s*"
    r"|(?:while|as|when|and|or|but)\s+)+",
    re.IGNORECASE,
)
_VOCAL_SUBJECT_CORE = r"(?:(?:the\s+)?(?:performer|singer|vocalist|lead)|he|she|they)"
_VOCAL_AUX_OPT = r"(?:\s+(?:is|are|was|were|keeps?))?"
_VOCAL_TRAILING_CONNECTOR_RE = re.compile(
    rf"(?:,\s*|\s+)(?:(?:while|as|when|and|or|but)(?:\s+{_VOCAL_SUBJECT_CORE}{_VOCAL_AUX_OPT})?"
    r"|with|into|to|toward|towards)\s*([.!?]?)\s*$",
    re.IGNORECASE,
)
_VOCAL_COMMA_END_RE = re.compile(r"[,;:]+\s*([.!?]?)$")
_VOCAL_BARE_SUBJECT_RE = re.compile(
    rf"^{_VOCAL_SUBJECT_CORE}{_VOCAL_AUX_OPT}\s*[.!?]?$",
    re.IGNORECASE,
)
_VOCAL_SUBJECT_COORD_RE = re.compile(
    rf"^(?P<subj>{_VOCAL_SUBJECT_CORE})(?P<aux>{_VOCAL_AUX_OPT})\s*"
    r"(?:,\s*)?(?:and|or|but)\s+(?P<next>[A-Za-z]+)",
    re.IGNORECASE,
)
_VOCAL_SUBJECT_SUBORD_OR_COMMA_RE = re.compile(
    rf"^{_VOCAL_SUBJECT_CORE}{_VOCAL_AUX_OPT}\s*(?:[,;:]\s*|(?:while|as|when)\s+)",
    re.IGNORECASE,
)
_VOCAL_NEW_CLAUSE_STARTERS = frozenset(
    {"his", "her", "their", "the", "a", "an", "he", "she", "they", "it", "this", "that"}
)  # fmt: skip

_REWRITABLE_LINT_RULES: frozenset[str] = frozenset(
    {
        "contradictory_framing",
        "contradictory_lighting",
        "exterior_indoor_fixture_conflict",
        "diegetic_text_clash",
        "contradictory_camera_motion",
        "contradictory_mouth_state",
        "cross_section_rule_leak",
        "prose_axis_trespass",
        "raw_enum_leak",
        "bracket_meta_tag_leak",
        "broken_scrubber_grammar",
        "orphaned_prepositional_fragment",
        "mid_word_truncation",
        "duplicate_compiled_sentence",
    }
)


@dataclass
class _ShotSnapshot:
    """Immutable pre-Pass-B shot state used for atomic rollback."""

    still_prompt: str
    motion_prompt: str
    spec: ShotSpec | None
    framing: Framing
    shot_type: ShotType
    lock_mouth: bool
    held_prop_regressions: dict[str, tuple[str, str]] = field(default_factory=dict)


@dataclass
class PromptRepairReport:
    """Structured report from consolidated Pass A + Pass B plan-time prompt repair."""

    initial_lint: LintReport
    final_lint: LintReport
    pass_a_repaired_shot_ids: list[str] = field(default_factory=list)
    pass_b_repaired_shot_ids: list[str] = field(default_factory=list)
    pass_b_rolled_back_shot_ids: list[str] = field(default_factory=list)
    llm_rounds_used: int = 0
    glitch_findings: list[GlitchFinding] = field(default_factory=list)
    remaining_glitch_findings: list[GlitchFinding] = field(default_factory=list)
    audit_conflicts: list[PromptConflict] = field(default_factory=list)
    coverage_findings: list[CoverageFinding] = field(default_factory=list)
    events: list[PromptQualityEvent] = field(default_factory=list)

    @property
    def rewritten_shot_ids(self) -> list[str]:
        return list(dict.fromkeys([*self.pass_a_repaired_shot_ids, *self.pass_b_repaired_shot_ids]))


def _clean_grammar(text: str) -> str:
    """Normalize punctuation, deduplicate sentences, and remove sanitizer artifacts."""
    if not text or not text.strip():
        return ""
    cleaned = _BRACKET_META_TAG_RE.sub("", text)
    cleaned = _RAW_SNAKE_ENUM_RE.sub(lambda m: m.group(0).replace("_", " "), cleaned)
    cleaned = _DOUBLED_HYPHEN_RE.sub(r"\1-\2", cleaned)
    cleaned = _ORPHAN_PREP_FRAGMENT_RE.sub(".", cleaned)
    cleaned = _DANGLING_ARTICLE_RE.sub(r"\1", cleaned)
    cleaned = _MID_WORD_TRUNCATION_RE.sub("", cleaned)
    cleaned = _SPACE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _MULTI_PUNCT_RE.sub(lambda m: m.group(1) or ".", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip(" ,;:")
    cleaned = _PERIOD_LOWER_RE.sub(
        lambda m: (
            m.group(0)
            if is_safe_period_comma_abbrev(cleaned, m.start())
            else f"{m.group(1)}{m.group(2).upper()}"
        ),
        cleaned,
    )

    # Deduplicate repeated sentences (order-preserving, case-insensitive).
    deduped: list[str] = []
    seen: set[str] = set()
    for sent in _SENTENCE_SPLIT_RE.split(cleaned):
        s = sent.strip(" ,;:")
        if not s:
            continue
        key = " ".join(s.rstrip(".!?").split()).casefold()
        if len(key) >= 16:
            if key in seen:
                continue
            seen.add(key)
        deduped.append(s)

    joined = " ".join(deduped).strip()
    joined = _SPACE_PUNCT_RE.sub(r"\1", joined)
    joined = _MULTI_PUNCT_RE.sub(lambda m: m.group(1) or ".", joined)
    return _MULTI_SPACE_RE.sub(" ", joined).strip()


def _trim_to_sentence_budget(
    text: str,
    *,
    max_words: int,
    max_chars: int | None = None,
) -> str:
    """Trim ``text`` cleanly on sentence boundaries to stay within word/char budgets."""
    if not text:
        return ""
    words = text.split()
    if len(words) <= max_words and (max_chars is None or len(text) <= max_chars):
        return text

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    kept: list[str] = []
    for sent in sentences:
        candidate = " ".join([*kept, sent]).strip()
        if len(candidate.split()) <= max_words and (
            max_chars is None or len(candidate) <= max_chars
        ):
            kept.append(sent)
        elif not kept:
            # First sentence alone exceeds budget: trim on word boundary and finish cleanly.
            clipped_words = sent.split()[:max_words]
            clipped = " ".join(clipped_words).rstrip(" ,;:-")
            if max_chars is not None and len(clipped) > max_chars:
                clipped = clipped[: max(1, max_chars - 1)].rsplit(" ", 1)[0].rstrip(" ,;:-")
            if clipped and clipped[-1] not in ".!?":
                clipped += "."
            return _clean_grammar(clipped)
        else:
            break
    result = " ".join(kept).strip()
    return _clean_grammar(result)


def _skip_spaces(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in " \t":
        pos += 1
    return pos


def _scan_tokens(text: str, start: int, end: int) -> list[tuple[int, int, str]]:
    """Return ``(start, end, token)`` spans for whitespace-delimited tokens."""
    tokens: list[tuple[int, int, str]] = []
    i = start
    while i < end:
        while i < end and text[i].isspace():
            i += 1
        if i >= end:
            break
        tok_start = i
        while i < end and not text[i].isspace():
            i += 1
        tokens.append((tok_start, i, text[tok_start:i]))
    return tokens


def _next_word(text: str, pos: int) -> tuple[int, int, str] | None:
    """Return ``(start, end, word)`` for the next alphabetic word after horizontal spaces."""
    n = len(text)
    i = _skip_spaces(text, pos)
    if i >= n or not text[i].isalpha():
        return None
    w_start = i
    while i < n and (text[i].isalpha() or text[i] in "-'\u2019"):
        i += 1
    return (w_start, i, text[w_start:i])


def _tok_core(raw: str) -> str:
    return raw.strip(",;:()\"'\u2018\u2019\u201c\u201d").lower()


def _is_possessive_token(raw: str) -> bool:
    """Return True for singular (``'s``/``’s``) or plural (``s'``/``s’``) possessive tokens."""
    cleaned = raw.strip(',;:()"\u201c\u201d').lower()
    if cleaned.startswith(("'", "\u2018")):
        return False
    return cleaned.endswith(("'s", "\u2019s", "s'", "s\u2019"))


def _strip_one_framing_match(text: str, match: re.Match[str]) -> str:
    """Remove one ``_FRAMING_ANY_RE`` match conservatively without deleting subjects or verbs."""
    m_start, m_end = match.span()
    r_end = m_end
    matched_lower = match.group(0).lower()
    n = len(text)

    # 1. Absorb an immediately following framing head noun (e.g. "Tight close-up shot").
    if not matched_lower.endswith("shot"):
        nxt = _next_word(text, r_end)
        if nxt is not None:
            _, nxt_end, nxt_word = nxt
            nxt_low = nxt_word.lower()
            if nxt_low == "establishing":
                nxt2 = _next_word(text, nxt_end)
                if nxt2 is not None and nxt2[2].lower() in _FRAMING_HEAD_NOUNS:
                    r_end = nxt2[1]
            elif nxt_low in _FRAMING_HEAD_NOUNS:
                r_end = nxt_end

    # 2. Inspect what follows the framing NP ("of <subject>", delimiter, or closing paren).
    after_r = _skip_spaces(text, r_end)
    has_of = False
    after_of = r_end
    word_after = _next_word(text, r_end)
    if word_after is not None and word_after[2].lower() == "of":
        cand = _skip_spaces(text, word_after[1])
        if cand < n and (text[cand].isalnum() or text[cand] in "\"'\u2018\u201c("):
            has_of = True
            after_of = cand

    has_delim = False
    after_delim = r_end
    if not has_of and after_r < n:
        ch = text[after_r]
        if ch in ",:;\u2014\u2013" or (
            ch == "-" and after_r + 1 < n and text[after_r + 1].isspace()
        ):
            has_delim = True
            after_delim = _skip_spaces(text, after_r + 1)

    in_closing_paren = after_r < n and text[after_r] == ")"

    # 3. Locate nearest clause start (.!?;:) and segment start (.!?;:, or '(').
    # Segment scanning NEVER crosses commas or parentheses, preventing prior-clause deletion.
    clause_start = 0
    for idx in range(m_start - 1, -1, -1):
        if text[idx] in ".!?;:":
            clause_start = _skip_spaces(text, idx + 1)
            break

    seg_start = clause_start
    after_open_paren = False
    for idx in range(m_start - 1, clause_start - 1, -1):
        if text[idx] in ",(":
            after_open_paren = text[idx] == "("
            seg_start = _skip_spaces(text, idx + 1)
            break

    seg_tokens = _scan_tokens(text, seg_start, m_start)
    del_start = m_start
    consume_of = False
    mid_clause_of_comma = False

    # Rule A: prepositional framing wrapper ("in a <framing>", "framed/captured in a tight
    # close-up") or mid-clause indefinite "<a/an> <framing> of", ONLY when the article sits
    # directly before the match so locative phrases ("in the car close-up") are never deleted.
    rule_a_matched = False
    art_idx = len(seg_tokens) - 1
    if art_idx >= 1:
        art_core = _tok_core(seg_tokens[art_idx][2])
        if art_core in _FRAMING_ARTICLES:
            prev_core = _tok_core(seg_tokens[art_idx - 1][2])
            if prev_core in _CLAUSE_PREPOSITIONS or prev_core == "inside":
                prep_idx = art_idx - 1
                intro_idx = (
                    prep_idx - 1
                    if prep_idx >= 1
                    and _tok_core(seg_tokens[prep_idx - 1][2]) in _FRAMING_INTRO_PARTICIPLES
                    else None
                )
                if has_of:
                    if prev_core in ("in", "inside") or intro_idx is not None:
                        if intro_idx is None and prep_idx > 0 and art_core == "the":
                            del_start = m_start
                            consume_of = False
                        else:
                            del_start = (
                                seg_tokens[intro_idx][0]
                                if intro_idx is not None
                                else seg_tokens[prep_idx][0]
                            )
                            if del_start > seg_start:
                                mid_clause_of_comma = True
                            else:
                                consume_of = True
                    else:
                        del_start = seg_tokens[art_idx][0]
                        consume_of = True
                else:
                    ends_phrase = (
                        after_r >= n
                        or text[after_r] in ",;:.!?)\u2014\u2013"
                        or (
                            word_after is not None
                            and _tok_core(word_after[2]) in _CLAUSE_PREPOSITIONS
                        )
                    )
                    if ends_phrase:
                        del_start = (
                            seg_tokens[intro_idx][0]
                            if intro_idx is not None
                            else seg_tokens[prep_idx][0]
                        )
                    else:
                        del_start = m_start
                rule_a_matched = True
            elif has_of and art_core in ("a", "an"):
                del_start = seg_tokens[art_idx][0]
                consume_of = True
                rule_a_matched = True

    if not rule_a_matched:
        if not seg_tokens:
            # Rule B: framing sits directly at clause, comma, or parenthetical start.
            del_start = m_start
            consume_of = has_of
        else:
            first_raw = seg_tokens[0][2]
            first_core = _tok_core(first_raw)
            at_clause_open = not text[clause_start:seg_start].strip(" \t(\"'")
            mid_clause_proper_noun = not at_clause_open and first_raw[:1].isupper()
            is_short_lead = (
                len(seg_tokens) == 1
                and not mid_clause_proper_noun
                and not _is_possessive_token(first_raw)
            ) or (
                len(seg_tokens) == 2
                and (first_core in ("a", "an") or _tok_core(seg_tokens[1][2]) == "angle")
            )
            if after_open_paren and is_short_lead and (has_of or has_delim or in_closing_paren):
                # Rule C: standalone parenthetical framing note like "(dramatic medium shot)".
                del_start = seg_tokens[0][0]
                consume_of = has_of
            elif has_of:
                # Rule D: segment-initial leading modifier(s) before "<framing> of" (1 bare
                # modifier, "a/an <mod>", or "<mod> angle"). Longer/subject prefixes and
                # mid-clause proper nouns are preserved intact.
                if is_short_lead:
                    del_start = seg_tokens[0][0]
                    consume_of = True
                elif _is_possessive_token(seg_tokens[-1][2]):
                    # Possessive before "<framing> of" ("Maya's close-up of the guitar",
                    # "The dancers' wide shot of the stage"): strip only the framing term
                    # without injecting a stray comma.
                    del_start = m_start
                    consume_of = False
                else:
                    mid_clause_of_comma = True
            # Rule E (implicit): preserve all preceding subjects, names, and verbs intact.

    # 4. Splice cleanly, repairing punctuation seams and sentence-initial capitalization.
    if mid_clause_of_comma:
        before = text[:del_start].rstrip(" \t")
        after = text[after_of:]
        if not before or before[-1] in ",;:\u2014\u2013-":
            return f"{before} {after}" if before else after
        return f"{before}, {after}"

    if consume_of:
        del_end = after_of
    elif has_delim and (del_start == clause_start or (after_open_paren and del_start == seg_start)):
        del_end = after_delim
    else:
        del_end = r_end

    was_capitalized = del_start == clause_start and text[del_start : del_start + 1].isupper()
    before = text[:del_start]
    after = text[del_end:]

    # Drop empty parentheses left behind by parenthetical framing notes like "((wide shot))".
    before_r = before.rstrip(" \t")
    after_l = after.lstrip(" \t")
    while before_r.endswith("(") and after_l.startswith(")"):
        before = before_r[:-1]
        after = after_l[1:]
        before_r = before.rstrip(" \t")
        after_l = after.lstrip(" \t")

    if after_l and after_l[0] in ".,;:!?" and before_r and before_r[-1] in ",;:":
        before = before_r.rstrip(" ,;:")
        after = after_l
    elif del_start == clause_start:
        after = after.lstrip(" ,;:\u2014\u2013-")
        if not before.strip() and after.strip() in ("", ".", "!", "?"):
            return ""
        if was_capitalized and after and after[0].islower():
            after = after[0].upper() + after[1:]
    elif (
        before
        and not before[-1].isspace()
        and before[-1] not in "([\"'\u2018\u201c"
        and after
        and not after[0].isspace()
        and after[0] not in ".,;:!?)"
    ):
        after = " " + after

    return before + after


def _strip_framing_trespass(text: str) -> str:
    """Strip prose framing terms without leaving orphaned modifiers or dangling ``of`` seams."""
    updated = text
    for _ in range(32):
        match = _FRAMING_ANY_RE.search(updated)
        if match is None:
            break
        next_text = _strip_one_framing_match(updated, match)
        if next_text == updated:
            break
        updated = next_text
    return updated


def _strip_still_trespass(text: str, *, is_closeup_singer: bool) -> str:
    """Remove framing, lighting-polarity, and close-up lower-body trespass from ``still_scene``."""
    if not text:
        return ""
    updated = _strip_framing_trespass(text)
    updated = _PROSE_LIGHTING_POLARITY_RE.sub("", updated)
    if is_closeup_singer:
        updated = _CLOSEUP_LOWER_BODY_STAGING_RE.sub("", updated)
    return _clean_grammar(updated)


def _repair_subject_coord_seam(match: re.Match[str]) -> str:
    nxt = match.group("next")
    if nxt.casefold() in _VOCAL_NEW_CLAUSE_STARTERS:
        return nxt
    aux = match.group("aux") or ""
    if aux and nxt.casefold().endswith("ing"):
        return f"{match.group('subj')}{aux} {nxt}"
    return f"{match.group('subj')} {nxt}"


def _clean_vocal_scrub_sentence(sentence: str) -> str:
    """Repair dangling connectors/punctuation inside one sentence after vocal-leak removal."""
    s = _MULTI_SPACE_RE.sub(" ", sentence).strip()
    if not s:
        return ""
    s = _VOCAL_EMPTY_CONNECTOR_CLAUSE_RE.sub(", ", s)
    s = _VOCAL_WHILE_WITH_RE.sub("with", s)
    s = _VOCAL_DOUBLE_CONNECTOR_ING_RE.sub("while", s)
    s = _VOCAL_DOUBLE_CONNECTOR_FINITE_RE.sub(lambda m: m.group(1) or m.group(2) or "and", s)
    s = _VOCAL_COMMA_SUBORD_RE.sub(r" \1", s)
    s = _VOCAL_SUBJECT_COORD_RE.sub(_repair_subject_coord_seam, s)
    s = _VOCAL_SUBJECT_SUBORD_OR_COMMA_RE.sub("", s)
    s = _VOCAL_LEADING_CONNECTOR_RE.sub("", s)
    s = s.lstrip(" ,;:")
    s = _VOCAL_TRAILING_CONNECTOR_RE.sub(r"\1", s)
    s = _VOCAL_COMMA_END_RE.sub(r"\1", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    if not s or s in ".!?,;:" or _VOCAL_BARE_SUBJECT_RE.fullmatch(s):
        return ""
    if s[0].islower():
        s = s[0].upper() + s[1:]
    return s


def _strip_motion_trespass(text: str, *, lock_mouth: bool = False) -> str:
    """Remove camera-move and mouth-state trespass from ``motion_action``."""
    if not text:
        return ""
    updated = _CAMERA_DYNAMIC_RE.sub("", text)
    updated = _CAMERA_STATIC_RE.sub("", updated)
    updated = _MOUTH_CLOSED_RE.sub("", updated)
    before_vocal = updated
    has_vocal_leak = bool(
        (lock_mouth and find_closed_mouth_vocal_leak(before_vocal))
        or _MOUTH_SINGING_RE.search(before_vocal)
    )
    if has_vocal_leak:
        rebuilt: list[str] = []
        for sent in _SENTENCE_SPLIT_RE.split(before_vocal):
            scrubbed = scrub_closed_mouth_vocal_leaks(sent) if lock_mouth else sent
            scrubbed = _MOUTH_SINGING_RE.sub("", scrubbed)
            if scrubbed != sent:
                cleaned_sent = _clean_vocal_scrub_sentence(scrubbed)
                if cleaned_sent:
                    rebuilt.append(cleaned_sent)
            elif sent.strip():
                rebuilt.append(sent.strip())
        updated = " ".join(rebuilt)
    return _clean_grammar(updated)


def _dedup_tokens(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        cleaned = " ".join(str(raw).split()).strip(" ,;")
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            out.append(cleaned)
    return out


def _apply_stationary_lipsync_constraint(
    shot: Shot,
    *,
    prompt_event_sink: PromptEventSink | None = None,
) -> bool:
    """Apply stationary lip-sync motion constraint via ``update_shot_spec``."""
    spec = shot.spec
    if spec is None:
        return False
    spec_updates: dict[str, Any] = {}
    if spec.camera_move is not CameraMove.STATIC:
        spec_updates["camera_move"] = CameraMove.STATIC
    if spec.subject_locomotion == "traveling":
        spec_updates["subject_locomotion"] = "in_place"
    if (
        spec.motion_action
        and not prompts.motion_facts_bypass_travel_guard(
            spec,
            spec.motion_action,
            shot_id=shot.id,
            shot_type=shot.type.value,
            source="prompt_repair",
            prompt_event_sink=prompt_event_sink,
        )
        and prompts.has_camera_or_subject_travel(spec.motion_action)
    ):
        clean_action = prompts.constrain_stationary_lipsync_motion(spec.motion_action)
        clean_action = _strip_motion_trespass(clean_action)
        if clean_action != spec.motion_action:
            spec_updates["motion_action"] = clean_action
    if spec_updates:
        update_shot_spec(shot, **spec_updates)
        return True
    return False


def _sync_demoted_performance_spec(shot: Shot) -> None:
    """Keep ``shot.spec`` consistent after demoting a lyric-less lip-sync shot to performance."""
    if shot.spec is None:
        return
    updates: dict[str, Any] = {}
    is_closed_mouth = shot.lock_mouth or shot.spec.mouth_state is MouthStateMode.CLOSED
    if shot.lock_mouth and shot.spec.mouth_state is not MouthStateMode.CLOSED:
        updates["mouth_state"] = MouthStateMode.CLOSED
    if shot.spec.motion_action:
        cleaned = _strip_motion_trespass(shot.spec.motion_action, lock_mouth=is_closed_mouth)
        if cleaned != shot.spec.motion_action:
            updates["motion_action"] = cleaned
    if updates:
        update_shot_spec(shot, **updates)


def _snapshot_shot(shot: Shot) -> _ShotSnapshot:
    return _ShotSnapshot(
        still_prompt=shot.still_prompt,
        motion_prompt=shot.motion_prompt,
        spec=shot.spec.model_copy(deep=True) if shot.spec is not None else None,
        framing=shot.framing,
        shot_type=shot.type,
        lock_mouth=shot.lock_mouth,
        held_prop_regressions=shot_held_prop_regressions(shot),
    )


def _restore_shot(shot: Shot, snap: _ShotSnapshot) -> None:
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
    shot.type = snap.shot_type
    shot.lock_mouth = snap.lock_mouth
    restore_held_prop_regressions(shot, snap.held_prop_regressions)


def _tier0_fields_mutated(before: _ShotSnapshot, after: Shot) -> bool:
    """True if Pass B altered any Tier 0-owned structural field on ``after``."""
    if (
        after.type is not before.shot_type
        or after.framing is not before.framing
        or after.lock_mouth != before.lock_mouth
    ):
        return True
    b_spec = before.spec
    a_spec = after.spec
    if b_spec is not None and a_spec is not None:
        for attr in ("framing", "face_visibility", "mouth_state", "camera_move"):
            if getattr(a_spec, attr) != getattr(b_spec, attr):
                return True
    return False


def _run_pass_a_deterministic_repair(
    manifest: Manifest,
    *,
    config: ProjectConfig | None = None,
    analysis: Analysis | None = None,
    max_still_words: int = STILL_MAX_WORDS,
    max_motion_words: int = MOTION_MAX_WORDS,
    max_prompt_chars: int | None = None,
    initial_lint_issues: Sequence[LintIssue] | None = None,
    prompt_event_sink: PromptEventSink | None = None,
) -> list[str]:
    """Pass A deterministic repair (zero LLM tokens). Returns repaired shot IDs."""
    from mvdirector.planning import planner as _planner

    flagged_shot_ids: set[str] | None = None
    broll_cast_flagged_ids: set[str] | None = None
    if initial_lint_issues is not None:
        flagged_shot_ids = {issue.shot_id for issue in initial_lint_issues}
        broll_cast_flagged_ids = {
            issue.shot_id
            for issue in initial_lint_issues
            if issue.rule == "broll_names_unbound_character"
        }

    lipsync_widest = (
        config.planning.lipsync_widest_framing if config is not None else Framing.MEDIUM_CLOSE
    )
    cfg_min_vocal = (
        config.video.lipsync_min_vocal_fraction
        if config is not None and config.video.lipsync_min_vocal_fraction is not None
        else 0.0
    )
    min_vocal_frac = max(cfg_min_vocal, 0.45)
    has_aligned_lyrics = bool(
        analysis is not None
        and any(
            ln.text.strip()
            and ln.timing_source in ("aligned", "manual")
            and ln.start is not None
            and ln.end is not None
            and ln.end > ln.start
            for ln in analysis.lyric_lines
        )
    )

    repaired: list[str] = []
    repaired_set: set[str] = set()

    def _mark(shot_id: str) -> None:
        if shot_id not in repaired_set:
            repaired_set.add(shot_id)
            repaired.append(shot_id)

    stationary_lipsync_ids: set[str] = set()

    for shot in manifest.shots:
        # 1. Reuse shipped lyricless lip-sync demotion + low aligned-coverage sliver downgrade.
        if shot.type is ShotType.LIPSYNC:
            has_other_lipsync = any(
                s is not shot and s.type is ShotType.LIPSYNC for s in manifest.shots
            )
            if _planner.reconcile_lyricless_lipsync_shot(
                shot, analysis=analysis, has_other_lipsync=has_other_lipsync
            ):
                _sync_demoted_performance_spec(shot)
                _mark(shot.id)
            elif has_aligned_lyrics and has_other_lipsync and not (shot.lyrics or "").strip():
                _, ratio, bucket = compute_vocal_coverage(shot, analysis)
                if bucket in ("none", "low") or ratio < min_vocal_frac:
                    log.info(
                        "%s: Pass A downgrading low-coverage lyric-less lipsync sliver "
                        "(coverage=%.0f%%) to mouth-locked performance",
                        shot.id,
                        ratio * 100.0,
                    )
                    shot.type = ShotType.PERFORMANCE
                    shot.singers = []
                    shot.lock_mouth = True
                    shot.requires_audio_input = False
                    if shot.video_role is VideoRole.VOCAL_LIPSYNC_CLOSEUP:
                        shot.video_role = None
                    _sync_demoted_performance_spec(shot)
                    _mark(shot.id)

        # 1b. Promote B-roll shots that name declared cast members without bindings to
        # mouth-locked performance so character reference sheets stay attached.
        if (
            shot.type is ShotType.BROLL
            and manifest.characters
            and not shot.characters
            and not shot.character
            and (broll_cast_flagged_ids is None or shot.id in broll_cast_flagged_ids)
        ):
            text_parts = [shot.still_prompt, shot.motion_prompt]
            if shot.spec is not None:
                text_parts.extend([shot.spec.still_scene, shot.spec.motion_action])
            leaked_cast = _planner._broll_mentions_cast(
                " ".join(p for p in text_parts if p),
                manifest.characters,
            )
            if leaked_cast:
                log.info(
                    "%s: Pass A promoting broll naming unbound cast %s to mouth-locked performance",
                    shot.id,
                    ", ".join(leaked_cast),
                )
                shot.type = ShotType.PERFORMANCE
                shot.lock_mouth = True
                shot.characters = list(leaked_cast)
                shot.character = leaked_cast[0]
                if shot.spec is not None and shot.spec.mouth_state is not MouthStateMode.CLOSED:
                    update_shot_spec(shot, mouth_state=MouthStateMode.CLOSED)
                _mark(shot.id)

        # 1c. Reconcile unambiguous wardrobe look-tag drift against still prose.
        wardrobe_mismatch = detect_wardrobe_look_mismatch(manifest, shot)
        if wardrobe_mismatch is not None:
            w_cid, w_cur, w_target, w_garment = wardrobe_mismatch
            log.info(
                "%s: Pass A reconciling wardrobe state %r -> %r (matched garment %r)",
                shot.id,
                w_cur,
                w_target,
                w_garment,
            )
            if w_cid is not None:
                shot.character_wardrobes[w_cid] = w_target
                if shot.wardrobe == w_cur or (
                    shot.wardrobe is None and len(manifest.characters) == 1
                ):
                    shot.wardrobe = w_target
            else:
                shot.wardrobe = w_target
            _mark(shot.id)

        # 2. Typed ShotSpec lip-sync Tier 0 consistency (never relaxes Tier 0).
        if shot.type is ShotType.LIPSYNC:
            spec_updates: dict[str, Any] = {}
            cur_framing = (
                shot.spec.framing
                if shot.spec is not None and shot.spec.framing is not None
                else shot.framing
            )
            if _FRAMING_ORDER.index(cur_framing) > _FRAMING_ORDER.index(lipsync_widest):
                spec_updates["framing"] = lipsync_widest
            if shot.spec is not None:
                if (
                    shot.spec.face_visibility is not None
                    and shot.spec.face_visibility in _MOUTH_HIDING_VISIBILITY
                ):
                    spec_updates["face_visibility"] = FaceVisibilityMode.FRONTAL
                if not shot.lock_mouth and shot.spec.mouth_state is MouthStateMode.CLOSED:
                    spec_updates["mouth_state"] = MouthStateMode.SINGING
            if spec_updates:
                update_shot_spec(shot, **spec_updates)
                _mark(shot.id)

        # 3. Stationary lip-sync motion sync (reusing shipped constrain_stationary_lipsync_motion).
        if (
            shot.type is ShotType.LIPSYNC
            and config is not None
            and not _planner._shot_profile_supports_camera_motion(shot, config, manifest)
        ):
            stationary_lipsync_ids.add(shot.id)
            if _apply_stationary_lipsync_constraint(shot, prompt_event_sink=prompt_event_sink):
                _mark(shot.id)

        # 4. Strip prose-axis trespass, fix grammar hygiene, dedup negatives, trim budgets.
        # Skip expensive regex scrubbing on shots that passed initial static lint cleanly.
        needs_prose_scrub = flagged_shot_ids is None or shot.id in flagged_shot_ids
        eff_framing = (
            shot.spec.framing
            if shot.spec is not None and shot.spec.framing is not None
            else shot.framing
        )
        is_closeup_singer = eff_framing is Framing.CLOSE_UP and shot.type.shows_singer

        if shot.spec is not None:
            spec_updates = {}
            if needs_prose_scrub and shot.spec.still_scene:
                new_scene = _strip_still_trespass(
                    shot.spec.still_scene, is_closeup_singer=is_closeup_singer
                )
                new_scene = _trim_to_sentence_budget(
                    new_scene, max_words=max_still_words, max_chars=max_prompt_chars
                )
                if new_scene != shot.spec.still_scene:
                    spec_updates["still_scene"] = new_scene
            if needs_prose_scrub and shot.spec.motion_action:
                is_closed_mouth = shot.lock_mouth or shot.spec.mouth_state is MouthStateMode.CLOSED
                new_action = _strip_motion_trespass(
                    shot.spec.motion_action,
                    lock_mouth=is_closed_mouth,
                )
                new_action = _trim_to_sentence_budget(
                    new_action, max_words=max_motion_words, max_chars=max_prompt_chars
                )
                if new_action != shot.spec.motion_action:
                    spec_updates["motion_action"] = new_action
            if shot.spec.negative_additions:
                deduped_neg = _dedup_tokens(shot.spec.negative_additions)
                if deduped_neg != shot.spec.negative_additions:
                    spec_updates["negative_additions"] = deduped_neg
            if spec_updates:
                update_shot_spec(shot, **spec_updates)
                _mark(shot.id)

    # 5. Diversify runs of >3 consecutive identical-framing stationary lip-sync shots when safe.
    if lipsync_widest is not Framing.CLOSE_UP and len(stationary_lipsync_ids) > 3:
        run_count = 0
        prev_framing: Framing | None = None
        for shot in manifest.shots:
            is_stationary_solo = (
                shot.type is ShotType.LIPSYNC
                and shot.id in stationary_lipsync_ids
                and len(shot.singers) <= 1
                and shot.framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
            )
            if not is_stationary_solo:
                run_count = 0
                prev_framing = None
                continue
            if shot.framing is prev_framing:
                run_count += 1
                if run_count > 3:
                    alt = (
                        Framing.MEDIUM_CLOSE
                        if shot.framing is Framing.CLOSE_UP
                        else Framing.CLOSE_UP
                    )
                    update_shot_spec(shot, framing=alt)
                    _mark(shot.id)
                    prev_framing = alt
                    run_count = 1
            else:
                prev_framing = shot.framing
                run_count = 1

    return repaired


def _lint_issue_to_glitch_finding(issue: LintIssue) -> GlitchFinding | None:
    """Convert an error-severity shot ``LintIssue`` into a ``GlitchFinding`` for Pass B."""
    if issue.severity != "error" or issue.rule not in _REWRITABLE_LINT_RULES:
        return None
    if issue.modality == "still":
        field_name: Literal["still_prompt", "motion_prompt"] = "still_prompt"
    elif issue.modality == "motion":
        field_name = "motion_prompt"
    else:
        return None
    return GlitchFinding(
        shot_id=issue.shot_id,
        field=field_name,
        rule_id=issue.rule,
        matched=issue.snippet or issue.rule,
        reason=issue.message,
        rewrite_guidance=(
            f"Fix the {issue.rule.replace('_', ' ')} defect in {field_name} while preserving "
            "the shot's story beat and keeping all typed framing/camera/mouth axes intact."
        ),
    )


def _shot_error_count(
    manifest: Manifest,
    shot: Shot,
    *,
    mirror_allowed: bool,
    char_names: Sequence[str],
    labels: PromptLabels | None,
    max_still_words: int,
    max_motion_words: int,
    max_prompt_chars: int | None,
) -> int:
    still_p = prompts.compose_still_prompt(manifest, shot)
    motion_p = prompts.compose_motion_prompt(manifest, shot)
    lint_errs = sum(
        1
        for i in lint_shot_prompts(
            manifest,
            shot,
            still_prompt=still_p,
            motion_prompt=motion_p,
            max_still_words=max_still_words,
            max_motion_words=max_motion_words,
            max_prompt_chars=max_prompt_chars,
        )
        if i.severity == "error"
    )
    glitch_errs = len(
        lint_shot_glitches(shot, mirror_motif_allowed=mirror_allowed, character_names=char_names)
    )
    intent_errs = len(lint_shot_intent(manifest, shot, labels))
    return lint_errs + glitch_errs + intent_errs


def _issue_key(issue: LintIssue) -> tuple[str, str, str]:
    return (issue.shot_id, issue.modality, issue.rule)


def _modality_for_event(modality: str) -> PromptEventModality:
    if modality == "still":
        return "still"
    if modality == "motion":
        return "motion"
    return "both"


def repair_manifest_prompts(
    manifest: Manifest,
    *,
    config: ProjectConfig | None = None,
    analysis: Analysis | None = None,
    llm: LLMClient | None = None,
    prompt_labels: Mapping[str, PromptLabels] | None = None,
    overlay_hook: Any | None = None,
    prompt_event_sink: PromptEventSink | None = None,
    include_bible: bool = True,
    include_asset_prompts: bool = True,
    max_still_words: int = STILL_MAX_WORDS,
    max_motion_words: int = MOTION_MAX_WORDS,
    max_prompt_chars: int | None = None,
) -> PromptRepairReport:
    """Run unified static lint + Pass A deterministic repair + consolidated Pass B LLM repair.

    Replaces the separate glitch-guard and composed-prompt-audit rewrite passes with one
    orchestrator sharing ``config.planning.llm_repair_budget`` (default 1 round, <=12 shots,
    error-severity only) and atomic per-shot rollback.
    """
    from mvdirector.planning import glitch_guard as _gg
    from mvdirector.planning import planner as _planner

    shots_by_id = {s.id: s for s in manifest.shots}

    # 1. Initial unified lint (fast deterministic scan).
    initial_lint = lint_manifest_prompts(
        manifest,
        analysis=analysis,
        include_bible=include_bible,
        include_asset_prompts=include_asset_prompts,
        max_still_words=max_still_words,
        max_motion_words=max_motion_words,
        max_prompt_chars=max_prompt_chars,
    )
    initial_glitches = lint_manifest_glitches(manifest, prompt_labels=prompt_labels)
    coverage_findings = lint_reference_coverage(manifest)

    auto_repair_enabled = True if config is None else bool(config.planning.auto_repair_prompts)
    pass_a_ids: list[str] = []
    if auto_repair_enabled:
        pass_a_ids = _run_pass_a_deterministic_repair(
            manifest,
            config=config,
            analysis=analysis,
            max_still_words=max_still_words,
            max_motion_words=max_motion_words,
            max_prompt_chars=max_prompt_chars,
            initial_lint_issues=initial_lint.issues,
            prompt_event_sink=prompt_event_sink,
        )

    # Skip redundant re-compose/re-lint on clean plans where Pass A made zero changes.
    if pass_a_ids:
        post_a_lint = lint_manifest_prompts(
            manifest,
            analysis=analysis,
            include_bible=include_bible,
            include_asset_prompts=include_asset_prompts,
            max_still_words=max_still_words,
            max_motion_words=max_motion_words,
            max_prompt_chars=max_prompt_chars,
        )
        post_a_glitches = lint_manifest_glitches(manifest, prompt_labels=prompt_labels)
    else:
        post_a_lint = initial_lint
        post_a_glitches = initial_glitches

    # Optional composed-prompt audit extraction (never runs its own separate rewrite pass).
    audit_mode = config.planning.audit_composed_prompts if config is not None else "off"
    audit_report: PromptAuditReport | None = None
    audit_conflicts: list[PromptConflict] = []
    if audit_mode != "off" and llm is not None:
        audit_report = audit_composed_prompts(
            manifest,
            llm,
            config=config,
            rewrite=False,
            overlay_hook=overlay_hook,
        )
        audit_conflicts = list(audit_report.conflicts)

    # 2. Merge remaining error-severity lint findings + glitches + audit conflicts for Pass B.
    findings_by_shot: dict[str, list[GlitchFinding]] = {}
    seen_finding_keys: dict[str, set[tuple[str, str]]] = {}

    def _add_finding(finding: GlitchFinding) -> None:
        if finding.shot_id not in shots_by_id:
            return
        fkey = (finding.field, finding.rule_id)
        seen = seen_finding_keys.setdefault(finding.shot_id, set())
        if fkey in seen:
            return
        seen.add(fkey)
        findings_by_shot.setdefault(finding.shot_id, []).append(finding)

    for gf in post_a_glitches:
        _add_finding(gf)
    for issue in post_a_lint.issues:
        converted = _lint_issue_to_glitch_finding(issue)
        if converted is not None:
            _add_finding(converted)
    if audit_mode == "rewrite":
        for conflict in audit_conflicts:
            if conflict.composer_only:
                continue
            shot = shots_by_id.get(conflict.shot_id)
            if shot is not None:
                _add_finding(conflict_to_glitch_finding(shot, conflict))

    # 3. Consolidated Pass B LLM repair under shared budget with atomic rollback.
    max_rounds = config.planning.llm_repair_budget.max_rounds if config is not None else 1
    max_shots = config.planning.llm_repair_budget.max_shots if config is not None else 12

    pass_b_repaired: list[str] = []
    pass_b_rolled_back: list[str] = []
    llm_rounds_used = 0

    if (
        auto_repair_enabled
        and llm is not None
        and max_rounds > 0
        and max_shots > 0
        and findings_by_shot
    ):
        mirror_allowed = _gg._bible_centers_on_mirror(manifest.visual_bible)
        char_names = _gg._manifest_character_names(manifest)

        # Rank by finding count descending, tie-breaking by manifest order.
        order_index = {s.id: idx for idx, s in enumerate(manifest.shots)}
        ranked_ids = sorted(
            findings_by_shot.keys(),
            key=lambda sid: (-len(findings_by_shot[sid]), order_index.get(sid, 0)),
        )[:max_shots]

        for _round_idx in range(max_rounds):
            targets = [
                (shots_by_id[sid], findings_by_shot[sid])
                for sid in ranked_ids
                if sid in findings_by_shot and findings_by_shot[sid]
            ]
            if not targets:
                break

            target_findings_by_id = {shot.id: fs for shot, fs in targets}
            snapshots = {shot.id: _snapshot_shot(shot) for shot, _ in targets}
            labels_by_id = prompt_labels or {}
            pre_counts = {
                shot.id: max(
                    _shot_error_count(
                        manifest,
                        shot,
                        mirror_allowed=mirror_allowed,
                        char_names=char_names,
                        labels=labels_by_id.get(shot.id),
                        max_still_words=max_still_words,
                        max_motion_words=max_motion_words,
                        max_prompt_chars=max_prompt_chars,
                    )
                    + sum(1 for f in fs if f.rule_id == "prop_state_regression"),
                    len(fs),
                )
                for shot, fs in targets
            }

            llm_rounds_used += 1
            rewritten_ids = rewrite_flagged_shots(
                targets,
                llm,
                max_batch_size=max(len(targets), max_shots),
                cache_system=True,
            )
            if not rewritten_ids:
                break

            next_findings: dict[str, list[GlitchFinding]] = {}
            for sid in rewritten_ids:
                shot = shots_by_id[sid]
                snap = snapshots[sid]
                if _tier0_fields_mutated(snap, shot):
                    log.warning(
                        "%s: Pass B attempted to mutate Tier 0 field; rolling back atomically.",
                        sid,
                    )
                    _restore_shot(shot, snap)
                    if sid not in pass_b_rolled_back:
                        pass_b_rolled_back.append(sid)
                    continue

                # Re-apply stationary lip-sync constraint if Pass B reintroduced travel.
                if (
                    shot.type is ShotType.LIPSYNC
                    and config is not None
                    and not _planner._shot_profile_supports_camera_motion(shot, config, manifest)
                ):
                    _apply_stationary_lipsync_constraint(shot, prompt_event_sink=prompt_event_sink)

                post_err = _shot_error_count(
                    manifest,
                    shot,
                    mirror_allowed=mirror_allowed,
                    char_names=char_names,
                    labels=None,
                    max_still_words=max_still_words,
                    max_motion_words=max_motion_words,
                    max_prompt_chars=max_prompt_chars,
                )
                if post_err >= pre_counts[sid]:
                    log.info(
                        "%s: Pass B did not strictly lower error count (%d -> %d); "
                        "rolling back atomically.",
                        sid,
                        pre_counts[sid],
                        post_err,
                    )
                    _restore_shot(shot, snap)
                    if sid not in pass_b_rolled_back:
                        pass_b_rolled_back.append(sid)
                    continue

                if any(
                    f.rule_id == "prop_state_regression" for f in target_findings_by_id.get(sid, ())
                ):
                    clear_held_prop_regressions(shot)
                if sid not in pass_b_repaired:
                    pass_b_repaired.append(sid)
                if post_err > 0:
                    rem = lint_shot_glitches(
                        shot, mirror_motif_allowed=mirror_allowed, character_names=char_names
                    )
                    if rem:
                        next_findings[sid] = rem

            findings_by_shot = next_findings
            if not findings_by_shot:
                break

    if audit_report is not None and pass_b_repaired:
        persist_audit_findings(
            manifest.shots,
            audit_report.conflicts,
            audit_report.advisory_warnings,
            rewritten_ids=pass_b_repaired,
            audited_shot_ids=audit_report.audited_shot_ids,
        )

    # 4. Final lint + telemetry emission (only re-lint if Pass B accepted any changes).
    if pass_b_repaired:
        final_lint = lint_manifest_prompts(
            manifest,
            analysis=analysis,
            include_bible=include_bible,
            include_asset_prompts=include_asset_prompts,
            max_still_words=max_still_words,
            max_motion_words=max_motion_words,
            max_prompt_chars=max_prompt_chars,
        )
        rewritten_set = set(pass_b_repaired)
        cur_labels = (
            {sid: lab for sid, lab in prompt_labels.items() if sid not in rewritten_set}
            if prompt_labels
            else None
        )
        remaining_glitches = lint_manifest_glitches(manifest, prompt_labels=cur_labels)
    else:
        final_lint = post_a_lint
        remaining_glitches = post_a_glitches

    # Emit structured plan_lint telemetry events (fail-open).
    post_a_issue_keys = {_issue_key(i) for i in post_a_lint.issues}
    final_issue_keys = {_issue_key(i) for i in final_lint.issues}
    events: list[PromptQualityEvent] = []

    for issue in initial_lint.issues:
        key = _issue_key(issue)
        if key not in post_a_issue_keys:
            action = "auto_repaired"
        elif key not in final_issue_keys:
            action = "llm_repaired"
        else:
            action = "unresolved"
        shot_obj = shots_by_id.get(issue.shot_id)
        ev = PromptQualityEvent(
            stage="plan_lint",
            modality=_modality_for_event(issue.modality),
            shot_id=sanitize_enum_token(issue.shot_id) or "manifest",
            shot_type=shot_obj.type.value if shot_obj is not None else "",
            rule_or_check=sanitize_rule_slug(issue.rule),
            severity=issue.severity,
            action_taken=action,
        )
        events.append(ev)
        emit_prompt_event(prompt_event_sink, ev)

    post_a_glitch_keys = {(g.shot_id, g.field, g.rule_id) for g in post_a_glitches}
    final_glitch_keys = {(g.shot_id, g.field, g.rule_id) for g in remaining_glitches}
    for gf in initial_glitches:
        gkey = (gf.shot_id, gf.field, gf.rule_id)
        if gkey not in post_a_glitch_keys:
            action = "auto_repaired"
        elif gkey not in final_glitch_keys:
            action = "llm_repaired"
        else:
            action = "unresolved"
        shot_obj = shots_by_id.get(gf.shot_id)
        ev = PromptQualityEvent(
            stage="plan_lint",
            modality="still" if gf.field == "still_prompt" else "motion",
            shot_id=sanitize_enum_token(gf.shot_id) or "manifest",
            shot_type=shot_obj.type.value if shot_obj is not None else "",
            rule_or_check=sanitize_rule_slug(gf.rule_id),
            severity="error",
            action_taken=action,
        )
        events.append(ev)
        emit_prompt_event(prompt_event_sink, ev)

    for cov in coverage_findings:
        first_shot = cov.shot_ids[0] if cov.shot_ids else "manifest"
        ev = PromptQualityEvent(
            stage="plan_lint",
            modality="still",
            shot_id=sanitize_enum_token(first_shot) or "manifest",
            rule_or_check="reference_coverage_gap",
            severity="warning",
            action_taken="reported",
            metadata={"entity_kind": sanitize_enum_token(cov.entity_kind) or "unknown"},
        )
        events.append(ev)
        emit_prompt_event(prompt_event_sink, ev)

    return PromptRepairReport(
        initial_lint=initial_lint,
        final_lint=final_lint,
        pass_a_repaired_shot_ids=pass_a_ids,
        pass_b_repaired_shot_ids=pass_b_repaired,
        pass_b_rolled_back_shot_ids=pass_b_rolled_back,
        llm_rounds_used=llm_rounds_used,
        glitch_findings=initial_glitches,
        remaining_glitch_findings=remaining_glitches,
        audit_conflicts=audit_conflicts,
        coverage_findings=coverage_findings,
        events=events,
    )
