# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Track characteristic analysis and automatic pipeline parameter tuning.

Inspects ``lyrics.txt`` and ``style.md`` ahead of transcription (so Whisper model and
language flags match non-English or code-switching songs), then refines pacing, cut mode,
and lip-sync budgets using measured audio dynamics, vocal turns, and syllable rates.
"""

from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import ValidationError

from mvdirector.audio import lyrics as lyrics_mod
from mvdirector.config import (
    CONFIG_FILENAME,
    PrepareConfig,
    ProjectConfig,
    mask_unset_allowed_env_refs,
    safe_load_yaml,
)
from mvdirector.dotenv import merged_project_environ
from mvdirector.errors import ConfigError
from mvdirector.models import (
    BOTH_VOICES,
    Analysis,
    TrackProfile,
    VideoStyle,
    VocalMode,
    merge_time_spans,
)
from mvdirector.project import Project
from mvdirector.store import atomic_write

log = logging.getLogger(__name__)

_STARTER_TITLES = frozenset({"", "my song", "untitled"})
_FAST_SYLLABLE_RATE = 4.2
_RAP_BURST_SYLLABLE_RATE = 4.5
_RAP_BURST_MIN_SECONDS = 4.0
_RAP_BURST_MIN_SHARE = 0.20
_RAP_BURST_LONG_SECONDS = 12.0
_DROP_CONTRAST_MIN = 0.35
_DROP_PEAK_INTENSITY = 0.80
_DROP_MAX_VOCAL_SHARE = 0.15
_EXTREME_VOCAL_MIN_SHARE = 0.35
_EXTREME_VOCAL_MIN_SECONDS = 1.5

_NEGATIVE_CLAUSE_RE = re.compile(
    # "no vocals" stays (it marks an instrumental); "no vocal chops" is a real exclusion.
    r"(?:^|(?<=[,;\n]))\s*(?:[-‑–—]\s*[A-Za-z0-9]|(?:avoid|without)\s+"
    r"|no\s+(?!vocals?\b(?!\s+chops?\b)))[^,;\n]*",
    re.IGNORECASE,
)

# Structural clause/token framing for nationality words that also name instruments
# (e.g., "French horn", "English horn", "French and English horns", "Solo horn (French)")
# without maintaining an instrument exclusion dictionary.
_CLAUSE_SPLIT_RE = re.compile(r"[,;\n|]+")
_CONTEXT_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:[-'][A-Za-zÀ-ÖØ-öø-ÿ]+)*|[&/()[\].,:–—-]")
_COORD_JOINERS = frozenset({"and", "or", "&", "/", "-"})
_CLAUSE_BREAK_TOKENS = frozenset({",", ".", ":", "(", ")", "[", "]", "–", "—"})
_PREP_STOP_WORDS = frozenset(
    {
        "in",
        "on",
        "at",
        "with",
        "over",
        "under",
        "behind",
        "above",
        "into",
        "from",
        "for",
        "to",
        "of",
        "by",
        "through",
        "during",
        "throughout",
        "then",
        "only",
        "after",
        "before",
        "against",
        "near",
        "beside",
    }
)
_LANG_COORDINATABLE_WORDS = frozenset(
    {
        "english",
        "french",
        "français",
        "francais",
        "spanish",
        "español",
        "espanol",
        "spanglish",
        "korean",
        "hangul",
        "mandarin",
        "cantonese",
        "chinese",
        "japanese",
        "vietnamese",
        "indonesian",
        "malay",
        "portuguese",
        "italian",
        "italiano",
        "german",
        "deutsch",
        "tagalog",
        "filipino",
        "russian",
        "arabic",
        "hindi",
        "thai",
        "greek",
        "hebrew",
        "bengali",
        "punjabi",
        "gujarati",
        "tamil",
        "telugu",
        "kannada",
        "malayalam",
        "georgian",
        "armenian",
        "amharic",
        "khmer",
        "burmese",
        "myanmar",
        "lao",
    }
)
_LANG_VOCAL_HEADS = frozenset(
    {
        "language",
        "languages",
        "speaking",
        "lyric",
        "lyrics",
        "vocal",
        "vocals",
        "vocalist",
        "vocalists",
        "singer",
        "singers",
        "singing",
        "voice",
        "voices",
        "rap",
        "rapper",
        "rappers",
        "rapping",
        "chanson",
        "verse",
        "verses",
        "chorus",
        "choruses",
        "bridge",
        "bridges",
        "hook",
        "hooks",
        "line",
        "lines",
        "duet",
        "duets",
        "choir",
        "choirs",
        "chant",
        "chants",
        "song",
        "songs",
        "track",
        "tracks",
    }
)
_LANG_PAREN_PREFIX_OK = _LANG_VOCAL_HEADS | frozenset(
    {"bilingual", "multilingual", "trilingual", "polyglot", "intro", "outro"}
)
_LANG_IMMEDIATE_GENRE_HEADS = frozenset(
    {
        "pop",
        "k-pop",
        "kpop",
        "j-pop",
        "jpop",
        "c-pop",
        "cpop",
        "hip-hop",
        "hiphop",
        "rock",
        "indie",
        "folk",
        "ballad",
        "ballads",
        "reggaeton",
        "soul",
        "rnb",
        "blues",
        "country",
        "punk",
        "metal",
        "drill",
        "trap",
        "disco",
        "funk",
    }
)
_FRENCH_ENDONYM_RE = re.compile(r"\b(?:français|francais)\b", re.IGNORECASE)


def _tokenize_for_context(
    text: str,
    *,
    split_words: frozenset[str],
    preserve_compounds: frozenset[str] = frozenset(),
) -> list[str]:
    """Tokenize ``text`` linearly, splitting hyphenated compounds on ``split_words``."""
    out: list[str] = []
    for raw in _CONTEXT_TOKEN_RE.findall(text):
        low = raw.lower()
        if "-" in low and low != "-" and low not in preserve_compounds:
            parts = low.split("-")
            if any(p in split_words for p in parts):
                for idx, part in enumerate(parts):
                    if idx > 0:
                        out.append("-")
                    if part:
                        out.append(part)
                continue
        out.append(low)
    return out


def _local_paren_prefix(
    tokens: list[str], paren_idx: int, *, max_words: int = 2
) -> tuple[list[str], bool]:
    """Return ``(prefix_tokens, is_standalone_open)`` immediately before ``tokens[paren_idx]``.

    Strictly $O(1)$ bounded lookback (at most ``max_words`` tokens, stopping at clause breaks,
    prepositions, or joiners) so parenthesized instrument qualifiers like
    ``"Mandopop track featuring muted horn (English)"`` or repeated ``"(french) "`` payloads
    stay linear-time and never bleed earlier clause words into the paren head.
    """
    if paren_idx <= 0 or tokens[paren_idx - 1] in {":", ",", "–", "—"}:
        return [], True
    prefix: list[str] = []
    idx = paren_idx - 1
    while (
        idx >= 0
        and len(prefix) < max_words
        and tokens[idx] not in _CLAUSE_BREAK_TOKENS
        and tokens[idx] not in _PREP_STOP_WORDS
        and tokens[idx] not in _COORD_JOINERS
    ):
        prefix.append(tokens[idx])
        idx -= 1
    return prefix, False


def _has_contextual_language_cue(text: str, target_word: str) -> bool:
    """True when ``target_word`` (e.g. ``'english'``/``'french'``) denotes a language in ``text``.

    Uses linear-time clause & coordinated-chain tail inspection so instrument noun phrases
    (``'French horn'``, ``'French and English horns'``, ``'Solo horn (French)'``) never match
    without maintaining any instrument blacklist.
    """
    if target_word not in text.lower():
        return False
    for clause in _CLAUSE_SPLIT_RE.split(text):
        if target_word not in clause.lower():
            continue
        tokens = _tokenize_for_context(clause, split_words=_LANG_COORDINATABLE_WORDS)
        i = 0
        n = len(tokens)
        while i < n:
            if tokens[i] not in _LANG_COORDINATABLE_WORDS:
                i += 1
                continue
            chain_start = i
            chain_end = i
            while (
                chain_end + 2 < n
                and tokens[chain_end + 1] in _COORD_JOINERS
                and tokens[chain_end + 2] in _LANG_COORDINATABLE_WORDS
            ):
                chain_end += 2
            i = chain_end + 1
            if target_word not in tokens[chain_start : chain_end + 1]:
                continue

            # Guard parenthesized qualifiers ("Solo horn (French)") via O(1) local head check.
            if chain_start > 0 and tokens[chain_start - 1] == "(":
                prefix, is_standalone_paren = _local_paren_prefix(tokens, chain_start - 1)
                if not is_standalone_paren and not any(
                    tok in _LANG_PAREN_PREFIX_OK for tok in prefix
                ):
                    continue

            next_idx = chain_end + 1
            if (
                next_idx >= n
                or tokens[next_idx] in _CLAUSE_BREAK_TOKENS
                or tokens[next_idx] in _PREP_STOP_WORDS
                or tokens[next_idx] in {"and", "or", "&"}
            ):
                return True

            p = next_idx + 1 if tokens[next_idx] == "-" else next_idx
            tail: list[str] = []
            while (
                p < n
                and len(tail) < 3
                and tokens[p] not in _CLAUSE_BREAK_TOKENS
                and tokens[p] not in _PREP_STOP_WORDS
                and tokens[p] not in _COORD_JOINERS
            ):
                tail.append(tokens[p])
                p += 1
            if tail and (
                tail[0] in _LANG_IMMEDIATE_GENRE_HEADS or any(w in _LANG_VOCAL_HEADS for w in tail)
            ):
                return True
    return False


# Explicit language mentions in positive style prompts or section headers -> ISO-639-1 codes.
# ("en" and "fr" nationality words are evaluated via ``_has_contextual_language_cue`` below.)
_STYLE_LANG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("fr", _FRENCH_ENDONYM_RE),
    ("es", re.compile(r"\b(?:spanish|español|espanol|spanglish)\b", re.IGNORECASE)),
    ("ko", re.compile(r"\b(?:korean|hangul)\b", re.IGNORECASE)),
    (
        "zh",
        re.compile(
            r"\b(?:mandarin|cantonese|chinese|mandopop|cantopop|c-pop|cpop)\b", re.IGNORECASE
        ),
    ),
    ("ja", re.compile(r"\b(?:japanese|j-pop|jpop)\b", re.IGNORECASE)),
    ("vi", re.compile(r"\bvietnamese\b", re.IGNORECASE)),
    ("id", re.compile(r"\b(?:indonesian|bahasa indonesia)\b", re.IGNORECASE)),
    ("ms", re.compile(r"\b(?:malay|bahasa melayu)\b", re.IGNORECASE)),
    ("pt", re.compile(r"\b(?:portuguese)\b", re.IGNORECASE)),
    ("it", re.compile(r"\b(?:italian|italiano)\b", re.IGNORECASE)),
    ("de", re.compile(r"\b(?:german|deutsch)\b", re.IGNORECASE)),
    ("tl", re.compile(r"\b(?:tagalog|filipino)\b", re.IGNORECASE)),
    ("ru", re.compile(r"\b(?:russian)\b", re.IGNORECASE)),
    ("ar", re.compile(r"\b(?:arabic)\b", re.IGNORECASE)),
    ("hi", re.compile(r"\b(?:hindi)\b", re.IGNORECASE)),
    ("th", re.compile(r"\b(?:thai)\b", re.IGNORECASE)),
    ("el", re.compile(r"\b(?:greek|ελληνικά)\b", re.IGNORECASE)),
    ("he", re.compile(r"\bhebrew\b", re.IGNORECASE)),
    ("bn", re.compile(r"\bbengali\b", re.IGNORECASE)),
    ("pa", re.compile(r"\b(?:punjabi|gurmukhi)\b", re.IGNORECASE)),
    ("gu", re.compile(r"\bgujarati\b", re.IGNORECASE)),
    ("ta", re.compile(r"\btamil\b", re.IGNORECASE)),
    ("te", re.compile(r"\btelugu\b", re.IGNORECASE)),
    ("kn", re.compile(r"\bkannada\b", re.IGNORECASE)),
    ("ml", re.compile(r"\bmalayalam\b", re.IGNORECASE)),
    ("ka", re.compile(r"\bgeorgian\b", re.IGNORECASE)),
    ("hy", re.compile(r"\barmenian\b", re.IGNORECASE)),
    ("am", re.compile(r"\bamharic\b", re.IGNORECASE)),
    ("km", re.compile(r"\bkhmer\b", re.IGNORECASE)),
    ("my", re.compile(r"\b(?:burmese|myanmar)\b", re.IGNORECASE)),
    ("lo", re.compile(r"\blao\b", re.IGNORECASE)),
)
_EXPLICIT_MULTILINGUAL_RE = re.compile(
    r"\b(?:bilingual|multilingual|multi[- ]lingual|trilingual|polyglot|code[- ]switching|"
    r"mixed[- ]languages?|spanglish)\b",
    re.IGNORECASE,
)

# High-precision function words for Latin-script sung lyrics (evaluated only on sung lines).
_LATIN_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        {
            "the",
            "and",
            "you",
            "your",
            "with",
            "that",
            "this",
            "from",
            "have",
            "don't",
            "can't",
            "won't",
            "i'm",
            "we're",
            "through",
            "into",
            "beneath",
            "every",
            "never",
            "still",
        }
    ),
    "es": frozenset(
        {
            "los",
            "las",
            "una",
            "por",
            "para",
            "con",
            "sin",
            "como",
            "pero",
            "más",
            "todo",
            "nada",
            "noche",
            "fuego",
            "corazón",
            "siempre",
            "contigo",
            "cuando",
            "donde",
            "porque",
            "estoy",
            "tengo",
            "tú",
            "dime",
            "dilo",
            "puedo",
            "quiero",
            "eres",
            "estás",
            "aquí",
            "ahora",
            "canción",
            "bailar",
            "otra",
        }
    ),
    "fr": frozenset(
        {
            "je",
            "nous",
            "vous",
            "dans",
            "sur",
            "sous",
            "avec",
            "sans",
            "pour",
            "mais",
            "plus",
            "comme",
            "encore",
            "nuit",
            "lumière",
            "cœur",
            "toujours",
            "jamais",
            "suis",
            "cette",
        }
    ),
    "pt": frozenset(
        {
            "não",
            "você",
            "minha",
            "teu",
            "tua",
            "pelo",
            "pela",
            "tudo",
            "sempre",
            "coração",
            "noite",
            "fogo",
            "quando",
            "estou",
        }
    ),
    "de": frozenset(
        {
            "ich",
            "wir",
            "nicht",
            "und",
            "mit",
            "auf",
            "für",
            "aber",
            "noch",
            "nacht",
            "herz",
            "immer",
            "durch",
            "mein",
            "dein",
        }
    ),
    "it": frozenset(
        {
            "non",
            "che",
            "sono",
            "nel",
            "nella",
            "senza",
            "più",
            "notte",
            "cuore",
            "sempre",
            "fuoco",
            "mio",
            "tua",
        }
    ),
    "id": frozenset(
        {
            "aku",
            "kamu",
            "kau",
            "yang",
            "dan",
            "dari",
            "tidak",
            "tak",
            "jangan",
            "cinta",
            "hati",
            "malam",
            "selalu",
            "dalam",
            "dengan",
        }
    ),
    "nl": frozenset(
        {
            "het",
            "een",
            "niet",
            "maar",
            "voor",
            "met",
            "van",
            "dat",
            "jij",
            "jouw",
            "mijn",
            "zijn",
            "wij",
            "zonder",
            "altijd",
            "nacht",
        }
    ),
    "pl": frozenset(
        {
            "nie",
            "się",
            "jest",
            "ale",
            "dla",
            "przez",
            "mnie",
            "ciebie",
            "zawsze",
            "nigdy",
            "serce",
            "tylko",
            "gdzie",
            "kiedy",
            "wszystko",
        }
    ),
    "tr": frozenset(
        {
            "bir",
            "ve",
            "bu",
            "için",
            "ama",
            "gibi",
            "değil",
            "benim",
            "senin",
            "seni",
            "beni",
            "kalbim",
            "gece",
            "her",
            "hiç",
        }
    ),
    "tl": frozenset(
        {
            "ang",
            "mga",
            "ako",
            "ikaw",
            "hindi",
            "wala",
            "pero",
            "dahil",
            "kung",
            "lang",
            "naman",
            "puso",
            "gabi",
            "mahal",
            "palagi",
        }
    ),
    "ro": frozenset(
        {
            "și",
            "pentru",
            "dar",
            "care",
            "dacă",
            "când",
            "unde",
            "totul",
            "nimic",
            "noapte",
            "inimă",
            "mereu",
            "fără",
            "tine",
        }
    ),
    "sw": frozenset(
        {
            "mimi",
            "wewe",
            "yeye",
            "sisi",
            "lakini",
            "kwa",
            "kama",
            "ndani",
            "moyo",
            "usiku",
            "upendo",
            "sana",
            "bila",
            "tena",
        }
    ),
}

_INSTRUMENTAL_STYLE_RE = re.compile(
    r"\b(?:instrumental only|no vocals|purely instrumental)\b", re.IGNORECASE
)
_GROUP_CUE_RE = re.compile(
    r"\b(?:choir|choral|(?:vocal|singing|a\s+cappella)\s+(?:ensemble|trio|quartet)|"
    r"girl group|boy group|vocal group|k-?pop group|"
    r"group vocals?|gang vocals?|crowd chants?|multiple vocalists|"
    r"full female group|full male group)\b",
    re.IGNORECASE,
)
# Structural vocal-group section-tag parsing (linear-time, language-agnostic, zero instrument
# blacklists): handles trailing delivery notes ("[Chorus: Ensemble, explosive finish]") and
# compound/non-English headers ("[Final Chorus: Ensemble]", "[Estribillo: Ensemble]") while
# rejecting instrumental/interlude slots ("[Interlude: Quartet]", "[Cello Quartet]").
_GROUP_ROLE_WORDS = frozenset({"ensemble", "trio", "quartet", "group"})
_GROUP_ROLE_MODIFIERS = frozenset({"full", "all", "vocal", "singing", "a", "cappella"})
_INSTRUMENTAL_SECTION_HEADS = frozenset({"instrumental", "interlude", "solo", "break"})
_CHOIR_WORD_RE = re.compile(r"\b(?:choir|choral)\b", re.IGNORECASE)
_VOCAL_GROUP_PHRASE_RE = re.compile(
    r"\b(?:vocal|singing|a[ \t]+cappella)[ \t]+(?:ensemble|trio|quartet|group)\b",
    re.IGNORECASE,
)
_SECTION_ROLE_DELIM_RE = re.compile(r":| [-–—] ")


def _is_vocal_group_section_tag(tag: str) -> bool:
    """True when a lyrics ``[Section]`` tag indicates a vocal group/choir/ensemble."""
    cleaned = " ".join(tag.split())
    if not cleaned:
        return False
    lead_tokens = re.findall(r"[a-z]+", cleaned.lower())
    if not lead_tokens or lead_tokens[0] == "instrumental":
        return False
    if _CHOIR_WORD_RE.search(cleaned) or _VOCAL_GROUP_PHRASE_RE.search(cleaned):
        return True
    parts = _SECTION_ROLE_DELIM_RE.split(cleaned, maxsplit=1)
    if len(parts) == 2:
        left, right = parts
        if set(re.findall(r"[a-z]+", left.lower())) & _INSTRUMENTAL_SECTION_HEADS:
            return False
        slot = re.split(r"[,;(]", right, maxsplit=1)[0].strip()
    else:
        slot = re.split(r"[,;(]", cleaned, maxsplit=1)[0].strip()
    words = re.findall(r"[a-z]+", slot.lower())
    return (
        bool(words)
        and words[-1] in _GROUP_ROLE_WORDS
        and all(w in _GROUP_ROLE_MODIFIERS for w in words[:-1])
    )


_DUET_CUE_RE = re.compile(
    r"\b(?:duet|male\s*(?:and|&|/)\s*female|female\s*(?:and|&|/)\s*male|"
    r"two\s+(?:(?:male|female)\s+)?(?:vocalists|singers))\b",
    re.IGNORECASE,
)
_RAP_CUE_RE = re.compile(
    r"\b(?:rap|rapping|hip[- ]hop|trap|fast flow|double[- ]time|spoken word|"
    r"sprechgesang|staccato rap|chopper)\b",
    re.IGNORECASE,
)
_DROP_CUE_RE = re.compile(
    r"\b(?:vocal chops?|bass drop|beat drop|edm|trance|techno|house|dubstep|"
    r"drum and bass|dnb|hardstyle|big room|rave)\b",
    re.IGNORECASE,
)
_DROP_SECTION_RE = re.compile(r"\b(?:drop|bass drop|beat drop|vocal chops?)\b", re.IGNORECASE)
# Zero-dictionary clause-scoped vocal delivery fallback (used only when vocal stem DSP is
# unavailable, plus unambiguous vocal-FX cues like vocoder that periodic HNR cannot see).
_STYLE_CLAUSE_SPLIT_RE = re.compile(
    r"[,;\n|&+]+|(?<!\d)\.(?:\s+|$)|\u2014|\s+[\u2013-]\s+|"
    r"\s+(?:(?:with|over|under|underneath|behind|beneath|against|plus|while)\b|"
    r"(?:feat|ft)(?:\.|\b))\s+",
    re.IGNORECASE,
)
_COORDINATOR_SPLIT_RE = re.compile(r"\s+(?:and|/)\s+", re.IGNORECASE)
_TRAILING_DELIVERY_MODIFIER_RE = re.compile(
    r"\b(?:scream(?:ed|ing|s)?|growl(?:ed|ing|s)?|harsh|distorted|shriek(?:ed|ing|s)?|"
    r"whisper(?:ed|ing|y|s)?|robotic)\s*$",
    re.IGNORECASE,
)
_SECTION_SUBTAG_SPLIT_RE = re.compile(r"[:,|\u2013\u2014]+|\s+-\s+")
_VOCAL_HEAD_RE = re.compile(
    r"\b(?:vocal(?:s|ist|ists)?|sing(?:er|ers|ing|s)?|sung)\b|(?<!-)\bvoices?\b",
    re.IGNORECASE,
)
_UNAMBIGUOUS_HARSH_VOCAL_RE = re.compile(
    r"\b(?:metalcore|deathcore|death\s+metal|black\s+metal|screamo|"
    r"death\s+growl(?:s|ing|ed)?|fry\s+scream(?:s|ing|ed)?|"
    r"false[- ]cord\s+scream(?:s|ing|ed)?|guttural)\b",
    re.IGNORECASE,
)
_HARSH_MODIFIER_RE = re.compile(
    r"\b(?:scream(?:ed|ing|s)?|growl(?:ed|ing|s)?|harsh|distorted|shriek(?:ed|ing|s)?)\b",
    re.IGNORECASE,
)
_WHISPER_MODIFIER_RE = re.compile(r"\bwhisper(?:ed|ing|y|s)?\b", re.IGNORECASE)
_UNAMBIGUOUS_FX_VOCAL_RE = re.compile(r"\bvocoder\b", re.IGNORECASE)
_FX_MODIFIER_RE = re.compile(r"\brobotic\b", re.IGNORECASE)
_SECTION_HEAD_WORDS = r"(?:intro|verse|pre[- ]?chorus|chorus|bridge|outro|hook|breakdown)"
_SECTION_BOUNDARY_SUFFIX = r"(?:\s*$|\s+(?:with|into|over|under|before|after|then)\b)"
_HARSH_SECTION_PHRASE_RE = re.compile(
    rf"\b(?:scream(?:ed|ing)|growl(?:ed|ing)|harsh|distorted|shriek(?:ed|ing))\s+"
    rf"{_SECTION_HEAD_WORDS}{_SECTION_BOUNDARY_SUFFIX}",
    re.IGNORECASE,
)
_WHISPER_SECTION_PHRASE_RE = re.compile(
    rf"\bwhisper(?:ed|ing|y)\s+{_SECTION_HEAD_WORDS}{_SECTION_BOUNDARY_SUFFIX}",
    re.IGNORECASE,
)
_STANDALONE_HARSH_SUBTAG_RE = re.compile(
    r"^(?:(?:almost|half|softly|barely|partly|raw|heavily|lightly)\s+)*"
    r"(?:scream(?:ed|ing)|growl(?:ed|ing)|harsh|distorted|shriek(?:ed|ing))$",
    re.IGNORECASE,
)
_STANDALONE_WHISPER_SUBTAG_RE = re.compile(
    r"^(?:(?:almost|half|softly|barely|partly|lightly|faintly)\s+)*whisper(?:ed|ing|y)$",
    re.IGNORECASE,
)
_INSTRUMENTAL_TAG_PREFIX_RE = re.compile(r"^\s*instrumental\b", re.IGNORECASE)
_SOLO_TAG_WORD_RE = re.compile(r"\bsolo\b", re.IGNORECASE)
_WALTZ_OR_34_RE = re.compile(r"(?:\b3/4\b|\bwaltz\b)", re.IGNORECASE)
_METER_68_RE = re.compile(r"\b6/8\b")
_METER_54_RE = re.compile(r"\b5/4\b")
_METER_78_RE = re.compile(r"\b7/8\b")
_FREE_TIME_RE = re.compile(r"\b(?:odd meter|rubato|free time|beatless)\b", re.IGNORECASE)

_VOWEL_GROUP_RE = re.compile(r"[aeiouyøœæіїєаеиоуыэюяαεηιουω]+", re.IGNORECASE)
_INDIC_VIRAMAS = frozenset("\u094d\u09cd\u0a4d\u0acd\u0b4d\u0bcd\u0c4d\u0ccd\u0d4d")
_LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ\u0100-\u024F']+")

# Former built-in defaults still written verbatim in projects created from older templates.
# Auto-tune treats them like the current default so those projects keep their upgrades.
_LEGACY_DEFAULTS: dict[str, tuple[str | float, ...]] = {
    "prepare.whisper_model": ("small",),
    "planning.max_lipsync_share": (0.45,),
}


def is_legacy_default(key: str, value: Any) -> bool:
    """Return True when ``value`` matches a former built-in template default for ``key``."""
    legacy_vals = _LEGACY_DEFAULTS.get(key, ())
    if not legacy_vals or isinstance(value, bool):
        return False
    if isinstance(value, str):
        low = value.lower()
        return any(isinstance(v, str) and low == v for v in legacy_vals)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        fval = float(value)
        return any(
            not isinstance(v, bool)
            and isinstance(v, (int, float))
            and math.isclose(fval, float(v), rel_tol=0.0, abs_tol=1e-9)
            for v in legacy_vals
        )
    return False


# Lower-case letters that set a Cyrillic language apart from Russian, checked most specific
# first because several are shared (see _cyrillic_language). Locking Whisper to 'ru' for these
# lyrics forces Russian transcription, which is worse than letting Whisper auto-detect.
_CYRILLIC_LANG_MARKERS: tuple[tuple[str, frozenset[str]], ...] = (
    ("tg", frozenset("ӣӯҷ")),  # Tajik
    ("uz", frozenset("ҳ")),  # Uzbek (Tajik also writes 'ҳ', matched above)
    ("ba", frozenset("ҙҫҡ")),  # Bashkir
    ("tt", frozenset("җ")),  # Tatar
    ("kk", frozenset("әғқұһң")),  # Kazakh (Tatar/Bashkir share some, matched above)
    ("mn", frozenset("өү")),  # Mongolian ('ө/ү' with any Kazakh letter matched as Kazakh)
    ("sr", frozenset("ђћ")),  # Serbian
    ("mk", frozenset("ѓќѕ")),  # Macedonian
    ("sr", frozenset("јљњџ")),  # Serbian or Macedonian; Macedonian-only letters matched above
    ("uk", frozenset("іїєґ")),  # Ukrainian ('і' is also Kazakh/Belarusian, matched before)
)

_SCRIPT_LANG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ru", re.compile(r"[\u0400-\u04FF]")),
    ("el", re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")),
    ("hy", re.compile(r"[\u0530-\u058F]")),
    ("he", re.compile(r"[\u0590-\u05FF]")),
    ("ar", re.compile(r"[\u0600-\u06FF]")),
    ("hi", re.compile(r"[\u0900-\u097F]")),
    ("bn", re.compile(r"[\u0980-\u09FF]")),
    ("pa", re.compile(r"[\u0A00-\u0A7F]")),
    ("gu", re.compile(r"[\u0A80-\u0AFF]")),
    ("ta", re.compile(r"[\u0B80-\u0BFF]")),
    ("te", re.compile(r"[\u0C00-\u0C7F]")),
    ("kn", re.compile(r"[\u0C80-\u0CFF]")),
    ("ml", re.compile(r"[\u0D00-\u0D7F]")),
    ("th", re.compile(r"[\u0E00-\u0E7F]")),
    ("lo", re.compile(r"[\u0E80-\u0EFF]")),
    ("my", re.compile(r"[\u1000-\u109F]")),
    ("ka", re.compile(r"[\u10A0-\u10FF]")),
    ("am", re.compile(r"[\u1200-\u137F]")),
    ("km", re.compile(r"[\u1780-\u17FF]")),
    # Vietnamese horn vowels (Ơ/ơ, Ư/ư) and Latin Extended Additional tone letters, minus the
    # dot-below Ẹẹ Ịị Ọọ Ụụ that Yoruba and Igbo lyrics also use.
    (
        "vi",
        re.compile(
            r"[\u01A0\u01A1\u01AF\u01B0\u1EA0-\u1EB7\u1EBA-\u1EC9\u1ECE-\u1EE3\u1EE6-\u1EF9]"
        ),
    ),
)


@dataclass(frozen=True)
class Adjustment:
    """A single recommended or applied ``project.yaml`` parameter change."""

    key: str
    current: Any
    recommended: Any
    reason: str
    applied: bool = True


_ALLOWED_STARTER_TEMPLATES = frozenset({"lyrics.txt", "style.md"})


@lru_cache(maxsize=8)
def _starter_template_text(template_name: str) -> str | None:
    """Return normalized text of ``templates/inputs/<template_name>`` or ``None`` if unavailable."""
    if template_name not in _ALLOWED_STARTER_TEMPLATES:
        return None
    try:
        raw = (resources.files("mvdirector") / "templates" / "inputs" / template_name).read_text(
            encoding="utf-8"
        )
    except (OSError, UnicodeDecodeError, FileNotFoundError, ModuleNotFoundError):
        return None
    return raw.lstrip("\ufeff").replace("\r\n", "\n").strip()


def is_starter_input_text(text: str | None, template_name: str) -> bool:
    """True when ``text`` matches the unmodified ``templates/inputs/<template_name>`` template."""
    if not text:
        return False
    starter = _starter_template_text(template_name)
    if not starter:
        return False
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n").strip()
    return normalized == starter


def is_starter_input(path: Path, template_name: str) -> bool:
    """True when ``path`` is missing or unchanged from ``templates/inputs/<template_name>``."""
    if not path.is_file():
        return True
    try:
        current = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return False
    return is_starter_input_text(current, template_name)


def read_optional_project_inputs(project: Project) -> tuple[str, str]:
    """Return ``(lyrics_text, style_text)`` for non-starter project input files, or ``''``."""
    inputs = project.config.inputs
    texts: list[str] = []
    for rel, template_name in ((inputs.lyrics, "lyrics.txt"), (inputs.style, "style.md")):
        if not rel or not rel.strip():
            texts.append("")
            continue
        target = project.path(rel.strip())
        if not target.is_file() or is_starter_input(target, template_name):
            texts.append("")
            continue
        try:
            texts.append(target.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError):
            texts.append("")
    return texts[0], texts[1]


def strip_negative_style_tags(style_text: str) -> str:
    """Drop Suno negative exclusions (e.g. ``, -male vocals, ‑trap``) before positive matching."""
    return _NEGATIVE_CLAUSE_RE.sub("", style_text)


_HAN_RE = re.compile(r"[\u4E00-\u9FFF]")
_KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")


def _has_han_only_passage(norm: str) -> bool:
    """True when at least one line has >=4 Han characters with zero Japanese kana."""
    for line in norm.splitlines():
        if not _KANA_RE.search(line) and len(_HAN_RE.findall(line)) >= 4:
            return True
    return False


def _distinct_script_families(text: str) -> set[str]:
    """Return the set of distinct Unicode script families present across alphabetic characters."""
    families: set[str] = set()
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if not name:
            continue
        head = name.split(" ", 1)[0]
        if head in ("HIRAGANA", "KATAKANA"):
            families.add("KANA")
        else:
            families.add(head)
    return families


def _script_languages(text: str) -> list[str]:
    norm = unicodedata.normalize("NFC", text)
    found: list[str] = []
    has_kana = bool(_KANA_RE.search(norm))
    if re.search(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]", norm):
        found.append("ko")
    if has_kana:
        found.append("ja")
    if _HAN_RE.search(norm) and (not has_kana or _has_han_only_passage(norm)):
        found.append("zh")
    for code, pattern in _SCRIPT_LANG_PATTERNS:
        if pattern.search(norm):
            found.append(_cyrillic_language(norm) if code == "ru" else code)
    return found


def _cyrillic_language(text: str) -> str:
    """Pick the Cyrillic-script language from its unique letters (shared letters only → 'ru')."""
    letters = set(text.lower())
    # 'ў' is Belarusian, or Uzbek when it appears beside Uzbek 'қ/ғ' (Belarusian has neither).
    if "ў" in letters and not letters & {"ҳ", "ӯ", "ӣ", "ҷ"}:
        return "uz" if letters & {"қ", "ғ"} else "be"
    for code, markers in _CYRILLIC_LANG_MARKERS:
        if letters & markers:
            return code
    return "ru"


def detect_languages(
    lyrics_text: str = "",
    style_text: str = "",
    *,
    title_hint: str = "",
    transcript_language: str | None = None,
    transcript_multilingual: bool = False,
) -> tuple[list[str], bool]:
    """Return ``(iso_languages, is_multilingual)`` from lyrics, style cues, and transcript hints."""
    pos_style = strip_negative_style_tags(_musical_style_portion(style_text))
    section_headers = " | ".join(lyrics_mod.extract_section_tags(lyrics_text))
    sung_lines = [
        lyrics_mod.strip_romanization_guides(ln.text) for ln in lyrics_mod.parse_lyrics(lyrics_text)
    ]
    sung_text = "\n".join(sung_lines)

    langs: list[str] = []

    def add_lang(code: str) -> None:
        cleaned = code.strip().lower()
        if re.fullmatch(r"[a-z]{2,3}", cleaned) and cleaned not in langs:
            langs.append(cleaned)

    meta_text = f"{pos_style}\n{section_headers}"
    if re.search(r"\bspanglish\b", meta_text, re.IGNORECASE):
        add_lang("es")
        add_lang("en")
    if _has_contextual_language_cue(meta_text, "english"):
        add_lang("en")
    if _has_contextual_language_cue(meta_text, "french"):
        add_lang("fr")
    for code, pattern in _STYLE_LANG_PATTERNS:
        if pattern.search(meta_text):
            add_lang(code)

    for code in _script_languages(sung_text):
        add_lang(code)

    # Evaluate Latin-script function words strictly on sung lyrics (never on [Section] headers).
    latin_words = [w.strip("'").casefold() for w in _LATIN_WORD_RE.findall(sung_text)]
    latin_words = [w for w in latin_words if w]
    if latin_words:
        total_latin = len(latin_words)
        scored: list[tuple[int, str]] = []
        for code, vocab in _LATIN_STOPWORDS.items():
            hits = sum(1 for w in latin_words if w in vocab)
            distinct = len({w for w in latin_words if w in vocab})
            if (
                hits >= 4
                or distinct >= 3
                or (total_latin <= 12 and distinct >= 2 and hits / total_latin >= 0.25)
            ):
                scored.append((hits, code))
        for _, code in sorted(scored, reverse=True):
            add_lang(code)

    # Pre-transcription fallback: when no lyrics exist yet, check title/filename scripts.
    title_script_hint = False
    clean_title = title_hint.strip()
    if not sung_text.strip() and clean_title.casefold() not in _STARTER_TITLES:
        title_scripts = _script_languages(clean_title)
        if title_scripts:
            has_latin_title = bool(re.search(r"[A-Za-z]{2,}", clean_title))
            if has_latin_title:
                add_lang("en")
            for code in title_scripts:
                add_lang(code)
            title_script_hint = len(title_scripts) > 1 or has_latin_title

    if transcript_language:
        add_lang(transcript_language)

    if not langs:
        langs.append("en")

    script_families = _distinct_script_families(sung_text)
    # Japanese naturally combines KANA + CJK; count them as one script pair unless Han-only
    # Chinese passages are also present (which already adds both 'ja' and 'zh' to langs).
    effective_scripts = set(script_families)
    if "KANA" in effective_scripts and "CJK" in effective_scripts:
        effective_scripts.discard("CJK")

    multilingual = (
        len(langs) > 1
        or len(effective_scripts) > 1
        or bool(_EXPLICIT_MULTILINGUAL_RE.search(meta_text))
        or transcript_multilingual
        or title_script_hint
    )
    return langs, multilingual


def _line_syllables(text: str) -> int:
    """Approximate sung syllable count across syllabic, Brahmic/Indic, and alphabetic scripts."""
    syllabic = sum(1 for ch in text if lyrics_mod.is_syllabic_char(ch))
    non_syllabic = "".join(" " if lyrics_mod.is_syllabic_char(ch) else ch for ch in text)
    alpha_syllables = 0
    for token in lyrics_mod.tokenize(non_syllabic):
        if not any(ch.isalpha() for ch in token):
            continue
        indic_letters = sum(1 for ch in token if 0x0900 <= ord(ch) <= 0x0D7F and ch.isalpha())
        if indic_letters:
            viramas = sum(1 for ch in token if ch in _INDIC_VIRAMAS)
            alpha_syllables += max(1, indic_letters - viramas)
            continue
        abjad_letters = sum(
            1
            for ch in token
            if (0x0590 <= ord(ch) <= 0x05FF or 0x0600 <= ord(ch) <= 0x06FF) and ch.isalpha()
        )
        if abjad_letters:
            alpha_syllables += max(1, round(abjad_letters / 2.2))
            continue
        base = "".join(
            ch
            for ch in unicodedata.normalize("NFD", token)
            if not unicodedata.category(ch).startswith("M")
        )
        groups = _VOWEL_GROUP_RE.findall(base)
        count = len(groups)
        is_ascii_latin = token.isascii() and token.isalpha()
        if (
            is_ascii_latin
            and count > 1
            and token.endswith("e")
            and not token.endswith(("ee", "le", "ie"))
        ):
            count -= 1
        alpha_syllables += max(1, count)
    return syllabic + alpha_syllables


def shot_syllable_rate(lyrics: str, duration: float) -> float:
    """Approximate sung syllables per second for one shot's lyrics and duration."""
    if (
        not lyrics
        or not lyrics.strip()
        or isinstance(duration, bool)
        or not math.isfinite(duration)
        or duration <= 0.0
    ):
        return 0.0
    syl = _line_syllables(lyrics)
    if syl <= 0:
        return 0.0
    return round(syl / max(float(duration), 0.25), 2)


def measure_syllable_rate(analysis: Analysis | None) -> tuple[float | None, bool]:
    """Return ``(overall_syllables_per_sec, has_fast_rap_burst)`` from aligned lyric timings."""
    if analysis is None or not analysis.lyric_lines:
        return None, False

    total_syl = 0
    total_dur = 0.0
    fast_dur = 0.0
    for line in analysis.lyric_lines:
        if (
            line.timing_source not in ("aligned", "manual")
            or line.start is None
            or line.end is None
        ):
            continue
        dur = line.end - line.start
        if dur < 0.8:
            continue
        syl = _line_syllables(line.text)
        if syl <= 0:
            continue
        total_syl += syl
        total_dur += dur
        if syl / dur >= _RAP_BURST_SYLLABLE_RATE:
            fast_dur += dur

    if total_dur < 3.0 or total_syl == 0:
        return None, False
    overall = round(total_syl / total_dur, 2)
    has_sustained_burst = fast_dur >= _RAP_BURST_MIN_SECONDS and (
        fast_dur / total_dur >= _RAP_BURST_MIN_SHARE or fast_dur >= _RAP_BURST_LONG_SECONDS
    )
    return overall, (overall >= _FAST_SYLLABLE_RATE or has_sustained_burst)


def _measure_intensity_and_drops(analysis: Analysis | None) -> tuple[float | None, bool]:
    """Return ``(intensity_contrast, has_acoustic_instrumental_drops)``."""
    if analysis is None or len(analysis.bar_intensity) < 4:
        return None, False
    arr = np.asarray(analysis.bar_intensity, dtype=np.float64)
    contrast = round(float(np.percentile(arr, 90) - np.percentile(arr, 20)), 3)
    contrast = min(1.0, max(0.0, contrast))

    if len(analysis.bars) < 8 or contrast < _DROP_CONTRAST_MIN or not analysis.vocal_windows:
        return contrast, False

    count = min(len(analysis.bars), len(analysis.bar_intensity))
    edges = [*analysis.bars[:count], analysis.duration]
    peak_bars = 0
    non_vocal_peak_bars = 0
    for idx in range(count):
        if analysis.bar_intensity[idx] < _DROP_PEAK_INTENSITY:
            continue
        start, end = edges[idx], edges[idx + 1]
        bar_dur = end - start
        if bar_dur <= 0:
            continue
        peak_bars += 1
        vocal_sec = sum(w.overlap(start, end) for w in analysis.vocal_windows)
        if vocal_sec / bar_dur < _DROP_MAX_VOCAL_SHARE:
            non_vocal_peak_bars += 1

    has_drops = peak_bars >= 2 and (non_vocal_peak_bars / peak_bars) >= 0.25
    return contrast, has_drops


def _measure_acoustic_vocal_delivery(
    analysis: Analysis | None,
) -> tuple[bool, bool, bool, bool, str | None]:
    """Return ``(has_vocal_audio, harsh, whispered, combined_aperiodic, reason)`` from DSP."""
    if analysis is None or analysis.stem_autopsy is None:
        return False, False, False, False, None
    report = analysis.stem_autopsy
    stem_vocals = report.stem_active_spans.get("vocals") or []
    has_vocal_events = any(e.stem == "vocals" for e in report.events)
    if not stem_vocals and not has_vocal_events:
        # Without measured vocal stem activity (e.g. full-mix analysis with zero-filled vocals),
        # defer to the text fallback; truly instrumental tracks already short-circuit upstream.
        return False, False, False, False, None

    harsh_spans, whisper_spans = report.aperiodic_vocal_spans()
    vocal_basis = merge_time_spans(
        [*(stem_vocals or analysis.vocal_windows), *harsh_spans, *whisper_spans]
    )
    total_vocal_sec = sum(sp.duration for sp in vocal_basis)
    if total_vocal_sec <= 0.0:
        return False, False, False, False, None

    harsh_sec = sum(sp.duration for sp in harsh_spans)
    whisper_sec = sum(sp.duration for sp in whisper_spans)
    aperiodic_sec = sum(sp.duration for sp in merge_time_spans([*harsh_spans, *whisper_spans]))

    harsh_share = harsh_sec / total_vocal_sec
    whisper_share = whisper_sec / total_vocal_sec
    aperiodic_share = aperiodic_sec / total_vocal_sec

    is_harsh = harsh_sec >= _EXTREME_VOCAL_MIN_SECONDS and harsh_share >= _EXTREME_VOCAL_MIN_SHARE
    is_whisper = (
        whisper_sec >= _EXTREME_VOCAL_MIN_SECONDS and whisper_share >= _EXTREME_VOCAL_MIN_SHARE
    )
    is_combined = (
        aperiodic_sec >= _EXTREME_VOCAL_MIN_SECONDS and aperiodic_share >= _EXTREME_VOCAL_MIN_SHARE
    )

    reason: str | None = None
    if is_harsh and is_whisper:
        reason = (
            f"measured harsh ({harsh_share:.0%}) and whispered ({whisper_share:.0%}) "
            "vocal delivery on vocal stem"
        )
    elif is_harsh:
        reason = f"measured harsh / screamed vocal delivery ({harsh_share:.0%} of vocal audio)"
    elif is_whisper:
        reason = f"measured whispered / breathy vocal delivery ({whisper_share:.0%} of vocal audio)"
    elif is_combined:
        reason = (
            f"measured aperiodic vocal delivery ({aperiodic_share:.0%} harsh/whispered combined)"
        )
    return True, is_harsh, is_whisper, is_combined, reason


def _collapse_whitespace(text: str) -> str:
    """Collapse whitespace runs to single spaces per line, keeping newlines, in linear time.

    The clause/coordinator split patterns use ``\\s+X\\s+`` alternations, which backtrack
    quadratically over long whitespace runs (a pasted ``style.md`` with 50k spaces took minutes).
    """
    return "\n".join(" ".join(line.split()) for line in text.split("\n"))


def _split_style_clauses(text: str) -> list[str]:
    """Split style prose into subject-scoped clauses without breaking coordinated vocal modifiers.

    Splits on punctuation, prepositions (``with``, ``over``, ``under``, ...), and ``and`` / `` / ``
    unless they directly coordinate vocal delivery modifiers (e.g. ``whispered and breathy vocals``
    and ``whispered / breathy vocals`` stay intact, while ``growling synth bass and clean female
    vocals`` and ``growling synth bass / clean female vocals`` split cleanly).
    """
    clauses: list[str] = []
    for chunk in _STYLE_CLAUSE_SPLIT_RE.split(_collapse_whitespace(text)):
        stripped = chunk.strip()
        if not stripped:
            continue
        parts = _COORDINATOR_SPLIT_RE.split(stripped)
        buf = parts[0].strip()
        for nxt in parts[1:]:
            nxt_clean = nxt.strip()
            if not nxt_clean:
                continue
            if _TRAILING_DELIVERY_MODIFIER_RE.search(buf):
                buf = f"{buf} and {nxt_clean}"
            else:
                if buf:
                    clauses.append(buf)
                buf = nxt_clean
        if buf:
            clauses.append(buf)
    return clauses


def _detect_text_vocal_delivery(
    pos_style: str, section_tags: Sequence[str]
) -> tuple[bool, bool, bool]:
    """Return ``(harsh, whispered, fx_processed)`` via clause-scoped vocal-head matching."""
    harsh = False
    whispered = False
    fx_processed = False

    for clause in _split_style_clauses(pos_style):
        has_vocal_head = bool(_VOCAL_HEAD_RE.search(clause))
        if _UNAMBIGUOUS_HARSH_VOCAL_RE.search(clause) or (
            _HARSH_MODIFIER_RE.search(clause)
            and (has_vocal_head or _HARSH_SECTION_PHRASE_RE.search(clause))
        ):
            harsh = True
        if _WHISPER_MODIFIER_RE.search(clause) and (
            has_vocal_head or _WHISPER_SECTION_PHRASE_RE.search(clause)
        ):
            whispered = True
        if _UNAMBIGUOUS_FX_VOCAL_RE.search(clause) or (
            has_vocal_head and _FX_MODIFIER_RE.search(clause)
        ):
            fx_processed = True

    for raw_tag in section_tags:
        tag = _collapse_whitespace(raw_tag).strip()
        if not tag or _INSTRUMENTAL_TAG_PREFIX_RE.match(tag):
            continue
        if _SOLO_TAG_WORD_RE.search(tag) and not _VOCAL_HEAD_RE.search(tag):
            continue
        for raw_sub in _SECTION_SUBTAG_SPLIT_RE.split(tag):
            sub = raw_sub.strip()
            if not sub:
                continue
            has_vocal_head = bool(_VOCAL_HEAD_RE.search(sub))
            coord_parts = [p.strip() for p in _COORDINATOR_SPLIT_RE.split(sub) if p.strip()]
            standalone_harsh = bool(_STANDALONE_HARSH_SUBTAG_RE.match(sub)) or any(
                _STANDALONE_HARSH_SUBTAG_RE.match(p) for p in coord_parts
            )
            standalone_whisper = bool(_STANDALONE_WHISPER_SUBTAG_RE.match(sub)) or any(
                _STANDALONE_WHISPER_SUBTAG_RE.match(p) for p in coord_parts
            )
            if _UNAMBIGUOUS_HARSH_VOCAL_RE.search(sub) or (
                _HARSH_MODIFIER_RE.search(sub) and (has_vocal_head or standalone_harsh)
            ):
                harsh = True
            if _WHISPER_MODIFIER_RE.search(sub) and (has_vocal_head or standalone_whisper):
                whispered = True
            if _UNAMBIGUOUS_FX_VOCAL_RE.search(sub) or (
                has_vocal_head and _FX_MODIFIER_RE.search(sub)
            ):
                fx_processed = True

    return harsh, whispered, fx_processed


_VISUAL_SECTION_RE = re.compile(
    r"(?im)^\s*(?:\*{0,2})visual\s+(?:direction|context|brief|notes?)(?:\*{0,2})\s*:(?:\*{0,2})"
)
_EXCLUSIONS_SECTION_RE = re.compile(
    r"(?im)^\s*(?:\*{0,2})(?:exclusions?|do\s+not\s+show|never\s+show)(?:\*{0,2})\s*:(?:\*{0,2})"
)
# SongFilm writes ``# Director Guidance`` and ``# Style Reference Images`` after the music style.
# Both are visual direction, so audio analysis and track profiling must not read them: a changed
# or auto-generated brief would otherwise change the analysis inputs without changing the audio.
_GUIDANCE_SECTION_RE = re.compile(
    r"(?im)^[ \t]*#{1,6}[ \t]*"
    r"(?:director[ \t_-]*guidance|style[ \t_-]*reference[ \t_-]*images?)"
    r"(?:[ \t]*:)?(?:[ \t]*#+)?[ \t]*\r?$"
)
# Capability flag for callers that cache analysis: True when the musical portion of ``style.md``
# (``musical_style_text``) is the only part of it that analysis reads.
ANALYSIS_IGNORES_DIRECTOR_GUIDANCE = True
# Structural vocal-register & single-gender matching (zero instrument blacklist, linear-time).
# Keep people nouns singular ("singer"/"vocalist"/"voice") so plural same-gender phrases like
# "female singers trading bars" never falsely lock vocal_mode="solo" over acoustic vocal_turns.
_EXPLICIT_MALE_GENDER_RE = re.compile(
    r"\bmale(?:[ \t]+[A-Za-z-]+){0,2}[ \t]+(?:vocals?|vocalist|singer|singing|voice)\b",
    re.IGNORECASE,
)
_EXPLICIT_FEMALE_GENDER_RE = re.compile(
    r"\bfemale(?:[ \t]+[A-Za-z-]+){0,2}[ \t]+(?:vocals?|vocalist|singer|singing|voice)\b",
    re.IGNORECASE,
)
_ALL_VOICE_REGISTERS = frozenset(
    {"baritone", "tenor", "bass", "soprano", "mezzo", "mezzo-soprano", "contralto", "alto"}
)
_MALE_REGISTERS_VOCAL = frozenset({"baritone", "tenor", "bass"})
_MALE_REGISTERS_STANDALONE = frozenset({"baritone", "tenor"})
_FEMALE_REGISTERS_VOCAL = frozenset({"soprano", "mezzo", "mezzo-soprano", "contralto", "alto"})
_FEMALE_REGISTERS_STANDALONE = frozenset({"soprano", "mezzo", "mezzo-soprano", "contralto"})
_REGISTER_VOCAL_HEADS = frozenset(
    {
        "vocal",
        "vocals",
        "vocalist",
        "singer",
        "singing",
        "voice",
        "crooner",
        "crooning",
        "harmony",
        "harmonies",
        "rap",
        "rapper",
        "rapping",
        "belt",
        "belting",
        "aria",
    }
)
_REGISTER_PAREN_PREFIX_OK = _REGISTER_VOCAL_HEADS | frozenset({"lead", "solo", "male", "female"})
_REGISTER_STANDALONE_PREPS = frozenset(
    {"with", "over", "on", "from", "for", "to", "of", "through", "during"}
)
_REGISTER_SEG_SPLIT_RE = re.compile(r"[;\n|]+")


def _expand_register_chain(tokens: list[str], start: int) -> int:
    """Return inclusive end index of a coordinated voice-register chain starting at ``start``."""
    n = len(tokens)
    end = start
    while True:
        if (
            end + 2 < n
            and tokens[end + 1] in _COORD_JOINERS
            and tokens[end + 2] in _ALL_VOICE_REGISTERS
        ):
            end += 2
            continue
        if (
            end + 3 < n
            and tokens[end + 1] == ","
            and tokens[end + 2] in {"and", "or", "&"}
            and tokens[end + 3] in _ALL_VOICE_REGISTERS
        ):
            end += 3
            continue
        # Bridge comma-separated registers (e.g. "soprano, alto, and tenor sax") ONLY when the
        # comma list terminates with a coordinating conjunction ("and"/"or"/"&"), keeping distinct
        # comma-delimited style tags like "Warm baritone, tenor saxophone" separate. Bound lookahead
        # to the number of distinct register names so repeated comma lists stay strictly O(n).
        if end + 2 < n and tokens[end + 1] == "," and tokens[end + 2] in _ALL_VOICE_REGISTERS:
            probe = end + 2
            found_conj = False
            hops = 0
            while probe + 2 < n and tokens[probe + 1] == "," and hops < 8:
                hops += 1
                if (
                    probe + 3 < n
                    and tokens[probe + 2] in {"and", "or", "&"}
                    and tokens[probe + 3] in _ALL_VOICE_REGISTERS
                ):
                    found_conj = True
                    break
                if tokens[probe + 2] in _ALL_VOICE_REGISTERS:
                    probe += 2
                    continue
                break
            if found_conj:
                end += 2
                continue
        break
    return end


def _has_explicit_gender_vocal(text: str, gender: Literal["male", "female"]) -> bool:
    """True when ``text`` names an explicit single-gender or vocal-register cue for ``gender``."""
    gender_re = _EXPLICIT_MALE_GENDER_RE if gender == "male" else _EXPLICIT_FEMALE_GENDER_RE
    if gender_re.search(text):
        return True
    vocal_regs = _MALE_REGISTERS_VOCAL if gender == "male" else _FEMALE_REGISTERS_VOCAL
    standalone_regs = (
        _MALE_REGISTERS_STANDALONE if gender == "male" else _FEMALE_REGISTERS_STANDALONE
    )
    low_text = text.lower()
    if not any(reg in low_text for reg in vocal_regs):
        return False

    for seg in _REGISTER_SEG_SPLIT_RE.split(text):
        tokens = _tokenize_for_context(
            seg,
            split_words=_ALL_VOICE_REGISTERS,
            preserve_compounds=frozenset({"mezzo-soprano"}),
        )
        i = 0
        n = len(tokens)
        while i < n:
            if tokens[i] not in _ALL_VOICE_REGISTERS:
                i += 1
                continue
            chain_start = i
            chain_end = _expand_register_chain(tokens, i)
            i = chain_end + 1
            chain_regs = {
                t for t in tokens[chain_start : chain_end + 1] if t in _ALL_VOICE_REGISTERS
            }
            if not (chain_regs & vocal_regs):
                continue

            # Guard parenthesized qualifiers ("sax (tenor)") via O(1) local head check.
            if chain_start > 0 and tokens[chain_start - 1] == "(":
                prefix, is_standalone_paren = _local_paren_prefix(tokens, chain_start - 1)
                if not is_standalone_paren and not any(
                    tok in _REGISTER_PAREN_PREFIX_OK for tok in prefix
                ):
                    continue

            next_idx = chain_end + 1
            is_standalone = (
                next_idx >= n
                or tokens[next_idx] in _CLAUSE_BREAK_TOKENS
                or tokens[next_idx] in _REGISTER_STANDALONE_PREPS
                or tokens[next_idx] in {"and", "or", "&"}
                or (tokens[next_idx] == "in" and next_idx + 1 < n and tokens[next_idx + 1] == "the")
            )
            if is_standalone:
                if chain_regs & standalone_regs:
                    return True
                continue

            p = next_idx + 1 if tokens[next_idx] == "-" else next_idx
            tail: list[str] = []
            while (
                p < n
                and len(tail) < 3
                and tokens[p] not in _CLAUSE_BREAK_TOKENS
                and tokens[p] not in _PREP_STOP_WORDS
                and tokens[p] not in _COORD_JOINERS
            ):
                tail.append(tokens[p])
                p += 1
            if any(w in _REGISTER_VOCAL_HEADS for w in tail):
                return True
    return False


def musical_style_text(style_text: str) -> str:
    """The positive musical part of ``style.md``: no Visual/Exclusions sections, no ``-tags``."""
    return strip_negative_style_tags(_musical_style_portion(style_text))


def _musical_style_portion(style_text: str) -> str:
    """Return only the musical/style portion of ``style.md`` before Visual/Exclusions sections."""
    stops = [
        m.start()
        for pattern in (_VISUAL_SECTION_RE, _EXCLUSIONS_SECTION_RE, _GUIDANCE_SECTION_RE)
        if (m := pattern.search(style_text)) is not None
    ]
    return style_text[: min(stops)].strip() if stops else style_text


def _detect_vocal_mode(
    pos_style: str,
    section_tags: list[str],
    sung_line_count: int,
    analysis: Analysis | None,
) -> tuple[VocalMode, str | None]:
    music_style = _musical_style_portion(pos_style)
    tags_text = " | ".join(section_tags)
    combined_cues = f"{music_style}\n{tags_text}"
    if (
        _INSTRUMENTAL_STYLE_RE.search(music_style)
        and sung_line_count == 0
        and (analysis is None or len(analysis.lyric_lines) == 0)
    ):
        return "instrumental", "style prompt marks track as instrumental"
    if (
        section_tags
        and sung_line_count == 0
        and all(
            re.fullmatch(r"instrumental(?:\s+.*)?", t.strip(), re.IGNORECASE) for t in section_tags
        )
    ):
        return "instrumental", "lyrics contain only [Instrumental] sections"
    if analysis is not None and analysis.duration > 0:
        vocal_cov = sum(w.duration for w in analysis.vocal_windows) / analysis.duration
        if vocal_cov < 0.05 and len(analysis.lyric_lines) == 0:
            return "instrumental", f"near-zero vocal activity ({vocal_cov * 100:.0f}% coverage)"

    if _GROUP_CUE_RE.search(combined_cues) or any(
        _is_vocal_group_section_tag(tag) for tag in section_tags
    ):
        return "group", "group/choir/chant vocals indicated in style or section cues"

    named_singers: set[str] = set()
    has_ensemble_tag = False
    for tag in section_tags:
        found = lyrics_mod.section_singers(tag)
        if found is None:
            has_ensemble_tag = True
        else:
            named_singers |= found
    if analysis is not None:
        for line in analysis.lyric_lines:
            if line.section:
                found = lyrics_mod.section_singers(line.section)
                if found is None:
                    has_ensemble_tag = True
                else:
                    named_singers |= found

    if len(named_singers) >= 3:
        return "group", f"{len(named_singers)} distinct singers named in section tags"
    has_male = _has_explicit_gender_vocal(music_style, "male")
    has_female = _has_explicit_gender_vocal(music_style, "female")
    if (
        _DUET_CUE_RE.search(combined_cues)
        or (has_male and has_female)
        or len(named_singers) == 2
        or has_ensemble_tag
    ):
        return "duet", "two-singer / duet cues detected in style or section tags"

    # If the musical style brief explicitly names a single vocal gender (and not both, and no
    # duet/group cues matched above), respect it instead of letting chest-to-belt acoustic pitch
    # shifts hallucinate a second vocalist.
    if has_male ^ has_female:
        return "solo", None

    if analysis is not None and analysis.vocal_turns:
        dur_by_voice: dict[str, float] = {}
        for turn in analysis.vocal_turns:
            dur_by_voice[turn.voice] = dur_by_voice.get(turn.voice, 0.0) + turn.duration
        solo_durations = [d for v, d in dur_by_voice.items() if v != BOTH_VOICES]
        total_voiced = sum(dur_by_voice.values())
        if len(solo_durations) >= 2 and total_voiced > 0:
            minor_share = min(solo_durations) / total_voiced
            if minor_share >= 0.15 or BOTH_VOICES in dur_by_voice:
                return "duet", "acoustic diarization detected 2 active vocal registers"

    return "solo", None


def profile_track(
    *,
    lyrics_text: str = "",
    style_text: str = "",
    title_hint: str = "",
    analysis: Analysis | None = None,
    transcript_language: str | None = None,
    transcript_multilingual: bool = False,
) -> TrackProfile:
    """Build a ``TrackProfile`` from text cues and optional DSP/alignment ``Analysis``."""
    pos_style = strip_negative_style_tags(_musical_style_portion(style_text))
    section_tags = lyrics_mod.extract_section_tags(lyrics_text)
    if analysis is not None and not lyrics_text.strip() and analysis.lyric_lines:
        lyrics_text = "\n".join(
            (f"[{ln.section}]\n{ln.text}" if ln.section else ln.text) for ln in analysis.lyric_lines
        )
        section_tags = [ln.section for ln in analysis.lyric_lines if ln.section]

    sung_lines = lyrics_mod.parse_lyrics(lyrics_text)
    languages, multilingual = detect_languages(
        lyrics_text,
        style_text,
        title_hint=title_hint,
        transcript_language=transcript_language,
        transcript_multilingual=transcript_multilingual,
    )
    reasons: list[str] = []
    if multilingual:
        reasons.append(f"multilingual / code-switching track ({', '.join(languages)})")
    elif languages and languages[0] != "en":
        reasons.append(f"non-English track ({languages[0]})")

    vocal_mode, vocal_reason = _detect_vocal_mode(
        pos_style, section_tags, len(sung_lines), analysis
    )
    if vocal_reason:
        reasons.append(vocal_reason)

    explicit_named_singers: set[str] = set()
    tags_inferred = bool(getattr(analysis, "lyric_tags_inferred", False))
    if not tags_inferred:
        for tag in section_tags:
            found = lyrics_mod.section_singers(tag)
            if found:
                explicit_named_singers |= found
        if analysis is not None:
            for line in analysis.lyric_lines:
                if line.section:
                    found = lyrics_mod.section_singers(line.section)
                    if found:
                        explicit_named_singers |= found
    explicit_section_singers = len(explicit_named_singers) >= 2

    combined_cues = f"{pos_style}\n" + " | ".join(section_tags)
    syllable_rate, fast_burst = measure_syllable_rate(analysis)
    analyzed_genre = (
        analysis.genre.genre.lower()
        if analysis is not None and analysis.genre is not None
        else None
    )
    rap_cue = bool(_RAP_CUE_RE.search(combined_cues)) or analyzed_genre == "hiphop"
    rap_or_fast = rap_cue or fast_burst
    if rap_cue and syllable_rate is not None:
        reasons.append(f"rap / fast-flow cues ({syllable_rate:.1f} syllables/s)")
    elif rap_cue:
        reasons.append("rap / fast-flow cues in style, genre, or section headers")
    elif fast_burst and syllable_rate is not None:
        reasons.append(f"high measured vocal density ({syllable_rate:.1f} syllables/s)")

    contrast, acoustic_drops = _measure_intensity_and_drops(analysis)
    drop_cue = (
        bool(
            _DROP_CUE_RE.search(pos_style)
            or any(_DROP_SECTION_RE.search(tag) for tag in section_tags)
        )
        or analyzed_genre == "edm"
    )
    drop_or_chop = (drop_cue or acoustic_drops) and vocal_mode != "instrumental"
    if drop_cue:
        reasons.append("EDM / drop / vocal-chop structure in style or section headers")
    elif acoustic_drops:
        reasons.append("high-intensity non-vocal drop bars detected in mix dynamics")

    harsh_vocals = False
    whispered_vocals = False
    extreme_vocals = False
    if vocal_mode != "instrumental":
        inline_cue_tags = lyrics_mod.extract_inline_cue_tags(lyrics_text)
        text_harsh, text_whisper, text_fx = _detect_text_vocal_delivery(
            pos_style, [*section_tags, *inline_cue_tags]
        )
        has_vocal_audio, audio_harsh, audio_whisper, audio_combined, audio_reason = (
            _measure_acoustic_vocal_delivery(analysis)
        )
        if has_vocal_audio:
            harsh_vocals = audio_harsh
            whispered_vocals = audio_whisper
            extreme_vocals = audio_harsh or audio_whisper or audio_combined or text_fx
            if audio_reason:
                reasons.append(audio_reason)
            if text_fx:
                reasons.append("vocoder / robotic vocal processing cues")
        else:
            harsh_vocals = text_harsh
            whispered_vocals = text_whisper
            extreme_vocals = text_harsh or text_whisper or text_fx
            if harsh_vocals and whispered_vocals:
                reasons.append("harsh / screamed and whispered vocal cues")
            elif harsh_vocals:
                reasons.append("harsh / screamed vocal cues")
            elif whispered_vocals:
                reasons.append("whispered vocal cues")
            elif text_fx:
                reasons.append("vocoder / robotic vocal processing cues")

    beats_hint: int | None = None
    non_4_4 = False
    if _WALTZ_OR_34_RE.search(combined_cues):
        beats_hint = 3
        non_4_4 = True
        reasons.append("3/4 / waltz meter cue")
    elif _METER_68_RE.search(combined_cues):
        beats_hint = 3
        non_4_4 = True
        reasons.append("6/8 compound meter cue")
    elif _METER_54_RE.search(combined_cues):
        beats_hint = 5
        non_4_4 = True
        reasons.append("5/4 odd meter cue")
    elif _METER_78_RE.search(combined_cues):
        beats_hint = 7
        non_4_4 = True
        reasons.append("7/8 odd meter cue")
    if _FREE_TIME_RE.search(combined_cues):
        non_4_4 = True
        reasons.append("rubato / beatless / odd-meter timing cue")

    return TrackProfile(
        languages=languages,
        multilingual=multilingual,
        vocal_mode=vocal_mode,
        explicit_section_singers=explicit_section_singers,
        rap_or_fast_vocal=rap_or_fast,
        drop_or_chop_heavy=drop_or_chop,
        extreme_vocals=extreme_vocals,
        harsh_vocals=harsh_vocals,
        whispered_vocals=whispered_vocals,
        non_4_4_or_free_time=non_4_4,
        beats_per_bar_hint=beats_hint,
        syllables_per_second=syllable_rate,
        intensity_contrast=contrast,
        reasons=reasons,
    )


def _get_dotted(config: ProjectConfig, key: str) -> Any:
    section_name, field_name = key.split(".", 1)
    return getattr(getattr(config, section_name), field_name)


def _set_dotted(config: ProjectConfig, key: str, value: Any) -> None:
    section_name, field_name = key.split(".", 1)
    setattr(getattr(config, section_name), field_name, value)


def recommend_adjustments(
    config: ProjectConfig,
    profile: TrackProfile,
    *,
    force: bool = False,
    genre: str | None = None,
) -> list[Adjustment]:
    """Compute parameter adjustments for ``profile`` relative to ``config``.

    When ``force`` is False (the default), settings that the user already customized away
    from ``ProjectConfig`` defaults are preserved and returned with ``applied=False``.
    """
    defaults = ProjectConfig()
    candidates: list[tuple[str, Any, str]] = []

    non_english = any(lang != "en" for lang in profile.languages)
    if profile.multilingual:
        candidates.append(
            (
                "prepare.whisper_multilingual",
                True,
                f"per-segment language detection for {', '.join(profile.languages)}",
            )
        )
        if config.prepare.whisper_language is not None:
            candidates.append(
                (
                    "prepare.whisper_language",
                    None,
                    "clear single-language lock so multilingual detection covers all languages",
                )
            )
    elif non_english and len(profile.languages) == 1:
        candidates.append(
            (
                "prepare.whisper_language",
                profile.languages[0],
                f"lock Whisper language to '{profile.languages[0]}'",
            )
        )

    if profile.multilingual or non_english:
        cur_model = config.prepare.whisper_model.lower()
        if force or cur_model in ("tiny", "base", "small") or cur_model.endswith(".en"):
            candidates.append(
                (
                    "prepare.whisper_model",
                    "large-v3-turbo",
                    "more accurate non-English / multilingual vocal alignment",
                )
            )

    if profile.beats_per_bar_hint is not None and profile.beats_per_bar_hint != 4:
        candidates.append(
            (
                "video.beats_per_bar",
                profile.beats_per_bar_hint,
                f"match {profile.beats_per_bar_hint}-beat meter grouping",
            )
        )

    # Resolve what cut_mode will be in effect so dynamic_pacing is only enabled on bar grids.
    # Scored mode already incorporates breath cuts and BPM-scaled word-boundary snapping, so only
    # switch legacy bar-grid mode (or non-4/4 free-time tracks) to phrases.
    cut_mode_default = _get_dotted(defaults, "video.cut_mode")
    cur_cut_mode = _get_dotted(config, "video.cut_mode")
    wants_phrase_cuts = profile.non_4_4_or_free_time or (
        profile.rap_or_fast_vocal and cur_cut_mode != "scored"
    )
    if wants_phrase_cuts:
        why = (
            "avoid slicing dense rap / fast vocal phrases on bar lines"
            if profile.rap_or_fast_vocal
            else "follow vocal phrases on non-4/4 or free-time meter"
        )
        candidates.append(("video.cut_mode", "phrases", why))

    effective_cut_mode = (
        "phrases"
        if wants_phrase_cuts and (force or cur_cut_mode == cut_mode_default)
        else cur_cut_mode
    )
    if effective_cut_mode == "bars" and (
        profile.drop_or_chop_heavy or profile.vocal_mode == "group"
    ):
        candidates.append(
            (
                "video.dynamic_pacing",
                True,
                "cut faster on high-intensity drops/choruses and snap to section boundaries",
            )
        )

    lipsync_enabled = config.planning.video_style is VideoStyle.LIPSYNC
    if lipsync_enabled and (profile.drop_or_chop_heavy or profile.extreme_vocals):
        candidates.append(
            (
                "video.lipsync_min_vocal_fraction",
                0.35,
                "filter brief vocal-chop bleed or whispered/FX fragments out of lip-sync shots",
            )
        )

    share_caps: list[tuple[float, str]] = []
    if lipsync_enabled:
        if profile.vocal_mode == "instrumental":
            share_caps.append((0.0, "instrumental track needs no on-camera lip-sync shots"))
        if profile.vocal_mode == "group" and not profile.explicit_section_singers:
            share_caps.append(
                (0.30, "group/choir vocals cannot be acoustically diarized past 2 soloists")
            )
        if profile.extreme_vocals:
            share_caps.append(
                (0.30, "whispered/harsh/FX vocals have lower lip-sync tracker reliability")
            )
        if profile.drop_or_chop_heavy:
            share_caps.append(
                (0.35, "reserve screen time for b-roll/performance on drops and vocal chops")
            )
    if share_caps:
        best_share, share_reason = min(share_caps, key=lambda item: item[0])
        candidates.append(("planning.max_lipsync_share", best_share, share_reason))
    elif (
        lipsync_enabled
        and config.planning.max_lipsync_share is not None
        and (profile.rap_or_fast_vocal or (genre is not None and genre.strip().lower() == "hiphop"))
    ):
        from mvdirector.audio import genre as genre_mod

        hiphop_floor = genre_mod.profile_for("hiphop").lipsync_max_share_floor or 0.60
        candidates.append(
            (
                "planning.max_lipsync_share",
                hiphop_floor,
                "preserve on-camera verse lip-sync coverage on vocal-dense rap/hip-hop tracks",
            )
        )

    adjustments: list[Adjustment] = []
    for key, recommended, reason in candidates:
        current = _get_dotted(config, key)
        if current == recommended:
            continue
        default_val = _get_dotted(defaults, key)
        en_model_conflict = (
            key == "prepare.whisper_model"
            and isinstance(current, str)
            and current.lower().endswith(".en")
        )
        multilingual_lang_conflict = (
            key == "prepare.whisper_language" and recommended is None and profile.multilingual
        )
        legacy_default = is_legacy_default(key, current)
        can_apply = (
            force
            or current == default_val
            or en_model_conflict
            or multilingual_lang_conflict
            or legacy_default
        )
        adjustments.append(
            Adjustment(
                key=key,
                current=current,
                recommended=recommended,
                reason=reason,
                applied=can_apply,
            )
        )
    return adjustments


def tune_prepare_config(
    config: ProjectConfig,
    *,
    lyrics_text: str = "",
    style_text: str = "",
    title_hint: str = "",
) -> tuple[PrepareConfig, list[Adjustment]]:
    """Return an auto-tuned ``PrepareConfig`` copy (and applied adjustments) before Whisper runs."""
    if not config.auto_tune:
        return config.prepare, []
    profile = profile_track(lyrics_text=lyrics_text, style_text=style_text, title_hint=title_hint)
    applied = [
        adj
        for adj in recommend_adjustments(config, profile)
        if adj.applied and adj.key.startswith("prepare.")
    ]
    if not applied:
        return config.prepare, []
    updated = config.model_copy(deep=True)
    for adj in applied:
        _set_dotted(updated, adj.key, adj.recommended)
    # Re-validate PrepareConfig invariants (e.g. model name & language format).
    validated_prepare = PrepareConfig.model_validate(updated.prepare.model_dump())
    return validated_prepare, applied


def tune_config_for_planning(
    config: ProjectConfig,
    analysis: Analysis,
    *,
    lyrics_text: str = "",
    style_text: str = "",
) -> tuple[ProjectConfig, list[Adjustment]]:
    """Return a tuned ``ProjectConfig`` copy for ``build_manifest`` without mutating ``config``."""
    if not config.auto_tune:
        return config, []
    # Re-profile when lyrics/style text are provided (e.g. edited after `mvd analyze`) or when
    # loading an older analysis.json that has no stored track_profile.
    if lyrics_text.strip() or style_text.strip() or analysis.track_profile is None:
        profile = profile_track(
            lyrics_text=lyrics_text,
            style_text=style_text,
            title_hint=config.title,
            analysis=analysis,
        )
    else:
        profile = analysis.track_profile

    from mvdirector.audio import genre as genre_mod

    resolved_genre = genre_mod.resolve_genre_name(analysis, config.music.genre)
    applied = [
        adj
        for adj in recommend_adjustments(config, profile, genre=resolved_genre)
        if adj.applied and (adj.key.startswith("video.") or adj.key.startswith("planning."))
    ]
    if not applied:
        return config, []
    updated = config.model_copy(deep=True)
    for adj in applied:
        _set_dotted(updated, adj.key, adj.recommended)
    return updated, applied


_YAML_RESERVED_WORDS = frozenset({"true", "false", "null", "yes", "no", "on", "off", "y", "n", "~"})


def _split_yaml_inline_comment(rest: str) -> tuple[str, str]:
    """Split ``rest`` (a single YAML line after ``key:``) into ``(value_part, comment_part)``."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(rest):
        if in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "#" and (idx == 0 or rest[idx - 1] in (" ", "\t")):
                gap_start = idx
                while gap_start > 0 and rest[gap_start - 1] in (" ", "\t"):
                    gap_start -= 1
                return rest[:gap_start], rest[gap_start:]
    return rest, ""


def format_yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigError(f"Cannot write non-finite float to {CONFIG_FILENAME}: {value!r}")
        if value == 0.0:
            return "0.0"
        rendered = f"{value:.6f}".rstrip("0").rstrip(".")
        return rendered if "." in rendered else f"{rendered}.0"
    if isinstance(value, str):
        if (
            len(value) <= 64
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9._-]*", value)
            and value.lower() not in _YAML_RESERVED_WORDS
        ):
            parsed = safe_load_yaml(value)
            if isinstance(parsed, str) and parsed == value:
                return value
        # JSON double-quoted strings are valid single-line YAML scalars that never wrap at 80 cols.
        quoted = json.dumps(value, ensure_ascii=False)
        return (
            quoted.replace("\u0085", "\\u0085")
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
        )
    raise ConfigError(
        f"Unsupported scalar type for {CONFIG_FILENAME} update: {type(value).__name__}"
    )


_TOP_SECTION_HEADER_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):[ \t]*(?:#.*)?$")
_TOP_LEVEL_KEY_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):")


def _split_line_ending(raw: str) -> tuple[str, str]:
    if raw.endswith("\r\n"):
        return raw[:-2], "\r\n"
    if raw.endswith("\n"):
        return raw[:-1], "\n"
    if raw.endswith("\r"):
        return raw[:-1], "\r"
    return raw, "\n"


def _format_comment_suffix(comment: str) -> str:
    if not comment:
        return ""
    stripped = comment.lstrip(" \t")
    gap = comment[: len(comment) - len(stripped)] or "  "
    return f"{gap}{stripped}"


def update_top_level_yaml_scalar(text: str, field: str, formatted_val: str) -> str:
    """Update or append a top-level scalar key in YAML text while preserving comments."""
    lines = text.splitlines(keepends=True)
    prefix_re = re.compile(rf"^{re.escape(field)}:(?:[ \t]+|$)")
    for idx, raw in enumerate(lines):
        body, newline = _split_line_ending(raw)
        if prefix_re.match(body):
            rest = body[len(field) + 1 :]
            _, comment = _split_yaml_inline_comment(rest)
            lines[idx] = f"{field}: {formatted_val}{_format_comment_suffix(comment)}{newline}"
            return "".join(lines)
    sep = "" if (not text or text.endswith("\n")) else "\n"
    return f"{text}{sep}{field}: {formatted_val}\n"


def _expand_inline_section_if_needed(lines: list[str], section: str) -> list[str]:
    """Expand a single-line flow section (e.g. ``video: {fps: 30}``) to block YAML in place."""
    prefix_re = re.compile(rf"^{re.escape(section)}:[ \t]*(.*)$")
    for idx, raw in enumerate(lines):
        body, newline = _split_line_ending(raw)
        header_match = _TOP_SECTION_HEADER_RE.match(body)
        if header_match and header_match.group(1) == section:
            return lines
        match = prefix_re.match(body)
        if not match:
            continue
        val_part, comment = _split_yaml_inline_comment(match.group(1))
        val_stripped = val_part.strip()
        if not val_stripped or val_stripped in ("null", "~", "{}"):
            lines[idx] = f"{section}:{_format_comment_suffix(comment)}{newline}"
            return lines
        try:
            loaded = safe_load_yaml(val_stripped)
        except (yaml.YAMLError, RecursionError):
            return lines
        if isinstance(loaded, dict):
            dumped = yaml.safe_dump(
                {section: loaded}, sort_keys=False, width=1_000_000, allow_unicode=True
            )
            block_lines = [f"{ln}{newline}" for ln in dumped.splitlines()]
            if comment and block_lines:
                first_body, first_nl = _split_line_ending(block_lines[0])
                block_lines[0] = f"{first_body}{_format_comment_suffix(comment)}{first_nl}"
            lines[idx : idx + 1] = block_lines
            return lines
        return lines
    return lines


def update_yaml_scalar(text: str, section: str, field: str, formatted_val: str) -> str:
    lines = _expand_inline_section_if_needed(text.splitlines(keepends=True), section)
    sec_start: int | None = None
    sec_end = len(lines)
    for idx, raw in enumerate(lines):
        stripped_line = raw.rstrip("\r\n")
        if sec_start is None:
            m = _TOP_SECTION_HEADER_RE.match(stripped_line)
            if m and m.group(1) == section:
                sec_start = idx
        elif _TOP_LEVEL_KEY_RE.match(stripped_line):
            sec_end = idx
            break

    if sec_start is None:
        sep = "" if (not text or text.endswith("\n")) else "\n"
        prefix = "\n" if text.strip() else ""
        return f"{text}{sep}{prefix}{section}:\n  {field}: {formatted_val}\n"

    # Determine the section's direct child indentation so nested dicts are never matched.
    child_indent: str | None = None
    for idx in range(sec_start + 1, sec_end):
        stripped = lines[idx].strip()
        if stripped and not stripped.startswith("#"):
            leading = lines[idx][: len(lines[idx]) - len(lines[idx].lstrip(" \t"))]
            if leading and (child_indent is None or len(leading) < len(child_indent)):
                child_indent = leading

    indent = child_indent or "  "
    field_prefix = f"{indent}{field}:"
    for idx in range(sec_start + 1, sec_end):
        body, newline = _split_line_ending(lines[idx])
        if body.startswith(field_prefix) and (
            len(body) == len(field_prefix) or body[len(field_prefix)] in (" ", "\t")
        ):
            rest = body[len(field_prefix) :]
            _, comment = _split_yaml_inline_comment(rest)
            lines[idx] = (
                f"{indent}{field}: {formatted_val}{_format_comment_suffix(comment)}{newline}"
            )
            return "".join(lines)

    # Field is absent from an existing section: insert right after its last direct-child line
    # (or section header if empty), never in the middle of a nested block.
    insert_at = sec_start + 1
    in_nested = False
    for idx in range(sec_start + 1, sec_end):
        raw_line = lines[idx]
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            if in_nested:
                insert_at = idx + 1
            continue
        leading = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
        if len(leading) == len(indent):
            insert_at = idx + 1
            in_nested = stripped.endswith(":")
        elif len(leading) > len(indent):
            insert_at = idx + 1
            in_nested = True
    if insert_at - 1 < len(lines) and not lines[insert_at - 1].endswith("\n"):
        lines[insert_at - 1] += "\n"
    lines.insert(insert_at, f"{indent}{field}: {formatted_val}\n")
    return "".join(lines)


def apply_adjustments_to_yaml(yaml_path: Path, adjustments: list[Adjustment]) -> list[Adjustment]:
    """Update ``project.yaml`` in place for ``applied`` adjustments while keeping comments."""
    to_write = [adj for adj in adjustments if adj.applied]
    if not to_write:
        return []
    if yaml_path.is_symlink():
        raise ConfigError(f"Refusing to modify symlinked {CONFIG_FILENAME} at {yaml_path}")
    if not yaml_path.is_file():
        raise ConfigError(f"Config file not found: {yaml_path}")
    try:
        text = yaml_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Could not read {yaml_path}: {exc}") from exc
    try:
        parsed_before = safe_load_yaml(text) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{yaml_path} is not valid YAML: {exc}") from exc
    except RecursionError:
        raise ConfigError(f"{yaml_path} nests collections too deeply to parse.") from None
    if not isinstance(parsed_before, dict):
        raise ConfigError(f"{yaml_path} must hold a YAML mapping at top level.")

    # When an English-only Whisper model (e.g. 'small.en') is kept while tuning sets a
    # non-English language or multilingual flag, upgrade the model to avoid an invalid config.
    write_keys = {adj.key for adj in to_write}
    if "prepare.whisper_model" not in write_keys:
        prep_before = parsed_before.get("prepare")
        cur_model = prep_before.get("whisper_model") if isinstance(prep_before, dict) else None
        needs_multilingual_model = any(
            (adj.key == "prepare.whisper_multilingual" and adj.recommended is True)
            or (adj.key == "prepare.whisper_language" and adj.recommended not in (None, "en"))
            for adj in to_write
        )
        if (
            needs_multilingual_model
            and isinstance(cur_model, str)
            and cur_model.lower().endswith(".en")
        ):
            to_write.append(
                Adjustment(
                    key="prepare.whisper_model",
                    current=cur_model,
                    recommended="large-v3-turbo",
                    reason="replace English-only '*.en' model for non-English / multilingual audio",
                    applied=True,
                )
            )

    updated_text = text
    for adj in to_write:
        section, field = adj.key.split(".", 1)
        if (
            isinstance(parsed_before.get(section), dict) is False
            and parsed_before.get(section) is not None
        ):
            raise ConfigError(f"Section '{section}' in {yaml_path} must be a mapping or null.")
        updated_text = update_yaml_scalar(
            updated_text, section, field, format_yaml_scalar(adj.recommended)
        )

    try:
        parsed_after = safe_load_yaml(updated_text) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Updated {yaml_path} failed YAML validation: {exc}") from exc
    except RecursionError:
        raise ConfigError(f"Updated {yaml_path} nests collections too deeply to parse.") from None
    if not isinstance(parsed_after, dict):
        raise ConfigError(f"Updated {yaml_path} must hold a YAML mapping at top level.")
    for adj in to_write:
        section, field = adj.key.split(".", 1)
        sec_after = parsed_after.get(section)
        actual = sec_after.get(field) if isinstance(sec_after, dict) else None
        if actual != adj.recommended:
            raise ConfigError(
                f"Failed to update {adj.key} in {yaml_path}: "
                f"expected {adj.recommended!r}, got {actual!r}"
            )

    effective_env = merged_project_environ(yaml_path.parent)
    to_validate = mask_unset_allowed_env_refs(parsed_after, environ=effective_env)
    try:
        ProjectConfig.model_validate(to_validate, context={"environ": effective_env})
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration after tuning {yaml_path}:\n{exc}") from exc

    atomic_write(yaml_path, updated_text)
    return to_write


def render_tune_report(
    profile: TrackProfile,
    adjustments: list[Adjustment],
    *,
    applied_to_yaml: bool = False,
) -> str:
    """Format a concise human-readable track profile and parameter tuning summary."""
    langs = ", ".join(profile.languages) or "en"
    lang_label = f"{langs} (multilingual)" if profile.multilingual else langs
    traits: list[str] = [f"languages={lang_label}", f"vocal_mode={profile.vocal_mode}"]
    if profile.rap_or_fast_vocal:
        traits.append("rap/fast-vocal")
    if profile.drop_or_chop_heavy:
        traits.append("drop/chop-heavy")
    if profile.harsh_vocals:
        traits.append("harsh-vocals")
    if profile.whispered_vocals:
        traits.append("whispered-vocals")
    if profile.extreme_vocals:
        traits.append("extreme-vocals")
    if profile.non_4_4_or_free_time:
        meter = f"{profile.beats_per_bar_hint}/4" if profile.beats_per_bar_hint else "free/odd"
        traits.append(f"meter={meter}")
    if profile.syllables_per_second is not None:
        traits.append(f"rate={profile.syllables_per_second:.1f} syl/s")
    if profile.intensity_contrast is not None:
        traits.append(f"contrast={profile.intensity_contrast:.2f}")

    lines = [f"Track profile: {', '.join(traits)}"]
    for reason in profile.reasons:
        lines.append(f"  - {reason}")

    if not adjustments:
        lines.append("\nNo parameter changes needed (current project.yaml already matches track).")
        return "\n".join(lines)

    applied = [a for a in adjustments if a.applied]
    skipped = [a for a in adjustments if not a.applied]
    if applied:
        heading = "Applied to project.yaml:" if applied_to_yaml else "Recommended adjustments:"
        lines.append(f"\n{heading}")
        for adj in applied:
            lines.append(f"  {adj.key}: {adj.current!r} -> {adj.recommended!r}  ({adj.reason})")
    if skipped:
        lines.append("\nKept custom values (pass --force to override):")
        for adj in skipped:
            lines.append(
                f"  {adj.key}: kept {adj.current!r} (recommended {adj.recommended!r}: {adj.reason})"
            )
    return "\n".join(lines)
