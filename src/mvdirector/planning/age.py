# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Resolve a character's apparent age band once, so skin-realism wording can match it.

Realism wording such as "maximum pore detail", "uneven tone" or "dry matte skin" reads as aging
on young faces. Composers pick their skin vocabulary from :func:`character_age_band` instead of
applying one age-blind block to everyone.

Precedence: the explicit ``Character.age`` field, then the first age cue in ``appearance``.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mvdirector.models import Character


class AgeBand(str, Enum):
    YOUTH = "youth"  # teens to ~25
    ADULT = "adult"  # ~26-39
    MATURE = "mature"  # 40+
    UNKNOWN = "unknown"


_YOUTH_MAX = 25
_ADULT_MAX = 39

_AGE_NUMBERS = r"(1[3-9]|[2-9]\d)(?:\s*(?:-|–|to)\s*(1[3-9]|[2-9]\d))?"
# An age needs "old"/"yo" (a "career spanning 30 years" is not an age) or a leading "aged".
_NUMERIC_AGE_RE = re.compile(
    rf"\b{_AGE_NUMBERS}(?=[\s-]*(?:years?|yrs?)[\s-]*old\b|\s*(?:yo|y/o)\b)",
    re.IGNORECASE,
)
_AGED_NUMBER_RE = re.compile(rf"\baged\s+{_AGE_NUMBERS}\b", re.IGNORECASE)
# The explicit ``age`` field may be just a number or range ("19", "18-19").
_BARE_AGE_RE = re.compile(_AGE_NUMBERS, re.IGNORECASE)
_DECADE_CORE = (
    r"(?:(early|mid|late)[\s-]*)?(?:(20|30|40|50|60|70|80)(?:'?s)|"
    r"(twenties|thirties|forties|fifties|sixties|seventies))"
)
# A bare decade is usually an era ("70s shag haircut", "'80s hair", "60s beehive"), not an age.
# It counts as an age only when qualified (early/mid/late), possessed ("in her 40s"), or naming
# a person ("40s woman").
_DECADE_RE = re.compile(
    rf"(?<!['\u2019\w]){_DECADE_CORE}\b",
    re.IGNORECASE,
)
# The explicit ``age`` field may also be just a decade ("40s", "sixties").
_BARE_DECADE_RE = re.compile(rf"'?{_DECADE_CORE}", re.IGNORECASE)
_DECADE_POSSESSIVE_RE = re.compile(r"\b(?:his|her|their|one's)\s{1,3}$", re.IGNORECASE)
_DECADE_PERSON_RE = re.compile(
    r"[\s-]{0,3}(?:(?:year[\s-]*)?old\s+)?(?:woman|man|person|lady|gentleman|guy|girl|boy|female|"
    r"male|singer|vocalist|rapper|artist|performer|dancer|musician|figure|character|mother|"
    r"father|mom|dad)s?\b",
    re.IGNORECASE,
)
_DECADE_WORDS = {
    "twenties": 20,
    "thirties": 30,
    "forties": 40,
    "fifties": 50,
    "sixties": 60,
    "seventies": 70,
}
_YOUTH_WORD_RE = re.compile(
    r"\b(?:teen(?:s|age|aged|ager)?|adolescen(?:t|ce)|high[\s-]school(?:er)?|college[\s-]age|"
    r"university[\s-]age|young[\s-]adult|youthful|boyish|girlish|"
    r"young\s+(?:woman|man|person|girl|boy|singer|vocalist|rapper|artist))\b",
    re.IGNORECASE,
)
_MATURE_WORD_RE = re.compile(
    r"\b(?:middle[\s-]aged|elderly|senior(?![\s-]+(?:in|at|year)\b)|grandmother|grandfather|"
    r"grandparent|aged\s+man|aged\s+woman|older\s+(?:man|woman|person)|silver[\s-]haired|grey[\s-]haired|"
    r"gray[\s-]haired|weathered)\b",
    re.IGNORECASE,
)


def _band_for_years(years: float) -> AgeBand:
    if years <= _YOUTH_MAX:
        return AgeBand.YOUTH
    if years <= _ADULT_MAX:
        return AgeBand.ADULT
    return AgeBand.MATURE


def _mean_age(match: re.Match[str]) -> float:
    low = int(match.group(1))
    high = int(match.group(2)) if match.group(2) else low
    return (low + high) / 2


def _decade_band(qualifier: str, decade: int) -> AgeBand:
    if decade == 20:
        # "late 20s" reads adult; plain or early/mid 20s keep youthful skin wording.
        return AgeBand.ADULT if qualifier == "late" else AgeBand.YOUTH
    return _band_for_years(decade)


def _decade_cue_band(match: re.Match[str]) -> AgeBand:
    qualifier = (match.group(1) or "").lower()
    value = match.group(2) or ""
    years = int(value) if value else _DECADE_WORDS[(match.group(3) or "").lower()]
    return _decade_band(qualifier, years)


def age_band_from_text(text: str) -> AgeBand:
    """Earliest age cue in ``text`` wins (numbers, decades, then descriptive words)."""
    if not text or not text.strip():
        return AgeBand.UNKNOWN
    # Match the bare forms on stripped text: `\s*` padding inside a fullmatch backtracks
    # quadratically on long whitespace runs.
    stripped = text.strip()
    bare = _BARE_AGE_RE.fullmatch(stripped)
    if bare:
        return _band_for_years(_mean_age(bare))
    bare_decade = _BARE_DECADE_RE.fullmatch(stripped)
    if bare_decade:
        return _decade_cue_band(bare_decade)
    cues: list[tuple[int, AgeBand]] = []
    for pattern in (_NUMERIC_AGE_RE, _AGED_NUMBER_RE):
        numeric = pattern.search(text)
        if numeric:
            cues.append((numeric.start(), _band_for_years(_mean_age(numeric))))
    for decade in _DECADE_RE.finditer(text):
        qualifier = (decade.group(1) or "").lower()
        if not (
            qualifier
            or _DECADE_POSSESSIVE_RE.search(text[max(0, decade.start() - 16) : decade.start()])
            or _DECADE_PERSON_RE.match(text, decade.end())
        ):
            continue
        cues.append((decade.start(), _decade_cue_band(decade)))
        break
    youth = _YOUTH_WORD_RE.search(text)
    if youth:
        cues.append((youth.start(), AgeBand.YOUTH))
    mature = _MATURE_WORD_RE.search(text)
    if mature:
        cues.append((mature.start(), AgeBand.MATURE))
    if not cues:
        return AgeBand.UNKNOWN
    return min(cues, key=lambda cue: cue[0])[1]


def character_age_band(character: Character | None) -> AgeBand:
    """Age band for ``character``: explicit ``age`` first, else the ``appearance`` text."""
    if character is None:
        return AgeBand.UNKNOWN
    explicit = age_band_from_text(getattr(character, "age", "") or "")
    if explicit is not AgeBand.UNKNOWN:
        return explicit
    return age_band_from_text(character.appearance)
