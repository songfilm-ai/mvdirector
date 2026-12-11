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
_BARE_AGE_RE = re.compile(rf"\s*{_AGE_NUMBERS}\s*", re.IGNORECASE)
_DECADE_RE = re.compile(
    r"\b(?:(early|mid|late)[\s-]*)?(20|30|40|50|60|70|80)(?:'?s)\b"
    r"|\b(?:(early|mid|late)[\s-]*)?(twenties|thirties|forties|fifties|sixties|seventies)\b",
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
    r"\b(?:middle[\s-]aged|elderly|senior|grandmother|grandfather|grandparent|aged\s+man|"
    r"aged\s+woman|older\s+(?:man|woman|person)|silver[\s-]haired|grey[\s-]haired|"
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


def age_band_from_text(text: str) -> AgeBand:
    """Earliest age cue in ``text`` wins (numbers, decades, then descriptive words)."""
    if not text or not text.strip():
        return AgeBand.UNKNOWN
    bare = _BARE_AGE_RE.fullmatch(text)
    if bare:
        return _band_for_years(_mean_age(bare))
    cues: list[tuple[int, AgeBand]] = []
    for pattern in (_NUMERIC_AGE_RE, _AGED_NUMBER_RE):
        numeric = pattern.search(text)
        if numeric:
            cues.append((numeric.start(), _band_for_years(_mean_age(numeric))))
    decade = _DECADE_RE.search(text)
    if decade:
        qualifier = (decade.group(1) or decade.group(3) or "").lower()
        value = decade.group(2) or ""
        years = int(value) if value else _DECADE_WORDS[(decade.group(4) or "").lower()]
        cues.append((decade.start(), _decade_band(qualifier, years)))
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
