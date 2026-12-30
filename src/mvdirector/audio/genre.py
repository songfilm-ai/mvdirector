# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Genre profiles for the scored cutter, and how the genre is decided.

The cutting engine stays the same for every song; a genre profile swaps its clip-length table,
readability floor, signal weights, build-up ramp and transition bias. The genre comes from, in
order: ``music.genre`` in ``project.yaml``, keywords in the style text, then an inference from the
lyrics (vocal density, repetition, section tags), the tempo, the key's mode and the measured mix
(percussiveness, dynamic range). Profiles are blended per section, so a power ballad cuts like a
ballad in its acoustic verse and like rock once the drums come in.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal, cast

from mvdirector.models import GenreInference, MusicalFeatures, TrackProfile

GenreName = Literal["pop", "ballad", "rock", "dance_pop", "edm", "hiphop"]
GENRES: tuple[GenreName, ...] = ("pop", "ballad", "rock", "dance_pop", "edm", "hiphop")


@dataclass(frozen=True)
class GenreProfile:
    """Everything the scored cutter changes per genre. Lengths are in beats."""

    name: str
    low: tuple[float, float]  # calm sections (intro, verse 1, outro)
    high: tuple[float, float]  # chorus / drop
    stretch: tuple[float, float]  # bridge held long for contrast
    rising: tuple[float, ...]  # build-up ramp, start to end
    floor_seconds: float  # visual readability floor (shortest clip a viewer can read)
    rising_floor_seconds: float  # floor inside builds (EDM risers flash faster)
    drum_weight: float  # drum transient and snare salience
    downbeat_weight: float
    breath_weight: float  # gap between vocal phrases
    phrase_weight: float  # bonus for a clip that holds a whole vocal phrase
    fill_weight: float
    spike_weight: float
    phrase_beats: int  # macro phrase unit that earns a cut bonus (EDM 16), 0 for none
    anti_monotony: float  # multiplies video.anti_monotony_weight
    calm_transition: str  # transition into calm sections: 'cut' or 'blend'
    drop_transition: str  # transition onto a sudden energy spike: 'cut' or 'flash'
    anchor_signals: tuple[str, ...] = field(default=())  # signals that anchor on their own
    harmony_weight: float = 0.5  # chord changes and cadences (key-anchored HCDF)
    lj_offset_seconds: float = 0.0  # L/J-cut offset off a vocal breath in calm sections (0 = off)
    lipsync_verse_min_share: float = 0.0  # min share of lyric-bearing sung shots kept per verse
    lipsync_max_share_floor: float | None = None  # min default max_lipsync_share for vocal genres
    word_snap_max_beat_fraction: float = 0.0  # max beat fraction a cut may shift off split words


PROFILES: dict[str, GenreProfile] = {
    "pop": GenreProfile(
        name="pop",
        low=(4, 8),
        high=(2, 4),
        stretch=(8, 16),
        rising=(4, 2, 1),
        floor_seconds=0.7,
        rising_floor_seconds=0.5,
        drum_weight=1.0,
        downbeat_weight=1.0,
        breath_weight=0.7,
        phrase_weight=0.6,
        fill_weight=0.6,
        spike_weight=0.8,
        phrase_beats=0,
        anti_monotony=1.0,
        calm_transition="cut",
        drop_transition="cut",
        harmony_weight=0.5,
        lj_offset_seconds=0.0,
        lipsync_verse_min_share=0.30,
        word_snap_max_beat_fraction=0.12,
    ),
    "ballad": GenreProfile(
        name="ballad",
        low=(8, 16),
        high=(4, 8),
        stretch=(8, 16),
        rising=(8, 4, 2),
        floor_seconds=2.5,
        rising_floor_seconds=2.0,
        drum_weight=0.1,
        downbeat_weight=0.6,
        breath_weight=1.2,
        phrase_weight=1.2,
        fill_weight=0.2,
        spike_weight=0.5,
        phrase_beats=0,
        anti_monotony=0.4,
        calm_transition="blend",
        drop_transition="cut",
        harmony_weight=1.2,
        lj_offset_seconds=0.3,
        lipsync_verse_min_share=0.25,
        word_snap_max_beat_fraction=0.20,
    ),
    "rock": GenreProfile(
        name="rock",
        low=(4, 8),
        high=(2, 4),
        stretch=(8, 16),
        rising=(4, 2, 1),
        floor_seconds=0.7,
        rising_floor_seconds=0.7,
        drum_weight=1.5,
        downbeat_weight=1.0,
        breath_weight=0.5,
        phrase_weight=0.4,
        fill_weight=1.0,
        spike_weight=1.2,
        phrase_beats=0,
        anti_monotony=0.8,
        calm_transition="cut",
        drop_transition="cut",
        anchor_signals=("crash",),
        harmony_weight=0.3,
        lj_offset_seconds=0.0,
        lipsync_verse_min_share=0.25,
    ),
    "dance_pop": GenreProfile(
        name="dance_pop",
        low=(4, 8),
        high=(2, 4),
        stretch=(8, 16),
        rising=(4, 2, 1),
        floor_seconds=0.6,
        rising_floor_seconds=0.5,
        drum_weight=1.3,
        downbeat_weight=1.0,
        breath_weight=0.5,
        phrase_weight=0.4,
        fill_weight=0.8,
        spike_weight=0.8,
        phrase_beats=0,
        anti_monotony=2.0,
        calm_transition="cut",
        drop_transition="cut",
        harmony_weight=0.3,
        lj_offset_seconds=0.0,
        lipsync_verse_min_share=0.25,
    ),
    "edm": GenreProfile(
        name="edm",
        low=(8, 16),
        high=(4, 8),
        stretch=(8, 16),
        rising=(16, 8, 4, 2, 1, 0.5),
        floor_seconds=1.0,
        rising_floor_seconds=0.4,
        drum_weight=0.3,
        downbeat_weight=0.8,
        breath_weight=0.4,
        phrase_weight=0.4,
        fill_weight=0.6,
        spike_weight=1.5,
        phrase_beats=16,
        anti_monotony=0.5,
        calm_transition="blend",
        drop_transition="flash",
        harmony_weight=0.4,
        lj_offset_seconds=0.0,
    ),
    "hiphop": GenreProfile(
        name="hiphop",
        low=(4, 8),
        high=(2, 4),
        stretch=(8, 16),
        rising=(4, 2, 1),
        floor_seconds=0.8,
        rising_floor_seconds=0.7,
        drum_weight=1.0,
        downbeat_weight=0.8,
        breath_weight=1.0,
        phrase_weight=0.8,
        fill_weight=0.6,
        spike_weight=1.0,
        phrase_beats=0,
        anti_monotony=1.0,
        calm_transition="cut",
        drop_transition="cut",
        anchor_signals=("mute",),
        harmony_weight=0.2,
        lj_offset_seconds=0.0,
        lipsync_verse_min_share=0.45,
        lipsync_max_share_floor=0.60,
        word_snap_max_beat_fraction=0.20,
    ),
}

# (profile for sparse, drumless sections, profile once the full beat is in) per base genre.
_BLEND_PAIRS: dict[str, tuple[str, str]] = {
    "pop": ("ballad", "pop"),
    "ballad": ("ballad", "rock"),
    "rock": ("ballad", "rock"),
    "dance_pop": ("pop", "dance_pop"),
    "edm": ("ballad", "edm"),
    "hiphop": ("hiphop", "hiphop"),
}

_STYLE_KEYWORDS: dict[str, re.Pattern[str]] = {
    "hiphop": re.compile(
        r"\b(?:rap|rapping|hip[- ]?hop|trap|drill|boom[- ]?bap|grime|phonk|"
        r"cloud rap|mumble rap)\b",
        re.IGNORECASE,
    ),
    "edm": re.compile(
        r"\b(?:edm|trance|techno|house|dubstep|drum (?:and|&|n) bass|dnb|hardstyle|big[- ]?room|"
        r"rave|electro|future bass|bass music|breakbeat|garage|industrial|brazilian bass)\b",
        re.IGNORECASE,
    ),
    "rock": re.compile(
        r"\b(?:rock|metal|metalcore|punk|grunge|emo|hardcore|post[- ]punk|shoegaze|"
        r"power chords?|distorted guitars?|guitar solo)\b",
        re.IGNORECASE,
    ),
    "ballad": re.compile(
        r"\b(?:ballad|lullaby|singer[- ]songwriter|folk|slow jam|torch song|"
        r"lo[- ]?fi|bossa|jazz|speakeasy|lounge|blues|opera(?:tic)?|aria|"
        r"chamber pop|gospel|choral|unplugged)\b",
        re.IGNORECASE,
    ),
    "dance_pop": re.compile(
        r"\b(?:dance[- ]?pop|synth[- ]?pop|electropop|electro[- ]?pop|k[- ]?pop|j[- ]?pop|"
        r"c[- ]?pop|mandopop dance|disco|eurodance|nu[- ]disco|italo[- ]disco|bubblegum|"
        r"high[- ]?nrg|reggaeton|dembow|salsa|son montuno|guaracha|bachata|cumbia|"
        r"afrobeats?|amapiano|dancehall|club|four[- ]on[- ]the[- ]floor|dance)\b",
        re.IGNORECASE,
    ),
    "pop": re.compile(
        r"\b(?:pop|indie pop|bedroom pop|power pop|country|americana|western)\b",
        re.IGNORECASE,
    ),
}

# Instrumentation / production descriptors that suggest a genre when no explicit genre is named,
# but are capped strictly below a single primary genre match so "cinematic orchestral trance" or
# "pop-disco with piano" is never overridden by "piano"/"orchestral"/"cinematic" or "808s".
_STYLE_TEXTURE_KEYWORDS: dict[str, re.Pattern[str]] = {
    "hiphop": re.compile(r"\b808s?\b", re.IGNORECASE),
    "edm": re.compile(r"\briser\b", re.IGNORECASE),
    "ballad": re.compile(
        r"\b(?:acoustic|piano|chill|ambient|orchestral|cinematic|string quartet)\b",
        re.IGNORECASE,
    ),
}
_TEXTURE_BONUS = 0.4

_BPM_RE = re.compile(r"\b(\d{2,3}(?:\.\d+)?)\s*(?:bpm|beats per minute)\b", re.IGNORECASE)
# Outside "key of ..." a lowercase "a" is the article ("a minor key"), never the tonic A.
# Whitespace is consumed once on each side of the optional accidental, never by two adjacent
# runs, so long blank stretches in style.md cannot make the match backtrack polynomially.
_KEY_TEXT_RE = re.compile(
    r"\b((?i:key)(?:\s+(?i:of))?[:\s]+)?([A-Ga-g])\s*"
    r"(?:(#|b|♯|♭|(?i:-sharp|-flat|sharp|flat))\s*)?"
    r"((?i:major|minor|maj|min))\b"
)
# "A minor key" / "A major-key anthem" opening a sentence: the article again, not a key.
_ARTICLE_KEY_RE = re.compile(r"\s*(?:-\s*)?key\b", re.IGNORECASE)
_HALF_TIME_RE = re.compile(r"\bhalf[- ]time\b", re.IGNORECASE)
_DOUBLE_TIME_RE = re.compile(
    r"\bdouble[- ]time\b|\bdrum\s*(?:and|&|n|'n')\s*bass\b|\bdnb\b|\bd&b\b|\bjungle\b"
    r"|\bfootwork\b|\bjuke\b",
    re.IGNORECASE,
)
_DOUBLE_TIME_BPM = 158.0  # above this a single beat (< 0.38 s) is too short to read as a shot
# "80-90 BPM" / "80 to 90 bpm": a range, not a tempo to hold the beat tracker to. The lower
# bound must itself look like a tempo, so "2019 - 120 BPM" or "v1.2 - 128 bpm" still count.
_BPM_RANGE_PREFIX_RE = re.compile(r"(?<![\d.])\d{2,3}(?:\.\d+)?\s*(?:-|–|—|to)\s*$", re.IGNORECASE)
# A key setting as people write it: "A minor", "F#m", "Bbm", "Eb", "G", "C# min", "F sharp".
_KEY_SETTING_RE = re.compile(
    r"([A-G])\s*(#|b|♯|♭|-?sharp|-?flat)?\s*(major|minor|maj|min|m)?",
    re.IGNORECASE,
)


def parse_bpm(text: str) -> float | None:
    """A tempo stated in free text ("148 BPM"), or None (also for a range like "80-90 BPM")."""
    text = text or ""
    match = _BPM_RE.search(text)
    if not match:
        return None
    if _BPM_RANGE_PREFIX_RE.search(text[: match.start()]):
        return None
    value = float(match.group(1))
    return value if 40.0 <= value <= 260.0 else None


def parse_key(text: str) -> tuple[str, str] | None:
    """``(tonic, 'major'|'minor')`` stated in free text ("A minor", "key of F# major"), or None."""
    text = text or ""
    for match in _KEY_TEXT_RE.finditer(text):
        prefixed, letter, accidental_raw, mode_word = match.groups()
        if not prefixed and (
            letter == "a"  # "in a minor key": the article
            or (letter == "A" and not accidental_raw and _ARTICLE_KEY_RE.match(text, match.end()))
        ):
            continue
        accidental = (accidental_raw or "").strip().lower()
        tonic = letter.upper()
        if accidental in ("#", "♯", "-sharp", "sharp"):
            tonic += "#"
        elif accidental in ("b", "♭", "-flat", "flat"):
            tonic += "b"
        mode = "major" if mode_word.lower().startswith("maj") else "minor"
        return tonic, mode
    return None


def parse_key_setting(text: str) -> tuple[str, str] | None:
    """``music.key`` as written in config: also accepts "Am", "F#m", "Bb" or "G" (major).

    Stricter than ``parse_key``: the whole value must be a key, so shorthand is safe here while
    free style text still needs "A minor" (a bare "A" there is usually just a word).
    """
    match = _KEY_SETTING_RE.fullmatch(" ".join((text or "").split()))
    if not match:
        return None
    tonic = match.group(1).upper()
    accidental = (match.group(2) or "").lower().lstrip("-")
    if accidental in ("#", "♯", "sharp"):
        tonic += "#"
    elif accidental in ("b", "♭", "flat"):
        tonic += "b"
    mode_word = match.group(3) or ""
    # "m" alone is minor ("Am"); "M" is not used for major, so case does not matter.
    mode = "major" if not mode_word or mode_word.lower().startswith("maj") else "minor"
    return tonic, mode


def mentions_half_time(text: str) -> bool:
    return bool(_HALF_TIME_RE.search(text or ""))


def mentions_double_time(text: str) -> bool:
    return bool(_DOUBLE_TIME_RE.search(text or ""))


def is_double_time(tempo_bpm: float, style_text: str = "") -> bool:
    """True when the tracked beat runs at a double-time rate the picture should not follow.

    Drum & bass at 174 BPM or trap hi-hats at 166 put a beat every ~0.36 s; cuts still read best
    on the 0.72 s / 1.44 s pulse, so the visual beat counts two tracked beats. Applies above
    158 BPM, or above 120 BPM when the style names a double-time genre (a style that says
    "double-time" over an 83 BPM track is already on the readable pulse).
    """
    if not tempo_bpm or tempo_bpm <= 0:
        return False
    if tempo_bpm >= _DOUBLE_TIME_BPM:
        return True
    return tempo_bpm >= 120.0 and mentions_double_time(style_text)


_LEADING_NEG_DASH_RE = re.compile(r"^[-\u2010-\u2015\u2212]\s*")
_LEADING_NEG_WORD_RE = re.compile(r"^(?:no|avoid|without|exclude)\s+", re.IGNORECASE)


def strip_negated_style_clauses(style_text: str) -> str:
    """Drop negated/excluded style clauses (e.g. ``-trap``, ``-ballad``, ``avoid metal``)."""
    if not style_text:
        return ""
    clauses = [part.strip() for part in re.split(r"[,;\n]+", style_text) if part.strip()]
    if not clauses:
        return ""
    has_plain_positive = any(
        not _LEADING_NEG_DASH_RE.match(c) and not _LEADING_NEG_WORD_RE.match(c) for c in clauses
    )
    kept: list[str] = []
    for clause in clauses:
        if _LEADING_NEG_WORD_RE.match(clause):
            continue
        if _LEADING_NEG_DASH_RE.match(clause):
            if has_plain_positive:
                continue
            unbulleted = _LEADING_NEG_DASH_RE.sub("", clause, count=1).strip()
            if unbulleted and not _LEADING_NEG_WORD_RE.match(unbulleted):
                kept.append(unbulleted)
            continue
        kept.append(clause)
    return ", ".join(kept)


@dataclass(frozen=True)
class _StyleMatch:
    scores: dict[str, float]
    has_primary: bool
    texture_terms: dict[str, list[str]]


def _match_style(style_text: str) -> _StyleMatch:
    positive_style = strip_negated_style_clauses(style_text)
    if not positive_style:
        return _StyleMatch(scores={}, has_primary=False, texture_terms={})
    scores: dict[str, float] = {}
    primary_genres: set[str] = set()
    for genre, pattern in _STYLE_KEYWORDS.items():
        hits = len(pattern.findall(positive_style))
        if hits:
            scores[genre] = scores.get(genre, 0.0) + hits
            primary_genres.add(genre)
    texture_terms: dict[str, list[str]] = {}
    for genre, pattern in _STYLE_TEXTURE_KEYWORDS.items():
        matched: list[str] = []
        seen: set[str] = set()
        for match in pattern.finditer(positive_style):
            term = match.group(0).strip().lower()
            if term and term not in seen:
                seen.add(term)
                matched.append(term)
        if matched:
            scores[genre] = scores.get(genre, 0.0) + _TEXTURE_BONUS
            texture_terms[genre] = matched
    # A plain "pop" mention is weaker than any specific primary genre named next to it.
    if scores.get("pop") and len(primary_genres) > 1:
        scores["pop"] = min(scores["pop"], 0.5)
    # "<modifier> ballad" (power/rock/pop/piano ballad) is a ballad that may grow into rock
    # in its chorus (handled by per-section blending).
    if re.search(
        r"\b(?:power|rock|pop|piano|soul|folk|country|mandopop|cantopop|orchestral)\s+ballad\b",
        positive_style,
        re.IGNORECASE,
    ):
        scores["ballad"] = scores.get("ballad", 0.0) + 2
        primary_genres.add("ballad")
    return _StyleMatch(
        scores=scores,
        has_primary=bool(primary_genres),
        texture_terms=texture_terms,
    )


def _style_scores(style_text: str) -> dict[str, float]:
    return _match_style(style_text).scores


def _lyric_repetition(lyrics_text: str) -> float:
    """Share of sung lines that repeat another line (hooky dance-pop choruses score high)."""
    lines = [
        ln.strip().lower()
        for ln in lyrics_text.splitlines()
        if ln.strip() and not ln.strip().startswith(("[", "("))
    ]
    if len(lines) < 4:
        return 0.0
    counts = Counter(lines)
    return sum(c for c in counts.values() if c > 1) / len(lines)


def infer_genre(
    *,
    style_text: str = "",
    lyrics_text: str = "",
    tempo_bpm: float | None = None,
    mode: str | None = None,
    profile: TrackProfile | None = None,
    features: MusicalFeatures | None = None,
    override: str = "auto",
) -> GenreInference:
    """Decide the cutting genre: config override, then style keywords, then lyrics/tempo/key/mix."""
    if override != "auto":
        return GenreInference(
            genre=cast(GenreName, override),
            source="config",
            confidence=1.0,
            reasons=["music.genre"],
        )
    style_match = _match_style(style_text)
    if style_match.has_primary:
        ranked = sorted(style_match.scores.items(), key=lambda kv: -kv[1])
        style_best, style_score = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        named = ", ".join(g for g, _ in ranked)
        return GenreInference(
            genre=cast(GenreName, style_best),
            source="style",
            confidence=round(min(1.0, 0.6 + 0.4 * (style_score - runner_up) / style_score), 2),
            reasons=[f"style text names: {named}"],
        )

    bpm = tempo_bpm if tempo_bpm and math.isfinite(tempo_bpm) and tempo_bpm > 0 else None
    has_audio_evidence = any(item is not None for item in (bpm, mode, profile, features))

    scores: dict[str, float] = dict.fromkeys(GENRES, 0.0)
    # Use a softer pop baseline when ONLY style texture hints were given without audio analysis,
    # so style-only texture descriptions still resolve to the hinted genre without claiming 1.0
    # confidence or overriding real audio/lyric evidence.
    scores["pop"] = 0.2 if (style_match.texture_terms and not has_audio_evidence) else 1.0
    reasons: dict[str, list[str]] = {g: [] for g in GENRES}

    def _add(genre: str, amount: float, why: str) -> None:
        scores[genre] += amount
        reasons[genre].append(why)

    for genre, terms in style_match.texture_terms.items():
        _add(genre, _TEXTURE_BONUS, f"style texture hint: {', '.join(terms)}")

    perc = features.percussiveness if features else None
    dynamics = features.dynamic_range if features else None
    syllables = profile.syllables_per_second if profile else None
    repetition = _lyric_repetition(lyrics_text)
    tags = " ".join(re.findall(r"^\s*\[([^\]]+)\]", lyrics_text, re.MULTILINE)).lower()

    if profile and profile.rap_or_fast_vocal:
        _add("hiphop", 2.0, "rap / fast vocal delivery")
    if syllables is not None and syllables >= 3.5:
        _add("hiphop", 1.0, f"dense vocals ({syllables:.1f} syllables/s)")
    if profile and profile.drop_or_chop_heavy:
        _add("edm", 2.0, "instrumental drops / vocal chops")
    if "drop" in tags or "build" in tags:
        _add("edm", 1.0, "[Drop]/[Build] section tags")
    if profile and profile.extreme_vocals:
        _add("rock", 1.5, "screamed / distorted vocal cues")
    if "solo" in tags or "breakdown" in tags:
        _add("rock", 0.5, "[Solo]/[Breakdown] section tags")
    if bpm is not None:
        if bpm < 90:
            _add("ballad", 1.5, f"slow tempo ({bpm:.0f} BPM)")
        if 115 <= bpm <= 132 and perc in ("rhythmic", "percussive"):
            _add("dance_pop", 1.2, f"{bpm:.0f} BPM with a driving beat")
        if 120 <= bpm <= 150 and perc in ("rhythmic", "percussive") and dynamics == "flat":
            _add("edm", 1.0, f"{bpm:.0f} BPM, compressed four-on-the-floor dynamics")
        if bpm >= 100 and dynamics in ("dynamic", "cinematic") and perc != "ambient":
            _add("rock", 0.8, "loud-quiet dynamic contrast at a fast tempo")
    if perc in ("ambient", "melodic"):
        _add("ballad", 1.0, f"{perc} instrumentation")
    if syllables is not None and syllables < 2.2:
        _add("ballad", 0.5, f"sparse, held vocals ({syllables:.1f} syllables/s)")
    if repetition >= 0.45:
        _add("dance_pop", 0.8, f"highly repetitive hook lyrics ({repetition:.0%} repeated lines)")
    if mode == "minor" and bpm is not None and bpm < 95:
        _add("ballad", 0.4, "slow minor key")
    if mode == "major" and bpm is not None and bpm >= 110:
        _add("dance_pop", 0.3, "bright major key at dance tempo")

    scored: list[tuple[str, float]] = sorted(
        scores.items(), key=lambda kv: (-kv[1], GENRES.index(cast(GenreName, kv[0])))
    )
    (best, best_score), (_, second) = scored[0], scored[1]
    confidence = round(max(0.0, min(1.0, (best_score - second) / max(best_score, 1e-6))), 2)
    return GenreInference(
        genre=cast(GenreName, best),
        source="inferred",
        confidence=confidence,
        reasons=reasons[best] or ["no strong genre cues; balanced pop pacing"],
    )


def _lerp(a: object, b: object, w: float) -> object:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        value = a + (b - a) * w
        return round(value) if isinstance(a, int) and isinstance(b, int) else value
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) == 2:
        return tuple(x + (y - x) * w for x, y in zip(a, b))
    return b if w >= 0.5 else a


def blended_profile(genre: str, drive: float) -> GenreProfile:
    """The base genre's profile for one section, blended by how hard the beat drives (0-1)."""
    calm_name, drive_name = _BLEND_PAIRS.get(genre, (genre, genre))
    calm, full = PROFILES[calm_name], PROFILES[drive_name]
    if calm_name == drive_name:
        return PROFILES[genre]
    w = max(0.0, min(1.0, drive))
    values: dict[str, Any] = {
        f.name: _lerp(getattr(calm, f.name), getattr(full, f.name), w) for f in fields(calm)
    }
    values["name"] = f"{calm_name}->{drive_name}@{w:.2f}"
    # Genre-defining behaviors stay with the base genre whatever the blend.
    base = PROFILES[genre]
    values["anchor_signals"] = base.anchor_signals
    values["phrase_beats"] = base.phrase_beats
    values["rising"] = base.rising
    values["drop_transition"] = base.drop_transition
    values["lipsync_verse_min_share"] = base.lipsync_verse_min_share
    values["lipsync_max_share_floor"] = base.lipsync_max_share_floor
    values["word_snap_max_beat_fraction"] = base.word_snap_max_beat_fraction
    return replace(calm, **values)


def profile_for(genre: str | None) -> GenreProfile:
    return PROFILES.get(genre or "pop", PROFILES["pop"])


def resolve_genre_name(analysis: Any, override: str = "auto") -> str:
    """Resolve the active cutting genre from explicit override, ``analysis.genre``, or ``'pop'``."""
    cleaned = (override or "").strip().lower()
    if cleaned and cleaned != "auto":
        return cleaned if cleaned in PROFILES else "pop"
    inferred = getattr(getattr(analysis, "genre", None), "genre", None)
    if isinstance(inferred, str) and inferred.lower() in PROFILES:
        return inferred.lower()
    return "pop"


def floor_range(genre: str) -> float:
    """The shortest readability floor any section of ``genre`` can blend down to."""
    pair = _BLEND_PAIRS.get(genre, (genre, genre))
    return min(
        min(PROFILES[name].floor_seconds, PROFILES[name].rising_floor_seconds) for name in pair
    )


@dataclass(frozen=True)
class GenreDirectingSpec:
    """Genre-authentic directing, camera, performance, and lighting grammar for planning."""

    genre: str
    visual_ethos: str
    camera_language: str
    performance_energy: str
    lighting_and_texture: str
    lipsync_delivery: str
    editing_rhythm: str


DIRECTING_SPECS: dict[str, GenreDirectingSpec] = {
    "hiphop": GenreDirectingSpec(
        genre="hiphop",
        visual_ethos=(
            "Performance-forward presence, charisma, rhythmic command, and authentic cultural "
            "grounding (neighborhood, street, stage, or bold stylized auteur world) rather than "
            "passive theater or quiet stage-play staging."
        ),
        camera_language=(
            "Low-angle power framing looking slightly up at the artist, wide-angle proximity, "
            "kinetic handheld bounce or weighted tracking push-ins on hard bars and punchlines, "
            "and forward-walking camera retreats; avoid passive locked-off tripods on active "
            "verses and hooks."
        ),
        performance_energy=(
            "Assertive, physically alive performance: sharp rhythmic head nods on the backbeat, "
            "leaning into the lens on emphatic lines, pacing or striding with command, shoulder "
            "groove, and expressive waist-level arm cadence on wide/medium shots while keeping "
            "hands relaxed at the sides out of frame on tight vocal close-ups. Never stage "
            "energetic rap sections as motionless standing or quiet exhaling."
        ),
        lighting_and_texture=(
            "High-contrast chiaroscuro with crisp rim highlights and gritty 16mm/35mm grain for "
            "grounded tracks, or moody haze with saturated practical/neon accents and beat-timed "
            "flash hits for modern club/trap energy."
        ),
        lipsync_delivery=(
            "Direct-to-lens rap/vocal performance with sharp rhythmic head bounce on the pulse, "
            "assertive brow and jaw engagement, leaning toward the lens on emphatic lines, and "
            "grounded shoulders with hands relaxed at the sides out of frame rather than stiff "
            "spoken recitation."
        ),
        editing_rhythm=(
            "Cut tightly on kick/snare/808 hits, drum mutes, and bar ends; keep performance energy "
            "dominant across verses and hooks with dynamic scale shifts and motion match-cuts."
        ),
    ),
    "rock": GenreDirectingSpec(
        genre="rock",
        visual_ethos=(
            "Raw live physical energy, urgency, rebellion, and tactile grit (live spaces, "
            "garages, corridors, urban/suburban motion) driven by kinetic momentum."
        ),
        camera_language=(
            "Kinetic handheld inertia with organic bounce, low-angle hero framing on performers, "
            "energetic push-ins and lateral tracking on choruses and crashes, and occasional "
            "angled dynamism on intense peaks; avoid passive static holds during driving sections."
        ),
        performance_energy=(
            "High-energy physical movement: striding, running, leaning forward into instruments "
            "or the lens, energetic torso/head motion on strong rhythmic accents, and active "
            "narrative action beats rather than sitting still or passively glancing around."
        ),
        lighting_and_texture=(
            "High-contrast natural, practical, or raw backlit stage lighting with tactile film "
            "grain, atmospheric dust/haze, and dramatic shadow separation."
        ),
        lipsync_delivery=(
            "Passionate live-vocal performance with wide open-vowel jaw movement on belted chorus "
            "notes, visible breath and chest lift, knitted brows, leaning into the lens, and "
            "energetic head and shoulder motion on strong rhythmic accents."
        ),
        editing_rhythm=(
            "Snap cuts to snare hits, drum fills, and cymbal crashes; build from gritty verse "
            "momentum into punchy, fast-cutting choruses."
        ),
    ),
    "pop": GenreDirectingSpec(
        genre="pop",
        visual_ethos=(
            "Star-centric visual storytelling, bold curated concept/era identity, clean visual "
            "hooks, and clear set/wardrobe escalation from verse to chorus."
        ),
        camera_language=(
            "Polished gimbal/dolly tracking, expressive close-ups and medium-close star framing, "
            "smooth lateral glides and lifting arcs in choruses, with motivated movement that "
            "tracks the beat."
        ),
        performance_energy=(
            "Confident, expressive physical presence with purposeful blocking, rhythmic shoulder "
            "and torso groove in hooks, and clear visual action rather than static posing."
        ),
        lighting_and_texture=(
            "Clean, flattering key light keeping facial expression readable, cohesive 2-3 hue era "
            "palette, crisp specular depth, and polished cinematic contrast."
        ),
        lipsync_delivery=(
            "Charismatic musical singing with expressive open-vowel phrasing, deep breath intake, "
            "engaged eyes and brows that warm or intensify with the melody, and fluid head and "
            "shoulder musicality on the beat."
        ),
        editing_rhythm=(
            "Snappy structural cuts locked to bar phrases and chorus lifts, escalating cut energy "
            "on hooks while letting narrative payoffs register clearly."
        ),
    ),
    "dance_pop": GenreDirectingSpec(
        genre="dance_pop",
        visual_ethos=(
            "Kinetic glamour, precision choreography, club/stage spectacle, and vibrant shifting "
            "color worlds synchronized to the groove."
        ),
        camera_language=(
            "Wide and medium framing that showcases full-body choreography, low-angle hero "
            "framing during dance breaks, and sleek synchronized dolly glides or rhythmic push-ins."
        ),
        performance_energy=(
            "Continuous rhythmic choreography, beat-locked turns, crisp shoulder/hip groove, and "
            "synchronized group movement; keep full-body motion active throughout hooks."
        ),
        lighting_and_texture=(
            "Vibrant, high-energy practical/club lighting with crisp specular reflections, "
            "bold color contrast between verses and choruses, and clean optical sparkle."
        ),
        lipsync_delivery=(
            "Upbeat, rhythm-locked vocal performance with bright open-vowel singing, lively eye "
            "and brow expression, and continuous beat-synced shoulder and head groove."
        ),
        editing_rhythm=(
            "Tightly beat-matched cuts that switch angles cleanly on movement completions without "
            "chopping mid-choreography phrase."
        ),
    ),
    "edm": GenreDirectingSpec(
        genre="edm",
        visual_ethos=(
            "Immersive tension-and-release spectacle, collective kinetic euphoria, bold geometric "
            "light architecture, and surreal atmospheric scale."
        ),
        camera_language=(
            "Sweeping wide reveals, accelerating push-ins through risers and build-ups, and "
            "fluid gliding or soaring camera release when the drop hits."
        ),
        performance_energy=(
            "Hypnotic rhythmic movement, kinetic silhouette/dancer motion, pulsing crowd or "
            "environmental energy rising and releasing in waves."
        ),
        lighting_and_texture=(
            "Deep dark voids pierced by sharp practical beams, volumetric haze, pulsing neon "
            "color shifts, and dramatic high-contrast flash/strobe accents on drops."
        ),
        lipsync_delivery=(
            "Soaring, emotive vocal delivery with open-vowel sustained phrasing, lifted chin on "
            "climactic notes, eyes briefly closing on soaring hooks, and rhythmic body sway."
        ),
        editing_rhythm=(
            "Mirror build-up tension with accelerating cuts into the drop, releasing into bold "
            "wide motion or rhythmic pulse on 16-beat macro phrases."
        ),
    ),
    "ballad": GenreDirectingSpec(
        genre="ballad",
        visual_ethos=(
            "Intimate emotional vulnerability, lyrical storytelling, quiet tactile spaces, and "
            "room for melody and silence to breathe."
        ),
        camera_language=(
            "Measured slow dolly push-ins, gentle steady handheld, expressive close-ups on eyes "
            "and hands, and deliberate framing holds that let emotion linger."
        ),
        performance_energy=(
            "Grounded, deeply felt acting: visible breath, subtle weight shifts, tactile prop "
            "interactions, and gradual emotional builds into the chorus swell."
        ),
        lighting_and_texture=(
            "Soft directional window or practical tungsten key light, gentle chiaroscuro rim "
            "separation, and warm nostalgic or cool melancholic 35mm texture."
        ),
        lipsync_delivery=(
            "Intimate, deeply felt vocal performance: visible chest breath before each line, "
            "soft open-vowel phrasing, chin lifting gently on sustained notes, eyes fluttering "
            "or half-closing on heartfelt peaks rather than staring neutrally."
        ),
        editing_rhythm=(
            "Unhurried, breath-aligned phrasing with longer holds on verses and bridges, letting "
            "sung lines complete naturally before cutting."
        ),
    ),
}

_SUBGENRE_MODIFIERS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "pop-punk",
        re.compile(r"\b(?:pop[\s-]*punk|skate\s+punk|punk|emo)\b", re.IGNORECASE),
        "Sub-genre cue (pop-punk/punk): inject rebellious youth energy, fast kinetic physicality "
        "(running, climbing, jumping, leaning into the lens), lively handheld inertia, and punchy "
        "energetic staging—never slow melancholy stillness.",
    ),
    (
        "boom-bap",
        re.compile(
            r"\b(?:boom[\s-]*bap|conscious\s+(?:rap|hip[\s-]*hop)|old[\s-]*school\s+hip[\s-]*hop)\b",
            re.IGNORECASE,
        ),
        "Sub-genre cue (boom-bap/conscious rap): ground in gritty archival 16mm/35mm texture and "
        "authentic street/community presence while keeping assertive low-angle camera movement, "
        "rhythmic head nods, and commanding hand cadence active throughout.",
    ),
    (
        "trap-drill",
        re.compile(r"\b(?:trap|drill|phonk|club\s+rap|grime)\b", re.IGNORECASE),
        "Sub-genre cue (trap/drill): lean into nocturnal dark haze, sharp practical/neon contrast, "
        "low wide-angle proximity, aggressive punch-ins on 808 hits, and restless handheld energy.",
    ),
    (
        "dark-techno-industrial",
        re.compile(
            r"\b(?:dark\s+techno|hard\s+edm|tech[\s-]*house|slap\s+house|industrial|"
            r"doom\s+minimalism|minimal\s+house|brazilian\s+bass)\b",
            re.IGNORECASE,
        ),
        "Sub-genre cue (dark techno/industrial/tech-house): stage brutalist concrete or "
        "underground warehouse grit, stark cold strobe or laser shafts cutting through haze, "
        "relentless mechanical tracking, and razor-sharp percussive cuts.",
    ),
    (
        "eurodance-bubblegum",
        re.compile(
            r"\b(?:eurodance|bubblegum|high[\s-]*nrg|happy\s+hardcore|90s\s+teen\s+pop|"
            r"boy\s+band)\b",
            re.IGNORECASE,
        ),
        "Sub-genre cue (eurodance/bubblegum pop): embrace hyper-saturated primary or pastel "
        "pop-art color blocking, bright high-key glossy lighting, bouncy wide-angle dolly motion, "
        "and playful, exuberant high-energy performance.",
    ),
    (
        "tropical-house",
        re.compile(r"\b(?:tropical\s+(?:house|pop))\b", re.IGNORECASE),
        "Sub-genre cue (tropical house): favor sun-drenched golden-hour open-air light, warm "
        "optical lens flares, bright turquoise/pastel tones, breezy flowing Steadicam tracking "
        "glides, and relaxed buoyant movement.",
    ),
    (
        "disco-funk",
        re.compile(
            r"\b(?:disco|nu[\s-]*disco|italo[\s-]*disco|french[\s-]*(?:touch\s+)?house|funk)\b",
            re.IGNORECASE,
        ),
        "Sub-genre cue (disco/nu-disco/funk): use mirror-ball specular flares, warm amber and "
        "magenta retro-glamour lighting, fluid circular dancefloor tracking glides, and confident "
        "funk groove and struts.",
    ),
    (
        "latin-reggaeton-salsa",
        re.compile(
            r"\b(?:latin|reggaeton|dembow|salsa|son\s+montuno|guaracha|bachata|cumbia|"
            r"mambo|merengue)\b",
            re.IGNORECASE,
        ),
        "Sub-genre cue (Latin/reggaeton/salsa): pair vibrant warm golden/amber or high-contrast "
        "club neon lighting with energetic low-angle gimbal push-ins locked to dembow/clave hits "
        "(or sweeping circular dancefloor glides for salsa) and rhythmic hip/shoulder groove.",
    ),
    (
        "afrobeats-dancehall",
        re.compile(r"\b(?:afrobeats?|amapiano|dancehall|reggae)\b", re.IGNORECASE),
        "Sub-genre cue (Afrobeats/dancehall): celebrate rich golden-hour or vibrant night-party "
        "color with warm skin rim-lighting, joyful collective energy, fluid dancing camera "
        "tracking moving with the percussion pocket, and expressive rhythmic body isolation.",
    ),
    (
        "kpop-asian-pop",
        re.compile(
            r"\b(?:k[\s-]*pop|mandopop|j[\s-]*pop|c[\s-]*pop|cantopop|asian\s+fusion|"
            r"girl\s+group)\b",
            re.IGNORECASE,
        ),
        "Sub-genre cue (K-pop/Mandopop/Asian pop): combine high-fashion color-blocked multi-set "
        "production with crisp beat-locked choreography framing and snap push-ins on dance hooks "
        "(or sweeping emotional widescreen drama on lyrical sections).",
    ),
    (
        "jazz-speakeasy-blues",
        re.compile(r"\b(?:jazz|speakeasy|lounge|swing|blues|big\s+band)\b", re.IGNORECASE),
        "Sub-genre cue (jazz/speakeasy/blues): stage smoky noir chiaroscuro with warm amber "
        "tungsten and gleaming brass highlights, silky unhurried tracking glides, intimate "
        "close-ups on instruments and expressions, and classic lounge atmosphere.",
    ),
    (
        "opera-theatrical",
        re.compile(
            r"\b(?:opera|operatic|aria|classical|baroque|chamber\s+pop|"
            r"theatrical\s+(?:opera|aria|musical|stage))\b",
            re.IGNORECASE,
        ),
        "Sub-genre cue (opera/theatrical): stage monumental architectural or proscenium grandeur, "
        "dramatic directional chiaroscuro lighting, sweeping slow crane/tracking arcs, and "
        "commanding full-voiced theatrical physicality.",
    ),
    (
        "vocal-trance-prog",
        re.compile(
            r"\b(?:trance|progressive\s+house|piano\s+house|big[\s-]*room|supersaw)\b",
            re.IGNORECASE,
        ),
        "Sub-genre cue (trance/progressive house): contrast sparse atmospheric verses and solitary "
        "forward momentum against soaring wide-angle/aerial kinetic release, radiant light rays, "
        "and sweeping gliding camera travel when the drop opens.",
    ),
    (
        "dark-synth-pop",
        re.compile(
            r"\b(?:dark\s+(?:pop|electro[\s-]*pop|synth[\s-]*pop)|synth[\s-]*pop|electropop|"
            r"bedroom\s+pop|dream\s+pop|alt[\s-]*pop)\b",
            re.IGNORECASE,
        ),
        "Sub-genre cue (dark/synth-pop): use moody nocturnal cobalt/neon shadow play, icy "
        "specular reflections, intimate atmospheric close-ups alternating with sleek architectural "
        "wide frames, and hypnotic controlled tension.",
    ),
    (
        "rnb-soul",
        re.compile(r"\b(?:r&b|rnb|neo[\s-]*soul|soul|slow\s+jam|gospel)\b", re.IGNORECASE),
        "Sub-genre cue (R&B/soul): pair velvet practical lighting and fluid smooth dolly/gimbal "
        "glides with deeply expressive vocal phrasing, warm head sway, and soulful eye engagement.",
    ),
    (
        "acoustic-folk",
        re.compile(
            r"(?<!horror-)(?<!horror )(?<!dark-)(?<!dark )\bfolk\b|"
            r"\b(?:acoustic|singer[\s-]*songwriter|country|western|americana|bluegrass)\b",
            re.IGNORECASE,
        ),
        "Sub-genre cue (acoustic/folk/country): favor warm natural or golden-hour practical light, "
        "open-road or lived-in environmental storytelling, grounded organic camera drift, and "
        "sincere human physicality.",
    ),
)


def directing_for(genre: str | None, style_text: str = "") -> GenreDirectingSpec:
    """Return the ``GenreDirectingSpec`` for ``genre`` (inferring from ``style_text`` if needed)."""
    key = (genre or "").strip().lower()
    if key not in DIRECTING_SPECS:
        positive = strip_negated_style_clauses(style_text)
        inferred = infer_genre(style_text=positive).genre if positive else "pop"
        key = inferred if inferred in DIRECTING_SPECS else "pop"
    return DIRECTING_SPECS[key]


def format_directing_brief(
    genre: str | None,
    style_text: str = "",
    *,
    compact: bool = False,
) -> str:
    """Format genre-authentic directing guidance for Visual Bible or shot-batch LLM prompts."""
    positive_style = strip_negated_style_clauses(style_text)
    spec = directing_for(genre, positive_style)
    modifiers = [
        note
        for _, pat, note in _SUBGENRE_MODIFIERS
        if positive_style and pat.search(positive_style)
    ]
    if compact:
        lines = [
            f"Genre ({spec.genre}) camera: {spec.camera_language}",
            f"Genre ({spec.genre}) action & performance: {spec.performance_energy}",
            f"Genre ({spec.genre}) vocal delivery: {spec.lipsync_delivery}",
        ]
        lines.extend(modifiers[:1])
        return "\n".join(lines)
    lines = [
        f"Canonical genre: {spec.genre}",
        f"- Visual ethos: {spec.visual_ethos}",
        f"- Camera language: {spec.camera_language}",
        f"- Performance & action energy: {spec.performance_energy}",
        f"- Lighting & texture: {spec.lighting_and_texture}",
        f"- Vocal / lip-sync delivery: {spec.lipsync_delivery}",
        f"- Editing rhythm: {spec.editing_rhythm}",
    ]
    for note in modifiers[:2]:
        lines.append(f"- {note}")
    return "\n".join(lines)
