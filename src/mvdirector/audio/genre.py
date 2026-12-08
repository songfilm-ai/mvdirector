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
        r"\b(?:edm|trance|techno|house|dubstep|drum (?:and|&|n) bass|dnb|hardstyle|big room|"
        r"rave|electro|future bass|bass music|breakbeat|garage)\b",
        re.IGNORECASE,
    ),
    "rock": re.compile(
        r"\b(?:rock|metal|metalcore|punk|grunge|emo|hardcore|post[- ]punk|shoegaze|"
        r"power chords?|distorted guitars?|guitar solo)\b",
        re.IGNORECASE,
    ),
    "ballad": re.compile(
        r"\b(?:ballad|lullaby|singer[- ]songwriter|folk|slow jam|torch song|"
        r"lo[- ]?fi|bossa)\b",
        re.IGNORECASE,
    ),
    "dance_pop": re.compile(
        r"\b(?:dance[- ]?pop|synth[- ]?pop|electropop|k[- ]?pop|j[- ]?pop|disco|eurodance|"
        r"nu[- ]disco|club|four[- ]on[- ]the[- ]floor|dance)\b",
        re.IGNORECASE,
    ),
    "pop": re.compile(r"\b(?:pop|indie pop|bedroom pop|power pop)\b", re.IGNORECASE),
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


def _style_scores(style_text: str) -> dict[str, float]:
    scores: dict[str, float] = {}
    primary_genres: set[str] = set()
    for genre, pattern in _STYLE_KEYWORDS.items():
        hits = len(pattern.findall(style_text))
        if hits:
            scores[genre] = scores.get(genre, 0.0) + hits
            primary_genres.add(genre)
    for genre, pattern in _STYLE_TEXTURE_KEYWORDS.items():
        if pattern.search(style_text):
            scores[genre] = scores.get(genre, 0.0) + _TEXTURE_BONUS
    # A plain "pop" mention is weaker than any specific primary genre named next to it.
    if scores.get("pop") and len(primary_genres) > 1:
        scores["pop"] = min(scores["pop"], 0.5)
    # "<modifier> ballad" (power/rock/pop/piano ballad) is a ballad that may grow into rock
    # in its chorus (handled by per-section blending).
    if re.search(
        r"\b(?:power|rock|pop|piano|soul|folk|country|mandopop|cantopop|orchestral)\s+ballad\b",
        style_text,
        re.IGNORECASE,
    ):
        scores["ballad"] = scores.get("ballad", 0.0) + 2
    return scores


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
    style_scores = _style_scores(style_text)
    if style_scores:
        ranked = sorted(style_scores.items(), key=lambda kv: -kv[1])
        style_best, style_score = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        named = ", ".join(g for g, _ in ranked)
        return GenreInference(
            genre=cast(GenreName, style_best),
            source="style",
            confidence=round(min(1.0, 0.6 + 0.4 * (style_score - runner_up) / style_score), 2),
            reasons=[f"style text names: {named}"],
        )

    scores: dict[str, float] = dict.fromkeys(GENRES, 0.0)
    scores["pop"] = 1.0
    reasons: dict[str, list[str]] = {g: [] for g in GENRES}

    def _add(genre: str, amount: float, why: str) -> None:
        scores[genre] += amount
        reasons[genre].append(why)

    bpm = tempo_bpm if tempo_bpm and tempo_bpm > 0 else None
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
