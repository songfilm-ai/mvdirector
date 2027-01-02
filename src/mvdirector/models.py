# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Data models persisted to disk: the audio analysis and the shot manifest.

The manifest is the single source of truth for a project. Every stage reads it,
does its work and writes it back, so each stage can be re-run on its own.
All paths stored here are relative to the project root so a project folder can
be moved between machines.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import unicodedata
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from mvdirector.compat.legacy import PromptProfile as PromptProfile  # deprecated re-export
from mvdirector.errors import UnknownIdError
from mvdirector.timebase import (
    nominal_fps,
    normalize_fps_rational,
    parse_fps_rational,
    resolve_frame_rate,
)

ANALYSIS_SCHEMA_VERSION = 1
MANIFEST_SCHEMA_VERSION = 2
APPROVAL_SCHEMA_VERSION = 1
SUPPORTED_MANIFEST_SCHEMA_VERSIONS: tuple[int, ...] = (1, 2)
log = logging.getLogger(__name__)
DEFAULT_OPENING_SECONDS = 8.0
DEFAULT_MAX_SIMULTANEOUS_MEMBERS = 5
MAX_SIMULTANEOUS_MEMBERS = 7
WIDE_ENSEMBLE_MIN_MEMBERS = 6
WIDE_ENSEMBLE_STILL_SIZE: tuple[int, int] = (1536, 864)
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*\Z")
_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}\Z")
_ANCHOR_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+\Z")
_MAX_RULE_CHARS = 240
_MAX_RULE_ITEMS = 64

PROMPT_CUE_MAX_CHARS = 240


def sanitize_prompt_text(value: str, *, max_chars: int = _MAX_RULE_CHARS) -> str:
    """Strip control/format characters, normalize whitespace, and bound length."""
    chars: list[str] = []
    for ch in value:
        cat = unicodedata.category(ch)
        if cat == "Cc":
            chars.append(" ")
        elif cat == "Cf":
            continue
        else:
            chars.append(ch)
    cleaned = " ".join("".join(chars).split())
    if max_chars > 0 and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
    return cleaned


_SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)")
_DANGLING_TAIL_WORDS = frozenset(
    {
        "a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "with", "from", "into",
        "onto", "and", "or", "but", "as", "his", "her", "their", "its", "our", "my", "your",
        "while", "that", "which", "who",
    }
)  # fmt: skip


def bound_prose(text: str, max_chars: int) -> str:
    """Sanitize ``text`` and bound it to ``max_chars`` without cutting mid-word or mid-clause.

    Prefers the last complete sentence that fits (when it keeps at least half the budget);
    otherwise cuts at a word boundary, drops dangling function words, and closes the sentence.
    """
    cleaned = sanitize_prompt_text(text or "", max_chars=0)
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[: max_chars + 1]
    ends = [m.end() for m in _SENTENCE_END_RE.finditer(window) if m.end() <= max_chars]
    if ends and ends[-1] >= max_chars // 2:
        return cleaned[: ends[-1]].rstrip()
    cut = max_chars - 1  # leave room for the closing period
    words = cleaned[:cut].split(" ")
    if cleaned[cut] != " ":
        words = words[:-1]  # drop the partially cut word
    while words and words[-1].strip(",;:—–-").lower() in _DANGLING_TAIL_WORDS:
        words.pop()
    out = " ".join(words).rstrip(" ,;:—–-")
    if not out:
        return ""
    return out if out.endswith((".", "!", "?")) else f"{out}."


def validate_prompt_cue(value: str | None) -> str | None:
    """Sanitize an optional free-text prompt cue; blank cues become ``None``."""
    if value is None:
        return None
    cleaned = sanitize_prompt_text(value, max_chars=PROMPT_CUE_MAX_CHARS)
    return cleaned or None


def apply_legacy_prompt_profile(data: Any, where: str, *, still_key: str, motion_key: str) -> Any:
    """Translate a deprecated ``prompt_profile`` key into explicit prompt cues.

    Explicit cue keys always win. Unknown names are rejected, as before.
    """
    if not isinstance(data, Mapping) or "prompt_profile" not in data:
        return data
    from mvdirector.compat import legacy

    cleaned = dict(data)
    raw = cleaned.pop("prompt_profile")
    # Accept exactly what 1.2 accepted (no null, no surrounding whitespace) so a project.yaml
    # that loads here also loads on earlier 1.x releases.
    if not isinstance(raw, str):
        raise ValueError(f"{where}.prompt_profile must be a string.")
    still_cue, motion_cue = legacy.prompt_profile_cues(raw, where=where)
    if still_cue is not None and cleaned.get(still_key) is None:
        cleaned[still_key] = still_cue
    if motion_cue is not None and cleaned.get(motion_key) is None:
        cleaned[motion_key] = motion_cue
    return cleaned


def sanitize_rule_list(
    raw: Any,
    *,
    field_name: str = "rules",
    max_items: int = _MAX_RULE_ITEMS,
    max_chars: int = _MAX_RULE_CHARS,
) -> list[str]:
    """Validate and sanitize a list of short prompt rules or bans."""
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of strings.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise ValueError(f"{field_name} entries must be strings.")
        norm = sanitize_prompt_text(item, max_chars=max_chars)
        if not norm:
            continue
        key = norm.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(norm)
            if len(cleaned) >= max_items:
                break
    return cleaned


def validate_relative_asset_path(value: str | None, label: str = "path") -> str | None:
    """Reject control characters, absolute paths, and parent-directory traversal."""
    if value is None:
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"Invalid {label}: must not contain control characters.")
    cleaned = value.strip()
    if not cleaned:
        return None
    normalized = cleaned.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    if (
        normalized.startswith("/")
        or (parts and ":" in parts[0])
        or any(part == ".." for part in parts)
    ):
        raise ValueError(
            f"Invalid {label} {value!r}: must be a relative path inside the project folder."
        )
    return cleaned


def ascii_fold(value: str) -> str:
    """Fold Latin diacritics to ASCII (e.g. 'José' -> 'Jose') via NFKD decomposition."""
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKD", value)
        if not unicodedata.category(ch).startswith("M")
    )


def validate_safe_id(value: str, label: str = "id") -> str:
    """Reject identifiers that could traverse paths or inject delimiters."""
    if not SAFE_ID.match(value):
        raise ValueError(
            f"Invalid {label} {value!r}: must contain only letters, digits, '_' or '-'."
        )
    return value


def validate_anchor_asset_id(value: str, label: str = "anchor asset id") -> str:
    """Validate a logical anchor asset id or safe project-relative anchor path."""
    if not isinstance(value, str):
        raise ValueError(f"Invalid {label}: expected a string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"Invalid {label}: must not contain control characters.")
    if not value.strip():
        raise ValueError(f"Invalid {label}: must not be empty.")
    if "\\" in value:
        raise ValueError(
            f"Invalid {label} {value!r}: backslashes are not allowed; use '/' separators."
        )
    if "/" in value:
        cleaned = validate_relative_asset_path(value, label)
        if cleaned is None:
            raise ValueError(f"Invalid {label}: must not be empty.")
        parts = [part for part in cleaned.split("/") if part]
        if not parts or any(
            part in {".", ".."} or not _ANCHOR_SEGMENT_RE.match(part) for part in parts
        ):
            raise ValueError(
                f"Invalid {label} {value!r}: path segments must contain only "
                "letters, digits, '.', '_' or '-'."
            )
        return cleaned
    return validate_safe_id(value, label)


_EXCLUSION_CONJUNCTIONS = frozenset({"and", "or", "&"})


def _split_exclusion_parts(normalized_lower: str) -> list[str]:
    """Split a whitespace-normalized lowercase exclusion phrase on interior conjunctions."""
    tokens = normalized_lower.split()
    parts: list[str] = []
    current: list[str] = []
    last_idx = len(tokens) - 1
    for idx, tok in enumerate(tokens):
        if (
            tok in _EXCLUSION_CONJUNCTIONS
            and current
            and current[-1] not in _EXCLUSION_CONJUNCTIONS
            and idx < last_idx
            and tokens[idx + 1] not in _EXCLUSION_CONJUNCTIONS
        ):
            parts.append(" ".join(current))
            current = []
        else:
            current.append(tok)
    if current:
        parts.append(" ".join(current))
    return parts


def dedupe_exclusions(
    items: Sequence[str],
    *,
    core_fn: Any = None,
) -> list[str]:
    """Deduplicate exclusion phrases and drop compound entries whose parts already appear.

    Example: ``["cash and jewelry", "cash", "jewelry"]`` -> ``["cash", "jewelry"]``.
    """
    normalized: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in items:
        norm = " ".join(raw.split())
        if not norm:
            continue
        core = core_fn(norm) if core_fn is not None else norm
        key = " ".join(str(core).split()).casefold()
        if not key or key in seen:
            continue
        seen.add(key)
        normalized.append((norm, key))

    atomic_keys: set[str] = {key for _, key in normalized if len(_split_exclusion_parts(key)) == 1}
    if not atomic_keys:
        return [norm for norm, _ in normalized]

    out: list[str] = []
    for norm, key in normalized:
        parts = _split_exclusion_parts(key)
        if len(parts) >= 2:
            part_keys = [
                " ".join(str(core_fn(p) if core_fn is not None else p).split()).casefold()
                for p in parts
            ]
            if part_keys and all(pk in atomic_keys for pk in part_keys):
                continue
        out.append(norm)
    return out


def normalize_exclusions(raw: Any) -> list[str]:
    """Normalize a string or sequence of exclusion items into deduplicated phrases."""
    if raw is None:
        return []
    if isinstance(raw, str):
        items: Sequence[str] = re.split(r"[,;\n]+", raw)
    elif isinstance(raw, (list, tuple, set, frozenset)):
        items = list(raw)
    else:
        raise ValueError("exclusions must be a string or list of strings.")
    raw_strings: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise ValueError("exclusions entries must be strings.")
        raw_strings.append(item)
    return dedupe_exclusions(raw_strings)


def accept_do_not_show_alias(data: Any) -> Any:
    """Fold ``do_not_show`` alias into ``exclusions`` before strict extra='forbid' validation."""
    if not isinstance(data, dict) or "do_not_show" not in data:
        return data
    updated = dict(data)
    alias_val = updated.pop("do_not_show")
    base_val = updated.get("exclusions")
    updated["exclusions"] = normalize_exclusions(
        [*normalize_exclusions(base_val), *normalize_exclusions(alias_val)]
    )
    return updated


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StrictModel(BaseModel):
    """Base for persisted models: unknown fields are errors, not silently dropped.

    ``allow_inf_nan=False`` rejects ``NaN`` / ``Infinity`` in *every* float field. A hand-edited
    (or LLM-written) ``manifest.json`` carrying ``1e400`` used to load fine and then blow up deep
    in assembly with a bare ``OverflowError: cannot convert float infinity to integer``; a
    non-finite number now fails validation at the edge, with the field named.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ProjectMode(str, Enum):
    STANDARD = "standard"
    MIX = "mix"


class VideoStyle(str, Enum):
    """Direction style for standard-mode music videos."""

    LIPSYNC = "lipsync"
    NARRATIVE = "narrative"
    VISUAL = "visual"


# --------------------------------------------------------------------------- analysis


def _reject_bool_number(value: Any, info: ValidationInfo) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{info.field_name} must be a number, not a boolean.")
    return value


def _reject_non_bool(value: Any, info: ValidationInfo) -> Any:
    if not isinstance(value, bool):
        raise ValueError(f"{info.field_name} must be a boolean.")
    return value


def _strip_nonempty_str(value: str, info: ValidationInfo) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{info.field_name} must not be blank.")
    return cleaned


class TimeSpan(StrictModel):
    start: float
    end: float

    @field_validator("start", "end", mode="before")
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def overlap(self, start: float, end: float) -> float:
        """Seconds shared between this span and [start, end]."""
        return max(0.0, min(self.end, end) - max(self.start, start))


def merge_time_spans(spans: Sequence[TimeSpan]) -> list[TimeSpan]:
    """Return sorted, non-overlapping positive-duration ``TimeSpan`` intervals."""
    valid = sorted((sp for sp in spans if sp.end > sp.start), key=lambda sp: (sp.start, sp.end))
    if not valid:
        return []
    merged: list[TimeSpan] = [valid[0]]
    for sp in valid[1:]:
        prev = merged[-1]
        if sp.start <= prev.end:
            if sp.end > prev.end:
                merged[-1] = TimeSpan(start=prev.start, end=sp.end)
        else:
            merged.append(sp)
    return merged


BOTH_VOICES = "both"


class VocalTurn(TimeSpan):
    """A contiguous vocal phrase attributed to one acoustic voice cluster or simultaneous duet."""

    voice: str = Field(
        description=(
            "Acoustic voice id ('voice_1', 'voice_2', ordered low-to-high pitch, or 'both' "
            "when multiple voices sing simultaneously)."
        )
    )
    median_f0_hz: float | None = Field(
        default=None, description="Median fundamental frequency in Hz across voiced frames."
    )

    @field_validator("voice")
    @classmethod
    def _check_voice(cls, value: str) -> str:
        return validate_safe_id(value, "voice id")


class LyricLine(StrictModel):
    text: str
    section: str | None = None
    start: float | None = None
    end: float | None = None
    # "aligned" = from word timestamps, "manual" = user section override, "estimated" = spread.
    timing_source: Literal["aligned", "estimated", "manual", "none"] = "none"


class AudioCues(StrictModel):
    """Structural energy landmarks detected from audio (no lyrics required).

    Credits & Attribution:
        Composite energy/onset/brightness landmark detection ported from
        ``sherwinlu/weaveshift`` (``weaveshift/cues.py``).
    """

    first_lift: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="First sustained energy lift above intro baseline, in seconds.",
    )
    main_peak: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Primary energy/onset/brightness peak (drop or main chorus), in seconds.",
    )
    second_peak: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Secondary structural peak separated from main_peak, in seconds.",
    )
    breakdown: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Lowest-energy mid-track valley/breakdown candidate, in seconds.",
    )
    confidence: Literal["low", "medium", "high"] = Field(
        default="low",
        description="Peak prominence confidence ('low', 'medium', or 'high').",
    )


class AnalyzedChapter(StrictModel):
    """Per-track or fixed-interval segment measured during long-form mix audio analysis."""

    id: str
    index: int = Field(ge=0)
    start: float = Field(ge=0.0, allow_inf_nan=False)
    end: float = Field(gt=0.0, allow_inf_nan=False)
    title: str
    artist: str | None = None
    bpm: float = Field(gt=0.0, allow_inf_nan=False)
    key: str | None = None
    downbeat_offset: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    energy: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    mood_tags: list[str] = Field(default_factory=list)
    genre_tags: list[str] = Field(default_factory=list)
    theme_prompt: str | None = None
    clip_prompts: list[str] = Field(default_factory=list)
    lyrics: str | None = None
    cues: AudioCues | None = Field(
        default=None,
        description="Structural energy landmarks (lift, peaks, breakdown) within this chapter.",
    )

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_safe_id(value, "chapter id")

    @model_validator(mode="after")
    def _check_span(self) -> AnalyzedChapter:
        if self.end <= self.start:
            raise ValueError(
                f"Chapter '{self.id}' end ({self.end}) must exceed start ({self.start})"
            )
        return self

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


VocalMode = Literal["solo", "duet", "group", "instrumental"]
_ISO_LANG_RE = re.compile(r"^[a-z]{2,3}$")


class TrackProfile(StrictModel):
    """Detected musical, vocal, and linguistic characteristics used to auto-tune parameters."""

    languages: list[str] = Field(
        default_factory=list,
        description="Detected ISO-639-1/639-2 language codes (e.g. ['en'], ['fr', 'en'], ['zh']).",
    )
    multilingual: bool = Field(
        default=False,
        description="True when lyrics or style cues span more than one language.",
    )
    vocal_mode: VocalMode = Field(
        default="solo",
        description="Primary vocal arrangement ('solo', 'duet', 'group', or 'instrumental').",
    )
    explicit_section_singers: bool = Field(
        default=False,
        description=(
            "True when explicit (non-inferred) section headers assign named singers across "
            "multiple voices, removing the need for acoustic speaker diarization."
        ),
    )
    rap_or_fast_vocal: bool = Field(
        default=False,
        description=(
            "True when style cues or measured syllable rate indicate rap or rapid phrasing."
        ),
    )
    drop_or_chop_heavy: bool = Field(
        default=False,
        description=(
            "True when style/section cues or peak non-lyric bars indicate drops/vocal chops."
        ),
    )
    extreme_vocals: bool = Field(
        default=False,
        description=(
            "True when sustained harsh/screamed, whispered, or heavily processed vocals "
            "reduce lip-sync reliability across a substantial share of the track."
        ),
    )
    harsh_vocals: bool = Field(
        default=False,
        description=(
            "True when measured vocal audio (or pre-analysis vocal-headed cues) indicates "
            "sustained screamed, growled, or harsh/distorted vocals."
        ),
    )
    whispered_vocals: bool = Field(
        default=False,
        description=(
            "True when measured vocal audio (or pre-analysis vocal-headed cues) indicates "
            "sustained whispered or breathy aperiodic vocals."
        ),
    )
    non_4_4_or_free_time: bool = Field(
        default=False,
        description="True when cues indicate 3/4, 6/8, odd meter, or rubato/beatless timing.",
    )
    beats_per_bar_hint: int | None = Field(
        default=None,
        ge=2,
        le=12,
        description="Meter grouping inferred from style cues when explicitly non-4/4 (e.g. 3).",
    )
    syllables_per_second: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Measured sung syllable/token rate across aligned or active vocal spans.",
    )
    intensity_contrast: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="90th-minus-20th percentile of bar_intensity (0-1).",
    )
    reasons: list[str] = Field(
        default_factory=list,
        description="Human-readable explanations for detected track characteristics.",
    )

    @field_validator("languages")
    @classmethod
    def _check_languages(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for raw in values:
            code = raw.strip().lower()
            if not _ISO_LANG_RE.match(code):
                raise ValueError(f"Invalid ISO language code in track_profile: {raw!r}")
            if code not in cleaned:
                cleaned.append(code)
        return cleaned

    @model_validator(mode="after")
    def _sync_extreme_vocals(self) -> TrackProfile:
        if self.harsh_vocals or self.whispered_vocals:
            self.extreme_vocals = True
        return self


class MusicalFeatures(StrictModel):
    """Acoustic and musical characteristics measured directly from the audio mix."""

    key: str | None = Field(
        default=None,
        description=(
            "Estimated musical key and mode (e.g. 'A minor', 'C major'), or null if atonal."
        ),
    )
    mode: Literal["major", "minor"] | None = Field(
        default=None,
        description="Estimated harmonic mode ('major' or 'minor'), or null if unclear.",
    )
    camelot: str | None = Field(
        default=None,
        description="Camelot wheel key notation (e.g. '8A', '8B'), or null if unclear.",
    )
    brightness: Literal["dark", "warm", "balanced", "bright"] = Field(
        default="balanced",
        description="Timbral brightness inferred from median spectral centroid.",
    )
    spectral_centroid_hz: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description="Median spectral centroid in Hz across active frames.",
    )
    percussiveness: Literal["ambient", "melodic", "balanced", "rhythmic", "percussive"] = Field(
        default="balanced",
        description="Harmonic-vs-percussive texture balance.",
    )
    percussive_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Share (0-1) of signal energy in the percussive component.",
    )
    dynamic_range: Literal["flat", "moderate", "dynamic", "cinematic"] = Field(
        default="moderate",
        description="Loudness contrast across the track.",
    )
    dynamic_range_db: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description="95th-minus-15th percentile RMS loudness spread in dB across active frames.",
    )
    onset_density: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description="Average musical onsets per second.",
    )
    summary: str = Field(
        default="",
        description="Compact human-readable musical character summary for planning prompts.",
    )


StemRole = Literal[
    "lead_vocals",
    "backing_vocals",
    "vocals",
    "drums",
    "percussion",
    "bass",
    "guitar",
    "keys",
    "strings",
    "synth",
    "brass",
    "woodwinds",
    "instrumental",
    "fx",
    "other",
]


class StemTrackInfo(StrictModel):
    """Measured metadata and activity spans for one ingested instrument or vocal stem."""

    id: str
    name: str = Field(description="Human-readable stem label (e.g. 'Lead Vocals', 'Woodwinds').")
    role: StemRole = Field(description="Canonical musical role inferred from the stem filename.")
    path: str = Field(description="Project-relative path to the normalized stem WAV file.")
    active_fraction: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Share (0-1) of the song duration where this stem is audibly active.",
    )
    energy_share: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Relative RMS energy share (0-1) compared to all analyzed stems.",
    )
    active_spans: list[TimeSpan] = Field(
        default_factory=list,
        description="Time spans in seconds where this stem is audibly active.",
    )

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_safe_id(value, "stem id")


class StemArrangement(StrictModel):
    """Multi-stem instrumentation and arrangement analysis derived from extracted song stems."""

    stems: list[StemTrackInfo] = Field(
        default_factory=list,
        description="Catalog of analyzed stems with roles and active time spans.",
    )
    backing_vocal_windows: list[TimeSpan] = Field(
        default_factory=list,
        description="Time spans where backing vocals or harmonies are active.",
    )
    rhythm_drops: list[float] = Field(
        default_factory=list,
        description="Bar timestamps (seconds) where drums/bass drop out or slam back in.",
    )
    summary: str = Field(
        default="",
        description="Compact human-readable instrumentation and arrangement summary for planning.",
    )


class AlignmentWarning(StrictModel):
    """Pre-spend alignment anomaly surfaced during audio/lyric verification.

    Inspired by ``JavaDerek/music-video-pipeline`` (``alignment_quality.py``, ``join_witness.py``).
    """

    kind: Literal[
        "unvoiced_lyric",
        "high_consonant_bleed",
        "unaligned_vocal_window",
        "boundary_word_cut",
    ]
    start: float = Field(ge=0.0, allow_inf_nan=False)
    end: float = Field(ge=0.0, allow_inf_nan=False)
    detail: str = ""


class BroadcastAudioQA(StrictModel):
    """Broadcast loudness (ITU-R BS.1770-4 LUFS), 4x True Peak, and splice-click diagnostics."""

    integrated_lufs: float = Field(allow_inf_nan=False)
    true_peak_dbtp: float = Field(allow_inf_nan=False)
    splice_clicks: list[float] = Field(default_factory=list)


class DspProfile(StrictModel):
    """Stage 1 Module A track-level spectral, psychoacoustic, dynamic, and spatial DSP metrics."""

    spectral_centroid_hz_mean: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    warmth_to_brightness_ratio: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    psychoacoustic_roughness_asper: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    psychoacoustic_sharpness_acum: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    estimated_rt60_sec: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    stereo_width_mid_side_ratio: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    integrated_lufs: float = Field(default=-70.0, allow_inf_nan=False)
    crest_factor_db: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    spectral_rolloff_hz_mean: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    spectral_slope: float = Field(default=0.0, allow_inf_nan=False)
    high_freq_energy_ratio: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    zwicker_loudness_sone: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    loudness_range_lu: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    phase_correlation: float = Field(default=1.0, ge=-1.0, le=1.0, allow_inf_nan=False)

    @field_validator(
        "spectral_centroid_hz_mean",
        "warmth_to_brightness_ratio",
        "psychoacoustic_roughness_asper",
        "psychoacoustic_sharpness_acum",
        "estimated_rt60_sec",
        "stereo_width_mid_side_ratio",
        "integrated_lufs",
        "crest_factor_db",
        "spectral_rolloff_hz_mean",
        "spectral_slope",
        "high_freq_energy_ratio",
        "zwicker_loudness_sone",
        "loudness_range_lu",
        "phase_correlation",
        mode="before",
    )
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)


class TemperatureWindow(StrictModel):
    """5-to-10 second windowed trajectory of Module A physical temperature features."""

    start_sec: float = Field(ge=0.0, allow_inf_nan=False)
    end_sec: float = Field(gt=0.0, allow_inf_nan=False)
    spectral_centroid_hz: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    warmth_to_brightness_ratio: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    roughness_asper: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    sharpness_acum: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    short_term_lufs: float = Field(default=-70.0, allow_inf_nan=False)
    crest_factor_db: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    stereo_width_mid_side_ratio: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    phase_correlation: float = Field(default=1.0, ge=-1.0, le=1.0, allow_inf_nan=False)

    @field_validator(
        "start_sec",
        "end_sec",
        "spectral_centroid_hz",
        "warmth_to_brightness_ratio",
        "roughness_asper",
        "sharpness_acum",
        "short_term_lufs",
        "crest_factor_db",
        "stereo_width_mid_side_ratio",
        "phase_correlation",
        mode="before",
    )
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @model_validator(mode="after")
    def _check_span(self) -> TemperatureWindow:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"TemperatureWindow end_sec ({self.end_sec}) must exceed start_sec "
                f"({self.start_sec})."
            )
        return self


class SensoryCoordinates(StrictModel):
    """Four bipolar [-1.0, 1.0] cross-modal sensory axes from Stage 1 Module A."""

    temperature_warm_to_cold: float = Field(default=0.0, ge=-1.0, le=1.0, allow_inf_nan=False)
    space_dry_to_wet: float = Field(default=0.0, ge=-1.0, le=1.0, allow_inf_nan=False)
    texture_glossy_to_gritty: float = Field(default=0.0, ge=-1.0, le=1.0, allow_inf_nan=False)
    scale_intimate_to_massive: float = Field(default=0.0, ge=-1.0, le=1.0, allow_inf_nan=False)

    @field_validator(
        "temperature_warm_to_cold",
        "space_dry_to_wet",
        "texture_glossy_to_gritty",
        "scale_intimate_to_massive",
        mode="before",
    )
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)


class PhysicalTemperature(StrictModel):
    """Stage 1 Module A timbral, spatial, and cross-modal sensory profile."""

    dsp_profile: DspProfile = Field(default_factory=DspProfile)
    sensory_coordinates: SensoryCoordinates = Field(default_factory=SensoryCoordinates)
    clap_semantic_anchors: list[str] = Field(default_factory=list)
    windowed_trajectories: list[TemperatureWindow] = Field(default_factory=list)


class EmotionalGravityAnchor(StrictModel):
    """Salience peak or tension void detected in Stage 1 Module B."""

    timestamp_sec: float = Field(ge=0.0, allow_inf_nan=False)
    prominence_z: float = Field(ge=0.0, allow_inf_nan=False)
    primary_drivers: list[str] = Field(default_factory=list)
    role: str = Field(default="primary_spine", min_length=1)

    @field_validator("timestamp_sec", "prominence_z", mode="before")
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @field_validator("role")
    @classmethod
    def _check_role(cls, value: str, info: ValidationInfo) -> str:
        return _strip_nonempty_str(value, info)


class FatigueZone(StrictModel):
    """Low-novelty / high-repetition habituation span detected in Stage 1 Module C."""

    start_sec: float = Field(ge=0.0, allow_inf_nan=False)
    end_sec: float = Field(gt=0.0, allow_inf_nan=False)
    severity: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    cause: str = Field(default="high_ssm_repetition_low_spectral_flux", min_length=1)
    director_flag: str = Field(
        default="requires_visual_escalation_or_perspective_flip", min_length=1
    )

    @field_validator("start_sec", "end_sec", "severity", mode="before")
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @field_validator("cause", "director_flag")
    @classmethod
    def _check_text(cls, value: str, info: ValidationInfo) -> str:
        return _strip_nonempty_str(value, info)

    @model_validator(mode="after")
    def _check_span(self) -> FatigueZone:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"FatigueZone end_sec ({self.end_sec}) must exceed start_sec ({self.start_sec})."
            )
        return self


class BlindGutProfile(StrictModel):
    """Stage 1 unimodal two-pass Blind Gut Pass profile (``blind_gut_profile.json``)."""

    pass_type: str = Field(default="unimodal_blind_gut_pass", min_length=1)
    duration_sec: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    physical_temperature: PhysicalTemperature = Field(default_factory=PhysicalTemperature)
    emotional_gravity_anchors: list[EmotionalGravityAnchor] = Field(default_factory=list)
    fatigue_zones: list[FatigueZone] = Field(default_factory=list)

    @field_validator("duration_sec", mode="before")
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @field_validator("pass_type")
    @classmethod
    def _check_pass_type(cls, value: str, info: ValidationInfo) -> str:
        return _strip_nonempty_str(value, info)


StemAutopsyStem = Literal["vocals", "drums", "bass", "harmony_fx"]
CANONICAL_STEMS: tuple[StemAutopsyStem, ...] = ("vocals", "drums", "bass", "harmony_fx")
StemAutopsyLayer = Literal[
    "performance_and_framing",
    "edit_cadence",
    "camera_weight_and_lens",
    "lighting_and_atmosphere",
]
StemAutopsyCueType = Literal[
    "vocal_breath_intake",
    "vocal_delivery_regime",
    "vocal_vulnerability_peak",
    "vocal_stereo_stack",
    "drum_fill_transition",
    "percussive_swell",
    "drum_dropout_void",
    "sub_bass_impact",
    "sub_bass_dropout",
    "bass_pitch_glide",
    "bass_register_shift",
    "harmonic_riser_sweep",
    "harmonic_ostinato_entry",
    "harmonic_pivot_cue",
    "reverb_tail_linger",
    "master_silence_gap",
]
StemAutopsyPriority = Literal["critical", "high", "medium", "low"]

STEM_AUTOPSY_LAYER_MAP: dict[str, str] = {
    "vocals": "performance_and_framing",
    "drums": "edit_cadence",
    "bass": "camera_weight_and_lens",
    "harmony_fx": "lighting_and_atmosphere",
}

WHISPER_DELIVERY_CUE = "intimate_macro_shallow_dof"
HARSH_DELIVERY_CUE = "harsh_vocal_energy"
BELT_DELIVERY_CUE = "hero_belt_hold_or_slow_pullback"


class StemRoutingSummary(StrictModel):
    """Canonical Step 5 stem-to-filmmaking-layer routing summary."""

    vocals: str = Field(default="performance_and_framing", min_length=1)
    drums: str = Field(default="edit_cadence", min_length=1)
    bass: str = Field(default="camera_weight_and_lens", min_length=1)
    harmony_fx: str = Field(default="lighting_and_atmosphere", min_length=1)

    @field_validator("vocals", "drums", "bass", "harmony_fx")
    @classmethod
    def _check_layer_name(cls, value: str, info: ValidationInfo) -> str:
        return _strip_nonempty_str(value, info)


class StemAutopsyEvent(StrictModel):
    """Single layer-routed musical event from Stage 5 Isolated Stem Autopsy."""

    event_id: str = Field(min_length=1)
    stem: StemAutopsyStem
    type: StemAutopsyCueType
    audio_start_sec: float = Field(ge=0.0, allow_inf_nan=False)
    audio_end_sec: float = Field(ge=0.0, allow_inf_nan=False)
    visual_trigger_sec: float = Field(ge=0.0, allow_inf_nan=False)
    bar_beat: str = Field(default="1.1.1", min_length=1)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    priority: StemAutopsyPriority = "medium"
    metrics: dict[str, float] = Field(default_factory=dict)
    director_cue: str = Field(min_length=1)
    layer: StemAutopsyLayer
    editorial_lock: bool = False
    fatigue_override: bool = False

    @model_validator(mode="before")
    @classmethod
    def _normalize_layer_and_metrics(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        updated = dict(data)
        stem = updated.get("stem")
        if "layer" not in updated and isinstance(stem, str) and stem in STEM_AUTOPSY_LAYER_MAP:
            updated["layer"] = STEM_AUTOPSY_LAYER_MAP[stem]
        metrics = updated.get("metrics")
        if isinstance(metrics, dict):
            cleaned_metrics: dict[str, float] = {}
            for key, val in metrics.items():
                if isinstance(val, bool):
                    raise ValueError(f"metrics[{key!r}] must be a finite float, not a boolean.")
                try:
                    num = float(val)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"metrics[{key!r}] must be a finite float, got {val!r}."
                    ) from exc
                if not math.isfinite(num):
                    raise ValueError(f"metrics[{key!r}] must be finite, got {val!r}.")
                cleaned_metrics[key] = num
            updated["metrics"] = cleaned_metrics
        return updated

    @field_validator("event_id")
    @classmethod
    def _check_event_id(cls, value: str) -> str:
        return validate_safe_id(value, "event id")

    @field_validator("bar_beat", "director_cue")
    @classmethod
    def _check_nonempty(cls, value: str, info: ValidationInfo) -> str:
        return _strip_nonempty_str(value, info)

    @field_validator(
        "audio_start_sec",
        "audio_end_sec",
        "visual_trigger_sec",
        "confidence",
        mode="before",
    )
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @model_validator(mode="after")
    def _check_span_and_layer(self) -> StemAutopsyEvent:
        if self.audio_end_sec < self.audio_start_sec:
            raise ValueError(
                f"StemAutopsyEvent audio_end_sec ({self.audio_end_sec}) must be >= "
                f"audio_start_sec ({self.audio_start_sec})."
            )
        expected_layer = STEM_AUTOPSY_LAYER_MAP[self.stem]
        if self.layer != expected_layer:
            raise ValueError(
                f"StemAutopsyEvent stem {self.stem!r} must route to layer "
                f"{expected_layer!r}, got {self.layer!r}."
            )
        return self


class StemAutopsyReport(StrictModel):
    """Stage 5 Isolated Stem Autopsy output contract (``stem_autopsy_events.json``)."""

    track_id: str = ""
    bpm: float = Field(default=120.0, gt=0.0, allow_inf_nan=False)
    target_fps: int = Field(default=24, ge=1, le=1000)
    pre_beat_anticipation_frames: int = Field(default=2, ge=1, le=3)
    stem_routing_summary: dict[str, str] = Field(
        default_factory=lambda: dict(STEM_AUTOPSY_LAYER_MAP)
    )
    events: list[StemAutopsyEvent] = Field(default_factory=list)
    fatigue_override_zones: list[FatigueZone] = Field(default_factory=list)
    stem_active_spans: dict[StemAutopsyStem, list[TimeSpan]] = Field(
        default_factory=dict,
        description=(
            "Per-canonical-stem active time spans in seconds computed from bleed-suppressed "
            "clean_stems envelopes. Empty dict indicates a legacy/unmeasured report; present "
            "canonical keys with empty lists indicate measured silent stems."
        ),
    )

    @field_validator("bpm", "target_fps", "pre_beat_anticipation_frames", mode="before")
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @field_validator("stem_active_spans", mode="before")
    @classmethod
    def _check_active_spans_shape(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise ValueError(
                "stem_active_spans must be a mapping of canonical stem to TimeSpan list."
            )
        for key, spans in value.items():
            if not isinstance(spans, (list, tuple)):
                raise ValueError(f"stem_active_spans[{key!r}] must be a list of TimeSpan objects.")
        return value

    @field_validator("stem_active_spans")
    @classmethod
    def _check_active_spans_bounds(
        cls, value: dict[StemAutopsyStem, list[TimeSpan]]
    ) -> dict[StemAutopsyStem, list[TimeSpan]]:
        for stem, spans in value.items():
            for sp in spans:
                if (
                    not math.isfinite(sp.start)
                    or not math.isfinite(sp.end)
                    or sp.start < 0.0
                    or sp.end <= sp.start
                ):
                    raise ValueError(
                        f"stem_active_spans[{stem!r}] contains invalid span "
                        f"({sp.start}, {sp.end}): require finite start >= 0.0 and end > start."
                    )
        return value

    @field_validator("stem_routing_summary", mode="before")
    @classmethod
    def _coerce_routing_summary(cls, value: Any) -> dict[str, str]:
        if isinstance(value, StemRoutingSummary):
            return value.model_dump()
        if not isinstance(value, dict):
            raise ValueError("stem_routing_summary must be a StemRoutingSummary or dict[str, str].")
        cleaned: dict[str, str] = {}
        for k, v in value.items():
            if not isinstance(k, str) or not isinstance(v, str) or not v.strip():
                raise ValueError("stem_routing_summary entries must be non-empty strings.")
            cleaned[k] = v.strip()
        if set(cleaned.keys()) != set(STEM_AUTOPSY_LAYER_MAP.keys()):
            raise ValueError(
                "stem_routing_summary keys must match "
                f"{sorted(STEM_AUTOPSY_LAYER_MAP.keys())}, got {sorted(cleaned.keys())}."
            )
        for k, expected in STEM_AUTOPSY_LAYER_MAP.items():
            if cleaned[k] != expected:
                raise ValueError(
                    f"stem_routing_summary[{k!r}] must be {expected!r}, got {cleaned[k]!r}."
                )
        return cleaned

    def aperiodic_vocal_spans(self) -> tuple[list[TimeSpan], list[TimeSpan]]:
        """Return merged ``(harsh_spans, whispered_spans)`` from vocal delivery regime events."""
        harsh_raw: list[TimeSpan] = []
        whisper_raw: list[TimeSpan] = []
        for evt in self.events:
            if evt.stem != "vocals" or evt.type != "vocal_delivery_regime":
                continue
            if evt.audio_end_sec <= evt.audio_start_sec:
                continue
            cue = evt.director_cue.strip().lower()
            span = TimeSpan(start=evt.audio_start_sec, end=evt.audio_end_sec)
            if cue == BELT_DELIVERY_CUE or "belt" in cue or "hero" in cue:
                continue
            if cue == HARSH_DELIVERY_CUE or "harsh" in cue or "scream" in cue:
                harsh_raw.append(span)
            elif cue == WHISPER_DELIVERY_CUE or "intimate" in cue or "whisper" in cue:
                whisper_raw.append(span)
        return merge_time_spans(harsh_raw), merge_time_spans(whisper_raw)


class GenreInference(StrictModel):
    """Which cutting profile the scored cutter uses, and why."""

    genre: Literal["pop", "ballad", "rock", "dance_pop", "edm", "hiphop"]
    source: Literal["config", "style", "inferred"] = Field(
        description="music.genre in project.yaml, keywords in the style text, or inferred."
    )
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    reasons: list[str] = Field(default_factory=list)


class CutFeatures(StrictModel):
    """Time-aligned signals the scored cutting engine (``video.cut_mode: scored``) reads.

    Every list is optional so older ``analysis.json`` files stay valid; the cutter falls back to
    ``bar_intensity`` and the beat grid when a signal is missing or its length does not match.
    """

    bar_energy: list[float] = Field(
        default_factory=list,
        description=(
            "Smoothed 0-1 energy per bar combining loudness, onset density and spectral flux."
        ),
    )
    bar_energy_slope: list[float] = Field(
        default_factory=list,
        description="Per-bar change in bar_energy (positive while a section builds).",
    )
    bar_onset_density: list[float] = Field(
        default_factory=list,
        description="Onsets per beat in each bar, scaled so the busiest bar is 1.0 (fills).",
    )
    beat_strength: list[float] = Field(
        default_factory=list,
        description="0-1 drum transient strength at each beat (aligned with Analysis.beats).",
    )
    beat_snare: list[float] = Field(
        default_factory=list,
        description="0-1 snare-likeness of each beat: high-band versus low-band onset share.",
    )
    novelty_boundaries: list[float] = Field(
        default_factory=list,
        description="Section boundaries (seconds) found from a self-similarity novelty curve.",
    )
    tail_start: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Start of the outro's final decaying energy tail.",
    )
    word_spans: list[TimeSpan] = Field(
        default_factory=list,
        description="Sung word timings, so cuts can avoid landing mid-word.",
    )
    beat_crash: list[float] = Field(
        default_factory=list,
        description="0-1 cymbal-crash strength at each beat (very high band drum onsets).",
    )
    drum_mutes: list[TimeSpan] = Field(
        default_factory=list,
        description="Short 1-4 beat drum dropouts; start and re-entry are strong cut points.",
    )
    bass_entries: list[float] = Field(
        default_factory=list,
        description="Times the bass stem comes in after a rest (structural transitions).",
    )
    visual_beat_multiple: int = Field(
        default=1,
        ge=1,
        le=2,
        description="2 when the song reads half-time: clip targets count two audio beats as one.",
    )
    downbeat_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="How clearly the kick/bass pattern located Beat 1 (0 = phase assumed).",
    )
    bpm_source: Literal["config", "style", "detected"] = Field(
        default="detected", description="Where the tempo prior came from."
    )
    beat_harmonic_change: list[float] = Field(
        default_factory=list,
        description=(
            "0-1 harmonic change at each beat (tonal-centroid distance across the beat, on the "
            "harmony stems when present)."
        ),
    )
    chord_changes: list[float] = Field(
        default_factory=list,
        description="Beat times where the decoded chord changes (anchored to the song's key).",
    )
    cadences: list[float] = Field(
        default_factory=list,
        description="Beat times of dominant- or subdominant-to-tonic resolutions in the key.",
    )
    beat_pulse: list[float] = Field(
        default_factory=list,
        description=(
            "0-1 per beat: how closely the mix's onsets keep to the beat grid locally (0 in "
            "rubato, ritardando or free-time passages, where cuts follow vocal phrases instead)."
        ),
    )
    build_spans: list[TimeSpan] | None = Field(
        default=None,
        description=(
            "Build-ups: runs of bars whose drum onset rate keeps accelerating (snare rolls, "
            "risers). None when not measured, so older analyses keep slope-only build detection."
        ),
    )


class VocalSustainSpan(StrictModel):
    """A sustained held vocal note/vowel span where frontal lip-sync looks stiffest."""

    start: float = Field(ge=0.0, allow_inf_nan=False)
    end: float = Field(gt=0.0, allow_inf_nan=False)
    peak_energy: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    word: str = Field(
        default="",
        max_length=80,
        description="Optional timed lyric word covering the held vocal note.",
    )

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @field_validator("start", "end", "peak_energy", mode="before")
    @classmethod
    def _no_bool_numbers(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @model_validator(mode="after")
    def _check_span_order(self) -> VocalSustainSpan:
        if self.end <= self.start:
            raise ValueError(f"VocalSustainSpan end ({self.end}) must exceed start ({self.start}).")
        return self


class Analysis(StrictModel):
    schema_version: int = ANALYSIS_SCHEMA_VERSION
    duration: float
    tempo_bpm: float
    beats: list[float]
    bars: list[float] = Field(description="Start time of each bar, in seconds.")
    bar_intensity: list[float] = Field(description="Loudness of each bar, scaled 0-1.")
    vocal_windows: list[TimeSpan]
    vocal_turns: list[VocalTurn] = Field(
        default_factory=list,
        description="Diarized vocal turns grouped by acoustic voice pitch and timbre.",
    )
    polyphonic_windows: list[TimeSpan] = Field(
        default_factory=list,
        description=(
            "Sustained overlapping-voice windows (harmony collisions, counterpoint, or "
            "simultaneous leads) where solo lip-sync close-ups should defer to performance."
        ),
    )
    vocal_sustains: list[VocalSustainSpan] = Field(
        default_factory=list,
        description=(
            "Sustained held vocal notes (>= ~2.0s continuous vowel energy with low articulation "
            "onset density) where tight frontal lip-sync may cut away on the tail."
        ),
    )
    lyric_lines: list[LyricLine] = Field(default_factory=list)
    lyric_tags_inferred: bool = Field(
        default=False,
        description=(
            "True when lyrics.txt is still the file `mvd prepare` derived, so its section and "
            "singer tags are guesses: they no longer force two-voice diarization or singer-handoff "
            "cuts, and scored mode treats their section starts as soft anchors."
        ),
    )
    alignment_warnings: list[AlignmentWarning] = Field(
        default_factory=list,
        description="Pre-spend acoustic/boundary lyric alignment diagnostics.",
    )
    broadcast_qa: BroadcastAudioQA | None = Field(
        default=None,
        description="Broadcast loudness, 4x true-peak headroom, and splice-click diagnostics.",
    )
    blind_gut: BlindGutProfile | None = Field(
        default=None,
        description=(
            "Stage 1 unimodal Blind Gut Pass profile "
            "(physical temperature, emotional gravity anchors, fatigue zones)."
        ),
    )
    stem_autopsy: StemAutopsyReport | None = Field(
        default=None,
        description=(
            "Stage 5 Isolated Stem Autopsy report across Vocals, Drums, Bass, and Harmony/FX."
        ),
    )
    track_profile: TrackProfile | None = Field(
        default=None,
        description="Detected musical/vocal/language profile used for automatic parameter tuning.",
    )
    musical_features: MusicalFeatures | None = Field(
        default=None,
        description="Acoustic musical qualities (key, mode, brightness, percussiveness, dynamics).",
    )
    cues: AudioCues | None = Field(
        default=None,
        description="Structural energy landmarks (first lift, peaks, breakdown) in seconds.",
    )
    stems: StemArrangement | None = Field(
        default=None,
        description="Optional multi-stem instrumentation and arrangement analysis.",
    )
    chapters: list[AnalyzedChapter] = Field(
        default_factory=list,
        description="Per-track segments measured in long-form mix mode.",
    )
    cut_features: CutFeatures | None = Field(
        default=None,
        description="Energy, transient, structure and tail signals for the scored cutter.",
    )
    genre: GenreInference | None = Field(
        default=None,
        description="Cutting genre profile for the scored cutter and where it came from.",
    )

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, version: int) -> int:
        if version != ANALYSIS_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported analysis schema_version {version}; "
                f"this build reads version {ANALYSIS_SCHEMA_VERSION}."
            )
        return version


def stem_role_to_canonical(role: StemRole) -> StemAutopsyStem:
    """Map a multi-stem pack ``StemRole`` to one of the 4 canonical stems."""
    if role in ("lead_vocals", "backing_vocals", "vocals"):
        return "vocals"
    if role in ("drums", "percussion"):
        return "drums"
    if role == "bass":
        return "bass"
    return "harmony_fx"


@dataclass(frozen=True)
class StemPresence:
    """Unified stem instrumentation presence for either track-wide or [start, end] shot scope."""

    known: bool
    present_stems: tuple[StemAutopsyStem, ...]
    absent_stems: tuple[StemAutopsyStem, ...]
    present_labels: tuple[str, ...] = ()

    def is_present(self, stem: StemAutopsyStem) -> bool:
        return self.known and stem in self.present_stems

    def is_absent(self, stem: StemAutopsyStem) -> bool:
        return self.known and stem in self.absent_stems

    @property
    def is_silent_band(self) -> bool:
        """True when all accompaniment stems (drums, bass, harmony_fx) are measured absent."""
        return (
            self.known
            and "drums" in self.absent_stems
            and "bass" in self.absent_stems
            and "harmony_fx" in self.absent_stems
        )

    @property
    def is_vocal_only(self) -> bool:
        """True when vocals are active and all band stems are measured absent."""
        return self.is_present("vocals") and self.is_silent_band


def _spans_active_in_interval(
    spans: Sequence[TimeSpan],
    start: float,
    end: float,
    *,
    min_fraction: float,
    min_overlap_seconds: float,
) -> bool:
    dur = end - start
    if dur <= 0.0 or not spans:
        return False
    clipped = [
        (max(start, sp.start), min(end, sp.end))
        for sp in spans
        if min(end, sp.end) > max(start, sp.start)
    ]
    if not clipped:
        return False
    clipped.sort()
    overlap = 0.0
    cur_s, cur_e = clipped[0]
    for s, e in clipped[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            overlap += cur_e - cur_s
            cur_s, cur_e = s, e
    overlap += cur_e - cur_s
    return overlap > 0.0 and (
        (overlap / dur + 1e-9 >= min_fraction) or (overlap + 1e-9 >= min_overlap_seconds)
    )


def _spans_active_track_wide(spans: Sequence[TimeSpan]) -> bool:
    return sum(sp.duration for sp in spans) > 0.0


def _tracks_active(
    tracks: Sequence[StemTrackInfo],
    *,
    start: float | None,
    end: float | None,
    min_fraction: float,
    min_overlap_seconds: float,
) -> bool:
    if start is not None and end is not None:
        all_spans = [sp for t in tracks for sp in t.active_spans]
        return _spans_active_in_interval(
            all_spans,
            start,
            end,
            min_fraction=min_fraction,
            min_overlap_seconds=min_overlap_seconds,
        )
    return any(_spans_active_track_wide(t.active_spans) or t.active_fraction > 0.01 for t in tracks)


def resolve_stem_presence(
    analysis: Analysis | None,
    *,
    start: float | None = None,
    end: float | None = None,
    min_fraction: float = 0.20,
    min_overlap_seconds: float = 0.75,
) -> StemPresence:
    """Resolve canonical stem presence for track-wide or ``[start, end]`` shot scope."""
    if (start is None) != (end is None):
        raise ValueError("start and end must both be provided or both omitted.")
    if analysis is None:
        return StemPresence(known=False, present_stems=(), absent_stems=(), present_labels=())
    if (
        start is not None
        and end is not None
        and (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not (math.isfinite(start) and math.isfinite(end) and start >= 0.0 and end > start)
        )
    ):
        return StemPresence(known=False, present_stems=(), absent_stems=(), present_labels=())

    pack = analysis.stems if (analysis.stems is not None and bool(analysis.stems.stems)) else None
    autopsy_spans = (
        analysis.stem_autopsy.stem_active_spans
        if (analysis.stem_autopsy is not None and bool(analysis.stem_autopsy.stem_active_spans))
        else None
    )

    bucket_tracks: dict[StemAutopsyStem, list[StemTrackInfo]] = {c: [] for c in CANONICAL_STEMS}
    instrumental_tracks: list[StemTrackInfo] = []
    pack_is_complete_explicit = False
    if pack is not None:
        has_instrumental_catchall = any(t.role == "instrumental" for t in pack.stems)
        has_explicit_instruments = any(
            stem_role_to_canonical(t.role) != "vocals" and t.role != "instrumental"
            for t in pack.stems
        )
        pack_is_complete_explicit = (not has_instrumental_catchall) and has_explicit_instruments
        for track in pack.stems:
            if track.role == "instrumental":
                instrumental_tracks.append(track)
            else:
                bucket_tracks[stem_role_to_canonical(track.role)].append(track)

    status: dict[StemAutopsyStem, bool | None] = {}
    for c in CANONICAL_STEMS:
        if bucket_tracks[c]:
            status[c] = _tracks_active(
                bucket_tracks[c],
                start=start,
                end=end,
                min_fraction=min_fraction,
                min_overlap_seconds=min_overlap_seconds,
            )
        elif pack_is_complete_explicit:
            status[c] = False
        elif autopsy_spans is not None and c in autopsy_spans:
            spans = autopsy_spans[c]
            if start is not None and end is not None:
                status[c] = _spans_active_in_interval(
                    spans,
                    start,
                    end,
                    min_fraction=min_fraction,
                    min_overlap_seconds=min_overlap_seconds,
                )
            else:
                status[c] = _spans_active_track_wide(spans)
        elif c == "harmony_fx" and instrumental_tracks:
            status[c] = _tracks_active(
                instrumental_tracks,
                start=start,
                end=end,
                min_fraction=min_fraction,
                min_overlap_seconds=min_overlap_seconds,
            )
        else:
            status[c] = None

    present_stems = tuple(c for c in CANONICAL_STEMS if status[c] is True)
    absent_stems = tuple(c for c in CANONICAL_STEMS if status[c] is False)
    known = bool(present_stems or absent_stems)

    present_labels: tuple[str, ...]
    if pack is not None:
        active_pack_hits: list[tuple[float, str]] = []
        for track in pack.stems:
            if track.role in ("lead_vocals", "vocals"):
                continue
            if _tracks_active(
                [track],
                start=start,
                end=end,
                min_fraction=min_fraction,
                min_overlap_seconds=min_overlap_seconds,
            ):
                active_pack_hits.append((track.energy_share, track.name))
        if active_pack_hits:
            active_pack_hits.sort(key=lambda item: item[0], reverse=True)
            present_labels = tuple(name for _, name in active_pack_hits)
        else:
            present_labels = tuple(c for c in present_stems if c != "vocals")
    else:
        present_labels = tuple(c for c in present_stems if c != "vocals")

    return StemPresence(
        known=known,
        present_stems=present_stems,
        absent_stems=absent_stems,
        present_labels=present_labels,
    )


# --------------------------------------------------------------------------------- qc


class CheckStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class DefectTag(str, Enum):
    """Closed defect taxonomy emitted by Vision QC and deterministic checks."""

    CAMERA_ANGLE = "camera_angle"
    FRAMING = "framing"
    SPATIAL_ORIENTATION = "spatial_orientation"
    SILHOUETTE_POLARITY = "silhouette_polarity"
    STUDIO_BACKDROP = "studio_backdrop"
    WARDROBE_MISMATCH = "wardrobe_mismatch"
    SUBJECT_COUNT = "subject_count"
    BACKGROUND_DRIFT = "background_drift"
    PROP_DUPLICATION = "prop_duplication"
    PROP_GEOMETRY_SCALE = "prop_geometry_scale"
    PLATE_MISMATCH = "plate_mismatch"
    CAMERA_DRIFT = "camera_drift"
    ANATOMY_HAND = "anatomy_hand"
    POSE_MISMATCH = "pose_mismatch"
    LIPSYNC_TRACKING = "lipsync_tracking"
    TEXT_ARTIFACT = "text_artifact"
    OPTICAL_REFLECTION = "optical_reflection"
    DURATION_MOTION = "duration_motion"


RepairScope = Literal["localized_inpaint", "structural_regenerate"]

STRUCTURAL_DEFECT_TAGS: frozenset[DefectTag] = frozenset(
    {
        DefectTag.CAMERA_ANGLE,
        DefectTag.FRAMING,
        DefectTag.SPATIAL_ORIENTATION,
        DefectTag.SILHOUETTE_POLARITY,
        DefectTag.STUDIO_BACKDROP,
        DefectTag.WARDROBE_MISMATCH,
        DefectTag.SUBJECT_COUNT,
        DefectTag.PLATE_MISMATCH,
        DefectTag.OPTICAL_REFLECTION,
        DefectTag.POSE_MISMATCH,
    }
)

CONDITIONING_DEFECT_TAGS: frozenset[DefectTag] = frozenset(
    {
        DefectTag.PROP_DUPLICATION,
        DefectTag.PLATE_MISMATCH,
        DefectTag.CAMERA_DRIFT,
        DefectTag.BACKGROUND_DRIFT,
    }
)

TEMPORAL_DEFECT_TAGS: frozenset[DefectTag] = frozenset(
    {
        DefectTag.BACKGROUND_DRIFT,
        DefectTag.CAMERA_DRIFT,
        DefectTag.LIPSYNC_TRACKING,
        DefectTag.DURATION_MOTION,
    }
)


class CheckResult(StrictModel):
    name: str
    status: CheckStatus
    hard: bool = Field(
        default=False, description="A failed hard check rejects the asset whatever its score."
    )
    score: float | None = Field(default=None, description="0-1, higher is better.")
    weight: float = 1.0
    detail: str = ""
    fix_hint: str | None = Field(
        default=None, description="Advice fed into the next attempt's prompt."
    )
    metrics: dict[str, float] = Field(default_factory=dict)
    repair_scope: RepairScope | None = Field(
        default=None,
        description="Structured retry routing scope: localized_inpaint vs structural_regenerate.",
    )
    defect_tags: list[DefectTag] = Field(
        default_factory=list,
        description="Closed defect taxonomy emitted by Vision QC or deterministic checks.",
    )
    present_in_frame1: bool | None = Field(
        default=None,
        description="True when a video failure is already baked into Frame 1 (starting still).",
    )


class QCReport(StrictModel):
    passed: bool
    score: float
    checks: list[CheckResult] = Field(default_factory=list)

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [c for c in self.checks if c.status is CheckStatus.FAILED]

    @property
    def has_hard_failure(self) -> bool:
        return any(c.hard for c in self.failed_checks)

    @property
    def lipsync_is_only_failure(self) -> bool:
        """True when lip-sync is the only failed check and a ``vision_*`` check passed."""
        failed = {c.name for c in self.failed_checks}
        vision_passed = any(
            c.name.startswith("vision_") and c.status is CheckStatus.PASSED for c in self.checks
        )
        return failed == {"lipsync"} and vision_passed

    @property
    def issues(self) -> list[str]:
        return [f"{c.name}: {c.detail}" if c.detail else c.name for c in self.failed_checks]

    @property
    def fix_hints(self) -> list[str]:
        return [c.fix_hint for c in self.failed_checks if c.fix_hint]


# --------------------------------------------------------------------------- manifest


class ShotType(str, Enum):
    LIPSYNC = "lipsync"  # singer on camera, singing
    PERFORMANCE = "performance"  # singer on camera, not singing
    BROLL = "broll"  # no singer

    @property
    def shows_singer(self) -> bool:
        return self is not ShotType.BROLL


class Framing(str, Enum):
    CLOSE_UP = "close_up"
    MEDIUM_CLOSE = "medium_close"
    MEDIUM = "medium"
    WIDE = "wide"


class PropPlacement(str, Enum):
    """Physical placement state of a visible hero prop for cross-shot continuity."""

    CARRIED = "carried"
    MOUNTED = "mounted"
    RESTING = "resting"


class CameraMove(str, Enum):
    """Typed camera movement vocabulary for v2.0 hybrid ShotSpec."""

    STATIC = "static"
    SLOW_PUSH_IN = "slow_push_in"
    SLOW_PULL_BACK = "slow_pull_back"
    PAN_LEFT = "pan_left"
    PAN_RIGHT = "pan_right"
    TILT_UP = "tilt_up"
    TILT_DOWN = "tilt_down"
    TRACK_LATERAL = "track_lateral"
    ORBIT = "orbit"
    HANDHELD_SUBTLE = "handheld_subtle"
    CRANE_RISE = "crane_rise"
    CRANE_DROP = "crane_drop"


class CameraAnglePreset(str, Enum):
    """Typed camera elevation/angle preset for v2.0 hybrid ShotSpec."""

    EYE_LEVEL = "eye_level"
    LOW_ANGLE = "low_angle"
    HIGH_ANGLE = "high_angle"
    OVER_THE_SHOULDER = "over_the_shoulder"
    DUTCH_TILT = "dutch_tilt"
    OVERHEAD = "overhead"
    WORMS_EYE = "worms_eye"


class FaceVisibilityMode(str, Enum):
    """Typed subject face visibility for v2.0 hybrid ShotSpec."""

    FRONTAL = "frontal"
    THREE_QUARTER = "three_quarter"
    PROFILE = "profile"
    REAR = "rear"
    SILHOUETTE = "silhouette"
    OBSCURED = "obscured"
    HANDS_DETAIL = "hands_detail"
    NONE = "none"


class MirrorDefect(str, Enum):
    """Typed reflection-physics failure a vision judge reports on a mirror-staged shot."""

    MISSING_REFLECTION = "missing_reflection"
    SUBJECT_INSIDE_MIRROR = "subject_inside_mirror"
    REFLECTION_POSE_MISMATCH = "reflection_pose_mismatch"
    REFLECTION_MOTION_DECOUPLED = "reflection_motion_decoupled"


_REFLECTED_VIEW: dict[FaceVisibilityMode, str] = {
    FaceVisibilityMode.REAR: "their face, seen from the front",
    FaceVisibilityMode.THREE_QUARTER: "their face in three-quarter view, turned the opposite way",
    FaceVisibilityMode.PROFILE: "their other profile, facing the opposite direction",
    FaceVisibilityMode.FRONTAL: "the back of their head and shoulders",
    FaceVisibilityMode.SILHOUETTE: "the same dark silhouette",
    FaceVisibilityMode.OBSCURED: "the same partly hidden pose",
}


def reflected_view(face_visibility: FaceVisibilityMode) -> str | None:
    """What a plane mirror shows of a subject posed ``face_visibility`` to camera."""
    return _REFLECTED_VIEW.get(face_visibility)


class MouthStateMode(str, Enum):
    """Typed performer mouth state for v2.0 hybrid ShotSpec."""

    SINGING = "singing"
    CLOSED = "closed"
    SUBTLE_HUM = "subtle_hum"
    NONE = "none"


class LightingPolarity(str, Enum):
    """Typed lighting polarity so interior/exterior/mood cues never collide."""

    NATURAL_DAYLIGHT = "natural_daylight"
    GOLDEN_HOUR = "golden_hour"
    OVERCAST_SOFT = "overcast_soft"
    HIGH_KEY_STUDIO = "high_key_studio"
    NEON_PRACTICAL = "neon_practical"
    LOW_KEY_MOODY = "low_key_moody"
    MOONLIT_NIGHT = "moonlit_night"
    CANDLELIT_WARM = "candlelit_warm"
    SILHOUETTE_BACKLIT = "silhouette_backlit"

    @property
    def color_temperature(self) -> ColorTemperature:
        """Warm, cool, neutral or mixed key light, for section lighting-continuity checks."""
        return _POLARITY_COLOR_TEMPERATURE[self]


class ColorTemperature(str, Enum):
    """Coarse key-light color temperature. Only warm against cool counts as a clash."""

    WARM = "warm"
    NEUTRAL = "neutral"
    COOL = "cool"
    MIXED = "mixed"


_POLARITY_COLOR_TEMPERATURE: dict[LightingPolarity, ColorTemperature] = {
    LightingPolarity.NATURAL_DAYLIGHT: ColorTemperature.NEUTRAL,
    LightingPolarity.GOLDEN_HOUR: ColorTemperature.WARM,
    LightingPolarity.OVERCAST_SOFT: ColorTemperature.COOL,
    LightingPolarity.HIGH_KEY_STUDIO: ColorTemperature.NEUTRAL,
    LightingPolarity.NEON_PRACTICAL: ColorTemperature.MIXED,
    LightingPolarity.LOW_KEY_MOODY: ColorTemperature.NEUTRAL,
    LightingPolarity.MOONLIT_NIGHT: ColorTemperature.COOL,
    LightingPolarity.CANDLELIT_WARM: ColorTemperature.WARM,
    LightingPolarity.SILHOUETTE_BACKLIT: ColorTemperature.NEUTRAL,
}


def color_temperatures_clash(a: ColorTemperature | None, b: ColorTemperature | None) -> bool:
    """True for warm against cool key light (e.g. amber tungsten cut against blue moonlight)."""
    return {a, b} == {ColorTemperature.WARM, ColorTemperature.COOL}


class SetWeather(str, Enum):
    """Typed weather and wetness of a set, held identically on its wide shots and close-ups."""

    DRY = "dry"
    POST_RAIN_WET = "post_rain_wet"
    RAINING = "raining"
    SNOWING = "snowing"
    FOGGY = "foggy"


def coerce_enum_value(enum_type: type[Enum], value: Any) -> Any:
    """Map loose model output ("Post-rain wet", "golden hour") onto an enum value, else None."""
    if value is None or isinstance(value, enum_type):
        return value
    if not isinstance(value, str):
        return None
    key = "_".join(value.strip().casefold().replace("-", " ").split())
    valid = {str(member.value) for member in enum_type}
    return key if key in valid else None


def section_listed(sections: Sequence[str], section: str | None) -> bool:
    """True when ``sections`` names ``section`` exactly or by its base before a ``:`` tag."""
    if not section or not sections:
        return False
    wanted = unicodedata.normalize("NFKC", section).strip().casefold()
    if not wanted:
        return False
    wanted_base = wanted.split(":", 1)[0].strip()
    for raw in sections:
        norm = unicodedata.normalize("NFKC", raw).strip().casefold()
        if norm == wanted or (wanted_base and norm.split(":", 1)[0].strip() == wanted_base):
            return True
    return False


class IdentityAnchorMode(str, Enum):
    """How strongly character identity text is repeated alongside visual references."""

    FULL = "full"
    MINIMAL = "minimal"
    NONE = "none"


class ActionZone(str, Enum):
    """The smallest body region that contains a shot's whole subject action."""

    FACE = "face"
    UPPER_BODY = "upper_body"
    HANDS = "hands"
    WAIST = "waist"
    FULL_BODY = "full_body"


class SubjectTravel(str, Enum):
    """Whether the subject moves through the set during ``motion_action``."""

    NONE = "none"
    IN_PLACE = "in_place"
    TRAVELS = "travels"


def shot_prose_fingerprint(still_scene: str, motion_action: str) -> str:
    """Stable fingerprint of the prose that ``MotionFacts`` describe (whitespace/case-folded)."""
    norm = "\x1f".join(" ".join((t or "").split()).casefold() for t in (still_scene, motion_action))
    return hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()[:16]


class MotionFacts(StrictModel):
    """Typed facts the planner reports about its own ``still_scene`` / ``motion_action`` prose.

    Guards read these instead of re-deriving meaning from prose with word lists. ``prose_hash``
    pins the facts to the exact prose they describe: once the prose is edited (by a user, a retry
    rewrite or a repair pass) the facts no longer apply and callers fall back to legacy behaviour.
    Every field is optional; ``None`` means "not reported".
    """

    prose_hash: str = Field(description="shot_prose_fingerprint() of the described prose.")
    people_visible: bool | None = Field(
        default=None, description="Any person, performer or body part appears in the frame."
    )
    action_zone: ActionZone | None = Field(
        default=None, description="Smallest body region that contains the whole action."
    )
    hands_in_frame: bool | None = Field(
        default=None, description="The subject's hands are visible or used in the action."
    )
    head_moves: bool | None = Field(
        default=None, description="The action already moves the head (nods, tilts, turns)."
    )
    rhythmic_gesture: bool | None = Field(
        default=None,
        description="The action repeats a gesture on the beat (hand chops, taps, fiddling).",
    )
    travel: SubjectTravel | None = Field(
        default=None, description="Whether the subject moves through the set."
    )
    speaks: bool | None = Field(
        default=None, description="The subject speaks, talks or whispers (mouth opens)."
    )
    complex_prop_or_timing: bool | None = Field(
        default=None,
        description=(
            "The action involves multi-actor physical timing/handoffs or fine-motor prop "
            "manipulation prone to video generation failure."
        ),
    )
    liquid_or_multi_stage: bool | None = None
    static_prop_moves: bool | None = None
    doorway_parallax: bool | None = None
    mood_mismatch: bool | None = None
    actor_contact: bool | None = Field(
        default=None,
        description=(
            "Two or more characters make physical contact (hugging, grabbing, handoffs, "
            "spilling onto another person) in a single take."
        ),
    )
    state_change: bool | None = Field(
        default=None,
        description=(
            "A visible mid-shot physical state change (spill, shatter, garment removal/addition) "
            "occurs inside the take."
        ),
    )

    @field_validator(
        "people_visible",
        "hands_in_frame",
        "head_moves",
        "rhythmic_gesture",
        "speaks",
        "complex_prop_or_timing",
        "liquid_or_multi_stage",
        "static_prop_moves",
        "doorway_parallax",
        "mood_mismatch",
        "actor_contact",
        "state_change",
        mode="before",
    )
    @classmethod
    def _check_optional_bool(cls, value: Any, info: ValidationInfo) -> Any:
        if value is None:
            return None
        return _reject_non_bool(value, info)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        return {k: v for k, v in data.items() if v is not None}

    def describes(self, still_scene: str, motion_action: str) -> bool:
        """True when these facts were reported for exactly this prose."""
        return self.prose_hash == shot_prose_fingerprint(still_scene, motion_action)


class PromptAuditFinding(StrictModel):
    """Persisted structured finding from LLM-as-parser composed-prompt audit."""

    code: str = Field(description="Finding rule code (e.g. 'multi_spinner_scene').")
    detail: str = Field(description="Concise description of the audited prompt issue.")
    snippet: str = Field(default="", description="Verbatim matched prompt excerpt.")
    severity: Literal["high", "medium", "low"] = Field(
        default="medium", description="Advisory severity level."
    )
    prose_hash: str = Field(
        default="", description="shot_prose_fingerprint() of the audited shot prose."
    )


SubjectLocomotion = Literal["stationary", "in_place", "traveling"]
LightingChange = Literal["none", "darken", "brighten", "strobe", "moving_source"]


class ShotSpec(StrictModel):
    """Hybrid v2.0 shot specification: governed typed axes + bounded creative prose.

    Typed axes own framing, camera angle/motion, face visibility, mouth state,
    lighting polarity, and diegetic text so downstream rendering is contradiction-free
    by construction. ``still_scene`` (<=40w target) and ``motion_action`` (<=25w target)
    hold bounded subject action/composition prose checked by ``prose_axis_trespass``.
    """

    framing: Framing | None = None
    camera_angle: CameraAnglePreset | None = None
    camera_move: CameraMove | None = None
    face_visibility: FaceVisibilityMode | None = None
    mouth_state: MouthStateMode | None = None
    lighting_override: LightingPolarity | None = None
    lighting_override_user_owned: bool = Field(
        default=False,
        description=(
            "True when lighting_override was explicitly set by a user or Co-Director edit "
            "(preserved by section_continuity_lock instead of dropped as a planner clash)."
        ),
    )
    identity_anchor_mode: IdentityAnchorMode | None = None
    still_scene: str = Field(
        default="",
        description=(
            "Bounded creative scene/pose prose (<=40w target, no framing/lighting overrides)."
        ),
    )
    motion_action: str = Field(
        default="",
        description="Bounded subject motion prose (<=25w target, no camera-move/mouth overrides).",
    )
    diegetic_text: str | None = Field(
        default=None,
        description="Optional in-world quoted text physically rendered inside the scene.",
    )
    prop_focus: list[str] = Field(
        default_factory=list,
        description="Optional subset of shot prop IDs emphasized as primary visual focus.",
    )
    focal_objects: list[str] = Field(
        default_factory=list,
        description=(
            "Optional list of distinct physical hero objects or props prominently visible in "
            "this shot (used for preflight reference-coverage linting without prose stopword "
            "dictionaries)."
        ),
    )
    atmosphere_cue: str = Field(
        default="",
        description="Optional single-clause environmental atmosphere accent.",
    )
    negative_additions: list[str] = Field(
        default_factory=list,
        description="Optional shot-scoped negative prompt terms.",
    )
    smile_intended: bool | None = Field(
        default=None,
        description=(
            "Optional typed override for smiling expression on vocal shots "
            "(True opts out of somber smile suppression; False enforces somber/unsmiling "
            "suppression over prose heuristics; None infers from shot prose then inherits "
            "song/section mood)."
        ),
    )
    is_tight_insert: bool | None = Field(
        default=None,
        description=(
            "Optional typed flag marking a tight object/hands detail insert with no "
            "frontal face focus."
        ),
    )
    is_distant_subject: bool | None = Field(
        default=None,
        description="Optional typed flag marking a far/tiny distant-figure wide framing.",
    )
    is_uninhabited: bool | None = Field(
        default=None,
        description=(
            "Optional typed flag on B-roll shots explicitly marking whether the scene is "
            "uninhabited (True) or includes anonymous people/crowds/hands/footwear (False); "
            "None infers from scene text for legacy manifests."
        ),
    )
    contains_people: bool | None = Field(
        default=None,
        description=(
            "Optional typed flag stating whether any people, performers, hands, or crowds "
            "appear in frame (True) or the shot is uninhabited/people-free (False). Takes "
            "precedence over legacy B-roll prose scanning when set."
        ),
    )
    subject_locomotion: SubjectLocomotion | None = Field(
        default=None,
        description=(
            "Optional typed subject spatial motion state: 'stationary' (still/held), "
            "'in_place' (gesturing/swaying on one spot), or 'traveling' (walking/running/moving "
            "across space)."
        ),
    )
    is_flashback: bool = Field(
        default=False,
        description="Typed flag marking a shot that belongs to a flashback or memory timeline.",
    )
    lighting_change: LightingChange | None = Field(
        default=None,
        description=(
            "Optional typed intentional intra-shot lighting change ('none', 'darken', 'brighten', "
            "'strobe', 'moving_source') consumed directly by video QC and stage gates."
        ),
    )
    expected_open_mouth: bool | None = Field(
        default=None,
        description=(
            "Optional typed flag stating whether an open mouth (shouting, laughing, gasping) is "
            "intentionally staged on a non-lipsync shot."
        ),
    )
    expected_oscillation: bool | None = Field(
        default=None,
        description=(
            "Optional typed flag stating whether rhythmic periodic oscillation (headbanging, "
            "swaying, pulsing lights) is intentionally staged."
        ),
    )
    expected_extra_faces: bool | None = Field(
        default=None,
        description=(
            "Optional typed flag stating whether additional non-lead faces (crowd, bandmates, "
            "passersby, reflections) are intentionally visible in frame."
        ),
    )
    ensemble_stage: bool | None = Field(
        default=None,
        description=(
            "Optional typed flag stating whether this shot stages a multi-performer band or "
            "ensemble performance."
        ),
    )
    background_crowd_receding: bool = Field(
        default=False,
        description=(
            "Opt-in flag for non-OTS rear-view singer shots staging a background crowd or "
            "procession moving away in the same direction (never set for concert audiences, "
            "bystanders, confronting/facing crowds, or OTS shots)."
        ),
    )
    inhabited_background: bool | None = Field(
        default=None,
        description=(
            "Optional typed per-shot override: true to populate soft-focus anonymous background "
            "figures in the depth plane of non-close-up narrative/establishing shots; false to "
            "stage solitude/desertion (overrides SetDesign.inhabited_background)."
        ),
    )
    motion_facts: MotionFacts | None = Field(
        default=None,
        description=(
            "Planner-reported typed facts about still_scene/motion_action, valid only while "
            "the prose still matches their prose_hash (see current_motion_facts)."
        ),
    )

    mirror_staging: bool = Field(
        default=False,
        description=(
            "Typed flag: the performer stands before, faces or touches a mirror or large "
            "reflective surface, so prompts pair the foreground pose with its reflection and "
            "vision QC checks reflection physics."
        ),
    )
    framing_device: bool = Field(
        default=False,
        description=(
            "Typed flag marking an intentional in-frame framing device or decorative matte/"
            "border overlay (such as a viewfinder, keyhole, archival border, or split frame); "
            "exempts the shot from deterministic full-bleed edge_border checks."
        ),
    )

    @field_validator(
        "smile_intended",
        "is_tight_insert",
        "is_distant_subject",
        "is_uninhabited",
        "contains_people",
        "expected_open_mouth",
        "expected_oscillation",
        "expected_extra_faces",
        "ensemble_stage",
        "inhabited_background",
        mode="before",
    )
    @classmethod
    def _check_optional_bool(cls, value: Any, info: ValidationInfo) -> Any:
        if value is None:
            return None
        return _reject_non_bool(value, info)

    @field_validator(
        "is_flashback",
        "background_crowd_receding",
        "mirror_staging",
        "framing_device",
        "lighting_override_user_owned",
        mode="before",
    )
    @classmethod
    def _check_background_crowd_receding(cls, value: Any, info: ValidationInfo) -> bool:
        return _reject_non_bool(value, info)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        for key in (
            "smile_intended",
            "is_tight_insert",
            "is_distant_subject",
            "is_uninhabited",
            "contains_people",
            "subject_locomotion",
            "lighting_change",
            "expected_open_mouth",
            "expected_oscillation",
            "expected_extra_faces",
            "ensemble_stage",
            "inhabited_background",
            "motion_facts",
        ):
            if data.get(key) is None:
                data.pop(key, None)
        if not self.is_flashback:
            data.pop("is_flashback", None)
        if not self.background_crowd_receding:
            data.pop("background_crowd_receding", None)
        if not self.mirror_staging:
            data.pop("mirror_staging", None)
        if not self.framing_device:
            data.pop("framing_device", None)
        if not self.lighting_override_user_owned:
            data.pop("lighting_override_user_owned", None)
        if not self.focal_objects:
            data.pop("focal_objects", None)
        return data

    @field_validator("still_scene", "motion_action", "atmosphere_cue", mode="before")
    @classmethod
    def _clean_prose(cls, value: Any) -> str:
        if value is None:
            return ""
        return bound_prose(str(value), 480)

    @field_validator("diegetic_text", mode="before")
    @classmethod
    def _clean_diegetic(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = sanitize_prompt_text(str(value), max_chars=160)
        return cleaned or None

    @field_validator("negative_additions", mode="before")
    @classmethod
    def _clean_negatives(cls, value: Any) -> list[str]:
        return sanitize_rule_list(
            value, field_name="negative_additions", max_items=16, max_chars=80
        )

    @field_validator("focal_objects", mode="before")
    @classmethod
    def _clean_focal_objects(cls, value: Any) -> list[str]:
        return sanitize_rule_list(value, field_name="focal_objects", max_items=8, max_chars=60)


def allows_receding_rear_crowd(
    shot_type: ShotType,
    face_visibility: FaceVisibilityMode,
    camera_angle: CameraAnglePreset,
    ots_shoulder: str,
) -> bool:
    """True when shot staging permits receding rear-view background crowd alignment."""
    return (
        face_visibility is FaceVisibilityMode.REAR
        and shot_type.shows_singer
        and shot_type is not ShotType.LIPSYNC
        and not ots_shoulder
        and camera_angle is not CameraAnglePreset.OVER_THE_SHOULDER
    )


_OTS_LISTENER_STAGING_PHRASES = (
    "over-the-shoulder",
    "over the shoulder",
    "over_the_shoulder",
)
_SAFE_LISTENER_STAGING_PHRASES = (
    "from behind",
    "back turned",
    "back of",
    "rear view",
    "in profile",
    "side profile",
    "soft profile",
    "facing away",
    "turned away",
    "silhouette",
    "out of focus in the background",
    "blurred in the background",
    "soft-focus background",
)


def has_safe_silent_listener_staging(shot: Shot, *, silent_listener_count: int = 1) -> bool:
    """True when silent co-star(s) in ``shot`` are framed away from frontal lip-sync bleed.

    Over-the-shoulder framing alone only shields a single foreground listener; when 2+ silent
    listeners share the frame, explicit back/profile/out-of-focus staging in the scene is still
    required so midground listeners do not receive frontal lip-sync bleed.
    """
    if silent_listener_count <= 1:
        if shot.ots_shoulder:
            return True
        if shot.spec is not None and shot.spec.camera_angle is CameraAnglePreset.OVER_THE_SHOULDER:
            return True
        angle = (shot.camera_angle or "").casefold()
        if any(tok in angle for tok in _OTS_LISTENER_STAGING_PHRASES):
            return True
    if (
        shot.raw_override is not None
        and shot.raw_override.bypass_structured_render
        and shot.raw_override.still
    ):
        scene = shot.raw_override.still
    elif shot.still.prompt_override and shot.still.prompt_override.strip():
        scene = shot.still.prompt_override
    else:
        scene = (
            shot.spec.still_scene
            if shot.spec is not None and shot.spec.still_scene
            else shot.still_prompt
        )
    scene_low = (scene or "").casefold()
    if silent_listener_count <= 1 and any(
        phrase in scene_low for phrase in _OTS_LISTENER_STAGING_PHRASES
    ):
        return True
    return any(phrase in scene_low for phrase in _SAFE_LISTENER_STAGING_PHRASES)


class RawPromptOverride(StrictModel):
    """Explicit raw-prompt escape hatch for power users.

    Bypasses structured re-synthesis for the populated modality, while ALWAYS remaining
    subject to Tier 0 Hard Constraints (content safety, physical model capabilities,
    and lipsync renderability floors).
    """

    still: str | None = None
    motion: str | None = None
    bypass_structured_render: bool = True

    @field_validator("still", "motion", mode="before")
    @classmethod
    def _clean_raw(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = sanitize_prompt_text(str(value), max_chars=4000)
        return cleaned or None


class RuleProposal(StrictModel):
    """Structured, validated production rule proposal replacing raw verbatim learned-rule dumps."""

    id: str = ""
    scope: Literal["global", "section", "set", "shot_type"] = "global"
    target: str = Field(
        default="",
        description="Section name, set name, or shot_type value when scope != 'global'.",
    )
    category: Literal["framing", "lighting", "camera", "wardrobe", "composition", "negative"] = (
        "composition"
    )
    directive: str = Field(
        description="Concise, song-agnostic rule statement (<=200 chars).",
    )
    approved: bool = False

    @field_validator("directive", mode="before")
    @classmethod
    def _clean_directive(cls, value: Any) -> str:
        cleaned = sanitize_prompt_text(str(value or ""), max_chars=200)
        if not cleaned:
            raise ValueError("RuleProposal.directive must be non-empty.")
        return cleaned


class AssetKind(str, Enum):
    STILL = "still"
    VIDEO = "video"


class AssetStatus(str, Enum):
    PENDING = "pending"
    PASSED = "passed"
    EXHAUSTED = "exhausted"  # attempts used up without a pass; best attempt is kept


class ContinuityMode(str, Enum):
    """How a shot connects visually to the preceding shot.

    Inspired by ``afj176/open-cinema-studio`` (``cut`` / ``reframe`` / ``continue``).
    """

    CUT = "cut"  # independent hard cut (default)
    REFRAME = "reframe"  # edit previous shot's end frame into a new camera angle
    CONTINUE = "continue"  # one-take continuation starting from previous shot's post-trim frame


class ImageRole(str, Enum):
    REFERENCE_SHEET = "reference_sheet"
    SHEET_EDIT = "sheet_edit"
    LOCATION_PLATE = "location_plate"
    PLATE_REVERSE_EDIT = "plate_reverse_edit"
    SCENE_STILL = "scene_still"
    DRAFT_STILL = "draft_still"
    ILLUSTRATED_KEYFRAME = "illustrated_keyframe"


class VideoRole(str, Enum):
    FIRST_LAST_HERO = "first_last_hero"
    VOCAL_LIPSYNC_CLOSEUP = "vocal_lipsync_closeup"
    MULTI_REF_PERFORMANCE = "multi_ref_performance"
    POSE_CONTROLLED_ACTION = "pose_controlled_action"
    HIGH_ENERGY_CUT = "high_energy_cut"
    ATMOSPHERIC_CUTAWAY = "atmospheric_cutaway"
    DRAFT_PREVIZ = "draft_previz"
    DANCE_SEQUENCE = "dance_sequence"


# Roles the router renders without vocal audio conditioning (``skip_lipsync_when_mouth_hidden``):
# the mouth is off-camera, cut too fast to read, or driven by pose/first-last frames. Video QC must
# not grade lip-sync on these, or every take of a shot the router deliberately rendered silent fails
# a check it could never pass.
MOUTH_HIDDEN_VIDEO_ROLES: frozenset[VideoRole] = frozenset(
    {
        VideoRole.HIGH_ENERGY_CUT,
        VideoRole.ATMOSPHERIC_CUTAWAY,
        VideoRole.FIRST_LAST_HERO,
        VideoRole.POSE_CONTROLLED_ACTION,
        VideoRole.DANCE_SEQUENCE,
    }
)


class PaletteMode(str, Enum):
    GRAY = "gray"
    BLUE = "blue"
    WARM = "warm"
    MEMORY = "memory"


class RetryStrategy(str, Enum):
    INITIAL = "initial"
    HANDOFF = "handoff"
    NEW_SEED = "new_seed"
    REWRITE_PROMPT = "rewrite_prompt"
    REPAIR_STILL = "repair_still"
    ADJUST_PARAMS = "adjust_params"
    ESCALATE_PROFILE = "escalate_profile"


class Attempt(StrictModel):
    number: int
    strategy: RetryStrategy
    seed: int
    prompt: str
    params: dict[str, Any] = Field(default_factory=dict)
    path: str | None = None
    qc: QCReport | None = None
    sync_delay_seconds: float = Field(
        default=0.0,
        allow_inf_nan=False,
        description=(
            "Measured audio-video lip-sync offset applied to clip in-point during assembly "
            "(inspired by VisualFrisson/ComfyUI-OneShotMV)."
        ),
    )
    optimal_in_offset: float = Field(
        default=0.0,
        allow_inf_nan=False,
        description=(
            "Optional in-point offset in seconds selected for non-lipsync clips within available "
            "handles (ignored on lip-sync shots)."
        ),
    )

    @field_validator("optimal_in_offset", mode="before")
    @classmethod
    def _reject_bool_optimal_in_offset(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("optimal_in_offset must be a number, not a boolean.")
        return value

    preroll_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        allow_inf_nan=False,
        description=(
            "Extra leading pre-roll seconds rendered on this non-lipsync I2V attempt and trimmed "
            "at assembly to bypass start-frame motion stiffness."
        ),
    )

    @field_validator("preroll_seconds", mode="before")
    @classmethod
    def _reject_bool_preroll_seconds(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("preroll_seconds must be a number, not a boolean.")
        return value

    regressed: bool = Field(
        default=False,
        description=(
            "True when an in-place repair did not strictly improve on the previous attempt and "
            "should be excluded from best_attempt selection."
        ),
    )
    profile_id: str | None = Field(
        default=None,
        description="Workflow profile id used to render this attempt.",
    )
    rendered_shot_type: ShotType | None = Field(
        default=None,
        description=(
            "ShotType under which this attempt was rendered (immutable render-time provenance)."
        ),
    )
    render_seconds: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Wall-clock render duration in seconds.",
    )
    actual_fps: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Probed output frame rate for rendered video attempts.",
    )
    actual_duration_sec: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Probed output duration in seconds for rendered video attempts.",
    )
    has_audio: bool | None = Field(
        default=None,
        description="Whether the probed output video contains an audio stream.",
    )
    native_width: int | None = Field(
        default=None,
        ge=1,
        description="True native diffusion width before any post-decode upscale.",
    )
    native_height: int | None = Field(
        default=None,
        ge=1,
        description="True native diffusion height before any post-decode upscale.",
    )
    output_width: int | None = Field(
        default=None,
        ge=1,
        description="Probed output container width of the rendered asset.",
    )
    output_height: int | None = Field(
        default=None,
        ge=1,
        description="Probed output container height of the rendered asset.",
    )
    is_upscaled: bool | None = Field(
        default=None,
        description="True when output container dimensions exceed native diffusion dimensions.",
    )
    resolved_intent_digest: str | None = Field(
        default=None,
        description="Short deterministic digest of CompiledAttempt used to render this attempt.",
    )
    error: str | None = None
    created_at: str = Field(default_factory=utc_now)

    @field_validator("profile_id")
    @classmethod
    def _check_profile_id(cls, value: str | None) -> str | None:
        return validate_safe_id(value, "profile id") if value is not None else None

    @field_validator(
        "render_seconds",
        "actual_fps",
        "actual_duration_sec",
        "native_width",
        "native_height",
        "output_width",
        "output_height",
        mode="before",
    )
    @classmethod
    def _reject_bool_telemetry(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @field_validator("has_audio", "is_upscaled", mode="before")
    @classmethod
    def _check_has_audio(cls, value: Any, info: ValidationInfo) -> Any:
        if value is None:
            return None
        return _reject_non_bool(value, info)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        for key in (
            "profile_id",
            "rendered_shot_type",
            "render_seconds",
            "actual_fps",
            "actual_duration_sec",
            "has_audio",
            "native_width",
            "native_height",
            "output_width",
            "output_height",
            "is_upscaled",
            "resolved_intent_digest",
        ):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class UpscaleSegment(StrictModel):
    """One contiguous source-frame slice packed into a pre-sliced upscaled clip."""

    start_frame: int = Field(ge=0, description="Zero-based first source frame kept.")
    frames: int = Field(ge=1, description="Number of consecutive source frames kept.")
    dest_frame: int = Field(
        ge=0, description="Zero-based first frame offset inside the upscaled clip."
    )

    @field_validator("start_frame", "frames", "dest_frame", mode="before")
    @classmethod
    def _reject_bool_segment_number(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("UpscaleSegment numeric fields do not accept booleans.")
        return value


class UpscaleWindow(StrictModel):
    """Source-frame window trimmed from a clip before upscaling."""

    start_frame: int = Field(ge=0, description="Zero-based first source frame kept.")
    frames: int = Field(ge=1, description="Number of source frames kept in the upscaled clip.")
    margin_head: int = Field(
        default=0, ge=0, description="Safety frames kept before the played in-point."
    )
    margin_tail: int = Field(
        default=0, ge=0, description="Safety frames kept after the played out-point."
    )
    source_fps: float = Field(
        gt=0.0, allow_inf_nan=False, description="Source clip frame rate when trimmed."
    )
    segments: list[UpscaleSegment] = Field(
        default_factory=list,
        max_length=32,
        description=(
            "Optional disjoint source-frame slices packed sequentially into the upscaled clip "
            "when skipping unused interior frames; empty for a single contiguous window."
        ),
    )

    @field_validator(
        "start_frame", "frames", "margin_head", "margin_tail", "source_fps", mode="before"
    )
    @classmethod
    def _reject_bool_window_number(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("UpscaleWindow numeric fields do not accept booleans.")
        return value

    @model_validator(mode="after")
    def _check_segments_layout(self) -> UpscaleWindow:
        if not self.segments:
            return self
        expected_dest = 0
        prev_end = -1
        for seg in self.segments:
            if seg.start_frame < prev_end:
                raise ValueError(
                    "UpscaleWindow.segments must be strictly ordered and non-overlapping."
                )
            if seg.dest_frame != expected_dest:
                raise ValueError(
                    f"UpscaleWindow.segments dest_frame mismatch: expected {expected_dest}, "
                    f"got {seg.dest_frame}."
                )
            prev_end = seg.start_frame + seg.frames
            expected_dest += seg.frames
        if self.start_frame != self.segments[0].start_frame:
            raise ValueError(
                "UpscaleWindow.start_frame must match segments[0].start_frame when segments exist."
            )
        if self.frames != expected_dest:
            raise ValueError(
                f"UpscaleWindow.frames ({self.frames}) must equal total segment frames "
                f"({expected_dest})."
            )
        return self


class ModelLimitInfo(StrictModel):
    """Structured customer-facing metadata when retries hit a persistent generator model limit."""

    category: str
    label: str = "Model Limit"
    explanation: str
    suggested_fixes: list[str] = Field(default_factory=list)


RescueOption = Literal["keep_best_take", "switch_to_performance", "convert_to_cutaway"]
ConversionLockReason = Literal["reviewer_approved_still", "user_locked_type", "both"]


class RescueSuggestion(StrictModel):
    """Structured opt-in rescue choices surfaced when creator locks block auto-conversion."""

    blocked_by: ConversionLockReason
    suggested_options: list[RescueOption] = Field(min_length=1)
    recommended: RescueOption
    reason: str = ""

    @model_validator(mode="after")
    def _validate_rescue_options(self) -> RescueSuggestion:
        if len(set(self.suggested_options)) != len(self.suggested_options):
            raise ValueError("suggested_options must not contain duplicates.")
        if self.recommended not in self.suggested_options:
            raise ValueError("recommended must be one of suggested_options.")
        return self


PlateAngle = Literal["wide", "reverse", "side", "detail"]


class RetryOverride(StrictModel):
    """Typed, modality-validated conditioning & axis overrides proposed by structured retry."""

    unbind_props: list[str] = Field(
        default_factory=list,
        description="Prop IDs explicitly unbound from prompt text and reference slots on retry.",
    )
    drop_plate: bool = Field(
        default=False,
        description="Drop attached set/spot plate references when plate geometry clashes.",
    )
    plate_angle: PlateAngle | None = Field(
        default=None,
        description="Alternate set turnaround panel angle selected on still retry.",
    )
    framing: Framing | None = Field(
        default=None,
        description="Adjusted framing scale proposed on still retry.",
    )
    face_visibility: FaceVisibilityMode | None = Field(
        default=None,
        description="Adjusted face visibility proposed on still retry.",
    )
    camera_move: CameraMove | None = Field(
        default=None,
        description="Adjusted camera move proposed on video retry.",
    )
    flf2v_static_pin: bool = Field(
        default=False,
        description="Pin end_image to start still on video retry for drifted locked-off shots.",
    )
    vocal_effort_boost: bool = Field(
        default=False,
        description=(
            "Escalate hands-free vocal effort tier on video retry after flat or frozen vocal "
            "delivery."
        ),
    )

    @field_validator("unbind_props")
    @classmethod
    def _validate_unbind_props(cls, value: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for raw_pid in value:
            pid = validate_safe_id(raw_pid, "prop id")
            if len(pid) > 64:
                raise ValueError(f"Invalid prop id {pid!r}: must be <= 64 characters.")
            key = pid.lower()
            if key not in seen:
                if len(out) >= 32:
                    raise ValueError("RetryOverride.unbind_props cannot exceed 32 prop IDs.")
                seen.add(key)
                out.append(pid)
        return out

    @model_validator(mode="after")
    def _check_plate_exclusivity(self) -> RetryOverride:
        if self.drop_plate and self.plate_angle is not None:
            raise ValueError("RetryOverride cannot set both drop_plate=True and plate_angle.")
        return self

    def is_empty(self) -> bool:
        return not (
            self.unbind_props
            or self.drop_plate
            or self.plate_angle is not None
            or self.framing is not None
            or self.face_visibility is not None
            or self.camera_move is not None
            or self.flf2v_static_pin
            or self.vocal_effort_boost
        )

    def merge(self, patch: RetryOverride) -> RetryOverride:
        """Merge ``patch`` additively onto this override without dropping prior fixes."""
        merged_unbind = list(dict.fromkeys([*self.unbind_props, *patch.unbind_props]))
        if patch.plate_angle is not None and not patch.drop_plate:
            drop_plate = False
            plate_angle: PlateAngle | None = patch.plate_angle
        elif patch.drop_plate:
            drop_plate = True
            plate_angle = None
        else:
            drop_plate = self.drop_plate
            plate_angle = self.plate_angle
        return RetryOverride(
            unbind_props=merged_unbind,
            drop_plate=drop_plate,
            plate_angle=plate_angle,
            framing=patch.framing if patch.framing is not None else self.framing,
            face_visibility=(
                patch.face_visibility if patch.face_visibility is not None else self.face_visibility
            ),
            camera_move=patch.camera_move if patch.camera_move is not None else self.camera_move,
            flf2v_static_pin=bool(self.flf2v_static_pin or patch.flf2v_static_pin),
            vocal_effort_boost=bool(self.vocal_effort_boost or patch.vocal_effort_boost),
        )


def validate_retry_override_for_kind(
    kind: AssetKind,
    override: RetryOverride,
    *,
    shot_id: str = "",
) -> RetryOverride:
    """Strictly validate ``override`` modality bounds at write time.

    Raises ``ValueError`` if a writer tries to attach ``camera_move`` or ``flf2v_static_pin``
    to a still override or Frame-1 plate/framing/face fields to a video override.
    """
    prefix = f"Shot {shot_id!r}: " if shot_id else ""
    if kind is AssetKind.STILL and (override.camera_move is not None or override.flf2v_static_pin):
        raise ValueError(
            f"{prefix}still.retry_override must not set camera_move or flf2v_static_pin "
            "(video camera controls belong on video.retry_override)."
        )
    if kind is AssetKind.VIDEO and (
        override.drop_plate
        or override.plate_angle is not None
        or override.framing is not None
        or override.face_visibility is not None
    ):
        raise ValueError(
            f"{prefix}video.retry_override may only set unbind_props, camera_move, and "
            "flf2v_static_pin (Frame-1 plate/framing/face_visibility belong on still)."
        )
    return override


def sanitize_retry_override_for_kind(
    kind: AssetKind,
    override: RetryOverride,
    *,
    shot_id: str = "",
) -> RetryOverride | None:
    """Warn and strip disallowed modality fields when loading a persisted manifest.

    Keeps projects openable across rollbacks or future schema widenings while logging any
    stripped fields loudly. Returns ``None`` if no valid fields remain after stripping.
    """
    if kind is AssetKind.STILL:
        bad = [
            *(["camera_move"] if override.camera_move is not None else []),
            *(["flf2v_static_pin"] if override.flf2v_static_pin else []),
        ]
        if not bad:
            return override
        log.warning(
            "Shot %r: stripping disallowed still.retry_override field(s) %s on load", shot_id, bad
        )
        cleaned = override.model_copy(update={"camera_move": None, "flf2v_static_pin": False})
        return None if cleaned.is_empty() else cleaned

    if kind is AssetKind.VIDEO:
        stripped: list[str] = []
        updates: dict[str, Any] = {}
        if override.drop_plate:
            stripped.append("drop_plate")
            updates["drop_plate"] = False
        if override.plate_angle is not None:
            stripped.append("plate_angle")
            updates["plate_angle"] = None
        if override.framing is not None:
            stripped.append("framing")
            updates["framing"] = None
        if override.face_visibility is not None:
            stripped.append("face_visibility")
            updates["face_visibility"] = None
        if not stripped:
            return override
        log.warning(
            "Shot %r: stripping disallowed video.retry_override field(s) %s on load",
            shot_id,
            stripped,
        )
        cleaned = override.model_copy(update=updates)
        return None if cleaned.is_empty() else cleaned

    return override


_EXHAUSTED_MINOR_SPEC_MIN_SCORE = 0.35
_EXHAUSTED_VITALITY_CHECKS = frozenset({
    "upper_face_vitality", "upper_face_motion", "brow_vitality", "eye_brow_vitality",
    "face_vitality", "vitality", "blink_rate", "eyeline_coherence", "silence_mouth_closure",
})  # fmt: skip
_EXHAUSTED_VITALITY_ALERT_KEYS = ("advisory_alert", "upper_face_frozen", "frozen_upper_face")
_EXHAUSTED_ARTIFACT_CHECKS = frozenset({
    "vision_artifacts", "hand_anatomy_crop", "anatomy_bone_stability",
    "anatomy_hand_stability", "anatomy_teeth_collapse", "optical_flow_warp_error",
})  # fmt: skip


class AssetState(StrictModel):
    status: AssetStatus = AssetStatus.PENDING
    attempts: list[Attempt] = Field(default_factory=list)
    attempts_allowed: int = 0
    selected_attempt: int | None = None
    prompt_override: str | None = Field(
        default=None, description="Rewritten shot prompt, set by the retry policy."
    )
    retry_override: RetryOverride | None = Field(
        default=None,
        description="Typed conditioning and axis overrides applied by structured retry.",
    )
    param_overrides: dict[str, Any] = Field(default_factory=dict)
    director_note: str | None = Field(
        default=None, description="Reviewer feedback to apply on the next attempt."
    )
    accepted_by_reviewer: bool = Field(
        default=False, description="A person accepted an attempt that did not pass QC."
    )
    reviewer_approved: bool = Field(
        default=False,
        description=(
            "A person explicitly approved the selected attempt in review (whether it passed QC "
            "or was accepted after exhaustion)."
        ),
    )
    reviewer_approved_attempt: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Selected attempt number at the time a reviewer approved or accepted this asset."
        ),
    )
    reviewer_approved_shot_type: ShotType | None = Field(
        default=None,
        description="ShotType at the time a reviewer approved or accepted this asset.",
    )
    upscaled_path: str | None = Field(
        default=None, description="Optional upscaled output derived from the selected attempt."
    )
    upscaled_from_attempt: int | None = Field(
        default=None, description="Attempt number that upscaled_path was generated from."
    )
    upscaled_key: str | None = Field(
        default=None,
        description=(
            "Fingerprint of what upscaled_path was made from (workflow content, target size, fps, "
            "seed, source take and source size). A later upscale pass skips the shot only while "
            "this still matches. None on clips upscaled before the field existed, which are "
            "redone once."
        ),
    )
    upscaled_window: UpscaleWindow | None = Field(
        default=None,
        description=(
            "Source-frame window trimmed from the clip before upscaling; None when the full "
            "clip was upscaled."
        ),
    )
    pending_strategy: RetryStrategy | None = Field(
        default=None,
        description=(
            "Explicit strategy requested for the next pending attempt (repair or recreate)."
        ),
    )
    repair_instruction: str | None = Field(
        default=None,
        description="Explicit user edit instruction for an in-place still repair.",
    )
    repair_source_attempt: int | None = Field(
        default=None,
        description="Attempt number whose rendered image serves as the source for in-place repair.",
    )
    superseded_through: int = Field(
        default=0,
        ge=0,
        description=(
            "Attempts numbered at or below this were made from an input that has since been "
            "replaced (a video's clips once its still is regenerated). They stay in 'attempts' "
            "as history but never count toward the current pass and are never selected."
        ),
    )
    strategy_reset_through: int = Field(
        default=0,
        ge=0,
        description=(
            "Attempts numbered at or below this preceded an explicit reset/rejection cycle. "
            "They remain eligible for fallback selection unless superseded, but the retry "
            "strategy ladder and plateau detector start fresh for newer attempts."
        ),
    )
    exhausted_reason: str | None = Field(
        default=None,
        description=(
            "Optional structured exhaustion reason (e.g. 'model_limit') surfaced for user review."
        ),
    )
    model_limit: ModelLimitInfo | None = Field(
        default=None,
        description="Structured customer-facing explanation and fix choices on a model limit.",
    )
    suggested_rescue: RescueSuggestion | None = Field(
        default=None,
        description=(
            "Opt-in rescue hint surfaced when creator approval or type locks block auto-conversion."
        ),
    )
    reviewer_reset: bool = Field(
        default=False,
        description=(
            "True when the latest reset was initiated by a human reviewer (e.g. rejecting a "
            "shot, repairing/recreating a still, or swapping takes), so the first subsequent "
            "render is never blocked as an autonomous QC retry."
        ),
    )

    @field_validator("reviewer_reset", "reviewer_approved", mode="before")
    @classmethod
    def _check_reviewer_reset(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_non_bool(value, info)

    @field_validator("reviewer_approved_attempt", mode="before")
    @classmethod
    def _check_reviewer_approved_attempt(cls, value: Any, info: ValidationInfo) -> Any:
        if value is None:
            return None
        return _reject_bool_number(value, info)

    @property
    def is_reviewer_approved(self) -> bool:
        """True when a human explicitly approved or accepted this asset."""
        return bool(self.accepted_by_reviewer or self.reviewer_approved)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.retry_override is None or self.retry_override.is_empty():
            data.pop("retry_override", None)
        if not self.reviewer_reset:
            data.pop("reviewer_reset", None)
        if not self.reviewer_approved:
            data.pop("reviewer_approved", None)
        for key in (
            "reviewer_approved_attempt",
            "reviewer_approved_shot_type",
            "suggested_rescue",
        ):
            if data.get(key) is None:
                data.pop(key, None)
        return data

    @property
    def selected(self) -> Attempt | None:
        for attempt in self.attempts:
            if attempt.number == self.selected_attempt:
                return attempt
        return None

    def active_attempt(self) -> Attempt | None:
        """Current usable attempt: selected attempt, else best_attempt(), else latest with path."""
        if self.selected is not None and self.selected.path:
            return self.selected
        best = self.best_attempt()
        if best is not None:
            return best
        for attempt in reversed(self.attempts):
            if attempt.path and attempt.number > self.superseded_through:
                return attempt
        return None

    def clear_pending_overrides(self) -> None:
        """Clear one-shot explicit repair/recreate intent fields after consumption."""
        self.pending_strategy = None
        self.repair_instruction = None
        self.repair_source_attempt = None
        self.param_overrides.pop("repair_mask", None)
        self.param_overrides.pop("repair_markup", None)

    def pass_attempts(self, *, after_fallback: bool = False) -> list[Attempt]:
        """Attempts belonging to the active pass (after a fallback conversion, if any).

        Superseded attempts (``superseded_through``) are never part of it, so a regenerated
        still starts its video on a fresh pass and strategy ladder.
        """
        if not after_fallback:
            return self._live(self.attempts)
        starts = [
            i
            for i, a in enumerate(self.attempts)
            if a.strategy in (RetryStrategy.INITIAL, RetryStrategy.HANDOFF)
        ]
        return self._live(self.attempts[starts[-1] :]) if len(starts) >= 2 else []

    def _live(self, attempts: list[Attempt]) -> list[Attempt]:
        if self.superseded_through <= 0:
            return attempts
        return [a for a in attempts if a.number > self.superseded_through]

    def _current_pass(self) -> list[Attempt]:
        starts = [
            i
            for i, a in enumerate(self.attempts)
            if a.strategy in (RetryStrategy.INITIAL, RetryStrategy.HANDOFF)
        ]
        return self._live(self.attempts[starts[-1] :] if starts else self.attempts)

    def best_lipsync_only_failure(self) -> Attempt | None:
        """Highest-scoring current-pass take whose only failed check is ``lipsync``.

        Vision QC must have run and passed on it, so a person-like judgment backs the clip.
        """
        takes = [
            a
            for a in self._current_pass()
            if a.path
            and a.qc is not None
            and a.error is None
            and not a.regressed
            and a.qc.lipsync_is_only_failure
        ]
        return max(takes, key=lambda a: a.qc.score) if takes else None  # type: ignore[union-attr]

    def best_passing_attempt(self) -> Attempt | None:
        """Highest-scoring live attempt that passed QC and has a file path."""
        passing = [
            a
            for a in self._live(self.attempts)
            if a.error is None and a.qc is not None and a.qc.passed and a.path
        ]
        if not passing:
            return None
        return max(passing, key=lambda a: (a.qc.score, a.number))  # type: ignore[union-attr]

    def best_attempt(self, *, beat_motion_bonus: float = 0.0) -> Attempt | None:
        """Highest-scoring non-regressed attempt with a file; hard failures rank last.

        Clean passing takes always rank highest. On exhausted shots (no passing take),
        lip-sync accuracy, facial vitality, and artifact cleanliness take precedence over
        minor verified ``vision_spec`` nitpicks while keeping fatal hard failures (corrupted,
        static, wrong-duration, fatal identity/artifact/lip-sync, or unverified vision)
        penalized at the bottom.

        When ``beat_motion_bonus > 0``, adds a bounded tie-break bonus from positive advisory
        ``beat_motion`` z-scores (without ever allowing a hard failure to outrank a passing take).
        """
        candidates = [a for a in self._current_pass() if a.path and a.qc]
        usable = [a for a in candidates if not a.regressed] or candidates
        if not usable:
            return None
        max_bonus = (
            max(0.0, float(beat_motion_bonus))
            if (not isinstance(beat_motion_bonus, bool) and math.isfinite(beat_motion_bonus))
            else 0.0
        )

        def _is_minor_vision_spec(c: CheckResult) -> bool:
            return (
                c.name == "vision_spec"
                and c.status is CheckStatus.FAILED
                and c.metrics.get("vision_unverified", 0.0) < 0.5
                and c.score is not None
                and math.isfinite(c.score)
                and c.score >= _EXHAUSTED_MINOR_SPEC_MIN_SCORE
            )

        def _vitality_flagged(c: CheckResult) -> bool:
            if c.status is CheckStatus.SKIPPED:
                return False
            keys = (
                _EXHAUSTED_VITALITY_ALERT_KEYS
                if c.name in _EXHAUSTED_VITALITY_CHECKS
                else ("upper_face_frozen", "frozen_upper_face")
            )
            return (c.name in _EXHAUSTED_VITALITY_CHECKS and c.status is CheckStatus.FAILED) or any(
                c.metrics.get(k, 0.0) >= 0.5 for k in keys
            )

        def _exhausted_priority_score(qc: QCReport) -> float:
            buckets: dict[str, list[float]] = {"lipsync": [], "vitality": [], "artifacts": []}
            for c in qc.checks:
                if c.status is CheckStatus.SKIPPED or c.score is None or not math.isfinite(c.score):
                    continue
                key = (
                    "lipsync"
                    if c.name == "lipsync"
                    else "vitality"
                    if c.name in _EXHAUSTED_VITALITY_CHECKS
                    else "artifacts"
                    if c.name in _EXHAUSTED_ARTIFACT_CHECKS
                    else ""
                )
                if key:
                    buckets[key].append(float(c.score))
            weights = (("lipsync", 0.40), ("vitality", 0.30), ("artifacts", 0.30))
            total_w = sum(w for k, w in weights if buckets[k])
            if total_w <= 0.0:
                return qc.score
            return (
                0.70 * (sum(w * min(buckets[k]) for k, w in weights if buckets[k]) / total_w)
                + 0.30 * qc.score
            )

        def _rank(attempt: Attempt) -> tuple[bool, bool, bool, bool, bool, bool, float, bool]:
            qc = attempt.qc
            assert qc is not None
            bonus = 0.0
            if max_bonus > 0.0:
                bm = next((c for c in qc.checks if c.name == "beat_motion"), None)
                z_val = bm.metrics.get("z_score", 0.0) if bm is not None else 0.0
                if math.isfinite(z_val) and z_val > 0.0:
                    bonus = min(max_bonus, z_val * (max_bonus / 3.0))
            vision_ok = not any(
                c.name == "vision_fast_failed" and c.status is CheckStatus.SKIPPED
                for c in qc.checks
            )
            if qc.passed and not qc.has_hard_failure:
                return (True, True, vision_ok, True, True, True, qc.score + bonus, True)
            has_fatal = any(c.hard and not _is_minor_vision_spec(c) for c in qc.failed_checks)
            lipsync_ok = not any(
                c.name == "lipsync" and c.status is CheckStatus.FAILED for c in qc.checks
            )
            artifacts_ok = not any(
                c.name in _EXHAUSTED_ARTIFACT_CHECKS and c.status is CheckStatus.FAILED
                for c in qc.checks
            )
            vitality_ok = not any(_vitality_flagged(c) for c in qc.checks)
            return (
                False,
                not has_fatal,
                vision_ok,
                lipsync_ok,
                artifacts_ok,
                vitality_ok,
                _exhausted_priority_score(qc) + bonus,
                not qc.has_hard_failure,
            )

        return max(usable, key=_rank)

    def clear_approval(self) -> None:
        """Clear reviewer approval bindings and stale exhaustion/rescue metadata."""
        self.accepted_by_reviewer = False
        self.reviewer_approved = False
        self.reviewer_approved_attempt = None
        self.reviewer_approved_shot_type = None
        self.exhausted_reason = None
        self.model_limit = None
        self.suggested_rescue = None

    def reset(
        self,
        extra_attempts: int,
        note: str | None = None,
        *,
        supersede: bool = False,
        keep_override: bool = False,
        reviewer_reset: bool = False,
    ) -> None:
        """Send the asset back for regeneration, keeping history as an audit trail.

        ``supersede=True`` is for a video whose still is being replaced: its existing clips were
        animated from the old still, so they must never be selected for the new one (on
        exhaustion ``best_attempt`` used to fall back to them, pairing the new still with a clip
        of the old, often rejected, image).

        Always clears ``prompt_override``; clears ``retry_override`` unless ``keep_override=True``
        (used by autonomous restarts and in-place repairs to retain learned conditioning fixes).
        """
        if self.attempts:
            latest_num = max(a.number for a in self.attempts)
            self.strategy_reset_through = max(self.strategy_reset_through, latest_num)
            if supersede:
                self.superseded_through = max(self.superseded_through, latest_num)
        self.status = AssetStatus.PENDING
        self.selected_attempt = None
        self.clear_approval()
        self.upscaled_path = None
        self.upscaled_from_attempt = None
        self.upscaled_key = None
        self.upscaled_window = None
        self.attempts_allowed = len(self.attempts) + extra_attempts
        self.director_note = note
        self.prompt_override = None
        if not keep_override:
            self.retry_override = None
        self.param_overrides = {}
        self.reviewer_reset = bool(reviewer_reset and any(a.error is None for a in self.attempts))
        self.clear_pending_overrides()


class ReviewReason(str, Enum):
    EXHAUSTED = "exhausted"
    RETRIED = "retried"
    NEAR_THRESHOLD = "near_threshold"
    SAMPLED = "sampled"
    ESCALATED = "escalated"
    LIPSYNC = "lipsync"
    FALLBACK = "fallback"
    OPENING = "opening"


class ReviewDecision(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"


class Review(StrictModel):
    required: bool = False
    reasons: list[ReviewReason] = Field(default_factory=list)
    decision: ReviewDecision | None = None
    note: str | None = None
    decided_at: str | None = None


class AudioSlice(StrictModel):
    """Audio handed to the video model. Includes handles trimmed off at assembly."""

    path: str
    # `start` may be negative: the first shot's slice can reach for a head handle before t=0.
    start: float
    end: float
    head_handle: float = Field(ge=0.0, description="Seconds between slice start and shot start.")
    mute_spans: list[TimeSpan] = Field(
        default_factory=list,
        description=(
            "Song-timeline spans silenced inside this slice so another singer's voice does not "
            "bleed into lip-sync."
        ),
    )

    @model_validator(mode="after")
    def _check_span(self) -> AudioSlice:
        if self.end < self.start:
            raise ValueError(
                f"Audio slice end ({self.end}) must not be before start ({self.start})."
            )
        return self


class SubCutBlock(StrictModel):
    """One beat-timestamped sub-cut interval inside a multi-cut video shot."""

    start_offset: float = Field(
        ge=0.0,
        allow_inf_nan=False,
        description="Start offset in seconds relative to the beginning of the clip.",
    )
    end_offset: float = Field(
        gt=0.0,
        allow_inf_nan=False,
        description="End offset in seconds relative to the beginning of the clip.",
    )
    prompt: str = Field(
        default="",
        max_length=500,
        description="Visual action or angle change for this sub-cut interval.",
    )
    camera_motion: str = Field(
        default="",
        max_length=200,
        description="Optional camera movement cue for this sub-cut interval.",
    )
    beat_aligned: bool = Field(
        default=True,
        description="Whether the boundary was snapped to a detected musical beat.",
    )

    @field_validator("start_offset", "end_offset", mode="before")
    @classmethod
    def _reject_bool_offsets(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("SubCutBlock offsets must be numeric, not boolean.")
        return value

    @model_validator(mode="after")
    def _check_sub_cut_bounds(self) -> SubCutBlock:
        if self.end_offset <= self.start_offset:
            raise ValueError(
                f"SubCutBlock end_offset ({self.end_offset}) must be > "
                f"start_offset ({self.start_offset})."
            )
        return self


VocalDeliveryRegime = Literal["whisper", "normal", "belt"]
VocalEffortTier = Literal["intimate", "moderate", "belt_peak"]


class VocalDynamics(StrictModel):
    """Structured vocal-performance dynamics persisted on a shot at planning time.

    Consumed purely by the prompt compiler and QC rubric without reloading audio analysis,
    so both fresh plans and post-plan shot-type switches receive energy-matched acting cues.
    """

    delivery_regime: VocalDeliveryRegime = "normal"
    effort_tier: VocalEffortTier | None = Field(
        default=None,
        description=(
            "Normalized per-shot stem/RMS vocal energy tier ('intimate', 'moderate', or "
            "'belt_peak') persisted from structured audio analysis."
        ),
    )
    minor_key_somber: bool = Field(
        default=False,
        description=(
            "True when structured Analysis.musical_features indicates minor mode with a "
            "non-bright-club tonal profile, informing the somber vocal peak smile guard "
            "unless ShotSpec.smile_intended is True."
        ),
    )
    breath_intake: bool = False
    vulnerability_peak: bool = False
    intensity: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    pre_onset_silence_seconds: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Leading silent duration (seconds) at the start of audio_slice before the first "
            "unmuted vocal onset (None when unmeasured; 0.0 when vocals are active at Frame 1)."
        ),
    )
    sustained_vowel: bool = Field(
        default=False,
        description=(
            "True when this shot overlaps a sustained held vocal note in Analysis.vocal_sustains."
        ),
    )
    tempo_bpm: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Track tempo in beats per minute persisted from structured audio analysis so lip-sync "
            "motion prompts match rhythmic energy without reloading analysis."
        ),
    )

    @field_validator("intensity", "pre_onset_silence_seconds", "tempo_bpm", mode="before")
    @classmethod
    def _no_bool_intensity(cls, value: Any, info: ValidationInfo) -> Any:
        if value is None and info.field_name in ("pre_onset_silence_seconds", "tempo_bpm"):
            return None
        return _reject_bool_number(value, info)

    @field_validator(
        "breath_intake",
        "vulnerability_peak",
        "sustained_vowel",
        "minor_key_somber",
        mode="before",
    )
    @classmethod
    def _strict_bool_flags(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_non_bool(value, info)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.effort_tier is None:
            data.pop("effort_tier", None)
        if not self.minor_key_somber:
            data.pop("minor_key_somber", None)
        if self.pre_onset_silence_seconds is None:
            data.pop("pre_onset_silence_seconds", None)
        if not self.sustained_vowel:
            data.pop("sustained_vowel", None)
        if self.tempo_bpm is None:
            data.pop("tempo_bpm", None)
        return data


def effective_vocal_effort_tier(
    vd: VocalDynamics | None,
    fallback_intensity: float = 0.5,
) -> VocalEffortTier:
    """Resolve the active vocal effort tier from typed ``VocalDynamics`` and fallback intensity."""
    if vd is not None:
        if vd.delivery_regime == "belt":
            return "belt_peak"
        if vd.delivery_regime == "whisper":
            return "intimate"
        if vd.effort_tier is not None:
            return vd.effort_tier
        intensity = vd.intensity
    else:
        intensity = fallback_intensity
    eff = max(0.0, min(1.0, float(intensity))) if math.isfinite(float(intensity)) else 0.5
    if eff >= 0.72:
        return "belt_peak"
    if eff < 0.32:
        return "intimate"
    return "moderate"


class Shot(StrictModel):
    id: str
    index: int
    start: float
    end: float
    type: ShotType
    framing: Framing = Framing.MEDIUM
    section: str | None = Field(
        default=None, description="Song section this shot falls in, from the lyric tags."
    )
    chapter_id: str | None = Field(
        default=None, description="Parent chapter id when planned in long-form mix mode."
    )
    setting: str = Field(default="", description="Name of a set in the visual bible.")
    character: str | None = Field(
        default=None, description="Primary character id on camera / singing in this shot."
    )
    characters: list[str] = Field(
        default_factory=list,
        description="All character ids visible in this shot (for duets, two-shots, or bands).",
    )
    singers: list[str] = Field(
        default_factory=list,
        description=(
            "Character ids actively singing in this shot (1 for solo A or B, 2+ when singing "
            "together in unison/harmony; empty when not singing)."
        ),
    )
    wardrobe: str | None = Field(
        default=None, description="Wardrobe state id worn in the shot's first frame."
    )
    character_wardrobes: dict[str, str] = Field(
        default_factory=dict,
        description="Wardrobe state id per visible character in multi-character shots.",
    )
    prop_states: dict[str, str] = Field(
        default_factory=dict,
        description="Hero prop id -> PropDesign.states id shown in this shot.",
    )
    prop_placements: dict[str, PropPlacement] = Field(
        default_factory=dict,
        description=(
            "Hero prop id -> physical placement ('carried', 'mounted', or 'resting') "
            "tracked across consecutive shots in the same setting."
        ),
    )
    _held_prop_regressions: dict[str, tuple[str, str]] = PrivateAttr(default_factory=dict)
    lyrics: str = ""
    anchor_line: str = Field(
        default="",
        description="Step 4 emotional-thesis anchor line tagged onto this hero/eye-contact shot.",
    )
    visual_setup: str = Field(
        default="",
        description="Step 6 Setup tier ('A'-'E') active during this shot.",
    )
    music_direction_cues: list[str] = Field(
        default_factory=list,
        description=(
            "Deterministic musical/stem/CutFeatures/fatigue direction cues active on this shot."
        ),
    )
    vocal_dynamics: VocalDynamics | None = Field(
        default=None,
        description=(
            "Structured vocal-performance dynamics (delivery regime, breath intake, "
            "vulnerability peak, intensity) persisted at planning time for pure prompt rendering."
        ),
    )
    pre_beat_anticipation_frames: int = Field(
        default=0,
        ge=0,
        le=3,
        description=(
            "Step 5/7 pre-beat visual anticipation lead in frames (1-3 ahead of downbeat/impact)."
        ),
    )
    fallback_from: ShotType | None = Field(
        default=None,
        description="Set when the shot was converted from this type after it could not be made.",
    )
    user_locked_type: bool = Field(
        default=False,
        description=(
            "True when a creator explicitly chose or switched this shot's type, blocking "
            "automatic shot-type conversions."
        ),
    )
    intensity: float = 0.5
    still_prompt: str = ""
    motion_prompt: str = ""
    allow_cuts: bool = Field(
        default=False,
        description="Opt-in multi-angle montage mode: allows internal cuts inside this clip.",
    )
    coverage_group: str | None = Field(
        default=None,
        description=(
            "Optional identifier grouping 2-3 shared A/B/C coverage takes that are "
            "beat-locked and intercut together at assembly time."
        ),
    )
    coverage_cut_times: list[float] = Field(
        default_factory=list,
        max_length=32,
        description=(
            "Optional interior beat-locked cut timestamps (in song seconds) preserved when "
            "consolidating a rapid-cut burst into shared multi-take coverage clips."
        ),
    )
    internal_cuts: list[SubCutBlock] = Field(
        default_factory=list,
        max_length=16,
        description=(
            "Optional beat-timestamped internal sub-cuts rendered inside one clip when the "
            "active video workflow profile declares capabilities.supports_internal_cuts."
        ),
    )
    props: list[str] = Field(
        default_factory=list,
        description="Recurring hero prop ids or names visible in this shot.",
    )
    previz_video: str | None = Field(
        default=None,
        description="Optional 3D blocking / previz video path guiding camera motion and staging.",
    )
    previz_depth_video: str | None = Field(
        default=None,
        description=(
            "Optional linear view-space depth pass rendered alongside previz_video "
            "(white=near, black=far; inspired by heroesjouney/aimoviestudiov2)."
        ),
    )
    previz_mapping: str = Field(
        default="",
        description="Stand-in mapping from blocking shapes in previz_video to real subjects/props.",
    )
    previz_frame: str | None = Field(
        default=None,
        description=(
            "Optional project-relative keyframe PNG extracted from previz_video to guide still "
            "framing and camera blocking when no manual sketch_image is attached."
        ),
    )
    sketch_image: str | None = Field(
        default=None,
        description=(
            "Optional project-relative rough sketch or framing guide image "
            "(lightweight alternative to 3D blocking previz) locking still framing and blocking."
        ),
    )
    sketch_guidance: str = Field(
        default="",
        description=(
            "Optional spatial framing/blocking summary extracted from sketch_image for prompt "
            "conditioning when the workflow has no sketch_image binding."
        ),
    )
    plate_angle: PlateAngle | None = Field(
        default=None,
        description=(
            "Optional set plate turnaround angle ('wide', 'reverse', 'side', 'detail') "
            "overriding automatic framing/prompt selection."
        ),
    )
    draft_grid_sheet: str | None = Field(
        default=None,
        description=(
            "Optional project-relative section storyboard contact sheet containing this shot."
        ),
    )
    continuity: ContinuityMode = Field(
        default=ContinuityMode.CUT,
        description="Shot continuity link to the preceding shot ('cut', 'reframe', or 'continue').",
    )
    transition_in: Literal["cut", "blend", "whip", "whip_right", "flash", "dip_black"] | None = (
        Field(
            default=None,
            description=(
                "Transition from the previous shot into this one; null uses video.transition. Set "
                "per cut by the scored cutter's transition typing."
            ),
        )
    )
    end_frame_path: str | None = Field(
        default=None,
        description="Optional target end-frame image path for first/last-frame (FLF2V) workflows.",
    )
    flf2v_static_pin: bool = Field(
        default=False,
        description="Opt-in FLF2V pin (end_image = start_image) for locked-off ambient shots.",
    )
    camera_path_zoom: float | None = Field(
        default=None,
        gt=1.0,
        le=3.0,
        allow_inf_nan=False,
        description=(
            "Optional Lanczos zoom factor for an auto-generated end-frame camera-path guide on "
            "empty wide shots (inspired by afj176/open-cinema-studio)."
        ),
    )
    sfx_path: str | None = Field(
        default=None,
        description=(
            "Optional project-relative diegetic SFX/foley audio file leveled and blended over "
            "the music track with smooth ducking during assembly."
        ),
    )
    sfx_gain_db: float = Field(
        default=0.0,
        ge=-40.0,
        le=24.0,
        allow_inf_nan=False,
        description="Playback gain in dB for shot.sfx_path after active-RMS leveling.",
    )
    sfx_duck_db: float = Field(
        default=-6.0,
        ge=-40.0,
        le=0.0,
        allow_inf_nan=False,
        description="Music ducking attenuation in dB while shot.sfx_path plays.",
    )
    camera_angle: str = Field(
        default="",
        description=(
            "Optional planned camera angle descriptor (e.g. 'low three-quarter', 'eye-level')."
        ),
    )
    camera_side: Literal["", "left", "center", "right"] = Field(
        default="",
        description="Optional planned camera side placement relative to the subject.",
    )
    look_direction: Literal["", "screen_left", "screen_right", "camera"] = Field(
        default="",
        description=(
            "Optional primary subject eyeline direction ('screen_left', 'screen_right', or "
            "'camera') for 180-degree shot/reverse-shot continuity."
        ),
    )
    ots_shoulder: Literal["", "left", "right"] = Field(
        default="",
        description=(
            "Optional foreground shoulder side ('left' or 'right') on over-the-shoulder shots "
            "for 180-degree axis enforcement."
        ),
    )
    workflow_class: Literal["", "hero", "standard", "broll"] = Field(
        default="",
        description="Optional workflow routing tier ('hero', 'standard', or 'broll').",
    )
    motion_speed: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Optional motion speed multiplier hint for video generation.",
    )
    driving_video: str | None = Field(
        default=None,
        description="Optional project-relative driving motion video path.",
    )
    driving_video_prompt: str | None = Field(
        default=None,
        description=(
            "Optional styling/relighting prompt dedicated to driving_video shots, kept separate "
            "from autonomous retry overrides."
        ),
    )
    driving_video_bpm: float | None = Field(
        default=None,
        gt=20.0,
        le=300.0,
        allow_inf_nan=False,
        description="Optional known native tempo (BPM) of shot.driving_video.",
    )
    driving_video_beat_offset: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Optional beat phase offset in seconds inside shot.driving_video.",
    )
    driving_video_retime: bool | None = Field(
        default=None,
        description=(
            "Override video.driving_video_retime for this shot (null defers to project config)."
        ),
    )
    lock_mouth: bool = Field(
        default=False,
        description="Keep the subject's mouth closed and steady during non-singing shots.",
    )
    image_role: ImageRole | None = Field(
        default=None,
        description="Semantic image generation role used by capability-based profile routing.",
    )
    video_role: VideoRole | None = Field(
        default=None,
        description="Semantic video generation role used by capability-based profile routing.",
    )
    palette_mode: PaletteMode | None = Field(
        default=None,
        description="Optional color mood directive ('gray', 'blue', 'warm', or 'memory').",
    )
    is_flashback: bool = Field(
        default=False,
        description=(
            "True when this shot depicts a flashback, memory, or earlier timeline "
            "(permits backtracking to an earlier wardrobe state without resetting continuity)."
        ),
    )
    anchor_asset_ids: list[str] = Field(
        default_factory=list,
        description="Approved anchor asset identifiers or relative paths pinned to this shot.",
    )
    requires_audio_input: bool = Field(
        default=False,
        description="Whether video generation requires an audio stem/video input.",
    )
    requires_multi_image_ref: bool = Field(
        default=False,
        description="Whether still generation requires multi-image reference conditioning.",
    )
    requires_first_last_frame: bool = Field(
        default=False,
        description="Whether video generation requires first-and-last frame conditioning.",
    )
    requires_layout_sketch: bool = Field(
        default=False,
        description="Whether still generation requires layout sketch conditioning.",
    )
    image_profile_override: str | None = Field(
        default=None,
        description="Explicit profile id override for still generation.",
    )
    video_profile_override: str | None = Field(
        default=None,
        description="Explicit profile id override for video generation.",
    )
    image_profile: str | None = Field(
        default=None,
        description="Profile id used to render the latest still attempt.",
    )
    video_profile: str | None = Field(
        default=None,
        description="Profile id used to render the latest video attempt.",
    )
    post_recolor_mask: str | None = Field(
        default=None,
        description="Optional project-relative grayscale mask image for assembly-time recoloring.",
    )
    post_recolor_hex: str | None = Field(
        default=None,
        description="Optional '#RRGGBB' target tint color for assembly-time masked recoloring.",
    )
    composited_surface: Literal["screen", "mirror", "sign"] | None = Field(
        default=None,
        description=(
            "Reserve a visible screen, mirror, or sign surface as cleanly blank/neutral for "
            "downstream 4-corner planar post-production compositing."
        ),
    )
    tail_cutaway_at_seconds: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Optional opt-in clip-relative cutaway timestamp (seconds from shot start) where "
            "assembly covers a trailing post-vocal tail with a B-roll shot."
        ),
    )
    tail_cutaway_source_shot_id: str | None = Field(
        default=None,
        description=(
            "Optional explicit B-roll/non-lipsync shot id used to cover the trailing tail after "
            "tail_cutaway_at_seconds; when null, assembly picks the nearest eligible B-roll clip."
        ),
    )
    audio_slice: AudioSlice
    num_frames: int = Field(ge=0)
    still: AssetState = Field(default_factory=AssetState)
    video: AssetState = Field(default_factory=AssetState)
    review: Review = Field(default_factory=Review)
    rejection_count: int = Field(
        default=0,
        ge=0,
        description=(
            "How many times a reviewer has rejected this shot. Unlike review.decision, which the "
            "runner clears when the shot regenerates, this survives regeneration."
        ),
    )

    still_restarts: int = Field(
        default=0,
        ge=0,
        description=(
            "Times this shot restarted from a new still after its video used up its attempts "
            "(retry.keep_still_on_video_fail false), capped by retry.max_still_restarts."
        ),
    )
    spec: ShotSpec | None = Field(
        default=None,
        description="Hybrid v2.0 structured shot specification (typed axes + bounded prose).",
    )
    raw_override: RawPromptOverride | None = Field(
        default=None,
        description=(
            "Optional raw-prompt escape hatch; bypasses structured rendering while still "
            "enforcing Tier 0 Hard Constraints."
        ),
    )
    field_edit_counts: dict[str, int] = Field(
        default_factory=dict,
        description="Per-field structural QC edit counter for budget enforcement (<=2/field).",
    )
    applied_edit_fingerprints: list[str] = Field(
        default_factory=list,
        description="History of applied structural QC field-edit fingerprints to prevent cycles.",
    )
    prompt_audit_findings: list[PromptAuditFinding] = Field(
        default_factory=list,
        description="Persisted composed-prompt audit findings and advisories for this shot.",
    )
    qc_retry_cost_usd: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description="Cumulative estimated QC retry cost (USD) spent on this shot.",
    )

    @field_validator(
        "rejection_count",
        "still_restarts",
        "qc_retry_cost_usd",
        "motion_speed",
        "driving_video_bpm",
        "driving_video_beat_offset",
        "tail_cutaway_at_seconds",
        mode="before",
    )
    @classmethod
    def _reject_bool_counts(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must be a number, not a boolean.")
        return value

    @field_validator("tail_cutaway_source_shot_id")
    @classmethod
    def _check_tail_cutaway_source_shot_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        return validate_safe_id(cleaned, "tail_cutaway_source_shot_id")

    @field_validator("coverage_group")
    @classmethod
    def _validate_coverage_group(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        return validate_safe_id(cleaned, "coverage_group")

    @field_validator("coverage_cut_times", mode="before")
    @classmethod
    def _validate_coverage_cut_times(cls, value: Any) -> Any:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("coverage_cut_times must be a list of timestamps.")
        cleaned: list[float] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError("coverage_cut_times entries must be finite numbers.")
            f = float(item)
            if not math.isfinite(f) or f < 0.0:
                raise ValueError("coverage_cut_times entries must be non-negative finite numbers.")
            cleaned.append(f)
        return sorted(set(cleaned))

    @field_validator("driving_video_retime", mode="before")
    @classmethod
    def _reject_non_bool_driving_video_retime(cls, value: Any, info: ValidationInfo) -> Any:
        if value is None:
            return None
        return _reject_non_bool(value, info)

    @field_validator("camera_angle")
    @classmethod
    def _sanitize_camera_angle(cls, value: str) -> str:
        return sanitize_prompt_text(value, max_chars=120)

    @field_validator("end_frame_path")
    @classmethod
    def _check_end_frame_path(cls, value: str | None) -> str | None:
        return validate_relative_asset_path(value, "end_frame_path")

    @field_validator("previz_frame")
    @classmethod
    def _check_previz_frame(cls, value: str | None) -> str | None:
        return validate_relative_asset_path(value, "previz_frame")

    @field_validator("driving_video")
    @classmethod
    def _check_driving_video(cls, value: str | None) -> str | None:
        return validate_relative_asset_path(value, "driving_video")

    @field_validator("driving_video_prompt")
    @classmethod
    def _sanitize_driving_video_prompt(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = sanitize_prompt_text(value, max_chars=2000)
        return cleaned or None

    @field_validator("palette_mode", mode="before")
    @classmethod
    def _normalize_palette_mode(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("anchor_asset_ids")
    @classmethod
    def _check_anchor_asset_ids(cls, value: list[str]) -> list[str]:
        return [validate_anchor_asset_id(item) for item in value]

    @field_validator(
        "requires_audio_input",
        "requires_multi_image_ref",
        "requires_first_last_frame",
        "requires_layout_sketch",
        mode="before",
    )
    @classmethod
    def _reject_non_bool_requirement_flags(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_non_bool(value, info)

    @field_validator(
        "image_profile_override",
        "video_profile_override",
        "image_profile",
        "video_profile",
    )
    @classmethod
    def _check_shot_profile_ids(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        return validate_safe_id(value, info.field_name or "profile id")

    @field_validator("post_recolor_mask")
    @classmethod
    def _check_post_recolor_mask(cls, value: str | None) -> str | None:
        return validate_relative_asset_path(value, "post_recolor_mask")

    @field_validator("post_recolor_hex")
    @classmethod
    def _check_post_recolor_hex(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
            raise ValueError("Invalid post_recolor_hex: must not contain control characters.")
        code = value.strip(" ")
        if not _HEX_COLOR_RE.match(code):
            raise ValueError(
                f"Invalid post_recolor_hex {value!r}: expected '#RRGGBB' (6 hex digits)."
            )
        return code

    @field_validator("composited_surface", mode="before")
    @classmethod
    def _normalize_composited_surface(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip().lower()
            return cleaned or None
        return value

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        for key in (
            "image_role",
            "video_role",
            "palette_mode",
            "image_profile_override",
            "video_profile_override",
            "image_profile",
            "video_profile",
            "post_recolor_mask",
            "post_recolor_hex",
            "driving_video_bpm",
            "driving_video_beat_offset",
            "driving_video_retime",
            "driving_video_prompt",
            "spec",
            "raw_override",
            "vocal_dynamics",
            "composited_surface",
            "tail_cutaway_at_seconds",
            "tail_cutaway_source_shot_id",
        ):
            if data.get(key) is None:
                data.pop(key, None)
        if not data.get("field_edit_counts"):
            data.pop("field_edit_counts", None)
        if not data.get("applied_edit_fingerprints"):
            data.pop("applied_edit_fingerprints", None)
        if not data.get("qc_retry_cost_usd"):
            data.pop("qc_retry_cost_usd", None)
        if not data.get("anchor_asset_ids"):
            data.pop("anchor_asset_ids", None)
        if not data.get("prop_states"):
            data.pop("prop_states", None)
        if not data.get("prop_placements"):
            data.pop("prop_placements", None)
        if not data.get("prompt_audit_findings"):
            data.pop("prompt_audit_findings", None)
        for key in (
            "requires_audio_input",
            "requires_multi_image_ref",
            "requires_first_last_frame",
            "requires_layout_sketch",
            "user_locked_type",
            "flf2v_static_pin",
        ):
            if not data.get(key):
                data.pop(key, None)
        return data

    @field_validator("user_locked_type", mode="before")
    @classmethod
    def _reject_non_bool_user_locked_type(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_non_bool(value, info)

    @field_validator("pre_beat_anticipation_frames", mode="before")
    @classmethod
    def _reject_bool_anticipation(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_safe_id(value, "shot id")

    @model_validator(mode="after")
    def _backfill_legacy_spec(self) -> Shot:
        """One-way v1 -> v2 backfill so every loaded ``Shot`` carries a typed ``ShotSpec``.

        Fires only when ``spec is None`` (covering both ``Project.load_manifest`` and direct
        ``Manifest.model_validate`` / ``model_validate_json`` loaders without touching v2 shots).
        Also enforces modality bounds on ``retry_override`` and backfills legacy relight prompts
        into ``driving_video_prompt``.
        """
        if self.spec is None:
            self.spec = migrate_legacy_shot(self)
            if self.spec.framing is not None and self.framing is not self.spec.framing:
                update_shot_spec(self, framing=self.spec.framing)
        if self.still.retry_override is not None:
            self.still.retry_override = sanitize_retry_override_for_kind(
                AssetKind.STILL, self.still.retry_override, shot_id=self.id
            )
        if self.video.retry_override is not None:
            self.video.retry_override = sanitize_retry_override_for_kind(
                AssetKind.VIDEO, self.video.retry_override, shot_id=self.id
            )
        # Load-time backfill for legacy persisted relit shots using video.prompt_override.
        if (
            self.driving_video
            and self.driving_video_prompt is None
            and any(
                isinstance(att.params, dict) and att.params.get("relight_prompt")
                for att in self.video.attempts
            )
        ):
            legacy_relight = (self.video.prompt_override or "").strip()
            if not legacy_relight:
                for att in reversed(self.video.attempts):
                    val = att.params.get("relight_prompt") if isinstance(att.params, dict) else None
                    if isinstance(val, str) and val.strip():
                        legacy_relight = val.strip()
                        break
            if legacy_relight:
                cleaned_relight = sanitize_prompt_text(legacy_relight, max_chars=2000)
                if cleaned_relight:
                    self.driving_video_prompt = cleaned_relight
                    if (self.video.prompt_override or "").strip() == legacy_relight:
                        self.video.prompt_override = None
        return self

    @model_validator(mode="after")
    def _check_timeline(self) -> Shot:
        """Reject a backwards shot span.

        ``frame_counts`` turns ``end < start`` into a negative frame count, assembly silently
        drops the shot, and every later shot then plays early — the finished video drifts out of
        sync with the music with no error anywhere. Catch it where it is still fixable.
        """
        if self.start < 0.0:
            raise ValueError(f"Shot {self.id!r} start ({self.start}) must not be negative.")
        if self.end < self.start:
            raise ValueError(
                f"Shot {self.id!r} end ({self.end}) must not be before start ({self.start})."
            )
        return self

    @field_validator("chapter_id")
    @classmethod
    def _check_chapter_id(cls, value: str | None) -> str | None:
        return validate_safe_id(value, "chapter id") if value is not None else None

    @field_validator("character")
    @classmethod
    def _check_character(cls, value: str | None) -> str | None:
        return validate_safe_id(value, "character id") if value is not None else None

    @field_validator("characters", "singers")
    @classmethod
    def _check_characters(cls, value: list[str]) -> list[str]:
        return [validate_safe_id(item, "character id") for item in value]

    @field_validator("wardrobe")
    @classmethod
    def _check_wardrobe(cls, value: str | None) -> str | None:
        return validate_safe_id(value, "wardrobe state id") if value is not None else None

    @field_validator("character_wardrobes")
    @classmethod
    def _check_character_wardrobes(cls, value: dict[str, str]) -> dict[str, str]:
        for char_id, state_id in value.items():
            validate_safe_id(char_id, "character id")
            validate_safe_id(state_id, "wardrobe state id")
        return value

    @property
    def duration(self) -> float:
        return self.end - self.start

    def is_opening_at(self, opening_seconds: float = DEFAULT_OPENING_SECONDS) -> bool:
        """True when the shot starts inside ``[0.0, opening_seconds)``."""
        if (
            isinstance(opening_seconds, bool)
            or not math.isfinite(opening_seconds)
            or opening_seconds <= 0.0
        ):
            return False
        return self.start < opening_seconds

    @property
    def is_opening(self) -> bool:
        """True when the shot starts within the default 8-second opening hook window."""
        return self.is_opening_at(DEFAULT_OPENING_SECONDS)

    def asset(self, kind: AssetKind) -> AssetState:
        return self.still if kind is AssetKind.STILL else self.video


def migrate_legacy_shot(shot: Shot) -> ShotSpec:
    """One-way v1 -> v2 ``ShotSpec`` backfill for legacy shots loaded with ``spec=None``."""
    from mvdirector.planning.compiled import migrate_legacy_shot as _migrate

    return _migrate(shot)


def current_motion_facts(
    spec: ShotSpec | None,
    *,
    still_scene: str | None = None,
    motion_action: str | None = None,
) -> MotionFacts | None:
    """Return ``spec.motion_facts`` only while they still describe the given (or spec's) prose."""
    if spec is None or spec.motion_facts is None:
        return None
    eff_still = spec.still_scene if still_scene is None else still_scene
    eff_motion = spec.motion_action if motion_action is None else motion_action
    if not spec.motion_facts.describes(eff_still, eff_motion):
        return None
    return spec.motion_facts


def motion_facts_rule_out_travel(
    spec: ShotSpec | None,
    motion_text: str | None = None,
    *,
    still_text: str | None = None,
) -> bool:
    """True when typed locomotion or current motion_facts say the subject stays put.

    Lets stationary lip-sync guards skip word-list travel detection, which misreads nouns such as
    "running board" as the subject running. Typed ``subject_locomotion`` applies only when
    ``motion_text`` matches ``spec.motion_action`` (or is omitted); facts that report travel, or
    describe other prose, leave legacy detection in charge.
    """
    if (
        spec is not None
        and spec.subject_locomotion is not None
        and (motion_text is None or motion_text.strip() == (spec.motion_action or "").strip())
    ):
        if spec.subject_locomotion not in ("stationary", "in_place"):
            return False
        probe_text = motion_text if motion_text is not None else (spec.motion_action or "")
        if probe_text:
            from mvdirector.planning.resolver import find_camera_move_matches

            if find_camera_move_matches(probe_text, include_static=False, include_negated=False):
                return False
        return True
    facts = current_motion_facts(spec, still_scene=still_text, motion_action=motion_text)
    if facts is None:
        return False
    return facts.travel in (SubjectTravel.NONE, SubjectTravel.IN_PLACE)


def update_shot_spec(shot: Shot, **updates: Any) -> ShotSpec:
    """Update ``shot.spec`` and sync legacy export fields strictly one-way.

    Never writes full compiled prompts back into ``still_prompt`` or ``motion_prompt``, and always
    validates updated fields through ``ShotSpec`` rather than mutating in place.
    """
    base = shot.spec if shot.spec is not None else migrate_legacy_shot(shot)
    clean_updates = dict(updates)
    if clean_updates:
        payload = {field: getattr(base, field) for field in ShotSpec.model_fields}
        payload.update(clean_updates)
        updated = ShotSpec.model_validate(payload)
    else:
        updated = base
    shot.spec = updated
    if "framing" in clean_updates and updated.framing is not None:
        shot.framing = updated.framing
    if "still_scene" in clean_updates:
        shot.still_prompt = updated.still_scene
    if "motion_action" in clean_updates:
        shot.motion_prompt = updated.motion_action
    if "camera_angle" in clean_updates:
        shot.camera_angle = (
            ""
            if updated.camera_angle in (None, CameraAnglePreset.EYE_LEVEL)
            else updated.camera_angle.value.replace("_", " ")
        )
    if "is_flashback" in clean_updates:
        shot.is_flashback = updated.is_flashback
    return updated


def wardrobe_source_fingerprint(description: str, accessories: Sequence[str] = ()) -> str:
    """Stable fingerprint of ``WardrobeState.description`` + ``accessories`` (case/ws-folded)."""
    norm_desc = " ".join((description or "").split()).casefold()
    norm_acc = "\x1e".join(
        " ".join((a or "").split()).casefold() for a in accessories if (a or "").strip()
    )
    return hashlib.sha256(f"{norm_desc}\x1f{norm_acc}".encode()).hexdigest()[:16]


class WardrobeState(StrictModel):
    id: str
    description: str = Field(
        description="Everything worn in this state, including what is absent (e.g. 'no cape')."
    )
    upper_body: str = Field(
        default="",
        description=(
            "Complete chest-up look for tight framings (collar/neckline, shoulders, sleeves, "
            "and any chest-up/headwear/ear/neck accessories for this state; omit lower-body "
            "garments, footwear, waistbands, and full-length hems)."
        ),
    )
    upper_body_source_hash: str = Field(
        default="",
        description=(
            "Optional wardrobe_source_fingerprint() stamped when upper_body is planner-generated; "
            "if set and no longer matching description/accessories, callers fall back cleanly."
        ),
    )
    accessories: list[str] = Field(
        default_factory=list,
        description=(
            "State-bound removable accessories, hair ornaments, headwear, eyewear, or outerwear "
            "worn ONLY in states that declare them (never permanent physical traits)."
        ),
    )

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_safe_id(value, "wardrobe state id")

    @field_validator("upper_body", mode="before")
    @classmethod
    def _clean_upper_body(cls, value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError(f"upper_body must be a string, not {type(value).__name__}.")
        return sanitize_prompt_text(value, max_chars=300)

    @field_validator("upper_body_source_hash", mode="before")
    @classmethod
    def _clean_upper_body_source_hash(cls, value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError(
                f"upper_body_source_hash must be a string, not {type(value).__name__}."
            )
        return value.strip()

    @field_validator("accessories", mode="before")
    @classmethod
    def _clean_accessories(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw: Any = [part for part in re.split(r"[,;\n\r]+", value) if part.strip()]
        else:
            raw = value
        return sanitize_rule_list(raw, field_name="accessories", max_items=16, max_chars=80)

    def valid_upper_body(self) -> str:
        """Return ``upper_body`` when present and not invalidated by a stale source hash."""
        clean = self.upper_body.strip()
        if not clean:
            return ""
        if self.upper_body_source_hash and (
            self.upper_body_source_hash
            != wardrobe_source_fingerprint(self.description, self.accessories)
        ):
            return ""
        return clean

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        for key in ("upper_body", "upper_body_source_hash"):
            if not data.get(key):
                data.pop(key, None)
        return data


PANEL_NAMES = ("front", "profile", "three_quarter", "face")
COLUMNS_PANEL_NAMES = ("face", "profile", "front", "back")
HEADLESS_3PANEL_NAMES = ("front", "side", "back")
PLATE_ANGLE_NAMES = ("wide", "reverse", "side", "detail")
PlatePanelSource = Literal["original", "ai_generated"]
ReferenceLayout = Literal["row", "grid", "columns", "headless_3panel"]
BASE_STATE = "base"  # reference key used when a character has no wardrobe states


class ReferenceSet(StrictModel):
    """A locked character reference sheet and the panels cut from it."""

    sheet: str | None = Field(default=None, description="The locked reference sheet image.")
    panels: dict[str, str] = Field(
        default_factory=dict,
        description="Panel crops cut from the sheet (front, profile, three_quarter, face, back).",
    )
    video: str | None = Field(
        default=None,
        description="Optional locked silent turnaround and expression reference video.",
    )
    layout: ReferenceLayout | None = Field(
        default=None,
        description=(
            "Sheet layout used to slice this reference ('row', 'grid', 'columns', or "
            "'headless_3panel'), or null when locked as a single unsplit portrait."
        ),
    )

    def panel(self, name: str) -> str | None:
        """A panel path. The whole sheet stands in for the front panel when none was cut."""
        return self.panels.get(name) or (self.sheet if name == "front" else None)

    def identity_images(self) -> list[str]:
        """Panels whose faces are reliable identity anchors (profile faces are not)."""
        paths = [self.panels[n] for n in ("face", "front", "three_quarter") if n in self.panels]
        return paths or ([self.sheet] if self.sheet else [])


def _normalize_scale_text(value: Any, *, max_len: int, field_name: str) -> str:
    """Validate and sanitize a comparative scale anchor or bounds string."""
    if value is None:
        return ""
    if isinstance(value, (bool, dict, list, tuple, set)):
        raise ValueError(f"{field_name} must be a string, not {type(value).__name__}.")
    text = "".join(ch if (ch >= " " and ch != "\x7f") else " " for ch in str(value))
    return " ".join(text.split())[:max_len]


class Character(StrictModel):
    name: str = Field(default="", description="Display name or role of the character.")
    appearance: str = Field(
        default="", description="Permanent look: face, hair, makeup, build, marks. No clothing."
    )
    age: str = Field(
        default="",
        description=(
            "Single locked apparent age or narrow range (e.g. '19', 'early 20s', 'mid 40s'; "
            "never a multi-decade span on one character sheet). Overrides age cues in 'appearance' "
            "when choosing age-appropriate skin-realism wording."
        ),
    )
    invariants: str = Field(
        default="",
        description=(
            "Permanent physical traits written into every still of this character and retained "
            "across ALL wardrobe states (scars, freckles, eye color, tattoos, base hair/build — "
            "never removable outerwear or state-bound accessories, which belong in "
            "wardrobe[].accessories, and never handheld hero props or instruments declared in "
            "visual_bible.props so turnaround sheets stay prop-free)."
        ),
    )
    hand_invariants: str = Field(
        default="",
        description=(
            "Permanent marks on the hands or wrists (rings, hand tattoos, nail art), kept apart "
            "from invariants so face-only shots never pull the hands into frame to show them."
        ),
    )
    scale_anchor: str = Field(
        default="",
        description=(
            "Comparative stature/build anchor relative to doorways, furniture, or co-stars "
            "(e.g. 'compact child stature reaching adult waist height')."
        ),
    )
    role_aliases: list[str] = Field(
        default_factory=list,
        description=(
            "Explicit short role nouns or nicknames used to refer to this character in shot "
            "prose (e.g. ['violinist'], ['stranger']), avoiding dictionary-based title parsing."
        ),
    )
    is_nonhuman_or_stylized: bool = Field(
        default=False,
        description=(
            "Typed flag marking non-human, masked, puppet, robotic, or heavily stylized "
            "characters whose faces should not be penalized by human face detectors."
        ),
    )
    parent_character: str | None = Field(
        default=None,
        description="Optional character id whose locked base sheet this base sheet edits.",
    )
    wardrobe: list[WardrobeState] = Field(
        default_factory=list, description="Costume states in the order they appear in the song."
    )
    references: dict[str, ReferenceSet] = Field(
        default_factory=dict,
        description="Locked reference sheets, keyed by wardrobe state id ('base' if none).",
    )

    @field_validator("scale_anchor", mode="before")
    @classmethod
    def _normalize_scale_anchor(cls, value: Any) -> str:
        return _normalize_scale_text(value, max_len=160, field_name="Character.scale_anchor")

    @field_validator("role_aliases", mode="before")
    @classmethod
    def _clean_role_aliases(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw: Any = [part for part in re.split(r"[,;\n\r]+", value) if part.strip()]
        else:
            raw = value
        cleaned = sanitize_rule_list(raw, field_name="role_aliases", max_items=8, max_chars=40)
        deduped: list[str] = []
        seen: set[str] = set()
        for alias in cleaned:
            norm = re.sub(r"^(?:the|an?)\s+", "", alias.strip(), flags=re.IGNORECASE).strip()
            folded = " ".join(ascii_fold(norm).casefold().split())
            if len(folded) < 3 or not re.fullmatch(r"[a-z][a-z'\u2019 -]*[a-z]", folded):
                continue
            if folded not in seen:
                seen.add(folded)
                deduped.append(norm)
        return deduped

    @field_validator("is_nonhuman_or_stylized", mode="before")
    @classmethod
    def _check_is_nonhuman(cls, value: Any, info: ValidationInfo) -> bool:
        return _reject_non_bool(value, info)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if not self.hand_invariants:
            data.pop("hand_invariants", None)
        if not self.scale_anchor:
            data.pop("scale_anchor", None)
        if not self.role_aliases:
            data.pop("role_aliases", None)
        if not self.is_nonhuman_or_stylized:
            data.pop("is_nonhuman_or_stylized", None)
        return data

    @field_validator("parent_character")
    @classmethod
    def _check_parent_character(cls, value: str | None) -> str | None:
        return validate_safe_id(value, "parent character id") if value is not None else None

    @field_validator("references")
    @classmethod
    def _check_reference_keys(cls, value: dict[str, ReferenceSet]) -> dict[str, ReferenceSet]:
        for key in value:
            validate_safe_id(key, "reference key")
        return value

    @property
    def wardrobe_ids(self) -> list[str]:
        return [state.id for state in self.wardrobe]

    def state(self, state_id: str | None) -> WardrobeState | None:
        return next((w for w in self.wardrobe if w.id == state_id), None)

    def state_accessories(self, state_id: str | None) -> list[str]:
        """Return active state-bound accessories for ``state_id`` (defaulting to first state)."""
        state = (
            self.state(state_id)
            if state_id and state_id != BASE_STATE
            else (self.wardrobe[0] if self.wardrobe else None)
        )
        return list(state.accessories) if state is not None else []

    def describe(self, state_id: str | None) -> str:
        """Appearance plus the costume for ``state_id``, as sent in generation prompts."""
        state = self.state(state_id)
        if state is None:
            return self.appearance
        desc = state.description
        if state.accessories:
            from mvdirector.planning.wardrobe import merge_active_accessories_into_description

            desc = merge_active_accessories_into_description(desc, state.accessories)
        return f"{self.appearance} Wearing: {desc}".strip()

    @property
    def all_invariants(self) -> str:
        """``invariants`` plus ``hand_invariants``, for prompts that always show the hands."""
        parts = [t.strip().rstrip(".;:, ") for t in (self.invariants, self.hand_invariants)]
        return "; ".join(p for p in parts if p)

    def pinned(self) -> str:
        """``invariants`` trimmed of surrounding space and trailing sentence punctuation."""
        return self.invariants.strip().rstrip(".;:, ").strip()

    def portrait_text(self) -> str:
        """Description for the base reference sheet: appearance in the first costume."""
        return self.describe(self.wardrobe[0].id if self.wardrobe else None)

    # ---- reference sheets

    def reference_key(self, state_id: str | None) -> str:
        """The key a sheet for ``state_id`` is stored under."""
        if state_id:
            return state_id
        return self.wardrobe[0].id if self.wardrobe else BASE_STATE

    @property
    def default_reference(self) -> ReferenceSet | None:
        """The base sheet: the first costume's, or the single one for a one-costume character."""
        if self.wardrobe and self.wardrobe[0].id in self.references:
            return self.references[self.wardrobe[0].id]
        return self.references.get(BASE_STATE)

    def reference_for(self, state_id: str | None) -> ReferenceSet | None:
        """The sheet for a wardrobe state, falling back to the base sheet."""
        if state_id and state_id in self.references:
            return self.references[state_id]
        return self.default_reference

    def states_without_reference(self, used: Collection[str | None]) -> list[str]:
        """Wardrobe states in ``used`` that have no sheet of their own."""
        missing = []
        for index, state in enumerate(self.wardrobe):
            if state.id not in used or state.id in self.references:
                continue
            if index == 0 and self.default_reference is not None:
                continue  # a base sheet (including a migrated portrait) covers the first costume
            missing.append(state.id)
        return missing


class SetDesign(StrictModel):
    name: str
    sections: list[str] = Field(
        default_factory=list, description="Parts of the song this set is used for."
    )
    description: str = Field(
        default="",
        description=(
            "Single-vantage visual description of the set (either interior OR exterior, never "
            "mixing both outer hull and full interior of an enclosed vehicle or building)."
        ),
    )
    scale_bounds: str = Field(
        default="",
        description=(
            "Spatial volume and fixed-fixture scale bounds relative to a standing performer "
            "(e.g. 'compact 4m x 5m room with low 2.6m ceiling and waist-high workbench')."
        ),
    )
    is_exterior: bool | None = Field(
        default=None,
        description="Typed exterior/interior flag so exterior sets never inherit indoor lighting.",
    )
    inhabited_background: bool | None = Field(
        default=None,
        description=(
            "Optional typed flag: true when this setting is a public, social, or communal space "
            "that naturally holds soft-focus anonymous background figures on non-close-up "
            "narrative/establishing shots unless a shot opts into solitude; false when private, "
            "empty, or deserted."
        ),
    )
    lighting: str = Field(
        default="",
        description=(
            "ONE fixed time of day and lighting state overriding global bible lighting "
            "(never mix two times of day such as dusk and night in one set)."
        ),
    )
    lighting_polarity: LightingPolarity | None = Field(
        default=None,
        description="Typed lighting polarity for this set.",
    )
    weather: SetWeather | None = Field(
        default=None,
        description=(
            "Typed weather and wetness state for exterior sets, rendered identically on wide shots "
            "and close-ups (e.g. post_rain_wet: wet ground, no falling rain, damp hair)."
        ),
    )
    set_dressing: list[str] = Field(
        default_factory=list,
        description=(
            "Static environmental or tabletop set-dressing items physically inside this exact "
            "camera vantage only (never indoor inserts in an exterior set or movable hero props)."
        ),
    )
    movement: str = Field(default="", description="How the singer moves and the camera works here.")
    parent_set: str | None = Field(
        default=None,
        description="Optional set name whose locked plate this set's plate is edited from.",
    )
    plate: str | None = Field(
        default=None, description="Locked image of the empty location, used as a second reference."
    )
    plate_is_user_photo: bool = Field(
        default=False,
        description=(
            "True when the locked set plate is a real location photo uploaded by the creator, "
            "taking visual ground-truth precedence over pre-plan text descriptions and conflicting "
            "default exclusions during Vision QC."
        ),
    )
    sheet: str | None = Field(
        default=None,
        description="Optional locked 2x2 multi-angle turnaround sheet of the empty location.",
    )
    panels: dict[str, str] = Field(
        default_factory=dict,
        description="Cropped set plate panels keyed by angle (wide, reverse, side, detail).",
    )
    panel_sources: dict[str, PlatePanelSource] = Field(
        default_factory=dict,
        description=(
            "Per-angle provenance keyed by plate angle (wide, reverse, side, detail) "
            "with values 'original' (creator-uploaded photo) or 'ai_generated'."
        ),
    )
    spot_path: str | None = Field(
        default=None,
        description="Optional project-relative spatial/relighting spot plate path.",
    )

    @field_validator("panel_sources", mode="before")
    @classmethod
    def _validate_panel_sources(cls, value: Any) -> dict[str, str]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("panel_sources must be a mapping of angle name to provenance.")
        out: dict[str, str] = {}
        for raw_key, raw_val in value.items():
            if not isinstance(raw_key, str):
                raise ValueError(
                    f"panel_sources key must be a string, got {type(raw_key).__name__}"
                )
            key = raw_key.strip().lower()
            if key not in PLATE_ANGLE_NAMES:
                allowed = ", ".join(PLATE_ANGLE_NAMES)
                raise ValueError(f"Unknown plate angle {raw_key!r}; expected one of: {allowed}.")
            if not isinstance(raw_val, str):
                raise ValueError(
                    f"panel_sources value for '{key}' must be a string, "
                    f"got {type(raw_val).__name__}"
                )
            val = raw_val.strip().lower()
            if val not in ("original", "ai_generated"):
                raise ValueError(
                    f"Invalid panel_sources value {raw_val!r} for '{key}'; "
                    "expected 'original' or 'ai_generated'."
                )
            out[key] = val
        return out

    @field_validator("inhabited_background", mode="before")
    @classmethod
    def _check_inhabited_background_bool(cls, value: Any, info: ValidationInfo) -> Any:
        if value is None:
            return None
        return _reject_non_bool(value, info)

    @field_validator("scale_bounds", mode="before")
    @classmethod
    def _normalize_scale_bounds(cls, value: Any) -> str:
        return _normalize_scale_text(value, max_len=200, field_name="SetDesign.scale_bounds")

    @model_serializer(mode="wrap")
    def _serialize_weather(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Omit unset optional fields so manifests stay readable by workers without them.
        data: dict[str, Any] = handler(self)
        if data.get("weather") is None:
            data.pop("weather", None)
        if data.get("inhabited_background") is None:
            data.pop("inhabited_background", None)
        if not data.get("scale_bounds"):
            data.pop("scale_bounds", None)
        if not data.get("panel_sources"):
            data.pop("panel_sources", None)
        return data

    @field_validator("spot_path")
    @classmethod
    def _check_spot_path(cls, value: str | None) -> str | None:
        return validate_relative_asset_path(value, "spot_path")

    @field_validator("set_dressing", mode="before")
    @classmethod
    def _normalize_set_dressing(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            items = [p.strip() for p in value.split(",") if p.strip()]
        elif isinstance(value, list):
            items = [" ".join(str(item).split()) for item in value if str(item).strip()]
        else:
            return []
        seen: set[str] = set()
        out: list[str] = []
        for item in items:
            key = item.casefold()
            if key not in seen:
                seen.add(key)
                out.append(item[:160])
        return out[:12]

    def panel(self, angle: str | None = None) -> str | None:
        """Return the requested angle panel, falling back to primary plate or 'wide'."""
        if angle and angle in self.panels:
            return self.panels[angle]
        if self.plate:
            return self.plate
        if "wide" in self.panels:
            return self.panels["wide"]
        return next(iter(self.panels.values()), None)

    def has_user_photo_plate(self, angle: str | None = None) -> bool:
        """Return True when the requested angle (or set plate overall) is a creator photo."""
        if angle:
            norm = angle.strip().lower()
            source = self.panel_sources.get(norm)
            if source == "original":
                return True
            if source == "ai_generated":
                return bool(self.plate_is_user_photo)
        if self.plate_is_user_photo:
            return True
        if not self.plate:
            return any(src == "original" for src in self.panel_sources.values())
        return False


class PropState(StrictModel):
    """One look of a transforming hero prop (e.g. intact, igniting, burning, ash remnant)."""

    id: str
    description: str = Field(
        default="", description="Affirmative look of the prop in this state (form, surface, light)."
    )

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_safe_id(value, "prop state id")


class PropDesign(StrictModel):
    id: str
    name: str
    description: str = Field(
        default="",
        description=(
            "Purely affirmative physical form, materials, and scale in cm; describe paper, books, "
            "or placards as unmarked or abstract marks unless readable text is strictly essential."
        ),
    )
    scale_anchor: str = Field(
        default="",
        description=(
            "Comparative physical size relative to a human hand, body, or resting surface "
            "(e.g. 'fits in one palm, roughly 5 cm wide' or 'shoulder-height standing frame')."
        ),
    )
    condition_invariant: str = Field(
        default="",
        description=(
            "Locked surface/maintenance condition of a recurring instrument or hero set-piece "
            "that must hold across shots unless states[] explicitly transforms it (e.g. 'intact "
            "polished finish and taut hardware'). Prevents surrounding set decay from mutating "
            "the prop's material state."
        ),
    )
    is_plural: bool = Field(
        default=False,
        description="Whether this prop is naturally plural (e.g. gloves, boots) for clean grammar.",
    )
    sections: list[str] = Field(
        default_factory=list, description="Parts of the song where this prop appears."
    )
    plate: str | None = Field(
        default=None, description="Locked two-angle reference image of the prop."
    )
    states: list[PropState] = Field(
        default_factory=list,
        description=(
            "Chronological states of a transforming hero prop, earliest first "
            "(e.g. intact, igniting, burning, ash). Empty for a prop that never changes."
        ),
    )

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_safe_id(value, "prop id")

    def state_index(self, state_id: str | None) -> int | None:
        """Chronological position of ``state_id`` (id or loosely spelled id), or None."""
        key = _loose_key(state_id or "")
        if not key:
            return None
        for idx, state in enumerate(self.states):
            if _loose_key(state.id) == key:
                return idx
        return None

    @field_validator("scale_anchor", mode="before")
    @classmethod
    def _normalize_prop_scale_anchor(cls, value: Any) -> str:
        return _normalize_scale_text(value, max_len=160, field_name="PropDesign.scale_anchor")

    @field_validator("condition_invariant", mode="before")
    @classmethod
    def _normalize_prop_condition_invariant(cls, value: Any) -> str:
        return _normalize_scale_text(
            value, max_len=160, field_name="PropDesign.condition_invariant"
        )

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if not data.get("states"):
            data.pop("states", None)
        if not data.get("scale_anchor"):
            data.pop("scale_anchor", None)
        if not data.get("condition_invariant"):
            data.pop("condition_invariant", None)
        return data


def _loose_key(value: str) -> str:
    return "_".join(value.strip().lower().replace("-", " ").replace("_", " ").split())


class SectionBeat(StrictModel):
    """Emotional and narrative direction for one song section."""

    section: str = Field(description="Song section name matching the lyrics tags (e.g. 'Verse 1').")
    emotion: str = Field(
        default="",
        description="Emotional state or tension in this section.",
    )
    story_function: str = Field(
        default="",
        description=(
            "How this scene advances the overall story or emotional arc "
            "(e.g. setup, inciting turn, complication, escalation, climax, resolution)."
        ),
    )
    entry_state: str = Field(
        default="",
        description="Physical or emotional starting state handing off from the previous scene.",
    )
    visual_beat: str = Field(
        default="",
        description="What happens visually or narratively here to express the lyrics and music.",
    )
    blocking: str = Field(
        default="",
        description=(
            "Character spatial staging and relationship in this section (e.g. solo protagonist, "
            "characters separated across distinct spaces, pursuing, or reunited together)."
        ),
    )
    beat_progression: list[str] = Field(
        default_factory=list,
        description=(
            "Ordered 2-5 sequential visual or story beats within this scene so consecutive shots "
            "progress chronologically instead of repeating the same static moment."
        ),
    )
    exit_state: str = Field(
        default="",
        description="Physical or emotional ending state handing off into the next scene.",
    )
    camera_energy: str = Field(
        default="",
        description=(
            "How camera language, pacing, and performance energy should feel in this section."
        ),
    )
    target_asl_sec: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Step 7 target average shot length (seconds) for this section.",
    )
    shot_scale_progression: list[Framing] = Field(
        default_factory=list,
        description=(
            "Step 7 ordered framing progression across this section (e.g. wide -> close_up)."
        ),
    )
    visual_setup: str = Field(
        default="",
        description="Step 6 Setup A-E tier assigned to this section.",
    )
    is_flashback: bool = Field(
        default=False,
        description=(
            "True when this section depicts a flashback, memory, or earlier timeline "
            "(permits earlier wardrobe states without breaking present-day continuity)."
        ),
    )

    @field_validator("target_asl_sec", mode="before")
    @classmethod
    def _no_bool_asl(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)


class SongInterpretation(StrictModel):
    """Director's reading of the song's meaning, musical style, and emotional arc."""

    meaning: str = Field(
        default="",
        description="What the song is really about: core theme, subtext, and emotional thesis.",
    )
    tone: str = Field(
        default="",
        description="Emotional register and perspective (e.g. bittersweet, defiant, haunted).",
    )
    music_feel: str = Field(
        default="",
        description=(
            "How the musical style, rhythm, instrumentation, and vocal delivery shape visuals."
        ),
    )
    visual_motifs: list[str] = Field(
        default_factory=list,
        description="2 to 5 recurring visual metaphors or motifs grounded in the song's meaning.",
    )
    literal_traps: list[str] = Field(
        default_factory=list,
        description="Step 4 Pass 1 literal-illustration lyric cliches to avoid depicting directly.",
    )
    lyric_music_friction: str = Field(
        default="",
        description="Step 4 Pass 2 contrast/irony between the lyrics and musical arrangement.",
    )
    anchor_lines: list[str] = Field(
        default_factory=list,
        description=(
            "Step 4 Pass 3 (3-5) emotional-thesis lines reserved for hero/eye-contact frames."
        ),
    )
    napkin_motif: str = Field(
        default="",
        description="Iconic, 5-second-sketchable Napkin Test thumbnail silhouette/visual motif.",
    )
    section_beats: list[SectionBeat] = Field(
        default_factory=list,
        description="Section-by-section emotional and narrative arc across the song.",
    )


class SetupBlueprintSlot(StrictModel):
    """Single slot in the Step 6 Setup A-E Visual Escalation Curve."""

    setup: str = Field(
        min_length=1,
        description="Setup tier code (e.g. 'A', 'B', 'C', 'D', 'E').",
    )
    section: str = Field(
        default="",
        description="Primary song section assigned to this setup slot.",
    )
    sections: list[str] = Field(
        default_factory=list,
        description="Song sections assigned to this setup slot.",
    )
    label: str = Field(
        default="",
        description="Short descriptive name for this visual world or lighting state.",
    )
    start_sec: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    end_sec: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    energy: int | float = Field(
        default=5,
        ge=0,
        le=10,
        description="Musical/visual energy rating on a 0-10 scale.",
    )
    description: str = Field(
        default="",
        description="Visual world, lighting setup, or staging treatment for this slot.",
    )
    notes: str = Field(
        default="",
        description="Escalation role or rationale (e.g. 'Introduce visual thesis').",
    )

    @field_validator("setup")
    @classmethod
    def _check_setup(cls, value: str, info: ValidationInfo) -> str:
        return _strip_nonempty_str(value, info)

    @field_validator("start_sec", "end_sec", "energy", mode="before")
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @field_validator("energy")
    @classmethod
    def _check_energy_finite(cls, value: int | float) -> int | float:
        if not math.isfinite(float(value)):
            raise ValueError("energy must be finite.")
        return value

    @model_validator(mode="after")
    def _check_span(self) -> SetupBlueprintSlot:
        if self.end_sec < self.start_sec:
            raise ValueError(
                f"SetupBlueprintSlot end_sec ({self.end_sec}) must be >= start_sec "
                f"({self.start_sec})."
            )
        return self


class WorldFact(StrictModel):
    """A mutable or irreversible physical world-state fact tracked across shots.

    Inspired by ``afj176/open-cinema-studio`` and ``JavaDerek/music-video-pipeline``.
    """

    entity: str = Field(min_length=1)
    attribute: str = Field(min_length=1)
    value: str = Field(min_length=1)
    start_shot: int = Field(default=0, ge=0)
    irreversible: bool = False


class VisualBible(StrictModel):
    interpretation: SongInterpretation | None = Field(
        default=None,
        description=(
            "Director's interpretation of the song's meaning, musical feel, and section arc."
        ),
    )
    concept: str = ""
    style: str = ""
    is_realistic_style: bool | None = Field(
        default=None,
        description="Typed photographic/live-action vs stylized/animated flag.",
    )
    palette: str = ""
    lighting: str = ""
    lighting_polarity: LightingPolarity | None = Field(
        default=None,
        description="Typed default lighting polarity for the visual bible.",
    )
    section_rules: dict[str, list[str]] = Field(
        default_factory=dict,
        description=(
            "Section-scoped production rules keyed by section name (never leaked across sections)."
        ),
    )
    dominant_hues: list[str] = Field(
        default_factory=list,
        description="Mute Test deliberate color restraint: 2 to 3 dominant color hues.",
    )
    camera_physics: str = Field(
        default="",
        description=(
            "Step 3 genre-derived camera physics and texture "
            "(e.g. handheld inertia vs locked dolly)."
        ),
    )
    deliberate_subversion: str = Field(
        default="",
        description="Intentional genre-to-visual subversion note, preserved when specified.",
    )
    setup_blueprint: list[SetupBlueprintSlot] = Field(
        default_factory=list,
        description=(
            "Step 6 Song Blueprint rationing 4-5 distinct visual setups (A-E) across the arc."
        ),
    )
    escalation_anchor_sec: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Step 2/6 90-second slump escalation anchor timestamp (<=90s on tracks >=90s).",
    )
    scale_intimate_to_massive: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Optional spatial scale coordinate (-1.0 intimate -> +1.0 monumental); values >= 0.7 "
            "inject atmospheric depth and monumental motion cues on wide shots."
        ),
    )
    negative_prompt: str = ""
    settings: list[SetDesign] = Field(default_factory=list)
    props: list[PropDesign] = Field(default_factory=list)
    world_facts: list[WorldFact] = Field(
        default_factory=list,
        description="Tracked physical world/prop/lighting states across shot indices.",
    )
    rules: list[str] = Field(
        default_factory=list, description="Rules every shot follows, shown to the director model."
    )
    exclusions: list[str] = Field(
        default_factory=list,
        description=(
            "Global story exclusions ('never show' list) synced into rules and negative_prompt."
        ),
    )
    learned_rules: list[str] = Field(
        default_factory=list,
        description=(
            "Sanitized production lessons learned across takes and injected into planning and "
            "generation prompts."
        ),
    )
    palette_hex: list[str] = Field(
        default_factory=list,
        description=(
            "Validated #RRGGBB color swatches for grading/tooling only (never injected raw into "
            "diffusion prompts)."
        ),
    )
    camera_bans: list[str] = Field(
        default_factory=list,
        description="Banned camera moves or angles enforced across planning, prompts, and QC.",
    )
    lighting_bans: list[str] = Field(
        default_factory=list,
        description=(
            "Banned lighting setups or color casts enforced across planning, prompts, and QC."
        ),
    )

    @field_validator("escalation_anchor_sec", "scale_intimate_to_massive", mode="before")
    @classmethod
    def _no_bool_escalation(cls, value: Any, info: ValidationInfo) -> Any:
        if value is None:
            return None
        return _reject_bool_number(value, info)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if data.get("scale_intimate_to_massive") is None:
            data.pop("scale_intimate_to_massive", None)
        return data

    @model_validator(mode="before")
    @classmethod
    def _accept_do_not_show_alias(cls, data: Any) -> Any:
        return accept_do_not_show_alias(data)

    @field_validator("exclusions", mode="before")
    @classmethod
    def _normalize_exclusions(cls, value: Any) -> list[str]:
        return normalize_exclusions(value)

    @field_validator("learned_rules", "camera_bans", "lighting_bans", mode="before")
    @classmethod
    def _sanitize_rule_lists(cls, value: Any, info: ValidationInfo) -> list[str]:
        return sanitize_rule_list(value, field_name=info.field_name or "rules")

    @field_validator("palette_hex", mode="before")
    @classmethod
    def _validate_palette_hex(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, (list, tuple)):
            raise ValueError("palette_hex must be a list of '#RRGGBB' color strings.")
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in value:
            if not isinstance(raw, str):
                raise ValueError(
                    f"Invalid palette_hex color {raw!r}: expected '#RRGGBB' (6 hex digits)."
                )
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
                raise ValueError(
                    f"Invalid palette_hex color {raw!r}: must not contain control characters."
                )
            code = raw.strip(" ")
            if not _HEX_COLOR_RE.match(code):
                raise ValueError(
                    f"Invalid palette_hex color {raw!r}: expected '#RRGGBB' (6 hex digits)."
                )
            key = code.upper()
            if key not in seen:
                seen.add(key)
                cleaned.append(code)
        return cleaned

    def find_section_beat(self, section: str | None) -> SectionBeat | None:
        """Look up the section beat for ``section`` (exact match, then base without singer tag)."""
        if not section or not self.interpretation or not self.interpretation.section_beats:
            return None
        wanted = unicodedata.normalize("NFKC", section).strip().casefold()
        if not wanted:
            return None
        for beat in self.interpretation.section_beats:
            if unicodedata.normalize("NFKC", beat.section).strip().casefold() == wanted:
                return beat
        wanted_base = wanted.split(":", 1)[0].strip()
        for beat in self.interpretation.section_beats:
            norm = unicodedata.normalize("NFKC", beat.section).strip().casefold()
            if norm.split(":", 1)[0].strip() == wanted_base:
                return beat
        return None

    def find_set(self, name: str) -> SetDesign | None:
        """Look a set up by name, ignoring case, Unicode normalization and surrounding space."""
        wanted = unicodedata.normalize("NFKC", name).strip().casefold()
        return next(
            (
                s
                for s in self.settings
                if unicodedata.normalize("NFKC", s.name).strip().casefold() == wanted
            ),
            None,
        )

    def find_prop(self, query: str) -> PropDesign | None:
        """Look a prop up by id or name, ignoring case, Unicode normalization and space."""
        wanted = unicodedata.normalize("NFKC", query).strip().casefold()
        return next(
            (
                p
                for p in self.props
                if unicodedata.normalize("NFKC", p.id).strip().casefold() == wanted
                or unicodedata.normalize("NFKC", p.name).strip().casefold() == wanted
            ),
            None,
        )

    def resolve_props(self, queries: Collection[str]) -> list[PropDesign]:
        """Resolve prop ids or names to unique bible props, preserving order."""
        resolved: list[PropDesign] = []
        seen: set[str] = set()
        for query in queries:
            prop = self.find_prop(query)
            if prop is not None and prop.id not in seen:
                seen.add(prop.id)
                resolved.append(prop)
        return resolved


class MixChapter(StrictModel):
    """One track segment in a long-form mix, holding its visual theme and loop shot ids."""

    id: str
    index: int = Field(ge=0)
    start: float = Field(ge=0.0, allow_inf_nan=False)
    end: float = Field(gt=0.0, allow_inf_nan=False)
    title: str
    artist: str | None = None
    bpm: float = Field(gt=0.0, allow_inf_nan=False)
    downbeat_offset: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    energy: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    mood_tags: list[str] = Field(default_factory=list)
    genre_tags: list[str] = Field(default_factory=list)
    environment: str = ""
    palette: str = ""
    lighting: str = ""
    motion_style: str = ""
    shot_ids: list[str] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_safe_id(value, "chapter id")

    @field_validator("shot_ids")
    @classmethod
    def _check_shot_ids(cls, value: list[str]) -> list[str]:
        return [validate_safe_id(item, "shot id") for item in value]

    @model_validator(mode="after")
    def _check_span(self) -> MixChapter:
        if self.end <= self.start:
            raise ValueError(
                f"Chapter '{self.id}' end ({self.end}) must exceed start ({self.start})"
            )
        return self

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class DraftGridSheet(StrictModel):
    """Metadata for a generated per-section storyboard contact sheet."""

    id: str
    section: str | None = None
    layout: Literal["2x2", "3x2"] = "2x2"
    sheet_path: str
    shot_ids: list[str] = Field(default_factory=list)
    panel_paths: dict[str, str] = Field(default_factory=dict)
    video_path: str | None = None
    created_at: str = Field(default_factory=utc_now)

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_safe_id(value, "draft grid id")

    @field_validator("shot_ids")
    @classmethod
    def _check_shot_ids(cls, value: list[str]) -> list[str]:
        return [validate_safe_id(item, "shot id") for item in value]


class Manifest(StrictModel):
    schema_version: int = MANIFEST_SCHEMA_VERSION
    approval_schema_version: int = Field(
        default=0,
        ge=0,
        description=(
            "Approval tracking schema version (0 = legacy DB-only; 1 = manifest-bound "
            "reviewer_approved + attempt + shot_type with filtered v0 backfill)."
        ),
    )
    mode: ProjectMode = ProjectMode.STANDARD
    title: str
    duration: float = Field(ge=0.0)
    # fps divides into frame durations and crossfade lengths; 0 or a negative value yields an
    # empty timeline or a ZeroDivisionError deep inside assembly.
    fps: int = Field(ge=1, le=1000)
    fps_rational: str | None = Field(
        default=None,
        description=(
            "Optional exact rational timebase string (e.g. '24000/1001' for 23.976fps cinema). "
            "Null uses exact integer fps."
        ),
    )
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)
    character: Character = Field(default_factory=Character)
    characters: dict[str, Character] = Field(
        default_factory=dict,
        description="Named characters/performers (for duets, bands, or ensembles), keyed by id.",
    )
    primary_character: str | None = Field(
        default=None,
        description=(
            "Canonical id of the lead/primary character in 'characters', persisted explicitly so "
            "key-reordering serializers (such as JSONB or sort_keys) never shift the lead vocalist."
        ),
    )
    visual_bible: VisualBible = Field(default_factory=VisualBible)
    chapters: list[MixChapter] = Field(
        default_factory=list,
        description="Track segments and visual themes when mode is 'mix'.",
    )
    shots: list[Shot] = Field(default_factory=list)
    draft_grids: list[DraftGridSheet] = Field(
        default_factory=list,
        description="Optional per-section storyboard contact sheets generated in draft_grid mode.",
    )
    escalated_types: list[ShotType] = Field(
        default_factory=list,
        description="Shot types a reviewer has rejected; all of them get spot-checked.",
    )
    total_generations: int = 0

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, version: int) -> int:
        if version not in SUPPORTED_MANIFEST_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported manifest schema_version {version}; "
                f"this build reads versions {SUPPORTED_MANIFEST_SCHEMA_VERSIONS}."
            )
        return version

    @model_validator(mode="before")
    @classmethod
    def _reconcile_integer_fps_rational(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "fps_rational" not in data:
            return data
        raw_rat = data.get("fps_rational")
        parsed = parse_fps_rational(raw_rat)
        if parsed is None or parsed.denominator != 1:
            return data
        expected_nominal = nominal_fps(parsed)
        raw_fps = data.get("fps")
        if raw_fps is not None and not isinstance(raw_fps, bool):
            try:
                parsed_fps = int(raw_fps)
            except (TypeError, ValueError):
                return data
            if parsed_fps != expected_nominal:
                raise ValueError(
                    f"manifest.fps ({parsed_fps}) conflicts with manifest.fps_rational "
                    f"({raw_rat!r}, nominal {expected_nominal} fps)."
                )
        return data

    @field_validator("fps_rational", mode="before")
    @classmethod
    def _normalize_fps_rational(cls, value: Any) -> str | None:
        return normalize_fps_rational(value)

    @field_validator("characters")
    @classmethod
    def _check_character_keys(cls, value: dict[str, Character]) -> dict[str, Character]:
        for key in value:
            validate_safe_id(key, "character id")
        return value

    @field_validator("primary_character", mode="before")
    @classmethod
    def _check_primary_character(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("primary_character must be a string or null")
        cleaned = value.strip()
        if not cleaned:
            return None
        return validate_safe_id(cleaned, "primary character id")

    @model_validator(mode="after")
    def _sync_primary_character(self) -> Manifest:
        if self.fps_rational is not None:
            rate = resolve_frame_rate(self.fps, self.fps_rational)
            expected_nominal = nominal_fps(rate)
            if self.fps != expected_nominal:
                raise ValueError(
                    f"manifest.fps ({self.fps}) conflicts with manifest.fps_rational "
                    f"({self.fps_rational!r}, nominal {expected_nominal} fps)."
                )
        if self.characters:
            if self.primary_character and self.primary_character in self.characters:
                lead_id = self.primary_character
                if next(iter(self.characters)) != lead_id:
                    lead_char = self.characters[lead_id]
                    self.characters = {
                        lead_id: lead_char,
                        **{k: v for k, v in self.characters.items() if k != lead_id},
                    }
            else:
                self.primary_character = next(iter(self.characters))
            # Keep `character` an in-memory alias to the canonical primary entry in `characters`
            # so legacy callers always see updates without maintaining two diverging copies.
            self.character = self.characters[self.primary_character]
        else:
            self.primary_character = None
        return self

    @field_validator("approval_schema_version", mode="before")
    @classmethod
    def _reject_bool_approval_schema_version(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if not self.approval_schema_version:
            data.pop("approval_schema_version", None)
        if self.characters:
            # Persist multi-character casts in `characters` only; `character` is an in-memory alias.
            data.pop("character", None)
            primary_id = data.get("primary_character")
            if not primary_id or primary_id not in self.characters:
                data["primary_character"] = next(iter(self.characters))
        else:
            data["primary_character"] = None
        return data

    def primary_character_id(self) -> str | None:
        if not self.characters:
            return None
        if self.primary_character and self.primary_character in self.characters:
            return self.primary_character
        return next(iter(self.characters))

    @staticmethod
    def _norm_slug(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", ascii_fold(value).strip().lower()).strip("_")

    def resolve_character_id(self, char_id: str | None) -> str | None:
        """Resolve a character key or display name to its canonical id in ``characters``."""
        if not self.characters:
            return None
        if char_id is None:
            return self.primary_character_id()
        cleaned = unicodedata.normalize("NFKC", char_id).strip()
        if not cleaned:
            return None
        if cleaned in self.characters:
            return cleaned
        wanted = cleaned.casefold()
        for key, char in self.characters.items():
            char_name = unicodedata.normalize("NFKC", char.name).strip().casefold()
            if key.casefold() == wanted or (char_name and char_name == wanted):
                return key
        wanted_slug = self._norm_slug(cleaned)
        if wanted_slug:
            for key, char in self.characters.items():
                if self._norm_slug(key) == wanted_slug or (
                    char.name and self._norm_slug(char.name) == wanted_slug
                ):
                    return key
            if len(wanted_slug) >= 2:
                token_matches = [
                    key
                    for key, char in self.characters.items()
                    if char.name
                    and wanted_slug in re.findall(r"[a-z0-9]+", ascii_fold(char.name).lower())
                ]
                if len(token_matches) == 1:
                    return token_matches[0]
        if len(wanted) >= 2:
            unicode_matches = [
                key
                for key, char in self.characters.items()
                if char.name
                and wanted in unicodedata.normalize("NFKC", char.name).casefold().split()
            ]
            if len(unicode_matches) == 1:
                return unicode_matches[0]
        return None

    def character_for(self, char_id: str | None = None) -> Character:
        """Look up a character by id, falling back to the primary character."""
        if self.characters:
            resolved = self.resolve_character_id(char_id)
            if resolved and resolved in self.characters:
                return self.characters[resolved]
            primary = self.primary_character_id()
            if primary is not None:
                return self.characters[primary]
            return next(iter(self.characters.values()))
        return self.character

    def shot_character(self, shot: Shot) -> Character:
        return self.character_for(shot.character)

    def shot_wardrobe(self, shot: Shot, char_id: str | None = None) -> str | None:
        if char_id and char_id in shot.character_wardrobes:
            return shot.character_wardrobes[char_id]
        resolved_shot_char = self.resolve_character_id(shot.character)
        if char_id is None or char_id == shot.character or char_id == resolved_shot_char:
            return shot.wardrobe
        char = self.character_for(char_id)
        return char.wardrobe[0].id if char.wardrobe else None

    def visible_characters(self, shot: Shot) -> list[tuple[str | None, Character, str | None]]:
        """Characters visible in ``shot``: ``(char_id, Character, wardrobe_state_id)``."""
        if not self.characters:
            return [(None, self.character, shot.wardrobe)]
        primary_id = self.resolve_character_id(shot.character) or self.primary_character_id()
        ids: list[str] = []
        if primary_id:
            ids.append(primary_id)
        for cid in shot.characters:
            resolved = self.resolve_character_id(cid)
            if resolved and resolved not in ids:
                ids.append(resolved)
        return [(cid, self.characters[cid], self.shot_wardrobe(shot, cid)) for cid in ids]

    def singing_characters(self, shot: Shot) -> list[tuple[str | None, Character, str | None]]:
        """Characters actively singing in ``shot`` (1 for solo, 2+ when singing together)."""
        if shot.type is not ShotType.LIPSYNC:
            return []
        if not self.characters:
            return [(None, self.character, shot.wardrobe)]
        ids: list[str] = []
        for cid in shot.singers:
            resolved = self.resolve_character_id(cid)
            if resolved and resolved not in ids:
                ids.append(resolved)
        if not ids:
            primary = self.resolve_character_id(shot.character) or self.primary_character_id()
            if primary:
                ids.append(primary)
        return [(cid, self.characters[cid], self.shot_wardrobe(shot, cid)) for cid in ids]

    def active_singer_ids(self, shot: Shot) -> set[str]:
        """Canonical character ids actively singing in ``shot``."""
        return {cid for cid, _, _ in self.singing_characters(shot) if cid is not None}

    def shot(self, shot_id: str) -> Shot:
        for shot in self.shots:
            if shot.id == shot_id:
                return shot
        raise UnknownIdError(f"No shot with id {shot_id!r}")

    def chapter(self, chapter_id: str) -> MixChapter:
        for ch in self.chapters:
            if ch.id == chapter_id:
                return ch
        raise UnknownIdError(f"No chapter with id {chapter_id!r}")

    def find_chapter(self, chapter_id: str | None) -> MixChapter | None:
        if not chapter_id:
            return None
        return next((ch for ch in self.chapters if ch.id == chapter_id), None)

    def shots_for_chapters(self, chapter_ids: Collection[str]) -> list[str]:
        """Resolve chapter ids to ordered unique shot ids, raising KeyError on unknown ids."""
        selected: list[str] = []
        seen: set[str] = set()
        for cid in chapter_ids:
            chapter = self.chapter(cid)
            for sid in chapter.shot_ids:
                if sid not in seen:
                    seen.add(sid)
                    selected.append(sid)
        return selected
