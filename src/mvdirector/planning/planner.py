# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Build the shot manifest: deterministic timing plus creative direction.

Creative direction comes from the language model when one is available. Without it,
a rule-based director fills the same fields so the pipeline still runs end to end.
"""

from __future__ import annotations

import hashlib
import itertools
import logging
import math
import re
import statistics
import unicodedata
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mvdirector import tuning as tuning_mod
from mvdirector.audio import genre as genre_mod
from mvdirector.audio.analysis import _polyphonic_spans_from_turns, describe_vocal_register
from mvdirector.audio.cues import format_cues_summary
from mvdirector.audio.lyrics import (
    is_hook_section,
    is_syllabic_char,
    labels_have_multiple_singers,
    parse_lyrics,
    section_cue,
    section_singers,
    split_singer_list_parts,
    tokenize,
)
from mvdirector.audio.stem_pack import active_stems_in_span
from mvdirector.comfy.profiles import ProfileCapabilities
from mvdirector.config import PlanningConfig, ProjectConfig, VideoConfig
from mvdirector.errors import LLMError, LLMUnavailableError
from mvdirector.generation.preflight import check_solo_lipsync_listener_bleed_risk
from mvdirector.llm import (
    LLMClient,
    call_complete_json,
    complete_json_with_optional_audio,
    text_block,
)
from mvdirector.models import (
    APPROVAL_SCHEMA_VERSION,
    BOTH_VOICES,
    MAX_SIMULTANEOUS_MEMBERS,
    WIDE_ENSEMBLE_MIN_MEMBERS,
    ActionZone,
    Analysis,
    AssetKind,
    AssetState,
    AudioSlice,
    CameraAnglePreset,
    CameraMove,
    Character,
    ContinuityMode,
    FaceVisibilityMode,
    Framing,
    ImageRole,
    LightingChange,
    LightingPolarity,
    Manifest,
    MouthStateMode,
    PaletteMode,
    PropDesign,
    PropPlacement,
    PropState,
    SectionBeat,
    SetDesign,
    SetupBlueprintSlot,
    SetWeather,
    Shot,
    ShotSpec,
    ShotType,
    SongInterpretation,
    StemAutopsyStem,
    SubjectLocomotion,
    TimeSpan,
    VideoRole,
    VideoStyle,
    VisualBible,
    VocalDeliveryRegime,
    VocalDynamics,
    VocalEffortTier,
    WardrobeState,
    allows_receding_rear_crowd,
    ascii_fold,
    bound_prose,
    coerce_enum_value,
    current_motion_facts,
    has_safe_silent_listener_staging,
    normalize_exclusions,
    resolve_stem_presence,
    sanitize_prompt_text,
    section_listed,
    shot_prose_fingerprint,
    update_shot_spec,
    validate_safe_id,
    wardrobe_source_fingerprint,
)
from mvdirector.planning import coverage as coverage_mod
from mvdirector.planning import prompts
from mvdirector.planning.prompt_intent import MotionFactsReply, PromptLabels
from mvdirector.planning.prompt_lint import (
    _AMBIENT_SINGING_SUBJECTS,
    _HUMAN_SINGING_SUBJECTS,
    _garment_tokens,
)
from mvdirector.planning.prompt_repair import repair_manifest_prompts
from mvdirector.planning.prop_continuity import (
    apply_prop_placement_continuity,
    apply_prop_state_progression,
)
from mvdirector.planning.resolver import (
    _CAM_ADJ,
    _EXTERIOR_SET_RE,
    _infer_is_exterior,
    compute_pre_onset_silence_seconds,
    find_camera_move_matches,
    parse_camera_angle_preset,
    parse_camera_move,
    parse_face_visibility,
    shot_overlaps_vocal_sustain,
)
from mvdirector.planning.section_lock import (
    allowed_sets_for_section,
    apply_section_continuity_lock,
    relock_lint_breaks,
    rewrite_relocked_shots,
)
from mvdirector.planning.segmenter import (
    _lyrics_between,
    _merge_time_spans,
    _span_overlap_total,
    dominant_voice,
    editorial_lock_spans,
    frames_for,
    section_timeline,
    segment,
    voice_activity_in_span,
)
from mvdirector.planning.telemetry import (
    PromptEventSink,
    PromptQualityEvent,
    emit_prompt_event,
    sanitize_enum_token,
)

log = logging.getLogger(__name__)

_LIPSYNC_FRAMINGS = [Framing.CLOSE_UP, Framing.MEDIUM_CLOSE]
# Most cutaways in a row before the singer has to come back.
_MAX_CUTAWAY_RUN = 2
_SHARE_EPS = 1e-9
# Viewer-retention pacing deadlines & cutaway caps (non-VISUAL character-led videos).
OPENING_FACE_DEADLINE_SECONDS = 5.0
OPENING_VOCAL_DEADLINE_SECONDS = 10.0
PRE_CHORUS_CUTAWAY_MAX_SECONDS = 2.5
_PRE_CHORUS_CUTAWAY_MIN_SECONDS = 1.5
_PRE_CHORUS_FALLBACK_MAX_SECONDS = 30.0
_PRE_CHORUS_FALLBACK_SHARE = 0.35
_FACELESS_OPENING_PHRASES: frozenset[str] = frozenset(
    {
        "title card",
        "opening title",
        "text overlay",
        "abstract pattern",
        "abstract shapes",
        "abstract void",
        "abstract glow",
        "abstract light",
        "abstract texture",
        "abstract wave",
        "abstract waves",
        "empty void",
        "empty screen",
        "empty black",
        "empty darkness",
        "solid black",
        "fade from black",
    }
)
# Shot scale for shots with no singing to frame, by pace: the closer the lens, the faster it feels.
_PACE_FRAMING = {"calm": Framing.WIDE, "moderate": Framing.MEDIUM, "high": Framing.MEDIUM_CLOSE}
_PACE_MOTION = {
    "calm": "Slow, steady camera drift. Little movement in the frame.",
    "moderate": "Steady camera with a gentle push-in. Natural movement in the frame.",
    "high": "Brisk movement in the frame and a firm, smooth push-in. Camera stays stable.",
}
_BROLL_PACE_MOTION = {
    "calm": "Light and shadow drift slowly through the uninhabited space. Steady camera.",
    "moderate": (
        "Natural light and shadow shift steadily across the empty, uninhabited space. "
        "Gentle push-in."
    ),
    "high": (
        "Brisk movement of natural light and crisp shadow across the empty, uninhabited space "
        "with grounded photorealistic atmosphere. Firm, smooth push-in. Camera stays stable."
    ),
}
_SCALE = {Framing.WIDE: 0, Framing.MEDIUM: 1, Framing.MEDIUM_CLOSE: 2, Framing.CLOSE_UP: 3}
_TIGHT_TO_WIDE = [Framing.CLOSE_UP, Framing.MEDIUM_CLOSE, Framing.MEDIUM, Framing.WIDE]
_FRAMING_PHRASE = {
    Framing.CLOSE_UP: "Close-up",
    Framing.MEDIUM_CLOSE: "Medium close-up",
    Framing.MEDIUM: "Medium shot",
    Framing.WIDE: "Wide shot",
}
_CONTEXT_SHOTS = 4  # already-directed shots shown to the model for continuity


class _Reply(BaseModel):
    model_config = ConfigDict(extra="ignore")


def _slug_id(value: object, label: str = "id", prefix: str = "id") -> str:
    if isinstance(value, str):
        cleaned = unicodedata.normalize("NFKC", value).strip()
        if (
            cleaned
            and cleaned[0].isalnum()
            and ".." not in cleaned
            and "/" not in cleaned
            and "\\" not in cleaned
        ):
            folded = ascii_fold(cleaned).lower()
            slug = re.sub(r"[^a-z0-9_-]+", "_", folded).strip("_-")
            if slug and slug[0].isalnum():
                if len(slug) <= 64:
                    return slug
                digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:6]
                return f"{slug[:57].rstrip('_-') or prefix}_{digest}"
            digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:6]
            return f"{prefix}_{digest}"
    return validate_safe_id(str(value), label)


def _unique_id(base: str, used: set[str]) -> str:
    candidate = base
    suffix = 2
    while candidate in used:
        tail = f"_{suffix}"
        candidate = f"{base[: 64 - len(tail)].rstrip('_-') or 'id'}{tail}"
        suffix += 1
    used.add(candidate)
    return candidate


class WardrobeReply(_Reply):
    id: str
    description: str
    upper_body: str = Field(
        default="",
        description=(
            "Complete chest-up look for tight framings (collar/neckline, shoulders, sleeves, "
            "and chest-up/headwear/ear/neck accessories; omit lower-body garments, footwear, "
            "waistbands, and full-length hems)."
        ),
    )
    accessories: list[str] = Field(
        default_factory=list,
        description="Removable state-bound accessories worn ONLY in this state (empty if none).",
    )

    @field_validator("id", mode="before")
    @classmethod
    def _check_id(cls, value: object) -> str:
        return _slug_id(value, "wardrobe state id", "state")

    @field_validator("upper_body", mode="before")
    @classmethod
    def _coerce_upper_body(cls, value: object) -> object:
        return _coerce_text(value)

    @field_validator("accessories", mode="before")
    @classmethod
    def _coerce_accessories(cls, value: object) -> object:
        if isinstance(value, str):
            normalized = value.replace(";", ",").replace("\n", ",")
            return [p.strip() for p in normalized.split(",") if p.strip()]
        return _none_to_list(value)


class CharacterReply(_Reply):
    id: str
    name: str = Field(
        default="",
        description="Original fictional persona name or role (never a real person's name).",
    )
    age: str = Field(
        default="",
        description="Single locked apparent age or narrow range (never a multi-decade span).",
    )
    appearance: str
    invariants: str = ""
    hand_invariants: str = Field(
        default="",
        description=(
            "Permanent marks on the hands or wrists only (rings, hand tattoos, nail art); keep "
            "them out of invariants."
        ),
    )
    scale_anchor: str = Field(
        default="",
        description=(
            "Comparative stature/build anchor relative to doorways, furniture, or co-stars."
        ),
    )
    role_aliases: list[str] = Field(
        default_factory=list,
        description=(
            "Short unique role nouns or nicknames used in shot prose (e.g. ['violinist'], "
            "['stranger'])."
        ),
    )
    is_nonhuman_or_stylized: bool = Field(
        default=False,
        description=(
            "True for non-human, masked, puppet, robotic, or heavily stylized characters."
        ),
    )
    wardrobe: list[WardrobeReply] = Field(default_factory=list)

    @field_validator("id", mode="before")
    @classmethod
    def _check_id(cls, value: object) -> str:
        return _slug_id(value, "character id", "char")

    @field_validator("invariants", "hand_invariants", "scale_anchor", "name", mode="before")
    @classmethod
    def _coerce_char_text(cls, value: object) -> object:
        return _coerce_text(value)

    @field_validator("age", mode="before")
    @classmethod
    def _coerce_char_age(cls, value: object) -> object:
        return _coerce_age(value)

    @field_validator("role_aliases", mode="before")
    @classmethod
    def _coerce_role_aliases(cls, value: object) -> object:
        if isinstance(value, str):
            normalized = value.replace(";", ",").replace("\n", ",")
            return [p.strip() for p in normalized.split(",") if p.strip()]
        return _none_to_list(value)

    @field_validator("is_nonhuman_or_stylized", mode="before")
    @classmethod
    def _coerce_is_nonhuman(cls, value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes")
        return False


class SetReply(_Reply):
    name: str
    sections: list[str] = Field(
        default_factory=list,
        description="Exact song sections whose lyrics take place in this set.",
    )
    description: str = Field(
        default="",
        description="Single camera vantage (interior OR exterior) and ONE fixed time of day.",
    )
    scale_bounds: str = Field(
        default="",
        description=(
            "Spatial volume and fixed-fixture proportions relative to a standing performer."
        ),
    )
    set_dressing: list[str] = Field(
        default_factory=list,
        description=(
            "Static items physically inside this vantage only (no indoor inserts in exteriors)."
        ),
    )
    movement: str = ""
    parent_set: str | None = None
    is_exterior: bool | None = None
    inhabited_background: bool | None = Field(
        default=None,
        description=(
            "True for public/social/communal venues that naturally hold soft-focus background "
            "figures unless a shot opts into solitude; false for private or deserted spaces."
        ),
    )
    lighting: str = Field(
        default="",
        description="ONE fixed lighting state and time of day (never mix day/dusk/night).",
    )
    lighting_polarity: LightingPolarity | None = Field(
        default=None,
        description="Closest typed lighting polarity for this set's ONE lighting state.",
    )
    weather: SetWeather | None = Field(
        default=None,
        description=(
            "Exterior sets: ONE weather/wetness state held on every shot (dry, post_rain_wet, "
            "raining, snowing, foggy)."
        ),
    )

    @field_validator("set_dressing", mode="before")
    @classmethod
    def _coerce_set_dressing(cls, value: object) -> object:
        return _none_to_list(value)

    @field_validator("lighting_polarity", mode="before")
    @classmethod
    def _coerce_set_polarity(cls, value: object) -> object:
        return coerce_enum_value(LightingPolarity, value)

    @field_validator("weather", mode="before")
    @classmethod
    def _coerce_set_weather(cls, value: object) -> object:
        return coerce_enum_value(SetWeather, value)

    @field_validator("is_exterior", "inhabited_background", mode="before")
    @classmethod
    def _coerce_set_optional_bool(cls, value: object) -> bool | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in ("", "null", "none"):
                return None
            if norm in ("true", "yes", "1"):
                return True
            if norm in ("false", "no", "0"):
                return False
        return None

    @field_validator("lighting", "scale_bounds", mode="before")
    @classmethod
    def _coerce_set_lighting(cls, value: object) -> object:
        return _coerce_text(value)


_MAX_PROP_STATES = 5


class PropStateReply(_Reply):
    id: str
    description: str = ""

    @field_validator("id", mode="before")
    @classmethod
    def _check_id(cls, value: object) -> str:
        return _slug_id(value, "prop state id", "state")


class PropReply(_Reply):
    id: str
    name: str
    description: str = Field(
        default="",
        description=(
            "Affirmative physical form, materials, and scale; unmarked unless text is essential."
        ),
    )
    scale_anchor: str = Field(
        default="",
        description="Comparative physical size relative to a human hand, body, or resting surface.",
    )
    condition_invariant: str = Field(
        default="",
        description=(
            "Locked surface/maintenance condition of a recurring instrument or hero set-piece "
            "that must hold across PERFORMANCE and BROLL shots unless states[] changes it."
        ),
    )
    is_plural: bool = False
    sections: list[str] = Field(default_factory=list)
    states: list[PropStateReply] = Field(
        default_factory=list,
        description="Chronological looks of a transforming prop, earliest first; empty if static.",
    )

    @field_validator("scale_anchor", "condition_invariant", mode="before")
    @classmethod
    def _coerce_prop_scale(cls, value: object) -> object:
        return _coerce_text(value)

    @field_validator("id", mode="before")
    @classmethod
    def _check_id(cls, value: object) -> str:
        return _slug_id(value, "prop id", "prop")

    @field_validator("states", mode="before")
    @classmethod
    def _coerce_states(cls, value: object) -> list[object]:
        if not isinstance(value, list):
            return []
        out: list[object] = []
        for item in value[:_MAX_PROP_STATES]:
            if isinstance(item, str) and item.strip():
                out.append({"id": item, "description": item.strip()})
            elif isinstance(item, dict) and (item.get("id") or item.get("description")):
                out.append({"id": item.get("id") or item.get("description"), **item})
        return out


def _none_to_str(value: object) -> object:
    return "" if value is None else value


def _coerce_age(value: object) -> object:
    """Accept ``19`` / ``19.0`` / ``null`` for an age the model was asked to give as text."""
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)):
        return f"{value:g}"
    return _coerce_text(value)


def _coerce_text(value: object, sep: str = ", ") -> object:
    """Accept null or a list of strings where a prose/comma-separated string is expected."""
    if value is None:
        return ""
    if isinstance(value, list) and all(item is None or isinstance(item, str) for item in value):
        return sep.join(item.strip() for item in value if isinstance(item, str) and item.strip())
    return value


def _none_to_list(value: object) -> object:
    if value is None:
        return []
    if isinstance(value, list):
        return [item for item in value if item is not None]
    return value


class AudioListeningNotes(_Reply):
    """Structured musical-feel observations heard directly from the track's MP3 audio."""

    meter_and_groove: str = ""
    instrumentation_and_texture: str = ""
    vocal_character: str = ""
    atmosphere_and_subtext: str = ""
    key_musical_turns: list[str] = Field(default_factory=list)

    @field_validator(
        "meter_and_groove",
        "instrumentation_and_texture",
        "vocal_character",
        "atmosphere_and_subtext",
        mode="before",
    )
    @classmethod
    def _coerce_listen_text(cls, value: object) -> object:
        return _coerce_text(value)

    @field_validator("key_musical_turns", mode="before")
    @classmethod
    def _coerce_listen_turns(cls, value: object) -> object:
        return _none_to_list(value)

    def format_for_prompt(self) -> str:
        lines: list[str] = []
        if self.meter_and_groove.strip():
            lines.append(f"Meter & groove: {self.meter_and_groove.strip()}")
        if self.instrumentation_and_texture.strip():
            lines.append(f"Instrumentation & texture: {self.instrumentation_and_texture.strip()}")
        if self.vocal_character.strip():
            lines.append(f"Vocal character: {self.vocal_character.strip()}")
        if self.atmosphere_and_subtext.strip():
            lines.append(f"Sonic atmosphere & subtext: {self.atmosphere_and_subtext.strip()}")
        turns = [t.strip() for t in self.key_musical_turns if t.strip()]
        if turns:
            lines.append("Key musical turns:\n" + "\n".join(f"- {t}" for t in turns))
        return "\n".join(lines)


_ENERGY_LABEL_MAP: dict[str, int] = {
    "calm": 2,
    "low": 3,
    "restrained": 3,
    "moderate": 5,
    "medium": 5,
    "high": 8,
    "surge": 8,
    "peak": 10,
    "climax": 10,
}


def _coerce_optional_positive_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num <= 0.0:
        return None
    return num


def _coerce_optional_nonneg_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 0.0:
        return None
    return num


class SetupBlueprintReply(_Reply):
    setup: str = ""
    section: str = ""
    sections: list[str] = Field(default_factory=list)
    label: str = ""
    start_sec: float = 0.0
    end_sec: float = 0.0
    energy: int | float = 5
    description: str = ""
    notes: str = ""

    @field_validator("setup", "section", "label", "description", "notes", mode="before")
    @classmethod
    def _coerce_slot_str(cls, value: object) -> object:
        return _none_to_str(value)

    @field_validator("sections", mode="before")
    @classmethod
    def _coerce_slot_sections(cls, value: object) -> object:
        return _none_to_list(value)

    @field_validator("start_sec", "end_sec", mode="before")
    @classmethod
    def _coerce_slot_time(cls, value: object) -> float:
        num = _coerce_optional_nonneg_float(value)
        return 0.0 if num is None else num

    @field_validator("energy", mode="before")
    @classmethod
    def _coerce_slot_energy(cls, value: object) -> int | float:
        if value is None or isinstance(value, bool):
            return 5
        if isinstance(value, str):
            key = value.strip().lower()
            if key in _ENERGY_LABEL_MAP:
                return _ENERGY_LABEL_MAP[key]
            try:
                num = float(key)
            except ValueError:
                return 5
        elif isinstance(value, (int, float)):
            num = float(value)
        else:
            return 5
        if not math.isfinite(num):
            return 5
        if 0.0 <= num <= 1.0 and isinstance(value, float):
            num = round(num * 10.0, 2)
        return max(0.0, min(10.0, num))


class SectionBeatReply(_Reply):
    section: str = ""
    emotion: str = ""
    story_function: str = ""
    entry_state: str = ""
    visual_beat: str = ""
    blocking: str = ""
    beat_progression: list[str] = Field(default_factory=list)
    exit_state: str = ""
    camera_energy: str = ""
    target_asl_sec: float | None = None
    shot_scale_progression: list[Framing] = Field(default_factory=list)
    visual_setup: str = ""
    is_flashback: bool = False

    @field_validator("is_flashback", mode="before")
    @classmethod
    def _coerce_beat_flashback(cls, value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes")
        return False

    @field_validator(
        "section",
        "emotion",
        "story_function",
        "entry_state",
        "visual_beat",
        "blocking",
        "exit_state",
        "camera_energy",
        "visual_setup",
        mode="before",
    )
    @classmethod
    def _coerce_null_str(cls, value: object) -> object:
        coerced = _none_to_str(value)
        if isinstance(coerced, str):
            return sanitize_prompt_text(coerced, max_chars=400)
        return coerced

    @field_validator("beat_progression", mode="before")
    @classmethod
    def _coerce_beat_progression(cls, value: object) -> list[str]:
        if value is None:
            return []
        raw_items: list[str]
        if isinstance(value, str):
            raw_items = value.splitlines()
        elif isinstance(value, list):
            raw_items = [item for item in value if isinstance(item, str)]
        else:
            return []
        cleaned: list[str] = []
        for item in raw_items:
            text = sanitize_prompt_text(item, max_chars=240)
            if text:
                cleaned.append(text)
            if len(cleaned) >= 8:
                break
        return cleaned

    @field_validator("target_asl_sec", mode="before")
    @classmethod
    def _coerce_asl(cls, value: object) -> float | None:
        return _coerce_optional_positive_float(value)

    @field_validator("shot_scale_progression", mode="before")
    @classmethod
    def _coerce_scale_progression(cls, value: object) -> list[str]:
        raw = _none_to_list(value)
        if not isinstance(raw, list):
            return []
        valid = {f.value for f in Framing}
        out: list[str] = []
        for item in raw:
            norm = _normalize_choice(item)
            if isinstance(norm, str) and norm in valid:
                out.append(norm)
        return out


class SongInterpretationReply(_Reply):
    meaning: str = ""
    tone: str = ""
    music_feel: str = ""
    visual_motifs: list[str] = Field(default_factory=list)
    literal_traps: list[str] = Field(default_factory=list)
    lyric_music_friction: str = ""
    anchor_lines: list[str] = Field(default_factory=list)
    napkin_motif: str = ""
    section_beats: list[SectionBeatReply] = Field(default_factory=list)

    @field_validator(
        "meaning", "tone", "music_feel", "lyric_music_friction", "napkin_motif", mode="before"
    )
    @classmethod
    def _coerce_null_str(cls, value: object) -> object:
        return _coerce_text(value)

    @field_validator(
        "visual_motifs", "literal_traps", "anchor_lines", "section_beats", mode="before"
    )
    @classmethod
    def _coerce_null_list(cls, value: object) -> object:
        return _none_to_list(value)


class BibleReply(_Reply):
    interpretation: SongInterpretationReply | None = None
    age: str = ""
    appearance: str = ""
    invariants: str = ""
    scale_anchor: str = ""
    style: str
    is_realistic_style: bool | None = None
    palette: str
    lighting: str
    dominant_hues: list[str] = Field(default_factory=list)
    camera_physics: str = ""
    deliberate_subversion: str = ""
    setup_blueprint: list[SetupBlueprintReply] = Field(default_factory=list)
    escalation_anchor_sec: float | None = None
    negative_prompt: str
    settings: list[SetReply]
    props: list[PropReply] = Field(default_factory=list)
    concept: str = ""
    wardrobe: list[WardrobeReply] = Field(default_factory=list)
    characters: list[CharacterReply] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)
    exclusions: list[str] = Field(default_factory=list)

    @field_validator("age", mode="before")
    @classmethod
    def _coerce_bible_age(cls, value: object) -> object:
        return _coerce_age(value)

    @field_validator("exclusions", mode="before")
    @classmethod
    def _normalize_exclusions(cls, value: object) -> list[str]:
        return normalize_exclusions(value)

    @field_validator("dominant_hues", "setup_blueprint", mode="before")
    @classmethod
    def _coerce_bible_lists(cls, value: object) -> object:
        return _none_to_list(value)

    @field_validator("escalation_anchor_sec", mode="before")
    @classmethod
    def _coerce_escalation_anchor(cls, value: object) -> float | None:
        return _coerce_optional_nonneg_float(value)

    @field_validator("interpretation", mode="before")
    @classmethod
    def _coerce_interpretation(cls, value: object) -> object:
        if isinstance(value, str):
            text = value.strip()
            return {"meaning": text} if text else None
        return value

    @field_validator(
        "appearance",
        "invariants",
        "scale_anchor",
        "style",
        "palette",
        "lighting",
        "camera_physics",
        "deliberate_subversion",
        "negative_prompt",
        "concept",
        mode="before",
    )
    @classmethod
    def _coerce_bible_text(cls, value: object) -> object:
        return _coerce_text(value)


# Spellings a model is likely to use for the allowed values, after lower-casing and turning
# spaces and hyphens into underscores.
_ENUM_ALIASES = {
    "lip_sync": "lipsync",
    "b_roll": "broll",
    "closeup": "close_up",
    "close_up_shot": "close_up",
    "medium_close_up": "medium_close",
    "medium_closeup": "medium_close",
    "medium_shot": "medium",
    "wide_shot": "wide",
}


def _normalize_choice(value: object) -> object:
    """Accept "Close-up" for ``close_up`` and similar. Anything else is left for validation."""
    if not isinstance(value, str):
        return value
    key = "_".join(value.strip().lower().replace("-", " ").split())
    return _ENUM_ALIASES.get(key, key)


def _strip_legacy_shot_creative_schema(schema: dict[str, Any]) -> None:
    """Stop requesting duplicate ``still_prompt`` / ``motion_prompt`` fields from the LLM."""
    props = schema.get("properties")
    if isinstance(props, dict):
        props.pop("still_prompt", None)
        props.pop("motion_prompt", None)
    req = schema.get("required")
    if isinstance(req, list):
        schema["required"] = [r for r in req if r not in ("still_prompt", "motion_prompt")]


class ShotCreative(_Reply):
    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra=_strip_legacy_shot_creative_schema,
    )

    id: str
    type: ShotType
    framing: Framing | None = None  # small models return null for a cutaway with nothing to frame
    setting: str
    still_scene: str = ""
    motion_action: str = ""
    # Legacy input aliases accepted for backward compatibility; omitted from LLM JSON schema.
    still_prompt: str = ""
    motion_prompt: str = ""
    camera_move: CameraMove | None = None
    face_visibility: FaceVisibilityMode | None = None
    diegetic_text: str | None = None
    smile_intended: bool | None = None
    contains_people: bool | None = Field(
        default=None,
        description=(
            "True when any people, performers, hands, or crowds appear in frame; "
            "False for uninhabited/empty/object-only B-roll."
        ),
    )
    subject_locomotion: SubjectLocomotion | None = Field(
        default=None,
        description=(
            "Subject travel state: 'stationary' (held/still), 'in_place' (swaying/gesturing "
            "on one spot), or 'traveling' (walking/running/moving across space)."
        ),
    )
    lighting_change: LightingChange | None = Field(
        default=None,
        description=(
            "Intentional intra-shot lighting change: 'none', 'darken' (fade/lights off), "
            "'brighten' (sunrise/lights on), 'strobe' (flashing lights), or 'moving_source' "
            "(sweeping beam/headlights/flame)."
        ),
    )
    expected_open_mouth: bool | None = Field(
        default=None,
        description="True when a non-lipsync shot intentionally shows an open mouth (shout/laugh).",
    )
    expected_oscillation: bool | None = Field(
        default=None,
        description="True when rhythmic oscillation (swaying, headbanging, pulsing) is staged.",
    )
    expected_extra_faces: bool | None = Field(
        default=None,
        description="True when extra non-lead faces (crowd, bandmates, passersby) are visible.",
    )
    ensemble_stage: bool | None = Field(
        default=None,
        description="True when this shot stages a multi-performer band or ensemble performance.",
    )
    inhabited_background: bool | None = Field(
        default=None,
        description=(
            "Optional per-shot override: true for soft-focus background extras on non-close-up "
            "narrative/establishing shots, false for solitary/deserted beats."
        ),
    )
    wardrobe: str | None = None
    character_wardrobes: dict[str, str] = Field(default_factory=dict)
    prop_states: dict[str, str] = Field(default_factory=dict)
    prop_placements: dict[str, PropPlacement] = Field(default_factory=dict)
    character: str | None = None
    characters: list[str] = Field(default_factory=list)
    is_flashback: bool = False
    allow_cuts: bool = False
    background_crowd_receding: bool = False
    mirror_staging: bool = False
    composited_surface: Literal["screen", "mirror", "sign"] | None = None
    props: list[str] = Field(default_factory=list)
    focal_objects: list[str] = Field(
        default_factory=list,
        description=(
            "Distinct physical hero objects or props visible in this shot (omit characters, "
            "wardrobe, lighting, camera terms, and set architecture)."
        ),
    )
    camera_angle: CameraAnglePreset | None = None
    camera_side: Literal["", "left", "center", "right"] = ""
    look_direction: Literal["", "screen_left", "screen_right", "camera"] = ""
    ots_shoulder: Literal["", "left", "right"] = ""
    anchor_line: str = ""
    visual_setup: str = ""
    music_direction_cues: list[str] = Field(default_factory=list)
    prompt_labels: PromptLabels | None = None
    motion_facts: MotionFactsReply | None = Field(
        default=None,
        description="Typed facts about what still_scene and motion_action stage.",
    )

    @model_validator(mode="after")
    def _sync_scene_action_aliases(self) -> ShotCreative:
        if not self.still_scene.strip() and self.still_prompt.strip():
            self.still_scene = self.still_prompt.strip()
        elif not self.still_prompt.strip() and self.still_scene.strip():
            self.still_prompt = self.still_scene.strip()
        if not self.motion_action.strip() and self.motion_prompt.strip():
            self.motion_action = self.motion_prompt.strip()
        elif not self.motion_prompt.strip() and self.motion_action.strip():
            self.motion_prompt = self.motion_action.strip()
        return self

    @field_validator("character_wardrobes", "prop_states", mode="before")
    @classmethod
    def _coerce_character_wardrobes(cls, value: object) -> dict[str, str]:
        if not isinstance(value, dict):
            return {}
        cleaned: dict[str, str] = {}
        for k, v in value.items():
            if isinstance(k, str) and isinstance(v, str):
                ks = k.strip()
                vs = v.strip()
                if ks and vs:
                    cleaned[ks] = vs
        return cleaned

    @field_validator("prop_placements", mode="before")
    @classmethod
    def _coerce_prop_placements(cls, value: object) -> dict[str, PropPlacement]:
        if not isinstance(value, dict):
            return {}
        out: dict[str, PropPlacement] = {}
        for k, v in value.items():
            if not (isinstance(k, str) and (ks := k.strip())):
                continue
            if isinstance(v, PropPlacement):
                out[ks] = v
            elif isinstance(v, str):
                try:
                    out[ks] = PropPlacement(v.strip().casefold())
                except ValueError:
                    continue
        return out

    @field_validator("is_flashback", "background_crowd_receding", "mirror_staging", mode="before")
    @classmethod
    def _coerce_shot_flashback(cls, value: object) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes")
        return False

    @field_validator(
        "smile_intended",
        "contains_people",
        "expected_open_mouth",
        "expected_oscillation",
        "expected_extra_faces",
        "ensemble_stage",
        "inhabited_background",
        mode="before",
    )
    @classmethod
    def _coerce_optional_bool(cls, value: object) -> bool | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in ("", "null", "none"):
                return None
            if norm in ("true", "yes", "1"):
                return True
            if norm in ("false", "no", "0"):
                return False
        return None

    @field_validator("subject_locomotion", mode="before")
    @classmethod
    def _tolerate_subject_locomotion(cls, value: object) -> SubjectLocomotion | None:
        if not isinstance(value, str):
            return None
        norm = "_".join(value.strip().lower().replace("-", " ").split())
        if norm in ("stationary", "still", "none", "static"):
            return "stationary"
        if norm in ("in_place", "inplace"):
            return "in_place"
        if norm in ("traveling", "travelling", "travels", "moving"):
            return "traveling"
        return None

    @field_validator("lighting_change", mode="before")
    @classmethod
    def _tolerate_lighting_change(cls, value: object) -> LightingChange | None:
        if not isinstance(value, str):
            return None
        norm = "_".join(value.strip().lower().replace("-", " ").split())
        if norm in ("none", "steady", "constant"):
            return "none"
        if norm in ("darken", "darkening", "dim", "dimming", "fade_out"):
            return "darken"
        if norm in ("brighten", "brightening", "fade_in"):
            return "brighten"
        if norm in ("strobe", "strobing", "flash", "flashing"):
            return "strobe"
        if norm in ("moving_source", "moving_light", "sweeping_light"):
            return "moving_source"
        return None

    @field_validator("prompt_labels", "motion_facts", mode="before")
    @classmethod
    def _tolerate_prompt_labels(cls, value: object) -> object:
        return value if isinstance(value, dict) else None

    @field_validator("focal_objects", mode="before")
    @classmethod
    def _coerce_focal_objects(cls, value: object) -> list[str]:
        if not isinstance(value, (list, tuple)):
            return []
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, str):
                continue
            norm = sanitize_prompt_text(item, max_chars=60)
            if not norm:
                continue
            key = norm.casefold()
            if key not in seen:
                seen.add(key)
                cleaned.append(norm)
                if len(cleaned) >= 8:
                    break
        return cleaned

    @field_validator("anchor_line", "visual_setup", mode="before")
    @classmethod
    def _coerce_shot_doc2_str(cls, value: object) -> object:
        return _none_to_str(value)

    @field_validator("characters", "props", "music_direction_cues", mode="before")
    @classmethod
    def _coerce_null_list(cls, value: object) -> object:
        return _none_to_list(value)

    @field_validator("camera_angle", mode="before")
    @classmethod
    def _coerce_camera_angle(cls, value: object) -> CameraAnglePreset | None:
        if isinstance(value, CameraAnglePreset):
            return value
        if not isinstance(value, str) or not value.strip():
            return None
        return parse_camera_angle_preset(sanitize_prompt_text(value, max_chars=120))

    @field_validator("camera_move", mode="before")
    @classmethod
    def _coerce_camera_move(cls, value: object) -> CameraMove | None:
        if isinstance(value, CameraMove):
            return value
        if not isinstance(value, str) or not value.strip():
            return None
        return parse_camera_move(sanitize_prompt_text(value, max_chars=120))

    @field_validator("face_visibility", mode="before")
    @classmethod
    def _coerce_face_visibility(cls, value: object) -> FaceVisibilityMode | None:
        if isinstance(value, FaceVisibilityMode):
            return value
        if not isinstance(value, str) or not value.strip():
            return None
        return parse_face_visibility(sanitize_prompt_text(value, max_chars=120))

    @field_validator("camera_side", mode="before")
    @classmethod
    def _tolerate_camera_side(cls, value: object) -> str:
        if not isinstance(value, str):
            return ""
        norm = value.strip().lower()
        return norm if norm in ("left", "center", "right") else ""

    @field_validator("look_direction", mode="before")
    @classmethod
    def _tolerate_look_direction(cls, value: object) -> str:
        if not isinstance(value, str):
            return ""
        norm = "_".join(value.strip().lower().replace("-", " ").split())
        if norm in ("left", "screen_left", "frame_left"):
            return "screen_left"
        if norm in ("right", "screen_right", "frame_right"):
            return "screen_right"
        if norm in ("camera", "lens", "direct", "center"):
            return "camera"
        return ""

    @field_validator("ots_shoulder", mode="before")
    @classmethod
    def _tolerate_ots_shoulder(cls, value: object) -> str:
        if not isinstance(value, str):
            return ""
        norm = value.strip().lower()
        if "left" in norm:
            return "left"
        if "right" in norm:
            return "right"
        return ""

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_safe_id(value, "shot id")

    @field_validator("type", mode="before")
    @classmethod
    def _tolerate_type_spelling(cls, value: object) -> object:
        return _normalize_choice(value)

    @field_validator("framing", mode="before")
    @classmethod
    def _tolerate_framing_spelling(cls, value: object) -> object:
        normalized = _normalize_choice(value)
        return None if normalized in ("", "none", "null", "n/a") else normalized

    @field_validator("composited_surface", mode="before")
    @classmethod
    def _tolerate_composited_surface(
        cls, value: object
    ) -> Literal["screen", "mirror", "sign"] | None:
        if not isinstance(value, str):
            return None
        norm = value.strip().lower()
        if norm in ("screen", "mirror", "sign"):
            return norm  # type: ignore[return-value]
        return None


class ShotBatchReply(_Reply):
    shots: list[ShotCreative]


def _emit_milestone(
    on_milestone: Callable[[str, dict[str, Any]], None] | None,
    key: str,
    payload: dict[str, Any],
) -> None:
    if on_milestone is None:
        return
    try:
        on_milestone(key, payload)
    except Exception as exc:
        log.warning("Planning milestone callback %r failed: %s", key, exc)


def _clean_milestone_str_list(raw: Any) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        return []
    return [item.strip() for item in raw if isinstance(item, str) and item.strip()]


def _serialize_interpretation_milestone(
    interp: SongInterpretation | None,
) -> dict[str, Any] | None:
    if interp is None:
        return None
    meaning = interp.meaning.strip() if isinstance(interp.meaning, str) else ""
    tone = interp.tone.strip() if isinstance(interp.tone, str) else ""
    music_feel = interp.music_feel.strip() if isinstance(interp.music_feel, str) else ""
    visual_motifs = _clean_milestone_str_list(interp.visual_motifs)
    lyric_music_friction = (
        interp.lyric_music_friction.strip() if isinstance(interp.lyric_music_friction, str) else ""
    )
    anchor_lines = _clean_milestone_str_list(interp.anchor_lines)
    napkin_motif = interp.napkin_motif.strip() if isinstance(interp.napkin_motif, str) else ""
    literal_traps = _clean_milestone_str_list(interp.literal_traps)
    raw_beats = interp.section_beats if isinstance(interp.section_beats, (list, tuple)) else ()
    section_beats = [
        {
            "section": beat.section.strip(),
            "emotion": beat.emotion.strip() if isinstance(beat.emotion, str) else "",
            "story_function": (
                beat.story_function.strip() if isinstance(beat.story_function, str) else ""
            ),
            "visual_beat": beat.visual_beat.strip() if isinstance(beat.visual_beat, str) else "",
            "camera_energy": (
                beat.camera_energy.strip() if isinstance(beat.camera_energy, str) else ""
            ),
        }
        for beat in raw_beats
        if isinstance(getattr(beat, "section", None), str) and beat.section.strip()
    ]
    if not (
        meaning
        or tone
        or music_feel
        or visual_motifs
        or lyric_music_friction
        or anchor_lines
        or napkin_motif
        or literal_traps
        or section_beats
    ):
        return None
    return {
        "meaning": meaning,
        "tone": tone,
        "music_feel": music_feel,
        "visual_motifs": visual_motifs,
        "lyric_music_friction": lyric_music_friction,
        "anchor_lines": anchor_lines,
        "napkin_motif": napkin_motif,
        "literal_traps": literal_traps,
        "section_beats": section_beats,
    }


def _treatment_cast_payload(manifest: Manifest) -> dict[str, Any]:
    bible = manifest.visual_bible
    if manifest.characters:
        characters = [
            {
                "id": cid,
                "name": char.name,
                "role": getattr(char, "role", None),
                "appearance": char.appearance,
                "wardrobe_ids": list(char.wardrobe_ids),
            }
            for cid, char in manifest.characters.items()
        ]
    elif (
        manifest.character.name.strip()
        or manifest.character.appearance.strip()
        or manifest.character.wardrobe
    ):
        solo = manifest.character
        solo_id = _slug_id(solo.name, "character id", "lead") if solo.name.strip() else "lead"
        characters = [
            {
                "id": solo_id,
                "name": solo.name,
                "role": getattr(solo, "role", None),
                "appearance": solo.appearance,
                "wardrobe_ids": list(solo.wardrobe_ids),
            }
        ]
    else:
        characters = []
    payload: dict[str, Any] = {
        "characters": characters,
        "settings": [{"name": s.name, "description": s.description} for s in bible.settings],
        "concept": bible.concept,
    }
    interp_payload = _serialize_interpretation_milestone(bible.interpretation)
    if interp_payload is not None:
        payload["interpretation"] = interp_payload
    return payload


def _prepare_planning_inputs(
    config: ProjectConfig,
    analysis: Analysis,
    lyrics_text: str,
    style_text: str,
    exclusions: Sequence[str] | None = None,
) -> tuple[ProjectConfig, str, str, list[str], bool]:
    if tuning_mod.is_starter_input_text(lyrics_text, "lyrics.txt"):
        lyrics_text = ""
    if tuning_mod.is_starter_input_text(style_text, "style.md"):
        style_text = ""
    config, tuned_adjustments = tuning_mod.tune_config_for_planning(
        config, analysis, lyrics_text=lyrics_text, style_text=style_text
    )
    for adj in tuned_adjustments:
        log.info(
            "Auto-tuned %s: %r -> %r (%s)",
            adj.key,
            adj.current,
            adj.recommended,
            adj.reason,
        )
    merged_exclusions = normalize_exclusions(
        [
            *config.inputs.exclusions,
            *prompts.parse_exclusions_from_style(style_text),
            *(exclusions or ()),
        ]
    )
    solo_vocals = _is_solo_vocal_track(
        config, analysis, lyrics_text=lyrics_text, style_text=style_text
    )
    return config, lyrics_text, style_text, merged_exclusions, solo_vocals


_TREATMENT_NEGATION_WORDS = frozenset(
    {
        "no",
        "not",
        "never",
        "without",
        "avoid",
        "avoiding",
        "zero",
        "non",
        "nobody",
        "forbid",
        "forbidden",
        "forbidding",
    }
)
_RULE_PROHIBITION_RE = re.compile(
    r"\b(?:no|never|do\s+not|don't|avoid(?:ing)?|forbid(?:s|den|ding)?|zero|without|"
    r"must\s+not|cannot|can't|ban(?:s|ned|ning)?|prohibit(?:s|ed|ing)?)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TreatmentRuleConflict:
    """One deterministic conflict between a treatment rule/exclusion and a section beat."""

    section: str
    rule: str
    matched: str
    reason: str


class _SectionBeatRepairReply(_Reply):
    section_beats: list[SectionBeatReply] = Field(default_factory=list)


_TREATMENT_RULE_CATEGORIES: tuple[tuple[str, re.Pattern[str], re.Pattern[str], str, bool], ...] = (
    (
        "lipsync_ban",
        re.compile(
            r"\b(?:lip[\s-]?sync(?:ing)?|singing(?:\s+to\s+(?:the\s+)?camera)?|"
            r"mouthing\s+lyrics?|vocal\s+lip[\s-]?sync|direct\s+singing)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:lip[\s-]?sync(?:s|ing)?|"
            r"(?:sings?|singing)\s+(?:the|a|directly|to\s+(?:the\s+)?camera|into\s+(?:the\s+)?lens|"
            r"lyrics?|chorus|verse|hook|lines?)|"
            r"(?:mouths?|mouthing|whispers?|whispering)\s+(?:the\s+)?(?:lyrics?|words?|lines?|chorus|verse|song))\b",
            re.IGNORECASE,
        ),
        "section beat requests singing/lip-sync despite a rule forbidding it",
        False,
    ),
    (
        "closeup_ban",
        re.compile(r"\b(?:(?:extreme|tight)\s+)?close[\s-]?ups?\b", re.IGNORECASE),
        re.compile(r"\b(?:(?:extreme|tight)\s+)?close[\s-]?ups?\b", re.IGNORECASE),
        "section beat requests close-up framing despite a rule forbidding close-ups",
        True,
    ),
    (
        "supernatural_vanish_ban",
        re.compile(
            r"\b(?:vanish(?:es|ing)?|disappear(?:s|ing)?|fad(?:e|es|ing)\s+away|"
            r"dissolv(?:e|es|ing)|teleport(?:s|ing)?|ghosts?|supernatural|"
            r"phantom\s+reflections?|impossible\s+reflections?|magic(?:al)?)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:vanish(?:es|ing)?(?:\s+into\s+thin\s+air)?|"
            r"disappear(?:s|ing)?(?:\s+into\s+(?:thin\s+air|nothing|empty\s+air))?|"
            r"(?:she|he|they|figure|person|singer|character|subject|reflection)\s+"
            r"(?:(?:slowly|gradually|suddenly)\s+)?(?:dissolv(?:es?|ing)|fad(?:es?|ing))\s+"
            r"(?:away|into)|"
            r"teleport(?:s|ing)?|"
            r"(?:appears?|visible|seen)\s+(?:only|solely)\s+in\s+(?:the|a)\s+mirror)\b",
            re.IGNORECASE,
        ),
        "section beat depicts vanishing/dissolving/phantom effects forbidden by rules",
        False,
    ),
    (
        "mirror_ban",
        re.compile(r"\b(?:mirrors?|mirror\s+reflections?)\b", re.IGNORECASE),
        re.compile(r"\b(?:mirrors?|mirror\s+reflections?)\b", re.IGNORECASE),
        "section beat uses a mirror despite a rule forbidding mirrors",
        False,
    ),
    (
        "direct_camera_gaze_ban",
        re.compile(
            r"\b(?:direct\s+(?:eye\s+contact|camera\s+(?:gaze|look))|"
            r"look(?:s|ing)?\s+(?:directly\s+)?(?:at|into)\s+(?:the\s+)?(?:camera|lens)|"
            r"stare(?:s|ing)?\s+(?:directly\s+)?(?:at|into)\s+(?:the\s+)?(?:camera|lens)|"
            r"break(?:s|ing)?\s+the\s+fourth\s+wall)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:direct\s+(?:eye\s+contact|gaze\s+(?:at|into)\s+(?:the\s+)?(?:camera|lens))|"
            r"(?:looks?|looking|stares?|staring|gazes?|gazing)\s+directly\s+"
            r"(?:at|into)\s+(?:the\s+)?(?:camera|lens)|"
            r"breaks?\s+the\s+fourth\s+wall)\b",
            re.IGNORECASE,
        ),
        "section beat requests direct camera eye contact forbidden by rules",
        False,
    ),
    (
        "handheld_ban",
        re.compile(r"\b(?:handheld|shaky[\s-]?cam(?:era)?)\b", re.IGNORECASE),
        re.compile(r"\b(?:handheld|shaky[\s-]?cam(?:era)?)\b", re.IGNORECASE),
        "section beat requests handheld/shaky camera forbidden by rules/camera_bans",
        False,
    ),
    (
        "aerial_ban",
        re.compile(r"\b(?:aerial|drone|bird'?s[\s-]+eye|overhead\s+shots?)\b", re.IGNORECASE),
        re.compile(
            r"\b(?:aerial|drone|bird'?s[\s-]+eye|overhead\s+(?:wide|shot|view))\b", re.IGNORECASE
        ),
        "section beat requests aerial/overhead camera forbidden by rules/camera_bans",
        False,
    ),
    (
        "montage_ban",
        re.compile(r"\b(?:split[\s-]*screen|time[\s-]*lapse)\b", re.IGNORECASE),
        re.compile(r"\b(?:split[\s-]*screen|time[\s-]*lapse)\b", re.IGNORECASE),
        "section beat requests split-screen/time-lapse forbidden by rules",
        False,
    ),
)

_TREATMENT_CONFLICT_REPAIR_SYSTEM = """You are a senior music-video director fixing rule
contradictions in a treatment's section_beats BEFORE shot direction begins.

You receive:
- The visual bible's production rules, global exclusions, and camera/lighting bans.
- ONLY the conflicting section_beats entries and the exact conflict(s) detected on each.

Rules:
1. Revise ONLY the conflicting phrasing or shot_scale_progression on each listed section beat so
   it 100% obeys every rule, exclusion, and ban while preserving the section's exact 'section'
   name, emotional arc, story_function, visual_setup, and narrative continuity.
2. Never introduce new rule violations or exclusions.
3. Return a JSON object with 'section_beats' containing one revised entry per input section."""


def _find_unnegated_treatment_match(pattern: re.Pattern[str], text: str) -> str | None:
    if not text:
        return None
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 36) : match.start()]
        clause = re.split(r"[.!?;:\n]", prefix)[-1]
        preceding = re.findall(r"[a-z]+", clause.lower())[-3:]
        if any(word in _TREATMENT_NEGATION_WORDS for word in preceding):
            continue
        return match.group(0)
    return None


def _rule_forbids_pattern(rule: str, pattern: re.Pattern[str]) -> bool:
    """True when a prohibition word precedes ``pattern`` within the same clause of ``rule``."""
    for match in pattern.finditer(rule):
        prefix = rule[max(0, match.start() - 56) : match.start()]
        clause = re.split(r"[.!?;:\n]", prefix)[-1]
        if _RULE_PROHIBITION_RE.search(clause):
            return True
    return False


def find_treatment_rule_conflicts(bible: VisualBible) -> list[TreatmentRuleConflict]:
    """Deterministically detect conflicts between treatment rules/exclusions and section_beats."""
    interp = bible.interpretation
    if interp is None or not interp.section_beats:
        return []
    conflicts: list[TreatmentRuleConflict] = []
    seen_keys: set[tuple[str, str]] = set()

    # Collect active category bans from prohibitive rules and camera_bans.
    active_bans: list[tuple[str, str, re.Pattern[str], str, bool]] = []
    for rule in bible.rules:
        if not rule or not _RULE_PROHIBITION_RE.search(rule):
            continue
        for cat_id, rule_pat, beat_pat, reason, check_closeup_prog in _TREATMENT_RULE_CATEGORIES:
            if _rule_forbids_pattern(rule, rule_pat):
                active_bans.append((cat_id, rule, beat_pat, reason, check_closeup_prog))
    for ban in bible.camera_bans:
        if not ban:
            continue
        for cat_id, rule_pat, beat_pat, reason, check_closeup_prog in _TREATMENT_RULE_CATEGORIES:
            if rule_pat.search(ban):
                active_bans.append(
                    (cat_id, f"camera_ban: {ban}", beat_pat, reason, check_closeup_prog)
                )

    exclusion_patterns: list[tuple[str, re.Pattern[str]]] = []
    for raw_excl in bible.exclusions:
        core = prompts.exclusion_core(raw_excl).strip()
        if len(core) < 3:
            continue
        if core.lower().endswith("ies") and len(core) > 4:
            stem = re.escape(core[:-3]) + r"(?:y|ies)"
        elif core.lower().endswith("es") and len(core) > 4 and core[-3].lower() in "sxzho":
            stem = re.escape(core[:-2]) + r"(?:es)?"
        elif core.lower().endswith("s") and not core.lower().endswith("ss") and len(core) > 3:
            stem = re.escape(core[:-1]) + r"s?"
        else:
            stem = re.escape(core) + r"(?:s|es)?"
        exclusion_patterns.append((raw_excl, re.compile(rf"\b{stem}\b", re.IGNORECASE)))

    for beat in interp.section_beats:
        beat_text = " ".join(
            part
            for part in (
                beat.entry_state,
                beat.visual_beat,
                beat.blocking,
                *beat.beat_progression,
                beat.exit_state,
                beat.camera_energy,
            )
            if part
        )
        for cat_id, rule_text, beat_pat, reason, check_closeup_prog in active_bans:
            key = (beat.section.casefold(), cat_id)
            if key in seen_keys:
                continue
            matched = _find_unnegated_treatment_match(beat_pat, beat_text)
            if (
                matched is None
                and check_closeup_prog
                and Framing.CLOSE_UP in beat.shot_scale_progression
            ):
                matched = "shot_scale_progression=close_up"
            if matched is not None:
                seen_keys.add(key)
                conflicts.append(
                    TreatmentRuleConflict(
                        section=beat.section,
                        rule=rule_text,
                        matched=matched,
                        reason=reason,
                    )
                )
        for raw_excl, excl_pat in exclusion_patterns:
            key = (beat.section.casefold(), f"excl:{raw_excl.casefold()}")
            if key in seen_keys:
                continue
            matched = _find_unnegated_treatment_match(excl_pat, beat_text)
            if matched is not None:
                seen_keys.add(key)
                conflicts.append(
                    TreatmentRuleConflict(
                        section=beat.section,
                        rule=f"exclusion: {raw_excl}",
                        matched=matched,
                        reason=f"section beat depicts excluded element {raw_excl!r}",
                    )
                )
    return conflicts


def _repair_treatment_rule_conflicts(
    bible: VisualBible,
    conflicts: Sequence[TreatmentRuleConflict],
    llm: LLMClient,
) -> list[str]:
    """Run one targeted LLM revision on ONLY the section beats that contradict rules/exclusions."""
    interp = bible.interpretation
    if interp is None or not conflicts:
        return []
    by_section: dict[str, list[TreatmentRuleConflict]] = {}
    for c in conflicts:
        by_section.setdefault(c.section.casefold(), []).append(c)

    target_beats = [b for b in interp.section_beats if b.section.casefold() in by_section]
    if not target_beats:
        return []

    parts: list[str] = []
    if bible.rules:
        parts.append("PRODUCTION RULES:\n" + "\n".join(f"- {r}" for r in bible.rules))
    if bible.exclusions:
        parts.append("GLOBAL EXCLUSIONS:\n" + "\n".join(f"- {e}" for e in bible.exclusions))
    if bible.camera_bans:
        parts.append("BANNED CAMERA CHOICES:\n" + "\n".join(f"- {b}" for b in bible.camera_bans))
    if bible.lighting_bans:
        parts.append(
            "BANNED LIGHTING CHOICES:\n" + "\n".join(f"- {b}" for b in bible.lighting_bans)
        )

    beat_blocks: list[str] = []
    for beat in target_beats:
        c_lines = "\n".join(
            f"  - rule={c.rule!r} matched={c.matched!r}: {c.reason}"
            for c in by_section[beat.section.casefold()]
        )
        beat_blocks.append(
            f"SECTION: {beat.section}\n"
            f"CURRENT BEAT JSON: {beat.model_dump_json()}\n"
            f"CONFLICTS TO RESOLVE:\n{c_lines}"
        )
    parts.append("\n\n".join(beat_blocks))

    try:
        reply = llm.complete_json(
            system=_TREATMENT_CONFLICT_REPAIR_SYSTEM,
            content=[text_block("\n\n".join(parts))],
            schema=_SectionBeatRepairReply,
        )
    except (LLMError, LLMUnavailableError) as exc:
        log.warning("Treatment rule-conflict repair skipped (%s); keeping original beats.", exc)
        return []

    revised_by_cf = {
        sanitize_prompt_text(b.section, max_chars=160).casefold(): b
        for b in reply.section_beats
        if sanitize_prompt_text(b.section, max_chars=160)
    }
    repaired_sections: list[str] = []
    for idx, beat in enumerate(interp.section_beats):
        key = beat.section.casefold()
        if key not in by_section or key not in revised_by_cf:
            continue
        rev = revised_by_cf[key]
        interp.section_beats[idx] = SectionBeat(
            section=beat.section,
            emotion=sanitize_prompt_text(rev.emotion, max_chars=240) or beat.emotion,
            story_function=(
                sanitize_prompt_text(rev.story_function, max_chars=240) or beat.story_function
            ),
            entry_state=sanitize_prompt_text(rev.entry_state, max_chars=320) or beat.entry_state,
            visual_beat=sanitize_prompt_text(rev.visual_beat, max_chars=400) or beat.visual_beat,
            blocking=sanitize_prompt_text(rev.blocking, max_chars=320) or beat.blocking,
            beat_progression=[
                cleaned
                for step in rev.beat_progression[:8]
                if (cleaned := sanitize_prompt_text(step, max_chars=240))
            ]
            or list(beat.beat_progression),
            exit_state=sanitize_prompt_text(rev.exit_state, max_chars=320) or beat.exit_state,
            camera_energy=(
                sanitize_prompt_text(rev.camera_energy, max_chars=240) or beat.camera_energy
            ),
            target_asl_sec=rev.target_asl_sec
            if rev.target_asl_sec is not None
            else beat.target_asl_sec,
            shot_scale_progression=list(rev.shot_scale_progression)
            or list(beat.shot_scale_progression),
            visual_setup=rev.visual_setup.strip().upper() or beat.visual_setup,
            is_flashback=bool(rev.is_flashback) if rev.is_flashback else beat.is_flashback,
        )
        repaired_sections.append(beat.section)
    return repaired_sections


def _build_treatment_internal(
    config: ProjectConfig,
    analysis: Analysis,
    lyrics_text: str,
    style_text: str,
    llm: LLMClient | None,
    *,
    mix_path: Path | None = None,
    audio_llm: LLMClient | None = None,
    exclusions: Sequence[str] | None = None,
    on_milestone: Callable[[str, dict[str, Any]], None] | None = None,
) -> tuple[Manifest, set[str]]:
    config, lyrics_text, style_text, merged_exclusions, solo_vocals = _prepare_planning_inputs(
        config, analysis, lyrics_text, style_text, exclusions=exclusions
    )
    manifest = Manifest(
        approval_schema_version=APPROVAL_SCHEMA_VERSION,
        title=config.title,
        duration=analysis.duration,
        fps=config.video.fps,
        fps_rational=config.video.fps_rational,
    )
    video_style = config.planning.video_style
    if llm is None:
        log.warning("LLM disabled: using rule-based direction. Edit manifest.json to refine it.")
        manifest.visual_bible = prompts.sync_bible_exclusions(
            VisualBible(style=" ".join(style_text.split()), exclusions=merged_exclusions)
        )
    else:
        listening_notes: AudioListeningNotes | None = None
        wants_listen = config.planning.audio_listen != "never" and (
            config.planning.audio_listen == "always" or not getattr(llm, "supports_audio", False)
        )
        effective_audio_llm = (
            audio_llm
            if (audio_llm is not None and getattr(audio_llm, "supports_audio", False))
            else (
                llm
                if (
                    config.planning.audio_listen == "always"
                    and getattr(llm, "supports_audio", False)
                )
                else None
            )
        )
        if (
            wants_listen
            and mix_path is not None
            and mix_path.is_file()
            and effective_audio_llm is not None
        ):
            listening_notes = _listen_to_audio(
                effective_audio_llm,
                mix_path,
                lyrics_text=lyrics_text,
                analysis=analysis,
            )
        _write_bible(
            manifest,
            lyrics_text,
            style_text,
            llm,
            analysis=analysis,
            mix_path=mix_path,
            audio_notes=listening_notes,
            video_style=video_style,
            exclusions=merged_exclusions,
            max_props=config.planning.max_props,
            solo_vocals=solo_vocals,
        )
        rule_conflicts = find_treatment_rule_conflicts(manifest.visual_bible)
        if rule_conflicts:
            log.warning(
                "Treatment rule conflict(s) detected (%d); running targeted beat repair: %s",
                len(rule_conflicts),
                "; ".join(f"{c.section}: {c.reason}" for c in rule_conflicts[:6]),
            )
            _repair_treatment_rule_conflicts(manifest.visual_bible, rule_conflicts, llm)
    explicit_asl_sections = {
        b.section.strip().casefold()
        for b in (
            manifest.visual_bible.interpretation.section_beats
            if manifest.visual_bible.interpretation
            else ()
        )
        if b.section.strip() and b.target_asl_sec is not None
    }
    _finalize_visual_bible(
        manifest,
        config,
        analysis,
        lyrics_text,
        style_text,
        video_style=video_style,
        from_llm=llm is not None,
    )
    if on_milestone is not None:
        _emit_milestone(on_milestone, "treatment_cast", _treatment_cast_payload(manifest))
    return manifest, explicit_asl_sections


def build_treatment(
    config: ProjectConfig,
    analysis: Analysis,
    lyrics_text: str,
    style_text: str,
    llm: LLMClient | None,
    *,
    mix_path: Path | None = None,
    audio_llm: LLMClient | None = None,
    exclusions: Sequence[str] | None = None,
    on_milestone: Callable[[str, dict[str, Any]], None] | None = None,
) -> Manifest:
    """Draft the pre-shot visual bible, story arc, cast, and sets without directing shots yet."""
    manifest, _ = _build_treatment_internal(
        config,
        analysis,
        lyrics_text,
        style_text,
        llm,
        mix_path=mix_path,
        audio_llm=audio_llm,
        exclusions=exclusions,
        on_milestone=on_milestone,
    )
    return manifest


def direct_manifest_shots(
    manifest: Manifest,
    config: ProjectConfig,
    analysis: Analysis,
    lyrics_text: str,
    style_text: str,
    llm: LLMClient | None,
    *,
    exclusions: Sequence[str] | None = None,
    on_milestone: Callable[[str, dict[str, Any]], None] | None = None,
    explicit_asl_sections: set[str] | None = None,
    prompt_event_sink: PromptEventSink | None = None,
) -> Manifest:
    """Direct beat-locked shots using an existing (possibly user-edited) treatment manifest."""
    config, lyrics_text, style_text, merged_exclusions, solo_vocals = _prepare_planning_inputs(
        config, analysis, lyrics_text, style_text, exclusions=exclusions
    )
    manifest.duration = analysis.duration
    manifest.fps = config.video.fps
    manifest.fps_rational = config.video.fps_rational
    combined_exclusions = normalize_exclusions(
        [*manifest.visual_bible.exclusions, *merged_exclusions]
    )
    manifest.visual_bible.exclusions = combined_exclusions
    prompts.sync_bible_exclusions(manifest.visual_bible)

    video_style = config.planning.video_style
    if manifest.visual_bible.interpretation is None or not manifest.visual_bible.setup_blueprint:
        _finalize_visual_bible(
            manifest,
            config,
            analysis,
            lyrics_text,
            style_text,
            video_style=video_style,
            from_llm=llm is not None,
        )

    # Derive multi-singer section snapping deterministically from lyric section tags and
    # acoustic voice turns BEFORE directing shots, so cut points never vary with model output.
    if config.video.snap_sections == "auto":
        solo_voices = {t.voice for t in analysis.vocal_turns if t.voice != BOTH_VOICES}
        snap_sections = has_multiple_section_singers(analysis, lyrics_text) or len(solo_voices) >= 2
    else:
        snap_sections = config.video.snap_sections == "always"
    section_target_asl = (
        {
            b.section.strip(): float(b.target_asl_sec)
            for b in manifest.visual_bible.interpretation.section_beats
            if b.section.strip() and b.target_asl_sec is not None
        }
        if manifest.visual_bible.interpretation is not None
        else {}
    )
    manifest.shots = _timed_shots(
        config, analysis, snap_sections=snap_sections, section_target_asl=section_target_asl or None
    )
    _retime_shots_for_section_asl(
        manifest,
        config,
        analysis,
        explicit_sections=explicit_asl_sections if explicit_asl_sections is not None else set(),
        from_llm=llm is not None,
    )
    if video_style is not VideoStyle.VISUAL and config.planning.max_broll_share is not None:
        _enforce_max_broll_share(manifest.shots, config.planning.max_broll_share)
    voice_map = (
        _map_voices_to_characters(analysis, manifest)
        if video_style is VideoStyle.LIPSYNC and not solo_vocals
        else {}
    )
    polyphonic_demoted = 0
    polyphonic_guard_active: bool | None = None
    polyphonic_exempt_sections: set[str] = set()
    if video_style is VideoStyle.LIPSYNC and config.planning.suppress_polyphonic_lipsync:
        eff_poly_spans = _effective_polyphonic_spans(
            analysis,
            lyrics_text=lyrics_text,
            max_lipsync_share=config.planning.max_lipsync_share,
        )
        polyphonic_exempt_sections = _stacked_polyphonic_sections(
            manifest.shots,
            analysis,
            eff_poly_spans,
            manifest.characters,
            solo_vocals=solo_vocals,
        )
        polyphonic_demoted, polyphonic_guard_active = _demote_polyphonic_solo_lipsync(
            manifest.shots,
            analysis,
            manifest.characters,
            voice_map,
            lyrics_text=lyrics_text,
            solo_vocals=solo_vocals,
            max_lipsync_share=config.planning.max_lipsync_share,
            exempt_sections=polyphonic_exempt_sections,
        )
    elif video_style is VideoStyle.LIPSYNC:
        polyphonic_guard_active = False
    if (
        video_style is VideoStyle.LIPSYNC
        and config.planning.cap_sustained_lipsync
        and analysis.vocal_sustains
    ):
        sustain_cutaways = _cap_sustained_lipsync(
            manifest,
            config,
            analysis,
            voice_map=voice_map,
            solo_vocals=solo_vocals,
        )
        if sustain_cutaways:
            log.info(
                "Sustained-note lip-sync cap adjusted %d shot(s) across %d held vocal span(s).",
                sustain_cutaways,
                len(analysis.vocal_sustains),
            )
    if video_style is VideoStyle.LIPSYNC and config.planning.max_lipsync_share is not None:
        # After the bible and polyphonic demotion, so max_lipsync_share goes to clean
        # monophonic vocal shots rather than polyphonic windows.
        allow_action_perf = len(manifest.shots) >= 12
        effective_max_share, verse_min_share = _resolve_lipsync_budget(
            config,
            analysis,
            manifest.shots,
            allow_action_performance=allow_action_perf,
        )
        vocal_onset = _first_vocal_onset_seconds(analysis, manifest.shots)
        protect_opening_before = (
            OPENING_VOCAL_DEADLINE_SECONDS
            if (vocal_onset is not None and vocal_onset < OPENING_VOCAL_DEADLINE_SECONDS)
            else None
        )
        _thin_lipsync(
            manifest.shots,
            effective_max_share,
            lambda shot: _shot_singer_hint(
                shot, analysis, manifest.characters, voice_map, solo_vocals=solo_vocals
            ),
            allow_action_performance=allow_action_perf,
            verse_min_share=verse_min_share,
            max_broll_share=config.planning.max_broll_share,
            protect_opening_before=protect_opening_before,
        )
    if config.video.multi_take_coverage:
        before_cov = len(manifest.shots)
        profile_take_cap = _resolve_profile_coverage_take_cap(config)
        manifest.shots = coverage_mod.apply_multi_take_coverage(
            manifest.shots,
            config.video,
            analysis=analysis,
            profile_take_cap=profile_take_cap,
        )
        if len(manifest.shots) != before_cov:
            log.info(
                "Multi-take coverage consolidated %d shot(s) into %d coverage/narrative shot(s).",
                before_cov,
                len(manifest.shots),
            )
    polyphonic_demoted += _direct_shots(
        manifest,
        config,
        llm,
        analysis=analysis,
        voice_map=voice_map,
        style_text=style_text,
        solo_vocals=solo_vocals,
        lyrics_text=lyrics_text,
        polyphonic_guard_active=polyphonic_guard_active,
        polyphonic_exempt_sections=polyphonic_exempt_sections,
        prompt_event_sink=prompt_event_sink,
    )
    lipsync_count = sum(1 for s in manifest.shots if s.type is ShotType.LIPSYNC)
    lyric_shot_count = sum(1 for s in manifest.shots if (s.lyrics or "").strip())
    if (
        config.planning.video_style is VideoStyle.LIPSYNC
        and lipsync_count == 0
        and lyric_shot_count > 0
    ):
        log.warning(
            "Planned 0/%d lipsync shots despite %d lyric-bearing shots "
            "(vocal_windows=%d, lyric_lines=%d, max_lipsync_share=%s, min_vocal_fraction=%.2f)",
            len(manifest.shots),
            lyric_shot_count,
            len(analysis.vocal_windows),
            len(analysis.lyric_lines),
            config.planning.max_lipsync_share,
            config.video.lipsync_min_vocal_fraction,
        )
    if on_milestone is not None:
        _emit_milestone(
            on_milestone,
            "shot_planning",
            {
                "total_shots": len(manifest.shots),
                "lipsync_shots": lipsync_count,
                "broll_shots": sum(1 for s in manifest.shots if s.type != ShotType.LIPSYNC),
                "polyphonic_demoted": polyphonic_demoted,
            },
        )
    for shot in manifest.shots:
        if (
            shot.type is ShotType.PERFORMANCE
            and not shot.lock_mouth
            and ((shot.lyrics or "").strip() or _shot_overlaps_vocals(shot, analysis))
        ):
            if (
                video_style is VideoStyle.LIPSYNC
                and not shot.user_locked_type
                and not shot.coverage_group
                and _is_frontal_tight_vocal_shot(shot)
            ):
                _confine_auto_performance_framing(shot)
            else:
                shot.lock_mouth = True
    _populate_slice_mutes(manifest, analysis, voice_map, solo_vocals=solo_vocals)
    for shot in manifest.shots:
        if shot.audio_slice.mute_spans and shot.vocal_dynamics is not None:
            refreshed_pre_onset = compute_pre_onset_silence_seconds(shot, analysis)
            if refreshed_pre_onset is not None:
                shot.vocal_dynamics = shot.vocal_dynamics.model_copy(
                    update={"pre_onset_silence_seconds": refreshed_pre_onset}
                )
    _report_mix(
        manifest.shots,
        has_bible=llm is not None,
        visual_bible=manifest.visual_bible,
        duration=analysis.duration,
    )
    return manifest


def build_manifest(
    config: ProjectConfig,
    analysis: Analysis,
    lyrics_text: str,
    style_text: str,
    llm: LLMClient | None,
    *,
    shots_llm: LLMClient | None = None,
    mix_path: Path | None = None,
    audio_llm: LLMClient | None = None,
    exclusions: Sequence[str] | None = None,
    on_milestone: Callable[[str, dict[str, Any]], None] | None = None,
    prompt_event_sink: PromptEventSink | None = None,
) -> Manifest:
    manifest, explicit_asl_sections = _build_treatment_internal(
        config,
        analysis,
        lyrics_text,
        style_text,
        llm,
        mix_path=mix_path,
        audio_llm=audio_llm,
        exclusions=exclusions,
        on_milestone=on_milestone,
    )
    return direct_manifest_shots(
        manifest,
        config,
        analysis,
        lyrics_text,
        style_text,
        shots_llm if shots_llm is not None else llm,
        exclusions=exclusions,
        on_milestone=on_milestone,
        explicit_asl_sections=explicit_asl_sections,
        prompt_event_sink=prompt_event_sink,
    )


def _build_interpretation(raw: SongInterpretationReply | None) -> SongInterpretation | None:
    if raw is None:
        return None
    motifs = [m.strip() for m in raw.visual_motifs if m.strip()]
    literal_traps = [t.strip() for t in raw.literal_traps if t.strip()]
    anchor_lines = [a.strip() for a in raw.anchor_lines if a.strip()]
    lyric_music_friction = raw.lyric_music_friction.strip()
    napkin_motif = raw.napkin_motif.strip()
    beats = [
        SectionBeat(
            section=sanitize_prompt_text(b.section, max_chars=160),
            emotion=sanitize_prompt_text(b.emotion, max_chars=240),
            story_function=sanitize_prompt_text(b.story_function, max_chars=240),
            entry_state=sanitize_prompt_text(b.entry_state, max_chars=320),
            visual_beat=sanitize_prompt_text(b.visual_beat, max_chars=400),
            blocking=sanitize_prompt_text(b.blocking, max_chars=320),
            beat_progression=[
                cleaned
                for step in b.beat_progression[:8]
                if (cleaned := sanitize_prompt_text(step, max_chars=240))
            ],
            exit_state=sanitize_prompt_text(b.exit_state, max_chars=320),
            camera_energy=sanitize_prompt_text(b.camera_energy, max_chars=240),
            target_asl_sec=b.target_asl_sec,
            shot_scale_progression=list(b.shot_scale_progression),
            visual_setup=b.visual_setup.strip().upper(),
            is_flashback=bool(b.is_flashback),
        )
        for b in raw.section_beats
        if sanitize_prompt_text(b.section, max_chars=160)
    ]
    meaning = raw.meaning.strip()
    tone = raw.tone.strip()
    music_feel = raw.music_feel.strip()
    if not (
        meaning
        or tone
        or music_feel
        or motifs
        or beats
        or literal_traps
        or lyric_music_friction
        or anchor_lines
        or napkin_motif
    ):
        return None
    return SongInterpretation(
        meaning=meaning,
        tone=tone,
        music_feel=music_feel,
        visual_motifs=motifs,
        literal_traps=literal_traps,
        lyric_music_friction=lyric_music_friction,
        anchor_lines=anchor_lines,
        napkin_motif=napkin_motif,
        section_beats=beats,
    )


def _listen_to_audio(
    audio_llm: LLMClient,
    mix_path: Path,
    *,
    lyrics_text: str = "",
    analysis: Analysis | None = None,
) -> AudioListeningNotes | None:
    """Run one native MP3 listening pass to supply meter, timbre, and mood to a text planner."""
    parts = [
        "Listen carefully to the attached audio track and describe its exact meter/groove, "
        "instrumentation, vocal delivery, sonic atmosphere, and structural turning points."
    ]
    if analysis is not None and analysis.tempo_bpm > 0:
        parts.append(
            f"Measured tempo/duration: ~{analysis.tempo_bpm:.0f} BPM, {analysis.duration:.0f}s."
        )
    section_list = "\n".join(f"- {name}" for name in _section_order(lyrics_text))
    if section_list:
        parts.append(f"Song sections:\n{section_list}")
    try:
        notes = complete_json_with_optional_audio(
            audio_llm,
            system=prompts.AUDIO_LISTEN_SYSTEM,
            text="\n\n".join(parts),
            schema=AudioListeningNotes,
            audio_path=mix_path,
        )
        if notes.format_for_prompt():
            log.info("Attached native audio listening notes to planning brief.")
            return notes
    except LLMError as exc:
        log.warning("Native audio listening pass failed (%s); continuing with text cues.", exc)
    return None


def _write_bible(
    manifest: Manifest,
    lyrics_text: str,
    style_text: str,
    llm: LLMClient,
    *,
    analysis: Analysis | None = None,
    mix_path: Path | None = None,
    audio_notes: AudioListeningNotes | None = None,
    video_style: VideoStyle = VideoStyle.LIPSYNC,
    exclusions: Sequence[str] = (),
    max_props: int = 3,
    solo_vocals: bool = False,
) -> None:
    section_list = "\n".join(f"- {name}" for name in _section_order(lyrics_text)) or "(none)"
    parts = [f"MUSIC STYLE AND BRIEF:\n{style_text}"]
    if analysis is not None:
        if analysis.musical_features and analysis.musical_features.summary:
            parts.append(f"MUSICAL ANALYSIS:\n{analysis.musical_features.summary}")
        elif analysis.tempo_bpm > 0:
            parts.append(
                f"MUSICAL ANALYSIS:\n~{analysis.tempo_bpm:.0f} BPM, "
                f"duration {analysis.duration:.0f}s"
            )
        genre_bits: list[str] = []
        if analysis.genre is not None:
            genre_bits.append(f"genre={analysis.genre.genre}")
        if analysis.tempo_bpm > 0:
            genre_bits.append(f"tempo=~{analysis.tempo_bpm:.0f} BPM")
        if (
            analysis.track_profile is not None
            and analysis.track_profile.syllables_per_second is not None
        ):
            genre_bits.append(
                f"vocal_density={analysis.track_profile.syllables_per_second:.1f} syl/s"
            )
        if genre_bits:
            parts.append("RHYTHM & DELIVERY PROFILE:\n" + ", ".join(genre_bits))
        active_genre = (
            analysis.genre.genre
            if analysis.genre is not None
            else genre_mod.infer_genre(style_text=style_text, tempo_bpm=analysis.tempo_bpm).genre
        )
        parts.append(
            "GENRE DIRECTING GRAMMAR (follow this genre's authentic visual & kinetic language):\n"
            + genre_mod.format_directing_brief(active_genre, style_text)
        )
        if analysis.stems and analysis.stems.summary:
            parts.append(f"ARRANGEMENT & INSTRUMENTATION:\n{analysis.stems.summary}")
        track_presence = resolve_stem_presence(analysis)
        if stem_constraints := prompts.format_track_stem_constraints(track_presence):
            parts.append(stem_constraints)
        cue_summary = format_cues_summary(analysis.cues)
        if cue_summary:
            parts.append(f"STRUCTURAL CUES:\n{cue_summary}")
        reg_summary = describe_vocal_register(analysis.vocal_turns)
        if reg_summary:
            parts.append(f"VOCAL REGISTER:\n{reg_summary}")
    if audio_notes is not None and (notes_text := audio_notes.format_for_prompt()):
        parts.append(f"NATIVE AUDIO LISTENING NOTES (HEARD DIRECTLY FROM THE TRACK):\n{notes_text}")
    if exclusions:
        parts.append(
            "GLOBAL EXCLUSIONS (NEVER SHOW IN ANY SHOT):\n"
            + "\n".join(f"- {item}" for item in exclusions)
        )
    if analysis is not None:
        if analysis.blind_gut is not None:
            bg = analysis.blind_gut
            sc = bg.physical_temperature.sensory_coordinates
            coords = (
                f"temperature_warm_to_cold={sc.temperature_warm_to_cold:+.2f}, "
                f"space_dry_to_wet={sc.space_dry_to_wet:+.2f}, "
                f"texture_glossy_to_gritty={sc.texture_glossy_to_gritty:+.2f}, "
                f"scale_intimate_to_massive={sc.scale_intimate_to_massive:+.2f}"
            )
            bg_lines = [f"Sensory temperature: {coords}"]
            if bg.emotional_gravity_anchors:
                bg_lines.append(
                    "Emotional gravity anchors: "
                    + ", ".join(
                        f"{a.timestamp_sec:.1f}s ({a.role})"
                        for a in bg.emotional_gravity_anchors[:3]
                    )
                )
            if bg.fatigue_zones:
                bg_lines.append(
                    "Fatigue zones (require visual escalation / setup flip): "
                    + ", ".join(
                        f"{z.start_sec:.1f}-{z.end_sec:.1f}s (severity={z.severity:.2f})"
                        for z in bg.fatigue_zones
                    )
                )
            parts.append("BLIND GUT PROFILE (STEP 1):\n" + "\n".join(bg_lines))
        if analysis.stem_autopsy is not None and analysis.stem_autopsy.events:
            sa_lines = [
                f"- {e.stem} {e.type} [{e.audio_start_sec:.1f}-{e.audio_end_sec:.1f}s]: "
                f"{e.director_cue}" + (" [editorial_lock]" if e.editorial_lock else "")
                for e in analysis.stem_autopsy.events[:12]
            ]
            parts.append("ISOLATED STEM AUTOPSY HIGHLIGHTS (STEP 5):\n" + "\n".join(sa_lines))
    duration_sec = analysis.duration if analysis is not None else manifest.duration
    doc2_targets = [
        f"Track duration: {duration_sec:.1f}s",
        "Setup A-E rationing: keep <= 2 visual setups before 45s and reserve C/D/E for > 45s.",
        "Mute Test restraint: choose strictly 2-3 dominant_hues.",
    ]
    if duration_sec >= 90.0:
        doc2_targets.append(
            "90s slump anchor: set escalation_anchor_sec <= 90.0 for the Second-Act Escalation."
        )
    parts.append("DIRECTION TARGETS (DOC 2):\n" + "\n".join(f"- {t}" for t in doc2_targets))
    parts.append(f"SONG SECTIONS, IN ORDER:\n{section_list}")
    parts.append(
        f"LYRICS:\n{lyrics_text}"
        if lyrics_text.strip()
        else (
            "LYRICS:\n(none provided — base the visual interpretation on the audio, "
            "musical features, and style brief)"
        )
    )
    if video_style is VideoStyle.VISUAL:
        bible_system = prompts.bible_system_prompt(prompts.VISUAL_BIBLE_SYSTEM, max_props)
    elif video_style is VideoStyle.NARRATIVE:
        bible_system = (
            f"{prompts.bible_system_prompt(prompts.BIBLE_SYSTEM, max_props)}\n\n"
            f"{prompts.NARRATIVE_BIBLE_ADDENDUM}"
        )
    else:
        bible_system = prompts.bible_system_prompt(prompts.BIBLE_SYSTEM, max_props)
    try:
        bible = complete_json_with_optional_audio(
            llm,
            system=bible_system,
            text="\n\n".join(parts),
            schema=BibleReply,
            audio_path=mix_path,
        )
    except LLMError as exc:
        raise LLMError(
            f"Could not get the visual bible from the model: {exc} Run `mvd llm-check` to test the "
            "model, or try a more capable one."
        ) from exc
    if video_style is VideoStyle.VISUAL:
        manifest.characters = {}
        manifest.primary_character = None
        manifest.character = Character()
    else:

        def _dedup_wardrobe(items: list[WardrobeReply]) -> list[WardrobeState]:
            seen_w: set[str] = set()
            out: list[WardrobeState] = []
            for w in items:
                ws = WardrobeState(
                    id=_unique_id(w.id, seen_w),
                    description=prompts.sanitize_wardrobe_description(w.description),
                    upper_body=prompts.sanitize_wardrobe_description(w.upper_body),
                    accessories=w.accessories,
                )
                if ws.upper_body:
                    ws.upper_body_source_hash = wardrobe_source_fingerprint(
                        ws.description, ws.accessories
                    )
                out.append(ws)
            return out

        characters: dict[str, Character] = {}
        seen_char_ids: set[str] = set()
        for item in bible.characters:
            if not item.appearance.strip():
                continue
            char_id = _unique_id(item.id, seen_char_ids)
            characters[char_id] = Character(
                name=item.name or char_id,
                age=item.age.strip(),
                appearance=item.appearance,
                invariants=item.invariants,
                hand_invariants=item.hand_invariants.strip(),
                scale_anchor=item.scale_anchor.strip(),
                role_aliases=item.role_aliases,
                is_nonhuman_or_stylized=item.is_nonhuman_or_stylized,
                wardrobe=_dedup_wardrobe(item.wardrobe),
            )
        if len(characters) > 1:
            characters = _order_characters_primary_first(
                characters,
                bible_appearance=bible.appearance,
                analysis=analysis,
                solo_vocals=solo_vocals,
            )
            primary = next(iter(characters.values()))
            if not primary.wardrobe and bible.wardrobe:
                primary.wardrobe = _dedup_wardrobe(bible.wardrobe)
            if not primary.invariants and bible.invariants:
                primary.invariants = bible.invariants
            if not primary.scale_anchor and bible.scale_anchor:
                primary.scale_anchor = bible.scale_anchor.strip()
            manifest.characters = characters
            manifest.primary_character = next(iter(characters))
            manifest.character = primary
        elif len(characters) == 1:
            single = next(iter(characters.values()))
            if not single.wardrobe and bible.wardrobe:
                single.wardrobe = _dedup_wardrobe(bible.wardrobe)
            if not single.invariants and bible.invariants:
                single.invariants = bible.invariants
            if not single.scale_anchor and bible.scale_anchor:
                single.scale_anchor = bible.scale_anchor.strip()
            manifest.characters = {}
            manifest.primary_character = None
            manifest.character = single
        else:
            manifest.characters = {}
            manifest.primary_character = None
            manifest.character = Character(
                age=bible.age.strip(),
                appearance=bible.appearance,
                invariants=bible.invariants,
                scale_anchor=bible.scale_anchor.strip(),
                wardrobe=_dedup_wardrobe(bible.wardrobe),
            )
    seen_prop_ids: set[str] = set()
    props = [
        PropDesign(
            id=_unique_id(p.id, seen_prop_ids),
            name=p.name,
            description=p.description,
            scale_anchor=p.scale_anchor.strip(),
            condition_invariant=p.condition_invariant.strip(),
            is_plural=bool(p.is_plural),
            sections=p.sections,
            states=_unique_prop_states(p.states),
        )
        for p in bible.props[:max_props]
    ]
    blueprint_slots: list[SetupBlueprintSlot] = []
    for idx, slot in enumerate(bible.setup_blueprint):
        code = slot.setup.strip().upper() or chr(ord("A") + min(idx, 4))
        end_sec = max(slot.start_sec, slot.end_sec)
        secs = [sec.strip() for sec in slot.sections if sec.strip()]
        sec_primary = slot.section.strip() or (secs[0] if secs else "")
        blueprint_slots.append(
            SetupBlueprintSlot(
                setup=code,
                section=sec_primary,
                sections=secs,
                label=slot.label.strip(),
                start_sec=slot.start_sec,
                end_sec=end_sec,
                energy=slot.energy,
                description=slot.description.strip(),
                notes=slot.notes.strip(),
            )
        )
    manifest.visual_bible = prompts.sync_bible_exclusions(
        VisualBible(
            interpretation=_build_interpretation(bible.interpretation),
            concept=bible.concept,
            style=bible.style,
            is_realistic_style=bible.is_realistic_style,
            palette=bible.palette,
            lighting=bible.lighting,
            dominant_hues=[h.strip() for h in bible.dominant_hues if h.strip()],
            camera_physics=bible.camera_physics.strip(),
            deliberate_subversion=bible.deliberate_subversion.strip(),
            setup_blueprint=blueprint_slots,
            escalation_anchor_sec=bible.escalation_anchor_sec,
            negative_prompt=bible.negative_prompt,
            settings=[SetDesign(**s.model_dump()) for s in bible.settings if s.name.strip()],
            props=props,
            rules=bible.rules,
            exclusions=normalize_exclusions([*bible.exclusions, *exclusions]),
        )
    )


def has_multiple_section_singers(analysis: Analysis, lyrics_text: str = "") -> bool:
    """Detect deterministically from lyric section tags whether more than one singer performs.

    Only performer cues count: ``[Verse 1: Singer A]``, ``[Chorus (Singer B)]``, ``[Female Verse]``,
    ``[Singer 2]`` or a bare capitalized name such as ``[Aria]``. Structural descriptions
    (``[Chorus - big hook]``, ``[Guitar Solo]``, ``[Chorus x2]``) and lower-case moods
    (``[Verse 1 - angry]``) never count, so a solo song is not mistaken for a duet. Ensemble
    cues (``[Chorus: Both]``) always count. ``video.snap_sections`` overrides the result.
    """
    labels: list[str] = [line.section for line in analysis.lyric_lines if line.section]
    labels.extend(_section_order(lyrics_text))
    return labels_have_multiple_singers(labels)


def _section_order(lyrics_text: str) -> list[str]:
    """Section labels in song order, each repeat of the same label kept as it occurs."""
    order: list[str] = []
    for line in parse_lyrics(lyrics_text):
        if line.section and (not order or order[-1] != line.section):
            order.append(line.section)
    return order


_SHORT_HARD_CUT_SECONDS = 1.5
_SHORT_HARD_CUT_HEAD_FRACTION = 0.15
_SHORT_HARD_CUT_MIN_HEAD_SECONDS = 0.10


def _is_section_boundary_for_handles(curr_section: str | None, next_section: str | None) -> bool:
    """True when adjacent shots cross base song sections (ignoring ``': <singer>'`` suffixes)."""
    a = (curr_section or "").split(":", 1)[0].strip().lower()
    b = (next_section or "").split(":", 1)[0].strip().lower()
    return bool(a and b and a != b)


def _shot_handles(
    duration: float,
    handle_seconds: float,
    *,
    transition_in: str | None = None,
    transition_out: str | None = None,
    default_transition: str = "cut",
    keep_tail_handle: bool = False,
) -> tuple[float, float]:
    """Compute ``(head_handle, tail_handle)`` in seconds, trimming waste on short hard cuts.

    Non-cut transitions (``blend``, ``flash``, ``whip``, ``whip_right``, ``dip_black``) and
    section-transition boundaries always retain full ``handle_seconds`` on their active side so
    assembly crossfades never starve. Short hard-cut shots (< 1.5 s) scale the head handle down
    and drop the unused tail handle to avoid generating excessive throwaway frames.
    """
    base = max(0.0, float(handle_seconds))
    if base <= 0.0 or duration >= _SHORT_HARD_CUT_SECONDS:
        return base, base
    eff_in = transition_in or default_transition
    eff_out = transition_out or default_transition
    head = (
        base
        if eff_in != "cut"
        else min(
            base,
            max(
                _SHORT_HARD_CUT_MIN_HEAD_SECONDS,
                round(duration * _SHORT_HARD_CUT_HEAD_FRACTION, 3),
            ),
        )
    )
    tail = base if (keep_tail_handle or eff_out != "cut") else 0.0
    return head, tail


def _timed_shots(
    config: ProjectConfig,
    analysis: Analysis,
    *,
    snap_sections: bool = False,
    section_target_asl: Mapping[str, float] | None = None,
) -> list[Shot]:
    video, video_style, shots = config.video, config.planning.video_style, []
    segments = segment(
        analysis,
        video,
        snap_sections=snap_sections,
        pacing_plugin=config.plugins.pacing,
        genre_override=config.music.genre,
        section_target_asl=section_target_asl,
    )
    for index, seg in enumerate(segments):
        shot_id = f"s{index + 1:03d}"
        next_seg = segments[index + 1] if index + 1 < len(segments) else None
        next_trans = next_seg.transition if next_seg is not None else "cut"
        keep_tail = (
            video.section_transition != "none"
            and next_seg is not None
            and _is_section_boundary_for_handles(seg.section, next_seg.section)
        )
        head_h, tail_h = _shot_handles(
            seg.duration,
            video.handle_seconds,
            transition_in=seg.transition,
            transition_out=next_trans,
            default_transition=video.transition,
            keep_tail_handle=keep_tail,
        )
        slice_start = max(0.0, seg.start - head_h)
        slice_end = min(analysis.duration, seg.end + tail_h)
        if video_style is VideoStyle.VISUAL:
            shot_type = ShotType.BROLL
        elif video_style is VideoStyle.NARRATIVE:
            shot_type = ShotType.PERFORMANCE
        else:
            shot_type = seg.type
        num_frames = frames_for(
            slice_end - slice_start, video.fps, video.frame_multiple, video.frame_offset
        )
        still_attempts = config.attempt_budget(seg.start, kind=AssetKind.STILL)
        video_attempts = config.attempt_budget(seg.start, kind=AssetKind.VIDEO)
        shots.append(
            Shot(
                id=shot_id,
                index=index,
                start=seg.start,
                end=seg.end,
                type=shot_type,
                section=seg.section,
                lyrics=seg.lyrics,
                intensity=seg.intensity,
                audio_slice=AudioSlice(
                    path=f"assets/audio_slices/{shot_id}.wav",
                    start=round(slice_start, 3),
                    end=round(slice_end, 3),
                    head_handle=round(seg.start - slice_start, 3),
                ),
                num_frames=num_frames,
                still=AssetState(attempts_allowed=still_attempts),
                video=AssetState(attempts_allowed=video_attempts),
                transition_in=seg.transition,  # type: ignore[arg-type]
            )
        )
    return shots


_is_hook_section = is_hook_section


def _cutaway_run(shots: list[Shot], position: int) -> int:
    """Length of the cutaway run that making ``shots[position]`` a cutaway would create."""
    run = 1
    for step in (-1, 1):
        at = position + step
        while 0 <= at < len(shots) and shots[at].type is ShotType.BROLL:
            run += 1
            at += step
    return run


def _shot_overlaps_vocals(
    shot: Shot,
    analysis: Analysis | None,
    *,
    min_overlap: float = 0.25,
) -> bool:
    """True when ``shot`` overlaps an active vocal window or aligned lyric line."""
    if analysis is None or shot.end <= shot.start:
        return False
    for window in analysis.vocal_windows:
        if min(shot.end, window.end) - max(shot.start, window.start) >= min_overlap:
            return True
    for line in analysis.lyric_lines:
        if (
            line.start is not None
            and line.end is not None
            and line.end > line.start
            and line.timing_source in ("aligned", "manual")
            and min(shot.end, line.end) - max(shot.start, line.start) >= min_overlap
        ):
            return True
    return False


def _is_extended_instrumental_span(
    shots: Sequence[Shot],
    position: int,
    *,
    min_seconds: float = 15.0,
) -> bool:
    """True when ``shots[position]`` sits inside a contiguous non-vocal stretch."""
    if not (0 <= position < len(shots)):
        return False
    if shots[position].type is ShotType.LIPSYNC or (shots[position].lyrics or "").strip():
        return False
    lo = position
    while (
        lo > 0
        and shots[lo - 1].type is not ShotType.LIPSYNC
        and not (shots[lo - 1].lyrics or "").strip()
    ):
        lo -= 1
    hi = position
    while (
        hi + 1 < len(shots)
        and shots[hi + 1].type is not ShotType.LIPSYNC
        and not (shots[hi + 1].lyrics or "").strip()
    ):
        hi += 1
    return sum(s.duration for s in shots[lo : hi + 1]) >= min_seconds


def _resolve_lipsync_budget(
    config: ProjectConfig,
    analysis: Analysis,
    shots: Sequence[Shot],
    *,
    allow_action_performance: bool,
) -> tuple[float, float]:
    """Return ``(effective_max_share, verse_min_share)`` informed by genre and vocal density."""
    raw_cap = config.planning.max_lipsync_share
    max_share = 1.0 if raw_cap is None else float(raw_cap)
    if max_share <= 0.0:
        return max_share, 0.0

    genre_name = genre_mod.resolve_genre_name(analysis, config.music.genre)
    gprof = genre_mod.profile_for(genre_name)

    default_cap = PlanningConfig.model_fields["max_lipsync_share"].default
    is_stock_default = (
        default_cap is not None and abs(max_share - float(default_cap)) <= 1e-9
    ) or tuning_mod.is_legacy_default("planning.max_lipsync_share", max_share)
    if is_stock_default and gprof.lipsync_max_share_floor is not None:
        max_share = max(max_share, gprof.lipsync_max_share_floor)

    verse_min_share = gprof.lipsync_verse_min_share if allow_action_performance else 0.0
    if allow_action_performance and verse_min_share > 0.0:
        non_hook = [s for s in shots if not _is_hook_section(s.section)]
        if len(non_hook) >= 4:
            non_hook_sung = sum(1 for s in non_hook if s.type is ShotType.LIPSYNC)
            if non_hook_sung / len(non_hook) >= 0.75:
                verse_min_share = max(verse_min_share, 0.35)
    return max_share, verse_min_share


def _enforce_max_broll_share(shots: list[Shot], max_broll_share: float) -> None:
    """Convert excess character-free ``BROLL`` shots to ``PERFORMANCE`` for ``max_broll_share``."""
    total = sum(s.duration for s in shots)
    if total <= 0.0:
        return
    if max_broll_share <= 0.0:
        for shot in shots:
            if shot.type is ShotType.BROLL:
                shot.type = ShotType.PERFORMANCE
        return
    broll_cap = max_broll_share * total
    broll_shots = [s for s in shots if s.type is ShotType.BROLL]
    broll_dur = sum(s.duration for s in broll_shots)
    if broll_dur <= broll_cap + _SHARE_EPS:
        return
    # Promote highest-energy cutaways to performance first so quiet atmospheric beats stay b-roll.
    for shot in sorted(broll_shots, key=lambda s: (-s.intensity, s.duration, s.index)):
        if broll_dur <= broll_cap + _SHARE_EPS:
            break
        shot.type = ShotType.PERFORMANCE
        broll_dur -= shot.duration


def _has_multi_voice_evidence(analysis: Analysis | None, lyrics_text: str = "") -> bool:
    """True when acoustic diarization or explicit (non-inferred) lyric tags show 2+ voices."""
    if analysis is None:
        return False
    solo_voices = {t.voice for t in analysis.vocal_turns if t.voice != BOTH_VOICES}
    if len(solo_voices) >= 2:
        return True
    if analysis.vocal_turns and not solo_voices:
        return True
    return not analysis.lyric_tags_inferred and has_multiple_section_singers(analysis, lyrics_text)


def _polyphonic_vocal_spans(analysis: Analysis | None, lyrics_text: str = "") -> list[TimeSpan]:
    """Return disjoint overlapping-voice spans from ``polyphonic_windows`` and multi-voice turns."""
    if analysis is None:
        return []
    raw: list[TimeSpan] = [
        s
        for s in analysis.polyphonic_windows
        if math.isfinite(s.start) and math.isfinite(s.end) and s.end > s.start
    ]
    if _has_multi_voice_evidence(analysis, lyrics_text) and analysis.vocal_turns:
        raw.extend(
            _polyphonic_spans_from_turns(
                analysis.vocal_turns,
                min_duration=0.50,
                merge_gap=0.30,
            )
        )
    return _merge_time_spans(raw) if raw else []


def _shot_polyphony_metrics(
    shot: Shot,
    analysis: Analysis | None,
    poly_spans: Sequence[TimeSpan],
) -> tuple[float, float, float, bool]:
    """Return ``(poly_overlap_s, poly_shot_ratio, poly_sung_ratio, is_polyphonic)`` for ``shot``."""
    if shot.duration <= 0.0 or not poly_spans:
        return 0.0, 0.0, 0.0, False
    poly_overlap = _span_overlap_total(poly_spans, shot.start, shot.end)
    if poly_overlap <= 0.0:
        return 0.0, 0.0, 0.0, False
    poly_shot_ratio = poly_overlap / shot.duration
    if analysis is not None and analysis.vocal_windows:
        sung_overlap = _span_overlap_total(analysis.vocal_windows, shot.start, shot.end)
    elif analysis is not None and analysis.vocal_turns:
        turn_spans = [
            TimeSpan(start=t.start, end=t.end) for t in analysis.vocal_turns if t.end > t.start
        ]
        sung_overlap = _span_overlap_total(turn_spans, shot.start, shot.end)
    else:
        sung_overlap = shot.duration
    sung_overlap = max(sung_overlap, poly_overlap)
    poly_sung_ratio = poly_overlap / sung_overlap if sung_overlap > 1e-6 else 0.0
    min_abs = min(0.50, 0.35 * shot.duration)
    is_poly = poly_overlap >= min_abs and (poly_shot_ratio >= 0.30 or poly_sung_ratio >= 0.45)
    return poly_overlap, poly_shot_ratio, poly_sung_ratio, is_poly


def _demote_shot_for_polyphony(shot: Shot) -> None:
    """Demote a solo ``LIPSYNC`` shot to mouth-locked ``PERFORMANCE`` without fallback pollution."""
    shot.type = ShotType.PERFORMANCE
    shot.singers = []
    shot.lock_mouth = True
    shot.requires_audio_input = False
    if shot.video_role is VideoRole.VOCAL_LIPSYNC_CLOSEUP:
        shot.video_role = None
    if shot.spec is not None and shot.spec.mouth_state is not MouthStateMode.CLOSED:
        update_shot_spec(shot, mouth_state=MouthStateMode.CLOSED)


_HIGH_LIPSYNC_SHARE_BYPASS = 0.90


def _is_high_lipsync_intent(max_lipsync_share: float | None) -> bool:
    """True when the user selected 'Every sung line' (``None``) or >= 90% lip-sync coverage."""
    return max_lipsync_share is None or max_lipsync_share >= _HIGH_LIPSYNC_SHARE_BYPASS - _SHARE_EPS


def _is_explicit_ensemble_section(
    section: str | None,
    characters: dict[str, Character],
    *,
    solo_vocals: bool = False,
) -> bool:
    """True when ``section`` explicitly tags 2+ vocalists or an ensemble/unison chorus."""
    if solo_vocals or not section or len(characters) < 2:
        return False
    if section_singers(section) is None:
        return True
    # Count only cast-matched singers so a capitalised performance note ("Verse: Maya, Live")
    # is never mistaken for a second vocalist.
    return len(_section_named_singers(section, characters)) >= 2


def _effective_polyphonic_spans(
    analysis: Analysis | None,
    *,
    lyrics_text: str = "",
    max_lipsync_share: float | None = 0.35,
) -> list[TimeSpan]:
    """Return polyphonic spans enforced for ``max_lipsync_share``.

    Under normal budgets (< 0.90), enforces both acoustic ``polyphonic_windows`` and multi-voice
    diarization turn overlaps. Under 'Every sung line' (``None``) or high lip-sync share
    (``>= 0.90``), background ``polyphonic_windows`` do not demote lyric-bearing shots; only
    true multi-voice speaker-turn overlaps remain active so an unattributed duet clash does not
    animate the wrong speaker on a single face.
    """
    if analysis is None:
        return []
    if not _is_high_lipsync_intent(max_lipsync_share):
        return _polyphonic_vocal_spans(analysis, lyrics_text)
    if _has_multi_voice_evidence(analysis, lyrics_text) and analysis.vocal_turns:
        turn_spans = _polyphonic_spans_from_turns(
            analysis.vocal_turns,
            min_duration=0.50,
            merge_gap=0.30,
        )
        return _merge_time_spans(turn_spans) if turn_spans else []
    return []


def _is_pure_choir_forced_solo(
    analysis: Analysis | None,
    lyrics_text: str,
    *,
    solo_vocals: bool,
) -> bool:
    """True for a 100% ``BOTH_VOICES`` multi-voice track with no solo voices forced solo."""
    if not solo_vocals or analysis is None or not analysis.vocal_turns:
        return False
    solo_voices = {t.voice for t in analysis.vocal_turns if t.voice != BOTH_VOICES}
    return not solo_voices and not has_multiple_section_singers(analysis, lyrics_text)


def _stacked_polyphonic_sections(
    shots: Sequence[Shot],
    analysis: Analysis | None,
    poly_spans: Sequence[TimeSpan],
    characters: dict[str, Character],
    *,
    solo_vocals: bool = False,
) -> set[str]:
    """Return single-speaker-tagged sections whose >50% polyphony indicates stacked vocals.

    Requires at least 2 ``LIPSYNC`` shots in the section so a single-shot colliding duet bridge
    is not mistaken for a double-tracked solo verse.
    """
    if not poly_spans:
        return set()
    by_section: dict[str, list[Shot]] = {}
    for shot in shots:
        if shot.type is not ShotType.LIPSYNC or not shot.section:
            continue
        if not _section_is_explicit_tag(shot.section):
            continue
        if _is_explicit_ensemble_section(shot.section, characters, solo_vocals=solo_vocals):
            continue
        sec_cues = section_singers(shot.section)
        named = _section_named_singers(shot.section, characters) if characters else []
        if not ((sec_cues is not None and len(sec_cues) == 1) or len(named) == 1):
            continue
        by_section.setdefault(shot.section, []).append(shot)

    exempt: set[str] = set()
    for sec, sec_shots in by_section.items():
        if len(sec_shots) < 2:
            continue
        total_dur = sum(s.duration for s in sec_shots)
        if total_dur <= 0.0:
            continue
        poly_dur = sum(
            s.duration for s in sec_shots if _shot_polyphony_metrics(s, analysis, poly_spans)[3]
        )
        if poly_dur > 0.50 * total_dur:
            exempt.add(sec)
    return exempt


def _should_enforce_polyphonic_demotion(
    shots: Sequence[Shot],
    analysis: Analysis | None,
    poly_spans: Sequence[TimeSpan],
    *,
    lyrics_text: str = "",
    characters: dict[str, Character] | None = None,
    solo_vocals: bool = False,
) -> bool:
    """Return False when >50% of solo ``LIPSYNC`` duration is polyphonic (stacked vocals).

    Applies to both single-singer tracks and multi-vocalist tracks (measured across non-ensemble
    solo ``LIPSYNC`` shots, while still enforcing demotion on pure ``BOTH_VOICES`` choirs forced
    to a single cast member).
    """
    if not poly_spans:
        return False
    if _is_pure_choir_forced_solo(analysis, lyrics_text, solo_vocals=solo_vocals):
        return True
    chars = characters or {}
    multi_voice = _has_multi_voice_evidence(analysis, lyrics_text)
    solo_lipsync_shots = [
        s
        for s in shots
        if s.type is ShotType.LIPSYNC
        and not (
            multi_voice and _is_explicit_ensemble_section(s.section, chars, solo_vocals=solo_vocals)
        )
    ]
    total_dur = sum(s.duration for s in solo_lipsync_shots)
    if total_dur <= 0.0:
        return False
    if multi_voice and len(solo_lipsync_shots) < 2:
        return True
    poly_dur = sum(
        s.duration
        for s in solo_lipsync_shots
        if _shot_polyphony_metrics(s, analysis, poly_spans)[3]
    )
    if poly_dur > 0.50 * total_dur:
        log.info(
            "Skipping polyphonic lip-sync demotion on %s track "
            "(solo polyphonic share %.0f%% > 50%% indicates stacked/double-tracked vocals)",
            "multi-singer" if multi_voice else "single-singer",
            100.0 * poly_dur / total_dur,
        )
        return False
    return True


def _demote_polyphonic_solo_lipsync(
    shots: list[Shot],
    analysis: Analysis | None,
    characters: dict[str, Character],
    voice_map: dict[str, str] | None = None,
    *,
    lyrics_text: str = "",
    solo_vocals: bool = False,
    max_lipsync_share: float | None = 0.35,
    exempt_sections: Collection[str] | None = None,
) -> tuple[int, bool]:
    """Demote solo ``LIPSYNC`` shots on polyphonic windows before ``_thin_lipsync``.

    Returns ``(demoted_count, guard_active)`` where ``guard_active`` tells ``_direct_shots``
    whether its post-direction backstop should enforce polyphony demotion (False when
    stacked-vocal protection or high lip-sync intent suppressed demotion for the track).
    """
    poly_spans = _effective_polyphonic_spans(
        analysis, lyrics_text=lyrics_text, max_lipsync_share=max_lipsync_share
    )
    if not poly_spans:
        return 0, False
    lipsync_shots = [s for s in shots if s.type is ShotType.LIPSYNC]
    if len(lipsync_shots) <= 1:
        return 0, False
    if not _should_enforce_polyphonic_demotion(
        shots,
        analysis,
        poly_spans,
        lyrics_text=lyrics_text,
        characters=characters,
        solo_vocals=solo_vocals,
    ):
        return 0, False

    stacked_secs = (
        set(exempt_sections)
        if exempt_sections is not None
        else _stacked_polyphonic_sections(
            shots, analysis, poly_spans, characters, solo_vocals=solo_vocals
        )
    )
    if stacked_secs:
        log.info(
            "Skipping polyphonic lip-sync demotion on %d stacked-vocal solo section(s): %s",
            len(stacked_secs),
            ", ".join(sorted(stacked_secs)),
        )
    candidates: list[tuple[Shot, float, float]] = []
    for shot in lipsync_shots:
        poly_overlap, poly_shot_ratio, _poly_sung_ratio, is_poly = _shot_polyphony_metrics(
            shot, analysis, poly_spans
        )
        if not is_poly:
            continue
        if shot.user_locked_type:
            log.info(
                "%s: keeping user-locked LIPSYNC shot despite %.2fs polyphonic overlap",
                shot.id,
                poly_overlap,
            )
            continue
        if shot.section and shot.section in stacked_secs:
            continue
        if _is_explicit_ensemble_section(shot.section, characters, solo_vocals=solo_vocals):
            continue
        resolved_singers = _resolve_shot_singers(
            shot,
            analysis,
            characters,
            voice_map,
            solo_vocals=solo_vocals,
        )
        if len(resolved_singers) >= 2:
            continue
        candidates.append((shot, poly_shot_ratio, poly_overlap))

    if not candidates:
        return 0, True

    # Never reduce a vocal track to 0 LIPSYNC shots; keep the least-polyphonic shot if all qualify.
    if len(candidates) >= len(lipsync_shots):
        candidates.sort(key=lambda item: (item[1], item[2], item[0].index))
        kept_shot = candidates.pop(0)[0]
        log.info(
            "%s: preserving least-polyphonic LIPSYNC shot so the track retains lip-sync coverage",
            kept_shot.id,
        )

    for shot, poly_shot_ratio, poly_overlap in candidates:
        log.info(
            "%s: demoting solo LIPSYNC shot to mouth-locked PERFORMANCE due to vocal polyphony "
            "(overlap=%.2fs, %.0f%% of shot)",
            shot.id,
            poly_overlap,
            100.0 * poly_shot_ratio,
        )
        _demote_shot_for_polyphony(shot)

    return len(candidates), True


_NON_FRONTAL_FACE_VISIBILITIES = frozenset(
    {
        FaceVisibilityMode.THREE_QUARTER,
        FaceVisibilityMode.PROFILE,
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
        FaceVisibilityMode.OBSCURED,
        FaceVisibilityMode.HANDS_DETAIL,
        FaceVisibilityMode.NONE,
    }
)
_NON_FRONTAL_ANGLE_TOKENS = frozenset(
    {
        "rear",
        "behind",
        "back",
        "profile",
        "side",
        "silhouette",
        "overhead",
        "top",
        "three",
        "quarter",
        "oblique",
        "over",
        "shoulder",
        "ots",
    }
)


def _is_drop_section(section: str | None) -> bool:
    """True for chorus/hook sections or explicit drop sections (excluding pre/post-drop)."""
    if not section:
        return False
    if _is_hook_section(section):
        return True
    tokens = "".join(ch if ch.isalnum() else " " for ch in section.casefold()).split()
    for idx, tok in enumerate(tokens):
        if tok == "drop" and (idx == 0 or tokens[idx - 1] not in ("pre", "post")):
            return True
    return False


def _is_chorus_drop_position(shots: Sequence[Shot], pos: int) -> bool:
    """True when ``shots[pos]`` is the opening vocal landing of a chorus/hook/drop section."""
    shot = shots[pos]
    if not _is_drop_section(shot.section):
        return False
    sec_key = (shot.section or "").strip().casefold()
    back = pos - 1
    while back >= 0 and (shots[back].section or "").strip().casefold() == sec_key:
        if shots[back].type is ShotType.LIPSYNC:
            return False
        back -= 1
    return True


def _is_non_frontal_shot(shot: Shot) -> bool:
    """True when ``shot`` is staged away from a frontal camera-facing portrait."""
    if shot.ots_shoulder:
        return True
    if shot.spec is not None:
        if shot.spec.camera_angle in (
            CameraAnglePreset.OVER_THE_SHOULDER,
            CameraAnglePreset.OVERHEAD,
        ):
            return True
        if shot.spec.face_visibility is not None:
            return shot.spec.face_visibility in _NON_FRONTAL_FACE_VISIBILITIES
    angle = (shot.camera_angle or "").strip().casefold()
    if angle:
        tokens = "".join(ch if ch.isalnum() else " " for ch in angle).split()
        if any(tok in _NON_FRONTAL_ANGLE_TOKENS for tok in tokens):
            return True
    return False


def _is_frontal_tight_vocal_shot(shot: Shot) -> bool:
    """True when ``shot`` is framed as a frontal ``close_up`` or ``medium_close`` vocal shot."""
    framing = (
        shot.spec.framing
        if shot.spec is not None and shot.spec.framing is not None
        else shot.framing
    )
    if framing not in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
        return False
    return not _is_non_frontal_shot(shot)


def _is_guarded_frontal_locked_performance(shot: Shot) -> bool:
    """True for an automatic mouth-locked frontal ``PERFORMANCE`` shot kept out of tight framing."""
    return (
        shot.type is ShotType.PERFORMANCE
        and shot.lock_mouth
        and not shot.user_locked_type
        and not shot.coverage_group
        and not _is_non_frontal_shot(shot)
    )


def _confine_auto_performance_framing(shot: Shot) -> None:
    """Convert a vocal shot to an automatic mouth-locked ``PERFORMANCE`` wide/non-frontal insert."""
    non_frontal = _is_non_frontal_shot(shot)
    shot.type = ShotType.PERFORMANCE
    shot.lock_mouth = True
    target_framing = Framing.WIDE if shot.duration >= 1.5 else Framing.MEDIUM
    spec_updates: dict[str, Any] = {"mouth_state": MouthStateMode.CLOSED}
    if not non_frontal:
        spec_updates["framing"] = target_framing
        spec_updates["face_visibility"] = FaceVisibilityMode.THREE_QUARTER
    update_shot_spec(shot, **spec_updates)


def _thin_lipsync(
    shots: list[Shot],
    max_share: float,
    singer_of: Callable[[Shot], str | None] | None = None,
    *,
    allow_action_performance: bool = False,
    verse_min_share: float = 0.0,
    max_broll_share: float | None = None,
    protect_opening_before: float | None = None,
) -> None:
    """Turn excess sung shots into cutaways or narrative action until singing fits ``max_share``.

    By default, thinned non-hook shots become character-free ``BROLL`` cutaways (capped at
    ``_MAX_CUTAWAY_RUN`` consecutive cutaways). When ``allow_action_performance=True`` (used on
    full-length ``lipsync`` plans) and ``max_share < 0.90`` while over budget (``excess > 0``),
    higher-energy thinned vocal shots and long 4+ shot vocal runs also yield wide/non-frontal
    ``PERFORMANCE`` action inserts (``lock_mouth=True``) while never locking mouths on chorus
    drops or frontal ``close_up`` / ``medium_close`` vocal shots. When ``verse_min_share > 0``
    and ``max_share > 0``, each contiguous non-hook vocal section keeps a proportional lip-sync
    floor before surplus shots are thinned, and empty-lyric vocal-tail shots are always thinned
    ahead of lyric-bearing shots.
    """
    total = sum(s.duration for s in shots)
    indexed_sung = [(i, s) for i, s in enumerate(shots) if s.type is ShotType.LIPSYNC]
    excess = sum(s.duration for _, s in indexed_sung) - max_share * total
    if not indexed_sung:
        return

    last_sung = indexed_sung[-1][1]
    protected_opening: Shot | None = None
    if protect_opening_before is not None and protect_opening_before > 0.0 and max_share > 0.0:
        opening_sung = [s for _, s in indexed_sung if s.start < protect_opening_before - 1e-6]
        if opening_sung:
            lyric_opening = [s for s in opening_sung if (s.lyrics or "").strip()]
            pool = lyric_opening or opening_sung
            protected_opening = min(
                pool,
                key=lambda s: (
                    0 if s.start < OPENING_FACE_DEADLINE_SECONDS else 1,
                    s.start,
                    s.index,
                ),
            )
    # In a duet every singer keeps at least half of their sung shots on camera, so one singer's
    # verse is never turned into cutaways wholesale. A solo song has no such floor, and untagged
    # or shared sections (singer is None) are never treated as a singer.
    singers = {i: singer_of(s) if singer_of else None for i, s in indexed_sung}
    on_camera = Counter(s for s in singers.values() if s is not None)
    floor = (
        {singer: -(-count // 2) for singer, count in on_camera.items()}
        if len(on_camera) > 1
        else {}
    )
    has_any_lyrics = any((s.lyrics or "").strip() for _, s in indexed_sung)

    # Group contiguous non-hook sung shots by section instance so dense vocal verses keep a fair
    # share of lip-sync rather than being wiped out completely while hooks consume the whole cap.
    block_by_pos: dict[int, int] = {}
    block_on_camera: Counter[int] = Counter()
    block_floor: dict[int, int] = {}
    if verse_min_share > 0.0 and max_share > 0.0:
        cur_block = -1
        prev_key: str | None = None
        for pos, shot in enumerate(shots):
            sec_key = (shot.section or "").strip().casefold()
            if not sec_key or _is_hook_section(shot.section):
                prev_key = None
                continue
            if sec_key != prev_key:
                cur_block += 1
                prev_key = sec_key
            if shot.type is not ShotType.LIPSYNC:
                continue
            if not has_any_lyrics or (shot.lyrics or "").strip():
                block_by_pos[pos] = cur_block
                block_on_camera[cur_block] += 1
        for bid, count in block_on_camera.items():
            block_floor[bid] = min(count, max(1, math.ceil(count * verse_min_share)))

    broll_dur = sum(s.duration for s in shots if s.type is ShotType.BROLL)
    broll_forbidden = max_broll_share is not None and max_broll_share <= 0.0
    broll_cap = (max_broll_share * total) if max_broll_share is not None else (0.25 * total)
    allow_perf_fallback = allow_action_performance or max_broll_share is not None
    allow_auto_run_break = (
        allow_action_performance and max_share < _HIGH_LIPSYNC_SHARE_BYPASS - _SHARE_EPS
    )
    converted_broll = 0
    converted_perf = 0

    def _break_long_runs(*, hooks_only: bool) -> None:
        nonlocal excess, converted_perf
        if excess <= _SHARE_EPS:
            return
        idx = 0
        while idx < len(shots) and excess > _SHARE_EPS:
            if shots[idx].type is not ShotType.LIPSYNC or (
                hooks_only and not _is_hook_section(shots[idx].section)
            ):
                idx += 1
                continue
            run_end = idx + 1
            while (
                run_end < len(shots)
                and shots[run_end].type is ShotType.LIPSYNC
                and (not hooks_only or _is_hook_section(shots[run_end].section))
            ):
                run_end += 1
            run_len = run_end - idx
            if run_len >= 4 and excess > _SHARE_EPS:
                pick = idx + 2
                converted_at: int | None = None
                while pick < run_end - 1:
                    cand = shots[pick]
                    singer = singers.get(pick)
                    bid = block_by_pos.get(pick)
                    violates_singer = (
                        singer is not None
                        and singer in floor
                        and on_camera[singer] - 1 < floor[singer]
                    )
                    violates_block = (
                        bid is not None
                        and bid in block_floor
                        and block_on_camera[bid] - 1 < block_floor[bid]
                    )
                    if (
                        cand is not last_sung
                        and cand is not protected_opening
                        and not cand.user_locked_type
                        and not violates_singer
                        and not violates_block
                        and not _is_chorus_drop_position(shots, pick)
                        and not _is_frontal_tight_vocal_shot(cand)
                    ):
                        _confine_auto_performance_framing(cand)
                        if singer is not None and singer in floor:
                            on_camera[singer] -= 1
                        if bid is not None:
                            block_on_camera[bid] -= 1
                        excess -= cand.duration
                        converted_perf += 1
                        converted_at = pick
                        break
                    pick += 1
                if converted_at is not None:
                    idx = converted_at + 1
                    continue
            idx = run_end

    # Step 1: Break long 4+ shot hook/chorus runs first so those interior action beats count
    # toward the lip-sync budget instead of double-thinning verses below max_share.
    if allow_auto_run_break and excess > _SHARE_EPS:
        _break_long_runs(hooks_only=True)

    # Step 2: Thin excess sung shots. Thin empty-lyric vocal-tail shots ahead of lyric-bearing
    # shots, and respect per-section verse floors before relaxing them under tight caps.
    if excess > _SHARE_EPS:

        def _is_empty_hook_tail(pos: int, shot: Shot) -> bool:
            if not allow_action_performance or not has_any_lyrics:
                return False
            if (shot.lyrics or "").strip():
                return False
            return (
                pos > 0
                and _is_hook_section(shots[pos - 1].section)
                and bool((shots[pos - 1].lyrics or "").strip())
            )

        candidates = [
            (i, s)
            for i, s in indexed_sung
            if s.type is ShotType.LIPSYNC
            and s is not last_sung
            and s is not protected_opening
            and not s.user_locked_type
            and not _is_chorus_drop_position(shots, i)
            and (not _is_hook_section(s.section) or _is_empty_hook_tail(i, s))
        ]

        def _candidate_sort_key(item: tuple[int, Shot]) -> tuple[int, int, float, float]:
            shot = item[1]
            has_text = not has_any_lyrics or bool((shot.lyrics or "").strip())
            if not has_text:
                return (0, 0, shot.intensity, 0.0)
            syl_rate = tuning_mod.shot_syllable_rate(shot.lyrics, shot.duration)
            dense_tier = 1 if syl_rate >= 3.0 else 0
            return (1, dense_tier, shot.intensity, syl_rate)

        ordered_candidates = sorted(candidates, key=_candidate_sort_key)
        floor_passes: tuple[dict[int, int] | None, ...] = (
            (block_floor, {bid: 1 for bid in block_floor}, None) if block_floor else (None,)
        )
        for active_block_floor in floor_passes:
            if excess <= _SHARE_EPS:
                break
            for position, shot in ordered_candidates:
                if excess <= _SHARE_EPS:
                    break
                if shot.type is not ShotType.LIPSYNC:
                    continue
                can_broll = (not broll_forbidden) and (
                    _cutaway_run(shots, position) <= _MAX_CUTAWAY_RUN
                )
                if not can_broll and not allow_perf_fallback:
                    continue
                singer = singers[position]
                if singer is not None and singer in floor and on_camera[singer] - 1 < floor[singer]:
                    continue
                block_id = block_by_pos.get(position)
                if (
                    active_block_floor is not None
                    and block_id is not None
                    and block_id in active_block_floor
                    and block_on_camera[block_id] - 1 < active_block_floor[block_id]
                ):
                    continue
                if singer is not None and singer in floor:
                    on_camera[singer] -= 1
                if block_id is not None:
                    block_on_camera[block_id] -= 1
                broll_over_cap = (broll_dur + shot.duration) > (broll_cap + _SHARE_EPS)
                is_frontal_tight = _is_frontal_tight_vocal_shot(shot)
                explicit_broll_over_cap = max_broll_share is not None and broll_over_cap
                use_performance = allow_perf_fallback and (
                    not can_broll
                    or explicit_broll_over_cap
                    or (
                        not is_frontal_tight
                        and (
                            broll_over_cap
                            or (
                                allow_action_performance
                                and shot.intensity >= 0.55
                                and converted_broll > converted_perf
                            )
                        )
                    )
                )
                if use_performance:
                    _confine_auto_performance_framing(shot)
                    converted_perf += 1
                else:
                    shot.type = ShotType.BROLL
                    broll_dur += shot.duration
                    converted_broll += 1
                excess -= shot.duration

    # Step 3: Break any remaining monotonous 4+ shot consecutive lip-sync runs across sections
    # only when still over the lip-sync budget and below the high-vocal-share bypass.
    if allow_auto_run_break and excess > _SHARE_EPS:
        _break_long_runs(hooks_only=False)

    if excess > _SHARE_EPS:
        floor_note = ", the half of each singer's shots that stays on camera," if floor else ""
        log.info(
            "Singing share stayed at %.0f%% (cap %.0f%%): remaining sung shots are protected "
            "chorus/hook/final shots%s or hit the %d-cutaway run limit.",
            singing_share(shots) * 100,
            max_share * 100,
            floor_note,
            _MAX_CUTAWAY_RUN,
        )


def pace_label(
    intensity: float,
    *,
    tempo_bpm: float | None = None,
    genre: str | None = None,
) -> str:
    """How fast a shot should feel, combining musical intensity with optional tempo and genre."""
    genre_key = (genre or "").strip().lower()
    valid_bpm = (
        float(tempo_bpm)
        if (
            tempo_bpm is not None
            and not isinstance(tempo_bpm, bool)
            and math.isfinite(tempo_bpm)
            and tempo_bpm > 0.0
        )
        else None
    )
    if intensity >= 0.66:
        if genre_key == "ballad" or (valid_bpm is not None and valid_bpm < 82.0):
            return "sweeping"
        if genre_key in ("edm", "dance_pop", "rock") and (valid_bpm is None or valid_bpm >= 126.0):
            return "kinetic"
        return "high"
    return "calm" if intensity < 0.4 else "moderate"


def singing_share(shots: list[Shot]) -> float:
    """Share of the song, by time, that is the singer singing to camera."""
    total = sum(s.duration for s in shots)
    sung = sum(s.duration for s in shots if s.type is ShotType.LIPSYNC)
    return sung / total if total else 0.0


def _report_mix(
    shots: list[Shot],
    *,
    has_bible: bool = True,
    visual_bible: VisualBible | None = None,
    duration: float | None = None,
) -> None:
    """Log how the plan splits screen time, and warn when it is all one look."""
    share = singing_share(shots)
    looks = {s.setting.strip().lower() for s in shots if s.setting.strip()}
    log.info(
        "Plan: %d shots, %.0f%% of the song is the singer singing to camera, %d distinct set(s).",
        len(shots),
        share * 100,
        len(looks),
    )
    _report_pace(shots, visual_bible=visual_bible)
    if has_bible and len(shots) >= 3 and len(looks) < 3:
        log.warning(
            "Only %d distinct set(s) in the plan. Three or more looks keep a video from "
            "feeling like one setup; add sets to the visual bible.",
            len(looks),
        )
    if duration is not None and duration >= 90.0 and visual_bible is not None:
        anchor = visual_bible.escalation_anchor_sec
        if anchor is None or anchor > 90.0:
            log.warning(
                "Track duration is %.1fs (>=90s) without a valid <=90s escalation_anchor_sec (%r).",
                duration,
                anchor,
            )
    if duration is not None and duration > 45.0:
        early_setups = {s.visual_setup for s in shots if s.end <= 45.0 and s.visual_setup}
        if len(early_setups) > 2:
            log.warning(
                "Early 45s window used %d visual setups (%s); exceeding 2 risks visual burnout.",
                len(early_setups),
                ", ".join(sorted(early_setups)),
            )


def _report_pace(shots: list[Shot], *, visual_bible: VisualBible | None = None) -> None:
    """Warn when shot scale does not follow the song's intensity.

    Pace is built from cut speed, movement in frame, shot scale and camera movement together. Scale
    is the one a plan can be checked on: it should tighten as the song builds and loosen as it
    falls away. A plan that does the opposite works against the music.
    """
    if len(shots) < 8:
        return
    if len({s.framing for s in shots}) < 2:
        log.warning(
            "Every shot has the same framing (%s): the pace will feel flat.",
            shots[0].framing.value,
        )
        return
    repeats = [
        b.id for a, b in zip(shots[:-1], shots[1:]) if a.framing is b.framing and a.end == b.start
    ]
    if len(repeats) > len(shots) // 4:
        log.warning(
            "%d cut(s) join two shots of the same framing (%s...): they can read as jump cuts. "
            "Alternate the shot scale across each cut.",
            len(repeats),
            ", ".join(repeats[:5]),
        )
    busy_short = [s.id for s in shots if s.duration < 1.5 and s.framing is Framing.WIDE]
    if busy_short:
        log.warning(
            "%d shot(s) under 1.5s use wide framing (%s...): too short to read a wide frame. "
            "Use one simple, tight subject on very short shots.",
            len(busy_short),
            ", ".join(busy_short[:5]),
        )
    if visual_bible is not None and visual_bible.interpretation is not None:
        runs: list[tuple[str, list[Shot]]] = []
        for s in shots:
            if not s.section:
                continue
            if runs and runs[-1][0].casefold() == s.section.casefold():
                runs[-1][1].append(s)
            else:
                runs.append((s.section, [s]))
        for sec_name, run in runs:
            if len(run) < 2:
                continue
            beat = visual_bible.find_section_beat(sec_name)
            if beat is None:
                continue
            if beat.target_asl_sec is not None:
                mean_dur = sum(s.duration for s in run) / len(run)
                if mean_dur > beat.target_asl_sec * 1.5:
                    log.info(
                        "Section %r mean shot duration %.2fs exceeds target_asl_sec %.2fs.",
                        sec_name,
                        mean_dur,
                        beat.target_asl_sec,
                    )
            if len(beat.shot_scale_progression) >= 2:
                ranks = [_SCALE[s.framing] for s in run]
                if len(set(ranks)) < 2:
                    log.warning(
                        "Section %r flattened to a single framing despite shot_scale_progression.",
                        sec_name,
                    )
    if len({s.intensity for s in shots}) < 2:
        return
    fit = statistics.correlation(
        [s.intensity for s in shots], [float(_SCALE[s.framing]) for s in shots]
    )
    if fit < -0.25:
        log.warning(
            "Shot scale runs against the song's intensity (r=%.2f): close-ups land on the quiet "
            "parts and wide shots on the loud ones. Check the framing against the section arc.",
            fit,
        )


# ------------------------------------------------------------------- direction


_FLASHBACK_CUE_RE = re.compile(
    r"\b(?:"
    r"flash[\s-]?backs?|"
    r"memory\s+(?:sequence|beat|montage|flash|glimpse|return|recollection|scene|timeline)|"
    r"(?:past|earlier|former|previous|bygone)\s+"
    r"(?:timeline|self|life|days|years|era|memory|memories)|"
    r"(?:years|months|weeks|days|seasons)\s+(?:ago|earlier|before)|"
    r"reminisces?|reminiscing|recollection|nostalgic\s+(?:memory|flash|glimpse|return)|"
    r"(?:cut\s+)?back\s+in\s+time|"
    r"remembering\s+(?:when|the\s+(?:day|night|summer|winter|time|moment))|"
    r"(?:in|from)\s+(?:a\s+|her\s+|his\s+|their\s+)?(?:distant\s+|faded\s+|old\s+|earlier\s+)?"
    r"memory"
    r")\b",
    re.IGNORECASE,
)
_SECTION_FLASHBACK_RE = re.compile(r"\b(?:flash[\s-]?backs?|memory)\b", re.IGNORECASE)
_PROMPT_FLASHBACK_RE = re.compile(r"\bflash[\s-]?backs?\b", re.IGNORECASE)

_WARDROBE_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "with",
        "over",
        "under",
        "into",
        "from",
        "that",
        "this",
        "their",
        "her",
        "his",
        "its",
        "for",
        "worn",
        "wearing",
        "wears",
        "pair",
        "paired",
        "styled",
        "style",
        "look",
        "outfit",
        "garment",
        "clothing",
        "clothes",
        "drape",
        "draped",
        "cut",
        "fit",
        "fitted",
        "tailored",
        "loose",
        "slightly",
        "softly",
        "lightly",
    }
)
_GENERIC_WARDROBE_WORDS = frozenset(
    {
        "black",
        "white",
        "dark",
        "light",
        "gray",
        "grey",
        "brown",
        "blue",
        "red",
        "green",
        "navy",
        "beige",
        "tan",
        "cream",
        "gold",
        "silver",
        "coat",
        "overcoat",
        "jacket",
        "shirt",
        "blouse",
        "dress",
        "pants",
        "trousers",
        "jeans",
        "skirt",
        "boots",
        "shoes",
        "sneakers",
        "heels",
        "hat",
        "cap",
        "suit",
        "blazer",
        "sweater",
        "hoodie",
        "top",
        "vest",
        "scarf",
        "gloves",
        "belt",
        "long",
        "short",
        "heavy",
        "thin",
        "soft",
        "plain",
        "simple",
        "clean",
        "classic",
        "wool",
        "cotton",
        "denim",
        "leather",
        "linen",
        "silk",
        "fabric",
        "cloth",
    }
)


_NONLINEAR_TIMELINE_RE = re.compile(
    r"\b(?:"
    r"flash[\s-]?backs?|"
    r"memory|memories|reminisc(?:e|es|ing|ence)|recollection|nostalg(?:ia|ic)|"
    r"(?:past|earlier|former|previous|bygone|alternate|parallel|two|dual|split)\s+"
    r"(?:timelines?|lives|eras?|selves|days|years|worlds?|moments?)|"
    r"(?:years|months|weeks|summers?|winters?)\s+(?:ago|earlier|before)|"
    r"childhood|teenage\s+years|younger\s+(?:self|version|days)|"
    r"back\s+in\s+time|time[\s-]?jump"
    r")\b",
    re.IGNORECASE,
)


_INDOOR_WORDS = frozenset({"indoor", "indoors", "interior", "interiors"})
_OUTDOOR_WORDS = frozenset({"outdoor", "outdoors", "exterior", "exteriors"})
_GENERIC_WARDROBE_IDS = frozenset(
    {"a", "an", "the", "in", "on", "off", "at", "to", "for", "of", "no", "base", "main", "default"}
)  # fmt: skip
_SET_ALIAS_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "near", "into", "onto", "over", "under",
        "set", "scene", "scenes", "shot", "shots", "room", "space", "area", "place", "spot",
        "side", "back", "front", "open", "dark", "bright", "light", "small", "large", "wide",
        "close", "main", "empty", "old", "new", "first", "second", "final", "later", "after",
        "before", "during", "only", "stay", "wear", "keep", "never", "always", "time", "day",
        "night", "verse", "chorus", "bridge", "intro", "outro", "part",
    }
)  # fmt: skip
_IRREVERSIBLE_WORDS = frozenset(
    {"permanent", "permanently", "irreversible", "irreversibly", "monotonic"}
)  # fmt: skip
_IRREVERSIBLE_PHRASES = (
    ("one", "way"),
    ("no", "going", "back"),
    ("for", "the", "rest", "of"),
    ("for", "the", "remainder", "of"),
)
_NEVER_BACK_WORDS = frozenset(
    {"return", "returns", "returning", "revert", "reverts", "reverting", "back", "again"}
)  # fmt: skip
_NEGATED_WEAR_WORDS = frozenset(
    {
        "never", "not", "no", "without", "avoid", "avoiding", "don", "dont",
        "cannot", "cant", "remove", "removing", "shed", "shedding",
    }
)  # fmt: skip
_NEGATION_BRIDGE_WORDS = frozenset(
    {
        "the", "a", "an", "his", "her", "their", "wear", "wearing",
        "keep", "keeping", "use", "using", "in", "t",
    }
)  # fmt: skip
_START_ORDER_WORDS = frozenset(
    {"start", "starts", "starting", "begin", "begins", "beginning", "initially", "first"}
)  # fmt: skip
_SEQ_ORDER_WORDS = frozenset(
    {"then", "later", "afterward", "afterwards", "subsequently", "eventually", "finally"}
)  # fmt: skip
_SEQ_CHANGE_VERBS = frozenset(
    {
        "change", "changes", "changing", "switch", "switches", "switching",
        "transition", "transitions", "transitioning", "shift", "shifts", "shifting",
        "remove", "removes", "removing", "shed", "sheds", "shedding",
        "swap", "swaps", "swapping", "strip", "strips", "stripping",
    }
)  # fmt: skip
_SECTION_HEAD_WORDS = frozenset(
    {"intro", "verse", "prechorus", "chorus", "bridge", "outro", "hook"}
)
_SECTION_NUM_WORDS = frozenset({"one", "two", "three", "four", "i", "ii", "iii"})
_LAYER_PREPS = frozenset({"over", "under", "underneath", "beneath"})
_LAYER_STOPS = frozenset(
    {
        "wear", "wearing", "keep", "keeping", "use", "using",
        "in", "and", "or", "while", "whereas", "but",
    }
)  # fmt: skip
_CLAUSE_SPLIT_CONJS = frozenset({"and", "while", "whereas", "but"})
_LEADING_ARTICLES = frozenset({"the", "a", "an"})
_RULE_BREAKS = str.maketrans({ch: "\n" for ch in ";.!?\n—–"})


def _rule_words(text: str) -> list[str]:
    """Fold ``text`` to lowercase alphanumeric word tokens without adding regexes."""
    return "".join(ch if ch.isalnum() else " " for ch in ascii_fold(text).lower()).split()


def _find_token_spans(words: Sequence[str], pattern: Sequence[str]) -> list[tuple[int, int]]:
    """Return all ``(start, end)`` index spans where ``pattern`` occurs in ``words``."""
    plen = len(pattern)
    if plen == 0 or plen > len(words):
        return []
    first, pat_tuple = pattern[0], tuple(pattern)
    return [
        (i, i + plen)
        for i in range(len(words) - plen + 1)
        if words[i] == first and tuple(words[i : i + plen]) == pat_tuple
    ]


def _is_irreversible_wardrobe_line(words: Sequence[str]) -> bool:
    """True when ``words`` declare one-way/irreversible chronological wardrobe progression."""
    if any(t in _IRREVERSIBLE_WORDS for t in words) or any(
        _find_token_spans(words, p) for p in _IRREVERSIBLE_PHRASES
    ):
        return True
    return any(
        (t == "never" and any(w in _NEVER_BACK_WORDS for w in words[i + 1 : i + 5]))
        or (
            t in ("not", "dont", "cannot", "cant", "no")
            and any(w in ("revert", "reverts", "reverting") for w in words[i + 1 : i + 4])
        )
        for i, t in enumerate(words)
    )


def _is_chronological_progression_line(words: Sequence[str], set_consumed: set[int]) -> bool:
    """True when ``words`` describe a sequential or section-ordered wardrobe progression."""
    first_start = next((i for i, t in enumerate(words) if t in _START_ORDER_WORDS), None)
    if any(
        t in _SEQ_ORDER_WORDS
        and (
            (first_start is not None and i > first_start)
            or any(w in _SEQ_CHANGE_VERBS for w in words[i + 1 : i + 4])
        )
        for i, t in enumerate(words)
    ):
        return True
    sections: set[tuple[str, str]] = set()
    for i, t in enumerate(words):
        if i in set_consumed:
            continue
        nxt = words[i + 1] if i + 1 < len(words) else ""
        num = nxt if (nxt.isdigit() or nxt in _SECTION_NUM_WORDS) else ""
        if t in _SECTION_HEAD_WORDS or (t in ("act", "part") and num):
            sec = "prechorus" if t == "chorus" and i > 0 and words[i - 1] == "pre" else t
            sections.add((sec, num))
            if len(sections) >= 2:
                return True
    return False


def _character_wardrobe_patterns(
    char: Character,
) -> tuple[dict[str, list[tuple[str, ...]]], dict[str, list[tuple[str, ...]]], dict[str, set[str]]]:
    """Return ``(primary_patterns, fallback_patterns, garments_by_state)`` for ``char``."""
    garments = {
        ws.id: _garment_tokens(f"{ws.id.replace('_', ' ')}. {ws.description}")
        for ws in char.wardrobe
    }

    def _aliases(tok: str) -> list[tuple[str, ...]]:
        tw = tuple(_rule_words(tok))
        return ([tw, ("t", "shirt"), ("tshirt",)] if tok == "tee" else [tw]) if tw else []

    primary: dict[str, list[tuple[str, ...]]] = {}
    empty_excl: list[str] = []
    for ws in char.wardrobe:
        id_w = tuple(_rule_words(ws.id))
        pats = [id_w] if id_w and not (len(id_w) == 1 and id_w[0] in _GENERIC_WARDROBE_IDS) else []
        excl = garments[ws.id] - set().union(*(t for sid, t in garments.items() if sid != ws.id))
        if not excl and garments[ws.id]:
            empty_excl.append(ws.id)
        for tok in sorted(excl):
            pats.extend(p for p in _aliases(tok) if p not in pats)
        primary[ws.id] = pats
    empty_counts = Counter(tok for sid in empty_excl for tok in garments[sid])
    fallback = {
        sid: fb
        for sid in empty_excl
        if (
            fb := [
                p
                for tok in sorted(garments[sid])
                if empty_counts[tok] == 1
                for p in _aliases(tok)
                if p not in primary[sid]
            ]
        )
    }
    return primary, fallback, garments


def _character_has_location_bound_wardrobe(
    char: Character,
    bible: VisualBible,
    *,
    cast: Mapping[str, Character] | None = None,
    character_id: str | None = None,
) -> bool:
    """True when ``bible`` rules bind >=2 wardrobe states of ``char`` to distinct locations."""
    rule_lines = [
        r
        for src in (bible.rules, *bible.section_rules.values())
        for r in src
        if isinstance(r, str) and r.strip()
    ]
    if len(char.wardrobe) < 2 or not rule_lines:
        return False
    state_pats, fb_pats, garments = _character_wardrobe_patterns(char)
    if not any(state_pats.values()) and not any(fb_pats.values()):
        return False

    resolved_cid = character_id or next((k for k, v in (cast or {}).items() if v is char), None)
    others = [
        (k, v)
        for k, v in (cast or {}).items()
        if v is not char and (resolved_cid is None or k != resolved_cid)
    ]
    firsts = Counter(
        w[0]
        for _, c in [(resolved_cid, char), *others]
        if (w := [t for t in _rule_words(c.name or "") if t not in _LEADING_ARTICLES])
    )
    skip_single = _GENERIC_WARDROBE_IDS | {t for t, n in firsts.items() if n > 1}

    def _name_pats(c: Character, cid: str | None) -> list[tuple[str, ...]]:
        nw = _rule_words(c.name or "")
        while nw and nw[0] in _LEADING_ARTICLES:
            nw = nw[1:]
        pats: list[tuple[str, ...]] = []
        if nw and not (len(nw) == 1 and nw[0] in _GENERIC_WARDROBE_IDS):
            pats.append(tuple(nw))
            if len(nw) >= 2 and len(nw[0]) >= 3 and nw[0] not in skip_single:
                pats.append((nw[0],))
        cw = _rule_words(cid or "")
        if (
            cw
            and (len(cw) >= 2 or (len(cw[0]) >= 3 and cw[0] not in skip_single))
            and tuple(cw) not in pats
        ):
            pats.append(tuple(cw))
        return pats

    self_names = _name_pats(char, resolved_cid)
    self_all = {p for ps in (*state_pats.values(), *fb_pats.values()) for p in ps}
    other_pats: list[tuple[str, ...]] = []
    for oid, ochar in others:
        other_pats.extend(_name_pats(ochar, oid))
        op, ofb, _ = _character_wardrobe_patterns(ochar)
        other_pats.extend(
            p for ps in (*op.values(), *ofb.values()) for p in ps if p not in self_all
        )

    vocab = frozenset(
        t for ws in char.wardrobe for t in (*_rule_words(ws.id), *_rule_words(ws.description))
    )
    set_words: list[tuple[str, list[str]]] = []
    set_polarity: dict[str, str] = {}
    counts: Counter[str] = Counter()
    for idx, scene in enumerate(bible.settings):
        key = f"set:{idx}"
        set_polarity[key] = (
            "polarity:outdoor" if _is_exterior_setting(scene, scene.name) else "polarity:indoor"
        )
        sw = _rule_words(scene.name)
        while sw and sw[0] in _LEADING_ARTICLES:
            sw = sw[1:]
        if sw:
            set_words.append((key, sw))
            counts.update(t for t in set(sw) if len(t) >= 4 and t not in _SET_ALIAS_STOPWORDS)
    set_matchers = sorted(
        [(k, tuple(w)) for k, w in set_words]
        + [
            (k, (t,))
            for k, w in set_words
            if len(w) >= 2
            for t in w
            if len(t) >= 4 and counts[t] == 1 and t not in _SET_ALIAS_STOPWORDS | vocab
        ],
        key=lambda item: -len(item[1]),
    )

    def _preceded(
        words: Sequence[str],
        start: int,
        targets: frozenset[str],
        *,
        bridges: frozenset[str] | None = None,
        stops: frozenset[str] | None = None,
        window: int = 4,
    ) -> bool:
        for idx in range(start - 1, max(-1, start - window - 1), -1):
            if words[idx] in targets:
                return True
            if (bridges is not None and words[idx] not in bridges) or (
                stops is not None and words[idx] in stops
            ):
                return False
        return False

    def _match_states(
        words: Sequence[str], *, skip_negated: bool = True, subsume_fb: bool = False
    ) -> list[tuple[int, int, str]]:
        raw = [
            (s, e, sid, is_fb)
            for is_fb, pmap in ((False, state_pats), (True, fb_pats))
            for sid, pats in pmap.items()
            for pat in pats
            for s, e in _find_token_spans(words, pat)
            if not (
                skip_negated
                and _preceded(words, s, _NEGATED_WEAR_WORDS, bridges=_NEGATION_BRIDGE_WORDS)
            )
            and (not is_fb or not _preceded(words, s, _LAYER_PREPS, stops=_LAYER_STOPS, window=3))
        ]
        raw.sort(key=lambda item: (item[0], item[3], -(item[1] - item[0])))
        acc: list[tuple[int, int, str, bool]] = []
        last_end = -1
        for hit in raw:
            if hit[0] >= last_end:
                acc.append(hit)
                last_end = hit[1]
        if subsume_fb:
            prim_g = set().union(*(garments.get(sid, set()) for _, _, sid, fb in acc if not fb))
            if prim_g:
                acc = [
                    h
                    for h in acc
                    if not h[3]
                    or (tok := "".join(words[h[0] : h[1]])) not in prim_g
                    and not (tok == "tshirt" and "tee" in prim_g)
                ]
        return [(s, e, sid) for s, e, sid, _ in acc]

    def _match_locs(words: Sequence[str], used: set[int]) -> list[tuple[int, int, str]]:
        hits: list[tuple[int, int, str]] = []
        seen = set(used)
        for loc_key, pat in set_matchers:
            for s, e in _find_token_spans(words, pat):
                if not any(idx in seen for idx in range(s, e)):
                    hits.append((s, e, loc_key))
                    seen.update(range(s, e))
        for i, tok in enumerate(words):
            if i not in seen and tok in _INDOOR_WORDS:
                hits.append((i, i + 1, "polarity:indoor"))
            elif i not in seen and tok in _OUTDOOR_WORDS:
                hits.append((i, i + 1, "polarity:outdoor"))
        hits.sort(key=lambda item: item[0])
        return hits

    def _split_clause(clause: str) -> list[list[str]]:
        parts = [p.strip() for p in clause.split(",") if p.strip()]
        chunks: list[str] = []
        if len(parts) >= 2:
            p_has = [bool(_match_states(_rule_words(p))) for p in parts]
            if sum(p_has) >= 2:
                for part, has in zip(parts, p_has, strict=True):
                    if chunks and not has:
                        chunks[-1] = f"{chunks[-1]}, {part}"
                    else:
                        chunks.append(part)
        out: list[list[str]] = []
        for chunk in chunks or [clause]:
            words = _rule_words(chunk)
            hits = _match_states(words)
            if len(dict.fromkeys(sid for _, _, sid in hits)) < 2:
                out.append(words)
                continue
            locs = _match_locs(words, {i for s, e, _ in hits for i in range(s, e)})
            splits = [
                conjs[0] if any(le <= s1 for _, le, _ in locs) else conjs[-1]
                for (s1, e1, sid1), (s2, _, sid2) in zip(hits, hits[1:], strict=False)
                if locs
                and sid1 != sid2
                and (conjs := [p for p in range(e1, s2) if words[p] in _CLAUSE_SPLIT_CONJS])
            ]
            if not splits:
                out.append(words)
            else:
                bounds = [0, *splits, len(words)]
                out.extend(
                    words[bounds[i] + (1 if i else 0) : bounds[i + 1]]
                    for i in range(len(bounds) - 1)
                    if bounds[i + 1] > bounds[i] + (1 if i else 0)
                )
        return out

    state_locs: dict[str, set[str]] = {}
    for line in rule_lines:
        lw = _rule_words(line)
        mentions_self_state = bool(_match_states(lw, skip_negated=False))
        mentions_self_name = any(_find_token_spans(lw, p) for p in self_names)
        mentions_other = any(_find_token_spans(lw, p) for p in other_pats)
        has_wardrobe_word = any(
            t in ("wardrobe", "costume", "outfit", "attire", "garment", "garments", "clothing")
            for t in lw
        )
        if _is_irreversible_wardrobe_line(lw) and (
            mentions_self_state
            or (has_wardrobe_word and (mentions_self_name or not mentions_other))
        ):
            return False
        set_used = {
            i for _, p in set_matchers for s, e in _find_token_spans(lw, p) for i in range(s, e)
        }
        if _is_chronological_progression_line(lw, set_used):
            continue
        for sent in (
            p
            for r in line.replace(" / ", "; ").translate(_RULE_BREAKS).split("\n")
            if (p := r.strip())
        ):
            for seg in _split_clause(sent):
                hits = _match_states(seg, subsume_fb=True)
                states = list(dict.fromkeys(sid for _, _, sid in hits))
                if len(states) != 1:
                    continue
                loc_hits = _match_locs(seg, {i for s, e, _ in hits for i in range(s, e)})
                if loc_hits:
                    set_locs = {loc for _, _, loc in loc_hits if loc.startswith("set:")}
                    state_locs.setdefault(states[0], set()).update(
                        set_locs or {loc for _, _, loc in loc_hits}
                    )

    def _equiv(a: str, b: str) -> bool:
        return a == b or set_polarity.get(a) == b or set_polarity.get(b) == a

    bound = [locs for locs in state_locs.values() if locs]
    return any(
        any(not any(_equiv(a, b) for b in lb) for a in la)
        and any(not any(_equiv(b, a) for a in la) for b in lb)
        for i, la in enumerate(bound)
        for lb in bound[i + 1 :]
    )


def _manifest_has_nonlinear_timeline(manifest: Manifest) -> bool:
    """True when the treatment, sets, or shots establish a flashback/memory/parallel timeline.

    Gates exclusive-setting wardrobe backtracking so linear multi-set present-day videos
    keep strict monotonic wardrobe progression when revisiting an earlier set.
    """
    bible = manifest.visual_bible
    chunks: list[str] = [bible.concept]
    if bible.interpretation is not None:
        chunks.extend([bible.interpretation.meaning, bible.interpretation.tone])
        for beat in bible.interpretation.section_beats:
            if _is_flashback_section_beat(beat):
                return True
            chunks.extend([beat.story_function, beat.visual_beat])
    for s in bible.settings:
        chunks.extend([s.name, s.description])
    if any(
        _find_unnegated_treatment_match(_NONLINEAR_TIMELINE_RE, chunk) is not None
        for chunk in chunks
        if chunk
    ):
        return True
    return any(s.is_flashback or s.palette_mode is PaletteMode.MEMORY for s in manifest.shots)


def _is_flashback_section_beat(beat: SectionBeat | None) -> bool:
    """True when ``beat`` explicitly or implicitly depicts a flashback/memory timeline."""
    if beat is None:
        return False
    if beat.is_flashback:
        return True
    if beat.section and _find_unnegated_treatment_match(_SECTION_FLASHBACK_RE, beat.section):
        return True
    for field_text in (beat.story_function, beat.visual_beat, beat.entry_state):
        if field_text and _find_unnegated_treatment_match(_FLASHBACK_CUE_RE, field_text):
            return True
    return False


def _is_flashback_shot(
    shot: Shot,
    item: ShotCreative | None,
    bible: VisualBible,
) -> bool:
    """True when a shot belongs to a flashback/memory timeline (explicit or inferred)."""
    if (
        shot.is_flashback
        or (shot.spec is not None and shot.spec.is_flashback)
        or (item is not None and item.is_flashback)
    ):
        return True
    if shot.palette_mode is PaletteMode.MEMORY:
        return True
    if shot.section and _find_unnegated_treatment_match(_SECTION_FLASHBACK_RE, shot.section):
        return True
    beat = bible.find_section_beat(shot.section)
    if _is_flashback_section_beat(beat):
        return True
    return bool(
        shot.still_prompt
        and _find_unnegated_treatment_match(_PROMPT_FLASHBACK_RE, shot.still_prompt)
    )


def _wardrobe_ngrams(description: str) -> set[str]:
    """Extract distinctive multi-word (2- and 3-word) garment phrases from a wardrobe."""
    tokens = re.findall(r"[a-z]+(?:-[a-z]+)?", description.lower())
    filtered = [t for t in tokens if len(t) >= 3 and t not in _WARDROBE_STOPWORDS]
    phrases: set[str] = set()
    for n in (2, 3):
        for i in range(len(filtered) - n + 1):
            window = filtered[i : i + n]
            if any(tok not in _GENERIC_WARDROBE_WORDS for tok in window):
                phrases.add(" ".join(window))
    return phrases


def _infer_character_wardrobe_from_prompt(
    char: Character,
    still_prompt: str,
    *,
    other_characters: Sequence[Character] = (),
) -> str | None:
    """Conservatively infer a character's wardrobe state from ``still_prompt`` when omitted.

    Only matches an explicit state id (non-generic) or a multi-word distinctive phrase unique to
    one state of ``char`` and absent from other visible characters' wardrobe descriptions.
    Returns ``None`` when no unique unnegated match exists.
    """
    if not still_prompt or len(char.wardrobe) <= 1:
        return None

    other_ngrams: set[str] = set()
    other_desc_lower: list[str] = []
    for other in other_characters:
        for w in other.wardrobe:
            other_ngrams |= _wardrobe_ngrams(w.description)
            other_desc_lower.append(w.description.lower())

    per_state_ngrams = {w.id: _wardrobe_ngrams(w.description) for w in char.wardrobe}
    ngram_counts: Counter[str] = Counter()
    for ngs in per_state_ngrams.values():
        ngram_counts.update(ngs)

    matched_states: list[str] = []
    for w in char.wardrobe:
        hit = False
        # 1. Explicit wardrobe id match (raw snake_case or space-separated multi-word id).
        id_candidates: list[str] = []
        if "_" in w.id:
            id_candidates.append(w.id)
            spaced = w.id.replace("_", " ").strip()
            if spaced and spaced not in _GENERIC_WARDROBE_WORDS:
                id_candidates.append(spaced)
        elif len(w.id) >= 4 and w.id.lower() not in _GENERIC_WARDROBE_WORDS:
            id_candidates.append(w.id)
        for cand in id_candidates:
            cand_pat = re.compile(rf"\b{re.escape(cand)}\b", re.IGNORECASE)
            # Ensure the candidate id phrase does not appear in another state or character.
            if any(cand_pat.search(ow.description) for ow in char.wardrobe if ow.id != w.id):
                continue
            if any(cand_pat.search(desc) for desc in other_desc_lower):
                continue
            if _find_unnegated_treatment_match(cand_pat, still_prompt) is not None:
                hit = True
                break
        # 2. Unique multi-word distinctive description phrases (never single generic words).
        if not hit:
            unique_phrases = [
                p for p in per_state_ngrams[w.id] if ngram_counts[p] == 1 and p not in other_ngrams
            ]
            for phrase in sorted(unique_phrases, key=len, reverse=True):
                pat = re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE)
                if _find_unnegated_treatment_match(pat, still_prompt) is not None:
                    hit = True
                    break
        if hit:
            matched_states.append(w.id)
    return matched_states[0] if len(matched_states) == 1 else None


def _resolve_profile_coverage_take_cap(config: ProjectConfig) -> float | None:
    """Resolve optional ``temporal.max_coverage_take_sec`` from the active non-lipsync profile."""
    if not config.profiles:
        return None
    candidates: list[str] = ["i2v", "broll_video"]
    raw_i2v = str((config.comfy.workflows or {}).get("i2v") or "").strip()
    if raw_i2v:
        stem = raw_i2v.removesuffix(".bindings.json").removesuffix(".json")
        if stem and stem not in candidates:
            candidates.insert(0, stem)
    for key in candidates:
        entry = config.profiles.get(key)
        if entry is None or entry.temporal is None:
            continue
        cap = entry.temporal.max_coverage_take_sec
        if cap is not None and not isinstance(cap, bool) and math.isfinite(cap) and cap > 0.0:
            return float(cap)
    return None


def resolve_planned_video_capabilities(
    shot: Shot, config: ProjectConfig, manifest: Manifest
) -> ProfileCapabilities | None:
    """Resolve the planned video profile's ``ProfileCapabilities`` for ``shot``, if configured."""
    if not config.profiles:
        return None
    if shot.video_profile_override:
        entry = config.profiles.get(shot.video_profile_override)
        if entry is not None and entry.capabilities is not None:
            return entry.capabilities
    is_duet = len(manifest.singing_characters(shot)) >= 2 or len(shot.singers) >= 2
    requires_audio = shot.type is ShotType.LIPSYNC or shot.requires_audio_input
    effective_role = (
        shot.video_role.value
        if shot.video_role is not None
        else (VideoRole.VOCAL_LIPSYNC_CLOSEUP.value if shot.type is ShotType.LIPSYNC else None)
    )
    for rule in config.routing.rules:
        if rule.modality is not None and rule.modality != "video":
            continue
        if rule.draft is True:
            continue
        if rule.shot_types and shot.type not in rule.shot_types:
            continue
        if rule.framings and shot.framing not in rule.framings:
            continue
        if rule.roles and (effective_role is None or effective_role not in rule.roles):
            continue
        if rule.requires_audio is not None and rule.requires_audio != requires_audio:
            continue
        if rule.is_duet is not None and rule.is_duet != is_duet:
            continue
        if rule.min_intensity is not None and shot.intensity < rule.min_intensity:
            continue
        if rule.max_intensity is not None and shot.intensity > rule.max_intensity:
            continue
        if rule.workflow_classes and shot.workflow_class not in rule.workflow_classes:
            continue
        entry = config.profiles.get(rule.profile)
        if entry is not None and entry.capabilities is not None:
            return entry.capabilities
        return None
    if shot.type is ShotType.LIPSYNC:
        fallback_slots: tuple[str, ...] = ("lipsync_duet", "lipsync") if is_duet else ("lipsync",)
    elif shot.type is ShotType.BROLL:
        fallback_slots = ("broll_video", "i2v")
    else:
        fallback_slots = ("i2v",)
    for slot in fallback_slots:
        entry = config.profiles.get(slot)
        if entry is not None and entry.capabilities is not None:
            return entry.capabilities
    return None


def _shot_profile_supports_camera_motion(
    shot: Shot, config: ProjectConfig, manifest: Manifest
) -> bool:
    """Return False when a LIPSYNC shot resolves to a profile with supports_camera_motion=False."""
    if shot.type is not ShotType.LIPSYNC:
        return True
    caps = resolve_planned_video_capabilities(shot, config, manifest)
    return caps.supports_camera_motion if caps is not None else True


_STATIC_INSERT_MIN_SECONDS = 1.5


def _is_static_detail_insert(shot: Shot) -> bool:
    """True when ``shot`` is a non-lipsync hands-detail or static macro detail insert."""
    if shot.type is ShotType.LIPSYNC or shot.spec is None:
        return False
    if shot.spec.face_visibility is FaceVisibilityMode.HANDS_DETAIL:
        return True
    if shot.spec.camera_move not in (None, CameraMove.STATIC):
        return False
    raw = (shot.spec.still_scene or shot.still_prompt or "").strip()
    return bool(shot.spec.is_tight_insert is True and raw and prompts.is_macro_detail_prompt(raw))


def _pick_best_interior_beat(
    t_min: float,
    t_max: float,
    analysis: Analysis | None,
    *,
    target: float,
) -> float:
    """Choose the best beat (preferring downbeats) inside ``[t_min, t_max]``, else ``target``."""
    lo = min(t_min, t_max)
    hi = max(t_min, t_max)
    clamped_target = round(min(hi, max(lo, target)), 3)
    if analysis is None:
        return clamped_target
    raw_beats = analysis.beats if analysis.beats else analysis.bars
    candidates = [
        float(b)
        for b in raw_beats
        if isinstance(b, (int, float))
        and not isinstance(b, bool)
        and math.isfinite(float(b))
        and lo - 1e-4 <= float(b) <= hi + 1e-4
    ]
    if not candidates:
        return clamped_target
    downbeats = {
        round(float(b), 2)
        for b in analysis.bars
        if isinstance(b, (int, float)) and not isinstance(b, bool) and math.isfinite(float(b))
    }

    def _score(t: float) -> tuple[float, int]:
        dist = abs(t - clamped_target)
        # Prefer a downbeat when within 0.15s of the closest beat.
        bonus = -0.15 if round(t, 2) in downbeats else 0.0
        return (dist + bonus, 0 if round(t, 2) in downbeats else 1)

    best = min(candidates, key=_score)
    return round(min(hi, max(lo, best)), 3)


def _recompute_shot_timing(
    shot: Shot,
    start: float,
    end: float,
    video_cfg: VideoConfig,
    song_duration: float,
) -> None:
    """Recompute ``start``, ``end``, ``audio_slice``, and ``num_frames`` after a boundary edit."""
    t_start = round(max(0.0, start), 3)
    t_end = round(max(t_start + 0.05, end), 3)
    head_h = min(video_cfg.handle_seconds, max(0.0, t_start))
    tail_h = min(video_cfg.handle_seconds, max(0.0, song_duration - t_end))
    slice_start = max(0.0, t_start - head_h)
    slice_end = min(song_duration, t_end + tail_h) if song_duration > 0.0 else (t_end + tail_h)
    shot.start = t_start
    shot.end = t_end
    shot.audio_slice = AudioSlice(
        path=shot.audio_slice.path,
        start=round(slice_start, 3),
        end=round(slice_end, 3),
        head_handle=round(t_start - slice_start, 3),
    )
    shot.num_frames = frames_for(
        slice_end - slice_start,
        video_cfg.fps,
        video_cfg.frame_multiple,
        video_cfg.frame_offset,
    )


_CLOSE_FRAMINGS = (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
# Hero-vocal views worth re-anchoring. SILHOUETTE is a deliberate look, so it is left alone.
_ANCHOR_FACE_VIEWS = (
    FaceVisibilityMode.PROFILE,
    FaceVisibilityMode.REAR,
    FaceVisibilityMode.OBSCURED,
)
_EXTREME_ANGLES = (
    CameraAnglePreset.OVERHEAD,
    CameraAnglePreset.WORMS_EYE,
    CameraAnglePreset.DUTCH_TILT,
    CameraAnglePreset.OVER_THE_SHOULDER,
)
# Yaw of each readable face view; a switch of 90 degrees or more is a hard cut for identity.
_FACE_YAW = {
    FaceVisibilityMode.FRONTAL: 0,
    FaceVisibilityMode.THREE_QUARTER: 45,
    FaceVisibilityMode.PROFILE: 90,
    FaceVisibilityMode.REAR: 180,
}
_HIDDEN_FACES = (FaceVisibilityMode.SILHOUETTE, FaceVisibilityMode.OBSCURED)
_LOW_ANGLES = (CameraAnglePreset.LOW_ANGLE, CameraAnglePreset.WORMS_EYE)
_HIGH_ANGLES = (CameraAnglePreset.HIGH_ANGLE, CameraAnglePreset.OVERHEAD)
# A lip-sync shot that donates its head to a cutaway keeps at least this much singing.
_PALATE_LIPSYNC_FLOOR_SECONDS = 2.0
# Below this a cutaway reads better tight than wide.
_PALATE_WIDE_MIN_SECONDS = 1.5


def _effective_framing(shot: Shot) -> Framing:
    if shot.spec is not None and shot.spec.framing is not None:
        return shot.spec.framing
    return shot.framing


def _anchor_hero_vocal_angle(
    shot: Shot, max_extreme_seconds: float, *, is_duet: bool | None = None
) -> bool:
    """Keep one long close lip-sync take on the strongest (frontal or three-quarter) view.

    A ``LIPSYNC`` close-up or medium close-up longer than ``max_extreme_seconds`` whose spec asks
    for a profile, rear or obscured face, or an overhead, worm's-eye, dutch or over-the-shoulder
    angle, is re-anchored: the face view becomes three-quarter (frontal for a duet) and the angle
    eye-level, each only when it was the extreme part. Creator-locked types and user-owned raw
    prompts are left alone.
    """
    if (
        shot.type is not ShotType.LIPSYNC
        or shot.user_locked_type
        or shot.spec is None
        or (shot.raw_override is not None and shot.raw_override.bypass_structured_render)
        or shot.duration <= max_extreme_seconds
        or _effective_framing(shot) not in _CLOSE_FRAMINGS
    ):
        return False
    spec = shot.spec
    extreme_face = spec.face_visibility in _ANCHOR_FACE_VIEWS
    extreme_angle = spec.camera_angle in _EXTREME_ANGLES
    if not (extreme_face or extreme_angle):
        return False
    duet = is_duet if is_duet is not None else len({s for s in shot.singers if s}) >= 2
    face = spec.face_visibility
    if extreme_face:
        face = FaceVisibilityMode.FRONTAL if duet else FaceVisibilityMode.THREE_QUARTER
    angle = CameraAnglePreset.EYE_LEVEL if extreme_angle else spec.camera_angle
    if extreme_angle:
        shot.ots_shoulder = ""
    update_shot_spec(shot, face_visibility=face, camera_angle=angle)
    words = []
    if angle is not None:
        words.append("eye-level" if angle is CameraAnglePreset.EYE_LEVEL else angle.value)
    if face is FaceVisibilityMode.FRONTAL:
        words.append("frontal")
    elif face is FaceVisibilityMode.THREE_QUARTER:
        words.append("three-quarter")
    if words:
        shot.camera_angle = " ".join(w.replace("_", " ") for w in words)
    return True


def _anchor_hero_vocal_angles(shots: list[Shot], max_extreme_seconds: float) -> int:
    """``_anchor_hero_vocal_angle`` over ``shots``; returns how many were anchored."""
    return sum(_anchor_hero_vocal_angle(shot, max_extreme_seconds) for shot in shots)


def _sharp_angle_switch(prev: Shot, cur: Shot) -> bool:
    """A view change the eye reads as a jump: 90+ degrees of yaw, a face appearing from
    silhouette/obscured, or a low angle against a high one. A 45-degree frontal to
    three-quarter cut is ordinary coverage and does not count.
    """
    fa = prev.spec.face_visibility if prev.spec is not None else None
    fb = cur.spec.face_visibility if cur.spec is not None else None
    if fa in _FACE_YAW and fb in _FACE_YAW and abs(_FACE_YAW[fa] - _FACE_YAW[fb]) >= 90:
        return True
    readable = (FaceVisibilityMode.FRONTAL, FaceVisibilityMode.THREE_QUARTER)
    if (fa in _HIDDEN_FACES and fb in readable) or (fb in _HIDDEN_FACES and fa in readable):
        return True
    va = prev.spec.camera_angle if prev.spec is not None else None
    vb = cur.spec.camera_angle if cur.spec is not None else None
    return (va in _LOW_ANGLES and vb in _HIGH_ANGLES) or (va in _HIGH_ANGLES and vb in _LOW_ANGLES)


def _palate_wardrobe_states(manifest: Manifest, shot: Shot) -> dict[str | None, str | None]:
    """Visible character -> wardrobe state, with an unset state read as the first declared one."""
    states: dict[str | None, str | None] = {}
    for cid, char, state in manifest.visible_characters(shot):
        states[cid] = state or (char.wardrobe_ids[0] if char.wardrobe_ids else None)
    return states


def _palate_trigger(manifest: Manifest, prev: Shot, cur: Shot) -> str | None:
    """Why ``cur`` needs a cutaway before it: a wardrobe change or a sharp close angle switch."""
    if prev.type is ShotType.BROLL or cur.type is ShotType.BROLL:
        return None
    if not (prev.type.shows_singer and cur.type.shows_singer):
        return None
    prev_states = _palate_wardrobe_states(manifest, prev)
    for cid, state in _palate_wardrobe_states(manifest, cur).items():
        before = prev_states.get(cid)
        if cid in prev_states and before and state and before != state:
            return "wardrobe"
    if (
        _effective_framing(prev) in _CLOSE_FRAMINGS
        and _effective_framing(cur) in _CLOSE_FRAMINGS
        and manifest.resolve_character_id(prev.character)
        == manifest.resolve_character_id(cur.character)
        and _sharp_angle_switch(prev, cur)
    ):
        return "angle"
    return None


def _palate_media_locked(shot: Shot) -> bool:
    """Shots whose motion is pinned to their full span (driving/previz video, first-last frame)."""
    return bool(
        shot.driving_video
        or shot.previz_video
        or shot.end_frame_path
        or shot.requires_first_last_frame
    )


def _overlapping_lyrics(analysis: Analysis, start: float, end: float, *, fallback: str = "") -> str:
    """Return timed lyric lines overlapping ``[start, end)`` (falling back to ``fallback``)."""
    parts = [
        ln.text.strip()
        for ln in analysis.lyric_lines
        if (
            ln.start is not None
            and ln.end is not None
            and min(end, ln.end) > max(start, ln.start)
            and ln.text.strip()
        )
    ]
    return " / ".join(parts) if parts else fallback


def _cap_sustained_lipsync(
    manifest: Manifest,
    config: ProjectConfig,
    analysis: Analysis,
    *,
    voice_map: Mapping[str, str] | None = None,
    solo_vocals: bool = False,
) -> int:
    """Cap frontal ``LIPSYNC`` duration on long held vocal notes by cutting away on the tail.

    For each eligible ``LIPSYNC`` shot overlapping a detected ``analysis.vocal_sustains`` span:
    - When the shot is long enough to keep an opening articulated head (>= ``min_head``) AND a
      sustained cutaway tail (>= ``min_tail``), splits on a beat anchored to the sustain start
      into the opening ``LIPSYNC`` clip plus a tail cutaway (``BROLL`` if ``max_broll_share`` and
      the 2-cutaway run guard allow, otherwise mouth-locked ``PERFORMANCE``).
    - When the shot cannot be cleanly split but >= 65% of its duration is covered by a held note
      (and at least one other ``LIPSYNC`` shot remains in the manifest), demotes the shot to
      mouth-locked ``PERFORMANCE`` so the held vowel plays over expressive acting instead of a
      stiff frontal mouth hold.
    """
    sustains = analysis.vocal_sustains
    if not sustains or not manifest.shots:
        return 0
    planning = config.planning
    video = config.video
    max_hold = float(planning.sustained_lipsync_max_seconds)
    min_head = min(
        max_hold,
        max(0.75, min(1.5, float(video.min_clip_seconds) * 0.75), round(max_hold * 0.6, 3)),
    )
    if max_hold < 1.5:
        min_head = min(max_hold, max(0.75, round(max_hold * 0.6, 3)))
    min_tail = max(1.5, float(video.broll_min_clip_seconds or 1.5))
    raw_spans = [TimeSpan(start=sp.start, end=sp.end) for sp in sustains if sp.end > sp.start]
    if not raw_spans:
        return 0
    merged_sustains = _merge_time_spans(raw_spans)
    song_dur = max(0.0, float(analysis.duration))
    broll_cap = (
        planning.max_broll_share * song_dur
        if planning.max_broll_share is not None
        else float("inf")
    )
    broll_used = sum(s.duration for s in manifest.shots if s.type is ShotType.BROLL)
    lipsync_remaining = sum(1 for s in manifest.shots if s.type is ShotType.LIPSYNC)
    timed_lyrics = any(line.start is not None for line in analysis.lyric_lines)
    taken_ids = {s.id for s in manifest.shots}
    vmap = dict(voice_map) if voice_map else {}

    def _sustain_overlap(shot_start: float, shot_end: float) -> float:
        return _span_overlap_total(merged_sustains, shot_start, shot_end)

    out: list[Shot] = []
    adjusted = 0
    shots = manifest.shots
    # Like _thin_lipsync, the song's final sung shot always stays on camera, and hook/chorus shots
    # are never fully demoted (Option B): at most their held tail cuts away (Option A keeps the
    # articulated head lip-synced). Those held notes are the money notes the video is built on.
    last_sung_id = next((s.id for s in reversed(shots) if s.type is ShotType.LIPSYNC), None)
    for idx, shot in enumerate(shots):
        next_is_continue = (
            idx + 1 < len(shots) and shots[idx + 1].continuity is ContinuityMode.CONTINUE
        )
        resolved_singers = _resolve_shot_singers(
            shot,
            analysis,
            manifest.characters,
            vmap,
            solo_vocals=solo_vocals,
        )
        if (
            shot.type is not ShotType.LIPSYNC
            or shot.user_locked_type
            or shot.id == last_sung_id
            or shot.coverage_group
            or shot.continuity is ContinuityMode.CONTINUE
            or next_is_continue
            or _palate_media_locked(shot)
            or len(shot.singers) >= 2
            or len(resolved_singers) >= 2
        ):
            out.append(shot)
            continue

        ov = _sustain_overlap(shot.start, shot.end)
        if ov < 1.5:
            out.append(shot)
            continue

        overlapping_spans = [
            sp for sp in merged_sustains if min(shot.end, sp.end) > max(shot.start, sp.start)
        ]
        primary = max(
            overlapping_spans,
            key=lambda sp: min(shot.end, sp.end) - max(shot.start, sp.start),
        )
        sustain_start = max(shot.start, primary.start)

        # Option A: split on a musical beat anchored to the sustain start so opening articulated
        # lyrics stay lip-synced and the sustained vowel tail cuts away to B-roll or mouth-locked
        # performance.
        if shot.duration >= (min_head + min_tail) and shot.duration > max_hold + 0.25:
            lo = (
                max(shot.start + min_head, sustain_start - 0.25)
                if sustain_start > shot.start + 0.5
                else shot.start + min_head
            )
            hi = min(
                max(sustain_start + 0.5, shot.start + max_hold),
                sustain_start + max_hold,
                shot.end - min_tail,
            )
            if hi >= lo - 1e-6:
                beat_cands = [b for b in analysis.beats if lo <= b <= hi + 1e-6]
                cut_t = round(max(beat_cands) if beat_cands else hi, 3)
                tail_dur = shot.end - cut_t
                tail_sustain = _sustain_overlap(cut_t, shot.end)
                if (
                    (cut_t - shot.start) >= min_head - 1e-3
                    and tail_dur >= min_tail - 1e-3
                    and tail_sustain >= max(1.0, 0.4 * tail_dur)
                ):
                    # Tail sits immediately AFTER the kept LIPSYNC head, so only consecutive BROLL
                    # shots following this shot contribute to the 2-cutaway run guard.
                    following_brolls = 0
                    for nxt in shots[idx + 1 :]:
                        if nxt.type is ShotType.BROLL:
                            following_brolls += 1
                        else:
                            break
                    use_broll = (
                        (planning.max_broll_share is None or planning.max_broll_share > 0.0)
                        and following_brolls < 2
                        and (broll_used + tail_dur) <= broll_cap + 1e-6
                    )
                    base_id = f"{shot.id}_sc"
                    tail_id, seq = base_id, 2
                    while tail_id in taken_ids:
                        tail_id, seq = f"{base_id}{seq}", seq + 1
                    tail_id = validate_safe_id(tail_id, "shot id")
                    taken_ids.add(tail_id)

                    orig_end = shot.end
                    orig_lyrics = shot.lyrics
                    _recompute_shot_timing(shot, shot.start, cut_t, video, analysis.duration)
                    if timed_lyrics:
                        shot.lyrics = _overlapping_lyrics(
                            analysis, shot.start, shot.end, fallback=orig_lyrics
                        )
                    tail_lyrics = (
                        _overlapping_lyrics(analysis, cut_t, orig_end, fallback="")
                        if timed_lyrics
                        else ""
                    )
                    tail_type = ShotType.BROLL if use_broll else ShotType.PERFORMANCE
                    # A mouth-locked PERFORMANCE tail keeps the singer on screen while their held
                    # note plays, so stage it WIDE where the closed mouth is not readable.
                    tail_framing = (
                        (Framing.MEDIUM if tail_dur >= 2.0 else Framing.MEDIUM_CLOSE)
                        if use_broll
                        else Framing.WIDE
                    )
                    tail_shot = Shot(
                        id=tail_id,
                        index=shot.index + 1,
                        start=cut_t,
                        end=orig_end,
                        type=tail_type,
                        framing=tail_framing,
                        section=shot.section,
                        setting=shot.setting,
                        character=None if use_broll else shot.character,
                        characters=[] if use_broll else list(shot.characters),
                        singers=[],
                        lock_mouth=not use_broll,
                        requires_audio_input=False,
                        wardrobe=None if use_broll else shot.wardrobe,
                        character_wardrobes={} if use_broll else dict(shot.character_wardrobes),
                        lyrics=tail_lyrics,
                        visual_setup=shot.visual_setup,
                        intensity=shot.intensity,
                        continuity=ContinuityMode.CUT,
                        audio_slice=AudioSlice(
                            path=f"assets/audio_slices/{tail_id}.wav",
                            start=round(cut_t, 3),
                            end=round(orig_end, 3),
                            head_handle=0.0,
                        ),
                        still=AssetState(
                            attempts_allowed=config.attempt_budget(cut_t, kind=AssetKind.STILL)
                        ),
                        video=AssetState(
                            attempts_allowed=config.attempt_budget(cut_t, kind=AssetKind.VIDEO)
                        ),
                        num_frames=max(1, round((orig_end - cut_t) * video.fps)),
                    )
                    _recompute_shot_timing(tail_shot, cut_t, orig_end, video, analysis.duration)
                    out.extend([shot, tail_shot])
                    if use_broll:
                        broll_used += tail_dur
                    adjusted += 1
                    continue

        # Option B: shot is mostly a held sustained note and cannot be cleanly split -> demote to
        # mouth-locked performance while keeping at least one LIPSYNC shot in the manifest.
        sustain_frac = ov / max(shot.duration, 1e-6)
        if sustain_frac >= 0.65 and lipsync_remaining > 1 and not _is_hook_section(shot.section):
            _demote_shot_for_polyphony(shot)
            # The singer stays on screen with a locked mouth during the held note: widen so the
            # closed mouth never reads as a missed lip-sync.
            update_shot_spec(shot, framing=Framing.WIDE)
            lipsync_remaining -= 1
            adjusted += 1
        out.append(shot)

    if adjusted:
        for i, s in enumerate(out):
            s.index = i
        manifest.shots = out
    return adjusted


def _palate_cleanser_shot(
    manifest: Manifest, donor: Shot, start: float, end: float, shot_id: str
) -> Shot:
    """An uninhabited cutaway of ``donor``'s set, built from an allow-list of its fields."""
    framing = Framing.MEDIUM_CLOSE if end - start < _PALATE_WIDE_MIN_SECONDS else Framing.MEDIUM
    # Built from an allow-list, never copied: the cutaway must not inherit the singer shot's
    # lyrics, end-frame lock, SFX, raw prompt override, vocal dynamics or review state.
    shot = Shot(
        id=shot_id,
        index=donor.index,
        start=start,
        end=end,
        num_frames=donor.num_frames,
        type=ShotType.BROLL,
        framing=framing,
        section=donor.section,
        setting=donor.setting,
        chapter_id=donor.chapter_id,
        intensity=donor.intensity,
        palette_mode=donor.palette_mode,
        is_flashback=donor.is_flashback,
        visual_setup=donor.visual_setup,
        still_prompt="",
        motion_prompt="",
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=round(start, 3),
            end=round(end, 3),
            head_handle=0.0,
        ),
        still=AssetState(attempts_allowed=donor.still.attempts_allowed),
        video=AssetState(attempts_allowed=donor.video.attempts_allowed),
    )
    cast_for_guards = manifest.characters or (
        {"_solo": manifest.character} if manifest.character.name else {}
    )
    apply_rule_based_cutaway(
        shot, manifest.visual_bible, preferred_framing=framing, characters=cast_for_guards
    )
    # update_shot_spec keeps shot.framing and the rendered prompts in step with the spec.
    update_shot_spec(shot, framing=framing, is_tight_insert=False)
    return shot


def _palate_donor_ok(shot: Shot, target: float) -> bool:
    floor = _PALATE_LIPSYNC_FLOOR_SECONDS if shot.type is ShotType.LIPSYNC else 1.0
    return (
        not shot.user_locked_type
        and not _is_hook_section(shot.section)
        and not shot.coverage_group
        and not _palate_media_locked(shot)
        and shot.duration >= target + floor
    )


def _insert_palate_cleansers(manifest: Manifest, config: ProjectConfig, analysis: Analysis) -> int:
    """Insert a short b-roll cutaway at hard transitions (wardrobe change, sharp angle switch).

    The cutaway is carved out of a neighbor so total duration and every other cut stay put:
    the tail of the previous shot when it is a non-lip-sync performance (no singing lost),
    otherwise the head of the next shot (a lip-sync shot keeps at least 2s). The cut snaps to a
    beat and leaves the donor at least 1s. Only contiguous hard cuts qualify: chained
    (``continue``) shots, blend/flash transitions, chorus/hook shots, creator-locked and
    coverage shots, and shots pinned to driving/previz video or first-last frames are skipped.
    Conversion stops at ``palate_cleanser_max_share`` of the song and never pushes b-roll past
    ``max_broll_share``. Timed lyrics are re-read for the shortened shot.
    """
    planning = config.planning
    song = max(0.0, analysis.duration)
    budget = max(0.0, planning.palate_cleanser_max_share) * song
    broll_cap = (
        planning.max_broll_share * song if planning.max_broll_share is not None else float("inf")
    )
    broll_used = sum(s.duration for s in manifest.shots if s.type is ShotType.BROLL)
    target = planning.palate_cleanser_seconds
    timed_lyrics = any(line.start is not None for line in analysis.lyric_lines)
    taken_ids = {s.id for s in manifest.shots}
    created: list[Shot] = []
    used = 0.0
    out: list[Shot] = []
    shots = manifest.shots
    for idx, cur in enumerate(shots):
        prev = out[-1] if out else None
        if (
            prev is None
            or idx == 0
            or abs(prev.end - cur.start) > 1e-3
            or cur.continuity is ContinuityMode.CONTINUE
            or (cur.transition_in not in (None, "", "cut"))
            or _palate_trigger(manifest, prev, cur) is None
        ):
            out.append(cur)
            continue
        from_prev = prev.type is ShotType.PERFORMANCE and _palate_donor_ok(prev, target)
        donor = prev if from_prev else cur
        if not from_prev and not _palate_donor_ok(cur, target):
            out.append(cur)
            continue
        if from_prev:
            lo, hi = donor.end - target, donor.end - 1.0
            beats = [b for b in analysis.beats if lo - 1e-6 <= b <= hi]
            start, end = (min(beats) if beats else lo), donor.end
        else:
            lo, hi = donor.start + 1.0, donor.start + target
            beats = [b for b in analysis.beats if lo <= b <= hi + 1e-6]
            start, end = donor.start, (max(beats) if beats else hi)
        length = end - start
        if used + length > budget + 1e-6 or broll_used + length > broll_cap + 1e-6:
            out.append(cur)
            continue
        base_id = f"{cur.id}_pc"
        shot_id, n = base_id, 2
        while shot_id in taken_ids:
            shot_id, n = f"{base_id}{n}", n + 1
        shot_id = validate_safe_id(shot_id, "shot id")
        taken_ids.add(shot_id)
        pc = _palate_cleanser_shot(manifest, donor, start, end, shot_id)
        if from_prev:
            _recompute_shot_timing(prev, prev.start, start, config.video, analysis.duration)
        else:
            _recompute_shot_timing(cur, end, cur.end, config.video, analysis.duration)
            pc.transition_in = cur.transition_in
            cur.transition_in = None
        # The boundary now belongs to the cutaway; cur no longer follows its old neighbor,
        # so it must not reframe from or chain against an uninhabited b-roll plate.
        cur.continuity = ContinuityMode.CUT
        if timed_lyrics:
            donor.lyrics = _lyrics_between(analysis, donor.start, donor.end)
        out.extend([pc, cur])
        created.append(pc)
        used += length
        broll_used += length
        log.debug("Palate cleanser %s (%.2fs, from %s)", shot_id, length, donor.id)
    if created:
        for i, shot in enumerate(out):
            shot.index = i
        for pc in created:
            _recompute_shot_timing(pc, pc.start, pc.end, config.video, analysis.duration)
        manifest.shots = out
    return len(created)


def _clean_companion_character_name(raw_name: str) -> str:
    depth, out = 0, []
    for ch in raw_name or "":
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    return " ".join("".join(out).split())


def _is_exterior_setting(scene_obj: SetDesign | None, setting_label: str) -> bool:
    return (
        _infer_is_exterior(scene_obj)
        if scene_obj is not None
        else bool(setting_label and _EXTERIOR_SET_RE.search(setting_label))
    )


def _shot_angle_keys(shot: Shot) -> set[str]:
    raws = (
        shot.camera_angle,
        shot.spec.camera_angle.value if shot.spec and shot.spec.camera_angle else "",
    )
    keys = {
        (
            p.value
            if (p := parse_camera_angle_preset(r)) is not None
            else "_".join(r.lower().replace("-", " ").split())
        )
        for r in raws
        if r and r.strip()
    }
    if not shot.camera_angle and (
        shot.spec is None or shot.spec.camera_angle in (None, CameraAnglePreset.EYE_LEVEL)
    ):
        keys.add(CameraAnglePreset.EYE_LEVEL.value)
    return keys


def _build_static_insert_companion(
    shot: Shot,
    manifest: Manifest,
    *,
    comp_id: str,
    group_id: str,
    comp_duration: float,
    attempt_budget: int,
    next_shot: Shot | None = None,
    video_attempt_budget: int | None = None,
) -> Shot:
    """Build a fresh, contrasting non-singing companion take for a split static detail insert."""
    comp_type = ShotType.BROLL if shot.type is ShotType.BROLL else ShotType.PERFORMANCE
    visible = (
        list(shot.characters) if shot.characters else ([shot.character] if shot.character else [])
    )
    same_next = next_shot is not None and (
        not shot.setting
        or not next_shot.setting
        or shot.setting.strip().casefold() == next_shot.setting.strip().casefold()
    )
    comp_framing = (
        Framing.MEDIUM_CLOSE
        if same_next and next_shot and next_shot.framing is Framing.MEDIUM
        else Framing.MEDIUM
    )
    blocked = _shot_angle_keys(shot) | (
        _shot_angle_keys(next_shot) if same_next and next_shot else set()
    )
    comp_angle = next(
        (
            a
            for a in (
                CameraAnglePreset.EYE_LEVEL,
                CameraAnglePreset.HIGH_ANGLE,
                CameraAnglePreset.LOW_ANGLE,
            )
            if a.value not in blocked
        ),
        CameraAnglePreset.EYE_LEVEL,
    )
    next_side = (
        next_shot.camera_side.strip().casefold()
        if same_next and next_shot and next_shot.camera_side
        else ""
    )
    comp_side: Literal["", "left", "center", "right"] = (
        ("right" if next_side == "left" else "left")
        if len(visible) < 2 and comp_angle.value in blocked and next_side in ("left", "right")
        else shot.camera_side
    )
    comp_move = CameraMove.SLOW_PUSH_IN if comp_duration >= 2.0 else CameraMove.STATIC
    companion = Shot(
        id=comp_id,
        index=shot.index,
        start=shot.start,
        end=shot.end,
        type=comp_type,
        framing=comp_framing,
        section=shot.section,
        chapter_id=shot.chapter_id,
        setting=shot.setting,
        character=shot.character if comp_type.shows_singer else None,
        characters=visible if comp_type.shows_singer else [],
        singers=[],
        wardrobe=shot.wardrobe if comp_type.shows_singer else None,
        character_wardrobes=dict(shot.character_wardrobes) if comp_type.shows_singer else {},
        lyrics="",
        visual_setup=shot.visual_setup,
        palette_mode=shot.palette_mode,
        intensity=shot.intensity,
        allow_cuts=False,
        coverage_group=group_id,
        coverage_cut_times=[],
        continuity=ContinuityMode.CUT,
        camera_side=comp_side,
        is_flashback=shot.is_flashback,
        lock_mouth=(comp_type is ShotType.PERFORMANCE),
        requires_audio_input=False,
        props=list(shot.props) if comp_type is ShotType.BROLL else [],
        audio_slice=shot.audio_slice.model_copy(
            update={"path": f"assets/audio_slices/{comp_id}.wav"}
        ),
        num_frames=shot.num_frames,
        still=AssetState(attempts_allowed=max(1, attempt_budget, shot.still.attempts_allowed)),
        video=AssetState(
            attempts_allowed=max(
                1,
                attempt_budget if video_attempt_budget is None else video_attempt_budget,
                shot.video.attempts_allowed,
            )
        ),
    )
    if comp_type is ShotType.BROLL:
        apply_rule_based_cutaway(
            companion,
            manifest.visual_bible,
            raw_setting=shot.setting,
            raw_props=shot.props,
            preferred_framing=comp_framing,
            characters=manifest.characters,
        )
        b_still = companion.spec.still_scene if companion.spec else companion.still_prompt
        b_motion = _clean_spec_motion_action(
            companion.spec.motion_action if companion.spec else companion.motion_prompt
        )
        b_props = list(companion.spec.prop_focus) if companion.spec else []
        b_focal_objects = list(companion.spec.focal_objects) if companion.spec else []
        companion.camera_side, companion.spec = comp_side, ShotSpec()
        update_shot_spec(
            companion,
            framing=comp_framing,
            camera_angle=comp_angle,
            camera_move=comp_move,
            face_visibility=FaceVisibilityMode.NONE,
            mouth_state=MouthStateMode.NONE,
            still_scene=b_still,
            motion_action=b_motion,
            prop_focus=b_props,
            focal_objects=b_focal_objects,
            is_tight_insert=False,
        )
        return companion

    names = list(
        dict.fromkeys(
            n
            for cid in visible
            if (c := manifest.characters.get(cid))
            and (n := _clean_companion_character_name(c.name))
        )
    )
    if (
        not names
        and not visible
        and (fb := _clean_companion_character_name(manifest.character.name))
    ):
        names = [fb]
    if len(names) >= 2:
        subject, plural = (
            (
                ", ".join(names[:-1]) + f", and {names[-1]}"
                if len(names) >= 3
                else f"{names[0]} and {names[1]}"
            ),
            True,
        )
    elif names:
        subject, plural = names[0], False
    else:
        subject, plural = (
            ("The performers", True) if len(visible) >= 2 else ("The performer", False)
        )

    setting_label = shot.setting.strip()
    is_ext = _is_exterior_setting(
        manifest.visual_bible.find_set(setting_label) if setting_label else None, setting_label
    )
    place = f" {'at' if is_ext else 'inside'} {setting_label}" if setting_label else ""
    ambient = "across the open surroundings" if is_ext else "across the space"
    still_scene = (
        f"{subject} {'pause' if plural else 'pauses'} in composed focus{place}, posture grounded."
    )
    motion_action = (
        f"{subject} {'hold' if plural else 'holds'} a steady, composed stance with subtle "
        f"breathing as ambient light shifts {ambient}."
        if comp_duration <= 2.0 or pace_label(shot.intensity) == "calm"
        else f"{subject} {'shift' if plural else 'shifts'} posture with measured poise in "
        f"rhythm with the track while ambient light moves {ambient}."
    )
    companion.spec = ShotSpec()
    update_shot_spec(
        companion,
        framing=comp_framing,
        camera_angle=comp_angle,
        camera_move=comp_move,
        face_visibility=FaceVisibilityMode.THREE_QUARTER,
        mouth_state=MouthStateMode.CLOSED,
        still_scene=still_scene,
        motion_action=motion_action,
        is_tight_insert=False,
    )
    return companion


def _shorten_overlong_static_inserts(
    manifest: Manifest,
    config: ProjectConfig,
    analysis: Analysis | None,
    *,
    created_ids: set[str] | None = None,
) -> int:
    """Shorten overlong ``HANDS_DETAIL`` / static macro inserts on beats before GPU spend.

    Strategy order (respecting the 1.5s standalone clip floor):
    1. Extend a contiguous same-section neighbor's boundary to the best interior beat if the
       neighbor stays within ``video.max_clip_seconds``.
    2. If ``capabilities.supports_internal_cuts`` is True, enable internal cuts on the shot.
    3. Otherwise split on an interior beat into a shared ``coverage_group`` paired with a
       fresh, contrasting non-singing companion take so assembly intercuts cleanly without
       cloning adjacent shots or lip-sync prompts and without requiring an extra LLM call.
    """
    if not manifest.shots:
        return 0
    song_dur = (
        float(analysis.duration)
        if (analysis is not None and analysis.duration > 0.0)
        else float(manifest.duration)
    )
    max_clip = max(4.0, float(config.video.max_clip_seconds))
    video_cfg = config.video
    adjusted = 0
    existing_ids = {s.id for s in manifest.shots}
    new_shots: list[Shot] = []

    i = 0
    shots = list(manifest.shots)
    while i < len(shots):
        shot = shots[i]
        if (
            not _is_static_detail_insert(shot)
            or shot.allow_cuts
            or (shot.coverage_group or "").strip()
            or shot.composited_surface is not None
        ):
            new_shots.append(shot)
            i += 1
            continue

        caps = resolve_planned_video_capabilities(shot, config, manifest)
        cap = max(
            _STATIC_INSERT_MIN_SECONDS,
            float(caps.max_static_insert_seconds) if caps is not None else 3.0,
        )
        if shot.duration <= cap + 1e-3:
            new_shots.append(shot)
            i += 1
            continue

        # Option 1: Extend previous or next same-section neighbor on an interior beat.
        prev_shot = new_shots[-1] if new_shots else None
        next_shot = shots[i + 1] if i + 1 < len(shots) else None
        excess = shot.duration - cap

        def _can_absorb(
            neighbor: Shot | None,
            *,
            cur: Shot,
            needed: float,
            is_next: bool,
        ) -> bool:
            if neighbor is None or (neighbor.coverage_group or "").strip():
                return False
            if (neighbor.section or "").casefold() != (cur.section or "").casefold():
                return False
            contiguous = (
                abs(cur.end - neighbor.start) <= 0.05
                if is_next
                else abs(neighbor.end - cur.start) <= 0.05
            )
            if not contiguous:
                return False
            if _is_static_detail_insert(neighbor) or neighbor.type is ShotType.LIPSYNC:
                return False
            return (neighbor.duration + needed) <= max_clip + 1e-3

        can_next = _can_absorb(next_shot, cur=shot, needed=excess, is_next=True)
        can_prev = _can_absorb(prev_shot, cur=shot, needed=excess, is_next=False)
        if can_next or can_prev:
            # Prefer whichever neighbor has more duration headroom below max_clip.
            pick_next = can_next and (
                not can_prev
                or (
                    next_shot is not None
                    and prev_shot is not None
                    and next_shot.duration <= prev_shot.duration
                )
            )
            if pick_next and next_shot is not None:
                hi = min(shot.start + cap, next_shot.end - _STATIC_INSERT_MIN_SECONDS)
                lo = max(shot.start + _STATIC_INSERT_MIN_SECONDS, next_shot.end - max_clip)
                if lo <= hi + 1e-3:
                    split_t = _pick_best_interior_beat(lo, hi, analysis, target=shot.start + cap)
                    _recompute_shot_timing(shot, shot.start, split_t, video_cfg, song_dur)
                    _recompute_shot_timing(next_shot, split_t, next_shot.end, video_cfg, song_dur)
                    log.info(
                        "%s: shortened static detail insert to %.2fs by extending next shot %s "
                        "on beat %.2fs",
                        shot.id,
                        shot.duration,
                        next_shot.id,
                        split_t,
                    )
                    adjusted += 1
                    new_shots.append(shot)
                    i += 1
                    continue
            if can_prev and prev_shot is not None:
                lo = max(shot.end - cap, prev_shot.start + _STATIC_INSERT_MIN_SECONDS)
                hi = min(shot.end - _STATIC_INSERT_MIN_SECONDS, prev_shot.start + max_clip)
                if lo <= hi + 1e-3:
                    split_t = _pick_best_interior_beat(lo, hi, analysis, target=shot.end - cap)
                    _recompute_shot_timing(prev_shot, prev_shot.start, split_t, video_cfg, song_dur)
                    _recompute_shot_timing(shot, split_t, shot.end, video_cfg, song_dur)
                    log.info(
                        "%s: shortened static detail insert to %.2fs by extending previous shot "
                        "%s on beat %.2fs",
                        shot.id,
                        shot.duration,
                        prev_shot.id,
                        split_t,
                    )
                    adjusted += 1
                    new_shots.append(shot)
                    i += 1
                    continue

        # Option 2a: Single-clip internal cuts when profile explicitly supports them.
        if caps is not None and caps.supports_internal_cuts:
            shot.allow_cuts = True
            log.info(
                "%s: enabled allow_cuts on %.2fs static detail insert "
                "(supports_internal_cuts=true)",
                shot.id,
                shot.duration,
            )
            adjusted += 1
            new_shots.append(shot)
            i += 1
            continue

        # Option 2b: Beat-locked split into a shared coverage_group paired with a fresh companion.
        if shot.duration >= (2.0 * _STATIC_INSERT_MIN_SECONDS) - 1e-3:
            lo = shot.start + _STATIC_INSERT_MIN_SECONDS
            hi = min(shot.start + cap, shot.end - _STATIC_INSERT_MIN_SECONDS)
            if lo <= hi + 1e-3:
                split_t = _pick_best_interior_beat(
                    lo,
                    hi,
                    analysis,
                    target=min(shot.start + cap, 0.5 * (shot.start + shot.end)),
                )
                base_id = shot.id[:48]
                suffix = 2
                comp_id = f"{base_id}_b"
                while comp_id in existing_ids:
                    comp_id = f"{base_id}_b{suffix}"
                    suffix += 1
                comp_id = validate_safe_id(comp_id, "shot_id")
                existing_ids.add(comp_id)

                group_id = validate_safe_id(f"cov_ins_{base_id}", "coverage_group")
                orig_end = shot.end
                _recompute_shot_timing(shot, shot.start, split_t, video_cfg, song_dur)
                shot.coverage_group = group_id
                shot.coverage_cut_times = [split_t]

                companion = _build_static_insert_companion(
                    shot,
                    manifest,
                    comp_id=comp_id,
                    group_id=group_id,
                    comp_duration=max(0.05, orig_end - split_t),
                    attempt_budget=config.attempt_budget(split_t, kind=AssetKind.STILL),
                    next_shot=next_shot,
                    video_attempt_budget=config.attempt_budget(split_t, kind=AssetKind.VIDEO),
                )
                _recompute_shot_timing(companion, split_t, orig_end, video_cfg, song_dur)
                if created_ids is not None:
                    created_ids.add(comp_id)

                log.info(
                    "%s: split %.2fs static detail insert at beat %.2fs into coverage_group=%s "
                    "(%s=%.2fs, %s=%.2fs)",
                    shot.id,
                    orig_end - shot.start,
                    split_t,
                    group_id,
                    shot.id,
                    shot.duration,
                    companion.id,
                    companion.duration,
                )
                new_shots.append(shot)
                new_shots.append(companion)
                adjusted += 1
                i += 1
                continue

        new_shots.append(shot)
        i += 1

    if adjusted:
        for idx, s in enumerate(new_shots):
            s.index = idx
        manifest.shots = new_shots
    return adjusted


def _first_vocal_onset_seconds(
    analysis: Analysis | None,
    shots: Sequence[Shot] = (),
) -> float | None:
    """Earliest genuine vocal onset (seconds), or ``None`` for instrumental tracks."""
    if analysis is None:
        starts = [
            float(s.start)
            for s in shots
            if (s.type is ShotType.LIPSYNC or (s.lyrics or "").strip()) and math.isfinite(s.start)
        ]
        return min(starts) if starts else None

    def _valid_span_starts(spans: Sequence[Any], min_dur: float = 0.0) -> list[float]:
        return [
            float(sp.start)
            for sp in spans
            if math.isfinite(sp.start) and math.isfinite(sp.end) and sp.end - sp.start > min_dur
        ]

    wins = _valid_span_starts(analysis.vocal_windows, 0.149) or _valid_span_starts(
        analysis.vocal_windows
    )
    turns = _valid_span_starts(analysis.vocal_turns)
    timed_lines = [
        (float(ln.start), float(ln.end), ln.timing_source)
        for ln in analysis.lyric_lines
        if ln.start is not None
        and ln.end is not None
        and math.isfinite(ln.start)
        and math.isfinite(ln.end)
        and ln.end > ln.start
        and ln.text.strip()
    ]
    aligned = [
        st
        for st, en, src in timed_lines
        if src in ("aligned", "manual")
        and (
            not analysis.vocal_windows or _span_overlap_total(analysis.vocal_windows, st, en) > 0.0
        )
    ]
    candidates = [*wins, *turns, *aligned] or [st for st, _, _ in timed_lines]
    return min(candidates) if candidates else None


def _extract_section_entry(sec: object) -> tuple[float | None, str | None]:
    """Extract ``(start_sec, label)`` from a dict, tuple, or object section entry."""
    if isinstance(sec, Mapping):
        raw_st, raw_lbl = (
            sec.get("start"),
            sec.get("label") or sec.get("name") or sec.get("section"),
        )
    elif isinstance(sec, (tuple, list)) and len(sec) >= 2:
        raw_st, raw_lbl = (sec[0], sec[1]) if isinstance(sec[0], (int, float)) else (sec[1], sec[0])
    else:
        raw_st = getattr(sec, "start", None)
        raw_lbl = (
            getattr(sec, "label", None)
            or getattr(sec, "name", None)
            or getattr(sec, "section", None)
        )
    st = (
        float(raw_st)
        if isinstance(raw_st, (int, float))
        and not isinstance(raw_st, bool)
        and math.isfinite(raw_st)
        else None
    )
    return st, (raw_lbl if isinstance(raw_lbl, str) and raw_lbl.strip() else None)


def _first_chorus_start_seconds(
    analysis: Analysis | None,
    shots: Sequence[Shot] = (),
) -> float | None:
    """Earliest chorus/hook start time (seconds), with a clean fallback when no chorus exists."""
    chorus_times: list[float] = []
    if analysis is not None:
        raw_sections = getattr(analysis, "sections", None)
        if isinstance(raw_sections, Sequence) and not isinstance(raw_sections, (str, bytes)):
            for sec in raw_sections:
                st, lbl = _extract_section_entry(sec)
                if st is not None and st >= 0.0 and lbl and is_hook_section(lbl):
                    chorus_times.append(st)
        chorus_times.extend(
            float(t)
            for t, lbl in section_timeline(analysis)
            if math.isfinite(t) and t >= 0.0 and is_hook_section(lbl)
        )
    chorus_times.extend(
        float(s.start)
        for s in shots
        if s.start >= 0.0 and math.isfinite(s.start) and is_hook_section(s.section)
    )
    if chorus_times:
        return min(chorus_times)

    duration = (
        float(analysis.duration)
        if (analysis is not None and math.isfinite(analysis.duration) and analysis.duration > 0.0)
        else max((float(s.end) for s in shots if math.isfinite(s.end)), default=0.0)
    )
    if duration <= 0.0:
        return None
    first_lift = (
        analysis.cues.first_lift if (analysis is not None and analysis.cues is not None) else None
    )
    if (
        first_lift is not None
        and math.isfinite(first_lift)
        and 0.0 < first_lift <= min(45.0, duration * 0.6)
    ):
        return float(first_lift)
    return round(min(_PRE_CHORUS_FALLBACK_MAX_SECONDS, duration * _PRE_CHORUS_FALLBACK_SHARE), 3)


_NON_VISIBLE_FACE_MODES = frozenset(
    {
        FaceVisibilityMode.NONE,
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
        FaceVisibilityMode.OBSCURED,
        FaceVisibilityMode.HANDS_DETAIL,
    }
)


def _has_faceless_opening_text(text: str | None) -> bool:
    """True when ``text`` describes a faceless title-card, abstract, or black-frame opening."""
    tokens = _alnum_tokens(text)
    if not tokens:
        return False
    normalized = f" {' '.join(tokens)} "
    return any(f" {phrase} " in normalized for phrase in _FACELESS_OPENING_PHRASES)


def _shot_shows_visible_face(shot: Shot) -> bool:
    """True when ``shot`` presents a readable artist/character face on camera."""
    if not shot.type.shows_singer:
        return False
    if shot.spec is not None:
        if shot.spec.face_visibility in _NON_VISIBLE_FACE_MODES:
            return False
        scene = f"{shot.spec.still_scene} {shot.still_prompt}".strip()
        return not (_has_faceless_opening_text(scene) or prompts.is_face_obscured_prompt(scene))
    prompt = (shot.still_prompt or "").strip()
    if not prompt:
        return True
    if prompts.is_face_obscured_prompt(prompt) or _has_faceless_opening_text(prompt):
        return False
    return parse_face_visibility(prompt) not in _NON_VISIBLE_FACE_MODES


def _ensure_shot_character_binding(
    shot: Shot, manifest: Manifest, *, singers: Sequence[str] | None = None
) -> None:
    """Ensure a character-led shot has valid primary character, characters, and wardrobe."""
    if not manifest.characters:
        if not shot.wardrobe and manifest.character.wardrobe_ids:
            shot.wardrobe = manifest.character.wardrobe_ids[0]
        shot.singers = []
        return
    resolved = [cid for cid in (singers or ()) if cid in manifest.characters]
    primary = (
        resolved[0]
        if resolved
        else (
            shot.character
            if shot.character in manifest.characters
            else manifest.primary_character_id()
        )
    )
    if primary is not None:
        shot.character = primary
        shot.characters = list(dict.fromkeys([primary, *resolved, *shot.characters]))
        if not shot.wardrobe and manifest.characters[primary].wardrobe_ids:
            shot.wardrobe = manifest.characters[primary].wardrobe_ids[0]
        if shot.wardrobe and primary not in shot.character_wardrobes:
            shot.character_wardrobes[primary] = shot.wardrobe
        for cid in shot.characters:
            if (
                cid not in shot.character_wardrobes
                and cid in manifest.characters
                and (w_ids := manifest.characters[cid].wardrobe_ids)
            ):
                shot.character_wardrobes[cid] = w_ids[0]
    shot.singers = (
        (resolved or ([primary] if primary else [])) if shot.type is ShotType.LIPSYNC else []
    )


def _promote_broll_to_character_shot(
    shot: Shot,
    manifest: Manifest,
    *,
    target_type: ShotType,
    framing: Framing,
    face_visibility: FaceVisibilityMode,
    singers: Sequence[str] | None = None,
) -> None:
    """Convert a character-free cutaway into a character-led ``PERFORMANCE`` or ``LIPSYNC``."""
    is_ls = target_type is ShotType.LIPSYNC
    shot.type = target_type
    shot.lock_mouth = (not is_ls) and bool((shot.lyrics or "").strip())
    shot.requires_audio_input = is_ls
    shot.composited_surface = None
    shot.setting = shot.setting or (
        manifest.visual_bible.settings[0].name if manifest.visual_bible.settings else "stage"
    )
    _ensure_shot_character_binding(shot, manifest, singers=singers)
    pace = pace_label(shot.intensity)
    energy = "high-energy" if pace == "high" else "restrained"
    subject = (
        (manifest.characters[shot.character].name or "").strip()
        if (shot.character and shot.character in manifest.characters)
        else (manifest.character.name or "").strip()
    ) or "The lead performer"
    update_shot_spec(
        shot,
        framing=framing,
        camera_angle=CameraAnglePreset.EYE_LEVEL,
        camera_move=CameraMove.STATIC if pace == "calm" else CameraMove.SLOW_PUSH_IN,
        face_visibility=face_visibility,
        mouth_state=MouthStateMode.SINGING if is_ls else MouthStateMode.CLOSED,
        still_scene=(
            f"{subject} singing directly toward camera, {energy} presence, {shot.setting}."
            if is_ls
            else f"{subject} framed clearly in {shot.setting}, {energy} focus and presence."
        ),
        motion_action=(
            f"{subject} delivers the vocal line with expressive eye contact and natural poise."
            if is_ls
            else f"{subject} shifts posture with expressive eyes and natural movement in rhythm."
        ),
        diegetic_text=None,
        contains_people=True,
        is_uninhabited=False,
        subject_locomotion="in_place",
        lighting_change=None,
        expected_open_mouth=None,
        expected_oscillation=None,
        expected_extra_faces=None,
        ensemble_stage=None,
    )


def _cap_pre_chorus_cutaways(
    manifest: Manifest,
    config: ProjectConfig,
    analysis: Analysis | None,
    *,
    created_ids: set[str] | None = None,
) -> int:
    """Cap pre-first-chorus B-roll cutaways to ``<= PRE_CHORUS_CUTAWAY_MAX_SECONDS`` (2.5s)."""
    if config.planning.video_style is VideoStyle.VISUAL or not manifest.shots:
        return 0
    first_chorus_t = _first_chorus_start_seconds(analysis, manifest.shots)
    if first_chorus_t is None or first_chorus_t <= 0.0:
        return 0

    video_cfg = config.video
    song_dur = (
        float(analysis.duration)
        if (analysis is not None and analysis.duration > 0.0)
        else float(manifest.duration)
    )
    max_clip = max(PRE_CHORUS_CUTAWAY_MAX_SECONDS, float(video_cfg.max_clip_seconds))
    min_tail = 1.5
    timed_lyrics = bool(analysis and any(ln.start is not None for ln in analysis.lyric_lines))
    existing_ids = {s.id for s in manifest.shots}
    new_shots: list[Shot] = []
    adjusted = 0
    shots = list(manifest.shots)

    def _can_absorb(nb: Shot | None, cur: Shot, need: float, is_next: bool) -> bool:
        if (
            nb is None
            or nb.type is not ShotType.PERFORMANCE
            or (nb.coverage_group or "").strip()
            or nb.continuity is ContinuityMode.CONTINUE
            or _palate_media_locked(nb)
            or (nb.section or "").casefold() != (cur.section or "").casefold()
        ):
            return False
        gap = abs(cur.end - nb.start) if is_next else abs(nb.end - cur.start)
        return gap <= 0.05 and (nb.duration + need) <= max_clip + 1e-3

    for i, shot in enumerate(shots):
        next_cont = i + 1 < len(shots) and shots[i + 1].continuity is ContinuityMode.CONTINUE
        if (
            shot.type is not ShotType.BROLL
            or shot.start >= first_chorus_t - 1e-6
            or shot.duration <= PRE_CHORUS_CUTAWAY_MAX_SECONDS + 1e-3
            or shot.user_locked_type
            or (shot.coverage_group or "").strip()
            or shot.continuity is ContinuityMode.CONTINUE
            or next_cont
            or _palate_media_locked(shot)
        ):
            new_shots.append(shot)
            continue

        prev_s = new_shots[-1] if new_shots else None
        next_s = shots[i + 1] if i + 1 < len(shots) else None
        excess = shot.duration - PRE_CHORUS_CUTAWAY_MAX_SECONDS
        can_next, can_prev = (
            _can_absorb(next_s, shot, excess, True),
            _can_absorb(prev_s, shot, excess, False),
        )
        absorbed = False
        if (
            can_next
            and next_s is not None
            and (not can_prev or (prev_s and next_s.duration <= prev_s.duration))
        ):
            lo = max(shot.start + _PRE_CHORUS_CUTAWAY_MIN_SECONDS, next_s.end - max_clip)
            hi = min(shot.start + PRE_CHORUS_CUTAWAY_MAX_SECONDS, next_s.end - min_tail)
            if lo <= hi + 1e-3:
                cut = _pick_best_interior_beat(
                    lo, hi, analysis, target=shot.start + PRE_CHORUS_CUTAWAY_MAX_SECONDS
                )
                _recompute_shot_timing(shot, shot.start, cut, video_cfg, song_dur)
                _recompute_shot_timing(next_s, cut, next_s.end, video_cfg, song_dur)
                absorbed = True
        elif can_prev and prev_s is not None:
            lo = max(shot.end - PRE_CHORUS_CUTAWAY_MAX_SECONDS, prev_s.start + min_tail)
            hi = min(shot.end - _PRE_CHORUS_CUTAWAY_MIN_SECONDS, prev_s.start + max_clip)
            if lo <= hi + 1e-3:
                cut = _pick_best_interior_beat(
                    lo, hi, analysis, target=shot.end - PRE_CHORUS_CUTAWAY_MAX_SECONDS
                )
                _recompute_shot_timing(prev_s, prev_s.start, cut, video_cfg, song_dur)
                _recompute_shot_timing(shot, cut, shot.end, video_cfg, song_dur)
                absorbed = True
        if absorbed:
            adjusted += 1
            new_shots.append(shot)
            continue

        lo = shot.start + _PRE_CHORUS_CUTAWAY_MIN_SECONDS
        hi = min(shot.start + PRE_CHORUS_CUTAWAY_MAX_SECONDS, shot.end - min_tail)
        if lo <= hi + 1e-3:
            cut = _pick_best_interior_beat(
                lo, hi, analysis, target=min(hi, shot.start + PRE_CHORUS_CUTAWAY_MAX_SECONDS)
            )
            base_id = shot.id[:48]
            tail_id, suffix = f"{base_id}_pc", 2
            while tail_id in existing_ids:
                tail_id, suffix = f"{base_id}_pc{suffix}", suffix + 1
            tail_id = validate_safe_id(tail_id, "shot id")
            existing_ids.add(tail_id)
            orig_end, orig_lyrics = shot.end, shot.lyrics
            _recompute_shot_timing(shot, shot.start, cut, video_cfg, song_dur)
            tail_lyrics = (
                _overlapping_lyrics(analysis, cut, orig_end, fallback="")
                if (timed_lyrics and analysis is not None)
                else ""
            )
            if timed_lyrics and analysis is not None:
                shot.lyrics = _overlapping_lyrics(
                    analysis, shot.start, shot.end, fallback=orig_lyrics
                )
            tail_shot = shot.model_copy(
                deep=True,
                update={
                    "id": tail_id,
                    "index": shot.index + 1,
                    "lyrics": tail_lyrics,
                    "continuity": ContinuityMode.CUT,
                    "spec": ShotSpec(),
                    "props": [],
                    "prop_states": {},
                    "allow_cuts": False,
                    "composited_surface": None,
                    "coverage_group": None,
                    "coverage_cut_times": [],
                    "audio_slice": AudioSlice(
                        path=f"assets/audio_slices/{tail_id}.wav",
                        start=round(cut, 3),
                        end=round(orig_end, 3),
                        head_handle=0.0,
                    ),
                    "still": AssetState(
                        attempts_allowed=config.attempt_budget(cut, kind=AssetKind.STILL)
                    ),
                    "video": AssetState(
                        attempts_allowed=config.attempt_budget(cut, kind=AssetKind.VIDEO)
                    ),
                },
            )
            _recompute_shot_timing(tail_shot, cut, orig_end, video_cfg, song_dur)
            _promote_broll_to_character_shot(
                tail_shot,
                manifest,
                target_type=ShotType.PERFORMANCE,
                framing=Framing.MEDIUM_CLOSE,
                face_visibility=FaceVisibilityMode.THREE_QUARTER,
            )
            if created_ids is not None:
                created_ids.add(tail_id)
            new_shots.extend([shot, tail_shot])
            adjusted += 1
            continue

        _promote_broll_to_character_shot(
            shot,
            manifest,
            target_type=ShotType.PERFORMANCE,
            framing=Framing.MEDIUM,
            face_visibility=FaceVisibilityMode.THREE_QUARTER,
        )
        adjusted += 1
        new_shots.append(shot)

    if adjusted:
        for idx, s in enumerate(new_shots):
            s.index = idx
        manifest.shots = new_shots
    return adjusted


def _enforce_viewer_retention_pacing(
    manifest: Manifest,
    config: ProjectConfig,
    analysis: Analysis | None,
    *,
    voice_map: dict[str, str] | None = None,
    solo_vocals: bool = False,
    created_ids: set[str] | None = None,
) -> None:
    """Enforce viewer-retention opening & pre-chorus pacing on character-led videos."""
    if config.planning.video_style is VideoStyle.VISUAL or not manifest.shots:
        return

    _cap_pre_chorus_cutaways(manifest, config, analysis, created_ids=created_ids)
    allows_ls = config.planning.video_style is VideoStyle.LIPSYNC and (
        config.planning.max_lipsync_share is None or config.planning.max_lipsync_share > 0.0
    )

    # 1. Artist/character face visible by 0:05.
    opening_5s = [s for s in manifest.shots if s.start < OPENING_FACE_DEADLINE_SECONDS - 1e-6]
    if opening_5s and not any(_shot_shows_visible_face(s) for s in opening_5s):
        eligible = [s for s in opening_5s if not s.user_locked_type or s.type.shows_singer]
        target = next((s for s in eligible if s.type.shows_singer), None) or (
            eligible[0] if eligible else None
        )
        if target is None:
            pass
        elif target.type is ShotType.BROLL:
            wants_ls = allows_ls and (
                _shot_overlaps_vocals(target, analysis, min_overlap=0.25)
                or bool((target.lyrics or "").strip())
            )
            singers = (
                _resolve_shot_singers(
                    target, analysis, manifest.characters, voice_map, solo_vocals=solo_vocals
                )
                if wants_ls and manifest.characters
                else []
            )
            _promote_broll_to_character_shot(
                target,
                manifest,
                target_type=ShotType.LIPSYNC if wants_ls else ShotType.PERFORMANCE,
                framing=config.planning.lipsync_widest_framing
                if wants_ls
                else Framing.MEDIUM_CLOSE,
                face_visibility=FaceVisibilityMode.FRONTAL
                if wants_ls
                else FaceVisibilityMode.THREE_QUARTER,
                singers=singers,
            )
        else:
            orig_fv = target.spec.face_visibility if target.spec is not None else None
            is_detail = orig_fv is FaceVisibilityMode.HANDS_DETAIL
            _ensure_shot_character_binding(target, manifest)
            scene = (
                target.spec.still_scene
                if (target.spec and target.spec.still_scene)
                else target.still_prompt
            )
            patch: dict[str, Any] = {
                "framing": Framing.MEDIUM_CLOSE
                if (target.framing is Framing.WIDE or is_detail)
                else target.framing,
                "face_visibility": (
                    FaceVisibilityMode.FRONTAL
                    if target.type is ShotType.LIPSYNC
                    else FaceVisibilityMode.THREE_QUARTER
                ),
                "diegetic_text": None,
            }
            if (
                not scene.strip()
                or orig_fv in _NON_VISIBLE_FACE_MODES
                or _has_faceless_opening_text(scene)
                or prompts.is_face_obscured_prompt(scene)
                or parse_face_visibility(scene) in _NON_VISIBLE_FACE_MODES
            ):
                subject = (
                    (manifest.characters[target.character].name or "").strip()
                    if (target.character and target.character in manifest.characters)
                    else (manifest.character.name or "").strip()
                ) or "The lead performer"
                patch["still_scene"] = (
                    f"{subject} clearly visible in {target.setting or 'the scene'}, "
                    "expressive face catching the key light."
                )
                target.composited_surface = None
            update_shot_spec(target, **patch)
        if target is not None:
            log.info(
                "%s: enforced visible artist face within first %.1fs",
                target.id,
                OPENING_FACE_DEADLINE_SECONDS,
            )

    # 2. Active singing/vocal presence by 0:10 whenever vocals start before 0:10.
    if not allows_ls:
        return
    vocal_onset = _first_vocal_onset_seconds(analysis, manifest.shots)
    if vocal_onset is None or vocal_onset >= OPENING_VOCAL_DEADLINE_SECONDS - 1e-6:
        return
    opening_10s = [s for s in manifest.shots if s.start < OPENING_VOCAL_DEADLINE_SECONDS - 1e-6]
    if not opening_10s or any(s.type is ShotType.LIPSYNC for s in opening_10s):
        return
    vocal_cands = [
        s
        for s in opening_10s
        if not s.user_locked_type
        and (_shot_overlaps_vocals(s, analysis, min_overlap=0.25) or bool((s.lyrics or "").strip()))
    ]
    if not vocal_cands:
        return
    chosen = min(
        vocal_cands,
        key=lambda s: (
            0 if s.type.shows_singer else 1,
            0 if s.end > vocal_onset + 0.1 else 1,
            s.start,
            s.index,
        ),
    )
    singers = (
        _resolve_shot_singers(
            chosen, analysis, manifest.characters, voice_map, solo_vocals=solo_vocals
        )
        if manifest.characters
        else []
    )
    widest = config.planning.lipsync_widest_framing
    target_framing = (
        chosen.framing
        if _TIGHT_TO_WIDE.index(chosen.framing) <= _TIGHT_TO_WIDE.index(widest)
        else widest
    )
    if len(singers) >= 2 and target_framing is Framing.CLOSE_UP:
        target_framing = Framing.MEDIUM_CLOSE
    if chosen.type is ShotType.BROLL:
        _promote_broll_to_character_shot(
            chosen,
            manifest,
            target_type=ShotType.LIPSYNC,
            framing=target_framing,
            face_visibility=FaceVisibilityMode.FRONTAL,
            singers=singers,
        )
    else:
        was_visible = _shot_shows_visible_face(chosen)
        chosen.type, chosen.lock_mouth, chosen.requires_audio_input = ShotType.LIPSYNC, False, True
        _ensure_shot_character_binding(chosen, manifest, singers=singers)
        ls_patch: dict[str, Any] = {
            "framing": target_framing,
            "face_visibility": FaceVisibilityMode.FRONTAL,
            "mouth_state": MouthStateMode.SINGING,
        }
        if not was_visible:
            subject = (
                (manifest.characters[chosen.character].name or "").strip()
                if (chosen.character and chosen.character in manifest.characters)
                else (manifest.character.name or "").strip()
            ) or "The lead performer"
            ls_patch["still_scene"] = (
                f"{subject} singing directly toward camera in {chosen.setting or 'the scene'}."
            )
            ls_patch["diegetic_text"] = None
            chosen.composited_surface = None
        update_shot_spec(chosen, **ls_patch)
    log.info(
        "%s: enforced active singing by %.1fs (vocal onset=%.2fs)",
        chosen.id,
        OPENING_VOCAL_DEADLINE_SECONDS,
        vocal_onset,
    )


class _Wardrobe:
    """Tracks costume state through the song and enforces monotonic present-day progression.

    Backtracking to an earlier state is permitted when ``is_flashback=True`` or when ``setting``
    exclusively hosted that earlier state earlier in the timeline and never hosted the current
    present-timeline state. Temporary flashback returns do not lower the present-day high-water
    mark so subsequent present-timeline shots resume cleanly.
    """

    def __init__(self, ids: list[str], monotonic: bool) -> None:
        self._ids, self._monotonic, self._current = ids, monotonic, 0
        self._setting_states: dict[str, set[int]] = {}

    @property
    def current(self) -> str | None:
        return self._ids[self._current] if self._ids else None

    def _setting_exclusively_hosted(self, setting: str, target_index: int) -> bool:
        key = setting.strip().casefold()
        if not key:
            return False
        hosted = self._setting_states.get(key)
        if not hosted:
            return False
        return hosted == {target_index} and self._current not in hosted

    def assign(
        self,
        requested: str | None,
        shot_id: str,
        *,
        is_flashback: bool = False,
        setting: str = "",
        allow_exclusive_setting: bool = True,
        allow_location_bound: bool = False,
    ) -> str | None:
        if not self._ids:
            return None
        setting_key = setting.strip().casefold() if setting else ""
        index = self._ids.index(requested) if requested in self._ids else self._current
        if requested is not None and requested not in self._ids:
            log.warning(
                "%s: unknown wardrobe state %r; keeping %s", shot_id, requested, self.current
            )
        if self._monotonic and index < self._current:
            if is_flashback:
                return self._ids[index]
            can_return_for_location = (
                allow_location_bound
                and bool(setting_key)
                and (
                    self._setting_exclusively_hosted(setting, index)
                    or setting_key not in self._setting_states
                )
            )
            if can_return_for_location:
                self._current = index
                self._setting_states.setdefault(setting_key, set()).add(index)
                return self._ids[index]
            if allow_exclusive_setting and self._setting_exclusively_hosted(setting, index):
                if setting_key:
                    self._setting_states.setdefault(setting_key, set()).add(index)
                return self._ids[index]
            log.warning(
                "%s: wardrobe %r would undo an earlier change; keeping %s",
                shot_id,
                requested,
                self.current,
            )
            index = self._current
        if not (self._monotonic and is_flashback and index < self._current):
            self._current = index
        if setting_key and not is_flashback:
            self._setting_states.setdefault(setting_key, set()).add(index)
        return self._ids[index]


_GENERIC_NAME_PREFIXES = frozenset(
    {
        "the",
        "a",
        "an",
        "singer",
        "vocalist",
        "lead",
        "voice",
        "performer",
        "protagonist",
        "character",
        "narrator",
        "speaker",
        "soloist",
        "young",
        "old",
        "mr",
        "mrs",
        "ms",
        "dr",
        "sir",
        "lady",
        "lord",
        "king",
        "queen",
        "captain",
    }
)
_ROLE_MODIFIER_PREFIXES = frozenset(
    {
        "the",
        "lead",
        "backing",
        "backup",
        "rhythm",
        "solo",
        "featured",
        "guest",
        "main",
        "young",
        "old",
        "older",
        "elder",
        "little",
        "first",
        "second",
        "third",
    }
)
_STAGE_ROLE_PREFIXES = frozenset(
    {
        "lead",
        "backing",
        "backup",
        "rhythm",
        "solo",
        "featured",
        "guest",
        "main",
    }
)
_AGENT_ROLE_SUFFIX_RE = re.compile(
    r"^[a-z]{3,}(?:er|or|ist|ant|ent|eer|ian|man|woman)$",
    re.IGNORECASE,
)
# Determiner phrases consume only same-case words (``the old violinist`` or ``the Masked
# Stranger``) so a following proper name (``without the umbrella Rose stands``) is kept.
_NEGATED_SUBJECT_RE = re.compile(
    r"\b(?i:no\s+(?:sign|trace)\s+of|without)\s+"
    r"(?:(?i:the|a|an|this|that)\s+"
    r"(?:(?:[a-z]+\s+)?[a-z]+|(?:[A-Z][A-Za-z]*\s+)?[A-Z][A-Za-z]*)(?:['\u2019]s)?|"
    r"[A-Za-z]+(?:['\u2019]s)?)\b",
)
_MALE_IDENTITY_RE = re.compile(
    r"\b(?:man|male|boy|gentleman|guy|father|husband|brother|king|prince|groom)\b",
    re.IGNORECASE,
)
_FEMALE_IDENTITY_RE = re.compile(
    r"\b(?:woman|female|girl|lady|mother|wife|sister|queen|princess|bride)\b",
    re.IGNORECASE,
)
_MALE_PRONOUN_RE = re.compile(r"\b(?:he|him|his|himself)\b", re.IGNORECASE)
_FEMALE_PRONOUN_RE = re.compile(r"\b(?:she|her|hers|herself)\b", re.IGNORECASE)


def _unique_descriptive_role_aliases(
    characters: Mapping[str, Character],
) -> dict[str, list[str]]:
    """Map character ids to unique short role aliases for definite/possessive prose matching.

    Prefers explicit ``Character.role_aliases`` declared upstream by the planner. For legacy
    characters without ``role_aliases``, derives a head noun from a descriptive title
    (``The ... <role>`` or ``Lead/Backing <role>``) using structural rules (matching a token
    in the character's own ``id``, an unambiguous ``-ist``/``-ian`` role suffix, or an explicit
    stage-role prefix) rather than a hardcoded English noun dictionary. Any alias shared by
    multiple characters is skipped to stay unambiguous.
    """
    word_owners: dict[str, set[str]] = {}
    phrase_owners: dict[str, set[str]] = {}
    for cid, char in characters.items():
        raw_parts = f"{cid.replace('_', ' ')} {char.name or ''}"
        for tok in re.findall(r"[A-Za-z]+", ascii_fold(raw_parts)):
            word_owners.setdefault(tok.casefold(), set()).add(cid)
        for alias in char.role_aliases:
            folded_alias = " ".join(ascii_fold(alias).casefold().split())
            if not folded_alias:
                continue
            phrase_owners.setdefault(folded_alias, set()).add(cid)
            if " " not in folded_alias:
                word_owners.setdefault(folded_alias, set()).add(cid)

    aliases_by_cid: dict[str, list[str]] = {}
    for cid, char in characters.items():
        if char.role_aliases:
            unique_explicit: list[str] = []
            for alias in char.role_aliases:
                folded_alias = " ".join(ascii_fold(alias).casefold().split())
                if len(folded_alias) < 3 or not all(
                    ch.isalpha() or ch in (" ", "-", "'", "\u2019") for ch in folded_alias
                ):
                    continue
                if " " in folded_alias:
                    owners = phrase_owners.get(folded_alias, set())
                else:
                    owners = word_owners.get(folded_alias, set())
                if len(owners) == 1 and cid in owners and folded_alias not in unique_explicit:
                    unique_explicit.append(folded_alias)
            if unique_explicit:
                unique_explicit.sort(key=len, reverse=True)
                aliases_by_cid[cid] = unique_explicit
            continue

        clean_name = unicodedata.normalize("NFC", (char.name or "").strip())
        if not clean_name:
            continue
        base_name = re.split(r"\s*[(\[,]", clean_name, maxsplit=1)[0].strip()
        words = base_name.split()
        if len(words) < 2:
            continue
        first_fold = ascii_fold(words[0].strip(".,:;'\"-")).casefold()
        if first_fold not in _ROLE_MODIFIER_PREFIXES:
            continue
        head_raw = words[-1].strip(".,:;'\"-")
        head_fold = ascii_fold(head_raw).casefold()
        if len(head_fold) < 3 or not head_fold.isalpha():
            continue
        cid_tokens = {
            tok.casefold()
            for tok in "".join(ch if ch.isalpha() else " " for ch in ascii_fold(cid)).split()
        }
        is_structural_role = (
            head_fold in cid_tokens
            or first_fold in _STAGE_ROLE_PREFIXES
            or (len(head_fold) >= 5 and head_fold.endswith(("ist", "ian")))
        )
        if not is_structural_role:
            continue
        owners = word_owners.get(head_fold, set())
        if len(owners) != 1 or cid not in owners:
            continue
        aliases_by_cid[cid] = [head_fold]
    return aliases_by_cid


def _strip_negated_cast_phrases(text: str) -> str:
    """Remove negated people/subject clauses before checking positive cast mentions."""
    return _NEGATED_SUBJECT_RE.sub("", _NEGATED_PEOPLE_RE.sub("", text))


def _descriptive_role_mentions(
    text: str | None,
    characters: Mapping[str, Character] | None,
) -> list[str]:
    """Cast ids referenced via a unique definite-article or possessive role alias
    (e.g. ``the violinist``, ``the stranger's shoulder``) declared on the character or
    derived structurally from a descriptive title.
    """
    if not text or not characters:
        return []
    aliases_by_cid = _unique_descriptive_role_aliases(characters)
    if not aliases_by_cid:
        return []
    positive = _strip_negated_cast_phrases(text.strip())
    if not positive:
        return []
    folded_positive = ascii_fold(positive)
    matches: list[tuple[int, str]] = []
    for cid, aliases in aliases_by_cid.items():
        best_pos: int | None = None
        for alias in aliases:
            pat = re.compile(
                rf"(?:\b(?:the|this|that)\s+{re.escape(alias)}(?:['\u2019]s)?\b"
                rf"|\b{re.escape(alias)}['\u2019]s\b)",
                flags=re.IGNORECASE,
            )
            for text_variant in (positive, folded_positive):
                found_pos: int | None = None
                for m in pat.finditer(text_variant):
                    matched = m.group(0)
                    if not matched.casefold().startswith(("the ", "this ", "that ")):
                        before_words = re.findall(r"[A-Za-z]+", text_variant[: m.start()])
                        if before_words and before_words[-1].casefold() in ("a", "an"):
                            continue
                    found_pos = m.start()
                    break
                if found_pos is not None:
                    best_pos = found_pos if best_pos is None else min(best_pos, found_pos)
                    break
        if best_pos is not None:
            matches.append((best_pos, cid))
    matches.sort(key=lambda item: item[0])
    return [cid for _, cid in matches]


def _character_gender_cue(char: Character) -> Literal["male", "female"] | None:
    """Return ``'male'`` or ``'female'`` when a character's name/appearance unambiguously signals
    one gender, else ``None``.
    """
    desc = f"{char.name or ''} {char.appearance or ''}"
    has_male = bool(_MALE_IDENTITY_RE.search(desc))
    has_female = bool(_FEMALE_IDENTITY_RE.search(desc))
    if has_male and not has_female:
        return "male"
    if has_female and not has_male:
        return "female"
    return None


def _complementary_gender_mention(
    text: str,
    primary_id: str,
    candidate_id: str,
    visible_ids: Sequence[str],
    characters: Mapping[str, Character],
) -> bool:
    """True when ``candidate_id`` has the opposite gender of ``primary_id``, no other visible
    character already shares ``candidate_id``'s gender, and positive ``text`` contains a
    corresponding gendered pronoun (e.g. ``his``/``him`` on a female-led two-character shot).
    """
    primary_char = characters.get(primary_id)
    cand_char = characters.get(candidate_id)
    if primary_char is None or cand_char is None:
        return False
    primary_gender = _character_gender_cue(primary_char)
    cand_gender = _character_gender_cue(cand_char)
    if primary_gender is None or cand_gender is None or primary_gender == cand_gender:
        return False
    for existing_id in visible_ids:
        existing_char = characters.get(existing_id)
        if existing_char is not None and _character_gender_cue(existing_char) == cand_gender:
            return False
    positive = _strip_negated_cast_phrases(text)
    if not positive:
        return False
    pronoun_re = _MALE_PRONOUN_RE if cand_gender == "male" else _FEMALE_PRONOUN_RE
    return bool(pronoun_re.search(positive))


def _character_tokens(cid: str, char: Character) -> list[str]:
    tokens = [cid.strip()]
    if char.name and char.name.strip():
        clean_name = unicodedata.normalize("NFC", char.name.strip())
        candidates = [clean_name]
        # Also recognize the base name before parenthetical/comma epithets (e.g. "Aria (The
        # Navigator)", "Jordan, the Band Leader").
        base_name = re.split(r"\s*[(\[,]", clean_name, maxsplit=1)[0].strip()
        if base_name and base_name != clean_name:
            candidates.append(base_name)
        # Only an epithet ("Sam the Host") marks a leading given name as the character's own;
        # a plain first name ("Alex Martin", "Kim Ji-woo") is often a common word or shared.
        epithet = re.match(r"^(.+?)\s+the\s+\S", base_name, flags=re.IGNORECASE)
        given = epithet.group(1).strip(".,:;'\"-") if epithet else ""
        if len(given) >= 3 and given.casefold() not in _GENERIC_NAME_PREFIXES:
            candidates.append(given)
        for cand in candidates:
            tokens.append(cand)
            folded = ascii_fold(cand).strip()
            if folded and folded != cand:
                tokens.append(folded)
    return list(dict.fromkeys(t for t in tokens if len(t) >= 2 or not char.name))


def _section_singer(shot: Shot, characters: dict[str, Character]) -> str | None:
    """The one character a shot's section names, or None when it names none or several."""
    named = _characters_in_text(shot.section, characters)
    return named[0] if len(named) == 1 else None


def _character_token_pattern(token: str) -> tuple[re.Pattern[str], str]:
    """Return ``(regex, kind)`` with ``kind`` in ``('cased', 'unicameral', 'numeric')``."""
    has_alpha = any(ch.isalpha() for ch in token)
    if not has_alpha:
        return re.compile(rf"\b{re.escape(token)}\b"), "numeric"
    if token.upper() != token.lower():
        left = r"\b" if (token[0].isalnum() or token[0] == "_") else r"(?<!\w)"
        right = r"\b" if (token[-1].isalnum() or token[-1] == "_") else r"(?!\w)"
        return re.compile(rf"{left}{re.escape(token)}{right}", flags=re.IGNORECASE), "cased"
    if any(is_syllabic_char(ch) for ch in token):
        return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])"), "unicameral"
    return re.compile(rf"\b{re.escape(token)}\b"), "unicameral"


def _is_proper_token_match(match_text: str, kind: str) -> bool:
    if kind == "numeric":
        return False
    if kind == "cased":
        for ch in match_text:
            if ch.upper() != ch.lower():
                return ch.isupper()
        return False
    return True


def _ascii_fold_with_spans(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Fold ``text`` via ``ascii_fold`` and map each folded char back to its source span."""
    folded_chars: list[str] = []
    source_spans: list[tuple[int, int]] = []
    for idx, ch in enumerate(text):
        piece = ascii_fold(ch)
        if not piece:
            if source_spans:
                prev_s, _ = source_spans[-1]
                source_spans[-1] = (prev_s, idx + 1)
            continue
        for folded_ch in piece:
            folded_chars.append(folded_ch)
            source_spans.append((idx, idx + 1))
    return "".join(folded_chars), source_spans


def _find_character_spans(
    text: str | None, characters: dict[str, Character], *, proper_noun_only: bool = False
) -> list[tuple[int, int, str]]:
    """Non-overlapping ``(start, end, cid)`` mentions in ``text``, ordered by ``start``.

    Overlapping mentions resolve longest-match-first so a shorter character name never falsely
    matches inside a longer compound character name (e.g. "Alex" inside "Young Alex").
    """
    if not text or not characters:
        return []
    folded_text: str | None = None
    folded_spans: list[tuple[int, int]] = []
    candidates: list[tuple[int, int, int, str]] = []
    for char_order, (cid, char) in enumerate(characters.items()):
        for token in _character_tokens(cid, char):
            pattern, kind = _character_token_pattern(token)
            matched_token = False
            for match in pattern.finditer(text):
                if proper_noun_only and not _is_proper_token_match(match.group(0), kind):
                    continue
                end = match.end()
                while end < len(text) and unicodedata.category(text[end]).startswith("M"):
                    end += 1
                candidates.append((match.start(), end, char_order, cid))
                matched_token = True
            if not matched_token and kind == "cased" and token.isascii():
                if folded_text is None:
                    folded_text, folded_spans = _ascii_fold_with_spans(text)
                if folded_text != text:
                    for match in pattern.finditer(folded_text):
                        if proper_noun_only and not _is_proper_token_match(match.group(0), kind):
                            continue
                        if match.end() > match.start():
                            src_start = folded_spans[match.start()][0]
                            src_end = folded_spans[match.end() - 1][1]
                            candidates.append((src_start, src_end, char_order, cid))
    if not candidates:
        return []
    candidates.sort(key=lambda item: (-(item[1] - item[0]), item[0], item[2]))
    accepted_starts: list[int] = []
    accepted_ends: list[int] = []
    accepted_cids: list[str] = []
    for start, end, _order, cid in candidates:
        pos = bisect_left(accepted_starts, start)
        if pos > 0 and accepted_ends[pos - 1] > start:
            continue
        if pos < len(accepted_starts) and accepted_starts[pos] < end:
            continue
        accepted_starts.insert(pos, start)
        accepted_ends.insert(pos, end)
        accepted_cids.insert(pos, cid)
    return list(zip(accepted_starts, accepted_ends, accepted_cids))


def _characters_in_text(
    text: str | None, characters: dict[str, Character], *, proper_noun_only: bool = False
) -> list[str]:
    """Character ids mentioned by id or name in ``text``, in order of appearance.

    When ``proper_noun_only`` is true, cased scripts require a capital initial so common words
    matching a character name (such as "grace" or "dawn") are left alone in prose prompts, numeric
    ids are ignored in prose, and unicameral script names (such as CJK or Hangul) match directly.
    Overlapping mentions resolve longest-match-first so a shorter character name never falsely
    matches inside a longer compound character name (e.g. "Alex" inside "Young Alex").
    """
    seen: list[str] = []
    for _start, _end, cid in _find_character_spans(
        text, characters, proper_noun_only=proper_noun_only
    ):
        if cid not in seen:
            seen.append(cid)
    return seen


def _replace_character_mentions(
    text: str,
    wrong_ids: set[str],
    target: str,
    characters: dict[str, Character],
) -> str:
    """Replace non-overlapping proper-noun mentions of ``wrong_ids`` in a single pass."""
    if not text or not wrong_ids:
        return text
    spans = _find_character_spans(text, characters, proper_noun_only=True)
    parts: list[str] = []
    cursor = 0
    for start, end, cid in spans:
        if cid not in wrong_ids:
            continue
        parts.append(text[cursor:start])
        parts.append(target)
        cursor = end
    if cursor == 0:
        return text
    parts.append(text[cursor:])
    return "".join(parts)


def _fix_mismatched_singer_prompt(
    shot: Shot, primary_id: str, characters: dict[str, Character]
) -> None:
    """Replace an accidentally swapped proper-noun name when a section names a single singer."""
    base_still = (
        shot.spec.still_scene
        if shot.spec is not None and shot.spec.still_scene
        else shot.still_prompt
    )
    base_motion = (
        shot.spec.motion_action
        if shot.spec is not None and shot.spec.motion_action
        else shot.motion_prompt
    )
    mentioned = _characters_in_text(base_still, characters, proper_noun_only=True)
    if not mentioned or primary_id in mentioned:
        return
    target = characters[primary_id].name or primary_id
    wrong_ids = set(mentioned)
    update_shot_spec(
        shot,
        still_scene=_replace_character_mentions(base_still, wrong_ids, target, characters),
        motion_action=_replace_character_mentions(base_motion, wrong_ids, target, characters),
    )


_LOW_REGISTER_RE = re.compile(
    r"\b(?:male|man|boy|guy|gentleman|baritone|bass|tenor|he|him|his)\b", flags=re.IGNORECASE
)
_HIGH_REGISTER_RE = re.compile(
    r"\b(?:female|woman|girl|lady|soprano|mezzo|alto|she|her|hers)\b", flags=re.IGNORECASE
)
_EMPTY_SCENE_EXPLICIT_RE = re.compile(
    r"\b(?:no\s+(?:people|person|performers?|singers?|figures?|humans?)|"
    r"empty\s+of\s+people|completely\s+empty|uninhabited|devoid\s+of\s+people)\b",
    flags=re.IGNORECASE,
)
_EMPTY_ENV_PLACE_NOUN = (
    r"room|hall|hallway|corridor|aisle|nave|chapel|church|cathedral|sanctuary|temple|"
    r"stage|theater|theatre|auditorium|balcony|gallery|lobby|foyer|staircase|stairs|"
    r"street|alley|alleyway|road|avenue|bridge|plaza|courtyard|square|platform|station|"
    r"rooftop|terrace|deck|dock|pier|floor|interior|space|venue|club|bar|diner|cafe|"
    r"studio|warehouse|gym|classroom|library|bedroom|kitchen|parlor|saloon"
)
_EMPTY_ENV_CUE_RE = re.compile(
    rf"\b(?:"
    rf"(?:no|zero|without)\s+(?:(?:visible|living|human)\s+)?(?:people|person|persons|"
    rf"performers?|singers?|musicians?|instrumentalists?|figures?|humans?|occupants?|"
    rf"crowd|audience|patrons?|guests?|one)|"
    rf"nobody|no\s+one|"
    rf"(?:empty|devoid|void)\s+of\s+(?:people|persons|performers?|singers?|musicians?|"
    rf"figures?|humans?|life)|"
    rf"(?:completely|utterly|eerily|still)\s+empty|"
    rf"uninhabited|unoccupied|vacant|deserted|abandoned|depopulated|"
    rf"(?:empty|vacant|deserted|unoccupied)\s+(?:[a-z]+(?:-[a-z]+)?\s+){{0,2}}"
    rf"(?:{_EMPTY_ENV_PLACE_NOUN})"
    rf")\b",
    flags=re.IGNORECASE,
)
_OCCUPIED_VENUE_CUE_RE = re.compile(
    r"\b(?:crowded|bustling|packed|jam[\s-]?packed|swarming|teeming|thronging|lively|"
    r"throng|audience|spectators|onlookers|patrons|guests|diners|clubgoers|attendees|"
    r"customers|passengers|commuters|pedestrians|passersby|bystanders|"
    r"filled\s+with\s+(?:people|fans|guests|patrons|listeners|dancers))\b",
    flags=re.IGNORECASE,
)
_PERFORMER_CUE_RE = re.compile(
    r"\b(?:singer|vocalist|performer|artist|musician|instrumentalist|accompanist|"
    r"soloist|band|duet|trio|quartet|quintet|choir|chorus|orchestra|ensemble|couple|pair|"
    r"rapper|emcee|dj|conductor|maestro|busker|"
    r"cellist|violinist|violist|fiddler|bassist|guitarist|pianist|keyboardist|organist|"
    r"drummer|percussionist|saxophonist|trumpeter|trombonist|flutist|flautist|harpist|"
    r"accordionist|banjoist|"
    r"(?:piano|guitar|bass|violin|cello|drum|horn|flute|sax|keyboard|synth)\s+player|"
    r"man|woman|boy|girl|gentleman|lady|stranger|lover|guest|host|friend|partner|"
    r"child|kid|youth|elder|hero|heroine|rider|driver|traveler|wanderer|soldier|knight|"
    r"prince|princess|king|queen|person|people|figure|figures|crowd|dancer|protagonist|"
    r"actor|actress|"
    r"he|him|his|she|her|hers|they|them|their|"
    r"face|eyes|mouth|lips|hands|arms|shoulders|"
    r"sings?|singing|vocal(?:s|izing)?|rap(?:ping|s)?|perform(?:s|ing|ed)?|"
    r"play(?:s|ing)?\s+(?:the\s+|a\s+|an\s+)?"
    r"(?:piano|guitar|bass|violin|cello|drums?|percussion|sax(?:ophone)?|trumpet|horn|"
    r"flute|harp|keys|keyboard|synth(?:esizer)?|organ|accordion|banjo|ukulele|instrument|"
    r"chords?|melody|music)|"
    r"strumming|plucking|bowing|fingerpicking|drumming|conducting|mouthing|"
    r"standing|sitting|walking|running|leaning|turning|looking|gazing|watching|"
    r"holding|wearing|dressed|kneeling|stepping|reaching|dancing|moving|striding|pacing)\b",
    flags=re.IGNORECASE,
)


_NEGATED_PEOPLE_RE = re.compile(
    r"\b(?:no|zero|without|empty\s+of|free\s+of|devoid\s+of|uninhabited\s+by)\s+"
    r"(?:(?:human|living|visible|other)\s+)?"
    r"(?:people|persons?|faces?|figures?|performers?|singers?|musicians?|instrumentalists?|"
    r"dancers?|crowds?|audiences?|patrons?|guests?|diners?|spectators?|onlookers?|humans?|"
    r"silhouettes?|presence)\b",
    re.IGNORECASE,
)
_INANIMATE_MATERIAL = (
    r"(?:carved|painted|porcelain|ceramic|wooden|brass|bronze|stone|marble|glass|iron|steel|"
    r"silver|gold|ivory|jade|terracotta|resin|paper|origami|wire|clockwork|chess|action|"
    r"spun[\s-]sugar|sugar[\s-]glass|crystal|mechanical|miniature|tin|wax|plaster|clay|"
    r"sculpted|etched|engraved|inanimate|toy|stained[\s-]glass|woodcut|gilded)"
)
_LIVE_ACTION_VERB_LOOKAHEAD = (
    r"(?!\s+(?:stands?|sits?|walks?|runs?|looks?|gazes?|stares?|dances?|sings?|"
    r"speaks?|smiles?|weeps?|cries?|turns?)\b)"
)
_INANIMATE_FIGURE_RE = re.compile(
    rf"\b(?:"
    rf"(?:(?:two|three|small|tiny)\s+)?{_INANIMATE_MATERIAL}\s+(?:{_INANIMATE_MATERIAL}\s+)?"
    rf"(?:figures?|figurines?|statues?|statuettes?|silhouettes?|dancers?|couple|"
    rf"man|woman|boy|girl|cherubs?|angels?)"
    rf"|"
    rf"(?:(?:two|three|small|tiny)\s+)?(?:human|man|woman|boy|girl|couple|dancer|cherub|angel)\s+"
    rf"(?:figurines?|statues?|statuettes?|carvings?|busts?|sculptures?|mannequins?|dolls?|"
    rf"ornaments?|reliefs?|portraits?|engravings?|etchings?)"
    rf")\b{_LIVE_ACTION_VERB_LOOKAHEAD}",
    re.IGNORECASE,
)
_ANONYMOUS_POSSESSIVE_DETAIL_RE = re.compile(
    r"\b(?:(?:a|the)\s+)?(?:man|woman|girl|boy|person|human)['\u2019]s\s+"
    r"(?:[a-z]+(?:-[a-z]+)?\s+){0,2}"
    r"(?:hands?|fingers?|fingertips?|wrists?|palms?|knuckles?|gloves?|coat|hat|fedora|shawl|"
    r"dress|jacket|scarf|boots?|shoes?|watch|wristwatch|ring|cuff|sleeve|pocket|cloak|"
    r"umbrella|footprints?|bootprints?|shadow)\b",
    re.IGNORECASE,
)
_BROLL_PEOPLE_RE = re.compile(
    r"\b(?:performers?|singers?|bartenders?|servers?|attendants?|bystanders?|pedestrians?|"
    r"security\s+(?:guards?|staff|officers?|personnel)|"
    r"two\s+figures?|"
    r"(?:a\s+|the\s+)?(?:man|woman|girl|boy|person|couple|he|she)\s+"
    r"(?:stands?|sits?|walks?|looks?|gazes?|stares?|dances?|sings?))\b",
    re.IGNORECASE,
)
_BROLL_TIGHT_FIGURE_RE = re.compile(
    r"\b(?:figures?|silhouettes?|humans?|persons?|angels?|man|woman|girl|boy|couple)\b",
    re.IGNORECASE,
)
_PLURAL_PEOPLE_CUE = (
    r"they|their|them|themselves|each\s+other|one\s+another|"
    r"bandmates?|roommates?|teammates?|co-stars?|"
    r"everyone|all\s+of\s+them|"
    r"the\s+(?:two|three|four|five)\s+of\s+them|the\s+others|"
    r"(?:two|three|four|five)[\s-]+shot|"
    # ``all three lean`` (plural verb) is people; ``all three candles`` (plural noun) is not.
    r"(?:all|the\s+other)\s+(?:two|three|four|five)\b(?!\s+[a-z]+s\b)"
)
# Cues that only ever refer to people; safe for empty-scene detection without cast context.
_PLURAL_PEOPLE_CUE_RE = re.compile(rf"\b(?:{_PLURAL_PEOPLE_CUE})\b", re.IGNORECASE)
# Broader cues (``together``, ``side by side``, ``all three``) that can also describe objects;
# only meaningful when the LLM already listed the cast members for the shot.
_PLURAL_CAST_CUE_RE = re.compile(
    rf"\b(?:{_PLURAL_PEOPLE_CUE}|"
    r"both|together|unison|harmony|side[\s-]+by[\s-]+side|flanking|flanked\s+by|"
    r"duet|trio|quartet|quintet|ensemble|group|band|crew|"
    r"all\s+(?:two|three|four|five)|the\s+other\s+(?:two|three|four)"
    r")\b",
    re.IGNORECASE,
)
_POSSESSIVE_BODY_PART_WORDS = frozenset(
    {
        "hand",
        "hands",
        "finger",
        "fingers",
        "arm",
        "arms",
        "shoulder",
        "shoulders",
        "face",
        "eyes",
        "eye",
        "lips",
        "mouth",
        "hair",
        "head",
        "neck",
        "back",
        "cheek",
        "profile",
        "silhouette",
        "figure",
        "body",
        "gaze",
    }
)
_POSSESSIVE_OWNER_RE = re.compile(
    r"\b[A-Za-z]+['\u2019]s\s+((?:[A-Za-z]+(?:-[A-Za-z]+)?\s+){0,2}[A-Za-z]+(?:-[A-Za-z]+)?)"
)


def _strip_possessive_object_owners(text: str) -> str:
    """Drop possessive owners of inanimate objects (``the driver's seat`` -> ``the seat``) so
    empty-scene checks do not read them as people; body-part possessives
    (``the stranger's hand``) are kept because they place a person in frame.
    """

    def _replace(match: re.Match[str]) -> str:
        tail = match.group(1)
        if any(w.casefold() in _POSSESSIVE_BODY_PART_WORDS for w in re.split(r"[\s-]+", tail)):
            return match.group(0)
        return tail

    return _POSSESSIVE_OWNER_RE.sub(_replace, text)


def _broll_mentions_people(
    prompt_text: str,
    characters: dict[str, Character] | None = None,
    *,
    framing: Framing | None = None,
) -> bool:
    """True when a b-roll still prompt puts people, dancers, or named characters in frame."""
    cleaned = _NEGATED_PEOPLE_RE.sub("", prompt_text.strip())
    if not cleaned:
        return False
    if characters and (
        _characters_in_text(cleaned, characters, proper_noun_only=True)
        or _descriptive_role_mentions(cleaned, characters)
    ):
        return True
    subject_text = _ANONYMOUS_POSSESSIVE_DETAIL_RE.sub("", _INANIMATE_FIGURE_RE.sub("", cleaned))
    if _BROLL_PEOPLE_RE.search(subject_text):
        return True
    return bool(
        framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
        and _BROLL_TIGHT_FIGURE_RE.search(subject_text)
    )


def _is_empty_scene_prompt(
    prompt_text: str, characters: dict[str, Character] | None = None
) -> bool:
    """True when ``prompt_text`` describes an empty setting/object with no performer in frame."""
    cleaned = prompt_text.strip()
    if not cleaned:
        return False
    if _EMPTY_SCENE_EXPLICIT_RE.search(cleaned):
        return True
    if len(cleaned.split()) < 6:
        return False
    if characters and (
        _characters_in_text(cleaned, characters) or _descriptive_role_mentions(cleaned, characters)
    ):
        return False
    positive_text = _strip_possessive_object_owners(_strip_negated_cast_phrases(cleaned))
    return not bool(
        _PERFORMER_CUE_RE.search(positive_text)
        or _OCCUPIED_VENUE_CUE_RE.search(positive_text)
        or _PLURAL_PEOPLE_CUE_RE.search(positive_text)
    )


def is_empty_unoccupied_scene(
    still_prompt: str,
    motion_prompt: str = "",
    characters: dict[str, Character] | None = None,
) -> bool:
    """True when prompts explicitly depict an empty/unoccupied space with no human subject."""
    raw_still = (still_prompt or "").strip()
    raw_motion = (motion_prompt or "").strip()
    if not raw_still and not raw_motion:
        return False
    if not (_EMPTY_ENV_CUE_RE.search(raw_still) or _EMPTY_ENV_CUE_RE.search(raw_motion)):
        return False
    for text in (raw_still, raw_motion):
        if not text:
            continue
        cleaned = _INANIMATE_FIGURE_RE.sub("", _NEGATED_PEOPLE_RE.sub("", text)).strip()
        if not cleaned:
            continue
        if characters and (
            _characters_in_text(cleaned, characters)
            or _descriptive_role_mentions(cleaned, characters)
        ):
            return False
        cue_text = _strip_possessive_object_owners(cleaned)
        if (
            _PERFORMER_CUE_RE.search(cue_text)
            or _OCCUPIED_VENUE_CUE_RE.search(cue_text)
            or _BROLL_PEOPLE_RE.search(cue_text)
        ):
            return False
    return True


_LEAD_VOCALIST_ROLE_RE = re.compile(
    r"\b(?:lead\s+(?:vocal(?:ist)?|singer)|primary\s+(?:vocal(?:ist)?|singer|performer)"
    r"|main\s+(?:vocal(?:ist)?|singer)|solo\s+(?:vocal(?:ist)?|singer)|vocalist|singer)\b",
    flags=re.IGNORECASE,
)


def _appearance_token_overlap(a: str, b: str) -> float:
    tokens_a = set(re.findall(r"[a-z0-9]+", a.casefold()))
    tokens_b = set(re.findall(r"[a-z0-9]+", b.casefold()))
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _order_characters_primary_first(
    characters: dict[str, Character],
    *,
    bible_appearance: str = "",
    analysis: Analysis | None = None,
    solo_vocals: bool = False,
) -> dict[str, Character]:
    """Ensure the primary/lead vocalist is first in ``characters``."""
    if len(characters) <= 1:
        return characters
    keys = list(characters.keys())
    first_id = keys[0]
    best_id: str | None = None

    cleaned_bible_app = bible_appearance.strip()
    if cleaned_bible_app:
        scores = {
            cid: _appearance_token_overlap(cleaned_bible_app, char.appearance)
            for cid, char in characters.items()
        }
        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        top_id, top_score = ranked[0]
        runner_up_score = ranked[1][1] if len(ranked) > 1 else 0.0
        if (
            top_id != first_id
            and top_score >= 0.50
            and (top_score - scores[first_id]) >= 0.15
            and (top_score - runner_up_score) >= 0.10
        ):
            best_id = top_id

    if best_id is None:
        first_char = characters[first_id]
        if not _LEAD_VOCALIST_ROLE_RE.search(f"{first_id.replace('_', ' ')} {first_char.name}"):
            role_matches = [
                cid
                for cid in keys[1:]
                if _LEAD_VOCALIST_ROLE_RE.search(f"{cid.replace('_', ' ')} {characters[cid].name}")
            ]
            if len(role_matches) == 1:
                best_id = role_matches[0]

    if best_id is None and solo_vocals and analysis is not None:
        reg_summary = describe_vocal_register(analysis.vocal_turns) or ""
        want_rank = (
            -1
            if reg_summary.startswith("low male vocal register")
            else (1 if reg_summary.startswith("high female vocal register") else 0)
        )
        if want_rank != 0 and _register_rank(characters[first_id]) == -want_rank:
            reg_matches = [cid for cid in keys[1:] if _register_rank(characters[cid]) == want_rank]
            if len(reg_matches) == 1:
                best_id = reg_matches[0]

    if best_id is None or best_id == first_id:
        return characters
    reordered: dict[str, Character] = {best_id: characters[best_id]}
    for cid, char in characters.items():
        if cid != best_id:
            reordered[cid] = char
    return reordered


def _is_solo_vocal_track(
    config: ProjectConfig,
    analysis: Analysis | None,
    *,
    lyrics_text: str = "",
    style_text: str = "",
) -> bool:
    """True when singing shots should stay locked to a single primary vocalist."""
    if config.planning.vocals == "solo":
        return True
    if config.planning.vocals != "auto" or analysis is None:
        return False
    if has_multiple_section_singers(analysis, lyrics_text):
        return False
    profile = (
        tuning_mod.profile_track(
            lyrics_text=lyrics_text,
            style_text=style_text,
            title_hint=config.title,
            analysis=analysis,
        )
        if (lyrics_text.strip() or style_text.strip())
        else analysis.track_profile
    )
    if profile is not None:
        return profile.vocal_mode == "solo"
    solo_voices = {t.voice for t in analysis.vocal_turns if t.voice != BOTH_VOICES}
    return len(solo_voices) == 1


_SINGER_ROLE_RE = re.compile(
    r"\b(?:lead\s+(?:vocal(?:ist)?|singer|performer)|"
    r"co[\s-]*(?:lead|singer|vocal(?:ist)?)|"
    r"(?:primary|main|solo|backing|harmony|featured)\s+(?:vocal(?:ist)?|singer)|"
    r"vocal(?:ist)?|singer|soloist|duet|harmonist|chorister|crooner|"
    r"rapper|emcee|frontman|frontwoman|soprano|mezzo|alto|tenor|baritone|bass)\b",
    flags=re.IGNORECASE,
)
_EXPLICIT_NON_SINGING_RE = re.compile(
    r"\b(?:non[\s-]*singing|not\s+singing|does\s+not\s+sing|doesn't\s+sing|"
    r"silent\s+(?:character|figure|role|witness|observer|companion|partner)|"
    r"mute\s+(?:character|figure|role)|cameo)\b",
    flags=re.IGNORECASE,
)
_SUPPORTING_ARCHETYPE_RE = re.compile(
    r"\b(?:supporting(?:\s+(?:character|role|figure|actor))?|story[\s_]+partner|"
    r"antagonist|bystander|passerby|spectator|witness|onlooker|extra|"
    r"priest|cleric|pastor|minister|monk|nun|chaplain|deacon|bishop|"
    r"bartender|waiter|waitress|clerk|attendant|guard|officer|detective|inspector|"
    r"judge|doctor|nurse|driver|chauffeur|shopkeeper|merchant|villager|"
    r"creature|monster|ghost)\b",
    flags=re.IGNORECASE,
)


def _register_rank(char: Character) -> int:
    text = f"{char.name} {char.appearance}"
    low = len(_LOW_REGISTER_RE.findall(text))
    high = len(_HIGH_REGISTER_RE.findall(text))
    return -1 if low > high else (1 if high > low else 0)


def _character_singer_tier(
    cid: str,
    char: Character,
    *,
    lyric_named: set[str] | None = None,
) -> int:
    """Rank character singer likelihood: 2=singer, 1=principal, 0=supporting, -1=silent."""
    role_text = f"{cid.replace('_', ' ')} {char.name} {char.appearance}".strip()
    if _EXPLICIT_NON_SINGING_RE.search(role_text):
        return -1
    if (lyric_named and cid in lyric_named) or _SINGER_ROLE_RE.search(role_text):
        return 2
    if _SUPPORTING_ARCHETYPE_RE.search(role_text):
        return 0
    return 1


def _voice_f0_polarity(
    f0: float | None,
    all_positive_f0s: Sequence[float],
) -> int:
    """Classify a voice's acoustic F0 into low (-1), mid/unknown (0), or high (+1) polarity."""
    if f0 is None or f0 <= 0.0:
        return 0
    if f0 < 175.0:
        return -1
    if f0 >= 235.0:
        return 1
    if len(all_positive_f0s) >= 2:
        lo, hi = min(all_positive_f0s), max(all_positive_f0s)
        if hi - lo >= 30.0:
            midpoint = 0.5 * (lo + hi)
            return -1 if f0 < midpoint else 1
    return 0


def _map_voices_to_characters(analysis: Analysis, manifest: Manifest) -> dict[str, str]:
    """Map diarized solo voice ids ('voice_1', 'voice_2') to ``manifest.characters`` ids.

    1. Honor explicit lyric-section speaker-tag overlaps first.
    2. For remaining voices and cast, prioritize singing/principal roles over non-singing
       supporting/cameo characters (unless no singer remains) and match diarized F0 polarity
       to character vocal register rather than blindly zipping ascending by register.
    """
    if not analysis.vocal_turns or len(manifest.characters) < 2:
        return {}
    voice_f0: dict[str, list[float]] = {}
    for turn in analysis.vocal_turns:
        if turn.voice == BOTH_VOICES:
            continue
        if (
            turn.median_f0_hz is not None
            and math.isfinite(turn.median_f0_hz)
            and turn.median_f0_hz > 0.0
        ):
            voice_f0.setdefault(turn.voice, []).append(turn.median_f0_hz)
        else:
            voice_f0.setdefault(turn.voice, [])
    if not voice_f0:
        return {}
    voice_med_f0: dict[str, float | None] = {
        v: (statistics.median(vals) if vals else None) for v, vals in voice_f0.items()
    }
    ordered_voices = sorted(
        voice_f0,
        key=lambda v: (voice_med_f0[v] is None, voice_med_f0[v] or 0.0, v),
    )

    overlaps: dict[tuple[str, str], float] = {}
    lyric_named_chars: set[str] = set()
    for line in analysis.lyric_lines:
        if not line.section:
            continue
        named = _characters_in_text(line.section, manifest.characters)
        lyric_named_chars.update(named)
        if line.start is None or line.end is None or len(named) != 1:
            continue
        cid = named[0]
        for turn in analysis.vocal_turns:
            if turn.voice == BOTH_VOICES:
                continue
            shared = turn.overlap(line.start, line.end)
            if shared > 0:
                overlaps[(turn.voice, cid)] = overlaps.get((turn.voice, cid), 0.0) + shared

    mapping: dict[str, str] = {}
    used_chars: set[str] = set()
    for (voice, cid), seconds in sorted(overlaps.items(), key=lambda item: item[1], reverse=True):
        if seconds >= 0.1 and voice not in mapping and cid not in used_chars:
            mapping[voice] = cid
            used_chars.add(cid)

    if len(voice_f0) < 2:
        return mapping

    remaining_voices = [v for v in ordered_voices if v not in mapping]
    remaining_chars = [
        (idx, cid, char)
        for idx, (cid, char) in enumerate(manifest.characters.items())
        if cid not in used_chars
    ]
    if not remaining_voices or not remaining_chars:
        return mapping

    all_positive_f0s = [f0 for f0 in voice_med_f0.values() if f0 is not None and f0 > 0.0]
    rem_pos_f0s = [f0 for v in remaining_voices if (f0 := voice_med_f0[v]) is not None]
    distinct_rem_f0 = (
        len(rem_pos_f0s) == len(remaining_voices)
        and len(rem_pos_f0s) >= 2
        and (max(rem_pos_f0s) - min(rem_pos_f0s)) >= 15.0
    )
    voice_rel_dir: dict[str, float] = {}
    if distinct_rem_f0:
        n_v = len(remaining_voices)
        for pos, v in enumerate(remaining_voices):
            voice_rel_dir[v] = -1.0 + (2.0 * pos / (n_v - 1))
    else:
        for v in remaining_voices:
            voice_rel_dir[v] = 0.0

    total_chars = len(manifest.characters)
    char_meta = {
        cid: (
            _character_singer_tier(cid, char, lyric_named=lyric_named_chars),
            _register_rank(char),
            idx,
        )
        for idx, cid, char in remaining_chars
    }
    pool = sorted(
        remaining_chars,
        key=lambda item: (-char_meta[item[1]][0], item[2].name == "", item[0]),
    )[: max(len(remaining_voices) + 3, 7)]

    def _pair_score(voice: str, cid: str) -> float:
        tier, c_reg, c_idx = char_meta[cid]
        v_pol = _voice_f0_polarity(voice_med_f0[voice], all_positive_f0s)
        score = tier * 100.0
        if v_pol != 0:
            if c_reg != 0:
                score += 25.0 if v_pol == c_reg else -25.0
            else:
                score += 2.0
        score += voice_rel_dir[voice] * c_reg * 5.0
        score += (total_chars - c_idx) * 0.05
        return score

    k = min(len(remaining_voices), len(pool))
    if k <= 4 and len(pool) <= 8:
        best_perm: tuple[int, ...] | None = None
        best_total = float("-inf")
        for perm in itertools.permutations(range(len(pool)), k):
            total = sum(
                _pair_score(remaining_voices[v_i], pool[p_i][1]) for v_i, p_i in enumerate(perm)
            )
            if total > best_total:
                best_total = total
                best_perm = perm
        if best_perm is not None:
            for v_i, p_i in enumerate(best_perm):
                mapping[remaining_voices[v_i]] = pool[p_i][1]
        return mapping

    candidates = sorted(
        ((_pair_score(v, cid), v, cid) for v in remaining_voices for _, cid, _ in pool),
        key=lambda item: item[0],
        reverse=True,
    )
    assigned_chars: set[str] = set()
    for _score, v, cid in candidates:
        if v in mapping or cid in assigned_chars:
            continue
        mapping[v] = cid
        assigned_chars.add(cid)
        if len(assigned_chars) >= k:
            break
    return mapping


_TOGETHER_PROMPT_RE = re.compile(
    r"\b(?:sing(?:ing)?\s+together|both\s+sing(?:ing)?|in\s+unison|in\s+harmony)\b",
    flags=re.IGNORECASE,
)


def _duet_character_ids(
    characters: dict[str, Character], voice_map: dict[str, str] | None = None
) -> list[str]:
    """Primary pair/group of singing character ids for ensemble ('both') sections."""
    if voice_map:
        mapped = [cid for cid in characters if cid in set(voice_map.values())]
        if len(mapped) >= 2:
            return mapped
    return list(characters.keys())


def _resolve_designator_cue(
    cue_key: str,
    characters: dict[str, Character],
    voice_map: dict[str, str] | None = None,
) -> str | None:
    """Resolve generic performer cues ('singer 1', 'male', 'female') to a character id."""
    parts = cue_key.split()
    if len(parts) == 2 and parts[1].isdigit():
        idx = int(parts[1])
        voice_key = f"voice_{idx}"
        if voice_map and voice_key in voice_map:
            return voice_map[voice_key]
        ordered = sorted(
            characters,
            key=lambda cid: (
                -_character_singer_tier(cid, characters[cid]),
                _register_rank(characters[cid]),
            ),
        )
        if 1 <= idx <= len(ordered):
            return ordered[idx - 1]
    want_rank = (
        -1 if _LOW_REGISTER_RE.search(cue_key) else (1 if _HIGH_REGISTER_RE.search(cue_key) else 0)
    )
    if want_rank != 0:
        matches = [
            cid
            for cid, char in characters.items()
            if _register_rank(char) == want_rank and _character_singer_tier(cid, char) >= 1
        ]
        if not matches:
            matches = [cid for cid, char in characters.items() if _register_rank(char) == want_rank]
        if len(matches) == 1:
            return matches[0]
    return None


def _section_named_singers(label: str, characters: dict[str, Character]) -> list[str]:
    """Characters named as singers by a section label, ignoring its performance notes.

    Consumes comma-separated multi-singer lists ("Final Chorus: Aria, Bram and Claire" or
    "Chorus: Aria, Bram, and Claire") while stopping at trailing stage directions
    ("Bridge: the Winder, turning gently to Ned"). Falls back to the label minus those notes
    when the cue names nobody ("Ned's Verse: softly").
    """
    cue, _ = section_cue(label)
    if not cue:
        return []
    segments = [seg.strip() for seg in cue.split(",")]
    head_parts: list[str] = [segments[0]] if segments else []
    for seg in segments[1:]:
        if not seg:
            continue
        sub_parts = split_singer_list_parts(seg)
        if not sub_parts:
            break
        seg_ok = True
        for part in sub_parts:
            part_chars = _characters_in_text(part, characters)
            if not part_chars:
                seg_ok = False
                break
            part_tokens = set(_alnum_tokens(part))
            matched_tokens: set[str] = set()
            for cid in part_chars:
                matched_tokens.update(_alnum_tokens(characters[cid].name))
                matched_tokens.update(_alnum_tokens(cid))
            if not part_tokens or not (part_tokens <= matched_tokens):
                seg_ok = False
                break
        if seg_ok:
            head_parts.append(seg)
        else:
            break
    head_text = ", ".join(head_parts)
    named = _characters_in_text(head_text, characters)
    if named:
        return named
    notes = ", ".join(segments[len(head_parts) :]).strip()
    return _characters_in_text(label.replace(notes, "") if notes else label, characters)


def _section_is_explicit_tag(label: str | None) -> bool:
    """True when ``label`` is an explicit speaker tag ("Verse 1: Ned", "[Chorus: Ned]")."""
    if not label:
        return False
    _, explicit = section_cue(label)
    return explicit


# Two-person ensemble cues are recognised by a single pairing word anywhere in the cue head
# ("Both Voices", "Duet - Soft", "Beide"); every other ensemble cue that ``section_singers``
# resolves to the whole cast ("Full Band Unison", "All Members") is a full-cast cue. Phrases are
# composed from words rather than enumerated, so new header spellings need no new entries.
_TWO_PERSON_ENSEMBLE_WORDS = frozenset(
    {
        "duet",
        "dueto",
        "duo",
        "dúo",
        "both",
        "ambos",
        "beide",
        "оба",
        "дуэт",
        "二人",
        "ふたり",
        "듀엣",
    }
)
_TWO_PERSON_ENSEMBLE_PHRASES = frozenset({"tous les deux"})
_FINALE_SECTION_TOKENS = frozenset(
    {
        "finale",
        "final",
        "last",
        "closing",
        "climax",
        "grand",
        "最終",
        "ラスト",
        "마지막",
    }
)
_SOLO_VERSE_SECTION_TOKENS = frozenset(
    {
        "verse",
        "pre",
        "prechorus",
        "rap",
        "strophe",
        "couplet",
        "verso",
        "куплет",
        "벌스",
        "절",
        "aメロ",
        "bメロ",
    }
)


def _alnum_tokens(text: str | None) -> list[str]:
    if not text:
        return []
    return "".join(ch if ch.isalnum() else " " for ch in text.casefold()).split()


def _ensemble_cue_head_tokens(section: str | None) -> list[str] | None:
    """Cue-head tokens of an ensemble section header, or ``None`` when it is not an ensemble."""
    if not section or section_singers(section) is not None:
        return None
    cue, _ = section_cue(section)
    return _alnum_tokens(cue.split(",", 1)[0].strip())


def _is_two_person_ensemble_cue(section: str | None) -> bool:
    """True when ``section`` explicitly cues a 2-person duet/both pairing."""
    tokens = _ensemble_cue_head_tokens(section)
    if not tokens:
        return False
    return any(tok in _TWO_PERSON_ENSEMBLE_WORDS for tok in tokens) or (
        " ".join(tokens) in _TWO_PERSON_ENSEMBLE_PHRASES
    )


def _is_full_cast_ensemble_cue(section: str | None) -> bool:
    """True when ``section`` explicitly cues full-cast/unison singing (not a 2-person duet)."""
    tokens = _ensemble_cue_head_tokens(section)
    return bool(tokens) and not _is_two_person_ensemble_cue(section)


def _is_unison_finale_section(section: str | None) -> bool:
    """True when ``section`` is a finale/final-chorus header with a full-cast/unison vocal cue."""
    if not _is_full_cast_ensemble_cue(section):
        return False
    tokens = _alnum_tokens(section)
    if not tokens:
        return False
    if any(tok in _FINALE_SECTION_TOKENS for tok in tokens):
        return True
    return "outro" in tokens and _is_hook_section(section)


def _is_solo_verse_section(section: str | None) -> bool:
    """True when ``section`` labels a verse/pre-chorus/rap section (excluding hooks/finales)."""
    if not section or _is_hook_section(section):
        return False
    head = section.split(":", 1)[0]
    tokens = _alnum_tokens(head)
    return any(tok in _SOLO_VERSE_SECTION_TOKENS for tok in tokens)


_has_safe_silent_listener_staging = has_safe_silent_listener_staging


def _guard_crowded_ots_framing(shot: Shot, manifest: Manifest) -> str | None:
    """Clear over-the-shoulder framing on 3+ person shots to prevent foreground cast cloning."""
    if (
        not shot.type.shows_singer
        or shot.user_locked_type
        or (shot.raw_override is not None and shot.raw_override.bypass_structured_render)
    ):
        return None
    visible = manifest.visible_characters(shot)
    if len(visible) < 3:
        return None
    has_ots_shoulder = bool(shot.ots_shoulder)
    has_spec_ots = (
        shot.spec is not None and shot.spec.camera_angle is CameraAnglePreset.OVER_THE_SHOULDER
    )
    angle_low = (shot.camera_angle or "").casefold()
    has_angle_ots = any(
        tok in angle_low for tok in ("over-the-shoulder", "over the shoulder", "over_the_shoulder")
    )
    if not (has_ots_shoulder or has_spec_ots or has_angle_ots):
        return None
    shot.ots_shoulder = ""
    if has_spec_ots:
        update_shot_spec(shot, camera_angle=CameraAnglePreset.EYE_LEVEL)
    if has_angle_ots:
        shot.camera_angle = "eye_level"
    return (
        f"{shot.id}: cleared over-the-shoulder framing on {len(visible)}-person shot to prevent "
        "foreground cast cloning"
    )


def _section_singers_for_shot(
    shot: Shot,
    characters: dict[str, Character],
    voice_map: dict[str, str] | None = None,
) -> list[str]:
    """Character ids indicated by ``shot.section`` (1 for solo, 2+ for ensemble/both, 0 if none)."""
    if not shot.section or not characters:
        return []
    cue, _ = section_cue(shot.section)
    if not cue:
        return []
    cues = section_singers(shot.section)
    if cues is None:
        if _is_full_cast_ensemble_cue(shot.section):
            return list(characters.keys())[:MAX_SIMULTANEOUS_MEMBERS]
        return _duet_character_ids(characters, voice_map)
    named = _section_named_singers(shot.section, characters)
    if named:
        return named
    resolved: list[str] = []
    for cue in sorted(cues):
        cid = _resolve_designator_cue(cue, characters, voice_map)
        if cid and cid not in resolved:
            resolved.append(cid)
    return resolved


def resolve_section_vocalists(
    shot: Shot,
    characters: dict[str, Character],
    voice_map: dict[str, str] | None = None,
) -> list[str]:
    """Deterministically resolve section-header vocalists for ``shot`` (capped at cast limit)."""
    return _section_singers_for_shot(shot, characters, voice_map)[:MAX_SIMULTANEOUS_MEMBERS]


def _shot_voice_dominance(shot: Shot, analysis: Analysis) -> tuple[str | None, float, float]:
    """Return ``(dominant_voice, share_of_voiced_time, dominant_seconds)`` inside ``shot``."""
    totals = voice_activity_in_span(analysis.vocal_turns, shot.start, shot.end)
    if not totals:
        return None, 0.0, 0.0
    best_voice, best_sec = max(totals.items(), key=lambda pair: pair[1])
    total_sec = sum(totals.values())
    return best_voice, (best_sec / total_sec if total_sec > 0 else 0.0), best_sec


def _resolve_shot_singers(
    shot: Shot,
    analysis: Analysis | None,
    characters: dict[str, Character],
    voice_map: dict[str, str] | None = None,
    *,
    solo_vocals: bool = False,
) -> list[str]:
    """Resolve active singing character ids for ``shot`` (1 = solo, 2+ = singing together)."""
    if not characters:
        return []
    if solo_vocals:
        return [next(iter(characters))] if shot.type is ShotType.LIPSYNC else []
    sec_singers = _section_singers_for_shot(shot, characters, voice_map)
    if analysis is None or not analysis.vocal_turns:
        return sec_singers
    best_voice, share, seconds = _shot_voice_dominance(shot, analysis)
    if best_voice is None or seconds < 0.15:
        return sec_singers
    if best_voice == BOTH_VOICES and len(characters) >= 2:
        solo_voices = {t.voice for t in analysis.vocal_turns if t.voice != BOTH_VOICES}
        # When diarization found only a single solo voice across the whole track (no voice_2)
        # and neither section tags nor voice_map indicate a second vocalist, "both" reflects
        # layered backing harmonies or double-tracking on a solo singer—never draft a
        # non-singing cast member into shot.singers.
        has_second_singer = (
            len(sec_singers) >= 2
            or len(solo_voices) >= 2
            or len(solo_voices) == 0
            or (voice_map is not None and len(set(voice_map.values())) >= 2)
        )
        if not has_second_singer:
            if sec_singers:
                return sec_singers
            if voice_map:
                only_voice = next(iter(solo_voices))
                if only_voice in voice_map:
                    return [voice_map[only_voice]]
            return [next(iter(characters))] if shot.type is ShotType.LIPSYNC else []
        together = (
            sec_singers if len(sec_singers) >= 2 else _duet_character_ids(characters, voice_map)
        )
        if not sec_singers and share >= 0.55 and seconds >= 0.20:
            return together
        if len(sec_singers) >= 2:
            return together
        # An explicit speaker tag naming one singer outranks the diarizer: harmonies, a humming
        # choir or reverb tails read as "both" and would put a silent listener in shot.singers.
        if (
            len(sec_singers) == 1
            and share >= 0.75
            and seconds >= 0.30
            and not _section_is_explicit_tag(shot.section)
        ):
            return together
    if voice_map and best_voice in voice_map:
        acoustic_char = voice_map[best_voice]
        if not sec_singers and share >= 0.70:
            return [acoustic_char]
        if (
            len(sec_singers) >= 2
            and share >= 0.85
            and seconds >= 0.25
            and len(sec_singers) < 3
            and not _is_full_cast_ensemble_cue(shot.section)
            and not (
                analysis.polyphonic_windows
                and _shot_polyphony_metrics(shot, analysis, analysis.polyphonic_windows)[3]
            )
        ):
            return [acoustic_char]
        if len(sec_singers) == 1 and share >= 0.85:
            return [acoustic_char]
    return sec_singers


def resolve_shot_singers(
    shot: Shot,
    analysis: Analysis | None,
    characters: dict[str, Character],
    voice_map: dict[str, str] | None = None,
    *,
    solo_vocals: bool = False,
) -> list[str]:
    """Public deterministic vocalist resolver combining section headers and vocal turns."""
    return _resolve_shot_singers(
        shot,
        analysis,
        characters,
        voice_map,
        solo_vocals=solo_vocals,
    )[:MAX_SIMULTANEOUS_MEMBERS]


def _manifest_active_cast_ids(manifest: Manifest) -> list[str]:
    """Ordered canonical cast ids active across ``manifest`` (capped at cast limit)."""
    if not manifest.characters:
        return []
    ordered: list[str] = []
    seen: set[str] = set()
    for shot in manifest.shots:
        if not shot.type.shows_singer:
            continue
        singer_ids = shot.singers if shot.type is ShotType.LIPSYNC else ()
        for raw_cid in (
            *singer_ids,
            *shot.characters,
            *([shot.character] if shot.character else []),
        ):
            cid = manifest.resolve_character_id(raw_cid)
            if cid and cid not in seen:
                seen.add(cid)
                ordered.append(cid)
    for cid in manifest.characters:
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered[:MAX_SIMULTANEOUS_MEMBERS]


def validate_manifest_vocalists(
    manifest: Manifest,
    *,
    analysis: Analysis | None = None,
    voice_map: dict[str, str] | None = None,
    solo_vocals: bool = False,
) -> list[str]:
    """Deterministically sync ``shot.singers``, solo-verse framing, and unison finale lineups.

    Enforces four invariants after planning without requiring an LLM:
    1. Non-``LIPSYNC`` shots carry ``singers=[]``.
    2. Solo-section ``LIPSYNC`` shots bind ``shot.singers``, ``shot.character``, and leading
       ``shot.characters`` to the declared vocalist; solo-verse multi-character shots without
       back/profile-listener staging are steered to single-performer or side-profile-listener
       framing to avoid multi-face lip-sync spillover.
    3. Unison/ensemble ``LIPSYNC`` shots (and unison finales with full active cast) expand
       ``shot.singers`` and ``shot.characters`` to include every declared active vocalist (widening
       ``close_up`` to ``medium_close`` when 2+ singers appear).
    4. User-locked shots (``user_locked_type``), user-owned raw prompts, and unlabeled/instrumental
       sections are respected without fabricating section attribution.
    """
    notes: list[str] = []
    for shot in manifest.shots:
        if shot.type is not ShotType.LIPSYNC and shot.singers:
            shot.singers = []
            notes.append(f"{shot.id}: cleared stale singers on {shot.type.value}")
        ots_note = _guard_crowded_ots_framing(shot, manifest)
        if ots_note:
            notes.append(ots_note)

    if not manifest.characters:
        return notes

    if len(manifest.characters) == 1:
        sole_id = next(iter(manifest.characters))
        for shot in manifest.shots:
            if shot.type is not ShotType.LIPSYNC:
                continue
            if shot.singers != [sole_id]:
                shot.singers = [sole_id]
                notes.append(f"{shot.id}: bound single-cast lipsync singers to [{sole_id}]")
        return notes

    active_cast = _manifest_active_cast_ids(manifest)
    for shot in manifest.shots:
        if shot.type is not ShotType.LIPSYNC:
            continue

        # Canonicalize any existing characters/singers against the manifest roster.
        canon_chars: list[str] = []
        for raw_cid in shot.characters:
            cid = manifest.resolve_character_id(raw_cid)
            if cid and cid not in canon_chars:
                canon_chars.append(cid)
        if not canon_chars and shot.character:
            lead = manifest.resolve_character_id(shot.character)
            if lead:
                canon_chars = [lead]
        canon_singers: list[str] = []
        for raw_cid in shot.singers:
            cid = manifest.resolve_character_id(raw_cid)
            if cid and cid not in canon_singers:
                canon_singers.append(cid)

        resolved = resolve_shot_singers(
            shot,
            analysis,
            manifest.characters,
            voice_map,
            solo_vocals=solo_vocals,
        )
        is_finale_unison = (
            not solo_vocals
            and _is_unison_finale_section(shot.section)
            and (len(resolved) >= 2 or section_singers(shot.section) is None)
        )
        if is_finale_unison:
            target_ensemble: list[str] = []
            for cid in (*active_cast, *resolved):
                if cid in manifest.characters and cid not in target_ensemble:
                    target_ensemble.append(cid)
            resolved = target_ensemble[:MAX_SIMULTANEOUS_MEMBERS]

        # Respect creator-locked shot types: never drop locked cast or overwrite valid explicit
        # singers, only sanitize unknown IDs and populate empty singers within locked cast.
        if shot.user_locked_type:
            next_locked_chars = canon_chars[:MAX_SIMULTANEOUS_MEMBERS]
            allowed_locked = set(next_locked_chars)
            valid_locked_singers = [cid for cid in canon_singers if cid in allowed_locked]
            if valid_locked_singers:
                next_locked_singers = valid_locked_singers[:MAX_SIMULTANEOUS_MEMBERS]
            elif not next_locked_chars:
                next_locked_singers = []
            elif resolved:
                in_frame = [cid for cid in resolved if cid in allowed_locked]
                next_locked_singers = in_frame if in_frame else [next_locked_chars[0]]
            else:
                lead = manifest.resolve_character_id(shot.character)
                next_locked_singers = (
                    [lead] if lead and lead in allowed_locked else [next_locked_chars[0]]
                )
            if shot.characters != next_locked_chars or shot.singers != next_locked_singers:
                notes.append(
                    f"{shot.id}: sanitized user-locked cast={next_locked_chars} "
                    f"singers={next_locked_singers}"
                )
            shot.characters = next_locked_chars
            shot.singers = next_locked_singers
            continue

        # Unlabeled or instrumental section with no declared/acoustic vocalist: preserve cast
        # without fabricating section attribution, only keeping singers consistent with cast.
        if not resolved:
            next_unlabeled_chars = canon_chars[:MAX_SIMULTANEOUS_MEMBERS]
            allowed = set(next_unlabeled_chars)
            filtered_singers = [cid for cid in canon_singers if cid in allowed]
            if filtered_singers:
                next_unlabeled_singers = filtered_singers[:MAX_SIMULTANEOUS_MEMBERS]
            elif next_unlabeled_chars:
                scene_text = (
                    shot.spec.still_scene
                    if shot.spec is not None and shot.spec.still_scene
                    else shot.still_prompt
                )
                motion_text = (
                    shot.spec.motion_action
                    if shot.spec is not None and shot.spec.motion_action
                    else shot.motion_prompt
                )
                if len(next_unlabeled_chars) >= 2 and _TOGETHER_PROMPT_RE.search(
                    f"{scene_text} {motion_text}"
                ):
                    next_unlabeled_singers = list(next_unlabeled_chars)
                else:
                    lead = manifest.resolve_character_id(shot.character)
                    next_unlabeled_singers = (
                        [lead] if lead and lead in allowed else [next_unlabeled_chars[0]]
                    )
            else:
                next_unlabeled_singers = []
            if shot.characters != next_unlabeled_chars or shot.singers != next_unlabeled_singers:
                notes.append(
                    f"{shot.id}: synced unlabeled singers={next_unlabeled_singers} "
                    f"cast={next_unlabeled_chars}"
                )
            shot.characters = next_unlabeled_chars
            shot.singers = next_unlabeled_singers
            continue

        # Solo declared vocalist.
        if len(resolved) == 1:
            vocalist = resolved[0]
            is_user_raw = bool(
                shot.raw_override is not None and shot.raw_override.bypass_structured_render
            )
            next_chars = [vocalist, *(cid for cid in canon_chars if cid != vocalist)][
                :MAX_SIMULTANEOUS_MEMBERS
            ]
            if not is_user_raw:
                if shot.framing is Framing.CLOSE_UP and len(next_chars) > 1:
                    next_chars = [vocalist]
                    notes.append(f"{shot.id}: clamped solo close_up cast to [{vocalist}]")
                elif len(next_chars) > 1 and not has_safe_silent_listener_staging(
                    shot, silent_listener_count=len(next_chars) - 1
                ):
                    scene_text = (
                        shot.spec.still_scene
                        if shot.spec is not None and shot.spec.still_scene
                        else shot.still_prompt
                    )
                    mentioned = set(
                        _characters_in_text(
                            _strip_negated_cast_phrases(scene_text or ""),
                            manifest.characters,
                        )
                    )
                    named_listeners = [cid for cid in next_chars[1:] if cid in mentioned]
                    if not named_listeners:
                        next_chars = [vocalist]
                        notes.append(
                            f"{shot.id}: steered solo-verse lipsync to single-performer "
                            f"[{vocalist}]"
                        )
                    else:
                        next_chars = [vocalist, *named_listeners][:MAX_SIMULTANEOUS_MEMBERS]
                        listener_names = prompts.join_names(
                            [manifest.characters[cid].name or cid for cid in named_listeners]
                        )
                        vocalist_name = manifest.characters[vocalist].name or vocalist
                        suffix = sanitize_prompt_text(
                            f"{listener_names} turned in soft side profile listening silently "
                            f"while {vocalist_name} faces the camera.",
                            max_chars=0,
                        )
                        if len(suffix) > 480:
                            suffix = (
                                "Silent listener turned in soft side profile while the "
                                "vocalist faces the camera."
                            )
                        base_scene = sanitize_prompt_text(scene_text or "", max_chars=0)
                        if base_scene:
                            budget = 480 - len(suffix) - 2
                            trimmed_base = bound_prose(base_scene, budget) if budget > 0 else ""
                            if trimmed_base:
                                sep = " " if trimmed_base.endswith((".", "!", "?")) else ". "
                                updated_scene = f"{trimmed_base}{sep}{suffix}"
                            else:
                                updated_scene = suffix
                        else:
                            updated_scene = bound_prose(
                                f"{vocalist_name} faces the camera singing with "
                                f"{listener_names} turned in soft side profile listening "
                                "silently.",
                                480,
                            )
                            if "side profile" not in updated_scene.casefold():
                                updated_scene = suffix
                        updated_spec = update_shot_spec(shot, still_scene=updated_scene)
                        if updated_spec.motion_facts is not None:
                            update_shot_spec(
                                shot,
                                motion_facts=updated_spec.motion_facts.model_copy(
                                    update={
                                        "prose_hash": shot_prose_fingerprint(
                                            updated_spec.still_scene,
                                            updated_spec.motion_action,
                                        )
                                    }
                                ),
                            )
                        notes.append(
                            f"{shot.id}: steered solo-verse listener(s) {named_listeners} to "
                            "side-profile staging"
                        )

            if shot.singers != [vocalist]:
                notes.append(
                    f"{shot.id}: bound solo vocalist singers {shot.singers} -> [{vocalist}]"
                )
            shot.singers = [vocalist]
            shot.character = vocalist
            shot.characters = next_chars
            if shot.character_wardrobes:
                kept_set = set(next_chars)
                shot.character_wardrobes = {
                    cid: w for cid, w in shot.character_wardrobes.items() if cid in kept_set
                }
            solo_ots_note = _guard_crowded_ots_framing(shot, manifest)
            if solo_ots_note:
                notes.append(solo_ots_note)
            continue

        # Unison / ensemble declared vocalists (2+ singers, including unison finales).
        target_singers = resolved[:MAX_SIMULTANEOUS_MEMBERS]
        lead_id = manifest.resolve_character_id(shot.character) if shot.character else None
        if lead_id not in target_singers:
            lead_id = target_singers[0]
        ordered_singers = [lead_id, *(cid for cid in target_singers if cid != lead_id)]
        next_chars = [
            *ordered_singers,
            *(cid for cid in canon_chars if cid not in ordered_singers),
        ][:MAX_SIMULTANEOUS_MEMBERS]
        if shot.singers != ordered_singers or shot.characters != next_chars:
            notes.append(
                f"{shot.id}: synced unison lineup singers={ordered_singers} cast={next_chars}"
            )
        shot.singers = ordered_singers
        shot.character = lead_id
        shot.characters = next_chars
        if shot.character_wardrobes:
            kept_set = set(next_chars)
            shot.character_wardrobes = {
                cid: w for cid, w in shot.character_wardrobes.items() if cid in kept_set
            }
            for cid in next_chars:
                if cid not in shot.character_wardrobes and manifest.characters[cid].wardrobe:
                    shot.character_wardrobes[cid] = manifest.characters[cid].wardrobe[0].id
        if shot.framing is Framing.CLOSE_UP and len(next_chars) >= 2:
            update_shot_spec(shot, framing=Framing.MEDIUM_CLOSE)
            notes.append(f"{shot.id}: widened unison closeup to medium_close")
        ensemble_ots_note = _guard_crowded_ots_framing(shot, manifest)
        if ensemble_ots_note:
            notes.append(ensemble_ots_note)

    return notes


def _shot_singer_hint(
    shot: Shot,
    analysis: Analysis | None,
    characters: dict[str, Character],
    voice_map: dict[str, str] | None = None,
    *,
    solo_vocals: bool = False,
) -> str | None:
    """Return the solo singer id for ``shot``, or ``None`` when shared ('both') or untagged."""
    if characters:
        resolved = _resolve_shot_singers(
            shot, analysis, characters, voice_map, solo_vocals=solo_vocals
        )
        return resolved[0] if len(resolved) == 1 else None
    if analysis is None or not analysis.vocal_turns:
        return None
    best_voice, share, seconds = _shot_voice_dominance(shot, analysis)
    if best_voice is None or best_voice == BOTH_VOICES or seconds < 0.15:
        return None
    return best_voice if share >= 0.70 else None


def _merge_spans(spans: list[tuple[float, float]], gap: float = 0.02) -> list[tuple[float, float]]:
    if not spans:
        return []
    ordered = sorted((a, b) for a, b in spans if b > a)
    if not ordered:
        return []
    merged: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def _neighbor_singer_ids(manifest: Manifest, shot: Shot) -> set[str]:
    active = manifest.active_singer_ids(shot)
    if active:
        return active
    if shot.character and (resolved := manifest.resolve_character_id(shot.character)):
        return {resolved}
    return set()


def _non_singing_gaps(
    slice_start: float,
    slice_end: float,
    covered_spans: list[tuple[float, float]],
    *,
    pad: float = 0.20,
    min_gap: float = 0.25,
) -> list[tuple[float, float]]:
    """Spans inside ``[slice_start, slice_end]`` outside every padded singing span."""
    safe_min_gap = (
        max(1e-6, float(min_gap))
        if (not isinstance(min_gap, bool) and math.isfinite(min_gap))
        else 0.25
    )
    if (
        not covered_spans
        or not (math.isfinite(slice_start) and math.isfinite(slice_end))
        or slice_end - slice_start < safe_min_gap
    ):
        return []
    safe_pad = max(0.0, float(pad)) if (not isinstance(pad, bool) and math.isfinite(pad)) else 0.0
    padded = _merge_spans(
        [
            (max(0.0, a - safe_pad), b + safe_pad)
            for a, b in covered_spans
            if math.isfinite(a) and math.isfinite(b) and b > a
        ]
    )
    if not padded:
        return []
    gaps: list[tuple[float, float]] = []
    cursor = slice_start
    for a, b in padded:
        if b <= cursor:
            continue
        if a >= slice_end:
            break
        if a - cursor >= safe_min_gap:
            gaps.append((cursor, a))
        cursor = max(cursor, b)
    if slice_end - cursor >= safe_min_gap:
        gaps.append((cursor, slice_end))
    return gaps


def _populate_slice_mutes(
    manifest: Manifest,
    analysis: Analysis,
    voice_map: dict[str, str],
    *,
    solo_vocals: bool = False,
) -> None:
    """Record foreign-singer and non-singing lead-in/tail mute spans on lip-sync slices."""
    shots = manifest.shots
    multi_char = len(manifest.characters) > 1 and not solo_vocals
    vocal_spans = [(w.start, w.end) for w in analysis.vocal_windows if w.end > w.start]
    aligned_lyric_spans = [
        (ln.start, ln.end)
        for ln in analysis.lyric_lines
        if (
            ln.timing_source in ("aligned", "manual")
            and ln.start is not None
            and ln.end is not None
            and ln.end > ln.start
        )
    ]
    if aligned_lyric_spans and vocal_spans:
        aligned_lyric_spans = [
            (a, b)
            for a, b in aligned_lyric_spans
            if any(min(b, ve) > max(a, vs) for vs, ve in vocal_spans)
        ]
    singing_spans: list[tuple[float, float]] = (
        aligned_lyric_spans if aligned_lyric_spans else vocal_spans
    )
    solo_turn_voices = {t.voice for t in analysis.vocal_turns if t.voice != BOTH_VOICES}
    has_multi_voice_turns = len(solo_turn_voices) >= 2 or len(set(voice_map.values())) >= 2
    for idx, shot in enumerate(shots):
        if shot.type is not ShotType.LIPSYNC:
            shot.audio_slice.mute_spans = []
            continue
        s_start, s_end = shot.audio_slice.start, shot.audio_slice.end
        active = manifest.active_singer_ids(shot)
        is_together = len(active) >= 2
        handle_mutes: list[tuple[float, float]] = []
        body_mutes: list[tuple[float, float]] = []

        # Silence instrumental lead-in / tail / gaps inside the slice so stem bleed never drives
        # mouth movement before singing begins or after a lyric ends.
        for g_start, g_end in _non_singing_gaps(s_start, s_end, singing_spans):
            if g_start < shot.start:
                handle_mutes.append((g_start, min(g_end, shot.start)))
            if g_end > shot.end:
                handle_mutes.append((max(g_start, shot.end), g_end))
            in_s, in_e = max(g_start, shot.start), min(g_end, shot.end)
            if in_e - in_s >= 0.01:
                body_mutes.append((in_s, in_e))

        if multi_char and active:
            if idx > 0 and s_start < shot.start:
                prev_singers = _neighbor_singer_ids(manifest, shots[idx - 1])
                if prev_singers and prev_singers != active:
                    handle_mutes.append((s_start, shot.start))
            if idx + 1 < len(shots) and s_end > shot.end:
                next_singers = _neighbor_singer_ids(manifest, shots[idx + 1])
                if next_singers and next_singers != active:
                    handle_mutes.append((shot.end, s_end))

        if not solo_vocals and has_multi_voice_turns:
            own_voice = dominant_voice(analysis.vocal_turns, shot.start, shot.end)
            is_together_voice = is_together or own_voice == BOTH_VOICES
            for turn in analysis.vocal_turns:
                ov_s = max(s_start, turn.start)
                ov_e = min(s_end, turn.end)
                if ov_e - ov_s < 0.01:
                    continue
                turn_char = voice_map.get(turn.voice)
                if is_together_voice:
                    # On simultaneous duet shots, both mapped vocalists belong inside the body,
                    # while solo turns bleeding into handles from adjacent solo bars are muted
                    # (unless overlapping solo turns make the handle itself simultaneous 'both').
                    foreign_in_body = bool(
                        active and turn_char is not None and turn_char not in active
                    )
                    handle_is_both = turn.voice == BOTH_VOICES or (
                        (
                            ov_s < shot.start
                            and dominant_voice(analysis.vocal_turns, ov_s, min(ov_e, shot.start))
                            == BOTH_VOICES
                        )
                        or (
                            ov_e > shot.end
                            and dominant_voice(analysis.vocal_turns, max(ov_s, shot.end), ov_e)
                            == BOTH_VOICES
                        )
                    )
                    foreign_in_handle = foreign_in_body or not handle_is_both
                elif turn.voice == BOTH_VOICES:
                    # A solo singer belongs to 'both' inside their shot body; only mute handles.
                    foreign_in_body = False
                    foreign_in_handle = bool(active or own_voice is not None)
                else:
                    foreign_solo = (
                        turn_char is not None and bool(active) and turn_char not in active
                    ) or (not voice_map and own_voice is not None and turn.voice != own_voice)
                    foreign_in_body = foreign_solo
                    foreign_in_handle = foreign_solo

                if foreign_in_handle:
                    if ov_s < shot.start:
                        handle_mutes.append((ov_s, min(ov_e, shot.start)))
                    if ov_e > shot.end:
                        handle_mutes.append((max(ov_s, shot.end), ov_e))
                if foreign_in_body:
                    in_s, in_e = max(ov_s, shot.start), min(ov_e, shot.end)
                    if in_e - in_s >= 0.01:
                        body_mutes.append((in_s, in_e))

        merged_body = _merge_spans(body_mutes)
        muted_body_dur = sum(b - a for a, b in merged_body)
        # Never mute the entire shot body if diarization disagreed with every frame of the shot.
        keep_body = shot.duration - muted_body_dur >= 0.20
        combined = _merge_spans(handle_mutes + (merged_body if keep_body else []))
        shot.audio_slice.mute_spans = [
            TimeSpan(start=round(a, 3), end=round(b, 3)) for a, b in combined if b - a >= 0.01
        ]


_DANCE_CUE_RE = re.compile(
    r"\b(?:dance|dancing|dancer|dancers|choreograph(?:y|ed|ic)?|dance\s*break)\b",
    re.IGNORECASE,
)


def infer_shot_roles(
    shot: Shot,
    *,
    has_vocals: bool | None = None,
    has_anchors: bool = False,
) -> Shot:
    """Deterministically infer semantic image/video roles and capability flags on ``shot``."""
    shot.requires_first_last_frame |= bool(shot.end_frame_path)
    shot.requires_layout_sketch |= bool(shot.sketch_image)
    shot.requires_multi_image_ref |= len(shot.characters) > 1 or bool(shot.props)

    if shot.image_role is None:
        if shot.plate_angle == "reverse":
            shot.image_role = ImageRole.PLATE_REVERSE_EDIT
        elif shot.draft_grid_sheet:
            shot.image_role = ImageRole.DRAFT_STILL
        elif shot.sketch_image and not shot.type.shows_singer:
            shot.image_role = ImageRole.ILLUSTRATED_KEYFRAME
        elif not shot.type.shows_singer and shot.setting.strip() and shot.framing is Framing.WIDE:
            shot.image_role = ImageRole.LOCATION_PLATE
        else:
            shot.image_role = ImageRole.SCENE_STILL

    if shot.video_role is None:
        effective_vocals = True if has_vocals is None else bool(has_vocals)
        prompt_text = " ".join(
            part.strip()
            for part in (
                shot.still.prompt_override or shot.still_prompt,
                shot.video.prompt_override or shot.motion_prompt,
            )
            if part and part.strip()
        )
        hidden_mouth = (
            shot.framing is Framing.WIDE
            or prompts.is_rear_view_prompt(prompt_text)
            or prompts.is_silhouette_prompt(prompt_text)
        )
        dance_context = " ".join(
            part.strip() for part in (shot.section or "", prompt_text) if part and part.strip()
        )
        if shot.driving_video or shot.previz_video:
            shot.video_role = VideoRole.POSE_CONTROLLED_ACTION
        elif shot.end_frame_path or shot.requires_first_last_frame:
            shot.video_role = VideoRole.FIRST_LAST_HERO
        elif shot.type is ShotType.LIPSYNC and effective_vocals and not hidden_mouth:
            shot.video_role = VideoRole.VOCAL_LIPSYNC_CLOSEUP
        elif shot.type is ShotType.PERFORMANCE and bool(_DANCE_CUE_RE.search(dance_context)):
            shot.video_role = VideoRole.DANCE_SEQUENCE
        elif shot.type is ShotType.BROLL:
            shot.video_role = (
                VideoRole.HIGH_ENERGY_CUT
                if shot.intensity >= 0.70
                else VideoRole.ATMOSPHERIC_CUTAWAY
            )
        elif (
            len(shot.characters) > 1
            or has_anchors
            or shot.requires_multi_image_ref
            or shot.intensity < 0.75
        ):
            shot.video_role = VideoRole.MULTI_REF_PERFORMANCE
        else:
            shot.video_role = VideoRole.HIGH_ENERGY_CUT

    shot.requires_audio_input |= shot.video_role is VideoRole.VOCAL_LIPSYNC_CLOSEUP
    return shot


def _direct_shots(
    manifest: Manifest,
    config: ProjectConfig,
    llm: LLMClient | None,
    *,
    analysis: Analysis | None = None,
    voice_map: dict[str, str] | None = None,
    style_text: str = "",
    solo_vocals: bool | None = None,
    lyrics_text: str = "",
    polyphonic_guard_active: bool | None = None,
    polyphonic_exempt_sections: Collection[str] | None = None,
    prompt_event_sink: PromptEventSink | None = None,
) -> int:
    effective_solo_vocals = (
        solo_vocals
        if solo_vocals is not None
        else _is_solo_vocal_track(config, analysis, style_text=style_text)
    )
    monotonic = config.planning.wardrobe_monotonic
    nonlinear_timeline = _manifest_has_nonlinear_timeline(manifest)
    solo_location_bound = _character_has_location_bound_wardrobe(
        manifest.character, manifest.visual_bible
    )
    cast_location_bound = {
        cid: _character_has_location_bound_wardrobe(
            char, manifest.visual_bible, cast=manifest.characters, character_id=cid
        )
        for cid, char in manifest.characters.items()
    }
    wardrobe = _Wardrobe(manifest.character.wardrobe_ids, monotonic)
    cast_wardrobes = {
        cid: _Wardrobe(char.wardrobe_ids, monotonic) for cid, char in manifest.characters.items()
    }
    total_plan_dur = sum(s.duration for s in manifest.shots)
    max_broll_cfg = (
        config.planning.max_broll_share
        if config.planning.video_style is not VideoStyle.VISUAL
        else None
    )
    broll_limit_dur = (max_broll_cfg * total_plan_dur) if max_broll_cfg is not None else None
    no_empty_cutaways = broll_limit_dur is not None and broll_limit_dur <= 0.0
    suppress_polyphony = bool(getattr(config.planning, "suppress_polyphonic_lipsync", True))
    is_ls_poly = config.planning.video_style is VideoStyle.LIPSYNC and suppress_polyphony
    poly_spans = (
        _effective_polyphonic_spans(
            analysis,
            lyrics_text=lyrics_text,
            max_lipsync_share=config.planning.max_lipsync_share,
        )
        if is_ls_poly
        else []
    )
    enforce_polyphony = (
        False
        if not (is_ls_poly and poly_spans)
        else (
            polyphonic_guard_active
            if polyphonic_guard_active is not None
            else _should_enforce_polyphonic_demotion(
                manifest.shots,
                analysis,
                poly_spans,
                lyrics_text=lyrics_text,
                characters=manifest.characters,
                solo_vocals=effective_solo_vocals,
            )
        )
    )
    exempt_poly_sections = (
        set(polyphonic_exempt_sections)
        if polyphonic_exempt_sections is not None
        else (
            _stacked_polyphonic_sections(
                manifest.shots,
                analysis,
                poly_spans,
                manifest.characters,
                solo_vocals=effective_solo_vocals,
            )
            if enforce_polyphony
            else set()
        )
    )
    polyphonic_backstop_demoted = 0
    broll_fallback_counter = 0
    size = config.llm.shots_per_request if llm else max(1, len(manifest.shots))
    creative_by_id: dict[str, ShotCreative] = {}
    unavailable_exc: LLMUnavailableError | None = None
    unavailable_fallback_shots = 0
    for offset in range(0, len(manifest.shots), size):
        batch = manifest.shots[offset : offset + size]
        creative: dict[str, ShotCreative] = {}
        if llm:
            try:
                primary_char_id = manifest.primary_character_id()
                active_primary_wardrobe = (
                    cast_wardrobes[primary_char_id].current
                    if (
                        manifest.characters
                        and primary_char_id is not None
                        and primary_char_id in cast_wardrobes
                    )
                    else wardrobe.current
                )
                creative = _ask_for_batch(
                    manifest,
                    batch,
                    offset,
                    active_primary_wardrobe,
                    cast_wardrobes,
                    llm,
                    allow_multicut=config.planning.allow_multicut_shots,
                    analysis=analysis,
                    voice_map=voice_map,
                    style_text=style_text,
                    video_style=config.planning.video_style,
                    solo_vocals=effective_solo_vocals,
                    opening_seconds=config.planning.opening_seconds,
                    extra_learned_rules=config.planning.learned_rules,
                    stationary_lipsync=any(
                        not _shot_profile_supports_camera_motion(s, config, manifest) for s in batch
                    ),
                    stable_batch_cache_prefix=config.planning.stable_batch_cache_prefix,
                    no_empty_cutaways=no_empty_cutaways,
                )
            except LLMUnavailableError as exc:
                log.warning(
                    "The model became unavailable at shots %s to %s (%s); using rule-based "
                    "direction for remaining batches.",
                    batch[0].id,
                    batch[-1].id,
                    exc,
                )
                unavailable_exc = exc
                llm = None
            except LLMError as exc:
                # One bad batch must not lose the whole plan: these shots get simple rule-based
                # direction and can be edited in manifest.json.
                log.warning(
                    "The model could not direct shots %s to %s (%s). They get rule-based "
                    "direction instead. Try a lower llm.shots_per_request or a more capable model.",
                    batch[0].id,
                    batch[-1].id,
                    exc,
                )
        if unavailable_exc is not None and not creative:
            unavailable_fallback_shots += len(batch)
        creative_by_id.update(creative)
        cast_for_guards = manifest.characters or (
            {"_solo": manifest.character} if manifest.character.name else {}
        )
        for shot_pos, shot in enumerate(batch, start=offset):
            item = creative.get(shot.id)
            if no_empty_cutaways:
                can_cutaway = False
            else:
                broll_budget_allows = True
                if broll_limit_dur is not None and shot.type is not ShotType.BROLL:
                    cur_broll_dur = sum(
                        s.duration for s in manifest.shots if s.type is ShotType.BROLL
                    )
                    broll_budget_allows = (cur_broll_dur + shot.duration) <= (
                        broll_limit_dur + _SHARE_EPS
                    )
                can_cutaway = broll_budget_allows and (
                    _is_extended_instrumental_span(manifest.shots, shot_pos)
                    or _cutaway_run(manifest.shots, shot_pos) <= _MAX_CUTAWAY_RUN
                )
            _apply_creative(
                shot,
                item,
                manifest.visual_bible,
                allow_multicut=config.planning.allow_multicut_shots,
                lipsync_widest=config.planning.lipsync_widest_framing,
                allow_broll_conversion=can_cutaway,
                characters=cast_for_guards,
                has_other_lipsync=any(
                    s is not shot and s.type is ShotType.LIPSYNC for s in manifest.shots
                ),
                broll_fallback_variant=broll_fallback_counter,
            )
            if shot.type is ShotType.BROLL:
                broll_fallback_counter += 1
            shot_flashback = _is_flashback_shot(shot, item, manifest.visual_bible)
            shot.is_flashback = shot_flashback
            if shot_flashback and shot.spec is not None and not shot.spec.is_flashback:
                update_shot_spec(shot, is_flashback=True)
            if shot_flashback:
                nonlinear_timeline = True
            if shot.type is ShotType.LIPSYNC:
                reconcile_lyricless_lipsync_shot(
                    shot,
                    analysis=analysis,
                    has_other_lipsync=any(
                        s is not shot and s.type is ShotType.LIPSYNC for s in manifest.shots
                    ),
                )
            if not shot.type.shows_singer:
                shot.character = None
                shot.characters = []
                shot.singers = []
                shot.wardrobe = None
                shot.character_wardrobes = {}
                continue
            if not manifest.characters:
                if (
                    shot.type is ShotType.LIPSYNC
                    and config.planning.palate_cleanser
                    and config.planning.video_style is not VideoStyle.VISUAL
                    and _anchor_hero_vocal_angle(
                        shot,
                        config.planning.hero_vocal_max_extreme_angle_seconds,
                        is_duet=False,
                    )
                ):
                    log.info("%s: hero vocal anchored to a frontal/three-quarter view", shot.id)
                shot.singers = []
                if enforce_polyphony and shot.type is ShotType.LIPSYNC:
                    other_lipsync = any(
                        s is not shot and s.type is ShotType.LIPSYNC for s in manifest.shots
                    )
                    if reconcile_polyphonic_solo_lipsync_shot(
                        shot,
                        analysis=analysis,
                        poly_spans=poly_spans,
                        has_other_lipsync=other_lipsync,
                        lyrics_text=lyrics_text,
                        exempt_sections=exempt_poly_sections,
                        characters=manifest.characters,
                        solo_vocals=effective_solo_vocals,
                    ):
                        polyphonic_backstop_demoted += 1
                shot.wardrobe = wardrobe.assign(
                    item.wardrobe if item else None,
                    shot.id,
                    is_flashback=shot_flashback,
                    setting=shot.setting,
                    allow_exclusive_setting=nonlinear_timeline,
                    allow_location_bound=solo_location_bound,
                )
                continue

            enforced_singers = _resolve_shot_singers(
                shot,
                analysis,
                manifest.characters,
                voice_map,
                solo_vocals=effective_solo_vocals,
            )
            section_chars = _characters_in_text(shot.section, manifest.characters)
            requested_char: str | None = None
            if item and item.character:
                requested_char = manifest.resolve_character_id(item.character)
                if requested_char is None:
                    log.warning(
                        "%s: unknown character %r; defaulting to section/primary singer",
                        shot.id,
                        item.character,
                    )

            is_together = shot.type is ShotType.LIPSYNC and len(enforced_singers) >= 2
            if is_together:
                resolved_primary: str | None = (
                    requested_char if requested_char in enforced_singers else enforced_singers[0]
                )
            elif shot.type is ShotType.LIPSYNC and len(enforced_singers) == 1:
                resolved_primary = enforced_singers[0]
            else:
                resolved_primary = (
                    requested_char
                    or (enforced_singers[0] if enforced_singers else None)
                    or (section_chars[0] if section_chars else None)
                    or manifest.primary_character_id()
                )
            if resolved_primary is None:
                continue
            primary_id = resolved_primary

            if shot.type is ShotType.LIPSYNC and len(enforced_singers) == 1:
                _fix_mismatched_singer_prompt(shot, primary_id, manifest.characters)

            visible_ids = [primary_id]
            if is_together:
                for cid in enforced_singers:
                    if cid not in visible_ids:
                        visible_ids.append(cid)
            positive_still_prompt = _strip_negated_cast_phrases(shot.still_prompt)
            if item and item.characters:
                mentioned_in_prompt = set(
                    _characters_in_text(positive_still_prompt, manifest.characters)
                ) | set(_descriptive_role_mentions(shot.still_prompt, manifest.characters))
                has_plural_cue = bool(_PLURAL_CAST_CUE_RE.search(positive_still_prompt))
                for raw_cid in item.characters:
                    resolved = manifest.resolve_character_id(raw_cid)
                    if resolved is None:
                        log.warning(
                            "%s: ignoring unknown character %r in characters list", shot.id, raw_cid
                        )
                    elif resolved not in visible_ids:
                        if (
                            is_together
                            or resolved in mentioned_in_prompt
                            or has_plural_cue
                            or _complementary_gender_mention(
                                shot.still_prompt,
                                primary_id,
                                resolved,
                                visible_ids,
                                manifest.characters,
                            )
                        ):
                            visible_ids.append(resolved)
                        else:
                            log.info(
                                "%s: dropping unmentioned secondary character %r from solo shot",
                                shot.id,
                                resolved,
                            )
            for mentioned_id in (
                *_characters_in_text(
                    positive_still_prompt, manifest.characters, proper_noun_only=True
                ),
                *_descriptive_role_mentions(shot.still_prompt, manifest.characters),
            ):
                if mentioned_id not in visible_ids:
                    visible_ids.append(mentioned_id)

            if (
                shot.type is ShotType.LIPSYNC
                and config.planning.palate_cleanser
                and config.planning.video_style is not VideoStyle.VISUAL
            ):
                duet_vocal = is_together or (
                    not enforced_singers
                    and len(visible_ids) >= 2
                    and bool(
                        _TOGETHER_PROMPT_RE.search(f"{shot.still_prompt} {shot.motion_prompt}")
                    )
                )
                if _anchor_hero_vocal_angle(
                    shot,
                    config.planning.hero_vocal_max_extreme_angle_seconds,
                    is_duet=duet_vocal,
                ):
                    # Before the non-facial demotion below: an anchored hero take is facial again.
                    log.info("%s: hero vocal anchored to a frontal/three-quarter view", shot.id)

            if shot.type is ShotType.LIPSYNC:
                other_lipsync = any(
                    s is not shot and s.type is ShotType.LIPSYNC for s in manifest.shots
                )
                reconcile_lipsync_non_face_shot(shot, has_other_lipsync=other_lipsync)

            if (
                shot.type is ShotType.LIPSYNC
                and not enforced_singers
                and len(visible_ids) >= 2
                and _TOGETHER_PROMPT_RE.search(f"{shot.still_prompt} {shot.motion_prompt}")
            ):
                is_together = True
                enforced_singers = list(visible_ids)

            if shot.type is ShotType.LIPSYNC:
                if is_together:
                    shot.singers = [
                        primary_id,
                        *(cid for cid in enforced_singers if cid != primary_id),
                    ][:MAX_SIMULTANEOUS_MEMBERS]
                    if shot.framing is Framing.CLOSE_UP:
                        update_shot_spec(shot, framing=Framing.MEDIUM_CLOSE)
                    mentioned_singers = set(
                        _characters_in_text(shot.still_prompt, manifest.characters)
                    ) | set(_descriptive_role_mentions(shot.still_prompt, manifest.characters))
                    missing_co_singer = (
                        len(shot.singers) >= 2
                        and len(mentioned_singers & set(shot.singers)) < 2
                        and not _PLURAL_CAST_CUE_RE.search(
                            _strip_negated_cast_phrases(shot.still_prompt)
                        )
                    )
                    if item is None or missing_co_singer:
                        if missing_co_singer:
                            log.warning(
                                "%s: together-singing still_prompt omitted co-singer; "
                                "replacing with two-shot direction",
                                shot.id,
                            )
                        names = prompts.join_names(
                            [manifest.characters[cid].name or cid for cid in shot.singers]
                        )
                        energy = (
                            "high-energy" if pace_label(shot.intensity) == "high" else "restrained"
                        )
                        shot.composited_surface = None
                        update_shot_spec(
                            shot,
                            framing=Framing.MEDIUM_CLOSE,
                            camera_move=CameraMove.STATIC,
                            face_visibility=FaceVisibilityMode.FRONTAL,
                            still_scene=(
                                f"Two-shot of {names} singing together directly to camera, "
                                f"{energy} mood, {shot.setting}."
                            ),
                            motion_action=(
                                f"{names} sing the line together in harmony with natural head "
                                "movement."
                            ),
                        )
                else:
                    shot.singers = [primary_id]
                    if shot.framing is Framing.CLOSE_UP:
                        visible_ids = [primary_id]
                    elif effective_solo_vocals and len(visible_ids) > 1:
                        # Single-stream audio-driven lip-sync animates every frontal face in frame.
                        # On solo-vocal tracks, route multi-character shots with non-singing
                        # co-stars to mouth-locked PERFORMANCE (preserving the two-shot narrative
                        # staging without double-mouth bleed) whenever another LIPSYNC shot exists.
                        other_lipsync = any(
                            s is not shot and s.type is ShotType.LIPSYNC for s in manifest.shots
                        )
                        if other_lipsync:
                            log.info(
                                "%s: converting solo-vocal multi-character lipsync (%s) to "
                                "mouth-locked performance to prevent co-star lip-sync bleed",
                                shot.id,
                                ", ".join(visible_ids),
                            )
                            shot.type = ShotType.PERFORMANCE
                            shot.singers = []
                            shot.lock_mouth = True
                            shot.requires_audio_input = False
                        else:
                            visible_ids = [primary_id]
                    if (
                        enforce_polyphony
                        and shot.type is ShotType.LIPSYNC
                        and len(shot.singers) <= 1
                    ):
                        other_lipsync = any(
                            s is not shot and s.type is ShotType.LIPSYNC for s in manifest.shots
                        )
                        if reconcile_polyphonic_solo_lipsync_shot(
                            shot,
                            analysis=analysis,
                            poly_spans=poly_spans,
                            has_other_lipsync=other_lipsync,
                            lyrics_text=lyrics_text,
                            exempt_sections=exempt_poly_sections,
                            characters=manifest.characters,
                            solo_vocals=effective_solo_vocals,
                        ):
                            polyphonic_backstop_demoted += 1
            else:
                shot.singers = []

            if len(visible_ids) > MAX_SIMULTANEOUS_MEMBERS:
                dropped_ids = visible_ids[MAX_SIMULTANEOUS_MEMBERS:]
                log.warning(
                    "%s: capping simultaneous characters from %d to hard ceiling %d "
                    "(dropped %s); split larger collectives across solos, duets, and 3-5 "
                    "person subgroups",
                    shot.id,
                    len(visible_ids),
                    MAX_SIMULTANEOUS_MEMBERS,
                    ", ".join(dropped_ids),
                )
                visible_ids = visible_ids[:MAX_SIMULTANEOUS_MEMBERS]

            if (
                len(visible_ids) >= WIDE_ENSEMBLE_MIN_MEMBERS
                and shot.type is not ShotType.LIPSYNC
                and shot.framing is not Framing.WIDE
            ):
                log.info(
                    "%s: promoting %d-person shot framing from %s to wide (1536x864 wide still)",
                    shot.id,
                    len(visible_ids),
                    shot.framing.value,
                )
                update_shot_spec(shot, framing=Framing.WIDE)

            shot.character = primary_id
            shot.characters = visible_ids
            resolved_item_wardrobes: dict[str, str] = {}
            if item and item.character_wardrobes:
                for raw_cid, raw_state in item.character_wardrobes.items():
                    resolved_cid = manifest.resolve_character_id(raw_cid)
                    if resolved_cid is not None:
                        resolved_item_wardrobes[resolved_cid] = raw_state
            primary_requested = (
                item.wardrobe
                if (item and item.wardrobe is not None)
                else resolved_item_wardrobes.get(primary_id)
            )
            shot.wardrobe = cast_wardrobes[primary_id].assign(
                primary_requested,
                shot.id,
                is_flashback=shot_flashback,
                setting=shot.setting,
                allow_exclusive_setting=nonlinear_timeline,
                allow_location_bound=cast_location_bound.get(primary_id, False),
            )
            if primary_id == manifest.primary_character_id():
                wardrobe.assign(
                    shot.wardrobe,
                    shot.id,
                    is_flashback=shot_flashback,
                    setting=shot.setting,
                    allow_exclusive_setting=nonlinear_timeline,
                    allow_location_bound=cast_location_bound.get(primary_id, False),
                )
            char_wardrobes: dict[str, str] = {}
            for cid in visible_ids:
                if cid == primary_id:
                    w = shot.wardrobe
                else:
                    sec_req = resolved_item_wardrobes.get(cid)
                    if sec_req is None:
                        other_chars = [
                            manifest.characters[ocid]
                            for ocid in visible_ids
                            if ocid != cid and ocid in manifest.characters
                        ]
                        sec_req = _infer_character_wardrobe_from_prompt(
                            manifest.characters[cid],
                            shot.still_prompt,
                            other_characters=other_chars,
                        )
                    w = cast_wardrobes[cid].assign(
                        sec_req,
                        shot.id,
                        is_flashback=shot_flashback,
                        setting=shot.setting,
                        allow_exclusive_setting=nonlinear_timeline,
                        allow_location_bound=cast_location_bound.get(cid, False),
                    )
                if w is not None:
                    char_wardrobes[cid] = w
            shot.character_wardrobes = char_wardrobes
    if (
        unavailable_exc is not None
        and len(manifest.shots) >= 4
        and unavailable_fallback_shots / len(manifest.shots) > 0.25
    ):
        raise LLMUnavailableError(
            f"Shot direction aborted: the language model became unavailable for "
            f"{unavailable_fallback_shots}/{len(manifest.shots)} shots ({unavailable_exc})."
        ) from unavailable_exc
    split_companion_ids: set[str] = set()
    _shorten_overlong_static_inserts(manifest, config, analysis, created_ids=split_companion_ids)
    _enforce_viewer_retention_pacing(
        manifest,
        config,
        analysis,
        voice_map=voice_map,
        solo_vocals=effective_solo_vocals,
        created_ids=split_companion_ids,
    )
    _apply_doc2_guards(
        manifest,
        config,
        analysis,
        creative_by_id,
        synthetic_ids=split_companion_ids,
    )
    if (
        config.planning.palate_cleanser
        and config.planning.video_style is not VideoStyle.VISUAL
        and analysis is not None
    ):
        # Before role inference and prompt repair/lint, so the cutaways get both.
        inserted = _insert_palate_cleansers(manifest, config, analysis)
        if inserted:
            log.info("Palate cleansers: %d cutaway(s) inserted.", inserted)
    has_anchors = bool(manifest.character.default_reference or manifest.characters)
    for shot in manifest.shots:
        if shot.type is ShotType.LIPSYNC:
            reconcile_lyricless_lipsync_shot(
                shot,
                analysis=analysis,
                has_other_lipsync=any(
                    s is not shot and s.type is ShotType.LIPSYNC for s in manifest.shots
                ),
            )
        shot_has_vocals: bool | None = None
        if analysis is not None:
            shot_has_vocals = (
                bool(shot.lyrics.strip())
                or any(w.overlap(shot.start, shot.end) > 0.0 for w in analysis.vocal_windows)
                or any(t.overlap(shot.start, shot.end) > 0.0 for t in analysis.vocal_turns)
            )
        infer_shot_roles(shot, has_vocals=shot_has_vocals, has_anchors=has_anchors)
        if shot.type is ShotType.LIPSYNC and not _shot_profile_supports_camera_motion(
            shot, config, manifest
        ):
            base_action = (
                shot.spec.motion_action
                if shot.spec is not None and shot.spec.motion_action
                else shot.motion_prompt
            )
            ls_updates: dict[str, Any] = {}
            if shot.spec is None or shot.spec.camera_move is not CameraMove.STATIC:
                ls_updates["camera_move"] = CameraMove.STATIC
            if shot.spec is not None and shot.spec.subject_locomotion == "traveling":
                ls_updates["subject_locomotion"] = "in_place"
            if not prompts.motion_facts_bypass_travel_guard(
                shot.spec,
                base_action,
                shot_id=shot.id,
                shot_type=shot.type.value,
                source="planner",
                prompt_event_sink=prompt_event_sink,
            ):
                constrained = prompts.constrain_stationary_lipsync_motion(base_action)
                clean_action = constrained.removesuffix(" Steady locked-off camera.").strip()
                ls_updates["motion_action"] = clean_action
            if ls_updates:
                update_shot_spec(shot, **ls_updates)
    relock_rewritten_ids: set[str] = set()
    if config.planning.section_continuity_lock:
        lock_stats = apply_section_continuity_lock(manifest)
        if lock_stats.changed:
            log.info(
                "Section continuity lock: %d set(s), %d lighting override(s), %d camera side(s) "
                "re-locked (%s).",
                lock_stats.sets_relocked,
                lock_stats.lighting_overrides_dropped,
                lock_stats.camera_sides_relocked,
                ", ".join(dict.fromkeys(lock_stats.shot_ids)),
            )
        if lock_stats.relocked_sets:
            relock_rewritten_ids = set(rewrite_relocked_shots(manifest, lock_stats, llm))
            shots_by_id = {s.id: s for s in manifest.shots}
            for brk in relock_lint_breaks(lock_stats.relocked_sets):
                was_rewritten = brk.shot_id in relock_rewritten_ids
                if not was_rewritten:
                    log.warning("section_set_relocked (%s): %s", brk.shot_id, brk.message)
                shot_obj = shots_by_id.get(brk.shot_id)
                emit_prompt_event(
                    prompt_event_sink,
                    PromptQualityEvent(
                        stage="plan_lint",
                        modality="both",
                        shot_id=sanitize_enum_token(brk.shot_id) or "manifest",
                        shot_type=shot_obj.type.value if shot_obj is not None else "",
                        rule_or_check="section_set_relocked",
                        severity="warning",
                        action_taken="llm_repaired" if was_rewritten else "reported",
                    ),
                )
    prop_stats = apply_prop_state_progression(manifest)
    if prop_stats.regressions_fixed or prop_stats.tightened_to_detail:
        log.info(
            "Hero prop progression: %d state regression(s) held forward (%s), %d intermediate "
            "cutaway(s) tightened to detail (%s).",
            len(prop_stats.regressions_fixed),
            ", ".join(prop_stats.regressions_fixed) or "-",
            len(prop_stats.tightened_to_detail),
            ", ".join(prop_stats.tightened_to_detail) or "-",
        )
    placement_stats = apply_prop_placement_continuity(manifest)
    if (
        placement_stats.placements_inherited
        or placement_stats.broll_normalized
        or placement_stats.blips_stabilized
    ):
        log.info(
            "Hero prop placement: %d inherited, %d b-roll normalized, %d blip(s) stabilized.",
            len(placement_stats.placements_inherited),
            len(placement_stats.broll_normalized),
            len(placement_stats.blips_stabilized),
        )
    vocalist_notes = validate_manifest_vocalists(
        manifest,
        analysis=analysis,
        voice_map=voice_map,
        solo_vocals=effective_solo_vocals,
    )
    if vocalist_notes:
        log.info(
            "Post-plan vocalist validator applied %d adjustment(s): %s",
            len(vocalist_notes),
            "; ".join(vocalist_notes[:6]),
        )
    repair_manifest_prompts(
        manifest,
        config=config,
        analysis=analysis,
        llm=llm,
        prompt_labels={
            sid: creative.prompt_labels
            for sid, creative in creative_by_id.items()
            if creative.prompt_labels is not None and sid not in relock_rewritten_ids
        },
        prompt_event_sink=prompt_event_sink,
    )
    for warning in check_consecutive_camera_repetition(manifest.shots):
        log.warning("Camera anti-repetition: %s", warning)
    for repair_note in repair_axis_continuity(manifest.shots):
        log.info("Camera 180-degree axis auto-repaired: %s", repair_note)
    for warning in check_axis_continuity(manifest.shots):
        log.warning("Camera 180-degree axis: %s", warning)
    shots_by_id = {s.id: s for s in manifest.shots}
    for bleed in check_solo_lipsync_listener_bleed_risk(manifest):
        log.warning("Solo lip-sync listener bleed risk: %s", bleed.message)
        emit_prompt_event(
            prompt_event_sink,
            PromptQualityEvent(
                stage="plan_lint",
                modality="both",
                shot_id=sanitize_enum_token(bleed.shot_id) or "manifest",
                shot_type=ShotType.LIPSYNC.value,
                rule_or_check="solo_lipsync_listener_bleed",
                severity="warning",
                action_taken="reported",
            ),
        )
    for warning in check_stem_instrument_staging(manifest, analysis):
        log.warning("Stem instrument staging: %s", warning)
        warn_shot_id = warning.split(":", 1)[0].strip()
        shot_obj = shots_by_id.get(warn_shot_id)
        emit_prompt_event(
            prompt_event_sink,
            PromptQualityEvent(
                stage="plan_lint",
                modality="both",
                shot_id=sanitize_enum_token(warn_shot_id) or "manifest",
                shot_type=shot_obj.type.value if shot_obj is not None else "",
                rule_or_check="absent_stem_instrument_staging",
                severity="warning",
                action_taken="reported",
            ),
        )
    return polyphonic_backstop_demoted


def _word_set(words: str) -> frozenset[str]:
    return frozenset(words.split())


def _pair_set(pairs: str) -> frozenset[tuple[str, str]]:
    return frozenset((p.split()[0], p.split()[1]) for p in pairs.split(","))


_STEM_CLAUSE_SPLIT_TRANS = str.maketrans({ch: "\n" for ch in ".,;:!?\n\r—–"})
_STEM_TOKEN_CLEAN_TRANS = str.maketrans({ch: " " for ch in "()[]{}\"'“”‘’/\\|"})
_STEM_SUBCLAUSE_BREAKS = _word_set(
    "but while when where as then until before after because since though although"
)
_STEM_NEGATION_WORDS = _word_set("no not never without zero absent neither nor")
_STEM_INERT_ADJECTIVES = _word_set(
    "unplayed untouched silent silently unused idle abandoned empty muted"
)
_STEM_INERT_MODIFIER_BRIDGE = _word_set(
    "a an the old worn dusty broken vintage acoustic electric wooden grand upright "
    "drum full backing live brass french"
)
_STEM_STATIVE_COPULA = _word_set(
    "is are was were sit sits sitting stand stands standing lean leans leaning "
    "lie lies lying hang hangs hanging rest rests resting remain remains remaining"
)
_INANIMATE_PLAY_SUBJECTS = _word_set(
    "sunlight light moonlight firelight candlelight starlight shadow shadows dust "
    "reflection reflections breeze wind rain water wave waves"
)
_SPATIAL_PLAY_PREPS = _word_set(
    "across over along around upon against through beneath above beside behind"
)
_PLAY_VERBS = _word_set("play plays playing played")
_INSTRUMENT_BRIDGE_WORDS = _word_set(
    "on at the a an his her their some heavy fast loud steady crisp deep warm old "
    "worn vintage grand upright acoustic electric lead rhythm fretless double synth "
    "classical wooden"
)
_DRUM_PERFORMER_UNIGRAMS = _word_set("drummer drummers percussionist percussionists")
_DRUM_PERFORMER_BIGRAMS = _pair_set("drum player,drum players,percussion player,percussion players")
_DRUM_ACTION_VERBS = _PLAY_VERBS | _word_set(
    "beat beats beating strike strikes striking struck hit hits hitting pound pounds "
    "pounding pounded hammer hammers hammering hammered bang bangs banging banged "
    "drum drums drummed"
)
_DRUM_TARGET_UNIGRAMS = _word_set(
    "drum drums drumkit snare kick tom toms cymbal cymbals hi-hat hihat percussion "
    "timpani bongo bongos conga congas tambourine"
)
_DRUM_TARGET_BIGRAMS = _pair_set("drum kit,snare drum,kick drum,percussion rig")
_DRUMMING_NON_MUSICAL_PREFIX = _word_set(
    "rain raindrop raindrops heart finger fingers fingertip fingertips water hail "
    "wind thunder pulse"
)
_STICK_TOKENS = _word_set("stick sticks drumstick drumsticks mallet mallets")
_STICK_STRIKE_VERBS = _word_set(
    "strike strikes striking hit hits hitting pound pounds pounding beat beats "
    "beating tap taps tapping flash flashes flashing"
)
_STICK_TARGET_NOUNS = _DRUM_TARGET_UNIGRAMS | _word_set("kit skin skins head heads")
_BASS_PERFORMER_UNIGRAMS = _word_set("bassist bassists")
_BASS_PERFORMER_BIGRAMS = _pair_set("bass player,bass players,bass guitarist,bass guitarists")
_BASS_ACTION_VERBS = _PLAY_VERBS | _word_set(
    "pluck plucks plucking plucked slap slaps slapping slapped strum strums strumming "
    "strummed thumb thumbs thumbing thumbed pick picks picking picked groove grooves grooving"
)
_BASS_COMPOUND_MODIFIERS = _word_set("electric acoustic upright double synth fretless")
_HARMONY_PERFORMER_UNIGRAMS = _word_set(
    "guitarist guitarists pianist pianists keyboardist keyboardists organist organists "
    "violinist violinists cellist cellists violist violists fiddler fiddlers harpist "
    "harpists saxophonist saxophonists trumpeter trumpeters trombonist trombonists "
    "flutist flutists flautist flautists accordionist accordionists banjoist banjoists "
    "orchestra orchestras"
)
_HARMONY_PERFORMER_BIGRAMS = _pair_set(
    "ukulele player,ukulele players,synth player,synth players,string quartet,string quartets"
)
_HARMONY_ACTION_VERBS = _PLAY_VERBS | _word_set(
    "strum strums strumming strummed pluck plucks plucking plucked bow bows bowing "
    "bowed fingerpick fingerpicks fingerpicking fingerpicked shred shreds shredding "
    "shredded arpeggiate arpeggiates arpeggiating arpeggiated"
)
_HARMONY_TARGET_UNIGRAMS = _word_set(
    "guitar guitars piano pianos keyboard keyboards synthesizer synthesizers organ "
    "organs violin violins cello cellos viola violas harp harps banjo banjos ukulele "
    "ukuleles mandolin mandolins saxophone saxophones sax trumpet trumpets trombone "
    "trombones flute flutes clarinet clarinets accordion accordions"
)
_BAND_ACTION_VERBS = _word_set(
    "play plays playing perform performs performing jam jams jamming groove grooves grooving"
)
_VOCAL_PERFORMER_NOUNS = _word_set("vocalist vocalists singer singers")
_VOCAL_SING_VERBS = _word_set("sing sings singing sang")
_VOCAL_HUMAN_TARGETS = _word_set(
    "mic microphone camera lens crowd audience lyric lyrics chorus choruses verse "
    "verses bar bars rhyme rhymes refrain refrains vocals hook hooks line lines"
)
_SING_AUX_SKIP = _word_set("is are was were still softly gently quietly loudly faintly")
_SING_ARTICLE_SKIP = _word_set("a an the")
_ALL_ACTIVE_VERBS = (
    _DRUM_ACTION_VERBS
    | _BASS_ACTION_VERBS
    | _HARMONY_ACTION_VERBS
    | _BAND_ACTION_VERBS
    | _VOCAL_SING_VERBS
    | _word_set("drumming belts belting croons crooning raps rapping")
)


def _clause_has_negation(tokens: Sequence[str]) -> bool:
    for idx, tok in enumerate(tokens):
        if tok in _STEM_NEGATION_WORDS:
            return True
        if idx + 1 < len(tokens) and tok in {"free", "devoid"} and tokens[idx + 1] == "of":
            return True
    return False


def _split_staging_subclauses(text: str) -> list[tuple[list[str], bool]]:
    """Split prose into ``(tokens, inherited_or_negation)`` sub-clauses without regex."""
    subclauses: list[tuple[list[str], bool]] = []
    for clause_part in text.translate(_STEM_CLAUSE_SPLIT_TRANS).split("\n"):
        tokens = [
            t
            for raw in clause_part.translate(_STEM_TOKEN_CLEAN_TRANS).lower().split()
            if (t := raw.strip("-'"))
        ]
        if not tokens:
            continue
        cur: list[str] = []
        pending_or_neg = False
        for idx, tok in enumerate(tokens):
            if tok in _STEM_SUBCLAUSE_BREAKS or (
                tok == "and" and cur and _clause_has_negation(cur)
            ):
                if cur:
                    subclauses.append((cur, pending_or_neg))
                    cur, pending_or_neg = [], False
            elif tok == "or" and cur and _clause_has_negation(cur):
                rest = tokens[idx + 1 :]
                end = next(
                    (
                        j
                        for j, r in enumerate(rest)
                        if r in _STEM_SUBCLAUSE_BREAKS or r in {"and", "or"}
                    ),
                    len(rest),
                )
                subclauses.append((cur, pending_or_neg))
                cur, pending_or_neg = [], not any(r in _ALL_ACTIVE_VERBS for r in rest[:end])
            else:
                cur.append(tok)
        if cur:
            subclauses.append((cur, pending_or_neg))
    return subclauses


def _is_negated_or_inert(
    tokens: Sequence[str], start_idx: int, end_idx: int, inh_neg: bool = False
) -> bool:
    """True when a matched span is negated or modified by an inert adjective."""
    if inh_neg or any(
        tok in _STEM_NEGATION_WORDS for tok in tokens[max(0, start_idx - 4) : start_idx]
    ):
        return True
    of_lo = max(0, start_idx - 5)
    for j in range(of_lo, max(of_lo, start_idx - 1)):
        if tokens[j] in {"free", "devoid"} and j + 1 < start_idx and tokens[j + 1] == "of":
            return True
    for j in range(start_idx - 1, max(-1, start_idx - 4), -1):
        if tokens[j] in _STEM_INERT_ADJECTIVES:
            return True
        if tokens[j] not in _STEM_INERT_MODIFIER_BRIDGE:
            break
    for j in range(end_idx, min(len(tokens), end_idx + 4)):
        if tokens[j] in _STEM_INERT_ADJECTIVES:
            return True
        if tokens[j] not in _STEM_STATIVE_COPULA:
            break
    return False


def _is_inanimate_play_verb(tokens: Sequence[str], verb_idx: int) -> bool:
    if tokens[verb_idx] not in _PLAY_VERBS:
        return False
    for j in range(verb_idx - 1, max(-1, verb_idx - 4), -1):
        if tokens[j] in _INANIMATE_PLAY_SUBJECTS:
            return True
        if not (tokens[j] in _STEM_STATIVE_COPULA or tokens[j].endswith("ly")):
            break
    return False


def _find_performer_hit(
    tokens: Sequence[str],
    unigrams: frozenset[str],
    bigrams: frozenset[tuple[str, str]],
    inh_neg: bool,
) -> str | None:
    n = len(tokens)
    for i, tok in enumerate(tokens):
        if tok in unigrams and not _is_negated_or_inert(tokens, i, i + 1, inh_neg):
            return tok
        if (
            i + 1 < n
            and (tok, tokens[i + 1]) in bigrams
            and not _is_negated_or_inert(tokens, i, i + 2, inh_neg)
        ):
            return f"{tok} {tokens[i + 1]}"
    return None


def _find_action_target(
    tokens: Sequence[str],
    verb_idx: int,
    *,
    unigrams: frozenset[str] = frozenset(),
    bigrams: frozenset[tuple[str, str]] = frozenset(),
    extra_fn: Callable[[int, str], int | None] | None = None,
    inh_neg: bool,
) -> str | None:
    n, verb = len(tokens), tokens[verb_idx]
    for j in range(verb_idx + 1, min(n, verb_idx + 6)):
        nxt = tokens[j]
        if verb in _PLAY_VERBS and nxt in _SPATIAL_PLAY_PREPS:
            break
        if extra_fn is not None:
            end_idx = extra_fn(j, nxt)
            if end_idx == -1:
                break
            if end_idx is not None and not _is_negated_or_inert(tokens, verb_idx, end_idx, inh_neg):
                return " ".join(tokens[verb_idx:end_idx])
        if (
            j + 1 < n
            and (nxt, tokens[j + 1]) in bigrams
            and not _is_negated_or_inert(tokens, verb_idx, j + 2, inh_neg)
        ):
            return " ".join(tokens[verb_idx : j + 2])
        if nxt in unigrams and not _is_negated_or_inert(tokens, verb_idx, j + 1, inh_neg):
            return " ".join(tokens[verb_idx : j + 1])
        if nxt not in _INSTRUMENT_BRIDGE_WORDS:
            break
    return None


def _find_drum_staging(tokens: Sequence[str], inh_neg: bool) -> str | None:
    if hit := _find_performer_hit(
        tokens, _DRUM_PERFORMER_UNIGRAMS, _DRUM_PERFORMER_BIGRAMS, inh_neg
    ):
        return hit
    n = len(tokens)
    fingers = _word_set("finger fingers fingertip fingertips")
    for i, tok in enumerate(tokens):
        if tok == "drumming":
            nxt, nxt2 = (tokens[i + 1] if i + 1 < n else ""), (tokens[i + 2] if i + 2 < n else "")
            if (
                (i > 0 and tokens[i - 1] in _DRUMMING_NON_MUSICAL_PREFIX)
                or nxt in fingers
                or (nxt in _word_set("his her their the") and nxt2 in fingers)
            ):
                continue
            if not _is_negated_or_inert(tokens, i, i + 1, inh_neg):
                return "drumming"
        if (
            tok in {"behind", "at"}
            and i + 2 < n
            and tokens[i + 1] in _word_set("the a an his her their")
        ):
            if tokens[i + 2] == "drums" and not _is_negated_or_inert(tokens, i, i + 3, inh_neg):
                return " ".join(tokens[i : i + 3])
            if (
                i + 3 < n
                and (tokens[i + 2], tokens[i + 3]) in _pair_set("drum kit,percussion rig")
                and not _is_negated_or_inert(tokens, i, i + 4, inh_neg)
            ):
                return " ".join(tokens[i : i + 4])
        if tok in _STICK_TOKENS:
            for j in range(i + 1, min(n, i + 3)):
                if tokens[j] in _STICK_STRIKE_VERBS:
                    for k in range(j + 1, min(n, j + 5)):
                        if tokens[k] in _STICK_TARGET_NOUNS and not _is_negated_or_inert(
                            tokens, i, k + 1, inh_neg
                        ):
                            return " ".join(tokens[i : k + 1])
                    break
        if (
            tok in _DRUM_ACTION_VERBS
            and not _is_inanimate_play_verb(tokens, i)
            and (
                hit := _find_action_target(
                    tokens,
                    i,
                    unigrams=_DRUM_TARGET_UNIGRAMS,
                    bigrams=_DRUM_TARGET_BIGRAMS,
                    inh_neg=inh_neg,
                )
            )
        ):
            return hit
    return None


def _find_bass_staging(tokens: Sequence[str], inh_neg: bool) -> str | None:
    if hit := _find_performer_hit(
        tokens, _BASS_PERFORMER_UNIGRAMS, _BASS_PERFORMER_BIGRAMS, inh_neg
    ):
        return hit
    n = len(tokens)

    def _bass_match(j: int, nxt: str) -> int | None:
        if j + 1 < n and (
            (nxt in _BASS_COMPOUND_MODIFIERS and tokens[j + 1] == "bass")
            or (nxt, tokens[j + 1]) == ("bass", "guitar")
        ):
            return j + 2
        if (
            nxt == "bass"
            and not (j > 0 and tokens[j - 1] == "sea")
            and not (j + 1 < n and tokens[j + 1] == "voice")
        ):
            return j + 1
        return None

    for i, tok in enumerate(tokens):
        if (
            tok in _BASS_ACTION_VERBS
            and not _is_inanimate_play_verb(tokens, i)
            and (hit := _find_action_target(tokens, i, extra_fn=_bass_match, inh_neg=inh_neg))
        ):
            return hit
    return None


def _find_harmony_fx_staging(tokens: Sequence[str], inh_neg: bool) -> str | None:
    if hit := _find_performer_hit(
        tokens, _HARMONY_PERFORMER_UNIGRAMS, _HARMONY_PERFORMER_BIGRAMS, inh_neg
    ):
        return hit
    n = len(tokens)

    def _synth_guard(j: int, nxt: str) -> int | None:
        if nxt == "synth":
            return -1 if (j + 1 < n and tokens[j + 1] == "bass") else j + 1
        return None

    for i, tok in enumerate(tokens):
        if (
            tok in _HARMONY_ACTION_VERBS
            and not _is_inanimate_play_verb(tokens, i)
            and (
                hit := _find_action_target(
                    tokens,
                    i,
                    unigrams=_HARMONY_TARGET_UNIGRAMS,
                    bigrams=_pair_set("french horn,brass horn"),
                    extra_fn=_synth_guard,
                    inh_neg=inh_neg,
                )
            )
        ):
            return hit
    return None


def _find_silent_band_staging(tokens: Sequence[str], inh_neg: bool) -> str | None:
    band_bigrams = _pair_set("full band,backing band,live band,rhythm section,musicians playing")
    for i, tok in enumerate(tokens):
        if (
            i + 1 < len(tokens)
            and (
                (tok, tokens[i + 1]) in band_bigrams
                or (tok == "band" and tokens[i + 1] in _BAND_ACTION_VERBS)
            )
            and not _is_negated_or_inert(tokens, i, i + 2, inh_neg)
        ):
            return f"{tok} {tokens[i + 1]}"
    return None


def _is_ambient_sing_token(tokens: Sequence[str], sing_idx: int) -> bool:
    """True when ``sing/sings/singing`` has an immediate ambient subject."""
    if any(tok in _VOCAL_HUMAN_TARGETS for tok in tokens[sing_idx + 1 : sing_idx + 6]):
        return False
    idx = sing_idx - 1
    while idx >= 0 and tokens[idx] in _SING_AUX_SKIP:
        idx -= 1
    for step in range(2):
        pos = idx - step
        if pos < 0 or tokens[pos] in _SING_ARTICLE_SKIP or tokens[pos] in _HUMAN_SINGING_SUBJECTS:
            break
        if tokens[pos] in _AMBIENT_SINGING_SUBJECTS:
            return True
    return False


def _find_vocal_staging(tokens: Sequence[str], inh_neg: bool) -> str | None:
    n = len(tokens)
    for i, tok in enumerate(tokens):
        if tok in (_VOCAL_PERFORMER_NOUNS | {"croons", "crooning"}) and not _is_negated_or_inert(
            tokens, i, i + 1, inh_neg
        ):
            return tok
        if (
            i + 1 < n
            and (
                (tok in {"belts", "belt", "belting"} and tokens[i + 1] == "out")
                or (tok in {"raps", "rapping"} and tokens[i + 1] in {"into", "to", "on", "at"})
            )
            and not _is_negated_or_inert(tokens, i, i + 2, inh_neg)
        ):
            return f"{tok} {tokens[i + 1]}"
        if (
            tok in _VOCAL_SING_VERBS
            and not _is_negated_or_inert(tokens, i, i + 1, inh_neg)
            and not _is_ambient_sing_token(tokens, i)
        ):
            return tok
    return None


def check_stem_instrument_staging(
    manifest: Manifest,
    analysis: Analysis | None,
) -> list[str]:
    """Flag shots whose visual staging performs instruments absent from resolved stem presence."""
    if analysis is None:
        return []
    warnings: list[str] = []
    stem_finders: tuple[
        tuple[StemAutopsyStem, Callable[[Sequence[str], bool], str | None]], ...
    ] = (
        ("drums", _find_drum_staging),
        ("bass", _find_bass_staging),
        ("harmony_fx", _find_harmony_fx_staging),
    )
    for shot in manifest.shots:
        presence = resolve_stem_presence(analysis, start=shot.start, end=shot.end)
        if not presence.known or not presence.absent_stems:
            continue
        spec = getattr(shot, "spec", None)
        still_prose = (getattr(spec, "still_scene", "") or "") if spec is not None else ""
        motion_prose = (getattr(spec, "motion_action", "") or "") if spec is not None else ""
        if not still_prose and not motion_prose:
            still_prose, motion_prose = shot.still_prompt or "", shot.motion_prompt or ""
        raw_prose = " ".join(part for part in (still_prose, motion_prose) if part).strip()
        subclauses = _split_staging_subclauses(raw_prose) if raw_prose else []

        bad_stems: list[StemAutopsyStem] = []
        details: list[str] = []
        for stem, finder in stem_finders:
            if presence.is_absent(stem):
                for toks, inh_neg in subclauses:
                    if hit := finder(toks, inh_neg):
                        bad_stems.append(stem)
                        details.append(repr(hit))
                        break
        if presence.is_silent_band:
            for toks, inh_neg in subclauses:
                if hit := _find_silent_band_staging(toks, inh_neg):
                    for s in ("drums", "bass", "harmony_fx"):
                        if s not in bad_stems:
                            bad_stems.append(s)
                    details.append(repr(hit))
                    break
        if presence.is_absent("vocals"):
            if shot.type is ShotType.LIPSYNC and not (shot.lyrics or "").strip():
                bad_stems.append("vocals")
                details.append("lipsync shot without lyrics")
            else:
                for toks, inh_neg in subclauses:
                    if hit := _find_vocal_staging(toks, inh_neg):
                        bad_stems.append("vocals")
                        details.append(repr(hit))
                        break
        if bad_stems:
            warnings.append(
                f"{shot.id}: absent stem(s) [{', '.join(bad_stems)}] staged via "
                + ", ".join(details)
            )
    return warnings


def _motion_summary(motion_prompt: str, max_chars: int = 96) -> str:
    """Return a concise single-line summary of ``motion_prompt`` for cross-batch continuity."""
    cleaned = sanitize_prompt_text(motion_prompt, max_chars=0)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


def check_consecutive_camera_repetition(shots: Sequence[Shot]) -> list[str]:
    """Deterministically flag consecutive shots that repeat camera setup (30-degree rule).

    Flags:
    - Adjacent shots in the same setting with identical ``camera_angle`` and ``camera_side``
      (when ``camera_angle`` is specified), or identical framing with no angle shift.
    - Three or more consecutive shots locked to the exact same ``camera_angle`` and
      ``camera_side`` across cuts.
    """
    if len(shots) < 2:
        return []
    warnings: list[str] = []
    same_setup_run = 1
    for prev, curr in zip(shots, shots[1:]):
        prev_setting = prev.setting.strip().casefold()
        curr_setting = curr.setting.strip().casefold()
        prev_angle = " ".join(prev.camera_angle.split()).casefold()
        curr_angle = " ".join(curr.camera_angle.split()).casefold()
        prev_side = prev.camera_side.strip().casefold()
        curr_side = curr.camera_side.strip().casefold()
        same_setting = bool(prev_setting and prev_setting == curr_setting)
        same_explicit_angle = bool(
            prev_angle and prev_angle == curr_angle and prev_side == curr_side
        )

        if same_setting and same_explicit_angle:
            side_note = f" ({curr.camera_side})" if curr.camera_side else ""
            warnings.append(
                f"{prev.id} -> {curr.id}: consecutive shots in {curr.setting!r} repeat "
                f"camera_angle={curr.camera_angle!r}{side_note} (shift axis by >= 30°)."
            )
        elif (
            same_setting
            and prev.framing is curr.framing
            and not prev_angle
            and not curr_angle
            and prev_side == curr_side
        ):
            warnings.append(
                f"{prev.id} -> {curr.id}: consecutive shots in {curr.setting!r} repeat "
                f"framing={curr.framing.value} with no camera angle change."
            )

        if same_explicit_angle:
            same_setup_run += 1
            if same_setup_run >= 3 and not same_setting:
                warnings.append(
                    f"{prev.id} -> {curr.id}: {same_setup_run} consecutive shots locked to "
                    f"camera_angle={curr.camera_angle!r} side={curr.camera_side or 'unspecified'}."
                )
        else:
            same_setup_run = 1
    return warnings


def _shot_cast_ids(shot: Shot) -> set[str]:
    """Normalized set of non-empty character identifiers present in ``shot``."""
    ids = {cid.strip().casefold() for cid in shot.characters if cid and cid.strip()}
    if shot.character and shot.character.strip():
        ids.add(shot.character.strip().casefold())
    ids.update(cid.strip().casefold() for cid in shot.singers if cid and cid.strip())
    return ids


def check_axis_continuity(shots: Sequence[Shot]) -> list[str]:
    """Deterministically flag 180-degree line-of-action and shot-reverse-shot eyeline flips.

    Flags adjacent non-wide shots in the same non-empty ``setting`` when:
    1. Multi-character cuts sharing ``>= 2`` characters flip ``camera_side`` directly between
       ``'left'`` and ``'right'`` without an intervening ``'center'`` or ``wide`` bridge.
    2. Alternating solo shot-reverse-shot cuts (distinct single characters ``A -> B``) both
       assign the same off-camera ``look_direction`` (``screen_left`` -> ``screen_left`` or
       ``screen_right`` -> ``screen_right``), breaking complementary 180-degree eyelines.
    3. Consecutive over-the-shoulder shots sharing the same character set flip ``ots_shoulder``
       directly between ``'left'`` and ``'right'``.
    """
    if len(shots) < 2:
        return []
    warnings: list[str] = []
    for prev, curr in zip(shots, shots[1:]):
        prev_setting = prev.setting.strip().casefold()
        curr_setting = curr.setting.strip().casefold()
        if not prev_setting or prev_setting != curr_setting:
            continue
        if prev.framing is Framing.WIDE or curr.framing is Framing.WIDE:
            continue
        prev_cast = _shot_cast_ids(prev)
        curr_cast = _shot_cast_ids(curr)
        shared_cast = prev_cast & curr_cast

        prev_side = prev.camera_side.strip().casefold()
        curr_side = curr.camera_side.strip().casefold()
        if {prev_side, curr_side} == {"left", "right"} and len(shared_cast) >= 2:
            warnings.append(
                f"{prev.id} -> {curr.id}: consecutive multi-character shots in {curr.setting!r} "
                f"flip camera_side from {prev_side!r} to {curr_side!r} across the 180-degree line "
                f"of action (stay on one side or bridge through 'center' or a wide establishing "
                "shot)."
            )

        prev_look = prev.look_direction.strip().casefold()
        curr_look = curr.look_direction.strip().casefold()
        if (
            len(prev_cast) == 1
            and len(curr_cast) == 1
            and prev_cast != curr_cast
            and prev_look in ("screen_left", "screen_right")
            and curr_look == prev_look
        ):
            expected = "screen_right" if prev_look == "screen_left" else "screen_left"
            warnings.append(
                f"{prev.id} -> {curr.id}: alternating reverse-shot singles in {curr.setting!r} "
                f"both set look_direction={curr_look!r}, breaking 180-degree eyeline continuity "
                f"(use complementary {expected!r} or bridge via a wide/center shot)."
            )

        prev_ots = prev.ots_shoulder.strip().casefold()
        curr_ots = curr.ots_shoulder.strip().casefold()
        if {prev_ots, curr_ots} == {"left", "right"} and prev_cast and prev_cast == curr_cast:
            warnings.append(
                f"{prev.id} -> {curr.id}: consecutive over-the-shoulder shots of the same cast "
                f"in {curr.setting!r} flip ots_shoulder from {prev_ots!r} to {curr_ots!r} across "
                "the 180-degree axis."
            )
    return warnings


def repair_axis_continuity(shots: Sequence[Shot]) -> list[str]:
    """Deterministically repair 180-degree metadata flips on planned shots."""
    if len(shots) < 2:
        return []
    repairs: list[str] = []
    for prev, curr in zip(shots, shots[1:]):
        prev_setting = prev.setting.strip().casefold()
        curr_setting = curr.setting.strip().casefold()
        if not prev_setting or prev_setting != curr_setting:
            continue
        if prev.framing is Framing.WIDE or curr.framing is Framing.WIDE:
            continue
        prev_cast = _shot_cast_ids(prev)
        curr_cast = _shot_cast_ids(curr)
        shared_cast = prev_cast & curr_cast

        if {prev.camera_side, curr.camera_side} == {"left", "right"} and len(shared_cast) >= 2:
            old_side = curr.camera_side
            curr.camera_side = prev.camera_side
            repairs.append(
                f"{prev.id} -> {curr.id}: kept camera_side={prev.camera_side!r} "
                f"(was {old_side!r}) to preserve 180-degree axis"
            )

        if (
            len(prev_cast) == 1
            and len(curr_cast) == 1
            and prev_cast != curr_cast
            and prev.look_direction in ("screen_left", "screen_right")
            and curr.look_direction == prev.look_direction
        ):
            old_look = curr.look_direction
            curr.look_direction = (
                "screen_right" if prev.look_direction == "screen_left" else "screen_left"
            )
            repairs.append(
                f"{prev.id} -> {curr.id}: flipped reverse-shot look_direction from {old_look!r} "
                f"to {curr.look_direction!r} for complementary 180-degree eyelines"
            )

        if (
            {prev.ots_shoulder, curr.ots_shoulder} == {"left", "right"}
            and prev_cast
            and prev_cast == curr_cast
        ):
            old_ots = curr.ots_shoulder
            curr.ots_shoulder = prev.ots_shoulder
            repairs.append(
                f"{prev.id} -> {curr.id}: kept ots_shoulder={prev.ots_shoulder!r} "
                f"(was {old_ots!r}) to preserve 180-degree axis"
            )
    return repairs


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def _resolve_beat_index_for_occurrence(
    bible: VisualBible,
    section: str,
    occurrence: int,
) -> int | None:
    """Resolve the ``occurrence``-th (0-based) matching ``SectionBeat`` index for ``section``."""
    interp = bible.interpretation
    if interp is None or not interp.section_beats or not section.strip():
        return None
    beats = interp.section_beats
    norm = " ".join(section.split()).casefold()
    exact = [i for i, b in enumerate(beats) if " ".join(b.section.split()).casefold() == norm]
    if exact:
        return exact[min(occurrence, len(exact) - 1)]
    fallback = bible.find_section_beat(section)
    if fallback is None:
        return None
    for i, b in enumerate(beats):
        if b is fallback:
            return i
    return None


def _shot_beat_indices(shots: Sequence[Shot], bible: VisualBible) -> dict[str, int]:
    """Map each shot id to its resolved ``SectionBeat`` index, respecting repeated sections."""
    mapping: dict[str, int] = {}
    occ_counts: dict[str, int] = {}
    idx = 0
    total = len(shots)
    while idx < total:
        raw_sec = shots[idx].section or ""
        norm_sec = " ".join(raw_sec.split()).casefold()
        if not norm_sec:
            idx += 1
            continue
        run_end = idx + 1
        while (
            run_end < total
            and " ".join((shots[run_end].section or "").split()).casefold() == norm_sec
        ):
            run_end += 1
        occ = occ_counts.get(norm_sec, 0)
        occ_counts[norm_sec] = occ + 1
        beat_idx = _resolve_beat_index_for_occurrence(bible, raw_sec, occ)
        if beat_idx is not None:
            for s in shots[idx:run_end]:
                mapping[s.id] = beat_idx
        idx = run_end
    return mapping


def _format_scene_arcs_for_batch(
    bible: VisualBible,
    batch: Sequence[Shot],
    *,
    all_shots: Sequence[Shot] | None = None,
) -> str:
    """Format Layer 2 scene context (previous exit -> active scenes -> next entry) for a batch."""
    interp = bible.interpretation
    if interp is None or not interp.section_beats:
        return ""
    beats = interp.section_beats
    shot_to_beat = _shot_beat_indices(all_shots if all_shots is not None else batch, bible)
    active_indices: list[int] = []
    seen: set[int] = set()
    for shot in batch:
        idx = shot_to_beat.get(shot.id)
        if idx is None:
            idx = _resolve_beat_index_for_occurrence(bible, shot.section or "", 0)
        if idx is not None and idx not in seen:
            seen.add(idx)
            active_indices.append(idx)
    if not active_indices:
        return ""

    def _clean(val: str, limit: int = 320) -> str:
        return sanitize_prompt_text(val, max_chars=limit) if val else ""

    beat_lines: list[str] = []
    first_idx = min(active_indices)
    if first_idx > 0:
        prev_beat = beats[first_idx - 1]
        prev_parts = [
            f"{label}: {val}"
            for label, val in (
                ("story_function", _clean(prev_beat.story_function, 240)),
                ("exit_state", _clean(prev_beat.exit_state or prev_beat.visual_beat, 320)),
            )
            if val
        ]
        if prev_parts:
            beat_lines.append(
                f"- [PREV SCENE] {_clean(prev_beat.section, 160)} | " + " | ".join(prev_parts)
            )

    for idx in active_indices:
        beat = beats[idx]
        clean_prog = [_clean(step, 240) for step in beat.beat_progression[:8] if _clean(step, 240)]
        prog_text = (
            " -> ".join(f"({i + 1}) {step}" for i, step in enumerate(clean_prog))
            if clean_prog
            else ""
        )
        details = [
            f"{label}: {val}"
            for label, val in (
                ("story_function", _clean(beat.story_function, 240)),
                ("entry_state", _clean(beat.entry_state, 320)),
                ("emotion", _clean(beat.emotion, 240)),
                ("visual beat", _clean(beat.visual_beat, 400)),
                ("blocking", _clean(beat.blocking, 320)),
                ("beat_progression", prog_text),
                ("exit_state", _clean(beat.exit_state, 320)),
                ("camera/energy", _clean(beat.camera_energy, 240)),
                ("visual setup", _clean(beat.visual_setup, 32)),
                (
                    "target ASL",
                    f"{beat.target_asl_sec:.1f}s" if beat.target_asl_sec is not None else "",
                ),
                (
                    "shot_scale_progression",
                    " -> ".join(f.value for f in beat.shot_scale_progression),
                ),
                (
                    "timeline",
                    "flashback/memory (is_flashback=true; earlier wardrobe states allowed)"
                    if _is_flashback_section_beat(beat)
                    else "",
                ),
            )
            if val
        ]
        if details:
            beat_lines.append(
                f"- [ACTIVE SCENE] {_clean(beat.section, 160)} | " + " | ".join(details)
            )

    last_idx = max(active_indices)
    if last_idx + 1 < len(beats):
        next_beat = beats[last_idx + 1]
        next_parts = [
            f"{label}: {val}"
            for label, val in (
                ("story_function", _clean(next_beat.story_function, 240)),
                ("entry_state", _clean(next_beat.entry_state or next_beat.visual_beat, 320)),
            )
            if val
        ]
        if next_parts:
            beat_lines.append(
                f"- [NEXT SCENE] {_clean(next_beat.section, 160)} | " + " | ".join(next_parts)
            )

    if not beat_lines:
        return ""
    return "SECTION ARCS FOR THIS BATCH:\n" + "\n".join(beat_lines)


def _scene_beat_map(shots: Sequence[Shot], bible: VisualBible) -> dict[str, tuple[int, int, str]]:
    """Map each shot id to ``(pos_in_scene, total_in_scene, assigned_beat)`` per contiguous run."""
    result: dict[str, tuple[int, int, str]] = {}
    interp = bible.interpretation
    beats = interp.section_beats if interp is not None else []
    occ_counts: dict[str, int] = {}
    idx = 0
    total = len(shots)
    while idx < total:
        raw_sec = shots[idx].section or ""
        norm_sec = " ".join(raw_sec.split()).casefold()
        if not norm_sec:
            idx += 1
            continue
        run_end = idx + 1
        while (
            run_end < total
            and " ".join((shots[run_end].section or "").split()).casefold() == norm_sec
        ):
            run_end += 1
        run_len = run_end - idx
        occ = occ_counts.get(norm_sec, 0)
        occ_counts[norm_sec] = occ + 1
        beat_idx = _resolve_beat_index_for_occurrence(bible, raw_sec, occ)
        beat = beats[beat_idx] if beat_idx is not None else None
        prog = (
            [
                cleaned
                for step in beat.beat_progression[:8]
                if (cleaned := sanitize_prompt_text(step, max_chars=240))
            ]
            if beat is not None
            else []
        )
        for offset_in_run, shot in enumerate(shots[idx:run_end]):
            pos = offset_in_run + 1
            if prog:
                p_idx = min(len(prog) - 1, offset_in_run * len(prog) // run_len)
                assigned = f"({p_idx + 1}/{len(prog)}) {prog[p_idx]}"
            else:
                assigned = ""
            result[shot.id] = (pos, run_len, assigned)
        idx = run_end
    return result


def _ask_for_batch(
    manifest: Manifest,
    batch: list[Shot],
    offset: int,
    current_wardrobe: str | None,
    cast_wardrobes: dict[str, _Wardrobe] | None,
    llm: LLMClient,
    *,
    allow_multicut: bool = False,
    analysis: Analysis | None = None,
    voice_map: dict[str, str] | None = None,
    style_text: str = "",
    video_style: VideoStyle = VideoStyle.LIPSYNC,
    solo_vocals: bool = False,
    opening_seconds: float = 8.0,
    extra_learned_rules: Sequence[str] | None = None,
    stationary_lipsync: bool = False,
    stable_batch_cache_prefix: bool = False,
    no_empty_cutaways: bool = False,
) -> dict[str, ShotCreative]:
    bible, character = manifest.visual_bible, manifest.character
    lines = []
    interp = bible.interpretation
    if interp is not None:
        interp_lines = ["SONG INTERPRETATION:"]
        if interp.meaning:
            interp_lines.append(f"Meaning: {interp.meaning}")
        if interp.tone:
            interp_lines.append(f"Tone: {interp.tone}")
        if interp.music_feel:
            interp_lines.append(f"Music feel: {interp.music_feel}")
        if interp.visual_motifs:
            interp_lines.append("Visual motifs: " + "; ".join(interp.visual_motifs))
        if interp.napkin_motif:
            interp_lines.append(f"Napkin motif: {interp.napkin_motif}")
        if interp.lyric_music_friction:
            interp_lines.append(f"Lyric-music friction: {interp.lyric_music_friction}")
        if interp.literal_traps:
            interp_lines.append("Literal traps to avoid: " + "; ".join(interp.literal_traps))
        if interp.anchor_lines:
            interp_lines.append(
                "Anchor lines (reserve hero/eye-contact frames): " + "; ".join(interp.anchor_lines)
            )
        if len(interp_lines) > 1:
            lines.append("\n".join(interp_lines))
    if style_text.strip() and not (interp and interp.music_feel):
        compact_style = " ".join(style_text.split())
        lines.append(f"MUSIC STYLE: {compact_style[:500]}")
    if bible.concept:
        lines.append(f"CONCEPT: {bible.concept}")
    if no_empty_cutaways:
        lines.append(
            "PERFORMER PRESENCE REQUIREMENT: Keep performers on screen in every shot — never "
            "generate empty-room or character-free b-roll cutaways; stage non-singing beats as "
            "performance shots featuring cast members on camera."
        )
    if bible.rules:
        lines.append("PRODUCTION RULES:\n" + "\n".join(f"- {rule}" for rule in bible.rules))
    learned_rules = prompts.merged_learned_rules(manifest, extra_learned_rules)
    if learned_rules:
        lines.append(
            "LEARNED PRODUCTION RULES:\n" + "\n".join(f"- {rule}" for rule in learned_rules)
        )
    if bible.camera_bans:
        lines.append(
            "BANNED CAMERA CHOICES (never use):\n"
            + "\n".join(f"- {ban}" for ban in bible.camera_bans)
        )
    if bible.lighting_bans:
        lines.append(
            "BANNED LIGHTING CHOICES (never use):\n"
            + "\n".join(f"- {ban}" for ban in bible.lighting_bans)
        )
    bible_summary = [
        f"VISUAL BIBLE\nStyle: {bible.style}\nPalette: {bible.palette}\nLighting: {bible.lighting}"
    ]
    if bible.dominant_hues:
        bible_summary.append("Dominant hues (Mute Test): " + ", ".join(bible.dominant_hues))
    if bible.camera_physics:
        bible_summary.append(f"Camera physics: {bible.camera_physics}")
    if bible.deliberate_subversion:
        bible_summary.append(f"Deliberate subversion: {bible.deliberate_subversion}")
    if bible.escalation_anchor_sec is not None:
        bible_summary.append(f"Escalation anchor: {bible.escalation_anchor_sec:.1f}s")
    batch_genre = (
        analysis.genre.genre
        if analysis is not None and analysis.genre is not None
        else (genre_mod.infer_genre(style_text=style_text).genre if style_text.strip() else None)
    )
    if batch_genre is not None:
        bible_summary.append(
            "GENRE ACTION & PERFORMANCE DIRECTIVE:\n"
            + genre_mod.format_directing_brief(batch_genre, style_text, compact=True)
        )
    lines.append("\n".join(bible_summary))
    if len(manifest.characters) > 1:
        char_lines = ["CHARACTERS (use these exact character ids):"]
        for cid, char in manifest.characters.items():
            w_summary = (
                "; ".join(
                    f"{w.id}: {w.description}"
                    + (f" [accessories: {', '.join(w.accessories)}]" if w.accessories else "")
                    for w in char.wardrobe
                )
                or "base"
            )
            always = f" | always: {pinned}" if (pinned := char.pinned()) else ""
            char_lines.append(
                f"- id={cid} ({char.name or cid}) | appearance: {char.appearance} "
                f"| wardrobe: {w_summary}{always}"
            )
        lines.append("\n".join(char_lines))
    elif character.name or character.appearance:
        always = f" | always: {pinned}" if (pinned := character.pinned()) else ""
        lines.append(
            f"CHARACTER (always refer to them by name, never as 'lead vocal' or a snake_case id): "
            f"{character.name or 'the lead singer'} | appearance: {character.appearance}{always}"
        )
    if character.wardrobe:
        lines.append(
            "WARDROBE STATES (in order of appearance):\n"
            + "\n".join(
                f"- {w.id}: {w.description}"
                + (f" | accessories: {', '.join(w.accessories)}" if w.accessories else "")
                for w in character.wardrobe
            )
        )
    if bible.settings:
        lines.append(
            "SETS (use these exact names):\n"
            + "\n".join(
                f"- {s.name} | sections: {', '.join(s.sections) or 'any'} | look: {s.description}"
                + (f" | set_dressing: {', '.join(s.set_dressing)}" if s.set_dressing else "")
                + f" | movement: {s.movement}"
                for s in bible.settings
            )
        )
    if bible.props:
        lines.append(
            "PROPS (use these exact ids when visible):\n"
            + "\n".join(
                f"- id={p.id} ({p.name}) | sections: {', '.join(p.sections) or 'any'} "
                f"| look: {p.description}"
                for p in bible.props
            )
        )
    # Place per-batch sections after all project-static context so repeated batches share a
    # byte-identical leading prefix for KV-cache / prompt-cache reuse across providers.
    static_end_idx = len(lines)
    scene_arcs_block = _format_scene_arcs_for_batch(bible, batch, all_shots=manifest.shots)
    if scene_arcs_block:
        lines.append(scene_arcs_block)
    previous = manifest.shots[max(0, offset - _CONTEXT_SHOTS) : offset]
    if previous:
        prev_lines = []
        for s in previous:
            bits = [
                f"{s.id}",
                f"section={s.section!r}",
                f"setting={s.setting!r}",
                f"framing={s.framing.value}",
                f"wardrobe={s.wardrobe}",
            ]
            if s.character:
                bits.append(f"character={s.character}")
            if len(s.character_wardrobes) > 1:
                cw = ",".join(f"{cid}={st}" for cid, st in s.character_wardrobes.items())
                bits.append(f"character_wardrobes={{{cw}}}")
            if s.prop_placements:
                pp = ",".join(f"{pid}={pl.value}" for pid, pl in s.prop_placements.items())
                bits.append(f"prop_placements={{{pp}}}")
            if s.camera_angle:
                bits.append(f"camera_angle={s.camera_angle!r}")
            if s.camera_side:
                bits.append(f"camera_side={s.camera_side}")
            if s.look_direction:
                bits.append(f"look_direction={s.look_direction}")
            if s.ots_shoulder:
                bits.append(f"ots_shoulder={s.ots_shoulder}")
            if s.still_prompt:
                bits.append(f"visual={_motion_summary(s.still_prompt)!r}")
            if s.motion_prompt:
                bits.append(f"motion={_motion_summary(s.motion_prompt)!r}")
            prev_lines.append("- " + " ".join(bits))
        lines.append(
            "ALREADY DIRECTED (for continuity — advance the visual action from the previous shot, "
            "vary framing and camera_angle by >= 30°, and preserve the 180-degree line of action "
            "without flipping camera_side left<->right across multi-character cuts in the same "
            "setting unless bridged by a 'center' or wide establishing shot):\n"
            + "\n".join(prev_lines)
        )
    if current_wardrobe:
        lines.append(f"CURRENT WARDROBE STATE: {current_wardrobe}")
    if previous:
        last_set = (previous[-1].setting or "").strip().casefold()
        if last_set:
            active_pp: dict[str, PropPlacement] = {}
            for prev_s in previous:
                if not prev_s.is_flashback and prev_s.type is not ShotType.BROLL:
                    if (prev_s.setting or "").strip().casefold() == last_set:
                        active_pp.update(prev_s.prop_placements)
                    else:
                        active_pp.clear()
            if active_pp:
                summary = ", ".join(f"{pid}={pl.value}" for pid, pl in active_pp.items())
                lines.append(f"ACTIVE PROP PLACEMENTS (set '{previous[-1].setting}'): {summary}")
    if cast_wardrobes and len(manifest.characters) > 1:
        active_states = ", ".join(
            f"{cid}={tracker.current}" for cid, tracker in cast_wardrobes.items() if tracker.current
        )
        if active_states:
            lines.append(f"CURRENT WARDROBE BY CHARACTER: {active_states}")
    total = manifest.duration or 1.0
    scene_positions = _scene_beat_map(manifest.shots, bible)
    shot_tempo = analysis.tempo_bpm if analysis is not None and analysis.tempo_bpm > 0 else None
    shot_genre = (
        analysis.genre.genre if analysis is not None and analysis.genre is not None else None
    )
    shot_lines = []
    last_pace = (
        pace_label(previous[-1].intensity, tempo_bpm=shot_tempo, genre=shot_genre)
        if previous
        else None
    )
    has_fast_lipsync = False
    has_upbeat_lipsync = False
    has_section_set_constraints = False
    batch_absent_stems: set[StemAutopsyStem] = set()
    for s in batch:
        pace = pace_label(s.intensity, tempo_bpm=shot_tempo, genre=shot_genre)
        pace_note = f"pace={pace}" + (
            f" (was {last_pace})" if last_pace is not None and pace != last_pace else ""
        )
        last_pace = pace
        if s.type is ShotType.LIPSYNC and (
            (shot_tempo is not None and shot_tempo >= 105.0 and s.intensity >= 0.45)
            or (shot_tempo is not None and shot_tempo >= 118.0 and s.intensity >= 0.35)
            or s.intensity >= 0.60
        ):
            has_upbeat_lipsync = True
        density_hint = ""
        if s.type is ShotType.LIPSYNC and (s.lyrics or "").strip():
            syl_rate = tuning_mod.shot_syllable_rate(s.lyrics, s.duration)
            if syl_rate > 0.0:
                density_hint = f" vocal_density={syl_rate:.1f}syl/s"
                if syl_rate >= 3.5:
                    has_fast_lipsync = True
        singer_hint = ""
        if video_style is VideoStyle.LIPSYNC and len(manifest.characters) > 1:
            resolved_singers = _resolve_shot_singers(
                s,
                analysis,
                manifest.characters,
                voice_map,
                solo_vocals=solo_vocals,
            )
            if len(resolved_singers) >= 2:
                joined = ", ".join(repr(cid) for cid in resolved_singers)
                finale_note = (
                    " unison_finale=true (include full active cast on camera)"
                    if _is_unison_finale_section(s.section)
                    else ""
                )
                singer_hint = f"vocal='together' singers=[{joined}]{finale_note} "
            elif len(resolved_singers) == 1:
                if s.type is ShotType.LIPSYNC:
                    solo_label = "solo verse" if _is_solo_verse_section(s.section) else "solo vocal"
                    solo_guard = (
                        f" ({solo_label}: prefer single-performer framing, or place any silent "
                        "listener turned in soft side profile so only the vocalist faces camera)"
                    )
                else:
                    solo_guard = ""
                singer_hint = f"vocal='solo' singer={resolved_singers[0]!r}{solo_guard} "
            elif not solo_vocals and s.section and section_cue(s.section)[0]:
                sec_chars = _characters_in_text(s.section, manifest.characters)
                if sec_chars:
                    singer_hint = f"vocal='solo' singer={sec_chars[0]!r} "
        stem_hint = ""
        if analysis is not None and analysis.stems is not None:
            active_stems = active_stems_in_span(analysis.stems, s.start, s.end)
            if active_stems:
                stem_hint = f" stems=[{', '.join(active_stems)}]"
        shot_presence = resolve_stem_presence(analysis, start=s.start, end=s.end)
        if shot_presence.known:
            present_str = ", ".join(shot_presence.present_stems) or "none"
            stem_hint += f" present_stems=[{present_str}]"
            if shot_presence.absent_stems:
                stem_hint += f" absent_stems=[{', '.join(shot_presence.absent_stems)}]"
                batch_absent_stems.update(shot_presence.absent_stems)
        opening_flag = "opening=true " if s.is_opening_at(opening_seconds) else ""
        scene_hint = ""
        if s.id in scene_positions:
            pos_in_scene, total_in_scene, assigned_beat = scene_positions[s.id]
            if total_in_scene >= 2:
                scene_hint = f"scene_shot={pos_in_scene}/{total_in_scene} "
            if assigned_beat:
                scene_hint += f"scene_beat={assigned_beat!r} "
        cue_bundle = _collect_shot_musical_cues(s, analysis)
        extra_tail = ""
        if cue_bundle.cues:
            extra_tail += " cues=[" + "; ".join(cue_bundle.cues[:4]) + "]"
        if cue_bundle.editorial_lock:
            extra_tail += " editorial_lock=true"
        if s.coverage_group:
            extra_tail += f" coverage_group={s.coverage_group} required_framing={s.framing.value}"
        if s.type is ShotType.PERFORMANCE and s.lock_mouth and video_style is VideoStyle.LIPSYNC:
            extra_tail += (
                " lock_mouth=true (wide or non-frontal action framing; avoid frontal"
                " close_up/medium_close)"
            )
        if s.duration <= prompts.MIN_AUTO_FLF2V_SECONDS + 1e-6:
            extra_tail += " short_clip=true (<=1.5s: 1 instant beat, <=15 words, avoid wide)"
        allowed_sets = allowed_sets_for_section(manifest, s.section)
        if allowed_sets:
            has_section_set_constraints = True
            extra_tail += " allowed_sets=[" + ", ".join(repr(n) for n in allowed_sets) + "]"
        shot_lines.append(
            f"- id={s.id} {opening_flag}section={s.section or '(instrumental lead-in)'!r} "
            f"{scene_hint}{singer_hint}at={_clock(s.start)} "
            f"({s.start / total:.0%} through the song) "
            f"type={s.type.value} duration={s.duration:.1f}s intensity={s.intensity:.2f} "
            f"{pace_note}{density_hint}{stem_hint} "
            f"lyrics={s.lyrics or '(instrumental)'!r}{extra_tail}"
        )
    lines.append("SHOTS\n" + "\n".join(shot_lines))
    if has_section_set_constraints:
        lines.append(
            "SECTION SET CONTINUITY: For shots listing allowed_sets=[...], stage the shot and "
            "write still_scene and motion_action inside one of those declared sets (unless "
            "is_flashback=true) so prose and Setting stay consistent."
        )
    if any(s.duration <= prompts.MIN_AUTO_FLF2V_SECONDS + 1e-6 for s in batch):
        lines.append(
            "SHORT-CLIP MOTION GUIDANCE (shots marked short_clip=true, <= 1.5s): "
            "Write ONE instantaneous, single-beat physical motion (<= 15 words, 1 sentence) "
            "with no sequential phases ('then', 'first half', 'the instant') and no slow extended "
            "dolly/crane travel; favor tight or medium framing over wide compositions."
        )
    if has_fast_lipsync:
        lines.append(
            "RAPID VOCAL DELIVERY GUIDANCE (vocal_density >= 3.5 syl/s): "
            "Keep the performer's face and mouth clearly visible and stably tracked in close_up "
            "or medium_close framing while directing assertive, beat-locked vocal/rap performance "
            "(rhythmic head nods, expressive brows, leaning into punchlines, and grounded "
            "shoulders with hands relaxed at the sides out of frame rather than stiff spoken "
            "recitation)."
        )
    if has_upbeat_lipsync:
        tempo_note = f"tempo={shot_tempo:.0f} BPM, " if shot_tempo is not None else ""
        lines.append(
            f"UPBEAT / RHYTHMIC LIP-SYNC GUIDANCE ({tempo_note}elevated energy): "
            "On active lipsync shots, keep the performer's eyes open and engaged with grounded, "
            "beat-locked upper-body rhythm (natural head nods, subtle torso sway, responsive "
            "brows, and breath phrasing); avoid rigid frozen holds or closed-eye trance postures."
        )
    if stationary_lipsync:
        lines.append(
            "STATIONARY LIP-SYNC PROFILE GUIDANCE: For lipsync shots routed to a stationary "
            "camera profile (supports_camera_motion=false), stage still_prompt in a poised, "
            "planted upper-torso stance (never 'mid-stride' walking toward the lens on chest-up "
            "portraits) and keep motion_prompt anchored to a held frame with natural singing, "
            "open engaged eyes, expressive brows matching the section's emotion, subtle breathing, "
            "and grounded upper-body rhythm/head poise matching the song's tempo and energy "
            "(never a rigid frozen hold)—avoid walking, striding, or active camera travel (pan, "
            "dolly, crane, tracking, retreating, or orbit). Reserve walking, striding, and "
            "retreating-camera tracking shots for 'performance' shots instead. Compensate for "
            "the held camera across consecutive stationary lipsync shots by deliberately varying "
            "framing (close_up vs. medium_close), camera angle (>=30 degrees), off-center "
            "placement (left vs. right third), head angle (frontal vs. slight three-quarter), "
            "and background/lighting depth so back-to-back singing shots never repeat the same "
            "static portrait."
        )
    if opening_seconds > 0.0 and any(s.is_opening_at(opening_seconds) for s in batch):
        if video_style is VideoStyle.VISUAL:
            lines.append(
                f"OPENING HOOK PRIORITY (first {opening_seconds:g}s, shots marked opening=true): "
                "Establish the film's visual world immediately with a striking, specific hero "
                "motif in close_up or medium_close framing and dramatic light; avoid slow plain "
                "establishing b-roll."
            )
        else:
            vocal_onset = _first_vocal_onset_seconds(analysis, manifest.shots)
            vocal_rule = (
                " Show active on-camera singing (type=lipsync, face_visibility=frontal) by 0:10 "
                f"(vocals begin at {_clock(vocal_onset)})."
                if (
                    video_style is VideoStyle.LIPSYNC
                    and vocal_onset is not None
                    and vocal_onset < OPENING_VOCAL_DEADLINE_SECONDS
                )
                else ""
            )
            lines.append(
                f"OPENING HOOK PRIORITY (first {opening_seconds:g}s, shots marked opening=true): "
                "Establish the character and world immediately with a striking visual hook. "
                "Show the artist/lead character's face clearly (face_visibility=frontal or "
                "three_quarter, close_up or medium_close) within the first 0:05; NEVER open with "
                f"faceless abstract/text cards or lingering empty establishing b-roll.{vocal_rule}"
            )
    if video_style is not VideoStyle.VISUAL:
        first_chorus_t = _first_chorus_start_seconds(analysis, manifest.shots)
        if first_chorus_t is not None and any(s.start < first_chorus_t for s in batch):
            lines.append(
                f"PRE-CHORUS CUTAWAY PACING (before {_clock(first_chorus_t)}): Keep any "
                f"character-free b-roll cutaways short and punchy "
                f"(<= {PRE_CHORUS_CUTAWAY_MAX_SECONDS:g}s) "
                "so viewer focus stays anchored to the performer before the first chorus."
            )
    is_final_batch = bool(manifest.shots and batch and batch[-1].id == manifest.shots[-1].id)
    has_outro_tail = (
        analysis is not None
        and analysis.cut_features is not None
        and analysis.cut_features.tail_start is not None
        and any(s.end > analysis.cut_features.tail_start for s in batch)
    )
    if is_final_batch or has_outro_tail:
        lines.append(
            "HIT-ALIGNED ENDING RETENTION (final shot / outro): Maintain active visual motion "
            "right into a crisp cut on the song's final musical hit or downbeat — never linger "
            "on static atmospheric outro holds."
        )
    if allow_multicut:
        lines.append(
            "MONTAGE MODE ENABLED: For high-energy spans (>= 4s), you may set allow_cuts=true and "
            "write timestamped multi-angle beats (e.g. '0-2s: overhead... 2-4s: low angle...') "
            "with hard cuts between distinct angles."
        )
    if grounding_rules := prompts.format_instrument_grounding_rules(batch_absent_stems):
        lines.append(grounding_rules)
    if video_style is VideoStyle.VISUAL:
        shots_system = prompts.VISUAL_SHOTS_SYSTEM
    elif video_style is VideoStyle.NARRATIVE:
        shots_system = f"{prompts.SHOTS_SYSTEM}\n\n{prompts.NARRATIVE_SHOTS_ADDENDUM}"
    else:
        shots_system = prompts.SHOTS_SYSTEM
    # Emit structured cache boundaries: static Bible/cast/sets/props prefix is cacheable,
    # while per-batch continuity and shot details remain dynamic.
    if stable_batch_cache_prefix:
        split_idx = static_end_idx
    else:
        split_idx = next(
            (i for i, chunk in enumerate(lines) if chunk.startswith("SHOTS\n")),
            len(lines),
        )
    static_prefix = "\n\n".join(lines[:split_idx])
    dynamic_suffix = "\n\n".join(lines[split_idx:])
    batch_blocks = [
        *([] if not static_prefix else [text_block(static_prefix, cacheable=True)]),
        *([] if not dynamic_suffix else [text_block(dynamic_suffix, cacheable=False)]),
    ]
    reply = call_complete_json(
        llm,
        system=shots_system,
        content=batch_blocks or [text_block("\n\n".join(lines))],
        schema=ShotBatchReply,
        cache_system=stable_batch_cache_prefix,
    )
    return {item.id: item for item in reply.shots}


def _apply_rule_based_with_set(
    shot: Shot,
    bible: VisualBible,
    raw_setting: str,
    *,
    raw_props: Sequence[str] = (),
    raw_framing: Framing | None = None,
    characters: dict[str, Character] | None = None,
    broll_variant: int | None = None,
) -> None:
    """Apply rule-based direction while keeping a valid set (and b-roll props) from the bible."""
    shot.composited_surface = None
    if shot.type is ShotType.BROLL:
        apply_rule_based_cutaway(
            shot,
            bible,
            raw_setting=raw_setting,
            raw_props=raw_props,
            preferred_framing=raw_framing,
            characters=characters,
            variant=broll_variant,
        )
        return
    shot.setting = _resolve_set(bible, raw_setting, shot.id)
    shot.allow_cuts = False
    shot.props = []
    _apply_rule_based(shot, bible=bible, preferred_framing=raw_framing)


def _broll_mentions_cast(text: str, characters: dict[str, Character] | None) -> list[str]:
    """Cast ids explicitly placed in a b-roll prompt by name, role phrase, or snake_case id."""
    if not text or not characters:
        return []
    cleaned = _NEGATED_PEOPLE_RE.sub("", text.strip())
    if not cleaned:
        return []
    found = _characters_in_text(cleaned, characters, proper_noun_only=True)
    for role_cid in _descriptive_role_mentions(cleaned, characters):
        if role_cid not in found:
            found.append(role_cid)
    for cid, char in characters.items():
        if cid in found:
            continue
        if "_" in cid and re.search(rf"\b{re.escape(cid)}\b", cleaned):
            found.append(cid)
            continue
        full_name = (char.name or "").strip()
        words = full_name.split()
        # Multi-word declared character names (e.g. "young drummer", "lead guitarist") can be
        # matched case-insensitively with negligible false-positive risk.
        if len(words) >= 2 and re.search(
            rf"\b{re.escape(full_name)}\b", cleaned, flags=re.IGNORECASE
        ):
            found.append(cid)
            continue
        # Single-word agent/role names/IDs (e.g. "the narrator", "drummer's") matched when
        # anchored by a determiner or possessive so common words like "dawn" or "grace" stay safe.
        # Capitalized single-word declared names are proper names (already matched above by
        # proper-noun casing), so their lowercase homonyms ("the river", "the amber glow")
        # never count as cast mentions.
        if len(words) == 1 and full_name[:1].isupper():
            continue
        for token in (full_name, cid):
            if (
                token
                and " " not in token
                and "_" not in token
                and _AGENT_ROLE_SUFFIX_RE.match(token)
                and re.search(
                    rf"(?:\b(?:the|a|an|this|that)\s+{re.escape(token)}\b"
                    rf"|\b{re.escape(token)}(?:'s|’s)\b)",
                    cleaned,
                    flags=re.IGNORECASE,
                )
            ):
                found.append(cid)
                break
    return found


_LEADING_MACRO_PROMPT_RE = re.compile(
    r"^\s*(?:(?:tight|extreme|tactile)\s+)?(?:(medium[\s-]close)|close(?:[\s-]up)?)\s+macro\b",
    re.IGNORECASE,
)


def _is_non_overridable_staging(shot: Shot, target: Framing) -> bool:
    """True when overriding ``shot.framing`` to ``target`` would break inherent staging.

    Editorial framing rules stay active for ordinary shots, skipping only staging whose
    visual meaning depends on its scale:
    - hands-only / macro detail inserts when an editorial rule would widen them;
    - distant-subject / overhead / rear / silhouette wides when a rule would tighten them.
    """
    cur_framing = (
        shot.spec.framing
        if shot.spec is not None and shot.spec.framing is not None
        else shot.framing
    )
    if target is cur_framing:
        return False
    widening = _TIGHT_TO_WIDE.index(target) > _TIGHT_TO_WIDE.index(cur_framing)
    tightening = _TIGHT_TO_WIDE.index(target) < _TIGHT_TO_WIDE.index(cur_framing)
    if shot.spec is not None:
        if widening and shot.spec.face_visibility is FaceVisibilityMode.HANDS_DETAIL:
            return True
        if tightening and shot.type is not ShotType.LIPSYNC:
            if shot.spec.is_distant_subject is True or (
                shot.spec.camera_angle is CameraAnglePreset.OVERHEAD and cur_framing is Framing.WIDE
            ):
                return True
            if cur_framing is Framing.WIDE and shot.spec.face_visibility in (
                FaceVisibilityMode.REAR,
                FaceVisibilityMode.SILHOUETTE,
            ):
                return True
    raw = (
        shot.spec.still_scene
        if shot.spec is not None and shot.spec.still_scene
        else (shot.still_prompt or "")
    ).strip()
    if not raw:
        return False
    if widening and (prompts.is_hands_detail_prompt(raw) or prompts.is_macro_detail_prompt(raw)):
        return True
    if tightening and shot.type is not ShotType.LIPSYNC:
        if prompts.is_distant_subject_prompt(raw) or prompts.is_overhead_wide_prompt(raw):
            return True
        if cur_framing is Framing.WIDE and (
            prompts.is_rear_view_prompt(raw) or prompts.is_silhouette_prompt(raw)
        ):
            return True
    return False


_NON_FACE_LIPSYNC_ANGLE_RE = re.compile(
    r"\b(?:"
    r"aerial|overhead|top[\s-]+down|bird'?s[\s-]+eye|directly\s+above|"
    r"rear(?:\s+(?:view|angle|shot|three[\s-]?quarter|3/4))?|"
    r"back[\s-]+(?:view|angle|shot)|from\s+behind|over[\s-]+(?:the[\s-]+)?shoulder|ots|"
    r"facing\s+away|silhouett(?:es?|ed|ing)"
    r")\b",
    re.IGNORECASE,
)


def is_non_facial_lipsync_staging(camera_angle: str, still_prompt: str) -> bool:
    """True when camera angle or still prompt stages a view where a singing mouth cannot be seen."""
    angle = (camera_angle or "").strip()
    raw = (still_prompt or "").strip()
    if angle and _NON_FACE_LIPSYNC_ANGLE_RE.search(angle):
        return True
    if not raw:
        return False
    return bool(
        prompts.is_rear_view_prompt(raw)
        or prompts.is_silhouette_prompt(raw)
        or prompts.is_overhead_wide_prompt(raw)
        or prompts.is_hands_detail_prompt(raw)
        or prompts.is_distant_subject_prompt(raw)
    )


def reconcile_empty_scene_lipsync_shot(
    shot: Shot,
    *,
    characters: dict[str, Character] | None = None,
    has_other_lipsync: bool = True,
    raw_still: str | None = None,
) -> bool:
    """Convert an explicitly empty/unoccupied ``LIPSYNC`` shot to uninhabited ``BROLL``.

    Prevents forcing a singing figure into an empty room, hallway, or aisle shot when the
    visual prompts explicitly depict an unoccupied environment with no human subject present.
    Preserves ``LIPSYNC`` when ``has_other_lipsync`` is False so a vocal track is never reduced
    to zero lip-sync shots.
    """
    if shot.type is not ShotType.LIPSYNC or not has_other_lipsync:
        return False
    check_still = raw_still if raw_still is not None else shot.still_prompt
    if not is_empty_unoccupied_scene(check_still, shot.motion_prompt, characters):
        return False
    log.info(
        "%s: converting explicitly empty-scene lipsync shot to uninhabited broll",
        shot.id,
    )
    shot.type = ShotType.BROLL
    shot.character = None
    shot.characters = []
    shot.singers = []
    shot.wardrobe = None
    shot.character_wardrobes = {}
    shot.lock_mouth = False
    shot.requires_audio_input = False
    update_shot_spec(
        shot,
        face_visibility=FaceVisibilityMode.NONE,
        mouth_state=MouthStateMode.NONE,
        contains_people=False,
        is_uninhabited=True,
        subject_locomotion="stationary",
        smile_intended=None,
        expected_open_mouth=None,
        expected_extra_faces=None,
        ensemble_stage=None,
    )
    reconcile_shot_framing_from_prompt(shot, lipsync_widest=None, raw_still=check_still)
    return True


# Typed motion facts (``ShotSpec.motion_facts``) answer what the prose stages; these guards read
# them instead of word lists, and do nothing when the facts are missing or describe older prose.
_ZONE_MIN_FRAMING: dict[ActionZone, Framing] = {
    ActionZone.WAIST: Framing.MEDIUM,
    ActionZone.FULL_BODY: Framing.MEDIUM,
}


def reconcile_empty_performance_shot(shot: Shot) -> bool:
    """Convert a faceless ``PERFORMANCE`` shot whose facts report nobody in frame into ``BROLL``.

    Rendering it as a performance still would force the image model to invent a singer, so the
    cast, wardrobe and mouth lock are dropped and the shot is marked uninhabited.
    """
    if shot.type is not ShotType.PERFORMANCE or shot.user_locked_type:
        return False
    spec = shot.spec
    if spec is None or spec.face_visibility is not FaceVisibilityMode.NONE:
        return False
    facts = current_motion_facts(spec)
    reports_empty = (facts is not None and facts.people_visible is False) or (
        spec.contains_people is False
    )
    if not reports_empty:
        return False
    log.info("%s: performance shot reports no one in frame; converting to broll", shot.id)
    shot.type = ShotType.BROLL
    shot.character = None
    shot.characters = []
    shot.singers = []
    shot.wardrobe = None
    shot.character_wardrobes = {}
    shot.lock_mouth = False
    shot.requires_audio_input = False
    update_shot_spec(
        shot,
        face_visibility=FaceVisibilityMode.NONE,
        mouth_state=MouthStateMode.NONE,
        contains_people=False,
        is_uninhabited=True,
        subject_locomotion="stationary",
        smile_intended=None,
        expected_open_mouth=None,
        expected_extra_faces=None,
        ensemble_stage=None,
    )
    return True


def _motion_facts_framing_target(shot: Shot, lipsync_widest: Framing | None) -> Framing | None:
    """Framing the reported action zone needs, or ``None`` when the current framing already fits.

    Waist-level instruments and marching crop into jerky torso fragments in a close-up. Lip-sync
    shots never widen past ``lipsync_widest`` (default ``medium_close``) so the mouth stays
    drivable, and coverage takes keep their required framing.
    """
    facts = current_motion_facts(shot.spec)
    if facts is None or facts.action_zone is None or shot.coverage_group:
        return None
    target = _ZONE_MIN_FRAMING.get(facts.action_zone)
    if target is None:
        return None
    if shot.type is ShotType.LIPSYNC:
        ceiling = lipsync_widest or Framing.MEDIUM_CLOSE
        if _TIGHT_TO_WIDE.index(ceiling) < _TIGHT_TO_WIDE.index(target):
            target = ceiling
    if _TIGHT_TO_WIDE.index(target) <= _TIGHT_TO_WIDE.index(shot.framing):
        return None
    return target


def reconcile_polyphonic_solo_lipsync_shot(
    shot: Shot,
    *,
    analysis: Analysis | None = None,
    poly_spans: Sequence[TimeSpan] | None = None,
    has_other_lipsync: bool = True,
    lyrics_text: str = "",
    exempt_sections: Collection[str] | None = None,
    characters: dict[str, Character] | None = None,
    solo_vocals: bool = False,
) -> bool:
    """Backstop: demote a solo ``LIPSYNC`` shot on a polyphonic window to ``PERFORMANCE``.

    Preserves ``LIPSYNC`` when ``user_locked_type`` is True, when 2+ singers are assigned
    (duet/ensemble shot), when the shot belongs to an explicit ensemble or stacked-vocal
    section, or when ``has_other_lipsync`` is False so a vocal track never drops to zero
    lip-sync shots.
    """
    if (
        shot.type is not ShotType.LIPSYNC
        or not has_other_lipsync
        or shot.user_locked_type
        or len(shot.singers) >= 2
        or (shot.section and exempt_sections and shot.section in exempt_sections)
        or _is_explicit_ensemble_section(shot.section, characters or {}, solo_vocals=solo_vocals)
    ):
        return False
    spans = poly_spans if poly_spans is not None else _polyphonic_vocal_spans(analysis, lyrics_text)
    poly_overlap, poly_shot_ratio, _poly_sung_ratio, is_poly = _shot_polyphony_metrics(
        shot, analysis, spans
    )
    if not is_poly:
        return False
    log.info(
        "%s: backstop demoting solo LIPSYNC shot to mouth-locked PERFORMANCE due to vocal "
        "polyphony (overlap=%.2fs, %.0f%% of shot)",
        shot.id,
        poly_overlap,
        100.0 * poly_shot_ratio,
    )
    _demote_shot_for_polyphony(shot)
    reconcile_shot_framing_from_prompt(shot, lipsync_widest=None)
    return True


def reconcile_lipsync_non_face_shot(shot: Shot, *, has_other_lipsync: bool) -> bool:
    """Demote an impossible non-facial ``LIPSYNC`` shot to mouth-locked ``PERFORMANCE``.

    Returns True when the shot was demoted. Preserves ``LIPSYNC`` when it is the sole
    lip-sync shot in the manifest.
    """
    if shot.type is not ShotType.LIPSYNC or not has_other_lipsync:
        return False
    if not is_non_facial_lipsync_staging(shot.camera_angle, shot.still_prompt):
        return False
    log.info(
        "%s: converting non-facial lipsync shot (angle=%r) to mouth-locked performance",
        shot.id,
        shot.camera_angle,
    )
    shot.type = ShotType.PERFORMANCE
    shot.singers = []
    shot.lock_mouth = True
    shot.requires_audio_input = False
    if shot.video_role is VideoRole.VOCAL_LIPSYNC_CLOSEUP:
        shot.video_role = None
    if shot.spec is not None and shot.spec.mouth_state is not MouthStateMode.CLOSED:
        update_shot_spec(shot, mouth_state=MouthStateMode.CLOSED)
    reconcile_shot_framing_from_prompt(shot, lipsync_widest=None)
    return True


def _shot_overlaps_any_vocals(shot: Shot, analysis: Analysis | None) -> bool:
    """True when ``shot`` overlaps any vocal window, vocal turn, or aligned lyric line."""
    if analysis is None or shot.end <= shot.start:
        return False
    if _shot_overlaps_vocals(shot, analysis, min_overlap=0.1):
        return True
    return any(
        min(shot.end, turn.end) - max(shot.start, turn.start) >= 0.1
        for turn in analysis.vocal_turns
        if turn.end > turn.start
    )


_ACTIVE_VOCAL_PROMPT_RE = re.compile(
    r"\b(?:sings?|singing|belts?|belting|raps?|rapping|whispers?|whispering|croons?|crooning|"
    r"chants?|chanting|vocal(?:s|\s+phrase)?|lyric(?:s)?|mouth(?:s|ing)?\s+(?:open|words))\b",
    re.IGNORECASE,
)
_SILENT_POSE_PROMPT_RE = re.compile(
    r"\b(?:jaw\s+set|lips?\s+closed|mouth\s+closed|nods?\s+(?:firmly|slowly|steadily|on)|"
    r"shoulders?\s+grooving|holds?\s+planted|stands?\s+silent|silent\s+gaze)\b",
    re.IGNORECASE,
)


def _shot_overlaps_aligned_lyrics(shot: Shot, analysis: Analysis | None) -> bool:
    if analysis is None or shot.end <= shot.start:
        return False
    return any(
        ln.text.strip()
        and ln.timing_source in ("aligned", "manual")
        and ln.start is not None
        and ln.end is not None
        and ln.end > ln.start
        and min(shot.end, ln.end) - max(shot.start, ln.start) >= 0.1
        for ln in analysis.lyric_lines
    )


def reconcile_lyricless_lipsync_shot(
    shot: Shot,
    *,
    analysis: Analysis | None = None,
    has_other_lipsync: bool = True,
) -> bool:
    """Demote a lyric-less ``LIPSYNC`` shot to mouth-locked ``PERFORMANCE``.

    Demotes when ``shot.lyrics`` is empty and either:
    (a) ``analysis`` carries aligned lyrics or vocal windows/turns AND the shot has valid timing
        with no overlap against any vocal window, vocal turn, or aligned lyric line;
    (b) ``analysis`` carries aligned lyric lines AND no aligned lyric line overlaps the shot
        while the prompt stages a silent pose without singing/vocal delivery (e.g. background
        wordless choir sustain); or
    (c) the shot's motion prompt explicitly stages a closed mouth or vocal hum.

    Preserves ``LIPSYNC`` when ``has_other_lipsync`` is False so a vocal track is never reduced
    to zero lip-sync shots.
    """
    if shot.type is not ShotType.LIPSYNC or not has_other_lipsync:
        return False
    if (shot.lyrics or "").strip():
        return False
    motion_text = (shot.video.prompt_override or shot.motion_prompt or "").strip()
    still_text = (shot.still.prompt_override or shot.still_prompt or "").strip()
    combined_prompt = f"{still_text} {motion_text}".strip()
    explicit_closed_hum = prompts.is_closed_mouth_hum_motion(
        motion_text
    ) or prompts.is_closed_mouth_hum_motion(still_text)
    explicit_breath_pause = bool(
        re.search(
            r"\b(?:between\s+phrases|catches?\s+(?:his|her|their)\s+breath)\b",
            motion_text,
            re.IGNORECASE,
        )
        and not re.search(
            r"\b(?:sings?|singing|belts?|belting|raps?|rapping)\b", motion_text, re.IGNORECASE
        )
    )
    has_aligned_lyrics = analysis is not None and any(
        ln.text.strip() and ln.timing_source in ("aligned", "manual") for ln in analysis.lyric_lines
    )
    has_vocal_or_lyric_data = analysis is not None and (
        bool(analysis.vocal_windows) or bool(analysis.vocal_turns) or has_aligned_lyrics
    )
    no_vocal_overlap = (
        has_vocal_or_lyric_data
        and shot.end > shot.start
        and not _shot_overlaps_any_vocals(shot, analysis)
    )
    wordless_non_singing_pose = (
        has_aligned_lyrics
        and shot.end > shot.start
        and not _shot_overlaps_aligned_lyrics(shot, analysis)
        and bool(_SILENT_POSE_PROMPT_RE.search(combined_prompt))
        and not bool(_ACTIVE_VOCAL_PROMPT_RE.search(combined_prompt))
    )
    if not (
        explicit_closed_hum
        or explicit_breath_pause
        or no_vocal_overlap
        or wordless_non_singing_pose
    ):
        return False
    reason = (
        "closed-mouth/hum motion"
        if explicit_closed_hum
        else (
            "between-phrase breath pause"
            if explicit_breath_pause
            else (
                "no vocal/lyric overlap"
                if no_vocal_overlap
                else "wordless vocal section with non-singing pose"
            )
        )
    )
    log.info(
        "%s: converting lyric-less lipsync shot (%s) to mouth-locked performance",
        shot.id,
        reason,
    )
    shot.type = ShotType.PERFORMANCE
    shot.singers = []
    shot.lock_mouth = True
    shot.requires_audio_input = False
    if shot.video_role is VideoRole.VOCAL_LIPSYNC_CLOSEUP:
        shot.video_role = None
    if shot.spec is not None and shot.spec.mouth_state is not MouthStateMode.CLOSED:
        update_shot_spec(shot, mouth_state=MouthStateMode.CLOSED)
    reconcile_shot_framing_from_prompt(shot, lipsync_widest=None)
    return True


_WIDE_SCALE_CONTEXT_RE = re.compile(
    r"\b(?:"
    r"full[\s-]+body|head[\s-]+to[\s-]+toe|"
    r"across\s+the\s+(?:room|hall|hallway|street|stage|floor|plaza|courtyard|rooftop|"
    r"alley|bridge|field|platform|ballroom|arena|corridor|deck)|"
    r"wide\s+(?:landscape|horizon|skyline|corridor|street|hallway|ballroom|stage|arena|vista)"
    r")\b",
    re.IGNORECASE,
)
_FACIAL_MICRODETAIL_GROUPS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:eyelashes|pupils?|irises?|"
        r"eye(?:s|lids?)\s+(?:half[\s-]?(?:closed|lowered|shut)|glistening|watering|wet|"
        r"narrowed|wide\s+open))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:lips?\s+(?:are\s+)?(?:softly\s+|slightly\s+)?"
        r"(?:parted|closed|pressed|trembling|open|curved)|"
        r"mouth\s+(?:is\s+)?(?:softly\s+|half[\s-]?)?(?:parted|open|closed))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:freckles?|pores?|"
        r"tear(?:s|drops?)?\s+(?:on|down|rolling|tracing)\s+(?:his|her|their|the)\s+cheeks?|"
        r"strands?\s+(?:of\s+hair\s+)?(?:lie\s+|fall\s+|falling\s+|brushing\s+)?"
        r"(?:on|across|off|against)\s+(?:his|her|their|the)\s+(?:cheek|face|jaw|brow)|"
        r"cheek(?:s|bones?)\s+(?:flushed|wet|catching))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:earrings?|studs?|hoops?|nose\s+ring|lip\s+ring|eyebrow\s+piercing)\s+"
        r"(?:catching|glinting|gleaming|shimmering|sparkling|dangling)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:(?:his|her|their)\s+|'s\s+)face\s+"
        r"(?:in\s+the\s+(?:left|right|center|foreground)|fills?|centered|framed\s+tightly)\b",
        re.IGNORECASE,
    ),
)
_SPATIAL_DEPTH_WIDE_RE = re.compile(
    r"\b(?:"
    r"far\s+across|"
    r"small\s+against\s+the|"
    r"in\s+the\s+far\s+(?:distance|background)"
    r")\b",
    re.IGNORECASE,
)
_SPATIAL_DEPTH_MEDIUM_RE = re.compile(
    r"\b(?:"
    r"across\s+the\s+(?:room|hall|hallway|street|stage|platform|floor|courtyard|rooftop|"
    r"alley|bridge|plaza|deck|balcony|field|warehouse)|"
    r"in\s+the\s+(?:distance|background)"
    r")\b",
    re.IGNORECASE,
)
_FULL_BODY_LOCOMOTION_RE = re.compile(
    r"\b(?:"
    r"mid[\s-]?step|mid[\s-]?stride|mid[\s-]?leap|mid[\s-]?kick|"
    r"(?:striding|walking|running|sprinting|leaping)\s+"
    r"(?:across|onto|down|through|away|up|toward)"
    r")\b",
    re.IGNORECASE,
)
_CLOSEUP_FACE_ANCHOR_RE = re.compile(
    r"\b(?:close[\s-]?up|head[\s-]+and[\s-]+shoulders|portrait|face\s+fills|"
    r"eyes?|lips?|cheek|chin|eyelashes|jawline)\b",
    re.IGNORECASE,
)
_AERIAL_WIDE_ANGLE_RE = re.compile(
    r"\b(?:aerial|bird'?s[\s-]+eye|extreme\s+wide|distant\s+wide)\b",
    re.IGNORECASE,
)
_HIGH_ELEVATION_RE = re.compile(
    r"^\s*overhead\s*$|"
    r"\b(?:"
    r"high[\s-]+(?:angle|aerial|elevated|wide|oblique|downward|three[\s-]?quarter|3/4)|"
    r"overhead\s+(?:view|angle|shot|camera|frame|framing|wide|perspective)|"
    r"top[\s-]+down|bird'?s[\s-]+eye|"
    r"looking\s+(?:steeply\s+|straight\s+)?down(?:ward)?|"
    r"from\s+(?:high\s+)?above"
    r"(?!\s+(?:just\s+)?(?:the\s+|his\s+|her\s+|their\s+)?(?:head|hair|crown|brow|shoulders?)\b)"
    r")\b",
    re.IGNORECASE,
)
_LOW_ELEVATION_RE = re.compile(
    r"\b(?:"
    r"low[\s-]+(?:angle|oblique|wide|upward|rear|three[\s-]?quarter|3/4|frontal)|"
    r"worm'?s[\s-]+eye|ground[\s-]+level|floor[\s-]+level|knee[\s-]+height|ankle[\s-]+level|"
    r"looking\s+(?:slightly\s+)?up(?:ward)?|"
    r"from\s+(?:slightly\s+)?below"
    r"(?!\s+(?:the\s+|his\s+|her\s+|their\s+)?(?:chin|jaw|collarbone|chest|waist)\b)"
    r")\b",
    re.IGNORECASE,
)


def _elevation_polarity(text: str) -> Literal["high", "low"] | None:
    if not text:
        return None
    has_high = bool(_HIGH_ELEVATION_RE.search(text))
    has_low = bool(_LOW_ELEVATION_RE.search(text))
    if has_high and not has_low:
        return "high"
    if has_low and not has_high:
        return "low"
    return None


def _has_wide_facial_microdetail_contradiction(shot: Shot, raw_prompt: str) -> bool:
    if shot.framing is not Framing.WIDE or not shot.type.shows_singer or not raw_prompt:
        return False
    if (
        prompts.is_distant_subject_prompt(raw_prompt)
        or prompts.is_silhouette_prompt(raw_prompt)
        or prompts.is_overhead_wide_prompt(raw_prompt)
        or _WIDE_SCALE_CONTEXT_RE.search(raw_prompt)
    ):
        return False
    hits = sum(1 for pat in _FACIAL_MICRODETAIL_GROUPS if pat.search(raw_prompt))
    return hits >= 2


def _closeup_spatial_target(shot: Shot, raw_prompt: str) -> Framing | None:
    if (
        shot.framing is not Framing.CLOSE_UP
        or shot.type is ShotType.LIPSYNC
        or not shot.type.shows_singer
        or not raw_prompt
    ):
        return None
    if prompts.infer_opening_framing(raw_prompt) is not None:
        return None
    if prompts.is_hands_detail_prompt(raw_prompt) or prompts.is_macro_detail_prompt(raw_prompt):
        return None
    if _SPATIAL_DEPTH_WIDE_RE.search(raw_prompt):
        return Framing.WIDE
    if _SPATIAL_DEPTH_MEDIUM_RE.search(raw_prompt) and not _CLOSEUP_FACE_ANCHOR_RE.search(
        raw_prompt
    ):
        return Framing.MEDIUM
    if _FULL_BODY_LOCOMOTION_RE.search(raw_prompt) and not _CLOSEUP_FACE_ANCHOR_RE.search(
        raw_prompt
    ):
        return Framing.MEDIUM
    return None


def detect_framing_contradictions(shot: Shot) -> list[str]:
    """Return generalized framing/angle contradiction codes found on ``shot`` (read-only)."""
    raw = (shot.still_prompt or "").strip()
    angle = (shot.camera_angle or "").strip()
    findings: list[str] = []

    if _has_wide_facial_microdetail_contradiction(shot, raw):
        findings.append("wide_facial_microdetail")

    if _closeup_spatial_target(shot, raw) is not None:
        findings.append("closeup_spatial_locomotion")

    if (
        shot.type is not ShotType.LIPSYNC
        and shot.framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
        and angle
        and _AERIAL_WIDE_ANGLE_RE.search(angle)
        and prompts.infer_opening_framing(raw) not in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
    ):
        findings.append("aerial_tight_framing")

    angle_pol = _elevation_polarity(angle)
    prompt_pol = _elevation_polarity(raw[:160])
    if angle_pol is not None and prompt_pol is not None and angle_pol != prompt_pol:
        findings.append("vertical_elevation_conflict")

    return findings


def reconcile_shot_framing_from_prompt(
    shot: Shot,
    *,
    lipsync_widest: Framing | None = None,
    raw_still: str | None = None,
) -> Framing:
    """Reconcile ``shot.framing`` and ``shot.camera_angle`` against ``shot.still_prompt``.

    Guards against false positives (e.g. ``wide eyes`` in a close-up stays ``CLOSE_UP``),
    resolves framing/angle contradictions (wide + intimate facial micro-details, close-up +
    spatial depth/full-body locomotion, aerial angle + tight framing, and opposite vertical
    elevations), and respects ``lipsync_widest`` on ``LIPSYNC`` shots.
    """
    raw = (raw_still if raw_still is not None else (shot.still_prompt or "")).strip()
    angle = (shot.camera_angle or "").strip()

    # Resolve opposite vertical elevation between camera_angle and still_prompt's opening clause
    # by letting still_prompt's explicit elevation govern without a conflicting header.
    angle_pol = _elevation_polarity(angle)
    prompt_pol = _elevation_polarity(raw[:160])
    if angle_pol is not None and prompt_pol is not None and angle_pol != prompt_pol:
        log.info(
            "%s: clearing contradictory camera_angle %r (%s) in favor of still_prompt (%s)",
            shot.id,
            shot.camera_angle,
            angle_pol,
            prompt_pol,
        )
        shot.camera_angle = ""
        angle = ""

    opening = prompts.infer_opening_framing(raw)
    new_framing = shot.framing
    if opening is not None:
        target = opening
        if (
            shot.type is ShotType.LIPSYNC
            and lipsync_widest is not None
            and _TIGHT_TO_WIDE.index(target) > _TIGHT_TO_WIDE.index(lipsync_widest)
        ):
            target = lipsync_widest
        if target is not new_framing:
            log.info(
                "%s: reconciling shot.framing %s -> %s from opening still_prompt clause",
                shot.id,
                new_framing.value,
                target.value,
            )
            new_framing = target
    elif shot.type is not ShotType.LIPSYNC:
        if (
            new_framing is not Framing.WIDE
            and prompts.effective_shot_framing(shot, raw) is Framing.WIDE
        ):
            new_framing = Framing.WIDE
        elif shot.type is ShotType.BROLL and new_framing is Framing.WIDE:
            macro_match = _LEADING_MACRO_PROMPT_RE.search(raw)
            if macro_match:
                new_framing = Framing.MEDIUM_CLOSE if macro_match.group(1) else Framing.CLOSE_UP

    # Contradiction 1: WIDE framing paired with intimate facial micro-details -> tighten to
    # MEDIUM_CLOSE so framing rules and facial detail cues align. Clear any conflicting aerial
    # angle so Contradiction 3 cannot re-widen an intimate facial shot back to WIDE.
    if new_framing is not shot.framing:
        update_shot_spec(shot, framing=new_framing)
    if _has_wide_facial_microdetail_contradiction(shot, raw):
        log.info(
            "%s: tightening shot.framing wide -> medium_close due to intimate facial micro-details",
            shot.id,
        )
        new_framing = Framing.MEDIUM_CLOSE
        update_shot_spec(shot, framing=new_framing)
        if angle and _AERIAL_WIDE_ANGLE_RE.search(angle):
            shot.camera_angle = ""
            angle = ""
            update_shot_spec(shot, camera_angle=CameraAnglePreset.EYE_LEVEL)

    # Contradiction 2: CLOSE_UP with no explicit tight cue but multi-subject spatial depth or
    # full-body locomotion -> widen to MEDIUM or WIDE.
    spatial_target = _closeup_spatial_target(shot, raw)
    if spatial_target is not None:
        log.info(
            "%s: widening shot.framing close_up -> %s due to spatial depth / full-body locomotion",
            shot.id,
            spatial_target.value,
        )
        new_framing = spatial_target
        update_shot_spec(shot, framing=new_framing)
    facts_target = _motion_facts_framing_target(shot, lipsync_widest)
    if facts_target is not None:
        log.info(
            "%s: widening shot.framing %s -> %s for the reported waist/full-body action",
            shot.id,
            new_framing.value,
            facts_target.value,
        )
        new_framing = facts_target
        update_shot_spec(shot, framing=new_framing)

    # Contradiction 3: aerial/overhead wide camera_angle paired with tight non-lipsync framing.
    if (
        shot.type is not ShotType.LIPSYNC
        and new_framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
        and angle
        and _AERIAL_WIDE_ANGLE_RE.search(angle)
        and opening not in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
    ):
        log.info(
            "%s: widening shot.framing %s -> wide for aerial/distant camera_angle %r",
            shot.id,
            new_framing.value,
            angle,
        )
        new_framing = Framing.WIDE
        update_shot_spec(shot, framing=new_framing)

    return shot.framing


_FRAMING_NOUN_CORE = (
    r"(?:\b(?:an?|the)\s+)?\b(?:extreme\s+wide|establishing\s+wide|wide\s+(?:establishing\s+)?shot|"
    r"wide\s+establishing|full[- ]body(?:\s+shot)?|medium\s+wide|medium\s+shot|"
    r"waist[- ]up|medium\s+close[- ]up|chest[- ]up|head[- ]and[- ]shoulders|"
    r"extreme\s+close[- ]up|tight\s+close[- ]up|close[- ]up)\b"
)
_SPEC_FRAMING_CLAUSE_RE = re.compile(
    r"(?:,\s*)?(?:\b(?:framed|cropped)\s+)?\bfrom\s+(?:the|his|her|their)\s+"
    r"(?:upper\s+)?(?:waist|chest|shoulders?|hips?|knees?)\s+up\b"
    r"|" + _FRAMING_NOUN_CORE + r"\s+of\b"
    r"|(?:(?:,\s*|\b)(?:with|in)\s+)?" + _FRAMING_NOUN_CORE + r"(?!\s+of\b)",
    re.IGNORECASE,
)
_SPEC_MOUTH_CLAUSE_RE = re.compile(
    r"(?:(?:,\s*|\b)(?:(?:and|but|then|or|nor)(?:,\s*|\s+)(?:(?:as|while|with|during|without|never)\s+)?|"
    r"(?:with|as|while|during|without|never)\s+)|,\s*)?"
    r"(?:(?:\b(?:the\s+(?:[a-z]{1,24}\s+){0,2}[a-z]{1,24}|"
    r"(?!(?:and|but|then|or|nor|as|while|with|during|without|never)\b)[a-z]{1,24})\s+)?"
    r"(?:\b[a-z]{1,24}ly\s+)?\bkeeps?\s+|\bkeeping\s+)?"
    r"(?:\b(?:his|her|their|a|an|the)\s+)?"
    r"\b(?:lips?\s+(?:(?:naturally|tightly|gently|firmly)\s+)?(?:sealed|closed|pressed\s+shut)|"
    r"mouth\s+(?:(?:naturally|tightly|gently|firmly)\s+)?(?:closed|shut)|"
    r"silent\s+closed\s+mouth|singing\s+(?:open[- ]mouthed|expressively|lyrics|the\s+chorus|aloud)|"
    r"mouth\s+wide\s+open|open[- ]vowel\s+singing|belting\s+lyrics)\b"
    r"(?:(?!\b(?:as|while|when|where)\b)[^,.;:!?\u2014\u2013()])*"
    r"(?:(?:,\s*(?:and\s+)?|\s+and\s+)no\s+singing\b)?",
    re.IGNORECASE,
)
_LYRIC_CUE_LEAD_RE = re.compile(
    r"\b(?:(?P<verb>accenting|hitting|emphasizing|landing\s+on)\s+(?:the\s+(?:words?|lyrics?|lines?|phrases?)\s+)?|"
    r"(?P<prep>(?:on|at|during)\s+(?:the\s+(?:words?|lyrics?|lines?|phrases?)\s+)?|"
    r"for\s+the\s+(?:words?|lyrics?|lines?|phrases?)\s+))(?=['\"\u2018\u201c])",
    re.IGNORECASE,
)
_LYRIC_LIST_CONT_RE = re.compile(
    r"(?:,\s+(?P<comma_conj>(?:and|or)\s+)?(?P<comma_prep>(?:on|at|during)\s+)?|"
    r"\s+(?:and|or)\s+(?:(?:on|at|during)\s+)?)(?=['\"\u2018\u201c])",
    re.IGNORECASE,
)
_CAM_PREFIX_RE = re.compile(
    r"(?:(?:,\s*|\b)(?:(?:and|but|then|or|nor)(?:,\s*|\s+)(?:(?:as|while|when|where|with|during)\s+)?|"
    r"(?:with|as|while|when|where|during|in|on|for|through|into)\s+)|,\s*)?"
    r"(?:\b(?:no|without(?:\s+any)?|never|avoid(?:s|ing)?|do(?:es)?\s+not|do(?:n|esn)['\u2019]t)\s+)?"
    r"(?:(?:tilting|panning|dollying|craning|tracking|zooming)(?:,\s*(?:(?:or|nor)\s+)?|\s+(?:or|nor)\s+)){0,3}"
    r"(?:\b(?:a|an|the|any)\s+)?"
    r"(?:\b(?:" + _CAM_ADJ + r"|[a-z]{1,24}ly),?\s+){0,3}"
    r"(?:(?:camera\s+lens|camera|lens)\s+(?:(?:never|avoids?|does\s+not|doesn['\u2019]t)\s+)?"
    r"(?:\b(?:" + _CAM_ADJ + r"|[a-z]{1,24}ly),?\s+){0,2})?$",
    re.IGNORECASE,
)
_CAM_TAIL_RE = re.compile(
    r"(?:(?!\b(?:as|while|when|where|and|but|then|or|nor)\b|(?<=\s)-(?=\s))[^,.;:!?\u2014\u2013()])*"
    r"(?:\band\s+(?:right|left|down|up|forth|out|in)\b"
    r"(?:(?!\b(?:as|while|when|where|and|but|then|or|nor)\b)[^,.;:!?\u2014\u2013()])*)?",
    re.IGNORECASE,
)
_TIGHT_LOWER_BODY_SENTENCE_RE = re.compile(
    r"\b(?:bare\s+feet|feet|shoes?|boots?|sneakers?|ankles?|knees?|trousers?|pants?|skirts?)\b",
    re.I,
)
_UPPER_BODY_KEEP_RE = re.compile(
    r"\b(?:face|eyes?|lips?|mouth|jaw|chin|head|hair|cheek|neck|collar|shoulders?|chest|gaze|lens|camera|sing\w*)\b",
    re.I,
)
_SPEC_MOUTH_HINTS = ("lip", "mouth", "singing", "belting")
_ELISION_SKIP_WORDS = frozenset(
    {"em", "til", "round", "cause", "bout", "neath", "cept", "nuff", "fraid"}
)
_LEADING_CONJ_WORDS = frozenset({"as", "while", "when", "where", "and", "but", "then", "or", "nor"})
_TRAILING_CONJ_WORDS = _LEADING_CONJ_WORDS | {"with"}
_NEG_SUBJECT_GUARD_WORDS = frozenset(
    {"never", "avoid", "avoids", "not", "don't", "doesn't", "don\u2019t", "doesn\u2019t"}
)
_POSSESSIVE_PRE_WORDS = frozenset({"his", "her", "their", "my", "our", "your"})


def _split_sentences(text: str) -> list[str]:
    out: list[str] = []
    start = 0
    n = len(text)
    for i, ch in enumerate(text):
        if ch in ".!?" and i + 1 < n and text[i + 1].isspace():
            part = text[start : i + 1].strip()
            if part:
                out.append(part)
            start = i + 1
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def _has_possessive_before(text: str, pos: int) -> bool:
    before = text[max(0, pos - 32) : pos]
    if not before or not before[-1].isspace():
        return False
    words = before.split()
    if not words:
        return False
    last = words[-1].lower()
    return last in _POSSESSIVE_PRE_WORDS or last.endswith(("'s", "\u2019s"))


def _strip_leading_conj(text: str) -> str:
    s = text.lstrip(" ,;:()\u2014\u2013-")
    if not s:
        return text
    first, _, rest = s.partition(" ")
    if first.lower() in _LEADING_CONJ_WORDS and rest:
        return rest
    return text


def _is_elision_token(text: str, pos: int) -> bool:
    end = pos
    n = len(text)
    while end < n and (text[end].isalnum() or text[end] in "'\u2019"):
        end += 1
    tok = text[pos:end].lower()
    if not tok:
        return False
    if tok in _ELISION_SKIP_WORDS:
        return True
    return len(tok) in (2, 3) and tok[:2].isdigit() and (len(tok) == 2 or tok[2] == "s")


def _find_quoted_phrase_end(text: str, start: int) -> int | None:
    """Bounded linear scanner for real LLM quoted lyric cues (straight or curly quotes)."""
    n = len(text)
    close_q = {'"': '"', "\u201c": "\u201d", "'": "'", "\u2018": "\u2019"}.get(
        text[start] if start < n else ""
    )
    if close_q is None:
        return None
    open_q = text[start]
    if open_q in ("'", "\u2018") and (
        (start > 0 and text[start - 1].isalnum()) or _is_elision_token(text, start + 1)
    ):
        return None
    for i in range(start + 1, min(n, start + 56)):
        ch = text[i]
        if (
            ch == "\n"
            or (open_q == "\u201c" and ch == "\u201c")
            or (ch in ".!?" and i + 1 < n and text[i + 1].isspace())
        ):
            return None
        if ch == close_q:
            if i == start + 1:
                return None
            if (
                open_q in ("'", "\u2018")
                and text[i - 1].isalpha()
                and i + 1 < n
                and text[i + 1].isalpha()
            ):
                continue
            if (
                (text[i - 1].isspace() or text[i - 1] in "([{")
                and i + 1 < n
                and text[i + 1].isalnum()
            ):
                return None
            if i + 1 < n and text[i + 1] == close_q and (i + 2 >= n or not text[i + 2].isalnum()):
                return i + 2
            return i + 1
    return None


def _scrub_quoted_lyric_cues(sentence: str) -> str:
    out: list[str] = []
    pos, n, used_stressed, last_end = 0, len(sentence), False, -1
    while pos < n:
        m = _LYRIC_CUE_LEAD_RE.search(sentence, pos)
        if m is None:
            out.append(sentence[pos:])
            break
        end = _find_quoted_phrase_end(sentence, m.end())
        if end is None:
            out.append(sentence[pos : m.end()])
            pos = m.end()
            continue
        items = 1
        while end < n and (cm := _LYRIC_LIST_CONT_RE.match(sentence, end)):
            nxt = _find_quoted_phrase_end(sentence, cm.end())
            if (
                nxt is None
                or nxt <= end
                or (
                    items == 1
                    and cm.group("comma_conj")
                    and cm.group("comma_prep")
                    and nxt < n
                    and sentence[nxt] not in ".,;:!?)"
                )
            ):
                break
            end, items = nxt, items + 1
        out.append(sentence[pos : m.start()])
        verb = (m.group("verb") or "").lower()
        if verb:
            stem = "landing on" if verb.startswith("landing") else "accenting"
            out.append(f"{stem} the {'next' if used_stressed else 'stressed'} beat")
            used_stressed, last_end = True, end
        elif used_stressed and last_end >= 0 and not sentence[last_end : m.start()].strip():
            last_end = end
        else:
            out.append(f"on the {'next' if used_stressed else 'stressed'} beat")
            used_stressed, last_end = True, end
        pos = end
    return "".join(out)


def _strip_camera_clauses(sent: str) -> str:
    """Strip camera-movement clauses using the shared ``find_camera_move_matches`` helper."""
    matches = find_camera_move_matches(sent, include_static=True, include_negated=True)
    if not matches:
        return sent
    ranges: list[tuple[int, int]] = []
    for m in matches:
        pre_m = _CAM_PREFIX_RE.search(sent, max(0, m.start - 160), m.start)
        lo = pre_m.start() if pre_m is not None else m.start
        tail_m = _CAM_TAIL_RE.match(sent, m.end)
        hi = tail_m.end() if tail_m is not None else m.end
        if m.negated:
            span, pre = sent[m.start : m.end].lower(), sent[lo : m.start]
            pre_words = [w.strip(",;:").lower() for w in pre.split() if w.strip(",;:")]
            tail_words = [w.strip(",;:.").lower() for w in sent[m.end : hi].split()[:2]]
            if (
                "-" not in span
                and span.startswith(("push", "pull"))
                and "camera" not in pre_words
                and "lens" not in pre_words
                and (
                    (
                        lo > 0
                        and sent[:lo].strip()
                        and bool(pre_words)
                        and pre_words[-1] in _NEG_SUBJECT_GUARD_WORDS
                    )
                    or tuple(tail_words) in (("from", "the"), ("from", "a"), ("from", "an"))
                )
            ):
                continue
        if ranges and lo <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], hi))
        else:
            ranges.append((lo, hi))
    if not ranges:
        return sent
    at_start = not sent[: ranges[0][0]].strip(" ,;:\u2014\u2013-()")
    parts: list[str] = []
    cursor = 0
    for lo, hi in ranges:
        parts.extend((sent[cursor:lo], " "))
        cursor = hi
    parts.append(sent[cursor:])
    out = "".join(parts)
    if at_start:
        out = _strip_leading_conj(_strip_leading_conj(out))
    return out


def _tidy_spec_prose(text: str) -> str:
    # Strip empty parentheses and normalize whitespace/punctuation without regex overhead.
    out_chars: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] == "(":
            j = text.find(")", i + 1)
            if j != -1 and not text[i + 1 : j].strip(" .,;:!?\u2014\u2013-"):
                out_chars.append(" ")
                i = j + 1
                continue
        out_chars.append(text[i])
        i += 1
    s = " ".join("".join(out_chars).split())
    for p in (",", ".", ";", ":", "!", "?"):
        s = s.replace(f" {p}", p)
    for bad, good in ((",,", ","), (",;", ","), (";,", ";"), (":,", ":"), (",.", "."), (";.", ".")):
        while bad in s:
            s = s.replace(bad, good)
    s = s.strip(" ,;:\u2014\u2013-")
    tokens = s.split()
    cleaned_tokens: list[str] = []
    for idx, tok in enumerate(tokens):
        bare = tok.rstrip(",.;!?")
        punct = tok[len(bare) :]
        is_end = idx == len(tokens) - 1 or bool(punct)
        if bare.lower() in _TRAILING_CONJ_WORDS and is_end:
            if punct and cleaned_tokens and cleaned_tokens[-1][-1] not in ",.;!?":
                cleaned_tokens[-1] += punct
            continue
        cleaned_tokens.append(tok)
    s = " ".join(cleaned_tokens).strip(" ,;:\u2014\u2013-")
    for p in (",", ".", ";", ":", "!", "?"):
        s = s.replace(f" {p}", p)
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s + "." if s and s[-1] not in ".!?" else s


def _strip_framing_preserving_possessive(text: str) -> str:
    return _SPEC_FRAMING_CLAUSE_RE.sub(
        lambda m: m.group(0) if _has_possessive_before(text, m.start()) else " ",
        text,
    )


def _clean_spec_still_scene(text: str, *, drop_lower_body: bool = False) -> str:
    raw = (text or "").strip()
    if not raw:
        return raw
    updated = raw
    if _SPEC_FRAMING_CLAUSE_RE.search(updated):
        updated = _tidy_spec_prose(_strip_framing_preserving_possessive(updated)) or updated
    if drop_lower_body and _TIGHT_LOWER_BODY_SENTENCE_RE.search(updated):
        kept = [
            s
            for s in _split_sentences(updated)
            if not (_TIGHT_LOWER_BODY_SENTENCE_RE.search(s) and not _UPPER_BODY_KEEP_RE.search(s))
        ]
        if kept:
            updated = " ".join(kept)
    return updated


def _clean_spec_motion_action(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""
    kept: list[str] = []
    for sent in _split_sentences(raw):
        part = _scrub_quoted_lyric_cues(sent) if _LYRIC_CUE_LEAD_RE.search(sent) else sent
        if (fm := _SPEC_FRAMING_CLAUSE_RE.search(part)) is not None:
            at_start = not part[: fm.start()].strip(" ,;:\u2014\u2013-()")
            part = _strip_framing_preserving_possessive(part)
            if at_start:
                part = _strip_leading_conj(part)
        if any(h in part.lower() for h in _SPEC_MOUTH_HINTS) and (
            mm := _SPEC_MOUTH_CLAUSE_RE.search(part)
        ):
            at_start = not part[: mm.start()].strip(" ,;:\u2014\u2013-()")
            part = _SPEC_MOUTH_CLAUSE_RE.sub(" ", part)
            if at_start:
                part = _strip_leading_conj(part)
        part = _tidy_spec_prose(_strip_camera_clauses(part))
        if part and len(part.rstrip(".!?").split()) >= 2:
            kept.append(part)
    return " ".join(kept) if kept else "Natural, subtle movement in frame."


def _apply_creative(
    shot: Shot,
    creative: ShotCreative | None,
    bible: VisualBible,
    *,
    allow_multicut: bool = False,
    lipsync_widest: Framing = Framing.MEDIUM_CLOSE,
    allow_broll_conversion: bool = True,
    characters: dict[str, Character] | None = None,
    has_other_lipsync: bool = True,
    broll_fallback_variant: int | None = None,
) -> None:
    """Copy the model's choices onto a shot, enforcing the rules it must not break."""
    if creative is None:
        if not shot.setting and bible.settings:
            shot.setting = bible.settings[0].name
        _apply_rule_based(shot, bible=bible, broll_variant=broll_fallback_variant)
        return
    if shot.type is ShotType.BROLL and creative.type is not ShotType.BROLL:
        log.warning(
            "%s: model tried to put the singer back in a cutaway (%s); using rule-based cutaway",
            shot.id,
            creative.type.value,
        )
        _apply_rule_based_with_set(
            shot,
            bible,
            creative.setting,
            raw_props=creative.props,
            raw_framing=creative.framing,
            characters=characters,
            broll_variant=broll_fallback_variant,
        )
        return
    if shot.type is ShotType.BROLL and _broll_mentions_people(
        creative.still_prompt, characters, framing=creative.framing or shot.framing
    ):
        log.warning(
            "%s: broll still_prompt puts people/characters on camera; using rule-based cutaway",
            shot.id,
        )
        _apply_rule_based_with_set(
            shot,
            bible,
            creative.setting,
            raw_props=creative.props,
            raw_framing=creative.framing,
            characters=characters,
            broll_variant=broll_fallback_variant,
        )
        return
    if shot.type is ShotType.BROLL:
        leaked_cast = _broll_mentions_cast(
            f"{creative.still_prompt} {creative.motion_prompt}", characters
        )
        if leaked_cast:
            log.warning(
                "%s: broll still_prompt puts cast member(s) %s on camera; using rule-based cutaway",
                shot.id,
                ", ".join(leaked_cast),
            )
            _apply_rule_based_with_set(
                shot,
                bible,
                creative.setting,
                raw_props=creative.props,
                raw_framing=creative.framing,
                characters=characters,
                broll_variant=broll_fallback_variant,
            )
            return
    converted_empty_perf_to_broll = False
    if shot.type is ShotType.PERFORMANCE and creative.type is not ShotType.LIPSYNC:
        effective_type = creative.type
        if effective_type is ShotType.PERFORMANCE and _is_empty_scene_prompt(
            creative.still_prompt, characters
        ):
            if allow_broll_conversion:
                log.info(
                    "%s: performance still_prompt describes an empty scene with no performer; "
                    "converting to broll cutaway",
                    shot.id,
                )
                effective_type = ShotType.BROLL
                converted_empty_perf_to_broll = True
            else:
                log.warning(
                    "%s: performance still_prompt omitted the performer after %d cutaways; "
                    "using rule-based performance direction",
                    shot.id,
                    _MAX_CUTAWAY_RUN,
                )
                _apply_rule_based_with_set(shot, bible, creative.setting)
                return
        if effective_type is ShotType.BROLL and _broll_mentions_cast(
            f"{creative.still_prompt} {creative.motion_prompt}", characters
        ):
            log.info(
                "%s: keeping performance type because still_prompt names a cast member",
                shot.id,
            )
            effective_type = ShotType.PERFORMANCE
        if effective_type is ShotType.BROLL and not allow_broll_conversion:
            log.warning(
                "%s: keeping performance shot with rule-based direction so the singer is not off "
                "screen for more than %d shots in a row",
                shot.id,
                _MAX_CUTAWAY_RUN,
            )
            _apply_rule_based_with_set(shot, bible, creative.setting)
            return
        shot.type = effective_type
    raw_still_scene = (creative.still_scene or creative.still_prompt or "").strip()
    raw_motion_action = (creative.motion_action or creative.motion_prompt or "").strip()
    if (
        not allow_broll_conversion
        and shot.type is ShotType.LIPSYNC
        and is_empty_unoccupied_scene(raw_still_scene, raw_motion_action, characters)
    ):
        log.warning(
            "%s: replacing empty-scene lipsync prompt with rule-based direction because "
            "b-roll cutaways are disallowed",
            shot.id,
        )
        _apply_rule_based_with_set(shot, bible, creative.setting)
        return
    if shot.type is ShotType.PERFORMANCE and (shot.lyrics or "").strip():
        shot.lock_mouth = True
    if shot.coverage_group:
        # Preserve the distinct A/B/C coverage take framing assigned by coverage.py.
        chosen_framing = shot.framing or creative.framing or _default_framing(shot)
    else:
        chosen_framing = creative.framing or _default_framing(shot)
    if shot.type is ShotType.LIPSYNC and _TIGHT_TO_WIDE.index(
        chosen_framing
    ) > _TIGHT_TO_WIDE.index(lipsync_widest):
        chosen_framing = lipsync_widest  # a wider shot hides the mouth
    shot.setting = _resolve_set(bible, creative.setting, shot.id)
    shot.composited_surface = (
        None if (shot.coverage_group or "").strip() else creative.composited_surface
    )
    shot.allow_cuts = bool(
        allow_multicut and creative.allow_cuts and shot.composited_surface is None
    )
    shot.props = _resolve_props(bible, creative.props, shot.id)
    unresolved_props = [
        cleaned
        for raw in creative.props
        if isinstance(raw, str)
        and (cleaned := sanitize_prompt_text(raw.replace("_", " "), max_chars=60))
        and bible.find_prop(raw) is None
    ]
    effective_focal_objects: list[str] = []
    seen_focal: set[str] = set()
    for obj in (*creative.focal_objects, *unresolved_props):
        key = obj.casefold()
        if key not in seen_focal:
            seen_focal.add(key)
            effective_focal_objects.append(obj)
            if len(effective_focal_objects) >= 8:
                break
    shot.prop_states = _resolve_prop_states(bible, creative.prop_states, shot.props, shot.id)
    shot.prop_placements = _resolve_prop_placements(
        bible, creative.prop_placements, shot.props, is_broll=(shot.type is ShotType.BROLL)
    )
    shot.camera_angle = creative.camera_angle.value if creative.camera_angle is not None else ""
    shot.camera_side = creative.camera_side
    shot.look_direction = creative.look_direction
    shot.ots_shoulder = creative.ots_shoulder

    parsed_angle = creative.camera_angle or CameraAnglePreset.EYE_LEVEL
    parsed_move = (
        creative.camera_move
        or parse_camera_move(creative.motion_action or creative.motion_prompt)
        or CameraMove.STATIC
    )
    parsed_vis = (
        creative.face_visibility
        if creative.face_visibility is not None
        else (FaceVisibilityMode.FRONTAL if shot.type.shows_singer else FaceVisibilityMode.NONE)
    )
    if not shot.type.shows_singer:
        parsed_vis = FaceVisibilityMode.NONE
    if (
        shot.type is ShotType.PERFORMANCE
        and shot.lock_mouth
        and has_other_lipsync
        and not shot.user_locked_type
        and not shot.coverage_group
        and chosen_framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
        and parsed_vis is FaceVisibilityMode.FRONTAL
        and not shot.ots_shoulder
        and parsed_angle not in (CameraAnglePreset.OVER_THE_SHOULDER, CameraAnglePreset.OVERHEAD)
    ):
        chosen_framing = Framing.WIDE if shot.duration >= 1.5 else Framing.MEDIUM
        parsed_vis = FaceVisibilityMode.THREE_QUARTER
    if shot.type is not ShotType.LIPSYNC and parsed_vis is FaceVisibilityMode.HANDS_DETAIL:
        # Match Tier-0 resolver clamp so manifest camera_move never fights hands_detail.
        parsed_move = CameraMove.STATIC
    clamped_to_tight = (
        shot.type.shows_singer
        and chosen_framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
        and creative.framing is not None
        and _TIGHT_TO_WIDE.index(chosen_framing) < _TIGHT_TO_WIDE.index(creative.framing)
    )
    clean_still_scene = _clean_spec_still_scene(raw_still_scene, drop_lower_body=clamped_to_tight)
    clean_motion_action = _clean_spec_motion_action(raw_motion_action)
    reported_facts = creative.motion_facts

    if shot.props:
        kept_props: list[str] = []
        excluded_prop_keys: set[str] = set()
        for pid in shot.props:
            prop_obj = bible.find_prop(pid)
            if prop_obj is not None and prompts.is_prop_excluded_or_destroyed(
                prop_obj.name, prop_obj.id, raw_still_scene
            ):
                log.info(
                    "%s: unbinding prop %r because still_scene excludes it or depicts only "
                    "destroyed remains",
                    shot.id,
                    prop_obj.id,
                )
                excluded_prop_keys.add(prop_obj.id.replace("_", " ").replace("-", " ").casefold())
                excluded_prop_keys.add(prop_obj.name.replace("_", " ").replace("-", " ").casefold())
                continue
            kept_props.append(pid)
        shot.props = kept_props
        if excluded_prop_keys and effective_focal_objects:
            effective_focal_objects = [
                obj
                for obj in effective_focal_objects
                if obj.replace("_", " ").replace("-", " ").casefold() not in excluded_prop_keys
            ]
    if effective_focal_objects and raw_still_scene:
        effective_focal_objects = [
            obj
            for obj in effective_focal_objects
            if not prompts.is_prop_excluded_or_destroyed(obj, obj, raw_still_scene)
        ]

    effective_contains_people = (
        False
        if (converted_empty_perf_to_broll and shot.type is ShotType.BROLL)
        else creative.contains_people
    )
    effective_is_uninhabited = (
        True if (converted_empty_perf_to_broll and shot.type is ShotType.BROLL) else None
    )
    effective_subject_locomotion = creative.subject_locomotion
    if (
        shot.type is ShotType.BROLL
        and creative.type is ShotType.PERFORMANCE
        and (
            _PERFORMER_CUE_RE.search(raw_motion_action)
            or bool(characters and _characters_in_text(raw_motion_action, characters))
        )
    ):
        broll_pace = pace_label(shot.intensity)
        parsed_vis = FaceVisibilityMode.NONE
        parsed_move = CameraMove.STATIC if broll_pace == "calm" else CameraMove.SLOW_PUSH_IN
        clean_motion_action = _clean_spec_motion_action(_BROLL_PACE_MOTION[broll_pace])
        reported_facts = None
        effective_contains_people = False
        effective_is_uninhabited = True
        effective_subject_locomotion = None

    is_tight_insert = (
        True
        if (
            shot.type is not ShotType.LIPSYNC
            and (
                parsed_vis is FaceVisibilityMode.HANDS_DETAIL
                or (shot.type is ShotType.BROLL and chosen_framing is Framing.CLOSE_UP)
            )
        )
        else None
    )
    background_crowd_receding = bool(
        creative.background_crowd_receding
        and allows_receding_rear_crowd(shot.type, parsed_vis, parsed_angle, shot.ots_shoulder or "")
    )
    smile_intended = creative.smile_intended if shot.type.shows_singer else None
    effective_diegetic_text = (
        None if shot.composited_surface in ("screen", "sign") else creative.diegetic_text
    )
    effective_mirror_staging = bool(
        creative.mirror_staging
        and parsed_vis is not FaceVisibilityMode.NONE
        and shot.composited_surface != "mirror"
    )
    spec_kwargs: dict[str, Any] = {
        "framing": chosen_framing,
        "camera_angle": parsed_angle,
        "camera_move": parsed_move,
        "face_visibility": parsed_vis,
        "still_scene": clean_still_scene,
        "motion_action": clean_motion_action,
        "diegetic_text": effective_diegetic_text,
        "smile_intended": smile_intended,
        "is_tight_insert": is_tight_insert,
        "contains_people": effective_contains_people,
        "subject_locomotion": effective_subject_locomotion,
        "is_flashback": creative.is_flashback,
        "lighting_change": creative.lighting_change,
        "expected_open_mouth": creative.expected_open_mouth,
        "expected_oscillation": creative.expected_oscillation,
        "expected_extra_faces": creative.expected_extra_faces,
        "ensemble_stage": creative.ensemble_stage,
        "inhabited_background": creative.inhabited_background,
        "background_crowd_receding": background_crowd_receding,
        "mirror_staging": effective_mirror_staging,
        "focal_objects": effective_focal_objects,
    }
    if effective_is_uninhabited is not None:
        spec_kwargs["is_uninhabited"] = effective_is_uninhabited
    update_shot_spec(shot, **spec_kwargs)
    if reported_facts is not None and shot.spec is not None:
        # Stamp against the stored (validated) prose so the fingerprint matches exactly.
        update_shot_spec(
            shot,
            motion_facts=reported_facts.to_facts(shot.spec.still_scene, shot.spec.motion_action),
        )
    if allow_broll_conversion:
        reconcile_empty_performance_shot(shot)
    if not (
        allow_broll_conversion
        and reconcile_empty_scene_lipsync_shot(
            shot,
            characters=characters,
            has_other_lipsync=has_other_lipsync,
            raw_still=raw_still_scene,
        )
    ):
        reconcile_shot_framing_from_prompt(
            shot,
            lipsync_widest=lipsync_widest if shot.type is ShotType.LIPSYNC else None,
            raw_still=raw_still_scene,
        )
        if (
            has_other_lipsync
            and _is_guarded_frontal_locked_performance(shot)
            and _is_frontal_tight_vocal_shot(shot)
        ):
            # Reconciler tightened wide -> medium_close for facial detail; keep non-frontal so
            # mouth-locked performance does not revert to a frontal tight portrait.
            update_shot_spec(shot, face_visibility=FaceVisibilityMode.THREE_QUARTER)


def _unique_prop_states(states: list[PropStateReply]) -> list[PropState]:
    seen: set[str] = set()
    out: list[PropState] = []
    for state in states:
        if state.id in seen:
            continue
        seen.add(state.id)
        out.append(PropState(id=state.id, description=state.description.strip()))
    return out if len(out) >= 2 else []


def _resolve_prop_states(
    bible: VisualBible, raw: dict[str, str], prop_ids: list[str], shot_id: str
) -> dict[str, str]:
    """Map the model's {prop: state} onto bible prop ids and declared state ids."""
    resolved: dict[str, str] = {}
    for raw_prop, raw_state in raw.items():
        prop = bible.find_prop(raw_prop)
        if prop is None or prop.id not in prop_ids or not prop.states:
            continue
        idx = prop.state_index(raw_state)
        if idx is None:
            log.warning("%s: prop %r has no state %r; ignoring", shot_id, prop.id, raw_state)
            continue
        resolved[prop.id] = prop.states[idx].id
    return resolved


def _resolve_prop_placements(
    bible: VisualBible,
    raw: Mapping[str, PropPlacement],
    prop_ids: list[str],
    *,
    is_broll: bool = False,
) -> dict[str, PropPlacement]:
    if is_broll:
        return dict.fromkeys(prop_ids, PropPlacement.RESTING)
    return {
        prop.id: placement
        for raw_prop, placement in raw.items()
        if (prop := bible.find_prop(raw_prop)) is not None and prop.id in prop_ids
    }


def _resolve_props(bible: VisualBible, raw_props: list[str], shot_id: str) -> list[str]:
    if not raw_props or not bible.props:
        return []
    resolved: list[str] = []
    for raw in raw_props:
        found = bible.find_prop(raw)
        if found is None:
            log.warning("%s: prop %r is not in the visual bible; ignoring", shot_id, raw)
            continue
        if found.id not in resolved:
            resolved.append(found.id)
    return resolved


def _resolve_set(bible: VisualBible, name: str, shot_id: str) -> str:
    """Map the model's setting onto a set in the bible, so its description is applied."""
    if not bible.settings:
        return name
    exact = bible.find_set(name)
    if exact is not None:
        return exact.name
    wanted = unicodedata.normalize("NFKC", name).strip().casefold()
    for candidate in bible.settings:
        cand_norm = unicodedata.normalize("NFKC", candidate.name).strip().casefold()
        if wanted and cand_norm and (wanted in cand_norm or cand_norm in wanted):
            return candidate.name
    log.warning(
        "%s: setting %r is not a set in the bible; using %r", shot_id, name, bible.settings[0].name
    )
    return bible.settings[0].name


def _default_framing(shot: Shot) -> Framing:
    """The framing the rule-based planner gives this shot."""
    pace = pace_label(shot.intensity)
    if shot.type is ShotType.LIPSYNC:
        if pace == "high":
            return Framing.CLOSE_UP
        if pace == "calm":
            return Framing.MEDIUM_CLOSE
        return _LIPSYNC_FRAMINGS[shot.index % len(_LIPSYNC_FRAMINGS)]
    return _PACE_FRAMING[pace]


_CUTAWAY_UNSAFE_FRAGMENT_RE = re.compile(
    r"\b(?:"
    r"he|she|him|her|his|hers|they|them|their|theirs|himself|herself|themselves|"
    r"someone|somebody|anyone|anybody|nobody|everyone|everybody|"
    r"people|person|human|humans|voice|voices|"
    r"singer|singers|performer|performers|character|characters|protagonist|"
    r"dancer|dancers|crowd|audience|vocalist|musician|musicians|"
    r"silhouette|silhouettes|couple|lovers?|stranger|strangers|"
    r"no|never|without|not|avoid|zero"
    r")\b",
    re.IGNORECASE,
)
_CUTAWAY_BODY_OR_FIGURE_WORDS = frozenset(
    {"face", "faces", "eye", "eyes", "hand", "hands", "finger", "fingers", "figure", "figures"}
)


def _lowercase_lead(text: str) -> str:
    """Lowercase an initial capital letter mid-sentence unless it looks like an acronym."""
    if len(text) >= 2 and text[0].isupper() and not text[1].isupper():
        return text[0].lower() + text[1:]
    return text


def _sanitize_cutaway_fragment(
    text: str,
    characters: dict[str, Character] | None = None,
    *,
    max_chars: int = 88,
    is_declared_prop: bool = False,
) -> str:
    """Return a short, people-free, affirmative fragment safe for a b-roll cutaway prompt."""
    if not text:
        return ""
    cleaned = " ".join(sanitize_prompt_text(text).split()).strip()
    if not cleaned:
        return ""
    # Take the first sentence so multi-sentence bible prose stays concise.
    first_sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0].strip()
    candidate = first_sentence.rstrip(" .!?,;:-")
    if len(candidate) > max_chars:
        cut = candidate[:max_chars]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        candidate = cut.rstrip(" .!?,;:-")
    if not candidate:
        return ""
    if _CUTAWAY_UNSAFE_FRAGMENT_RE.search(candidate):
        return ""
    if not is_declared_prop:
        unsafe_check_text = prompts.strip_inanimate_body_part_compounds(
            _INANIMATE_FIGURE_RE.sub(" ", candidate)
        )
        tokens = {
            tok.strip(".,;:!?\"'()[]").casefold()
            for tok in unsafe_check_text.split()
            if tok.strip(".,;:!?\"'()[]")
        }
        if tokens & _CUTAWAY_BODY_OR_FIGURE_WORDS:
            return ""
    if _broll_mentions_people(
        candidate,
        characters,
        framing=None if is_declared_prop else Framing.CLOSE_UP,
    ):
        return ""
    if _broll_mentions_cast(candidate, characters):
        return ""
    if prompts.extract_negative_exclusions(candidate):
        return ""
    return candidate


def _prop_matches_section(prop: PropDesign, section: str | None) -> bool:
    """True when ``prop.sections`` explicitly lists ``section`` (exact or base without singer)."""
    return section_listed(prop.sections, section)


def _select_cutaway_prop(
    shot: Shot,
    bible: VisualBible | None,
    *,
    raw_props: Sequence[str] | None,
    characters: dict[str, Character] | None,
    allow_bible_prop_lookup: bool,
    avoid_prop_ids: set[str] | None = None,
) -> PropDesign | None:
    """Pick one cutaway-safe hero prop from explicit shot props or section-matched bible props."""
    if bible is None or not bible.props:
        return None
    avoid = avoid_prop_ids or set()
    explicit_source = list(raw_props) if raw_props is not None else list(shot.props)
    for prop_id in _resolve_props(bible, explicit_source, shot.id):
        if prop_id in avoid:
            continue
        prop = bible.find_prop(prop_id)
        if prop is not None and _sanitize_cutaway_fragment(
            prop.name, characters, is_declared_prop=True
        ):
            return prop
    if not allow_bible_prop_lookup:
        return None
    # Prefer props explicitly scoped to this shot's section before general recurring props.
    section_matches = [p for p in bible.props if _prop_matches_section(p, shot.section)]
    general_props = [p for p in bible.props if not p.sections]
    for prop in (*section_matches, *general_props):
        if prop.id in avoid:
            continue
        if _sanitize_cutaway_fragment(prop.name, characters, is_declared_prop=True):
            return prop
    return None


_COLLECTIVE_ATMOSPHERE_RE = re.compile(
    r"\b(?:"
    r"(?:anonymous|distant|backlit|blurred|background|passing|marching|dancing|cheering|swaying|"
    r"packed|bustling|crowded)\s+"
    r"(?:crowd|crowds|marchers?|dancers?|audience|congregation|onlookers?|pedestrians?|"
    r"silhouettes?|figures?|procession|festival(?:goers)?)|"
    r"(?:crowd|marchers?|dancers?|congregation|procession)\s+"
    r"(?:seen\s+only\s+as|in\s+the\s+background|fills?|stepping|moving|swaying|cheering)|"
    r"(?:feet|shoes|boots|legs)\s+(?:stepping|marching|moving|walking)\s+(?:in\s+unison|together|past)"
    r")\b",
    re.IGNORECASE,
)
_COLLECTIVE_NEGATION_RE = re.compile(
    r"\b(?:no|without|avoid|never|zero|empty\s+of)\s+(?:[a-z]+\s+){0,2}$",
    re.IGNORECASE,
)


def _section_allows_anonymous_collective(
    beat: SectionBeat | None,
    scene: SetDesign | None,
    bible: VisualBible | None,
    *,
    extra_texts: Sequence[str] = (),
) -> bool:
    """True when the section beat, set movement, or original shot depicts anonymous crowds."""
    # Respect explicit exclusions forbidding any people/crowds at all (allow "visible crowd faces").
    if bible is not None:
        for excl in bible.exclusions:
            low = excl.casefold().strip()
            if re.search(
                r"\b(?:all\s+)?(?:crowds?|people|human\s+figures?)\b", low
            ) and not re.search(r"\b(?:faces?|identifiable|recognizable)\b", low):
                return False
    texts = [
        beat.blocking if beat is not None else "",
        beat.visual_beat if beat is not None else "",
        scene.movement if scene is not None else "",
        *extra_texts,
    ]
    for text in texts:
        if not text:
            continue
        for match in _COLLECTIVE_ATMOSPHERE_RE.finditer(text):
            prefix = text[max(0, match.start() - 32) : match.start()]
            if not _COLLECTIVE_NEGATION_RE.search(prefix):
                return True
    return False


_BROLL_FALLBACK_VANTAGES: tuple[str, ...] = (
    "an atmospheric architectural detail",
    "weathered surface textures and directional light beams",
    "quiet corner geometry with soft foreground depth",
    "layered environmental silhouettes and open negative space",
)
_BROLL_ALT_MOTION_LEADS: dict[str, tuple[str, ...]] = {
    "calm": ("Ambient light settles across fine textures", "Soft haze and reflections breathe"),
    "moderate": ("Directional light glides over clean lines", "Ambient air and subtle tones shift"),
    "high": ("High-contrast light sweeps and haze race", "Rhythmic light and sharp shadow travel"),
}  # fmt: skip
_BROLL_PACE_MOVE_ROTATION: dict[str, tuple[CameraMove, ...]] = {
    "calm": (CameraMove.STATIC, CameraMove.SLOW_PUSH_IN, CameraMove.SLOW_PULL_BACK),
    "moderate": (CameraMove.SLOW_PUSH_IN, CameraMove.PAN_RIGHT, CameraMove.SLOW_PULL_BACK),
    "high": (CameraMove.SLOW_PUSH_IN, CameraMove.TRACK_LATERAL, CameraMove.SLOW_PULL_BACK),
}
_BROLL_FRAMING_ROTATION: tuple[Framing, ...] = (Framing.MEDIUM, Framing.WIDE, Framing.CLOSE_UP)


def _build_cutaway_motion(
    pace: str,
    *,
    prop_ref: str | None,
    section_mood: str,
    collective_atmosphere: bool = False,
    variant: int = 0,
) -> str:
    """Grounded b-roll motion matching pace, focal prop, section mood, and crowd atmosphere."""
    idx = max(0, int(variant))
    if prop_ref is None and not section_mood and not collective_atmosphere and idx == 0:
        return _BROLL_PACE_MOTION[pace]
    mood_tail = f", evoking {section_mood}" if section_mood else ""
    if idx % 3 != 0:
        alt_leads = _BROLL_ALT_MOTION_LEADS.get(pace, _BROLL_ALT_MOTION_LEADS["moderate"])
        if collective_atmosphere:
            space = "distant anonymous silhouettes in the background, no recognizable faces"
            loc = (
                f"around {prop_ref} amid {space}" if prop_ref else f"across the scene with {space}"
            )
        else:
            space = "the uninhabited space" if pace == "calm" else "the empty, uninhabited space"
            loc = f"around {prop_ref} in {space}" if prop_ref else f"across {space}"
        return f"{alt_leads[(idx - 1) % len(alt_leads)]} {loc}{mood_tail}."
    if collective_atmosphere:
        if pace == "calm":
            loc = (
                f"around {prop_ref} with distant anonymous silhouettes moving softly in the "
                "background, no recognizable faces"
                if prop_ref
                else "through the scene as distant anonymous silhouettes drift softly in the "
                "background, no recognizable faces"
            )
            return f"Light and shadow drift slowly {loc}{mood_tail}. Steady camera."
        if pace == "high":
            loc = (
                f"around {prop_ref} amid rhythmic anonymous background movement and silhouettes "
                "with no recognizable faces"
                if prop_ref
                else "across the scene amid rhythmic anonymous background movement and "
                "silhouettes with no recognizable faces"
            )
            return (
                f"Brisk movement of natural light and crisp shadow {loc}{mood_tail}. "
                "Firm, smooth push-in. Camera stays stable."
            )
        loc = (
            f"around {prop_ref} with anonymous distant background motion and no recognizable faces"
            if prop_ref
            else "across the scene with anonymous distant background motion and no "
            "recognizable faces"
        )
        return f"Light and shadow shift steadily {loc}{mood_tail}. Gentle push-in."
    if pace == "calm":
        loc = (
            f"around {prop_ref} in the uninhabited space"
            if prop_ref
            else "through the uninhabited space"
        )
        return f"Light and shadow drift slowly {loc}{mood_tail}. Steady camera."
    if pace == "high":
        loc = (
            f"around {prop_ref} in the empty, uninhabited space"
            if prop_ref
            else "across the empty, uninhabited space"
        )
        return (
            f"Brisk movement of natural light and crisp shadow {loc} with grounded photorealistic "
            f"atmosphere{mood_tail}. Firm, smooth push-in. Camera stays stable."
        )
    loc = (
        f"around {prop_ref} in the empty, uninhabited space"
        if prop_ref
        else "across the empty, uninhabited space"
    )
    return f"Natural light and shadow shift steadily {loc}{mood_tail}. Gentle push-in."


def apply_rule_based_cutaway(
    shot: Shot,
    bible: VisualBible | None = None,
    *,
    raw_setting: str | None = None,
    raw_props: Sequence[str] | None = None,
    preferred_framing: Framing | None = None,
    characters: dict[str, Character] | None = None,
    allow_bible_prop_lookup: bool = False,
    avoid_prop_ids: Sequence[str] | None = None,
    variant: int | None = None,
) -> None:
    """Populate a face-free ``BROLL`` cutaway grounded in ``bible`` sets, props, and mood.

    Shared by planner fallbacks and runner cutaway rescues so rescued shots never inherit
    stale lip-sync framing, camera angle, mouth lock, or generic placeholder prose. Preserves
    anonymous distant/cropped crowd atmosphere when the section beat or original shot calls for
    collective scale, while defaulting to uninhabited architectural/object cutaways for solitary
    scenes.
    """
    orig_still_text = (shot.still_prompt or "").strip()
    orig_motion_text = (shot.motion_prompt or "").strip()
    pace = pace_label(shot.intensity)
    energy = "high-energy" if pace == "high" else "restrained"
    target_setting = raw_setting if raw_setting is not None else shot.setting
    if bible is not None and bible.settings:
        shot.setting = _resolve_set(bible, target_setting, shot.id)
    else:
        shot.setting = target_setting or "performance stage"
    shot.allow_cuts = False
    shot.camera_angle = ""
    shot.lock_mouth = False
    shot.look_direction = ""
    shot.ots_shoulder = ""
    shot.composited_surface = None

    prop = _select_cutaway_prop(
        shot,
        bible,
        raw_props=raw_props,
        characters=characters,
        allow_bible_prop_lookup=allow_bible_prop_lookup,
        avoid_prop_ids=set(avoid_prop_ids) if avoid_prop_ids else None,
    )
    shot.props = [prop.id] if prop is not None else []

    beat = bible.find_section_beat(shot.section) if bible is not None else None
    scene = bible.find_set(shot.setting) if bible is not None else None
    collective_atmosphere = _section_allows_anonymous_collective(
        beat,
        scene,
        bible,
        extra_texts=(orig_still_text, orig_motion_text),
    )
    raw_section_mood = (
        _sanitize_cutaway_fragment(beat.emotion, characters, max_chars=55)
        if beat is not None and beat.emotion
        else ""
    )
    section_mood = _lowercase_lead(
        re.sub(r"\s+mood$", "", raw_section_mood, flags=re.IGNORECASE).strip()
    )
    mood_clause = f"{section_mood}, {energy} mood" if section_mood else f"{energy} mood"
    setting_clean = shot.setting.strip()
    setting_bare = (
        setting_clean[4:].strip() if setting_clean.lower().startswith("the ") else setting_clean
    ) or "room"
    is_exterior = _is_exterior_setting(scene, setting_bare)
    if collective_atmosphere:
        loc_prep = "at" if is_exterior else "in"
        space_phrase = (
            f"{loc_prep} {setting_bare} with anonymous distant silhouettes and cropped "
            "background motion, no recognizable faces"
        )
        ambient_space_phrase = (
            f"{loc_prep} {setting_bare} with anonymous distant silhouettes in the background, "
            "no recognizable faces"
        )
    elif is_exterior:
        space_phrase = f"at the uninhabited {setting_bare}, open exterior setting"
        ambient_space_phrase = f"at the uninhabited {setting_bare}, open setting"
    else:
        space_phrase = f"inside the uninhabited {setting_bare}, empty architectural space"
        ambient_space_phrase = f"inside the uninhabited {setting_bare}, empty space"

    variant_idx = 0 if variant is None else max(0, int(variant))
    move_ring = _BROLL_PACE_MOVE_ROTATION.get(pace, (CameraMove.STATIC,))
    if variant is None or variant == 0 or (prop is not None and pace == "calm"):
        cutaway_move = CameraMove.STATIC if pace == "calm" else CameraMove.SLOW_PUSH_IN
    else:
        cutaway_move = move_ring[variant_idx % len(move_ring)]

    if prop is not None:
        shot.prop_placements = {prop.id: PropPlacement.RESTING}
        cutaway_framing: Framing = (
            preferred_framing
            if preferred_framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
            else Framing.CLOSE_UP
        )
        prop_clean = prop.name.strip()
        prop_bare = (
            re.sub(r"^(?:the|an?)\s+", "", prop_clean, flags=re.IGNORECASE).strip() or prop_clean
        )
        prop_ref = f"the {prop_bare}"
        # B-roll cutaways have no character reference anchor: keep hero props resting untouched
        # rather than "in motion" so image models never conjure unanchored disembodied hands.
        scene_body = f"{prop_ref} resting {space_phrase}, {mood_clause}."
        motion_raw = _build_cutaway_motion(
            pace,
            prop_ref=prop_ref,
            section_mood=section_mood,
            collective_atmosphere=collective_atmosphere,
            variant=variant_idx,
        )
        update_shot_spec(
            shot,
            framing=cutaway_framing,
            camera_angle=CameraAnglePreset.EYE_LEVEL,
            camera_move=cutaway_move,
            face_visibility=FaceVisibilityMode.NONE,
            mouth_state=MouthStateMode.NONE,
            still_scene=scene_body[0].upper() + scene_body[1:],
            motion_action=_clean_spec_motion_action(motion_raw),
            prop_focus=[prop.id],
            focal_objects=[prop.name],
            is_tight_insert=(cutaway_framing is Framing.CLOSE_UP),
            contains_people=collective_atmosphere,
            is_uninhabited=(not collective_atmosphere),
            subject_locomotion="stationary",
        )
        return

    shot.prop_placements = {}
    if preferred_framing is not None:
        cutaway_framing = preferred_framing
    elif variant_idx == 0:
        cutaway_framing = _default_framing(shot)
    else:
        cutaway_framing = _BROLL_FRAMING_ROTATION[variant_idx % len(_BROLL_FRAMING_ROTATION)]
    all_dressing = [
        _lowercase_lead(s)
        for item in (scene.set_dressing if scene is not None else ())
        if (s := _sanitize_cutaway_fragment(item, characters, max_chars=55))
    ]
    all_motifs = [
        _lowercase_lead(s)
        for raw_m in (
            bible.interpretation.visual_motifs
            if bible is not None and bible.interpretation is not None
            else ()
        )
        if (s := _sanitize_cutaway_fragment(raw_m, characters, max_chars=75))
    ]
    scene_desc = (
        _lowercase_lead(s)
        if scene is not None
        and scene.description
        and (s := _sanitize_cutaway_fragment(scene.description, characters, max_chars=88))
        else ""
    )
    vantage = _BROLL_FALLBACK_VANTAGES[variant_idx % len(_BROLL_FALLBACK_VANTAGES)]
    if all_dressing:
        i0 = variant_idx % len(all_dressing)
        if len(all_dressing) >= 2:
            i1 = (i0 + 1) % len(all_dressing)
            sub = (
                f"{all_dressing[i0]} and {all_dressing[i1]}"
                if variant_idx % 2 == 0
                else all_dressing[i0]
            )
        else:
            sub = all_dressing[0] if variant_idx == 0 else f"{vantage} beside {all_dressing[0]}"
        scene_body = f"{sub} {ambient_space_phrase}, {mood_clause}."
    elif all_motifs:
        m = all_motifs[variant_idx % len(all_motifs)]
        pre = "" if variant_idx < len(all_motifs) else f"{vantage} highlighting "
        scene_body = f"{pre}{m} {ambient_space_phrase}, {mood_clause}."
    elif scene_desc:
        scene_body = f"{vantage} {ambient_space_phrase}, featuring {scene_desc}, {mood_clause}."
    else:
        scene_body = f"{vantage} {ambient_space_phrase}, {mood_clause}."
    motion_raw = _build_cutaway_motion(
        pace,
        prop_ref=None,
        section_mood=section_mood,
        collective_atmosphere=collective_atmosphere,
        variant=variant_idx,
    )
    update_shot_spec(
        shot,
        framing=cutaway_framing,
        camera_angle=CameraAnglePreset.EYE_LEVEL,
        camera_move=cutaway_move,
        face_visibility=FaceVisibilityMode.NONE,
        mouth_state=MouthStateMode.NONE,
        still_scene=scene_body[0].upper() + scene_body[1:],
        motion_action=_clean_spec_motion_action(motion_raw),
        prop_focus=[],
        focal_objects=[],
        is_tight_insert=(cutaway_framing is Framing.CLOSE_UP),
        contains_people=collective_atmosphere,
        is_uninhabited=(not collective_atmosphere),
        subject_locomotion="stationary",
    )


def _apply_rule_based(
    shot: Shot,
    *,
    bible: VisualBible | None = None,
    preferred_framing: Framing | None = None,
    broll_variant: int | None = None,
) -> None:
    shot.composited_surface = None
    if shot.type is ShotType.BROLL:
        apply_rule_based_cutaway(
            shot, bible=bible, preferred_framing=preferred_framing, variant=broll_variant
        )
        return

    pace = pace_label(shot.intensity)
    energy = "high-energy" if pace == "high" else "restrained"
    shot.setting = shot.setting or "performance stage"
    chosen_framing = shot.framing if shot.coverage_group else _default_framing(shot)
    if shot.type is ShotType.LIPSYNC:
        update_shot_spec(
            shot,
            framing=chosen_framing,
            camera_angle=CameraAnglePreset.EYE_LEVEL,
            camera_move=CameraMove.SLOW_PUSH_IN,
            face_visibility=FaceVisibilityMode.FRONTAL,
            mouth_state=MouthStateMode.SINGING,
            still_scene=f"The singer singing directly to camera, {energy} mood, {shot.setting}.",
            motion_action="The singer performs the line to camera with natural head movement.",
            prop_focus=[],
            focal_objects=[],
            contains_people=True,
            is_uninhabited=False,
            subject_locomotion="in_place",
        )
        return
    perf_face_vis = FaceVisibilityMode.FRONTAL
    if shot.lock_mouth:
        if not shot.coverage_group and (
            chosen_framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
            or (shot.framing is Framing.WIDE and shot.duration >= 1.5)
        ):
            chosen_framing = Framing.WIDE if shot.duration >= 1.5 else Framing.MEDIUM
        perf_face_vis = FaceVisibilityMode.THREE_QUARTER
    update_shot_spec(
        shot,
        framing=chosen_framing,
        camera_angle=CameraAnglePreset.EYE_LEVEL,
        camera_move=CameraMove.STATIC if pace == "calm" else CameraMove.SLOW_PUSH_IN,
        face_visibility=perf_face_vis,
        mouth_state=MouthStateMode.CLOSED,
        still_scene=f"The singer moving to the music, {energy} mood, {shot.setting}.",
        motion_action="The singer moves naturally with the music.",
        prop_focus=[],
        focal_objects=[],
        contains_people=True,
        is_uninhabited=False,
        subject_locomotion="in_place",
    )


# ------------------------------------------------------------------- Doc 2 direction & guards

_SETUP_TIERS = ("A", "B", "C", "D", "E")

_ROCK_PUNK_PHYSICS_RE = re.compile(
    r"\b(?:rock|punk|grunge|metal|hardcore|garage|grime|emo|indie rock|live energy)\b",
    re.IGNORECASE,
)
_SYNTH_PRECISION_PHYSICS_RE = re.compile(
    r"\b(?:synth[\s-]*pop|trance|edm|techno|house|dubstep|electronic|synthwave|cyber|electro)\b",
    re.IGNORECASE,
)
_BALLAD_ACOUSTIC_PHYSICS_RE = re.compile(
    r"\b(?:ballad|acoustic|folk|singer-songwriter|ambient|piano|lullaby)\b",
    re.IGNORECASE,
)
_HIPHOP_PHYSICS_RE = re.compile(
    r"\b(?:hip[\s-]*hop|rap|trap|boom[\s-]*bap|drill|r&b|rnb)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _ShotCueBundle:
    cues: list[str]
    editorial_lock: bool
    in_fatigue_zone: bool
    motion_hints: list[str]
    has_anticipation_cue: bool
    hold_no_anticipation: bool
    vocal_dynamics: VocalDynamics | None = None


def _is_instrumental_track(analysis: Analysis, lyrics_text: str, video_style: VideoStyle) -> bool:
    del video_style
    has_lyric_text = bool(parse_lyrics(lyrics_text))
    has_analysis_lyrics = any(ln.text.strip() for ln in analysis.lyric_lines)
    return not has_lyric_text and not has_analysis_lyrics


def _normalize_dominant_hues(
    existing: Sequence[str],
    palette: str,
    style_text: str,
    analysis: Analysis,
) -> list[str]:
    hues: list[str] = []
    seen: set[str] = set()

    def _add_hue(raw: str) -> None:
        cleaned = " ".join(raw.strip().split())
        if not cleaned:
            return
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            hues.append(cleaned)

    for item in existing:
        _add_hue(item)
    if len(hues) >= 3:
        return hues[:3]
    if len(hues) == 2:
        return hues

    for part in re.split(r"[,;/]+", palette):
        _add_hue(part)
        if len(hues) >= 3:
            return hues[:3]

    style_low = style_text.lower()
    palette_candidates: list[str] = []
    if any(w in style_low for w in ("neon", "cyber", "synth", "noir")):
        palette_candidates.extend(["cobalt blue", "sodium amber"])
    if re.search(r"\b(?:pastel|dream|pop)\b", style_low):
        palette_candidates.extend(["warm rose", "sky blue"])
    if analysis.blind_gut is not None:
        temp = analysis.blind_gut.physical_temperature.sensory_coordinates.temperature_warm_to_cold
        if temp >= 0.2:
            palette_candidates.extend(["steel blue", "icy silver"])
        elif temp <= -0.2:
            palette_candidates.extend(["warm amber", "burnt umber"])
    palette_candidates.extend(["slate blue", "warm amber", "deep charcoal"])
    for cand in palette_candidates:
        if len(hues) >= 2:
            break
        _add_hue(cand)
    return hues[:3]


def _derive_camera_physics(style_text: str, analysis: Analysis, config: ProjectConfig) -> str:
    combined = f"{style_text} {config.music.genre}".strip()
    if not combined:
        if analysis.genre is not None:
            combined = analysis.genre.genre
        else:
            features = analysis.musical_features
            combined = genre_mod.infer_genre(
                tempo_bpm=analysis.tempo_bpm,
                mode=features.mode if features else None,
                profile=analysis.track_profile,
                features=features,
            ).genre
    if _ROCK_PUNK_PHYSICS_RE.search(combined):
        return "Handheld camera with organic inertia, tactile 16mm film grain, and raw live energy."
    if _SYNTH_PRECISION_PHYSICS_RE.search(combined):
        return (
            "Locked architectural dolly tracking and geometric precision symmetry with crisp "
            "specular reflections."
        )
    if _BALLAD_ACOUSTIC_PHYSICS_RE.search(combined):
        return "Measured slow dolly push-ins with organic steadiness and shallow depth of field."
    if _HIPHOP_PHYSICS_RE.search(combined):
        return (
            "Low-angle power framing with rhythmic handheld bounce, weighted dolly tracking, and "
            "punchy kinetic push-ins on hard bars."
        )
    return "Motivated dolly push-ins and steady framing aligned with the song's rhythmic inertia."


def _section_spans_for_bible(
    analysis: Analysis, lyrics_text: str
) -> list[tuple[str, float, float, float]]:
    """Return ``(section_name, start_sec, end_sec, mean_intensity)`` in song order."""
    timeline = section_timeline(analysis)
    duration = max(0.1, analysis.duration)
    spans: list[tuple[str, float, float, float]] = []
    if timeline:
        for idx, (start_t, name) in enumerate(timeline):
            end_t = timeline[idx + 1][0] if idx + 1 < len(timeline) else duration
            if end_t <= start_t:
                continue
            vals = [
                analysis.bar_intensity[i]
                for i, b in enumerate(analysis.bars)
                if i < len(analysis.bar_intensity) and start_t - 0.1 <= b < end_t
            ]
            energy = sum(vals) / len(vals) if vals else 0.5
            spans.append((name, round(start_t, 3), round(end_t, 3), energy))
        return spans
    order = _section_order(lyrics_text)
    if order:
        step = duration / len(order)
        return [
            (name, round(i * step, 3), round((i + 1) * step, 3), 0.5)
            for i, name in enumerate(order)
        ]
    return []


def _default_asl_for_section(
    name: str,
    bpm: float,
    energy: float,
    *,
    genre: str | None = None,
    syllables_per_second: float | None = None,
) -> float:
    safe_bpm = bpm if bpm > 0.0 else 120.0
    low = name.lower()
    clamped_energy = max(0.0, min(1.0, energy))
    if genre:
        gprof = genre_mod.profile_for(genre)
        beat_s = 60.0 / safe_bpm
        if any(w in low for w in ("chorus", "drop", "hook", "climax")):
            lo_b, hi_b = gprof.high
        elif any(w in low for w in ("bridge", "breakdown")):
            lo_b, hi_b = gprof.stretch
        else:
            lo_b, hi_b = gprof.low
        # Higher energy pulls toward the faster edge of the genre's beat window.
        target_beats = hi_b - (hi_b - lo_b) * clamped_energy
        asl = max(gprof.floor_seconds, target_beats * beat_s)
        if (
            syllables_per_second is not None
            and math.isfinite(syllables_per_second)
            and syllables_per_second >= 4.0
        ):
            asl = max(asl, 2.2)
        return round(max(1.2, min(7.5, asl)), 2)

    bpm_scale = max(0.55, min(1.5, 120.0 / safe_bpm))
    if any(w in low for w in ("chorus", "drop", "hook", "climax")):
        base = 2.0
    elif any(w in low for w in ("bridge", "breakdown", "intro", "outro")):
        base = 4.0
    else:
        base = 3.4 - 0.8 * clamped_energy
    return round(max(1.2, min(7.5, base * bpm_scale)), 2)


def _default_scale_progression(
    name: str,
    *,
    genre: str | None = None,
    syllables_per_second: float | None = None,
) -> list[Framing]:
    low = name.lower()
    genre_key = (genre or "").strip().lower()
    fast_vocal = (
        syllables_per_second is not None
        and math.isfinite(syllables_per_second)
        and syllables_per_second >= 4.0
    )
    if any(w in low for w in ("bridge", "breakdown")):
        return [Framing.MEDIUM_CLOSE, Framing.CLOSE_UP]
    if any(w in low for w in ("chorus", "drop", "hook")):
        if genre_key in ("edm", "dance_pop"):
            return [Framing.WIDE, Framing.MEDIUM, Framing.WIDE, Framing.MEDIUM_CLOSE]
        return [Framing.WIDE, Framing.MEDIUM_CLOSE, Framing.CLOSE_UP]
    if "intro" in low or "outro" in low:
        return [Framing.WIDE, Framing.MEDIUM]
    if genre_key == "hiphop" or fast_vocal:
        return [Framing.MEDIUM, Framing.MEDIUM_CLOSE, Framing.CLOSE_UP]
    if genre_key == "ballad":
        return [Framing.WIDE, Framing.MEDIUM_CLOSE, Framing.CLOSE_UP]
    return [Framing.WIDE, Framing.MEDIUM, Framing.MEDIUM_CLOSE, Framing.CLOSE_UP]


def _default_setup_for_section(name: str, start_sec: float, duration: float) -> str:
    low = name.lower()
    if duration <= 45.0:
        return "A" if start_sec < duration * 0.5 else "B"
    if start_sec < 45.0:
        if "intro" in low or "verse 1" in low or start_sec < 22.5:
            return "A"
        return "B"
    if "intro" in low or "verse 1" in low:
        return "A"
    if "final" in low or "outro" in low:
        return "E"
    if "bridge" in low or "breakdown" in low:
        return "D"
    if "chorus 2" in low or "post" in low:
        return "D" if start_sec >= max(65.0, duration * 0.65) else "C"
    if "verse 2" in low:
        return "C"
    if "chorus 1" in low:
        return "B"
    if start_sec <= 60.0:
        if "chorus" in low:
            return "B"
        if start_sec == 60.0:
            return "C"
    elif start_sec < 88.0:
        return "C"
    elif start_sec >= 96.0:
        return "E"
    frac = start_sec / max(1.0, duration)
    idx = min(len(_SETUP_TIERS) - 1, max(2, int(frac * len(_SETUP_TIERS))))
    return _SETUP_TIERS[idx]


def _blueprint_slot_for_time(
    blueprint: Sequence[SetupBlueprintSlot],
    t: float,
) -> SetupBlueprintSlot | None:
    if not blueprint:
        return None
    for slot in blueprint:
        if slot.start_sec - 1e-6 <= t <= slot.end_sec + 1e-6:
            return slot
    return min(
        blueprint,
        key=lambda slot: min(abs(t - slot.start_sec), abs(t - slot.end_sec)),
    )


def _sync_section_beats_to_blueprint(
    beats: Sequence[SectionBeat],
    blueprint: Sequence[SetupBlueprintSlot],
    spans: Sequence[tuple[str, float, float, float]],
    duration: float,
    *,
    only_beats: set[int] | None = None,
) -> None:
    if not beats or not blueprint:
        return
    by_exact: dict[str, list[tuple[float, float]]] = {}
    by_base: dict[str, list[tuple[float, float]]] = {}
    for name, s0, s1, _ in spans:
        key = name.strip().casefold()
        by_exact.setdefault(key, []).append((s0, s1))
        base = key.split(":", 1)[0].strip()
        by_base.setdefault(base, []).append((s0, s1))

    exact_used: dict[str, int] = {}
    base_used: dict[str, int] = {}
    for idx, beat in enumerate(beats):
        if only_beats is not None and id(beat) not in only_beats:
            continue
        sec_key = beat.section.strip().casefold()
        sec_base = sec_key.split(":", 1)[0].strip()
        span: tuple[float, float] | None = None
        if sec_key in by_exact:
            occ = exact_used.get(sec_key, 0)
            span_list = by_exact[sec_key]
            span = span_list[min(occ, len(span_list) - 1)]
            exact_used[sec_key] = occ + 1
        elif sec_base in by_base:
            occ = base_used.get(sec_base, 0)
            span_list = by_base[sec_base]
            span = span_list[min(occ, len(span_list) - 1)]
            base_used[sec_base] = occ + 1

        code = ""
        if span is not None:
            sec_start, sec_end = span
            mid = 0.5 * (sec_start + sec_end)
            slot = _blueprint_slot_for_time(blueprint, mid)
            if slot is not None:
                code = slot.setup.strip().upper()
                if duration > 45.0 and sec_end <= 45.0 and code not in ("A", "B"):
                    code = "A" if sec_end <= 24.0 else "B"
        if not code:
            for slot in blueprint:
                if sec_key and (
                    slot.section.strip().casefold() == sec_key
                    or any(s.strip().casefold() == sec_key for s in slot.sections)
                ):
                    code = slot.setup.strip().upper()
                    if duration > 45.0 and slot.end_sec <= 45.0 and code not in ("A", "B"):
                        code = "A" if slot.end_sec <= 24.0 else "B"
                    break
        if not code:
            slot = blueprint[min(idx, len(blueprint) - 1)]
            code = slot.setup.strip().upper()
            if duration > 45.0 and slot.end_sec <= 45.0 and code not in ("A", "B"):
                code = "A" if slot.end_sec <= 24.0 else "B"
        if code:
            beat.visual_setup = code
            if beat.visual_beat.startswith(f"Visual staging for {beat.section} under setup "):
                beat.visual_beat = f"Visual staging for {beat.section} under setup {code}."


def _build_default_section_beats(analysis: Analysis, lyrics_text: str) -> list[SectionBeat]:
    spans = _section_spans_for_bible(analysis, lyrics_text)
    genre_name = analysis.genre.genre if analysis.genre is not None else None
    syl_rate = (
        analysis.track_profile.syllables_per_second if analysis.track_profile is not None else None
    )
    beats: list[SectionBeat] = []
    for name, start_t, _end_t, energy in spans:
        asl = _default_asl_for_section(
            name,
            analysis.tempo_bpm,
            energy,
            genre=genre_name,
            syllables_per_second=syl_rate,
        )
        prog = _default_scale_progression(name, genre=genre_name, syllables_per_second=syl_rate)
        setup = _default_setup_for_section(name, start_t, analysis.duration)
        beats.append(
            SectionBeat(
                section=name,
                emotion="peak" if energy >= 0.7 else ("restrained" if energy < 0.4 else "building"),
                visual_beat=f"Visual staging for {name} under setup {setup}.",
                camera_energy=f"Target ASL {asl:.1f}s with {' -> '.join(f.value for f in prog)}.",
                target_asl_sec=asl,
                shot_scale_progression=prog,
                visual_setup=setup,
            )
        )
    return beats


def _pick_anchor_lines(analysis: Analysis, lyrics_text: str) -> list[str]:
    candidates: list[tuple[int, str]] = []
    seen: set[str] = set()
    for ln in parse_lyrics(lyrics_text):
        txt = " ".join(ln.text.split())
        if not txt or txt.casefold() in seen:
            continue
        seen.add(txt.casefold())
        prio = 2 if is_hook_section(ln.section) else 1
        candidates.append((prio, txt))
    for aln in analysis.lyric_lines:
        txt = " ".join(aln.text.split())
        if not txt or txt.casefold() in seen:
            continue
        seen.add(txt.casefold())
        prio = 2 if is_hook_section(aln.section) else 1
        candidates.append((prio, txt))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [txt for _, txt in candidates[:5]]


def _build_rule_based_interpretation(
    analysis: Analysis,
    lyrics_text: str,
    style_text: str,
    video_style: VideoStyle,
) -> SongInterpretation:
    instrumental = _is_instrumental_track(analysis, lyrics_text, video_style)
    beats = _build_default_section_beats(analysis, lyrics_text)
    napkin = (
        "Single backlit architectural threshold in stark silhouette."
        if video_style is VideoStyle.VISUAL
        else "Single figure framed in an architectural doorway backlit by high-contrast key light."
    )
    anchor_lines = [] if instrumental else _pick_anchor_lines(analysis, lyrics_text)
    literal_traps: list[str] = []
    if not instrumental:
        all_lyrics = " ".join([lyrics_text, *(ln.text for ln in analysis.lyric_lines)]).lower()
        for trap in ("driving through the rain", "crying on the floor", "looking in the mirror"):
            if trap in all_lyrics:
                literal_traps.append(trap)
        if not literal_traps and anchor_lines:
            literal_traps.append(f"literal enactment of '{anchor_lines[0][:40]}'")
    return SongInterpretation(
        meaning=(
            f"Rule-based visual arc shaped around {style_text.strip() or 'the musical dynamics'}."
        ),
        tone="restrained and atmospheric",
        music_feel=f"~{analysis.tempo_bpm or 120:.0f} BPM pulse driving lighting and framing.",
        visual_motifs=[napkin, "threshold light shift"],
        literal_traps=literal_traps,
        lyric_music_friction=""
        if instrumental
        else "Emotional subtext contrasted with sonic drive.",
        anchor_lines=anchor_lines,
        napkin_motif=napkin,
        section_beats=beats,
    )


def _build_default_setup_blueprint(
    analysis: Analysis, beats: Sequence[SectionBeat], lyrics_text: str
) -> list[SetupBlueprintSlot]:
    duration = max(1.0, analysis.duration)
    spans = _section_spans_for_bible(analysis, lyrics_text)
    if duration > 45.0:
        if spans:
            grouped: dict[str, list[tuple[str, float, float, float]]] = {}
            for name, start_t, end_t, energy in spans:
                code = _default_setup_for_section(name, start_t, duration)
                grouped.setdefault(code, []).append((name, start_t, end_t, energy))
            slots: list[SetupBlueprintSlot] = []
            for code in _SETUP_TIERS:
                items = grouped.get(code)
                if not items:
                    continue
                s0 = min(x[1] for x in items)
                s1 = max(x[2] for x in items)
                avg_e = sum(x[3] for x in items) / len(items)
                sec_names = list(dict.fromkeys(x[0] for x in items))
                slots.append(
                    SetupBlueprintSlot(
                        setup=code,
                        section=sec_names[0],
                        sections=sec_names,
                        label=f"Setup {code}: {sec_names[0]}",
                        start_sec=s0,
                        end_sec=s1,
                        energy=max(1, min(10, round(avg_e * 10))),
                        description=f"Visual world {code} serving {', '.join(sec_names)}.",
                        notes=f"Escalation tier {code}",
                    )
                )
            min_slots = 5 if (duration - 45.0) >= 1.5 else 4
            if (
                len(slots) >= min_slots
                and all(s.start_sec >= 45.0 for s in slots if s.setup in ("C", "D", "E"))
                and any(s.setup in ("C", "D", "E") and s.end_sec > 45.0 for s in slots)
            ):
                if slots[0].setup in ("A", "B") and slots[0].start_sec > 0.0:
                    slots[0].start_sec = 0.0
                if slots[-1].end_sec < duration - 0.5:
                    slots[-1].end_sec = round(duration, 2)
                if all(abs(a.end_sec - b.start_sec) <= 0.5 for a, b in zip(slots[:-1], slots[1:])):
                    return slots
        # Uniform escalation across duration respecting <= 45s rationing
        # (A/B in [0, 45], C/D/E > 45s).
        b1 = 22.5
        b2 = 45.0
        rem = duration - 45.0
        dur_end = round(duration, 3) if round(duration, 2) <= 45.0 else round(duration, 2)
        if rem >= 1.5:
            b3 = round(45.0 + rem / 3.0, 2)
            b4 = round(45.0 + (2.0 * rem) / 3.0, 2)
            windows = [
                ("A", "Intro / Verse 1", 0.0, b1, 3),
                ("B", "Chorus 1", b1, b2, 7),
                ("C", "Verse 2 Flip", b2, b3, 6),
                ("D", "Bridge Strip-back", b3, b4, 4),
                ("E", "Final Chorus Peak", b4, dur_end, 9),
            ]
        elif rem >= 0.5:
            b3 = round(45.0 + rem * 0.5, 2)
            windows = [
                ("A", "Intro / Verse 1", 0.0, b1, 3),
                ("B", "Chorus 1", b1, b2, 7),
                ("C", "Verse 2 Flip", b2, b3, 6),
                ("E", "Final Chorus Peak", b3, dur_end, 9),
            ]
        else:
            windows = [
                ("A", "Intro / Verse 1", 0.0, b1, 3),
                ("B", "Chorus 1", b1, b2, 7),
                ("C", "Final Peak", b2, dur_end, 9),
            ]
        return [
            SetupBlueprintSlot(
                setup=code,
                section=label,
                sections=[label],
                label=label,
                start_sec=s0,
                end_sec=s1,
                energy=e_val,
                description=f"Setup {code} visual treatment.",
                notes=f"Tier {code}",
            )
            for code, label, s0, s1, e_val in windows
            if s1 > s0
        ]
    half = round(duration * 0.5, 2)
    sec_names = [b.section for b in beats] if beats else ["Part 1", "Part 2"]
    return [
        SetupBlueprintSlot(
            setup="A",
            section=sec_names[0],
            sections=sec_names[:1],
            label="Opening Setup A",
            start_sec=0.0,
            end_sec=half,
            energy=4,
            description="Initial visual setup.",
            notes="Establish world",
        ),
        SetupBlueprintSlot(
            setup="B",
            section=sec_names[-1],
            sections=sec_names[1:] or sec_names[:1],
            label="Escalation Setup B",
            start_sec=half,
            end_sec=round(duration, 2),
            energy=8,
            description="Escalated visual setup.",
            notes="Second-half payoff",
        ),
    ]


def _resolve_escalation_anchor_sec(analysis: Analysis) -> float | None:
    if analysis.duration < 90.0:
        return None
    timeline = section_timeline(analysis)
    late_sections = [t for t, _ in timeline if 55.0 <= t <= 90.0]
    if late_sections:
        return round(late_sections[0], 3)
    mid_sections = [t for t, _ in timeline if 35.0 <= t < 55.0]
    if mid_sections:
        return round(mid_sections[-1], 3)
    if analysis.blind_gut is not None:
        for z in analysis.blind_gut.fatigue_zones:
            if z.severity > 0.70 and 0.0 < z.start_sec <= 90.0:
                return round(z.start_sec, 3)
        for anchor in analysis.blind_gut.emotional_gravity_anchors:
            if 30.0 <= anchor.timestamp_sec <= 90.0:
                return round(anchor.timestamp_sec, 3)
    if analysis.cues is not None:
        for cue_t in (
            analysis.cues.second_peak,
            analysis.cues.main_peak,
            analysis.cues.breakdown,
            analysis.cues.first_lift,
        ):
            if cue_t is not None and 30.0 <= cue_t <= 90.0:
                return round(cue_t, 3)
    return round(min(85.0, analysis.duration * 0.72), 3)


def _finalize_visual_bible(
    manifest: Manifest,
    config: ProjectConfig,
    analysis: Analysis,
    lyrics_text: str,
    style_text: str,
    *,
    video_style: VideoStyle,
    from_llm: bool,
) -> None:
    bible = manifest.visual_bible
    if bible.scale_intimate_to_massive is None and analysis.blind_gut is not None:
        bible.scale_intimate_to_massive = (
            analysis.blind_gut.physical_temperature.sensory_coordinates.scale_intimate_to_massive
        )
    bible.dominant_hues = _normalize_dominant_hues(
        bible.dominant_hues, bible.palette, style_text, analysis
    )
    if not bible.deliberate_subversion.strip() and not bible.camera_physics.strip():
        bible.camera_physics = _derive_camera_physics(style_text, analysis, config)

    sync_all_beats = not from_llm
    beats_missing_setup: set[int] = set()
    if not from_llm:
        bible.interpretation = _build_rule_based_interpretation(
            analysis, lyrics_text, style_text, video_style
        )
    elif bible.interpretation is not None:
        interp = bible.interpretation
        if not interp.section_beats:
            interp.section_beats = _build_default_section_beats(analysis, lyrics_text)
            sync_all_beats = True
        else:
            genre_name = (
                genre_mod.resolve_genre_name(analysis, config.music.genre)
                if (analysis.genre is not None or config.music.genre != "auto")
                else None
            )
            syl_rate = (
                analysis.track_profile.syllables_per_second
                if analysis.track_profile is not None
                else None
            )
            for beat in interp.section_beats:
                if beat.target_asl_sec is None:
                    beat.target_asl_sec = _default_asl_for_section(
                        beat.section,
                        analysis.tempo_bpm,
                        0.5,
                        genre=genre_name,
                        syllables_per_second=syl_rate,
                    )
                if not beat.shot_scale_progression:
                    beat.shot_scale_progression = _default_scale_progression(
                        beat.section,
                        genre=genre_name,
                        syllables_per_second=syl_rate,
                    )
                if not beat.visual_setup:
                    beats_missing_setup.add(id(beat))

    if bible.interpretation is not None and _is_instrumental_track(
        analysis, lyrics_text, video_style
    ):
        bible.interpretation.literal_traps = []
        bible.interpretation.anchor_lines = []

    beats = bible.interpretation.section_beats if bible.interpretation else []
    if not bible.setup_blueprint:
        bible.setup_blueprint = _build_default_setup_blueprint(analysis, beats, lyrics_text)
    if (
        bible.interpretation is not None
        and bible.interpretation.section_beats
        and bible.setup_blueprint
        and (sync_all_beats or beats_missing_setup)
    ):
        spans = _section_spans_for_bible(analysis, lyrics_text)
        _sync_section_beats_to_blueprint(
            bible.interpretation.section_beats,
            bible.setup_blueprint,
            spans,
            analysis.duration,
            only_beats=None if sync_all_beats else beats_missing_setup,
        )

    if analysis.duration >= 90.0:
        if (
            bible.escalation_anchor_sec is None
            or bible.escalation_anchor_sec <= 0.0
            or bible.escalation_anchor_sec > 90.0
        ):
            bible.escalation_anchor_sec = _resolve_escalation_anchor_sec(analysis)
    elif bible.escalation_anchor_sec is not None and (
        bible.escalation_anchor_sec <= 0.0 or bible.escalation_anchor_sec > analysis.duration
    ):
        bible.escalation_anchor_sec = None


def _subdivide_span_on_beats(
    start: float,
    end: float,
    target_asl: float,
    beats: Sequence[float],
    min_seg: float,
) -> list[tuple[float, float]]:
    duration = end - start
    if duration <= target_asl * 1.25 or duration < 2.0 * min_seg:
        return [(start, end)]
    count = max(2, min(int(duration // max(0.5, min_seg)), round(duration / target_asl)))
    if count <= 1:
        return [(start, end)]
    cuts = [start]
    for k in range(1, count):
        ideal = start + duration * k / count
        lo = cuts[-1] + min_seg
        hi = end - (count - k) * min_seg
        if hi < lo - 1e-6:
            break
        candidates = [b for b in beats if lo - 1e-6 <= b <= hi + 1e-6]
        chosen = min(candidates, key=lambda b: abs(b - ideal)) if candidates else ideal
        chosen = round(max(lo, min(hi, chosen)), 3)
        if chosen > cuts[-1] + 0.05 and end - chosen >= min_seg - 1e-6:
            cuts.append(chosen)
    cuts.append(end)
    return list(zip(cuts[:-1], cuts[1:]))


def _retime_shots_for_section_asl(
    manifest: Manifest,
    config: ProjectConfig,
    analysis: Analysis,
    *,
    explicit_sections: set[str],
    from_llm: bool,
) -> None:
    video = config.video
    if video.cut_mode == "scored":
        return
    interp = manifest.visual_bible.interpretation
    if from_llm and not explicit_sections:
        return
    # Preserve short/standard BPM deterministic bar cuts; adjust high-BPM long tracks for
    # Step 7 BPM pacing physics so fast BPM tracks naturally cut shorter than slow ballads.
    if not from_llm and (analysis.tempo_bpm < 130.0 or analysis.duration <= 30.0):
        return
    if interp is None or not interp.section_beats:
        return

    locks = editorial_lock_spans(analysis)
    new_shots: list[Shot] = []
    changed = False
    for shot in manifest.shots:
        if locks and any(min(shot.end, lk.end) > max(shot.start, lk.start) + 1e-3 for lk in locks):
            new_shots.append(shot)
            continue
        beat = manifest.visual_bible.find_section_beat(shot.section)
        if beat is None or beat.target_asl_sec is None:
            new_shots.append(shot)
            continue
        sec_key = beat.section.strip().casefold()
        if from_llm and sec_key not in explicit_sections:
            new_shots.append(shot)
            continue
        target_asl = beat.target_asl_sec
        standalone_min = 0.8 if video.multi_take_coverage else min(1.5, video.max_clip_seconds)
        min_seg = max(standalone_min, min(video.min_clip_seconds, target_asl * 0.65))
        if shot.duration <= target_asl * 1.25 or shot.duration < 2.0 * min_seg:
            new_shots.append(shot)
            continue
        sub_spans = _subdivide_span_on_beats(
            shot.start, shot.end, target_asl, analysis.beats, min_seg
        )
        if len(sub_spans) <= 1:
            new_shots.append(shot)
            continue
        changed = True
        for sub_s, sub_e in sub_spans:
            sub_lyrics_parts = [
                ln.text.strip()
                for ln in analysis.lyric_lines
                if (
                    ln.start is not None
                    and ln.end is not None
                    and min(sub_e, ln.end) > max(sub_s, ln.start)
                    and ln.text.strip()
                )
            ]
            sub_lyrics = " / ".join(sub_lyrics_parts) if sub_lyrics_parts else shot.lyrics
            bar_vals = [
                analysis.bar_intensity[i]
                for i, b in enumerate(analysis.bars)
                if i < len(analysis.bar_intensity) and sub_s - 0.1 <= b < sub_e
            ]
            sub_intensity = round(sum(bar_vals) / len(bar_vals), 3) if bar_vals else shot.intensity
            new_shots.append(
                shot.model_copy(
                    deep=True,
                    update={
                        "start": sub_s,
                        "end": sub_e,
                        "lyrics": sub_lyrics,
                        "intensity": sub_intensity,
                    },
                )
            )
    if not changed:
        return
    for idx, shot in enumerate(new_shots):
        shot_id = f"s{idx + 1:03d}"
        next_shot = new_shots[idx + 1] if idx + 1 < len(new_shots) else None
        next_trans = next_shot.transition_in if next_shot is not None else "cut"
        keep_tail = (
            video.section_transition != "none"
            and next_shot is not None
            and next_shot.continuity is not ContinuityMode.CONTINUE
            and not (shot.end_frame_path or shot.requires_first_last_frame)
            and _is_section_boundary_for_handles(shot.section, next_shot.section)
        )
        head_h, tail_h = _shot_handles(
            shot.duration,
            video.handle_seconds,
            transition_in=shot.transition_in,
            transition_out=next_trans,
            default_transition=video.transition,
            keep_tail_handle=keep_tail,
        )
        slice_start = max(0.0, shot.start - head_h)
        slice_end = min(analysis.duration, shot.end + tail_h)
        shot.id = shot_id
        shot.index = idx
        shot.audio_slice = AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=round(slice_start, 3),
            end=round(slice_end, 3),
            head_handle=round(shot.start - slice_start, 3),
        )
        shot.num_frames = frames_for(
            slice_end - slice_start, video.fps, video.frame_multiple, video.frame_offset
        )
        shot.still.attempts_allowed = config.attempt_budget(shot.start, kind=AssetKind.STILL)
        shot.video.attempts_allowed = config.attempt_budget(shot.start, kind=AssetKind.VIDEO)
    manifest.shots = new_shots


def _is_minor_somber_audio(analysis: Analysis | None) -> bool:
    """True when structured ``Analysis.musical_features`` indicates a somber minor-key profile."""
    if analysis is None or analysis.musical_features is None:
        return False
    mf = analysis.musical_features
    is_minor = mf.mode == "minor" or (
        mf.mode is None and isinstance(mf.key, str) and mf.key.strip().lower().endswith("minor")
    )
    if not is_minor:
        return False
    # Exempt bright, heavily percussive minor-key club/dance tracks from the somber smile guard.
    return not (mf.brightness == "bright" and mf.percussiveness in ("rhythmic", "percussive"))


def _compute_vocal_effort_tier(
    shot: Shot,
    analysis: Analysis,
    regime: VocalDeliveryRegime,
    clamped_intensity: float,
) -> VocalEffortTier:
    """Map discrete vocal regime or normalized per-shot RMS/peak energy to an effort tier."""
    if regime == "belt":
        return "belt_peak"
    if regime == "whisper":
        return "intimate"

    # Normalized per-shot RMS/peak tier fallback from structured Analysis bar & sustain energies
    # when no discrete stem_autopsy vocal_delivery_regime trigger fired on this shot.
    shot_bars: list[float] = []
    all_vocal_bars: list[float] = []
    bars = analysis.bars
    intensities = analysis.bar_intensity
    n_bars = min(len(bars), len(intensities))
    for idx in range(n_bars):
        val = float(intensities[idx])
        if not math.isfinite(val):
            continue
        b_start = float(bars[idx])
        b_end = float(bars[idx + 1]) if idx + 1 < n_bars else max(b_start + 0.5, analysis.duration)
        if min(shot.end, b_end) > max(shot.start, b_start):
            shot_bars.append(val)
        if not analysis.vocal_windows or any(
            min(b_end, w.end) > max(b_start, w.start) for w in analysis.vocal_windows
        ):
            all_vocal_bars.append(val)

    sustain_peaks = [
        float(sp.peak_energy)
        for sp in (analysis.vocal_sustains or ())
        if min(shot.end, sp.end) > max(shot.start, sp.start) and math.isfinite(sp.peak_energy)
    ]
    if shot_bars:
        shot_mean = sum(shot_bars) / len(shot_bars)
        shot_peak = max(shot_bars)
        if sustain_peaks:
            shot_peak = max(shot_peak, max(sustain_peaks))
        raw_energy = 0.60 * shot_mean + 0.40 * shot_peak
    else:
        shot_peak = (
            max(clamped_intensity, max(sustain_peaks)) if sustain_peaks else clamped_intensity
        )
        raw_energy = 0.60 * clamped_intensity + 0.40 * shot_peak

    effective_energy = raw_energy
    if len(all_vocal_bars) >= 4:
        ordered = sorted(all_vocal_bars)
        p10 = ordered[max(0, int(round(0.10 * (len(ordered) - 1))))]
        p90 = ordered[min(len(ordered) - 1, int(round(0.90 * (len(ordered) - 1))))]
        spread = p90 - p10
        if spread >= 0.15:
            rel = max(0.0, min(1.0, (raw_energy - p10) / spread))
            effective_energy = 0.55 * raw_energy + 0.45 * rel

    if effective_energy >= 0.72 or (shot_peak >= 0.85 and clamped_intensity >= 0.62):
        return "belt_peak"
    if effective_energy < 0.34 and shot_peak < 0.48:
        return "intimate"
    return "moderate"


def _collect_shot_musical_cues(shot: Shot, analysis: Analysis | None) -> _ShotCueBundle:
    clamped_intensity = round(max(0.0, min(1.0, float(shot.intensity))), 3)
    if analysis is None:
        return _ShotCueBundle([], False, False, [], False, False, None)

    cues: list[str] = []
    motion_hints: list[str] = []
    editorial_lock = False
    in_fatigue_zone = False
    has_anticipation_cue = False
    hold_no_anticipation = False
    has_breath_intake = False
    has_vulnerability_peak = False
    regime_overlap: dict[VocalDeliveryRegime, float] = {"whisper": 0.0, "belt": 0.0}
    is_broll = shot.type is ShotType.BROLL

    def _add(
        cue: str,
        *,
        motion_hint: str = "",
    ) -> None:
        if cue not in cues:
            cues.append(cue)
        if motion_hint and motion_hint not in motion_hints:
            motion_hints.append(motion_hint)

    # 1. Step 5 Isolated Stem Autopsy events
    shot_presence = resolve_stem_presence(analysis, start=shot.start, end=shot.end)
    drums_absent = shot_presence.is_absent("drums")
    if analysis.stem_autopsy is not None:
        for evt in analysis.stem_autopsy.events:
            ev_s = min(evt.visual_trigger_sec, evt.audio_start_sec)
            ev_e = max(evt.audio_end_sec, evt.audio_start_sec + 0.05)
            if min(shot.end, ev_e) <= max(shot.start, ev_s):
                continue
            etype = evt.type
            if drums_absent and etype in ("drum_fill_transition", "percussive_swell"):
                continue
            if evt.editorial_lock:
                editorial_lock = True
            if evt.fatigue_override:
                in_fatigue_zone = True
            if (
                evt.visual_trigger_sec < evt.audio_start_sec
                and abs(shot.start - evt.audio_start_sec) <= 0.6
            ):
                has_anticipation_cue = True
            if etype == "harmonic_pivot_cue":
                _add("harmonic_pivot_cue: color-temperature shift and lighting pivot")
            elif etype == "harmonic_riser_sweep":
                _add(
                    "harmonic_riser_sweep: rising tension and tightening light",
                    motion_hint="Rising light intensity and tightening push-in.",
                )
                has_anticipation_cue = True
            elif etype == "harmonic_ostinato_entry":
                _add(
                    "harmonic_ostinato_entry: internal-frame motion or light flicker",
                    motion_hint=(
                        "Rhythmic internal frame motion and subtle light flicker on the ostinato."
                    ),
                )
            elif etype in ("reverb_tail_linger", "master_silence_gap"):
                _add(
                    f"{etype}: atmospheric hold and camera glide",
                    motion_hint="Slow atmospheric camera glide holding on the lingering decay.",
                )
                if etype == "master_silence_gap":
                    editorial_lock = True
                hold_no_anticipation = True
            elif etype == "sub_bass_impact":
                _add(
                    "sub_bass_impact: low-angle wide-lens dolly weight",
                    motion_hint="Low-angle wide-lens dolly push carrying sub-bass weight.",
                )
                has_anticipation_cue = True
            elif etype == "sub_bass_dropout":
                _add(
                    "sub_bass_dropout: weightless elevated framing",
                    motion_hint="Weightless floating camera drift as sub-bass drops out.",
                )
            elif etype == "bass_pitch_glide":
                _add(
                    "bass_pitch_glide: elastic lateral glide",
                    motion_hint="Smooth elastic lateral camera glide following the bass slide.",
                )
            elif etype == "bass_register_shift":
                _add(
                    "bass_register_shift: camera height and lens shift",
                    motion_hint="Camera height shifts with the bass register change.",
                )
            elif etype == "vocal_breath_intake":
                has_breath_intake = True
                _add(
                    "vocal_breath_intake: push tight eyeline anticipation",
                    motion_hint=(
                        "Intimate lens push-in on the breath intake."
                        if is_broll
                        else "Intimate push-in onto the singer's eye-line as breath draws."
                    ),
                )
                has_anticipation_cue = True
            elif etype == "vocal_vulnerability_peak":
                has_vulnerability_peak = True
                _add(
                    "vocal_vulnerability_peak: lock unbroken eyeline intimacy",
                    motion_hint=(
                        "Unbroken intimate lens lock in a single steady take." if is_broll else ""
                    ),
                )
                editorial_lock = True
            elif etype == "vocal_delivery_regime":
                _add("vocal_delivery_regime: delivery distance match")
                overlap = max(0.0, min(shot.end, ev_e) - max(shot.start, ev_s))
                cue_low = (evt.director_cue or "").strip().lower()
                hnr_val = evt.metrics.get("hnr_db")
                rms_rel = evt.metrics.get("rms_rel_median_db")
                f0_pct = evt.metrics.get("f0_percentile")
                # Check explicit director_cue tokens before acoustic-metric fallbacks so raspy
                # low-HNR belted or harsh screamed passages are never misclassified as whisper.
                if (
                    "belt" in cue_low
                    or "hero" in cue_low
                    or "harsh" in cue_low
                    or "scream" in cue_low
                ):
                    regime_overlap["belt"] += overlap
                elif "intimate" in cue_low or "whisper" in cue_low:
                    regime_overlap["whisper"] += overlap
                elif hnr_val is not None and hnr_val >= 8.0 and (f0_pct is None or f0_pct >= 70.0):
                    regime_overlap["belt"] += overlap
                elif hnr_val is not None and hnr_val < 4.5 and (rms_rel is None or rms_rel <= 2.0):
                    regime_overlap["whisper"] += overlap
            elif etype == "vocal_stereo_stack":
                _add("vocal_stereo_stack: layered ensemble scale")
            elif etype == "drum_fill_transition":
                _add(
                    "drum_fill_transition: kinetic anticipation bridge",
                    motion_hint="Brisk kinetic anticipation leading into the downbeat.",
                )
                has_anticipation_cue = True
            elif etype == "percussive_swell":
                _add(
                    "percussive_swell: accelerating frame motion",
                    motion_hint="Accelerating movement in frame with the percussive swell.",
                )
            elif etype == "drum_dropout_void":
                _add(
                    "drum_dropout_void: suppress cuts enforce camera glide",
                    motion_hint="Smooth unbroken camera glide through the drum dropout void.",
                )
                editorial_lock = True
                hold_no_anticipation = True

    # 2. CutFeatures signals (works even when stem_autopsy / blind_gut are None)
    if analysis.cut_features is not None:
        cf = analysis.cut_features
        tol = 0.15
        if any(shot.start - tol <= t <= shot.end + tol for t in (*cf.chord_changes, *cf.cadences)):
            _add("chord_pivot: color-temperature shift and lighting pivot")
        if any(shot.start - tol <= t <= shot.end + tol for t in cf.bass_entries):
            _add(
                "bass_entry: low-angle wide-lens dolly weight",
                motion_hint="Low-angle wide-lens dolly push carrying bass weight.",
            )
            has_anticipation_cue = True
        if any(min(shot.end, sp.end) > max(shot.start, sp.start) for sp in cf.drum_mutes):
            _add(
                "drum_mute_void: suppress cuts enforce camera glide",
                motion_hint="Smooth unbroken camera glide through the drum mute.",
            )
            editorial_lock = True
            hold_no_anticipation = True
        if cf.build_spans and any(
            min(shot.end, sp.end) > max(shot.start, sp.start) for sp in cf.build_spans
        ):
            _add(
                "build_span: rising tension push",
                motion_hint="Tightening push-in as the build rises.",
            )
            has_anticipation_cue = True
        if cf.tail_start is not None and shot.end > cf.tail_start:
            _add(
                "outro_tail: hit-aligned final beat cut (no static outro hold)",
                motion_hint=(
                    "Active visual motion through the final musical hit for a crisp "
                    "hit-aligned cut."
                ),
            )

    # 3. Step 1 Blind Gut fatigue zones & emotional gravity anchors
    if analysis.blind_gut is not None:
        for zone in analysis.blind_gut.fatigue_zones:
            if zone.severity > 0.70 and min(shot.end, zone.end_sec) > max(
                shot.start, zone.start_sec
            ):
                in_fatigue_zone = True
                _add("fatigue_zone_escalation: perspective flip and setup shift")
        for anchor in analysis.blind_gut.emotional_gravity_anchors:
            if shot.start - 0.5 <= anchor.timestamp_sec <= shot.end + 0.5:
                _add(f"emotional_gravity_anchor: {anchor.role} climax")
                has_anticipation_cue = True

    if analysis.stem_autopsy is not None:
        for zone in analysis.stem_autopsy.fatigue_override_zones:
            if zone.severity > 0.70 and min(shot.end, zone.end_sec) > max(
                shot.start, zone.start_sec
            ):
                in_fatigue_zone = True
                _add("fatigue_zone_escalation: perspective flip and setup shift")

    if shot.type is ShotType.PERFORMANCE:
        poly_spans = _polyphonic_vocal_spans(analysis)
        if poly_spans and _shot_polyphony_metrics(shot, analysis, poly_spans)[3]:
            _add(
                "vocal_polyphony: overlapping voices — stage physical performance, "
                "reaction, or wide movement with mouth closed"
            )

    belt_ov = regime_overlap["belt"]
    whisper_ov = regime_overlap["whisper"]
    has_vocal_window = any(
        (min(shot.end, w.end) - max(shot.start, w.start)) >= 0.10 for w in analysis.vocal_windows
    ) or any(
        (min(shot.end, t.end) - max(shot.start, t.start)) >= 0.10
        for t in (analysis.vocal_turns or ())
    )
    has_sustained_vowel = shot_overlaps_vocal_sustain(shot, analysis)
    pre_onset_silence = compute_pre_onset_silence_seconds(shot, analysis)
    has_vocal_context = bool(
        has_breath_intake
        or has_vulnerability_peak
        or belt_ov > 0.0
        or whisper_ov > 0.0
        or (shot.lyrics and shot.lyrics.strip())
        or has_vocal_window
        or has_sustained_vowel
        or (shot.type is ShotType.LIPSYNC and pre_onset_silence is not None)
    )
    vocal_dynamics: VocalDynamics | None = None
    if has_vocal_context:
        if belt_ov > 0.0 and whisper_ov == 0.0:
            regime: VocalDeliveryRegime = "belt"
        elif whisper_ov > 0.0 and belt_ov == 0.0:
            regime = "whisper"
        elif belt_ov > 0.0 and whisper_ov > 0.0:
            if belt_ov > whisper_ov * 1.2:
                regime = "belt"
            elif whisper_ov > belt_ov * 1.2:
                regime = "whisper"
            else:
                regime = "belt" if clamped_intensity >= 0.55 else "whisper"
        else:
            regime = "normal"
        effort_tier = _compute_vocal_effort_tier(shot, analysis, regime, clamped_intensity)
        raw_bpm = analysis.tempo_bpm if analysis is not None else 0.0
        persisted_bpm = (
            round(float(raw_bpm), 2)
            if (not isinstance(raw_bpm, bool) and math.isfinite(raw_bpm) and raw_bpm > 0.0)
            else None
        )
        vocal_dynamics = VocalDynamics(
            delivery_regime=regime,
            effort_tier=effort_tier,
            minor_key_somber=_is_minor_somber_audio(analysis),
            breath_intake=has_breath_intake,
            vulnerability_peak=has_vulnerability_peak,
            intensity=clamped_intensity,
            pre_onset_silence_seconds=pre_onset_silence,
            sustained_vowel=has_sustained_vowel,
            tempo_bpm=persisted_bpm,
        )

    return _ShotCueBundle(
        cues=cues,
        editorial_lock=editorial_lock,
        in_fatigue_zone=in_fatigue_zone,
        motion_hints=motion_hints,
        has_anticipation_cue=has_anticipation_cue,
        hold_no_anticipation=hold_no_anticipation,
        vocal_dynamics=vocal_dynamics,
    )


_TRAP_STRIP_CHARS = " \t\r\n.,!?;:'\"-–—"


def _format_trap_replacement(base_rep: str, prefix: str) -> str:
    if not base_rep:
        return ""
    stripped_before = prefix.rstrip(" \t\r")
    at_sentence_start = not stripped_before or stripped_before.endswith((".", "!", "?", "\n"))
    first = base_rep[0]
    if at_sentence_start:
        return first.upper() + base_rep[1:]
    if first.isupper() and (len(base_rep) == 1 or not base_rep[1].isupper()):
        return first.lower() + base_rep[1:]
    return base_rep


def _scrub_literal_traps(text: str, traps: Sequence[str], replacement: str) -> str:
    base_rep = replacement.strip().rstrip(".!?") or "atmospheric light and shadow"
    cleaned_traps = sorted(
        {clean for trap in traps if (clean := trap.strip(_TRAP_STRIP_CHARS))},
        key=len,
        reverse=True,
    )
    updated = text
    if cleaned_traps:
        branches: list[str] = []
        for clean in cleaned_traps:
            start_bound = r"\b" if (clean[0].isalnum() or clean[0] == "_") else ""
            end_bound = r"\b" if (clean[-1].isalnum() or clean[-1] == "_") else ""
            branches.append(f"{start_bound}{re.escape(clean)}{end_bound}")
        pattern = re.compile("|".join(branches), re.IGNORECASE)

        def _sub_match(match: re.Match[str]) -> str:
            return _format_trap_replacement(base_rep, text[: match.start()])

        updated = pattern.sub(_sub_match, text)
    updated = re.sub(r",\s*,", ",", updated)
    updated = re.sub(r"\s{2,}", " ", updated).strip(" ,")
    return updated


def _is_early_45s_shot(shot: Shot) -> bool:
    return shot.end <= 45.0 + 1e-6 or (
        shot.start < 45.0 - 1e-6 and 0.5 * (shot.start + shot.end) <= 45.0 + 1e-6
    )


def _resolve_initial_setup(
    shot: Shot,
    creative: ShotCreative | None,
    bible: VisualBible,
    duration: float,
) -> str:
    if creative is not None and creative.visual_setup.strip():
        return creative.visual_setup.strip().upper()
    mid = 0.5 * (shot.start + shot.end)
    slot = _blueprint_slot_for_time(bible.setup_blueprint, mid)
    if slot is not None:
        code = slot.setup.strip().upper()
        if duration > 45.0 and _is_early_45s_shot(shot) and code not in ("A", "B"):
            return "A" if mid <= 22.5 + 1e-6 else "B"
        return code
    beat = bible.find_section_beat(shot.section)
    if beat is not None and beat.visual_setup.strip():
        return beat.visual_setup.strip().upper()
    return _default_setup_for_section(shot.section or "", shot.start, duration)


def _is_ordered_subsequence(target: Sequence[Framing], observed: Sequence[Framing]) -> bool:
    it = iter(observed)
    return all(scale in it for scale in target)


def _enforce_section_scale_progression(
    shots: list[Shot],
    bible: VisualBible,
    lipsync_widest: Framing,
) -> None:
    if bible.interpretation is None or not bible.interpretation.section_beats:
        return
    has_lipsync = any(s.type is ShotType.LIPSYNC for s in shots)
    runs: list[tuple[str, list[Shot]]] = []
    for shot in shots:
        if not shot.section:
            continue
        if runs and runs[-1][0].casefold() == shot.section.casefold():
            runs[-1][1].append(shot)
        else:
            runs.append((shot.section, [shot]))
    for sec_name, run in runs:
        if len(run) < 2:
            continue
        beat = bible.find_section_beat(sec_name)
        if beat is None or len(beat.shot_scale_progression) < 2:
            continue
        prog: list[Framing] = []
        for f in beat.shot_scale_progression:
            if not prog or f is not prog[-1]:
                prog.append(f)
        if len(prog) < 2:
            continue
        framings = [s.framing for s in run]
        if _is_ordered_subsequence(prog, framings):
            continue
        # Step across the section's progression while honoring lipsync_widest.
        widest_idx = _TIGHT_TO_WIDE.index(lipsync_widest)
        n = len(run)
        for idx, shot in enumerate(run):
            p_idx = round(idx * (len(prog) - 1) / (n - 1))
            chosen = prog[p_idx]
            if shot.type is ShotType.LIPSYNC and _TIGHT_TO_WIDE.index(chosen) > widest_idx:
                chosen = lipsync_widest
            if (
                shot.type is ShotType.LIPSYNC
                and len(shot.singers) >= 2
                and chosen is Framing.CLOSE_UP
            ):
                chosen = Framing.MEDIUM_CLOSE
            if (
                has_lipsync
                and _is_guarded_frontal_locked_performance(shot)
                and chosen in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
            ):
                chosen = Framing.WIDE if shot.duration >= 1.5 else Framing.MEDIUM
            if chosen is not shot.framing and not _is_non_overridable_staging(shot, chosen):
                update_shot_spec(shot, framing=chosen)


def _match_anchor_line(lyrics: str, anchor_lines: Sequence[str]) -> str:
    lyr_cf = " ".join(lyrics.split()).casefold()
    if not lyr_cf:
        return ""
    for anchor in anchor_lines:
        anc_cf = " ".join(anchor.split()).casefold()
        if anc_cf and (anc_cf in lyr_cf or lyr_cf in anc_cf):
            return anchor
    lyr_words = set(tokenize(lyr_cf))
    if not lyr_words:
        return ""
    best_anchor = ""
    best_overlap = 0.0
    for anchor in anchor_lines:
        anc_words = set(tokenize(anchor))
        if not anc_words:
            continue
        overlap = len(lyr_words & anc_words) / len(anc_words)
        if overlap >= 0.6 and overlap > best_overlap:
            best_overlap = overlap
            best_anchor = anchor
    return best_anchor


def _enforce_framing_readability_and_cuts(
    shots: Sequence[Shot],
    lipsync_widest: Framing,
) -> None:
    """Repair unreadable <1.5s wide shots and consecutive same-framing jump cuts."""
    scale_order = [Framing.CLOSE_UP, Framing.MEDIUM_CLOSE, Framing.MEDIUM, Framing.WIDE]
    max_ls_idx = scale_order.index(lipsync_widest)
    has_lipsync = any(s.type is ShotType.LIPSYNC for s in shots)

    # 1. Shots under 1.5s cannot read a wide frame; tighten them deterministically.
    for shot in shots:
        if shot.duration < 1.5 and shot.framing is Framing.WIDE:
            guarded_locked_perf = has_lipsync and _is_guarded_frontal_locked_performance(shot)
            target_idx = 2 if (len(shot.characters) >= 2 or guarded_locked_perf) else 1
            if shot.type is ShotType.LIPSYNC:
                target_idx = min(target_idx, max_ls_idx)
            target = scale_order[target_idx]
            if not _is_non_overridable_staging(shot, target):
                if guarded_locked_perf:
                    update_shot_spec(
                        shot, framing=target, face_visibility=FaceVisibilityMode.THREE_QUARTER
                    )
                else:
                    update_shot_spec(shot, framing=target)

    # 2. Break accidental consecutive same-framing jump cuts in the same setting:
    #    - Any run of >= 3 consecutive identical-framing shots in the same setting, OR
    #    - Adjacent same-type shots in the same setting repeating identical explicit camera_angle
    #      and camera_side (zero 30-degree shift).
    same_run = 1
    for idx in range(1, len(shots)):
        prev, curr = shots[idx - 1], shots[idx]
        contiguous_same = (
            prev.framing is curr.framing
            and abs(prev.end - curr.start) <= 1e-2
            and (not prev.setting or not curr.setting or prev.setting == curr.setting)
        )
        if not contiguous_same:
            same_run = 1
            continue
        same_run += 1
        prev_angle = " ".join(prev.camera_angle.split()).casefold()
        curr_angle = " ".join(curr.camera_angle.split()).casefold()
        exact_camera_repeat = (
            prev.type is curr.type
            and bool(prev_angle)
            and prev_angle == curr_angle
            and prev.camera_side == curr.camera_side
        )
        # Only step framing on 3+ same-framing runs when shots carry real LLM camera direction
        # (non-empty camera_angle), so minimal stub-LLM tests that omit camera metadata keep
        # their exact requested framing.
        has_camera_direction = bool(prev_angle and curr_angle)
        if not exact_camera_repeat and not (same_run >= 3 and has_camera_direction):
            continue
        is_together = curr.type is ShotType.LIPSYNC and len(curr.singers) >= 2
        if is_together:
            continue
        cur_idx = scale_order.index(curr.framing)
        max_for_dur = 2 if curr.duration < 1.5 else 3
        allowed_max = min(max_ls_idx, max_for_dur) if curr.type is ShotType.LIPSYNC else max_for_dur
        allowed_min = 1 if len(curr.characters) >= 2 else 0
        if has_lipsync and _is_guarded_frontal_locked_performance(curr):
            allowed_min = max(allowed_min, 2)
        # Prefer stepping wider on tight PERFORMANCE shots so they breathe out into medium/wide;
        # otherwise step tighter on higher intensity and wider on lower intensity.
        if curr.type is ShotType.PERFORMANCE and cur_idx <= 1:
            step_order = (cur_idx + 1, cur_idx - 1)
        else:
            step_order = (
                (cur_idx - 1, cur_idx + 1) if curr.intensity >= 0.55 else (cur_idx + 1, cur_idx - 1)
            )
        for cand_idx in step_order:
            if allowed_min <= cand_idx <= allowed_max and cand_idx != cur_idx:
                cand_framing = scale_order[cand_idx]
                if _is_non_overridable_staging(curr, cand_framing):
                    continue
                update_shot_spec(curr, framing=cand_framing)
                same_run = 1
                break

    # 3. Contrast PERFORMANCE framing against tight LIPSYNC portraits: when a video mixes both
    #    shot types and >=2.0s LLM-directed PERFORMANCE shots are boxed between tight shots (or
    #    >60% of >=2.0s PERFORMANCE shots stay stuck in close_up/medium_close), open eligible
    #    PERFORMANCE shots out to medium/wide so physical staging and scale carry the narrative.
    eligible_perf = [
        i
        for i, s in enumerate(shots)
        if s.type is ShotType.PERFORMANCE and s.duration >= 2.0 and bool(s.camera_angle.strip())
    ]
    if has_lipsync and eligible_perf:
        tight_framings = (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
        tight_perf_count = sum(1 for i in eligible_perf if shots[i].framing in tight_framings)
        too_tight_overall = (tight_perf_count / len(eligible_perf)) > 0.60
        for idx in eligible_perf:
            curr = shots[idx]
            if curr.framing not in tight_framings:
                continue
            prev_shot = shots[idx - 1] if idx > 0 else None
            next_shot = shots[idx + 1] if idx + 1 < len(shots) else None
            prev_tight = prev_shot is not None and prev_shot.framing in tight_framings
            next_tight = next_shot is not None and next_shot.framing in tight_framings
            boxed_tight = prev_tight and next_tight
            if not boxed_tight and not too_tight_overall:
                continue
            neighbor_framings = {s.framing for s in (prev_shot, next_shot) if s is not None}
            preferred = (
                (Framing.WIDE, Framing.MEDIUM)
                if (curr.duration >= 3.0 and curr.intensity >= 0.45)
                else (Framing.MEDIUM, Framing.WIDE)
            )
            chosen = next((f for f in preferred if f not in neighbor_framings), None)
            if chosen is None:
                if not boxed_tight:
                    continue
                chosen = preferred[0]
            if _is_non_overridable_staging(curr, chosen):
                continue
            update_shot_spec(curr, framing=chosen)
            tight_perf_count -= 1
            too_tight_overall = (tight_perf_count / len(eligible_perf)) > 0.60


_CAMERA_OR_FRAMING_HINT_TERMS = (
    "camera",
    "lens",
    "dolly",
    "push-in",
    "push in",
    "pull-back",
    "pull back",
    "glide",
    "drift",
    "steady take",
    "eyeline",
    "eye-line",
    "eye line",
    "breath intake",
    "low-angle",
    "low angle",
    "wide-lens",
    "wide lens",
)


def _select_compatible_fallback_motion_hint(shot: Shot, hints: Sequence[str], base: str) -> str:
    """Pick at most one non-camera motion hint for fallback shots > 2.0s."""
    spec = shot.spec
    if (
        not hints
        or shot.duration <= 2.0
        or (
            spec is not None
            and (
                spec.face_visibility is FaceVisibilityMode.HANDS_DETAIL
                or spec.is_tight_insert is True
            )
        )
    ):
        return ""
    return next(
        (
            h
            for h in hints
            if h
            and h not in base
            and not any(term in h.lower() for term in _CAMERA_OR_FRAMING_HINT_TERMS)
        ),
        "",
    )


def _join_motion_sentence(base: str, addition: str) -> str:
    head, tail = (base or "").strip(), (addition or "").strip()
    if not head or not tail:
        return head or tail
    if head[-1] not in ".!?":
        head = head.rstrip(" ,;:-")
        return f"{head}. {tail}" if head else tail
    return f"{head} {tail}"


def _apply_doc2_guards(
    manifest: Manifest,
    config: ProjectConfig,
    analysis: Analysis | None,
    creative_by_id: dict[str, ShotCreative],
    *,
    synthetic_ids: set[str] | None = None,
) -> None:
    bible = manifest.visual_bible
    interp = bible.interpretation
    duration = max(1.0, analysis.duration if analysis is not None else manifest.duration)
    directed_synthetic = synthetic_ids or set()

    # 1. Cue wiring, hard editorial locks, bounded fallback motion hints, and literal trap scrubbing
    bundles: dict[str, _ShotCueBundle] = {}
    for shot in manifest.shots:
        creative = creative_by_id.get(shot.id)
        bundle = _collect_shot_musical_cues(shot, analysis)
        bundles[shot.id] = bundle
        merged_cues: list[str] = []
        for cue in (*(creative.music_direction_cues if creative else ()), *bundle.cues):
            cleaned = cue.strip()
            if cleaned and cleaned not in merged_cues:
                merged_cues.append(cleaned)
        shot.music_direction_cues = merged_cues
        if analysis is not None:
            shot.vocal_dynamics = bundle.vocal_dynamics
        if bundle.editorial_lock:
            shot.allow_cuts = False
        if creative is None and shot.id not in directed_synthetic:
            base_motion = (
                shot.spec.motion_action
                if shot.spec is not None and shot.spec.motion_action
                else shot.motion_prompt
            )
            chosen_motion_hint = _select_compatible_fallback_motion_hint(
                shot, bundle.motion_hints, base_motion
            )
            if chosen_motion_hint:
                update_shot_spec(
                    shot,
                    motion_action=_join_motion_sentence(base_motion, chosen_motion_hint),
                )
        if interp is not None and interp.literal_traps:
            replacement = (
                "uninhabited atmospheric light and shadow"
                if shot.type is ShotType.BROLL
                else (interp.napkin_motif or "atmospheric light and shadow")
            )
            cur_still = (
                shot.spec.still_scene
                if shot.spec is not None and shot.spec.still_scene
                else shot.still_prompt
            )
            cur_motion = (
                shot.spec.motion_action
                if shot.spec is not None and shot.spec.motion_action
                else shot.motion_prompt
            )
            new_still = _scrub_literal_traps(cur_still, interp.literal_traps, replacement)
            new_motion = _scrub_literal_traps(cur_motion, interp.literal_traps, replacement)
            if new_still != cur_still or new_motion != cur_motion:
                update_shot_spec(shot, still_scene=new_still, motion_action=new_motion)
        if shot.id not in directed_synthetic:
            shot.visual_setup = _resolve_initial_setup(shot, creative, bible, duration)

    # Keep all takes in the same coverage_group locked to one shared visual setup & setting
    # so assembly intercutting never splits A/B/C coverage takes across mismatched locations.
    group_anchor_setup: dict[str, str] = {}
    group_anchor_setting: dict[str, str] = {}
    for s in manifest.shots:
        grp = (s.coverage_group or "").strip()
        if not grp:
            continue
        if (
            grp not in group_anchor_setup
            and s.id not in directed_synthetic
            and s.visual_setup.strip()
        ):
            group_anchor_setup[grp] = s.visual_setup.strip()
        if grp not in group_anchor_setting and s.id not in directed_synthetic and s.setting.strip():
            group_anchor_setting[grp] = s.setting.strip()
    for s in manifest.shots:
        grp = (s.coverage_group or "").strip()
        if grp and grp in group_anchor_setup:
            s.visual_setup = group_anchor_setup[grp]
        elif s.id in directed_synthetic and not s.visual_setup.strip():
            # Synthetic companions (e.g. ``_pc`` splits) may carry no coverage_group; they still
            # need a resolved setup, exactly as before multi-take group anchoring.
            s.visual_setup = _resolve_initial_setup(s, None, bible, duration)
        if grp and grp in group_anchor_setting:
            s.setting = group_anchor_setting[grp]

    # 2. Setup A-E <= 45s early-burn rationing guard
    promote_tail: Shot | None = None
    if duration > 45.0:
        early = [s for s in manifest.shots if _is_early_45s_shot(s)]
        early_ids = {id(s) for s in early}
        late = [s for s in manifest.shots if id(s) not in early_ids]
        tail_shots = [s for s in manifest.shots if s.end > 45.0 + 1e-6]
        early_setups = {s.visual_setup for s in early if s.visual_setup}
        late_setups = {s.visual_setup for s in late if s.visual_setup}
        bp_early_setups = {
            slot.setup.strip().upper()
            for slot in bible.setup_blueprint
            if slot.start_sec < 45.0 - 1e-6 and slot.setup.strip()
        }
        bp_violated = (
            len(bp_early_setups) > 2
            or any(
                slot.setup.strip().upper() in ("C", "D", "E") and slot.start_sec < 45.0 - 1e-6
                for slot in bible.setup_blueprint
            )
            or not any(
                slot.end_sec > 45.0 + 1e-6 and slot.setup.strip().upper() not in bp_early_setups
                for slot in bible.setup_blueprint
            )
        )
        tail_setups = {s.visual_setup for s in tail_shots if s.visual_setup}
        if not late and tail_shots and tail_setups <= early_setups:
            promote_tail = tail_shots[-1]
        shots_burned = bool(early) and (
            len(early_setups) > 2
            or bool(early_setups & {"C", "D", "E"})
            or (bool(late) and not (late_setups - early_setups))
        )
        if shots_burned or bp_violated or promote_tail is not None:
            if shots_burned or bp_violated:
                log.warning(
                    "Early 45s setup burn detected (early=%s, late=%s, bp_early=%s); "
                    "rationing A/B <=45s and C/D/E >45s.",
                    sorted(early_setups),
                    sorted(late_setups),
                    sorted(bp_early_setups),
                )
                if bp_violated or not bible.setup_blueprint:
                    beats = interp.section_beats if interp else []
                    bp_analysis = (
                        analysis
                        if analysis is not None
                        else Analysis(
                            duration=duration,
                            tempo_bpm=120.0,
                            beats=[],
                            bars=[],
                            bar_intensity=[],
                            vocal_windows=[],
                        )
                    )
                    bible.setup_blueprint = _build_default_setup_blueprint(bp_analysis, beats, "")
                    if interp is not None and interp.section_beats:
                        spans = _section_spans_for_bible(bp_analysis, "")
                        _sync_section_beats_to_blueprint(
                            interp.section_beats, bible.setup_blueprint, spans, duration
                        )
            post_45_slot = next(
                (
                    slot
                    for slot in bible.setup_blueprint
                    if slot.end_sec > 45.0 + 1e-6 and slot.setup.strip().upper() not in ("A", "B")
                ),
                None,
            )
            if post_45_slot is None:
                post_45_slot = next(
                    (slot for slot in bible.setup_blueprint if slot.end_sec > 45.0 + 1e-6),
                    None,
                )
            post_45_setup = (
                post_45_slot.setup.strip().upper()
                if post_45_slot is not None and post_45_slot.setup.strip()
                else "C"
            )
            if shots_burned or bp_violated:
                for s in manifest.shots:
                    if promote_tail is not None and id(s) == id(promote_tail):
                        s.visual_setup = post_45_setup
                        continue
                    mid = 0.5 * (s.start + s.end)
                    matched_slot = _blueprint_slot_for_time(bible.setup_blueprint, mid)
                    if matched_slot is not None:
                        code = matched_slot.setup.strip().upper()
                        if id(s) in early_ids and code not in ("A", "B"):
                            code = "A" if mid <= 22.5 + 1e-6 else "B"
                        s.visual_setup = code
                    else:
                        s.visual_setup = "A" if mid <= 22.5 + 1e-6 else "B"
            elif promote_tail is not None:
                promote_tail.visual_setup = post_45_setup

    # 3. Fatigue-zone forced visual setup transition (severity > 0.70)
    fatigue_zones: list[tuple[float, float]] = []
    if analysis is not None:
        if analysis.blind_gut is not None:
            for z in analysis.blind_gut.fatigue_zones:
                if z.severity > 0.70:
                    fatigue_zones.append((z.start_sec, z.end_sec))
        if analysis.stem_autopsy is not None:
            for z in analysis.stem_autopsy.fatigue_override_zones:
                if z.severity > 0.70:
                    fatigue_zones.append((z.start_sec, z.end_sec))
    for z_s, z_e in fatigue_zones:
        pre = [s for s in manifest.shots if s.end <= z_s + 1e-6]
        in_or_post = [
            s
            for s in manifest.shots
            if s.end > z_s and s.start >= (pre[-1].end if pre else 0.0) - 1e-6
        ]
        in_zone = [s for s in manifest.shots if min(s.end, z_e) > max(s.start, z_s)]
        if not in_zone:
            continue
        pre_setups = {s.visual_setup for s in pre if s.visual_setup}
        zone_setups = {s.visual_setup for s in in_zone if s.visual_setup}
        last_pre = pre[-1].visual_setup if pre else ""
        if not zone_setups or zone_setups <= pre_setups or zone_setups == {last_pre}:
            early_cur = last_pre or next(iter(zone_setups), "A")
            early_tier = "B" if early_cur == "A" else "A"
            late_tier = next(
                (t for t in ("C", "D", "E", "B", "A") if t not in pre_setups and t != last_pre),
                "D" if last_pre != "D" else "E",
            )
            for s in in_or_post:
                if s.start < z_e or s in in_zone:
                    is_early_shot = (
                        duration > 45.0
                        and _is_early_45s_shot(s)
                        and (promote_tail is None or id(s) != id(promote_tail))
                    )
                    s.visual_setup = early_tier if is_early_shot else late_tier
                if s in in_zone and (
                    "fatigue_zone_escalation: perspective flip and setup shift"
                    not in s.music_direction_cues
                ):
                    s.music_direction_cues.append(
                        "fatigue_zone_escalation: perspective flip and setup shift"
                    )

    # 4. Step 7 short-wide / jump-cut repair + per-section shot-scale progression enforcement
    _enforce_framing_readability_and_cuts(manifest.shots, config.planning.lipsync_widest_framing)
    _enforce_section_scale_progression(
        manifest.shots, bible, config.planning.lipsync_widest_framing
    )

    # 5. Step 4 anchor-line hero tagging
    if interp is not None and interp.anchor_lines:
        canon_by_cf = {a.strip().casefold(): a.strip() for a in interp.anchor_lines if a.strip()}
        tagged_shots: list[Shot] = []
        for shot in manifest.shots:
            creative = creative_by_id.get(shot.id)
            raw_anchor = creative.anchor_line.strip() if creative else ""
            if raw_anchor and raw_anchor.casefold() in canon_by_cf:
                shot.anchor_line = canon_by_cf[raw_anchor.casefold()]
            elif not shot.anchor_line:
                matched = _match_anchor_line(shot.lyrics, interp.anchor_lines)
                if matched:
                    shot.anchor_line = matched
            if shot.anchor_line:
                tagged_shots.append(shot)
        if not tagged_shots and manifest.shots:
            candidates = [s for s in manifest.shots if s.type.shows_singer] or manifest.shots
            hero = max(candidates, key=lambda s: (s.intensity, s.start))
            hero.anchor_line = interp.anchor_lines[0]
            tagged_shots.append(hero)
        for shot in tagged_shots:
            if (
                "hero_anchor_line: direct eyeline napkin silhouette"
                not in shot.music_direction_cues
            ):
                shot.music_direction_cues.append(
                    "hero_anchor_line: direct eyeline napkin silhouette"
                )
        if tagged_shots and not any(
            s.framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE) for s in tagged_shots
        ):
            has_lipsync = any(s.type is ShotType.LIPSYNC for s in manifest.shots)
            singer_tagged = [s for s in tagged_shots if s.type.shows_singer] or tagged_shots
            overridable_tagged = [
                s
                for s in singer_tagged
                if not _is_non_overridable_staging(s, Framing.MEDIUM_CLOSE)
                and not (has_lipsync and _is_guarded_frontal_locked_performance(s))
            ]
            if overridable_tagged:
                hero_tight = max(
                    overridable_tagged,
                    key=lambda s: (s.intensity, s.index),
                )
                update_shot_spec(hero_tight, framing=Framing.MEDIUM_CLOSE)

    # 6. Step 5 / Step 7 pre-beat anticipation frames (0..3)
    sa_frames = (
        max(1, min(3, analysis.stem_autopsy.pre_beat_anticipation_frames))
        if (analysis is not None and analysis.stem_autopsy is not None)
        else max(0, min(3, config.video.cut_anticipation_frames))
    )
    beat_set = set(round(b, 2) for b in (analysis.beats if analysis is not None else ()))
    for shot in manifest.shots:
        bundle = bundles[shot.id]
        if shot.start <= 0.0 or (bundle.hold_no_anticipation and not bundle.has_anticipation_cue):
            shot.pre_beat_anticipation_frames = 0
        elif (
            bundle.has_anticipation_cue
            or round(shot.start, 2) in beat_set
            or (analysis is not None and analysis.stem_autopsy is not None)
        ):
            shot.pre_beat_anticipation_frames = sa_frames
        else:
            shot.pre_beat_anticipation_frames = 0
