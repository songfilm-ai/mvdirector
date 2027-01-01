# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Project configuration, loaded from ``project.yaml`` and validated with pydantic.

Thresholds live here, not in code, so they can be calibrated per project.
Connection and workflow-default strings may reference allowed environment variables
(``MVD_*`` or ``COMFY_*``) as ``${NAME}`` or ``${NAME:-default}``.
"""

from __future__ import annotations

import copy
import logging
import math
import os
import re
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from mvdirector.comfy.profiles import (
    ProfileCapabilities,
    PromptDialectSpec,
    ResolutionSpec,
    ResourceSpec,
    TemporalSpec,
)
from mvdirector.comfy.profiles import (
    snap_size as _snap_size,
)
from mvdirector.compat import legacy as _legacy_compat
from mvdirector.compat.legacy import PromptProfile as PromptProfile  # deprecated re-export
from mvdirector.dotenv import (
    ALLOWED_ENV_PREFIXES as _ALLOWED_ENV_PREFIXES,
)
from mvdirector.dotenv import (
    ALLOWED_LLM_KEY_NAMES as _ALLOWED_LLM_KEY_NAMES,
)
from mvdirector.dotenv import (
    BLOCKED_ENV_PREFIXES as _BLOCKED_ENV_PREFIXES,
)
from mvdirector.dotenv import (
    ENV_NAME_RE as _ENV_NAME,
)
from mvdirector.dotenv import (
    merged_project_environ,
)
from mvdirector.errors import ConfigError
from mvdirector.models import (
    AssetKind,
    Framing,
    ProjectMode,
    RetryStrategy,
    ShotType,
    VideoStyle,
    _reject_bool_number,
    accept_do_not_show_alias,
    apply_legacy_prompt_profile,
    normalize_exclusions,
    sanitize_rule_list,
    validate_prompt_cue,
    validate_relative_asset_path,
    validate_safe_id,
)
from mvdirector.timebase import (
    nominal_fps,
    normalize_fps_rational,
    parse_fps_rational,
    resolve_frame_rate,
)

CONFIG_FILENAME = "project.yaml"
log = logging.getLogger(__name__)
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

try:
    from yaml._yaml import CParser as _CParser
    from yaml.composer import Composer as _Composer
    from yaml.constructor import SafeConstructor as _SafeConstructor
    from yaml.resolver import Resolver as _Resolver

    class _FastSafeLoader(_Composer, _CParser, _SafeConstructor, _Resolver):
        """libyaml C parser with Python's Composer so deep nesting raises RecursionError.

        PyYAML's stock ``CSafeLoader`` recurses inside libyaml's C ``compose_node`` without a
        depth guard, which segfaults on hostile deeply nested inputs. Combining ``CParser``
        (iterative libyaml tokenizer/parser) with Python's ``Composer`` keeps C-level parsing
        speed (~5x faster than pure-Python ``SafeLoader``) while turning excessive nesting into
        a catchable ``RecursionError``.
        """

        def __init__(self, stream: Any) -> None:
            _CParser.__init__(self, stream)
            _Composer.__init__(self)
            _SafeConstructor.__init__(self)
            _Resolver.__init__(self)

    def _load_yaml(text: str) -> Any:
        loader = _FastSafeLoader(text)
        try:
            return loader.get_single_data()
        finally:
            loader.dispose()

except ImportError:  # pragma: no cover - pure-Python PyYAML without libyaml
    _load_yaml = yaml.safe_load


def safe_load_yaml(text: str) -> Any:
    """Safely parse one YAML document, raising only ``yaml.YAMLError`` or ``RecursionError``.

    PyYAML's SafeConstructor leaks ``ValueError``/``LookupError``/``AttributeError`` on hostile
    explicit tags (``!!int nope``, ``!!bool maybe``, ``!!timestamp x``) and oversized integers,
    and libyaml raises ``UnicodeEncodeError`` on lone surrogates; normalize them so callers can
    report malformed input cleanly.
    """
    try:
        return _load_yaml(text)
    except yaml.YAMLError as exc:
        if "maximum nesting depth" in str(exc).lower():
            raise RecursionError("YAML exceeded maximum nesting depth") from exc
        raise
    except (ValueError, LookupError, AttributeError) as exc:
        raise yaml.YAMLError(f"could not parse YAML: {exc}") from exc


def _context_environ(info: ValidationInfo) -> Mapping[str, str] | None:
    if isinstance(info.context, dict):
        env = info.context.get("environ")
        if isinstance(env, Mapping):
            return env
    return None


def _extra_allowed_env_vars() -> set[str]:
    """Optional user-configured comma-separated allowlist from ``MVD_ALLOWED_ENV_VARS``."""
    raw = os.environ.get("MVD_ALLOWED_ENV_VARS", "")
    allowed: set[str] = set()
    for item in raw.split(","):
        name = item.strip()
        if not name or not _ENV_NAME.match(name):
            continue
        upper = name.upper()
        if not upper.startswith(_BLOCKED_ENV_PREFIXES):
            allowed.add(upper)
    return allowed


def is_allowed_env_var(name: str) -> bool:
    """Least-privilege allowlist for ``${NAME}`` expansion in connection/workflow fields.

    Only ``MVD_*``, ``COMFY_*``, and names explicitly listed in ``MVD_ALLOWED_ENV_VARS``
    may be expanded into strings such as ``comfy.base_url``, ``comfy.headers``,
    ``llm.base_url``, or workflow ``defaults``. LLM API keys and unrelated secrets
    (such as ``DATABASE_URL``) are never expanded by default.
    """
    if not _ENV_NAME.match(name):
        return False
    upper = name.upper()
    if upper.startswith(_BLOCKED_ENV_PREFIXES):
        return False
    return upper.startswith(_ALLOWED_ENV_PREFIXES) or upper in _extra_allowed_env_vars()


def is_allowed_api_key_env(name: str) -> bool:
    """Validate ``llm.api_key_env``, the variable whose value is sent to ``llm.base_url``.

    Because ``project.yaml`` also controls ``llm.base_url``, this is as sensitive as header
    expansion: only the standard provider key names, ``MVD_*`` names, and names explicitly
    listed in ``MVD_ALLOWED_ENV_VARS`` are accepted. Arbitrary ``*_KEY`` / ``*_TOKEN`` names
    are rejected so an unrelated credential cannot be sent to a server named in the YAML.
    """
    if not _ENV_NAME.match(name):
        return False
    upper = name.upper()
    if upper.startswith(_BLOCKED_ENV_PREFIXES):
        return False
    return (
        upper in _ALLOWED_LLM_KEY_NAMES
        or upper.startswith("MVD_")
        or upper in _extra_allowed_env_vars()
    )


class _Section(BaseModel):
    """Base for every `project.yaml` section.

    ``allow_inf_nan=False`` matters most for the unbounded thresholds: YAML spells NaN as
    ``.nan``, and a NaN ``qc.pass_score`` makes every ``score >= pass_score`` comparison false,
    so every take is rejected and the whole generation budget burns with nothing to show and no
    error anywhere. Bounded fields already rejected it by accident; now all of them do on purpose.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class InputsConfig(_Section):
    mix: str = "inputs/mix.wav"
    vocals: str | None = "inputs/vocals.wav"
    drums: str | None = None
    stems_dir: str = "inputs/stems"
    lyrics: str | None = "inputs/lyrics.txt"
    style: str = "inputs/style.md"
    word_timestamps: str | None = Field(
        default=None,
        description="Optional JSON list of {word, start, end}; skips transcription.",
    )
    tracklist: str | None = Field(
        default=None,
        description=(
            "Optional cue sheet or tracklist (.json, .yaml, .cue, or .txt) used when mode is 'mix'."
        ),
    )
    exclusions: list[str] = Field(
        default_factory=list,
        description=(
            "Global list of subjects, props, or motifs that must never appear in any shot "
            "(alias: do_not_show)."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_do_not_show_alias(cls, data: Any) -> Any:
        return accept_do_not_show_alias(data)

    @field_validator("exclusions", mode="before")
    @classmethod
    def _normalize_exclusions(cls, value: Any) -> list[str]:
        return normalize_exclusions(value)


_SAFE_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SAFE_LANG_CODE = re.compile(r"^[a-z]{2,3}$")


class PrepareConfig(_Section):
    stem_model: str = Field(
        default="htdemucs",
        description="Demucs model name used by `mvd prepare` to separate vocals (and drums).",
    )
    stem_device: Literal["auto", "cpu", "cuda", "mps"] = Field(
        default="auto",
        description="PyTorch device for stem separation ('auto' lets Demucs choose cuda/mps/cpu).",
    )
    whisper_model: str = Field(
        default="large-v3-turbo",
        description="faster-whisper model size used for lyric transcription and alignment.",
    )
    whisper_language: str | None = Field(
        default=None,
        description="Optional ISO-639-1 language code for transcription (e.g. 'en'); null = auto.",
    )
    whisper_multilingual: bool = Field(
        default=False,
        description=(
            "Detect language per segment in faster-whisper (enable for code-switching or "
            "multi-language songs)."
        ),
    )
    whisper_stall_timeout_seconds: float = Field(
        default=600.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Abort transcription when faster-whisper produces no segment for this many seconds "
            "(three times as long for the first segment); 0 disables the watchdog."
        ),
    )

    @field_validator("stem_model", "whisper_model")
    @classmethod
    def _check_model_name(cls, value: str) -> str:
        if not _SAFE_MODEL_NAME.match(value):
            raise ValueError(f"Invalid model name {value!r}: use letters, digits, '.', '_' or '-'.")
        return value

    @field_validator("whisper_language")
    @classmethod
    def _check_language(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if not _SAFE_LANG_CODE.match(cleaned):
            raise ValueError(
                f"Invalid language code {value!r}: expected a 2- or 3-letter ISO code."
            )
        return cleaned

    @model_validator(mode="after")
    def _check_english_only_whisper(self) -> PrepareConfig:
        if self.whisper_model.lower().endswith(".en") and (
            self.whisper_multilingual
            or (self.whisper_language is not None and self.whisper_language != "en")
        ):
            raise ValueError(
                f"Whisper model {self.whisper_model!r} is English-only; use a multilingual model "
                "(for example 'small' or 'large-v3-turbo')."
            )
        return self


Genre = Literal["auto", "pop", "ballad", "rock", "dance_pop", "edm", "hiphop"]


_SECTION_MARKER_WHITESPACE_CTRL_RE = re.compile(r"[\r\n\t\x85\u2028\u2029]")
_SECTION_MARKER_STRIP_RE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]"
)


class SectionMarkerOverride(_Section):
    """User-supplied section time range overriding automatic lyric/section alignment."""

    label: str = Field(min_length=1, max_length=120)
    start: float = Field(ge=0.0, le=86400.0, allow_inf_nan=False)
    end: float = Field(gt=0.0, le=86400.0, allow_inf_nan=False)

    @field_validator("label")
    @classmethod
    def _clean_label(cls, value: str) -> str:
        spaced = _SECTION_MARKER_WHITESPACE_CTRL_RE.sub(" ", value)
        stripped = _SECTION_MARKER_STRIP_RE.sub("", spaced)
        cleaned = " ".join(stripped.split())
        if not cleaned:
            raise ValueError("Section marker label must not be blank.")
        return cleaned

    @field_validator("start", "end", mode="before")
    @classmethod
    def _reject_bool_time(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Section marker timestamps must be numbers, not booleans.")
        return value

    @model_validator(mode="after")
    def _check_bounds(self) -> SectionMarkerOverride:
        if self.end <= self.start:
            raise ValueError(
                f"Section marker {self.label!r} must have end ({self.end}) > start ({self.start})."
            )
        return self


class MusicConfig(_Section):
    """What the artist knows about the song: genre, tempo and key.

    Every field is optional. Unset values are read from ``inputs.style`` (for example
    "melancholic trap, 148 BPM, A minor"), and failing that inferred from the lyrics and the audio.
    """

    genre: Genre = Field(
        default="auto",
        description=(
            "Cutting profile: 'auto' reads the style text, else infers from lyrics, tempo, key "
            "and the mix. Sets clip-length targets, readability floor, cut-signal weights and "
            "transition bias for cut_mode 'scored'."
        ),
    )
    bpm: float | None = Field(
        default=None,
        gt=20.0,
        le=300.0,
        allow_inf_nan=False,
        description="Known tempo, used as a tight prior for the beat tracker.",
    )
    key: str | None = Field(
        default=None,
        description=(
            "Known key such as 'F major', 'A minor', 'Am' or 'Bb' (overrides the detected key)."
        ),
    )
    section_markers: list[SectionMarkerOverride] = Field(
        default_factory=list,
        max_length=64,
        description=(
            "Optional ordered user-specified section boundaries ({label, start, end} in seconds) "
            "that override automatic lyric/section timing during analysis and planning."
        ),
    )

    @field_validator("bpm", mode="before")
    @classmethod
    def _reject_bool_bpm(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("music.bpm must be a number, not a boolean.")
        return value

    @field_validator("key")
    @classmethod
    def _clean_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.split())
        if not cleaned:
            return None
        from mvdirector.audio.genre import parse_key_setting  # lazy: genre imports models

        if parse_key_setting(cleaned) is None:
            # Fail loudly: an unreadable key would otherwise be ignored without a word, and it
            # also stops the key in style.md from being used.
            raise ValueError(
                f"music.key {cleaned!r} is not a key; write it like 'A minor', 'F# major', "
                "'Am', 'Bb' or 'G'."
            )
        return cleaned


class VideoConfig(_Section):
    width: int = Field(default=1280, ge=64)
    height: int = Field(default=720, ge=64)
    draft_width: int | None = Field(
        default=None, ge=64, description="Optional width used when running with --draft."
    )
    draft_height: int | None = Field(
        default=None, ge=64, description="Optional height used when running with --draft."
    )
    size_multiple: int = Field(
        default=1,
        ge=1,
        description=(
            "Grid your workflow renders on (for example 64 for a workflow that halves the size, "
            "snaps it to 32 and upscales 2x). Above 1, generation sizes move to the nearest "
            "width and height on that grid that keep the aspect ratio within 3%, so the "
            "clip comes back at the size the quality check expects. Sizes set in "
            "draft_width and draft_height are used as written."
        ),
    )
    fps: int = Field(default=24, ge=1)
    fps_rational: str | None = Field(
        default=None,
        description=(
            "Optional exact rational cinema/broadcast timebase (e.g. '24000/1001' or '23.976', "
            "'30000/1001' or '29.97', '60000/1001' or '59.94'). Null uses exact integer video.fps."
        ),
    )
    i2v_fps: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional lower generation FPS for non-lipsync I2V shots (e.g. 12 fps before 2x VFI)."
        ),
    )
    max_clip_seconds: float = Field(default=8.0, gt=0.0, allow_inf_nan=False)
    min_clip_seconds: float = Field(
        default=2.5,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Shortest shot for cut_mode 'bars' and 'phrases'. Ignored by cut_mode 'scored', "
            "where the genre profile's readability floor (0.5-2.5 s) sets the shortest shot."
        ),
    )
    broll_min_clip_seconds: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Optional shorter minimum clip duration for high-intensity non-vocal / B-roll "
            "passages while keeping sung lip-sync shots at >= min_clip_seconds."
        ),
    )
    handle_seconds: float = Field(
        default=0.25,
        ge=0.0,
        allow_inf_nan=False,
        description="Extra audio/video on each side of a shot, trimmed at assembly.",
    )
    i2v_preroll_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        allow_inf_nan=False,
        description=(
            "Optional extra leading seconds rendered on non-lipsync, non-handoff I2V shots and "
            "trimmed at assembly to bypass initial start-frame stiffness (0.0 disables)."
        ),
    )
    # Frame count rule: multiple * n + offset (e.g. 8n+1, 4n+1, or 1n+0 for exact frame counts).
    frame_multiple: int = Field(default=8, ge=1)
    frame_offset: int = Field(default=1, ge=0)
    beats_per_bar: int = Field(default=4, ge=1)
    cut_mode: Literal["bars", "phrases", "scored"] = Field(
        default="bars",
        description=(
            "'bars' cuts on musical bar lines (best for workflows tuned to 2-8s clips); 'phrases' "
            "cuts on vocal phrase and section boundaries (best for workflows that handle 5-15s "
            "clips); 'scored' "
            "scores every beat as a candidate cut (downbeats, snares, fills, energy spikes, "
            "breaths), locks section boundaries as hard anchors, and picks clip lengths per "
            "section by dynamic programming against an energy/slope pacing table."
        ),
    )
    pacing_scale: float = Field(
        default=1.0,
        ge=0.25,
        le=4.0,
        allow_inf_nan=False,
        description=(
            "cut_mode 'scored' only: multiplies every section's target clip length in beats "
            "(below 1 = faster hyper-cut edit, above 1 = longer dreamy holds). Clip lengths "
            "stay between the genre's readability floor and max_clip_seconds."
        ),
    )
    anti_monotony_weight: float = Field(
        default=1.0,
        ge=0.0,
        le=10.0,
        allow_inf_nan=False,
        description=(
            "cut_mode 'scored' only: penalty for a third consecutive clip of the same length "
            "in beats (0 allows 4-4-4-4 phrasing; higher forces more varied rhythm)."
        ),
    )
    transition_typing: Literal["auto", "global"] = Field(
        default="auto",
        description=(
            "cut_mode 'scored' only: 'auto' picks each cut's transition from the genre and the "
            "music at that moment (hard cut on drums, dissolve into calm low-percussion "
            "passages for ballad/EDM profiles, white flash onto an EDM drop); 'global' uses "
            "video.transition everywhere."
        ),
    )
    cut_anticipation_frames: int = Field(
        default=2,
        ge=0,
        le=3,
        description=(
            "cut_mode 'scored' only: move each cut this many frames ahead of its beat so it "
            "reads as on the groove (vision registers a cut later than the ear hears a hit)."
        ),
    )
    clip_bucket_seconds: list[float] = Field(
        default_factory=list,
        max_length=8,
        description=(
            "cut_mode 'scored' only: source clip lengths to lean toward (e.g. [3, 6] for a "
            "model that renders 3 s and 6 s takes), so generated clips need little trimming. "
            "A soft bias inside each section's pacing window; empty (default) disables it."
        ),
    )
    lj_cuts: bool = Field(
        default=True,
        description=(
            "cut_mode 'scored' only: in calm, vocal-led sections of genres that use them "
            "(ballads and the quiet passages of pop, rock and EDM), offset a cut that falls in "
            "a breath 0.2-0.5 s into the neighboring line (an L- or J-cut) so the picture "
            "change does not sit exactly on the pause."
        ),
    )
    dynamic_pacing: bool = Field(
        default=False,
        description="Cut faster during high-intensity bars and snap cuts to section boundaries.",
    )
    snap_sections: Literal["auto", "always", "never"] = Field(
        default="auto",
        description=(
            "'auto' snaps bar cuts to lyric section boundaries when the section tags name more "
            "than one singer; 'always' / 'never' override that detection."
        ),
    )
    lipsync_min_vocal_fraction: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Share of a shot that must be sung to make it a lip-sync shot.",
    )
    lipsync_audio_source: Literal["vocals", "mix"] = "vocals"
    motion_single_take: bool = Field(
        default=True,
        description="Append framing continuity and single-take (no cuts) cues to motion prompts.",
    )
    motion_no_subtitles: bool = Field(
        default=True,
        description=(
            "Append a 'No subtitles, no text.' guard to composed motion prompts "
            "(omitted in mode='mix', where negative text phrasing can prime distilled video "
            "models to render title cards)."
        ),
    )
    motion_no_music: bool = Field(
        default=True,
        description=(
            "Append a 'No music.' guard on generated clips so audio-video models do not invent "
            "competing background music."
        ),
    )
    motion_include_lyrics: bool = Field(
        default=False,
        description=(
            "Embed the shot's lyrics in composed motion prompts on lip-sync shots (useful for "
            "video workflows that read lyrics from the prompt rather than an input)."
        ),
    )
    # Audio-grid alignment, lip-sync offset repair, phrase slicing & finishing options.
    audio_vae_offset_seconds: float = Field(
        default=0.0,
        ge=-0.25,
        le=0.25,
        allow_inf_nan=False,
        description=(
            "Optional VAE front-crop audio shift compensation in seconds, matching the audio "
            "front-crop of your video workflow (clean-room concept inspired by "
            "ComfyUI-Sonder-Editor)."
        ),
    )
    audio_mirror_pad: bool = Field(
        default=False,
        description=(
            "Pad clip audio tails up to the quantized frame-grid duration using a periodic "
            "triangle-wave mirror gather rather than leaving silence cliffs on joint AV models "
            "(clean-room concept inspired by ComfyUI-Sonder-Editor)."
        ),
    )
    sync_delay_compensation: bool = Field(
        default=False,
        description=(
            "Apply measured per-take lip-sync lag (clamped within handles) to clip in-points at "
            "assembly (inspired by VisualFrisson/ComfyUI-OneShotMV). Opt-in: driven only by "
            "high-confidence embedded-audio cross-correlation (for audio-outputting workflows "
            "with outputs_audio: true) or a high-confidence neural sync scorer "
            "(qc.lipsync_backend: stable_syncnet); raw visual mouth-opening vs. vocal-RMS lag "
            "never drives automatic offset compensation."
        ),
    )
    phrase_dp_slicing: bool = Field(
        default=False,
        description=(
            "Use shortest-path dynamic programming over valid frame-grid lengths to minimize "
            "mid-phrase splits (inspired by JavaDerek/music-video-pipeline)."
        ),
    )
    prefer_vocal_onset: bool = Field(
        default=False,
        description=(
            "Locally shift cut boundaries (without cascading) to minimize leading vocal dead air "
            "on lip-sync shots (inspired by JavaDerek/music-video-pipeline)."
        ),
    )
    color_drift_correction: bool = Field(
        default=False,
        description=(
            "Apply ridge-regularized 3x4 RGB affine color-drift cancellation across chained "
            "shots during assembly (clean-room concept inspired by ComfyUI-Sonder-Editor)."
        ),
    )
    same_set_color_match: bool = Field(
        default=False,
        description=(
            "Normalize exposure and white balance across generated clips sharing the same "
            "setting toward that set's median-luminance clean clip before global grading "
            "(leaves live-action footage, CONTINUE boundary matches, and grade-salvaged takes "
            "untouched)."
        ),
    )
    transition: Literal["cut", "blend", "whip", "whip_right", "flash", "dip_black"] = Field(
        default="cut",
        description=(
            "Standard-mode transition between shots; non-'cut' values borrow spare tail handle "
            "frames so cuts stay beat-locked (inspired by thefullnacho/on-the-one)."
        ),
    )
    transition_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Overlap duration in seconds for beat-preserving xfade transitions.",
    )
    section_transition: Literal[
        "none", "auto", "blend", "dip_black", "whip", "whip_right", "flash"
    ] = Field(
        default="none",
        description=(
            "Optional transition applied at structural song-section boundaries while keeping "
            "intra-section cuts hard ('none' disables; 'auto' picks dip_black, flash, whip, or "
            "blend from section energy and genre)."
        ),
    )
    color_grade: Literal[
        "none",
        "kodak_2383",
        "teal_amber",
        "neon_noir",
        "warm_35mm",
        "bleach_bypass",
        "portra_dusk",
        "cinestill_night",
        "faded_pastel",
        "neutral_film",
    ] = Field(
        default="none",
        description=(
            "Optional RGB-space (gbrp) film color grade applied during assembly "
            "(inspired by hexeosis-prime/nightshift)."
        ),
    )
    film_grain: float = Field(
        default=0.0,
        ge=0.0,
        le=25.0,
        allow_inf_nan=False,
        description="Optional subtle film grain strength applied during assembly (0 disables).",
    )
    halation_strength: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Optional subtle warm highlight halation bloom applied post-concat in RGB space "
            "(0 disables)."
        ),
    )
    static_micro_push: float = Field(
        default=0.0,
        ge=0.0,
        le=0.10,
        allow_inf_nan=False,
        description=(
            "Optional smooth cosine-eased centered push-in zoom ratio (e.g. 0.04 for 100% -> "
            "104%) applied at assembly to eligible static-camera video clips (0 disables)."
        ),
    )
    strip_metadata: bool = Field(
        default=True,
        description=(
            "Strip container/workflow metadata from assembled MP4s "
            "(inspired by hexeosis-prime/nightshift)."
        ),
    )
    audio_true_peak_guard: bool = Field(
        default=True,
        description=(
            "Measure post-AAC true peak via ebur128 and apply bounded linear PCM gain trims "
            "(max 2 passes, zero AAC-to-AAC transcoding) so final audio stays <= -1.0 dBTP."
        ),
    )
    hit_aligned_ending: bool = Field(
        default=False,
        description=(
            "Cut decaying non-vocal outro tails cleanly on the song's final musical hit "
            "during assembly instead of holding lingering static outro frames (never clips "
            "active vocal tails or full-energy endings). Opt-in: this shortens the song's own "
            "audio, so the master no longer matches the uploaded track's full length."
        ),
    )
    encoder: Literal["libx264", "auto", "h264_nvenc", "h264_videotoolbox"] = Field(
        default="libx264",
        description=(
            "Video encoder for assembly ('libx264', 'auto', 'h264_nvenc', or 'h264_videotoolbox')."
        ),
    )
    assembly_workers: int = Field(
        default=1,
        ge=1,
        le=8,
        description=(
            "Parallel ffmpeg workers for independent clip conforms and transitions during assembly."
        ),
    )
    ffmpeg_threads: int | None = Field(
        default=None,
        ge=1,
        le=64,
        description=(
            "Optional thread cap passed to ffmpeg (-threads) during assembly "
            "(null lets ffmpeg choose automatically)."
        ),
    )
    assembly_intercut: bool = Field(
        default=False,
        description=(
            "Beat-lock intercut contiguous high-intensity non-lipsync video shots at assembly "
            "time (zero extra GPU renders), keeping lip-sync shots and calm holds intact."
        ),
    )
    assembly_intercut_min_intensity: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Minimum section intensity (0-1) required before assembly_intercut sub-cuts "
            "contiguous non-lipsync shots on beat boundaries."
        ),
    )
    assembly_intercut_anticipation_frames: int = Field(
        default=1,
        ge=0,
        le=3,
        description=(
            "Frames before the detected beat to place assembly_intercut cuts (1-2 frames early "
            "prevents on-the-beat cuts from feeling perceptually late)."
        ),
    )
    multi_take_coverage: bool = Field(
        default=False,
        description=(
            "Consolidate rapid-cut non-lipsync bursts (< multi_take_burst_threshold_seconds) "
            "in high-energy sections into 2-3 shared A/B/C coverage takes capped at "
            "multi_take_max_seconds and intercut them at assembly time, while keeping "
            "narrative beats (>= multi_take_solo_floor_seconds) and solo lip-sync shots 1:1."
        ),
    )
    multi_take_max_seconds: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Optional maximum duration in seconds for each consolidated multi-take coverage "
            "clip (defaults to max_clip_seconds when omitted)."
        ),
    )
    multi_take_burst_threshold_seconds: float = Field(
        default=1.8,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Maximum single-shot duration in seconds eligible for consolidation into a "
            "rapid-cut multi-take coverage burst."
        ),
    )
    multi_take_solo_floor_seconds: float = Field(
        default=2.2,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Minimum duration in seconds at or above which standalone narrative shots are "
            "always preserved 1:1 rather than consolidated into multi-take coverage bursts."
        ),
    )
    letterbox_aspect: Literal["none", "21:9", "2.39:1"] = Field(
        default="none",
        description=(
            "Optional widescreen theatrical matte applied during assembly "
            "('none', '21:9', or '2.39:1')."
        ),
    )
    continue_context_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=10.0,
        allow_inf_nan=False,
        description=(
            "Optional trailing context duration in seconds carried from the preceding clip into "
            "CONTINUE shots (0 disables)."
        ),
    )
    step_down_fps: int | None = Field(
        default=None,
        ge=1,
        le=60,
        description=(
            "Optional assembly-time temporal step-down frame rate applied before conforming clips "
            "to manifest fps (null disables)."
        ),
    )
    paper_grain_strength: float = Field(
        default=0.0,
        ge=0.0,
        le=25.0,
        allow_inf_nan=False,
        description=(
            "Optional post-concat paper-grain strength applied during assembly (0 disables)."
        ),
    )
    duplicate_clip_guard: bool = Field(
        default=True,
        description=(
            "At assembly, hash three interior frames of every generated video clip and warn "
            "about clips from different shots that look the same (advisory; never blocks "
            "assembly). "
            "Findings are logged and written to '<output>.duplicates.json'."
        ),
    )
    duplicate_clip_max_hamming: int = Field(
        default=12,
        ge=0,
        le=64,
        description=(
            "Maximum differing bits (of 128, horizontal + vertical gradients) between two "
            "clips' frame hashes, at every compared sample point, for the duplicate-clip guard "
            "to report them."
        ),
    )
    live_action_color_match: bool = Field(
        default=True,
        description=(
            "Non-destructively match AI cutaway clips' exposure, white balance, black floor, and "
            "sensor grain to adjacent live-action clips during assembly (live-action clips stay "
            "untouched)."
        ),
    )
    emit_timeline: bool = Field(
        default=False,
        strict=True,
        description=(
            "Write a versioned declarative '<output>.timeline.json' sidecar during assembly for "
            "downstream post-production hooks and external compositors."
        ),
    )
    emit_captions: bool = Field(
        default=False,
        strict=True,
        description=(
            "Write optional non-burned '<output>.srt' and '<output>.vtt' lyric caption sidecars "
            "during assembly when timed user lyrics are available."
        ),
    )
    emit_chapters: bool = Field(
        default=False,
        strict=True,
        description=(
            "Write an optional YouTube-compatible '<output>.chapters.txt' sidecar during "
            "single-song assembly (enforcing >= 10s chapter spacing)."
        ),
    )
    driving_video_retime: bool = Field(
        default=True,
        description=(
            "Automatically match driving motion video tempo and beat boundaries to the song BPM "
            "and shot beat grid."
        ),
    )
    driving_video_min_tempo_ratio: float = Field(
        default=0.5,
        ge=0.25,
        le=1.0,
        allow_inf_nan=False,
        description="Minimum speed multiplier allowed when retiming driving motion videos.",
    )
    driving_video_max_tempo_ratio: float = Field(
        default=2.0,
        ge=1.0,
        le=4.0,
        allow_inf_nan=False,
        description="Maximum speed multiplier allowed when retiming driving motion videos.",
    )
    driving_video_loop_mode: Literal["auto", "forward", "pingpong"] = Field(
        default="auto",
        description=(
            "Loop strategy when a driving motion video is shorter than the shot: 'auto', "
            "'forward', or 'pingpong'."
        ),
    )
    auto_generate_end_frames: bool = Field(
        default=False,
        description=(
            "Automatically synthesize a matching target end-pose still after the starting still "
            "passes on eligible non-lipsync first/last-frame, dance, and high-drift shots when an "
            "flf2v workflow is configured and no driving video or explicit end_frame_path is set."
        ),
    )
    auto_end_frame_high_drift: bool = Field(
        default=True,
        description=(
            "When auto_generate_end_frames is enabled, also synthesize target end-frames for "
            "non-lipsync high-drift shot classes (directional locomotion, rear-view holds, and "
            "wide environmental performance shots) to anchor end-state blocking and prevent "
            "mid-clip direction reversals or orientation flips."
        ),
    )
    end_frame_framing_parity_guard: bool = Field(
        default=True,
        description="Reject auto-generated FLF2V end-frames violating Frame-1 framing parity.",
    )
    flf2v_static_pin_on_drift: bool = Field(
        default=False,
        description="Opt-in: self-pin end_image=start_image on drift retries for static shots.",
    )
    flf2v_static_pin_max_share: float = Field(
        default=0.20, ge=0.0, le=1.0, allow_inf_nan=False,
        description="Maximum share of shots allowed to use FLF2V same-frame static camera pinning.",
    )  # fmt: skip
    lipsync_rescue_feathered_mouth_composite: bool = Field(
        default=False,
        strict=True,
        description=(
            "Opt-in feathered lower-face (mouth and chin) composite pass for lipsync_rescue "
            "takes: overlays only the rescued mouth/chin motion onto the best prior video take "
            "with Gaussian feathering and local RGB affine matching so original eyes, hair, and "
            "upper-face detail remain sharp."
        ),
    )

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
        if "fps" not in data:
            updated = dict(data)
            updated["fps"] = expected_nominal
            return updated
        raw_fps = data["fps"]
        if raw_fps is not None and not isinstance(raw_fps, bool):
            try:
                parsed_fps = int(raw_fps)
            except (TypeError, ValueError):
                return data
            if parsed_fps != expected_nominal:
                raise ValueError(
                    f"video.fps ({parsed_fps}) conflicts with video.fps_rational "
                    f"({raw_rat!r}, nominal {expected_nominal} fps)."
                )
        return data

    @field_validator("fps_rational", mode="before")
    @classmethod
    def _normalize_fps_rational(cls, value: Any) -> str | None:
        return normalize_fps_rational(value)

    @field_validator(
        "width",
        "height",
        "draft_width",
        "draft_height",
        "size_multiple",
        "fps",
        "i2v_fps",
        "max_clip_seconds",
        "min_clip_seconds",
        "broll_min_clip_seconds",
        "handle_seconds",
        "i2v_preroll_seconds",
        "frame_multiple",
        "frame_offset",
        "beats_per_bar",
        "lipsync_min_vocal_fraction",
        "audio_vae_offset_seconds",
        "transition_seconds",
        "film_grain",
        "halation_strength",
        "static_micro_push",
        "assembly_workers",
        "ffmpeg_threads",
        "assembly_intercut_min_intensity",
        "assembly_intercut_anticipation_frames",
        "multi_take_max_seconds",
        "multi_take_burst_threshold_seconds",
        "multi_take_solo_floor_seconds",
        "pacing_scale",
        "anti_monotony_weight",
        "cut_anticipation_frames",
        "continue_context_seconds",
        "step_down_fps",
        "paper_grain_strength",
        "duplicate_clip_max_hamming",
        "driving_video_min_tempo_ratio",
        "driving_video_max_tempo_ratio",
        "flf2v_static_pin_max_share",
        mode="before",
    )
    @classmethod
    def _reject_bool_for_number(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"video.{info.field_name} must be a number, not a boolean.")
        return value

    @field_validator("clip_bucket_seconds")
    @classmethod
    def _check_clip_buckets(cls, value: list[float]) -> list[float]:
        for bucket in value:
            if not math.isfinite(bucket) or bucket <= 0.0:
                raise ValueError("video.clip_bucket_seconds entries must be positive seconds.")
        return sorted(set(value))

    @model_validator(mode="after")
    def _check_draft_dimensions(self) -> VideoConfig:
        if (self.draft_width is None) != (self.draft_height is None):
            raise ValueError("Set both video.draft_width and video.draft_height together.")
        if self.fps_rational is not None:
            rate = resolve_frame_rate(self.fps, self.fps_rational)
            expected_nominal = nominal_fps(rate)
            if self.fps != expected_nominal:
                if "fps" not in self.model_fields_set:
                    self.fps = expected_nominal
                else:
                    raise ValueError(
                        f"video.fps ({self.fps}) conflicts with video.fps_rational "
                        f"({self.fps_rational!r}, nominal {expected_nominal} fps)."
                    )
        if self.i2v_fps is not None and self.i2v_fps >= self.fps:
            raise ValueError(
                f"video.i2v_fps ({self.i2v_fps}) must be less than video.fps ({self.fps})."
            )
        if self.min_clip_seconds > self.max_clip_seconds:
            if "min_clip_seconds" not in self.model_fields_set:
                self.min_clip_seconds = self.max_clip_seconds
            else:
                raise ValueError(
                    f"video.min_clip_seconds ({self.min_clip_seconds}) must not exceed "
                    f"video.max_clip_seconds ({self.max_clip_seconds})."
                )
        if (
            self.broll_min_clip_seconds is not None
            and self.broll_min_clip_seconds > self.min_clip_seconds
        ):
            raise ValueError(
                f"video.broll_min_clip_seconds ({self.broll_min_clip_seconds}) must not exceed "
                f"video.min_clip_seconds ({self.min_clip_seconds})."
            )
        if self.multi_take_burst_threshold_seconds > self.multi_take_solo_floor_seconds:
            raise ValueError(
                f"video.multi_take_burst_threshold_seconds "
                f"({self.multi_take_burst_threshold_seconds}) must not exceed "
                f"video.multi_take_solo_floor_seconds ({self.multi_take_solo_floor_seconds})."
            )
        if self.driving_video_min_tempo_ratio > self.driving_video_max_tempo_ratio:
            raise ValueError(
                f"video.driving_video_min_tempo_ratio ({self.driving_video_min_tempo_ratio}) "
                f"must not exceed video.driving_video_max_tempo_ratio "
                f"({self.driving_video_max_tempo_ratio})."
            )
        for label, val in (
            ("video.width", self.width),
            ("video.height", self.height),
            ("video.draft_width", self.draft_width),
            ("video.draft_height", self.draft_height),
        ):
            if val is not None and val % 2 != 0:
                raise ValueError(f"{label} must be an even integer, got {val}.")
        return self

    def generation_size(self, draft: bool = False) -> tuple[int, int]:
        """Target (width, height) for still/video generation."""
        if not draft:
            return _snap_size(self.width, self.height, self.size_multiple)
        if self.draft_width is not None and self.draft_height is not None:
            return (self.draft_width, self.draft_height)
        dw = max(64, (self.width // 2) - ((self.width // 2) % 2))
        dh = max(64, (self.height // 2) - ((self.height // 2) % 2))
        return _snap_size(dw, dh, self.size_multiple)


MAX_COMFY_CONCURRENCY = 64


def validate_max_concurrency(value: object) -> int:
    """Validate an integer concurrency cap in ``[1, MAX_COMFY_CONCURRENCY]``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 1
        or value > MAX_COMFY_CONCURRENCY
    ):
        raise ConfigError(
            f"comfy.max_concurrency must be an integer between 1 and {MAX_COMFY_CONCURRENCY}, "
            f"got {value!r}."
        )
    return value


class ComfyConfig(_Section):
    base_url: str = Field(default="${COMFY_URL:-http://127.0.0.1:8188}", validate_default=True)
    headers: dict[str, str] = Field(default_factory=dict)
    api_key_comfy_org: str | None = Field(
        default=None,
        description=(
            "Optional Comfy.org API key forwarded in POST /prompt extra_data for paid ComfyUI "
            "cloud API nodes (may reference ${COMFY_ORG_API_KEY})."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _legacy_prompt_profile(cls, data: Any) -> Any:
        return apply_legacy_prompt_profile(
            data, "comfy", still_key="still_prompt_cue", motion_key="motion_prompt_cue"
        )

    @property
    def prompt_profile(self) -> str:
        """Deprecated read-only view of the removed field (removed in 2.0)."""
        return _legacy_compat.prompt_profile_for_cues(self.still_prompt_cue, self.motion_prompt_cue)

    @field_validator("still_prompt_cue", "motion_prompt_cue")
    @classmethod
    def _check_prompt_cue(cls, value: str | None) -> str | None:
        return validate_prompt_cue(value)

    @field_validator("base_url", "headers", "api_key_comfy_org", "output_dir", mode="before")
    @classmethod
    def _expand_connection_env(cls, value: Any, info: ValidationInfo) -> Any:
        """Expand ``${NAME}`` here (defaults included) rather than on the raw YAML."""
        return expand_env(value, environ=_context_environ(info))

    @field_validator("api_key_comfy_org")
    @classmethod
    def _check_api_key_comfy_org(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
            raise ValueError("comfy.api_key_comfy_org must not contain control characters.")
        return cleaned

    @field_validator("output_dir")
    @classmethod
    def _check_output_dir(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
            raise ValueError("comfy.output_dir must not contain control characters.")
        return cleaned

    @field_validator("headers")
    @classmethod
    def _check_headers(cls, value: dict[str, str]) -> dict[str, str]:
        for key, header_val in value.items():
            if not key.strip() or any(ord(ch) < 32 or ord(ch) == 127 for ch in key):
                raise ValueError(f"Invalid ComfyUI header name: {key!r}")
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in header_val):
                raise ValueError(f"ComfyUI header '{key}' must not contain control characters.")
        return value

    request_timeout: float = Field(default=60.0, gt=0.0, allow_inf_nan=False)
    job_timeout: float = Field(default=1800.0, gt=0.0, allow_inf_nan=False)
    poll_interval: float = Field(default=3.0, ge=0.0, allow_inf_nan=False)
    max_concurrency: int = Field(
        default=2,
        ge=1,
        le=MAX_COMFY_CONCURRENCY,
        description=(
            "Maximum shots generated concurrently (1 = strictly sequential; 2 = default, "
            "pipelines GPU rendering with background QC even on a single ComfyUI server; "
            "set higher for RunPod Serverless or multi-pod pools)."
        ),
    )
    workflows_dir: str = "workflows"
    reference_notation: Literal["prose", "tags"] = Field(
        default="prose",
        description=(
            "How composed prompts refer to multi-image/video workflow inputs: 'prose' "
            "('first/second reference image') or 'tags' ('@image1', '@image2', '@video1')."
        ),
    )
    still_prompt_cue: str | None = Field(
        default=None,
        description=(
            "Optional sentence appended to every composed still prompt (for example the "
            "phrasing your image workflow responds to best). A workflow profile's "
            "prompt_dialect.still_cue overrides it."
        ),
    )
    motion_prompt_cue: str | None = Field(
        default=None,
        description=(
            "Optional sentence appended to every composed motion prompt. A workflow profile's "
            "prompt_dialect.motion_cue overrides it."
        ),
    )
    cache_enabled: bool = Field(
        default=False,
        description=(
            "Opt-in content-addressed cache of ComfyUI outputs under <project>/.comfy_cache "
            "(keyed by canonical graph + input file SHA-256; note that changing model weights "
            "without renaming them is not detected — run `mvd clean` to purge). Inspired by "
            "tysonfarrington-cmyk/xenoform."
        ),
    )
    dedup_uploads: bool = Field(
        default=False,
        description=(
            "Upload reference files under content-addressed SHA-256 names and skip re-uploading "
            "when ComfyUI confirms via HEAD /view (inspired by afj176/open-cinema-studio)."
        ),
    )
    cleanup_after_download: bool = Field(
        default=True,
        description=(
            "Best-effort cleanup after downloading a generated asset locally: deletes the prompt's "
            "ComfyUI history entry via POST /history and, when comfy.output_dir is configured, "
            "unlinks the downloaded file from ComfyUI's output directory."
        ),
    )
    output_dir: str | None = Field(
        default=None,
        description=(
            "Optional local or mounted path to ComfyUI's output directory (may reference "
            "${COMFY_OUTPUT_DIR}). When set alongside cleanup_after_download, downloaded output "
            "files are removed from it after saving locally."
        ),
    )
    sort_batch_for_cache: bool = Field(
        default=True,
        description=(
            "Sort shot generation order by workflow/setting/prompt prefix to keep ComfyUI text "
            "encoder and reference caches warm (inspired by xenoform and musicvision)."
        ),
    )
    nag_enabled: bool = Field(
        default=False,
        description=(
            "Enable ComfySwitchNode-gated NAG nodes on distilled "
            "cfg=1 video workflows whenever negative_prompt is non-empty."
        ),
    )
    min_free_vram_gb: float | None = Field(
        default=None,
        ge=0.5,
        le=256.0,
        allow_inf_nan=False,
        description=(
            "Optional minimum free GPU VRAM (GiB) probed via /system_stats before queueing a "
            "render job (inspired by JavaDerek/music-video-pipeline)."
        ),
    )
    max_prompt_chars: int | None = Field(
        default=None,
        ge=120,
        le=8000,
        description=(
            "Optional prompt character budget preserving head + continuity tail sentences "
            "(inspired by GeekatplayStudio/ComfyUI-Music-to-Video)."
        ),
    )
    # Logical workflow name -> bindings file inside workflows_dir.
    workflows: dict[str, str] = Field(
        default_factory=lambda: {
            **_legacy_compat.LEGACY_DEFAULT_WORKFLOWS,
        }
    )


LLMProvider = Literal["anthropic", "openai", "gemini", "ollama", "openai_compatible"]
# The default model is a local one, so no API key or network service is needed out of the box.
DEFAULT_LLM_PROVIDER: LLMProvider = "ollama"
DEFAULT_LLM_MODEL = "gemma3:12b"


class LLMConfig(_Section):
    """One model for every text task: planning, vision checks and prompt rewrites."""

    enabled: bool = True
    provider: LLMProvider = Field(
        default=DEFAULT_LLM_PROVIDER,
        description="ollama (native API, local, the default), anthropic, openai, gemini, or "
        "openai_compatible (LM Studio, llama.cpp, vLLM, OpenRouter and similar).",
    )
    model: str = DEFAULT_LLM_MODEL
    base_url: str | None = Field(
        default=None,
        description="Server address. Required for openai_compatible; optional for other providers.",
    )
    api_key_env: str | None = Field(
        default=None, description="Name of the environment variable that holds the API key."
    )
    max_tokens: int | None = Field(default=None, ge=256)
    shots_per_request: int = Field(default=20, ge=1)
    timeout_seconds: float = Field(default=600.0, gt=0, allow_inf_nan=False)
    json_mode: Literal["auto", "off", "object", "schema"] = Field(
        default="auto",
        description="How to ask the server for JSON: 'object' (valid JSON), 'schema' (JSON "
        "Schema, where supported), 'off' (prompt only). 'auto' picks a safe default per provider.",
    )
    context_tokens: int | None = Field(
        default=None,
        ge=1024,
        description="Context window to request. Used by ollama (default 16384) and for warnings.",
    )
    stream: bool = Field(
        default=False,
        description=(
            "Stream chat completions over SSE for openai/openai_compatible servers. Prevents "
            "reverse-proxy idle timeouts (e.g. Cloudflare 100s HTTP 524 on RunPod vLLM) on long "
            "planning replies."
        ),
    )
    max_retries: int | None = Field(
        default=None,
        ge=0,
        le=10,
        description=(
            "Maximum transport retry attempts after transient errors (0 disables transport "
            "retries; null uses the backend default)."
        ),
    )

    @field_validator("max_retries", mode="before")
    @classmethod
    def _reject_bool_for_max_retries(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("llm.max_retries must be an integer, not a boolean.")
        return value

    @field_validator("json_mode", mode="before")
    @classmethod
    def _coerce_yaml_off(cls, value: Any) -> Any:
        # PyYAML 1.1 parses unquoted `json_mode: off` as Python False.
        return "off" if value is False else value

    @field_validator("base_url", mode="before")
    @classmethod
    def _expand_base_url_env(cls, value: Any, info: ValidationInfo) -> Any:
        return expand_env(value, environ=_context_environ(info))

    @model_validator(mode="after")
    def _check_provider(self, info: ValidationInfo) -> LLMConfig:
        if not self.model.strip():
            raise ValueError("llm.model must not be empty")
        if self.provider != DEFAULT_LLM_PROVIDER and "model" not in self.model_fields_set:
            # The default names an Ollama model, which no other provider has.
            raise ValueError(
                f"llm.model must be set when llm.provider is '{self.provider}'. Use the model "
                "name your provider or server lists."
            )
        if self.provider == "openai_compatible" and not self.base_url:
            ctx_env = _context_environ(info)
            env = os.environ if ctx_env is None else ctx_env
            env_url = env.get("MVD_LLM_URL", "").strip()
            if env_url:
                self.base_url = env_url
            else:
                raise ValueError(
                    "llm.base_url is required when llm.provider is 'openai_compatible', for "
                    "example http://localhost:1234/v1 (or set MVD_LLM_URL)"
                )
        if self.api_key_env is not None and not is_allowed_api_key_env(self.api_key_env):
            raise ValueError(
                f"llm.api_key_env {self.api_key_env!r} is not allowed. Use a provider key name "
                "(ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, GOOGLE_API_KEY), an MVD_* "
                "name (for example MVD_LLM_KEY), or a name listed in MVD_ALLOWED_ENV_VARS."
            )
        return self


class LLMRepairBudget(_Section):
    """Shared budget for consolidated Pass B LLM prompt repair during planning."""

    max_rounds: int = Field(
        default=1,
        ge=0,
        le=3,
        description=(
            "Maximum consolidated LLM prompt-repair rounds per plan() across glitch, audit, "
            "and lint error findings combined (0 disables LLM prompt repair)."
        ),
    )
    max_shots: int = Field(
        default=12,
        ge=0,
        le=100,
        description="Maximum error-severity shots sent to consolidated LLM prompt repair per song.",
    )

    @field_validator("max_rounds", "max_shots", mode="before")
    @classmethod
    def _reject_bool_for_budget_number(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            raise ValueError(
                f"planning.llm_repair_budget.{info.field_name} must be an integer, not a boolean."
            )
        return value


class PlanningConfig(_Section):
    video_style: VideoStyle = Field(
        default=VideoStyle.LIPSYNC,
        description=(
            "Direction style for standard-mode music videos: 'lipsync' (default: on-camera "
            "singing intercut with performance and b-roll), 'narrative' (no lip-sync: recurring "
            "character(s) in performance shots intercut with b-roll), or 'visual' (no lip-sync "
            "and no recurring characters: 100% b-roll visual/atmospheric film)."
        ),
    )
    vocals: Literal["auto", "solo", "multi"] = Field(
        default="auto",
        description=(
            "How many vocalists sing on camera: 'auto' locks single-vocalist tracks (including "
            "tracks with layered backing harmonies) to the primary vocalist while routing detected "
            "duets/ensembles across singers; 'solo' always locks singing shots to the primary "
            "vocalist; 'multi' always enables multi-singer routing from lyrics and vocal turns."
        ),
    )
    wardrobe_monotonic: bool = Field(
        default=True,
        description="A costume change is one-way: once a later wardrobe state appears, "
        "earlier states never return (e.g. a cape taken off stays off).",
    )
    allow_multicut_shots: bool = Field(
        default=False,
        description="Allow the planner to flag high-energy shots as multi-angle montage cuts.",
    )
    audit_composed_prompts: Literal["off", "log", "rewrite"] = Field(
        default="off",
        description=(
            "LLM backstop after deterministic prompt checks: compose every shot's final still "
            "and motion prompt, have the planner LLM extract each framing/face/camera/cut/mouth "
            "claim verbatim, and flag axes that carry two values. 'log' reports conflicts; "
            "'rewrite' routes prose-caused conflicts into the consolidated Pass B repair batch "
            "under planning.llm_repair_budget."
        ),
    )
    auto_repair_prompts: bool = Field(
        default=True,
        description=(
            "Run deterministic Pass A and consolidated Pass B prompt repair at the end of plan()."
        ),
    )
    llm_repair_budget: LLMRepairBudget = Field(
        default_factory=LLMRepairBudget,
        description=(
            "Shared budget for consolidated Pass B LLM prompt repair across glitch, audit, "
            "and error-severity lint findings."
        ),
    )
    lipsync_widest_framing: Framing = Field(
        default=Framing.MEDIUM_CLOSE,
        description=(
            "The widest framing a singing shot may have; wider ones are tightened to it. "
            "On a medium shot the mouth is too small for the lip-sync workflow to drive "
            "or the face tracker to find, and clips came back static."
        ),
    )
    palate_cleanser: bool = Field(
        default=False,
        strict=True,
        description=(
            "Insert a short uninhabited b-roll cutaway of the set at a hard cut that follows a "
            "wardrobe change, or a sharp close-up angle switch (90+ degrees of face yaw, a face "
            "out of silhouette, low against high angle) on the same character, so small "
            "identity and lighting shifts hide behind the cut. It is carved from the previous "
            "non-lip-sync performance shot's tail, else the next shot's head. Not used in "
            "visual videos."
        ),
    )
    palate_cleanser_seconds: float = Field(
        default=2.0,
        ge=1.0,
        le=4.0,
        allow_inf_nan=False,
        description="Length of each palate-cleanser cutaway, snapped back to the nearest beat.",
    )
    palate_cleanser_max_share: float = Field(
        default=0.12,
        ge=0.0,
        le=0.3,
        allow_inf_nan=False,
        description="Most of the song's runtime that palate-cleanser cutaways may take.",
    )
    hero_vocal_max_extreme_angle_seconds: float = Field(
        default=2.5,
        ge=0.5,
        allow_inf_nan=False,
        description=(
            "Close-up and medium close-up lip-sync shots longer than this are anchored to an "
            "eye-level frontal or three-quarter view when the plan gave them a profile, rear or "
            "obscured face, or an overhead, worm's-eye, dutch or over-the-shoulder angle. "
            "Applies with palate_cleanser."
        ),
    )
    max_lipsync_share: float | None = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "The most screen time, as a share of the song, that may be the singer singing to "
            "camera. Sung shots over the budget become cutaways (no singer, the vocal plays over "
            "them), starting with the quietest non-chorus/non-hook shots; chorus, hook and "
            "final-line shots stay, and in a duet each singer keeps at least half of their sung "
            "shots on camera. Rough guide: 0.7 for a performance video, 0.35 for a hybrid/"
            "narrative mix (default), 0.2 for a story-first narrative video. None leaves every "
            "sung shot on camera."
        ),
    )
    cap_sustained_lipsync: bool = Field(
        default=True,
        strict=True,
        description=(
            "Cap tight frontal lip-sync duration during long sustained belted notes "
            "(analysis.vocal_sustains) by splitting the tail onto a beat as a cutaway "
            "(or demoting fully sustained holds to mouth-locked performance) while keeping "
            "opening consonant attacks on camera. Enabled by default; set false to hold "
            "frontal lip-sync across entire sustained notes."
        ),
    )
    suppress_polyphonic_lipsync: bool = Field(
        default=True,
        strict=True,
        description=(
            "Demote solo LIPSYNC shots overlapping polyphonic or multi-voice vocal windows to "
            "mouth-locked PERFORMANCE shots during planning (and enforce the post-direction "
            "polyphonic backstop). Enabled by default; set false to retain solo lip-sync shots "
            "across harmony or stacked-vocal passages."
        ),
    )
    sustained_lipsync_max_seconds: float = Field(
        default=2.5,
        ge=1.0,
        le=6.0,
        allow_inf_nan=False,
        description=(
            "Maximum frontal lip-sync hold (seconds) before cutting away on the tail of a "
            "detected sustained vocal note when planning.cap_sustained_lipsync is enabled."
        ),
    )
    max_broll_share: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Maximum share of total song duration allowed for character-free b-roll cutaways in "
            "'lipsync' and 'narrative' styles. Set to 0.0 to keep performers on screen in every "
            "shot (converting non-singing beats to performance shots instead of empty-room "
            "cutaways). None uses the default balanced cutaway budget."
        ),
    )
    section_continuity_lock: bool = Field(
        default=False,
        description=(
            "Opt-in section continuity lock (default false in OSS so existing projects are "
            "unchanged on re-plan). When enabled, after shots are directed, consecutive shots of "
            "a section hold one set, one key-light color temperature and one screen direction: a "
            "shot placed on a set the bible declares for other sections moves to this section's "
            "declared set (and routes through targeted rewrite so prose matches the anchor set), "
            "a planner-generated lighting override that flips warm/cool against the section's "
            "lighting is dropped (user-owned overrides are preserved), and camera_side stays on "
            "one side of the action on exterior sets. Flashback shots, sets declared for any "
            "section and over-the-shoulder coverage are left alone."
        ),
    )
    audio_listen: Literal["auto", "always", "never"] = Field(
        default="auto",
        description=(
            "When the main planner LLM cannot attach audio (e.g. Claude or OpenAI), run one "
            "native MP3 listening pass with an audio-capable LLM (planning.audio_llm, or qc.llm "
            "when audio-capable) so the planner hears meter/waltz pulse, timbre, vocal delivery, "
            "and sonic atmosphere directly. 'never' disables the pass."
        ),
    )
    audio_llm: LLMConfig | None = Field(
        default=None,
        description=(
            "Optional audio-capable LLM (e.g. provider: gemini) used for the single-call native "
            "MP3 listening pass before planning when the main planner does not accept audio. "
            "Defaults to qc.llm when qc.llm is audio-capable."
        ),
    )
    max_props: int = Field(
        default=3,
        ge=0,
        le=30,
        description=(
            "Maximum recurring hero props the visual-bible planner may define (0-30). "
            "Raise when your image/video R2V workflow binds additional prop_image_N slots."
        ),
    )
    opening_seconds: float = Field(
        default=8.0,
        ge=0.0,
        le=3600.0,
        allow_inf_nan=False,
        description=(
            "Seconds from the start of the song treated as the opening hook window (0 disables)."
        ),
    )
    pin_character_details: bool = Field(
        default=True,
        description=(
            "Append each character's pinned invariants to generated still and motion prompts."
        ),
    )
    learned_rules: list[str] = Field(
        default_factory=list,
        description=(
            "Optional ephemeral production lessons merged with visual_bible.learned_rules across "
            "planning, prompt composition, and Vision QC without mutating manifest.json."
        ),
    )
    stable_batch_cache_prefix: bool = Field(
        default=False,
        description=(
            "Place per-batch continuity context outside the cacheable static prefix and enable "
            "system-prompt caching during batched shot direction."
        ),
    )
    shots_llm: LLMConfig | None = Field(
        default=None,
        description=(
            "Optional secondary language model used for batched shot direction after the "
            "visual bible and section beats are created."
        ),
    )

    @field_validator("learned_rules", mode="before")
    @classmethod
    def _sanitize_learned_rules(cls, value: Any) -> list[str]:
        return sanitize_rule_list(value, field_name="planning.learned_rules")

    @field_validator("audit_composed_prompts", mode="before")
    @classmethod
    def _yaml_bool_audit_mode(cls, value: Any) -> Any:
        # YAML 1.1 reads a bare `off` / `on` (and yes/no/true/false) as a boolean. "On" means the
        # non-destructive audit; prompt rewrites must be requested explicitly with `rewrite`.
        if isinstance(value, bool):
            return "log" if value else "off"
        return value

    @field_validator(
        "max_props",
        "opening_seconds",
        "max_lipsync_share",
        "sustained_lipsync_max_seconds",
        "max_broll_share",
        "palate_cleanser_seconds",
        "palate_cleanser_max_share",
        "hero_vocal_max_extreme_angle_seconds",
        mode="before",
    )
    @classmethod
    def _reject_bool_for_planning_number(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"planning.{info.field_name} must be a number, not a boolean.")
        return value


class ReferenceConfig(_Section):
    layout: Literal["row", "grid", "columns", "headless_3panel"] = Field(
        default="row",
        description=(
            "Reference sheet layout: 'row' (1x4), 'grid' (2x2), 'columns' (left stacked "
            "headshots + full-height neck-down front/back body panels), or 'headless_3panel' "
            "(three equal neck-down full-body front/side/back columns)."
        ),
    )
    background: Literal["white", "grey"] = Field(
        default="white",
        description=(
            "Studio background for reference sheets: 'white' seamless or 'grey' flat-lit "
            "18% mid-gray seamless (avoids clipping on bright or glowing outfits)."
        ),
    )
    reuse_base_turnaround_for_states: bool = Field(
        default=False,
        description=(
            "Reuse the locked base character turnaround sheet/video as the structural anchor "
            "when generating subsequent wardrobe states."
        ),
    )
    width: int | None = Field(
        default=None, ge=64, description="Sheet width. Default depends on layout."
    )
    height: int | None = Field(
        default=None, ge=64, description="Sheet height. Default depends on layout."
    )
    candidates: int = Field(default=4, ge=1)
    video_candidates: int = Field(
        default=2,
        ge=1,
        description="Candidate turnaround reference videos generated per run.",
    )
    closeup_face_panel: bool = Field(
        default=False,
        description=(
            "Use the cropped face-detail panel as reference_image on close_up shots when the "
            "still workflow binds only a single reference_image (improves close-up framing and "
            "facial fidelity at the expense of full-outfit visibility)."
        ),
    )
    panel_inset: float = Field(
        default=0.012,
        ge=0.0,
        lt=0.2,
        description="Share of each panel trimmed on every side, to drop dividers and labels.",
    )

    def size(self) -> tuple[int, int]:
        defaults = {
            "row": (2048, 896),
            "grid": (1536, 1536),
            "columns": (1536, 1024),
            "headless_3panel": (1536, 1024),
        }
        default = defaults[self.layout]
        return (self.width or default[0], self.height or default[1])


class PlatesConfig(_Section):
    candidates: int = Field(default=3, ge=1)


class PropsConfig(_Section):
    candidates: int = Field(default=3, ge=1)


class ImageQCConfig(_Section):
    aspect_tolerance: float = 0.03
    min_resolution_scale: float = 0.5
    sharpness_bad: float = 40.0
    sharpness_good: float = 150.0
    identity_hard_min: float = 0.30
    identity_good: float = 0.55
    # Vision identity (used when the face backend has no embeddings, e.g. MediaPipe): the
    # model's 0-1 "same person" verdict on a face crop. Smaller faces are skipped because a
    # different person in the same costume reads as a match at that size.
    vision_identity_min_face_px: int = Field(default=100, ge=16)
    vision_identity_hard_min: float = Field(default=0.50, ge=0.0, le=1.0, allow_inf_nan=False)
    vision_identity_good: float = Field(default=0.80, ge=0.0, le=1.0, allow_inf_nan=False)

    @field_validator(
        "vision_identity_min_face_px",
        "vision_identity_hard_min",
        "vision_identity_good",
        mode="before",
    )
    @classmethod
    def _reject_bool_for_vision_identity_number(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"qc.image.{info.field_name} must be a number, not a boolean.")
        return value

    @model_validator(mode="after")
    def _check_vision_identity_thresholds(self) -> ImageQCConfig:
        if self.vision_identity_good < self.vision_identity_hard_min:
            raise ValueError(
                "qc.image.vision_identity_good must be >= qc.image.vision_identity_hard_min"
            )
        return self

    # Minimum and maximum face height as a share of frame height, per framing.
    min_face_fraction: dict[Framing, float] = Field(
        default_factory=lambda: {
            Framing.CLOSE_UP: 0.30,
            Framing.MEDIUM_CLOSE: 0.18,
            Framing.MEDIUM: 0.09,
            Framing.WIDE: 0.03,
        }
    )
    max_face_fraction: dict[Framing, float] = Field(
        default_factory=lambda: {
            Framing.CLOSE_UP: 0.90,
            Framing.MEDIUM_CLOSE: 0.45,
            Framing.MEDIUM: 0.25,
            Framing.WIDE: 0.10,
        }
    )
    broll_max_face_fraction: float = Field(
        default=0.04,
        ge=0.0,
        le=1.0,
        description="Largest face box allowed on a b-roll cutaway before failing 'no_people'.",
    )
    vision_hard_min: float = Field(default=0.50, ge=0.0, le=1.0)
    vision_spec_hard_min: float = Field(default=0.70, ge=0.0, le=1.0)
    vision_character_hard_min: float = Field(default=0.40, ge=0.0, le=1.0)
    hand_crop_check: bool = Field(
        default=False,
        strict=True,
        description=(
            "Run a native-resolution 100% hand-crop VLM anatomy trace (handedness, palm/back, "
            "thumb side, finger count, knuckles/nails) on still frames before spending video GPU."
        ),
    )
    hand_crop_hard: bool = Field(
        default=False,
        strict=True,
        description=(
            "Make the hand_anatomy_crop check (100% native-resolution hand-crop VLM anatomy "
            "trace) a hard still QC failure. Off by default: the check is advisory (weight 0) "
            "and only reported until calibrated."
        ),
    )
    hand_crop_hard_min: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Minimum per-hand anatomy score required to pass hand_anatomy_crop.",
    )
    hand_crop_min_box_px: int = Field(
        default=32,
        ge=16,
        le=512,
        description="Minimum native-pixel hand bounding-box side inspected by hand_anatomy_crop.",
    )
    hand_crop_max_crops: int = Field(
        default=4,
        ge=1,
        le=8,
        description="Maximum native-resolution hand crops batched per still check.",
    )
    lipsync_still_readiness_hard: bool = Field(
        default=False,
        strict=True,
        description=(
            "Treat a failed deterministic Frame-1 lip-sync still readiness check (pre-onset "
            "mouth openness or steep head yaw) as a hard still QC gate. Off by default: the "
            "check is advisory (weight 0) and only reported until calibrated."
        ),
    )
    lipsync_still_pre_onset_silence_min_seconds: float = Field(
        default=0.15,
        ge=0.0,
        le=5.0,
        allow_inf_nan=False,
        description=(
            "Minimum leading pre-vocal silence (seconds) at Frame 1 before requiring a resting "
            "closed mouth on LIPSYNC stills."
        ),
    )
    lipsync_still_pre_onset_max_mouth_open: float = Field(
        default=0.05,
        gt=0.0,
        le=0.5,
        allow_inf_nan=False,
        description=(
            "Maximum allowed inner lip_gap / face_height ratio on pre-onset silent LIPSYNC "
            "stills before flagging an open/mid-shout Frame 1."
        ),
    )
    lipsync_still_max_yaw_deg: float = Field(
        default=28.0,
        gt=0.0,
        le=90.0,
        allow_inf_nan=False,
        description=(
            "Maximum allowed absolute horizontal head yaw in degrees on frontal LIPSYNC stills."
        ),
    )
    edge_border_check: bool = Field(
        default=True,
        strict=True,
        description=(
            "Run deterministic full-bleed perimeter artifact detection (uniform letterbox/"
            "pillarbox/frame bars, rounded dark corner masks, film-edge sprocket strips, and "
            "narrow chromatic edge bars) on stills. Automatically skipped when "
            "video.letterbox_aspect != 'none' or ShotSpec.framing_device is true."
        ),
    )
    edge_border_hard: bool = Field(
        default=False,
        strict=True,
        description=(
            "Make a failed deterministic edge_border check a hard still QC gate (routing "
            "border-only failures to repair_still when in_place_repair is enabled). Off by "
            "default: the check is advisory (weight 0) and only reported until calibrated."
        ),
    )

    @field_validator(
        "hand_crop_hard_min",
        "hand_crop_min_box_px",
        "hand_crop_max_crops",
        "lipsync_still_pre_onset_silence_min_seconds",
        "lipsync_still_pre_onset_max_mouth_open",
        "lipsync_still_max_yaw_deg",
        mode="before",
    )
    @classmethod
    def _reject_bool_for_hand_crop_number(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"qc.image.{info.field_name} must be a number, not a boolean.")
        return value


class VideoQCConfig(_Section):
    duration_tolerance: float = 0.3
    aspect_tolerance: float = 0.03
    min_resolution_scale: float = 0.5
    analysis_width: int = Field(default=512, ge=16)
    # Lip-sync: correlation between mouth opening and vocal loudness.
    # The 0.40 floor suppresses random-noise false passes while the ±0.25s (±6 frames at 24fps)
    # lag window avoids rejecting workflows with a small constant AV offset.
    lipsync_bad: float = 0.25
    lipsync_good: float = 0.65
    lipsync_min: float = 0.40
    lipsync_min_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum confidence required before applying automatic sync_delay_seconds offset "
            "compensation from a neural sync scorer or embedded-audio cross-correlation at "
            "assembly."
        ),
    )
    desync_face_fraction_min: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description=(
            "Face height fraction above which lip-sync offset becomes viewer-visible for "
            "desync_risk triage (inspired by JavaDerek/music-video-pipeline)."
        ),
    )
    lipsync_max_lag_seconds: float = Field(default=0.25, ge=0.0, allow_inf_nan=False)
    # Advisory by default: on sung vocals the mouth-vs-loudness correlation did not separate
    # clips a person judged in sync from ones out of sync, so a low score sends the shot to
    # review (with the score shown) instead of failing it. Set true to reject and retry.
    lipsync_blocking: bool = False
    lipsync_severe_hard_min: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Under stable_syncnet, promote a failing lip-sync check to a hard failure when "
            "correlation falls below this floor (even when lipsync_blocking is false), preventing "
            "severely out-of-sync takes from silently passing."
        ),
    )
    lipsync_decoy_shifts: list[float] = Field(
        default_factory=list,
        description=(
            "Seconds to circularly shift the vocal for decoy scoring (e.g. [0.6, 0.9, 1.2, 1.5]). "
            "When set, a clip passes lip-sync only if its real vocal also beats every shifted "
            "copy by more than lipsync_decoy_margin, and the margin is recorded either way. "
            "Each shift must exceed lipsync_max_lag_seconds. Empty disables decoys."
        ),
    )
    lipsync_decoy_margin: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        allow_inf_nan=False,
        description="How far the real vocal's correlation must exceed the best decoy's.",
    )
    lipsync_framings: list[Framing] = Field(
        default_factory=lambda: [Framing.CLOSE_UP, Framing.MEDIUM_CLOSE, Framing.MEDIUM],
        description="Mouths are too small to measure in wider shots.",
    )
    lipsync_min_active_vocal_ratio: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Minimum share of frames with active vocal energy required before scoring lip-sync; "
            "below this threshold lip-sync is skipped so instrumental or breath bars do not "
            "trigger false retries (0 disables)."
        ),
    )
    face_presence_min: float = 0.90
    identity_sample_seconds: float = 0.5
    identity_hard_min: float = 0.25
    identity_good: float = 0.50
    # Vision identity for clips (see ImageQCConfig): frames sampled across the clip, each
    # judged on its largest faces; the median verdict is scored. Measured on analysis_width-scaled
    # frames (at analysis_width=512, 40px matches ImageQC's 100px floor on 1280px stills).
    vision_identity_frames: int = Field(default=2, ge=1, le=8)
    vision_identity_min_face_px: int = Field(default=40, ge=16)
    vision_identity_hard_min: float = Field(default=0.50, ge=0.0, le=1.0, allow_inf_nan=False)
    vision_identity_good: float = Field(default=0.80, ge=0.0, le=1.0, allow_inf_nan=False)

    @field_validator(
        "vision_identity_frames",
        "vision_identity_min_face_px",
        "vision_identity_hard_min",
        "vision_identity_good",
        mode="before",
    )
    @classmethod
    def _reject_bool_for_vision_identity_number(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"qc.video.{info.field_name} must be a number, not a boolean.")
        return value

    @model_validator(mode="after")
    def _check_vision_identity_thresholds(self) -> VideoQCConfig:
        if self.vision_identity_good < self.vision_identity_hard_min:
            raise ValueError(
                "qc.video.vision_identity_good must be >= qc.video.vision_identity_hard_min"
            )
        return self

    @field_validator("lipsync_decoy_shifts", mode="before")
    @classmethod
    def _reject_bool_decoy_shifts(cls, value: Any) -> Any:
        if isinstance(value, list) and any(isinstance(v, bool) for v in value):
            raise ValueError("qc.video.lipsync_decoy_shifts must be numbers, not booleans.")
        return value

    @model_validator(mode="after")
    def _check_decoy_shifts(self) -> VideoQCConfig:
        too_short = [s for s in self.lipsync_decoy_shifts if s <= self.lipsync_max_lag_seconds]
        if too_short or any(not math.isfinite(s) for s in self.lipsync_decoy_shifts):
            raise ValueError(
                "qc.video.lipsync_decoy_shifts must be finite and each greater than "
                f"qc.video.lipsync_max_lag_seconds ({self.lipsync_max_lag_seconds}); "
                f"got {self.lipsync_decoy_shifts}"
            )
        return self

    # Mean absolute frame-to-frame difference, 0-1.
    static_max_motion: float = 0.0008
    jump_cut_threshold: float = 0.25
    flicker_good: float = 0.03
    flicker_bad: float = 0.12
    # Deterministic mid-clip dissolve / soft scene-cut guardrails (when allow_cuts is False).
    dissolve_detection_enabled: bool = True
    dissolve_struct_sim_max: float = Field(default=0.45, gt=0.0, le=1.0, allow_inf_nan=False)
    # Deterministic motion-smoothness (jitter / direction-reversal) guardrails.
    motion_jitter_enabled: bool = True
    motion_reversal_hard_max: float = Field(default=0.55, ge=0.0, le=1.0, allow_inf_nan=False)
    motion_jerk_hard_max: float = Field(default=1.65, gt=0.0, allow_inf_nan=False)
    # Deterministic mid-clip color & exposure drift guardrails (compared to Frame 1).
    color_drift_enabled: bool = True
    color_drift_luma_max: float = Field(default=0.22, gt=0.0, le=1.0, allow_inf_nan=False)
    color_drift_chroma_max: float = Field(default=0.14, gt=0.0, le=1.0, allow_inf_nan=False)
    # Deterministic non-singing mouth-leak guardrails (when lock_mouth is active).
    mouth_leak_enabled: bool = True
    mouth_leak_delta_max: float = Field(default=0.06, gt=0.0, le=0.5, allow_inf_nan=False)
    mouth_leak_std_max: float = Field(default=0.018, gt=0.0, le=0.5, allow_inf_nan=False)

    @field_validator(
        "dissolve_struct_sim_max",
        "motion_reversal_hard_max",
        "motion_jerk_hard_max",
        "color_drift_luma_max",
        "color_drift_chroma_max",
        "mouth_leak_delta_max",
        "mouth_leak_std_max",
        "lipsync_min_active_vocal_ratio",
        "vision_spec_soft_pass_min",
        mode="before",
    )
    @classmethod
    def _reject_bool_for_motion_qc_thresholds(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"qc.video.{info.field_name} must be a number, not a boolean.")
        return value

    vision_frames: int = Field(default=5, ge=1)
    vision_hard_min: float = Field(default=0.70, ge=0.0, le=1.0)
    vision_spec_hard_min: float = Field(default=0.70, ge=0.0, le=1.0)
    vision_spec_soft_pass_min: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Lower floor for softening a marginal video vision_spec miss (e.g. 0.60-0.70) "
            "into an advisory pass when all mechanical, lip-sync, and artifact checks pass "
            "and the overall weighted score clears pass_score."
        ),
    )
    vision_character_hard_min: float = Field(default=0.65, ge=0.0, le=1.0)


class QCConfig(_Section):
    pass_score: float = Field(default=0.70, ge=0.0, le=1.0, allow_inf_nan=False)
    vision_enabled: bool = True
    llm: LLMConfig | None = Field(
        default=None,
        description=(
            "Optional separate LLM configuration for Vision QC checks (e.g. a faster/cheaper "
            "vision judge such as gemini-3.8-flash or gemini-4-carbon while using a flagship "
            "model for planning). Defaults to top-level llm when null."
        ),
    )
    vision_spec: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Shorthand hard minimum for vision_spec applied to both qc.image.vision_spec_hard_min "
            "and qc.video.vision_spec_hard_min unless overridden per media type."
        ),
    )
    vision_artifacts: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Shorthand hard minimum for vision_artifacts applied to both qc.image.vision_hard_min "
            "and qc.video.vision_hard_min unless overridden per media type."
        ),
    )
    vision_character: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Shorthand hard minimum for vision_character applied to both "
            "qc.image.vision_character_hard_min and qc.video.vision_character_hard_min unless "
            "overridden per media type."
        ),
    )
    opening_threshold_margin: float = Field(
        default=0.0,
        ge=0.0,
        le=0.3,
        allow_inf_nan=False,
        description=(
            "Optional margin added to QC pass_score and hard minimums for opening-hook shots."
        ),
    )
    vision_identity: bool = Field(
        default=True,
        description=(
            "When the face backend has no identity embeddings (MediaPipe), check identity by "
            "asking the vision model whether a face crop matches the reference sheet's face "
            "panels. One extra model call per still or clip with a large enough face. Needs "
            "vision_enabled."
        ),
    )
    vision_blind_observer: bool = Field(
        default=False,
        description=(
            "Run two-pass Blind-Observer / Split-Auditor vision checks (Pass 1 describes the "
            "image without seeing requirements; Pass 2 audits text-only against the spec; "
            "inspired by afj176/open-cinema-studio)."
        ),
    )
    prop_drift_hard: bool = Field(
        default=False,
        description=(
            "Make the vision_prop_drift check (hero-prop silhouette, scale or support drift "
            "named by the vision judge) a hard failure. Off by default: the check is advisory "
            "(weight 0) and only reported until calibrated."
        ),
    )
    mirror_qc_hard: bool = Field(
        default=False,
        description=(
            "Make the vision_mirror check (reflection-physics defects named by the vision judge "
            "on mirror-staged shots) a hard structural failure. Off by default: the check is "
            "advisory (weight 0) and only reported until calibrated."
        ),
    )
    trademark_bleed_hard: bool = Field(
        default=False,
        description=(
            "Make the vision_trademark check (unrequested brand logos, network marks or "
            "generator watermarks named by the vision judge) a hard failure. Off by default: the "
            "check is advisory and only reported until calibrated."
        ),
    )
    cross_shot_continuity: bool = Field(
        default=False,
        strict=True,
        description="Opt-in post-stills contact-sheet scale continuity QC before video spend.",
    )
    cross_shot_hard_min: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Minimum cross-shot scale consistency score [0, 1] per contact-sheet group.",
    )
    salvage_by_grade: bool = Field(
        default=True,
        description=(
            "Accept a video take whose only Vision QC failure is a global exposure, brightness, "
            "contrast or white-balance mismatch (the judge sets grade_only_mismatch) instead of "
            "rerolling it, and color-match it at assembly to the nearest clip in the same "
            "setting. The take records a zero-weight 'salvage_by_grade' check."
        ),
    )
    grade_salvage_max_margin: float = Field(
        default=0.20,
        ge=0.0,
        le=0.30,
        allow_inf_nan=False,
        description=(
            "How far below the video vision_spec bar a grade-only take may score and still be "
            "salvaged (also never below 60% of the bar). Every other QC check must pass, and the "
            "take must still clear the overall pass score."
        ),
    )
    skip_vision_on_hard_fail: bool = Field(
        default=True,
        description=(
            "Skip Vision QC calls when an earlier deterministic or plugin check has already "
            "recorded a hard failure, saving VLM latency and tokens on doomed takes."
        ),
    )
    vision_transient_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description=(
            "Maximum outer retry attempts after transient vision-check transport errors "
            "(0 disables outer retries so a host fallback client can fail over immediately)."
        ),
    )

    @field_validator("cross_shot_hard_min", mode="before")
    @classmethod
    def _reject_bool_cross_shot_hard_min(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("qc.cross_shot_hard_min must be a number, not a boolean.")
        return value

    @field_validator("vision_transient_retries", mode="before")
    @classmethod
    def _reject_bool_for_vision_transient_retries(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("qc.vision_transient_retries must be an integer, not a boolean.")
        return value

    face_backend: Literal["mediapipe", "insightface"] = Field(
        default="mediapipe",
        description=(
            "Face analyzer backend: 'mediapipe' (default, Apache-2.0, commercially permissive; "
            "checks face_present and face_framing while vision_character checks identity) or "
            "'insightface' (requires the 'insightface' extra; adds buffalo_l face-embedding "
            "identity checks, whose pretrained weights are non-commercial research only)."
        ),
    )
    lipsync_backend: Literal["mediapipe", "stable_syncnet"] = Field(
        default="mediapipe",
        description=(
            "Lip-sync scorer backend: 'mediapipe' (default, Apache-2.0, CPU-only mouth-opening "
            "vs. vocal-loudness correlation) or 'stable_syncnet' (ByteDance LatentSync "
            "stable_syncnet.pt under OpenRAIL++ paired with Apache-2.0 MediaPipe Face Detector "
            "for face cropping; requires the 'qc' and 'syncnet' extras)."
        ),
    )
    syncnet_model_path: str | None = Field(
        default=None,
        description=(
            "Optional local path to ByteDance LatentSync's stable_syncnet.pt checkpoint. "
            "When unset, downloaded and cached automatically on first use."
        ),
    )
    syncnet_device: Literal["auto", "cpu", "cuda", "mps"] = Field(
        default="auto",
        description=(
            "PyTorch device for qc.lipsync_backend: stable_syncnet ('auto' picks cuda/mps/cpu)."
        ),
    )
    on_missing_dependency: Literal["skip", "fail"] = Field(
        default="fail",
        description=(
            "'fail' stops the run when required QC extras are missing; "
            "'skip' logs a warning and omits the check."
        ),
    )

    @field_validator("syncnet_model_path", mode="before")
    @classmethod
    def _expand_syncnet_model_path(cls, value: Any, info: ValidationInfo) -> Any:
        return expand_env(value, environ=_context_environ(info))

    weights: dict[str, float] = Field(
        default_factory=lambda: {
            "lipsync": 3.0,
            "identity": 2.0,
            "vision_artifacts": 2.0,
            "vision_spec": 2.0,
            "vision_character": 2.0,
            "temporal": 1.0,
            "sharpness": 0.5,
            "face_framing": 1.0,
        }
    )
    image: ImageQCConfig = Field(default_factory=ImageQCConfig)
    video: VideoQCConfig = Field(default_factory=VideoQCConfig)

    @field_validator(
        "pass_score",
        "vision_spec",
        "vision_artifacts",
        "vision_character",
        "opening_threshold_margin",
        "grade_salvage_max_margin",
        mode="before",
    )
    @classmethod
    def _reject_bool_for_vision_threshold(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"qc.{info.field_name} must be a number, not a boolean.")
        return value

    @model_validator(mode="after")
    def _apply_vision_threshold_shorthands(self) -> QCConfig:
        shorthands = (
            ("vision_spec", "vision_spec_hard_min"),
            ("vision_artifacts", "vision_hard_min"),
            ("vision_character", "vision_character_hard_min"),
        )
        for shorthand_field, target_field in shorthands:
            value = getattr(self, shorthand_field)
            if value is None:
                continue
            for sub in (self.image, self.video):
                if target_field not in sub.model_fields_set:
                    setattr(sub, target_field, value)
        return self


class ProfileEntryConfig(_Section):
    """Named workflow profile declared in ``project.yaml`` under ``profiles``."""

    workflow: str
    capabilities: ProfileCapabilities | None = None
    temporal: TemporalSpec | None = None
    resolution: ResolutionSpec | None = None
    prompt_dialect: PromptDialectSpec | None = None
    resources: ResourceSpec | None = None
    extensions: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _migrate_removed_license(cls, value: Any) -> Any:
        from mvdirector.comfy.profiles import _migrate_legacy_gating

        return _migrate_legacy_gating(value)

    @field_validator("workflow")
    @classmethod
    def _check_workflow(cls, value: str) -> str:
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
            raise ValueError("profiles.<id>.workflow must not contain control characters.")
        if not value.strip():
            raise ValueError("profiles.<id>.workflow must not be empty.")
        cleaned = validate_relative_asset_path(value, "profile workflow")
        if cleaned is None:
            raise ValueError("profiles.<id>.workflow must not be empty.")
        return cleaned


class RoutingRuleConfig(_Section):
    """Ordered predicate rule mapping shot properties to a target workflow profile."""

    modality: Literal["image", "video"] | None = None
    roles: list[str] = Field(default_factory=list)
    shot_types: list[ShotType] = Field(default_factory=list)
    framings: list[Framing] = Field(default_factory=list)
    draft: bool | None = None
    min_intensity: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    max_intensity: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    style_tags: list[str] = Field(default_factory=list)
    requires_audio: bool | None = None
    requires_first_last: bool | None = None
    is_duet: bool | None = None
    workflow_classes: list[str] = Field(default_factory=list)
    profile: str

    @field_validator("min_intensity", "max_intensity", mode="before")
    @classmethod
    def _no_bool_intensity(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @field_validator("roles")
    @classmethod
    def _check_roles(cls, value: list[str]) -> list[str]:
        return [validate_safe_id(item, "routing role") for item in value]

    @field_validator("profile")
    @classmethod
    def _check_profile(cls, value: str) -> str:
        return validate_safe_id(value, "profile id")

    @model_validator(mode="after")
    def _check_intensity_bounds(self) -> RoutingRuleConfig:
        if (
            self.min_intensity is not None
            and self.max_intensity is not None
            and self.max_intensity < self.min_intensity
        ):
            raise ValueError(
                f"routing rule max_intensity ({self.max_intensity}) must be >= "
                f"min_intensity ({self.min_intensity})."
            )
        return self


class RoutingConfig(_Section):
    """Capability-based profile routing settings."""

    rules: list[RoutingRuleConfig] = Field(default_factory=list)
    skip_lipsync_when_mouth_hidden: bool = True
    enforce_approved_anchors: bool = False


class PolicyConfig(_Section):
    """Permissive-by-default hardware VRAM and explicit allow/block profile filters.

    Commercial, territory, revenue, and cost-tier gating belong in external callers via
    :data:`mvdirector.comfy.router.ProfileFilterHook` / ``use_profile_filter``.
    """

    max_vram_class: Literal["24gb", "48gb", "80gb"] | None = None
    blocked_profiles: list[str] = Field(default_factory=list)
    allowed_profiles: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _drop_removed_gating_keys(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        removed = [
            k
            for k in ("commercial_only", "allow_non_commercial", "territory", "max_cost_tier")
            if k in value
        ]
        if not removed:
            return value
        log.warning(
            "Ignoring removed policy keys %s: mvdirector 2.0 no longer enforces commercial, "
            "territory, or cost-tier gating (hosts enforce it via use_profile_filter).",
            ", ".join(removed),
        )
        return {k: v for k, v in value.items() if k not in removed}

    @field_validator("blocked_profiles", "allowed_profiles")
    @classmethod
    def _check_profile_lists(cls, value: list[str], info: ValidationInfo) -> list[str]:
        label = info.field_name or "profile id"
        return [validate_safe_id(item, label) for item in value]


class ProfileEscalationRule(_Section):
    """Retry escalation rule switching to fallback profiles after matching QC failures."""

    from_profile: str
    on_failed_checks: list[str] = Field(min_length=1)
    to_profiles: list[str] = Field(min_length=1)
    min_failures: int = Field(default=1, ge=1)
    exhaust_after_chain: bool = False
    hero_only: bool = Field(
        default=False,
        description=(
            "When true, only hero shots (opening window, explicit hero class, chorus/hook "
            "close-up/medium-close, or intensity >= 0.85) escalate through this rule."
        ),
    )

    @field_validator("min_failures", mode="before")
    @classmethod
    def _no_bool_min_failures(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_number(value, info)

    @field_validator("from_profile")
    @classmethod
    def _check_from_profile(cls, value: str) -> str:
        if value == "*":
            return value
        return validate_safe_id(value, "from_profile")

    @field_validator("on_failed_checks")
    @classmethod
    def _check_failed_checks(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            stripped = item.strip()
            if not stripped:
                raise ValueError("on_failed_checks entries must not be blank.")
            cleaned.append(stripped)
        return cleaned

    @field_validator("to_profiles")
    @classmethod
    def _check_to_profiles(cls, value: list[str]) -> list[str]:
        return [validate_safe_id(item, "to_profile") for item in value]


class RetryConfig(_Section):
    max_attempts: int = Field(default=4, ge=1)
    max_video_attempts: int | None = Field(
        default=2,
        ge=1,
        le=10,
        description=(
            "Maximum autonomous generation attempts for video clips (1 initial + 1 smart retry "
            "by default). When null, falls back to max_attempts."
        ),
    )
    max_identical_prompt_attempts: int | None = Field(
        default=2,
        ge=1,
        le=10,
        description=(
            "After this many failed video attempts in a row whose motion prompt is identical, "
            "the next attempt rewrites the prompt with a structural simplification (one "
            "continuous action consistent with the opening frame, cast-aware staging, and "
            "restrained camera_move) instead of re-seeding. Null turns the rule off."
        ),
    )
    complex_motion_redesign: bool = Field(
        default=True,
        description=(
            "Escalate complex multi-actor/prop video shots to cut redesign after 2 visual failures."
        ),
    )
    diminishing_return_min_delta: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Minimum QC score gain required between consecutive failed video attempts to keep "
            "retrying automatically (0 disables)."
        ),
    )
    llm: LLMConfig | None = Field(
        default=None,
        description=(
            "Optional separate lightweight LLM configuration for structured retry prompt "
            "rewrites. Defaults to top-level llm when null."
        ),
    )
    opening_extra_attempts: int = Field(
        default=2,
        ge=0,
        le=20,
        description=(
            "Extra generation attempts granted to shots starting within planning.opening_seconds."
        ),
    )
    interactive_redo_attempts: int = Field(
        default=2,
        ge=1,
        le=10,
        description=(
            "Maximum attempts granted per interactive user-initiated redo so a single redo "
            "click does not trigger a full autonomous 4-6 attempt retry loop."
        ),
    )
    keep_still_on_video_fail: bool = Field(
        default=True,
        description=(
            "Keep an approved still when video generation retries, exhausts, or is rejected "
            "so video-only retries do not regenerate the still."
        ),
    )
    max_still_restarts: int = Field(
        default=1,
        ge=0,
        le=10,
        description=(
            "With keep_still_on_video_fail false (or restart_still_on_character_fail true), how "
            "many times a shot whose video failed restarts from a new still before it is queued "
            "for review instead."
        ),
    )
    restart_still_on_character_fail: bool = Field(
        default=True,
        description=(
            "When video attempt 1 fails vision_character, restart from a regenerated still "
            "(up to max_still_restarts) instead of burning remaining video retries animating a "
            "mismatched character still."
        ),
    )
    restart_still_on_frame1_defect: bool = Field(
        default=True,
        description=(
            "When video attempt 1 fails vision QC due to a defect already present in frame 1 "
            "(such as an excluded element or duplicated hero prop), restart from a regenerated "
            "still (up to max_still_restarts) instead of burning remaining video retries on a "
            "broken starting frame."
        ),
    )
    strategies: list[RetryStrategy] = Field(
        default_factory=lambda: [
            RetryStrategy.NEW_SEED,
            RetryStrategy.REWRITE_PROMPT,
            RetryStrategy.ADJUST_PARAMS,
        ],
        min_length=1,
        description="Applied in order from attempt 2 on; the last one repeats.",
    )
    max_generations_per_run: int = Field(default=300, ge=1)
    max_edits_per_field: int = Field(
        default=2,
        ge=1,
        le=6,
        description="Maximum structural QC edits permitted on any single ShotSpec field per shot.",
    )
    max_qc_retries_per_shot: int = Field(
        default=4,
        ge=1,
        le=12,
        description=(
            "Total structural QC retry cap per shot across all fields to prevent thrashing."
        ),
    )
    max_qc_cost_per_shot_usd: float = Field(
        default=0.75,
        gt=0.0,
        allow_inf_nan=False,
        description="Per-shot cumulative QC retry USD spend ceiling.",
    )
    max_gpu_seconds_per_run: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Optional cumulative GPU render time limit (seconds) per generation run.",
    )
    max_wall_seconds_per_run: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="Optional wall-clock duration limit (seconds) per generation run.",
    )
    lipsync_fallback: bool = Field(
        default=True,
        description=(
            "When a singing shot's video uses up its attempts, turn it into a performance shot "
            "(the singer on camera, not singing) or b-roll cutaway and render that instead of "
            "leaving the shot stuck. The conversion is flagged for review."
        ),
    )
    lipsync_fallback_mode: Literal["performance", "broll"] = Field(
        default="performance",
        description=(
            "Target shot type when a lip-sync shot exhausts retries ('performance' keeps the "
            "singer on camera silently; 'broll' rescues it with a cutaway when within the "
            "2-cutaway run limit, inspired by VisualFrisson/ComfyUI-OneShotMV)."
        ),
    )
    keep_vision_passing_lipsync: bool = Field(
        default=True,
        description=(
            "When a singing shot exhausts its retries but one take failed only the lip-sync "
            "check while passing Vision QC, keep that take (queued for review) instead of "
            "applying lipsync_fallback. Lip-sync scoring misreads soft and reverb-heavy vocals. "
            "Such a take is also kept when keep_still_on_video_fail is false, rather than "
            "restarting from a new still and discarding it."
        ),
    )
    smart_cutaway_rescue: bool = Field(
        default=False,
        description=(
            "Automatically convert critically weak lip-sync takes below "
            "smart_cutaway_max_correlation into b-roll cutaways when within the 2-cutaway run "
            "limit (inspired by VisualFrisson/ComfyUI-OneShotMV)."
        ),
    )
    smart_cutaway_max_correlation: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Lip-sync correlation ceiling below which smart_cutaway_rescue triggers.",
    )
    in_place_repair: bool = Field(
        default=False,
        description=(
            "Attempt a targeted in-place image-edit repair on stills that pass face checks but "
            "fail isolated vision_spec/artifact issues, accepting only strict non-regressions "
            "(inspired by afj176/open-cinema-studio)."
        ),
    )
    # Workflow parameters applied by the adjust_params strategy.
    adjust_params: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: {"still": {"steps": 40}, "video": {"steps": 40}}
    )
    profile_escalations: list[ProfileEscalationRule] = Field(default_factory=list)

    @field_validator(
        "max_video_attempts",
        "max_identical_prompt_attempts",
        "diminishing_return_min_delta",
        "opening_extra_attempts",
        "max_still_restarts",
        "max_gpu_seconds_per_run",
        "max_wall_seconds_per_run",
        mode="before",
    )
    @classmethod
    def _reject_bool_for_retry_number(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"retry.{info.field_name} must be a number, not a boolean.")
        return value

    @model_validator(mode="after")
    def _no_initial(self) -> RetryConfig:
        if RetryStrategy.INITIAL in self.strategies or not self.strategies:
            raise ValueError("retry.strategies must be non-empty and must not contain 'initial'")
        return self


class ReviewMode(str, Enum):
    LIGHT = "light"  # spot-check a sample of approved shots, plus every exhausted shot
    STRICT = "strict"  # only exhausted shots reach the reviewer


class ReviewConfig(_Section):
    mode: ReviewMode = ReviewMode.LIGHT
    closeup_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    other_rate: float = Field(default=0.25, ge=0.0, le=1.0)
    include_retried: bool = True
    include_near_threshold: bool = True
    near_threshold_margin: float = 0.05


class MixHudConfig(_Section):
    enabled: bool = True
    show_title: bool = True
    watermark: str = ""
    show_spectrum: bool = True
    position: Literal["bottom_left", "bottom_right", "top_left", "top_right"] = "bottom_left"
    display_seconds: float | None = Field(
        default=8.0,
        ge=0.0,
        le=86400.0,
        allow_inf_nan=False,
        description=(
            "Seconds to show the HUD card at the start of each chapter before fading out "
            "(null or 0 keeps the HUD persistent across the entire chapter)."
        ),
    )

    @field_validator("display_seconds", mode="before")
    @classmethod
    def _reject_bool_display_seconds(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("mix.hud.display_seconds must be a number or null, not a boolean.")
        return value


MixVisualPacing = Literal["visual_acts", "living_scene", "unified_pool", "per_track"]


class MixConfig(_Section):
    default_segment_seconds: float = Field(
        default=240.0,
        ge=30.0,
        le=1800.0,
        allow_inf_nan=False,
        description="Fallback chapter length in seconds when inputs.tracklist is not provided.",
    )
    visual_source: Literal["clips", "stills"] = Field(
        default="clips",
        description=(
            "'clips' generates short loopable t2i+i2v clips per chapter; 'stills' generates only "
            "high-res t2i hero stills and animates them with camera drift and beat pulse."
        ),
    )
    visual_pacing: MixVisualPacing = Field(
        default="per_track",
        description=(
            "How loop clips are planned and cycled across chapters: 'visual_acts' (default in "
            "starter templates/project.yaml for new projects) groups long mixes into 3-4 cohesive "
            "multi-track visual acts (~12-15 clips/act) to avoid short per-track repetition while "
            "preserving hour-long progression; 'living_scene' generates 1 seamless locked-camera "
            "ambient loop per track (0 mid-song cuts); 'unified_pool' shuffles clips across the "
            "entire mix with adjacent-chapter cooldown; 'per_track' (schema fallback for legacy "
            "project.yaml files omitting this key) isolates each track to its own clip cycle."
        ),
    )
    clips_per_segment: int = Field(
        default=3,
        ge=1,
        le=6,
        description="Number of loopable visual units generated per track chapter.",
    )
    clip_seconds: float = Field(
        default=8.0,
        ge=4.0,
        le=8.0,
        allow_inf_nan=False,
        description="Target duration in seconds for each generated loop unit.",
    )
    xfade_seconds: float = Field(
        default=1.0,
        ge=0.25,
        le=3.0,
        allow_inf_nan=False,
        description="Crossfade overlap in seconds inside each chapter's seamless loop cycle.",
    )
    loop_blend: Literal["xfade", "smoothstep"] = Field(
        default="xfade",
        description=(
            "Loop boundary blend curve ('xfade' linear FFmpeg fade or 'smoothstep' S-curve "
            "tail-over-head closure inspired by atomtanstudio/sound-and-vision)."
        ),
    )
    chapter_fade_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=5.0,
        allow_inf_nan=False,
        description=(
            "Optional fade-in and fade-out duration in seconds at chapter boundaries "
            "(0.0 keeps continuous visual flow across continuous audio mixes)."
        ),
    )
    beat_pulse: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Strength of BPM/downbeat-synced subtle visual pulse (0 disables).",
    )
    chapters_sidecar: bool = Field(
        default=True,
        description="Write a YouTube-compatible <output>.chapters.txt sidecar during assembly.",
    )
    hud: MixHudConfig = Field(default_factory=MixHudConfig)

    @model_validator(mode="after")
    def _check_xfade(self) -> MixConfig:
        if self.xfade_seconds * 2.0 >= self.clip_seconds:
            raise ValueError(
                f"mix.xfade_seconds ({self.xfade_seconds}) must be less than half of "
                f"mix.clip_seconds ({self.clip_seconds}) so loop strides stay positive."
            )
        return self


class PluginsConfig(_Section):
    """Registered entry-point plugin names (validated against strict identifier allowlist)."""

    qc_checks: list[str] = Field(
        default_factory=list,
        description="Additional video QC check plugins (entry-point group mvdirector.qc_checks).",
    )
    audio_conditioner: str | None = Field(
        default=None,
        description=(
            "Optional lip-sync conditioning audio plugin (group mvdirector.audio_conditioners)."
        ),
    )
    pacing: str | None = Field(
        default=None,
        description="Optional cut-point pacing plugin (entry-point group mvdirector.pacing).",
    )
    clip_selector: str | None = Field(
        default=None,
        description=(
            "Optional non-lipsync clip in-point selector plugin "
            "(entry-point group mvdirector.clip_selectors)."
        ),
    )
    post_assemble: list[str] = Field(
        default_factory=list,
        description=(
            "Ordered post-assembly hook plugins run by `mvd post` "
            "(entry-point group mvdirector.post_assemble)."
        ),
    )

    @field_validator("qc_checks", "post_assemble")
    @classmethod
    def _validate_qc_checks(cls, value: list[str], info: ValidationInfo) -> list[str]:
        from mvdirector.plugins import validate_plugin_name

        field_label = f"{info.field_name} plugin"
        validated: list[str] = []
        seen: set[str] = set()
        for name in value:
            try:
                clean = validate_plugin_name(name, label=field_label)
            except ConfigError as exc:
                raise ValueError(str(exc)) from exc
            if clean in seen:
                raise ValueError(f"Duplicate plugin name {clean!r} in plugins.{info.field_name}.")
            seen.add(clean)
            validated.append(clean)
        return validated

    @field_validator("audio_conditioner", "pacing", "clip_selector")
    @classmethod
    def _validate_optional_plugin(cls, value: str | None) -> str | None:
        if value is None:
            return None
        from mvdirector.plugins import validate_plugin_name

        try:
            return validate_plugin_name(value)
        except ConfigError as exc:
            raise ValueError(str(exc)) from exc


_SKIN_FIX_FRAMINGS = frozenset({"close_up", "medium_close", "medium", "medium_wide", "wide"})


class SkinFixConfig(_Section):
    """Optional post-generation skin-texture restoration pass, scaled by shot framing."""

    enabled: bool = Field(
        default=False,
        description="Enable optional framing-scaled skin-texture restoration pass.",
    )
    strength_by_framing: dict[str, float] = Field(
        default_factory=lambda: {
            "close_up": 0.4,
            "medium_close": 0.35,
            "medium": 0.3,
            "medium_wide": 0.3,
            "wide": 0.25,
        },
        description="Denoise/blend strength per framing tier (0.0-1.0).",
    )

    @field_validator("strength_by_framing", mode="before")
    @classmethod
    def _check_strength_by_framing(cls, value: Any) -> dict[str, float]:
        if not isinstance(value, dict):
            raise ValueError(
                "skin_fix.strength_by_framing must be a mapping of framing -> strength."
            )
        cleaned: dict[str, float] = {}
        for key, strength in value.items():
            if not isinstance(key, str) or key not in _SKIN_FIX_FRAMINGS:
                allowed = ", ".join(sorted(_SKIN_FIX_FRAMINGS))
                raise ValueError(
                    f"Unknown framing key {key!r} in skin_fix.strength_by_framing; "
                    f"expected one of: {allowed}."
                )
            if (
                isinstance(strength, bool)
                or not isinstance(strength, (int, float))
                or not math.isfinite(float(strength))
                or not (0.0 <= float(strength) <= 1.0)
            ):
                raise ValueError(
                    f"skin_fix.strength_by_framing[{key!r}] must be a number in [0.0, 1.0]."
                )
            cleaned[key] = float(strength)
        return cleaned


class UpscaleConfig(_Section):
    """Settings for post-approval video upscaling (`mvd upscale`)."""

    max_chunk_seconds: float | None = Field(
        default=None,
        gt=1.0,
        allow_inf_nan=False,
        description=(
            "Optional maximum clip chunk duration in seconds before splitting long takes for "
            "upscaling (null disables chunking)."
        ),
    )
    trim_handles: bool = Field(
        default=False,
        description=(
            "Trim unused head and tail handle frames before upscaling so only the played "
            "window plus a safety margin is rendered."
        ),
    )
    trim_margin_frames: int = Field(
        default=3,
        ge=0,
        le=24,
        description=(
            "Extra safety frames kept before and after the played range when trim_handles is "
            "enabled, absorbing upscaler temporal edge artifacts."
        ),
    )

    @field_validator("max_chunk_seconds", mode="before")
    @classmethod
    def _reject_bool_max_chunk_seconds(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("upscale.max_chunk_seconds must be a number, not a boolean.")
        return value

    @field_validator("trim_margin_frames", mode="before")
    @classmethod
    def _reject_bool_trim_margin_frames(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("upscale.trim_margin_frames must be an integer, not a boolean.")
        return value


QCProfileName = Literal["balanced", "strict", "lenient", "stylized"]

# Model-agnostic starting QC profiles for `mvd init --qc-profile <name>`. `balanced` equals the
# defaults; the others are hand-set starting points (not fitted to data), kept consistent with
# ImageQCConfig / VideoQCConfig invariants (including
# `vision_identity_hard_min` for default MediaPipe face_backend and `lipsync_min >= lipsync_bad`).
QC_PROFILE_PRESETS: dict[str, dict[str, Any]] = {
    "balanced": {
        "pass_score": 0.70,
        "opening_threshold_margin": 0.0,
        "image": {
            "vision_hard_min": 0.50,
            "vision_spec_hard_min": 0.70,
            "vision_character_hard_min": 0.40,
            "identity_hard_min": 0.30,
            "vision_identity_hard_min": 0.50,
        },
        "video": {
            "vision_hard_min": 0.70,
            "vision_spec_hard_min": 0.70,
            "vision_spec_soft_pass_min": 0.60,
            "vision_character_hard_min": 0.65,
            "identity_hard_min": 0.25,
            "vision_identity_hard_min": 0.50,
            "lipsync_min": 0.40,
            "lipsync_severe_hard_min": 0.35,
        },
    },
    "strict": {
        "pass_score": 0.76,
        "opening_threshold_margin": 0.05,
        "image": {
            "vision_hard_min": 0.65,
            "vision_spec_hard_min": 0.78,
            "vision_character_hard_min": 0.60,
            "identity_hard_min": 0.42,
            "vision_identity_hard_min": 0.65,
        },
        "video": {
            "vision_hard_min": 0.78,
            "vision_spec_hard_min": 0.78,
            "vision_spec_soft_pass_min": 0.72,
            "vision_character_hard_min": 0.74,
            "identity_hard_min": 0.35,
            "vision_identity_hard_min": 0.65,
            "lipsync_min": 0.48,
            "lipsync_severe_hard_min": 0.42,
        },
    },
    "lenient": {
        "pass_score": 0.62,
        "opening_threshold_margin": 0.0,
        "image": {
            "vision_hard_min": 0.40,
            "vision_spec_hard_min": 0.58,
            "vision_character_hard_min": 0.35,
            "identity_hard_min": 0.22,
            "vision_identity_hard_min": 0.40,
        },
        "video": {
            "vision_hard_min": 0.58,
            "vision_spec_hard_min": 0.58,
            "vision_spec_soft_pass_min": 0.50,
            "vision_character_hard_min": 0.52,
            "identity_hard_min": 0.18,
            "vision_identity_hard_min": 0.40,
            "lipsync_min": 0.28,
            "lipsync_severe_hard_min": 0.25,
        },
    },
    "stylized": {
        "pass_score": 0.66,
        "opening_threshold_margin": 0.0,
        "image": {
            "sharpness_bad": 12.0,
            "vision_hard_min": 0.45,
            "vision_spec_hard_min": 0.65,
            "vision_character_hard_min": 0.40,
            "identity_hard_min": 0.20,
            "vision_identity_hard_min": 0.35,
        },
        "video": {
            "vision_hard_min": 0.62,
            "vision_spec_hard_min": 0.65,
            "vision_spec_soft_pass_min": 0.56,
            "vision_character_hard_min": 0.58,
            "identity_hard_min": 0.16,
            "vision_identity_hard_min": 0.35,
            "lipsync_min": 0.32,
            "lipsync_severe_hard_min": 0.26,
        },
    },
}


def resolve_qc_profile_preset(profile_name: str) -> dict[str, Any]:
    """Return a deep copy of a named model-agnostic QC calibration profile preset."""
    key = (profile_name or "").strip().lower()
    if key not in QC_PROFILE_PRESETS:
        allowed = ", ".join(sorted(QC_PROFILE_PRESETS))
        raise ConfigError(f"Unknown QC profile {profile_name!r}; choose one of: {allowed}.")
    return copy.deepcopy(QC_PROFILE_PRESETS[key])


class ProjectConfig(_Section):
    title: str = "Untitled"
    mode: ProjectMode = Field(
        default=ProjectMode.STANDARD,
        description="Pipeline mode: 'standard' (single-track narrative/lip-sync) or 'mix' "
        "(30-90+ minute continuous mixes with per-chapter themes and loop caching).",
    )
    seed: int = 1234
    auto_tune: bool = Field(
        default=True,
        description=(
            "Automatically adjust default transcription, beat-grid, cut-mode, pacing, and "
            "lip-sync settings based on detected track characteristics."
        ),
    )
    inputs: InputsConfig = Field(default_factory=InputsConfig)
    music: MusicConfig = Field(default_factory=MusicConfig)
    prepare: PrepareConfig = Field(default_factory=PrepareConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    mix: MixConfig = Field(default_factory=MixConfig)
    comfy: ComfyConfig = Field(default_factory=ComfyConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    planning: PlanningConfig = Field(default_factory=PlanningConfig)
    reference: ReferenceConfig = Field(default_factory=ReferenceConfig)
    plates: PlatesConfig = Field(default_factory=PlatesConfig)
    props: PropsConfig = Field(default_factory=PropsConfig)
    qc: QCConfig = Field(default_factory=QCConfig)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    plugins: PluginsConfig = Field(default_factory=PluginsConfig)
    skin_fix: SkinFixConfig = Field(default_factory=SkinFixConfig)
    upscale: UpscaleConfig = Field(default_factory=UpscaleConfig)
    profiles: dict[str, ProfileEntryConfig] = Field(default_factory=dict)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)

    @model_validator(mode="after")
    def _check_profiles_and_routing(self) -> ProjectConfig:
        for profile_id in self.profiles:
            validate_safe_id(profile_id, "profile id")
        known_profiles = set(self.profiles) | set(self.comfy.workflows)
        for rule in self.routing.rules:
            if rule.profile not in known_profiles:
                raise ValueError(
                    f"routing.rules target profile {rule.profile!r} is not defined in "
                    "profiles or comfy.workflows."
                )
        return self

    def attempt_budget(self, start: float, *, kind: AssetKind | None = None) -> int:
        """Attempts granted to a shot starting at ``start``.

        Stills (or unspecified ``kind``) use ``retry.max_attempts`` plus
        ``retry.opening_extra_attempts`` inside ``planning.opening_seconds``. Video clips use
        ``retry.max_video_attempts`` (falling back to ``retry.max_attempts`` when null) plus at
        most 1 extra opening attempt when ``opening_extra_attempts > 0``.
        """
        opening = self.planning.opening_seconds
        in_opening = opening > 0.0 and start < opening
        if kind is AssetKind.VIDEO and self.retry.max_video_attempts is not None:
            eff_video = (
                self.retry.max_video_attempts
                if "max_video_attempts" in self.retry.model_fields_set
                else min(self.retry.max_video_attempts, self.retry.max_attempts)
            )
            bonus = (
                min(self.retry.opening_extra_attempts, 1)
                if (in_opening and self.retry.max_attempts > 1)
                else 0
            )
            return eff_video + bonus
        return self.retry.max_attempts + (self.retry.opening_extra_attempts if in_opening else 0)


def expand_env(value: Any, *, environ: Mapping[str, str] | None = None) -> Any:
    """Recursively replace ``${NAME}`` / ``${NAME:-default}`` in strings."""
    env = os.environ if environ is None else environ
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            if not is_allowed_env_var(name):
                raise ConfigError(
                    f"Environment variable '{name}' is not allowed in {CONFIG_FILENAME}. "
                    "Only MVD_*, COMFY_*, or names listed in MVD_ALLOWED_ENV_VARS "
                    "may be expanded."
                )
            resolved = env.get(name, default)
            if resolved is None:
                raise ConfigError(f"Environment variable {name} is not set")
            return resolved

        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, dict):
        return {key: expand_env(item, environ=env) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_env(item, environ=env) for item in value]
    return value


def mask_unset_allowed_env_refs(value: Any, *, environ: Mapping[str, str] | None = None) -> Any:
    """Replace unset allowed ``${VAR}`` placeholders so validation works before export."""
    try:
        return _mask_env_refs(value, os.environ if environ is None else environ)
    except RecursionError:
        # Self-referencing YAML aliases (``a: &r [*r]``) build cyclic containers.
        raise ConfigError(
            "Configuration nests too deeply or contains a self-referencing YAML alias."
        ) from None


def _mask_env_refs(value: Any, env: Mapping[str, str]) -> Any:
    if isinstance(value, str):

        def _sub(match: re.Match[str]) -> str:
            var_name = match.group(1)
            if is_allowed_env_var(var_name) and env.get(var_name) is None:
                return "placeholder"
            return match.group(0)

        return _ENV_PATTERN.sub(_sub, value)
    if isinstance(value, dict):
        return {key: _mask_env_refs(item, env) for key, item in value.items()}
    if isinstance(value, list):
        return [_mask_env_refs(item, env) for item in value]
    return value


def load_config(path: Path, *, environ: Mapping[str, str] | None = None) -> ProjectConfig:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Could not read {path}: {exc}") from exc
    try:
        raw = safe_load_yaml(text) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    except RecursionError:
        # PyYAML recurses per nesting level, so a deeply nested document exhausts the stack
        # instead of raising YAMLError.
        raise ConfigError(f"{path} nests collections too deeply to parse.") from None
    effective_env = merged_project_environ(path.parent) if environ is None else environ
    try:
        return ProjectConfig.model_validate(raw, context={"environ": effective_env})
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {path}:\n{exc}") from exc
