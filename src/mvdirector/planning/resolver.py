# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Single-source-of-truth prompt intent resolver (Stage 2: Resolve).

Applies Tier 1 soft priority resolution (1 User -> 8 Global defaults) over
typed ``ShotSpec`` fields and external ``PromptOverlay`` hooks, then enforces
non-overridable Tier 0 Hard Constraints (content safety, model capabilities,
and lip-sync renderability floors) with full clamp explanations for UIs and
downstream auditors.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import Field

from mvdirector.models import (
    ActionZone,
    Analysis,
    AssetKind,
    CameraAnglePreset,
    CameraMove,
    FaceVisibilityMode,
    Framing,
    IdentityAnchorMode,
    LightingPolarity,
    Manifest,
    MotionFacts,
    MouthStateMode,
    PaletteMode,
    PlateAngle,
    ProjectMode,
    RetryOverride,
    RuleProposal,
    SetDesign,
    SetWeather,
    Shot,
    ShotSpec,
    ShotType,
    StrictModel,
    VocalDynamics,
    allows_receding_rear_crowd,
    ascii_fold,
    bound_prose,
    current_motion_facts,
    effective_vocal_effort_tier,
    migrate_legacy_shot,
    reflected_view,
    sanitize_prompt_text,
)

if TYPE_CHECKING:
    from mvdirector.comfy.profiles import ProfileCapabilities, PromptDialectSpec

# Soft priority tiers (1 highest -> 8 lowest).
PRIORITY_USER = 1
PRIORITY_QC_OR_REVIEW = 2
PRIORITY_SHOT_SPEC = 3
PRIORITY_SECTION_ARC = 4
PRIORITY_SET = 5
PRIORITY_PROJECT_RULE = 6
PRIORITY_GENRE_DEFAULT = 7
PRIORITY_GLOBAL_DEFAULT = 8

_FRAMING_ORDER: tuple[Framing, ...] = (
    Framing.CLOSE_UP,
    Framing.MEDIUM_CLOSE,
    Framing.MEDIUM,
    Framing.WIDE,
)

_EXTERIOR_SET_RE = re.compile(
    r"\b(?:exterior|outdoors?|street|rooftop|beach|desert|forest|meadow|highway|"
    r"plaza|courtyard|alley|pier|boardwalk|hillside|cliff|park|mountain|shoreline|"
    r"skybridge|viaduct|promenade|terrace|steps|observatory\s+platform)\b",
    re.IGNORECASE,
)
_INDOOR_LIGHTING_RE = re.compile(
    r"\b(?:chandeliers?|candelabras?|candlelight|candlelit|sconces?|parlor\s+lamps?|"
    r"table\s+lamps?|ceiling\s+lamps?|indoor\s+tungsten|footlights|beeswax\s+tapers?|"
    r"fireplaces?|hearth\s+glow)\b",
    re.IGNORECASE,
)
_NIGHT_HINT_RE = re.compile(
    r"\b(?:night|moonlit|midnight|starlit|twilight|nocturnal|dusk)\b", re.IGNORECASE
)
_CAMERA_ANGLE_MAP: dict[str, CameraAnglePreset] = {
    "eye_level": CameraAnglePreset.EYE_LEVEL,
    "eye level": CameraAnglePreset.EYE_LEVEL,
    "neutral": CameraAnglePreset.EYE_LEVEL,
    "straight_on": CameraAnglePreset.EYE_LEVEL,
    "low_angle": CameraAnglePreset.LOW_ANGLE,
    "low angle": CameraAnglePreset.LOW_ANGLE,
    "low": CameraAnglePreset.LOW_ANGLE,
    "high_angle": CameraAnglePreset.HIGH_ANGLE,
    "high angle": CameraAnglePreset.HIGH_ANGLE,
    "high": CameraAnglePreset.HIGH_ANGLE,
    "over_the_shoulder": CameraAnglePreset.OVER_THE_SHOULDER,
    "over the shoulder": CameraAnglePreset.OVER_THE_SHOULDER,
    "ots": CameraAnglePreset.OVER_THE_SHOULDER,
    "dutch_tilt": CameraAnglePreset.DUTCH_TILT,
    "dutch tilt": CameraAnglePreset.DUTCH_TILT,
    "dutch": CameraAnglePreset.DUTCH_TILT,
    "canted": CameraAnglePreset.DUTCH_TILT,
    "overhead": CameraAnglePreset.OVERHEAD,
    "top_down": CameraAnglePreset.OVERHEAD,
    "top down": CameraAnglePreset.OVERHEAD,
    "aerial": CameraAnglePreset.OVERHEAD,
    "birds_eye": CameraAnglePreset.OVERHEAD,
    "bird's_eye": CameraAnglePreset.OVERHEAD,
    "worms_eye": CameraAnglePreset.WORMS_EYE,
    "worm's_eye": CameraAnglePreset.WORMS_EYE,
    "worms eye": CameraAnglePreset.WORMS_EYE,
    "ground_level": CameraAnglePreset.WORMS_EYE,
}
_CAMERA_MOVE_MAP: dict[str, CameraMove] = {
    "static": CameraMove.STATIC,
    "locked": CameraMove.STATIC,
    "locked_off": CameraMove.STATIC,
    "slow_push_in": CameraMove.SLOW_PUSH_IN,
    "push_in": CameraMove.SLOW_PUSH_IN,
    "zoom_in": CameraMove.SLOW_PUSH_IN,
    "crash_zoom_in": CameraMove.SLOW_PUSH_IN,
    "slow_pull_back": CameraMove.SLOW_PULL_BACK,
    "pull_back": CameraMove.SLOW_PULL_BACK,
    "zoom_out": CameraMove.SLOW_PULL_BACK,
    "pan_left": CameraMove.PAN_LEFT,
    "pan_right": CameraMove.PAN_RIGHT,
    "tilt_up": CameraMove.TILT_UP,
    "tilt_down": CameraMove.TILT_DOWN,
    "track_lateral": CameraMove.TRACK_LATERAL,
    "tracking": CameraMove.TRACK_LATERAL,
    "orbit": CameraMove.ORBIT,
    "handheld_subtle": CameraMove.HANDHELD_SUBTLE,
    "handheld": CameraMove.HANDHELD_SUBTLE,
    "crane_rise": CameraMove.CRANE_RISE,
    "crane_drop": CameraMove.CRANE_DROP,
}
_KINETIC_MOVES: frozenset[CameraMove] = frozenset(
    {
        CameraMove.ORBIT,
        CameraMove.TRACK_LATERAL,
        CameraMove.HANDHELD_SUBTLE,
        CameraMove.CRANE_RISE,
        CameraMove.CRANE_DROP,
    }
)
_MOUTH_HIDING_VISIBILITY: frozenset[FaceVisibilityMode] = frozenset(
    {
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
        FaceVisibilityMode.OBSCURED,
        FaceVisibilityMode.HANDS_DETAIL,
        FaceVisibilityMode.NONE,
    }
)
_BRACKET_TAG_RE = re.compile(r"\[[A-Z_]+(?::[^\]]*)?\]")
_PALETTE_MODE_CUES: dict[PaletteMode, str] = {
    PaletteMode.GRAY: "desaturated monochrome gray color grading",
    PaletteMode.BLUE: "cool blue color grading",
    PaletteMode.WARM: "warm amber-golden color grading",
    PaletteMode.MEMORY: "soft nostalgic memory color grading",
}


class PromptOverlay(StrictModel):
    """Typed overlay emitted by external hooks, Studio edits, or QC structural edits."""

    source: str
    priority: int = Field(default=PRIORITY_SECTION_ARC, ge=1, le=8)
    framing: Framing | None = None
    camera_angle: CameraAnglePreset | None = None
    camera_move: CameraMove | None = None
    face_visibility: FaceVisibilityMode | None = None
    mouth_state: MouthStateMode | None = None
    lighting_override: LightingPolarity | None = None
    lighting_note: str | None = None
    still_scene_append: str | None = None
    still_scene_replace: str | None = None
    motion_action_append: str | None = None
    motion_action_replace: str | None = None
    diegetic_text: str | None = None
    character_demeanor: str | None = None
    style_override: str | None = None
    preservation_clause: str | None = None
    negative_additions: list[str] = Field(default_factory=list)
    lyric_safe_motion: bool = False
    beat_rest_note: str | None = None


class ClampRecord(StrictModel):
    """Records when a Tier 0 Hard Constraint or budget tier drops/clamps an axis."""

    axis: str
    requested: str
    clamped_to: str
    constraint: Literal[
        "content_safety",
        "model_capabilities",
        "lipsync_framing_floor",
        "hands_detail_no_face_anchor",
        "hands_detail_static_camera",
        "hands_detail_mouth_none",
        "rear_crowd_requires_rear_singer",
        "inhabited_background_requires_open_non_lipsync_shot",
        "prompt_budget",
        "prompt_compacted",
    ]
    reason: str


class TraceEntry(StrictModel):
    """Resolution trace entry explaining which priority tier won an axis."""

    axis: str
    value: str
    source: str
    priority: int


class CharacterRenderInfo(StrictModel):
    """Resolved character identity and wardrobe snippet for rendering."""

    id: str
    name: str
    appearance: str = ""
    wardrobe: str = ""
    wardrobe_id: str = ""
    wardrobe_upper_body: str = ""
    accessories: list[str] = Field(default_factory=list)
    invariants: str = ""
    demeanor: str = ""
    scale_anchor: str = ""
    is_singer: bool = False


class PropRenderInfo(StrictModel):
    """Resolved prop snippet for rendering."""

    id: str
    name: str
    description: str = ""
    scale_anchor: str = ""
    condition_invariant: str = ""
    is_plural: bool = False
    state: str = ""


class ResolvedShotIntent(StrictModel):
    """Canonical resolved prompt specification shared by runner, Studio UI, linter, and audit."""

    shot_id: str
    shot_type: ShotType
    section: str = ""
    framing: Framing
    camera_angle: CameraAnglePreset = CameraAnglePreset.EYE_LEVEL
    camera_move: CameraMove = CameraMove.STATIC
    camera_side: str = ""
    look_direction: str = ""
    ots_shoulder: str = ""
    face_visibility: FaceVisibilityMode = FaceVisibilityMode.FRONTAL
    mouth_state: MouthStateMode = MouthStateMode.NONE
    lighting_polarity: LightingPolarity | None = None
    lighting_text: str = ""
    is_exterior: bool = False
    is_realistic_style: bool = True
    plate_attached: bool = False
    set_name: str = ""
    set_description: str = ""
    set_scale_bounds: str = ""
    monumental_scale: bool = False
    set_weather: SetWeather | None = None
    style: str = ""
    palette: str = ""
    palette_mode_cue: str = ""
    still_scene: str = ""
    motion_action: str = ""
    lyrics: str = ""
    diegetic_text: str | None = None
    atmosphere_cue: str = ""
    preservation_clause: str = ""
    beat_rest_note: str = ""
    identity_anchor_mode: IdentityAnchorMode = IdentityAnchorMode.MINIMAL
    characters: list[CharacterRenderInfo] = Field(default_factory=list)
    props: list[PropRenderInfo] = Field(default_factory=list)
    prop_focus: list[str] = Field(default_factory=list)
    active_rules: list[str] = Field(default_factory=list)
    negative_terms: list[str] = Field(default_factory=list)
    raw_still_override: str | None = None
    raw_motion_override: str | None = None
    previz_mapping: str = ""
    allow_cuts: bool = False
    lyric_safe_motion: bool = False
    somber_vocal_mood: bool = False
    vocal_dynamics: VocalDynamics | None = None
    shot_intensity: float = 0.5
    is_tight_insert: bool = False
    is_distant_subject: bool = False
    is_overhead_wide: bool = False
    background_crowd_receding: bool = False
    inhabited_background: bool = False
    mirror_reflection_view: str = ""
    composited_surface: Literal["screen", "mirror", "sign"] | None = None
    background_crowd_silhouetted: bool = False
    is_uninhabited_broll: bool = False
    is_face_obscured: bool = False
    drop_plate: bool = False
    plate_angle: PlateAngle | None = None
    unbind_props: list[str] = Field(default_factory=list)
    user_owned: bool = False
    still_matches_spec: bool = True
    motion_matches_spec: bool = True
    motion_facts: MotionFacts | None = None
    clamps: list[ClampRecord] = Field(default_factory=list)
    trace: list[TraceEntry] = Field(default_factory=list)


@dataclass
class ResolveContext:
    """Execution context supplied to ``resolve_shot_intent`` and overlay hooks."""

    capabilities: ProfileCapabilities | None = None
    dialect: PromptDialectSpec | None = None
    plate_attached: bool = False
    props_attached: bool = False
    reference_attached: bool = False
    pin_character_details: bool = False
    lipsync_widest_framing: Framing = Framing.MEDIUM_CLOSE
    extra_learned_rules: Sequence[str] = field(default_factory=tuple)
    suppressed_prop_ids: Sequence[str] = field(default_factory=tuple)
    pre_onset_silence_seconds: float | None = None
    sustained_vowel: bool | None = None
    content_safety_checker: Callable[[str], None] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


_SUSTAINED_VOWEL_MIN_OVERLAP_SECONDS = 0.5


def _subtract_mute_spans(
    spans: Sequence[tuple[float, float]],
    mutes: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Subtract muted intervals from ``spans``, returning remaining active sub-spans."""
    current = [(s, e) for s, e in spans if e > s]
    for ms, me in mutes:
        if me <= ms or not current:
            continue
        nxt: list[tuple[float, float]] = []
        for s, e in current:
            if me <= s or ms >= e:
                nxt.append((s, e))
            else:
                if s < ms:
                    nxt.append((s, ms))
                if me < e:
                    nxt.append((me, e))
        current = nxt
    return current


def _finite_spans(items: Sequence[Any]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for item in items:
        s, e = getattr(item, "start", None), getattr(item, "end", None)
        if s is not None and e is not None and math.isfinite(s) and math.isfinite(e) and e > s:
            out.append((float(s), float(e)))
    return out


def compute_pre_onset_silence_seconds(
    shot: Shot,
    analysis: Analysis | None,
) -> float | None:
    """Leading silence (seconds) from ``shot.audio_slice.start`` to first unmuted vocal onset."""
    if analysis is None:
        return None
    s_start, s_end = float(shot.audio_slice.start), float(shot.audio_slice.end)
    if not (math.isfinite(s_start) and math.isfinite(s_end) and s_end > s_start):
        return None
    sources: tuple[Sequence[Any], ...] = (
        analysis.vocal_windows or (),
        analysis.vocal_turns or (),
        (analysis.cut_features.word_spans if analysis.cut_features is not None else ()),
        analysis.lyric_lines or (),
    )
    raw_spans: list[tuple[float, float]] = []
    for src in sources:
        if raw_spans := _finite_spans(src):
            break
    if not raw_spans:
        return None
    in_slice = [
        (max(s_start, a), min(s_end, b)) for a, b in raw_spans if min(s_end, b) > max(s_start, a)
    ]
    mutes = _finite_spans(shot.audio_slice.mute_spans or ())
    unmuted = [(s, e) for s, e in _subtract_mute_spans(in_slice, mutes) if (e - s) >= 0.01]
    if not unmuted:
        return round(max(0.0, s_end - s_start), 3)
    return round(max(0.0, min(s for s, _ in unmuted) - s_start), 3)


def shot_overlaps_vocal_sustain(
    shot: Shot,
    analysis: Analysis | None,
    *,
    min_overlap_seconds: float = _SUSTAINED_VOWEL_MIN_OVERLAP_SECONDS,
) -> bool:
    """True when a held note in ``analysis.vocal_sustains`` overlaps ``shot`` meaningfully."""
    if (
        analysis is None
        or not analysis.vocal_sustains
        or isinstance(min_overlap_seconds, bool)
        or not math.isfinite(min_overlap_seconds)
        or min_overlap_seconds <= 0.0
    ):
        return False
    s_start, s_end = float(shot.start), float(shot.end)
    if not (math.isfinite(s_start) and math.isfinite(s_end) and s_end > s_start):
        return False
    spans = sorted(_finite_spans(analysis.vocal_sustains))
    if not spans:
        return False
    merged: list[tuple[float, float]] = [spans[0]]
    for a, b in spans[1:]:
        prev_a, prev_b = merged[-1]
        if a <= prev_b:
            merged[-1] = (prev_a, max(prev_b, b))
        else:
            merged.append((a, b))
    return any((min(s_end, b) - max(s_start, a)) >= min_overlap_seconds for a, b in merged)


class PromptOverlayHook(Protocol):
    """Extension hook allowing external layers to inject typed ``PromptOverlay`` objects."""

    def resolve_overlays(
        self,
        manifest: Manifest,
        shot: Shot,
        context: ResolveContext,
    ) -> Sequence[PromptOverlay]: ...


def parse_camera_angle_preset(raw: str | CameraAnglePreset | None) -> CameraAnglePreset | None:
    """Normalize a string or enum camera angle to ``CameraAnglePreset``."""
    if isinstance(raw, CameraAnglePreset):
        return raw
    if not raw:
        return None
    norm = raw.strip().lower().replace("-", "_")
    if norm in _CAMERA_ANGLE_MAP:
        return _CAMERA_ANGLE_MAP[norm]
    spaced = norm.replace("_", " ")
    for key, preset in sorted(_CAMERA_ANGLE_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
        key_spaced = key.replace("_", " ")
        if re.search(rf"\b{re.escape(key_spaced)}\b", spaced):
            return preset
    return None


_FACE_VISIBILITY_MAP: dict[str, FaceVisibilityMode] = {
    "frontal": FaceVisibilityMode.FRONTAL,
    "front": FaceVisibilityMode.FRONTAL,
    "face": FaceVisibilityMode.FRONTAL,
    "direct": FaceVisibilityMode.FRONTAL,
    "to_camera": FaceVisibilityMode.FRONTAL,
    "eye_contact": FaceVisibilityMode.FRONTAL,
    "three_quarter": FaceVisibilityMode.THREE_QUARTER,
    "three_quarters": FaceVisibilityMode.THREE_QUARTER,
    "3/4": FaceVisibilityMode.THREE_QUARTER,
    "3_4": FaceVisibilityMode.THREE_QUARTER,
    "profile": FaceVisibilityMode.PROFILE,
    "side_profile": FaceVisibilityMode.PROFILE,
    "side": FaceVisibilityMode.PROFILE,
    "in_profile": FaceVisibilityMode.PROFILE,
    "rear": FaceVisibilityMode.REAR,
    "back": FaceVisibilityMode.REAR,
    "from_behind": FaceVisibilityMode.REAR,
    "over_shoulder": FaceVisibilityMode.REAR,
    "over_the_shoulder": FaceVisibilityMode.REAR,
    "silhouette": FaceVisibilityMode.SILHOUETTE,
    "backlit": FaceVisibilityMode.SILHOUETTE,
    "backlit_silhouette": FaceVisibilityMode.SILHOUETTE,
    "obscured": FaceVisibilityMode.OBSCURED,
    "partially_obscured": FaceVisibilityMode.OBSCURED,
    "hidden": FaceVisibilityMode.OBSCURED,
    "shadowed": FaceVisibilityMode.OBSCURED,
    "veiled": FaceVisibilityMode.OBSCURED,
    "hands_detail": FaceVisibilityMode.HANDS_DETAIL,
    "hands_only": FaceVisibilityMode.HANDS_DETAIL,
    "hands": FaceVisibilityMode.HANDS_DETAIL,
    "macro_hands": FaceVisibilityMode.HANDS_DETAIL,
    "detail": FaceVisibilityMode.HANDS_DETAIL,
    "none": FaceVisibilityMode.NONE,
    "no_face": FaceVisibilityMode.NONE,
    "broll": FaceVisibilityMode.NONE,
    "empty": FaceVisibilityMode.NONE,
    "uninhabited": FaceVisibilityMode.NONE,
}


@dataclass(frozen=True, slots=True)
class CameraMoveMatch:
    """A detected camera-movement phrase span in prose."""

    start: int
    end: int
    move: CameraMove
    negated: bool = False


_ADV = r"(?:\b[a-z]{1,24}ly\s+)?"
_MOVE_ADV = r"(?:\b[a-z]{1,24}ly\s+)?(?:straight\s+)?"
_PAN_L = (
    r"(?:\b[a-z]{1,24}ly\s+)?(?:(?:hard|sharp|far|back|across|over)\s+)?"
    r"(?:(?:from\s+)?(?:the\s+)?right\s+to\s+(?:the\s+)?|to\s+(?:the\s+)?)?"
)
_PAN_R = (
    r"(?:\b[a-z]{1,24}ly\s+)?(?:(?:hard|sharp|far|back|across|over)\s+)?"
    r"(?:(?:from\s+)?(?:the\s+)?left\s+to\s+(?:the\s+)?|to\s+(?:the\s+)?)?"
)
_CRANE_ADV = r"(?:\b[a-z]{1,24}ly\s+)?(?:(?:straight|back)\s+)?"
_CAM_ADJ = (
    r"(?:slow|gentle|smooth|subtle|steady|elastic|brisk|firm|abrupt|sudden|rapid|fast|heavy|"
    r"wide|tight|low|high|dramatic|sweeping|lateral|vertical|horizontal|handheld|floating|"
    r"weightless|jerky|shaky|cinematic|intimate|slight|gradual|fluid|measured|rising|descending|"
    r"ascending|dropping|grounded|continuous|creeping|deliberate|atmospheric|unwanted|further|"
    r"additional|extra|more|visible|forward|backward|upward|downward|whip|swish|crash|hard|"
    r"sharp|far|quick|full|half|low[- ]angle|wide[- ]lens|360[- ]degree|360|degree)"
)
_CAM_TRAVEL_VERBS = (
    r"(?:tracks?|tracking|sweeps?|sweeping|glides?|gliding|drifts?|drifting|"
    r"moves?|moving|travels?|traveling)"
)
_CAMERA_MOVE_RE = re.compile(
    r"\b(?:"
    rf"(?P<slow_push_in>push(?:es|ing)?[- ]+{_MOVE_ADV}in(?:wards?)?|push_in|"
    rf"(?:dolly|dollies|dollying)[- ]+{_MOVE_ADV}(?:in(?:wards?)?|forwards?|push)|"
    rf"dolly_in|dolly_push|zoom(?:s|ing)?[- ]+{_MOVE_ADV}in|crash[- ]+zoom|"
    rf"(?:camera|lens)\s+{_ADV}{_CAM_TRAVEL_VERBS}\s+{_MOVE_ADV}(?:in(?:wards?)?|forwards?)|"
    r"forward[- ]+glide|creeping\s+forward)"
    rf"|(?P<slow_pull_back>pull(?:s|ing)?[- ]+{_MOVE_ADV}(?:back(?:wards?)?|away)|pull_back|"
    rf"(?:dolly|dollies|dollying)[- ]+{_MOVE_ADV}(?:out(?:wards?)?|back(?:wards?)?|away)|"
    rf"dolly_out|dolly_back|zoom(?:s|ing)?[- ]+{_MOVE_ADV}out|"
    rf"(?:camera|lens)\s+{_ADV}{_CAM_TRAVEL_VERBS}\s+{_MOVE_ADV}(?:out(?:wards?)?|back(?:wards?)?|away))"
    rf"|(?P<orbit>orbit(?:s|ing)?|arc(?:s|ing)?\s+around|"
    rf"(?:camera|lens)\s+{_ADV}(?:circles?|circling))"
    rf"|(?P<track_lateral>track(?:s|ing)?\s+{_ADV}(?:lateral(?:ly)?|shot|move|alongside|left|right)|"
    r"lateral[- ]+(?:camera[- ]+)?(?:track(?:ing)?|glide|move)|"
    rf"(?:dolly|dollies|dollying)[- ]+{_ADV}(?:left|right|shot|move|glide)|truck(?:ing)?|"
    rf"(?:camera|lens)\s+{_ADV}(?:{_CAM_TRAVEL_VERBS}|dolly|dollies|dollying|follows?|following|"
    rf"glide|drift)(?!\s+{_MOVE_ADV}(?:in(?:wards?)?|forwards?|push|out(?:wards?)?|"
    r"back(?:wards?)?|away|up(?:wards?)?|down(?:wards?)?)\b))"
    rf"|(?P<pan_left>pan(?:s|ning)?[- ]+{_PAN_L}left(?:wards?)?"
    r"(?!\s+to\s+(?:the\s+)?right(?:wards?)?\b)|pan_left)"
    rf"|(?P<pan_right>pan(?:s|ning)?[- ]+{_PAN_R}right(?:wards?)?"
    r"(?!\s+to\s+(?:the\s+)?left(?:wards?)?\b)|pan_right|"
    rf"(?:slow|whip|swish)[- ]+pan(?!\s+{_PAN_L}left(?:wards?)?\b)|"
    rf"(?:camera|lens)\s+{_ADV}pan(?:s|ning)?(?!\s+{_PAN_L}left(?:wards?)?\b))"
    rf"|(?P<tilt_up>tilt(?:s|ing)?[- ]+{_ADV}up(?:wards?)?|tilt_up)"
    rf"|(?P<tilt_down>tilt(?:s|ing)?[- ]+{_ADV}down(?:wards?)?|tilt_down)"
    r"|(?P<crane_drop>(?:descending|dropping|downward)\s+crane(?:\s+(?:shot|move))?|"
    rf"(?:(?:camera|lens)\s+{_ADV})?(?:cranes?|craning)[- ]+{_CRANE_ADV}(?:drop|down(?:wards?)?)|"
    rf"(?:camera|lens)\s+{_ADV}(?:descends?|descending|"
    rf"(?:moves?|moving|travels?|traveling)\s+{_CRANE_ADV}down(?:wards?)?)|crane_drop|jib[- ]+down)"
    r"|(?P<crane_rise>(?:rising|ascending|upward)\s+crane(?:\s+(?:shot|move))?|"
    rf"(?:(?:camera|lens)\s+{_ADV})?(?<!descending )(?<!dropping )(?<!downward )"
    rf"(?:cranes?|craning)[- ]+{_CRANE_ADV}(?:rise|up(?:wards?)?|shot|move)|"
    rf"(?:camera|lens)\s+{_ADV}(?:(?:cranes?|craning)(?!\s+{_CRANE_ADV}(?:drop|down(?:wards?)?)\b)|"
    rf"rises?|rising|(?:moves?|moving|travels?|traveling)\s+{_CRANE_ADV}up(?:wards?)?)|"
    r"crane_rise|jib[- ]+up)"
    r"|(?P<handheld_subtle>handheld|steadicam)"
    r"|(?P<static>locked(?:_off|[- ]off)|(?:static|stationary)\s+(?:camera|shot|frame|framing)|"
    r"tripod(?:_locked|[- ]locked)|still\s+camera|camera\s+still|no\s+camera\s+movement|"
    r"steady\s+camera|camera\s+(?:remains|stays|holds)\s+(?:still|steady|static|locked|stable))"
    r")\b",
    re.IGNORECASE,
)
_CAMERA_MOVE_GROUP_PRIORITY: dict[str, tuple[int, CameraMove]] = {
    "slow_push_in": (0, CameraMove.SLOW_PUSH_IN),
    "slow_pull_back": (1, CameraMove.SLOW_PULL_BACK),
    "orbit": (2, CameraMove.ORBIT),
    "track_lateral": (3, CameraMove.TRACK_LATERAL),
    "pan_left": (4, CameraMove.PAN_LEFT),
    "pan_right": (5, CameraMove.PAN_RIGHT),
    "tilt_up": (6, CameraMove.TILT_UP),
    "tilt_down": (7, CameraMove.TILT_DOWN),
    "crane_drop": (8, CameraMove.CRANE_DROP),
    "crane_rise": (9, CameraMove.CRANE_RISE),
    "handheld_subtle": (10, CameraMove.HANDHELD_SUBTLE),
    "static": (11, CameraMove.STATIC),
}
_CAM_MOVE_RANK = {move: rank for rank, move in _CAMERA_MOVE_GROUP_PRIORITY.values()}
_CAM_MOD_TOK = rf"(?:\b(?:{_CAM_ADJ}|[a-z]{{1,24}}ly),?\s+)"
_CAM_OPT_ITEM_PRE = (
    rf"(?:(?:a|an|the|any)\s+)?(?:(?:camera|lens)\s+{_CAM_MOD_TOK}{{0,2}}|"
    rf"{_CAM_MOD_TOK}{{0,2}}(?:(?:camera|lens)\s+)?)$"
)
_CAM_NEG_PREFIX_RE = re.compile(
    r"\b(?:no|without(?:\s+any)?|never|avoid(?:s|ing)?|do(?:es)?\s+not|do(?:n|esn)['\u2019]t)\s+"
    rf"(?:(?:tilting|panning|dollying|craning|tracking|zooming)(?:,\s*(?:(?:or|nor)\s+)?|\s+(?:or|nor)\s+)){{0,3}}{_CAM_OPT_ITEM_PRE}",
    re.I,
)
_CAM_NEG_LIST_SEP_RE = re.compile(
    rf"^\s*(?:,\s*(?:(?:or|nor)\s+)?|\s+(?:or|nor)\s+){_CAM_OPT_ITEM_PRE}", re.I
)
_CLAUSE_BREAK_WORDS = frozenset(
    {"as", "while", "when", "where", "and", "but", "then", "during", "through"}
)
_SCENIC_FACE_MODS = frozenset(
    {
        "cliff",
        "rock",
        "stone",
        "mountain",
        "glacier",
        "canyon",
        "ridge",
        "wall",
        "brick",
        "concrete",
        "glass",
        "tower",
        "building",
        "clock",
        "watch",
        "dial",
        "north",
        "south",
        "east",
        "west",
        "front",
        "outer",
        "sheer",
        "steep",
    }
)
_ANATOMY_WORDS = frozenset(
    {
        "head",
        "heads",
        "chin",
        "chins",
        "face",
        "faces",
        "jaw",
        "jaws",
        "neck",
        "necks",
        "shoulder",
        "shoulders",
        "brow",
        "brows",
        "gaze",
        "gazes",
        "eye",
        "eyes",
        "torso",
        "torsos",
        "posture",
        "postures",
    }
)
_CAM_ADJ_WORDS = frozenset(
    {
        "slow",
        "gentle",
        "smooth",
        "subtle",
        "steady",
        "elastic",
        "brisk",
        "firm",
        "abrupt",
        "sudden",
        "rapid",
        "fast",
        "heavy",
        "wide",
        "tight",
        "low",
        "high",
        "dramatic",
        "sweeping",
        "lateral",
        "vertical",
        "horizontal",
        "handheld",
        "floating",
        "weightless",
        "jerky",
        "shaky",
        "cinematic",
        "intimate",
        "slight",
        "gradual",
        "fluid",
        "measured",
        "rising",
        "descending",
        "ascending",
        "dropping",
        "grounded",
        "continuous",
        "creeping",
        "deliberate",
        "atmospheric",
        "unwanted",
        "further",
        "additional",
        "extra",
        "more",
        "visible",
        "forward",
        "backward",
        "upward",
        "downward",
        "whip",
        "swish",
        "crash",
        "hard",
        "sharp",
        "far",
        "quick",
        "full",
        "half",
        "low-angle",
        "wide-lens",
        "360-degree",
        "360",
        "degree",
        "angle",
        "lens",
    }
)
_POSSESSIVE_DET = frozenset({"his", "her", "their", "my", "our", "your", "its", "the", "a", "an"})
_SELF_PRONOUNS = frozenset({"him", "her", "them", "me", "us", "you"})


def _clause_before_words(text: str, start: int) -> list[str]:
    win = text[max(0, start - 80) : start]
    for sep in ".!?,;:\u2014\u2013()":
        idx = win.rfind(sep)
        if idx != -1:
            win = win[idx + 1 :]
    dash_idx = win.rfind(" - ")
    if dash_idx != -1:
        win = win[dash_idx + 3 :]
    raw_words = [w.strip(".,;:!?\"'()\u2018\u2019\u201c\u201d").lower() for w in win.split()]
    words = [w for w in raw_words if w]
    for i in range(len(words) - 1, -1, -1):
        if words[i] in _CLAUSE_BREAK_WORDS:
            return words[i + 1 :]
    return words


def _is_cam_mod_word(word: str) -> bool:
    return word in _CAM_ADJ_WORDS or (len(word) > 2 and word.endswith("ly") and word.isalpha())


def _is_cam_pre_mod_only(words: list[str]) -> bool:
    i = 0
    if i < len(words) and words[i] == "with":
        i += 1
    if i < len(words) and words[i] in ("a", "an", "the"):
        i += 1
    return all(_is_cam_mod_word(w) for w in words[i:])


def _ends_with_art_mod(words: list[str]) -> bool:
    for i in range(len(words) - 1, -1, -1):
        if words[i] in ("with", "a", "an", "the"):
            return all(_is_cam_mod_word(w) for w in words[i + 1 :])
        if not _is_cam_mod_word(words[i]):
            return False
    return False


def _has_anatomy_not_scenic(words: list[str]) -> bool:
    for idx, w in enumerate(words):
        if w in _ANATOMY_WORDS:
            if w in ("face", "faces") and idx > 0 and words[idx - 1] in _SCENIC_FACE_MODS:
                continue
            return True
    return False


def _is_non_camera_phrase(text: str, start: int, end: int, group: str) -> bool:
    """Filter obvious subject/object prose that shares words with camera moves."""
    span = text[start:end]
    before_words = _clause_before_words(text, start)
    span_words = [w.strip(".,;:!?").lower() for w in span.split() if w.strip(".,;:!?")]
    if group in ("tilt_up", "tilt_down"):
        if (before_words and before_words[-1] in ("camera", "lens")) or (
            len(before_words) >= 2
            and before_words[-2] in ("camera", "lens")
            and before_words[-1].endswith("ly")
        ):
            return False
        after_words = [
            w.strip(".,;:!?\"'()\u2018\u2019\u201c\u201d").lower()
            for w in text[end : end + 48].split()[:5]
            if w.strip(".,;:!?\"'()\u2018\u2019\u201c\u201d")
        ]
        if after_words:
            pos = 1 if after_words[0] == "of" else 0
            if pos < len(after_words) and (
                after_words[pos] in _POSSESSIVE_DET or after_words[pos].endswith(("'s", "\u2019s"))
            ):
                pos += 1
            for cand in (pos, pos + 1):
                if cand < len(after_words) and after_words[cand] in _ANATOMY_WORDS:
                    is_scenic = (
                        after_words[cand] in ("face", "faces")
                        and cand > 0
                        and after_words[cand - 1] in _SCENIC_FACE_MODS
                    )
                    followed_by_of = cand + 1 < len(after_words) and after_words[cand + 1] == "of"
                    if not is_scenic and not followed_by_of:
                        return True
        return _has_anatomy_not_scenic(before_words)
    if any(w in ("camera", "lens") for w in (*before_words, *span_words)):
        return False
    if (
        group in ("slow_push_in", "slow_pull_back")
        and "-" not in span
        and span.lower().startswith(("push", "pull"))
    ):
        after_words = [
            w.strip(".,;:!?\"'()").lower()
            for w in text[end : end + 56].split()[:4]
            if w.strip(".,;:!?\"'()")
        ]
        if len(after_words) >= 2:
            if (
                after_words[0] in _POSSESSIVE_DET
                and after_words[1] not in ("camera", "lens", "frame", "shot")
                and after_words[1][:1].isalpha()
            ):
                return True
            if after_words[0] == "from" and (
                after_words[1] in _SELF_PRONOUNS
                or (
                    len(after_words) >= 3
                    and (after_words[1], after_words[2]) in (("each", "other"), ("one", "another"))
                )
                or (
                    after_words[1] in ("his", "her", "their", "my", "our", "your")
                    and len(after_words) >= 3
                )
            ):
                return True
        verb = span_words[0] if span_words else ""
        return bool(
            verb in ("pushes", "pulls", "push", "pull")
            and before_words
            and not _is_cam_pre_mod_only(before_words)
            and not (verb in ("push", "pull") and _ends_with_art_mod(before_words))
        )
    if (group == "orbit" and span.strip().lower() == "orbit") or (
        group == "pan_left" and span.lower().startswith("pan ")
    ):
        return bool(before_words and not _is_cam_pre_mod_only(before_words))
    return False


def find_camera_move_matches(
    text: str, *, include_static: bool = False, include_negated: bool = False
) -> list[CameraMoveMatch]:
    """Single shared camera-phrase detector used by resolver, renderer, and planner."""
    if not text:
        return []
    matches: list[CameraMoveMatch] = []
    prev_neg, prev_end = False, -1
    for m in _CAMERA_MOVE_RE.finditer(text):
        if (group := m.lastgroup) is None:
            continue
        move = _CAMERA_MOVE_GROUP_PRIORITY[group][1]
        if (move is CameraMove.STATIC and not include_static) or _is_non_camera_phrase(
            text, m.start(), m.end(), group
        ):
            prev_neg = False
            continue
        is_neg = move is not CameraMove.STATIC and (
            bool(_CAM_NEG_PREFIX_RE.search(text[max(0, m.start() - 72) : m.start()]))
            or (
                prev_neg
                and prev_end >= 0
                and bool(_CAM_NEG_LIST_SEP_RE.match(text[prev_end : m.start()]))
            )
        )
        prev_neg, prev_end = is_neg, m.end()
        if not (is_neg and not include_negated):
            matches.append(CameraMoveMatch(start=m.start(), end=m.end(), move=move, negated=is_neg))
    return matches


def parse_camera_move(raw: str | CameraMove | None) -> CameraMove | None:
    """Normalize a string or enum camera move to ``CameraMove`` using shared phrase matching."""
    if isinstance(raw, CameraMove):
        return raw
    if not raw:
        return None
    norm = raw.strip().lower().replace("-", "_")
    if norm in _CAMERA_MOVE_MAP:
        return _CAMERA_MOVE_MAP[norm]
    matches = find_camera_move_matches(raw, include_static=True, include_negated=False)
    return min(matches, key=lambda m: _CAM_MOVE_RANK[m.move]).move if matches else None


def parse_face_visibility(raw: str | FaceVisibilityMode | None) -> FaceVisibilityMode | None:
    """Normalize a string or enum face visibility value to ``FaceVisibilityMode``."""
    if isinstance(raw, FaceVisibilityMode):
        return raw
    if not raw:
        return None
    norm = "_".join(raw.strip().lower().replace("-", " ").split())
    if norm in _FACE_VISIBILITY_MAP:
        return _FACE_VISIBILITY_MAP[norm]
    try:
        return FaceVisibilityMode(norm)
    except ValueError:
        return None


def _infer_is_exterior(set_design: SetDesign | None) -> bool:
    if set_design is None:
        return False
    if set_design.is_exterior is not None:
        return set_design.is_exterior
    return bool(_EXTERIOR_SET_RE.search(f"{set_design.name} {set_design.description}"))


_CROWD_HUMAN_NOUNS = (
    r"crowds?|audiences?|spectators?|onlookers?|bystanders?|commuters?|marchers?|"
    r"passersby|pedestrians?|dancers?|patrons?|shoppers?|villagers?|congregations?|"
    r"workers?|neighbors?|extras|background\s+(?:figures?|people)"
)
_CROWD_GAP_BLOCK = (
    r"(?!(?:performers?|singers?|vocalists?|leads?|musicians?|frontm[ae]n|"
    r"facing|before|watching|addressing)\b)"
)
_CROWD_LANDMARK_PREP_BLOCK = (
    r"(?!(?:beneath|under|past|beside|near|below|above|beyond|toward|towards|"
    r"against|through|across|along|a|an)\b)"
)
_SILHOUETTE_ADJECTIVES = (
    r"background|distant|anonymous|dark|backlit|shadowed|faceless|blurred|cropped|receding|human"
)
_CROWD_SILHOUETTE_CUE_RE = re.compile(
    r"\b(?:"
    rf"(?:silhouett(?:ed|ing)|backlit|shadowed|faceless)\s+"
    rf"(?:{_CROWD_GAP_BLOCK}[\w-]+\s+){{0,3}}"
    rf"(?:{_CROWD_HUMAN_NOUNS}|figures|people|silhouettes)"
    rf"|(?:{_CROWD_HUMAN_NOUNS})\s+(?:{_CROWD_LANDMARK_PREP_BLOCK}[\w'-]+\s+){{0,6}}"
    r"(?:silhouettes?|silhouetted|backlit|shadowed|faceless)"
    rf"|(?:background|distant|anonymous|dark)\s+(?:(?:{_SILHOUETTE_ADJECTIVES})\s+){{0,2}}silhouettes"
    rf"|silhouettes?\s+of\s+(?:{_CROWD_GAP_BLOCK}[\w-]+\s+){{0,3}}"
    rf"(?:{_CROWD_HUMAN_NOUNS}|figures|people)"
    r"|(?:rows|sea|band|column|wall|ring|group)\s+of\s+(?:[\w-]+\s+){0,3}silhouettes?"
    r")\b",
    re.IGNORECASE,
)
_SILHOUETTE_NEG_WORDS = frozenset(
    {
        "no", "not", "never", "avoid", "avoiding", "avoids", "without", "forbid", "forbids",
        "forbidden", "don't", "doesn't", "dont", "doesnt", "cannot", "can't", "cant", "neither",
        "nor",
    }
)  # fmt: skip
_SILHOUETTE_POST_NEG_WORDS = frozenset(
    {
        "not", "never", "forbidden", "prohibited", "disallowed", "avoided", "banned", "cannot",
        "can't", "cant", "aren't", "arent", "isn't", "isnt", "mustn't", "mustnt", "shouldn't",
        "shouldnt",
    }
)  # fmt: skip
_FACELESS_NEG_OBJECTS = frozenset(
    {
        "face", "faces", "facial", "feature", "features", "expression", "expressions",
        "identity", "identities", "detail", "details",
    }
)  # fmt: skip

_BROLL_PERSON_NOUNS = (
    r"people|persons?|humans?|men|man|women|woman|boy|boys|girl|girls|child|children|kids?|"
    r"teens?|teenagers?|elders?|couples?|lovers?|friends?|strangers?|"
    r"crowds?|audiences?|spectators?|onlookers?|bystanders?|commuters?|marchers?|walkers?|"
    r"runners?|joggers?|cyclists?|skaters?|skateboarders?|riders?|drivers?|passengers?|"
    r"pedestrians?|passersby|tourists?|shoppers?|patrons?|guests?|vendors?|villagers?|"
    r"neighbors?|workers?|students?|protesters?|demonstrators?|worshippers?|congregations?|"
    r"extras|performers?|singers?|vocalists?|musicians?|dancers?|partygoers?|clubgoers?|"
    r"rappers?|djs?|drummers?|guitarists?|violinists?|pianists?|bassists?|cellists?|"
    r"saxophonists?|trumpeters?|actors?|bartenders?|waiters?|waitress(?:es)?|baristas?|"
    r"chefs?|guards?|officers?|soldiers?|choir|troupe|ensemble|bandmates?"
)
_EMPTY_OF_PEOPLE_NOUNS = (
    rf"{_BROLL_PERSON_NOUNS}|figures?|silhouettes?|hands?|faces?|footsteps?|footprints?"
)
_EMPTY_OF_PEOPLE_RE = re.compile(
    r"\b(?:"
    r"(?:no|without|zero|free\s+of|empty\s+of|devoid\s+of|bereft\s+of|clear\s+of)\s+"
    r"(?:(?:any|visible|living|human|other)\s+){0,2}"
    rf"(?:{_EMPTY_OF_PEOPLE_NOUNS})"
    rf"(?:(?:,\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+)"
    rf"(?:(?:any|visible|living|human|other)\s+){{0,2}}(?:{_EMPTY_OF_PEOPLE_NOUNS}))*"
    r"|uninhabited|unpopulated|nobody|no\s+one"
    r")\b",
    re.IGNORECASE,
)
_ANIMATE_MOTION_VERBS = (
    r"mov(?:e|es|ing)|walk(?:s|ing)?|danc(?:e|es|ing)|stand(?:s|ing)?|sway(?:s|ing)?|"
    r"pass(?:es|ing)?|lean(?:s|ing)?|wait(?:s|ing)?|paus(?:e|es|ing)|step(?:s|ping)?|"
    r"strid(?:e|es|ing)|gather(?:s|ed|ing)?|watch(?:es|ing)?|run(?:s|ning)?|sit(?:s|ting)?"
)
# Legacy prose fallback used only when ShotSpec.contains_people, ShotSpec.is_uninhabited,
# and current motion_facts.people_visible are all unset. Polysemous bare nouns that routinely
# name objects/landscapes (face, head, body, mouth, shoulder, leg, foot, palm, singular boot,
# bare silhouette/figure) require human/animate context instead of a 258-word homonym blacklist.
_INHABITED_BROLL_RE = re.compile(
    r"\b(?:"
    rf"{_BROLL_PERSON_NOUNS}|"
    r"(?:cheering|screaming|adoring|concert|rowdy|ecstatic|enthusiastic)\s+fans|"
    r"(?:silhouett(?:ed|ing)|human|shadowy|lone|distant|dark)\s+"
    rf"(?:(?:{_SILHOUETTE_ADJECTIVES})\s+){{0,2}}(?:figures?|silhouettes?|torso|bod(?:y|ies))|"
    rf"(?:silhouettes?|figures?)\s+(?:{_ANIMATE_MOTION_VERBS})|"
    r"backs?\s+(?:turned\s+)?to\s+(?:the\s+)?camera|"
    r"(?:seen|viewed|shot|filmed|framed)\s+from\s+behind|"
    r"(?:his|her|their|human|person['\u2019]s|singer['\u2019]s|performer['\u2019]s)\s+"
    r"(?:faces?|heads?|bod(?:y|ies)|mouths?|shoulders?|legs?|feet|foot|palms?|necks?)|"
    r"bare\s+feet|"
    r"hands?|fingers?|fingertips?|knuckles?|thumbs?|wrists?|forearms?|"
    r"eyes?|lips?|cheeks?|chins?|jaws?|torsos?|knees?|ankles?|"
    r"footsteps?|boots|shoes?|oxfords?|sneakers?|heels?|"
    r"trousers?|pants?|jeans?"
    r")\b",
    re.IGNORECASE,
)


def _split_clauses_plain(text: str) -> list[str]:
    """Split text on sentence and semicolon boundaries without adding regexes."""
    out: list[str] = []
    cur: list[str] = []
    for ch in text:
        if ch in ".!?;\n":
            seg = "".join(cur).strip()
            if seg:
                out.append(seg)
            cur = []
        else:
            cur.append(ch)
    seg = "".join(cur).strip()
    if seg:
        out.append(seg)
    return out


def _is_negated_crowd_silhouette(clause: str, match_start: int, match_end: int) -> bool:
    """True when a negation governs the crowd-silhouette cue rather than describing facelessness."""
    sub_start = clause.rfind(",", 0, match_start)
    prefix = clause[sub_start + 1 : match_end].lower().replace("\u2019", "'")
    pre_tokens = [
        tok for raw in prefix.split() if (tok := raw.strip(".,;:!?\"'()\u2018\u201c\u201d"))
    ]
    for idx, tok in enumerate(pre_tokens):
        if tok not in _SILHOUETTE_NEG_WORDS:
            continue
        if tok in ("no", "without") and any(
            nxt in _FACELESS_NEG_OBJECTS for nxt in pre_tokens[idx + 1 : idx + 4]
        ):
            continue
        return True
    sub_end = clause.find(",", match_end)
    suffix = (
        (clause[match_end:] if sub_end == -1 else clause[match_end:sub_end])
        .lower()
        .replace("\u2019", "'")
    )
    post_tokens = [
        tok for raw in suffix.split() if (tok := raw.strip(".,;:!?\"'()\u2018\u201c\u201d"))
    ]
    for idx, tok in enumerate(post_tokens[:5]):
        if tok not in _SILHOUETTE_POST_NEG_WORDS:
            continue
        if tok in ("not", "never") and any(
            nxt in _FACELESS_NEG_OBJECTS for nxt in post_tokens[idx + 1 : idx + 4]
        ):
            continue
        return True
    return False


def _infer_background_crowd_silhouetted(
    face_visibility: FaceVisibilityMode,
    still_scene: str,
    rules: Sequence[str],
) -> bool:
    """True when silhouette visibility or unnegated scene/rule cues call for silhouetted crowds."""
    if face_visibility is FaceVisibilityMode.SILHOUETTE:
        return True
    for raw in (still_scene, *rules):
        if not raw or not raw.strip():
            continue
        for clause in _split_clauses_plain(raw):
            for match in _CROWD_SILHOUETTE_CUE_RE.finditer(clause):
                if not _is_negated_crowd_silhouette(clause, match.start(), match.end()):
                    return True
    return False


def has_empty_of_people_phrase(text: str) -> bool:
    """True when ``text`` already explicitly states that the scene has no people."""
    return bool(text and _EMPTY_OF_PEOPLE_RE.search(text))


def resolve_inhabited_background(
    shot_type: ShotType,
    framing: Framing,
    face_visibility: FaceVisibilityMode,
    *,
    spec_flag: bool | None,
    set_flag: bool | None,
    is_uninhabited_broll: bool = False,
    is_tight_insert: bool = False,
    is_ots: bool = False,
    camera_angle: CameraAnglePreset | None = None,
    background_crowd_receding: bool = False,
    expected_extra_faces: bool | None = None,
    is_mix_mode: bool = False,
) -> bool:
    """Resolve whether soft-focus anonymous background extras belong in the depth plane.

    Precedence: explicit ``ShotSpec.inhabited_background`` overrides
    ``SetDesign.inhabited_background``. Automatically suppressed on Mix Mode, lip-sync,
    close-ups/tight inserts, hands-detail, uninhabited B-roll, OTS framing, receding rear
    crowds, and explicit ``expected_extra_faces=False``.
    """
    if is_mix_mode:
        return False
    wants = spec_flag if spec_flag is not None else bool(set_flag)
    if not wants:
        return False
    if expected_extra_faces is False:
        return False
    if shot_type is ShotType.LIPSYNC:
        return False
    if framing is Framing.CLOSE_UP or is_tight_insert:
        return False
    if face_visibility is FaceVisibilityMode.HANDS_DETAIL:
        return False
    if is_uninhabited_broll:
        return False
    if is_ots or camera_angle is CameraAnglePreset.OVER_THE_SHOULDER:
        return False
    return not background_crowd_receding


def _infer_is_uninhabited_broll(
    shot: Shot,
    spec: ShotSpec,
    characters: Sequence[CharacterRenderInfo],
    face_visibility: FaceVisibilityMode,
    still_scene: str,
    atmosphere_cue: str,
    *,
    still_matches_spec: bool = True,
    motion_facts: MotionFacts | None = None,
    declared_prop_names: Sequence[str] = (),
    inhabited_background_requested: bool = False,
) -> bool:
    """Compute once whether a B-roll shot is uninhabited (shared by pos & neg renderers).

    ``declared_prop_names`` (the shot's bound bible props) are masked before the legacy prose
    scan, so a prop named with a body-part word ("Carved Hand Drum", "Hand Mirror") never
    reads as a person in frame.
    """
    if (
        shot.type is not ShotType.BROLL
        or bool(characters)
        or face_visibility is not FaceVisibilityMode.NONE
    ):
        return False
    if still_matches_spec:
        if spec.contains_people is not None:
            return not bool(spec.contains_people)
        if spec.is_uninhabited is not None:
            return bool(spec.is_uninhabited)
    facts = (
        motion_facts
        if motion_facts is not None
        else current_motion_facts(spec, still_scene=still_scene)
    )
    if facts is not None and facts.people_visible is not None:
        return not bool(facts.people_visible)
    # A set/shot-level inhabited default only applies once no typed people fact says otherwise.
    if still_matches_spec and inhabited_background_requested:
        return False
    combined = " ".join(p for p in (still_scene, atmosphere_cue) if p and p.strip())
    if not combined:
        return True
    # Strip explicit empty-of-people phrases first so "no people" never inverts the result.
    masked = _EMPTY_OF_PEOPLE_RE.sub(" ", combined)
    prop_names = {name.strip() for name in declared_prop_names if name and name.strip()}
    for prop_name in sorted(prop_names, key=len, reverse=True):
        masked = re.sub(rf"(?<!\w){re.escape(prop_name)}(?!\w)", " ", masked, flags=re.IGNORECASE)
    from mvdirector.planning.prompts import strip_inanimate_body_part_compounds

    masked = strip_inanimate_body_part_compounds(masked)
    return not bool(_INHABITED_BROLL_RE.search(masked))


def _infer_face_visibility_from_text(
    shot: Shot, *, still_text: str | None = None
) -> FaceVisibilityMode:
    if not shot.type.shows_singer:
        return FaceVisibilityMode.NONE
    raw = (
        still_text
        if still_text is not None
        else (shot.still.prompt_override or shot.still_prompt or "")
    )
    from mvdirector.planning.prompts import (
        is_hands_detail_prompt,
        is_rear_view_prompt,
        is_silhouette_prompt,
    )

    if is_rear_view_prompt(raw):
        return FaceVisibilityMode.REAR
    if is_silhouette_prompt(raw):
        return FaceVisibilityMode.SILHOUETTE
    if is_hands_detail_prompt(raw):
        return FaceVisibilityMode.HANDS_DETAIL
    text = raw.lower()
    if "side profile" in text or "in profile" in text:
        return FaceVisibilityMode.PROFILE
    if "three-quarter" in text or "3/4" in text:
        return FaceVisibilityMode.THREE_QUARTER
    return FaceVisibilityMode.FRONTAL


def _infer_camera_move_from_text_optional(
    shot: Shot, *, motion_text: str | None = None
) -> CameraMove | None:
    """Return an explicit ``CameraMove`` cue found in legacy motion text, or ``None``."""
    text = motion_text if motion_text is not None else (shot.motion_prompt or "")
    matches = find_camera_move_matches(text, include_static=True, include_negated=False)
    if not matches:
        return None
    if any(m.move is CameraMove.STATIC for m in matches):
        return CameraMove.STATIC
    priority = {move: rank for rank, move in _CAMERA_MOVE_GROUP_PRIORITY.values()}
    return min(matches, key=lambda m: priority[m.move]).move


def _infer_camera_move_from_text(shot: Shot) -> CameraMove:
    return _infer_camera_move_from_text_optional(shot) or CameraMove.STATIC


def filter_lighting_for_set(
    lighting: str,
    set_name: str = "",
    set_description: str = "",
    *,
    is_exterior: bool | None = None,
) -> str:
    """Strip indoor lighting fixtures from exterior set lighting unless the set names them."""
    raw = (lighting or "").strip()
    if not raw:
        return ""
    set_text = f"{set_name} {set_description}".strip()
    exterior = is_exterior if is_exterior is not None else bool(_EXTERIOR_SET_RE.search(set_text))
    if not exterior or not _INDOOR_LIGHTING_RE.search(raw):
        return raw

    set_low = set_text.lower()

    def _has_unrequested_indoor(clause: str) -> bool:
        for match in _INDOOR_LIGHTING_RE.finditer(clause):
            fixture = match.group(0).lower()
            if fixture not in set_low:
                return True
        return False

    kept_sentences: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", raw):
        s_clean = sentence.strip()
        if not s_clean:
            continue
        if not _has_unrequested_indoor(s_clean):
            kept_sentences.append(s_clean)
            continue
        # Filter comma-separated phrases inside the sentence while keeping outdoor clauses.
        had_period = s_clean.endswith(".")
        body = s_clean[:-1] if had_period else s_clean
        parts = [p.strip() for p in body.split(",") if p.strip()]
        kept_parts: list[str] = []
        for part in parts:
            sub = re.sub(r"^(?:and|with)\s+", "", part, flags=re.IGNORECASE).strip()
            if sub and not _has_unrequested_indoor(sub):
                kept_parts.append(part)
        if kept_parts:
            rebuilt = ", ".join(kept_parts)
            rebuilt = re.sub(r"^(?:and|with)\s+", "", rebuilt, flags=re.IGNORECASE).strip()
            if rebuilt and rebuilt[0].islower() and s_clean[0].isupper():
                rebuilt = rebuilt[0].upper() + rebuilt[1:]
            if had_period and not rebuilt.endswith("."):
                rebuilt += "."
            kept_sentences.append(rebuilt)
    return " ".join(kept_sentences).strip()


def _resolve_lighting(
    manifest: Manifest,
    set_design: SetDesign | None,
    *,
    is_exterior: bool,
    override_polarity: LightingPolarity | None,
    override_note: str | None,
) -> tuple[LightingPolarity | None, str, str, int]:
    """Resolve lighting with exterior isolation (outdoor sets never inherit indoor fixtures)."""
    if override_note:
        return override_polarity, override_note.strip(), "overlay_lighting", PRIORITY_SHOT_SPEC
    if override_polarity is not None:
        return (
            override_polarity,
            override_polarity.value.replace("_", " "),
            "shot_spec_lighting",
            PRIORITY_SHOT_SPEC,
        )
    if set_design is not None and (set_design.lighting or set_design.lighting_polarity is not None):
        text = set_design.lighting.strip()
        if not text and set_design.lighting_polarity is not None:
            text = set_design.lighting_polarity.value.replace("_", " ")
        return set_design.lighting_polarity, text, "set_design", PRIORITY_SET

    bible_lighting = (manifest.visual_bible.lighting or "").strip()
    bible_polarity = manifest.visual_bible.lighting_polarity
    if is_exterior and bible_lighting and _INDOOR_LIGHTING_RE.search(bible_lighting):
        set_name = set_design.name if set_design else ""
        set_desc = set_design.description if set_design else ""
        filtered = filter_lighting_for_set(bible_lighting, set_name, set_desc, is_exterior=True)
        if filtered:
            return bible_polarity, filtered, "exterior_guard", PRIORITY_SET
        # Never leak indoor chandelier/candle/lamp lighting onto an exterior set.
        set_text = f"{set_name} {set_desc}"
        if _NIGHT_HINT_RE.search(set_text) or _NIGHT_HINT_RE.search(bible_lighting):
            return (
                LightingPolarity.MOONLIT_NIGHT,
                "crisp ambient night skylight across the open exterior",
                "exterior_guard",
                PRIORITY_SET,
            )
        return (
            LightingPolarity.NATURAL_DAYLIGHT,
            "natural open-sky daylight matching the exterior location",
            "exterior_guard",
            PRIORITY_SET,
        )
    return bible_polarity, bible_lighting, "visual_bible", PRIORITY_PROJECT_RULE


def _section_scoped_rules(manifest: Manifest, shot: Shot) -> list[str]:
    """Collect ONLY rules scoped to the current shot's section (preventing cross-section leaks)."""
    sec = (shot.section or "").strip().lower()
    if not sec or not manifest.visual_bible.section_rules:
        return []
    matched: list[str] = []
    for key, rules in manifest.visual_bible.section_rules.items():
        k = key.strip().lower()
        if k and (k == sec or k in sec or sec in k):
            for rule in rules:
                clean = sanitize_prompt_text(rule, max_chars=200)
                if clean and clean not in matched:
                    matched.append(clean)
    return matched


# Intentionally compact legacy fallback used only when typed `is_realistic_style` is None.
# Callers should pass typed `VisualBible.is_realistic_style` rather than growing word lists.
_LEGACY_STYLIZED_MARKERS: tuple[str, ...] = (
    "anime",
    "cel animation",
    "2d animation",
    "hand-painted",
    "cartoon",
    "stop-motion",
    "claymation",
    "puppet",
    "pixel art",
    "watercolor",
    "comic book",
    "manga",
    "3d render",
    "stylized illustration",
)


def is_realistic_visual_style(
    *texts: str | None,
    is_realistic_style: bool | None = None,
) -> bool:
    """Return True when a visual style is realistic/photographic rather than stylized.

    Typed-first: when ``is_realistic_style`` is explicitly provided (``True`` or ``False``),
    it always takes precedence over free-text style prose. Only when ``is_realistic_style``
    is ``None`` (legacy manifests or pre-plan inputs without a typed flag) does this fall back
    to the compact legacy substring check over ``texts``.
    """
    if is_realistic_style is not None:
        return bool(is_realistic_style)
    combined = " ".join(
        " ".join(t.split()) for t in texts if isinstance(t, str) and t.strip()
    ).lower()
    if not combined:
        return True
    return not any(_has_unnegated_marker(combined, marker) for marker in _LEGACY_STYLIZED_MARKERS)


# Closed-class negation words: "no anime", "avoid cartoon", "without claymation", "non-anime".
_STYLE_NEGATION_WORDS = frozenset({"no", "not", "non", "never", "without", "avoid", "avoiding"})
_STYLE_NEGATION_WINDOW = 4


def _has_unnegated_marker(text: str, marker: str) -> bool:
    """True when ``marker`` occurs in ``text`` at least once without a preceding negation."""
    start = text.find(marker)
    while start != -1:
        head = text[:start]
        clause = head
        for boundary in ",;.!?":
            clause = clause.rsplit(boundary, 1)[-1]
        words = clause.replace("-", " ").split()[-_STYLE_NEGATION_WINDOW:]
        if not any(w in _STYLE_NEGATION_WORDS for w in words):
            return True
        start = text.find(marker, start + len(marker))
    return False


def is_manifest_realistic_style(manifest: Manifest) -> bool:
    """Return True when ``manifest`` uses a realistic/photographic visual style."""
    bible = manifest.visual_bible
    return is_realistic_visual_style(
        bible.style,
        is_realistic_style=bible.is_realistic_style,
    )


def _infer_is_realistic(manifest: Manifest) -> bool:
    return is_manifest_realistic_style(manifest)


STILL_SCENE_MAX_CHARS = 480
MOTION_ACTION_MAX_CHARS = 360
_OVERLAY_APPEND_MAX_CHARS = 240


def _merge_prose(base: str, append: str | None, max_chars: int = STILL_SCENE_MAX_CHARS) -> str:
    clean_add = bound_prose(append or "", _OVERLAY_APPEND_MAX_CHARS)
    clean_base = sanitize_prompt_text(base or "", max_chars=0)
    if not clean_add:
        return bound_prose(clean_base, max_chars)
    if clean_add.lower() in clean_base.lower():
        return bound_prose(clean_base, max_chars)
    if not clean_base:
        return bound_prose(clean_add, max_chars)
    # Reserve room for the overlay so the final bound never silently drops appended overlays.
    clean_base = bound_prose(clean_base, max(max_chars - len(clean_add) - 2, 0))
    if not clean_base:
        return bound_prose(clean_add, max_chars)
    sep = " " if clean_base.endswith((".", "!", "?")) else ". "
    return f"{clean_base}{sep}{clean_add}"


def _filter_invariants_for_framing(invariants: str, framing: Framing) -> str:
    clean = invariants.strip()
    if not clean:
        return ""
    if framing not in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
        return clean
    from mvdirector.planning.prompts import scrub_lower_body_wardrobe

    return scrub_lower_body_wardrobe(
        clean, include_waist=(framing is Framing.CLOSE_UP), allow_empty=True
    )


_CHAR_PAREN_GLOSS_RE = re.compile(r"\s*\([^)]*\)")


def _clean_character_name(raw: str, fallback: str) -> str:
    cleaned = _CHAR_PAREN_GLOSS_RE.sub("", raw or "").strip()
    if "," in cleaned:
        cleaned = cleaned.split(",", 1)[0].strip()
    return cleaned or fallback


def _plain_alnum_tokens(text: str) -> tuple[str, ...]:
    folded = ascii_fold(text.replace("'s", " ").replace("\u2019s", " ")).casefold()
    return tuple("".join(ch if ch.isalnum() else " " for ch in folded).split())


def _contains_token_seq(haystack: tuple[str, ...], needle: tuple[str, ...]) -> bool:
    n = len(needle)
    if n == 0 or n > len(haystack):
        return False
    return any(haystack[i : i + n] == needle for i in range(len(haystack) - n + 1))


def _raw_alnum_tokens(text: str) -> tuple[str, ...]:
    """Like ``_plain_alnum_tokens`` but keeps letter case, so proper names can be told apart."""
    folded = ascii_fold(text.replace("'s", " ").replace("\u2019s", " "))
    return tuple("".join(ch if ch.isalnum() else " " for ch in folded).split())


def _contains_name_seq(raw: tuple[str, ...], needle: tuple[str, ...]) -> bool:
    """Match a casefolded name ``needle`` only where the source spells it capitalized.

    A declared character name that is also an ordinary word ("Will", "Rose", "Hope") must not
    strip a clause that uses the lowercase word ("eyes that will not look away", "rose petals").
    """
    n = len(needle)
    if n == 0 or n > len(raw):
        return False
    folded = tuple(t.casefold() for t in raw)
    return any(
        folded[i : i + n] == needle and raw[i][:1].isupper() for i in range(len(raw) - n + 1)
    )


def _strip_uncast_close_up_characters(
    still_text: str,
    manifest: Manifest,
    shot: Shot,
    *,
    framing: Framing,
    camera_angle: CameraAnglePreset,
    spec: ShotSpec | None,
) -> str:
    """Drop clauses naming uncast ``manifest.characters`` on solo ``close_up`` stills.

    Uses only declared roster names and role aliases (zero regexes or English crowd-noun lists).
    Skips multi-character shots, OTS framing, and shots opting into ``expected_extra_faces`` or
    ``background_crowd_receding``.
    """
    if (
        not still_text
        or not shot.type.shows_singer
        or framing is not Framing.CLOSE_UP
        or len(manifest.characters) < 2
        or shot.ots_shoulder
        or camera_angle is CameraAnglePreset.OVER_THE_SHOULDER
        or (
            spec is not None
            and (spec.expected_extra_faces is True or spec.background_crowd_receding)
        )
    ):
        return still_text
    visible = manifest.visible_characters(shot)
    if len(visible) != 1 or not visible[0][0]:
        return still_text
    active_cid, active_char, _ = visible[0]
    uncast_entries: list[tuple[tuple[str, ...], list[tuple[str, ...]]]] = []
    uncast_tokens: set[str] = set()
    for cid, char in manifest.characters.items():
        if cid == active_cid:
            continue
        u_name = _plain_alnum_tokens(char.name or "")
        u_aliases = [t for a in char.role_aliases if (t := _plain_alnum_tokens(a))]
        uncast_entries.append((u_name, u_aliases))
        uncast_tokens.update(u_name)
        for alias_toks in u_aliases:
            uncast_tokens.update(alias_toks)

    active_phrases: list[tuple[str, ...]] = []
    active_tokens: set[str] = set()
    active_name_toks = _plain_alnum_tokens(active_char.name or "")
    if active_name_toks:
        active_phrases.append(active_name_toks)
        active_tokens.update(active_name_toks)
        if (
            len(active_name_toks) >= 2
            and len(active_name_toks[0]) >= 3
            and active_name_toks[0] not in uncast_tokens
        ):
            active_phrases.append((active_name_toks[0],))
    elif cid_toks := _plain_alnum_tokens(active_cid or ""):
        active_phrases.append(cid_toks)
        active_tokens.update(cid_toks)
    for raw in active_char.role_aliases:
        toks = _plain_alnum_tokens(raw or "")
        if toks:
            active_phrases.append(toks)
            active_tokens.update(toks)

    # Names match case-sensitively on their first token; role aliases are descriptors
    # ("the drummer") and match case-insensitively.
    uncast_name_phrases: list[tuple[str, ...]] = []
    uncast_alias_phrases: list[tuple[str, ...]] = []
    for name_toks, alias_toks_list in uncast_entries:
        if name_toks and not all(t in active_tokens for t in name_toks):
            uncast_name_phrases.append(name_toks)
            if len(name_toks) >= 2 and len(name_toks[0]) >= 3 and name_toks[0] not in active_tokens:
                uncast_name_phrases.append((name_toks[0],))
        for alias_toks in alias_toks_list:
            if not all(t in active_tokens for t in alias_toks):
                uncast_alias_phrases.append(alias_toks)
    if not uncast_name_phrases and not uncast_alias_phrases:
        return still_text

    def _has_uncast_only(fragment: str) -> bool:
        toks = _plain_alnum_tokens(fragment)
        if not toks:
            return False
        raw = _raw_alnum_tokens(fragment)
        if not (
            any(_contains_name_seq(raw, p) for p in uncast_name_phrases)
            or any(_contains_token_seq(toks, p) for p in uncast_alias_phrases)
        ):
            return False
        return not any(_contains_token_seq(toks, p) for p in active_phrases)

    raw_sentences: list[tuple[str, str]] = []
    buf: list[str] = []
    for idx, ch in enumerate(still_text):
        buf.append(ch)
        if ch in ".!?" and (idx + 1 == len(still_text) or still_text[idx + 1].isspace()):
            raw_sentences.append(("".join(buf[:-1]).strip(), ch))
            buf = []
    tail = "".join(buf).strip()
    if tail:
        raw_sentences.append((tail, ""))

    kept_sentences: list[str] = []
    changed = False
    for body, punct in raw_sentences:
        if not body:
            continue
        if _has_uncast_only(body):
            changed = True
            continue
        clauses = [c.strip() for c in body.replace(";", ",").split(",") if c.strip()]
        kept_clauses = [c for c in clauses if not _has_uncast_only(c)]
        if len(kept_clauses) != len(clauses):
            changed = True
            if not kept_clauses:
                continue
            rebuilt = ", ".join(kept_clauses).strip(" ,;:")
            if rebuilt and body[0].isupper() and rebuilt[0].islower():
                rebuilt = rebuilt[0].upper() + rebuilt[1:]
            kept_sentences.append(f"{rebuilt}{punct}" if punct else rebuilt)
        else:
            kept_sentences.append(f"{body}{punct}" if punct else body)

    if not changed or not kept_sentences:
        return still_text
    return " ".join(kept_sentences).strip()


def _resolve_characters(
    manifest: Manifest,
    shot: Shot,
    demeanor_override: str | None,
    *,
    framing: Framing,
    pin_character_details: bool = False,
    hands_in_frame: bool = True,
) -> list[CharacterRenderInfo]:
    if not shot.type.shows_singer:
        return []
    visible = manifest.visible_characters(shot)
    active_singers = manifest.active_singer_ids(shot) if shot.type is ShotType.LIPSYNC else set()
    out: list[CharacterRenderInfo] = []
    from mvdirector.planning.wardrobe import (
        resolve_character_state,
        wardrobe_text_for_framing,
    )

    for cid, char, wid in visible:
        wardrobe_obj = resolve_character_state(char, wid)
        wardrobe_desc = wardrobe_text_for_framing(wardrobe_obj, framing=framing)
        wardrobe_upper = wardrobe_obj.valid_upper_body() if wardrobe_obj else ""
        active_accessories = list(wardrobe_obj.accessories) if wardrobe_obj else []
        cid_str = cid or "lead"
        appearance = char.appearance.strip()
        invariants = (
            _filter_invariants_for_framing(char.invariants, framing)
            if (pin_character_details and appearance)
            else ""
        )
        hand_marks = char.hand_invariants.strip().rstrip(".;:, ")
        if hand_marks and hands_in_frame and pin_character_details and appearance:
            invariants = "; ".join(p for p in (invariants.rstrip(".;:, "), hand_marks) if p)
        out.append(
            CharacterRenderInfo(
                id=cid_str,
                name=_clean_character_name(char.name, cid_str),
                appearance=appearance,
                wardrobe=wardrobe_desc,
                wardrobe_id=wardrobe_obj.id if wardrobe_obj else "",
                wardrobe_upper_body=wardrobe_upper,
                accessories=active_accessories,
                invariants=invariants,
                demeanor=(demeanor_override or "").strip(),
                scale_anchor=char.scale_anchor.strip(),
                is_singer=bool(cid is not None and cid in active_singers),
            )
        )
    return out


def _resolve_props(
    manifest: Manifest,
    shot: Shot,
    *,
    still_text: str | None = None,
    unbind_props: Collection[str] = (),
) -> list[PropRenderInfo]:
    from mvdirector.planning.prompts import is_prop_excluded_or_destroyed

    effective_still = (
        still_text
        if still_text is not None
        else (shot.still.prompt_override or shot.still_prompt or "")
    ).strip()
    unbound = {pid.strip().lower() for pid in unbind_props if pid and pid.strip()}
    out: list[PropRenderInfo] = []
    for prop in manifest.visual_bible.resolve_props(shot.props):
        if prop.id.strip().lower() in unbound:
            continue
        if effective_still and is_prop_excluded_or_destroyed(prop.name, prop.id, effective_still):
            continue
        state_idx = prop.state_index(shot.prop_states.get(prop.id))
        state = prop.states[state_idx] if state_idx is not None else None
        out.append(
            PropRenderInfo(
                id=prop.id,
                name=prop.name.strip(),
                description=prop.description.strip(),
                scale_anchor=prop.scale_anchor.strip(),
                condition_invariant=prop.condition_invariant.strip(),
                is_plural=prop.is_plural,
                state=(state.description or state.id.replace("_", " ")).strip() if state else "",
            )
        )
    return out


def _pick_highest_priority(
    candidates: Sequence[tuple[int, str, Any]],
) -> tuple[Any, str, int] | None:
    valid = [(prio, src, val) for prio, src, val in candidates if val is not None]
    if not valid:
        return None
    # Stable sort by priority ascending (1 highest -> 8 lowest); ties keep earlier entry.
    valid.sort(key=lambda item: item[0])
    prio, src, val = valid[0]
    return val, src, prio


_SOMBER_SOURCE_PRIORITY: dict[str, int] = {
    "shot.spec.smile_intended": PRIORITY_SHOT_SPEC,
    "shot.prose.smile_cue": PRIORITY_SHOT_SPEC,
    "section_beat": PRIORITY_SECTION_ARC,
    "interpretation.tone": PRIORITY_PROJECT_RULE,
    "vocal_dynamics.minor_key_peak": PRIORITY_PROJECT_RULE,
    "default": PRIORITY_GLOBAL_DEFAULT,
}


def _resolve_somber_vocal_mood(
    manifest: Manifest,
    shot: Shot,
    spec: ShotSpec,
    *,
    still_text: str = "",
    motion_text: str = "",
) -> tuple[bool, str]:
    """Resolve somber vocal mood via the single planning-layer source of truth."""
    from mvdirector.planning.prompts import resolve_somber_vocal_mood

    return resolve_somber_vocal_mood(
        manifest,
        shot,
        smile_intended=spec.smile_intended,
        still_text=still_text,
        motion_text=motion_text,
    )


def effective_retry_override(
    shot: Shot,
    *,
    kind: AssetKind | None = None,
) -> RetryOverride | None:
    """Return the effective ``RetryOverride`` for ``shot`` at ``kind``.

    ``still.retry_override`` is the base for both kinds. ``video.retry_override`` is
    layered ONLY when ``kind is AssetKind.VIDEO``; ``kind=None`` applies only still
    overrides so previews and still QC never inherit video-only overrides.
    """
    base = (
        shot.still.retry_override
        if (shot.still.retry_override is not None and not shot.still.retry_override.is_empty())
        else None
    )
    if (
        kind is AssetKind.VIDEO
        and shot.video.retry_override is not None
        and not shot.video.retry_override.is_empty()
    ):
        return (
            base.merge(shot.video.retry_override) if base is not None else shot.video.retry_override
        )
    return base


def effective_shot_still_scene(shot: Shot) -> str:
    """Return the effective still scene text using the resolver's override precedence."""
    override = (shot.still.prompt_override or "").strip()
    if override:
        return override
    if shot.spec is not None and shot.spec.still_scene.strip():
        return shot.spec.still_scene.strip()
    return (shot.still_prompt or "").strip()


def effective_shot_motion_action(shot: Shot) -> str:
    """Return the effective motion action text using the resolver's video override precedence."""
    override = (shot.video.prompt_override or "").strip()
    if override:
        return override
    driving = (shot.driving_video_prompt or "").strip()
    if shot.driving_video and driving:
        return driving
    if shot.spec is not None and shot.spec.motion_action.strip():
        return shot.spec.motion_action.strip()
    return (shot.motion_prompt or "").strip()


def resolve_shot_intent(
    manifest: Manifest,
    shot: Shot,
    *,
    kind: AssetKind | None = None,
    overlays: Sequence[PromptOverlay] = (),
    overlay_hook: PromptOverlayHook | None = None,
    context: ResolveContext | None = None,
) -> ResolvedShotIntent:
    """Resolve one shot into a single contradiction-free ``ResolvedShotIntent``.

    Resolution order:
    1. Gather Tier 1 soft inputs (User -> QC -> ShotSpec -> Section -> Set -> Project -> Global).
    2. Merge overlays cleanly by priority (1 highest -> 8 lowest).
    3. Enforce Tier 0 Hard Constraints (content safety, model capabilities, lipsync framing floor).
    """
    ctx = context or ResolveContext()
    user_owned = bool(shot.raw_override is not None and shot.raw_override.bypass_structured_render)
    eff_override = None if user_owned else effective_retry_override(shot, kind=kind)
    all_overlays: list[PromptOverlay] = list(overlays)
    if eff_override is not None and not eff_override.is_empty():
        all_overlays.append(
            PromptOverlay(
                source="retry_override",
                priority=PRIORITY_QC_OR_REVIEW,
                framing=eff_override.framing,
                face_visibility=eff_override.face_visibility,
                camera_move=eff_override.camera_move,
            )
        )
    if overlay_hook is not None:
        all_overlays.extend(overlay_hook.resolve_overlays(manifest, shot, ctx))
    # Deterministic order: lowest priority number (highest precedence) first.
    all_overlays.sort(key=lambda ov: ov.priority)

    spec = shot.spec if shot.spec is not None else migrate_legacy_shot(shot)
    set_design = manifest.visual_bible.find_set(shot.setting)
    chapter = manifest.find_chapter(shot.chapter_id) if shot.chapter_id else None
    is_exterior = _infer_is_exterior(set_design)
    is_realistic = _infer_is_realistic(manifest)
    trace: list[TraceEntry] = []
    clamps: list[ClampRecord] = []

    # --- 1. Framing ---
    framing_candidates: list[tuple[int, str, Framing | None]] = [
        (ov.priority, ov.source, ov.framing) for ov in all_overlays if ov.framing is not None
    ]
    if spec.framing is not None:
        framing_candidates.append((PRIORITY_SHOT_SPEC, "shot.spec", spec.framing))
    else:
        framing_candidates.append((PRIORITY_SHOT_SPEC, "shot.framing", shot.framing))
    picked_framing = _pick_highest_priority(framing_candidates)
    framing: Framing = picked_framing[0] if picked_framing else Framing.MEDIUM
    trace.append(
        TraceEntry(
            axis="framing",
            value=framing.value,
            source=picked_framing[1] if picked_framing else "default",
            priority=picked_framing[2] if picked_framing else PRIORITY_GLOBAL_DEFAULT,
        )
    )

    # --- 2. Camera angle ---
    angle_candidates: list[tuple[int, str, CameraAnglePreset | None]] = [
        (ov.priority, ov.source, ov.camera_angle)
        for ov in all_overlays
        if ov.camera_angle is not None
    ]
    if spec is not None and spec.camera_angle is not None:
        angle_candidates.append((PRIORITY_SHOT_SPEC, "shot.spec", spec.camera_angle))
    parsed_shot_angle = parse_camera_angle_preset(shot.camera_angle)
    if parsed_shot_angle is not None:
        angle_candidates.append((PRIORITY_SHOT_SPEC, "shot.camera_angle", parsed_shot_angle))
    angle_candidates.append((PRIORITY_GLOBAL_DEFAULT, "default", CameraAnglePreset.EYE_LEVEL))
    picked_angle = _pick_highest_priority(angle_candidates)
    assert picked_angle is not None
    camera_angle: CameraAnglePreset = picked_angle[0]
    trace.append(
        TraceEntry(
            axis="camera_angle",
            value=camera_angle.value,
            source=picked_angle[1],
            priority=picked_angle[2],
        )
    )

    # --- 3. Camera move ---
    move_candidates: list[tuple[int, str, CameraMove | None]] = [
        (ov.priority, ov.source, ov.camera_move)
        for ov in all_overlays
        if ov.camera_move is not None
    ]
    if spec.camera_move is not None:
        move_candidates.append((PRIORITY_SHOT_SPEC, "shot.spec", spec.camera_move))
    move_candidates.append((PRIORITY_GLOBAL_DEFAULT, "default", CameraMove.STATIC))
    picked_move = _pick_highest_priority(move_candidates)
    assert picked_move is not None
    camera_move: CameraMove = picked_move[0]
    lyric_safe = any(ov.lyric_safe_motion for ov in all_overlays)
    if lyric_safe and camera_move in _KINETIC_MOVES:
        camera_move = CameraMove.SLOW_PUSH_IN
        trace.append(
            TraceEntry(
                axis="camera_move",
                value=camera_move.value,
                source="lyric_safe_motion",
                priority=PRIORITY_PROJECT_RULE,
            )
        )
    else:
        trace.append(
            TraceEntry(
                axis="camera_move",
                value=camera_move.value,
                source=picked_move[1],
                priority=picked_move[2],
            )
        )

    # --- 4. Face visibility ---
    face_candidates: list[tuple[int, str, FaceVisibilityMode | None]] = [
        (ov.priority, ov.source, ov.face_visibility)
        for ov in all_overlays
        if ov.face_visibility is not None
    ]
    if spec.face_visibility is not None:
        face_candidates.append((PRIORITY_SHOT_SPEC, "shot.spec", spec.face_visibility))
    else:
        face_candidates.append(
            (
                PRIORITY_GLOBAL_DEFAULT,
                "default",
                FaceVisibilityMode.FRONTAL if shot.type.shows_singer else FaceVisibilityMode.NONE,
            )
        )
    picked_face = _pick_highest_priority(face_candidates)
    face_visibility: FaceVisibilityMode = (
        picked_face[0]
        if picked_face is not None
        else (FaceVisibilityMode.FRONTAL if shot.type.shows_singer else FaceVisibilityMode.NONE)
    )
    trace.append(
        TraceEntry(
            axis="face_visibility",
            value=face_visibility.value,
            source=picked_face[1] if picked_face else "default",
            priority=picked_face[2] if picked_face else PRIORITY_GLOBAL_DEFAULT,
        )
    )

    # --- 5. Mouth state ---
    mouth_candidates: list[tuple[int, str, MouthStateMode | None]] = [
        (ov.priority, ov.source, ov.mouth_state)
        for ov in all_overlays
        if ov.mouth_state is not None
    ]
    if spec is not None and spec.mouth_state is not None:
        mouth_candidates.append((PRIORITY_SHOT_SPEC, "shot.spec", spec.mouth_state))
    if shot.type is ShotType.LIPSYNC:
        default_mouth = MouthStateMode.CLOSED if shot.lock_mouth else MouthStateMode.SINGING
    elif shot.type is ShotType.PERFORMANCE:
        default_mouth = (
            MouthStateMode.NONE
            if face_visibility in (FaceVisibilityMode.HANDS_DETAIL, FaceVisibilityMode.REAR)
            else MouthStateMode.CLOSED
        )
    else:
        default_mouth = MouthStateMode.NONE
    mouth_candidates.append((PRIORITY_GLOBAL_DEFAULT, "shot_type_default", default_mouth))
    picked_mouth = _pick_highest_priority(mouth_candidates)
    assert picked_mouth is not None
    mouth_state: MouthStateMode = picked_mouth[0]

    # --- 6. Lighting ---
    ov_light_pol = _pick_highest_priority(
        [(ov.priority, ov.source, ov.lighting_override) for ov in all_overlays]
    )
    ov_light_note = _pick_highest_priority(
        [(ov.priority, ov.source, ov.lighting_note) for ov in all_overlays]
    )
    lighting_override = (
        ov_light_pol[0]
        if ov_light_pol is not None
        else (spec.lighting_override if spec is not None else None)
    )
    lighting_polarity, lighting_text, light_src, light_prio = _resolve_lighting(
        manifest,
        set_design,
        is_exterior=is_exterior,
        override_polarity=lighting_override,
        override_note=(
            ov_light_note[0]
            if ov_light_note
            else (chapter.lighting.strip() if chapter and chapter.lighting.strip() else None)
        ),
    )
    trace.append(
        TraceEntry(
            axis="lighting",
            value=lighting_text or (lighting_polarity.value if lighting_polarity else ""),
            source=light_src,
            priority=light_prio,
        )
    )

    # --- 7. Bounded still_scene & motion_action prose + raw overrides ---
    raw_still_override: str | None = None
    raw_motion_override: str | None = None
    if shot.raw_override is not None and shot.raw_override.bypass_structured_render:
        raw_still_override = shot.raw_override.still
        raw_motion_override = shot.raw_override.motion

    still_base = (shot.still.prompt_override or "").strip() or (spec.still_scene or "")
    using_driving_video_prompt = False
    driving_prompt = (shot.driving_video_prompt or "").strip()
    if kind is AssetKind.VIDEO and (shot.video.prompt_override or "").strip():
        motion_base = (shot.video.prompt_override or "").strip()
    elif shot.driving_video and driving_prompt:
        motion_base = driving_prompt
        using_driving_video_prompt = True
    else:
        motion_base = spec.motion_action or ""
    motion_char_limit = 1600 if using_driving_video_prompt else MOTION_ACTION_MAX_CHARS

    ov_still_replace = _pick_highest_priority(
        [(ov.priority, ov.source, ov.still_scene_replace) for ov in all_overlays]
    )
    if ov_still_replace is not None:
        still_base = str(ov_still_replace[0])
    for ov in all_overlays:
        if ov.still_scene_append:
            still_base = _merge_prose(still_base, ov.still_scene_append)

    ov_motion_replace = _pick_highest_priority(
        [(ov.priority, ov.source, ov.motion_action_replace) for ov in all_overlays]
    )
    if ov_motion_replace is not None:
        motion_base = str(ov_motion_replace[0])
    for ov in all_overlays:
        if ov.motion_action_append:
            motion_base = _merge_prose(motion_base, ov.motion_action_append, motion_char_limit)

    # Planner-reported facts apply only while the rendered prose is exactly what they describe.
    motion_facts = current_motion_facts(spec, still_scene=still_base, motion_action=motion_base)

    # --- 8. Diegetic text, style, demeanor, preservation, beat rest, negatives ---
    ov_diegetic = _pick_highest_priority(
        [(ov.priority, ov.source, ov.diegetic_text) for ov in all_overlays]
    )
    diegetic_text: str | None = (
        None
        if shot.composited_surface in ("screen", "sign")
        else (
            str(ov_diegetic[0])
            if ov_diegetic is not None
            else (spec.diegetic_text if spec is not None else None)
        )
    )

    ov_style = _pick_highest_priority(
        [(ov.priority, ov.source, ov.style_override) for ov in all_overlays]
    )
    style = (
        str(ov_style[0]) if ov_style is not None else (manifest.visual_bible.style or "").strip()
    )
    if ov_style is None and style:
        from mvdirector.planning.prompts import filter_style_particulates

        local_ctx = " ".join(
            p
            for p in (
                still_base,
                motion_base,
                set_design.name if set_design else (shot.setting or ""),
                set_design.description if set_design else "",
            )
            if p
        )
        style = filter_style_particulates(style, local_ctx)

    ov_demeanor = _pick_highest_priority(
        [(ov.priority, ov.source, ov.character_demeanor) for ov in all_overlays]
    )
    demeanor = str(ov_demeanor[0]) if ov_demeanor is not None else None

    ov_preservation = _pick_highest_priority(
        [(ov.priority, ov.source, ov.preservation_clause) for ov in all_overlays]
    )
    preservation_clause = str(ov_preservation[0]) if ov_preservation is not None else ""

    ov_beat_rest = _pick_highest_priority(
        [(ov.priority, ov.source, ov.beat_rest_note) for ov in all_overlays]
    )
    beat_rest_note = str(ov_beat_rest[0]) if ov_beat_rest is not None else ""

    # Active rules: section-scoped rules + filtered global learned rules (case-insensitive dedup).
    from mvdirector.planning.prompts import filter_learned_rules

    active_rules = _section_scoped_rules(manifest, shot)
    seen_rules = {r.lower() for r in active_rules}
    raw_learned = [
        sanitize_prompt_text(r, max_chars=200)
        for r in (*manifest.visual_bible.learned_rules, *ctx.extra_learned_rules)
    ]
    for clean_rule in filter_learned_rules(
        [r for r in raw_learned if r], is_broll=(not shot.type.shows_singer)
    ):
        if clean_rule.lower() not in seen_rules:
            seen_rules.add(clean_rule.lower())
            active_rules.append(clean_rule)

    # Negative terms: bible negative + exclusions + shot spec + overlays + somber lipsync guard.
    effective_still_for_mood = (
        (raw_still_override or "").strip()
        or still_base.strip()
        or (shot.still_prompt or "").strip()
    )
    effective_motion_for_mood = (
        (raw_motion_override or "").strip()
        or motion_base.strip()
        or (shot.motion_prompt or "").strip()
    )
    somber_vocal_mood, somber_source = _resolve_somber_vocal_mood(
        manifest,
        shot,
        spec,
        still_text=effective_still_for_mood,
        motion_text=effective_motion_for_mood,
    )
    trace.append(
        TraceEntry(
            axis="somber_vocal_mood",
            value=str(somber_vocal_mood).lower(),
            source=somber_source,
            priority=_SOMBER_SOURCE_PRIORITY.get(somber_source, PRIORITY_GLOBAL_DEFAULT),
        )
    )
    negative_terms: list[str] = []

    def _add_neg(term: str) -> None:
        cleaned = sanitize_prompt_text(term, max_chars=120).strip(" ,;")
        if cleaned and cleaned.lower() not in {t.lower() for t in negative_terms}:
            negative_terms.append(cleaned)

    if manifest.visual_bible.negative_prompt:
        for chunk in manifest.visual_bible.negative_prompt.split(","):
            _add_neg(chunk)
    for excl in manifest.visual_bible.exclusions:
        _add_neg(excl)
    if spec is not None:
        for term in spec.negative_additions:
            _add_neg(term)
    for ov in all_overlays:
        for term in ov.negative_additions:
            _add_neg(term)
    if shot.type is ShotType.LIPSYNC and somber_vocal_mood:
        from mvdirector.planning.prompts import SOMBER_LIPSYNC_NEGATIVE_TERMS

        for chunk in SOMBER_LIPSYNC_NEGATIVE_TERMS.split(","):
            _add_neg(chunk)

    # =========================================================================
    # TIER 0 HARD CONSTRAINTS (NEVER overridable by Tier 1 or raw_override!)
    # =========================================================================

    # 1. Lipsync renderability floor (framing <= lipsync_widest, mouth visible & singing).
    if shot.type is ShotType.LIPSYNC:
        if _FRAMING_ORDER.index(framing) > _FRAMING_ORDER.index(ctx.lipsync_widest_framing):
            clamps.append(
                ClampRecord(
                    axis="framing",
                    requested=framing.value,
                    clamped_to=ctx.lipsync_widest_framing.value,
                    constraint="lipsync_framing_floor",
                    reason=(
                        f"Clamped to {ctx.lipsync_widest_framing.value.replace('_', ' ')} because "
                        "this shot is Lip-Sync — switch shot type to Performance for wider framing."
                    ),
                )
            )
            framing = ctx.lipsync_widest_framing
        if face_visibility in _MOUTH_HIDING_VISIBILITY:
            clamps.append(
                ClampRecord(
                    axis="face_visibility",
                    requested=face_visibility.value,
                    clamped_to=FaceVisibilityMode.FRONTAL.value,
                    constraint="lipsync_framing_floor",
                    reason=(
                        "Clamped to frontal face visibility because Lip-Sync requires an "
                        "unobstructed mouth."
                    ),
                )
            )
            face_visibility = FaceVisibilityMode.FRONTAL
        if not shot.lock_mouth and mouth_state is not MouthStateMode.SINGING:
            clamps.append(
                ClampRecord(
                    axis="mouth_state",
                    requested=mouth_state.value,
                    clamped_to=MouthStateMode.SINGING.value,
                    constraint="lipsync_framing_floor",
                    reason="Clamped mouth state to singing for Lip-Sync shot.",
                )
            )
            mouth_state = MouthStateMode.SINGING
        if not shot.lock_mouth and motion_base:
            from mvdirector.planning.prompts import strip_closed_mouth_directives_for_lipsync

            motion_base = strip_closed_mouth_directives_for_lipsync(motion_base)
    elif shot.type is ShotType.PERFORMANCE and shot.lock_mouth:
        mouth_state = (
            MouthStateMode.NONE
            if face_visibility in (FaceVisibilityMode.HANDS_DETAIL, FaceVisibilityMode.REAR)
            else MouthStateMode.CLOSED
        )
    if face_visibility is FaceVisibilityMode.HANDS_DETAIL:
        if mouth_state is not MouthStateMode.NONE:
            clamps.append(
                ClampRecord(
                    axis="mouth_state",
                    requested=mouth_state.value,
                    clamped_to=MouthStateMode.NONE.value,
                    constraint="hands_detail_mouth_none",
                    reason="Clamped mouth state to none for hands-detail insert without a face.",
                )
            )
            mouth_state = MouthStateMode.NONE
        if camera_move is not CameraMove.STATIC:
            clamps.append(
                ClampRecord(
                    axis="camera_move",
                    requested=camera_move.value,
                    clamped_to=CameraMove.STATIC.value,
                    constraint="hands_detail_static_camera",
                    reason=(
                        "Clamped camera motion to static for hands-detail insert so camera "
                        "travel cannot pull back and reveal a face."
                    ),
                )
            )
            camera_move = CameraMove.STATIC

    # Identity anchor mode (computed AFTER Tier-0 face_visibility clamp so clamped LIPSYNC
    # shots retain identity anchoring while true HANDS_DETAIL / NONE inserts never inject facial
    # or hair invariants).
    if face_visibility in (FaceVisibilityMode.HANDS_DETAIL, FaceVisibilityMode.NONE):
        if (
            face_visibility is FaceVisibilityMode.HANDS_DETAIL
            and spec is not None
            and spec.identity_anchor_mode not in (None, IdentityAnchorMode.NONE)
        ):
            clamps.append(
                ClampRecord(
                    axis="identity_anchor_mode",
                    requested=spec.identity_anchor_mode.value,
                    clamped_to=IdentityAnchorMode.NONE.value,
                    constraint="hands_detail_no_face_anchor",
                    reason=(
                        "Forced identity_anchor_mode=none on hands-only detail insert so "
                        "facial and hair invariants do not pull a portrait into frame."
                    ),
                )
            )
        identity_mode = IdentityAnchorMode.NONE
    elif spec is not None and spec.identity_anchor_mode is not None:
        identity_mode = spec.identity_anchor_mode
    elif ctx.dialect is not None and ctx.dialect.identity_anchor_mode is not None:
        identity_mode = ctx.dialect.identity_anchor_mode
    elif face_visibility in (FaceVisibilityMode.REAR, FaceVisibilityMode.SILHOUETTE):
        identity_mode = IdentityAnchorMode.NONE
    elif ctx.reference_attached:
        identity_mode = IdentityAnchorMode.MINIMAL
    else:
        identity_mode = IdentityAnchorMode.FULL

    # 2. Workflow / model physical capability constraints.
    if ctx.capabilities is not None and not ctx.capabilities.supports_camera_motion:
        if camera_move is not CameraMove.STATIC:
            clamps.append(
                ClampRecord(
                    axis="camera_move",
                    requested=camera_move.value,
                    clamped_to=CameraMove.STATIC.value,
                    constraint="model_capabilities",
                    reason=(
                        "Clamped camera motion to static because the selected workflow profile "
                        "declares supports_camera_motion=false."
                    ),
                )
            )
            camera_move = CameraMove.STATIC
        if motion_base:
            from mvdirector.planning.prompts import (
                constrain_stationary_lipsync_motion,
                has_camera_or_subject_travel,
                motion_facts_bypass_travel_guard,
            )

            if not motion_facts_bypass_travel_guard(
                spec,
                motion_base,
                still_text=still_base,
                shot_id=shot.id,
                shot_type=shot.type.value,
                source="resolver",
            ) and has_camera_or_subject_travel(motion_base):
                constrained = constrain_stationary_lipsync_motion(motion_base)
                # Renderer appends CameraMove.STATIC phrase separately; avoid duplicating it.
                motion_base = constrained.removesuffix(" Steady locked-off camera.").strip()

    # Rendered identity, set and reference text (computed before Tier 0 so it is screened too).
    set_description = (
        set_design.description.strip()
        if set_design and set_design.description.strip()
        else (chapter.environment.strip() if chapter and chapter.environment.strip() else "")
    )
    set_scale_bounds = set_design.scale_bounds.strip() if set_design else ""
    bible_scale = manifest.visual_bible.scale_intimate_to_massive
    # Gate monumental exterior depth cues so interiors never receive atmospheric haze & vast
    # depth contradicting their scale_bounds. A set with no is_exterior flag uses the same
    # inference as the rest of the resolver (name/description), so an unflagged "workshop" set
    # stays intimate.
    allow_monumental_env = set_design is None or is_exterior
    monumental_scale = bool(
        bible_scale is not None
        and bible_scale >= 0.7
        and allow_monumental_env
        and (framing is Framing.WIDE or (is_exterior and framing is Framing.MEDIUM))
    )
    palette = (
        chapter.palette.strip()
        if chapter and chapter.palette.strip()
        else (manifest.visual_bible.palette or "").strip()
    )
    explicit_hands = motion_facts.hands_in_frame if motion_facts is not None else None
    hands_in_frame = explicit_hands is not False
    if (
        hands_in_frame
        and kind is AssetKind.STILL
        and framing is Framing.CLOSE_UP
        and face_visibility is not FaceVisibilityMode.HANDS_DETAIL
        and explicit_hands is None
        and motion_facts is not None
        and motion_facts.action_zone is ActionZone.FACE
    ):
        hands_in_frame = False
    characters = _resolve_characters(
        manifest,
        shot,
        demeanor,
        framing=framing,
        pin_character_details=ctx.pin_character_details,
        hands_in_frame=hands_in_frame,
    )
    still_base = _strip_uncast_close_up_characters(
        still_base,
        manifest,
        shot,
        framing=framing,
        camera_angle=camera_angle,
        spec=spec,
    )
    drop_plate = bool(eff_override.drop_plate) if eff_override is not None else False
    plate_angle = (
        eff_override.plate_angle if (eff_override is not None and not drop_plate) else None
    )
    unbind_props = list(
        dict.fromkeys(
            [
                *(eff_override.unbind_props if eff_override is not None else ()),
                *(pid for pid in ctx.suppressed_prop_ids if pid),
            ]
        )
    )
    props = _resolve_props(
        manifest,
        shot,
        still_text=still_base,
        unbind_props=unbind_props,
    )
    unbound_lower = {pid.lower() for pid in unbind_props}
    if unbound_lower:
        for prop in manifest.visual_bible.resolve_props(shot.props):
            if prop.id.strip().lower() in unbound_lower and prop.name.strip():
                unbound_lower.add(prop.name.strip().lower())
    resolved_prop_focus = [
        pf
        for pf in (spec.prop_focus if spec is not None else ())
        if pf.strip().lower() not in unbound_lower
    ]
    lyrics = sanitize_prompt_text(shot.lyrics or "", max_chars=240)
    previz_mapping = (shot.previz_mapping or "").strip()

    # Wardrobe transition negatives (computed at the single-compiler boundary before Tier 0
    # content safety so stills, QC compilation, and Studio previews share one guarded set).
    from mvdirector.planning.wardrobe import compute_transition_negative_terms

    active_prop_designs = [
        prop
        for prop in manifest.visual_bible.resolve_props(shot.props)
        if prop.id.strip().lower() not in unbound_lower
    ]
    for trans_neg in compute_transition_negative_terms(
        manifest,
        shot,
        props=active_prop_designs,
        still_text=still_base,
        motion_text=motion_base,
        raw_still_override=raw_still_override,
        raw_motion_override=raw_motion_override,
    ):
        _add_neg(trans_neg)

    # 3. Content safety policy (NEVER bypassed by raw_override or overlays!). Screens every
    # text field the renderer can emit into a still, motion, end-frame or negative prompt.
    atmosphere_cue = spec.atmosphere_cue if spec is not None else ""
    set_name_for_safety = set_design.name if set_design else (shot.setting or "")
    if ctx.content_safety_checker is not None:
        for text_field in (
            raw_still_override,
            raw_motion_override,
            still_base,
            motion_base,
            diegetic_text,
            preservation_clause,
            style,
            demeanor,
            lighting_text,
            atmosphere_cue,
            beat_rest_note,
            set_name_for_safety,
            set_description,
            set_scale_bounds,
            palette,
            lyrics,
            previz_mapping,
            *(
                piece
                for char in characters
                for piece in (
                    char.name,
                    char.appearance,
                    char.wardrobe,
                    char.invariants,
                    char.scale_anchor,
                    *char.accessories,
                )
            ),
            *(
                piece
                for prop in props
                for piece in (prop.name, prop.description, prop.scale_anchor)
            ),
            *active_rules,
            *negative_terms,
        ):
            if text_field:
                ctx.content_safety_checker(text_field)

    is_overhead_wide = camera_angle is CameraAnglePreset.OVERHEAD
    is_face_obscured = face_visibility is FaceVisibilityMode.OBSCURED
    is_distant_subject = (
        bool(spec.is_distant_subject) if spec.is_distant_subject is not None else False
    )
    if not is_distant_subject and shot.still.prompt_override:
        from mvdirector.planning.prompts import is_distant_subject_prompt

        if is_distant_subject_prompt(shot.still.prompt_override):
            is_distant_subject = True
    override_changed_insert_axes = bool(
        eff_override is not None
        and (eff_override.framing is not None or eff_override.face_visibility is not None)
    )
    if shot.type is ShotType.LIPSYNC:
        is_tight_insert = False
    elif spec.is_tight_insert is not None and not override_changed_insert_axes:
        is_tight_insert = bool(spec.is_tight_insert)
    else:
        is_tight_insert = bool(
            face_visibility is FaceVisibilityMode.HANDS_DETAIL
            or (shot.type is ShotType.BROLL and framing is Framing.CLOSE_UP)
        )

    mirror_reflection_view = ""
    if (
        spec.mirror_staging is True
        and shot.composited_surface != "mirror"
        and (shot.type.shows_singer or bool(shot.characters))
    ):
        mirror_reflection_view = reflected_view(face_visibility) or ""

    wants_receding_crowd = spec.background_crowd_receding is True
    background_crowd_receding = wants_receding_crowd and allows_receding_rear_crowd(
        shot.type, face_visibility, camera_angle, shot.ots_shoulder or ""
    )
    if wants_receding_crowd and not background_crowd_receding:
        clamps.append(
            ClampRecord(
                axis="background_crowd_receding",
                requested="true",
                clamped_to="false",
                constraint="rear_crowd_requires_rear_singer",
                reason=(
                    "receding rear-crowd alignment requires a non-OTS rear-view shot "
                    "with a visible non-lipsync singer"
                ),
            )
        )

    still_matches_spec = (
        not user_owned
        and not (shot.still.prompt_override or "").strip()
        and ov_still_replace is None
        and still_base.strip() == (spec.still_scene or "").strip()
    )
    motion_matches_spec = (
        not user_owned
        and not (shot.video.prompt_override or "").strip()
        and ov_motion_replace is None
        and not using_driving_video_prompt
        and motion_base.strip() == (spec.motion_action or "").strip()
    )
    bounded_still_scene = bound_prose(still_base, STILL_SCENE_MAX_CHARS)
    background_crowd_silhouetted = _infer_background_crowd_silhouetted(
        face_visibility,
        bounded_still_scene,
        (*manifest.visual_bible.rules, *active_rules),
    )
    is_mix_mode = manifest.mode is ProjectMode.MIX
    # The set-level default only decorates planner-authored prose: a user prompt override or a
    # retry rewrite (both land in still.prompt_override) must not gain extras it never asked for,
    # nor lose an explicit ShotSpec solitude flag to the communal set default.
    set_inhabited = (
        set_design.inhabited_background if (set_design is not None and still_matches_spec) else None
    )
    spec_inhabited = spec.inhabited_background if still_matches_spec else None
    is_ots_shot = bool(shot.ots_shoulder) or camera_angle is CameraAnglePreset.OVER_THE_SHOULDER
    inhabited_for_broll = resolve_inhabited_background(
        shot.type,
        framing,
        face_visibility,
        spec_flag=spec_inhabited,
        set_flag=set_inhabited,
        is_uninhabited_broll=False,
        is_tight_insert=is_tight_insert,
        is_ots=is_ots_shot,
        camera_angle=camera_angle,
        background_crowd_receding=background_crowd_receding,
        expected_extra_faces=spec.expected_extra_faces if still_matches_spec else None,
        is_mix_mode=is_mix_mode,
    )
    is_uninhabited_broll = _infer_is_uninhabited_broll(
        shot,
        spec,
        characters,
        face_visibility,
        bounded_still_scene,
        atmosphere_cue,
        still_matches_spec=still_matches_spec,
        motion_facts=motion_facts,
        declared_prop_names=[prop.name for prop in manifest.visual_bible.resolve_props(shot.props)],
        inhabited_background_requested=inhabited_for_broll,
    )
    inhabited_background = resolve_inhabited_background(
        shot.type,
        framing,
        face_visibility,
        spec_flag=spec_inhabited,
        set_flag=set_inhabited,
        is_uninhabited_broll=is_uninhabited_broll,
        is_tight_insert=is_tight_insert,
        is_ots=is_ots_shot,
        camera_angle=camera_angle,
        background_crowd_receding=background_crowd_receding,
        expected_extra_faces=spec.expected_extra_faces if still_matches_spec else None,
        is_mix_mode=is_mix_mode,
    )
    if spec_inhabited is True and not inhabited_background:
        clamps.append(
            ClampRecord(
                axis="inhabited_background",
                requested="true",
                clamped_to="false",
                constraint="inhabited_background_requires_open_non_lipsync_shot",
                reason=(
                    "inhabited background extras are suppressed on lip-sync, close-up/tight "
                    "insert, OTS, Mix Mode, or explicitly uninhabited shots"
                ),
            )
        )

    resolved_vocal_dynamics = shot.vocal_dynamics
    ctx_pre_onset = (
        round(max(0.0, float(ctx.pre_onset_silence_seconds)), 3)
        if (
            ctx.pre_onset_silence_seconds is not None
            and not isinstance(ctx.pre_onset_silence_seconds, bool)
            and math.isfinite(ctx.pre_onset_silence_seconds)
            and ctx.pre_onset_silence_seconds >= 0.0
        )
        else None
    )
    ctx_sustained = ctx.sustained_vowel if isinstance(ctx.sustained_vowel, bool) else None
    if ctx_pre_onset is not None or ctx_sustained is not None:
        if resolved_vocal_dynamics is None:
            resolved_vocal_dynamics = VocalDynamics(
                intensity=round(max(0.0, min(1.0, float(shot.intensity))), 3),
                pre_onset_silence_seconds=ctx_pre_onset,
                sustained_vowel=bool(ctx_sustained),
            )
        else:
            vd_updates: dict[str, Any] = {}
            if (
                resolved_vocal_dynamics.pre_onset_silence_seconds is None
                and ctx_pre_onset is not None
            ):
                vd_updates["pre_onset_silence_seconds"] = ctx_pre_onset
            if not resolved_vocal_dynamics.sustained_vowel and ctx_sustained is True:
                vd_updates["sustained_vowel"] = True
            if vd_updates:
                resolved_vocal_dynamics = resolved_vocal_dynamics.model_copy(update=vd_updates)
    if (
        eff_override is not None
        and eff_override.vocal_effort_boost
        and shot.type is ShotType.LIPSYNC
    ):
        cur_tier = effective_vocal_effort_tier(resolved_vocal_dynamics, shot.intensity)
        base_int = (
            resolved_vocal_dynamics.intensity
            if resolved_vocal_dynamics is not None
            else round(max(0.0, min(1.0, float(shot.intensity))), 3)
        )
        if cur_tier == "intimate":
            boost_updates: dict[str, Any] = {
                "delivery_regime": "normal",
                "effort_tier": "moderate",
                "intensity": max(base_int, 0.55),
            }
        else:
            boost_updates = {
                "delivery_regime": "belt",
                "effort_tier": "belt_peak",
                "breath_intake": True,
                "intensity": max(base_int, 0.85),
            }
        resolved_vocal_dynamics = (
            VocalDynamics(**boost_updates)
            if resolved_vocal_dynamics is None
            else resolved_vocal_dynamics.model_copy(update=boost_updates)
        )
        trace.append(
            TraceEntry(
                axis="vocal_effort_tier",
                value=str(boost_updates["effort_tier"]),
                source="retry_override",
                priority=PRIORITY_QC_OR_REVIEW,
            )
        )
        if (
            not somber_vocal_mood
            and spec.smile_intended is not True
            and somber_source == "default"
            and resolved_vocal_dynamics.minor_key_somber
            and boost_updates["effort_tier"] == "belt_peak"
        ):
            somber_vocal_mood = True
            trace.append(
                TraceEntry(
                    axis="somber_vocal_mood",
                    value="true",
                    source="vocal_dynamics.minor_key_peak",
                    priority=PRIORITY_QC_OR_REVIEW,
                )
            )
            from mvdirector.planning.prompts import SOMBER_LIPSYNC_NEGATIVE_TERMS

            for chunk in SOMBER_LIPSYNC_NEGATIVE_TERMS.split(","):
                _add_neg(chunk)

    return ResolvedShotIntent(
        shot_id=shot.id,
        shot_type=shot.type,
        section=shot.section or "",
        framing=framing,
        camera_angle=camera_angle,
        camera_move=camera_move,
        camera_side=shot.camera_side or "",
        look_direction=shot.look_direction or "",
        ots_shoulder=shot.ots_shoulder or "",
        face_visibility=face_visibility,
        mouth_state=mouth_state,
        lighting_polarity=lighting_polarity,
        lighting_text=lighting_text,
        is_exterior=is_exterior,
        is_realistic_style=is_realistic,
        plate_attached=False if drop_plate else ctx.plate_attached,
        set_name=set_design.name if set_design else (shot.setting or ""),
        set_description=set_description,
        set_scale_bounds=set_scale_bounds,
        monumental_scale=monumental_scale,
        set_weather=(
            set_design.weather
            if set_design is not None and set_design.is_exterior is not False
            else None
        ),
        style=style,
        palette=palette,
        palette_mode_cue=(
            _PALETTE_MODE_CUES.get(shot.palette_mode, "") if shot.palette_mode is not None else ""
        ),
        still_scene=bounded_still_scene,
        motion_action=bound_prose(motion_base, motion_char_limit),
        lyrics=lyrics,
        diegetic_text=diegetic_text,
        atmosphere_cue=atmosphere_cue,
        preservation_clause=preservation_clause,
        beat_rest_note=beat_rest_note if mouth_state is MouthStateMode.SINGING else "",
        identity_anchor_mode=identity_mode,
        characters=characters,
        props=props,
        prop_focus=resolved_prop_focus,
        active_rules=active_rules[:8],
        negative_terms=negative_terms,
        raw_still_override=raw_still_override,
        raw_motion_override=raw_motion_override,
        previz_mapping=previz_mapping,
        allow_cuts=shot.allow_cuts,
        lyric_safe_motion=lyric_safe,
        somber_vocal_mood=somber_vocal_mood,
        vocal_dynamics=resolved_vocal_dynamics,
        shot_intensity=round(max(0.0, min(1.0, float(shot.intensity))), 3),
        is_tight_insert=is_tight_insert,
        is_distant_subject=is_distant_subject,
        is_overhead_wide=is_overhead_wide,
        background_crowd_receding=background_crowd_receding,
        inhabited_background=inhabited_background,
        mirror_reflection_view=mirror_reflection_view,
        composited_surface=shot.composited_surface,
        background_crowd_silhouetted=background_crowd_silhouetted,
        is_uninhabited_broll=is_uninhabited_broll,
        is_face_obscured=is_face_obscured,
        motion_facts=motion_facts,
        drop_plate=drop_plate,
        plate_angle=plate_angle,
        unbind_props=unbind_props,
        user_owned=user_owned,
        still_matches_spec=still_matches_spec,
        motion_matches_spec=motion_matches_spec,
        clamps=clamps,
        trace=trace,
    )


def validate_rule_proposal(proposal: RuleProposal) -> tuple[bool, list[str]]:
    """Lint and gate an organization/project ``RuleProposal`` before approval."""
    errors: list[str] = []
    text = proposal.directive.strip()
    if len(text) < 8:
        errors.append("Rule directive is too short to be actionable (>= 8 chars required).")
    if len(text.split()) > 35:
        errors.append("Rule directive is too long (must be <= 35 words, not a raw prompt dump).")
    if _BRACKET_TAG_RE.search(text):
        errors.append("Rule directive must not contain bracketed control tags.")
    if proposal.scope != "global" and not proposal.target.strip():
        errors.append(f"Rule with scope={proposal.scope!r} requires a non-empty target.")
    return (not errors, errors)
