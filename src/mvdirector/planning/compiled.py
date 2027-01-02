# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Compile-once shot staging and immutable ``CompiledAttempt`` snapshot.

Implements the 3-step acyclic prompt pipeline:
1. ``resolve_shot_staging`` — profile-independent facts for routing (``comfy/router.py``).
2. ``resolve_shot_intent`` — post-profile Tier-0 clamps + overrides driving reference binding.
3. ``render_compiled_attempt`` — pure render producing a frozen ``CompiledAttempt`` shared by
   generation, local QC, Vision QC, remote CPU QC workers, and active provider contexts.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import re
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ConfigDict, Field

from mvdirector.models import (
    AssetKind,
    CameraAnglePreset,
    CameraMove,
    FaceVisibilityMode,
    Framing,
    LightingChange,
    Manifest,
    MouthStateMode,
    PlateAngle,
    QCReport,
    Shot,
    ShotSpec,
    ShotType,
    StrictModel,
    SubjectLocomotion,
    VideoRole,
    utc_now,
)
from mvdirector.planning.renderer import (
    PRE_ONSET_SILENCE_MIN_SECONDS,
    render_motion_prompt_detailed,
    render_negative_prompt,
    render_semantic_qc_prompt,
    render_still_prompt_detailed,
)
from mvdirector.planning.resolver import (
    ClampRecord,
    PromptOverlay,
    PromptOverlayHook,
    ResolveContext,
    ResolvedShotIntent,
    resolve_shot_intent,
)

if TYPE_CHECKING:
    from mvdirector.comfy.profiles import ProfileCapabilities, PromptDialectSpec
    from mvdirector.config import VideoConfig

_MOUTH_HIDDEN_FACES: frozenset[FaceVisibilityMode] = frozenset(
    {
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
        FaceVisibilityMode.OBSCURED,
        FaceVisibilityMode.HANDS_DETAIL,
        FaceVisibilityMode.NONE,
    }
)
_TRAVEL_MOVES: frozenset[CameraMove] = frozenset(
    {
        CameraMove.SLOW_PUSH_IN,
        CameraMove.SLOW_PULL_BACK,
        CameraMove.PAN_LEFT,
        CameraMove.PAN_RIGHT,
        CameraMove.TILT_UP,
        CameraMove.TILT_DOWN,
        CameraMove.TRACK_LATERAL,
        CameraMove.ORBIT,
        CameraMove.HANDHELD_SUBTLE,
        CameraMove.CRANE_RISE,
        CameraMove.CRANE_DROP,
    }
)


_LEGACY_ANGLE_REAR_RE = re.compile(
    r"\b(?:"
    r"rear(?:\s+(?:view|angle|shot|three[\s-]?quarter|3/4))?"
    r"|back[\s-]+(?:view|angle|shot)"
    r"|backs?\s+(?:of\s+(?:the\s+|his\s+|her\s+|their\s+)?heads?|to\s+(?:the\s+)?(?:camera|lens)|turned)"
    r"|from\s+behind"
    r"|over[\s-]+(?:the[\s-]+)?shoulder"
    r"|ots"
    r"|facing\s+away"
    r")\b"
    r"|^\s*behind\s*$",
    re.IGNORECASE,
)
_LEGACY_PROMPT_REAR_EXTRA_RE = re.compile(
    r"\b(?:"
    r"back[\s-]+(?:view|angle|shot)"
    r"|(?:turned|walking|striding|looking)\s+away\s+from\s+(?:the\s+)?(?:camera|lens)"
    r"|(?:seen|viewed|filmed|framed|shot|captured|photographed|shown)\s+from\s+(?:the\s+)?(?:back|rear)"
    r"|(?:back|rear)\s+of\s+(?:the\s+|his\s+|her\s+|their\s+)?(?:head|shoulders|neck)\s+"
    r"(?:facing|toward)\s+(?:the\s+)?(?:camera|lens)"
    r")\b",
    re.IGNORECASE,
)
_LEGACY_ANGLE_SILHOUETTE_RE = re.compile(r"\bsilhouett(?:es?|ed|ing)\b", re.IGNORECASE)
_LEGACY_ANGLE_OVERHEAD_RE = re.compile(
    r"\b(?:overhead|top[\s-]+down|bird'?s[\s-]+eye|directly\s+above)\b",
    re.IGNORECASE,
)
_LEGACY_THREE_QUARTER_ANGLE_RE = re.compile(r"\b(?:three[\s-]?quarters?|3/4)\b", re.IGNORECASE)
_LEGACY_ANGLE_STRICT_PROFILE_RE = re.compile(
    r"(?<!low\s)(?<!high\s)(?<!-)\b(?:"
    r"(?:strict|full|sharp|side|90[\s-]?degree)?\s*profile"
    r"|strict\s+side(?:\s+view|\s+angle)?"
    r"|side[\s-]+on"
    r")\b",
    re.IGNORECASE,
)
_LEGACY_ANGLE_OCCLUDED_RE = re.compile(
    r"\b(?:"
    r"occlud(?:ed|ing)|obscur(?:ed|ing)|obstruct(?:ed|ing)|conceal(?:ed|ing)"
    r"|hidden\s+face|face\s+hidden|head\s+down|looking\s+(?:away|down)|turned\s+away|averted"
    r")\b",
    re.IGNORECASE,
)
_LEGACY_PROMPT_OCCLUDED_EXTRA_RE = re.compile(
    r"\b(?:"
    r"(?:face|head|features?)\s+(?:is\s+|are\s+)?"
    r"(?:partially\s+|half[\s-]+|largely\s+|mostly\s+|heavily\s+)?"
    r"(?:occluded|obscured|concealed|hidden|blocked|covered|veiled|shrouded|shadowed|"
    r"cast\s+in\s+(?:deep\s+)?shadow|lost\s+in\s+(?:deep\s+)?shadow)"
    r"|(?:deep\s+shadow|heavy\s+shadow|thick\s+steam|dense\s+smoke|heavy\s+mist|"
    r"frosted\s+glass|sheer\s+curtain|lace\s+veil|hood|hat\s+brim|cap\s+brim|"
    r"collar|scarf|hair)\s+"
    r"(?:obscures?|occludes?|conceals?|hides?|covers?|veils?|shrouds?|blocks?|shadows?)\s+"
    r"(?:(?:the|his|her|their)\s+)?(?:face|eyes|features?|head)"
    r"|(?:hood|hat\s+brim|cap\s+brim)\s+(?:pulled|drawn|tilted)\s+(?:low|down)\s+over\s+"
    r"(?:(?:the|his|her|their)\s+)?(?:face|eyes)"
    r"|head\s+(?:bowed|tilted|hung)\s+(?:low|down)"
    r"|looking\s+straight\s+down"
    r"|gaze\s+cast\s+down"
    r"|turned\s+away\s+from\s+(?:the\s+)?(?:camera|lens)"
    r"|(?:seen|viewed|filmed|framed|shot|captured)\s+(?:through|behind)\s+"
    r"(?:frosted|rain[\s-]?streaked|steamed|fogged|rippled|patterned)\s+glass"
    r")\b",
    re.IGNORECASE,
)
_LEGACY_ANGLE_INSERT_RE = re.compile(
    r"\b(?:insert(?:\s+shot)?|macro(?:\s+(?:detail|shot|view))?|detail(?:\s+shot)?)\b",
    re.IGNORECASE,
)
_LEGACY_INSERT_CUE_RE = re.compile(
    r"\b(?:insert(?:\s+shot)?|detail(?:\s+shot)?|"
    r"macro(?:\s+(?:close[\s-]?up|shot|view|detail|insert))?|extreme\s+close[\s-]?up)\b",
    re.IGNORECASE,
)
_LEGACY_ANGLE_DISTANT_RE = re.compile(
    r"\b(?:distant(?:\s+wide)?|extreme\s+(?:wide|long)|very\s+wide|long\s+shot|aerial)\b",
    re.IGNORECASE,
)
_LEGACY_EXTREME_WIDE_OR_DISTANT_RE = re.compile(
    r"\b(?:extreme\s+(?:wide|long)|very\s+(?:wide|distant)|far\s+away)\b",
    re.IGNORECASE,
)
_LEGACY_LOWER_BODY_DETAIL_RE = re.compile(
    r"\b(?:boots?|shoes?|sneakers?|footwear|heels?|ankles?|footsteps?|feet|legs?|knees?|"
    r"coat\s+hem|dress\s+hem|trouser\s+hem|skirt\s+hem)\b",
    re.IGNORECASE,
)
_LEGACY_LOWER_BODY_LEAD_RE = re.compile(
    r"^\s*(?:(?:close[- ]?up|low[- ]?angle|tight|ground[- ]?level)\s+(?:shot\s+)?of\s+)?"
    r"(?:(?:rows?|dozens?|lines?|pairs?)\s+of\s+|"
    r"(?:the\s+)?[A-Za-z]+(?:\s+[A-Za-z]+)?'s\s+)?"
    r"(?:(?:dark|light|worn|scuffed|wet|muddy|dusty|leather|white|black|brown|red|heavy)\s+){0,3}"
    r"(?:boots?|shoes?|sneakers?|footwear|heels?|ankles?|footsteps?|feet|legs?|knees?|"
    r"coat\s+hem|dress\s+hem|trouser\s+hem|skirt\s+hem)\b",
    re.IGNORECASE,
)
_LEGACY_FACE_EXCLUDED_RE = re.compile(
    r"\b(?:no\s+(?:visible\s+)?(?:face|faces|head|heads|singer|performer)|"
    r"(?:face|head)\s+(?:is\s+)?(?:out\s+of\s+(?:the\s+)?frame|cropped\s+out|off[\s-]?camera|not\s+visible|unseen))\b",
    re.IGNORECASE,
)


class ShotStaging(StrictModel):
    """Profile-independent staging facts computed before workflow profile routing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    shot_id: str
    shot_type: ShotType
    framing: Framing
    camera_angle: CameraAnglePreset = CameraAnglePreset.EYE_LEVEL
    camera_move: CameraMove = CameraMove.STATIC
    face_visibility: FaceVisibilityMode = FaceVisibilityMode.FRONTAL
    mouth_state: MouthStateMode = MouthStateMode.NONE
    somber_vocal_mood: bool = False
    is_rear: bool = False
    is_silhouette: bool = False
    is_hands_detail: bool = False
    is_profile: bool = False
    is_three_quarter: bool = False
    is_tight_insert: bool = False
    is_lower_body_detail: bool = False
    is_overhead_wide: bool = False
    is_distant: bool = False
    is_face_obscured: bool = False
    mouth_hidden: bool = False
    look_direction: str = ""
    user_owned: bool = False


class CompiledAttempt(StrictModel):
    """Immutable, JSON-serializable single source of truth for one render attempt and its QC."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    shot_id: str
    kind: AssetKind
    shot_type: ShotType
    framing: Framing
    camera_angle: CameraAnglePreset = CameraAnglePreset.EYE_LEVEL
    camera_move: CameraMove = CameraMove.STATIC
    face_visibility: FaceVisibilityMode = FaceVisibilityMode.FRONTAL
    mouth_state: MouthStateMode = MouthStateMode.NONE
    pre_onset_silence_seconds: float | None = None
    somber_vocal_mood: bool = False
    is_rear: bool = False
    is_silhouette: bool = False
    is_hands_detail: bool = False
    is_profile: bool = False
    is_three_quarter: bool = False
    is_tight_insert: bool = False
    is_lower_body_detail: bool = False
    is_overhead_wide: bool = False
    is_distant: bool = False
    is_face_obscured: bool = False
    mouth_hidden: bool = False
    has_camera_travel: bool = False
    supports_camera_motion: bool = True
    look_direction: str = ""
    user_owned: bool = False
    still_matches_spec: bool = True
    motion_matches_spec: bool = True
    mirror_staging: bool = False
    framing_device: bool = False
    contains_people: bool | None = None
    subject_locomotion: SubjectLocomotion | None = None
    lighting_change: LightingChange | None = None
    expected_open_mouth: bool | None = None
    expected_oscillation: bool | None = None
    expected_extra_faces: bool | None = None
    ensemble_stage: bool | None = None
    inhabited_background: bool = False
    video_role: VideoRole | None = None
    shot_intensity: float | None = None
    drop_plate: bool = False
    plate_angle: PlateAngle | None = None
    unbind_props: list[str] = Field(default_factory=list)
    bound_ref_roles: list[str] = Field(default_factory=list)
    bound_prop_ids: list[str] = Field(default_factory=list)
    still_scene: str = ""
    motion_action: str = ""
    diegetic_text: str | None = None
    generator_prompt: str = ""
    negative_prompt: str = ""
    qc_semantic_prompt: str = ""
    clamps: list[str] = Field(default_factory=list)
    budget_drops: list[str] = Field(default_factory=list)
    budget_compactions: list[str] = Field(default_factory=list)
    effective_word_budget: int | None = None
    resolved_intent_digest: str = ""


_ACTIVE_COMPILED_ATTEMPT: ContextVar[CompiledAttempt | None] = ContextVar(
    "_ACTIVE_COMPILED_ATTEMPT", default=None
)


def get_active_compiled_attempt() -> CompiledAttempt | None:
    """Return the active in-memory ``CompiledAttempt`` for the current provider call, if any."""
    return _ACTIVE_COMPILED_ATTEMPT.get()


@contextmanager
def use_active_compiled_attempt(
    compiled: CompiledAttempt | None,
) -> Iterator[CompiledAttempt | None]:
    """Bind ``compiled`` for the duration of a provider submission without changing client APIs."""
    token = _ACTIVE_COMPILED_ATTEMPT.set(compiled)
    try:
        yield compiled
    finally:
        _ACTIVE_COMPILED_ATTEMPT.reset(token)


def _derive_staging_flags(
    shot: Shot,
    resolved: ResolvedShotIntent,
) -> dict[str, object]:
    """Compute canonical boolean staging flags from ``resolved`` (with isolated legacy fallback)."""
    fv = resolved.face_visibility
    is_rear = fv is FaceVisibilityMode.REAR
    is_silhouette = fv is FaceVisibilityMode.SILHOUETTE
    is_hands_detail = fv is FaceVisibilityMode.HANDS_DETAIL
    is_profile = fv is FaceVisibilityMode.PROFILE
    is_three_quarter = fv is FaceVisibilityMode.THREE_QUARTER
    is_face_obscured = resolved.is_face_obscured or fv is FaceVisibilityMode.OBSCURED
    is_tight_insert = resolved.is_tight_insert
    is_overhead_wide = resolved.is_overhead_wide
    is_distant = resolved.is_distant_subject

    # Advisory text fallback strictly isolated to explicit user raw overrides or legacy spec=None.
    is_lower_body_detail = False
    raw_still = (
        resolved.raw_still_override
        or resolved.still_scene
        or shot.still.prompt_override
        or shot.still_prompt
        or ""
    ).strip()
    angle = (shot.camera_angle or "").strip()

    if resolved.user_owned or shot.spec is None:
        from mvdirector.planning import prompts

        if shot.type.shows_singer:
            if not is_rear and (
                prompts.is_rear_view_prompt(raw_still)
                or _LEGACY_PROMPT_REAR_EXTRA_RE.search(raw_still)
                or (
                    angle
                    and (prompts.is_rear_view_prompt(angle) or _LEGACY_ANGLE_REAR_RE.search(angle))
                )
            ):
                is_rear = True
            if not is_silhouette and (
                prompts.is_silhouette_prompt(raw_still)
                or (
                    angle
                    and (
                        prompts.is_silhouette_prompt(angle)
                        or _LEGACY_ANGLE_SILHOUETTE_RE.search(angle)
                    )
                )
            ):
                is_silhouette = True
            if (
                shot.type is not ShotType.LIPSYNC
                and not is_hands_detail
                and prompts.is_hands_detail_prompt(raw_still)
            ):
                is_hands_detail = True
            if (
                not is_rear
                and not is_profile
                and (
                    prompts.is_profile_view_prompt(raw_still)
                    or (
                        angle
                        and not _LEGACY_THREE_QUARTER_ANGLE_RE.search(angle)
                        and (
                            prompts.is_profile_view_prompt(angle)
                            or _LEGACY_ANGLE_STRICT_PROFILE_RE.search(angle)
                        )
                    )
                )
            ):
                is_profile = True
            if (
                not is_rear
                and not is_profile
                and not is_hands_detail
                and not is_silhouette
                and not is_three_quarter
                and prompts.is_three_quarter_view_prompt(raw_still)
            ):
                is_three_quarter = True
            if not is_face_obscured and (
                prompts.is_face_obscured_prompt(raw_still)
                or _LEGACY_PROMPT_OCCLUDED_EXTRA_RE.search(raw_still)
                or (
                    angle
                    and (
                        prompts.is_face_obscured_prompt(angle)
                        or _LEGACY_ANGLE_OCCLUDED_RE.search(angle)
                    )
                )
            ):
                is_face_obscured = True
            if not is_overhead_wide and (
                prompts.is_overhead_wide_prompt(raw_still)
                or (
                    angle
                    and (
                        prompts.is_overhead_wide_prompt(angle)
                        or _LEGACY_ANGLE_OVERHEAD_RE.search(angle)
                    )
                )
            ):
                is_overhead_wide = True
            if not is_distant and (
                (angle and _LEGACY_ANGLE_DISTANT_RE.search(angle))
                or (
                    resolved.framing is Framing.WIDE
                    and (
                        prompts.is_distant_subject_prompt(raw_still)
                        or _LEGACY_EXTREME_WIDE_OR_DISTANT_RE.search(raw_still)
                    )
                )
            ):
                is_distant = True
            if shot.type is not ShotType.LIPSYNC and not is_tight_insert:
                has_face_cue = prompts.has_unnegated_face_focus(raw_still)
                has_insert_cue = bool(
                    prompts.is_macro_detail_prompt(raw_still)
                    or _LEGACY_INSERT_CUE_RE.search(raw_still)
                    or (angle and _LEGACY_ANGLE_INSERT_RE.search(angle))
                    or (
                        resolved.framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
                        and _LEGACY_FACE_EXCLUDED_RE.search(raw_still)
                    )
                )
                if (
                    has_insert_cue
                    and not has_face_cue
                    and not (
                        prompts.is_wide_framing_prompt(raw_still)
                        or prompts.is_distant_subject_prompt(raw_still)
                        or prompts.is_overhead_wide_prompt(raw_still)
                    )
                ):
                    is_tight_insert = True
        elif shot.type is ShotType.BROLL and not is_tight_insert:
            has_face_cue = prompts.has_unnegated_face_focus(raw_still)
            if (
                not has_face_cue
                and not (
                    prompts.is_wide_framing_prompt(raw_still)
                    or prompts.is_distant_subject_prompt(raw_still)
                    or prompts.is_overhead_wide_prompt(raw_still)
                )
                and (
                    resolved.framing is Framing.CLOSE_UP
                    or prompts.is_macro_detail_prompt(raw_still)
                    or _LEGACY_INSERT_CUE_RE.search(raw_still)
                )
            ):
                is_tight_insert = True

    if (
        shot.type is ShotType.PERFORMANCE
        and resolved.framing in (Framing.CLOSE_UP, Framing.MEDIUM)
        and raw_still
        and _LEGACY_LOWER_BODY_DETAIL_RE.search(raw_still)
    ):
        from mvdirector.planning import prompts

        if not prompts.has_unnegated_face_focus(raw_still) and (
            fv
            in (
                FaceVisibilityMode.HANDS_DETAIL,
                FaceVisibilityMode.OBSCURED,
                FaceVisibilityMode.REAR,
                FaceVisibilityMode.NONE,
            )
            or is_face_obscured
            or bool(_LEGACY_LOWER_BODY_LEAD_RE.search(raw_still))
        ):
            is_lower_body_detail = True

    mouth_hidden = bool(
        not shot.type.shows_singer
        or fv in _MOUTH_HIDDEN_FACES
        or is_rear
        or is_silhouette
        or is_hands_detail
        or is_face_obscured
    )

    return {
        "is_rear": is_rear,
        "is_silhouette": is_silhouette,
        "is_hands_detail": is_hands_detail,
        "is_profile": is_profile,
        "is_three_quarter": is_three_quarter,
        "is_tight_insert": is_tight_insert,
        "is_lower_body_detail": is_lower_body_detail,
        "is_overhead_wide": is_overhead_wide,
        "is_distant": is_distant,
        "is_face_obscured": is_face_obscured,
        "mouth_hidden": mouth_hidden,
    }


def migrate_legacy_shot(shot: Shot) -> ShotSpec:
    """One-way v1 -> v2 ``ShotSpec`` backfill for legacy shots loaded with ``spec=None``."""
    from mvdirector.planning import prompts as _prompts
    from mvdirector.planning.resolver import (
        _infer_camera_move_from_text_optional,
        parse_camera_angle_preset,
    )

    raw_still = (shot.still_prompt or "").strip()
    raw_motion = (shot.motion_prompt or "").strip()
    angle = (shot.camera_angle or "").strip()

    # Face visibility with full v1 parity (including legacy camera_angle descriptors).
    is_rear = shot.type.shows_singer and bool(
        _prompts.is_rear_view_prompt(raw_still)
        or _LEGACY_PROMPT_REAR_EXTRA_RE.search(raw_still)
        or (angle and (_prompts.is_rear_view_prompt(angle) or _LEGACY_ANGLE_REAR_RE.search(angle)))
    )
    is_silhouette = shot.type.shows_singer and bool(
        _prompts.is_silhouette_prompt(raw_still)
        or (
            angle
            and (_prompts.is_silhouette_prompt(angle) or _LEGACY_ANGLE_SILHOUETTE_RE.search(angle))
        )
    )
    is_hands_detail = (
        shot.type.shows_singer
        and shot.type is not ShotType.LIPSYNC
        and bool(_prompts.is_hands_detail_prompt(raw_still))
    )
    is_profile = (
        shot.type.shows_singer
        and not is_rear
        and bool(
            _prompts.is_profile_view_prompt(raw_still)
            or (
                angle
                and not _LEGACY_THREE_QUARTER_ANGLE_RE.search(angle)
                and (
                    _prompts.is_profile_view_prompt(angle)
                    or _LEGACY_ANGLE_STRICT_PROFILE_RE.search(angle)
                )
            )
        )
    )
    is_face_obscured = shot.type.shows_singer and bool(
        _prompts.is_face_obscured_prompt(raw_still)
        or _LEGACY_PROMPT_OCCLUDED_EXTRA_RE.search(raw_still)
        or (
            angle
            and (_prompts.is_face_obscured_prompt(angle) or _LEGACY_ANGLE_OCCLUDED_RE.search(angle))
        )
    )
    is_three_quarter = (
        shot.type.shows_singer
        and not is_rear
        and not is_profile
        and not is_hands_detail
        and not is_silhouette
        and bool(
            _prompts.is_three_quarter_view_prompt(raw_still)
            or (angle and _LEGACY_THREE_QUARTER_ANGLE_RE.search(angle))
        )
    )

    if not shot.type.shows_singer:
        fv = FaceVisibilityMode.NONE
    elif is_rear:
        fv = FaceVisibilityMode.REAR
    elif is_silhouette:
        fv = FaceVisibilityMode.SILHOUETTE
    elif is_hands_detail:
        fv = FaceVisibilityMode.HANDS_DETAIL
    elif is_profile:
        fv = FaceVisibilityMode.PROFILE
    elif is_face_obscured:
        fv = FaceVisibilityMode.OBSCURED
    elif is_three_quarter:
        fv = FaceVisibilityMode.THREE_QUARTER
    else:
        fv = FaceVisibilityMode.FRONTAL

    is_non_portrait_perf = shot.type is ShotType.PERFORMANCE and (
        fv
        in (
            FaceVisibilityMode.REAR,
            FaceVisibilityMode.SILHOUETTE,
            FaceVisibilityMode.HANDS_DETAIL,
        )
        or (
            shot.framing is Framing.CLOSE_UP
            and bool(raw_still)
            and _prompts.is_macro_detail_prompt(raw_still)
            and not _prompts.has_unnegated_face_focus(raw_still)
        )
    )
    framing = (
        _prompts.effective_shot_framing(
            shot,
            raw_still,
            secondary_text=raw_motion,
            non_portrait_performance=is_non_portrait_perf,
        )
        if (raw_still or raw_motion)
        else shot.framing
    )
    if shot.type is ShotType.LIPSYNC and framing in (Framing.MEDIUM, Framing.WIDE):
        if shot.framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
            framing = Framing.MEDIUM_CLOSE
        elif framing is Framing.WIDE and shot.framing is Framing.MEDIUM:
            framing = Framing.MEDIUM

    parsed_angle = parse_camera_angle_preset(angle)
    if parsed_angle is None and (
        _prompts.is_overhead_wide_prompt(raw_still)
        or (
            angle
            and (_prompts.is_overhead_wide_prompt(angle) or _LEGACY_ANGLE_OVERHEAD_RE.search(angle))
        )
    ):
        parsed_angle = CameraAnglePreset.OVERHEAD
    camera_angle = parsed_angle or CameraAnglePreset.EYE_LEVEL
    camera_move = (
        _infer_camera_move_from_text_optional(shot, motion_text=raw_motion) if raw_motion else None
    )

    has_face_cue = _prompts.has_unnegated_face_focus(raw_still)
    not_wide_context = not (
        _prompts.is_wide_framing_prompt(raw_still)
        or _prompts.is_distant_subject_prompt(raw_still)
        or _prompts.is_overhead_wide_prompt(raw_still)
    )
    is_tight_insert: bool | None = None
    if shot.type is not ShotType.LIPSYNC:
        has_insert_cue = bool(
            fv is FaceVisibilityMode.HANDS_DETAIL
            or (shot.type is ShotType.BROLL and framing is Framing.CLOSE_UP)
            or _prompts.is_macro_detail_prompt(raw_still)
            or _LEGACY_INSERT_CUE_RE.search(raw_still)
            or (angle and _LEGACY_ANGLE_INSERT_RE.search(angle))
            or (
                framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
                and _LEGACY_FACE_EXCLUDED_RE.search(raw_still)
            )
        )
        if (
            has_insert_cue
            and not has_face_cue
            and (fv is FaceVisibilityMode.HANDS_DETAIL or not_wide_context)
        ):
            is_tight_insert = True

    is_distant_subject: bool | None = (
        True
        if (
            (angle and _LEGACY_ANGLE_DISTANT_RE.search(angle))
            or (
                framing is Framing.WIDE
                and (
                    _prompts.is_distant_subject_prompt(raw_still)
                    or _LEGACY_EXTREME_WIDE_OR_DISTANT_RE.search(raw_still)
                )
            )
            or (bool(raw_still) and _prompts.is_distant_subject_prompt(raw_still))
        )
        else None
    )

    return ShotSpec(
        framing=framing,
        camera_angle=camera_angle,
        camera_move=camera_move,
        face_visibility=fv,
        still_scene=raw_still,
        motion_action=raw_motion,
        smile_intended=None,
        is_tight_insert=is_tight_insert,
        is_distant_subject=is_distant_subject,
        is_flashback=shot.is_flashback,
    )


def shot_staging_hides_mouth(shot: Shot) -> bool:
    """Profile-independent mouth-visibility check for router calls without a full manifest."""
    if not shot.type.shows_singer:
        return True
    user_owned = bool(shot.raw_override is not None and shot.raw_override.bypass_structured_render)
    still_ov = None if user_owned else shot.still.retry_override
    if still_ov is not None and still_ov.face_visibility is not None:
        return still_ov.face_visibility in _MOUTH_HIDDEN_FACES
    if shot.spec is not None and shot.spec.face_visibility is not None:
        return shot.spec.face_visibility in _MOUTH_HIDDEN_FACES
    from mvdirector.planning import prompts

    return prompts.shot_prompt_hides_mouth(shot)


def shot_staging_without_manifest(shot: Shot) -> ShotStaging:
    """Lightweight staging view when no full ``Manifest`` is in scope (e.g. legacy retry)."""
    user_owned = bool(shot.raw_override is not None and shot.raw_override.bypass_structured_render)
    still_ov = None if user_owned else shot.still.retry_override
    fv = (
        still_ov.face_visibility
        if still_ov is not None and still_ov.face_visibility is not None
        else (
            shot.spec.face_visibility
            if shot.spec is not None and shot.spec.face_visibility is not None
            else (FaceVisibilityMode.FRONTAL if shot.type.shows_singer else FaceVisibilityMode.NONE)
        )
    )
    framing = (
        still_ov.framing
        if still_ov is not None and still_ov.framing is not None
        else (
            shot.spec.framing
            if shot.spec is not None and shot.spec.framing is not None
            else shot.framing
        )
    )
    camera_angle = (
        shot.spec.camera_angle
        if shot.spec is not None and shot.spec.camera_angle is not None
        else CameraAnglePreset.EYE_LEVEL
    )
    camera_move = (
        shot.spec.camera_move
        if shot.spec is not None and shot.spec.camera_move is not None
        else CameraMove.STATIC
    )
    mouth_state = (
        shot.spec.mouth_state
        if shot.spec is not None and shot.spec.mouth_state is not None
        else (
            MouthStateMode.SINGING
            if shot.type is ShotType.LIPSYNC
            else (MouthStateMode.CLOSED if shot.type.shows_singer else MouthStateMode.NONE)
        )
    )
    is_rear = fv is FaceVisibilityMode.REAR
    is_silhouette = fv is FaceVisibilityMode.SILHOUETTE
    is_hands_detail = fv is FaceVisibilityMode.HANDS_DETAIL
    is_profile = fv is FaceVisibilityMode.PROFILE
    is_three_quarter = fv is FaceVisibilityMode.THREE_QUARTER
    is_face_obscured = fv is FaceVisibilityMode.OBSCURED
    is_tight_insert = bool(
        (shot.spec is not None and shot.spec.is_tight_insert is True)
        or is_hands_detail
        or (shot.type is ShotType.BROLL and framing is Framing.CLOSE_UP)
    )
    is_distant = bool(shot.spec is not None and shot.spec.is_distant_subject is True)
    is_overhead_wide = camera_angle is CameraAnglePreset.OVERHEAD
    user_owned = bool(shot.raw_override is not None and shot.raw_override.bypass_structured_render)
    if user_owned or shot.spec is None:
        from mvdirector.planning import prompts

        raw_still = (
            (shot.raw_override.still if shot.raw_override and shot.raw_override.still else "")
            or (shot.still.prompt_override or "")
            or (shot.still_prompt or "")
        ).strip()
        raw_motion = (
            (shot.raw_override.motion if shot.raw_override and shot.raw_override.motion else "")
            or (shot.video.prompt_override or "")
            or (shot.motion_prompt or "")
        ).strip()
        if shot.type.shows_singer:
            if not is_rear and prompts.is_rear_view_prompt(raw_still):
                is_rear = True
            if not is_silhouette and prompts.is_silhouette_prompt(raw_still):
                is_silhouette = True
            if (
                shot.type is not ShotType.LIPSYNC
                and not is_hands_detail
                and prompts.is_hands_detail_prompt(raw_still)
            ):
                is_hands_detail = True
            if not is_face_obscured and prompts.is_face_obscured_prompt(raw_still):
                is_face_obscured = True
            non_portrait = shot.type is ShotType.PERFORMANCE and (
                is_rear or is_silhouette or is_hands_detail
            )
            framing = prompts.effective_shot_framing(
                shot, raw_still, secondary_text=raw_motion, non_portrait_performance=non_portrait
            )
    mouth_hidden = bool(
        not shot.type.shows_singer
        or fv in _MOUTH_HIDDEN_FACES
        or is_rear
        or is_silhouette
        or is_hands_detail
        or is_face_obscured
    )
    return ShotStaging(
        shot_id=shot.id,
        shot_type=shot.type,
        framing=framing,
        camera_angle=camera_angle,
        camera_move=camera_move,
        face_visibility=fv,
        mouth_state=mouth_state,
        is_rear=is_rear,
        is_silhouette=is_silhouette,
        is_hands_detail=is_hands_detail,
        is_profile=is_profile,
        is_three_quarter=is_three_quarter,
        is_tight_insert=is_tight_insert,
        is_overhead_wide=is_overhead_wide,
        is_distant=is_distant,
        is_face_obscured=is_face_obscured,
        mouth_hidden=mouth_hidden,
        look_direction=shot.look_direction or "",
        user_owned=user_owned,
    )


def staging_from_resolved(shot: Shot, resolved: ResolvedShotIntent) -> ShotStaging:
    """Project canonical boolean staging flags from an already-resolved ``ResolvedShotIntent``."""
    flags = _derive_staging_flags(shot, resolved)
    return ShotStaging(
        shot_id=shot.id,
        shot_type=shot.type,
        framing=resolved.framing,
        camera_angle=resolved.camera_angle,
        camera_move=resolved.camera_move,
        face_visibility=resolved.face_visibility,
        mouth_state=resolved.mouth_state,
        somber_vocal_mood=resolved.somber_vocal_mood,
        look_direction=resolved.look_direction,
        user_owned=resolved.user_owned,
        **flags,  # type: ignore[arg-type]
    )


def resolve_shot_staging(
    manifest: Manifest,
    shot: Shot,
    *,
    overlays: Sequence[PromptOverlay] = (),
    overlay_hook: PromptOverlayHook | None = None,
    context: ResolveContext | None = None,
) -> ShotStaging:
    """Resolve profile-independent staging facts before workflow profile selection."""
    base_ctx = context or ResolveContext(lipsync_widest_framing=Framing.WIDE)
    staging_ctx = ResolveContext(
        capabilities=None,
        dialect=None,
        lipsync_widest_framing=base_ctx.lipsync_widest_framing,
        plate_attached=False,
        props_attached=False,
        reference_attached=False,
        pin_character_details=base_ctx.pin_character_details,
        extra_learned_rules=base_ctx.extra_learned_rules,
        content_safety_checker=base_ctx.content_safety_checker,
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        overlays=overlays,
        overlay_hook=overlay_hook,
        context=staging_ctx,
    )
    staging = staging_from_resolved(shot, resolved)
    # Pre-routing staging must reflect explicit mouth-hiding face visibility on the shot
    # before Tier-0 lipsync clamps force FRONTAL, matching ProfileRouter.effective_requires_audio.
    if (
        shot.type is ShotType.LIPSYNC
        and shot.spec is not None
        and shot.spec.face_visibility in _MOUTH_HIDDEN_FACES
        and any(
            c.constraint == "lipsync_framing_floor" and c.axis == "face_visibility"
            for c in resolved.clamps
        )
    ):
        raw_fv = shot.spec.face_visibility
        staging = staging.model_copy(
            update={
                "face_visibility": raw_fv,
                "is_rear": raw_fv is FaceVisibilityMode.REAR,
                "is_silhouette": raw_fv is FaceVisibilityMode.SILHOUETTE,
                "is_hands_detail": raw_fv is FaceVisibilityMode.HANDS_DETAIL,
                "is_face_obscured": raw_fv is FaceVisibilityMode.OBSCURED,
                "mouth_hidden": True,
            }
        )
    return staging


def _format_clamp_codes(
    clamps: Sequence[ClampRecord],
) -> tuple[list[str], list[str], list[str]]:
    clamp_codes: list[str] = []
    budget_drops: list[str] = []
    budget_compactions: list[str] = []
    for c in clamps:
        code = f"{c.constraint}:{c.axis}->{c.clamped_to}"
        if c.constraint == "prompt_budget":
            budget_drops.append(code)
        elif c.constraint == "prompt_compacted":
            budget_compactions.append(code)
        else:
            clamp_codes.append(code)
    return clamp_codes, budget_drops, budget_compactions


def _compute_digest(payload: Mapping[str, object]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def render_compiled_attempt(
    manifest: Manifest,
    shot: Shot,
    resolved: ResolvedShotIntent,
    *,
    kind: AssetKind,
    bound_ref_roles: Sequence[str] = (),
    bound_prop_ids: Sequence[str] = (),
    bound_prop_names: Mapping[str, str] | None = None,
    dialect: PromptDialectSpec | None = None,
    capabilities: ProfileCapabilities | None = None,
    reference_notation: str | None = None,
    fallback_wardrobe: bool = False,
    sketch_guidance: str = "",
    prompt_cue: str | None = None,
    aspect: str = "16:9",
    video_config: VideoConfig | None = None,
    has_audio_video: bool = False,
    char_ref_videos: Sequence[tuple[str, bool]] = (),
    is_distilled: bool = False,
    extra_negative_terms: Sequence[str] = (),
    drop_plate: bool = False,
    plate_angle: PlateAngle | None = None,
    unbind_props: Sequence[str] = (),
    pre_onset_silence_min_seconds: float = PRE_ONSET_SILENCE_MIN_SECONDS,
) -> CompiledAttempt:
    """Pure Step 3 render: compile ``resolved`` + ``bound_ref_roles`` into a ``CompiledAttempt``."""
    from mvdirector.planning.prompts import _humanize_bound_prop_names

    human_props = _humanize_bound_prop_names(manifest, bound_prop_names)
    roles_list = list(bound_ref_roles)
    if kind is AssetKind.STILL:
        gen_prompt, budget_clamps, eff_word_budget = render_still_prompt_detailed(
            resolved,
            dialect=dialect,
            bound_references=roles_list or None,
            bound_prop_names=human_props,
            reference_notation=reference_notation,
            fallback_wardrobe=fallback_wardrobe,
            sketch_guidance=sketch_guidance,
            prompt_cue=prompt_cue,
            aspect=aspect,
            pre_onset_silence_min_seconds=pre_onset_silence_min_seconds,
        )
    else:
        gen_prompt, budget_clamps, eff_word_budget = render_motion_prompt_detailed(
            resolved,
            dialect=dialect,
            bound_references=roles_list or None,
            bound_prop_names=human_props,
            reference_notation=reference_notation,
            has_audio_video=has_audio_video,
            include_lyrics=bool(video_config and video_config.motion_include_lyrics),
            single_take=True if video_config is None else bool(video_config.motion_single_take),
            prompt_cue=prompt_cue,
            char_ref_videos=char_ref_videos,
        )

    supports_nag = capabilities.supports_nag if capabilities is not None else True
    neg_prompt = (
        ""
        if not supports_nag
        else render_negative_prompt(
            resolved,
            dialect=dialect,
            extra_terms=extra_negative_terms,
            is_distilled=is_distilled,
        )
    )
    qc_prompt = render_semantic_qc_prompt(resolved, kind=kind)
    flags = _derive_staging_flags(shot, resolved)
    supports_cam = capabilities.supports_camera_motion if capabilities is not None else True
    has_travel = bool(supports_cam and resolved.camera_move in _TRAVEL_MOVES)

    eff_drop_plate = bool(drop_plate or resolved.drop_plate)
    eff_plate_angle = plate_angle if plate_angle is not None else resolved.plate_angle
    eff_unbind_props = list(dict.fromkeys([*resolved.unbind_props, *unbind_props]))

    all_clamps = [*resolved.clamps, *budget_clamps]
    clamp_codes, budget_drops, budget_compactions = _format_clamp_codes(all_clamps)
    pre_onset_silence = (
        resolved.vocal_dynamics.pre_onset_silence_seconds
        if resolved.vocal_dynamics is not None
        else None
    )
    digest_input: dict[str, object] = {
        "shot_id": shot.id,
        "kind": kind.value,
        "framing": resolved.framing.value,
        "camera_angle": resolved.camera_angle.value,
        "camera_move": resolved.camera_move.value,
        "face_visibility": resolved.face_visibility.value,
        "mouth_state": resolved.mouth_state.value,
        "somber_vocal_mood": resolved.somber_vocal_mood,
        "drop_plate": eff_drop_plate,
        "plate_angle": eff_plate_angle,
        "unbind_props": eff_unbind_props,
        "bound_ref_roles": roles_list,
        "bound_prop_ids": list(bound_prop_ids),
        "generator_prompt": gen_prompt,
        "negative_prompt": neg_prompt,
        "clamps": clamp_codes,
    }
    if pre_onset_silence is not None:
        digest_input["pre_onset_silence_seconds"] = pre_onset_silence

    spec = shot.spec
    still_ok = resolved.still_matches_spec
    motion_ok = resolved.motion_matches_spec

    return CompiledAttempt(
        shot_id=shot.id,
        kind=kind,
        shot_type=shot.type,
        framing=resolved.framing,
        camera_angle=resolved.camera_angle,
        camera_move=resolved.camera_move,
        face_visibility=resolved.face_visibility,
        mouth_state=resolved.mouth_state,
        pre_onset_silence_seconds=pre_onset_silence,
        somber_vocal_mood=resolved.somber_vocal_mood,
        has_camera_travel=has_travel,
        supports_camera_motion=supports_cam,
        look_direction=resolved.look_direction,
        user_owned=resolved.user_owned,
        still_matches_spec=resolved.still_matches_spec,
        motion_matches_spec=resolved.motion_matches_spec,
        mirror_staging=bool(
            spec is not None
            and still_ok
            and spec.mirror_staging
            and shot.composited_surface != "mirror"
        ),
        framing_device=bool(spec is not None and spec.framing_device),
        contains_people=spec.contains_people if (spec is not None and still_ok) else None,
        subject_locomotion=spec.subject_locomotion if (spec is not None and motion_ok) else None,
        lighting_change=spec.lighting_change if (spec is not None and motion_ok) else None,
        expected_open_mouth=(
            spec.expected_open_mouth if (spec is not None and still_ok and motion_ok) else None
        ),
        expected_oscillation=(
            spec.expected_oscillation if (spec is not None and still_ok and motion_ok) else None
        ),
        expected_extra_faces=spec.expected_extra_faces if (spec is not None and still_ok) else None,
        ensemble_stage=spec.ensemble_stage if (spec is not None and still_ok) else None,
        inhabited_background=resolved.inhabited_background,
        video_role=shot.video_role,
        shot_intensity=resolved.shot_intensity,
        drop_plate=eff_drop_plate,
        plate_angle=eff_plate_angle,
        unbind_props=eff_unbind_props,
        bound_ref_roles=roles_list,
        bound_prop_ids=list(bound_prop_ids),
        still_scene=resolved.still_scene,
        motion_action=resolved.motion_action,
        diegetic_text=resolved.diegetic_text,
        generator_prompt=gen_prompt,
        negative_prompt=neg_prompt,
        qc_semantic_prompt=qc_prompt,
        clamps=clamp_codes,
        budget_drops=budget_drops,
        budget_compactions=budget_compactions,
        effective_word_budget=eff_word_budget,
        resolved_intent_digest=_compute_digest(digest_input),
        **flags,  # type: ignore[arg-type]
    )


def compile_shot_for_qc(
    manifest: Manifest,
    shot: Shot,
    kind: AssetKind = AssetKind.STILL,
    *,
    overlay_hook: PromptOverlayHook | None = None,
    capabilities: ProfileCapabilities | None = None,
    dialect: PromptDialectSpec | None = None,
    supports_camera_motion: bool = True,
    bound_prop_ids: Sequence[str] | None = None,
    lipsync_widest_framing: Framing = Framing.WIDE,
) -> CompiledAttempt:
    """Build a ``CompiledAttempt`` on demand for standalone QC/bench/test callers."""
    from mvdirector.comfy.profiles import ProfileCapabilities as _ProfileCapabilities

    eff_caps = capabilities
    if eff_caps is None and not supports_camera_motion:
        eff_caps = _ProfileCapabilities(modality="video", supports_camera_motion=False)
    ctx = ResolveContext(
        capabilities=eff_caps,
        dialect=dialect,
        lipsync_widest_framing=lipsync_widest_framing,
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=kind,
        overlay_hook=overlay_hook,
        context=ctx,
    )
    prop_ids = (
        list(bound_prop_ids) if bound_prop_ids is not None else [p.id for p in resolved.props]
    )
    return render_compiled_attempt(
        manifest,
        shot,
        resolved,
        kind=kind,
        bound_prop_ids=prop_ids,
        dialect=dialect,
        capabilities=eff_caps,
    )


# =============================================================================
# Local Per-Project Prompt Outcome Dataset Logging
# =============================================================================

_log = logging.getLogger(__name__)
_OUTCOME_LOG_LOCK = threading.Lock()
PROMPT_OUTCOMES_RELPATH = Path("assets/prompt_outcomes.jsonl")


class PromptOutcomeRecord(StrictModel):
    """One structured (ShotSpec, prose, CompiledAttempt, QC outcome, human approval) log row."""

    event: Literal["attempt_qc", "human_review"]
    recorded_at: str = Field(default_factory=utc_now)
    shot_id: str
    kind: AssetKind
    attempt_number: int = 0
    is_first_pass: bool = False
    resolved_intent_digest: str = ""
    shot_spec: ShotSpec | None = None
    prose: dict[str, str] = Field(default_factory=dict)
    compiled: CompiledAttempt | None = None
    qc_passed: bool | None = None
    qc_score: float | None = None
    qc_issues: list[str] = Field(default_factory=list)
    qc_fix_hints: list[str] = Field(default_factory=list)
    qc_checks: dict[str, str] = Field(default_factory=dict)
    human_approval: Literal["approved", "rejected", "pending"] | None = None
    review_note: str | None = None


def build_attempt_outcome_record(
    shot: Shot,
    kind: AssetKind,
    *,
    attempt_number: int,
    compiled: CompiledAttempt | None,
    qc: QCReport | None,
    human_approval: Literal["approved", "rejected", "pending"] | None = None,
) -> PromptOutcomeRecord:
    """Build a clean outcome log entry after an attempt finishes QC."""
    state = shot.still if kind is AssetKind.STILL else shot.video
    prose: dict[str, str] = {
        "still_scene": (
            shot.spec.still_scene
            if shot.spec is not None and shot.spec.still_scene
            else (shot.still_prompt or "")
        ),
        "motion_action": (
            shot.spec.motion_action
            if shot.spec is not None and shot.spec.motion_action
            else (shot.motion_prompt or "")
        ),
    }
    if state.prompt_override:
        prose["prompt_override"] = state.prompt_override
    return PromptOutcomeRecord(
        event="attempt_qc",
        shot_id=shot.id,
        kind=kind,
        attempt_number=attempt_number,
        is_first_pass=(attempt_number == 1),
        resolved_intent_digest=(compiled.resolved_intent_digest if compiled is not None else ""),
        shot_spec=shot.spec,
        prose=prose,
        compiled=compiled,
        qc_passed=qc.passed if qc is not None else None,
        qc_score=qc.score if qc is not None else None,
        qc_issues=list(qc.issues) if qc is not None else [],
        qc_fix_hints=list(qc.fix_hints) if qc is not None else [],
        qc_checks={c.name: c.status.value for c in qc.checks} if qc is not None else {},
        human_approval=human_approval,
    )


def build_human_review_outcome_record(
    shot: Shot,
    kind: AssetKind,
    *,
    decision: Literal["approved", "rejected"],
    note: str | None = None,
) -> PromptOutcomeRecord:
    """Build a human-approval event row that joins onto the shot's logged attempt record."""
    state = shot.still if kind is AssetKind.STILL else shot.video
    active = state.active_attempt() or (state.attempts[-1] if state.attempts else None)
    attempt_num = active.number if active is not None else 0
    digest = (active.resolved_intent_digest or "") if active is not None else ""
    qc = active.qc if active is not None else None
    prose: dict[str, str] = {
        "still_scene": (
            shot.spec.still_scene
            if shot.spec is not None and shot.spec.still_scene
            else (shot.still_prompt or "")
        ),
        "motion_action": (
            shot.spec.motion_action
            if shot.spec is not None and shot.spec.motion_action
            else (shot.motion_prompt or "")
        ),
    }
    if state.prompt_override:
        prose["prompt_override"] = state.prompt_override
    return PromptOutcomeRecord(
        event="human_review",
        shot_id=shot.id,
        kind=kind,
        attempt_number=attempt_num,
        is_first_pass=(attempt_num == 1),
        resolved_intent_digest=digest,
        shot_spec=shot.spec,
        prose=prose,
        compiled=None,
        qc_passed=qc.passed if qc is not None else None,
        qc_score=qc.score if qc is not None else None,
        qc_issues=list(qc.issues) if qc is not None else [],
        qc_fix_hints=list(qc.fix_hints) if qc is not None else [],
        qc_checks={c.name: c.status.value for c in qc.checks} if qc is not None else {},
        human_approval=decision,
        review_note=(note or "").strip() or None,
    )


_MAX_OUTCOME_LOG_BYTES = 64 * 1024 * 1024


def _safe_outcomes_path(project_root: Path, *, create_parent: bool) -> Path | None:
    """Resolve ``assets/prompt_outcomes.jsonl`` while rejecting symlinks escaping root."""
    if project_root.is_symlink():
        return None
    root_resolved = project_root.resolve()
    dest = project_root / PROMPT_OUTCOMES_RELPATH
    if dest.parent.is_symlink() or dest.is_symlink():
        return None
    if create_parent:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.parent.is_symlink():
            return None
    try:
        resolved_parent = dest.parent.resolve()
        resolved_dest = dest.resolve() if dest.exists() else resolved_parent / dest.name
    except OSError:
        return None
    if not resolved_dest.is_relative_to(root_resolved):
        return None
    return dest


@contextlib.contextmanager
def _flock_handle(handle: Any, *, exclusive: bool) -> Iterator[None]:
    """Acquire an advisory POSIX file lock around JSONL reads/writes when supported."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    try:
        fcntl.flock(handle.fileno(), mode)
    except OSError:
        yield
        return
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def append_prompt_outcome(project_root: Path, record: PromptOutcomeRecord) -> None:
    """Best-effort thread- and cross-process-safe append to the project's JSONL outcome log."""
    try:
        dest = _safe_outcomes_path(project_root, create_parent=True)
        if dest is None:
            _log.warning("Refused to write prompt outcome outside project root: %s", project_root)
            return
        line = record.model_dump_json() + "\n"
        line_bytes = len(line.encode("utf-8"))
        with (
            _OUTCOME_LOG_LOCK,
            dest.open("a", encoding="utf-8") as handle,
            _flock_handle(handle, exclusive=True),
        ):
            # Mirror the reader's cap atomically under the exclusive flock: past it,
            # load_prompt_outcome_tuples refuses the file, so further appends would only grow
            # local disk usage without ever being readable.
            current = handle.seek(0, 2)
            if current + line_bytes > _MAX_OUTCOME_LOG_BYTES:
                _log.warning(
                    "Prompt outcome log at %s reached %d bytes; dropping record for %s.",
                    dest,
                    _MAX_OUTCOME_LOG_BYTES,
                    record.shot_id,
                )
                return
            handle.write(line)
            handle.flush()
    except OSError as exc:
        _log.warning("Could not append prompt outcome record for %s: %s", record.shot_id, exc)


def load_prompt_outcome_tuples(project_root: Path) -> list[dict[str, Any]]:
    """Join local JSONL attempt QC + human approval records into clean analysis tuples."""
    src = _safe_outcomes_path(project_root, create_parent=False)
    if src is None or not src.is_file():
        return []
    try:
        if src.stat().st_size > _MAX_OUTCOME_LOG_BYTES:
            _log.warning(
                "Prompt outcome log exceeds %d bytes; refusing full load.", _MAX_OUTCOME_LOG_BYTES
            )
            return []
    except OSError:
        return []
    by_key: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    latest_by_attempt: dict[tuple[str, str, int], tuple[str, str, int, str]] = {}
    order: list[tuple[str, str, int, str]] = []
    try:
        with (
            _OUTCOME_LOG_LOCK,
            src.open("rb") as handle,
            _flock_handle(handle, exclusive=False),
        ):
            raw_lines = handle.readlines()
    except OSError:
        return []
    for raw_bytes in raw_lines:
        try:
            line = raw_bytes.decode("utf-8").strip()
        except UnicodeDecodeError:
            continue
        if not line:
            continue
        try:
            rec = PromptOutcomeRecord.model_validate_json(line)
        except ValueError:
            continue
        base_key = (rec.shot_id, rec.kind.value, rec.attempt_number)
        digest = (rec.resolved_intent_digest or "").strip()
        if rec.event == "attempt_qc":
            key = (*base_key, digest)
            entry = {
                "shot_id": rec.shot_id,
                "kind": rec.kind.value,
                "attempt_number": rec.attempt_number,
                "is_first_pass": rec.is_first_pass,
                "resolved_intent_digest": rec.resolved_intent_digest,
                "shot_spec": rec.shot_spec.model_dump(mode="json") if rec.shot_spec else None,
                "prose": dict(rec.prose),
                "compiled": rec.compiled.model_dump(mode="json") if rec.compiled else None,
                "first_pass_qc": (
                    {
                        "passed": rec.qc_passed,
                        "score": rec.qc_score,
                        "issues": list(rec.qc_issues),
                        "fix_hints": list(rec.qc_fix_hints),
                        "checks": dict(rec.qc_checks),
                    }
                    if rec.is_first_pass
                    else None
                ),
                "qc": {
                    "passed": rec.qc_passed,
                    "score": rec.qc_score,
                    "issues": list(rec.qc_issues),
                    "fix_hints": list(rec.qc_fix_hints),
                    "checks": dict(rec.qc_checks),
                },
                "human_approval": rec.human_approval,
                "review_note": rec.review_note,
            }
            if key not in by_key:
                order.append(key)
            by_key[key] = entry
            latest_by_attempt[base_key] = key
        elif rec.event == "human_review":
            target_key = (
                (*base_key, digest)
                if ((*base_key, digest) in by_key)
                else latest_by_attempt.get(base_key, (*base_key, digest))
            )
            existing = by_key.get(target_key)
            if existing is not None:
                existing["human_approval"] = rec.human_approval
                existing["review_note"] = rec.review_note
            else:
                order.append(target_key)
                by_key[target_key] = {
                    "shot_id": rec.shot_id,
                    "kind": rec.kind.value,
                    "attempt_number": rec.attempt_number,
                    "is_first_pass": rec.is_first_pass,
                    "resolved_intent_digest": rec.resolved_intent_digest,
                    "shot_spec": (rec.shot_spec.model_dump(mode="json") if rec.shot_spec else None),
                    "prose": dict(rec.prose),
                    "compiled": None,
                    "first_pass_qc": (
                        {
                            "passed": rec.qc_passed,
                            "score": rec.qc_score,
                            "issues": list(rec.qc_issues),
                            "fix_hints": list(rec.qc_fix_hints),
                            "checks": dict(rec.qc_checks),
                        }
                        if rec.is_first_pass
                        else None
                    ),
                    "qc": {
                        "passed": rec.qc_passed,
                        "score": rec.qc_score,
                        "issues": list(rec.qc_issues),
                        "fix_hints": list(rec.qc_fix_hints),
                        "checks": dict(rec.qc_checks),
                    },
                    "human_approval": rec.human_approval,
                    "review_note": rec.review_note,
                }
                latest_by_attempt[base_key] = target_key
    return [by_key[k] for k in order]
