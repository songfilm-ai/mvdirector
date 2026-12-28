# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Retry policy: decide how the next attempt differs from the ones that failed.

Escalation ladder (configurable): a new seed, then a prompt rewritten from the QC
failure reasons, then adjusted workflow parameters. Reviewer feedback always
triggers a rewrite on the next attempt.
"""

from __future__ import annotations

import hashlib
import logging
import math
import random
import re
import threading
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mvdirector.config import ProfileEscalationRule, RetryConfig
from mvdirector.errors import ConfigError, LLMError, LLMUnavailableError, MVDError
from mvdirector.llm import LLMClient, text_block
from mvdirector.models import (
    BOTH_VOICES,
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    CameraMove,
    CheckResult,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    ModelLimitInfo,
    MotionFacts,
    PlateAngle,
    QCReport,
    RetryOverride,
    RetryStrategy,
    Shot,
    ShotType,
    sanitize_prompt_text,
    update_shot_spec,
    validate_retry_override_for_kind,
    validate_safe_id,
)
from mvdirector.planning import prompts
from mvdirector.planning.compiled import render_compiled_attempt, shot_staging_without_manifest
from mvdirector.planning.prompt_intent import MotionFactsReply
from mvdirector.planning.prompt_lint import check_retry_prose_trespass, check_shot_invariants
from mvdirector.planning.resolver import (
    ResolveContext,
    effective_retry_override,
    effective_shot_motion_action,
    effective_shot_still_scene,
    parse_camera_move,
    parse_face_visibility,
    resolve_shot_intent,
)

if TYPE_CHECKING:
    from mvdirector.comfy.profiles import ProfileCapabilities

log = logging.getLogger(__name__)

STILL_RETRY_PROSE_MAX_WORDS = 40
MOTION_RETRY_PROSE_MAX_WORDS = 25
_ALLOWED_PLATE_ANGLES: frozenset[str] = frozenset({"wide", "reverse", "side", "detail"})
_LIPSYNC_FORBIDDEN_FACE_VISIBILITY: frozenset[FaceVisibilityMode] = frozenset(
    {
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
        FaceVisibilityMode.OBSCURED,
        FaceVisibilityMode.HANDS_DETAIL,
        FaceVisibilityMode.NONE,
    }
)


STRUCTURAL_SIMPLIFY_DIRECTIVE = (
    "STRUCTURAL SIMPLIFICATION (required): the same motion prompt has failed repeatedly, so a "
    "new seed will not fix it. Rewrite motion_action as ONE continuous physical action that is "
    "consistent with the opening frame. Collapse any cause and its effect (someone spills, "
    "throws, breaks or changes something) into one continuous movement; never describe a "
    "state the opening frame does not already show. Keep camera wording out of motion_action: "
    "calm the camera with camera_move (static or one slow move) instead."
)

# Who the simplified action is about, by shot class (appended to the directive above).
_STRUCTURAL_SUBJECT_SOLO = "Give that action to the one subject in frame."
_STRUCTURAL_SUBJECT_GROUP = (
    "Keep EVERY staged performer in frame and in the action: simplify to one calm, shared, "
    "synchronized beat; never remove, merge or hide a performer."
)
_STRUCTURAL_SUBJECT_EMPTY = (
    "This is an uninhabited cutaway: one subtle ambient motion of the environment; add no "
    "people, hands or silhouettes."
)
_STRUCTURAL_RESTART_NOTE = (
    "If the shot truly needs a changed state in its first frame, use restart_still with a "
    "restart_note instead of motion prose."
)
_CUT_REDESIGN_DIRECTIVE = (
    "Change the shot, not the seed: complex multi-actor timing or fine-motor prop manipulation "
    "rarely resolves through extra seeds. Simplify motion_action to one calm single-beat action, "
    "or propose a before/after cut redesign (show the before-moment here and cut to the aftermath "
    "in a separate shot, or use restart_still to stage the aftermath in Frame 1)."
)
_CUT_REDESIGN_SUGGESTION = (
    "Change the shot, not the seed: simplify the motion to one calm continuous beat or split "
    "into a before/after cut redesign."
)

# Deterministic rewrite when no retry model is available or its rewrite is rejected.
_STRUCTURAL_FALLBACK_PROSE = {
    "solo": "One slow, continuous, natural movement that holds the opening frame's pose.",
    "group": "Everyone in frame holds their place and moves together in one calm, steady beat.",
    "empty": "Subtle ambient motion of the environment only.",
}


def _shot_subject_class(shot: Shot, manifest: Manifest | None = None) -> str:
    """'empty', 'solo' or 'group': how many people the shot stages (cast, singers, wardrobes)."""
    ids: set[str] = set()
    collective = False

    def _canonical_id(raw: str) -> str:
        cleaned = raw.strip()
        if not cleaned:
            return ""
        if manifest is not None and manifest.characters:
            with suppress(Exception):
                resolved = manifest.resolve_character_id(cleaned)
                if resolved:
                    return resolved.casefold()
        return cleaned.casefold()

    for raw in [shot.character or "", *shot.characters, *shot.singers, *shot.character_wardrobes]:
        key = raw.strip().casefold()
        if not key:
            continue
        if key == BOTH_VOICES:
            collective = True
            continue
        ids.add(_canonical_id(raw))
    if manifest is not None and shot.type.shows_singer and manifest.characters:
        with suppress(Exception):
            visible = manifest.visible_characters(shot)
            ids.update(cid.casefold() for cid, _, _ in visible if cid)
            if len(visible) >= 2:
                collective = True
    if collective or len(ids) >= 2:
        return "group"
    if not ids and shot.type is ShotType.BROLL:
        return "empty"
    return "solo"


def structural_simplify_directive(
    shot: Shot, manifest: Manifest | None = None, *,
    can_restart_still: bool = True, propose_cut_redesign: bool = False,
) -> str:  # fmt: skip
    """The structural-simplification directive, worded for who the shot stages."""
    subject = {
        "solo": _STRUCTURAL_SUBJECT_SOLO,
        "group": _STRUCTURAL_SUBJECT_GROUP,
        "empty": _STRUCTURAL_SUBJECT_EMPTY,
    }[_shot_subject_class(shot, manifest)]
    parts = [STRUCTURAL_SIMPLIFY_DIRECTIVE, subject]
    if propose_cut_redesign:
        parts.append(_CUT_REDESIGN_DIRECTIVE)
    if can_restart_still:
        parts.append(_STRUCTURAL_RESTART_NOTE)
    return " ".join(parts)


def _only_vision_unverified_failures(attempt: Attempt) -> bool:
    failed = attempt.qc.failed_checks if attempt.qc is not None else []
    return bool(failed) and all(is_vision_unverified_check(c) for c in failed)


def _identical_failed_prompt_run(cycle_prior: Sequence[Attempt]) -> int:
    """Length of the trailing run of failed attempts that share one motion prompt.

    Attempts that errored before producing a take, or failed only because vision could not be
    verified, are skipped. The run ends at a passing take, a blank prompt, a change of workflow
    profile (an escalation is a new model, not a reroll), or a prompt rewrite (counted, then
    stop: what came before it was a different prompt).
    """
    run = 0
    fingerprint: str | None = None
    profile: str | None = None
    for attempt in reversed(cycle_prior):
        if attempt.error is not None:
            continue
        if attempt.qc is None or attempt.qc.passed:
            break
        if _only_vision_unverified_failures(attempt):
            continue
        prompt = (attempt.prompt or "").strip()
        if not prompt:
            break
        current = _edit_fingerprint("motion", prompt)
        if fingerprint is None:
            fingerprint, profile = current, attempt.profile_id
        elif current != fingerprint or attempt.profile_id != profile:
            break
        run += 1
        if attempt.strategy is RetryStrategy.REWRITE_PROMPT:
            break
    return run


@dataclass(frozen=True)
class AttemptPlan:
    number: int
    strategy: RetryStrategy
    seed: int
    target_profile_id: str | None = None
    restart_still: bool = False
    restart_note: str | None = None
    structural_simplify: bool = False
    propose_cut_redesign: bool = False
    redesign_suggestion: str | None = None


_CONTENT_REFUSAL_ERROR_RE = re.compile(
    r"\b(?:content[\s_-]*refusal|content[\s_-]*checker|content\s+flagged|"
    r"potentially\s+sensitive|unsafe\s+content|no_media_generated|model_moderated|"
    r"(?:content[\s_-]+)?safety[\s_-]*(?:filter|policy|check|block|violation|refusal)|"
    r"(?:content[\s_-]+)?policy[\s_-]*(?:violation|block|refusal)|prohibited\s+content|"
    r"(?:content[\s_-]+)?moderation[\s_-]*(?:block|refusal|flag)|nsfw)\b",
    re.IGNORECASE,
)


def is_content_refusal_error(error: str | None) -> bool:
    """True when a provider error indicates a content/safety refusal rather than infra failure."""
    return bool(error and _CONTENT_REFUSAL_ERROR_RE.search(error))


_MODEL_LIMIT_SPECS: tuple[tuple[str, re.Pattern[str], str, tuple[str, ...]], ...] = (
    (
        "optical_reflection",
        re.compile(
            r"\b(?:mirror|reflection|reflective\s+surface|glass\s+reflection|"
            r"window\s+reflection|water\s+reflection)\b[^.;\n]{0,80}"
            r"\b(?:mismatch|wrong|ghost|duplicat|inconsistent|pose|identity|does\s+not\s+match|"
            r"contradict|incorrect|impossible)\b"
            r"|\b(?:mismatch(?:ed|ing)?|incorrect|wrong)\s+(?:mirror|reflection)\b",
            re.IGNORECASE,
        ),
        "The generator struggled to keep mirror or reflective surface physics consistent.",
        ("try_alternate_angle", "simplify_constraint", "try_different_model"),
    ),
    (
        "unwanted_micro_text",
        re.compile(
            r"\b(?:unwanted|forbidden|garbled|faux|gibberish|simulated|illegible)\s+"
            r"(?:text|lettering|letters|words?|writing|cursive|typography|script|"
            r"watermark|logo|emblem|caption|subtitle)s?\b"
            r"|\b(?:text|lettering|letters|typography|watermark|logo|emblem|cursive|caption|"
            r"subtitle)s?\s+(?:appeared|appears|visible|present|rendered|overlaid|on\s+(?:the|a))\b",
            re.IGNORECASE,
        ),
        "The generator repeatedly rendered unwanted text, lettering, or marks in the scene.",
        ("clean_text_region", "targeted_edit_pass", "try_different_model"),
    ),
    (
        "extreme_camera_angle",
        re.compile(
            r"\b(?:overhead|top[\s-]+down|bird'?s[\s-]+eye|worm'?s[\s-]+eye|"
            r"extreme\s+(?:high|low)[\s-]+angle|camera\s+(?:elevation|angle))\b"
            r"[^.;\n]{0,80}\b(?:instead\s+of|rather\s+than|missing|wrong|flat|eye[\s-]?level|"
            r"frontal|failed|contradict|not\s+achieved)\b"
            r"|\beye[\s-]?level\b[^.;\n]{0,60}\binstead\s+of\b[^.;\n]{0,40}\b"
            r"(?:overhead|top[\s-]+down|bird'?s[\s-]+eye|high|low)\b",
            re.IGNORECASE,
        ),
        "The generator struggled to hold this camera angle or elevation across multiple attempts.",
        ("try_alternate_angle", "drop_portrait_ref", "try_different_model"),
    ),
    (
        "spatial_orientation",
        re.compile(
            r"\b(?:reversed?\s+(?:facing|orientation|direction|entrance|exit)|"
            r"wrong\s+(?:facing|orientation|direction|side)|"
            r"facing\s+the\s+wrong\s+(?:way|direction)|"
            r"back\s+turned[^.;\n]{0,60}\b(?:instead\s+of|facing\s+away)|"
            r"facing\s+(?:forward|the\s+camera|camera|away)[^.;\n]{0,60}\binstead\s+of\b|"
            r"(?:front|forward)[\s-]?facing\s+(?:instead\s+of|rather\s+than)\s+"
            r"(?:back|rear|turned|away)|"
            r"(?:chirality|left[\s/-]+right)\s+(?:flip|mirror|mismatch|reversed)|"
            r"front[\s-]*lit\s+instead\s+of\s+(?:a\s+)?(?:dark\s+)?silhouette|"
            r"silhouette\s+(?:is\s+)?(?:front[\s-]*lit|brightly\s+lit|inverted))\b",
            re.IGNORECASE,
        ),
        (
            "The generator repeatedly misoriented subject facing, directional layout, or "
            "silhouette lighting polarity."
        ),
        ("drop_portrait_ref", "try_alternate_angle", "try_different_model"),
    ),
    (
        "fine_prop_geometry_scale",
        re.compile(
            r"\b(?:(?:absurd|grossly\s+implausible|implausible|wrong|distorted|warped|melted|"
            r"malformed|fused|detached|floating|oversized|giant|gigantic)\s+(?:focal\s+|hero\s+)?"
            r"prop|"
            r"(?:grossly\s+implausible|implausible|absurd|gigantic|oversized|wrong)\s+"
            r"(?:prop[\s-]+to[\s-]+subject\s+|prop\s+)scale|"
            r"prop[\s-]+to[\s-]+(?:subject|prop)\s+(?:scale|fusion)|"
            r"(?:unrequested\s+)?duplicat(?:ed|ion)\s+(?:of\s+)?(?:the\s+)?(?:singular\s+)?"
            r"(?:hero\s+|focal\s+)?prop|"
            r"missing\s+(?:doors?|wheels?|halves|mechanical\s+parts?)|"
            r"(?:gutted|incomplete)\s+vehicle)\b",
            re.IGNORECASE,
        ),
        "The generator repeatedly missed fine prop geometry, attachment, or relative object scale.",
        ("targeted_edit_pass", "simplify_constraint", "try_different_model"),
    ),
    (
        "multi_constraint_count",
        re.compile(
            r"\b(?:wrong\s+(?:number|count)\s+of\s+(?:characters|people|figures|performers)|"
            r"(?:shows?|renders?|contains?|depicts?)\s+\d+\s+"
            r"(?:people|figures|persons|characters|performers)\s+instead\s+of\b|"
            r"(?:extra|duplicate|cloned|unrequested|missing|absent)\s+"
            r"(?:background\s+|foreground\s+)?(?:character|figure|person|people|performer|clone)s?|"
            r"(?:background|foreground)\s+clone|"
            r"(?:stiff|static)\s+(?:front[\s-]?facing\s+)?(?:cutout|standing)\s+pose|"
            r"arms[\s-]+at[\s-]+sides\s+instead\s+of|"
            r"(?:frozen|static)\s+(?:mid[\s-]?air\s+)?(?:hovering|levitation)|"
            r"mismatched\s+(?:gloves?|accessories?)\s+across)\b",
            re.IGNORECASE,
        ),
        (
            "The generator struggled to satisfy all simultaneous cast count, pose, or "
            "multi-constraint details in one pass."
        ),
        ("simplify_constraint", "drop_portrait_ref", "try_different_model"),
    ),
)

_MODEL_LIMIT_DESCRIPTIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    **{cat: (explanation, fixes) for cat, _pat, explanation, fixes in _MODEL_LIMIT_SPECS},
    "background_drift": (
        "The video generator repeatedly introduced unrequested background movement or entering "
        "objects instead of keeping the opening environment locked.",
        ("try_different_model", "simplify_constraint", "targeted_edit_pass"),
    ),
    "lipsync_tracking": (
        "The video generator could not sustain accurate lip-sync mouth tracking across retry "
        "attempts during this lead-vocal phrase.",
        ("try_alternate_angle", "simplify_constraint", "try_different_model"),
    ),
    "complex_timing_or_prop_manipulation": (
        _CUT_REDESIGN_SUGGESTION,
        ("simplify_constraint", "try_alternate_angle", "try_different_model"),
    ),
}

_DRIFT_INTRUDER = (
    r"(?:vehicle|car|truck|van|bus|bicycle|bike|motorcycle|pedestrian|passerby|passers[\s-]?by|"
    r"stranger|bystander|crowd|traffic)s?"
)
_DRIFT_SPOT = (
    r"(?:in(?:to)?\s+(?:the\s+)?(?:background|backdrop|distance|scene|shot)|"
    r"into\s+(?:the\s+)?frame|in\s+the\s+frame(?!\s*\d)|behind\s+the\s+"
    r"(?:singer|subject|performer|character)|from\s+(?:nowhere|off[\s-]?screen|the\s+edge)|"
    r"out\s+of\s+nowhere|mid[\s-]?(?:clip|shot))"
)
# Background drift: unrequested people/vehicles/objects entering or appearing behind the subject,
# or the set itself drifting. Every alternative is anchored on the background, a spatial cue or a
# named intruder, so face/mouth wording ("mouth appears closed while the person sings",
# "unexpected mouth motion") is never read as drift.
_BACKGROUND_DRIFT_RE = re.compile(
    r"(?:"
    # Motion verbs aimed at the background or an intruder ("a car drove into the background").
    r"\b(?:entering|enter(?:s|ed)?|approaching|passing|crossing|intrud(?:es?|ed|ing)|"
    r"walk(?:s|ed|ing)?\s+(?:into|through|across|past)|"
    r"driv(?:es?|ing)\s+(?:into|through|across|past)|drove\s+(?:into|through|across|past))\b"
    rf"[^.;\n]{{0,60}}\b(?:background|backdrop|{_DRIFT_INTRUDER})\b"
    # Appear/materialize/spawn only with a spatial anchor ("figure appeared in the background").
    r"|\b(?:appear(?:s|ed|ing)?|materializ(?:e|es|ed|ing)|spawn(?:s|ed|ing)?|"
    r"pop(?:s|ped)?\s+up)\b[^.;\n]{0,30}"
    rf"\b{_DRIFT_SPOT}"
    # A named intruder or "new ..." subject that appears/enters ("new pedestrian appears").
    rf"|\b{_DRIFT_INTRUDER}\s+(?:suddenly\s+)?(?:appear|enter|materializ|spawn|walk|drive|pass)"
    r"|\bnew(?:ly)?\s+(?:background\s+)?(?:person|people|figure|object|prop|"
    r"vehicle|car|pedestrian|passerby|crowd)s?\s+(?:suddenly\s+)?"
    r"(?:appear|enter|materializ|spawn|walk|drive|pass)"
    # The background/ambient layer itself drifting or filling with activity.
    r"|\b(?:background|ambient|peripheral)\s+(?:drift|shift|change|morph(?:ing)?|movement|"
    r"motion|activity|intrusion|crowds?|traffic|vehicles?|cars?|pedestrians?|passers?by|"
    r"figures?|people|objects?)\b[^.;\n]{0,60}\b(?:not\s+present|"
    r"absent\s+in\s+frame\s*1|unrequested|extraneous|hallucinated|spurious|distracting|"
    r"unexpected|off[\s-]+spec|entered|appeared|drifted|changed|shifted)\b"
    # Unrequested intruders; generic motion/objects count only when tied to the background.
    r"|\b(?:unrequested|extraneous|hallucinated|spurious|stray|unexpected)\b[^.;\n]{0,60}"
    rf"\b(?:{_DRIFT_INTRUDER}|(?:background|backdrop)\s+(?:person|people|figure|object|prop|"
    r"motion|movement|activity)s?)\b"
    r"|\b(?:unrequested|extraneous|hallucinated|spurious|stray|unexpected)\s+"
    r"(?:person|people|figure)s?\b[^.;\n]{0,40}\b(?:background|behind|enter|appear|walk)"
    r"|\bbackground\s+(?:setting|environment|scenery|props?)\s+"
    r"(?:drifted|changed|shifted|morphed)\b"
    r")",
    re.IGNORECASE,
)

# Conditioning and structural QC cues that preempt in-place still repair and seed-only rerolls
# so retry routes straight to typed RetryOverride levers (unbind_props, drop_plate, camera_move,
# restart_still) before burning attempts on the same broken conditioning inputs.
_CONDITIONING_FAILURE_RE = re.compile(
    r"(?:"
    r"\b(?:unrequested|unwanted|duplicat(?:ed|es|ion)|extra|spurious|hallucinated|stray|"
    r"persistent|reappearing)\b[^.;\n]{0,40}\b(?:hero\s+|focal\s+|bound\s+|attached\s+)?"
    r"props?\b"
    r"|\bprops?\b[^.;\n]{0,40}\b(?:duplicat(?:ed|ion)|conflict(?:s|ing)?|persists?|"
    r"reappears?|contradicts?|unwanted|unrequested)\b"
    r"|\b(?:location|set|background)\s+plate\b[^.;\n]{0,50}\b(?:geometry|perspective|layout|"
    r"direction|mismatch|contradict|clash|wrong)\b"
    r"|\b(?:plate\s+geometry|plate\s+perspective|geometry\s+clash|perspective\s+clash|"
    r"architecture\s+contradicts?|wrong\s+(?:direction|slope|elevation)\s+of\s+travel)\b"
    r"|\b(?:camera\s+(?:motion|movement|pan|tilt|zoom|pull[\s-]?back|orbit|drift)|"
    r"pull(?:s|ing)?\s+back|zoom(?:s|ing)?\s+out|tilt(?:s|ing)?\s+up)\b[^.;\n]{0,60}"
    r"\b(?:morph(?:s|ed|ing)?|warp(?:s|ed|ing)?|melt(?:s|ed|ing)?|distort(?:s|ed|ing)?|"
    r"drift(?:s|ed|ing)?|reveal(?:s|ed|ing)?|clip(?:s|ped|ping)?|hallucinat(?:es?|ed|ing)|"
    r"unrequested|contradicts?)\b"
    r"|\b(?:warped|melted|morphed|distorted)\s+(?:during|from|by)\s+(?:the\s+)?camera\s+"
    r"(?:motion|movement|pan|tilt|orbit|pull|zoom)\b"
    r")",
    re.IGNORECASE,
)
_LIPSYNC_TRACKING_RE = re.compile(
    r"\b(?:lip[\s-]?sync|mouth\s+(?:did\s+not\s+open|remained\s+closed|closed|movement|"
    r"tracking|sync)|jaw\s+(?:did\s+not|remained)|sync\s+correlation|audio[\s-]+mouth|"
    r"face\s+not\s+tracked|no\s+face\s+detected)\b",
    re.IGNORECASE,
)
_cp, _w = prompts._cp, prompts._w
_RM = {
    "un": "unintended|unrequested|unwanted|spurious",
    "st": "stack+ed|pile|tower|dominoes|crate+s|box+es|book+s|cup+s|glass+es|chair+s|block+s",
    "cv": "shov~e,es,ing|push+es,ing|slap+s,ping|punch+es,ing|catch+es,ing|wrestl~e,es,ing",
}
_STATIC_MISSED_PATS = _cp("camera remained|stayed|stay+s|is static|still|locked")
_DRIFT_SIMPLE_PATS = _cp("""$un ?camera drift|zoom|pan+ning|tilt+ing|dolly|pushin|pullback|orbit|
movement|motion; $un ?camera push -in; $un ?camera pull -back; $un ?camera scale drift;
$un ?camera framing drift|shift; dolly|zoom overshoot; scale drift""", _RM)  # fmt: skip
_DRIFT_CAM_PATS = _cp("""camera|framing drift+s,ed,ing|wander+s,ed,ing|creep+s,ing|shift+s,ed,ing|
pan+s,ned,ning|tilt+s,ed,ing|dolly+ing|dollies|mov~e,es,ed; camera|framing zoom+s,ed,ing in|out""")
_DRIFT_NEG_PATS = _cp("requested|missing|absent; was requested; remained static")
_LOCKED_CAM_PATS = _cp("lockedoff camera; locked -off camera")
_LOCKED_DRIFT_PREFIXES = ("drift", "mov", "pan", "tilt", "zoom", "shift", "fail", "broke")
_POUR_THROW_VERBS = _w("pour+s,ing spill+s,ing splash+es,ing dump+s,ing throw+s,ing toss+es,ing")
_POUR_TGT_PATS = _cp("him|her|them|his|their|someone; each other; the other")
_PASS_TGT_PATS = _cp("him|her|them|another; each other")
_CONTACT_PATS = _cp("""$cv him|her|them; $cv each other; $cv one another;
multi -hand handoff|exchange|pass""", _RM)  # fmt: skip
_HAND_PATS = _cp("""hand -to -hand; hand+s,ing over|off; hand+s,ing it|them over|off;
hand+s,ing a|an|the @a over|off""")
_FINE_MOTOR_PATS = _cp("""tying|ties|unties|untying|thread+s,ing|button+s,ing|unbutton+s,ing|
unlock+s,ing|juggl~e,es,ing|assembl~e,es,ing|disassembl~e,es,ing; push+es,ing|toppl~e,es,ing|
balanc~e,es,ing|unstack+s,ing|stack+s,ing ?over ?a|the $st; knock+s,ing over ?over ?a|the $st;
pour+s,ing|spill+s,ing ?a|the wine|water|coffee|tea|liquid|paint|ink|drink|champagne|juice|milk|
oil; pick+s,ing a|the lock; fold+s,ing origami; intricate finger|hand|prop""", _RM)  # fmt: skip
_HAND_NOUN_PREFIXES = _w("""a the my his her their its one both left right own bare open free
clenched two hold+s,ing plac~e,es,ing lift+s,ing rais~e,es,ing tak~e,es,ing keep+s,ing put+s,ting
rest+s,ing lay+s,ing wav~e,es,ing""")
_COMPLEX_NEGATION_WORDS = _w("no not never without avoid avoiding")


def is_camera_or_framing_drift_failure(qc: QCReport | None) -> bool:
    """True when video QC failed due to unintended camera or framing drift."""
    if qc is None or qc.passed:
        return False
    ma = prompts._match_any
    for c in qc.failed_checks:
        if not c.hard or is_vision_unverified_check(c):
            continue
        if c.name in ("camera_stability", "framing_drift"):
            return True
        text = f"{c.detail or ''} {c.fix_hint or ''}".strip()
        if c.name not in ("vision_spec", "vision_artifacts", "temporal") or not text:
            continue
        toks = prompts._tokenize(text)
        if any(ma(toks, i, _STATIC_MISSED_PATS) for i in range(len(toks))):
            continue
        for i in range(len(toks)):
            ek = ma(toks, i, _DRIFT_CAM_PATS)
            if ma(toks, i, _DRIFT_SIMPLE_PATS) or (ek and not ma(toks, ek, _DRIFT_NEG_PATS, True)):
                return True
            if ck := ma(toks, i, _LOCKED_CAM_PATS):
                ce = toks[ck - 1][2]
                for tw, ts, _, _ in toks[ck:]:
                    if ts - ce > 50 or set(text[ce:ts]) & set(".;\n"):
                        break
                    if tw.startswith(_LOCKED_DRIFT_PREFIXES):
                        return True
    return False


def max_static_pinned_shots(total_shots: int, max_share: float = 0.20) -> int:
    """Maximum shots allowed to use FLF2V same-frame static camera pinning."""
    bad = total_shots <= 0 or isinstance(max_share, bool) or not math.isfinite(max_share)
    if bad or max_share <= 0.0:
        return 0
    return min(total_shots, int(math.floor(total_shots * min(1.0, float(max_share)) + 1e-9)))


def evaluate_flf2v_static_pin(
    shot: Shot, manifest: Manifest | None, *, max_share: float = 0.20
) -> tuple[bool, str]:
    """Check all mandatory guardrails for FLF2V same-frame static camera pinning."""
    if shot.type is ShotType.LIPSYNC or shot.requires_audio_input:
        return False, "never pin active lip-sync or audio-driven shots"
    has_g = bool((shot.end_frame_path or "").strip() or (shot.driving_video or "").strip())
    if has_g or shot.camera_path_zoom is not None:
        return False, "shot already specifies an end frame, driving video, or zoom guide"
    locked = prompts.is_locked_off_non_locomotion_shot
    if not locked(shot):
        return False, "never pin locomotion or dynamic-camera shots"
    if manifest is None:
        return True, "ok"
    cap = max_static_pinned_shots(len(manifest.shots), max_share)
    if cap <= 0:
        return False, f"per-song static pin cap is 0 ({max_share:.0%} of {len(manifest.shots)})"

    def _active(s: Shot) -> bool:
        ov, sel = s.video.retry_override, s.video.selected
        return bool((ov and ov.flf2v_static_pin) or (sel and sel.params.get("flf2v_static_pin")))

    used = sum(1 for s in manifest.shots if s.id != shot.id and _active(s))
    if not _active(shot):
        for s in manifest.shots:
            if s.id == shot.id:
                if shot.flf2v_static_pin:
                    break
                continue
            pend = s.flf2v_static_pin and not _active(s) and s.video.status != AssetStatus.PASSED
            if pend and not (s.end_frame_path or "").strip() and locked(s):
                used += 1
    if used >= cap:
        return False, f"per-song static pin cap reached ({used}/{cap}, {max_share:.0%})"
    return True, "ok"


def is_complex_timing_or_prop_motion(
    shot: Shot, *, motion_text: str | None = None
) -> tuple[bool, str | None]:
    """Detect multi-actor timing or complex fine-motor prop manipulation prone to reroll waste."""
    text = motion_text if motion_text is not None else prompts._effective_motion_text(shot)
    if not text:
        return False, None
    toks, ma = prompts._tokenize(text), prompts._match_any

    def _pre(pos: int) -> list[str]:
        return prompts._alpha_words(prompts._last_segment(text[max(0, pos - 32) : pos], ".!?;:\n"))

    def _win(i: int, span: int, preps: tuple[str, ...], tgt: tuple[prompts._Phrase, ...]) -> bool:
        end = toks[i][2]
        if end >= len(text) or not text[end].isspace():
            return False
        ws = end
        while ws < len(text) and text[ws] in " \t\r":
            ws += 1
        for j in range(i + 1, len(toks)):
            if toks[j][1] - ws > span or set(text[ws : toks[j][1]]) & set(".;,\n"):
                break
            if toks[j][0] in preps and ma(toks, j + 1, tgt, True):
                return True
        return False

    for i, (w, start, end, _) in enumerate(toks):
        hit, rej = False, False
        if w in _POUR_THROW_VERBS:
            hit = _win(i, 36, ("on", "onto", "over", "at"), _POUR_TGT_PATS)
        elif w in ("pass", "passes", "passing"):
            hit = _win(i, 28, ("to", "between"), _PASS_TGT_PATS)
        elif ma(toks, i, _CONTACT_PATS):
            hit = True
        elif ma(toks, i, _HAND_PATS):
            hit, rej = True, w in ("hand", "hands") and end < len(text) and text[end].isspace()
        ws = _pre(start) if hit else []
        if hit and not (set(ws[-3:]) & _COMPLEX_NEGATION_WORDS) and not (
            rej and ws and ws[-1] in _HAND_NOUN_PREFIXES
        ):  # fmt: skip
            return True, "multi_actor_timing"
    fine = any(
        ma(toks, i, _FINE_MOTOR_PATS) and not (set(_pre(s)[-3:]) & _COMPLEX_NEGATION_WORDS)
        for i, (_, s, _, _) in enumerate(toks)
    )
    return (True, "complex_prop_manipulation") if fine else (False, None)


def model_limit_info(category: str) -> ModelLimitInfo | None:
    """Build a structured ModelLimitInfo payload for a normalized limit category."""
    entry = _MODEL_LIMIT_DESCRIPTIONS.get(category)
    if entry is None:
        return None
    explanation, fixes = entry
    return ModelLimitInfo(
        category=category,
        label="Model Limit",
        explanation=explanation,
        suggested_fixes=list(fixes),
    )


def is_background_drift_failure(qc: QCReport | None) -> bool:
    """True when hard vision_spec/vision_artifacts failed on background drift or intrusion."""
    if qc is None or qc.passed:
        return False
    for check in qc.failed_checks:
        if not check.hard or check.name not in ("vision_spec", "vision_artifacts"):
            continue
        if is_vision_unverified_check(check):
            continue
        text = f"{check.detail or ''} {check.fix_hint or ''}".strip()
        if text and _BACKGROUND_DRIFT_RE.search(text):
            return True
    return False


def classify_video_lipsync_failure(
    qc: QCReport | None,
) -> Literal["background_drift", "mixed", "lipsync_tracking", "other"] | None:
    """Classify a failed video QC report as background drift vs lip-sync tracking failure."""
    if qc is None or qc.passed:
        return None
    bg_drift = is_background_drift_failure(qc)
    ls_fail = any(
        c.hard and c.name in ("lipsync", "face_present") for c in qc.failed_checks
    ) or any(
        c.hard and _LIPSYNC_TRACKING_RE.search(f"{c.detail or ''} {c.fix_hint or ''}")
        for c in qc.failed_checks
    )
    if bg_drift and ls_fail:
        return "mixed"
    if bg_drift:
        return "background_drift"
    if ls_fail:
        return "lipsync_tracking"
    return "other"


def is_vision_unverified_check(check: CheckResult) -> bool:
    """True when a vision check failed only because the vision model could not verify the asset."""
    return check.metrics.get("vision_unverified", 0.0) >= 0.5


def is_vision_unretryable_failure(qc: QCReport | None) -> bool:
    """True when every hard failure is a vision check the run's disabled judge cannot verify.

    A new generation would hit the same disabled judge and fail the same way, so retrying only
    burns generation budget; the asset should go straight to review instead.
    """
    if qc is None or qc.passed:
        return False
    hard_failed = [c for c in qc.failed_checks if c.hard]
    return bool(hard_failed) and all(
        is_vision_unverified_check(c) and c.metrics.get("vision_judge_disabled", 0.0) >= 0.5
        for c in hard_failed
    )


def classify_model_limit_failure(qc: QCReport | None) -> str | None:
    """Classify hard vision_spec/vision_artifacts failures into a persistent limit category."""
    if qc is None or qc.passed:
        return None
    vision_hard = [
        c
        for c in qc.failed_checks
        if c.hard
        and c.name in ("vision_spec", "vision_artifacts")
        and not is_vision_unverified_check(c)
    ]
    if not vision_hard:
        return None
    text = " ".join(
        part.strip()
        for check in vision_hard
        for part in (check.detail, check.fix_hint or "")
        if part and part.strip()
    )
    if not text:
        return None
    for category, pattern, _explanation, _fixes in _MODEL_LIMIT_SPECS:
        if pattern.search(text):
            return category
    return None


def detect_model_limit(state: AssetState, *, after_fallback: bool = False) -> ModelLimitInfo | None:
    """Return ModelLimitInfo when 2 consecutive attempts fail with the same persistent limit."""
    prior = [
        a
        for a in state.pass_attempts(after_fallback=after_fallback)
        if a.number > state.strategy_reset_through
    ]
    if len(prior) < 2:
        return None
    prev, last = prior[-2], prior[-1]
    if prev.error is not None or last.error is not None:
        return None
    prev_cat = classify_model_limit_failure(prev.qc)
    if prev_cat is not None:
        if classify_model_limit_failure(last.qc) != prev_cat:
            return None
        return model_limit_info(prev_cat)
    if (
        is_background_drift_failure(prev.qc)
        and is_background_drift_failure(last.qc)
        and any(
            a.strategy is RetryStrategy.REWRITE_PROMPT
            or "strict background lock:" in (a.prompt or "").lower()
            for a in prior
        )
    ):
        return model_limit_info("background_drift")
    return None


# One pattern serves both section tests: a ``pre``/``post`` prefix marks a transitional section
# (never hero), while an unprefixed ``drop``/``climax`` marks a hero section.
_HERO_SECTION_WORD_RE = re.compile(
    r"\b(?:(pre|post)[\s-]*)?(chorus|hook|refrain|drop|climax)\b", re.IGNORECASE
)
_HERO_INTENSITY_MIN = 0.85


def is_hero_shot(shot: Shot, *, opening_seconds: float = 0.0) -> bool:
    """True when ``shot`` qualifies for hero-only profile escalations.

    Matches shots explicitly tagged ``workflow_class='hero'``, opening hook shots inside
    ``opening_seconds``, high-intensity centerpieces (``intensity >= 0.85``), or close-up /
    medium-close shots in a chorus, hook, refrain, drop, or climax section (excluding
    transitional pre-/post-chorus or pre-drop sections).
    """
    if shot.workflow_class == "hero":
        return True
    if opening_seconds > 0.0 and shot.is_opening_at(opening_seconds):
        return True
    raw_intensity = shot.intensity
    if (
        not isinstance(raw_intensity, bool)
        and isinstance(raw_intensity, (int, float))
        and math.isfinite(float(raw_intensity))
        and float(raw_intensity) >= _HERO_INTENSITY_MIN
    ):
        return True
    if shot.framing not in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
        return False
    sec = (shot.section or "").strip()
    if not sec:
        return False
    section_words = list(_HERO_SECTION_WORD_RE.finditer(sec))
    if any(m.group(1) for m in section_words):
        return False
    from mvdirector.audio.lyrics import is_hook_section

    return bool(
        is_hook_section(sec)
        or any(m.group(2).casefold() in ("drop", "climax") for m in section_words)
    )


def _refusal_allowed_targets(
    prior: Sequence[Attempt],
    rule_list: Sequence[ProfileEscalationRule],
) -> set[str] | None:
    """Return allowed escalation targets constrained by prior explicit refusal-only rules.

    Takes the union of matching refusal-only rules per refused attempt so rule ordering never hides
    hero targets, then intersects across distinct refused attempts so a later QC failure never
    bounces back into a same-vendor profile bypassed on refusal.
    """
    refusal_allowed: set[str] | None = None
    for att in prior:
        if not is_content_refusal_error(att.error) or att.profile_id is None:
            continue
        attempt_targets: set[str] = set()
        for rule in rule_list:
            if rule.from_profile in ("*", att.profile_id) and list(rule.on_failed_checks) == [
                "content_refusal"
            ]:
                attempt_targets.update(rule.to_profiles)
        if attempt_targets:
            refusal_allowed = (
                attempt_targets if refusal_allowed is None else (refusal_allowed & attempt_targets)
            )
    return refusal_allowed


def select_escalation_profile(
    state: AssetState,
    rules: Iterable[ProfileEscalationRule],
    current_profile_id: str | None,
    available_profiles: Collection[str],
    *,
    after_fallback: bool = False,
    policy_allows: Callable[[str], bool] | None = None,
    capability_check: Callable[[str], bool] | None = None,
    is_hero: bool = False,
) -> str | None:
    """Pick the first eligible escalation profile after matching QC failures or refusals."""
    prior = [
        a
        for a in state.pass_attempts(after_fallback=after_fallback)
        if a.number > state.strategy_reset_through
    ]
    if not prior:
        return None

    latest = prior[-1]
    latest_refused = is_content_refusal_error(latest.error)

    # Profiles that already ran cleanly OR refused content should not be re-entered.
    visited = {
        a.profile_id
        for a in prior
        if a.profile_id is not None and (a.error is None or is_content_refusal_error(a.error))
    }
    if current_profile_id is not None:
        visited.add(current_profile_id)

    rule_list = [rule for rule in rules if not (getattr(rule, "hero_only", False) and not is_hero)]
    refusal_allowed = _refusal_allowed_targets(prior, rule_list)

    def _first_eligible(candidates: Iterable[str]) -> str | None:
        for cand in candidates:
            if (
                cand not in visited
                and cand in available_profiles
                and (refusal_allowed is None or cand in refusal_allowed)
                and (policy_allows is None or policy_allows(cand))
                and (capability_check is None or capability_check(cand))
            ):
                return cand
        return None

    if latest_refused:
        refused_pid = latest.profile_id
        for rule in rule_list:
            trigger_checks = set(rule.on_failed_checks)
            matches_from = rule.from_profile in ("*", current_profile_id, refused_pid)
            explicit_refusal = matches_from and "content_refusal" in trigger_checks
            in_chain = (
                refused_pid is not None
                and refused_pid in rule.to_profiles
                and rule.from_profile in ("*", current_profile_id)
            )
            if not (explicit_refusal or in_chain):
                continue
            candidates = (
                rule.to_profiles[rule.to_profiles.index(refused_pid) + 1 :]
                if refused_pid is not None and refused_pid in rule.to_profiles
                else rule.to_profiles
            )
            cand = _first_eligible(candidates)
            if cand is not None:
                return cand
        return None

    last_qc_attempt = next((a for a in reversed(prior) if a.qc is not None), None)
    if last_qc_attempt is None or last_qc_attempt.qc is None:
        return None
    last_failed = {
        check.name
        for check in last_qc_attempt.qc.failed_checks
        if not is_vision_unverified_check(check)
    }
    if not last_failed:
        return None

    for rule in rule_list:
        in_chain = current_profile_id is not None and current_profile_id in rule.to_profiles
        if rule.from_profile not in ("*", current_profile_id) and not in_chain:
            continue
        trigger_checks = set(rule.on_failed_checks)
        if not (last_failed & trigger_checks):
            continue
        if not in_chain:
            matching_failures = sum(
                1
                for attempt in prior
                if attempt.error is None
                and attempt.qc is not None
                and any(
                    check.name in trigger_checks and not is_vision_unverified_check(check)
                    for check in attempt.qc.failed_checks
                )
            )
            if matching_failures < rule.min_failures:
                continue
        candidates = (
            rule.to_profiles[rule.to_profiles.index(current_profile_id) + 1 :]
            if in_chain and current_profile_id is not None
            else rule.to_profiles
        )
        cand = _first_eligible(candidates)
        if cand is not None:
            return cand
    return None


def is_escalation_chain_exhausted(
    state: AssetState,
    rules: Iterable[ProfileEscalationRule],
    current_profile_id: str | None,
    available_profiles: Collection[str],
    *,
    after_fallback: bool = False,
    policy_allows: Callable[[str], bool] | None = None,
    capability_check: Callable[[str], bool] | None = None,
    is_hero: bool = False,
) -> bool:
    """True when an ``exhaust_after_chain`` rule tried every eligible target without passing."""
    prior = [
        a
        for a in state.pass_attempts(after_fallback=after_fallback)
        if a.number > state.strategy_reset_through
    ]
    if not prior:
        return False
    latest = prior[-1]
    if latest.qc is not None and latest.qc.passed:
        return False
    if latest.error is not None and not is_content_refusal_error(latest.error):
        return False

    visited = {
        a.profile_id
        for a in prior
        if a.profile_id is not None and (a.error is None or is_content_refusal_error(a.error))
    }
    if current_profile_id is not None:
        visited.add(current_profile_id)

    rule_list = [rule for rule in rules if not (getattr(rule, "hero_only", False) and not is_hero)]
    # Never declare the escalation chain exhausted while any eligible rule still offers a next tier.
    if (
        select_escalation_profile(
            state,
            rule_list,
            current_profile_id,
            available_profiles,
            after_fallback=after_fallback,
            policy_allows=policy_allows,
            capability_check=capability_check,
            is_hero=is_hero,
        )
        is not None
    ):
        return False

    refusal_allowed = _refusal_allowed_targets(prior, rule_list)
    latest_refused = is_content_refusal_error(latest.error)
    last_failed = (
        {check.name for check in latest.qc.failed_checks if not is_vision_unverified_check(check)}
        if latest.qc is not None
        else set()
    )

    for rule in rule_list:
        if not rule.exhaust_after_chain:
            continue
        trigger_checks = set(rule.on_failed_checks)
        if latest_refused:
            if (
                "content_refusal" not in trigger_checks
                and latest.profile_id not in rule.to_profiles
            ):
                continue
        elif last_failed and not (last_failed & trigger_checks):
            continue
        eligible_targets = [
            cand
            for cand in rule.to_profiles
            if cand in available_profiles
            and (cand in visited or refusal_allowed is None or cand in refusal_allowed)
            and (policy_allows is None or policy_allows(cand))
            and (capability_check is None or capability_check(cand))
        ]
        if not eligible_targets or latest.profile_id not in eligible_targets:
            continue
        if all(cand in visited for cand in eligible_targets):
            return True
    return False


def _coerce_framing_optional(value: Any) -> Framing | None:
    if value is None or isinstance(value, Framing):
        return value
    if not isinstance(value, str):
        return None
    norm = value.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "cu": Framing.CLOSE_UP,
        "closeup": Framing.CLOSE_UP,
        "close_up": Framing.CLOSE_UP,
        "mcu": Framing.MEDIUM_CLOSE,
        "medium_closeup": Framing.MEDIUM_CLOSE,
        "medium_close_up": Framing.MEDIUM_CLOSE,
        "medium_close": Framing.MEDIUM_CLOSE,
        "ms": Framing.MEDIUM,
        "medium": Framing.MEDIUM,
        "medium_shot": Framing.MEDIUM,
        "ws": Framing.WIDE,
        "wide": Framing.WIDE,
        "wide_shot": Framing.WIDE,
    }
    if norm in aliases:
        return aliases[norm]
    try:
        return Framing(norm)
    except ValueError:
        return None


class RetryAction(BaseModel):
    """Structured retry action returned by the retry LLM or deterministic fallback."""

    model_config = ConfigDict(extra="ignore")

    unbind_props: list[str] = Field(default_factory=list)
    drop_plate: bool | None = None
    plate_angle: PlateAngle | None = None
    framing: Framing | None = None
    face_visibility: FaceVisibilityMode | None = None
    camera_move: CameraMove | None = None
    restart_still: bool = False
    restart_note: str | None = None
    escalate_profile: bool = False
    still_scene: str | None = None
    motion_action: str | None = None
    motion_facts: MotionFactsReply | None = Field(
        default=None,
        description=(
            "Optional typed facts describing what the rewritten still_scene / motion_action stages."
        ),
    )
    reason: str = ""

    @field_validator("motion_facts", mode="before")
    @classmethod
    def _tolerate_motion_facts(cls, value: object) -> object:
        return value if isinstance(value, (dict, MotionFactsReply)) else None

    @field_validator("unbind_props", mode="before")
    @classmethod
    def _coerce_unbind_props(cls, value: Any) -> list[str]:
        if value is None:
            return []
        raw_items = (
            [value]
            if isinstance(value, str)
            else list(value)
            if isinstance(value, (list, tuple, set))
            else []
        )
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            if not isinstance(item, str):
                continue
            cand = item.strip()
            if not cand or len(cand) > 64:
                continue
            try:
                validate_safe_id(cand, "prop id")
            except ValueError:
                continue
            key = cand.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(cand)
                if len(cleaned) >= 32:
                    break
        return cleaned

    @field_validator("plate_angle", mode="before")
    @classmethod
    def _coerce_plate_angle(cls, value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        norm = value.strip().lower()
        return norm if norm in _ALLOWED_PLATE_ANGLES else None

    @field_validator("framing", mode="before")
    @classmethod
    def _coerce_framing(cls, value: Any) -> Framing | None:
        return _coerce_framing_optional(value)

    @field_validator("face_visibility", mode="before")
    @classmethod
    def _coerce_face_visibility(cls, value: Any) -> FaceVisibilityMode | None:
        if value is None or isinstance(value, FaceVisibilityMode):
            return value
        return parse_face_visibility(value) if isinstance(value, str) else None

    @field_validator("camera_move", mode="before")
    @classmethod
    def _coerce_camera_move(cls, value: Any) -> CameraMove | None:
        if value is None or isinstance(value, CameraMove):
            return value
        return parse_camera_move(value) if isinstance(value, str) else None

    @field_validator("still_scene", "motion_action", "restart_note", mode="before")
    @classmethod
    def _coerce_optional_text(cls, value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        cleaned = " ".join(value.split()).strip()
        return cleaned or None

    @field_validator("reason", mode="before")
    @classmethod
    def _coerce_reason(cls, value: Any) -> str:
        if not isinstance(value, str):
            return ""
        return " ".join(value.split()).strip()

    @field_validator("restart_still", "escalate_profile", mode="before")
    @classmethod
    def _coerce_bool_flag(cls, value: Any) -> bool:
        return value if isinstance(value, bool) else False

    @field_validator("drop_plate", mode="before")
    @classmethod
    def _coerce_optional_bool_flag(cls, value: Any) -> bool | None:
        return value if isinstance(value, bool) else None


def is_conditioning_or_structural_failure(qc: QCReport | None, kind: AssetKind) -> bool:
    """True when QC reports a conditioning/structural defect that should preempt repair/new_seed."""
    if qc is None or qc.passed:
        return False
    if kind is AssetKind.VIDEO and is_background_drift_failure(qc):
        return True
    for check in qc.failed_checks:
        if is_vision_unverified_check(check):
            continue
        if check.metrics.get("conditioning_defect", 0.0) >= 0.5:
            return True
        text = f"{check.detail or ''} {check.fix_hint or ''}".strip()
        if text and _CONDITIONING_FAILURE_RE.search(text):
            return True
    return False


_PROMPT_FAILURE_CHECKS = frozenset(
    {
        "vision_spec",
        "no_people",
        "face_framing",
        "face_present",
        "face_presence",
        "lipsync",
        "motion_smoothness",
        "color_exposure_drift",
        "mouth_leak",
    }
)


def _is_prompt_failure_check(check: CheckResult) -> bool:
    """True when a failed check is best fixed by rewriting the prompt before new seeds."""
    if is_vision_unverified_check(check):
        return False
    if check.name in _PROMPT_FAILURE_CHECKS:
        return True
    if _has_structural_still_failure((check,)):
        return True
    return (
        check.name == "temporal" and check.hard and "almost static" in (check.detail or "").lower()
    )


_REPAIRABLE_STILL_CHECKS = frozenset(
    {
        "vision_spec",
        "vision_artifacts",
        "no_people",
        "vision_character",
        "vision_trademark",
        "hand_anatomy_crop",
    }
)
_REPAIRABLE_CHARACTER_MIN_SCORE = 0.25
_PLATEAU_MIN_SCORE_GAIN = 0.03
_STRUCTURAL_REPAIR_BLOCK_RE = re.compile(
    r"\b(?:"
    r"(?:eye[\s-]level|low|high|rear|front[\s-]facing|frontal|straight[\s-]on)\b[^.;\n]{0,40}"
    r"\b(?:instead\s+of|rather\s+than)\b[^.;\n]{0,50}"
    r"\b(?:angle|view|perspective|overhead|top[\s-]down|oblique|three[\s-]quarter|3/4|side|"
    r"elevation|height|behind|turned|turning|profile|walking\s+away)|"
    r"wrong\s+(?:camera\s+)?(?:angle|elevation|height|distance|framing|perspective|composition)|"
    r"rather\s+than\s+(?:the\s+)?(?:specified|requested)\s+(?:side|three[\s-]quarter|3/4|high|low)\s+(?:angle|view)|"
    r"(?:cutout|pasted[\s-]*(?:on|onto|in)|sticker[\s-]*like|composited\s+(?:cutout|onto))|"
    r"(?:stiff|rigid|flat|awkward|frozen|copied|studio)\s+(?:front[\s-]*facing|frontal|reference(?:[\s-]+sheet)?)\s+pose|"
    r"copied\s+(?:the\s+)?reference\s+(?:sheet\s+)?pose|"
    r"(?:front[\s-]*lit|brightly\s+lit|fully\s+(?:lit|illuminated)(?:\s+from\s+the\s+front)?|"
    r"directly\s+illuminated|visible\s+facial\s+features)\b[^.;\n]{0,60}"
    r"\b(?:instead\s+of|rather\s+than|in\s+(?:a|the))\b[^.;\n]{0,40}\bsilhouette|"
    r"silhouette\s+(?:is\s+)?(?:front[\s-]*lit|brightly\s+lit|illuminated|inverted|missing|absent|not\s+dark)|"
    r"not\s+(?:a\s+)?(?:dark\s+|backlit\s+)?silhouette|"
    r"(?:inverted|wrong)\s+(?:silhouette\s+)?lighting\s+polarity|"
    r"framing\s+is\s+(?:a\s+)?(?:wider|tighter|closer|medium|wide|extreme\s+wide|full[\s-]body)"
    r"\b[^.;\n]{0,40}\b(?:instead\s+of|rather\s+than)|"
    r"(?:close[\s-]?up|medium(?:\s+close)?|wide|full[\s-]body|establishing)\s+"
    r"(?:shot|view|framing)?\s*(?:instead\s+of|rather\s+than)\s+"
    r"(?:a\s+)?(?:close[\s-]?up|medium|wide|extreme\s+wide|full[\s-]body|establishing|overhead|macro)|"
    r"(?:framed|closer)\s+and\s+larger\b[^.;\n]{0,40}\brather\s+than|"
    r"shows?\s+full\s+body\s+rather\s+than|"
    r"tight\s+framing\s+reduces|"
    r"too\s+(?:tight|close|large|far|distant)\s+for\s+(?:a\s+)?(?:wide|medium|full[\s-]body|establishing|close[\s-]?up)|"
    r"(?:head|face|feet|legs|body)\s+(?:is|are)\s+(?:cropped\s+out|cut\s+off)|"
    r"framed\s+directly\s+from\s+behind|"
    r"(?:facing\s+forward|facing\s+the\s+camera|looking\s+(?:straight\s+)?(?:at|into)\s+the\s+camera)"
    r"\b[^.;\n]{0,40}\b(?:instead\s+of|rather\s+than)|"
    r"(?:duplicate[sd]?|cloned?|extra|unrequested|spurious)\s+(?:[a-z]+(?:-[a-z]+)?\s+){0,2}"
    r"(?:character|person|performer|singer|vocalist|figure|man|woman|subject|people|figures)s?|"
    r"(?:second|two|multiple|only\s+one)\s+(?:[a-z]+(?:-[a-z]+)?\s+){0,2}"
    r"(?:character|person|performer|singer|vocalist|figure|people|figures)s?"
    r"\b[^.;\n]{0,40}\b(?:instead\s+of|rather\s+than|appear|present|visible)|"
    r"(?:character|performer|singer|vocalist|subject|person)\s+(?:is\s+)?"
    r"(?:missing|absent|not\s+(?:visible|present|in\s+frame))|"
    r"(?:missing|absent)\s+(?:lead\s+|secondary\s+|co[\s-]?)?(?:character|performer|singer|vocalist|subject)|"
    r"wrong\s+(?:number|count)\s+of\s+(?:characters|people|performers|singers|figures)|"
    r"wardrobe(?:\s+state)?\s+(?:mismatch|discrepancy)|"
    r"(?:hero|focal)\s+prop\b[^.;\n]{0,40}\b(?:is\s+)?missing|"
    r"missing\s+from\s+the\s+(?:[a-z]+(?:\s+[a-z]+)?)|"
    r"(?:plain|blank|solid|flat|empty)\s+(?:(?:off[\s-]?white|white|dark\s+gray|dark\s+grey|"
    r"light\s+gray|light\s+grey|gray|grey|black|neutral|seamless)\s+){0,2}studio\s+"
    r"(?:background|backdrop)|"
    r"studio\s+(?:background|backdrop)\s+(?:instead\s+of|rather\s+than)|"
    r"(?:plain|blank|solid)\s+(?:off[\s-]?white|white|dark\s+gray|dark\s+grey|gray|grey)\s+"
    r"(?:background|backdrop)\s+(?:instead\s+of|rather\s+than)"
    r")\b",
    re.IGNORECASE,
)
_STRUCTURAL_FIX_HINT_RE = re.compile(
    r"\b(?:"
    r"pull\s+(?:the\s+)?camera\s+back"
    r"|step\s+back\s+to\s+a\s+wide"
    r"|zoom\s+(?:out|in)"
    r"|reframe\s+(?:as|to|into)\s+(?:a|an)\s+(?:wide|close[\s-]?up|medium|overhead|full[\s-]body)"
    r"|shoot\s+from\s+(?:a\s+)?(?:high|low|overhead|top[\s-]down|rear|side|behind)"
    r"|change\s+(?:the\s+)?(?:camera\s+(?:angle|elevation|distance|height)|framing\s+to|pose\s+from)"
    r"|render\s+(?:as|in)\s+(?:a\s+)?(?:dark|backlit)\s+silhouette"
    r"|remove\s+(?:the\s+)?(?:duplicate|second|extra)\s+(?:character|person|performer|singer|figure)"
    r"|add\s+(?:the\s+)?missing\s+(?:character|performer|singer)"
    r")\b",
    re.IGNORECASE,
)


_EMPTY_SCORE_ONLY_DETAIL_RE = re.compile(
    r"^vision_(?:spec|artifacts|character)\s+score\s+[0-9.]+\s+below\s+threshold\s+[0-9.]+$",
    re.IGNORECASE,
)


def _is_unactionable_score_only_failure(failed_checks: Sequence[CheckResult]) -> bool:
    """True when every failed check is only a bare threshold-miss string with no defect/hint."""
    return bool(failed_checks) and all(
        not (check.fix_hint or "").strip()
        and bool((check.detail or "").strip())
        and _EMPTY_SCORE_ONLY_DETAIL_RE.fullmatch(check.detail.strip()) is not None
        for check in failed_checks
    )


def _has_structural_still_failure(failed_checks: Sequence[CheckResult]) -> bool:
    """True when a failed still needs fresh framing/angle/lighting/pose rather than an edit."""
    for check in failed_checks:
        if check.metrics.get("structural_defect", 0.0) >= 0.5:
            return True
        if check.detail and _STRUCTURAL_REPAIR_BLOCK_RE.search(check.detail):
            return True
        if check.fix_hint and _STRUCTURAL_FIX_HINT_RE.search(check.fix_hint):
            return True
    return False


# Knuth's 32-bit multiplicative hashing stride keeps sequential retry seeds well-dispersed inside
# 32-bit unsigned/signed bounds (some video workflows truncate 64-bit seeds mod 2**32;
# inspired by JavaDerek/music-video-pipeline workflow_graph.py).
_KNUTH_SEED_STRIDE = 2654435761
_SEED_MODULUS = 2**31 - 1


def knuth_seed(base_seed: int, step: int) -> int:
    """Derive a well-dispersed positive 31-bit seed using Knuth's multiplicative stride."""
    return (int(base_seed) + int(step) * _KNUTH_SEED_STRIDE) % _SEED_MODULUS


def _edit_fingerprint(field_name: str, value: str) -> str:
    """Stable, bounded fingerprint for anti-oscillation structural QC edit tracking."""
    norm = " ".join(value.split()).lower()
    if len(norm) <= 160:
        return f"{field_name}={norm}"
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    return f"{field_name}=sha256:{digest}"


_GENERIC_REDO_NOTE_RE = re.compile(
    r"^regenerate\s+(?:video(?:\s+clip)?|still|frame|shot)\s+per\s+reviewer\s+request\.?$",
    re.IGNORECASE,
)


def _has_actionable_director_note(note: str | None) -> bool:
    """True when ``note`` carries real creative direction rather than a generic redo placeholder."""
    cleaned = (note or "").strip()
    return bool(cleaned and not _GENERIC_REDO_NOTE_RE.match(cleaned))


def _deterministic_lipsync_simplification(
    shot: Shot,
    kind: AssetKind,
    state: AssetState,
    last_report: QCReport | None,
    *,
    clean_slate: bool = False,
) -> RetryAction | None:
    """Return a calm static-camera motion simplification for first lipsync/face-only retries."""
    if (
        kind is not AssetKind.VIDEO
        or shot.type is not ShotType.LIPSYNC
        or clean_slate
        or _has_actionable_director_note(state.director_note)
        or last_report is None
    ):
        return None
    hard_failed = [
        c for c in last_report.failed_checks if c.hard and not is_vision_unverified_check(c)
    ]
    if (
        hard_failed
        and all(c.name in ("lipsync", "face_presence") for c in hard_failed)
        and not is_background_drift_failure(last_report)
        and not is_conditioning_or_structural_failure(last_report, kind)
    ):
        return RetryAction(
            camera_move=CameraMove.STATIC,
            motion_action=(
                "Steady frontal vocal delivery with calm head movement so the mouth "
                "stays unobstructed and clear."
            ),
            reason="deterministic_lipsync_simplification",
        )
    return None


class RetryPolicy:
    def __init__(self, config: RetryConfig, project_seed: int, llm: LLMClient | None) -> None:
        self._config = config
        self._project_seed = project_seed
        self._llm = llm
        self._lock = threading.Lock()

    def preview_plan(
        self,
        shot: Shot,
        kind: AssetKind,
        *,
        can_repair: bool = True,
        available_escalation: str | None = None,
    ) -> AttemptPlan:
        """Choose the next attempt's strategy and seed without mutating state or calling the LLM."""
        state = shot.asset(kind)
        number = len(state.attempts) + 1
        after_fallback = shot.fallback_from is not None and (
            kind is AssetKind.VIDEO or shot.type is ShotType.BROLL
        )
        pending = state.pending_strategy
        if pending is RetryStrategy.REPAIR_STILL:
            if kind is not AssetKind.STILL:
                raise ConfigError(
                    f"{shot.id}: pending_strategy='repair_still' is only valid for stills."
                )
            if not can_repair:
                raise ConfigError(
                    f"{shot.id}: cannot repair still because the active still workflow does not "
                    "accept 'reference_image'."
                )
            return AttemptPlan(
                number=number,
                strategy=RetryStrategy.REPAIR_STILL,
                seed=self.seed_for(shot, kind, number),
            )
        if pending is not None:
            return AttemptPlan(
                number=number,
                strategy=pending,
                seed=self.seed_for(shot, kind, number),
                target_profile_id=(
                    available_escalation if pending is RetryStrategy.ESCALATE_PROFILE else None
                ),
            )
        has_note = _has_actionable_director_note(state.director_note)
        user_owned = bool(
            shot.raw_override is not None and shot.raw_override.bypass_structured_render
        )
        cycle_prior = [
            a
            for a in state.pass_attempts(after_fallback=after_fallback)
            if a.number > state.strategy_reset_through
        ]
        last_non_error = next((a for a in reversed(cycle_prior) if a.error is None), None)
        last_qc = next((a.qc for a in reversed(cycle_prior) if a.qc is not None), None)
        prior_rewrites = sum(
            1 for a in cycle_prior if a.error is None and a.strategy is RetryStrategy.REWRITE_PROMPT
        )
        conditioning_preempt = (
            not has_note
            and not user_owned
            and RetryStrategy.REWRITE_PROMPT in self._config.strategies
            and last_non_error is not None
            and last_non_error.strategy is not RetryStrategy.REWRITE_PROMPT
            and prior_rewrites < 2
            and is_conditioning_or_structural_failure(last_qc, kind)
        )
        if (
            kind is AssetKind.STILL
            and can_repair
            and not has_note
            and not conditioning_preempt
            and self.can_repair_still(state, after_fallback=after_fallback)
        ):
            return AttemptPlan(
                number=number,
                strategy=RetryStrategy.REPAIR_STILL,
                seed=self.seed_for(shot, kind, number),
            )
        if not has_note and available_escalation is not None and available_escalation.strip():
            return AttemptPlan(
                number=number,
                strategy=RetryStrategy.ESCALATE_PROFILE,
                seed=self.seed_for(shot, kind, number),
                target_profile_id=available_escalation,
            )
        if conditioning_preempt:
            return AttemptPlan(
                number=number,
                strategy=RetryStrategy.REWRITE_PROMPT,
                seed=self.seed_for(shot, kind, number),
            )
        strategy = self._strategy_for(state, after_fallback=after_fallback)
        if user_owned and not has_note and strategy is RetryStrategy.REWRITE_PROMPT:
            strategy = RetryStrategy.NEW_SEED
        identical_limit = self._config.max_identical_prompt_attempts
        if (
            kind is AssetKind.VIDEO
            and strategy
            in (RetryStrategy.NEW_SEED, RetryStrategy.REWRITE_PROMPT, RetryStrategy.ADJUST_PARAMS)
            and pending is None
            and not user_owned
            and not has_note
            # The ladder is the user's: a project that left rewrites out gets no rewrites.
            and RetryStrategy.REWRITE_PROMPT in self._config.strategies
            # A driving video sets its own motion.
            and not shot.driving_video
            and sum(
                1
                for a in cycle_prior
                if a.strategy is RetryStrategy.REWRITE_PROMPT and a.error is None
            )
            < 2
            and sum(shot.field_edit_counts.values()) < self._config.max_qc_retries_per_shot
        ):
            identical_run = _identical_failed_prompt_run(cycle_prior)
            complex_motion, complex_kind = is_complex_timing_or_prop_motion(shot)
            failed_tries = sum(
                1 for a in cycle_prior
                if not a.error and a.qc and not a.qc.passed
                and not _only_vision_unverified_failures(a)
            )  # fmt: skip
            identical_hit = identical_limit is not None and identical_run >= identical_limit
            if identical_hit or (complex_motion and failed_tries >= 2):
                log.info(
                    "%s video: escalating after %d failed attempt(s) (%s) to structural simplify",
                    shot.id, max(identical_run, failed_tries), complex_kind or "identical_prompt",
                )  # fmt: skip
                return AttemptPlan(
                    number=number,
                    strategy=RetryStrategy.REWRITE_PROMPT,
                    seed=self.seed_for(shot, kind, number),
                    structural_simplify=True,
                    propose_cut_redesign=bool(complex_motion),
                    redesign_suggestion=_CUT_REDESIGN_SUGGESTION if complex_motion else None,
                )
        return AttemptPlan(number=number, strategy=strategy, seed=self.seed_for(shot, kind, number))

    def prepare(
        self,
        shot: Shot,
        kind: AssetKind,
        *,
        can_repair: bool = True,
        can_restart_still: bool = True,
        available_escalation: str | None = None,
        prop_context: Sequence[str] = (),
        estimated_cost_usd: float = 0.0,
        manifest: Manifest | None = None,
        capabilities: ProfileCapabilities | None = None,
        content_safety_checker: Callable[[str], None] | None = None,
        lipsync_widest_framing: Framing = Framing.MEDIUM_CLOSE,
    ) -> AttemptPlan:
        """Choose the next attempt's strategy and apply typed retry overrides / bounded prose."""
        plan = self.preview_plan(
            shot,
            kind,
            can_repair=can_repair,
            available_escalation=available_escalation,
        )
        state = shot.asset(kind)
        after_fallback = shot.fallback_from is not None and (
            kind is AssetKind.VIDEO or shot.type is ShotType.BROLL
        )
        pending = state.pending_strategy
        has_note = _has_actionable_director_note(state.director_note)
        autonomous = pending is None and not has_note
        user_owned = bool(
            shot.raw_override is not None and shot.raw_override.bypass_structured_render
        )
        if plan.strategy is RetryStrategy.REWRITE_PROMPT:
            if user_owned and autonomous:
                log.info(
                    "%s %s: shot has user-owned raw_override; skipping autonomous retry edit",
                    shot.id,
                    kind.value,
                )
                return AttemptPlan(
                    number=plan.number,
                    strategy=RetryStrategy.NEW_SEED,
                    seed=plan.seed,
                )
            if autonomous:
                shot_budget_ok, shot_budget_msg = self._check_shot_retry_budget(
                    shot, estimated_cost_usd=estimated_cost_usd
                )
                if not shot_budget_ok:
                    log.info(
                        "%s %s: skipping autonomous retry action (%s); falling back to new_seed",
                        shot.id,
                        kind.value,
                        shot_budget_msg,
                    )
                    return AttemptPlan(
                        number=plan.number,
                        strategy=RetryStrategy.NEW_SEED,
                        seed=plan.seed,
                    )
            prior = [
                a
                for a in state.pass_attempts(after_fallback=after_fallback)
                if a.number > state.strategy_reset_through
            ]
            prior_rewrites = sum(
                1 for a in prior if a.strategy is RetryStrategy.REWRITE_PROMPT and a.error is None
            )
            clean_slate = prior_rewrites >= 1
            action = self._propose_retry_action(
                shot,
                kind,
                state,
                after_fallback=after_fallback,
                prop_context=prop_context,
                available_escalation=available_escalation,
                manifest=manifest,
                clean_slate=clean_slate,
                can_restart_still=can_restart_still,
                structural_simplify=plan.structural_simplify,
                propose_cut_redesign=plan.propose_cut_redesign,
            )
            structural, redesign = plan.structural_simplify, plan.propose_cut_redesign
            redesign_note = plan.redesign_suggestion
            plan = self._apply_retry_action(
                shot,
                kind,
                state,
                plan,
                action,
                autonomous=autonomous,
                clean_slate=clean_slate,
                can_restart_still=can_restart_still,
                available_escalation=available_escalation,
                estimated_cost_usd=estimated_cost_usd,
                manifest=manifest,
                capabilities=capabilities,
                content_safety_checker=content_safety_checker,
                lipsync_widest_framing=lipsync_widest_framing,
            )
            if structural and plan.strategy is RetryStrategy.NEW_SEED:
                # The rewrite was rejected (trespass, invariants, safety): a third reroll of the
                # same prompt is what this rule exists to prevent, so apply the plain fallback.
                plan = self._apply_retry_action(
                    shot,
                    kind,
                    state,
                    replace(plan, strategy=RetryStrategy.REWRITE_PROMPT),
                    self.structural_fallback_action(shot, manifest),
                    autonomous=autonomous,
                    clean_slate=clean_slate,
                    can_restart_still=can_restart_still,
                    available_escalation=available_escalation,
                    estimated_cost_usd=estimated_cost_usd,
                    manifest=manifest,
                    capabilities=capabilities,
                    content_safety_checker=content_safety_checker,
                    lipsync_widest_framing=lipsync_widest_framing,
                )
            if structural and plan.strategy is RetryStrategy.REWRITE_PROMPT:
                plan = replace(
                    plan, structural_simplify=True,
                    propose_cut_redesign=redesign, redesign_suggestion=redesign_note,
                )  # fmt: skip
            state.director_note = None
        elif plan.strategy is RetryStrategy.ESCALATE_PROFILE and autonomous and not user_owned:
            # When profile escalation preempts REWRITE_PROMPT on a lipsync/face-only failure
            # (e.g., switching to a backup lipsync workflow on Attempt 2), still apply calm motion
            # simplification alongside the profile switch without calling the retry LLM.
            prior = [
                a
                for a in state.pass_attempts(after_fallback=after_fallback)
                if a.number > state.strategy_reset_through
            ]
            last_report = next((a.qc for a in reversed(prior) if a.qc is not None), None)
            prior_rewrites = sum(
                1 for a in prior if a.strategy is RetryStrategy.REWRITE_PROMPT and a.error is None
            )
            lipsync_action = _deterministic_lipsync_simplification(
                shot, kind, state, last_report, clean_slate=prior_rewrites >= 1
            )
            if lipsync_action is not None:
                shot_budget_ok, _ = self._check_shot_retry_budget(
                    shot, estimated_cost_usd=estimated_cost_usd
                )
                if shot_budget_ok:
                    self._apply_retry_action(
                        shot,
                        kind,
                        state,
                        plan,
                        lipsync_action,
                        autonomous=True,
                        clean_slate=False,
                        can_restart_still=False,
                        available_escalation=None,
                        estimated_cost_usd=estimated_cost_usd,
                        manifest=manifest,
                        capabilities=capabilities,
                        content_safety_checker=content_safety_checker,
                        lipsync_widest_framing=lipsync_widest_framing,
                    )
        elif plan.strategy is RetryStrategy.ADJUST_PARAMS:
            state.param_overrides = {
                **state.param_overrides,
                **self._config.adjust_params.get(kind.value, {}),
            }
        if not has_note and state.director_note is not None:
            state.director_note = None
        return plan

    @staticmethod
    def _validate_estimated_cost(estimated_cost_usd: float) -> float | None:
        if (
            isinstance(estimated_cost_usd, bool)
            or not isinstance(estimated_cost_usd, (int, float))
            or not math.isfinite(float(estimated_cost_usd))
            or float(estimated_cost_usd) < 0.0
        ):
            return None
        return float(estimated_cost_usd)

    @classmethod
    def _current_qc_retry_cost(cls, shot: Shot) -> float:
        validated = cls._validate_estimated_cost(getattr(shot, "qc_retry_cost_usd", 0.0))
        return validated if validated is not None else 0.0

    def can_afford_qc_retry(
        self,
        shot: Shot,
        *,
        estimated_cost_usd: float = 0.0,
    ) -> tuple[bool, str]:
        """Check whether a shot can afford another QC retry under ``max_qc_cost_per_shot_usd``."""
        est = self._validate_estimated_cost(estimated_cost_usd)
        if est is None:
            return False, "estimated_cost_usd must be a finite non-negative number"
        cap = float(self._config.max_qc_cost_per_shot_usd)
        spent = self._current_qc_retry_cost(shot)
        if spent >= cap - 1e-9:
            return (
                False,
                f"Shot {shot.id} reached max_qc_cost_per_shot_usd={cap:.2f} (spent {spent:.2f})",
            )
        projected_cost = spent + est
        if not math.isfinite(projected_cost) or projected_cost > cap + 1e-9:
            return (
                False,
                f"Shot {shot.id} would exceed max_qc_cost_per_shot_usd="
                f"{cap:.2f} (projected {projected_cost:.2f})",
            )
        return True, "allowed"

    def record_qc_retry_cost(self, shot: Shot, cost_usd: float) -> float:
        """Accrue a finite positive QC retry spend delta onto ``shot.qc_retry_cost_usd``."""
        est = self._validate_estimated_cost(cost_usd)
        if est is None or est <= 0.0:
            return 0.0
        delta = round(est, 6)
        if delta <= 0.0:
            return 0.0
        current = self._current_qc_retry_cost(shot)
        total = current + delta
        if not math.isfinite(total):
            return 0.0
        shot.qc_retry_cost_usd = round(total, 6)
        return delta

    def _check_shot_retry_budget(
        self,
        shot: Shot,
        *,
        estimated_cost_usd: float = 0.0,
    ) -> tuple[bool, str]:
        if self._validate_estimated_cost(estimated_cost_usd) is None:
            return False, "estimated_cost_usd must be a finite non-negative number"
        total_edits = sum(shot.field_edit_counts.values())
        if total_edits >= self._config.max_qc_retries_per_shot:
            return (
                False,
                f"Shot {shot.id} reached "
                f"max_qc_retries_per_shot={self._config.max_qc_retries_per_shot}",
            )
        return self.can_afford_qc_retry(shot, estimated_cost_usd=estimated_cost_usd)

    def _check_structural_edit_budget(
        self,
        shot: Shot,
        field_name: str,
        *,
        estimated_cost_usd: float = 0.0,
    ) -> tuple[bool, str]:
        if self._validate_estimated_cost(estimated_cost_usd) is None:
            return False, "estimated_cost_usd must be a finite non-negative number"
        field_edits = shot.field_edit_counts.get(field_name, 0)
        if field_edits >= self._config.max_edits_per_field:
            return (
                False,
                f"Field {field_name!r} reached "
                f"max_edits_per_field={self._config.max_edits_per_field}",
            )
        return self._check_shot_retry_budget(shot, estimated_cost_usd=estimated_cost_usd)

    def can_apply_structural_edit(
        self,
        shot: Shot,
        field_name: str,
        new_value: str,
        *,
        estimated_cost_usd: float = 0.0,
    ) -> tuple[bool, str]:
        """Gate a structural QC field edit against per-field, per-shot, cost, and cycle budgets."""
        if not isinstance(field_name, str) or not field_name.strip():
            return False, "field_name must be a non-empty string"
        if not isinstance(new_value, str) or not new_value.strip():
            return False, "new_value must be a non-empty string"
        ok, msg = self._check_structural_edit_budget(
            shot, field_name, estimated_cost_usd=estimated_cost_usd
        )
        if not ok:
            return False, msg
        fingerprint = _edit_fingerprint(field_name, new_value)
        if fingerprint in shot.applied_edit_fingerprints:
            return (
                False,
                f"Cycle guard rejected repeated structural edit {fingerprint!r} on {shot.id}",
            )
        return True, "allowed"

    def seed_for(self, shot: Shot, kind: AssetKind, number: int) -> int:
        """Deterministic 31-bit seed per attempt using Knuth stride dispersion."""
        key = f"{self._project_seed}:{shot.id}:{kind.value}"
        base = random.Random(key).randrange(_SEED_MODULUS)
        return knuth_seed(base, number)

    def can_repair_still(self, state: AssetState, *, after_fallback: bool = False) -> bool:
        """True when ``in_place_repair`` is enabled and the latest failed still is repairable.

        Inspired by ``afj176/open-cinema-studio`` (``studio.py:_repair_frame``).
        """
        prior = state.pass_attempts(after_fallback=after_fallback)
        if not self._config.in_place_repair or not prior:
            return False
        last = next((a for a in reversed(prior) if a.error is None), None)
        if last is None or last.path is None or last.qc is None or last.qc.passed:
            return False
        blocking_failed = [c for c in last.qc.failed_checks if c.hard or c.weight > 0.0]
        if any(is_vision_unverified_check(c) for c in blocking_failed):
            return False
        failed_names = {c.name for c in blocking_failed}
        if not failed_names or not failed_names.issubset(_REPAIRABLE_STILL_CHECKS):
            return False
        if _has_structural_still_failure(blocking_failed):
            return False
        if _is_unactionable_score_only_failure(blocking_failed):
            return False
        if "vision_character" in failed_names:
            char_check = next((c for c in blocking_failed if c.name == "vision_character"), None)
            if (
                char_check is not None
                and char_check.score is not None
                and char_check.score < _REPAIRABLE_CHARACTER_MIN_SCORE
            ):
                # Severe identity collapse (wrong character entirely) needs full regeneration.
                return False
        # Do not repair twice in a row; fall back to full regeneration if repair failed.
        return last.strategy is not RetryStrategy.REPAIR_STILL

    def is_plateaued(self, state: AssetState, *, after_fallback: bool = False) -> bool:
        """True when all retry strategies are exhausted and the last two attempts stalled on the
        exact same hard check(s) without meaningful score improvement.
        """
        prior = state.pass_attempts(after_fallback=after_fallback)
        cycle_prior = [a for a in prior if a.number > state.strategy_reset_through]
        evaluated = [a for a in cycle_prior if a.error is None and a.qc is not None]
        min_attempts = max(3, len(set(self._config.strategies)) + 1)
        if len(evaluated) < min_attempts:
            return False
        used_strategies = {a.strategy for a in evaluated}
        if not set(self._config.strategies).issubset(used_strategies):
            return False
        prev, last = evaluated[-2], evaluated[-1]
        assert prev.qc is not None and last.qc is not None
        if prev.qc.passed or last.qc.passed:
            return False
        if not (math.isfinite(prev.qc.score) and math.isfinite(last.qc.score)):
            return False
        prev_hard = {c.name for c in prev.qc.failed_checks if c.hard}
        last_hard = {c.name for c in last.qc.failed_checks if c.hard}
        if not prev_hard or prev_hard != last_hard:
            return False
        return (last.qc.score - prev.qc.score) < _PLATEAU_MIN_SCORE_GAIN

    def is_diminishing_return(
        self,
        state: AssetState,
        kind: AssetKind,
        *,
        after_fallback: bool = False,
    ) -> bool:
        """True when consecutive failed video attempts gained less than the configured delta."""
        min_delta = float(self._config.diminishing_return_min_delta)
        if kind is not AssetKind.VIDEO or min_delta <= 0.0:
            return False
        prior = state.pass_attempts(after_fallback=after_fallback)
        cycle_prior = [a for a in prior if a.number > state.strategy_reset_through]
        evaluated = [a for a in cycle_prior if a.error is None and a.qc is not None]
        if len(evaluated) < 2:
            return False
        prev, last = evaluated[-2], evaluated[-1]
        assert prev.qc is not None and last.qc is not None
        if prev.qc.passed or last.qc.passed:
            return False
        # Switching to a different model/profile starts a fresh baseline, not a stagnant repeat.
        if prev.profile_id != last.profile_id:
            return False
        if not (math.isfinite(prev.qc.score) and math.isfinite(last.qc.score)):
            return False
        # Do not abort when the prior attempt fast-failed mechanical QC and the retry reached
        # deeper evaluation, or when the failing hard-check set changed (real progress).
        prev_fast_failed = any(
            c.name == "vision_fast_failed" and c.status is CheckStatus.SKIPPED
            for c in prev.qc.checks
        )
        last_fast_failed = any(
            c.name == "vision_fast_failed" and c.status is CheckStatus.SKIPPED
            for c in last.qc.checks
        )
        if prev_fast_failed and not last_fast_failed:
            return False
        prev_hard = {
            c.name: c for c in prev.qc.failed_checks if c.hard and not is_vision_unverified_check(c)
        }
        last_hard = {
            c.name: c for c in last.qc.failed_checks if c.hard and not is_vision_unverified_check(c)
        }
        if prev_hard and last_hard and set(prev_hard) != set(last_hard):
            return False
        agg_delta = last.qc.score - prev.qc.score
        # Hard failures clamp aggregate qc.score at (pass_score - 0.05), so also inspect the
        # failed hard checks' own numeric scores to recognize real gains beneath the clamp.
        if prev_hard and set(prev_hard) == set(last_hard):
            prev_scores = [c.score for c in prev_hard.values()]
            last_scores = [last_hard[name].score for name in prev_hard]
            if all(
                s is not None and not isinstance(s, bool) and math.isfinite(float(s))
                for s in (*prev_scores, *last_scores)
            ):
                check_delta = (
                    sum(float(s) for s in last_scores if s is not None) / len(last_scores)
                ) - (sum(float(s) for s in prev_scores if s is not None) / len(prev_scores))
                return max(agg_delta, check_delta) < min_delta
        return agg_delta < min_delta

    def _strategy_for(self, state: AssetState, *, after_fallback: bool = False) -> RetryStrategy:
        if _has_actionable_director_note(state.director_note):
            return RetryStrategy.REWRITE_PROMPT
        prior = state.pass_attempts(after_fallback=after_fallback)
        if not prior:
            return RetryStrategy.INITIAL
        cycle_prior = [a for a in prior if a.number > state.strategy_reset_through]
        if not cycle_prior:
            # First attempt of a new reviewer-reset cycle (e.g. edited prompt): run at default
            # params with a fresh seed rather than jumping straight to slow ADJUST_PARAMS.
            return RetryStrategy.NEW_SEED
        ladder = self._config.strategies
        if all(a.error is not None for a in cycle_prior):
            # Every earlier attempt in this cycle was an infrastructure error; nothing to learn yet.
            return RetryStrategy.NEW_SEED
        used = {a.strategy for a in cycle_prior if a.error is None}
        last_qc = next((a.qc for a in reversed(cycle_prior) if a.qc is not None), None)
        if (
            last_qc is not None
            and RetryStrategy.REWRITE_PROMPT in ladder
            and is_background_drift_failure(last_qc)
            and not any("strict background lock:" in (a.prompt or "").lower() for a in cycle_prior)
            and "strict background lock:" not in (state.prompt_override or "").lower()
        ):
            return RetryStrategy.REWRITE_PROMPT
        if (
            last_qc is not None
            and RetryStrategy.REWRITE_PROMPT in ladder
            and RetryStrategy.REWRITE_PROMPT not in used
            and any(_is_prompt_failure_check(c) for c in last_qc.failed_checks)
        ):
            return RetryStrategy.REWRITE_PROMPT
        if RetryStrategy.REWRITE_PROMPT in used:
            for candidate in ladder:
                if candidate not in used:
                    return candidate
        non_error_count = sum(1 for a in cycle_prior if a.error is None)
        return ladder[min(max(0, non_error_count - 1), len(ladder) - 1)]

    def _propose_retry_action(
        self,
        shot: Shot,
        kind: AssetKind,
        state: AssetState,
        *,
        after_fallback: bool = False,
        prop_context: Sequence[str] = (),
        available_escalation: str | None = None,
        manifest: Manifest | None = None,
        clean_slate: bool = False,
        can_restart_still: bool = True,
        structural_simplify: bool = False,
        propose_cut_redesign: bool = False,
    ) -> RetryAction:
        """Propose a structured ``RetryAction`` via the retry LLM or deterministic fallback."""
        prior = [
            a
            for a in state.pass_attempts(after_fallback=after_fallback)
            if a.number > state.strategy_reset_through
        ]
        last_report = next((a.qc for a in reversed(prior) if a.qc is not None), None)
        issues = (
            [
                f"{c.name}: {c.detail}" if c.detail else c.name
                for c in last_report.failed_checks
                if not is_vision_unverified_check(c)
            ]
            if last_report
            else []
        )
        hints = list(last_report.fix_hints) if last_report else []
        if _has_actionable_director_note(state.director_note):
            assert state.director_note is not None
            hints = [state.director_note.strip(), *hints]

        base_prose = (
            (
                shot.spec.still_scene
                if shot.spec is not None and shot.spec.still_scene
                else shot.still_prompt
            )
            if kind is AssetKind.STILL
            else (
                shot.spec.motion_action
                if shot.spec is not None and shot.spec.motion_action
                else shot.motion_prompt
            )
        )
        current_prose = (
            base_prose
            if clean_slate
            else (
                effective_shot_still_scene(shot)
                if kind is AssetKind.STILL
                else effective_shot_motion_action(shot)
            )
        )

        # Deterministic motion simplification for first lipsync-only / face-tracking-only retry:
        # skips the rewrite LLM and calms head/camera motion so mouth sync can lock cleanly.
        lipsync_action = _deterministic_lipsync_simplification(
            shot, kind, state, last_report, clean_slate=clean_slate
        )
        if lipsync_action is not None:
            return lipsync_action

        with self._lock:
            llm = self._llm
        if llm is not None:
            system_prompt = (
                prompts.REWRITE_CLEAN_SLATE_SYSTEM if clean_slate else prompts.REWRITE_SYSTEM
            )
            staging = shot_staging_without_manifest(shot)
            extra_sections: list[str] = []

            bound_prop_lines: list[str] = []
            if manifest is not None and shot.props:
                eff_ov = effective_retry_override(shot, kind=kind)
                already_unbound = {p.lower() for p in (eff_ov.unbind_props if eff_ov else ())}
                for prop in manifest.visual_bible.resolve_props(shot.props):
                    if prop.id.lower() in already_unbound:
                        continue
                    bound_prop_lines.append(
                        f"- {prop.id}: {prop.name}"
                        + (f" ({prop.description[:120]})" if prop.description else "")
                    )
            elif shot.props:
                bound_prop_lines.extend(f"- {pid}" for pid in shot.props)
            if prop_context:
                bound_prop_lines.extend(f"- {item}" for item in prop_context)
            if bound_prop_lines:
                extra_sections.append(
                    "BOUND HERO PROPS (use exact prop IDs for unbind_props; preserve scale "
                    "for remaining props):\n" + "\n".join(bound_prop_lines)
                )

            eff_ov = effective_retry_override(shot, kind=kind)
            if eff_ov is not None and not eff_ov.is_empty():
                extra_sections.append(
                    f"ACTIVE RETRY OVERRIDE:\n{eff_ov.model_dump_json(exclude_none=True)}"
                )

            if kind is AssetKind.STILL:
                allowed = (
                    "unbind_props, drop_plate, plate_angle (wide|reverse|side|detail), "
                    "framing, face_visibility, still_scene (<= 40 words), motion_facts"
                )
            else:
                allowed = (
                    "unbind_props, camera_move, restart_still + restart_note, "
                    "motion_action (<= 25 words), motion_facts"
                    if can_restart_still
                    else "unbind_props, camera_move, motion_action (<= 25 words), motion_facts"
                )
                still_ctx = effective_shot_still_scene(shot)
                if still_ctx:
                    extra_sections.append(
                        f"OPENING FRAME CONTEXT (do not re-describe):\n{still_ctx[:400]}"
                    )
            if available_escalation:
                allowed += f", escalate_profile (next: {available_escalation})"
            extra_sections.append(f"ALLOWED LEVERS:\n{allowed}")
            if structural_simplify and kind is AssetKind.VIDEO:
                extra_sections.append(
                    structural_simplify_directive(
                        shot,
                        manifest,
                        can_restart_still=can_restart_still,
                        propose_cut_redesign=propose_cut_redesign,
                    )
                )

            invariants: list[str] = []
            if kind is AssetKind.STILL and shot.type.shows_singer and staging.is_silhouette:
                invariants.append(
                    "- Keep the character staged as a dark/rim-lit silhouette (do not brighten "
                    "the front face)."
                )
            if shot.type is ShotType.LIPSYNC:
                invariants.append(
                    "- Active LIPSYNC shot: preserve unobstructed frontal/3/4 singing mouth; "
                    "never write 'lips closed' or 'mouth closed'."
                )
            if staging.is_hands_detail:
                invariants.append(
                    "- Hands-only detail insert: keep camera_move=static and never pull back, "
                    "zoom out, or tilt up to reveal a face or torso."
                )
            if invariants:
                extra_sections.append("INVARIANTS:\n" + "\n".join(invariants))

            extra_block = ("\n\n" + "\n\n".join(extra_sections)) if extra_sections else ""
            prompt_label = "ORIGINAL SCENE" if kind is AssetKind.STILL else "ORIGINAL MOTION"
            if not clean_slate:
                prompt_label = "CURRENT SCENE" if kind is AssetKind.STILL else "CURRENT MOTION"
            request = (
                f"ASSET: {kind.value} for a {shot.type.value} shot, framing "
                f"{staging.framing.value}, face_visibility {staging.face_visibility.value}\n"
                f"{prompt_label}:\n{current_prose}{extra_block}\n\nPROBLEMS FOUND:\n"
                + "\n".join(f"- {issue}" for issue in issues or ["(none recorded)"])
                + "\n\nSUGGESTED FIXES:\n"
                + "\n".join(f"- {hint}" for hint in hints or ["(none)"])
            )
            try:
                return llm.complete_json(
                    system=system_prompt,
                    content=[text_block(request)],
                    schema=RetryAction,
                )
            except LLMUnavailableError as exc:
                with self._lock:
                    first_disable = self._llm is not None
                    self._llm = None
                if first_disable:
                    log.warning(
                        "Structured retry unavailable for %s (%s); disabling LLM retries for "
                        "this run",
                        shot.id,
                        exc,
                    )
            except LLMError as exc:
                log.warning(
                    "Structured retry LLM failed for %s (%s); falling back to deterministic action",
                    shot.id,
                    exc,
                )

        if structural_simplify and kind is AssetKind.VIDEO:
            return self.structural_fallback_action(shot, manifest)
        return self._deterministic_retry_action(
            shot,
            kind,
            state,
            last_report=last_report,
            issues=issues,
            hints=hints,
            manifest=manifest,
            base_prose=base_prose,
            current_prose=current_prose,
            clean_slate=clean_slate,
            can_restart_still=can_restart_still,
        )

    @staticmethod
    def structural_fallback_action(shot: Shot, manifest: Manifest | None) -> RetryAction:
        """Deterministic structural rewrite: a calm camera and one plain continuous movement."""
        return RetryAction(
            camera_move=CameraMove.STATIC,
            motion_action=_STRUCTURAL_FALLBACK_PROSE[_shot_subject_class(shot, manifest)],
            reason="structural_simplify_fallback",
        )

    def _deterministic_retry_action(
        self,
        shot: Shot,
        kind: AssetKind,
        state: AssetState,
        *,
        last_report: QCReport | None,
        issues: Sequence[str],
        hints: Sequence[str],
        manifest: Manifest | None,
        base_prose: str,
        current_prose: str,
        clean_slate: bool,
        can_restart_still: bool = True,
    ) -> RetryAction:
        """Deterministic structured fallback when the retry LLM is unavailable or errors."""
        blob = " ".join([*issues, *hints]).strip()
        blob_lower = blob.lower()
        staging = shot_staging_without_manifest(shot)
        source_prose = (base_prose if clean_slate else current_prose).strip()
        max_words = (
            STILL_RETRY_PROSE_MAX_WORDS if kind is AssetKind.STILL else MOTION_RETRY_PROSE_MAX_WORDS
        )

        def _combine_bounded_hints(src: str, raw_hints: Sequence[str]) -> str | None:
            src_norm = " ".join(src.split()).casefold()
            seen_keys: set[str] = set()
            additions: list[str] = []
            for raw_hint in raw_hints:
                cleaned = " ".join(raw_hint.split()).strip()
                if not cleaned:
                    continue
                if check_retry_prose_trespass(
                    shot, kind, cleaned, effective_framing=staging.framing
                ):
                    continue
                key = cleaned.rstrip(".!?").casefold()
                if not key or key in seen_keys or key in src_norm:
                    continue
                seen_keys.add(key)
                additions.append(cleaned)
            if not additions:
                return None
            # Only prepend source prose when it is itself free of axis trespass and fits the cap.
            combined = " ".join([src, *additions]).strip() if src else " ".join(additions).strip()
            if (
                src
                and len(combined.split()) <= max_words
                and not check_retry_prose_trespass(
                    shot, kind, combined, effective_framing=staging.framing
                )
            ):
                return combined
            hint_only = " ".join(additions).strip()
            words = hint_only.split()
            if len(words) > max_words:
                hint_only = " ".join(words[:max_words]).rstrip(",;:") + "."
            return hint_only or None

        unbind: list[str] = []
        if shot.props and _CONDITIONING_FAILURE_RE.search(blob):
            prop_lookup: list[tuple[str, str]] = (
                [(p.id, p.name.lower()) for p in manifest.visual_bible.resolve_props(shot.props)]
                if manifest is not None
                else [(pid, pid.lower()) for pid in shot.props]
            )
            for pid, pname in prop_lookup:
                if pid.lower() in blob_lower or (pname and pname in blob_lower):
                    unbind.append(pid)

        if kind is AssetKind.STILL:
            drop_plate = (
                True
                if (
                    "plate" in blob_lower
                    and any(
                        tok in blob_lower
                        for tok in ("geometry", "perspective", "contradict", "clash", "mismatch")
                    )
                )
                else None
            )
            framing_ov: Framing | None = None
            face_ov: FaceVisibilityMode | None = None
            if shot.type is not ShotType.LIPSYNC:
                if (
                    any(
                        tok in blob_lower
                        for tok in ("pull the camera back", "wide establishing", "to a wide shot")
                    )
                    and staging.framing is not Framing.WIDE
                ):
                    framing_ov = Framing.WIDE
                elif (
                    "silhouette" in blob_lower
                    and staging.face_visibility is not FaceVisibilityMode.SILHOUETTE
                ):
                    face_ov = FaceVisibilityMode.SILHOUETTE
            still_prose = _combine_bounded_hints(source_prose, hints)
            if (
                not unbind
                and drop_plate is None
                and framing_ov is None
                and face_ov is None
                and not still_prose
            ):
                if "silhouette" in blob_lower:
                    still_prose = "Dark backlit silhouette with rim light only and unlit face."
                elif issues or last_report is not None:
                    still_prose = (
                        "Grounded subject composition matching reference identity "
                        "and scene lighting."
                    )
            return RetryAction(
                unbind_props=unbind,
                drop_plate=drop_plate,
                framing=framing_ov,
                face_visibility=face_ov,
                still_scene=still_prose,
                reason="deterministic_fallback",
            )

        # Video fallback.
        camera_move: CameraMove | None = None
        motion_prose: str | None = None
        restart_still = False
        restart_note: str | None = None
        if is_background_drift_failure(last_report):
            travel_ctx = f"{base_prose} {current_prose}"
            is_moving = prompts.has_camera_or_subject_travel(travel_ctx)
            if not is_moving or staging.is_hands_detail:
                camera_move = CameraMove.STATIC
            motion_prose = prompts.strict_background_lock_for(travel_ctx)
        elif (
            can_restart_still
            and "frame 1" in blob_lower
            and any(
                tok in blob_lower for tok in ("geometry", "plate", "perspective", "composition")
            )
        ):
            restart_still = True
            restart_note = sanitize_prompt_text(blob, max_chars=220) or "Fix Frame 1 geometry."
        else:
            motion_prose = _combine_bounded_hints(source_prose, hints)
            if not unbind and not motion_prose:
                if "almost static" in blob_lower:
                    if not staging.is_hands_detail:
                        camera_move = CameraMove.SLOW_PUSH_IN
                    motion_prose = "Clear continuous natural subject movement throughout the clip."
                elif issues or last_report is not None:
                    motion_prose = "Steady grounded delivery with natural continuous motion."
        return RetryAction(
            unbind_props=unbind,
            camera_move=camera_move,
            restart_still=restart_still,
            restart_note=restart_note,
            motion_action=motion_prose,
            reason="deterministic_fallback",
        )

    def _apply_retry_action(
        self,
        shot: Shot,
        kind: AssetKind,
        state: AssetState,
        plan: AttemptPlan,
        action: RetryAction,
        *,
        autonomous: bool,
        clean_slate: bool,
        can_restart_still: bool = True,
        available_escalation: str | None,
        estimated_cost_usd: float,
        manifest: Manifest | None,
        capabilities: ProfileCapabilities | None,
        content_safety_checker: Callable[[str], None] | None,
        lipsync_widest_framing: Framing = Framing.MEDIUM_CLOSE,
    ) -> AttemptPlan:
        """Validate modality, invariants, safety, and budgets, then commit valid levers."""
        # 1. Explicit profile escalation requested by RetryAction (only if eligible).
        if action.escalate_profile and available_escalation and available_escalation.strip():
            return AttemptPlan(
                number=plan.number,
                strategy=RetryStrategy.ESCALATE_PROFILE,
                seed=plan.seed,
                target_profile_id=available_escalation,
            )

        # 2. Video-only restart_still handoff back to still generation (only when runner allows it).
        if kind is AssetKind.VIDEO and action.restart_still and can_restart_still:
            raw_note = (
                action.restart_note or action.reason or "Regenerate Frame 1 to fix video defect."
            )
            clean_note = sanitize_prompt_text(raw_note, max_chars=240)
            note_safe = True
            if content_safety_checker is not None and clean_note:
                try:
                    content_safety_checker(clean_note)
                except Exception as exc:  # noqa: BLE001 — checker may raise custom policy error
                    log.warning(
                        "%s video: rejected unsafe restart_note (%s)",
                        shot.id,
                        exc,
                    )
                    note_safe = False
            if note_safe and clean_note:
                ok_restart = True
                if autonomous:
                    ok_restart, msg = self.can_apply_structural_edit(
                        shot,
                        "retry_override.restart_still",
                        clean_note,
                        estimated_cost_usd=estimated_cost_usd,
                    )
                    if not ok_restart:
                        log.info("%s video: blocked restart_still (%s)", shot.id, msg)
                if ok_restart:
                    if autonomous:
                        shot.field_edit_counts["retry_override.restart_still"] = (
                            shot.field_edit_counts.get("retry_override.restart_still", 0) + 1
                        )
                        shot.applied_edit_fingerprints.append(
                            _edit_fingerprint("retry_override.restart_still", clean_note)
                        )
                    return AttemptPlan(
                        number=plan.number,
                        strategy=RetryStrategy.REWRITE_PROMPT,
                        seed=plan.seed,
                        restart_still=True,
                        restart_note=clean_note,
                    )

        # 3. Modality-filtered RetryOverride levers.
        staging = shot_staging_without_manifest(shot)
        existing_eff = effective_retry_override(shot, kind=kind)
        already_unbound = {p.lower() for p in (existing_eff.unbind_props if existing_eff else ())}
        bound_lookup: dict[str, str] = {}
        if shot.props:
            if manifest is not None:
                for prop in manifest.visual_bible.resolve_props(shot.props):
                    if prop.id.strip():
                        bound_lookup[prop.id.strip().lower()] = prop.id.strip()
                        if prop.name.strip():
                            bound_lookup[prop.name.strip().lower()] = prop.id.strip()
            for raw_pid in shot.props:
                clean_pid = raw_pid.strip()
                if clean_pid and clean_pid.lower() not in bound_lookup:
                    bound_lookup[clean_pid.lower()] = clean_pid

        candidate_unbind: list[str] = []
        max_new_unbind = max(0, 32 - len(already_unbound))
        if bound_lookup and max_new_unbind > 0:
            for pid in action.unbind_props:
                key = pid.lower()
                if key not in bound_lookup:
                    continue
                canonical = bound_lookup[key]
                if len(canonical) > 64 or canonical.lower() in already_unbound:
                    continue
                if canonical not in candidate_unbind:
                    candidate_unbind.append(canonical)
                    if len(candidate_unbind) >= max_new_unbind:
                        break

        patch_kwargs: dict[str, Any] = {}
        accepted_lever_records: list[tuple[str, str]] = []

        def _accept_lever(field_key: str, val_str: str) -> bool:
            if not autonomous:
                return True
            ok, msg = self.can_apply_structural_edit(
                shot, field_key, val_str, estimated_cost_usd=estimated_cost_usd
            )
            if not ok:
                log.info("%s %s: blocked %s (%s)", shot.id, kind.value, field_key, msg)
                return False
            # Also account for pending records in this single RetryAction so we don't exceed
            # max_qc_retries_per_shot within one batch.
            projected = sum(shot.field_edit_counts.values()) + len(accepted_lever_records)
            return projected < self._config.max_qc_retries_per_shot

        if candidate_unbind:
            unbind_val = ",".join(sorted(candidate_unbind))
            if _accept_lever("retry_override.unbind_props", unbind_val):
                patch_kwargs["unbind_props"] = candidate_unbind
                accepted_lever_records.append(("retry_override.unbind_props", unbind_val))

        current_framing = (
            existing_eff.framing
            if (existing_eff is not None and existing_eff.framing is not None)
            else staging.framing
        )
        current_face_vis = (
            existing_eff.face_visibility
            if (existing_eff is not None and existing_eff.face_visibility is not None)
            else staging.face_visibility
        )

        if kind is AssetKind.STILL:
            if action.drop_plate is True and not (existing_eff and existing_eff.drop_plate):
                if _accept_lever("retry_override.drop_plate", "true"):
                    patch_kwargs["drop_plate"] = True
                    accepted_lever_records.append(("retry_override.drop_plate", "true"))
            elif (
                action.plate_angle is not None
                and not (existing_eff and existing_eff.plate_angle == action.plate_angle)
                and _accept_lever("retry_override.plate_angle", action.plate_angle)
            ):
                patch_kwargs["plate_angle"] = action.plate_angle
                patch_kwargs["drop_plate"] = False
                accepted_lever_records.append(("retry_override.plate_angle", action.plate_angle))
            if action.framing is not None and action.framing is not current_framing:
                # Never allow LIPSYNC framing wider than configured lipsync_widest_framing.
                _scale_order = (
                    Framing.CLOSE_UP,
                    Framing.MEDIUM_CLOSE,
                    Framing.MEDIUM,
                    Framing.WIDE,
                )
                lipsync_blocked = shot.type is ShotType.LIPSYNC and _scale_order.index(
                    action.framing
                ) > _scale_order.index(lipsync_widest_framing)
                if not lipsync_blocked and _accept_lever(
                    "retry_override.framing", action.framing.value
                ):
                    patch_kwargs["framing"] = action.framing
                    accepted_lever_records.append(("retry_override.framing", action.framing.value))
            if (
                action.face_visibility is not None
                and action.face_visibility is not current_face_vis
            ):
                lipsync_vis_blocked = (
                    shot.type is ShotType.LIPSYNC
                    and action.face_visibility in _LIPSYNC_FORBIDDEN_FACE_VISIBILITY
                )
                if not lipsync_vis_blocked and _accept_lever(
                    "retry_override.face_visibility", action.face_visibility.value
                ):
                    patch_kwargs["face_visibility"] = action.face_visibility
                    accepted_lever_records.append(
                        ("retry_override.face_visibility", action.face_visibility.value)
                    )
        else:
            if action.camera_move is not None:
                cap_blocks_motion = (
                    capabilities is not None
                    and not capabilities.supports_camera_motion
                    and action.camera_move is not CameraMove.STATIC
                )
                hands_blocks_motion = (
                    staging.is_hands_detail or current_face_vis is FaceVisibilityMode.HANDS_DETAIL
                ) and action.camera_move is not CameraMove.STATIC
                if existing_eff is not None and existing_eff.camera_move is not None:
                    current_move: CameraMove | None = existing_eff.camera_move
                elif shot.spec is not None and shot.spec.camera_move is not None:
                    current_move = shot.spec.camera_move
                else:
                    from mvdirector.planning.renderer import _prose_moves_camera

                    # Soft-static shots whose motion prose moves the camera accept an explicit
                    # CameraMove.STATIC override to lock the camera off.
                    current_move = (
                        None
                        if _prose_moves_camera(effective_shot_motion_action(shot))
                        else CameraMove.STATIC
                    )
                if (
                    not cap_blocks_motion
                    and not hands_blocks_motion
                    and action.camera_move is not current_move
                    and _accept_lever("retry_override.camera_move", action.camera_move.value)
                ):
                    patch_kwargs["camera_move"] = action.camera_move
                    accepted_lever_records.append(
                        ("retry_override.camera_move", action.camera_move.value)
                    )

        candidate_patch = RetryOverride(**patch_kwargs) if patch_kwargs else None

        # 4. Validate optional bounded prose (still_scene <= 40w / motion_action <= 25w).
        prose_field = "still_scene" if kind is AssetKind.STILL else "motion_action"
        raw_prose = action.still_scene if kind is AssetKind.STILL else action.motion_action
        max_words = (
            STILL_RETRY_PROSE_MAX_WORDS if kind is AssetKind.STILL else MOTION_RETRY_PROSE_MAX_WORDS
        )
        candidate_prose: str | None = None
        if raw_prose:
            cleaned_prose = sanitize_prompt_text(raw_prose, max_chars=480)
            words = cleaned_prose.split()
            existing_prose = (
                effective_shot_still_scene(shot)
                if kind is AssetKind.STILL
                else effective_shot_motion_action(shot)
            )
            is_canonical_bg_lock = kind is AssetKind.VIDEO and cleaned_prose.lower().startswith(
                "strict background lock:"
            )
            effective_word_cap = 32 if is_canonical_bg_lock else max_words
            if not cleaned_prose or (
                autonomous and cleaned_prose.casefold() == existing_prose.casefold()
            ):
                candidate_prose = None
            elif len(words) > effective_word_cap:
                log.info(
                    "%s %s: rejected retry prose (%d words > %d word cap)",
                    shot.id,
                    kind.value,
                    len(words),
                    effective_word_cap,
                )
            else:
                eff_framing = (
                    candidate_patch.framing
                    if (candidate_patch is not None and candidate_patch.framing is not None)
                    else current_framing
                )
                trespass = check_retry_prose_trespass(
                    shot, kind, cleaned_prose, effective_framing=eff_framing
                )
                if trespass:
                    log.info(
                        "%s %s: rejected retry prose due to axis trespass (%s)",
                        shot.id,
                        kind.value,
                        "; ".join(i.message for i in trespass),
                    )
                else:
                    prose_safe = True
                    if content_safety_checker is not None:
                        try:
                            content_safety_checker(cleaned_prose)
                        except Exception as exc:  # noqa: BLE001 — checker may raise custom policy error
                            log.warning(
                                "%s %s: rejected unsafe retry prose (%s)",
                                shot.id,
                                kind.value,
                                exc,
                            )
                            prose_safe = False
                    if prose_safe and _accept_lever(prose_field, cleaned_prose):
                        candidate_prose = cleaned_prose

        candidate_facts: MotionFacts | None = None
        if candidate_prose is not None and action.motion_facts is not None:
            if kind is AssetKind.STILL:
                driving_prompt = (shot.driving_video_prompt or "").strip()
                eff_motion = (
                    driving_prompt
                    if (shot.driving_video and driving_prompt)
                    else (
                        (shot.spec.motion_action if shot.spec is not None else shot.motion_prompt)
                        or ""
                    )
                )
                candidate_facts = action.motion_facts.to_facts(candidate_prose, eff_motion)
            else:
                candidate_facts = action.motion_facts.to_facts(
                    effective_shot_still_scene(shot), candidate_prose
                )

        # 5. Full compiler & invariant verification (when manifest is available). If prose fails
        #    invariants or safety, drop ONLY the prose and preserve valid RetryOverride levers.
        if manifest is not None and (candidate_patch is not None or candidate_prose is not None):
            candidate_patch, candidate_prose = self._verify_candidate_invariants(
                manifest,
                shot,
                kind,
                candidate_patch=candidate_patch,
                candidate_prose=candidate_prose,
                candidate_facts=candidate_facts,
                capabilities=capabilities,
                content_safety_checker=content_safety_checker,
                clean_slate=clean_slate,
                lipsync_widest_framing=lipsync_widest_framing,
            )
            if candidate_prose is None:
                candidate_facts = None

        # 6. If nothing valid survived, fall back cleanly to NEW_SEED without mutating state.
        if candidate_patch is None and candidate_prose is None:
            log.info(
                "%s %s: retry action produced no valid levers or prose; falling back to new_seed",
                shot.id,
                kind.value,
            )
            return AttemptPlan(
                number=plan.number,
                strategy=RetryStrategy.NEW_SEED,
                seed=plan.seed,
            )

        # 7. Commit validated levers and prose onto AssetState + anti-oscillation fingerprints.
        if candidate_patch is not None and not candidate_patch.is_empty():
            merged_override = (
                state.retry_override.merge(candidate_patch)
                if state.retry_override is not None
                else candidate_patch
            )
            state.retry_override = validate_retry_override_for_kind(
                kind, merged_override, shot_id=shot.id
            )
            if autonomous:
                for field_key, val_str in accepted_lever_records:
                    shot.field_edit_counts[field_key] = shot.field_edit_counts.get(field_key, 0) + 1
                    shot.applied_edit_fingerprints.append(_edit_fingerprint(field_key, val_str))

        if candidate_prose is not None:
            state.prompt_override = candidate_prose
            if candidate_facts is not None:
                update_shot_spec(shot, motion_facts=candidate_facts)
            if autonomous:
                shot.field_edit_counts[prose_field] = shot.field_edit_counts.get(prose_field, 0) + 1
                shot.applied_edit_fingerprints.append(
                    _edit_fingerprint(prose_field, candidate_prose)
                )
        elif clean_slate and state.prompt_override is not None:
            # Clean-slate override-only retry drops stale prior rewrite prose.
            state.prompt_override = None

        return plan

    def _verify_candidate_invariants(
        self,
        manifest: Manifest,
        shot: Shot,
        kind: AssetKind,
        *,
        candidate_patch: RetryOverride | None,
        candidate_prose: str | None,
        candidate_facts: MotionFacts | None = None,
        capabilities: ProfileCapabilities | None,
        content_safety_checker: Callable[[str], None] | None,
        clean_slate: bool = False,
        lipsync_widest_framing: Framing = Framing.MEDIUM_CLOSE,
    ) -> tuple[RetryOverride | None, str | None]:
        """Run resolve_shot_intent + check_shot_invariants; keep overrides if prose fails."""

        def _evaluate(
            patch: RetryOverride | None,
            prose: str | None,
            facts: MotionFacts | None,
        ) -> bool:
            trial = shot.model_copy(deep=True)
            trial_state = trial.asset(kind)
            if patch is not None and not patch.is_empty():
                trial_override = (
                    trial_state.retry_override.merge(patch)
                    if trial_state.retry_override is not None
                    else patch
                )
                trial_state.retry_override = validate_retry_override_for_kind(
                    kind, trial_override, shot_id=shot.id
                )
            if prose is not None:
                trial_state.prompt_override = prose
                if facts is not None:
                    update_shot_spec(trial, motion_facts=facts)
            elif clean_slate and trial_state.prompt_override is not None:
                trial_state.prompt_override = None
            try:
                ctx = ResolveContext(
                    capabilities=capabilities,
                    lipsync_widest_framing=lipsync_widest_framing,
                    content_safety_checker=content_safety_checker,
                )
                resolved = resolve_shot_intent(manifest, trial, kind=kind, context=ctx)
                compiled = render_compiled_attempt(manifest, trial, kind=kind, resolved=resolved)
            except (MVDError, ValueError) as exc:
                log.info("%s %s: candidate retry failed resolve (%s)", shot.id, kind.value, exc)
                return False
            except Exception as exc:  # noqa: BLE001 — content_safety_checker custom policy errors
                if content_safety_checker is None:
                    raise
                log.info(
                    "%s %s: candidate retry blocked by content safety (%s)",
                    shot.id,
                    kind.value,
                    exc,
                )
                return False
            errors = [
                issue
                for issue in check_shot_invariants(
                    manifest,
                    trial,
                    compiled,
                    capabilities,
                    lipsync_widest=lipsync_widest_framing,
                )
                if issue.severity == "error"
            ]
            if errors:
                log.info(
                    "%s %s: candidate retry failed invariants (%s)",
                    shot.id,
                    kind.value,
                    "; ".join(i.rule for i in errors),
                )
                return False
            return True

        if _evaluate(candidate_patch, candidate_prose, candidate_facts):
            return candidate_patch, candidate_prose
        # If prose + patch failed, retry with patch alone so valid conditioning levers survive.
        if (
            candidate_prose is not None
            and candidate_patch is not None
            and _evaluate(candidate_patch, None, None)
        ):
            log.info(
                "%s %s: dropped failing retry prose while preserving RetryOverride",
                shot.id,
                kind.value,
            )
            return candidate_patch, None
        return None, None
