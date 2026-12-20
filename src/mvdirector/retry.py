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
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from mvdirector.config import ProfileEscalationRule, RetryConfig
from mvdirector.errors import ConfigError, LLMError, LLMUnavailableError
from mvdirector.llm import LLMClient, text_block
from mvdirector.models import (
    AssetKind,
    AssetState,
    CheckResult,
    ModelLimitInfo,
    QCReport,
    RetryStrategy,
    Shot,
    ShotType,
)
from mvdirector.planning import prompts
from mvdirector.planning.compiled import shot_staging_without_manifest

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AttemptPlan:
    number: int
    strategy: RetryStrategy
    seed: int
    target_profile_id: str | None = None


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

# Word-bounded issue cues for targeted video rewrite invariants. Bare substrings are unsafe: every
# continuity issue says "mid-clip" (not framing clipping) and "address" contains "dress".
_WARDROBE_DRIFT_RE = re.compile(
    r"\b(?:wardrobe|outfits?|clothing|clothes|jackets?|shirts?|dress(?:es)?|garments?)\b",
    re.IGNORECASE,
)
_EXTRA_ACTION_RE = re.compile(
    r"\b(?:unrequested (?:actions?|gestures?|movements?|motion|business)|"
    r"extra (?:actions?|gestures?)|unexpected movements?|wandering)\b",
    re.IGNORECASE,
)
_FRAME_CLIPPING_RE = re.compile(
    r"\b(?:clipp(?:ed|ing)|clips (?:the|her|his|their|its)|crop(?:ped|ping|s)?|headroom|"
    r"camera drift|out of frame|cut off|leave(?:s|ing)? the frame|exits? the frame|"
    r"vanish(?:es|ed|ing)?|absent (?:in|from) frames?)\b",
    re.IGNORECASE,
)
_HANDS_FACE_LEAK_RE = re.compile(
    r"\b(?:hands[- ]only|visible face and torso|face and torso|recognizable face)\b",
    re.IGNORECASE,
)
_SMILE_ISSUE_RE = re.compile(
    r"\b(?:smil(?:e|es|ing)|grin(?:s|ning)?|cheerful|mouth opens? wide|lips? closed)\b",
    re.IGNORECASE,
)
_LIPSYNC_TRACKING_RE = re.compile(
    r"\b(?:lip[\s-]?sync|mouth\s+(?:did\s+not\s+open|remained\s+closed|closed|movement|"
    r"tracking|sync)|jaw\s+(?:did\s+not|remained)|sync\s+correlation|audio[\s-]+mouth|"
    r"face\s+not\s+tracked|no\s+face\s+detected)\b",
    re.IGNORECASE,
)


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


def select_escalation_profile(
    state: AssetState,
    rules: Iterable[ProfileEscalationRule],
    current_profile_id: str | None,
    available_profiles: Collection[str],
    *,
    after_fallback: bool = False,
    policy_allows: Callable[[str], bool] | None = None,
    capability_check: Callable[[str], bool] | None = None,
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

    def _first_eligible(candidates: Iterable[str]) -> str | None:
        for cand in candidates:
            if (
                cand not in visited
                and cand in available_profiles
                and (policy_allows is None or policy_allows(cand))
                and (capability_check is None or capability_check(cand))
            ):
                return cand
        return None

    rule_list = list(rules)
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

    for rule in rules:
        if not rule.exhaust_after_chain:
            continue
        eligible_targets = [
            cand
            for cand in rule.to_profiles
            if cand in available_profiles
            and (policy_allows is None or policy_allows(cand))
            and (capability_check is None or capability_check(cand))
        ]
        if not eligible_targets or latest.profile_id not in eligible_targets:
            continue
        if all(cand in visited for cand in eligible_targets):
            return True
    return False


class _RewriteReply(BaseModel):
    model_config = ConfigDict(extra="ignore")
    prompt: str


_PROMPT_FAILURE_CHECKS = frozenset(
    {
        "vision_spec",
        "no_people",
        "face_framing",
        "face_present",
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
    {"vision_spec", "vision_artifacts", "no_people", "vision_character"}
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
        if (
            kind is AssetKind.STILL
            and can_repair
            and not has_note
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
        strategy = self._strategy_for(state, after_fallback=after_fallback)
        return AttemptPlan(number=number, strategy=strategy, seed=self.seed_for(shot, kind, number))

    def prepare(
        self,
        shot: Shot,
        kind: AssetKind,
        *,
        can_repair: bool = True,
        available_escalation: str | None = None,
        prop_context: Sequence[str] = (),
        estimated_cost_usd: float = 0.0,
    ) -> AttemptPlan:
        """Choose the next attempt's strategy and apply it to the asset's overrides."""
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
        if plan.strategy is RetryStrategy.REWRITE_PROMPT:
            if pending is None and not has_note:
                field_name = "still_scene" if kind is AssetKind.STILL else "motion_action"
                budget_ok, budget_msg = self._check_structural_edit_budget(
                    shot, field_name, estimated_cost_usd=estimated_cost_usd
                )
                if not budget_ok:
                    log.info(
                        "%s %s: skipping autonomous prompt rewrite (%s); falling back to new_seed",
                        shot.id,
                        kind.value,
                        budget_msg,
                    )
                    return AttemptPlan(
                        number=plan.number,
                        strategy=RetryStrategy.NEW_SEED,
                        seed=plan.seed,
                    )
                rewritten = self._rewrite(
                    shot, kind, state, after_fallback=after_fallback, prop_context=prop_context
                )
                ok, msg = self.can_apply_structural_edit(
                    shot,
                    field_name,
                    rewritten,
                    estimated_cost_usd=estimated_cost_usd,
                )
                if not ok:
                    log.info(
                        "%s %s: structural edit guard blocked prompt rewrite (%s)",
                        shot.id,
                        kind.value,
                        msg,
                    )
                else:
                    shot.field_edit_counts[field_name] = (
                        shot.field_edit_counts.get(field_name, 0) + 1
                    )
                    shot.applied_edit_fingerprints.append(_edit_fingerprint(field_name, rewritten))
                    state.prompt_override = rewritten
                state.director_note = None
            else:
                state.prompt_override = self._rewrite(
                    shot, kind, state, after_fallback=after_fallback, prop_context=prop_context
                )
                state.director_note = None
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
        total_edits = sum(shot.field_edit_counts.values())
        if total_edits >= self._config.max_qc_retries_per_shot:
            return (
                False,
                f"Shot {shot.id} reached "
                f"max_qc_retries_per_shot={self._config.max_qc_retries_per_shot}",
            )
        return self.can_afford_qc_retry(shot, estimated_cost_usd=estimated_cost_usd)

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

    def record_structural_edit(
        self,
        shot: Shot,
        field_name: str,
        new_value: str,
        *,
        reason: str = "",
        estimated_cost_usd: float = 0.0,
    ) -> Any:
        """Validate, record budget/cycle state, and emit a priority-2 ``PromptOverlay`` edit."""
        from mvdirector.models import (
            CameraAnglePreset,
            CameraMove,
            FaceVisibilityMode,
            Framing,
            LightingPolarity,
            MouthStateMode,
        )
        from mvdirector.planning.resolver import PRIORITY_QC_OR_REVIEW, PromptOverlay

        ok, msg = self.can_apply_structural_edit(
            shot, field_name, new_value, estimated_cost_usd=estimated_cost_usd
        )
        if not ok:
            raise ConfigError(msg)

        overlay_kwargs: dict[str, Any] = {
            "source": f"qc_structural_edit:{reason or field_name}",
            "priority": PRIORITY_QC_OR_REVIEW,
        }
        val = new_value.strip()
        if field_name == "framing":
            overlay_kwargs["framing"] = Framing(val)
        elif field_name == "camera_angle":
            overlay_kwargs["camera_angle"] = CameraAnglePreset(val)
        elif field_name == "camera_move":
            overlay_kwargs["camera_move"] = CameraMove(val)
        elif field_name == "face_visibility":
            overlay_kwargs["face_visibility"] = FaceVisibilityMode(val)
        elif field_name == "mouth_state":
            overlay_kwargs["mouth_state"] = MouthStateMode(val)
        elif field_name == "lighting_override":
            overlay_kwargs["lighting_override"] = LightingPolarity(val)
        elif field_name == "still_scene":
            overlay_kwargs["still_scene_replace"] = val
        elif field_name == "motion_action":
            overlay_kwargs["motion_action_replace"] = val
        else:
            raise ConfigError(f"Unsupported structural QC edit field {field_name!r}.")

        # Record state ONLY after typed validation succeeds so invalid values never burn budget.
        shot.field_edit_counts[field_name] = shot.field_edit_counts.get(field_name, 0) + 1
        shot.applied_edit_fingerprints.append(_edit_fingerprint(field_name, val))
        self.record_qc_retry_cost(shot, estimated_cost_usd)
        return PromptOverlay(**overlay_kwargs)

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
        if any(is_vision_unverified_check(c) for c in last.qc.failed_checks):
            return False
        failed_names = {c.name for c in last.qc.failed_checks}
        if not failed_names or not failed_names.issubset(_REPAIRABLE_STILL_CHECKS):
            return False
        if _has_structural_still_failure(last.qc.failed_checks):
            return False
        if _is_unactionable_score_only_failure(last.qc.failed_checks):
            return False
        if "vision_character" in failed_names:
            char_check = next(
                (c for c in last.qc.failed_checks if c.name == "vision_character"), None
            )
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

    def _rewrite(
        self,
        shot: Shot,
        kind: AssetKind,
        state: AssetState,
        *,
        after_fallback: bool = False,
        prop_context: Sequence[str] = (),
    ) -> str:
        base = shot.still_prompt if kind is AssetKind.STILL else shot.motion_prompt
        prior = state.pass_attempts(after_fallback=after_fallback)
        prior_rewrites = sum(
            1 for a in prior if a.strategy is RetryStrategy.REWRITE_PROMPT and a.error is None
        )
        clean_slate = prior_rewrites >= 1
        source_prompt = base if clean_slate else (state.prompt_override or base)
        last_report = next((a.qc for a in reversed(prior) if a.qc is not None), None)
        # Unverified vision checks describe provider outages, not the asset: keep them out of
        # the rewrite request so an outage message never steers the prompt.
        issues = (
            [
                f"{c.name}: {c.detail}" if c.detail else c.name
                for c in last_report.failed_checks
                if not is_vision_unverified_check(c)
            ]
            if last_report
            else []
        )
        hints = last_report.fix_hints if last_report else []
        if _has_actionable_director_note(state.director_note):
            assert state.director_note is not None
            hints = [state.director_note.strip(), *hints]

        with self._lock:
            llm = self._llm
        if llm is not None:
            prompt_label = "ORIGINAL PROMPT" if clean_slate else "CURRENT PROMPT"
            system_prompt = (
                prompts.REWRITE_CLEAN_SLATE_SYSTEM if clean_slate else prompts.REWRITE_SYSTEM
            )
            staging = shot_staging_without_manifest(shot)
            extra_sections: list[str] = []
            if prop_context:
                extra_sections.append(
                    "HERO PROPS (preserve exact physical scale, visibility, and design):\n"
                    + "\n".join(f"- {item}" for item in prop_context)
                )
            if kind is AssetKind.VIDEO:
                still_ctx = (
                    (
                        shot.spec.still_scene
                        if shot.spec is not None and shot.spec.still_scene
                        else ""
                    )
                    or shot.still.prompt_override
                    or shot.still_prompt
                    or ""
                ).strip()
                if still_ctx:
                    extra_sections.append(
                        f"OPENING FRAME CONTEXT (do not re-describe):\n{still_ctx[:400]}"
                    )
            if kind is AssetKind.STILL and shot.type.shows_singer and staging.is_silhouette:
                extra_sections.append(
                    "INVARIANTS:\n"
                    "- Keep the character staged as a dark/rim-lit silhouette (do not brighten "
                    "the front face)."
                )
            if kind is AssetKind.VIDEO:
                video_invariants: list[str] = []
                if is_background_drift_failure(last_report):
                    video_invariants.append(
                        "- Keep the opening frame's environment, architecture, parked elements, "
                        "and props consistent with no newly entering moving figures or passing "
                        "traffic, while preserving the requested camera or subject travel."
                        if prompts.has_camera_or_subject_travel(f"{base} {source_prompt}")
                        else "- Lock the background scenery, parked elements, props, and frame "
                        "perimeter identically to Frame 1 with no newly entering moving figures "
                        "or passing traffic; confine motion strictly to facial singing and subtle "
                        "upper-body delivery."
                    )
                issue_blob = " ".join([*issues, *hints])
                if _WARDROBE_DRIFT_RE.search(issue_blob):
                    video_invariants.append(
                        "- Keep the opening frame's exact wardrobe, colors, and accessories "
                        "unchanged across the entire clip."
                    )
                if _EXTRA_ACTION_RE.search(issue_blob):
                    video_invariants.append(
                        "- Simplify to one calm, concrete primary movement with grounded posture "
                        "and steady hands; omit secondary gestures."
                    )
                if _FRAME_CLIPPING_RE.search(issue_blob):
                    video_invariants.append(
                        "- Use a locked or minimal steady camera framing that keeps subject "
                        "headroom and focal props comfortably inside frame margins throughout."
                    )
                if shot.type is ShotType.PERFORMANCE and (
                    staging.is_hands_detail or _HANDS_FACE_LEAK_RE.search(issue_blob)
                ):
                    video_invariants.append(
                        "- Keep framing tightly locked on the hands and focal object from "
                        "Frame 1; never pull back, zoom out, or tilt up to reveal any face, "
                        "head, or torso."
                    )
                if shot.type is ShotType.LIPSYNC and _SMILE_ISSUE_RE.search(issue_blob):
                    video_invariants.append(
                        "- This is an active singing/rapping LIPSYNC shot: fix unwanted smiles "
                        "with a serious, unsmiling vocal expression (relaxed cheeks, firm brow, "
                        "no grin) while preserving natural full vocal mouth articulation — NEVER "
                        "write 'lips closed', 'mouth closed', 'lightly parted', or "
                        "'no wide-open mouth'."
                    )
                if video_invariants:
                    extra_sections.append("INVARIANTS:\n" + "\n".join(video_invariants))
            extra_block = ("\n\n" + "\n\n".join(extra_sections)) if extra_sections else ""
            effective_framing = staging.framing
            request = (
                f"ASSET: {kind.value} for a {shot.type.value} shot, framing "
                f"{effective_framing.value}\n"
                f"{prompt_label}:\n{source_prompt}{extra_block}\n\nPROBLEMS FOUND:\n"
                + "\n".join(f"- {issue}" for issue in issues or ["(none recorded)"])
                + "\n\nSUGGESTED FIXES:\n"
                + "\n".join(f"- {hint}" for hint in hints or ["(none)"])
            )
            try:
                reply = llm.complete_json(
                    system=system_prompt,
                    content=[text_block(request)],
                    schema=_RewriteReply,
                )
                if reply.prompt.strip():
                    rewritten = reply.prompt.strip()
                    if kind is AssetKind.VIDEO and shot.type is ShotType.LIPSYNC:
                        rewritten = prompts.strip_closed_mouth_directives_for_lipsync(rewritten)
                    if (
                        kind is AssetKind.VIDEO
                        and is_background_drift_failure(last_report)
                        and "strict background lock:" not in rewritten.lower()
                    ):
                        strict_lock = prompts.strict_background_lock_for(f"{base} {source_prompt}")
                        rewritten = f"{rewritten} {strict_lock}".strip()
                    return rewritten
            except LLMUnavailableError as exc:
                with self._lock:
                    first_disable = self._llm is not None
                    self._llm = None
                if first_disable:
                    log.warning(
                        "Prompt rewrite unavailable for %s (%s); disabling LLM rewrites for "
                        "this run",
                        shot.id,
                        exc,
                    )
            except LLMError as exc:
                log.warning("Prompt rewrite failed for %s (%s); appending fix hints", shot.id, exc)

        base_norm = " ".join(source_prompt.split()).casefold()
        seen_keys: set[str] = set()
        additions: list[str] = []
        for raw_hint in hints:
            cleaned = " ".join(raw_hint.split())
            if not cleaned:
                continue
            key = cleaned.rstrip(".!?").casefold()
            if not key or key in seen_keys or key in base_norm:
                continue
            seen_keys.add(key)
            additions.append(cleaned)
        if (
            kind is AssetKind.VIDEO
            and is_background_drift_failure(last_report)
            and "strict background lock:" not in base_norm
        ):
            additions.append(prompts.strict_background_lock_for(f"{base} {source_prompt}"))
        fallback_text = " ".join([source_prompt, *additions]).strip()
        if kind is AssetKind.VIDEO and shot.type is ShotType.LIPSYNC:
            fallback_text = prompts.strip_closed_mouth_directives_for_lipsync(fallback_text)
        return fallback_text
