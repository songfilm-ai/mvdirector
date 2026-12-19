# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Quality gate for stills. Runs before video generation, where failures are cheapest."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from mvdirector.config import QCConfig, VideoConfig
from mvdirector.models import (
    DEFAULT_OPENING_SECONDS,
    AssetKind,
    CheckResult,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    QCReport,
    Shot,
    ShotType,
)
from mvdirector.planning.prompts import (
    effective_shot_framing,
    has_stylized_proportions,
    is_distant_subject_prompt,
    is_face_obscured_prompt,
    is_hands_detail_prompt,
    is_macro_detail_prompt,
    is_overhead_wide_prompt,
    is_profile_view_prompt,
    is_rear_view_prompt,
    is_silhouette_prompt,
)
from mvdirector.qc.common import (
    dimensions_check,
    identity_check,
    vision_checks,
    vision_identity_check,
)
from mvdirector.qc.faces import Face, FaceAnalyzer, IdentityReference, load_rgb
from mvdirector.qc.remote import LocalQCBackends, RemoteImageQCResult, RemoteLocalQCExecutor
from mvdirector.qc.scoring import aggregate, linear_score, skipped
from mvdirector.qc.vision import VisionJudge

log = logging.getLogger(__name__)

_SHARPNESS_SIDE = 512


def sharpness(image: np.ndarray) -> float:
    """Variance of the Laplacian of a downscaled grayscale copy; low means blurry."""
    gray = Image.fromarray(image).convert("L")
    gray.thumbnail((_SHARPNESS_SIDE, _SHARPNESS_SIDE))
    pixels = np.asarray(gray, dtype=np.float64)
    if pixels.shape[0] < 3 or pixels.shape[1] < 3:
        return 0.0
    laplacian = (
        -4.0 * pixels[1:-1, 1:-1]
        + pixels[:-2, 1:-1]
        + pixels[2:, 1:-1]
        + pixels[1:-1, :-2]
        + pixels[1:-1, 2:]
    )
    return float(laplacian.var())


_BROLL_MIN_FACE_CONFIDENCE = 0.80
_MAX_REF_FACE_CACHE_ENTRIES = 256
_NONHUMAN_FACE_RE = re.compile(
    r"\b(?:skeleton|skeletal|skull|cranium|full[- ]face\s+mask|domino\s+mask|masquerade\s+mask|"
    r"eye\s+mask|helmeted|faceless|robotic\s+head|automaton|puppet\w*|muppet\w*|marionette\w*|"
    r"plushie\w*|plush\s+(?:puppet|toy|doll|character|creature|animal|figure|head|face)|"
    r"felt\s+(?:puppet|doll|character|figurine|face|head)|button\s+eyes|claymation|"
    r"(?:clay|ceramic|porcelain|wooden|painted|miniature|stop[\s-]?motion)\s+figurine|"
    r"rag[\s-]?doll|mascot\s+(?:costume|character|head|suit|figure))\b",
    re.IGNORECASE,
)

# Stylized/puppet characters intentionally have oversized heads compared to human proportions.
_STYLIZED_MAX_FACE_SCALE: dict[Framing, float] = {
    Framing.WIDE: 2.0,
    Framing.MEDIUM: 1.6,
    Framing.MEDIUM_CLOSE: 1.45,
    Framing.CLOSE_UP: 1.0,
}
_STYLIZED_HARD_TOO_LARGE_MULTIPLIER = 1.35
# Borderline oversize face-height multipliers eligible for Vision-verified softening.
# On realistic 16:9 shots, slight perspective or loose lens crops routinely yield face boxes just
# above nominal ceilings (WIDE: 11-14%, MEDIUM: 26-30%, MEDIUM_CLOSE: 46-50%). When Vision QC
# runs and confirms both vision_spec and vision_artifacts pass, soften these marginal overages
# from hard=True to hard=False; severe scale collapse above these caps remains a fast hard fail.
_OVERSIZE_SOFTENABLE_MULTIPLIERS: dict[Framing, float] = {
    Framing.WIDE: 1.4,
    Framing.MEDIUM: 1.2,
    Framing.MEDIUM_CLOSE: 1.12,
}
_WIDE_CONTEXT_MULTIPLIER = 1.6
_WIDE_CONTEXT_CUE_RE = re.compile(
    r"\b(?:medium[\s-]?wide|two[\s-]?shot|three[\s-]?shot|group\s+shot|"
    r"seated\s+(?:at|in|inside|around|across|beside|together)|booth|table|sofa|couch|"
    r"bench|car\s+interior|cab\s+interior|vehicle\s+interior|dining|facing\s+each\s+other)\b",
    re.IGNORECASE,
)
# Narrow soft-tolerance band on undersize face_framing (up to 2 percentage points below
# min_face_fraction, capped at 35% of the framing minimum so WIDE's 3% floor doesn't collapse).
# For MEDIUM_CLOSE shots carrying declared props (e.g. a waist/chest-held instrument), widen the
# Vision-verified softenable floor slightly so well-composed prop shots aren't exhausted while
# keeping the strict Vision QC gate (>= _UNDERSIZE_VISION_MIN_SCORE, spec/artifacts/character pass).
_UNDERSIZE_SOFTENABLE_BAND = 0.02
_UNDERSIZE_SOFTENABLE_MAX_RATIO = 0.35
_UNDERSIZE_PROP_MEDIUM_CLOSE_BAND = 0.06
_UNDERSIZE_PROP_MEDIUM_CLOSE_FLOOR = 0.11
_UNDERSIZE_VISION_MIN_SCORE = 0.75

_ANGLE_REAR_RE = re.compile(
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
_PROMPT_REAR_EXTRA_RE = re.compile(
    r"\b(?:"
    r"(?:turned|walking|striding|looking)\s+away\s+from\s+(?:the\s+)?(?:camera|lens)"
    r"|(?:seen|viewed|filmed|framed|shot|captured|photographed|shown)\s+from\s+(?:the\s+)?(?:back|rear)"
    r"|(?:back|rear)\s+of\s+(?:the\s+|his\s+|her\s+|their\s+)?(?:head|shoulders|neck)\s+"
    r"(?:facing|toward)\s+(?:the\s+)?(?:camera|lens)"
    r")\b",
    re.IGNORECASE,
)
_ANGLE_SILHOUETTE_RE = re.compile(r"\bsilhouett(?:es?|ed|ing)\b", re.IGNORECASE)
_ANGLE_OVERHEAD_RE = re.compile(
    r"\b(?:overhead|top[\s-]+down|bird'?s[\s-]+eye|directly\s+above)\b",
    re.IGNORECASE,
)
_THREE_QUARTER_ANGLE_RE = re.compile(r"\b(?:three[\s-]?quarters?|3/4)\b", re.IGNORECASE)
_ANGLE_STRICT_PROFILE_RE = re.compile(
    r"(?<!low\s)(?<!high\s)(?<!-)\b(?:"
    r"(?:strict|full|sharp|side|90[\s-]?degree)?\s*profile"
    r"|strict\s+side(?:\s+view|\s+angle)?"
    r"|side[\s-]+on"
    r")\b",
    re.IGNORECASE,
)
_ANGLE_OCCLUDED_RE = re.compile(
    r"\b(?:"
    r"occlud(?:ed|ing)|obscur(?:ed|ing)|obstruct(?:ed|ing)|conceal(?:ed|ing)"
    r"|hidden\s+face|face\s+hidden|head\s+down|looking\s+(?:away|down)|turned\s+away|averted"
    r")\b",
    re.IGNORECASE,
)
_PROMPT_OCCLUDED_EXTRA_RE = re.compile(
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
_ANGLE_INSERT_RE = re.compile(
    r"\b(?:insert(?:\s+shot)?|macro(?:\s+(?:detail|shot|view))?|detail(?:\s+shot)?)\b",
    re.IGNORECASE,
)
_INSERT_CUE_RE = re.compile(
    r"\b(?:insert(?:\s+shot)?|detail(?:\s+shot)?|"
    r"macro(?:\s+(?:close[\s-]?up|shot|view|detail|insert))?|extreme\s+close[\s-]?up)\b",
    re.IGNORECASE,
)
_INSERT_FACE_RE = re.compile(
    r"\b(?:face|facial|eyes?|eyebrows?|brows?|lips?|mouth|jaw|jawline|cheeks?|forehead|chin|"
    r"nose|gaze|gazing|portrait|head[\s-]+and[\s-]+shoulders|singing|smiles?|smiling|"
    r"profile|torso|waist)\b",
    re.IGNORECASE,
)
_INSERT_NEG_PREFIX_RE = re.compile(
    r"\b(?:no|without|neither|nor|never|avoid(?:ing)?|omit(?:ting)?|exclud(?:e|ing)|"
    r"not\s+(?:showing|including|a|an|the|any))\s+"
    r"(?:(?:the|a|an|any|visible|human|showing|including|or|and|nor|"
    r"face|facial|eyes?|head|mouth|lips?|chin|jaw|nose|portrait|profile|torso|waist|"
    r"singer'?s|performer'?s|character'?s)\s+){0,4}$",
    re.IGNORECASE,
)
_INSERT_OUT_SUFFIX_RE = re.compile(
    r"^(?:\s*(?:/|\band\b|\bor\b)\s*(?:the\s+|her\s+|his\s+|their\s+)?"
    r"(?:face|facial(?:\s+features?)?|head|eyes?|mouth|lips?|chin|nose|neck|ears?|hair)){0,2}"
    r"(?:\s+(?:is|are|was|were|stays?|remains?|kept|held|left))?"
    r"(?:\s+(?:mostly|largely|mainly|completely|entirely|totally|fully|strictly|"
    r"intentionally|deliberately))?"
    r"\s+(?:out\s+of\s+(?:the\s+)?(?:frame|view|shot|camera)|off[\s-]?(?:screen|camera|frame)|"
    r"not\s+(?:visible|shown|in\s+(?:the\s+)?(?:frame|view|shot))|"
    r"unseen|hidden|obscured|excluded|absent|cropped\s+out)\b",
    re.IGNORECASE,
)
_ANGLE_DISTANT_RE = re.compile(
    r"\b(?:distant(?:\s+wide)?|extreme\s+(?:wide|long)|very\s+wide|long\s+shot|aerial)\b",
    re.IGNORECASE,
)
_EXTREME_WIDE_OR_DISTANT_RE = re.compile(
    r"\b(?:extreme\s+(?:wide|long)|very\s+(?:wide|distant)|far\s+away)\b",
    re.IGNORECASE,
)


def _has_unnegated_face_cue(text: str) -> bool:
    for match in _INSERT_FACE_RE.finditer(text):
        clause_prefix = re.split(r"[,.;:!?()]", text[: match.start()])[-1]
        if _INSERT_NEG_PREFIX_RE.search(clause_prefix):
            continue
        clause_suffix = re.split(r"[,.;:!?()]", text[match.end() :], maxsplit=1)[0]
        if _INSERT_OUT_SUFFIX_RE.match(clause_suffix):
            continue
        return True
    return False


def _is_rear_or_back_view(angle: str, raw_prompt: str) -> bool:
    return bool(
        is_rear_view_prompt(raw_prompt)
        or _PROMPT_REAR_EXTRA_RE.search(raw_prompt)
        or (angle and (is_rear_view_prompt(angle) or _ANGLE_REAR_RE.search(angle)))
    )


def _is_silhouette_shot(angle: str, raw_prompt: str) -> bool:
    return bool(
        is_silhouette_prompt(raw_prompt)
        or (angle and (is_silhouette_prompt(angle) or _ANGLE_SILHOUETTE_RE.search(angle)))
    )


def _is_overhead_view(angle: str, raw_prompt: str) -> bool:
    return bool(
        is_overhead_wide_prompt(raw_prompt)
        or (angle and (is_overhead_wide_prompt(angle) or _ANGLE_OVERHEAD_RE.search(angle)))
    )


def _is_strict_profile_shot(angle: str, raw_prompt: str) -> bool:
    if is_profile_view_prompt(raw_prompt):
        return True
    if not angle:
        return False
    if _THREE_QUARTER_ANGLE_RE.search(angle):
        return False
    return bool(is_profile_view_prompt(angle) or _ANGLE_STRICT_PROFILE_RE.search(angle))


def _is_occluded_shot(angle: str, raw_prompt: str) -> bool:
    return bool(
        is_face_obscured_prompt(raw_prompt)
        or _PROMPT_OCCLUDED_EXTRA_RE.search(raw_prompt)
        or (angle and (is_face_obscured_prompt(angle) or _ANGLE_OCCLUDED_RE.search(angle)))
    )


_LOWER_BODY_DETAIL_RE = re.compile(
    r"\b(?:boots?|shoes?|sneakers?|footwear|heels?|ankles?|footsteps?|feet|legs?|knees?|"
    r"coat\s+hem|dress\s+hem|trouser\s+hem|skirt\s+hem)\b",
    re.IGNORECASE,
)


def _is_non_face_insert_shot(angle: str, raw_prompt: str) -> bool:
    if is_hands_detail_prompt(raw_prompt):
        return True
    has_insert_cue = bool(
        is_macro_detail_prompt(raw_prompt)
        or _INSERT_CUE_RE.search(raw_prompt)
        or (angle and _ANGLE_INSERT_RE.search(angle))
    )
    return has_insert_cue and not _has_unnegated_face_cue(raw_prompt)


_LOWER_BODY_SUBJECT_LEAD_RE = re.compile(
    r"^\s*(?:(?:close[- ]?up|low[- ]?angle|tight|ground[- ]?level)\s+(?:shot\s+)?of\s+)?"
    r"(?:(?:rows?|dozens?|lines?|pairs?)\s+of\s+|"
    r"(?:the\s+)?[A-Za-z]+(?:\s+[A-Za-z]+)?'s\s+)?"
    r"(?:(?:dark|light|worn|scuffed|wet|muddy|dusty|leather|white|black|brown|red|heavy)\s+){0,3}"
    r"(?:boots?|shoes?|sneakers?|footwear|heels?|ankles?|footsteps?|feet|legs?|knees?|"
    r"coat\s+hem|dress\s+hem|trouser\s+hem|skirt\s+hem)\b",
    re.IGNORECASE,
)


def _is_lower_body_detail_shot(shot: Shot, angle: str, raw_prompt: str) -> bool:
    """True for intentional non-lipsync footwear/lower-body detail shots with no frontal face."""
    if not raw_prompt or not _LOWER_BODY_DETAIL_RE.search(raw_prompt):
        return False
    if _has_unnegated_face_cue(raw_prompt):
        return False
    face_vis = shot.spec.face_visibility if shot.spec is not None else None
    if face_vis in (
        FaceVisibilityMode.HANDS_DETAIL,
        FaceVisibilityMode.OBSCURED,
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.NONE,
    ):
        return True
    if _is_occluded_shot(angle, raw_prompt):
        return True
    return bool(_LOWER_BODY_SUBJECT_LEAD_RE.search(raw_prompt))


def _is_distant_wide_shot(angle: str, raw_prompt: str, effective_framing: Framing) -> bool:
    if angle and _ANGLE_DISTANT_RE.search(angle):
        return True
    if effective_framing is not Framing.WIDE:
        return False
    return bool(
        is_distant_subject_prompt(raw_prompt) or _EXTREME_WIDE_OR_DISTANT_RE.search(raw_prompt)
    )


def _is_context_relaxed_wide(manifest: Manifest, shot: Shot, effective_framing: Framing) -> bool:
    """True for non-distant WIDE compositions (multi-subject, booth/table/medium-wide framing)."""
    if effective_framing is not Framing.WIDE:
        return False
    raw_prompt = shot.still.prompt_override or shot.still_prompt or shot.motion_prompt or ""
    angle = shot.camera_angle or ""
    if _is_distant_wide_shot(angle, raw_prompt, effective_framing):
        return False
    return len(manifest.visible_characters(shot)) >= 2 or bool(
        _WIDE_CONTEXT_CUE_RE.search(raw_prompt) or (angle and _WIDE_CONTEXT_CUE_RE.search(angle))
    )


def _has_empty_cast_in_multichar_manifest(manifest: Manifest, shot: Shot) -> bool:
    """True when a multi-character manifest shot explicitly assigns no visible or singing cast."""
    return (
        bool(manifest.characters)
        and not shot.characters
        and shot.character is None
        and not shot.singers
    )


def _characters_text(manifest: Manifest, shot: Shot, *, singing_only: bool = False) -> str:
    entries = (
        manifest.singing_characters(shot) if singing_only else manifest.visible_characters(shot)
    )
    if not entries:
        return ""
    return " ".join(
        f"{char.name} {char.appearance} {char.pinned()}".strip() for _, char, _ in entries
    ).strip()


def _has_nonhuman_face(manifest: Manifest, shot: Shot, *, singing_only: bool = False) -> bool:
    """True when a visible/singing character (or style) has a non-human, masked, or puppet head."""
    char_text = _characters_text(manifest, shot, singing_only=singing_only)
    if not char_text:
        return False
    combined = f"{char_text} {manifest.visual_bible.style}"
    return bool(_NONHUMAN_FACE_RE.search(combined))


def _uses_stylized_proportions(manifest: Manifest, shot: Shot) -> bool:
    """True when the project style or visible characters intentionally use stylized proportions."""
    return has_stylized_proportions(
        manifest.visual_bible.style,
        _characters_text(manifest, shot),
    )


class ImageQC:
    def __init__(
        self,
        qc: QCConfig,
        video: VideoConfig,
        face_analyzer: FaceAnalyzer | None,
        vision: VisionJudge | None,
        *,
        opening_seconds: float = DEFAULT_OPENING_SECONDS,
        remote_local_qc: RemoteLocalQCExecutor | None = None,
        local_fallback: Callable[[], LocalQCBackends] | None = None,
    ) -> None:
        self._qc = qc
        self._cfg = qc.image
        self._video = video
        self._faces = face_analyzer
        self._vision = vision
        self._opening_seconds = opening_seconds
        self._remote_local_qc = remote_local_qc
        self._local_fallback = local_fallback
        self._ref_face_cache: dict[tuple[str, int, int], bool] = {}
        self._ref_face_lock = threading.Lock()

    def _reference_has_detectable_face(self, reference_image: Path | None) -> bool | None:
        """Probe whether the active face detector recognizes a face on the locked reference image.

        Returns ``None`` if no readable reference image is available, ``True`` if at least one face
        is detected, and ``False`` if the detector finds zero faces on the reference itself.
        """
        if self._faces is None or reference_image is None:
            return None
        try:
            stat = reference_image.stat()
            if not reference_image.is_file() or stat.st_size <= 0:
                return None
        except OSError:
            return None
        cache_key = (str(reference_image), stat.st_mtime_ns, stat.st_size)
        with self._ref_face_lock:
            cached = self._ref_face_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            ref_rgb = load_rgb(reference_image)
            detected = bool(self._faces.faces(ref_rgb))
        except (
            OSError,
            UnidentifiedImageError,
            ValueError,
            RuntimeError,
            Image.DecompressionBombError,
        ):
            return None
        with self._ref_face_lock:
            if len(self._ref_face_cache) >= _MAX_REF_FACE_CACHE_ENTRIES:
                self._ref_face_cache.pop(next(iter(self._ref_face_cache)))
            self._ref_face_cache[cache_key] = detected
        return detected

    def _opening_margin(self, shot: Shot) -> float:
        margin = self._qc.opening_threshold_margin
        if margin > 0.0 and shot.is_opening_at(self._opening_seconds):
            return margin
        return 0.0

    @staticmethod
    def _effective_framing_for(shot: Shot) -> Framing:
        """Reconcile planned ``shot.framing`` against explicit wide/distant still-prompt prose."""
        raw_prompt = shot.still.prompt_override or shot.still_prompt
        angle = shot.camera_angle
        non_portrait = shot.type is ShotType.PERFORMANCE and (
            _is_rear_or_back_view(angle, raw_prompt)
            or _is_silhouette_shot(angle, raw_prompt)
            or is_hands_detail_prompt(raw_prompt)
            or (shot.framing is Framing.CLOSE_UP and _is_non_face_insert_shot(angle, raw_prompt))
        )
        return effective_shot_framing(shot, raw_prompt, non_portrait_performance=non_portrait)

    def _effective_wide_max(
        self, manifest: Manifest, shot: Shot, effective_framing: Framing, base_maximum: float
    ) -> float:
        if _is_context_relaxed_wide(manifest, shot, effective_framing):
            return min(1.0, base_maximum * _WIDE_CONTEXT_MULTIPLIER)
        return base_maximum

    def _is_softenable_oversize_framing(
        self, check: CheckResult, shot: Shot, manifest: Manifest | None = None
    ) -> bool:
        """True for borderline oversize ``face_framing`` on WIDE/MEDIUM/MEDIUM_CLOSE shots."""
        if not shot.type.shows_singer:
            return False
        effective_framing = self._effective_framing_for(shot)
        multiplier = _OVERSIZE_SOFTENABLE_MULTIPLIERS.get(effective_framing)
        if multiplier is None:
            return False
        if check.name != "face_framing" or check.status is not CheckStatus.FAILED or not check.hard:
            return False
        if "second_face_height_fraction" in check.metrics:
            return False
        lo = self._cfg.min_face_fraction.get(effective_framing, 0.0)
        hi = self._cfg.max_face_fraction.get(effective_framing, 1.0)
        if manifest is not None:
            hi = self._effective_wide_max(manifest, shot, effective_framing, hi)
        hard_cap = hi * multiplier
        frac = check.metrics.get("face_height_fraction")
        return frac is not None and lo <= frac <= hard_cap

    def _is_softenable_undersize_framing(self, check: CheckResult, shot: Shot) -> bool:
        """True for narrow near-miss undersize ``face_framing`` just below ``min_face_fraction``."""
        if not shot.type.shows_singer:
            return False
        if check.name != "face_framing" or check.status is not CheckStatus.FAILED or not check.hard:
            return False
        if "second_face_height_fraction" in check.metrics:
            return False
        effective_framing = self._effective_framing_for(shot)
        lo = self._cfg.min_face_fraction.get(effective_framing, 0.0)
        if lo <= 0.0:
            return False
        if effective_framing is Framing.MEDIUM_CLOSE and bool(shot.props):
            soft_floor = max(
                _UNDERSIZE_PROP_MEDIUM_CLOSE_FLOOR,
                lo - _UNDERSIZE_PROP_MEDIUM_CLOSE_BAND,
            )
        else:
            band = min(_UNDERSIZE_SOFTENABLE_BAND, lo * _UNDERSIZE_SOFTENABLE_MAX_RATIO)
            soft_floor = max(0.0, lo - band)
        frac = check.metrics.get("face_height_fraction")
        return frac is not None and soft_floor <= frac < lo

    def _is_softenable_framing(
        self, check: CheckResult, shot: Shot, manifest: Manifest | None = None
    ) -> bool:
        return self._is_softenable_oversize_framing(
            check, shot, manifest=manifest
        ) or self._is_softenable_undersize_framing(check, shot)

    def _vision_overall_score(self, checks: list[CheckResult]) -> float | None:
        """Weighted mean across active scored ``vision_*`` checks, or ``None`` if none ran."""
        total_w = 0.0
        total_s = 0.0
        for check in checks:
            if (
                check.name in ("vision_spec", "vision_artifacts", "vision_character")
                and check.status is not CheckStatus.SKIPPED
                and check.score is not None
            ):
                weight = self._qc.weights.get(check.name, check.weight)
                if weight > 0.0:
                    total_w += weight
                    total_s += check.score * weight
        if total_w <= 0.0:
            return None
        return total_s / total_w

    def evaluate_local_checks(
        self,
        path: Path,
        shot: Shot,
        manifest: Manifest,
        reference: IdentityReference | None,
        *,
        reference_image: Path | None = None,
        expected_size: tuple[int, int] | None = None,
        margin: float | None = None,
        image: np.ndarray | None = None,
    ) -> RemoteImageQCResult:
        """Run deterministic (non-vision) image QC checks locally."""
        rgb = load_rgb(path) if image is None else image
        height, width = rgb.shape[:2]
        target_w, target_h = expected_size or (self._video.width, self._video.height)
        eff_margin = self._opening_margin(shot) if margin is None else margin
        checks: list[CheckResult] = [
            dimensions_check(
                width,
                height,
                target_w,
                target_h,
                self._cfg.aspect_tolerance,
                self._cfg.min_resolution_scale,
            ),
            self._sharpness_check(rgb),
        ]
        deferred_faces: list[Face] | None = None
        if shot.type.shows_singer:
            face_checks, deferred_faces = self._deterministic_face_checks(
                rgb,
                shot,
                manifest,
                reference,
                reference_image=reference_image,
                margin=eff_margin,
            )
            checks += face_checks
        else:
            checks += self._broll_face_checks(rgb)
        return RemoteImageQCResult(checks=checks, deferred_faces=deferred_faces)

    def _ensure_local_backends(
        self, reference: IdentityReference | None
    ) -> IdentityReference | None:
        """Load in-process backends when a remote executor declined, so no check is skipped."""
        if self._local_fallback is None:
            return reference
        if self._faces is None:
            self._faces = self._local_fallback().faces
        binder = getattr(reference, "bind_analyzer", None)
        if callable(binder):
            binder(self._faces)
        return reference

    def evaluate(
        self,
        path: Path,
        shot: Shot,
        manifest: Manifest,
        reference: IdentityReference | None,
        *,
        reference_image: Path | None = None,
        extra_references: list[tuple[str, Path]] | None = None,
        expected_size: tuple[int, int] | None = None,
    ) -> QCReport:
        margin = self._opening_margin(shot)
        effective_pass = min(1.0, self._qc.pass_score + margin)
        image: np.ndarray | None = None
        local_result: RemoteImageQCResult | None = None
        if self._remote_local_qc is not None:
            local_result = self._remote_local_qc.evaluate_image_local(
                path=path,
                shot=shot,
                manifest=manifest,
                reference_image=reference_image,
                reference_images=reference.paths if reference is not None else [],
                expected_size=expected_size,
                margin=margin,
                effective_pass=effective_pass,
                qc_config=self._qc,
                video_config=self._video,
            )
        if local_result is None:
            reference = self._ensure_local_backends(reference)
            image = load_rgb(path)
            local_result = self.evaluate_local_checks(
                path,
                shot,
                manifest,
                reference,
                reference_image=reference_image,
                expected_size=expected_size,
                margin=margin,
                image=image,
            )
        checks = list(local_result.checks)
        deferred_faces = local_result.deferred_faces

        non_softenable_hard = [
            c.name
            for c in checks
            if c.status is CheckStatus.FAILED
            and c.hard
            and not self._is_softenable_framing(c, shot, manifest=manifest)
        ]
        if self._qc.skip_vision_on_hard_fail and non_softenable_hard:
            reason = f"skipped vision QC after hard failure in: {', '.join(non_softenable_hard)}"
            if deferred_faces is not None:
                checks.append(skipped("identity", reason))
            checks.append(skipped("vision_fast_failed", reason))
            return aggregate(checks, self._qc.weights, effective_pass)

        if deferred_faces is not None and reference is not None:
            if image is None:
                image = load_rgb(path)
            eff_vi_min = min(1.0, self._cfg.vision_identity_hard_min + margin)
            checks.append(
                vision_identity_check(
                    self._vision,
                    [(image, deferred_faces)],
                    reference,
                    min_face_px=self._cfg.vision_identity_min_face_px,
                    hard_min=eff_vi_min,
                    good=max(self._cfg.vision_identity_good, eff_vi_min),
                    pass_score=effective_pass,
                )
            )
            non_softenable_hard = [
                c.name
                for c in checks
                if c.status is CheckStatus.FAILED
                and c.hard
                and not self._is_softenable_framing(c, shot, manifest=manifest)
            ]
            if self._qc.skip_vision_on_hard_fail and non_softenable_hard:
                checks.append(
                    skipped(
                        "vision_fast_failed",
                        (
                            "skipped vision QC after hard failure in: "
                            f"{', '.join(non_softenable_hard)}"
                        ),
                    )
                )
                return aggregate(checks, self._qc.weights, effective_pass)

        checks += vision_checks(
            self._vision,
            [path],
            shot,
            manifest,
            AssetKind.STILL,
            min(1.0, self._cfg.vision_hard_min + margin),
            min(1.0, self._cfg.vision_character_hard_min + margin),
            reference_image,
            extra_references=extra_references,
            spec_hard_min=min(1.0, self._cfg.vision_spec_hard_min + margin),
        )
        # Soften borderline oversize face_framing (WIDE/MEDIUM/MEDIUM_CLOSE) when Vision QC
        # confirms spec and artifacts pass, and soften narrow near-miss undersize face_framing
        # when overall Vision QC score is high without character/spec/artifact failures.
        if shot.type.shows_singer:
            by_name = {c.name: c for c in checks}
            v_spec = by_name.get("vision_spec")
            v_art = by_name.get("vision_artifacts")
            v_char = by_name.get("vision_character")
            vision_spec_art_passed = (
                v_spec is not None
                and v_spec.status is CheckStatus.PASSED
                and v_art is not None
                and v_art.status is CheckStatus.PASSED
            )
            vision_score = self._vision_overall_score(checks)
            undersize_vision_high = (
                vision_spec_art_passed
                and (v_char is None or v_char.status is not CheckStatus.FAILED)
                and vision_score is not None
                and vision_score >= max(effective_pass, _UNDERSIZE_VISION_MIN_SCORE)
            )
            if vision_spec_art_passed or undersize_vision_high:
                checks = [
                    c.model_copy(update={"hard": False})
                    if (
                        (
                            vision_spec_art_passed
                            and self._is_softenable_oversize_framing(c, shot, manifest=manifest)
                        )
                        or (
                            undersize_vision_high and self._is_softenable_undersize_framing(c, shot)
                        )
                    )
                    else c
                    for c in checks
                ]
        return aggregate(checks, self._qc.weights, effective_pass)

    def _broll_face_checks(self, image: np.ndarray) -> list[CheckResult]:
        if self._faces is None:
            return []
        faces = [
            f
            for f in self._faces.faces(image)
            if f.confidence is None or f.confidence >= _BROLL_MIN_FACE_CONFIDENCE
        ]
        biggest = faces[0].height_fraction if faces else 0.0
        unexpected = biggest >= self._cfg.broll_max_face_fraction
        return [
            CheckResult(
                name="no_people",
                status=CheckStatus.FAILED if unexpected else CheckStatus.PASSED,
                hard=True,
                score=0.0 if unexpected else None,
                detail=(
                    f"unexpected face detected in cutaway ({biggest:.0%} of frame height)"
                    if unexpected
                    else ""
                ),
                fix_hint=(
                    "Remove all people, faces, and human figures; show only the empty location "
                    "or object."
                    if unexpected
                    else None
                ),
                metrics={"broll_face_height_fraction": round(biggest, 4)},
            )
        ]

    def _sharpness_check(self, image: np.ndarray) -> CheckResult:
        value = sharpness(image)
        score = linear_score(value, self._cfg.sharpness_bad, self._cfg.sharpness_good)
        failed = value < self._cfg.sharpness_bad
        return CheckResult(
            name="sharpness",
            status=CheckStatus.FAILED if failed else CheckStatus.PASSED,
            score=score,
            detail="image is blurry" if failed else "",
            fix_hint="Ask for sharp focus on the singer's face." if failed else None,
            metrics={"laplacian_variance": round(value, 2)},
        )

    def _face_checks(
        self,
        image: np.ndarray,
        shot: Shot,
        manifest: Manifest,
        reference: IdentityReference | None,
        *,
        reference_image: Path | None = None,
        margin: float = 0.0,
        pass_score: float | None = None,
    ) -> list[CheckResult]:
        checks, deferred_faces = self._deterministic_face_checks(
            image,
            shot,
            manifest,
            reference,
            reference_image=reference_image,
            margin=margin,
        )
        if deferred_faces is not None and reference is not None:
            effective_pass = self._qc.pass_score if pass_score is None else pass_score
            eff_vi_min = min(1.0, self._cfg.vision_identity_hard_min + margin)
            checks.append(
                vision_identity_check(
                    self._vision,
                    [(image, deferred_faces)],
                    reference,
                    min_face_px=self._cfg.vision_identity_min_face_px,
                    hard_min=eff_vi_min,
                    good=max(self._cfg.vision_identity_good, eff_vi_min),
                    pass_score=effective_pass,
                )
            )
        return checks

    def _deterministic_face_checks(
        self,
        image: np.ndarray,
        shot: Shot,
        manifest: Manifest,
        reference: IdentityReference | None,
        *,
        reference_image: Path | None = None,
        margin: float = 0.0,
    ) -> tuple[list[CheckResult], list[Face] | None]:
        if self._faces is None:
            return [
                skipped(name, "face analysis unavailable")
                for name in ("face_present", "face_framing", "identity")
            ], None
        raw_prompt = shot.still.prompt_override or shot.still_prompt
        angle = shot.camera_angle
        effective_framing = self._effective_framing_for(shot)
        is_non_lipsync = shot.type is ShotType.PERFORMANCE
        if is_non_lipsync and _has_empty_cast_in_multichar_manifest(manifest, shot):
            return [
                skipped(name, "non-lip-sync shot with empty cast; face check deferred to vision QC")
                for name in ("face_present", "face_framing", "identity")
            ], None
        if is_non_lipsync and _is_rear_or_back_view(angle, raw_prompt):
            return [
                skipped(name, "rear-view shot; face not expected to face camera")
                for name in ("face_present", "face_framing", "identity")
            ], None
        if is_non_lipsync and _is_silhouette_shot(angle, raw_prompt):
            return [
                skipped(name, "silhouette shot; facial features intentionally obscured")
                for name in ("face_present", "face_framing", "identity")
            ], None
        if (
            is_non_lipsync
            and effective_framing is Framing.CLOSE_UP
            and _is_non_face_insert_shot(angle, raw_prompt)
        ):
            return [
                skipped(name, "non-face insert/detail shot; face intentionally out of frame")
                for name in ("face_present", "face_framing", "identity")
            ], None
        if (
            is_non_lipsync
            and effective_framing in (Framing.CLOSE_UP, Framing.MEDIUM)
            and _is_lower_body_detail_shot(shot, angle, raw_prompt)
        ):
            return [
                skipped(name, "lower-body detail shot; face intentionally out of frame")
                for name in ("face_present", "face_framing", "identity")
            ], None
        if (
            is_non_lipsync
            and effective_framing is Framing.WIDE
            and _is_overhead_view(angle, raw_prompt)
        ):
            return [
                skipped(name, "overhead wide shot; frontal face detector skipped")
                for name in ("face_present", "face_framing", "identity")
            ], None
        faces = self._faces.faces(image)
        if not faces:
            if _has_nonhuman_face(manifest, shot):
                return [
                    skipped(
                        name, "non-human/masked/stylized character; human face detector skipped"
                    )
                    for name in ("face_present", "face_framing", "identity")
                ], None
            if self._reference_has_detectable_face(reference_image) is False:
                return [
                    skipped(
                        name,
                        "face detector did not recognize a face on the locked character "
                        "reference; deferring to vision QC",
                    )
                    for name in ("face_present", "face_framing", "identity")
                ], None
            if is_non_lipsync and _is_distant_wide_shot(angle, raw_prompt, effective_framing):
                return [
                    skipped(
                        name,
                        "distant wide performance shot; frontal face detector deferred to "
                        "vision QC",
                    )
                    for name in ("face_present", "face_framing", "identity")
                ], None
            if is_non_lipsync and _is_occluded_shot(angle, raw_prompt):
                return [
                    skipped(
                        name,
                        "face intentionally obscured or head-down in performance shot; deferred "
                        "to vision QC",
                    )
                    for name in ("face_present", "face_framing", "identity")
                ], None
            if is_non_lipsync and _is_strict_profile_shot(angle, raw_prompt):
                return [
                    skipped(
                        name,
                        "strict profile performance shot; frontal face detector deferred to "
                        "vision QC",
                    )
                    for name in ("face_present", "face_framing", "identity")
                ], None
            if is_non_lipsync and _is_overhead_view(angle, raw_prompt):
                return [
                    skipped(
                        name,
                        "overhead performance shot; frontal face detector deferred to vision QC",
                    )
                    for name in ("face_present", "face_framing", "identity")
                ], None
            return [
                CheckResult(
                    name="face_present",
                    status=CheckStatus.FAILED,
                    hard=True,
                    detail="no face detected",
                    fix_hint="Show the singer facing the camera with the face clearly visible.",
                )
            ], None
        singing_count = len(manifest.singing_characters(shot))
        if singing_count >= 2 and len(faces) < 2:
            if _has_nonhuman_face(manifest, shot, singing_only=True):
                return [
                    skipped(
                        name,
                        "non-human/masked/stylized co-singer; multi-face detector count deferred "
                        "to vision QC",
                    )
                    for name in ("face_present", "face_framing", "identity")
                ], None
            return [
                CheckResult(
                    name="face_present",
                    status=CheckStatus.FAILED,
                    hard=True,
                    detail="only 1 face detected; shot requires both singers visible",
                    fix_hint=(
                        "Show both singers clearly in a medium close-up two-shot with both faces "
                        "and mouths unobstructed."
                    ),
                    metrics={"detected_faces": float(len(faces))},
                )
            ], None
        scored_faces = (
            [(f, s) for f in faces if (s := reference.similarity(f)) is not None]
            if reference is not None
            else []
        )
        singer, similarity = (
            max(scored_faces, key=lambda pair: pair[1]) if scored_faces else (faces[0], None)
        )
        stylized_proportions = _uses_stylized_proportions(manifest, shot)
        minimum = self._cfg.min_face_fraction.get(effective_framing, 0.0)
        base_maximum = self._effective_wide_max(
            manifest,
            shot,
            effective_framing,
            self._cfg.max_face_fraction.get(effective_framing, 1.0),
        )
        maximum = (
            min(1.0, base_maximum * _STYLIZED_MAX_FACE_SCALE.get(effective_framing, 1.0))
            if stylized_proportions
            else base_maximum
        )
        # Allow 1-pixel quantization or half-percentage-point display rounding slack (0.5%) so
        # frames do not hard-fail with self-contradictory messages like "face is 10%; wide allows
        # at most 10%" or "face is 9%; medium needs at least 9%".
        pixel_slack = max(1.0 / max(int(image.shape[0]), 1), 0.005)
        effective_min = max(0.0, minimum - pixel_slack)
        effective_max = min(1.0, maximum + pixel_slack)
        largest_fraction = (
            max(singer.height_fraction, faces[0].height_fraction)
            if singing_count >= 2
            else singer.height_fraction
        )
        co_singer_minimum = minimum * 0.75
        effective_co_min = max(0.0, co_singer_minimum - pixel_slack)
        co_singer_small = (
            singing_count >= 2
            and min(singer.height_fraction, faces[1].height_fraction) < effective_co_min
        )
        too_small = singer.height_fraction < effective_min if singing_count < 2 else co_singer_small
        too_large = largest_fraction > effective_max
        if too_large:
            too_large_hard = (
                largest_fraction > maximum * _STYLIZED_HARD_TOO_LARGE_MULTIPLIER
                if stylized_proportions
                else True
            )
            too_large_hint = (
                f"Pull back to a true {effective_framing.value.replace('_', ' ')} shot showing "
                "more of the surrounding set while keeping the locked character proportions."
                if stylized_proportions
                else (
                    f"Pull back to a true {effective_framing.value.replace('_', ' ')} shot with "
                    "realistic human scale against architecture and natural full-length body "
                    "proportions."
                )
            )
            framing = CheckResult(
                name="face_framing",
                status=CheckStatus.FAILED,
                hard=too_large_hard,
                score=linear_score(largest_fraction, maximum * 1.5, maximum),
                detail=(
                    f"face is {largest_fraction:.0%} of frame height; "
                    f"{effective_framing.value} allows at most {maximum:.0%} "
                    "(subject is too large in frame or vertically squashed)"
                ),
                fix_hint=too_large_hint,
                metrics={"face_height_fraction": round(largest_fraction, 4)},
            )
        elif co_singer_small:
            smaller = min(singer.height_fraction, faces[1].height_fraction)
            framing = CheckResult(
                name="face_framing",
                status=CheckStatus.FAILED,
                hard=True,
                score=linear_score(smaller, co_singer_minimum * 0.5, co_singer_minimum),
                detail=(
                    f"co-singer face is {smaller:.0%} of frame height; "
                    f"{effective_framing.value} two-shot needs at least {co_singer_minimum:.0%}"
                ),
                fix_hint=(
                    "Stage both singers side by side at similar distance in a medium close-up "
                    "two-shot so both mouths are large enough to lip-sync."
                ),
                metrics={
                    "face_height_fraction": round(singer.height_fraction, 4),
                    "second_face_height_fraction": round(faces[1].height_fraction, 4),
                },
            )
        elif (
            too_small
            and is_non_lipsync
            and (
                _is_distant_wide_shot(angle, raw_prompt, effective_framing)
                or _is_occluded_shot(angle, raw_prompt)
                or _is_strict_profile_shot(angle, raw_prompt)
            )
        ):
            framing = skipped(
                "face_framing",
                "non-frontal/occluded/distant performance shot; undersize face_framing "
                "deferred to vision QC",
            )
        else:
            framing = CheckResult(
                name="face_framing",
                status=CheckStatus.FAILED if too_small else CheckStatus.PASSED,
                # The mouth must be large enough to animate, so this is hard for lip-sync shots.
                hard=shot.type is ShotType.LIPSYNC,
                score=linear_score(singer.height_fraction, minimum * 0.5, minimum),
                detail=(
                    f"face is {singer.height_fraction:.0%} of frame height; "
                    f"{effective_framing.value} needs at least {minimum:.0%}"
                )
                if too_small
                else "",
                fix_hint=(
                    f"Frame tighter: a true {effective_framing.value.replace('_', ' ')} on the "
                    "singer."
                    if too_small
                    else None
                ),
                metrics={"face_height_fraction": round(singer.height_fraction, 4)},
            )
        present = CheckResult(
            name="face_present",
            status=CheckStatus.PASSED,
            hard=True,
        )
        if (
            similarity is None
            and reference is not None
            and self._qc.vision_identity
            and self._qc.face_backend != "insightface"
        ):
            # Defer VLM face-crop identity until deterministic checks pass.
            return [present, framing], faces
        eff_id_min = min(1.0, self._cfg.identity_hard_min + margin)
        identity = identity_check(similarity, eff_id_min, max(self._cfg.identity_good, eff_id_min))
        return [present, framing, identity], None
