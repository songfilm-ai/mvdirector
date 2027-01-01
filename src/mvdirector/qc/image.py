# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Quality gate for stills. Runs before video generation, where failures are cheapest."""

from __future__ import annotations

import logging
import math
import re
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from mvdirector.config import QCConfig, VideoConfig
from mvdirector.models import (
    DEFAULT_OPENING_SECONDS,
    MOUTH_HIDDEN_VIDEO_ROLES,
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
from mvdirector.planning.compiled import CompiledAttempt, compile_shot_for_qc
from mvdirector.planning.prompts import has_stylized_proportions
from mvdirector.qc import lipsync
from mvdirector.qc.borders import edge_border_check
from mvdirector.qc.common import (
    dimensions_check,
    hand_crop_check,
    identity_check,
    vision_checks,
    vision_identity_check,
)
from mvdirector.qc.faces import (
    Face,
    FaceAnalyzer,
    IdentityReference,
    InsightFaceAnalyzer,
    MediaPipeFaceAnalyzer,
    MediaPipeStillFaceLandmarker,
    StillFaceLandmarker,
    load_rgb,
)
from mvdirector.qc.hands import HandDetector, MediaPipeHandDetector
from mvdirector.qc.remote import LocalQCBackends, RemoteImageQCResult, RemoteLocalQCExecutor
from mvdirector.qc.scoring import aggregate, floor_passing_score, linear_score, skipped
from mvdirector.qc.vision import VisionJudge

log = logging.getLogger(__name__)

_SHARPNESS_SIDE = 512
_SHARPNESS_FOCAL_GRID = 4


def _laplacian_map(image: np.ndarray) -> np.ndarray | None:
    """Return the discrete Laplacian of a downscaled grayscale copy, or ``None`` if too small."""
    gray = Image.fromarray(image).convert("L")
    gray.thumbnail((_SHARPNESS_SIDE, _SHARPNESS_SIDE))
    pixels = np.asarray(gray, dtype=np.float64)
    if pixels.shape[0] < 3 or pixels.shape[1] < 3:
        return None
    return (
        -4.0 * pixels[1:-1, 1:-1]
        + pixels[:-2, 1:-1]
        + pixels[2:, 1:-1]
        + pixels[1:-1, :-2]
        + pixels[1:-1, 2:]
    )


def _focal_variance_from_laplacian(
    laplacian: np.ndarray, *, grid: int = _SHARPNESS_FOCAL_GRID, full: float | None = None
) -> float:
    """Top-quartile tile floor of Laplacian variance (at least 25% of frame is this sharp)."""
    if grid <= 1:
        return float(laplacian.var()) if full is None else full
    h, w = laplacian.shape
    tile_h, tile_w = h // grid, w // grid
    if tile_h < 2 or tile_w < 2:
        return float(laplacian.var()) if full is None else full
    tile_vars = sorted(
        (
            float(
                laplacian[
                    row * tile_h : (row + 1) * tile_h,
                    col * tile_w : (col + 1) * tile_w,
                ].var()
            )
            for row in range(grid)
            for col in range(grid)
        ),
        reverse=True,
    )
    quartile_idx = max(1, len(tile_vars) // 4) - 1
    return tile_vars[quartile_idx]


def _sharpness_metrics(image: np.ndarray, *, include_focal: bool) -> tuple[float, float | None]:
    """Compute full-frame (and optionally focal quartile) variance in a single Laplacian pass."""
    laplacian = _laplacian_map(image)
    if laplacian is None:
        return 0.0, (0.0 if include_focal else None)
    full = float(laplacian.var())
    if not include_focal:
        return full, None
    return full, _focal_variance_from_laplacian(laplacian, full=full)


def sharpness(image: np.ndarray) -> float:
    """Variance of the Laplacian of a downscaled grayscale copy; low means blurry."""
    full, _ = _sharpness_metrics(image, include_focal=False)
    return full


def focal_sharpness(image: np.ndarray, *, grid: int = _SHARPNESS_FOCAL_GRID) -> float:
    """Top-quartile spatial tile sharpness floor for shallow depth-of-field compositions.

    Measures the sharpest 25% floor on a ``grid x grid`` partition so crisp macro inserts and
    close-ups over smooth bokeh backgrounds score accurately while remaining resistant to isolated
    corner artifacts and genuinely soft/out-of-focus frames.
    """
    laplacian = _laplacian_map(image)
    if laplacian is None:
        return 0.0
    return _focal_variance_from_laplacian(laplacian, grid=grid)


def _round_metric(value: float) -> float:
    return round(value, 2) if math.isfinite(value) else 0.0


def _allows_shallow_dof_sharpness(compiled: CompiledAttempt) -> bool:
    """True when intentional shallow depth-of-field bokeh is expected around the focal subject."""
    return (
        compiled.is_hands_detail or compiled.is_tight_insert or compiled.framing is Framing.CLOSE_UP
    )


def _expects_visible_face_for_sharpness_hint(
    shot: Shot, compiled: CompiledAttempt, manifest: Manifest | None = None
) -> bool:
    """True when a sharpness failure fix hint may reference focusing on the singer's face."""
    if not shot.type.shows_singer:
        return False
    if (
        compiled.is_hands_detail
        or compiled.is_tight_insert
        or compiled.is_rear
        or compiled.is_silhouette
        or compiled.is_lower_body_detail
    ):
        return False
    return not (
        shot.type is ShotType.PERFORMANCE
        and (
            compiled.is_face_obscured
            or compiled.face_visibility is FaceVisibilityMode.NONE
            or compiled.is_overhead_wide
            or compiled.is_distant
            or (manifest is not None and _has_empty_cast_in_multichar_manifest(manifest, shot))
        )
    )


_BROLL_MIN_FACE_CONFIDENCE = 0.80
_PROMINENT_EXTRA_FACE_MIN_CONFIDENCE = 0.72
_PROMINENT_EXTRA_FACE_MIN_HEIGHT = 0.06
_PROMINENT_EXTRA_FACE_RELATIVE_RATIO = 0.55
# Minimal legacy fallbacks used ONLY when ShotSpec.expected_extra_faces is unset or overridden.
# Scene-level cues apply across shot + set prose; shot-only depicted-face cues apply strictly
# to active_still so background set dressing (paintings, statues, screen doors) never disables
# extra-face enforcement across an entire setting.
_LEGACY_SCENE_EXTRA_FACE_EXEMPT_RE = re.compile(
    r"\b(?:mirrors?|mirrored|reflections?|reflected|crowd|audience|dancers|extras|"
    r"bystanders|pedestrians|spectators|choir|orchestra|bandmates?|ensemble)\b",
    re.IGNORECASE,
)
_LEGACY_SHOT_EXTRA_FACE_EXEMPT_RE = re.compile(
    r"\b(?:split[\s-]?screen|portraits?|paintings?|statues?|mannequins?|"
    r"monitors?|tv\s+screens?|television)\b",
    re.IGNORECASE,
)
_MAX_REF_FACE_CACHE_ENTRIES = 256
# Minimal legacy fallback used ONLY when Character.is_nonhuman_or_stylized is False on legacy
# manifests (new manifests set Character.is_nonhuman_or_stylized=True upstream).
_LEGACY_NONHUMAN_FACE_RE = re.compile(
    r"\b(?:skeleton|skeletal|skull|puppet\w*|muppet\w*|marionette\w*|automaton|"
    r"faceless|mascot|full[- ]face\s+mask|claymation|rag[\s-]?doll)\b",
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
_LEGACY_WIDE_FRAMING_CUE_RE = re.compile(
    r"\b(?:medium[\s-]?wide|two[\s-]?shot|three[\s-]?shot|group\s+shot)\b",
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


def _is_context_relaxed_wide(
    manifest: Manifest,
    shot: Shot,
    effective_framing: Framing,
    *,
    is_distant: bool = False,
) -> bool:
    """True for non-distant WIDE compositions (multi-subject, ensemble, or medium-wide framing)."""
    if effective_framing is not Framing.WIDE or is_distant:
        return False
    if len(manifest.visible_characters(shot)) >= 2:
        return True
    spec = shot.spec
    raw_bypass = bool(shot.raw_override is not None and shot.raw_override.bypass_structured_render)
    still_override = (shot.still.prompt_override or "").strip()
    still_matches_spec = (
        spec is not None
        and not raw_bypass
        and (not still_override or still_override == (spec.still_scene or "").strip())
    )
    if (
        still_matches_spec
        and spec is not None
        and (spec.ensemble_stage is True or spec.expected_extra_faces is True)
    ):
        return True
    raw_prompt = (
        shot.still.prompt_override
        or (spec.still_scene if spec is not None and spec.still_scene else "")
        or shot.still_prompt
        or shot.motion_prompt
        or ""
    )
    angle = shot.camera_angle or ""
    return bool(
        _LEGACY_WIDE_FRAMING_CUE_RE.search(raw_prompt)
        or (angle and _LEGACY_WIDE_FRAMING_CUE_RE.search(angle))
    )


def _has_empty_cast_in_multichar_manifest(manifest: Manifest, shot: Shot) -> bool:
    """True when a multi-character manifest shot explicitly assigns no visible or singing cast."""
    return (
        len(manifest.characters) > 1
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
    entries = (
        manifest.singing_characters(shot) if singing_only else manifest.visible_characters(shot)
    )
    if not entries:
        return False
    if any(char.is_nonhuman_or_stylized for _, char, _ in entries):
        return True
    char_text = " ".join(
        f"{char.name} {char.appearance} {char.pinned()}".strip() for _, char, _ in entries
    ).strip()
    if not char_text:
        return False
    combined = f"{char_text} {manifest.visual_bible.style}"
    return bool(_LEGACY_NONHUMAN_FACE_RE.search(combined))


def _uses_stylized_proportions(manifest: Manifest, shot: Shot) -> bool:
    """True when the project style or visible characters intentionally use stylized proportions."""
    if any(char.is_nonhuman_or_stylized for _, char, _ in manifest.visible_characters(shot)):
        return True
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
        hand_detector: HandDetector | None = None,
        face_landmarker: StillFaceLandmarker | None = None,
    ) -> None:
        self._qc = qc
        self._cfg = qc.image
        self._video = video
        self._faces = face_analyzer
        self._vision = vision
        self._opening_seconds = opening_seconds
        self._remote_local_qc = remote_local_qc
        self._local_fallback = local_fallback
        self._hand_detector = hand_detector
        self._owns_hand_detector = hand_detector is None
        self._hand_detector_lock = threading.Lock()
        self._face_landmarker = face_landmarker
        self._owns_face_landmarker = face_landmarker is None
        self._face_landmarker_lock = threading.Lock()
        self._ref_face_cache: dict[tuple[str, int, int], bool] = {}
        self._ref_face_lock = threading.Lock()

    def close(self) -> None:
        """Release any internally-owned hand detector and face landmarker resources."""
        with self._hand_detector_lock:
            detector = self._hand_detector if self._owns_hand_detector else None
            if self._owns_hand_detector:
                self._hand_detector = None
        closer = getattr(detector, "close", None)
        if callable(closer):
            closer()
        with self._face_landmarker_lock:
            landmarker = self._face_landmarker if self._owns_face_landmarker else None
            if self._owns_face_landmarker:
                self._face_landmarker = None
        lm_closer = getattr(landmarker, "close", None)
        if callable(lm_closer):
            lm_closer()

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
    def _effective_framing_for(shot: Shot, *, compiled: CompiledAttempt | None = None) -> Framing:
        """Return compiled framing when available, else typed spec framing or shot.framing."""
        if compiled is not None:
            return compiled.framing
        if shot.spec is not None and shot.spec.framing is not None:
            return shot.spec.framing
        return shot.framing

    def _effective_wide_max(
        self,
        manifest: Manifest,
        shot: Shot,
        effective_framing: Framing,
        base_maximum: float,
        *,
        is_distant: bool = False,
    ) -> float:
        if _is_context_relaxed_wide(manifest, shot, effective_framing, is_distant=is_distant):
            return min(1.0, base_maximum * _WIDE_CONTEXT_MULTIPLIER)
        return base_maximum

    def _is_softenable_oversize_framing(
        self,
        check: CheckResult,
        shot: Shot,
        manifest: Manifest | None = None,
        *,
        compiled: CompiledAttempt | None = None,
    ) -> bool:
        """True for borderline oversize ``face_framing`` on WIDE/MEDIUM/MEDIUM_CLOSE shots."""
        if not shot.type.shows_singer:
            return False
        effective_framing = self._effective_framing_for(shot, compiled=compiled)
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
            hi = self._effective_wide_max(
                manifest,
                shot,
                effective_framing,
                hi,
                is_distant=(compiled.is_distant if compiled is not None else False),
            )
        hard_cap = hi * multiplier
        frac = check.metrics.get("face_height_fraction")
        return frac is not None and lo <= frac <= hard_cap

    def _is_softenable_undersize_framing(
        self,
        check: CheckResult,
        shot: Shot,
        *,
        compiled: CompiledAttempt | None = None,
    ) -> bool:
        """True for narrow near-miss undersize ``face_framing`` just below ``min_face_fraction``."""
        if not shot.type.shows_singer:
            return False
        if check.name != "face_framing" or check.status is not CheckStatus.FAILED or not check.hard:
            return False
        if "second_face_height_fraction" in check.metrics:
            return False
        effective_framing = self._effective_framing_for(shot, compiled=compiled)
        lo = self._cfg.min_face_fraction.get(effective_framing, 0.0)
        if lo <= 0.0:
            return False
        has_props = (
            bool(compiled.bound_prop_ids) or (bool(shot.props) and not bool(compiled.unbind_props))
            if compiled is not None
            else bool(shot.props)
        )
        if effective_framing is Framing.MEDIUM_CLOSE and has_props:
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
        self,
        check: CheckResult,
        shot: Shot,
        manifest: Manifest | None = None,
        *,
        compiled: CompiledAttempt | None = None,
    ) -> bool:
        return self._is_softenable_oversize_framing(
            check, shot, manifest=manifest, compiled=compiled
        ) or self._is_softenable_undersize_framing(check, shot, compiled=compiled)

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
        compiled: CompiledAttempt | None = None,
        pre_onset_silence: bool | None = None,
        audio_slice: Path | None = None,
    ) -> RemoteImageQCResult:
        """Run deterministic (non-vision) image QC checks locally."""
        eff_compiled = compiled or compile_shot_for_qc(manifest, shot, kind=AssetKind.STILL)
        rgb = load_rgb(path) if image is None else image
        height, width = rgb.shape[:2]
        target_w, target_h = expected_size or (self._video.width, self._video.height)
        eff_margin = self._opening_margin(shot) if margin is None else margin
        effective_pass = min(1.0, self._qc.pass_score + eff_margin)
        checks: list[CheckResult] = [
            dimensions_check(
                width,
                height,
                target_w,
                target_h,
                self._cfg.aspect_tolerance,
                self._cfg.min_resolution_scale,
            ),
            self._sharpness_check(
                rgb,
                pass_score=effective_pass,
                allow_shallow_dof=_allows_shallow_dof_sharpness(eff_compiled),
                expect_face=_expects_visible_face_for_sharpness_hint(shot, eff_compiled, manifest),
            ),
        ]
        if self._cfg.edge_border_check:
            checks.append(
                edge_border_check(
                    rgb,
                    hard=self._cfg.edge_border_hard,
                    letterbox_aspect=self._video.letterbox_aspect,
                    framing_device=bool(
                        eff_compiled.framing_device
                        or (shot.spec is not None and shot.spec.framing_device)
                    ),
                )
            )
        deferred_faces: list[Face] | None = None
        if shot.type.shows_singer:
            face_checks, deferred_faces = self._deterministic_face_checks(
                rgb,
                shot,
                manifest,
                reference,
                reference_image=reference_image,
                margin=eff_margin,
                compiled=eff_compiled,
            )
            checks += face_checks
            if shot.type is ShotType.LIPSYNC and not any(
                c.name == "face_present" and c.status is CheckStatus.FAILED for c in face_checks
            ):
                readiness = self._lipsync_still_readiness_check(
                    rgb,
                    shot,
                    manifest,
                    compiled=eff_compiled,
                    pre_onset_silence=pre_onset_silence,
                    audio_slice=audio_slice,
                )
                if readiness is not None:
                    checks.append(readiness)
        elif not eff_compiled.inhabited_background:
            checks += self._broll_face_checks(rgb)
        return RemoteImageQCResult(checks=checks, deferred_faces=deferred_faces)

    def _ensure_local_backends(
        self, reference: IdentityReference | None
    ) -> IdentityReference | None:
        """Load in-process backends when a remote executor declined, so no check is skipped."""
        if self._local_fallback is None:
            return reference
        if self._faces is None:
            backends = self._local_fallback()
            self._faces = backends.faces
            if self._face_landmarker is None and callable(
                getattr(backends.mouth, "analyze_still", None)
            ):
                with self._face_landmarker_lock:
                    if self._face_landmarker is None:
                        self._face_landmarker = backends.mouth  # type: ignore[assignment]
                        self._owns_face_landmarker = False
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
        compiled: CompiledAttempt | None = None,
        pre_onset_silence: bool | None = None,
        audio_slice: Path | None = None,
    ) -> QCReport:
        eff_compiled = compiled or compile_shot_for_qc(manifest, shot, kind=AssetKind.STILL)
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
                compiled=eff_compiled,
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
                compiled=eff_compiled,
                pre_onset_silence=pre_onset_silence,
                audio_slice=audio_slice,
            )
        checks = list(local_result.checks)
        deferred_faces = local_result.deferred_faces

        non_softenable_hard = [
            c.name
            for c in checks
            if c.status is CheckStatus.FAILED
            and c.hard
            and not self._is_softenable_framing(c, shot, manifest=manifest, compiled=eff_compiled)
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
                and not self._is_softenable_framing(
                    c, shot, manifest=manifest, compiled=eff_compiled
                )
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
            compiled=eff_compiled,
            transient_retries=self._qc.vision_transient_retries,
            prop_drift_hard=self._qc.prop_drift_hard,
            mirror_hard=self._qc.mirror_qc_hard,
            trademark_hard=self._qc.trademark_bleed_hard,
        )
        if (
            self._cfg.hand_crop_check
            and (shot.type.shows_singer or eff_compiled.is_hands_detail)
            and (not eff_compiled.is_silhouette or eff_compiled.is_hands_detail)
        ):
            vision_already_failed = self._qc.skip_vision_on_hard_fail and any(
                c.status is CheckStatus.FAILED
                and c.hard
                and not self._is_softenable_framing(
                    c, shot, manifest=manifest, compiled=eff_compiled
                )
                for c in checks
            )
            if self._vision is None:
                checks.append(skipped("hand_anatomy_crop", "no vision judge configured"))
            elif self._vision.disabled_reason:
                checks.append(
                    skipped(
                        "hand_anatomy_crop",
                        f"vision judge disabled: {self._vision.disabled_reason}",
                    )
                )
            elif vision_already_failed:
                checks.append(
                    skipped(
                        "hand_anatomy_crop",
                        "skipped hand-crop trace after full-frame hard failure",
                    )
                )
            else:
                if image is None:
                    image = load_rgb(path)
                with self._hand_detector_lock:
                    if self._hand_detector is None:
                        self._hand_detector = MediaPipeHandDetector(
                            max_hands=min(8, max(4, self._cfg.hand_crop_max_crops))
                        )
                        self._owns_hand_detector = True
                    detector = self._hand_detector
                hand_boxes = detector.detect(image)
                stylized_hands = (
                    _uses_stylized_proportions(manifest, shot)
                    or manifest.visual_bible.is_realistic_style is False
                    or _has_nonhuman_face(manifest, shot)
                )
                checks.append(
                    hand_crop_check(
                        self._vision,
                        image,
                        hand_boxes,
                        stylized=stylized_hands,
                        hard=self._cfg.hand_crop_hard,
                        hard_min=min(1.0, self._cfg.hand_crop_hard_min + margin),
                        min_box_px=self._cfg.hand_crop_min_box_px,
                        max_crops=self._cfg.hand_crop_max_crops,
                        transient_retries=self._qc.vision_transient_retries,
                        fallback_full_frame=eff_compiled.is_hands_detail,
                        unavailable_reason=getattr(detector, "unavailable_reason", None),
                    )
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
                            and self._is_softenable_oversize_framing(
                                c, shot, manifest=manifest, compiled=eff_compiled
                            )
                        )
                        or (
                            undersize_vision_high
                            and self._is_softenable_undersize_framing(
                                c, shot, compiled=eff_compiled
                            )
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

    def _sharpness_check(
        self,
        image: np.ndarray,
        *,
        pass_score: float | None = None,
        allow_shallow_dof: bool = False,
        expect_face: bool = True,
    ) -> CheckResult:
        full_value, focal_value = _sharpness_metrics(image, include_focal=allow_shallow_dof)
        effective_value = (
            max(full_value, focal_value)
            if (allow_shallow_dof and focal_value is not None)
            else full_value
        )
        failed = not math.isfinite(effective_value) or effective_value < self._cfg.sharpness_bad
        eff_pass = (
            self._qc.pass_score
            if (pass_score is None or not math.isfinite(pass_score))
            else pass_score
        )
        score = (
            0.0
            if failed
            else floor_passing_score(
                effective_value,
                self._cfg.sharpness_bad,
                self._cfg.sharpness_good,
                eff_pass,
            )
        )
        metrics: dict[str, float] = {"laplacian_variance": _round_metric(effective_value)}
        if allow_shallow_dof and focal_value is not None:
            metrics["full_frame_laplacian_variance"] = _round_metric(full_value)
            metrics["focal_laplacian_variance"] = _round_metric(focal_value)
        fix_hint = (
            (
                "Ask for sharp focus on the singer's face."
                if expect_face
                else "Ask for crisp, sharp focus on the primary subject and focal details."
            )
            if failed
            else None
        )
        return CheckResult(
            name="sharpness",
            status=CheckStatus.FAILED if failed else CheckStatus.PASSED,
            score=score,
            detail="image is blurry" if failed else "",
            fix_hint=fix_hint,
            metrics=metrics,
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
        compiled: CompiledAttempt | None = None,
    ) -> list[CheckResult]:
        checks, deferred_faces = self._deterministic_face_checks(
            image,
            shot,
            manifest,
            reference,
            reference_image=reference_image,
            margin=margin,
            compiled=compiled,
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
        compiled: CompiledAttempt | None = None,
    ) -> tuple[list[CheckResult], list[Face] | None]:
        if self._faces is None:
            return [
                skipped(name, "face analysis unavailable")
                for name in ("face_present", "face_framing", "identity")
            ], None
        eff_compiled = compiled or compile_shot_for_qc(manifest, shot, kind=AssetKind.STILL)
        effective_framing = eff_compiled.framing
        is_non_lipsync = shot.type is ShotType.PERFORMANCE
        if is_non_lipsync and _has_empty_cast_in_multichar_manifest(manifest, shot):
            return [
                skipped(name, "non-lip-sync shot with empty cast; face check deferred to vision QC")
                for name in ("face_present", "face_framing", "identity")
            ], None
        if is_non_lipsync and eff_compiled.is_rear:
            return [
                skipped(name, "rear-view shot; face not expected to face camera")
                for name in ("face_present", "face_framing", "identity")
            ], None
        if is_non_lipsync and eff_compiled.is_silhouette:
            return [
                skipped(name, "silhouette shot; facial features intentionally obscured")
                for name in ("face_present", "face_framing", "identity")
            ], None
        if (
            is_non_lipsync
            and effective_framing is Framing.CLOSE_UP
            and (eff_compiled.is_hands_detail or eff_compiled.is_tight_insert)
        ):
            return [
                skipped(name, "non-face insert/detail shot; face intentionally out of frame")
                for name in ("face_present", "face_framing", "identity")
            ], None
        if (
            is_non_lipsync
            and effective_framing in (Framing.CLOSE_UP, Framing.MEDIUM)
            and eff_compiled.is_lower_body_detail
        ):
            return [
                skipped(name, "lower-body detail shot; face intentionally out of frame")
                for name in ("face_present", "face_framing", "identity")
            ], None
        if is_non_lipsync and effective_framing is Framing.WIDE and eff_compiled.is_overhead_wide:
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
            if is_non_lipsync and eff_compiled.is_distant:
                return [
                    skipped(
                        name,
                        "distant wide performance shot; frontal face detector deferred to "
                        "vision QC",
                    )
                    for name in ("face_present", "face_framing", "identity")
                ], None
            if is_non_lipsync and eff_compiled.is_face_obscured:
                return [
                    skipped(
                        name,
                        "face intentionally obscured or head-down in performance shot; deferred "
                        "to vision QC",
                    )
                    for name in ("face_present", "face_framing", "identity")
                ], None
            if is_non_lipsync and eff_compiled.is_profile:
                return [
                    skipped(
                        name,
                        "strict profile performance shot; frontal face detector deferred to "
                        "vision QC",
                    )
                    for name in ("face_present", "face_framing", "identity")
                ], None
            if is_non_lipsync and eff_compiled.is_overhead_wide:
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
        if singing_count >= 2 and len(faces) < singing_count:
            if _has_nonhuman_face(manifest, shot, singing_only=True):
                return [
                    skipped(
                        name,
                        "non-human/masked/stylized co-singer; multi-face detector count deferred "
                        "to vision QC",
                    )
                    for name in ("face_present", "face_framing", "identity")
                ], None
            face_noun = "face" if len(faces) == 1 else "faces"
            group_label = (
                "both singers" if singing_count == 2 else f"all {singing_count} singing performers"
            )
            shot_label = "two-shot" if singing_count == 2 else f"{singing_count}-person group shot"
            return [
                CheckResult(
                    name="face_present",
                    status=CheckStatus.FAILED,
                    hard=True,
                    detail=(
                        f"only {len(faces)} {face_noun} detected; "
                        f"shot requires {group_label} visible"
                    ),
                    fix_hint=(
                        f"Show {group_label} clearly in a medium close-up {shot_label} with "
                        "every face and mouth unobstructed."
                    ),
                    metrics={
                        "detected_faces": float(len(faces)),
                        "expected_singing_faces": float(singing_count),
                    },
                )
            ], None
        # Non-biometric head-count upper bound for multi-character casts on non-crowd shots:
        # catches duplicated leads or unrequested foreground extras even when biometric identity
        # QC is disabled. Background posters/tiny distant faces are filtered out by prominence.
        if (
            len(manifest.characters) >= 2
            and not shot.allow_cuts
            and not _has_nonhuman_face(manifest, shot)
            and not _uses_stylized_proportions(manifest, shot)
        ):
            # Union visible_characters and singing_characters so expected_cast >= singing_count.
            expected_entries = []
            seen_cast_ids: set[str | None] = set()
            for entry in (*manifest.visible_characters(shot), *manifest.singing_characters(shot)):
                if entry[0] not in seen_cast_ids:
                    seen_cast_ids.add(entry[0])
                    expected_entries.append(entry)
            expected_cast = len(expected_entries)
            if expected_cast >= 1 and len(faces) > expected_cast:
                spec = shot.spec
                raw_bypass = bool(
                    shot.raw_override is not None and shot.raw_override.bypass_structured_render
                )
                still_override = (shot.still.prompt_override or "").strip()
                spec_still = (spec.still_scene or "").strip() if spec is not None else ""
                still_matches_spec = (
                    spec is not None
                    and not raw_bypass
                    and not eff_compiled.user_owned
                    and eff_compiled.still_matches_spec
                    and (not still_override or still_override == spec_still)
                )
                extra_faces_exempt: bool | None = None
                if still_matches_spec and spec is not None:
                    active_mirror = bool(
                        spec.mirror_staging and shot.composited_surface != "mirror"
                    )
                    if active_mirror:
                        extra_faces_exempt = True
                    elif spec.expected_extra_faces is not None:
                        extra_faces_exempt = spec.expected_extra_faces
                    elif (
                        spec.ensemble_stage is True
                        or spec.background_crowd_receding
                        or eff_compiled.inhabited_background
                    ):
                        extra_faces_exempt = True
                if extra_faces_exempt is None:
                    from mvdirector.planning.renderer import _BACKGROUND_CROWD_RE

                    active_still = (
                        eff_compiled.still_scene or still_override or shot.still_prompt or ""
                    )
                    scene = manifest.visual_bible.find_set(shot.setting)
                    scene_text = (
                        f"{scene.description} {' '.join(scene.set_dressing)}"
                        if scene is not None
                        else ""
                    )
                    combined_text = f"{active_still} {scene_text}"
                    extra_faces_exempt = bool(
                        _BACKGROUND_CROWD_RE.search(combined_text)
                        or _LEGACY_SCENE_EXTRA_FACE_EXEMPT_RE.search(combined_text)
                        or _LEGACY_SHOT_EXTRA_FACE_EXEMPT_RE.search(active_still)
                    )
                if not extra_faces_exempt:
                    largest_h = max(f.height_fraction for f in faces)
                    prominent_floor = max(
                        _PROMINENT_EXTRA_FACE_MIN_HEIGHT,
                        largest_h * _PROMINENT_EXTRA_FACE_RELATIVE_RATIO,
                    )
                    prominent_faces = [
                        f
                        for f in faces
                        if f.height_fraction >= prominent_floor
                        and (
                            f.confidence is None
                            or f.confidence >= _PROMINENT_EXTRA_FACE_MIN_CONFIDENCE
                        )
                    ]
                    if len(prominent_faces) > expected_cast:
                        cast_noun = "performer" if expected_cast == 1 else "performers"
                        cast_names = ", ".join(
                            (c.name or cid or "performer") for cid, c, _ in expected_entries
                        )
                        return [
                            CheckResult(
                                name="face_present",
                                status=CheckStatus.FAILED,
                                hard=True,
                                detail=(
                                    f"{len(prominent_faces)} prominent faces detected; "
                                    f"shot specifies exactly {expected_cast} visible {cast_noun}"
                                ),
                                fix_hint=(
                                    f"Show exactly {expected_cast} {cast_noun} in frame "
                                    f"({cast_names}) with no duplicated characters or extra people."
                                ),
                                metrics={
                                    "detected_faces": float(len(faces)),
                                    "detected_prominent_faces": float(len(prominent_faces)),
                                    "expected_visible_faces": float(expected_cast),
                                },
                            )
                        ], None
        scored_faces = (
            [(f, s) for f in faces if (s := reference.similarity(f)) is not None]
            if reference is not None
            else []
        )
        faces_by_size = sorted(faces, key=lambda f: f.height_fraction, reverse=True)
        singer, similarity = (
            max(scored_faces, key=lambda pair: pair[1])
            if scored_faces
            else (faces_by_size[0], None)
        )
        stylized_proportions = _uses_stylized_proportions(manifest, shot)
        minimum = self._cfg.min_face_fraction.get(effective_framing, 0.0)
        base_maximum = self._effective_wide_max(
            manifest,
            shot,
            effective_framing,
            self._cfg.max_face_fraction.get(effective_framing, 1.0),
            is_distant=eff_compiled.is_distant,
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
            max(singer.height_fraction, faces_by_size[0].height_fraction)
            if singing_count >= 2
            else singer.height_fraction
        )
        co_singer_minimum = minimum * 0.75
        effective_co_min = max(0.0, co_singer_minimum - pixel_slack)
        # Check the top ``singing_count`` detected faces so 2-singer AND 3+-singer shots require
        # every singing performer's mouth to be large enough for clean lip-sync.
        top_singing_faces = faces_by_size[: max(2, singing_count)]
        smallest_singing_fraction = (
            min(singer.height_fraction, *(f.height_fraction for f in top_singing_faces))
            if singing_count >= 2 and len(top_singing_faces) >= singing_count
            else singer.height_fraction
        )
        co_singer_small = singing_count >= 2 and smallest_singing_fraction < effective_co_min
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
            smaller = smallest_singing_fraction
            group_noun = "two-shot" if singing_count == 2 else f"{singing_count}-singer shot"
            stage_group = "both singers" if singing_count == 2 else f"all {singing_count} singers"
            framing = CheckResult(
                name="face_framing",
                status=CheckStatus.FAILED,
                hard=True,
                score=linear_score(smaller, co_singer_minimum * 0.5, co_singer_minimum),
                detail=(
                    f"co-singer face is {smaller:.0%} of frame height; "
                    f"{effective_framing.value} {group_noun} needs at least {co_singer_minimum:.0%}"
                ),
                fix_hint=(
                    f"Stage {stage_group} side by side at similar distance in a medium close-up "
                    f"{group_noun} so every mouth is large enough to lip-sync."
                ),
                metrics={
                    "face_height_fraction": round(singer.height_fraction, 4),
                    "second_face_height_fraction": round(top_singing_faces[1].height_fraction, 4),
                    "smallest_singing_face_height_fraction": round(smaller, 4),
                },
            )
        elif (
            too_small
            and is_non_lipsync
            and (
                eff_compiled.is_distant or eff_compiled.is_face_obscured or eff_compiled.is_profile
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

    @staticmethod
    def _finite_nonneg(value: object) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        val = float(value)
        return val if (math.isfinite(val) and val >= 0.0) else None

    def _resolve_face_landmarker(self) -> StillFaceLandmarker | None:
        with self._face_landmarker_lock:
            if self._face_landmarker is None and isinstance(
                self._faces, (MediaPipeFaceAnalyzer, InsightFaceAnalyzer)
            ):
                self._face_landmarker = MediaPipeStillFaceLandmarker(require_available=False)
                self._owns_face_landmarker = True
            return self._face_landmarker

    def _resolve_pre_onset_silence(
        self,
        shot: Shot,
        compiled: CompiledAttempt,
        pre_onset_silence: bool | None,
        audio_slice: Path | None,
    ) -> tuple[bool, float | None]:
        """Resolve whether Frame 1 sits in leading pre-vocal silence (>= configured floor)."""
        min_silence = self._cfg.lipsync_still_pre_onset_silence_min_seconds
        known_sec = self._finite_nonneg(compiled.pre_onset_silence_seconds)
        if known_sec is None and shot.vocal_dynamics is not None:
            known_sec = self._finite_nonneg(shot.vocal_dynamics.pre_onset_silence_seconds)
        if pre_onset_silence is not None:
            return bool(pre_onset_silence), known_sec
        if known_sec is not None:
            return known_sec >= min_silence, known_sec
        if audio_slice is not None:
            sec = self._finite_nonneg(lipsync.leading_silence_seconds(audio_slice))
            if sec is not None:
                return sec >= min_silence, sec
        return (True, None) if shot.lock_mouth else (False, None)

    def _lipsync_still_readiness_check(
        self,
        image: np.ndarray,
        shot: Shot,
        manifest: Manifest,
        *,
        compiled: CompiledAttempt,
        pre_onset_silence: bool | None = None,
        audio_slice: Path | None = None,
    ) -> CheckResult | None:
        """Deterministic Frame-1 readiness check (pre-onset mouth closure + frontal head yaw)."""
        if shot.type is not ShotType.LIPSYNC:
            return None
        if shot.video_role in MOUTH_HIDDEN_VIDEO_ROLES or compiled.mouth_hidden:
            return skipped("lipsync_still_readiness", "mouth hidden or non-vocal video role")
        if compiled.framing not in self._qc.video.lipsync_framings:
            return skipped(
                "lipsync_still_readiness",
                f"mouth too small to measure in a {compiled.framing.value} shot",
            )
        if _has_nonhuman_face(manifest, shot, singing_only=True):
            return skipped(
                "lipsync_still_readiness",
                "non-human/masked/stylized character; human face landmarker skipped",
            )
        landmarker = self._resolve_face_landmarker()
        if landmarker is None:
            return skipped("lipsync_still_readiness", "face landmarker unavailable")
        if unavail := getattr(landmarker, "unavailable_reason", None):
            return skipped("lipsync_still_readiness", f"face landmarker unavailable: {unavail}")
        needed_singers = max(1, min(4, len(manifest.singing_characters(shot)) or 1))
        try:
            measurements = landmarker.analyze_still(image, max_faces=needed_singers)
        except (RuntimeError, ValueError, OSError) as exc:
            log.warning("Face landmarker readiness check failed on %s: %s", shot.id, exc)
            return skipped("lipsync_still_readiness", f"face landmarker error: {exc}")
        if not measurements:
            return skipped("lipsync_still_readiness", "no face landmarks detected on still")

        active_faces = measurements[:needed_singers]
        mouth_values = [
            v for m in active_faces if (v := self._finite_nonneg(m.mouth_openness)) is not None
        ]
        yaw_values = [
            abs(float(m.yaw_deg))
            for m in active_faces
            if m.yaw_deg is not None
            and not isinstance(m.yaw_deg, bool)
            and math.isfinite(m.yaw_deg)
        ]
        if not mouth_values and not yaw_values:
            return skipped("lipsync_still_readiness", "no finite landmark measurements on still")

        pre_onset_active, silence_sec = self._resolve_pre_onset_silence(
            shot, compiled, pre_onset_silence, audio_slice
        )
        metrics: dict[str, float] = {
            "faces_inspected": float(len(active_faces)),
            "pre_onset_silence": 1.0 if pre_onset_active else 0.0,
        }
        if silence_sec is not None:
            metrics["pre_onset_silence_seconds"] = round(silence_sec, 3)

        issues: list[str] = []
        hints: list[str] = []
        sub_scores: list[float] = []
        mouth_failed = yaw_failed = False

        if mouth_values:
            max_mouth_open = max(mouth_values)
            mouth_cap = self._cfg.lipsync_still_pre_onset_max_mouth_open
            metrics["mouth_openness"] = round(max_mouth_open, 4)
            if pre_onset_active:
                metrics["mouth_openness_cap"] = round(mouth_cap, 4)
                mouth_failed = max_mouth_open > mouth_cap
                metrics["mouth_open_failed"] = 1.0 if mouth_failed else 0.0
                sub_scores.append(linear_score(max_mouth_open, mouth_cap * 2.0, mouth_cap))
                if mouth_failed:
                    issues.append(
                        f"mouth open on pre-onset Frame 1 "
                        f"(lip_gap/face_height={max_mouth_open:.3f} > {mouth_cap:.3f})"
                    )
                    hints.append(
                        "Show the performer with lips gently closed in a relaxed resting "
                        "expression."
                    )

        if yaw_values:
            max_abs_yaw = max(yaw_values)
            base_yaw_cap = self._cfg.lipsync_still_max_yaw_deg
            effective_yaw_cap = (
                max(base_yaw_cap, min(45.0, round(base_yaw_cap * 1.35, 1)))
                if compiled.is_three_quarter
                else base_yaw_cap
            )
            metrics["head_yaw_deg"] = round(max_abs_yaw, 2)
            metrics["head_yaw_cap_deg"] = round(effective_yaw_cap, 2)
            yaw_failed = max_abs_yaw > effective_yaw_cap
            metrics["head_yaw_failed"] = 1.0 if yaw_failed else 0.0
            sub_scores.append(linear_score(max_abs_yaw, effective_yaw_cap * 2.0, effective_yaw_cap))
            if yaw_failed:
                issues.append(
                    f"head turned {max_abs_yaw:.1f} deg from camera "
                    f"(cap {effective_yaw_cap:.1f} deg)"
                )
                hints.append(
                    "Turn the performer's face squarely toward the camera at a near-frontal angle."
                )

        if not sub_scores:
            return CheckResult(
                name="lipsync_still_readiness",
                status=CheckStatus.SKIPPED,
                detail="no head-yaw measurement available on mid-phrase still",
                metrics=metrics,
            )

        return CheckResult(
            name="lipsync_still_readiness",
            status=CheckStatus.FAILED if (mouth_failed or yaw_failed) else CheckStatus.PASSED,
            hard=self._cfg.lipsync_still_readiness_hard,
            weight=0.0,
            score=round(min(sub_scores), 4),
            detail="; ".join(issues),
            fix_hint=" ".join(hints) if hints else None,
            metrics=metrics,
        )


def _to_uint8_rgb_array(img: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(img)
    arr = arr[:, :, 0] if arr.ndim == 3 and arr.shape[2] == 1 else arr
    bad_ch = arr.ndim == 3 and arr.shape[2] not in (3, 4)
    if arr.ndim not in (2, 3) or min(arr.shape[:2]) < 8 or bad_ch or not np.all(np.isfinite(arr)):
        return None
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.rint(arr * 255.0 if arr.size and arr.min() >= 0.0 and arr.max() <= 1.0 else arr)
    return np.asarray(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGB"))


def check_end_frame_framing_parity(
    start_image: np.ndarray, end_image: np.ndarray, *, locomotion: bool = False,
    face_analyzer: FaceAnalyzer | None = None, aspect_tolerance: float = 0.05,
    max_scale_ratio: float = 1.65, locomotion_max_scale_ratio: float = 2.60, hard: bool = True,
) -> CheckResult:  # fmt: skip
    """Deterministic framing, layout, palette, and scale-parity guard for FLF2V end-frames."""

    def _mk(st: CheckStatus, sc: float, msg: str, m: dict[str, float] | None = None) -> CheckResult:
        return CheckResult(
            name="end_frame_framing_parity", status=st, hard=hard, score=sc, detail=msg,
            fix_hint="Keep Frame 1 camera distance, framing, and set layout." if msg else None,
            metrics=m or {},
        )  # fmt: skip

    s_rgb, e_rgb = _to_uint8_rgb_array(start_image), _to_uint8_rgb_array(end_image)
    if s_rgb is None or e_rgb is None:
        return _mk(CheckStatus.FAILED, 0.0, "start or synthesized end-frame image is degenerate")
    s_ar, e_ar = s_rgb.shape[1] / max(s_rgb.shape[0], 1), e_rgb.shape[1] / max(e_rgb.shape[0], 1)
    ar_diff = abs(e_ar - s_ar) / max(s_ar, 1e-6)
    a, b = (np.asarray(Image.fromarray(im).resize((128, 72)), np.float32) for im in (s_rgb, e_rgb))
    pal_sim = 0.0
    for c in range(3):
        x, y = (np.histogram(im[..., c], 16, (0.0, 256.0))[0].astype(np.float64) for im in (a, b))
        pal_sim += float(np.minimum(x / max(x.sum(), 1.0), y / max(y.sum(), 1.0)).sum()) / 3.0
    diff_tiles = np.abs(a - b).reshape(6, 12, 8, 16, 3).mean(axis=(1, 3, 4))
    bg_sim = float(np.percentile(1.0 - diff_tiles / 255.0, 65.0 if locomotion else 50.0))
    bmask = np.zeros((72, 128), dtype=bool)
    bmask[:13, :] = bmask[-13:, :] = bmask[:, :23] = bmask[:, -23:] = True
    a_b, b_b = a[bmask], b[bmask]
    border_sim = 1.0 - float(np.mean(np.abs(a_b - b_b))) / 255.0
    a_std, b_std = float(np.std(a_b)), float(np.std(b_b))
    border_corr: float | None = None
    if a_std >= 15.0 and b_std >= 15.0:
        af, bf = a_b.ravel() - float(np.mean(a_b)), b_b.ravel() - float(np.mean(b_b))
        denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
        border_corr = float(np.dot(af, bf) / denom) if denom > 1e-6 else None
    scale_ratio: float | None = None
    scale_src = "none"
    if face_analyzer is not None:
        try:
            sh = max((f.height_fraction for f in face_analyzer.faces(s_rgb)), default=0.0)
            eh = max((f.height_fraction for f in face_analyzer.faces(e_rgb)), default=0.0)
            if sh > 0.0 and eh > 0.0:
                scale_ratio, scale_src = max(sh, eh) / min(sh, eh), "face"
        except Exception:  # noqa: BLE001
            pass
    if scale_ratio is None and a_std < 35.0 and b_std < 35.0:
        fgs: list[float] = []
        for arr, bpx in ((a, a_b), (b, b_b)):
            fg = np.mean(np.abs(arr - np.median(bpx, axis=0)), axis=-1) > 28.0
            rows = np.where(np.any(fg, axis=1))[0]
            if 0.005 <= float(np.mean(fg)) <= 0.85 and rows.size:
                fgs.append(float(rows[-1] - rows[0] + 1) / float(arr.shape[0]))
        if len(fgs) == 2 and min(fgs) > 0.0:
            scale_ratio, scale_src = max(fgs) / min(fgs), "foreground_bbox"
    eff_s = locomotion_max_scale_ratio if locomotion else max_scale_ratio
    eff_bg, eff_c, eff_p = (0.65, 0.35, 0.50) if locomotion else (0.72, 0.45, 0.55)
    fails = [
        m for ok, m in (
            (ar_diff > aspect_tolerance, f"aspect ratio mismatch ({s_ar:.3f} vs {e_ar:.3f})"),
            (scale_ratio is not None and scale_ratio > eff_s,
             f"{scale_src} scale {scale_ratio or 0:.2f}x > {eff_s:.2f}x"),
            (pal_sim < eff_p, f"palette similarity {pal_sim:.2f} below {eff_p:.2f}"),
            (bg_sim < eff_bg, f"background layout {bg_sim:.2f} below {eff_bg:.2f}"),
            (border_corr is not None and border_corr < eff_c and border_sim < 0.90,
             f"border framing correlation {border_corr or 0:.2f} below {eff_c:.2f}"),
        ) if ok
    ]  # fmt: skip
    metrics: dict[str, float] = {
        "aspect_diff": round(ar_diff, 4), "palette_similarity": round(pal_sim, 4),
        "bg_tile_similarity": round(bg_sim, 4), "border_similarity": round(border_sim, 4),
        "locomotion": float(locomotion),
    }  # fmt: skip
    terms = [pal_sim, bg_sim, border_sim]
    if border_corr is not None:
        metrics["border_correlation"] = round(border_corr, 4)
        terms.append(max(0.0, min(1.0, (border_corr + 1.0) / 2.0)))
    if scale_ratio is not None:
        metrics["subject_scale_ratio"] = round(scale_ratio, 4)
        terms.append(max(0.0, min(1.0, 1.0 / max(1.0, scale_ratio))))
    overall = round(float(np.mean(terms)), 4)
    st, sc = (CheckStatus.FAILED, min(overall, 0.45)) if fails else (CheckStatus.PASSED, overall)
    return _mk(st, sc, "; ".join(fails), metrics)
