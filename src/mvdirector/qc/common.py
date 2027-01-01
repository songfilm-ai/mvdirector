# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Checks shared by the image and video quality gates."""

from __future__ import annotations

import logging
import math
import os
import random
import re
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
from PIL import Image, UnidentifiedImageError

from mvdirector.errors import (
    DependencyMissing,
    ImagesNotSupportedError,
    LLMError,
    LLMQuotaError,
    LLMUnavailableError,
)
from mvdirector.models import (
    CONDITIONING_DEFECT_TAGS,
    STRUCTURAL_DEFECT_TAGS,
    AssetKind,
    CheckResult,
    CheckStatus,
    ContinuityMode,
    DefectTag,
    Manifest,
    MirrorDefect,
    RepairScope,
    Shot,
)
from mvdirector.qc.scoring import floor_passing_score, linear_score, skipped
from mvdirector.qc.vision import VisionJudge, evaluate_direction_beats, requested_marks

if TYPE_CHECKING:  # faces.py imports this module, so only import its types for checking
    from mvdirector.planning.compiled import CompiledAttempt
    from mvdirector.qc.faces import Face, IdentityReference
    from mvdirector.qc.hands import HandBox

log = logging.getLogger(__name__)

_MAX_MODEL_DOWNLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety cap on model downloads
_VISION_TRANSIENT_RETRY_DELAYS: tuple[float, ...] = (2.0, 5.0)
_TRANSIENT_VISION_ERROR_RE = re.compile(
    r"(?:"
    r"(?:HTTP(?:/\d+(?:\.\d+)?)?(?:\s+error)?|status(?:\s+code)?|returned)(?:\s*[:=]\s*|\s+)"
    r"(?:429|502|503|504)\b"
    r"|\b(?:429|502|503|504)(?:\s*[:,-]\s*|\s+)"
    r"(?:too\s+many\s+requests|bad\s+gateway|service\s+unavailable|gateway[\s_-]+time[\s_-]*out)\b"
    r"|\b(?:rate[\s-]+limit(?:ing|ed)?|too\s+many\s+requests|high\s+demand|overloaded"
    r"|service\s+unavailable|temporarily\s+unavailable|bad\s+gateway|gateway[\s_-]+time[\s_-]*out"
    r"|timed?\s*out|try\s+again\s+shortly)\b"
    r")",
    re.IGNORECASE,
)


_PERMANENT_VISION_ERROR_RE = re.compile(
    r"\b(?:rejected\s+the\s+credentials|could\s+not\s+find\s+the\s+model|"
    r"connection\s+refused|invalid\s+api[\s_-]?key|unauthorized|forbidden)\b",
    re.IGNORECASE,
)


def is_transient_vision_error(exc: LLMError) -> bool:
    """True for temporary overload, rate-limit, gateway, or timeout errors.

    Quota/billing exhaustion, bad credentials, missing models, and connection refusals are
    never transient and should still trip the permanent unavailability circuit breaker.
    """
    if isinstance(exc, LLMQuotaError):
        return False
    msg = str(exc)
    if _PERMANENT_VISION_ERROR_RE.search(msg):
        return False
    return bool(_TRANSIENT_VISION_ERROR_RE.search(msg))


_MAX_VISION_ERROR_DETAIL_CHARS = 300


def _format_vision_error_reason(
    reason: str, *, max_chars: int = _MAX_VISION_ERROR_DETAIL_CHARS
) -> str:
    """Collapse control chars/newlines and bound error text for safe logs and persistence."""
    cleaned = "".join(ch if ord(ch) >= 32 and ord(ch) != 127 else " " for ch in str(reason or ""))
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return "unknown vision error"
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 3)].rstrip() + "..."


def _vision_unverified_results(reason: str, *, judge_disabled: bool = False) -> list[CheckResult]:
    """Fail vision_spec so an unverified asset never silently passes on sharpness alone.

    ``judge_disabled`` marks results produced after the judge was turned off for the run: a new
    generation can never be verified, so the runner stops retrying instead of burning budget.
    """
    detail = f"vision unverified: {_format_vision_error_reason(reason)}"
    metrics = {"vision_unverified": 1.0}
    if judge_disabled:
        metrics["vision_judge_disabled"] = 1.0
    return [
        CheckResult(
            name="vision_spec",
            status=CheckStatus.FAILED,
            hard=True,
            score=None,
            detail=detail,
            metrics=metrics,
        ),
        skipped("vision_artifacts", detail),
        skipped("vision_character", detail),
    ]


def download_cached_model(
    filename: str,
    url: str,
    cache_dir: Path,
    *,
    model_path: Path | None = None,
    label: str = "model",
    env_var: str | None = None,
    timeout: float = 60.0,
    client_factory: Callable[..., Any] | None = None,
) -> Path:
    """Resolve an explicit model path or atomically download and cache it under ``cache_dir``."""
    if (
        not filename
        or "\x00" in filename
        or Path(filename).name != filename
        or filename in (".", "..")
    ):
        raise DependencyMissing(f"Invalid {label} filename: {filename!r}")
    if model_path is not None:
        raw = str(model_path)
        if "\x00" in raw:
            raise DependencyMissing(f"Invalid {label} path: null byte not allowed")
        resolved = model_path.expanduser()
        if resolved.is_file() and resolved.stat().st_size > 0:
            return resolved
        raise DependencyMissing(f"{label} file not found: {resolved}")

    target = cache_dir / filename
    if target.is_file() and target.stat().st_size > 0:
        return target

    log.info("Downloading %s %s to %s", label, filename, target)
    make_client = client_factory or httpx.Client
    tmp_path: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f".{filename}.", suffix=".part", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            with (
                make_client(follow_redirects=True, timeout=timeout) as client,
                client.stream("GET", url) as response,
            ):
                response.raise_for_status()
                encoding = response.headers.get("content-encoding", "identity").strip().lower()
                expected = (
                    response.headers.get("content-length") if encoding in ("", "identity") else None
                )
                if expected and expected.isdigit() and int(expected) > _MAX_MODEL_DOWNLOAD_BYTES:
                    raise DependencyMissing(
                        f"Refusing to download {label} '{filename}': reported size {expected} "
                        f"bytes exceeds the {_MAX_MODEL_DOWNLOAD_BYTES}-byte safety limit."
                    )
                written = 0
                for chunk in response.iter_bytes():
                    written += len(chunk)
                    if written > _MAX_MODEL_DOWNLOAD_BYTES:
                        raise DependencyMissing(
                            f"Aborted download of {label} '{filename}': exceeded "
                            f"{_MAX_MODEL_DOWNLOAD_BYTES}-byte safety limit."
                        )
                    handle.write(chunk)
        size = tmp_path.stat().st_size
        if expected and expected.isdigit() and size != int(expected):
            raise DependencyMissing(
                f"Incomplete download of {label} '{filename}' ({size} of {expected} "
                f"bytes). Retry, or place the file at {target}."
            )
        if size == 0:
            raise DependencyMissing(
                f"Downloaded empty {label} from {url}. "
                f"Place the file at {target} or set qc.on_missing_dependency: skip."
            )
        # NamedTemporaryFile uses 0600; make cached models readable by non-root container users.
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    except DependencyMissing:
        raise
    except (httpx.HTTPError, OSError) as exc:
        env_hint = f" (or set {env_var})" if env_var else ""
        raise DependencyMissing(
            f"Failed to download {label} '{filename}' from {url} ({exc}). "
            f"Place the file at {target}{env_hint}, or set "
            "qc.on_missing_dependency: skip in project.yaml."
        ) from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def dimensions_check(
    width: int,
    height: int,
    expected_width: int,
    expected_height: int,
    aspect_tolerance: float,
    min_scale: float,
) -> CheckResult:
    """Hard check: right aspect ratio and not far below the target resolution."""
    if width <= 0 or height <= 0 or expected_width <= 0 or expected_height <= 0:
        return CheckResult(
            name="dimensions",
            status=CheckStatus.FAILED,
            hard=True,
            detail=(
                f"invalid dimensions {width}x{height}, expected about "
                f"{expected_width}x{expected_height}"
            ),
            metrics={"width": width, "height": height},
        )
    expected_aspect = expected_width / expected_height
    aspect_error = abs(width / height - expected_aspect) / expected_aspect
    scale = height / expected_height
    ok = aspect_error <= aspect_tolerance and scale >= min_scale
    return CheckResult(
        name="dimensions",
        status=CheckStatus.PASSED if ok else CheckStatus.FAILED,
        hard=True,
        detail=""
        if ok
        else f"got {width}x{height}, expected about {expected_width}x{expected_height}",
        metrics={"width": width, "height": height},
    )


#: Base faces compared per frame by the vision identity check (largest first).
#: Multi-character shots automatically expand this to ``max(_VISION_IDENTITY_MAX_FACES, M + 1)``.
_VISION_IDENTITY_MAX_FACES = 4
#: Reference panels sent per character (face, front, and three-quarter angle).
_VISION_IDENTITY_MAX_REFERENCES = 3
#: Safe per-request image cap (reference panels + face crops) across vision providers.
_VISION_IDENTITY_MAX_IMAGES_PER_CALL = 16


def _max_cardinality_matching(
    adj: list[list[int]], num_left: int, num_right: int
) -> list[tuple[int, int]]:
    """Maximum-cardinality matching on a small bipartite graph via augmenting paths."""
    match_right = [-1] * num_right

    def _augment(u: int, visited: list[bool]) -> bool:
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_right[v] == -1 or _augment(match_right[v], visited):
                match_right[v] = u
                return True
        return False

    for u in range(num_left):
        _augment(u, [False] * num_right)
    return [(u, v) for v, u in enumerate(match_right) if u != -1]


def _hungarian_max_weight(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Exact maximum-weight assignment on an ``n x m`` (``n <= m``) matrix (Kuhn-Munkres)."""
    n = len(weights)
    m = len(weights[0]) if n else 0
    if n == 0 or m == 0:
        return []
    # Convert maximization to minimization on non-negative costs.
    max_w = max(max(row) for row in weights)
    cost = [[max_w - w for w in row] for row in weights]
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j] > 0]


def _best_bipartite_assignment(
    score_matrix: Sequence[Sequence[float]],
) -> tuple[float, list[tuple[int, int, float]]]:
    """Exact 1-to-1 face-to-character matching maximizing (bottleneck_min, total_sum).

    Returns ``(bottleneck_score, [(face_idx, char_idx, score), ...])`` of cardinality
    ``min(num_faces, num_chars)`` so every expected character (or every visible face when fewer
    faces are detected than characters) must map to a distinct partner within the same frame.
    """
    num_faces = len(score_matrix)
    num_chars = len(score_matrix[0]) if num_faces else 0
    if num_faces == 0 or num_chars == 0:
        return 0.0, []
    # Validate rectangular shape and finite entries so non-finite scores can never loop Hungarian.
    clean_matrix: list[list[float]] = []
    for row in score_matrix:
        if len(row) != num_chars:
            raise ValueError(
                f"Expected rectangular score matrix with {num_chars} columns, got {len(row)}"
            )
        cleaned_row: list[float] = []
        for raw_val in row:
            fval = float(raw_val)
            if not math.isfinite(fval):
                raise ValueError(f"Score matrix entry must be finite, got {raw_val!r}")
            cleaned_row.append(fval)
        clean_matrix.append(cleaned_row)
    target_k = min(num_faces, num_chars)
    unique_vals = sorted({val for row in clean_matrix for val in row})
    lo, hi = 0, len(unique_vals) - 1
    best_threshold = unique_vals[0]
    while lo <= hi:
        mid = (lo + hi) // 2
        thresh = unique_vals[mid]
        adj = [
            [c for c in range(num_chars) if clean_matrix[f][c] >= thresh] for f in range(num_faces)
        ]
        if len(_max_cardinality_matching(adj, num_faces, num_chars)) >= target_k:
            best_threshold = thresh
            lo = mid + 1
        else:
            hi = mid - 1
    # Tie-break among bottleneck-optimal matchings by maximizing total similarity sum.
    penalty = -1_000.0
    if num_faces <= num_chars:
        weighted = [
            [
                clean_matrix[f][c] if clean_matrix[f][c] >= best_threshold else penalty
                for c in range(num_chars)
            ]
            for f in range(num_faces)
        ]
        pairs = _hungarian_max_weight(weighted)
        matched = [(f, c, clean_matrix[f][c]) for f, c in pairs]
    else:
        weighted = [
            [
                clean_matrix[f][c] if clean_matrix[f][c] >= best_threshold else penalty
                for f in range(num_faces)
            ]
            for c in range(num_chars)
        ]
        pairs = _hungarian_max_weight(weighted)
        matched = [(f, c, clean_matrix[f][c]) for c, f in pairs]
    matched.sort(key=lambda item: item[1])
    bottleneck = min(score for _, _, score in matched)
    return bottleneck, matched


def _budget_character_references(
    char_refs: list[tuple[str, list[Path]]],
    *,
    max_frame_crops: int,
    max_images_per_call: int,
) -> tuple[list[tuple[str, list[Path]]], int]:
    """Fit per-character reference panels and at least one crop chunk inside the image cap."""
    refs_per_char = _VISION_IDENTITY_MAX_REFERENCES
    while refs_per_char > 1:
        total_refs = sum(min(len(paths), refs_per_char) for _, paths in char_refs)
        if total_refs + max(1, max_frame_crops) <= max_images_per_call:
            break
        refs_per_char -= 1
    budgeted = [(label, paths[:refs_per_char]) for label, paths in char_refs]
    total_refs = sum(len(paths) for _, paths in budgeted)
    crop_budget = max(1, max_images_per_call - total_refs)
    return budgeted, crop_budget


def crop_face(image: np.ndarray, bbox: tuple[int, int, int, int], pad: float = 0.35) -> np.ndarray:
    """The face box with some forehead, chin and ear context, clamped to the frame."""
    x1, y1, x2, y2 = bbox
    height, width = image.shape[:2]
    if (
        height <= 0
        or width <= 0
        or x2 <= x1
        or y2 <= y1
        or x2 <= 0
        or y2 <= 0
        or x1 >= width
        or y1 >= height
    ):
        return image[0:0, 0:0]
    margin = max(0, int(round((y2 - y1) * pad)))
    top = max(0, min(height, y1 - margin))
    bottom = max(0, min(height, y2 + margin))
    left = max(0, min(width, x1 - margin))
    right = max(0, min(width, x2 + margin))
    return image[top:bottom, left:right]


_IMAGE_ERRORS = (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError)


def _readable_image(path: Path) -> bool:
    """True when ``path`` is a non-empty regular file that Pillow recognizes as an image."""
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        with Image.open(path) as opened:
            opened.verify()
        return True
    except _IMAGE_ERRORS:
        log.warning("Skipping unreadable reference face image: %s", path)
        return False


def _skip_incomplete_identity(
    last_error: LLMError | None,
    last_image_error: Exception | None,
    disabled_reason: str | None,
) -> CheckResult:
    if last_error is not None:
        return skipped("identity", f"vision identity check errored: {last_error}")
    if last_image_error is not None:
        return skipped("identity", f"vision identity image unreadable: {last_image_error}")
    if disabled_reason:
        return skipped("identity", disabled_reason)
    return skipped("identity", "no face available to compare")


def _disable_for_unsupported_images(judge: VisionJudge, exc: ImagesNotSupportedError) -> str:
    reason = f"the model does not accept images ({exc})"
    if judge.disable(reason, unsupported_images=True):
        log.warning(
            "Vision checks are off for the rest of this run: %s. They catch wrong costumes, "
            "mirrored marks and malformed hands. Choose a model that accepts images, or set "
            "qc.vision_enabled: false to silence this.",
            reason,
        )
    return reason


def _record_vision_unavailable(judge: VisionJudge, exc: LLMError) -> None:
    if (
        isinstance(exc, LLMUnavailableError)
        and not is_transient_vision_error(exc)
        and judge.record_unavailable(str(exc))
    ):
        log.warning(
            "Vision checks are off for the rest of this run: %s. Later attempts cannot be "
            "vision-verified and will fail as vision unverified. Fix the model (`mvd llm-check` "
            "tests it) and generate those shots again.",
            judge.disabled_reason,
        )


def vision_identity_check(
    judge: VisionJudge | None,
    samples: list[tuple[np.ndarray, list[Face]]],
    reference: IdentityReference | None,
    *,
    min_face_px: int,
    hard_min: float,
    good: float,
    pass_score: float = 0.0,
) -> CheckResult:
    """Identity from face crops judged by the vision model, for face backends without embeddings.

    ``samples`` are frames with their detected faces (one frame for a still, a few for a clip).
    Each frame scores its best-matching face, so a duet partner does not fail the check; frames
    are combined by the median, which tolerates one turned-away frame. Faces under
    ``min_face_px`` tall are not judged: at that size a different person in the same costume
    reads as a match.
    """
    if judge is None or reference is None:
        return skipped("identity", "no face embeddings and no vision model to compare faces")
    if judge.disabled_reason:
        return skipped("identity", judge.disabled_reason)
    char_refs: list[tuple[str, list[Path]]] = []
    raw_char_refs = getattr(reference, "character_references", None)
    if raw_char_refs:
        for label, char_paths in raw_char_refs:
            readable: list[Path] = []
            for path in char_paths:
                if _readable_image(path):
                    readable.append(path)
                    if len(readable) >= _VISION_IDENTITY_MAX_REFERENCES:
                        break
            if readable:
                char_refs.append((label, readable))
    else:
        readable = []
        for path in reference.paths:
            if _readable_image(path):
                readable.append(path)
                if len(readable) >= _VISION_IDENTITY_MAX_REFERENCES:
                    break
        if readable:
            char_refs.append(("", readable))
    if not char_refs:
        return skipped("identity", "reference face image unavailable")
    multi_char = len(char_refs) >= 2
    max_faces_per_frame = (
        max(_VISION_IDENTITY_MAX_FACES, len(char_refs) + 1)
        if multi_char
        else _VISION_IDENTITY_MAX_FACES
    )
    refs = char_refs[0][1]
    judgeable: list[list[np.ndarray]] = []
    largest_px = 0
    for frame, faces in samples:
        frame_h, frame_w = frame.shape[:2]
        valid: list[tuple[int, np.ndarray]] = []
        for face in faces:
            if face.bbox is None:
                continue
            x1, y1, x2, y2 = face.bbox
            if y2 <= y1 or x2 <= x1:
                continue
            vis_h = min(frame_h, y2) - max(0, y1)
            vis_w = min(frame_w, x2) - max(0, x1)
            if vis_h <= 0 or vis_w <= 0:
                continue
            crop = crop_face(frame, face.bbox)
            if crop.size == 0:
                continue
            valid.append((vis_h, crop))
        if not valid:
            continue
        valid.sort(key=lambda item: item[0], reverse=True)
        largest_px = max(largest_px, valid[0][0])
        sized = [crop for h, crop in valid if h >= min_face_px]
        if sized:
            judgeable.append(sized[:max_faces_per_frame])
    if not judgeable:
        if largest_px == 0:
            return skipped("identity", "no face available to compare")
        return skipped(
            "identity",
            f"face too small to judge identity ({largest_px}px tall; needs {min_face_px}px)",
        )
    all_crops: list[tuple[int, np.ndarray]] = [
        (frame_idx, crop) for frame_idx, crops in enumerate(judgeable) for crop in crops
    ]
    frame_scores: list[float] = []
    reasons: list[str] = []
    last_error: LLMError | None = None
    last_image_error: Exception | None = None
    extra_metrics: dict[str, float] = {}
    expected_frames = len(judgeable)
    if multi_char:
        max_frame_crops = max(len(crops) for crops in judgeable)
        budgeted_refs, crop_budget = _budget_character_references(
            char_refs,
            max_frame_crops=max_frame_crops,
            max_images_per_call=_VISION_IDENTITY_MAX_IMAGES_PER_CALL,
        )
        total_budgeted_refs = sum(len(paths) for _, paths in budgeted_refs)
        # Each frame row stores (scores_per_char, shared_or_per_char_reasons).
        per_frame_rows: list[list[tuple[list[float], str | list[str]]]] = [[] for _ in judgeable]
        matrix_fn = getattr(judge, "judge_face_identity_matrix", None)
        if callable(matrix_fn) and total_budgeted_refs < _VISION_IDENTITY_MAX_IMAGES_PER_CALL:
            # Split across calls only when total refs + crops exceed the provider image cap.
            for start in range(0, len(all_crops), crop_budget):
                if judge.disabled_reason:
                    break
                chunk = all_crops[start : start + crop_budget]
                try:
                    rows = matrix_fn([crop for _, crop in chunk], budgeted_refs)
                except ImagesNotSupportedError as exc:
                    reason = _disable_for_unsupported_images(judge, exc)
                    return skipped("identity", reason)
                except (*_IMAGE_ERRORS, TypeError) as exc:
                    log.warning("Vision identity matrix check could not encode image: %s", exc)
                    last_image_error = exc
                    break
                except LLMError as exc:
                    log.warning("Vision identity matrix check failed: %s", exc)
                    _record_vision_unavailable(judge, exc)
                    last_error = exc
                    break
                if len(rows) != len(chunk) or any(
                    len(r.scores) != len(budgeted_refs)
                    or any(
                        isinstance(s, bool)
                        or not isinstance(s, (int, float))
                        or not math.isfinite(float(s))
                        for s in r.scores
                    )
                    for r in rows
                ):
                    return skipped(
                        "identity",
                        f"vision identity check errored: invalid matrix shape or non-finite "
                        f"scores ({len(rows)} rows for {len(chunk)} crops, "
                        f"{len(budgeted_refs)} chars)",
                    )
                for (frame_idx, _crop), row in zip(chunk, rows):
                    per_frame_rows[frame_idx].append((list(row.scores), row.reason))
        else:
            # Legacy custom-judge fallback (or >=16 characters where refs alone hit image cap).
            batch_fn = getattr(judge, "judge_face_identity_batch", None)
            num_chars = len(budgeted_refs)
            col_scores: list[list[float]] = [[0.0] * num_chars for _ in all_crops]
            col_reasons: list[list[str]] = [[""] * num_chars for _ in all_crops]
            completed_all = True
            for char_idx, (_label, c_paths) in enumerate(budgeted_refs):
                per_call_cap = max(1, _VISION_IDENTITY_MAX_IMAGES_PER_CALL - len(c_paths))
                if callable(batch_fn) and len(all_crops) > 1:
                    for start in range(0, len(all_crops), per_call_cap):
                        chunk = all_crops[start : start + per_call_cap]
                        try:
                            verdicts = batch_fn([crop for _, crop in chunk], c_paths)
                        except ImagesNotSupportedError as exc:
                            reason = _disable_for_unsupported_images(judge, exc)
                            return skipped("identity", reason)
                        except (*_IMAGE_ERRORS, TypeError) as exc:
                            last_image_error = exc
                            completed_all = False
                            break
                        except LLMError as exc:
                            _record_vision_unavailable(judge, exc)
                            last_error = exc
                            completed_all = False
                            break
                        if len(verdicts) != len(chunk):
                            return skipped(
                                "identity",
                                f"vision identity check errored: expected {len(chunk)} verdicts, "
                                f"got {len(verdicts)}",
                            )
                        for offset, verdict in enumerate(verdicts):
                            col_scores[start + offset][char_idx] = verdict.same_person
                            col_reasons[start + offset][char_idx] = verdict.reason
                else:
                    for crop_i, (_frame_idx, crop) in enumerate(all_crops):
                        try:
                            verdict = judge.judge_face_identity(crop, c_paths)
                        except ImagesNotSupportedError as exc:
                            reason = _disable_for_unsupported_images(judge, exc)
                            return skipped("identity", reason)
                        except (*_IMAGE_ERRORS, TypeError) as exc:
                            last_image_error = exc
                            completed_all = False
                            break
                        except LLMError as exc:
                            _record_vision_unavailable(judge, exc)
                            last_error = exc
                            completed_all = False
                            break
                        col_scores[crop_i][char_idx] = verdict.same_person
                        col_reasons[crop_i][char_idx] = verdict.reason
                if not completed_all:
                    break
            if completed_all:
                for crop_i, (frame_idx, _crop) in enumerate(all_crops):
                    per_frame_rows[frame_idx].append(
                        (col_scores[crop_i], list(col_reasons[crop_i]))
                    )
        # Run 1-to-1 bipartite matching within EACH complete frame independently.
        # Partition into full-cast frames (F >= M) vs partial frames (F < M) so an occluded
        # partial frame cannot dilute/rescue a proven full-cast swap or duplicate failure.
        num_expected_chars = len(budgeted_refs)
        full_cast_indices = [
            i
            for i, expected_crops in enumerate(judgeable)
            if len(expected_crops) >= num_expected_chars
        ]
        active_indices = full_cast_indices if full_cast_indices else list(range(len(judgeable)))
        expected_frames = len(active_indices)
        max_matched_chars = 0
        for frame_idx in active_indices:
            expected_crops = judgeable[frame_idx]
            rows_for_frame = per_frame_rows[frame_idx]
            if len(rows_for_frame) != len(expected_crops):
                continue
            matrix = [scores for scores, _ in rows_for_frame]
            bottleneck, matched = _best_bipartite_assignment(matrix)
            max_matched_chars = max(max_matched_chars, len(matched))
            worst_face, worst_char, _ = min(matched, key=lambda item: item[2])
            char_label = budgeted_refs[worst_char][0] or f"character {worst_char + 1}"
            raw_reason = rows_for_frame[worst_face][1]
            row_reason = (
                raw_reason[worst_char]
                if isinstance(raw_reason, list) and worst_char < len(raw_reason)
                else str(raw_reason)
            )
            frame_scores.append(bottleneck)
            reasons.append(f"{char_label}: {row_reason}" if row_reason else char_label)
        extra_metrics["characters_checked"] = float(max_matched_chars)
        extra_metrics["characters_expected"] = float(num_expected_chars)
        extra_metrics["full_cast_frames"] = float(len(full_cast_indices))
    else:
        batch_fn = getattr(judge, "judge_face_identity_batch", None)
        if callable(batch_fn) and len(all_crops) > 1:
            crop_budget = max(1, _VISION_IDENTITY_MAX_IMAGES_PER_CALL - len(refs))
            per_frame: list[list[Any]] = [[] for _ in judgeable]
            for start in range(0, len(all_crops), crop_budget):
                if judge.disabled_reason:
                    break
                chunk = all_crops[start : start + crop_budget]
                try:
                    verdicts = batch_fn([crop for _, crop in chunk], refs)
                except ImagesNotSupportedError as exc:
                    reason = _disable_for_unsupported_images(judge, exc)
                    return skipped("identity", reason)
                except (*_IMAGE_ERRORS, TypeError) as exc:
                    log.warning("Vision identity check could not encode image: %s", exc)
                    last_image_error = exc
                    break
                except LLMError as exc:
                    log.warning("Vision identity check failed: %s", exc)
                    _record_vision_unavailable(judge, exc)
                    last_error = exc
                    break
                if len(verdicts) != len(chunk):
                    return skipped(
                        "identity",
                        f"vision identity check errored: expected {len(chunk)} verdicts, "
                        f"got {len(verdicts)}",
                    )
                for (frame_idx, _crop), verdict in zip(chunk, verdicts):
                    per_frame[frame_idx].append(verdict)
            for frame_idx, expected_crops in enumerate(judgeable):
                frame_verdicts = per_frame[frame_idx]
                if len(frame_verdicts) != len(expected_crops):
                    continue
                best_verdict = max(frame_verdicts, key=lambda v: v.same_person)
                frame_scores.append(best_verdict.same_person)
                reasons.append(best_verdict.reason)
        else:
            for crops in judgeable:
                best: tuple[float, str] | None = None
                for crop in crops:
                    if judge.disabled_reason:
                        if best is not None and best[0] < hard_min:
                            best = None
                        break
                    try:
                        verdict = judge.judge_face_identity(crop, refs)
                    except ImagesNotSupportedError as exc:
                        reason = _disable_for_unsupported_images(judge, exc)
                        return skipped("identity", reason)
                    except (*_IMAGE_ERRORS, TypeError) as exc:
                        log.warning("Vision identity check could not encode image: %s", exc)
                        last_image_error = exc
                        if best is not None and best[0] < hard_min:
                            best = None
                        break
                    except LLMError as exc:
                        # A flaky judge must not block the pipeline; the other checks still apply.
                        log.warning("Vision identity check failed: %s", exc)
                        _record_vision_unavailable(judge, exc)
                        last_error = exc
                        # Keep an already-passing match (e.g. face 1 in a duet), but never
                        # hard-fail on a non-matching face 1 when face 2 could not be checked.
                        if best is not None and best[0] < hard_min:
                            best = None
                        break
                    if best is None or verdict.same_person > best[0]:
                        best = (verdict.same_person, verdict.reason)
                    if best[0] >= good:
                        # Already a clear match for this frame; skip remaining duet faces.
                        break
                if best is not None:
                    frame_scores.append(best[0])
                    reasons.append(best[1])
                if judge.disabled_reason:
                    break
    if not frame_scores:
        return _skip_incomplete_identity(last_error, last_image_error, judge.disabled_reason)
    missing = expected_frames - len(frame_scores)
    score = float(np.median(frame_scores))
    failed = score < hard_min
    if failed and missing > 0:
        # Never hard-fail a multi-frame clip on incomplete evidence when unjudged frames
        # (dropped by a flaky judge or encoding error) could have lifted the median to pass.
        optimistic = float(np.median([*frame_scores, *([1.0] * missing)]))
        if optimistic >= hard_min:
            return _skip_incomplete_identity(last_error, last_image_error, judge.disabled_reason)
    worst_reason = reasons[int(np.argmin(frame_scores))]
    check_score = 0.0 if failed else floor_passing_score(score, hard_min, good, pass_score)
    return CheckResult(
        name="identity",
        status=CheckStatus.FAILED if failed else CheckStatus.PASSED,
        hard=True,
        score=check_score,
        detail=f"face match to reference {score:.2f} (vision): {worst_reason}" if failed else "",
        fix_hint=(
            "Keep every visible performer's face matching their own reference sheet with zero "
            "swaps, duplicates, or stranger substitutions."
            if multi_char
            else "Keep the singer's face matching the reference sheet: same face shape, eyes, "
            "brows, nose and jaw; avoid extreme angles or anything covering the face."
        )
        if failed
        else None,
        metrics={
            "vision_identity": round(score, 4),
            "frames_judged": float(len(frame_scores)),
            **extra_metrics,
        },
    )


def identity_check(similarity: float | None, hard_min: float, good: float) -> CheckResult:
    """Compare the singer's face with the locked reference portrait."""
    if similarity is None:
        return skipped("identity", "no face available to compare")
    failed = similarity < hard_min
    return CheckResult(
        name="identity",
        status=CheckStatus.FAILED if failed else CheckStatus.PASSED,
        hard=True,
        score=linear_score(similarity, hard_min, good),
        detail=f"face similarity to reference {similarity:.2f}" if failed else "",
        fix_hint=(
            "Keep the singer's face matching the reference portrait: avoid extreme angles, "
            "heavy shadow or anything covering the face."
        )
        if failed
        else None,
        metrics={"similarity": round(similarity, 4)},
    )


def prop_drift_failures(manifest: Manifest, shot: Shot, reported: list[str]) -> list[str]:
    """Reported drifting props that are hero props of this shot (unknown names are ignored)."""
    from mvdirector.qc.vision import hero_prop_names

    heroes = {n.casefold(): n for n in hero_prop_names(manifest, shot)}
    out: list[str] = []
    for name in reported:
        prop = manifest.visual_bible.find_prop(name)
        canonical = heroes.get((prop.name if prop else name).casefold())
        if canonical and canonical not in out:
            out.append(canonical)
    return out


def prop_drift_check(
    manifest: Manifest,
    shot: Shot,
    reported: list[str],
    *,
    hard: bool = False,
) -> CheckResult | None:
    """``vision_prop_drift``: hero-prop geometry/scale/support continuity check.

    Returns ``None`` when ``shot`` has no hero props. Advisory (weight 0, not hard) unless
    ``hard`` is set, which promotes reported hero-prop drift to a blocking failure.
    """
    from mvdirector.qc.vision import hero_prop_names

    if not hero_prop_names(manifest, shot):
        return None
    drifted = prop_drift_failures(manifest, shot, reported)
    if not drifted:
        return CheckResult(
            name="vision_prop_drift",
            status=CheckStatus.PASSED,
            hard=hard,
            weight=0.0,
            metrics={"prop_drift": 0.0},
        )
    return CheckResult(
        name="vision_prop_drift",
        status=CheckStatus.FAILED,
        hard=hard,
        weight=0.0,
        detail="Hero prop drift: " + ", ".join(drifted),
        fix_hint=(
            f"Match the {', '.join(drifted)} to its reference: same silhouette, proportions, "
            "scale relative to the performer and resting surface; change only its state."
        ),
        metrics={"prop_drift": float(len(drifted))},
        defect_tags=[DefectTag.PROP_GEOMETRY_SCALE],
    )


MIRROR_RESTAGE_FIX = (
    "Re-stage at a clear oblique three-quarter angle to the mirror: the performer stands in "
    "front of the glass, outside its frame, and the mirror shows their reflection left-right "
    "reversed, matching their pose and moving in sync with them."
)


def mirror_physics_failures(
    shot: Shot, defects: list[MirrorDefect], kind: AssetKind
) -> list[MirrorDefect]:
    """Reflection defects that fail a mirror-staged shot (motion decoupling only for video)."""
    if shot.composited_surface == "mirror" or shot.spec is None or not shot.spec.mirror_staging:
        return []
    return [
        d
        for d in defects
        if kind is AssetKind.VIDEO or d is not MirrorDefect.REFLECTION_MOTION_DECOUPLED
    ]


def mirror_check(
    shot: Shot,
    defects: list[MirrorDefect],
    kind: AssetKind,
    *,
    hard: bool = False,
) -> CheckResult | None:
    """``vision_mirror``: reflection-physics check for mirror-staged shots.

    Returns ``None`` on shots without ``mirror_staging=true``. Advisory (weight 0, not hard)
    unless ``hard`` is set, which promotes defects to a hard structural restage failure.
    """
    if shot.composited_surface == "mirror" or shot.spec is None or not shot.spec.mirror_staging:
        return None
    active = mirror_physics_failures(shot, defects, kind)
    if not active:
        return CheckResult(
            name="vision_mirror",
            status=CheckStatus.PASSED,
            hard=hard,
            weight=0.0,
            metrics={"mirror_defect": 0.0},
        )
    metrics: dict[str, float] = {"mirror_defect": 1.0}
    if hard:
        # Reflection physics fails need fresh staging, not an in-place edit.
        metrics["structural_defect"] = 1.0
    return CheckResult(
        name="vision_mirror",
        status=CheckStatus.FAILED,
        hard=hard,
        weight=0.0,
        detail="Mirror physics: " + ", ".join(d.value.replace("_", " ") for d in active),
        fix_hint=MIRROR_RESTAGE_FIX,
        metrics=metrics,
        repair_scope="structural_regenerate" if hard else None,
        defect_tags=[DefectTag.OPTICAL_REFLECTION],
    )


def vision_checks(
    judge: VisionJudge | None,
    images: list[Path | np.ndarray],
    shot: Shot,
    manifest: Manifest,
    kind: AssetKind,
    hard_min: float,
    character_hard_min: float,
    reference_image: Path | None = None,
    extra_references: list[tuple[str, Path]] | None = None,
    *,
    spec_hard_min: float | None = None,
    supports_camera_motion: bool = True,
    compiled: CompiledAttempt | None = None,
    transient_retries: int | None = None,
    mirror_hard: bool = False,
    prop_drift_hard: bool = False,
    trademark_hard: bool = False,
    salvage_by_grade: bool = False,
) -> list[CheckResult]:
    """Results from one model call: shot spec, artifacts, character identity and extra checks.

    ``vision_trademark`` (when the judge answered), ``vision_mirror`` (mirror-staged shots) and
    ``vision_prop_drift`` (shots with hero props) are appended as advisory checks (weight 0, not
    hard) unless their ``*_hard`` flag is set. With ``salvage_by_grade`` on a video clip, a failed
    ``vision_spec`` that the judge marks ``grade_only_mismatch`` carries
    ``metrics.grade_only_mismatch`` (and ``spec_min``); ``VideoQC.evaluate`` decides whether to
    salvage it, with every other check in view.
    """
    names = ("vision_spec", "vision_artifacts", "vision_character")
    if judge is None:
        return [skipped(name, "vision check disabled") for name in names]
    if judge.disabled_reason:
        if getattr(judge, "disabled_for_unsupported_images", False):
            return [skipped(name, judge.disabled_reason) for name in names]
        return _vision_unverified_results(judge.disabled_reason, judge_disabled=True)
    effective_spec_min = spec_hard_min if spec_hard_min is not None else hard_min
    active_thresholds = {
        "spec_match": effective_spec_min,
        "artifact_free": hard_min,
        "character_match": character_hard_min,
    }
    eff_supports_cam = supports_camera_motion and (
        compiled.supports_camera_motion if compiled is not None else True
    )
    judge_kwargs: dict[str, Any] = {}
    if extra_references:
        judge_kwargs["extra_references"] = extra_references
    if isinstance(judge, VisionJudge):
        judge_kwargs["thresholds"] = active_thresholds
        if not eff_supports_cam:
            judge_kwargs["supports_camera_motion"] = False
        if compiled is not None:
            judge_kwargs["compiled"] = compiled
    verdict = None
    last_exc: LLMError | None = None
    retry_limit = (
        len(_VISION_TRANSIENT_RETRY_DELAYS)
        if transient_retries is None
        else max(0, int(transient_retries))
    )
    max_attempts = 1 + retry_limit
    for attempt_idx in range(max_attempts):
        try:
            verdict = judge.judge(images, shot, manifest, kind, reference_image, **judge_kwargs)
            break
        except ImagesNotSupportedError as exc:
            reason = _disable_for_unsupported_images(judge, exc)
            return [skipped(name, reason) for name in names]
        except LLMError as exc:
            last_exc = exc
            if is_transient_vision_error(exc) and attempt_idx < retry_limit:
                delay_idx = min(attempt_idx, len(_VISION_TRANSIENT_RETRY_DELAYS) - 1)
                base_delay = _VISION_TRANSIENT_RETRY_DELAYS[delay_idx]
                delay = base_delay * random.uniform(0.85, 1.15)
                log.warning(
                    "Transient vision check error for %s (%s); retrying in %.1fs (%d/%d)",
                    shot.id,
                    _format_vision_error_reason(str(exc)),
                    delay,
                    attempt_idx + 1,
                    retry_limit,
                )
                time.sleep(delay)
                continue
            log.warning(
                "Vision check failed for %s: %s",
                shot.id,
                _format_vision_error_reason(str(exc)),
            )
            _record_vision_unavailable(judge, exc)
            return _vision_unverified_results(
                str(exc), judge_disabled=bool(getattr(judge, "disabled_reason", None))
            )
    if verdict is None:
        return _vision_unverified_results(str(last_exc or "unknown vision error"))

    approved_frame1_video = (
        kind is AssetKind.VIDEO
        and shot.still.is_reviewer_approved
        and shot.continuity is not ContinuityMode.CONTINUE
    )
    effective_spec_match, merged_issues, beat_metrics = evaluate_direction_beats(
        verdict,
        kind=kind,
        spec_hard_min=effective_spec_min,
        supports_camera_motion=eff_supports_cam,
        approved_frame1=approved_frame1_video,
    )
    spec_issues = "; ".join(merged_issues)
    verdict_issues = "; ".join(verdict.issues)
    scored = [
        ("vision_spec", effective_spec_match, True, effective_spec_min),
        ("vision_artifacts", verdict.artifact_free, True, hard_min),
        ("vision_character", verdict.character_match, True, character_hard_min),
    ]
    results = []
    grade_only = (
        salvage_by_grade
        and kind is AssetKind.VIDEO
        and bool(getattr(verdict, "grade_only_mismatch", False))
    )
    raw_scope = getattr(verdict, "defect_scope", None)
    raw_tags = list(getattr(verdict, "defect_tags", None) or [])
    has_structural_tag = any(tag in STRUCTURAL_DEFECT_TAGS for tag in raw_tags)
    has_conditioning_tag = any(tag in CONDITIONING_DEFECT_TAGS for tag in raw_tags)
    structural_defect = raw_scope == "structural" or has_structural_tag
    repair_scope: RepairScope | None = (
        "structural_regenerate"
        if structural_defect
        else ("localized_inpaint" if raw_scope == "localized" else None)
    )
    frame1_defect = kind is AssetKind.VIDEO and bool(getattr(verdict, "frame1_defect", False))
    present_in_frame1: bool | None = frame1_defect if kind is AssetKind.VIDEO else None
    for name, value, is_hard, minimum in scored:
        if value is None:
            results.append(skipped(name, "no singer expected in this shot"))
            continue
        failed = value < minimum
        fallback_detail = f"{name} score {value:.2f} below threshold {minimum:.2f}"
        check_issues = spec_issues if name == "vision_spec" else verdict_issues
        check_metrics: dict[str, float] = {name: round(value, 4)}
        if name == "vision_spec" and beat_metrics:
            check_metrics.update(beat_metrics)
        if failed and structural_defect:
            check_metrics["structural_defect"] = 1.0
        if failed and has_conditioning_tag:
            check_metrics["conditioning_defect"] = 1.0
        if failed and DefectTag.BACKGROUND_DRIFT in raw_tags:
            check_metrics["background_drift"] = 1.0
        if failed and frame1_defect:
            check_metrics["frame1_defect"] = 1.0
        if failed and grade_only and name == "vision_spec":
            # The judge says only exposure/white balance is off. VideoQC.evaluate decides
            # whether to salvage, once every other check is known.
            check_metrics["grade_only_mismatch"] = 1.0
            check_metrics["spec_min"] = round(minimum, 4)
        soft_warning = (
            not failed
            and (
                value < 0.85
                or (name == "vision_spec" and beat_metrics.get("beats_soft_failed", 0.0) >= 0.5)
            )
            and bool(check_issues)
        )
        results.append(
            CheckResult(
                name=name,
                status=CheckStatus.FAILED if failed else CheckStatus.PASSED,
                hard=is_hard,
                score=value,
                detail=(
                    (check_issues or fallback_detail)
                    if failed
                    else (check_issues if soft_warning else "")
                ),
                fix_hint=(verdict.fix or None) if (failed or soft_warning) else None,
                metrics=check_metrics,
                repair_scope=repair_scope if failed else None,
                defect_tags=list(raw_tags) if failed else [],
                present_in_frame1=present_in_frame1 if failed else None,
            )
        )
    drift_result = prop_drift_check(
        manifest,
        shot,
        getattr(verdict, "prop_drift", None) or [],
        hard=prop_drift_hard,
    )
    if drift_result is not None:
        results.append(drift_result)
    mirror_result = mirror_check(
        shot,
        getattr(verdict, "mirror_defects", None) or [],
        kind,
        hard=mirror_hard,
    )
    if mirror_result is not None:
        results.append(mirror_result)
    results.append(
        trademark_check(
            getattr(verdict, "trademark_bleed", None) or [],
            allowed_marks=requested_marks(shot, manifest, compiled=compiled),
            hard=trademark_hard,
        )
    )
    return results


def _mark_tokens(value: str) -> tuple[str, ...]:
    return tuple(value.casefold().split())


def _mark_is_requested(mark: str, requested: Sequence[tuple[str, ...]]) -> bool:
    """True when a requested name appears as a whole, contiguous token run in ``mark``.

    ``Moonbrew`` (a typed diegetic sign or prop name) covers the judge's ``Moonbrew logo``;
    ``Red apple`` never covers ``Apple logo``.
    """
    tokens = _mark_tokens(mark)
    for name in requested:
        n = len(name)
        if n and any(tokens[i : i + n] == name for i in range(len(tokens) - n + 1)):
            return True
    return False


def trademark_check(
    marks: Sequence[str],
    *,
    allowed_marks: Sequence[str] = (),
    hard: bool = False,
) -> CheckResult:
    """``vision_trademark``: fail on brand logos, network marks or watermarks nobody asked for.

    The deterministic backstop allows a mark only when an explicitly requested name (typed
    ``diegetic_text`` or a bound prop's name) appears in it as a whole token run; contextual
    judgement on everything else happens inside the Vision judge.
    """
    requested = [_mark_tokens(m) for m in allowed_marks if m and m.strip()]
    remaining = [m for m in marks if not _mark_is_requested(m, requested)]
    allowed = len(marks) - len(remaining)
    metrics = {"trademark_marks": float(len(remaining))}
    if allowed:
        metrics["trademark_allowed"] = float(allowed)
    if not remaining:
        return CheckResult(
            name="vision_trademark",
            status=CheckStatus.PASSED,
            hard=hard,
            weight=0.0,
            metrics=metrics,
        )
    return CheckResult(
        name="vision_trademark",
        status=CheckStatus.FAILED,
        hard=hard,
        weight=0.0,
        detail="unrequested marks: " + "; ".join(remaining),
        fix_hint=("Keep every surface plain and unbranded, with clean unmarked frame corners."),
        metrics=metrics,
        defect_tags=[DefectTag.TEXT_ARTIFACT],
    )


def hand_crop_check(
    judge: VisionJudge | None,
    image: np.ndarray,
    hand_boxes: Sequence[HandBox],
    *,
    stylized: bool = False,
    hard: bool = False,
    hard_min: float = 0.60,
    min_box_px: int = 32,
    max_crops: int = 4,
    transient_retries: int = 2,
    fallback_full_frame: bool = False,
    unavailable_reason: str | None = None,
) -> CheckResult:
    """Run a batched 100% native-resolution hand-crop anatomy trace via ``VisionJudge``."""
    from mvdirector.qc.hands import HandBox as _HandBox
    from mvdirector.qc.hands import crop_hand_boxes, enlarge_crop_for_judge

    if judge is None:
        return skipped("hand_anatomy_crop", "no vision judge configured")
    if judge.disabled_reason:
        return skipped("hand_anatomy_crop", f"vision judge disabled: {judge.disabled_reason}")

    pairs = crop_hand_boxes(
        image,
        hand_boxes,
        min_box_px=min_box_px,
        max_crops=max_crops,
    )
    if (
        not pairs
        and fallback_full_frame
        and image.ndim == 3
        and image.shape[0] > 0
        and image.shape[1] > 0
    ):
        h, w = int(image.shape[0]), int(image.shape[1])
        pairs = [
            (
                _HandBox(x1=0, y1=0, x2=w, y2=h, source="hands_detail_frame"),
                np.ascontiguousarray(image),
            )
        ]
    if not pairs:
        if unavailable_reason:
            return skipped("hand_anatomy_crop", f"hand detector unavailable: {unavailable_reason}")
        return skipped("hand_anatomy_crop", "no hands large enough to inspect")

    crops = [enlarge_crop_for_judge(crop) for _, crop in pairs]
    max_attempts = max(1, 1 + max(0, transient_retries))
    verdicts = None
    last_exc: Exception | None = None
    for attempt_idx in range(max_attempts):
        try:
            verdicts = judge.judge_hand_crops(crops, stylized=stylized)
            break
        except ImagesNotSupportedError as exc:
            reason = _disable_for_unsupported_images(judge, exc)
            return skipped("hand_anatomy_crop", reason)
        except (*_IMAGE_ERRORS, TypeError) as exc:
            return skipped("hand_anatomy_crop", f"could not encode hand crop: {exc}")
        except LLMError as exc:
            last_exc = exc
            if is_transient_vision_error(exc) and attempt_idx + 1 < max_attempts:
                delay = _VISION_TRANSIENT_RETRY_DELAYS[
                    min(attempt_idx, len(_VISION_TRANSIENT_RETRY_DELAYS) - 1)
                ]
                time.sleep(delay)
                continue
            _record_vision_unavailable(judge, exc)
            return skipped(
                "hand_anatomy_crop",
                f"hand-crop judge unavailable: {_format_vision_error_reason(str(exc))}",
            )

    if not verdicts:
        return skipped(
            "hand_anatomy_crop",
            f"hand-crop judge returned no verdicts: {last_exc}",
        )

    failures: list[str] = []
    fixes: list[str] = []
    scores: list[float] = []
    visible_count = 0
    for idx, v in enumerate(verdicts, start=1):
        if not v.hand_visible:
            continue
        visible_count += 1
        bool_failed = (
            not v.passed
            or not v.thumb_and_fingers_valid
            or not v.nails_and_knuckles_valid
            or not v.natural_grip
        )
        eff_score = min(v.score, max(0.0, hard_min - 0.15)) if bool_failed else v.score
        scores.append(eff_score)
        if bool_failed or eff_score < hard_min:
            parts: list[str] = []
            if v.issue:
                parts.append(v.issue)
            else:
                if not v.thumb_and_fingers_valid:
                    parts.append("invalid thumb/finger layout")
                if not v.nails_and_knuckles_valid:
                    parts.append("featureless fingers or misplaced nails")
                if not v.natural_grip:
                    parts.append("unnatural or cramped grip")
                if not parts:
                    parts.append(f"score {eff_score:.2f} below {hard_min:.2f}")
            failures.append(f"hand {idx} ({v.handedness}/{v.surface}): {', '.join(parts)}")
            if v.fix:
                fixes.append(v.fix)

    if visible_count == 0:
        return skipped("hand_anatomy_crop", "no visible hands in detected crops")

    min_score = round(min(scores), 4)
    metrics = {
        "hand_crops_checked": float(visible_count),
        "hand_crops_failed": float(len(failures)),
        "min_hand_score": min_score,
    }
    if not failures:
        return CheckResult(
            name="hand_anatomy_crop",
            status=CheckStatus.PASSED,
            hard=hard,
            weight=0.0,
            score=min_score,
            metrics=metrics,
        )
    default_fix = (
        "Repair hands in place with clean finger separation, anatomically placed thumb, "
        "and consistent natural digit structure."
        if stylized
        else (
            "Repair hands in place with five clearly separated natural fingers, anatomically "
            "placed thumb, distinct knuckles, and nails only on the backs of the fingers."
        )
    )
    fix_hint = "; ".join(dict.fromkeys(fixes)) if fixes else default_fix
    return CheckResult(
        name="hand_anatomy_crop",
        status=CheckStatus.FAILED,
        hard=hard,
        weight=0.0,
        score=min_score,
        detail="; ".join(failures),
        fix_hint=fix_hint,
        metrics=metrics,
        repair_scope="localized_inpaint",
        defect_tags=[DefectTag.ANATOMY_HAND],
    )


SALVAGE_BY_GRADE_CHECK = "salvage_by_grade"
# A salvaged take must still be within this share of the bar: far below it, a
# grade_only_mismatch flag is more likely a judge slip than a gradeable take.
SALVAGE_MIN_SPEC_FRACTION = 0.60


def report_salvaged_by_grade(report: Any) -> bool:
    """True when a QC report accepted its take on the promise of an assembly color match."""
    checks = getattr(report, "checks", None) or []
    return any(
        getattr(c, "name", None) == SALVAGE_BY_GRADE_CHECK
        and getattr(c, "status", None) is CheckStatus.PASSED
        for c in checks
    )
