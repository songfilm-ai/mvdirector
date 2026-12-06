# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""VAE color-drift cancellation via ridge-regularized 3x4 RGB affine transforms.

Chained diffusion takes (continue / reframe / FLF2V extensions) accumulate subtle color and
contrast drift across repeated VAE encode-decode cycles. Comparing boundary context frames against
a reference anchor solves a bounded 3x4 RGB affine matrix toward identity, and bridging two
differently graded clips smoothly interpolates from a head affine transform to a tail affine
transform across the span.

Credits & Attribution:
    Clean-room reimplementation of the mathematical ridge-regularized 3x4 RGB affine color-drift
    cancellation and dual-anchor blended ramp concept inspired by
    ``SonderSaid/ComfyUI-Sonder-Editor``
    (https://github.com/SonderSaid/ComfyUI-Sonder-Editor — ``server/color_correction.py``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

_FIT_MAX_SIDE = 320
_DEFAULT_RIDGE_LAMBDA = 1e-3
_MAX_MATRIX_DEVIATION = 0.15
_MAX_BIAS_UNIT = 10.0 / 255.0


@dataclass(frozen=True)
class ColorAffine:
    """Clamped 3x4 RGB affine transform ``y = x @ matrix.T + bias`` on ``[0, 1]`` RGB."""

    matrix: np.ndarray  # shape (3, 3), float64
    bias: np.ndarray  # shape (3,), float64

    @classmethod
    def identity(cls) -> ColorAffine:
        return cls(matrix=np.eye(3, dtype=np.float64), bias=np.zeros(3, dtype=np.float64))

    def is_identity(self, tol: float = 1e-4) -> bool:
        return bool(
            np.max(np.abs(self.matrix - np.eye(3))) <= tol and np.max(np.abs(self.bias)) <= tol
        )

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Apply the affine transform to an RGB uint8 ``(H, W, 3)`` frame."""
        rgb = np.asarray(frame, dtype=np.float64) / 255.0
        corrected = rgb @ self.matrix.T + self.bias[None, None, :]
        return np.clip(np.rint(corrected * 255.0), 0.0, 255.0).astype(np.uint8)

    def to_ffmpeg_colorchannelmixer(self) -> str | None:
        """Express the affine transform as FFmpeg ``colorchannelmixer`` (+ ``lutrgb`` bias)."""
        if self.is_identity():
            return None
        parts: list[str] = []
        if float(np.max(np.abs(self.matrix - np.eye(3)))) > 1e-4:
            m = self.matrix
            parts.append(
                f"colorchannelmixer="
                f"rr={m[0, 0]:.5f}:rg={m[0, 1]:.5f}:rb={m[0, 2]:.5f}:"
                f"gr={m[1, 0]:.5f}:gg={m[1, 1]:.5f}:gb={m[1, 2]:.5f}:"
                f"br={m[2, 0]:.5f}:bg={m[2, 1]:.5f}:bb={m[2, 2]:.5f}"
            )
        if float(np.max(np.abs(self.bias))) > 1e-4:
            br, bg, bb = (float(self.bias[i]) * 255.0 for i in range(3))
            parts.append(
                f"lutrgb="
                f"r='clip(val+{br:+.3f},0,255)':"
                f"g='clip(val+{bg:+.3f},0,255)':"
                f"b='clip(val+{bb:+.3f},0,255)'"
            )
        return ",".join(parts) if parts else None


def _downscale_rgb(frame: np.ndarray, max_side: int = _FIT_MAX_SIDE) -> np.ndarray:
    img = Image.fromarray(frame).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.BOX,
        )
    return np.asarray(img, dtype=np.float64) / 255.0


def fit_color_drift_affine(
    source_frames: Sequence[np.ndarray],
    target_frames: Sequence[np.ndarray],
    *,
    ridge_lambda: float = _DEFAULT_RIDGE_LAMBDA,
    max_matrix_deviation: float = _MAX_MATRIX_DEVIATION,
    max_bias: float = _MAX_BIAS_UNIT,
) -> ColorAffine:
    """Solve a ridge-regularized 3x4 RGB affine map from ``source_frames`` to ``target_frames``.

    Regularizes strictly toward the identity transform and clamps matrix deviations and bias so
    content differences between frames never produce wild color shifts.
    """
    n_pairs = min(len(source_frames), len(target_frames))
    if n_pairs == 0:
        return ColorAffine.identity()

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for src, tgt in zip(source_frames[:n_pairs], target_frames[:n_pairs]):
        s_small = _downscale_rgb(src)
        t_small = _downscale_rgb(tgt)
        if s_small.shape != t_small.shape:
            t_img = (
                Image.fromarray(tgt)
                .convert("RGB")
                .resize((s_small.shape[1], s_small.shape[0]), Image.Resampling.BOX)
            )
            t_small = np.asarray(t_img, dtype=np.float64) / 255.0
        xs.append(s_small.reshape(-1, 3))
        ys.append(t_small.reshape(-1, 3))

    x_rgb = np.concatenate(xs, axis=0)
    y_rgb = np.concatenate(ys, axis=0)
    if x_rgb.shape[0] < 16:
        return ColorAffine.identity()

    # Augmented design matrix [R, G, B, 1] -> solve (X^T X + lam * I) W = X^T Y + lam * W_id.
    n_pix = float(x_rgb.shape[0])
    ones = np.ones((x_rgb.shape[0], 1), dtype=np.float64)
    x_aug = np.hstack([x_rgb, ones])
    w_id = np.vstack([np.eye(3, dtype=np.float64), np.zeros((1, 3), dtype=np.float64)])
    lam = max(1e-6, ridge_lambda) * n_pix
    lhs = x_aug.T @ x_aug + lam * np.eye(4, dtype=np.float64)
    rhs = x_aug.T @ y_rgb + lam * w_id
    try:
        weights = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        return ColorAffine.identity()

    matrix = weights[:3, :].T
    bias = weights[3, :]
    identity = np.eye(3, dtype=np.float64)
    clamped_matrix = identity + np.clip(
        matrix - identity, -max_matrix_deviation, max_matrix_deviation
    )
    clamped_bias = np.clip(bias, -max_bias, max_bias)
    if not (np.all(np.isfinite(clamped_matrix)) and np.all(np.isfinite(clamped_bias))):
        return ColorAffine.identity()
    return ColorAffine(matrix=clamped_matrix, bias=clamped_bias)


def _spd_matrix_power(mat: np.ndarray, power: float, eps: float = 1e-6) -> np.ndarray:
    """Compute ``mat ** power`` for a 3x3 symmetric positive-definite matrix via eigendecomp."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clamped = np.maximum(eigvals, eps)
    return (eigvecs * (clamped**power)) @ eigvecs.T


def fit_optimal_transport_color_match(
    source_frames: Sequence[np.ndarray],
    target_frames: Sequence[np.ndarray],
    *,
    regularization: float = _DEFAULT_RIDGE_LAMBDA,
    max_matrix_deviation: float = 0.25,
    max_bias: float = 0.15,
) -> ColorAffine:
    """Match 3D RGB color distributions via Monge-Kantorovich Gaussian optimal transport.

    Unlike pixel-aligned regression (:func:`fit_color_drift_affine`), optimal transport matches
    color statistics across different camera angles or shots sharing the same set (for example,
    reconciling cloud-burst hero shots with self-hosted I2V shots in the same location).
    """
    for param_name, param_val in (
        ("regularization", regularization),
        ("max_matrix_deviation", max_matrix_deviation),
        ("max_bias", max_bias),
    ):
        if isinstance(param_val, bool):
            raise ValueError(f"{param_name} must be a number, not a boolean.")
        val = float(param_val)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{param_name} must be finite and non-negative, got {param_val!r}.")

    if not source_frames or not target_frames:
        return ColorAffine.identity()

    src_pixels = np.concatenate([_downscale_rgb(f).reshape(-1, 3) for f in source_frames], axis=0)
    tgt_pixels = np.concatenate([_downscale_rgb(f).reshape(-1, 3) for f in target_frames], axis=0)
    if src_pixels.shape[0] < 16 or tgt_pixels.shape[0] < 16:
        return ColorAffine.identity()

    reg = max(1e-5, float(regularization))
    mu_s = np.mean(src_pixels, axis=0)
    mu_t = np.mean(tgt_pixels, axis=0)
    cov_s = np.cov(src_pixels, rowvar=False) + reg * np.eye(3, dtype=np.float64)
    cov_t = np.cov(tgt_pixels, rowvar=False) + reg * np.eye(3, dtype=np.float64)
    if not (
        np.all(np.isfinite(mu_s))
        and np.all(np.isfinite(mu_t))
        and np.all(np.isfinite(cov_s))
        and np.all(np.isfinite(cov_t))
    ):
        return ColorAffine.identity()

    # T = Sigma_s^{-1/2} (Sigma_s^{1/2} Sigma_t Sigma_s^{1/2})^{1/2} Sigma_s^{-1/2}
    try:
        s_half = _spd_matrix_power(cov_s, 0.5)
        s_inv_half = _spd_matrix_power(cov_s, -0.5)
        inner = s_half @ cov_t @ s_half
        transform = s_inv_half @ _spd_matrix_power(inner, 0.5) @ s_inv_half
    except np.linalg.LinAlgError:
        return ColorAffine.identity()

    identity = np.eye(3, dtype=np.float64)
    clamped_matrix = identity + np.clip(
        transform - identity, -max_matrix_deviation, max_matrix_deviation
    )
    bias = mu_t - clamped_matrix @ mu_s
    clamped_bias = np.clip(bias, -max_bias, max_bias)
    if not (np.all(np.isfinite(clamped_matrix)) and np.all(np.isfinite(clamped_bias))):
        return ColorAffine.identity()
    return ColorAffine(matrix=clamped_matrix, bias=clamped_bias)


_GRAIN_MAX_SIDE = 720
_MIN_GRAIN_DELTA = 0.75
_DEFAULT_MAX_GRAIN_STRENGTH = 10.0
_IMMERKAER_MAD_SCALE = 0.67448975 * 6.0


@dataclass(frozen=True)
class LiveActionColorMatch:
    """Non-destructive CPU color, black-floor, and grain match from AI cutaways to live footage."""

    affine: ColorAffine
    grain_strength: float = 0.0

    @classmethod
    def identity(cls) -> LiveActionColorMatch:
        return cls(affine=ColorAffine.identity(), grain_strength=0.0)

    def is_identity(self, tol: float = 1e-4) -> bool:
        has_grain = (
            math.isfinite(self.grain_strength)
            and round(max(0.0, min(25.0, float(self.grain_strength))), 2) > 0.0
        )
        return self.affine.is_identity(tol=tol) and not has_grain

    def to_ffmpeg_filter(self) -> str | None:
        """Build the CPU-only FFmpeg filter chain (``colorchannelmixer``/``lutrgb``/``noise``)."""
        parts: list[str] = []
        if mixer := self.affine.to_ffmpeg_colorchannelmixer():
            parts.append(mixer)
        if math.isfinite(self.grain_strength) and self.grain_strength > 0.0:
            clamped = round(max(0.0, min(25.0, float(self.grain_strength))), 2)
            if clamped > 0.0:
                parts.append(f"noise=alls={clamped:.2f}:allf=t+u")
        return ",".join(parts) if parts else None


def estimate_sensor_grain_sigma(
    frames: Sequence[np.ndarray],
    *,
    max_side: int = _GRAIN_MAX_SIDE,
) -> float:
    """Estimate high-frequency luma sensor grain standard deviation (in 0..255 units).

    Uses the 3x3 Immerkaer Laplacian filter with median absolute deviation (MAD) so high-contrast
    edges do not inflate the grain estimate on flat midtone regions. Large frames are center-cropped
    at native 1:1 pixel scale rather than downscaled so interpolation never attenuates fine sensor
    grain.
    """
    if isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 3:
        raise ValueError(f"max_side must be an integer >= 3, got {max_side!r}.")
    sigmas: list[float] = []
    for frame in frames:
        arr_in = np.asarray(frame)
        if arr_in.size == 0 or arr_in.ndim < 2:
            continue
        img = Image.fromarray(arr_in).convert("RGB")
        w, h = img.size
        if w < 3 or h < 3:
            continue
        if w > max_side or h > max_side:
            cw = min(w, max_side)
            ch = min(h, max_side)
            left = (w - cw) // 2
            top = (h - ch) // 2
            img = img.crop((left, top, left + cw, top + ch))
        arr = np.asarray(img, dtype=np.float64)
        if arr.shape[0] < 3 or arr.shape[1] < 3:
            continue
        luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        # 3x3 Immerkaer kernel [[1, -2, 1], [-2, 4, -2], [1, -2, 1]] (L2 norm = 6).
        resp = (
            luma[:-2, :-2]
            - 2.0 * luma[:-2, 1:-1]
            + luma[:-2, 2:]
            - 2.0 * luma[1:-1, :-2]
            + 4.0 * luma[1:-1, 1:-1]
            - 2.0 * luma[1:-1, 2:]
            + luma[2:, :-2]
            - 2.0 * luma[2:, 1:-1]
            + luma[2:, 2:]
        )
        mad = float(np.median(np.abs(resp)))
        if math.isfinite(mad):
            sigmas.append(mad / _IMMERKAER_MAD_SCALE)
    if not sigmas:
        return 0.0
    return max(0.0, float(np.median(sigmas)))


def match_sensor_grain_strength(
    ai_frames: Sequence[np.ndarray],
    live_action_frames: Sequence[np.ndarray],
    *,
    max_grain_strength: float = _DEFAULT_MAX_GRAIN_STRENGTH,
) -> float:
    """Compute FFmpeg ``noise=alls=...`` strength needed to match live-action sensor grain."""
    if isinstance(max_grain_strength, bool):
        raise ValueError("max_grain_strength must be a number, not a boolean.")
    max_g = float(max_grain_strength)
    if not math.isfinite(max_g) or max_g < 0.0:
        raise ValueError(
            f"max_grain_strength must be finite and non-negative, got {max_grain_strength!r}."
        )
    if max_g <= 0.0 or not ai_frames or not live_action_frames:
        return 0.0
    ai_sigma = estimate_sensor_grain_sigma(ai_frames)
    live_sigma = estimate_sensor_grain_sigma(live_action_frames)
    grain_delta = live_sigma - ai_sigma
    if grain_delta >= _MIN_GRAIN_DELTA:
        return round(min(max_g, grain_delta), 2)
    return 0.0


def fit_live_action_color_and_grain_match(
    ai_frames: Sequence[np.ndarray],
    live_action_frames: Sequence[np.ndarray],
    *,
    regularization: float = _DEFAULT_RIDGE_LAMBDA,
    max_matrix_deviation: float = 0.25,
    max_bias: float = 0.15,
    black_floor_weight: float = 0.65,
    max_black_floor_shift: float = 0.08,
    max_grain_strength: float = _DEFAULT_MAX_GRAIN_STRENGTH,
) -> LiveActionColorMatch:
    """Fit a non-destructive color, black-floor, and grain transform from AI clips to camera clips.

    Leaves the live-action camera footage untouched and adapts adjacent AI cutaways to match the
    camera clip's exposure, white balance, shadow black floor, and subtle sensor grain.
    """
    for param_name, param_val in (
        ("black_floor_weight", black_floor_weight),
        ("max_black_floor_shift", max_black_floor_shift),
        ("max_grain_strength", max_grain_strength),
    ):
        if isinstance(param_val, bool):
            raise ValueError(f"{param_name} must be a number, not a boolean.")
        val = float(param_val)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{param_name} must be finite and non-negative, got {param_val!r}.")

    if not ai_frames or not live_action_frames:
        return LiveActionColorMatch.identity()

    base_affine = fit_optimal_transport_color_match(
        ai_frames,
        live_action_frames,
        regularization=regularization,
        max_matrix_deviation=max_matrix_deviation,
        max_bias=max_bias,
    )

    # Align the 2nd-percentile shadow black floor while anchoring highlights at the 98th percentile.
    src_pixels = np.concatenate([_downscale_rgb(f).reshape(-1, 3) for f in ai_frames], axis=0)
    tgt_pixels = np.concatenate(
        [_downscale_rgb(f).reshape(-1, 3) for f in live_action_frames], axis=0
    )
    final_affine = base_affine
    if src_pixels.shape[0] >= 16 and tgt_pixels.shape[0] >= 16 and black_floor_weight > 0.0:
        mapped_src = np.clip(
            src_pixels @ base_affine.matrix.T + base_affine.bias[None, :], 0.0, 1.0
        )
        lo_src = np.percentile(mapped_src, 2.0, axis=0)
        lo_tgt = np.percentile(tgt_pixels, 2.0, axis=0)
        hi_tgt = np.maximum(0.5, np.percentile(tgt_pixels, 98.0, axis=0))
        weight = min(1.0, float(black_floor_weight))
        delta_lo = np.clip(
            (lo_tgt - lo_src) * weight,
            -float(max_black_floor_shift),
            float(max_black_floor_shift),
        )
        scale = np.clip(1.0 - (delta_lo / hi_tgt), 0.75, 1.25)
        combined_matrix = np.diag(scale) @ base_affine.matrix
        combined_bias = scale * base_affine.bias + delta_lo
        identity = np.eye(3, dtype=np.float64)
        clamped_matrix = identity + np.clip(
            combined_matrix - identity, -max_matrix_deviation, max_matrix_deviation
        )
        clamped_bias = np.clip(combined_bias, -max_bias, max_bias)
        if np.all(np.isfinite(clamped_matrix)) and np.all(np.isfinite(clamped_bias)):
            final_affine = ColorAffine(matrix=clamped_matrix, bias=clamped_bias)

    grain_strength = match_sensor_grain_strength(
        ai_frames,
        live_action_frames,
        max_grain_strength=max_grain_strength,
    )

    return LiveActionColorMatch(affine=final_affine, grain_strength=grain_strength)
