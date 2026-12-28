# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Lip-sync measurement: does the mouth open when the voice is loud?

Singing has a strong, simple cue: mouth opening tracks vocal loudness. Correlating
the two series gives an objective score with no trained sync model. The math here
is pure numpy; face tracking is supplied by a MouthTracker.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

# Numeric source indicators stored in CheckResult.metrics["sync_delay_source"].
SYNC_DELAY_SOURCE_NONE: float = 0.0
SYNC_DELAY_SOURCE_NEURAL: float = 1.0
SYNC_DELAY_SOURCE_AUDIO_XCORR: float = 2.0

# Built-in confidence & sharpness gates for embedded-audio cross-correlation alignment.
DEFAULT_AUDIO_XCORR_MIN_CONFIDENCE: float = 0.50
_AUDIO_XCORR_MIN_SECONDS: float = 0.35
_AUDIO_XCORR_RMS_FLOOR: float = 1e-4
_AUDIO_XCORR_PEAK_FLOOR: float = 1e-3
_AUDIO_XCORR_MIN_PSR: float = 2.2
_AUDIO_XCORR_MIN_DECOY_RATIO: float = 2.0
_AUDIO_XCORR_MIN_Z_SCORE: float = 8.0
_AUDIO_XCORR_MIN_ENV_CORR: float = 0.55
_AUDIO_XCORR_MIN_ENV_MARGIN: float = 0.30
_AUDIO_XCORR_ENV_STD_FLOOR: float = 0.05
_AUDIO_XCORR_DECOY_SHIFTS: tuple[float, ...] = (0.73, 1.37)


@dataclass(frozen=True)
class AudioXcorrMeasurement:
    """Result of embedded-audio vs. reference-vocal cross-correlation lag estimation."""

    lag_seconds: float  # positive: clip audio plays after reference vocal (seek clip forward)
    confidence: float  # 0-1 normalized peak sharpness / decoy-adjusted confidence
    accepted: bool  # True only when peak clears sharpness, SNR, and decoy-margin gates
    peak_ratio: float = 0.0  # effective peak-to-sidelobe / peak-to-decoy ratio or envelope margin
    method: str = "none"  # "gcc_phat" | "envelope" | "none"


def is_trusted_sync_delay_metrics(metrics: Mapping[str, float]) -> bool:
    """True when ``lipsync`` check metrics represent a co-articulation-safe delay source.

    Raw visual mouth-opening vs. vocal-RMS lag has a systematic anticipatory co-articulation bias
    and must never drive automatic ``sync_delay_compensation``. Only embedded-audio waveform
    cross-correlation or a neural audio-visual sync scorer may drive playback offset compensation.
    """
    if "sync_delay_source" in metrics:
        raw_src = metrics["sync_delay_source"]
        if isinstance(raw_src, bool) or not isinstance(raw_src, (int, float)):
            return False
        val = float(raw_src)
        return math.isfinite(val) and val >= 0.5
    # Legacy manifests written before sync_delay_source existed: neural sync scorers record
    # sync_confidence and audio xcorr records audio_xcorr_confidence, whereas raw mouth-vs-RMS
    # tracking records only lag_seconds without either confidence metric.
    has_legacy_conf = False
    for key in ("audio_xcorr_confidence", "sync_confidence"):
        if key not in metrics:
            continue
        has_legacy_conf = True
        raw_conf = metrics[key]
        if (
            not isinstance(raw_conf, bool)
            and isinstance(raw_conf, (int, float))
            and math.isfinite(float(raw_conf))
            and float(raw_conf) > 0.0
        ):
            return True
    if has_legacy_conf:
        return False
    return "lag_seconds" not in metrics


@dataclass(frozen=True)
class SyncMeasurement:
    correlation: float
    lag_frames: int  # positive: the mouth moves after the audio
    face_presence: float  # share of frames where a face was tracked
    eval_fps: float | None = None  # fps used to interpret lag_frames (defaults to clip fps)
    confidence: float | None = None  # optional peak-vs-median sharpness (SyncNet)


class LipSyncScorer(Protocol):
    """End-to-end audio-visual lip-sync scorer (e.g. StableSyncNet)."""

    def score(
        self,
        frames: list[np.ndarray],
        fps: float,
        samples: np.ndarray,
        sample_rate: int,
        max_lag_seconds: float,
        max_faces: int = 1,
    ) -> SyncMeasurement:
        """Score audio-visual lip synchronization for ``frames`` against ``samples``."""


def envelope_at_fps(samples: np.ndarray, sample_rate: int, fps: float, n_frames: int) -> np.ndarray:
    """Vocal loudness (RMS) over each video frame's time window."""
    if n_frames <= 0 or fps <= 0 or sample_rate <= 0:
        return np.zeros(max(0, n_frames))
    edges = np.round(np.arange(n_frames + 1) * sample_rate / fps).astype(int)
    envelope = np.zeros(n_frames)
    for index in range(n_frames):
        window = samples[edges[index] : edges[index + 1]]
        if window.size:
            envelope[index] = float(np.sqrt(np.mean(window.astype(np.float64) ** 2)))
    return envelope


def fill_gaps(series: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN values; an all-NaN series becomes zeros."""
    valid = ~np.isnan(series)
    if not valid.any():
        return np.zeros_like(series)
    positions = np.arange(len(series))
    return np.interp(positions, positions[valid], series[valid])


def smooth(series: np.ndarray, width: int = 3) -> np.ndarray:
    """Moving average. Edges are padded with their own value so no false dip appears."""
    if len(series) < width:
        return series
    padded = np.pad(series, width // 2, mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or len(a) != len(b) or a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    corr = float(np.corrcoef(a, b)[0, 1])
    return corr if np.isfinite(corr) else 0.0


def measure_sync(
    mouth: np.ndarray,
    envelope: np.ndarray,
    max_lag_frames: int,
    *,
    smooth_width: int = 3,
) -> SyncMeasurement:
    """Best correlation between mouth opening and loudness within ``±max_lag_frames``."""
    length = min(len(mouth), len(envelope))
    mouth, envelope = mouth[:length], envelope[:length]
    presence = float(np.mean(~np.isnan(mouth))) if length else 0.0
    filled_mouth = fill_gaps(mouth)
    width = max(1, int(smooth_width))
    if width > 1:
        mouth_series, envelope_series = smooth(filled_mouth, width), smooth(envelope, width)
    else:
        mouth_series, envelope_series = filled_mouth, envelope

    effective_lag = min(max(0, max_lag_frames), max(0, length - 3))
    best_correlation, best_lag = -1.0, 0
    for lag in range(-effective_lag, effective_lag + 1):
        if lag >= 0:
            a, b = mouth_series[lag:], envelope_series[: length - lag]
        else:
            a, b = mouth_series[: length + lag], envelope_series[-lag:]
        correlation = _pearson(a, b)
        if correlation > best_correlation:
            best_correlation, best_lag = correlation, lag
    return SyncMeasurement(
        correlation=max(0.0, best_correlation), lag_frames=best_lag, face_presence=presence
    )


def adaptive_lipsync_params(
    base_max_lag_seconds: float,
    *,
    tempo_bpm: float | None = None,
    syllables_per_second: float | None = None,
    base_decoy_shifts: Sequence[float] = (1.0, 1.5, 2.0),
) -> tuple[float, int, tuple[float, ...]]:
    """Adapt lip-sync QC lag window, smoothing width, and decoy shifts to BPM and vocal density.

    - Rapid vocal delivery (>= 3.0 syl/s) narrows the MediaPipe boxcar filter so fast plosives are
      not smeared together and caps ``max_lag_seconds`` below half a syllable period to prevent
      cycle-slipping onto neighboring syllables.
    - When ``tempo_bpm`` is known, circular decoy shifts that land on an integer beat multiple are
      nudged onto the nearest half-beat so rhythmic phrasing does not spuriously match decoy audio.
    """
    max_lag = max(0.0, float(base_max_lag_seconds)) if math.isfinite(base_max_lag_seconds) else 0.0
    syl = (
        float(syllables_per_second)
        if (
            syllables_per_second is not None
            and not isinstance(syllables_per_second, bool)
            and math.isfinite(syllables_per_second)
            and syllables_per_second > 0.0
        )
        else 0.0
    )
    if syl >= 4.5:
        smooth_width = 1
    elif syl >= 3.0:
        smooth_width = 2
    else:
        smooth_width = 3

    if syl >= 3.0 and max_lag > 0.0:
        max_lag = min(max_lag, max(0.08, round(0.5 / syl, 3)))

    bpm = (
        float(tempo_bpm)
        if (
            tempo_bpm is not None
            and not isinstance(tempo_bpm, bool)
            and math.isfinite(tempo_bpm)
            and tempo_bpm > 0.0
        )
        else 0.0
    )
    if bpm <= 0.0:
        return max_lag, smooth_width, tuple(float(s) for s in base_decoy_shifts)

    beat_s = 60.0 / bpm
    adjusted: list[float] = []
    seen: set[float] = set()
    for raw in base_decoy_shifts:
        shift = float(raw)
        if not math.isfinite(shift) or shift <= 0.0:
            continue
        beats_away = shift / beat_s
        nearest_int = round(beats_away)
        if abs(beats_away - nearest_int) < 0.18:
            # Move to an adjacent half-beat (prefer moving slightly smaller if clear & unused).
            candidate_hi = (nearest_int + 0.5) * beat_s
            candidate_lo = (nearest_int - 0.5) * beat_s
            if candidate_lo > max_lag + 0.1 and round(candidate_lo, 3) not in seen:
                shift = candidate_lo
            else:
                shift = candidate_hi
        rounded = round(shift, 3)
        if rounded > 0.0 and rounded not in seen:
            seen.add(rounded)
            adjusted.append(rounded)
    return max_lag, smooth_width, tuple(adjusted)


def is_silent(envelope: np.ndarray, floor: float = 1e-4) -> bool:
    """True when there is no vocal to sync against."""
    return envelope.size == 0 or float(envelope.max()) < floor


def active_vocal_ratio(
    envelope: np.ndarray,
    *,
    floor: float = 0.01,
    relative_ratio: float = 0.12,
) -> float:
    """Fraction of frames carrying active vocal energy above ``max(floor, ref_peak * ratio)``.

    Uses an absolute stem-bleed floor (``0.01``, -40 dBFS) paired with ``relative_ratio`` against
    the 95th-percentile frame energy (``ref_peak``) so low uniform instrumental stem bleed does not
    register as 100% active singing, while a single belted peak does not mask soft sung phrases.
    """
    if envelope.size == 0:
        return 0.0
    # Non-finite frames (a corrupt decode) count as inactive; they must not poison the peak and
    # turn a well-sung slice into "sparse vocal", which would skip lip-sync QC entirely.
    finite = np.isfinite(envelope)
    if not finite.any():
        return 0.0
    values = envelope[finite]
    peak = float(values.max())
    if peak < float(floor):
        return 0.0
    p95 = float(np.percentile(values, 95))
    ref_peak = p95 if p95 > 0.0 else peak
    threshold = max(float(floor), ref_peak * float(relative_ratio))
    return float(np.count_nonzero(values >= threshold) / envelope.size)


def _as_finite_mono(raw: np.ndarray) -> np.ndarray | None:
    """Coerce audio to 1D float64, rejecting empty, >2D, or mostly non-finite inputs."""
    arr = np.asarray(raw, dtype=np.float64)
    if arr.size == 0 or arr.ndim not in (1, 2):
        return None
    if arr.ndim == 2:
        if arr.shape[1] == 0:
            return None
        arr = arr.mean(axis=1)
    finite = np.isfinite(arr)
    if not finite.any() or float(np.mean(finite)) < 0.95:
        return None
    return arr if finite.all() else np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _tukey_window(length: int, alpha: float) -> np.ndarray:
    """Cosine-tapered window suppressing boundary-step artifacts in FFT cross-correlation."""
    if length <= 1 or alpha <= 0.0:
        return np.ones(length, dtype=np.float64)
    if alpha >= 1.0:
        return np.hanning(length)
    win = np.ones(length, dtype=np.float64)
    edge = int(round(alpha * (length - 1) / 2.0))
    if edge > 0:
        taper = 0.5 * (1.0 - np.cos(np.pi * np.arange(edge, dtype=np.float64) / edge))
        win[:edge], win[-edge:] = taper, taper[::-1]
    return win


def _parabolic_offset(curve: np.ndarray, peak_idx: int) -> float:
    """Sub-sample parabolic peak refinement clamped to ``[-0.5, +0.5]``."""
    if peak_idx <= 0 or peak_idx >= len(curve) - 1:
        return 0.0
    y0, y1, y2 = float(curve[peak_idx - 1]), float(curve[peak_idx]), float(curve[peak_idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if not math.isfinite(denom) or abs(denom) <= 1e-12:
        return 0.0
    delta = 0.5 * (y0 - y2) / denom
    return delta if (math.isfinite(delta) and abs(delta) <= 0.5) else 0.0


def _gcc_phat_curves(
    clip_sig: np.ndarray, ref_sig: np.ndarray, sample_rate: int, max_lag: int, decoy_max: int
) -> tuple[np.ndarray, np.ndarray]:
    """Vocal-band regularized GCC-PHAT magnitudes across ``±max_lag`` and ``±decoy_max``."""
    x, y = clip_sig - float(np.mean(clip_sig)), ref_sig - float(np.mean(ref_sig))
    taper_s = min(0.05, 0.10 * (min(len(x), len(y)) / sample_rate))
    xw = x * _tukey_window(len(x), min(0.5, 2.0 * taper_s * sample_rate / max(1, len(x))))
    yw = y * _tukey_window(len(y), min(0.5, 2.0 * taper_s * sample_rate / max(1, len(y))))
    n_fft = 1 << max(1, (len(xw) + len(yw) - 2).bit_length())
    cross = np.fft.rfft(xw, n=n_fft) * np.conj(np.fft.rfft(yw, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    band = (freqs >= 80.0) & (freqs <= min(6000.0, 0.45 * sample_rate))
    mag = np.abs(cross)
    reg = max(1e-12, 0.05 * float(np.mean(mag[band]))) if band.any() else 1e-12
    weighted = np.zeros_like(cross)
    weighted[band] = cross[band] / (mag[band] + reg)
    cc = np.fft.irfft(weighted, n=n_fft)
    return (
        np.abs(np.concatenate([cc[n_fft - max_lag :], cc[: max_lag + 1]])),
        np.abs(np.concatenate([cc[n_fft - decoy_max :], cc[: decoy_max + 1]])),
    )


def _vocal_band_envelope(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float]:
    """200 Hz (5 ms hop) log-RMS amplitude envelope of the 150-4000 Hz vocal band."""
    centered = samples - float(np.mean(samples))
    n_fft = 1 << max(1, (len(centered) - 1).bit_length())
    spec = np.fft.rfft(centered, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    spec[(freqs < 150.0) | (freqs > min(4000.0, 0.45 * sample_rate))] = 0.0
    filtered = np.fft.irfft(spec, n=n_fft)[: len(centered)]
    hop = max(1, int(round(sample_rate * 0.005)))
    win = hop * 2
    n_frames = max(0, (len(filtered) - win) // hop + 1)
    if n_frames < 20:
        return np.zeros(0, dtype=np.float64), 0.0
    csum = np.concatenate([[0.0], np.cumsum(filtered**2)])
    starts = np.arange(n_frames) * hop
    rms = np.sqrt(np.maximum(0.0, (csum[starts + win] - csum[starts]) / win))
    p90 = float(np.percentile(rms, 90))
    if not math.isfinite(p90) or p90 < 1e-5:
        return np.zeros(0, dtype=np.float64), 0.0
    env = np.log1p((rms / p90) * 10.0)
    if float(np.std(env)) < _AUDIO_XCORR_ENV_STD_FLOOR:
        return np.zeros(0, dtype=np.float64), 0.0
    return env, sample_rate / hop


def _decoy_shifts_for(duration_s: float, max_lag_seconds: float) -> tuple[float, ...]:
    """Return circular decoy shifts separated from ``±max_lag_seconds`` (empty -> reverse decoy)."""
    shifts = tuple(
        s for s in _AUDIO_XCORR_DECOY_SHIFTS if min(s, duration_s - s) > max_lag_seconds + 0.05
    )
    if shifts:
        return shifts
    return (0.5 * duration_s,) if duration_s > 2.0 * max_lag_seconds + 0.1 else ()


def _envelope_xcorr(
    clip_sig: np.ndarray,
    ref_sig: np.ndarray,
    sample_rate: int,
    max_lag_seconds: float,
    *,
    min_confidence: float,
) -> AudioXcorrMeasurement | None:
    """Envelope normalized cross-correlation fallback for phase-incoherent audio vocoders."""
    ex, env_fs = _vocal_band_envelope(clip_sig, sample_rate)
    ey, _ = _vocal_band_envelope(ref_sig, sample_rate)
    if ex.size < 20 or ey.size < 20 or env_fs <= 0.0:
        return None
    length = min(len(ex), len(ey))
    max_lag = min(int(round(max_lag_seconds * env_fs)), length // 2 - 2)
    if max_lag < 1:
        return None
    scan_max = min(length // 2 - 2, max(max_lag, int(round(2.0 * env_fs))))

    def _lag_curve(a: np.ndarray, b: np.ndarray, limit: int) -> np.ndarray:
        vals = np.zeros(2 * limit + 1, dtype=np.float64)
        for offset, lag in enumerate(range(-limit, limit + 1)):
            u, v = (
                (a[lag:length], b[: length - lag])
                if lag >= 0
                else (a[: length + lag], b[-lag:length])
            )
            u0, v0 = u - float(np.mean(u)), v - float(np.mean(v))
            denom = float(np.linalg.norm(u0) * np.linalg.norm(v0))
            vals[offset] = max(0.0, float(np.dot(u0, v0) / denom)) if denom > 1e-12 else 0.0
        return vals

    ext_curve = _lag_curve(ex, ey, scan_max)
    curve = ext_curve[scan_max - max_lag : scan_max + max_lag + 1]
    peak_idx = int(np.argmax(curve))
    best_corr = float(curve[peak_idx])
    best_lag_f = float(peak_idx - max_lag) + _parabolic_offset(curve, peak_idx)
    outside_left = ext_curve[: scan_max - max_lag]
    outside_right = ext_curve[scan_max + max_lag + 1 :]
    outside_best = max(
        float(np.max(outside_left)) if outside_left.size else 0.0,
        float(np.max(outside_right)) if outside_right.size else 0.0,
    )
    has_higher_outside = outside_best > best_corr + 1e-9

    shifts = _decoy_shifts_for(len(ey) / env_fs, max_lag_seconds)
    decoys = [np.roll(ey, int(round(s * env_fs))) for s in shifts] if shifts else [ey[::-1]]
    decoy_best = max(float(np.max(_lag_curve(ex, d, max_lag))) for d in decoys)
    # Include linear far-sidelobe peaks (>= 0.30s from peak) so strictly rhythmic periodic
    # vocals (e.g. 120-180 BPM) are caught even when clip boundaries reduce circular-roll overlap.
    best_lag_bins = peak_idx - max_lag
    far_mask = np.abs(np.arange(-scan_max, scan_max + 1) - best_lag_bins) >= int(
        round(0.30 * env_fs)
    )
    if far_mask.any():
        decoy_best = max(decoy_best, float(np.max(ext_curve[far_mask])))
    margin = best_corr - decoy_best
    raw_conf = min(1.0, max(0.0, margin / max(1e-6, 1.0 - decoy_best))) if margin > 0.0 else 0.0
    gate_scale = min(1.0, max(0.0, margin) / _AUDIO_XCORR_MIN_ENV_MARGIN) * min(
        1.0, max(0.0, best_corr) / _AUDIO_XCORR_MIN_ENV_CORR
    )
    conf = 0.0 if has_higher_outside else (raw_conf * gate_scale)
    lag_s = max(-max_lag_seconds, min(max_lag_seconds, best_lag_f / env_fs))
    lag_s = 0.0 if abs(lag_s) < 1e-9 else lag_s
    accepted = (
        not has_higher_outside
        and best_corr >= _AUDIO_XCORR_MIN_ENV_CORR
        and margin >= _AUDIO_XCORR_MIN_ENV_MARGIN
        and conf >= min_confidence
    )
    return AudioXcorrMeasurement(
        lag_seconds=lag_s,
        confidence=conf,
        accepted=accepted,
        peak_ratio=max(0.0, margin),
        method="envelope" if accepted else "none",
    )


def measure_audio_xcorr(
    clip_samples: np.ndarray,
    ref_samples: np.ndarray,
    sample_rate: int,
    *,
    max_lag_seconds: float,
    min_confidence: float = DEFAULT_AUDIO_XCORR_MIN_CONFIDENCE,
) -> AudioXcorrMeasurement:
    """Estimate embedded-audio vs. reference-vocal lag via GCC-PHAT with decoy verification.

    Positive ``lag_seconds`` means clip audio plays *after* reference audio (``clip(t + lag) ≈
    ref(t)``); seeking forward by ``+lag_seconds`` at assembly restores 0-lag alignment.
    """
    rejected = AudioXcorrMeasurement(lag_seconds=0.0, confidence=0.0, accepted=False)
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or sample_rate < 1000
        or isinstance(max_lag_seconds, bool)
        or not math.isfinite(max_lag_seconds)
        or max_lag_seconds <= 0.0
    ):
        return rejected
    eff_min_conf = (
        max(0.0, min(1.0, float(min_confidence)))
        if (not isinstance(min_confidence, bool) and math.isfinite(min_confidence))
        else DEFAULT_AUDIO_XCORR_MIN_CONFIDENCE
    )
    x, y = _as_finite_mono(clip_samples), _as_finite_mono(ref_samples)
    if x is None or y is None:
        return rejected

    max_lag = int(round(max_lag_seconds * sample_rate))
    pad = max_lag + int(round(0.05 * sample_rate))
    if len(x) > len(y) + pad:
        x = x[: len(y) + pad]
    elif len(y) > len(x) + pad:
        y = y[: len(x) + pad]

    min_len = min(len(x), len(y))
    if min_len < int(round(_AUDIO_XCORR_MIN_SECONDS * sample_rate)):
        return rejected
    peak_x = float(np.max(np.abs(x)))
    peak_y = float(np.max(np.abs(y)))
    if (
        not (math.isfinite(peak_x) and math.isfinite(peak_y))
        or peak_x < _AUDIO_XCORR_PEAK_FLOOR
        or peak_y < _AUDIO_XCORR_PEAK_FLOOR
    ):
        return rejected
    x = x / peak_x
    y = y / peak_y
    if (
        float(np.sqrt(np.mean(x**2))) * peak_x < _AUDIO_XCORR_RMS_FLOOR
        or float(np.sqrt(np.mean(y**2))) * peak_y < _AUDIO_XCORR_RMS_FLOOR
    ):
        return rejected

    eff_max_lag = min(max_lag, min_len // 2 - 1)
    if eff_max_lag < 1:
        return rejected
    decoy_max = min(
        min_len - 1,
        int(round(2.0 * sample_rate)),
        max(eff_max_lag + int(round(0.05 * sample_rate)), min_len // 2),
    )

    in_win, all_vals = _gcc_phat_curves(x, y, sample_rate, eff_max_lag, decoy_max)
    lags = np.arange(-eff_max_lag, eff_max_lag + 1)
    peak_idx = int(np.argmax(in_win))
    peak_val = float(in_win[peak_idx])
    best_lag = int(lags[peak_idx])
    best_lag_f = float(best_lag) + _parabolic_offset(in_win, peak_idx)

    bg = all_vals[
        np.abs(np.arange(-decoy_max, decoy_max + 1) - best_lag)
        > max(2, int(round(0.02 * sample_rate)))
    ]
    if bg.size == 0 or not math.isfinite(peak_val) or peak_val <= 0.0:
        return rejected
    med = float(np.median(bg))
    sigma = max(1e-12, 1.4826 * float(np.median(np.abs(bg - med))))
    z_score = (peak_val - med) / sigma
    psr = peak_val / max(1e-12, float(np.max(bg)))

    shifts = _decoy_shifts_for(len(y) / sample_rate, max_lag_seconds)
    decoys = [np.roll(y, int(round(s * sample_rate))) for s in shifts] if shifts else [y[::-1]]
    decoy_peak = max(
        float(np.max(_gcc_phat_curves(x, d, sample_rate, eff_max_lag, decoy_max)[0]))
        for d in decoys
    )
    decoy_ratio = peak_val / max(1e-12, decoy_peak)
    eff_ratio = min(psr, decoy_ratio)
    gcc_conf = min(1.0, max(0.0, 1.0 - 1.0 / max(1.0, eff_ratio)))
    gcc_lag_s = max(-max_lag_seconds, min(max_lag_seconds, best_lag_f / sample_rate))
    gcc_lag_s = 0.0 if abs(gcc_lag_s) < 1e-9 else gcc_lag_s

    if (
        psr >= _AUDIO_XCORR_MIN_PSR
        and decoy_ratio >= _AUDIO_XCORR_MIN_DECOY_RATIO
        and z_score >= _AUDIO_XCORR_MIN_Z_SCORE
        and gcc_conf >= eff_min_conf
    ):
        return AudioXcorrMeasurement(
            lag_seconds=gcc_lag_s,
            confidence=gcc_conf,
            accepted=True,
            peak_ratio=eff_ratio,
            method="gcc_phat",
        )

    env_result = _envelope_xcorr(x, y, sample_rate, max_lag_seconds, min_confidence=eff_min_conf)
    if env_result is not None and env_result.accepted:
        return env_result
    env_conf = env_result.confidence if env_result is not None else 0.0
    z_factor = min(1.0, max(0.0, z_score / _AUDIO_XCORR_MIN_Z_SCORE))
    gcc_diag = gcc_conf * z_factor if eff_ratio >= _AUDIO_XCORR_MIN_DECOY_RATIO else 0.0
    if env_result is not None and env_conf > gcc_diag:
        diag_lag, diag_conf = env_result.lag_seconds, env_conf
    else:
        diag_lag, diag_conf = gcc_lag_s, gcc_diag
    diag_conf = min(diag_conf, max(0.0, eff_min_conf - 1e-4)) if eff_min_conf > 0.0 else 0.0
    return AudioXcorrMeasurement(
        lag_seconds=diag_lag,
        confidence=min(1.0, max(0.0, diag_conf)),
        accepted=False,
        peak_ratio=eff_ratio,
        method="none",
    )
