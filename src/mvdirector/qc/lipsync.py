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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf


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


def _active_vocal_threshold(
    envelope: np.ndarray, floor: float, relative_ratio: float
) -> tuple[np.ndarray, float] | None:
    """Return ``(finite_mask, threshold)`` or ``None`` if ``envelope`` has no audible vocals."""
    if envelope.size == 0:
        return None
    finite = np.isfinite(envelope)
    if not finite.any():
        return None
    values = envelope[finite]
    peak = float(values.max())
    if peak < float(floor):
        return None
    p95 = float(np.percentile(values, 95))
    return finite, max(float(floor), (p95 if p95 > 0.0 else peak) * float(relative_ratio))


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
    resolved = _active_vocal_threshold(envelope, floor, relative_ratio)
    if resolved is None:
        return 0.0
    finite, threshold = resolved
    return float(np.count_nonzero(envelope[finite] >= threshold) / envelope.size)


_MAX_LEADING_SILENCE_INSPECT_SECONDS = 60.0


def leading_silence_seconds(
    audio_slice: Path,
    *,
    frame_hz: float = 100.0,
    floor: float = 0.01,
    relative_ratio: float = 0.12,
) -> float | None:
    """Measure leading silence (seconds) before first active vocal frame in ``audio_slice``."""
    if "\x00" in str(audio_slice) or not audio_slice.is_file():
        return None
    if any(isinstance(v, bool) or not math.isfinite(v) for v in (frame_hz, floor, relative_ratio)):
        return None
    if frame_hz <= 0.0 or floor <= 0.0 or relative_ratio < 0.0:
        return None
    try:
        info = sf.info(str(audio_slice))
        sr = int(info.samplerate)
        max_frames = (
            min(int(info.frames), int(round(_MAX_LEADING_SILENCE_INSPECT_SECONDS * sr)))
            if sr > 0 and info.frames > 0
            else 0
        )
        if max_frames <= 0:
            return None
        samples, read_sr = sf.read(
            str(audio_slice), frames=max_frames, dtype="float64", always_2d=True
        )
    except (sf.LibsndfileError, OSError, RuntimeError, ValueError):
        return None
    if samples.size == 0 or read_sr <= 0:
        return None
    mono = np.nan_to_num(samples.mean(axis=1), nan=0.0, posinf=0.0, neginf=0.0)
    duration = mono.size / float(read_sr)
    env = envelope_at_fps(mono, int(read_sr), frame_hz, max(1, int(math.ceil(duration * frame_hz))))
    resolved = _active_vocal_threshold(env, floor, relative_ratio)
    if resolved is None:
        return round(duration, 3)
    finite, threshold = resolved
    active_idx = np.flatnonzero(finite & (env >= threshold))
    return round(duration, 3) if active_idx.size == 0 else round(float(active_idx[0]) / frame_hz, 3)
