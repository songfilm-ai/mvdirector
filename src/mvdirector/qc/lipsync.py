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
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol

import numpy as np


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


PhonemeSymbol = Literal["M", "B", "P", "W"]
PhonemeKind = Literal["bilabial_closure", "lip_rounding"]

_BILABIAL_MAP: dict[str, PhonemeSymbol] = {"m": "M", "b": "B", "p": "P"}
_SILENT_W_WORDS = frozenset({"who", "whom", "whose", "whoever", "whomever", "whole", "wholly"})
_SILENT_P_PREFIXES = ("ps", "pn", "pt")


@dataclass(frozen=True)
class PhonemeAnchor:
    """Decisive visual lip-sync checkpoint (bilabial M/B/P closure or W lip-rounding)."""

    time: float
    relative_time: float
    phoneme: PhonemeSymbol
    kind: PhonemeKind
    word: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _phoneme_positions(raw_word: str) -> tuple[str, list[tuple[int, PhonemeSymbol, PhonemeKind]]]:
    token = "".join(
        ch.lower()
        for ch in unicodedata.normalize("NFKD", raw_word)
        if unicodedata.category(ch) != "Mn" and ch.isascii() and ch.isalpha()
    )
    n = len(token)
    hits: list[tuple[int, PhonemeSymbol, PhonemeKind]] = []
    for i, ch in enumerate(token):
        if i > 0 and token[i - 1] == ch:
            continue
        if ch in _BILABIAL_MAP:
            if ch == "p" and (
                (i + 1 < n and token[i + 1] == "h")
                or (i == 0 and token.startswith(_SILENT_P_PREFIXES))
            ):
                continue
            if ch == "b" and i == n - 1 and i > 0 and token[i - 1] == "m":
                continue
            hits.append((i, _BILABIAL_MAP[ch], "bilabial_closure"))
        elif ch == "w" and not (
            (i == 0 and n >= 2 and token[1] == "r")
            or (i == 0 and token in _SILENT_W_WORDS)
            or (i > 0 and token[i - 1] in "aeou")
        ):
            hits.append((i, "W", "lip_rounding"))
    return token, hits


def _parse_word_item(item: Any) -> tuple[str, float, float] | None:
    get = item.get if isinstance(item, Mapping) else lambda k: getattr(item, k, None)
    word = get("word") if get("word") is not None else get("text")
    s_raw, e_raw = get("start"), get("end")
    if (
        not isinstance(word, str)
        or s_raw is None
        or e_raw is None
        or isinstance(s_raw, bool)
        or isinstance(e_raw, bool)
    ):
        return None
    try:
        start, end = float(s_raw), float(e_raw)
    except (TypeError, ValueError):
        return None
    text = " ".join(word.split()).strip()
    if not (text and math.isfinite(start) and math.isfinite(end) and start >= 0.0):
        return None
    return text, start, max(start, end)


def extract_bilabial_phoneme_anchors(
    words: Sequence[Any],
    *,
    shot_start: float = 0.0,
    shot_end: float | None = None,
    min_spacing_seconds: float = 0.06,
    max_anchors: int = 32,
) -> list[PhonemeAnchor]:
    """Extract decisive M/B/P bilabial-closure and W lip-rounding timestamps from aligned words."""
    if isinstance(shot_start, bool) or not math.isfinite(shot_start) or not words:
        return []
    start_s = max(0.0, float(shot_start))
    end_s: float | None = None
    if shot_end is not None:
        if isinstance(shot_end, bool) or not math.isfinite(shot_end) or float(shot_end) <= start_s:
            return []
        end_s = float(shot_end)
    limit = max(0, int(max_anchors)) if not isinstance(max_anchors, bool) else 0
    if limit == 0:
        return []
    sp_ok = not isinstance(min_spacing_seconds, bool) and math.isfinite(min_spacing_seconds)
    spacing = max(0.0, float(min_spacing_seconds)) if sp_ok else 0.06

    candidates: list[PhonemeAnchor] = []
    for item in words:
        parsed = _parse_word_item(item)
        if parsed is None:
            continue
        display_word, w_start, w_end = parsed
        if w_end < start_s or (end_s is not None and w_start > end_s):
            continue
        token, hits = _phoneme_positions(display_word)
        if not hits:
            continue
        w_dur, t_len = max(0.0, w_end - w_start), max(1, len(token))
        for idx, sym, kind in hits:
            t_abs = w_start + (0.05 if idx == 0 else min(0.92, idx / t_len)) * w_dur
            if t_abs < start_s - 1e-6 or (end_s is not None and t_abs > end_s + 1e-6):
                continue
            c = max(start_s, min(end_s, t_abs) if end_s is not None else t_abs)
            candidates.append(
                PhonemeAnchor(
                    round(c, 3), round(max(0.0, c - start_s), 3), sym, kind, display_word[:48]
                )
            )

    candidates.sort(key=lambda a: (a.time, a.phoneme))
    out: list[PhonemeAnchor] = []
    for a in candidates:
        if not out or abs(a.time - out[-1].time) >= spacing:
            out.append(a)
            if len(out) >= limit:
                break
    return out


@dataclass(frozen=True)
class TailQualityAssessment:
    """Windowed active-vocal core vs. post-vocal tail quality measurement for lip-sync shots."""

    vocal_end_seconds: float
    tail_duration_seconds: float
    vocal_core_correlation: float
    tail_mouth_drift: float
    tail_cutaway_recommended_at_seconds: float | None = None
    reason: str = ""


def assess_lipsync_tail_quality(
    mouth: np.ndarray,
    envelope: np.ndarray,
    fps: float,
    *,
    max_lag_frames: int = 6,
    smooth_width: int = 3,
    min_core_correlation: float = 0.40,
    min_vocal_core_seconds: float = 0.9,
    min_tail_seconds: float = 0.45,
) -> TailQualityAssessment | None:
    """Detect trailing post-vocal break-of-character on takes whose sung vocal core is strong."""
    length = min(len(mouth), len(envelope))
    if length < 6 or isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0.0:
        return None
    mouth_arr = np.asarray(mouth[:length], dtype=np.float64)
    env_arr = np.asarray(envelope[:length], dtype=np.float64)
    finite_env = np.isfinite(env_arr)
    if not finite_env.any():
        return None
    env_vals = env_arr[finite_env]
    peak = float(env_vals.max())
    if peak < 0.01:
        return None
    p95 = float(np.percentile(env_vals, 95))
    thresh = max(0.01, (p95 if p95 > 0.0 else peak) * 0.12)
    active = np.flatnonzero(finite_env & (env_arr >= thresh))
    if active.size == 0:
        return None

    last_active = int(active[-1])
    vocal_end_s, clip_dur_s = (last_active + 1) / fps, length / fps
    tail_dur_s = max(0.0, clip_dur_s - vocal_end_s)
    if vocal_end_s < min_vocal_core_seconds or tail_dur_s < min_tail_seconds:
        return None

    core_end = min(length, last_active + 1)
    core_corr = measure_sync(
        mouth_arr[:core_end], env_arr[:core_end], max_lag_frames, smooth_width=smooth_width
    ).correlation
    pad_s = 0.12
    tail_start = min(length - 1, core_end + max(1, int(round(pad_s * fps))))
    valid_tail = mouth_arr[tail_start:][np.isfinite(mouth_arr[tail_start:])]
    if valid_tail.size < 3:
        return TailQualityAssessment(
            round(vocal_end_s, 3), round(tail_dur_s, 3), round(core_corr, 4), 0.0
        )

    valid_core = mouth_arr[:core_end][np.isfinite(mouth_arr[:core_end])]
    closed_base = float(np.percentile(valid_core, 15)) if valid_core.size >= 4 else 0.015
    tail_excess = max(0.0, float(np.mean(valid_tail)) - closed_base)
    half = max(1, valid_tail.size // 2)
    tail_ramp = max(0.0, float(np.mean(valid_tail[half:]) - np.mean(valid_tail[:half])))
    tail_std = float(np.std(valid_tail))
    drift = max(tail_excess, tail_ramp, tail_std)
    tail_broken = (
        float(np.percentile(valid_tail, 85)) >= 0.065
        or max(tail_excess, tail_ramp) >= 0.032
        or tail_std >= 0.022
    )
    rec_at: float | None = None
    reason = ""
    if core_corr >= min_core_correlation and tail_broken:
        cut_s = min(clip_dur_s - 0.15, vocal_end_s + pad_s)
        if cut_s >= min_vocal_core_seconds and (clip_dur_s - cut_s) >= 0.25:
            rec_at = round(cut_s, 3)
            reason = (
                f"strong vocal core (r={core_corr:.2f}) with post-lyric tail drift ({drift:.3f})"
            )
    return TailQualityAssessment(
        round(vocal_end_s, 3),
        round(tail_dur_s, 3),
        round(core_corr, 4),
        round(drift, 4),
        rec_at,
        reason,
    )


def extract_mouth_box_from_qc(qc: Any) -> list[float] | None:
    """Extract normalized ``[x, y, w, h]`` mouth bounding box from a QC report or dict."""
    checks = qc.get("checks") if isinstance(qc, Mapping) else getattr(qc, "checks", None)
    if not isinstance(checks, Sequence):
        return None
    for chk in checks:
        name = chk.get("name") if isinstance(chk, Mapping) else getattr(chk, "name", None)
        metrics = chk.get("metrics") if isinstance(chk, Mapping) else getattr(chk, "metrics", None)
        if name != "lipsync" or not isinstance(metrics, Mapping):
            continue
        raw = [metrics.get(k) for k in ("mouth_box_x", "mouth_box_y", "mouth_box_w", "mouth_box_h")]
        vals: list[float] = []
        for v in raw:
            if v is None or isinstance(v, bool):
                break
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                break
        if len(vals) != 4:
            continue
        x, y, w, h = vals
        if all(math.isfinite(v) for v in (x, y, w, h)) and w > 0.0 and h > 0.0:
            cx, cy = max(0.0, min(1.0, x)), max(0.0, min(1.0, y))
            return [
                round(cx, 4),
                round(cy, 4),
                round(max(0.01, min(1.0 - cx, w)), 4),
                round(max(0.01, min(1.0 - cy, h)), 4),
            ]
    return None
