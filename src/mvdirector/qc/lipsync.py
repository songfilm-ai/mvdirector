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
from pathlib import Path
from typing import Any, Literal, Protocol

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
            if ch == "b" and (
                (i == n - 1 and i > 0 and token[i - 1] == "m")
                or (
                    i + 1 < n
                    and token[i + 1] == "t"
                    and (i + 2 == n or any(s in token for s in ("debt", "doubt", "subtl")))
                )
            ):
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
    if not isinstance(word, str) or s_raw is None or e_raw is None:
        return None
    if isinstance(s_raw, bool) or isinstance(e_raw, bool):
        return None
    try:
        start, end = float(s_raw), float(e_raw)
    except (TypeError, ValueError):
        return None
    text = " ".join(word.split()).strip()
    ok = bool(text) and math.isfinite(start) and math.isfinite(end) and start >= 0.0
    return (text, start, max(start, end)) if ok else None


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
    cands: list[PhonemeAnchor] = []
    for item in words:
        parsed = _parse_word_item(item)
        if not parsed:
            continue
        word, ws, we = parsed
        if we < start_s or (end_s is not None and ws > end_s):
            continue
        tok, hits = _phoneme_positions(word)
        if not hits:
            continue
        dur, n = max(0.0, we - ws), max(1, len(tok))
        for idx, sym, kind in hits:
            t = ws + (0.05 if idx == 0 else min(0.92, idx / n)) * dur
            if t < start_s - 1e-6 or (end_s is not None and t > end_s + 1e-6):
                continue
            c = max(start_s, min(end_s, t) if end_s is not None else t)
            rel = round(max(0.0, c - start_s), 3)
            cands.append(PhonemeAnchor(round(c, 3), rel, sym, kind, word[:48]))
    cands.sort(key=lambda a: (a.time, a.phoneme))
    out: list[PhonemeAnchor] = []
    for a in cands:
        if not out or abs(a.time - out[-1].time) >= spacing:
            out.append(a)
            if len(out) >= limit:
                break
    return out


@dataclass(frozen=True)
class TailQualityAssessment:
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
    n = min(len(mouth), len(envelope))
    if n < 6 or isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0.0:
        return None
    m_arr = np.asarray(mouth[:n], dtype=np.float64)
    e_arr = np.asarray(envelope[:n], dtype=np.float64)
    fin = np.isfinite(e_arr)
    if not fin.any():
        return None
    ev = e_arr[fin]
    peak = float(ev.max())
    if peak < 0.01:
        return None
    p95 = float(np.percentile(ev, 95))
    active = np.flatnonzero(fin & (e_arr >= max(0.01, (p95 if p95 > 0.0 else peak) * 0.12)))
    if active.size == 0:
        return None
    core_end = min(n, int(active[-1]) + 1)
    v_end, dur = core_end / fps, n / fps
    tail_s = max(0.0, dur - v_end)
    if v_end < min_vocal_core_seconds or tail_s < min_tail_seconds:
        return None
    cc = measure_sync(m_arr[:core_end], e_arr[:core_end], max_lag_frames, smooth_width=smooth_width)
    c_val, pad = cc.correlation, 0.12
    t0 = min(n - 1, core_end + max(1, int(round(pad * fps))))
    vt = m_arr[t0:][np.isfinite(m_arr[t0:])]
    if vt.size < 3:
        return TailQualityAssessment(round(v_end, 3), round(tail_s, 3), round(c_val, 4), 0.0)
    vc = m_arr[:core_end][np.isfinite(m_arr[:core_end])]
    base = float(np.percentile(vc, 15)) if vc.size >= 4 else 0.015
    ex = max(0.0, float(np.mean(vt)) - base)
    half = max(1, vt.size // 2)
    ramp = max(0.0, float(np.mean(vt[half:]) - np.mean(vt[:half])))
    std = float(np.std(vt))
    drift = max(ex, ramp, std)
    broken = float(np.percentile(vt, 85)) >= 0.065 or max(ex, ramp) >= 0.032 or std >= 0.022
    rec, reason = None, ""
    if c_val >= min_core_correlation and broken:
        cut = min(dur - 0.15, v_end + pad)
        if cut >= min_vocal_core_seconds and (dur - cut) >= 0.25:
            rec = round(cut, 3)
            reason = f"strong vocal core (r={c_val:.2f}) with post-lyric tail drift ({drift:.3f})"
    v_r, t_r, c_r, d_r = round(v_end, 3), round(tail_s, 3), round(c_val, 4), round(drift, 4)
    return TailQualityAssessment(v_r, t_r, c_r, d_r, rec, reason)


def extract_mouth_box_from_qc(qc: Any) -> list[float] | None:
    """Extract normalized ``[x, y, w, h]`` mouth bounding box from a QC report or dict."""
    checks = qc.get("checks") if isinstance(qc, Mapping) else getattr(qc, "checks", None)
    if not isinstance(checks, Sequence):
        return None
    for chk in checks:
        name = chk.get("name") if isinstance(chk, Mapping) else getattr(chk, "name", None)
        m = chk.get("metrics") if isinstance(chk, Mapping) else getattr(chk, "metrics", None)
        if name != "lipsync" or not isinstance(m, Mapping):
            continue
        vals: list[float] = []
        for k in ("mouth_box_x", "mouth_box_y", "mouth_box_w", "mouth_box_h"):
            v = m.get(k)
            if v is None or isinstance(v, bool):
                break
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                break
        if len(vals) == 4 and all(math.isfinite(v) for v in vals) and vals[2] > 0 and vals[3] > 0:
            cx, cy = max(0.0, min(1.0, vals[0])), max(0.0, min(1.0, vals[1]))
            return [
                round(cx, 4),
                round(cy, 4),
                round(max(0.01, min(1.0 - cx, vals[2])), 4),
                round(max(0.01, min(1.0 - cy, vals[3])), 4),
            ]  # noqa: E501
    return None
