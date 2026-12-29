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
    confidence: float | None = None  # optional peak-vs-median sharpness
    face_box: tuple[float, float, float, float] | None = None  # median normalized (x, y, w, h)
    face_center_x: float | None = None  # median normalized horizontal face center in [0, 1]
    face_height_fraction: float | None = None  # median face height / frame height in [0, 1]


@dataclass(frozen=True)
class VocalMouthActivity:
    """Mouth-openness dispersion statistics across active vocal frames for one tracked face."""

    std: float
    delta: float
    p95: float
    valid_frames: int
    active_frames: int
    presence: float


def measure_vocal_mouth_activity(
    mouth_series: np.ndarray,
    envelope: np.ndarray,
    *,
    floor: float = 0.01,
    relative_ratio: float = 0.12,
) -> VocalMouthActivity | None:
    """Measure mouth-openness variance/excursion across the contiguous active vocal span."""
    n = min(len(mouth_series), len(envelope))
    if n <= 0:
        return None
    env_slice = np.asarray(envelope[:n], dtype=np.float64)
    resolved = _active_vocal_threshold(env_slice, floor, relative_ratio)
    if resolved is None:
        return None
    finite_env, threshold = resolved
    vocal_mask = finite_env & (env_slice >= threshold)
    active_idx = np.flatnonzero(vocal_mask)
    active_frames = int(active_idx.size)
    if active_frames <= 0:
        return None
    mouth_slice = np.asarray(mouth_series[:n], dtype=np.float64)
    active_mouth = mouth_slice[vocal_mask]
    active_valid = active_mouth[np.isfinite(active_mouth) & (active_mouth >= 0.0)]
    if active_valid.size == 0:
        return None
    # Span from first vocal onset through final release so interior breath pauses register cleanly
    # without letting long silent intros or post-vocal tails mask closed-mouth singing.
    span_mouth = mouth_slice[max(0, int(active_idx[0]) - 3) : min(n, int(active_idx[-1]) + 4)]
    valid = span_mouth[np.isfinite(span_mouth) & (span_mouth >= 0.0)]
    if valid.size == 0:
        return None
    std = float(np.std(valid))
    p95, p10 = float(np.percentile(valid, 95)), float(np.percentile(valid, 10))
    delta, presence = max(0.0, p95 - p10), float(active_valid.size) / float(active_frames)
    if not all(math.isfinite(v) for v in (std, p95, delta, presence)):
        return None
    return VocalMouthActivity(
        round(std, 4),
        round(delta, 4),
        round(p95, 4),
        int(active_valid.size),
        active_frames,
        round(presence, 4),
    )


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
