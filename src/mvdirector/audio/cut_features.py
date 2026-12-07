# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Signals for the scored cutting engine: energy curve, drum transients, structure and tail.

The scored cutter (``video.cut_mode: scored``) treats editing as an optimization over candidate
cut points. It needs four time-aligned layers beyond the plain beat grid:

* an energy and tension curve per bar (loudness, onset density and spectral flux, smoothed) and
  its slope, so builds read differently from flat sustains;
* per-beat drum transient strength and snare-likeness, so cuts favor backbeats and hits;
* audio section boundaries from a self-similarity novelty curve, so structure is known even when
  the lyrics carry no section tags;
* the start of the outro's decaying tail, so fading reverb is held rather than sliced.

Everything here is pure signal processing and deterministic for a given input.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import numpy as np

from mvdirector.models import CutFeatures, TimeSpan

log = logging.getLogger(__name__)

_HOP = 512
_MAX_NOVELTY_BEATS = 2000  # self-similarity is O(n^2); 2000 beats is ~16 minutes at 120 BPM
# Local grid fit (onset hits over chance), as a share of the song's typical fit above chance,
# that reads as off-grid (0) and as locked (1); songs whose typical fit is under the minimum have
# no grid to leave.
_PULSE_LOOSE_SHARE = 0.25
_PULSE_TIGHT_SHARE = 0.65
_PULSE_MIN_TYPICAL_LIFT = 1.4
_PULSE_HALF_WINDOW = 6  # beats each side
_PULSE_MIN_ONSETS = 4


def _scale_unit(values: np.ndarray, *, quantile: float = 0.95) -> np.ndarray:
    """Scale non-negative values to 0-1 against a high quantile (robust to one spike)."""
    arr = np.clip(np.asarray(values, dtype=np.float64), 0.0, None)
    if arr.size == 0:
        return arr
    ref = float(np.quantile(arr, quantile))
    if not math.isfinite(ref) or ref <= 1e-12:
        ref = float(arr.max())
    if ref <= 1e-12:
        return np.zeros_like(arr)
    return np.clip(arr / ref, 0.0, 1.0)


def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1 or width <= 1:
        return arr
    width = min(width, arr.size)
    pad = width // 2
    padded = np.pad(arr, (pad, width - 1 - pad), mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def _per_bar(frame_values: np.ndarray, frame_times: np.ndarray, edges: Sequence[float]) -> list:
    out = []
    for start, end in zip(edges[:-1], edges[1:]):
        mask = (frame_times >= start) & (frame_times < end)
        out.append(float(frame_values[mask].mean()) if mask.any() else 0.0)
    return out


def _value_at(times: Sequence[float], env: np.ndarray, env_times: np.ndarray) -> np.ndarray:
    """Peak of ``env`` within +/-2 hops of each time (beat trackers land a hop or two off)."""
    out = np.zeros(len(times))
    if env.size == 0:
        return out
    for i, t in enumerate(times):
        idx = int(np.searchsorted(env_times, t))
        lo, hi = max(0, idx - 2), min(env.size, idx + 3)
        if hi > lo:
            out[i] = float(env[lo:hi].max())
    return out


def drum_bands(samples: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(onset strength per band [low, mid, high, air], frame times) for a drum/rhythm signal."""
    import librosa

    bands = librosa.onset.onset_strength_multi(
        y=samples, sr=sr, hop_length=_HOP, n_mels=128, channels=[0, 10, 48, 96, 128]
    )
    times = librosa.frames_to_time(np.arange(bands.shape[1]), sr=sr, hop_length=_HOP)
    return bands, times


def is_half_time(
    snare: Sequence[float] | np.ndarray,
    positions: Sequence[int],
    beats_per_bar: int,
    tempo_bpm: float,
) -> bool:
    """True when the backbeat lands on beat 3 rather than 2 and 4 (trap / half-time feel).

    ``snare`` is the snare accent at each beat and ``positions`` each beat's place in the bar
    (0 = Beat 1). Only checked in 4/4 above 110 BPM: a 148 BPM trap beat with its snare on 3
    reads, and should be cut, as a 74 BPM groove.
    """
    n = len(snare)
    if beats_per_bar != 4 or tempo_bpm < 110.0 or n < 4 * beats_per_bar or len(positions) != n:
        return False
    by_pos = [0.0] * beats_per_bar
    counts = [0] * beats_per_bar
    for value, pos in zip(snare, positions):
        by_pos[pos % beats_per_bar] += float(value)
        counts[pos % beats_per_bar] += 1
    means = [by_pos[k] / max(1, counts[k]) for k in range(beats_per_bar)]
    backbeat = max(means[1], means[3])
    return means[2] > 1.4 * backbeat and means[2] > 0.0


def detect_drum_mutes(
    beats: Sequence[float], strength: Sequence[float], duration: float
) -> list[TimeSpan]:
    """Spans where the drums cut out for 1-4 beats between full-strength grooves."""
    n = len(beats)
    out: list[TimeSpan] = []
    k = 0
    while k < n:
        if strength[k] >= 0.15:
            k += 1
            continue
        end = k
        while end < n and strength[end] < 0.15:
            end += 1
        run = end - k
        before = strength[max(0, k - 4) : k]
        after = strength[end : end + 4]
        if (
            1 <= run <= 4
            and len(before) >= 2
            and len(after) >= 2
            and float(np.median(before)) >= 0.4
            and float(np.median(after)) >= 0.4
        ):
            stop = beats[end] if end < n else duration
            out.append(TimeSpan(start=round(beats[k], 3), end=round(stop, 3)))
        k = end
    return out


def detect_builds(
    bars: Sequence[float],
    beats: Sequence[float],
    onset_times: np.ndarray,
    duration: float,
    *,
    min_bars: int = 3,
    min_ratio: float = 1.5,
) -> list[TimeSpan]:
    """Runs of bars whose onset rate accelerates: a snare roll going 1/4 -> 1/8 -> 1/16.

    A run needs ``min_bars`` bars of non-decreasing onsets per beat, at least two real steps up
    (10% or more each) and ``min_ratio`` between its last and first bar, so a verse stepping
    straight into a busier chorus (one step) is not a build.
    """
    if len(bars) < min_bars:
        return []
    edges = [*bars, duration]
    rate: list[float] = []
    for start, end in zip(edges[:-1], edges[1:]):
        n_beats = sum(1 for b in beats if start <= b < end) or 1
        count = int(np.count_nonzero((onset_times >= start) & (onset_times < end)))
        rate.append(count / n_beats)
    spans: list[TimeSpan] = []
    i = 0
    n = len(rate)
    while i < n - 1:
        j = i
        steps = 0
        while j + 1 < n and rate[j + 1] >= 0.95 * rate[j]:
            if rate[j + 1] >= 1.1 * max(rate[j], 1e-9):
                steps += 1
            j += 1
        if (
            j - i + 1 >= min_bars
            and steps >= 2
            and rate[j] >= min_ratio * max(rate[i], 1e-9)
            and rate[i] > 0
        ):
            # Start where the acceleration does: skip flat bars at the head of the run.
            start = i
            while start < j and rate[start + 1] < 1.1 * rate[start]:
                start += 1
            if j - start + 1 >= 2:
                spans.append(TimeSpan(start=round(edges[start], 3), end=round(edges[j + 1], 3)))
        i = max(j, i + 1)
    return spans


def bass_entries(active_spans: Sequence[TimeSpan], *, min_rest: float = 1.5) -> list[float]:
    """Times a bass part comes in after resting at least ``min_rest`` seconds (or at its start)."""
    entries: list[float] = []
    prev_end: float | None = None
    for span in sorted(active_spans, key=lambda s: s.start):
        if (prev_end is None or span.start - prev_end >= min_rest) and span.start > 0.5:
            entries.append(round(span.start, 3))
        prev_end = span.end if prev_end is None else max(prev_end, span.end)
    return entries


def novelty_boundaries(
    samples: np.ndarray,
    sr: int,
    beats: Sequence[float],
    bars: Sequence[float],
    *,
    beats_per_bar: int = 4,
) -> list[float]:
    """Section boundaries from a checkerboard novelty curve over a beat-synchronous SSM.

    Beat-synchronous MFCC (timbre) and chroma (harmony) are stacked, a cosine self-similarity
    matrix is built, and a Gaussian-tapered checkerboard kernel (two bars each side) slides down
    its diagonal. Peaks at least four bars apart and above mean + 0.5 std become boundaries,
    snapped to the nearest bar line.
    """
    import librosa

    if len(beats) < 4 * beats_per_bar or len(bars) < 4:
        return []
    beat_list = list(beats)[:_MAX_NOVELTY_BEATS]
    beat_frames = librosa.time_to_frames(beat_list, sr=sr, hop_length=_HOP)
    mfcc = librosa.feature.mfcc(y=samples, sr=sr, n_mfcc=13, hop_length=_HOP)
    chroma = librosa.feature.chroma_stft(y=samples, sr=sr, hop_length=_HOP)
    n_frames = min(mfcc.shape[1], chroma.shape[1])
    beat_frames = np.unique(np.clip(beat_frames, 0, max(0, n_frames - 1)))
    if beat_frames.size < 4 * beats_per_bar:
        return []
    feats = np.vstack(
        [
            librosa.util.sync(mfcc[:, :n_frames], beat_frames.tolist(), aggregate=np.mean),
            librosa.util.sync(chroma[:, :n_frames], beat_frames.tolist(), aggregate=np.median),
        ]
    )
    mean = feats.mean(axis=1, keepdims=True)
    std = feats.std(axis=1, keepdims=True)
    feats = (feats - mean) / np.where(std > 1e-9, std, 1.0)
    norms = np.linalg.norm(feats, axis=0, keepdims=True)
    unit = feats / np.where(norms > 1e-9, norms, 1.0)
    ssm = unit.T @ unit
    n = ssm.shape[0]
    half = max(2, 2 * beats_per_bar)
    axis = np.arange(-half, half)
    taper = np.exp(-0.5 * ((axis + 0.5) / (0.5 * half)) ** 2)
    sign = np.sign(axis + 0.5)
    kernel = np.outer(sign * taper, sign * taper)
    padded = np.pad(ssm, half, mode="constant")
    novelty = np.zeros(n)
    for i in range(n):
        window = padded[i : i + 2 * half, i : i + 2 * half]
        novelty[i] = float((window * kernel).sum())
    novelty = np.clip(novelty, 0.0, None)
    if novelty.max() <= 1e-9:
        return []
    novelty /= novelty.max()
    threshold = float(novelty.mean() + 0.5 * novelty.std())
    min_gap = 4 * beats_per_bar
    order = np.argsort(novelty)[::-1]
    picked: list[int] = []
    for idx in order:
        if novelty[idx] < threshold:
            break
        if idx < beats_per_bar or idx > n - beats_per_bar:
            continue
        if novelty[idx] < novelty[max(0, idx - 1)] or novelty[idx] < novelty[min(n - 1, idx + 1)]:
            continue
        if all(abs(int(idx) - p) >= min_gap for p in picked):
            picked.append(int(idx))
    sync_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=_HOP)
    bar_arr = np.asarray(bars, dtype=np.float64)
    out = set()
    for idx in picked:
        if idx >= len(sync_times):
            continue
        t = float(sync_times[idx])
        out.add(round(float(bar_arr[int(np.argmin(np.abs(bar_arr - t)))]), 3))
    return sorted(b for b in out if b > 0.0)


def detect_tail_start(
    rms: np.ndarray,
    rms_times: np.ndarray,
    duration: float,
    vocal_windows: Sequence[TimeSpan] = (),
    *,
    max_tail_seconds: float = 20.0,
) -> float | None:
    """Start of the final decaying energy tail, or None when the song ends at full energy.

    The tail starts after the last moment the one-second smoothed loudness sits within 6 dB of the
    song's typical (median, non-silent) level. It is only accepted when it actually decays, lasts
    between one and ``max_tail_seconds`` seconds, and no vocal phrase is still being sung in it.
    """
    if rms.size < 8 or duration <= 0.0:
        return None
    hop_seconds = float(np.median(np.diff(rms_times))) if rms_times.size > 1 else 0.023
    env = _smooth(rms, max(1, int(round(1.0 / max(hop_seconds, 1e-3)))))
    voiced = env[env > env.max() * 0.05]
    if voiced.size == 0:
        return None
    reference = float(np.median(voiced))
    loud = np.where(env >= 0.5 * reference)[0]
    if loud.size == 0:
        return None
    start = float(rms_times[loud[-1]])
    tail = duration - start
    if not 1.0 <= tail <= max_tail_seconds:
        return None
    after = env[loud[-1] :]
    halves = np.array_split(after, 2)
    if len(halves) < 2 or halves[1].size == 0 or halves[1].mean() >= halves[0].mean():
        return None
    sung_in_tail = sum(
        max(0.0, min(duration, w.end) - max(start + 0.5, w.start)) for w in vocal_windows
    )
    if sung_in_tail > 0.5:
        return None
    return round(start, 3)


def beat_pulse(
    beats: Sequence[float],
    onset_times: np.ndarray,
    *,
    half_window: int = _PULSE_HALF_WINDOW,
) -> list[float]:
    """0-1 per beat: how well the music's own onsets keep to the grid around that beat.

    For each beat, the onsets within +/-``half_window`` beats are tested against the grid: the
    share landing within 50 ms of a beat, over the share chance would put there (the lift). Sung
    syllables and ornaments keep even a locked song's lift well under its ideal, so each passage
    is read against the song's own typical lift: near it scores 1, near chance (a rubato bridge,
    a ritardando, a free-time spoken tag) scores 0. Too few onsets to judge (a held chord,
    silence), or a song with no grid fit anywhere, scores a neutral 0.5.
    """
    grid = np.asarray(beats, dtype=np.float64)
    n = grid.size
    if n < 4:
        return [1.0] * n
    onsets = np.sort(np.asarray(onset_times, dtype=np.float64))
    lift = np.full(n, np.nan)
    for i in range(n):
        lo, hi = max(0, i - half_window), min(n - 1, i + half_window)
        if hi - lo < 2:
            continue
        seg = grid[lo : hi + 1]
        # Sorted onsets: bisect the window instead of masking every onset for every beat.
        first = np.searchsorted(onsets, seg[0] - 0.05, side="left")
        last = np.searchsorted(onsets, seg[-1] + 0.05, side="right")
        inside = onsets[first:last]
        if inside.size < _PULSE_MIN_ONSETS:
            continue
        period = float(np.median(np.diff(seg)))
        idx = np.clip(np.searchsorted(seg, inside), 1, seg.size - 1)
        nearest = np.minimum(np.abs(inside - seg[idx - 1]), np.abs(inside - seg[idx]))
        chance = min(1.0, 0.1 / max(period, 1e-6))
        lift[i] = float(np.mean(nearest < 0.05)) / chance
    judged = lift[np.isfinite(lift)]
    if judged.size == 0:
        return [0.5] * n
    typical = float(np.median(judged))
    if typical < _PULSE_MIN_TYPICAL_LIFT:
        # Real onsets exist across the track but do not align with the beat grid anywhere
        # (beatless ambient, rubato, classical, free-time): report off-grid 0.0 so scored
        # cutting activates phrase-following mode instead of staying stuck on a neutral 0.5.
        return [0.0] * n
    # Share of the song's typical lift above chance: <= LOOSE reads as off-grid, >= TIGHT as on it.
    share = (lift - 1.0) / (typical - 1.0)
    raw = np.where(
        np.isfinite(share),
        (share - _PULSE_LOOSE_SHARE) / (_PULSE_TIGHT_SHARE - _PULSE_LOOSE_SHARE),
        0.5,
    )
    raw = np.clip(raw, 0.0, 1.0)
    smoothed = np.convolve(raw, np.ones(3) / 3.0, mode="same")
    smoothed[0], smoothed[-1] = raw[0], raw[-1]
    return [round(float(v), 3) for v in smoothed]


def compute_cut_features(
    mix: np.ndarray,
    sr: int,
    *,
    beats: Sequence[float],
    bars: Sequence[float],
    duration: float,
    beat_source: np.ndarray | None = None,
    vocal_windows: Sequence[TimeSpan] = (),
    word_spans: Sequence[tuple[float, float]] = (),
    beats_per_bar: int = 4,
) -> CutFeatures:
    """Measure every signal the scored cutter needs from the mix and the drum/rhythm source."""
    import librosa

    drums = mix if beat_source is None else beat_source
    rms = librosa.feature.rms(y=mix, hop_length=_HOP)[0]
    rms_times = librosa.frames_to_time(np.arange(rms.size), sr=sr, hop_length=_HOP)
    flux = librosa.onset.onset_strength(y=mix, sr=sr, hop_length=_HOP)
    flux_times = librosa.frames_to_time(np.arange(flux.size), sr=sr, hop_length=_HOP)
    onset_times = librosa.onset.onset_detect(
        onset_envelope=flux, sr=sr, hop_length=_HOP, units="time"
    )

    bar_energy: list[float] = []
    bar_slope: list[float] = []
    bar_density: list[float] = []
    if len(bars) >= 1:
        edges = [*bars, duration]
        loud = _scale_unit(np.asarray(_per_bar(rms, rms_times, edges)))
        flux_bar = _scale_unit(np.asarray(_per_bar(flux, flux_times, edges)))
        counts = []
        for start, end in zip(edges[:-1], edges[1:]):
            n_beats = sum(1 for b in beats if start <= b < end) or beats_per_bar
            counts.append(
                float(np.count_nonzero((onset_times >= start) & (onset_times < end))) / n_beats
            )
        density = _scale_unit(np.asarray(counts), quantile=1.0)
        raw = 0.5 * loud + 0.25 * flux_bar + 0.25 * density
        smoothed = _scale_unit(_smooth(raw, 3), quantile=1.0)
        bar_energy = [round(float(v), 3) for v in smoothed]
        slope = np.gradient(smoothed) if smoothed.size > 1 else np.zeros_like(smoothed)
        bar_slope = [round(float(v), 3) for v in slope]
        bar_density = [round(float(v), 3) for v in density]

    beat_strength: list[float] = []
    beat_snare: list[float] = []
    beat_crash: list[float] = []
    mutes: list[TimeSpan] = []
    builds: list[TimeSpan] = []
    pulse: list[float] = []
    if beats:
        drum_env = librosa.onset.onset_strength(y=drums, sr=sr, hop_length=_HOP)
        drum_times = librosa.frames_to_time(np.arange(drum_env.size), sr=sr, hop_length=_HOP)
        strength = _scale_unit(_value_at(beats, drum_env, drum_times))
        beat_strength = [round(float(v), 3) for v in strength]
        bands, band_times = drum_bands(drums, sr)
        low = _value_at(beats, bands[0], band_times)
        high = _value_at(beats, bands[2], band_times)
        share = high / np.maximum(high + low, 1e-9)
        lo_s, hi_s = float(share.min()), float(share.max())
        scaled = (share - lo_s) / (hi_s - lo_s) if hi_s - lo_s > 1e-6 else np.zeros_like(share)
        beat_snare = [round(float(v), 3) for v in scaled]
        beat_crash = [
            round(float(v), 3)
            for v in _scale_unit(_value_at(beats, bands[3], band_times), quantile=0.98)
        ]
        mutes = detect_drum_mutes(beats, beat_strength, duration)
        drum_onsets = librosa.onset.onset_detect(
            onset_envelope=drum_env, sr=sr, hop_length=_HOP, units="time"
        )
        builds = detect_builds(bars, beats, np.asarray(drum_onsets), duration)
        pulse = beat_pulse(beats, np.asarray(onset_times))

    try:
        boundaries = novelty_boundaries(mix, sr, beats, bars, beats_per_bar=beats_per_bar)
    except Exception as exc:  # noqa: BLE001 - structure is a hint, never a hard dependency
        log.warning("Skipped self-similarity section detection: %s", exc)
        boundaries = []

    return CutFeatures(
        bar_energy=bar_energy,
        bar_energy_slope=bar_slope,
        bar_onset_density=bar_density,
        beat_strength=beat_strength,
        beat_snare=beat_snare,
        novelty_boundaries=boundaries,
        tail_start=detect_tail_start(rms, rms_times, duration, vocal_windows),
        word_spans=[
            TimeSpan(start=round(a, 3), end=round(b, 3))
            for a, b in sorted(word_spans)
            if math.isfinite(a) and math.isfinite(b) and b > a >= 0.0
        ],
        beat_crash=beat_crash,
        drum_mutes=mutes,
        build_spans=builds,
        beat_pulse=pulse,
    )
