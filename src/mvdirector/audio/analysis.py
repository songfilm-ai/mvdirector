# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Audio analysis: tempo, beat and bar grid, per-bar intensity and vocal activity.

The signal-processing helpers are pure functions over numpy arrays so they can be
unit-tested without audio files. ``analyze_project`` is the only part that does I/O.
"""

from __future__ import annotations

import logging
import math
import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from mvdirector import tuning as tuning_mod
from mvdirector.audio import alignment_qa as alignment_qa_mod
from mvdirector.audio import blind_gut as blind_gut_mod
from mvdirector.audio import broadcast_qa as broadcast_qa_mod
from mvdirector.audio import cues as cues_mod
from mvdirector.audio import cut_features as cut_features_mod
from mvdirector.audio import downbeats as downbeats_mod
from mvdirector.audio import genre as genre_mod
from mvdirector.audio import harmony as harmony_mod
from mvdirector.audio import lyrics as lyrics_mod
from mvdirector.audio import stem_autopsy as stem_autopsy_mod
from mvdirector.audio import stem_pack as stem_pack_mod
from mvdirector.errors import ConfigError, MediaToolError
from mvdirector.models import (
    BOTH_VOICES,
    Analysis,
    BlindGutProfile,
    BroadcastAudioQA,
    MusicalFeatures,
    StemAutopsyReport,
    TimeSpan,
    VideoStyle,
    VocalSustainSpan,
    VocalTurn,
)
from mvdirector.project import Project
from mvdirector.store import LocalStateStore

log = logging.getLogger(__name__)

ANALYSIS_SR = 22050
HOP_LENGTH = 512
# Tempos outside this range are folded by whole octaves: beat trackers often lock onto half or
# double time (a slow blues reads as 185 BPM), and cuts follow the beat grid.
TEMPO_RANGE_BPM = (70.0, 160.0)

_PITCH_CLASSES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_KRUMHANSL_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64
)
_KRUMHANSL_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64
)
_MIN_KEY_CORRELATION = 0.25
# Reject flat/atonal spectra whose mean-centered residuals spuriously correlate with a key profile
# (ported from sherwinlu/weaveshift: weaveshift/audio.py).
_MIN_CHROMA_CONTRAST = 0.12
_MIN_PHASE_CONFIDENCE = 0.05  # downbeat evidence needed before moving Beat 1 off the first beat
_DRIFT_FRACTION = 0.04  # local tempo spread (10th-90th percentile) that counts as live drift
_MAX_DRIFT_FRACTION = 0.15  # wider spreads are tempo changes or an unreliable tempo curve
# A full-mix beat grid replaces a rhythm-stem one only when the tempi genuinely disagree (not
# an octave, 3:2 or 4:3 apart) and mix onsets land on its beats 25% more often above chance.
_GRID_HIT_WINDOW = 0.05
_GRID_TEMPO_TOLERANCE = 0.03
_GRID_SWITCH_LIFT = 1.25
_CAMELOT_MAJOR: dict[str, str] = {
    "B": "1B",
    "F#": "2B",
    "C#": "3B",
    "Ab": "4B",
    "Eb": "5B",
    "Bb": "6B",
    "F": "7B",
    "C": "8B",
    "G": "9B",
    "D": "10B",
    "A": "11B",
    "E": "12B",
}
_CAMELOT_MINOR: dict[str, str] = {
    "Ab": "1A",
    "Eb": "2A",
    "Bb": "3A",
    "F": "4A",
    "C": "5A",
    "G": "6A",
    "D": "7A",
    "A": "8A",
    "E": "9A",
    "B": "10A",
    "F#": "11A",
    "C#": "12A",
}
_CANONICAL_PITCH: dict[str, str] = {
    "c": "C",
    "c#": "C#",
    "c-sharp": "C#",
    "db": "C#",
    "d-flat": "C#",
    "d": "D",
    "d#": "Eb",
    "d-sharp": "Eb",
    "eb": "Eb",
    "e-flat": "Eb",
    "e": "E",
    "f": "F",
    "f#": "F#",
    "f-sharp": "F#",
    "gb": "F#",
    "g-flat": "F#",
    "g": "G",
    "g#": "Ab",
    "g-sharp": "Ab",
    "ab": "Ab",
    "a-flat": "Ab",
    "a": "A",
    "a#": "Bb",
    "a-sharp": "Bb",
    "bb": "Bb",
    "b-flat": "Bb",
    "b": "B",
}


_KEY_RE = re.compile(r"^([a-g](?:#|b|-sharp|-flat)?)\s+(major|minor|maj|min)$")


def camelot_key(key: str | None) -> str | None:
    """Convert a musical key string (e.g. ``'A minor'``, ``'C# major'``) to Camelot notation."""
    if not key:
        return None
    norm = key.strip().lower().replace("♭", "-flat").replace("♯", "#")
    match = _KEY_RE.match(norm)
    if match is None:
        return None
    canonical = _CANONICAL_PITCH.get(match.group(1))
    if canonical is None:
        return None
    mode = "minor" if match.group(2).startswith("min") else "major"
    return (_CAMELOT_MAJOR if mode == "major" else _CAMELOT_MINOR).get(canonical)


def load_mono(path: Path, sr: int = ANALYSIS_SR) -> np.ndarray:
    import librosa  # imported lazily: slow to import and unused by most commands
    import soundfile as sf

    try:
        samples, _ = librosa.load(str(path), sr=sr, mono=True)
    except (librosa.util.exceptions.ParameterError, sf.LibsndfileError, OSError) as exc:
        raise MediaToolError(
            f"{path.name} cannot be analyzed ({exc}); re-export it, e.g. as 24-bit PCM WAV."
        ) from exc
    if not np.all(np.isfinite(samples)):
        raise MediaToolError(
            f"{path.name} contains NaN or infinite samples; re-export it, e.g. as 24-bit PCM WAV."
        )
    return samples


def _pick_halved_beats(
    beats: list[float],
    *,
    onset_env: np.ndarray | None,
    sr: int,
    hop_length: int,
) -> list[float]:
    """Choose the stronger-onset parity (``beats[::2]`` vs ``beats[1::2]``) when halving tempo."""
    even = beats[::2]
    odd = beats[1::2]
    if onset_env is None or onset_env.size < 3 or len(odd) < 2 or sr <= 0 or hop_length <= 0:
        return even
    scale = sr / float(hop_length)
    even_frames = np.rint(np.asarray(even, dtype=np.float64) * scale).astype(np.int64)
    odd_frames = np.rint(np.asarray(odd, dtype=np.float64) * scale).astype(np.int64)
    if _onset_hit_score(onset_env, odd_frames) > _onset_hit_score(onset_env, even_frames):
        return odd
    return even


def fold_tempo(
    tempo: float,
    beats: list[float],
    low: float = TEMPO_RANGE_BPM[0],
    high: float = TEMPO_RANGE_BPM[1],
    *,
    onset_env: np.ndarray | None = None,
    sr: int = ANALYSIS_SR,
    hop_length: int = HOP_LENGTH,
) -> tuple[float, list[float]]:
    """Halve or double ``tempo`` until it is within [low, high], adjusting ``beats`` to match.

    When halving with ``onset_env`` provided, keeps whichever parity (even vs odd beats) lands on
    stronger onsets so a pickup beat before Beat 1 does not invert the entire beat grid; without
    ``onset_env``, keeps every other beat starting with the first. Doubling adds a beat midway
    between each pair. Both directions are capped at 4 octaves to bound work on degenerate inputs.
    """
    if (
        not math.isfinite(tempo)
        or tempo <= 0
        or not math.isfinite(low)
        or not math.isfinite(high)
        or low <= 0
        or high < low
    ):
        return tempo, beats
    for _ in range(4):
        if tempo <= high or len(beats) <= 1:
            break
        tempo = tempo / 2
        beats = _pick_halved_beats(beats, onset_env=onset_env, sr=sr, hop_length=hop_length)
    # Cap octave doublings so a near-zero degenerate tempo cannot blow up memory.
    for _ in range(4):
        if tempo >= low or len(beats) <= 1:
            break
        doubled = [t for a, b in zip(beats, beats[1:]) for t in (a, (a + b) / 2)]
        tempo, beats = tempo * 2, [*doubled, beats[-1]]
    return tempo, beats


def fold_tempo_to_hint(
    tempo: float,
    hint_bpm: float,
    beats: list[float],
    *,
    onset_env: np.ndarray | None = None,
    sr: int = ANALYSIS_SR,
    hop_length: int = HOP_LENGTH,
) -> tuple[float, list[float]]:
    """Fold ``tempo`` (and ``beats``) to the power-of-two octave nearest ``hint_bpm``.

    Credits & Attribution:
        Exact ``[2/3 * hint, 4/3 * hint]`` octave folding ported from
        ``sherwinlu/weaveshift`` (``weaveshift/audio.py:fold_tempo_to_hint``).
    """
    if not math.isfinite(hint_bpm) or hint_bpm <= 0.0:
        return fold_tempo(tempo, beats, onset_env=onset_env, sr=sr, hop_length=hop_length)
    return fold_tempo(
        tempo,
        beats,
        low=hint_bpm * (2.0 / 3.0),
        high=hint_bpm * (4.0 / 3.0),
        onset_env=onset_env,
        sr=sr,
        hop_length=hop_length,
    )


def _onset_hit_score(oenv: np.ndarray, frames: np.ndarray) -> float:
    """Mean onset strength on the beat frames (+/-1 hop), relative to the envelope's mean."""
    if frames.size == 0 or oenv.size == 0:
        return 0.0
    idx = np.clip(np.asarray(frames, dtype=np.int64), 1, oenv.size - 2)
    hits = np.maximum(np.maximum(oenv[idx - 1], oenv[idx]), oenv[idx + 1])
    return float(hits.mean() / max(float(oenv.mean()), 1e-9))


def grid_onset_lift(onset_times: np.ndarray, beats: Sequence[float]) -> float:
    """How much more often onsets land within 50 ms of a beat than chance would put them there."""
    grid = np.asarray(beats, dtype=np.float64)
    if grid.size < 2 or onset_times.size == 0:
        return 0.0
    period = float(np.median(np.diff(grid)))
    idx = np.clip(np.searchsorted(grid, onset_times), 1, grid.size - 1)
    nearest = np.minimum(np.abs(onset_times - grid[idx - 1]), np.abs(onset_times - grid[idx]))
    chance = min(1.0, 2 * _GRID_HIT_WINDOW / max(period, 1e-6))
    return float(np.mean(nearest < _GRID_HIT_WINDOW)) / chance


def _metrically_related(a: float, b: float) -> bool:
    """True when two tempi are the same pulse counted differently (octave, 3:2 or 4:3)."""
    ratio = max(a, b) / max(min(a, b), 1e-6)
    return any(abs(ratio - r) / r < _GRID_TEMPO_TOLERANCE for r in (1.0, 2.0, 1.5, 4 / 3))


def prefer_mix_grid(
    mix: np.ndarray,
    sr: int,
    stem_grid: tuple[float, list[float]],
    mix_grid: tuple[float, list[float]],
) -> bool:
    """Whether the full mix's beat grid should replace one tracked on a drum/rhythm source.

    Soft or sparse percussion (an ambient ballad's shaker, a brush kit that drops out) can lock
    the tracker onto a tempo the rest of the band is not playing. When the two tempi genuinely
    disagree, the grid that the mix's own onsets keep landing on wins; tempi that are the same
    pulse counted differently are left to the stem grid and the half/double-time logic.
    """
    import librosa

    (stem_tempo, stem_beats), (mix_tempo, mix_beats) = stem_grid, mix_grid
    if len(mix_beats) < 8 or _metrically_related(stem_tempo, mix_tempo):
        return False
    oenv = librosa.onset.onset_strength(y=mix, sr=sr, hop_length=512)
    onsets = librosa.frames_to_time(
        librosa.onset.onset_detect(onset_envelope=oenv, sr=sr, hop_length=512),
        sr=sr,
        hop_length=512,
    )
    stem_lift = grid_onset_lift(onsets, stem_beats)
    mix_lift = grid_onset_lift(onsets, mix_beats)
    if mix_lift >= _GRID_SWITCH_LIFT * stem_lift:
        log.info(
            "Beat grid from the full mix (%.1f BPM): the rhythm stems' %.1f BPM grid matches "
            "only %.0f%% as many mix onsets",
            mix_tempo,
            stem_tempo,
            100 * stem_lift / max(mix_lift, 1e-9),
        )
        return True
    return False


def track_tempo_drift(
    samples: np.ndarray,
    sr: int = ANALYSIS_SR,
    *,
    hint_bpm: float | None = None,
    fixed_tempo: float | None = None,
    fixed_frames: np.ndarray | None = None,
) -> tuple[float, list[float], tuple[float, float]] | None:
    """Re-track beats along a time-varying tempo when the performance drifts (live takes).

    The local tempo curve is octave-folded to the fixed-tempo estimate (or its own median) and
    smoothed over ~12 s. When it spans ``_DRIFT_FRACTION`` to ``_MAX_DRIFT_FRACTION`` of the
    median (wider is a tempo change or an unreliable curve, not drift), beats are re-tracked
    against that curve (held to +/-3% of ``hint_bpm`` when one is stated) and kept only if they
    land on onsets clearly (3%) better than the fixed-tempo ``fixed_frames``.

    Returns (median tempo, beat times, (slowest, fastest BPM)), or None to keep the fixed grid.
    """
    import librosa
    from scipy.ndimage import uniform_filter1d

    oenv = librosa.onset.onset_strength(y=samples, sr=sr, hop_length=HOP_LENGTH)
    if oenv.size < 64:
        return None
    curve = np.asarray(
        librosa.feature.tempo(
            onset_envelope=oenv, sr=sr, hop_length=HOP_LENGTH, aggregate=None, std_bpm=4.0
        ),
        dtype=np.float64,
    ).ravel()
    if curve.size == 0 or not np.all(np.isfinite(curve) & (curve > 0)):
        return None
    if hint_bpm is not None:
        ref = float(hint_bpm)
    elif fixed_tempo is not None and math.isfinite(fixed_tempo) and fixed_tempo > 0:
        ref = float(fixed_tempo)
    else:
        ref = float(np.median(curve))
    folded = curve * np.power(2.0, np.round(np.log2(ref / curve)))
    # A moving mean (not a median) over ~12 s: the tempogram is quantized to bins ~5% apart, and
    # averaging gives the sub-bin resolution that separates real drift from bin flicker.
    window = max(3, int(12.0 * sr / HOP_LENGTH))
    smooth = uniform_filter1d(folded, size=window, mode="nearest")
    if hint_bpm is not None:
        smooth = np.clip(smooth, 0.97 * hint_bpm, 1.03 * hint_bpm)
    lo, hi = float(np.percentile(smooth, 10)), float(np.percentile(smooth, 90))
    median = float(np.median(smooth))
    if median <= 0 or not _DRIFT_FRACTION <= (hi - lo) / median <= _MAX_DRIFT_FRACTION:
        return None
    _, frames = librosa.beat.beat_track(
        onset_envelope=oenv, sr=sr, hop_length=HOP_LENGTH, bpm=smooth
    )
    frames = np.asarray(frames)
    if frames.size < 8:
        return None
    if fixed_frames is not None and _onset_hit_score(oenv, frames) < 1.03 * _onset_hit_score(
        oenv, np.asarray(fixed_frames)
    ):
        return None  # no clearer than the fixed grid: keep the steadier one
    times = librosa.frames_to_time(frames, sr=sr, hop_length=HOP_LENGTH)
    return median, [float(t) for t in times], (round(lo, 1), round(hi, 1))


def detect_beats(
    samples: np.ndarray,
    sr: int = ANALYSIS_SR,
    *,
    hint_bpm: float | None = None,
    tight_prior: bool = False,
    follow_drift: bool = False,
) -> tuple[float, list[float]]:
    """Return (tempo in BPM, beat times in seconds), folded to ``hint_bpm`` or default range.

    ``tight_prior`` (an artist-supplied tempo) also constrains the tracker itself to +/-3%.
    ``follow_drift`` re-tracks along a time-varying tempo when a live performance drifts.
    """
    import librosa

    has_hint = hint_bpm is not None and math.isfinite(hint_bpm) and hint_bpm > 0.0
    if has_hint and tight_prior:
        # Known tempo: hold the tracker within +/-3% of it rather than letting it drift an octave.
        from scipy import stats

        assert hint_bpm is not None
        try:
            tempo, frames = librosa.beat.beat_track(
                y=samples,
                sr=sr,
                hop_length=HOP_LENGTH,
                start_bpm=hint_bpm,
                prior=stats.uniform(loc=hint_bpm * 0.97, scale=hint_bpm * 0.06),
            )
        except TypeError:
            # pyproject allows librosa versions whose beat_track has no ``prior``; start the
            # tracker at the stated tempo instead (the result is still folded to it below).
            log.info("This librosa has no beat-tracker prior; starting at %.1f BPM", hint_bpm)
            tempo, frames = librosa.beat.beat_track(
                y=samples, sr=sr, hop_length=HOP_LENGTH, start_bpm=hint_bpm
            )
    else:
        tempo, frames = librosa.beat.beat_track(y=samples, sr=sr, hop_length=HOP_LENGTH)
    times = librosa.frames_to_time(frames, sr=sr, hop_length=HOP_LENGTH)
    raw_tempo = float(np.atleast_1d(tempo)[0])
    beat_list = [float(t) for t in times]
    drift = None
    if follow_drift:
        try:
            drift = track_tempo_drift(
                samples,
                sr,
                hint_bpm=hint_bpm if has_hint and tight_prior else None,
                fixed_tempo=raw_tempo,
                fixed_frames=np.asarray(frames),
            )
        except Exception as exc:  # noqa: BLE001 - the fixed-tempo grid is always usable
            log.debug("Tempo drift tracking skipped: %s", exc)
            drift = None
        if drift is not None:
            raw_tempo, beat_list, (slow, fast) = drift
            log.info("Tempo drifts %.1f-%.1f BPM; the beat grid follows it", slow, fast)
    if drift is None and len(beat_list) >= 4:
        # librosa.beat_track quantizes its scalar tempo (and single-frame median IOI) to
        # discrete hop-frame lag bins, whereas the DP beat grid tracks true onset spacing
        # across beats. Use the trimmed mean of inlier inter-beat intervals around the median
        # when it agrees within +/-15% of raw_tempo.
        iois = np.diff(np.asarray(beat_list, dtype=np.float64))
        pos_iois = iois[iois > 0.0]
        if len(pos_iois) >= 3:
            median_ioi = float(np.median(pos_iois))
            if math.isfinite(median_ioi) and median_ioi > 0.0:
                inliers = pos_iois[
                    (pos_iois >= median_ioi * 0.85) & (pos_iois <= median_ioi * 1.15)
                ]
                mean_ioi = float(np.mean(inliers)) if len(inliers) >= 3 else median_ioi
                grid_tempo = 60.0 / mean_ioi
                if (
                    math.isfinite(grid_tempo)
                    and grid_tempo > 0.0
                    and (
                        not (math.isfinite(raw_tempo) and raw_tempo > 0.0)
                        or 0.85 <= (grid_tempo / raw_tempo) <= 1.15
                    )
                ):
                    raw_tempo = grid_tempo
    upper_fold = hint_bpm * (4.0 / 3.0) if has_hint and hint_bpm is not None else TEMPO_RANGE_BPM[1]
    fold_oenv = (
        librosa.onset.onset_strength(y=samples, sr=sr, hop_length=HOP_LENGTH)
        if math.isfinite(raw_tempo) and raw_tempo > upper_fold and len(beat_list) >= 3
        else None
    )
    if has_hint:
        assert hint_bpm is not None
        return fold_tempo_to_hint(
            raw_tempo, hint_bpm, beat_list, onset_env=fold_oenv, sr=sr, hop_length=HOP_LENGTH
        )
    return fold_tempo(raw_tempo, beat_list, onset_env=fold_oenv, sr=sr, hop_length=HOP_LENGTH)


def fill_beat_gaps(beats: list[float], duration: float) -> list[float]:
    """Extend the grid across drumless stretches at the local beat period.

    A drum or percussion stem is silent in an a-cappella or piano intro, an outro or a break, so
    the tracker finds no beats there and those passages have no grid to cut on. Beats are
    extrapolated back to the start and forward to the end at the period of the nearest drummed
    beats, and gaps longer than 1.5 periods are filled with evenly spaced beats whose count
    follows the periods on either side, so a tempo that drifts across the gap stays in phase.
    """
    if len(beats) < 4 or duration <= 0.0:
        return beats
    iois = np.diff(np.asarray(beats, dtype=np.float64))
    period = float(np.median(iois))
    if not math.isfinite(period) or period <= 0.0:
        return beats

    def _local(k: int) -> float:
        """Median beat period of the (up to) eight intervals around interval ``k``."""
        lo, hi = max(0, k - 4), min(iois.size, k + 4)
        value = float(np.median(iois[lo:hi])) if hi > lo else period
        return value if math.isfinite(value) and 0.5 * period < value < 2.0 * period else period

    filled: list[float] = []
    head_period = _local(0)
    t = beats[0] - head_period
    head: list[float] = []
    while t >= 0.0:
        head.append(t)
        t -= head_period
    filled.extend(reversed(head))
    for k, (a, b) in enumerate(zip(beats[:-1], beats[1:])):
        filled.append(a)
        gap = b - a
        local = 0.5 * (_local(k - 1) + _local(k + 1))
        if gap > 1.5 * local:
            steps = max(2, round(gap / local))
            filled.extend(a + gap * j / steps for j in range(1, steps))
    filled.append(beats[-1])
    tail_period = _local(iois.size - 1)
    t = beats[-1] + tail_period
    while t < duration - 0.25 * tail_period:
        filled.append(t)
        t += tail_period
    return [round(b, 4) for b in filled]


def bars_from_beats(beats: list[float], beats_per_bar: int) -> list[float]:
    """Bar start times, assuming the first detected beat is a downbeat.

    Only for quick paths without the tracker: ``analyze_project`` labels Beat 1 with
    :func:`mvdirector.audio.downbeats.track_downbeats` instead.
    """
    return beats[:: max(1, beats_per_bar)]


def rms_envelope(samples: np.ndarray, sr: int = ANALYSIS_SR) -> tuple[np.ndarray, np.ndarray]:
    """Return (rms per hop, time of each hop in seconds)."""
    count = len(samples) // HOP_LENGTH
    if count == 0:
        return np.zeros(1), np.zeros(1)
    trimmed = samples[: count * HOP_LENGTH].reshape(count, HOP_LENGTH)
    rms = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1))
    times = (np.arange(count) + 0.5) * HOP_LENGTH / sr
    return rms, times


def detect_vocal_windows(
    rms: np.ndarray,
    times: np.ndarray,
    threshold_db: float = -30.0,
    min_duration: float = 0.3,
    merge_gap: float = 0.6,
    min_peak_rms: float = 1e-3,
    local_window_seconds: float = 10.0,
) -> list[TimeSpan]:
    """Spans where the vocal stem is louder than ``threshold_db`` relative to local vocal peak.

    Uses a windowed local peak (default 10 s) bounded below by the stem's noise floor so quiet
    whispered verses (-35 dB) before a belted chorus (-1 dB) are still detected without
    triggering on near-silent stem bleed. Gaps shorter than ``merge_gap`` (breaths) are bridged;
    blips shorter than ``min_duration`` (stem bleed) are dropped. Stems whose peak RMS is below
    ``min_peak_rms`` (-60 dBFS by default) are treated as silent so near-zero stem bleed does not
    register as singing.
    """
    safe_rms = np.where(np.isfinite(rms), np.maximum(rms, 0.0), 0.0)
    peak = float(safe_rms.max()) if safe_rms.size else 0.0
    if not math.isfinite(peak) or peak < min_peak_rms or peak <= 0.0:
        return []
    hop = float(times[1] - times[0]) if len(times) > 1 else 0.0
    if math.isfinite(hop) and hop > 0.0 and local_window_seconds > 0.0 and safe_rms.size >= 4:
        from scipy.ndimage import maximum_filter1d

        win_frames = min(safe_rms.size, max(3, int(round(local_window_seconds / hop))))
        local_peak = maximum_filter1d(safe_rms, size=win_frames, mode="nearest")
        floor_rms = max(min_peak_rms, peak * (10.0 ** ((threshold_db - 12.0) / 20.0)))
        ref = np.maximum(local_peak, floor_rms)
        active = (safe_rms >= floor_rms) & (
            20.0 * np.log10(np.maximum(safe_rms, 1e-10) / ref) > threshold_db
        )
    else:
        active = 20.0 * np.log10(np.maximum(safe_rms, 1e-10) / peak) > threshold_db

    spans: list[list[float]] = []
    start: float | None = None
    for is_active, time in zip(active, times):
        if is_active and start is None:
            start = float(time) - hop / 2
        elif not is_active and start is not None:
            spans.append([start, float(time) - hop / 2])
            start = None
    if start is not None:
        spans.append([start, float(times[-1]) + hop / 2])

    merged: list[list[float]] = []
    for span in spans:
        if merged and span[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = span[1]
        else:
            merged.append(span)
    return [
        TimeSpan(start=round(max(0.0, s), 3), end=round(e, 3))
        for s, e in merged
        if e - s >= min_duration
    ]


def _word_overlaps_window(win: TimeSpan, word: lyrics_mod.Word) -> bool:
    """True when ``word`` overlaps ``win``, including zero-duration words inside it."""
    if not word.word or not word.word.strip():
        return False
    w_start, w_end = float(word.start), float(word.end)
    if not (math.isfinite(w_start) and math.isfinite(w_end)):
        return False
    if w_end > w_start:
        return min(win.end, w_end) > max(win.start, w_start)
    if w_end == w_start:
        return win.start <= w_start <= win.end
    return False


def filter_vocal_windows_by_words(
    windows: list[TimeSpan],
    words: Sequence[lyrics_mod.Word],
    *,
    min_words_per_window: int = 2,
    pad: float = 0.5,
) -> list[TimeSpan]:
    """Drop non-speech stem-bleed windows and trim edges using transcribed word timestamps.

    Only activates when at least one window contains ``>= min_words_per_window`` transcribed
    words; if transcription returned nothing usable (e.g. instrumental vocalise or unavailable
    model), returns ``windows`` unchanged.
    """
    if not windows or not words:
        return list(windows)
    min_words = (
        max(1, int(min_words_per_window)) if not isinstance(min_words_per_window, bool) else 1
    )
    safe_pad = max(0.0, float(pad)) if (not isinstance(pad, bool) and math.isfinite(pad)) else 0.0
    kept: list[TimeSpan] = []
    for win in windows:
        hits = [w for w in words if _word_overlaps_window(win, w)]
        if len(hits) < min_words:
            continue
        trimmed_start = round(max(win.start, min(float(w.start) for w in hits) - safe_pad), 3)
        trimmed_end = round(min(win.end, max(float(w.end) for w in hits) + safe_pad), 3)
        if trimmed_end > trimmed_start:
            kept.append(TimeSpan(start=trimmed_start, end=trimmed_end))
    if not kept:
        return list(windows)
    # Guard against sparse transcription recall: if word filtering dropped most windows and
    # retained under 30% of the raw vocal duration on a multi-window song, preserve the raw
    # vocal windows rather than erasing lip-sync across the rest of the track.
    raw_dur = sum(w.duration for w in windows)
    kept_dur = sum(w.duration for w in kept)
    if (
        len(windows) >= 2
        and len(kept) < len(windows) / 2
        and raw_dur > 0.0
        and (kept_dur / raw_dur) < 0.30
    ):
        log.warning(
            "Word-based vocal window filter kept only %d/%d windows (%.1fs/%.1fs); "
            "retaining unfiltered vocal windows to avoid lip-sync recall collapse",
            len(kept),
            len(windows),
            kept_dur,
            raw_dur,
        )
        return list(windows)
    return kept


def detect_vocal_windows_heuristic(
    samples: np.ndarray,
    sr: int = ANALYSIS_SR,
    *,
    offset: float = 0.0,
    threshold_db: float = -36.0,
    merge_gap: float = 1.2,
    min_duration: float = 0.4,
) -> list[TimeSpan]:
    """Fast librosa-only fallback estimating vocal-like harmonic midrange activity from a full mix.

    Not a substitute for neural stem separation in lip-sync mode, but useful for pacing and
    lyric timing estimation when no isolated vocal stem is available.

    Credits & Attribution:
        HPSS + 250-3500 Hz midrange ratio heuristic ported from
        ``sherwinlu/weaveshift`` (``weaveshift/audio.py:vocal_segments_heuristic``).
    """
    if sr <= 0:
        return []
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 2:
        return []
    if arr.ndim == 2:
        axis = 0 if arr.shape[0] <= arr.shape[-1] else -1
        arr = np.mean(arr, axis=axis, dtype=np.float32)
    clean = np.nan_to_num(arr.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if clean.size < sr // 2:
        return []
    peak = float(np.max(np.abs(clean)))
    if not math.isfinite(peak) or peak < 1e-6:
        return []

    import librosa
    from scipy.ndimage import maximum_filter1d

    base_offset = max(0.0, float(offset)) if math.isfinite(offset) else 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        harmonic, _percussive = librosa.effects.hpss(clean)
        mag = np.abs(librosa.stft(harmonic, n_fft=2048, hop_length=HOP_LENGTH))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        mid = (freqs >= 250.0) & (freqs <= 3500.0)
        full = (freqs >= 80.0) & (freqs <= 8000.0)
        mid_energy = np.mean(mag[mid, :], axis=0) if np.any(mid) else np.mean(mag, axis=0)
        full_energy = np.mean(mag[full, :], axis=0) if np.any(full) else np.mean(mag, axis=0)
        ratio = mid_energy / (full_energy + 1e-9)
        rms = librosa.feature.rms(y=harmonic, hop_length=HOP_LENGTH)[0]

    if rms.size == 0 or float(np.max(rms)) < 1e-3:
        return []
    db = 20.0 * np.log10(rms + 1e-9)
    thr = max(threshold_db, float(np.percentile(db, 70) - 8.0))
    active = (db > thr) & (ratio > float(np.percentile(ratio, 45)))
    active = maximum_filter1d(active.astype(np.float64), size=5) > 0.0
    times = librosa.frames_to_time(np.arange(len(active)), sr=sr, hop_length=HOP_LENGTH)
    if times.size == 0:
        return []
    hop = float(np.median(np.diff(times))) if len(times) > 1 else HOP_LENGTH / float(sr)

    raw_spans: list[list[float]] = []
    start_t: float | None = None
    for is_active, t_val in zip(active, times):
        if is_active and start_t is None:
            start_t = float(t_val)
        elif not is_active and start_t is not None:
            end_t = float(t_val)
            if end_t - start_t >= min_duration:
                raw_spans.append([base_offset + start_t, base_offset + end_t])
            start_t = None
    if start_t is not None:
        end_t = float(times[-1]) + hop
        if end_t - start_t >= min_duration:
            raw_spans.append([base_offset + start_t, base_offset + end_t])

    merged: list[list[float]] = []
    for span in raw_spans:
        if merged and span[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = max(merged[-1][1], span[1])
        else:
            merged.append(span)
    return [TimeSpan(start=round(max(0.0, s), 3), end=round(e, 3)) for s, e in merged]


def _interp_matrix(target_freqs: np.ndarray, bin_freqs: np.ndarray) -> np.ndarray:
    """Linear-interpolation matrix mapping ``bin_freqs`` columns onto ``target_freqs`` rows."""
    mat = np.zeros((len(target_freqs), len(bin_freqs)), dtype=np.float64)
    valid = (target_freqs >= bin_freqs[0]) & (target_freqs <= bin_freqs[-1])
    rows = np.flatnonzero(valid)
    tf = target_freqs[rows]
    hi = np.clip(np.searchsorted(bin_freqs, tf, side="right"), 1, len(bin_freqs) - 1)
    lo = hi - 1
    denom = np.maximum(bin_freqs[hi] - bin_freqs[lo], 1e-12)
    alpha = (tf - bin_freqs[lo]) / denom
    mat[rows, lo] = 1.0 - alpha
    mat[rows, hi] = alpha
    return mat


def _mask_to_windows(
    samples: np.ndarray, sr: int, active_windows: Sequence[TimeSpan] | None
) -> np.ndarray:
    """Zero out ``samples`` outside ``active_windows`` (returns ``samples`` unchanged if None)."""
    if (
        active_windows is None
        or samples.size == 0
        or samples.ndim != 1
        or isinstance(sr, bool)
        or sr <= 0
    ):
        return samples
    n = samples.shape[0]
    dur = n / float(sr)
    mask = np.zeros(n, dtype=bool)
    for win in active_windows:
        start_s, end_s = float(win.start), float(win.end)
        if not (math.isfinite(start_s) and math.isfinite(end_s)) or end_s <= start_s:
            continue
        if end_s <= 0.0 or start_s >= dur:
            continue
        lo = max(0, min(n, int(math.floor(max(0.0, start_s) * sr))))
        hi = max(0, min(n, int(math.ceil(min(dur, end_s) * sr))))
        if hi > lo:
            mask[lo:hi] = True
    return np.where(mask, samples, samples.dtype.type(0))


def _comb_pitch_and_polyphony_detail(
    stft_mag: np.ndarray, freqs: np.ndarray, voiced: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(primary_f0_hz, second_voice_ratio, secondary_f0_hz)`` per frame."""
    n_frames = stft_mag.shape[1]
    cand_f = np.geomspace(80.0, 540.0, 96)
    m_f0 = _interp_matrix(cand_f, freqs).astype(np.float32)
    m_harm = sum(
        ((h**-0.6) * _interp_matrix(cand_f * h, freqs) for h in range(1, 5)),
        np.zeros_like(m_f0, dtype=np.float64),
    ).astype(np.float32)
    mag32 = np.asarray(stft_mag, dtype=np.float32)
    freqs32 = np.asarray(freqs, dtype=np.float32)

    sal = np.sqrt(np.maximum(m_f0 @ mag32, 0.0) * np.maximum(m_harm @ mag32, 0.0))
    best_idx = np.argmax(sal, axis=0)
    f0 = cand_f[best_idx].copy()
    m1 = sal[best_idx, np.arange(n_frames)].astype(np.float64)

    # Guard against octave-doubling: when a voice's 2nd harmonic sits inside vocal formant F1,
    # sal(2*f0) can beat sal(f0), producing both a fake +12 st jump and spurious odd-harmonic
    # residual energy in `r2`. Demote to f/2 whenever the sub-harmonic carries strong salience.
    oct_bins = int(round(1.0 / math.log2(float(cand_f[1] / cand_f[0]))))
    check_frames = np.flatnonzero(voiced & (m1 > 1e-6) & (best_idx >= oct_bins))
    if check_frames.size:
        sub_center = best_idx[check_frames] - oct_bins
        offsets = np.array([-1, 0, 1], dtype=np.intp)[:, None]
        sub_rows = np.clip(sub_center[None, :] + offsets, 0, len(cand_f) - 1)
        sub_vals = sal[sub_rows, check_frames[None, :]]
        best_off = np.argmax(sub_vals, axis=0)
        sub_sal = sub_vals[best_off, np.arange(check_frames.size)]
        demote = sub_sal >= 0.55 * m1[check_frames]
        if np.any(demote):
            demoted_frames = check_frames[demote]
            new_idx = sub_rows[best_off[demote], np.flatnonzero(demote)]
            best_idx[demoted_frames] = new_idx
            f0[demoted_frames] = cand_f[new_idx]
            m1[demoted_frames] = sub_sal[demote].astype(np.float64)

    r2 = np.zeros(n_frames, dtype=np.float64)
    f0_secondary = np.zeros(n_frames, dtype=np.float64)
    v_idx = np.flatnonzero(voiced & (m1 > 1e-6))
    # Process in frame chunks so long songs stay bounded in peak RAM.
    chunk_size = 2048
    for offset in range(0, v_idx.size, chunk_size):
        chunk = v_idx[offset : offset + chunk_size]
        res = mag32[:, chunk].copy()
        f_primary = f0[chunk].astype(np.float32)[None, :]
        for h in range(1, 9):
            center = h * f_primary
            bw = np.maximum(center * np.float32(0.09), np.float32(27.0))
            res[np.abs(freqs32[:, None] - center) <= bw] = 0.0
        sal2 = np.sqrt(np.maximum(m_f0 @ res, 0.0) * np.maximum(m_harm @ res, 0.0))
        best2_idx = np.argmax(sal2, axis=0)
        max_sal2 = sal2[best2_idx, np.arange(chunk.size)]
        r2[chunk] = max_sal2 / m1[chunk]
        f0_secondary[chunk] = np.where(max_sal2 > 1e-6, cand_f[best2_idx], 0.0)
    return f0, r2, f0_secondary


def _comb_pitch_and_polyphony(
    stft_mag: np.ndarray, freqs: np.ndarray, voiced: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(primary_f0_hz, second_voice_ratio)`` per frame using a gated harmonic comb."""
    f0, r2, _ = _comb_pitch_and_polyphony_detail(stft_mag, freqs, voiced)
    return f0, r2


def _split_phrase_voice_changes(
    s_idx: int,
    e_idx: int,
    rms: np.ndarray,
    voiced: np.ndarray,
    log_f0: np.ndarray,
    r2: np.ndarray,
    mfcc: np.ndarray,
    mel_norm: np.ndarray,
    sr: int,
) -> list[tuple[int, int]]:
    """Split a vocal phrase at solo<->solo or solo<->together pitch/timbre/polyphony transitions."""
    win = max(8, int(round(0.45 * sr / HOP_LENGTH)))
    if e_idx - s_idx < 2 * win + 2:
        return [(s_idx, e_idx)]

    scores = np.zeros(e_idx - s_idx, dtype=np.float64)
    pitches = np.zeros(e_idx - s_idx, dtype=np.float64)
    polys = np.zeros(e_idx - s_idx, dtype=np.float64)
    stride = 2 if (e_idx - s_idx) > 4 * win else 1
    for k in range(s_idx + win, e_idx - win + 1, stride):
        lv = voiced[k - win : k]
        rv = voiced[k : k + win]
        if int(lv.sum()) < 5 or int(rv.sum()) < 5:
            continue
        pitch_jump = abs(
            float(np.median(log_f0[k - win : k][lv])) - float(np.median(log_f0[k : k + win][rv]))
        )
        poly_jump = abs(
            float(np.median(r2[k - win : k][lv])) - float(np.median(r2[k : k + win][rv]))
        )
        mfcc_jump = (
            float(
                np.linalg.norm(
                    np.median(mfcc[:, k - win : k][:, lv], axis=1)
                    - np.median(mfcc[:, k : k + win][:, rv], axis=1)
                )
            )
            / 22.0
        )
        mel_l = np.median(mel_norm[:, k - win : k][:, lv], axis=1)
        mel_r = np.median(mel_norm[:, k : k + win][:, rv], axis=1)
        mel_jump = float(np.linalg.norm(mel_l - mel_r))
        pitches[k - s_idx] = pitch_jump
        polys[k - s_idx] = poly_jump
        scores[k - s_idx] = pitch_jump + 1.2 * poly_jump + 0.30 * mfcc_jump + 1.4 * mel_jump

    chosen: list[int] = []
    order = np.argsort(scores)[::-1]
    for rel in order:
        if pitches[rel] < 0.42 and polys[rel] < 0.24 and scores[rel] < 0.60:
            break
        k = s_idx + int(rel)
        lo = max(s_idx + 4, k - 4)
        hi = min(e_idx - 4, k + 5)
        dip = lo + int(np.argmin(rms[lo:hi])) if hi > lo else k
        if any(abs(dip - prev) < win for prev in chosen):
            continue
        if dip - s_idx < win // 2 or e_idx - dip < win // 2:
            continue
        chosen.append(dip)

    cuts = [s_idx, *sorted(chosen), e_idx]
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def _cluster_two_solo_voices(
    oct_vals: np.ndarray,
    mfcc_mat: np.ndarray,
    durs: np.ndarray,
    *,
    force_two_voices: bool,
    formant_mfcc: np.ndarray | None = None,
    rms_vals: np.ndarray | None = None,
) -> dict[int, str] | None:
    """Cluster solo phrases into ``voice_1`` (low) and ``voice_2`` (high), or None if 1 singer."""
    if (
        len(oct_vals) < 2
        or not (
            np.isfinite(oct_vals).all() and np.isfinite(mfcc_mat).all() and np.isfinite(durs).all()
        )
        or bool((durs < 0).any())
    ):
        return None
    feat_pitch = ((oct_vals - oct_vals.mean()) * 2.0)[:, None]
    mfcc_scale = np.maximum(mfcc_mat.std(axis=0), 6.0)
    feat_mfcc = ((mfcc_mat - mfcc_mat.mean(axis=0)) / mfcc_scale) * 0.35
    features = np.hstack([feat_pitch, feat_mfcc])

    order = np.argsort(oct_vals)
    c0 = features[order[len(order) // 6]].copy()
    c1 = features[order[max(0, len(order) - 1 - len(order) // 6)]].copy()
    if np.allclose(c0, c1):
        dists = np.linalg.norm(features[:, None, :] - features[None, :, :], axis=2)
        i0, i1 = np.unravel_index(int(np.argmax(dists)), dists.shape)
        c0, c1 = features[i0].copy(), features[i1].copy()
        if np.allclose(c0, c1):
            return None

    labels = np.zeros(len(oct_vals), dtype=int)
    for _ in range(15):
        d0 = np.linalg.norm(features - c0, axis=1)
        d1 = np.linalg.norm(features - c1, axis=1)
        new_labels = (d1 < d0).astype(int)
        if np.array_equal(new_labels, labels) and int(new_labels.sum()) not in (0, len(oct_vals)):
            break
        labels = new_labels
        if int((labels == 0).sum()) == 0 or int((labels == 1).sum()) == 0:
            return None
        c0 = features[labels == 0].mean(axis=0)
        c1 = features[labels == 1].mean(axis=0)

    total_dur = float(durs.sum())
    if total_dur <= 0.0:
        return None
    min_cluster_dur = min(float(durs[labels == 0].sum()), float(durs[labels == 1].sum()))
    if min_cluster_dur <= 0.0 or min_cluster_dur < min(0.8, 0.12 * total_dur):
        return None

    oct_0 = float(np.median(oct_vals[labels == 0]))
    oct_1 = float(np.median(oct_vals[labels == 1]))
    hz_0, hz_1 = 2.0**oct_0, 2.0**oct_1
    delta_semitones = 12.0 * abs(oct_0 - oct_1)
    inter_dist = float(np.linalg.norm(c0 - c1))
    intra_0 = float(np.mean(np.linalg.norm(features[labels == 0] - c0, axis=1)))
    intra_1 = float(np.mean(np.linalg.norm(features[labels == 1] - c1, axis=1)))
    fisher = inter_dist / max(0.5 * (intra_0 + intra_1), 0.25)

    m0 = mfcc_mat[labels == 0].mean(axis=0)
    m1 = mfcc_mat[labels == 1].mean(axis=0)
    m_denom = float(np.linalg.norm(m0) * np.linalg.norm(m1))
    mfcc_cos = float(np.dot(m0, m1) / m_denom) if m_denom > 1e-12 else 1.0
    same_register = (hz_0 >= 250.0 and hz_1 >= 250.0) or (hz_0 <= 210.0 and hz_1 <= 210.0)

    # Bimodality check: a true two-singer duet leaves a sparse pitch valley between cluster
    # medians, whereas a solo singer sweeping into falsetto or belting fills the middle band.
    oct_lo, oct_hi = (oct_0, oct_1) if oct_0 <= oct_1 else (oct_1, oct_0)
    if oct_hi > oct_lo:
        mid_lo = oct_lo + 0.30 * (oct_hi - oct_lo)
        mid_hi = oct_lo + 0.70 * (oct_hi - oct_lo)
        valley_share = float(durs[(oct_vals >= mid_lo) & (oct_vals <= mid_hi)].sum()) / max(
            total_dur, 1e-9
        )
    else:
        valley_share = 0.0

    if force_two_voices:
        distinct = delta_semitones >= 2.0 or inter_dist >= 0.75
    elif formant_mfcc is not None:
        if (
            formant_mfcc.ndim != 2
            or formant_mfcc.shape[0] != len(oct_vals)
            or formant_mfcc.shape[1] == 0
            or not np.isfinite(formant_mfcc).all()
        ):
            return None
        # Higher MFCCs (c3..c12) isolate vocal-tract formant differences without being fooled by
        # c1/c2 spectral tilt (whispered verse vs belted/bright chorus of the same singer).
        fm0 = formant_mfcc[labels == 0].mean(axis=0)
        fm1 = formant_mfcc[labels == 1].mean(axis=0)
        fm_denom = float(np.linalg.norm(fm0) * np.linalg.norm(fm1))
        formant_cos = float(np.dot(fm0, fm1) / fm_denom) if fm_denom > 1e-12 else 1.0
        loudness_ok = True
        if rms_vals is not None and len(rms_vals) == len(oct_vals):
            r0 = float(np.median(rms_vals[labels == 0]))
            r1 = float(np.median(rms_vals[labels == 1]))
            if math.isfinite(r0) and math.isfinite(r1):
                delta_db = abs(20.0 * math.log10(max(r1, 1e-9) / max(r0, 1e-9)))
                # Co-lead duet vocalists are mixed at comparable volume; large level jumps
                # between pitch clusters indicate belting unless vocal tracts clearly differ.
                loudness_ok = delta_db <= 2.2 or formant_cos < 0.50
            else:
                loudness_ok = False
        if (
            not math.isfinite(formant_cos)
            or valley_share > 0.22
            or not loudness_ok
            or formant_cos >= 0.78
        ):
            distinct = False
        elif same_register:
            distinct = delta_semitones >= 4.5 and mfcc_cos < 0.88 and fisher >= 1.6
        else:
            distinct = (delta_semitones >= 9.0 and fisher >= 1.65) or (
                delta_semitones >= 4.5 and mfcc_cos < 0.88 and fisher >= 1.5
            )
    elif valley_share > 0.22:
        distinct = False
    elif mfcc_cos >= 0.88:
        distinct = delta_semitones >= 10.5 and fisher >= 1.75
    elif same_register:
        distinct = delta_semitones >= 4.5 and fisher >= 1.6
    else:
        distinct = (delta_semitones >= 4.5 and fisher >= 1.5) or (
            inter_dist >= 1.6 and fisher >= 2.4
        )
    if not distinct:
        return None
    low_label = 0 if oct_0 <= oct_1 else 1
    voice_for = {low_label: "voice_1", 1 - low_label: "voice_2"}
    return {idx: voice_for[int(lbl)] for idx, lbl in enumerate(labels)}


def _relabel_octave_unison_phrases(
    solo_indices: np.ndarray,
    voice_labels: list[str],
    mel_profiles: np.ndarray,
) -> None:
    """Detect octave-unison phrases whose spectrum is a convex mixture of both solo voices."""
    if len(solo_indices) < 3:
        return
    v1_idx = [int(i) for i in solo_indices if voice_labels[int(i)] == "voice_1"]
    v2_idx = [int(i) for i in solo_indices if voice_labels[int(i)] == "voice_2"]
    if not v1_idx or not v2_idx:
        return

    mean_v1 = mel_profiles[v1_idx].mean(axis=0)
    mean_v2 = mel_profiles[v2_idx].mean(axis=0)
    # Build pure solo prototypes from the half of each cluster farthest from the other voice.
    v1_pure = sorted(
        v1_idx, key=lambda i: float(np.linalg.norm(mel_profiles[i] - mean_v2)), reverse=True
    )
    v2_pure = sorted(
        v2_idx, key=lambda i: float(np.linalg.norm(mel_profiles[i] - mean_v1)), reverse=True
    )
    p1 = mel_profiles[v1_pure[: max(1, (len(v1_pure) + 1) // 2)]].mean(axis=0)
    p2 = mel_profiles[v2_pure[: max(1, (len(v2_pure) + 1) // 2)]].mean(axis=0)
    p1 = p1 / max(float(np.linalg.norm(p1)), 1e-12)
    p2 = p2 / max(float(np.linalg.norm(p2)), 1e-12)
    if float(np.linalg.norm(p1 - p2)) < 0.20:
        return

    basis = np.column_stack([p1, p2])
    candidates: list[int] = []
    for idx in solo_indices.tolist():
        prof = mel_profiles[idx]
        weights, *_ = np.linalg.lstsq(basis, prof, rcond=None)
        weights = np.maximum(0.0, weights)
        w_sum = float(weights.sum())
        if w_sum <= 1e-9:
            continue
        shares = weights / w_sum
        err_both = float(np.linalg.norm(prof - basis @ weights))
        err_1 = float(np.linalg.norm(prof - p1 * float(p1 @ prof)))
        err_2 = float(np.linalg.norm(prof - p2 * float(p2 @ prof)))
        err_single = min(err_1, err_2)
        if min(float(shares[0]), float(shares[1])) >= 0.25 and err_both < 0.78 * err_single:
            candidates.append(idx)

    # Keep at least one solo anchor overall so two pure solo voices never collapse completely.
    if candidates and len(candidates) < len(solo_indices):
        for idx in candidates:
            voice_labels[idx] = BOTH_VOICES


def _merge_spans_with_gap(
    spans: Sequence[TimeSpan], *, merge_gap: float, min_duration: float
) -> list[TimeSpan]:
    """Sort and merge positive-length ``TimeSpan``s across ``merge_gap`` and drop short spans."""
    ordered = sorted(
        (
            (float(s.start), float(s.end))
            for s in spans
            if math.isfinite(s.start) and math.isfinite(s.end) and s.end > s.start
        ),
        key=lambda pair: (pair[0], pair[1]),
    )
    if not ordered:
        return []
    merged: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
    for start_s, end_s in ordered[1:]:
        if start_s <= merged[-1][1] + merge_gap:
            merged[-1][1] = max(merged[-1][1], end_s)
        else:
            merged.append([start_s, end_s])
    return [
        TimeSpan(start=round(max(0.0, s), 3), end=round(e, 3))
        for s, e in merged
        if (e - max(0.0, s)) >= min_duration
    ]


def _polyphonic_spans_from_turns(
    vocal_turns: Sequence[VocalTurn],
    *,
    min_duration: float = 0.75,
    merge_gap: float = 0.30,
) -> list[TimeSpan]:
    """Extract sustained overlapping-voice spans from ``BOTH_VOICES`` and overlapping solo turns."""
    raw: list[TimeSpan] = []
    solo_turns: list[VocalTurn] = []
    for turn in vocal_turns:
        if not (math.isfinite(turn.start) and math.isfinite(turn.end)) or turn.end <= turn.start:
            continue
        if turn.voice == BOTH_VOICES:
            raw.append(TimeSpan(start=turn.start, end=turn.end))
        else:
            solo_turns.append(turn)
    solo_turns.sort(key=lambda t: (t.start, t.end))
    n_solo = len(solo_turns)
    for i, t1 in enumerate(solo_turns):
        for j in range(i + 1, n_solo):
            t2 = solo_turns[j]
            if t2.start >= t1.end:
                break
            if t1.voice == t2.voice:
                continue
            ov_s = max(t1.start, t2.start)
            ov_e = min(t1.end, t2.end)
            if ov_e > ov_s:
                raw.append(TimeSpan(start=ov_s, end=ov_e))
    return _merge_spans_with_gap(raw, merge_gap=merge_gap, min_duration=min_duration)


def _extract_polyphonic_spans(
    r2_smooth: np.ndarray,
    voiced: np.ndarray,
    times: np.ndarray,
    hop: float,
    *,
    threshold: float,
    min_duration: float,
    merge_gap: float,
    min_voiced_frames: int,
    min_poly_ratio: float,
) -> list[TimeSpan]:
    """Convert smoothed polyphony frames into sustained, gap-merged ``TimeSpan``s."""
    poly_frame = voiced & (r2_smooth >= threshold)
    idx = np.flatnonzero(poly_frame)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    run_starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    run_ends = np.concatenate((idx[breaks] + 1, [idx[-1] + 1]))

    merged_runs: list[list[int]] = [[int(run_starts[0]), int(run_ends[0])]]
    for rs, re_idx in zip(run_starts[1:].tolist(), run_ends[1:].tolist()):
        prev_end_t = float(times[merged_runs[-1][1] - 1]) + hop / 2.0
        next_start_t = float(times[rs]) - hop / 2.0
        if next_start_t - prev_end_t <= merge_gap:
            merged_runs[-1][1] = re_idx
        else:
            merged_runs.append([rs, re_idx])

    spans: list[TimeSpan] = []
    for s_idx, e_idx in merged_runs:
        start_t = max(0.0, float(times[s_idx]) - hop / 2.0)
        end_t = float(times[e_idx - 1]) + hop / 2.0
        if end_t - start_t < min_duration:
            continue
        v_count = int(voiced[s_idx:e_idx].sum())
        if v_count < min_voiced_frames:
            continue
        p_count = int(poly_frame[s_idx:e_idx].sum())
        if p_count / float(v_count) < min_poly_ratio:
            continue
        spans.append(TimeSpan(start=round(start_t, 3), end=round(end_t, 3)))
    return spans


def _voiced_coverage_fraction(
    spans: Sequence[TimeSpan], voiced: np.ndarray, times: np.ndarray
) -> float:
    """Fraction of voiced frames falling inside ``spans`` (bounded in ``[0.0, 1.0]``)."""
    total_voiced = int(voiced.sum())
    if total_voiced == 0 or not spans:
        return 0.0
    in_span = np.zeros(len(times), dtype=bool)
    for span in spans:
        lo = max(0, int(np.searchsorted(times, span.start, side="left")))
        hi = min(len(times), int(np.searchsorted(times, span.end, side="right")))
        if hi > lo:
            in_span[lo:hi] = True
    return float((voiced & in_span).sum()) / float(total_voiced)


def _polyphonic_windows_from_comb_frames(
    times: np.ndarray,
    voiced: np.ndarray,
    f0: np.ndarray,
    r2: np.ndarray,
    f0_secondary: np.ndarray,
    *,
    vocal_turns: Sequence[VocalTurn] = (),
    has_multiple_voices: bool = False,
    min_duration: float = 0.75,
    merge_gap: float = 0.30,
    base_threshold: float = 0.35,
    min_voiced_frames: int = 6,
    min_poly_ratio: float = 0.55,
) -> list[TimeSpan]:
    """Derive sustained polyphonic vocal windows from harmonic-comb frames and turns."""
    if not (
        math.isfinite(min_duration)
        and math.isfinite(merge_gap)
        and math.isfinite(base_threshold)
        and math.isfinite(min_poly_ratio)
    ):
        return []
    min_duration = max(0.0, float(min_duration))
    merge_gap = max(0.0, float(merge_gap))
    min_voiced_frames = max(1, int(min_voiced_frames))
    turn_spans = (
        _polyphonic_spans_from_turns(vocal_turns, min_duration=min_duration, merge_gap=merge_gap)
        if has_multiple_voices
        else []
    )
    acoustic_spans: list[TimeSpan] = []
    if len(times) >= 2 and int(voiced.sum()) >= min_voiced_frames:
        hop = float(times[1] - times[0])
        if hop > 0.0:
            safe_f0 = np.where(voiced & (f0 > 0.0), f0, 1.0)
            safe_sec = np.where(voiced & (f0_secondary > 0.0), f0_secondary, safe_f0)
            interval_st = np.abs(12.0 * np.log2(safe_sec / safe_f0))
            # Reject unison/chorus/vibrato (<2 st) and octave doubles (+/-1.2 st of 12 or 24 st).
            valid_interval = (
                voiced
                & (f0 > 0.0)
                & (f0_secondary > 0.0)
                & (interval_st >= 2.0)
                & (np.abs(interval_st - 12.0) >= 1.2)
                & (np.abs(interval_st - 24.0) >= 1.2)
            )
            eff_r2 = np.where(valid_interval, r2, 0.0)
            win_frames = max(3, int(round(0.25 / hop)))
            if win_frames % 2 == 0:
                win_frames += 1
            if win_frames > eff_r2.size:
                win_frames = eff_r2.size if eff_r2.size % 2 == 1 else max(1, eff_r2.size - 1)
            half = win_frames // 2
            padded = np.pad(eff_r2, (half, half), mode="edge")
            r2_smooth = np.median(
                np.lib.stride_tricks.sliding_window_view(padded, win_frames), axis=1
            )

            if has_multiple_voices:
                acoustic_spans = _extract_polyphonic_spans(
                    r2_smooth,
                    voiced,
                    times,
                    hop,
                    threshold=base_threshold,
                    min_duration=min_duration,
                    merge_gap=merge_gap,
                    min_voiced_frames=min_voiced_frames,
                    min_poly_ratio=min_poly_ratio,
                )
            else:
                # Single-singer stacked-vocal protection: anchor against the song's own vocal
                # baseline (p25, then median if coverage >50%) so uniformly stacked pop/rock/R&B
                # mixes stay protected while localized harmony collisions still surface.
                voiced_r2 = r2_smooth[voiced]
                p25 = float(np.percentile(voiced_r2, 25))
                thresh_1 = max(base_threshold, p25 + 0.15)
                acoustic_spans = _extract_polyphonic_spans(
                    r2_smooth,
                    voiced,
                    times,
                    hop,
                    threshold=thresh_1,
                    min_duration=min_duration,
                    merge_gap=merge_gap,
                    min_voiced_frames=min_voiced_frames,
                    min_poly_ratio=min_poly_ratio,
                )
                if _voiced_coverage_fraction(acoustic_spans, voiced, times) > 0.50:
                    med = float(np.median(voiced_r2))
                    thresh_2 = max(base_threshold, med + 0.15)
                    acoustic_spans = _extract_polyphonic_spans(
                        r2_smooth,
                        voiced,
                        times,
                        hop,
                        threshold=thresh_2,
                        min_duration=min_duration,
                        merge_gap=merge_gap,
                        min_voiced_frames=min_voiced_frames,
                        min_poly_ratio=min_poly_ratio,
                    )
                    if _voiced_coverage_fraction(acoustic_spans, voiced, times) > 0.50:
                        acoustic_spans = []

    if has_multiple_voices and turn_spans:
        return _merge_spans_with_gap(
            [*acoustic_spans, *turn_spans], merge_gap=merge_gap, min_duration=min_duration
        )
    return acoustic_spans


def _prepare_vocal_comb_frames(
    samples: np.ndarray,
    sr: int,
    active_windows: Sequence[TimeSpan] | None,
) -> (
    tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[TimeSpan],
    ]
    | None
):
    """Run one shared STFT + harmonic-comb pass for diarization and polyphony detection."""
    if samples.ndim != 1 or samples.size < 2048 or isinstance(sr, bool) or sr < 4000:
        return None
    clean_samples = np.nan_to_num(
        np.asarray(samples, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    clean_samples = _mask_to_windows(clean_samples, sr, active_windows)
    rms, times = rms_envelope(clean_samples, sr)
    peak = float(rms.max()) if rms.size else 0.0
    if not math.isfinite(peak) or peak <= 0.0:
        return None
    raw_phrases = detect_vocal_windows(
        rms, times, threshold_db=-32.0, min_duration=0.25, merge_gap=0.12
    )
    if not raw_phrases:
        return None

    import librosa

    stft_mag = np.abs(librosa.stft(clean_samples, n_fft=2048, hop_length=HOP_LENGTH))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    flatness = librosa.feature.spectral_flatness(S=stft_mag)[0]
    n = min(len(rms), len(times), stft_mag.shape[1], len(flatness))
    if n < 8:
        return None
    rms_n, times_n = rms[:n], times[:n]
    stft_n = stft_mag[:, :n]
    voiced = (rms_n > peak * (10.0 ** (-32.0 / 20.0))) & (flatness[:n] < 0.35)
    f0_n, r2_n, f0_sec_n = _comb_pitch_and_polyphony_detail(stft_n, freqs, voiced)
    voiced &= (f0_n >= 75.0) & (f0_n <= 550.0)
    return rms_n, times_n, stft_n, freqs, voiced, f0_n, r2_n, f0_sec_n, raw_phrases


def _diarize_vocal_turns_from_frames(
    rms_n: np.ndarray,
    times_n: np.ndarray,
    stft_n: np.ndarray,
    voiced: np.ndarray,
    f0_n: np.ndarray,
    r2_n: np.ndarray,
    raw_phrases: Sequence[TimeSpan],
    sr: int,
    *,
    force_two_voices: bool,
    include_single_voice_polyphony: bool,
) -> list[VocalTurn]:
    """Cluster vocal phrases into ``voice_1``, ``voice_2``, and ``both`` using shared STFT/comb."""
    if len(raw_phrases) == 1 and raw_phrases[0].duration < 1.2 and not force_two_voices:
        return []

    import librosa

    mel_fmax = min(5000.0, sr * 0.45)
    mel = np.sqrt(
        librosa.feature.melspectrogram(S=stft_n**2, sr=sr, n_mels=40, fmin=70.0, fmax=mel_fmax)
    )
    mfcc_all = librosa.feature.mfcc(S=librosa.power_to_db(stft_n**2 + 1e-12), n_mfcc=13)
    mfcc = mfcc_all[1:9]
    formant_mfcc = mfcc_all[3:13]

    n = min(len(rms_n), len(times_n), stft_n.shape[1], mel.shape[1], mfcc.shape[1])
    if n < 8:
        return []
    rms_n, times_n, voiced = rms_n[:n], times_n[:n], voiced[:n]
    f0_n, r2_n = f0_n[:n], r2_n[:n]
    mfcc_n, formant_n, mel_n = mfcc[:, :n], formant_mfcc[:, :n], mel[:, :n]
    mel_norms = np.maximum(np.linalg.norm(mel_n, axis=0, keepdims=True), 1e-12)
    mel_unit = mel_n / mel_norms

    log_f0 = np.log2(np.clip(f0_n, 75.0, 550.0))
    hop = float(times_n[1] - times_n[0])

    phrases: list[
        tuple[float, float, float, np.ndarray, np.ndarray, float, float, np.ndarray, float]
    ] = []
    for span in raw_phrases:
        s_idx = max(0, int(np.searchsorted(times_n, span.start, side="left")))
        e_idx = min(n, int(np.searchsorted(times_n, span.end, side="right")))
        for sub_s, sub_e in _split_phrase_voice_changes(
            s_idx, e_idx, rms_n, voiced, log_f0, r2_n, mfcc_n, mel_unit, sr
        ):
            v_mask = voiced[sub_s:sub_e]
            if int(v_mask.sum()) < 4:
                continue
            sub_start = max(0.0, float(times_n[sub_s]) - hop / 2)
            sub_end = float(times_n[sub_e - 1]) + hop / 2
            if sub_end - sub_start < 0.25:
                continue
            oct_med = float(np.median(log_f0[sub_s:sub_e][v_mask]))
            hz_med = float(np.median(f0_n[sub_s:sub_e][v_mask]))
            r2_med = float(np.median(r2_n[sub_s:sub_e][v_mask]))
            rms_med = float(np.median(rms_n[sub_s:sub_e][v_mask]))
            mfcc_med = np.median(mfcc_n[:, sub_s:sub_e][:, v_mask], axis=1)
            formant_med = np.median(formant_n[:, sub_s:sub_e][:, v_mask], axis=1)
            prof_med = np.median(mel_unit[:, sub_s:sub_e][:, v_mask], axis=1)
            prof_med = prof_med / max(float(np.linalg.norm(prof_med)), 1e-12)
            phrases.append(
                (
                    sub_start,
                    sub_end,
                    oct_med,
                    mfcc_med,
                    prof_med,
                    r2_med,
                    hz_med,
                    formant_med,
                    rms_med,
                )
            )

    if not phrases:
        return []

    durs = np.array([p[1] - p[0] for p in phrases], dtype=np.float64)
    total_dur = float(durs.sum())
    poly_mask = np.array([p[5] >= 0.25 for p in phrases], dtype=bool)
    solo_indices = np.flatnonzero(~poly_mask)

    voice_labels = [""] * len(phrases)
    for idx in np.flatnonzero(poly_mask).tolist():
        voice_labels[idx] = BOTH_VOICES

    solo_dur_total = float(durs[solo_indices].sum()) if len(solo_indices) else 0.0
    can_split_solo = len(solo_indices) >= 2 and (
        force_two_voices or solo_dur_total >= 0.25 * total_dur
    )
    solo_clusters = (
        _cluster_two_solo_voices(
            np.array([phrases[i][2] for i in solo_indices], dtype=np.float64),
            np.array([phrases[i][3] for i in solo_indices], dtype=np.float64),
            durs[solo_indices],
            force_two_voices=force_two_voices,
            formant_mfcc=np.array([phrases[i][7] for i in solo_indices], dtype=np.float64),
            rms_vals=np.array([phrases[i][8] for i in solo_indices], dtype=np.float64),
        )
        if can_split_solo
        else None
    )

    if solo_clusters is not None:
        for local_i, phrase_idx in enumerate(solo_indices.tolist()):
            voice_labels[phrase_idx] = solo_clusters[local_i]
        mel_profiles = np.array([p[4] for p in phrases], dtype=np.float64)
        _relabel_octave_unison_phrases(solo_indices, voice_labels, mel_profiles)
    elif poly_mask.all():
        if float(np.median([p[5] for p in phrases])) < 0.30:
            return []
    elif (
        (force_two_voices or include_single_voice_polyphony)
        and poly_mask.any()
        and (~poly_mask).any()
    ):
        poly_dur = float(durs[poly_mask].sum())
        solo_dur = float(durs[~poly_mask].sum())
        if min(poly_dur, solo_dur) < min(0.8, 0.12 * total_dur):
            return []
        for idx in solo_indices.tolist():
            voice_labels[idx] = "voice_1"
    else:
        return []

    merged: list[tuple[float, float, str, list[tuple[float, float]]]] = []
    for (p_start, p_end, _oct, _mfcc, _prof, _r2, hz_med, _fm, _rms), voice in zip(
        phrases, voice_labels
    ):
        dur = p_end - p_start
        if merged and merged[-1][2] == voice and p_start - merged[-1][1] <= 0.6:
            prev_s, _prev_e, prev_v, hz_weights = merged[-1]
            hz_weights.append((hz_med, dur))
            merged[-1] = (prev_s, p_end, prev_v, hz_weights)
        else:
            merged.append((p_start, p_end, voice, [(hz_med, dur)]))

    return [
        VocalTurn(
            start=round(s, 3),
            end=round(e, 3),
            voice=v,
            median_f0_hz=(
                None
                if v == BOTH_VOICES
                else round(sum(h * w for h, w in hw) / max(sum(w for _, w in hw), 1e-9), 1)
            ),
        )
        for s, e, v, hw in merged
    ]


def detect_vocal_turns(
    samples: np.ndarray,
    sr: int = ANALYSIS_SR,
    *,
    force_two_voices: bool = False,
    active_windows: Sequence[TimeSpan] | None = None,
    include_single_voice_polyphony: bool = False,
) -> list[VocalTurn]:
    """Diarize singing into ``voice_1`` (solo low), ``voice_2`` (solo high), and ``both``.

    Combines a gated harmonic-comb pitch & polyphony detector (catching simultaneous harmony and
    counter-melody) with vocal-tract MFCC clustering and non-negative spectral mixture fitting
    (catching octave unison). When ``active_windows`` is given (e.g. word-filtered vocal windows),
    audio outside those spans is masked out so instrumental stem bleed (strings, erhu, synth leads)
    cannot be clustered as a second vocalist. Returns ``[]`` on single-singer or silent tracks:
    when only one solo vocalist is found (no ``voice_2`` cluster), mixed solo/polyphonic phrases
    reflect layered harmonies, vocal doubles, or stem bleed on a solo singer unless
    ``force_two_voices`` or ``include_single_voice_polyphony`` is set.
    """
    prepared = _prepare_vocal_comb_frames(samples, sr, active_windows)
    if prepared is None:
        return []
    rms_n, times_n, stft_n, _freqs, voiced, f0_n, r2_n, _f0_sec_n, raw_phrases = prepared
    return _diarize_vocal_turns_from_frames(
        rms_n,
        times_n,
        stft_n,
        voiced,
        f0_n,
        r2_n,
        raw_phrases,
        sr,
        force_two_voices=force_two_voices,
        include_single_voice_polyphony=include_single_voice_polyphony,
    )


def detect_polyphonic_vocal_windows(
    samples: np.ndarray,
    sr: int = ANALYSIS_SR,
    *,
    active_windows: Sequence[TimeSpan] | None = None,
    vocal_turns: Sequence[VocalTurn] = (),
    has_multiple_voices: bool = False,
    min_duration: float = 0.75,
    merge_gap: float = 0.30,
    base_threshold: float = 0.35,
    min_voiced_frames: int = 6,
    min_poly_ratio: float = 0.55,
) -> list[TimeSpan]:
    """Detect sustained overlapping-voice windows while protecting stacked single-singer mixes.

    Uses the gated harmonic comb's secondary pitch to reject unison/chorus detuning (``< 2.0 st``)
    and octave doubles (``12 +/- 1.2 st``, ``24 +/- 1.2 st``), smooths ``r2`` with a ~0.25 s
    rolling median, and enforces sustained duration and voiced-frame consistency. On single-singer
    tracks (``has_multiple_voices=False``), thresholds adapt to the track's own ``p25``/``median``
    vocal baseline so uniformly double-tracked or harmony-stacked songs do not lose lip-sync.
    On multi-voice tracks, merges acoustic windows with ``BOTH_VOICES`` turns and overlapping
    distinct solo turns.
    """
    if not (
        math.isfinite(min_duration)
        and math.isfinite(merge_gap)
        and math.isfinite(base_threshold)
        and math.isfinite(min_poly_ratio)
    ):
        return []
    safe_min_dur = max(0.0, float(min_duration))
    safe_merge_gap = max(0.0, float(merge_gap))
    prepared = _prepare_vocal_comb_frames(samples, sr, active_windows)
    if prepared is None:
        return (
            _polyphonic_spans_from_turns(
                vocal_turns, min_duration=safe_min_dur, merge_gap=safe_merge_gap
            )
            if has_multiple_voices
            else []
        )
    _rms_n, times_n, _stft_n, _freqs, voiced, f0_n, r2_n, f0_sec_n, _raw_phrases = prepared
    return _polyphonic_windows_from_comb_frames(
        times_n,
        voiced,
        f0_n,
        r2_n,
        f0_sec_n,
        vocal_turns=vocal_turns,
        has_multiple_voices=has_multiple_voices,
        min_duration=min_duration,
        merge_gap=merge_gap,
        base_threshold=base_threshold,
        min_voiced_frames=min_voiced_frames,
        min_poly_ratio=min_poly_ratio,
    )


def _detect_vocal_turns_and_polyphonic_windows(
    samples: np.ndarray,
    sr: int = ANALYSIS_SR,
    *,
    force_two_voices: bool = False,
    active_windows: Sequence[TimeSpan] | None = None,
) -> tuple[list[VocalTurn], list[TimeSpan]]:
    """Compute diarized ``vocal_turns`` and ``polyphonic_windows`` in one shared STFT/comb pass."""
    prepared = _prepare_vocal_comb_frames(samples, sr, active_windows)
    if prepared is None:
        return [], []
    rms_n, times_n, stft_n, _freqs, voiced, f0_n, r2_n, f0_sec_n, raw_phrases = prepared
    vocal_turns = _diarize_vocal_turns_from_frames(
        rms_n,
        times_n,
        stft_n,
        voiced,
        f0_n,
        r2_n,
        raw_phrases,
        sr,
        force_two_voices=force_two_voices,
        include_single_voice_polyphony=False,
    )
    solo_voices = {t.voice for t in vocal_turns if t.voice != BOTH_VOICES}
    is_pure_ensemble = bool(vocal_turns) and not solo_voices
    has_multiple_voices = force_two_voices or len(solo_voices) >= 2 or is_pure_ensemble
    polyphonic_windows = _polyphonic_windows_from_comb_frames(
        times_n,
        voiced,
        f0_n,
        r2_n,
        f0_sec_n,
        vocal_turns=vocal_turns,
        has_multiple_voices=has_multiple_voices,
    )
    return vocal_turns, polyphonic_windows


def estimate_vocal_pitch_hz(
    vocals: np.ndarray,
    sr: int = ANALYSIS_SR,
    *,
    active_windows: Sequence[TimeSpan] | None = None,
) -> float | None:
    """Return the median voiced fundamental frequency (Hz) of a vocal track, or None if silent."""
    if (
        vocals.ndim != 1
        or vocals.size == 0
        or isinstance(sr, bool)
        or sr < 12000
        or not np.isfinite(vocals).all()
    ):
        return None
    import librosa

    masked = _mask_to_windows(np.asarray(vocals, dtype=np.float32), sr, active_windows)
    rms = librosa.feature.rms(y=masked, frame_length=2048, hop_length=512)[0]
    peak_rms = float(np.max(rms)) if rms.size else 0.0
    if peak_rms < 1e-4:
        return None
    f0 = librosa.yin(masked, fmin=70.0, fmax=700.0, sr=sr, frame_length=2048, hop_length=512)
    n = min(len(rms), len(f0))
    active = (
        (rms[:n] >= peak_rms * 0.08) & np.isfinite(f0[:n]) & (f0[:n] >= 75.0) & (f0[:n] <= 650.0)
    )
    voiced = f0[:n][active]
    if voiced.size < 10:
        return None
    return round(float(np.median(voiced)), 1)


def describe_vocal_register(
    turns: Sequence[VocalTurn], solo_f0_hz: float | None = None
) -> str | None:
    """Summarize the detected acoustic vocal register for style/bible casting cues."""
    by_voice: dict[str, list[float]] = {}
    for turn in turns:
        if turn.voice != BOTH_VOICES and turn.median_f0_hz is not None and turn.median_f0_hz > 0:
            by_voice.setdefault(turn.voice, []).append(turn.median_f0_hz)
    if len(by_voice) >= 2:
        meds = sorted((float(np.median(vals)), voice) for voice, vals in by_voice.items() if vals)
        if len(meds) >= 2:
            low_hz, high_hz = meds[0][0], meds[-1][0]
            return (
                f"2 vocal registers (lower register ~{low_hz:.0f} Hz, "
                f"higher register ~{high_hz:.0f} Hz)"
            )
    solo_vals = [v for vals in by_voice.values() for v in vals]
    f0 = float(np.median(solo_vals)) if solo_vals else solo_f0_hz
    if f0 is None or f0 <= 0:
        return None
    if f0 < 175.0:
        return (
            f"low male vocal register (baritone/bass, ~{f0:.0f} Hz median pitch — male vocalist(s) "
            "unless the lyrics, style brief, or audio clearly indicate otherwise)"
        )
    if f0 >= 235.0:
        return (
            f"high female vocal register (soprano/mezzo/alto, ~{f0:.0f} Hz median pitch — female "
            "vocalist(s) unless the lyrics, style brief, or audio clearly indicate otherwise)"
        )
    return f"mid vocal register (~{f0:.0f} Hz median pitch — tenor male or contralto female)"


def bar_intensity(
    rms: np.ndarray, times: np.ndarray, bars: list[float], duration: float
) -> list[float]:
    """Mean loudness of each bar, scaled so the loudest bar is 1.0."""
    if not bars:
        return []
    edges = [*bars, duration]
    means = []
    for start, end in zip(edges[:-1], edges[1:]):
        mask = (times >= start) & (times < end)
        means.append(float(rms[mask].mean()) if mask.any() else 0.0)
    peak = max(means)
    return [round(m / peak, 3) if peak > 0 else 0.0 for m in means]


def _estimate_key_mode(
    chroma_mean: np.ndarray,
) -> tuple[str | None, Literal["major", "minor"] | None]:
    """Estimate musical key and mode via Krumhansl-Schmuckler profile correlation."""
    chroma_avg = float(np.mean(chroma_mean))
    if not math.isfinite(chroma_avg) or chroma_avg <= 1e-12:
        return None, None
    chroma_contrast = float(np.std(chroma_mean)) / chroma_avg
    if not math.isfinite(chroma_contrast) or chroma_contrast < _MIN_CHROMA_CONTRAST:
        return None, None
    centered = chroma_mean.astype(np.float64) - chroma_avg
    norm = float(np.linalg.norm(centered))
    if not math.isfinite(norm) or norm <= 1e-9:
        return None, None
    vec = centered / norm

    best_corr = -1.0
    best_key: str | None = None
    best_mode: Literal["major", "minor"] | None = None
    mode_profiles: tuple[tuple[Literal["major", "minor"], np.ndarray], ...] = (
        ("major", _KRUMHANSL_MAJOR),
        ("minor", _KRUMHANSL_MINOR),
    )
    for mode_name, raw_profile in mode_profiles:
        prof = raw_profile - float(np.mean(raw_profile))
        prof = prof / float(np.linalg.norm(prof))
        for tonic, pitch_name in enumerate(_PITCH_CLASSES):
            corr = float(np.dot(vec, np.roll(prof, tonic)))
            if corr > best_corr:
                best_corr = corr
                best_key = f"{pitch_name} {mode_name}"
                best_mode = mode_name
    if best_corr < _MIN_KEY_CORRELATION:
        return None, None
    return best_key, best_mode


def _brightness_label(centroid_hz: float) -> Literal["dark", "warm", "balanced", "bright"]:
    if centroid_hz < 1200.0:
        return "dark"
    if centroid_hz < 2000.0:
        return "warm"
    if centroid_hz < 3200.0:
        return "balanced"
    return "bright"


def _percussiveness_label(
    ratio: float,
) -> Literal["ambient", "melodic", "balanced", "rhythmic", "percussive"]:
    if ratio < 0.12:
        return "ambient"
    if ratio < 0.25:
        return "melodic"
    if ratio < 0.45:
        return "balanced"
    if ratio < 0.65:
        return "rhythmic"
    return "percussive"


def _dynamic_range_label(dr_db: float) -> Literal["flat", "moderate", "dynamic", "cinematic"]:
    if dr_db < 6.0:
        return "flat"
    if dr_db < 12.0:
        return "moderate"
    if dr_db < 18.0:
        return "dynamic"
    return "cinematic"


_MAX_FEATURE_SECONDS = 180.0


def _bounded_mono(mix: np.ndarray, sr: int) -> np.ndarray:
    """Return a finite 1D float32 array bounded to at most ``_MAX_FEATURE_SECONDS``."""
    arr = np.asarray(mix, dtype=np.float32)
    if arr.ndim > 1:
        # Downmix (channels, samples) or (samples, channels) to mono.
        axis = 0 if arr.shape[0] <= arr.shape[-1] else -1
        arr = np.mean(arr, axis=axis, dtype=np.float32)
    arr = np.nan_to_num(arr.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    max_samples = int(_MAX_FEATURE_SECONDS * sr)
    if arr.size <= max_samples or max_samples < 768:
        return arr
    # Sample three equal windows (opening, middle, closing) for O(1) memory on long tracks.
    seg = max_samples // 3
    mid = (arr.size - seg) // 2
    return np.concatenate([arr[:seg], arr[mid : mid + seg], arr[-seg:]])


_SUSTAIN_MIN_SECONDS = 2.0
_SUSTAIN_MAX_DIP_SECONDS = 0.14
_SUSTAIN_ATTACK_GRACE_SECONDS = 0.25
_SUSTAIN_ONSET_MIN_GAP_SECONDS = 0.12
_SUSTAIN_MERGE_GAP_SECONDS = 0.15


def detect_vocal_sustains(
    vocals: np.ndarray,
    sr: int = ANALYSIS_SR,
    *,
    words: Sequence[object] = (),
    active_windows: Sequence[TimeSpan] | None = None,
    min_duration: float = _SUSTAIN_MIN_SECONDS,
) -> list[VocalSustainSpan]:
    """Detect sustained held vocal notes (steady vocal energy with low articulation onset rate).

    Combines vocal-stem RMS continuity and vibrato-invariant coarse spectral/RMS articulation
    flux with optional timed-word spans so long belted vowels (>= ``min_duration``) are flagged
    while rapid articulated lyrics and silent/low-level stem bleed are excluded.
    """
    if (
        isinstance(min_duration, bool)
        or not math.isfinite(min_duration)
        or min_duration <= 0.0
        or isinstance(sr, bool)
        or sr <= 0
    ):
        return []
    arr = np.asarray(vocals, dtype=np.float32)
    if arr.ndim > 2:
        return []
    if arr.ndim == 2:
        axis = 0 if arr.shape[0] <= arr.shape[-1] else -1
        arr = np.mean(arr, axis=axis, dtype=np.float32)
    clean = np.nan_to_num(arr.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if clean.size < 512:
        return []
    duration = clean.size / float(sr)
    if duration < min_duration:
        return []

    rms, times = rms_envelope(clean, sr=sr)
    if rms.size < 4:
        return []

    frame_dt = HOP_LENGTH / float(sr)
    win_mask = np.ones_like(rms, dtype=bool)
    if active_windows is not None:
        win_mask = np.zeros_like(rms, dtype=bool)
        for win in active_windows:
            win_mask |= (times >= win.start - frame_dt) & (times <= win.end + frame_dt)

    # -60 dBFS (1e-3) floor matches detect_vocal_windows and rejects Demucs stem bleed;
    # compute peak_rms over active audible frames so sparse vocal hooks stay detectable.
    audible = (rms >= 1e-3) & win_mask
    if not audible.any():
        return []
    peak_rms = float(np.percentile(rms[audible], 95))
    if not math.isfinite(peak_rms) or peak_rms < 1e-3:
        return []

    active = (rms >= max(peak_rms * 0.16, 1e-3)) & win_mask

    # Bridge brief vibrato micro-dips <= _SUSTAIN_MAX_DIP_SECONDS.
    max_dip_frames = max(1, int(round(_SUSTAIN_MAX_DIP_SECONDS / frame_dt)))
    bridged = active.copy()
    gap_start: int | None = None
    for idx in range(bridged.size):
        if bridged[idx]:
            if gap_start is not None and (idx - gap_start) <= max_dip_frames:
                bridged[gap_start:idx] = True
            gap_start = None
        elif idx > 0 and bridged[idx - 1]:
            gap_start = idx

    import librosa
    from scipy.ndimage import uniform_filter1d

    # Gain-normalize to a consistent active RMS (~0.25) and measure articulation on coarse
    # 16-mel bands smoothed over ~115ms (~1 vibrato half-cycle). Wide mel bins absorb normal
    # +-50-90 cent vocal vibrato without shattering sustained notes while preserving syllable
    # consonants, vowel shifts, and re-attacks.
    norm_clean = np.clip(clean * (0.25 / max(peak_rms, 1e-6)), -4.0, 4.0).astype(np.float32)
    fmax = min(8000.0, float(sr) * 0.49)
    fmin = min(100.0, fmax * 0.25)
    n_fft = min(2048, max(256, 1 << (clean.size.bit_length() - 1)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        mel_s = librosa.feature.melspectrogram(
            y=norm_clean,
            sr=sr,
            n_fft=n_fft,
            hop_length=HOP_LENGTH,
            n_mels=16,
            fmin=fmin,
            fmax=fmax,
        )
        rms_norm = librosa.feature.rms(y=norm_clean, frame_length=n_fft, hop_length=HOP_LENGTH)[0]

    smooth_frames = max(3, int(round(0.115 / frame_dt)))
    lag = max(1, int(round(0.046 / frame_dt)))
    log_s = np.log1p(10.0 * mel_s)
    smooth_s = uniform_filter1d(log_s, size=smooth_frames, axis=1, mode="nearest")
    if smooth_s.shape[1] > lag:
        mel_flux = np.pad(
            np.mean(np.maximum(0.0, smooth_s[:, lag:] - smooth_s[:, :-lag]), axis=0),
            (lag, 0),
        )
    else:
        mel_flux = np.zeros(smooth_s.shape[1], dtype=np.float64)
    log_r = np.log1p(25.0 * rms_norm)
    if log_r.size > lag:
        rms_flux = np.pad(np.maximum(0.0, log_r[lag:] - log_r[:-lag]), (lag, 0))
    else:
        rms_flux = np.zeros(log_r.size, dtype=np.float64)

    n_common = min(mel_flux.size, rms_flux.size, rms.size)
    onset_env = mel_flux[:n_common] + 0.8 * rms_flux[:n_common]
    rms = rms[:n_common]
    times = times[:n_common]
    bridged = bridged[:n_common]
    if not bridged.any():
        return []

    onset_ref = float(np.percentile(onset_env[bridged], 95))
    onset_thresh = max(onset_ref * 0.45, 0.35)
    min_gap_frames = max(1, int(round(_SUSTAIN_ONSET_MIN_GAP_SECONDS / frame_dt)))

    # Local articulation peaks above onset_thresh.
    strong_peaks: list[int] = []
    for i in range(1, onset_env.size - 1):
        if (
            bridged[i]
            and onset_env[i] >= onset_thresh
            and onset_env[i] >= onset_env[i - 1]
            and onset_env[i] >= onset_env[i + 1]
            and (not strong_peaks or (i - strong_peaks[-1]) >= min_gap_frames)
        ):
            strong_peaks.append(i)

    parsed_words: list[tuple[float, float, str]] = []
    for w in words:
        ws = getattr(w, "start", None)
        we = getattr(w, "end", None)
        wt = str(getattr(w, "word", "") or "").strip()
        if (
            isinstance(ws, (int, float))
            and not isinstance(ws, bool)
            and isinstance(we, (int, float))
            and not isinstance(we, bool)
            and math.isfinite(float(ws))
            and math.isfinite(float(we))
            and float(we) > float(ws)
        ):
            parsed_words.append((float(ws), float(we), wt[:80]))

    def _span_energy(s0: float, s1: float) -> float:
        mask = (times >= s0) & (times <= s1)
        if not mask.any():
            return 0.0
        return round(min(1.0, max(0.0, float(np.max(rms[mask])) / max(peak_rms, 1e-6))), 4)

    def _is_dense_words(a: float, b: float) -> bool:
        interior_words = [w for w in parsed_words if (a + 0.15) <= w[0] <= (b - 0.15)]
        return len(interior_words) >= 3 and (len(interior_words) / max(b - a, 1e-6)) > 1.0

    candidates: list[tuple[float, float, float, str]] = []

    # 1. Acoustic continuous low-onset vocal runs.
    run_start: int | None = None
    for idx in range(bridged.size + 1):
        is_on = idx < bridged.size and bool(bridged[idx])
        if is_on and run_start is None:
            run_start = idx
        elif not is_on and run_start is not None:
            run_end = idx - 1
            t_run_start = float(times[run_start])
            t_run_end = min(duration, float(times[run_end]) + frame_dt)
            if (t_run_end - t_run_start) >= min_duration:
                # Split the active run on strong articulation peaks (ignoring opening attack).
                split_points = [t_run_start]
                for pk in strong_peaks:
                    if run_start <= pk <= run_end:
                        t_pk = float(times[pk])
                        if (t_pk - t_run_start) > _SUSTAIN_ATTACK_GRACE_SECONDS:
                            split_points.append(t_pk)
                split_points.append(t_run_end)
                for a, b in zip(split_points[:-1], split_points[1:]):
                    if (b - a) < min_duration or _is_dense_words(a, b):
                        continue
                    overlapping = [w for w in parsed_words if w[1] > a and w[0] < b]
                    best_word = (
                        max(overlapping, key=lambda w: min(w[1], b) - max(w[0], a))[2]
                        if overlapping
                        else ""
                    )
                    energy = _span_energy(a, b)
                    if energy >= 0.15:
                        candidates.append((a, b, energy, best_word))
            run_start = None

    # 2. Direct single-word sustained holds from word alignment, trimmed to continuous audible
    # vocal runs inside ``bridged`` so stretched Whisper timestamps over trailing silence never
    # trigger false sustains.
    for ws, we, wt in parsed_words:
        if (we - ws) < min_duration:
            continue
        c0 = max(0.0, ws)
        c1 = min(duration, we)
        if (c1 - c0) < min_duration:
            continue
        i0 = int(np.searchsorted(times, c0 - frame_dt * 0.5, side="left"))
        i1 = int(np.searchsorted(times, c1 + frame_dt * 0.5, side="right"))
        w_start: int | None = None
        for idx in range(i0, i1 + 1):
            is_on = idx < i1 and idx < bridged.size and bool(bridged[idx])
            if is_on and w_start is None:
                w_start = idx
            elif not is_on and w_start is not None:
                w_end = idx - 1
                a = max(c0, float(times[w_start]))
                b = min(c1, float(times[w_end]) + frame_dt)
                if (b - a) >= min_duration and not _is_dense_words(a, b):
                    energy = _span_energy(a, b)
                    if energy >= 0.15:
                        candidates.append((a, b, energy, wt))
                w_start = None

    if not candidates:
        return []
    candidates.sort(key=lambda item: (item[0], item[1]))
    merged: list[list[object]] = []
    for c0, c1, energy, word in candidates:
        if merged and c0 <= float(merged[-1][1]) + _SUSTAIN_MERGE_GAP_SECONDS:  # type: ignore[arg-type]
            merged[-1][1] = max(float(merged[-1][1]), c1)  # type: ignore[arg-type]
            merged[-1][2] = max(float(merged[-1][2]), energy)  # type: ignore[arg-type]
            if not merged[-1][3] and word:
                merged[-1][3] = word
        else:
            merged.append([c0, c1, energy, word])

    out: list[VocalSustainSpan] = []
    for item in merged:
        s0 = round(max(0.0, float(item[0])), 3)  # type: ignore[arg-type]
        s1 = round(min(duration, float(item[1])), 3)  # type: ignore[arg-type]
        if (s1 - s0) >= min_duration:
            out.append(
                VocalSustainSpan(
                    start=s0,
                    end=s1,
                    peak_energy=float(item[2]),  # type: ignore[arg-type]
                    word=str(item[3]),
                )
            )
    return out


def analyze_musical_features(
    mix: np.ndarray,
    sr: int = ANALYSIS_SR,
    *,
    tempo_bpm: float | None = None,
    harmonic_mix: np.ndarray | None = None,
) -> MusicalFeatures:
    """Measure key/mode, timbral brightness, percussiveness, dynamics, and onset density."""
    if mix.size == 0 or sr <= 0:
        return MusicalFeatures()
    clean = _bounded_mono(mix, sr)
    if clean.size < 256:
        return MusicalFeatures()
    peak = float(np.max(np.abs(clean)))
    if not math.isfinite(peak) or peak < 1e-6:
        return MusicalFeatures()
    clean = clean / np.float32(peak)

    import librosa

    n_fft = min(2048, max(256, 1 << int(math.floor(math.log2(clean.size)))))
    mag = np.abs(librosa.stft(clean, n_fft=n_fft, hop_length=HOP_LENGTH))
    if mag.size == 0:
        return MusicalFeatures()

    frame_rms = librosa.feature.rms(S=mag, frame_length=n_fft)[0]
    peak_rms = float(np.max(frame_rms)) if frame_rms.size else 0.0
    if not math.isfinite(peak_rms) or peak_rms <= 1e-9:
        return MusicalFeatures()
    active = frame_rms > (peak_rms * 0.01)
    if not active.any():
        active = np.ones_like(frame_rms, dtype=bool)

    chroma_source_power = mag**2
    chroma_active = active
    if harmonic_mix is not None and harmonic_mix.size >= 256:
        h_clean = _bounded_mono(harmonic_mix, sr)
        h_peak = float(np.max(np.abs(h_clean))) if h_clean.size else 0.0
        if math.isfinite(h_peak) and h_peak >= 1e-6:
            h_clean = h_clean / np.float32(h_peak)
            h_mag = np.abs(librosa.stft(h_clean, n_fft=n_fft, hop_length=HOP_LENGTH))
            if h_mag.size > 0:
                h_rms = librosa.feature.rms(S=h_mag, frame_length=n_fft)[0]
                h_peak_rms = float(np.max(h_rms)) if h_rms.size else 0.0
                if math.isfinite(h_peak_rms) and h_peak_rms > 1e-9:
                    h_active = h_rms > (h_peak_rms * 0.01)
                    chroma_source_power = h_mag**2
                    chroma_active = h_active if h_active.any() else np.ones_like(h_rms, dtype=bool)

    chroma = librosa.feature.chroma_stft(
        S=chroma_source_power[:, chroma_active], sr=sr, n_fft=n_fft, tuning=0.0
    )
    key, mode = _estimate_key_mode(np.mean(chroma, axis=1))

    centroids = librosa.feature.spectral_centroid(S=mag, sr=sr)[0]
    centroid_hz = float(np.median(centroids[active]))
    if not math.isfinite(centroid_hz) or centroid_hz < 0.0:
        centroid_hz = 0.0
    brightness = _brightness_label(centroid_hz)

    harm, perc = librosa.decompose.hpss(mag)
    e_harm = float(np.sum(harm.astype(np.float64) ** 2))
    e_perc = float(np.sum(perc.astype(np.float64) ** 2))
    e_total = e_harm + e_perc
    perc_ratio = max(0.0, min(1.0, e_perc / e_total)) if e_total > 1e-12 else 0.0
    percussiveness = _percussiveness_label(perc_ratio)

    active_rms = np.maximum(frame_rms[active].astype(np.float64), 1e-10)
    rms_db = 20.0 * np.log10(active_rms / peak_rms)
    dr_db = max(0.0, float(np.percentile(rms_db, 95) - np.percentile(rms_db, 15)))
    if not math.isfinite(dr_db):
        dr_db = 0.0
    dynamic_range = _dynamic_range_label(dr_db)

    duration = clean.size / float(sr)
    onset_env = librosa.onset.onset_strength(y=clean, sr=sr, hop_length=HOP_LENGTH)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=HOP_LENGTH)
    onset_density = (len(onsets) / duration) if duration > 0 else 0.0
    if not math.isfinite(onset_density) or onset_density < 0.0:
        onset_density = 0.0

    parts: list[str] = []
    if key:
        parts.append(key)
    parts.append(f"{brightness} timbre")
    parts.append(f"{percussiveness} texture")
    parts.append(f"{dynamic_range} range ({dr_db:.1f} dB)")
    if onset_density > 0:
        parts.append(f"{onset_density:.1f} onsets/s")
    if tempo_bpm is not None and math.isfinite(tempo_bpm) and tempo_bpm > 0:
        parts.append(f"~{tempo_bpm:.0f} BPM")

    return MusicalFeatures(
        key=key,
        mode=mode,
        camelot=camelot_key(key),
        brightness=brightness,
        spectral_centroid_hz=round(centroid_hz, 1),
        percussiveness=percussiveness,
        percussive_ratio=round(perc_ratio, 3),
        dynamic_range=dynamic_range,
        dynamic_range_db=round(dr_db, 1),
        onset_density=round(onset_density, 2),
        summary=", ".join(parts),
    )


def analyze_project(
    project: Project,
    *,
    transcriber: lyrics_mod.Transcriber | None = None,
) -> Analysis:
    """Analyze the project's mix and stems and return the result.

    Writes the Stage 1 ``blind_gut_profile.json`` sidecar alongside ``analysis.json`` when
    using ``LocalStateStore``; ``analysis.json`` itself is persisted by the caller.
    """
    inputs, video = project.config.inputs, project.config.video
    require_vocals = project.config.planning.video_style is VideoStyle.LIPSYNC
    mix_path = project.input_path(inputs.mix, "mix")
    blind_gut: BlindGutProfile | None = None
    try:
        blind_gut = blind_gut_mod.analyze_blind_gut(mix_path)
    except Exception as exc:  # noqa: BLE001
        log.warning("Skipped blind gut pass on %s: %s", mix_path.name, exc)
    else:
        log.info(
            "Blind gut pass: %d gravity anchor(s), %d fatigue zone(s)",
            len(blind_gut.emotional_gravity_anchors),
            len(blind_gut.fatigue_zones),
        )
    mix = load_mono(mix_path)
    vocals_path = project.path(inputs.vocals) if inputs.vocals else None
    if require_vocals:
        vocals: np.ndarray | None = load_mono(project.input_path(inputs.vocals, "vocals"))
    elif vocals_path is not None and vocals_path.is_file():
        vocals = load_mono(vocals_path)
    else:
        vocals = None
    duration = len(mix) / ANALYSIS_SR

    lyrics_candidate = project.path(inputs.lyrics) if inputs.lyrics else None
    if require_vocals:
        lyrics_path: Path | None = project.input_path(inputs.lyrics, "lyrics")
    elif lyrics_candidate is not None and lyrics_candidate.is_file():
        lyrics_path = lyrics_candidate
    else:
        lyrics_path = None

    try:
        lyrics_raw = lyrics_path.read_text("utf-8-sig") if lyrics_path is not None else ""
    except (OSError, UnicodeDecodeError) as exc:
        # Same clean error `plan` gives for this file; unhandled, a stray non-UTF-8 byte (a
        # lyrics file saved as Latin-1/CP1252) crashed `analyze` with a traceback.
        raise ConfigError(f"Could not read lyrics file {lyrics_path}: {exc}") from exc
    if lyrics_path is not None and tuning_mod.is_starter_input_text(lyrics_raw, "lyrics.txt"):
        log.info(
            "Ignoring unmodified starter %s; treating track as having no provided lyrics.",
            lyrics_path.name,
        )
        lyrics_raw = ""
    tags_inferred = lyrics_mod.lyrics_tags_inferred(lyrics_path, lyrics_raw)
    if tags_inferred:
        log.info(
            "lyrics.txt tags were derived by `mvd prepare`; audio voice turns outweigh them "
            "(edit the file to make its tags authoritative)"
        )
    lyrics_for_tuning = lyrics_raw
    _, style_for_tuning = tuning_mod.read_optional_project_inputs(project)
    pre_profile = tuning_mod.profile_track(
        lyrics_text=lyrics_for_tuning,
        style_text=style_for_tuning,
        title_hint=project.config.title,
    )
    effective_beats_per_bar = video.beats_per_bar
    if (
        project.config.auto_tune
        and video.beats_per_bar == 4
        and pre_profile.beats_per_bar_hint not in (None, 4)
    ):
        effective_beats_per_bar = pre_profile.beats_per_bar_hint
        log.info(
            "Auto-tuned video.beats_per_bar: %d -> %d (meter cue in style/lyrics)",
            video.beats_per_bar,
            effective_beats_per_bar,
        )

    stems_dir = project.path(inputs.stems_dir) if inputs.stems_dir.strip() else None
    discovered_stems = (
        stem_pack_mod.discover_stems(stems_dir)
        if stems_dir is not None and stems_dir != project.root
        else []
    )
    if discovered_stems:
        log.info(
            "Discovered %d stem(s) in %s: %s",
            len(discovered_stems),
            inputs.stems_dir,
            ", ".join(f"{s.name} ({s.role})" for s in discovered_stems),
        )

    # Drums/percussion stems give the cleanest beat grid; fall back to the full mix.
    if inputs.drums:
        beat_source = load_mono(project.input_path(inputs.drums, "drums"))
    else:
        rhythm_stems = stem_pack_mod.select_rhythm_stems(discovered_stems)
        rhythm_audio = (
            stem_pack_mod.load_stems_mono_sum(rhythm_stems, ANALYSIS_SR, loader=load_mono)
            if rhythm_stems
            else None
        )
        beat_source = rhythm_audio if rhythm_audio is not None else mix
    music = project.config.music
    music_style = tuning_mod.musical_style_text(style_for_tuning)
    # A style.md that `mvd prepare` wrote restates prepare's own tempo estimate; holding beat
    # tracking to it would lock in that estimate's errors. Only a tempo the user gave counts.
    style_rel = (inputs.style or "").strip()  # resolved exactly as read_optional_project_inputs
    style_path = project.path(style_rel) if style_rel else None
    style_inferred = style_path is not None and lyrics_mod.input_inferred(
        style_path, style_for_tuning
    )
    if style_inferred and genre_mod.parse_bpm(music_style) is not None:
        log.info("Ignoring the tempo in style.md: `mvd prepare` wrote it (edit it to count)")
    style_bpm = None if style_inferred else genre_mod.parse_bpm(music_style)
    hint_bpm = music.bpm if music.bpm is not None else style_bpm
    bpm_source: Literal["config", "style", "detected"] = (
        "config" if music.bpm is not None else ("style" if style_bpm is not None else "detected")
    )
    tempo, beats = detect_beats(
        beat_source,
        hint_bpm=hint_bpm,
        tight_prior=hint_bpm is not None,
        follow_drift=True,
    )
    mix_grid = (
        detect_beats(mix, hint_bpm=hint_bpm, tight_prior=hint_bpm is not None, follow_drift=True)
        if beat_source is not mix
        else None
    )
    if mix_grid is not None and prefer_mix_grid(mix, ANALYSIS_SR, (tempo, beats), mix_grid):
        tempo, beats = mix_grid
    elif beat_source is not mix:
        filled = fill_beat_gaps(beats, duration)
        if len(filled) > len(beats):
            log.info(
                "Extended the beat grid by %d beat(s) across drumless passages",
                len(filled) - len(beats),
            )
            beats = filled
    if hint_bpm is not None:
        log.info("Beat tracking held to the %s tempo of %.1f BPM", bpm_source, hint_bpm)

    # Beat 1: label every beat with its bar position from kick, bass, backbeat and chord-change
    # accents instead of assuming the first detected beat starts a bar.
    bass_stems = [s for s in discovered_stems if s.role == "bass"]
    bass_audio = (
        stem_pack_mod.load_stems_mono_sum(bass_stems, ANALYSIS_SR, loader=load_mono)
        if bass_stems
        else None
    )
    harmonic_stems = stem_pack_mod.select_harmonic_stems(discovered_stems)
    harmonic_audio = (
        stem_pack_mod.load_stems_mono_sum(harmonic_stems, ANALYSIS_SR, loader=load_mono)
        if harmonic_stems
        else None
    )
    beat_chroma: tuple[np.ndarray, np.ndarray] | None = None
    downbeat_confidence, half_time = 0.0, False
    positions = [i % max(1, effective_beats_per_bar) for i in range(len(beats))]
    try:
        beat_chroma = harmony_mod.beat_chroma(
            harmonic_audio if harmonic_audio is not None else mix, ANALYSIS_SR, beats
        )
        harmonic_change = harmony_mod.harmony_from_chroma(*beat_chroma, beats).beat_change
        cues = downbeats_mod.measure_cues(beats, ANALYSIS_SR, drums=beat_source, bass=bass_audio)
        kick_cue, bass_cue, snare_cue = cues.get("kick"), cues.get("bass"), cues.get("snare")
        harmony_cue = harmonic_change or None
        # With no meter given (the 4/4 default, no cue in style or lyrics) the audio decides
        # between 3 and 4 beats per bar; an explicit or text-hinted meter is kept as is.
        if (
            project.config.auto_tune
            and effective_beats_per_bar == 4
            and pre_profile.beats_per_bar_hint is None
        ):
            result = downbeats_mod.track_meter(
                beats, default=4, kick=kick_cue, bass=bass_cue, snare=snare_cue, harmony=harmony_cue
            )
        else:
            result = downbeats_mod.track_downbeats(
                beats,
                effective_beats_per_bar,
                kick=kick_cue,
                bass=bass_cue,
                snare=snare_cue,
                harmony=harmony_cue,
            )
        downbeat_confidence = result.confidence
        if downbeat_confidence >= _MIN_PHASE_CONFIDENCE:
            if result.beats_per_bar != effective_beats_per_bar:
                log.info(
                    "Meter from audio: %d beats per bar (kick, bass and chords repeat every %d)",
                    result.beats_per_bar,
                    result.beats_per_bar,
                )
                effective_beats_per_bar = result.beats_per_bar
            positions = result.positions
            relocks = downbeats_mod.phase_changes(positions, effective_beats_per_bar)
            log.info(
                "Beat 1 tracked from %s (confidence %.2f, %s backbeat%s)",
                "/".join(sorted(result.cue_margins)),
                downbeat_confidence,
                result.backbeat,
                f", phase re-locked {relocks}x" if relocks else "",
            )
        snare = cues.get("snare")
        half_time = genre_mod.mentions_half_time(music_style) or (
            snare is not None
            and result.backbeat == "half"
            and cut_features_mod.is_half_time(snare, positions, effective_beats_per_bar, tempo)
        )
    except Exception as exc:  # noqa: BLE001 - fall back to the first beat as Beat 1
        log.warning("Skipped downbeat tracking: %s", exc)
    bars = downbeats_mod.bars_from_positions(beats, positions)
    double_time = not half_time and genre_mod.is_double_time(tempo, music_style)
    if half_time:
        log.info("Half-time feel: clip lengths count two beats as one visual beat")
    elif double_time:
        log.info("Double-time feel at %.0f BPM: cuts count two beats as one visual beat", tempo)
    log.info("Tempo %.1f BPM, %d beats, %d bars, %.1fs", tempo, len(beats), len(bars), duration)
    if len(bars) < 2:
        log.warning("No usable beat grid was found; shots will be cut at equal intervals.")

    mix_rms, mix_times = rms_envelope(mix)
    lines = lyrics_mod.parse_lyrics(lyrics_raw)
    if vocals is not None:
        vocal_rms, vocal_times = rms_envelope(vocals)
        windows = detect_vocal_windows(vocal_rms, vocal_times)
    elif lines:
        windows = detect_vocal_windows_heuristic(mix, ANALYSIS_SR)
        log.info(
            "No vocal stem provided; estimated %d heuristic vocal window(s) from mix.",
            len(windows),
        )
    else:
        windows = []
    log.info(
        "Found %d vocal windows covering %.1fs", len(windows), sum(w.duration for w in windows)
    )

    is_lipsync_style = project.config.planning.video_style is VideoStyle.LIPSYNC
    should_transcribe = (lines and (vocals is not None or inputs.word_timestamps)) or (
        is_lipsync_style and vocals is not None and bool(windows)
    )
    if not should_transcribe:
        words = []
    elif transcriber is not None:
        words = lyrics_mod.load_or_transcribe_words(project, transcriber=transcriber)
    else:
        words = lyrics_mod.load_or_transcribe_words(project)
    if words and windows:
        refined_windows = filter_vocal_windows_by_words(windows, words)
        if refined_windows != windows:
            log.info(
                "Refined vocal windows with %d transcribed word(s): %.1fs -> %.1fs",
                len(words),
                sum(w.duration for w in windows),
                sum(w.duration for w in refined_windows),
            )
            windows = refined_windows
    if words and lines:
        lines = lyrics_mod.align_lines_to_words(lines, words)
    if music.section_markers and lines:
        lines, unmatched_markers = lyrics_mod.apply_section_marker_overrides_with_report(
            lines,
            [(m.label, m.start, m.end) for m in music.section_markers],
            duration,
        )
        if unmatched_markers:
            log.warning(
                "Section marker override(s) did not match any [Section] header in lyrics: %s",
                ", ".join(unmatched_markers),
            )
    lines = lyrics_mod.estimate_missing_timings(lines, windows, duration=duration)

    pre_align_syl_rate: float | None = None
    pre_align_genre: str | None = None
    if vocals is not None and lines:
        pre_align_syl_rate, _ = tuning_mod.measure_syllable_rate(
            Analysis(
                duration=round(duration, 3),
                tempo_bpm=round(tempo, 2),
                beats=[],
                bars=[],
                bar_intensity=[],
                vocal_windows=windows,
                lyric_lines=lines,
            )
        )
        pre_align_genre = genre_mod.infer_genre(
            style_text=music_style,
            lyrics_text=lyrics_for_tuning,
            tempo_bpm=tempo / 2 if half_time or double_time else tempo,
            profile=pre_profile,
            override=music.genre,
        ).genre
    alignment_warnings = (
        alignment_qa_mod.audit_lyric_alignment(
            vocals,
            ANALYSIS_SR,
            lines,
            windows,
            genre=pre_align_genre,
            syllables_per_second=pre_align_syl_rate,
        )
        if vocals is not None and lines
        else []
    )
    if words and bars:
        word_spans = [(w.word, w.start, w.end) for w in words]
        alignment_warnings.extend(alignment_qa_mod.detect_boundary_word_cuts(bars, word_spans))
    if alignment_warnings:
        log.info(
            "Pre-spend alignment QA flagged %d warning(s) (see analysis.json alignment_warnings)",
            len(alignment_warnings),
        )

    multi_singer_hint = not tags_inferred and lyrics_mod.labels_have_multiple_singers(
        line.section for line in lines
    )
    vocal_turns, polyphonic_windows = (
        _detect_vocal_turns_and_polyphonic_windows(
            vocals,
            ANALYSIS_SR,
            force_two_voices=multi_singer_hint,
            active_windows=windows if words else None,
        )
        if vocals is not None
        else ([], [])
    )
    if vocal_turns:
        log.info(
            "Detected %d vocal turns across %d distinct voice(s)",
            len(vocal_turns),
            len({t.voice for t in vocal_turns}),
        )
    if polyphonic_windows:
        log.info(
            "Detected %d polyphonic vocal window(s) (%.1fs total)",
            len(polyphonic_windows),
            sum(w.duration for w in polyphonic_windows),
        )
    vocal_sustains = (
        detect_vocal_sustains(
            vocals,
            ANALYSIS_SR,
            words=words,
            active_windows=windows,
        )
        if vocals is not None
        else []
    )
    if vocal_sustains:
        log.info(
            "Detected %d sustained vocal note(s) (%.1fs total)",
            len(vocal_sustains),
            sum(s.duration for s in vocal_sustains),
        )

    musical_features = analyze_musical_features(
        mix, ANALYSIS_SR, tempo_bpm=tempo, harmonic_mix=harmonic_audio
    )
    if musical_features.summary:
        log.info("Musical character: %s", musical_features.summary)

    audio_cues = cues_mod.detect_audio_cues(mix, ANALYSIS_SR)
    cue_summary = cues_mod.format_cues_summary(audio_cues)
    if cue_summary:
        log.info("Structural audio cues: %s", cue_summary)

    stem_arrangement = (
        stem_pack_mod.analyze_stems(
            discovered_stems,
            project_root=project.root,
            bars=bars,
            duration=duration,
            sr=ANALYSIS_SR,
            loader=load_mono,
        )
        if discovered_stems
        else None
    )
    if stem_arrangement and stem_arrangement.summary:
        log.info("Stem arrangement: %s", stem_arrangement.summary)

    # Diagnostic only: a measurement failure must not stop the analysis (assembly treats it alike).
    broadcast_qa_model: BroadcastAudioQA | None = None
    try:
        bqa_report = broadcast_qa_mod.analyze_broadcast_audio(
            mix_path, boundary_times=[], drum_onset_times=beats
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("Skipped broadcast audio QA on %s: %s", mix_path.name, exc)
    else:
        broadcast_qa_model = BroadcastAudioQA(
            integrated_lufs=bqa_report.integrated_lufs,
            true_peak_dbtp=bqa_report.true_peak_dbtp,
            splice_clicks=bqa_report.splice_clicks,
        )
        level = logging.WARNING if bqa_report.problems() else logging.INFO
        log.log(level, "Broadcast audio QA: %s", bqa_report.summary())

    key_text = music.key or ""
    stated_key = genre_mod.parse_key_setting(key_text) or (
        None if music.key else genre_mod.parse_key(music_style)
    )
    if stated_key is not None:
        tonic, mode_name = stated_key
        key_label = f"{tonic} {mode_name}"
        musical_features = musical_features.model_copy(
            update={"key": key_label, "mode": mode_name, "camelot": camelot_key(key_label)}
        )
        log.info("Using the stated key %s", key_label)

    cut_features = None
    if video.cut_mode == "scored":
        try:
            cut_features = cut_features_mod.compute_cut_features(
                mix,
                ANALYSIS_SR,
                beats=beats,
                bars=bars,
                duration=duration,
                beat_source=beat_source,
                vocal_windows=windows,
                word_spans=[(w.start, w.end) for w in words],
                beats_per_bar=effective_beats_per_bar,
            )
        except Exception as exc:  # noqa: BLE001 - the cutter falls back to bar_intensity
            log.warning("Skipped scored-cut feature extraction: %s", exc)
        else:
            bass_spans = [
                span
                for info in (stem_arrangement.stems if stem_arrangement else [])
                if info.role == "bass"
                for span in info.active_spans
            ]
            cut_features = cut_features.model_copy(
                update={
                    "visual_beat_multiple": 2 if half_time or double_time else 1,
                    "downbeat_confidence": downbeat_confidence,
                    "bpm_source": bpm_source,
                    "bass_entries": cut_features_mod.bass_entries(bass_spans),
                }
            )
            if beat_chroma is not None:
                key = harmony_mod.key_from_label(musical_features.key)
                harmony = harmony_mod.harmony_from_chroma(*beat_chroma, beats, key=key)
                cut_features = cut_features.model_copy(
                    update={
                        "beat_harmonic_change": harmony.beat_change,
                        "chord_changes": harmony.chord_changes,
                        "cadences": harmony.cadences,
                    }
                )
                log.info(
                    "Harmony: %d chord change(s), %d cadence(s)%s",
                    len(harmony.chord_changes),
                    len(harmony.cadences),
                    f" in {musical_features.key}" if key is not None else "",
                )

    stem_autopsy: StemAutopsyReport | None = None
    try:
        stem_buckets: dict[str, list[Path]] = {}
        for disc in discovered_stems:
            if disc.role in stem_pack_mod.VOCAL_ROLES:
                bucket = "vocals"
            elif disc.role in stem_pack_mod.RHYTHM_ROLES:
                bucket = "drums"
            elif disc.role == "bass":
                bucket = "bass"
            else:
                bucket = "harmony_fx"
            stem_buckets.setdefault(bucket, []).append(disc.path)
        if vocals_path is not None and vocals_path.is_file() and "vocals" not in stem_buckets:
            stem_buckets["vocals"] = [vocals_path]
        if inputs.drums:
            drums_path = project.path(inputs.drums)
            if drums_path.is_file() and "drums" not in stem_buckets:
                stem_buckets["drums"] = [drums_path]

        stem_inputs: dict[str, Path | np.ndarray] = {}
        for bucket, paths in stem_buckets.items():
            if len(paths) == 1:
                stem_inputs[bucket] = paths[0]
            elif paths:
                stem_inputs[bucket] = stem_autopsy_mod.load_and_sum_stereo_stems(
                    paths, sr=stem_autopsy_mod.STEM_DSP_SR
                )

        anticipation_frames = max(1, min(3, int(video.cut_anticipation_frames)))
        stem_autopsy = stem_autopsy_mod.analyze_stem_autopsy(
            stem_inputs or None,
            master_audio=mix_path,
            beats=beats,
            downbeats=bars,
            bpm=tempo if (math.isfinite(tempo) and tempo > 0.0) else 120.0,
            target_fps=max(1, int(video.fps)),
            pre_beat_anticipation_frames=anticipation_frames,
            blind_gut=blind_gut,
            track_id=project.config.title,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("Skipped stem autopsy on %s: %s", mix_path.name, exc)
    else:
        log.info(
            "Stem autopsy: %d event(s), %d fatigue override zone(s)",
            len(stem_autopsy.events),
            len(stem_autopsy.fatigue_override_zones),
        )

    analysis = Analysis(
        duration=round(duration, 3),
        tempo_bpm=round(tempo, 2),
        beats=[round(b, 3) for b in beats],
        bars=[round(b, 3) for b in bars],
        bar_intensity=bar_intensity(mix_rms, mix_times, bars, duration),
        vocal_windows=windows,
        vocal_turns=vocal_turns,
        polyphonic_windows=polyphonic_windows,
        vocal_sustains=vocal_sustains,
        lyric_lines=lines,
        lyric_tags_inferred=tags_inferred,
        alignment_warnings=alignment_warnings,
        broadcast_qa=broadcast_qa_model,
        blind_gut=blind_gut,
        stem_autopsy=stem_autopsy,
        musical_features=musical_features,
        cues=audio_cues,
        stems=stem_arrangement,
        cut_features=cut_features,
    )
    profile = tuning_mod.profile_track(
        lyrics_text=lyrics_for_tuning,
        style_text=style_for_tuning,
        title_hint=project.config.title,
        analysis=analysis,
    )
    genre = genre_mod.infer_genre(
        style_text=music_style,
        lyrics_text=lyrics_for_tuning,
        tempo_bpm=tempo / 2 if half_time or double_time else tempo,
        mode=musical_features.mode if musical_features else None,
        profile=profile,
        features=musical_features,
        override=music.genre,
    )
    log.info(
        "Cutting genre: %s (%s, confidence %.2f): %s",
        genre.genre,
        genre.source,
        genre.confidence,
        "; ".join(genre.reasons),
    )
    if isinstance(project.state, LocalStateStore):
        bg_sidecar = project.analysis_path.with_name("blind_gut_profile.json")
        if bg_sidecar.is_symlink() or bg_sidecar.is_dir():
            log.warning("Skipping unsafe blind_gut sidecar path: %s", bg_sidecar)
        elif blind_gut is not None:
            blind_gut_mod.write_blind_gut_profile(blind_gut, bg_sidecar)
        else:
            bg_sidecar.unlink(missing_ok=True)

        sa_sidecar = project.analysis_path.with_name("stem_autopsy_events.json")
        if sa_sidecar.is_symlink() or sa_sidecar.is_dir():
            log.warning("Skipping unsafe stem_autopsy sidecar path: %s", sa_sidecar)
        elif stem_autopsy is not None:
            stem_autopsy_mod.write_stem_autopsy_events(stem_autopsy, sa_sidecar)
        else:
            sa_sidecar.unlink(missing_ok=True)
    return analysis.model_copy(update={"track_profile": profile, "genre": genre})
