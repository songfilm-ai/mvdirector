# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Beat 1 (downbeat) tracking over an existing beat grid.

librosa finds beats but not bars, and assuming the first detected beat is Beat 1 is wrong
whenever a song opens on a pickup, a count-in or leading silence. This tracker labels every beat
with its position in the bar using four accent cues, each normalised against its own
neighbourhood so loud and quiet passages count equally:

* kick: the low drum band peaks on Beat 1;
* bass: the bass stem (when there is one) re-articulates on Beat 1;
* harmony: chords change on Beat 1 far more often than mid-bar (the HCDF from
  :mod:`mvdirector.audio.harmony`), which carries drumless intros, ballads and breakdowns;
* backbeat: the snare lands on beats 2 and 4 (or on beat 3 in a half-time groove), which says
  which beats are *not* Beat 1.

A Viterbi pass over bar positions advances one position per beat and may jump only at a cost, so
a dropped or doubled beat in the grid, or an odd-length bar, re-locks the phase locally instead of
shifting every bar after it. Both backbeat models are decoded and the better-scoring one wins.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

_WEIGHTS = {"kick": 1.0, "bass": 0.8, "harmony": 1.0, "snare": 0.6}
_JUMP_PENALTY = 12.0  # several bars of consistent evidence before the tracker re-locks the phase
_HALF_TIME_MARGIN = 0.25  # per-bar score the half-time backbeat model must win by
_CLIP = (-2.0, 3.0)
# Another meter must lock confidently and beat the default's per-beat evidence by 2x plus a floor.
_METER_CONFIDENCE = 0.5
_METER_RATIO = 2.0
_METER_MIN_GAIN = 0.1


@dataclass(frozen=True)
class DownbeatResult:
    """Bar position of each beat (0 = Beat 1) and how clearly the cues agreed."""

    positions: list[int]
    confidence: float  # 0-1: per-bar evidence margin of the decoded phase over any shifted one
    backbeat: str  # 'standard' (snare on 2 and 4), 'half' (snare on 3) or 'none'
    cue_margins: dict[str, float] = field(default_factory=dict)  # per-cue agreement, diagnostics
    beats_per_bar: int = 4
    margin: float = 0.0  # raw per-bar evidence margin (``confidence`` before scaling)

    def downbeat_indices(self) -> list[int]:
        return [i for i, p in enumerate(self.positions) if p == 0]


def _local_contrast(values: np.ndarray, window: int) -> np.ndarray:
    """Each value against the mean and spread of its ``window``-beat neighbourhood."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return arr
    spread_floor = 0.1 * float(np.std(arr)) + 1e-9
    out = np.zeros(n)
    half = max(1, window // 2)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        seg = arr[lo:hi]
        out[i] = (arr[i] - float(seg.mean())) / max(float(seg.std()), spread_floor)
    return np.clip(out, *_CLIP)


def _emissions(
    cues: dict[str, np.ndarray], beats_per_bar: int, backbeat: str, n: int
) -> np.ndarray:
    emit = np.zeros((n, beats_per_bar))
    for name in ("kick", "bass", "harmony"):
        cue = cues.get(name)
        if cue is not None:
            emit[:, 0] += _WEIGHTS[name] * cue
    snare = cues.get("snare")
    if snare is not None and beats_per_bar == 4 and backbeat != "none":
        positions = (1, 3) if backbeat == "standard" else (2,)
        for p in positions:
            emit[:, p] += _WEIGHTS["snare"] * snare
            emit[:, 0] -= 0.5 * _WEIGHTS["snare"] * snare / len(positions)
    return emit


def _viterbi(emit: np.ndarray, penalty: float) -> tuple[list[int], float]:
    n, b = emit.shape
    score = emit[0].copy()
    back = np.zeros((n, b), dtype=np.int64)
    advance_from = (np.arange(b) - 1) % b
    for i in range(1, n):
        advanced = score[advance_from]
        best_prev = int(np.argmax(score))
        jumped = score[best_prev] - penalty
        take_jump = jumped > advanced
        back[i] = np.where(take_jump, best_prev, advance_from)
        score = np.where(take_jump, jumped, advanced) + emit[i]
    path = [int(np.argmax(score))]
    total = float(score[path[0]])
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    path.reverse()
    return path, total


def _margin(emit: np.ndarray, path: Sequence[int], bars: float) -> float:
    """Per-bar evidence of the decoded labels over the best constant re-labelling of them."""
    n, b = emit.shape
    idx = np.arange(n)
    pos = np.asarray(path)
    chosen = float(emit[idx, pos].sum())
    shifted = max(float(emit[idx, (pos + d) % b].sum()) for d in range(1, b))
    return (chosen - shifted) / max(1.0, bars)


def track_downbeats(
    beats: Sequence[float],
    beats_per_bar: int,
    *,
    kick: Sequence[float] | np.ndarray | None = None,
    bass: Sequence[float] | np.ndarray | None = None,
    snare: Sequence[float] | np.ndarray | None = None,
    harmony: Sequence[float] | np.ndarray | None = None,
    jump_penalty: float = _JUMP_PENALTY,
) -> DownbeatResult:
    """Label each beat with its bar position from per-beat accent cues (any may be missing)."""
    n = len(beats)
    fallback = DownbeatResult(
        positions=[i % max(1, beats_per_bar) for i in range(n)],
        confidence=0.0,
        backbeat="none",
        beats_per_bar=beats_per_bar,
    )
    if beats_per_bar < 2 or n < 2 * beats_per_bar:
        return fallback
    window = 2 * beats_per_bar
    cues: dict[str, np.ndarray] = {}
    for name, values in (("kick", kick), ("bass", bass), ("snare", snare), ("harmony", harmony)):
        if values is None or len(values) != n:
            continue
        arr = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(arr)) or float(arr.max() - arr.min()) <= 1e-9:
            continue
        cues[name] = _local_contrast(arr, window)
    if not cues:
        return fallback

    models = ["standard", "half"] if beats_per_bar == 4 and "snare" in cues else ["none"]
    bars = n / beats_per_bar
    best: tuple[float, list[int], str, np.ndarray] | None = None
    for model in models:
        emit = _emissions(cues, beats_per_bar, model, n)
        path, total = _viterbi(emit, jump_penalty)
        # The standard backbeat is the default; half time has to win clearly (a noisy snare
        # cue would otherwise flip between the models on chance).
        bias = _HALF_TIME_MARGIN * bars if model == "half" else 0.0
        if best is None or total - bias > best[0]:
            best = (total - bias, path, model, emit)
    assert best is not None
    _, path, model, emit = best
    margin = _margin(emit, path, bars)
    # A margin of ~1.5 (one strong cue agreeing every bar) is a confident lock.
    confidence = round(max(0.0, min(1.0, margin / 1.5)), 3)
    per_cue: dict[str, float] = {}
    for name in cues:
        single = _emissions({name: cues[name]}, beats_per_bar, model, n)
        per_cue[name] = round(_margin(single, path, bars), 3)
    return DownbeatResult(
        positions=path,
        confidence=confidence,
        backbeat=model,
        cue_margins=per_cue,
        beats_per_bar=beats_per_bar,
        margin=round(margin, 4),
    )


def track_meter(
    beats: Sequence[float],
    *,
    default: int = 4,
    candidates: Sequence[int] = (3, 4),
    kick: Sequence[float] | np.ndarray | None = None,
    bass: Sequence[float] | np.ndarray | None = None,
    snare: Sequence[float] | np.ndarray | None = None,
    harmony: Sequence[float] | np.ndarray | None = None,
) -> DownbeatResult:
    """Beat 1 *and* the bar length: decode each candidate meter, keep ``default`` unless beaten.

    Waltzes, 6/8 and 12/8 ballads repeat their kick, bass and chord changes every three beats; read
    as 4/4 the cues drift through every bar position and no phase scores. Each meter's evidence is
    compared per beat (a 3-beat bar carries fewer beats of evidence than a 4-beat one), and another
    meter replaces the default only when it is a confident lock that clearly out-scores it.
    """
    results = {
        bpb: track_downbeats(beats, bpb, kick=kick, bass=bass, snare=snare, harmony=harmony)
        for bpb in {*candidates, default}
    }
    chosen = results[default]
    per_beat = chosen.margin / max(1, default)
    for bpb, result in sorted(results.items()):
        if bpb == default:
            continue
        rival = result.margin / bpb
        if (
            result.confidence >= _METER_CONFIDENCE
            and rival > _METER_RATIO * max(per_beat, 0.0) + _METER_MIN_GAIN
            and rival > chosen.margin / max(1, chosen.beats_per_bar)
        ):
            chosen = result
    return chosen


def measure_cues(
    beats: Sequence[float],
    sr: int,
    *,
    drums: np.ndarray | None,
    bass: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Per-beat kick, snare and bass accents from the drum/rhythm source and the bass stem."""
    import librosa

    from mvdirector.audio import cut_features as cf

    cues: dict[str, np.ndarray] = {}
    if drums is not None and drums.size:
        bands, band_times = cf.drum_bands(drums, sr)
        cues["kick"] = cf._value_at(beats, bands[0], band_times)
        cues["snare"] = cf._value_at(beats, bands[2], band_times)
    if bass is not None and bass.size:
        env = librosa.onset.onset_strength(y=bass, sr=sr, hop_length=512)
        times = librosa.frames_to_time(np.arange(env.size), sr=sr, hop_length=512)
        cues["bass"] = cf._value_at(beats, env, times)
    return cues


def bars_from_positions(beats: Sequence[float], positions: Sequence[int]) -> list[float]:
    """Bar start times: every beat labelled Beat 1."""
    return [float(t) for t, p in zip(beats, positions) if p == 0]


def phase_changes(positions: Sequence[int], beats_per_bar: int) -> int:
    """How many times the decoded phase re-locked (diagnostics)."""
    return sum(
        1 for a, b in zip(positions[:-1], positions[1:]) if (a + 1) % max(1, beats_per_bar) != b
    )


def is_confident(result: DownbeatResult, threshold: float) -> bool:
    return math.isfinite(result.confidence) and result.confidence >= threshold
