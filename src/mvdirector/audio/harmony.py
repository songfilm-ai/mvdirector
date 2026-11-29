# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Key-anchored chord-change detection on the harmony stems (or the mix).

Two layers, both beat-synchronous:

* a Harmonic Change Detection Function (HCDF): the distance between the tonal centroids
  (6-D tonnetz) of the two beats before and the two beats after each beat. It peaks where the
  harmony moves, independent of drums, so it finds chord changes in percussion-free passages;
* chord labels: every beat's chroma is matched against the 24 major and minor triads, with a
  bonus for the chords that belong to the song's key and a cost for changing chord, decoded with
  Viterbi so passing tones do not register as changes. A dominant-to-tonic (or subdominant-to-
  tonic) move is marked as a cadence, the strongest harmonic cut point.

The HCDF also feeds downbeat tracking: chords change on Beat 1 far more often than elsewhere.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

_HOP = 512
_PITCH_CLASSES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_KEY_BONUS = 0.08  # emission bonus for chords that belong to the key
_CHANGE_COST = 0.25  # Viterbi cost of moving to a different chord
_NO_CHORD = 24
_MIN_CHANGE = 0.15  # HCDF strength below which a label flip is treated as noise


@dataclass(frozen=True)
class HarmonyFeatures:
    """Per-beat harmonic change strength plus decoded chord changes and cadences."""

    beat_change: list[float] = field(default_factory=list)  # 0-1 HCDF at each beat
    chord_changes: list[float] = field(default_factory=list)  # beat times where the chord moves
    cadences: list[float] = field(default_factory=list)  # V->I / IV->I resolutions
    labels: list[str] = field(default_factory=list)  # chord name per beat ('N' = no chord)


def pitch_class(name: str) -> int | None:
    """Pitch class 0-11 of a note name such as ``F#``, ``Bb`` or ``E♭``."""
    m = re.fullmatch(r"\s*([A-Ga-g])\s*([#♯b♭]?)\s*", name or "")
    if not m:
        return None
    pc = _PITCH_CLASSES[m.group(1).upper()]
    accidental = m.group(2)
    if accidental in ("#", "♯"):
        pc += 1
    elif accidental in ("b", "♭"):
        pc -= 1
    return pc % 12


def _chord_name(index: int) -> str:
    if index == _NO_CHORD:
        return "N"
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    return names[index % 12] + ("" if index < 12 else "m")


def _templates() -> np.ndarray:
    """(24, 12) unit-norm triad templates: 0-11 major roots, 12-23 minor roots."""
    out = np.zeros((24, 12))
    for root in range(12):
        for k, third in ((root, 4), (root + 12, 3)):
            out[k, root] = 1.0
            out[k, (root + third) % 12] = 1.0
            out[k, (root + 7) % 12] = 1.0
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def diatonic_chords(tonic: int, mode: str) -> dict[int, str]:
    """{chord index: roman function} for the triads that belong to the key."""
    if mode == "minor":
        degrees = [
            (0, True, "i"),
            (3, False, "III"),
            (5, True, "iv"),
            (7, True, "v"),
            (7, False, "V"),  # harmonic minor dominant
            (8, False, "VI"),
            (10, False, "VII"),
        ]
    else:
        degrees = [
            (0, False, "I"),
            (2, True, "ii"),
            (4, True, "iii"),
            (5, False, "IV"),
            (7, False, "V"),
            (9, True, "vi"),
        ]
    return {(tonic + step) % 12 + (12 if minor else 0): fn for step, minor, fn in degrees}


def beat_chroma(
    samples: np.ndarray, sr: int, beats: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """((n_beats, 12) mean chroma per beat interval, (n_beats,) RMS per beat interval)."""
    import librosa

    n = len(beats)
    if n == 0 or samples.size == 0:
        return np.zeros((0, 12)), np.zeros(0)
    chroma = librosa.feature.chroma_cqt(y=samples, sr=sr, hop_length=_HOP)
    rms = librosa.feature.rms(y=samples, hop_length=_HOP)[0]
    frames = librosa.time_to_frames(np.asarray(beats, dtype=np.float64), sr=sr, hop_length=_HOP)
    period = int(np.median(np.diff(frames))) if n >= 2 else 1
    out = np.zeros((n, 12))
    energy = np.zeros(n)
    total = chroma.shape[1]
    for i in range(n):
        lo = int(frames[i])
        hi = int(frames[i + 1]) if i + 1 < n else lo + max(1, period)
        lo, hi = max(0, min(lo, total - 1)), max(0, min(hi, total))
        if hi <= lo:
            hi = min(total, lo + 1)
        out[i] = chroma[:, lo:hi].mean(axis=1)
        energy[i] = float(rms[lo:hi].mean()) if hi > lo and lo < rms.size else 0.0
    return out, energy


def hcdf(chroma: np.ndarray, *, width: int = 2) -> np.ndarray:
    """0-1 harmonic change at each beat: tonal-centroid distance across a ``width``-beat window."""
    import librosa

    n = chroma.shape[0]
    if n < 2:
        return np.zeros(n)
    sums = chroma.sum(axis=1, keepdims=True)
    norm = np.divide(chroma, sums, out=np.zeros_like(chroma), where=sums > 1e-9)
    centroid = librosa.feature.tonnetz(chroma=norm.T).T  # (n, 6)
    change = np.zeros(n)
    for i in range(1, n):
        before = centroid[max(0, i - width) : i].mean(axis=0)
        after = centroid[i : min(n, i + width)].mean(axis=0)
        change[i] = float(np.linalg.norm(after - before))
    ref = float(np.quantile(change, 0.95)) if n else 0.0
    if not math.isfinite(ref) or ref <= 1e-9:
        return np.zeros(n)
    return np.clip(change / ref, 0.0, 1.0)


def tonalness(chroma: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """0-1 per beat: how clearly the beat's chroma matches a triad (0 for noise or silence)."""
    n = chroma.shape[0]
    if n == 0:
        return np.zeros(0)
    norms = np.linalg.norm(chroma, axis=1, keepdims=True)
    unit = np.divide(chroma, norms, out=np.zeros_like(chroma), where=norms > 1e-9)
    best = (unit @ _templates().T).max(axis=1)
    loud = float(np.quantile(energy, 0.95)) if energy.size else 0.0
    out = np.clip((best - 0.55) / 0.2, 0.0, 1.0)
    if loud > 0:
        out[energy < 0.05 * loud] = 0.0
    return out


def decode_chords(
    chroma: np.ndarray, energy: np.ndarray, key: tuple[int, str] | None = None
) -> list[int]:
    """Chord index per beat (0-23, or 24 for no chord) by Viterbi over triad templates."""
    n = chroma.shape[0]
    if n == 0:
        return []
    templates = _templates()
    norms = np.linalg.norm(chroma, axis=1, keepdims=True)
    unit = np.divide(chroma, norms, out=np.zeros_like(chroma), where=norms > 1e-9)
    emit = np.zeros((n, 25))
    emit[:, :24] = unit @ templates.T
    if key is not None:
        for idx in diatonic_chords(*key):
            emit[:, idx] += _KEY_BONUS
    loud = float(np.quantile(energy, 0.95)) if energy.size else 0.0
    silent = energy < 0.05 * loud if loud > 0 else np.ones(n, dtype=bool)
    emit[:, _NO_CHORD] = 0.55  # a beat must match a triad better than this to carry a chord
    emit[silent, :24] = 0.0
    emit[silent, _NO_CHORD] = 1.0
    score = emit[0].copy()
    back = np.zeros((n, 25), dtype=np.int64)
    for i in range(1, n):
        best_prev = int(np.argmax(score))
        stay = score
        switch = score[best_prev] - _CHANGE_COST
        take_switch = switch > stay
        back[i] = np.where(take_switch, best_prev, np.arange(25))
        score = np.where(take_switch, switch, stay) + emit[i]
    path = [int(np.argmax(score))]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    path.reverse()
    return path


def harmony_from_chroma(
    chroma: np.ndarray,
    energy: np.ndarray,
    beats: Sequence[float],
    *,
    key: tuple[int, str] | None = None,
) -> HarmonyFeatures:
    """Chord changes and cadences from beat-synchronous chroma, anchored to ``key`` if known."""
    n = len(beats)
    if n < 4 or chroma.shape[0] != n:
        return HarmonyFeatures()
    labels = decode_chords(chroma, energy, key)
    # Noise (drums, breath) has a flat chroma whose tonal centroid still wanders; only count
    # movement where at least one side of the beat sounds like a chord.
    tonal = tonalness(chroma, energy)
    gate = np.maximum(tonal, np.concatenate([[0.0], tonal[:-1]]))
    change = hcdf(chroma) * gate
    diatonic = diatonic_chords(*key) if key is not None else {}
    changes: list[float] = []
    cadences: list[float] = []
    for i in range(1, n):
        prev, cur = labels[i - 1], labels[i]
        if cur in (prev, _NO_CHORD) or change[i] < _MIN_CHANGE:
            continue
        changes.append(round(float(beats[i]), 3))
        if prev == _NO_CHORD:
            continue
        before, after = diatonic.get(prev), diatonic.get(cur)
        if after in ("I", "i") and before in ("V", "v", "IV", "iv"):
            cadences.append(round(float(beats[i]), 3))
    return HarmonyFeatures(
        beat_change=[round(float(v), 3) for v in change],
        chord_changes=changes,
        cadences=cadences,
        labels=[_chord_name(k) for k in labels],
    )


def analyze_harmony(
    samples: np.ndarray,
    sr: int,
    beats: Sequence[float],
    *,
    key: tuple[int, str] | None = None,
) -> HarmonyFeatures:
    """Chord changes and cadences at beat resolution, anchored to ``key`` when known."""
    if len(beats) < 4:
        return HarmonyFeatures()
    chroma, energy = beat_chroma(samples, sr, beats)
    return harmony_from_chroma(chroma, energy, beats, key=key)


def key_from_label(label: str | None) -> tuple[int, str] | None:
    """``(pitch class, mode)`` from a key label such as ``"F# minor"`` or ``"Bb major"``."""
    from mvdirector.audio.genre import parse_key

    parsed = parse_key(label or "")
    if parsed is None:
        return None
    pc = pitch_class(parsed[0])
    return (pc, parsed[1]) if pc is not None else None
