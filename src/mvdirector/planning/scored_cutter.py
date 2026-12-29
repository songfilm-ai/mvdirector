# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The scored cutting engine (``video.cut_mode: scored``).

Editing is treated as a constrained optimization: feature extraction -> candidate scoring ->
per-section global pathfinding -> micro-timing -> transition typing.

* Every beat (plus every breath between vocal phrases) is a candidate cut with a salience score.
  Downbeats (tracked, not assumed), snares, cymbal crashes, the downbeat after a drum fill,
  key-anchored chord changes and cadences, energy spikes, macro phrase starts and breaths score
  up; cuts mid-word or inside a sustained vocal climax score down.
* Lyric section boundaries, singer handoffs and the outro tail are hard anchors. Audio-only
  structure signals (self-similarity boundaries, energy jumps, drum mutes and re-entries, bass
  entries, rhythm drops, build-up edges, crashes) become anchors only when two of them agree, or
  when the genre promotes one on its own (crashes in rock, drum mutes in hip-hop); a lone signal
  just scores up.
* Between anchors, a dynamic program picks clip lengths against the section's pacing target in
  beats (from the genre profile, blended by how hard the beat drives that section), with a
  penalty for a third equal-length clip in a row, a bonus for clips that hold a whole phrase and
  an optional soft pull toward practical source-clip lengths. A section compresses like a riser
  only when its energy climbs and its onsets accelerate.
* Cuts move a few frames ahead of the beat; in calm vocal sections a cut on a breath becomes an
  L- or J-cut, offset into the neighboring line.
* Each cut then gets a transition: hard cuts where drums drive, dissolves into calm low-percussion
  passages and onto chord changes the drums do not mark (for genres that use them), a white
  flash onto an EDM drop.
"""

from __future__ import annotations

import bisect
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from mvdirector.audio import genre as genre_mod
from mvdirector.audio.genre import GenreProfile
from mvdirector.config import VideoConfig
from mvdirector.models import Analysis, CutFeatures, TimeSpan
from mvdirector.planning.segmenter import (
    _effective_aligned_lyric_spans,
    _SectionLines,
    _split_preserving_locks,
    editorial_lock_spans,
    section_timeline,
)

log = logging.getLogger(__name__)

_REPEAT_TIGHTEN = 0.82  # second verse/chorus: ~18% shorter to prevent viewer fatigue
_FINAL_TIGHTEN = 0.85  # on top of the repeat tightening: the last chorus is the densest
_MAJOR_HOLD = 1.1  # open major keys hold calm shots a little longer
_MINOR_BUILD = 0.9  # minor keys build tension a little harder
_RISING_SLOPE = 0.03  # per-bar energy trend that marks a build
_HIGH_ENERGY = 0.70
_FIT_WEIGHT = 3.0
_SALIENCE_WEIGHT = 1.0
_MIN_VOCAL_GAP = 0.25
_MIN_LINE_GAP = 0.08
_LINE_EDGE_TOL = 0.12
_LONE_SIGNAL_BONUS = 0.8
# Closest two singer handoffs may sit as hard anchors: a lip-sync shot shorter than this
# is unreadable. Closer handoffs merge into one shot staged from its dominant voice.
_HANDOFF_FLOOR_SECONDS = 2.0
_DEFAULT_AUTO_TRANSITION_SECONDS = 0.33
_BUCKET_WEIGHT = 0.8  # most a clip can lose for missing every video.clip_bucket_seconds length
_LJ_RANGE = (0.2, 0.5)  # L/J-cut offset off the breath, seconds
_LJ_ATTACK = 0.15  # never cut within this long of a sung word's attack
_DROP_PAYOFF_HOLD = 1.35  # widen opening high-section window after a rising build
_FAST_TEMPO_ANTICIPATION_BPM = 135.0  # step anticipation down to 1 frame at fast tempos
# Off-grid passages (CutFeatures.beat_pulse): below _LOOSE_PULSE breaths stay unsnapped, phrase
# entries become candidates and cuts are not anticipated; grid cues lose up to 70% of their score.
_LOOSE_PULSE = 0.4
_LOOSE_GRID_DISCOUNT = 0.7
_PHRASE_ENTRY_LEAD = 0.2  # seconds ahead of a sung phrase that still counts as its entry

_CONTRAST_RE = re.compile(
    r"(?:\b(?:bridge|solo|breakdown|interlude|middle[\s-]+(?:8|eight)|mambo|puente|ponte|"
    r"pont|brücke|bruecke|бридж|проигрыш|интерлюдия)\b|"
    r"(?:桥段|橋段|间奏|間奏|ブリッジ|間奏|브리지|간주))",
    re.IGNORECASE,
)
_INSTRUMENTAL_BREAK_RE = re.compile(
    r"(?:\b(?:instrumental|break|инструментал)\b|(?:器乐|器樂|インスト|연주))",
    re.IGNORECASE,
)
_RISING_RE = re.compile(
    r"(?:\b(?:pre[- ]?chorus|pre[- ]?hook|pre[- ]?estribillo|pre[- ]?refrain|"
    r"build(?:[- ]?up)?|lift|climb|пре[- ]?припев)\b|"
    r"(?:导歌|導歌|预副歌|預副歌|Bメロ|プリコーラス|프리코러스))",
    re.IGNORECASE,
)
_HIGH_RE = re.compile(
    r"(?:\b(?:chorus|hook|drop|refrain|soneo|estribillo|ritornello|refrão|refrao|"
    r"припев|хук)\b|(?:副歌|高潮|サビ|후렴|코러스))",
    re.IGNORECASE,
)
_LOW_RE = re.compile(
    r"(?:\b(?:intro|verse|outro|post[- ]?chorus|estrofa|couplet|strophe|strofa|"
    r"куплет|интро|аутро)\b|(?:主歌|前奏|尾奏|Aメロ|イントロ|アウトロ|절|벌스|인트로|아웃트로))",
    re.IGNORECASE,
)
_ENDING_RE = re.compile(
    r"(?:\b(?:fade\s*out|end|coda|tag|finale|финал|кода)\b|(?:尾声|尾聲|エンディング|엔딩))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ScoredSection:
    """One anchor-to-anchor span of the scored cutter and the pacing it was solved with."""

    start: float
    end: float
    kind: str  # low | high | rising | stretch | tail
    label: str | None
    energy: float
    slope: float
    window_beats: tuple[float, float]  # (first, last) of the ramp for 'rising'
    ramp_beats: tuple[float, ...]  # full build-up ramp for 'rising', else the window
    drive: float  # 0-1: how hard the beat drives this section (selects the profile blend)
    profile: GenreProfile
    final: bool = False  # the last chorus / drop


@dataclass(frozen=True)
class _Context:
    analysis: Analysis
    video: VideoConfig
    feats: CutFeatures
    energy: list[float]
    beat_s: float  # visual beat length in seconds (doubled for half-time songs)
    lyric_spans: list[TimeSpan]
    genre: str
    base: GenreProfile


# ------------------------------------------------------------------------------- signals


def resolve_genre(analysis: Analysis, override: str = "auto") -> str:
    """The cutting genre: ``music.genre`` override, the analyzed genre, else a quick inference."""
    if override and override != "auto":
        return override
    if analysis.genre is not None:
        return analysis.genre.genre
    features = analysis.musical_features
    return genre_mod.infer_genre(
        tempo_bpm=analysis.tempo_bpm,
        mode=features.mode if features else None,
        profile=analysis.track_profile,
        features=features,
    ).genre


def _bar_energy(analysis: Analysis, feats: CutFeatures) -> list[float]:
    n_bars = len(analysis.bars)
    if n_bars and len(feats.bar_energy) == n_bars:
        return list(feats.bar_energy)
    if n_bars and len(analysis.bar_intensity) >= n_bars:
        return [float(v) for v in analysis.bar_intensity[:n_bars]]
    return [0.5] * n_bars


def _bar_index(bars: Sequence[float], time: float) -> int:
    # Bisect the (sorted) grid directly: this runs per candidate clip in the DP, and converting
    # the whole list to an array on every call dominated the runtime on long tracks.
    if not bars:
        return 0
    idx = bisect.bisect_right(bars, time) - 1
    return max(0, min(len(bars) - 1, idx))


def _beat_index(beats: Sequence[float], time: float, tol: float = 0.03) -> int | None:
    """Index of the beat nearest ``time`` (the earlier one on a tie) if within ``tol``."""
    if not beats:
        return None
    hi = bisect.bisect_left(beats, time)
    candidates = [k for k in (hi - 1, hi) if 0 <= k < len(beats)]
    idx = min(candidates, key=lambda k: (abs(beats[k] - time), k))
    return idx if abs(beats[idx] - time) <= tol else None


def _section_slope(values: Sequence[float]) -> float:
    """Least-squares per-bar energy trend, so a step at a section edge is not a build."""
    if len(values) < 3:
        return 0.0
    x = np.arange(len(values), dtype=np.float64)
    return float(np.polyfit(x, np.asarray(values, dtype=np.float64), 1)[0])


def _fill_bars(analysis: Analysis, feats: CutFeatures) -> set[int]:
    """Bars carrying a drum fill: much busier than the bar before."""
    density = feats.bar_onset_density
    if len(density) != len(analysis.bars):
        return set()
    return {
        i
        for i in range(1, len(density))
        if density[i] >= 0.8 and density[i] - density[i - 1] >= 0.2
    }


def _drive(ctx: _Context, start: float, end: float) -> float:
    """0-1: how hard the drums drive ``[start, end]`` (a power ballad's verse vs. its chorus)."""
    beats, feats, bars = ctx.analysis.beats, ctx.feats, ctx.analysis.bars
    parts: list[float] = []
    if len(feats.beat_strength) == len(beats) and beats:
        inside = [feats.beat_strength[i] for i, b in enumerate(beats) if start <= b < end]
        if inside:
            parts.append(float(np.mean(inside)))
    if len(feats.bar_onset_density) == len(bars) and bars:
        inside = [feats.bar_onset_density[i] for i, b in enumerate(bars) if start <= b < end]
        if inside:
            parts.append(float(np.mean(inside)))
    if not parts:
        idxs = [i for i, b in enumerate(bars) if start <= b < end]
        parts.append(float(np.mean([ctx.energy[i] for i in idxs])) if idxs else 0.5)
    return round(max(0.0, min(1.0, (float(np.mean(parts)) - 0.2) / 0.5)), 3)


# ------------------------------------------------------------------------------- anchors


def _pulse_at(ctx: _Context, time: float) -> float:
    """Local grid fit (``CutFeatures.beat_pulse``) at ``time``; 1.0 when it was not measured.

    Clamped to 0-1 so a hand-edited analysis.json cannot scale grid cues past their documented
    discount (a pulse of 50 would multiply them, a negative one flip their sign).
    """
    pulse, beats = ctx.feats.beat_pulse, ctx.analysis.beats
    if len(pulse) != len(beats) or len(beats) < 2:
        return 1.0
    return min(1.0, max(0.0, float(np.interp(time, beats, pulse))))


def _snap(time: float, grid: Sequence[float], tolerance: float) -> float | None:
    if not grid:
        return None
    arr = np.asarray(grid, dtype=np.float64)
    nearest = float(arr[int(np.argmin(np.abs(arr - time)))])
    return round(nearest, 3) if abs(nearest - time) <= tolerance else None


def _snap_anchor(time: float, bars: Sequence[float], beats: Sequence[float]) -> float:
    """Snap a structural boundary to a bar within half a bar, else a beat within half a beat."""
    if len(bars) >= 2:
        snapped = _snap(time, bars, 0.5 * float(np.median(np.diff(bars))))
        if snapped is not None:
            return snapped
    if len(beats) >= 2:
        snapped = _snap(time, beats, 0.5 * float(np.median(np.diff(beats))))
        if snapped is not None:
            return snapped
    return round(time, 3)


def _structure_signals(ctx: _Context) -> list[tuple[float, str]]:
    """Audio-only structure cues as (snapped time, signal kind)."""
    analysis, feats = ctx.analysis, ctx.feats
    bars, beats, duration = analysis.bars, analysis.beats, analysis.duration
    out: list[tuple[float, str]] = []

    def _add(t: float, kind: str, *, beat_only: bool = False) -> None:
        if not 0.0 < t < duration:
            return
        snapped = (
            (_snap(t, beats, 0.5 * ctx.beat_s) or round(t, 3))
            if beat_only
            else _snap_anchor(t, bars, beats)
        )
        if 0.0 < snapped < duration:
            out.append((snapped, kind))

    for t in feats.novelty_boundaries:
        _add(t, "novelty")
    for i in range(1, len(ctx.energy)):
        if abs(ctx.energy[i] - ctx.energy[i - 1]) >= 0.25:
            _add(bars[i], "energy")
    for mute in feats.drum_mutes:
        _add(mute.end, "mute", beat_only=True)  # the re-entry; the drop-out itself is a hint
    for t in feats.bass_entries:
        _add(t, "bass")
    if analysis.stems is not None:
        for t in analysis.stems.rhythm_drops:
            _add(t, "drop")
    for span in feats.build_spans or []:
        _add(span.start, "build")
        _add(span.end, "build")
    if len(feats.beat_crash) == len(beats) and len(feats.beat_strength) == len(beats):
        bar_set = {round(b, 3) for b in bars}
        for i, b in enumerate(beats):
            if round(b, 3) in bar_set and feats.beat_crash[i] >= 0.85:
                _add(b, "crash")
    if analysis.blind_gut is not None:
        for zone in analysis.blind_gut.fatigue_zones:
            if zone.severity > 0.70:
                _add(zone.start_sec, "fatigue")
    return out


def _spaced_handoffs(ctx: _Context, handoff_cuts: Sequence[float]) -> list[float]:
    """Singer handoffs kept as hard anchors: at least ``_HANDOFF_FLOOR_SECONDS`` apart.

    Rapid duet back-and-forth (or noisy voice turns) would otherwise force sub-second lip-sync
    shots that ignore the genre's pacing. A handoff too close to the previous kept one, or to
    either end of the song, is dropped; the shot spanning it is staged from its dominant voice.
    """
    duration = ctx.analysis.duration
    spacing = min(max(_HANDOFF_FLOOR_SECONDS, _min_floor(ctx)), ctx.video.max_clip_seconds)
    kept: list[float] = []
    last = 0.0
    for t in sorted({round(c, 3) for c in handoff_cuts}):
        if not 0.0 < t < duration:
            continue
        if t - last >= spacing - 1e-6 and duration - t >= spacing - 1e-6:
            kept.append(t)
            last = t
    return kept


def _hard_anchors(
    ctx: _Context, handoff_cuts: Sequence[float]
) -> tuple[list[float], float | None, dict[float, str]]:
    """(anchors including 0 and the end, accepted tail start, lone structure hints by time)."""
    analysis = ctx.analysis
    duration, bars, beats = analysis.duration, analysis.bars, analysis.beats
    ranked: dict[float, int] = {}

    def _put(t: float, priority: int) -> None:
        if 0.0 < t < duration:
            ranked[t] = max(priority, ranked.get(t, 0))

    # User-written section tags are hard anchors; tags `mvd prepare` derived compete with audio
    # structure cues, but inferred section boundaries still win over earlier raw audio cues so a
    # distinct section (such as a Bridge) is never deleted just because an audio spike occurred
    # 1-2 bars earlier.
    section_priority = 1 if analysis.lyric_tags_inferred else 2
    inferred_section_times: set[float] = set()
    for t, _ in section_timeline(analysis):
        snapped_t = _snap_anchor(t, bars, beats)
        _put(snapped_t, section_priority)
        if analysis.lyric_tags_inferred and 0.0 < snapped_t < duration:
            inferred_section_times.add(snapped_t)
    kept_handoffs = _spaced_handoffs(ctx, handoff_cuts)
    handoff_set = {round(t, 3) for t in kept_handoffs}
    for t in kept_handoffs:
        _put(t, 3)  # already placed inside the silent handoff gap
    tail = ctx.feats.tail_start
    if tail is not None and 0.0 < tail < duration:
        tail = _snap_anchor(tail, bars, beats)
        _put(tail, 3)

    # Audio structure: anchor where two different signals agree within half a bar, or where the
    # genre promotes a signal on its own. Lone signals only raise their cut's salience.
    bar_s = float(np.median(np.diff(bars))) if len(bars) >= 2 else 4 * ctx.beat_s
    window = 0.5 * bar_s
    signals = sorted(_structure_signals(ctx))
    hints: dict[float, str] = {}
    used = [False] * len(signals)
    for i, (t, kind) in enumerate(signals):
        if used[i]:
            continue
        cluster = [
            (j, sig) for j, sig in enumerate(signals) if not used[j] and abs(sig[0] - t) <= window
        ]
        for j, _ in cluster:
            used[j] = True
        kinds = {k for _, (_, k) in cluster}
        times = [tt for _, (tt, _) in cluster]
        center = min(times, key=lambda tt: sum(abs(tt - o) for o in times))
        if len(kinds) >= 2 or kinds & set(ctx.base.anchor_signals):
            _put(center, 1)
        else:
            hints[center] = kind

    for mute in ctx.feats.drum_mutes:
        start = _snap(mute.start, beats, 0.25 * ctx.beat_s)
        if start is not None and 0.0 < start < duration:
            hints.setdefault(start, "mute_start")

    max_clip = max(0.1, ctx.video.max_clip_seconds)
    locks = [
        sp
        for sp in editorial_lock_spans(analysis, split_at=handoff_cuts)
        if sp.duration <= max_clip + 1e-6
    ]
    if locks:
        for t in list(ranked):
            if round(t, 3) not in handoff_set and _in_lock_interior(t, locks):
                hints.setdefault(t, "structure")
                del ranked[t]

    # Audio-only anchors need two bars of room from any other anchor, or they chop one section
    # into slivers; the stronger anchor (lyric tags, handoffs, tail) wins. Inferred lyric section
    # starts (e.g. an inferred [Bridge]) also win over raw audio cues so an earlier audio spike
    # never deletes a section boundary.
    clearance = 2.0 * bar_s
    for t in sorted(t for t, p in ranked.items() if p == 1):
        neighbors = [o for o in ranked if o != t and abs(o - t) < clearance]
        if t in inferred_section_times:
            drop_t = any(ranked[o] > 1 for o in neighbors) or any(
                o < t and o in inferred_section_times for o in neighbors
            )
        else:
            drop_t = (
                any(ranked[o] > 1 for o in neighbors)
                or any(o in inferred_section_times for o in neighbors)
                or any(o < t for o in neighbors)
            )
        if drop_t:
            hints.setdefault(t, "structure")
            del ranked[t]

    anchors = [0.0, *sorted(ranked), duration]
    changed = True
    while changed and len(anchors) > 2:
        changed = False
        for k in range(len(anchors) - 1):
            a, b = anchors[k], anchors[k + 1]
            if b - a >= _floor(ctx, a, b, ctx.base, "low") - 1e-6:
                continue
            if k == 0:
                drop = k + 1
            elif k + 1 == len(anchors) - 1:
                drop = k
            else:
                drop = k if ranked.get(a, 0) < ranked.get(b, 0) else k + 1
            anchors.pop(drop)
            changed = True
            break
    kept = {round(a, 3) for a in anchors}
    if tail is not None and round(tail, 3) not in kept:
        tail = None
    return anchors, tail, hints


_STANDALONE_MIN_MOTION_SECONDS = 1.5


def _standalone_floor(video: VideoConfig) -> float:
    """Minimum clip length when every cut becomes its own standalone video generation.

    When ``multi_take_coverage`` is enabled, sub-second burst cuts are sliced from a
    longer generated take, so the genre's visual readability floor governs directly.
    """
    return 0.0 if video.multi_take_coverage else _STANDALONE_MIN_MOTION_SECONDS


def _floor(ctx: _Context, a: float, b: float, profile: GenreProfile, kind: str) -> float:
    """Shortest allowed clip: the genre's readability floor and standalone motion floor.

    ``video.min_clip_seconds`` / ``broll_min_clip_seconds`` do not apply in scored mode; the
    genre profile decides how short a shot can be read, while standalone 1:1 video generation
    (``multi_take_coverage=False``) enforces ``_STANDALONE_MIN_MOTION_SECONDS`` so clips have
    enough frames to develop motion.
    """
    del a, b  # the floor depends on the profile, section kind, and coverage mode
    floor = profile.rising_floor_seconds if kind == "rising" else profile.floor_seconds
    floor = max(floor, _standalone_floor(ctx.video))
    return min(floor, ctx.video.max_clip_seconds)


def _min_floor(ctx: _Context) -> float:
    floor = max(genre_mod.floor_range(ctx.genre), _standalone_floor(ctx.video))
    return min(floor, ctx.video.max_clip_seconds)


# ------------------------------------------------------------------------------ sections


def _section_family(label: str | None) -> tuple[str | None, str | None]:
    """(kind hinted by a lyric tag, repeat family such as 'chorus') for a section label."""
    if not label:
        return None, None
    low = label.lower()
    if _CONTRAST_RE.search(low):
        return "contrast", "bridge"
    if _RISING_RE.search(low):
        return "rising", "pre-chorus"
    m_low = _LOW_RE.search(low)
    if m_low:
        family = m_low.group(0)
        return "low", "post-chorus" if family.startswith("post") else family
    if _HIGH_RE.search(low):
        return "high", "chorus"
    if _ENDING_RE.search(low):
        return "low", "outro"
    if _INSTRUMENTAL_BREAK_RE.search(low):
        return "contrast", "bridge"
    return None, None


def _classify_sections(
    ctx: _Context, anchors: list[float], tail: float | None
) -> list[ScoredSection]:
    """Map each anchor-to-anchor span to a pacing kind, profile blend and target window."""
    analysis = ctx.analysis
    timeline = section_timeline(analysis)
    bars = analysis.bars
    mode = analysis.musical_features.mode if analysis.musical_features else None
    raw: list[tuple[float, float, str, str | None, str | None, float, float]] = []
    # "Loud" is relative: a modern master sits near full scale for most of the song.
    high_energy = max(_HIGH_ENERGY, float(np.percentile(ctx.energy, 65))) if ctx.energy else 0.7
    builds = ctx.feats.build_spans  # None: not measured (older analysis), so slope alone decides

    def _build_cover(a: float, b: float) -> float | None:
        if builds is None:
            return None
        covered = sum(max(0.0, min(b, s.end) - max(a, s.start)) for s in builds)
        return covered / max(1e-6, b - a)

    section_lines = _SectionLines(analysis)  # one index for every span, not a scan per span
    for a, b in zip(anchors[:-1], anchors[1:]):
        label = section_lines.between(timeline, a, b)
        hint, family = _section_family(label)
        # Bars are sorted, so the bars starting in [a, b) are one contiguous run.
        first_bar = bisect.bisect_left(bars, a - 1e-3)
        idxs = list(range(first_bar, bisect.bisect_left(bars, b - 1e-3))) or [_bar_index(bars, a)]
        values = [ctx.energy[i] for i in idxs] if ctx.energy else [0.5]
        e = float(np.mean(values))
        sl = _section_slope(values)
        if tail is not None and abs(a - tail) <= 1e-3:
            kind = "tail"
        elif hint in ("contrast", "rising", "high", "low"):
            kind = hint  # the lyric tags name the section; trust them over loudness
        elif e < high_energy and _is_build(sl, _build_cover(a, b)):
            kind = "rising"  # energy climbs and the drums accelerate: compress toward the drop
        elif e >= high_energy:
            kind = "high"
        else:
            kind = "low"
        raw.append((a, b, kind, label, family, e, sl))

    # The final chorus: the last run of high sections that shares one label (or the last high
    # section when the lyrics carry no tags).
    final_idx: set[int] = set()
    highs = [k for k, r in enumerate(raw) if r[2] == "high"]
    if len(highs) >= 2:
        last = highs[-1]
        final_idx.add(last)
        k = last - 1
        while k >= 0 and raw[k][2] == "high" and raw[k][3] == raw[last][3] and raw[k][3]:
            final_idx.add(k)
            k -= 1

    # Drive is measured over the whole run of anchor spans sharing one label, so singer handoffs
    # inside a chorus do not flip the profile blend from shot to shot.
    run_drive: list[float] = []
    k = 0
    while k < len(raw):
        end = k
        while end + 1 < len(raw) and raw[end + 1][3] is not None and raw[end + 1][3] == raw[k][3]:
            end += 1
        value = _drive(ctx, raw[k][0], raw[end][1])
        run_drive.extend([value] * (end - k + 1))
        k = end + 1

    seen: dict[str, int] = {}
    sections: list[ScoredSection] = []
    prev_label: str | None = None
    for k, (a, b, kind, label, family, e, sl) in enumerate(raw):
        new_occurrence = label != prev_label
        prev_label = label
        if kind == "contrast":
            # Inverted polarity: after/before fast cutting, stretch long; otherwise ramp up.
            neighbors = [raw[j][2] for j in (k - 1, k + 1) if 0 <= j < len(raw)]
            kind = "stretch" if any(n in ("high", "rising") for n in neighbors) else "rising"
        drive = run_drive[k]
        profile = genre_mod.blended_profile(ctx.genre, drive)
        scale = ctx.video.pacing_scale
        if family and new_occurrence:
            seen[family] = seen.get(family, 0) + 1
        if family and kind in ("low", "high") and seen.get(family, 0) >= 2:
            scale *= _REPEAT_TIGHTEN
        if k in final_idx:
            scale *= _FINAL_TIGHTEN if seen.get("chorus", 0) >= 2 else _REPEAT_TIGHTEN
        if kind == "tail":
            ramp: tuple[float, ...] = (0.0, 0.0)
        elif kind == "rising":
            build = _MINOR_BUILD if mode == "minor" else 1.0
            ramp = tuple(v * scale * build for v in profile.rising)
        else:
            lo, hi = {"low": profile.low, "high": profile.high, "stretch": profile.stretch}[kind]
            hold = _MAJOR_HOLD if mode == "major" and kind == "low" else 1.0
            ramp = (lo * scale * hold, hi * scale * hold)
        sections.append(
            ScoredSection(
                start=a,
                end=b,
                kind=kind,
                label=label,
                energy=round(e, 3),
                slope=round(sl, 3),
                window_beats=(round(ramp[0], 3), round(ramp[-1], 3)),
                ramp_beats=tuple(round(v, 3) for v in ramp),
                drive=drive,
                profile=profile,
                final=k in final_idx,
            )
        )
    return sections


def _is_build(slope: float, cover: float | None) -> bool:
    """A build-up needs a rising energy slope and accelerating onsets (when those are measured).

    A steady slope alone (a verse that just gets louder) keeps its section pacing; accelerating
    onsets over most of a section with any upward trend still count when the slope is gentle.
    """
    if cover is None:
        return slope >= _RISING_SLOPE
    return slope > 0.0 and ((slope >= _RISING_SLOPE and cover > 0.0) or cover >= 0.5)


def _target_window(
    section: ScoredSection, mid: float, beat_s: float, in_fill: bool
) -> tuple[float, float]:
    """Target clip window in seconds at time ``mid``."""
    if in_fill and section.kind == "high":
        return 0.75 * beat_s, 1.5 * beat_s  # 1-beat accents on drum fills
    if section.kind == "rising":
        span = max(1e-6, section.end - section.start)
        p = min(1.0, max(0.0, (mid - section.start) / span))
        ramp = section.ramp_beats
        target = float(np.interp(p, np.linspace(0.0, 1.0, len(ramp)), ramp))
        return 0.75 * target * beat_s, 1.25 * target * beat_s
    lo, hi = section.window_beats
    return min(lo, hi) * beat_s, max(lo, hi) * beat_s


# ------------------------------------------------------------------------------- scoring


def _candidate_salience(
    ctx: _Context, times: list[float], profile: GenreProfile, hints: dict[float, str]
) -> list[float]:
    """Cut-worthiness of each candidate time under ``profile`` (negative means avoid)."""
    analysis, feats, energy = ctx.analysis, ctx.feats, ctx.energy
    bars, beats = analysis.bars, analysis.beats
    bar_arr = np.asarray(bars, dtype=np.float64) if bars else np.zeros(0)
    n_beats = len(beats)
    strength_ok = len(feats.beat_strength) == n_beats
    snare_ok = len(feats.beat_snare) == n_beats
    crash_ok = len(feats.beat_crash) == n_beats
    fills = _fill_bars(analysis, feats)
    first_downbeat = _beat_index(beats, bars[0]) if bars else None
    harmonic = feats.beat_harmonic_change if len(feats.beat_harmonic_change) == n_beats else []
    chord_set = {round(t, 3) for t in feats.chord_changes}
    cadence_set = {round(t, 3) for t in feats.cadences}
    lines = [
        (ln.start, ln.end)
        for ln in analysis.lyric_lines
        if ln.start is not None and ln.end is not None and ln.end > ln.start
    ]
    aligned_lines = _aligned_phrase_lines(analysis)
    windows = analysis.vocal_windows
    words = feats.word_spans
    locked_spans = [
        (e.audio_start_sec, e.audio_end_sec)
        for e in (analysis.stem_autopsy.events if analysis.stem_autopsy is not None else ())
        if e.editorial_lock and e.audio_end_sec > e.audio_start_sec
    ]
    scores: list[float] = []
    for t in times:
        score = 0.0
        is_downbeat = bar_arr.size > 0 and float(np.min(np.abs(bar_arr - t))) <= 0.03
        b_idx = _beat_index(beats, t)
        if b_idx is not None:
            if strength_ok:
                score += 0.6 * profile.drum_weight * feats.beat_strength[b_idx]
            if snare_ok:
                score += 0.5 * profile.drum_weight * feats.beat_snare[b_idx]
            if crash_ok and is_downbeat:
                score += 0.6 * profile.drum_weight * feats.beat_crash[b_idx]
            beat_t = round(beats[b_idx], 3)
            if beat_t in chord_set:
                strength = 0.5 + 0.5 * harmonic[b_idx] if harmonic else 1.0
                score += profile.harmony_weight * strength  # the chord moves here
            if beat_t in cadence_set:
                score += 0.5 * profile.harmony_weight  # V->I resolution: the strongest of them
            if profile.phrase_beats and first_downbeat is not None:
                offset = b_idx - first_downbeat
                if offset >= 0 and offset % profile.phrase_beats == 0:
                    score += 1.0  # macro phrase start (16/32-beat EDM phrasing)
        if is_downbeat:
            score += profile.downbeat_weight
            bar_i = _bar_index(bars, t + 1e-3)
            if bar_i > 0 and energy[bar_i] - energy[bar_i - 1] >= 0.15:
                score += profile.spike_weight  # sudden energy spike lands here
            if bar_i - 1 in fills:
                score += profile.fill_weight  # downbeat right after a drum fill
        # Where the music has left the grid (rubato, a ritardando, a free-time tag), the grid's
        # beats and downbeats are not what the ear follows: they count for less, and the singer's
        # phrasing (breaths, phrase entries) counts for more.
        loose = 1.0 - _pulse_at(ctx, t)
        score *= 1.0 - _LOOSE_GRID_DISCOUNT * loose
        if loose > 0.0 and any(0.0 <= w.start - t <= _PHRASE_ENTRY_LEAD for w in windows):
            score += profile.breath_weight * loose  # just ahead of a sung phrase
        hint = hints.get(round(t, 3))
        if hint is not None:
            score += _LONE_SIGNAL_BONUS
        inside_window = None
        for w in windows:
            if w.start + 0.12 < t < w.end - 0.12:
                inside_window = w
                break
        inside_aligned_line = any(s + 0.10 < t < e - 0.10 for s, e in aligned_lines)
        at_line_boundary = bool(aligned_lines) and (
            not inside_aligned_line
            and (
                any(
                    a_e - 0.05 <= t <= b_s + 0.05 and b_s >= a_e - 0.02
                    for (_, a_e), (b_s, _) in zip(aligned_lines[:-1], aligned_lines[1:])
                )
                or any(0.0 <= s - t <= _LINE_EDGE_TOL for s, _ in aligned_lines)
                or any(0.0 <= t - e <= _LINE_EDGE_TOL for _, e in aligned_lines)
            )
        )
        if inside_window is None:
            between = any(
                a.end <= t <= b.start and b.start - a.end >= _MIN_VOCAL_GAP
                for a, b in zip(windows[:-1], windows[1:])
            )
            if between or at_line_boundary:
                bonus_scale = 1.2 if at_line_boundary else 1.0
                score += bonus_scale * profile.breath_weight * (1.0 + loose)
        else:
            if at_line_boundary:
                # Real line/phrase boundary inside a continuous vocal window: prefer cutting here
                # instead of slicing mid-sentence.
                score += 1.2 * profile.breath_weight * (1.0 + loose)
            else:
                score -= 0.5
                bar_i = _bar_index(bars, t)
                if inside_window.duration >= 2.0 and energy and energy[bar_i] >= 0.75:
                    score -= 1.5  # sustained vocal climax: never cut across the singer's mouth
        if words:
            if any(w.start + 0.03 < t < w.end - 0.03 for w in words):
                score -= 2.5  # mid-word: the jarring cut across a sung syllable
            elif inside_aligned_line:
                score -= 1.4  # inside an aligned lyric phrase: prefer line boundary/breath
            elif any(s + 0.08 < t < e - 0.08 for s, e in lines):
                score -= 0.5  # between words inside an unaligned line
        elif inside_aligned_line:
            score -= 2.0  # aligned lyric line interior without word timestamps: likely mid-phrase
        elif any(s + 0.08 < t < e - 0.08 for s, e in lines):
            score -= 1.0  # no word timing: an unaligned line interior may be mid-word
        if locked_spans and any(s + 0.05 < t < e - 0.05 for s, e in locked_spans):
            score -= 2.5  # hard editorial lock (e.g. drum dropout or vocal vulnerability peak)
        scores.append(round(score, 4))
    return scores


def _equal_split(a: float, b: float, max_clip: float) -> list[float]:
    parts = max(1, math.ceil((b - a) / max_clip - 1e-9))
    return [round(a + (b - a) * k / parts, 3) for k in range(parts + 1)]


def _bucket_cost(duration: float, buckets: Sequence[float]) -> float:
    """Soft cost for a clip that misses every practical source-clip length.

    Clips well under the shortest bucket are slices of a longer take and cost nothing; the rest
    cost up to ``_BUCKET_WEIGHT`` as they move half an octave away from the nearest bucket.
    """
    if not buckets or duration < 0.75 * buckets[0]:
        return 0.0
    miss = min(abs(math.log2(duration / b)) for b in buckets)
    return _BUCKET_WEIGHT * min(1.0, miss / 0.5)


def _in_lock_interior(t: float, locks: Sequence[TimeSpan]) -> bool:
    return any(sp.start + 1e-3 < t < sp.end - 1e-3 for sp in locks)


def _solve_section(
    ctx: _Context,
    section: ScoredSection,
    times: list[float],
    salience: list[float],
    *,
    locks: Sequence[TimeSpan] = (),
    drop_payoff: bool = False,
) -> list[float]:
    """Best cut sequence from ``section.start`` to ``section.end`` (both included)."""
    a, b = section.start, section.end
    video = ctx.video
    max_clip = max(0.1, video.max_clip_seconds)
    section_locks = [
        sp
        for sp in (
            TimeSpan(start=max(a, lk.start), end=min(b, lk.end))
            for lk in locks
            if min(b, lk.end) > max(a, lk.start) + 1e-3
        )
        if sp.duration <= max_clip + 1e-6
    ]
    if section.kind == "tail":
        if section_locks:
            return [
                round(a, 3),
                *(round(t, 3) for t in _split_preserving_locks(a, b, max_clip, section_locks)),
            ]
        return _equal_split(a, b, max_clip)  # one uncut hold over the fading tail
    inner = [(t, s) for t, s in zip(times, salience) if a + 1e-6 < t < b - 1e-6]
    # Reward clips that hold complete vocal phrases (aligned lyric lines when available, else
    # coarse vocal windows) so cuts avoid chopping sung lines in half.
    aligned_lines = _aligned_phrase_lines(ctx.analysis)
    if aligned_lines:
        phrase_spans = [
            TimeSpan(start=s, end=e) for s, e in aligned_lines if e > a - 0.2 and s < b + 0.2
        ]
    else:
        phrase_spans = [
            w for w in ctx.analysis.vocal_windows if w.end > a - 0.2 and w.start < b + 0.2
        ]
    bars = ctx.analysis.bars
    fills = _fill_bars(ctx.analysis, ctx.feats)
    profile = section.profile
    monotony_weight = video.anti_monotony_weight * profile.anti_monotony
    buckets = list(video.clip_bucket_seconds)

    def _run_dp(cand_inner: list[tuple[float, float]]) -> list[float] | None:
        pts = [a, *(t for t, _ in cand_inner), b]
        sal = [0.0, *(s for _, s in cand_inner), 0.0]
        n = len(pts)
        # dp[j]: {(clip length in beats, run of equal lengths): (cost, prev node, prev state)}
        dp: list[dict[tuple[int, int], tuple[float, int, tuple[int, int] | None]]] = [
            {} for _ in range(n)
        ]
        dp[0][(-1, 0)] = (0.0, -1, None)
        for j in range(1, n):
            for i in range(j - 1, -1, -1):
                dur = pts[j] - pts[i]
                if dur > max_clip + 1e-6:
                    break
                if not dp[i]:
                    continue
                mid = 0.5 * (pts[i] + pts[j])
                in_fill = bool(fills) and _bar_index(bars, mid) in fills
                floor = _floor(ctx, pts[i], pts[j], profile, "rising" if in_fill else section.kind)
                if dur < floor - 1e-6:
                    continue
                lo_s, hi_s = _target_window(section, mid, ctx.beat_s, in_fill)
                clamped_to_ceiling = lo_s >= max_clip - 1e-6
                if drop_payoff and i == 0:
                    # Resolve a rising build into a slightly held payoff shot on the drop.
                    hi_s = min(max_clip, max(hi_s, hi_s * _DROP_PAYOFF_HOLD))
                # A target below the floor would make every legal clip equally "too long" and push
                # the solver toward fewer, longer clips; the shortest legal clip is closest.
                lo_s, hi_s = max(lo_s, floor), max(hi_s, floor)
                miss = math.log2(lo_s / dur) if dur < lo_s else max(0.0, math.log2(dur / hi_s))
                fit = miss + miss * miss
                continuity = sum(
                    min(1.0, sp.duration)
                    for sp in phrase_spans
                    if pts[i] - 0.12 <= sp.start and sp.end <= pts[j] + 0.12
                )
                clip_cost = (
                    _FIT_WEIGHT * fit
                    - _SALIENCE_WEIGHT * sal[j]
                    - profile.phrase_weight * continuity
                    + _bucket_cost(dur, buckets)
                )
                length = max(1, round(dur / ctx.beat_s))
                eff_monotony = 0.0 if clamped_to_ceiling else monotony_weight
                for (prev_len, prev_run), (cost, _, _) in dp[i].items():
                    run = prev_run + 1 if prev_len == length else 1
                    monotony = eff_monotony * (run - 2) if run >= 3 else 0.0
                    total = cost + clip_cost + monotony
                    state = (length, min(run, 3))
                    best = dp[j].get(state)
                    if best is None or total < best[0]:
                        dp[j][state] = (total, i, (prev_len, prev_run))
        if not dp[n - 1]:
            return None
        state = min(dp[n - 1], key=lambda k: dp[n - 1][k][0])
        node = n - 1
        chosen = [pts[node]]
        while node > 0:
            _, prev_node, prev_state = dp[node][state]
            node = prev_node
            state = prev_state  # type: ignore[assignment]
            chosen.append(pts[node])
        chosen.reverse()
        return [round(t, 3) for t in chosen]

    if section_locks:
        filtered = [(t, s) for t, s in inner if not _in_lock_interior(t, section_locks)]
        cand_map = {round(t, 3): s for t, s in filtered}
        pts_check = [a, *sorted(cand_map), b]
        need_edges = any(p2 - p1 > max_clip - 1e-6 for p1, p2 in zip(pts_check[:-1], pts_check[1:]))
        if need_edges:
            for sp in section_locks:
                for edge in (round(sp.start, 3), round(sp.end, 3)):
                    if a + 1e-6 < edge < b - 1e-6 and edge not in cand_map:
                        cand_map[edge] = 0.0
            filtered = sorted(cand_map.items())
        chosen = _run_dp(filtered)
        if chosen is not None:
            return chosen
        if not need_edges:
            for sp in section_locks:
                for edge in (round(sp.start, 3), round(sp.end, 3)):
                    if a + 1e-6 < edge < b - 1e-6 and edge not in cand_map:
                        cand_map[edge] = 0.0
            chosen = _run_dp(sorted(cand_map.items()))
            if chosen is not None:
                return chosen
        return [
            round(a, 3),
            *(round(t, 3) for t in _split_preserving_locks(a, b, max_clip, section_locks)),
        ]

    chosen = _run_dp(inner)
    return chosen if chosen is not None else _equal_split(a, b, max_clip)


def _aligned_phrase_lines(analysis: Analysis) -> list[tuple[float, float]]:
    """Aligned sung lyric lines ``(start, end)`` carrying real acoustic phrase boundaries."""
    return sorted(
        (ln.start, ln.end)
        for ln in analysis.lyric_lines
        if ln.start is not None
        and ln.end is not None
        and ln.end > ln.start
        and ln.timing_source in ("aligned", "manual")
    )


def _vocal_lines(analysis: Analysis) -> list[tuple[float, float]]:
    """Sung phrases with real breaths between them: aligned lyric lines, else vocal windows.

    Estimated line timings tile the vocal windows end to end and carry no breath information.
    """
    lines = _aligned_phrase_lines(analysis)
    if len(lines) >= 2:
        return lines
    return [(w.start, w.end) for w in analysis.vocal_windows]


def _lj_target(
    side: str,
    line_end: float,
    next_start: float,
    offset: float,
    words: Sequence[TimeSpan],
) -> float | None:
    """Where an L-cut (picture changes under the outgoing line's tail) or a J-cut (the incoming
    line starts over the old picture) puts the cut, or None if it would clip a word's attack."""
    lo, hi = _LJ_RANGE
    if side == "L":
        target = line_end - offset
        if not words:
            return target  # a line usually ends on a held note; cut inside its sustain
        held = [w for w in words if w.start < target < w.end]
        if not held:
            return target
        w = held[0]
        # Inside the outgoing line's last, sustained word is the classic L-cut; any other word
        # is only usable away from its attack.
        return target if target - w.start >= _LJ_ATTACK else None
    if not words:
        return None  # without word timing a J-cut would land on an unknown syllable
    # J-cut: the next earliest word boundary 0.2-0.5 s into the incoming line.
    edges = sorted({round(w.start, 3) for w in words} | {round(w.end, 3) for w in words})
    for edge in edges:
        if next_start + lo <= edge <= next_start + hi and not any(
            w.start < edge < w.end for w in words
        ):
            return edge
    return None


def _apply_lj_cuts(
    ctx: _Context,
    sections: Sequence[ScoredSection],
    cuts: list[float],
    anchors: Sequence[float],
    locks: Sequence[TimeSpan] = (),
) -> tuple[list[float], set[float]]:
    """Offset cuts that sit in a vocal breath of a calm section into an L- or J-cut.

    Applies where the section's profile sets ``lj_offset_seconds`` (ballads, and blended into
    the quiet sections of pop, rock and EDM). L and J alternate so the device does not become a
    pattern; anchors (section tags, handoffs, tail) never move, and both neighboring clips stay
    within their length bounds.
    """
    video = ctx.video
    if not video.lj_cuts or len(cuts) < 3:
        return cuts, set()
    lines = _vocal_lines(ctx.analysis)
    if len(lines) < 2:
        return cuts, set()
    words = ctx.feats.word_spans
    fps = max(1, video.fps)
    max_clip = max(0.1, video.max_clip_seconds)
    fixed = {round(a, 3) for a in anchors}
    out = list(cuts)
    moved: set[float] = set()
    use_l = True
    for k in range(1, len(out) - 1):
        t = out[k]
        if round(t, 3) in fixed:
            continue
        section = next((s for s in sections if s.start <= t < s.end), None)
        if section is None or section.kind not in ("low", "stretch"):
            continue
        offset = section.profile.lj_offset_seconds
        if offset < 0.15:
            continue
        offset = min(_LJ_RANGE[1], max(_LJ_RANGE[0], offset))
        gap = next(
            (
                (a_end, b_start)
                for (_, a_end), (b_start, _) in zip(lines[:-1], lines[1:])
                if a_end - 0.05 <= t <= b_start + 0.05 and b_start - a_end >= _MIN_VOCAL_GAP
            ),
            None,
        )
        if gap is None:
            continue
        floor = _floor(ctx, out[k - 1], out[k + 1], section.profile, section.kind)
        for side in ("L", "J") if use_l else ("J", "L"):
            target = _lj_target(side, gap[0], gap[1], offset, words)
            if target is None:
                continue
            target = round(round(target * fps) / fps, 3)
            if locks and _in_lock_interior(target, locks):
                continue
            left, right = target - out[k - 1], out[k + 1] - target
            if min(left, right) >= floor - 1e-6 and max(left, right) <= max_clip + 1e-6:
                out[k] = target
                moved.add(target)
                use_l = not use_l
                break
    return out, moved


def _apply_anticipation(
    ctx: _Context,
    cuts: list[float],
    keep: set[float] | None = None,
    locks: Sequence[TimeSpan] = (),
) -> list[float]:
    """Move each interior cut a few frames ahead of its beat (pre-beat anticipation).

    A cut is left on its beat when moving it would land inside a sung word (or a lyric line when
    no word timing exists) or push either neighboring clip out of its length bounds.
    """
    video, analysis = ctx.video, ctx.analysis
    frames = video.cut_anticipation_frames
    if frames <= 0 or len(cuts) < 3:
        return cuts
    if frames >= 2 and analysis.tempo_bpm > _FAST_TEMPO_ANTICIPATION_BPM:
        frames = 1
    delta = frames / max(1, video.fps)
    words = ctx.feats.word_spans
    lines = [
        (ln.start, ln.end)
        for ln in analysis.lyric_lines
        if ln.start is not None and ln.end is not None and ln.end > ln.start
    ]
    max_clip = max(0.1, video.max_clip_seconds)

    def _fits(a: float, b: float) -> bool:
        span = b - a
        floor = _min_floor(ctx)
        return floor - 1e-6 <= span <= max_clip + 1e-6

    def _lands_in_vocal(t: float, original: float) -> bool:
        if words and any(w.start < t < w.end and not w.start < original < w.end for w in words):
            return True
        return any(s < t < e and not s < original < e for s, e in lines)

    out = [cuts[0]]
    for k in range(1, len(cuts) - 1):
        moved = round(cuts[k] - delta, 3)
        if keep and cuts[k] in keep:
            out.append(cuts[k])  # an L/J cut is placed off the beat on purpose
        elif _pulse_at(ctx, cuts[k]) < _LOOSE_PULSE:
            out.append(cuts[k])  # no pulse to anticipate: the cut follows the phrasing
        elif (
            moved > out[-1]
            and not _lands_in_vocal(moved, cuts[k])
            and not (locks and _in_lock_interior(moved, locks))
            and _fits(out[-1], moved)
            and _fits(moved, cuts[k + 1])
        ):
            out.append(moved)
        else:
            out.append(cuts[k])
    out.append(cuts[-1])
    return out


# ---------------------------------------------------------------------------------- API


def _context(analysis: Analysis, video: VideoConfig, genre_override: str) -> _Context | None:
    duration = analysis.duration
    beats = [b for b in analysis.beats if 0.0 < b < duration]
    if len(beats) < 8:
        return None
    beat_s = float(np.median(np.diff(np.asarray(beats, dtype=np.float64))))
    if not math.isfinite(beat_s) or beat_s <= 0.0:
        return None
    feats = analysis.cut_features or CutFeatures()
    genre = resolve_genre(analysis, genre_override)
    return _Context(
        analysis=analysis,
        video=video,
        feats=feats,
        energy=_bar_energy(analysis, feats),
        beat_s=beat_s * feats.visual_beat_multiple,
        lyric_spans=_effective_aligned_lyric_spans(analysis),
        genre=genre,
        base=genre_mod.profile_for(genre),
    )


def scored_sections(
    analysis: Analysis,
    video: VideoConfig,
    *,
    handoff_cuts: Sequence[float] = (),
    genre_override: str = "auto",
) -> list[ScoredSection]:
    """The anchor-to-anchor sections and pacing targets the scored cutter solves (diagnostics)."""
    ctx = _context(analysis, video, genre_override)
    if ctx is None:
        return []
    anchors, tail, _ = _hard_anchors(ctx, handoff_cuts)
    return _classify_sections(ctx, anchors, tail)


def _lookup_section_target_asl(
    label: str | None, section_target_asl: Mapping[str, float] | None
) -> float | None:
    """Resolve a positive finite ``target_asl_sec`` for ``label`` from an optional section map."""
    norm_label = " ".join((label or "").strip().casefold().split())
    if not section_target_asl or not norm_label:
        return None
    family, partial = _section_family(label)[1], None
    for raw_key, raw_val in section_target_asl.items():
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            continue
        val, norm_key = float(raw_val), " ".join(str(raw_key).strip().casefold().split())
        if not (math.isfinite(val) and val > 0.0 and norm_key):
            continue
        if norm_key == norm_label:
            return val
        key_family = _section_family(raw_key)[1]
        if family is not None and key_family is not None and key_family != family:
            continue
        if partial is None and (
            norm_key in norm_label
            or norm_label in norm_key
            or (family is not None and key_family == family)
        ):
            partial = val
    return partial


def _tighten_climactic_section_for_asl(
    ctx: _Context, section: ScoredSection, inside: list[float], salience: list[float],
    sec_cuts: list[float], *, locks: Sequence[TimeSpan], drop_payoff: bool,
    section_target_asl: Mapping[str, float] | None,
) -> list[float]:  # fmt: skip
    """Tighten a climactic/high section when planned ASL lags ``target_asl_sec``."""
    span = section.end - section.start
    if section.kind != "high" or len(sec_cuts) < 2 or span <= 0.0:
        return sec_cuts
    actual_asl = span / max(1, len(sec_cuts) - 1)
    target_asl = _lookup_section_target_asl(section.label, section_target_asl)
    if target_asl is None and section.final:
        hi_s = max(section.window_beats) * ctx.beat_s
        target_asl = hi_s if hi_s > 0.0 else None
    if target_asl is None or target_asl <= 0.0:
        return sec_cuts
    floor = _floor(ctx, section.start, section.end, section.profile, section.kind)
    eff = max(floor, target_asl)
    if actual_asl <= eff * 1.15:
        return sec_cuts
    scale = max(0.45 if section.final else 0.55, min(0.90, eff / actual_asl))
    fl_b = floor / max(1e-6, ctx.beat_s)
    new_lo = max(fl_b, round(section.window_beats[0] * scale, 3))
    tightened = replace(
        section,
        window_beats=(new_lo, max(new_lo, round(section.window_beats[1] * scale, 3))),
        ramp_beats=tuple(max(fl_b, round(v * scale, 3)) for v in section.ramp_beats),
    )
    cand = _solve_section(
        ctx, tightened, inside, salience, locks=locks,
        drop_payoff=False if section.final else drop_payoff,
    )  # fmt: skip
    if len(cand) > len(sec_cuts) and abs(span / max(1, len(cand) - 1) - eff) < abs(
        actual_asl - eff
    ):
        log.info(
            "Scored cutter: tightened climactic %r ASL %.2fs -> %.2fs (target %.2fs)",
            section.label or section.kind, actual_asl, span / max(1, len(cand) - 1), eff,
        )  # fmt: skip
        return cand
    return sec_cuts


def scored_cut_points(
    analysis: Analysis,
    video: VideoConfig,
    *,
    handoff_cuts: Sequence[float] = (),
    genre_override: str = "auto",
    section_target_asl: Mapping[str, float] | None = None,
) -> list[float]:
    """Cut points from the scored engine, or ``[]`` when there is no usable beat grid."""
    ctx = _context(analysis, video, genre_override)
    if ctx is None:
        return []
    duration = analysis.duration
    anchors, tail, hints = _hard_anchors(ctx, handoff_cuts)
    sections = _classify_sections(ctx, anchors, tail)

    beats = [b for b in analysis.beats if 0.0 < b < duration]
    pool: set[float] = {round(b, 3) for b in beats}
    pool.update(round(b, 3) for b in analysis.bars if 0.0 < b < duration)
    beat_arr = np.asarray(beats, dtype=np.float64)
    for prev_w, next_w in zip(analysis.vocal_windows[:-1], analysis.vocal_windows[1:]):
        if next_w.start - prev_w.end >= _MIN_VOCAL_GAP:
            mid = 0.5 * (prev_w.end + next_w.start)
            nearest = float(beat_arr[int(np.argmin(np.abs(beat_arr - mid)))])
            in_gap = prev_w.end <= nearest <= next_w.start
            on_grid = in_gap and _pulse_at(ctx, mid) >= _LOOSE_PULSE
            pool.add(round(nearest if on_grid else mid, 3))
    for w in analysis.vocal_windows:
        entry = w.start - _PHRASE_ENTRY_LEAD / 2
        if entry > 0.0 and _pulse_at(ctx, entry) < _LOOSE_PULSE:
            pool.add(round(entry, 3))  # off the grid, the phrase entry is the cut point
    aligned_lines = _aligned_phrase_lines(analysis)
    for idx, (line_s, line_e) in enumerate(aligned_lines):
        prev_end = aligned_lines[idx - 1][1] if idx > 0 else 0.0
        next_start = aligned_lines[idx + 1][0] if idx + 1 < len(aligned_lines) else duration
        if idx > 0 and line_s >= prev_end - 0.02:
            gap = line_s - prev_end
            if gap >= 0.25:
                gap_t = line_s - 0.06
            elif gap >= _MIN_LINE_GAP:
                gap_t = 0.5 * (prev_end + line_s)
            else:
                gap_t = line_s
            if beat_arr.size > 0:
                nearest = float(beat_arr[int(np.argmin(np.abs(beat_arr - gap_t)))])
                in_gap = prev_end - 0.02 <= nearest <= line_s + 0.02
                on_grid = in_gap and _pulse_at(ctx, gap_t) >= _LOOSE_PULSE
                pool.add(round(nearest if on_grid else gap_t, 3))
            else:
                pool.add(round(gap_t, 3))
        elif idx == 0 and line_s >= 0.15:
            pool.add(round(max(0.0, line_s - 0.06), 3))
        if (idx == len(aligned_lines) - 1 and duration - line_e >= 0.15) or (
            next_start - line_e >= 0.35
        ):
            pool.add(round(min(duration, line_e + 0.06), 3))
    pool.update(hints)
    times = sorted(t for t in pool if 0.0 < t < duration)

    locks = [
        sp
        for sp in editorial_lock_spans(analysis, split_at=handoff_cuts)
        if sp.duration <= max(0.1, video.max_clip_seconds) + 1e-6
    ]
    cuts: list[float] = [0.0]
    for sec_idx, section in enumerate(sections):
        follows_rising = (
            sec_idx > 0 and section.kind == "high" and sections[sec_idx - 1].kind == "rising"
        )
        inside = [t for t in times if section.start < t < section.end]
        salience = _candidate_salience(ctx, inside, section.profile, hints)
        sec_cuts = _solve_section(
            ctx, section, inside, salience, locks=locks, drop_payoff=follows_rising
        )
        sec_cuts = _tighten_climactic_section_for_asl(
            ctx,
            section,
            inside,
            salience,
            sec_cuts,
            locks=locks,
            drop_payoff=follows_rising,
            section_target_asl=section_target_asl,
        )
        cuts.extend(sec_cuts[1:])
    cuts = sorted({round(c, 3) for c in cuts})
    if cuts[0] != 0.0:
        cuts.insert(0, 0.0)
    if cuts[-1] != round(duration, 3):
        cuts.append(round(duration, 3))
    log.info(
        "Scored cutter (%s): %d sections, %d shots (%s)",
        ctx.genre,
        len(sections),
        len(cuts) - 1,
        ", ".join(f"{s.kind}@{s.start:.1f}s" for s in sections),
    )
    cuts, lj = _apply_lj_cuts(ctx, sections, cuts, anchors, locks=locks)
    if lj:
        log.info("Scored cutter: %d L/J cut(s) offset off vocal breaths", len(lj))
    return _apply_anticipation(ctx, cuts, lj, locks=locks)


def scored_transitions(
    analysis: Analysis,
    video: VideoConfig,
    cuts: Sequence[float],
    *,
    handoff_cuts: Sequence[float] = (),
    genre_override: str = "auto",
) -> list[str]:
    """The transition into each shot ``[cuts[k], cuts[k+1]]`` ('cut', 'blend' or 'flash').

    Hard cuts where the drums drive the moment; a dissolve into calm, low-percussion passages,
    onto a chord change the drums do not mark, and into the outro tail for genres that use them
    (ballads, EDM breakdowns); a white flash
    onto a sudden energy spike in genres that mark drops that way. The first shot is always 'cut'.
    """
    n_shots = max(0, len(cuts) - 1)
    ctx = _context(analysis, video, genre_override)
    if ctx is None or n_shots == 0:
        return ["cut"] * n_shots
    anchors, tail, _ = _hard_anchors(ctx, handoff_cuts)
    sections = _classify_sections(ctx, anchors, tail)
    beats, bars = analysis.beats, analysis.bars
    strength = ctx.feats.beat_strength if len(ctx.feats.beat_strength) == len(beats) else []
    harmonic = (
        ctx.feats.beat_harmonic_change if len(ctx.feats.beat_harmonic_change) == len(beats) else []
    )
    tol = (video.cut_anticipation_frames + 1) / max(1, video.fps)

    def _section_at(t: float) -> ScoredSection | None:
        for s in sections:
            if s.start - tol <= t < s.end - tol:
                return s
        return sections[-1] if sections else None

    out = ["cut"]
    for k in range(1, n_shots):
        t = cuts[k]
        section = _section_at(t)
        if section is None:
            out.append("cut")
            continue
        profile = section.profile
        b_idx = _beat_index(beats, t, tol=tol + 0.03)
        drums = strength[b_idx] if strength and b_idx is not None else 0.5
        bar_i = _bar_index(bars, t + tol)
        spike = (
            bar_i > 0
            and bool(ctx.energy)
            and ctx.energy[bar_i] - ctx.energy[bar_i - 1] >= 0.3
            and abs(bars[bar_i] - t) <= tol + 0.03
        )
        if spike and profile.drop_transition == "flash":
            out.append("flash")
        elif section.kind == "tail" and ctx.base.calm_transition == "blend":
            out.append("blend")  # hold into the fade
        elif (
            section.kind in ("low", "stretch")
            and profile.calm_transition == "blend"
            and drums < 0.35
        ):
            out.append("blend")
        elif (
            section.kind != "rising"
            and profile.calm_transition == "blend"
            and drums < 0.25
            and harmonic
            and b_idx is not None
            and harmonic[b_idx] >= 0.5
        ):
            out.append("blend")  # the harmony, not the drums, moves here: dissolve on the chord
        else:
            out.append("cut")
    return out


def auto_transition_seconds(
    video: VideoConfig,
    *,
    transition: str | None = None,
    tempo_bpm: float | None = None,
    genre: str | None = None,
) -> float:
    """Dissolve/flash length for automatically typed transitions (bounded by handles at assembly).

    When ``video.transition_seconds > 0``, the user's explicit value wins. Otherwise, when
    ``tempo_bpm`` is known, transition length scales with beat duration and transition type:
    crisp flashes (~0.3 beats), punchy whips (~0.45 beats), and lyrical dissolves (~0.85 beats,
    or ~1.25 beats on ballads).
    """
    if video.transition_seconds > 0:
        return video.transition_seconds
    valid_bpm = (
        float(tempo_bpm)
        if (
            tempo_bpm is not None
            and not isinstance(tempo_bpm, bool)
            and math.isfinite(tempo_bpm)
            and tempo_bpm > 0.0
        )
        else None
    )
    if valid_bpm is None:
        return _DEFAULT_AUTO_TRANSITION_SECONDS
    beat_s = 60.0 / valid_bpm
    kind = (transition or "").strip().lower()
    genre_key = (genre or "").strip().lower()
    if kind == "flash":
        return round(max(0.10, min(0.25, 0.30 * beat_s)), 3)
    if kind in ("whip", "whip_right"):
        return round(max(0.15, min(0.35, 0.45 * beat_s)), 3)
    if kind == "dip_black":
        return round(max(0.25, min(0.80, 0.75 * beat_s)), 3)
    if kind == "blend":
        if genre_key == "ballad":
            return round(max(0.35, min(1.00, 1.25 * beat_s)), 3)
        return round(max(0.25, min(0.70, 0.85 * beat_s)), 3)
    return _DEFAULT_AUTO_TRANSITION_SECONDS


def minimum_floor(analysis: Analysis, video: VideoConfig, genre_override: str = "auto") -> float:
    """The shortest clip the scored cutter may produce for this song (validates plugin cuts)."""
    genre = resolve_genre(analysis, genre_override)
    floor = max(genre_mod.floor_range(genre), _standalone_floor(video))
    return min(floor, video.max_clip_seconds)
