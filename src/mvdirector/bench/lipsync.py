# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Does a lip-sync backend tell a clip's own vocal from the wrong one?

No labels needed: every rendered singing take in a project is scored against its own audio slice
and against every other lip-sync shot's slice. A backend that measures sync ranks the own vocal at
the top (rank percentile near 1.0); chance is 0.5. With decoy shifts, each take is also scored
against its own vocal and a wrong vocal circularly shifted, to estimate how often the
``qc.video.lipsync_decoy_shifts`` rule passes the right audio and the wrong audio.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf

from mvdirector import media
from mvdirector.errors import ConfigError
from mvdirector.models import AssetKind, Shot, ShotType
from mvdirector.project import Project
from mvdirector.qc import lipsync

LipsyncBackend = Literal["mediapipe", "stable_syncnet"]
# (frames, fps, mono, sample_rate) -> correlation in [0, 1].
SyncScorer = Callable[[list[np.ndarray], float, np.ndarray, int], float]


@dataclass
class LipsyncTakeResult:
    shot: str
    attempt: int
    own: float
    others: list[float]
    rank_pct: float
    own_decoy_best: float | None = None
    wrong: float | None = None
    wrong_decoy_best: float | None = None


@dataclass
class LipsyncBenchSummary:
    backend: str
    takes: int
    mean_rank_pct: float
    top1_rate: float
    auc: float
    own_pass_rate: float
    wrong_pass_rate: float
    decoy_shifts: list[float] = field(default_factory=list)
    decoy_own_pass_rate: float | None = None
    decoy_wrong_pass_rate: float | None = None
    sampled_takes: int | None = None
    sampled_others: int | None = None
    sample_seed: int | None = None


@dataclass
class LipsyncBenchReport:
    summary: LipsyncBenchSummary
    takes: list[LipsyncTakeResult]

    def to_json(self) -> str:
        return json.dumps(
            {"summary": asdict(self.summary), "takes": [asdict(t) for t in self.takes]}, indent=1
        )


def build_scorer(
    backend: LipsyncBackend, max_lag_seconds: float, *, model_path: Path | None = None
) -> SyncScorer:
    """A single-face scorer for ``backend``. MediaPipe reuses each clip's mouth track."""
    if backend == "stable_syncnet":
        from mvdirector.qc.syncnet import StableSyncNetScorer

        net = StableSyncNetScorer(model_path)

        def syncnet(frames: list[np.ndarray], fps: float, mono: np.ndarray, sr: int) -> float:
            return net.score(frames, fps, mono, sr, max_lag_seconds).correlation

        return syncnet

    from mvdirector.qc.faces import MediaPipeMouthTracker

    tracker = MediaPipeMouthTracker()
    # One clip at a time. The cached frames list is held, not just its id(): once a list is
    # freed Python may hand its id to the next clip's frames, which would reuse a stale track.
    cached: list[tuple[list[np.ndarray], np.ndarray]] = []

    def mediapipe(frames: list[np.ndarray], fps: float, mono: np.ndarray, sr: int) -> float:
        if not cached or cached[0][0] is not frames:
            cached[:] = [(frames, tracker.track(frames))]
        envelope = lipsync.envelope_at_fps(mono, sr, fps, len(frames))
        lag = max(1, round(max_lag_seconds * fps))
        return lipsync.measure_sync(cached[0][1], envelope, lag).correlation

    return mediapipe


def _singing_shots(shots: list[Shot]) -> list[Shot]:
    return [s for s in shots if s.type is ShotType.LIPSYNC or s.fallback_from is ShotType.LIPSYNC]


def _decoy_best(
    scorer: SyncScorer,
    frames: list[np.ndarray],
    fps: float,
    mono: np.ndarray,
    sr: int,
    shifts: list[float],
    window: float,
) -> float | None:
    duration = len(mono) / sr
    scores = [
        scorer(frames, fps, np.roll(mono, int(round(shift * sr))), sr)
        for shift in shifts
        if min(shift, duration - shift) > window
    ]
    return max(scores) if scores else None


def _auc(own: np.ndarray, wrong: np.ndarray) -> float:
    if own.size == 0 or wrong.size == 0:
        return 0.5
    greater = np.mean(own[:, None] > wrong[None, :])
    ties = np.mean(own[:, None] == wrong[None, :])
    return float(greater + 0.5 * ties)


def _select_stratified_takes(
    eligible: list[tuple[Shot, int, Path]],
    sample_takes: int,
    rng: random.Random,
) -> list[tuple[Shot, int, Path]]:
    """Deterministically sample up to ``sample_takes`` takes across distinct shots first."""
    if len(eligible) <= sample_takes:
        return list(eligible)
    by_shot: dict[str, list[tuple[Shot, int, Path]]] = {}
    for item in eligible:
        by_shot.setdefault(item[0].id, []).append(item)
    shot_ids = list(by_shot.keys())
    rng.shuffle(shot_ids)
    for sid in shot_ids:
        rng.shuffle(by_shot[sid])
    chosen: list[tuple[Shot, int, Path]] = []
    while len(chosen) < sample_takes:
        progressed = False
        for sid in shot_ids:
            bucket = by_shot[sid]
            if bucket:
                chosen.append(bucket.pop(0))
                progressed = True
                if len(chosen) >= sample_takes:
                    break
        if not progressed:
            break
    return chosen


def run_lipsync_benchmark(
    project_root: Path,
    backend: LipsyncBackend,
    *,
    decoy_shifts: list[float] | None = None,
    scorer: SyncScorer | None = None,
    progress: Callable[[LipsyncTakeResult], None] | None = None,
    sample_takes: int | None = None,
    sample_others: int | None = None,
    seed: int = 0,
) -> LipsyncBenchReport:
    """Score singing takes against their own and other lip-sync shots' vocals.

    When ``sample_takes`` and/or ``sample_others`` are set, deterministically sub-samples
    takes (stratified across distinct shots) and/or wrong-vocal comparisons using ``seed``,
    reducing full ``O(takes * shots)`` runs to bounded cost for slow or external scorers.
    """
    if sample_takes is not None and (isinstance(sample_takes, bool) or sample_takes < 1):
        raise ConfigError(f"sample_takes must be a positive integer; got {sample_takes!r}")
    if sample_others is not None and (isinstance(sample_others, bool) or sample_others < 1):
        raise ConfigError(f"sample_others must be a positive integer; got {sample_others!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigError(f"seed must be an integer; got {seed!r}")

    project = Project.open(project_root)
    cfg = project.config.qc.video
    shifts = list(decoy_shifts or [])
    if any(not math.isfinite(s) or s <= cfg.lipsync_max_lag_seconds for s in shifts):
        raise ConfigError(
            f"decoy shifts must be finite and each exceed qc.video.lipsync_max_lag_seconds "
            f"({cfg.lipsync_max_lag_seconds}); got {shifts}"
        )
    manifest = project.load_manifest()
    shots = _singing_shots(manifest.shots)
    audio: dict[str, tuple[np.ndarray, int]] = {}
    for shot in shots:
        path = project.path(shot.audio_slice.path)
        if not path.is_file():
            continue
        samples, sr = sf.read(str(path), always_2d=True)
        mono = samples.mean(axis=1)
        # A silent slice (an instrumental gap) scores ~0 against every clip, so keeping it would
        # hand each take a free "win" and push a backend that ignores the audio above chance.
        # VideoQC skips these slices for the same reason.
        frames_at_25 = max(1, round(len(mono) / sr * 25.0)) if sr > 0 else 0
        if sr <= 0 or lipsync.is_silent(lipsync.envelope_at_fps(mono, sr, 25.0, frames_at_25)):
            continue
        audio[shot.id] = (mono, int(sr))
    if len(audio) < 2:
        raise ConfigError("need audio slices for at least two singing shots to compare vocals")
    score = scorer or build_scorer(backend, cfg.lipsync_max_lag_seconds)
    window = cfg.lipsync_max_lag_seconds
    ids = list(audio)
    rng = random.Random(seed)

    eligible: list[tuple[Shot, int, Path]] = []
    for shot in shots:
        if shot.id not in audio:
            continue
        for attempt in shot.asset(AssetKind.VIDEO).attempts:
            if attempt.path is None or attempt.qc is None:
                continue
            if not any(c.name == "lipsync" for c in attempt.qc.checks):
                continue  # rendered after the fallback, as a non-singing shot
            clip = project.path(attempt.path)
            if not clip.is_file():
                continue
            eligible.append((shot, attempt.number, clip))

    selected_takes = (
        _select_stratified_takes(eligible, sample_takes, rng)
        if sample_takes is not None
        else eligible
    )

    takes: list[LipsyncTakeResult] = []
    for shot, attempt_number, clip in selected_takes:
        frames = media.extract_frames(clip, cfg.analysis_width)
        fps = media.probe(clip).fps or float(project.config.video.fps)
        other_ids = [aid for aid in ids if aid != shot.id]
        if sample_others is not None and len(other_ids) > sample_others:
            chosen_others = rng.sample(other_ids, sample_others)
        else:
            chosen_others = other_ids
        eval_ids = [shot.id, *chosen_others]
        scores = {aid: score(frames, fps, *audio[aid]) for aid in eval_ids}
        own = scores[shot.id]
        others = [scores[aid] for aid in chosen_others]
        result = LipsyncTakeResult(
            shot=shot.id,
            attempt=attempt_number,
            own=own,
            others=others,
            rank_pct=float(np.mean([o < own for o in others])),
        )
        if shifts:
            # In unsampled mode use the next singing shot's vocal for repeatability;
            # in sampled mode reuse the first sampled wrong vocal so no extra full pass is needed.
            if sample_others is not None and chosen_others:
                wrong_id = chosen_others[0]
            else:
                wrong_id = ids[(ids.index(shot.id) + 1) % len(ids)]
            own_mono, own_sr = audio[shot.id]
            wrong_mono, wrong_sr = audio[wrong_id]
            result.own_decoy_best = _decoy_best(
                score, frames, fps, own_mono, own_sr, shifts, window
            )
            result.wrong = scores[wrong_id]
            result.wrong_decoy_best = _decoy_best(
                score, frames, fps, wrong_mono, wrong_sr, shifts, window
            )
        takes.append(result)
        if progress is not None:
            progress(result)

    summary = summarize(takes, backend, cfg.lipsync_min, cfg.lipsync_decoy_margin, shifts)
    if sample_takes is not None or sample_others is not None:
        summary.sampled_takes = sample_takes
        summary.sampled_others = sample_others
        summary.sample_seed = seed
    return LipsyncBenchReport(summary=summary, takes=takes)


def summarize(
    takes: list[LipsyncTakeResult],
    backend: str,
    lipsync_min: float,
    decoy_margin: float,
    shifts: list[float],
) -> LipsyncBenchSummary:
    own = np.array([t.own for t in takes])
    wrong = np.concatenate([np.array(t.others) for t in takes]) if takes else np.array([])
    ranks = np.array([t.rank_pct for t in takes])
    summary = LipsyncBenchSummary(
        backend=backend,
        takes=len(takes),
        mean_rank_pct=float(ranks.mean()) if takes else 0.0,
        top1_rate=float(np.mean(ranks == 1.0)) if takes else 0.0,
        auc=_auc(own, wrong),
        own_pass_rate=float(np.mean(own >= lipsync_min)) if takes else 0.0,
        wrong_pass_rate=float(np.mean(wrong >= lipsync_min)) if wrong.size else 0.0,
        decoy_shifts=shifts,
    )
    decoyed = [t for t in takes if t.own_decoy_best is not None and t.wrong_decoy_best is not None]
    if decoyed:

        def passes(value: float, best: float) -> bool:
            return value >= lipsync_min and value - best > decoy_margin

        summary.decoy_own_pass_rate = float(
            np.mean([passes(t.own, t.own_decoy_best) for t in decoyed])  # type: ignore[arg-type]
        )
        summary.decoy_wrong_pass_rate = float(
            np.mean([passes(t.wrong, t.wrong_decoy_best) for t in decoyed])  # type: ignore[arg-type]
        )
    return summary


def render_lipsync_markdown(report: LipsyncBenchReport) -> str:
    s = report.summary
    lines = [
        f"# Lip-sync discrimination: `{s.backend}`",
        "",
        f"{s.takes} singing takes, each scored against its own vocal and every other singing "
        "shot's vocal.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Mean rank percentile of the own vocal (0.5 = chance) | {s.mean_rank_pct:.2f} |",
        f"| Own vocal ranks first | {s.top1_rate:.0%} |",
        f"| AUC, own vs wrong vocals | {s.auc:.2f} |",
        f"| Own vocal passes `lipsync_min` | {s.own_pass_rate:.0%} |",
        f"| A wrong vocal passes `lipsync_min` | {s.wrong_pass_rate:.0%} |",
    ]
    if s.decoy_own_pass_rate is not None:
        lines += [
            f"| Decoy rule ({s.decoy_shifts}) passes the own vocal | {s.decoy_own_pass_rate:.0%} |",
            f"| Decoy rule passes a wrong vocal | {s.decoy_wrong_pass_rate:.0%} |",
        ]
    if s.sampled_takes is not None or s.sampled_others is not None:
        parts = []
        if s.sampled_takes is not None:
            parts.append(f"takes={s.sampled_takes}")
        if s.sampled_others is not None:
            parts.append(f"others={s.sampled_others}")
        if s.sample_seed is not None:
            parts.append(f"seed={s.sample_seed}")
        lines.append(f"| Sampled mode | {', '.join(parts)} |")
    return "\n".join(lines) + "\n"
