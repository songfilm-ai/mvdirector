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


def run_lipsync_benchmark(
    project_root: Path,
    backend: LipsyncBackend,
    *,
    decoy_shifts: list[float] | None = None,
    scorer: SyncScorer | None = None,
    progress: Callable[[LipsyncTakeResult], None] | None = None,
) -> LipsyncBenchReport:
    """Score every singing take against its own and every other lip-sync shot's vocal."""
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

    takes: list[LipsyncTakeResult] = []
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
            frames = media.extract_frames(clip, cfg.analysis_width)
            fps = media.probe(clip).fps or float(project.config.video.fps)
            scores = {aid: score(frames, fps, mono, sr) for aid, (mono, sr) in audio.items()}
            own = scores[shot.id]
            others = [v for k, v in scores.items() if k != shot.id]
            result = LipsyncTakeResult(
                shot=shot.id,
                attempt=attempt.number,
                own=own,
                others=others,
                rank_pct=float(np.mean([o < own for o in others])),
            )
            if shifts:
                # The wrong vocal is the next singing shot's, so runs are repeatable.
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
    return LipsyncBenchReport(
        summary=summarize(takes, backend, cfg.lipsync_min, cfg.lipsync_decoy_margin, shifts),
        takes=takes,
    )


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
    return "\n".join(lines) + "\n"
