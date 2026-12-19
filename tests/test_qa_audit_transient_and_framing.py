# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for transient-error ReDoS, mixed error sequences, and hands-detail framing."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from mvdirector.comfy.workflow import OutputSpec
from mvdirector.errors import ComfyJobError, ComfyTimeoutError, MediaToolError
from mvdirector.generation.runner import (
    RunBudget,
    ShotRunner,
    _is_transient_error,
    load_templates,
)
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    ContinuityMode,
    Framing,
    Manifest,
    QCReport,
    ReferenceSet,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy


class _AlwaysPassGate:
    def evaluate(self, *args: Any, **kwargs: Any) -> QCReport:
        return QCReport(passed=True, score=0.95, checks=[])


def _make_manifest(shot_type: ShotType, framing: Framing, still_prompt: str) -> Manifest:
    return Manifest(
        title="Audit Song",
        duration=4.0,
        fps=24,
        character=Character(
            name="Performer",
            appearance="Dark jacket.",
            wardrobe=[WardrobeState(id="main", description="Dark jacket.")],
        ),
        visual_bible=VisualBible(
            style="cinematic live performance",
            settings=[SetDesign(name="Stage", description="Dim stage with practical lights.")],
        ),
        shots=[
            Shot(
                id="s001",
                index=0,
                start=0.0,
                end=3.0,
                num_frames=73,
                type=shot_type,
                framing=framing,
                audio_slice=AudioSlice(path="inputs/mix.wav", start=0.0, end=3.0, head_handle=0.0),
                wardrobe="main" if shot_type.shows_singer else None,
                setting="Stage",
                still_prompt=still_prompt,
            )
        ],
    )


@pytest.mark.parametrize(
    "payload",
    [
        "returned" + " " * 15_000 + "200",
        "HTTP/1.1 error" + " " * 15_000 + "200",
        "status code" + " " * 15_000 + "200",
        "503" + " " * 15_000 + "ok",
    ],
)
def test_is_transient_error_is_linear_time_on_whitespace_flood(payload: str) -> None:
    """Adversarial long whitespace after HTTP/status keywords must not trigger O(n^2) ReDoS."""
    t0 = time.process_time()
    assert not _is_transient_error(payload)
    elapsed = time.process_time() - t0
    assert elapsed < 0.5, f"ReDoS regression: took {elapsed:.3f}s on 15k whitespace payload"


def test_same_error_twice_resets_streak_across_transient_error() -> None:
    """A transient error between two identical deterministic errors is not 'twice in a row'."""
    det1 = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="p",
        error="ComfyUI job failed: RuntimeError: CUDA out of memory",
    )
    trans2 = Attempt(
        number=2,
        strategy=RetryStrategy.NEW_SEED,
        seed=2,
        prompt="p",
        error="ComfyUI job timed out after 1800s",
    )
    det3 = Attempt(
        number=3,
        strategy=RetryStrategy.NEW_SEED,
        seed=3,
        prompt="p",
        error="ComfyUI job failed: RuntimeError: CUDA out of memory",
    )
    det4 = Attempt(
        number=4,
        strategy=RetryStrategy.NEW_SEED,
        seed=4,
        prompt="p",
        error="ComfyUI job failed: RuntimeError: CUDA out of memory",
    )
    assert not ShotRunner._same_error_twice(AssetState(attempts=[det1, trans2, det3]), det3)
    assert ShotRunner._same_error_twice(AssetState(attempts=[det1, trans2, det3, det4]), det4)


def test_parallel_runner_high_concurrency_mixed_transient_and_deterministic_errors(
    project, sample_png
) -> None:
    """Stress-check concurrent ShotRunner with mixed transient timeouts and deterministic errors."""
    shots: list[Shot] = []
    for i in range(18):
        shot = Shot(
            id=f"s{i:03d}",
            index=i,
            start=float(i * 3),
            end=float((i + 1) * 3),
            num_frames=73,
            type=ShotType.PERFORMANCE,
            framing=Framing.CLOSE_UP,
            continuity=ContinuityMode.CUT,
            audio_slice=AudioSlice(
                path="inputs/mix.wav", start=float(i * 3), end=float((i + 1) * 3), head_handle=0.0
            ),
            wardrobe="main",
            setting="Stage",
            still_prompt="Close-up portrait on stage.",
        )
        shot.still.attempts_allowed = 4
        shots.append(shot)

    ref_dir = project.root / "references" / "main"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "front.png").write_bytes(sample_png)

    manifest = Manifest(
        title="Stress",
        duration=54.0,
        fps=24,
        character=Character(
            name="Performer",
            appearance="Dark jacket.",
            wardrobe=[WardrobeState(id="main", description="Dark jacket.")],
            references={"main": ReferenceSet(panels={"front": "references/main/front.png"})},
        ),
        visual_bible=VisualBible(
            style="cinematic",
            settings=[SetDesign(name="Stage", description="Dim stage.")],
        ),
        shots=shots,
    )
    project.save_manifest(manifest)

    calls: dict[str, int] = {}
    lock = threading.Lock()

    class _MixedStressComfy:
        def ping(self) -> dict[str, object]:
            return {"system": {}, "devices": []}

        def free_memory(self) -> None:
            return None

        def upload(self, path: Path) -> str:
            return f"uploaded_{path.name}"

        def run(self, graph: dict[str, Any], output: OutputSpec, destination: Path) -> Path:
            shot_id = destination.name.split("_")[0]
            idx = int(shot_id[1:])
            with lock:
                calls[shot_id] = calls.get(shot_id, 0) + 1
                n = calls[shot_id]
            time.sleep(0.005)
            mode = idx % 3
            if mode == 0 and n <= 3:
                raise ComfyTimeoutError(1800.0, f"t-{shot_id}-{n}")
            if mode == 1:
                errs: list[Exception] = [
                    ComfyTimeoutError(1800.0, f"t-{shot_id}-{n}"),
                    ComfyJobError("GET /view returned 503"),
                    ComfyJobError("POST /prompt returned 502: Bad Gateway"),
                    MediaToolError("ffmpeg timed out after 30s"),
                ]
                raise errs[(n - 1) % len(errs)]
            if mode == 2:
                if n in (1, 3, 4):
                    raise ComfyJobError("POST /prompt returned 500: Internal Server Error")
                raise ComfyTimeoutError(1800.0, f"t-{shot_id}-{n}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(sample_png)
            return destination

    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    gates = QualityGates(image=_AlwaysPassGate(), video=_AlwaysPassGate(), face_analyzer=None)  # type: ignore[arg-type]
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)
    runner = ShotRunner(
        project,
        manifest,
        _MixedStressComfy(),  # type: ignore[arg-type]
        gates,
        policy,
        templates,
        RunBudget(200),
        max_concurrency=6,
    )
    runner.run([AssetKind.STILL])

    for shot in manifest.shots:
        mode = int(shot.id[1:]) % 3
        if mode == 0:
            assert shot.still.status is AssetStatus.PASSED
            assert len(shot.still.attempts) == 4
        elif mode == 1:
            assert shot.still.status is AssetStatus.EXHAUSTED
            assert len(shot.still.attempts) == 4
        else:
            assert shot.still.status is AssetStatus.PENDING
            assert len(shot.still.attempts) == 4


@pytest.mark.parametrize(
    "raw_prompt",
    [
        "Close-up of fingers pressing piano keys, no face visible.",
        "Tight view of hands gripping a brass key, face out of frame.",
        "Close framing on trembling hands holding a letter, eyes unseen.",
    ],
)
def test_hands_detail_recognizes_negated_face_exclusions(raw_prompt: str) -> None:
    """Explicitly excluding the face ('no face visible', 'face out of frame') resolves hands-detail
    visibility rather than frontal face visibility."""
    assert prompts.is_hands_detail_prompt(raw_prompt)
    manifest = _make_manifest(ShotType.PERFORMANCE, Framing.CLOSE_UP, raw_prompt)
    composed = prompts.compose_still_prompt(manifest, manifest.shots[0])
    assert "focused on hands and detail" in composed
    assert "face clearly visible" not in composed


@pytest.mark.parametrize(
    "raw_prompt",
    [
        "Close-up of palm fronds swaying behind the singer in neon dusk.",
        "Tight view of palm trees and shadows across the stage floor.",
    ],
)
def test_hands_detail_ignores_botanical_palm(raw_prompt: str) -> None:
    """Botanical 'palm' (palm trees/fronds) must not be misclassified as a human hands insert."""
    assert not prompts.is_hands_detail_prompt(raw_prompt)


@pytest.mark.parametrize(
    "raw_prompt",
    [
        "Close-up of the singer's face with hands out of frame.",
        "Tight view of the singer's eyes and hands with the crowd out of view.",
        "Close view of the vocalist's face and fingers while the stage is not visible.",
    ],
)
def test_hands_detail_does_not_cancel_face_when_another_subject_is_out_of_frame(
    raw_prompt: str,
) -> None:
    """An 'out of frame' / 'not visible' clause for another subject must not cancel 'face'."""
    assert not prompts.is_hands_detail_prompt(raw_prompt)
    manifest = _make_manifest(ShotType.PERFORMANCE, Framing.CLOSE_UP, raw_prompt)
    composed = prompts.compose_still_prompt(manifest, manifest.shots[0])
    assert "face clearly visible" in composed
    assert "focused on hands and detail" not in composed
