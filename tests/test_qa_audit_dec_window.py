# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for the QA audit of the 2026-12-10..12 changes."""

from __future__ import annotations

import time

import pytest

from mvdirector.models import CheckResult, CheckStatus, DefectTag, QCReport
from mvdirector.planning.age import AgeBand, age_band_from_text
from mvdirector.retry import classify_video_lipsync_failure, is_background_drift_failure

# --- age bands: era decades are not ages ------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "shaggy 70s shag haircut, freckles",
        "80s-style permed hair",
        "big '80s hair, bright eyes",
        "60s beehive hairdo, winged liner",
        "forties pin-up curls",
    ],
)
def test_era_decade_styling_is_not_an_age_cue(text: str) -> None:
    assert age_band_from_text(text) is AgeBand.UNKNOWN


@pytest.mark.parametrize(
    ("text", "band"),
    [
        ("woman in her 40s", AgeBand.MATURE),
        ("in their forties", AgeBand.MATURE),
        ("mid-40s man", AgeBand.MATURE),
        ("40s woman", AgeBand.MATURE),
        ("late 30s", AgeBand.ADULT),
        ("early twenties", AgeBand.YOUTH),
        ("her mid-20s", AgeBand.YOUTH),
        # A bare decade in the explicit ``age`` field is still an age.
        ("40s", AgeBand.MATURE),
        (" sixties ", AgeBand.MATURE),
        (" 19 ", AgeBand.YOUTH),
        # A young cue that precedes the era styling still wins.
        ("19-year-old with a 70s shag haircut", AgeBand.YOUTH),
    ],
)
def test_real_decade_ages_still_classify(text: str, band: AgeBand) -> None:
    assert age_band_from_text(text) is band


def test_high_school_senior_is_youth_not_mature() -> None:
    assert age_band_from_text("a senior in high school") is AgeBand.YOUTH
    assert age_band_from_text("senior woman with silver hair") is AgeBand.MATURE


@pytest.mark.parametrize(
    "payload",
    [" " * 30000, "early " * 8000, "mid-" * 10000, "70s " * 8000, "her 70s " * 4000],
)
def test_age_band_is_linear_on_adversarial_text(payload: str) -> None:
    start = time.perf_counter()
    age_band_from_text(payload)
    assert time.perf_counter() - start < 0.5


# --- background drift: face/mouth wording is not drift -----------------------------------------


def _failed(
    detail: str,
    name: str = "vision_spec",
    *,
    defect_tags: list[DefectTag] | None = None,
) -> QCReport:
    return QCReport(
        passed=False,
        score=0.4,
        checks=[
            CheckResult(
                name=name,
                status=CheckStatus.FAILED,
                hard=True,
                score=0.4,
                detail=detail,
                defect_tags=defect_tags or [],
            )
        ],
    )


@pytest.mark.parametrize(
    "detail",
    [
        "Mouth appears closed while the person sings.",
        "Face appears distorted on the figure in frame 3.",
        "Unexpected mouth motion between phrases.",
        "Lips appear out of sync with the figure's vocal.",
        "Hands appear fused with the prop.",
        "Unexpected extra teeth visible in the open mouth.",
        "Unrequested extra fingers on the left hand.",
    ],
)
def test_face_and_mouth_failures_are_not_background_drift(detail: str) -> None:
    assert is_background_drift_failure(_failed(detail)) is False


def test_mouth_failure_with_person_wording_classifies_as_lipsync_tracking() -> None:
    qc = QCReport(
        passed=False,
        score=0.3,
        checks=[
            CheckResult(
                name="lipsync",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.2,
                detail="Low audio-mouth correlation.",
            ),
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.4,
                detail="Mouth appears closed while the person sings.",
            ),
        ],
    )
    assert classify_video_lipsync_failure(qc) == "lipsync_tracking"


@pytest.mark.parametrize(
    "detail",
    [
        "An unrequested car drove into the background behind the singer.",
        "Extraneous figure appeared in the background mid-clip.",
        "New pedestrian entered the background hallway not present in frame 1.",
        "A stranger walks past behind the singer.",
        "New person appears behind the singer.",
        "Background scenery shifted mid-shot.",
        "Stray passerby crosses the frame.",
        "Unrequested person walking in the background.",
    ],
)
def test_real_background_intrusions_still_detected(detail: str) -> None:
    assert (
        is_background_drift_failure(_failed(detail, defect_tags=[DefectTag.BACKGROUND_DRIFT]))
        is True
    )


# --- review: rejecting a still clears the automatic restart count ------------------------------


def test_reject_still_resets_still_restarts() -> None:
    from mvdirector.config import ProjectConfig
    from mvdirector.models import AssetKind, AudioSlice, Manifest, Shot, ShotType
    from mvdirector.review.policy import reject

    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        type=ShotType.PERFORMANCE,
        audio_slice=AudioSlice(path="audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=96,
        still_restarts=1,
    )
    manifest = Manifest(title="T", duration=60.0, fps=24, shots=[shot])
    reject(manifest, "s001", "new pose", AssetKind.STILL, ProjectConfig())
    assert manifest.shot("s001").still_restarts == 0
