# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""vision_trademark: unrequested brand logos, network marks and generator watermarks."""

from __future__ import annotations

from typing import Any

import pytest

from mvdirector.models import (
    AssetKind,
    AudioSlice,
    Character,
    CheckStatus,
    Framing,
    Manifest,
    PropDesign,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.qc.common import requested_marks_text, trademark_check, vision_checks
from mvdirector.qc.scoring import aggregate
from mvdirector.qc.vision import _BLIND_AUDITOR_SYSTEM, _SYSTEM, VisionJudge, VisionVerdict
from mvdirector.retry import _REPAIRABLE_STILL_CHECKS


class FakeLLM:
    def __init__(self, verdict: VisionVerdict):
        self.verdict = verdict

    def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
        return self.verdict


def _shot(**overrides: Any) -> Shot:
    base: dict[str, Any] = {
        "id": "s001",
        "index": 0,
        "start": 0.0,
        "end": 4.0,
        "type": ShotType.BROLL,
        "framing": Framing.WIDE,
        "setting": "Diner",
        "still_prompt": "a quiet roadside diner at night",
        "audio_slice": AudioSlice(path="a.wav", start=0.0, end=4.0, head_handle=0.0),
        "num_frames": 97,
    }
    base.update(overrides)
    return Shot(**base)


@pytest.fixture
def manifest() -> Manifest:
    return Manifest(
        title="t",
        duration=4.0,
        fps=24,
        character=Character(appearance="a singer"),
        visual_bible=VisualBible(
            style="neon noir",
            settings=[SetDesign(name="Diner", description="a roadside diner")],
            props=[
                PropDesign(id="cup", name="Moonbrew cup", description="paper cup, Moonbrew logo")
            ],
        ),
    )


@pytest.fixture
def png(tmp_path: Any, sample_png: bytes) -> Any:
    path = tmp_path / "frame.png"
    path.write_bytes(sample_png)
    return path


def test_verdict_coerces_marks() -> None:
    verdict = VisionVerdict(
        spec_match=1,
        artifact_free=1,
        trademark_bleed=["  MTV\nlogo ", 3, "none", "x" * 200, "a", "b", "c", "d"],
    )
    assert verdict.trademark_bleed[0] == "MTV logo"
    assert len(verdict.trademark_bleed) == 5
    assert all(len(m) <= 60 for m in verdict.trademark_bleed)
    assert "none" not in verdict.trademark_bleed
    assert VisionVerdict(spec_match=1, artifact_free=1, trademark_bleed=None).trademark_bleed == []
    assert VisionVerdict(spec_match=1, artifact_free=1).trademark_bleed == []


def test_prompts_ask_for_trademark_bleed() -> None:
    assert "'trademark_bleed'" in _SYSTEM
    assert "'trademark_bleed'" in _BLIND_AUDITOR_SYSTEM


def test_unrequested_mark_fails_but_is_advisory_by_default(manifest: Manifest, png: Any) -> None:
    verdict = VisionVerdict(
        spec_match=0.9, artifact_free=0.9, character_match=None, trademark_bleed=["CNN corner bug"]
    )
    results = vision_checks(
        VisionJudge(FakeLLM(verdict)), [png], _shot(), manifest, AssetKind.STILL, 0.3, 0.4
    )
    mark = next(c for c in results if c.name == "vision_trademark")
    assert mark.status is CheckStatus.FAILED
    assert not mark.hard and mark.weight == 0.0
    assert "CNN corner bug" in mark.detail
    assert mark.fix_hint and " no " not in f" {mark.fix_hint.lower()} "
    report = aggregate(results, {}, 0.7)
    assert report.passed


def test_hard_mode_rejects(manifest: Manifest, png: Any) -> None:
    verdict = VisionVerdict(
        spec_match=0.9, artifact_free=0.9, character_match=None, trademark_bleed=["Nike swoosh"]
    )
    results = vision_checks(
        VisionJudge(FakeLLM(verdict)),
        [png],
        _shot(),
        manifest,
        AssetKind.VIDEO,
        0.3,
        0.4,
        trademark_hard=True,
    )
    assert not aggregate(results, {}, 0.7).passed


def test_requested_mark_from_prop_design_is_allowed(manifest: Manifest) -> None:
    shot = _shot(props=["cup"])
    text = requested_marks_text(shot, manifest)
    assert "moonbrew" in text
    check = trademark_check(["Moonbrew logo on the cup"], allowed_text=text)
    assert check.status is CheckStatus.PASSED
    assert check.metrics["trademark_allowed"] == 1.0


def test_requested_mark_from_prompt_is_allowed(manifest: Manifest) -> None:
    shot = _shot(still_prompt="a vintage Pepsi sign glows above the counter")
    check = trademark_check(["Pepsi logo"], allowed_text=requested_marks_text(shot, manifest))
    assert check.status is CheckStatus.PASSED


def test_generic_words_never_match_the_allow_list(manifest: Manifest) -> None:
    shot = _shot(still_prompt="a network of corner streets, a logo-free storefront")
    check = trademark_check(
        ["network logo in the corner"], allowed_text=requested_marks_text(shot, manifest)
    )
    assert check.status is CheckStatus.FAILED


def test_unrelated_prop_does_not_allow_its_brand(manifest: Manifest) -> None:
    check = trademark_check(["Moonbrew logo"], allowed_text=requested_marks_text(_shot(), manifest))
    assert check.status is CheckStatus.FAILED


def test_still_repair_accepts_trademark_failures() -> None:
    assert "vision_trademark" in _REPAIRABLE_STILL_CHECKS
