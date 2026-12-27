# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""vision_trademark: unrequested brand logos, network marks and generator watermarks."""

from __future__ import annotations

from typing import Any

import pytest

from mvdirector.models import (
    AssetKind,
    AssetState,
    AudioSlice,
    Character,
    CheckStatus,
    Framing,
    Manifest,
    PropDesign,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
)
from mvdirector.qc.common import requested_marks, trademark_check, vision_checks
from mvdirector.qc.scoring import aggregate
from mvdirector.qc.vision import (
    _BLIND_AUDITOR_SYSTEM,
    _SYSTEM,
    VisionJudge,
    VisionVerdict,
    _build_shot_dynamic_spec,
)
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


def test_requested_mark_from_prop_design_is_allowed_and_passed_to_judge(manifest: Manifest) -> None:
    shot = _shot(props=["cup"])
    marks = requested_marks(shot, manifest)
    assert marks == ["Moonbrew logo"]
    spec = _build_shot_dynamic_spec(shot, manifest, kind=AssetKind.STILL)
    assert "Requested brands/marks" in spec and "Moonbrew logo" in spec
    check = trademark_check(["moonbrew logo"], allowed_marks=marks)
    assert check.status is CheckStatus.PASSED
    assert check.metrics["trademark_allowed"] == 1.0


def test_requested_mark_from_user_override_bible_and_diegetic_text(manifest: Manifest) -> None:
    override_shot = _shot(
        still=AssetState(prompt_override="a vintage Pepsi logo glows above the counter")
    )
    marks = requested_marks(override_shot, manifest)
    assert marks == ["Pepsi logo"]
    assert trademark_check(["Pepsi logo"], allowed_marks=marks).status is CheckStatus.PASSED

    diegetic_shot = _shot(spec=ShotSpec(framing=Framing.WIDE, diegetic_text="Moonbrew"))
    d_marks = requested_marks(diegetic_shot, manifest)
    assert d_marks == ["Moonbrew"]
    assert trademark_check(["Moonbrew"], allowed_marks=d_marks).status is CheckStatus.PASSED

    styled = manifest.model_copy(deep=True)
    styled.visual_bible.style = "1990s MTV corner bug broadcast aesthetic"
    s_marks = requested_marks(_shot(), styled)
    assert s_marks == ["MTV corner bug"]
    assert trademark_check(["MTV corner bug"], allowed_marks=s_marks).status is CheckStatus.PASSED


def test_common_prose_words_never_wave_through_real_brand_marks(manifest: Manifest) -> None:
    orchard = _shot(still_prompt="walking through an apple orchard at golden hour")
    assert requested_marks(orchard, manifest) == []
    assert "Requested brands/marks" not in _build_shot_dynamic_spec(
        orchard, manifest, kind=AssetKind.STILL
    )
    assert (
        trademark_check(["Apple logo"], allowed_marks=requested_marks(orchard, manifest)).status
        is CheckStatus.FAILED
    )

    beach = _shot(
        still_prompt="seashells on sand beside a sea shell tidepool",
        still=AssetState(prompt_override="seashells on sand at dusk"),
    )
    assert (
        trademark_check(
            ["Shell logo", "Shell"], allowed_marks=requested_marks(beach, manifest)
        ).status
        is CheckStatus.FAILED
    )

    everyday = _shot(
        still_prompt="a white dove perched near a dartboard target and a gap in the wall"
    )
    for brand in ("Target logo", "Target", "Dove", "Gap"):
        assert (
            trademark_check([brand], allowed_marks=requested_marks(everyday, manifest)).status
            is CheckStatus.FAILED
        )


def test_whole_mark_matching_rejects_partial_or_negated_matches(manifest: Manifest) -> None:
    # A prop describing an actual apple or a diegetic sign saying "Apple Orchard" must not
    # wave through "Apple logo".
    apple_manifest = manifest.model_copy(deep=True)
    apple_manifest.visual_bible.props.append(
        PropDesign(id="apple", name="Red apple", description="a crisp red apple")
    )
    shot = _shot(
        props=["apple"],
        spec=ShotSpec(framing=Framing.WIDE, diegetic_text="Apple Orchard"),
    )
    marks = requested_marks(shot, apple_manifest)
    assert marks == ["Apple Orchard"]
    assert trademark_check(["Apple logo"], allowed_marks=marks).status is CheckStatus.FAILED

    negated = _shot(
        still=AssetState(
            prompt_override=(
                "Clean logo-free storefront. No Nike logo, without Pepsi logo, plain unbranded wall"
            )
        )
    )
    assert requested_marks(negated, manifest) == []
    assert (
        trademark_check(
            ["Nike logo", "Pepsi logo", "Clean logo"],
            allowed_marks=requested_marks(negated, manifest),
        ).status
        is CheckStatus.FAILED
    )


def test_unrelated_prop_does_not_allow_its_brand(manifest: Manifest) -> None:
    check = trademark_check(["Moonbrew logo"], allowed_marks=requested_marks(_shot(), manifest))
    assert check.status is CheckStatus.FAILED


def test_still_repair_accepts_trademark_failures() -> None:
    assert "vision_trademark" in _REPAIRABLE_STILL_CHECKS
