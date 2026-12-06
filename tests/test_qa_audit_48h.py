# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regressions from the QA audit of PRs #90-#105 (rear-view/wide-framing regex false positives,
calibration bands above high cutoffs, wardrobe-state scoping, and `mvd profiles` escape safety).
"""

from __future__ import annotations

import json
import logging
from importlib import resources
from pathlib import Path

import pytest

from mvdirector.comfy.profiles import LicenseSpec
from mvdirector.comfy.router import list_bundled_profiles
from mvdirector.generation import reference
from mvdirector.models import Framing, ReferenceSet, ShotType, WardrobeState
from mvdirector.planning import prompts
from mvdirector.planning.planner import ShotCreative, _apply_creative
from mvdirector.qc.vision import format_scoring_calibration
from tests.test_qc_calibration import _make_manifest, _make_shot


@pytest.mark.parametrize(
    "text",
    [
        "Medium close-up of Mara singing, the city view behind her glowing.",
        "Close-up of Mara, a window frame behind her, warm key light on her face.",
        "Frontal portrait with the harbor view behind him at dusk.",
        "She faces the lens; an ornate picture frame behind her on the wall.",
        "Medium shot behind a rain-streaked window, Mara singing directly to camera.",
        "Close-up behind frosted glass, her eyes locked on the lens.",
        "Low angle behind the microphone stand, Mara facing the camera.",
        "Close-up of Mara, the corridor turns at a sharp angle behind her.",
        "Frontal portrait with a vintage film camera behind her on the shelf.",
    ],
)
def test_background_view_or_frame_behind_subject_is_not_rear_view(text: str) -> None:
    assert not prompts.is_rear_view_prompt(text)


@pytest.mark.parametrize(
    "text",
    [
        "View from behind as she walks toward the window.",
        "Frame from behind the drummer looking out at the crowd.",
        "Camera behind subject as they face the glowing doorway.",
        "Camera behind her by the window as she looks out at the street.",
        "Close-up behind her head as she looks at the skyline.",
    ],
)
def test_explicit_rear_camera_cues_still_match(text: str) -> None:
    assert prompts.is_rear_view_prompt(text)


@pytest.mark.parametrize(
    "text",
    [
        "Wide smile as Mara sings, close-up on her face.",
        "Wide, bright smile on Mara's face, close-up.",
        "Wide grin, tight portrait under neon.",
        "Wide eyes glistening, close-up portrait.",
        "Wide dark eyes staring straight into the lens.",
        "Wide, glistening eyes gazing into the lens.",
        "Wide open mouth singing in close-up.",
        "Wide pupils dilating as she stares at the lens.",
        "Wide-angle lens close-up of Mara's face.",
        "Wide-angle, close-up portrait of Mara's face.",
        "Wide-angle 24mm lens, tight portrait of Mara.",
        "Wide-angle head-and-shoulders shot of Mara singing.",
        "Wide-angle portrait of Mara singing directly to camera.",
        "Wide shoulders filling the frame in a tight portrait.",
    ],
)
def test_wide_facial_or_lens_descriptors_are_not_wide_framing(text: str) -> None:
    assert not prompts.is_explicit_wide_prompt(text)


@pytest.mark.parametrize(
    "text",
    [
        "Wide shot of the stage.",
        "Wide, empty street at dawn.",
        "Wide open desert highway stretching to the horizon.",
        "Wide eye-level architectural frame, character standing tiny on the rug.",
        "Wide eye level architectural frame, character standing tiny on the rug.",
        "Extreme wide of the desert highway.",
        "Wide-angle architectural frame.",
        "Establishing shot of the city.",
    ],
)
def test_genuine_wide_framing_cues_still_match(text: str) -> None:
    assert prompts.is_explicit_wide_prompt(text)


def test_wide_smile_close_up_keeps_close_up_framing() -> None:
    shot = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.CLOSE_UP)
    manifest = _make_manifest(shot)
    creative = ShotCreative(
        id=shot.id,
        type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        setting=shot.setting,
        still_prompt="Wide smile as the character sings, close-up on the felt face.",
        motion_prompt="Slow push in.",
    )
    _apply_creative(shot, creative, manifest.visual_bible, lipsync_widest=Framing.MEDIUM)
    assert shot.framing is Framing.CLOSE_UP


@pytest.mark.parametrize("cutoff", [0.70, 0.80, 0.85, 0.90, 0.95, 0.994, 1.0])
def test_calibration_passing_bands_never_fall_below_active_cutoff(cutoff: float) -> None:
    import re

    text = format_scoring_calibration({"spec_match": cutoff})
    clean = float(re.search(r"Score >= ([0-9.]+) on a dimension", text).group(1))  # type: ignore[union-attr]
    lo, hi = (
        float(v)
        for v in re.search(r"modest passing score \(([0-9.]+)-([0-9.]+)\)", text).groups()  # type: ignore[union-attr]
    )
    assert clean >= cutoff
    assert cutoff <= lo <= hi <= max(cutoff, clean)


def test_default_calibration_text_is_unchanged() -> None:
    text = format_scoring_calibration()
    assert "Score >= 0.85 on a dimension" in text
    assert "(0.72-0.82)" in text


def test_missing_used_wardrobe_states_empty_shot_ids_means_no_shots() -> None:
    s1 = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
    s1.wardrobe = "jacket_off"
    manifest = _make_manifest(s1)
    manifest.character.wardrobe = [
        WardrobeState(id="base", description="Black jacket"),
        WardrobeState(id="jacket_off", description="Sleeveless top"),
    ]
    manifest.character.references["base"] = ReferenceSet(
        sheet="assets/ref/base.png", panels={"front": "assets/ref/front.png"}
    )
    assert reference.missing_used_wardrobe_states(manifest) == [(None, "jacket_off")]
    assert reference.missing_used_wardrobe_states(manifest, shot_ids=[]) == []


def _starter_bindings() -> dict[str, object]:
    path = resources.files("mvdirector") / "templates" / "workflows" / "still.bindings.json"
    data: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    data.pop("profile", None)
    return data


def test_list_profiles_skips_filenames_that_are_not_safe_ids(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    data = _starter_bindings()
    (tmp_path / "good_one.bindings.json").write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "x\x1b]0;pwned\x07y.bindings.json").write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "has space.bindings.json").write_text(json.dumps(data), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="mvdirector.comfy.router"):
        entries = list_bundled_profiles(directory=tmp_path)
    assert [e.profile_id for e in entries] == ["good_one"]
    assert "\x1b" not in caplog.text


def test_license_name_rejects_control_characters(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    for bad in (
        "evil\x1b]0;pwned\x07",
        "evil\x9b31m",
        "evil\u2028spoof",
        "evil\u2029spoof",
        "evil\u202edewnp",
        "",
        "   ",
        "A" * 241,
    ):
        with pytest.raises(ValueError):
            LicenseSpec(name=bad)
    assert LicenseSpec(name="Apache-2.0 (Example Vendor) — OpenRAIL").name.startswith("Apache")

    data = _starter_bindings()
    data["profile"] = {"license": {"name": "x\x1b[2J", "blocked_by_default": True}}
    (tmp_path / "lic.bindings.json").write_text(json.dumps(data), encoding="utf-8")
    bidi = _starter_bindings()
    bidi["profile"] = {"license": {"name": "Safe\u202edewnp\u2028row", "blocked_by_default": True}}
    (tmp_path / "bidi.bindings.json").write_text(json.dumps(bidi), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="mvdirector.comfy.router"):
        assert list_bundled_profiles(directory=tmp_path) == []
    assert "\x1b" not in caplog.text
    assert "\u202e" not in caplog.text
    assert "\u2028" not in caplog.text


def test_bundled_profiles_all_still_load() -> None:
    entries = list_bundled_profiles()
    assert len(entries) >= 20
    for entry in entries:
        assert entry.profile_id.replace("_", "").replace("-", "").isalnum()
