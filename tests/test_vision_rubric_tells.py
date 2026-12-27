# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Forensic rubric tells 11-14: unprompted beings, non-human invariants, micro-accents, seams."""

from __future__ import annotations

from mvdirector.models import Framing
from mvdirector.qc.vision import _FORENSIC_TELLS_RUBRIC, _SYSTEM, DETAIL_BY_FRAMING


def test_rubric_lists_new_tells() -> None:
    rubric = _FORENSIC_TELLS_RUBRIC
    assert "11. Unprompted living beings" in rubric
    assert "cloned" in rubric and "crowd poses" in rubric
    assert "12. Non-human body invariants" in rubric
    assert "bare human feet on metal legs" in rubric
    assert "13. Micro-accent drift" in rubric
    assert "14. Close-up face seams" in rubric


def test_tell_11_exempts_incidental_background_extras_and_scopes_severe_list() -> None:
    rubric = " ".join(_FORENSIC_TELLS_RUBRIC.split())
    assert "a prominent or foreground unprompted animal or extra person" in rubric
    assert ", an unprompted animal or extra person," not in rubric
    assert "incidental background extras consistent with a populated setting" in rubric.lower()
    assert "street, bar, crowd, stadium" in rubric
    assert "prominent/foreground unprompted figures or duplicate/cloned subjects" in rubric


def test_choreography_exemption_is_kept() -> None:
    assert "synchronized choreography" in _FORENSIC_TELLS_RUBRIC


def test_rubric_is_in_the_system_prompt() -> None:
    assert "14. Close-up face seams" in _SYSTEM


def test_close_framings_ask_for_face_seams_but_wide_does_not() -> None:
    assert "seam" in DETAIL_BY_FRAMING[Framing.CLOSE_UP]
    assert "seam" in DETAIL_BY_FRAMING[Framing.MEDIUM_CLOSE]
    assert "seam" not in DETAIL_BY_FRAMING[Framing.WIDE]
    assert "seam" not in DETAIL_BY_FRAMING[Framing.MEDIUM]
