# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""QA & regression tests for the 6 Cinema LUT presets and FFmpeg filter safety."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from mvdirector.assemble import color_grade_filter
from mvdirector.config import VideoConfig

CINEMA_LUTS = ("kodak_2383", "teal_amber", "neon_noir", "warm_35mm", "bleach_bypass")
LEGACY_GRADES = ("portra_dusk", "cinestill_night", "faded_pastel", "neutral_film")


def test_all_cinema_luts_produce_distinct_gbrp_filters() -> None:
    chains = [color_grade_filter(grade) for grade in CINEMA_LUTS]
    assert all(
        c is not None and "format=gbrp" in c and c.endswith("format=yuv420p") for c in chains
    )
    assert len(set(chains)) == len(CINEMA_LUTS)


def test_legacy_grades_remain_valid_and_none_returns_none() -> None:
    assert color_grade_filter("none") is None
    for grade in LEGACY_GRADES:
        vf = color_grade_filter(grade)
        assert vf is not None and "format=gbrp" in vf


@pytest.mark.parametrize(
    "hostile_grade",
    [
        "",
        "kodak_2383,drawtext=text=pwned",
        "portra_dusk;rm -rf /",
        "../etc/passwd",
        "none\nnoise=alls=99",
    ],
)
def test_hostile_color_grade_strings_rejected_by_filter_and_config(hostile_grade: str) -> None:
    assert color_grade_filter(hostile_grade) is None
    with pytest.raises(ValidationError):
        VideoConfig(color_grade=hostile_grade)  # type: ignore[arg-type]


def test_film_grain_bounds_and_non_finite_handling() -> None:
    assert color_grade_filter("none", film_grain=0.0) is None
    assert color_grade_filter("none", film_grain=-5.0) is None
    assert color_grade_filter("none", film_grain=math.nan) is None
    clamped = color_grade_filter("kodak_2383", film_grain=999.0)
    assert clamped is not None and clamped.endswith("noise=alls=25.00:allf=t+u")
    inf_clamped = color_grade_filter("kodak_2383", film_grain=math.inf)
    assert inf_clamped is not None and inf_clamped.endswith("noise=alls=25.00:allf=t+u")
