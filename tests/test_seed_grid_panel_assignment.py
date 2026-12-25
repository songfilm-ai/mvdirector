# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Grid turnaround panels are rebound by content, not by quadrant position."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from mvdirector.errors import ConfigError
from mvdirector.generation.reference import SEED_GRID_PANEL_NAMES, assign_grid_panels_by_content
from mvdirector.models import PANEL_NAMES
from mvdirector.qc.faces import Face

# Each quadrant is a solid colour; the fake analyzer returns the faces registered for it.
_COLORS = [(200, 0, 0), (0, 200, 0), (0, 0, 200), (200, 200, 0)]


def _face(hf: float, size: int = 100) -> Face:
    h = int(hf * size)
    return Face(height_fraction=hf, bbox=(40, 10, 40 + h, 10 + h), confidence=0.9)


class _FakeAnalyzer:
    def __init__(self, by_color: dict[tuple[int, int, int], list[Face]]) -> None:
        self.by_color = by_color

    def faces(self, image: np.ndarray) -> list[Face]:
        rgb = tuple(int(v) for v in image[0, 0])
        return sorted(self.by_color.get(rgb, []), key=lambda f: f.height_fraction, reverse=True)


def _panels(names: tuple[str, ...]) -> dict[str, Image.Image]:
    return {n: Image.new("RGB", (100, 100), _COLORS[i]) for i, n in enumerate(names)}


def _color(img: Image.Image) -> tuple[int, int, int]:
    return img.getpixel((0, 0))  # type: ignore[return-value]


def test_correct_sheet_is_left_alone() -> None:
    panels = _panels(SEED_GRID_PANEL_NAMES)  # front, profile, back, face
    analyzer = _FakeAnalyzer(
        {_COLORS[0]: [_face(0.10)], _COLORS[1]: [], _COLORS[2]: [], _COLORS[3]: [_face(0.55)]}
    )
    out, warnings = assign_grid_panels_by_content(panels, analyzer=analyzer)
    assert {n: _color(i) for n, i in out.items()} == {
        n: _COLORS[i] for i, n in enumerate(SEED_GRID_PANEL_NAMES)
    }
    assert warnings == []


def test_back_figure_in_face_quadrant_is_rebound() -> None:
    # The model put the back view bottom-right and the close-up where the back should be.
    panels = _panels(SEED_GRID_PANEL_NAMES)
    analyzer = _FakeAnalyzer(
        {_COLORS[0]: [_face(0.10)], _COLORS[1]: [], _COLORS[2]: [_face(0.6)], _COLORS[3]: []}
    )
    out, warnings = assign_grid_panels_by_content(panels, analyzer=analyzer)
    assert _color(out["face"]) == _COLORS[2]
    assert _color(out["back"]) in (_COLORS[1], _COLORS[3])
    assert _color(out["front"]) == _COLORS[0]
    assert _color(out["face"]) != _COLORS[3]  # never the back-of-head crop
    assert any("'face' rebound" in w for w in warnings)


def test_no_close_up_recrops_face_from_front_figure() -> None:
    panels = _panels(SEED_GRID_PANEL_NAMES)
    analyzer = _FakeAnalyzer({_COLORS[0]: [_face(0.12)], _COLORS[3]: []})
    out, warnings = assign_grid_panels_by_content(panels, analyzer=analyzer)
    assert _color(out["face"]) == _COLORS[0]
    assert out["face"].size != (100, 100)  # a head crop, not the whole full-body cell
    assert any("re-cropped" in w for w in warnings)


def test_multi_figure_quadrant_never_binds_to_face() -> None:
    panels = _panels(SEED_GRID_PANEL_NAMES)
    analyzer = _FakeAnalyzer(
        {
            _COLORS[0]: [_face(0.10)],
            _COLORS[1]: [],
            _COLORS[2]: [],
            _COLORS[3]: [_face(0.5), _face(0.4)],  # profile + face crammed into one cell
        }
    )
    out, warnings = assign_grid_panels_by_content(panels, analyzer=analyzer)
    assert _color(out.get("face", Image.new("RGB", (1, 1)))) != _COLORS[3]
    assert any("2 figures" in w for w in warnings)


def test_multi_figure_front_rejects_sheet() -> None:
    panels = _panels(SEED_GRID_PANEL_NAMES)
    analyzer = _FakeAnalyzer({_COLORS[0]: [_face(0.1), _face(0.1)], _COLORS[3]: [_face(0.5)]})
    with pytest.raises(ConfigError, match="more than one figure"):
        assign_grid_panels_by_content(panels, analyzer=analyzer)


def test_undetectable_style_is_left_unchanged() -> None:
    panels = _panels(SEED_GRID_PANEL_NAMES)
    out, warnings = assign_grid_panels_by_content(panels, analyzer=_FakeAnalyzer({}))
    assert {n: _color(i) for n, i in out.items()} == {n: _color(i) for n, i in panels.items()}
    assert warnings and "no face detected" in warnings[0]


def test_default_grid_without_back_fixes_face_slot() -> None:
    panels = _panels(PANEL_NAMES)  # front, profile, three_quarter, face
    analyzer = _FakeAnalyzer(
        {_COLORS[0]: [_face(0.1)], _COLORS[1]: [_face(0.5)], _COLORS[2]: [_face(0.1)]}
    )
    out, _ = assign_grid_panels_by_content(panels, analyzer=analyzer)
    assert _color(out["face"]) == _COLORS[1]
    assert set(out) == set(PANEL_NAMES)
