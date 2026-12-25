# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Intro/outro sequences keep their planned order at assembly (no beat-intercut shuffling)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mvdirector.assemble import ClipPlan, _is_sequential_section, intercut_plans
from mvdirector.models import (
    Analysis,
    AudioSlice,
    Framing,
    GenreInference,
    Manifest,
    Shot,
    ShotType,
)


def _shot(sid: str, idx: int, start: float, end: float, kind: ShotType, section: str) -> Shot:
    return Shot(
        id=sid,
        index=idx,
        start=start,
        end=end,
        audio_slice=AudioSlice(
            path=f"assets/audio/{sid}.wav", start=start, end=end, head_handle=0.0
        ),
        num_frames=round((end - start) * 24),
        type=kind,
        framing=Framing.MEDIUM,
        intensity=0.85,
        section=section,
        setting="rooftop",
    )


def _run(tmp_path: Path, section: str, *, coverage_group: str = "") -> tuple[list, list]:
    # Three sequential performance beats (strike, lay sticks down, stand beside the drum) followed
    # by a lip-sync tag so the run is not the song's final shot.
    shots = [
        _shot("s062", 0, 0.0, 3.0, ShotType.PERFORMANCE, section),
        _shot("s063", 1, 3.0, 6.0, ShotType.PERFORMANCE, section),
        _shot("s064", 2, 6.0, 9.0, ShotType.PERFORMANCE, section),
        _shot("s065", 3, 9.0, 12.0, ShotType.LIPSYNC, section),
    ]
    if coverage_group:
        for s in shots[:3]:
            s.coverage_group = coverage_group
    clips = []
    for s in shots:
        p = tmp_path / f"{s.id}.mp4"
        p.write_bytes(b"v")
        clips.append(p)
    plans = [ClipPlan(s.id, 72, clips[i], True, 0.25) for i, s in enumerate(shots)]
    beats = [round(i * 0.5, 3) for i in range(25)]
    analysis = Analysis(
        duration=12.0,
        tempo_bpm=120.0,
        beats=beats,
        bars=beats[::4],
        bar_intensity=[0.85] * 7,
        vocal_windows=[],
        genre=GenreInference(genre="pop", source="config", confidence=1.0),
    )
    manifest = Manifest(title="Drum", duration=12.0, fps=24, shots=shots)
    return plans, intercut_plans(plans, manifest, analysis, min_intensity=0.70)


@pytest.mark.parametrize("section", ["outro", "Outro 2", "outro_1", "Intro", "coda", "ending"])
def test_resolution_sections_keep_planned_order(tmp_path: Path, section: str) -> None:
    plans, out = _run(tmp_path, section)
    assert out == plans
    assert [p.shot_id for p in out] == ["s062", "s063", "s064", "s065"]


def test_high_energy_chorus_still_intercuts(tmp_path: Path) -> None:
    plans, out = _run(tmp_path, "chorus")
    assert len(out) > len(plans)


def test_explicit_coverage_group_in_outro_still_intercuts(tmp_path: Path) -> None:
    plans, out = _run(tmp_path, "outro", coverage_group="cov_001")
    assert len(out) > len(plans)


def test_sequential_section_matching() -> None:
    assert _is_sequential_section("Outro")
    assert _is_sequential_section("final-outro")
    assert not _is_sequential_section("Final Chorus")
    assert not _is_sequential_section("introspection")
    assert not _is_sequential_section(None)
