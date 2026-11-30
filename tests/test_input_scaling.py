# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Hostile or oversized inputs stay fast and fail cleanly instead of stalling a run."""

from __future__ import annotations

import os
import random
import time

import pytest

from mvdirector.audio import lyrics
from mvdirector.errors import ConfigError
from mvdirector.models import Analysis, LyricLine
from mvdirector.planning import segmenter
from mvdirector.project import Project


@pytest.mark.parametrize(
    "label",
    [
        "Verse" + " " * 20_000 + "x",  # repeat marker with no count
        "Verse" + " " * 20_000 + "(a",  # unclosed bracketed cue
        "A" + " " * 20_000 + "&",  # trailing singer delimiter
        "Verse" + " -" * 10_000,  # endless dash separators
        "Chorus:" + " and " * 4_000 + "Bob",  # long cue full of empty singer slots
        "Verse" + "1" * 20_000 + "x",  # trailing-numeral strip once retried from every digit
        "Verse" + "一" * 20_000 + "x",
    ],
)
def test_section_labels_with_long_blank_runs_parse_in_linear_time(label: str) -> None:
    # Two adjacent optional whitespace runs once made this cubic: 1,600 spaces took ~11 s.
    started = time.perf_counter()
    lyrics.section_singers(label)
    lyrics.extract_section_tags(f"[{label}]\nla la")
    assert time.perf_counter() - started < 0.25


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Chorus (x2)", set()),
        ("Chorus: Alice & Bob (x2)", {"alice", "bob"}),
        ("Verse 1: Alice  &  & Bob", {"alice", "bob"}),
        ("Verse: Alice and Bob [x 3]", {"alice", "bob"}),
        ("Bridge - Alice / Bob", set()),  # names after a structural dash are not bare cues
        ("Bridge: Alice / Bob", {"alice", "bob"}),
        ("Verse (Alice)", {"alice"}),
        ("Verse   (Alice)  ×2", {"alice"}),
        ("Chorus: Male + Female", {"male", "female"}),
        ("Hook: Singer 1 、Singer 2", {"singer 1", "singer 2"}),
        # Ordinals around structural words are stripped, so only the designator remains.
        ("Verse: Verse2 Male", {"male"}),
        ("Chorus: 第1番 Female", {"female"}),
        ("Hook: Aメロ Male", {"male"}),
        ("Verse: 1Chorus Male", {"male"}),
        ("Verse: Chorus١ Male", {"chorus١ male"}),  # only ASCII/CJK numerals trail a section word
    ],
)
def test_section_label_parsing_is_unchanged(label: str, expected: set[str]) -> None:
    assert lyrics.section_singers(label) == expected


def _brute_force_section(
    analysis: Analysis, timeline: list[tuple[float, str]], start: float, end: float
) -> str | None:
    totals: dict[str, float] = {}
    for line in analysis.lyric_lines:
        if line.section and line.start is not None and line.end is not None:
            shared = max(0.0, min(line.end, end) - max(line.start, start))
            if shared > 0:
                totals[line.section] = totals.get(line.section, 0.0) + shared
    if totals:
        return max(totals.items(), key=lambda pair: pair[1])[0]
    return segmenter.section_at(timeline, (start + end) / 2)


def test_indexed_section_lookup_matches_a_full_scan() -> None:
    rnd = random.Random(11)
    for _ in range(40):
        lines = []
        for _ in range(rnd.randint(0, 60)):
            start = round(rnd.uniform(0, 100), 1)
            # Out-of-order, overlapping, long, zero-length and untimed lines, with repeated sections
            # so equal totals exercise the tie-break.
            length = rnd.choice([0.0, 1.0, 2.0, rnd.uniform(0, 40)])
            timed = rnd.random() > 0.1
            lines.append(
                LyricLine(
                    text="la",
                    section=rnd.choice(["Verse", "Chorus", "Bridge", None]),
                    start=start if timed else None,
                    end=start + length if timed else None,
                )
            )
        analysis = Analysis(
            duration=120.0,
            tempo_bpm=120.0,
            beats=[],
            bars=[],
            bar_intensity=[],
            vocal_windows=[],
            lyric_lines=lines,
        )
        timeline = segmenter.section_timeline(analysis)
        index = segmenter._SectionLines(analysis)
        for _ in range(60):
            a, b = sorted(round(rnd.uniform(-5, 125), 1) for _ in range(2))
            expected = _brute_force_section(analysis, timeline, a, b)
            assert index.between(timeline, a, b) == expected
            assert segmenter._section_between(analysis, timeline, a, b) == expected


def test_section_lookup_scales_with_dense_lyrics() -> None:
    lines = [
        LyricLine(text="la", section=f"Section {i}", start=i * 1.5, end=i * 1.5 + 1.2)
        for i in range(20_000)
    ]
    analysis = Analysis(
        duration=30_000.0,
        tempo_bpm=120.0,
        beats=[],
        bars=[],
        bar_intensity=[],
        vocal_windows=[],
        lyric_lines=lines,
    )
    index = segmenter._SectionLines(analysis)
    started = time.perf_counter()
    for k in range(10_000):
        index.between([], k * 3.0, k * 3.0 + 3.0)
    # A full scan is 200 million line visits here; the index visits about three per shot.
    assert time.perf_counter() - started < 1.0


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_an_input_that_is_a_named_pipe_is_refused_not_read(project: Project) -> None:
    lyrics_path = project.path(project.config.inputs.lyrics or "")
    lyrics_path.unlink()
    os.mkfifo(lyrics_path)
    with pytest.raises(ConfigError, match="not a regular file"):
        project.input_path(project.config.inputs.lyrics, "lyrics")


def test_an_input_that_is_a_directory_is_refused(project: Project) -> None:
    lyrics_path = project.path(project.config.inputs.lyrics or "")
    lyrics_path.unlink()
    lyrics_path.mkdir()
    with pytest.raises(ConfigError, match="not a regular file"):
        project.input_path(project.config.inputs.lyrics, "lyrics")


def test_a_missing_input_still_reports_not_found(project: Project) -> None:
    project.path(project.config.inputs.lyrics or "").unlink()
    with pytest.raises(ConfigError, match="not found"):
        project.input_path(project.config.inputs.lyrics, "lyrics")


def test_a_symlink_loop_input_is_a_config_error_not_a_crash(project: Project) -> None:
    loop = project.root / "inputs" / "loop.txt"
    loop.symlink_to(loop.name)
    with pytest.raises(ConfigError, match="cannot be used"):
        project.input_path("inputs/loop.txt", "lyrics")
    with pytest.raises(ConfigError, match="cannot be used"):
        project.rel(loop)


def test_a_nul_byte_in_an_input_path_is_a_config_error_not_a_crash(project: Project) -> None:
    # project.yaml can spell one as a quoted "\0".
    with pytest.raises(ConfigError, match="cannot be used"):
        project.input_path("inputs/a\x00b.txt", "lyrics")
