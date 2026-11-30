# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Section/singer tags the user wrote outweigh the ones `mvd prepare` derived."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mvdirector.audio import lyrics as lyrics_mod
from mvdirector.config import VideoConfig
from mvdirector.models import Analysis, CutFeatures, LyricLine
from mvdirector.planning import scored_cutter as sc
from mvdirector.planning import segmenter as sg

TEXT = "[Verse 1: Singer 1]\nfirst line\n\n[Chorus: Both]\nsecond line\n"


def _write(tmp_path: Path, text: str = TEXT) -> Path:
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text(text, encoding="utf-8")
    lyrics_mod.inferred_lyrics_marker(lyrics).write_text(
        lyrics_mod.inferred_lyrics_marker_text(text, source="llm"), encoding="utf-8"
    )
    return lyrics


def test_marker_matches_only_the_untouched_derived_file(tmp_path: Path) -> None:
    lyrics = _write(tmp_path)
    assert lyrics_mod.lyrics_tags_inferred(lyrics)
    # Line endings, a BOM and trailing whitespace are not edits.
    lyrics.write_bytes(b"\xef\xbb\xbf" + TEXT.replace("\n", "\r\n").encode() + b"\r\n\r\n")
    assert lyrics_mod.lyrics_tags_inferred(lyrics)
    # Any real edit hands the tags to the user.
    lyrics.write_text(TEXT.replace("Singer 1", "Elias"), encoding="utf-8")
    assert not lyrics_mod.lyrics_tags_inferred(lyrics)


def test_missing_or_corrupt_marker_means_user_tags(tmp_path: Path) -> None:
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text(TEXT, encoding="utf-8")
    assert not lyrics_mod.lyrics_tags_inferred(lyrics)
    assert not lyrics_mod.lyrics_tags_inferred(None)
    marker = lyrics_mod.inferred_lyrics_marker(lyrics)
    for junk in ("not json", "[]", '{"sha256": 5}', "{}"):
        marker.write_text(junk, encoding="utf-8")
        assert not lyrics_mod.lyrics_tags_inferred(lyrics)


def _duet_analysis(*, inferred: bool) -> Analysis:
    beats = [round(k * 0.5, 3) for k in range(192)]  # 120 BPM, 96 s
    bars = beats[::4]
    lines = [
        LyricLine(text="a", section="Verse 1: Singer 1", start=16.2, end=19.0),
        LyricLine(text="b", section="Verse 1: Singer 2", start=18.2, end=22.0),
        LyricLine(text="c", section="Chorus: Both", start=32.1, end=36.0),
    ]
    return Analysis(
        duration=96.0,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=[0.4] * len(bars),
        vocal_windows=[],
        lyric_lines=lines,
        lyric_tags_inferred=inferred,
        cut_features=CutFeatures(bar_energy=[0.4] * len(bars)),
    )


def test_derived_singer_tags_do_not_place_handoff_cuts() -> None:
    assert sg._singer_handoff_windows(_duet_analysis(inferred=False))
    assert sg._singer_handoff_windows(_duet_analysis(inferred=True)) == []


def test_derived_section_starts_are_soft_anchors_in_scored_mode() -> None:
    video = VideoConfig(cut_mode="scored", max_clip_seconds=8.0, cut_anticipation_frames=0)
    user = _duet_analysis(inferred=False)
    derived = _duet_analysis(inferred=True)
    user_anchors, _, _ = sc._hard_anchors(sc._context(user, video, "auto"), ())  # type: ignore[arg-type]
    derived_anchors, _, hints = sc._hard_anchors(sc._context(derived, video, "auto"), ())  # type: ignore[arg-type]
    # 18.2s sits within two bars of 16.2s: a user tag keeps both, a derived one yields.
    assert {16.0, 18.0} <= set(user_anchors)
    assert 18.0 not in derived_anchors and 18.0 in hints


def test_hostile_markers_are_ignored_not_fatal(tmp_path: Path) -> None:
    """A marker is only ever a hint: junk in it must never crash `mvd analyze`."""
    lyrics = _write(tmp_path)
    marker = lyrics_mod.inferred_lyrics_marker(lyrics)
    for payload in ("[" * 100_000 + "]" * 100_000, '{"a":' * 50_000 + "1" + "}" * 50_000):
        marker.write_text(payload, encoding="utf-8")
        assert not lyrics_mod.lyrics_tags_inferred(lyrics)
    # An oversized file is not something prepare wrote, even if it ends with a valid digest.
    real = lyrics_mod.inferred_lyrics_marker_text(TEXT, source="llm")
    marker.write_text(" " * 70_000 + real, encoding="utf-8")
    assert not lyrics_mod.lyrics_tags_inferred(lyrics)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs POSIX named pipes")
def test_a_fifo_marker_is_ignored_instead_of_blocking(tmp_path: Path) -> None:
    lyrics = _write(tmp_path)
    marker = lyrics_mod.inferred_lyrics_marker(lyrics)
    marker.unlink()
    os.mkfifo(marker)
    assert not lyrics_mod.lyrics_tags_inferred(lyrics)  # would block forever reading the pipe


def test_gapless_handoff_cuts_snap_to_the_nearest_beat() -> None:
    beats = [i * 0.6 for i in range(40)]
    bars = beats[::4]
    # Overlapping turns give a zero-width window at 7.95 s: the beat at 7.8 s is 0.15 s away.
    assert sg._pick_handoff_cut(7.95, 7.95, bars, beats) == pytest.approx(7.8)
    # A real gap with a beat inside keeps that beat; a bar inside the gap still wins.
    assert sg._pick_handoff_cut(8.3, 8.5, bars, beats) == pytest.approx(8.4)
    assert sg._pick_handoff_cut(9.5, 9.7, bars, beats) == pytest.approx(9.6)
    # A real silent gap with no beat inside keeps its midpoint: snapping out of it would bleed.
    assert sg._pick_handoff_cut(8.6, 8.8, bars, beats) == pytest.approx(8.7)
    # A slow grid whose nearest beat is too far away keeps the overlap (no long vocal bleed).
    slow = [i * 1.2 for i in range(20)]
    assert sg._pick_handoff_cut(6.6, 6.6, slow[::4], slow) == pytest.approx(6.6)
