# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for deterministic .srt/.vtt lyric captions and single-song YouTube .chapters.txt."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mvdirector import api, cli
from mvdirector.captions import (
    CaptionCue,
    build_caption_cues,
    build_song_chapters,
    chapters_sidecar_path,
    format_song_youtube_chapters,
    format_srt,
    format_vtt,
    srt_sidecar_path,
    vtt_sidecar_path,
    write_caption_sidecars,
)
from mvdirector.config import VideoConfig
from mvdirector.errors import ConfigError, MVDError
from mvdirector.models import (
    Analysis,
    AudioCues,
    AudioSlice,
    Framing,
    LyricLine,
    Manifest,
    Shot,
    ShotType,
)

_SRT_TS_RE = re.compile(r"^(\d{2,}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2,}):(\d{2}):(\d{2}),(\d{3})$")
_VTT_TS_RE = re.compile(
    r"^(\d{2,}):(\d{2}):(\d{2})\.(\d{3}) --> (\d{2,}):(\d{2}):(\d{2})\.(\d{3})$"
)
_YT_LINE_RE = re.compile(r"^(?:(\d+):)?(\d{2}):(\d{2}) (.+)$")


def _ts_to_ms(h: str, m: str, s: str, ms: str) -> int:
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(ms)


def _yt_to_sec(line: str) -> tuple[int, str]:
    match = _YT_LINE_RE.match(line)
    assert match is not None, f"Invalid YouTube chapter line: {line!r}"
    h, m, s, title = match.groups()
    total = (int(h or 0) * 3600) + int(m) * 60 + int(s)
    return total, title


def _make_analysis(
    lyric_lines: list[LyricLine],
    *,
    duration: float = 180.0,
    cues: AudioCues | None = None,
) -> Analysis:
    return Analysis(
        duration=duration,
        tempo_bpm=120.0,
        beats=[float(i) * 0.5 for i in range(int(duration * 2))],
        bars=[float(i) * 2.0 for i in range(int(duration / 2))],
        bar_intensity=[0.5] * max(1, int(duration / 2)),
        vocal_windows=[],
        lyric_lines=lyric_lines,
        cues=cues,
    )


def _make_manifest(
    shots: list[Shot],
    *,
    title: str = "Test Track",
    duration: float = 180.0,
) -> Manifest:
    return Manifest(
        title=title,
        fps=24,
        duration=duration,
        shots=shots,
    )


def _shot(idx: int, start: float, end: float, section: str | None) -> Shot:
    return Shot(
        id=f"s{idx:03d}",
        index=idx,
        start=start,
        end=end,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        section=section,
        still_prompt="wide stage frame",
        motion_prompt="slow steady push",
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/s{idx:03d}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        num_frames=max(1, int(round((end - start) * 24))),
    )


# ------------------------------------------------------------------ caption formatting


def test_srt_and_vtt_preserve_exact_user_lyrics_over_asr_typos() -> None:
    analysis = _make_analysis(
        [
            LyricLine(
                text="Mispelled ASR lyrik line one",
                section="Verse 1",
                start=2.0,
                end=5.2,
                timing_source="aligned",
            ),
            LyricLine(
                text="Nuther ASR mis-hear in chorous",
                section="Chorus",
                start=5.5,
                end=9.0,
                timing_source="aligned",
            ),
        ],
        duration=30.0,
    )
    user_lyrics = (
        "[Verse 1]\n"
        "Exact user-supplied lyric line one,\n"
        "[Chorus]\n"
        "Rock & roll beneath the midnight sun!\n"
    )
    srt = format_srt(analysis, user_lyrics=user_lyrics)
    vtt = format_vtt(analysis, user_lyrics=user_lyrics)

    assert "Exact user-supplied lyric line one," in srt
    assert "Rock & roll beneath the midnight sun!" in srt
    assert "Mispelled" not in srt

    assert vtt.startswith("WEBVTT\n\n")
    assert "Exact user-supplied lyric line one," in vtt
    assert "Rock &amp; roll beneath the midnight sun!" in vtt
    assert "00:00:02,000 --> 00:00:05,200" in srt
    assert "00:00:02.000 --> 00:00:05.200" in vtt


def test_wrapping_enforces_max_two_lines_and_char_limit_without_losing_text() -> None:
    rapid_line = (
        "Running down the avenue through silver rain while every lantern flickers "
        "in the harbor fog and echoes carry far across the water tonight"
    )
    analysis = _make_analysis(
        [
            LyricLine(
                text=rapid_line,
                section="Verse 1",
                start=10.0,
                end=16.0,
                timing_source="aligned",
            )
        ],
        duration=40.0,
    )
    cues = build_caption_cues(analysis, max_chars_per_line=42, max_lines=2)
    assert len(cues) >= 2
    for cue in cues:
        assert 1 <= len(cue.lines) <= 2
        for line in cue.lines:
            assert 1 <= len(line) <= 42
    reconstructed = " ".join(line for cue in cues for line in cue.lines)
    assert reconstructed == rapid_line

    # Verify balanced 2-line split for medium-length lines (<= 84 chars).
    medium = "Walking across the quiet bridge before the morning train arrives"
    med_cues = build_caption_cues(
        [LyricLine(text=medium, start=1.0, end=4.0, timing_source="aligned")],
        max_chars_per_line=42,
        max_lines=2,
    )
    assert len(med_cues) == 1
    assert len(med_cues[0].lines) == 2
    assert abs(len(med_cues[0].lines[0]) - len(med_cues[0].lines[1])) <= 12


def test_cues_are_strictly_monotonic_and_non_overlapping_at_millisecond_precision() -> None:
    # Include overlapping spans, identical starts, zero-length spans, and out-of-order inputs.
    lines = [
        LyricLine(
            text="Second line starts during first", start=4.5, end=8.0, timing_source="aligned"
        ),
        LyricLine(text="First line overlaps second", start=1.0, end=6.0, timing_source="aligned"),
        LyricLine(text="Tie cue alpha", start=10.0, end=10.0, timing_source="aligned"),
        LyricLine(text="Tie cue beta", start=10.0, end=12.0, timing_source="aligned"),
        LyricLine(text="Tie cue gamma", start=10.0, end=10.0, timing_source="aligned"),
        LyricLine(text="Rounding edge A", start=14.0004, end=15.0006, timing_source="aligned"),
        LyricLine(text="Rounding edge B", start=15.0004, end=16.5, timing_source="aligned"),
    ]
    srt = format_srt(lines)
    vtt = format_vtt(lines)

    for payload, ts_re in ((srt, _SRT_TS_RE), (vtt, _VTT_TS_RE)):
        blocks = [b for b in payload.strip().split("\n\n") if b != "WEBVTT"]
        assert len(blocks) == len(lines)
        prev_end = -1
        for idx, block in enumerate(blocks, start=1):
            parts = block.splitlines()
            if ts_re is _SRT_TS_RE:
                assert parts[0] == str(idx)
                ts_line = parts[1]
                text_lines = parts[2:]
            else:
                ts_line = parts[0]
                text_lines = parts[1:]
            m = ts_re.match(ts_line)
            assert m is not None, f"Bad timestamp line: {ts_line!r}"
            s_ms = _ts_to_ms(*m.groups()[:4])
            e_ms = _ts_to_ms(*m.groups()[4:])
            assert 0 <= s_ms < e_ms
            assert s_ms >= prev_end
            assert 1 <= len(text_lines) <= 2
            prev_end = e_ms


def test_intro_slate_offset_shifts_captions_and_chapters_consistently() -> None:
    analysis = _make_analysis(
        [
            LyricLine(
                text="Opening verse line",
                section="Verse 1",
                start=1.5,
                end=14.0,
                timing_source="aligned",
            ),
            LyricLine(
                text="Chorus hook line",
                section="Chorus",
                start=15.0,
                end=30.0,
                timing_source="aligned",
            ),
            LyricLine(
                text="Bridge reflection",
                section="Bridge",
                start=31.0,
                end=45.0,
                timing_source="aligned",
            ),
        ],
        duration=48.0,
    )
    cues = build_caption_cues(analysis, intro_offset_seconds=3.5)
    assert cues[0].start == pytest.approx(5.0)
    assert cues[0].end == pytest.approx(17.5)
    assert cues[1].start == pytest.approx(18.5)

    # Short 3.5s slate cannot be its own >=10s YouTube chapter: first chapter starts at 00:00,
    # subsequent chapters shift forward by +3.5s (rounded to whole seconds).
    chapters_text, warnings = format_song_youtube_chapters(analysis, intro_offset_seconds=3.5)
    assert not warnings
    parsed = [_yt_to_sec(ln) for ln in chapters_text.strip().splitlines()]
    assert parsed[0] == (0, "Verse 1")
    assert parsed[1] == (18, "Chorus") or parsed[1] == (19, "Chorus")
    assert parsed[2] == (34, "Bridge") or parsed[2] == (35, "Bridge")

    # Long 12.0s intro slate gets its own 00:00 Intro chapter before shifted Verse 1.
    long_slate_text, long_warnings = format_song_youtube_chapters(
        analysis, intro_offset_seconds=12.0
    )
    assert not long_warnings
    parsed_long = [_yt_to_sec(ln) for ln in long_slate_text.strip().splitlines()]
    assert parsed_long[0] == (0, "Intro")
    assert parsed_long[1][0] >= 12
    assert parsed_long[1][1] == "Verse 1"


def test_instrumental_and_empty_lyrics_return_empty_captions_and_still_export_chapters() -> None:
    instrumental = _make_analysis(
        [],
        duration=120.0,
        cues=AudioCues(first_lift=18.0, main_peak=52.0, breakdown=84.0, second_peak=102.0),
    )
    assert build_caption_cues(instrumental) == []
    assert format_srt(instrumental) == ""
    assert format_vtt(instrumental) == ""

    chapters_text, warnings = format_song_youtube_chapters(instrumental)
    assert not warnings
    parsed = [_yt_to_sec(ln) for ln in chapters_text.strip().splitlines()]
    assert parsed[0] == (0, "Intro")
    assert len(parsed) >= 3
    for i in range(len(parsed) - 1):
        assert parsed[i + 1][0] - parsed[i][0] >= 10


def test_unicode_cjk_arabic_cyrillic_and_emoji_preserve_exact_text() -> None:
    lines = [
        LyricLine(
            text="夜の街を歩いて光る星を見上げる静かな季節にまた君の名前を呼ぶよ",
            start=1.0,
            end=5.0,
            timing_source="aligned",
        ),
        LyricLine(
            text="Привет мир 👩‍🎤 café naïve résumé",
            start=6.0,
            end=9.0,
            timing_source="aligned",
        ),
        LyricLine(
            text="في ليلة هادئة تحت النجوم المضيئة",
            start=10.0,
            end=13.0,
            timing_source="aligned",
        ),
    ]
    cues = build_caption_cues(lines, max_chars_per_line=20, max_lines=2)
    assert all(1 <= len(c.lines) <= 2 for c in cues)
    assert all(len(ln) <= 20 for c in cues for ln in c.lines)
    joined_vtt = format_vtt(cues)
    assert "👩‍🎤" in joined_vtt
    assert "café naïve résumé" in joined_vtt
    assert "夜の街を歩いて" in joined_vtt
    assert "النجوم" in joined_vtt


def test_adversarial_cue_and_chapter_injection_neutralized() -> None:
    hostile_lines = [
        LyricLine(
            text=(
                "Hello\n\n99\n00:00:01,000 --> 00:00:02,000\n"
                "<script>alert(1)</script> & <b>bold</b>"
            ),
            section="Intro\n00:15 FAKE CHAPTER",
            start=1.0,
            end=15.0,
            timing_source="aligned",
        ),
        LyricLine(
            text="NOTE fake comment\r\nwith\x00null\u202ebidi",
            section="Chorus: Lead Vocal",
            start=16.0,
            end=35.0,
            timing_source="aligned",
        ),
        LyricLine(
            text="Final line",
            section="Outro",
            start=36.0,
            end=55.0,
            timing_source="aligned",
        ),
    ]
    analysis = _make_analysis(hostile_lines, duration=55.0)
    srt = format_srt(analysis, max_chars_per_line=45)
    vtt = format_vtt(analysis, max_chars_per_line=45)

    # No injected timing lines or raw tags in cue payloads.
    for block in srt.strip().split("\n\n"):
        payload_lines = block.splitlines()[2:]
        for pl in payload_lines:
            assert "-->" not in pl
            assert "<script" not in pl.lower()
            assert "\x00" not in pl
            assert "\u202e" not in pl
    for block in vtt.strip().split("\n\n")[1:]:
        payload_lines = block.splitlines()[1:]
        for pl in payload_lines:
            assert "-->" not in pl
            assert "<script" not in pl.lower()
            assert "\x00" not in pl
            assert "\u202e" not in pl

    chapters_text, _ = format_song_youtube_chapters(analysis)
    chap_lines = chapters_text.strip().splitlines()
    assert len(chap_lines) == 3
    assert all("\n" not in ln and not ln.startswith("00:15 FAKE") for ln in chap_lines)
    # Singer qualifier stripped cleanly from section label.
    assert any(ln.endswith(" Chorus") for ln in chap_lines)


# ------------------------------------------------------------------ YouTube chapters >= 10s


def test_single_song_chapters_enforce_ten_second_minimum_and_merge_short_sections() -> None:
    manifest = _make_manifest(
        [
            _shot(1, 0.0, 5.5, "intro"),  # <10s leading -> merges into Verse 1
            _shot(2, 5.5, 32.0, "verse_1"),  # 26.5s -> 0..32
            _shot(3, 32.0, 38.0, "pre_chorus"),  # 6s middle -> merges into Verse 1 (0..38)
            _shot(4, 38.0, 68.0, "chorus: lead"),  # 30s -> 38..68
            _shot(
                5, 68.0, 74.0, "chorus: both"
            ),  # adjacent same base section -> coalesced (38..74)
            _shot(6, 74.0, 106.0, "verse_2"),  # 32s -> 74..106
            _shot(7, 106.0, 128.0, "bridge"),  # 22s -> 106..128
            _shot(8, 128.0, 162.0, "chorus"),  # 34s -> 128..162
            _shot(9, 162.0, 168.0, "outro"),  # 6s trailing -> merges backward into Chorus
        ],
        duration=168.0,
    )
    text, warnings = format_song_youtube_chapters(None, manifest=manifest)
    assert warnings == []
    parsed = [_yt_to_sec(ln) for ln in text.strip().splitlines()]
    assert parsed == [
        (0, "Verse 1"),
        (38, "Chorus"),
        (74, "Verse 2"),
        (106, "Bridge"),
        (128, "Chorus"),
    ]
    # Verify every emitted chapter satisfies >= 10s including the final chapter to duration.
    starts = [sec for sec, _ in parsed]
    assert starts[0] == 0
    for i in range(len(starts) - 1):
        assert starts[i + 1] - starts[i] >= 10
    assert 168 - starts[-1] >= 10


def test_short_song_emits_clean_chapters_with_youtube_minimum_warnings() -> None:
    manifest = _make_manifest(
        [
            _shot(1, 0.0, 8.0, "intro"),
            _shot(2, 8.0, 22.0, "chorus"),
        ],
        duration=22.0,
    )
    chapters = build_song_chapters(None, manifest=manifest)
    assert len(chapters) == 1
    assert chapters[0].start == 0.0
    assert chapters[0].end == 22.0
    assert chapters[0].title == "Chorus"

    text, warnings = format_song_youtube_chapters(None, manifest=manifest)
    assert text == "00:00 Chorus\n"
    assert any("at least 3 chapters" in w for w in warnings)

    tiny_text, tiny_warnings = format_song_youtube_chapters(
        None, duration=6.0, fallback_title="Snippet"
    )
    assert tiny_text == "00:00 Snippet\n"
    assert len(tiny_warnings) == 2


def test_over_one_hour_song_uses_hms_chapter_timestamps() -> None:
    manifest = _make_manifest(
        [
            _shot(1, 0.0, 1200.0, "movement_1"),
            _shot(2, 1200.0, 2500.0, "movement_2"),
            _shot(3, 2500.0, 3725.0, "movement_3"),
        ],
        duration=3725.0,
    )
    text, warnings = format_song_youtube_chapters(None, manifest=manifest)
    assert warnings == []
    lines = text.strip().splitlines()
    assert lines[0] == "0:00:00 Movement 1"
    assert lines[1] == "0:20:00 Movement 2"
    assert lines[2] == "0:41:40 Movement 3"


def test_validation_rejects_bad_numeric_parameters() -> None:
    with pytest.raises(ConfigError):
        build_caption_cues([], intro_offset_seconds=-1.0)
    with pytest.raises(ConfigError):
        build_caption_cues([], intro_offset_seconds=float("nan"))
    with pytest.raises(ConfigError):
        build_caption_cues([], intro_offset_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        build_caption_cues([], max_chars_per_line=5)
    with pytest.raises(ConfigError):
        build_caption_cues([], max_lines=0)
    with pytest.raises(ConfigError):
        build_song_chapters(None, min_chapter_seconds=0.5)


# ------------------------------------------------------------------ sidecars, security, API, CLI


def test_write_caption_sidecars_atomic_and_blocks_symlinks_and_escape(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    out_dir = proj / "output"
    out_dir.mkdir(parents=True)
    outside = tmp_path / "outside.srt"
    outside.write_text("SECRET", encoding="utf-8")

    analysis = _make_analysis(
        [
            LyricLine(
                text="Line one", section="Intro", start=0.0, end=12.0, timing_source="aligned"
            ),
            LyricLine(
                text="Line two", section="Verse 1", start=12.0, end=28.0, timing_source="aligned"
            ),
            LyricLine(
                text="Line three", section="Chorus", start=28.0, end=45.0, timing_source="aligned"
            ),
        ],
        duration=45.0,
    )
    video_out = out_dir / "track.mp4"
    res = write_caption_sidecars(video_out, analysis, project_root=proj)
    assert res.srt_path == srt_sidecar_path(video_out)
    assert res.vtt_path == vtt_sidecar_path(video_out)
    assert res.chapters_path == chapters_sidecar_path(video_out)
    assert res.srt_path is not None and res.srt_path.is_file()
    assert res.vtt_path is not None and res.vtt_path.is_file()
    assert res.chapters_path is not None and res.chapters_path.is_file()
    assert res.cue_count == 3
    assert res.chapter_count == 3

    # Symlink target must be rejected without clobbering outside file.
    symlink_video = out_dir / "evil.mp4"
    os.symlink(outside, out_dir / "evil.srt")
    with pytest.raises(ConfigError):
        write_caption_sidecars(
            symlink_video, analysis, project_root=proj, emit_vtt=False, emit_chapters=False
        )
    assert outside.read_text(encoding="utf-8") == "SECRET"

    # Path escape outside project_root must be rejected.
    with pytest.raises(ConfigError):
        write_caption_sidecars(tmp_path / "escape.mp4", analysis, project_root=proj)

    # Symlinked project_root ancestor (e.g. macOS /var -> /private/var) still writes cleanly
    # while symlinks inside project_root are rejected.
    root_alias = tmp_path / "proj_alias"
    os.symlink(proj, root_alias)
    aliased_res = write_caption_sidecars(
        root_alias / "output" / "via_alias.mp4",
        analysis,
        project_root=proj.resolve(),
        emit_vtt=False,
        emit_chapters=False,
    )
    assert aliased_res.srt_path is not None and aliased_res.srt_path.is_file()


def test_instrumental_sidecar_writer_omits_srt_and_vtt_gracefully(tmp_path: Path) -> None:
    proj = tmp_path / "inst_proj"
    out_dir = proj / "output"
    out_dir.mkdir(parents=True)
    analysis = _make_analysis(
        [],
        duration=60.0,
        cues=AudioCues(first_lift=15.0, main_peak=35.0),
    )
    video_out = out_dir / "instrumental.mp4"
    res = write_caption_sidecars(video_out, analysis, project_root=proj)
    assert res.srt_path is None
    assert res.vtt_path is None
    assert not srt_sidecar_path(video_out).exists()
    assert not vtt_sidecar_path(video_out).exists()
    assert res.chapters_path is not None and res.chapters_path.is_file()
    assert res.cue_count == 0
    assert res.chapter_count == 3


def test_video_config_defaults_keep_captions_and_chapters_opt_in() -> None:
    cfg = VideoConfig()
    assert cfg.emit_captions is False
    assert cfg.emit_chapters is False


def test_api_and_cli_export_captions_end_to_end(tmp_path: Path) -> None:
    proj_dir = tmp_path / "song_proj"
    proj_dir.mkdir()
    (proj_dir / "inputs").mkdir()
    (proj_dir / "inputs" / "lyrics.txt").write_text(
        "[Intro]\nSoft morning light\n"
        "[Verse 1]\nWalking down the quiet street\n"
        "[Chorus]\nSing it loud\n",
        encoding="utf-8",
    )
    (proj_dir / "project.yaml").write_text(
        'title: "Morning Light"\ninputs:\n  mix: inputs/mix.wav\n  lyrics: inputs/lyrics.txt\n',
        encoding="utf-8",
    )
    analysis = _make_analysis(
        [
            LyricLine(
                text="ASR typo line 1",
                section="Intro",
                start=0.5,
                end=12.0,
                timing_source="aligned",
            ),
            LyricLine(
                text="ASR typo line 2",
                section="Verse 1",
                start=13.0,
                end=27.0,
                timing_source="aligned",
            ),
            LyricLine(
                text="ASR typo line 3",
                section="Chorus",
                start=28.0,
                end=45.0,
                timing_source="aligned",
            ),
        ],
        duration=45.0,
    )
    (proj_dir / "analysis.json").write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

    # Service API export
    res = api.export_captions(proj_dir, intro_offset_seconds=2.0)
    assert res.srt_path is not None and res.srt_path.is_file()
    assert res.vtt_path is not None and res.vtt_path.is_file()
    assert res.chapters_path is not None and res.chapters_path.is_file()
    srt_content = res.srt_path.read_text(encoding="utf-8")
    assert "Soft morning light" in srt_content
    assert "ASR typo" not in srt_content
    assert "00:00:02,500 --> 00:00:14,000" in srt_content

    # CLI export
    runner = CliRunner()
    cli_res = runner.invoke(
        cli.app,
        [
            "captions",
            "--project",
            str(proj_dir),
            "--format",
            "vtt",
            "--format",
            "chapters",
            "--draft",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert (proj_dir / "output" / "Morning_Light_draft.vtt").is_file()
    assert (proj_dir / "output" / "Morning_Light_draft.chapters.txt").is_file()
    assert not (proj_dir / "output" / "Morning_Light_draft.srt").exists()

    # Invalid format fails cleanly
    with pytest.raises(ConfigError):
        api.export_captions(proj_dir, formats=["ass"])  # type: ignore[list-item]

    # Missing analysis & manifest raises MVDError
    empty_proj = tmp_path / "empty_proj"
    empty_proj.mkdir()
    (empty_proj / "project.yaml").write_text(
        'title: "Empty"\ninputs:\n  mix: inputs/mix.wav\n', encoding="utf-8"
    )
    with pytest.raises(MVDError):
        api.export_captions(empty_proj)


def test_caption_cue_direct_formatting_with_offset() -> None:
    cues = [
        CaptionCue(start=5.0, end=8.0, lines=("Later cue",)),
        CaptionCue(start=1.0, end=6.0, lines=("Earlier overlapping cue",)),
    ]
    srt = format_srt(cues, intro_offset_seconds=2.5)
    vtt = format_vtt(cues, intro_offset_seconds=2.5)
    assert "00:00:03,500 --> 00:00:07,500" in srt
    assert "00:00:07,500 --> 00:00:10,500" in srt
    assert "00:00:03.500 --> 00:00:07.500" in vtt
    assert "00:00:07.500 --> 00:00:10.500" in vtt


def test_oversized_single_token_with_trailing_word_never_inserts_interior_space() -> None:
    long_tok = "X" * 45
    cues = build_caption_cues(
        [LyricLine(text=f"{long_tok} hey", start=1.0, end=4.0, timing_source="aligned")],
        max_chars_per_line=42,
        max_lines=2,
    )
    assert len(cues) == 1
    assert cues[0].lines == ("X" * 42, "XXX hey")


def test_assemble_emits_sidecars_only_when_opted_in_and_never_burns_subtitles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mvdirector import assemble as assemble_mod
    from mvdirector import media
    from mvdirector.models import AssetState, AssetStatus, Attempt, RetryStrategy
    from mvdirector.project import Project

    proj_dir = tmp_path / "asm_proj"
    (proj_dir / "inputs").mkdir(parents=True)
    (proj_dir / "assets" / "videos").mkdir(parents=True)
    (proj_dir / "assets" / "audio_slices").mkdir(parents=True)
    (proj_dir / "inputs" / "mix.wav").write_bytes(b"RIFF" + b"\x00" * 128)
    (proj_dir / "inputs" / "lyrics.txt").write_text(
        "[Intro]\nFirst exact line\n[Verse 1]\nSecond exact line\n[Chorus]\nThird exact line\n",
        encoding="utf-8",
    )
    (proj_dir / "project.yaml").write_text(
        'title: "Assemble Sidecar Test"\n'
        "inputs:\n  mix: inputs/mix.wav\n  lyrics: inputs/lyrics.txt\n"
        "video:\n  duplicate_clip_guard: false\n  audio_true_peak_guard: false\n",
        encoding="utf-8",
    )
    analysis = _make_analysis(
        [
            LyricLine(
                text="ASR line 1", section="Intro", start=0.5, end=12.0, timing_source="aligned"
            ),
            LyricLine(
                text="ASR line 2", section="Verse 1", start=13.0, end=27.0, timing_source="aligned"
            ),
            LyricLine(
                text="ASR line 3", section="Chorus", start=28.0, end=42.0, timing_source="aligned"
            ),
        ],
        duration=42.0,
    )
    (proj_dir / "analysis.json").write_text(analysis.model_dump_json(), encoding="utf-8")

    clip_rel = "assets/videos/s001_a01.mp4"
    (proj_dir / clip_rel).write_bytes(b"mp4-stub")
    s1 = _shot(1, 0.0, 14.0, "intro").model_copy(
        update={
            "video": AssetState(
                status=AssetStatus.PASSED,
                attempts=[
                    Attempt(
                        number=1,
                        strategy=RetryStrategy.INITIAL,
                        seed=1,
                        prompt="p",
                        path=clip_rel,
                    )
                ],
                selected_attempt=1,
            )
        }
    )
    s2 = _shot(2, 14.0, 28.0, "verse_1").model_copy(update={"video": s1.video})
    s3 = _shot(3, 28.0, 42.0, "chorus").model_copy(update={"video": s1.video})
    manifest = _make_manifest([s1, s2, s3], title="Assemble Sidecar Test", duration=42.0)

    ffmpeg_calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: object) -> str:
        ffmpeg_calls.append(list(cmd))
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-mp4")
        return ""

    monkeypatch.setattr(media, "run", _fake_run)
    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: media.MediaInfo(duration=42.0, width=1280, height=720, fps=24.0, has_audio=True),
    )
    monkeypatch.setattr(media, "probe_color_space", lambda _p: None)
    monkeypatch.setattr(media, "resolve_video_encoder", lambda _e: "libx264")
    monkeypatch.setattr(
        assemble_mod.broadcast_qa_mod,
        "analyze_broadcast_audio",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("skip")),
    )

    # 1. Default config (emit_captions=False, emit_chapters=False): no sidecars written.
    proj_default = Project.open(proj_dir)
    out_default = proj_dir / "output" / "default_cut.mp4"
    assemble_mod.assemble(proj_default, manifest, out_default, force=True, draft=True)
    assert out_default.is_file()
    assert not srt_sidecar_path(out_default).exists()
    assert not vtt_sidecar_path(out_default).exists()
    assert not chapters_sidecar_path(out_default).exists()

    # 2. Opt-in config (emit_captions=True, emit_chapters=True): sidecars emitted, never burned.
    ffmpeg_calls.clear()
    proj_optin = Project.open(proj_dir)
    proj_optin.config.video.emit_captions = True
    proj_optin.config.video.emit_chapters = True
    out_optin = proj_dir / "output" / "optin_cut.mp4"
    assemble_mod.assemble(proj_optin, manifest, out_optin, force=True, draft=True)
    assert srt_sidecar_path(out_optin).is_file()
    assert vtt_sidecar_path(out_optin).is_file()
    assert chapters_sidecar_path(out_optin).is_file()
    assert "First exact line" in srt_sidecar_path(out_optin).read_text(encoding="utf-8")
    assert "ASR line" not in srt_sidecar_path(out_optin).read_text(encoding="utf-8")
    assert chapters_sidecar_path(out_optin).read_text(encoding="utf-8").startswith("00:00 Intro")
    for cmd in ffmpeg_calls:
        joined = " ".join(cmd)
        assert "subtitles=" not in joined and "ass=" not in joined

    # 3. Invalid UTF-8 bytes in inputs/lyrics.txt do not crash opt-in assemble().
    (proj_dir / "inputs" / "lyrics.txt").write_bytes(b"\xff\xfe\x00bad")
    out_bad = proj_dir / "output" / "bad_lyrics_cut.mp4"
    assemble_mod.assemble(proj_optin, manifest, out_bad, force=True, draft=True)
    assert srt_sidecar_path(out_bad).is_file()
    assert "ASR line 1" in srt_sidecar_path(out_bad).read_text(encoding="utf-8")


def test_stress_large_song_2000_lyric_lines_fast_and_monotonic() -> None:
    lines = [
        LyricLine(
            text=(
                f"Verse line number {i} with rhythm and melody carrying across "
                "the crowded hall tonight"
            ),
            section=f"Section {i // 40 + 1}",
            start=float(i) * 1.25,
            end=float(i) * 1.25 + 1.4,  # intentional overlap on every adjacent pair
            timing_source="aligned",
        )
        for i in range(2000)
    ]
    analysis = _make_analysis(lines, duration=2600.0)
    cues = build_caption_cues(analysis, max_chars_per_line=42, max_lines=2)
    assert len(cues) >= 2000
    for idx, cue in enumerate(cues):
        assert 1 <= len(cue.lines) <= 2
        assert all(len(ln) <= 42 for ln in cue.lines)
        assert cue.end > cue.start
        if idx > 0:
            assert cue.start >= cues[idx - 1].end

    chapters_text, warnings = format_song_youtube_chapters(analysis)
    assert not warnings
    parsed = [_yt_to_sec(ln) for ln in chapters_text.strip().splitlines()]
    assert parsed[0][0] == 0
    for i in range(len(parsed) - 1):
        assert parsed[i + 1][0] - parsed[i][0] >= 10


def test_in_project_symlink_api_confinement_and_directory_output_rejected(tmp_path: Path) -> None:
    proj = tmp_path / "sec_proj"
    (proj / "inputs").mkdir(parents=True)
    (proj / "output").mkdir(parents=True)
    (proj / "project.yaml").write_text(
        'title: "Sec"\ninputs:\n  mix: inputs/mix.wav\n', encoding="utf-8"
    )
    analysis = _make_analysis(
        [LyricLine(text="Line one", section="Intro", start=0.0, end=12.0, timing_source="aligned")],
        duration=12.0,
    )
    (proj / "analysis.json").write_text(analysis.model_dump_json(), encoding="utf-8")

    # 1. In-project symlink pointing back to project_root must be rejected.
    os.symlink(proj, proj / "output" / "back_to_root")
    with pytest.raises(ConfigError):
        write_caption_sidecars(
            proj / "output" / "back_to_root" / "output" / "x.mp4",
            analysis,
            project_root=proj,
        )

    # 2. api.export_captions enforces project_root confinement even with explicit output.
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    os.symlink(outside_dir, proj / "evil_link")
    with pytest.raises(ConfigError):
        api.export_captions(proj, output=proj / "evil_link" / "out.mp4")

    # 3. Existing directory passed as output fails cleanly with ConfigError.
    with pytest.raises(ConfigError):
        write_caption_sidecars(proj / "output", analysis, project_root=proj)


def test_final_chapter_floor_budget_merges_trailing_sub_10s_and_warns_on_short_single() -> None:
    manifest_30_6 = _make_manifest(
        [
            _shot(1, 0.0, 10.5, "intro"),
            _shot(2, 10.5, 21.0, "verse_1"),
            _shot(3, 21.0, 30.6, "outro"),  # 9.6s trailing -> must merge into Verse 1
        ],
        duration=30.6,
    )
    chaps = build_song_chapters(None, manifest=manifest_30_6)
    assert [(int(c.start), c.title) for c in chaps] == [(0, "Intro"), (10, "Verse 1")]
    assert chaps[-1].end == pytest.approx(30.6)

    # 9.6s single-chapter track preserves exact end and emits < 10s duration warning.
    short_manifest = _make_manifest([_shot(1, 0.0, 9.6, "intro")], duration=9.6)
    short_text, short_warnings = format_song_youtube_chapters(None, manifest=short_manifest)
    assert short_text == "00:00 Intro\n"
    assert any("shorter than YouTube's 10s" in w for w in short_warnings)


def test_non_utf8_and_starter_template_lyrics_never_crash_or_overlay(tmp_path: Path) -> None:
    from mvdirector.tuning import _starter_template_text

    proj = tmp_path / "lyrics_edge_proj"
    (proj / "inputs").mkdir(parents=True)
    (proj / "project.yaml").write_text(
        'title: "Edge"\ninputs:\n  mix: inputs/mix.wav\n  lyrics: inputs/lyrics.txt\n',
        encoding="utf-8",
    )
    analysis = _make_analysis(
        [
            LyricLine(
                text="Aligned vocal line",
                section="Verse 1",
                start=1.0,
                end=5.0,
                timing_source="aligned",
            )
        ],
        duration=15.0,
    )
    (proj / "analysis.json").write_text(analysis.model_dump_json(), encoding="utf-8")

    # 1. Invalid UTF-8 bytes in inputs/lyrics.txt do not crash export_captions.
    (proj / "inputs" / "lyrics.txt").write_bytes(b"\xff\xfe\x00bad")
    res_bad = api.export_captions(proj, formats=("srt",))
    assert res_bad.srt_path is not None
    assert "Aligned vocal line" in res_bad.srt_path.read_text(encoding="utf-8")

    # 2. Unmodified starter template lyrics are never overlaid onto aligned lyrics.
    starter = _starter_template_text("lyrics.txt")
    assert starter is not None
    (proj / "inputs" / "lyrics.txt").write_text(starter, encoding="utf-8")
    res_starter = api.export_captions(proj, formats=("srt",))
    assert res_starter.srt_path is not None
    srt_txt = res_starter.srt_path.read_text(encoding="utf-8")
    assert "Aligned vocal line" in srt_txt


def test_grapheme_cluster_boundaries_keep_zwj_emoji_and_nfd_marks_intact() -> None:
    # Unspaced CJK with ZWJ emoji placed directly at midpoint.
    cjk_zwj = "夜の街を歩いて光" + "👩‍🎤" + "星を見上げる静か"
    cues_zwj = build_caption_cues(
        [LyricLine(text=cjk_zwj, start=1.0, end=4.0, timing_source="aligned")],
        max_chars_per_line=12,
        max_lines=2,
    )
    joined_lines = [ln for c in cues_zwj for ln in c.lines]
    assert any("👩‍🎤" in ln for ln in joined_lines)
    assert "".join(joined_lines) == cjk_zwj

    # NFD combining mark e + U+0301 straddling max_chars boundary stays attached.
    nfd_tok = ("a" * 11) + "e\u0301" + "zzz"
    cues_nfd = build_caption_cues(
        [LyricLine(text=nfd_tok, start=1.0, end=4.0, timing_source="aligned")],
        max_chars_per_line=12,
        max_lines=2,
    )
    nfd_lines = [ln for c in cues_nfd for ln in c.lines]
    assert all(not ln.startswith("\u0301") for ln in nfd_lines)
    assert any("e\u0301" in ln for ln in nfd_lines)
    assert "".join(nfd_lines) == nfd_tok


def test_direct_caption_cues_drop_blank_and_bool_cues_with_contiguous_srt_indices() -> None:
    cues = [
        CaptionCue(start=1.0, end=4.0, lines=("First valid",)),
        CaptionCue(start=2.0, end=5.0, lines=("   ", "\u200d")),
        CaptionCue(start=True, end=2.0, lines=("Bool start rejected",)),  # type: ignore[arg-type]
        CaptionCue(start=5.0, end=8.0, lines=("Second valid",)),
    ]
    srt = format_srt(cues)
    blocks = srt.strip().split("\n\n")
    assert len(blocks) == 2
    assert blocks[0].splitlines()[0] == "1"
    assert blocks[0].splitlines()[1] == "00:00:01,000 --> 00:00:04,000"
    assert blocks[1].splitlines()[0] == "2"
    assert blocks[1].splitlines()[1] == "00:00:05,000 --> 00:00:08,000"
    assert "Bool start rejected" not in srt
