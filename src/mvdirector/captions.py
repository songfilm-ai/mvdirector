# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Deterministic lyric caption (.srt/.vtt) and single-song YouTube chapter (.chapters.txt) export.

Captions use exact user-supplied lyrics aligned to ``analysis.json`` timestamps (never burned into
video by default), wrapped to <= 2 lines and <= 42 chars/line with monotonic non-overlapping
millisecond timecodes.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mvdirector.audio import lyrics as lyrics_mod
from mvdirector.errors import ConfigError, MVDError
from mvdirector.models import Analysis, LyricLine, Manifest
from mvdirector.store import atomic_write

if TYPE_CHECKING:
    from mvdirector.project import Project

DEFAULT_MAX_CHARS_PER_LINE = 42
DEFAULT_MAX_LINES = 2
DEFAULT_MIN_CUE_SECONDS = 0.35
DEFAULT_MIN_CHAPTER_SECONDS = 10.0

CaptionFormat = Literal["srt", "vtt", "chapters"]
VALID_CAPTION_FORMATS: frozenset[str] = frozenset({"srt", "vtt", "chapters"})

_STRIP_CATS = frozenset({"Cc", "Cf", "Cs"})
_SPACE_CATS = frozenset({"Zl", "Zp"})
_COMB_CATS = frozenset({"Mn", "Mc", "Me"})
_VARIATION_SELECTORS = frozenset({"\ufe0e", "\ufe0f"})
_PUNCT_BREAKS = frozenset(",;:.!?—–，。")
_ASCII_SNAKE_RE = re.compile(r"^[a-z0-9][a-z0-9_\- ]*$")
_SPECIAL_SECTIONS = {
    **dict.fromkeys(("pre chorus", "pre-chorus", "prechorus"), "Pre-Chorus"),
    **dict.fromkeys(("post chorus", "post-chorus", "postchorus"), "Post-Chorus"),
    **dict.fromkeys(("anti drop", "anti-drop"), "Anti-Drop"),
}
_GENERIC_SECTIONS = frozenset({"", "scene", "section", "shot", "part", "segment"})


@dataclass
class _Span:
    start: int
    end: int
    label: str
    weight: int = 0


@dataclass(frozen=True)
class CaptionCue:
    """Single formatted caption cue with non-overlapping millisecond-aligned boundaries."""

    start: float
    end: float
    lines: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass(frozen=True)
class SongChapter:
    """Single-song YouTube chapter marker satisfying >= 10s spacing whenever duration allows."""

    start: float
    end: float
    title: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class CaptionExportResult:
    """Paths and diagnostics produced by :func:`write_caption_sidecars`."""

    srt_path: Path | None = None
    vtt_path: Path | None = None
    chapters_path: Path | None = None
    cue_count: int = 0
    chapter_count: int = 0
    chapter_warnings: tuple[str, ...] = ()


def srt_sidecar_path(output: Path) -> Path:
    return output.with_suffix(".srt")


def vtt_sidecar_path(output: Path) -> Path:
    return output.with_suffix(".vtt")


def chapters_sidecar_path(output: Path) -> Path:
    return output.with_name(f"{output.stem}.chapters.txt")


def read_project_user_lyrics(project: Project) -> str | None:
    """Read non-starter user lyrics safely, ignoring symlinks and undecodable files."""
    rel = (project.config.inputs.lyrics or "").strip()
    if not rel or Path(rel).is_absolute():
        return None
    root_res = project.root.resolve()
    cur = project.root / rel
    while cur != project.root and cur != root_res and cur.parent != cur:
        if cur.is_symlink():
            return None
        cur = cur.parent
    try:
        lyrics_file = project.input_path(rel, "lyrics")
        text = lyrics_file.read_text(encoding="utf-8-sig")
    except (MVDError, OSError, UnicodeDecodeError):
        return None
    from mvdirector.tuning import is_starter_input_text

    return None if is_starter_input_text(text, "lyrics.txt") else text


def _nonneg_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a finite non-negative number.")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ConfigError(f"{name} must be a finite non-negative number, got {value!r}.")
    return num


def _int_range(value: int, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < lo or value > hi:
        raise ConfigError(f"{name} must be an integer between {lo} and {hi}, got {value!r}.")
    return value


def _clean_text(raw: str) -> str:
    """Collapse newlines/control chars while preserving Unicode lyrics and emoji ZWJ."""
    chars = []
    for ch in raw:
        cat = unicodedata.category(ch)
        if ch in "\r\n\t" or cat in _SPACE_CATS:
            chars.append(" ")
        elif ch == "\u200d" or cat not in _STRIP_CATS:
            chars.append(ch)
    cleaned = " ".join("".join(chars).split()).strip()
    return cleaned if cleaned.replace("\u200d", "").strip() else ""


def _grapheme_clusters(text: str) -> list[str]:
    """Segment text into clusters keeping combining marks, selectors, skin tones, and ZWJ intact."""
    clusters: list[str] = []
    i, n = 0, len(text)
    while i < n:
        j = i + 1
        while j < n:
            ch = text[j]
            if ch == "\u200d":
                j += 2 if (j + 1 < n) else 1
                continue
            is_ext = (
                unicodedata.category(ch) in _COMB_CATS
                or ch in _VARIATION_SELECTORS
                or "\U0001f3fb" <= ch <= "\U0001f3ff"
            )
            if is_ext:
                j += 1
                continue
            break
        clusters.append(text[i:j])
        i = j
    return clusters


def _split_long_token(tok: str, max_chars: int) -> list[str]:
    parts, cur = [], ""
    for cluster in _grapheme_clusters(tok):
        if cur and len(cur) + len(cluster) > max_chars:
            parts.append(cur)
            cur = cluster
        else:
            cur += cluster
    if cur:
        parts.append(cur)
    return parts


def _balanced_split(text: str, max_chars: int) -> tuple[str, str] | None:
    if len(text) <= max_chars or len(text) > max_chars * 2:
        return None
    mid, best = len(text) / 2.0, None
    for idx, ch in enumerate(text):
        if ch != " ":
            continue
        left, right = text[:idx].rstrip(), text[idx + 1 :].lstrip()
        if not left or not right or len(left) > max_chars or len(right) > max_chars:
            continue
        pen = -2.5 if left[-1] in _PUNCT_BREAKS else 0.0
        score = abs(len(left) - len(right)) + pen + 0.01 * abs(idx - mid)
        if best is None or score < best[0]:
            best = (score, left, right)
    if best is not None:
        return best[1], best[2]
    if " " not in text:
        pos, best_cut = 0, None
        for cluster in _grapheme_clusters(text)[:-1]:
            pos += len(cluster)
            if pos <= max_chars and len(text) - pos <= max_chars:
                dist = abs(pos - mid)
                if best_cut is None or dist < best_cut[0]:
                    best_cut = (dist, pos)
        if best_cut is not None:
            return text[: best_cut[1]], text[best_cut[1] :]
    return None


def _wrap_chunks(text: str, max_chars: int, max_lines: int) -> list[tuple[str, ...]]:
    if len(text) <= max_chars:
        return [(text,)]
    if max_lines >= 2 and (bal := _balanced_split(text, max_chars)) is not None:
        return [bal]
    tokens: list[str] = []
    hard_split = False
    for tok in (t for t in text.split(" ") if t):
        if len(tok) > max_chars:
            hard_split = True
            tokens.extend(_split_long_token(tok, max_chars))
        else:
            tokens.append(tok)
    lines, cur = [], ""
    for tok in tokens:
        if not cur or len(cur) + 1 + len(tok) <= max_chars:
            cur = f"{cur} {tok}" if cur else tok
        else:
            lines.append(cur)
            cur = tok
    if cur:
        lines.append(cur)
    chunks: list[tuple[str, ...]] = []
    for i in range(0, len(lines), max_lines):
        grp = lines[i : i + max_lines]
        if len(grp) == 2 and not hard_split and (bal := _balanced_split(" ".join(grp), max_chars)):
            grp = [bal[0], bal[1]]
        chunks.append(tuple(grp))
    return chunks


def _distribute_ms(start_ms: int, end_ms: int, weights: Sequence[int]) -> list[tuple[int, int]]:
    count = len(weights)
    if count == 0:
        return []
    span, total_w = max(count, end_ms - start_ms), sum(max(1, w) for w in weights)
    out, cursor, acc = [], start_ms, 0
    for idx, w in enumerate(weights):
        rem, acc = count - idx - 1, acc + max(1, w)
        ideal = start_ms + round(span * acc / total_w)
        nxt = start_ms + span if rem == 0 else max(cursor + 1, min(start_ms + span - rem, ideal))
        out.append((cursor, nxt))
        cursor = nxt
    return out


def _normalize_ms_cues(raw: list[tuple[int, int, int, tuple[str, ...]]]) -> list[CaptionCue]:
    if not raw:
        return []
    raw.sort(key=lambda it: (it[0], it[1]))
    resolved: list[tuple[int, int, tuple[str, ...]]] = []
    idx, total = 0, len(raw)
    while idx < total:
        t0, j = raw[idx][0], idx + 1
        while j < total and raw[j][0] == t0:
            j += 1
        grp = raw[idx:j]
        if len(grp) == 1:
            resolved.append((grp[0][0], grp[0][2], grp[0][3]))
        else:
            g_end = max(it[2] for it in grp)
            if j < total and raw[j][0] > t0:
                g_end = min(g_end, raw[j][0])
            wts = [sum(len(s) for s in it[3]) for it in grp]
            for (cs, ce), it in zip(_distribute_ms(t0, g_end, wts), grp):
                resolved.append((cs, ce, it[3]))
        idx = j
    out: list[tuple[int, int, tuple[str, ...]]] = []
    for s_ms, e_ms, lines in resolved:
        if out:
            ps, pe, pl = out[-1]
            if s_ms <= ps:
                s_ms = max(ps + 1, pe)
            if pe > s_ms:
                out[-1] = (ps, s_ms, pl)
        out.append((s_ms, max(s_ms + 1, e_ms), lines))
    return [CaptionCue(round(s / 1000.0, 3), round(e / 1000.0, 3), lns) for s, e, lns in out]


def build_caption_cues(
    source: Analysis | Sequence[LyricLine],
    *,
    intro_offset_seconds: float = 0.0,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
    max_lines: int = DEFAULT_MAX_LINES,
    min_cue_seconds: float = DEFAULT_MIN_CUE_SECONDS,
    duration: float | None = None,
    user_lyrics: str | Sequence[str] | None = None,
) -> list[CaptionCue]:
    """Build wrapped, monotonic, non-overlapping caption cues from exact timed lyrics."""
    offset = _nonneg_float(intro_offset_seconds, "intro_offset_seconds")
    max_chars = _int_range(max_chars_per_line, "max_chars_per_line", 10, 120)
    line_cap = _int_range(max_lines, "max_lines", 1, 4)
    min_ms = max(1, round(_nonneg_float(min_cue_seconds, "min_cue_seconds") * 1000.0))

    lines = list(source.lyric_lines) if isinstance(source, Analysis) else list(source)
    src_dur = (
        source.duration
        if (isinstance(source, Analysis) and math.isfinite(source.duration))
        else None
    )

    if user_lyrics is not None:
        if isinstance(user_lyrics, str):
            ov = [_clean_text(ln.text) for ln in lyrics_mod.parse_lyrics(user_lyrics)]
        else:
            ov = [t for r in user_lyrics if (t := _clean_text(str(r)))]
        timed = [
            i for i, ln in enumerate(lines) if ln.start is not None and math.isfinite(ln.start)
        ]
        idxs = range(len(lines)) if len(ov) == len(lines) else timed
        if len(ov) == len(idxs):
            for i, t in zip(idxs, ov):
                if t:
                    lines[i] = lines[i].model_copy(update={"text": t})

    eff_dur = _nonneg_float(duration, "duration") if duration is not None else src_dur
    max_end = round((eff_dur + offset) * 1000.0) if (eff_dur and eff_dur > 0.0) else None

    raw: list[tuple[int, int, int, tuple[str, ...]]] = []
    for ln in lines:
        if ln.start is None or isinstance(ln.start, bool) or not math.isfinite(ln.start):
            continue
        text = _clean_text(ln.text)
        if not text:
            continue
        s_ms = max(0, round((max(0.0, float(ln.start)) + offset) * 1000.0))
        if ln.end is not None and not isinstance(ln.end, bool) and math.isfinite(ln.end):
            e_ms = round((max(0.0, float(ln.end)) + offset) * 1000.0)
        else:
            e_ms = s_ms + max(min_ms, 500)
        if max_end is not None and s_ms < max_end:
            e_ms = min(e_ms, max_end)
        if e_ms <= s_ms:
            cap_e = min(s_ms + min_ms, max_end) if (max_end and s_ms < max_end) else s_ms + min_ms
            e_ms = max(s_ms + 1, cap_e)
        chunks = _wrap_chunks(text, max_chars, line_cap)
        wts = [sum(len(x) for x in c) for c in chunks]
        slices = [(s_ms, e_ms)] if len(chunks) == 1 else _distribute_ms(s_ms, e_ms, wts)
        for (cs, ce), ch in zip(slices, chunks):
            raw.append((cs, len(raw), ce, ch))
    return _normalize_ms_cues(raw)


def _fmt_ms(seconds: float, sep: str) -> str:
    total_s, rem_ms = divmod(max(0, round(seconds * 1000.0)), 1000)
    total_m, secs = divmod(total_s, 60)
    return f"{total_m // 60:02d}:{total_m % 60:02d}:{secs:02d}{sep}{rem_ms:03d}"


def _render_captions(
    source: Analysis | Sequence[LyricLine] | Sequence[CaptionCue],
    vtt: bool,
    intro_offset_seconds: float,
    max_chars_per_line: int,
    max_lines: int,
    min_cue_seconds: float,
    duration: float | None,
    user_lyrics: str | Sequence[str] | None,
) -> str:
    items = None if isinstance(source, Analysis) else list(source)
    if items is not None and items and isinstance(items[0], CaptionCue):
        offset = _nonneg_float(intro_offset_seconds, "intro_offset_seconds")
        raw = []
        for idx, it in enumerate(items):
            if not isinstance(it, CaptionCue):
                continue
            if (
                isinstance(it.start, bool)
                or isinstance(it.end, bool)
                or not math.isfinite(it.start)
                or not math.isfinite(it.end)
            ):
                continue
            cleaned_lns = tuple(t for ln in it.lines if (t := _clean_text(ln)))
            if cleaned_lns:
                s_ms = max(0, round((max(0.0, float(it.start)) + offset) * 1000.0))
                e_ms = max(s_ms + 1, round((max(0.0, float(it.end)) + offset) * 1000.0))
                raw.append((s_ms, idx, e_ms, cleaned_lns))
        cues = _normalize_ms_cues(raw)
    else:
        src: Analysis | Sequence[LyricLine] = (
            source
            if isinstance(source, Analysis)
            else [x for x in (items or []) if isinstance(x, LyricLine)]
        )
        cues = build_caption_cues(
            src,
            intro_offset_seconds=intro_offset_seconds,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
            min_cue_seconds=min_cue_seconds,
            duration=duration,
            user_lyrics=user_lyrics,
        )
    if not cues:
        return ""
    blocks, sep, seq = (["WEBVTT"] if vtt else []), ("." if vtt else ","), 0
    for cue in cues:
        escaped = [
            t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            if vtt
            else t.replace("-->", "\u2014>").replace("<", "\u2039").replace(">", "\u203a")
            for ln in cue.lines
            if (t := _clean_text(ln))
        ]
        if escaped:
            seq += 1
            ts = f"{_fmt_ms(cue.start, sep)} --> {_fmt_ms(cue.end, sep)}"
            blocks.append(
                f"{ts}\n" + "\n".join(escaped) if vtt else f"{seq}\n{ts}\n" + "\n".join(escaped)
            )
    return ("\n\n".join(blocks) + "\n") if len(blocks) >= (2 if vtt else 1) else ""


def format_srt(
    source: Analysis | Sequence[LyricLine] | Sequence[CaptionCue],
    *,
    intro_offset_seconds: float = 0.0,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
    max_lines: int = DEFAULT_MAX_LINES,
    min_cue_seconds: float = DEFAULT_MIN_CUE_SECONDS,
    duration: float | None = None,
    user_lyrics: str | Sequence[str] | None = None,
) -> str:
    """Render SubRip (``.srt``) captions from exact user lyrics and aligned timestamps."""
    args = (intro_offset_seconds, max_chars_per_line, max_lines, min_cue_seconds, duration)
    return _render_captions(source, False, *args, user_lyrics)


def format_vtt(
    source: Analysis | Sequence[LyricLine] | Sequence[CaptionCue],
    *,
    intro_offset_seconds: float = 0.0,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
    max_lines: int = DEFAULT_MAX_LINES,
    min_cue_seconds: float = DEFAULT_MIN_CUE_SECONDS,
    duration: float | None = None,
    user_lyrics: str | Sequence[str] | None = None,
) -> str:
    """Render WebVTT (``.vtt``) captions from exact user lyrics and aligned timestamps."""
    args = (intro_offset_seconds, max_chars_per_line, max_lines, min_cue_seconds, duration)
    return _render_captions(source, True, *args, user_lyrics)


# ----------------------------------------------------------------- single-song YouTube chapters


def _norm_section(raw: str | None, *, default: str = "Intro") -> str:
    cleaned = _clean_text(raw or "")
    if not cleaned:
        return default
    base = cleaned.split(":", 1)[0].strip() or cleaned
    spaced = " ".join(base.replace("_", " ").split())
    if spaced.lower() in _SPECIAL_SECTIONS:
        return _SPECIAL_SECTIONS[spaced.lower()]
    if _ASCII_SNAKE_RE.match(base):
        spaced = " ".join(
            _SPECIAL_SECTIONS.get(t.lower(), t.capitalize()) for t in re.split(r"[\s_]+", base) if t
        )
    return spaced[:80].strip() or default


def _group_raw_spans(items: Sequence[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    out: list[tuple[float, float, str]] = []
    for st, en, lbl in items:
        if out and out[-1][2].casefold() == lbl.casefold():
            out[-1] = (out[-1][0], max(out[-1][1], en), out[-1][2])
        else:
            out.append((st, en, lbl))
    return out


def _extract_section_spans(
    analysis: Analysis | None, manifest: Manifest | None, song_dur: float
) -> list[tuple[float, float, str]]:
    shots = sorted(
        (manifest.shots if manifest else []), key=lambda x: (float(x.start), float(x.end))
    )
    m_spans = _group_raw_spans(
        [
            (max(0.0, float(s.start)), float(s.end), _norm_section(s.section, default="Scene"))
            for s in shots
            if float(s.end) > float(s.start)
        ]
    )
    a_spans: list[tuple[float, float, str]] = []
    if analysis is not None:
        timed = [
            (
                max(0.0, float(ln.start)),
                max(float(ln.start), float(ln.end)),
                _norm_section(ln.section, default="Verse"),
            )
            for ln in analysis.lyric_lines
            if ln.start is not None
            and ln.end is not None
            and math.isfinite(ln.start)
            and math.isfinite(ln.end)
        ]
        a_spans = _group_raw_spans(sorted(timed))
        if a_spans:
            if a_spans[0][0] > 0.0:
                if a_spans[0][2].casefold() == "intro":
                    a_spans[0] = (0.0, a_spans[0][1], a_spans[0][2])
                else:
                    a_spans.insert(0, (0.0, a_spans[0][0], "Intro"))
            if song_dur > a_spans[-1][1]:
                if a_spans[-1][2].casefold() == "outro" or (song_dur - a_spans[-1][1]) < 1.0:
                    a_spans[-1] = (a_spans[-1][0], song_dur, a_spans[-1][2])
                else:
                    a_spans.append((a_spans[-1][1], song_dur, "Outro"))
        elif analysis.cues is not None and song_dur > 0.0:
            cmap = (
                ("first_lift", "Build"),
                ("main_peak", "Peak"),
                ("breakdown", "Breakdown"),
                ("second_peak", "Finale"),
            )
            pts = sorted(
                (float(v), nm)
                for attr, nm in cmap
                if isinstance((v := getattr(analysis.cues, attr, None)), (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
                and 0.0 < float(v) < song_dur
            )
            if pts:
                ap = [(0.0, "Intro"), *pts]
                a_spans = [
                    (st, ap[i + 1][0] if i + 1 < len(ap) else song_dur, nm)
                    for i, (st, nm) in enumerate(ap)
                ]

    m_cnt = len({t.casefold() for _, _, t in m_spans if t.casefold() not in _GENERIC_SECTIONS})
    a_cnt = len({t.casefold() for _, _, t in a_spans if t.casefold() not in _GENERIC_SECTIONS})
    return m_spans if (m_spans and m_cnt >= a_cnt) else (a_spans or m_spans)


def _coalesce_spans(items: list[_Span]) -> list[_Span]:
    out: list[_Span] = []
    for it in items:
        if out and out[-1].label.casefold() == it.label.casefold():
            out[-1].end = max(out[-1].end, it.end)
            out[-1].weight += it.weight
        else:
            out.append(_Span(it.start, it.end, it.label, it.weight))
    return out


def build_song_chapters(
    analysis: Analysis | None,
    *,
    manifest: Manifest | None = None,
    duration: float | None = None,
    intro_offset_seconds: float = 0.0,
    min_chapter_seconds: float = DEFAULT_MIN_CHAPTER_SECONDS,
    fallback_title: str | None = None,
) -> list[SongChapter]:
    """Derive single-song YouTube chapters starting at 0:00 with >= ``min_chapter_seconds``."""
    offset = _nonneg_float(intro_offset_seconds, "intro_offset_seconds")
    min_chap = _nonneg_float(min_chapter_seconds, "min_chapter_seconds")
    if min_chap < 1.0:
        raise ConfigError(f"min_chapter_seconds must be >= 1.0, got {min_chapter_seconds!r}.")
    min_sec = int(math.ceil(min_chap))

    song_dur = (
        _nonneg_float(duration, "duration")
        if duration is not None
        else float(analysis.duration)
        if (analysis and math.isfinite(analysis.duration) and analysis.duration > 0.0)
        else float(manifest.duration)
        if (manifest and math.isfinite(manifest.duration) and manifest.duration > 0.0)
        else 0.0
    )
    raw_spans = _extract_section_spans(analysis, manifest, song_dur)
    if raw_spans:
        song_dur = max(song_dur, max(en for _, en, _ in raw_spans))
    final_dur = song_dur + offset
    if final_dur <= 0.0 and not raw_spans:
        return []
    if not raw_spans:
        return [
            SongChapter(0.0, round(final_dur, 3), _clean_text(fallback_title or "")[:80] or "Intro")
        ]

    shifted = [(st + offset, en + offset, t) for st, en, t in raw_spans]
    if offset >= min_chap and shifted[0][2].casefold() != "intro":
        shifted.insert(0, (0.0, offset, "Intro"))
    else:
        shifted[0] = (0.0, shifted[0][1], shifted[0][2])

    budget_s = max(0, int(math.floor(final_dur + 1e-9)))
    entries: list[_Span] = []
    for idx, (st, en, title) in enumerate(shifted):
        s_i, e_i = (0 if idx == 0 else max(0, round(st))), max(0, round(en))
        e_i = max(s_i, e_i)
        if entries and s_i <= entries[-1].start:
            entries[-1].end = max(entries[-1].end, e_i)
            if (e_i - s_i) > entries[-1].weight:
                entries[-1].label, entries[-1].weight = title, e_i - s_i
            continue
        entries.append(_Span(s_i, e_i, title, e_i - s_i))
    for i in range(len(entries) - 1):
        entries[i].end = entries[i + 1].start
    entries[0].start, entries[-1].end = 0, max(entries[-1].start, budget_s)
    for e in entries:
        e.weight = max(0, e.end - e.start)

    entries = _coalesce_spans(entries)
    while len(entries) > 1:
        si = next((i for i, e in enumerate(entries) if (e.end - e.start) < min_sec), None)
        if si is None:
            break
        if si == 0:
            a, b = entries[0], entries[1]
            pick_b = b.weight > a.weight or (b.weight == a.weight and a.label.casefold() == "intro")
            entries[0:2] = [
                _Span(0, b.end, b.label if pick_b else a.label, b.weight if pick_b else a.weight)
            ]
        else:
            entries[si - 1].end = entries[si].end
            entries.pop(si)
        entries = _coalesce_spans(entries)
    exact_end = round(final_dur, 3)
    return [
        SongChapter(
            float(e.start),
            max(float(e.start), exact_end) if i == len(entries) - 1 else float(e.end),
            e.label,
        )
        for i, e in enumerate(entries)
    ]


def _format_chapters_text(
    chapters: Sequence[SongChapter], *, min_chapter_seconds: float
) -> tuple[str, list[str]]:
    if not chapters:
        return "", ["No song sections or duration available to export chapters."]
    total, warnings = max(ch.end for ch in chapters), []
    if len(chapters) < 3:
        warnings.append(
            "YouTube requires at least 3 chapters (>= 10s each) to activate timeline scrubbing "
            f"(got {len(chapters)})."
        )
    if total < min_chapter_seconds - 1e-6:
        warnings.append(
            f"Track duration ({total:.1f}s) is shorter than YouTube's "
            f"{round(min_chapter_seconds)}s chapter minimum."
        )
    use_hours, lines = total >= 3600.0, []
    for idx, ch in enumerate(chapters):
        sec = 0 if idx == 0 else max(0, round(ch.start))
        h, rem = divmod(sec, 3600)
        ts = (
            f"{h}:{rem // 60:02d}:{rem % 60:02d}"
            if use_hours
            else f"{sec // 60:02d}:{sec % 60:02d}"
        )
        lines.append(f"{ts} {ch.title}")
    return "\n".join(lines) + "\n", warnings


def format_song_youtube_chapters(
    analysis: Analysis | None,
    *,
    manifest: Manifest | None = None,
    duration: float | None = None,
    intro_offset_seconds: float = 0.0,
    min_chapter_seconds: float = DEFAULT_MIN_CHAPTER_SECONDS,
    fallback_title: str | None = None,
) -> tuple[str, list[str]]:
    """Render single-song YouTube ``00:00 Section`` chapters enforcing >= 10s spacing."""
    chapters = build_song_chapters(
        analysis,
        manifest=manifest,
        duration=duration,
        intro_offset_seconds=intro_offset_seconds,
        min_chapter_seconds=min_chapter_seconds,
        fallback_title=fallback_title,
    )
    return _format_chapters_text(chapters, min_chapter_seconds=min_chapter_seconds)


def _safe_sidecar_target(target: Path, project_root: Path | None) -> Path:
    if target.is_symlink():
        raise ConfigError(f"Refusing to overwrite symlinked sidecar path: {target}")
    try:
        resolved = target.resolve()
    except (OSError, RuntimeError) as exc:
        raise ConfigError(f"Invalid sidecar output path {target!r}: {exc}") from exc
    if project_root is not None:
        root = project_root.resolve()
        if resolved == root or not resolved.is_relative_to(root):
            raise ConfigError(
                f"Sidecar output path {target!r} must stay inside project root {root}."
            )
        cur = target
        while cur != project_root and cur != root and cur.parent != cur:
            try:
                cur_res = cur.resolve()
                parent_res = cur.parent.resolve()
            except (OSError, RuntimeError) as exc:
                raise ConfigError(f"Invalid sidecar output path {target!r}: {exc}") from exc
            if cur_res == root and (not cur.is_symlink() or not parent_res.is_relative_to(root)):
                break
            if cur.is_symlink():
                raise ConfigError(f"Sidecar output path {target!r} traverses a symlink.")
            cur = cur.parent
    if resolved.is_dir():
        raise ConfigError(f"Sidecar output path {target!r} must be a file, not a directory.")
    return resolved


def _write_sidecar(target: Path, content: str, label: str, project_root: Path | None) -> Path:
    dest = _safe_sidecar_target(target, project_root)
    try:
        atomic_write(dest, content)
    except OSError as exc:
        raise MVDError(f"Could not write {label} sidecar {dest}: {exc}") from exc
    return dest


def write_caption_sidecars(
    output: Path,
    analysis: Analysis | None,
    *,
    manifest: Manifest | None = None,
    project_root: Path | None = None,
    intro_offset_seconds: float = 0.0,
    emit_srt: bool = True,
    emit_vtt: bool = True,
    emit_chapters: bool = True,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
    max_lines: int = DEFAULT_MAX_LINES,
    min_chapter_seconds: float = DEFAULT_MIN_CHAPTER_SECONDS,
    user_lyrics: str | Sequence[str] | None = None,
) -> CaptionExportResult:
    """Write optional non-burned ``.srt``, ``.vtt``, and ``.chapters.txt`` sidecars atomically."""
    if output.is_dir():
        raise ConfigError(f"Sidecar output path {output!r} must be a file, not a directory.")
    cues = (
        build_caption_cues(
            analysis,
            intro_offset_seconds=intro_offset_seconds,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
            user_lyrics=user_lyrics,
        )
        if (emit_srt or emit_vtt) and analysis is not None
        else []
    )
    srt_w = vtt_w = ch_w = None
    if emit_srt and cues:
        srt_w = _write_sidecar(srt_sidecar_path(output), format_srt(cues), "SRT", project_root)
    if emit_vtt and cues:
        vtt_w = _write_sidecar(vtt_sidecar_path(output), format_vtt(cues), "VTT", project_root)

    ch_cnt = 0
    ch_warns: list[str] = []
    if emit_chapters:
        chaps = build_song_chapters(
            analysis,
            manifest=manifest,
            intro_offset_seconds=intro_offset_seconds,
            min_chapter_seconds=min_chapter_seconds,
            fallback_title=manifest.title if manifest is not None else None,
        )
        ch_cnt = len(chaps)
        ch_txt, ch_warns = _format_chapters_text(chaps, min_chapter_seconds=min_chapter_seconds)
        if ch_txt:
            ch_w = _write_sidecar(chapters_sidecar_path(output), ch_txt, "chapters", project_root)

    return CaptionExportResult(srt_w, vtt_w, ch_w, len(cues), ch_cnt, tuple(ch_warns))
