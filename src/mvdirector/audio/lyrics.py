# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Lyric parsing and timing.

Timing comes from the best available source, in this order:

1. Word timestamps (a JSON file you supply, or faster-whisper if installed) matched
   against the known lyrics, so transcription mistakes do not change the text.
2. An estimate that spreads lines across detected vocal activity by length.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import queue
import re
import stat
import threading
import unicodedata
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Protocol

import librosa
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from mvdirector.errors import ConfigError, MediaToolError
from mvdirector.models import BOTH_VOICES, LyricLine, TimeSpan, VocalTurn
from mvdirector.project import Project

log = logging.getLogger(__name__)

# Square or CJK lenticular brackets mark a section. Parenthesized lines are sung adlibs.
_SECTION_TAG = re.compile(r"^\s*(?:\[([^\]]+)\]|［([^］]+)］|【([^】]+)】)\s*$")
_INLINE_CUE_TAG = re.compile(r"^\s*(?:\[([^\]]+)\]|［([^］]+)］|【([^】]+)】)\s+(.+)$")
_ROMANIZATION_PAREN = re.compile(r"\(([A-Za-z'’\s-]+)\)")
_HYPHENATED_TOKEN = re.compile(r"[A-Za-z]+-[A-Za-z]+")
_BIDI_AND_BOM = (
    "\ufeff\u200b\u200c\u200d\u200e\u200f\u061c"
    "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)
_IGNORED_TOKEN_CHARS = str.maketrans(
    {
        "\u0640": None,  # Arabic tatweel (sung vocal elongation)
        **{ch: None for ch in _BIDI_AND_BOM},
        "\u2018": "'",
        "\u2019": "'",
        "\u02bc": "'",
    }
)
WHISPER_SAMPLE_RATE = 16000


class Word(BaseModel):
    word: str
    start: float = Field(ge=0.0, allow_inf_nan=False)
    end: float = Field(ge=0.0, allow_inf_nan=False)


class TranscriptSegment(BaseModel):
    text: str
    start: float
    end: float


class Transcript(BaseModel):
    segments: list[TranscriptSegment]
    words: list[Word]
    language: str | None = None
    multilingual: bool = False


class Transcriber(Protocol):
    """Protocol for transcribing a vocal stem into timestamped segments and words."""

    def transcribe(self, audio_path: Path) -> Transcript:
        """Transcribe ``audio_path`` into timestamped segments and words."""


def collapse_repetitions(text: str, *, max_ngram: int = 8, min_repeats: int = 4) -> str:
    """Collapse 4+ consecutive verbatim n-gram repeats in ``text`` back down to two.

    Text alone cannot tell a Whisper decoding loop from a sung hook ('na na na na'), so the
    transcriber applies this only to segments whose word timings show a loop (see
    :func:`collapse_word_repetitions`).

    Credits & Attribution:
        Inspired by ``GeekatplayStudio/ComfyUI-Music-to-Video``
        (https://github.com/GeekatplayStudio/ComfyUI-Music-to-Video,
        ``nodes.py:_collapse_repetitions``).
    """
    min_repeats = max(2, min_repeats)
    tokens = text.split()
    if len(tokens) < min_repeats:
        return text.strip()
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        collapsed = False
        upper_k = min(max_ngram, (n - i) // min_repeats)
        for k in range(upper_k, 0, -1):
            phrase = [t.casefold() for t in tokens[i : i + k]]
            reps = 1
            while (
                i + (reps + 1) * k <= n
                and [t.casefold() for t in tokens[i + reps * k : i + (reps + 1) * k]] == phrase
            ):
                reps += 1
            if reps >= min_repeats:
                out.extend(tokens[i : i + 2 * k])
                i += reps * k
                collapsed = True
                break
        if not collapsed:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


# A Whisper decoding loop repeats text with zero-length, overlapping or crammed word timings;
# sung repeats ('na na na na') get distinct, increasing timings of normal length.
_LOOP_MIN_WORD_SECONDS = 0.04
_LOOP_MIN_SECONDS_PER_WORD = 0.08
_LOOP_OVERLAP_TOLERANCE = 0.02


def _is_decoding_loop(run: list[Word]) -> bool:
    """True when a run of repeated words has the degenerate timing of a decoding loop."""
    if any(w.end - w.start < _LOOP_MIN_WORD_SECONDS for w in run):
        return True
    if any(b.start < a.end - _LOOP_OVERLAP_TOLERANCE for a, b in zip(run, run[1:])):
        return True
    return run[-1].end - run[0].start < _LOOP_MIN_SECONDS_PER_WORD * len(run)


def collapse_word_repetitions(
    words: list[Word], *, max_ngram: int = 6, min_repeats: int = 4
) -> list[Word]:
    """Collapse Whisper decoding loops (4+ verbatim repeats with degenerate timing) to two.

    Repeats with real, spread-out timings are sung words and keep every timestamp, so lyric
    alignment still sees all of them.
    """
    min_repeats = max(2, min_repeats)
    if len(words) < min_repeats:
        return list(words)
    out: list[Word] = []
    i = 0
    n = len(words)
    norm = [w.word.strip().casefold() for w in words]
    while i < n:
        collapsed = False
        upper_k = min(max_ngram, (n - i) // min_repeats)
        for k in range(upper_k, 0, -1):
            phrase = norm[i : i + k]
            if not any(phrase):
                continue
            reps = 1
            while i + (reps + 1) * k <= n and norm[i + reps * k : i + (reps + 1) * k] == phrase:
                reps += 1
            if reps >= min_repeats:
                run = words[i : i + reps * k]
                out.extend(run[: 2 * k] if _is_decoding_loop(run) else run)
                i += reps * k
                collapsed = True
                break
        if not collapsed:
            out.append(words[i])
            i += 1
    return out


def _drain_segments_with_timeout(
    raw_segments: Iterable[Any],
    timeout_seconds: float,
    *,
    first_timeout_seconds: float | None = None,
) -> list[Any]:
    """Drain a faster-whisper segment generator with a per-segment stall timeout watchdog.

    ``first_timeout_seconds`` (default ``timeout_seconds``) bounds the wait for the first
    segment, which also covers feature extraction and language detection.

    Credits & Attribution:
        Stall-timeout watchdog inspired by ``GeekatplayStudio/ComfyUI-Music-to-Video``
        (https://github.com/GeekatplayStudio/ComfyUI-Music-to-Video,
        ``nodes.py:_drain_whisper_segments``).
    """
    if timeout_seconds <= 0:
        return list(raw_segments)
    sentinel = object()
    q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=4)
    canceled = threading.Event()

    def _put(item: tuple[str, Any]) -> bool:
        while not canceled.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _worker() -> None:
        try:
            for item in raw_segments:
                if canceled.is_set() or not _put(("item", item)):
                    return
            _put(("done", sentinel))
        except Exception as exc:  # noqa: BLE001
            _put(("error", exc))

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    collected: list[Any] = []
    first_wait = timeout_seconds if first_timeout_seconds is None else first_timeout_seconds
    try:
        while True:
            wait = first_wait if not collected else timeout_seconds
            try:
                kind, payload = q.get(timeout=wait)
            except queue.Empty as exc:
                canceled.set()
                raise TimeoutError(
                    f"Whisper decoder stalled for >{wait:.0f}s without producing a segment."
                ) from exc
            if kind == "done":
                return collected
            if kind == "error":
                raise payload
            collected.append(payload)
    finally:
        canceled.set()


def _normalize_segment_key(text: str) -> str:
    """Normalize a segment's text for cross-segment repetition loop detection."""
    cleaned = re.sub(r"[^\w\s]+", "", text.casefold(), flags=re.UNICODE)
    return " ".join(cleaned.split())


def _is_ghost_or_low_confidence_segment(seg: Any) -> bool:
    """Detect single-segment Whisper hallucinations on silence or fading percussion.

    Filters two song-agnostic acoustic/decoder anomalies:
    1. Zero/near-zero duration ghost segments (e.g. ``start == end`` carrying text).
    2. High ``no_speech_prob`` (>= 0.80) paired with poor ``avg_logprob`` (<= -1.0).
    """
    text = (getattr(seg, "text", None) or "").strip()
    if not text:
        # Preserve word-only segments (no segment-level text) so word timestamps survive.
        return not bool(getattr(seg, "words", None))
    raw_start = getattr(seg, "start", None)
    raw_end = getattr(seg, "end", None)
    if raw_start is not None and raw_end is not None:
        try:
            start = float(raw_start)
            end = float(raw_end)
        except (TypeError, ValueError):
            start, end = 0.0, 1.0
        duration = end - start
        word_count = len(text.split())
        if duration <= 0.01 and len(text) > 1:
            return True
        if duration <= 0.03 and word_count >= 2:
            return True

    no_speech = getattr(seg, "no_speech_prob", None)
    avg_logprob = getattr(seg, "avg_logprob", None)
    return bool(
        isinstance(no_speech, (int, float))
        and isinstance(avg_logprob, (int, float))
        and float(no_speech) >= 0.80
        and float(avg_logprob) <= -1.0
    )


def filter_hallucinated_segments(raw_segments: Sequence[Any]) -> list[Any]:
    """Filter ghost, low-confidence, and cross-segment decoding-loop hallucinations.

    Preserves legitimate repeated hooks/refrains that have real spread-out timing and
    vocal confidence, while dropping degenerate silence/percussion loops (e.g., 3+
    identical consecutive segments containing zero-length/sub-150ms bursts or 4+
    rapidly repeated single-word fragments).
    """
    kept: list[Any] = []
    i = 0
    n = len(raw_segments)
    while i < n:
        seg = raw_segments[i]
        key = _normalize_segment_key((getattr(seg, "text", None) or "").strip())
        if not key:
            if getattr(seg, "words", None):
                kept.append(seg)
            i += 1
            continue

        # Group consecutive segments with identical normalized text (even if one
        # entry in the burst is zero-duration) so cross-segment loops are caught whole.
        j = i + 1
        while j < n:
            next_key = _normalize_segment_key(
                (getattr(raw_segments[j], "text", None) or "").strip()
            )
            if next_key != key:
                break
            j += 1

        run = raw_segments[i:j]
        if len(run) >= 3:
            durations = [
                max(0.0, float(getattr(s, "end", 0.0)) - float(getattr(s, "start", 0.0)))
                for s in run
            ]
            has_degenerate = any(d <= 0.15 for d in durations)
            token_count = len(key.split())
            avg_dur = sum(durations) / len(durations)
            no_speech_vals = [
                float(ns)
                for s in run
                if isinstance((ns := getattr(s, "no_speech_prob", None)), (int, float))
            ]
            mostly_non_speech = bool(no_speech_vals) and (
                sum(1 for v in no_speech_vals if v >= 0.50) >= max(1, len(no_speech_vals) // 2)
            )
            if (
                has_degenerate
                or mostly_non_speech
                or (len(run) >= 4 and token_count <= 2 and avg_dur <= 0.35)
            ):
                # Drop degenerate silence/outro loops completely.
                i = j
                continue

        for entry in run:
            if not _is_ghost_or_low_confidence_segment(entry):
                kept.append(entry)
        i = j
    return kept


def find_untranscribed_vocal_gaps(
    samples: Any,
    sample_rate: int,
    segments: Sequence[Any],
    *,
    min_gap_seconds: float = 8.0,
    rms_threshold: float = 0.012,
    active_fraction: float = 0.30,
    min_active_seconds: float = 3.0,
    frame_seconds: float = 0.25,
    max_gaps: int = 6,
) -> list[tuple[float, float]]:
    """Find long uncovered gaps in ``segments`` where ``samples`` has sustained vocal RMS energy.

    Detects dropped chunks (for example, aggressive VAD or fixed-window decoder chunk skips
    during dense vocals) while ignoring true silent/instrumental breaks.
    """
    if sample_rate <= 0 or min_gap_seconds <= 0.0 or max_gaps <= 0:
        return []
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=0)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    total_samples = int(arr.shape[0])
    if total_samples == 0:
        return []
    duration = total_samples / float(sample_rate)
    if duration < min_gap_seconds:
        return []

    raw_spans: list[tuple[float, float]] = []
    for seg in segments:
        raw_s = seg["start"] if isinstance(seg, dict) else getattr(seg, "start", None)
        raw_e = seg["end"] if isinstance(seg, dict) else getattr(seg, "end", None)
        if (
            isinstance(raw_s, bool)
            or isinstance(raw_e, bool)
            or not isinstance(raw_s, (int, float))
            or not isinstance(raw_e, (int, float))
        ):
            continue
        fs, fe = float(raw_s), float(raw_e)
        if not (math.isfinite(fs) and math.isfinite(fe)):
            continue
        s = max(0.0, min(duration, fs))
        e = max(0.0, min(duration, fe))
        if e > s:
            raw_spans.append((s, e))
    raw_spans.sort()

    covered: list[tuple[float, float]] = []
    for s, e in raw_spans:
        if covered and s <= covered[-1][1] + 0.05:
            covered[-1] = (covered[-1][0], max(covered[-1][1], e))
        else:
            covered.append((s, e))

    candidates: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in covered:
        if s - cursor >= min_gap_seconds:
            candidates.append((cursor, s))
        cursor = max(cursor, e)
    if duration - cursor >= min_gap_seconds:
        candidates.append((cursor, duration))

    frame_len = max(1, int(round(frame_seconds * sample_rate)))
    found: list[tuple[float, float, float]] = []
    for g0, g1 in candidates:
        i0 = max(0, int(g0 * sample_rate))
        i1 = min(total_samples, int(g1 * sample_rate))
        chunk = arr[i0:i1]
        n_frames = int(chunk.shape[0]) // frame_len
        if n_frames <= 0:
            continue
        frames = chunk[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        active = rms >= rms_threshold
        active_count = int(np.sum(active))
        active_secs = active_count * frame_seconds
        if active_secs < min_active_seconds:
            continue
        if (active_count / float(n_frames)) < active_fraction:
            continue
        # Tighten to active vocal bounds inside [g0, g1] so leading/trailing silence isn't decoded.
        active_idx = np.flatnonzero(active)
        t0 = max(g0, g0 + int(active_idx[0]) * frame_seconds - 0.5)
        t1 = min(g1, g0 + (int(active_idx[-1]) + 1) * frame_seconds + 0.5)
        if t1 - t0 >= min_active_seconds:
            found.append((active_secs, round(t0, 3), round(t1, 3)))

    if len(found) > max_gaps:
        found.sort(key=lambda item: -item[0])
        found = found[:max_gaps]
    found.sort(key=lambda item: item[1])
    return [(t0, t1) for _, t0, t1 in found]


def _filter_supported_transcribe_kwargs(
    transcribe_fn: Any, kwargs: dict[str, object]
) -> dict[str, object]:
    """Filter optional transcriber kwargs against ``transcribe_fn``'s signature."""
    try:
        sig = inspect.signature(transcribe_fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


class WhisperTranscriber:
    """Local vocal transcription backed by faster-whisper.

    Hardened with ``condition_on_previous_text=False``, Silero VAD filtering when supported,
    optional known-lyrics ``initial_prompt`` vocabulary seeding, a per-segment stall watchdog,
    cross-segment hallucination filtering, and consecutive repetition collapsing
    (inspired by ``GeekatplayStudio/ComfyUI-Music-to-Video``).
    """

    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        language: str | None = None,
        *,
        multilingual: bool = False,
        initial_prompt: str | None = None,
        stall_timeout_seconds: float = 600.0,
        vad_filter: bool = True,
    ) -> None:
        self.model_size = model_size
        self.language = language.strip().lower() if language else None
        self.multilingual = multilingual
        self.initial_prompt = initial_prompt
        self.stall_timeout_seconds = stall_timeout_seconds
        self.vad_filter = vad_filter

    def transcribe(self, audio_path: Path) -> Transcript:
        if self.model_size.lower().endswith(".en") and (
            self.multilingual or (self.language is not None and self.language != "en")
        ):
            raise ConfigError(
                f"Whisper model {self.model_size!r} is English-only; use a multilingual model "
                "(for example 'small' or 'large-v3-turbo')."
            )
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ConfigError(
                "Transcribing lyrics requires 'faster-whisper'. "
                "Install it with: pip install -e '.[align]'"
            ) from exc

        log.info(
            "Transcribing vocals with faster-whisper (%s; first run downloads the model)",
            self.model_size,
        )
        # Decode the audio ourselves and pass samples in: faster-whisper's own decoder
        # depends on PyAV, whose version often disagrees with faster-whisper's.
        samples, _ = librosa.load(str(audio_path), sr=WHISPER_SAMPLE_RATE, mono=True)
        model = WhisperModel(self.model_size, compute_type="int8")
        transcribe_kwargs: dict[str, object] = {
            "word_timestamps": True,
            "language": self.language,
            "condition_on_previous_text": False,
        }
        if self.multilingual:
            transcribe_kwargs["multilingual"] = True
        if self.initial_prompt and self.initial_prompt.strip():
            transcribe_kwargs["initial_prompt"] = self.initial_prompt.strip()[:800]

        use_vad = False
        if self.vad_filter:
            try:
                sig = inspect.signature(model.transcribe)
                has_varkw = any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                use_vad = has_varkw or "vad_filter" in sig.parameters
            except (TypeError, ValueError):
                use_vad = False
        if use_vad:
            transcribe_kwargs["vad_filter"] = True
            transcribe_kwargs["vad_parameters"] = {"min_silence_duration_ms": 500}

        try:
            raw_segments, info = model.transcribe(samples, **transcribe_kwargs)  # type: ignore[arg-type]
        except (TypeError, ImportError, RuntimeError) as exc:
            if not use_vad:
                raise
            log.warning(
                "faster-whisper VAD filter unavailable (%s); retrying transcription without VAD.",
                exc,
            )
            transcribe_kwargs.pop("vad_filter", None)
            transcribe_kwargs.pop("vad_parameters", None)
            raw_segments, info = model.transcribe(samples, **transcribe_kwargs)  # type: ignore[arg-type]
        try:
            drained = _drain_segments_with_timeout(
                raw_segments,
                self.stall_timeout_seconds,
                # The first segment also waits for feature extraction and language detection.
                first_timeout_seconds=self.stall_timeout_seconds * 3,
            )
        except TimeoutError as exc:
            raise MediaToolError(
                f"{exc} Raise prepare.whisper_stall_timeout_seconds for slow hardware or large "
                "models (0 disables the watchdog)."
            ) from exc
        filtered = filter_hallucinated_segments(drained)
        segments: list[TranscriptSegment] = []
        words: list[Word] = []
        for seg in filtered:
            seg_words = [
                Word(word=w.word, start=round(float(w.start), 3), end=round(float(w.end), 3))
                for w in seg.words or []
                if (getattr(w, "word", None) or "").strip()
            ]
            text = (getattr(seg, "text", None) or "").strip()
            if len(collapse_word_repetitions(seg_words)) < len(seg_words):
                text = collapse_repetitions(text)  # this segment's timing shows a decoding loop
            if text:
                segments.append(
                    TranscriptSegment(
                        text=text, start=round(float(seg.start), 3), end=round(float(seg.end), 3)
                    )
                )
            words.extend(seg_words)

        detected_lang = getattr(info, "language", None) or self.language
        # Second-pass recovery for long vocal-energy gaps dropped by VAD or 30s chunk skips.
        gaps = find_untranscribed_vocal_gaps(samples, WHISPER_SAMPLE_RATE, segments)
        if gaps:
            total_dur = len(samples) / float(WHISPER_SAMPLE_RATE)
            recovery_base: dict[str, object] = {
                "word_timestamps": True,
                "language": detected_lang,
                "condition_on_previous_text": False,
                "vad_filter": False,
                "no_speech_threshold": 0.9,
                "log_prob_threshold": -1.5,
                "compression_ratio_threshold": 2.8,
            }
            if self.multilingual:
                recovery_base["multilingual"] = True
            if self.initial_prompt and self.initial_prompt.strip():
                recovery_base["initial_prompt"] = self.initial_prompt.strip()[:800]
            recovery_kwargs = _filter_supported_transcribe_kwargs(model.transcribe, recovery_base)
            recovered_segs = 0
            for g0, g1 in gaps:
                pad_s = max(0.0, g0 - 0.5)
                pad_e = min(total_dur, g1 + 0.5)
                slice_samples = samples[
                    int(pad_s * WHISPER_SAMPLE_RATE) : int(pad_e * WHISPER_SAMPLE_RATE)
                ]
                if len(slice_samples) == 0:
                    continue
                try:
                    gap_raw, _ = model.transcribe(slice_samples, **recovery_kwargs)  # type: ignore[arg-type]
                    gap_drained = _drain_segments_with_timeout(
                        gap_raw,
                        self.stall_timeout_seconds,
                        first_timeout_seconds=self.stall_timeout_seconds * 2,
                    )
                except Exception as exc:  # noqa: BLE001 - gap recovery must fail open
                    log.warning(
                        "Vocal gap recovery skipped for %.1fs-%.1fs (%s).",
                        g0,
                        g1,
                        exc,
                    )
                    continue
                for gseg in filter_hallucinated_segments(gap_drained):
                    gs = round(pad_s + float(getattr(gseg, "start", 0.0)), 3)
                    ge = round(pad_s + float(getattr(gseg, "end", 0.0)), 3)
                    mid = 0.5 * (gs + ge)
                    if mid < g0 or mid > g1:
                        continue
                    g_words = [
                        Word(
                            word=w.word,
                            start=round(pad_s + float(w.start), 3),
                            end=round(pad_s + float(w.end), 3),
                        )
                        for w in (getattr(gseg, "words", None) or [])
                        if (getattr(w, "word", None) or "").strip()
                        and g0 <= (pad_s + 0.5 * (float(w.start) + float(w.end))) <= g1
                    ]
                    g_text = (getattr(gseg, "text", None) or "").strip()
                    if len(collapse_word_repetitions(g_words)) < len(g_words):
                        g_text = collapse_repetitions(g_text)
                    if g_text:
                        segments.append(TranscriptSegment(text=g_text, start=gs, end=ge))
                        recovered_segs += 1
                    words.extend(g_words)
            if recovered_segs:
                log.info(
                    "Recovered %d transcript segment(s) across %d dropped vocal gap(s).",
                    recovered_segs,
                    len(gaps),
                )
                segments.sort(key=lambda s: (s.start, s.end))
                words.sort(key=lambda w: (w.start, w.end))

        words = collapse_word_repetitions(words)
        return Transcript(
            segments=segments,
            words=words,
            language=detected_lang,
            multilingual=self.multilingual,
        )


def _voice_tag_map(turns: list[VocalTurn] | None) -> dict[str, str]:
    """Map diarized voice ids ('voice_1', 'voice_2', 'both') to human section tags."""
    if not turns:
        return {}
    voices = list(dict.fromkeys(t.voice for t in turns))
    solo_voices = [v for v in voices if v != BOTH_VOICES]
    if len(solo_voices) < 2:
        return {}
    mapping = {voice: f"Singer {idx}" for idx, voice in enumerate(solo_voices, start=1)}
    if BOTH_VOICES in voices:
        mapping[BOTH_VOICES] = "Both"
    return mapping


def segment_speaker_label(start: float, end: float, turns: list[VocalTurn] | None) -> str | None:
    """Return 'Singer 1' / 'Singer 2' / 'Both' for ``[start, end]`` when multi-voice turns exist."""
    tag_map = _voice_tag_map(turns)
    if not tag_map or not turns:
        return None
    overlap_by_voice: dict[str, float] = {}
    for turn in turns:
        shared = turn.overlap(start, end)
        if shared > 0:
            overlap_by_voice[turn.voice] = overlap_by_voice.get(turn.voice, 0.0) + shared
    if not overlap_by_voice:
        return None
    best_voice = max(overlap_by_voice.items(), key=lambda pair: pair[1])[0]
    return tag_map.get(best_voice)


def format_transcript_as_lyrics(
    segments: list[TranscriptSegment],
    pause_threshold: float = 3.0,
    vocal_turns: list[VocalTurn] | None = None,
) -> str:
    """Turn timestamped transcript segments into `[Section]`-tagged lyrics text."""
    cleaned = [seg for seg in segments if seg.text.strip()]
    if not cleaned:
        return "[Instrumental]\n"

    first_speaker = segment_speaker_label(cleaned[0].start, cleaned[0].end, vocal_turns)
    sections: list[tuple[str | None, list[str]]] = [(first_speaker, [cleaned[0].text.strip()])]
    prev_end = cleaned[0].end
    for seg in cleaned[1:]:
        speaker = segment_speaker_label(seg.start, seg.end, vocal_turns)
        prev_speaker = sections[-1][0]
        speaker_changed = (
            speaker is not None and prev_speaker is not None and speaker != prev_speaker
        )
        if seg.start - prev_end >= pause_threshold or speaker_changed:
            sections.append((speaker, [seg.text.strip()]))
        else:
            if prev_speaker is None and speaker is not None:
                sections[-1] = (speaker, sections[-1][1])
            sections[-1][1].append(seg.text.strip())
        prev_end = max(prev_end, seg.end)

    blocks = []
    for idx, (speaker, lines) in enumerate(sections, start=1):
        header = f"[Section {idx}: {speaker}]" if speaker else f"[Section {idx}]"
        blocks.append(f"{header}\n" + "\n".join(lines))
    return "\n\n".join(blocks) + "\n"


_STRUCTURAL_SECTION_WORDS = frozenset(
    {
        # English
        "intro",
        "verse",
        "pre-chorus",
        "prechorus",
        "pre",
        "pré",
        "chorus",
        "post-chorus",
        "postchorus",
        "post",
        "pós",
        "pos",
        "hook",
        "big",
        "refrain",
        "bridge",
        "outro",
        "interlude",
        "instrumental",
        "solo",
        "break",
        "breakdown",
        "mambo",
        "soneo",
        "montuno",
        "drop",
        "build",
        "buildup",
        "build-up",
        "rebuild",
        "re-build",
        "cooldown",
        "cool-down",
        "climax",
        "pause",
        "stop",
        "silence",
        "scream",
        "chant",
        "melody",
        "melodic",
        "tag",
        "coda",
        "spoken",
        "adlib",
        "ad-lib",
        "adlibs",
        "ad-libs",
        "rap",
        "fade",
        "ending",
        "end",
        "part",
        "section",
        "final",
        "reprise",
        "repeat",
        "repeated",
        "again",
        "vamp",
        "turnaround",
        "soft",
        "loud",
        "quiet",
        "whisper",
        "whispered",
        "acoustic",
        "heavy",
        "stripped",
        "building",
        "calm",
        "intense",
        "acapella",
        "capella",
        "fast",
        "slow",
        "high",
        "low",
        "deep",
        "hype",
        "emotional",
        "softly",
        "gently",
        "out",
        "in",
        "up",
        "down",
        "lead",
        "backing",
        "backup",
        "vocal",
        "vocals",
        "vox",
        # Romance (Spanish, Portuguese, French, Italian)
        "introducción",
        "introducao",
        "introdução",
        "introduzione",
        "verso",
        "estrofa",
        "estrofe",
        "couplet",
        "strophe",
        "pre-coro",
        "precoro",
        "pre-estribillo",
        "pré-refrão",
        "pre-refrao",
        "pré-refrain",
        "coro",
        "estribillo",
        "refrão",
        "refrao",
        "ritornello",
        "post-coro",
        "pós-refrão",
        "pos-refrao",
        "puente",
        "ponte",
        "pont",
        "interludio",
        "intermède",
        "intermede",
        "salida",
        "cierre",
        "hablado",
        "parlé",
        "parle",
        # Germanic / Nordic / Polish / Turkish / Indonesian
        "vers",
        "refräng",
        "omkvæd",
        "refrein",
        "refren",
        "zwrotka",
        "mostek",
        "brücke",
        "brucke",
        "vorspiel",
        "zwischenspiel",
        "nachspiel",
        "giriş",
        "kıta",
        "nakarat",
        "köprü",
        "çıkış",
        "bait",
        "reff",
        # Slavic (Russian)
        "интро",
        "вступление",
        "куплет",
        "предприпев",
        "припев",
        "бридж",
        "проигрыш",
        "соло",
        "аутро",
        "концовка",
        # Japanese
        "イントロ",
        "メロ",
        "aメロ",
        "bメロ",
        "cメロ",
        "dメロ",
        "プレサビ",
        "サビ",
        "大サビ",
        "ラスサビ",
        "落ちサビ",
        "間奏",
        "前奏",
        "後奏",
        "アウトロ",
        "ブリッジ",
        "フック",
        "ラップ",
        "セリフ",
        "パート",
        "コーラス",
        # Chinese (Simplified & Traditional)
        "主歌",
        "导歌",
        "導歌",
        "预副歌",
        "預副歌",
        "副歌",
        "间奏",
        "桥段",
        "橋段",
        "尾奏",
        "结尾",
        "結尾",
        "说唱",
        "說唱",
        "独白",
        "獨白",
        "段",
        # Korean
        "인트로",
        "전주",
        "절",
        "프리코러스",
        "코러스",
        "후렴",
        "후렴구",
        "브릿지",
        "브리지",
        "간주",
        "아웃트로",
        "후주",
        "랩",
        "내레이션",
        "마지막",
        # Arabic & Hindi
        "مقدمة",
        "مقطع",
        "لازمة",
        "كورال",
        "خاتمة",
        "موسيقى",
        "मुखड़ा",
        "अंतरा",
    }
)
_ENSEMBLE_SECTION_WORDS = frozenset(
    {
        "duet",
        "dueto",
        "duo",
        "dúo",
        "both",
        "ambos",
        "beide",
        "tous",
        "tous les deux",
        "juntos",
        "ensemble",
        "zusammen",
        "insieme",
        "together",
        "unison",
        "all",
        "todos",
        "everyone",
        "choir",
        "group",
        "вместе",
        "оба",
        "дуэт",
        "хор",
        "二人",
        "ふたり",
        "全員",
        "みんなで",
        "合唱",
        "合",
        "함께",
        "같이",
        "듀엣",
        "떼창",
    }
)

# Ensemble cues compose from single words instead of enumerating every phrase: a cue such as
# "Full Band Unison", "All Members", "Both Voices" or "Unison Finale" names the whole cast when
# its remaining words are ensemble words, group nouns, or "full" next to a group noun.
_ENSEMBLE_GROUP_NOUNS = frozenset(
    {"band", "cast", "members", "voices", "vocals", "singers", "crew"}
)
_ENSEMBLE_FILLER_WORDS = frozenset({"in", "the", "and", "finale"})


def _is_ensemble_cue_words(words: Sequence[str]) -> bool:
    """True when the casefolded cue ``words`` name the whole ensemble (see note above)."""
    if not words:
        return False
    if " ".join(words) in _ENSEMBLE_SECTION_WORDS:
        return True
    tokens = [w for w in words if w not in _ENSEMBLE_FILLER_WORDS]
    if not tokens:
        return False
    has_ensemble_word = any(w in _ENSEMBLE_SECTION_WORDS for w in tokens)
    has_full_group = "full" in tokens and any(w in _ENSEMBLE_GROUP_NOUNS for w in tokens)
    return (has_ensemble_word or has_full_group) and all(
        w in _ENSEMBLE_SECTION_WORDS or w in _ENSEMBLE_GROUP_NOUNS or w == "full" for w in tokens
    )


_ENGLISH_DESIGNATOR_WORDS = frozenset(
    {"male", "female", "man", "woman", "boy", "girl", "guy", "lady", "he", "she", "him", "her"}
)
_LOW_FOREIGN_DESIGNATORS = frozenset(
    {
        "hombre",
        "chico",
        "homme",
        "garçon",
        "garcon",
        "mann",
        "ragazzo",
        "мужчина",
        "парень",
        "男",
        "男声",
        "男聲",
        "男性",
        "남",
        "남자",
        "남성",
    }
)
_HIGH_FOREIGN_DESIGNATORS = frozenset(
    {
        "mujer",
        "chica",
        "femme",
        "fille",
        "frau",
        "ragazza",
        "женщина",
        "девушка",
        "女",
        "女声",
        "女聲",
        "女性",
        "여",
        "여자",
        "여성",
    }
)
_DESIGNATOR_WORDS = _ENGLISH_DESIGNATOR_WORDS | _LOW_FOREIGN_DESIGNATORS | _HIGH_FOREIGN_DESIGNATORS
_ENGLISH_NUMBERED_DESIGNATORS = frozenset(
    {"singer", "voice", "vocalist", "vocal", "vocals", "rapper", "character", "performer"}
)
_FOREIGN_NUMBERED_DESIGNATORS = frozenset(
    {
        "cantante",
        "voz",
        "chanteur",
        "chanteuse",
        "voix",
        "sänger",
        "sanger",
        "stimme",
        "певец",
        "певица",
        "голос",
        "歌手",
        "ボーカル",
        "シンガー",
        "가수",
        "보컬",
    }
)
_NUMBERED_DESIGNATORS = _ENGLISH_NUMBERED_DESIGNATORS | _FOREIGN_NUMBERED_DESIGNATORS
_COMPACT_NUMBERED_RE = re.compile(r"^([^\W\d_]+)(\d+)$")
# A section word's leading ordinal ("2", "第2番"); trailing numerals are stripped separately in
# ``_strip_section_affixes``. A ``[...]+$`` regex alternative was retried from every character of
# a numeral run, so a long one took quadratic time.
_SECTION_ORDINAL_RE = re.compile(r"^(?:第?[0-9一二三四五六七八九十]+番?|\d+)")
_SECTION_TRAILING_NUMERALS = "0123456789一二三四五六七八九十"
_JP_MELO_RE = re.compile(r"^[a-z]メロ$")
# Long blank stretches in a section label must stay linear (they were cubic). The singer split
# carries no whitespace of its own: every part it yields is stripped by its caller. The patterns
# that look for their first match open with ``(?<!\s)`` so a search tries a whitespace run once,
# from its first character, rather than again from every space in it, and adjacent optional runs
# (``\s*[(]?\s*``) are folded into one. That first match is unchanged: anything that matches from
# inside a run also matches from the run's start, which is further left.
_SINGER_SPLIT = re.compile(
    r"&|\+|/|・|、|\b(?:and|y|e|et|und|и)\b",
    flags=re.IGNORECASE,
)
_REPEAT_MARKER = re.compile(
    r"(?<!\s)\s*(?:[(\[【]\s*)?(?:x|×)\s*\d+\s*(?:[)\]】]\s*)?$", flags=re.IGNORECASE
)
_BRACKETED_CUE = re.compile(r"^(.*?)(?<!\s)\s*[(\[【]([^()\[\]【】]+)[)\]】]\s*$")
_DASH_SPLIT = re.compile(r"(?<!\s)\s+[-—–]\s+")
# Pre-chorus and post-chorus equivalents excluded before checking hook/chorus markers.
_NON_HOOK_CHORUS_RE = re.compile(
    r"(?:\b(?:pre|post|pré|pós|pos)[\s-]?"
    r"(?:chorus|coro|estribillo|refrão|refrao|refrain|refren|refrein)\b"
    r"|\bпредприпев\b|プレサビ|预副歌|預副歌|导歌|導歌|프리코러스)",
    flags=re.IGNORECASE,
)
_HOOK_SECTION_RE = re.compile(
    r"(?:\b(?:chorus|hook|refrain|estribillo|coro|refrão|refrao|ritornello|"
    r"refren|refrein|refräng|omkvæd|nakarat|reff|припев|كورال|لازمة)\b"
    r"|サビ|フック|副歌|후렴|코러스|मुखड़ा)",
    flags=re.IGNORECASE,
)


_HYPHEN_TRANS = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2212": "-"})
_NON_SINGER_CUE_WORDS = frozenset(
    {
        # Languages often noted in Suno section headers (e.g. "[Chorus: English, then Mandarin]")
        "english",
        "french",
        "spanish",
        "mandarin",
        "cantonese",
        "chinese",
        "korean",
        "japanese",
        "indonesian",
        "malay",
        "portuguese",
        "italian",
        "german",
        "tagalog",
        "filipino",
        "arabic",
        "hindi",
        "russian",
        # Instruments, arrangement, and vocal delivery cues (e.g. "[Breakdown: Piano, airy pad]")
        "piano",
        "guitar",
        "drums",
        "strings",
        "pads",
        "synth",
        "synths",
        "supersaw",
        "supersaws",
        "arpeggio",
        "bass",
        "kick",
        "snare",
        "riser",
        "percussion",
        "cello",
        "violin",
        "horns",
        "brass",
        "sub",
        "explosive",
        "tender",
        "husky",
        "raw",
        "pleading",
        "restrained",
        "sparse",
        "fragile",
        "very",
        "bare",
        "rising",
        "full",
        "production",
        "energy",
        "volume",
        "maximum",
        "biggest",
        "atmospheric",
        "filtered",
        "stacked",
        "harmony",
        "harmonies",
        "echoes",
        "half-spoken",
        "half-time",
        "stop-time",
        "cappella",
        "modern",
        "hybrid",
        "camera",
        "shutter",
        "only",
        "begins",
        "returns",
        "continue",
        "swell",
        "slows",
        "tempo",
        "key",
        "change",
        "genre",
        "mood",
        "medium",
        "medium-high",
        "medium-low",
        "guilty",
        "rapid",
        "staccato",
        "assertive",
        "measured",
        "solemn",
        "chaotic",
        "rhythmic",
        "laugh",
        "laughs",
        "giggle",
        "snap",
        "snaps",
        "shout",
        "shouts",
        "clap",
        "claps",
        "handclaps",
        "hit",
        "hits",
        "ends",
        "crowd",
        "fading",
        "vocalise",
        "sound",
        "effect",
    }
)


def is_hook_section(section: str | None) -> bool:
    """True for chorus/hook sections across languages, excluding pre-chorus and post-chorus."""
    if not section:
        return False
    norm = unicodedata.normalize("NFKC", section).translate(_HYPHEN_TRANS)
    cleaned = _NON_HOOK_CHORUS_RE.sub("", norm)
    return bool(_HOOK_SECTION_RE.search(cleaned))


def _strip_section_affixes(word: str) -> str:
    leading = _SECTION_ORDINAL_RE.match(word)
    stripped = (word[leading.end() :] if leading else word).rstrip(_SECTION_TRAILING_NUMERALS)
    return "メロ" if _JP_MELO_RE.match(stripped) else stripped


def _is_word_structural(word: str) -> bool:
    stripped = _strip_section_affixes(word)
    if not stripped:
        return False
    if stripped in _STRUCTURAL_SECTION_WORDS:
        return True
    if "-" in stripped:
        parts = [_strip_section_affixes(p) for p in stripped.split("-") if p]
        return bool(parts) and all(p in _STRUCTURAL_SECTION_WORDS for p in parts)
    return False


def _canonical_designator(words: list[str]) -> str:
    if all(w in _LOW_FOREIGN_DESIGNATORS for w in words):
        return "male"
    if all(w in _HIGH_FOREIGN_DESIGNATORS for w in words):
        return "female"
    return " ".join(words)


def _is_structural(words: list[str]) -> bool:
    core = [w for w in words if _strip_section_affixes(w)]
    return bool(core) and all(_is_word_structural(w) for w in core)


def _looks_like_name(text: str) -> bool:
    return all(w[:1].isupper() for w in text.split())


def _unwrap_designator_dash(cue: str) -> str:
    """Resolve a ``'<role> - <detail>'`` cue to the singers it actually names.

    Upper-case member names after a pure gender/ensemble role (the K-pop/Suno convention,
    ``'Female - LINA'``, ``'Both - JAE & MISO'``) unwrap to those members. Any other detail —
    a delivery note such as ``'Female - Breathy'``, ``'Male - Powerful'`` or ``'Both - Quiet'`` —
    keeps the role, so a capitalized adjective is never mistaken for a new singer.
    """
    if not _DASH_SPLIT.search(cue):
        return cue
    lhs, rhs = _DASH_SPLIT.split(cue, maxsplit=1)
    lhs_words = lhs.casefold().split()
    lhs_is_role = bool(lhs_words) and (
        _is_ensemble_cue_words(lhs_words) or all(w in _DESIGNATOR_WORDS for w in lhs_words)
    )
    if not lhs_is_role:
        return cue
    rhs_clean = rhs.strip()
    if rhs_clean.isupper() and singers_in_cue(
        rhs_clean, explicit=False, cased=True, allow_bare_names=True
    ):
        return rhs_clean
    return lhs.strip()


_INSTRUMENTAL_PREFIX_WORDS = frozenset(
    {
        "instrumental",
        "interlude",
        "inst",
        "interludio",
        "intermède",
        "intermede",
        "zwischenspiel",
        "проигрыш",
        "間奏",
        "间奏",
        "간주",
        "موسيقى",
    }
)


def _has_instrumental_prefix(text: str) -> bool:
    tokens = "".join(ch if ch.isalnum() else " " for ch in text.casefold()).split()
    return any(_strip_section_affixes(w) in _INSTRUMENTAL_PREFIX_WORDS for w in tokens)


def _split_section_cue(label: str) -> tuple[str, bool, bool]:
    """Return ``(cue, explicit, after_structural_dash)`` for ``label``."""
    norm = unicodedata.normalize("NFKC", label.strip().strip(_BIDI_AND_BOM)).translate(
        _HYPHEN_TRANS
    )
    norm = _REPEAT_MARKER.sub("", norm)
    wrapped = False
    bracketed = _BRACKETED_CUE.match(norm)
    if bracketed:
        prefix = bracketed.group(1).strip()
        inner = bracketed.group(2).strip()
        if prefix:
            if _has_instrumental_prefix(prefix):
                return "", False, False
            return _unwrap_designator_dash(inner), True, False
        norm = inner
        wrapped = True
    if ":" in norm:
        lhs, rhs = norm.split(":", 1)
        lhs_words = [w for w in lhs.casefold().split() if w]
        if _has_instrumental_prefix(lhs) or (
            lhs_words and all(w in _NON_SINGER_CUE_WORDS for w in lhs_words)
        ):
            return "", False, False
        return _unwrap_designator_dash(rhs.strip()), True, False
    if _DASH_SPLIT.search(norm):
        lhs, rhs = _DASH_SPLIT.split(norm, maxsplit=1)
        if _has_instrumental_prefix(lhs):
            return "", False, False
        lhs_structural = _is_structural(lhs.casefold().split())
        if lhs_structural:
            return rhs.strip(), False, True
        unwrapped = _unwrap_designator_dash(norm)
        return (unwrapped if unwrapped != norm else lhs.strip()), False, False
    if _has_instrumental_prefix(norm):
        return "", False, False
    return norm, wrapped, False


def section_cue(label: str) -> tuple[str, bool]:
    """Split a section label into its performer cue and whether that cue was explicit."""
    cue, explicit, _ = _split_section_cue(label)
    return cue, explicit


def _has_bicameral_letters(text: str) -> bool:
    return any(ch.isalpha() and ch.casefold() != ch.upper() for ch in text)


def split_singer_list_parts(text: str) -> list[str]:
    """Split a singer-list clause on conjunctions/delimiters (``&``, ``+``, ``/``, ``and``, ...)."""
    return [
        cleaned
        for raw in _SINGER_SPLIT.split(text)
        if (cleaned := _REPEAT_MARKER.sub("", raw.strip()).strip())
    ]


def _parse_singer_segment(
    segment: str,
    *,
    explicit: bool,
    cased: bool,
    allow_bare_names: bool = True,
    allow_ensemble: bool = True,
) -> tuple[set[str] | None, bool]:
    """Parse one comma-free cue segment into ``(singers_or_none, all_parts_valid)``."""
    singers: set[str] = set()
    parts = split_singer_list_parts(segment)
    if not parts:
        return singers, False
    all_valid = True
    for part in parts:
        words = part.casefold().split()
        if _is_ensemble_cue_words(words):
            if allow_ensemble:
                return None, True
            all_valid = False
            continue
        if len(words) == 1:
            compact = _COMPACT_NUMBERED_RE.match(words[0])
            if compact and compact.group(1) in _NUMBERED_DESIGNATORS:
                role = (
                    compact.group(1)
                    if compact.group(1) in _ENGLISH_NUMBERED_DESIGNATORS
                    else "singer"
                )
                singers.add(f"{role} {compact.group(2)}")
                continue
        if (
            len(words) == 2
            and words[0] in _NUMBERED_DESIGNATORS
            and (words[1].isdigit() or (len(words[1]) == 1 and words[1].isalpha()))
        ):
            role = words[0] if words[0] in _ENGLISH_NUMBERED_DESIGNATORS else "singer"
            singers.add(f"{role} {words[1]}")
            continue
        if (
            len(words) == 3
            and words[0] in _DESIGNATOR_WORDS
            and words[1] in _NUMBERED_DESIGNATORS
            and (words[2].isdigit() or (len(words[2]) == 1 and words[2].isalpha()))
        ):
            gender = _canonical_designator([words[0]])
            role = words[1] if words[1] in _ENGLISH_NUMBERED_DESIGNATORS else "singer"
            singers.add(f"{gender} {role} {words[2]}")
            continue
        core = [_strip_section_affixes(w) for w in words]
        core = [w for w in core if w]
        if not core:
            all_valid = False
            continue
        if any(_is_word_structural(w) for w in words):
            rest = [
                _strip_section_affixes(w)
                for w in words
                if not _is_word_structural(w) and _strip_section_affixes(w)
            ]
            if rest and all(w in _DESIGNATOR_WORDS for w in rest):
                singers.add(_canonical_designator(rest))
            else:
                all_valid = False
            continue
        if all(w in _DESIGNATOR_WORDS for w in core):
            singers.add(_canonical_designator(core))
            continue
        if any(w in _NON_SINGER_CUE_WORDS for w in core):
            all_valid = False
            continue
        if len(core) > 3 or any(w.isdigit() for w in words):
            all_valid = False
            continue
        if explicit:
            # In a mixed-case header like "[Bridge: bare percussion]", lowercase Latin phrases are
            # stage directions rather than proper names; unicameral scripts (CJK/Kana/Hangul) pass.
            if cased and _has_bicameral_letters(part) and not _looks_like_name(part):
                all_valid = False
                continue
            singers.add(" ".join(core))
        elif allow_bare_names and cased and _looks_like_name(part):
            singers.add(" ".join(core))
        else:
            all_valid = False
    return singers, all_valid


def singers_in_cue(
    cue: str,
    *,
    explicit: bool,
    cased: bool,
    allow_bare_names: bool = True,
) -> set[str] | None:
    """Performer keys named by one section cue, or ``None`` when the cue names an ensemble."""
    segments = [seg.strip() for seg in cue.split(",")]
    head = segments[0] if segments else ""
    head_norm = " ".join(head.casefold().replace("&", " and ").replace("-", " ").split())
    if head_norm == "call and response":
        return set()
    first, _ = _parse_singer_segment(
        head, explicit=explicit, cased=cased, allow_bare_names=allow_bare_names
    )
    if first is None:
        return None
    singers = set(first)
    # Consume comma-separated singer continuations ("A, B and C" / "A, B, and C") while
    # stopping immediately at trailing performance notes (", turning gently to Ned", ", softly").
    if singers:
        for seg in segments[1:]:
            if not seg:
                continue
            extra, all_valid = _parse_singer_segment(
                seg,
                explicit=explicit,
                cased=cased,
                allow_bare_names=allow_bare_names,
                allow_ensemble=False,
            )
            if all_valid and extra:
                singers.update(extra)
            else:
                break
    return singers


def section_singers(label: str | None) -> set[str] | None:
    """Performer keys named by ``label`` (empty if none, ``None`` for ensemble cues)."""
    if not label or not label.strip():
        return set()
    cleaned = unicodedata.normalize("NFKC", label.strip().strip(_BIDI_AND_BOM)).translate(
        _HYPHEN_TRANS
    )
    cue, explicit, after_structural_dash = _split_section_cue(cleaned)
    if not cue:
        return set()
    return singers_in_cue(
        cue,
        explicit=explicit,
        cased=cleaned != cleaned.casefold(),
        allow_bare_names=not after_structural_dash,
    )


_OPEN_TO_CLOSE_BRACKET = {"[": "]", "［": "］", "【": "】"}


def _split_lyric_lines_joining_tags(text: str) -> list[str]:
    """Split lyric text into lines, rejoining bracketed section tags wrapped across lines."""
    raw_lines = text.lstrip("\ufeff").splitlines()
    joined: list[str] = []
    i = 0
    n = len(raw_lines)
    while i < n:
        stripped = raw_lines[i].strip()
        cleaned = stripped.strip(_BIDI_AND_BOM).strip()
        if cleaned and cleaned[0] in _OPEN_TO_CLOSE_BRACKET:
            closer = _OPEN_TO_CLOSE_BRACKET[cleaned[0]]
            if closer not in cleaned:
                buf = [cleaned]
                k = i + 1
                closed = False
                while k < n and len(buf) < 5:
                    nxt = raw_lines[k].strip().strip(_BIDI_AND_BOM).strip()
                    if not nxt:
                        break
                    buf.append(nxt)
                    if closer in nxt:
                        closed = True
                        break
                    k += 1
                if closed:
                    joined.append(" ".join(buf))
                    i = k + 1
                    continue
        joined.append(raw_lines[i])
        i += 1
    return joined


def extract_section_tags(text: str) -> list[str]:
    """Return every ``[Section]`` header in ``text`` in order, including empty/instrumental ones."""
    tags: list[str] = []
    for raw in _split_lyric_lines_joining_tags(text):
        cleaned = raw.strip().strip(_BIDI_AND_BOM).strip()
        if not cleaned:
            continue
        match = _SECTION_TAG.match(cleaned)
        if match:
            tag = next((g for g in match.groups() if g is not None), "").strip()
            tag = tag.strip(_BIDI_AND_BOM).strip()
            if tag:
                tags.append(tag)
            continue
        # Handle tag-only lines with chained bracket tags (e.g. "[Drop] [Heavy Bass]").
        rem = cleaned
        chained: list[str] = []
        for _ in range(8):
            m_inline = _INLINE_CUE_TAG.match(rem)
            if not m_inline:
                break
            cue = next((g for g in m_inline.groups()[:3] if g is not None), "").strip()
            cue = cue.strip(_BIDI_AND_BOM).strip()
            if cue:
                chained.append(cue)
            rem = m_inline.group(4).strip().strip(_BIDI_AND_BOM).strip()
            m_tail = _SECTION_TAG.match(rem)
            if m_tail:
                tail_cue = next((g for g in m_tail.groups() if g is not None), "").strip()
                tail_cue = tail_cue.strip(_BIDI_AND_BOM).strip()
                if tail_cue:
                    chained.append(tail_cue)
                tags.extend(chained)
                break
    return tags


def extract_inline_cue_tags(text: str) -> list[str]:
    """Return leading inline bracket delivery cues on sung lines (e.g. ``[Screamed] line``)."""
    cues: list[str] = []
    for raw in _split_lyric_lines_joining_tags(text):
        cleaned = raw.strip().strip(_BIDI_AND_BOM).strip()
        if not cleaned or _SECTION_TAG.match(cleaned):
            continue
        rem = cleaned
        line_cues: list[str] = []
        for _ in range(8):
            m_inline = _INLINE_CUE_TAG.match(rem)
            if not m_inline:
                break
            cue = next((g for g in m_inline.groups()[:3] if g is not None), "").strip()
            cue = cue.strip(_BIDI_AND_BOM).strip()
            if cue:
                line_cues.append(cue)
            rem = m_inline.group(4).strip().strip(_BIDI_AND_BOM).strip()
            if _SECTION_TAG.match(rem):
                # Tag-only chained line: already returned by extract_section_tags.
                line_cues.clear()
                break
        if line_cues and rem:
            cues.extend(line_cues)
    return cues


_MAX_MARKER_BYTES = 64 * 1024


def inferred_lyrics_marker(lyrics_path: Path) -> Path:
    """Sidecar recording that ``mvd prepare`` derived this file (lyrics.txt or style.md)."""
    return lyrics_path.with_name(f".{lyrics_path.name}.inferred.json")


def _lyrics_digest(text: str) -> str:
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def inferred_lyrics_marker_text(
    lyrics_text: str, *, source: str, file_name: str = "lyrics.txt"
) -> str:
    """Marker JSON for a file ``mvd prepare`` derived (``source``: 'llm' or 'heuristic')."""
    payload = {
        "source": source,
        "sha256": _lyrics_digest(lyrics_text),
        "note": f"Written by mvd prepare. Edit {file_name} and its contents count as your own.",
    }
    return json.dumps(payload, indent=2) + "\n"


def lyrics_tags_inferred(lyrics_path: Path | None, lyrics_text: str | None = None) -> bool:
    """True when ``lyrics_path`` is still exactly the file ``mvd prepare`` derived.

    Section/singer tags the user wrote (or edited) outweigh derived ones: once the file
    changes, the marker no longer matches and every tag in it counts as user-supplied.
    """
    return input_inferred(lyrics_path, lyrics_text)


def input_inferred(lyrics_path: Path | None, lyrics_text: str | None = None) -> bool:
    """True when a project input (lyrics.txt, style.md) is still exactly what prepare wrote."""
    if lyrics_path is None:
        return False
    marker = inferred_lyrics_marker(lyrics_path)
    try:
        info = marker.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_MARKER_BYTES:
            return False  # not a marker prepare wrote (a ~200-byte file); a FIFO would block
        recorded = json.loads(marker.read_text("utf-8")).get("sha256")
        text = lyrics_text if lyrics_text is not None else lyrics_path.read_text("utf-8-sig")
    except (OSError, UnicodeDecodeError, ValueError, AttributeError, RecursionError):
        return False
    return isinstance(recorded, str) and recorded == _lyrics_digest(text)


def labels_have_multiple_singers(labels: Iterable[str | None]) -> bool:
    """True when ``labels`` name two or more distinct singers or an ensemble cue."""
    singers: set[str] = set()
    for raw in labels:
        found = section_singers(raw)
        if found is None:
            return True
        singers |= found
    return len(singers) >= 2


_SECTION_MODIFIER_WORDS = frozenset(
    {"final", "main", "big", "first", "second", "third", "last", "soft", "quiet", "loud", "double"}
)
_ARRANGEMENT_NOTE_WORDS = _NON_SINGER_CUE_WORDS | frozenset(
    {
        "bpm",
        "bassline",
        "sidechain",
        "reverb",
        "echo",
        "melody",
        "ambience",
        "progression",
        "instrumentation",
        "pitch",
        "roll",
        "accelerating",
        "pluck",
        "trance",
        "festival",
        "euphoric",
        "soaring",
        "pulsing",
        "breathing",
        "drops",
        "fades",
        "opens",
        "wider",
        "peak",
        "power",
        "emotional",
        "massive",
        "ethereal",
        "uplifting",
    }
)


def _cue_head_words(tag: str) -> list[str]:
    """Casefolded words of ``tag`` before any ``:`` or dash qualifier."""
    norm = unicodedata.normalize("NFKC", tag).translate(_HYPHEN_TRANS)
    head = norm.split(":", 1)[0]
    head = _DASH_SPLIT.split(head, maxsplit=1)[0]
    words = [re.sub(r"^[^\w]+|[^\w]+$", "", w.casefold()) for w in head.split()]
    return [w for w in words if w]


# Words ``_STRUCTURAL_SECTION_WORDS`` accepts that describe delivery rather than a song part.
# Inline before a sung line ("[whispered] ...", "[soft vocals] ...") they must not open a section.
_DELIVERY_CUE_WORDS = frozenset(
    {
        "whisper",
        "whispered",
        "spoken",
        "hablado",
        "parle",
        "scream",
        "soft",
        "softly",
        "gently",
        "quiet",
        "loud",
        "calm",
        "heavy",
        "intense",
        "emotional",
        "fast",
        "slow",
        "high",
        "low",
        "deep",
        "hype",
        "melodic",
        "melody",
        "harmony",
        "acapella",
        "capella",
        "cappella",
        "acoustic",
        "stripped",
        "vocal",
        "vocals",
        "vox",
        "backing",
        "backup",
        "lead",
        "again",
        "repeat",
        "repeated",
        "adlib",
        "adlibs",
        "ad-lib",
        "ad-libs",
        "in",
        "out",
        "up",
        "down",
        "silence",
    }
)


def _names_a_section(words: list[str]) -> bool:
    """True when a cue starts like a song section (``Verse 2``, ``Final Chorus``)."""
    if not words:
        return False
    if _is_word_structural(words[0]):
        return True
    return words[0] in _SECTION_MODIFIER_WORDS and len(words) >= 2 and _is_word_structural(words[1])


def _opens_section(cue: str) -> bool:
    """True when an inline cue names a song part (``Verse 2``, ``Whispered Bridge``).

    Leading modifiers and delivery words are skipped; the next word must be a structural word
    that is not itself only a delivery cue, so ``[whispered] line`` keeps the current section.
    """
    for word in _cue_head_words(cue):
        core = _strip_section_affixes(word)
        if core in _DELIVERY_CUE_WORDS or core in _SECTION_MODIFIER_WORDS:
            continue
        return _is_word_structural(word)
    return False


def _is_arrangement_note(tag: str) -> bool:
    """True for Suno arrangement/delivery cues (e.g. '[Kick drops out]', '[Key Change]')."""
    if section_singers(tag) != set():
        return False
    if _opens_section(tag):
        return False
    words = _cue_head_words(tag)
    if not words:
        return False
    if len(words) >= 2 and any(w in _ARRANGEMENT_NOTE_WORDS for w in words):
        return True
    head_norm = " ".join(words)
    if head_norm in ("call response", "call and response", "a cappella"):
        return True
    return all(w in (_DELIVERY_CUE_WORDS | _NON_SINGER_CUE_WORDS) for w in words)


def strip_romanization_guides(text: str) -> str:
    """Drop parenthetical hyphenated Latin pronunciation guides on lines with non-Latin script."""
    if not any(is_syllabic_char(ch) or ord(ch) > 0x024F for ch in text):
        return text

    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        return "" if _HYPHENATED_TOKEN.search(inner) else match.group(0)

    return _ROMANIZATION_PAREN.sub(_replace, text)


_PRODUCTION_PAREN_TOKEN_RE = re.compile(
    r"\b(?:tempo|bpm|piano|drum|drums|snare|kick|bass|sub-bass|synth|strings|cello|violin|"
    r"violins|guitar|percussion|arpeggio|sidechain|sidechained|crescendo|decelerando|reverb|"
    r"instrumental|vocals?|beat|beats|drop|groove|harmonies|whispery|whispered|soaring|belted|"
    r"fades?|sparse|bars|stereo|toms|pad|pads|delivery|swell|swells|stripped|acoustic|electric|"
    r"chop|chops|breathy|rhythmic|wordless|pitched|noise|filtered)\b",
    re.IGNORECASE,
)


def _strip_production_parens(text: str) -> str:
    """Strip parenthetical Suno stage/arrangement directions while keeping sung adlibs."""

    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if re.match(r"^(?:tempo|instrumental)\b", inner, re.IGNORECASE):
            return ""
        if len(set(t.lower() for t in _PRODUCTION_PAREN_TOKEN_RE.findall(inner))) >= 2:
            return ""
        return match.group(0)

    cleaned = re.sub(r"\*?\(([^()]+)\)\*?", _replace, text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def parse_lyrics(text: str) -> list[LyricLine]:
    """Split lyrics into lines, turning ``[Chorus]``-style tags into section labels.

    Lines in parentheses are kept as lyrics (adlibs are sung and need timing too), while
    parenthetical Suno production/arrangement directions (e.g. ``(Strings swell, slow beat)``)
    are stripped. Inline leading cues are stripped from the sung text: singer cues such as
    ``[female voice 1] line`` are attached to the active section label, section names such as
    ``[Verse 1] line`` start a new section, and delivery cues such as ``[whispered] line`` leave
    the section unchanged.
    """
    lines: list[LyricLine] = []
    section: str | None = None
    base_section: str | None = None

    def _apply_standalone_tag(candidate: str) -> None:
        nonlocal section, base_section
        if _opens_section(candidate):
            section = candidate
            base_section = candidate.split(":", 1)[0].strip() or candidate
        elif section is not None and _is_arrangement_note(candidate):
            pass
        elif base_section is not None and section_singers(candidate) != set():
            # Standalone speaker cue inside an active section (e.g. "[Chorus]\n[Both]\n...")
            # qualifies the section rather than discarding "Chorus".
            section = f"{base_section}: {candidate}"
        else:
            section = candidate
            base_section = None

    for raw in _split_lyric_lines_joining_tags(text):
        stripped = raw.strip()
        if not stripped:
            continue
        cleaned_tag_line = stripped.strip(_BIDI_AND_BOM).strip()
        if not cleaned_tag_line:
            continue
        tag = _SECTION_TAG.match(cleaned_tag_line)
        if tag:
            matched = next((g for g in tag.groups() if g is not None), "")
            candidate = matched.strip().strip(_BIDI_AND_BOM).strip() or None
            if candidate is not None:
                _apply_standalone_tag(candidate)
            continue
        line_section = section
        line_text = stripped.strip("\ufeff")
        cur = cleaned_tag_line
        tag_only_line = False
        for _ in range(8):
            inline = _INLINE_CUE_TAG.match(cur)
            if not inline:
                break
            cue = next((g for g in inline.groups()[:3] if g is not None), "")
            cue = cue.strip().strip(_BIDI_AND_BOM).strip()
            rest = inline.group(4).strip()
            if not (cue and rest):
                break
            if _opens_section(cue):  # "[Verse 2] ..." or "[Verse 2: Singer 1] ..."
                section = cue
                base_section = cue.split(":", 1)[0].strip() or cue
                line_section = cue
            elif section_singers(cue) != set():
                # Swap any singer qualifier on the header ("Verse 1: Singer 1") for this one.
                base = base_section or (section.split(":", 1)[0].strip() if section else "")
                line_section = f"{base}: {cue}" if base else cue
            # Otherwise a delivery/production cue ("[whispered] ...", "[laughs] ..."):
            # drop it from the sung text without renaming the surrounding section.
            line_text = rest
            cur = rest.strip(_BIDI_AND_BOM).strip()
            tail_tag = _SECTION_TAG.match(cur)
            if tail_tag:
                # Chained tag-only line (e.g. "[Drop] [Heavy Bass]", "[Fade out] [End]").
                tail_cand = next((g for g in tail_tag.groups() if g is not None), "")
                tail_cand = tail_cand.strip().strip(_BIDI_AND_BOM).strip()
                if tail_cand:
                    _apply_standalone_tag(tail_cand)
                tag_only_line = True
                break
        if tag_only_line:
            continue
        line_text = _strip_production_parens(line_text)
        if not line_text or re.fullmatch(r"[\W_]+", line_text):
            continue
        lines.append(LyricLine(text=line_text, section=line_section))
    return lines


def is_syllabic_char(ch: str) -> bool:
    """True for unspaced or syllabic scripts tokenized per character/cluster."""
    cp = ord(ch)
    if cp < 0x0E00:
        return False
    in_range = (
        cp <= 0x109F  # 0x0E00..0x109F: Thai, Lao, Tibetan, Myanmar
        or 0x1780 <= cp <= 0x17FF  # Khmer
        or 0x3005 <= cp <= 0x3006  # CJK iteration marks (々, 〆)
        or 0x3040 <= cp <= 0x312F  # Hiragana, Katakana, Bopomofo
        or 0x31F0 <= cp <= 0x31FF  # Katakana phonetic extensions
        or 0x3400 <= cp <= 0x4DBF  # CJK Extension A
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0xAC00 <= cp <= 0xD7AF  # Hangul Syllables
        or 0xF900 <= cp <= 0xFAFF  # CJK Compatibility Ideographs
        or 0x20000 <= cp <= 0x323AF  # CJK Extensions B–H
    )
    return in_range and unicodedata.category(ch)[0] in ("L", "N")


def tokenize(text: str) -> list[str]:
    """Split lyric or transcript text into normalized tokens across any Unicode script."""
    cleaned = strip_romanization_guides(text)
    norm = unicodedata.normalize("NFKC", cleaned).translate(_IGNORED_TOKEN_CHARS).casefold()
    tokens: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        word = "".join(buf).strip("'")
        buf.clear()
        if word:
            tokens.append(word)

    i = 0
    n = len(norm)
    while i < n:
        ch = norm[i]
        if is_syllabic_char(ch):
            flush()
            end = i + 1
            while end < n and unicodedata.category(norm[end]).startswith("M"):
                end += 1
            tokens.append(norm[i:end])
            i = end
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N") or (cat[0] == "M" and buf) or (ch == "'" and buf):
            buf.append(ch)
        else:
            flush()
        i += 1
    flush()
    return tokens


def _sung_weight(text: str) -> int:
    """Estimated relative singing duration weight across single- and mixed-script lines."""
    total = 0
    for ch in unicodedata.normalize("NFKC", text):
        if ch.isspace() or unicodedata.category(ch).startswith("M"):
            continue
        total += 3 if is_syllabic_char(ch) else 1
    return max(1, total)


def load_or_transcribe_words(
    project: Project,
    *,
    transcriber: Transcriber | None = None,
) -> list[Word]:
    """Word timestamps from the configured JSON file, else an injected/default transcriber."""
    inputs = project.config.inputs
    if inputs.word_timestamps:
        ts_path = project.input_path(inputs.word_timestamps, "word_timestamps")
        try:
            raw = json.loads(ts_path.read_text("utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ConfigError(f"Could not parse word timestamps file {ts_path}: {exc}") from exc
        except RecursionError:
            raise ConfigError(
                f"Word timestamps file {ts_path} nests JSON too deeply to parse."
            ) from None
        if not isinstance(raw, list):
            raise ConfigError(
                f"Invalid word timestamps file {ts_path}: expected a JSON list of word objects."
            )
        try:
            return [Word.model_validate(item) for item in raw]
        except ValidationError as exc:
            raise ConfigError(f"Invalid word timestamps in {ts_path}:\n{exc}") from exc
    vocals_path = project.input_path(inputs.vocals, "vocals")
    active_transcriber = transcriber
    if active_transcriber is None:
        prepare_cfg = project.config.prepare
        if project.config.auto_tune:
            from mvdirector import tuning as tuning_mod

            lyrics_text, style_text = tuning_mod.read_optional_project_inputs(project)
            prepare_cfg, whisper_adjustments = tuning_mod.tune_prepare_config(
                project.config,
                lyrics_text=lyrics_text,
                style_text=style_text,
                title_hint=project.config.title,
            )
            for adj in whisper_adjustments:
                log.info(
                    "Auto-tuned %s: %r -> %r (%s)",
                    adj.key,
                    adj.current,
                    adj.recommended,
                    adj.reason,
                )
        vocab_hint: str | None = None
        if inputs.lyrics:
            lyrics_file = project.path(inputs.lyrics)
            if lyrics_file.is_file():
                try:
                    hint_text = lyrics_file.read_text("utf-8-sig")
                except (OSError, UnicodeDecodeError) as exc:
                    # Only a vocabulary hint: transcribe without it rather than crash.
                    log.warning(
                        "Ignoring unreadable lyrics file %s as a hint: %s", lyrics_file, exc
                    )
                    hint_text = ""
                from mvdirector import tuning as tuning_mod

                # The unmodified starter template's scaffold instructions are not the song's
                # words; as an initial prompt they would bias transcription toward them.
                if tuning_mod.is_starter_input_text(hint_text, "lyrics.txt"):
                    hint_text = ""
                parsed_hint = parse_lyrics(hint_text) if hint_text else []
                if parsed_hint:
                    vocab_hint = build_stratified_vocab_hint(parsed_hint, max_chars=800) or None
        active_transcriber = WhisperTranscriber(
            model_size=prepare_cfg.whisper_model,
            language=prepare_cfg.whisper_language,
            multilingual=prepare_cfg.whisper_multilingual,
            initial_prompt=vocab_hint,
            stall_timeout_seconds=prepare_cfg.whisper_stall_timeout_seconds,
        )
    try:
        return active_transcriber.transcribe(vocals_path).words
    except ConfigError as exc:
        log.warning(
            "%s Lyric timings will be estimated from vocal activity.",
            exc,
        )
        return []
    except Exception as exc:  # noqa: BLE001 - alignment is an enhancement; never block analysis
        log.warning(
            "Transcription failed (%s: %s); lyric timings will be estimated from vocal activity.",
            type(exc).__name__,
            exc,
        )
        return []


def _line_primary_script(text: str) -> str:
    """Return the dominant Unicode script prefix for a lyric line (for stratified sampling)."""
    counts: dict[str, int] = {}
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if not name:
            continue
        head = name.split(" ", 1)[0]
        if head in ("HIRAGANA", "KATAKANA"):
            head = "KANA"
        counts[head] = counts.get(head, 0) + 1
    if not counts:
        return "OTHER"
    return max(counts.items(), key=lambda item: item[1])[0]


def build_stratified_vocab_hint(lines: Sequence[LyricLine], max_chars: int = 800) -> str:
    """Build a Whisper ``initial_prompt`` hint representing all scripts/sections across the song.

    For short songs, returns the full joined lyrics. For longer or N-language tracks, ensures
    every distinct Unicode script and evenly spaced timeline positions are represented within
    ``max_chars`` instead of truncating strictly to the opening lines or letting a single
    oversized line starve later scripts.
    """
    texts = [" ".join(ln.text.split()) for ln in lines if ln.text and ln.text.strip()]
    if not texts or max_chars <= 0:
        return ""
    joined = " ".join(texts)
    if len(joined) <= max_chars:
        return joined

    # 1. Guarantee representation for every distinct script present in the song, capping each
    #    script's representative snippet so one huge unformatted line cannot starve other scripts.
    script_first_idx: list[int] = []
    seen_scripts: set[str] = set()
    for idx, text in enumerate(texts):
        script = _line_primary_script(text)
        if script not in seen_scripts:
            seen_scripts.add(script)
            script_first_idx.append(idx)

    n_scripts = max(1, len(script_first_idx))
    # Reserve proportional budget per distinct script so every script fits inside max_chars.
    per_script_cap = max(24, (max_chars - n_scripts) // n_scripts)
    snippets: dict[int, str] = {}
    used_chars = 0
    for idx in script_first_idx:
        raw = texts[idx]
        snippet = raw[:per_script_cap].rstrip() if len(raw) > per_script_cap else raw
        addition = len(snippet) + (1 if snippets else 0)
        if used_chars + addition > max_chars:
            remaining = max_chars - used_chars - (1 if snippets else 0)
            if remaining <= 0:
                break
            snippet = snippet[:remaining].rstrip()
            if not snippet:
                break
            addition = len(snippet) + (1 if snippets else 0)
        snippets[idx] = snippet
        used_chars += addition

    # 2. Fill remaining budget by sampling evenly across the song timeline (start -> middle -> end).
    total = len(texts)
    max_extra_line = max(40, max_chars // 4)
    for buckets in (8, 16, 32, total):
        if used_chars >= max_chars:
            break
        step = max(1, total // max(1, buckets))
        for idx in range(0, total, step):
            if idx in snippets:
                continue
            raw = texts[idx]
            snippet = raw[:max_extra_line].rstrip() if len(raw) > max_extra_line else raw
            addition = len(snippet) + (1 if snippets else 0)
            if used_chars + addition > max_chars:
                continue
            snippets[idx] = snippet
            used_chars += addition
            if used_chars >= max_chars:
                break

    selected = " ".join(snippets[i] for i in sorted(snippets))
    if len(selected) <= max_chars:
        return selected
    return selected[:max_chars].rstrip()


def _fold_alignment_token(token: str) -> str:
    """Normalize accents/diacritics and case for fuzzy multilingual alignment fallback."""
    decomposed = unicodedata.normalize("NFKD", token)
    stripped = "".join(ch for ch in decomposed if not unicodedata.category(ch).startswith("M"))
    return stripped.casefold()


def _char_trigrams(text: str) -> set[str]:
    """Return character 3-grams (or 2-grams/chars for short scripts) for fast O(1) pre-filtering."""
    compact = text.replace(" ", "")
    if len(compact) < 3:
        return set(compact)
    return {compact[i : i + 3] for i in range(len(compact) - 2)}


def _fuzzy_align_unmatched_lines(
    lines: list[LyricLine],
    line_token_ranges: list[tuple[int, int]],
    lyric_tokens: list[str],
    word_tokens: list[str],
    token_word: list[int],
    words: list[Word],
    matched_word_ranges: dict[int, tuple[int, int]],
    spans: dict[int, tuple[float, float]],
) -> None:
    """Monotonic diacritic-folded fuzzy fallback for lines missed by exact SequenceMatcher.

    Uses a fast trigram/token inverted-index pre-filter so worst-case performance on long
    unmatched tracks (e.g., 150-line rap songs with failed ASR) stays sub-100 ms.
    """
    if not word_tokens or not words:
        return
    folded_words = [_fold_alignment_token(tok) for tok in word_tokens]
    n_words = len(folded_words)
    n_lines = len(lines)

    # Pre-index word token positions by folded token and character 3-gram for fast candidate lookup.
    tok_positions: dict[str, list[int]] = {}
    gram_positions: dict[str, list[int]] = {}
    for w_idx, w_tok in enumerate(folded_words):
        if not w_tok:
            continue
        tok_positions.setdefault(w_tok, []).append(w_idx)
        for gram in _char_trigrams(w_tok):
            gram_positions.setdefault(gram, []).append(w_idx)

    for line_idx in range(n_lines):
        if line_idx in spans:
            continue
        tok_start, tok_end = line_token_ranges[line_idx]
        raw_line_tokens = lyric_tokens[tok_start:tok_end]
        if len(raw_line_tokens) < 2:
            continue
        folded_line = [tok for tok in (_fold_alignment_token(t) for t in raw_line_tokens) if tok]
        if len(folded_line) < 2:
            continue

        # Bound search monotonically between nearest preceding and following matched lines.
        lo = 0
        for prev_idx in range(line_idx - 1, -1, -1):
            if prev_idx in matched_word_ranges:
                lo = matched_word_ranges[prev_idx][1]
                break
        hi = n_words
        for next_idx in range(line_idx + 1, n_lines):
            if next_idx in matched_word_ranges:
                hi = matched_word_ranges[next_idx][0]
                break
        if hi - lo < 2:
            continue
        if hi - lo > 240:
            est_center = int((line_idx / max(1, n_lines)) * n_words)
            lo = max(lo, est_center - 120)
            hi = min(hi, est_center + 120)
            if hi - lo < 2:
                continue

        target_len = len(folded_line)
        target_str = " ".join(folded_line)
        target_chars = set(target_str.replace(" ", ""))
        win_lo = max(2, target_len - 2)
        win_hi = min(hi - lo, target_len + 2)

        # Collect only candidate start positions backed by at least 1 folded token or 2 trigrams.
        hit_votes: dict[int, int] = {}
        for l_offset, l_tok in enumerate(folded_line):
            for w_pos in tok_positions.get(l_tok, ()):
                if lo <= w_pos < hi:
                    est_start = max(lo, w_pos - l_offset)
                    hit_votes[est_start] = hit_votes.get(est_start, 0) + 3
            for gram in _char_trigrams(l_tok):
                for w_pos in gram_positions.get(gram, ()):
                    if lo <= w_pos < hi:
                        est_start = max(lo, w_pos - l_offset)
                        hit_votes[est_start] = hit_votes.get(est_start, 0) + 1

        if not hit_votes:
            continue

        # Evaluate only the top candidate anchors (with +/-1 start jitter).
        top_anchors = sorted(hit_votes.items(), key=lambda kv: kv[1], reverse=True)[:12]
        candidate_starts: set[int] = set()
        for anchor_start, votes in top_anchors:
            if votes < 2:
                continue
            for delta in (-1, 0, 1):
                st = anchor_start + delta
                if lo <= st < hi:
                    candidate_starts.add(st)

        best_score = 0.0
        best_range: tuple[int, int] | None = None
        for start_w in sorted(candidate_starts):
            for win_size in range(win_lo, win_hi + 1):
                end_w = start_w + win_size
                if end_w > hi:
                    break
                cand = folded_words[start_w:end_w]
                cand_str = " ".join(cand)
                if target_chars:
                    cand_chars = set(cand_str.replace(" ", ""))
                    if len(target_chars & cand_chars) / len(target_chars) < 0.55:
                        continue
                token_ratio = SequenceMatcher(None, folded_line, cand, autojunk=False).ratio()
                char_ratio = SequenceMatcher(None, target_str, cand_str, autojunk=False).ratio()
                score = max(token_ratio, char_ratio)
                if score > best_score:
                    best_score = score
                    best_range = (start_w, end_w)

        if best_range is not None and best_score >= 0.72:
            w_start_idx = token_word[best_range[0]]
            w_end_idx = token_word[best_range[1] - 1]
            spans[line_idx] = (words[w_start_idx].start, words[w_end_idx].end)
            matched_word_ranges[line_idx] = best_range


def align_lines_to_words(lines: list[LyricLine], words: list[Word]) -> list[LyricLine]:
    """Give each lyric line the time span of the transcribed words it matches.

    Lines with no matching words are left untimed for ``estimate_missing_timings``.
    """
    lyric_tokens: list[str] = []
    token_line: list[int] = []
    line_token_counts: list[int] = []
    line_token_ranges: list[tuple[int, int]] = []
    for index, line in enumerate(lines):
        tokens = tokenize(line.text)
        start_tok = len(lyric_tokens)
        line_token_counts.append(len(tokens))
        for token in tokens:
            lyric_tokens.append(token)
            token_line.append(index)
        line_token_ranges.append((start_tok, len(lyric_tokens)))

    word_tokens: list[str] = []
    token_word: list[int] = []
    for index, word in enumerate(words):
        for token in tokenize(word.word):
            word_tokens.append(token)
            token_word.append(index)

    # Record (start, end, block_size, is_syllabic, word_tok_idx, lyric_tok_idx) per matched token
    # so an isolated 1-token stopword/particle match cannot stretch across a singer gap or
    # mis-anchor a CJK line, and edge expansion only runs for strictly unmatched edge tokens.
    matched_words: dict[int, list[tuple[float, float, int, bool, int, int]]] = {}
    matcher = SequenceMatcher(a=lyric_tokens, b=word_tokens, autojunk=False)
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            tok_idx = block.a + offset
            w_tok_idx = block.b + offset
            line_index = token_line[tok_idx]
            word = words[token_word[w_tok_idx]]
            syllabic = is_syllabic_char(lyric_tokens[tok_idx][0])
            matched_words.setdefault(line_index, []).append(
                (word.start, word.end, block.size, syllabic, w_tok_idx, tok_idx)
            )

    spans: dict[int, tuple[float, float]] = {}
    matched_word_ranges: dict[int, tuple[int, int]] = {}
    matched_lyric_tokens: dict[int, set[int]] = {}
    for line_index, hits in matched_words.items():
        hits.sort(key=lambda item: item[0])
        while len(hits) >= 2 and hits[0][2] == 1 and hits[1][0] - hits[0][1] > 3.5:
            hits = hits[1:]
        while len(hits) >= 2 and hits[-1][2] == 1 and hits[-1][0] - hits[-2][1] > 3.5:
            hits = hits[:-1]
        if len(hits) == 1 and hits[0][2] == 1 and hits[0][3] and line_token_counts[line_index] >= 4:
            continue
        spans[line_index] = (min(h[0] for h in hits), max(h[1] for h in hits))
        matched_word_ranges[line_index] = (min(h[4] for h in hits), max(h[4] for h in hits) + 1)
        matched_lyric_tokens[line_index] = {h[5] for h in hits}

    # Expand exact-matched line edges across adjacent diacritic-only mismatches (e.g. Corazón vs
    # Corazon) ONLY when the edge lyric token itself was not already matched.
    if word_tokens and words:
        folded_lyric = [_fold_alignment_token(tok) for tok in lyric_tokens]
        folded_words = [_fold_alignment_token(tok) for tok in word_tokens]
        for line_index in sorted(matched_word_ranges):
            tok_start, tok_end = line_token_ranges[line_index]
            w_lo, w_hi = matched_word_ranges[line_index]
            seen_toks = matched_lyric_tokens[line_index]
            if (
                w_lo > 0
                and tok_start < tok_end
                and tok_start not in seen_toks
                and folded_lyric[tok_start]
                and folded_lyric[tok_start] == folded_words[w_lo - 1]
                and (
                    line_index - 1 not in matched_word_ranges
                    or matched_word_ranges[line_index - 1][1] <= w_lo - 1
                )
            ):
                w_lo -= 1
            if (
                w_hi < len(folded_words)
                and tok_start < tok_end
                and (tok_end - 1) not in seen_toks
                and folded_lyric[tok_end - 1]
                and folded_lyric[tok_end - 1] == folded_words[w_hi]
                and (
                    line_index + 1 not in matched_word_ranges
                    or matched_word_ranges[line_index + 1][0] >= w_hi + 1
                )
            ):
                w_hi += 1
            if (w_lo, w_hi) != matched_word_ranges[line_index]:
                matched_word_ranges[line_index] = (w_lo, w_hi)
                spans[line_index] = (
                    min(spans[line_index][0], words[token_word[w_lo]].start),
                    max(spans[line_index][1], words[token_word[w_hi - 1]].end),
                )

    _fuzzy_align_unmatched_lines(
        lines,
        line_token_ranges,
        lyric_tokens,
        word_tokens,
        token_word,
        words,
        matched_word_ranges,
        spans,
    )

    aligned = []
    for index, line in enumerate(lines):
        if index in spans:
            start, end = spans[index]
            aligned.append(
                line.model_copy(
                    update={
                        "start": round(start, 3),
                        "end": round(end, 3),
                        "timing_source": "aligned",
                    }
                )
            )
        else:
            aligned.append(line)
    log.info("Aligned %d of %d lyric lines to word timestamps", len(spans), len(lines))
    return aligned


_BOUNDARY_OVERHANG_MAX_S = 1.0


def _normalize_vocal_windows(windows: Sequence[TimeSpan]) -> list[TimeSpan]:
    """Filter non-finite/empty spans, clamp negative starts to 0, sort, and merge overlaps."""
    valid: list[tuple[float, float]] = []
    for w in windows:
        if not (math.isfinite(w.start) and math.isfinite(w.end)):
            continue
        start = max(0.0, float(w.start))
        end = float(w.end)
        if end > start and math.isfinite(end - start):
            valid.append((start, end))
    valid.sort(key=lambda item: (item[0], item[1]))
    merged: list[TimeSpan] = []
    for start, end in valid:
        if merged and start <= merged[-1].end:
            if end > merged[-1].end and math.isfinite(end - merged[-1].start):
                merged[-1] = TimeSpan(start=merged[-1].start, end=end)
        else:
            merged.append(TimeSpan(start=start, end=end))
    return merged


def _clip_windows_to_span(
    windows: Sequence[TimeSpan],
    start: float,
    end: float,
    *,
    exclude_boundary_overhangs: bool = False,
) -> list[TimeSpan]:
    """Return non-empty vocal windows clipped to ``[start, end]``.

    When ``exclude_boundary_overhangs`` is True, short (``<= 1.0s``) clipped tails that only enter
    ``[start, end]`` by crossing one of its boundaries (such as ``filter_vocal_windows_by_words``
    0.5s padding or reverb tails from adjacent anchored sections) are excluded, while genuine
    interior vocal windows (even shorter than 1.0s) and long boundary-crossing vocal windows are
    preserved.
    """
    if (
        not math.isfinite(start)
        or not (math.isfinite(end) or end == math.inf)
        or end <= start
        or not windows
    ):
        return []
    clipped: list[TimeSpan] = []
    for win in windows:
        if not (math.isfinite(win.start) and math.isfinite(win.end)) or win.end <= win.start:
            continue
        cs = max(win.start, start)
        ce = min(win.end, end)
        if ce <= cs:
            continue
        if exclude_boundary_overhangs:
            attached_left = win.start < start and win.end <= end
            attached_right = win.start >= start and win.end > end
            if (attached_left or attached_right) and (ce - cs) <= _BOUNDARY_OVERHANG_MAX_S:
                continue
        clipped.append(TimeSpan(start=cs, end=ce))
    return clipped


def _finite_anchor_start(line: LyricLine) -> float | None:
    st = line.start
    return float(st) if st is not None and math.isfinite(st) else None


def _finite_anchor_end(line: LyricLine) -> float | None:
    ed = line.end
    if ed is not None and math.isfinite(ed):
        return float(ed)
    return _finite_anchor_start(line)


def estimate_missing_timings(
    lines: list[LyricLine],
    windows: list[TimeSpan],
    *,
    duration: float | None = None,
) -> list[LyricLine]:
    """Fill in untimed lines.

    With no aligned or manual lines at all, lines are spread across normalized vocal activity in
    proportion to their estimated sung length (``duration`` is not used in that branch). Otherwise
    each run of untimed lines is bounded by its surrounding timed anchors — tightening against
    non-adjacent anchors that lie within the gap without allowing out-of-range misplaced anchors to
    collapse unrelated gaps — and spread across genuine vocal windows inside that gap (ignoring
    short ``<= 1.0s`` boundary-crossing padding/reverb overhangs while keeping separated interior
    vocal windows).

    For a trailing untimed run after the last timed anchor, normalized vocal windows remain
    authoritative for word-aligned tracks so silent instrumental outros are never smeared. When no
    valid vocal windows remain after the trailing anchor, a finite positive ``duration`` is used as
    the upper bound only if the controlling anchor is a ``manual`` section marker or no valid vocal
    windows were supplied at all; otherwise the trailing run stays anchored at ``gap_start``.
    """
    if not lines or all(line.timing_source in ("aligned", "manual") for line in lines):
        return lines
    norm_windows = _normalize_vocal_windows(windows)
    if not any(line.timing_source in ("aligned", "manual") for line in lines):
        return _spread_over_windows(lines, norm_windows)

    valid_duration: float | None = (
        float(duration)
        if duration is not None
        and not isinstance(duration, bool)
        and math.isfinite(float(duration))
        and float(duration) > 0.0
        else None
    )

    result = list(lines)
    index = 0
    while index < len(result):
        if result[index].start is not None:
            index += 1
            continue
        run_end = index
        while run_end < len(result) and result[run_end].start is None:
            run_end += 1

        prev_anchor = result[index - 1] if index > 0 else None
        prev_end = _finite_anchor_end(prev_anchor) if prev_anchor is not None else None
        gap_start = max(0.0, prev_end) if prev_end is not None else 0.0

        if run_end < len(result):
            # Honor an inverted immediate closing anchor (result[run_end].start < gap_start) by
            # collapsing the gap instead of leapfrogging past it; otherwise tighten against all
            # non-adjacent later anchors at or after gap_start — and collapse against any later
            # anchor that straddles gap_start (start < gap_start < end) — without letting an
            # out-of-order distant earlier anchor (end <= gap_start) collapse unrelated gaps.
            immediate_next = _finite_anchor_start(result[run_end])
            if immediate_next is not None and immediate_next < gap_start:
                gap_end = gap_start
            else:
                later_bounds: list[float] = []
                for k in range(run_end, len(result)):
                    st = _finite_anchor_start(result[k])
                    if st is None:
                        continue
                    if st >= gap_start:
                        later_bounds.append(st)
                    else:
                        ed = _finite_anchor_end(result[k])
                        if ed is not None and ed > gap_start:
                            later_bounds.append(gap_start)
                gap_end = min(later_bounds) if later_bounds else gap_start

            # Symmetrically tighten gap_start against earlier non-adjacent anchors whose end falls
            # inside (gap_start, gap_end] — and collapse against any earlier anchor straddling
            # gap_end (start < gap_end < end) — without letting genuinely distant earlier anchors
            # (start >= gap_end) collapse unrelated gaps.
            for k in range(index - 1):
                earlier_end = _finite_anchor_end(result[k])
                if earlier_end is None:
                    continue
                if gap_start < earlier_end <= gap_end:
                    gap_start = earlier_end
                elif earlier_end > gap_end:
                    earlier_start = _finite_anchor_start(result[k])
                    if earlier_start is not None and earlier_start < gap_end:
                        gap_start = gap_end
                        break

            gap_windows = _clip_windows_to_span(
                norm_windows,
                gap_start,
                gap_end,
                exclude_boundary_overhangs=True,
            )
            if gap_windows:
                result[index:run_end] = _spread_over_windows(result[index:run_end], gap_windows)
                index = run_end
                continue
        else:
            for k in range(index - 1):
                earlier_end = _finite_anchor_end(result[k])
                if earlier_end is not None and earlier_end > gap_start:
                    gap_start = earlier_end

            # Identify the controlling anchor from original pre-existing timed anchors (not
            # freshly estimated/rounded runs), breaking equal-end ties toward the latest anchor in
            # lyric order to stay consistent with monotonic prev_anchor semantics.
            controlling_anchor: LyricLine | None = None
            controlling_end: float | None = None
            for k in range(index):
                orig = lines[k]
                if orig.start is None:
                    continue
                orig_end = _finite_anchor_end(orig)
                if orig_end is not None and (
                    controlling_end is None or orig_end >= controlling_end
                ):
                    controlling_end = orig_end
                    controlling_anchor = orig

            trailing_windows = _clip_windows_to_span(
                norm_windows,
                gap_start,
                math.inf,
                exclude_boundary_overhangs=True,
            )
            controlling_is_manual = (
                controlling_anchor is not None and controlling_anchor.timing_source == "manual"
            )
            if trailing_windows:
                result[index:run_end] = _spread_over_windows(
                    result[index:run_end], trailing_windows
                )
                index = run_end
                continue
            if (controlling_is_manual or not norm_windows) and valid_duration is not None:
                gap_end = max(valid_duration, gap_start)
            else:
                gap_end = gap_start

        weights = [_sung_weight(result[i].text) for i in range(index, run_end)]
        total_weight = sum(weights)
        gap_span = gap_end - gap_start
        run_len = run_end - index
        cum_weight = 0.0
        cursor = gap_start
        for offset, (i, weight) in enumerate(zip(range(index, run_end), weights)):
            cum_weight += weight
            if total_weight <= 0 or gap_span <= 0.0:
                line_end = gap_start
            elif offset == run_len - 1:
                line_end = gap_end
            else:
                frac = min(1.0, cum_weight / total_weight)
                line_end = min(gap_end, max(cursor, gap_start + gap_span * frac))
            result[i] = result[i].model_copy(
                update={
                    "start": round(cursor, 3),
                    "end": round(line_end, 3),
                    "timing_source": "estimated",
                }
            )
            cursor = line_end
        index = run_end
    return result


def _spread_over_windows(lines: list[LyricLine], windows: list[TimeSpan]) -> list[LyricLine]:
    total = sum(w.duration for w in windows)
    if not math.isfinite(total) or total <= 0:
        return lines

    def to_absolute(vocal_time: float, at_end: bool) -> float:
        """Map seconds of cumulative singing back to a position in the song."""
        elapsed = 0.0
        last_win = len(windows) - 1
        for win_idx, window in enumerate(windows):
            dur = window.duration
            reached = elapsed + dur
            tol = min(max(1e-9, reached * 1e-12), dur * 0.5)
            if at_end:
                in_window = win_idx == last_win or vocal_time <= reached + tol
            else:
                in_window = win_idx == last_win or vocal_time < reached - tol
            if in_window:
                return min(window.end, max(window.start, window.start + (vocal_time - elapsed)))
            elapsed = reached
        return windows[-1].end

    weights = [_sung_weight(line.text) for line in lines]
    total_weight = sum(weights)
    if total_weight <= 0:
        return lines
    result: list[LyricLine] = []
    cum_weight = 0.0
    cursor = 0.0
    last_idx = len(lines) - 1
    for idx, (line, weight) in enumerate(zip(lines, weights)):
        cum_weight += weight
        next_cursor = total if idx == last_idx else min(total, total * (cum_weight / total_weight))
        line_start = to_absolute(cursor, at_end=False)
        line_end = windows[-1].end if idx == last_idx else to_absolute(next_cursor, at_end=True)
        result.append(
            line.model_copy(
                update={
                    "start": round(line_start, 3),
                    "end": round(max(line_start, line_end), 3),
                    "timing_source": "estimated",
                }
            )
        )
        cursor = next_cursor
    return result


# Slack for hand-entered marker boundaries that touch (end of one == start of the next).
_SECTION_MARKER_ORDER_TOLERANCE_S = 0.05


def apply_section_marker_overrides_with_report(
    lines: list[LyricLine],
    markers: Sequence[tuple[str, float, float]],
    duration: float,
) -> tuple[list[LyricLine], list[str]]:
    """Re-time lyric lines inside sections matched by user-defined ``(label, start, end)`` spans.

    Consecutive runs of ``LyricLine`` sharing a section label are matched in order against
    ``markers`` (case-insensitive whitespace-normalized label matching, consuming each marker at
    most once so repeated sections like two Choruses align cleanly). Matched spans must follow
    lyric order: a marker that would start before the end of an earlier-applied marker span (for
    example a Chorus marker placed before the preceding Verse's marker, or two overlapping
    markers) is skipped and reported as unmatched rather than producing out-of-order timings.

    When a matched section already carries valid, monotonic existing line timings (with positive
    overall span), those timings are affinely shifted and stretched into ``[start, end]`` so
    relative line spacing and intra-section pauses/breaths are preserved. Otherwise, lines fall
    back to proportional ``_sung_weight`` distribution across ``[start, end]``. Every overridden
    line is labeled ``timing_source="manual"``.

    Returns ``(updated_lines, unmatched_marker_labels)`` where ``unmatched_marker_labels`` lists
    markers that did not match any lyric section run (for example, lyrics without ``[Section]``
    headers, misspelled labels, or markers clamped outside ``duration``).
    """
    if not markers:
        return list(lines), []

    def _norm_label(text: str | None) -> str:
        return " ".join((text or "").split()).casefold()

    if not lines:
        unmatched_all = [
            " ".join(str(label).split()) for label, _, _ in markers if _norm_label(str(label))
        ]
        return [], unmatched_all

    runs: list[tuple[str, int, int]] = []
    idx = 0
    while idx < len(lines):
        sec = _norm_label(lines[idx].section)
        end_idx = idx + 1
        while end_idx < len(lines) and _norm_label(lines[end_idx].section) == sec:
            end_idx += 1
        runs.append((sec, idx, end_idx))
        idx = end_idx

    # Track every marker with a non-blank label; invalid/clamped markers stay unmatched.
    clean_markers: list[tuple[int, str, str, float, float]] = []
    marker_labels_by_idx: list[tuple[int, str]] = []
    duration_f = float(duration)
    max_dur = duration_f if math.isfinite(duration_f) and duration_f > 0.0 else 0.0
    for orig_idx, (label, start, end) in enumerate(markers):
        display_label = " ".join(str(label).split())
        nlabel = display_label.casefold()
        if not nlabel:
            continue
        marker_labels_by_idx.append((orig_idx, display_label))
        if isinstance(start, bool) or isinstance(end, bool):
            continue
        start_f = float(start)
        end_f = float(end)
        if not (math.isfinite(start_f) and math.isfinite(end_f)):
            continue
        s = max(0.0, start_f)
        e = end_f
        if max_dur > 0.0:
            s = min(s, max_dur)
            e = min(e, max_dur)
        if math.isfinite(s) and math.isfinite(e) and e > s:
            clean_markers.append((orig_idx, display_label, nlabel, s, e))
    if not clean_markers:
        return list(lines), [lbl for _, lbl in marker_labels_by_idx]

    def _has_valid_affine_timings(run_lines: list[LyricLine]) -> tuple[float, float] | None:
        starts: list[float] = []
        ends: list[float] = []
        prev_start: float | None = None
        for ln in run_lines:
            if ln.timing_source not in ("aligned", "manual"):
                return None
            if ln.start is None or ln.end is None:
                return None
            if not (math.isfinite(ln.start) and math.isfinite(ln.end)):
                return None
            if ln.end < ln.start:
                return None
            if prev_start is not None and ln.start < prev_start:
                return None
            prev_start = ln.start
            starts.append(ln.start)
            ends.append(ln.end)
        if not starts:
            return None
        old_start = starts[0]
        old_end = max(ends)
        old_span = old_end - old_start
        if not math.isfinite(old_span) or old_span <= 0.0:
            return None
        return old_start, old_span

    result = list(lines)
    used_orig_indices: set[int] = set()
    # End of the latest marker span applied so far, in lyric order. A marker that would place a
    # later lyric section before (or overlapping) an earlier marked one contradicts the lyric
    # order, so it is skipped and reported as unmatched instead of scrambling line timings.
    last_marker_end: float | None = None
    for sec_key, run_start, run_end in runs:
        if not sec_key:
            continue
        matched_marker: tuple[int, str, str, float, float] | None = None
        for candidate in clean_markers:
            orig_idx, _, m_label, cand_start, _ = candidate
            if orig_idx in used_orig_indices or m_label != sec_key:
                continue
            if (
                last_marker_end is not None
                and cand_start < last_marker_end - _SECTION_MARKER_ORDER_TOLERANCE_S
            ):
                continue
            # Earliest order-consistent span wins, so an unordered marker list still maps
            # repeated sections (Chorus 1, Chorus 2) onto their runs in time order.
            if matched_marker is None or cand_start < matched_marker[3]:
                matched_marker = candidate
        if matched_marker is None:
            continue
        orig_idx, _, _, span_start, span_end = matched_marker
        span_dur = span_end - span_start
        if not math.isfinite(span_dur) or span_dur <= 0.0:
            continue

        run_slice = result[run_start:run_end]
        affine_bounds = _has_valid_affine_timings(run_slice)
        updated_run: list[tuple[int, LyricLine]] = []
        valid_span = True

        if affine_bounds is not None:
            old_start, old_span = affine_bounds
            for offset, ln in enumerate(run_slice):
                assert ln.start is not None and ln.end is not None
                rel_start = (ln.start - old_start) / old_span
                rel_end = (ln.end - old_start) / old_span
                mapped_start = span_start + span_dur * rel_start
                mapped_end = span_start + span_dur * rel_end
                if not (math.isfinite(mapped_start) and math.isfinite(mapped_end)):
                    valid_span = False
                    break
                clamped_start = max(span_start, min(span_end, mapped_start))
                clamped_end = max(clamped_start, min(span_end, mapped_end))
                line_start = round(clamped_start, 3)
                line_end = round(clamped_end, 3)
                if not (math.isfinite(line_start) and math.isfinite(line_end)):
                    valid_span = False
                    break
                updated_run.append(
                    (
                        run_start + offset,
                        ln.model_copy(
                            update={
                                "start": line_start,
                                "end": line_end,
                                "timing_source": "manual",
                            }
                        ),
                    )
                )
        else:
            weights = [_sung_weight(ln.text) for ln in run_slice]
            total_w = sum(weights) or float(len(run_slice))
            if not math.isfinite(total_w) or total_w <= 0.0:
                continue
            cursor = span_start
            cum_weight = 0.0
            for i, weight in zip(range(run_start, run_end), weights, strict=True):
                cum_weight += weight
                if i == run_end - 1:
                    next_cursor = span_end
                else:
                    share = span_dur * (cum_weight / total_w)
                    next_cursor = span_start + share
                if not (math.isfinite(cursor) and math.isfinite(next_cursor)):
                    valid_span = False
                    break
                clamped_start = max(span_start, min(span_end, cursor))
                clamped_end = max(clamped_start, min(span_end, next_cursor))
                line_start = round(clamped_start, 3)
                line_end = round(clamped_end, 3)
                if not (math.isfinite(line_start) and math.isfinite(line_end)):
                    valid_span = False
                    break
                updated_run.append(
                    (
                        i,
                        result[i].model_copy(
                            update={
                                "start": line_start,
                                "end": line_end,
                                "timing_source": "manual",
                            }
                        ),
                    )
                )
                cursor = clamped_end

        if valid_span:
            used_orig_indices.add(orig_idx)
            last_marker_end = span_end
            for i, updated_line in updated_run:
                result[i] = updated_line

    unmatched = [lbl for orig_idx, lbl in marker_labels_by_idx if orig_idx not in used_orig_indices]
    if used_orig_indices:
        result = _reflow_estimated_around_anchors(result, max_dur)
    return result, unmatched


def _reflow_estimated_around_anchors(lines: list[LyricLine], duration: float) -> list[LyricLine]:
    """Re-estimate ``estimated`` lines that contradict neighboring anchored lines.

    After section markers re-time some lines (``manual``), an untouched neighbor whose timing was
    only *estimated* can overlap the marked span or sit on the wrong side of it (e.g. a Verse
    guessed at 6-12 s right after a Chorus the user marked at 10-20 s). Such lines lose their guess
    and are re-spread into the gap between their anchors (``aligned``/``manual`` lines) by
    :func:`estimate_missing_timings`. Aligned lines are never moved.
    """
    tol = _SECTION_MARKER_ORDER_TOLERANCE_S
    count = len(lines)
    prev_anchor_end: list[float | None] = [None] * count
    running: float | None = None
    for i, ln in enumerate(lines):
        prev_anchor_end[i] = running
        if ln.timing_source in ("aligned", "manual") and ln.end is not None:
            running = ln.end if running is None else max(running, ln.end)
    next_anchor_start: list[float | None] = [None] * count
    running = None
    for i in range(count - 1, -1, -1):
        next_anchor_start[i] = running
        ln = lines[i]
        if ln.timing_source in ("aligned", "manual") and ln.start is not None:
            running = ln.start if running is None else min(running, ln.start)

    result = list(lines)
    changed = False
    for i, ln in enumerate(lines):
        if ln.timing_source != "estimated" or ln.start is None or ln.end is None:
            continue
        lo, hi = prev_anchor_end[i], next_anchor_start[i]
        if (lo is not None and ln.start < lo - tol) or (hi is not None and ln.end > hi + tol):
            result[i] = ln.model_copy(update={"start": None, "end": None, "timing_source": "none"})
            changed = True
    if not changed:
        return result
    return estimate_missing_timings(result, [], duration=duration)


def apply_section_marker_overrides(
    lines: list[LyricLine],
    markers: Sequence[tuple[str, float, float]],
    duration: float,
) -> list[LyricLine]:
    """Re-time lyric lines inside sections matched by user-defined ``(label, start, end)`` spans."""
    updated, _ = apply_section_marker_overrides_with_report(lines, markers, duration)
    return updated
