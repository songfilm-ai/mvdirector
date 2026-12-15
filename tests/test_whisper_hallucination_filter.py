# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for WhisperTranscriber VAD filtering and song-agnostic hallucination filtering."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mvdirector.audio import lyrics as lyrics_mod
from mvdirector.audio.lyrics import WhisperTranscriber, filter_hallucinated_segments


@dataclass
class _FakeWord:
    word: str
    start: float
    end: float


@dataclass
class _FakeSegment:
    text: str
    start: float
    end: float
    words: list[_FakeWord] | None = None
    no_speech_prob: float | None = None
    avg_logprob: float | None = None


def test_filter_drops_zero_duration_ghost_and_low_confidence_segments() -> None:
    raw = [
        _FakeSegment(
            "Opening verse line with clear vocals", 1.0, 4.2, no_speech_prob=0.05, avg_logprob=-0.2
        ),
        _FakeSegment("Random outro chatter?", 182.0, 182.0, no_speech_prob=0.2, avg_logprob=-0.5),
        _FakeSegment("Quiet static noise", 190.0, 191.5, no_speech_prob=0.88, avg_logprob=-1.35),
        _FakeSegment("Final spoken line", 193.0, 195.8, no_speech_prob=0.12, avg_logprob=-0.3),
    ]
    kept = filter_hallucinated_segments(raw)
    assert [s.text for s in kept] == [
        "Opening verse line with clear vocals",
        "Final spoken line",
    ]


def test_filter_drops_cross_segment_decoding_loops_with_degenerate_timing() -> None:
    raw = [
        _FakeSegment("Real hook line", 40.0, 43.0),
        _FakeSegment("Short looped phrase.", 61.0, 63.0),
        _FakeSegment("Short looped phrase.", 63.0, 63.0),
        _FakeSegment("Short looped phrase.", 63.0, 65.0),
        _FakeSegment("Next verse begins cleanly", 66.0, 69.5),
        # Trailing single-word stutter burst during fading percussion
        _FakeSegment("Eh...", 182.0, 182.2),
        _FakeSegment("Eh...", 184.0, 184.1),
        _FakeSegment("Eh...", 190.0, 190.0),
        _FakeSegment("Eh...", 191.0, 191.0),
        _FakeSegment("Eh...", 192.0, 192.2),
    ]
    kept = filter_hallucinated_segments(raw)
    assert [s.text for s in kept] == [
        "Real hook line",
        "Next verse begins cleanly",
    ]


def test_filter_preserves_legitimate_repeated_choruses_and_call_response() -> None:
    raw = [
        _FakeSegment(
            "Stand up and sing tonight", 30.0, 33.2, no_speech_prob=0.04, avg_logprob=-0.18
        ),
        _FakeSegment(
            "Stand up and sing tonight", 34.0, 37.1, no_speech_prob=0.05, avg_logprob=-0.20
        ),
        _FakeSegment(
            "Stand up and sing tonight", 38.0, 41.3, no_speech_prob=0.03, avg_logprob=-0.15
        ),
        _FakeSegment("One", 50.0, 50.6, no_speech_prob=0.08, avg_logprob=-0.25),
        _FakeSegment("Two", 51.0, 51.6, no_speech_prob=0.08, avg_logprob=-0.25),
        _FakeSegment("Three", 52.0, 52.6, no_speech_prob=0.08, avg_logprob=-0.25),
        _FakeSegment("Four", 53.0, 53.7, no_speech_prob=0.08, avg_logprob=-0.25),
    ]
    kept = filter_hallucinated_segments(raw)
    assert len(kept) == len(raw)


def test_whisper_transcriber_passes_vad_filter_and_falls_back_cleanly(
    monkeypatch: Any, tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeInfo:
        language = "en"

    class _FakeModel:
        def __init__(self, model_size: str, compute_type: str = "int8") -> None:
            self.model_size = model_size
            self.compute_type = compute_type

        def transcribe(
            self,
            audio: Any,
            *,
            word_timestamps: bool = True,
            language: str | None = None,
            condition_on_previous_text: bool = False,
            vad_filter: bool = False,
            vad_parameters: dict[str, Any] | None = None,
        ) -> tuple[list[_FakeSegment], _FakeInfo]:
            calls.append(
                {
                    "vad_filter": vad_filter,
                    "vad_parameters": vad_parameters,
                    "condition_on_previous_text": condition_on_previous_text,
                }
            )
            if vad_filter:
                raise RuntimeError("onnxruntime missing")
            return (
                [
                    _FakeSegment(
                        "Clean lyric line",
                        1.0,
                        3.0,
                        words=[_FakeWord("Clean", 1.0, 1.5), _FakeWord("lyric", 1.6, 2.2)],
                    ),
                    _FakeSegment("Ghost noise?", 90.0, 90.0),
                ],
                _FakeInfo(),
            )

    fake_mod = types.ModuleType("faster_whisper")
    fake_mod.WhisperModel = _FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)
    monkeypatch.setattr(
        lyrics_mod.librosa,
        "load",
        lambda *_a, **_kw: (np.zeros(16000, dtype=np.float32), 16000),
    )

    wav = tmp_path / "vocals.wav"
    wav.write_bytes(b"RIFF")
    transcript = WhisperTranscriber(model_size="small").transcribe(wav)
    assert len(calls) == 2
    assert calls[0]["vad_filter"] is True
    assert calls[1]["vad_filter"] is False
    assert [s.text for s in transcript.segments] == ["Clean lyric line"]
    assert [w.word for w in transcript.words] == ["Clean", "lyric"]
