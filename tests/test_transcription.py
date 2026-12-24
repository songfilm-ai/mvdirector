# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The transcription path, exercised with a stand-in for faster-whisper."""

import sys
import types

import numpy as np
import pytest

from mvdirector.audio import lyrics


def _install_fake_whisper(monkeypatch, behavior):
    module = types.ModuleType("faster_whisper")
    module.WhisperModel = behavior
    monkeypatch.setitem(sys.modules, "faster_whisper", module)


def test_samples_are_passed_in_so_whisper_never_decodes_audio(project, monkeypatch):
    seen = {}

    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio, **kwargs):
            seen["audio"] = audio
            word = types.SimpleNamespace(word="first", start=4.0, end=4.4)
            return [types.SimpleNamespace(words=[word])], None

    _install_fake_whisper(monkeypatch, Model)
    words = lyrics.load_or_transcribe_words(project)
    assert isinstance(seen["audio"], np.ndarray) and seen["audio"].dtype == np.float32
    assert [(w.word, w.start) for w in words] == [("first", 4.0)]


def test_transcription_failure_falls_back_to_estimated_timing(project, monkeypatch, caplog):
    class Broken:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, *args, **kwargs):
            raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")

    _install_fake_whisper(monkeypatch, Broken)
    assert lyrics.load_or_transcribe_words(project) == []
    assert "Transcription failed" in caplog.text


@pytest.mark.usefixtures("skip_stem_and_gut_passes")
def test_injected_transcriber_is_used_and_skips_local_model(project, monkeypatch):
    """Custom Transcriber hook bypasses local transcription model loading."""
    from mvdirector import api as mvd_api

    class ForbiddenLocalModel:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Local transcription model should not be instantiated")

    _install_fake_whisper(monkeypatch, ForbiddenLocalModel)

    calls = []

    class StubTranscriber:
        def transcribe(self, audio_path):
            calls.append(audio_path)
            return lyrics.Transcript(
                segments=[lyrics.TranscriptSegment(text="steady pulse", start=1.0, end=2.0)],
                words=[
                    lyrics.Word(word="steady", start=1.0, end=1.4),
                    lyrics.Word(word="pulse", start=1.5, end=2.0),
                ],
                language="en",
            )

    words = lyrics.load_or_transcribe_words(project, transcriber=StubTranscriber())
    assert [w.word for w in words] == ["steady", "pulse"]
    assert len(calls) == 1

    # Also verify mvd_api.analyze forwards transcriber through analyze_project.
    _, analysis = mvd_api.analyze(project, transcriber=StubTranscriber())
    assert len(calls) == 2
    assert analysis.duration > 0


def test_cached_word_timestamps_skips_injected_transcriber(project, tmp_path):
    """Existing inputs/word_timestamps.json takes precedence over injected transcriber."""
    import json

    wt_path = project.root / "inputs" / "word_timestamps.json"
    wt_path.write_text(
        json.dumps([{"word": "cached", "start": 0.5, "end": 0.9}]),
        encoding="utf-8",
    )
    project.config.inputs.word_timestamps = "inputs/word_timestamps.json"

    class NeverCalledTranscriber:
        def transcribe(self, audio_path):
            raise AssertionError("Cached word timestamps must skip transcriber")

    words = lyrics.load_or_transcribe_words(project, transcriber=NeverCalledTranscriber())
    assert [(w.word, w.start) for w in words] == [("cached", 0.5)]
