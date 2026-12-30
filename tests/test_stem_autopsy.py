# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Offline unit and integration tests for Stage 5 Isolated Stem Autopsy (F9-F16)."""

from __future__ import annotations

import builtins
import hashlib
import math
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError
from scipy.signal import butter, sosfiltfilt

from mvdirector import media
from mvdirector.audio import analysis as analysis_mod
from mvdirector.audio import blind_gut as bg
from mvdirector.audio import stem_autopsy as sa
from mvdirector.audio.stem_autopsy import (
    analyze_stem_autopsy,
    load_and_sum_stereo_stems,
    write_stem_autopsy_events,
)
from mvdirector.config import ProjectConfig
from mvdirector.errors import MediaToolError
from mvdirector.models import (
    CANONICAL_STEMS,
    STEM_AUTOPSY_LAYER_MAP,
    Analysis,
    BlindGutProfile,
    FatigueZone,
    PhysicalTemperature,
    StemArrangement,
    StemAutopsyEvent,
    StemAutopsyReport,
    StemPresence,
    StemRoutingSummary,
    StemTrackInfo,
    TimeSpan,
    VideoStyle,
    resolve_stem_presence,
    stem_role_to_canonical,
)
from mvdirector.project import Project
from mvdirector.store import LocalAssetStorage

SR = 44100


def _time_axis(duration_sec: float, sr: int = SR) -> np.ndarray:
    return np.arange(int(round(duration_sec * sr)), dtype=np.float64) / float(sr)


def _to_stereo(mono: np.ndarray, *, side: np.ndarray | None = None) -> np.ndarray:
    left = mono if side is None else mono + side
    right = mono if side is None else mono - side
    return np.column_stack([left, right]).astype(np.float32)


def _beats_grid(duration_sec: float, bpm: float = 120.0) -> tuple[list[float], list[float]]:
    step = 60.0 / bpm
    beats = [round(i * step, 4) for i in range(int(duration_sec / step))]
    return beats, beats[::4]


def _bandpass_noise(n_samples: int, lo: float, hi: float, sr: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    work_n = max(n_samples, 128)
    raw = rng.standard_normal(work_n)
    sos = butter(4, [lo, min(hi, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    filtered = sosfiltfilt(sos, raw)[:n_samples]
    return filtered / max(1e-9, float(np.max(np.abs(filtered))))


def _synth_vocals(
    duration_sec: float = 18.0,
    *,
    breath_at: float | None = None,
    whisper_span: tuple[float, float] | None = None,
    belt_span: tuple[float, float] | None = None,
    crack_at: float | None = None,
    vibrato_span: tuple[float, float] | None = None,
    stereo_stack_span: tuple[float, float] | None = None,
    sr: int = SR,
) -> np.ndarray:
    t = _time_axis(duration_sec, sr)
    left = np.zeros_like(t)
    right = np.zeros_like(t)

    if breath_at is not None:
        b0, b1 = max(0, int(breath_at * sr)), min(len(t), int((breath_at + 0.20) * sr))
        if b1 > b0:
            hf = _bandpass_noise(b1 - b0, 2000.0, 6000.0, sr, seed=11)
            bt = np.linspace(0.0, 1.0, b1 - b0)
            env = np.minimum(1.0, bt * 6.0) * np.exp(-2.8 * bt)
            env /= max(1e-9, float(np.max(env)))
            left[b0:b1] += 0.18 * env * hf
            right[b0:b1] += 0.18 * env * hf
        p0, p1 = min(len(t), int((breath_at + 0.24) * sr)), min(len(t), int((breath_at + 2.4) * sr))
        if p1 > p0:
            pt = t[p0:p1]
            phrase = 0.28 * (np.sin(2 * np.pi * 220.0 * pt) + 0.4 * np.sin(2 * np.pi * 440.0 * pt))
            left[p0:p1] += phrase
            right[p0:p1] += phrase

    if whisper_span is not None:
        w0, w1 = int(whisper_span[0] * sr), int(whisper_span[1] * sr)
        hf = _bandpass_noise(w1 - w0, 2000.0, 6000.0, sr, seed=13)
        w = 0.08 * hf + 0.012 * np.sin(2 * np.pi * 210.0 * t[w0:w1])
        left[w0:w1] += w
        right[w0:w1] += w

    if belt_span is not None:
        a0, a1 = int(belt_span[0] * sr), int(belt_span[1] * sr)
        bt = t[a0:a1]
        belt = 0.42 * (
            np.sin(2 * np.pi * 440.0 * bt)
            + 0.5 * np.sin(2 * np.pi * 880.0 * bt)
            + 0.25 * np.sin(2 * np.pi * 1320.0 * bt)
        )
        left[a0:a1] += belt
        right[a0:a1] += belt

    if crack_at is not None:
        c0, c1 = max(0, int((crack_at - 1.0) * sr)), min(len(t), int((crack_at + 1.2) * sr))
        ct = t[c0:c1]
        f0 = np.where(ct >= crack_at, 440.0, 293.66)
        phase = 2 * np.pi * np.cumsum(f0) / float(sr)
        syllable = 0.34 * (np.sin(phase) + 0.45 * np.sin(2 * phase))
        syllable[(ct >= crack_at - 0.02) & (ct < crack_at + 0.015)] *= 0.05
        left[c0:c1] += syllable
        right[c0:c1] += syllable

    if vibrato_span is not None:
        v0, v1 = int(vibrato_span[0] * sr), int(vibrato_span[1] * sr)
        vt = t[v0:v1]
        f0 = 329.63 * (1.0 + 0.038 * np.sin(2 * np.pi * 5.8 * vt))
        phase = 2 * np.pi * np.cumsum(f0) / float(sr)
        vib = 0.32 * (np.sin(phase) + 0.4 * np.sin(2 * phase))
        left[v0:v1] += vib
        right[v0:v1] += vib

    if stereo_stack_span is not None:
        s0, s1 = int(stereo_stack_span[0] * sr), int(stereo_stack_span[1] * sr)
        st = t[s0:s1]
        lead = 0.22 * np.sin(2 * np.pi * 261.63 * st)
        harm_l = 0.26 * np.sin(2 * np.pi * 329.63 * st + 0.4)
        harm_r = 0.26 * np.sin(2 * np.pi * 392.00 * st + 1.9)
        left[s0:s1] += lead + harm_l
        right[s0:s1] += lead - harm_r

    return np.column_stack([left, right]).astype(np.float32)


def _synth_drums(
    duration_sec: float = 20.0,
    *,
    bpm: float = 120.0,
    fill_spans: list[tuple[float, float]] = (),
    swell_at: float | None = None,
    dropout_spans: list[tuple[float, float]] = (),
    include_hats: bool = True,
    sr: int = SR,
) -> np.ndarray:
    rng = np.random.default_rng(61)
    n = int(round(duration_sec * sr))
    sig = np.zeros(n, dtype=np.float64)
    beat_sec = 60.0 / bpm
    for b in range(int(duration_sec / beat_sec)):
        t0 = b * beat_sec
        idx = int(t0 * sr)
        if b % 2 == 0:
            k_len = min(int(0.14 * sr), n - idx)
            kt = np.arange(k_len, dtype=np.float64) / float(sr)
            sig[idx : idx + k_len] += (
                0.55
                * np.sin(2 * np.pi * (95.0 * np.exp(-kt * 18.0) + 45.0) * kt)
                * np.exp(-kt * 16.0)
            )
        else:
            s_len = min(int(0.12 * sr), n - idx)
            st = np.arange(s_len, dtype=np.float64) / float(sr)
            snap = _bandpass_noise(s_len, 2000.0, 5000.0, sr, seed=b + 1)
            sig[idx : idx + s_len] += (
                0.35 * np.sin(2 * np.pi * 220.0 * st) + 0.30 * snap
            ) * np.exp(-st * 20.0)
        if include_hats:
            for sub in (0.0, 0.5):
                h_idx = int((t0 + sub * beat_sec) * sr)
                if h_idx < n:
                    h_len = min(int(0.04 * sr), n - h_idx)
                    ht = np.arange(h_len, dtype=np.float64) / float(sr)
                    sig[h_idx : h_idx + h_len] += (
                        0.14 * np.sin(2 * np.pi * 9200.0 * ht) * np.exp(-ht * 65.0)
                    )

    sixteenth = beat_sec / 4.0
    for f_start, f_end in fill_spans:
        cur = f_start
        while cur < f_end:
            f_idx = int(cur * sr)
            f_len = min(int(0.05 * sr), n - f_idx)
            if f_len > 10:
                ft = np.arange(f_len, dtype=np.float64) / float(sr)
                sig[f_idx : f_idx + f_len] += (
                    0.48 * np.sin(2 * np.pi * 260.0 * ft) * np.exp(-ft * 28.0)
                )
            cur += sixteenth

    if swell_at is not None:
        s0, s1 = max(0, int((swell_at - 1.2) * sr)), min(n, int(swell_at * sr))
        sw_len = s1 - s0
        if sw_len > 10:
            ramp = np.linspace(0.02, 1.0, sw_len) ** 2.4
            sig[s0:s1] += 0.36 * ramp * _bandpass_noise(sw_len, 6000.0, 14000.0, sr, seed=99)
        c_end = min(n, s1 + int(0.25 * sr))
        if c_end > s1:
            ct = np.arange(c_end - s1, dtype=np.float64) / float(sr)
            sig[s1:c_end] += 0.5 * rng.standard_normal(c_end - s1) * np.exp(-ct * 10.0)

    for d_start, d_end in dropout_spans:
        sig[max(0, int(d_start * sr)) : min(n, int(d_end * sr))] = 0.0

    return _to_stereo(sig)


def _synth_bass(
    duration_sec: float = 16.0,
    *,
    base_amp: float = 0.08,
    impact_span: tuple[float, float] | None = None,
    dropout_span: tuple[float, float] | None = None,
    glide_span: tuple[float, float] | None = None,
    octave_jump_at: float | None = None,
    sr: int = SR,
) -> np.ndarray:
    t = _time_axis(duration_sec, sr)
    f0 = np.full_like(t, 55.0)
    amp = np.full_like(t, base_amp)
    if octave_jump_at is not None:
        f0[t >= octave_jump_at] = 110.0
    if glide_span is not None:
        mask = (t >= glide_span[0]) & (t < glide_span[1])
        if np.any(mask):
            f0[mask] = np.geomspace(55.0, 110.0, int(np.sum(mask)))
            amp[mask] = max(base_amp, 0.30)
    if impact_span is not None:
        amp[(t >= impact_span[0]) & (t < impact_span[1])] = 0.45
    if dropout_span is not None:
        amp[(t >= dropout_span[0]) & (t < dropout_span[1])] = 0.005
    phase = 2 * np.pi * np.cumsum(f0) / float(sr)
    return _to_stereo(amp * (0.75 * np.sin(phase) + 0.35 * np.sin(2 * phase)))


def _synth_harmony(
    duration_sec: float = 16.0,
    *,
    bpm: float = 120.0,
    riser_span: tuple[float, float] | None = None,
    ostinato_span: tuple[float, float] | None = None,
    pivot_at: float | None = None,
    tail_at: float | None = None,
    pad_amp: float = 0.14,
    sr: int = SR,
) -> np.ndarray:
    t = _time_axis(duration_sec, sr)
    sig = (
        pad_amp
        * (
            np.sin(2 * np.pi * 261.63 * t)
            + np.sin(2 * np.pi * 329.63 * t)
            + np.sin(2 * np.pi * 392.0 * t)
        )
        / 3.0
    )
    if pivot_at is not None:
        m = t >= pivot_at
        sig[m] = (
            pad_amp
            * (
                np.sin(2 * np.pi * 369.99 * t[m])
                + np.sin(2 * np.pi * 440.0 * t[m])
                + np.sin(2 * np.pi * 523.25 * t[m])
                + 0.7 * np.sin(2 * np.pi * 622.25 * t[m])
            )
            / 3.0
        )
    if riser_span is not None:
        m = (t >= riser_span[0]) & (t < riser_span[1])
        if np.any(m):
            f_sw = np.geomspace(300.0, 4500.0, int(np.sum(m)))
            ph = 2 * np.pi * np.cumsum(f_sw) / float(sr)
            sig[m] += np.linspace(0.05, 0.42, int(np.sum(m))) * (np.sin(ph) + 0.5 * np.sin(2 * ph))
    if ostinato_span is not None:
        step = (60.0 / bpm) / 4.0
        notes = (261.63, 329.63, 392.00, 523.25)
        cur, idx = ostinato_span[0], 0
        while cur < ostinato_span[1]:
            s0, s1 = int(cur * sr), min(len(t), int((cur + step * 0.75) * sr))
            if s1 > s0:
                nt = np.arange(s1 - s0, dtype=np.float64) / float(sr)
                sig[s0:s1] += 0.26 * np.sin(2 * np.pi * notes[idx % 4] * nt) * np.exp(-nt * 18.0)
            cur += step
            idx += 1
    if tail_at is not None:
        m = t >= tail_at
        if np.any(m):
            dt = t[m] - tail_at
            sig[m] = 0.24 * np.sin(2 * np.pi * 261.63 * t[m]) * np.exp(-dt / 0.8)
    return _to_stereo(sig)


# --------------------------------------------------------------------------- Model validation


def test_step5_models_validation_and_coercion() -> None:
    routing = StemRoutingSummary()
    rep = StemAutopsyReport(
        track_id="track_1",
        bpm=124.0,
        target_fps=24,
        pre_beat_anticipation_frames=2,
        stem_routing_summary=routing,  # type: ignore[arg-type]
    )
    assert rep.stem_routing_summary == STEM_AUTOPSY_LAYER_MAP

    # Layer omitted in doc1-style JSON gets derived from stem automatically.
    evt = StemAutopsyEvent.model_validate(
        {
            "event_id": "evt_001",
            "stem": "vocals",
            "type": "vocal_breath_intake",
            "audio_start_sec": 1.0,
            "audio_end_sec": 1.2,
            "visual_trigger_sec": 0.92,
            "bar_beat": "1.2.1",
            "confidence": 0.9,
            "priority": "high",
            "metrics": {"hnr_db": 1.5},
            "director_cue": "push_tight_closeup",
        }
    )
    assert evt.layer == "performance_and_framing"
    assert evt.editorial_lock is False

    # Bool rejection, NaN/Inf rejection, bad span, mismatched layer, extra fields.
    with pytest.raises(ValidationError):
        StemAutopsyEvent(
            event_id="evt_002",
            stem="vocals",
            type="vocal_breath_intake",
            audio_start_sec=2.0,
            audio_end_sec=1.0,
            visual_trigger_sec=2.0,
            director_cue="push_tight_closeup",
            layer="performance_and_framing",
        )
    with pytest.raises(ValidationError):
        StemAutopsyEvent(
            event_id="evt_003",
            stem="vocals",
            type="vocal_breath_intake",
            audio_start_sec=1.0,
            audio_end_sec=1.2,
            visual_trigger_sec=1.0,
            confidence=True,  # type: ignore[arg-type]
            director_cue="push_tight_closeup",
            layer="performance_and_framing",
        )
    with pytest.raises(ValidationError):
        StemAutopsyEvent(
            event_id="evt_004",
            stem="vocals",
            type="vocal_breath_intake",
            audio_start_sec=1.0,
            audio_end_sec=1.2,
            visual_trigger_sec=1.0,
            metrics={"bad": True},  # type: ignore[dict-item]
            director_cue="push_tight_closeup",
            layer="performance_and_framing",
        )
    with pytest.raises(ValidationError):
        StemAutopsyEvent(
            event_id="evt_005",
            stem="vocals",
            type="vocal_breath_intake",
            audio_start_sec=1.0,
            audio_end_sec=1.2,
            visual_trigger_sec=1.0,
            metrics={"bad": float("nan")},
            director_cue="push_tight_closeup",
            layer="performance_and_framing",
        )
    with pytest.raises(ValidationError):
        StemAutopsyEvent(
            event_id="evt_006",
            stem="vocals",
            type="vocal_breath_intake",
            audio_start_sec=1.0,
            audio_end_sec=1.2,
            visual_trigger_sec=1.0,
            director_cue="push_tight_closeup",
            layer="edit_cadence",
        )
    with pytest.raises(ValidationError):
        StemAutopsyReport(pre_beat_anticipation_frames=0)
    with pytest.raises(ValidationError):
        StemAutopsyReport(pre_beat_anticipation_frames=4)
    with pytest.raises(ValidationError):
        StemAutopsyReport(unknown_extra=123)  # type: ignore[call-arg]

    analysis = Analysis(
        duration=4.0,
        tempo_bpm=120.0,
        beats=[0.0, 0.5],
        bars=[0.0],
        bar_intensity=[0.5],
        vocal_windows=[],
        stem_autopsy=rep,
    )
    assert Analysis.model_validate_json(analysis.model_dump_json()).stem_autopsy == rep


# --------------------------------------------------------------------------- F9 Pre-Processing


def test_f9_input_validation_shapes_silence_and_nan() -> None:
    with pytest.raises(MediaToolError):
        analyze_stem_autopsy(None, master_audio=None)
    with pytest.raises(MediaToolError):
        analyze_stem_autopsy({"bass": np.zeros(100)}, sr=0)
    with pytest.raises(MediaToolError):
        analyze_stem_autopsy({"bass": np.zeros(100)}, bpm=0.0)
    with pytest.raises(MediaToolError):
        analyze_stem_autopsy({"bass": np.zeros(100)}, pre_beat_anticipation_frames=4)

    # All-zero digital silence emits empty events safely.
    rep_silent = analyze_stem_autopsy(
        {"vocals": np.zeros((SR * 4, 2), dtype=np.float32)},
        sr=SR,
        use_ml=False,
    )
    assert rep_silent.events == []

    # 1D mono int16 with NaN/Inf sanitized without propagating NaN.
    dur = 12.0
    bass_mono = _synth_bass(dur, base_amp=0.05, impact_span=(6.0, 10.0))[:, 0]
    bass_i16 = (bass_mono * 32767.0).astype(np.int16)
    rep_i16 = analyze_stem_autopsy({"bass": bass_i16}, sr=SR, use_ml=False)
    assert any(e.type == "sub_bass_impact" for e in rep_i16.events)

    bass_nan = bass_mono.copy().astype(np.float64)
    bass_nan[100:110] = np.nan
    bass_nan[200:205] = np.inf
    rep_nan = analyze_stem_autopsy({"bass": bass_nan}, sr=SR, use_ml=False)
    assert all(math.isfinite(e.confidence) for e in rep_nan.events)


def test_f9_cpu_fallback_separation_and_bleed_gating() -> None:
    dur = 16.0
    beats, downbeats = _beats_grid(dur, 120.0)
    mix = (
        _synth_drums(dur, bpm=120.0, dropout_spans=[(10.0, 12.0)])
        + _synth_bass(dur, base_amp=0.05, impact_span=(6.0, 10.0))
        + _synth_harmony(dur, pad_amp=0.22)
    )
    rep = analyze_stem_autopsy(
        None,
        master_audio=mix,
        sr=SR,
        beats=beats,
        downbeats=downbeats,
        bpm=120.0,
        use_ml=False,
    )
    assert rep.stem_routing_summary == STEM_AUTOPSY_LAYER_MAP
    assert [e for e in rep.events if e.stem == "vocals"] == []
    assert rep.events

    # -10 dB drum bleed into vocals is suppressed by +6 dB dominance gate.
    drums = _synth_drums(dur, bpm=120.0, fill_spans=[(10.0, 11.0)])
    bleed_vocals = drums * (10.0 ** (-10.0 / 20.0))
    rep_bleed = analyze_stem_autopsy(
        {"vocals": bleed_vocals, "drums": drums},
        sr=SR,
        beats=beats,
        downbeats=downbeats,
        bpm=120.0,
        use_ml=False,
    )
    assert [e for e in rep_bleed.events if e.stem == "vocals"] == []


def test_f9_mocked_ml_separation_sha256_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    dur = 10.0
    mix = _synth_drums(dur, bpm=120.0) + _synth_bass(dur, base_amp=0.05, impact_span=(4.0, 8.0))
    mix_path = tmp_path / "mix.wav"
    sf.write(str(mix_path), mix, SR)

    calls = 0

    class _FakeSeparator:
        def __init__(self, output_dir: str, output_format: str = "wav") -> None:
            self.out_dir = Path(output_dir)

        def load_model(self) -> None:
            return None

        def separate(self, _audio_file: str) -> list[str]:
            nonlocal calls
            calls += 1
            sf.write(str(self.out_dir / "vocals.wav"), np.zeros((SR * 10, 2), dtype=np.float32), SR)
            sf.write(str(self.out_dir / "drums.wav"), _synth_drums(dur, bpm=120.0), SR)
            sf.write(
                str(self.out_dir / "bass.wav"),
                _synth_bass(dur, base_amp=0.05, impact_span=(4.0, 8.0)),
                SR,
            )
            sf.write(str(self.out_dir / "other.wav"), _synth_harmony(dur), SR)
            return ["vocals.wav", "drums.wav", "bass.wav", "other.wav"]

    fake_pkg = types.ModuleType("audio_separator")
    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = _FakeSeparator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sep_mod)

    orig_find_spec = sa.importlib.util.find_spec
    monkeypatch.setattr(
        sa.importlib.util,
        "find_spec",
        lambda name, pkg=None: object() if name == "audio_separator" else orig_find_spec(name, pkg),
    )

    rep1 = analyze_stem_autopsy(None, master_audio=mix_path, sr=SR, use_ml=True)
    rep2 = analyze_stem_autopsy(None, master_audio=mix_path, sr=SR, use_ml=True)
    assert calls == 1  # second call hits SHA-256 cache
    assert any(e.type == "sub_bass_impact" for e in rep1.events)
    assert rep1 == rep2

    # Cache directory keyed by SHA-256 of mix_path bytes exists.
    sha = hashlib.sha256(mix_path.read_bytes()).hexdigest()
    assert (tmp_path / ".cache" / "mvdirector" / "stem_autopsy" / sha / "bass.wav").is_file()


def test_f9_ml_separation_failure_falls_back_to_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    orig_import = builtins.__import__

    def _boom_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("audio_separator"):
            raise RuntimeError("offline")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _boom_import)
    dur = 12.0
    mix = _synth_drums(dur) + _synth_bass(dur, base_amp=0.05, impact_span=(6.0, 10.0))
    rep = analyze_stem_autopsy(None, master_audio=mix, sr=SR, use_ml=True)
    assert rep.stem_routing_summary == STEM_AUTOPSY_LAYER_MAP


# --------------------------------------------------------------------------- F10-F13 All 16 Cues


def test_f10_all_vocal_cues_and_mono_safety() -> None:
    dur = 20.0
    beats, downbeats = _beats_grid(dur, 120.0)
    voc = _synth_vocals(
        dur,
        breath_at=1.0,
        whisper_span=(4.0, 7.0),
        belt_span=(8.0, 11.0),
        crack_at=13.0,
        stereo_stack_span=(15.0, 19.0),
    )
    rep = analyze_stem_autopsy(
        {"vocals": voc}, sr=SR, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
    )
    types_seen = {e.type for e in rep.events}
    assert {
        "vocal_breath_intake",
        "vocal_delivery_regime",
        "vocal_vulnerability_peak",
        "vocal_stereo_stack",
    } <= types_seen
    cues = {e.director_cue for e in rep.events if e.type == "vocal_delivery_regime"}
    assert {"intimate_macro_shallow_dof", "hero_belt_hold_or_slow_pullback"} <= cues
    vuln = [e for e in rep.events if e.type == "vocal_vulnerability_peak"]
    assert all(e.editorial_lock is True and e.director_cue == "lock_unbroken_eyeline" for e in vuln)

    # Mono vocal stem emits zero vocal_stereo_stack events.
    mono_voc = voc[:, 0]
    rep_mono = analyze_stem_autopsy({"vocals": mono_voc}, sr=SR, use_ml=False)
    assert [e for e in rep_mono.events if e.type == "vocal_stereo_stack"] == []


def test_f11_f12_f13_all_drum_bass_harmony_cues() -> None:
    dur = 22.0
    beats, downbeats = _beats_grid(dur, 120.0)
    drums = _synth_drums(
        dur,
        bpm=120.0,
        fill_spans=[(5.0, 6.0)],
        swell_at=10.0,
        dropout_spans=[(16.0, 18.0)],
        include_hats=False,
    )
    bass = _synth_bass(
        dur, base_amp=0.05, impact_span=(4.0, 8.0), glide_span=(10.0, 10.45), octave_jump_at=14.0
    )
    bass_drop = _synth_bass(dur, base_amp=0.35, dropout_span=(8.0, 12.0))
    harmony = _synth_harmony(
        dur,
        bpm=120.0,
        riser_span=(2.0, 8.0),
        ostinato_span=(9.0, 14.0),
        pivot_at=15.0,
        tail_at=17.0,
    )
    rep = analyze_stem_autopsy(
        {"drums": drums, "bass": bass, "harmony_fx": harmony},
        sr=SR,
        beats=beats,
        downbeats=downbeats,
        bpm=120.0,
        use_ml=False,
    )
    rep_drop = analyze_stem_autopsy(
        {"bass": bass_drop}, sr=SR, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
    )

    seen = {e.type for e in rep.events} | {e.type for e in rep_drop.events}
    assert {
        "drum_fill_transition",
        "percussive_swell",
        "drum_dropout_void",
        "sub_bass_impact",
        "sub_bass_dropout",
        "bass_pitch_glide",
        "bass_register_shift",
        "harmonic_riser_sweep",
        "harmonic_ostinato_entry",
        "harmonic_pivot_cue",
        "reverb_tail_linger",
    } <= seen

    # Master silence gap (> 150 ms flanked by active audio)
    stems_gap = {
        "harmony_fx": _synth_harmony(12.0, pad_amp=0.22),
    }
    stems_gap["harmony_fx"][int(5.0 * SR) : int(5.4 * SR)] = 0.0
    rep_gap = analyze_stem_autopsy(stems_gap, sr=SR, use_ml=False)
    gaps = [e for e in rep_gap.events if e.type == "master_silence_gap"]
    assert gaps and gaps[0].director_cue == "hard_blackout_beat"


# --------------------------------------------------------------------------- F14-F16 & Pipeline


def test_f14_arbitration_demotes_fill_under_lock_without_discarding() -> None:
    dur = 20.0
    beats, downbeats = _beats_grid(dur, 120.0)
    stems = {
        "vocals": _synth_vocals(dur, crack_at=15.5),
        "drums": _synth_drums(dur, bpm=120.0, fill_spans=[(15.0, 16.0)]),
        "bass": _synth_bass(dur, base_amp=0.05, impact_span=(15.0, 19.0)),
        "harmony_fx": _synth_harmony(dur, pad_amp=0.22, pivot_at=15.5),
    }
    rep = analyze_stem_autopsy(
        stems, sr=SR, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
    )
    assert set(STEM_AUTOPSY_LAYER_MAP.values()) <= {e.layer for e in rep.events}
    fills = [e for e in rep.events if e.type == "drum_fill_transition"]
    assert fills
    assert any(f.priority == "low" for f in fills)
    assert [e.event_id for e in rep.events] == [
        f"evt_{i:03d}" for i in range(1, len(rep.events) + 1)
    ]


@pytest.mark.parametrize(("frames", "fps"), [(1, 24), (2, 24), (3, 24), (2, 30)])
def test_f15_pre_beat_anticipation_and_clamping(frames: int, fps: int) -> None:
    dur = 14.0
    beats, downbeats = _beats_grid(dur, 120.0)
    stems = {
        "vocals": _synth_vocals(dur, breath_at=0.02),
        "bass": _synth_bass(dur, base_amp=0.05, impact_span=(6.0, 10.0)),
        "harmony_fx": _synth_harmony(dur, pad_amp=0.04, riser_span=(4.0, 12.0)),
    }
    rep = analyze_stem_autopsy(
        stems,
        sr=SR,
        beats=beats,
        downbeats=downbeats,
        bpm=120.0,
        target_fps=fps,
        pre_beat_anticipation_frames=frames,
        use_ml=False,
    )
    breaths = [e for e in rep.events if e.type == "vocal_breath_intake"]
    assert breaths and breaths[0].visual_trigger_sec == 0.0
    impacts = [e for e in rep.events if e.type == "sub_bass_impact"]
    assert impacts
    assert impacts[0].visual_trigger_sec == pytest.approx(
        max(0.0, impacts[0].audio_start_sec - frames / fps), abs=1e-4
    )
    risers = [e for e in rep.events if e.type == "harmonic_riser_sweep"]
    assert risers and risers[0].visual_trigger_sec == pytest.approx(
        risers[0].audio_start_sec, abs=1e-4
    )


def test_f16_fatigue_boundary_070_vs_071_and_boost() -> None:
    dur = 28.0
    beats, downbeats = _beats_grid(dur, 120.0)
    t = _time_axis(dur, SR)
    # +10.5 dB step at t=14..18s (below 12 dB standard, above 9 dB override threshold).
    amp = np.where((t >= 14.0) & (t < 18.0), 0.168, 0.05)
    bass = _to_stereo(amp * np.sin(2 * np.pi * 45.0 * t))

    bg_070 = BlindGutProfile(
        duration_sec=dur,
        physical_temperature=PhysicalTemperature(),
        fatigue_zones=[FatigueZone(start_sec=10.0, end_sec=24.0, severity=0.70)],
    )
    bg_071 = BlindGutProfile(
        duration_sec=dur,
        physical_temperature=PhysicalTemperature(),
        fatigue_zones=[FatigueZone(start_sec=10.0, end_sec=24.0, severity=0.71)],
    )
    r_070 = analyze_stem_autopsy(
        {"bass": bass},
        sr=SR,
        beats=beats,
        downbeats=downbeats,
        bpm=120.0,
        blind_gut=bg_070,
        use_ml=False,
    )
    r_071 = analyze_stem_autopsy(
        {"bass": bass},
        sr=SR,
        beats=beats,
        downbeats=downbeats,
        bpm=120.0,
        blind_gut=bg_071,
        use_ml=False,
    )
    assert r_070.fatigue_override_zones == []
    assert not [e for e in r_070.events if e.type == "sub_bass_impact"]
    assert len(r_071.fatigue_override_zones) == 1
    imp = [e for e in r_071.events if e.type == "sub_bass_impact"]
    assert imp and imp[0].fatigue_override is True


def test_analysis_pipeline_persistence_and_stereo_sum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dur = 12.0
    lead_v = _synth_vocals(dur, belt_span=(2.0, 6.0))
    backing_v = _synth_vocals(dur, stereo_stack_span=(7.0, 11.0))
    drums = _synth_drums(dur, bpm=120.0)
    bass = _synth_bass(dur, base_amp=0.05, impact_span=(6.0, 10.0))
    mix = lead_v + backing_v + drums + bass

    root = tmp_path / "proj"
    inputs_dir = root / "inputs"
    stems_dir = inputs_dir / "stems"
    stems_dir.mkdir(parents=True)
    sf.write(str(inputs_dir / "mix.wav"), mix, SR)
    sf.write(str(stems_dir / "lead_vocals.wav"), lead_v, SR)
    sf.write(str(stems_dir / "backing_vocals.wav"), backing_v, SR)
    sf.write(str(stems_dir / "drums.wav"), drums, SR)
    sf.write(str(stems_dir / "bass.wav"), bass, SR)

    summed = load_and_sum_stereo_stems(
        [stems_dir / "lead_vocals.wav", stems_dir / "backing_vocals.wav"]
    )
    assert summed.ndim == 2 and summed.shape[1] == 2
    assert not np.allclose(summed[:, 0], summed[:, 1])

    cfg = ProjectConfig(title="M2 Integration")
    cfg.inputs.vocals = None
    cfg.inputs.lyrics = None
    cfg.inputs.stems_dir = "inputs/stems"
    cfg.planning.video_style = VideoStyle.VISUAL
    cfg.video.cut_anticipation_frames = 0  # clamped to 1 in StemAutopsyReport
    proj = Project(root, cfg)

    analysis = analysis_mod.analyze_project(proj)
    assert analysis.stem_autopsy is not None
    assert analysis.stem_autopsy.pre_beat_anticipation_frames == 1
    events_path = root / "stem_autopsy_events.json"
    assert events_path.is_file()
    assert (
        StemAutopsyReport.model_validate_json(events_path.read_text(encoding="utf-8"))
        == analysis.stem_autopsy
    )

    # Non-LocalStateStore (_MemoryState) skips writing stem_autopsy_events.json.
    mem_root = tmp_path / "mem_proj"
    mem_inputs = mem_root / "inputs"
    mem_inputs.mkdir(parents=True)
    sf.write(str(mem_inputs / "mix.wav"), mix, SR)

    class _MemoryState:
        def load_analysis(self) -> Analysis | None:
            return None

        def save_analysis(self, _a: Analysis) -> None:
            pass

        def load_manifest(self) -> Any:
            return None

        def save_manifest(self, _m: Any) -> None:
            pass

        def load_shot_records(self) -> dict[str, Any]:
            return {}

        def save_shot_records(self, _r: Any) -> None:
            pass

    mem_proj = Project(
        root=mem_root,
        config=ProjectConfig(
            title="Mem",
            inputs={"mix": "inputs/mix.wav", "vocals": None, "lyrics": None},
            planning={"video_style": VideoStyle.VISUAL},
        ),
        state=_MemoryState(),  # type: ignore[arg-type]
        storage=LocalAssetStorage(),
    )
    mem_analysis = analysis_mod.analyze_project(mem_proj)
    assert mem_analysis.stem_autopsy is not None
    assert not (mem_root / "stem_autopsy_events.json").exists()

    # Exception inside analyze_stem_autopsy warns and does not abort analyze_project.
    monkeypatch.setattr(
        sa, "analyze_stem_autopsy", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    fallback_analysis = analysis_mod.analyze_project(mem_proj)
    assert fallback_analysis.stem_autopsy is None

    # write_stem_autopsy_events atomic roundtrip
    out_file = tmp_path / "sub" / "stem_autopsy_events.json"
    assert write_stem_autopsy_events(analysis.stem_autopsy, out_file) == out_file
    assert (
        StemAutopsyReport.model_validate_json(out_file.read_text(encoding="utf-8"))
        == analysis.stem_autopsy
    )


def test_r2_regression_fixes_and_boundary_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Beatless/ambient audio (detect_beats returns tempo=0.0) still populates stem_autopsy.
    beatless_root = tmp_path / "beatless_proj"
    (beatless_root / "inputs").mkdir(parents=True)
    t_b = _time_axis(3.0, SR)
    sf.write(
        str(beatless_root / "inputs" / "mix.wav"),
        _to_stereo(0.2 * np.sin(2 * np.pi * 220.0 * t_b)),
        SR,
    )
    monkeypatch.setattr(analysis_mod, "detect_beats", lambda *_a, **_kw: (0.0, []))
    b_cfg = ProjectConfig(title="Beatless")
    b_cfg.inputs.vocals = None
    b_cfg.inputs.lyrics = None
    b_cfg.planning.video_style = VideoStyle.VISUAL
    b_analysis = analysis_mod.analyze_project(Project(beatless_root, b_cfg))
    assert b_analysis.tempo_bpm == 0.0
    assert b_analysis.stem_autopsy is not None
    assert b_analysis.stem_autopsy.bpm == 120.0
    assert (beatless_root / "stem_autopsy_events.json").is_file()

    # 2. Overlapping FatigueZone (a_start < zone.start_sec < a_end) sets fatigue_override=True.
    t_ov = _time_axis(12.0, SR)
    amp_ov = np.where((t_ov >= 5.0) & (t_ov < 11.99), 0.168, 0.05)
    bass_ov = _to_stereo(amp_ov * np.sin(2 * np.pi * 45.0 * t_ov))
    bg_ov = BlindGutProfile(
        duration_sec=12.0,
        physical_temperature=PhysicalTemperature(),
        fatigue_zones=[FatigueZone(start_sec=5.10, end_sec=8.0, severity=0.85)],
    )
    rep_ov = analyze_stem_autopsy(
        {"bass": bass_ov}, sr=SR, bpm=120.0, blind_gut=bg_ov, use_ml=False
    )
    imp_ov = [e for e in rep_ov.events if e.type == "sub_bass_impact"]
    assert imp_ov and imp_ov[0].audio_start_sec < 5.10 < imp_ov[0].audio_end_sec
    assert imp_ov[0].fatigue_override is True

    # 3. 8th-note groove + 16th-note bar-4 fill -> drum_fill_transition; steady 8th -> 0 fills.
    dur_d = 12.0
    n_d = int(round(dur_d * SR))
    steady_8th = np.zeros(n_d, dtype=np.float64)
    for k in range(int(dur_d / 0.25)):
        idx = int(k * 0.25 * SR)
        hit_len = min(int(0.06 * SR), n_d - idx)
        ht = np.arange(hit_len, dtype=np.float64) / float(SR)
        steady_8th[idx : idx + hit_len] += (
            0.35 * np.sin(2 * np.pi * 220.0 * ht) * np.exp(-ht * 25.0)
        )
    rep_steady_8th = analyze_stem_autopsy(
        {"drums": _to_stereo(steady_8th)}, sr=SR, bpm=120.0, use_ml=False
    )
    assert [e for e in rep_steady_8th.events if e.type == "drum_fill_transition"] == []

    fill_8th = steady_8th.copy()
    cur = 7.0
    while cur < 8.0 - 1e-6:
        idx = int(cur * SR)
        hit_len = min(int(0.05 * SR), n_d - idx)
        ft = np.arange(hit_len, dtype=np.float64) / float(SR)
        fill_8th[idx : idx + hit_len] += 0.45 * np.sin(2 * np.pi * 260.0 * ft) * np.exp(-ft * 28.0)
        cur += 0.125
    rep_fill_8th = analyze_stem_autopsy(
        {"drums": _to_stereo(fill_8th)}, sr=SR, bpm=120.0, use_ml=False
    )
    assert any(e.type == "drum_fill_transition" for e in rep_fill_8th.events)

    # 4. Partial stems (vocals + master_audio) do not leak vocals into fallback stems.
    voc_part = _synth_vocals(10.0, crack_at=3.0)
    mix_part = voc_part + _synth_harmony(10.0, pad_amp=0.18)
    rep_part = analyze_stem_autopsy(
        {"vocals": voc_part}, master_audio=mix_part, sr=SR, bpm=120.0, use_ml=False
    )
    assert any(e.stem == "vocals" and e.type == "vocal_vulnerability_peak" for e in rep_part.events)

    # 5. Anti-phase L=-R harmony_fx riser and 5.1 (N, 6) LFE-only bass.
    t_ap = _time_axis(10.0, SR)
    f_sw = np.geomspace(200.0, 2700.0, t_ap.size)
    ph_ap = 2 * np.pi * np.cumsum(f_sw) / float(SR)
    riser_ap = np.linspace(0.05, 0.40, t_ap.size) * np.sin(ph_ap)
    anti_harm = np.column_stack([riser_ap, -riser_ap]).astype(np.float32)
    rep_ap = analyze_stem_autopsy({"harmony_fx": anti_harm}, sr=SR, bpm=120.0, use_ml=False)
    assert any(e.type == "harmonic_riser_sweep" for e in rep_ap.events)

    t_lfe = _time_axis(12.0, SR)
    arr_51 = np.zeros((t_lfe.size, 6), dtype=np.float32)
    lfe_amp = np.where((t_lfe >= 4.0) & (t_lfe < 8.0), 0.5, 0.05)
    arr_51[:, 3] = lfe_amp * np.sin(2 * np.pi * 45.0 * t_lfe)
    rep_lfe = analyze_stem_autopsy({"bass": arr_51}, sr=SR, bpm=120.0, use_ml=False)
    assert any(e.type == "sub_bass_impact" for e in rep_lfe.events)

    # 6a. Decaying tone with 0.25s onset pings must NOT emit reverb_tail_linger.
    t_rt = _time_axis(5.0, SR)
    sig_pings = 0.4 * np.sin(2 * np.pi * 220.0 * t_rt) * np.exp(-t_rt / 1.5)
    for tp in np.arange(0.5, 4.0, 0.25):
        i0 = int(tp * SR)
        i1 = min(t_rt.size, i0 + int(0.05 * SR))
        pt = np.arange(i1 - i0, dtype=np.float64) / float(SR)
        sig_pings[i0:i1] += 0.12 * np.sin(2 * np.pi * 2640.0 * pt) * np.exp(-pt * 30.0)
    rep_pings = analyze_stem_autopsy(
        {"harmony_fx": _to_stereo(sig_pings)}, sr=SR, bpm=120.0, use_ml=False
    )
    assert not any(e.type == "reverb_tail_linger" for e in rep_pings.events)

    # 6b. Steady kick/snare/hat loop must NOT emit percussive_swell.
    rep_no_swell = analyze_stem_autopsy(
        {"drums": _synth_drums(12.0, bpm=120.0, include_hats=True)},
        sr=SR,
        bpm=120.0,
        use_ml=False,
    )
    assert not any(e.type == "percussive_swell" for e in rep_no_swell.events)

    # 6c. Brief -38 dBFS 40 Hz blip must NOT hide a +22 dB 80 Hz sub_bass_impact.
    t_b = _time_axis(12.0, SR)
    blip_40 = np.where((t_b >= 0.4) & (t_b < 0.8), 0.0178, 0.0) * np.sin(2 * np.pi * 40.0 * t_b)
    impact_80 = np.where((t_b >= 5.0) & (t_b < 9.0), 0.40, 0.0316) * np.sin(2 * np.pi * 80.0 * t_b)
    rep_80 = analyze_stem_autopsy(
        {"bass": _to_stereo(blip_40 + impact_80)}, sr=SR, bpm=120.0, use_ml=False
    )
    assert any(e.type == "sub_bass_impact" for e in rep_80.events)

    # 6d. Exact 160 ms silence gap emits master_silence_gap with duration_ms >= 160.0.
    t_gap = _time_axis(5.0, SR)
    h_gap = _to_stereo(0.22 * np.sin(2 * np.pi * 261.63 * t_gap))
    h_gap[int(2.00 * SR) : int(2.16 * SR)] = 0.0
    rep_160 = analyze_stem_autopsy({"harmony_fx": h_gap}, sr=SR, bpm=120.0, use_ml=False)
    gaps_160 = [e for e in rep_160.events if e.type == "master_silence_gap"]
    assert gaps_160 and gaps_160[0].metrics["duration_ms"] >= 160.0

    # 7. Reviewer minor checks: per-run ostinato metrics & uniform non-numeric metric validation.
    h_two_ost = _synth_harmony(22.0, bpm=120.0, ostinato_span=(1.0, 6.0), pad_amp=0.03)
    t_ost = _time_axis(22.0, SR)
    step = (60.0 / 120.0) / 4.0
    notes = (261.63, 329.63, 392.00, 523.25)
    cur_o, idx_o = 12.0, 0
    while cur_o < 18.0:
        s0_o, s1_o = int(cur_o * SR), min(t_ost.size, int((cur_o + step * 0.75) * SR))
        if s1_o > s0_o:
            nt = np.arange(s1_o - s0_o, dtype=np.float64) / float(SR)
            amp_jitter = 0.28 if idx_o % 2 == 0 else 0.14
            h_two_ost[s0_o:s1_o] += (
                amp_jitter * np.sin(2 * np.pi * notes[idx_o % 4] * nt) * np.exp(-nt * 18.0)
            )[:, None]
        cur_o += step
        idx_o += 1
    rep_two_ost = analyze_stem_autopsy({"harmony_fx": h_two_ost}, sr=SR, bpm=120.0, use_ml=False)
    ost_evts = [e for e in rep_two_ost.events if e.type == "harmonic_ostinato_entry"]
    assert len(ost_evts) >= 2
    assert ost_evts[0].metrics["grid_autocorr_peak"] != ost_evts[1].metrics["grid_autocorr_peak"]

    for bad_metric in ("not_a_number", "nan", "inf"):
        with pytest.raises(ValidationError):
            StemAutopsyEvent(
                event_id="evt_999",
                stem="vocals",
                type="vocal_breath_intake",
                audio_start_sec=1.0,
                audio_end_sec=1.2,
                visual_trigger_sec=1.0,
                metrics={"bad": bad_metric},  # type: ignore[dict-item]
                director_cue="push_tight_closeup",
                layer="performance_and_framing",
            )


def test_shorter_master_audio_does_not_fabricate_tail_stems_or_dropouts() -> None:
    voc_18 = _synth_vocals(18.0, breath_at=2.0, belt_span=(4.0, 17.5))

    # 2A: Shorter master without drums must not invent phantom drums/dropouts in [10.0, 18.0].
    mix_10_nodrums = voc_18[: 10 * SR] + _synth_harmony(10.0, pad_amp=0.20)
    rep_2a = analyze_stem_autopsy(
        {"vocals": voc_18},
        master_audio=mix_10_nodrums,
        sr=SR,
        bpm=120.0,
        use_ml=False,
    )
    assert [e for e in rep_2a.events if e.stem in ("drums", "bass")] == []
    assert [e for e in rep_2a.events if e.stem != "vocals" and e.audio_start_sec >= 9.9] == []

    # 2B: Shorter master with active drums+bass must not emit tail drum/bass dropouts at >= 10s.
    mix_10_active = (
        voc_18[: 10 * SR]
        + _synth_drums(10.0, bpm=120.0)
        + _synth_bass(10.0, base_amp=0.12)
        + _synth_harmony(10.0, pad_amp=0.20)
    )
    rep_2b = analyze_stem_autopsy(
        {"vocals": voc_18},
        master_audio=mix_10_active,
        sr=SR,
        bpm=120.0,
        use_ml=False,
    )
    assert [e for e in rep_2b.events if e.type in ("drum_dropout_void", "sub_bass_dropout")] == []


def test_cpu_fallback_detects_drum_dropout_void_without_false_positives() -> None:
    dur = 16.0
    beats, downbeats = _beats_grid(dur, 120.0)
    bass = _synth_bass(dur, base_amp=0.05, impact_span=(6.0, 10.0))
    harm = _synth_harmony(dur, pad_amp=0.22)

    for drop_len in (1.0, 2.0, 4.0):
        mix = _synth_drums(dur, bpm=120.0, dropout_spans=[(10.0, 10.0 + drop_len)]) + bass + harm
        rep = analyze_stem_autopsy(
            None,
            master_audio=mix,
            sr=SR,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            use_ml=False,
        )
        drops = [e for e in rep.events if e.type == "drum_dropout_void"]
        assert drops, f"Expected drum_dropout_void for {drop_len}s dropout in CPU fallback"
        assert all(e.editorial_lock is True for e in drops)
        assert any(
            min(e.audio_end_sec, 10.0 + drop_len) > max(e.audio_start_sec, 10.0) for e in drops
        )

    # Imbalanced mix (-12 dB drums, boosted bass) still detects 2.0s drum_dropout_void.
    imbalanced = (
        0.25 * _synth_drums(dur, bpm=120.0, dropout_spans=[(10.0, 12.0)]) + 1.5 * bass + harm
    )
    rep_imb = analyze_stem_autopsy(
        None,
        master_audio=imbalanced,
        sr=SR,
        beats=beats,
        downbeats=downbeats,
        bpm=120.0,
        use_ml=False,
    )
    assert any(e.type == "drum_dropout_void" for e in rep_imb.events)

    # Active steady drums + loud harmony swell must NOT emit false-positive drum_dropout_void.
    active_mix = _synth_drums(dur, bpm=120.0) + _synth_harmony(dur, pad_amp=0.35)
    rep_active = analyze_stem_autopsy(
        None,
        master_audio=active_mix,
        sr=SR,
        beats=beats,
        downbeats=downbeats,
        bpm=120.0,
        use_ml=False,
    )
    assert [e for e in rep_active.events if e.type == "drum_dropout_void"] == []


def test_load_stereo_input_accepts_str_path_and_wraps_corrupt_transcode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mix = _synth_drums(6.0, bpm=120.0) + _synth_harmony(6.0, pad_amp=0.18)
    wav_path = tmp_path / "mix_str.wav"
    sf.write(str(wav_path), mix, SR)

    rep = analyze_stem_autopsy(None, master_audio=str(wav_path), sr=SR, bpm=120.0, use_ml=False)
    assert rep.stem_routing_summary == STEM_AUTOPSY_LAYER_MAP

    with pytest.raises(MediaToolError, match="Audio file not found"):
        analyze_stem_autopsy(None, master_audio=str(tmp_path / "missing.wav"), sr=SR, use_ml=False)

    # Corrupt transcoded WAV output after sf.LibsndfileError raises MediaToolError.
    from mvdirector import media

    bad_m4a = tmp_path / "bad.m4a"
    bad_m4a.write_bytes(b"not_audio")
    monkeypatch.setattr(media, "transcode_to_wav", lambda _src, dst: dst)
    with pytest.raises(MediaToolError, match="Could not read audio file"):
        sa._load_stereo_file(bad_m4a)


def test_drumless_mix_discontinuity_does_not_fabricate_drum_dropout_void() -> None:
    dur = 10.0
    t = _time_axis(dur, SR)
    fade_in = np.minimum(1.0, t / 0.2)
    fade_out = np.minimum(1.0, (dur - t) / 0.2)
    voc = _to_stereo(0.35 * np.sin(2 * np.pi * 440.0 * t) * fade_in * fade_out)

    # Pure 45 Hz bass with a hard step onset at t=0 or an abrupt cutoff at t=9.2s (no drums).
    step_bass = 0.35 * np.cos(2 * np.pi * 45.0 * t) * fade_out
    cutoff_bass = np.where(t < 9.2, 0.35 * np.sin(2 * np.pi * 45.0 * t) * fade_in, 0.0)
    for bass in (step_bass, cutoff_bass):
        mix = voc + _to_stereo(bass)
        rep_full = analyze_stem_autopsy(None, master_audio=mix, sr=SR, bpm=120.0, use_ml=False)
        assert [e for e in rep_full.events if e.type == "drum_dropout_void"] == []

        rep_partial = analyze_stem_autopsy(
            {"vocals": voc}, master_audio=mix, sr=SR, bpm=120.0, use_ml=False
        )
        assert [e for e in rep_partial.events if e.type == "drum_dropout_void"] == []


def test_stem_autopsy_corrupt_cache_falls_back_to_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug #3: Corrupt cached stem WAVs must not crash _try_ml_separate."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    t = _time_axis(8.0, SR)
    mix = _to_stereo(0.25 * np.sin(2 * np.pi * 220.0 * t))
    mix_path = tmp_path / "mix.wav"
    sf.write(str(mix_path), mix, SR)

    sha = hashlib.sha256(mix_path.read_bytes()).hexdigest()
    cache_dir = tmp_path / ".cache" / "mvdirector" / "stem_autopsy" / sha
    cache_dir.mkdir(parents=True)
    for name in ("vocals.wav", "drums.wav", "bass.wav"):
        (cache_dir / name).write_bytes(b"corrupt_header")

    monkeypatch.setattr(media, "transcode_to_wav", lambda _src, dst: dst)
    rep = analyze_stem_autopsy(None, master_audio=mix_path, sr=SR, use_ml=True)
    assert rep.stem_routing_summary == STEM_AUTOPSY_LAYER_MAP


def test_stem_autopsy_two_stem_ml_separator_does_not_zero_drums_bass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug #4: 2-stem Vocals+Instrumental output must not assign Instrumental to harmony_fx."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    t = _time_axis(12.0, SR)
    drums = np.zeros_like(t)
    for b in range(24):
        idx = int(b * 0.5 * SR)
        drums[idx : idx + 2000] = 0.5 * np.sin(2 * np.pi * 60.0 * np.arange(2000) / SR)
    bass = np.where((t >= 4.0) & (t < 8.0), 0.4, 0.04) * np.sin(2 * np.pi * 45.0 * t)
    mix = _to_stereo(drums + bass)
    mix_path = tmp_path / "mix2.wav"
    sf.write(str(mix_path), mix, SR)

    class _TwoStemSeparator:
        def __init__(self, output_dir: str, output_format: str = "wav") -> None:
            self.out_dir = Path(output_dir)

        def load_model(self) -> None:
            return None

        def separate(self, _audio_file: str) -> list[str]:
            sf.write(str(self.out_dir / "mix_input_(Vocals)_mdx.wav"), np.zeros((SR * 12, 2)), SR)
            sf.write(str(self.out_dir / "mix_input_(Instrumental)_mdx.wav"), mix, SR)
            return ["mix_input_(Vocals)_mdx.wav", "mix_input_(Instrumental)_mdx.wav"]

    fake_pkg = types.ModuleType("audio_separator")
    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = _TwoStemSeparator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sep_mod)
    orig_find_spec = sa.importlib.util.find_spec
    monkeypatch.setattr(
        sa.importlib.util,
        "find_spec",
        lambda name, pkg=None: object() if name == "audio_separator" else orig_find_spec(name, pkg),
    )

    rep = analyze_stem_autopsy(None, master_audio=mix_path, sr=SR, use_ml=True)
    assert any(e.type == "sub_bass_impact" for e in rep.events)


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def unsqueeze(self, _dim: int) -> _FakeTensor:
        return self

    def squeeze(self, _dim: int = 0) -> _FakeTensor:
        return self

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


def test_stem_autopsy_ml_hooks_nan_and_mismatch_fall_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gap: NaN/mismatched torchcrepe, silero_vad, parselmouth, mosqito hooks stay finite."""
    t = _time_axis(10.0, SR)
    voc = _to_stereo(0.28 * np.sin(2 * np.pi * 220.0 * t))
    harm = _to_stereo(0.20 * np.sin(2 * np.pi * 330.0 * t))

    fake_torch = types.ModuleType("torch")
    fake_torch.from_numpy = _FakeTensor  # type: ignore[attr-defined]
    fake_crepe = types.ModuleType("torchcrepe")
    crepe_calls = 0

    def _predict_nan(*_a: Any, **_kw: Any) -> tuple[_FakeTensor, _FakeTensor]:
        nonlocal crepe_calls
        crepe_calls += 1
        return (
            _FakeTensor(np.full(5, np.nan, dtype=np.float32)),
            _FakeTensor(np.full(5, np.nan, dtype=np.float32)),
        )

    fake_crepe.predict = _predict_nan  # type: ignore[attr-defined]
    fake_vad = types.ModuleType("silero_vad")
    fake_vad.load_silero_vad = object  # type: ignore[attr-defined]
    fake_vad.get_speech_timestamps = lambda *_a, **_kw: [{"start": 0, "end": 16000}]  # type: ignore[attr-defined]

    fake_pm = types.ModuleType("parselmouth")
    fake_pm.Sound = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("praat crash"))  # type: ignore[attr-defined]

    fake_mosqito = types.ModuleType("mosqito")
    fake_sq = types.ModuleType("mosqito.sq_metrics")
    fake_sq.roughness_dw = lambda *_a, **_kw: (np.array([np.nan, np.inf]), None, None)  # type: ignore[attr-defined]
    fake_mosqito.sq_metrics = fake_sq  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torchcrepe", fake_crepe)
    monkeypatch.setitem(sys.modules, "silero_vad", fake_vad)
    monkeypatch.setitem(sys.modules, "parselmouth", fake_pm)
    monkeypatch.setitem(sys.modules, "mosqito", fake_mosqito)
    monkeypatch.setitem(sys.modules, "mosqito.sq_metrics", fake_sq)

    orig_find_spec = sa.importlib.util.find_spec
    monkeypatch.setattr(
        sa.importlib.util,
        "find_spec",
        lambda name, pkg=None: (
            object()
            if name in {"torch", "torchcrepe", "silero_vad", "parselmouth", "mosqito"}
            else orig_find_spec(name, pkg)
        ),
    )

    rep = analyze_stem_autopsy({"vocals": voc, "harmony_fx": harm}, sr=SR, use_ml=True)
    assert crepe_calls >= 1
    assert StemAutopsyReport.model_validate(rep.model_dump()) == rep
    for evt in rep.events:
        assert math.isfinite(evt.confidence)
        assert all(math.isfinite(v) for v in evt.metrics.values())


def test_analyze_project_removes_stale_sidecars_when_step1_or_step5_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug #7: Failed re-analysis must not leave stale sidecar JSONs contradicting analysis."""
    proj_dir = tmp_path / "stale_proj"
    (proj_dir / "inputs").mkdir(parents=True)
    t = _time_axis(4.0, SR)
    mix = _to_stereo(0.2 * np.sin(2 * np.pi * 220.0 * t))
    sf.write(str(proj_dir / "inputs" / "mix.wav"), mix, SR)

    cfg = ProjectConfig(title="StaleSidecar")
    cfg.inputs.vocals = None
    cfg.inputs.lyrics = None
    cfg.planning.video_style = VideoStyle.VISUAL
    proj = Project(proj_dir, cfg)

    a1 = analysis_mod.analyze_project(proj)
    assert a1.blind_gut is not None
    assert a1.stem_autopsy is not None
    assert (proj_dir / "blind_gut_profile.json").is_file()
    assert (proj_dir / "stem_autopsy_events.json").is_file()

    with monkeypatch.context() as mp:
        mp.setattr(
            bg,
            "analyze_blind_gut",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("step1 boom")),
        )
        a2 = analysis_mod.analyze_project(proj)
        assert a2.blind_gut is None
        assert not (proj_dir / "blind_gut_profile.json").is_file()
        assert (proj_dir / "stem_autopsy_events.json").is_file()

    with monkeypatch.context() as mp:
        mp.setattr(
            sa,
            "analyze_stem_autopsy",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("step5 boom")),
        )
        a3 = analysis_mod.analyze_project(proj)
        assert a3.blind_gut is not None
        assert (proj_dir / "blind_gut_profile.json").is_file()
        assert a3.stem_autopsy is None
        assert not (proj_dir / "stem_autopsy_events.json").is_file()


def test_r2_bug1_mosqito_nan_roughness_with_harmonic_pivot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 Bug #1: mosqito roughness_dw returning NaN/Inf on harmonic_pivot_cue must not crash."""
    t = _time_axis(12.0, SR)
    c_maj = (
        np.sin(2 * np.pi * 261.63 * t)
        + np.sin(2 * np.pi * 329.63 * t)
        + np.sin(2 * np.pi * 392.0 * t)
    ) / 3.0
    fs_dim = (
        np.sin(2 * np.pi * 369.99 * t)
        + np.sin(2 * np.pi * 440.0 * t)
        + np.sin(2 * np.pi * 523.25 * t)
    ) / 3.0
    harm = 0.22 * np.where(t < 6.0, c_maj, fs_dim)

    fake_mosqito = types.ModuleType("mosqito")
    fake_sq = types.ModuleType("mosqito.sq_metrics")
    monkeypatch.setitem(sys.modules, "mosqito", fake_mosqito)
    monkeypatch.setitem(sys.modules, "mosqito.sq_metrics", fake_sq)
    fake_mosqito.sq_metrics = fake_sq  # type: ignore[attr-defined]

    orig_find_spec = sa.importlib.util.find_spec
    monkeypatch.setattr(
        sa.importlib.util,
        "find_spec",
        lambda name, pkg=None: object() if name == "mosqito" else orig_find_spec(name, pkg),
    )

    for ret_tuple in (
        (np.array([np.nan, np.inf]), None, None),
        (np.array([0.1, np.nan]), None, None, None),
        (np.array([0.42, 0.48]), None, None, None),
    ):
        fake_sq.roughness_dw = lambda *_a, _r=ret_tuple, **_kw: _r  # type: ignore[attr-defined]
        rep = analyze_stem_autopsy({"harmony_fx": _to_stereo(harm)}, sr=SR, bpm=120.0, use_ml=True)
        assert any(e.type == "harmonic_pivot_cue" for e in rep.events)
        assert StemAutopsyReport.model_validate(rep.model_dump()) == rep


def test_r2_bug2_torchcrepe_nan_periodicity_inside_bass_glide(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 Bug #2: torchcrepe NaN periodicity bridged by max_gap=2 must not emit NaN metric."""
    dur = 10.0
    t = _time_axis(dur, SR)
    f0 = np.full_like(t, 55.0)
    mask = (t >= 4.0) & (t < 4.45)
    f0[mask] = np.geomspace(55.0, 110.0, int(np.sum(mask)))
    phase = 2 * np.pi * np.cumsum(f0) / float(SR)
    bass = _to_stereo(0.30 * (0.75 * np.sin(phase) + 0.35 * np.sin(2 * phase)))

    n_f = int(dur * 100) + 5
    f0_arr = np.full(n_f, 55.0, dtype=np.float32)
    f0_arr[400:445] = np.geomspace(55.0, 110.0, 45).astype(np.float32)
    pd_arr = np.full(n_f, 0.95, dtype=np.float32)
    pd_arr[415] = np.nan

    fake_torch = types.ModuleType("torch")
    fake_torch.from_numpy = _FakeTensor  # type: ignore[attr-defined]
    fake_crepe = types.ModuleType("torchcrepe")
    crepe_calls = 0

    def _predict(*_a: Any, **_kw: Any) -> tuple[_FakeTensor, _FakeTensor]:
        nonlocal crepe_calls
        crepe_calls += 1
        return _FakeTensor(f0_arr), _FakeTensor(pd_arr)

    fake_crepe.predict = _predict  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torchcrepe", fake_crepe)
    orig_find_spec = sa.importlib.util.find_spec
    monkeypatch.setattr(
        sa.importlib.util,
        "find_spec",
        lambda name, pkg=None: (
            object() if name in {"torch", "torchcrepe"} else orig_find_spec(name, pkg)
        ),
    )

    rep = analyze_stem_autopsy({"bass": bass}, sr=SR, bpm=120.0, use_ml=True)
    assert crepe_calls == 1
    assert any(e.type == "bass_pitch_glide" for e in rep.events)
    assert StemAutopsyReport.model_validate(rep.model_dump()) == rep


@pytest.mark.parametrize("n_samples", [64, 500, 1000, 1500, 2047, 2048, 4096])
def test_r3_bug1_stem_autopsy_short_active_audio_below_2048_samples(n_samples: int) -> None:
    """R3 Bug #1: Short active audio (< _MIN_ANALYSIS_SAMPLES) returns a valid empty report."""
    t = np.arange(n_samples, dtype=np.float64) / float(sa.STEM_DSP_SR)
    tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.column_stack([tone, tone])

    rep_harm = analyze_stem_autopsy({"harmony_fx": stereo}, sr=sa.STEM_DSP_SR, use_ml=False)
    assert rep_harm.events == []
    assert StemAutopsyReport.model_validate(rep_harm.model_dump()) == rep_harm

    rep_master = analyze_stem_autopsy(None, master_audio=stereo, sr=sa.STEM_DSP_SR, use_ml=False)
    assert rep_master.events == []
    assert StemAutopsyReport.model_validate(rep_master.model_dump()) == rep_master

    # Low sample rate short input that resamples to < 4410 samples at 44.1 kHz is also guarded.
    low_sr = 8000
    t_low = np.arange(100, dtype=np.float64) / float(low_sr)
    stereo_low = np.column_stack([0.25 * np.sin(2.0 * np.pi * 440.0 * t_low)] * 2)
    rep_low = analyze_stem_autopsy(None, master_audio=stereo_low, sr=low_sr, use_ml=False)
    assert rep_low.events == []
    assert StemAutopsyReport.model_validate(rep_low.model_dump()) == rep_low

    # Direct internal DSP helper calls remain safe on < 2048-sample buffers.
    short_buf = stereo[: min(n_samples, 500)]
    stems_map: dict[str, np.ndarray] = {}
    populated = sa._populate_fallback_stems(
        loaded_stems=stems_map,
        master_stereo=short_buf,
        master_source=None,
        n_samples=short_buf.shape[0],
        master_len=short_buf.shape[0],
        sr=sa.STEM_DSP_SR,
        use_ml=False,
    )
    assert populated == {"drums", "bass", "harmony_fx"}
    for key in sa._CANONICAL_STEMS:
        stems_map.setdefault(key, np.zeros_like(short_buf))
    clean, active = sa._gate_bleed_and_noise(stems_map, sr=sa.STEM_DSP_SR, override_zones=())
    assert not any(active.values())
    assert (
        sa._analyze_harmony_fx(
            clean["harmony_fx"],
            aligned_stems=stems_map,
            master_stereo=short_buf,
            sr=sa.STEM_DSP_SR,
            bpm=120.0,
            beats=np.array([0.0]),
            downbeats=np.array([0.0]),
            harmony_active=True,
            override_zones=(),
            use_ml=False,
        )
        == []
    )


def test_qa_stem_autopsy_validation_and_symlink_writer(tmp_path: Path) -> None:
    tone = np.zeros((44100, 2), dtype=np.float64)
    with pytest.raises(MediaToolError):
        analyze_stem_autopsy({"vocals": tone}, sr=44100, target_fps=5000, use_ml=False)
    with pytest.raises(MediaToolError):
        analyze_stem_autopsy({"vocals": tone}, sr=44100, bpm=50000.0, use_ml=False)
    with pytest.raises(MediaToolError):
        analyze_stem_autopsy({"vocals": tone}, sr=44100, bpm=2.0, use_ml=False)
    with pytest.raises(MediaToolError):
        analyze_stem_autopsy({"vocals": tone}, sr=44100, beats=[True, 1.0], use_ml=False)  # type: ignore[list-item]
    with pytest.raises(MediaToolError):
        analyze_stem_autopsy({"vocals": "bad\x00path.wav"}, sr=44100, use_ml=False)

    victim = tmp_path / "victim.txt"
    victim.write_text("SECRET", encoding="utf-8")
    link = tmp_path / "stem_autopsy_events.json"
    link.symlink_to(victim)
    with pytest.raises(MediaToolError):
        sa.write_stem_autopsy_events(StemAutopsyReport(), link)
    assert victim.read_text(encoding="utf-8") == "SECRET"

    out_dir = tmp_path / "as_dir"
    out_dir.mkdir()
    with pytest.raises(MediaToolError):
        sa.write_stem_autopsy_events(StemAutopsyReport(), out_dir)


def test_qa_ml_cache_blocks_symlinks_and_outside_separator_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    outside = tmp_path / "outside_victim.wav"
    outside.write_bytes(b"PRECIOUS_DATA")
    dangling_target = tmp_path / "dangling_target.wav"

    arr = np.zeros((4410, 2), dtype=np.float64)
    sha = sa._audio_sha256(None, arr)
    cdir = fake_home / ".cache" / "mvdirector" / "stem_autopsy" / sha
    cdir.mkdir(parents=True)

    # 1. Symlinked cached stem must neither be loaded nor unlinked.
    cached_link = cdir / "vocals.wav"
    cached_link.symlink_to(outside)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    orig_find_spec = sa.importlib.util.find_spec
    monkeypatch.setattr(
        sa.importlib.util,
        "find_spec",
        lambda name, pkg=None: None if name == "audio_separator" else orig_find_spec(name, pkg),
    )
    assert sa._try_ml_separate(arr, None, sr=44100, n_samples=4410, master_len=4410) == {}
    assert cached_link.is_symlink()
    assert outside.read_bytes() == b"PRECIOUS_DATA"

    # 2. Dangling symlink on mix_input.wav must be refused without creating external target.
    mix_link = cdir / "mix_input.wav"
    mix_link.symlink_to(dangling_target)

    fake_pkg = types.ModuleType("audio_separator")
    fake_sub = types.ModuleType("audio_separator.separator")

    class _BadSeparator:
        def __init__(self, output_dir: str, output_format: str = "wav") -> None:
            self.output_dir = output_dir

        def load_model(self) -> None:
            pass

        def separate(self, _path: str) -> list[str]:
            return [str(outside)]

    fake_sub.Separator = _BadSeparator  # type: ignore[attr-defined]
    fake_pkg.separator = fake_sub  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sub)
    monkeypatch.setattr(
        sa.importlib.util,
        "find_spec",
        lambda name, pkg=None: object() if name == "audio_separator" else orig_find_spec(name, pkg),
    )
    assert sa._try_ml_separate(arr, None, sr=44100, n_samples=4410, master_len=4410) == {}
    assert not dangling_target.exists()

    # 3. Separator returning an outside path must NOT move or delete the external file.
    mix_link.unlink()
    assert sa._try_ml_separate(arr, None, sr=44100, n_samples=4410, master_len=4410) == {}
    assert outside.exists() and outside.read_bytes() == b"PRECIOUS_DATA"


def test_gate_bleed_and_noise_streams_float32_and_handles_silent_stems() -> None:
    """Streaming bleed gate stores compact float32 outputs and skips silent stems cleanly."""
    import tracemalloc

    dur = 12.0
    t = _time_axis(dur, SR)
    vocals = np.column_stack(
        [
            0.35 * np.sin(2 * np.pi * 440.0 * t),
            0.25 * np.sin(2 * np.pi * 440.0 * t + 0.3),
        ]
    ).astype(np.float32)
    drums = _synth_drums(dur, bpm=120.0).astype(np.float32)
    silent = np.zeros_like(vocals, dtype=np.float32)

    stems = {
        "vocals": vocals,
        "drums": drums,
        "bass": silent,
        "harmony_fx": silent.copy(),
    }

    tracemalloc.start()
    try:
        clean, active = sa._gate_bleed_and_noise(stems, sr=SR, override_zones=())
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert active["vocals"] is True
    assert active["drums"] is True
    assert active["bass"] is False
    assert active["harmony_fx"] is False
    for key in sa._CANONICAL_STEMS:
        assert clean[key].dtype == np.float32
        assert clean[key].shape == vocals.shape
    assert float(np.max(np.abs(clean["bass"]))) == 0.0
    # Streaming float32/complex64 gating on a 12s 44.1 kHz stereo track stays compact (<120 MB).
    assert peak_bytes < 120 * 1024 * 1024, (
        f"Unexpectedly high peak memory: {peak_bytes / 1e6:.1f} MB"
    )


def test_chunked_extract_f0_matches_unchunked_librosa_yin() -> None:
    """Chunked YIN spans multiple 1024-frame windows and matches unchunked frame alignment."""
    import librosa

    dur = 15.0  # ~1500 frames at 10ms hop -> crosses the 1024-frame chunk boundary
    t = np.linspace(0.0, dur, int(dur * sa._ML_F0_SR), endpoint=False, dtype=np.float32)
    wav = (0.4 * np.sin(2 * np.pi * (80.0 + 40.0 * t / dur) * t)).astype(np.float32)

    chunked, period = sa._extract_f0(
        wav, fmin=28.0, fmax=220.0, frame_length=2048, hop_length=160, use_ml=False
    )
    direct = librosa.yin(
        wav, fmin=28.0, fmax=220.0, sr=sa._ML_F0_SR, frame_length=2048, hop_length=160, center=False
    )

    assert period is None
    assert chunked.shape == direct.shape
    assert np.allclose(chunked, direct, rtol=1e-5, atol=1e-4)


# --------------------------------------------------------------------------- SF-97 M1 Tests


def _sparse_backbeat_drums(
    duration_sec: float = 12.0,
    *,
    hit_times: Sequence[float] = (),
    sr: int = SR,
) -> np.ndarray:
    n = int(round(duration_sec * sr))
    sig = np.zeros(n, dtype=np.float64)
    for t0 in hit_times:
        idx = int(round(t0 * sr))
        hit_len = min(int(0.14 * sr), n - idx)
        if hit_len > 16:
            ht = np.arange(hit_len, dtype=np.float64) / float(sr)
            sig[idx : idx + hit_len] += (
                0.55
                * np.sin(2.0 * np.pi * (95.0 * np.exp(-ht * 18.0) + 45.0) * ht)
                * np.exp(-ht * 16.0)
            )
    return _to_stereo(sig)


def test_sf97_m1_stem_active_spans_single_file_and_no_extra_stft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-file fallback emits accurate stem_active_spans without extra STFT or RMS calls."""
    import librosa

    dur = 16.0
    voc = _synth_vocals(dur, belt_span=(1.0, 7.0))
    harm = _synth_harmony(dur, pad_amp=0.22)
    mix_no_drums = voc + harm

    # Verify _gate_bleed_and_noise with out_spans performs identical STFT/RMS call counts.
    stems_map = {
        "vocals": voc,
        "drums": np.zeros_like(voc),
        "bass": np.zeros_like(voc),
        "harmony_fx": harm,
    }
    stft_calls = 0
    rms_calls = 0
    orig_stft = librosa.stft
    orig_rms = sa._fast_stereo_rms_envelope

    def _counting_stft(*args: Any, **kwargs: Any) -> Any:
        nonlocal stft_calls
        stft_calls += 1
        return orig_stft(*args, **kwargs)

    def _counting_rms(*args: Any, **kwargs: Any) -> Any:
        nonlocal rms_calls
        rms_calls += 1
        return orig_rms(*args, **kwargs)

    monkeypatch.setattr(librosa, "stft", _counting_stft)
    monkeypatch.setattr(sa, "_fast_stereo_rms_envelope", _counting_rms)

    clean_no_out, active_no_out = sa._gate_bleed_and_noise(stems_map, sr=SR, override_zones=())
    stft_without = stft_calls
    rms_without = rms_calls

    stft_calls = 0
    rms_calls = 0
    spans_out: dict[Any, list[TimeSpan]] = {}
    clean_with_out, active_with_out = sa._gate_bleed_and_noise(
        stems_map, sr=SR, override_zones=(), out_spans=spans_out
    )
    assert stft_calls == stft_without
    assert rms_calls == rms_without
    assert active_with_out == active_no_out
    for k in CANONICAL_STEMS:
        assert np.array_equal(clean_with_out[k], clean_no_out[k])

    monkeypatch.undo()

    # Single-file fallback on vocal + harmony mix (CPU DSP fallback separates harmonic vs drums):
    # drums must be silent, and harmony_fx covers the active mix.
    rep = analyze_stem_autopsy(None, master_audio=mix_no_drums, sr=SR, bpm=120.0, use_ml=False)
    assert set(rep.stem_active_spans.keys()) == set(CANONICAL_STEMS)
    assert rep.stem_active_spans["drums"] == []
    assert any(sp.overlap(0.5, 15.5) > 10.0 for sp in rep.stem_active_spans["harmony_fx"])

    # With vocals stem + master_audio (no drums): vocals matches [1, 7], drums [].
    rep_voc_mix = analyze_stem_autopsy(
        {"vocals": voc}, master_audio=mix_no_drums, sr=SR, bpm=120.0, use_ml=False
    )
    assert rep_voc_mix.stem_active_spans["drums"] == []
    assert any(sp.overlap(1.0, 7.0) > 4.0 for sp in rep_voc_mix.stem_active_spans["vocals"])
    assert any(sp.overlap(0.5, 15.5) > 10.0 for sp in rep_voc_mix.stem_active_spans["harmony_fx"])

    # Second-half drums only: [8s, 16s] covered, [0s, 7s] excluded.
    drums_second_half = _synth_drums(dur, bpm=120.0, dropout_spans=[(0.0, 7.5)])
    rep_half = analyze_stem_autopsy(
        {"vocals": voc, "drums": drums_second_half, "harmony_fx": harm},
        sr=SR,
        bpm=120.0,
        use_ml=False,
    )
    drum_spans = rep_half.stem_active_spans["drums"]
    assert drum_spans
    assert sum(sp.overlap(0.0, 7.0) for sp in drum_spans) == 0.0
    assert sum(sp.overlap(8.0, 16.0) for sp in drum_spans) >= 6.0


def test_sf97_m1_sparse_half_time_drums_preserved_and_short_blip_dropped() -> None:
    """Sparse/half-time drum grooves merge across ~1.0s gaps; isolated <0.35s blips drop."""
    dur = 12.0
    # Half-time backbeat at 120 BPM (2 & 4 -> 1.0s intervals)
    half_time_hits = [1.0 + i * 1.0 for i in range(9)]
    drums_sparse = _sparse_backbeat_drums(dur, hit_times=half_time_hits)
    rep_sparse = analyze_stem_autopsy({"drums": drums_sparse}, sr=SR, bpm=120.0, use_ml=False)
    assert rep_sparse.stem_active_spans["drums"]
    assert sum(sp.overlap(1.0, 10.0) for sp in rep_sparse.stem_active_spans["drums"]) >= 7.0

    # 65 BPM sparse groove (~0.923s inter-beat gaps)
    beat_65 = 60.0 / 65.0
    hits_65 = [1.0 + i * beat_65 for i in range(10)]
    drums_65 = _sparse_backbeat_drums(dur, hit_times=hits_65)
    rep_65 = analyze_stem_autopsy({"drums": drums_65}, sr=SR, bpm=65.0, use_ml=False)
    assert rep_65.stem_active_spans["drums"]
    assert sum(sp.overlap(1.0, 10.0) for sp in rep_65.stem_active_spans["drums"]) >= 7.0

    # Isolated < 0.35s bleed blip with no neighbors within 1.35s must be dropped.
    drums_blip = _sparse_backbeat_drums(dur, hit_times=[5.0])
    rep_blip = analyze_stem_autopsy({"drums": drums_blip}, sr=SR, bpm=120.0, use_ml=False)
    assert rep_blip.stem_active_spans["drums"] == []


def test_sf97_m1_backwards_compatibility_and_validation() -> None:
    """Legacy reports, boolean rejection, bounds checks, silence, and sub-min tracks."""
    # Legacy JSON without stem_active_spans loads with {}.
    legacy_json = '{"track_id": "legacy_1", "bpm": 120.0}'
    legacy_rep = StemAutopsyReport.model_validate_json(legacy_json)
    assert legacy_rep.stem_active_spans == {}

    # Boolean rejection on TimeSpan and stem_active_spans.
    with pytest.raises(ValidationError):
        TimeSpan(start=True, end=2.0)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TimeSpan(start=0.0, end=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        StemAutopsyReport(stem_active_spans={"vocals": [{"start": True, "end": 2.0}]})  # type: ignore[dict-item]

    # Bounds and shape validation on stem_active_spans.
    with pytest.raises(ValidationError):
        StemAutopsyReport(stem_active_spans={"vocals": [TimeSpan(start=-0.1, end=1.0)]})
    with pytest.raises(ValidationError):
        StemAutopsyReport(stem_active_spans={"vocals": [TimeSpan(start=2.0, end=2.0)]})
    with pytest.raises(ValidationError):
        StemAutopsyReport(stem_active_spans={"vocals": [TimeSpan(start=3.0, end=1.0)]})
    with pytest.raises(ValidationError):
        StemAutopsyReport(stem_active_spans="not_a_dict")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        StemAutopsyReport(stem_active_spans={"vocals": "not_a_list"})  # type: ignore[dict-item]

    # Round-trip equality.
    rep = StemAutopsyReport(
        track_id="rt_1",
        stem_active_spans={
            "vocals": [TimeSpan(start=0.5, end=4.0)],
            "drums": [],
            "bass": [TimeSpan(start=1.0, end=3.5)],
            "harmony_fx": [],
        },
    )
    assert StemAutopsyReport.model_validate(rep.model_dump()) == rep
    assert StemAutopsyReport.model_validate_json(rep.model_dump_json()) == rep

    # Digital silence -> all 4 canonical keys with empty lists.
    rep_silent = analyze_stem_autopsy(
        {"vocals": np.zeros((SR * 3, 2), dtype=np.float32)}, sr=SR, use_ml=False
    )
    assert rep_silent.stem_active_spans == {k: [] for k in CANONICAL_STEMS}

    # Sub-minimum (< 0.10s) -> unmeasured {}.
    rep_sub = analyze_stem_autopsy(
        {"harmony_fx": _to_stereo(0.2 * np.sin(2 * np.pi * 440.0 * _time_axis(0.05)))},
        sr=SR,
        use_ml=False,
    )
    assert rep_sub.stem_active_spans == {}


def test_sf97_m1_percussion_peak_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    """drum_fill_transition and percussive_swell only survive when overlapping active drum spans."""
    dur = 12.0
    harm = _synth_harmony(dur, pad_amp=0.22)
    rep_no_drums = analyze_stem_autopsy({"harmony_fx": harm}, sr=SR, bpm=120.0, use_ml=False)
    assert rep_no_drums.stem_active_spans["drums"] == []
    assert not any(
        e.type in ("drum_fill_transition", "percussive_swell") for e in rep_no_drums.events
    )

    # Even if _analyze_drums produces phantom fill/swell outside drum spans, alignment drops them
    # while keeping drum_dropout_void.
    drums_second_half = _synth_drums(dur, bpm=120.0, dropout_spans=[(0.0, 6.0)])
    monkeypatch.setattr(
        sa,
        "_analyze_drums",
        lambda *_a, **_kw: [
            {
                "stem": "drums",
                "type": "drum_fill_transition",
                "audio_start_sec": 1.0,
                "audio_end_sec": 2.0,
                "confidence": 0.9,
                "priority": "high",
                "metrics": {"onset_density_ratio": 2.5},
                "director_cue": "bridge_location_swap",
                "editorial_lock": False,
            },
            {
                "stem": "drums",
                "type": "percussive_swell",
                "audio_start_sec": 2.5,
                "audio_end_sec": 3.5,
                "confidence": 0.9,
                "priority": "high",
                "metrics": {"hf_4_16khz_rise_db": 12.0},
                "director_cue": "whip_pan_or_match_cut_prep",
                "editorial_lock": False,
            },
            {
                "stem": "drums",
                "type": "drum_dropout_void",
                "audio_start_sec": 3.5,
                "audio_end_sec": 5.0,
                "confidence": 0.94,
                "priority": "critical",
                "metrics": {"drum_drop_db": 35.0},
                "director_cue": "suppress_cuts_enforce_camera_glide",
                "editorial_lock": True,
            },
            {
                "stem": "drums",
                "type": "drum_fill_transition",
                "audio_start_sec": 8.0,
                "audio_end_sec": 9.0,
                "confidence": 0.9,
                "priority": "high",
                "metrics": {"onset_density_ratio": 2.5},
                "director_cue": "bridge_location_swap",
                "editorial_lock": False,
            },
        ],
    )
    rep = analyze_stem_autopsy(
        {"drums": drums_second_half, "harmony_fx": harm}, sr=SR, bpm=120.0, use_ml=False
    )
    fills = [e for e in rep.events if e.type == "drum_fill_transition"]
    swells = [e for e in rep.events if e.type == "percussive_swell"]
    dropouts = [e for e in rep.events if e.type == "drum_dropout_void"]
    assert len(fills) == 1 and fills[0].audio_start_sec >= 7.5
    assert swells == []
    assert len(dropouts) == 1


def _make_track(
    stem_id: str,
    name: str,
    role: Any,
    spans: list[TimeSpan],
    *,
    active_fraction: float | None = None,
    energy_share: float = 0.25,
) -> StemTrackInfo:
    frac = active_fraction if active_fraction is not None else (0.5 if spans else 0.0)
    return StemTrackInfo(
        id=stem_id,
        name=name,
        role=role,
        path=f"inputs/stems/{stem_id}.wav",
        active_fraction=frac,
        energy_share=energy_share,
        active_spans=spans,
    )


def _base_analysis(
    *,
    stems: StemArrangement | None = None,
    autopsy_spans: dict[Any, list[TimeSpan]] | None = None,
) -> Analysis:
    report = (
        StemAutopsyReport(stem_active_spans=autopsy_spans) if autopsy_spans is not None else None
    )
    return Analysis(
        duration=24.0,
        tempo_bpm=120.0,
        beats=[0.0, 0.5],
        bars=[0.0],
        bar_intensity=[0.5],
        vocal_windows=[],
        stems=stems,
        stem_autopsy=report,
    )


def test_sf97_m1_resolve_stem_presence_all_sources_and_boundaries() -> None:
    """resolve_stem_presence handles multi-stem, 2-stem, partial, single-file, and legacy."""
    # Role mapping across all StemRole categories.
    assert stem_role_to_canonical("lead_vocals") == "vocals"
    assert stem_role_to_canonical("backing_vocals") == "vocals"
    assert stem_role_to_canonical("vocals") == "vocals"
    assert stem_role_to_canonical("drums") == "drums"
    assert stem_role_to_canonical("percussion") == "drums"
    assert stem_role_to_canonical("bass") == "bass"
    for harm_role in (
        "guitar",
        "keys",
        "strings",
        "synth",
        "brass",
        "woodwinds",
        "instrumental",
        "fx",
        "other",
    ):
        assert stem_role_to_canonical(harm_role) == "harmony_fx"  # type: ignore[arg-type]

    # Argument validation & None / legacy / invalid intervals.
    with pytest.raises(ValueError):
        resolve_stem_presence(None, start=0.0)
    with pytest.raises(ValueError):
        resolve_stem_presence(None, end=2.0)

    assert resolve_stem_presence(None) == StemPresence(
        known=False, present_stems=(), absent_stems=(), present_labels=()
    )
    legacy_analysis = _base_analysis(stems=None, autopsy_spans={})
    assert resolve_stem_presence(legacy_analysis).known is False
    assert resolve_stem_presence(legacy_analysis, start=2.0, end=2.0).known is False
    assert resolve_stem_presence(legacy_analysis, start=float("nan"), end=2.0).known is False

    # Negative interval bounds must return unknown even when stems/autopsy are populated.
    a_single_basic = _base_analysis(
        stems=None,
        autopsy_spans={
            "vocals": [TimeSpan(start=0.0, end=10.0)],
            "drums": [],
            "bass": [],
            "harmony_fx": [],
        },
    )
    assert resolve_stem_presence(a_single_basic, start=-0.5, end=2.0) == StemPresence(
        known=False, present_stems=(), absent_stems=(), present_labels=()
    )
    assert resolve_stem_presence(a_single_basic, start=-2.0, end=-1.0).known is False

    # Exact IEEE-754 boundary: 0.3 - 0.1 = 0.19999999999999998 on [0.0, 1.0] -> present (>= 0.20).
    a_float_edge = _base_analysis(
        stems=None,
        autopsy_spans={
            "vocals": [TimeSpan(start=0.1, end=0.3)],
            "drums": [TimeSpan(start=1.1, end=1.85)],
            "bass": [],
            "harmony_fx": [],
        },
    )
    p_frac_edge = resolve_stem_presence(a_float_edge, start=0.0, end=1.0)
    assert p_frac_edge.is_present("vocals")
    # 1.85 - 1.1 = 0.7499999999999998 on [0.0, 10.0] -> present (>= 0.75s min_overlap_seconds).
    p_sec_edge = resolve_stem_presence(a_float_edge, start=0.0, end=10.0)
    assert p_sec_edge.is_present("drums")

    # 1. Explicit acoustic pack [Lead Vocals, Acoustic Guitar] (no instrumental catch-all).
    acoustic_pack = StemArrangement(
        stems=[
            _make_track(
                "lead",
                "Lead Vocals",
                "lead_vocals",
                [TimeSpan(start=0.0, end=20.0)],
                energy_share=0.5,
            ),
            _make_track(
                "gtr",
                "Acoustic Guitar",
                "guitar",
                [TimeSpan(start=0.0, end=12.0)],
                energy_share=0.5,
            ),
        ]
    )
    a_acoustic = _base_analysis(stems=acoustic_pack)
    p_track = resolve_stem_presence(a_acoustic)
    assert p_track.known is True
    assert p_track.present_stems == ("vocals", "harmony_fx")
    assert p_track.absent_stems == ("drums", "bass")
    assert p_track.present_labels == ("Acoustic Guitar",)
    assert not p_track.is_silent_band

    # Vocal-only tail interval [14.0, 18.0] after guitar drops out.
    p_vocal_tail = resolve_stem_presence(a_acoustic, start=14.0, end=18.0)
    assert p_vocal_tail.present_stems == ("vocals",)
    assert p_vocal_tail.absent_stems == ("drums", "bass", "harmony_fx")
    assert p_vocal_tail.is_silent_band is True
    assert p_vocal_tail.is_vocal_only is True

    # 2. 2-stem [Vocals, Instrumental] without stem_autopsy -> drums/bass indeterminate.
    two_stem_pack = StemArrangement(
        stems=[
            _make_track(
                "voc", "Vocals", "vocals", [TimeSpan(start=0.0, end=20.0)], energy_share=0.5
            ),
            _make_track(
                "inst",
                "Instrumental",
                "instrumental",
                [TimeSpan(start=0.0, end=20.0)],
                energy_share=0.5,
            ),
        ]
    )
    p_two = resolve_stem_presence(_base_analysis(stems=two_stem_pack))
    assert p_two.present_stems == ("vocals", "harmony_fx")
    assert p_two.absent_stems == ()  # drums & bass indeterminate, NOT falsely absent

    # 3. 2-stem pack [Vocals, Instrumental] WITH stem_autopsy falls back to autopsy_spans.
    a_two_plus_autopsy = _base_analysis(
        stems=two_stem_pack,
        autopsy_spans={
            "vocals": [TimeSpan(start=0.0, end=20.0)],
            "drums": [],
            "bass": [TimeSpan(start=8.0, end=16.0)],
            "harmony_fx": [TimeSpan(start=0.0, end=20.0)],
        },
    )
    p_two_early = resolve_stem_presence(a_two_plus_autopsy, start=0.0, end=4.0)
    assert p_two_early.present_stems == ("vocals", "harmony_fx")
    assert p_two_early.absent_stems == ("drums", "bass")
    p_two_mid = resolve_stem_presence(a_two_plus_autopsy, start=10.0, end=14.0)
    assert p_two_mid.present_stems == ("vocals", "bass", "harmony_fx")
    assert p_two_mid.absent_stems == ("drums",)

    # 4. Partial [Vocals, Drums, Instrumental] + stem_autopsy checks autopsy for bass/harmony.
    partial_pack = StemArrangement(
        stems=[
            _make_track(
                "voc",
                "Lead Vocals",
                "lead_vocals",
                [TimeSpan(start=0.0, end=20.0)],
                energy_share=0.4,
            ),
            _make_track(
                "drm", "Drums", "drums", [TimeSpan(start=8.0, end=20.0)], energy_share=0.35
            ),
            _make_track(
                "inst",
                "Instrumental",
                "instrumental",
                [TimeSpan(start=0.0, end=20.0)],
                energy_share=0.25,
            ),
        ]
    )
    a_partial = _base_analysis(
        stems=partial_pack,
        autopsy_spans={
            "vocals": [TimeSpan(start=0.0, end=20.0)],
            "drums": [TimeSpan(start=8.0, end=20.0)],
            "bass": [],
            "harmony_fx": [TimeSpan(start=0.0, end=20.0)],
        },
    )
    p_partial_intro = resolve_stem_presence(a_partial, start=1.0, end=5.0)
    assert p_partial_intro.present_stems == ("vocals", "harmony_fx")
    assert p_partial_intro.absent_stems == ("drums", "bass")
    assert p_partial_intro.present_labels == ("Instrumental",)

    # 5. Single-file fallback (stems=None, stem_active_spans populated): interval thresholds.
    a_single = _base_analysis(
        stems=None,
        autopsy_spans={
            "vocals": [TimeSpan(start=0.0, end=24.0)],
            "drums": [TimeSpan(start=9.0, end=16.0)],
            "bass": [TimeSpan(start=3.85, end=8.0)],
            "harmony_fx": [],
        },
    )
    # 0.15s boundary overlap on [1.0, 4.0] (3.0s shot -> 5% < 20% and < 0.75s) -> bass absent.
    p_boundary = resolve_stem_presence(a_single, start=1.0, end=4.0)
    assert p_boundary.is_absent("bass")
    assert p_boundary.is_absent("drums")
    assert p_boundary.is_absent("harmony_fx")
    assert p_boundary.is_vocal_only

    # 1.2s late drum entry in 10.0s shot [0.2, 10.2] (12% < 20%, 1.2s >= 0.75s) -> present.
    p_late_entry = resolve_stem_presence(a_single, start=0.2, end=10.2)
    assert p_late_entry.is_present("drums")
    assert p_late_entry.is_present("bass")
    assert p_late_entry.is_absent("harmony_fx")

    # Present labels sorted by energy_share descending when pack is present (excluding lead).
    multi_pack = StemArrangement(
        stems=[
            _make_track(
                "lead",
                "Lead Vocals",
                "lead_vocals",
                [TimeSpan(start=0.0, end=10.0)],
                energy_share=0.5,
            ),
            _make_track("keys", "Keys", "keys", [TimeSpan(start=0.0, end=10.0)], energy_share=0.15),
            _make_track(
                "brass", "Brass", "brass", [TimeSpan(start=0.0, end=10.0)], energy_share=0.35
            ),
        ]
    )
    p_sorted = resolve_stem_presence(_base_analysis(stems=multi_pack), start=0.0, end=8.0)
    assert p_sorted.present_labels == ("Brass", "Keys")
