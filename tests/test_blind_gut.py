# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Offline unit and integration tests for Stage 1 unimodal Blind Gut Pass."""

from __future__ import annotations

import builtins
import contextlib
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from mvdirector import api, media
from mvdirector.audio import analysis as analysis_mod
from mvdirector.audio import blind_gut as blind_gut_mod
from mvdirector.audio.blind_gut import (
    analyze_blind_gut,
    analyze_blind_gut_array,
    write_blind_gut_profile,
)
from mvdirector.errors import MediaToolError
from mvdirector.models import (
    Analysis,
    BlindGutProfile,
    DspProfile,
    FatigueZone,
    SensoryCoordinates,
    TemperatureWindow,
)
from mvdirector.project import Project
from mvdirector.store import LocalAssetStorage


def _write_wav(path: Path, samples: np.ndarray, sr: int = 44100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), samples, sr)
    return path


class _FakeClapTensor:
    """Minimal pure-NumPy stand-in for PyTorch CLAP logit tensors when torch is absent."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def mean(self, dim: int = 0) -> _FakeClapTensor:
        return _FakeClapTensor(self._arr.mean(axis=dim))

    def detach(self) -> _FakeClapTensor:
        return self

    def cpu(self) -> _FakeClapTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


def _sine_chord(
    freqs: list[float],
    amps: list[float],
    duration: float,
    sr: int = 44100,
) -> np.ndarray:
    t = np.arange(int(round(duration * sr)), dtype=np.float64) / float(sr)
    sig = np.zeros_like(t)
    for f, a in zip(freqs, amps):
        sig += a * np.sin(2.0 * np.pi * f * t)
    return sig


def test_blind_gut_profile_contract_and_json_roundtrip(tmp_path: Path) -> None:
    mono = _sine_chord([220.0, 440.0], [0.2, 0.1], duration=4.0, sr=44100)
    stereo = np.column_stack([mono, 0.9 * mono])
    profile = analyze_blind_gut_array(stereo, 44100, use_ml=False)

    assert profile.pass_type == "unimodal_blind_gut_pass"
    assert profile.duration_sec == pytest.approx(4.0, abs=0.05)
    assert len(profile.physical_temperature.clap_semantic_anchors) == 3

    out_path = write_blind_gut_profile(profile, tmp_path / "blind_gut_profile.json")
    assert out_path.is_file()
    reloaded = BlindGutProfile.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert reloaded == profile

    analysis = Analysis(
        duration=4.0,
        tempo_bpm=120.0,
        beats=[0.0, 0.5, 1.0],
        bars=[0.0],
        bar_intensity=[0.5],
        vocal_windows=[],
        blind_gut=profile,
    )
    reloaded_analysis = Analysis.model_validate_json(analysis.model_dump_json())
    assert reloaded_analysis.blind_gut == profile


def test_blind_gut_models_reject_bools_invalid_spans_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        SensoryCoordinates(temperature_warm_to_cold=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        DspProfile(integrated_lufs=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TemperatureWindow(start_sec=5.0, end_sec=5.0)
    with pytest.raises(ValidationError):
        FatigueZone(start_sec=10.0, end_sec=8.0, severity=0.5)
    with pytest.raises(ValidationError):
        BlindGutProfile(unknown_field="nope")  # type: ignore[call-arg]


def test_module_a_warm_vs_cold_spectral_and_sensory() -> None:
    sr = 44100
    warm_mono = _sine_chord([180.0, 270.0, 380.0], [0.25, 0.20, 0.15], 4.0, sr)
    cold_mono = _sine_chord([4600.0, 6200.0, 7400.0], [0.25, 0.20, 0.15], 4.0, sr)

    p_warm = analyze_blind_gut_array(np.column_stack([warm_mono, warm_mono]), sr, use_ml=False)
    p_cold = analyze_blind_gut_array(np.column_stack([cold_mono, cold_mono]), sr, use_ml=False)

    w_dsp = p_warm.physical_temperature.dsp_profile
    c_dsp = p_cold.physical_temperature.dsp_profile

    assert w_dsp.spectral_centroid_hz_mean < 600.0
    assert c_dsp.spectral_centroid_hz_mean > 4500.0
    assert w_dsp.warmth_to_brightness_ratio > c_dsp.warmth_to_brightness_ratio
    assert w_dsp.psychoacoustic_sharpness_acum < c_dsp.psychoacoustic_sharpness_acum
    assert c_dsp.high_freq_energy_ratio > 0.8
    assert p_warm.physical_temperature.sensory_coordinates.temperature_warm_to_cold < 0.0
    assert p_cold.physical_temperature.sensory_coordinates.temperature_warm_to_cold > 0.0


def test_module_a_dry_mono_vs_wet_wide_rt60() -> None:
    sr = 44100
    n = int(6.0 * sr)
    dry = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(7)
    # Periodic 50 ms dry tone bursts every 1.5s
    for start_s in (0.2, 1.7, 3.2, 4.7):
        idx = int(start_s * sr)
        burst_len = int(0.05 * sr)
        t_b = np.arange(burst_len) / float(sr)
        dry[idx : idx + burst_len] = 0.5 * np.sin(2.0 * np.pi * 800.0 * t_b)
    dry_stereo = np.column_stack([dry, dry])

    # Convolve impulse train with 2.0s exponential stereo decay IR (T60 = 2.0s)
    ir_len = int(2.5 * sr)
    t_ir = np.arange(ir_len, dtype=np.float64) / float(sr)
    tau = 2.0 / (3.0 * np.log(10.0))  # -60 dB at t = 2.0s
    ir_l = rng.standard_normal(ir_len) * np.exp(-t_ir / tau)
    ir_r = rng.standard_normal(ir_len) * np.exp(-t_ir / tau)
    ir_l /= np.max(np.abs(ir_l)) + 1e-9
    ir_r /= np.max(np.abs(ir_r)) + 1e-9

    imp = np.zeros(n, dtype=np.float64)
    for start_s in (0.2, 2.7):
        imp[int(start_s * sr)] = 0.8
    wet_l = np.convolve(imp, ir_l)[:n]
    wet_r = np.convolve(imp, ir_r)[:n]
    wet_stereo = np.column_stack([wet_l, wet_r]) * 0.4

    p_dry = analyze_blind_gut_array(dry_stereo, sr, use_ml=False)
    p_wet = analyze_blind_gut_array(wet_stereo, sr, use_ml=False)

    d_dsp = p_dry.physical_temperature.dsp_profile
    w_dsp = p_wet.physical_temperature.dsp_profile

    assert d_dsp.stereo_width_mid_side_ratio < 0.05
    assert w_dsp.stereo_width_mid_side_ratio > 0.4
    assert 1.3 <= w_dsp.estimated_rt60_sec <= 2.8
    assert w_dsp.estimated_rt60_sec > d_dsp.estimated_rt60_sec * 2.0
    assert (
        p_dry.physical_temperature.sensory_coordinates.space_dry_to_wet
        < p_wet.physical_temperature.sensory_coordinates.space_dry_to_wet
    )


def test_module_a_roughness_beating_vs_pure_sine() -> None:
    sr = 44100
    t = np.arange(int(4.0 * sr), dtype=np.float64) / float(sr)
    pure = 0.35 * np.sin(2.0 * np.pi * 1000.0 * t)
    beating = 0.25 * (np.sin(2.0 * np.pi * 1000.0 * t) + np.sin(2.0 * np.pi * 1070.0 * t))

    p_pure = analyze_blind_gut_array(np.column_stack([pure, pure]), sr, use_ml=False)
    p_beat = analyze_blind_gut_array(np.column_stack([beating, beating]), sr, use_ml=False)

    assert p_pure.physical_temperature.dsp_profile.psychoacoustic_roughness_asper < 0.05
    assert p_beat.physical_temperature.dsp_profile.psychoacoustic_roughness_asper > 0.20
    assert (
        p_beat.physical_temperature.sensory_coordinates.texture_glossy_to_gritty
        > p_pure.physical_temperature.sensory_coordinates.texture_glossy_to_gritty
    )


def test_module_a_dynamic_density_compressed_vs_dynamic() -> None:
    sr = 44100
    t = np.arange(int(6.0 * sr), dtype=np.float64) / float(sr)
    # Brickwalled near-square wave (low crest factor, loud)
    dense = 0.55 * np.tanh(8.0 * np.sin(2.0 * np.pi * 110.0 * t))
    dense_stereo = np.column_stack([dense, -0.5 * dense])

    # Sparse quiet tone with occasional narrow spikes (high crest factor, quiet LUFS)
    sparse = 0.015 * np.sin(2.0 * np.pi * 330.0 * t)
    for k in range(1, 6):
        idx = int(k * sr)
        sparse[idx : idx + 200] += 0.45 * np.hanning(200)
    sparse_stereo = np.column_stack([sparse, sparse])

    p_dense = analyze_blind_gut_array(dense_stereo, sr, use_ml=False)
    p_sparse = analyze_blind_gut_array(sparse_stereo, sr, use_ml=False)

    assert (
        p_dense.physical_temperature.dsp_profile.crest_factor_db
        < p_sparse.physical_temperature.dsp_profile.crest_factor_db - 6.0
    )
    assert (
        p_dense.physical_temperature.dsp_profile.integrated_lufs
        > p_sparse.physical_temperature.dsp_profile.integrated_lufs + 10.0
    )
    assert p_dense.physical_temperature.sensory_coordinates.scale_intimate_to_massive > 0.0


def test_module_a_windowed_trajectories_track_spectral_shift() -> None:
    sr = 44100
    warm = _sine_chord([220.0, 330.0], [0.25, 0.15], 12.0, sr)
    bright = _sine_chord([3500.0, 5200.0], [0.25, 0.15], 12.0, sr)
    mono = np.concatenate([warm, bright])
    profile = analyze_blind_gut_array(np.column_stack([mono, mono]), sr, use_ml=False)

    windows = profile.physical_temperature.windowed_trajectories
    assert len(windows) == 3
    assert windows[0].start_sec == 0.0
    assert windows[-1].end_sec == pytest.approx(24.0, abs=0.05)
    assert windows[0].spectral_centroid_hz < 500.0
    assert windows[2].spectral_centroid_hz > 3000.0


def test_module_b_preserves_early_causal_drop_before_louder_climax() -> None:
    sr = 44100
    t = np.arange(int(90.0 * sr), dtype=np.float64) / float(sr)
    sig = np.zeros((t.size, 2), dtype=np.float64)

    # Quiet -28 dBFS intro (0..20s)
    m0 = t < 20.0
    sig[m0, 0] = 0.04 * np.sin(2.0 * np.pi * 220.0 * t[m0])
    sig[m0, 1] = sig[m0, 0]

    # Early causal drop at 20.0s (20..65s): rich harmonic + dynamic step
    m1 = (t >= 20.0) & (t < 65.0)
    s1 = (
        0.14 * np.sin(2.0 * np.pi * 110.0 * t[m1])
        + 0.09 * np.sin(2.0 * np.pi * 330.0 * t[m1])
        + 0.05 * np.sin(2.0 * np.pi * 440.0 * t[m1])
    )
    sig[m1, 0] = s1
    sig[m1, 1] = 0.9 * s1

    # Massive final climax at 65.0s (65..90s): sub + high air + stereo spread
    m2 = t >= 65.0
    s2 = (
        0.40 * np.sin(2.0 * np.pi * 50.0 * t[m2])
        + 0.25 * np.sin(2.0 * np.pi * 523.25 * t[m2])
        + 0.20 * np.sin(2.0 * np.pi * 10500.0 * t[m2])
    )
    sig[m2, 0] = s2
    sig[m2, 1] = -0.8 * s2

    profile = analyze_blind_gut_array(sig, sr, use_ml=False)
    salience_anchors = [
        a
        for a in profile.emotional_gravity_anchors
        if a.role in ("primary_spine", "secondary_peak")
    ]
    assert 1 <= len(salience_anchors) <= 3
    assert any(
        a.role == "primary_spine" and abs(a.timestamp_sec - 65.0) <= 1.5 for a in salience_anchors
    )
    assert any(abs(a.timestamp_sec - 20.0) <= 1.5 for a in salience_anchors)
    timestamps = sorted(a.timestamp_sec for a in salience_anchors)
    for a, b in zip(timestamps, timestamps[1:]):
        assert b - a >= 8.0


def test_module_b_detects_tension_void_with_stereo_collapse() -> None:
    sr = 44100
    t = np.arange(int(36.0 * sr), dtype=np.float64) / float(sr)
    sig = np.zeros((t.size, 2), dtype=np.float64)

    # Wide stereo groove throughout
    s_l = 0.30 * np.sin(2.0 * np.pi * 110.0 * t) + 0.18 * np.sin(2.0 * np.pi * 440.0 * t)
    s_r = 0.30 * np.sin(2.0 * np.pi * 110.0 * t) - 0.18 * np.sin(2.0 * np.pi * 440.0 * t)
    sig[:, 0] = s_l
    sig[:, 1] = s_r

    # Sudden 3.0s drop to near-silent mono at 18..21s
    void_mask = (t >= 18.0) & (t < 21.0)
    quiet_mono = 0.004 * np.sin(2.0 * np.pi * 220.0 * t[void_mask])
    sig[void_mask, 0] = quiet_mono
    sig[void_mask, 1] = quiet_mono

    profile = analyze_blind_gut_array(sig, sr, use_ml=False)
    voids = [a for a in profile.emotional_gravity_anchors if a.role == "tension_void"]
    assert voids
    assert any(17.5 <= v.timestamp_sec <= 21.5 for v in voids)
    assert any(
        "silence_drop" in v.primary_drivers or "dynamic_dropout" in v.primary_drivers for v in voids
    )
    assert any("stereo_collapse" in v.primary_drivers for v in voids)


def test_module_c_detects_fatigue_zone_and_weights_late_higher_than_early() -> None:
    sr = 44100
    rng = np.random.default_rng(42)
    t = np.arange(int(130.0 * sr), dtype=np.float64) / float(sr)
    sig = np.zeros((t.size, 2), dtype=np.float64)

    # Evolving background sections every 4s
    for s in range(0, 130, 4):
        i0, i1 = s * sr, min(t.size, (s + 4) * sr)
        freq = 180.0 + float((s * 37) % 1200)
        seg = 0.25 * np.sin(2.0 * np.pi * freq * t[i0:i1]) + 0.02 * rng.standard_normal(i1 - i0)
        sig[i0:i1, 0] = seg
        sig[i0:i1, 1] = seg * (0.7 if (s // 4) % 2 == 0 else -0.7)

    # Identical 1s loop pasted over 12..34s (early) and 92..114s (late past 60-90s mark)
    t_bar = np.arange(sr, dtype=np.float64) / float(sr)
    loop_1s = 0.2 * np.sin(2.0 * np.pi * 220.0 * t_bar) * np.exp(
        -3.0 * (t_bar % 0.5)
    ) + 0.1 * np.sin(2.0 * np.pi * 440.0 * t_bar)
    for start_s, end_s in ((12, 34), (92, 114)):
        for sec in range(start_s, end_s):
            sig[sec * sr : (sec + 1) * sr, 0] = loop_1s
            sig[sec * sr : (sec + 1) * sr, 1] = loop_1s

    profile = analyze_blind_gut_array(sig, sr, use_ml=False)
    late_zones = [z for z in profile.fatigue_zones if z.start_sec >= 85.0 and z.end_sec <= 120.0]
    early_zones = [z for z in profile.fatigue_zones if z.end_sec <= 45.0]

    assert late_zones
    late = late_zones[0]
    assert late.severity > 0.70
    assert late.director_flag == "requires_visual_escalation_or_perspective_flip"
    if early_zones:
        assert late.severity > early_zones[0].severity


def test_module_c_no_false_fatigue_on_evolving_arrangement() -> None:
    sr = 44100
    rng = np.random.default_rng(99)
    t = np.arange(int(60.0 * sr), dtype=np.float64) / float(sr)
    sig = np.zeros((t.size, 2), dtype=np.float64)
    for idx, s in enumerate(range(0, 60, 6)):
        i0, i1 = s * sr, (s + 6) * sr
        f1 = 150.0 + idx * 170.0
        f2 = f1 * (1.5 if idx % 2 == 0 else 1.25)
        amp = 0.15 + 0.04 * (idx % 4)
        seg = amp * (
            np.sin(2.0 * np.pi * f1 * t[i0:i1]) + 0.6 * np.sin(2.0 * np.pi * f2 * t[i0:i1])
        ) + 0.03 * rng.standard_normal(i1 - i0)
        sig[i0:i1, 0] = seg
        sig[i0:i1, 1] = seg * (0.8 if idx % 2 == 0 else -0.6)

    profile = analyze_blind_gut_array(sig, sr, use_ml=False)
    assert profile.fatigue_zones == []


def test_optional_hooks_fallback_and_mock_invocation(monkeypatch: pytest.MonkeyPatch) -> None:
    sr = 44100
    mono = _sine_chord([300.0, 900.0], [0.25, 0.15], 3.0, sr)
    stereo = np.column_stack([mono, 0.8 * mono])

    # 1. Default offline run with use_ml=True succeeds deterministically without transformers
    offline_profile = analyze_blind_gut_array(stereo, sr, use_ml=True)
    assert len(offline_profile.physical_temperature.clap_semantic_anchors) == 3

    # 2. Inject fake optional modules (pyloudnorm, mosqito, blind_rt60, transformers)
    calls: list[str] = []

    fake_pyln = types.ModuleType("pyloudnorm")

    class _FakeMeter:
        def __init__(self, _sr: int) -> None:
            calls.append("pyloudnorm.init")

        def integrated_loudness(self, _audio: np.ndarray) -> float:
            calls.append("pyloudnorm.integrated_loudness")
            return -11.5

    fake_pyln.Meter = _FakeMeter  # type: ignore[attr-defined]

    fake_mosqito = types.ModuleType("mosqito")
    fake_sq = types.ModuleType("mosqito.sq_metrics")
    fake_sq.loudness_zwst = lambda *_a, **_kw: (
        calls.append("mosqito.l") or 18.0,
        np.ones(24),
        None,
    )  # type: ignore[attr-defined]
    fake_sq.sharpness_din_from_loudness = lambda *_a, **_kw: calls.append("mosqito.s") or 1.45  # type: ignore[attr-defined]
    fake_sq.roughness_dw = lambda *_a, **_kw: (calls.append("mosqito.r") or 0.22, None, None, None)  # type: ignore[attr-defined]
    fake_mosqito.sq_metrics = fake_sq  # type: ignore[attr-defined]

    fake_rt60 = types.ModuleType("blind_rt60")
    fake_rt60.estimate_rt60 = lambda *_a, **_kw: calls.append("blind_rt60") or 1.25  # type: ignore[attr-defined]

    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
    fake_transformers = types.ModuleType("transformers")

    class _FakeOutput:
        def __init__(self) -> None:
            # 8 bipolar axis prompts + 12 anchor bank prompts = 20 logits
            row = np.zeros((1, 20), dtype=np.float32)
            row[0, 1] = 2.0  # cold
            row[0, 12] = 5.0  # "wet nocturnal concrete"
            row[0, 13] = 4.0  # "distant neon haze"
            row[0, 14] = 3.0  # "hollow cavern"
            self.logits_per_audio = _FakeClapTensor(row)

    clap_kwargs: list[dict[str, Any]] = []

    class _FakeClapModel:
        @classmethod
        def from_pretrained(cls, _name: str, **kw: Any) -> _FakeClapModel:
            calls.append("clap.model")
            clap_kwargs.append({"model_from_pretrained": kw})
            return cls()

        def eval(self) -> None:
            pass

        def __call__(self, **_kw: Any) -> _FakeOutput:
            return _FakeOutput()

    class _FakeClapProcessor:
        @classmethod
        def from_pretrained(cls, _name: str, **kw: Any) -> _FakeClapProcessor:
            calls.append("clap.processor")
            clap_kwargs.append({"processor_from_pretrained": kw})
            return cls()

        def __call__(self, **kw: Any) -> dict[str, Any]:
            clap_kwargs.append({"processor_call": kw})
            return {"input_features": None}

    fake_transformers.ClapModel = _FakeClapModel  # type: ignore[attr-defined]
    fake_transformers.ClapProcessor = _FakeClapProcessor  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "pyloudnorm", fake_pyln)
    monkeypatch.setitem(sys.modules, "mosqito", fake_mosqito)
    monkeypatch.setitem(sys.modules, "mosqito.sq_metrics", fake_sq)
    monkeypatch.setitem(sys.modules, "blind_rt60", fake_rt60)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    hooked = analyze_blind_gut_array(stereo, sr, use_ml=True)
    assert "pyloudnorm.integrated_loudness" in calls
    assert "mosqito.l" in calls
    assert "blind_rt60" in calls
    assert "clap.model" in calls
    assert {"model_from_pretrained": {"local_files_only": True}} in clap_kwargs
    assert {"processor_from_pretrained": {"local_files_only": True}} in clap_kwargs
    proc_call = next(item["processor_call"] for item in clap_kwargs if "processor_call" in item)
    assert proc_call.get("padding") is True
    assert hooked.physical_temperature.dsp_profile.integrated_lufs == pytest.approx(-11.5)
    assert hooked.physical_temperature.dsp_profile.estimated_rt60_sec == pytest.approx(1.25)
    assert hooked.physical_temperature.dsp_profile.zwicker_loudness_sone == pytest.approx(18.0)
    assert hooked.physical_temperature.clap_semantic_anchors == [
        "wet nocturnal concrete",
        "distant neon haze",
        "hollow cavern",
    ]

    # 3. Verify graceful fallback when optional hooks raise runtime errors
    fake_sq.loudness_zwst = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[attr-defined]
    fake_rt60.estimate_rt60 = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[attr-defined]
    monkeypatch.setattr(
        _FakeClapModel,
        "from_pretrained",
        classmethod(lambda cls, *_a, **_kw: (_ for _ in ()).throw(OSError("offline"))),
    )
    recovered = analyze_blind_gut_array(stereo, sr, use_ml=True)
    assert recovered.pass_type == "unimodal_blind_gut_pass"
    assert len(recovered.physical_temperature.clap_semantic_anchors) == 3

    # Also verify missing-import path works when builtins.__import__ blocks optional libs
    real_import = builtins.__import__

    def _block_optional(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in {"pyloudnorm", "mosqito", "blind_rt60", "transformers"}:
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_optional)
    blocked = analyze_blind_gut_array(stereo, sr, use_ml=True)
    assert blocked.pass_type == "unimodal_blind_gut_pass"


def test_edge_cases_mono_channels_first_int16_silent_nan_inf_short_and_samplerates(
    tmp_path: Path,
) -> None:
    sr = 44100
    tone = _sine_chord([440.0], [0.25], 2.0, sr)

    # Mono 1D, (1, N), (2, N), 5-ch, int16
    p_1d = analyze_blind_gut_array(tone, sr, use_ml=False)
    p_ch1 = analyze_blind_gut_array(tone[None, :], sr, use_ml=False)
    p_ch2 = analyze_blind_gut_array(np.vstack([tone, 0.8 * tone]), sr, use_ml=False)
    p_5ch = analyze_blind_gut_array(np.tile(tone[:, None], (1, 5)), sr, use_ml=False)
    int16_arr = (np.column_stack([tone, tone]) * 32767.0).astype(np.int16)
    p_i16 = analyze_blind_gut_array(int16_arr, sr, use_ml=False)

    assert p_1d.physical_temperature.dsp_profile.phase_correlation == pytest.approx(1.0)
    assert p_ch1.duration_sec == pytest.approx(2.0, abs=0.05)
    assert p_ch2.duration_sec == pytest.approx(2.0, abs=0.05)
    assert p_5ch.duration_sec == pytest.approx(2.0, abs=0.05)
    assert (
        abs(
            p_i16.physical_temperature.dsp_profile.integrated_lufs
            - p_1d.physical_temperature.dsp_profile.integrated_lufs
        )
        < 0.5
    )

    # Silence
    p_silent = analyze_blind_gut_array(np.zeros((sr * 2, 2), dtype=np.float64), sr, use_ml=False)
    assert p_silent.physical_temperature.dsp_profile.integrated_lufs == -70.0
    assert p_silent.emotional_gravity_anchors == []
    assert p_silent.fatigue_zones == []

    # NaN / Inf sanitization
    dirty = np.column_stack([tone, tone])
    dirty[100, 0] = np.nan
    dirty[200, 1] = np.inf
    dirty[300, 0] = -np.inf
    p_dirty = analyze_blind_gut_array(dirty, sr, use_ml=False)
    assert BlindGutProfile.model_validate(p_dirty.model_dump()) == p_dirty

    # Short durations: <1s (0.4s), <12s (6.0s), <16s (13.0s)
    p_sub1 = analyze_blind_gut_array(_sine_chord([440.0], [0.2], 0.4, sr), sr, use_ml=False)
    assert p_sub1.emotional_gravity_anchors == []
    assert p_sub1.fatigue_zones == []
    assert len(p_sub1.physical_temperature.windowed_trajectories) == 1

    p_6s = analyze_blind_gut_array(_sine_chord([440.0], [0.2], 6.0, sr), sr, use_ml=False)
    assert p_6s.fatigue_zones == []

    p_13s = analyze_blind_gut_array(_sine_chord([440.0], [0.2], 13.0, sr), sr, use_ml=False)
    assert p_13s.duration_sec == pytest.approx(13.0, abs=0.05)

    # 44.1 kHz & 48 kHz WAV file loading via analyze_blind_gut
    wav44 = _write_wav(tmp_path / "m44.wav", np.column_stack([tone, 0.9 * tone]), 44100)
    tone48 = _sine_chord([440.0], [0.25], 2.0, 48000)
    wav48 = _write_wav(tmp_path / "m48.wav", np.column_stack([tone48, 0.9 * tone48]), 48000)
    assert analyze_blind_gut(wav44, use_ml=False).duration_sec == pytest.approx(2.0, abs=0.05)
    assert analyze_blind_gut(wav48, sr=48000, use_ml=False).duration_sec == pytest.approx(
        2.0, abs=0.05
    )

    # Invalid inputs raise MediaToolError
    with pytest.raises(MediaToolError):
        analyze_blind_gut(tmp_path / "missing.wav")
    with pytest.raises(MediaToolError):
        analyze_blind_gut_array(tone, 0)
    with pytest.raises(MediaToolError):
        analyze_blind_gut_array(np.zeros((2, 2, 2)), sr)


def test_analyze_project_runs_unimodal_blind_gut_and_writes_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_dir = tmp_path / "song"
    api.init_project(proj_dir)
    sr = 22050
    t = np.arange(int(6.0 * sr), dtype=np.float64) / float(sr)
    # 120 BPM pulse mix
    env = np.exp(-8.0 * (t % 0.5))
    sig = 0.25 * env * np.sin(2.0 * np.pi * 220.0 * t)
    _write_wav(proj_dir / "inputs" / "mix.wav", np.column_stack([sig, 0.8 * sig]), sr)
    _write_wav(proj_dir / "inputs" / "vocals.wav", np.zeros_like(sig), sr)
    (proj_dir / "inputs" / "lyrics.txt").write_text("hello world\n", encoding="utf-8")

    # Verify unimodal isolation: analyze_blind_gut receives ONLY mix_path
    seen_args: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    real_fn = blind_gut_mod.analyze_blind_gut

    def _spy(*args: Any, **kwargs: Any) -> BlindGutProfile:
        seen_args.append((args, kwargs))
        return real_fn(*args, **kwargs)

    monkeypatch.setattr(blind_gut_mod, "analyze_blind_gut", _spy)

    project = Project.open(proj_dir)
    analysis = analysis_mod.analyze_project(project)

    assert len(seen_args) == 1
    assert seen_args[0][0] == (project.input_path(project.config.inputs.mix, "mix"),)
    assert seen_args[0][1] == {}
    assert analysis.blind_gut is not None
    sidecar = proj_dir / "blind_gut_profile.json"
    assert sidecar.is_file()
    assert (
        BlindGutProfile.model_validate_json(sidecar.read_text(encoding="utf-8"))
        == analysis.blind_gut
    )

    # Non-local StateStore must NOT write blind_gut_profile.json to disk
    class _MemoryState:
        def load_analysis(self) -> Analysis:
            raise AssertionError("unused")

        def save_analysis(self, _analysis: Analysis) -> None:
            pass

        def load_manifest(self) -> Any:
            raise AssertionError("unused")

        def save_manifest(self, _manifest: Any) -> None:
            pass

        def has_manifest(self) -> bool:
            return False

        @property
        def project_id(self) -> str:
            return "mem"

        @property
        def is_locked(self) -> bool:
            return False

        def lock(self) -> Any:
            raise AssertionError("unused")

    mem_dir = tmp_path / "mem_proj"
    mem_dir.mkdir()
    _write_wav(mem_dir / "inputs" / "mix.wav", np.column_stack([sig, 0.8 * sig]), sr)
    _write_wav(mem_dir / "inputs" / "vocals.wav", np.zeros_like(sig), sr)
    (mem_dir / "inputs" / "lyrics.txt").write_text("hello\n", encoding="utf-8")
    (mem_dir / "project.yaml").write_text(
        (proj_dir / "project.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    mem_proj = Project.open(mem_dir, state=_MemoryState(), storage=LocalAssetStorage())
    mem_analysis = analysis_mod.analyze_project(mem_proj)
    assert mem_analysis.blind_gut is not None
    assert not (mem_dir / "blind_gut_profile.json").exists()

    # analyze_project survives blind_gut failure cleanly
    monkeypatch.setattr(
        blind_gut_mod,
        "analyze_blind_gut",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("blind gut boom")),
    )
    resilient = analysis_mod.analyze_project(project)
    assert resilient.blind_gut is None


def test_pass1_causal_zero_lookahead_prefix_invariance() -> None:
    sr = 44100
    rng = np.random.default_rng(123)
    t60 = np.arange(60 * sr, dtype=np.float64) / float(sr)
    s60 = np.zeros((t60.size, 2), dtype=np.float64)
    m0 = t60 < 20.0
    s60[m0] = (0.03 * np.sin(2.0 * np.pi * 220.0 * t60[m0]))[:, None]
    m1 = (t60 >= 22.0) & (t60 < 32.0)
    s60[m1] = (0.15 * np.sin(2.0 * np.pi * 440.0 * t60[m1]))[:, None]
    m2 = (t60 >= 32.0) & (t60 < 45.0)
    s60[m2] = (0.03 * np.sin(2.0 * np.pi * 330.0 * t60[m2]))[:, None]
    m3 = t60 >= 45.0
    s60[m3] = (
        0.12 * np.sin(2.0 * np.pi * 550.0 * t60[m3]) + 0.02 * rng.standard_normal(int(np.sum(m3)))
    )[:, None]

    c60 = blind_gut_mod._compute_salience_curves(s60, sr, 60.0)

    t30 = np.arange(30 * sr, dtype=np.float64) / float(sr)
    tail_unit = 0.6 * np.sin(2.0 * np.pi * 80.0 * t30) + 0.4 * np.sin(2.0 * np.pi * 6000.0 * t30)
    for amp in (1.5, 6.0):  # +20 dB and +32 dB future sections at 60..90s
        tail = amp * tail_unit
        s90 = np.vstack([s60, np.column_stack([tail, -0.8 * tail])])
        c90 = blind_gut_mod._compute_salience_curves(s90, sr, 90.0)
        for key in (
            "l_400",
            "d_l_causal",
            "f_spec",
            "b_reg",
            "d_b_reg",
            "h_harm",
            "i_surprise",
            "s_causal",
            "z_causal",
        ):
            max_diff = float(np.max(np.abs(c60[key][:590] - c90[key][:590])))
            assert max_diff <= 1e-6, f"Pass 1 {key} leaked future audio at amp={amp}: {max_diff}"

    # Also verify non-integer duration & 22050 Hz sample rate causal time-grid alignment
    sr2 = 22050
    n_p = int(round(60.03 * sr2))
    t_p = np.arange(n_p, dtype=np.float64) / float(sr2)
    p22 = np.column_stack(
        [
            0.08 * np.sin(2.0 * np.pi * 220.0 * t_p) + 0.01 * rng.standard_normal(n_p),
            0.08 * np.sin(2.0 * np.pi * 330.0 * t_p) + 0.01 * rng.standard_normal(n_p),
        ]
    )
    t_ext = np.arange(30 * sr2, dtype=np.float64) / float(sr2)
    ext_sig = 3.0 * np.sin(2.0 * np.pi * 100.0 * t_ext)
    p22_ext = np.vstack([p22, np.column_stack([ext_sig, -ext_sig])])
    c22_short = blind_gut_mod._compute_salience_curves(p22, sr2, n_p / float(sr2))
    c22_long = blind_gut_mod._compute_salience_curves(p22_ext, sr2, (n_p + 30 * sr2) / float(sr2))
    for key in ("d_l_causal", "f_spec", "d_b_reg", "h_harm", "i_surprise", "s_causal", "z_causal"):
        assert float(np.max(np.abs(c22_short[key][:590] - c22_long[key][:590]))) <= 1e-6


def _assert_all_floats_finite(value: Any, path: str = "profile") -> None:
    if isinstance(value, float):
        assert math.isfinite(value), f"Non-finite float at {path}: {value}"
    elif isinstance(value, dict):
        for k, v in value.items():
            _assert_all_floats_finite(v, f"{path}.{k}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_all_floats_finite(item, f"{path}[{idx}]")


def test_digital_silence_and_nan_inf_subspans_produce_finite_profile() -> None:
    sr = 44100
    tone_10s = _sine_chord([440.0], [0.2], 10.0, sr)
    tone_stereo = np.column_stack([tone_10s, tone_10s])
    zeros_10s = np.zeros((10 * sr, 2), dtype=np.float64)
    zeros_20s = np.zeros((20 * sr, 2), dtype=np.float64)

    # 10s tone + 10s zeros -> trailing silent window [16.0, 20.0] has crest_factor_db == 0.0
    p_tail_sil = analyze_blind_gut_array(np.vstack([tone_stereo, zeros_10s]), sr, use_ml=False)
    _assert_all_floats_finite(p_tail_sil.model_dump())
    assert BlindGutProfile.model_validate_json(p_tail_sil.model_dump_json()) == p_tail_sil
    assert p_tail_sil.physical_temperature.windowed_trajectories[-1].crest_factor_db == 0.0

    # 10s zeros + 10s tone -> leading silent window [0.0, 8.0] has crest_factor_db == 0.0
    p_lead_sil = analyze_blind_gut_array(np.vstack([zeros_10s, tone_stereo]), sr, use_ml=False)
    _assert_all_floats_finite(p_lead_sil.model_dump())
    assert BlindGutProfile.model_validate_json(p_lead_sil.model_dump_json()) == p_lead_sil
    assert p_lead_sil.physical_temperature.windowed_trajectories[0].crest_factor_db == 0.0

    # 10s tone + 20s zeros -> full 8s silent windows [16..24], [24..30] have crest_factor_db == 0.0
    p_long_sil = analyze_blind_gut_array(np.vstack([tone_stereo, zeros_20s]), sr, use_ml=False)
    _assert_all_floats_finite(p_long_sil.model_dump())
    silent_tail = [
        w for w in p_long_sil.physical_temperature.windowed_trajectories if w.start_sec >= 16.0
    ]
    assert len(silent_tail) >= 2
    assert all(w.crest_factor_db == 0.0 for w in silent_tail)

    # 60s prefix + 30s NaN/Inf sanitized to 0.0 end-to-end
    prefix_mono = _sine_chord([220.0, 330.0], [0.15, 0.12], 60.0, sr)
    prefix_stereo = np.column_stack([prefix_mono, 0.85 * prefix_mono])
    nan_inf_tail = np.full((30 * sr, 2), np.nan, dtype=np.float64)
    nan_inf_tail[: 10 * sr, 0] = np.inf
    nan_inf_tail[10 * sr : 20 * sr, 1] = -np.inf
    p_nan_inf = analyze_blind_gut_array(np.vstack([prefix_stereo, nan_inf_tail]), sr, use_ml=False)
    _assert_all_floats_finite(p_nan_inf.model_dump())
    assert BlindGutProfile.model_validate_json(p_nan_inf.model_dump_json()) == p_nan_inf
    sanitized_windows = [
        w for w in p_nan_inf.physical_temperature.windowed_trajectories if w.start_sec >= 64.0
    ]
    assert sanitized_windows
    assert all(w.crest_factor_db == 0.0 for w in sanitized_windows)


def test_blind_gut_early_drop_does_not_invert_primary_spine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug #1: Early causal drop must never outrank Pass 2 primary_spine with lower prominence."""
    sr = 44100
    n_frames = 900
    z_global = np.full(n_frames, 0.4, dtype=np.float64)
    z_global[90:600] = 2.0
    z_global[110] = 2.55
    z_global[250] = 2.45
    z_global[750] = 2.60

    z_causal = np.zeros(n_frames, dtype=np.float64)
    z_causal[250] = 3.5

    fake_curves = {
        "l_400": np.full(n_frames, -14.0),
        "d_l_causal": np.zeros(n_frames),
        "d_l_void": np.zeros(n_frames),
        "f_spec": np.zeros(n_frames),
        "b_reg": np.zeros(n_frames),
        "d_b_reg": np.zeros(n_frames),
        "m_s_ratio_10hz": np.zeros(n_frames),
        "h_harm": np.zeros(n_frames),
        "i_surprise": np.zeros(n_frames),
        "causal_norm": np.ones((5, n_frames)) * 0.5,
        "s_causal": z_causal.copy(),
        "z_causal": z_causal,
        "global_norm": np.ones((5, n_frames)) * 0.5,
        "s_global": z_global.copy(),
        "z_global": z_global,
    }
    monkeypatch.setattr(blind_gut_mod, "_compute_salience_curves", lambda *_a, **_kw: fake_curves)
    anchors, _ = blind_gut_mod._compute_emotional_gravity(np.zeros((sr * 90, 2)), sr, 90.0)
    primary = [a for a in anchors if a.role == "primary_spine"]
    secondary = [a for a in anchors if a.role == "secondary_peak"]
    assert len(primary) == 1 and secondary
    assert primary[0].timestamp_sec == pytest.approx(75.0, abs=0.2)
    assert all(primary[0].prominence_z >= sec.prominence_z for sec in secondary)


def test_blind_gut_corrupt_transcode_raises_media_tool_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug #2: _load_stereo_file must wrap transcode read errors in MediaToolError."""
    bad_m4a = tmp_path / "bad.m4a"
    bad_m4a.write_bytes(b"not_audio")
    monkeypatch.setattr(media, "transcode_to_wav", lambda _src, dst: dst)
    with pytest.raises(MediaToolError):
        analyze_blind_gut(bad_m4a, use_ml=False)


@pytest.mark.parametrize("sr", [1000, 2000, 3364, 8000, 16000])
def test_blind_gut_low_sample_rates_remain_finite(sr: int) -> None:
    """Gap: Low sample rates including below K-weight high-shelf corner stay finite."""
    t = np.arange(sr * 3, dtype=np.float64) / float(sr)
    mono = 0.25 * np.sin(2 * np.pi * 120.0 * t)
    prof = analyze_blind_gut_array(np.column_stack([mono, mono]), sr, use_ml=False)
    assert BlindGutProfile.model_validate(prof.model_dump()) == prof


def test_blind_gut_degenerate_array_shapes_and_all_nonfinite() -> None:
    """Gap: Tiny/empty/single-sample/all-NaN/all-Inf arrays degrade cleanly."""
    sr = 44100
    for arr in (
        np.array([[0.5]]),
        np.zeros((0, 2)),
        np.array([[0.2, 0.3], [0.4, 0.5]]),
        np.full((4410, 2), np.nan),
        np.full((4410, 2), np.inf),
    ):
        prof = analyze_blind_gut_array(arr, sr, use_ml=False)
        assert BlindGutProfile.model_validate(prof.model_dump()) == prof

    spike = np.zeros((sr, 2), dtype=np.float64)
    spike[100] = 0.8
    prof_sp = analyze_blind_gut_array(spike, sr, use_ml=False)
    assert BlindGutProfile.model_validate(prof_sp.model_dump()) == prof_sp


def test_blind_gut_bad_optional_hook_returns_fall_back_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gap: Optional ML/DSP hooks returning NaN, negative, bool, or wrong shape fall back."""
    sr = 44100
    t = np.arange(sr * 3, dtype=np.float64) / sr
    mono = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    stereo = np.column_stack([mono, mono])

    fake_pyln = types.ModuleType("pyloudnorm")
    fake_pyln.Meter = lambda _sr: types.SimpleNamespace(  # type: ignore[attr-defined]
        integrated_loudness=lambda _a: float("nan")
    )

    fake_mosqito = types.ModuleType("mosqito")
    fake_sq = types.ModuleType("mosqito.sq_metrics")
    fake_sq.loudness_zwst = lambda *_a, **_kw: (np.array([float("nan")]), np.ones(24), None)  # type: ignore[attr-defined]
    fake_sq.sharpness_din_from_loudness = lambda *_a, **_kw: -5.0  # type: ignore[attr-defined]
    fake_sq.roughness_dw = lambda *_a, **_kw: (0.1, None, None, None)  # type: ignore[attr-defined]
    fake_mosqito.sq_metrics = fake_sq  # type: ignore[attr-defined]

    fake_rt60 = types.ModuleType("blind_rt60")
    fake_rt60.estimate_rt60 = lambda *_a, **_kw: True  # type: ignore[attr-defined]

    fake_tr = types.ModuleType("transformers")

    class _BadClapOut:
        def __init__(self) -> None:
            import torch

            self.logits_per_audio = torch.zeros((1, 5), dtype=torch.float32)

    fake_tr.ClapProcessor = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=classmethod(lambda cls, *_a, **_kw: lambda **_k: {"x": None})
    )
    fake_tr.ClapModel = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=classmethod(lambda cls, *_a, **_kw: lambda **_k: _BadClapOut())
    )

    monkeypatch.setitem(sys.modules, "pyloudnorm", fake_pyln)
    monkeypatch.setitem(sys.modules, "mosqito", fake_mosqito)
    monkeypatch.setitem(sys.modules, "mosqito.sq_metrics", fake_sq)
    monkeypatch.setitem(sys.modules, "blind_rt60", fake_rt60)
    monkeypatch.setitem(sys.modules, "transformers", fake_tr)

    prof = analyze_blind_gut_array(stereo, sr, use_ml=True)
    assert BlindGutProfile.model_validate(prof.model_dump()) == prof


def test_qa_blind_gut_rejects_bool_sr_nul_path_and_symlink_writer(tmp_path: Path) -> None:
    with pytest.raises(MediaToolError):
        analyze_blind_gut_array(np.zeros((1000, 2)), sr=True, use_ml=False)  # type: ignore[arg-type]
    with pytest.raises(MediaToolError):
        analyze_blind_gut("bad\x00name.wav", use_ml=False)

    victim = tmp_path / "victim.txt"
    victim.write_text("SECRET", encoding="utf-8")
    link = tmp_path / "blind_gut_profile.json"
    link.symlink_to(victim)
    with pytest.raises(MediaToolError):
        blind_gut_mod.write_blind_gut_profile(BlindGutProfile(), link)
    assert victim.read_text(encoding="utf-8") == "SECRET"

    out_dir = tmp_path / "as_dir"
    out_dir.mkdir()
    with pytest.raises(MediaToolError):
        blind_gut_mod.write_blind_gut_profile(BlindGutProfile(), out_dir)


def test_qa_blind_gut_causal_stats_bounded_and_prefix_invariant() -> None:
    rng = np.random.default_rng(7)
    prefix = rng.standard_normal(2200)
    extended = np.concatenate([prefix, rng.standard_normal(500) * 100.0])
    p95_short = blind_gut_mod._causal_running_p95(prefix, floor=0.1)
    p95_long = blind_gut_mod._causal_running_p95(extended, floor=0.1)
    assert float(np.max(np.abs(p95_short - p95_long[: prefix.size]))) == 0.0

    z_short = blind_gut_mod._causal_robust_z(prefix)
    z_long = blind_gut_mod._causal_robust_z(extended)
    assert float(np.max(np.abs(z_short - z_long[: prefix.size]))) == 0.0


def test_blind_rt60_class_api_and_clap_v5_audio_kwarg(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real blind_rt60.BlindRT60 class API and transformers>=5 ClapProcessor(audio=...) work."""
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    mono = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    seen: dict[str, Any] = {}

    class _FakeBlindRT60:
        def __init__(self, fs: int = 8000) -> None:
            seen["rt60_fs"] = fs

        def estimate(self, x: np.ndarray, sample_rate: int) -> float:
            seen["rt60_len"] = x.shape[0]
            seen["rt60_sr"] = sample_rate
            return 1.85

    fake_rt60 = types.ModuleType("blind_rt60")
    fake_rt60.BlindRT60 = _FakeBlindRT60  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "blind_rt60", fake_rt60)
    assert blind_gut_mod._try_blind_rt60(mono, sr) == pytest.approx(1.85)
    assert seen["rt60_fs"] == 8000
    assert seen["rt60_sr"] == sr

    class _FakeClapV5Processor:
        @classmethod
        def from_pretrained(cls, _name: str, **_kw: Any) -> _FakeClapV5Processor:
            return cls()

        def __call__(
            self,
            text: Any = None,
            audio: Any = None,
            **kw: Any,
        ) -> dict[str, Any]:
            if "audios" in kw:
                raise TypeError("deprecated audios kwarg")
            seen["clap_audio_count"] = len(audio)
            seen["clap_audio_dtype"] = audio[0].dtype
            seen["clap_padding"] = kw.get("padding")
            return {"input_features": None}

    class _FakeClapModel:
        @classmethod
        def from_pretrained(cls, _name: str, **_kw: Any) -> _FakeClapModel:
            return cls()

        def eval(self) -> None:
            pass

        def __call__(self, **_kw: Any) -> Any:
            scores = np.zeros((1, 8 + len(blind_gut_mod._SENSORY_ANCHOR_BANK)), dtype=np.float64)
            scores[0, 8] = 5.0
            return types.SimpleNamespace(logits_per_audio=_FakeClapTensor(scores))

    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
    fake_tr = types.ModuleType("transformers")
    fake_tr.ClapProcessor = _FakeClapV5Processor  # type: ignore[attr-defined]
    fake_tr.ClapModel = _FakeClapModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tr)

    res = blind_gut_mod._try_clap_projection(
        mono,
        sr,
        SensoryCoordinates(
            temperature_warm_to_cold=0.0,
            space_dry_to_wet=0.0,
            texture_glossy_to_gritty=0.0,
            scale_intimate_to_massive=0.0,
        ),
    )
    assert res is not None
    assert seen["clap_audio_count"] == 1
    assert seen["clap_audio_dtype"] == np.float32
    assert seen["clap_padding"] is True
