# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""4-tier opaque-box E2E test suite for Doc 1 (Step 1 & Step 5) and Doc 2 (7-Step Direction).

Covers all 22 features in ``PROJECT.md § Feature Inventory`` across:
- Tier 1: Isolated feature coverage (5 deterministic cases per feature = 110 cases)
- Tier 2: Boundary, degenerate, and negative cases (15 cases)
- Tier 3: Cross-feature pairwise combinations (5 cases)
- Tier 4: Full offline multi-section E2E workflows (6 scenarios)

All M1-M3 modules and newly added models are imported lazily inside test/helper bodies so
``pytest --collect-only`` remains concurrent-safe while missing implementations fail loudly.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import re
import sys
import types
import typing
from collections.abc import Sequence
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import tomllib
import yaml
from pydantic import ValidationError
from scipy.signal import butter, fftconvolve, sosfiltfilt
from typer.testing import CliRunner

from mvdirector import api
from mvdirector.audio.analysis import analyze_project
from mvdirector.cli import app
from mvdirector.config import ProjectConfig
from mvdirector.errors import MediaToolError
from mvdirector.models import (
    Analysis,
    AudioCues,
    CutFeatures,
    Framing,
    LyricLine,
    Manifest,
    ShotType,
    TimeSpan,
    VideoStyle,
)
from mvdirector.planning.planner import (
    AudioListeningNotes,
    BibleReply,
    SetReply,
    ShotBatchReply,
    ShotCreative,
    build_manifest,
)
from mvdirector.project import Project
from mvdirector.setup import _EXTRAS_SPEC

ROOT = Path(__file__).resolve().parent.parent
SR_44K = 44100

ALL_16_DOC1_CUE_TYPES: frozenset[str] = frozenset(
    {
        "vocal_breath_intake",
        "vocal_delivery_regime",
        "vocal_vulnerability_peak",
        "vocal_stereo_stack",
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
        "master_silence_gap",
    }
)

EXPECTED_STEM_LAYERS: dict[str, str] = {
    "vocals": "performance_and_framing",
    "drums": "edit_cadence",
    "bass": "camera_weight_and_lens",
    "harmony_fx": "lighting_and_atmosphere",
}

DSP_PROFILE_KEYS: tuple[str, ...] = (
    "spectral_centroid_hz_mean",
    "warmth_to_brightness_ratio",
    "psychoacoustic_roughness_asper",
    "psychoacoustic_sharpness_acum",
    "estimated_rt60_sec",
    "stereo_width_mid_side_ratio",
    "integrated_lufs",
    "crest_factor_db",
)

SENSORY_COORD_KEYS: tuple[str, ...] = (
    "temperature_warm_to_cold",
    "space_dry_to_wet",
    "texture_glossy_to_gritty",
    "scale_intimate_to_massive",
)

BANNED_MIR_PACKAGES: tuple[str, ...] = ("essentia", "madmom", "spleeter", "laion-clap")


# --------------------------------------------------------------------------- lazy M1-M3 imports


def _import_blind_gut() -> Any:
    from mvdirector.audio import blind_gut

    return blind_gut


def _import_stem_autopsy() -> Any:
    from mvdirector.audio import stem_autopsy

    return stem_autopsy


def _import_step1_models() -> tuple[Any, ...]:
    from mvdirector.models import (
        BlindGutProfile,
        EmotionalGravityAnchor,
        FatigueZone,
        PhysicalTemperature,
    )

    return (
        BlindGutProfile,
        EmotionalGravityAnchor,
        FatigueZone,
        PhysicalTemperature,
    )


def _import_step5_models() -> tuple[Any, ...]:
    from mvdirector.models import (
        StemAutopsyEvent,
        StemAutopsyReport,
    )

    return StemAutopsyEvent, StemAutopsyReport


def _import_doc1_models() -> tuple[Any, ...]:
    return (*_import_step1_models(), *_import_step5_models())


def _import_doc2_models() -> tuple[Any, ...]:
    from mvdirector.models import (
        SectionBeat,
        SetupBlueprintSlot,
        SongInterpretation,
    )

    return SectionBeat, SetupBlueprintSlot, SongInterpretation


def _as_dict(obj: Any) -> dict[str, Any]:
    return obj.model_dump() if hasattr(obj, "model_dump") else dict(obj)


# ----------------------------------------------------------------- synthetic 44.1 kHz generators


def _time_axis(duration_sec: float, sr: int = SR_44K) -> np.ndarray:
    return np.arange(int(round(duration_sec * sr)), dtype=np.float64) / float(sr)


def _to_stereo(mono: np.ndarray, *, side: np.ndarray | None = None) -> np.ndarray:
    left = mono if side is None else mono + side
    right = mono if side is None else mono - side
    return np.column_stack([left, right]).astype(np.float32)


def _synth_tone_stereo(
    duration_sec: float,
    freqs_hz: Sequence[float],
    *,
    amplitude: float = 0.25,
    sr: int = SR_44K,
    wide: bool = False,
) -> np.ndarray:
    t = _time_axis(duration_sec, sr)
    sig = np.zeros_like(t)
    for idx, f in enumerate(freqs_hz):
        sig += np.sin(2.0 * np.pi * f * t + 0.3 * idx)
    if len(freqs_hz) > 0:
        sig = sig / float(len(freqs_hz))
    mid = amplitude * sig
    if not wide:
        return _to_stereo(mid)
    side = amplitude * 0.65 * np.cos(2.0 * np.pi * (freqs_hz[0] * 1.01) * t)
    return _to_stereo(mid, side=side)


def _synth_warm_dry_stereo(duration_sec: float = 16.0, sr: int = SR_44K) -> np.ndarray:
    t = _time_axis(duration_sec, sr)
    base = (
        0.55 * np.sin(2.0 * np.pi * 210.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 315.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 420.0 * t)
    )
    # Slow expressive envelope to keep crest factor elevated and sound dry/intimate.
    env = 0.25 + 0.75 * np.power(np.abs(np.sin(2.0 * np.pi * 0.5 * t)), 2.0)
    return _to_stereo(0.28 * env * base)


def _synth_cold_wet_rough_stereo(
    duration_sec: float = 16.0,
    sr: int = SR_44K,
    *,
    rt60_sec: float = 1.8,
    seed: int = 11,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _time_axis(duration_sec, sr)
    # Beating high-frequency partials (~70 Hz modulation in 3.5-6 kHz band) + gritty noise.
    harsh = (
        0.45 * np.sin(2.0 * np.pi * 3800.0 * t)
        + 0.45 * np.sin(2.0 * np.pi * 3870.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 5400.0 * t)
        + 0.18 * rng.standard_normal(len(t))
    )
    # Dense compressed clipping texture for low crest factor.
    compressed = np.tanh(2.4 * harsh) * 0.35
    ir_len = int(rt60_sec * sr)
    ir_t = np.arange(ir_len, dtype=np.float64) / float(sr)
    decay = np.exp(-6.9078 * ir_t / max(0.05, rt60_sec))
    ir_l = rng.standard_normal(ir_len) * decay
    ir_r = rng.standard_normal(ir_len) * decay
    ir_l /= max(1e-9, float(np.sqrt(np.sum(ir_l**2))))
    ir_r /= max(1e-9, float(np.sqrt(np.sum(ir_r**2))))
    wet_l = fftconvolve(compressed, ir_l, mode="full")[: len(t)]
    wet_r = fftconvolve(compressed, ir_r, mode="full")[: len(t)]
    return np.column_stack([wet_l, wet_r]).astype(np.float32)


def _synth_impulse_reverb(
    duration_sec: float = 14.0,
    *,
    rt60_sec: float = 1.5,
    wet: bool = True,
    sr: int = SR_44K,
    seed: int = 23,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sr))
    dry = np.zeros(n, dtype=np.float64)
    step = int(2.5 * sr)
    for idx in range(int(0.5 * sr), n - int(0.5 * sr), step):
        burst_len = min(400, n - idx)
        dry[idx : idx + burst_len] = 0.7 * np.exp(-np.arange(burst_len) / 60.0)
    if not wet:
        return _to_stereo(dry)
    ir_len = int(max(0.2, rt60_sec) * sr)
    ir_t = np.arange(ir_len, dtype=np.float64) / float(sr)
    tail = np.exp(-6.9078 * ir_t / max(0.05, rt60_sec))
    ir_l = rng.standard_normal(ir_len) * tail
    ir_r = rng.standard_normal(ir_len) * tail
    ir_l[0] = 1.0
    ir_r[0] = 1.0
    ir_l /= max(1e-9, float(np.sqrt(np.sum(ir_l**2))))
    ir_r /= max(1e-9, float(np.sqrt(np.sum(ir_r**2))))
    wet_l = fftconvolve(dry, ir_l, mode="full")[:n]
    wet_r = fftconvolve(dry, ir_r, mode="full")[:n]
    return np.column_stack([wet_l, wet_r]).astype(np.float32)


def _synth_early_drop_late_climax(
    *,
    duration_sec: float = 205.0,
    early_drop_sec: float = 48.0,
    climax_sec: float = 190.0,
    sr: int = SR_44K,
    seed: int = 31,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _time_axis(duration_sec, sr)
    n = len(t)
    # Quiet minimal pad (-28 dBFS) prior to 0:48.
    sig_l = 0.03 * np.sin(2.0 * np.pi * 261.63 * t)
    sig_r = 0.03 * np.sin(2.0 * np.pi * 261.63 * t)

    # Sharp +14 dB drop at early_drop_sec with sub-bass (<80 Hz), air (>8 kHz), chord shift.
    i_drop = int(early_drop_sec * sr)
    i_valley = int((early_drop_sec + 18.0) * sr)
    drop_t = t[i_drop:i_valley]
    drop_wave = (
        0.22 * np.sin(2.0 * np.pi * 48.0 * drop_t)
        + 0.16 * np.sin(2.0 * np.pi * 392.0 * drop_t)
        + 0.12 * np.sin(2.0 * np.pi * 9500.0 * drop_t)
    )
    sig_l[i_drop:i_valley] += drop_wave
    sig_r[i_drop:i_valley] += drop_wave * 0.8 + 0.08 * np.cos(2.0 * np.pi * 587.33 * drop_t)

    # Calm bridge valley before 3:10 climax.
    i_climax = int(climax_sec * sr)
    climax_end = min(n, int((climax_sec + 12.0) * sr))
    climax_t = t[i_climax:climax_end]
    climax_wave = (
        0.50 * np.sin(2.0 * np.pi * 42.0 * climax_t)
        + 0.35 * np.sin(2.0 * np.pi * 466.16 * climax_t)
        + 0.25 * np.sin(2.0 * np.pi * 10500.0 * climax_t)
        + 0.12 * rng.standard_normal(len(climax_t))
    )
    sig_l[i_climax:climax_end] += climax_wave
    sig_r[i_climax:climax_end] += climax_wave * 0.75 + 0.10 * np.cos(
        2.0 * np.pi * 622.25 * climax_t
    )
    return np.column_stack([sig_l, sig_r]).astype(np.float32)


def _synth_tension_void(
    duration_sec: float = 40.0, void_start: float = 20.0, void_end: float = 22.0, sr: int = SR_44K
) -> np.ndarray:
    t = _time_axis(duration_sec, sr)
    sig_l = 0.28 * np.sin(2.0 * np.pi * 220.0 * t) + 0.18 * np.sin(2.0 * np.pi * 440.0 * t)
    sig_r = 0.28 * np.cos(2.0 * np.pi * 330.0 * t) + 0.18 * np.sin(2.0 * np.pi * 660.0 * t)
    mask = (t >= void_start) & (t < void_end)
    sig_l[mask] = 0.0005 * np.sin(2.0 * np.pi * 220.0 * t[mask])
    sig_r[mask] = sig_l[mask]
    return np.column_stack([sig_l, sig_r]).astype(np.float32)


def _synth_fatigue_loop(
    duration_sec: float = 48.0,
    loop_start: float = 10.0,
    loop_end: float = 34.0,
    *,
    sr: int = SR_44K,
    seed: int = 41,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _time_axis(duration_sec, sr)
    n = len(t)
    out = np.zeros((n, 2), dtype=np.float32)

    # Rich evolving sections outside [loop_start, loop_end].
    freqs = [196.0, 246.94, 293.66, 392.0, 523.25, 659.25]
    for sec_idx in range(int(duration_sec // 3)):
        s0 = int(sec_idx * 3.0 * sr)
        s1 = min(n, int((sec_idx + 1) * 3.0 * sr))
        tt = t[s0:s1]
        f = freqs[sec_idx % len(freqs)]
        amp = 0.15 + 0.15 * ((sec_idx % 3) / 2.0)
        tone = amp * (np.sin(2.0 * np.pi * f * tt) + 0.4 * np.sin(2.0 * np.pi * (f * 2.5) * tt))
        out[s0:s1, 0] = tone
        out[s0:s1, 1] = tone * (0.6 if sec_idx % 2 == 0 else -0.6)

    # Exact identical 2.0s musical motif repeated seamlessly across [loop_start, loop_end].
    cell_n = int(2.0 * sr)
    cell_t = np.arange(cell_n, dtype=np.float64) / float(sr)
    cell_mono = 0.25 * (
        np.sin(2.0 * np.pi * 220.0 * cell_t)
        + 0.45 * np.sin(2.0 * np.pi * 329.63 * cell_t)
        + 0.20 * np.sin(2.0 * np.pi * 440.0 * cell_t)
    )
    for beat_off in (0.0, 0.5, 1.0, 1.5):
        b0 = int(beat_off * sr)
        b1 = min(cell_n, b0 + int(0.06 * sr))
        cell_mono[b0:b1] += 0.18 * np.exp(-np.arange(b1 - b0) / 180.0)
    cell_mono += 0.01 * rng.standard_normal(cell_n)
    cell_st = _to_stereo(cell_mono)

    i0 = int(loop_start * sr)
    i1 = min(n, int(loop_end * sr))
    span = i1 - i0
    reps = (span + cell_n - 1) // cell_n
    tiled = np.tile(cell_st, (reps, 1))[:span]
    out[i0:i1] = tiled
    return out


def _bandpass_noise(
    n_samples: int,
    lo_hz: float,
    hi_hz: float,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float64)
    work_n = max(n_samples, 128)
    raw = rng.standard_normal(work_n)
    sos = butter(4, [lo_hz, min(hi_hz, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    filtered = sosfiltfilt(sos, raw)[:n_samples]
    peak = float(np.max(np.abs(filtered)))
    return filtered / max(1e-9, peak)


def _synth_vocals_stem(
    duration_sec: float = 24.0,
    *,
    breath_at: float | None = None,
    whisper_span: tuple[float, float] | None = None,
    belt_span: tuple[float, float] | None = None,
    crack_at: float | None = None,
    vibrato_span: tuple[float, float] | None = None,
    stereo_stack_span: tuple[float, float] | None = None,
    sr: int = SR_44K,
    seed: int = 51,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _time_axis(duration_sec, sr)
    left = np.zeros_like(t)
    right = np.zeros_like(t)

    if breath_at is not None:
        # 200 ms 2-6 kHz unvoiced aspiration burst followed by voiced 220 Hz phrase.
        b0 = max(0, int(breath_at * sr))
        b1 = min(len(t), int((breath_at + 0.20) * sr))
        if b1 > b0:
            hf = _bandpass_noise(b1 - b0, 2000.0, 6000.0, sr, rng)
            bt_env = np.linspace(0.0, 1.0, b1 - b0)
            # Front-weighted envelope peaking ~30 ms after onset so onset & peak stay tight.
            env = np.minimum(1.0, bt_env * 6.0) * np.exp(-2.8 * bt_env)
            env /= max(1e-9, float(np.max(env)))
            left[b0:b1] += 0.18 * env * hf
            right[b0:b1] += 0.18 * env * hf
        p0 = min(len(t), int((breath_at + 0.24) * sr))
        p1 = min(len(t), int((breath_at + 2.50) * sr))
        if p1 > p0:
            pt = t[p0:p1]
            phrase = 0.28 * (
                np.sin(2.0 * np.pi * 220.0 * pt) + 0.4 * np.sin(2.0 * np.pi * 440.0 * pt)
            )
            left[p0:p1] += phrase
            right[p0:p1] += phrase

    if whisper_span is not None:
        w0, w1 = int(whisper_span[0] * sr), int(whisper_span[1] * sr)
        hf = _bandpass_noise(w1 - w0, 2000.0, 6000.0, sr, rng)
        # Keep 2-6 kHz aspiration noise dominant over the quiet 210 Hz undertone.
        whisper = 0.08 * hf + 0.012 * np.sin(2.0 * np.pi * 210.0 * t[w0:w1])
        left[w0:w1] += whisper
        right[w0:w1] += whisper

    if belt_span is not None:
        a0, a1 = int(belt_span[0] * sr), int(belt_span[1] * sr)
        bt = t[a0:a1]
        belt = 0.42 * (
            np.sin(2.0 * np.pi * 440.0 * bt)
            + 0.50 * np.sin(2.0 * np.pi * 880.0 * bt)
            + 0.25 * np.sin(2.0 * np.pi * 1320.0 * bt)
        )
        left[a0:a1] += belt
        right[a0:a1] += belt

    if crack_at is not None:
        c0 = max(0, int((crack_at - 1.0) * sr))
        c1 = min(len(t), int((crack_at + 1.2) * sr))
        ct = t[c0:c1]
        f0 = np.full_like(ct, 293.66)
        jump_mask = ct >= crack_at
        f0[jump_mask] = 440.0  # +7 semitone crack
        phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
        syllable = 0.34 * (np.sin(phase) + 0.45 * np.sin(2.0 * phase))
        dip = (ct >= crack_at - 0.02) & (ct < crack_at + 0.015)
        syllable[dip] *= 0.05  # 35 ms unvoiced micro-break
        left[c0:c1] += syllable
        right[c0:c1] += syllable

    if vibrato_span is not None:
        v0, v1 = int(vibrato_span[0] * sr), int(vibrato_span[1] * sr)
        vt = t[v0:v1]
        # 5.8 Hz vibrato with ~65 cent (+/- 3.8%) modulation extent.
        f0 = 329.63 * (1.0 + 0.038 * np.sin(2.0 * np.pi * 5.8 * vt))
        phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
        vib = 0.32 * (np.sin(phase) + 0.4 * np.sin(2.0 * phase))
        left[v0:v1] += vib
        right[v0:v1] += vib

    if stereo_stack_span is not None:
        s0, s1 = int(stereo_stack_span[0] * sr), int(stereo_stack_span[1] * sr)
        st = t[s0:s1]
        lead = 0.22 * np.sin(2.0 * np.pi * 261.63 * st)
        harm_l = 0.26 * np.sin(2.0 * np.pi * 329.63 * st + 0.4)
        harm_r = 0.26 * np.sin(2.0 * np.pi * 392.00 * st + 1.9)
        left[s0:s1] += lead + harm_l
        right[s0:s1] += lead - harm_r

    return np.column_stack([left, right]).astype(np.float32)


def _synth_drums_stem(
    duration_sec: float = 24.0,
    *,
    bpm: float = 120.0,
    fill_spans: Sequence[tuple[float, float]] = (),
    swell_at: float | None = None,
    dropout_spans: Sequence[tuple[float, float]] = (),
    include_hats: bool = True,
    sr: int = SR_44K,
    seed: int = 61,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sr))
    sig = np.zeros(n, dtype=np.float64)
    beat_sec = 60.0 / bpm

    # Kick (beats 1 & 3) and snare (beats 2 & 4) + 8th hi-hats.
    num_beats = int(duration_sec / beat_sec)
    for b in range(num_beats):
        t0 = b * beat_sec
        idx = int(t0 * sr)
        if b % 2 == 0:
            # 60 Hz kick sweep.
            k_len = min(int(0.14 * sr), n - idx)
            kt = np.arange(k_len, dtype=np.float64) / float(sr)
            kick = 0.55 * np.sin(2.0 * np.pi * (95.0 * np.exp(-kt * 18.0) + 45.0) * kt)
            sig[idx : idx + k_len] += kick * np.exp(-kt * 16.0)
        else:
            # Snare body (220 Hz) + 2-5 kHz snap.
            s_len = min(int(0.12 * sr), n - idx)
            st = np.arange(s_len, dtype=np.float64) / float(sr)
            snap = _bandpass_noise(s_len, 2000.0, 5000.0, sr, rng)
            snare = 0.35 * np.sin(2.0 * np.pi * 220.0 * st) + 0.30 * snap
            sig[idx : idx + s_len] += snare * np.exp(-st * 20.0)

        if include_hats:
            for sub in (0.0, 0.5):
                h_idx = int((t0 + sub * beat_sec) * sr)
                if h_idx >= n:
                    continue
                h_len = min(int(0.04 * sr), n - h_idx)
                ht = np.arange(h_len, dtype=np.float64) / float(sr)
                hat = 0.14 * np.sin(2.0 * np.pi * 9200.0 * ht) * np.exp(-ht * 65.0)
                sig[h_idx : h_idx + h_len] += hat

    # Dense 16th-note off-template fills.
    sixteenth = beat_sec / 4.0
    for f_start, f_end in fill_spans:
        cur = f_start
        while cur < f_end:
            f_idx = int(cur * sr)
            f_len = min(int(0.05 * sr), n - f_idx)
            if f_len > 10:
                ft = np.arange(f_len, dtype=np.float64) / float(sr)
                hit = 0.48 * np.sin(2.0 * np.pi * 260.0 * ft) * np.exp(-ft * 28.0)
                sig[f_idx : f_idx + f_len] += hit
            cur += sixteenth

    # High-frequency reverse-cymbal swell ending in crash transient.
    if swell_at is not None:
        s0 = max(0, int((swell_at - 1.2) * sr))
        s1 = min(n, int(swell_at * sr))
        sw_len = s1 - s0
        if sw_len > 10:
            ramp = np.linspace(0.02, 1.0, sw_len) ** 2.4
            hf = _bandpass_noise(sw_len, 6000.0, 14000.0, sr, rng)
            sig[s0:s1] += 0.36 * ramp * hf
        c_end = min(n, s1 + int(0.25 * sr))
        if c_end > s1:
            ct = np.arange(c_end - s1, dtype=np.float64) / float(sr)
            sig[s1:c_end] += 0.5 * rng.standard_normal(c_end - s1) * np.exp(-ct * 10.0)

    # True drum dropouts.
    for d_start, d_end in dropout_spans:
        d0 = max(0, int(d_start * sr))
        d1 = min(n, int(d_end * sr))
        sig[d0:d1] = 0.0

    return _to_stereo(sig)


def _synth_bass_stem(
    duration_sec: float = 24.0,
    *,
    base_amp: float = 0.08,
    impact_span: tuple[float, float] | None = None,
    dropout_span: tuple[float, float] | None = None,
    glide_span: tuple[float, float] | None = None,
    octave_jump_at: float | None = None,
    sr: int = SR_44K,
) -> np.ndarray:
    t = _time_axis(duration_sec, sr)
    f0 = np.full_like(t, 55.0)
    amp = np.full_like(t, base_amp)

    if octave_jump_at is not None:
        f0[t >= octave_jump_at] = 110.0

    if glide_span is not None:
        g0, g1 = glide_span
        mask = (t >= g0) & (t < g1)
        if np.any(mask):
            f0[mask] = np.geomspace(55.0, 110.0, int(np.sum(mask)))
            amp[mask] = max(base_amp, 0.30)

    if impact_span is not None:
        i0, i1 = impact_span
        mask = (t >= i0) & (t < i1)
        amp[mask] = 0.45

    if dropout_span is not None:
        d0, d1 = dropout_span
        mask = (t >= d0) & (t < d1)
        amp[mask] = 0.005

    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
    sig = amp * (0.75 * np.sin(phase) + 0.35 * np.sin(2.0 * phase))
    return _to_stereo(sig)


def _synth_harmony_stem(
    duration_sec: float = 24.0,
    *,
    bpm: float = 120.0,
    riser_span: tuple[float, float] | None = None,
    ostinato_span: tuple[float, float] | None = None,
    pivot_at: float | None = None,
    tail_at: float | None = None,
    pad_amp: float = 0.14,
    sr: int = SR_44K,
) -> np.ndarray:
    t = _time_axis(duration_sec, sr)
    # C-major triad pad (C4, E4, G4).
    sig = (
        pad_amp
        * (
            np.sin(2.0 * np.pi * 261.63 * t)
            + np.sin(2.0 * np.pi * 329.63 * t)
            + np.sin(2.0 * np.pi * 392.00 * t)
        )
        / 3.0
    )

    if pivot_at is not None:
        mask = t >= pivot_at
        # Abrupt distant pivot to F#-diminished / minor tension (F#4, A4, C5, D#5).
        sig[mask] = (
            pad_amp
            * (
                np.sin(2.0 * np.pi * 369.99 * t[mask])
                + np.sin(2.0 * np.pi * 440.00 * t[mask])
                + np.sin(2.0 * np.pi * 523.25 * t[mask])
                + 0.7 * np.sin(2.0 * np.pi * 622.25 * t[mask])
            )
            / 3.0
        )

    if riser_span is not None:
        r0, r1 = riser_span
        mask = (t >= r0) & (t < r1)
        if np.any(mask):
            n_r = int(np.sum(mask))
            f_sweep = np.geomspace(300.0, 4500.0, n_r)
            ph = 2.0 * np.pi * np.cumsum(f_sweep) / float(sr)
            env = np.linspace(0.05, 0.42, n_r)
            sig[mask] += env * (np.sin(ph) + 0.5 * np.sin(2.0 * ph))

    if ostinato_span is not None:
        o0, o1 = ostinato_span
        step = (60.0 / bpm) / 4.0  # 16th-note grid
        notes = (261.63, 329.63, 392.00, 523.25)
        cur = o0
        idx_note = 0
        while cur < o1:
            s0 = int(cur * sr)
            s1 = min(len(t), int((cur + step * 0.75) * sr))
            if s1 > s0:
                nt = np.arange(s1 - s0, dtype=np.float64) / float(sr)
                f = notes[idx_note % len(notes)]
                sig[s0:s1] += 0.26 * np.sin(2.0 * np.pi * f * nt) * np.exp(-nt * 18.0)
            cur += step
            idx_note += 1

    if tail_at is not None:
        mask = t >= tail_at
        if np.any(mask):
            dt = t[mask] - tail_at
            sig[mask] = 0.24 * np.sin(2.0 * np.pi * 261.63 * t[mask]) * np.exp(-dt / 0.8)

    return _to_stereo(sig)


def _apply_master_silence_gap(
    stems: dict[str, np.ndarray], gap_start: float, gap_end: float, sr: int = SR_44K
) -> dict[str, np.ndarray]:
    i0 = max(0, int(gap_start * sr))
    i1 = int(gap_end * sr)
    out: dict[str, np.ndarray] = {}
    for name, arr in stems.items():
        copy = arr.copy()
        copy[i0 : min(len(copy), i1)] = 0.0
        out[name] = copy
    return out


def _inject_bleed(
    target_stem: np.ndarray, donor_stem: np.ndarray, *, bleed_db: float
) -> np.ndarray:
    gain = 10.0 ** (bleed_db / 20.0)
    n = min(len(target_stem), len(donor_stem))
    out = target_stem.copy()
    out[:n] = out[:n] + gain * donor_stem[:n]
    return out.astype(np.float32)


def _beats_grid(duration_sec: float, bpm: float = 120.0) -> tuple[list[float], list[float]]:
    step = 60.0 / bpm
    beats = [round(i * step, 4) for i in range(int(duration_sec / step))]
    bars = beats[::4]
    return beats, bars


def _write_toy_workflows(wf_dir: Path) -> dict[str, str]:
    wf_dir.mkdir(parents=True, exist_ok=True)
    graph = {
        "1": {"class_type": "Prompt", "inputs": {"text": "", "negative": ""}},
        "2": {
            "class_type": "Sampler",
            "inputs": {"seed": 0, "steps": 20, "width": 0, "height": 0, "length": 0, "fps": 0},
        },
        "3": {"class_type": "Load", "inputs": {"image": "", "audio": ""}},
        "9": {"class_type": "Save", "inputs": {"prefix": "out"}},
    }
    (wf_dir / "graph.api.json").write_text(json.dumps(graph), encoding="utf-8")
    names = {"t2i": ".png", "still": ".png", "lipsync": ".mp4", "i2v": ".mp4"}
    for name, ext in names.items():
        bindings = {
            "workflow": "graph.api.json",
            "inputs": {
                "positive_prompt": [{"node": "1", "field": "text"}],
                "negative_prompt": [{"node": "1", "field": "negative"}],
                "seed": [{"node": "2", "field": "seed"}],
                "steps": [{"node": "2", "field": "steps"}],
                "width": [{"node": "2", "field": "width"}],
                "height": [{"node": "2", "field": "height"}],
                "num_frames": [{"node": "2", "field": "length"}],
                "fps": [{"node": "2", "field": "fps"}],
                "image": [{"node": "3", "field": "image"}],
                "reference_image": [{"node": "3", "field": "image"}],
                "audio": [{"node": "3", "field": "audio"}],
            },
            "required": ["positive_prompt", "seed"],
            "output": {"node": "9", "extensions": [ext]},
        }
        (wf_dir / f"{name}.bindings.json").write_text(json.dumps(bindings), encoding="utf-8")
    return {name: f"{name}.bindings.json" for name in names}


def _build_e2e_project(
    root: Path,
    *,
    title: str = "E2E Test Song",
    mix_audio: np.ndarray,
    stems: dict[str, np.ndarray] | None = None,
    lyrics_text: str = "",
    style_text: str = "Cinematic neon noir, 120 BPM.",
    bpm: float | None = 120.0,
    key: str | None = "C minor",
    video_style: VideoStyle = VideoStyle.LIPSYNC,
    sr: int = SR_44K,
    word_timestamps: list[dict[str, Any]] | None = None,
) -> Project:
    inputs_dir = root / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    sf.write(inputs_dir / "mix.wav", mix_audio, sr)

    if stems:
        stems_dir = inputs_dir / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        for stem_name, arr in stems.items():
            disk_name = "other" if stem_name == "harmony_fx" else stem_name
            sf.write(stems_dir / f"{disk_name}.wav", arr, sr)
        if "vocals" in stems:
            sf.write(inputs_dir / "vocals.wav", stems["vocals"], sr)

    if lyrics_text:
        (inputs_dir / "lyrics.txt").write_text(lyrics_text, encoding="utf-8")
    (inputs_dir / "style.md").write_text(style_text, encoding="utf-8")

    config = ProjectConfig(title=title)
    config.llm.enabled = False
    config.planning.video_style = video_style
    config.planning.max_lipsync_share = None
    config.music.bpm = bpm
    config.music.key = key
    if not stems or "vocals" not in stems:
        config.inputs.vocals = None
    if not lyrics_text:
        config.inputs.lyrics = None
    if word_timestamps is not None:
        wt_path = inputs_dir / "word_timestamps.json"
        wt_path.write_text(json.dumps(word_timestamps), encoding="utf-8")
        config.inputs.word_timestamps = "inputs/word_timestamps.json"
    config.comfy.base_url = "http://comfy.test"
    config.comfy.poll_interval = 0.0
    config.comfy.workflows = _write_toy_workflows(root / "workflows")
    (root / "project.yaml").write_text(
        yaml.safe_dump(config.model_dump(mode="json")), encoding="utf-8"
    )
    return Project.open(root)


# ------------------------------------------------------------------ offline ScriptedDoc2LLM fake


def _unwrap_annotation(ann: Any) -> Any:
    origin = typing.get_origin(ann)
    if origin is typing.Annotated:
        return _unwrap_annotation(typing.get_args(ann)[0])
    if origin in (typing.Union, types.UnionType):
        non_none = [a for a in typing.get_args(ann) if a is not type(None)]
        if non_none:
            return _unwrap_annotation(non_none[0])
    return ann


def _extract_model_from_annotation(ann: Any) -> type[Any] | None:
    unwrapped = _unwrap_annotation(ann)
    origin = typing.get_origin(unwrapped)
    if origin in (list, Sequence, tuple, set, frozenset):
        args = typing.get_args(unwrapped)
        if args:
            elem = _unwrap_annotation(args[0])
            if isinstance(elem, type) and hasattr(elem, "model_fields"):
                return elem
    if isinstance(unwrapped, type) and hasattr(unwrapped, "model_fields"):
        return unwrapped
    return None


def _coerce_energy_value(ann: Any, energy_label: str, energy_score: float) -> Any:
    unwrapped = _unwrap_annotation(ann)
    if typing.get_origin(unwrapped) is typing.Literal:
        choices = typing.get_args(unwrapped)
        for choice in choices:
            if str(choice).lower() == energy_label.lower():
                return choice
        return choices[0]
    if unwrapped is int:
        return max(1, min(10, int(round(energy_score * 10))))
    if unwrapped is float:
        return float(energy_score)
    return energy_label


def _default_for_annotation(ann: Any, *, fallback_str: str = "A") -> Any:
    unwrapped = _unwrap_annotation(ann)
    origin = typing.get_origin(unwrapped)
    if origin is typing.Literal:
        return typing.get_args(unwrapped)[0]
    if isinstance(unwrapped, type) and issubclass(unwrapped, Enum):
        return list(unwrapped)[0]
    if unwrapped is bool:
        return False
    if unwrapped is int:
        return 1
    if unwrapped is float:
        return 0.0
    if unwrapped is str:
        return fallback_str or "A"
    if origin in (list, Sequence, set, frozenset):
        args = typing.get_args(unwrapped)
        if args and _unwrap_annotation(args[0]) is str:
            return [fallback_str or "A"]
        return []
    if origin is dict:
        return {}
    return fallback_str or "A"


def _adapt_setup_blueprint(
    slot_defs: list[dict[str, Any]],
    *,
    slot_cls: type[Any] | None = None,
) -> list[dict[str, Any]]:
    """Adapt canonical Setup A-E definitions dynamically to SetupBlueprintSlot fields."""
    if slot_cls is None:
        blueprint_field = BibleReply.model_fields.get("setup_blueprint")
        if blueprint_field is not None and blueprint_field.annotation is not None:
            slot_cls = _extract_model_from_annotation(blueprint_field.annotation)
    if slot_cls is None:
        (_, slot_cls, _) = _import_doc2_models()

    fields = getattr(slot_cls, "model_fields", {})
    if not fields:
        return [dict(item) for item in slot_defs]

    adapted: list[dict[str, Any]] = []
    for item in slot_defs:
        mapped: dict[str, Any] = {}
        for fname, finfo in fields.items():
            key = fname.lower()
            ann = finfo.annotation
            if key in {
                "setup",
                "code",
                "id",
                "slot",
                "setup_id",
                "setup_code",
                "key",
                "letter",
                "tier",
            }:
                mapped[fname] = item["code"]
            elif key in {
                "label",
                "name",
                "title",
                "world",
                "setting",
                "set_name",
                "environment",
            }:
                mapped[fname] = item["label"]
            elif key in {
                "description",
                "desc",
                "summary",
                "look",
                "visual",
                "visual_world",
                "lighting",
                "treatment",
            }:
                mapped[fname] = item["description"]
            elif key in {"sections", "section_names", "section_list", "target_sections"}:
                mapped[fname] = list(item["sections"])
            elif key in {"section", "section_name"}:
                mapped[fname] = item["sections"][0] if item["sections"] else ""
            elif key in {"start_sec", "start", "start_time", "start_s", "begin_sec"}:
                mapped[fname] = float(item["start_sec"])
            elif key in {"end_sec", "end", "end_time", "end_s", "stop_sec"}:
                mapped[fname] = float(item["end_sec"])
            elif key in {"energy", "energy_level", "intensity"}:
                mapped[fname] = _coerce_energy_value(ann, item["energy"], item["energy_score"])
            elif key in {"notes", "rationale", "purpose", "arc_role", "role", "camera_energy"}:
                mapped[fname] = item["notes"]
            elif finfo.is_required():
                mapped[fname] = _default_for_annotation(ann, fallback_str=item["label"])
        adapted.append(mapped)
    return adapted


class ScriptedDoc2LLM:
    """Offline deterministic fake implementing ``LLMClient.complete_json`` for Doc 2 E2E tests."""

    supports_audio = False

    def __init__(
        self,
        *,
        literal_traps: list[str] | None = None,
        lyric_music_friction: str = "Euphoric synth pulse masking emotional isolation.",
        anchor_lines: list[str] | None = None,
        napkin_motif: str = "Single figure framed in a narrow doorway backlit by sodium amber.",
        dominant_hues: list[str] | None = None,
        camera_physics: str = "Locked architectural dolly with crisp specular reflections.",
        deliberate_subversion: str = "",
        escalation_anchor_sec: float | None = 86.0,
        early_burn_45s: bool = False,
        omit_section_beats: bool = False,
        ignore_locks_in_reply: bool = False,
        tag_anchor_lines_in_reply: bool = True,
        emit_literal_trap_in_shot: bool = False,
        flatten_framing_in_reply: bool = False,
        verse_asl: float = 3.6,
        chorus_asl: float = 1.6,
    ) -> None:
        self.literal_traps = (
            list(literal_traps)
            if literal_traps is not None
            else ["driving through the rain", "crying on the floor"]
        )
        self.lyric_music_friction = lyric_music_friction
        self.anchor_lines = (
            list(anchor_lines)
            if anchor_lines is not None
            else [
                "Hold the static until the glass gives way",
                "We count the seconds in neon shadow",
                "Nobody answers when the siren fades",
            ]
        )
        self.napkin_motif = napkin_motif
        self.dominant_hues = (
            list(dominant_hues) if dominant_hues is not None else ["cobalt blue", "sodium amber"]
        )
        self.camera_physics = camera_physics
        self.deliberate_subversion = deliberate_subversion
        self.escalation_anchor_sec = escalation_anchor_sec
        self.early_burn_45s = early_burn_45s
        self.omit_section_beats = omit_section_beats
        self.ignore_locks_in_reply = ignore_locks_in_reply
        self.tag_anchor_lines_in_reply = tag_anchor_lines_in_reply
        self.emit_literal_trap_in_shot = emit_literal_trap_in_shot
        self.flatten_framing_in_reply = flatten_framing_in_reply
        self.verse_asl = verse_asl
        self.chorus_asl = chorus_asl
        self.calls: list[tuple[str, str, str]] = []
        self._section_seen_counts: dict[str, int] = {}

    def complete_json(
        self, *, system: str, content: list[dict[str, Any]], schema: type[Any]
    ) -> Any:
        prompt_text = "\n".join(str(block.get("text", "")) for block in content)
        self.calls.append((schema.__name__, system, prompt_text))

        if schema is AudioListeningNotes:
            return AudioListeningNotes(
                meter_and_groove="Steady four-on-the-floor pulse with bridge dropout",
                instrumentation_and_texture="Warm bass foundation against bright synth risers",
                vocal_character="Intimate breath-forward verse rising into stacked chorus",
                atmosphere_and_subtext="Restrained tension exploding into late release",
                key_musical_turns=["0:48 drop", "1:28 bridge void", "1:44 final lift"],
            )

        if schema is BibleReply:
            return self._build_bible_reply()

        if schema is ShotBatchReply:
            return self._build_shot_batch_reply(prompt_text, system_text=system)

        raise AssertionError(f"Unexpected schema requested from ScriptedDoc2LLM: {schema}")

    def _build_bible_reply(self) -> BibleReply:
        if self.early_burn_45s:
            section_beats = [
                {
                    "section": "Intro",
                    "emotion": "anticipation",
                    "visual_beat": "Burn setup A immediately",
                    "camera_energy": "locked wide",
                    "target_asl_sec": self.verse_asl,
                    "shot_scale_progression": ["wide", "medium"],
                    "visual_setup": "A",
                },
                {
                    "section": "Verse 1",
                    "emotion": "restless",
                    "visual_beat": "Burn setups B, C, D, E inside first 40s",
                    "camera_energy": "rapid push",
                    "target_asl_sec": self.verse_asl,
                    "shot_scale_progression": ["medium", "close_up"],
                    "visual_setup": "E",
                },
                {
                    "section": "Chorus 1",
                    "emotion": "peak",
                    "visual_beat": "Already exhausted setups",
                    "camera_energy": "fast",
                    "target_asl_sec": self.chorus_asl,
                    "shot_scale_progression": ["wide", "close_up"],
                    "visual_setup": "E",
                },
            ]
            canonical_blueprint = [
                {
                    "code": "A",
                    "label": "Setup A",
                    "description": "Burn setup A immediately",
                    "sections": ["Intro"],
                    "start_sec": 0.0,
                    "end_sec": 10.0,
                    "energy": "low",
                    "energy_score": 0.3,
                    "notes": "early burn A",
                },
                {
                    "code": "B",
                    "label": "Setup B",
                    "description": "Burn setup B",
                    "sections": ["Verse 1"],
                    "start_sec": 10.0,
                    "end_sec": 20.0,
                    "energy": "medium",
                    "energy_score": 0.5,
                    "notes": "early burn B",
                },
                {
                    "code": "C",
                    "label": "Setup C",
                    "description": "Burn setup C",
                    "sections": ["Verse 1"],
                    "start_sec": 20.0,
                    "end_sec": 30.0,
                    "energy": "medium",
                    "energy_score": 0.6,
                    "notes": "early burn C",
                },
                {
                    "code": "D",
                    "label": "Setup D",
                    "description": "Burn setup D",
                    "sections": ["Verse 1"],
                    "start_sec": 30.0,
                    "end_sec": 38.0,
                    "energy": "high",
                    "energy_score": 0.75,
                    "notes": "early burn D",
                },
                {
                    "code": "E",
                    "label": "Setup E",
                    "description": "Burn setup E",
                    "sections": ["Chorus 1"],
                    "start_sec": 38.0,
                    "end_sec": 44.0,
                    "energy": "peak",
                    "energy_score": 0.9,
                    "notes": "early burn E",
                },
            ]
            blueprint = _adapt_setup_blueprint(canonical_blueprint)
        elif self.omit_section_beats:
            section_beats = []
            blueprint = []
        else:
            section_beats = [
                {
                    "section": "Intro",
                    "emotion": "curiosity",
                    "visual_beat": "Establish the Napkin Test doorway silhouette",
                    "camera_energy": "slow dolly",
                    "target_asl_sec": self.verse_asl,
                    "shot_scale_progression": ["wide", "medium"],
                    "visual_setup": "A",
                },
                {
                    "section": "Verse 1",
                    "emotion": "restrained",
                    "visual_beat": "Intimate eye-line performance in corridor",
                    "camera_energy": "measured push-in",
                    "target_asl_sec": self.verse_asl,
                    "shot_scale_progression": ["wide", "medium", "medium_close", "close_up"],
                    "visual_setup": "A",
                },
                {
                    "section": "Chorus 1",
                    "emotion": "surge",
                    "visual_beat": "Confirm and amplify the world rule",
                    "camera_energy": "kinetic sweep",
                    "target_asl_sec": self.chorus_asl,
                    "shot_scale_progression": ["wide", "medium_close", "close_up"],
                    "visual_setup": "B",
                },
                {
                    "section": "Verse 2",
                    "emotion": "friction",
                    "visual_beat": "Perspective flip inside rooftop reflection",
                    "camera_energy": "tracking arc",
                    "target_asl_sec": max(1.8, self.verse_asl - 0.6),
                    "shot_scale_progression": ["medium", "medium_close", "close_up"],
                    "visual_setup": "C",
                },
                {
                    "section": "Bridge",
                    "emotion": "vulnerable",
                    "visual_beat": "Strip back lights to raw silhouette void",
                    "camera_energy": "weightless glide",
                    "target_asl_sec": self.verse_asl + 0.5,
                    "shot_scale_progression": ["medium_close", "close_up"],
                    "visual_setup": "D",
                },
                {
                    "section": "Final Chorus",
                    "emotion": "transcendence",
                    "visual_beat": "Collide all motifs and hold final lingering frame",
                    "camera_energy": "rapid kinetic climax",
                    "target_asl_sec": self.chorus_asl,
                    "shot_scale_progression": ["wide", "medium", "close_up"],
                    "visual_setup": "E",
                },
            ]
            canonical_blueprint = [
                {
                    "code": "A",
                    "label": "Hallway Threshold",
                    "description": "narrow concrete hallway lit by single amber doorway",
                    "sections": ["Intro", "Verse 1"],
                    "start_sec": 0.0,
                    "end_sec": 40.0,
                    "energy": "low",
                    "energy_score": 0.35,
                    "notes": "Introduce visual thesis",
                },
                {
                    "code": "B",
                    "label": "Open Neon Stage",
                    "description": "wide wet slate stage bathed in cobalt rim light",
                    "sections": ["Chorus 1"],
                    "start_sec": 40.0,
                    "end_sec": 64.0,
                    "energy": "high",
                    "energy_score": 0.75,
                    "notes": "Confirm and amplify world rule",
                },
                {
                    "code": "C",
                    "label": "Mirrored Rooftop",
                    "description": "glass rooftop reflecting distant city towers",
                    "sections": ["Verse 2"],
                    "start_sec": 64.0,
                    "end_sec": 88.0,
                    "energy": "medium",
                    "energy_score": 0.65,
                    "notes": "Perspective flip before habituation",
                },
                {
                    "code": "D",
                    "label": "Shadow Void",
                    "description": "stripped black space with single overhead shaft",
                    "sections": ["Bridge"],
                    "start_sec": 88.0,
                    "end_sec": 104.0,
                    "energy": "low",
                    "energy_score": 0.4,
                    "notes": "Strip visuals back for breakdown",
                },
                {
                    "code": "E",
                    "label": "Shattered Atrium",
                    "description": "vast skylight atrium flooded with cobalt and amber haze",
                    "sections": ["Final Chorus", "Outro"],
                    "start_sec": 104.0,
                    "end_sec": 124.0,
                    "energy": "peak",
                    "energy_score": 0.95,
                    "notes": "Collide motifs at maximum intensity",
                },
            ]
            blueprint = _adapt_setup_blueprint(canonical_blueprint)

        set_names = [
            SetReply(
                name="Hallway Threshold",
                sections=["Intro", "Verse 1"],
                description="narrow concrete hallway lit by single amber doorway",
                movement="slow measured dolly forward",
            ),
            SetReply(
                name="Open Neon Stage",
                sections=["Chorus 1"],
                description="wide wet slate stage bathed in cobalt rim light",
                movement="sweeping arc around singer",
            ),
            SetReply(
                name="Mirrored Rooftop",
                sections=["Verse 2"],
                description="glass rooftop reflecting distant city towers",
                movement="lateral tracking shot",
            ),
            SetReply(
                name="Shadow Void",
                sections=["Bridge"],
                description="stripped black space with single overhead shaft",
                movement="weightless floating glide",
            ),
            SetReply(
                name="Shattered Atrium",
                sections=["Final Chorus", "Outro"],
                description="vast skylight atrium flooded with cobalt and amber haze",
                movement="kinetic push resolving on stillness",
            ),
        ]

        payload: dict[str, Any] = {
            "interpretation": {
                "meaning": (
                    "An intimate confession set inside an impersonal nocturnal architecture."
                ),
                "tone": "tense, hypnotic, bittersweet",
                "music_feel": "Controlled restraint snapping into heavy sub-bass surges.",
                "visual_motifs": [self.napkin_motif, "cobalt-amber prism split"],
                "literal_traps": self.literal_traps,
                "lyric_music_friction": self.lyric_music_friction,
                "anchor_lines": self.anchor_lines,
                "napkin_motif": self.napkin_motif,
                "section_beats": section_beats,
            },
            "appearance": "Performer with sharp cheekbones and silver collarbone scar.",
            "style": "Anamorphic 35mm cinema, high contrast, controlled specular highlights.",
            "palette": ", ".join(self.dominant_hues[:3]),
            "lighting": "Cobalt key with warm amber practical doorway backlight.",
            "negative_prompt": "blurry, watermark, flat lighting",
            "concept": "Five escalating architectural thresholds culminating in a rooftop break.",
            "settings": set_names,
            "dominant_hues": self.dominant_hues,
            "camera_physics": self.camera_physics,
            "deliberate_subversion": self.deliberate_subversion,
            "setup_blueprint": blueprint,
            "escalation_anchor_sec": self.escalation_anchor_sec,
            "rules": [
                "Keep eyes visible on anchor lines.",
                "Honor the two-hue Mute Test restraint.",
            ],
        }
        return BibleReply.model_validate(payload)

    def _build_shot_batch_reply(self, prompt_text: str, *, system_text: str = "") -> ShotBatchReply:
        shots: list[ShotCreative] = []
        set_by_section = {
            "Intro": ("Hallway Threshold", "A"),
            "Verse 1": ("Hallway Threshold", "A"),
            "Chorus 1": ("Open Neon Stage", "B"),
            "Verse 2": ("Mirrored Rooftop", "C"),
            "Bridge": ("Shadow Void", "D"),
            "Final Chorus": ("Shattered Atrium", "E"),
            "Outro": ("Shattered Atrium", "E"),
        }
        progression_by_section: dict[str, tuple[Framing, ...]] = {
            "Intro": (Framing.WIDE, Framing.MEDIUM),
            "Verse 1": (
                Framing.WIDE,
                Framing.MEDIUM,
                Framing.MEDIUM_CLOSE,
                Framing.CLOSE_UP,
            ),
            "Chorus 1": (Framing.WIDE, Framing.MEDIUM_CLOSE, Framing.CLOSE_UP),
            "Verse 2": (Framing.MEDIUM, Framing.MEDIUM_CLOSE, Framing.CLOSE_UP),
            "Bridge": (Framing.MEDIUM_CLOSE, Framing.CLOSE_UP),
            "Final Chorus": (Framing.WIDE, Framing.MEDIUM, Framing.CLOSE_UP),
            "Outro": (Framing.WIDE, Framing.CLOSE_UP),
        }
        has_scale_progression_prompt = bool(
            re.search(
                r"(?:shot[\s_-]*scale[\s_-]*progression|scale[\s_-]*progression|"
                r"framing[\s_-]*progression)",
                f"{system_text}\n{prompt_text}",
                re.IGNORECASE,
            )
            or re.search(
                r"(?:(?:shot[\s_-]*scale|scale|framing)\s*:|"
                r"(?:wide|medium|medium_close)\s*(?:->|→)\s*(?:medium|medium_close|close_up)|"
                r"(?:wide|medium),\s*(?:medium|medium_close),\s*(?:medium_close|close_up))",
                prompt_text,
                re.IGNORECASE,
            )
        )
        parsed: list[tuple[str, str, ShotType, str]] = []
        batch_sec_totals: dict[str, int] = {}
        for line in prompt_text.splitlines():
            m_id = re.search(r"- id=(s\d+)", line)
            if not m_id:
                continue
            shot_id = m_id.group(1)
            m_sec = re.search(r"section='([^']*)'", line)
            sec = m_sec.group(1) if m_sec else "Verse 1"
            m_type = re.search(r"type=(lipsync|performance|broll)", line)
            shot_type = ShotType(m_type.group(1)) if m_type else ShotType.BROLL
            m_lyr = re.search(r"lyrics='([^']*)'", line)
            lyr = m_lyr.group(1) if m_lyr else ""
            parsed.append((shot_id, sec, shot_type, lyr))
            batch_sec_totals[sec] = batch_sec_totals.get(sec, 0) + 1

        batch_sec_pos: dict[str, int] = {}
        for shot_id, sec, shot_type, lyr in parsed:
            pos_in_batch = batch_sec_pos.get(sec, 0)
            batch_sec_pos[sec] = pos_in_batch + 1
            total_in_batch = batch_sec_totals[sec]
            prior_seen = self._section_seen_counts.get(sec, 0)

            set_name, setup_code = set_by_section.get(sec, ("Hallway Threshold", "A"))
            if self.early_burn_45s:
                setup_code = "E"
            if self.flatten_framing_in_reply:
                if has_scale_progression_prompt:
                    prog = progression_by_section.get(sec, (Framing.WIDE, Framing.CLOSE_UP))
                    if prior_seen == 0:
                        idx = (
                            0
                            if total_in_batch <= 1
                            else round(pos_in_batch * (len(prog) - 1) / (total_in_batch - 1))
                        )
                    elif total_in_batch <= 1:
                        idx = len(prog) - 1
                    else:
                        idx = 1 + round(pos_in_batch * max(0, len(prog) - 2) / (total_in_batch - 1))
                    framing = prog[min(len(prog) - 1, idx)]
                else:
                    framing = Framing.CLOSE_UP
            else:
                framing = (
                    Framing.CLOSE_UP
                    if shot_type is ShotType.LIPSYNC and "Chorus" not in sec
                    else Framing.WIDE
                )
            matched_anchor = (
                next((a for a in self.anchor_lines if a.lower() in lyr.lower()), "")
                if self.tag_anchor_lines_in_reply
                else ""
            )
            motif_desc = (
                "narrow empty doorway backlit by sodium amber"
                if shot_type is ShotType.BROLL
                else f"{self.napkin_motif}, cobalt and amber silhouette"
            )
            still = f"{set_name}, {motif_desc}, cobalt and amber frame {shot_id}"
            if matched_anchor:
                still += ", direct lens eye contact hero frame"
            if self.emit_literal_trap_in_shot and self.literal_traps:
                trap_hit = next(
                    (tr for tr in self.literal_traps if tr.lower() in lyr.lower()),
                    self.literal_traps[0] if sec == "Verse 2" else "",
                )
                if trap_hit:
                    still += f", {trap_hit}"
            motion = "Smooth camera glide holding unbroken eyeline"
            allow_cuts = bool(self.ignore_locks_in_reply)
            shots.append(
                ShotCreative.model_validate(
                    {
                        "id": shot_id,
                        "type": shot_type,
                        "framing": framing,
                        "setting": set_name,
                        "still_prompt": still,
                        "motion_prompt": motion,
                        "allow_cuts": allow_cuts,
                        "anchor_line": matched_anchor,
                        "visual_setup": setup_code,
                    }
                )
            )
        for sec, count in batch_sec_totals.items():
            self._section_seen_counts[sec] = self._section_seen_counts.get(sec, 0) + count
        return ShotBatchReply(shots=shots)


def _make_structured_analysis(
    *,
    duration: float = 120.0,
    bpm: float = 120.0,
    with_lyrics: bool = True,
    fatigue_severity: float = 0.84,
    fatigue_span: tuple[float, float] = (66.0, 86.0),
    include_cut_features: bool = True,
    include_doc1_doc2_audio: bool = True,
) -> Analysis:
    (
        BlindGutProfile,
        EmotionalGravityAnchor,
        FatigueZone,
        PhysicalTemperature,
        StemAutopsyEvent,
        StemAutopsyReport,
    ) = _import_doc1_models()

    beats, bars = _beats_grid(duration, bpm)
    bar_intensity = [0.35 if b < 40.0 else (0.85 if b < 64.0 else 0.72) for b in bars]
    lyric_lines: list[LyricLine] = []
    vocal_windows: list[TimeSpan] = []

    if with_lyrics and duration >= 90.0:
        sections = [
            ("Intro", 0.0, 16.0, "static hum through glass"),
            ("Verse 1", 16.0, 40.0, "Hold the static until the glass gives way"),
            ("Chorus 1", 40.0, 64.0, "We count the seconds in neon shadow"),
            ("Verse 2", 64.0, 88.0, "driving through the rain without headlights"),
            ("Bridge", 88.0, 104.0, "Nobody answers when the siren fades"),
            ("Final Chorus", 104.0, duration, "Hold the static until the glass gives way"),
        ]
        for sec, s0, s1, txt in sections:
            if sec != "Intro":
                vocal_windows.append(TimeSpan(start=s0, end=min(duration, s1)))
                lyric_lines.append(
                    LyricLine(
                        text=txt,
                        section=sec,
                        start=s0,
                        end=min(duration, s1),
                        timing_source="aligned",
                    )
                )
    elif with_lyrics:
        vocal_windows = [TimeSpan(start=4.0, end=max(6.0, duration - 4.0))]
        lyric_lines = [
            LyricLine(
                text="Hold the static until the glass gives way",
                section="Verse 1",
                start=4.0,
                end=max(6.0, duration - 4.0),
                timing_source="aligned",
            )
        ]

    cut_features = None
    if include_cut_features:
        slopes = [0.0] + [bar_intensity[i] - bar_intensity[i - 1] for i in range(1, len(bars))]
        cut_features = CutFeatures(
            bar_energy=bar_intensity,
            bar_energy_slope=slopes,
            bar_onset_density=[0.4 for _ in bars],
            beat_strength=[0.8 for _ in beats],
            beat_snare=[0.5 for _ in beats],
            novelty_boundaries=[16.0, 40.0, 64.0, 88.0, 104.0] if duration >= 105.0 else [4.0],
            drum_mutes=[TimeSpan(start=90.0, end=94.0)] if duration >= 96.0 else [],
            bass_entries=[40.0, 104.0] if duration >= 106.0 else [8.0],
            chord_changes=[42.0, 92.0] if duration >= 96.0 else [10.0],
            build_spans=[TimeSpan(start=36.0, end=40.0)] if duration >= 42.0 else [],
        )

    blind_gut = None
    stem_autopsy = None
    if include_doc1_doc2_audio:
        fz_s, fz_e = fatigue_span
        fz_list = (
            [
                FatigueZone(
                    start_sec=fz_s,
                    end_sec=min(duration, fz_e),
                    severity=fatigue_severity,
                    cause="high_ssm_repetition_low_spectral_flux",
                    director_flag="requires_visual_escalation_or_perspective_flip",
                )
            ]
            if fz_e <= duration
            else []
        )
        blind_gut = BlindGutProfile(
            pass_type="unimodal_blind_gut_pass",
            duration_sec=duration,
            physical_temperature=PhysicalTemperature(
                dsp_profile={
                    "spectral_centroid_hz_mean": 1720.0,
                    "warmth_to_brightness_ratio": 1.35,
                    "psychoacoustic_roughness_asper": 0.22,
                    "psychoacoustic_sharpness_acum": 1.25,
                    "estimated_rt60_sec": 1.4,
                    "stereo_width_mid_side_ratio": 0.72,
                    "integrated_lufs": -10.5,
                    "crest_factor_db": 9.8,
                },
                sensory_coordinates={
                    "temperature_warm_to_cold": -0.35,
                    "space_dry_to_wet": 0.62,
                    "texture_glossy_to_gritty": 0.28,
                    "scale_intimate_to_massive": 0.55,
                },
                clap_semantic_anchors=["nocturnal amber hallway"],
            ),
            emotional_gravity_anchors=[
                EmotionalGravityAnchor(
                    timestamp_sec=min(duration - 1.0, 48.0),
                    prominence_z=2.8,
                    primary_drivers=["loudness_surge", "register_expansion"],
                    role="primary_spine",
                )
            ],
            fatigue_zones=fz_list,
        )

        fps = 24
        frames = 2
        events: list[Any] = []
        if duration >= 98.0:
            events = [
                StemAutopsyEvent(
                    event_id="evt_001",
                    stem="vocals",
                    type="vocal_breath_intake",
                    audio_start_sec=15.80,
                    audio_end_sec=16.05,
                    visual_trigger_sec=round(15.80 - frames / fps, 4),
                    bar_beat="8.4.3",
                    confidence=0.91,
                    priority="high",
                    metrics={"hnr_db": 1.9},
                    director_cue="push_tight_closeup",
                    layer="performance_and_framing",
                    editorial_lock=False,
                    fatigue_override=False,
                ),
                StemAutopsyEvent(
                    event_id="evt_002",
                    stem="bass",
                    type="sub_bass_impact",
                    audio_start_sec=40.00,
                    audio_end_sec=48.00,
                    visual_trigger_sec=round(40.00 - frames / fps, 4),
                    bar_beat="21.1.1",
                    confidence=0.95,
                    priority="critical",
                    metrics={"sub_20_60hz_delta_db": 15.8},
                    director_cue="low_angle_wide_lens_dolly_push",
                    layer="camera_weight_and_lens",
                    editorial_lock=False,
                    fatigue_override=False,
                ),
                StemAutopsyEvent(
                    event_id="evt_003",
                    stem="harmony_fx",
                    type="harmonic_ostinato_entry",
                    audio_start_sec=66.00,
                    audio_end_sec=82.00,
                    visual_trigger_sec=66.00,
                    bar_beat="34.1.1",
                    confidence=0.88,
                    priority="medium",
                    metrics={"grid_autocorr": 0.87},
                    director_cue="internal_frame_motion_or_light_flicker",
                    layer="lighting_and_atmosphere",
                    editorial_lock=False,
                    fatigue_override=fatigue_severity > 0.70,
                ),
                StemAutopsyEvent(
                    event_id="evt_004",
                    stem="drums",
                    type="drum_dropout_void",
                    audio_start_sec=90.00,
                    audio_end_sec=94.00,
                    visual_trigger_sec=round(90.00 - frames / fps, 4),
                    bar_beat="46.1.1",
                    confidence=0.94,
                    priority="critical",
                    metrics={"rms_drop_db": 36.0},
                    director_cue="suppress_cuts_enforce_camera_glide",
                    layer="edit_cadence",
                    editorial_lock=True,
                    fatigue_override=False,
                ),
                StemAutopsyEvent(
                    event_id="evt_005",
                    stem="vocals",
                    type="vocal_vulnerability_peak",
                    audio_start_sec=92.00,
                    audio_end_sec=96.00,
                    visual_trigger_sec=round(92.00 - frames / fps, 4),
                    bar_beat="47.1.1",
                    confidence=0.92,
                    priority="critical",
                    metrics={"vibrato_cents": 62.0},
                    director_cue="lock_unbroken_eyeline",
                    layer="performance_and_framing",
                    editorial_lock=True,
                    fatigue_override=False,
                ),
                StemAutopsyEvent(
                    event_id="evt_006",
                    stem="harmony_fx",
                    type="harmonic_pivot_cue",
                    audio_start_sec=92.00,
                    audio_end_sec=95.00,
                    visual_trigger_sec=round(92.00 - frames / fps, 4),
                    bar_beat="47.1.1",
                    confidence=0.89,
                    priority="high",
                    metrics={"tonnetz_distance": 0.92},
                    director_cue="color_temperature_or_lighting_setup_shift",
                    layer="lighting_and_atmosphere",
                    editorial_lock=False,
                    fatigue_override=False,
                ),
            ]
        stem_autopsy = StemAutopsyReport(
            track_id="e2e_synthetic",
            bpm=bpm,
            target_fps=fps,
            pre_beat_anticipation_frames=frames,
            stem_routing_summary=dict(EXPECTED_STEM_LAYERS),
            events=events,
            fatigue_override_zones=[z for z in fz_list if z.severity > 0.70],
        )

    return Analysis(
        duration=duration,
        tempo_bpm=bpm,
        beats=beats,
        bars=bars,
        bar_intensity=bar_intensity,
        vocal_windows=vocal_windows,
        lyric_lines=lyric_lines,
        cues=AudioCues(first_lift=16.0, main_peak=min(duration - 2.0, 40.0), confidence="high"),
        cut_features=cut_features,
        blind_gut=blind_gut,
        stem_autopsy=stem_autopsy,
    )


# ===================================================================== TIER 1: FEATURE COVERAGE


class TestTier1FeatureCoverage:
    """5 deterministic opaque-box cases per feature (#1-#22 = 110 cases)."""

    # ------------------------------------------------------------ F1: Step 1 Stage Isolation

    def test_f1_1_analyze_blind_gut_file_api(self, tmp_path: Path) -> None:
        bg = _import_blind_gut()
        (BlindGutProfile, *_) = _import_step1_models()
        wav = tmp_path / "master.wav"
        sf.write(wav, _synth_warm_dry_stereo(12.0), SR_44K)
        profile = bg.analyze_blind_gut(wav, sr=SR_44K, use_ml=False)
        assert isinstance(profile, BlindGutProfile)
        assert profile.pass_type == "unimodal_blind_gut_pass"
        assert profile.duration_sec == pytest.approx(12.0, abs=0.1)

    def test_f1_2_analyze_blind_gut_array_api(self) -> None:
        bg = _import_blind_gut()
        (BlindGutProfile, *_) = _import_step1_models()
        arr = _synth_cold_wet_rough_stereo(10.0)
        profile = bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False)
        assert isinstance(profile, BlindGutProfile)
        assert profile.duration_sec == pytest.approx(10.0, abs=0.1)
        for val in _as_dict(profile.physical_temperature.dsp_profile).values():
            assert math.isfinite(float(val))

    def test_f1_3_write_blind_gut_profile_roundtrip(self, tmp_path: Path) -> None:
        bg = _import_blind_gut()
        (BlindGutProfile, *_) = _import_step1_models()
        profile = bg.analyze_blind_gut_array(_synth_warm_dry_stereo(10.0), SR_44K, use_ml=False)
        out_path = tmp_path / "blind_gut_profile.json"
        written = bg.write_blind_gut_profile(profile, out_path)
        assert written == out_path
        assert out_path.is_file()
        reloaded = BlindGutProfile.model_validate_json(out_path.read_text(encoding="utf-8"))
        assert reloaded == profile

    def test_f1_4_strict_unimodal_isolation_ignores_lyrics_style_bpm_stems(
        self, tmp_path: Path
    ) -> None:
        (BlindGutProfile, *_) = _import_step1_models()
        shared_mix = _synth_warm_dry_stereo(16.0)
        proj_a = _build_e2e_project(
            tmp_path / "proj_a",
            title="Project Alpha",
            mix_audio=shared_mix,
            stems={
                "vocals": _synth_vocals_stem(16.0, belt_span=(4.0, 12.0)),
                "drums": _synth_drums_stem(16.0, bpm=120.0),
                "bass": _synth_bass_stem(16.0, impact_span=(4.0, 8.0)),
                "harmony_fx": _synth_harmony_stem(16.0),
            },
            lyrics_text="[Verse]\nSunshine in summer\n",
            style_text="Upbeat bright acoustic pop, 140 BPM.",
            bpm=140.0,
            key="G major",
            word_timestamps=[{"word": "Sunshine", "start": 4.0, "end": 6.0}],
        )
        proj_b = _build_e2e_project(
            tmp_path / "proj_b",
            title="Project Beta",
            mix_audio=shared_mix,
            stems={
                "vocals": _synth_vocals_stem(16.0, whisper_span=(2.0, 10.0)),
                "drums": _synth_drums_stem(16.0, bpm=84.0),
                "bass": _synth_bass_stem(16.0, dropout_span=(4.0, 8.0)),
                "harmony_fx": _synth_harmony_stem(16.0, pivot_at=8.0),
            },
            lyrics_text="[Bridge]\nAshes in midnight rain\n",
            style_text="Dark industrial metal, 84 BPM.",
            bpm=84.0,
            key="C# minor",
            word_timestamps=[{"word": "Ashes", "start": 2.0, "end": 5.0}],
        )
        ana_a = analyze_project(proj_a)
        ana_b = analyze_project(proj_b)
        assert ana_a.blind_gut is not None
        assert ana_b.blind_gut is not None
        assert isinstance(ana_a.blind_gut, BlindGutProfile)
        assert ana_a.blind_gut == ana_b.blind_gut
        assert (proj_a.root / "blind_gut_profile.json").is_file()
        assert (proj_b.root / "blind_gut_profile.json").is_file()

    def test_f1_5_two_pass_causal_and_global_ranking(self) -> None:
        bg = _import_blind_gut()
        arr = _synth_early_drop_late_climax(duration_sec=50.0, early_drop_sec=12.0, climax_sec=36.0)
        profile = bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False)
        anchors = profile.emotional_gravity_anchors
        assert len(anchors) >= 1
        assert any(abs(a.timestamp_sec - 36.0) <= 3.0 for a in anchors)
        assert any(abs(a.timestamp_sec - 12.0) <= 3.0 for a in anchors)

    # ------------------------------------------------------------ F2: Spectral Balance

    def test_f2_1_warm_low_mid_signal(self) -> None:
        bg = _import_blind_gut()
        prof = bg.analyze_blind_gut_array(_synth_warm_dry_stereo(10.0), SR_44K, use_ml=False)
        dsp = _as_dict(prof.physical_temperature.dsp_profile)
        assert dsp["warmth_to_brightness_ratio"] > 1.0
        assert dsp["spectral_centroid_hz_mean"] < 1000.0

    def test_f2_2_cold_high_frequency_signal(self) -> None:
        bg = _import_blind_gut()
        arr = _synth_tone_stereo(10.0, [5200.0, 6400.0], amplitude=0.25)
        prof = bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False)
        dsp = _as_dict(prof.physical_temperature.dsp_profile)
        assert dsp["warmth_to_brightness_ratio"] < 1.0
        assert dsp["spectral_centroid_hz_mean"] > 3000.0

    def test_f2_3_monotonic_centroid_and_warmth_ordering(self) -> None:
        bg = _import_blind_gut()
        centroids: list[float] = []
        warmths: list[float] = []
        for freq in (280.0, 1500.0, 5200.0):
            prof = bg.analyze_blind_gut_array(
                _synth_tone_stereo(8.0, [freq], amplitude=0.25), SR_44K, use_ml=False
            )
            dsp = _as_dict(prof.physical_temperature.dsp_profile)
            centroids.append(dsp["spectral_centroid_hz_mean"])
            warmths.append(dsp["warmth_to_brightness_ratio"])
        assert centroids[0] < centroids[1] < centroids[2]
        assert warmths[0] > warmths[2]

    def test_f2_4_evolving_mix_intermediate_centroid(self) -> None:
        bg = _import_blind_gut()
        warm = _synth_tone_stereo(10.0, [260.0], amplitude=0.25)
        bright = _synth_tone_stereo(10.0, [5000.0], amplitude=0.25)
        hybrid = np.concatenate([warm, bright], axis=0)
        p_warm = bg.analyze_blind_gut_array(warm, SR_44K, use_ml=False)
        p_bright = bg.analyze_blind_gut_array(bright, SR_44K, use_ml=False)
        p_hybrid = bg.analyze_blind_gut_array(hybrid, SR_44K, use_ml=False)
        c_w = _as_dict(p_warm.physical_temperature.dsp_profile)["spectral_centroid_hz_mean"]
        c_b = _as_dict(p_bright.physical_temperature.dsp_profile)["spectral_centroid_hz_mean"]
        c_h = _as_dict(p_hybrid.physical_temperature.dsp_profile)["spectral_centroid_hz_mean"]
        assert c_w < c_h < c_b

    def test_f2_5_broadband_mix_all_contracted_dsp_keys_present(self) -> None:
        bg = _import_blind_gut()
        arr = _synth_tone_stereo(10.0, [180.0, 620.0, 2100.0, 5800.0], amplitude=0.25)
        prof = bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False)
        dsp = _as_dict(prof.physical_temperature.dsp_profile)
        for key in DSP_PROFILE_KEYS:
            assert key in dsp
            assert math.isfinite(float(dsp[key]))

    # ------------------------------------------------------------ F3: Psychoacoustic Sound Quality

    def test_f3_1_beating_pair_higher_roughness_than_pure_sine(self) -> None:
        bg = _import_blind_gut()
        pure = _synth_tone_stereo(8.0, [1000.0], amplitude=0.25)
        beating = _synth_tone_stereo(8.0, [1000.0, 1055.0], amplitude=0.25)
        d_pure = _as_dict(
            bg.analyze_blind_gut_array(pure, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        d_beat = _as_dict(
            bg.analyze_blind_gut_array(
                beating, SR_44K, use_ml=False
            ).physical_temperature.dsp_profile
        )
        assert d_beat["psychoacoustic_roughness_asper"] > d_pure["psychoacoustic_roughness_asper"]

    def test_f3_2_high_freq_higher_sharpness_than_low_freq(self) -> None:
        bg = _import_blind_gut()
        low = _synth_tone_stereo(8.0, [250.0], amplitude=0.25)
        high = _synth_tone_stereo(8.0, [6000.0], amplitude=0.25)
        d_low = _as_dict(
            bg.analyze_blind_gut_array(low, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        d_high = _as_dict(
            bg.analyze_blind_gut_array(high, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        assert d_high["psychoacoustic_sharpness_acum"] > d_low["psychoacoustic_sharpness_acum"]

    def test_f3_3_harsh_am_rough_vs_smooth_sine(self) -> None:
        bg = _import_blind_gut()
        smooth = _synth_tone_stereo(8.0, [440.0], amplitude=0.25)
        harsh = _synth_cold_wet_rough_stereo(8.0, rt60_sec=0.3)
        d_smooth = _as_dict(
            bg.analyze_blind_gut_array(
                smooth, SR_44K, use_ml=False
            ).physical_temperature.dsp_profile
        )
        d_harsh = _as_dict(
            bg.analyze_blind_gut_array(harsh, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        assert (
            d_harsh["psychoacoustic_roughness_asper"] > d_smooth["psychoacoustic_roughness_asper"]
        )
        assert d_harsh["psychoacoustic_sharpness_acum"] > d_smooth["psychoacoustic_sharpness_acum"]

    def test_f3_4_psychoacoustic_determinism(self) -> None:
        bg = _import_blind_gut()
        arr = _synth_cold_wet_rough_stereo(8.0)
        d1 = _as_dict(
            bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        d2 = _as_dict(
            bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        assert d1["psychoacoustic_roughness_asper"] == d2["psychoacoustic_roughness_asper"]
        assert d1["psychoacoustic_sharpness_acum"] == d2["psychoacoustic_sharpness_acum"]

    @pytest.mark.parametrize("amp", [0.5, 0.125, 0.03125])
    def test_f3_5_non_negative_finite_across_levels(self, amp: float) -> None:
        bg = _import_blind_gut()
        arr = _synth_tone_stereo(6.0, [1200.0, 1260.0], amplitude=amp)
        dsp = _as_dict(
            bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        assert dsp["psychoacoustic_roughness_asper"] >= 0.0
        assert dsp["psychoacoustic_sharpness_acum"] >= 0.0

    # ------------------------------------------------------------ F4: Dynamic Density

    def test_f4_1_lufs_six_db_gain_step(self) -> None:
        bg = _import_blind_gut()
        loud = _synth_tone_stereo(8.0, [440.0, 880.0], amplitude=0.50)
        quiet = loud * 0.5
        d_loud = _as_dict(
            bg.analyze_blind_gut_array(loud, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        d_quiet = _as_dict(
            bg.analyze_blind_gut_array(quiet, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        assert (d_loud["integrated_lufs"] - d_quiet["integrated_lufs"]) == pytest.approx(
            6.02, abs=0.8
        )

    def test_f4_2_crest_factor_impulsive_vs_compressed(self) -> None:
        bg = _import_blind_gut()
        impulsive = _synth_impulse_reverb(10.0, wet=False)
        t = _time_axis(10.0, SR_44K)
        brickwalled = _to_stereo(0.4 * np.sign(np.sin(2.0 * np.pi * 220.0 * t)))
        d_imp = _as_dict(
            bg.analyze_blind_gut_array(
                impulsive, SR_44K, use_ml=False
            ).physical_temperature.dsp_profile
        )
        d_sq = _as_dict(
            bg.analyze_blind_gut_array(
                brickwalled, SR_44K, use_ml=False
            ).physical_temperature.dsp_profile
        )
        assert d_imp["crest_factor_db"] > d_sq["crest_factor_db"] + 6.0

    def test_f4_3_integrated_lufs_near_full_scale_bounds(self) -> None:
        bg = _import_blind_gut()
        arr = _synth_tone_stereo(8.0, [1000.0], amplitude=0.89)
        dsp = _as_dict(
            bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        assert -7.0 <= dsp["integrated_lufs"] <= 0.0

    def test_f4_4_dynamic_contrast_beats_flat_pad(self) -> None:
        bg = _import_blind_gut()
        t = _time_axis(10.0, SR_44K)
        flat = _to_stereo(0.25 * np.sin(2.0 * np.pi * 330.0 * t))
        spiky = _to_stereo(0.05 * np.sin(2.0 * np.pi * 330.0 * t))
        spiky[int(4.0 * SR_44K) : int(4.4 * SR_44K)] *= 16.0
        d_flat = _as_dict(
            bg.analyze_blind_gut_array(flat, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        d_spiky = _as_dict(
            bg.analyze_blind_gut_array(spiky, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        assert d_spiky["crest_factor_db"] > d_flat["crest_factor_db"]

    def test_f4_5_lufs_consistency_44k_vs_48k(self) -> None:
        bg = _import_blind_gut()
        l_44 = _as_dict(
            bg.analyze_blind_gut_array(
                _synth_tone_stereo(8.0, [440.0], amplitude=0.35, sr=44100), 44100, use_ml=False
            ).physical_temperature.dsp_profile
        )["integrated_lufs"]
        l_48 = _as_dict(
            bg.analyze_blind_gut_array(
                _synth_tone_stereo(8.0, [440.0], amplitude=0.35, sr=48000), 48000, use_ml=False
            ).physical_temperature.dsp_profile
        )["integrated_lufs"]
        assert l_44 == pytest.approx(l_48, abs=0.6)

    # ------------------------------------------------------------ F5: Spatial & Room Envelope

    def test_f5_1_wet_reverb_higher_rt60_than_dry(self) -> None:
        bg = _import_blind_gut()
        dry = _synth_impulse_reverb(12.0, wet=False)
        wet = _synth_impulse_reverb(12.0, rt60_sec=1.8, wet=True)
        d_dry = _as_dict(
            bg.analyze_blind_gut_array(dry, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        d_wet = _as_dict(
            bg.analyze_blind_gut_array(wet, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        assert d_wet["estimated_rt60_sec"] > d_dry["estimated_rt60_sec"]

    def test_f5_2_rt60_increases_with_decay_tail(self) -> None:
        bg = _import_blind_gut()
        rt_short = _as_dict(
            bg.analyze_blind_gut_array(
                _synth_impulse_reverb(12.0, rt60_sec=0.2, wet=True), SR_44K, use_ml=False
            ).physical_temperature.dsp_profile
        )["estimated_rt60_sec"]
        rt_long = _as_dict(
            bg.analyze_blind_gut_array(
                _synth_impulse_reverb(12.0, rt60_sec=2.4, wet=True), SR_44K, use_ml=False
            ).physical_temperature.dsp_profile
        )["estimated_rt60_sec"]
        assert rt_long > rt_short

    def test_f5_3_wide_stereo_higher_ms_ratio_than_center(self) -> None:
        bg = _import_blind_gut()
        center = _synth_tone_stereo(8.0, [330.0], wide=False)
        wide = _synth_tone_stereo(8.0, [330.0], wide=True)
        d_c = _as_dict(
            bg.analyze_blind_gut_array(
                center, SR_44K, use_ml=False
            ).physical_temperature.dsp_profile
        )
        d_w = _as_dict(
            bg.analyze_blind_gut_array(wide, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        assert d_w["stereo_width_mid_side_ratio"] > d_c["stereo_width_mid_side_ratio"]

    def test_f5_4_hard_panned_stereo_valid_positive_width(self) -> None:
        bg = _import_blind_gut()
        t = _time_axis(8.0, SR_44K)
        hard_l = np.column_stack([0.3 * np.sin(2.0 * np.pi * 300.0 * t), np.zeros_like(t)]).astype(
            np.float32
        )
        dsp = _as_dict(
            bg.analyze_blind_gut_array(
                hard_l, SR_44K, use_ml=False
            ).physical_temperature.dsp_profile
        )
        assert dsp["stereo_width_mid_side_ratio"] > 0.0
        assert math.isfinite(dsp["estimated_rt60_sec"])

    def test_f5_5_quadrature_wide_pad_elevated_width(self) -> None:
        bg = _import_blind_gut()
        t = _time_axis(8.0, SR_44K)
        quad = np.column_stack(
            [0.25 * np.sin(2.0 * np.pi * 240.0 * t), 0.25 * np.cos(2.0 * np.pi * 240.0 * t)]
        ).astype(np.float32)
        dsp = _as_dict(
            bg.analyze_blind_gut_array(quad, SR_44K, use_ml=False).physical_temperature.dsp_profile
        )
        assert dsp["stereo_width_mid_side_ratio"] > 0.3

    # ------------------------------------------------------------ F6: Sensory Coordinates & CLAP

    def test_f6_1_warm_dry_vs_cold_wet_axes_contrast(self) -> None:
        bg = _import_blind_gut()
        warm = _as_dict(
            bg.analyze_blind_gut_array(
                _synth_warm_dry_stereo(12.0), SR_44K, use_ml=False
            ).physical_temperature.sensory_coordinates
        )
        cold = _as_dict(
            bg.analyze_blind_gut_array(
                _synth_cold_wet_rough_stereo(12.0, rt60_sec=2.0), SR_44K, use_ml=False
            ).physical_temperature.sensory_coordinates
        )
        assert cold["temperature_warm_to_cold"] > warm["temperature_warm_to_cold"]
        assert cold["space_dry_to_wet"] > warm["space_dry_to_wet"]

    def test_f6_2_bipolar_range_bounds_clamped(self) -> None:
        bg = _import_blind_gut()
        for arr in (_synth_warm_dry_stereo(8.0), _synth_cold_wet_rough_stereo(8.0)):
            coords = _as_dict(
                bg.analyze_blind_gut_array(
                    arr, SR_44K, use_ml=False
                ).physical_temperature.sensory_coordinates
            )
            for key in SENSORY_COORD_KEYS:
                assert key in coords
                assert -1.0 <= coords[key] <= 1.0

    def test_f6_3_texture_axis_glossy_vs_gritty(self) -> None:
        bg = _import_blind_gut()
        smooth = _as_dict(
            bg.analyze_blind_gut_array(
                _synth_tone_stereo(8.0, [440.0], amplitude=0.25), SR_44K, use_ml=False
            ).physical_temperature.sensory_coordinates
        )
        gritty = _as_dict(
            bg.analyze_blind_gut_array(
                _synth_cold_wet_rough_stereo(8.0, rt60_sec=0.3), SR_44K, use_ml=False
            ).physical_temperature.sensory_coordinates
        )
        assert gritty["texture_glossy_to_gritty"] > smooth["texture_glossy_to_gritty"]

    def test_f6_4_scale_axis_intimate_vs_massive(self) -> None:
        bg = _import_blind_gut()
        intimate = _as_dict(
            bg.analyze_blind_gut_array(
                _synth_tone_stereo(8.0, [260.0], amplitude=0.04, wide=False), SR_44K, use_ml=False
            ).physical_temperature.sensory_coordinates
        )
        massive = _as_dict(
            bg.analyze_blind_gut_array(
                _synth_tone_stereo(8.0, [45.0, 220.0, 1200.0, 7500.0], amplitude=0.65, wide=True),
                SR_44K,
                use_ml=False,
            ).physical_temperature.sensory_coordinates
        )
        assert massive["scale_intimate_to_massive"] > intimate["scale_intimate_to_massive"]

    def test_f6_5_offline_use_ml_false_clap_list_type(self) -> None:
        bg = _import_blind_gut()
        p1 = bg.analyze_blind_gut_array(_synth_warm_dry_stereo(8.0), SR_44K, use_ml=False)
        p2 = bg.analyze_blind_gut_array(_synth_warm_dry_stereo(8.0), SR_44K, use_ml=False)
        anchors = p1.physical_temperature.clap_semantic_anchors
        assert isinstance(anchors, list)
        assert all(isinstance(a, str) for a in anchors)
        assert (
            p1.physical_temperature.sensory_coordinates
            == p2.physical_temperature.sensory_coordinates
        )

    # ------------------------------------------------------------ F7: Emotional Center of Gravity

    def test_f7_1_primary_spine_spike_detected(self) -> None:
        bg = _import_blind_gut()
        arr = _synth_early_drop_late_climax(duration_sec=32.0, early_drop_sec=16.0, climax_sec=28.0)
        prof = bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False)
        anchors = prof.emotional_gravity_anchors
        assert 1 <= len(anchors) <= 3
        assert any(a.role == "primary_spine" for a in anchors)

    def test_f7_2_top_3_cap_and_minimum_separation(self) -> None:
        bg = _import_blind_gut()
        t = _time_axis(55.0, SR_44K)
        sig = 0.04 * np.sin(2.0 * np.pi * 220.0 * t)
        for sec in (8.0, 13.0, 18.0, 23.0, 35.0, 46.0):
            i0 = int(sec * SR_44K)
            i1 = int((sec + 1.5) * SR_44K)
            sig[i0:i1] += 0.35 * np.sin(2.0 * np.pi * 4500.0 * t[i0:i1])
        prof = bg.analyze_blind_gut_array(_to_stereo(sig), SR_44K, use_ml=False)
        salience_peaks = [a for a in prof.emotional_gravity_anchors if a.role != "tension_void"]
        assert 1 <= len(salience_peaks) <= 3
        times = sorted(a.timestamp_sec for a in salience_peaks)
        for idx in range(1, len(times)):
            assert times[idx] - times[idx - 1] >= 7.5

    def test_f7_3_spectral_flux_and_harmonic_pivot_peak(self) -> None:
        bg = _import_blind_gut()
        t = _time_axis(30.0, SR_44K)
        sig = np.where(
            t < 15.0,
            0.22 * np.sin(2.0 * np.pi * 261.63 * t),
            0.22 * (np.sin(2.0 * np.pi * 369.99 * t) + 0.6 * np.sin(2.0 * np.pi * 7400.0 * t)),
        )
        prof = bg.analyze_blind_gut_array(_to_stereo(sig), SR_44K, use_ml=False)
        assert any(abs(a.timestamp_sec - 15.0) <= 2.5 for a in prof.emotional_gravity_anchors)

    def test_f7_4_tension_void_detected(self) -> None:
        bg = _import_blind_gut()
        arr = _synth_tension_void(duration_sec=36.0, void_start=18.0, void_end=20.0)
        prof = bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False)
        voids = [a for a in prof.emotional_gravity_anchors if a.role == "tension_void"]
        assert len(voids) >= 1
        assert any(abs(v.timestamp_sec - 18.5) <= 3.0 for v in voids)

    def test_f7_5_anchor_drivers_and_positive_prominence(self) -> None:
        bg = _import_blind_gut()
        arr = _synth_early_drop_late_climax(duration_sec=32.0, early_drop_sec=14.0, climax_sec=26.0)
        prof = bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False)
        assert prof.emotional_gravity_anchors
        for anchor in prof.emotional_gravity_anchors:
            assert math.isfinite(anchor.prominence_z) and anchor.prominence_z > 0.0
            assert isinstance(anchor.primary_drivers, list) and len(anchor.primary_drivers) >= 1

    # ------------------------------------------------------------ F8: SSM Fatigue Zones

    def test_f8_1_static_loop_detected_as_fatigue_zone(self) -> None:
        bg = _import_blind_gut()
        arr = _synth_fatigue_loop(duration_sec=48.0, loop_start=10.0, loop_end=34.0)
        prof = bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False)
        assert len(prof.fatigue_zones) >= 1
        assert any(z.end_sec > 12.0 and z.start_sec < 34.0 for z in prof.fatigue_zones)
        assert all(z.cause and z.director_flag for z in prof.fatigue_zones)

    def test_f8_2_high_novelty_track_low_or_no_severe_fatigue(self) -> None:
        bg = _import_blind_gut()
        t = _time_axis(40.0, SR_44K)
        sig_l = np.zeros_like(t)
        sig_r = np.zeros_like(t)
        rng = np.random.default_rng(82)
        for idx in range(10):
            s0, s1 = int(idx * 4.0 * SR_44K), int((idx + 1) * 4.0 * SR_44K)
            f1 = 180.0 + idx * 140.0
            f2 = 420.0 + ((idx * 3) % 7) * 310.0
            tt = t[s0:s1]
            amp = 0.12 + 0.08 * (idx % 3)
            sig_l[s0:s1] = amp * np.sin(2.0 * np.pi * f1 * tt) + 0.04 * rng.standard_normal(s1 - s0)
            sig_r[s0:s1] = amp * np.cos(2.0 * np.pi * f2 * tt)
        prof = bg.analyze_blind_gut_array(
            np.column_stack([sig_l, sig_r]).astype(np.float32), SR_44K, use_ml=False
        )
        assert all(z.severity <= 0.70 for z in prof.fatigue_zones)

    def test_f8_3_post_60s_weighting_higher_or_equal_severity(self) -> None:
        bg = _import_blind_gut()
        early = _synth_fatigue_loop(duration_sec=92.0, loop_start=12.0, loop_end=32.0)
        late = _synth_fatigue_loop(duration_sec=92.0, loop_start=66.0, loop_end=86.0)
        p_early = bg.analyze_blind_gut_array(early, SR_44K, use_ml=False)
        p_late = bg.analyze_blind_gut_array(late, SR_44K, use_ml=False)
        max_early = max((z.severity for z in p_early.fatigue_zones), default=0.0)
        max_late = max((z.severity for z in p_late.fatigue_zones), default=0.0)
        assert max_late >= max_early
        assert max_late > 0.0

    def test_f8_4_novelty_spike_resets_fatigue_accumulator(self) -> None:
        bg = _import_blind_gut()
        continuous = _synth_fatigue_loop(duration_sec=44.0, loop_start=8.0, loop_end=34.0)
        broken = continuous.copy()
        # Insert strong mid-loop novelty burst at 20.0-22.0s.
        i0, i1 = int(20.0 * SR_44K), int(22.0 * SR_44K)
        bt = _time_axis(2.0, SR_44K)
        broken[i0:i1, 0] = 0.65 * np.sin(2.0 * np.pi * 3200.0 * bt)
        broken[i0:i1, 1] = -0.65 * np.cos(2.0 * np.pi * 4800.0 * bt)
        p_cont = bg.analyze_blind_gut_array(continuous, SR_44K, use_ml=False)
        p_brok = bg.analyze_blind_gut_array(broken, SR_44K, use_ml=False)
        max_cont = max((z.severity for z in p_cont.fatigue_zones), default=0.0)
        max_brok = max((z.severity for z in p_brok.fatigue_zones), default=0.0)
        assert max_cont > 0.0
        assert max_cont >= max_brok

    def test_f8_5_fatigue_zone_bounds_invariant(self) -> None:
        bg = _import_blind_gut()
        arr = _synth_fatigue_loop(duration_sec=44.0, loop_start=8.0, loop_end=32.0)
        prof = bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False)
        for z in prof.fatigue_zones:
            assert 0.0 <= z.start_sec < z.end_sec <= prof.duration_sec + 0.1
            assert 0.0 <= z.severity <= 1.0

    # ------------------------------------------------------------ F9: Step 5 Pre-Proc & Gating

    def test_f9_1_aligned_four_stem_ingestion(self) -> None:
        sa = _import_stem_autopsy()
        (_evt, StemAutopsyReport) = _import_step5_models()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, breath_at=6.0),
            "drums": _synth_drums_stem(dur, bpm=120.0),
            "bass": _synth_bass_stem(dur, impact_span=(8.0, 12.0)),
            "harmony_fx": _synth_harmony_stem(dur),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        assert isinstance(rep, StemAutopsyReport)
        assert rep.stem_routing_summary == EXPECTED_STEM_LAYERS

    def test_f9_2_resamples_48k_stems_without_timing_drift(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        sr_48 = 48000
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, sr=sr_48),
            "drums": _synth_drums_stem(dur, bpm=120.0, sr=sr_48),
            "bass": _synth_bass_stem(dur, impact_span=(8.0, 12.0), sr=sr_48),
            "harmony_fx": _synth_harmony_stem(dur, sr=sr_48),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=sr_48, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        impacts = [e for e in rep.events if e.type == "sub_bass_impact"]
        assert impacts
        assert any(abs(e.audio_start_sec - 8.0) <= 0.35 for e in impacts)

    def test_f9_3_normalizes_mismatched_stem_lengths(self) -> None:
        sa = _import_stem_autopsy()
        (_evt, StemAutopsyReport) = _import_step5_models()
        beats, downbeats = _beats_grid(16.0, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(15.2),
            "drums": _synth_drums_stem(16.0, bpm=120.0),
            "bass": _synth_bass_stem(16.4, impact_span=(8.0, 12.0)),
            "harmony_fx": _synth_harmony_stem(15.8),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        assert isinstance(rep, StemAutopsyReport)
        assert len(rep.events) > 0
        assert any(e.type == "sub_bass_impact" for e in rep.events)

    def test_f9_4_fallback_separation_from_master_audio_only(self) -> None:
        sa = _import_stem_autopsy()
        (_evt, StemAutopsyReport) = _import_step5_models()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        mix = (
            _synth_drums_stem(dur, bpm=120.0, dropout_spans=[(10.0, 12.0)])
            + _synth_bass_stem(dur, impact_span=(8.0, 12.0))
            + _synth_harmony_stem(dur)
        )
        rep = sa.analyze_stem_autopsy(
            None,
            master_audio=mix,
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            use_ml=False,
        )
        assert isinstance(rep, StemAutopsyReport)
        assert rep.stem_routing_summary == EXPECTED_STEM_LAYERS

    def test_f9_5_noise_gate_blocks_sub_minus_42_dbfs_signals(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        quiet_scale = 10.0 ** (-48.0 / 20.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, breath_at=6.0) * quiet_scale,
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        assert [e for e in rep.events if e.stem == "vocals"] == []

    # ------------------------------------------------------------ F10: Analyzer 1 - Vocals

    def test_f10_1_vocal_breath_intake(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, breath_at=6.0),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        breaths = [e for e in rep.events if e.type == "vocal_breath_intake"]
        assert breaths
        assert breaths[0].director_cue in {"push_tight_closeup", "anticipation_cut_to_performer"}

    def test_f10_2_vocal_delivery_regime_whisper_vs_belt(self) -> None:
        sa = _import_stem_autopsy()
        dur = 18.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, whisper_span=(2.0, 7.0), belt_span=(10.0, 15.0)),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        cues = {e.director_cue for e in rep.events if e.type == "vocal_delivery_regime"}
        assert {"intimate_macro_shallow_dof", "hero_belt_hold_or_slow_pullback"} <= cues
        assert cues <= {"intimate_macro_shallow_dof", "hero_belt_hold_or_slow_pullback"}

    def test_f10_3_vocal_vulnerability_peak_hard_eyeline_lock(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, crack_at=6.0, vibrato_span=(10.0, 13.0)),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        vuln = [e for e in rep.events if e.type == "vocal_vulnerability_peak"]
        assert vuln
        assert vuln[0].director_cue == "lock_unbroken_eyeline"
        assert bool(vuln[0].editorial_lock)

    def test_f10_4_vocal_stereo_stack(self) -> None:
        sa = _import_stem_autopsy()
        dur = 18.0
        beats, downbeats = _beats_grid(dur, 120.0)
        voc = _synth_vocals_stem(dur, belt_span=(1.0, 8.0), stereo_stack_span=(9.0, 16.0))
        stems = {
            "vocals": voc,
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        stacks = [e for e in rep.events if e.type == "vocal_stereo_stack"]
        assert stacks
        assert stacks[0].director_cue in {
            "widen_shot_scale_or_angle_swap",
            "multi_subject_frame_expansion",
        }

    def test_f10_5_vocal_layer_and_bar_beat_format(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, breath_at=6.0, vibrato_span=(10.0, 13.0)),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        vocal_evts = [e for e in rep.events if e.stem == "vocals"]
        assert vocal_evts
        for e in vocal_evts:
            assert e.layer == "performance_and_framing"
            assert e.type in ALL_16_DOC1_CUE_TYPES
            assert isinstance(e.bar_beat, str) and len(e.bar_beat.strip()) >= 1

    # ------------------------------------------------------------ F11: Analyzer 2 - Drums

    def test_f11_1_drum_fill_transition(self) -> None:
        sa = _import_stem_autopsy()
        dur = 20.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": _synth_drums_stem(dur, bpm=120.0, fill_spans=[(15.0, 16.0)]),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        fills = [e for e in rep.events if e.type == "drum_fill_transition"]
        assert fills
        assert fills[0].director_cue in {"bridge_location_swap", "accelerated_cut_burst"}

    def test_f11_2_percussive_swell(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": _synth_drums_stem(dur, bpm=120.0, swell_at=10.0, include_hats=False),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        swells = [e for e in rep.events if e.type == "percussive_swell"]
        assert swells
        assert swells[0].director_cue == "whip_pan_or_match_cut_prep"

    def test_f11_3_drum_dropout_void_with_active_harmony(self) -> None:
        sa = _import_stem_autopsy()
        dur = 22.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": _synth_drums_stem(dur, bpm=120.0, dropout_spans=[(16.0, 18.0)]),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.22),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        drops = [e for e in rep.events if e.type == "drum_dropout_void"]
        assert drops
        assert drops[0].director_cue == "suppress_cuts_enforce_camera_glide"
        assert bool(drops[0].editorial_lock)

    def test_f11_4_three_band_discrimination_no_spurious_swell(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": _synth_drums_stem(dur, bpm=120.0, include_hats=False),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        assert [e for e in rep.events if e.type == "percussive_swell"] == []

    def test_f11_5_drum_layer_routing(self) -> None:
        sa = _import_stem_autopsy()
        dur = 20.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": _synth_drums_stem(
                dur, bpm=120.0, fill_spans=[(11.0, 12.0)], dropout_spans=[(16.0, 18.0)]
            ),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.20),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        drum_evts = [e for e in rep.events if e.stem == "drums"]
        assert drum_evts
        assert all(e.layer == "edit_cadence" for e in drum_evts)

    # ------------------------------------------------------------ F12: Analyzer 3 - Bass

    def test_f12_1_sub_bass_impact(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": _synth_bass_stem(dur, base_amp=0.05, impact_span=(8.0, 12.0)),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        imp = [e for e in rep.events if e.type == "sub_bass_impact"]
        assert imp
        assert imp[0].director_cue == "low_angle_wide_lens_dolly_push"

    def test_f12_2_sub_bass_dropout(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": _synth_bass_stem(dur, base_amp=0.35, dropout_span=(8.0, 12.0)),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        drops = [e for e in rep.events if e.type == "sub_bass_dropout"]
        assert drops
        assert drops[0].director_cue == "elevate_handheld_weightless"

    def test_f12_3_bass_pitch_glide(self) -> None:
        sa = _import_stem_autopsy()
        dur = 14.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": _synth_bass_stem(dur, base_amp=0.28, glide_span=(6.0, 6.45)),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        glides = [e for e in rep.events if e.type == "bass_pitch_glide"]
        assert glides
        assert glides[0].director_cue == "motivated_camera_tilt_or_speed_ramp"

    def test_f12_4_bass_register_shift(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": _synth_bass_stem(dur, base_amp=0.28, octave_jump_at=8.0),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        shifts = [e for e in rep.events if e.type == "bass_register_shift"]
        assert shifts
        assert shifts[0].director_cue in {"kinetic_focal_length_punch", "step_up_tracking_velocity"}

    def test_f12_5_bass_layer_routing(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": _synth_bass_stem(dur, base_amp=0.05, impact_span=(8.0, 12.0)),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        bass_evts = [e for e in rep.events if e.stem == "bass"]
        assert bass_evts
        assert all(e.layer == "camera_weight_and_lens" for e in bass_evts)

    # ------------------------------------------------------------ F13: Analyzer 4 - Harmony/FX

    def test_f13_1_harmonic_riser_sweep(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.05, riser_span=(4.0, 12.0)),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        risers = [e for e in rep.events if e.type == "harmonic_riser_sweep"]
        assert risers
        assert risers[0].director_cue == "lighting_intensity_sweep_haze_surge"

    def test_f13_2_harmonic_ostinato_entry(self) -> None:
        sa = _import_stem_autopsy()
        dur = 18.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.03, ostinato_span=(6.0, 14.0)),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        ost = [e for e in rep.events if e.type == "harmonic_ostinato_entry"]
        assert ost
        assert ost[0].director_cue == "internal_frame_motion_or_light_flicker"

    def test_f13_3_harmonic_pivot_cue(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.22, pivot_at=8.0),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        pivots = [e for e in rep.events if e.type == "harmonic_pivot_cue"]
        assert pivots
        assert pivots[0].director_cue == "color_temperature_or_lighting_setup_shift"

    def test_f13_4_reverb_tail_linger(self) -> None:
        sa = _import_stem_autopsy()
        dur = 14.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.24, tail_at=8.0),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        tails = [e for e in rep.events if e.type == "reverb_tail_linger"]
        assert tails
        assert tails[0].director_cue == "linger_slow_motion_hold"

    def test_f13_5_master_silence_gap(self) -> None:
        sa = _import_stem_autopsy()
        dur = 14.0
        beats, downbeats = _beats_grid(dur, 120.0)
        base = {
            "vocals": _synth_vocals_stem(dur, belt_span=(1.0, 12.0)),
            "drums": _synth_drums_stem(dur, bpm=120.0),
            "bass": _synth_bass_stem(dur, base_amp=0.22),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.18),
        }
        stems = _apply_master_silence_gap(base, 7.0, 7.45)
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        gaps = [e for e in rep.events if e.type == "master_silence_gap"]
        assert gaps
        assert gaps[0].director_cue == "hard_blackout_beat"

    # ------------------------------------------------------------ F14: 4-Layer Arbitration

    def test_f14_1_simultaneous_four_stem_convergence_preserves_all_layers(self) -> None:
        sa = _import_stem_autopsy()
        dur = 20.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, breath_at=9.7),
            "drums": _synth_drums_stem(dur, bpm=120.0, fill_spans=[(9.0, 10.0)]),
            "bass": _synth_bass_stem(dur, base_amp=0.04, impact_span=(10.0, 16.0)),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.05, riser_span=(6.0, 10.0)),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        layers = {e.layer for e in rep.events}
        assert layers == set(EXPECTED_STEM_LAYERS.values())

    def test_f14_2_vocal_vulnerability_hard_lock_preserved(self) -> None:
        sa = _import_stem_autopsy()
        dur = 20.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, crack_at=10.0),
            "drums": _synth_drums_stem(dur, bpm=120.0, fill_spans=[(9.5, 10.5)]),
            "bass": _synth_bass_stem(dur, base_amp=0.18),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.16),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        locks = [e for e in rep.events if bool(e.editorial_lock)]
        assert any(e.type == "vocal_vulnerability_peak" for e in locks)

    def test_f14_3_drum_dropout_hard_lock_preserved_alongside_bass_harmony(self) -> None:
        sa = _import_stem_autopsy()
        dur = 20.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": _synth_drums_stem(dur, bpm=120.0, dropout_spans=[(10.0, 12.0)]),
            "bass": _synth_bass_stem(dur, base_amp=0.05, impact_span=(12.0, 16.0)),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.22, pivot_at=10.0),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        assert any(e.type == "drum_dropout_void" and bool(e.editorial_lock) for e in rep.events)
        assert any(e.layer == "lighting_and_atmosphere" for e in rep.events)

    def test_f14_4_stem_routing_summary_contract(self) -> None:
        sa = _import_stem_autopsy()
        dur = 12.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur),
            "drums": _synth_drums_stem(dur, bpm=120.0),
            "bass": _synth_bass_stem(dur),
            "harmony_fx": _synth_harmony_stem(dur),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        assert rep.stem_routing_summary == EXPECTED_STEM_LAYERS

    def test_f14_5_deterministic_event_ordering(self) -> None:
        sa = _import_stem_autopsy()
        dur = 18.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, breath_at=6.0),
            "drums": _synth_drums_stem(dur, bpm=120.0, fill_spans=[(11.0, 12.0)]),
            "bass": _synth_bass_stem(dur, base_amp=0.05, impact_span=(12.0, 16.0)),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.18, pivot_at=8.0),
        }
        r1 = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        r2 = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        assert r1 == r2
        starts = [e.audio_start_sec for e in r1.events]
        assert starts == sorted(starts)

    # ------------------------------------------------------------ F15: Pre-Beat Anticipation

    def test_f15_1_two_frame_anticipation_at_24fps(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": _synth_bass_stem(dur, base_amp=0.05, impact_span=(8.0, 12.0)),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems,
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            target_fps=24,
            pre_beat_anticipation_frames=2,
            use_ml=False,
        )
        imp = [e for e in rep.events if e.type == "sub_bass_impact"][0]
        expected = max(0.0, imp.audio_start_sec - (2.0 / 24.0))
        assert imp.visual_trigger_sec == pytest.approx(expected, abs=1e-3)

    @pytest.mark.parametrize(("frames", "fps"), [(1, 24), (3, 24), (2, 30)])
    def test_f15_2_parameterized_anticipation_frames_and_fps(self, frames: int, fps: int) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": _synth_bass_stem(dur, base_amp=0.05, impact_span=(8.0, 12.0)),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems,
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            target_fps=fps,
            pre_beat_anticipation_frames=frames,
            use_ml=False,
        )
        assert rep.pre_beat_anticipation_frames == frames
        imp = [e for e in rep.events if e.type == "sub_bass_impact"][0]
        assert imp.visual_trigger_sec == pytest.approx(
            max(0.0, imp.audio_start_sec - (frames / fps)), abs=1e-3
        )

    def test_f15_3_gradual_riser_sweep_starts_on_audio(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.04, riser_span=(4.0, 12.0)),
        }
        rep = sa.analyze_stem_autopsy(
            stems,
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            target_fps=24,
            pre_beat_anticipation_frames=2,
            use_ml=False,
        )
        risers = [e for e in rep.events if e.type == "harmonic_riser_sweep"]
        assert risers
        assert risers[0].visual_trigger_sec == pytest.approx(risers[0].audio_start_sec, abs=1e-3)

    def test_f15_4_write_stem_autopsy_events_roundtrip(self, tmp_path: Path) -> None:
        sa = _import_stem_autopsy()
        (_evt, StemAutopsyReport) = _import_step5_models()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, breath_at=6.0),
            "drums": _synth_drums_stem(dur, bpm=120.0),
            "bass": _synth_bass_stem(dur, base_amp=0.05, impact_span=(8.0, 12.0)),
            "harmony_fx": _synth_harmony_stem(dur),
        }
        rep = sa.analyze_stem_autopsy(
            stems,
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            track_id="t_roundtrip",
            use_ml=False,
        )
        out = tmp_path / "stem_autopsy_events.json"
        written = sa.write_stem_autopsy_events(rep, out)
        assert written == out
        reloaded = StemAutopsyReport.model_validate_json(out.read_text(encoding="utf-8"))
        assert reloaded == rep

    def test_f15_5_step7_propagates_pre_beat_anticipation_frames(self) -> None:
        analysis = _make_structured_analysis(duration=110.0)
        cfg = ProjectConfig(title="PreBeat Test")
        manifest = build_manifest(cfg, analysis, "", "Neon noir", llm=ScriptedDoc2LLM())
        assert any(1 <= s.pre_beat_anticipation_frames <= 3 for s in manifest.shots)

    # ------------------------------------------------------------ F16: Fatigue-Zone Override

    def test_f16_1_fatigue_override_zones_populated_above_070(self) -> None:
        sa = _import_stem_autopsy()
        (BlindGutProfile, _ega, FatigueZone, PhysicalTemperature) = _import_step1_models()
        dur = 30.0
        beats, downbeats = _beats_grid(dur, 120.0)
        bg_profile = BlindGutProfile(
            duration_sec=dur,
            physical_temperature=PhysicalTemperature(),
            fatigue_zones=[
                FatigueZone(
                    start_sec=10.0,
                    end_sec=24.0,
                    severity=0.85,
                    cause="high_ssm_repetition_low_spectral_flux",
                    director_flag="requires_visual_escalation_or_perspective_flip",
                )
            ],
        )
        stems = {
            "vocals": _synth_vocals_stem(dur),
            "drums": _synth_drums_stem(dur, bpm=120.0),
            "bass": _synth_bass_stem(dur, base_amp=0.20, impact_span=(14.0, 18.0)),
            "harmony_fx": _synth_harmony_stem(dur),
        }
        rep = sa.analyze_stem_autopsy(
            stems,
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            blind_gut=bg_profile,
            use_ml=False,
        )
        assert len(rep.fatigue_override_zones) == 1
        assert rep.fatigue_override_zones[0].severity == pytest.approx(0.85)

    def test_f16_2_sensitivity_boost_surfaces_borderline_cue(self) -> None:
        sa = _import_stem_autopsy()
        (BlindGutProfile, _ega, FatigueZone, PhysicalTemperature) = _import_step1_models()
        dur = 28.0
        beats, downbeats = _beats_grid(dur, 120.0)
        # Borderline +10.5 dB sub-bass rise (below standard +12 dB, surfaced at +25% sensitivity).
        t = _time_axis(dur, SR_44K)
        amp = np.where((t >= 14.0) & (t < 18.0), 0.168, 0.05)
        bass = _to_stereo(amp * np.sin(2.0 * np.pi * 45.0 * t))
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": bass,
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep_base = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        bg_profile = BlindGutProfile(
            duration_sec=dur,
            physical_temperature=PhysicalTemperature(),
            fatigue_zones=[
                FatigueZone(
                    start_sec=10.0,
                    end_sec=24.0,
                    severity=0.85,
                    cause="static_loop",
                    director_flag="escalate",
                )
            ],
        )
        rep_boost = sa.analyze_stem_autopsy(
            stems,
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            blind_gut=bg_profile,
            use_ml=False,
        )
        assert not [e for e in rep_base.events if e.type == "sub_bass_impact"]
        boosted_impacts = [e for e in rep_boost.events if e.type == "sub_bass_impact"]
        assert boosted_impacts
        assert any(bool(e.fatigue_override) for e in boosted_impacts)

    def test_f16_3_outside_fatigue_zone_cues_not_flagged(self) -> None:
        sa = _import_stem_autopsy()
        (BlindGutProfile, _ega, FatigueZone, PhysicalTemperature) = _import_step1_models()
        dur = 28.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": _synth_bass_stem(dur, base_amp=0.05, impact_span=(4.0, 8.0)),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        bg_profile = BlindGutProfile(
            duration_sec=dur,
            physical_temperature=PhysicalTemperature(),
            fatigue_zones=[
                FatigueZone(
                    start_sec=14.0,
                    end_sec=26.0,
                    severity=0.85,
                    cause="static_loop",
                    director_flag="escalate",
                )
            ],
        )
        rep = sa.analyze_stem_autopsy(
            stems,
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            blind_gut=bg_profile,
            use_ml=False,
        )
        early = [e for e in rep.events if e.audio_start_sec < 10.0]
        assert early
        assert all(not bool(e.fatigue_override) for e in early)

    def test_f16_4_step6_forces_visual_setup_transition_in_fatigue_zone(self) -> None:
        analysis = _make_structured_analysis(
            duration=110.0, fatigue_severity=0.86, fatigue_span=(64.0, 86.0)
        )
        cfg = ProjectConfig(title="Fatigue Setup Shift")
        manifest = build_manifest(cfg, analysis, "", "Neon noir", llm=None)
        early_setups = {s.visual_setup for s in manifest.shots if s.end <= 64.0 and s.visual_setup}
        late_setups = {s.visual_setup for s in manifest.shots if s.start >= 64.0 and s.visual_setup}
        assert early_setups and late_setups
        assert late_setups != early_setups

    def test_f16_5_sparse_stems_still_emit_fatigue_override_zone(self) -> None:
        sa = _import_stem_autopsy()
        (BlindGutProfile, _ega, FatigueZone, PhysicalTemperature) = _import_step1_models()
        dur = 20.0
        beats, downbeats = _beats_grid(dur, 120.0)
        empty = np.zeros((int(dur * SR_44K), 2), dtype=np.float32)
        bg_profile = BlindGutProfile(
            duration_sec=dur,
            physical_temperature=PhysicalTemperature(),
            fatigue_zones=[
                FatigueZone(
                    start_sec=4.0,
                    end_sec=16.0,
                    severity=0.88,
                    cause="static_loop",
                    director_flag="escalate",
                )
            ],
        )
        rep = sa.analyze_stem_autopsy(
            {"vocals": empty, "drums": empty, "bass": empty, "harmony_fx": empty},
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            blind_gut=bg_profile,
            use_ml=False,
        )
        assert len(rep.fatigue_override_zones) == 1

    # ------------------------------------------------------------ F17: Packaging & CPU Fallbacks

    def test_f17_1_pyproject_optional_extras_complete(self) -> None:
        data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        opt = data["project"]["optional-dependencies"]
        for expected in (
            "core-dsp",
            "ml-mir",
            "stem-sep",
            "prosody-gpl",
            "anthropic",
            "qc",
            "syncnet",
            "insightface",
            "align",
            "stems",
            "ui",
            "dev",
        ):
            assert expected in opt, f"Missing optional extra: {expected}"
        assert any(dep.startswith("librosa") for dep in opt["core-dsp"])
        assert any(dep.startswith("pyloudnorm") for dep in opt["core-dsp"])
        assert any(dep.startswith("mosqito") for dep in opt["core-dsp"])
        assert any(dep.startswith("beat-this") for dep in opt["ml-mir"])
        assert any(dep.startswith("audio-separator") for dep in opt["stem-sep"])
        assert any(dep.startswith("praat-parselmouth") for dep in opt["prosody-gpl"])

    def test_f17_2_prohibited_mir_packages_absent(self) -> None:
        raw_toml = (ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
        for banned in BANNED_MIR_PACKAGES:
            assert banned not in raw_toml
        spec_names = {name.lower() for name, *_ in _EXTRAS_SPEC}
        for banned in BANNED_MIR_PACKAGES:
            assert banned not in spec_names

    def test_f17_3_setup_extras_spec_parity(self) -> None:
        names = {name for name, *_ in _EXTRAS_SPEC}
        for extra in ("core-dsp", "ml-mir", "stem-sep", "prosody-gpl"):
            assert extra in names

    def test_f17_4_step1_cpu_fallback_when_optional_libs_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bg = _import_blind_gut()
        for mod in ("mosqito", "pyloudnorm", "blind_rt60", "transformers", "torch"):
            monkeypatch.setitem(sys.modules, mod, None)
        prof = bg.analyze_blind_gut_array(_synth_cold_wet_rough_stereo(10.0), SR_44K, use_ml=False)
        assert prof.pass_type == "unimodal_blind_gut_pass"

    def test_f17_5_step5_cpu_fallback_when_optional_libs_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sa = _import_stem_autopsy()
        for mod in (
            "torch",
            "torchaudio",
            "torchcrepe",
            "silero_vad",
            "audio_separator",
            "parselmouth",
            "beat_this",
        ):
            monkeypatch.setitem(sys.modules, mod, None)
        dur = 14.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, breath_at=4.0),
            "drums": _synth_drums_stem(dur, bpm=120.0),
            "bass": _synth_bass_stem(dur, base_amp=0.05, impact_span=(6.0, 10.0)),
            "harmony_fx": _synth_harmony_stem(dur),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        assert rep.events

    # ------------------------------------------------------------ F18: Doc 2 Gap 1 (90s & Fatigue)

    def test_f18_1_rule_based_90s_escalation_anchor(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        manifest = build_manifest(ProjectConfig(title="90s Rule"), analysis, "", "Synth", llm=None)
        anchor = manifest.visual_bible.escalation_anchor_sec
        assert anchor is not None
        assert 0.0 < anchor <= 90.0

    def test_f18_2_llm_escalation_anchor_clamped_or_populated(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        llm = ScriptedDoc2LLM(escalation_anchor_sec=None)
        manifest = build_manifest(ProjectConfig(title="90s LLM"), analysis, "", "Synth", llm=llm)
        anchor = manifest.visual_bible.escalation_anchor_sec
        assert anchor is not None
        assert 0.0 < anchor <= 90.0

    def test_f18_3_fatigue_zone_drives_visual_escalation(self) -> None:
        analysis = _make_structured_analysis(
            duration=120.0, fatigue_severity=0.88, fatigue_span=(72.0, 86.0)
        ).model_copy(update={"stem_autopsy": None})
        manifest = build_manifest(
            ProjectConfig(title="Fatigue Escalation"), analysis, "", "Synth", llm=None
        )
        pre_zone = [s for s in manifest.shots if s.end <= 72.0]
        zone_shots = [s for s in manifest.shots if s.end > 72.0 and s.start < 86.0]
        assert pre_zone and zone_shots
        assert pre_zone[-1].section == "Verse 2"
        last_pre_setup = pre_zone[-1].visual_setup
        assert any(
            any("fatigue" in c.lower() or "escalat" in c.lower() for c in s.music_direction_cues)
            or (bool(s.visual_setup) and s.visual_setup != last_pre_setup)
            for s in zone_shots
        )

    def test_f18_4_fatigue_zone_cues_surface_in_shots(self) -> None:
        analysis = _make_structured_analysis(
            duration=120.0, fatigue_severity=0.84, fatigue_span=(64.0, 84.0)
        ).model_copy(update={"stem_autopsy": None})
        manifest = build_manifest(
            ProjectConfig(title="Fatigue Shot Cues"), analysis, "", "Synth", llm=ScriptedDoc2LLM()
        )
        in_zone = [s for s in manifest.shots if s.end > 64.0 and s.start < 84.0]
        assert in_zone
        assert any(
            any(
                k in c.lower()
                for c in s.music_direction_cues
                for k in ("fatigue", "escalat", "perspective", "setup")
            )
            for s in in_zone
        )

    def test_f18_5_escalation_anchor_persists_through_manifest_json(self, tmp_path: Path) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        manifest = build_manifest(ProjectConfig(title="Persist"), analysis, "", "Synth", llm=None)
        raw = manifest.model_dump_json()
        reloaded = Manifest.model_validate_json(raw)
        assert (
            reloaded.visual_bible.escalation_anchor_sec
            == manifest.visual_bible.escalation_anchor_sec
        )

    # ------------------------------------------------------------ F19: Doc 2 Gap 2 (Cue Wiring)

    def test_f19_1_harmonic_pivot_wires_lighting_color_cues(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        manifest = build_manifest(ProjectConfig(title="Pivot"), analysis, "", "Synth", llm=None)
        pivot_shots = [s for s in manifest.shots if s.start <= 94.0 and s.end >= 92.0]
        assert pivot_shots
        combined = " ".join(
            [*pivot_shots[0].music_direction_cues, pivot_shots[0].still_prompt]
        ).lower()
        assert re.search(r"\b(light\w*|color\w*|pivot\w*|chord\w*|temp\w*)\b", combined)

    def test_f19_2_bass_impact_wires_camera_weight_and_lens(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        manifest = build_manifest(ProjectConfig(title="Bass"), analysis, "", "Synth", llm=None)
        bass_shots = [s for s in manifest.shots if s.start <= 42.0 and s.end >= 40.0]
        assert bass_shots
        combined = " ".join(
            [*bass_shots[0].music_direction_cues, bass_shots[0].motion_prompt]
        ).lower()
        assert re.search(r"\b(bass|low[- ]angle|wide[- ]lens|dolly|weight|weightless)\b", combined)

    def test_f19_3_vocal_cues_wire_framing_and_eyeline(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        manifest = build_manifest(ProjectConfig(title="Vocal"), analysis, "", "Synth", llm=None)
        vuln_shots = [s for s in manifest.shots if s.start <= 94.0 and s.end >= 92.0]
        assert vuln_shots
        combined = " ".join(
            [*vuln_shots[0].music_direction_cues, vuln_shots[0].motion_prompt]
        ).lower()
        assert re.search(r"\b(eye\w*|vocal\w*|intim\w*|lock\w*)\b", combined)

    def test_f19_4_ostinato_wires_internal_motion_or_flicker(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        manifest = build_manifest(ProjectConfig(title="Ostinato"), analysis, "", "Synth", llm=None)
        ost_shots = [s for s in manifest.shots if s.start >= 66.0 and s.start < 82.0]
        assert ost_shots
        combined = " ".join(
            " ".join([*s.music_direction_cues, s.motion_prompt, s.still_prompt]) for s in ost_shots
        ).lower()
        assert re.search(r"\b(ostinato|flicker|internal[- _]frame|internal[- _]motion)\b", combined)

    def test_f19_5_drum_dropout_enforces_camera_glide(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        manifest = build_manifest(ProjectConfig(title="Dropout"), analysis, "", "Synth", llm=None)
        drop_shots = [s for s in manifest.shots if s.start <= 92.0 and s.end >= 90.0]
        assert drop_shots
        assert all(not s.allow_cuts for s in drop_shots)
        combined = " ".join(
            [*drop_shots[0].music_direction_cues, drop_shots[0].motion_prompt]
        ).lower()
        assert re.search(r"\b(glide|dropout|suppress\w*)\b", combined)

        # Also verify hard editorial lock overrides allow_cuts=True under multicut mode.
        cfg_mc = ProjectConfig(title="Dropout Lock")
        cfg_mc.planning.allow_multicut_shots = True
        manifest_mc = build_manifest(
            cfg_mc, analysis, "", "Synth", llm=ScriptedDoc2LLM(ignore_locks_in_reply=True)
        )
        drop_mc = [s for s in manifest_mc.shots if s.start < 94.0 and s.end > 90.0]
        unlocked_mc = [s for s in manifest_mc.shots if s.end <= 89.0 and s.start >= 16.0]
        assert drop_mc and unlocked_mc
        assert all(not s.allow_cuts for s in drop_mc)
        assert any(s.allow_cuts for s in unlocked_mc)

    # ------------------------------------------------------------ F20: Doc 2 Gap 3 (Step 4 + Mute)

    def test_f20_1_song_interpretation_step4_fields_populated(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        lyrics = "\n".join(line.text for line in analysis.lyric_lines)
        manifest = build_manifest(
            ProjectConfig(title="Step4"), analysis, lyrics, "Neon noir", llm=ScriptedDoc2LLM()
        )
        interp = manifest.visual_bible.interpretation
        assert interp is not None
        assert len(interp.literal_traps) >= 1
        assert bool(interp.lyric_music_friction.strip())
        assert 3 <= len(interp.anchor_lines) <= 5
        assert bool(interp.napkin_motif.strip())

    def test_f20_2_anchor_lines_tagged_onto_hero_shots(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        lyrics = "\n".join(line.text for line in analysis.lyric_lines)
        # Leave anchor_line empty in ShotCreative so planner.py itself must tag hero shots.
        manifest = build_manifest(
            ProjectConfig(title="Anchors"),
            analysis,
            lyrics,
            "Neon noir",
            llm=ScriptedDoc2LLM(tag_anchor_lines_in_reply=False),
        )
        interp = manifest.visual_bible.interpretation
        assert interp is not None and interp.anchor_lines
        tagged = [s for s in manifest.shots if s.anchor_line.strip()]
        assert len(tagged) >= 1
        assert all(s.anchor_line in interp.anchor_lines for s in tagged)
        assert any(s.framing in {Framing.CLOSE_UP, Framing.MEDIUM_CLOSE} for s in tagged)
        assert all(
            s.framing in {Framing.CLOSE_UP, Framing.MEDIUM_CLOSE}
            or any(
                k
                in f"{s.still_prompt} {s.motion_prompt} {' '.join(s.music_direction_cues)}".lower()
                for k in ("eye", "eyeline", "silhouette", "napkin", "hero")
            )
            for s in tagged
        )

    def test_f20_3_literal_traps_surfaced_and_avoided(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        lyrics = "\n".join(line.text for line in analysis.lyric_lines)
        llm = ScriptedDoc2LLM(
            literal_traps=["driving through the rain"], emit_literal_trap_in_shot=True
        )
        manifest = build_manifest(
            ProjectConfig(title="Traps"), analysis, lyrics, "Neon noir", llm=llm
        )
        assert "driving through the rain" in manifest.visual_bible.interpretation.literal_traps
        shot_prompts = [
            f"{sys_p}\n{usr_p}".lower()
            for schema_name, sys_p, usr_p in llm.calls
            if schema_name == "ShotBatchReply"
        ]
        assert shot_prompts
        assert any("driving through the rain" in prompt for prompt in shot_prompts)
        assert all("driving through the rain" not in s.still_prompt.lower() for s in manifest.shots)

    def test_f20_4_mute_test_two_to_three_dominant_hues_restraint(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        llm = ScriptedDoc2LLM(
            dominant_hues=["cobalt", "amber", "crimson", "emerald", "magenta", "violet"]
        )
        manifest = build_manifest(ProjectConfig(title="Mute"), analysis, "", "Neon noir", llm=llm)
        hues = manifest.visual_bible.dominant_hues
        assert 2 <= len(hues) <= 3

    def test_f20_5_rule_based_step4_and_mute_defaults(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        lyrics = "[Verse 1]\nHold the static until the glass gives way\n"
        manifest = build_manifest(
            ProjectConfig(title="Rule Step4"), analysis, lyrics, "Neon", llm=None
        )
        assert 2 <= len(manifest.visual_bible.dominant_hues) <= 3
        interp = manifest.visual_bible.interpretation
        assert interp is not None
        assert len(interp.anchor_lines) >= 1 or bool(interp.napkin_motif.strip())

    # ------------------------------------------------------------ F21: Setups & Physics

    def test_f21_1_setup_a_through_e_progression(self) -> None:
        (_SectionBeat, SetupBlueprintSlot, _SongInterpretation) = _import_doc2_models()
        analysis = _make_structured_analysis(duration=120.0)
        manifest = build_manifest(
            ProjectConfig(title="Setups"), analysis, "", "Synth", llm=ScriptedDoc2LLM()
        )
        blueprint = manifest.visual_bible.setup_blueprint
        assert len(blueprint) >= 4
        assert all(isinstance(slot, SetupBlueprintSlot) for slot in blueprint)
        used_setups = [s.visual_setup for s in manifest.shots if s.visual_setup]
        assert len(set(used_setups)) >= 4

    def test_f21_2_early_45s_setup_burn_rationing_guard(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        llm = ScriptedDoc2LLM(early_burn_45s=True)
        manifest = build_manifest(ProjectConfig(title="Burn Guard"), analysis, "", "Synth", llm=llm)
        early_setups = {s.visual_setup for s in manifest.shots if s.end <= 45.0 and s.visual_setup}
        late_setups = {s.visual_setup for s in manifest.shots if s.start > 45.0 and s.visual_setup}
        assert len(early_setups) <= 2
        assert late_setups - early_setups

    def test_f21_3_genre_to_camera_physics_raw_rock(self) -> None:
        analysis = _make_structured_analysis(duration=100.0)
        manifest = build_manifest(
            ProjectConfig(title="Rock"),
            analysis,
            "",
            "Raw punk rock, distorted guitars, gritty live energy.",
            llm=None,
        )
        phys = manifest.visual_bible.camera_physics.lower()
        assert phys and any(w in phys for w in ("handheld", "grain", "organic", "raw", "inertia"))

    def test_f21_4_genre_to_camera_physics_synth_pop(self) -> None:
        analysis = _make_structured_analysis(duration=100.0)
        manifest = build_manifest(
            ProjectConfig(title="SynthPop"),
            analysis,
            "",
            "Precision synth-pop and trance, glossy nocturnal architecture.",
            llm=None,
        )
        phys = manifest.visual_bible.camera_physics.lower()
        assert phys and any(w in phys for w in ("symmetry", "dolly", "locked", "precision"))

    def test_f21_5_deliberate_subversion_preserved(self) -> None:
        analysis = _make_structured_analysis(duration=100.0)
        subversion = "Aggressive heavy metal shot in sun-drenched pastel symmetry."
        llm = ScriptedDoc2LLM(
            camera_physics="Locked symmetrical Wes Anderson dolly.",
            deliberate_subversion=subversion,
            dominant_hues=["pastel pink", "mint green", "butter yellow"],
        )
        manifest = build_manifest(
            ProjectConfig(title="Subvert"), analysis, "", "Aggressive heavy metal", llm=llm
        )
        assert manifest.visual_bible.deliberate_subversion == subversion
        assert "pastel" in manifest.visual_bible.deliberate_subversion.lower()

    # ------------------------------------------------------------ F22: Doc 2 Gap 5 (Step 7 ASL)

    def test_f22_1_section_target_asl_contrasts_verse_and_chorus(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        llm = ScriptedDoc2LLM(verse_asl=3.8, chorus_asl=1.5)
        manifest = build_manifest(ProjectConfig(title="ASL"), analysis, "", "Synth", llm=llm)
        beats_map = {
            b.section.lower(): b for b in (manifest.visual_bible.interpretation.section_beats or [])
        }
        v1 = beats_map["verse 1"]
        fc = beats_map["final chorus"]
        assert v1.target_asl_sec is not None and fc.target_asl_sec is not None
        assert v1.target_asl_sec > fc.target_asl_sec
        v1_shots = [s for s in manifest.shots if s.section == "Verse 1"]
        fc_shots = [s for s in manifest.shots if s.section == "Final Chorus"]
        assert v1_shots and fc_shots
        mean_v1 = sum(s.end - s.start for s in v1_shots) / len(v1_shots)
        mean_fc = sum(s.end - s.start for s in fc_shots) / len(fc_shots)
        assert mean_v1 > mean_fc

    def test_f22_2_shot_scale_progression_drives_framing(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        manifest = build_manifest(
            ProjectConfig(title="Scale"),
            analysis,
            "",
            "Synth",
            llm=ScriptedDoc2LLM(flatten_framing_in_reply=True),
        )
        scale_rank = {
            Framing.WIDE: 0,
            Framing.MEDIUM: 1,
            Framing.MEDIUM_CLOSE: 2,
            Framing.CLOSE_UP: 3,
        }
        for sec_name in ("Verse 1", "Chorus 1"):
            beat = manifest.visual_bible.find_section_beat(sec_name)
            assert beat is not None
            assert len(beat.shot_scale_progression) >= 2
            sec_shots = [s for s in manifest.shots if s.section == sec_name]
            assert len(sec_shots) >= 2
            framings = [s.framing for s in sec_shots]
            assert len(set(framings) & set(beat.shot_scale_progression)) >= 2
            assert scale_rank[framings[0]] < scale_rank[framings[-1]]
            mid = len(framings) // 2
            first_half = [scale_rank[f] for f in framings[:mid]]
            second_half = [scale_rank[f] for f in framings[mid:]]
            assert sum(second_half) / len(second_half) > sum(first_half) / len(first_half)

    def test_f22_3_high_bpm_shorter_asl_than_slow_bpm(self) -> None:
        fast = _make_structured_analysis(duration=100.0, bpm=142.0)
        slow = _make_structured_analysis(duration=100.0, bpm=74.0)
        m_fast = build_manifest(ProjectConfig(title="Fast"), fast, "", "EDM", llm=None)
        m_slow = build_manifest(ProjectConfig(title="Slow"), slow, "", "Ballad", llm=None)
        mean_fast = sum(s.duration for s in m_fast.shots) / len(m_fast.shots)
        mean_slow = sum(s.duration for s in m_slow.shots) / len(m_slow.shots)
        assert mean_fast < mean_slow

    def test_f22_4_rule_based_populates_section_beats_progression(self) -> None:
        analysis = _make_structured_analysis(duration=110.0)
        for llm in (None, ScriptedDoc2LLM(omit_section_beats=True)):
            manifest = build_manifest(
                ProjectConfig(title="Rule Beats"), analysis, "", "Pop", llm=llm
            )
            interp = manifest.visual_bible.interpretation
            assert interp is not None and len(interp.section_beats) >= 2
            assert all(
                b.target_asl_sec is not None and b.target_asl_sec > 0.0
                for b in interp.section_beats
            )
            assert all(len(b.shot_scale_progression) >= 1 for b in interp.section_beats)

    def test_f22_5_step7_pre_beat_anticipation_within_1_to_3_frames(self) -> None:
        analysis = _make_structured_analysis(duration=110.0)
        manifest = build_manifest(ProjectConfig(title="PreBeat"), analysis, "", "Pop", llm=None)
        frames = [s.pre_beat_anticipation_frames for s in manifest.shots]
        assert any(1 <= f <= 3 for f in frames)
        assert all(0 <= f <= 3 for f in frames)


# ============================================================= TIER 2: BOUNDARY & EDGE CASES


class TestTier2BoundariesAndEdgeCases:
    """15 explicit boundary, degenerate, and negative test cases."""

    @pytest.mark.parametrize("shape_mode", ["1d", "2d_col"])
    def test_t2_01_mono_audio_degrades_cleanly(self, shape_mode: str) -> None:
        bg = _import_blind_gut()
        mono = _synth_warm_dry_stereo(8.0)[:, 0]
        arr = mono if shape_mode == "1d" else mono[:, np.newaxis]
        prof = bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False)
        dsp = _as_dict(prof.physical_temperature.dsp_profile)
        assert math.isfinite(dsp["stereo_width_mid_side_ratio"])
        assert dsp["stereo_width_mid_side_ratio"] <= 0.05

    @pytest.mark.parametrize("dur", [0.5, 2.0, 8.0])
    def test_t2_02_ultra_short_audio_emits_no_fatigue_or_nan(self, dur: float) -> None:
        bg = _import_blind_gut()
        prof = bg.analyze_blind_gut_array(_synth_warm_dry_stereo(dur), SR_44K, use_ml=False)
        assert prof.fatigue_zones == []
        assert len(prof.emotional_gravity_anchors) <= 1
        for val in _as_dict(prof.physical_temperature.dsp_profile).values():
            assert math.isfinite(float(val))

    def test_t2_03_completely_silent_audio_finite_floor(self) -> None:
        bg = _import_blind_gut()
        zeros = np.zeros((SR_44K * 10, 2), dtype=np.float32)
        prof = bg.analyze_blind_gut_array(zeros, SR_44K, use_ml=False)
        dsp = _as_dict(prof.physical_temperature.dsp_profile)
        assert math.isfinite(dsp["integrated_lufs"]) and dsp["integrated_lufs"] <= -55.0
        assert math.isfinite(dsp["crest_factor_db"]) and dsp["crest_factor_db"] >= 0.0
        assert prof.emotional_gravity_anchors == []

    def test_t2_04_nan_inf_audio_rejected_or_sanitized_cleanly(self) -> None:
        bg = _import_blind_gut()
        (BlindGutProfile, *_) = _import_step1_models()
        bad = _synth_warm_dry_stereo(6.0)
        bad[1000, 0] = np.nan
        try:
            prof = bg.analyze_blind_gut_array(bad, SR_44K, use_ml=False)
        except (MediaToolError, ValueError):
            return
        reloaded = BlindGutProfile.model_validate_json(prof.model_dump_json())
        assert reloaded == prof

    def test_t2_05_early_048_drop_retained_before_310_climax(self) -> None:
        bg = _import_blind_gut()
        arr = _synth_early_drop_late_climax(
            duration_sec=205.0, early_drop_sec=48.0, climax_sec=190.0
        )
        prof = bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False)
        times = [a.timestamp_sec for a in prof.emotional_gravity_anchors]
        assert any(abs(t - 48.0) <= 3.0 for t in times)
        assert any(abs(t - 190.0) <= 3.0 for t in times)

    def test_t2_06_tension_void_negative_loudness_drop(self) -> None:
        bg = _import_blind_gut()
        arr = _synth_tension_void(duration_sec=36.0, void_start=18.0, void_end=20.0)
        prof = bg.analyze_blind_gut_array(arr, SR_44K, use_ml=False)
        voids = [a for a in prof.emotional_gravity_anchors if a.role == "tension_void"]
        assert voids
        assert any(
            any("silence" in d or "collapse" in d or "drop" in d for d in v.primary_drivers)
            for v in voids
        )

    def test_t2_07_cross_stem_bleed_and_plus6db_dominance_gate(self) -> None:
        sa = _import_stem_autopsy()
        dur = 16.0
        beats, downbeats = _beats_grid(dur, 120.0)
        drums = _synth_drums_stem(dur, bpm=120.0, fill_spans=[(10.0, 11.0)])
        bleed_only = _inject_bleed(
            np.zeros((int(dur * SR_44K), 2), dtype=np.float32), drums, bleed_db=-10.0
        )
        rep_bleed = sa.analyze_stem_autopsy(
            {
                "vocals": bleed_only,
                "drums": drums,
                "bass": np.zeros_like(drums),
                "harmony_fx": np.zeros_like(drums),
            },
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            use_ml=False,
        )
        assert [e for e in rep_bleed.events if e.stem == "vocals"] == []

        clean_vocals = _synth_vocals_stem(dur, breath_at=6.0)
        rep_clean = sa.analyze_stem_autopsy(
            {
                "vocals": clean_vocals,
                "drums": np.zeros_like(drums),
                "bass": np.zeros_like(drums),
                "harmony_fx": np.zeros_like(drums),
            },
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            use_ml=False,
        )
        assert [e for e in rep_clean.events if e.type == "vocal_breath_intake"]

    def test_t2_08_pre_beat_anticipation_clamps_to_zero_near_t0(self) -> None:
        sa = _import_stem_autopsy()
        dur = 12.0
        frames = 2
        fps = 24
        beats, downbeats = _beats_grid(dur, 120.0)
        # Vocal breath burst [0.02, 0.22] preceding voiced phrase [0.26, 2.50] triggers < 2/24s.
        stems = {
            "vocals": _synth_vocals_stem(dur, breath_at=0.02),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": _synth_bass_stem(dur, base_amp=0.05, impact_span=(4.0, 8.0)),
            "harmony_fx": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
        }
        rep = sa.analyze_stem_autopsy(
            stems,
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            target_fps=fps,
            pre_beat_anticipation_frames=frames,
            use_ml=False,
        )
        assert rep.events
        near_t0 = [e for e in rep.events if e.audio_start_sec < (frames / fps)]
        assert near_t0
        assert all(e.visual_trigger_sec == 0.0 for e in near_t0)
        assert all(e.visual_trigger_sec >= 0.0 for e in rep.events)

    def test_t2_09_fatigue_severity_boundary_070_vs_071(self) -> None:
        sa = _import_stem_autopsy()
        (BlindGutProfile, _ega, FatigueZone, PhysicalTemperature) = _import_step1_models()
        dur = 28.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur),
            "drums": _synth_drums_stem(dur, bpm=120.0),
            "bass": _synth_bass_stem(dur, base_amp=0.18),
            "harmony_fx": _synth_harmony_stem(dur),
        }
        bg_070 = BlindGutProfile(
            duration_sec=dur,
            physical_temperature=PhysicalTemperature(),
            fatigue_zones=[
                FatigueZone(
                    start_sec=8.0,
                    end_sec=22.0,
                    severity=0.70,
                    cause="borderline",
                    director_flag="watch",
                )
            ],
        )
        bg_071 = BlindGutProfile(
            duration_sec=dur,
            physical_temperature=PhysicalTemperature(),
            fatigue_zones=[
                FatigueZone(
                    start_sec=8.0,
                    end_sec=22.0,
                    severity=0.71,
                    cause="over_threshold",
                    director_flag="escalate",
                )
            ],
        )
        r_070 = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, blind_gut=bg_070
        )
        r_071 = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, blind_gut=bg_071
        )
        assert r_070.fatigue_override_zones == []
        assert len(r_071.fatigue_override_zones) == 1

    def test_t2_10_track_duration_60s_vs_100s_90s_escalation_boundary(self) -> None:
        short = _make_structured_analysis(duration=60.0, fatigue_span=(10.0, 20.0))
        long = _make_structured_analysis(duration=100.0, fatigue_span=(62.0, 82.0))
        m_short = build_manifest(ProjectConfig(title="60s"), short, "", "Pop", llm=None)
        m_long = build_manifest(ProjectConfig(title="100s"), long, "", "Pop", llm=None)
        assert m_short.shots
        assert m_long.visual_bible.escalation_anchor_sec is not None
        assert 0.0 < m_long.visual_bible.escalation_anchor_sec <= 90.0

    def test_t2_11_short_32s_track_avoids_false_45s_burn_error(self) -> None:
        short = _make_structured_analysis(duration=32.0, fatigue_span=(10.0, 15.0))
        manifest = build_manifest(ProjectConfig(title="32s"), short, "", "Pop", llm=None)
        assert manifest.shots
        assert manifest.duration == pytest.approx(32.0, abs=0.1)

    def test_t2_12_instrumental_without_lyrics_or_vocals(self, tmp_path: Path) -> None:
        dur = 20.0
        stems = {
            "drums": _synth_drums_stem(dur, bpm=120.0),
            "bass": _synth_bass_stem(dur, base_amp=0.12, impact_span=(8.0, 12.0)),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.18),
        }
        mix = stems["drums"] + stems["bass"] + stems["harmony_fx"]
        proj = _build_e2e_project(
            tmp_path / "inst",
            title="Instrumental",
            mix_audio=mix,
            stems=stems,
            lyrics_text="",
            style_text="Instrumental synthwave, 120 BPM.",
            video_style=VideoStyle.VISUAL,
        )
        analysis = analyze_project(proj)
        assert analysis.stem_autopsy is not None
        assert [e for e in analysis.stem_autopsy.events if e.stem == "vocals"] == []
        manifest = build_manifest(proj.config, analysis, "", "Instrumental synthwave", llm=None)
        assert all(s.type is not ShotType.LIPSYNC for s in manifest.shots)
        if manifest.visual_bible.interpretation is not None:
            assert manifest.visual_bible.interpretation.literal_traps == []
            assert manifest.visual_bible.interpretation.anchor_lines == []

    def test_t2_13_deliberate_subversion_not_overwritten(self) -> None:
        analysis = _make_structured_analysis(duration=100.0)
        sub = "Death metal in pastel floral symmetry"
        llm = ScriptedDoc2LLM(
            deliberate_subversion=sub,
            dominant_hues=["pastel pink", "sky blue"],
        )
        manifest = build_manifest(
            ProjectConfig(title="Subversion"), analysis, "", "Death metal", llm=llm
        )
        assert manifest.visual_bible.deliberate_subversion == sub
        assert manifest.visual_bible.dominant_hues == ["pastel pink", "sky blue"]

    def test_t2_14_missing_optional_mir_packages_find_spec_blocked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bg = _import_blind_gut()
        sa = _import_stem_autopsy()
        blocked = {
            "mosqito",
            "pyloudnorm",
            "blind_rt60",
            "transformers",
            "torch",
            "beat_this",
            "torchcrepe",
            "silero_vad",
            "audio_separator",
            "parselmouth",
        }
        orig_find_spec = importlib.util.find_spec

        def _fake_find_spec(name: str, package: str | None = None) -> Any:
            if name.split(".")[0] in blocked:
                return None
            return orig_find_spec(name, package)

        for mod in blocked:
            monkeypatch.setitem(sys.modules, mod, None)
        monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)

        prof = bg.analyze_blind_gut_array(_synth_warm_dry_stereo(10.0), SR_44K, use_ml=True)
        assert prof.pass_type == "unimodal_blind_gut_pass"
        beats, downbeats = _beats_grid(12.0, 120.0)
        rep = sa.analyze_stem_autopsy(
            {"bass": _synth_bass_stem(12.0, base_amp=0.05, impact_span=(6.0, 10.0))},
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            use_ml=True,
        )
        assert rep.events

    def test_t2_15_strict_model_rejects_extra_keys_and_nan(self) -> None:
        (
            BlindGutProfile,
            _ega,
            _fz,
            _pt,
            _evt,
            StemAutopsyReport,
        ) = _import_doc1_models()
        bg = _import_blind_gut()
        prof = bg.analyze_blind_gut_array(_synth_warm_dry_stereo(8.0), SR_44K, use_ml=False)
        bad_bg = prof.model_dump()
        bad_bg["unexpected_extra_key"] = 123
        with pytest.raises(ValidationError):
            BlindGutProfile.model_validate(bad_bg)

        bad_nan = prof.model_dump()
        bad_nan["duration_sec"] = float("nan")
        with pytest.raises(ValidationError):
            BlindGutProfile.model_validate(bad_nan)

        rep_bad = {
            "track_id": "t1",
            "bpm": 120.0,
            "target_fps": 24,
            "pre_beat_anticipation_frames": 2,
            "stem_routing_summary": dict(EXPECTED_STEM_LAYERS),
            "events": [],
            "fatigue_override_zones": [],
            "unknown_field": True,
        }
        with pytest.raises(ValidationError):
            StemAutopsyReport.model_validate(rep_bad)


# ================================================== TIER 3: CROSS-FEATURE COMBINATIONS (PAIRWISE)


class TestTier3CrossFeatureCombinations:
    """All 5 pairwise multi-feature interaction tests."""

    def test_t3_01_fatigue_override_boosts_step5_and_forces_step6_setup_shift(self) -> None:
        bg = _import_blind_gut()
        sa = _import_stem_autopsy()
        dur = 105.0
        beats, downbeats = _beats_grid(dur, 120.0)
        # Varied 0-65s, static loop 65-86s (post-60s fatigue > 0.70), varied 86-105s.
        loop_mix = _synth_fatigue_loop(duration_sec=dur, loop_start=65.0, loop_end=86.0)
        prof = bg.analyze_blind_gut_array(loop_mix, SR_44K, use_ml=False)
        severe = [z for z in prof.fatigue_zones if z.severity > 0.70]
        assert severe

        # Borderline +10.5 dB bass lift inside the fatigue zone [65, 86].
        t = _time_axis(dur, SR_44K)
        amp = np.where((t >= 70.0) & (t < 74.0), 0.168, 0.05)
        bass = _to_stereo(amp * np.sin(2.0 * np.pi * 45.0 * t))
        stems = {
            "vocals": _synth_vocals_stem(dur),
            "drums": _synth_drums_stem(dur, bpm=120.0),
            "bass": bass,
            "harmony_fx": _synth_harmony_stem(dur),
        }
        rep = sa.analyze_stem_autopsy(
            stems,
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            blind_gut=prof,
            use_ml=False,
        )
        assert rep.fatigue_override_zones
        assert any(bool(e.fatigue_override) for e in rep.events)

        analysis = _make_structured_analysis(duration=dur).model_copy(
            update={"blind_gut": prof, "stem_autopsy": rep}
        )
        manifest = build_manifest(ProjectConfig(title="Combo1"), analysis, "", "Synth", llm=None)
        pre_zone = {s.visual_setup for s in manifest.shots if s.end <= 65.0 and s.visual_setup}
        in_or_post = {s.visual_setup for s in manifest.shots if s.start >= 65.0 and s.visual_setup}
        assert pre_zone and in_or_post and in_or_post != pre_zone

    def test_t3_02_hard_editorial_locks_override_groove_while_keeping_4_layers(self) -> None:
        sa = _import_stem_autopsy()
        dur = 26.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, crack_at=8.0),
            "drums": _synth_drums_stem(
                dur, bpm=120.0, fill_spans=[(7.5, 8.5)], dropout_spans=[(16.0, 18.0)]
            ),
            "bass": _synth_bass_stem(dur, base_amp=0.05, impact_span=(8.0, 12.0)),
            "harmony_fx": _synth_harmony_stem(
                dur, pad_amp=0.20, pivot_at=8.0, riser_span=(14.0, 18.0)
            ),
        }
        rep = sa.analyze_stem_autopsy(
            stems, sr=SR_44K, beats=beats, downbeats=downbeats, bpm=120.0, use_ml=False
        )
        assert set(EXPECTED_STEM_LAYERS.values()) <= {e.layer for e in rep.events}
        vuln_evts = [
            e for e in rep.events if e.type == "vocal_vulnerability_peak" and bool(e.editorial_lock)
        ]
        drop_evts = [
            e for e in rep.events if e.type == "drum_dropout_void" and bool(e.editorial_lock)
        ]
        assert vuln_evts and drop_evts

        analysis = _make_structured_analysis(duration=dur).model_copy(update={"stem_autopsy": rep})
        cfg = ProjectConfig(title="Combo2")
        cfg.planning.allow_multicut_shots = True
        manifest = build_manifest(
            cfg,
            analysis,
            "",
            "Pop",
            llm=ScriptedDoc2LLM(ignore_locks_in_reply=True),
        )
        drop_shots = [
            s
            for s in manifest.shots
            if any(min(s.end, e.audio_end_sec) > max(s.start, e.audio_start_sec) for e in drop_evts)
        ]
        vuln_shots = [
            s
            for s in manifest.shots
            if any(min(s.end, e.audio_end_sec) > max(s.start, e.audio_start_sec) for e in vuln_evts)
        ]
        locked_spans = [
            (min(e.visual_trigger_sec, e.audio_start_sec), e.audio_end_sec)
            for e in rep.events
            if bool(e.editorial_lock)
        ]
        unlocked_shots = [
            s
            for s in manifest.shots
            if not any(min(s.end, le) > max(s.start, ls) for ls, le in locked_spans)
        ]
        assert drop_shots and vuln_shots and unlocked_shots
        assert all(not s.allow_cuts for s in drop_shots)
        assert all(not s.allow_cuts for s in vuln_shots)
        assert any(s.allow_cuts for s in unlocked_shots)

    def test_t3_03_cut_features_plus_step1_and_step5_shape_shot_direction(self) -> None:
        # 1. Verify CutFeatures alone (stem_autopsy=None, blind_gut=None) drives shot direction.
        cf_only = _make_structured_analysis(
            duration=120.0, include_cut_features=True, include_doc1_doc2_audio=False
        )
        m_cf = build_manifest(
            ProjectConfig(title="CutFeatures Only"), cf_only, "", "Neon", llm=None
        )
        cf_cued = [s for s in m_cf.shots if s.music_direction_cues]
        assert len(cf_cued) >= 3
        chord_shots = [s for s in m_cf.shots if s.start <= 42.5 and s.end >= 41.5]
        bass_shots = [s for s in m_cf.shots if s.start <= 40.5 and s.end >= 39.5]
        mute_shots = [s for s in m_cf.shots if s.start < 94.0 and s.end > 90.0]
        assert chord_shots and bass_shots and mute_shots
        assert re.search(
            r"\b(light\w*|color\w*|pivot\w*|chord\w*|temp\w*)\b",
            " ".join([*chord_shots[0].music_direction_cues, chord_shots[0].still_prompt]).lower(),
        )
        assert re.search(
            r"\b(bass|low[- ]angle|wide[- ]lens|dolly|weight)\b",
            " ".join([*bass_shots[0].music_direction_cues, bass_shots[0].motion_prompt]).lower(),
        )
        assert all(not s.allow_cuts for s in mute_shots)
        assert re.search(
            r"\b(glide|mute|dropout|suppress\w*)\b",
            " ".join([*mute_shots[0].music_direction_cues, mute_shots[0].motion_prompt]).lower(),
        )

        # 2. Verify combined CutFeatures + Step 1 + Step 5 across rule-based and LLM paths.
        analysis = _make_structured_analysis(duration=120.0)
        for use_llm in (False, True):
            llm = ScriptedDoc2LLM() if use_llm else None
            manifest = build_manifest(ProjectConfig(title="Combo3"), analysis, "", "Neon", llm=llm)
            cued = [s for s in manifest.shots if s.music_direction_cues]
            assert len(cued) >= 3
            all_cues = " ".join(c for s in cued for c in s.music_direction_cues).lower()
            assert re.search(r"\b(bass|low[- ]angle|wide[- ]lens|dolly|weight)\b", all_cues)
            assert any(k in all_cues for k in ("vocal", "eye", "breath"))
            assert any(k in all_cues for k in ("ostinato", "pivot", "light", "color"))
            assert any(k in all_cues for k in ("dropout", "glide"))

    def test_t3_04_step4_napkin_mute_and_step7_progression_cohere(self) -> None:
        analysis = _make_structured_analysis(duration=120.0)
        lyrics = "\n".join(line.text for line in analysis.lyric_lines)
        llm = ScriptedDoc2LLM(verse_asl=4.0, chorus_asl=1.5)
        manifest = build_manifest(ProjectConfig(title="Combo4"), analysis, lyrics, "Neon", llm=llm)
        assert 2 <= len(manifest.visual_bible.dominant_hues) <= 3
        interp = manifest.visual_bible.interpretation
        assert interp is not None
        assert 3 <= len(interp.anchor_lines) <= 5
        assert bool(interp.napkin_motif.strip())
        assert any(s.anchor_line for s in manifest.shots)

        v1_beat = manifest.visual_bible.find_section_beat("Verse 1")
        fc_beat = manifest.visual_bible.find_section_beat("Final Chorus")
        assert v1_beat is not None and fc_beat is not None
        assert v1_beat.target_asl_sec > fc_beat.target_asl_sec

    def test_t3_05_pre_beat_anticipation_alignment_step5_to_step7(self) -> None:
        sa = _import_stem_autopsy()
        dur = 110.0
        beats, downbeats = _beats_grid(dur, 120.0)
        stems = {
            "vocals": _synth_vocals_stem(dur, breath_at=16.0),
            "drums": _synth_drums_stem(dur, bpm=120.0, fill_spans=[(39.0, 40.0)]),
            "bass": _synth_bass_stem(dur, base_amp=0.05, impact_span=(40.0, 48.0)),
            "harmony_fx": _synth_harmony_stem(dur, pad_amp=0.05, riser_span=(32.0, 40.0)),
        }
        rep = sa.analyze_stem_autopsy(
            stems,
            sr=SR_44K,
            beats=beats,
            downbeats=downbeats,
            bpm=120.0,
            target_fps=24,
            pre_beat_anticipation_frames=2,
            use_ml=False,
        )
        impacts = [e for e in rep.events if e.type == "sub_bass_impact"]
        risers = [e for e in rep.events if e.type == "harmonic_riser_sweep"]
        assert impacts
        assert impacts[0].visual_trigger_sec == pytest.approx(
            max(0.0, impacts[0].audio_start_sec - (2.0 / 24.0)), abs=1e-3
        )
        if risers:
            assert risers[0].visual_trigger_sec == pytest.approx(
                risers[0].audio_start_sec, abs=1e-3
            )

        analysis = _make_structured_analysis(duration=dur).model_copy(update={"stem_autopsy": rep})
        manifest = build_manifest(ProjectConfig(title="Combo5"), analysis, "", "Synth", llm=None)
        assert any(1 <= s.pre_beat_anticipation_frames <= 3 for s in manifest.shots)


# =============================================== TIER 4: REAL-WORLD END-TO-END WORKFLOW SCENARIOS


class TestTier4EndToEndWorkflows:
    """6 complete offline multi-section synthetic song workflows from audio on disk to manifest."""

    def test_t4_01_standard_pop_rock_cli_and_artifact_roundtrip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (BlindGutProfile, _ega, _fz, _pt, _evt, StemAutopsyReport) = _import_doc1_models()
        dur = 124.0
        bpm = 120.0
        vocals = _synth_vocals_stem(
            dur,
            breath_at=15.75,
            whisper_span=(16.5, 24.0),
            belt_span=(40.0, 62.0),
            crack_at=92.0,
            stereo_stack_span=(104.0, 120.0),
        )
        drums = _synth_drums_stem(
            dur,
            bpm=bpm,
            fill_spans=[(39.0, 40.0), (103.0, 104.0)],
            dropout_spans=[(90.0, 94.0)],
        )
        bass = _synth_bass_stem(
            dur,
            base_amp=0.06,
            impact_span=(40.0, 62.0),
            glide_span=(104.0, 104.45),
        )
        harmony = _synth_harmony_stem(
            dur,
            bpm=bpm,
            pad_amp=0.14,
            riser_span=(34.0, 40.0),
            ostinato_span=(66.0, 84.0),
            pivot_at=92.0,
            tail_at=120.5,
        )
        mix = vocals + drums + bass + harmony
        # Inject repetitive post-60s fatigue texture into [64, 86] of mix.
        fatigue_seg = _synth_fatigue_loop(duration_sec=24.0, loop_start=0.0, loop_end=22.0)
        i0, i1 = int(64.0 * SR_44K), int(86.0 * SR_44K)
        mix[i0:i1] = 0.6 * mix[i0:i1] + 0.4 * fatigue_seg[: i1 - i0]

        lyrics_text = (
            "[Intro]\nStatic hum behind the glass\n"
            "[Verse 1]\nHold the static until the glass gives way\n"
            "[Chorus 1]\nWe count the seconds in neon shadow\n"
            "[Verse 2]\ndriving through the rain in empty lanes\n"
            "[Bridge]\nNobody answers when the siren fades\n"
            "[Final Chorus]\nHold the static until the glass gives way\n"
        )
        word_timestamps = [
            {"word": "Hold", "start": 16.0, "end": 18.0},
            {"word": "We", "start": 40.0, "end": 42.0},
            {"word": "driving", "start": 64.0, "end": 66.0},
            {"word": "Nobody", "start": 90.0, "end": 92.0},
            {"word": "Hold", "start": 104.0, "end": 106.0},
        ]
        proj = _build_e2e_project(
            tmp_path / "pop_rock",
            title="Pop Rock E2E",
            mix_audio=mix,
            stems={"vocals": vocals, "drums": drums, "bass": bass, "harmony_fx": harmony},
            lyrics_text=lyrics_text,
            style_text="Driving indie pop-rock, 120 BPM, C minor.",
            bpm=bpm,
            key="C minor",
            word_timestamps=word_timestamps,
        )

        runner = CliRunner()
        res_a = runner.invoke(app, ["analyze", "-p", str(proj.root)])
        assert res_a.exit_code == 0, res_a.output
        assert (proj.root / "analysis.json").is_file()
        assert (proj.root / "blind_gut_profile.json").is_file()
        assert (proj.root / "stem_autopsy_events.json").is_file()

        bg_disk = BlindGutProfile.model_validate_json(
            (proj.root / "blind_gut_profile.json").read_text(encoding="utf-8")
        )
        sa_disk = StemAutopsyReport.model_validate_json(
            (proj.root / "stem_autopsy_events.json").read_text(encoding="utf-8")
        )
        assert bg_disk.duration_sec == pytest.approx(dur, abs=0.5)
        assert sa_disk.stem_routing_summary == EXPECTED_STEM_LAYERS

        fake_llm = ScriptedDoc2LLM()
        monkeypatch.setattr(api, "_build_project_llm", lambda *_a, **_kw: fake_llm)
        res_p = runner.invoke(app, ["plan", "-p", str(proj.root)])
        assert res_p.exit_code == 0, res_p.output
        assert (proj.root / "manifest.json").is_file()

        manifest = Project.open(proj.root).load_manifest()
        assert manifest.visual_bible.escalation_anchor_sec is not None
        assert manifest.visual_bible.escalation_anchor_sec <= 90.0
        assert 2 <= len(manifest.visual_bible.dominant_hues) <= 3
        assert len({s.visual_setup for s in manifest.shots if s.visual_setup}) >= 4
        assert manifest.shots[0].start == pytest.approx(0.0, abs=0.05)
        assert manifest.shots[-1].end == pytest.approx(dur, abs=0.25)

    def test_t4_02_high_bpm_edm_early_048_drop_and_ostinato(self, tmp_path: Path) -> None:
        dur = 112.0
        bpm = 138.0
        mix = _synth_early_drop_late_climax(duration_sec=dur, early_drop_sec=48.0, climax_sec=96.0)
        drums = _synth_drums_stem(dur, bpm=bpm, swell_at=47.8)
        bass = _synth_bass_stem(
            dur, base_amp=0.05, impact_span=(48.0, 62.0), glide_span=(48.0, 48.4)
        )
        harmony = _synth_harmony_stem(
            dur, bpm=bpm, ostinato_span=(58.0, 82.0), riser_span=(42.0, 47.5)
        )
        stems = {
            "vocals": _synth_vocals_stem(dur, belt_span=(48.0, 62.0)),
            "drums": drums,
            "bass": bass,
            "harmony_fx": harmony,
        }
        stems = _apply_master_silence_gap(stems, 46.8, 47.4)
        proj = _build_e2e_project(
            tmp_path / "edm",
            title="EDM 138",
            mix_audio=mix,
            stems=stems,
            lyrics_text="[Verse 1]\nNeon pulse\n[Chorus 1]\nDrop at midnight\n",
            style_text="High energy EDM trance, 138 BPM.",
            bpm=bpm,
            video_style=VideoStyle.VISUAL,
        )
        _, analysis = api.analyze(proj.root)
        assert analysis.blind_gut is not None
        anchor_times = [a.timestamp_sec for a in analysis.blind_gut.emotional_gravity_anchors]
        assert any(abs(t - 48.0) <= 3.5 for t in anchor_times)
        _, manifest = api.plan(proj.root)
        assert manifest.visual_bible.escalation_anchor_sec is not None
        assert manifest.visual_bible.escalation_anchor_sec <= 90.0
        assert any(1 <= s.pre_beat_anticipation_frames <= 3 for s in manifest.shots)

    def test_t4_03_stripped_acoustic_ballad_warm_slow_asl(self, tmp_path: Path) -> None:
        dur = 98.0
        bpm = 76.0
        mix = _synth_warm_dry_stereo(dur)
        # Add wet tail at end for RT60 contrast.
        tail = _synth_impulse_reverb(12.0, rt60_sec=2.4, wet=True)
        mix[int(86.0 * SR_44K) :] = tail[: len(mix) - int(86.0 * SR_44K)]
        stems = {
            "vocals": _synth_vocals_stem(
                dur, breath_at=8.0, whisper_span=(10.0, 30.0), vibrato_span=(72.0, 76.0)
            ),
            "drums": np.zeros((int(dur * SR_44K), 2), dtype=np.float32),
            "bass": _synth_bass_stem(dur, base_amp=0.14),
            "harmony_fx": _synth_harmony_stem(dur, bpm=bpm, pad_amp=0.16, tail_at=92.0),
        }
        proj = _build_e2e_project(
            tmp_path / "ballad",
            title="Acoustic Ballad",
            mix_audio=mix,
            stems=stems,
            lyrics_text=(
                "[Verse 1]\nWhispered across the wooden floor\n"
                "[Bridge]\nHold the static until the glass gives way\n"
            ),
            style_text="Intimate stripped acoustic ballad, 76 BPM, warm analog tape.",
            bpm=bpm,
            word_timestamps=[
                {"word": "Whispered", "start": 10.0, "end": 12.0},
                {"word": "Hold", "start": 72.0, "end": 75.0},
            ],
        )
        _, analysis = api.analyze(proj.root)
        assert analysis.blind_gut is not None
        dsp = _as_dict(analysis.blind_gut.physical_temperature.dsp_profile)
        assert dsp["warmth_to_brightness_ratio"] > 0.5
        _, manifest = api.plan(proj.root)
        assert manifest.visual_bible.escalation_anchor_sec <= 90.0
        mean_asl = sum(s.duration for s in manifest.shots) / len(manifest.shots)
        assert mean_asl >= 2.0

    def test_t4_04_deliberately_subverted_metal_pastel_symmetry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dur = 102.0
        bpm = 146.0
        mix = _synth_cold_wet_rough_stereo(dur, rt60_sec=0.8)
        stems = {
            "vocals": _synth_vocals_stem(dur, belt_span=(12.0, 90.0)),
            "drums": _synth_drums_stem(dur, bpm=bpm, fill_spans=[(47.0, 48.0)]),
            "bass": _synth_bass_stem(dur, base_amp=0.28),
            "harmony_fx": _synth_harmony_stem(dur, bpm=bpm, pivot_at=60.0),
        }
        proj = _build_e2e_project(
            tmp_path / "metal_subvert",
            title="Pastel Metal",
            mix_audio=mix,
            stems=stems,
            lyrics_text="[Verse 1]\ndriving through the rain\n[Chorus 1]\nNeon glass\n",
            style_text="Aggressive heavy metal, 146 BPM, deliberate pastel symmetry subversion.",
            bpm=bpm,
            word_timestamps=[
                {"word": "driving", "start": 12.0, "end": 14.0},
                {"word": "Neon", "start": 48.0, "end": 50.0},
            ],
        )
        _, analysis = api.analyze(proj.root)
        assert analysis.blind_gut is not None
        dsp = _as_dict(analysis.blind_gut.physical_temperature.dsp_profile)
        assert dsp["psychoacoustic_roughness_asper"] > 0.0

        fake_llm = ScriptedDoc2LLM(
            literal_traps=["driving through the rain"],
            dominant_hues=["pastel pink", "mint green", "cream"],
            camera_physics="Locked symmetrical architectural dolly.",
            deliberate_subversion="Aggressive heavy metal shot in sun-drenched pastel symmetry.",
        )
        monkeypatch.setattr(api, "_build_project_llm", lambda *_a, **_kw: fake_llm)
        _, manifest = api.plan(proj.root)
        assert "pastel" in manifest.visual_bible.deliberate_subversion.lower()
        assert manifest.visual_bible.dominant_hues == ["pastel pink", "mint green", "cream"]
        assert "driving through the rain" in manifest.visual_bible.interpretation.literal_traps

    def test_t4_05_instrumental_mix_only_cpu_fallback_separation(self, tmp_path: Path) -> None:
        dur = 96.0
        bpm = 110.0
        mix = (
            _synth_drums_stem(dur, bpm=bpm, fill_spans=[(47.0, 48.0)])
            + _synth_bass_stem(dur, base_amp=0.08, impact_span=(48.0, 72.0), octave_jump_at=72.0)
            + _synth_harmony_stem(dur, bpm=bpm, ostinato_span=(20.0, 44.0))
        )
        proj = _build_e2e_project(
            tmp_path / "inst_mix_only",
            title="Instrumental Ostinato",
            mix_audio=mix,
            stems=None,
            lyrics_text="",
            style_text="Instrumental progressive electronic, 110 BPM.",
            bpm=bpm,
            video_style=VideoStyle.VISUAL,
        )
        _, analysis = api.analyze(proj.root)
        assert analysis.blind_gut is not None
        assert analysis.stem_autopsy is not None
        assert (proj.root / "blind_gut_profile.json").is_file()
        assert (proj.root / "stem_autopsy_events.json").is_file()
        _, manifest = api.plan(proj.root)
        assert all(s.type is not ShotType.LIPSYNC for s in manifest.shots)
        assert manifest.visual_bible.escalation_anchor_sec <= 90.0

    def test_t4_06_short_32s_vignette_e2e_clean(self, tmp_path: Path) -> None:
        dur = 32.0
        mix = _synth_warm_dry_stereo(dur)
        stems = {
            "vocals": _synth_vocals_stem(dur, breath_at=6.0),
            "drums": _synth_drums_stem(dur, bpm=120.0),
            "bass": _synth_bass_stem(dur, base_amp=0.10, impact_span=(16.0, 24.0)),
            "harmony_fx": _synth_harmony_stem(dur),
        }
        proj = _build_e2e_project(
            tmp_path / "vignette",
            title="Short Vignette",
            mix_audio=mix,
            stems=stems,
            lyrics_text="[Verse 1]\nHold the static\n",
            style_text="Short commercial pop vignette, 120 BPM.",
            bpm=120.0,
            word_timestamps=[{"word": "Hold", "start": 6.0, "end": 8.0}],
        )
        _, analysis = api.analyze(proj.root)
        assert analysis.blind_gut is not None
        assert analysis.stem_autopsy is not None
        _, manifest = api.plan(proj.root)
        assert manifest.shots
        assert manifest.duration == pytest.approx(dur, abs=0.2)
