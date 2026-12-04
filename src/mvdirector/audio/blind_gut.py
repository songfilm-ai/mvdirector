# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Stage 1 unimodal two-pass Blind Gut Pass (``blind_gut_profile.json``).

Strictly unimodal: operates ONLY on raw stereo audio (file path or NumPy array)
with zero lyrics, BPM metadata, stems, or genre tags. Implements:
- Pass 1 (causal, zero lookahead) and Pass 2 (non-causal global + full SSM)
- Module A: Physical Temperature (spectral, psychoacoustic, BS.1770-4, spatial/RT60, sensory axes)
- Module B: Emotional Center of Gravity (10 Hz salience curve + tension voids + gravity anchors)
- Module C: Multi-Feature SSM Fatigue Zones (Foote novelty, causal repetition density, decay)
"""

from __future__ import annotations

import inspect
import logging
import math
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

from mvdirector.audio import broadcast_qa as broadcast_qa_mod
from mvdirector.errors import MediaToolError
from mvdirector.models import (
    BlindGutProfile,
    DspProfile,
    EmotionalGravityAnchor,
    FatigueZone,
    PhysicalTemperature,
    SensoryCoordinates,
    TemperatureWindow,
)
from mvdirector.store import atomic_write, path_is_file

log = logging.getLogger(__name__)

# 24 Zwicker critical-band edges in Hz (0..24 Bark)
_BARK_EDGES_HZ = np.array(
    [
        20.0,
        100.0,
        200.0,
        300.0,
        400.0,
        510.0,
        630.0,
        770.0,
        920.0,
        1080.0,
        1270.0,
        1480.0,
        1720.0,
        2000.0,
        2320.0,
        2700.0,
        3150.0,
        3700.0,
        4400.0,
        5300.0,
        6400.0,
        7700.0,
        9500.0,
        12000.0,
        15500.0,
    ],
    dtype=np.float64,
)
_BARK_CENTERS = np.arange(24, dtype=np.float64) + 0.5
_BARK_G = np.where(
    _BARK_CENTERS <= 15.8,
    1.0,
    0.15 * np.exp(0.308 * np.maximum(0.0, _BARK_CENTERS - 15.8)) + 0.85,
)

# 12-item cross-modal sensory anchor bank mapped to the 4 bipolar sensory axes:
# (warm_to_cold, dry_to_wet, glossy_to_gritty, intimate_to_massive)
_SENSORY_ANCHOR_BANK: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("warm analog tape", (-0.80, -0.30, 0.35, -0.25)),
    ("velvet sub warmth", (-0.75, 0.25, -0.55, 0.45)),
    ("intimate dry room", (-0.30, -0.85, 0.15, -0.85)),
    ("clinical neon steel", (0.85, -0.15, -0.75, 0.20)),
    ("wet nocturnal concrete", (0.35, 0.80, 0.25, 0.50)),
    ("distant neon haze", (0.50, 0.85, -0.35, 0.35)),
    ("hollow cavern", (0.15, 0.90, 0.10, 0.70)),
    ("glossy chrome synth", (0.60, 0.20, -0.85, 0.30)),
    ("gritty overdriven rust", (-0.20, -0.20, 0.90, 0.65)),
    ("fragile acoustic glass", (0.25, -0.45, -0.40, -0.80)),
    ("massive stadium wall", (0.10, 0.65, 0.45, 0.95)),
    ("smoky amber lounge", (-0.70, 0.40, 0.20, -0.55)),
)

_MIN_AUDIO_SEC = 0.05
_SILENCE_PEAK_EPS = 1e-7
_SALENCE_SR = 10.0  # 10 Hz salience grid
_SALENCE_WEIGHTS = (0.28, 0.22, 0.18, 0.16, 0.16)


def _validate_sr(sr: int) -> int:
    if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or int(sr) <= 0:
        raise MediaToolError(f"Sample rate must be a positive integer, got {sr!r}.")
    return int(sr)


def analyze_blind_gut(
    audio_path: Path | str,
    *,
    sr: int = 44100,
    use_ml: bool = True,
) -> BlindGutProfile:
    """Run Stage 1 unimodal Blind Gut Pass on a stereo audio file.

    Accepts ONLY the audio path (plus optional target ``sr`` and ``use_ml`` flag);
    never accepts lyrics, BPM, stems, or genre metadata.
    """
    sr = _validate_sr(sr)
    if isinstance(audio_path, str) and "\x00" in audio_path:
        raise MediaToolError(f"Invalid audio path containing NUL byte: {audio_path!r}")
    path = Path(audio_path)
    if not path_is_file(path):
        raise MediaToolError(f"Audio file not found: {path}")

    stereo, file_sr = _load_stereo_file(path)
    if file_sr != sr and stereo.shape[0] > 0:
        stereo = _resample_stereo(stereo, file_sr, sr)
        target_sr = sr
    else:
        target_sr = file_sr if file_sr > 0 else sr

    return analyze_blind_gut_array(stereo, target_sr, use_ml=use_ml)


def analyze_blind_gut_array(
    audio: np.ndarray,
    sr: int,
    *,
    use_ml: bool = True,
) -> BlindGutProfile:
    """Run Stage 1 unimodal Blind Gut Pass on an in-memory audio array."""
    stereo, was_mono = _normalize_stereo(audio, sr)
    n_samples = stereo.shape[0]
    duration_sec = n_samples / float(sr)

    if (
        n_samples < max(64, int(round(_MIN_AUDIO_SEC * sr)))
        or float(np.max(np.abs(stereo))) < _SILENCE_PEAK_EPS
        or float(np.sqrt(np.mean(stereo * stereo))) < _SILENCE_PEAK_EPS
    ):
        phase_default = 1.0 if was_mono else 0.0
        return BlindGutProfile(
            pass_type="unimodal_blind_gut_pass",
            duration_sec=round(duration_sec, 3),
            physical_temperature=PhysicalTemperature(
                dsp_profile=DspProfile(
                    integrated_lufs=-70.0,
                    phase_correlation=phase_default,
                ),
                sensory_coordinates=SensoryCoordinates(),
                clap_semantic_anchors=_rank_sensory_anchors(SensoryCoordinates()),
                windowed_trajectories=[],
            ),
            emotional_gravity_anchors=[],
            fatigue_zones=[],
        )

    # Module A: Physical Temperature
    physical_temp, bark_ctx = _compute_physical_temperature(stereo, sr, use_ml=use_ml)

    # Module B: Emotional Center of Gravity (Pass 1 causal + Pass 2 non-causal)
    anchors, z_salience_10hz = _compute_emotional_gravity(stereo, sr, duration_sec)

    # Module C: SSM Fatigue Zones
    fatigue_zones = _compute_fatigue_zones(stereo, sr, duration_sec, z_salience_10hz, bark_ctx)

    return BlindGutProfile(
        pass_type="unimodal_blind_gut_pass",
        duration_sec=round(duration_sec, 3),
        physical_temperature=physical_temp,
        emotional_gravity_anchors=anchors,
        fatigue_zones=fatigue_zones,
    )


def write_blind_gut_profile(profile: BlindGutProfile, out_path: Path) -> Path:
    """Atomically write ``blind_gut_profile.json`` to ``out_path``."""
    if out_path.is_symlink():
        raise MediaToolError(f"Refusing to write blind gut profile to symlink: {out_path}")
    if out_path.is_dir():
        raise MediaToolError(f"Refusing to write blind gut profile to directory: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(out_path, profile.model_dump_json(indent=2) + "\n")
    return out_path


# --------------------------------------------------------------------------- I/O & normalization


def _load_stereo_file(path: Path) -> tuple[np.ndarray, int]:
    try:
        return _read_soundfile_stereo(path)
    except sf.LibsndfileError:
        from mvdirector import media

        with tempfile.TemporaryDirectory(prefix="mvd_bg_") as tmp:
            wav_path = media.transcode_to_wav(path, Path(tmp) / "audio.wav")
            try:
                return _read_soundfile_stereo(wav_path)
            except (sf.LibsndfileError, OSError) as exc:
                raise MediaToolError(f"Could not read audio file {path}: {exc}") from exc
    except OSError as exc:
        raise MediaToolError(f"Could not read audio file {path}: {exc}") from exc


def _read_soundfile_stereo(path: Path) -> tuple[np.ndarray, int]:
    with sf.SoundFile(str(path)) as handle:
        file_sr = int(handle.samplerate)
        data = handle.read(dtype="float64", always_2d=True)
    return data, file_sr


def _resample_stereo(stereo: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or stereo.shape[0] == 0:
        return stereo
    try:
        import soxr

        resampled = soxr.resample(stereo, src_sr, dst_sr, quality="HQ")
        return np.asarray(resampled, dtype=np.float64)
    except ImportError:
        g = math.gcd(src_sr, dst_sr)
        up = dst_sr // g
        down = src_sr // g
        return np.asarray(
            signal.resample_poly(stereo, up, down, axis=0),
            dtype=np.float64,
        )


def _normalize_stereo(audio: np.ndarray, sr: int) -> tuple[np.ndarray, bool]:
    _validate_sr(sr)
    arr = np.asarray(audio)
    if arr.ndim == 0 or arr.ndim > 2:
        raise MediaToolError(
            f"Expected 1D or 2D audio array, got shape {arr.shape} (ndim={arr.ndim})."
        )
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float64), True

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), info.max))
        arr_f = arr.astype(np.float64) / scale
    else:
        arr_f = np.asarray(arr, dtype=np.float64)

    was_mono = False
    if arr_f.ndim == 1:
        stereo = np.column_stack([arr_f, arr_f])
        was_mono = True
    else:
        # Handle channels-first shapes like (1, N) or (2, N)
        if arr_f.shape[0] <= 8 and arr_f.shape[1] > arr_f.shape[0]:
            arr_f = arr_f.T
        n_ch = arr_f.shape[1]
        if n_ch == 0:
            return np.zeros((0, 2), dtype=np.float64), True
        if n_ch == 1:
            stereo = np.column_stack([arr_f[:, 0], arr_f[:, 0]])
            was_mono = True
        elif n_ch == 2:
            stereo = arr_f
        elif n_ch >= 5:
            # ITU-style 5.x stereo downmix: L_out = L + 0.707*C + 0.707*Ls
            c = 0.7071067811865476 * arr_f[:, 2]
            if n_ch >= 6:
                ls = 0.7071067811865476 * arr_f[:, 4]
                rs = 0.7071067811865476 * arr_f[:, 5]
            else:
                ls = 0.7071067811865476 * arr_f[:, 3]
                rs = 0.7071067811865476 * arr_f[:, 4]
            stereo = np.column_stack([arr_f[:, 0] + c + ls, arr_f[:, 1] + c + rs])
        else:
            stereo = arr_f[:, :2]

    if not np.all(np.isfinite(stereo)):
        n_bad = int(np.sum(~np.isfinite(stereo)))
        log.warning("Replaced %d non-finite sample(s) with 0.0 in Blind Gut Pass.", n_bad)
        stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0)

    return np.ascontiguousarray(stereo, dtype=np.float64), was_mono


# --------------------------------------------------------------------------- Module A


def _compute_physical_temperature(
    stereo: np.ndarray,
    sr: int,
    *,
    use_ml: bool,
) -> tuple[PhysicalTemperature, dict[str, Any]]:
    n_samples = stereo.shape[0]
    duration_sec = n_samples / float(sr)
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])

    # STFT spectral features
    n_fft = min(4096, 1 << int(math.floor(math.log2(max(256, min(n_samples, 4096))))))
    n_fft = max(256, n_fft)
    hop = max(64, n_fft // 4)
    stft_mag = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop, window="hann"))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    power = stft_mag * stft_mag
    frame_times = librosa.frames_to_time(np.arange(stft_mag.shape[1]), sr=sr, hop_length=hop)

    frame_rms = np.sqrt(np.mean(power, axis=0))
    max_rms = float(np.max(frame_rms)) if frame_rms.size else 0.0
    active = frame_rms > 0.01 * max_rms if max_rms > 0.0 else np.ones_like(frame_rms, dtype=bool)
    if not np.any(active):
        active = np.ones_like(frame_rms, dtype=bool)

    centroids = librosa.feature.spectral_centroid(S=stft_mag, sr=sr)[0]
    rolloffs = librosa.feature.spectral_rolloff(S=stft_mag, sr=sr, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(S=stft_mag + 1e-12)[0]

    centroid_mean = float(np.mean(centroids[active]))
    rolloff_mean = float(np.mean(rolloffs[active]))
    flatness_mean = float(np.mean(flatness[active]))
    slope_mean = _spectral_slope(stft_mag[:, active], freqs, sr)
    hf_ratio = _band_energy_ratio(power[:, active], freqs, 4000.0, sr * 0.5)
    sub_ratio = _band_energy_ratio(power[:, active], freqs, 20.0, 120.0)
    w2b_ratio = _warmth_to_brightness(power[:, active], freqs)

    # Parseval-normalized Bark loudness & sharpness + 24-band Butterworth roughness
    bark_spec = _bark_spectral_metrics(power, freqs, n_fft, active)
    zwicker_sone = bark_spec["zwicker_sone"]
    sharpness_acum = bark_spec["sharpness_acum"]

    roughness_env_ctx = _compute_bark_roughness_envelopes(mono, sr)
    roughness_asper = _roughness_from_envelopes(roughness_env_ctx, 0, roughness_env_ctx["n_env"])

    # Optional MoSQITo override (if installed and ML/heavy MIR hooks enabled)
    mosqito_metrics = _try_mosqito_metrics(mono, sr) if use_ml else None
    if mosqito_metrics is not None:
        zwicker_sone, sharpness_acum, roughness_asper = mosqito_metrics

    # Dynamic density: LUFS, LRA, crest factor
    integrated_lufs = _compute_integrated_lufs(stereo, sr)
    lra_lu, k_weighted, ch_weights = _compute_lra_and_kweighted(stereo, sr)
    peak_amp = float(np.max(np.abs(stereo)))
    rms_all = float(np.sqrt(np.mean(stereo * stereo)))
    crest_db = (
        0.0
        if peak_amp <= 1e-12
        else max(0.0, float(20.0 * math.log10(peak_amp / (rms_all + 1e-12))))
    )

    # Spatial & room envelope
    ms_ratio, phase_corr = _spatial_metrics(stereo)
    rt60_sec = _try_blind_rt60(mono, sr) if use_ml else None
    if rt60_sec is None:
        rt60_sec = _estimate_rt60_scipy(mono, sr, ms_ratio)

    dsp_profile = DspProfile(
        spectral_centroid_hz_mean=round(centroid_mean, 2),
        warmth_to_brightness_ratio=round(w2b_ratio, 4),
        psychoacoustic_roughness_asper=round(roughness_asper, 4),
        psychoacoustic_sharpness_acum=round(sharpness_acum, 4),
        estimated_rt60_sec=round(rt60_sec, 4),
        stereo_width_mid_side_ratio=round(ms_ratio, 4),
        integrated_lufs=round(integrated_lufs, 3),
        crest_factor_db=round(crest_db, 3),
        spectral_rolloff_hz_mean=round(rolloff_mean, 2),
        spectral_slope=round(slope_mean, 4),
        high_freq_energy_ratio=round(_clamp01(hf_ratio), 4),
        zwicker_loudness_sone=round(zwicker_sone, 3),
        loudness_range_lu=round(lra_lu, 3),
        phase_correlation=round(float(np.clip(phase_corr, -1.0, 1.0)), 4),
    )

    # Windowed trajectories (8s non-overlapping, merge <2s tail)
    windows = _compute_temperature_windows(
        stereo=stereo,
        sr=sr,
        duration_sec=duration_sec,
        k_weighted=k_weighted,
        ch_weights=ch_weights,
        frame_times=frame_times,
        power=power,
        freqs=freqs,
        centroids=centroids,
        n_fft=n_fft,
        roughness_env_ctx=roughness_env_ctx,
    )

    # Bipolar sensory coordinates
    sensory = _project_sensory_coordinates(
        centroid=centroid_mean,
        sharpness=sharpness_acum,
        hf_ratio=hf_ratio,
        w2b=w2b_ratio,
        rt60=rt60_sec,
        ms_ratio=ms_ratio,
        phase_corr=phase_corr,
        roughness=roughness_asper,
        flatness=flatness_mean,
        lufs=integrated_lufs,
        sub_ratio=sub_ratio,
        crest_db=crest_db,
    )

    clap_anchors: list[str] | None = None
    if use_ml:
        clap_result = _try_clap_projection(mono, sr, sensory)
        if clap_result is not None:
            sensory, clap_anchors = clap_result

    if clap_anchors is None:
        clap_anchors = _rank_sensory_anchors(sensory)

    physical_temp = PhysicalTemperature(
        dsp_profile=dsp_profile,
        sensory_coordinates=sensory,
        clap_semantic_anchors=clap_anchors,
        windowed_trajectories=windows,
    )
    ctx = {
        "stft_power": power,
        "freqs": freqs,
        "frame_times": frame_times,
        "centroids": centroids,
        "mono": mono,
    }
    return physical_temp, ctx


def _spectral_slope(mag_active: np.ndarray, freqs: np.ndarray, sr: int) -> float:
    max_f = min(16000.0, 0.48 * sr)
    mask = (freqs >= 20.0) & (freqs <= max_f)
    if int(np.sum(mask)) < 2 or mag_active.size == 0:
        return 0.0
    mean_mag = np.mean(mag_active[mask], axis=1)
    y = 20.0 * np.log10(mean_mag + 1e-8)
    x = freqs[mask] / 1000.0
    x_c = x - np.mean(x)
    denom = float(np.sum(x_c * x_c))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(x_c * (y - np.mean(y))) / denom)


def _band_energy_ratio(power: np.ndarray, freqs: np.ndarray, lo_hz: float, hi_hz: float) -> float:
    total = float(np.sum(power))
    if total <= 1e-18 or hi_hz <= lo_hz:
        return 0.0
    mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    if not np.any(mask):
        return 0.0
    return float(np.sum(power[mask]) / (total + 1e-18))


def _warmth_to_brightness(power: np.ndarray, freqs: np.ndarray) -> float:
    total = float(np.sum(power))
    if total <= 1e-18:
        return 1.0
    warm_mask = (freqs >= 150.0) & (freqs <= 500.0)
    bright_mask = (freqs >= 3000.0) & (freqs <= 8000.0)
    e_warm = float(np.sum(power[warm_mask])) if np.any(warm_mask) else 0.0
    e_bright = float(np.sum(power[bright_mask])) if np.any(bright_mask) else 0.0
    ratio = (e_warm + 1e-6 * total) / (max(e_bright, 1e-3 * total) + 1e-12)
    return float(np.clip(ratio, 0.0, 100.0))


def _bark_spectral_metrics(
    power: np.ndarray,
    freqs: np.ndarray,
    n_fft: int,
    active_mask: np.ndarray,
) -> dict[str, float]:
    if power.size == 0:
        return {"zwicker_sone": 0.0, "sharpness_acum": 0.0}
    win = np.hanning(n_fft)
    parseval = 2.0 / (n_fft * float(np.sum(win * win)) + 1e-12)
    p_norm = power * parseval
    p_active = p_norm[:, active_mask] if np.any(active_mask) else p_norm

    band_energy = np.zeros((24, p_active.shape[1]), dtype=np.float64)
    for b in range(24):
        mask = (freqs >= _BARK_EDGES_HZ[b]) & (freqs < _BARK_EDGES_HZ[b + 1])
        if np.any(mask):
            band_energy[b] = np.sum(p_active[mask], axis=0)

    active_bins = band_energy > 1e-8
    specific = np.zeros_like(band_energy)
    specific[active_bins] = (band_energy[active_bins] / 1e-6) ** 0.23
    zwicker_sone = float(np.mean(np.sum(specific, axis=0)))
    mean_spec = np.mean(specific, axis=1)
    denom = float(np.sum(mean_spec))
    if denom <= 1e-9:
        sharpness = 0.0
    else:
        sharpness = float(0.11 * np.sum(mean_spec * _BARK_G * _BARK_CENTERS) / denom)
    return {
        "zwicker_sone": max(0.0, zwicker_sone),
        "sharpness_acum": max(0.0, sharpness),
    }


def _compute_bark_roughness_envelopes(mono: np.ndarray, sr: int) -> dict[str, Any]:
    nyq = 0.5 * sr
    decim = max(1, sr // 500)
    env_sr = sr / float(decim)
    n_env = max(1, mono.shape[0] // decim)
    trimmed = mono[: n_env * decim] if decim > 1 else mono

    mod_hi = min(140.0, 0.45 * env_sr)
    use_mod_bp = mod_hi > 30.0 and n_env > 16
    sos_mod = (
        signal.butter(2, [25.0, mod_hi], btype="bandpass", fs=env_sr, output="sos")
        if use_mod_bp
        else None
    )

    band_envs: list[np.ndarray] = []
    band_mods: list[np.ndarray] = []
    for b in range(24):
        lo = float(_BARK_EDGES_HZ[b])
        hi = float(_BARK_EDGES_HZ[b + 1])
        if hi >= 0.96 * nyq or lo >= 0.90 * nyq or hi <= lo * 1.02:
            continue
        sos_bp = signal.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
        filtered = signal.sosfilt(sos_bp, trimmed)
        env = np.abs(filtered).reshape(n_env, decim).mean(axis=1) if decim > 1 else np.abs(filtered)
        mod = signal.sosfilt(sos_mod, env) if sos_mod is not None else env - np.mean(env)
        band_envs.append(env)
        band_mods.append(mod)

    return {
        "env_sr": env_sr,
        "n_env": n_env,
        "band_envs": band_envs,
        "band_mods": band_mods,
    }


def _roughness_from_envelopes(ctx: dict[str, Any], start_idx: int, end_idx: int) -> float:
    band_envs: list[np.ndarray] = ctx["band_envs"]
    band_mods: list[np.ndarray] = ctx["band_mods"]
    env_sr: float = ctx["env_sr"]
    if not band_envs or end_idx <= start_idx:
        return 0.0

    # Skip up to 0.2s initial filter transient when the slice is long enough
    skip = min(int(round(0.2 * env_sr)), max(0, (end_idx - start_idx) // 4))
    lo = start_idx + skip
    hi = end_idx
    if hi - lo < 8:
        lo = start_idx

    weighted_sum = 0.0
    weight_total = 0.0
    for env, mod in zip(band_envs, band_mods):
        e_seg = env[lo:hi]
        m_seg = mod[lo:hi]
        e_mean = float(np.mean(e_seg))
        e_rms = float(np.sqrt(np.mean(e_seg * e_seg)))
        if e_rms < 1e-6 or e_mean < 1e-7:
            continue
        mod_depth = float(np.sqrt(np.mean(m_seg * m_seg))) / (e_mean + 1e-9)
        w = e_rms**0.46
        weighted_sum += w * min(1.5, mod_depth)
        weight_total += w

    if weight_total <= 1e-12:
        return 0.0
    return max(0.0, float(1.4 * weighted_sum / weight_total))


def _try_mosqito_metrics(mono: np.ndarray, sr: int) -> tuple[float, float, float] | None:
    try:
        from mosqito import sq_metrics  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        sig_48 = _resample_stereo(mono[:, None], sr, 48000)[:, 0] if sr != 48000 else mono
        max_len = 30 * 48000
        if sig_48.shape[0] > max_len:
            start = (sig_48.shape[0] - max_len) // 2
            sig_48 = sig_48[start : start + max_len]
        n_total, n_spec, _ = sq_metrics.loudness_zwst(sig_48, 48000, field_type="free")
        sharp = sq_metrics.sharpness_din_from_loudness(n_total, n_spec, weighting="din")
        r_total, _, _, _ = sq_metrics.roughness_dw(sig_48, 48000, overlap=0.0)
        sone_val = float(np.mean(n_total))
        sharp_val = float(np.mean(sharp))
        rough_val = float(np.mean(r_total))
        if all(math.isfinite(v) and v >= 0.0 for v in (sone_val, sharp_val, rough_val)):
            return sone_val, sharp_val, rough_val
    except Exception as exc:  # noqa: BLE001
        log.debug("MoSQITo hook failed; using SciPy fallback: %s", exc)
    return None


def _compute_integrated_lufs(stereo: np.ndarray, sr: int) -> float:
    if sr >= 8000:
        try:
            import pyloudnorm as pyln  # type: ignore[import-not-found]

            meter = pyln.Meter(sr)
            if stereo.shape[0] >= max(1, int(round(0.400 * sr))):
                lufs = float(meter.integrated_loudness(stereo))
                if math.isfinite(lufs):
                    return max(-70.0, lufs)
        except Exception as exc:  # noqa: BLE001
            log.debug("pyloudnorm hook unavailable/failed; using broadcast_qa fallback: %s", exc)
    return float(broadcast_qa_mod.integrated_lufs(stereo, sr))


def _compute_lra_and_kweighted(stereo: np.ndarray, sr: int) -> tuple[float, np.ndarray, np.ndarray]:
    weighted = broadcast_qa_mod._k_weight(stereo, sr)
    ch_weights = broadcast_qa_mod._channel_weights(stereo.shape[1])

    n_samples = weighted.shape[0]
    win_len = min(n_samples, max(1, int(round(3.0 * sr))))
    hop_len = max(1, int(round(0.5 * sr)))
    if n_samples <= win_len:
        return 0.0, weighted, ch_weights

    n_blocks = 1 + (n_samples - win_len) // hop_len
    powers = np.empty(n_blocks, dtype=np.float64)
    for idx in range(n_blocks):
        seg = weighted[idx * hop_len : idx * hop_len + win_len]
        powers[idx] = float(np.sum(np.mean(seg * seg, axis=0) * ch_weights))

    abs_thresh = 10.0 ** ((-70.0 + 0.691) / 10.0)
    above_abs = powers[powers > abs_thresh]
    if above_abs.size < 2:
        return 0.0, weighted, ch_weights
    rel_thresh = float(np.mean(above_abs)) * (10.0 ** (-20.0 / 10.0))
    gated = above_abs[above_abs > rel_thresh]
    if gated.size < 2:
        return 0.0, weighted, ch_weights
    lufs_vals = -0.691 + 10.0 * np.log10(np.maximum(gated, 1e-12))
    lra = max(0.0, float(np.percentile(lufs_vals, 95.0) - np.percentile(lufs_vals, 10.0)))
    return lra, weighted, ch_weights


def _spatial_metrics(stereo: np.ndarray) -> tuple[float, float]:
    left = stereo[:, 0]
    right = stereo[:, 1]
    inv_sqrt2 = 0.7071067811865476
    mid = (left + right) * inv_sqrt2
    side = (left - right) * inv_sqrt2
    rms_mid = float(np.sqrt(np.mean(mid * mid)))
    rms_side = float(np.sqrt(np.mean(side * side)))
    ms_ratio = min(2.0, rms_side / max(rms_mid, 1e-9))

    norm_lr = math.sqrt(float(np.sum(left * left)) * float(np.sum(right * right)))
    if norm_lr <= 1e-12:
        phase_corr = 1.0 if rms_side <= 1e-9 else 0.0
    else:
        phase_corr = float(np.clip(float(np.sum(left * right)) / norm_lr, -1.0, 1.0))
    return ms_ratio, phase_corr


def _try_blind_rt60(mono: np.ndarray, sr: int) -> float | None:
    try:
        import blind_rt60  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        max_len = 20 * sr
        if mono.shape[0] > max_len:
            start = (mono.shape[0] - max_len) // 2
            seg = mono[start : start + max_len]
        else:
            seg = mono
        estimator_cls = getattr(blind_rt60, "BlindRT60", None)
        if callable(estimator_cls) and sr >= 4000:
            est = estimator_cls(fs=min(8000, sr))
            val = float(est.estimate(np.asarray(seg, dtype=np.float64), sr))
            if math.isfinite(val) and 0.02 <= val <= 10.0:
                return val
        for fn_name in ("estimate_rt60", "blind_rt60", "rt60"):
            fn = getattr(blind_rt60, fn_name, None)
            if callable(fn):
                val = float(fn(seg, sr))
                if math.isfinite(val) and 0.02 <= val <= 10.0:
                    return val
    except Exception as exc:  # noqa: BLE001
        log.debug("blind_rt60 hook failed; using SciPy fallback: %s", exc)
    return None


def _estimate_rt60_scipy(mono: np.ndarray, sr: int, ms_ratio: float) -> float:
    hi = min(4000.0, 0.45 * sr)
    lo = 250.0
    if hi <= lo + 50.0 or mono.shape[0] < int(0.15 * sr):
        return float(np.clip(0.20 + 0.5 * ms_ratio, 0.10, 2.0))

    sos = signal.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
    bp = signal.sosfilt(sos, mono)

    frame_len = max(1, int(round(0.010 * sr)))  # 10 ms envelope
    n_frames = bp.shape[0] // frame_len
    if n_frames < 10:
        return float(np.clip(0.20 + 0.5 * ms_ratio, 0.10, 2.0))
    env = np.sqrt(np.mean(bp[: n_frames * frame_len].reshape(n_frames, frame_len) ** 2, axis=1))
    env_db = 20.0 * np.log10(np.maximum(env, 1e-10))
    env_db -= float(np.max(env_db))

    min_dist = max(3, int(round(0.25 / 0.010)))
    peaks, _ = signal.find_peaks(env_db, height=-25.0, distance=min_dist)

    rt60_estimates: list[float] = []
    weights: list[float] = []
    dt = frame_len / float(sr)
    for pk in peaks:
        # Walk monotonic downward decay (allowing tiny 0.5 dB ripple)
        end = int(pk) + 1
        while end < n_frames and env_db[end] <= env_db[end - 1] + 0.5 and env_db[end] > -60.0:
            end += 1
        seg_len = end - int(pk)
        drop_db = float(env_db[int(pk)] - env_db[end - 1])
        if not ((seg_len >= 4 and drop_db >= 12.0) or (seg_len >= 8 and drop_db >= 6.0)):
            continue
        t = np.arange(seg_len, dtype=np.float64) * dt
        y = env_db[int(pk) : end]
        t_c = t - np.mean(t)
        y_c = y - np.mean(y)
        denom = float(np.sum(t_c * t_c))
        if denom <= 1e-12:
            continue
        slope = float(np.sum(t_c * y_c) / denom)
        if slope > -5.0:
            continue
        ss_tot = float(np.sum(y_c * y_c))
        if ss_tot <= 1e-9:
            continue
        y_hat = np.mean(y) + slope * t_c
        r2 = 1.0 - float(np.sum((y - y_hat) ** 2)) / ss_tot
        if r2 >= 0.70:
            est = float(np.clip(-60.0 / slope, 0.05, 6.0))
            rt60_estimates.append(est)
            weights.append(drop_db * r2)

    if rt60_estimates:
        w_arr = np.asarray(weights, dtype=np.float64)
        e_arr = np.asarray(rt60_estimates, dtype=np.float64)
        return float(np.sum(w_arr * e_arr) / np.sum(w_arr))

    # Modulation-spectrum decay fallback for continuous pads / dry tones
    env_sr = 1.0 / dt
    if n_frames >= 32 and env_sr > 35.0:
        spec = np.abs(np.fft.rfft(env - np.mean(env))) ** 2
        mod_freqs = np.fft.rfftfreq(n_frames, d=dt)
        low_mod = float(np.sum(spec[(mod_freqs >= 0.5) & (mod_freqs <= 3.0)]))
        high_mod = float(np.sum(spec[(mod_freqs >= 4.0) & (mod_freqs <= 16.0)]))
        mod_ratio = low_mod / (low_mod + high_mod + 1e-12)
    else:
        mod_ratio = 0.3

    # Keep dry mono signals low (~0.20s) while wet wide signals climb smoothly
    wetness = 0.55 * min(1.0, ms_ratio / 0.8) + 0.45 * mod_ratio * min(1.0, 0.25 + ms_ratio)
    return float(np.clip(0.15 + 1.8 * wetness, 0.15, 2.5))


def _compute_temperature_windows(
    *,
    stereo: np.ndarray,
    sr: int,
    duration_sec: float,
    k_weighted: np.ndarray,
    ch_weights: np.ndarray,
    frame_times: np.ndarray,
    power: np.ndarray,
    freqs: np.ndarray,
    centroids: np.ndarray,
    n_fft: int,
    roughness_env_ctx: dict[str, Any],
) -> list[TemperatureWindow]:
    if duration_sec <= 0.0:
        return []
    win_sec = 8.0
    if duration_sec <= win_sec:
        bounds = [(0.0, duration_sec)]
    else:
        bounds = []
        t = 0.0
        while t < duration_sec:
            nxt = min(duration_sec, t + win_sec)
            if duration_sec - nxt < 2.0 and nxt < duration_sec:
                nxt = duration_sec
            bounds.append((t, nxt))
            t = nxt

    env_sr = float(roughness_env_ctx["env_sr"])
    n_env = int(roughness_env_ctx["n_env"])
    n_samples = stereo.shape[0]
    windows: list[TemperatureWindow] = []
    for start_s, end_s in bounds:
        if end_s <= start_s:
            continue
        s_idx = max(0, min(n_samples - 1, int(round(start_s * sr))))
        e_idx = max(s_idx + 1, min(n_samples, int(round(end_s * sr))))
        seg_stereo = stereo[s_idx:e_idx]

        # Spectral frame slice
        f_mask = (frame_times >= start_s) & (frame_times <= end_s)
        if not np.any(f_mask):
            nearest = int(np.argmin(np.abs(frame_times - 0.5 * (start_s + end_s))))
            f_mask = np.zeros(frame_times.shape[0], dtype=bool)
            f_mask[nearest] = True

        w_power = power[:, f_mask]
        w_centroid = float(np.mean(centroids[f_mask]))
        w_w2b = _warmth_to_brightness(w_power, freqs)
        w_bark = _bark_spectral_metrics(
            w_power, freqs, n_fft, np.ones(w_power.shape[1], dtype=bool)
        )

        env_s = max(0, min(n_env - 1, int(round(start_s * env_sr))))
        env_e = max(env_s + 1, min(n_env, int(round(end_s * env_sr))))
        w_rough = _roughness_from_envelopes(roughness_env_ctx, env_s, env_e)

        seg_kw = k_weighted[s_idx:e_idx]
        kw_pow = float(np.sum(np.mean(seg_kw * seg_kw, axis=0) * ch_weights))
        w_lufs = -70.0 if kw_pow <= 1e-12 else max(-70.0, -0.691 + 10.0 * math.log10(kw_pow))

        w_peak = float(np.max(np.abs(seg_stereo)))
        w_rms = float(np.sqrt(np.mean(seg_stereo * seg_stereo)))
        w_crest = (
            0.0 if w_peak <= 1e-12 else max(0.0, float(20.0 * math.log10(w_peak / (w_rms + 1e-12))))
        )
        w_ms, w_corr = _spatial_metrics(seg_stereo)

        windows.append(
            TemperatureWindow(
                start_sec=round(start_s, 3),
                end_sec=round(end_s, 3),
                spectral_centroid_hz=round(w_centroid, 2),
                warmth_to_brightness_ratio=round(w_w2b, 4),
                roughness_asper=round(w_rough, 4),
                sharpness_acum=round(w_bark["sharpness_acum"], 4),
                short_term_lufs=round(w_lufs, 3),
                crest_factor_db=round(w_crest, 3),
                stereo_width_mid_side_ratio=round(w_ms, 4),
                phase_correlation=round(float(np.clip(w_corr, -1.0, 1.0)), 4),
            )
        )
    return windows


def _project_sensory_coordinates(
    *,
    centroid: float,
    sharpness: float,
    hf_ratio: float,
    w2b: float,
    rt60: float,
    ms_ratio: float,
    phase_corr: float,
    roughness: float,
    flatness: float,
    lufs: float,
    sub_ratio: float,
    crest_db: float,
) -> SensoryCoordinates:
    temp = math.tanh(
        0.45 * ((centroid - 1800.0) / 1200.0)
        + 0.30 * ((sharpness - 1.3) / 0.7)
        + 0.25 * ((hf_ratio - 0.16) / 0.14)
        - 0.35 * math.log(max(w2b, 1e-3))
    )
    space = math.tanh(
        0.70 * ((rt60 - 0.70) / 0.85)
        + 0.50 * ((ms_ratio - 0.32) / 0.35)
        + 0.30 * ((1.0 - phase_corr - 0.20) / 0.50)
    )
    texture = math.tanh(0.90 * ((roughness - 0.18) / 0.25) + 0.50 * ((flatness - 0.12) / 0.14))
    scale = math.tanh(
        0.50 * ((lufs + 16.0) / 7.5)
        + 0.35 * ((sub_ratio - 0.15) / 0.15)
        - 0.30 * ((crest_db - 11.5) / 5.5)
        + 0.30 * ((ms_ratio - 0.30) / 0.45)
    )
    return SensoryCoordinates(
        temperature_warm_to_cold=round(float(np.clip(temp, -1.0, 1.0)), 4),
        space_dry_to_wet=round(float(np.clip(space, -1.0, 1.0)), 4),
        texture_glossy_to_gritty=round(float(np.clip(texture, -1.0, 1.0)), 4),
        scale_intimate_to_massive=round(float(np.clip(scale, -1.0, 1.0)), 4),
    )


def _rank_sensory_anchors(coords: SensoryCoordinates, top_k: int = 3) -> list[str]:
    vec = np.array(
        [
            coords.temperature_warm_to_cold,
            coords.space_dry_to_wet,
            coords.texture_glossy_to_gritty,
            coords.scale_intimate_to_massive,
        ],
        dtype=np.float64,
    )
    scored: list[tuple[float, str]] = []
    for label, proto in _SENSORY_ANCHOR_BANK:
        p = np.asarray(proto, dtype=np.float64)
        dist = float(np.linalg.norm(vec - p))
        scored.append((dist, label))
    scored.sort(key=lambda item: item[0])
    return [label for _, label in scored[:top_k]]


def _load_clap_from_pretrained(cls_obj: Any, model_id: str) -> Any:
    try:
        sig = inspect.signature(cls_obj.from_pretrained)
        accepts_local_only = "local_files_only" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_local_only = False
    if accepts_local_only:
        # local_files_only does not stop transformers' safetensors auto-conversion: with a cached
        # `.bin` checkpoint it starts a background thread that queries the Hub on every load and
        # resolves weights from the conversion bot's unmerged `refs/pr/N` revision. The CLAP pass
        # is meant to be cache-only, so turn that off (an explicit user setting still wins).
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        try:
            return cls_obj.from_pretrained(model_id, local_files_only=True)
        except TypeError:
            # Mock or legacy from_pretrained that rejects local_files_only; retry without it.
            pass
    return cls_obj.from_pretrained(model_id)


def _try_clap_projection(
    mono: np.ndarray, sr: int, dsp_coords: SensoryCoordinates
) -> tuple[SensoryCoordinates, list[str]] | None:
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import ClapModel, ClapProcessor  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        model_id = "laion/clap-htsat-unfused"
        processor = _load_clap_from_pretrained(ClapProcessor, model_id)
        model = _load_clap_from_pretrained(ClapModel, model_id)
        if hasattr(model, "eval"):
            model.eval()

        audio_48 = _resample_stereo(mono[:, None], sr, 48000)[:, 0] if sr != 48000 else mono
        chunk_len = 10 * 48000
        chunks = [
            audio_48[i : i + chunk_len] for i in range(0, max(1, audio_48.shape[0]), chunk_len)
        ][:6]

        prompts = [
            "warm analog organic sound",
            "cold sterile metallic sound",
            "claustrophobic dry close room",
            "expansive wet cavernous reverb",
            "glossy smooth synthetic polish",
            "gritty distorted rough texture",
            "intimate fragile sparse whisper",
            "massive aggressive heavy wall of sound",
            *[label for label, _ in _SENSORY_ANCHOR_BANK],
        ]
        audio_chunks = [np.asarray(c, dtype=np.float32) for c in chunks]
        audio_key = "audios"
        proc_kwargs: dict[str, Any] = {
            "text": prompts,
            "sampling_rate": 48000,
            "return_tensors": "pt",
        }
        try:
            proc_sig = inspect.signature(processor)
            if "audio" in proc_sig.parameters and "audios" not in proc_sig.parameters:
                audio_key = "audio"
            if "padding" in proc_sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in proc_sig.parameters.values()
            ):
                proc_kwargs["padding"] = True
        except (TypeError, ValueError):
            # Callables without introspectable signatures (e.g. C extensions) keep default kwargs.
            pass
        proc_kwargs[audio_key] = audio_chunks
        inputs = processor(**proc_kwargs)
        with torch.no_grad():
            outputs = model(**inputs)
        logits = outputs.logits_per_audio
        mean_scores = np.asarray(logits.mean(dim=0).detach().cpu().numpy(), dtype=np.float64)

        def _bipolar(pos_idx: int, neg_idx: int) -> float:
            diff = float(mean_scores[pos_idx] - mean_scores[neg_idx])
            return float(math.tanh(diff))

        clap_temp = _bipolar(1, 0)
        clap_space = _bipolar(3, 2)
        clap_tex = _bipolar(5, 4)
        clap_scale = _bipolar(7, 6)

        blended = SensoryCoordinates(
            temperature_warm_to_cold=round(
                float(
                    np.clip(0.65 * dsp_coords.temperature_warm_to_cold + 0.35 * clap_temp, -1, 1)
                ),
                4,
            ),
            space_dry_to_wet=round(
                float(np.clip(0.65 * dsp_coords.space_dry_to_wet + 0.35 * clap_space, -1, 1)),
                4,
            ),
            texture_glossy_to_gritty=round(
                float(np.clip(0.65 * dsp_coords.texture_glossy_to_gritty + 0.35 * clap_tex, -1, 1)),
                4,
            ),
            scale_intimate_to_massive=round(
                float(
                    np.clip(0.65 * dsp_coords.scale_intimate_to_massive + 0.35 * clap_scale, -1, 1)
                ),
                4,
            ),
        )
        bank_scores = mean_scores[8:]
        order = np.argsort(bank_scores)[::-1]
        anchors = [_SENSORY_ANCHOR_BANK[int(idx)][0] for idx in order[:3]]
        return blended, anchors
    except Exception as exc:  # noqa: BLE001
        log.debug("CLAP hook failed/unavailable offline; using DSP sensory projection: %s", exc)
        return None


# --------------------------------------------------------------------------- Module B


_SALENCE_DRIVER_NAMES = (
    "loudness_surge",
    "spectral_flux",
    "register_expansion",
    "harmonic_pivot",
    "causal_surprise",
)
_SALENCE_FLOORS = (1.5, 0.75, 0.25, 0.12, 0.06)


def _compute_salience_curves(
    stereo: np.ndarray,
    sr: int,
    duration_sec: float,
) -> dict[str, np.ndarray]:
    n_frames = max(1, int(round(duration_sec * _SALENCE_SR)))
    if duration_sec < 1.0 or n_frames < 10:
        zeros = np.zeros(n_frames, dtype=np.float64)
        zeros_norm = np.zeros((5, n_frames), dtype=np.float64)
        return {
            "l_400": np.full(n_frames, -70.0, dtype=np.float64),
            "d_l_causal": zeros.copy(),
            "d_l_void": zeros.copy(),
            "f_spec": zeros.copy(),
            "b_reg": zeros.copy(),
            "d_b_reg": zeros.copy(),
            "m_s_ratio_10hz": zeros.copy(),
            "h_harm": zeros.copy(),
            "i_surprise": zeros.copy(),
            "causal_norm": zeros_norm.copy(),
            "s_causal": zeros.copy(),
            "z_causal": zeros.copy(),
            "global_norm": zeros_norm,
            "s_global": zeros.copy(),
            "z_global": zeros,
        }

    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])

    # 1. Dynamic Contrast (400ms K-weighted loudness vs 4.0s causal moving average)
    l_400 = _k_weighted_loudness_10hz(stereo, sr, n_frames)
    l_base = _causal_past_mean(l_400, win_frames=40, default_val=float(l_400[0]))
    d_l_causal = np.maximum(0.0, l_400 - l_base)
    d_l_void = np.maximum(0.0, l_base - l_400)

    # 2. Spectral Flux (64-band log-mel at 20 Hz, max-pooled to 10 Hz)
    f_spec = _spectral_flux_10hz(mono, sr, n_frames)

    # 3. Register Expansion (log-freq bandwidth + sub/air co-presence vs 4s causal baseline)
    b_reg, m_s_ratio_10hz = _register_and_width_10hz(stereo, mono, sr, n_frames)
    b_base = _causal_past_mean(b_reg, win_frames=40, default_val=float(b_reg[0]))
    d_b_reg = np.maximum(0.0, b_reg - b_base)

    # Shared causal 10 Hz chroma + RMS for harmonic change & prediction error
    chroma_10, rms_10 = _causal_chroma_rms_10hz(mono, sr, n_frames)

    # 4. Harmonic Change (10 Hz 6-D Tonnetz causal distance)
    h_harm = _harmonic_change_10hz(mono, sr, n_frames, chroma_10=chroma_10, rms_10=rms_10)

    # 5. Causal Prediction Error (10 Hz EWMA cosine surprise)
    i_surprise = _causal_surprise_10hz(
        mono, sr, n_frames, l_400, chroma_10=chroma_10, rms_10=rms_10
    )

    components = [d_l_causal, f_spec, d_b_reg, h_harm, i_surprise]

    # Pass 1: strictly causal t' <= t normalization & trailing 3-tap smoothing
    causal_norm = np.zeros((5, n_frames), dtype=np.float64)
    for m, (comp, flr) in enumerate(zip(components, _SALENCE_FLOORS)):
        scale = _causal_running_p95(comp, floor=flr)
        causal_norm[m] = comp / scale
    s_causal = np.sum(causal_norm * np.asarray(_SALENCE_WEIGHTS)[:, None], axis=0)
    s_causal = _causal_smooth_box(s_causal, 3)
    z_causal = _causal_robust_z(s_causal)

    # Pass 2: non-causal global normalization against global ceiling
    global_norm = np.zeros((5, n_frames), dtype=np.float64)
    for m, (comp, flr) in enumerate(zip(components, _SALENCE_FLOORS)):
        p99 = float(np.percentile(comp, 99.0)) if comp.size else 0.0
        ceiling = float(np.max(comp)) if comp.size else 0.0
        global_scale = max(p99, 0.75 * ceiling, flr)
        global_norm[m] = comp / global_scale
    s_global = np.sum(global_norm * np.asarray(_SALENCE_WEIGHTS)[:, None], axis=0)
    s_global = _smooth_box(s_global, 3)
    z_global = _robust_z(s_global)

    return {
        "l_400": l_400,
        "d_l_causal": d_l_causal,
        "d_l_void": d_l_void,
        "f_spec": f_spec,
        "b_reg": b_reg,
        "d_b_reg": d_b_reg,
        "m_s_ratio_10hz": m_s_ratio_10hz,
        "h_harm": h_harm,
        "i_surprise": i_surprise,
        "causal_norm": causal_norm,
        "s_causal": s_causal,
        "z_causal": z_causal,
        "global_norm": global_norm,
        "s_global": s_global,
        "z_global": z_global,
    }


def _compute_emotional_gravity(
    stereo: np.ndarray,
    sr: int,
    duration_sec: float,
) -> tuple[list[EmotionalGravityAnchor], np.ndarray]:
    n_frames = max(1, int(round(duration_sec * _SALENCE_SR)))
    if duration_sec < 1.0 or n_frames < 10:
        return [], np.zeros(n_frames, dtype=np.float64)

    curves = _compute_salience_curves(stereo, sr, duration_sec)
    l_400 = curves["l_400"]
    d_l_void = curves["d_l_void"]
    m_s_ratio_10hz = curves["m_s_ratio_10hz"]
    causal_norm = curves["causal_norm"]
    z_causal = curves["z_causal"]
    global_norm = curves["global_norm"]
    z_global = curves["z_global"]
    grid_times = np.arange(n_frames, dtype=np.float64) / _SALENCE_SR

    min_sep_sec = 10.0 if duration_sec >= 20.0 else min(10.0, max(1.5, 0.35 * duration_sec))
    min_sep_frames = max(2, int(round(min_sep_sec * _SALENCE_SR)))

    # Ignore first 1.0s filter/EWMA warm-up when track is >= 3.0s
    z_global_peaks = z_global.copy()
    z_causal_peaks = z_causal.copy()
    if n_frames >= 30:
        z_global_peaks[:10] = 0.0
        z_causal_peaks[:10] = 0.0

    peaks, props = signal.find_peaks(
        z_global_peaks, height=1.2, prominence=1.0, distance=min_sep_frames
    )
    # Track (frame_idx, display_prominence_z, pass2_rank_score)
    selected: list[tuple[int, float, float]] = []
    if peaks.size > 0:
        proms = props["prominences"]
        order = np.argsort(proms)[::-1]
        for idx in order[:3]:
            p_val = float(proms[int(idx)])
            selected.append((int(peaks[int(idx)]), p_val, p_val))

    # Early-Drop Causal Preservation Rule: ensure an early Pass 1 causal drop is not erased
    # by a later massive climax, while keeping Pass 2's global peak as primary_spine.
    if selected:
        primary_frame = selected[0][0]
        causal_peaks, causal_props = signal.find_peaks(
            z_causal_peaks, height=2.0, prominence=1.2, distance=min_sep_frames
        )
        early_candidates: list[tuple[int, float, float]] = []
        for cp_idx, cp_frame in enumerate(causal_peaks):
            f_i = int(cp_frame)
            if f_i >= primary_frame:
                continue
            if any(abs(f_i - sel_f) < min_sep_frames for sel_f, _, _ in selected):
                continue
            if z_global[f_i] >= 0.8:
                c_prom = float(causal_props["prominences"][cp_idx])
                # Keep Pass 2 global ranking strictly ahead of promoted early-drop slot
                disp_prom = min(selected[0][1] * 0.9, max(float(z_global[f_i]), min(c_prom, 4.0)))
                early_candidates.append((f_i, disp_prom, 0.0))
        if early_candidates:
            early_candidates.sort(key=lambda item: item[1], reverse=True)
            best_early = early_candidates[0]
            if len(selected) < 3:
                selected.append(best_early)
            else:
                selected[-1] = best_early

    # Rank Pass 2 primary_spine first, then secondary_peak entries by prominence descending
    selected.sort(key=lambda item: (item[2], item[1]), reverse=True)
    anchors: list[EmotionalGravityAnchor] = []
    salience_frames: list[int] = []
    for rank, (f_idx, prom_val, _) in enumerate(selected[:3]):
        salience_frames.append(f_idx)
        lo = max(0, f_idx - 2)
        hi = min(n_frames, f_idx + 3)
        # Use max of causal/global weighted contributions around the peak
        contrib_global = np.max(global_norm[:, lo:hi], axis=1) * np.asarray(_SALENCE_WEIGHTS)
        contrib_causal = np.max(causal_norm[:, lo:hi], axis=1) * np.asarray(_SALENCE_WEIGHTS)
        contrib = np.maximum(contrib_global, 0.7 * contrib_causal)
        max_c = float(np.max(contrib)) if contrib.size else 0.0
        drivers = [
            _SALENCE_DRIVER_NAMES[i]
            for i in np.argsort(contrib)[::-1]
            if max_c > 0.0 and contrib[int(i)] >= 0.35 * max_c
        ]
        if not drivers:
            drivers = [_SALENCE_DRIVER_NAMES[int(np.argmax(contrib))]]
        anchors.append(
            EmotionalGravityAnchor(
                timestamp_sec=round(float(grid_times[f_idx]), 2),
                prominence_z=round(max(0.0, prom_val), 3),
                primary_drivers=drivers[:3],
                role="primary_spine" if rank == 0 else "secondary_peak",
            )
        )

    # Tension Voids (sudden negative loudness drops / stereo collapse)
    void_smooth = _smooth_box(d_l_void, 3)
    z_void = _robust_z(void_smooth)
    void_peaks, void_props = signal.find_peaks(
        z_void, height=1.8, prominence=1.2, distance=min_sep_frames
    )
    void_candidates: list[tuple[int, float]] = []
    for vp_idx, vp_frame in enumerate(void_peaks):
        f_i = int(vp_frame)
        if void_smooth[f_i] < 6.0:
            continue
        if any(abs(f_i - sf_i) < int(round(2.0 * _SALENCE_SR)) for sf_i in salience_frames):
            continue
        void_candidates.append((f_i, float(void_props["prominences"][vp_idx])))
    void_candidates.sort(key=lambda item: item[1], reverse=True)

    ms_base = _causal_past_mean(m_s_ratio_10hz, win_frames=40, default_val=float(m_s_ratio_10hz[0]))
    for f_i, prom_val in void_candidates[:2]:
        drivers_v: list[str] = []
        if void_smooth[f_i] >= 12.0 or l_400[f_i] < -36.0:
            drivers_v.append("silence_drop")
        else:
            drivers_v.append("dynamic_dropout")
        if ms_base[f_i] - m_s_ratio_10hz[f_i] > 0.25:
            drivers_v.append("stereo_collapse")
        anchors.append(
            EmotionalGravityAnchor(
                timestamp_sec=round(float(grid_times[f_i]), 2),
                prominence_z=round(max(0.0, prom_val), 3),
                primary_drivers=drivers_v,
                role="tension_void",
            )
        )

    return anchors, z_global


def _k_weighted_loudness_10hz(stereo: np.ndarray, sr: int, n_frames: int) -> np.ndarray:
    weighted = broadcast_qa_mod._k_weight(stereo, sr)
    ch_w = broadcast_qa_mod._channel_weights(stereo.shape[1])
    block_len = max(1, int(round(0.400 * sr)))
    hop_len = max(1, int(round(0.100 * sr)))
    out = np.full(n_frames, -70.0, dtype=np.float64)
    n_samples = weighted.shape[0]
    for k in range(n_frames):
        end = min(n_samples, (k + 1) * hop_len)
        start = max(0, end - block_len)
        seg = weighted[start:end]
        if seg.size == 0:
            continue
        pwr = float(np.sum(np.mean(seg * seg, axis=0) * ch_w))
        out[k] = -70.0 if pwr <= 1e-12 else max(-70.0, -0.691 + 10.0 * math.log10(pwr))
    return out


def _causal_past_mean(arr: np.ndarray, *, win_frames: int, default_val: float) -> np.ndarray:
    n = arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    csum = np.concatenate([[0.0], np.cumsum(arr)])
    for k in range(n):
        if k == 0:
            out[k] = default_val
        else:
            lo = max(0, k - win_frames)
            out[k] = float((csum[k] - csum[lo]) / float(k - lo))
    return out


_CAUSAL_HISTORY_MAX_FRAMES = 1800  # 180s causal lookback at 10 Hz: O(N) on long mixes


def _causal_running_p95(arr: np.ndarray, *, floor: float) -> np.ndarray:
    n = arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    # 95th percentile computed over strictly causal history [max(0, k+1-W)..k]
    for k in range(n):
        if k < 4:
            out[k] = floor
        else:
            lo = max(0, k + 1 - _CAUSAL_HISTORY_MAX_FRAMES)
            p95 = float(np.percentile(arr[lo : k + 1], 95.0))
            out[k] = max(p95, floor)
    return out


def _causal_robust_z(arr: np.ndarray) -> np.ndarray:
    n = arr.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for k in range(4, n):
        lo = max(0, k + 1 - _CAUSAL_HISTORY_MAX_FRAMES)
        hist = arr[lo : k + 1]
        med = float(np.median(hist))
        mad = float(np.median(np.abs(hist - med)))
        scale = max(1.4826 * mad, 0.25 * float(np.std(hist)), 0.15)
        out[k] = (arr[k] - med) / scale
    return out


def _robust_z(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = max(1.4826 * mad, 0.25 * float(np.std(arr)), 1e-6)
    return np.asarray((arr - med) / scale, dtype=np.float64)


def _causal_smooth_box(arr: np.ndarray, width: int) -> np.ndarray:
    if arr.size < 2 or width <= 1:
        return np.asarray(arr, dtype=np.float64)
    n = arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    csum = np.concatenate([[0.0], np.cumsum(arr)])
    for k in range(n):
        lo = max(0, k - width + 1)
        out[k] = float((csum[k + 1] - csum[lo]) / float(k + 1 - lo))
    return out


def _smooth_box(arr: np.ndarray, width: int) -> np.ndarray:
    if arr.size < 2 or width <= 1:
        return arr
    kernel = np.ones(width, dtype=np.float64) / float(width)
    return np.asarray(np.convolve(arr, kernel, mode="same"), dtype=np.float64)


def _causal_n_fft(sr: int) -> int:
    return min(2048, max(256, 1 << int(math.floor(math.log2(max(256, sr))))))


def _causal_pad_for_stft(
    mono: np.ndarray, *, n_fft: int, hop_length: int, n_frames: int
) -> np.ndarray:
    pad_left = max(0, n_fft - hop_length)
    y_pad = np.pad(mono, (pad_left, 0)) if pad_left > 0 else mono
    needed = max(n_fft, (max(1, n_frames) - 1) * hop_length + n_fft)
    if y_pad.shape[0] < needed:
        y_pad = np.pad(y_pad, (0, needed - y_pad.shape[0]))
    return y_pad


def _causal_align_to_grid(
    arr: np.ndarray, *, hop_effective: int, sr: int, n_frames: int
) -> np.ndarray:
    if arr.size == 0 or n_frames <= 0:
        return np.zeros(max(0, n_frames), dtype=np.float64)
    dt_arr = hop_effective / float(sr)
    dt_target = 1.0 / _SALENCE_SR
    if abs(dt_arr - dt_target) <= 1e-12:
        if arr.size >= n_frames:
            return np.asarray(arr[:n_frames], dtype=np.float64)
        pad = np.full(n_frames - arr.size, float(arr[-1]), dtype=np.float64)
        return np.concatenate([np.asarray(arr, dtype=np.float64), pad])
    t_arr = np.arange(arr.size, dtype=np.float64) * dt_arr
    t_grid = np.arange(n_frames, dtype=np.float64) / _SALENCE_SR
    return np.asarray(np.interp(t_grid, t_arr, arr), dtype=np.float64)


def _causal_align_rows(
    mat: np.ndarray, *, hop_effective: int, sr: int, n_frames: int
) -> np.ndarray:
    return np.vstack(
        [
            _causal_align_to_grid(mat[r], hop_effective=hop_effective, sr=sr, n_frames=n_frames)
            for r in range(mat.shape[0])
        ]
    )


def _spectral_flux_10hz(mono: np.ndarray, sr: int, n_frames: int) -> np.ndarray:
    hop_20 = max(64, int(round(sr / 20.0)))
    n_fft = _causal_n_fft(sr)
    y_pad = _causal_pad_for_stft(mono, n_fft=n_fft, hop_length=hop_20, n_frames=2 * n_frames)
    fmax = min(16000.0, 0.48 * sr)
    mel = librosa.feature.melspectrogram(
        y=y_pad,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_20,
        n_mels=64,
        fmin=20.0,
        fmax=fmax,
        center=False,
    )
    log_mel = np.log1p(np.maximum(mel, 0.0) * 100.0)
    diff = np.maximum(0.0, np.diff(log_mel, axis=1, prepend=log_mel[:, :1]))
    flux_20 = np.linalg.norm(diff, axis=0)
    # Max-pool pairs onto 10 Hz, then align strictly via causal timestamps
    n_pairs = flux_20.shape[0] // 2
    if n_pairs >= 1:
        pooled = np.maximum(flux_20[: 2 * n_pairs : 2], flux_20[1 : 2 * n_pairs : 2])
        hop_eff = 2 * hop_20
    else:
        pooled = flux_20
        hop_eff = hop_20
    return _causal_align_to_grid(pooled, hop_effective=hop_eff, sr=sr, n_frames=n_frames)


def _register_and_width_10hz(
    stereo: np.ndarray, mono: np.ndarray, sr: int, n_frames: int
) -> tuple[np.ndarray, np.ndarray]:
    hop_10 = max(64, int(round(sr / _SALENCE_SR)))
    n_fft = _causal_n_fft(sr)
    y_pad = _causal_pad_for_stft(mono, n_fft=n_fft, hop_length=hop_10, n_frames=n_frames)
    stft_pwr = np.abs(librosa.stft(y_pad, n_fft=n_fft, hop_length=hop_10, center=False)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    valid = freqs >= 20.0
    f_valid = freqs[valid]
    log_f = np.log2(f_valid)
    p_valid = stft_pwr[valid]
    p_sum = np.sum(p_valid, axis=0) + 1e-12
    probs = p_valid / p_sum[None, :]
    mu = np.sum(probs * log_f[:, None], axis=0)
    bw = np.sqrt(np.maximum(0.0, np.sum(probs * ((log_f[:, None] - mu[None, :]) ** 2), axis=0)))

    sub_mask = (freqs >= 20.0) & (freqs <= 80.0)
    air_lo = 8000.0 if 0.5 * sr > 8500.0 else 0.30 * sr
    air_mask = freqs >= air_lo
    e_sub = np.sum(stft_pwr[sub_mask], axis=0) / p_sum if np.any(sub_mask) else np.zeros_like(p_sum)
    e_air = np.sum(stft_pwr[air_mask], axis=0) / p_sum if np.any(air_mask) else np.zeros_like(p_sum)
    co_presence = np.sqrt(np.maximum(0.0, e_sub * e_air)) * 2.0

    # Gate out near-silent frames using causal running max + fixed physical power floor
    running_max_p = np.maximum.accumulate(p_sum)
    active_gate = (p_sum > 1e-6 * (running_max_p + 1e-12)) & (p_sum > 1e-10)
    b_reg = np.where(active_gate, bw + co_presence, 0.0)

    # 10 Hz stereo M/S ratio for tension-void stereo collapse detection
    inv_sqrt2 = 0.7071067811865476
    mid = (stereo[:, 0] + stereo[:, 1]) * inv_sqrt2
    side = (stereo[:, 0] - stereo[:, 1]) * inv_sqrt2
    ms_10 = np.zeros(n_frames, dtype=np.float64)
    n_samples = stereo.shape[0]
    for k in range(n_frames):
        s_i = min(n_samples - 1, k * hop_10)
        e_i = min(n_samples, s_i + hop_10)
        m_rms = float(np.sqrt(np.mean(mid[s_i:e_i] ** 2)))
        s_rms = float(np.sqrt(np.mean(side[s_i:e_i] ** 2)))
        ms_10[k] = min(2.0, s_rms / max(m_rms, 1e-6))

    b_reg_10 = _causal_align_to_grid(b_reg, hop_effective=hop_10, sr=sr, n_frames=n_frames)
    return b_reg_10, ms_10


def _chroma_stft_quiet(
    mono: np.ndarray,
    sr: int,
    *,
    n_fft: int,
    hop_length: int,
    tuning: float | None = 0.0,
    center: bool = True,
) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Trying to estimate tuning from empty frequency set.",
            category=UserWarning,
        )
        return np.asarray(
            librosa.feature.chroma_stft(
                y=mono,
                sr=sr,
                n_fft=n_fft,
                hop_length=hop_length,
                tuning=tuning,
                center=center,
            ),
            dtype=np.float64,
        )


def _causal_chroma_rms_10hz(
    mono: np.ndarray, sr: int, n_frames: int
) -> tuple[np.ndarray, np.ndarray]:
    hop_10 = max(64, int(round(sr / _SALENCE_SR)))
    n_fft = _causal_n_fft(sr)
    y_pad = _causal_pad_for_stft(mono, n_fft=n_fft, hop_length=hop_10, n_frames=n_frames)
    chroma = _chroma_stft_quiet(y_pad, sr, n_fft=n_fft, hop_length=hop_10, tuning=0.0, center=False)
    rms = librosa.feature.rms(y=y_pad, frame_length=n_fft, hop_length=hop_10, center=False)[0]
    chroma_10 = _causal_align_rows(chroma, hop_effective=hop_10, sr=sr, n_frames=n_frames)
    rms_10 = _causal_align_to_grid(rms, hop_effective=hop_10, sr=sr, n_frames=n_frames)
    return chroma_10, rms_10


def _harmonic_change_10hz(
    mono: np.ndarray,
    sr: int,
    n_frames: int,
    *,
    chroma_10: np.ndarray | None = None,
    rms_10: np.ndarray | None = None,
) -> np.ndarray:
    if chroma_10 is None or rms_10 is None:
        chroma_10, rms_10 = _causal_chroma_rms_10hz(mono, sr, n_frames)

    running_max_rms = np.maximum.accumulate(rms_10)
    tonal_gate = (rms_10 > 0.03 * running_max_rms) & (rms_10 > 1e-5)

    c_norm = chroma_10 / (np.sum(chroma_10, axis=0, keepdims=True) + 1e-9)
    tonnetz = librosa.feature.tonnetz(chroma=c_norm)  # (6, n_frames)
    h_harm = np.zeros(n_frames, dtype=np.float64)
    for k in range(6, n_frames):
        if not tonal_gate[k]:
            continue
        cur = np.mean(tonnetz[:, max(0, k - 5) : k + 1], axis=1)
        prev = np.mean(tonnetz[:, max(0, k - 20) : max(1, k - 5)], axis=1)
        h_harm[k] = float(np.linalg.norm(cur - prev))
    return h_harm


def _causal_surprise_10hz(
    mono: np.ndarray,
    sr: int,
    n_frames: int,
    l_400: np.ndarray,
    *,
    chroma_10: np.ndarray | None = None,
    rms_10: np.ndarray | None = None,
) -> np.ndarray:
    hop_10 = max(64, int(round(sr / _SALENCE_SR)))
    n_fft = _causal_n_fft(sr)
    y_pad = _causal_pad_for_stft(mono, n_fft=n_fft, hop_length=hop_10, n_frames=n_frames)
    mel = librosa.feature.melspectrogram(
        y=y_pad, sr=sr, n_fft=n_fft, hop_length=hop_10, center=False
    )
    mel_db = librosa.power_to_db(mel, ref=1.0, top_db=None)
    mfcc = librosa.feature.mfcc(S=mel_db, sr=sr, n_mfcc=13)
    mfcc_10 = _causal_align_rows(mfcc, hop_effective=hop_10, sr=sr, n_frames=n_frames)

    if chroma_10 is None or rms_10 is None:
        chroma_10, rms_10 = _causal_chroma_rms_10hz(mono, sr, n_frames)

    feats = np.vstack([mfcc_10, chroma_10, np.log1p(rms_10 * 100.0)[None, :]])  # (26, n_frames)
    # Unit-L2 normalize per frame after mild scaling of MFCC/Chroma/RMS
    feats[:13] /= 30.0
    feats[25] /= 5.0
    norms = np.linalg.norm(feats, axis=0, keepdims=True)
    unit = feats / np.where(norms > 1e-9, norms, 1.0)

    alpha = 1.0 / 30.0  # tau = 3.0s at 10 Hz
    ewma = unit[:, 0].copy()
    surprise = np.zeros(n_frames, dtype=np.float64)
    active_gate = l_400 > -55.0
    for k in range(1, n_frames):
        ewma_norm = float(np.linalg.norm(ewma))
        if ewma_norm > 1e-9 and active_gate[k]:
            cos_sim = float(np.dot(unit[:, k], ewma) / ewma_norm)
            surprise[k] = max(0.0, 1.0 - cos_sim)
        ewma = alpha * unit[:, k] + (1.0 - alpha) * ewma
    return surprise


# --------------------------------------------------------------------------- Module C


def _compute_fatigue_zones(
    stereo: np.ndarray,
    sr: int,
    duration_sec: float,
    z_salience_10hz: np.ndarray,
    bark_ctx: dict[str, Any],
) -> list[FatigueZone]:
    if duration_sec < 2.0:
        return []

    win_sec = 2.0
    hop_sec = 0.5
    n_ssm = int(math.floor((duration_sec - win_sec) / hop_sec)) + 1
    if n_ssm < 6:
        return []

    mono = bark_ctx["mono"]
    frame_times = bark_ctx["frame_times"]
    centroids = bark_ctx["centroids"]

    # Extract 0.5s-grid multi-feature vectors over 2.0s windows
    hop_stft = max(128, int(round(0.020 * sr)))
    n_fft = min(2048, max(256, 1 << int(math.floor(math.log2(max(256, mono.shape[0]))))))
    mfcc = librosa.feature.mfcc(y=mono, sr=sr, n_mfcc=13, n_fft=n_fft, hop_length=hop_stft)[1:13]
    chroma = _chroma_stft_quiet(mono, sr, n_fft=n_fft, hop_length=hop_stft)
    onset_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop_stft)
    feat_times = librosa.frames_to_time(np.arange(mfcc.shape[1]), sr=sr, hop_length=hop_stft)

    # Groove autocorrelation lags: 0.125s to 0.75s in feature frames (~50 Hz)
    feat_sr = sr / float(hop_stft)
    ac_lags = [
        max(1, int(round(lag_s * feat_sr))) for lag_s in (0.125, 0.25, 0.375, 0.50, 0.625, 0.75)
    ]

    feat_mat = np.zeros((44, n_ssm), dtype=np.float64)
    lufs_05 = np.zeros(n_ssm, dtype=np.float64)
    cent_05 = np.zeros(n_ssm, dtype=np.float64)

    n_samples = stereo.shape[0]
    for i in range(n_ssm):
        t0 = i * hop_sec
        t1 = t0 + win_sec
        mask = (feat_times >= t0) & (feat_times <= t1)
        if not np.any(mask):
            idx_nearest = int(np.argmin(np.abs(feat_times - 0.5 * (t0 + t1))))
            mask = np.zeros(feat_times.shape[0], dtype=bool)
            mask[idx_nearest] = True

        m_seg = mfcc[:, mask]
        timbre_vec = np.concatenate([np.mean(m_seg, axis=1), np.std(m_seg, axis=1)])
        t_norm = float(np.linalg.norm(timbre_vec))
        if t_norm > 1e-9:
            timbre_vec /= t_norm

        c_seg = np.mean(chroma[:, mask], axis=1)
        c_norm = float(np.linalg.norm(c_seg))
        if c_norm > 1e-9:
            c_seg /= c_norm

        o_seg = onset_env[mask]
        o_centered = o_seg - np.mean(o_seg)
        o_energy = float(np.dot(o_centered, o_centered))
        ac_vals: list[float] = []
        for lag in ac_lags:
            if lag < o_centered.size and o_energy > 1e-9:
                ac_vals.append(float(np.dot(o_centered[:-lag], o_centered[lag:]) / o_energy))
            else:
                ac_vals.append(0.0)
        groove_vec = np.array(
            [float(np.mean(o_seg)), float(np.std(o_seg)), *ac_vals], dtype=np.float64
        )
        g_norm = float(np.linalg.norm(groove_vec))
        if g_norm > 1e-9:
            groove_vec /= g_norm

        feat_mat[:, i] = np.concatenate([timbre_vec, c_seg, groove_vec])

        # Local loudness (0.5s hop) & centroid for rolling variance gate
        s0 = max(0, min(n_samples - 1, int(round(t0 * sr))))
        s1 = max(s0 + 1, min(n_samples, int(round((t0 + hop_sec) * sr))))
        seg_mono = mono[s0:s1]
        rms_v = float(np.sqrt(np.mean(seg_mono * seg_mono)))
        lufs_05[i] = 20.0 * math.log10(max(rms_v, 1e-6))

        c_mask = (frame_times >= t0) & (frame_times <= t1)
        cent_05[i] = float(np.mean(centroids[c_mask])) if np.any(c_mask) else float(centroids[0])

    # Banded cosine self-similarity: Foote novelty and causal repetition only read a local
    # diagonal band (width <= max(2*half, lookback+1)), avoiding O(N^2) dense matrix memory.
    f_mean = np.mean(feat_mat, axis=1, keepdims=True)
    f_std = np.std(feat_mat, axis=1, keepdims=True)
    # Use mild floor on std so constant features remain constant (similarity ~ 1.0)
    f_scaled = (feat_mat - f_mean) / np.maximum(f_std, 0.25)
    f_norms = np.linalg.norm(f_scaled, axis=0, keepdims=True)
    unit = f_scaled / np.where(f_norms > 1e-9, f_norms, 1.0)

    # Foote novelty N(t): 16-32s checkerboard kernel (half=16 -> 16.0s kernel)
    half = min(16, max(2, n_ssm // 3))
    axis = np.arange(-half, half, dtype=np.float64)
    taper = np.exp(-0.5 * ((axis + 0.5) / (0.5 * half)) ** 2)
    sign = np.sign(axis + 0.5)
    kernel = np.outer(sign * taper, sign * taper)
    max_contrast = max(1e-9, 0.5 * float(np.sum(np.abs(kernel))))

    offsets = np.arange(-half, half, dtype=np.int64)
    novelty = np.zeros(n_ssm, dtype=np.float64)
    for i in range(n_ssm):
        win_idx = np.clip(i + offsets, 0, n_ssm - 1)
        u_win = unit[:, win_idx]
        local_ssm = np.clip(u_win.T @ u_win, -1.0, 1.0)
        novelty[i] = max(0.0, float(np.sum(local_ssm * kernel)) / max_contrast)

    # Causal rolling repetition density D(t) over 14s lookback (28 frames)
    lookback = 28
    local_var_win = 10  # 5.0s local variance window so transitions don't mask loop interiors
    rep_density = np.zeros(n_ssm, dtype=np.float64)
    lufs_std_arr = np.zeros(n_ssm, dtype=np.float64)
    cent_cv_arr = np.zeros(n_ssm, dtype=np.float64)

    for i in range(n_ssm):
        lo = max(0, i - lookback)
        if i - lo < 4:
            continue
        u_sub = unit[:, lo : i + 1]
        sub = np.clip(u_sub.T @ u_sub, -1.0, 1.0)
        m = sub.shape[0]
        idx_a, idx_b = np.triu_indices(m, k=2)  # off-diagonal >= 1.0s apart
        pair_sim = float(np.mean(sub[idx_a, idx_b] > 0.90)) if idx_a.size > 0 else 0.0
        cur_sim = float(np.mean(sub[-1, : max(1, m - 2)] > 0.90))
        high_sim = max(pair_sim, cur_sim)

        v_lo = max(0, i - local_var_win)
        l_std = float(np.std(lufs_05[v_lo : i + 1]))
        c_slice = cent_05[v_lo : i + 1]
        c_cv = float(np.std(c_slice) / max(float(np.mean(c_slice)), 1.0))
        lufs_std_arr[i] = l_std
        cent_cv_arr[i] = c_cv

        var_gate = math.exp(-0.5 * (l_std / 3.0) ** 2) * math.exp(-0.5 * (c_cv / 0.18) ** 2)
        rep_density[i] = high_sim * var_gate

    # Project 10 Hz salience z-score onto 0.5s grid
    z_s_05 = np.zeros(n_ssm, dtype=np.float64)
    for i in range(n_ssm):
        t_c = i * hop_sec + 1.0
        k0 = max(0, int(math.floor((t_c - 0.5) * _SALENCE_SR)))
        k1 = min(z_salience_10hz.shape[0], int(math.ceil((t_c + 0.5) * _SALENCE_SR)))
        if k1 > k0:
            z_s_05[i] = float(np.max(z_salience_10hz[k0:k1]))

    # Attention-decay accumulator A(t) with 60-90s escalation weighting
    zones: list[FatigueZone] = []
    min_stasis_sec = 10.0

    def _emit_span(span_indices: list[int]) -> None:
        if not span_indices:
            return
        start_s = span_indices[0] * hop_sec
        end_s = min(duration_sec, span_indices[-1] * hop_sec + win_sec)
        stasis_sec = end_s - start_s
        if stasis_sec < min_stasis_sec:
            return
        d_vals = rep_density[span_indices]
        mean_d = float(np.mean(d_vals))
        weights = [
            0.50 + 0.70 / (1.0 + math.exp(-((idx * hop_sec + 1.0) - 70.0) / 10.0))
            for idx in span_indices
        ]
        mean_tw = float(np.mean(weights))
        dur_factor = min(stasis_sec / 15.0, 1.35)
        severity = float(np.clip(mean_tw * dur_factor * (0.65 + 0.35 * mean_d), 0.0, 1.0))

        cause = (
            "high_ssm_repetition_low_spectral_flux"
            if mean_d >= 0.45
            else "prolonged_low_novelty_stasis"
        )
        if severity > 0.70:
            flag = "requires_visual_escalation_or_perspective_flip"
        elif severity >= 0.45:
            flag = "inject_secondary_stem_motion_or_broll_cutaway"
        else:
            flag = "monitor_subtle_visual_variation"

        zones.append(
            FatigueZone(
                start_sec=round(start_s, 2),
                end_sec=round(end_s, 2),
                severity=round(severity, 3),
                cause=cause,
                director_flag=flag,
            )
        )

    active_span: list[int] = []
    # Skip initial 2s boundary warm-up so lookback has valid history
    for i in range(4, n_ssm):
        is_spike = novelty[i] >= 0.30 or z_s_05[i] >= 1.8
        is_stasis = (
            novelty[i] < 0.22
            and z_s_05[i] < 1.1
            and (rep_density[i] >= 0.30 or (lufs_std_arr[i] < 2.5 and cent_cv_arr[i] < 0.15))
        )
        if is_spike:
            _emit_span(active_span)
            active_span = []
        elif is_stasis:
            active_span.append(i)
        else:
            _emit_span(active_span)
            active_span = []
    _emit_span(active_span)
    return zones


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))
