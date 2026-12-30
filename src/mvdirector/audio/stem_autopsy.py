# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Stage 5 Isolated Stem Autopsy (``stem_autopsy_events.json``).

Processes aligned 44.1 kHz stems across four exclusive filmmaking layers:
- Vocals -> ``performance_and_framing`` (breaths, delivery regime, vulnerability, stereo stack)
- Drums -> ``edit_cadence`` (3-band Butterworth decomposition, fills, swells, dropout locks)
- Bass -> ``camera_weight_and_lens`` (sub impacts/dropouts, pitch glides, register shifts)
- Harmony/FX -> ``lighting_and_atmosphere`` (risers, ostinatos, pivots, reverb tails, blackouts)

Includes cross-stem +6 dB dominance / -42 dBFS noise gating, optional SHA-256 cached ML hooks
with deterministic CPU DSP fallbacks, 4-layer non-discarding arbitration with hard editorial locks,
1-3 frame pre-beat visual anticipation, and Step 1 fatigue-zone (> 0.70) sensitivity boosts.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import math
import os
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from mvdirector.audio import stem_pack as stem_pack_mod
from mvdirector.errors import MediaToolError
from mvdirector.models import (
    BELT_DELIVERY_CUE,
    CANONICAL_STEMS,
    HARSH_DELIVERY_CUE,
    STEM_AUTOPSY_LAYER_MAP,
    WHISPER_DELIVERY_CUE,
    BlindGutProfile,
    FatigueZone,
    StemAutopsyEvent,
    StemAutopsyPriority,
    StemAutopsyReport,
    StemAutopsyStem,
    TimeSpan,
)
from mvdirector.store import atomic_write, path_is_file

log = logging.getLogger(__name__)

STEM_DSP_SR = 44100
_ML_F0_SR = 16000
_STFT_N_FFT = 2048
_STFT_HOP = 512
_MIN_ANALYSIS_SAMPLES = max(4096, int(round(0.10 * STEM_DSP_SR)))

_NOISE_FLOOR_DBFS = -42.0
_BLEED_DOMINANCE_DB = 6.0
_DRUM_COMPETING_ACTIVE_DBFS = -24.0
_MASTER_SILENCE_DBFS = -45.0
_FATIGUE_SEVERITY_THRESHOLD = 0.70
_FATIGUE_SENSITIVITY_FACTOR = 0.75  # +25% sensitivity = 25% lower positive margin threshold

_PRIORITY_RANK: dict[StemAutopsyPriority, int] = {
    "critical": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
}

# Transient/impact/lock events trigger 1-3 video frames ahead of audio_start_sec;
# gradual ramps and continuous regimes start on audio_start_sec.
_PRE_BEAT_ANTICIPATION_TYPES: frozenset[str] = frozenset(
    {
        "vocal_breath_intake",
        "vocal_vulnerability_peak",
        "vocal_stereo_stack",
        "drum_fill_transition",
        "drum_dropout_void",
        "sub_bass_impact",
        "sub_bass_dropout",
        "bass_register_shift",
        "harmonic_pivot_cue",
        "master_silence_gap",
    }
)

_CANONICAL_STEMS: tuple[StemAutopsyStem, ...] = CANONICAL_STEMS

_DIRECT_STEM_ALIASES: dict[str, str] = {
    "vocals": "vocals",
    "vocal": "vocals",
    "lead_vocals": "vocals",
    "backing_vocals": "vocals",
    "drums": "drums",
    "drum": "drums",
    "percussion": "drums",
    "bass": "bass",
    "sub": "bass",
    "harmony_fx": "harmony_fx",
    "harmony": "harmony_fx",
    "other": "harmony_fx",
    "guitar": "harmony_fx",
    "keys": "harmony_fx",
    "strings": "harmony_fx",
    "synth": "harmony_fx",
    "brass": "harmony_fx",
    "woodwinds": "harmony_fx",
    "instrumental": "harmony_fx",
    "fx": "harmony_fx",
}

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


def analyze_stem_autopsy(
    stems: Mapping[str, Path | str | np.ndarray] | None,
    *,
    master_audio: Path | str | np.ndarray | None = None,
    sr: int = STEM_DSP_SR,
    beats: Sequence[float] = (),
    downbeats: Sequence[float] = (),
    bpm: float = 120.0,
    target_fps: int = 24,
    pre_beat_anticipation_frames: int = 2,
    blind_gut: BlindGutProfile | None = None,
    track_id: str = "",
    use_ml: bool = True,
) -> StemAutopsyReport:
    """Run Stage 5 Isolated Stem Autopsy on aligned stems (or fallback separation from master)."""
    _validate_args(
        sr=sr,
        bpm=bpm,
        target_fps=target_fps,
        pre_beat_anticipation_frames=pre_beat_anticipation_frames,
        stems=stems,
        master_audio=master_audio,
    )

    override_zones: list[FatigueZone] = (
        [z for z in blind_gut.fatigue_zones if z.severity > _FATIGUE_SEVERITY_THRESHOLD]
        if blind_gut is not None
        else []
    )

    loaded_stems, master_stereo, n_samples, master_len = _ingest_and_align_stems(
        stems=stems,
        master_audio=master_audio,
        input_sr=sr,
        target_sr=STEM_DSP_SR,
    )
    duration_sec = n_samples / float(STEM_DSP_SR)

    if n_samples < _MIN_ANALYSIS_SAMPLES:
        return StemAutopsyReport(
            track_id=track_id,
            bpm=float(bpm),
            target_fps=int(target_fps),
            pre_beat_anticipation_frames=int(pre_beat_anticipation_frames),
            stem_routing_summary=dict(STEM_AUTOPSY_LAYER_MAP),
            events=[],
            fatigue_override_zones=override_zones,
        )

    # Fallback stem separation when stems are omitted or incomplete.
    fallback_keys: set[str] = set()
    if master_stereo is not None and any(
        k not in loaded_stems for k in ("drums", "bass", "harmony_fx")
    ):
        fallback_keys = _populate_fallback_stems(
            loaded_stems=loaded_stems,
            master_stereo=master_stereo,
            master_source=master_audio,
            n_samples=n_samples,
            master_len=master_len,
            sr=STEM_DSP_SR,
            use_ml=use_ml,
        )
    fallback_max_sec: float | None = (
        master_len / float(STEM_DSP_SR)
        if master_stereo is not None and master_len < n_samples
        else None
    )

    for key in _CANONICAL_STEMS:
        if key not in loaded_stems:
            loaded_stems[key] = np.zeros((n_samples, 2), dtype=np.float32)

    beat_arr, downbeat_arr = _resolve_beat_grid(
        beats=beats,
        downbeats=downbeats,
        bpm=float(bpm),
        duration_sec=duration_sec,
    )

    # Check if everything is digital silence.
    max_amp = max(float(np.max(np.abs(arr))) for arr in loaded_stems.values())
    if max_amp < 1e-7:
        return StemAutopsyReport(
            track_id=track_id,
            bpm=float(bpm),
            target_fps=int(target_fps),
            pre_beat_anticipation_frames=int(pre_beat_anticipation_frames),
            stem_routing_summary=dict(STEM_AUTOPSY_LAYER_MAP),
            events=[],
            fatigue_override_zones=override_zones,
            stem_active_spans={key: [] for key in _CANONICAL_STEMS},
        )

    # Cross-stem bleed suppression (+6 dB dominance mask) + -42 dBFS noise gate.
    stem_active_spans: dict[StemAutopsyStem, list[TimeSpan]] = {}
    clean_stems, active_flags = _gate_bleed_and_noise(
        loaded_stems,
        sr=STEM_DSP_SR,
        override_zones=override_zones,
        out_spans=stem_active_spans,
    )

    raw_events: list[dict[str, Any]] = []

    if active_flags["vocals"]:
        raw_events.extend(
            _analyze_vocals(
                clean_stems["vocals"],
                sr=STEM_DSP_SR,
                override_zones=override_zones,
                use_ml=use_ml,
            )
        )
    clean_stems.pop("vocals", None)

    if active_flags["drums"] or any(active_flags[k] for k in ("vocals", "bass", "harmony_fx")):
        raw_events.extend(
            _analyze_drums(
                clean_stems["drums"],
                raw_drums=loaded_stems["drums"],
                other_stems={k: loaded_stems[k] for k in ("vocals", "bass", "harmony_fx")},
                sr=STEM_DSP_SR,
                bpm=float(bpm),
                beats=beat_arr,
                downbeats=downbeat_arr,
                drums_active=active_flags["drums"],
                override_zones=override_zones,
                dropout_max_sec=fallback_max_sec if "drums" in fallback_keys else None,
            )
        )
    clean_stems.pop("drums", None)

    if active_flags["bass"]:
        raw_events.extend(
            _analyze_bass(
                clean_stems["bass"],
                sr=STEM_DSP_SR,
                bpm=float(bpm),
                downbeats=downbeat_arr,
                override_zones=override_zones,
                use_ml=use_ml,
                dropout_max_sec=fallback_max_sec if "bass" in fallback_keys else None,
            )
        )
    clean_stems.pop("bass", None)

    raw_events.extend(
        _analyze_harmony_fx(
            clean_stems["harmony_fx"],
            aligned_stems=loaded_stems,
            master_stereo=master_stereo,
            sr=STEM_DSP_SR,
            bpm=float(bpm),
            beats=beat_arr,
            downbeats=downbeat_arr,
            harmony_active=active_flags["harmony_fx"],
            override_zones=override_zones,
            use_ml=use_ml,
        )
    )
    clean_stems.clear()

    drum_spans = stem_active_spans.get("drums", ())
    raw_events = [
        evt
        for evt in raw_events
        if evt.get("type") not in ("drum_fill_transition", "percussive_swell")
        or any(
            min(float(evt["audio_end_sec"]), sp.end) > max(float(evt["audio_start_sec"]), sp.start)
            for sp in drum_spans
        )
    ]

    events = _arbitrate_and_finalize(
        raw_events,
        beats=beat_arr,
        downbeats=downbeat_arr,
        bpm=float(bpm),
        target_fps=int(target_fps),
        pre_beat_frames=int(pre_beat_anticipation_frames),
        override_zones=override_zones,
    )

    return StemAutopsyReport(
        track_id=track_id,
        bpm=float(bpm),
        target_fps=int(target_fps),
        pre_beat_anticipation_frames=int(pre_beat_anticipation_frames),
        stem_routing_summary=dict(STEM_AUTOPSY_LAYER_MAP),
        events=events,
        fatigue_override_zones=override_zones,
        stem_active_spans=stem_active_spans,
    )


def write_stem_autopsy_events(report: StemAutopsyReport, out_path: Path) -> Path:
    """Atomically write ``stem_autopsy_events.json`` to ``out_path``."""
    if out_path.is_symlink():
        raise MediaToolError(f"Refusing to write stem autopsy events to symlink: {out_path}")
    if out_path.is_dir():
        raise MediaToolError(f"Refusing to write stem autopsy events to directory: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(out_path, report.model_dump_json(indent=2) + "\n")
    return out_path


def load_and_sum_stereo_stems(paths: Sequence[Path], *, sr: int = STEM_DSP_SR) -> np.ndarray:
    """Load multiple stem files, resample to ``sr``, and sum while preserving stereo."""
    if not paths:
        return np.zeros((0, 2), dtype=np.float32)
    out: np.ndarray | None = None
    for path in paths:
        arr = _load_stereo_input(path, input_sr=sr, target_sr=sr)
        if out is None:
            out = arr.astype(np.float32, copy=True)
        elif arr.shape[0] <= out.shape[0]:
            out[: arr.shape[0]] += arr
        else:
            grown = np.zeros((arr.shape[0], 2), dtype=np.float32)
            grown[: out.shape[0]] = out
            grown += arr
            out = grown
    return out if out is not None else np.zeros((0, 2), dtype=np.float32)


# --------------------------------------------------------------------------- Validation & I/O


_MIN_BPM = 10.0
_MAX_BPM = 600.0
_MAX_TARGET_FPS = 1000


def _validate_args(
    *,
    sr: int,
    bpm: float,
    target_fps: int,
    pre_beat_anticipation_frames: int,
    stems: Mapping[str, Path | str | np.ndarray] | None,
    master_audio: Path | str | np.ndarray | None,
) -> None:
    if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or int(sr) <= 0:
        raise MediaToolError(f"Sample rate must be a positive integer, got {sr!r}.")
    if (
        isinstance(bpm, bool)
        or not math.isfinite(float(bpm))
        or not (_MIN_BPM <= float(bpm) <= _MAX_BPM)
    ):
        raise MediaToolError(
            f"BPM must be a finite number in [{_MIN_BPM}, {_MAX_BPM}], got {bpm!r}."
        )
    if (
        isinstance(target_fps, bool)
        or not isinstance(target_fps, (int, np.integer))
        or not (1 <= int(target_fps) <= _MAX_TARGET_FPS)
    ):
        raise MediaToolError(
            f"target_fps must be an integer in [1, {_MAX_TARGET_FPS}], got {target_fps!r}."
        )
    if isinstance(pre_beat_anticipation_frames, bool) or not (
        1 <= pre_beat_anticipation_frames <= 3
    ):
        raise MediaToolError(
            f"pre_beat_anticipation_frames must be in [1, 3], got {pre_beat_anticipation_frames!r}."
        )
    if (stems is None or len(stems) == 0) and master_audio is None:
        raise MediaToolError("Either non-empty stems or master_audio must be provided.")


def _canonical_stem_name(raw_name: str) -> str:
    norm = raw_name.strip().lower().replace("-", "_").replace(" ", "_")
    if norm in _DIRECT_STEM_ALIASES:
        return _DIRECT_STEM_ALIASES[norm]
    role = stem_pack_mod.classify_stem_name(raw_name)
    if role in stem_pack_mod.VOCAL_ROLES:
        return "vocals"
    if role in stem_pack_mod.RHYTHM_ROLES:
        return "drums"
    if role == "bass":
        return "bass"
    return "harmony_fx"


def _load_stereo_input(
    item: Path | str | np.ndarray,
    *,
    input_sr: int,
    target_sr: int = STEM_DSP_SR,
) -> np.ndarray:
    if isinstance(item, (str, Path)):
        if isinstance(item, str) and "\x00" in item:
            raise MediaToolError(f"Invalid audio path containing NUL byte: {item!r}")
        item_path = Path(item)
        if not path_is_file(item_path):
            raise MediaToolError(f"Audio file not found: {item_path}")
        stereo, file_sr = _load_stereo_file(item_path)
        src_sr = file_sr if file_sr > 0 else input_sr
    else:
        stereo = _normalize_stereo(item, input_sr)
        src_sr = input_sr
    if src_sr != target_sr and stereo.shape[0] > 0:
        stereo = _resample_stereo(stereo, src_sr, target_sr)
    return stereo


def _load_stereo_file(path: Path) -> tuple[np.ndarray, int]:
    try:
        return _read_soundfile_stereo(path)
    except sf.LibsndfileError:
        from mvdirector import media

        with tempfile.TemporaryDirectory(prefix="mvd_sa_") as tmp:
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
        data = handle.read(dtype="float32", always_2d=True)
    return _normalize_stereo(data, file_sr), file_sr


def _normalize_stereo(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr <= 0:
        raise MediaToolError(f"Sample rate must be positive, got {sr}.")
    arr = np.asarray(audio)
    if arr.ndim == 0 or arr.ndim > 2:
        raise MediaToolError(
            f"Expected 1D or 2D audio array, got shape {arr.shape} (ndim={arr.ndim})."
        )
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float32)

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = np.float32(max(abs(info.min), info.max))
        arr_f = arr.astype(np.float32) / scale
    else:
        arr_f = np.asarray(arr, dtype=np.float32)

    if arr_f.ndim == 1:
        stereo = np.column_stack([arr_f, arr_f])
    else:
        if arr_f.shape[0] <= 8 and arr_f.shape[1] > arr_f.shape[0]:
            arr_f = arr_f.T
        n_ch = arr_f.shape[1]
        if n_ch == 0:
            return np.zeros((0, 2), dtype=np.float32)
        if n_ch == 1:
            stereo = np.column_stack([arr_f[:, 0], arr_f[:, 0]])
        elif n_ch == 2:
            stereo = arr_f
        elif n_ch >= 5:
            c = np.float32(0.70710678) * arr_f[:, 2]
            if n_ch >= 6:
                lfe = np.float32(0.35) * arr_f[:, 3]
                ls = np.float32(0.70710678) * arr_f[:, 4]
                rs = np.float32(0.70710678) * arr_f[:, 5]
                stereo = np.column_stack([arr_f[:, 0] + c + lfe + ls, arr_f[:, 1] + c + lfe + rs])
            else:
                ls = np.float32(0.70710678) * arr_f[:, 3]
                rs = np.float32(0.70710678) * arr_f[:, 4]
                stereo = np.column_stack([arr_f[:, 0] + c + ls, arr_f[:, 1] + c + rs])
        else:
            stereo = arr_f[:, :2]

    if not np.all(np.isfinite(stereo)):
        n_bad = int(np.sum(~np.isfinite(stereo)))
        log.warning("Replaced %d non-finite sample(s) with 0.0 in Stem Autopsy.", n_bad)
        stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0)

    return np.ascontiguousarray(stereo, dtype=np.float32)


def _resample_stereo(stereo: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or stereo.shape[0] == 0:
        return stereo
    try:
        import soxr

        resampled = soxr.resample(stereo, src_sr, dst_sr, quality="HQ")
        return np.asarray(resampled, dtype=np.float32)
    except ImportError:
        g = math.gcd(src_sr, dst_sr)
        return np.asarray(
            signal.resample_poly(stereo, dst_sr // g, src_sr // g, axis=0),
            dtype=np.float32,
        )


def _ingest_and_align_stems(
    *,
    stems: Mapping[str, Path | str | np.ndarray] | None,
    master_audio: Path | str | np.ndarray | None,
    input_sr: int,
    target_sr: int,
) -> tuple[dict[str, np.ndarray], np.ndarray | None, int, int]:
    buckets: dict[str, list[np.ndarray]] = {}
    if stems:
        for raw_name, source in stems.items():
            canon = _canonical_stem_name(raw_name)
            arr = _load_stereo_input(source, input_sr=input_sr, target_sr=target_sr)
            buckets.setdefault(canon, []).append(arr)

    master_stereo = (
        _load_stereo_input(master_audio, input_sr=input_sr, target_sr=target_sr)
        if master_audio is not None
        else None
    )
    master_len = master_stereo.shape[0] if master_stereo is not None else 0

    lengths = [arr.shape[0] for arrs in buckets.values() for arr in arrs]
    if master_stereo is not None:
        lengths.append(master_len)
    n_samples = max(lengths, default=0)

    aligned: dict[str, np.ndarray] = {}
    for canon, arrs in buckets.items():
        if len(arrs) == 1 and arrs[0].shape[0] == n_samples and arrs[0].dtype == np.float32:
            aligned[canon] = arrs[0]
            continue
        buf = np.zeros((n_samples, 2), dtype=np.float32)
        for arr in arrs:
            buf[: arr.shape[0]] += arr
        aligned[canon] = buf

    if master_stereo is not None and master_len < n_samples:
        padded = np.zeros((n_samples, 2), dtype=np.float32)
        padded[:master_len] = master_stereo
        master_stereo = padded

    return aligned, master_stereo, n_samples, master_len


# --------------------------------------------------------------------------- Fallback Separation


def _audio_sha256(source: Path | str | np.ndarray | None, fallback_arr: np.ndarray) -> str:
    h = hashlib.sha256()
    if isinstance(source, (str, Path)):
        src_path = Path(source)
        if src_path.is_file():
            with src_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            return h.hexdigest()
    h.update(str(fallback_arr.shape).encode("utf-8"))
    h.update(np.ascontiguousarray(fallback_arr, dtype=np.float32).tobytes())
    return h.hexdigest()


def _is_safe_cache_file(path: Path, cache_root: Path) -> bool:
    """True only for regular non-symlink files contained inside ``cache_root``."""
    try:
        if path.is_symlink() or not path.is_file():
            return False
        path.resolve().relative_to(cache_root)
        return True
    except (OSError, ValueError):
        return False


def _try_ml_separate(
    master_stereo: np.ndarray,
    master_source: Path | str | np.ndarray | None,
    *,
    sr: int,
    n_samples: int,
    master_len: int | None = None,
) -> dict[str, np.ndarray]:
    """Optional SHA-256 cached stem separation via ``audio_separator`` when installed."""
    sha = _audio_sha256(master_source, master_stereo)
    cache_dir = Path.home() / ".cache" / "mvdirector" / "stem_autopsy" / sha
    if cache_dir.is_symlink():
        log.warning("Refusing symlinked stem-autopsy cache directory: %s", cache_dir)
        return {}
    expected_map = {
        "vocals": ("vocals.wav",),
        "drums": ("drums.wav",),
        "bass": ("bass.wav",),
        "harmony_fx": ("harmony_fx.wav", "other.wav"),
        "instrumental": ("instrumental.wav",),
    }
    bound_n = n_samples if master_len is None else min(master_len, n_samples)

    def _load_cached() -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        if cache_dir.is_symlink() or not cache_dir.is_dir():
            return found
        cache_root = cache_dir.resolve()
        for canon, names in expected_map.items():
            for fname in names:
                cand = cache_dir / fname
                if not _is_safe_cache_file(cand, cache_root):
                    continue
                try:
                    arr = _load_stereo_input(cand, input_sr=sr, target_sr=sr)
                except (MediaToolError, sf.LibsndfileError, OSError) as exc:
                    log.debug("Ignoring corrupt cached stem %s: %s", cand, exc)
                    if _is_safe_cache_file(cand, cache_root):
                        cand.unlink(missing_ok=True)
                    continue
                buf = np.zeros((n_samples, 2), dtype=np.float32)
                copy_n = min(bound_n, arr.shape[0])
                buf[:copy_n] = arr[:copy_n]
                found[canon] = buf
                break
        if "drums" in found and "bass" in found:
            found.pop("instrumental", None)
        return found

    cached = _load_cached()
    if len(cached) >= 3 or ("vocals" in cached and "instrumental" in cached):
        return cached

    if importlib.util.find_spec("audio_separator") is None:
        return {}

    try:
        from audio_separator.separator import Separator

        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_root = cache_dir.resolve()
        mix_wav = cache_dir / "mix_input.wav"
        if mix_wav.is_symlink():
            log.warning("Refusing symlinked mix cache file: %s", mix_wav)
            return {}
        if not mix_wav.is_file():
            fd, tmp_name = tempfile.mkstemp(prefix=".mix_input_", suffix=".wav", dir=cache_dir)
            os.close(fd)
            tmp_mix = Path(tmp_name)
            try:
                sf.write(str(tmp_mix), master_stereo.astype(np.float32), sr)
                os.replace(tmp_mix, mix_wav)
            except BaseException:
                tmp_mix.unlink(missing_ok=True)
                raise
        sep = Separator(output_dir=str(cache_dir), output_format="wav")
        sep.load_model()
        out_files = sep.separate(str(mix_wav))
        mapped: list[tuple[Path, str]] = []
        for raw_out in out_files:
            out_path = Path(raw_out)
            if not out_path.is_absolute():
                out_path = cache_dir / out_path
            if not _is_safe_cache_file(out_path, cache_root):
                log.warning("Ignoring unsafe separator output outside cache dir: %s", raw_out)
                continue
            role = stem_pack_mod.classify_stem_name(out_path.stem)
            canon = (
                "instrumental" if role == "instrumental" else _canonical_stem_name(out_path.stem)
            )
            mapped.append((out_path, canon))
        has_drums_or_bass = any(c in ("drums", "bass") for _, c in mapped)
        for out_path, canon in mapped:
            if canon == "instrumental" and has_drums_or_bass:
                continue
            target_wav = cache_dir / f"{canon}.wav"
            if target_wav.is_symlink():
                log.warning("Refusing symlinked target cache file: %s", target_wav)
                continue
            if out_path != target_wav and not target_wav.is_file():
                out_path.replace(target_wav)
        return _load_cached()
    except Exception as exc:  # noqa: BLE001
        log.debug("ML stem separation unavailable/failed; falling back to CPU DSP: %s", exc)
        return {}


def _populate_fallback_stems(
    *,
    loaded_stems: dict[str, np.ndarray],
    master_stereo: np.ndarray,
    master_source: Path | str | np.ndarray | None,
    n_samples: int,
    master_len: int,
    sr: int,
    use_ml: bool,
) -> set[str]:
    populated: set[str] = set()
    ml_instrumental: np.ndarray | None = None
    if use_ml and master_len > 0:
        ml_stems = _try_ml_separate(
            master_stereo[:master_len],
            master_source,
            sr=sr,
            n_samples=n_samples,
            master_len=master_len,
        )
        ml_instrumental = ml_stems.pop("instrumental", None)
        for key, arr in ml_stems.items():
            if key not in loaded_stems:
                loaded_stems[key] = arr
                populated.add(key)

    if all(k in loaded_stems for k in ("drums", "bass", "harmony_fx")):
        return populated

    # Subtract already-provided/loaded stems so they do not leak into CPU fallback stems,
    # and clamp past master_len so shorter master_audio never creates phantom -stem tails.
    if ml_instrumental is not None:
        residual = ml_instrumental.copy()
        for key, arr in loaded_stems.items():
            if key != "vocals":
                residual -= arr
    else:
        residual = master_stereo.copy()
        for arr in loaded_stems.values():
            residual -= arr
    if master_len < n_samples:
        residual[master_len:] = 0.0

    if n_samples < _STFT_N_FFT or master_len == 0 or float(np.max(np.abs(residual))) < 1e-9:
        for key in ("drums", "bass", "harmony_fx"):
            if key not in loaded_stems:
                loaded_stems[key] = np.zeros((n_samples, 2), dtype=np.float32)
                populated.add(key)
        return populated

    # Deterministic CPU DSP fallback: stereo-power STFT HPSS + time-median harmonic-floor
    # suppression (eliminating low-frequency harmonic bleed into drums) + 180 Hz Butterworth split.
    res_l = np.asarray(residual[:, 0], dtype=np.float32)
    res_r = np.asarray(residual[:, 1], dtype=np.float32)
    same_lr = np.array_equal(res_l, res_r)
    z_l = librosa.stft(res_l, n_fft=_STFT_N_FFT, hop_length=_STFT_HOP)
    z_r = z_l if same_lr else librosa.stft(res_r, n_fft=_STFT_N_FFT, hop_length=_STFT_HOP)
    del residual, res_l, res_r
    mag_lr = np.sqrt(np.float32(0.5) * (np.abs(z_l) ** 2 + np.abs(z_r) ** 2)).astype(
        np.float32, copy=False
    )
    h_mag, p_mag = librosa.decompose.hpss(mag_lr)
    denom = h_mag + p_mag + np.float32(1e-12)
    mask_soft_p = p_mag / denom
    h_med = ndimage.median_filter(mag_lr, size=(1, 31), mode="reflect")
    p_excess = np.clip(
        (mag_lr - np.float32(1.4) * h_med) / (mag_lr + np.float32(1e-12)),
        np.float32(0.0),
        np.float32(1.0),
    )
    mask_p = (mask_soft_p * p_excess).astype(np.float32, copy=False)
    del mag_lr, h_mag, p_mag, denom, mask_soft_p, h_med, p_excess

    if "drums" not in loaded_stems:
        d_l = librosa.istft(z_l * mask_p, hop_length=_STFT_HOP, length=n_samples, dtype=np.float32)
        d_r = (
            d_l
            if z_r is z_l
            else librosa.istft(
                z_r * mask_p, hop_length=_STFT_HOP, length=n_samples, dtype=np.float32
            )
        )
        drums_arr = np.column_stack([d_l, d_r]).astype(np.float32, copy=False)
        if master_len < n_samples:
            drums_arr[master_len:] = 0.0
        loaded_stems["drums"] = drums_arr
        populated.add("drums")

    if "bass" not in loaded_stems or "harmony_fx" not in loaded_stems:
        mask_h = np.float32(1.0) - mask_p
        del mask_p
        h_l = librosa.istft(z_l * mask_h, hop_length=_STFT_HOP, length=n_samples, dtype=np.float32)
        h_r = (
            h_l
            if z_r is z_l
            else librosa.istft(
                z_r * mask_h, hop_length=_STFT_HOP, length=n_samples, dtype=np.float32
            )
        )
        del z_l, z_r, mask_h
        # Keep Butterworth IIR filtering in float64 for numerical stability, then store float32.
        harmonic_f64 = np.column_stack([h_l, h_r]).astype(np.float64)
        del h_l, h_r
        if "bass" not in loaded_stems:
            sos_lp = signal.butter(4, 180.0, btype="lowpass", fs=sr, output="sos")
            bass_arr = np.asarray(
                signal.sosfiltfilt(sos_lp, harmonic_f64, axis=0), dtype=np.float32
            )
            if master_len < n_samples:
                bass_arr[master_len:] = 0.0
            loaded_stems["bass"] = bass_arr
            populated.add("bass")
        if "harmony_fx" not in loaded_stems:
            sos_hp = signal.butter(4, 180.0, btype="highpass", fs=sr, output="sos")
            harm_arr = np.asarray(
                signal.sosfiltfilt(sos_hp, harmonic_f64, axis=0), dtype=np.float32
            )
            if master_len < n_samples:
                harm_arr[master_len:] = 0.0
            loaded_stems["harmony_fx"] = harm_arr
            populated.add("harmony_fx")
    else:
        del z_l, z_r, mask_p

    return populated


# --------------------------------------------------------------------------- Beat Grid & Gating


def _resolve_beat_grid(
    *,
    beats: Sequence[float],
    downbeats: Sequence[float],
    bpm: float,
    duration_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    beat_step = 60.0 / max(1e-6, bpm)
    if any(isinstance(b, bool) for b in beats) or any(isinstance(d, bool) for d in downbeats):
        raise MediaToolError("beats and downbeats must contain numeric timestamps, not booleans.")
    beat_list = [float(b) for b in beats if math.isfinite(float(b)) and float(b) >= 0.0]
    if not beat_list:
        n_b = max(1, int(math.ceil(max(duration_sec, beat_step) / beat_step)))
        beat_arr = np.arange(n_b, dtype=np.float64) * beat_step
    else:
        beat_arr = np.unique(np.asarray(beat_list, dtype=np.float64))

    db_list = [float(d) for d in downbeats if math.isfinite(float(d)) and float(d) >= 0.0]
    if not db_list:
        downbeat_arr = beat_arr[::4] if beat_arr.size >= 4 else beat_arr[:1]
    else:
        downbeat_arr = np.unique(np.asarray(db_list, dtype=np.float64))
    return beat_arr, downbeat_arr


def _extract_active_spans(
    rms_env: np.ndarray,
    env_times: np.ndarray,
    *,
    duration_sec: float,
    frame_sec: float,
    amp_thresh: float,
    merge_gap: float = 0.8,
) -> list[TimeSpan]:
    """Derive merged active ``TimeSpan`` intervals from a gated RMS envelope."""
    if rms_env.size == 0 or env_times.size == 0 or duration_sec <= 0.0:
        return []
    mask = rms_env >= amp_thresh
    raw_spans: list[tuple[float, float]] = []
    for i0, i1 in _contiguous_runs(mask, max_gap=0):
        t0 = round(max(0.0, float(env_times[i0])), 3)
        t1 = round(min(duration_sec, float(env_times[i1 - 1]) + frame_sec), 3)
        if t1 > t0:
            raw_spans.append((t0, t1))
    if not raw_spans:
        return []

    merged: list[list[float]] = [[raw_spans[0][0], raw_spans[0][1]]]
    for t0, t1 in raw_spans[1:]:
        if t0 - merged[-1][1] <= merge_gap:
            if t1 > merged[-1][1]:
                merged[-1][1] = t1
        else:
            merged.append([t0, t1])

    min_dur = 0.35 if duration_sec >= 0.70 else 0.10
    return [TimeSpan(start=s, end=e) for s, e in merged if round(e - s, 6) >= min_dur]


def _gate_bleed_and_noise(
    stems: Mapping[str, np.ndarray],
    *,
    sr: int,
    override_zones: Sequence[FatigueZone],
    out_spans: dict[StemAutopsyStem, list[TimeSpan]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    """Apply per-TF-bin +6 dB cross-stem dominance mask and -42 dBFS noise floor gate.

    Streams complex STFTs one stem at a time in ``float32``/``complex64`` so only the compact
    real-valued power spectrograms reside in RAM simultaneously (~75-85% lower peak memory than
    retaining all stereo ``complex128`` STFT matrices at once).
    """
    n_samples = next(iter(stems.values())).shape[0]
    if n_samples < _STFT_N_FFT:
        if out_spans is not None:
            for key in _CANONICAL_STEMS:
                out_spans[key] = []
        return (
            {key: np.zeros((n_samples, 2), dtype=np.float32) for key in _CANONICAL_STEMS},
            {key: False for key in _CANONICAL_STEMS},
        )
    powers: dict[str, np.ndarray] = {}
    same_lr_flags: dict[str, bool] = {}

    # Pass 1: compute compact float32 power spectrograms one stem at a time.
    for key in _CANONICAL_STEMS:
        l_ch = np.asarray(stems[key][:, 0], dtype=np.float32)
        r_ch = np.asarray(stems[key][:, 1], dtype=np.float32)
        is_mono_dup = bool(np.array_equal(l_ch, r_ch))
        same_lr_flags[key] = is_mono_dup
        z_l = librosa.stft(l_ch, n_fft=_STFT_N_FFT, hop_length=_STFT_HOP)
        if is_mono_dup:
            p_l = z_l.real * z_l.real + z_l.imag * z_l.imag
            powers[key] = np.asarray(p_l, dtype=np.float32)
            del z_l, p_l
        else:
            p_l = z_l.real * z_l.real + z_l.imag * z_l.imag
            del z_l
            z_r = librosa.stft(r_ch, n_fft=_STFT_N_FFT, hop_length=_STFT_HOP)
            p_r = z_r.real * z_r.real + z_r.imag * z_r.imag
            del z_r
            powers[key] = np.asarray(np.float32(0.5) * (p_l + p_r), dtype=np.float32)
            del p_l, p_r

    n_frames = powers["vocals"].shape[1]
    frame_times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=_STFT_HOP)
    in_override = np.zeros(n_frames, dtype=bool)
    for zone in override_zones:
        in_override |= (frame_times >= zone.start_sec) & (frame_times <= zone.end_sec)

    base_dom_ratio = np.float32(10.0 ** (_BLEED_DOMINANCE_DB / 10.0))
    boost_dom_ratio = np.float32(
        10.0 ** ((_BLEED_DOMINANCE_DB * _FATIGUE_SENSITIVITY_FACTOR) / 10.0)
    )
    dom_ratio_vec = np.where(in_override, boost_dom_ratio, base_dom_ratio).astype(np.float32)[
        None, :
    ]

    noise_amp_thresh = 10.0 ** (_NOISE_FLOOR_DBFS / 20.0)
    clean: dict[str, np.ndarray] = {}
    active: dict[str, bool] = {}

    # Pass 2: mask and invert one stem at a time so at most one complex64 STFT is live.
    for key in _CANONICAL_STEMS:
        stem_power = powers[key]
        if stem_power.size == 0 or float(np.max(stem_power)) <= 0.0:
            active[key] = False
            clean[key] = np.zeros((n_samples, 2), dtype=np.float32)
            if out_spans is not None:
                out_spans[key] = []
            continue

        other_powers = [powers[k] for k in _CANONICAL_STEMS if k != key]
        p_other = np.maximum.reduce(other_powers)
        dom_mask = (stem_power >= dom_ratio_vec * p_other).astype(np.float32)
        del p_other

        l_ch = np.asarray(stems[key][:, 0], dtype=np.float32)
        z_l = librosa.stft(l_ch, n_fft=_STFT_N_FFT, hop_length=_STFT_HOP)
        z_l *= dom_mask
        c_l = librosa.istft(z_l, hop_length=_STFT_HOP, length=n_samples, dtype=np.float32)
        del z_l

        if same_lr_flags[key]:
            c_r = c_l
        else:
            r_ch = np.asarray(stems[key][:, 1], dtype=np.float32)
            z_r = librosa.stft(r_ch, n_fft=_STFT_N_FFT, hop_length=_STFT_HOP)
            z_r *= dom_mask
            c_r = librosa.istft(z_r, hop_length=_STFT_HOP, length=n_samples, dtype=np.float32)
            del z_r
        del dom_mask

        arr_clean = np.column_stack([c_l, c_r]).astype(np.float32, copy=False)
        del c_l, c_r

        rms_env, env_times = _fast_stereo_rms_envelope(arr_clean, sr, frame_sec=0.10, hop_sec=0.05)
        is_active = bool(rms_env.size > 0 and float(np.max(rms_env)) >= noise_amp_thresh)
        active[key] = is_active
        clean[key] = arr_clean if is_active else np.zeros((n_samples, 2), dtype=np.float32)
        if out_spans is not None:
            if is_active:
                out_spans[key] = _extract_active_spans(
                    rms_env,
                    env_times,
                    duration_sec=n_samples / float(sr),
                    frame_sec=0.10,
                    amp_thresh=noise_amp_thresh,
                    merge_gap=1.35 if key == "drums" else 0.8,
                )
            else:
                out_spans[key] = []

    powers.clear()
    return clean, active


# --------------------------------------------------------------------------- DSP Helpers


def _windowed_rms_from_sq(
    sq: np.ndarray,
    sr: int,
    *,
    frame_sec: float,
    hop_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = sq.shape[0]
    frame_len = max(16, int(round(frame_sec * sr)))
    hop_len = max(8, int(round(hop_sec * sr)))
    if n < frame_len:
        if n == 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        rms = float(np.sqrt(max(0.0, float(np.mean(sq)))))
        return np.array([rms], dtype=np.float64), np.array([0.0], dtype=np.float64)

    starts = np.arange(0, n - frame_len + 1, hop_len, dtype=np.int64)
    csum = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
    energy = np.maximum(0.0, csum[starts + frame_len] - csum[starts])
    rms = np.sqrt(energy / float(frame_len))
    times = starts.astype(np.float64) / float(sr)
    return rms, times


def _fast_rms_envelope(
    mono: np.ndarray,
    sr: int,
    *,
    frame_sec: float,
    hop_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    return _windowed_rms_from_sq(mono * mono, sr, frame_sec=frame_sec, hop_sec=hop_sec)


def _fast_stereo_rms_envelope(
    stereo: np.ndarray,
    sr: int,
    *,
    frame_sec: float,
    hop_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    sq = 0.5 * (stereo[:, 0] * stereo[:, 0] + stereo[:, 1] * stereo[:, 1])
    return _windowed_rms_from_sq(sq, sr, frame_sec=frame_sec, hop_sec=hop_sec)


def _stereo_stft_power(
    stereo: np.ndarray,
    *,
    n_fft: int,
    hop_length: int,
    center: bool = True,
) -> np.ndarray:
    l_ch = np.asarray(stereo[:, 0], dtype=np.float32)
    r_ch = np.asarray(stereo[:, 1], dtype=np.float32)
    z_l = librosa.stft(l_ch, n_fft=n_fft, hop_length=hop_length, center=center)
    p_l = z_l.real * z_l.real + z_l.imag * z_l.imag
    del z_l
    if np.array_equal(l_ch, r_ch):
        return np.asarray(p_l, dtype=np.float32)
    z_r = librosa.stft(r_ch, n_fft=n_fft, hop_length=hop_length, center=center)
    p_r = z_r.real * z_r.real + z_r.imag * z_r.imag
    del z_r
    return np.asarray(np.float32(0.5) * (p_l + p_r), dtype=np.float32)


def _stereo_to_analysis_mono(stereo: np.ndarray) -> np.ndarray:
    """Collapse stereo to 1D without canceling purely anti-phase (L = -R) signals."""
    l_ch = stereo[:, 0]
    r_ch = stereo[:, 1]
    if np.array_equal(l_ch, r_ch):
        return l_ch
    mid = 0.5 * (l_ch + r_ch)
    side = 0.5 * (l_ch - r_ch)
    if float(np.mean(side * side)) > 2.0 * float(np.mean(mid * mid)):
        return side
    return mid


def _to_dbfs(rms: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(rms, 1e-9))


def _resample_mono_16k(mono_44k: np.ndarray, sr: int) -> np.ndarray:
    if sr == _ML_F0_SR or mono_44k.size == 0:
        return mono_44k
    try:
        import soxr

        return np.asarray(soxr.resample(mono_44k, sr, _ML_F0_SR, quality="HQ"), dtype=np.float64)
    except ImportError:
        g = math.gcd(sr, _ML_F0_SR)
        return np.asarray(
            signal.resample_poly(mono_44k, _ML_F0_SR // g, sr // g),
            dtype=np.float64,
        )


def _nccf_voicing_and_hnr(
    wav_16k: np.ndarray,
    *,
    sr: int = _ML_F0_SR,
    frame_sec: float = 0.040,
    hop_sec: float = 0.010,
    min_hz: float = 65.0,
    max_hz: float = 700.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(nccf, hnr_db, frame_times_sec)`` using FFT-NCCF autocorrelation."""
    frame_len = max(32, int(round(frame_sec * sr)))
    hop_len = max(16, int(round(hop_sec * sr)))
    if wav_16k.size < frame_len:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    min_lag = max(1, int(math.floor(sr / max(max_hz, 1.0))))
    max_lag = min(frame_len // 2, int(math.ceil(sr / max(min_hz, 1.0))))
    if max_lag <= min_lag:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    starts = np.arange(0, wav_16k.size - frame_len + 1, hop_len, dtype=np.int64)
    n_frames = starts.size
    nccf = np.zeros(n_frames, dtype=np.float64)
    hnr_db = np.full(n_frames, -20.0, dtype=np.float64)
    w = frame_len - max_lag
    n_fft = 1 << (frame_len + w - 1).bit_length()
    csum = np.concatenate(([0.0], np.cumsum(wav_16k * wav_16k, dtype=np.float64)))

    for idx, s0 in enumerate(starts):
        seg = wav_16k[s0 : s0 + frame_len]
        seg_zm = seg - float(np.mean(seg))
        x0 = seg_zm[:w]
        e0 = float(np.dot(x0, x0))
        if e0 <= 1e-12:
            continue
        corr = np.fft.irfft(
            np.fft.rfft(seg_zm, n=n_fft) * np.conj(np.fft.rfft(x0, n=n_fft)),
            n=n_fft,
        )[min_lag : max_lag + 1]
        el = np.maximum(
            0.0,
            csum[s0 + min_lag + w : s0 + max_lag + 1 + w] - csum[s0 + min_lag : s0 + max_lag + 1],
        )
        # Approximate zero-mean lag energy safely via segment energy.
        denom = np.sqrt(np.maximum(1e-18, e0 * el))
        best = float(np.clip(np.max(corr / denom), 0.0, 0.9995))
        nccf[idx] = best
        if best > 1e-4:
            hnr_db[idx] = float(
                np.clip(10.0 * math.log10(best / max(1e-4, 1.0 - best)), -20.0, 35.0)
            )

    times = starts.astype(np.float64) / float(sr)
    return nccf, hnr_db, times


def _extract_f0(
    wav_16k: np.ndarray,
    *,
    fmin: float,
    fmax: float,
    frame_length: int,
    hop_length: int = 160,
    use_ml: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract F0 contour at 10 ms hop via optional torchcrepe or librosa.yin CPU fallback."""
    if (
        use_ml
        and importlib.util.find_spec("torchcrepe") is not None
        and importlib.util.find_spec("torch") is not None
    ):
        try:
            import torch
            import torchcrepe

            audio_t = torch.from_numpy(wav_16k.astype(np.float32)).unsqueeze(0)
            f0_t, pd_t = torchcrepe.predict(
                audio_t,
                _ML_F0_SR,
                hop_length=hop_length,
                fmin=fmin,
                fmax=fmax,
                model="tiny",
                batch_size=512,
                device="cpu",
                return_periodicity=True,
            )
            f0_arr = np.asarray(f0_t.squeeze(0).detach().cpu().numpy(), dtype=np.float64)
            pd_arr = np.asarray(pd_t.squeeze(0).detach().cpu().numpy(), dtype=np.float64)
            f0_arr = np.where(np.isfinite(f0_arr) & (f0_arr > 0.0), f0_arr, 0.0)
            pd_arr = np.where(np.isfinite(pd_arr), np.clip(pd_arr, 0.0, 1.0), 0.0)
            return f0_arr, pd_arr
        except Exception as exc:  # noqa: BLE001
            log.debug("torchcrepe unavailable/failed; using librosa.yin: %s", exc)

    if wav_16k.size < frame_length:
        return np.zeros(0, dtype=np.float64), None

    # Chunk librosa.yin in frame-aligned windows (center=False makes every frame strictly local
    # to [k * hop_length : k * hop_length + frame_length]), avoiding multi-GB autocorrelation
    # matrices on full-length tracks while producing identical frame alignment.
    wav_f32 = np.asarray(wav_16k, dtype=np.float32)
    n_frames = 1 + (wav_f32.size - frame_length) // hop_length
    chunk_frames = 1024
    out = np.empty(n_frames, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f_start in range(0, n_frames, chunk_frames):
            f_end = min(n_frames, f_start + chunk_frames)
            s_start = f_start * hop_length
            s_end = (f_end - 1) * hop_length + frame_length
            chunk_f0 = librosa.yin(
                wav_f32[s_start:s_end],
                fmin=fmin,
                fmax=fmax,
                sr=_ML_F0_SR,
                frame_length=frame_length,
                hop_length=hop_length,
                center=False,
            )
            out[f_start:f_end] = chunk_f0[: f_end - f_start]
    return out, None


def _in_override_zone(start_sec: float, end_sec: float, zones: Sequence[FatigueZone]) -> bool:
    for z in zones:
        if end_sec > start_sec:
            if min(end_sec, z.end_sec) > max(start_sec, z.start_sec):
                return True
        elif z.start_sec <= start_sec <= z.end_sec:
            return True
    return False


def _contiguous_runs(mask: np.ndarray, max_gap: int = 0) -> list[tuple[int, int]]:
    """Return inclusive-exclusive index spans ``(i0, i1)`` of True runs in ``mask``."""
    if mask.size == 0 or not np.any(mask):
        return []
    work = mask.copy()
    if max_gap > 0:
        idx = np.flatnonzero(work)
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < (b - a) <= max_gap + 1:
                work[a + 1 : b] = True
    padded = np.concatenate(([False], work, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _bandpass_sos(
    mono: np.ndarray,
    lo_hz: float,
    hi_hz: float,
    sr: int,
) -> np.ndarray:
    nyq = 0.48 * sr
    lo = max(5.0, min(lo_hz, nyq - 10.0))
    hi = min(hi_hz, nyq)
    if hi <= lo or mono.size < 32:
        return np.zeros_like(mono)
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return np.asarray(signal.sosfiltfilt(sos, mono), dtype=np.float64)


def _bandpass_stereo(
    stereo: np.ndarray,
    lo_hz: float,
    hi_hz: float,
    sr: int,
) -> np.ndarray:
    l_f = _bandpass_sos(stereo[:, 0], lo_hz, hi_hz, sr)
    r_f = (
        l_f
        if np.array_equal(stereo[:, 0], stereo[:, 1])
        else _bandpass_sos(stereo[:, 1], lo_hz, hi_hz, sr)
    )
    return np.column_stack([l_f, r_f])


def _bandpass_stereo_rms(
    stereo: np.ndarray,
    lo_hz: float,
    hi_hz: float,
    sr: int,
    *,
    frame_sec: float,
    hop_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    filtered = _bandpass_stereo(stereo, lo_hz, hi_hz, sr)
    return _fast_stereo_rms_envelope(filtered, sr, frame_sec=frame_sec, hop_sec=hop_sec)


# --------------------------------------------------------------------------- Analyzer 1: Vocals


def _analyze_vocals(
    clean_stereo: np.ndarray,
    *,
    sr: int,
    override_zones: Sequence[FatigueZone],
    use_ml: bool,
) -> list[dict[str, Any]]:
    mono_44k = _stereo_to_analysis_mono(clean_stereo)
    wav_16k = _resample_mono_16k(mono_44k, sr)
    hop_sec = 0.010
    frame_sec = 0.040

    rms_44k, times_44k = _fast_stereo_rms_envelope(
        clean_stereo, sr, frame_sec=frame_sec, hop_sec=hop_sec
    )
    nccf_16k, hnr_16k, times_16k = _nccf_voicing_and_hnr(
        wav_16k, sr=_ML_F0_SR, frame_sec=frame_sec, hop_sec=hop_sec
    )
    f0_16k, ml_periodicity = _extract_f0(
        wav_16k, fmin=65.0, fmax=700.0, frame_length=1024, hop_length=160, use_ml=use_ml
    )

    n = min(rms_44k.size, nccf_16k.size, f0_16k.size if f0_16k.size else nccf_16k.size)
    if n < 5:
        return []
    rms = rms_44k[:n]
    rms_db = _to_dbfs(rms)
    times = times_44k[:n]
    nccf = nccf_16k[:n]
    if ml_periodicity is not None and ml_periodicity.size >= n:
        ml_p = ml_periodicity[:n]
        nccf = np.where(np.isfinite(ml_p), np.maximum(nccf, np.clip(ml_p, 0.0, 1.0)), nccf)
    hnr = hnr_16k[:n]
    f0 = f0_16k[:n] if f0_16k.size >= n else np.full(n, 220.0, dtype=np.float64)

    # Optional ML hooks for VAD and clinical HNR when installed.
    vad_mask: np.ndarray | None = None
    if (
        use_ml
        and importlib.util.find_spec("silero_vad") is not None
        and importlib.util.find_spec("torch") is not None
    ):
        try:
            import torch
            from silero_vad import get_speech_timestamps, load_silero_vad

            vad_model = load_silero_vad()
            stamps = get_speech_timestamps(
                torch.from_numpy(wav_16k.astype(np.float32)), vad_model, sampling_rate=_ML_F0_SR
            )
            vad_mask = np.zeros(n, dtype=bool)
            for seg in stamps:
                t0 = seg["start"] / float(_ML_F0_SR)
                t1 = seg["end"] / float(_ML_F0_SR)
                vad_mask |= (times >= t0) & (times <= t1)
        except Exception as exc:  # noqa: BLE001
            log.debug("silero_vad unavailable/failed; using NCCF VAD: %s", exc)

    if use_ml and importlib.util.find_spec("parselmouth") is not None:
        try:
            import parselmouth

            snd = parselmouth.Sound(wav_16k, sampling_frequency=_ML_F0_SR)
            harm = snd.to_harmonicity_cc(time_step=hop_sec, minimum_pitch=65.0)
            pm_vals = np.array([harm.get_value(float(t + 0.02)) for t in times], dtype=np.float64)
            valid_pm = np.isfinite(pm_vals) & (pm_vals > -100.0)
            hnr = np.where(valid_pm, pm_vals, hnr)
        except Exception as exc:  # noqa: BLE001
            log.debug("parselmouth unavailable/failed; using NCCF HNR: %s", exc)

    # Per-frame spectral ratios (0-1 kHz, 2-6 kHz, 2-7 kHz) at exact 10 ms hop.
    hop_44k = max(1, int(round(hop_sec * sr)))
    n_fft = 2048
    p_spec_full = _stereo_stft_power(clean_stereo, n_fft=n_fft, hop_length=hop_44k, center=False)
    m = min(n, p_spec_full.shape[1])
    rms, rms_db, times, nccf, hnr, f0 = (
        rms[:m],
        rms_db[:m],
        times[:m],
        nccf[:m],
        hnr[:m],
        f0[:m],
    )
    if vad_mask is not None:
        vad_mask = vad_mask[:m]
    p_spec = p_spec_full[:, :m]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    e_total = np.sum(p_spec, axis=0) + 1e-18
    e_low = np.sum(p_spec[freqs <= 1000.0], axis=0)
    e_2_6k = np.sum(p_spec[(freqs >= 2000.0) & (freqs <= 6000.0)], axis=0)
    e_2_7k = np.sum(p_spec[(freqs >= 2000.0) & (freqs <= 7000.0)], axis=0)
    hf_asp_ratio = e_2_7k / e_total
    spectral_tilt_db = 10.0 * np.log10((e_low + 1e-18) / (e_2_6k + 1e-18))

    active_mask = rms_db >= _NOISE_FLOOR_DBFS
    voiced_mask = active_mask & (nccf >= 0.45)
    if vad_mask is not None:
        voiced_mask = voiced_mask | (active_mask & vad_mask & (nccf >= 0.30))

    events: list[dict[str, Any]] = []

    # 1. vocal_breath_intake
    voiced_phrases = [
        (i0, i1)
        for i0, i1 in _contiguous_runs(voiced_mask, max_gap=4)
        if (i1 - i0) * hop_sec >= 0.25
    ]
    for p0, _p1 in voiced_phrases:
        t_phrase = float(times[p0])
        look_start = max(0, p0 - int(round(0.60 / hop_sec)))
        if p0 <= look_start:
            continue
        sub_slice = slice(look_start, p0)
        sub_override = _in_override_zone(float(times[look_start]), t_phrase, override_zones)
        asp_thresh = 0.45 * (_FATIGUE_SENSITIVITY_FACTOR if sub_override else 1.0)
        db_floor = _NOISE_FLOOR_DBFS - (2.2 if sub_override else 0.0)
        breath_mask = (
            (rms_db[sub_slice] >= db_floor)
            & (hf_asp_ratio[sub_slice] >= asp_thresh)
            & ((nccf[sub_slice] < 0.35) | (hnr[sub_slice] < 4.0))
        )
        runs = _contiguous_runs(breath_mask, max_gap=2)
        for r0, r1 in reversed(runs):
            b0, b1 = look_start + r0, look_start + r1
            dur_s = (b1 - b0) * hop_sec
            gap_to_phrase = t_phrase - float(times[b1 - 1] + frame_sec)
            if 0.07 <= dur_s <= 0.55 and gap_to_phrase <= 0.35:
                t_start = float(times[b0])
                t_end = float(times[b1 - 1] + frame_sec)
                events.append(
                    {
                        "stem": "vocals",
                        "type": "vocal_breath_intake",
                        "audio_start_sec": t_start,
                        "audio_end_sec": max(t_start + 0.05, t_end),
                        "confidence": round(
                            min(0.96, 0.72 + 0.25 * float(np.mean(hf_asp_ratio[b0:b1]))), 3
                        ),
                        "priority": "high",
                        "metrics": {
                            "hnr_db": round(float(np.mean(hnr[b0:b1])), 3),
                            "hf_aspiration_ratio": round(float(np.mean(hf_asp_ratio[b0:b1])), 3),
                        },
                        "director_cue": "push_tight_closeup",
                        "editorial_lock": False,
                    }
                )
                break

    # 2. vocal_delivery_regime (whisper/breathy vs harsh/screamed vs full-voice belt)
    # Classify on local 0.50s windows strictly over active frames (never averaging -180 dBFS
    # silent gaps or blending seamless whisper/scream -> clean chorus transitions), then group
    # adjacent same-regime windows >= 0.65s.
    active_voiced_f0 = f0[active_mask & voiced_mask & (f0 >= 65.0) & (f0 <= 700.0)]
    median_active_rms_db = float(np.median(rms_db[active_mask])) if np.any(active_mask) else -30.0
    win_frames = max(1, int(round(0.50 / hop_sec)))
    min_tail_frames = max(1, win_frames // 2)
    whisper_rms_ceiling = -14.0
    harsh_hnr_max = 4.0
    harsh_voiced_max = 0.45
    harsh_rms_floor = -14.0

    def _window_stats(
        w0: int, w1: int
    ) -> tuple[float, float, float, float, float, float, float] | None:
        w_act = active_mask[w0:w1]
        if not np.any(w_act):
            return None
        act_rms = rms[w0:w1][w_act]
        lin_rms = float(np.sqrt(np.mean(act_rms * act_rms)))
        w_rms_db = float(_to_dbfs(np.array([lin_rms], dtype=np.float64))[0])
        w_rel_rms_db = w_rms_db - median_active_rms_db
        w_hnr = float(np.mean(hnr[w0:w1][w_act]))
        w_tilt = float(np.mean(spectral_tilt_db[w0:w1][w_act]))
        w_v_frac = float(np.mean(voiced_mask[w0:w1][w_act]))
        span_f0 = f0[w0:w1][w_act & voiced_mask[w0:w1]]
        med_f0 = float(np.median(span_f0)) if span_f0.size else 0.0
        f0_pct = (
            float(np.mean(active_voiced_f0 <= med_f0) * 100.0)
            if active_voiced_f0.size and med_f0 > 0.0
            else 50.0
        )
        return w_hnr, w_tilt, w_rms_db, w_rel_rms_db, w_v_frac, med_f0, f0_pct

    for s0, s1 in _contiguous_runs(active_mask, max_gap=20):
        dur_s = (s1 - s0) * hop_sec
        if dur_s < 0.65:
            continue

        chunks: list[tuple[int, int]] = []
        pos = s0
        while pos < s1:
            end_pos = min(s1, pos + win_frames)
            if s1 - end_pos < min_tail_frames:
                end_pos = s1
            chunks.append((pos, end_pos))
            pos = end_pos

        labeled: list[tuple[int, int, str | None]] = []
        for c0, c1 in chunks:
            stats = _window_stats(c0, c1)
            if stats is None:
                labeled.append((c0, c1, None))
                continue
            c_hnr, c_tilt, c_rms_db, c_rel_rms_db, c_v_frac, c_med_f0, c_f0_pct = stats
            c_in_ov = _in_override_zone(
                float(times[c0]), float(times[c1 - 1] + frame_sec), override_zones
            )
            hnr_whisper_max = 4.5 if c_in_ov else 4.0
            belt_rms_floor = -23.0 if c_in_ov else -20.0
            belt_f0_floor = 270.0 if c_in_ov else 310.0

            cue: str | None = None
            if (
                c_hnr < hnr_whisper_max
                and c_tilt < 0.0
                and c_rms_db < whisper_rms_ceiling
                and c_rel_rms_db <= 2.0
            ):
                cue = WHISPER_DELIVERY_CUE
            elif (
                c_hnr < harsh_hnr_max
                and c_v_frac < harsh_voiced_max
                and c_rms_db >= harsh_rms_floor
            ):
                cue = HARSH_DELIVERY_CUE
            elif (
                c_hnr >= 8.0
                and c_v_frac >= 0.60
                and c_rms_db >= belt_rms_floor
                and (c_med_f0 >= belt_f0_floor or (c_f0_pct >= 70.0 and c_rel_rms_db >= 2.0))
            ):
                cue = BELT_DELIVERY_CUE
            labeled.append((c0, c1, cue))

        groups: list[tuple[int, int, str]] = []
        for c0, c1, cue in labeled:
            if cue is None:
                continue
            if groups and groups[-1][2] == cue and c0 <= groups[-1][1]:
                groups[-1] = (groups[-1][0], c1, cue)
            else:
                groups.append((c0, c1, cue))

        for g0, g1, cue in groups:
            if (g1 - g0) * hop_sec < 0.65:
                continue
            g_stats = _window_stats(g0, g1)
            if g_stats is None:
                continue
            g_hnr, g_tilt, g_rms_db, g_rel_rms_db, g_v_frac, _g_med_f0, g_f0_pct = g_stats
            t_start = float(times[g0])
            t_end = float(times[g1 - 1] + frame_sec)
            if cue == WHISPER_DELIVERY_CUE:
                events.append(
                    {
                        "stem": "vocals",
                        "type": "vocal_delivery_regime",
                        "audio_start_sec": t_start,
                        "audio_end_sec": t_end,
                        "confidence": 0.85,
                        "priority": "medium",
                        "metrics": {
                            "hnr_db": round(g_hnr, 3),
                            "spectral_tilt_db": round(g_tilt, 3),
                            "rms_rel_median_db": round(g_rel_rms_db, 3),
                            "f0_percentile": round(g_f0_pct, 2),
                        },
                        "director_cue": WHISPER_DELIVERY_CUE,
                        "editorial_lock": False,
                    }
                )
            elif cue == HARSH_DELIVERY_CUE:
                events.append(
                    {
                        "stem": "vocals",
                        "type": "vocal_delivery_regime",
                        "audio_start_sec": t_start,
                        "audio_end_sec": t_end,
                        "confidence": 0.85,
                        "priority": "high",
                        "metrics": {
                            "hnr_db": round(g_hnr, 3),
                            "spectral_tilt_db": round(g_tilt, 3),
                            "rms_db": round(g_rms_db, 3),
                            "rms_rel_median_db": round(g_rel_rms_db, 3),
                            "voiced_fraction": round(g_v_frac, 3),
                            "f0_percentile": round(g_f0_pct, 2),
                        },
                        "director_cue": HARSH_DELIVERY_CUE,
                        "editorial_lock": False,
                    }
                )
            else:
                events.append(
                    {
                        "stem": "vocals",
                        "type": "vocal_delivery_regime",
                        "audio_start_sec": t_start,
                        "audio_end_sec": t_end,
                        "confidence": 0.88,
                        "priority": "high",
                        "metrics": {
                            "hnr_db": round(g_hnr, 3),
                            "spectral_tilt_db": round(g_tilt, 3),
                            "rms_rel_median_db": round(g_rel_rms_db, 3),
                            "f0_percentile": round(g_f0_pct, 2),
                        },
                        "director_cue": BELT_DELIVERY_CUE,
                        "editorial_lock": False,
                    }
                )

    # 3. vocal_vulnerability_peak (pitch cracks / micro-breaks / expressive vibrato -> hard lock)
    vuln_candidates: list[dict[str, Any]] = []
    # (a) Pitch cracks & 20-70 ms unvoiced dips inside voiced syllables
    for s0, s1 in _contiguous_runs(voiced_mask, max_gap=10):
        if (s1 - s0) * hop_sec < 0.45:
            continue
        for idx in range(s0 + 10, s1 - 10):
            if not (voiced_mask[idx - 5] and voiced_mask[idx + 5]):
                continue
            pre_f0 = float(np.median(f0[idx - 10 : idx - 2]))
            post_f0 = float(np.median(f0[idx + 3 : idx + 11]))
            if pre_f0 > 65.0 and post_f0 > 65.0:
                jump_st = abs(12.0 * math.log2(post_f0 / pre_f0))
                t_c = float(times[idx])
                in_ov = _in_override_zone(t_c - 0.1, t_c + 0.1, override_zones)
                thresh_st = 3.0 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
                if jump_st > thresh_st and abs(jump_st - 12.0) > 0.35:
                    vuln_candidates.append(
                        {
                            "stem": "vocals",
                            "type": "vocal_vulnerability_peak",
                            "audio_start_sec": max(0.0, t_c - 0.15),
                            "audio_end_sec": t_c + 0.25,
                            "confidence": round(min(0.97, 0.78 + 0.03 * jump_st), 3),
                            "priority": "critical",
                            "metrics": {"pitch_jump_semitones": round(jump_st, 3)},
                            "director_cue": "lock_unbroken_eyeline",
                            "editorial_lock": True,
                        }
                    )
        # Unvoiced 20-70 ms micro-break dip inside a sustained tonal voiced syllable.
        # Require >=150 ms of voiced context on both sides and tonal HNR so rapid staccato
        # speech/rap plosives (p/t/k) do not flood the timeline with critical editorial locks.
        dip_mask = ~voiced_mask[s0:s1]
        min_flank = max(1, int(round(0.15 / hop_sec)))
        run_len = s1 - s0
        for d0, d1 in _contiguous_runs(dip_mask, max_gap=0):
            dip_ms = (d1 - d0) * hop_sec * 1000.0
            if not (20.0 <= dip_ms <= 75.0):
                continue
            if d0 < min_flank or (run_len - d1) < min_flank:
                continue
            pre_v = voiced_mask[s0 + d0 - min_flank : s0 + d0]
            post_v = voiced_mask[s0 + d1 : s0 + d1 + min_flank]
            if float(np.mean(pre_v)) < 0.85 or float(np.mean(post_v)) < 0.85:
                continue
            flank_hnr = float(
                np.mean(
                    np.concatenate(
                        [
                            hnr[s0 + d0 - min_flank : s0 + d0],
                            hnr[s0 + d1 : s0 + d1 + min_flank],
                        ]
                    )
                )
            )
            if flank_hnr < 6.0:
                continue
            t_d = float(times[s0 + d0])
            vuln_candidates.append(
                {
                    "stem": "vocals",
                    "type": "vocal_vulnerability_peak",
                    "audio_start_sec": max(0.0, t_d - 0.10),
                    "audio_end_sec": t_d + (dip_ms / 1000.0) + 0.15,
                    "confidence": 0.87,
                    "priority": "critical",
                    "metrics": {"unvoiced_dip_ms": round(dip_ms, 2)},
                    "director_cue": "lock_unbroken_eyeline",
                    "editorial_lock": True,
                }
            )

    # (b) Expressive vibrato (4.5-7.5 Hz, extent > 40 cents)
    for s0, s1 in _contiguous_runs(voiced_mask, max_gap=2):
        if (s1 - s0) * hop_sec < 0.65:
            continue
        seg_f0 = np.clip(f0[s0:s1], 65.0, 700.0)
        cents = 1200.0 * np.log2(seg_f0 / float(np.median(seg_f0)))
        win_len = int(round(0.60 / hop_sec))
        step = max(5, int(round(0.20 / hop_sec)))
        for k in range(0, cents.size - win_len + 1, step):
            w_cents = cents[k : k + win_len]
            w_detrend = w_cents - np.mean(w_cents)
            spec = np.abs(np.fft.rfft(w_detrend * np.hanning(win_len))) ** 2
            f_vib = np.fft.rfftfreq(win_len, d=hop_sec)
            vib_band = (f_vib >= 4.5) & (f_vib <= 7.5)
            total_ac = float(np.sum(spec[f_vib >= 1.5])) + 1e-12
            vib_power = float(np.sum(spec[vib_band]))
            if vib_power / total_ac < 0.35:
                continue
            peak_idx = int(np.argmax(spec * vib_band))
            vib_rate = float(f_vib[peak_idx])
            sos_v = signal.butter(2, [4.0, 8.0], btype="bandpass", fs=1.0 / hop_sec, output="sos")
            band_sig = signal.sosfiltfilt(sos_v, w_detrend)
            extent_cents = float(math.sqrt(2.0) * np.std(band_sig))
            t_start = float(times[s0 + k])
            t_end = float(times[s0 + k + win_len - 1] + frame_sec)
            in_ov = _in_override_zone(t_start, t_end, override_zones)
            thresh_cents = 40.0 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
            if extent_cents > thresh_cents:
                vuln_candidates.append(
                    {
                        "stem": "vocals",
                        "type": "vocal_vulnerability_peak",
                        "audio_start_sec": t_start,
                        "audio_end_sec": t_end,
                        "confidence": round(min(0.96, 0.75 + extent_cents / 250.0), 3),
                        "priority": "critical",
                        "metrics": {
                            "vibrato_rate_hz": round(vib_rate, 3),
                            "vibrato_extent_cents": round(extent_cents, 2),
                        },
                        "director_cue": "lock_unbroken_eyeline",
                        "editorial_lock": True,
                    }
                )

    events.extend(_merge_overlapping_candidates(vuln_candidates, gap_sec=0.8))

    # 4. vocal_stereo_stack (inter-channel corr < 0.55, Side/Mid surge > +6 dB, chroma entropy jump)
    win_n = int(round(0.25 * sr))
    hop_n = int(round(0.10 * sr))
    if clean_stereo.shape[0] >= win_n:
        n_w = 1 + (clean_stereo.shape[0] - win_n) // hop_n
        corrs = np.ones(n_w, dtype=np.float64)
        sm_dbs = np.full(n_w, -60.0, dtype=np.float64)
        w_rms_db = np.full(n_w, -90.0, dtype=np.float64)
        w_times = np.arange(n_w, dtype=np.float64) * 0.10

        for idx in range(n_w):
            seg = clean_stereo[idx * hop_n : idx * hop_n + win_n]
            l_ch, r_ch = seg[:, 0], seg[:, 1]
            mid = 0.5 * (l_ch + r_ch)
            side = 0.5 * (l_ch - r_ch)
            m_rms = float(np.sqrt(np.mean(mid * mid)))
            s_rms = float(np.sqrt(np.mean(side * side)))
            w_rms_db[idx] = 20.0 * math.log10(max(m_rms, s_rms, 1e-9))
            sm_dbs[idx] = 20.0 * math.log10(max(s_rms, 1e-9) / max(m_rms, 1e-9))
            denom = float(np.linalg.norm(l_ch) * np.linalg.norm(r_ch))
            if denom > 1e-12:
                corrs[idx] = float(np.dot(l_ch, r_ch) / denom)

        active_w = w_rms_db >= -36.0
        if np.any(active_w):
            baseline_sm = max(-40.0, float(np.percentile(sm_dbs[active_w], 25)))
            p_voc_4096 = _stereo_stft_power(clean_stereo, n_fft=4096, hop_length=hop_n)
            chroma = librosa.feature.chroma_stft(S=p_voc_4096, sr=sr, tuning=0.0)
            cw = min(n_w, chroma.shape[1])
            c_slice = chroma[:, :cw] + 1e-12
            c_prob = c_slice / np.sum(c_slice, axis=0, keepdims=True)
            c_ent = -np.sum(c_prob * np.log2(c_prob), axis=0) / math.log2(12.0)

            stack_mask = np.zeros(cw, dtype=bool)
            for idx in range(cw):
                if not active_w[idx]:
                    continue
                in_ov = _in_override_zone(
                    float(w_times[idx]), float(w_times[idx] + 0.25), override_zones
                )
                corr_max = 0.68 if in_ov else 0.55
                sm_delta_min = 6.0 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
                ent_min = 0.42 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
                if (
                    corrs[idx] < corr_max
                    and ((sm_dbs[idx] - baseline_sm) > sm_delta_min or sm_dbs[idx] > -3.0)
                    and c_ent[idx] >= ent_min
                ):
                    stack_mask[idx] = True

            for s0, s1 in _contiguous_runs(stack_mask, max_gap=2):
                if (s1 - s0) * 0.10 < 0.40:
                    continue
                t_start = float(w_times[s0])
                t_end = float(w_times[s1 - 1] + 0.25)
                events.append(
                    {
                        "stem": "vocals",
                        "type": "vocal_stereo_stack",
                        "audio_start_sec": t_start,
                        "audio_end_sec": t_end,
                        "confidence": 0.90,
                        "priority": "high",
                        "metrics": {
                            "stereo_correlation": round(float(np.mean(corrs[s0:s1])), 3),
                            "side_mid_delta_db": round(
                                float(np.mean(sm_dbs[s0:s1]) - baseline_sm), 3
                            ),
                            "chroma_entropy": round(float(np.mean(c_ent[s0:s1])), 3),
                        },
                        "director_cue": "widen_shot_scale_or_angle_swap",
                        "editorial_lock": False,
                    }
                )

    return events


# --------------------------------------------------------------------------- Analyzer 2: Drums


def _analyze_drums(
    clean_stereo: np.ndarray,
    *,
    raw_drums: np.ndarray,
    other_stems: Mapping[str, np.ndarray],
    sr: int,
    bpm: float,
    beats: np.ndarray,
    downbeats: np.ndarray,
    drums_active: bool,
    override_zones: Sequence[FatigueZone],
    dropout_max_sec: float | None = None,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    beat_sec = 60.0 / max(1e-6, bpm)

    if drums_active:
        # 1. drum_fill_transition: 16th-note 3-band transient strength vs rolling 4-bar template
        rk, tk = _bandpass_stereo_rms(clean_stereo, 30.0, 120.0, sr, frame_sec=0.015, hop_sec=0.005)
        rsb, _ = _bandpass_stereo_rms(
            clean_stereo, 150.0, 400.0, sr, frame_sec=0.015, hop_sec=0.005
        )
        rss, _ = _bandpass_stereo_rms(
            clean_stereo, 2000.0, 5000.0, sr, frame_sec=0.015, hop_sec=0.005
        )
        rh, _ = _bandpass_stereo_rms(
            clean_stereo, 6000.0, 16000.0, sr, frame_sec=0.015, hop_sec=0.005
        )
        onset_times = tk + 0.0075
        drum_peak = max(
            float(np.max(rk)) if rk.size else 0.0,
            float(np.max(rsb)) if rsb.size else 0.0,
            float(np.max(rss)) if rss.size else 0.0,
            float(np.max(rh)) if rh.size else 0.0,
            1e-6,
        )
        ref_floor = max(1e-4, 0.05 * drum_peak)
        k_ref = max(ref_floor, float(np.percentile(rk, 99))) if rk.size else ref_floor
        sb_ref = max(ref_floor, float(np.percentile(rsb, 99))) if rsb.size else ref_floor
        ss_ref = max(ref_floor, float(np.percentile(rss, 99))) if rss.size else ref_floor
        h_ref = max(ref_floor, float(np.percentile(rh, 99))) if rh.size else ref_floor

        raw_k = np.maximum(0.0, np.diff(rk, prepend=0.0)) / k_ref
        raw_sn = np.maximum(
            np.maximum(0.0, np.diff(rsb, prepend=0.0)) / sb_ref,
            np.maximum(0.0, np.diff(rss, prepend=0.0)) / ss_ref,
        )
        raw_h = np.maximum(0.0, np.diff(rh, prepend=0.0)) / h_ref
        peak_dist = max(4, int(round(0.040 / 0.005)))
        band_envs: list[np.ndarray] = []
        for raw_b in (raw_k, raw_sn, raw_h):
            pks, _ = signal.find_peaks(raw_b, height=0.12, distance=peak_dist)
            env_b = np.zeros_like(raw_b)
            env_b[pks] = raw_b[pks]
            band_envs.append(env_b)

        n_samples_d = clean_stereo.shape[0]
        bar_starts = (
            downbeats
            if downbeats.size >= 2
            else np.arange(0.0, n_samples_d / float(sr), 4.0 * beat_sec)
        )
        n_bars = bar_starts.size
        if n_bars >= 2:
            bar_bands = np.zeros((n_bars, 3, 16), dtype=np.float64)
            bar_vecs = np.zeros((n_bars, 16), dtype=np.float64)
            bar_rms = np.zeros(n_bars, dtype=np.float64)
            for b_idx in range(n_bars):
                b0 = float(bar_starts[b_idx])
                b1 = float(bar_starts[b_idx + 1]) if b_idx + 1 < n_bars else b0 + 4.0 * beat_sec
                if b1 <= b0:
                    continue
                s_i0 = max(0, int(b0 * sr))
                s_i1 = min(n_samples_d, int(b1 * sr))
                if s_i1 > s_i0:
                    seg_b = clean_stereo[s_i0:s_i1]
                    bar_rms[b_idx] = float(
                        np.sqrt(0.5 * np.mean(seg_b[:, 0] ** 2 + seg_b[:, 1] ** 2))
                    )
                slot_shift = 0.25 * ((b1 - b0) / 16.0)
                edges = np.linspace(b0, b1, 17) - slot_shift
                for slot in range(16):
                    sel = (onset_times >= edges[slot]) & (onset_times < edges[slot + 1])
                    if np.any(sel):
                        for band_i, env_b in enumerate(band_envs):
                            bar_bands[b_idx, band_i, slot] = float(np.max(env_b[sel]))
                        bar_vecs[b_idx, slot] = float(np.sum(bar_bands[b_idx, :, slot]))

            active_bars = bar_rms >= 10.0 ** (_NOISE_FLOOR_DBFS / 20.0)
            for b_idx in range(n_bars):
                if not active_bars[b_idx]:
                    continue
                b0 = float(bar_starts[b_idx])
                b1 = float(bar_starts[b_idx + 1]) if b_idx + 1 < n_bars else b0 + 4.0 * beat_sec
                # Rolling 4-bar median template excluding self when possible.
                lo_b = max(0, b_idx - 4)
                hi_b = min(n_bars, b_idx + 2)
                neigh = [j for j in range(lo_b, hi_b) if j != b_idx and active_bars[j]]
                if not neigh:
                    neigh = [j for j in range(n_bars) if j != b_idx and active_bars[j]]
                if not neigh:
                    continue
                tmpl_bands = np.median(bar_bands[neigh], axis=0)
                tmpl_vecs = np.median(bar_vecs[neigh], axis=0)
                if float(np.linalg.norm(tmpl_vecs)) <= 1e-9:
                    continue

                # Check second half-bar (beats 3-4) and first half-bar (beats 1-2)
                for slot_lo, slot_hi in ((8, 16), (0, 8)):
                    h_start = b0 + (slot_lo / 16.0) * (b1 - b0)
                    h_end = b0 + (slot_hi / 16.0) * (b1 - b0)
                    vec_h = bar_vecs[b_idx, slot_lo:slot_hi]
                    tmpl_h = tmpl_vecs[slot_lo:slot_hi]
                    vec_3h = bar_bands[b_idx, :, slot_lo:slot_hi].ravel()
                    tmpl_3h = tmpl_bands[:, slot_lo:slot_hi].ravel()
                    tmpl_peak = float(np.max(tmpl_h))
                    tmpl_3_peak = float(np.max(tmpl_3h))
                    if tmpl_peak <= 1e-9 or tmpl_3_peak <= 1e-9:
                        continue
                    hit_thresh = 0.25 * tmpl_peak
                    v_w = np.sqrt(np.maximum(0.0, vec_3h))
                    t_w = np.sqrt(np.maximum(0.0, tmpl_3h))
                    norm_v = float(np.linalg.norm(v_w))
                    norm_t = float(np.linalg.norm(t_w))
                    if norm_v <= 1e-9 or norm_t <= 1e-9:
                        continue
                    raw_cos = float(np.dot(v_w, t_w) / (norm_v * norm_t))
                    on_mask = tmpl_3h >= 0.20 * tmpl_3_peak
                    on_share = float(np.sum(v_w[on_mask]) / max(1e-9, float(np.sum(v_w))))
                    cos_sim = raw_cos * on_share
                    hits_cur = int(np.sum(vec_h >= hit_thresh))
                    hits_tmpl = max(1, int(np.sum(tmpl_h >= hit_thresh)))
                    density_ratio = hits_cur / float(hits_tmpl)

                    in_ov = _in_override_zone(h_start, h_end, override_zones)
                    ratio_min = 1.8 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
                    cos_max = 0.68 if in_ov else 0.55
                    if density_ratio >= ratio_min and cos_sim < cos_max:
                        events.append(
                            {
                                "stem": "drums",
                                "type": "drum_fill_transition",
                                "audio_start_sec": h_start,
                                "audio_end_sec": h_end,
                                "confidence": round(min(0.95, 0.70 + 0.30 * (1.0 - cos_sim)), 3),
                                "priority": "high",
                                "metrics": {
                                    "onset_density_ratio": round(density_ratio, 3),
                                    "groove_cosine_sim": round(cos_sim, 3),
                                },
                                "director_cue": "bridge_location_swap",
                                "editorial_lock": False,
                            }
                        )

        # 2. percussive_swell (0.5-2.5s monotonic 4-16 kHz rise >= +9 dB, negative temporal skew)
        hf_rms, hf_times = _bandpass_stereo_rms(
            clean_stereo, 4000.0, 16000.0, sr, frame_sec=0.05, hop_sec=0.01
        )
        if hf_rms.size >= 60:
            hf_raw_db = _to_dbfs(hf_rms)
            kernel = np.ones(11, dtype=np.float64) / 11.0
            hf_smooth = np.convolve(hf_rms, kernel, mode="same")
            hf_db = _to_dbfs(hf_smooth)
            peaks, _ = signal.find_peaks(hf_db, height=-32.0, distance=int(1.0 / 0.01))
            for pk in peaks:
                t_pk = float(hf_times[pk])
                lo_idx = max(0, pk - int(2.5 / 0.01))
                hi_idx = max(0, pk - int(0.45 / 0.01))
                if hi_idx <= lo_idx:
                    continue
                min_rel = int(np.argmin(hf_db[lo_idx:hi_idx]))
                st_idx = lo_idx + min_rel
                t_start = float(hf_times[st_idx])
                dur_s = t_pk - t_start
                if not (0.45 <= dur_s <= 2.6):
                    continue
                # Guard against isolated kick/snare transients smeared by the 110 ms boxcar.
                win_pre = hf_raw_db[max(0, pk - 45) : pk + 1]
                raw_act_frac = float(np.mean(win_pre >= -58.0))
                half_pre = max(1, win_pre.size // 2)
                raw_pre_rise = float(np.median(win_pre[half_pre:]) - np.median(win_pre[:half_pre]))
                in_ov = _in_override_zone(t_start, t_pk, override_zones)
                pre_rise_min = 1.5 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
                if raw_act_frac < 0.70 or raw_pre_rise < pre_rise_min:
                    continue

                rise_db = float(hf_db[pk] - hf_db[st_idx])
                seg = hf_smooth[st_idx : pk + 1]
                diffs = np.diff(seg)
                mono_frac = float(np.mean(diffs >= -1e-4)) if diffs.size else 0.0
                w = np.maximum(0.0, seg - float(np.min(seg)))
                w_sum = float(np.sum(w))
                if w_sum <= 1e-12:
                    continue
                w_norm = w / w_sum
                t_rel = np.linspace(0.0, 1.0, seg.size)
                mu = float(np.sum(t_rel * w_norm))
                sigma = float(np.sqrt(np.sum(((t_rel - mu) ** 2) * w_norm)))
                skew = float(np.sum((((t_rel - mu) / max(1e-6, sigma)) ** 3) * w_norm))

                rise_min = 9.0 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
                if rise_db >= rise_min and mono_frac >= 0.70 and skew < 0.0:
                    events.append(
                        {
                            "stem": "drums",
                            "type": "percussive_swell",
                            "audio_start_sec": t_start,
                            "audio_end_sec": t_pk,
                            "confidence": round(min(0.94, 0.72 + rise_db / 40.0), 3),
                            "priority": "high",
                            "metrics": {
                                "duration_sec": round(dur_s, 3),
                                "hf_4_16khz_rise_db": round(rise_db, 3),
                                "temporal_skewness": round(skew, 3),
                            },
                            "director_cue": "whip_pan_or_match_cut_prep",
                            "editorial_lock": False,
                        }
                    )

    # 3. drum_dropout_void (>30 dB below 8-bar moving avg for >= 1 beat while non-drum > -24 dBFS)
    d_rms, d_times = _fast_stereo_rms_envelope(raw_drums, sr, frame_sec=0.10, hop_sec=0.05)
    if d_rms.size >= 10:
        d_db = _to_dbfs(d_rms)
        active_d = d_db >= _NOISE_FLOOR_DBFS
        other_db_list = [
            _to_dbfs(_fast_stereo_rms_envelope(arr, sr, frame_sec=0.10, hop_sec=0.05)[0])
            for arr in other_stems.values()
        ]
        max_other_db = (
            np.maximum.reduce(other_db_list) if other_db_list else np.full_like(d_db, -180.0)
        )
        m = min(d_db.size, max_other_db.size)
        if dropout_max_sec is not None:
            m = min(
                m,
                int(np.searchsorted(d_times[:m] + 0.10, dropout_max_sec + 1e-6, side="right")),
            )
        if m >= 10 and int(np.sum(active_d[:m])) >= 4:
            d_db, d_times, max_other_db, active_d = (
                d_db[:m],
                d_times[:m],
                max_other_db[:m],
                active_d[:m],
            )
            half_win = int(round((16.0 * beat_sec) / 0.05))
            global_med = float(np.median(d_db[active_d]))
            drop_mask = np.zeros(m, dtype=bool)
            baselines = np.full(m, global_med, dtype=np.float64)
            for idx in range(m):
                lo = max(0, idx - half_win)
                hi = min(m, idx + half_win + 1)
                act_slice = d_db[lo:hi][active_d[lo:hi]]
                base = float(np.median(act_slice)) if act_slice.size >= 4 else global_med
                baselines[idx] = base
                in_ov = _in_override_zone(
                    float(d_times[idx]), float(d_times[idx] + 0.10), override_zones
                )
                drop_thresh = 30.0 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
                if (base - d_db[idx]) > drop_thresh and max_other_db[
                    idx
                ] > _DRUM_COMPETING_ACTIVE_DBFS:
                    drop_mask[idx] = True

            for s0, s1 in _contiguous_runs(drop_mask, max_gap=1):
                dur_s = (s1 - s0) * 0.05
                dur_beats = dur_s / beat_sec
                if dur_beats >= 0.95:
                    t_start = float(d_times[s0])
                    t_end = float(d_times[s1 - 1] + 0.10)
                    drop_db = float(np.mean(baselines[s0:s1] - d_db[s0:s1]))
                    comp_db = float(np.max(max_other_db[s0:s1]))
                    events.append(
                        {
                            "stem": "drums",
                            "type": "drum_dropout_void",
                            "audio_start_sec": t_start,
                            "audio_end_sec": t_end,
                            "confidence": 0.94,
                            "priority": "critical",
                            "metrics": {
                                "drum_drop_db": round(drop_db, 3),
                                "duration_beats": round(dur_beats, 3),
                                "competing_stem_level_dbfs": round(comp_db, 3),
                            },
                            "director_cue": "suppress_cuts_enforce_camera_glide",
                            "editorial_lock": True,
                        }
                    )

    return events


# --------------------------------------------------------------------------- Analyzer 3: Bass


def _analyze_bass(
    clean_stereo: np.ndarray,
    *,
    sr: int,
    bpm: float,
    downbeats: np.ndarray,
    override_zones: Sequence[FatigueZone],
    use_ml: bool,
    dropout_max_sec: float | None = None,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    mono = _stereo_to_analysis_mono(clean_stereo)
    beat_sec = 60.0 / max(1e-6, bpm)

    sub_stereo = _bandpass_stereo(clean_stereo, 20.0, 60.0, sr)
    fund_stereo = _bandpass_stereo(clean_stereo, 60.0, 180.0, sr)
    full_stereo = sub_stereo + fund_stereo

    hop_s = 0.025
    sub_rms, env_times = _fast_stereo_rms_envelope(sub_stereo, sr, frame_sec=0.150, hop_sec=hop_s)
    fund_rms, _ = _fast_stereo_rms_envelope(fund_stereo, sr, frame_sec=0.150, hop_sec=hop_s)
    full_rms, _ = _fast_stereo_rms_envelope(full_stereo, sr, frame_sec=0.150, hop_sec=hop_s)
    sub_db = _to_dbfs(sub_rms)
    fund_db = _to_dbfs(fund_rms)
    full_db = _to_dbfs(full_rms)

    # 1. sub_bass_impact (+12 dB rise >= 2 beats) & sub_bass_dropout (-18 dB drop >= 2 beats)
    # Evaluate Sub-Bass (20-60 Hz), Fundamental Bass (60-180 Hz), and Full Bass (20-180 Hz)
    # so a brief low-frequency blip in one band never masks sustained activity in the other.
    sustain_frames = max(2, int(round((2.0 * beat_sec) / hop_s)))
    pre_frames = max(4, int(round(0.80 / hop_s)))
    gap_frames = max(2, int(round(0.15 / hop_s)))

    def _detect_step_band(
        band_db: np.ndarray,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        imp_cands: list[dict[str, Any]] = []
        drop_cands: list[dict[str, Any]] = []
        if band_db.size <= pre_frames + gap_frames + sustain_frames:
            return imp_cands, drop_cands
        impact_deltas = np.zeros(band_db.size, dtype=np.float64)
        dropout_deltas = np.zeros(band_db.size, dtype=np.float64)
        for i in range(pre_frames + gap_frames, band_db.size - gap_frames - sustain_frames):
            pre_med = float(np.median(band_db[i - pre_frames - gap_frames : i - gap_frames]))
            post_slice = band_db[i + gap_frames : i + gap_frames + sustain_frames]
            post_min = float(np.percentile(post_slice, 15))
            post_max = float(np.percentile(post_slice, 85))
            if float(np.median(post_slice)) >= -36.0:
                impact_deltas[i] = post_min - pre_med
            if pre_med >= -36.0:
                dropout_deltas[i] = pre_med - post_max

        imp_peaks, _ = signal.find_peaks(impact_deltas, height=8.5, distance=sustain_frames)
        for pk in imp_peaks:
            t_start = float(env_times[pk])
            in_ov = _in_override_zone(t_start, t_start + 2.0 * beat_sec, override_zones)
            thresh = 12.0 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
            delta = float(impact_deltas[pk])
            if delta >= thresh:
                pre_med = float(np.median(band_db[pk - pre_frames - gap_frames : pk - gap_frames]))
                end_idx = pk + gap_frames + sustain_frames
                while end_idx < band_db.size and band_db[end_idx] >= pre_med + 0.75 * thresh:
                    end_idx += 1
                t_end = float(env_times[min(band_db.size - 1, end_idx)] + 0.15)
                imp_cands.append(
                    {
                        "stem": "bass",
                        "type": "sub_bass_impact",
                        "audio_start_sec": t_start,
                        "audio_end_sec": max(t_start + 2.0 * beat_sec, t_end),
                        "confidence": round(min(0.98, 0.78 + delta / 50.0), 3),
                        "priority": "critical",
                        "metrics": {"sub_20_60hz_delta_db": round(delta, 3)},
                        "director_cue": "low_angle_wide_lens_dolly_push",
                        "editorial_lock": False,
                    }
                )

        drop_peaks, _ = signal.find_peaks(dropout_deltas, height=13.0, distance=sustain_frames)
        for pk in drop_peaks:
            t_start = float(env_times[pk])
            if (
                dropout_max_sec is not None
                and t_start + 0.15 + 2.0 * beat_sec > dropout_max_sec + 1e-6
            ):
                continue
            in_ov = _in_override_zone(t_start, t_start + 2.0 * beat_sec, override_zones)
            thresh = 18.0 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
            delta = float(dropout_deltas[pk])
            if delta >= thresh:
                pre_med = float(np.median(band_db[pk - pre_frames - gap_frames : pk - gap_frames]))
                end_idx = pk + gap_frames + sustain_frames
                while end_idx < band_db.size and band_db[end_idx] <= pre_med - 0.75 * thresh:
                    end_idx += 1
                raw_end = float(env_times[min(band_db.size - 1, end_idx)] + 0.15)
                t_end = min(raw_end, t_start + max(4.0 * beat_sec, 2.0))
                drop_cands.append(
                    {
                        "stem": "bass",
                        "type": "sub_bass_dropout",
                        "audio_start_sec": t_start,
                        "audio_end_sec": max(t_start + 2.0 * beat_sec, t_end),
                        "confidence": round(min(0.96, 0.76 + delta / 60.0), 3),
                        "priority": "high",
                        "metrics": {
                            "sub_20_60hz_delta_db": round(-delta, 3),
                            "duration_beats": round((t_end - t_start) / beat_sec, 3),
                        },
                        "director_cue": "elevate_handheld_weightless",
                        "editorial_lock": False,
                    }
                )
        return imp_cands, drop_cands

    impact_cands: list[dict[str, Any]] = []
    dropout_cands: list[dict[str, Any]] = []
    sub_sustained = sub_db.size > 0 and float(np.percentile(sub_db, 85)) >= -42.0
    for band_db, allow_drop in (
        (sub_db, True),
        (fund_db, not sub_sustained),
        (full_db, True),
    ):
        imp_c, drop_c = _detect_step_band(band_db)
        impact_cands.extend(imp_c)
        if allow_drop:
            dropout_cands.extend(drop_c)
    events.extend(_merge_overlapping_candidates(impact_cands, gap_sec=0.50))
    events.extend(_merge_overlapping_candidates(dropout_cands, gap_sec=0.50))

    # 2. F0 tracking for bass_pitch_glide (28-220 Hz) and bass_register_shift
    wav_16k = _resample_mono_16k(mono, sr)
    hop_f0 = 0.010
    f0, ml_periodicity = _extract_f0(
        wav_16k, fmin=28.0, fmax=220.0, frame_length=2048, hop_length=160, use_ml=use_ml
    )
    nccf, _, _ = _nccf_voicing_and_hnr(
        wav_16k, sr=_ML_F0_SR, frame_sec=0.060, hop_sec=hop_f0, min_hz=28.0, max_hz=220.0
    )
    rms_10ms, t_10ms = _fast_stereo_rms_envelope(clean_stereo, sr, frame_sec=0.060, hop_sec=hop_f0)
    m = min(f0.size, nccf.size, rms_10ms.size)
    if m >= 15:
        f0_slice = f0[:m]
        f0 = np.where(
            np.isfinite(f0_slice) & (f0_slice > 0.0), np.clip(f0_slice, 28.0, 220.0), 28.0
        )
        voicing = nccf[:m]
        if ml_periodicity is not None and ml_periodicity.size >= m:
            ml_p = ml_periodicity[:m]
            voicing = np.where(
                np.isfinite(ml_p), np.maximum(voicing, np.clip(ml_p, 0.0, 1.0)), voicing
            )
        rms_db_10 = _to_dbfs(rms_10ms[:m])
        t_f0 = t_10ms[:m]
        f0_st = 69.0 + 12.0 * np.log2(f0 / 440.0)
        f0_st_smooth = signal.medfilt(f0_st, kernel_size=3)

        voiced_b = (voicing > 0.70) & (rms_db_10 >= _NOISE_FLOOR_DBFS)
        df0 = np.diff(f0_st_smooth, prepend=f0_st_smooth[0])

        # bass_pitch_glide: monotonic >= 2 st over 120-600 ms
        glide_candidates: list[dict[str, Any]] = []
        for sign_val in (1.0, -1.0):
            moving = voiced_b & ((df0 * sign_val) > 0.015)
            for s0, s1 in _contiguous_runs(moving, max_gap=2):
                dur_ms = (s1 - s0) * hop_f0 * 1000.0
                if not (100.0 <= dur_ms <= 680.0):
                    continue
                span_st = float((f0_st_smooth[s1 - 1] - f0_st_smooth[s0]) * sign_val)
                t_start = float(t_f0[s0])
                t_end = float(t_f0[s1 - 1] + 0.04)
                in_ov = _in_override_zone(t_start, t_end, override_zones)
                thresh_st = 2.0 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
                if span_st >= thresh_st:
                    glide_candidates.append(
                        {
                            "stem": "bass",
                            "type": "bass_pitch_glide",
                            "audio_start_sec": t_start,
                            "audio_end_sec": t_end,
                            "confidence": round(min(0.95, 0.72 + span_st / 24.0), 3),
                            "priority": "high" if span_st >= 7.0 else "medium",
                            "metrics": {
                                "glide_semitones": round(span_st, 3),
                                "duration_ms": round(dur_ms, 2),
                                "voicing_confidence": round(float(np.mean(voicing[s0:s1])), 3),
                                "glide_direction": sign_val,
                            },
                            "director_cue": "motivated_camera_tilt_or_speed_ramp",
                            "editorial_lock": False,
                        }
                    )
        events.extend(_merge_overlapping_candidates(glide_candidates, gap_sec=0.15))

        # bass_register_shift: >= 10 st bar F0 shift OR >= 2.5x onset attack density shift
        bar_starts = (
            downbeats
            if downbeats.size >= 2
            else np.arange(0.0, mono.size / float(sr), 4.0 * beat_sec)
        )
        if bar_starts.size >= 2:
            p_bass_o = _stereo_stft_power(full_stereo, n_fft=_STFT_N_FFT, hop_length=_STFT_HOP)
            mel_b = librosa.feature.melspectrogram(S=p_bass_o, sr=sr)
            onset_b = librosa.onset.onset_strength(S=librosa.power_to_db(mel_b, ref=np.max), sr=sr)
            onset_t = librosa.frames_to_time(np.arange(onset_b.size), sr=sr, hop_length=_STFT_HOP)
            bar_f0: list[float | None] = []
            bar_atk: list[float] = []
            for b_idx in range(bar_starts.size):
                b0 = float(bar_starts[b_idx])
                b1 = (
                    float(bar_starts[b_idx + 1])
                    if b_idx + 1 < bar_starts.size
                    else b0 + 4.0 * beat_sec
                )
                sel = voiced_b & (t_f0 >= b0) & (t_f0 < b1)
                bar_f0.append(float(np.median(f0_st_smooth[sel])) if np.sum(sel) >= 10 else None)
                o_sel = (onset_t >= b0) & (onset_t < b1)
                bar_atk.append(float(np.mean(onset_b[o_sel])) if np.any(o_sel) else 0.0)

            for b_idx in range(1, bar_starts.size):
                f_prev, f_cur = bar_f0[b_idx - 1], bar_f0[b_idx]
                if f_prev is None or f_cur is None:
                    continue
                t_bar = float(bar_starts[b_idx])
                b_next = (
                    float(bar_starts[b_idx + 1])
                    if b_idx + 1 < bar_starts.size
                    else t_bar + 4.0 * beat_sec
                )
                in_ov = _in_override_zone(t_bar, b_next, override_zones)
                shift_st = abs(f_cur - f_prev)
                st_thresh = 10.0 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
                atk_ratio = max(bar_atk[b_idx], 1e-6) / max(bar_atk[b_idx - 1], 1e-6)
                atk_thresh = 2.5 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
                if shift_st >= st_thresh or (atk_ratio >= atk_thresh and bar_atk[b_idx] > 1.5):
                    events.append(
                        {
                            "stem": "bass",
                            "type": "bass_register_shift",
                            "audio_start_sec": t_bar,
                            "audio_end_sec": min(b_next, t_bar + 4.0 * beat_sec),
                            "confidence": 0.90,
                            "priority": "high",
                            "metrics": {
                                "bar_f0_shift_semitones": round(shift_st, 3),
                                "attack_density_ratio": round(min(20.0, atk_ratio), 3),
                            },
                            "director_cue": (
                                "kinetic_focal_length_punch"
                                if f_cur >= f_prev
                                else "step_up_tracking_velocity"
                            ),
                            "editorial_lock": False,
                        }
                    )

    return events


# --------------------------------------------------------------------------- Analyzer 4: Harmony/FX


def _bark_roughness(stereo: np.ndarray, sr: int) -> np.ndarray:
    """Fast CPU Bark-band sensory roughness proxy per STFT frame."""
    p_spec = _stereo_stft_power(stereo, n_fft=_STFT_N_FFT, hop_length=_STFT_HOP)
    mag = np.sqrt(p_spec)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=_STFT_N_FFT)
    band_env = np.zeros((24, mag.shape[1]), dtype=np.float64)
    for b in range(24):
        mask = (freqs >= _BARK_EDGES_HZ[b]) & (freqs < _BARK_EDGES_HZ[b + 1])
        if np.any(mask):
            band_env[b] = np.sqrt(np.mean(mag[mask] ** 2, axis=0))
    # Modulation depth between adjacent bands & temporal beating roughness
    diff_t = np.abs(np.diff(band_env, axis=1, prepend=band_env[:, :1]))
    denom = np.sum(band_env, axis=0) + 1e-9
    return np.asarray(np.sum(diff_t, axis=0) / denom, dtype=np.float64)


def _analyze_harmony_fx(
    clean_stereo: np.ndarray,
    *,
    aligned_stems: Mapping[str, np.ndarray],
    master_stereo: np.ndarray | None,
    sr: int,
    bpm: float,
    beats: np.ndarray,
    downbeats: np.ndarray,
    harmony_active: bool,
    override_zones: Sequence[FatigueZone],
    use_ml: bool,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    beat_sec = 60.0 / max(1e-6, bpm)
    bar_sec = 4.0 * beat_sec

    if harmony_active and clean_stereo.shape[0] >= 4096:
        n_samples_h = clean_stereo.shape[0]
        hop_s = 0.050
        hop_n = int(round(hop_s * sr))
        rms, times = _fast_stereo_rms_envelope(clean_stereo, sr, frame_sec=0.10, hop_sec=hop_s)
        rms_db = _to_dbfs(rms)

        p_stft_h = _stereo_stft_power(clean_stereo, n_fft=2048, hop_length=hop_n, center=False)
        m_stft_h = np.sqrt(p_stft_h)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            centroid = librosa.feature.spectral_centroid(S=m_stft_h, sr=sr)[0]
            rolloff = librosa.feature.spectral_rolloff(S=m_stft_h, sr=sr, roll_percent=0.85)[0]

        m = min(rms_db.size, centroid.size, rolloff.size)
        if m >= 10:
            rms_db, times, centroid, rolloff = rms_db[:m], times[:m], centroid[:m], rolloff[:m]

            # 1. harmonic_riser_sweep: positive centroid & 85% rolloff slope >= 1.5 bars + RMS rise
            win_frames = max(12, int(round((1.5 * bar_sec) / hop_s)))
            step_f = max(2, int(round(0.5 / hop_s)))
            riser_mask = np.zeros(m, dtype=bool)
            for s0 in range(0, m - win_frames + 1, step_f):
                s1 = s0 + win_frames
                if float(np.max(rms_db[s0:s1])) < _NOISE_FLOOR_DBFS:
                    continue
                t_w = times[s0:s1] - times[s0]
                c_w = centroid[s0:s1]
                r_w = rolloff[s0:s1]
                db_w = rms_db[s0:s1]
                c_slope = float(np.polyfit(t_w, c_w, 1)[0])
                r_slope = float(np.polyfit(t_w, r_w, 1)[0])
                db_delta = float(np.mean(db_w[-3:]) - np.mean(db_w[:3]))
                c_corr = float(np.corrcoef(t_w, c_w)[0, 1]) if np.std(c_w) > 1e-6 else 0.0
                r_corr = float(np.corrcoef(t_w, r_w)[0, 1]) if np.std(r_w) > 1e-6 else 0.0
                in_ov = _in_override_zone(float(times[s0]), float(times[s1 - 1]), override_zones)
                scale = _FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0
                if (
                    c_slope >= 40.0 * scale
                    and r_slope >= 60.0 * scale
                    and db_delta >= 3.0 * scale
                    and c_corr >= 0.65 * scale
                    and r_corr >= 0.65 * scale
                ):
                    riser_mask[s0:s1] = True

            for s0, s1 in _contiguous_runs(riser_mask, max_gap=4):
                t_start = float(times[s0])
                t_end = float(times[s1 - 1] + hop_s)
                if (t_end - t_start) >= 1.45 * bar_sec:
                    t_w = times[s0:s1] - times[s0]
                    slope = float(np.polyfit(t_w, centroid[s0:s1], 1)[0])
                    events.append(
                        {
                            "stem": "harmony_fx",
                            "type": "harmonic_riser_sweep",
                            "audio_start_sec": t_start,
                            "audio_end_sec": t_end,
                            "confidence": 0.87,
                            "priority": "medium",
                            "metrics": {"centroid_slope_hz_per_sec": round(slope, 3)},
                            "director_cue": "lighting_intensity_sweep_haze_surge",
                            "editorial_lock": False,
                        }
                    )

            # 4. reverb_tail_linger: > 1.0 s exponential decay, zero new onsets
            mel_h = librosa.feature.melspectrogram(S=p_stft_h, sr=sr)
            onset_h = librosa.onset.onset_strength(S=librosa.power_to_db(mel_h, ref=np.max), sr=sr)
            om = min(m, onset_h.size)
            tail_mask = np.zeros(om, dtype=bool)
            for idx in range(1, om):
                if (
                    rms_db[idx] >= -62.0
                    and rms_db[idx] <= rms_db[idx - 1] + 0.35
                    and onset_h[idx] < 1.5
                ):
                    tail_mask[idx] = True
            for s0, s1 in _contiguous_runs(tail_mask, max_gap=1):
                dur_s = (s1 - s0) * hop_s
                if dur_s <= 1.05:
                    continue
                if float(rms_db[s0]) < -34.0:
                    continue
                if s1 - s0 > 2 and float(np.max(onset_h[s0 + 1 : s1])) >= 1.5:
                    continue
                decay_db = float(rms_db[s0] - rms_db[s1 - 1])
                t_w = times[s0:s1] - times[s0]
                y_db = rms_db[s0:s1]
                slope_db, intercept = np.polyfit(t_w, y_db, 1)
                pred = slope_db * t_w + intercept
                ss_res = float(np.sum((y_db - pred) ** 2))
                ss_tot = float(np.sum((y_db - np.mean(y_db)) ** 2)) + 1e-12
                r2 = 1.0 - ss_res / ss_tot
                max_jump = float(np.max(np.diff(y_db))) if (s1 - s0) > 1 else 0.0
                in_ov = _in_override_zone(float(times[s0]), float(times[s1 - 1]), override_zones)
                decay_min = 6.0 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
                if decay_db >= decay_min and slope_db <= -1.5 and r2 >= 0.80 and max_jump < 2.5:
                    events.append(
                        {
                            "stem": "harmony_fx",
                            "type": "reverb_tail_linger",
                            "audio_start_sec": float(times[s0]),
                            "audio_end_sec": float(times[s1 - 1] + hop_s),
                            "confidence": round(min(0.95, 0.72 + 0.22 * r2), 3),
                            "priority": "medium",
                            "metrics": {
                                "duration_sec": round(dur_s, 3),
                                "decay_db": round(decay_db, 3),
                                "decay_r2": round(r2, 3),
                            },
                            "director_cue": "linger_slow_motion_hold",
                            "editorial_lock": False,
                        }
                    )

        # 2. harmonic_ostinato_entry: 8th/16th onset autocorr + low loudness var + chroma repeat
        p_stft_512 = _stereo_stft_power(clean_stereo, n_fft=_STFT_N_FFT, hop_length=_STFT_HOP)
        mel_512 = librosa.feature.melspectrogram(S=p_stft_512, sr=sr)
        onset_env = librosa.onset.onset_strength(S=librosa.power_to_db(mel_512, ref=np.max), sr=sr)
        env_sr = sr / float(_STFT_HOP)
        win_sec = min(max(bar_sec, 1.5), 2.0 * bar_sec)
        win_len = max(16, int(round(win_sec * env_sr)))
        step_len = max(4, int(round(0.5 * bar_sec * env_sr)))
        lag_8th = max(2, int(round(0.5 * beat_sec * env_sr)))
        lag_16th = max(2, int(round(0.25 * beat_sec * env_sr)))

        p_stft_4096 = _stereo_stft_power(clean_stereo, n_fft=4096, hop_length=_STFT_HOP)
        if onset_env.size >= win_len + lag_8th:
            chroma_stft = librosa.feature.chroma_stft(S=p_stft_4096, sr=sr, tuning=0.0)
            ost_mask = np.zeros(onset_env.size, dtype=bool)
            ost_windows: list[tuple[int, int, float, float, float]] = []
            sq_stereo = 0.5 * (clean_stereo[:, 0] ** 2 + clean_stereo[:, 1] ** 2)
            for s0 in range(0, onset_env.size - win_len + 1, step_len):
                s1 = s0 + win_len
                t0 = s0 / env_sr
                t1 = s1 / env_sr
                i0, i1 = int(t0 * sr), min(n_samples_h, int(t1 * sr))
                if i1 <= i0:
                    continue
                w_rms_db = 20.0 * math.log10(max(1e-9, float(np.sqrt(np.mean(sq_stereo[i0:i1])))))
                if w_rms_db < _NOISE_FLOOR_DBFS:
                    continue
                seg = onset_env[s0:s1]
                seg_zm = seg - float(np.mean(seg))
                denom = float(np.dot(seg_zm, seg_zm))
                if denom <= 1e-6:
                    continue
                best_ac = 0.0
                for lag_center in (lag_16th, lag_8th):
                    for lag in range(max(2, lag_center - 2), lag_center + 3):
                        if lag < seg_zm.size - 4:
                            ac = float(np.dot(seg_zm[:-lag], seg_zm[lag:]) / denom)
                            best_ac = max(best_ac, ac)
                # Beat-to-beat RMS variance
                b_len = max(4, int(round(beat_sec * sr)))
                b_rms = [
                    20.0 * math.log10(max(1e-9, float(np.sqrt(np.mean(sq_stereo[k : k + b_len])))))
                    for k in range(i0, max(i0 + 1, i1 - b_len + 1), b_len)
                ]
                var_db = float(np.std(b_rms)) if len(b_rms) >= 2 else 0.0
                # Chroma repeat score at beat lag
                c_seg = chroma_stft[:, s0 : min(s1, chroma_stft.shape[1])]
                b_lag_c = max(2, int(round(beat_sec * env_sr)))
                if c_seg.shape[1] > b_lag_c + 2:
                    c_a = c_seg[:, :-b_lag_c]
                    c_b = c_seg[:, b_lag_c:]
                    norms = np.linalg.norm(c_a, axis=0) * np.linalg.norm(c_b, axis=0) + 1e-9
                    c_rep = float(np.mean(np.sum(c_a * c_b, axis=0) / norms))
                else:
                    c_rep = 0.0

                in_ov = _in_override_zone(t0, t1, override_zones)
                ac_min = 0.45 * (_FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0)
                if best_ac >= ac_min and var_db <= 4.5 and c_rep >= 0.50:
                    ost_mask[s0:s1] = True
                    ost_windows.append((s0, s1, best_ac, var_db, c_rep))

            for r0, r1 in _contiguous_runs(ost_mask, max_gap=4):
                t_start = r0 / env_sr
                t_end = r1 / env_sr
                run_scores = [w for w in ost_windows if min(r1, w[1]) > max(r0, w[0])]
                if (t_end - t_start) >= 1.5 * beat_sec and run_scores:
                    mean_ac = float(np.mean([w[2] for w in run_scores]))
                    mean_var = float(np.mean([w[3] for w in run_scores]))
                    mean_rep = float(np.mean([w[4] for w in run_scores]))
                    events.append(
                        {
                            "stem": "harmony_fx",
                            "type": "harmonic_ostinato_entry",
                            "audio_start_sec": t_start,
                            "audio_end_sec": t_end,
                            "confidence": round(min(0.95, 0.65 + 0.30 * mean_ac), 3),
                            "priority": "medium",
                            "metrics": {
                                "grid_autocorr_peak": round(mean_ac, 3),
                                "bar_loudness_var_db": round(mean_var, 3),
                                "chroma_repeat_score": round(mean_rep, 3),
                            },
                            "director_cue": "internal_frame_motion_or_light_flicker",
                            "editorial_lock": False,
                        }
                    )

        # 3. harmonic_pivot_cue: Tonnetz peaks & sensory roughness on drum-free stem
        rough_vec = _bark_roughness(clean_stereo, sr)
        if use_ml and importlib.util.find_spec("mosqito") is not None:
            try:
                from mosqito.sq_metrics import roughness_dw

                mono_sq = _stereo_to_analysis_mono(clean_stereo)
                res = roughness_dw(mono_sq.astype(np.float64), sr, overlap=0.0)
                r_raw = res[0] if isinstance(res, tuple) else res
                r_arr = np.asarray(r_raw, dtype=np.float64).ravel()
                if (
                    r_arr.size > 0
                    and rough_vec.size > 0
                    and np.all(np.isfinite(r_arr))
                    and np.all(r_arr >= 0.0)
                ):
                    rough_vec = np.interp(
                        np.linspace(0, 1, rough_vec.size),
                        np.linspace(0, 1, r_arr.size),
                        r_arr,
                    )
            except Exception as exc:  # noqa: BLE001
                log.debug("mosqito roughness unavailable/failed; using Bark roughness: %s", exc)
        rough_vec = np.where(np.isfinite(rough_vec) & (rough_vec >= 0.0), rough_vec, 0.0)

        grid_t = beats if beats.size >= 4 else np.arange(0.0, n_samples_h / float(sr), beat_sec)
        if grid_t.size >= 4:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                chroma_h = librosa.feature.chroma_stft(S=p_stft_4096, sr=sr, tuning=0.0)
                rms_h = librosa.feature.rms(S=np.sqrt(p_stft_512))[0]
            frames_g = librosa.time_to_frames(grid_t, sr=sr, hop_length=_STFT_HOP)
            n_g = grid_t.size
            b_chroma = np.zeros((n_g, 12), dtype=np.float64)
            b_energy = np.zeros(n_g, dtype=np.float64)
            b_rough = np.zeros(n_g, dtype=np.float64)
            period = int(np.median(np.diff(frames_g))) if n_g >= 2 else 1
            total_f = chroma_h.shape[1]
            for i in range(n_g):
                lo = max(0, min(int(frames_g[i]), total_f - 1))
                hi = int(frames_g[i + 1]) if i + 1 < n_g else lo + max(1, period)
                hi = max(lo + 1, min(hi, total_f))
                b_chroma[i] = chroma_h[:, lo:hi].mean(axis=1)
                b_energy[i] = float(rms_h[lo:hi].mean()) if lo < rms_h.size else 0.0
                b_rough[i] = float(rough_vec[lo:hi].max()) if lo < rough_vec.size else 0.0

            c_sums = b_chroma.sum(axis=1, keepdims=True)
            c_norm = np.divide(b_chroma, c_sums, out=np.zeros_like(b_chroma), where=c_sums > 1e-9)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tonnetz = librosa.feature.tonnetz(chroma=c_norm.T).T  # (n_g, 6)

            dist = np.zeros(n_g, dtype=np.float64)
            width = 2
            for i in range(1, n_g):
                if b_energy[i] < 10.0 ** (_NOISE_FLOOR_DBFS / 20.0):
                    continue
                pre = tonnetz[max(0, i - width) : i].mean(axis=0)
                post = tonnetz[i : min(n_g, i + width)].mean(axis=0)
                dist[i] = float(np.linalg.norm(post - pre))

            active_d = dist[dist > 0.0]
            if active_d.size >= 3:
                med_d = float(np.median(active_d))
                mad_d = float(np.median(np.abs(active_d - med_d))) * 1.4826
                std_d = max(1e-4, mad_d if mad_d > 1e-4 else float(np.std(active_d)))
                z_d = (dist - med_d) / std_d
                peaks, _ = signal.find_peaks(
                    dist, height=0.10, distance=max(2, int(round(2.0 / beat_sec)))
                )
                for pk in peaks:
                    t_pk = float(grid_t[pk])
                    in_ov = _in_override_zone(t_pk, t_pk + beat_sec, override_zones)
                    scale = _FATIGUE_SENSITIVITY_FACTOR if in_ov else 1.0
                    if dist[pk] >= 0.14 * scale and z_d[pk] >= 1.8 * scale:
                        events.append(
                            {
                                "stem": "harmony_fx",
                                "type": "harmonic_pivot_cue",
                                "audio_start_sec": t_pk,
                                "audio_end_sec": t_pk + max(beat_sec, 1.0),
                                "confidence": round(min(0.96, 0.72 + 0.15 * float(dist[pk])), 3),
                                "priority": "high",
                                "metrics": {
                                    "tonnetz_distance": round(float(dist[pk]), 3),
                                    "harmonic_roughness_asper": round(float(b_rough[pk]), 3),
                                },
                                "director_cue": "color_temperature_or_lighting_setup_shift",
                                "editorial_lock": False,
                            }
                        )

    # 5. master_silence_gap (multi-stem energy < -45 dBFS for > 150 ms flanked by active audio)
    total_mix: np.ndarray | None = (
        np.sum(list(aligned_stems.values()), axis=0) if aligned_stems else None
    )
    if total_mix is None or float(np.max(np.abs(total_mix))) < 1e-7:
        total_mix = master_stereo
    if total_mix is not None:
        m_rms, m_times = _fast_stereo_rms_envelope(total_mix, sr, frame_sec=0.020, hop_sec=0.010)
        m_db = _to_dbfs(m_rms)
        active_idx = np.flatnonzero(m_db >= -36.0)
        if active_idx.size >= 2:
            first_act = int(active_idx[0])
            last_act = int(active_idx[-1])
            silent_mask = np.zeros(m_db.size, dtype=bool)
            silent_mask[first_act : last_act + 1] = (
                m_db[first_act : last_act + 1] < _MASTER_SILENCE_DBFS
            )
            for s0, s1 in _contiguous_runs(silent_mask, max_gap=0):
                t_start = float(m_times[s0])
                t_end = float(m_times[s1 - 1] + 0.020)
                dur_ms = (t_end - t_start) * 1000.0
                if dur_ms > 150.0:
                    events.append(
                        {
                            "stem": "harmony_fx",
                            "type": "master_silence_gap",
                            "audio_start_sec": t_start,
                            "audio_end_sec": t_end,
                            "confidence": 0.96,
                            "priority": "critical",
                            "metrics": {
                                "total_energy_dbfs": round(float(np.mean(m_db[s0:s1])), 3),
                                "duration_ms": round(dur_ms, 2),
                            },
                            "director_cue": "hard_blackout_beat",
                            "editorial_lock": False,
                        }
                    )

    return events


# --------------------------------------------------------------------------- F14/F15/F16


def _merge_overlapping_candidates(
    candidates: list[dict[str, Any]],
    *,
    gap_sec: float,
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: (c["audio_start_sec"], c["audio_end_sec"]))
    merged: list[dict[str, Any]] = [dict(ordered[0])]
    for cand in ordered[1:]:
        prev = merged[-1]
        if cand["audio_start_sec"] <= prev["audio_end_sec"] + gap_sec:
            prev["audio_end_sec"] = max(prev["audio_end_sec"], cand["audio_end_sec"])
            if cand["confidence"] > prev["confidence"]:
                prev["confidence"] = cand["confidence"]
                prev["metrics"] = cand["metrics"]
        else:
            merged.append(dict(cand))
    return merged


def _format_bar_beat(
    t_sec: float,
    *,
    beats: np.ndarray,
    downbeats: np.ndarray,
    bpm: float,
) -> str:
    beat_step = 60.0 / max(1e-6, bpm)
    if downbeats.size == 0:
        bar_idx = max(1, int(t_sec // (4.0 * beat_step)) + 1)
        bar_t = (bar_idx - 1) * 4.0 * beat_step
    else:
        pos = int(np.searchsorted(downbeats, t_sec + 1e-6, side="right")) - 1
        bar_idx = max(1, pos + 1)
        bar_t = float(downbeats[max(0, pos)])

    rel_t = max(0.0, t_sec - bar_t)
    if beats.size >= 2:
        bar_beats = beats[(beats >= bar_t - 1e-4) & (beats < bar_t + 4.5 * beat_step)]
        if bar_beats.size > 0:
            b_pos = int(np.searchsorted(bar_beats, t_sec + 1e-6, side="right")) - 1
            b_idx = max(1, b_pos + 1)
            b_start = float(bar_beats[max(0, b_pos)])
            local_step = (
                float(bar_beats[b_pos + 1] - b_start)
                if 0 <= b_pos < bar_beats.size - 1
                else beat_step
            )
            sub_idx = min(
                4, max(1, int(max(0.0, t_sec - b_start) / max(1e-4, local_step / 4.0)) + 1)
            )
            return f"{bar_idx}.{b_idx}.{sub_idx}"

    beat_float = rel_t / max(1e-4, beat_step)
    b_idx = max(1, int(beat_float) + 1)
    sub_idx = min(4, max(1, int((beat_float - int(beat_float)) * 4.0) + 1))
    return f"{bar_idx}.{b_idx}.{sub_idx}"


def _arbitrate_and_finalize(
    raw_events: list[dict[str, Any]],
    *,
    beats: np.ndarray,
    downbeats: np.ndarray,
    bpm: float,
    target_fps: int,
    pre_beat_frames: int,
    override_zones: Sequence[FatigueZone],
) -> list[StemAutopsyEvent]:
    # Deduplicate same-(stem, type) events within 0.25s without discarding cross-layer cues.
    deduped: list[dict[str, Any]] = []
    ordered = sorted(
        raw_events,
        key=lambda e: (
            float(e["audio_start_sec"]),
            float(e["audio_end_sec"]),
            str(e["stem"]),
            str(e["type"]),
        ),
    )
    for item in ordered:
        matched = False
        for idx, existing in enumerate(deduped):
            if (
                existing["stem"] == item["stem"]
                and existing["type"] == item["type"]
                and (
                    existing["type"] != "vocal_delivery_regime"
                    or existing.get("director_cue") == item.get("director_cue")
                )
                and item["audio_start_sec"] <= existing["audio_end_sec"] + 0.25
                and existing["audio_start_sec"] <= item["audio_end_sec"] + 0.25
            ):
                cur_rank = (_PRIORITY_RANK[item["priority"]], item["confidence"])
                ex_rank = (_PRIORITY_RANK[existing["priority"]], existing["confidence"])
                if existing["type"] == "vocal_delivery_regime":
                    winner = dict(item if cur_rank > ex_rank else existing)
                    winner["audio_start_sec"] = min(
                        existing["audio_start_sec"], item["audio_start_sec"]
                    )
                    winner["audio_end_sec"] = max(existing["audio_end_sec"], item["audio_end_sec"])
                    deduped[idx] = winner
                elif cur_rank > ex_rank:
                    deduped[idx] = item
                matched = True
                break
        if not matched:
            deduped.append(item)

    # Identify hard editorial lock spans (vocal_vulnerability_peak, drum_dropout_void).
    lock_spans = [
        (float(e["audio_start_sec"]), float(e["audio_end_sec"]))
        for e in deduped
        if bool(e.get("editorial_lock"))
    ]

    offset_sec = float(pre_beat_frames) / float(target_fps)
    deduped.sort(
        key=lambda e: (
            round(float(e["audio_start_sec"]), 4),
            round(float(e["audio_end_sec"]), 4),
            str(e["stem"]),
            str(e["type"]),
        )
    )

    final_events: list[StemAutopsyEvent] = []
    for idx, item in enumerate(deduped, start=1):
        a_start = round(max(0.0, float(item["audio_start_sec"])), 4)
        a_end = round(max(a_start, float(item["audio_end_sec"])), 4)
        cue_type = str(item["type"])
        stem = str(item["stem"])

        if cue_type in _PRE_BEAT_ANTICIPATION_TYPES:
            v_trig = round(max(0.0, a_start - offset_sec), 4)
        else:
            v_trig = a_start

        priority: StemAutopsyPriority = item["priority"]
        editorial_lock = bool(item.get("editorial_lock", False))
        # Groove cuts overlapping hard editorial locks are annotated/demoted without discarding.
        if cue_type == "drum_fill_transition" and any(
            min(a_end, le) > max(a_start, ls) for ls, le in lock_spans
        ):
            priority = "low"

        fatigue_override = _in_override_zone(a_start, a_end, override_zones)
        bar_beat = _format_bar_beat(a_start, beats=beats, downbeats=downbeats, bpm=bpm)

        final_events.append(
            StemAutopsyEvent(
                event_id=f"evt_{idx:03d}",
                stem=stem,  # type: ignore[arg-type]
                type=cue_type,  # type: ignore[arg-type]
                audio_start_sec=a_start,
                audio_end_sec=a_end,
                visual_trigger_sec=v_trig,
                bar_beat=bar_beat,
                confidence=round(min(1.0, max(0.0, float(item["confidence"]))), 4),
                priority=priority,
                metrics={str(k): float(v) for k, v in dict(item["metrics"]).items()},
                director_cue=str(item["director_cue"]),
                layer=STEM_AUTOPSY_LAYER_MAP[stem],  # type: ignore[arg-type]
                editorial_lock=editorial_lock,
                fatigue_override=fatigue_override,
            )
        )

    return final_events
