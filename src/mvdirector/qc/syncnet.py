# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Audio-visual lip-sync scoring using ByteDance LatentSync's StableSyncNet + MediaPipe.

Pairs LatentSync's pixel-space ``stable_syncnet.pt`` checkpoint (OpenRAIL++ weights, Apache-2.0
architecture) with MediaPipe Face Detector (Apache-2.0) for face cropping instead of Oxford VGG's
research-only ``syncnet_v2.model`` and S3FD.

PyTorch is imported lazily only when ``StableSyncNetScorer`` loads the neural model, so the rest of
``mvdirector`` stays CPU-only and dependency-light when ``qc.lipsync_backend: mediapipe`` is used.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import logging
import math
import os
import pickle
import threading
import zipfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import librosa
import numpy as np
from PIL import Image

from mvdirector.errors import DependencyMissing
from mvdirector.qc.common import download_cached_model
from mvdirector.qc.faces import FaceAnalyzer, MediaPipeFaceAnalyzer
from mvdirector.qc.lipsync import SyncMeasurement, fill_gaps, smooth

log = logging.getLogger(__name__)

# StableSyncNet (configs/syncnet/syncnet_16_pixel_attn.yaml + configs/audio.yaml) contract.
SYNCNET_FPS = 25.0
SYNCNET_SAMPLE_RATE = 16000
SYNCNET_NUM_FRAMES = 16
SYNCNET_MEL_WINDOW = 52  # math.ceil(16 / 5 * 16)
SYNCNET_RESOLUTION = 256
SYNCNET_LOWER_HALF_HEIGHT = 128

_AUDIO_N_FFT = 800
_AUDIO_HOP_SIZE = 200
_AUDIO_WIN_SIZE = 800
_AUDIO_NUM_MELS = 80
_AUDIO_FMIN = 55.0
_AUDIO_FMAX = 7600.0
_AUDIO_PREEMPHASIS = 0.97
_AUDIO_REF_LEVEL_DB = 20.0
_AUDIO_MIN_LEVEL_DB = -100.0
_AUDIO_MAX_ABS_VALUE = 4.0

STABLE_SYNCNET_FILENAME = "stable_syncnet.pt"
STABLE_SYNCNET_URL = (
    "https://huggingface.co/ByteDance/LatentSync-1.6/resolve/main/stable_syncnet.pt"
)

_SYNCNET_ARCH: dict[str, dict[str, Any]] = {
    "audio_encoder": {
        "in_channels": 1,
        "block_out_channels": [32, 64, 128, 256, 512, 1024, 2048],
        "downsample_factors": [(2, 1), 2, 2, 1, 2, 2, (2, 3)],
        "attn_blocks": [0, 0, 0, 1, 1, 0, 0],
        "dropout": 0.0,
    },
    "visual_encoder": {
        "in_channels": 48,
        "block_out_channels": [64, 128, 256, 256, 512, 1024, 2048, 2048],
        "downsample_factors": [(1, 2), 2, 2, 2, 2, 2, 2, 2],
        "attn_blocks": [0, 0, 0, 0, 1, 1, 0, 0],
        "dropout": 0.0,
    },
}


# --------------------------------------------------------------------------- cache & download


def _syncnet_cache_dir() -> Path:
    override = os.environ.get("MVD_SYNCNET_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return base / "mvdirector" / "syncnet"


def ensure_syncnet_model(model_path: Path | None = None) -> Path:
    """Resolve an explicit ``stable_syncnet.pt`` path or download and cache it."""
    return download_cached_model(
        STABLE_SYNCNET_FILENAME,
        STABLE_SYNCNET_URL,
        _syncnet_cache_dir(),
        model_path=model_path,
        label="StableSyncNet checkpoint",
        env_var="MVD_SYNCNET_CACHE_DIR",
        timeout=300.0,
        client_factory=httpx.Client,
    )


# --------------------------------------------------------------------------- audio mel features


@functools.lru_cache(maxsize=1)
def _mel_basis() -> np.ndarray:
    return librosa.filters.mel(
        sr=SYNCNET_SAMPLE_RATE,
        n_fft=_AUDIO_N_FFT,
        n_mels=_AUDIO_NUM_MELS,
        fmin=_AUDIO_FMIN,
        fmax=_AUDIO_FMAX,
    )


def mel_spectrogram(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Compute the normalized ``(80, T_mel)`` log-mel spectrogram expected by StableSyncNet."""
    wav = np.asarray(samples, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav.size == 0 or sample_rate <= 0:
        return np.zeros((_AUDIO_NUM_MELS, 0), dtype=np.float32)
    if sample_rate != SYNCNET_SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sample_rate, target_sr=SYNCNET_SAMPLE_RATE)
    if wav.size > 1:
        wav = np.concatenate((wav[:1], wav[1:] - _AUDIO_PREEMPHASIS * wav[:-1]))
    stft = librosa.stft(
        y=wav,
        n_fft=_AUDIO_N_FFT,
        hop_length=_AUDIO_HOP_SIZE,
        win_length=_AUDIO_WIN_SIZE,
    )
    mel = np.dot(_mel_basis(), np.abs(stft))
    min_level = np.exp(_AUDIO_MIN_LEVEL_DB / 20.0 * np.log(10.0))
    db = 20.0 * np.log10(np.maximum(min_level, mel)) - _AUDIO_REF_LEVEL_DB
    normalized = (2.0 * _AUDIO_MAX_ABS_VALUE) * (
        (db - _AUDIO_MIN_LEVEL_DB) / (-_AUDIO_MIN_LEVEL_DB)
    ) - _AUDIO_MAX_ABS_VALUE
    return np.clip(normalized, -_AUDIO_MAX_ABS_VALUE, _AUDIO_MAX_ABS_VALUE).astype(np.float32)


def mel_window_for_frame(mel: np.ndarray, frame_index: int) -> np.ndarray | None:
    """Extract the ``(80, 52)`` mel slice aligned to a 25-fps video frame index."""
    start = int(80.0 * (frame_index / SYNCNET_FPS))
    end = start + SYNCNET_MEL_WINDOW
    if start < 0 or end > mel.shape[1]:
        return None
    return mel[:, start:end]


# --------------------------------------------------------------------------- video & face crop


def resample_frames_to_25fps(frames: list[np.ndarray], fps: float) -> list[np.ndarray]:
    """Nearest-frame resample to StableSyncNet's 25-fps cadence."""
    if not frames or fps <= 0:
        return []
    if abs(fps - SYNCNET_FPS) < 1e-3:
        return list(frames)
    target_len = max(1, round(len(frames) * SYNCNET_FPS / fps))
    indices = np.clip(
        np.round(np.arange(target_len) * (fps / SYNCNET_FPS)).astype(int),
        0,
        len(frames) - 1,
    )
    return [frames[int(i)] for i in indices]


def extract_face_tracks(
    frames: list[np.ndarray],
    face_analyzer: FaceAnalyzer,
    max_faces: int = 1,
) -> list[tuple[float, list[tuple[int, int, int, int]]]]:
    """Track up to ``max_faces`` face bounding boxes across frames using ``face_analyzer``.

    Returns ``(face_presence, smoothed_boxes)`` for every active track.
    """
    if not frames:
        return []
    limit = max(1, max_faces)
    n_frames = len(frames)
    frame_h, frame_w = frames[0].shape[0], frames[0].shape[1]
    coords = [np.full((n_frames, 4), np.nan, dtype=np.float64) for _ in range(limit)]
    anchors: list[float | None] = [None] * limit

    for idx, frame in enumerate(frames):
        detected = [f.bbox for f in face_analyzer.faces(frame) if f.bbox is not None]
        if not detected:
            continue
        if limit == 1:
            # FaceAnalyzer returns faces largest-first; keep the foreground singer rather than
            # sorting left-to-right (which could latch onto a smaller background face).
            coords[0][idx] = detected[0]
            anchors[0] = (detected[0][0] + detected[0][2]) * 0.5 / max(frame_w, 1)
            continue
        detected.sort(key=lambda b: (b[0] + b[2]) * 0.5)
        used: set[int] = set()
        for box in detected:
            cx = (box[0] + box[2]) * 0.5 / max(frame_w, 1)
            initialized = [
                (i, anchors[i]) for i in range(limit) if i not in used and anchors[i] is not None
            ]
            if initialized:
                slot = min(initialized, key=lambda pair: abs(cx - pair[1]))[0]  # type: ignore[operator]
                if abs(cx - anchors[slot]) > 0.25:  # type: ignore[operator]
                    empty = next(
                        (i for i in range(limit) if i not in used and anchors[i] is None),
                        None,
                    )
                    if empty is not None:
                        slot = empty
            else:
                slot = next((i for i in range(limit) if i not in used), -1)
                if slot < 0:
                    continue
            used.add(slot)
            anchors[slot] = cx
            coords[slot][idx] = box

    results: list[tuple[float, list[tuple[int, int, int, int]]]] = []
    for track, anchor in zip(coords, anchors):
        if anchor is None:
            continue
        presence = float(np.mean(~np.isnan(track[:, 0])))
        smoothed = np.column_stack([smooth(fill_gaps(track[:, col]), width=5) for col in range(4)])
        boxes: list[tuple[int, int, int, int]] = []
        for row in smoothed:
            x1 = max(0, min(frame_w - 1, int(round(row[0]))))
            y1 = max(0, min(frame_h - 1, int(round(row[1]))))
            x2 = max(x1 + 1, min(frame_w, int(round(row[2]))))
            y2 = max(y1 + 1, min(frame_h, int(round(row[3]))))
            boxes.append((x1, y1, x2, y2))
        results.append((presence, boxes))
    return results


def crop_lower_face(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    margin: float = 1.3,
) -> np.ndarray:
    """Square-crop around ``bbox``, resize to 256x256, normalize to ``[-1, 1]``, keep lower half.

    Returns a ``(3, 128, 256)`` float32 CHW array matching StableSyncNet's pixel-space input.
    """
    frame_h, frame_w = frame.shape[0], frame.shape[1]
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    half = max(x2 - x1, y2 - y1) * margin * 0.5
    sx1 = max(0, int(round(cx - half)))
    sy1 = max(0, int(round(cy - half)))
    sx2 = min(frame_w, max(sx1 + 1, int(round(cx + half))))
    sy2 = min(frame_h, max(sy1 + 1, int(round(cy + half))))

    crop = Image.fromarray(frame[sy1:sy2, sx1:sx2]).resize(
        (SYNCNET_RESOLUTION, SYNCNET_RESOLUTION),
        Image.Resampling.BICUBIC,
    )
    arr = np.asarray(crop, dtype=np.float32) / 127.5 - 1.0
    lower = arr[SYNCNET_LOWER_HALF_HEIGHT:, :, :]
    return np.transpose(lower, (2, 0, 1))


# --------------------------------------------------------------------------- embedding lag sweep


def score_embedding_sequences(
    vision_embeds: np.ndarray,
    audio_embeds: np.ndarray,
    max_lag_frames: int,
    face_presence: float,
) -> SyncMeasurement:
    """Find the best mean cosine similarity and lag across ``±max_lag_frames`` at 25 fps."""
    n_v, n_a = len(vision_embeds), len(audio_embeds)
    if n_v == 0 or n_a == 0:
        return SyncMeasurement(
            correlation=0.0,
            lag_frames=0,
            face_presence=face_presence,
            eval_fps=SYNCNET_FPS,
            confidence=0.0,
        )

    sims: list[tuple[int, float]] = []
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        if lag >= 0:
            overlap = min(n_v - lag, n_a)
            if overlap <= 0:
                continue
            v_slice = vision_embeds[lag : lag + overlap]
            a_slice = audio_embeds[:overlap]
        else:
            overlap = min(n_v, n_a + lag)
            if overlap <= 0:
                continue
            v_slice = vision_embeds[:overlap]
            a_slice = audio_embeds[-lag : -lag + overlap]
        sim = float(np.mean(np.sum(v_slice * a_slice, axis=1)))
        sims.append((lag, sim))

    if not sims:
        return SyncMeasurement(
            correlation=0.0,
            lag_frames=0,
            face_presence=face_presence,
            eval_fps=SYNCNET_FPS,
            confidence=0.0,
        )

    best_lag, best_sim = max(sims, key=lambda pair: pair[1])
    median_sim = float(np.median([s for _, s in sims]))
    confidence = max(0.0, best_sim - median_sim)
    return SyncMeasurement(
        correlation=max(0.0, best_sim),
        lag_frames=best_lag,
        face_presence=face_presence,
        eval_fps=SYNCNET_FPS,
        confidence=confidence,
    )


# --------------------------------------------------------------------------- pure-PyTorch model


# Metal's MPS runtime shares process-wide command queue and allocator state; serialize all
# MPS initialization, inference, tensor transfers, and cleanup across concurrent instances.
_MPS_LOCK = threading.RLock()
_MODEL_LOAD_LOCK = threading.Lock()
_MODEL_POOL_LOCK = threading.Lock()


@dataclass
class _SharedModelEntry:
    model: Any
    refcount: int = 0


_MODEL_POOL: dict[tuple[str, int, int, str, int], _SharedModelEntry] = {}


def _is_mps_device(device: str) -> bool:
    return device.strip().lower().startswith("mps")


def _synchronize_mps(torch_mod: Any) -> None:
    if torch_mod is None:
        return
    mps = getattr(torch_mod, "mps", None)
    sync = getattr(mps, "synchronize", None)
    if callable(sync):
        with contextlib.suppress(RuntimeError):
            sync()


@contextlib.contextmanager
def _mps_guard(torch_mod: Any, device: str) -> Iterator[None]:
    """Serialize MPS operations process-wide and drain Metal before releasing the lock."""
    if not _is_mps_device(device):
        yield
        return
    with _MPS_LOCK:
        try:
            yield
        finally:
            _synchronize_mps(torch_mod)


def _import_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise DependencyMissing(
            "PyTorch is not installed. Install the 'syncnet' extra "
            '(`pip install -e ".[qc,syncnet]"`) to use qc.lipsync_backend: stable_syncnet, '
            "or switch to qc.lipsync_backend: mediapipe."
        ) from exc


def _resolve_device(torch_mod: Any, requested: str) -> str:
    if requested != "auto":
        return requested
    if torch_mod.cuda.is_available():
        return "cuda"
    mps = getattr(getattr(torch_mod, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def build_stable_syncnet(torch_mod: Any) -> Any:
    """Construct ByteDance LatentSync's pixel-space ``StableSyncNet`` without diffusers/einops.

    Parameter names and shapes match ``checkpoints/stable_syncnet.pt``
    (``configs/syncnet/syncnet_16_pixel_attn.yaml``) verbatim so ``load_state_dict`` succeeds
    with ``strict=True``.
    """
    nn = torch_mod.nn
    F = torch_mod.nn.functional
    module_base: Any = nn.Module

    class _GEGLU(module_base):
        def __init__(self, dim_in: int, dim_out: int) -> None:
            super().__init__()
            self.proj = nn.Linear(dim_in, dim_out * 2)

        def forward(self, hidden_states: Any) -> Any:
            hidden, gate = self.proj(hidden_states).chunk(2, dim=-1)
            return hidden * F.gelu(gate)

    class _FeedForward(module_base):
        def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0) -> None:
            super().__init__()
            inner_dim = int(dim * mult)
            self.net = nn.ModuleList(
                [_GEGLU(dim, inner_dim), nn.Dropout(dropout), nn.Linear(inner_dim, dim)]
            )

        def forward(self, hidden_states: Any) -> Any:
            for layer in self.net:
                hidden_states = layer(hidden_states)
            return hidden_states

    class _SelfAttention(module_base):
        def __init__(
            self,
            query_dim: int,
            heads: int = 8,
            dim_head: int = 64,
            dropout: float = 0.0,
            bias: bool = True,
        ) -> None:
            super().__init__()
            inner_dim = dim_head * heads
            self.heads = heads
            self.to_q = nn.Linear(query_dim, inner_dim, bias=bias)
            self.to_k = nn.Linear(query_dim, inner_dim, bias=bias)
            self.to_v = nn.Linear(query_dim, inner_dim, bias=bias)
            self.to_out = nn.ModuleList([nn.Linear(inner_dim, query_dim), nn.Dropout(dropout)])

        def forward(self, hidden_states: Any) -> Any:
            b, seq_len, dim = hidden_states.shape
            head_dim = dim // self.heads
            q = (
                self.to_q(hidden_states)
                .reshape(b, seq_len, self.heads, head_dim)
                .permute(0, 2, 1, 3)
            )
            k = (
                self.to_k(hidden_states)
                .reshape(b, seq_len, self.heads, head_dim)
                .permute(0, 2, 1, 3)
            )
            v = (
                self.to_v(hidden_states)
                .reshape(b, seq_len, self.heads, head_dim)
                .permute(0, 2, 1, 3)
            )
            out = F.scaled_dot_product_attention(q, k, v)
            out = out.permute(0, 2, 1, 3).reshape(b, seq_len, dim)
            out = self.to_out[0](out)
            return self.to_out[1](out)

    class _ResnetBlock2D(module_base):
        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            dropout: float = 0.0,
            norm_num_groups: int = 32,
            eps: float = 1e-6,
            downsample_factor: int | tuple[int, int] = 2,
        ) -> None:
            super().__init__()
            self.norm1 = nn.GroupNorm(norm_num_groups, in_channels, eps=eps, affine=True)
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
            self.norm2 = nn.GroupNorm(norm_num_groups, out_channels, eps=eps, affine=True)
            self.dropout = nn.Dropout(dropout)
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
            self.act_fn = nn.SiLU()
            self.conv_shortcut = (
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
                if in_channels != out_channels
                else None
            )
            if downsample_factor == 1:
                self.downsample_conv = None
                self.pad = (0, 0, 0, 0)
            else:
                self.downsample_conv = nn.Conv2d(
                    out_channels, out_channels, kernel_size=3, stride=downsample_factor, padding=0
                )
                self.pad = (0, 1, 0, 1)
                if isinstance(downsample_factor, tuple):
                    if downsample_factor[0] == 1:
                        self.pad = (0, 1, 1, 1)
                    elif downsample_factor[1] == 1:
                        self.pad = (1, 1, 0, 1)

        def forward(self, input_tensor: Any) -> Any:
            h = self.conv1(self.act_fn(self.norm1(input_tensor)))
            h = self.conv2(self.dropout(self.act_fn(self.norm2(h))))
            if self.conv_shortcut is not None:
                input_tensor = self.conv_shortcut(input_tensor)
            h = h + input_tensor
            if self.downsample_conv is not None:
                h = self.downsample_conv(F.pad(h, self.pad, mode="constant", value=0))
            return h

    class _AttentionBlock2D(module_base):
        def __init__(self, query_dim: int, norm_num_groups: int = 32, dropout: float = 0.0) -> None:
            super().__init__()
            self.norm1 = nn.GroupNorm(norm_num_groups, query_dim, eps=1e-6, affine=True)
            self.norm2 = nn.LayerNorm(query_dim)
            self.norm3 = nn.LayerNorm(query_dim)
            self.ff = _FeedForward(query_dim, dropout=dropout)
            self.conv_in = nn.Conv2d(query_dim, query_dim, kernel_size=1, stride=1, padding=0)
            self.conv_out = nn.Conv2d(query_dim, query_dim, kernel_size=1, stride=1, padding=0)
            self.attn = _SelfAttention(
                query_dim=query_dim,
                heads=8,
                dim_head=query_dim // 8,
                dropout=dropout,
                bias=True,
            )

        def forward(self, hidden_states: Any) -> Any:
            b, c, h, w = hidden_states.shape
            residual = hidden_states
            x = self.conv_in(self.norm1(hidden_states))
            x = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
            x = self.attn(self.norm2(x)) + x
            x = self.ff(self.norm3(x)) + x
            x = x.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
            return self.conv_out(x) + residual

    class _DownEncoder2D(module_base):
        def __init__(self, cfg: dict[str, Any]) -> None:
            super().__init__()
            channels: list[int] = cfg["block_out_channels"]
            factors: list[int | tuple[int, int]] = cfg["downsample_factors"]
            attns: list[int] = cfg["attn_blocks"]
            dropout: float = cfg["dropout"]
            self.conv_in = nn.Conv2d(
                cfg["in_channels"], channels[0], kernel_size=3, stride=1, padding=1
            )
            blocks: list[Any] = []
            prev = channels[0]
            for out_c, factor, use_attn in zip(channels, factors, attns):
                blocks.append(
                    _ResnetBlock2D(prev, out_c, dropout=dropout, downsample_factor=factor)
                )
                if use_attn:
                    blocks.append(_AttentionBlock2D(out_c, dropout=dropout))
                prev = out_c
            self.down_blocks = nn.ModuleList(blocks)
            self.norm_out = nn.GroupNorm(32, channels[-1], eps=1e-6)
            self.act_fn_out = nn.ReLU()

        def forward(self, hidden_states: Any) -> Any:
            x = self.conv_in(hidden_states)
            for block in self.down_blocks:
                x = block(x)
            return self.act_fn_out(self.norm_out(x))

    class _StableSyncNet(module_base):
        def __init__(self) -> None:
            super().__init__()
            self.audio_encoder = _DownEncoder2D(_SYNCNET_ARCH["audio_encoder"])
            self.visual_encoder = _DownEncoder2D(_SYNCNET_ARCH["visual_encoder"])
            self.eval()

        def encode_visual(self, image_sequences: Any) -> Any:
            embeds = self.visual_encoder(image_sequences)
            return F.normalize(embeds.reshape(embeds.shape[0], -1), p=2, dim=1)

        def encode_audio(self, audio_sequences: Any) -> Any:
            embeds = self.audio_encoder(audio_sequences)
            return F.normalize(embeds.reshape(embeds.shape[0], -1), p=2, dim=1)

        def forward(self, image_sequences: Any, audio_sequences: Any) -> tuple[Any, Any]:
            return self.encode_visual(image_sequences), self.encode_audio(audio_sequences)

    return _StableSyncNet()


def _load_stable_syncnet_checkpoint(torch_mod: Any, model_path: Path | None, device: str) -> Any:
    """Load ``stable_syncnet.pt`` with ``weights_only=True`` (re-downloading once if corrupt)."""
    resolved = ensure_syncnet_model(model_path=model_path)

    def _load(path: Path) -> Any:
        model = build_stable_syncnet(torch_mod)
        map_location = "cpu" if _is_mps_device(device) else device
        checkpoint = torch_mod.load(str(path), map_location=map_location, weights_only=True)
        state_dict = (
            checkpoint["state_dict"]
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict, strict=True)
        with _mps_guard(torch_mod, device):
            model.to(device)
            model.eval()
        return model

    load_errors = (
        RuntimeError,
        ValueError,
        OSError,
        KeyError,
        EOFError,
        TypeError,
        pickle.UnpicklingError,
        zipfile.BadZipFile,
    )
    try:
        return _load(resolved)
    except load_errors as exc:
        if model_path is not None:
            raise DependencyMissing(
                f"StableSyncNet could not load checkpoint {resolved}: {exc}"
            ) from exc
        log.warning(
            "Cached StableSyncNet checkpoint %s failed to load (%s); downloading again",
            resolved,
            exc,
        )
        with contextlib.suppress(OSError):
            resolved.unlink(missing_ok=True)
        resolved = ensure_syncnet_model(model_path=None)
        try:
            return _load(resolved)
        except load_errors as retry_exc:
            with contextlib.suppress(OSError):
                resolved.unlink(missing_ok=True)
            raise DependencyMissing(
                f"StableSyncNet could not load the freshly downloaded checkpoint {resolved}: "
                f"{retry_exc}. Retry, or set qc.lipsync_backend: mediapipe in project.yaml."
            ) from retry_exc


# --------------------------------------------------------------------------- scorer


def _model_pool_key(
    resolved_path: Path, device: str, torch_mod: Any
) -> tuple[str, int, int, str, int]:
    stat = resolved_path.stat()
    return (str(resolved_path), stat.st_mtime_ns, stat.st_size, device, id(torch_mod))


def _acquire_shared_model(
    torch_mod: Any, model_path: Path | None, device: str
) -> tuple[tuple[str, int, int, str, int], Any]:
    """Share one read-only eval model per ``(checkpoint, device)`` across concurrent scorers."""
    with _MODEL_LOAD_LOCK:
        resolved = ensure_syncnet_model(model_path=model_path)
        key = _model_pool_key(resolved, device, torch_mod)
        with _MODEL_POOL_LOCK:
            entry = _MODEL_POOL.get(key)
            if entry is not None:
                entry.refcount += 1
                return key, entry.model
        model = _load_stable_syncnet_checkpoint(torch_mod, model_path, device)
        final_resolved = ensure_syncnet_model(model_path=model_path)
        final_key = _model_pool_key(final_resolved, device, torch_mod)
        reused: Any = None
        with _MODEL_POOL_LOCK:
            existing = _MODEL_POOL.get(final_key)
            if existing is not None:
                existing.refcount += 1
                reused = existing.model
            else:
                _MODEL_POOL[final_key] = _SharedModelEntry(model=model, refcount=1)
                return final_key, model
        if _is_mps_device(device):
            with _mps_guard(torch_mod, device):
                del model
        return final_key, reused


def _release_shared_model(
    torch_mod: Any,
    device: str,
    key: tuple[str, int, int, str, int] | None,
    model_to_drop: Any,
) -> None:
    drop_ref: Any = None
    if key is not None:
        with _MODEL_POOL_LOCK:
            entry = _MODEL_POOL.get(key)
            if entry is not None:
                entry.refcount -= 1
                if entry.refcount <= 0:
                    _MODEL_POOL.pop(key, None)
                    drop_ref = entry.model
                    entry.model = None
            del entry
    else:
        drop_ref = model_to_drop
    del model_to_drop
    if drop_ref is not None and _is_mps_device(device):
        with _mps_guard(torch_mod, device):
            del drop_ref
            empty_cache = getattr(getattr(torch_mod, "mps", None), "empty_cache", None)
            if callable(empty_cache):
                with contextlib.suppress(RuntimeError):
                    empty_cache()


def _audio_cache_key(samples: np.ndarray, sample_rate: int) -> tuple[int, int, str]:
    """Cheap identity of an audio track, so cached audio embeddings are reused only for it."""
    arr = np.ascontiguousarray(samples)
    return (
        int(sample_rate),
        int(arr.size),
        hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest(),
    )


class StableSyncNetScorer:
    """LipSyncScorer using ByteDance LatentSync's ``stable_syncnet.pt`` + MediaPipe."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        device: str = "auto",
        face_analyzer: FaceAnalyzer | None = None,
        batch_size: int = 16,
        _encoder: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self._batch_size = max(1, batch_size)
        self._closed = False
        self._lock = threading.Lock()
        self._owns_faces = face_analyzer is None
        self._faces: FaceAnalyzer = (
            face_analyzer if face_analyzer is not None else MediaPipeFaceAnalyzer()
        )
        self._encoder = _encoder
        self._torch: Any = None
        self._device = "cpu"
        self._model: Any = None
        self._model_key: tuple[str, int, int, str, int] | None = None
        if _encoder is None:
            try:
                self._torch = _import_torch()
                self._device = _resolve_device(self._torch, device)
                self._model_key, self._model = _acquire_shared_model(
                    self._torch, model_path, self._device
                )
            except Exception:
                self.close()
                raise

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            model_key = self._model_key
            self._model_key = None
            if model_key is not None:
                self._model = None
                model_to_drop = None
            else:
                model_to_drop = self._model
                self._model = None
        _release_shared_model(self._torch, self._device, model_key, model_to_drop)
        if self._owns_faces:
            closer = getattr(self._faces, "close", None)
            if callable(closer):
                closer()

    def __enter__(self) -> StableSyncNetScorer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _run_model_batch(self, chunk: np.ndarray, *, modality: str) -> np.ndarray:
        torch_mod = self._torch
        with _mps_guard(torch_mod, self._device), self._lock:
            if self._closed or self._model is None:
                raise RuntimeError("StableSyncNetScorer has been closed")
            with torch_mod.no_grad():
                batch = torch_mod.from_numpy(chunk).to(self._device, dtype=torch_mod.float32)
                encoded = (
                    self._model.encode_visual(batch)
                    if modality == "visual"
                    else self._model.encode_audio(batch)
                )
                return np.asarray(encoded.cpu().numpy())

    def _encode_visual(self, visual_windows: np.ndarray) -> np.ndarray:
        parts = [
            self._run_model_batch(
                visual_windows[start : start + self._batch_size], modality="visual"
            )
            for start in range(0, len(visual_windows), self._batch_size)
        ]
        return np.concatenate(parts, axis=0) if parts else np.zeros((0, 0), dtype=np.float32)

    def _encode_visual_from_crops(
        self,
        crops: list[np.ndarray],
        n_windows: int,
        *,
        window_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Stream visual windows per batch so long clips do not materialize gigabytes in RAM."""
        indices = list(range(n_windows)) if window_indices is None else list(window_indices)
        parts: list[np.ndarray] = []
        for start in range(0, len(indices), self._batch_size):
            batch_indices = indices[start : start + self._batch_size]
            batch_np = np.stack(
                [np.concatenate(crops[i : i + SYNCNET_NUM_FRAMES], axis=0) for i in batch_indices],
                axis=0,
            ).astype(np.float32)
            parts.append(self._run_model_batch(batch_np, modality="visual"))
        return np.concatenate(parts, axis=0) if parts else np.zeros((0, 0), dtype=np.float32)

    def _encode_audio(self, audio_windows: np.ndarray) -> np.ndarray:
        parts = [
            self._run_model_batch(audio_windows[start : start + self._batch_size], modality="audio")
            for start in range(0, len(audio_windows), self._batch_size)
        ]
        return np.concatenate(parts, axis=0) if parts else np.zeros((0, 0), dtype=np.float32)

    def _encode_batches(
        self, visual_windows: np.ndarray, audio_windows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._encoder is not None:
            return self._encoder(visual_windows, audio_windows)
        return self._encode_visual(visual_windows), self._encode_audio(audio_windows)

    _CPU_LONG_CLIP_WINDOW_THRESHOLD = 125

    def prepare_visual_features(
        self,
        frames: list[np.ndarray],
        fps: float,
        max_faces: int = 1,
    ) -> dict[str, Any]:
        """Extract face tracks and visual embeddings once for reuse across real + decoy audio.

        Video resampling, face detection, lower-face cropping, and the 2D/3D SyncNet visual CNN
        depend only on the clip frames — never on the audio shift. Caching them cuts CPU SyncNet
        latency by ~4-5x when scoring decoy shifts while keeping measurements numerically identical.
        On CPU, clips longer than ~5.6s (>125 sliding windows) evaluate at stride 2 to halve CNN
        window count while preserving lag measurement precision in 25 fps frame units.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("StableSyncNetScorer has been closed")
        frames_25 = resample_frames_to_25fps(frames, fps)
        if not frames_25:
            return {"n_visual_windows": 0, "tracks": [], "encoded": [], "track_boxes": []}
        tracks = extract_face_tracks(frames_25, self._faces, max_faces=max_faces)
        if not tracks:
            return {"n_visual_windows": 0, "tracks": [], "encoded": [], "track_boxes": []}
        frame_h, frame_w = int(frames_25[0].shape[0]), int(frames_25[0].shape[1])
        track_boxes: list[
            tuple[tuple[float, float, float, float] | None, float | None, float | None]
        ] = []
        for _, boxes in tracks:
            if boxes and frame_w > 0 and frame_h > 0:
                x1 = float(np.clip(float(np.median([b[0] for b in boxes])) / frame_w, 0.0, 1.0))
                y1 = float(np.clip(float(np.median([b[1] for b in boxes])) / frame_h, 0.0, 1.0))
                x2 = float(np.clip(float(np.median([b[2] for b in boxes])) / frame_w, x1, 1.0))
                y2 = float(np.clip(float(np.median([b[3] for b in boxes])) / frame_h, y1, 1.0))
                bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if bw > 0.0 and bh > 0.0:
                    fbox = (round(x1, 4), round(y1, 4), round(bw, 4), round(bh, 4))
                    track_boxes.append((fbox, round(x1 + 0.5 * bw, 4), round(bh, 4)))
                    continue
            track_boxes.append((None, None, None))
        n_visual_windows = len(frames_25) - SYNCNET_NUM_FRAMES + 1
        if n_visual_windows <= 0:
            return {
                "n_visual_windows": n_visual_windows,
                "tracks": tracks,
                "encoded": [],
                "track_boxes": track_boxes,
            }
        window_stride = (
            2
            if self._encoder is None
            and self._device == "cpu"
            and n_visual_windows > self._CPU_LONG_CLIP_WINDOW_THRESHOLD
            else 1
        )
        window_indices = list(range(0, n_visual_windows, window_stride))
        encoded: list[tuple[float, np.ndarray]] = []
        for presence, boxes in tracks:
            crops = [crop_lower_face(frame, box) for frame, box in zip(frames_25, boxes)]
            if self._encoder is None:
                visual_embeds = (
                    self._encode_visual_from_crops(
                        crops, n_visual_windows, window_indices=window_indices
                    )
                    if window_stride > 1
                    else self._encode_visual_from_crops(crops, n_visual_windows)
                )
                encoded.append((presence, visual_embeds))
            else:
                visual_windows = np.stack(
                    [
                        np.concatenate(crops[i : i + SYNCNET_NUM_FRAMES], axis=0)
                        for i in window_indices
                    ],
                    axis=0,
                ).astype(np.float32)
                encoded.append((presence, visual_windows))
        return {
            "n_visual_windows": n_visual_windows,
            "window_stride": window_stride,
            "window_indices": window_indices,
            "tracks": tracks,
            "track_boxes": track_boxes,
            "encoded": encoded,
            "custom_encoder": self._encoder is not None,
        }

    def score_all(
        self,
        frames: list[np.ndarray],
        fps: float,
        samples: np.ndarray,
        sample_rate: int,
        max_lag_seconds: float,
        max_faces: int = 1,
        *,
        prepared_visual: dict[str, Any] | None = None,
        audio_shift_seconds: float | None = None,
    ) -> list[SyncMeasurement]:
        """Score every tracked face in ``frames`` (up to ``max_faces``).

        When ``prepared_visual`` already caches ``audio_embeds`` from the unshifted pass and
        ``audio_shift_seconds`` is supplied (decoy shift evaluation), circularly rolls the cached
        audio embeddings instead of re-running the audio ResNet+Attention encoder from scratch.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("StableSyncNetScorer has been closed")
        if prepared_visual is None:
            prepared_visual = self.prepare_visual_features(frames, fps, max_faces=max_faces)
        tracks = prepared_visual["tracks"]
        if not tracks:
            return []
        track_boxes: list[
            tuple[tuple[float, float, float, float] | None, float | None, float | None]
        ] = prepared_visual.get("track_boxes") or [(None, None, None)] * len(tracks)

        n_visual_windows = int(prepared_visual["n_visual_windows"])
        if n_visual_windows <= 0:
            return [
                SyncMeasurement(
                    correlation=0.0,
                    lag_frames=0,
                    face_presence=p,
                    eval_fps=SYNCNET_FPS,
                    confidence=0.0,
                    face_box=tb[0],
                    face_center_x=tb[1],
                    face_height_fraction=tb[2],
                )
                for (p, _), tb in zip(tracks, track_boxes)
            ]

        window_stride = max(1, int(prepared_visual.get("window_stride", 1)))
        window_indices = prepared_visual.get("window_indices") or list(
            range(0, n_visual_windows, window_stride)
        )
        uses_custom_encoder = bool(prepared_visual.get("custom_encoder"))
        cached_audio_embeds: np.ndarray | None = None
        audio_windows: np.ndarray | None = None

        # The cached embeddings belong to one audio track: only roll them for that same track
        # (a duet stem or wrong-vocal comparison reusing these visuals must re-encode).
        audio_key = _audio_cache_key(samples, sample_rate)
        base_audio_embeds = prepared_visual.get("audio_embeds")
        if (
            audio_shift_seconds is not None
            and math.isfinite(audio_shift_seconds)
            and not uses_custom_encoder
            and isinstance(base_audio_embeds, np.ndarray)
            and len(base_audio_embeds) > 0
            and prepared_visual.get("audio_embeds_key") == audio_key
        ):
            shift_steps = int(round(audio_shift_seconds * SYNCNET_FPS / window_stride))
            cached_audio_embeds = np.roll(base_audio_embeds, shift_steps, axis=0)
        else:
            audio_samples = (
                np.roll(samples, int(round(audio_shift_seconds * sample_rate)))
                if audio_shift_seconds is not None
                else samples
            )
            mel = mel_spectrogram(audio_samples, sample_rate)
            audio_list: list[np.ndarray] = []
            for idx in window_indices:
                window = mel_window_for_frame(mel, idx)
                if window is None:
                    break
                audio_list.append(window[np.newaxis, :, :])  # (1, 80, 52)
            if not audio_list:
                return [
                    SyncMeasurement(
                        correlation=0.0,
                        lag_frames=0,
                        face_presence=p,
                        eval_fps=SYNCNET_FPS,
                        confidence=0.0,
                        face_box=tb[0],
                        face_center_x=tb[1],
                        face_height_fraction=tb[2],
                    )
                    for (p, _), tb in zip(tracks, track_boxes)
                ]
            audio_windows = np.stack(audio_list, axis=0).astype(np.float32)
            if not uses_custom_encoder:
                cached_audio_embeds = self._encode_audio(audio_windows)
                if audio_shift_seconds is None:
                    prepared_visual["audio_embeds"] = cached_audio_embeds
                    prepared_visual["audio_embeds_key"] = audio_key

        max_lag_frames = max(1, round(max_lag_seconds * SYNCNET_FPS))
        max_lag_steps = max(1, round(max_lag_frames / window_stride))

        measurements: list[SyncMeasurement] = []
        for idx, (presence, payload) in enumerate(prepared_visual["encoded"]):
            if cached_audio_embeds is not None:
                v_embeds, a_embeds = payload, cached_audio_embeds
            else:
                assert audio_windows is not None
                v_embeds, a_embeds = self._encode_batches(payload, audio_windows)
            m = score_embedding_sequences(v_embeds, a_embeds, max_lag_steps, presence)
            fbox, fcx, fheight = track_boxes[idx] if idx < len(track_boxes) else (None, None, None)
            lag_frames = m.lag_frames * window_stride if window_stride > 1 else m.lag_frames
            measurements.append(
                dataclasses.replace(
                    m,
                    lag_frames=lag_frames,
                    face_box=fbox,
                    face_center_x=fcx,
                    face_height_fraction=fheight,
                )
            )
        return measurements

    def score(
        self,
        frames: list[np.ndarray],
        fps: float,
        samples: np.ndarray,
        sample_rate: int,
        max_lag_seconds: float,
        max_faces: int = 1,
        *,
        prepared_visual: dict[str, Any] | None = None,
        audio_shift_seconds: float | None = None,
    ) -> SyncMeasurement:
        measurements = self.score_all(
            frames,
            fps,
            samples,
            sample_rate,
            max_lag_seconds,
            max_faces=max_faces,
            prepared_visual=prepared_visual,
            audio_shift_seconds=audio_shift_seconds,
        )
        if not measurements:
            return SyncMeasurement(
                correlation=0.0,
                lag_frames=0,
                face_presence=0.0,
                eval_fps=SYNCNET_FPS,
                confidence=0.0,
            )
        present = [m for m in measurements if m.face_presence >= 0.5]
        pool = present or measurements
        return max(pool, key=lambda m: (m.correlation, m.face_presence))
