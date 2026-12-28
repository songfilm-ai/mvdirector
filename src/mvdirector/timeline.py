# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Framework-independent, versioned declarative timeline schema and exporter."""

from __future__ import annotations

import json
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from mvdirector.errors import ConfigError, MVDError
from mvdirector.models import (
    Analysis,
    ContinuityMode,
    Framing,
    Manifest,
    ShotType,
    StrictModel,
    validate_safe_id,
)
from mvdirector.project import Project
from mvdirector.store import atomic_write
from mvdirector.timebase import ffmpeg_fps_expr

if TYPE_CHECKING:
    from mvdirector.assemble import ResolvedAssemblyPlan

TIMELINE_SCHEMA_VERSION = 1

CompositedSurfaceKind = Literal["screen", "mirror", "sign"]
OverlayKind = Literal[
    "title",
    "lyric_callout",
    "hud",
    "composited_surface",
    "atmosphere",
    "clock",
    "countdown",
    "counter",
    "custom",
]
DeviceTransitionKind = Literal[
    "screen_portal_cut",
    "grid_tile_flip",
    "phone_swipe_up",
    "crt_channel_snap",
    "strip_scan_reveal",
]
DEVICE_TRANSITION_KINDS: tuple[DeviceTransitionKind, ...] = (
    "screen_portal_cut",
    "grid_tile_flip",
    "phone_swipe_up",
    "crt_channel_snap",
    "strip_scan_reveal",
)

_FPS_RATIONAL_RE = re.compile(r"^[1-9]\d*(?:/[1-9]\d*)?$")


def _no_bool(value: Any, info: ValidationInfo) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{info.field_name} must be a number, not a boolean.")
    return value


def _rel_posix(value: str, label: str) -> str:
    clean = value.strip()
    if (
        not clean
        or clean.startswith("/")
        or "\\" in clean
        or any(ch in clean for ch in ("\x00", "\r", "\n"))
        or any(p in ("", ".", "..") for p in clean.split("/"))
    ):
        raise ValueError(f"{label} must be a safe project-relative POSIX path, got {value!r}.")
    return clean


def _nonneg_ts_list(values: Any, info: ValidationInfo) -> list[float]:
    if not isinstance(values, list):
        raise ValueError(f"{info.field_name} must be a list of timestamps.")
    out: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{info.field_name} entries must be finite non-negative numbers.")
        fval = float(item)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"{info.field_name} entries must be finite non-negative numbers.")
        out.append(fval)
    return out


def _safe_id(value: str, info: ValidationInfo) -> str:
    return validate_safe_id(value, str(info.field_name or "id"))


def _opt_safe_id(value: str | None, info: ValidationInfo) -> str | None:
    return validate_safe_id(value, str(info.field_name or "id")) if value is not None else None


def _rel_posix_v(value: str, info: ValidationInfo) -> str:
    return _rel_posix(value, str(info.field_name or "path"))


def _opt_rel_posix_v(value: str | None, info: ValidationInfo) -> str | None:
    return _rel_posix(value, str(info.field_name or "path")) if value is not None else None


_NumFloat = Annotated[float, BeforeValidator(_no_bool)]
_NumInt = Annotated[int, BeforeValidator(_no_bool)]
_OptNumFloat = Annotated[float | None, BeforeValidator(_no_bool)]
_SafeId = Annotated[str, AfterValidator(_safe_id)]
_OptSafeId = Annotated[str | None, AfterValidator(_opt_safe_id)]
_RelPosix = Annotated[str, AfterValidator(_rel_posix_v)]
_OptRelPosix = Annotated[str | None, AfterValidator(_opt_rel_posix_v)]


class TimelineTransition(StrictModel):
    """Transition joining the preceding clip into this clip."""

    kind: str = Field(
        min_length=1,
        description=(
            "Transition kind (e.g. 'blend', 'whip', 'flash', 'screen_portal_cut', "
            "'grid_tile_flip', 'phone_swipe_up', 'crt_channel_snap', 'strip_scan_reveal')."
        ),
    )
    duration_seconds: _NumFloat = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    overlap_frames: _NumInt = Field(default=0, ge=0)
    params: dict[str, Any] = Field(default_factory=dict)


class TimelineOverlay(StrictModel):
    """Declarative overlay, motion-graphic, or reserved compositing surface time window."""

    id: _SafeId
    kind: OverlayKind
    start: _NumFloat = Field(ge=0.0, allow_inf_nan=False)
    end: _NumFloat = Field(ge=0.0, allow_inf_nan=False)
    shot_id: _OptSafeId = None
    surface: CompositedSurfaceKind | None = None
    text: str = ""
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_interval(self) -> TimelineOverlay:
        if self.end < self.start:
            raise ValueError(f"Overlay {self.id!r} end ({self.end}) must be >= start.")
        return self


class TimelineClip(StrictModel):
    """One frame-exact clip placement on the assembled timeline."""

    shot_id: _SafeId
    source_shot_id: _OptSafeId = None
    index: _NumInt = Field(ge=0)
    start: _NumFloat = Field(ge=0.0, allow_inf_nan=False)
    end: _NumFloat = Field(gt=0.0, allow_inf_nan=False)
    frames: _NumInt = Field(ge=1)
    source_path: _OptRelPosix = Field(
        default=None,
        description="Project-relative POSIX path to the source video clip or still image.",
    )
    is_video: bool = True
    in_point_seconds: _NumFloat = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    sync_delay_seconds: _NumFloat = Field(default=0.0, allow_inf_nan=False)
    drop_first_frame: bool = False
    tail_handle_seconds: _NumFloat = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    continuity: ContinuityMode = ContinuityMode.CUT
    shot_type: ShotType = ShotType.PERFORMANCE
    framing: Framing = Framing.MEDIUM
    section: str | None = None
    setting: str = ""
    intensity: _NumFloat = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    lyrics: str = ""
    composited_surface: CompositedSurfaceKind | None = None
    transition_in: TimelineTransition | None = None

    @model_validator(mode="after")
    def _check_interval(self) -> TimelineClip:
        if self.end <= self.start:
            raise ValueError(f"Clip {self.shot_id!r} end ({self.end}) must be > start.")
        return self


class TimelineLook(StrictModel):
    """Project-wide color, grain, and aspect finishing settings."""

    color_grade: str = "none"
    film_grain: _NumFloat = Field(default=0.0, ge=0.0, le=25.0, allow_inf_nan=False)
    paper_grain: _NumFloat = Field(default=0.0, ge=0.0, le=25.0, allow_inf_nan=False)
    letterbox_aspect: str = "none"
    live_action_color_match: bool = True


class TimelineAudioTrack(StrictModel):
    """Soundtrack metadata and musical grid shared with downstream post-production tools."""

    mix_path: _RelPosix
    vocals_path: _OptRelPosix = None
    tempo_bpm: _OptNumFloat = Field(default=None, gt=0.0, allow_inf_nan=False)
    beats: Annotated[list[float], BeforeValidator(_nonneg_ts_list)] = Field(default_factory=list)
    bars: Annotated[list[float], BeforeValidator(_nonneg_ts_list)] = Field(default_factory=list)


class TimelineSourceVideo(StrictModel):
    """Fingerprint of the rendered video a timeline describes (size + modification time)."""

    size_bytes: _NumInt = Field(ge=0)
    mtime_ns: _NumInt = Field(ge=0)


def video_fingerprint(path: Path) -> TimelineSourceVideo | None:
    """Return the size/mtime fingerprint of ``path``, or ``None`` when it cannot be read."""
    try:
        st = path.stat()
    except OSError:
        return None
    return TimelineSourceVideo(size_bytes=int(st.st_size), mtime_ns=int(st.st_mtime_ns))


def timeline_is_stale_for(timeline: Timeline, video: Path) -> bool:
    """True when ``timeline`` is bound to a render and ``video`` is not that render.

    Timelines without a fingerprint (hand exports, older sidecars) are never reported stale.
    """
    if timeline.source_video is None:
        return False
    return video_fingerprint(video) != timeline.source_video


class Timeline(StrictModel):
    """Versioned declarative timeline emitted between video generation and post-production."""

    schema_version: _NumInt = Field(default=TIMELINE_SCHEMA_VERSION, ge=1)
    title: str
    width: _NumInt = Field(ge=64)
    height: _NumInt = Field(ge=64)
    fps: _NumInt = Field(ge=1)
    fps_rational: str | None = None
    duration: _NumFloat = Field(ge=0.0, allow_inf_nan=False)
    total_frames: _NumInt = Field(ge=0)
    look: TimelineLook = Field(default_factory=TimelineLook)
    audio: TimelineAudioTrack
    clips: list[TimelineClip] = Field(default_factory=list)
    overlays: list[TimelineOverlay] = Field(default_factory=list)
    source_video: TimelineSourceVideo | None = Field(
        default=None,
        description=(
            "Size/mtime of the render this timeline was written for. `mvd post` rebuilds a "
            "sidecar whose fingerprint no longer matches the input video."
        ),
    )

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: int) -> int:
        if value != TIMELINE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported timeline schema_version {value}.")
        return value

    @field_validator("fps_rational")
    @classmethod
    def _check_fps_rational(cls, value: str | None) -> str | None:
        if value is not None and not _FPS_RATIONAL_RE.match(value):
            raise ValueError(f"fps_rational must be a positive N or N/D rational, got {value!r}.")
        return value


def _to_project_relative(project_root: Path, candidate: Path | None) -> str | None:
    if candidate is None:
        return None
    root = project_root.resolve()
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        return None
    if resolved == root or not resolved.is_relative_to(root):
        return None
    return resolved.relative_to(root).as_posix()


def _project_relative_input(project: Project, raw: str, label: str) -> str:
    root = project.root.resolve()
    try:
        resolved = project.path(raw).resolve()
    except (OSError, RuntimeError, ConfigError) as exc:
        raise ConfigError(f"Timeline {label} path {raw!r} is invalid: {exc}") from exc
    if resolved == root or not resolved.is_relative_to(root):
        raise ConfigError(f"Timeline {label} path {raw!r} must stay inside project root {root}.")
    return resolved.relative_to(root).as_posix()


def build_timeline_from_plan(
    project: Project,
    manifest: Manifest,
    resolved: ResolvedAssemblyPlan,
) -> Timeline:
    """Serialize a pre-resolved :class:`ResolvedAssemblyPlan` into a :class:`Timeline`."""
    video_cfg = project.config.video
    timeline_rate = resolved.timeline_rate
    analysis = resolved.analysis
    shots_by_id = {s.id: s for s in manifest.shots}

    clips: list[TimelineClip] = []
    overlays: list[TimelineOverlay] = []
    cursor_frames = 0
    fps_f = float(timeline_rate)

    for idx, plan in enumerate(resolved.plans):
        shot = shots_by_id.get(plan.source_shot_id or plan.shot_id)
        start_s = round(float(Fraction(cursor_frames, 1) / timeline_rate), 4)
        end_frames = cursor_frames + plan.frames
        end_s = round(float(Fraction(end_frames, 1) / timeline_rate), 4)
        if end_s <= start_s:
            end_s = round(start_s + max(1.0 / max(fps_f, 1.0), 0.001), 4)

        trans_in: TimelineTransition | None = None
        if idx > 0:
            ov_frames, pair_name = resolved.overlaps[idx - 1]
            if ov_frames > 0:
                trans_in = TimelineTransition(
                    kind=pair_name or video_cfg.transition or "blend",
                    duration_seconds=round(float(Fraction(ov_frames, 1) / timeline_rate), 4),
                    overlap_frames=ov_frames,
                )

        raw_surface = getattr(shot, "composited_surface", None) if shot is not None else None
        surface: CompositedSurfaceKind | None = (
            raw_surface if raw_surface in ("screen", "mirror", "sign") else None
        )
        clips.append(
            TimelineClip(
                shot_id=plan.shot_id,
                source_shot_id=plan.source_shot_id,
                index=idx,
                start=start_s,
                end=end_s,
                frames=plan.frames,
                source_path=_to_project_relative(project.root, plan.source),
                is_video=plan.is_video,
                in_point_seconds=round(max(0.0, plan.head_handle + plan.sync_delay), 4),
                sync_delay_seconds=round(plan.sync_delay, 4),
                drop_first_frame=plan.drop_first_frame,
                tail_handle_seconds=round(max(0.0, plan.tail_handle), 4),
                continuity=plan.continuity,
                shot_type=shot.type if shot is not None else ShotType.PERFORMANCE,
                framing=shot.framing if shot is not None else Framing.MEDIUM,
                section=shot.section if shot is not None else None,
                setting=shot.setting if shot is not None else "",
                intensity=round(max(0.0, min(1.0, float(shot.intensity))), 3)
                if shot is not None
                else 0.5,
                lyrics=shot.lyrics if shot is not None else "",
                composited_surface=surface,
                transition_in=trans_in,
            )
        )
        if surface is not None:
            overlays.append(
                TimelineOverlay(
                    id=f"surface_{plan.shot_id}",
                    kind="composited_surface",
                    start=start_s,
                    end=end_s,
                    shot_id=plan.shot_id,
                    surface=surface,
                )
            )
        cursor_frames = end_frames

    valid_bpm = (
        round(float(analysis.tempo_bpm), 3)
        if analysis is not None and math.isfinite(analysis.tempo_bpm) and analysis.tempo_bpm > 0.0
        else None
    )
    finite_ts = lambda seq: [  # noqa: E731
        round(float(v), 4) for v in seq if math.isfinite(float(v)) and float(v) >= 0.0
    ]
    audio = TimelineAudioTrack(
        mix_path=_project_relative_input(project, project.config.inputs.mix, "mix"),
        vocals_path=(
            _project_relative_input(project, project.config.inputs.vocals, "vocals")
            if project.config.inputs.vocals
            else None
        ),
        tempo_bpm=valid_bpm,
        beats=finite_ts(analysis.beats) if analysis is not None else [],
        bars=finite_ts(analysis.bars) if analysis is not None else [],
    )
    look = TimelineLook(
        color_grade=video_cfg.color_grade,
        film_grain=float(video_cfg.film_grain),
        paper_grain=float(video_cfg.paper_grain_strength),
        letterbox_aspect=video_cfg.letterbox_aspect,
        live_action_color_match=bool(video_cfg.live_action_color_match),
    )
    fps_rat_str = ffmpeg_fps_expr(timeline_rate) if timeline_rate.denominator != 1 else None
    return Timeline(
        title=manifest.title,
        width=resolved.width,
        height=resolved.height,
        fps=manifest.fps,
        fps_rational=fps_rat_str,
        duration=round(float(Fraction(cursor_frames, 1) / timeline_rate), 4),
        total_frames=cursor_frames,
        look=look,
        audio=audio,
        clips=clips,
        overlays=overlays,
    )


def build_timeline(
    project: Project,
    manifest: Manifest,
    analysis: Analysis | None = None,
    *,
    force: bool = False,
    draft: bool = False,
    width: int | None = None,
    height: int | None = None,
) -> Timeline:
    """Build a frame-exact declarative :class:`Timeline` matching ``mvd assemble``."""
    from mvdirector import assemble as assemble_mod

    resolved = assemble_mod.resolve_assembly_plan(
        project,
        manifest,
        force=force,
        draft=draft,
        width=width,
        height=height,
        analysis=analysis,
        require_mix=False,
    )
    return build_timeline_from_plan(project, manifest, resolved)


def timeline_sidecar_path(video_output: Path) -> Path:
    """Return the default ``<output>.timeline.json`` sidecar path for an assembled video."""
    return video_output.with_suffix(".timeline.json")


def write_timeline(
    timeline: Timeline,
    output_path: Path,
    *,
    project_root: Path | None = None,
) -> Path:
    """Write ``timeline`` atomically as formatted JSON, enforcing ``project_root`` confinement."""
    try:
        target = output_path.resolve()
    except (OSError, RuntimeError) as exc:
        raise ConfigError(f"Invalid timeline output path {output_path!r}: {exc}") from exc
    if project_root is not None:
        try:
            root = project_root.resolve()
        except (OSError, RuntimeError) as exc:
            raise ConfigError(f"Invalid project root {project_root!r}: {exc}") from exc
        if target == root or not target.is_relative_to(root):
            raise ConfigError(
                f"Timeline output path {output_path!r} must stay inside project root {root}."
            )
    if target.is_dir():
        raise ConfigError(f"Timeline output path {output_path!r} must be a file, not a directory.")
    payload = json.dumps(timeline.model_dump(mode="json"), indent=2) + "\n"
    try:
        atomic_write(target, payload)
    except OSError as exc:
        raise MVDError(f"Could not write timeline file {target}: {exc}") from exc
    return target
