# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Framework-independent, versioned declarative timeline schema and exporter.

Emits ``timeline.json`` between video generation and final post-production so both FFmpeg and any
external motion-graphics, overlay, or studio compositor can consume exact clip trim points,
rational frame counts, transitions, look-dev settings, beat markers, and reserved blank
compositing surfaces without re-parsing ``manifest.json`` or duplicating assembly timing math.
"""

from __future__ import annotations

import json
import os
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationInfo, field_validator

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
from mvdirector.timebase import ffmpeg_fps_expr

TIMELINE_SCHEMA_VERSION = 1

CompositedSurfaceKind = Literal["screen", "mirror", "sign"]
OverlayKind = Literal["title", "lyric_callout", "hud", "composited_surface", "atmosphere", "custom"]


def _reject_bool_num(value: Any, info: ValidationInfo) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{info.field_name} must be a number, not a boolean.")
    return value


class TimelineTransition(StrictModel):
    """Transition joining the preceding clip into this clip."""

    kind: str = Field(min_length=1, description="Transition kind (e.g. 'blend', 'whip', 'flash').")
    duration_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    overlap_frames: int = Field(default=0, ge=0)

    @field_validator("duration_seconds", "overlap_frames", mode="before")
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_num(value, info)


class TimelineOverlay(StrictModel):
    """Declarative overlay, motion-graphic, or reserved compositing surface time window."""

    id: str
    kind: OverlayKind
    start: float = Field(ge=0.0, allow_inf_nan=False)
    end: float = Field(ge=0.0, allow_inf_nan=False)
    shot_id: str | None = None
    surface: CompositedSurfaceKind | None = None
    text: str = ""
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_safe_id(value, "overlay id")

    @field_validator("start", "end", mode="before")
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_num(value, info)


class TimelineClip(StrictModel):
    """One frame-exact clip placement on the assembled timeline."""

    shot_id: str
    source_shot_id: str | None = None
    index: int = Field(ge=0)
    start: float = Field(ge=0.0, allow_inf_nan=False)
    end: float = Field(gt=0.0, allow_inf_nan=False)
    frames: int = Field(ge=1)
    source_path: str | None = Field(
        default=None,
        description="Project-relative POSIX path to the source video clip or still image.",
    )
    is_video: bool = True
    in_point_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    sync_delay_seconds: float = Field(default=0.0, allow_inf_nan=False)
    drop_first_frame: bool = False
    tail_handle_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    continuity: ContinuityMode = ContinuityMode.CUT
    shot_type: ShotType = ShotType.PERFORMANCE
    framing: Framing = Framing.MEDIUM
    section: str | None = None
    setting: str = ""
    intensity: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    lyrics: str = ""
    composited_surface: CompositedSurfaceKind | None = None
    transition_in: TimelineTransition | None = None

    @field_validator("shot_id")
    @classmethod
    def _check_shot_id(cls, value: str) -> str:
        return validate_safe_id(value, "shot id")

    @field_validator(
        "index",
        "start",
        "end",
        "frames",
        "in_point_seconds",
        "sync_delay_seconds",
        "tail_handle_seconds",
        "intensity",
        mode="before",
    )
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_num(value, info)


class TimelineLook(StrictModel):
    """Project-wide color, grain, and aspect finishing settings."""

    color_grade: str = "none"
    film_grain: float = Field(default=0.0, ge=0.0, le=25.0, allow_inf_nan=False)
    paper_grain: float = Field(default=0.0, ge=0.0, le=25.0, allow_inf_nan=False)
    letterbox_aspect: str = "none"
    live_action_color_match: bool = True

    @field_validator("film_grain", "paper_grain", mode="before")
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_num(value, info)


class TimelineAudioTrack(StrictModel):
    """Soundtrack metadata and musical grid shared with downstream post-production tools."""

    mix_path: str
    vocals_path: str | None = None
    tempo_bpm: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    beats: list[float] = Field(default_factory=list)
    bars: list[float] = Field(default_factory=list)

    @field_validator("tempo_bpm", mode="before")
    @classmethod
    def _no_bool_bpm(cls, value: Any, info: ValidationInfo) -> Any:
        if value is None:
            return None
        return _reject_bool_num(value, info)


class Timeline(StrictModel):
    """Versioned declarative timeline emitted between video generation and post-production."""

    schema_version: int = Field(default=TIMELINE_SCHEMA_VERSION, ge=1)
    title: str
    width: int = Field(ge=64)
    height: int = Field(ge=64)
    fps: int = Field(ge=1)
    fps_rational: str | None = None
    duration: float = Field(ge=0.0, allow_inf_nan=False)
    total_frames: int = Field(ge=0)
    look: TimelineLook = Field(default_factory=TimelineLook)
    audio: TimelineAudioTrack
    clips: list[TimelineClip] = Field(default_factory=list)
    overlays: list[TimelineOverlay] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, value: int) -> int:
        if value != TIMELINE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported timeline schema_version {value} (expected {TIMELINE_SCHEMA_VERSION})."
            )
        return value

    @field_validator(
        "schema_version", "width", "height", "fps", "duration", "total_frames", mode="before"
    )
    @classmethod
    def _no_bool(cls, value: Any, info: ValidationInfo) -> Any:
        return _reject_bool_num(value, info)


def _to_project_relative(project_root: Path, candidate: Path | None) -> str | None:
    if candidate is None:
        return None
    root = project_root.resolve()
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if not resolved.is_relative_to(root):
        return None
    return resolved.relative_to(root).as_posix()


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
    from mvdirector.audio import genre as genre_mod

    video_cfg = project.config.video
    timeline_rate = assemble_mod.effective_frame_rate(manifest, video_cfg)
    plans = assemble_mod.plan_clips(project, manifest, force=force, draft=draft)
    if (
        not draft
        and video_cfg.assembly_intercut
        and analysis is not None
        and len(plans) == len(manifest.shots)
    ):
        plans = assemble_mod.intercut_plans(
            plans,
            manifest,
            analysis,
            min_intensity=video_cfg.assembly_intercut_min_intensity,
            anticipation_frames=video_cfg.assembly_intercut_anticipation_frames,
            fps_rate=timeline_rate,
        )

    out_w, out_h = assemble_mod._resolve_output_size(
        project, draft=draft, width=width, height=height, plans=plans
    )
    assembly_tempo = (
        float(analysis.tempo_bpm) if analysis is not None and analysis.tempo_bpm > 0.0 else None
    )
    assembly_genre = (
        genre_mod.resolve_genre_name(analysis, project.config.music.genre)
        if analysis is not None or project.config.music.genre != "auto"
        else None
    )
    overlap_pairs = assemble_mod._compute_xfade_overlaps(
        plans,
        video_cfg,
        timeline_rate,
        assembly_tempo=assembly_tempo,
        assembly_genre=assembly_genre,
    )
    shots_by_id = {s.id: s for s in manifest.shots}

    clips: list[TimelineClip] = []
    overlays: list[TimelineOverlay] = []
    cursor_frames = 0
    fps_f = float(timeline_rate)

    for idx, plan in enumerate(plans):
        src_key = plan.source_shot_id or plan.shot_id
        shot = shots_by_id.get(src_key)
        start_s = round(float(Fraction(cursor_frames, 1) / timeline_rate), 4)
        end_frames = cursor_frames + plan.frames
        end_s = round(float(Fraction(end_frames, 1) / timeline_rate), 4)
        if end_s <= start_s:
            end_s = round(start_s + max(1.0 / max(fps_f, 1.0), 0.001), 4)

        trans_in: TimelineTransition | None = None
        if idx > 0:
            ov_frames, pair_name = overlap_pairs[idx - 1]
            if ov_frames > 0:
                t_kind = pair_name or video_cfg.transition or "blend"
                trans_in = TimelineTransition(
                    kind=t_kind,
                    duration_seconds=round(float(Fraction(ov_frames, 1) / timeline_rate), 4),
                    overlap_frames=ov_frames,
                )

        surface = shot.composited_surface if shot is not None else None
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

    total_frames = cursor_frames
    duration = round(float(Fraction(total_frames, 1) / timeline_rate), 4)
    mix_rel = project.config.inputs.mix
    vocals_rel = project.config.inputs.vocals
    audio = TimelineAudioTrack(
        mix_path=mix_rel,
        vocals_path=vocals_rel,
        tempo_bpm=round(float(analysis.tempo_bpm), 3) if analysis is not None else None,
        beats=[round(float(b), 4) for b in analysis.beats] if analysis is not None else [],
        bars=[round(float(b), 4) for b in analysis.bars] if analysis is not None else [],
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
        width=out_w,
        height=out_h,
        fps=manifest.fps,
        fps_rational=fps_rat_str,
        duration=duration,
        total_frames=total_frames,
        look=look,
        audio=audio,
        clips=clips,
        overlays=overlays,
    )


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
    target = output_path.resolve()
    if project_root is not None:
        root = project_root.resolve()
        if not target.is_relative_to(root):
            raise ConfigError(
                f"Timeline output path {output_path!r} must stay inside project root {root}."
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(timeline.model_dump(mode="json"), indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".timeline_", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        tmp_path.replace(target)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        raise MVDError(f"Could not write timeline file {target}: {exc}") from exc
    return target
