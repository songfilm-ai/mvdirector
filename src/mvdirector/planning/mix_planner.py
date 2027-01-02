# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Mix Mode planner: 1 distinct visual environment per chapter + 2-3 loopable shots.

Bypasses character sheets, lip-sync, and multi-shot narrative storyboarding so 30-to-90+ minute
mixes require only a small pool of reusable loop clips (or hero stills) per track segment.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mvdirector.audio.cues import format_cues_summary
from mvdirector.audio.tracklist import resolve_chapters
from mvdirector.config import MixVisualPacing, ProjectConfig
from mvdirector.errors import LLMError, LLMUnavailableError
from mvdirector.llm import LLMClient, text_block
from mvdirector.models import (
    APPROVAL_SCHEMA_VERSION,
    Analysis,
    AnalyzedChapter,
    AssetKind,
    AssetState,
    AudioSlice,
    CameraAnglePreset,
    CameraMove,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MixChapter,
    MouthStateMode,
    ProjectMode,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    normalize_exclusions,
    validate_safe_id,
)
from mvdirector.planning import prompts
from mvdirector.planning.segmenter import frames_for

log = logging.getLogger(__name__)

_DEFAULT_NEGATIVE = (
    "people, human figures, faces, singers, text, subtitles, watermark, logo, "
    "blurry, deformed geometry, strobe flicker, abrupt cut"
)

# Deliberately not "cinematic": movie-trailer phrasing primes distilled (cfg 1) video models to
# fade in hallucinated opening credits and title cards.
_DEFAULT_STYLE = "Atmospheric ambient visual environments"

_VARIANT_FRAMINGS: tuple[Framing, ...] = (
    Framing.WIDE,
    Framing.MEDIUM,
    Framing.MEDIUM_CLOSE,
    Framing.WIDE,
    Framing.MEDIUM,
    Framing.MEDIUM_CLOSE,
)

_VARIANT_ANGLES: tuple[str, ...] = (
    "Sweeping wide architectural establishing composition in open space",
    "Mid-scale atmospheric composition emphasizing depth, surfaces, and shifting light",
    "Tighter textural detail composition with shallow depth of field and drifting particles",
    "Elevated symmetrical vista across the uninhabited environment",
    "Low-horizon perspective framing reflections and volumetric beams",
    "Layered foreground-to-background vista with gentle parallax depth",
)

# Framing-aligned in-frame environmental motion cues (camera motion belongs to typed CameraMove).
_VARIANT_MOTION_CUES: tuple[str, ...] = (
    "Broad atmospheric depth, mist, and distant light shift across the wide uninhabited vista",
    "Mid-scale surface reflections, shadows, and ambient haze glide across the uninhabited space",
    "Fine foreground textures, soft light glints, and drifting particles breathe in shallow focus",
    "Elevated light planes and atmospheric layers flow across the symmetrical uninhabited expanse",
    "Low-horizon reflections and volumetric beams ripple across the uninhabited surfaces",
    "Layered foreground-to-background haze and ambient light drift with gentle depth",
)

_THEME_ARCHETYPES: tuple[tuple[str, str, str], ...] = (
    (
        "Flooded brutalist concrete cistern with mirror-still dark water and monumental arches",
        "deep cyan, slate blue, and cold silver highlights",
        "volumetric overhead shafts piercing drifting mist",
    ),
    (
        "Wind-carved red sandstone canyon framing a monolithic mirror obelisk at dusk",
        "burnt amber, terracotta, copper, and deep indigo twilight",
        "low golden-hour rim light with warm atmospheric haze",
    ),
    (
        "Rain-slicked neon atrium of glass walkways and suspended botanical terrariums at night",
        "magenta, electric violet, emerald foliage, and wet obsidian reflections",
        "soft diffused neon glow reflecting across wet glass and mist",
    ),
    (
        "High-altitude alpine observatory deck above a sea of moonlit clouds and aurora ribbons",
        "glacial teal, emerald aurora, crisp moonlight white, and midnight navy",
        "cool celestial glow with slow-shifting aurora reflections on brushed metal",
    ),
    (
        "Subterranean volcanic basalt gallery lit by channels of slow-moving molten glass",
        "obsidian black, molten crimson, ember orange, and smoke gray",
        "warm under-lit magma glow contrasting against cool matte stone",
    ),
    (
        "Sun-bleached salt flat horizon with kinetic brass rings rotating in shallow water",
        "ivory white, champagne gold, pastel sky blue, and soft rose",
        "crisp high-key horizon sunlight with crisp mirror reflections",
    ),
    (
        "Ancient moss-covered cedar courtyard shrouded in bamboo mist and floating paper lanterns",
        "forest jade, warm lantern amber, charcoal wood, and silver fog",
        "warm practical lantern pools diffusing into cool twilight rain mist",
    ),
    (
        "Industrial laser cathedral inside a vast turbine hall with geometric light planes",
        "cobalt blue, tungsten white, gunmetal gray, and ruby laser accents",
        "structured volumetric light curtains sweeping slowly through haze",
    ),
    (
        "Bioluminescent deep-ocean kelp cavern with translucent drifting light spores",
        "abyssal ultramarine, bioluminescent turquoise, coral violet, and seafoam",
        "caustic underwater light ripples and soft internal luminescence",
    ),
    (
        "Minimalist concrete desert pavilion overlooking rolling silver sand dunes under starlight",
        "warm sand, pewter silver, travertine cream, and deep violet night sky",
        "recessed architectural warm strip lighting meeting cool starlight",
    ),
    (
        "Art-deco glass conservatory filled with giant crystalline prisms and tropical ferns",
        "emerald green, prismatic gold, sapphire refraction, and warm bronze",
        "refracted sunbeams casting slow rainbow caustics through humid air",
    ),
    (
        "Cybernetic server canyon of towering matte-black monoliths with pulsing fiber-optic seams",
        "matte carbon, ice cyan, warm amber telemetry, and deep shadow",
        "rhythmic traveling light filaments reflecting off polished dark floor",
    ),
)


class _ChapterThemeReply(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    environment: str
    palette: str = ""
    lighting: str = ""
    motion_style: str = ""
    clip_prompts: list[str] = Field(default_factory=list)
    clip_motion_prompts: list[str] = Field(default_factory=list)
    clip_camera_moves: list[CameraMove | None] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_safe_id(value, "chapter id")

    @field_validator("clip_motion_prompts", mode="before")
    @classmethod
    def _coerce_clip_motions(cls, value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        return [raw.strip() if isinstance(raw, str) else "" for raw in value]

    @field_validator("clip_camera_moves", mode="before")
    @classmethod
    def _coerce_camera_moves(cls, value: object) -> list[CameraMove | None]:
        if not isinstance(value, list):
            return []
        valid = {move.value: move for move in CameraMove}
        coerced: list[CameraMove | None] = []
        for raw in value:
            if isinstance(raw, CameraMove):
                coerced.append(raw)
            elif isinstance(raw, str):
                norm = raw.strip().lower().replace("-", "_").replace(" ", "_")
                coerced.append(valid.get(norm))
            else:
                coerced.append(None)
        return coerced


class _MixThemesBatchReply(BaseModel):
    model_config = ConfigDict(extra="ignore")

    style: str = ""
    negative_prompt: str = ""
    chapters: list[_ChapterThemeReply] = Field(default_factory=list)


def quantize_loop_clip_seconds(
    bpm: float,
    beats_per_bar: int,
    target_clip_seconds: float,
    xfade_seconds: float,
    max_clip_seconds: float,
) -> float:
    """Pick a clip duration ``stride + xfade_seconds`` aligned to whole bars when possible."""
    upper = max(4.0, max_clip_seconds)
    lower = min(4.0, upper)
    min_stride = max(1.5, xfade_seconds * 1.25)
    target_stride = max(min_stride, target_clip_seconds - xfade_seconds)

    if bpm > 0.0:
        beat_sec = 60.0 / bpm
        bar_sec = beat_sec * max(1, beats_per_bar)
        bar_candidates = [
            n * bar_sec
            for n in range(1, 17)
            if min_stride <= n * bar_sec and lower <= (n * bar_sec + xfade_seconds) <= upper
        ]
        if bar_candidates:
            best_stride = min(bar_candidates, key=lambda s: abs(s - target_stride))
            return round(best_stride + xfade_seconds, 3)

        beat_candidates = [
            n * beat_sec
            for n in range(2, 33)
            if min_stride <= n * beat_sec and lower <= (n * beat_sec + xfade_seconds) <= upper
        ]
        if beat_candidates:
            best_stride = min(beat_candidates, key=lambda s: abs(s - target_stride))
            return round(best_stride + xfade_seconds, 3)

    return round(min(upper, max(lower, target_clip_seconds)), 3)


_LIVING_SCENE_ANGLE = "Balanced wide architectural establishing composition in open space"

_ACT_VANTAGES: tuple[str, ...] = (
    "from the main central gallery",
    "along a cantilevered side overlook",
    "from a recessed lower terrace",
    "across an outer reflective colonnade",
    "from an upper perimeter walkway",
)

_LIVING_SCENE_CAMERA_TRAVEL_RE = re.compile(
    r"\b(?:forward\s+drift|camera\s+(?:drift|travel|move|motion|glides?|sweeps?)|"
    r"push(?:ing|es)?\s+in|pull(?:ing|s)?\s+back|pan(?:ning|s)?|tilt(?:ing|s)?|"
    r"dolly(?:ing)?|orbit(?:ing|s)?|tracking\s+shot|crane\s+(?:rise|drop|sweep|up|down)|"
    r"fly[- ]?through|glid(?:ing|es?)\s+(?:forward|through)|handheld)\b",
    re.IGNORECASE,
)

_DEFAULT_LIVING_SCENE_MOTION = (
    "Subtle continuous environmental motion: rippling reflections, drifting light, "
    "and gentle atmospheric particles across the uninhabited space."
)


def compute_visual_act_groups(num_chapters: int) -> list[list[int]]:
    """Partition ``num_chapters`` into balanced contiguous visual acts.

    Mixes with ``<= 5`` tracks keep 1 chapter per act so short sets retain exact per-track
    isolation. Longer sets (``>= 6`` tracks) group into contiguous acts of roughly 3-5 tracks
    (e.g. 17 tracks -> 4 acts of ``[4, 4, 4, 5]`` = 12-15 clips per act at 3 clips/track).
    """
    if num_chapters <= 0:
        return []
    if num_chapters <= 5:
        return [[i] for i in range(num_chapters)]
    act_count = max(2, round(num_chapters / 4))
    base, rem = divmod(num_chapters, act_count)
    groups: list[list[int]] = []
    cursor = 0
    for act_idx in range(act_count):
        # Put slightly larger remainder acts at the end so opening acts stay crisp.
        size = base + (1 if act_idx >= act_count - rem else 0)
        groups.append(list(range(cursor, cursor + size)))
        cursor += size
    return groups


def _motion_for_energy(
    energy: float, custom: str = "", *, visual_pacing: MixVisualPacing = "per_track"
) -> str:
    if visual_pacing == "living_scene":
        raw = custom.strip().rstrip(".")
        if raw:
            from mvdirector.planning.prompt_repair import _strip_motion_trespass

            cleaned = _strip_motion_trespass(raw).strip(" ,;.")
            if cleaned and not _LIVING_SCENE_CAMERA_TRAVEL_RE.search(cleaned):
                return f"{cleaned}. Seamless continuous ambient motion, uninhabited space."
        return _DEFAULT_LIVING_SCENE_MOTION
    if custom.strip():
        base = custom.strip().rstrip(".")
        return f"{base}. Smooth continuous ambient motion, uninhabited space."
    if energy >= 0.72:
        return (
            "Volumetric light beams, reflections, and atmospheric particles flow briskly and "
            "continuously through the uninhabited space."
        )
    if energy >= 0.42:
        return (
            "Light, mist, and surface reflections shift smoothly and continuously across "
            "the uninhabited environment."
        )
    return (
        "Soft mist, ambient light, and subtle reflections breathe calmly across the "
        "uninhabited scene."
    )


def _energy_pace_phrase(energy: float) -> str:
    if energy >= 0.72:
        return "briskly and continuously"
    if energy >= 0.42:
        return "smoothly and continuously"
    return "calmly and evenly"


def _normalize_clip_motion(raw: str) -> str:
    cleaned = " ".join(raw.split()).strip().rstrip(".")
    return f"{cleaned}." if cleaned else ""


def _clip_motion_for_slot(v_idx: int, energy: float, chapter_motion: str = "") -> str:
    """Build a distinct, framing-aligned per-clip motion description."""
    cue = _VARIANT_MOTION_CUES[v_idx % len(_VARIANT_MOTION_CUES)]
    base = " ".join(chapter_motion.split()).strip().rstrip(".")
    if base:
        return f"{base}. {cue}."
    return f"{cue}, moving {_energy_pace_phrase(energy)}."


def _default_camera_move_for_slot(v_idx: int, framing: Framing, energy: float) -> CameraMove:
    """Pick a framing- and energy-aligned fallback ``CameraMove`` when LLM omits one."""
    slot = v_idx % len(_VARIANT_FRAMINGS)
    if framing in (Framing.MEDIUM_CLOSE, Framing.CLOSE_UP):
        return CameraMove.SLOW_PULL_BACK if slot == 5 and energy >= 0.72 else CameraMove.STATIC
    if framing is Framing.WIDE:
        if slot == 3:
            return CameraMove.ORBIT if energy >= 0.72 else CameraMove.SLOW_PULL_BACK
        return CameraMove.TRACK_LATERAL if energy >= 0.72 else CameraMove.SLOW_PUSH_IN
    if slot == 4:
        return CameraMove.PAN_LEFT if energy >= 0.72 else CameraMove.TILT_UP
    return CameraMove.SLOW_PULL_BACK if energy >= 0.72 else CameraMove.PAN_RIGHT


def _summarize_chapter_field(
    values: Sequence[str], *, max_items: int = 4, max_chars: int = 240
) -> str:
    """Build a concise, deduplicated VisualBible summary across chapter palettes or lighting."""
    unique: list[str] = []
    seen: set[str] = set()
    for raw in values:
        cleaned = " ".join(raw.split()).strip(" .;,")
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(cleaned)
    if not unique:
        return ""
    head = unique[:max_items]
    remaining = len(unique) - len(head)
    summary = "; ".join(head)
    if remaining > 0:
        summary = f"{summary} (+{remaining} more chapter variations)"
    if len(summary) > max_chars:
        trimmed = summary[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" .;,")
        summary = f"{trimmed}..."
    return summary


def _fallback_theme(
    chapter: AnalyzedChapter,
    clips_per_segment: int,
    *,
    visual_pacing: MixVisualPacing = "per_track",
    act_index: int | None = None,
    act_member_pos: int = 0,
) -> _ChapterThemeReply:
    archetype_idx = act_index if act_index is not None else chapter.index
    arch_env, arch_palette, arch_light = _THEME_ARCHETYPES[archetype_idx % len(_THEME_ARCHETYPES)]
    tags = [*chapter.mood_tags, *chapter.genre_tags]
    tag_clause = f" ({', '.join(tags[:4])} atmosphere)" if tags else ""
    env = (chapter.theme_prompt or f"{arch_env}{tag_clause}").strip()
    motion = _motion_for_energy(chapter.energy, visual_pacing=visual_pacing)

    vantage = (
        f" {_ACT_VANTAGES[act_member_pos % len(_ACT_VANTAGES)]}"
        if act_index is not None and not chapter.theme_prompt
        else ""
    )
    angle_offset = act_member_pos * clips_per_segment if act_index is not None else 0
    variants: list[str] = list(chapter.clip_prompts[:clips_per_segment])
    while len(variants) < clips_per_segment:
        v_idx = len(variants)
        angle = (
            _LIVING_SCENE_ANGLE
            if visual_pacing == "living_scene"
            else _VARIANT_ANGLES[(angle_offset + v_idx) % len(_VARIANT_ANGLES)]
        )
        variants.append(f"{angle} of {env.rstrip('.')}{vantage}. Completely uninhabited space.")
    if visual_pacing == "living_scene":
        clip_motions = [motion for _ in range(clips_per_segment)]
        clip_moves: list[CameraMove | None] = [CameraMove.STATIC for _ in range(clips_per_segment)]
    else:
        clip_motions = [
            _clip_motion_for_slot(angle_offset + i, chapter.energy)
            for i in range(clips_per_segment)
        ]
        clip_moves = [
            _default_camera_move_for_slot(
                angle_offset + i,
                _VARIANT_FRAMINGS[(angle_offset + i) % len(_VARIANT_FRAMINGS)],
                chapter.energy,
            )
            for i in range(clips_per_segment)
        ]
    return _ChapterThemeReply(
        id=chapter.id,
        environment=env,
        palette=arch_palette,
        lighting=arch_light,
        motion_style=motion,
        clip_prompts=variants,
        clip_motion_prompts=clip_motions,
        clip_camera_moves=clip_moves,
    )


def _ensure_analyzed_chapters(config: ProjectConfig, analysis: Analysis) -> list[AnalyzedChapter]:
    if analysis.chapters:
        return list(analysis.chapters)
    resolved = resolve_chapters(
        None,
        analysis.duration,
        default_segment_seconds=config.mix.default_segment_seconds,
        snap_candidates=analysis.bars,
    )
    bpm = analysis.tempo_bpm if analysis.tempo_bpm > 0 else 120.0
    synthesized: list[AnalyzedChapter] = []
    for item in resolved:
        near_bars = [b for b in analysis.bars if item.start <= b < item.end]
        downbeat = near_bars[0] if near_bars else item.start
        synthesized.append(
            AnalyzedChapter(
                id=item.id,
                index=item.index,
                start=item.start,
                end=item.end,
                title=item.title,
                artist=item.artist,
                bpm=bpm,
                downbeat_offset=downbeat,
                energy=0.5,
            )
        )
    return synthesized


def _format_lyric_excerpt(lyrics: str | None, max_chars: int = 280) -> str:
    """Collapse whitespace and control chars before truncating a chapter lyric excerpt."""
    if not lyrics:
        return ""
    cleaned = " ".join("".join(ch if ch.isprintable() else " " for ch in lyrics).split())
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip() + "..."


def _request_llm_themes(
    chapters: list[AnalyzedChapter],
    style_text: str,
    clips_per_segment: int,
    batch_size: int,
    llm: LLMClient,
    *,
    exclusions: Sequence[str] = (),
    visual_pacing: MixVisualPacing = "per_track",
    act_groups: Sequence[Sequence[int]] = (),
) -> tuple[str, str, dict[str, _ChapterThemeReply]]:
    by_id: dict[str, _ChapterThemeReply] = {}
    chosen_style = ""
    chosen_neg = ""
    brief = style_text.strip() or _DEFAULT_STYLE
    multi_track_acts = visual_pacing == "visual_acts" and 0 < len(act_groups) < len(chapters)
    act_by_chapter_idx: dict[int, int] = {}
    act_by_chapter_id: dict[str, int] = {}
    act_member_pos_by_idx: dict[int, int] = {}
    if multi_track_acts:
        for act_idx, members in enumerate(act_groups):
            for member_pos, ch_idx in enumerate(members):
                act_by_chapter_idx[ch_idx] = act_idx
                act_by_chapter_id[chapters[ch_idx].id] = act_idx
                act_member_pos_by_idx[ch_idx] = member_pos

    def _slot_framings(framing_offset: int) -> str:
        return ", ".join(
            f"clip {i + 1}={_VARIANT_FRAMINGS[(framing_offset + i) % len(_VARIANT_FRAMINGS)].value}"
            for i in range(clips_per_segment)
        )

    slot_framings = _slot_framings(0)

    for offset in range(0, len(chapters), batch_size):
        batch = chapters[offset : offset + batch_size]
        prev_notes = [
            f"- {cid}"
            + (
                f" (Act {act_by_chapter_id[cid] + 1}/{len(act_groups)})"
                if cid in act_by_chapter_id
                else ""
            )
            + f": palette={reply.palette!r}, env={reply.environment[:80]!r}"
            for cid, reply in list(by_id.items())[-3:]
        ]
        if multi_track_acts and offset in act_by_chapter_idx:
            first_act = act_by_chapter_idx[offset]
            continuing = [
                f"- {cid} (Act {first_act + 1}/{len(act_groups)}): "
                f"palette={reply.palette!r}, env={reply.environment[:80]!r}"
                for cid, reply in by_id.items()
                if act_by_chapter_id.get(cid) == first_act
            ]
            if continuing and continuing[0] not in prev_notes:
                prev_notes = [continuing[0], *prev_notes]
        chapter_lines: list[str] = []
        for idx_in_batch, ch in enumerate(batch):
            global_idx = offset + idx_in_batch
            tags = ", ".join([*ch.genre_tags, *ch.mood_tags]) or "electronic / ambient"
            key_note = f" | key={ch.key}" if ch.key else ""
            cue_summary = format_cues_summary(ch.cues)
            cue_note = f" | cues={cue_summary}" if cue_summary else ""
            hint = f" | user_theme_hint={ch.theme_prompt!r}" if ch.theme_prompt else ""
            excerpt = _format_lyric_excerpt(ch.lyrics)
            lyric_note = f" | lyrics_excerpt={excerpt!r}" if excerpt else ""
            act_note = (
                f" | act=Act {act_by_chapter_idx[global_idx] + 1}/{len(act_groups)}"
                if global_idx in act_by_chapter_idx
                else ""
            )
            # Act members after the first shift their framing cycle (build_mix_manifest uses
            # act_member_pos * clips_per_segment + v_idx), so tell the LLM the real slot framings.
            ch_framings = _slot_framings(
                act_member_pos_by_idx.get(global_idx, 0) * clips_per_segment
            )
            framing_note = (
                f" | clip_framings=({ch_framings})" if ch_framings != slot_framings else ""
            )
            chapter_lines.append(
                f"- id={ch.id}{act_note} | time={ch.start:.0f}-{ch.end:.0f}s | "
                f"title={ch.title!r} | bpm={ch.bpm:.0f}{key_note} | "
                f"energy={ch.energy:.2f} | tags={tags}{cue_note}{hint}{lyric_note}{framing_note}"
            )
        prompt_parts = [
            f"GLOBAL STYLE BRIEF:\n{brief}",
            f"CLIPS PER CHAPTER: {clips_per_segment} ({slot_framings}; a chapter's "
            "clip_framings overrides these slot framings)",
            f"VISUAL PACING MODE: {visual_pacing}",
        ]
        if visual_pacing == "living_scene":
            prompt_parts.append(
                "PACING DIRECTIVE (LIVING SCENE): Generate 1 seamlessly loopable ambient scene "
                "per chapter with a strictly locked-off stationary camera (no pan, tilt, dolly, "
                "or forward camera travel). Use continuous cyclical environmental motion only "
                "(water ripples, drifting light beams, gentle haze/particles, pulsing practicals) "
                "so tail-over-head crossfade looping is invisible with zero mid-song cuts."
            )
        elif multi_track_acts:
            prompt_parts.append(
                f"PACING DIRECTIVE (VISUAL ACTS — {len(act_groups)} ACTS): Clips from all "
                "chapters sharing the same Act are pooled together into one ~1.5-2 min cycle. "
                "Give chapters in the same Act one cohesive overarching world, time-of-day, and "
                "lighting/color family while varying camera angles and scenic sub-locations so "
                "pooled clips cut together seamlessly; shift the world cleanly between Acts."
            )
        elif visual_pacing == "unified_pool":
            prompt_parts.append(
                "PACING DIRECTIVE (UNIFIED MIX POOL): Clips from all chapters are shuffled into "
                "one shared mix-wide visual pool. Keep every chapter visually harmonious under "
                "one overarching aesthetic and lighting family while varying subjects and angles."
            )
        if exclusions:
            prompt_parts.append(
                "GLOBAL EXCLUSIONS (NEVER SHOW):\n" + "\n".join(f"- {item}" for item in exclusions)
            )
        if prev_notes:
            prev_header = (
                "PREVIOUS CHAPTER LOOKS (continue the active Act's world/palette and vary angles; "
                "shift worlds cleanly between Acts — NEVER mention prior settings or objects in "
                "motion prompts):"
                if multi_track_acts
                else (
                    "PREVIOUS CHAPTER LOOKS (stay harmonious under the unified aesthetic while "
                    "varying compositions — NEVER mention prior settings or objects in motion "
                    "prompts):"
                    if visual_pacing == "unified_pool"
                    else (
                        "PREVIOUS CHAPTER LOOKS (differentiation reference only — NEVER mention "
                        "these prior settings or objects in motion prompts):"
                    )
                )
            )
            prompt_parts.append(prev_header + "\n" + "\n".join(prev_notes))
        prompt_parts.append("CHAPTERS TO DIRECT:\n" + "\n".join(chapter_lines))

        try:
            reply = llm.complete_json(
                system=prompts.MIX_THEMES_SYSTEM,
                content=[text_block("\n\n".join(prompt_parts))],
                schema=_MixThemesBatchReply,
            )
        except LLMUnavailableError as exc:
            log.warning(
                "Mix theme LLM unavailable at batch %d..%d (%s); using deterministic themes for "
                "remaining chapters.",
                offset + 1,
                offset + len(batch),
                exc,
            )
            break
        except LLMError as exc:
            log.warning(
                "Mix theme LLM batch %d..%d failed (%s); falling back to deterministic themes.",
                offset + 1,
                offset + len(batch),
                exc,
            )
            continue

        if reply.style.strip() and not chosen_style:
            chosen_style = reply.style.strip()
        if reply.negative_prompt.strip() and not chosen_neg:
            chosen_neg = reply.negative_prompt.strip()
        for item in reply.chapters:
            by_id[item.id] = item

    return chosen_style, chosen_neg, by_id


def _chapter_sample_starts(
    ch_in: AnalyzedChapter,
    clip_dur: float,
    clips_per_seg: int,
    total_duration: float,
) -> list[float]:
    """Pick ``clips_per_seg`` audio sample starts, anchoring to structural cues when available."""
    avail_span = max(0.0, ch_in.duration - clip_dur)
    lo = max(0.0, min(ch_in.start, max(0.0, total_duration - clip_dur)))
    hi = max(lo, min(max(0.0, total_duration - clip_dur), ch_in.start + avail_span))
    min_sep = max(1.0, clip_dur * 0.5)

    chosen: list[float] = []
    if ch_in.cues is not None:
        raw_landmarks = (
            ch_in.cues.main_peak,
            ch_in.cues.first_lift,
            ch_in.cues.second_peak,
            ch_in.cues.breakdown,
        )
        for mark in raw_landmarks:
            if len(chosen) >= clips_per_seg:
                break
            if mark is None or not (ch_in.start <= mark <= ch_in.end):
                continue
            cand = round(min(hi, max(lo, mark - clip_dur * 0.5)), 3)
            if all(abs(cand - prev) >= min_sep for prev in chosen):
                chosen.append(cand)

    uniform = [
        round(
            min(
                max(0.0, total_duration - clip_dur),
                ch_in.start
                + avail_span * ((i + 0.5) / clips_per_seg if clips_per_seg > 1 else 0.0),
            ),
            3,
        )
        for i in range(clips_per_seg)
    ]
    for cand in uniform:
        if len(chosen) >= clips_per_seg:
            break
        if all(abs(cand - prev) >= min_sep for prev in chosen):
            chosen.append(cand)
    for cand in uniform:
        if len(chosen) >= clips_per_seg:
            break
        if cand not in chosen:
            chosen.append(cand)
    for cand in uniform:
        if len(chosen) >= clips_per_seg:
            break
        chosen.append(cand)
    return sorted(chosen[:clips_per_seg])


def build_mix_manifest(
    config: ProjectConfig,
    analysis: Analysis,
    style_text: str,
    llm: LLMClient | None,
    *,
    exclusions: Sequence[str] | None = None,
) -> Manifest:
    """Create a ``ProjectMode.MIX`` manifest with 1 theme + ``clips_per_segment`` shots/chapter."""
    chapters_in = _ensure_analyzed_chapters(config, analysis)
    visual_pacing = config.mix.visual_pacing
    clips_per_seg = 1 if visual_pacing == "living_scene" else config.mix.clips_per_segment
    act_groups = (
        compute_visual_act_groups(len(chapters_in)) if visual_pacing == "visual_acts" else []
    )
    act_by_chapter_idx: dict[int, int] = {}
    act_member_pos_by_idx: dict[int, int] = {}
    if visual_pacing == "visual_acts" and 0 < len(act_groups) < len(chapters_in):
        for act_idx, members in enumerate(act_groups):
            for member_pos, ch_idx in enumerate(members):
                act_by_chapter_idx[ch_idx] = act_idx
                act_member_pos_by_idx[ch_idx] = member_pos
    clean_style = " ".join(style_text.split()) or _DEFAULT_STYLE
    merged_exclusions = normalize_exclusions(
        [
            *config.inputs.exclusions,
            *prompts.parse_exclusions_from_style(style_text),
            *(exclusions or ()),
        ]
    )

    llm_style = ""
    llm_neg = ""
    directed: dict[str, _ChapterThemeReply] = {}
    if llm is not None:
        llm_style, llm_neg, directed = _request_llm_themes(
            chapters_in,
            style_text,
            clips_per_seg,
            max(1, config.llm.shots_per_request),
            llm,
            exclusions=merged_exclusions,
            visual_pacing=visual_pacing,
            act_groups=act_groups,
        )
    else:
        log.info("LLM disabled: generating deterministic per-chapter themes for mix mode.")

    bible_settings: list[SetDesign] = []
    mix_chapters: list[MixChapter] = []
    shots: list[Shot] = []

    for ch_pos, ch_in in enumerate(chapters_in):
        ch_act_idx = act_by_chapter_idx.get(ch_pos)
        act_member_pos = act_member_pos_by_idx.get(ch_pos, 0)
        fallback = _fallback_theme(
            ch_in,
            clips_per_seg,
            visual_pacing=visual_pacing,
            act_index=ch_act_idx,
            act_member_pos=act_member_pos,
        )
        item = directed.get(ch_in.id)

        environment = (
            ch_in.theme_prompt
            or (item.environment.strip() if item and item.environment.strip() else "")
            or fallback.environment
        )
        palette = (
            item.palette.strip() if item and item.palette.strip() else ""
        ) or fallback.palette
        lighting = (
            item.lighting.strip() if item and item.lighting.strip() else ""
        ) or fallback.lighting
        raw_chapter_motion = item.motion_style.strip() if item and item.motion_style else ""
        first_clip_motion = (
            next((m.strip() for m in item.clip_motion_prompts if m.strip()), "") if item else ""
        )
        motion_style = _motion_for_energy(
            ch_in.energy,
            raw_chapter_motion or first_clip_motion,
            visual_pacing=visual_pacing,
        )

        # User-provided clip_prompts win first, then LLM variants, then deterministic angles.
        raw_variants: list[str] = list(ch_in.clip_prompts[:clips_per_seg])
        if item and len(raw_variants) < clips_per_seg:
            for cand in item.clip_prompts:
                if cand.strip() and len(raw_variants) < clips_per_seg:
                    raw_variants.append(cand.strip())
        while len(raw_variants) < clips_per_seg:
            raw_variants.append(fallback.clip_prompts[len(raw_variants)])

        clip_dur = quantize_loop_clip_seconds(
            ch_in.bpm,
            config.video.beats_per_bar,
            config.mix.clip_seconds,
            config.mix.xfade_seconds,
            config.video.max_clip_seconds,
        )
        clip_dur = round(min(clip_dur, analysis.duration), 3)
        num_frames = frames_for(
            clip_dur,
            config.video.fps,
            config.video.frame_multiple,
            config.video.frame_offset,
        )

        chapter_shot_ids: list[str] = []
        used_clip_motions: set[str] = set()
        sample_starts = _chapter_sample_starts(ch_in, clip_dur, clips_per_seg, analysis.duration)
        for v_idx, sample_start in enumerate(sample_starts):
            shot_id = f"{ch_in.id}_c{v_idx + 1:02d}"
            chapter_shot_ids.append(shot_id)
            sample_end = round(min(analysis.duration, sample_start + clip_dur), 3)
            framing_idx = (
                act_member_pos * clips_per_seg + v_idx if ch_act_idx is not None else v_idx
            )
            framing = _VARIANT_FRAMINGS[framing_idx % len(_VARIANT_FRAMINGS)]

            raw_clip_motion = (
                item.clip_motion_prompts[v_idx].strip()
                if item and v_idx < len(item.clip_motion_prompts)
                else ""
            )
            if visual_pacing == "living_scene":
                clip_motion = _motion_for_energy(
                    ch_in.energy,
                    raw_clip_motion or raw_chapter_motion,
                    visual_pacing="living_scene",
                )
                camera_move = CameraMove.STATIC
            else:
                if raw_clip_motion:
                    norm_motion = _normalize_clip_motion(raw_clip_motion)
                    clip_motion = (
                        _clip_motion_for_slot(framing_idx, ch_in.energy, norm_motion)
                        if norm_motion.casefold() in used_clip_motions
                        else norm_motion
                    )
                else:
                    clip_motion = _clip_motion_for_slot(
                        framing_idx, ch_in.energy, raw_chapter_motion
                    )
                llm_move = (
                    item.clip_camera_moves[v_idx]
                    if item and v_idx < len(item.clip_camera_moves)
                    else None
                )
                camera_move = (
                    llm_move
                    if llm_move is not None
                    else _default_camera_move_for_slot(framing_idx, framing, ch_in.energy)
                )
            used_clip_motions.add(clip_motion.casefold())

            shots.append(
                Shot(
                    id=shot_id,
                    index=len(shots),
                    start=sample_start,
                    end=sample_end,
                    type=ShotType.BROLL,
                    framing=framing,
                    section=ch_in.title,
                    chapter_id=ch_in.id,
                    setting=ch_in.id,
                    intensity=ch_in.energy,
                    still_prompt=raw_variants[v_idx],
                    motion_prompt=clip_motion,
                    spec=ShotSpec(
                        framing=framing,
                        camera_angle=CameraAnglePreset.EYE_LEVEL,
                        camera_move=camera_move,
                        face_visibility=FaceVisibilityMode.NONE,
                        mouth_state=MouthStateMode.NONE,
                        still_scene=raw_variants[v_idx],
                        motion_action=clip_motion,
                    ),
                    audio_slice=AudioSlice(
                        path=f"assets/audio_slices/{shot_id}.wav",
                        start=sample_start,
                        end=sample_end,
                        head_handle=0.0,
                    ),
                    num_frames=num_frames,
                    still=AssetState(
                        attempts_allowed=config.attempt_budget(sample_start, kind=AssetKind.STILL)
                    ),
                    video=AssetState(
                        attempts_allowed=config.attempt_budget(sample_start, kind=AssetKind.VIDEO)
                    ),
                )
            )

        bible_settings.append(
            SetDesign(
                name=ch_in.id,
                sections=[ch_in.title],
                description=environment,
                lighting=lighting,
                movement=motion_style,
            )
        )
        mix_chapters.append(
            MixChapter(
                id=ch_in.id,
                index=ch_in.index,
                start=ch_in.start,
                end=ch_in.end,
                title=ch_in.title,
                artist=ch_in.artist,
                bpm=ch_in.bpm,
                downbeat_offset=ch_in.downbeat_offset,
                energy=ch_in.energy,
                mood_tags=list(ch_in.mood_tags),
                genre_tags=list(ch_in.genre_tags),
                environment=environment,
                palette=palette,
                lighting=lighting,
                motion_style=motion_style,
                shot_ids=chapter_shot_ids,
            )
        )

    bible = prompts.sync_bible_exclusions(
        VisualBible(
            concept=(
                f"Long-form continuous visual mix across {len(mix_chapters)} "
                "distinct track chapters."
            ),
            style=llm_style or clean_style,
            palette=_summarize_chapter_field([ch.palette for ch in mix_chapters]),
            lighting=_summarize_chapter_field([ch.lighting for ch in mix_chapters]),
            negative_prompt=llm_neg or _DEFAULT_NEGATIVE,
            settings=bible_settings,
            rules=[
                "Uninhabited environments only; no performers, faces, or singing.",
                "Every clip uses continuous loop-friendly ambient motion with no cuts or text.",
            ],
            exclusions=merged_exclusions,
        )
    )
    log.info(
        "Planned mix manifest: %d chapter(s), %d reusable loop unit(s) (visual_source=%s).",
        len(mix_chapters),
        len(shots),
        config.mix.visual_source,
    )
    return Manifest(
        approval_schema_version=APPROVAL_SCHEMA_VERSION,
        mode=ProjectMode.MIX,
        title=config.title,
        duration=analysis.duration,
        fps=config.video.fps,
        fps_rational=config.video.fps_rational,
        visual_bible=bible,
        chapters=mix_chapters,
        shots=shots,
    )
