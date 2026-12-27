# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Section-level set, lighting and screen-direction continuity.

Shots are directed a few at a time, so consecutive shots inside one section can drift onto an
unrelated set, flip key-light color temperature (warm tungsten cut against cold moonlight) or
jump the 180-degree line on an exterior. Everything here reads typed fields only: the bible's
set-to-section map (``SetDesign.sections``), ``LightingPolarity`` color temperature and
``Shot.camera_side``. Flashback shots, user-owned overrides and sets declared for any section are
never overwritten.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mvdirector.models import (
    ColorTemperature,
    Manifest,
    SetDesign,
    Shot,
    color_temperatures_clash,
    section_listed,
    update_shot_spec,
)

if TYPE_CHECKING:
    from mvdirector.llm import LLMClient
    from mvdirector.planning.glitch_guard import GlitchFinding

_SIDES = ("left", "right")


@dataclass(frozen=True)
class SetRelockRecord:
    """One shot whose ``setting`` was moved onto its section's anchor set."""

    shot_id: str
    previous_setting: str
    anchor_setting: str
    section: str


@dataclass
class SectionLockStats:
    sets_relocked: int = 0
    lighting_overrides_dropped: int = 0
    camera_sides_relocked: int = 0
    shot_ids: list[str] = field(default_factory=list)
    relocked_sets: list[SetRelockRecord] = field(default_factory=list)

    @property
    def changed(self) -> int:
        return self.sets_relocked + self.lighting_overrides_dropped + self.camera_sides_relocked


@dataclass(frozen=True)
class SectionContinuityBreak:
    rule: str
    shot_id: str
    message: str


def _section_key(shot: Shot) -> str:
    raw = unicodedata.normalize("NFKC", shot.section or "").strip().casefold()
    return raw.split(":", 1)[0].strip()


def _set_for(manifest: Manifest, shot: Shot) -> SetDesign | None:
    return manifest.visual_bible.find_set(shot.setting) if shot.setting else None


def _shot_is_user_owned(shot: Shot) -> bool:
    return bool(shot.raw_override is not None and shot.raw_override.bypass_structured_render)


def _lighting_override_is_user_owned(shot: Shot) -> bool:
    return _shot_is_user_owned(shot) or bool(
        shot.spec is not None and shot.spec.lighting_override_user_owned
    )


def shot_color_temperature(manifest: Manifest, shot: Shot) -> ColorTemperature | None:
    """Key-light color temperature from typed lighting: shot override, then set, then bible."""
    override = shot.spec.lighting_override if shot.spec is not None else None
    if override is not None:
        return override.color_temperature
    design = _set_for(manifest, shot)
    if design is not None and design.lighting_polarity is not None:
        return design.lighting_polarity.color_temperature
    bible_polarity = manifest.visual_bible.lighting_polarity
    return bible_polarity.color_temperature if bible_polarity is not None else None


def _set_temperature(manifest: Manifest, shot: Shot) -> ColorTemperature | None:
    design = _set_for(manifest, shot)
    if design is not None and design.lighting_polarity is not None:
        return design.lighting_polarity.color_temperature
    bible_polarity = manifest.visual_bible.lighting_polarity
    return bible_polarity.color_temperature if bible_polarity is not None else None


def _runs(shots: Sequence[Shot]) -> list[list[Shot]]:
    """Consecutive shots sharing a section (flashbacks break a run and stand alone)."""
    runs: list[list[Shot]] = []
    for shot in shots:
        if (
            runs
            and not shot.is_flashback
            and not runs[-1][-1].is_flashback
            and _section_key(runs[-1][-1]) == _section_key(shot)
            and _section_key(shot)
        ):
            runs[-1].append(shot)
        else:
            runs.append([shot])
    return runs


def _unnumbered(section: str) -> str:
    """'Verse 2' -> 'Verse', so a bible set declared for 'Verse' covers every verse."""
    base = section.split(":", 1)[0].strip()
    return base.rstrip("0123456789").strip() or base


def set_declared_for(design: SetDesign, section: str | None) -> bool:
    """True when the bible stages ``section`` in ``design`` (a set with no sections means any)."""
    if not design.sections:
        return True
    if not section:
        return False
    return section_listed(design.sections, section) or section_listed(
        design.sections, _unnumbered(section)
    )


def _declared_sets(manifest: Manifest, section: str | None) -> list[SetDesign]:
    settings = manifest.visual_bible.settings
    return [s for s in settings if s.sections and set_declared_for(s, section)]


def allowed_sets_for_section(manifest: Manifest, section: str | None) -> list[str]:
    """Return allowed set names for ``section`` when the bible declares section-specific sets.

    Includes sets explicitly declared for ``section`` plus any unscoped ("any section") sets.
    Returns an empty list when no bible set restricts this section.
    """
    if not section or not manifest.visual_bible.settings:
        return []
    declared = _declared_sets(manifest, section)
    if not declared:
        return []
    allowed: list[str] = []
    seen: set[str] = set()
    for design in manifest.visual_bible.settings:
        if (design in declared or not design.sections) and design.name not in seen:
            seen.add(design.name)
            allowed.append(design.name)
    return allowed


def _relock_sets(manifest: Manifest, stats: SectionLockStats) -> None:
    by_section: dict[str, list[Shot]] = {}
    for shot in manifest.shots:
        if _section_key(shot):
            by_section.setdefault(_section_key(shot), []).append(shot)
    for shots in by_section.values():
        declared = _declared_sets(manifest, shots[0].section)
        if not declared:
            continue
        declared_names = {s.name for s in declared}
        usage: dict[str, float] = {}
        for shot in shots:
            design = _set_for(manifest, shot)
            if design is not None and design.name in declared_names:
                usage[design.name] = usage.get(design.name, 0.0) + max(0.0, shot.end - shot.start)
        anchor = max(declared, key=lambda s: (usage.get(s.name, 0.0), -declared.index(s)))
        for shot in shots:
            if shot.is_flashback or _shot_is_user_owned(shot):
                continue
            design = _set_for(manifest, shot)
            # Unknown names and sets declared for every section ("any") are left as planned.
            if design is None or not design.sections or design.name in declared_names:
                continue
            prev_setting = design.name
            shot.setting = anchor.name
            stats.sets_relocked += 1
            stats.shot_ids.append(shot.id)
            stats.relocked_sets.append(
                SetRelockRecord(
                    shot_id=shot.id,
                    previous_setting=prev_setting,
                    anchor_setting=anchor.name,
                    section=shot.section or "",
                )
            )


def _relock_lighting_and_sides(manifest: Manifest, stats: SectionLockStats) -> None:
    for run in _runs(manifest.shots):
        anchor_temp: ColorTemperature | None = None
        anchor_sides: dict[str, str] = {}
        for shot in run:
            temp = shot_color_temperature(manifest, shot)
            override = shot.spec.lighting_override if shot.spec is not None else None
            if (
                anchor_temp is not None
                and override is not None
                and not _lighting_override_is_user_owned(shot)
                and color_temperatures_clash(anchor_temp, temp)
            ):
                # Planner-generated warm/cool clash; fall back to the set's lighting for this beat.
                update_shot_spec(shot, lighting_override=None)
                stats.lighting_overrides_dropped += 1
                stats.shot_ids.append(shot.id)
                temp = _set_temperature(manifest, shot)
            if (
                temp in (ColorTemperature.WARM, ColorTemperature.COOL)
                and anchor_temp
                in (
                    None,
                    ColorTemperature.NEUTRAL,
                    ColorTemperature.MIXED,
                )
                or anchor_temp is None
            ):
                anchor_temp = temp

            design = _set_for(manifest, shot)
            if (
                design is not None
                and design.is_exterior is True
                and shot.camera_side in _SIDES
                and not shot.ots_shoulder
            ):
                side = anchor_sides.setdefault(design.name, shot.camera_side)
                if shot.camera_side != side:
                    shot.camera_side = side  # type: ignore[assignment]
                    stats.camera_sides_relocked += 1
                    stats.shot_ids.append(shot.id)


def apply_section_continuity_lock(manifest: Manifest) -> SectionLockStats:
    """Hold one declared set, key-light temperature and exterior screen side per section run."""
    stats = SectionLockStats()
    if not manifest.shots:
        return stats
    if manifest.visual_bible.settings:
        _relock_sets(manifest, stats)
    _relock_lighting_and_sides(manifest, stats)
    return stats


def relock_lint_breaks(
    relocked_sets: Sequence[SetRelockRecord],
) -> list[SectionContinuityBreak]:
    """Emit ``section_set_relocked`` lint findings for shots moved to a section anchor set."""
    breaks: list[SectionContinuityBreak] = []
    for rec in relocked_sets:
        sec_note = f" inside section '{rec.section}'" if rec.section else ""
        breaks.append(
            SectionContinuityBreak(
                rule="section_set_relocked",
                shot_id=rec.shot_id,
                message=(
                    f"Moved setting from '{rec.previous_setting}' to section anchor set "
                    f"'{rec.anchor_setting}'{sec_note}; rewrite still_scene and motion_action onto "
                    f"'{rec.anchor_setting}' so prose and Setting do not contradict."
                ),
            )
        )
    return breaks


def build_relock_rewrite_targets(
    manifest: Manifest,
    relocked_sets: Sequence[SetRelockRecord],
) -> list[tuple[Shot, list[GlitchFinding]]]:
    """Convert relocked set records into targeted ``glitch_guard`` rewrite inputs."""
    from mvdirector.planning.glitch_guard import GlitchFinding

    if not relocked_sets:
        return []
    shots_by_id = {s.id: s for s in manifest.shots}
    targets: list[tuple[Shot, list[GlitchFinding]]] = []
    for rec in relocked_sets:
        shot = shots_by_id.get(rec.shot_id)
        if shot is None:
            continue
        anchor_design = manifest.visual_bible.find_set(rec.anchor_setting)
        anchor_hint = (
            f"{rec.anchor_setting} ({anchor_design.description.strip()})"
            if anchor_design is not None and anchor_design.description.strip()
            else rec.anchor_setting
        )
        reason = (
            f"Section continuity lock moved this shot's setting from '{rec.previous_setting}' to "
            f"'{rec.anchor_setting}', so the current prose may still reference landmarks from "
            f"'{rec.previous_setting}'."
        )
        guidance = (
            f"Move this beat onto {anchor_hint}: keep the character, framing, emotion, and story "
            f"beat, but replace any landmarks, props, or decor from '{rec.previous_setting}' with "
            f"details grounded in '{rec.anchor_setting}'."
        )
        shot_findings = [
            GlitchFinding(
                shot_id=shot.id,
                field="still_prompt",
                rule_id="section_set_relocked",
                matched=f"{rec.previous_setting} -> {rec.anchor_setting}",
                reason=reason,
                rewrite_guidance=guidance,
            )
        ]
        motion_txt = (
            shot.spec.motion_action
            if shot.spec is not None and shot.spec.motion_action
            else shot.motion_prompt
        )
        if (motion_txt or "").strip():
            shot_findings.append(
                GlitchFinding(
                    shot_id=shot.id,
                    field="motion_prompt",
                    rule_id="section_set_relocked",
                    matched=f"{rec.previous_setting} -> {rec.anchor_setting}",
                    reason=reason,
                    rewrite_guidance=guidance,
                )
            )
        targets.append((shot, shot_findings))
    return targets


def rewrite_relocked_shots(
    manifest: Manifest,
    stats: SectionLockStats,
    llm: LLMClient | None,
) -> list[str]:
    """Route shots whose setting was relocked through ``glitch_guard.rewrite_flagged_shots``."""
    if llm is None or not stats.relocked_sets:
        return []
    targets = build_relock_rewrite_targets(manifest, stats.relocked_sets)
    if not targets:
        return []
    from mvdirector.planning.glitch_guard import rewrite_flagged_shots

    return rewrite_flagged_shots(targets, llm)


def find_section_continuity_breaks(
    manifest: Manifest,
    *,
    relocked_sets: Sequence[SetRelockRecord] = (),
) -> list[SectionContinuityBreak]:
    """Remaining set, lighting and weather jumps between consecutive shots of one section."""
    breaks: list[SectionContinuityBreak] = relock_lint_breaks(relocked_sets)
    for run in _runs(manifest.shots):
        for prev, cur in zip(run, run[1:], strict=False):
            section = cur.section or ""
            prev_set = _set_for(manifest, prev)
            cur_set = _set_for(manifest, cur)
            if prev_set is not None and cur_set is not None and prev_set.name != cur_set.name:
                both_declared = set_declared_for(prev_set, section) and set_declared_for(
                    cur_set, section
                )
                if not both_declared:
                    breaks.append(
                        SectionContinuityBreak(
                            rule="section_set_teleport",
                            shot_id=cur.id,
                            message=(
                                f"Cuts from set '{prev_set.name}' to '{cur_set.name}' inside "
                                f"section '{section}'; declare both sets for this section or keep "
                                "the section on one set."
                            ),
                        )
                    )
                elif (
                    prev_set.weather is not None
                    and cur_set.weather is not None
                    and prev_set.weather is not cur_set.weather
                    and prev_set.is_exterior is not False
                    and cur_set.is_exterior is not False
                ):
                    breaks.append(
                        SectionContinuityBreak(
                            rule="section_weather_mismatch",
                            shot_id=cur.id,
                            message=(
                                f"Weather changes from {prev_set.weather.value} to "
                                f"{cur_set.weather.value} between consecutive shots of section "
                                f"'{section}'."
                            ),
                        )
                    )
            prev_temp = shot_color_temperature(manifest, prev)
            cur_temp = shot_color_temperature(manifest, cur)
            if color_temperatures_clash(prev_temp, cur_temp):
                assert prev_temp is not None and cur_temp is not None
                breaks.append(
                    SectionContinuityBreak(
                        rule="section_lighting_whiplash",
                        shot_id=cur.id,
                        message=(
                            f"Key light flips {prev_temp.value} to {cur_temp.value} between "
                            f"consecutive shots of section '{section}'."
                        ),
                    )
                )
    return breaks
