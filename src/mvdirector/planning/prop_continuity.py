# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Hero-prop state progression: a transforming prop only moves forward through its states.

Shots are directed a few at a time, so a prop that was already burning can come back intact a
minute later, and each cutaway re-establishes the whole object in a wide frame, where image
models reinvent its geometry. This pass reads typed fields only (``PropDesign.states``,
``Shot.prop_states``, ``Shot.is_flashback``):

1. In timeline order, a shot whose declared state is earlier than the latest state already shown
   is moved up to that state; a shot that shows the prop without a state inherits the latest one.
   Flashback shots are skipped and never advance the progression.
2. A b-roll cutaway that shows the prop in an intermediate state after it was already established
   is tightened to a close-up detail insert (surface texture, embers, hands) instead of another
   wide re-establishment of the whole object.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mvdirector.models import (
    Framing,
    Manifest,
    PropDesign,
    Shot,
    ShotType,
    update_shot_spec,
)

if TYPE_CHECKING:
    from mvdirector.planning.glitch_guard import GlitchFinding

log = logging.getLogger(__name__)

_WIDE_FRAMINGS = frozenset({Framing.WIDE, Framing.MEDIUM})


@dataclass
class PropProgressionStats:
    regressions_fixed: list[str] = field(default_factory=list)
    states_inherited: list[str] = field(default_factory=list)
    tightened_to_detail: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PropStateRegression:
    shot_id: str
    prop_id: str
    message: str
    held: bool = False


def shot_held_prop_regressions(shot: Shot) -> dict[str, tuple[str, str]]:
    """Copy of ``{prop_id: (original_state_id, held_state_id)}`` awaiting prose alignment."""
    return dict(shot._held_prop_regressions)


def restore_held_prop_regressions(shot: Shot, saved: dict[str, tuple[str, str]]) -> None:
    """Restore ``shot``'s held prop-regression markers (used on Pass B rollback)."""
    shot._held_prop_regressions = dict(saved)


def clear_held_prop_regressions(shot: Shot) -> None:
    """Clear held prop-regression markers once ``shot``'s prose has been rewritten."""
    shot._held_prop_regressions.clear()


def _timeline(manifest: Manifest) -> list[Shot]:
    return sorted(manifest.shots, key=lambda s: (s.start, s.index))


def _staged_props(manifest: Manifest) -> list[PropDesign]:
    return [p for p in manifest.visual_bible.props if len(p.states) >= 2]


def apply_prop_state_progression(manifest: Manifest) -> PropProgressionStats:
    """Enforce forward-only prop states and detail framing for intermediate cutaways, in place.

    When a backward regression is held forward at the latest state, the shot is marked so
    ``find_prop_state_regressions`` (manifest lint) and ``held_regression_glitch_findings``
    (targeted ``glitch_guard`` rewrite) surface the held state until prose is aligned.
    """
    stats = PropProgressionStats()
    for prop in _staged_props(manifest):
        latest: int | None = None
        established = False
        last = len(prop.states) - 1
        for shot in _timeline(manifest):
            if prop.id not in shot.props or shot.is_flashback:
                continue
            declared = prop.state_index(shot.prop_states.get(prop.id))
            if declared is None and latest is not None:
                shot.prop_states[prop.id] = prop.states[latest].id
                stats.states_inherited.append(shot.id)
                declared = latest
            elif declared is not None and latest is not None and declared < latest:
                original_id = prop.states[declared].id
                held_id = prop.states[latest].id
                log.info(
                    "%s: prop %r regressed from %r to %r; holding the later state",
                    shot.id,
                    prop.id,
                    held_id,
                    original_id,
                )
                shot.prop_states[prop.id] = held_id
                shot._held_prop_regressions[prop.id] = (original_id, held_id)
                stats.regressions_fixed.append(shot.id)
                declared = latest
            elif declared is not None:
                shot.prop_states[prop.id] = prop.states[declared].id
            if declared is not None:
                latest = declared
            if (
                established
                and declared is not None
                and 0 < declared < last
                and shot.type is ShotType.BROLL
                and not shot.user_locked_type
                and shot.framing in _WIDE_FRAMINGS
            ):
                update_shot_spec(shot, framing=Framing.CLOSE_UP, is_tight_insert=True)
                stats.tightened_to_detail.append(shot.id)
            established = True
    return stats


def find_prop_state_regressions(manifest: Manifest) -> list[PropStateRegression]:
    """Shots (outside flashbacks) with an unheld or held backward hero-prop state regression."""
    found: list[PropStateRegression] = []
    for prop in _staged_props(manifest):
        latest: int | None = None
        for shot in _timeline(manifest):
            if prop.id not in shot.props or shot.is_flashback:
                continue
            declared = prop.state_index(shot.prop_states.get(prop.id))
            if declared is not None and latest is not None and declared < latest:
                found.append(
                    PropStateRegression(
                        shot_id=shot.id,
                        prop_id=prop.id,
                        message=(
                            f"'{prop.name}' goes back from '{prop.states[latest].id}' to "
                            f"'{prop.states[declared].id}'; mark the shot as a flashback or "
                            "keep the later state."
                        ),
                        held=False,
                    )
                )
                continue
            if declared is not None:
                latest = declared
            held = shot._held_prop_regressions.get(prop.id)
            if held is not None:
                orig_id, held_id = held
                found.append(
                    PropStateRegression(
                        shot_id=shot.id,
                        prop_id=prop.id,
                        message=(
                            f"'{prop.name}' regressed from '{held_id}' to '{orig_id}' and was "
                            f"held at '{held_id}'; rewrite shot prose to match '{held_id}' or "
                            "mark the shot as a flashback."
                        ),
                        held=True,
                    )
                )
    return found


def held_regression_glitch_findings(manifest: Manifest) -> list[GlitchFinding]:
    """Convert held hero-prop state regressions into targeted ``glitch_guard`` rewrite findings."""
    from mvdirector.planning.glitch_guard import GlitchFinding

    findings: list[GlitchFinding] = []
    for prop in _staged_props(manifest):
        for shot in _timeline(manifest):
            if prop.id not in shot.props or shot.is_flashback:
                continue
            held = shot._held_prop_regressions.get(prop.id)
            if held is None:
                continue
            orig_id, held_id = held
            held_idx = prop.state_index(held_id)
            held_state = prop.states[held_idx] if held_idx is not None else None
            held_desc = (
                (held_state.description or held_state.id.replace("_", " ")).strip()
                if held_state is not None
                else held_id.replace("_", " ")
            )
            fields: list[str] = ["still_prompt"]
            if (shot.motion_prompt or "").strip():
                fields.append("motion_prompt")
            for field_name in fields:
                findings.append(
                    GlitchFinding(
                        shot_id=shot.id,
                        field="still_prompt" if field_name == "still_prompt" else "motion_prompt",
                        rule_id="prop_state_regression",
                        matched=f"{prop.name}: {orig_id} -> {held_id}",
                        reason=(
                            f"'{prop.name}' regressed from '{held_id}' back to '{orig_id}' and "
                            f"was held forward at '{held_id}'; the {field_name} prose may still "
                            f"describe '{orig_id}'."
                        ),
                        rewrite_guidance=(
                            f"Update any mention of '{prop.name}' to depict it in its held state "
                            f"'{held_id}' ({held_desc}) instead of '{orig_id}', keeping the rest "
                            "of the shot's story beat, framing and setting unchanged."
                        ),
                    )
                )
    return findings
