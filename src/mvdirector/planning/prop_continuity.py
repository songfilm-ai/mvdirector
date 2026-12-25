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

from mvdirector.models import (
    Framing,
    Manifest,
    PropDesign,
    Shot,
    ShotType,
    update_shot_spec,
)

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


def _timeline(manifest: Manifest) -> list[Shot]:
    return sorted(manifest.shots, key=lambda s: (s.start, s.index))


def _staged_props(manifest: Manifest) -> list[PropDesign]:
    return [p for p in manifest.visual_bible.props if len(p.states) >= 2]


def apply_prop_state_progression(manifest: Manifest) -> PropProgressionStats:
    """Enforce forward-only prop states and detail framing for intermediate cutaways, in place."""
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
                log.info(
                    "%s: prop %r regressed from %r to %r; holding the later state",
                    shot.id,
                    prop.id,
                    prop.states[latest].id,
                    prop.states[declared].id,
                )
                shot.prop_states[prop.id] = prop.states[latest].id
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
    """Shots (outside flashbacks) that show a hero prop in an earlier state than already shown."""
    found: list[PropStateRegression] = []
    for prop in _staged_props(manifest):
        latest: int | None = None
        for shot in _timeline(manifest):
            if prop.id not in shot.props or shot.is_flashback:
                continue
            declared = prop.state_index(shot.prop_states.get(prop.id))
            if declared is None:
                continue
            if latest is not None and declared < latest:
                found.append(
                    PropStateRegression(
                        shot_id=shot.id,
                        prop_id=prop.id,
                        message=(
                            f"'{prop.name}' goes back from '{prop.states[latest].id}' to "
                            f"'{prop.states[declared].id}'; mark the shot as a flashback or "
                            "keep the later state."
                        ),
                    )
                )
            else:
                latest = declared
    return found
