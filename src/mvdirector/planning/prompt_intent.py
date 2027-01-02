# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Resolved shot intent and self-describing prompt clauses.

Prompt composers append many deterministic clauses on top of the planner's free-text prompt.
Historically each clause was gated on its own predicate (often a regex over the prose), so two
clauses could independently decide to assert opposite things ("hard cuts between angles" next to
"framing locked identically to the opening frame throughout").

This module gives composers two primitives:

* :class:`MotionIntent` / :class:`StillIntent` — every axis a prompt can make a claim about,
  resolved **once** per shot with an explicit precedence order. Clause gates read from it
  instead of re-deriving.
* :class:`Clause` — a prompt fragment plus the axis values its wording asserts.
  :func:`find_clause_conflicts` verifies every asserted value matches the resolved intent, which
  catches clause-vs-clause and clause-vs-intent contradictions in one pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mvdirector.models import Framing, MotionFacts, shot_prose_fingerprint

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mvdirector.models import SubCutBlock


class Axis(str, Enum):
    """A dimension of a shot that a prompt clause can make a claim about."""

    CUT_MODE = "cut_mode"
    CAMERA = "camera"
    MOUTH = "mouth"
    FRAMING = "framing"
    FACE = "face"


class CutMode(str, Enum):
    SINGLE_TAKE = "single_take"
    CUTS = "cuts"


class CameraMotion(str, Enum):
    """Resolved camera behaviour for a clip, in precedence order (first match wins).

    ``CUTS``: the clip cuts between angles, so the camera is not one continuous move.
    ``LOCKED``: the prose explicitly asks for a static/locked-off camera.
    ``MOVING``: the prose names an active camera move (push-in, pan, tracking...).
    ``PREVIZ``: an attached previz video defines the camera; we add no camera clause.
    ``DRIFT``: b-roll with no camera direction gets a default gentle drift so it stays alive.
    ``UNSPECIFIED``: nothing asserted; the model chooses.
    """

    CUTS = "cuts"
    LOCKED = "locked"
    MOVING = "moving"
    PREVIZ = "previz"
    DRIFT = "drift"
    UNSPECIFIED = "unspecified"


class MouthState(str, Enum):
    SINGING = "singing"
    CLOSED = "closed"
    FREE = "free"


class FaceVisibility(str, Enum):
    """Whether the composed still must show, must hide, or need not constrain the face."""

    SHOWN = "shown"
    HIDDEN = "hidden"
    UNCONSTRAINED = "unconstrained"


class ResolvedIntent(Protocol):
    def value(self, axis: Axis) -> Enum: ...


@dataclass(frozen=True)
class MotionIntent:
    """Single source of truth for every axis a motion prompt asserts."""

    cut_mode: CutMode
    camera: CameraMotion
    mouth: MouthState
    framing: Framing
    internal_cuts: tuple[SubCutBlock, ...] = ()
    raw_motion: str = ""
    raw_still: str = ""

    def value(self, axis: Axis) -> Enum:
        values: dict[Axis, Enum] = {
            Axis.CUT_MODE: self.cut_mode,
            Axis.CAMERA: self.camera,
            Axis.MOUTH: self.mouth,
            Axis.FRAMING: self.framing,
        }
        if axis not in values:
            raise KeyError(f"motion prompts do not resolve the {axis.value!r} axis")
        return values[axis]


@dataclass(frozen=True)
class StillIntent:
    """Single source of truth for every axis a still prompt asserts."""

    framing: Framing
    face: FaceVisibility
    silhouette: bool = False
    rear_view: bool = False
    distant_wide: bool = False
    non_portrait_performance: bool = False
    non_facial_detail: bool = False
    dance_full_body: bool = False
    stylized: bool = False
    wants_headroom: bool = False
    non_eye_level: bool = False
    raw_still: str = ""

    def value(self, axis: Axis) -> Enum:
        values: dict[Axis, Enum] = {Axis.FRAMING: self.framing, Axis.FACE: self.face}
        if axis not in values:
            raise KeyError(f"still prompts do not resolve the {axis.value!r} axis")
        return values[axis]


@dataclass(frozen=True)
class Clause:
    """A prompt fragment and the axis values its wording claims."""

    text: str
    asserts: Mapping[Axis, Enum] = field(default_factory=dict)
    source: str = ""


@dataclass(frozen=True)
class ClauseConflict:
    axis: Axis
    expected: Enum
    asserted: Enum
    clause: Clause

    def describe(self) -> str:
        label = self.clause.source or self.clause.text[:60]
        return (
            f"{self.axis.value}: clause '{label}' asserts {self.asserted.value} "
            f"but intent is {self.expected.value}"
        )


def find_clause_conflicts(
    intent: ResolvedIntent, clauses: Sequence[Clause]
) -> list[ClauseConflict]:
    """Return every clause assertion that disagrees with the resolved ``intent``."""
    conflicts: list[ClauseConflict] = []
    for clause in clauses:
        for axis, asserted in clause.asserts.items():
            expected = intent.value(axis)
            if asserted != expected:
                conflicts.append(ClauseConflict(axis, expected, asserted, clause))
    return conflicts


_FRAMING_LABEL_ALIASES = {
    "closeup": "close_up",
    "close_up_shot": "close_up",
    "medium_close_up": "medium_close",
    "medium_closeup": "medium_close",
    "medium_shot": "medium",
    "wide_shot": "wide",
}


class PromptLabels(BaseModel):
    """The planner's own report of what its free-text prompts depict.

    Audited deterministically against the shot's structured fields and the composer's resolved
    intent, so prose that silently disagrees with the plan is caught before rendering. Every
    field is optional: a missing or malformed label simply skips that check.
    """

    model_config = ConfigDict(extra="ignore")

    still_framing: Framing | None = None
    face_visible: bool | None = None
    camera: Literal["locked", "moving", "unspecified"] | None = None

    @field_validator("still_framing", mode="before")
    @classmethod
    def _tolerate_framing(cls, value: object) -> object:
        if not isinstance(value, str):
            return None
        key = "_".join(value.strip().lower().replace("-", " ").split())
        key = _FRAMING_LABEL_ALIASES.get(key, key)
        return key if key in {f.value for f in Framing} else None

    @field_validator("camera", mode="before")
    @classmethod
    def _tolerate_camera(cls, value: object) -> object:
        if not isinstance(value, str):
            return None
        norm = value.strip().lower()
        return norm if norm in ("locked", "moving", "unspecified") else None

    @field_validator("face_visible", mode="before")
    @classmethod
    def _tolerate_bool(cls, value: object) -> object:
        return value if isinstance(value, bool) else None


def _tolerant_choice(value: object, choices: frozenset[str]) -> str | None:
    if not isinstance(value, str):
        return None
    key = "_".join(value.strip().lower().replace("-", " ").split())
    return key if key in choices else None


class MotionFactsReply(BaseModel):
    """The planner's typed report of what its ``still_scene`` / ``motion_action`` stage.

    The shot writer fills this alongside the prose so guards can read typed facts instead of
    inferring meaning from wording. Malformed values become ``None`` (unreported) rather than
    failing the batch; ``to_facts`` stamps the result with the prose it describes.
    """

    model_config = ConfigDict(extra="ignore")

    people_visible: bool | None = Field(
        default=None,
        description="true if any person, performer or body part (hands, feet) is in frame.",
    )
    action_zone: Literal["face", "upper_body", "hands", "waist", "full_body"] | None = Field(
        default=None,
        description=(
            "Smallest body region that holds the WHOLE action: face (expression only), "
            "upper_body (head, shoulders, chest-level gestures), hands (a hands/object insert), "
            "waist (hip- or waist-level props or instruments), full_body (walking, marching, "
            "dancing, footwork)."
        ),
    )
    hands_in_frame: bool | None = Field(
        default=None, description="true if the subject's hands are visible or used."
    )
    head_moves: bool | None = Field(
        default=None, description="true if motion_action already moves the head (nod, tilt)."
    )
    rhythmic_gesture: bool | None = Field(
        default=None,
        description=(
            "true if motion_action repeats a gesture on the beat (hand chops, taps, garment "
            "fiddling)."
        ),
    )
    travel: Literal["none", "in_place", "travels"] | None = Field(
        default=None,
        description=(
            "Subject movement through the set: none (stays put), in_place (sways, turns, "
            "dances on the spot), travels (walks, runs, marches across the set). Nouns such as "
            "'running board' or 'walking stick' are not travel."
        ),
    )
    speaks: bool | None = Field(
        default=None, description="true if the subject speaks, talks or whispers."
    )
    complex_prop_or_timing: bool | None = Field(
        default=None,
        description=(
            "true if motion_action involves multi-actor physical timing/handoffs or fine-motor "
            "prop manipulation prone to video generation failure."
        ),
    )
    liquid_or_multi_stage: bool | None = Field(
        default=None,
        description="true if motion_action uses active liquid physics or multi-stage sequences.",
    )
    static_prop_moves: bool | None = Field(
        default=None,
        description="true if a resting hero prop moves in a locked-off B-roll shot.",
    )
    doorway_parallax: bool | None = Field(
        default=None,
        description="true if camera pushes/tracks through a narrow doorway or archway.",
    )
    mood_mismatch: bool | None = Field(
        default=None,
        description="true if shot mood/expression contradicts the section's declared tone.",
    )
    actor_contact: bool | None = Field(
        default=None,
        description=(
            "true if two or more characters make physical contact (hugging, kissing, grabbing, "
            "fighting, handoffs, or spilling onto another person) in one take."
        ),
    )
    state_change: bool | None = Field(
        default=None,
        description=(
            "true if a visible mid-shot state change (spill, shatter, breaking, or putting on / "
            "removing a garment) occurs inside the take."
        ),
    )

    @field_validator(
        "people_visible",
        "hands_in_frame",
        "head_moves",
        "rhythmic_gesture",
        "speaks",
        "complex_prop_or_timing",
        "liquid_or_multi_stage",
        "static_prop_moves",
        "doorway_parallax",
        "mood_mismatch",
        "actor_contact",
        "state_change",
        mode="before",
    )
    @classmethod
    def _tolerate_bool(cls, value: object) -> object:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true"
        return None

    @field_validator("action_zone", mode="before")
    @classmethod
    def _tolerate_zone(cls, value: object) -> object:
        return _tolerant_choice(
            value, frozenset({"face", "upper_body", "hands", "waist", "full_body"})
        )

    @field_validator("travel", mode="before")
    @classmethod
    def _tolerate_travel(cls, value: object) -> object:
        return _tolerant_choice(value, frozenset({"none", "in_place", "travels"}))

    def to_facts(self, still_scene: str, motion_action: str) -> MotionFacts | None:
        """Stamp these facts with the prose they describe; ``None`` when nothing was reported."""
        data = self.model_dump(exclude_none=True)
        if not data:
            return None
        return MotionFacts(prose_hash=shot_prose_fingerprint(still_scene, motion_action), **data)
