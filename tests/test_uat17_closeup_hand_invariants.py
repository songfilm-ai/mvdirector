# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tight vocal video prompts: no hand-bound invariants, composed hands, no stacked head drive."""

from __future__ import annotations

import pytest

from mvdirector.models import FaceVisibilityMode, Framing, MouthStateMode, ShotType, VocalDynamics
from mvdirector.planning.renderer import (
    _render_singing_mouth_clause,
    _scrub_vocal_fidgets,
    _strip_hand_invariant_clauses,
    render_motion_prompt_with_report,
)
from mvdirector.planning.resolver import CharacterRenderInfo, ResolvedShotIntent

INVARIANTS = "freckles across the nose, small silver ring on his right hand; gold hoop earring"


def _intent(
    *,
    framing: Framing = Framing.CLOSE_UP,
    motion: str = "He sings toward the lens.",
    shot_type: ShotType = ShotType.LIPSYNC,
    user_owned: bool = False,
    regime: str = "normal",
) -> ResolvedShotIntent:
    return ResolvedShotIntent(
        shot_id="s001",
        shot_type=shot_type,
        framing=framing,
        face_visibility=FaceVisibilityMode.FRONTAL,
        mouth_state=MouthStateMode.SINGING,
        motion_action=motion,
        user_owned=user_owned,
        vocal_dynamics=VocalDynamics(delivery_regime=regime, intensity=0.9 if regime else 0.5),
        characters=[CharacterRenderInfo(id="lead", name="Lead", invariants=INVARIANTS)],
    )


def _motion(intent: ResolvedShotIntent) -> str:
    return render_motion_prompt_with_report(intent)[0]


def test_strip_hand_invariant_clauses_keeps_face_and_ear_items() -> None:
    out = _strip_hand_invariant_clauses(
        "freckles across the nose, small silver ring on his right hand; gold hoop earring; "
        "nose ring; chipped black nail polish on both hands"
    )
    assert out == "freckles across the nose; gold hoop earring; nose ring"


@pytest.mark.parametrize("framing", [Framing.CLOSE_UP, Framing.MEDIUM_CLOSE])
def test_tight_vocal_motion_drops_hand_invariants_and_composes_hands(framing: Framing) -> None:
    text = _motion(_intent(framing=framing))
    assert "silver ring" not in text
    assert "freckles across the nose" in text
    assert "Hands relaxed, out of frame." in text


def test_hand_action_keeps_ring_invariant() -> None:
    text = _motion(_intent(motion="He raises his hand to the mic stand and sings."))
    assert "silver ring" in text
    assert "Hands relaxed" not in text


def test_wide_vocal_shot_keeps_hand_invariants() -> None:
    text = _motion(_intent(framing=Framing.MEDIUM))
    assert "silver ring" in text


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (
            "He sings with hands chopping below his chin, eyes on the lens.",
            "He sings, eyes on the lens.",
        ),
        ("She buttons the coat and smooths the lapel as she sings.", "She sings."),
        ("He belts the hook, hands ticking each beat.", "He belts the hook."),
        ("She sings, fist pumping to the beat, eyes closed.", "She sings, eyes closed."),
        ("She sings softly, swaying gently.", "She sings softly, swaying gently."),
    ],
)
def test_scrub_vocal_fidgets(action: str, expected: str) -> None:
    assert _scrub_vocal_fidgets(action) == expected


def test_fidgets_scrubbed_in_motion_prompt_but_not_user_owned() -> None:
    action = "He belts the hook, hands ticking each beat."
    assert "ticking" not in _motion(_intent(motion=action))
    assert "ticking" in _motion(_intent(motion=action, user_owned=True))


def test_belt_clause_drops_head_drive_when_action_moves_head() -> None:
    nod = _intent(motion="He nods hard on the downbeat.", regime="belt")
    assert "head drive" not in _render_singing_mouth_clause(nod)
    still = _intent(motion="He holds the lens.", regime="belt")
    assert "head drive" in _render_singing_mouth_clause(still)
