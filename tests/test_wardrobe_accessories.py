# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""State-bound wardrobe accessories: schema, transition negatives, vision bleed and token locks."""

from __future__ import annotations

from typing import Any

from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning.accessories import forbidden_accessories
from mvdirector.planning.planner import WardrobeReply
from mvdirector.planning.prompt_lint import check_identity_token_lock
from mvdirector.qc.vision import _build_shot_dynamic_spec


def _shot(sid: str, index: int, wardrobe: str, **kw: Any) -> Shot:
    return Shot(
        id=sid,
        index=index,
        start=float(index * 3),
        end=float(index * 3 + 3),
        type=kw.pop("type", ShotType.PERFORMANCE),
        framing=Framing.MEDIUM,
        setting="Loft",
        wardrobe=wardrobe,
        still_prompt=kw.pop("still_prompt", "She stands by the loft window."),
        audio_slice=AudioSlice(
            path="a.wav", start=float(index * 3), end=float(index * 3 + 3), head_handle=0.0
        ),
        num_frames=72,
        **kw,
    )


def _manifest(shots: list[Shot]) -> Manifest:
    return Manifest(
        title="t",
        duration=12.0,
        fps=24,
        character=Character(
            appearance="Auburn hair, freckles.",
            invariants="A thin black leather strap around her left wrist.",
            wardrobe=[
                WardrobeState(
                    id="bun_with_hairpins",
                    description="Hair in a tight bun, ivory silk dress.",
                    accessories=["hairpins", "pearl hair comb"],
                ),
                WardrobeState(
                    id="hair_down",
                    description="Hair loose, ivory silk dress.",
                    accessories=[],
                ),
                WardrobeState(
                    id="coat",
                    description="Hair loose, long camel coat over the dress.",
                    accessories=["camel coat", "leather gloves"],
                ),
            ],
        ),
        visual_bible=VisualBible(settings=[SetDesign(name="Loft", description="a bare loft")]),
        shots=shots,
    )


def test_accessories_are_cleaned_and_old_states_load() -> None:
    state = WardrobeState(id="a", description="d", accessories=["  hat ", "Hat", 3, "x" * 90])
    assert state.accessories == ["hat", "x" * 60]
    assert WardrobeState.model_validate({"id": "b", "description": "d"}).accessories == []
    assert WardrobeState(id="c", description="d", accessories=None).accessories == []
    assert WardrobeReply(id="a", description="d", accessories=["coat"]).accessories == ["coat"]


def test_previous_state_items_come_first_then_other_states() -> None:
    shots = [_shot("s001", 0, "bun_with_hairpins"), _shot("s002", 1, "hair_down")]
    manifest = _manifest(shots)
    assert forbidden_accessories(manifest, shots[1]) == [
        "hairpins",
        "pearl hair comb",
        "camel coat",
        "leather gloves",
    ]


def test_current_state_items_are_never_forbidden_and_cap_holds() -> None:
    shots = [_shot("s001", 0, "hair_down"), _shot("s002", 1, "coat")]
    manifest = _manifest(shots)
    forbidden = forbidden_accessories(manifest, shots[1], cap=2)
    assert forbidden == ["hairpins", "pearl hair comb"]
    assert "camel coat" not in forbidden_accessories(manifest, shots[1])


def test_items_the_shot_already_shows_are_never_negated() -> None:
    # The prompt asks for the gloves (or a state description names them): negating them would
    # contradict the shot, whichever state lists them as an accessory.
    shots = [
        _shot("s001", 0, "coat"),
        _shot("s002", 1, "hair_down", still_prompt="She pulls on leather gloves by the window."),
    ]
    forbidden = forbidden_accessories(_manifest(shots), shots[1])
    assert "leather gloves" not in forbidden
    assert "camel coat" in forbidden


def test_uninhabited_broll_gets_nothing() -> None:
    shots = [_shot("s001", 0, "coat"), _shot("s002", 1, "hair_down", type=ShotType.BROLL)]
    assert forbidden_accessories(_manifest(shots), shots[1]) == []


def test_single_state_characters_get_nothing() -> None:
    shot = _shot("s001", 0, "only")
    manifest = Manifest(
        title="t",
        duration=3.0,
        fps=24,
        character=Character(
            appearance="x",
            wardrobe=[WardrobeState(id="only", description="d", accessories=["hat"])],
        ),
        shots=[shot],
    )
    assert forbidden_accessories(manifest, shot) == []


def test_still_negatives_include_forbidden_accessories() -> None:
    from mvdirector.generation.runner import ShotRunner

    shots = [_shot("s001", 0, "bun_with_hairpins"), _shot("s002", 1, "hair_down")]
    manifest = _manifest(shots)
    runner = ShotRunner.__new__(ShotRunner)
    runner._manifest = manifest  # type: ignore[attr-defined]
    terms = ShotRunner._still_extra_negative_terms(runner, shots[1])
    assert "hairpins" in terms and "camel coat" in terms


def test_vision_spec_names_accessory_bleed() -> None:
    shots = [_shot("s001", 0, "bun_with_hairpins"), _shot("s002", 1, "hair_down")]
    manifest = _manifest(shots)
    spec = _build_shot_dynamic_spec(shots[1], manifest)
    assert "accessory bleed" in spec
    assert "hairpins" in spec


def test_token_lock_flags_conflicting_modifiers() -> None:
    shot = _shot(
        "s001",
        0,
        "hair_down",
        still_prompt="She raises her wrist, a wide red strap catching light.",
    )
    issues = check_identity_token_lock(_manifest([shot]), shot)
    assert [i.rule for i in issues] == ["identity_token_drift", "identity_token_drift"]
    assert all(i.severity == "warning" for i in issues)
    assert any("strap" in i.message for i in issues)


def test_token_lock_accepts_verbatim_or_unmentioned_tokens() -> None:
    same = _shot(
        "s001", 0, "hair_down", still_prompt="She raises her wrist, the thin black strap visible."
    )
    assert check_identity_token_lock(_manifest([same]), same) == []
    unrelated = _shot("s001", 0, "hair_down", still_prompt="A red sky glows behind her.")
    assert check_identity_token_lock(_manifest([unrelated]), unrelated) == []


def test_token_lock_skips_dressing_beats() -> None:
    shot = _shot(
        "s001", 0, "hair_down", still_prompt="She takes off her wide red strap and drops it."
    )
    assert check_identity_token_lock(_manifest([shot]), shot) == []
