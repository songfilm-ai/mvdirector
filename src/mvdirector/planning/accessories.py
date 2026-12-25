# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""State-bound accessories: items that exist only in one wardrobe state.

Permanent traits (freckles, scars, gold leaf) live in ``Character.invariants``. Removable items
(hairpins, a coat, a hat) live in ``WardrobeState.accessories``, so a shot in another state can
negate them: after a ``bun_with_hairpins`` shot, a ``hair_down`` shot must show no hairpins.
"""

from __future__ import annotations

from mvdirector.models import Character, Manifest, Shot

MAX_FORBIDDEN_ACCESSORIES = 6


def _norm(item: str) -> str:
    return " ".join(item.split()).casefold()


def _state_accessories(char: Character, state_id: str | None) -> list[str]:
    state = char.state(state_id) if state_id else None
    return list(state.accessories) if state is not None else []


def _previous_state(manifest: Manifest, shot: Shot, char_id: str | None) -> str | None:
    """The wardrobe state the same character wore in the nearest earlier shot showing them."""
    try:
        idx = next(i for i, s in enumerate(manifest.shots) if s.id == shot.id)
    except StopIteration:
        return None
    for prev in reversed(manifest.shots[:idx]):
        for prev_id, _, prev_state in manifest.visible_characters(prev):
            if prev_id == char_id:
                return prev_state
    return None


def forbidden_accessories(
    manifest: Manifest, shot: Shot, *, cap: int = MAX_FORBIDDEN_ACCESSORIES
) -> list[str]:
    """Accessories of other wardrobe states that must not appear in ``shot``.

    For each visible character, items from the state they wore in the previous shot come first
    (the transition is where bleed happens), then items from every other state. Items the current
    state also lists are never forbidden. At most ``cap`` items, deduplicated case-insensitively.
    """
    if not shot.type.shows_singer and not (shot.characters or shot.character):
        return []
    result: list[str] = []
    seen: set[str] = set()

    def _add(items: list[str], allowed: set[str]) -> None:
        for item in items:
            key = _norm(item)
            if not key or key in allowed or key in seen or len(result) >= cap:
                continue
            seen.add(key)
            result.append(" ".join(item.split()))

    for char_id, char, state_id in manifest.visible_characters(shot):
        if len(char.wardrobe) < 2:
            continue
        current = {_norm(a) for a in _state_accessories(char, state_id)}
        # Anything this shot already shows (its state's description or its own prompts) is
        # allowed even when another state lists it: never prompt and negate the same item.
        state = char.state(state_id) if state_id else None
        shown = _norm(
            " ".join(
                str(x or "")
                for x in (
                    getattr(state, "description", ""),
                    shot.still_prompt,
                    shot.motion_prompt,
                )
            )
        )
        current |= {
            _norm(a)
            for other in char.wardrobe
            for a in other.accessories
            if _norm(a) and _norm(a) in shown
        }
        prev_state = _previous_state(manifest, shot, char_id)
        if prev_state and prev_state != state_id:
            _add(_state_accessories(char, prev_state), current)
        for other in char.wardrobe:
            if other.id != state_id:
                _add(list(other.accessories), current)
    return result
