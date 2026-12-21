# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unified corpus-wide prompt compiler invariant tests across diverse genres and capabilities."""

from __future__ import annotations

import pytest

from mvdirector.bench.canary_corpus import CANARY_TRACKS, build_canary_manifest
from mvdirector.comfy.profiles import ProfileCapabilities
from mvdirector.models import (
    AssetKind,
    CameraMove,
    FaceVisibilityMode,
    Framing,
    IdentityAnchorMode,
    MouthStateMode,
    ShotSpec,
    ShotType,
)
from mvdirector.planning.compiled import (
    render_compiled_attempt,
    resolve_shot_staging,
    staging_from_resolved,
)
from mvdirector.planning.prompt_lint import check_shot_invariants, lint_manifest_prompts
from mvdirector.planning.prompts import compose_still_prompt_with_intent
from mvdirector.planning.resolver import ResolveContext, resolve_shot_intent


@pytest.mark.parametrize("track", CANARY_TRACKS, ids=[t.track_id for t in CANARY_TRACKS])
def test_canary_corpus_satisfies_all_compiler_and_staging_invariants(track) -> None:
    manifest = build_canary_manifest(track, include_typed_fields=True)
    report = lint_manifest_prompts(manifest)
    errors = [i for i in report.issues if i.severity == "error"]
    warnings = [i for i in report.issues if i.severity == "warning"]
    assert errors == [], f"{track.track_id}: {[e.message for e in errors]}"
    assert warnings == [], f"{track.track_id}: {[w.message for w in warnings]}"

    for shot in manifest.shots:
        staging = resolve_shot_staging(manifest, shot)
        for kind in (AssetKind.STILL, AssetKind.VIDEO):
            resolved = resolve_shot_intent(manifest, shot, kind=kind)
            compiled = render_compiled_attempt(manifest, shot, resolved, kind=kind)
            assert compiled.budget_drops == [], (
                f"{track.track_id}/{shot.id}/{kind.value}: dropped {compiled.budget_drops}"
            )
            assert staging == staging_from_resolved(shot, resolved), (
                f"{track.track_id}/{shot.id}/{kind.value}: staging drifted from resolved intent"
            )
            errors = [
                i for i in check_shot_invariants(manifest, shot, compiled) if i.severity == "error"
            ]
            assert errors == [], f"{track.track_id}/{shot.id}/{kind.value}: {errors}"


def test_capability_and_modality_invariants_hold_across_edge_archetypes() -> None:
    manifest = build_canary_manifest(CANARY_TRACKS[0], include_typed_fields=True)
    static_caps = ProfileCapabilities(modality="video", supports_camera_motion=False)

    # 1. supports_camera_motion=False clamps every kinetic move to STATIC with zero errors.
    for shot in manifest.shots:
        resolved = resolve_shot_intent(
            manifest,
            shot,
            kind=AssetKind.VIDEO,
            context=ResolveContext(capabilities=static_caps),
        )
        assert resolved.camera_move is CameraMove.STATIC
        compiled = render_compiled_attempt(
            manifest, shot, resolved, kind=AssetKind.VIDEO, capabilities=static_caps
        )
        errors = [
            i
            for i in check_shot_invariants(manifest, shot, compiled, static_caps)
            if i.severity == "error"
        ]
        assert errors == []

    # 2. HANDS_DETAIL locks identity_anchor_mode=NONE, camera_move=STATIC, and mouth_state=NONE.
    hands_shot = manifest.shots[0].model_copy(
        update={
            "id": "s_hands",
            "type": ShotType.PERFORMANCE,
            "framing": Framing.CLOSE_UP,
            "singers": [],
            "spec": ShotSpec(
                framing=Framing.CLOSE_UP,
                camera_move=CameraMove.SLOW_PULL_BACK,
                face_visibility=FaceVisibilityMode.HANDS_DETAIL,
                identity_anchor_mode=IdentityAnchorMode.FULL,
                still_scene="Two hands rest on warm wooden piano keys under soft lamp light.",
                motion_action="Fingers press a slow chord and release gently.",
            ),
        }
    )
    resolved_hands = resolve_shot_intent(manifest, hands_shot, kind=AssetKind.VIDEO)
    assert resolved_hands.identity_anchor_mode is IdentityAnchorMode.NONE
    assert resolved_hands.camera_move is CameraMove.STATIC
    assert resolved_hands.mouth_state is MouthStateMode.NONE

    # 3. Still prompts never emit closed-mouth directives onto active LIPSYNC shots.
    lipsync_shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)
    still_prompt, resolved_still = compose_still_prompt_with_intent(manifest, lipsync_shot)
    assert resolved_still.mouth_state is MouthStateMode.SINGING
    assert "lips closed" not in still_prompt.lower()
    assert "mouth closed" not in still_prompt.lower()
