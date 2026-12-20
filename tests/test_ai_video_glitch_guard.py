# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit, boundary, integration, and ReDoS tests for the 2-layer AI video glitch guard."""

from __future__ import annotations

import time
from typing import Any

import pytest

from mvdirector.config import ProjectConfig
from mvdirector.errors import LLMError, LLMUnavailableError
from mvdirector.models import (
    AudioSlice,
    Character,
    Framing,
    Manifest,
    PropDesign,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.planning import glitch_guard, planner, prompts


def _shot(
    shot_id: str = "s001",
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    duration: float = 3.0,
    still_prompt: str = "Medium shot of a performer standing beside a sunlit brick wall.",
    motion_prompt: str = "Smooth lateral tracking glide as the performer strides forward.",
    allow_cuts: bool = False,
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=0.0,
        end=duration,
        num_frames=max(25, int(duration * 24) + 1),
        type=shot_type,
        framing=framing,
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav",
            start=0.0,
            end=duration,
            head_handle=0.0,
        ),
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        allow_cuts=allow_cuts,
    )


def _manifest(
    shots: list[Shot],
    *,
    concept: str = "Urban twilight journey",
    rules: list[str] | None = None,
    props: list[PropDesign] | None = None,
) -> Manifest:
    return Manifest(
        title="Glitch Guard Test",
        duration=sum(s.duration for s in shots) or 4.0,
        fps=24,
        character=Character(name="Alex", appearance="22-year-old vocalist in a denim jacket."),
        visual_bible=VisualBible(
            style="35mm live-action cinema",
            palette="amber and slate blue",
            lighting="warm tungsten key",
            concept=concept,
            rules=rules or [],
            props=props or [],
        ),
        shots=shots,
    )


# ---------------------------------------------------------------------------
# 1. Deterministic glitch rule detection + negative boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shot_kwargs", "expected_rule"),
    [
        (
            {"motion_prompt": "Fast 360-degree orbit spinning around the performer on stage."},
            "unreliable_camera_move",
        ),
        (
            {"motion_prompt": "Sudden whip pan left and crash zoom toward the doorway."},
            "unreliable_camera_move",
        ),
        (
            {"motion_prompt": "Camera flies through the glass window into the next room."},
            "unreliable_camera_move",
        ),
        (
            {"motion_prompt": "Hard cut to a close view, then dissolves into dusk."},
            "single_take_cut_cue",
        ),
        (
            {"motion_prompt": "Rapid time-lapse of clouds crossing the rooftop."},
            "single_take_cut_cue",
        ),
        (
            {"still_prompt": "Medium close-up of the singer sipping coffee from a ceramic mug."},
            "eating_drinking_physics",
        ),
        (
            {"motion_prompt": "The performer pours wine into a tall glass while smiling."},
            "eating_drinking_physics",
        ),
        (
            {"still_prompt": "Medium shot looking into the mirror while fixing a collar."},
            "mirror_reflection_drift",
        ),
        (
            {"motion_prompt": "The tall window shatters into shards across the dark floor."},
            "violent_impact_shatter",
        ),
        (
            {"motion_prompt": "Her wool jacket morphs into a glowing silver cloak mid-stride."},
            "midclip_morph_transform",
        ),
        (
            {
                "shot_type": ShotType.LIPSYNC,
                "framing": Framing.CLOSE_UP,
                "motion_prompt": "The vocalist turns away from the camera and covers her mouth.",
            },
            "lipsync_mouth_obstruction",
        ),
        (
            {
                "duration": 2.8,
                "motion_prompt": (
                    "She stands up, then walks to the window, next opens the latch, "
                    "and finally steps onto the balcony."
                ),
            },
            "multi_step_action_cramming",
        ),
    ],
)
def test_lint_shot_glitches_flags_known_failure_modes(
    shot_kwargs: dict[str, Any],
    expected_rule: str,
) -> None:
    shot = _shot(**shot_kwargs)
    findings = glitch_guard.lint_shot_glitches(shot)
    rule_ids = {f.rule_id for f in findings}
    assert expected_rule in rule_ids, f"Expected {expected_rule}, got {findings}"
    for f in findings:
        assert f.reason.strip()
        assert f.rewrite_guidance.strip()


@pytest.mark.parametrize(
    "shot_kwargs",
    [
        # Clean coherent cinematography
        {
            "still_prompt": "Medium shot of a singer holding a steaming mug at chest height.",
            "motion_prompt": "Smooth slow push-in as steam curls past warm tungsten light.",
        },
        # Negated glitch phrases must NOT false-trigger
        {
            "motion_prompt": (
                "Single continuous take with no whip pans, without cuts, no time-lapse, "
                "and never turns away from the camera."
            ),
            "shot_type": ShotType.LIPSYNC,
        },
        # allow_cuts=True permits montage / cut wording
        {
            "allow_cuts": True,
            "motion_prompt": "Rapid montage with hard cuts between stage angles.",
        },
        # Turning away is allowed on non-lipsync PERFORMANCE shots
        {
            "shot_type": ShotType.PERFORMANCE,
            "motion_prompt": (
                "Performer turns away from the camera and walks toward the exit light."
            ),
        },
        # Metaphorical wording & long >=4s clip are not false-flagged
        {
            "duration": 4.5,
            "still_prompt": "Close-up of candlelight as orange flames eat the edge of blank paper.",
            "motion_prompt": (
                "She leans forward, then lifts her chin, next exhales softly, "
                "finally smiling toward the skylight."
            ),
        },
    ],
)
def test_lint_shot_glitches_avoids_false_positives(shot_kwargs: dict[str, Any]) -> None:
    shot = _shot(**shot_kwargs)
    assert glitch_guard.lint_shot_glitches(shot) == []


def test_mirror_rule_exempts_intentional_mirror_motif_but_not_no_mirror_rules() -> None:
    shot = _shot(still_prompt="Medium close-up of the singer looking into the mirror.")

    # Negative rule ("No mirrors") must NOT be mistaken for a mirror motif
    m_banned = _manifest([shot], rules=["Never place mirrors or mirror reflections in frame."])
    assert any(
        f.rule_id == "mirror_reflection_drift"
        for f in glitch_guard.lint_manifest_glitches(m_banned)
    )

    # Intentional mirror prop / concept exempts the mirror rule
    m_motif = _manifest(
        [shot],
        concept="A hallway of antique mirrors exploring fractured memory.",
        props=[PropDesign(id="hand_mirror", name="Silver Mirror", description="Cracked glass.")],
    )
    assert glitch_guard.lint_manifest_glitches(m_motif) == []


# ---------------------------------------------------------------------------
# 2. Selective batched LLM rewrite + graceful error handling
# ---------------------------------------------------------------------------


def test_guard_manifest_glitches_skips_llm_when_clean_and_rewrites_only_flagged() -> None:
    clean_shot = _shot("s001")
    glitch_shot = _shot(
        "s002",
        still_prompt="Medium close-up of the vocalist standing on a quiet wooden dock.",
        motion_prompt="Fast 360-degree orbit as the railing shatters into shards.",
    )
    manifest_clean = _manifest([clean_shot])

    class _RecordingLLM:
        def __init__(self, reply_shots: list[dict[str, str]] | None = None) -> None:
            self.calls: list[str] = []
            self._reply_shots = reply_shots or []

        def complete_json(
            self,
            *,
            system: str,
            content: list[dict[str, Any]],
            schema: type[Any],
            **_kwargs: Any,
        ) -> Any:
            text = "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
            self.calls.append(text)
            return schema.model_validate({"shots": self._reply_shots})

    # Clean manifest -> zero LLM calls
    llm_zero = _RecordingLLM()
    report_clean = glitch_guard.guard_manifest_glitches(manifest_clean, llm=llm_zero)  # type: ignore[arg-type]
    assert report_clean.findings == []
    assert report_clean.rewritten_shot_ids == []
    assert llm_zero.calls == []

    # Mixed manifest -> 1 LLM call containing ONLY s002, preserving untouched still_prompt
    orig_still = glitch_shot.still_prompt
    llm_fix = _RecordingLLM(
        reply_shots=[
            {
                "id": "s002",
                "still_prompt": "SHOULD NOT OVERWRITE UNFLAGGED STILL",
                "motion_prompt": (
                    "Smooth 25-degree lateral tracking arc as mist and warm light drift "
                    "across the weathered dock railing."
                ),
            }
        ]
    )
    manifest_mixed = _manifest([clean_shot, glitch_shot])
    report = glitch_guard.guard_manifest_glitches(manifest_mixed, llm=llm_fix)  # type: ignore[arg-type]
    assert len(llm_fix.calls) == 1
    assert "s001" not in llm_fix.calls[0]
    assert "s002" in llm_fix.calls[0]
    assert "HOW TO REWRITE:" in llm_fix.calls[0]
    assert report.rewritten_shot_ids == ["s002"]
    assert report.remaining_findings == []
    assert glitch_shot.still_prompt == orig_still
    assert "lateral tracking arc" in glitch_shot.motion_prompt


def test_guard_manifest_glitches_batches_and_handles_offline_or_llm_errors() -> None:
    # 10 flagged shots -> 2 batches (8 + 2)
    flagged = [
        _shot(f"s{i:03d}", motion_prompt="Whip pan right into a rapid crash zoom.")
        for i in range(1, 11)
    ]
    manifest = _manifest(flagged)

    # Offline (llm=None) returns findings cleanly without mutating prompts
    offline = glitch_guard.guard_manifest_glitches(manifest, llm=None)
    assert len(offline.findings) == 10
    assert offline.rewritten_shot_ids == []
    assert len(offline.remaining_findings) == 10

    # LLM errors fail soft and keep original prompts intact
    class _FailingLLM:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc
            self.calls = 0

        def complete_json(self, **_kwargs: Any) -> Any:
            self.calls += 1
            raise self._exc

    err_llm = _FailingLLM(LLMError("transient timeout"))
    err_report = glitch_guard.guard_manifest_glitches(manifest, llm=err_llm)  # type: ignore[arg-type]
    assert err_llm.calls == 2
    assert err_report.rewritten_shot_ids == []
    assert len(err_report.remaining_findings) == 10

    unavail_llm = _FailingLLM(LLMUnavailableError("offline"))
    unavail_report = glitch_guard.guard_manifest_glitches(manifest, llm=unavail_llm)  # type: ignore[arg-type]
    assert unavail_report.rewritten_shot_ids == []


# ---------------------------------------------------------------------------
# 3. Layer 1 SHOTS_SYSTEM prevention + planner integration
# ---------------------------------------------------------------------------


def test_direct_shots_invokes_glitch_guard_and_reconciles_rewritten_prompts() -> None:
    shot = _shot("s001", shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP)
    manifest = _manifest([shot])
    calls: list[str] = []

    class _DirectorThenFixLLM:
        def complete_json(
            self,
            *,
            system: str,
            content: list[dict[str, Any]],
            schema: type[Any],
            **_kwargs: Any,
        ) -> Any:
            calls.append(system)
            if len(calls) == 1:
                return schema.model_validate(
                    {
                        "shots": [
                            {
                                "id": "s001",
                                "type": "lipsync",
                                "framing": "close_up",
                                "setting": "Stage",
                                "camera_angle": "eye-level frontal",
                                "camera_side": "center",
                                "still_prompt": (
                                    "Close-up of Alex singing under warm tungsten stage light."
                                ),
                                "motion_prompt": (
                                    "Sudden whip pan left as Alex turns away from the camera."
                                ),
                            }
                        ]
                    }
                )
            return schema.model_validate(
                {
                    "shots": [
                        {
                            "id": "s001",
                            "still_prompt": (
                                "Close-up of Alex singing under warm tungsten stage light."
                            ),
                            "motion_prompt": (
                                "Gentle push-in as Alex sings expressively toward the lens."
                            ),
                        }
                    ]
                }
            )

    planner._direct_shots(
        manifest,
        ProjectConfig(),
        _DirectorThenFixLLM(),  # type: ignore[arg-type]
    )
    assert len(calls) == 2
    assert "whip pan" not in manifest.shots[0].motion_prompt.lower()
    assert "turns away" not in manifest.shots[0].motion_prompt.lower()
    assert glitch_guard.lint_manifest_glitches(manifest) == []


# ---------------------------------------------------------------------------
# 4. Adversarial / ReDoS guard
# ---------------------------------------------------------------------------


def test_glitch_guard_resists_redos_on_pathological_inputs() -> None:
    pathological = (
        "no " + "whip " * 20 + "360 " * 15 + "mirror " * 15 + "then " + "x" * 120 + " "
    ) * 40
    assert len(pathological) > 15_000
    shot = _shot(
        shot_type=ShotType.LIPSYNC,
        duration=2.5,
        still_prompt=pathological,
        motion_prompt=pathological,
    )
    t0 = time.process_time()
    glitch_guard.lint_shot_glitches(shot)
    elapsed = time.process_time() - t0
    assert elapsed < 2.0, f"Glitch linter took too long: {elapsed:.3f}s"


@pytest.mark.parametrize(
    ("duration", "motion_prompt"),
    [
        # 2 sequence connectors (= 3 sequential steps) inside <= 4.0s
        (
            3.8,
            "He steps to the window, then reaches for the latch before turning toward the hallway.",
        ),
        # Timestamped sub-beat split inside <= 4.0s
        (
            3.3,
            "0-1.6s: she draws a slow breath gazing at the door. "
            "1.6-3.3s: she turns deliberately toward the lens as light warms.",
        ),
        (
            4.0,
            "0-2.0s: slow dolly forward through mist. 2.0-4.0s: performer spins and leaps.",
        ),
        # Two distinct camera moves stacked in one <= 4.0s clip
        (
            3.5,
            "A smooth crane rise and pull-back as the performer lowers both hands.",
        ),
        (
            4.0,
            "Slow push-in toward the guitarist while the camera pans right across the amp.",
        ),
    ],
)
def test_short_clip_beat_budget_flags_overpacked_2_to_4s_directions(
    duration: float, motion_prompt: str
) -> None:
    shot = _shot(duration=duration, motion_prompt=motion_prompt)
    findings = glitch_guard.lint_shot_glitches(shot)
    rule_ids = {f.rule_id for f in findings}
    assert "multi_step_action_cramming" in rule_ids
    match = next(f for f in findings if f.rule_id == "multi_step_action_cramming")
    assert "ONE continuous camera move" in match.rewrite_guidance
    assert "ONE primary subject action" in match.rewrite_guidance


@pytest.mark.parametrize(
    ("duration", "motion_prompt", "allow_cuts"),
    [
        # Single gentle 'then' transition with 1 camera move is clean
        (3.2, "Slow push-in as the vocalist draws a quiet breath, then sings warmly.", False),
        # Single lateral glide with subject walking is 1 camera move + 1 action
        (3.8, "Smooth lateral glide alongside the dancer striding across the wet plaza.", False),
        # Head/chin tilting up or prop pulling back must not be misread as a second camera move
        (
            3.5,
            "Slow dolly push-in as the vocalist lifts her chin, head tilting upward toward light.",
            False,
        ),
        (
            3.7,
            "A slow push-in tightens on her hands as she tugs the rope and feels it "
            "pull back taut.",
            False,
        ),
        # Negated second camera move must not false-flag
        (3.5, "Gentle pull-back with no push-in as embers drift upward.", False),
        # Longer >= 4.5s clips may use two timestamped phases
        (
            4.8,
            "0-2.4s: slow push-in as the pianist plays softly. "
            "2.4-4.8s: she lifts her gaze to the skylight.",
            False,
        ),
        # allow_cuts=True montage clips are exempt
        (
            3.0,
            "0-1.5s: slow push-in. 1.5-3.0s: crane up and pan right.",
            True,
        ),
        # Ultra-short <= 1.5s single instantaneous beat stays clean across diverse styles
        (0.9, "Her palm shoves the metal door open in one sharp burst.", False),
        (1.0, "He snaps his head sideways as rain sprays off his collar.", False),
        (1.2, "Camera holds low as sparks burst across the dark stage.", False),
        (1.4, "The drummer strikes the cymbal as haze rolls across the risers.", False),
        # Negated mid-clip / slow-dolly phrases must not false-flag on ultra-short clips
        (1.0, "Single crisp recoil with no mid-clip stops and no slow dolly move.", False),
        # "the moment of ..." is a noun phrase, not a reactive sequential trigger
        (1.1, "Holds the moment of impact as confetti erupts through the floodlights.", False),
        # Spatial "next to", adjectival "the next ...", and "back then" must not false-flag
        (0.9, "She turns sharply next to the wet brick archway.", False),
        (1.0, "He strikes the next chord hard as strobe light flashes.", False),
        (1.2, "She gazes toward the harbor just like back then in winter.", False),
    ],
)
def test_short_clip_beat_budget_avoids_false_positives(
    duration: float, motion_prompt: str, allow_cuts: bool
) -> None:
    shot = _shot(duration=duration, motion_prompt=motion_prompt, allow_cuts=allow_cuts)
    assert glitch_guard.lint_shot_glitches(shot) == []


def test_ultra_short_clip_regexes_resist_redos() -> None:
    """Adversarial repetitive strings across all short-clip regexes remain linear-time."""
    adversarial = (
        "slow steady forward " * 250
        + "within the first " * 250
        + "the instant " * 250
        + "next to " * 250
        + "." * 3000
    )
    shot = _shot(duration=0.9, motion_prompt=adversarial)
    t0 = time.process_time()
    findings = glitch_guard.lint_shot_glitches(shot)
    elapsed = time.process_time() - t0
    assert any(f.rule_id == "multi_step_action_cramming" for f in findings)
    assert elapsed < 1.0, f"Short-clip linter took too long on adversarial input: {elapsed:.3f}s"


@pytest.mark.parametrize(
    ("duration", "motion_prompt"),
    [
        # Single sequential "then" on <= 1.5s clip cannot execute two beats cleanly
        (0.9, "She lowers her guitar, then spins toward the spotlights."),
        # Temporal-phase / reactive split phrasing on ultra-short clip
        (
            1.0,
            "Two bystanders step inward within the first half of the clip. "
            "The instant she steps back, the runner whips his head toward the alley.",
        ),
        (1.3, "Halfway through, the spotlights drop and the crowd leaps forward."),
        (1.4, "As soon as the train passes, the traveler bolts across the platform."),
        # Word / sentence bloat on <= 1.5s clip
        (
            0.8,
            "The vocalist leans forward against the microphone stand. Her right hand grips the "
            "collar tightly. Behind her the brass section steps into formation while golden haze "
            "sweeps steadily across the wooden floorboards.",
        ),
        # Contradictory extended slow camera travel on <= 1.2s clip
        (0.9, "Slow steady forward dolly push across the tiled hallway."),
        # Two temporal splits even on a 2.5s clip
        (
            2.5,
            "Within the first half of the clip the curtain falls; "
            "the instant the light clears, the soloist vaults onto the riser.",
        ),
    ],
)
def test_ultra_short_clip_flags_sequential_splits_bloat_and_slow_travel(
    duration: float, motion_prompt: str
) -> None:
    shot = _shot(duration=duration, motion_prompt=motion_prompt)
    findings = glitch_guard.lint_shot_glitches(shot)
    rule_ids = {f.rule_id for f in findings}
    assert "multi_step_action_cramming" in rule_ids
    match = next(f for f in findings if f.rule_id == "multi_step_action_cramming")
    assert "ONE continuous camera move" in match.rewrite_guidance
    assert "ONE primary subject action" in match.rewrite_guidance


def test_planner_system_prompts_state_one_camera_move_and_one_action_budget() -> None:
    assert "ONE clean typed move" in prompts.SHOTS_SYSTEM
    assert "ONE continuous physical action" in prompts.SHOTS_SYSTEM
    assert "short_clip=true" in prompts.SHOTS_SYSTEM
    assert "motion_action <= 25 words" in prompts.VISUAL_SHOTS_SYSTEM
    assert "short_clip=true" in prompts.VISUAL_SHOTS_SYSTEM
