# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression and boundary tests for framing reconciliation,
borderline oversize face-cap softening, proactive blank-surface prompt cues,
and static-camera living-motion / fast static-clip retry escalation."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from PIL import Image

from mvdirector.config import QCConfig, RetryConfig, VideoConfig
from mvdirector.models import (
    AssetKind,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    Framing,
    Manifest,
    PropDesign,
    QCReport,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.qc import vision
from mvdirector.qc.faces import Face
from mvdirector.qc.image import ImageQC
from mvdirector.qc.vision import VisionJudge, VisionVerdict
from mvdirector.retry import RetryPolicy


def _make_shot(
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.MEDIUM,
    still_prompt: str = "Medium shot of a vocalist standing on a quiet wooden stage.",
    motion_prompt: str = "Gentle swaying while singing on the beat.",
    setting: str = "Harbor Stage",
    props: list[str] | None = None,
    allow_cuts: bool = False,
) -> Shot:
    return Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        num_frames=97,
        type=shot_type,
        framing=framing,
        setting=setting,
        props=props or [],
        audio_slice=AudioSlice(
            path="assets/audio/s001.wav",
            start=0.0,
            end=4.0,
            head_handle=0.0,
        ),
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        allow_cuts=allow_cuts,
    )


def _make_manifest(
    shot: Shot,
    *,
    style: str = "35mm cinematic realism",
    rules: list[str] | None = None,
    exclusions: list[str] | None = None,
    settings: list[SetDesign] | None = None,
    props: list[PropDesign] | None = None,
    appearance: str = "Adult vocalist with dark curly hair wearing a charcoal wool coat.",
) -> Manifest:
    return Manifest(
        title="Generalized Test Track",
        duration=12.0,
        fps=24,
        visual_bible=VisualBible(
            style=style,
            palette="warm amber and deep slate blue",
            lighting="soft practical tungsten lamps",
            rules=rules or [],
            exclusions=exclusions or [],
            settings=settings
            or [
                SetDesign(name="Harbor Stage", description="Weathered timber stage by calm water.")
            ],
            props=props or [],
        ),
        character=Character(name="Lead", appearance=appearance),
        shots=[shot],
    )


class _FixedFaces:
    def __init__(self, faces: list[Face]) -> None:
        self._faces = faces

    def faces(self, _img: object) -> list[Face]:
        return list(self._faces)


class _CountingVision:
    disabled_reason = None

    def __init__(self, verdict: VisionVerdict) -> None:
        self._verdict = verdict
        self.calls = 0

    def judge(self, *_args: object, **_kwargs: object) -> VisionVerdict:
        self.calls += 1
        return self._verdict


def _save_frame(path: Path) -> Path:
    Image.new("RGB", (1280, 704), (40, 45, 50)).save(path)
    return path


# ---------------------------------------------------------------------------
# 1. Non-wide framing reconciliation across prompt, QC, and motion composition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("planned", "still_prompt", "expected"),
    [
        (
            Framing.CLOSE_UP,
            "Chest-up medium-close view of the singer leaning beside a rain-streaked window.",
            Framing.MEDIUM_CLOSE,
        ),
        (
            Framing.CLOSE_UP,
            "Medium close-up portrait of a violinist tuning beneath amber stage bulbs.",
            Framing.MEDIUM_CLOSE,
        ),
        (
            Framing.CLOSE_UP,
            "Low-angle medium view of a percussionist standing on an open concrete terrace.",
            Framing.MEDIUM,
        ),
        (
            Framing.CLOSE_UP,
            "Waist-up portrait of a guitarist stepping into shafts of dusty afternoon sun.",
            Framing.MEDIUM,
        ),
        (
            Framing.MEDIUM,
            "Framed from just above her head to her collarbone, singing into a condenser mic.",
            Framing.MEDIUM_CLOSE,
        ),
        (
            Framing.MEDIUM,
            "Head-and-shoulders framing of a solo pianist looking toward the camera.",
            Framing.MEDIUM_CLOSE,
        ),
        (
            Framing.MEDIUM,
            "Chest-up view of a vocalist silhouetted lightly by warm side lamps.",
            Framing.MEDIUM_CLOSE,
        ),
        # Negative boundaries: keep planned framing when prompt matches or negates another framing
        (
            Framing.CLOSE_UP,
            "Close-up portrait of the singer, framed tightly from the upper chest up.",
            Framing.CLOSE_UP,
        ),
        (
            Framing.CLOSE_UP,
            "Portrait framed tightly to the collarbone (not chest-up), eyes locked on camera.",
            Framing.CLOSE_UP,
        ),
        (
            Framing.CLOSE_UP,
            "Intimate portrait rather than a medium shot, soft shadows across the cheekbones.",
            Framing.CLOSE_UP,
        ),
        (
            Framing.MEDIUM,
            "Medium shot of the vocalist singing calmly beside an upright piano.",
            Framing.MEDIUM,
        ),
        (
            Framing.MEDIUM,
            "The singer stands beneath frosted skylights as evening fog drifts past.",
            Framing.MEDIUM,
        ),
        # Existing WIDE priority preserved
        (
            Framing.CLOSE_UP,
            "Wide establishing view across an empty courtyard with the singer far in the distance.",
            Framing.WIDE,
        ),
        (
            Framing.MEDIUM,
            "Overhead wide shot of a dancer standing in the center of a tiled atrium.",
            Framing.WIDE,
        ),
    ],
)
def test_effective_shot_framing_reconciles_non_wide_and_preserves_boundaries(
    planned: Framing,
    still_prompt: str,
    expected: Framing,
) -> None:
    shot = _make_shot(shot_type=ShotType.LIPSYNC, framing=planned, still_prompt=still_prompt)
    assert prompts.effective_shot_framing(shot, still_prompt) is expected


def test_compose_still_and_motion_and_vision_spec_follow_reconciled_framing(
    tmp_path: Path,
) -> None:
    # CLOSE_UP metadata + chest-up medium-close prose -> MEDIUM_CLOSE everywhere
    shot_mc = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still_prompt=(
            "Chest-up medium-close view of the vocalist singing under soft tungsten lamps."
        ),
        motion_prompt="Subtle shoulder sway while singing naturally toward the camera.",
    )
    manifest_mc = _make_manifest(shot_mc)
    still_mc = prompts.compose_still_prompt(manifest_mc, shot_mc)
    motion_mc = prompts.compose_motion_prompt(manifest_mc, shot_mc)
    spec_mc = VisionJudge.specification(shot_mc, manifest_mc)

    assert prompts.CLOSE_UP_SIZE_ANCHOR not in still_mc
    assert motion_mc.strip()
    assert "Framing: medium_close" in spec_mc

    # ImageQC accepts a 24% face height (below CLOSE_UP's 30% min, valid for MEDIUM_CLOSE)
    frame_path = _save_frame(tmp_path / "mc.png")
    qc = ImageQC(QCConfig(), VideoConfig(), _FixedFaces([Face(0.24, confidence=0.95)]), None)
    rep_mc = qc.evaluate(frame_path, shot_mc, manifest_mc, None, expected_size=(1280, 704))
    ff_mc = next(c for c in rep_mc.checks if c.name == "face_framing")
    assert ff_mc.status is CheckStatus.PASSED

    # MEDIUM metadata + head-to-collarbone prose -> MEDIUM_CLOSE so 34% face height passes
    shot_med_tight = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM,
        still_prompt=(
            "Framed from just above his head to his collarbone, singing in warm lamp light."
        ),
    )
    manifest_med_tight = _make_manifest(shot_med_tight)
    qc_34 = ImageQC(QCConfig(), VideoConfig(), _FixedFaces([Face(0.34, confidence=0.95)]), None)
    rep_34 = qc_34.evaluate(
        frame_path, shot_med_tight, manifest_med_tight, None, expected_size=(1280, 704)
    )
    ff_34 = next(c for c in rep_34.checks if c.name == "face_framing")
    assert ff_34.status is CheckStatus.PASSED


# ---------------------------------------------------------------------------
# 2. Borderline oversize face_framing softening on WIDE / MEDIUM / MEDIUM_CLOSE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("framing", "marginal_frac", "severe_frac"),
    [
        (Framing.WIDE, 0.125, 0.16),
        (Framing.MEDIUM, 0.27, 0.33),
        (Framing.MEDIUM_CLOSE, 0.49, 0.56),
    ],
)
def test_borderline_oversize_face_framing_softens_only_when_vision_passes(
    tmp_path: Path,
    framing: Framing,
    marginal_frac: float,
    severe_frac: float,
) -> None:
    frame_path = _save_frame(tmp_path / f"{framing.value}.png")
    prompt_by_framing = {
        Framing.WIDE: "Wide establishing shot of a performer standing on a quiet boardwalk.",
        Framing.MEDIUM: "Medium waist-up shot of a singer standing beside a wooden table.",
        Framing.MEDIUM_CLOSE: "Chest-up medium close-up of a vocalist in warm side light.",
    }
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE if framing is Framing.WIDE else ShotType.LIPSYNC,
        framing=framing,
        still_prompt=prompt_by_framing[framing],
    )
    manifest = _make_manifest(shot)

    # Without Vision QC -> stays hard=True
    qc_no_vis = ImageQC(
        QCConfig(), VideoConfig(), _FixedFaces([Face(marginal_frac, confidence=0.95)]), None
    )
    rep_no_vis = qc_no_vis.evaluate(frame_path, shot, manifest, None, expected_size=(1280, 704))
    ff_no_vis = next(c for c in rep_no_vis.checks if c.name == "face_framing")
    assert ff_no_vis.status is CheckStatus.FAILED and ff_no_vis.hard is True

    # With Vision QC passing both spec & artifacts -> softens to hard=False
    pass_vis = _CountingVision(
        VisionVerdict(spec_match=0.88, artifact_free=0.90, character_match=0.86)
    )
    qc_pass = ImageQC(
        QCConfig(),
        VideoConfig(),
        _FixedFaces([Face(marginal_frac, confidence=0.95)]),
        pass_vis,  # type: ignore[arg-type]
    )
    rep_pass = qc_pass.evaluate(frame_path, shot, manifest, None, expected_size=(1280, 704))
    ff_pass = next(c for c in rep_pass.checks if c.name == "face_framing")
    assert pass_vis.calls == 1
    assert ff_pass.status is CheckStatus.FAILED and ff_pass.hard is False
    assert rep_pass.passed is True

    # With Vision QC failing spec_match -> remains hard=True
    fail_spec_vis = _CountingVision(
        VisionVerdict(
            spec_match=0.40,
            artifact_free=0.90,
            character_match=0.86,
            issues=["framing too tight"],
        )
    )
    qc_fail_spec = ImageQC(
        QCConfig(),
        VideoConfig(),
        _FixedFaces([Face(marginal_frac, confidence=0.95)]),
        fail_spec_vis,  # type: ignore[arg-type]
    )
    rep_fail_spec = qc_fail_spec.evaluate(
        frame_path, shot, manifest, None, expected_size=(1280, 704)
    )
    ff_fail_spec = next(c for c in rep_fail_spec.checks if c.name == "face_framing")
    assert ff_fail_spec.status is CheckStatus.FAILED and ff_fail_spec.hard is True

    # Severe oversize above multiplier cap -> fast-fails BEFORE calling Vision QC
    severe_vis = _CountingVision(
        VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
    )
    qc_severe = ImageQC(
        QCConfig(),
        VideoConfig(),
        _FixedFaces([Face(severe_frac, confidence=0.95)]),
        severe_vis,  # type: ignore[arg-type]
    )
    rep_severe = qc_severe.evaluate(frame_path, shot, manifest, None, expected_size=(1280, 704))
    ff_severe = next(c for c in rep_severe.checks if c.name == "face_framing")
    assert ff_severe.status is CheckStatus.FAILED and ff_severe.hard is True
    assert severe_vis.calls == 0


def test_undersized_and_closeup_oversize_face_framing_never_soften(tmp_path: Path) -> None:
    frame_path = _save_frame(tmp_path / "bounds.png")
    pass_vis = _CountingVision(
        VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
    )

    # Undersized MEDIUM (0.05 < 0.08) fast-fails without calling Vision QC
    shot_med = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM,
        still_prompt="Medium waist-up shot of a singer on stage.",
    )
    rep_small = ImageQC(
        QCConfig(),
        VideoConfig(),
        _FixedFaces([Face(0.05, confidence=0.95)]),
        pass_vis,  # type: ignore[arg-type]
    ).evaluate(frame_path, shot_med, _make_manifest(shot_med), None, expected_size=(1280, 704))
    ff_small = next(c for c in rep_small.checks if c.name == "face_framing")
    assert ff_small.status is CheckStatus.FAILED and ff_small.hard is True
    assert pass_vis.calls == 0

    # Oversize CLOSE_UP (0.96 > max) fast-fails without calling Vision QC
    shot_cu = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up portrait of a vocalist under dim amber lamps.",
    )
    rep_cu = ImageQC(
        QCConfig(),
        VideoConfig(),
        _FixedFaces([Face(0.96, confidence=0.95)]),
        pass_vis,  # type: ignore[arg-type]
    ).evaluate(frame_path, shot_cu, _make_manifest(shot_cu), None, expected_size=(1280, 704))
    ff_cu = next(c for c in rep_cu.checks if c.name == "face_framing")
    assert ff_cu.status is CheckStatus.FAILED and ff_cu.hard is True
    assert pass_vis.calls == 0


# ---------------------------------------------------------------------------
# 3. Proactive affirmative blank / non-linguistic surface cues (no-text policy)
# ---------------------------------------------------------------------------


def test_forbids_text_or_logo_helpers_are_shared_between_prompts_and_vision() -> None:
    assert vision._forbids_text_or_logo is prompts.forbids_text_or_logo
    assert vision._QUOTED_DIEGETIC_TEXT_RE is prompts._QUOTED_DIEGETIC_TEXT_RE


# ---------------------------------------------------------------------------
# 4. Fast static-clip retry escalation
# ---------------------------------------------------------------------------


def test_retry_policy_escalates_static_temporal_failure_directly_to_rewrite() -> None:
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        motion_prompt="Locked tripod hold. Subtle breath.",
    )
    policy = RetryPolicy(RetryConfig(), project_seed=42, llm=None)

    # Hard temporal "clip is almost static" jumps straight to REWRITE_PROMPT on attempt 2
    shot.video.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=100,
            prompt="p",
            qc=QCReport(
                passed=False,
                score=0.40,
                checks=[
                    CheckResult(
                        name="temporal",
                        status=CheckStatus.FAILED,
                        hard=True,
                        score=0.0,
                        detail="clip is almost static",
                        fix_hint="Add clear continuous subject motion so the clip does not freeze.",
                    )
                ],
            ),
        )
    )
    plan2 = policy.prepare(shot, AssetKind.VIDEO)
    assert plan2.strategy is RetryStrategy.REWRITE_PROMPT
    assert "Add clear continuous subject motion" in shot.video.prompt_override

    # Attempt 3 (after REWRITE_PROMPT already tried) falls back cleanly to NEW_SEED
    shot.video.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.REWRITE_PROMPT,
            seed=plan2.seed,
            prompt=shot.video.prompt_override,
            qc=shot.video.attempts[0].qc,
        )
    )
    plan3 = policy.prepare(shot, AssetKind.VIDEO)
    assert plan3.strategy is RetryStrategy.NEW_SEED

    # Flicker / jump-cut temporal failures still try NEW_SEED first
    for detail in ("severe flicker detected", "abrupt scene change mid-clip"):
        other_shot = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
        other_shot.video.attempts.append(
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=101,
                prompt="p",
                qc=QCReport(
                    passed=False,
                    score=0.35,
                    checks=[
                        CheckResult(
                            name="temporal",
                            status=CheckStatus.FAILED,
                            hard=True,
                            score=0.0,
                            detail=detail,
                        )
                    ],
                ),
            )
        )
        assert policy.prepare(other_shot, AssetKind.VIDEO).strategy is RetryStrategy.NEW_SEED


# ---------------------------------------------------------------------------
# 5. Adversarial / ReDoS stress tests
# ---------------------------------------------------------------------------


def test_new_framing_and_surface_regexes_resist_redos_on_pathological_inputs() -> None:
    shot_cu = _make_shot(framing=Framing.CLOSE_UP)
    shot_med = _make_shot(framing=Framing.MEDIUM)
    pathological = (
        "open " + "crimson-gold " * 20 + "not " * 10 + "medium " * 15 + "no " + "x" * 120 + " "
    ) * 40
    assert len(pathological) > 10_000

    t0 = time.process_time()
    prompts.effective_shot_framing(shot_cu, pathological, secondary_text=pathological)
    prompts.effective_shot_framing(shot_med, pathological, secondary_text=pathological)
    prompts.forbids_text_or_logo([pathological], [pathological])
    prompts.has_quoted_diegetic_text(pathological)
    elapsed = time.process_time() - t0
    assert elapsed < 2.0, f"Regex evaluation took too long: {elapsed:.3f}s"
