# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for stylized/non-human QC calibration, prompt preservation, repair routing,
interactive redo attempt budgets, and retry plateau bailout.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mvdirector.config import ProjectConfig, QCConfig, RetryConfig, VideoConfig
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    Framing,
    Manifest,
    QCReport,
    RetryStrategy,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.qc.faces import Face
from mvdirector.qc.image import ImageQC
from mvdirector.qc.vision import _BLIND_AUDITOR_SYSTEM, _SYSTEM, DETAIL_BY_FRAMING, VisionJudge
from mvdirector.retry import RetryPolicy
from mvdirector.review import policy as review_policy


def _make_shot(
    shot_id: str = "s001",
    *,
    start: float = 0.0,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.WIDE,
    still_prompt: str = "The character stands in a candlelit Victorian study.",
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=start + 4.0,
        num_frames=97,
        type=shot_type,
        framing=framing,
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav",
            start=start,
            end=start + 4.0,
            head_handle=0.0,
        ),
        still_prompt=still_prompt,
    )


def _make_manifest(
    shot: Shot,
    *,
    style: str = "Handcrafted stop-motion felt puppet aesthetic",
    name: str = "The Auditor",
    appearance: str = (
        "Felt puppet with button eyes behind a black felt domino mask, "
        "charcoal double-breasted wool coat with brass buttons."
    ),
) -> Manifest:
    return Manifest(
        title="Puppet Song",
        duration=30.0,
        fps=24,
        character=Character(name=name, appearance=appearance),
        visual_bible=VisualBible(style=style, palette="Warm amber and charcoal", lighting="Soft"),
        shots=[shot],
    )


def _save_still(path: Path, size: tuple[int, int] = (640, 360)) -> Path:
    Image.new("RGB", size, (24, 24, 32)).save(path)
    return path


class _CountingFaces:
    def __init__(self, responses: dict[tuple[int, int], list[Face]]) -> None:
        self._responses = responses
        self.calls: list[tuple[int, int]] = []

    def faces(self, image: np.ndarray) -> list[Face]:
        key = (int(image.shape[1]), int(image.shape[0]))
        self.calls.append(key)
        return list(self._responses.get(key, []))


def test_stylized_puppet_wide_shot_scales_max_face_fraction_and_softens_borderline_oversize(
    tmp_path: Path,
) -> None:
    img_path = _save_still(tmp_path / "wide.png")
    shot = _make_shot(framing=Framing.WIDE)
    puppet_manifest = _make_manifest(shot)
    human_manifest = _make_manifest(
        shot,
        style="35mm live-action cinema",
        name="The Singer",
        appearance="Woman in her 30s wearing a charcoal overcoat.",
    )

    # 16% face height in a wide shot passes for stylized puppet (scaled max 20%),
    # while still failing hard for a realistic human (default max 10%).
    analyzer_16 = _CountingFaces({(640, 360): [Face(0.16, confidence=0.95)]})
    qc = ImageQC(QCConfig(), VideoConfig(), analyzer_16, None)

    puppet_rep = qc.evaluate(img_path, shot, puppet_manifest, None, expected_size=(640, 360))
    puppet_framing = next(c for c in puppet_rep.checks if c.name == "face_framing")
    assert puppet_framing.status is CheckStatus.PASSED

    human_rep = qc.evaluate(img_path, shot, human_manifest, None, expected_size=(640, 360))
    human_framing = next(c for c in human_rep.checks if c.name == "face_framing")
    assert human_framing.status is CheckStatus.FAILED and human_framing.hard

    # 24% face height (>20%, <=27%) is a soft failure for stylized puppet with style-neutral hint.
    qc_24 = ImageQC(
        QCConfig(),
        VideoConfig(),
        _CountingFaces({(640, 360): [Face(0.24, confidence=0.95)]}),
        None,
    )
    rep_24 = qc_24.evaluate(img_path, shot, puppet_manifest, None, expected_size=(640, 360))
    framing_24 = next(c for c in rep_24.checks if c.name == "face_framing")
    assert framing_24.status is CheckStatus.FAILED
    assert not framing_24.hard
    assert framing_24.fix_hint is not None
    assert "realistic human scale" not in framing_24.fix_hint.lower()

    # 30% face height (>27%) still hard-fails even for stylized puppets.
    qc_30 = ImageQC(
        QCConfig(),
        VideoConfig(),
        _CountingFaces({(640, 360): [Face(0.30, confidence=0.95)]}),
        None,
    )
    rep_30 = qc_30.evaluate(img_path, shot, puppet_manifest, None, expected_size=(640, 360))
    framing_30 = next(c for c in rep_30.checks if c.name == "face_framing")
    assert framing_30.status is CheckStatus.FAILED and framing_30.hard


def test_puppet_or_masked_character_skips_missing_face_on_both_performance_and_lipsync(
    tmp_path: Path,
) -> None:
    img_path = _save_still(tmp_path / "shot.png")
    qc = ImageQC(QCConfig(), VideoConfig(), _CountingFaces({}), None)

    for shot_type in (ShotType.PERFORMANCE, ShotType.LIPSYNC):
        shot = _make_shot(shot_type=shot_type, framing=Framing.MEDIUM_CLOSE)
        manifest = _make_manifest(shot)
        rep = qc.evaluate(img_path, shot, manifest, None, expected_size=(640, 360))
        face_present = next(c for c in rep.checks if c.name == "face_present")
        assert face_present.status is CheckStatus.SKIPPED


def test_reference_sheet_face_probe_skips_unrecognizable_character_and_caches(
    tmp_path: Path,
) -> None:
    shot_img = _save_still(tmp_path / "shot.png", (640, 360))
    ref_img = _save_still(tmp_path / "ref.png", (512, 512))
    shot = _make_shot(shot_type=ShotType.LIPSYNC, framing=Framing.MEDIUM)
    # No stylized/puppet keywords in text; only the reference probe reveals detector failure.
    manifest = _make_manifest(
        shot,
        style="Experimental matte diorama",
        name="Nocturne",
        appearance="Figure in a dark charcoal double-breasted coat.",
    )

    analyzer_no_ref_face = _CountingFaces({})
    qc = ImageQC(QCConfig(), VideoConfig(), analyzer_no_ref_face, None)

    rep1 = qc.evaluate(
        shot_img, shot, manifest, None, reference_image=ref_img, expected_size=(640, 360)
    )
    rep2 = qc.evaluate(
        shot_img, shot, manifest, None, reference_image=ref_img, expected_size=(640, 360)
    )
    assert next(c for c in rep1.checks if c.name == "face_present").status is CheckStatus.SKIPPED
    assert next(c for c in rep2.checks if c.name == "face_present").status is CheckStatus.SKIPPED
    # Reference image (512x512) was probed only once across both shot evaluations.
    assert analyzer_no_ref_face.calls.count((512, 512)) == 1

    # When the reference image DOES have a detectable face, missing face on the shot still fails.
    analyzer_with_ref_face = _CountingFaces({(512, 512): [Face(0.35, confidence=0.95)]})
    qc_strict = ImageQC(QCConfig(), VideoConfig(), analyzer_with_ref_face, None)
    rep_strict = qc_strict.evaluate(
        shot_img, shot, manifest, None, reference_image=ref_img, expected_size=(640, 360)
    )
    strict_present = next(c for c in rep_strict.checks if c.name == "face_present")
    assert strict_present.status is CheckStatus.FAILED and strict_present.hard


def test_wide_shot_preserves_domino_mask_and_stylized_proportions_while_rear_view_scrubs() -> None:
    desc = "Black felt domino mask over button eyes, subtle freckles on cheeks, dark wool coat."
    wide_kept = prompts.scrub_frontal_facial_details(desc, preserve_accessories=True)
    assert "domino mask" in wide_kept.lower()
    assert "freckles" not in wide_kept.lower()

    rear_scrubbed = prompts.scrub_frontal_facial_details(desc, preserve_accessories=False)
    assert "domino mask" not in rear_scrubbed.lower()

    shot = _make_shot(framing=Framing.WIDE)
    manifest = _make_manifest(shot)
    composed = prompts.compose_still_prompt(manifest, shot)
    assert "domino mask" in composed.lower()
    assert "7.5 heads tall" not in composed.lower()
    assert "locked character reference sheet" in composed.lower()


def test_can_repair_still_allows_wardrobe_character_drift_but_blocks_identity_collapse() -> None:
    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=42, llm=None)

    def _state_with_char_score(score: float) -> AssetState:
        return AssetState(
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path="assets/stills/s001_a1.png",
                    qc=QCReport(
                        passed=False,
                        score=0.55,
                        checks=[
                            CheckResult(
                                name="vision_spec",
                                status=CheckStatus.FAILED,
                                hard=True,
                                score=0.45,
                            ),
                            CheckResult(
                                name="vision_character",
                                status=CheckStatus.FAILED,
                                hard=True,
                                score=score,
                            ),
                        ],
                    ),
                )
            ]
        )

    assert policy.can_repair_still(_state_with_char_score(0.35)) is True
    assert policy.can_repair_still(_state_with_char_score(0.15)) is False


def test_retry_policy_plateau_detection_waits_for_full_ladder_then_bails_out() -> None:
    cfg = RetryConfig(
        strategies=[
            RetryStrategy.NEW_SEED,
            RetryStrategy.REWRITE_PROMPT,
            RetryStrategy.ADJUST_PARAMS,
        ]
    )
    policy = RetryPolicy(cfg, project_seed=7, llm=None)

    def _failed_attempt(num: int, strategy: RetryStrategy, score: float, check: str) -> Attempt:
        return Attempt(
            number=num,
            strategy=strategy,
            seed=num,
            prompt="p",
            path=f"a{num}.png",
            qc=QCReport(
                passed=False,
                score=score,
                checks=[CheckResult(name=check, status=CheckStatus.FAILED, hard=True, score=score)],
            ),
        )

    # Before ADJUST_PARAMS has been tried, not plateaued.
    state = AssetState(
        attempts=[
            _failed_attempt(1, RetryStrategy.INITIAL, 0.50, "vision_spec"),
            _failed_attempt(2, RetryStrategy.REWRITE_PROMPT, 0.50, "vision_spec"),
            _failed_attempt(3, RetryStrategy.NEW_SEED, 0.51, "vision_spec"),
        ]
    )
    assert policy.is_plateaued(state) is False

    # Once ADJUST_PARAMS runs and stalls on the same hard check (<0.03 gain), plateau triggers.
    state.attempts.append(_failed_attempt(4, RetryStrategy.ADJUST_PARAMS, 0.52, "vision_spec"))
    assert policy.is_plateaued(state) is True

    # If the score meaningfully improved (>= 0.03), keep retrying.
    improving = AssetState(
        attempts=[
            *state.attempts[:-1],
            _failed_attempt(4, RetryStrategy.ADJUST_PARAMS, 0.58, "vision_spec"),
        ]
    )
    assert policy.is_plateaued(improving) is False


def test_review_policy_reject_supports_bounded_interactive_attempts() -> None:
    cfg = ProjectConfig()
    shot = _make_shot(start=0.0)  # Inside opening window -> default budget is 6 (4 + 2).
    shot.still.attempts.append(
        Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p", path="a1.png")
    )
    manifest = _make_manifest(shot)

    review_policy.reject(manifest, shot.id, "Fix mask", AssetKind.STILL, cfg, attempts=2)
    assert shot.still.attempts_allowed == 3  # 1 existing + 2 interactive attempts (not 1 + 6)
    assert shot.video.attempts_allowed == cfg.attempt_budget(shot.start)

    with pytest.raises(ValueError, match="positive integer"):
        review_policy.reject(manifest, shot.id, "Fix mask", AssetKind.STILL, cfg, attempts=0)


def test_vision_prompts_cover_stylized_proportions_severity_tiers_and_prop_text() -> None:
    assert "severity tiers" in _SYSTEM.lower()
    assert "stylized, animated, puppet" in _SYSTEM.lower()
    assert "soft illegible ink strokes" in _SYSTEM.lower()
    assert "stylized, animated, puppet" in _BLIND_AUDITOR_SYSTEM.lower()
    assert "tiny buttons" in DETAIL_BY_FRAMING[Framing.WIDE].lower()

    shot = _make_shot(framing=Framing.WIDE)
    manifest = _make_manifest(shot)
    spec = VisionJudge.specification(shot, manifest)
    assert "Stylized/non-human character" in spec


def test_shot_runner_bails_out_on_plateau_before_burning_opening_bonus_attempts(
    project, analysis, tmp_path: Path, sample_png: bytes
) -> None:
    from mvdirector.comfy.client import ComfyClient
    from mvdirector.generation import reference
    from mvdirector.generation.runner import RunBudget, ShotRunner, load_templates
    from mvdirector.planning.planner import build_manifest
    from mvdirector.qc.factory import QualityGates
    from tests.conftest import FakeComfy

    project.config.video.max_clip_seconds = 4.0
    project.config.planning.opening_seconds = 10.0  # Opening shot gets 4 + 2 = 6 attempts.
    project.config.retry.in_place_repair = False
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(sample_png)
    reference.lock_reference(project, manifest, portrait)
    project.save_manifest(manifest)

    shot = manifest.shots[0]
    assert shot.still.attempts_allowed == 6

    class _FlatFailGate:
        def evaluate(self, *args, **kwargs) -> QCReport:
            return QCReport(
                passed=False,
                score=0.45,
                checks=[
                    CheckResult(
                        name="vision_spec",
                        status=CheckStatus.FAILED,
                        hard=True,
                        score=0.45,
                        detail="persistent spec conflict",
                    )
                ],
            )

    fake = FakeComfy(png=sample_png, mp4=b"video")
    comfy = ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)
    gates = QualityGates(image=_FlatFailGate(), video=_FlatFailGate(), face_analyzer=None)
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    runner = ShotRunner(project, manifest, comfy, gates, policy, templates, RunBudget(20))

    runner.run([AssetKind.STILL], shot_ids=[shot.id])

    # Stopped at 4 attempts once all strategies were tried and QC plateaued (did not burn 5 & 6).
    assert shot.still.status is AssetStatus.EXHAUSTED
    assert len(shot.still.attempts) == 4


def test_qa_audit_regressions_false_positives_duets_cache_bounds_and_edge_cases(
    tmp_path: Path,
) -> None:
    import concurrent.futures

    # 1. Live-action human in a "plush velvet coat" or "cartoon t-shirt" must NOT trigger
    # stylized proportion relaxation or skip face_present.
    human_appearance = "Woman in her 20s wearing a plush velvet coat and cartoon graphic t-shirt."
    assert not prompts.has_stylized_proportions("35mm live-action cinema", human_appearance)

    img_path = _save_still(tmp_path / "shot.png")
    human_shot = _make_shot(shot_type=ShotType.LIPSYNC, framing=Framing.MEDIUM_CLOSE)
    human_manifest = _make_manifest(
        human_shot,
        style="35mm live-action cinema",
        name="Maya",
        appearance=human_appearance,
    )
    qc_empty = ImageQC(QCConfig(), VideoConfig(), _CountingFaces({}), None)
    rep_human = qc_empty.evaluate(
        img_path, human_shot, human_manifest, None, expected_size=(640, 360)
    )
    fp_human = next(c for c in rep_human.checks if c.name == "face_present")
    assert fp_human.status is CheckStatus.FAILED and fp_human.hard

    # 2. Hybrid duet (human + felt puppet co-singer): detecting only 1 face defers cleanly to
    # Vision QC instead of hard-failing "only 1 face detected".
    duet_shot = Shot(
        id="s002",
        index=1,
        start=4.0,
        end=8.0,
        num_frames=97,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        characters=["human_lead", "puppet_co"],
        singers=["human_lead", "puppet_co"],
        audio_slice=AudioSlice(path="assets/audio/s002.wav", start=4.0, end=8.0, head_handle=0.0),
        still_prompt="Both singers perform together.",
    )
    duet_manifest = Manifest(
        title="Hybrid Duet",
        duration=30.0,
        fps=24,
        characters={
            "human_lead": Character(name="Alex", appearance="Man in a black suit."),
            "puppet_co": Character(
                name="Buttons", appearance="Felt puppet with button eyes and domino mask."
            ),
        },
        visual_bible=VisualBible(style="Live-action hybrid", palette="Warm", lighting="Stage"),
        shots=[duet_shot],
    )
    qc_one = ImageQC(
        QCConfig(),
        VideoConfig(),
        _CountingFaces({(640, 360): [Face(0.25, confidence=0.95)]}),
        None,
    )
    rep_duet = qc_one.evaluate(img_path, duet_shot, duet_manifest, None, expected_size=(640, 360))
    assert (
        next(c for c in rep_duet.checks if c.name == "face_present").status is CheckStatus.SKIPPED
    )

    # 3. Reference face cache stays bounded under concurrent access and ignores broken symlinks
    # and corrupt image files.
    refs = [_save_still(tmp_path / f"ref_{i}.png", (32, 32)) for i in range(270)]
    qc_stress = ImageQC(QCConfig(), VideoConfig(), _CountingFaces({}), None)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(
            pool.map(
                lambda p: qc_stress.evaluate(
                    img_path,
                    human_shot,
                    human_manifest,
                    None,
                    reference_image=p,
                    expected_size=(640, 360),
                ),
                refs,
            )
        )
    assert len(qc_stress._ref_face_cache) <= 256

    broken_link = tmp_path / "broken.png"
    broken_link.symlink_to(tmp_path / "missing.png")
    corrupt_ref = tmp_path / "corrupt.png"
    corrupt_ref.write_bytes(b"not-a-valid-png")
    for bad_ref in (broken_link, corrupt_ref):
        rep_bad = qc_stress.evaluate(
            img_path,
            human_shot,
            human_manifest,
            None,
            reference_image=bad_ref,
            expected_size=(640, 360),
        )
        assert (
            next(c for c in rep_bad.checks if c.name == "face_present").status is CheckStatus.FAILED
        )

    # 4. Single-strategy RetryConfig waits at least 3 attempts before plateauing, and bool
    # attempts is rejected by review_policy.reject.
    policy_one = RetryPolicy(
        RetryConfig(strategies=[RetryStrategy.NEW_SEED]), project_seed=1, llm=None
    )
    two_fails = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                path="a1.png",
                qc=QCReport(
                    passed=False,
                    score=0.45,
                    checks=[
                        CheckResult(
                            name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.45
                        )
                    ],
                ),
            ),
            Attempt(
                number=2,
                strategy=RetryStrategy.NEW_SEED,
                seed=2,
                prompt="p",
                path="a2.png",
                qc=QCReport(
                    passed=False,
                    score=0.45,
                    checks=[
                        CheckResult(
                            name="vision_spec", status=CheckStatus.FAILED, hard=True, score=0.45
                        )
                    ],
                ),
            ),
        ]
    )
    assert policy_one.is_plateaued(two_fails) is False

    cfg = ProjectConfig()
    with pytest.raises(ValueError, match="positive integer"):
        review_policy.reject(
            human_manifest, human_shot.id, "Fix", AssetKind.STILL, cfg, attempts=True
        )  # type: ignore[arg-type]
