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
    assert "stylized proportions" in composed.lower()
    assert "captured mid-action with natural weight shift" in composed.lower()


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


def test_strict_no_text_audit_respects_exclusions_and_quoted_signage() -> None:
    from mvdirector.qc.vision import format_scoring_calibration

    shot = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up of an open worn notebook on a wooden desk.",
    )
    manifest_ban = _make_manifest(shot)
    manifest_ban.visual_bible.exclusions = ["text", "logo"]
    spec_ban = VisionJudge.specification(shot, manifest_ban)
    assert "Strict no-text / no-logo audit" in spec_ban

    # Without text/logo exclusions (including watermark-only), the strict audit block is not added.
    manifest_default = _make_manifest(shot)
    manifest_default.visual_bible.exclusions = ["smoke", "watermark"]
    manifest_default.visual_bible.rules = []
    assert "Strict no-text / no-logo audit" not in VisionJudge.specification(shot, manifest_default)

    # Explicit quoted diegetic signage in the shot prompt suppresses the strict no-text block.
    sign_shot = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        still_prompt='Medium view of a weathered cafe sign reading "OPEN" in warm rain.',
    )
    assert "Strict no-text / no-logo audit" not in VisionJudge.specification(
        sign_shot, manifest_ban
    )

    # Dynamic polish band sits strictly above active cutoffs (no straddling 0.70).
    cal_70 = format_scoring_calibration({"spec_match": 0.70})
    assert "0.72-0.82" in cal_70
    cal_80 = format_scoring_calibration({"spec_match": 0.80})
    assert "0.82-0.84" in cal_80


def test_silhouette_staging_hygiene_and_character_match_without_rim_lit_false_positive() -> None:
    assert prompts.is_silhouette_prompt("stands as a still rim-lit silhouette beside the hearth")
    # Bare "rim-lit pose" must NOT be treated as a dark silhouette.
    assert not prompts.is_silhouette_prompt("stands in a poised rim-lit pose facing the lens")

    sil_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="Wide shot: protagonist stands as a rim-lit silhouette beside the desk.",
    )
    manifest = _make_manifest(sil_shot)
    sil_spec = VisionJudge.specification(sil_shot, manifest)
    assert "Silhouette staging:" in sil_spec
    assert "NEVER penalize shadowed or darkened facial tone" in sil_spec

    composed_sil = prompts.compose_still_prompt(manifest, sil_shot)
    assert "Silhouette lighting:" in composed_sil
    assert "button eyes" not in composed_sil.lower()

    rim_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up in a poised rim-lit pose looking toward the camera.",
    )
    manifest_rim = _make_manifest(rim_shot)
    assert "Silhouette staging:" not in VisionJudge.specification(rim_shot, manifest_rim)
    assert "Silhouette lighting:" not in prompts.compose_still_prompt(manifest_rim, rim_shot)


def test_headroom_anchors_broll_setting_trim_and_style_neutral_prompt_cue() -> None:
    # Realistic close-up without headroom request keeps CLOSE_UP_SIZE_ANCHOR verbatim.
    real_shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up of the singer under warm streetlamp light.",
    )
    real_manifest = _make_manifest(
        real_shot,
        style="35mm live-action cinema",
        appearance="Woman in her late twenties with dark wavy hair.",
    )
    real_composed = prompts.compose_still_prompt(
        real_manifest,
        real_shot,
        prompt_cue="Photorealistic cinematic composition with explicit lighting.",
    )
    assert real_composed.startswith(prompts.CLOSE_UP_SIZE_ANCHOR)
    assert "Photorealistic cinematic composition" in real_composed

    # Realistic close-up WITH upper-third rule switches to headroom-preserving anchor.
    real_manifest.visual_bible.rules = ["Keep clean empty negative space in the upper third."]
    headroom_composed = prompts.compose_still_prompt(real_manifest, real_shot)
    assert headroom_composed.startswith(prompts.CLOSE_UP_HEADROOM_ANCHOR)
    assert prompts.CLOSE_UP_SIZE_ANCHOR not in headroom_composed

    # Stylized puppet close-up uses headroom anchor and strips leading "Photorealistic".
    puppet_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up portrait looking toward the lens.",
    )
    puppet_manifest = _make_manifest(puppet_shot)
    puppet_composed = prompts.compose_still_prompt(
        puppet_manifest,
        puppet_shot,
        prompt_cue="Photorealistic cinematic composition with explicit lighting.",
    )
    assert puppet_composed.startswith(prompts.CLOSE_UP_HEADROOM_ANCHOR)
    assert "Photorealistic cinematic composition" not in puppet_composed
    assert "Cinematic composition with explicit lighting." in puppet_composed

    # MEDIUM_CLOSE b-roll trims verbose setting description to first sentence; MEDIUM preserves it.
    from mvdirector.models import SetDesign

    mc_broll = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="Medium-close of a small brass bell.",
    )
    med_broll = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        still_prompt="Medium tabletop view of a glowing candle.",
    )
    puppet_manifest.visual_bible.settings = [
        SetDesign(
            name=mc_broll.setting,
            description="Dark walnut desktop in candlelight. Five extra props sit across the desk.",
            movement="Static.",
        )
    ]
    mc_composed = prompts.compose_still_prompt(puppet_manifest, mc_broll)
    assert "Dark walnut desktop in candlelight" in mc_composed
    assert "Five extra props" not in mc_composed
    assert "Five extra props" in prompts.compose_still_prompt(puppet_manifest, med_broll)


def test_planner_reconciles_closeup_head_to_collarbone_on_wide_shots() -> None:
    from mvdirector.planning.planner import _reconcile_tight_framing_prompt

    wide_text = (
        "Wide shot at eye level, centered and framed from just above the head to the collarbone."
    )
    fixed_wide = _reconcile_tight_framing_prompt(wide_text, Framing.WIDE, shows_singer=True)
    assert "collarbone" not in fixed_wide.lower()
    assert "full-body" in fixed_wide.lower()

    # CLOSE_UP keeps the close-up phrase untouched.
    cu_text = "Close-up framed from just above the head to the collarbone."
    assert _reconcile_tight_framing_prompt(cu_text, Framing.CLOSE_UP, shows_singer=True) == cu_text


def test_structural_defect_skips_in_place_repair_and_rewrite_preserves_prop_scale() -> None:
    from mvdirector.qc.common import vision_checks
    from mvdirector.qc.vision import VisionVerdict

    # Defect scope normalization & float-only metrics check.
    v_struct = VisionVerdict(
        spec_match=0.45,
        artifact_free=0.80,
        character_match=None,
        issues=["Framing is straight-on rather than the requested side three-quarter angle."],
        fix="Frame from a side three-quarter angle.",
        defect_scope="STRUCTURAL",  # type: ignore[arg-type]
    )
    assert v_struct.defect_scope == "structural"
    assert (
        VisionVerdict(
            spec_match=0.9,
            artifact_free=0.9,
            defect_scope="unknown",  # type: ignore[arg-type]
        ).defect_scope
        is None
    )

    class _StubJudge:
        disabled_reason = None

        def judge(self, *args, **kwargs):
            return v_struct

    broll = _make_shot(shot_type=ShotType.BROLL, framing=Framing.MEDIUM)
    manifest = _make_manifest(broll)
    checks = vision_checks(_StubJudge(), [], broll, manifest, AssetKind.STILL, 0.5, 0.4)  # type: ignore[arg-type]
    spec_check = next(c for c in checks if c.name == "vision_spec")
    assert spec_check.metrics.get("structural_defect") == 1.0

    # Structural failures skip REPAIR_STILL; localized failures still allow REPAIR_STILL.
    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=7, llm=None)
    structural_state = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                path="a1.png",
                qc=QCReport(passed=False, score=0.5, checks=[spec_check]),
            )
        ]
    )
    assert policy.can_repair_still(structural_state) is False

    localized_state = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                path="a1.png",
                qc=QCReport(
                    passed=False,
                    score=0.5,
                    checks=[
                        CheckResult(
                            name="vision_spec",
                            status=CheckStatus.FAILED,
                            hard=True,
                            score=0.5,
                            detail="Page shows faux Latin words instead of blank paper.",
                        )
                    ],
                ),
            )
        ]
    )
    assert policy.can_repair_still(localized_state) is True

    # Fallback structural keyword guard also blocks repair when defect_scope wasn't emitted.
    angle_state = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                path="a1.png",
                qc=QCReport(
                    passed=False,
                    score=0.6,
                    checks=[
                        CheckResult(
                            name="vision_spec",
                            status=CheckStatus.FAILED,
                            hard=True,
                            score=0.6,
                            detail=(
                                "Framing is a direct front-facing view rather than the specified "
                                "side three-quarter angle."
                            ),
                        )
                    ],
                ),
            )
        ]
    )
    assert policy.can_repair_still(angle_state) is False

    # Rewrite passes prop scale context and silhouette invariant to the LLM.
    captured_requests: list[str] = []

    class _CaptureLLM:
        def complete_json(self, *, system, content, schema):
            captured_requests.append(content[0]["text"])
            return schema(prompt="Rewritten affirmative wide silhouette prompt.")

    sil_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="Wide shot: protagonist stands as a dark silhouette holding a small ledger.",
    )
    sil_shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path="a1.png",
            qc=QCReport(
                passed=False,
                score=0.5,
                checks=[
                    CheckResult(
                        name="vision_spec",
                        status=CheckStatus.FAILED,
                        hard=True,
                        score=0.5,
                        detail="Character is front-lit instead of dark silhouette.",
                        metrics={"structural_defect": 1.0},
                    )
                ],
            ),
        )
    )
    rewrite_policy = RetryPolicy(
        RetryConfig(in_place_repair=True),
        project_seed=7,
        llm=_CaptureLLM(),  # type: ignore[arg-type]
    )
    plan = rewrite_policy.prepare(
        sil_shot,
        AssetKind.STILL,
        can_repair=True,
        prop_context=("Partly Burnt Ledger: small handheld 6 cm by 8 cm bound ledger",),
    )
    assert plan.strategy is RetryStrategy.REWRITE_PROMPT
    assert captured_requests
    assert "6 cm by 8 cm" in captured_requests[0]
    assert "dark/rim-lit silhouette" in captured_requests[0]


def test_repair_still_uses_affirmative_fix_for_exclusion_text_issues(
    project, analysis, tmp_path: Path, sample_png: bytes
) -> None:
    from mvdirector.comfy.client import ComfyClient
    from mvdirector.generation import reference
    from mvdirector.generation.runner import RunBudget, ShotRunner, load_templates
    from mvdirector.planning.planner import build_manifest
    from mvdirector.qc.factory import QualityGates
    from tests.conftest import FakeComfy

    project.config.llm.enabled = False
    project.config.retry.in_place_repair = True
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(sample_png)
    reference.lock_reference(project, manifest, portrait)
    shot = manifest.shots[0]
    still_path = project.root / "assets" / "stills" / f"{shot.id}_a01.png"
    still_path.parent.mkdir(parents=True, exist_ok=True)
    still_path.write_bytes(sample_png)
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path=str(still_path.relative_to(project.root)),
            qc=QCReport(
                passed=False,
                score=0.5,
                checks=[
                    CheckResult(
                        name="vision_spec",
                        status=CheckStatus.FAILED,
                        hard=True,
                        score=0.5,
                        detail="Ledger shows simulated cursive handwriting and faux Latin words.",
                        fix_hint=(
                            "Replace the page markings with plain blank cream paper and sparse "
                            "vertical red tally strokes."
                        ),
                    )
                ],
            ),
        )
    )
    shot.still.status = AssetStatus.PENDING
    project.save_manifest(manifest)

    class _PassGate:
        def evaluate(self, *args, **kwargs) -> QCReport:
            return QCReport(passed=True, score=0.9, checks=[])

    fake = FakeComfy(png=sample_png, mp4=b"video")
    comfy = ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)
    gates = QualityGates(image=_PassGate(), video=_PassGate(), face_analyzer=None)
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    runner = ShotRunner(project, manifest, comfy, gates, policy, templates, RunBudget(10))
    runner.run([AssetKind.STILL], shot_ids=[shot.id])

    repaired = shot.still.attempts[-1]
    assert repaired.strategy is RetryStrategy.REPAIR_STILL
    assert "Apply ONLY this edit: Replace the page markings" in repaired.prompt
    assert "simulated cursive handwriting" not in repaired.prompt


def test_observe_first_verdict_and_lipsync_severity_tiers() -> None:
    from mvdirector.qc.common import vision_checks
    from mvdirector.qc.vision import VisionVerdict

    # observed_summary must be the first field so VLM writes factual inventory before scoring.
    assert next(iter(VisionVerdict.model_fields)) == "observed_summary"
    assert "observed_summary" in _SYSTEM
    assert "relaxed closed" in _SYSTEM.lower()
    assert "wrong/severely malformed focal prop geometry" in _SYSTEM.lower()
    assert "extra deformed/unrequested humanoid" in _SYSTEM.lower()

    broll = _make_shot(shot_type=ShotType.BROLL, framing=Framing.WIDE)
    manifest = _make_manifest(broll)

    class _JudgeWith:
        disabled_reason = None

        def __init__(self, verdict: VisionVerdict) -> None:
            self._v = verdict

        def judge(self, *args, **kwargs) -> VisionVerdict:
            return self._v

    # Strictly below threshold still hard-fails (WB-14 invariant) with fallback detail;
    # null observed_summary from flaky LLMs coerces cleanly to "".
    assert (
        VisionVerdict(
            observed_summary=None,  # type: ignore[arg-type]
            spec_match=0.9,
            artifact_free=0.9,
        ).observed_summary
        == ""
    )
    verdict = VisionVerdict(
        observed_summary="One coupe on wet asphalt, minor artifact.",
        spec_match=0.80,
        artifact_free=0.68,
        issues=[],
    )
    checks = vision_checks(
        _JudgeWith(verdict),  # type: ignore[arg-type]
        [],
        broll,
        manifest,
        AssetKind.STILL,
        0.70,
        0.70,
        spec_hard_min=0.70,
    )
    art = next(c for c in checks if c.name == "vision_artifacts")
    assert art.status is CheckStatus.FAILED
    assert "below threshold 0.70" in art.detail


def test_face_framing_display_rounding_tolerance_and_fallback_wardrobe_sheet(
    tmp_path: Path,
) -> None:
    from mvdirector.models import ReferenceSet, WardrobeState
    from mvdirector.qc.faces import Face

    img_path = tmp_path / "frame.png"
    Image.new("RGB", (1280, 704), (30, 30, 30)).save(img_path)
    shot = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.WIDE)
    manifest = _make_manifest(
        shot,
        style="35mm nocturnal realism",
        appearance="Woman in her mid-twenties with short dark hair.",
    )

    class _FixedFace:
        def __init__(self, frac: float) -> None:
            self._frac = frac

        def faces(self, _img: object) -> list[Face]:
            return [Face(self._frac, confidence=0.95)]

    # 10.2% (rounds to "10%" against 10% cap) passes; without Vision QC, 11.72% still hard-fails.
    qc_edge = ImageQC(QCConfig(), VideoConfig(), _FixedFace(0.102), None)
    rep_edge = qc_edge.evaluate(img_path, shot, manifest, None, expected_size=(1280, 704))
    assert next(c for c in rep_edge.checks if c.name == "face_framing").status is CheckStatus.PASSED

    qc_big = ImageQC(QCConfig(), VideoConfig(), _FixedFace(0.1172), None)
    rep_big = qc_big.evaluate(img_path, shot, manifest, None, expected_size=(1280, 704))
    f_big = next(c for c in rep_big.checks if c.name == "face_framing")
    assert f_big.status is CheckStatus.FAILED and f_big.hard is True

    # When Vision QC passes both spec & artifacts on a WIDE shot, marginal 11.72% softens to
    # hard=False, while severe >14% scale collapse (15%) remains hard=True.
    from mvdirector.qc.vision import VisionVerdict

    class _PassVision:
        disabled_reason = None

        def judge(self, *_args: object, **_kwargs: object) -> VisionVerdict:
            return VisionVerdict(spec_match=0.82, artifact_free=0.85, character_match=0.84)

    qc_vis_soft = ImageQC(QCConfig(), VideoConfig(), _FixedFace(0.1172), _PassVision())  # type: ignore[arg-type]
    rep_vis_soft = qc_vis_soft.evaluate(img_path, shot, manifest, None, expected_size=(1280, 704))
    f_vis_soft = next(c for c in rep_vis_soft.checks if c.name == "face_framing")
    assert f_vis_soft.status is CheckStatus.FAILED and f_vis_soft.hard is False

    qc_vis_big = ImageQC(QCConfig(), VideoConfig(), _FixedFace(0.15), _PassVision())  # type: ignore[arg-type]
    rep_vis_big = qc_vis_big.evaluate(img_path, shot, manifest, None, expected_size=(1280, 704))
    f_vis_big = next(c for c in rep_vis_big.checks if c.name == "face_framing")
    assert f_vis_big.status is CheckStatus.FAILED and f_vis_big.hard is True

    # Secondary wardrobe state without its own locked sheet triggers face/hair-only ref guidance.
    char = manifest.shot_character(shot)
    char.wardrobe = [
        WardrobeState(id="jacket_on", description="Black bomber jacket over tank top."),
        WardrobeState(id="tank_only", description="Charcoal ribbed tank top and dark jeans."),
    ]
    char.references = {"jacket_on": ReferenceSet(sheet="assets/ref.png", panels={"front": "f.png"})}
    shot_w2 = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="Overhead high oblique view kneeling on wet asphalt.",
    )
    shot_w2.wardrobe = "tank_only"
    composed_w2 = prompts.compose_still_prompt(manifest, shot_w2)
    assert "Chest-up medium close-up shot" not in composed_w2
    assert "keep ONLY the character's face and hair" in composed_w2
    spec_w2 = VisionJudge.specification(shot_w2, manifest)
    assert "Reference wardrobe note:" in spec_w2


def test_preflight_stopwords_ignore_rim_and_pulse_and_wide_skips_reference_face(
    tmp_path: Path,
) -> None:
    from mvdirector.generation.preflight import lint_reference_coverage
    from tests.test_dual_panel_consistency import (
        _make_project_and_manifest,
        _make_runner,
        _make_template,
    )

    shots = [
        {
            "id": f"s00{i}",
            "section": f"Section {i}",
            "setting": "Hall",
            "still_prompt": "A sharp cyan rim catches the wall as a magenta pulse sweeps across.",
            "motion_prompt": "A faint sliver and wedge of light shift slowly.",
        }
        for i in range(1, 5)
    ]
    findings = lint_reference_coverage({"visual_bible": {}, "shots": shots})
    flagged_nouns = {f.noun for f in findings}
    assert "rim" not in flagged_nouns
    assert "pulse" not in flagged_nouns
    assert "sliver" not in flagged_nouns
    assert "wedge" not in flagged_nouns

    # Wide and silhouette shots skip attaching macro reference_face into reference_image_2.
    proj, manifest, shot = _make_project_and_manifest(tmp_path)
    tpl = _make_template(
        tmp_path,
        "dual_generic",
        {
            "reference_image": [{"node": "10", "field": "image"}],
            "reference_image_2": [{"node": "11", "field": "image"}],
        },
    )
    runner = _make_runner(proj, manifest, tpl)
    shot.framing = Framing.WIDE
    wide_refs = runner._still_reference_paths(shot, plate=None)
    assert [role for _, role, _ in wide_refs] == ["reference_image"]

    shot.framing = Framing.MEDIUM
    shot.type = ShotType.PERFORMANCE
    shot.still_prompt = "Medium shot: character stands as a dark silhouette against neon glow."
    sil_refs = runner._still_reference_paths(shot, plate=None)
    assert [role for _, role, _ in sil_refs] == ["reference_image"]

    # Expanded structural repair checks block reversed facing and wardrobe state mismatches.
    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=1, llm=None)
    for detail in (
        "Character is framed directly from behind instead of front-facing.",
        "Wardrobe state mismatch: bomber jacket worn instead of tank top.",
        "The hero prop wind-up toy soldier is missing from the conveyor belt.",
    ):
        st = AssetState(
            attempts=[
                Attempt(
                    number=1,
                    strategy=RetryStrategy.INITIAL,
                    seed=1,
                    prompt="p",
                    path="a1.png",
                    qc=QCReport(
                        passed=False,
                        score=0.55,
                        checks=[
                            CheckResult(
                                name="vision_spec",
                                status=CheckStatus.FAILED,
                                hard=True,
                                score=0.55,
                                detail=detail,
                            )
                        ],
                    ),
                )
            ]
        )
        assert policy.can_repair_still(st) is False


def test_third_stopword_vehicle_anatomy_tells_and_missing_wardrobe_states() -> None:
    from mvdirector.generation import preflight, reference
    from mvdirector.models import ReferenceSet, WardrobeState
    from mvdirector.qc.vision import _BLIND_OBSERVER_SYSTEM, _FORENSIC_TELLS_RUBRIC

    # "third" (rule of thirds / upper third / right third) must not be flagged as a prop noun.
    assert "third" in preflight._COVERAGE_STOPWORDS
    cands, _, loose = preflight._extract_noun_candidates(
        "Singer stands in the right third with empty space in the upper third."
    )
    assert "third" not in cands
    assert "third" not in loose

    # Vehicle & anatomical semantic-sanity tells appear in single-pass and blind-observer prompts.
    for prompt_text in (_FORENSIC_TELLS_RUBRIC.lower(), _BLIND_OBSERVER_SYSTEM.lower()):
        assert "mismatched front/rear vehicle lights" in prompt_text
        assert "wrong-side controls" in prompt_text
        assert "twisted backward" in prompt_text

    # missing_used_wardrobe_states returns declared non-base states referenced by singer shots
    # once the character has a locked base reference, preserving first-seen order.
    s1 = _make_shot(shot_type=ShotType.LIPSYNC, framing=Framing.MEDIUM)
    s1.id = "s001"
    s1.wardrobe = "base_jacket"
    s2 = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
    s2.id = "s002"
    s2.wardrobe = "jacket_off"
    s3 = _make_shot(shot_type=ShotType.BROLL, framing=Framing.WIDE)
    s3.id = "s003"
    s3.wardrobe = "unused_on_broll"
    s4 = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.CLOSE_UP)
    s4.id = "s004"
    s4.wardrobe = "shawl_final"

    manifest = _make_manifest(s1)
    manifest.shots = [s1, s2, s3, s4]
    manifest.character.wardrobe = [
        WardrobeState(id="base_jacket", description="Cropped black jacket"),
        WardrobeState(id="jacket_off", description="Sleeveless black top"),
        WardrobeState(id="unused_on_broll", description="Unused coat"),
        WardrobeState(id="shawl_final", description="Charcoal wool shawl"),
    ]
    # Without a locked base sheet, secondary states cannot be edited yet.
    assert reference.missing_used_wardrobe_states(manifest) == []

    # Once base sheet is locked, both used secondary states are reported (excluding b-roll-only).
    manifest.character.references["base_jacket"] = ReferenceSet(
        sheet="assets/ref/base.png", panels={"front": "assets/ref/base_front.png"}
    )
    assert reference.missing_used_wardrobe_states(manifest) == [
        (None, "jacket_off"),
        (None, "shawl_final"),
    ]
    assert reference.missing_used_wardrobe_states(manifest, shot_ids=["s001"]) == []
    assert reference.missing_used_wardrobe_states(manifest, shot_ids=["s004"]) == [
        (None, "shawl_final")
    ]

    # Locking one secondary state removes it from the missing list.
    manifest.character.references["jacket_off"] = ReferenceSet(
        sheet="assets/ref/joff.png", panels={"front": "assets/ref/joff_front.png"}
    )
    assert reference.missing_used_wardrobe_states(manifest) == [(None, "shawl_final")]


def test_rear_view_regex_excludes_backlighting_and_keeps_genuine_rear_views() -> None:
    # Genuine rear-view / OTS staging must still match.
    for rear in (
        "Wide, eye-level rear view, perfectly symmetrical: singer stands facing the wall.",
        "Low-angle wide shot from behind and slightly to the left.",
        "Over her shoulder looking down the dimly lit hall.",
        "Over the witch's shoulder toward the glowing ledger.",
        "Over her left shoulder toward the frosted window.",
        "Subject seen from behind walking down the alley.",
        "Camera behind subject as they face the glowing doorway.",
        "Rear three-quarter angle across the rooftop.",
        "Character stands with back to the camera.",
    ):
        assert prompts.is_rear_view_prompt(rear), rear

    # Backlighting / rim-lighting phrases must NEVER trigger rear-view staging.
    for backlit in (
        "Close-up, eye-level frontal: rim light traces her cheek from behind.",
        "Medium low three-quarter angle: warm candle key from behind left.",
        "Close-up: warm amber candle key from behind her shoulder.",
        "A bright red rim light from behind traces a glowing outline.",
        "Light rims his ears and beard from behind; cool blue snow light fills his face.",
        "Moonlight rims her hair from behind as she gazes into the lens.",
        "Her silhouette is rimmed in cold cyan from behind.",
        "All light comes from behind her as she faces forward.",
    ):
        assert not prompts.is_rear_view_prompt(backlit), backlit


def test_three_quarter_panel_routing_and_stylized_headroom_face_panel_skip(
    tmp_path: Path, sample_png: bytes
) -> None:
    from mvdirector.models import ReferenceSet
    from tests.test_dual_panel_consistency import (
        _make_project_and_manifest,
        _make_runner,
        _make_template,
    )

    assert prompts.is_three_quarter_view_prompt("Medium, low left three-quarter angle.")
    assert prompts.is_three_quarter_view_prompt("Side 3/4 portrait looking toward the doorway.")
    assert prompts.is_three_quarter_view_prompt(
        "Medium three-quarter front portrait by the window."
    )
    assert not prompts.is_three_quarter_view_prompt(
        "Centered frontal view in the lower two-thirds."
    )

    proj, manifest, shot = _make_project_and_manifest(tmp_path)
    ref_dir = proj.root / "assets" / "ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for name in ("front.png", "three_quarter.png", "face.png", "profile.png"):
        (ref_dir / name).write_bytes(sample_png)

    shot.type = ShotType.PERFORMANCE
    shot.framing = Framing.MEDIUM
    shot.still_prompt = "Medium, low left three-quarter angle across the study desk."
    manifest.visual_bible.style = "Stop-motion felt puppet miniature with clean empty upper third."
    manifest.character.appearance = "Hand-stitched felt puppet with button eyes."
    manifest.character.references[shot.wardrobe] = ReferenceSet(
        sheet="assets/ref/sheet.png",
        panels={
            "front": "assets/ref/front.png",
            "three_quarter": "assets/ref/three_quarter.png",
            "profile": "assets/ref/profile.png",
            "face": "assets/ref/face.png",
        },
    )

    single_ref_tpl = _make_template(
        tmp_path,
        "single_ref",
        {"reference_image": [{"node": "10", "field": "image"}]},
    )
    dual_ref_tpl = _make_template(
        tmp_path,
        "dual_ref",
        {
            "reference_image": [{"node": "10", "field": "image"}],
            "reference_image_2": [{"node": "11", "field": "image"}],
        },
    )
    multi_ref_tpl = _make_template(
        tmp_path,
        "multi_ref",
        {
            "reference_image": [{"node": "10", "field": "image"}],
            "reference_three_quarter": [{"node": "11", "field": "image"}],
            "reference_face": [{"node": "12", "field": "image"}],
        },
    )
    runner_single = _make_runner(proj, manifest, single_ref_tpl)

    # 1. Three-quarter performance shot routes primary reference to three_quarter.png
    # and does not duplicate three_quarter.png into reference_three_quarter on multi-ref.
    refs_tq = runner_single._still_reference_paths(shot, plate=None)
    assert [p.name for _, _, p in refs_tq] == ["three_quarter.png"]
    runner_multi = _make_runner(proj, manifest, multi_ref_tpl)
    refs_tq_multi = runner_multi._still_reference_paths(shot, plate=None)
    assert [p.name for _, _, p in refs_tq_multi].count("three_quarter.png") == 1

    # 2. Stylized headroom close-up skips tight y=0 face.png on single-ref (even when
    # closeup_face_panel=True), dual-ref, AND multi-ref.
    proj.config.reference.closeup_face_panel = True
    shot.framing = Framing.CLOSE_UP
    shot.still_prompt = "Close-up frontal portrait with clean empty upper third headroom."
    refs_cu_single = runner_single._still_reference_paths(shot, plate=None)
    assert [p.name for _, _, p in refs_cu_single] == ["front.png"]

    runner_dual = _make_runner(proj, manifest, dual_ref_tpl)
    refs_cu_dual = runner_dual._still_reference_paths(shot, plate=None)
    assert [p.name for _, _, p in refs_cu_dual] == ["front.png"]

    refs_cu_multi = runner_multi._still_reference_paths(shot, plate=None)
    assert "reference_face" not in [role for _, role, _ in refs_cu_multi]

    # 3. Realistic close-up without stylized proportions still uses face.png on single- & dual-ref.
    manifest.visual_bible.style = "35mm live-action cinema"
    manifest.character.appearance = "Woman in her late twenties with dark hair."
    manifest.visual_bible.rules = []
    shot.still_prompt = "Close-up frontal portrait under warm streetlamp."
    refs_real_cu = runner_single._still_reference_paths(shot, plate=None)
    assert [p.name for _, _, p in refs_real_cu] == ["face.png"]
    proj.config.reference.closeup_face_panel = False
    refs_real_cu_dual = runner_dual._still_reference_paths(shot, plate=None)
    assert [p.name for _, _, p in refs_real_cu_dual] == ["front.png", "face.png"]


def test_framing_reconciliation_empty_repair_block_and_fraction_stopwords() -> None:
    from mvdirector.generation import preflight
    from mvdirector.planning.planner import (
        ShotCreative,
        _apply_creative,
        _reconcile_tight_framing_prompt,
    )

    # 1. Adjectival (including hyphenated) bob-to-collarbone crop phrases reconcile on WIDE shots.
    for wide_txt in (
        "Wide shot: character centered from just above her yarn bob to her felt collarbone.",
        "Wide shot: character from just above her shoulder-length bob to her wool-felt collarbone.",
    ):
        fixed_wide = _reconcile_tight_framing_prompt(wide_txt, Framing.WIDE, shows_singer=True)
        assert "collarbone" not in fixed_wide.lower()
        assert "full-body" in fixed_wide.lower()

    # 2. Explicit leading "Wide ..." on non-lipsync CLOSE_UP aligns framing to WIDE
    # and compose_still_prompt never prepends CLOSE_UP_HEADROOM_ANCHOR onto an explicit wide prompt,
    # while "Wide-eyed ..." / "Wide-open ..." MUST NOT be treated as a wide shot!
    assert prompts.is_explicit_wide_prompt("Wide-angle architectural frame.")
    assert not prompts.is_explicit_wide_prompt("Wide-eyed close-up of her face.")
    assert not prompts.is_explicit_wide_prompt("Wide-open mouth singing in close-up.")
    shot = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.CLOSE_UP)
    manifest = _make_manifest(shot)
    creative_wide = ShotCreative(
        id=shot.id,
        type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        setting=shot.setting,
        still_prompt="Wide eye-level architectural frame, character standing tiny on the rug.",
        motion_prompt="Slow dolly push.",
    )
    _apply_creative(
        shot,
        creative_wide,
        manifest.visual_bible,
        lipsync_widest=Framing.MEDIUM,
    )
    assert shot.framing is Framing.WIDE

    # Even if an existing manifest has framing=CLOSE_UP + "Wide ...", no Close-up anchor prepends.
    shot.framing = Framing.CLOSE_UP
    composed = prompts.compose_still_prompt(manifest, shot)
    assert not composed.startswith(prompts.CLOSE_UP_HEADROOM_ANCHOR)
    assert not composed.startswith(prompts.CLOSE_UP_SIZE_ANCHOR)

    # 3. B-roll framing=WIDE paired with "Medium-close macro" aligns to MEDIUM_CLOSE.
    broll = _make_shot(shot_type=ShotType.BROLL, framing=Framing.WIDE)
    creative_macro = ShotCreative(
        id=broll.id,
        type=ShotType.BROLL,
        framing=Framing.WIDE,
        setting=broll.setting,
        still_prompt="Medium-close macro from a low side three-quarter angle on the workbench.",
        motion_prompt="Subtle focus pull.",
    )
    _apply_creative(
        broll,
        creative_macro,
        manifest.visual_bible,
        lipsync_widest=Framing.MEDIUM,
    )
    assert broll.framing is Framing.MEDIUM_CLOSE

    # 4. Empty-issue score-only vision failure must NOT route to no-op repair_still.
    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=1, llm=None)
    empty_state = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                path="a1.png",
                qc=QCReport(
                    passed=False,
                    score=0.68,
                    checks=[
                        CheckResult(
                            name="vision_spec",
                            status=CheckStatus.FAILED,
                            hard=True,
                            score=0.68,
                            detail="vision_spec score 0.68 below threshold 0.70",
                        )
                    ],
                ),
            )
        ]
    )
    assert policy.can_repair_still(empty_state) is False

    # 5. Hyphenated fractional framing words ("two-thirds", "one-third") are ignored by preflight.
    cands, _, loose = preflight._extract_noun_candidates(
        "Subject occupies the lower two-thirds with empty sky in the upper one-third."
    )
    for tok in ("two-third", "two-thirds", "one-third", "third"):
        assert tok not in cands
        assert tok not in loose


def test_run4_silhouette_rear_seat_overhead_and_wide_prompt_decoupling(tmp_path: Path) -> None:
    # 1. Compound silhouette phrases match (including arbitrary adjectives) while plural/crowd or
    # architectural silhouettes never false-match.
    for sil in (
        "Through the side window, she is a dark profile silhouette at the wheel.",
        "She stands as a flat inky-black silhouette in strict side profile.",
        "The small distant woman stands as a solid matte pitch-black silhouette.",
        "Subject stays a crushed black silhouette edged by thin cyan rim light.",
        "He walks into frame as a tall hooded silhouette against the mist.",
        "She pauses in sharp crimson-rimmed silhouette.",
    ):
        assert prompts.is_silhouette_prompt(sil), sil
    for non_sil in (
        "She dances mid-bounce surrounded by backlit crowd silhouettes.",
        "Backlit crowd silhouettes surround her on the dance floor.",
        "Distant backlit silhouettes beyond neon mist.",
        "She stands in front of a dark doorway silhouette.",
        "A backlit skyline silhouette glows behind her face.",
    ):
        assert not prompts.is_silhouette_prompt(non_sil), non_sil

    # 2. Rear-seat & angled behind-camera cues match _REAR_VIEW_RE without catching backlights.
    for rear in (
        "Rear-seat view from slightly above and behind center.",
        "Back-seat angle looking forward through the windshield.",
        "Camera positioned just behind and slightly right of the headrest.",
    ):
        assert prompts.is_rear_view_prompt(rear), rear
    assert not prompts.is_rear_view_prompt("Warm rim light from slightly above and behind left.")

    # 3. Silhouette compose_still_prompt omits front-lit _look colors and overrides Picture 1 note.
    sil_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="Wide symmetrical shot, character stands as a dim backlit silhouette.",
    )
    manifest = _make_manifest(
        sil_shot,
        style="Handmade stop-motion felt puppet miniature",
        appearance="Small felt puppet in a bright crimson wool coat with brass buttons.",
    )
    sil_composed = prompts.compose_still_prompt(
        manifest,
        sil_shot,
        plate_attached=True,
        bound_references=["reference_image", "set_image"],
    )
    assert "ignore its bright studio lighting" in sil_composed
    assert "bright crimson wool coat" not in sil_composed
    assert "one-fifth to one-third of frame height" in sil_composed

    # 4. Non-silhouette wide shot keeps appearance but decouples scale/angle from reference.
    wide_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="High-angle 35-degree wide shot across the rooftop.",
    )
    wide_composed = prompts.compose_still_prompt(
        manifest,
        wide_shot,
        plate_attached=True,
        bound_references=["reference_image", "set_image"],
    )
    assert "match the wide shot's small subject scale and camera angle" in wide_composed
    assert "obeying the shot's exact camera elevation" in wide_composed

    # 5. Overhead camera wide performance shot skips frontal face_present check when no face is
    # detected, while eye-level shots mentioning "overhead lights" or "directly above" do NOT skip.
    assert not prompts.is_overhead_wide_prompt(
        "Wide eye-level shot: overhead fluorescent lights hum directly above her."
    )
    assert prompts.is_overhead_wide_prompt("Bird's-eye view across the courtyard.")
    assert prompts.is_overhead_wide_prompt("Camera positioned directly above the stage.")
    img_path = tmp_path / "overhead.png"
    Image.new("RGB", (1280, 704), (25, 25, 30)).save(img_path)
    overhead_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="Overhead wide shot from the pedestrian bridge looking down on the crosswalk.",
    )
    real_manifest = _make_manifest(
        overhead_shot,
        style="35mm nocturnal realism",
        appearance="Woman in her late twenties with dark hair.",
    )

    class _NoFace:
        def faces(self, _img: object) -> list[object]:
            return []

    rep_oh = ImageQC(QCConfig(), VideoConfig(), _NoFace(), None).evaluate(
        img_path, overhead_shot, real_manifest, None, expected_size=(1280, 704)
    )
    assert next(c for c in rep_oh.checks if c.name == "face_present").status is CheckStatus.SKIPPED


def test_run4_video_vision_scope_exempts_frame1_and_catches_temporal_defects() -> None:
    from mvdirector.qc import vision

    # Frame-1 inherited lighting polarity & costume exposure must not be re-litigated in Stage 4.
    assert "baseline lighting polarity" in vision._VIDEO_SCOPE_NOTE
    assert "NEVER hard-fail" in vision._VIDEO_SCOPE_NOTE
    # Temporal defects surfaced in Run 4 Stage 4 must be explicitly named.
    assert "dolly/zoom" in vision._VIDEO_SCOPE_NOTE
    assert "light/energy streaks" in vision._VIDEO_SCOPE_NOTE
    assert "frozen" in vision._VIDEO_SCOPE_NOTE
    assert "temporal_changes" in vision._VIDEO_OBSERVER_NOTE
    # Stage 3 minor z-depth prop placement variance is a minor polish deduction, not hard-fail.
    assert "z-depth placement variance" in vision._SYSTEM
    assert "z-depth placement variance" in vision._BLIND_AUDITOR_SYSTEM


def test_reset_clears_param_overrides_restarts_retry_ladder_and_macro_prop_and_silhouette_refs(
    tmp_path: Path, sample_png: bytes
) -> None:
    from mvdirector.models import PropDesign, ReferenceSet
    from tests.test_dual_panel_consistency import (
        _make_project_and_manifest,
        _make_runner,
        _make_template,
    )

    # 1. AssetState.reset clears stale param_overrides (e.g. steps=40) and restarts the retry
    # strategy cycle so interactive prompt edits run at default steps and can REWRITE on attempt 2.
    shot = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
    policy = RetryPolicy(RetryConfig(), project_seed=7, llm=None)
    for num, strat in (
        (1, RetryStrategy.INITIAL),
        (2, RetryStrategy.REWRITE_PROMPT),
        (3, RetryStrategy.NEW_SEED),
        (4, RetryStrategy.ADJUST_PARAMS),
    ):
        shot.still.attempts.append(
            Attempt(
                number=num,
                strategy=strat,
                seed=num,
                prompt="old",
                path=f"a{num}.png",
                qc=QCReport(
                    passed=False,
                    score=0.55,
                    checks=[
                        CheckResult(
                            name="vision_spec",
                            status=CheckStatus.FAILED,
                            hard=True,
                            score=0.55,
                            detail="framing mismatch",
                        )
                    ],
                ),
            )
        )
    shot.still.param_overrides = {"steps": 40}
    assert policy.is_plateaued(shot.still) is True

    shot.still.reset(extra_attempts=2, note=None)
    assert shot.still.param_overrides == {}
    assert shot.still.strategy_reset_through == 4
    assert policy.is_plateaued(shot.still) is False

    plan5 = policy.prepare(shot, AssetKind.STILL)
    assert plan5.strategy is RetryStrategy.NEW_SEED
    assert shot.still.param_overrides == {}

    shot.still.attempts.append(
        Attempt(
            number=5,
            strategy=plan5.strategy,
            seed=plan5.seed,
            prompt="edited",
            path="a5.png",
            qc=QCReport(
                passed=False,
                score=0.60,
                checks=[
                    CheckResult(
                        name="vision_spec",
                        status=CheckStatus.FAILED,
                        hard=True,
                        score=0.60,
                        detail="framing mismatch",
                        fix_hint="Pull camera wider.",
                    )
                ],
            ),
        )
    )
    plan6 = policy.prepare(shot, AssetKind.STILL)
    assert plan6.strategy is RetryStrategy.REWRITE_PROMPT
    assert shot.still.param_overrides == {}

    # 2. Extreme macro CLOSE_UP BROLL suppresses full-object exterior dimensions for >=100cm props
    # while keeping full descriptions for small handheld props (<100cm).
    large_prop = PropDesign(
        id="grand_piano",
        name="Concert piano",
        description="A glossy ebony concert grand piano about 270 cm long with curved lid.",
    )
    small_prop = PropDesign(
        id="compass",
        name="Brass compass",
        description="A tarnished pocket brass compass about 6 cm wide with cracked glass.",
    )
    macro_shot = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        still_prompt="Extreme macro close-up of raindrops resting on polished black lacquer.",
    )
    macro_shot.props = ["grand_piano", "compass"]
    manifest = _make_manifest(macro_shot)
    manifest.visual_bible.props = [large_prop, small_prop]
    macro_composed = prompts.compose_still_prompt(manifest, macro_shot)
    assert "270 cm" not in macro_composed
    assert "Hero prop detail (Concert piano):" in macro_composed
    assert "6 cm wide" in macro_composed

    # 3. Silhouette and wide-with-plate shots skip extra studio turnaround panels on multi-ref.
    proj, r_manifest, r_shot = _make_project_and_manifest(tmp_path)
    ref_dir = proj.root / "assets" / "ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for name in ("front.png", "three_quarter.png", "profile.png", "face.png", "plate.png"):
        (ref_dir / name).write_bytes(sample_png)
    r_manifest.character.references[r_shot.wardrobe] = ReferenceSet(
        sheet="assets/ref/front.png",
        panels={
            "front": "assets/ref/front.png",
            "three_quarter": "assets/ref/three_quarter.png",
            "profile": "assets/ref/profile.png",
            "face": "assets/ref/face.png",
        },
    )
    multi_tpl = _make_template(
        tmp_path,
        "multi_sil_wide",
        {
            "reference_image": [{"node": "10", "field": "image"}],
            "reference_profile": [{"node": "11", "field": "image"}],
            "reference_three_quarter": [{"node": "12", "field": "image"}],
            "set_image": [{"node": "13", "field": "image"}],
        },
    )
    runner = _make_runner(proj, r_manifest, multi_tpl)
    r_shot.type = ShotType.PERFORMANCE
    r_shot.framing = Framing.MEDIUM
    r_shot.still_prompt = "Medium shot: performer stands as a dark backlit silhouette."
    sil_refs = runner._still_reference_paths(r_shot, plate=ref_dir / "plate.png")
    assert [role for _, role, _ in sil_refs] == ["reference_image", "set_image"]

    r_shot.framing = Framing.WIDE
    r_shot.still_prompt = "Wide architectural shot across the courtyard."
    wide_refs = runner._still_reference_paths(r_shot, plate=ref_dir / "plate.png")
    assert [role for _, role, _ in wide_refs] == ["reference_image", "set_image"]


def test_static_camera_motion_lock_and_redos_safety():
    import time

    from mvdirector.planning import prompts

    # Positive static-camera prompts across diverse genres and styles
    for text in (
        "Static tripod wide shot. The dancer glides across the floor while petals drift down.",
        "Locked-off medium camera. Vocalist tilts her head and arcs her arm in time.",
        "Fixed camera, no zoom-in, no dolly. The puppet waves both felt hands.",
        "On a locked tripod, no camera movement. Rain streams down the glass behind the band.",
        "Camera stays still as the vinyl record spins under warm tungsten light.",
    ):
        assert prompts.is_static_camera_motion_prompt(text) is True, text

    # Negative cases: intentional active camera moves or unspecified camera behavior
    for text in (
        "",
        "Medium shot of the violinist playing passionately under amber stage light.",
        "Static start, then slow push-in toward the face as the chorus hits.",
        "Locked-off camera begins still, then camera slowly dollies in.",
        "Static tripod framing, no cuts. Slow push-in across the desk.",
        "Handheld tracking shot following the runner down the wet alley.",
        "Slow zoom-in from a wide view toward the glowing doorway.",
    ):
        assert prompts.is_static_camera_motion_prompt(text) is False, text

    # ReDoS guard on long adversarial input
    pathological = ("static " + "wide " * 30 + "no " * 10 + "camera " + "a" * 80 + " ") * 25
    t0 = time.perf_counter()
    prompts.is_static_camera_motion_prompt(pathological)
    assert time.perf_counter() - t0 < 0.05

    # compose_motion_prompt appends framing lock on static single-take shots only
    static_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt="Medium shot of the singer standing on a theater stage.",
    )
    static_shot.motion_prompt = "Locked-off tripod camera. The singer nods gently on the beat."
    manifest = _make_manifest(static_shot)
    composed = prompts.compose_motion_prompt(manifest, static_shot)
    assert "locked identically to the opening frame" in composed
    assert "keeping camera distance and lens framing steady" in composed

    # No duplication if already present
    static_shot.video.prompt_override = (
        "Locked-off tripod camera. Keep focal length locked identically to the opening frame."
    )
    composed_once = prompts.compose_motion_prompt(manifest, static_shot)
    assert composed_once.lower().count("locked identically to the opening frame") == 1
    static_shot.video.prompt_override = ""

    # Skipped when allow_cuts=True or active camera move requested
    static_shot.allow_cuts = True
    assert "locked identically to the opening frame" not in prompts.compose_motion_prompt(
        manifest, static_shot
    )
    static_shot.allow_cuts = False
    static_shot.motion_prompt = "Slow push-in toward the singer as spotlights rise."
    assert "locked identically to the opening frame" not in prompts.compose_motion_prompt(
        manifest, static_shot
    )


def test_video_qc_prompt_covers_zoom_drift_and_spontaneous_surface_glow():
    from mvdirector.qc import vision

    scope = " ".join(vision._VIDEO_SCOPE_NOTE.lower().split())
    observer = " ".join(vision._VIDEO_OBSERVER_NOTE.lower().split())
    assert "scale drift" in scope and ">~25%" in scope
    assert "emissive" in scope and "non-luminous surfaces" in scope
    assert "not self-luminous in frame 1" in scope
    assert "materialized 3d geometric" in scope
    assert "scale drift" in observer and "not glowing in frame 1" in observer
    assert "baseline practical light sources" in observer


def test_vision_qc_project_static_prefix_is_identical_across_shots_single_and_blind():
    import numpy as np

    from mvdirector.models import AssetKind
    from mvdirector.qc.vision import VisionJudge, VisionVerdict, _BlindObservation

    s1 = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up of the vocalist singing under warm lantern light.",
    )
    s1.id = "s001"
    s2 = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.WIDE,
        still_prompt="Wide empty coastal pier at dusk, no people.",
    )
    s2.id = "s002"
    manifest = _make_manifest(s1)
    manifest.shots.append(s2)
    manifest.visual_bible.style = "35mm celluloid, warm tungsten contrast"
    manifest.visual_bible.camera_bans = ["dutch angle"]
    manifest.visual_bible.lighting_bans = ["neon strobe"]
    manifest.visual_bible.rules = ["Keep props grounded in practical textures."]
    manifest.visual_bible.learned_rules = ["Never add floating sparks."]

    frame = np.zeros((16, 16, 3), dtype=np.uint8)

    class _CaptureLLM:
        def __init__(self) -> None:
            self.calls: list[list[dict]] = []

        def complete_json(self, *, system, content, schema):
            self.calls.append(content)
            if schema is _BlindObservation:
                return _BlindObservation(people_count=1, framing="close_up")
            return VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)

    # 1. Single-pass: content[0] is byte-identical PROJECT BIBLE & RULES across LIPSYNC & BROLL
    single_llm = _CaptureLLM()
    single_judge = VisionJudge(single_llm, extra_learned_rules=["Keep collars intact."])  # type: ignore[arg-type]
    single_judge.judge([frame], s1, manifest, AssetKind.STILL)
    single_judge.judge([frame], s2, manifest, AssetKind.STILL)
    assert single_llm.calls[0][0]["text"].startswith("PROJECT BIBLE & RULES\n")
    assert single_llm.calls[0][0]["text"] == single_llm.calls[1][0]["text"]
    assert "Never add floating sparks." in single_llm.calls[0][0]["text"]
    assert "Keep collars intact." in single_llm.calls[0][0]["text"]
    assert single_llm.calls[0][-1]["text"].startswith("SHOT SPECIFICATION\n")
    assert single_llm.calls[1][-1]["text"].startswith("SHOT SPECIFICATION\n")
    assert "PROJECT BIBLE & RULES" not in single_llm.calls[0][-1]["text"]

    # 2. Blind Pass 2: byte-identical PROJECT BIBLE & RULES precedes BLIND OBSERVER REPORT
    blind_llm = _CaptureLLM()
    blind_judge = VisionJudge(
        blind_llm,  # type: ignore[arg-type]
        blind_observer=True,
        extra_learned_rules=["Keep collars intact."],
    )
    blind_judge.judge([frame], s1, manifest, AssetKind.STILL)
    blind_judge.judge([frame], s2, manifest, AssetKind.STILL)
    pass2_s1 = blind_llm.calls[1]
    pass2_s2 = blind_llm.calls[3]
    assert pass2_s1[0]["text"].startswith("PROJECT BIBLE & RULES\n")
    assert pass2_s1[0]["text"] == pass2_s2[0]["text"]
    assert pass2_s1[1]["text"].startswith("BLIND OBSERVER REPORT\n")
    assert pass2_s1[2]["text"].startswith("SHOT SPECIFICATION\n")
    # Pass 1 (Blind Observer) must remain blind to PROJECT BIBLE & RULES
    pass1_text = " ".join(b.get("text", "") for b in blind_llm.calls[0] if b.get("type") == "text")
    assert "PROJECT BIBLE & RULES" not in pass1_text

    # 3. VisionJudge.specification() remains backwards-compatible (contains both sections)
    combined = VisionJudge.specification(s1, manifest)
    assert "PROJECT BIBLE & RULES" in combined and "SHOT SPECIFICATION" in combined
    assert "Never add floating sparks." in combined


def test_lipsync_nonfrontal_and_wide_action_reference_routing_and_vision_calibration(
    tmp_path: Path,
) -> None:
    import json

    from mvdirector.comfy.workflow import WorkflowTemplate
    from mvdirector.config import ImageQCConfig, ProjectConfig, VideoQCConfig
    from mvdirector.models import ReferenceSet, WardrobeState
    from mvdirector.project import Project
    from mvdirector.qc import vision
    from tests.test_dual_panel_consistency import (
        _make_project_and_manifest,
        _make_runner,
    )

    # 1. Config hard-min alignment + calibration consistency.
    assert ImageQCConfig().vision_spec_hard_min == pytest.approx(0.70)
    assert VideoQCConfig().vision_spec_hard_min == pytest.approx(0.70)
    cal = vision.format_scoring_calibration({"spec_match": 0.70, "artifact_free": 0.50})
    assert "below 0.70" in cal
    assert "spec_match < 0.70" in cal
    cal_low = vision.format_scoring_calibration({"spec_match": 0.62, "artifact_free": 0.50})
    assert "below 0.62" in cal_low
    assert "spec_match < 0.62" in cal_low

    # 2. Blind observer & auditor include dark silhouette, reversed facing, jump biomechanics,
    # prop scale, cast parity, and matching accessories criteria.
    assert "dark backlit silhouette vs front-lit" in vision._BLIND_OBSERVER_SYSTEM
    assert "grossly implausible prop-to-subject scale" in vision._BLIND_OBSERVER_SYSTEM
    assert "reversed subject facing" in vision._BLIND_AUDITOR_SYSTEM
    assert "frozen mid-air levitation" in vision._BLIND_AUDITOR_SYSTEM

    # 3. Generalized ShotType reference routing for LIPSYNC & multi-character wide action shots.
    proj_dir = tmp_path / "routing_proj"
    ref_dir = proj_dir / "assets" / "reference"
    ref_dir.mkdir(parents=True)
    for fname in ("front.png", "three_quarter.png", "profile.png", "back.png", "face.png"):
        Image.new("RGB", (64, 64), (100, 100, 100)).save(ref_dir / fname)
    Image.new("RGB", (64, 64), (60, 60, 60)).save(ref_dir / "plate.png")

    cfg = ProjectConfig()
    cfg.reference.closeup_face_panel = True
    proj = Project(root=proj_dir, config=cfg)

    ref_set = ReferenceSet(
        sheet="assets/reference/front.png",
        panels={
            "front": "assets/reference/front.png",
            "three_quarter": "assets/reference/three_quarter.png",
            "profile": "assets/reference/profile.png",
            "back": "assets/reference/back.png",
            "face": "assets/reference/face.png",
        },
    )
    char_a = Character(
        name="Vocalist",
        appearance="Performer in a dark coat.",
        wardrobe=[WardrobeState(id="w1", description="Dark coat.")],
        references={"w1": ref_set},
    )
    char_b = Character(
        name="Partner",
        appearance="Companion in a gray blazer.",
        wardrobe=[WardrobeState(id="w1", description="Gray blazer.")],
        references={"w1": ref_set},
    )
    _, base_manifest, base_shot = _make_project_and_manifest(tmp_path / "helper_seed")
    manifest = base_manifest.model_copy(
        update={
            "title": "Routing Generalization",
            "character": char_a,
            "characters": {"a": char_a, "b": char_b},
            "shots": [base_shot.model_copy(update={"type": ShotType.LIPSYNC})],
        }
    )
    wf_dir = tmp_path / "wf_routing"
    wf_dir.mkdir(parents=True, exist_ok=True)
    graph = {
        "1": {"class_type": "DummyPrompt", "inputs": {"text": ""}},
        "2": {"class_type": "DummySampler", "inputs": {"seed": 1}},
        "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}},
        **{str(n): {"class_type": "LoadImage", "inputs": {"image": ""}} for n in range(10, 17)},
    }
    (wf_dir / "multi_routing.api.json").write_text(json.dumps(graph), encoding="utf-8")
    bindings_path = wf_dir / "multi_routing.bindings.json"
    bindings_path.write_text(
        json.dumps(
            {
                "workflow": "multi_routing.api.json",
                "inputs": {
                    "positive_prompt": [{"node": "1", "field": "text"}],
                    "seed": [{"node": "2", "field": "seed"}],
                    "reference_image": [{"node": "10", "field": "image"}],
                    "reference_face": [{"node": "11", "field": "image"}],
                    "reference_profile": [{"node": "12", "field": "image"}],
                    "reference_three_quarter": [{"node": "13", "field": "image"}],
                    "reference_image_2": [{"node": "14", "field": "image"}],
                    "reference_image_2_face": [{"node": "15", "field": "image"}],
                    "set_image": [{"node": "16", "field": "image"}],
                },
                "required": ["positive_prompt", "seed", "reference_image"],
                "output": {"node": "3", "extensions": [".png"]},
            }
        ),
        encoding="utf-8",
    )
    tpl = WorkflowTemplate.load("multi_routing", bindings_path)
    runner = _make_runner(proj, manifest, tpl)

    # 3a. LIPSYNC backlit silhouette drops frontal face & turnaround panels, injects directive.
    sil_ls = base_shot.model_copy(
        update={
            "type": ShotType.LIPSYNC,
            "framing": Framing.MEDIUM,
            "characters": ["a"],
            "character": "a",
            "wardrobe": "w1",
            "still_prompt": (
                "Medium shot: vocalist stands as a dark backlit silhouette in the doorway."
            ),
        }
    )
    sil_refs = runner._still_reference_paths(sil_ls, plate=ref_dir / "plate.png")
    assert [r for _, r, _ in sil_refs] == ["reference_image", "set_image"]
    sil_prompt = prompts.compose_still_prompt(
        manifest, sil_ls, bound_references=["reference_image", "set_image"]
    )
    assert "Silhouette lighting:" in sil_prompt

    # 3b. LIPSYNC rear view & overhead wide route non-front panels and clear extra frontal panels.
    rear_ls = sil_ls.model_copy(
        update={"still_prompt": "Over-the-shoulder rear view looking toward the lit stage."}
    )
    rear_refs = runner._still_reference_paths(rear_ls, plate=ref_dir / "plate.png")
    assert rear_refs[0][2].name == "back.png"
    assert all(p != "reference_face" for p, _, _ in rear_refs)

    ovh_ls = sil_ls.model_copy(
        update={
            "framing": Framing.WIDE,
            "still_prompt": "Top-down bird's-eye view straight down onto the wet crosswalk.",
        }
    )
    ovh_refs = runner._still_reference_paths(ovh_ls, plate=ref_dir / "plate.png")
    assert ovh_refs[0][2].name == "three_quarter.png"
    assert [r for _, r, _ in ovh_refs] == ["reference_image", "set_image"]

    # 3c. Wide multi-character action shot prefers three_quarter & omits multi-panel bloat.
    action_wide = sil_ls.model_copy(
        update={
            "type": ShotType.PERFORMANCE,
            "framing": Framing.WIDE,
            "characters": ["a", "b"],
            "character": "a",
            "still_prompt": (
                "Wide shot: both performers leap through rain across the brick courtyard."
            ),
        }
    )
    act_refs = runner._still_reference_paths(action_wide, plate=None)
    assert [p for p, _, _ in act_refs] == ["reference_image", "reference_image_2"]
    assert all(path.name == "three_quarter.png" for _, _, path in act_refs)
