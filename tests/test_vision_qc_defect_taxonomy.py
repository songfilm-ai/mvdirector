# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""End-to-end tests for structured Vision QC defect taxonomy (SF-114)."""

from __future__ import annotations

from typing import Any

import numpy as np

from mvdirector.config import RetryConfig
from mvdirector.generation.runner import (
    _find_frame1_defect_check,
    _is_approved_frame1_only_failure,
)
from mvdirector.models import (
    CONDITIONING_DEFECT_TAGS,
    STRUCTURAL_DEFECT_TAGS,
    TEMPORAL_DEFECT_TAGS,
    AssetKind,
    AssetState,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    DefectTag,
    Framing,
    Manifest,
    MirrorDefect,
    PropDesign,
    QCReport,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.qc.common import mirror_check, prop_drift_check, trademark_check, vision_checks
from mvdirector.qc.vision import VisionJudge, VisionVerdict
from mvdirector.retry import (
    RetryPolicy,
    classify_model_limit_failure,
    classify_video_lipsync_failure,
    detect_model_limit,
    is_background_drift_failure,
    is_camera_or_framing_drift_failure,
    is_conditioning_or_structural_failure,
    is_visual_motion_failure,
)


class _StubVisionLLM:
    def __init__(self, verdict: VisionVerdict) -> None:
        self._verdict = verdict
        self.systems: list[str] = []

    def complete_json(self, *, system: str, content: list[Any], schema: Any) -> Any:
        del content, schema
        self.systems.append(system)
        return self._verdict


def _make_manifest(
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    mirror_staging: bool = False,
    props: list[PropDesign] | None = None,
) -> tuple[Manifest, Shot]:
    char = Character(
        name="Sora",
        appearance="Performer in dark tailored wool coat",
        wardrobe=[WardrobeState(id="base", description="Dark tailored wool coat")],
    )
    prop_list = list(props or [])
    shot = Shot(
        id="s001",
        index=0,
        start=0.0,
        end=4.0,
        type=shot_type,
        framing=Framing.MEDIUM_CLOSE,
        character="lead" if shot_type is not ShotType.BROLL else None,
        characters=["lead"] if shot_type is not ShotType.BROLL else [],
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        wardrobe="base" if shot_type is not ShotType.BROLL else None,
        setting="Gallery",
        props=[p.id for p in prop_list],
        still_prompt="Medium close-up of performer inside a sunlit wooden gallery.",
        motion_prompt="Subtle breathing and glance toward the window.",
        spec=ShotSpec(
            framing=Framing.MEDIUM_CLOSE,
            mirror_staging=mirror_staging,
            still_scene="Medium close-up of performer inside a sunlit wooden gallery.",
            motion_action="Subtle breathing and glance toward the window.",
        ),
        num_frames=97,
        audio_slice=AudioSlice(path="audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
    )
    manifest = Manifest(
        title="Taxonomy Generalization Test",
        duration=8.0,
        fps=24,
        character=char,
        characters={"lead": char},
        visual_bible=VisualBible(
            style="Naturalistic 35mm cinema",
            palette="Warm ivory and slate",
            lighting="Soft overcast skylight",
            settings=[SetDesign(name="Gallery", description="Quiet wooden gallery")],
            props=prop_list,
        ),
        shots=[shot],
    )
    return manifest, shot


def test_vision_verdict_coerces_malformed_defect_tags_and_scopes() -> None:
    # Single string, hyphens/spaces/case normalized; duplicates and junk entries dropped.
    v1 = VisionVerdict.model_validate(
        {
            "spec_match": 0.4,
            "artifact_free": 0.8,
            "defect_scope": "localized-inpaint",
            "defect_tags": [
                "Background-Drift",
                "camera drift",
                "background_drift",
                "nonexistent_tag",
                123,
                {"nested": "bad"},
                "TEXT_ARTIFACT",
            ],
        }
    )
    assert v1.defect_scope == "localized"
    assert v1.defect_tags == [
        DefectTag.BACKGROUND_DRIFT,
        DefectTag.CAMERA_DRIFT,
        DefectTag.TEXT_ARTIFACT,
    ]

    v2 = VisionVerdict.model_validate(
        {
            "spec_match": 0.4,
            "artifact_free": 0.8,
            "defect_scope": "structural_regenerate",
            "defect_tags": "silhouette-polarity",
        }
    )
    assert v2.defect_scope == "structural"
    assert v2.defect_tags == [DefectTag.SILHOUETTE_POLARITY]

    # Cap at 8 distinct tags and tolerate non-list junk gracefully.
    all_tags = [t.value for t in DefectTag]
    v3 = VisionVerdict.model_validate(
        {"spec_match": 0.3, "artifact_free": 0.3, "defect_tags": all_tags}
    )
    assert len(v3.defect_tags) == 8

    v4 = VisionVerdict.model_validate(
        {"spec_match": 0.9, "artifact_free": 0.9, "defect_tags": {"bad": True}, "defect_scope": 42}
    )
    assert v4.defect_tags == []
    assert v4.defect_scope is None


def test_vision_checks_end_to_end_populates_taxonomy_and_drives_retry_routing() -> None:
    manifest, shot = _make_manifest(
        shot_type=ShotType.LIPSYNC,
        mirror_staging=True,
        props=[
            PropDesign(
                id="ceramic_cup",
                name="Ceramic Cup",
                description="White ceramic cup",
                plate="assets/props/ceramic_cup.png",
            )
        ],
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    # 1. Structural STILL verdict -> repair_scope='structural_regenerate', blocks in-place repair,
    #    classifies model limit, and passes system prompt containing all enum values.
    verdict_still = VisionVerdict(
        spec_match=0.35,
        artifact_free=0.90,
        character_match=0.88,
        issues=["Camera is at eye level rather than overhead."],
        fix="Shoot from directly overhead.",
        defect_scope="localized",  # Structural tag overrides localized hint.
        defect_tags=[DefectTag.CAMERA_ANGLE],
        prop_drift=["Ceramic Cup"],
        mirror_defects=[MirrorDefect.REFLECTION_POSE_MISMATCH],
        trademark_bleed=["Acme Logo"],
    )
    llm_still = _StubVisionLLM(verdict_still)
    checks_still = vision_checks(
        VisionJudge(llm_still),  # type: ignore[arg-type]
        [frame],
        shot,
        manifest,
        AssetKind.STILL,
        hard_min=0.70,
        character_hard_min=0.70,
        mirror_hard=True,
        prop_drift_hard=True,
        trademark_hard=True,
    )
    assert all(tag.value in llm_still.systems[0] for tag in DefectTag)
    by_name = {c.name: c for c in checks_still}
    spec_chk = by_name["vision_spec"]
    assert spec_chk.status is CheckStatus.FAILED
    assert spec_chk.repair_scope == "structural_regenerate"
    assert spec_chk.defect_tags == [DefectTag.CAMERA_ANGLE]
    assert spec_chk.present_in_frame1 is None
    assert spec_chk.metrics.get("structural_defect") == 1.0
    assert by_name["vision_artifacts"].defect_tags == []
    assert by_name["vision_artifacts"].repair_scope is None
    assert by_name["vision_prop_drift"].defect_tags == [DefectTag.PROP_GEOMETRY_SCALE]
    assert by_name["vision_mirror"].defect_tags == [DefectTag.OPTICAL_REFLECTION]
    assert by_name["vision_mirror"].repair_scope == "structural_regenerate"
    assert by_name["vision_trademark"].defect_tags == [DefectTag.TEXT_ARTIFACT]

    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=11, llm=None)
    shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path="a1.png",
            qc=QCReport(passed=False, score=0.35, checks=[spec_chk]),
        )
    ]
    assert policy.can_repair_still(shot.still) is False
    assert classify_model_limit_failure(shot.still.attempts[0].qc) == "extreme_camera_angle"

    # 2. Localized STILL verdict (no structural tags) -> repair_scope='localized_inpaint'.
    verdict_local = VisionVerdict(
        spec_match=0.85,
        artifact_free=0.40,
        character_match=0.90,
        issues=["Slight smudged texture on collar."],
        fix="Clean collar texture while keeping pose and framing.",
        defect_scope="localized",
        defect_tags=[DefectTag.ANATOMY_POSE],
    )
    checks_local = vision_checks(
        VisionJudge(_StubVisionLLM(verdict_local)),  # type: ignore[arg-type]
        [frame],
        shot,
        manifest,
        AssetKind.STILL,
        hard_min=0.70,
        character_hard_min=0.70,
    )
    art_chk = next(c for c in checks_local if c.name == "vision_artifacts")
    assert art_chk.repair_scope == "localized_inpaint"
    assert art_chk.defect_tags == [DefectTag.ANATOMY_POSE]
    local_state = AssetState(
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="p",
                path="a1.png",
                qc=QCReport(passed=False, score=0.40, checks=[art_chk]),
            )
        ]
    )
    assert policy.can_repair_still(local_state) is True

    # 3. VIDEO verdict with background_drift + camera_drift + frame1_defect=False.
    verdict_video = VisionVerdict(
        spec_match=0.42,
        artifact_free=0.82,
        character_match=0.88,
        issues=["Stray passerby enters behind performer and lens zooms in unintentionally."],
        fix="Lock background and focal length.",
        defect_tags=[DefectTag.BACKGROUND_DRIFT, DefectTag.CAMERA_DRIFT],
        frame1_defect=False,
    )
    checks_video = vision_checks(
        VisionJudge(_StubVisionLLM(verdict_video)),  # type: ignore[arg-type]
        [frame, frame],
        shot,
        manifest,
        AssetKind.VIDEO,
        hard_min=0.70,
        character_hard_min=0.70,
    )
    vid_report = QCReport(passed=False, score=0.42, checks=checks_video)
    vid_spec = next(c for c in checks_video if c.name == "vision_spec")
    assert vid_spec.present_in_frame1 is False
    assert vid_spec.metrics.get("background_drift") == 1.0
    assert vid_spec.metrics.get("conditioning_defect") == 1.0
    assert is_background_drift_failure(vid_report) is True
    assert is_camera_or_framing_drift_failure(vid_report) is True
    assert is_conditioning_or_structural_failure(vid_report, AssetKind.VIDEO) is True
    assert classify_video_lipsync_failure(vid_report) == "background_drift"
    assert is_visual_motion_failure(vid_report) is True
    assert _find_frame1_defect_check(vid_report.failed_checks) is None


def test_prose_alone_never_false_positives_structured_classifiers() -> None:
    """Arbitrary prose without structured defect_tags never triggers false-positive routing."""
    prose_only = QCReport(
        passed=False,
        score=0.40,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.40,
                detail=(
                    "Background street shifted behind the singer, camera zoomed in, mirror "
                    "reflection mismatched, extra person appeared in Frame 1, plain studio "
                    "backdrop, duplicate prop."
                ),
            )
        ],
    )
    assert is_background_drift_failure(prose_only) is False
    assert is_camera_or_framing_drift_failure(prose_only) is False
    assert classify_model_limit_failure(prose_only) is None
    assert is_conditioning_or_structural_failure(prose_only, AssetKind.STILL) is False
    assert is_conditioning_or_structural_failure(prose_only, AssetKind.VIDEO) is False
    assert _find_frame1_defect_check(prose_only.failed_checks) is None


def test_approved_frame1_short_circuit_blocks_mixed_temporal_defect_tags() -> None:
    _, shot = _make_manifest(shot_type=ShotType.PERFORMANCE)
    shot.still.accepted_by_reviewer = True

    pure_frame1 = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="m",
        qc=QCReport(
            passed=False,
            score=0.35,
            checks=[
                CheckResult(
                    name="vision_spec",
                    status=CheckStatus.FAILED,
                    hard=True,
                    score=0.35,
                    present_in_frame1=True,
                    defect_tags=[DefectTag.TEXT_ARTIFACT],
                )
            ],
        ),
    )
    assert _is_approved_frame1_only_failure(shot, AssetKind.VIDEO, pure_frame1) is True

    for temporal_tag in TEMPORAL_DEFECT_TAGS:
        mixed = Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="m",
            qc=QCReport(
                passed=False,
                score=0.35,
                checks=[
                    CheckResult(
                        name="vision_spec",
                        status=CheckStatus.FAILED,
                        hard=True,
                        score=0.35,
                        present_in_frame1=True,
                        defect_tags=[DefectTag.TEXT_ARTIFACT, temporal_tag],
                    )
                ],
            ),
        )
        assert _is_approved_frame1_only_failure(shot, AssetKind.VIDEO, mixed) is False


def test_deterministic_checks_and_manifest_round_trip_preserve_taxonomy() -> None:
    manifest, shot = _make_manifest(
        mirror_staging=True,
        props=[
            PropDesign(
                id="lantern",
                name="Lantern",
                description="Brass lantern",
                plate="assets/props/lantern.png",
            )
        ],
    )
    pd = prop_drift_check(manifest, shot, ["Lantern"], hard=True)
    mr = mirror_check(shot, [MirrorDefect.SUBJECT_INSIDE_MIRROR], AssetKind.STILL, hard=True)
    tm = trademark_check(["Brand Bug"], hard=True)
    assert pd is not None and pd.defect_tags == [DefectTag.PROP_GEOMETRY_SCALE]
    assert mr is not None and mr.defect_tags == [DefectTag.OPTICAL_REFLECTION]
    assert tm.defect_tags == [DefectTag.TEXT_ARTIFACT]

    # Classify deterministic check names even without defect_tags populated.
    bare_mirror = QCReport(
        passed=False,
        score=0.2,
        checks=[CheckResult(name="vision_mirror", status=CheckStatus.FAILED, hard=True)],
    )
    assert classify_model_limit_failure(bare_mirror) == "optical_reflection"
    bare_tm = QCReport(
        passed=False,
        score=0.2,
        checks=[CheckResult(name="vision_trademark", status=CheckStatus.FAILED, hard=True)],
    )
    assert classify_model_limit_failure(bare_tm) == "unwanted_micro_text"

    # Full Manifest JSON round-trip preserves repair_scope, defect_tags, and present_in_frame1.
    shot.video.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=42,
            prompt="m",
            qc=QCReport(
                passed=False,
                score=0.4,
                checks=[
                    CheckResult(
                        name="vision_spec",
                        status=CheckStatus.FAILED,
                        hard=True,
                        score=0.4,
                        repair_scope="structural_regenerate",
                        defect_tags=[DefectTag.BACKGROUND_DRIFT, DefectTag.CAMERA_DRIFT],
                        present_in_frame1=False,
                    )
                ],
            ),
        )
    )
    dumped = manifest.model_dump_json()
    reloaded = Manifest.model_validate_json(dumped)
    chk = reloaded.shots[0].video.attempts[0].qc.checks[0]  # type: ignore[union-attr]
    assert chk.repair_scope == "structural_regenerate"
    assert chk.defect_tags == [DefectTag.BACKGROUND_DRIFT, DefectTag.CAMERA_DRIFT]
    assert chk.present_in_frame1 is False

    # Backward compatibility: legacy CheckResult JSON without new fields loads cleanly.
    legacy = CheckResult.model_validate({"name": "vision_spec", "status": "failed", "hard": True})
    assert legacy.repair_scope is None
    assert legacy.defect_tags == []
    assert legacy.present_in_frame1 is None

    # Sanity check taxonomy partitions are subsets of DefectTag.
    all_defect_tags = set(DefectTag)
    assert STRUCTURAL_DEFECT_TAGS.issubset(all_defect_tags)
    assert CONDITIONING_DEFECT_TAGS.issubset(all_defect_tags)
    assert TEMPORAL_DEFECT_TAGS.issubset(all_defect_tags)


def test_lipsync_tag_and_detect_model_limit_background_drift_cycle() -> None:
    ls_only = QCReport(
        passed=False,
        score=0.35,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                defect_tags=[DefectTag.LIPSYNC_TRACKING],
            )
        ],
    )
    assert classify_video_lipsync_failure(ls_only) == "lipsync_tracking"
    assert is_visual_motion_failure(ls_only) is False

    # Two drift attempts before strict lock -> no model limit yet; after rewrite -> limit.
    drift_qc = QCReport(
        passed=False,
        score=0.4,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                defect_tags=[DefectTag.BACKGROUND_DRIFT],
            )
        ],
    )
    state = AssetState(
        attempts=[
            Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=1, prompt="p", qc=drift_qc),
            Attempt(number=2, strategy=RetryStrategy.NEW_SEED, seed=2, prompt="p", qc=drift_qc),
        ]
    )
    assert detect_model_limit(state) is None
    state.attempts.append(
        Attempt(
            number=3,
            strategy=RetryStrategy.REWRITE_PROMPT,
            seed=3,
            prompt="Strict background lock: p",
            qc=drift_qc,
        )
    )
    info = detect_model_limit(state)
    assert info is not None and info.category == "background_drift"


def test_advisory_checks_never_trigger_unbind_drop_plate_or_grade_salvage_bypass() -> None:
    """Advisory checks cannot unbind props/drop plates; defect_tags block grade salvage."""
    import time

    from mvdirector.qc.video import _maybe_salvage_grade_only_video_spec

    manifest, shot = _make_manifest(
        props=[
            PropDesign(
                id="brass_key",
                name="Brass Key",
                description="Antique brass key",
                plate="assets/props/key.png",
            )
        ]
    )
    advisory_prop = CheckResult(
        name="vision_prop_drift",
        status=CheckStatus.FAILED,
        hard=False,
        weight=0.0,
        score=None,
        detail="Hero prop drift: Brass Key",
        defect_tags=[DefectTag.PROP_GEOMETRY_SCALE, DefectTag.PLATE_MISMATCH],
    )
    hard_blur = CheckResult(
        name="sharpness",
        status=CheckStatus.FAILED,
        hard=True,
        score=0.2,
        detail="Blurry frame",
    )
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            qc=QCReport(passed=False, score=0.2, checks=[hard_blur, advisory_prop]),
        )
    )
    policy = RetryPolicy(RetryConfig(), project_seed=7, llm=None)
    action = policy._propose_retry_action(shot, AssetKind.STILL, shot.still, manifest=manifest)
    assert action.unbind_props == []
    assert action.drop_plate is None

    # Concrete defect_tags block grade_only_mismatch salvage even if grade_only_mismatch=1.0.
    spec_with_tag = CheckResult(
        name="vision_spec",
        status=CheckStatus.FAILED,
        hard=True,
        score=0.62,
        detail="Too dark and background intruder visible.",
        metrics={"vision_spec": 0.62, "grade_only_mismatch": 1.0, "spec_min": 0.70},
        defect_tags=[DefectTag.BACKGROUND_DRIFT],
    )
    checks_list = [spec_with_tag]
    _maybe_salvage_grade_only_video_spec(
        checks_list, max_margin=0.15, weights={"vision_spec": 2.0}, pass_score=0.70
    )
    assert len(checks_list) == 1
    assert checks_list[0].status is CheckStatus.FAILED

    # Stress/adversarial boundary: 5,000 hostile defect_tags entries coerce in bounded O(n) time.
    t0 = time.perf_counter()
    hostile_verdict = VisionVerdict.model_validate(
        {
            "spec_match": 0.3,
            "artifact_free": 0.3,
            "defect_tags": ["bad_" * 100] * 5000 + ["camera_angle"],
        }
    )
    assert time.perf_counter() - t0 < 0.5
    assert hostile_verdict.defect_tags == [DefectTag.CAMERA_ANGLE]
