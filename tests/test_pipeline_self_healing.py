# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for self-healing framing, props, studio bleed, and Frame-1 fixes."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from mvdirector.config import ProjectConfig, QCConfig, RetryConfig, VideoConfig
from mvdirector.generation.runner import RunBudget, ShotRunner, _find_frame1_defect_check
from mvdirector.models import (
    AssetKind,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    ContinuityMode,
    Framing,
    Manifest,
    PropDesign,
    QCReport,
    RetryStrategy,
    ReviewReason,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.planning import prompts
from mvdirector.planning.planner import ShotCreative, _apply_creative
from mvdirector.project import Project
from mvdirector.qc.common import vision_checks
from mvdirector.qc.faces import Face
from mvdirector.qc.image import ImageQC
from mvdirector.qc.vision import VisionJudge, VisionVerdict
from mvdirector.retry import RetryPolicy


def _write_rgb(path: Path, size: tuple[int, int] = (320, 180)) -> Path:
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 220, size=(size[1], size[0], 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return path


class _StubFaceAnalyzer:
    def __init__(self, faces: list[Face]) -> None:
        self._faces = faces

    def faces(self, _image: np.ndarray) -> list[Face]:
        return list(self._faces)


class _StubVisionJudge:
    disabled_reason: str | None = None

    def __init__(self, verdict: VisionVerdict) -> None:
        self._verdict = verdict
        self.calls: int = 0

    def judge(self, *_args: Any, **_kwargs: Any) -> VisionVerdict:
        self.calls += 1
        return self._verdict


def _make_manifest(
    *,
    shot: Shot,
    props: list[PropDesign] | None = None,
    settings: list[SetDesign] | None = None,
    style: str = "naturalistic 35mm cinema",
) -> Manifest:
    return Manifest(
        title="Test Song",
        fps=24,
        duration=120.0,
        visual_bible=VisualBible(
            style=style,
            settings=settings
            or [
                SetDesign(
                    name="Rainy Platform",
                    description="An empty brick train platform at dusk under warm sodium lamps.",
                )
            ],
            props=props or [],
        ),
        character=Character(
            name="Nadia",
            appearance="woman in her late 20s with short black hair and a wool trench coat",
        ),
        shots=[shot],
    )


def _make_shot(
    *,
    shot_id: str = "s01",
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.CLOSE_UP,
    still_prompt: str = "Wide low-angle view across a misty harbor pier.",
    motion_prompt: str = "Slow steady tracking glide.",
    setting: str = "Rainy Platform",
    shot_props: list[str] | None = None,
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=0.0,
        end=4.0,
        audio_slice=AudioSlice(path="audio/s01.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
        type=shot_type,
        framing=framing,
        setting=setting,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        props=shot_props or [],
    )


# ---------------------------------------------------------------------------
# 1. Framing reconciliation & distant/obscured performance face checks
# ---------------------------------------------------------------------------


def test_image_qc_reconciles_wide_prompt_over_closeup_metadata(tmp_path: Path) -> None:
    img = _write_rgb(tmp_path / "wide_still.png")
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt=(
            "Wide low-angle shot from the left of an empty train platform: Nadia stands "
            "near a distant bench looking out at the tracks."
        ),
    )
    manifest = _make_manifest(shot=shot)
    # 8% face height passes WIDE (<=10%) whereas raw CLOSE_UP would fail (<30%).
    faces = _StubFaceAnalyzer([Face(height_fraction=0.08, bbox=(120, 40, 140, 55))])
    vision = _StubVisionJudge(
        VisionVerdict(spec_match=0.92, artifact_free=0.95, character_match=0.90)
    )
    qc = ImageQC(QCConfig(), VideoConfig(width=320, height=180), faces, vision)

    report = qc.evaluate(img, shot, manifest, None)
    framing_check = next(c for c in report.checks if c.name == "face_framing")
    assert framing_check.status is CheckStatus.PASSED
    assert report.passed


def test_image_qc_still_fails_oversized_foreground_face_on_distant_wide_shot(
    tmp_path: Path,
) -> None:
    img = _write_rgb(tmp_path / "cutout.png")
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt=(
            "High oblique wide architectural view across a vast desert plaza: one solitary tiny "
            "full-body figure standing far in the background."
        ),
    )
    manifest = _make_manifest(shot=shot)
    # 18% face height is a giant foreground duplicate cutout on a wide shot -> must hard-fail.
    faces = _StubFaceAnalyzer([Face(height_fraction=0.18, bbox=(100, 20, 140, 52))])
    vision = _StubVisionJudge(
        VisionVerdict(spec_match=0.90, artifact_free=0.90, character_match=0.90)
    )
    qc = ImageQC(QCConfig(), VideoConfig(width=320, height=180), faces, vision)

    report = qc.evaluate(img, shot, manifest, None)
    framing_check = next(c for c in report.checks if c.name == "face_framing")
    assert framing_check.status is CheckStatus.FAILED
    assert framing_check.hard
    assert "wide allows at most" in framing_check.detail


def test_image_qc_defers_no_face_on_distant_wide_and_obscured_performance_shots(
    tmp_path: Path,
) -> None:
    img = _write_rgb(tmp_path / "distant.png")
    faces = _StubFaceAnalyzer([])
    vision = _StubVisionJudge(
        VisionVerdict(spec_match=0.91, artifact_free=0.92, character_match=0.88)
    )
    qc = ImageQC(QCConfig(), VideoConfig(width=320, height=180), faces, vision)

    distant_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt=(
            "Wide eye-level architectural view down an empty conservatory aisle with Nadia as a "
            "tiny distant figure near the far glass dome."
        ),
    )
    rep_distant = qc.evaluate(img, distant_shot, _make_manifest(shot=distant_shot), None)
    assert next(c for c in rep_distant.checks if c.name == "face_present").status is (
        CheckStatus.SKIPPED
    )
    assert rep_distant.passed and vision.calls == 1

    obscured_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt=(
            "Medium close-up at a café table with her head resting down on her folded forearms "
            "in quiet exhaustion."
        ),
    )
    rep_obscured = qc.evaluate(img, obscured_shot, _make_manifest(shot=obscured_shot), None)
    assert next(c for c in rep_obscured.checks if c.name == "face_present").status is (
        CheckStatus.SKIPPED
    )
    assert rep_obscured.passed and vision.calls == 2

    palms_over_eyes = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt=(
            "Close-up inside a dim study as both palms rest gently over her closed eyes in "
            "reflection."
        ),
    )
    rep_palms = qc.evaluate(img, palms_over_eyes, _make_manifest(shot=palms_over_eyes), None)
    assert next(c for c in rep_palms.checks if c.name == "face_present").status is (
        CheckStatus.SKIPPED
    )
    assert rep_palms.passed


def test_image_qc_keeps_face_present_hard_on_lipsync_and_plain_closed_eyes(
    tmp_path: Path,
) -> None:
    img = _write_rgb(tmp_path / "noface.png")
    faces = _StubFaceAnalyzer([])
    vision = _StubVisionJudge(
        VisionVerdict(spec_match=0.95, artifact_free=0.95, character_match=0.95)
    )
    qc = ImageQC(QCConfig(), VideoConfig(width=320, height=180), faces, vision)

    lipsync_shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up with both palms resting gently over her closed eyes while singing.",
    )
    rep_ls = qc.evaluate(img, lipsync_shot, _make_manifest(shot=lipsync_shot), None)
    assert next(c for c in rep_ls.checks if c.name == "face_present").status is CheckStatus.FAILED
    assert not rep_ls.passed

    plain_closed_eyes = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up frontal portrait of Nadia with her eyes closed in soft moonlight.",
    )
    rep_closed = qc.evaluate(img, plain_closed_eyes, _make_manifest(shot=plain_closed_eyes), None)
    assert next(c for c in rep_closed.checks if c.name == "face_present").status is (
        CheckStatus.FAILED
    )
    assert not rep_closed.passed


def test_vision_spec_still_prompt_retry_and_planner_reconcile_wide_framing() -> None:
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt=(
            "Wide frontal composition from across an empty theater hall showing a tiny distant "
            "performer at the center of the stage."
        ),
    )
    manifest = _make_manifest(shot=shot)

    spec = VisionJudge.specification(shot, manifest)
    assert "Framing: wide" in spec
    assert "Detail level for a wide shot:" in spec

    still_prompt = prompts.compose_still_prompt(manifest, shot)
    assert "Chest-up medium close-up shot" not in still_prompt

    captured: list[str] = []

    class _RecordingLLM:
        def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
            del system
            captured.append(content[0]["text"])
            return schema(prompt="Wide frontal shot across the empty theater hall.")

    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt=shot.still_prompt,
            qc=QCReport(
                passed=False,
                score=0.4,
                checks=[
                    CheckResult(
                        name="vision_spec",
                        status=CheckStatus.FAILED,
                        hard=True,
                        score=0.4,
                        detail="framing too tight",
                    )
                ],
            ),
        )
    )
    policy = RetryPolicy(RetryConfig(in_place_repair=False), 42, _RecordingLLM())  # type: ignore[arg-type]
    policy.prepare(shot, AssetKind.STILL, can_repair=False)
    assert captured and "framing wide" in captured[0]

    planned_shot = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.CLOSE_UP)
    creative = ShotCreative(
        id=planned_shot.id,
        type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        setting="Rainy Platform",
        still_prompt=(
            "Looking down a long vacant bridge walkway where a tiny distant figure walks "
            "near the far arch."
        ),
        motion_prompt="Locked camera holding steady as the distant figure walks.",
    )
    _apply_creative(planned_shot, creative, manifest.visual_bible)
    assert planned_shot.framing is Framing.WIDE


# ---------------------------------------------------------------------------
# 2. Contradictory prop auto-unbinding & singular hero-prop anti-duplication
# ---------------------------------------------------------------------------


def test_prop_excluded_or_destroyed_detection_and_negative_boundaries() -> None:
    # Excluded / negated intact props -> True
    assert prompts.is_prop_excluded_or_destroyed(
        "Wooden Crate", "wooden_crate", "Empty pier deck with no intact wooden crate visible."
    )
    assert prompts.is_prop_excluded_or_destroyed(
        "Studio Headphones",
        "headphones",
        "Portrait of the vocalist seated alone without headphones.",
    )
    # Destroyed-to-remains states -> True
    assert prompts.is_prop_excluded_or_destroyed(
        "Oak Chest",
        "oak_chest",
        "High-oblique view onto bare floorboards: ONLY splintered wood planks, broken timber "
        "shards, sawdust, and one flat bent iron ring scattered across the deck.",
    )
    assert prompts.is_prop_excluded_or_destroyed(
        "Porcelain Vase",
        "porcelain_vase",
        "The porcelain vase lies completely shattered into shards across the marble tiles.",
    )
    assert prompts.is_prop_excluded_or_destroyed(
        "Leather Journal",
        "leather_journal",
        "The leather journal burned to ashes inside the stone hearth.",
    )

    # Negative boundaries -> MUST remain False so valid hero props stay bound
    assert not prompts.is_prop_excluded_or_destroyed(
        "Crystal Glass",
        "crystal_glass",
        "A single crystal glass rests on the oak bar; no extra empty glasses on the table.",
    )
    assert not prompts.is_prop_excluded_or_destroyed(
        "Vintage Camera",
        "vintage_camera",
        "Close-up of one vintage camera on the tripod, no duplicate cameras in the background.",
    )
    assert not prompts.is_prop_excluded_or_destroyed(
        "Antique Mirror",
        "antique_mirror",
        "A weathered, slightly cracked antique mirror hanging above the fireplace mantle.",
    )
    assert not prompts.is_prop_excluded_or_destroyed(
        "Brass Lantern",
        "brass_lantern",
        "The chipped brass lantern sits intact on the table amid scattered wood splinters.",
    )


def test_planner_prompt_and_vision_spec_unbind_excluded_or_destroyed_props() -> None:
    crate = PropDesign(
        id="shipping_crate", name="Shipping Crate", description="stenciled pine crate"
    )
    lantern = PropDesign(
        id="brass_lantern", name="Brass Lantern", description="aged hurricane lantern"
    )
    shot = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        still_prompt=(
            "Medium overhead view of empty wet dock planks: only scattered splinters and broken "
            "timber shards with no intact shipping crate."
        ),
        shot_props=["shipping_crate"],
    )
    manifest = _make_manifest(shot=shot, props=[crate, lantern])

    # Prompt composer and vision spec omit the excluded/destroyed prop.
    composed = prompts.compose_still_prompt(manifest, shot, props_attached=False)
    assert "Shipping Crate" not in composed
    spec = VisionJudge.specification(shot, manifest)
    assert "Hero prop (Shipping Crate)" not in spec

    # Planner drops excluded/destroyed prop at plan time while keeping positive props.
    planned = _make_shot(shot_type=ShotType.BROLL, framing=Framing.MEDIUM)
    creative = ShotCreative(
        id=planned.id,
        type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        setting="Rainy Platform",
        props=["shipping_crate", "brass_lantern"],
        still_prompt=(
            "Medium shot of the brass lantern glowing beside scattered splinters where the "
            "shipping crate was completely smashed into debris."
        ),
        motion_prompt="Slow subtle drift over the glowing lantern.",
    )
    _apply_creative(planned, creative, manifest.visual_bible)
    assert planned.props == ["brass_lantern"]


def test_compose_still_prompt_enforces_single_instance_when_props_attached() -> None:
    glass = PropDesign(id="crystal_glass", name="Crystal Glass", description="cut crystal tumbler")
    shot = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        still_prompt="Medium shot of a single crystal glass resting on a rain-lit counter.",
        shot_props=["crystal_glass"],
    )
    manifest = _make_manifest(shot=shot, props=[glass])
    composed = prompts.compose_still_prompt(
        manifest,
        shot,
        props_attached=True,
        bound_prop_names={"prop_image": "Crystal Glass"},
    )
    assert "Render strictly one single instance of each referenced hero prop" in composed


def test_runner_auto_unbinds_prop_ref_after_repeated_duplication_or_conflict(
    tmp_path: Path,
) -> None:
    proj_root = tmp_path / "proj"
    proj_root.mkdir(parents=True, exist_ok=True)
    project = Project(proj_root, ProjectConfig())
    lantern_plate = _write_rgb(project.root / "refs" / "lantern.png")
    violin_plate = _write_rgb(project.root / "refs" / "violin.png")
    lantern = PropDesign(
        id="brass_lantern",
        name="Brass Lantern",
        description="aged brass lantern",
        plate=str(lantern_plate.relative_to(project.root)),
    )
    violin = PropDesign(
        id="acoustic_violin",
        name="Acoustic Violin",
        description="dark spruce violin",
        plate=str(violin_plate.relative_to(project.root)),
    )
    shot = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        still_prompt=(
            "Medium shot of one brass lantern beside an acoustic violin on a wooden bench."
        ),
        shot_props=["brass_lantern", "acoustic_violin"],
    )
    manifest = _make_manifest(shot=shot, props=[lantern, violin])
    runner = ShotRunner(
        project=project,
        manifest=manifest,
        comfy=MagicMock(),
        gates=MagicMock(),
        policy=MagicMock(),
        templates={},
        budget=RunBudget(limit=20),
    )

    # Initially both prop references are bound.
    assert [name for name, _ in runner._prop_paths(shot)] == ["Brass Lantern", "Acoustic Violin"]

    # After 1 duplication failure on Brass Lantern, still keep it bound (might be a seed fluke).
    dup_qc = QCReport(
        passed=False,
        score=0.35,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.35,
                detail=(
                    "Unrequested duplication of the singular hero prop: a second brass lantern "
                    "appears at the far edge of the bench."
                ),
            )
        ],
    )
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt=shot.still_prompt,
            qc=dup_qc,
        )
    )
    assert [name for name, _ in runner._prop_paths(shot)] == ["Brass Lantern", "Acoustic Violin"]

    # After 2 failures citing Brass Lantern duplication, auto-unbind ONLY Brass Lantern for gen
    # while keeping Acoustic Violin bound and preserving both for Vision QC.
    shot.still.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.NEW_SEED,
            seed=2,
            prompt=shot.still_prompt,
            qc=dup_qc,
        )
    )
    assert [name for name, _ in runner._prop_paths(shot, for_qc=False)] == ["Acoustic Violin"]
    assert [name for name, _ in runner._prop_paths(shot, for_qc=True)] == [
        "Brass Lantern",
        "Acoustic Violin",
    ]


# ---------------------------------------------------------------------------
# 3. Anti-studio-backdrop enforcement & structural retry classification
# ---------------------------------------------------------------------------


def test_compose_still_prompt_adds_environment_integration_and_respects_studio_sets() -> None:
    shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up of Nadia standing under warm sodium platform lamps at dusk.",
    )
    manifest = _make_manifest(shot=shot)

    # With set plate attached: single Picture N block (adapted on CU) + environment integration.
    with_plate = prompts.compose_still_prompt(
        manifest,
        shot,
        plate_attached=True,
        bound_references=["reference_image", "set_image"],
    )
    assert "The first reference image shows" not in with_plate
    assert "Picture 1 defines" in with_plate and "Picture 2 defines the location" in with_plate
    assert "preserve its architectural materials and palette" in with_plate
    assert "discard the plain studio backdrop and flat studio lighting" in with_plate.lower()

    # Without set plate, when character ref is bound: still enforces environment integration.
    char_only = prompts.compose_still_prompt(
        manifest,
        shot,
        plate_attached=False,
        bound_references=["reference_image", "reference_face"],
    )
    assert "discard the plain studio backdrop and flat studio lighting" in char_only.lower()

    # Genuine studio/cyclorama music video setting must NOT get the anti-studio clause.
    studio_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        setting="White Cyclorama",
        still_prompt="Medium fashion shot of Nadia standing against a seamless white cyclorama.",
    )
    studio_manifest = _make_manifest(
        shot=studio_shot,
        settings=[
            SetDesign(
                name="White Cyclorama",
                description=(
                    "Clean seamless white photography studio cyclorama with soft key light."
                ),
            )
        ],
    )
    studio_prompt = prompts.compose_still_prompt(
        studio_manifest,
        studio_shot,
        plate_attached=True,
        bound_references=["reference_image", "set_image"],
    )
    assert "discard the plain studio backdrop" not in studio_prompt

    # Silhouette shots use their own silhouette lighting directive instead.
    sil_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        still_prompt="Wide backlit dark silhouette of Nadia standing in a foggy doorway.",
    )
    sil_prompt = prompts.compose_still_prompt(
        _make_manifest(shot=sil_shot),
        sil_shot,
        plate_attached=True,
        bound_references=["reference_image", "set_image"],
    )
    assert "discard the plain studio backdrop" not in sil_prompt


def test_retry_blocks_in_place_repair_on_plain_studio_background_failure() -> None:
    shot = _make_shot()
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt=shot.still_prompt,
            path="stills/s01_a01.png",
            qc=QCReport(
                passed=False,
                score=0.25,
                checks=[
                    CheckResult(
                        name="vision_spec",
                        status=CheckStatus.FAILED,
                        hard=True,
                        score=0.25,
                        detail=(
                            "Plain off-white studio background instead of the rainy train platform "
                            "at dusk."
                        ),
                    )
                ],
            ),
        )
    )
    policy = RetryPolicy(RetryConfig(in_place_repair=True), 42, None)
    assert not policy.can_repair_still(shot.still)


# ---------------------------------------------------------------------------
# 4. Stage 4 Frame-1 defect detection & auto-escalation back to Stage 3 still
# ---------------------------------------------------------------------------


def test_vision_verdict_and_vision_checks_record_frame1_defect_only_for_video(
    tmp_path: Path,
) -> None:
    frame = _write_rgb(tmp_path / "f1.png")
    shot = _make_shot(shot_type=ShotType.BROLL, framing=Framing.MEDIUM)
    manifest = _make_manifest(shot=shot)

    assert VisionVerdict(spec_match=0.9, artifact_free=0.9, frame1_defect=None).frame1_defect is (
        False
    )
    assert VisionVerdict(spec_match=0.2, artifact_free=0.3, frame1_defect="true").frame1_defect is (
        True
    )

    judge = _StubVisionJudge(
        VisionVerdict(
            spec_match=0.25,
            artifact_free=0.30,
            character_match=None,
            issues=["Extra empty glass visible at the right edge of Frame 1."],
            fix="Show only a single glass centered on the counter.",
            frame1_defect=True,
        )
    )

    vid_checks = vision_checks(judge, [frame], shot, manifest, AssetKind.VIDEO, 0.7, 0.7)
    vid_spec = next(c for c in vid_checks if c.name == "vision_spec")
    assert vid_spec.status is CheckStatus.FAILED
    assert vid_spec.metrics.get("frame1_defect") == 1.0

    still_checks = vision_checks(judge, [frame], shot, manifest, AssetKind.STILL, 0.7, 0.7)
    still_spec = next(c for c in still_checks if c.name == "vision_spec")
    assert "frame1_defect" not in still_spec.metrics


def test_find_frame1_defect_check_distinguishes_frame1_vs_temporal_contrast() -> None:
    def _fail(detail: str, metrics: dict[str, float] | None = None) -> list[CheckResult]:
        return [
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.25,
                detail=detail,
                metrics=metrics or {},
            )
        ]

    # Positive cases: structured metric or clear Frame-1 defect statements.
    assert _find_frame1_defect_check(_fail("Generic failure", {"frame1_defect": 1.0})) is not None
    assert (
        _find_frame1_defect_check(
            _fail(
                "Extra empty crystal cup visible at the right edge of Frame 1, violating the "
                "explicit exclusion.; Severe motion blur in Frame 2."
            )
        )
        is not None
    )
    assert (
        _find_frame1_defect_check(
            _fail("Forbidden duplicate prop is visible on the table in Frames 1 and 2.")
        )
        is not None
    )

    # Negative boundaries: temporal contrasts referencing Frame 1 as the *good* baseline.
    for temporal_detail in (
        "The muted horn placed on the piano lid in frame 1 vanishes in frames 2 and 3.",
        "Abrupt scene cut or severe temporal discontinuity after frame 1, losing the room.",
        "The acoustic cello vanishes from the stool between frame 1 and frame 2.",
        "Spontaneous bright glow inside the keyhole in frames 2 and 3, contradicting the dark "
        "interior in frame 1.",
        "Severe temporal morphing and scene collapse between frame 1 and frames 2-3.",
        "Extra unrequested figure not present in frame 1 appears in frame 2.",
        "Prop intact in frame 1 turns into smoke in frame 3.",
    ):
        assert _find_frame1_defect_check(_fail(temporal_detail)) is None, temporal_detail


def test_runner_restarts_still_on_video_attempt_1_frame1_defect_and_respects_guards(
    tmp_path: Path,
) -> None:
    cfg = ProjectConfig()
    cfg.retry.max_still_restarts = 1
    cfg.retry.restart_still_on_frame1_defect = True
    proj_root = tmp_path / "proj"
    proj_root.mkdir(parents=True, exist_ok=True)
    project = Project(proj_root, cfg)

    shot = _make_shot(
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        still_prompt="Medium shot of a single ceramic cup on an empty cafe counter.",
    )
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 1
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=10,
            prompt=shot.still_prompt,
            path="stills/s01_a01.png",
        )
    )

    manifest = _make_manifest(shot=shot)
    events: list[str] = []
    fake_router = MagicMock()
    fake_router.resolve.return_value = MagicMock()
    runner = ShotRunner(
        project=project,
        manifest=manifest,
        comfy=MagicMock(),
        gates=MagicMock(),
        policy=MagicMock(),
        templates={"t2i": MagicMock(), "still": MagicMock()},
        budget=RunBudget(limit=20),
        observer=lambda ev: events.append(ev.kind),
        router=fake_router,
    )

    vid_attempt_1 = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=20,
        prompt=shot.motion_prompt,
        path="videos/s01_a01.mp4",
        qc=QCReport(
            passed=False,
            score=0.25,
            checks=[
                CheckResult(
                    name="vision_spec",
                    status=CheckStatus.FAILED,
                    hard=True,
                    score=0.25,
                    detail="Forbidden duplicate cup visible at the right edge of Frame 1.",
                    fix_hint="Render only a single ceramic cup with bare counter to the right.",
                    metrics={"vision_spec": 0.25, "frame1_defect": 1.0},
                )
            ],
        ),
    )
    shot.video.attempts.append(vid_attempt_1)

    # Reviewer-accepted still must NOT be silently overwritten by automatic Frame-1 restart.
    shot.still.accepted_by_reviewer = True
    assert not runner._maybe_restart_still_on_character_fail(shot, shot.video, vid_attempt_1)
    assert shot.still.status is AssetStatus.PASSED
    assert shot.still_restarts == 0

    # Auto-passed still (not reviewer-accepted) triggers immediate Stage 3 still restart.
    shot.still.accepted_by_reviewer = False
    assert runner._maybe_restart_still_on_character_fail(shot, shot.video, vid_attempt_1)
    assert shot.still_restarts == 1
    assert shot.still.status is AssetStatus.PENDING
    assert shot.still.director_note is not None
    assert "already present in frame 1" in shot.still.director_note
    assert "single ceramic cup" in shot.still.director_note
    assert shot.video.status is AssetStatus.PENDING
    assert shot.video.superseded_through == 1
    assert "asset_restarted" in events

    # Second restart is blocked by max_still_restarts=1.
    shot.still.status = AssetStatus.PASSED
    vid_attempt_2 = Attempt(
        number=2,
        strategy=RetryStrategy.INITIAL,
        seed=21,
        prompt=shot.motion_prompt,
        path="videos/s01_a02.mp4",
        qc=vid_attempt_1.qc,
    )
    shot.video.attempts.append(vid_attempt_2)
    assert not runner._maybe_restart_still_on_character_fail(shot, shot.video, vid_attempt_2)
    assert shot.still_restarts == 1

    # Opt-out flag disables Frame-1 restart cleanly.
    shot.still_restarts = 0
    shot.video.superseded_through = 1
    cfg.retry.restart_still_on_frame1_defect = False
    assert not runner._maybe_restart_still_on_character_fail(shot, shot.video, vid_attempt_2)

    # CONTINUE handoff shots must never restart still from video attempt 1.
    cfg.retry.restart_still_on_frame1_defect = True
    shot.continuity = ContinuityMode.CONTINUE
    assert not runner._maybe_restart_still_on_character_fail(shot, shot.video, vid_attempt_2)


def test_prop_negation_does_not_false_positive_across_prepositions_or_unrelated_nouns() -> None:
    for prompt in (
        "No people around the brass lantern on the wet dock.",
        "No shadows on the crystal glass resting on the oak bar.",
        "Without anyone touching the wooden crate in the empty warehouse.",
        "No text on the leather journal beside the candle.",
        "Free of dust on the brass lantern in warm twilight.",
    ):
        assert not prompts.is_prop_excluded_or_destroyed("Brass Lantern", "brass_lantern", prompt)
        assert not prompts.is_prop_excluded_or_destroyed("Crystal Glass", "crystal_glass", prompt)
        assert not prompts.is_prop_excluded_or_destroyed("Wooden Crate", "wooden_crate", prompt)
        assert not prompts.is_prop_excluded_or_destroyed(
            "Leather Journal", "leather_journal", prompt
        )


def test_adversarial_malformed_verdict_and_large_payload_redos_resistance() -> None:
    import time

    # Malformed LLM values for frame1_defect must coerce safely without raising.
    for bad_val in (None, 0, 1, 99, ["true"], {"frame1_defect": True}, "", "false", "no", 3.14):
        verdict = VisionVerdict(spec_match=0.5, artifact_free=0.5, frame1_defect=bad_val)
        assert verdict.frame1_defect is False
    for truthy_val in (True, "true", "TRUE", "yes", "1"):
        verdict = VisionVerdict(spec_match=0.5, artifact_free=0.5, frame1_defect=truthy_val)
        assert verdict.frame1_defect is True

    # Large adversarial payloads must execute in bounded linear time (no catastrophic backtracking).
    long_prompt = ("no intact wooden " * 1500) + (", " * 1500) + ("plain white " * 1500)
    long_detail = ("extra duplicate glass visible in " * 1500) + ("; " * 1500)
    t0 = time.process_time()
    prompts.is_prop_excluded_or_destroyed("Wooden Crate", "wooden_crate", long_prompt)
    prompts.is_face_obscured_prompt(long_prompt)
    _find_frame1_defect_check(
        [
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.2,
                detail=long_detail,
            )
        ]
    )
    elapsed = time.process_time() - t0
    assert elapsed < 2.0, f"Adversarial regex latency too high: {elapsed:.3f}s"


def _restart_runner(tmp_path: Path, shot: Shot) -> tuple[ShotRunner, Project]:
    cfg = ProjectConfig()
    cfg.retry.max_still_restarts = 1
    cfg.retry.restart_still_on_character_fail = True
    proj_root = tmp_path / "proj"
    (proj_root / "stills").mkdir(parents=True, exist_ok=True)
    for n in (1, 2, 3):
        (proj_root / "stills" / f"s01_a0{n}.png").write_bytes(b"fake-png")
    project = Project(proj_root, cfg)
    fake_router = MagicMock()
    fake_router.resolve.return_value = MagicMock()
    runner = ShotRunner(
        project=project,
        manifest=_make_manifest(shot=shot),
        comfy=MagicMock(),
        gates=MagicMock(),
        policy=MagicMock(),
        templates={"t2i": MagicMock(), "still": MagicMock()},
        budget=RunBudget(limit=20),
        router=fake_router,
    )
    return runner, project


def _failed_still(number: int, score: float, *, error: str | None = None) -> Attempt:
    return Attempt(
        number=number,
        strategy=RetryStrategy.INITIAL if number == 1 else RetryStrategy.NEW_SEED,
        seed=10 + number,
        prompt="Medium shot of the vocalist on a terrace at dusk.",
        path=None if error else f"stills/s01_a0{number}.png",
        error=error,
        qc=None if error else QCReport(passed=False, score=score, checks=[]),
    )


def test_reviewer_accepted_still_is_never_restarted_on_character_fail(tmp_path: Path) -> None:
    shot = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 1
    shot.still.accepted_by_reviewer = True
    shot.still.attempts.append(_failed_still(1, 0.61))
    runner, _ = _restart_runner(tmp_path, shot)
    char_fail_vid = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=20,
        prompt=shot.motion_prompt,
        path="videos/s01_a01.mp4",
        qc=QCReport(
            passed=False,
            score=0.4,
            checks=[
                CheckResult(
                    name="vision_character",
                    status=CheckStatus.FAILED,
                    hard=True,
                    score=0.4,
                    detail="Character wardrobe mismatch.",
                )
            ],
        ),
    )
    shot.video.attempts.append(char_fail_vid)
    assert not runner._maybe_restart_still_on_character_fail(shot, shot.video, char_fail_vid)
    assert shot.still.status is AssetStatus.PASSED
    assert shot.still.accepted_by_reviewer is True
    assert shot.still_restarts == 0


def test_blocked_still_restart_goes_to_review_instead_of_pending_limbo(tmp_path: Path) -> None:
    """A restarted still whose attempts ran out (no passing prior) is EXHAUSTED for review.

    It used to stay PENDING forever, stranding the video. It must never be auto-passed either:
    videos only render from stills that passed QC or were accepted by a reviewer.
    """
    from mvdirector.review.policy import review_reasons

    shot = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
    shot.still_restarts = 1
    shot.still.status = AssetStatus.PENDING
    shot.still.attempts_allowed = 2
    shot.still.attempts.extend([_failed_still(1, 0.61), _failed_still(2, 0.74)])
    runner, project = _restart_runner(tmp_path, shot)

    assert runner._restore_prior_passing_still(shot) is False  # no auto-pass of a failed still
    assert shot.still.status is AssetStatus.PENDING
    assert runner._settle_blocked_still_restart(shot) is True
    assert shot.still.status is AssetStatus.EXHAUSTED
    assert shot.still.selected_attempt == 2  # best attempt kept for the reviewer
    assert ReviewReason.EXHAUSTED in review_reasons(shot, runner._manifest, project.config)
    # Idempotent: an already-exhausted still is left alone.
    assert runner._settle_blocked_still_restart(shot) is False


def test_blocked_still_restart_on_rejected_shot_is_left_to_the_reject_flow(tmp_path: Path) -> None:
    from mvdirector.models import Review, ReviewDecision

    shot = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
    shot.still_restarts = 1
    shot.still.status = AssetStatus.PENDING
    shot.still.attempts_allowed = 2
    shot.still.attempts.extend([_failed_still(1, 0.61), _failed_still(2, 0.74)])
    shot.review = Review(required=True, decision=ReviewDecision.REJECTED, note="redo")
    runner, _ = _restart_runner(tmp_path, shot)
    assert runner._settle_blocked_still_restart(shot) is False
    assert shot.still.status is AssetStatus.PENDING


def test_still_restart_with_attempts_left_or_repeated_error_stays_pending(tmp_path: Path) -> None:
    shot = _make_shot(shot_type=ShotType.PERFORMANCE, framing=Framing.MEDIUM)
    shot.still_restarts = 1
    shot.still.status = AssetStatus.PENDING
    shot.still.attempts_allowed = 4
    shot.still.attempts.append(_failed_still(1, 0.61))
    runner, _ = _restart_runner(tmp_path, shot)
    # Attempts remain: the restart can still run, so nothing is settled.
    assert runner._settle_blocked_still_restart(shot) is False
    assert shot.still.status is AssetStatus.PENDING

    # The same hard error twice (e.g. a missing model) stays PENDING for the next run.
    missing = "ComfyUI node error: checkpoint 'flux.safetensors' not found"
    shot.still.attempts_allowed = 3
    shot.still.attempts.extend(
        [_failed_still(2, 0.0, error=missing), _failed_still(3, 0.0, error=missing)]
    )
    assert runner._settle_blocked_still_restart(shot) is False
    assert shot.still.status is AssetStatus.PENDING


def test_shot_planners_ask_for_literal_lighting_verbs() -> None:
    for system in (prompts.SHOTS_SYSTEM, prompts.VISUAL_SHOTS_SYSTEM):
        assert "ignites" in system and "literal" in system
