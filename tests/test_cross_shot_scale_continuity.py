# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for comparative scale anchors, monumental cues, and cross-shot scale continuity QC."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from mvdirector import api, calibrate
from mvdirector.config import ProjectConfig, QCConfig
from mvdirector.errors import ImagesNotSupportedError, LLMError
from mvdirector.models import (
    Analysis,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    BlindGutProfile,
    Character,
    CheckStatus,
    Framing,
    Manifest,
    PhysicalTemperature,
    PropDesign,
    PropState,
    QCReport,
    RetryStrategy,
    SensoryCoordinates,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.planning.planner import _finalize_visual_bible
from mvdirector.planning.renderer import render_motion_prompt, render_still_prompt
from mvdirector.planning.resolver import ResolveContext, resolve_shot_intent
from mvdirector.project import Project
from mvdirector.qc.cross_shot import (
    build_scale_contact_sheet,
    chunk_group_tiles,
    group_stills_for_scale_audit,
    run_cross_shot_scale_audit,
)
from mvdirector.qc.vision import (
    CrossShotScaleOutlier,
    CrossShotScaleVerdict,
    VisionJudge,
    hero_prop_rubric,
)


def _write_still(
    path: Path, color: tuple[int, int, int], size: tuple[int, int] = (320, 180)
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    img[:, :] = color
    Image.fromarray(img).save(path, format="PNG")
    return path


def _make_shot_with_still(
    sid: str,
    idx: int,
    *,
    setting: str,
    props: list[str] | None = None,
    still_rel: str | None = None,
    status: AssetStatus = AssetStatus.PASSED,
    framing: Framing = Framing.MEDIUM,
    shot_type: ShotType = ShotType.PERFORMANCE,
) -> Shot:
    attempts = (
        [
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=idx + 1,
                prompt="scene",
                path=still_rel,
                qc=QCReport(passed=True, score=0.9, checks=[]),
            )
        ]
        if still_rel
        else []
    )
    return Shot(
        id=sid,
        index=idx,
        start=float(idx * 3),
        end=float((idx + 1) * 3),
        type=shot_type,
        framing=framing,
        setting=setting,
        props=props or [],
        still_prompt="Performer stands beside the wooden table holding the lantern.",
        motion_prompt="Performer lifts the lantern steadily.",
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{sid}.wav", start=0.0, end=3.0, head_handle=0.0
        ),
        still=AssetState(
            status=status,
            selected_attempt=1 if still_rel else None,
            attempts_allowed=3,
            attempts=attempts,
        ),
        num_frames=72,
    )


class _FakeScaleLLM:
    def __init__(
        self,
        verdicts: list[CrossShotScaleVerdict] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._verdicts = list(verdicts or [])
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self,
        *,
        system: str,
        content: list[dict[str, Any]],
        schema: type[Any],
        **_kwargs: Any,
    ) -> Any:
        self.calls.append({"system": system, "content": content, "schema": schema})
        if self._error is not None:
            raise self._error
        if self._verdicts:
            return self._verdicts.pop(0)
        return CrossShotScaleVerdict(consistent=True, score=0.95, summary="Consistent scale.")


# ---------------------------------------------------------------------------
# 1. Comparative scale anchors & monumental cues in models, resolver, renderer
# ---------------------------------------------------------------------------


def test_scale_anchor_and_bounds_serialization_and_sanitization() -> None:
    # Default empty fields omitted from serialized manifest dicts
    prop_default = PropDesign(id="lantern", name="brass lantern")
    assert "scale_anchor" not in prop_default.model_dump()
    set_default = SetDesign(name="Studio")
    assert "scale_bounds" not in set_default.model_dump()
    char_default = Character(name="Lead")
    assert "scale_anchor" not in char_default.model_dump()
    vb_default = VisualBible()
    assert "scale_intimate_to_massive" not in vb_default.model_dump()

    # Non-empty fields sanitized (control chars stripped, whitespace normalized) and serialized
    prop = PropDesign(id="box", name="tin box", scale_anchor="fits in\x00one   palm, 5 cm wide")
    assert prop.scale_anchor == "fits in one palm, 5 cm wide"
    assert prop.model_dump()["scale_anchor"] == "fits in one palm, 5 cm wide"

    sd = SetDesign(name="Atelier", scale_bounds="intimate 4m x 5m room, 2.6m ceiling")
    assert sd.model_dump()["scale_bounds"] == "intimate 4m x 5m room, 2.6m ceiling"

    ch = Character(name="Kid", scale_anchor="compact child stature reaching adult waist height")
    assert ch.model_dump()["scale_anchor"] == "compact child stature reaching adult waist height"

    # Config & model bool / inf / range guards
    assert QCConfig().cross_shot_continuity is False
    for bad in (True, False, -0.1, 1.5, math.nan, math.inf):
        with pytest.raises(ValidationError):
            QCConfig(cross_shot_hard_min=bad)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VisualBible(scale_intimate_to_massive=True)  # type: ignore[arg-type]


def test_resolver_and_renderer_emit_scale_anchors_bounds_and_monumental_cues() -> None:
    manifest = Manifest(
        title="ScaleTest",
        duration=12.0,
        fps=24,
        character=Character(
            name="Singer",
            appearance="weathered coat",
            scale_anchor="slender figure, 1.65m tall relative to doorways",
        ),
        visual_bible=VisualBible(
            style="35mm naturalistic cinema",
            scale_intimate_to_massive=0.85,
            settings=[
                SetDesign(
                    name="Cliff Observatory",
                    description="stone terrace overlooking a steep coastal gorge",
                    scale_bounds="wide 20m stone terrace with waist-high parapet",
                    is_exterior=True,
                )
            ],
            props=[
                PropDesign(
                    id="compass",
                    name="brass compass",
                    description="weathered hinged brass casing",
                    scale_anchor="palm-sized, 6 cm diameter",
                    states=[PropState(id="closed", description="lid latched shut")],
                )
            ],
        ),
        shots=[],
    )
    wide_shot = _make_shot_with_still(
        "s001",
        0,
        setting="Cliff Observatory",
        props=["compass"],
        framing=Framing.WIDE,
        shot_type=ShotType.PERFORMANCE,
    )
    wide_shot.prop_states = {"compass": "closed"}

    resolved_wide = resolve_shot_intent(
        manifest, wide_shot, context=ResolveContext(plate_attached=False)
    )
    assert resolved_wide.monumental_scale is True
    assert resolved_wide.set_scale_bounds == "wide 20m stone terrace with waist-high parapet"
    still_wide = render_still_prompt(resolved_wide)
    motion_wide = render_motion_prompt(resolved_wide)
    assert "palm-sized, 6 cm diameter" in still_wide
    assert "wide 20m stone terrace with waist-high parapet" in still_wide
    assert "1.65m tall relative to doorways" in still_wide
    assert "atmospheric perspective haze" in still_wide
    assert "Measured, weighty motion proportional to the monumental scale." in motion_wide

    # With set plate attached, medium/wide still keeps explicit scale bounds lock
    resolved_plate = resolve_shot_intent(
        manifest, wide_shot, context=ResolveContext(plate_attached=True)
    )
    still_plate = render_still_prompt(resolved_plate, bound_references=["set_image"])
    assert "Scale bounds: wide 20m stone terrace with waist-high parapet" in still_plate

    # Close-up shots stay uncluttered: no room scale_bounds, no stature scale, no monumental cue
    cu_shot = _make_shot_with_still(
        "s002",
        1,
        setting="Cliff Observatory",
        framing=Framing.CLOSE_UP,
        shot_type=ShotType.LIPSYNC,
    )
    resolved_cu = resolve_shot_intent(
        manifest, cu_shot, context=ResolveContext(plate_attached=False)
    )
    assert resolved_cu.monumental_scale is False
    still_cu = render_still_prompt(resolved_cu)
    motion_cu = render_motion_prompt(resolved_cu)
    assert "wide 20m stone terrace" not in still_cu
    assert "1.65m tall relative to doorways" not in still_cu
    assert "monumental scale" not in motion_cu


def test_finalize_visual_bible_propagates_blind_gut_scale_coordinate() -> None:
    analysis = Analysis(
        duration=20.0,
        tempo_bpm=90.0,
        beats=[0.0, 2.0, 4.0],
        bars=[0.0, 4.0, 8.0],
        bar_intensity=[0.5, 0.7, 0.9],
        vocal_windows=[],
        blind_gut=BlindGutProfile(
            duration_sec=20.0,
            physical_temperature=PhysicalTemperature(
                sensory_coordinates=SensoryCoordinates(scale_intimate_to_massive=0.82)
            ),
        ),
    )
    manifest = Manifest(title="Monumental", duration=20.0, fps=24, shots=[])
    cfg = ProjectConfig(title="Monumental")
    _finalize_visual_bible(
        manifest,
        cfg,
        analysis,
        "[Chorus]\nAcross the valley",
        "epic cinema",
        video_style=cfg.planning.video_style,
        from_llm=False,
    )
    assert manifest.visual_bible.scale_intimate_to_massive == pytest.approx(0.82)


# ---------------------------------------------------------------------------
# 2. Contact sheet builder, grouping, chunking, and security boundary checks
# ---------------------------------------------------------------------------


def test_grouping_chunking_aspect_preserving_sheet_and_path_escape_guard(tmp_path: Path) -> None:
    # Write 7 distinct stills on the same setting + 2 on a second prop + 1 outside-root escape
    outside = tmp_path.parent / "outside_secret_still.png"
    _write_still(outside, (255, 0, 0))
    proj_root = tmp_path / "proj"
    shots: list[Shot] = []
    for i in range(7):
        rel = f"assets/stills/s{i + 1:03d}.png"
        # Alternate portrait and landscape stills to verify aspect preservation (no stretching)
        size = (180, 320) if i == 1 else (320, 180)
        _write_still(proj_root / rel, (40 + i * 25, 100, 140), size=size)
        shots.append(
            _make_shot_with_still(
                f"s{i + 1:03d}",
                i,
                setting="Glass Conservatory",
                props=["mirror"] if i in (0, 3, 6) else [],
                still_rel=rel,
            )
        )
    # Malicious path traversal attempt must be silently skipped, never read
    escape_shot = _make_shot_with_still(
        "s008",
        7,
        setting="Glass Conservatory",
        still_rel="../../outside_secret_still.png",
    )
    # Unapproved pending still must be skipped when require_approved=True
    pending_rel = "assets/stills/s009.png"
    _write_still(proj_root / pending_rel, (200, 200, 200))
    pending_shot = _make_shot_with_still(
        "s009",
        8,
        setting="Glass Conservatory",
        still_rel=pending_rel,
        status=AssetStatus.PENDING,
    )
    shots.extend([escape_shot, pending_shot])

    manifest = Manifest(
        title="GroupTest",
        duration=27.0,
        fps=24,
        visual_bible=VisualBible(
            settings=[SetDesign(name="Glass Conservatory", scale_bounds="small 5m conservatory")],
            props=[PropDesign(id="mirror", name="standing mirror", scale_anchor="1.9m tall")],
        ),
        shots=shots,
    )
    groups = group_stills_for_scale_audit(manifest, proj_root, require_approved=True)
    assert len(groups) == 2
    set_group = next(g for g in groups if g.kind == "setting")
    prop_group = next(g for g in groups if g.kind == "prop")
    assert [sid for sid, _ in set_group.shots] == [f"s{i + 1:03d}" for i in range(7)]
    assert "s008" not in [sid for sid, _ in set_group.shots]
    assert "s009" not in [sid for sid, _ in set_group.shots]
    assert [sid for sid, _ in prop_group.shots] == ["s001", "s004", "s007"]

    # Chunking pins tile #0 ('s001') as the anchor in every chunk of <= 6 tiles
    chunks = chunk_group_tiles(set_group.shots, max_tiles=6)
    assert len(chunks) == 2
    assert [sid for sid, _ in chunks[0]] == ["s001", "s002", "s003", "s004", "s005", "s006"]
    assert [sid for sid, _ in chunks[1]] == ["s001", "s007"]

    # Contact sheet renders valid RGB uint8 grid with letterboxing on portrait tile (s002)
    sheet = build_scale_contact_sheet(chunks[0], tile_width=256, tile_height=144)
    assert sheet.ndim == 3 and sheet.shape[2] == 3 and sheet.dtype == np.uint8
    # Portrait tile #2 (row 0, col 1) should have dark letterbox margins on left/right edges
    tile2_x0 = 6 + 256 + 6
    tile2_y0 = 6 + 28
    assert tuple(sheet[tile2_y0 + 70, tile2_x0 + 4]) == (12, 12, 16)
    assert tuple(sheet[tile2_y0 + 70, tile2_x0 + 128]) == (65, 100, 140)


# ---------------------------------------------------------------------------
# 3. Vision judge filtering, audit runner, API persistence, and QA edge cases
# ---------------------------------------------------------------------------


def test_cross_shot_audit_flags_valid_outliers_filters_hallucinations_and_persists(
    tmp_path: Path,
) -> None:
    proj = Project(root=tmp_path, config=ProjectConfig(title="AuditAPI"))
    for i in range(3):
        _write_still(tmp_path / f"assets/stills/s{i + 1:03d}.png", (80 + i * 30, 90, 100))
    manifest = Manifest(
        title="AuditAPI",
        duration=9.0,
        fps=24,
        visual_bible=VisualBible(
            settings=[SetDesign(name="Hall", scale_bounds="intimate 5m room")],
            props=[PropDesign(id="clock", name="pocket watch", scale_anchor="5 cm wide")],
        ),
        shots=[
            _make_shot_with_still(
                "s001", 0, setting="Hall", props=["clock"], still_rel="assets/stills/s001.png"
            ),
            _make_shot_with_still(
                "s002", 1, setting="Hall", props=["clock"], still_rel="assets/stills/s002.png"
            ),
            _make_shot_with_still(
                "s003", 2, setting="Hall", props=["clock"], still_rel="assets/stills/s003.png"
            ),
        ],
    )
    proj.save_manifest(manifest)

    fake_llm = _FakeScaleLLM(
        verdicts=[
            # Setting group: s003 expanded to cathedral hall + hallucinated s999 must be dropped
            CrossShotScaleVerdict(
                consistent=True,  # contradictory True forced False when valid outlier exists
                score=0.92,
                summary="s003 room volume expanded drastically.",
                outliers=[
                    CrossShotScaleOutlier(
                        shot_id="s003",
                        drift_kind="room_volume",
                        reason="Room doubled to cathedral scale",
                        fix="Keep compact 5m ceiling and walls matching s001.",
                    ),
                    CrossShotScaleOutlier(
                        shot_id="s999",
                        drift_kind="fixture_scale",
                        reason="Hallucinated shot id",
                    ),
                ],
            ),
            # Prop group: s002 pocket watch inflated to dinner-plate size
            CrossShotScaleVerdict(
                consistent=False,
                score=0.35,
                summary="s002 prop oversized.",
                outliers=[
                    CrossShotScaleOutlier(
                        shot_id="s002",
                        drift_kind="prop_scale",
                        reason="Watch oversized relative to palm",
                        fix="Shrink watch to 5 cm palm-sized proportions.",
                    )
                ],
            ),
        ]
    )

    report = api.audit_cross_shot_stills(
        proj,
        apply_qc_checks=True,
        attach_director_notes=True,
        save_sheets_dir=Path("assets/qa_sheets"),
        llm_client=fake_llm,  # type: ignore[arg-type]
    )
    assert not report.passed
    assert report.flagged_shot_ids == ["s002", "s003"]
    assert len(report.groups) == 2
    # Hallucinated s999 was filtered out, and contradictory score/consistent corrected
    set_res = next(g for g in report.groups if g.kind == "setting")
    assert set_res.consistent is False
    assert set_res.score <= 0.50
    assert [o.shot_id for o in set_res.outliers] == ["s003"]
    assert set_res.contact_sheet_paths and (tmp_path / set_res.contact_sheet_paths[0]).is_file()

    # Manifest saved with advisory cross_shot_scale checks and director notes
    reloaded = proj.load_manifest()
    by_id = {s.id: s for s in reloaded.shots}
    s1_chk = next(c for c in by_id["s001"].still.selected.qc.checks if c.name == "cross_shot_scale")  # type: ignore[union-attr]
    s2_chk = next(c for c in by_id["s002"].still.selected.qc.checks if c.name == "cross_shot_scale")  # type: ignore[union-attr]
    s3_chk = next(c for c in by_id["s003"].still.selected.qc.checks if c.name == "cross_shot_scale")  # type: ignore[union-attr]
    assert s1_chk.status is CheckStatus.PASSED and s1_chk.hard is False
    assert s2_chk.status is CheckStatus.FAILED and "prop_scale" in s2_chk.detail
    assert s3_chk.status is CheckStatus.FAILED and "room_volume" in s3_chk.detail
    assert "Shrink watch" in (by_id["s002"].still.director_note or "")
    assert "Keep compact 5m ceiling" in (by_id["s003"].still.director_note or "")


def test_qa_adversarial_verdict_coercion_errors_and_security_guards(tmp_path: Path) -> None:
    # Malformed / null / cased / control-char VLM payload coerces cleanly
    v = CrossShotScaleVerdict.model_validate(
        {
            "consistent": True,
            "score": 0.88,
            "summary": None,
            "outliers": [
                {
                    "shot_id": "s002\x00",
                    "drift_kind": "Room-Volume",
                    "reason": "Too\x1bbig",
                    "fix": None,
                }
            ],
        }
    )
    assert v.summary == ""
    assert v.outliers[0].shot_id == "s002"
    assert v.outliers[0].drift_kind == "room_volume"
    assert v.outliers[0].reason == "Too big"
    assert v.outliers[0].fix == ""

    # ImagesNotSupportedError and LLMError degrade cleanly to skipped_reason (never crash)
    for i in range(2):
        _write_still(tmp_path / f"assets/stills/s{i + 1:03d}.png", (100, 100, 100))
    manifest = Manifest(
        title="Err",
        duration=6.0,
        fps=24,
        shots=[
            _make_shot_with_still("s001", 0, setting="Room", still_rel="assets/stills/s001.png"),
            _make_shot_with_still("s002", 1, setting="Room", still_rel="assets/stills/s002.png"),
        ],
    )
    rep_nosup = run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        VisionJudge(_FakeScaleLLM(error=ImagesNotSupportedError("no vision"))),  # type: ignore[arg-type]
    )
    assert rep_nosup.passed and rep_nosup.groups[0].skipped_reason
    rep_err = run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        VisionJudge(_FakeScaleLLM(error=LLMError("bad json"))),  # type: ignore[arg-type]
        transient_retries=0,
    )
    assert rep_err.passed and "unavailable" in rep_err.groups[0].skipped_reason

    # save_sheets_dir outside project root is rejected (path traversal guard)
    with pytest.raises(ValueError, match="must stay inside project root"):
        run_cross_shot_scale_audit(
            manifest,
            tmp_path,
            VisionJudge(_FakeScaleLLM()),  # type: ignore[arg-type]
            save_sheets_dir=Path("../escaped_dir"),
        )

    # Hero-prop rubric includes real-world hand/body proportion check & calibrate maps metrics
    rubric = hero_prop_rubric(["lantern"])
    assert "hand/body proportions" in rubric
    assert "cross_shot_score" in calibrate.METRIC_CONFIG
    assert "cross_shot_outliers" in calibrate._IGNORED_METRICS


def test_qa_stress_large_multi_set_chunked_audit(tmp_path: Path) -> None:
    """Stress test: 24 stills across 2 settings + 1 prop -> multi-chunk anchored sheets."""
    shots: list[Shot] = []
    for i in range(24):
        sid = f"s{i + 1:03d}"
        rel = f"assets/stills/{sid}.png"
        _write_still(tmp_path / rel, (40 + (i * 9) % 180, 110, 130), size=(240, 135))
        shots.append(
            _make_shot_with_still(
                sid,
                i,
                setting="Hall A" if i < 14 else "Courtyard B",
                props=["lantern"] if i % 2 == 0 else [],
                still_rel=rel,
            )
        )
    manifest = Manifest(
        title="StressScale",
        duration=72.0,
        fps=24,
        visual_bible=VisualBible(
            settings=[
                SetDesign(name="Hall A", scale_bounds="10m hall"),
                SetDesign(name="Courtyard B", scale_bounds="15m stone courtyard"),
            ],
            props=[PropDesign(id="lantern", name="brass lantern", scale_anchor="25 cm tall")],
        ),
        shots=shots,
    )
    fake_llm = _FakeScaleLLM()
    report = run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        VisionJudge(fake_llm),  # type: ignore[arg-type]
        apply_qc_checks=True,
    )
    assert report.passed
    assert len(report.groups) == 3
    # 14 shots -> 3 chunks, 10 shots -> 2 chunks, 12 prop shots -> 3 chunks = 8 VLM calls total
    assert len(fake_llm.calls) == 8
