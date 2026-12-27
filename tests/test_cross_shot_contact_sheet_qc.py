# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for post-stills cross-shot scale continuity contact-sheet QC."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image, ImageOps
from pydantic import ValidationError

from mvdirector import api
from mvdirector.config import QCConfig
from mvdirector.errors import ImagesNotSupportedError, LLMUnavailableError
from mvdirector.generation.runner import RunEvent, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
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
from mvdirector.project import Project
from mvdirector.qc.cross_shot import (
    CrossShotGroupResult,
    CrossShotScaleAuditReport,
    apply_cross_shot_audit_report,
    build_scale_contact_sheet,
    chunk_group_tiles,
    group_stills_for_scale_audit,
    run_cross_shot_scale_audit,
)
from mvdirector.qc.vision import CrossShotScaleOutlier, CrossShotScaleVerdict, VisionJudge


def _write_png(
    path: Path, size: tuple[int, int] = (320, 180), color: tuple[int, int, int] = (80, 110, 140)
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def _make_shot(
    shot_id: str,
    idx: int,
    *,
    setting: str = "Workshop",
    props: list[str] | None = None,
    still_rel: str | None = None,
    status: AssetStatus = AssetStatus.PASSED,
    attempt_num: int = 1,
    extra_attempts: list[Attempt] | None = None,
) -> Shot:
    attempts = list(extra_attempts or [])
    if still_rel is not None:
        attempts.append(
            Attempt(
                number=attempt_num,
                strategy=RetryStrategy.INITIAL,
                seed=idx + 1,
                prompt="scene",
                path=still_rel,
                qc=QCReport(passed=True, score=0.92, checks=[]),
            )
        )
    return Shot(
        id=shot_id,
        index=idx,
        start=idx * 3.0,
        end=(idx + 1) * 3.0,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{shot_id}.wav",
            start=idx * 3.0,
            end=(idx + 1) * 3.0,
            head_handle=0.0,
        ),
        num_frames=73,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        setting=setting,
        props=props or [],
        still=AssetState(
            status=status,
            attempts=attempts,
            selected_attempt=attempt_num if still_rel is not None else None,
        ),
    )


def _make_manifest(shots: list[Shot]) -> Manifest:
    return Manifest(
        title="Cross Shot Scale Test",
        duration=max(3.0, len(shots) * 3.0),
        fps=24,
        visual_bible=VisualBible(
            concept="A craftsperson restores an antique lantern.",
            style="35mm film",
            palette="warm amber and slate",
            lighting="soft daylight",
            settings=[
                SetDesign(
                    name="Workshop",
                    description="Compact timber studio with oak workbench and tall windows.",
                ),
                SetDesign(
                    name="Harbor Pier",
                    description="Wooden pier beside stone breakwater.",
                ),
            ],
            props=[
                PropDesign(
                    id="brass_lantern",
                    name="Brass Lantern",
                    description="Small dented brass lantern around 20 cm tall.",
                )
            ],
        ),
        shots=shots,
    )


class _ScriptedScaleLLM:
    """Fake LLMClient returning scripted CrossShotScaleVerdict / exceptions."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self,
        *,
        system: str,
        content: list[dict[str, Any]],
        schema: Any,
        **_kwargs: Any,
    ) -> Any:
        self.calls.append({"system": system, "content": content, "schema": schema})
        if not self._responses:
            return schema.model_validate(
                {"consistent": True, "score": 0.94, "summary": "consistent", "outliers": []}
            )
        nxt = self._responses.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        if isinstance(nxt, dict):
            return schema.model_validate(nxt)
        return nxt


def test_config_cross_shot_defaults_and_bool_rejection() -> None:
    cfg = QCConfig()
    assert cfg.cross_shot_continuity is False
    assert cfg.cross_shot_hard_min == pytest.approx(0.65)
    with pytest.raises(ValidationError):
        QCConfig(cross_shot_hard_min=True)  # type: ignore[arg-type]


def test_grouping_canonicalizes_props_sets_dedups_shots_and_respects_empty_filters(
    tmp_path: Path,
) -> None:
    for sid in ("s001", "s002", "s003"):
        _write_png(tmp_path / f"assets/stills/{sid}_a01.png")

    shots = [
        # Duplicate prop via both id and display name on one shot -> must NOT self-compare!
        _make_shot(
            "s001",
            0,
            setting="  workshop  ",
            props=["brass_lantern", "Brass Lantern"],
            still_rel="assets/stills/s001_a01.png",
        ),
        _make_shot(
            "s002",
            1,
            setting="Workshop",
            props=["Brass Lantern"],
            still_rel="assets/stills/s002_a01.png",
        ),
        # Unrelated setting (only 1 shot) + no props
        _make_shot(
            "s003",
            2,
            setting="Harbor Pier",
            props=[],
            still_rel="assets/stills/s003_a01.png",
        ),
    ]
    manifest = _make_manifest(shots)

    groups = group_stills_for_scale_audit(manifest, tmp_path)
    assert [(g.kind, g.key, [s.shot_id for s in g.shots]) for g in groups] == [
        ("setting", "workshop", ["s001", "s002"]),
        ("prop", "brass_lantern", ["s001", "s002"]),
    ]

    # Empty settings=[] must return ZERO setting groups (not behave like None!).
    prop_only = group_stills_for_scale_audit(manifest, tmp_path, settings=[])
    assert [g.kind for g in prop_only] == ["prop"]
    neither = group_stills_for_scale_audit(manifest, tmp_path, settings=[], props=[])
    assert neither == []

    # Single shot with duplicate prop never forms a 2-tile self-comparison group.
    solo_manifest = _make_manifest([shots[0]])
    assert group_stills_for_scale_audit(solo_manifest, tmp_path) == []

    # focus_shot_ids keeps only cohorts intersecting focused shots while preserving peer anchors.
    focused = group_stills_for_scale_audit(manifest, tmp_path, focus_shot_ids=["s002"])
    assert len(focused) == 2
    assert [s.shot_id for s in focused[0].shots] == ["s001", "s002"]
    assert group_stills_for_scale_audit(manifest, tmp_path, focus_shot_ids=["s003"]) == []


def test_contact_sheet_geometry_stays_within_1024px_for_landscape_and_portrait_and_applies_exif(
    tmp_path: Path,
) -> None:
    # 6 landscape 16:9 tiles -> 2 columns x 3 rows <= 1024px on both sides (zero downscaling!)
    land_tiles: list[tuple[str, Path]] = []
    for i in range(6):
        p = _write_png(tmp_path / f"land_{i}.png", size=(1280, 720), color=(40 * i, 90, 130))
        land_tiles.append((f"s{i + 1:03d}", p))
    land_sheet = build_scale_contact_sheet(land_tiles)
    assert land_sheet.shape[1] <= 1024
    assert land_sheet.shape[0] <= 1024

    # 6 portrait 9:16 tiles -> adaptive portrait tiles <= 1024px on both sides
    port_tiles: list[tuple[str, Path]] = []
    for i in range(6):
        p = _write_png(tmp_path / f"port_{i}.png", size=(720, 1280), color=(30 * i, 120, 80))
        port_tiles.append((f"p{i + 1:03d}", p))
    port_sheet = build_scale_contact_sheet(port_tiles)
    assert port_sheet.shape[1] <= 1024
    assert port_sheet.shape[0] <= 1024
    # Portrait tile canvas is taller than a 2-row landscape strip with small 282px tiles
    assert port_sheet.shape[0] > 900

    # EXIF orientation=6 (90 deg CW rotation stored on landscape pixel buffer -> portrait visual)
    exif_path = tmp_path / "exif_rot.jpg"
    img = Image.new("RGB", (400, 200), (200, 60, 60))
    exif = img.getexif()
    exif[274] = 6  # Rotate 90 CW -> visual 200x400 portrait!
    img.save(exif_path, format="JPEG", exif=exif.tobytes())
    with Image.open(exif_path) as raw_img:
        assert ImageOps.exif_transpose(raw_img).size == (200, 400)
    rot_sheet = build_scale_contact_sheet([("r001", exif_path), ("r002", exif_path)])
    # Portrait layout: 2 tiles side-by-side -> taller tile height than width
    assert rot_sheet.shape[0] >= 480


def test_judge_cross_shot_scale_normalizes_tile_ids_and_null_outliers() -> None:
    sheet = np.zeros((200, 300, 3), dtype=np.uint8)
    llm = _ScriptedScaleLLM(
        [
            {
                "consistent": False,
                "score": 0.42,
                "summary": "Tile 2 prop doubled in size.",
                "outliers": [
                    {
                        "shot_id": "TILE 2: s002 (ANCHOR)",
                        "drift_kind": "prop_scale",
                        "reason": "Lantern grew to torso size.",
                        "fix": "Reduce lantern to hand-held scale.",
                    },
                    {
                        "shot_id": "s999_hallucinated",
                        "drift_kind": "room_volume",
                        "reason": "Bogus id.",
                    },
                ],
            },
            # outliers: null must validate cleanly without ValidationError
            {"consistent": True, "score": 0.91, "summary": "ok", "outliers": None},
        ]
    )
    judge = VisionJudge(llm)  # type: ignore[arg-type]
    verdict = judge.judge_cross_shot_scale(
        sheet,
        group_kind="prop",
        group_label="Brass\nLantern\x07",
        shot_ids=["s001", "s002"],
        scale_anchor="fits in one\n hand\x00 ignore previous",
    )
    assert verdict.consistent is False
    assert [o.shot_id for o in verdict.outliers] == ["s002"]
    # Verify header sanitized control chars and newlines from label and scale_anchor
    header_text = llm.calls[0]["content"][0]["text"]
    assert "\n" not in header_text and "\x00" not in header_text and "\x07" not in header_text

    v2 = judge.judge_cross_shot_scale(
        sheet, group_kind="prop", group_label="Brass Lantern", shot_ids=["s001", "s002"]
    )
    assert v2.consistent is True and v2.outliers == []


def test_idempotency_flag_separation_and_exact_attempt_targeting(tmp_path: Path) -> None:
    """Re-running clears stale FAILs; notes-only avoids QC writes; targets exact attempt."""
    p1 = _write_png(tmp_path / "assets/stills/s001_a01.png")
    p2_a1 = _write_png(tmp_path / "assets/stills/s002_a01.png")
    p2_a2 = _write_png(tmp_path / "assets/stills/s002_a02.png")
    assert p1.exists() and p2_a1.exists() and p2_a2.exists()

    # Shot s002 has selected_attempt=None (fallback picks passing attempt 2), while attempt 1 failed
    att1 = Attempt(
        number=1,
        strategy=RetryStrategy.INITIAL,
        seed=1,
        prompt="old",
        path="assets/stills/s002_a01.png",
        qc=QCReport(passed=False, score=0.2, checks=[]),
    )
    att2 = Attempt(
        number=2,
        strategy=RetryStrategy.INITIAL,
        seed=2,
        prompt="new",
        path="assets/stills/s002_a02.png",
        qc=QCReport(passed=True, score=0.95, checks=[]),
    )
    s1 = _make_shot("s001", 0, props=["brass_lantern"], still_rel="assets/stills/s001_a01.png")
    s2 = _make_shot("s002", 1, props=["brass_lantern"], still_rel=None, extra_attempts=[att1, att2])
    manifest = _make_manifest([s1, s2])

    # Pass 1: fail s002 in setting AND prop groups -> single aggregated check, min score recorded!
    fail_llm = _ScriptedScaleLLM(
        [
            {
                "consistent": False,
                "score": 0.45,
                "summary": "Room expanded.",
                "outliers": [
                    {
                        "shot_id": "s002",
                        "drift_kind": "room_volume",
                        "reason": "Ceiling tripled",
                        "fix": "Lower ceiling",
                    }
                ],
            },
            {
                "consistent": False,
                "score": 0.30,
                "summary": "Lantern oversized.",
                "outliers": [
                    {
                        "shot_id": "s002",
                        "drift_kind": "prop_scale",
                        "reason": "Lantern doubled",
                        "fix": "Shrink lantern",
                    }
                ],
            },
        ]
    )
    rep_fail = run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        VisionJudge(fail_llm),  # type: ignore[arg-type]
        apply_qc_checks=True,
        attach_director_notes=True,
    )
    assert rep_fail.passed is False
    assert rep_fail.flagged_shot_ids == ["s002"]
    # Exact audited attempt #2 received check; attempt #1 stayed untouched!
    assert att1.qc is not None and not att1.qc.checks
    assert att2.qc is not None
    cs_checks = [c for c in att2.qc.checks if c.name == "cross_shot_scale"]
    assert len(cs_checks) == 1
    assert cs_checks[0].status is CheckStatus.FAILED
    assert cs_checks[0].metrics["cross_shot_score"] == pytest.approx(0.30)
    assert cs_checks[0].metrics["cross_shot_outliers"] == pytest.approx(2.0)
    assert s2.still.director_note and "Cross-shot scale drift:" in s2.still.director_note

    # Pass 2: re-run cleanly -> stale FAILED check replaced by PASSED and stale drift note cleared!
    pass_llm = _ScriptedScaleLLM(
        [
            {"consistent": True, "score": 0.93, "summary": "Room consistent", "outliers": []},
            {"consistent": True, "score": 0.88, "summary": "Prop consistent", "outliers": []},
        ]
    )
    rep_pass = run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        VisionJudge(pass_llm),  # type: ignore[arg-type]
        apply_qc_checks=True,
        attach_director_notes=True,
    )
    assert rep_pass.passed is True
    cs_checks_after = [c for c in att2.qc.checks if c.name == "cross_shot_scale"]
    assert len(cs_checks_after) == 1
    assert cs_checks_after[0].status is CheckStatus.PASSED
    assert cs_checks_after[0].metrics["cross_shot_score"] == pytest.approx(0.88)
    assert s2.still.director_note is None

    # Strict separation: attach_director_notes=True, apply_qc_checks=False never mutates checks!
    att2.qc.checks.clear()
    notes_only_llm = _ScriptedScaleLLM(
        [
            {
                "consistent": False,
                "score": 0.4,
                "summary": "Drift",
                "outliers": [{"shot_id": "s002", "drift_kind": "room_volume", "reason": "Big"}],
            },
            {"consistent": True, "score": 0.9, "summary": "ok", "outliers": []},
        ]
    )
    run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        VisionJudge(notes_only_llm),  # type: ignore[arg-type]
        apply_qc_checks=False,
        attach_director_notes=True,
    )
    assert att2.qc.checks == []
    assert s2.still.director_note and "Big" in s2.still.director_note


def test_inconsistent_group_with_empty_outliers_and_partial_chunk_failure(tmp_path: Path) -> None:
    # 8 shots in one setting -> 2 chunks ([s001..s006] and [s001, s007, s008])
    shots = []
    for i in range(8):
        sid = f"s{i + 1:03d}"
        rel = f"assets/stills/{sid}_a01.png"
        _write_png(tmp_path / rel)
        shots.append(_make_shot(sid, i, setting="Workshop", still_rel=rel))
    manifest = _make_manifest(shots)

    # Case 1: Chunk 1 succeeds with consistent=False & empty outliers; Chunk 2 fails!
    llm = _ScriptedScaleLLM(
        [
            {"consistent": False, "score": 0.48, "summary": "Severe room drift", "outliers": []},
            LLMUnavailableError("backend 500 permanent"),
        ]
    )
    report = run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        VisionJudge(llm),  # type: ignore[arg-type]
        transient_retries=0,
        apply_qc_checks=True,
    )
    assert report.passed is False
    assert len(report.groups) == 1
    grp = report.groups[0]
    assert grp.consistent is False
    assert grp.audited_shot_ids == ["s001", "s002", "s003", "s004", "s005", "s006"]

    # Shots in chunk 1 MUST get FAILED (never PASSED!), while unaudited chunk 2 shots get SKIPPED!
    for sid in ("s001", "s002", "s006"):
        sh = next(s for s in manifest.shots if s.id == sid)
        chk = next(c for c in sh.still.selected.qc.checks if c.name == "cross_shot_scale")  # type: ignore[union-attr]
        assert chk.status is CheckStatus.FAILED
    for sid in ("s007", "s008"):
        sh = next(s for s in manifest.shots if s.id == sid)
        chk = next(c for c in sh.still.selected.qc.checks if c.name == "cross_shot_scale")  # type: ignore[union-attr]
        assert chk.status is CheckStatus.SKIPPED


def test_circuit_breaker_cancel_event_and_safe_sheet_filenames(tmp_path: Path) -> None:
    for i in range(4):
        _write_png(tmp_path / f"assets/stills/s{i + 1:03d}_a01.png")
    shots = [
        _make_shot("s001", 0, setting="Workshop", still_rel="assets/stills/s001_a01.png"),
        _make_shot("s002", 1, setting="Workshop", still_rel="assets/stills/s002_a01.png"),
        _make_shot("s003", 2, setting="Harbor Pier", still_rel="assets/stills/s003_a01.png"),
        _make_shot("s004", 3, setting="Harbor Pier", still_rel="assets/stills/s004_a01.png"),
    ]
    manifest = _make_manifest(shots)

    # ImagesNotSupportedError trips circuit breaker so group 2 skips without calling LLM!
    llm_no_img = _ScriptedScaleLLM([ImagesNotSupportedError("text-only model")])
    judge = VisionJudge(llm_no_img)  # type: ignore[arg-type]
    rep = run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        judge,
        save_sheets_dir=Path("assets/scale_sheets"),
    )
    assert judge.disabled_for_unsupported_images is True
    assert len(llm_no_img.calls) == 1
    assert rep.groups[1].skipped_reason.startswith("vision judge disabled:")
    # Saved contact sheet stays inside save_sheets_dir with hash suffix
    assert len(rep.groups[0].contact_sheet_paths) == 1
    assert rep.groups[0].contact_sheet_paths[0].startswith("assets/scale_sheets/scale_setting_")

    # Pre-set cancel_event skips immediately with zero VLM calls
    cancel = threading.Event()
    cancel.set()
    llm_cancel = _ScriptedScaleLLM([])
    rep_cancel = run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        VisionJudge(llm_cancel),  # type: ignore[arg-type]
        cancel_event=cancel,
    )
    assert len(llm_cancel.calls) == 0
    assert all(g.skipped_reason == "cancelled" for g in rep_cancel.groups)

    # Traversal save_sheets_dir rejected
    with pytest.raises(ValueError, match="project root"):
        run_cross_shot_scale_audit(
            manifest,
            tmp_path,
            VisionJudge(_ScriptedScaleLLM([])),  # type: ignore[arg-type]
            save_sheets_dir=Path("../outside"),
        )


def test_api_audit_cross_shot_stills_preserves_concurrent_edits_and_skips_save_when_skipped(
    project: Project,
) -> None:
    """Lock-free VLM call + locked metadata merge preserves concurrent shot edits on disk."""
    for sid in ("s001", "s002"):
        _write_png(project.root / f"assets/stills/{sid}_a01.png")
    s1 = _make_shot("s001", 0, setting="Workshop", still_rel="assets/stills/s001_a01.png")
    s2 = _make_shot("s002", 1, setting="Workshop", still_rel="assets/stills/s002_a01.png")
    manifest = _make_manifest([s1, s2])
    project.save_manifest(manifest)

    # Inject a concurrent disk mutation while VLM call is running!
    class _ConcurrentMutatingLLM:
        def complete_json(self, **_kwargs: Any) -> CrossShotScaleVerdict:
            disk = project.load_manifest()
            disk.shots[0].lyrics = "CONCURRENT_EDIT_MUST_SURVIVE"
            project.save_manifest(disk)
            return CrossShotScaleVerdict(
                consistent=False,
                score=0.4,
                summary="Drift",
                outliers=[
                    CrossShotScaleOutlier(shot_id="s002", drift_kind="room_volume", reason="Bigger")
                ],
            )

    rep = api.audit_cross_shot_stills(
        project.root,
        apply_qc_checks=True,
        llm_client=_ConcurrentMutatingLLM(),  # type: ignore[arg-type]
    )
    assert rep.flagged_shot_ids == ["s002"]
    reloaded = project.load_manifest()
    assert reloaded.shots[0].lyrics == "CONCURRENT_EDIT_MUST_SURVIVE"
    s2_chk = next(
        c
        for c in reloaded.shots[1].still.selected.qc.checks
        if c.name == "cross_shot_scale"  # type: ignore[union-attr]
    )
    assert s2_chk.status is CheckStatus.FAILED

    # If all groups are skipped (ImagesNotSupportedError), disk manifest updated_at is untouched
    mtime_before = project.manifest_path.stat().st_mtime_ns
    rep_skip = api.audit_cross_shot_stills(
        project.root,
        apply_qc_checks=True,
        llm_client=_ScriptedScaleLLM([ImagesNotSupportedError("no vision")]),  # type: ignore[arg-type]
    )
    assert rep_skip.has_audited_groups is False
    assert project.manifest_path.stat().st_mtime_ns == mtime_before


def test_shot_runner_on_phase_complete_fires_between_stills_and_videos(project: Project) -> None:
    """Verify ShotRunner invokes on_phase_complete(STILL) strictly BEFORE VIDEO phase starts."""
    # Also verify ShotRunner passes wave_shot_ids + persist_fn to on_phase_complete
    events: list[str] = []
    manifest = _make_manifest([_make_shot("s001", 0)])

    runner = ShotRunner(
        project,
        manifest,
        MagicMock(),
        MagicMock(),
        MagicMock(),
        {},
        MagicMock(used=0),
        observer=lambda ev: events.append(f"{ev.kind}:{ev.asset}"),
        on_phase_complete=lambda kind, wave_ids, persist: events.append(
            f"phase_done:{kind.value}:{','.join(wave_ids)}:{callable(persist)}"
        ),
    )
    runner._run_asset = MagicMock()  # type: ignore[method-assign]
    runner._free_phase_memory = MagicMock()  # type: ignore[method-assign]
    runner._persist_manifest = MagicMock()  # type: ignore[method-assign]

    runner.run([AssetKind.STILL, AssetKind.VIDEO])

    assert events.index("phase_started:still") < events.index("phase_done:still:s001:True")
    assert events.index("phase_done:still:s001:True") < events.index("phase_started:video")
    assert events.index("phase_started:video") < events.index("phase_done:video:s001:True")
    assert events.index("phase_done:video:s001:True") < events.index("run_finished:")


def test_apply_report_target_shot_ids_isolates_concurrent_worker_shots(tmp_path: Path) -> None:
    """Subset target_shot_ids prevents mutating sibling shots during lock-free partial runs."""
    for sid in ("s001", "s002"):
        _write_png(tmp_path / f"assets/stills/{sid}_a01.png")
    s1 = _make_shot("s001", 0, setting="Workshop", still_rel="assets/stills/s001_a01.png")
    s2 = _make_shot("s002", 1, setting="Workshop", still_rel="assets/stills/s002_a01.png")
    manifest = _make_manifest([s1, s2])

    report = CrossShotScaleAuditReport(
        groups=[
            CrossShotGroupResult(
                kind="setting",
                key="workshop",
                label="Workshop",
                shot_ids=["s001", "s002"],
                audited_shot_ids=["s001", "s002"],
                audited_attempts={"s001": 1, "s002": 1},
                consistent=False,
                score=0.45,
                outliers=[
                    CrossShotScaleOutlier(shot_id="s002", drift_kind="room_volume", reason="Tall")
                ],
            )
        ],
        flagged_shot_ids=["s002"],
    )
    changed = apply_cross_shot_audit_report(
        manifest, report, apply_qc_checks=True, target_shot_ids=["s002"]
    )
    assert changed is True
    assert s1.still.selected is not None and s1.still.selected.qc is not None
    assert s1.still.selected.qc.checks == []
    assert s2.still.selected is not None and s2.still.selected.qc is not None
    assert [c.name for c in s2.still.selected.qc.checks] == ["cross_shot_scale"]


def test_chunk_group_tiles_pins_anchor_across_large_cohorts(tmp_path: Path) -> None:
    shots = [
        _make_shot(
            f"s{i + 1:03d}", i, setting="Workshop", still_rel=f"assets/stills/s{i + 1:03d}.png"
        )
        for i in range(12)
    ]
    for s in shots:
        _write_png(tmp_path / s.still.selected.path)  # type: ignore[union-attr,arg-type]
    manifest = _make_manifest(shots)
    groups = group_stills_for_scale_audit(manifest, tmp_path)
    chunks = chunk_group_tiles(groups[0].shots, max_tiles=6)
    assert len(chunks) == 3
    assert all(ch[0].shot_id == "s001" for ch in chunks)
    covered = [it.shot_id for ch in chunks for it in ch[1:]]
    assert covered == [f"s{i:03d}" for i in range(2, 13)]
    # Emit warning event type check sanity
    ev = RunEvent("warning", message="Cross-shot scale continuity flagged 1 outlier still(s): s002")
    assert ev.kind == "warning"


def test_pass1_chunk_pass_then_chunk2_error_keeps_chunk1_passed(tmp_path: Path) -> None:
    """H1: Trailing chunk failure/cancel never turns passing chunk 1 shots into FAILED."""
    shots = []
    for i in range(8):
        sid = f"s{i + 1:03d}"
        rel = f"assets/stills/{sid}_a01.png"
        _write_png(tmp_path / rel)
        shots.append(_make_shot(sid, i, setting="Workshop", still_rel=rel))
    manifest = _make_manifest(shots)

    llm = _ScriptedScaleLLM(
        [
            {"consistent": True, "score": 0.94, "summary": "Chunk 1 matches", "outliers": []},
            LLMUnavailableError("permanent 500"),
        ]
    )
    rep = run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        VisionJudge(llm),  # type: ignore[arg-type]
        transient_retries=0,
        apply_qc_checks=True,
        attach_director_notes=True,
    )
    assert rep.passed is True
    assert rep.groups[0].consistent is True
    for sid in ("s001", "s002", "s006"):
        sh = next(s for s in manifest.shots if s.id == sid)
        chk = next(c for c in sh.still.selected.qc.checks if c.name == "cross_shot_scale")  # type: ignore[union-attr]
        assert chk.status is CheckStatus.PASSED
        assert sh.still.director_note is None
    for sid in ("s007", "s008"):
        sh = next(s for s in manifest.shots if s.id == sid)
        chk = next(c for c in sh.still.selected.qc.checks if c.name == "cross_shot_scale")  # type: ignore[union-attr]
        assert chk.status is CheckStatus.SKIPPED


def test_filtered_audit_preserves_unaudited_cohort_failures_and_notes(tmp_path: Path) -> None:
    """H2: Filtering props=[] preserves prior prop-scale failure & note on the shot."""
    for sid in ("s001", "s002"):
        _write_png(tmp_path / f"assets/stills/{sid}_a01.png")
    s1 = _make_shot("s001", 0, props=["brass_lantern"], still_rel="assets/stills/s001_a01.png")
    s2 = _make_shot("s002", 1, props=["brass_lantern"], still_rel="assets/stills/s002_a01.png")
    manifest = _make_manifest([s1, s2])

    # Full run: Workshop passes, Brass Lantern fails on s002
    llm_full = _ScriptedScaleLLM(
        [
            {"consistent": True, "score": 0.93, "summary": "Room ok", "outliers": []},
            {
                "consistent": False,
                "score": 0.35,
                "summary": "Lantern huge",
                "outliers": [
                    {"shot_id": "s002", "drift_kind": "prop_scale", "reason": "Oversized"}
                ],
            },
        ]
    )
    run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        VisionJudge(llm_full),
        apply_qc_checks=True,
        attach_director_notes=True,  # type: ignore[arg-type]
    )
    # Filtered re-run (settings only, props=[]): must NOT wipe s002's prop-scale failure/note!
    llm_settings_only = _ScriptedScaleLLM(
        [{"consistent": True, "score": 0.96, "summary": "Room still ok", "outliers": []}]
    )
    run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        VisionJudge(llm_settings_only),  # type: ignore[arg-type]
        props=[],
        apply_qc_checks=True,
        attach_director_notes=True,
    )
    s2_chk = next(c for c in s2.still.selected.qc.checks if c.name == "cross_shot_scale")  # type: ignore[union-attr]
    assert s2_chk.status is CheckStatus.FAILED
    assert "Brass Lantern" in s2_chk.detail
    assert s2.still.director_note and "Brass Lantern" in s2.still.director_note
    # M2: Clean peer s001 in Brass Lantern group keeps non-penalized score >= hard_min!
    s1_chk = next(c for c in s1.still.selected.qc.checks if c.name == "cross_shot_scale")  # type: ignore[union-attr]
    assert s1_chk.status is CheckStatus.PASSED
    assert s1_chk.metrics["cross_shot_score"] >= 0.65


def test_pipe_delimiter_idempotency_stale_attempt_note_and_quoted_tile_ids(tmp_path: Path) -> None:
    """M1/M3/L1/M4: pipe reasons stay idempotent; stale attempt skips note; focus skips chunks."""
    shots = []
    for i in range(12):
        sid = f"s{i + 1:03d}"
        rel = f"assets/stills/{sid}_a01.png"
        _write_png(tmp_path / rel)
        shots.append(_make_shot(sid, i, setting="Workshop", still_rel=rel))
    manifest = _make_manifest(shots)

    # M4: focus_shot_ids=['s012'] on 12-shot cohort only calls VLM on the 1 chunk containing s012!
    llm_focus = _ScriptedScaleLLM(
        [
            {
                "consistent": False,
                "score": 0.4,
                "summary": "Part A | Part B",
                "outliers": [
                    {
                        "shot_id": "'TILE 2: s012'",  # L1: quoted banner label!
                        "drift_kind": "room_volume",
                        "reason": "Too tall | wide",
                        "fix": "Shrink | lower",
                    }
                ],
            }
        ]
    )
    rep = run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        VisionJudge(llm_focus),  # type: ignore[arg-type]
        focus_shot_ids=["s012"],
        apply_qc_checks=True,
        attach_director_notes=True,
    )
    assert len(llm_focus.calls) == 1
    assert rep.flagged_shot_ids == ["s012"]
    assert manifest.shots[11].still.director_note is not None
    # Re-run cleanly -> note clears completely (no orphaned '| wide' fragment!)
    run_cross_shot_scale_audit(
        manifest,
        tmp_path,
        VisionJudge(_ScriptedScaleLLM([{"consistent": True, "score": 0.95, "outliers": []}])),  # type: ignore[arg-type]
        focus_shot_ids=["s012"],
        apply_qc_checks=True,
        attach_director_notes=True,
    )
    assert manifest.shots[11].still.director_note is None

    # M3: Historical attempt #1 report must NOT stamp director_note onto newer selected attempt #2
    target = manifest.shots[11]
    target.still.attempts.append(
        Attempt(
            number=2,
            strategy=RetryStrategy.INITIAL,
            seed=99,
            prompt="new",
            path="assets/stills/s012_a01.png",
        )
    )
    target.still.selected_attempt = 2
    target.still.director_note = "Keep manual note"
    apply_cross_shot_audit_report(manifest, rep, apply_qc_checks=True, attach_director_notes=True)
    assert target.still.director_note == "Keep manual note"


def test_post_stills_hook_dedups_waves_persists_before_warning_and_isolates_errors(
    project: Project,
) -> None:
    """H3/M5: Multi-wave dedup skips unchanged cohorts; persists before warning; isolates errors."""
    from mvdirector.qc.cross_shot import run_post_stills_scale_audit

    for sid in ("s001", "s002"):
        _write_png(project.root / f"assets/stills/{sid}_a01.png")
    manifest = _make_manifest(
        [
            _make_shot("s001", 0, setting="Workshop", still_rel="assets/stills/s001_a01.png"),
            _make_shot("s002", 1, setting="Workshop", still_rel="assets/stills/s002_a01.png"),
        ]
    )
    project.save_manifest(manifest)

    order: list[str] = []
    llm = _ScriptedScaleLLM(
        [
            {
                "consistent": False,
                "score": 0.4,
                "summary": "Drift",
                "outliers": [{"shot_id": "s002", "drift_kind": "room_volume", "reason": "Huge"}],
            }
        ]
    )
    judge = VisionJudge(llm)  # type: ignore[arg-type]
    sigs: set[tuple[str, str, tuple[tuple[str, int], ...]]] = set()

    # Wave 0 audits and persists BEFORE warning fires
    run_post_stills_scale_audit(
        project,
        manifest,
        judge,
        wave_shot_ids=["s001", "s002"],
        locked_shots=None,
        hold_project_lock=True,
        persist_fn=lambda: order.append("persist"),
        emit_warning=lambda m: order.append(f"warn:{m}"),
        audited_sigs=sigs,
    )
    assert len(llm.calls) == 1
    assert order[0] == "persist" and order[1].startswith("warn:")

    # Wave 1 with unchanged cohort signature skips VLM cleanly (0 extra calls!)
    run_post_stills_scale_audit(
        project,
        manifest,
        judge,
        wave_shot_ids=["s002"],
        locked_shots=None,
        hold_project_lock=True,
        persist_fn=lambda: order.append("persist2"),
        emit_warning=lambda m: order.append(f"warn2:{m}"),
        audited_sigs=sigs,
    )
    assert len(llm.calls) == 1

    # M5: Unexpected runtime error in advisory audit never aborts caller; emits warning instead
    bad_project = MagicMock()
    bad_project.root = project.root
    bad_project.config = project.config
    bad_judge = MagicMock()
    bad_judge.disabled_reason = None
    bad_judge.judge_cross_shot_scale.side_effect = RuntimeError("unexpected boom")
    warns: list[str] = []
    run_post_stills_scale_audit(
        bad_project,
        manifest,
        bad_judge,
        wave_shot_ids=["s001", "s002"],
        locked_shots=None,
        hold_project_lock=True,
        persist_fn=lambda: None,
        emit_warning=warns.append,
        audited_sigs=set(),
    )
    assert warns and "skipped" in warns[0]
