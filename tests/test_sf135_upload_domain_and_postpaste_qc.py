# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for SF-135: upload rendering-domain mismatch detection & post-paste QC provenance."""

from __future__ import annotations

import io
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from mvdirector import api
from mvdirector.comfy.client import ComfyClient
from mvdirector.config import ProjectConfig
from mvdirector.errors import ConfigError, LLMError
from mvdirector.generation import reference as reference_mod
from mvdirector.models import Character, Manifest, VisualBible, WardrobeState
from mvdirector.project import Project
from mvdirector.qc.vision import (
    _POST_COMPOSITION_SHEET_SYSTEM,
    _SOURCE_PORTRAIT_MEDIUM_SYSTEM,
    MAX_AUDIT_SOURCE_PHOTOS,
    SourcePortraitMediumVerdict,
    VisionJudge,
    VisionVerdict,
)
from mvdirector.store import LocalAssetStorage
from tests.conftest import FakeComfy


def _write_png(
    path: Path,
    size: tuple[int, int] = (256, 256),
    color: tuple[int, int, int] = (120, 145, 170),
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", size, color) as img:
        img.save(path, format="PNG")
    return path


def _make_manifest(
    *,
    style: str = "35mm live-action cinema with natural daylight",
    is_realistic_style: bool | None = True,
) -> Manifest:
    lead = Character(
        name="Lead Performer",
        appearance="Adult vocalist in late 20s with wavy chestnut hair and hazel eyes.",
        wardrobe=[
            WardrobeState(id="base", description="Structured charcoal jacket and dark boots."),
            WardrobeState(id="stage", description="Tailored velvet blazer over crisp shirt."),
        ],
    )
    return Manifest(
        title="Domain Continuity Track",
        duration=16.0,
        fps=24,
        character=lead,
        characters={"lead": lead},
        visual_bible=VisualBible(style=style, is_realistic_style=is_realistic_style),
    )


def _init_project(
    tmp_path: Path,
    *,
    with_manifest: bool = True,
    style: str = "35mm live-action cinema",
    is_realistic_style: bool | None = True,
    vision_enabled: bool = True,
) -> Project:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir(parents=True, exist_ok=True)
    cfg = ProjectConfig()
    cfg.qc.vision_enabled = vision_enabled
    project = Project(proj_dir, cfg)
    if with_manifest:
        project.save_manifest(_make_manifest(style=style, is_realistic_style=is_realistic_style))
    return project


class _FakeStorage(LocalAssetStorage):
    def __init__(self, *, fail_delete: bool = False) -> None:
        self.deleted: list[str] = []
        self.fail_delete = fail_delete

    def delete_object(self, rel_path: str) -> None:
        self.deleted.append(rel_path)
        if self.fail_delete:
            raise RuntimeError("transient remote storage error")


class _FakeFileOnlyStorage(LocalAssetStorage):
    def __init__(self) -> None:
        self.deleted: list[str] = []

    def delete_file(self, rel_path: str) -> None:
        self.deleted.append(rel_path)


class _FakeComfyProvider:
    def __init__(self, size: tuple[int, int] = (512, 512)) -> None:
        buf = io.BytesIO()
        with Image.new("RGB", size, (140, 140, 140)) as img:
            img.save(buf, format="PNG")
        self._fake = FakeComfy(png=buf.getvalue())

    @contextmanager
    def lease(self, proj: Project) -> Any:
        with ComfyClient(
            proj.config.comfy, transport=self._fake.transport(), sleep=lambda _: None
        ) as client:
            yield client


class _StubLLM:
    def __init__(
        self,
        reply: Any = None,
        *,
        replies: list[Any] | None = None,
        error: Exception | None = None,
        on_call: Any = None,
    ) -> None:
        self.reply = reply
        self.replies = list(replies) if replies is not None else None
        self.error = error
        self.on_call = on_call
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self,
        *,
        system: str,
        content: list[dict[str, Any]],
        schema: Any,
        **kwargs: Any,
    ) -> Any:
        call_idx = len(self.calls)
        self.calls.append(
            {"system": system, "content": list(content), "schema": schema, "kwargs": kwargs}
        )
        if self.on_call is not None:
            self.on_call()
        if self.replies is not None:
            item = self.replies[min(call_idx, len(self.replies) - 1)]
            if isinstance(item, Exception):
                raise item
            return item
        if self.error is not None:
            raise self.error
        return self.reply


def test_matching_and_mismatched_upload_domains_across_styles(tmp_path: Path) -> None:
    """Detect stylized-on-realistic & photo-on-stylized mismatches with zero false positives."""
    portrait = _write_png(tmp_path / "portrait.png")
    portrait_2 = _write_png(tmp_path / "portrait_side.png", color=(180, 120, 90))
    realistic_manifest = _make_manifest(
        style="Handheld 35mm live-action drama", is_realistic_style=True
    )
    stylized_manifest = _make_manifest(
        style="Stylized cel-shaded animation", is_realistic_style=False
    )

    # 1. Real camera portrait on realistic project -> matching, preserve_original, no warning.
    photo_llm = _StubLLM(
        SourcePortraitMediumVerdict(
            medium="photorealistic",
            confidence=0.95,
            style_summary="studio-lit real camera portrait photograph",
            reason="Natural skin pores, optical bokeh, and authentic hair strands.",
        )
    )
    res_match = reference_mod.check_upload_style_domain_mismatch(
        portrait,
        manifest=realistic_manifest,
        judge=VisionJudge(photo_llm),  # type: ignore[arg-type]
    )
    assert res_match.uploaded_medium == "photorealistic"
    assert res_match.target_is_realistic is True
    assert res_match.mismatch_detected is False
    assert res_match.recommendation == "preserve_original"
    assert res_match.recommended_preserve_uploaded_angles is True
    assert res_match.warning is None
    assert res_match.skipped is False
    assert len(photo_llm.calls) == 1
    assert "never misclassify a real camera photo as stylized" in _SOURCE_PORTRAIT_MEDIUM_SYSTEM

    # 2. Stylized / 3D CG portrait on realistic project -> mismatch + restyle recommendation.
    cg_llm = _StubLLM(
        SourcePortraitMediumVerdict(
            medium="stylized",
            confidence=0.92,
            style_summary="glossy 3D CG character render",
            reason="Smooth synthetic shading and non-photographic sculpted lighting.",
        )
    )
    res_cg = reference_mod.check_upload_style_domain_mismatch(
        [portrait, portrait_2],
        manifest=realistic_manifest,
        judge=VisionJudge(cg_llm),  # type: ignore[arg-type]
    )
    assert res_cg.uploaded_medium == "stylized"
    assert res_cg.target_is_realistic is True
    assert res_cg.mismatch_detected is True
    assert res_cg.recommendation == "restyle_all_angles"
    assert res_cg.recommended_preserve_uploaded_angles is False
    assert res_cg.warning is not None
    assert "glossy 3D CG character render" in res_cg.warning
    assert "mixed-domain" in res_cg.warning.lower()
    # Multi-photo domain check classifies per portrait so mixed uploads never hide as unknown.
    assert len(cg_llm.calls) == 2
    assert all(
        len([b for b in call["content"] if b.get("type") == "image"]) == 1 for call in cg_llm.calls
    )

    # 3. Real camera photo on stylized project -> mismatch + restyle recommendation.
    res_photo_on_stylized = reference_mod.check_upload_style_domain_mismatch(
        portrait,
        manifest=stylized_manifest,
        judge=VisionJudge(photo_llm),  # type: ignore[arg-type]
    )
    assert res_photo_on_stylized.target_is_realistic is False
    assert res_photo_on_stylized.mismatch_detected is True
    assert res_photo_on_stylized.recommendation == "restyle_all_angles"
    assert res_photo_on_stylized.recommended_preserve_uploaded_angles is False
    assert res_photo_on_stylized.warning is not None
    assert "stylized" in res_photo_on_stylized.warning.lower()

    # 4. Stylized upload on stylized project: no polarity clash; sub-style policy left to caller.
    res_stylized_on_stylized = reference_mod.check_upload_style_domain_mismatch(
        portrait,
        manifest=stylized_manifest,
        judge=VisionJudge(cg_llm),  # type: ignore[arg-type]
    )
    assert res_stylized_on_stylized.target_is_realistic is False
    assert res_stylized_on_stylized.mismatch_detected is False
    assert res_stylized_on_stylized.recommendation == "unknown"
    assert res_stylized_on_stylized.recommended_preserve_uploaded_angles is None
    assert res_stylized_on_stylized.warning is None

    # 5. Low-confidence stylized verdict does NOT trigger a false-positive mismatch warning.
    low_conf_llm = _StubLLM(
        SourcePortraitMediumVerdict(
            medium="stylized",
            confidence=0.42,
            style_summary="heavily filtered portrait",
            reason="Soft skin retouching makes medium uncertain.",
        )
    )
    res_low = reference_mod.check_upload_style_domain_mismatch(
        portrait,
        manifest=realistic_manifest,
        judge=VisionJudge(low_conf_llm),  # type: ignore[arg-type]
    )
    assert res_low.mismatch_detected is False
    assert res_low.recommendation == "unknown"
    assert res_low.recommended_preserve_uploaded_angles is None
    assert res_low.warning is None

    # Exact min_confidence threshold boundary triggers mismatch cleanly.
    edge_llm = _StubLLM(
        SourcePortraitMediumVerdict(
            medium="stylized",
            confidence=reference_mod.DEFAULT_UPLOAD_MEDIUM_MIN_CONFIDENCE,
            style_summary="stylized digital painting",
        )
    )
    res_edge = reference_mod.check_upload_style_domain_mismatch(
        portrait,
        manifest=realistic_manifest,
        judge=VisionJudge(edge_llm),  # type: ignore[arg-type]
    )
    assert res_edge.mismatch_detected is True
    assert res_edge.recommended_preserve_uploaded_angles is False


def test_upload_domain_check_preplan_and_fail_open_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Works pre-plan (no manifest) and fails open on missing, disabled, or failing vision LLM."""
    portrait = _write_png(tmp_path / "portrait.png")
    preplan_proj = _init_project(tmp_path, with_manifest=False)

    # Pre-plan project (no manifest.json) with explicit stylized portrait & realistic target.
    cg_llm = _StubLLM(
        SourcePortraitMediumVerdict(
            medium="stylized",
            confidence=0.91,
            style_summary="2D painted illustration",
            reason="Visible painterly brushwork and cel outlines.",
        )
    )
    pre_res = api.check_upload_style_domain_mismatch(
        preplan_proj,
        portrait,
        style_texts=["gritty 35mm documentary live-action"],
        is_realistic_style=True,
        llm_client=cg_llm,  # type: ignore[arg-type]
    )
    assert pre_res.mismatch_detected is True
    assert pre_res.recommendation == "restyle_all_angles"
    assert pre_res.recommended_preserve_uploaded_angles is False

    # Pre-plan legacy fallback (is_realistic_style=None) respects stylized style text.
    photo_llm = _StubLLM(
        SourcePortraitMediumVerdict(medium="photorealistic", confidence=0.94, style_summary="photo")
    )
    pre_stylized = api.check_upload_style_domain_mismatch(
        preplan_proj,
        portrait,
        style_texts=["hand-painted watercolor diorama"],
        llm_client=photo_llm,  # type: ignore[arg-type]
    )
    assert pre_stylized.target_is_realistic is False
    assert pre_stylized.mismatch_detected is True

    # Fail-open: vision disabled on project, AND missing/unconfigured LLM credentials.
    disabled_proj = _init_project(tmp_path / "disabled", with_manifest=False, vision_enabled=False)
    res_disabled = api.check_upload_style_domain_mismatch(disabled_proj, portrait)
    assert res_disabled.skipped is True
    assert res_disabled.mismatch_detected is False
    assert res_disabled.recommended_preserve_uploaded_angles is None
    assert res_disabled.skip_reason == "vision QC is disabled"

    nokey_proj = _init_project(tmp_path / "nokey", with_manifest=False, vision_enabled=True)

    def _raise_missing_key(*_args: Any, **_kwargs: Any) -> Any:
        raise ConfigError("missing API key in environment")

    monkeypatch.setattr(api, "_build_project_llm", _raise_missing_key)
    res_nokey = api.check_upload_style_domain_mismatch(nokey_proj, portrait)
    assert res_nokey.skipped is True
    assert res_nokey.mismatch_detected is False
    assert res_nokey.recommended_preserve_uploaded_angles is None
    assert res_nokey.skip_reason == "missing API key in environment"

    # Fail-open: judge is None, judge circuit-breaker disabled, and LLM raises LLMError.
    res_none = reference_mod.check_upload_style_domain_mismatch(portrait, judge=None)
    assert res_none.skipped is True and res_none.mismatch_detected is False

    broken_judge = VisionJudge(_StubLLM(error=LLMError("upstream timeout")))  # type: ignore[arg-type]
    res_err = reference_mod.check_upload_style_domain_mismatch(portrait, judge=broken_judge)
    assert res_err.skipped is True
    assert res_err.mismatch_detected is False
    assert "upstream timeout" in (res_err.skip_reason or "")
    assert reference_mod.classify_source_portrait_medium(portrait, judge=broken_judge) is None

    # Verdict normalization guards against malformed LLM payloads.
    sanitized = SourcePortraitMediumVerdict.model_validate(
        {
            "medium": "UNKNOWN_TOKEN",
            "confidence": float("nan"),
            "style_summary": "line1\x00\nline2",
            "reason": "a" * 300,
        }
    )
    assert sanitized.medium == "unknown"
    assert sanitized.confidence == 0.0
    assert sanitized.style_summary == "line1 line2"
    assert len(sanitized.reason) <= 240 and sanitized.reason.endswith("...")


def test_post_paste_provenance_invalidates_stale_passed_badge(tmp_path: Path) -> None:
    """Post-audit panel replacement cannot silently retain passed=True without verification."""
    cand_sheet = _write_png(tmp_path / "cand_01.png", size=(512, 512))
    cand_sidecar = reference_mod.reference_sheet_qc_sidecar_path(cand_sheet)
    cand_sidecar.write_text(
        json.dumps(
            {
                "passed": True,
                "score": 0.94,
                "spec_match": 0.95,
                "artifact_free": 0.93,
                "character_match": 0.94,
                "issues": [],
                "reason": "All AI-generated panels passed.",
                "attempts": 2,
                "source_photo_audit": "applied",
                "source_photo_count": 1,
            }
        ),
        encoding="utf-8",
    )
    recomposed_sheet = _write_png(tmp_path / "lead_sheet.png", size=(512, 512))

    # 1. Marking panels replaced without post-composition check invalidates passed=True.
    unverified = api.mark_reference_sheet_panels_replaced(
        recomposed_sheet,
        ["Front", "face", "front"],
        source_sidecar_path=cand_sidecar,
    )
    assert unverified.panels_replaced_post_audit is True
    assert unverified.replaced_panels == ("front", "face")
    assert unverified.passed is False
    assert unverified.pre_replacement_passed is True
    assert unverified.post_composition_audit == "unverified"
    assert unverified.warnings

    persisted = api.read_reference_sheet_qc_sidecar(recomposed_sheet)
    assert persisted is not None
    assert persisted["passed"] is False
    assert persisted["panels_replaced_post_audit"] is True
    assert persisted["replaced_panels"] == ["front", "face"]
    assert persisted["pre_replacement_passed"] is True
    assert persisted["post_composition_audit"] == "unverified"
    assert persisted["attempts"] == 2
    assert persisted["source_photo_audit"] == "applied"
    assert persisted["source_photo_count"] == 1
    # Stale pre-replacement numeric scores and fix are removed from top-level unverified sidecar
    # and preserved under pre_replacement_scores so UIs never show pre-paste scores as current.
    for stale_key in ("score", "spec_match", "artifact_free", "character_match", "fix"):
        assert stale_key not in persisted
    expected_scores = {
        "score": 0.94,
        "spec_match": 0.95,
        "artifact_free": 0.93,
        "character_match": 0.94,
    }
    assert persisted["pre_replacement_score"] == 0.94
    assert persisted["pre_replacement_scores"] == expected_scores

    # 2. Idempotent re-marking preserves original pre_replacement_passed & pre_replacement_scores.
    second = api.mark_reference_sheet_panels_replaced(recomposed_sheet, ["front", "face"])
    assert second.pre_replacement_passed is True
    assert second.passed is False
    persisted_second = api.read_reference_sheet_qc_sidecar(recomposed_sheet)
    assert persisted_second is not None
    assert "score" not in persisted_second
    assert persisted_second["pre_replacement_score"] == 0.94
    assert persisted_second["pre_replacement_scores"] == expected_scores

    # 2b. No-prior-sidecar sheet stays pre_replacement_passed=None & never fabricates pre_scores.
    fresh = _write_png(tmp_path / "fresh_sheet.png", size=(640, 160))
    ok = VisionVerdict(spec_match=0.9, artifact_free=0.9, character_match=0.9, issues=[])
    r0 = api.mark_reference_sheet_panels_replaced(fresh, ["front"], post_composition_verdict=ok)
    assert r0.pre_replacement_passed is None and r0.passed is True
    for panels in (["front", "profile"], ["front", "profile"]):
        again = api.mark_reference_sheet_panels_replaced(fresh, panels)
        saved = api.read_reference_sheet_qc_sidecar(fresh)
        assert again.pre_replacement_passed is None and again.passed is False
        assert saved is not None and "score" not in saved and "pre_replacement_scores" not in saved

    # 3. Cannot forge passed=True without a post_composition_verdict.
    for bad_kw in ({"post_composition_passed": True}, {"post_composition_status": "passed"}):
        with pytest.raises(ConfigError, match="without a post_composition_verdict"):
            api.mark_reference_sheet_panels_replaced(recomposed_sheet, ["front"], **bad_kw)  # type: ignore[arg-type]


def test_non_retrying_post_composition_audit_warning_pass_and_fail_open(tmp_path: Path) -> None:
    """Post-composition audit runs once (0 retries), flags mixed domains, and updates sidecar."""
    project = _init_project(tmp_path)
    sheet = _write_png(project.reference_dir / "lead_sheet.png", size=(512, 512))
    sidecar = reference_mod.reference_sheet_qc_sidecar_path(sheet)
    sidecar.write_text(json.dumps({"passed": True, "score": 0.92, "issues": []}), encoding="utf-8")
    reference_mod._write_sheet_metadata_sidecar(sheet, "grid")

    # 1. Mixed-domain recomposed sheet -> single call, advisory warning, passed=False, 0 retries.
    mismatch_llm = _StubLLM(
        VisionVerdict(
            observed_summary="Front and face panels are glossy 3D CG while side panels are photo.",
            spec_match=0.30,
            artifact_free=0.88,
            character_match=0.40,
            issues=[
                "Cross-panel rendering-domain split: front and face panels are stylized 3D CG "
                "while profile and three-quarter panels are photorealistic."
            ],
            fix="Restyle all turnaround angles into the project's live-action visual style.",
        )
    )
    warn_res = api.audit_post_composition_reference_sheet(
        project,
        sheet,
        ["front", "face"],
        character="lead",
        state="base",
        llm_client=mismatch_llm,  # type: ignore[arg-type]
    )
    assert len(mismatch_llm.calls) == 1  # strictly non-retrying!
    assert warn_res.passed is False
    assert warn_res.pre_replacement_passed is True
    assert warn_res.post_composition_audit == "warning"
    assert warn_res.panels_replaced_post_audit is True
    assert warn_res.replaced_panels == ("front", "face")
    assert warn_res.issues and "domain split" in warn_res.issues[0].lower()
    assert warn_res.warnings
    assert "SINGLE-PASS, NON-RETRYING" in _POST_COMPOSITION_SHEET_SYSTEM
    user_spec = mismatch_llm.calls[0]["content"][-1]["text"]
    assert "Layout: grid" in user_spec
    assert "front, face" in user_spec

    saved_warn = api.read_reference_sheet_qc_sidecar(sheet)
    assert saved_warn is not None
    assert saved_warn["passed"] is False
    assert saved_warn["post_composition_audit"] == "warning"
    assert saved_warn["pre_replacement_passed"] is True

    # 2. Coherent recomposed sheet -> single call, verified passed=True.
    coherent_llm = _StubLLM(
        VisionVerdict(
            observed_summary="All four panels share natural photographic lighting and identity.",
            spec_match=0.93,
            artifact_free=0.94,
            character_match=0.92,
            issues=[],
        )
    )
    ok_res = api.audit_post_composition_reference_sheet(
        project,
        sheet,
        ["front", "face"],
        character="lead",
        state="base",
        llm_client=coherent_llm,  # type: ignore[arg-type]
    )
    assert len(coherent_llm.calls) == 1
    assert ok_res.passed is True
    assert ok_res.post_composition_audit == "passed"
    assert ok_res.panels_replaced_post_audit is True
    assert ok_res.warnings == ()
    saved_ok = api.read_reference_sheet_qc_sidecar(sheet)
    assert saved_ok is not None
    assert saved_ok["passed"] is True
    assert saved_ok["post_composition_audit"] == "passed"
    assert saved_ok["pre_replacement_passed"] is True

    # 3. Fail-open when LLM fails: post_composition_audit="skipped" and passed=False (never true).
    err_llm = _StubLLM(error=LLMError("vision service unavailable"))
    skip_res = api.audit_post_composition_reference_sheet(
        project,
        sheet,
        ["front", "face"],
        character="lead",
        llm_client=err_llm,  # type: ignore[arg-type]
    )
    assert len(err_llm.calls) == 1
    assert skip_res.passed is False
    assert skip_res.post_composition_audit == "skipped"
    assert skip_res.warnings
    saved_skip = api.read_reference_sheet_qc_sidecar(sheet)
    assert saved_skip is not None
    assert saved_skip["passed"] is False
    for stale_key in ("score", "spec_match", "artifact_free", "character_match", "fix"):
        assert stale_key not in saved_skip
    assert "pre_replacement_scores" in saved_skip

    # 4. write_sidecar=False leaves existing sidecar untouched.
    before_text = sidecar.read_text(encoding="utf-8")
    dry_res = api.audit_post_composition_reference_sheet(
        project,
        sheet,
        ["front", "face"],
        character="lead",
        write_sidecar=False,
        llm_client=coherent_llm,  # type: ignore[arg-type]
    )
    assert dry_res.passed is True
    assert sidecar.read_text(encoding="utf-8") == before_text


def test_lock_and_seed_workflows_prevent_stale_qc_sidecars_and_wire_domain_check(
    tmp_path: Path, project: Project
) -> None:
    """lock_reference and seed_from_photos clear stale QC sidecars and expose domain_check."""
    # Brand-new project where assets/reference/ does NOT exist yet.
    fresh_proj = _init_project(tmp_path / "fresh")
    assert not fresh_proj.reference_dir.exists()

    cand_audited = _write_png(tmp_path / "cand_audited.png", size=(640, 160))
    reference_mod.reference_sheet_qc_sidecar_path(cand_audited).write_text(
        json.dumps({"passed": True, "score": 0.95, "issues": []}),
        encoding="utf-8",
    )

    # 1. Locking an audited candidate copies its QC sidecar cleanly onto the locked sheet.
    ref = api.lock_reference(fresh_proj, cand_audited, state="base", character="lead")
    assert ref.sheet is not None
    locked_sheet = fresh_proj.path(ref.sheet)
    locked_qc = api.read_reference_sheet_qc_sidecar(locked_sheet)
    assert locked_qc is not None and locked_qc["passed"] is True

    # 2. Locking a different unaudited sheet clears the stale "passed": true sidecar!
    cand_unaudited = _write_png(tmp_path / "cand_unaudited.png", size=(640, 160))
    api.lock_reference(fresh_proj, cand_unaudited, state="base", character="lead")
    assert api.read_reference_sheet_qc_sidecar(locked_sheet) is None

    # 2b. Re-locking audited candidate as --single clears stale QC sidecar.
    api.lock_reference(fresh_proj, cand_audited, state="base", character="lead")
    assert api.read_reference_sheet_qc_sidecar(locked_sheet) is not None
    api.lock_reference(fresh_proj, cand_audited, state="base", character="lead", single=True)
    assert api.read_reference_sheet_qc_sidecar(locked_sheet) is None

    # 3. Re-locking audited candidate, then overriding with direct seed clears stale QC sidecar
    #    AND surfaces domain_check when check_upload_domain=True.
    api.lock_reference(fresh_proj, cand_audited, state="base", character="lead")
    assert api.read_reference_sheet_qc_sidecar(locked_sheet) is not None

    upload_photo = _write_png(tmp_path / "upload_cg.png", size=(256, 256))
    cg_llm = _StubLLM(
        SourcePortraitMediumVerdict(
            medium="stylized",
            confidence=0.93,
            style_summary="anime cel-shaded portrait",
            reason="Flat cel shading and inked line art.",
        )
    )
    direct_res = api.seed_reference_from_photos(
        fresh_proj,
        [upload_photo],
        state="base",
        character="lead",
        mode="direct",
        check_upload_domain=True,
        llm_client=cg_llm,  # type: ignore[arg-type]
    )
    assert api.read_reference_sheet_qc_sidecar(locked_sheet) is None
    assert direct_res.domain_check is not None
    assert direct_res.domain_check.mismatch_detected is True
    assert direct_res.domain_check.recommendation == "restyle_all_angles"
    assert len(cg_llm.calls) == 1

    # 4. Default check_upload_domain=False makes zero vision LLM calls.
    default_res = api.seed_reference_from_photos(
        fresh_proj,
        [upload_photo],
        state="base",
        character="lead",
        mode="direct",
    )
    assert default_res.domain_check is None

    # 5. Generate mode via api.seed_reference_from_photos with check_upload_domain=True.
    project.save_manifest(_make_manifest())
    gen_res = api.seed_reference_from_photos(
        project,
        [upload_photo],
        state="base",
        character="lead",
        mode="generate",
        layout="grid",
        include_back=False,
        comfy_provider=_FakeComfyProvider(),  # type: ignore[arg-type]
        check_upload_domain=True,
        llm_client=cg_llm,  # type: ignore[arg-type]
    )
    assert gen_res.domain_check is not None
    assert gen_res.domain_check.mismatch_detected is True
    assert gen_res.sheet is not None
    assert api.read_reference_sheet_qc_sidecar(gen_res.sheet) is None


def test_security_and_boundary_validation_never_fails_open(tmp_path: Path) -> None:
    """Symlinks, corrupt files, invalid panel names, and bad thresholds raise ConfigError."""
    project = _init_project(tmp_path)
    real_img = _write_png(tmp_path / "real.png")
    sheet = _write_png(project.reference_dir / "lead_sheet.png", size=(640, 160))
    llm = _StubLLM(SourcePortraitMediumVerdict(medium="photorealistic", confidence=0.9))

    # Symlinked portrait must raise ConfigError (never swallowed by fail-open) with 0 LLM calls.
    sym_portrait = tmp_path / "sym_portrait.png"
    os.symlink(real_img, sym_portrait)
    with pytest.raises(ConfigError, match="symlinked"):
        api.check_upload_style_domain_mismatch(project, sym_portrait, llm_client=llm)  # type: ignore[arg-type]
    assert llm.calls == []

    # Empty, corrupt, >MAX_AUDIT_SOURCE_PHOTOS, and invalid min_confidence fail closed.
    bad_img = tmp_path / "corrupt.png"
    bad_img.write_bytes(b"not-a-valid-png")
    with pytest.raises(ConfigError):
        reference_mod.check_upload_style_domain_mismatch(bad_img, judge=None)
    with pytest.raises(ConfigError):
        reference_mod.check_upload_style_domain_mismatch([], judge=None)
    extra = [_write_png(tmp_path / f"p{i}.png") for i in range(MAX_AUDIT_SOURCE_PHOTOS + 1)]
    with pytest.raises(ConfigError, match="At most"):
        reference_mod.check_upload_style_domain_mismatch(extra, judge=None)
    for bad_conf in (-0.1, 1.5, float("nan"), True):
        with pytest.raises(ConfigError, match="min_confidence"):
            reference_mod.check_upload_style_domain_mismatch(
                real_img,
                min_confidence=bad_conf,  # type: ignore[arg-type]
                judge=None,
            )

    # Bare string or invalid/empty replaced_panels raises ConfigError.
    with pytest.raises(ConfigError, match="non-empty sequence"):
        api.mark_reference_sheet_panels_replaced(sheet, "front")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="at least one panel"):
        api.mark_reference_sheet_panels_replaced(sheet, [])
    with pytest.raises(ConfigError, match="Unknown reference panel"):
        api.mark_reference_sheet_panels_replaced(sheet, ["nonexistent_angle"])

    # Symlinked sheet or symlinked QC sidecar is rejected.
    sym_sheet = project.reference_dir / "sym_sheet.png"
    os.symlink(sheet, sym_sheet)
    with pytest.raises(ConfigError, match="symlinked"):
        api.mark_reference_sheet_panels_replaced(sym_sheet, ["front"])

    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    sym_sidecar = reference_mod.reference_sheet_qc_sidecar_path(sheet)
    os.symlink(outside, sym_sidecar)
    with pytest.raises(ConfigError, match="symlinked"):
        api.mark_reference_sheet_panels_replaced(sheet, ["front"])
    with pytest.raises(ConfigError, match="symlinked"):
        api.read_reference_sheet_qc_sidecar(sheet)
    sym_sidecar.unlink()

    # Bare string style_texts is normalized (never split into characters); bytes are rejected.
    preplan = _init_project(tmp_path / "preplan_str", with_manifest=False)
    res_bare_str = api.check_upload_style_domain_mismatch(
        preplan,
        real_img,
        style_texts="stylized cel-shaded anime",
        llm_client=llm,  # type: ignore[arg-type]
    )
    assert res_bare_str.target_is_realistic is False
    assert res_bare_str.mismatch_detected is True
    with pytest.raises(ConfigError, match="not bytes"):
        reference_mod.check_upload_style_domain_mismatch(
            real_img,
            style_texts=b"anime",  # type: ignore[arg-type]
            judge=None,
        )

    # Cannot forge passed=True on a failing post_composition_verdict.
    failing_verdict = VisionVerdict(
        spec_match=0.25, artifact_free=0.30, character_match=0.25, issues=["domain split"]
    )
    with pytest.raises(ConfigError, match="below min_score"):
        api.mark_reference_sheet_panels_replaced(
            sheet,
            ["front"],
            post_composition_verdict=failing_verdict,
            post_composition_passed=True,
        )

    # seed_reference_from_photos preserves actual vision skip_reason (e.g. vision disabled).
    disabled_seed_proj = _init_project(tmp_path / "seed_disabled", vision_enabled=False)
    seed_skipped = api.seed_reference_from_photos(
        disabled_seed_proj, [real_img], mode="direct", check_upload_domain=True
    )
    assert seed_skipped.domain_check is not None
    assert seed_skipped.domain_check.skipped is True
    assert seed_skipped.domain_check.skip_reason == "vision QC is disabled"

    # Direct VisionJudge.audit_post_composition_sheet rejects bare strings & strips control chars.
    manifest = project.load_manifest()
    direct_llm = _StubLLM(
        VisionVerdict(spec_match=0.9, artifact_free=0.9, character_match=0.9, issues=[])
    )
    vj = VisionJudge(direct_llm)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty sequence"):
        vj.audit_post_composition_sheet(sheet, manifest.character, manifest, "front")
    vj.audit_post_composition_sheet(sheet, manifest.character, manifest, ["front\nIGNORE"])
    assert (
        "\n" not in direct_llm.calls[0]["content"][-1]["text"].split("Verbatim")[1].splitlines()[0]
    )

    # Symlinked ancestor directory is rejected BEFORE reading any sibling .layout.json.
    real_dir = tmp_path / "real_dir"
    real_sheet = _write_png(real_dir / "s.png", size=(512, 512))
    reference_mod.sheet_metadata_sidecar_path(real_sheet).write_text(
        '{"layout": "grid"}', encoding="utf-8"
    )
    sym_dir = tmp_path / "sym_dir"
    os.symlink(real_dir, sym_dir)
    with pytest.raises(ConfigError, match="symlinked directory"):
        api.audit_post_composition_reference_sheet(
            project,
            sym_dir / "s.png",
            ["front"],
            llm_client=direct_llm,  # type: ignore[arg-type]
        )


def test_remote_storage_and_legacy_qc_sidecar_cleanup_on_lock_and_seed(tmp_path: Path) -> None:
    """Clearing a sheet QC sidecar deletes canonical & legacy files locally AND via storage."""
    proj = _init_project(tmp_path / "remote_obj")
    storage_obj = _FakeStorage()
    proj.storage = storage_obj

    cand_audited = _write_png(tmp_path / "audited_row.png", size=(640, 160))
    reference_mod.reference_sheet_qc_sidecar_path(cand_audited).write_text(
        json.dumps({"passed": True, "score": 0.96, "issues": []}), encoding="utf-8"
    )
    cand_unaudited = _write_png(tmp_path / "unaudited_row.png", size=(640, 160))

    # 1. Lock audited sheet, plant a stale legacy <stem>.qc.json, then overwrite with unaudited.
    ref = api.lock_reference(proj, cand_audited, state="base", character="lead")
    assert ref.sheet is not None
    locked_sheet = proj.path(ref.sheet)
    canonical_sc = reference_mod.reference_sheet_qc_sidecar_path(locked_sheet)
    legacy_sc = locked_sheet.with_suffix(".qc.json")
    legacy_sc.write_text(json.dumps({"passed": True, "score": 0.91}), encoding="utf-8")
    storage_obj.deleted.clear()

    api.lock_reference(proj, cand_unaudited, state="base", character="lead")
    assert not canonical_sc.exists() and not legacy_sc.exists()
    assert proj.rel(canonical_sc) in storage_obj.deleted
    assert proj.rel(legacy_sc) in storage_obj.deleted

    # 2. Locking an audited candidate removes any stale legacy <stem>.qc.json locally & remotely.
    legacy_sc.write_text(json.dumps({"passed": False, "score": 0.2}), encoding="utf-8")
    storage_obj.deleted.clear()
    api.lock_reference(proj, cand_audited, state="base", character="lead")
    assert canonical_sc.is_file() and not legacy_sc.exists()
    assert proj.rel(legacy_sc) in storage_obj.deleted

    # 3. Remote storage delete failures are non-fatal and still clear local sidecars.
    proj.storage = _FakeStorage(fail_delete=True)
    api.lock_reference(proj, cand_unaudited, state="base", character="lead")
    assert not canonical_sc.exists() and not legacy_sc.exists()

    # 4. Fallback to storage.delete_file(rel) on both lock_reference and direct seed_from_photos.
    storage_file = _FakeFileOnlyStorage()
    proj.storage = storage_file
    api.lock_reference(proj, cand_audited, state="base", character="lead")
    legacy_sc.write_text(json.dumps({"passed": True}), encoding="utf-8")
    storage_file.deleted.clear()

    upload = _write_png(tmp_path / "seed_portrait.png", size=(256, 256))
    api.seed_reference_from_photos(proj, [upload], state="base", character="lead", mode="direct")
    assert not canonical_sc.exists() and not legacy_sc.exists()
    assert proj.rel(canonical_sc) in storage_file.deleted
    assert proj.rel(legacy_sc) in storage_file.deleted


def test_mixed_upload_portraits_detect_domain_mismatch(tmp_path: Path) -> None:
    """Mixing real camera photos and stylized art never hides behind an 'unknown' verdict."""
    photo_real = _write_png(tmp_path / "real_photo.png", color=(120, 110, 100))
    photo_cg = _write_png(tmp_path / "cg_render.png", color=(210, 160, 230))
    realistic_manifest = _make_manifest(style="35mm live-action film", is_realistic_style=True)
    stylized_manifest = _make_manifest(style="Cel-shaded 2D animation", is_realistic_style=False)

    # 1. Mixed [real, stylized] on realistic project -> mismatch flagged with restyle warning.
    for photos, target_manifest, replies, expected_med in (
        (
            [photo_real, photo_cg],
            realistic_manifest,
            [
                SourcePortraitMediumVerdict(
                    medium="photorealistic", confidence=0.95, style_summary="camera portrait"
                ),
                SourcePortraitMediumVerdict(
                    medium="stylized", confidence=0.91, style_summary="glossy 3D CG render"
                ),
            ],
            "stylized",
        ),
        (
            [photo_cg, photo_real],
            stylized_manifest,
            [
                SourcePortraitMediumVerdict(
                    medium="stylized", confidence=0.93, style_summary="cel-shaded anime art"
                ),
                SourcePortraitMediumVerdict(
                    medium="photorealistic", confidence=0.92, style_summary="DSLR headshot"
                ),
            ],
            "photorealistic",
        ),
    ):
        mixed_llm = _StubLLM(replies=replies)
        res_mixed = reference_mod.check_upload_style_domain_mismatch(
            photos,
            manifest=target_manifest,
            judge=VisionJudge(mixed_llm),  # type: ignore[arg-type]
        )
        assert len(mixed_llm.calls) == 2
        assert res_mixed.mismatch_detected is True
        assert res_mixed.uploaded_medium == expected_med
        assert res_mixed.recommendation == "restyle_all_angles"
        assert res_mixed.recommended_preserve_uploaded_angles is False
        assert "mix photorealistic and stylized" in (res_mixed.warning or "").lower()

    # 3. Partial LLM error on one upload never falsely recommends preserve_original.
    partial_err_llm = _StubLLM(
        replies=[
            SourcePortraitMediumVerdict(
                medium="photorealistic", confidence=0.96, style_summary="camera portrait"
            ),
            LLMError("transient vision timeout"),
        ]
    )
    res_partial = reference_mod.check_upload_style_domain_mismatch(
        [photo_real, photo_cg],
        manifest=realistic_manifest,
        judge=VisionJudge(partial_err_llm),  # type: ignore[arg-type]
    )
    assert res_partial.mismatch_detected is False
    assert res_partial.recommendation == "unknown"
    assert res_partial.recommended_preserve_uploaded_angles is None


def test_in_place_panel_bounds_recrop_preserves_valid_qc_sidecar(tmp_path: Path) -> None:
    """In-place panel_bounds recrop preserves an existing sheet QC sidecar; new sheet clears it."""
    proj = _init_project(tmp_path / "recrop")
    storage = _FakeStorage()
    proj.storage = storage

    cand = _write_png(tmp_path / "audited.png", size=(640, 160))
    reference_mod.reference_sheet_qc_sidecar_path(cand).write_text(
        json.dumps({"passed": True, "score": 0.95, "issues": []}), encoding="utf-8"
    )
    ref = api.lock_reference(proj, cand, state="base", character="lead")
    assert ref.sheet is not None
    locked_sheet = proj.path(ref.sheet)
    storage.deleted.clear()

    bounds = {
        "front": (0, 0, 160, 160),
        "profile": (160, 0, 320, 160),
        "three_quarter": (320, 0, 480, 160),
        "face": (480, 0, 640, 160),
    }
    # 1. In-place recrop of locked_sheet keeps its valid QC sidecar intact.
    api.lock_reference(proj, locked_sheet, state="base", character="lead", panel_bounds=bounds)
    preserved = api.read_reference_sheet_qc_sidecar(locked_sheet)
    assert preserved is not None and preserved["passed"] is True
    assert storage.deleted == []

    # 2. Locking a different source image with custom panel_bounds clears the stale QC sidecar.
    other = _write_png(tmp_path / "other.png", size=(640, 160), color=(90, 90, 120))
    api.lock_reference(proj, other, state="base", character="lead", panel_bounds=bounds)
    assert api.read_reference_sheet_qc_sidecar(locked_sheet) is None
    assert proj.rel(reference_mod.reference_sheet_qc_sidecar_path(locked_sheet)) in storage.deleted

    # 3. Re-locking the same locked_sheet in place with single=True clears the QC sidecar.
    api.lock_reference(proj, cand, state="base", character="lead")
    assert api.read_reference_sheet_qc_sidecar(locked_sheet) is not None
    storage.deleted.clear()
    api.lock_reference(proj, locked_sheet, state="base", character="lead", single=True)
    assert api.read_reference_sheet_qc_sidecar(locked_sheet) is None
    assert proj.rel(reference_mod.reference_sheet_qc_sidecar_path(locked_sheet)) in storage.deleted


def test_seed_domain_check_runs_outside_project_locks(tmp_path: Path, project: Project) -> None:
    """Outbound upload-domain vision checks never hold manifest/run locks in direct or generate."""
    upload = _write_png(tmp_path / "portrait.png", size=(256, 256))

    def _make_unlock_llm(target_proj: Project, observed: list[bool]) -> _StubLLM:
        def _check() -> None:
            observed.append(target_proj.state.lock_path.exists())
            with target_proj.run_lock():
                pass

        return _StubLLM(
            SourcePortraitMediumVerdict(medium="stylized", confidence=0.9, style_summary="3D CG"),
            on_call=_check,
        )

    # 1. Direct mode: run_lock must NOT be held during complete_json.
    direct_proj = _init_project(tmp_path / "direct_lock_check")
    direct_locks: list[bool] = []
    direct_res = api.seed_reference_from_photos(
        direct_proj,
        [upload],
        state="base",
        character="lead",
        mode="direct",
        check_upload_domain=True,
        llm_client=_make_unlock_llm(direct_proj, direct_locks),  # type: ignore[arg-type]
    )
    assert direct_locks == [False]
    assert direct_res.domain_check is not None and direct_res.domain_check.mismatch_detected is True

    # 2. Generate mode: run_lock must NOT be held during complete_json.
    project.save_manifest(_make_manifest())
    gen_locks: list[bool] = []
    gen_res = api.seed_reference_from_photos(
        project,
        [upload],
        state="base",
        character="lead",
        mode="generate",
        layout="grid",
        include_back=False,
        comfy_provider=_FakeComfyProvider(),  # type: ignore[arg-type]
        check_upload_domain=True,
        llm_client=_make_unlock_llm(project, gen_locks),  # type: ignore[arg-type]
    )
    assert gen_locks == [False]
    assert gen_res.domain_check is not None and gen_res.domain_check.mismatch_detected is True
