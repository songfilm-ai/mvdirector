# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Cut 1 tests: CompiledAttempt, priority budget, upstream hygiene, and outcome logs."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from mvdirector.audio.genre import DIRECTING_SPECS
from mvdirector.comfy.client import ComfyClient
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.config import ProjectConfig
from mvdirector.generation.runner import RunBudget, ShotRunner, _filter_repair_directives
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    DefectTag,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MouthStateMode,
    PropDesign,
    QCReport,
    RetryStrategy,
    SectionBeat,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    SongInterpretation,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.planning.compiled import (
    CompiledAttempt,
    PromptOutcomeRecord,
    append_prompt_outcome,
    build_attempt_outcome_record,
    build_human_review_outcome_record,
    compile_shot_for_qc,
    get_active_compiled_attempt,
    load_prompt_outcome_tuples,
    use_active_compiled_attempt,
)
from mvdirector.planning.mix_planner import build_mix_manifest
from mvdirector.planning.prompt_lint import lint_budget_clamps, lint_shot_prompts
from mvdirector.planning.renderer import BudgetClause, fit_prompt_budget_with_report
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.vision import VisionJudge
from mvdirector.retry import RetryPolicy
from tests.conftest import FakeComfy
from tests.test_pipeline import ScriptedGate


def _make_still_template(ref_params: list[str]) -> WorkflowTemplate:
    graph: dict[str, Any] = {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "length": 0}},
        "3": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512}},
        "4": {"class_type": "KSampler", "inputs": {"seed": 0}},
        "9": {"class_type": "SaveImage", "inputs": {}},
    }
    inputs: dict[str, list[dict[str, str]]] = {
        "positive_prompt": [{"node": "1", "field": "text"}],
        "negative_prompt": [{"node": "2", "field": "text"}],
        "width": [{"node": "3", "field": "width"}],
        "height": [{"node": "3", "field": "height"}],
        "seed": [{"node": "4", "field": "seed"}],
    }
    for idx, param in enumerate(ref_params, start=10):
        graph[str(idx)] = {"class_type": "LoadImage", "inputs": {"image": ""}}
        inputs[param] = [{"node": str(idx), "field": "image"}]
    bindings = WorkflowBindings.model_validate(
        {
            "workflow": "still.json",
            "inputs": inputs,
            "output": {"node": "9", "extensions": [".png"]},
        }
    )
    return WorkflowTemplate(name="still", graph=graph, bindings=bindings)


def _base_manifest(shot: Shot, *, tone: str = "Somber, reflective, resolute") -> Manifest:
    return Manifest(
        title="Compiler Cut 1 Test",
        duration=16.0,
        fps=24,
        character=Character(
            name="Aria",
            appearance="Adult vocalist with dark hair and brown eyes",
            wardrobe=[WardrobeState(id="base", description="Charcoal wool coat over knit top")],
        ),
        visual_bible=VisualBible(
            style="35mm cinematic realism",
            palette="cool slate and amber",
            lighting="soft tungsten side key",
            interpretation=SongInterpretation(
                tone=tone,
                section_beats=[SectionBeat(section="Verse 1", emotion="Somber grief")],
            ),
            settings=[SetDesign(name="Studio", description="Dim brick rehearsal room")],
            props=[
                PropDesign(
                    id="ledger",
                    name="Leather Ledger",
                    description="Weathered brown notebook",
                ),
                PropDesign(
                    id="lantern",
                    name="Brass Lantern",
                    description="Warm oil lantern",
                ),
            ],
        ),
        shots=[shot],
    )


def _make_shot(**overrides: Any) -> Shot:
    defaults: dict[str, Any] = {
        "id": "s001",
        "index": 0,
        "start": 0.0,
        "end": 4.0,
        "num_frames": 97,
        "type": ShotType.LIPSYNC,
        "framing": Framing.MEDIUM_CLOSE,
        "section": "Verse 1",
        "setting": "Studio",
        "lyrics": "Hold the silence until morning comes",
        "still_prompt": "Aria stands near a brick wall in warm tungsten light.",
        "motion_prompt": "Aria sings earnestly into the lens with subtle shoulder sway.",
        "audio_slice": AudioSlice(path="audio/s001.wav", start=0.0, end=4.0, head_handle=0.0),
        "still": AssetState(attempts_allowed=3),
        "video": AssetState(attempts_allowed=3),
        "spec": ShotSpec(
            framing=Framing.MEDIUM_CLOSE,
            face_visibility=FaceVisibilityMode.FRONTAL,
            mouth_state=MouthStateMode.SINGING,
            still_scene="Aria stands near a brick wall in warm tungsten light.",
            motion_action="Aria sings earnestly into the lens with subtle shoulder sway.",
        ),
    }
    defaults.update(overrides)
    return Shot(**defaults)


def test_zero_prompt_text_predicate_imports_outside_planning() -> None:
    """No module outside planning/ may import is_*_prompt, effective_shot_framing, etc."""
    src_root = Path(__file__).resolve().parent.parent / "src" / "mvdirector"
    banned = {
        "effective_shot_framing",
        "shot_prompt_hides_mouth",
        "is_somber_vocal_mood",
        "is_rear_view_prompt",
        "is_silhouette_prompt",
        "is_hands_detail_prompt",
        "is_profile_view_prompt",
        "is_three_quarter_view_prompt",
        "is_face_obscured_prompt",
        "is_overhead_wide_prompt",
        "is_distant_subject_prompt",
        "is_macro_detail_prompt",
        "is_wide_framing_prompt",
    }
    violations: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        rel = path.relative_to(src_root)
        if rel.parts[0] == "planning":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in banned:
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.Attribute) and node.attr in banned:
                violations.append(f"{rel}:{node.lineno}: .{node.attr}")
    assert violations == []


def test_priority_budget_never_evicts_governed_and_flags_governed_over_budget() -> None:
    """Governed clauses survive verbose lower-tier prose; oversized governed triggers lint error."""
    clauses = [
        BudgetClause(text="Medium close-up, eye-level, frontal.", tier="governed", label="header"),
        BudgetClause(text="@image1 shows Aria's appearance.", tier="refs", label="refs"),
        BudgetClause(
            text=" ".join(["verbose"] * 45) + " background scenery detail.",
            tier="setting",
            label="setting",
        ),
        BudgetClause(
            text=" ".join(["moody"] * 30) + " atmospheric cue.",
            tier="flavor",
            label="flavor",
        ),
        BudgetClause(
            text="Singing actively with clear natural mouth movement.",
            tier="governed",
            label="mouth_state",
        ),
    ]
    out, clamps = fit_prompt_budget_with_report(clauses, max_words=28, max_chars=240)
    assert "Medium close-up" in out
    assert "Singing actively" in out
    assert "@image1 shows Aria" in out
    assert len(out) <= 240
    assert all(c.axis != "governed_over_budget" for c in clamps)

    # Oversized governed clauses alone emit governed_over_budget clamp + lint error.
    oversized = [
        BudgetClause(
            text="Tight macro close-up locked strictly on hands and focal leather ledger.",
            tier="governed",
            label="header",
        ),
        BudgetClause(
            text="No face, no head, no torso, static tripod camera with zero zoom out.",
            tier="governed",
            label="hands_lock",
        ),
    ]
    out_small, small_clamps = fit_prompt_budget_with_report(oversized, max_words=6, max_chars=45)
    assert len(out_small) <= 45
    assert any(c.clamped_to == "governed_over_budget" for c in small_clamps)
    lint_issues = lint_budget_clamps("s001", small_clamps, modality="still")
    assert any(i.rule == "governed_over_budget" and i.severity == "error" for i in lint_issues)


def test_genre_profiles_visual_phrasing_and_audio_jargon_lint_backstop() -> None:
    """Genre visual fields contain no audio jargon; lint catches it unless instrument shown."""
    for name, spec in DIRECTING_SPECS.items():
        visual = f"{spec.performance_energy} {spec.lipsync_delivery}".lower()
        assert "snare" not in visual, f"{name} contains 'snare'"
        assert "drum hit" not in visual, f"{name} contains 'drum hit'"
        assert "drum accent" not in visual, f"{name} contains 'drum accent'"
        assert "bass and riser" not in visual, f"{name} contains 'bass and riser'"

    bad_shot = _make_shot(
        still_prompt="Aria stands in a dim corridor.",
        motion_prompt="Sharp head nods on the snare and bass drops.",
        spec=ShotSpec(
            framing=Framing.MEDIUM_CLOSE,
            still_scene="Aria stands in a dim corridor.",
            motion_action="Sharp head nods on the snare and bass drops.",
        ),
    )
    manifest = _base_manifest(bad_shot)
    issues = lint_shot_prompts(
        manifest,
        bad_shot,
        still_prompt=bad_shot.still_prompt,
        motion_prompt=bad_shot.motion_prompt,
    )
    assert any(i.rule == "audio_jargon_in_visual_prompt" for i in issues)

    # On-screen drummer playing a snare drum is exempted.
    drummer = _make_shot(
        type=ShotType.PERFORMANCE,
        lyrics="",
        still_prompt="Drummer seated behind a wooden drum kit with snare and cymbals.",
        motion_prompt="Drummer strikes the snare drum sharply under warm overhead light.",
        spec=ShotSpec(
            framing=Framing.MEDIUM,
            still_scene="Drummer seated behind a wooden drum kit with snare and cymbals.",
            motion_action="Drummer strikes the snare drum sharply under warm overhead light.",
        ),
    )
    drummer_issues = lint_shot_prompts(
        _base_manifest(drummer),
        drummer,
        still_prompt=drummer.still_prompt,
        motion_prompt=drummer.motion_prompt,
    )
    assert not any(i.rule == "audio_jargon_in_visual_prompt" for i in drummer_issues)


def test_neutral_reference_sheets_across_all_variants() -> None:
    """All non-headless character sheet prompts enforce a calm, neutral, relaxed expression."""
    shot = _make_shot()
    manifest = _base_manifest(shot)
    for text in (
        prompts.sheet_prompt(manifest, "grid"),
        prompts.derived_sheet_prompt(manifest, "grid", "base"),
        prompts.state_sheet_prompt(manifest, "grid", "base"),
        prompts.seed_sheet_prompt(manifest, "grid"),
    ):
        assert "calm, neutral, relaxed facial expression across all panels" in text.lower()
    headless = prompts.sheet_prompt(manifest, "headless_3panel")
    assert "no face appears in any panel" in headless.lower()


def test_mix_planner_populates_shot_spec_on_every_shot(analysis: Analysis) -> None:
    """Mix Mode shots always carry a typed ShotSpec matching their framing and prose."""
    manifest = build_mix_manifest(
        ProjectConfig(),
        analysis,
        "35mm cinema",
        llm=None,
    )
    assert manifest.shots
    for shot in manifest.shots:
        assert shot.spec is not None
        assert shot.spec.framing == shot.framing
        assert shot.spec.still_scene
        assert shot.spec.motion_action
        assert "camera" not in shot.spec.motion_action.lower()
        compiled_vid = compile_shot_for_qc(manifest, shot, kind=AssetKind.VIDEO)
        assert compiled_vid.generator_prompt.lower().count("camera") == 1


def test_compiled_attempt_frame1_somber_gate_and_prop_unbind_consistency(
    project: Project, sample_png: bytes
) -> None:
    """Auto-unbound prop is omitted from Vision QC; Still QC gets Frame-1 somber expression gate."""
    ledger_img = project.path("assets/props/ledger.png")
    lantern_img = project.path("assets/props/lantern.png")
    ref_img = project.path("assets/reference/lead_front.png")
    for p in (ledger_img, lantern_img, ref_img):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(sample_png)

    shot = _make_shot(
        props=["ledger", "lantern"],
        still=AssetState(attempts_allowed=5),
        spec=ShotSpec(
            framing=Framing.MEDIUM_CLOSE,
            face_visibility=FaceVisibilityMode.FRONTAL,
            mouth_state=MouthStateMode.SINGING,
            prop_focus=["lantern"],
            still_scene="Aria stands in the studio holding the Leather Ledger beside a table.",
            motion_action="Aria sings earnestly with calm poise.",
        ),
    )
    manifest = _base_manifest(shot)
    manifest.character.references["base"] = manifest.character.references.get("base") or __import__(
        "mvdirector.models", fromlist=["ReferenceSet"]
    ).ReferenceSet(panels={"front": project.rel(ref_img)})
    manifest.visual_bible.props[0].plate = project.rel(ledger_img)
    manifest.visual_bible.props[1].plate = project.rel(lantern_img)

    # Record 2 non-consecutive duplication failures citing Leather Ledger -> runner auto-unbinds it.
    dup_qc = QCReport(
        passed=False,
        score=0.35,
        checks=[
            CheckResult(
                name="vision_spec",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.35,
                detail="Duplication of singular hero prop: second Leather Ledger appears.",
                defect_tags=[DefectTag.PROP_DUPLICATION],
            )
        ],
    )
    blur_qc = QCReport(
        passed=False,
        score=0.45,
        checks=[
            CheckResult(
                name="sharpness",
                status=CheckStatus.FAILED,
                hard=True,
                score=0.45,
                detail="image is blurry",
            )
        ],
    )
    for num, rep in ((1, dup_qc), (2, blur_qc), (3, dup_qc)):
        shot.still.attempts.append(
            Attempt(number=num, strategy=RetryStrategy.INITIAL, seed=num, prompt="p", qc=rep)
        )

    still_tpl = _make_still_template(["reference_image", "prop_image", "prop_image_2"])
    captured_qc_kwargs: list[dict[str, Any]] = []

    class _CapturingGate:
        def evaluate(
            self, _path: Path, _shot: Shot, _manifest: Manifest, _id: Any, **kw: Any
        ) -> QCReport:
            captured_qc_kwargs.append(dict(kw))
            return QCReport(passed=True, score=0.92, checks=[])

    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=_CapturingGate(), video=ScriptedGate([True]), face_analyzer=None),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": still_tpl, "still": still_tpl},
        RunBudget(10),
    )

    # _prop_paths ranks by prop_focus ('lantern') ahead of still_scene mention ('ledger').
    shot_clean = _make_shot(props=["ledger", "lantern"], spec=shot.spec)
    assert [n for n, _ in runner._prop_paths(shot_clean)] == ["Brass Lantern", "Leather Ledger"]

    # On attempt 4, ledger is auto-unbound for BOTH generator AND Vision QC.
    runner.run([AssetKind.STILL], shot_ids=["s001"])
    assert captured_qc_kwargs
    qc_kw = captured_qc_kwargs[-1]
    extra_refs = qc_kw.get("extra_references") or []
    assert all("Leather Ledger" not in label for label, _ in extra_refs)
    assert any("Brass Lantern" in label for label, _ in extra_refs)
    compiled: CompiledAttempt = qc_kw["compiled"]
    assert isinstance(compiled, CompiledAttempt)
    assert "ledger" not in compiled.bound_prop_ids
    assert "lantern" in compiled.bound_prop_ids
    assert shot.still.attempts[-1].resolved_intent_digest == compiled.resolved_intent_digest

    # Vision specification for STILL receives Frame-1 somber expression gate & omits unbound ledger.
    spec_text = VisionJudge.specification(shot, manifest, compiled=compiled, kind=AssetKind.STILL)
    assert "Expression register (Frame 1 still)" in spec_text
    assert "Hero prop (Brass Lantern)" in spec_text
    assert "Hero prop (Leather Ledger)" not in spec_text
    assert "@image" not in compiled.qc_semantic_prompt


def test_repair_still_directive_filtering_and_content_safety() -> None:
    """REPAIR_STILL strips closed-mouth lipsync directives and framing/camera overrides."""
    shot = _make_shot()
    manifest = _base_manifest(shot)
    compiled = compile_shot_for_qc(manifest, shot, kind=AssetKind.STILL)
    filtered = _filter_repair_directives(
        [
            "Keep lips closed and relaxed; fix warped upper tooth.",
            "Pull back to a wide shot and pan left to show the hallway.",
        ],
        compiled,
    )
    joined = " ".join(filtered).lower()
    assert "lips closed" not in joined
    assert "pull back" not in joined
    assert "pan left" not in joined
    assert "warped upper tooth" in joined


def test_contextvar_and_prompt_outcome_tuple_logging(tmp_path: Path) -> None:
    """Active CompiledAttempt ContextVar scopes cleanly and outcome tuples join QC + approval."""
    shot = _make_shot()
    manifest = _base_manifest(shot)
    compiled = compile_shot_for_qc(manifest, shot, kind=AssetKind.STILL)
    assert get_active_compiled_attempt() is None
    with use_active_compiled_attempt(compiled) as active:
        assert active is compiled
        assert get_active_compiled_attempt() is compiled
    assert get_active_compiled_attempt() is None

    proj_root = tmp_path / "proj"
    qc = QCReport(
        passed=True,
        score=0.91,
        checks=[CheckResult(name="vision_spec", status=CheckStatus.PASSED, hard=True, score=0.91)],
    )
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=42,
            prompt=compiled.generator_prompt,
            resolved_intent_digest=compiled.resolved_intent_digest,
            qc=qc,
        )
    )
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 1

    append_prompt_outcome(
        proj_root,
        build_attempt_outcome_record(
            shot, AssetKind.STILL, attempt_number=1, compiled=compiled, qc=qc
        ),
    )
    append_prompt_outcome(
        proj_root,
        build_human_review_outcome_record(shot, AssetKind.STILL, decision="approved"),
    )
    tuples = load_prompt_outcome_tuples(proj_root)
    assert len(tuples) == 1
    row = tuples[0]
    assert row["shot_id"] == "s001"
    assert row["is_first_pass"] is True
    assert row["resolved_intent_digest"] == compiled.resolved_intent_digest
    assert row["shot_spec"]["framing"] == "medium_close"
    assert row["compiled"]["qc_semantic_prompt"] == compiled.qc_semantic_prompt
    assert row["first_pass_qc"]["passed"] is True
    assert row["human_approval"] == "approved"


def test_priority_budget_trims_oversized_action_clause_instead_of_dropping_scene() -> None:
    """Oversized action clauses trim cleanly into remaining budget rather than dropping scenes."""
    clauses = [
        BudgetClause("Slow continuous dolly push-in toward the performer.", "governed", "camera"),
        BudgetClause(
            "@image1 stands on a rain-slick rooftop balcony overlooking glowing neon billboards "
            "while fog drifts past rusted antennas and distant headlights weave along wet avenues "
            "beneath heavy storm clouds as sparks scatter through the humid midnight air.",
            "action",
            "scene",
        ),
        BudgetClause("Warm nostalgic amber cinematic flavor.", "flavor", "flavor"),
    ]
    out, clamps = fit_prompt_budget_with_report(clauses, max_words=24, max_chars=260)
    assert "dolly push-in" in out.lower()
    assert "@image1 stands on a rain-slick rooftop" in out
    assert len(out.split()) <= 24
    assert len(out) <= 260
    assert any(c.clamped_to.startswith("trimmed:") for c in clamps)

    # Sole oversized non-governed clause must never return an empty string.
    sole_out, _ = fit_prompt_budget_with_report(
        [BudgetClause("word " * 80, "action", "scene")], max_words=10
    )
    assert sole_out and len(sole_out.split()) <= 10

    # Zero/negative max_words clamps cleanly to 1 instead of negative slicing.
    zero_out, _ = fit_prompt_budget_with_report(
        [BudgetClause("Single frame action.", "action", "scene")], max_words=0
    )
    assert zero_out


def test_prompt_outcomes_rejects_symlink_escape_and_handles_concurrent_writes(
    tmp_path: Path,
) -> None:
    """Outcome JSONL rejects symlink escapes outside project_root and survives 16-thread bursts."""
    from concurrent.futures import ThreadPoolExecutor

    shot = _make_shot()
    manifest = _base_manifest(shot)
    compiled = compile_shot_for_qc(manifest, shot, kind=AssetKind.STILL)
    rec = build_attempt_outcome_record(
        shot, AssetKind.STILL, attempt_number=1, compiled=compiled, qc=None
    )

    # Symlink escape defense: assets/ pointing outside project_root must be rejected.
    outside = tmp_path / "outside"
    outside.mkdir()
    evil_root = tmp_path / "evil_proj"
    evil_root.mkdir()
    (evil_root / "assets").symlink_to(outside)
    append_prompt_outcome(evil_root, rec)
    assert not (outside / "prompt_outcomes.jsonl").exists()
    assert load_prompt_outcome_tuples(evil_root) == []

    # Concurrent 16-thread stress write: 160 records, zero JSON corruption or lost rows.
    stress_root = tmp_path / "stress_proj"
    stress_root.mkdir()

    def _write_one(idx: int) -> None:
        s_copy = shot.model_copy(update={"id": f"s{idx:03d}"})
        c_copy = compiled.model_copy(update={"shot_id": s_copy.id})
        r = build_attempt_outcome_record(
            s_copy, AssetKind.STILL, attempt_number=1, compiled=c_copy, qc=None
        )
        append_prompt_outcome(stress_root, r)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(_write_one, range(160)))

    rows = load_prompt_outcome_tuples(stress_root)
    assert len(rows) == 160
    assert len({r["shot_id"] for r in rows}) == 160


def test_docx_loader_rejects_oversized_decompressed_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bounded DOCX stream reader rejects payloads exceeding _MAX_DOCX_XML_BYTES."""
    import zipfile

    import mvdirector.bench.canary_corpus as corpus_mod

    docx_path = tmp_path / "oversized.docx"
    with zipfile.ZipFile(docx_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", "<w:document>" + ("A" * 2048) + "</w:document>")

    monkeypatch.setattr(corpus_mod, "_MAX_DOCX_XML_BYTES", 256)
    with pytest.raises(ValueError, match="exceeds"):
        corpus_mod.load_song_sheet_tracks(docx_path)


def test_hands_detail_suppresses_portrait_anchors_room_inventory_and_face_qc(
    tmp_path: Path, sample_png: bytes
) -> None:
    """HANDS_DETAIL forces IdentityAnchorMode.NONE, concise setting, sleeve ref & face guard."""
    from mvdirector.comfy.profiles import PromptDialectSpec
    from mvdirector.models import (
        CameraMove,
        FaceVisibilityMode,
        IdentityAnchorMode,
        ReferenceSet,
    )
    from mvdirector.planning.renderer import (
        render_motion_prompt,
        render_still_prompt,
        still_ref_role_description,
    )
    from mvdirector.planning.resolver import ResolveContext, resolve_shot_intent

    hands_shot = _make_shot(
        id="s010",
        type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        lyrics="",
        spec=ShotSpec(
            framing=Framing.CLOSE_UP,
            camera_move=CameraMove.STATIC,
            face_visibility=FaceVisibilityMode.HANDS_DETAIL,
            mouth_state=MouthStateMode.NONE,
            identity_anchor_mode=IdentityAnchorMode.FULL,
            still_scene=(
                "Tight detail of weathered fingers pressing a cold brass latch on a wet door."
            ),
            motion_action="Fingers press firmly against the brass latch as rainwater beads.",
        ),
    )
    manifest = _base_manifest(hands_shot)
    manifest.character.invariants = "silver nose ring, dark cropped hair, scar over left brow"
    manifest.visual_bible.settings[0].description = (
        "Long vaulted limestone corridor with arched iron doors, flickering wall sconces, "
        "puddled flagstones, and a tall stained-glass window at the far end."
    )

    dialect = PromptDialectSpec(identity_anchor_mode=IdentityAnchorMode.MINIMAL)
    resolved = resolve_shot_intent(
        manifest,
        hands_shot,
        context=ResolveContext(
            dialect=dialect, reference_attached=True, pin_character_details=True
        ),
    )
    assert resolved.identity_anchor_mode is IdentityAnchorMode.NONE
    assert any(c.constraint == "hands_detail_no_face_anchor" for c in resolved.clamps)

    still_p = render_still_prompt(resolved, dialect=dialect)
    motion_p = render_motion_prompt(resolved, dialect=dialect)
    for out in (still_p.lower(), motion_p.lower()):
        assert "silver nose ring" not in out
        assert "dark cropped hair" not in out
        assert "scar over left brow" not in out
        assert "always:" not in out
    assert "Setting: Studio" in still_p
    assert "stained-glass window" not in still_p.lower()

    # Required reference_image description on hands_detail constrains to skin/sleeve only.
    desc = still_ref_role_description(
        "reference_image", characters=resolved.characters, hands_detail=True
    )
    assert desc is not None and "face and head out of frame" in desc.lower()

    # Negative boundary: normal medium performance shot retains identity anchors & set description.
    normal_shot = _make_shot(
        id="s011",
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        lyrics="",
        spec=ShotSpec(
            framing=Framing.MEDIUM,
            face_visibility=FaceVisibilityMode.FRONTAL,
            mouth_state=MouthStateMode.CLOSED,
            still_scene="Performer pauses in the vaulted corridor looking down the hall.",
            motion_action="Performer shifts weight quietly.",
        ),
    )
    normal_resolved = resolve_shot_intent(
        manifest,
        normal_shot,
        context=ResolveContext(dialect=dialect, pin_character_details=True),
    )
    assert normal_resolved.identity_anchor_mode is IdentityAnchorMode.MINIMAL
    normal_still = render_still_prompt(normal_resolved, dialect=dialect)
    assert "stained-glass window" in normal_still.lower()
    assert "dark cropped hair" in normal_still.lower()

    # Runner preserves front ref on hands_detail stills (for skin tone / sleeve continuity) while
    # skipping optional portrait refs on R2V video.
    proj_dir = tmp_path / "hands_proj"
    proj_dir.mkdir()
    ref_p = proj_dir / "assets" / "ref_front.png"
    ref_p.parent.mkdir(parents=True)
    ref_p.write_bytes(sample_png)
    manifest.character.references["base"] = ReferenceSet(
        sheet="assets/ref_front.png", panels={"front": "assets/ref_front.png"}
    )
    project = Project(proj_dir, ProjectConfig())
    t2i_tpl = _make_still_template([])
    still_tpl = _make_still_template(["reference_image", "prop_image"])
    fake = FakeComfy(png=sample_png)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),  # type: ignore[arg-type]
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {"t2i": t2i_tpl, "still": still_tpl},
        RunBudget(4),
    )
    assert len(runner._still_reference_paths(hands_shot, None)) == 1
    assert runner._video_reference_paths(hands_shot, still_tpl) == []

    # Vision QC rubric explicitly instructs failing shot_spec_match if a face dominates frame.
    compiled = compile_shot_for_qc(manifest, hands_shot, kind=AssetKind.STILL)
    spec_text = VisionJudge.specification(hands_shot, manifest, compiled=compiled)
    assert "fail shot_spec_match if a performer's face or head appears prominently" in (
        spec_text.lower()
    )


def test_strip_dangling_tail_trims_incomplete_subordinate_clauses_safely() -> None:
    """Over-budget trimming drops incomplete subordinate fragments without hurting valid clauses."""
    from mvdirector.planning.renderer import _strip_dangling_tail, _trim_words_cleanly

    assert _strip_dangling_tail("turns her back to the lens while mist") == (
        "turns her back to the lens"
    )
    assert _strip_dangling_tail("leans against the railing when the fog") == (
        "leans against the railing"
    )
    assert _strip_dangling_tail("grasping the cold iron rail with her") == (
        "grasping the cold iron rail"
    )
    assert _strip_dangling_tail("turns sharply away because shadow") == "turns sharply away"
    assert (
        _trim_words_cleanly(
            "Turns her back to the lens while mist curls softly across the wet tiles.",
            8,
        )
        == "Turns her back to the lens."
    )

    # Negative boundaries: valid participial, finite, prepositional, and phrasal-verb endings stay.
    assert _strip_dangling_tail("glances over her shoulder while singing") == (
        "glances over her shoulder while singing"
    )
    assert _strip_dangling_tail("facing the camera as steam rises") == (
        "facing the camera as steam rises"
    )
    assert _strip_dangling_tail("stands completely silent before dawn") == (
        "stands completely silent before dawn"
    )
    assert _strip_dangling_tail("the warm amber stage lights fade out") == (
        "the warm amber stage lights fade out"
    )
    assert _strip_dangling_tail("she slowly steps back") == "she slowly steps back"


def test_append_prompt_outcome_stops_at_reader_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Appends past the reader's cap would grow disk forever while the file stays unreadable."""
    import mvdirector.planning.compiled as compiled_mod

    monkeypatch.setattr(compiled_mod, "_MAX_OUTCOME_LOG_BYTES", 600)
    root = tmp_path / "proj"
    root.mkdir()
    for n in range(50):
        append_prompt_outcome(
            root,
            PromptOutcomeRecord(
                event="attempt_qc", shot_id="s001", kind=AssetKind.STILL, attempt_number=n
            ),
        )
    log_path = root / "assets" / "prompt_outcomes.jsonl"
    size = log_path.stat().st_size
    assert 0 < size <= 600
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert 1 <= len(lines) < 50
    assert all(PromptOutcomeRecord.model_validate_json(line) for line in lines)
