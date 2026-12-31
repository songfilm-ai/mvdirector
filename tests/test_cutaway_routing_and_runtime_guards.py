# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for cutaway rescue routing, framing/crowd guards,
empty-lyric segmentation, and preflight stopword hygiene.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from mvdirector import api
from mvdirector.comfy.profiles import (
    ProfileCapabilities,
    ProfileMetadata,
    ResolvedProfile,
)
from mvdirector.comfy.router import ProfileRouter
from mvdirector.comfy.workflow import WorkflowTemplate
from mvdirector.config import (
    CONFIG_FILENAME,
    PolicyConfig,
    ProfileEntryConfig,
    ProjectConfig,
    RoutingConfig,
    RoutingRuleConfig,
    VideoConfig,
)
from mvdirector.errors import ConfigError, WorkflowBindingError
from mvdirector.generation.preflight import lint_reference_coverage
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    Analysis,
    AssetKind,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    Framing,
    LyricLine,
    Manifest,
    PropDesign,
    QCReport,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    TimeSpan,
    VisualBible,
)
from mvdirector.planning.renderer import (
    _BACKGROUND_CROWD_RE,
    _CLOSEUP_LOWER_BODY_STAGING_RE,
    render_still_prompt,
)
from mvdirector.planning.resolver import (
    CharacterRenderInfo,
    PropRenderInfo,
    ResolvedShotIntent,
)
from mvdirector.planning.segmenter import segment
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.image import ImageQC
from mvdirector.qc.video import VideoQC
from mvdirector.retry import RetryPolicy


def _write_workflow_pair(
    wf_dir: Path,
    stem: str,
    *,
    modality: str = "image",
    required: list[str] | None = None,
    inputs: dict[str, list[dict[str, str]]] | None = None,
    cap_inputs: list[str] | None = None,
) -> Path:
    wf_dir.mkdir(parents=True, exist_ok=True)
    graph = {
        "1": {"class_type": "MockText", "inputs": {"text": ""}},
        "2": {"class_type": "MockImage", "inputs": {"image": ""}},
        "3": {"class_type": "MockSampler", "inputs": {"seed": 0}},
        "4": {"class_type": "MockSave", "inputs": {"images": ["3", 0]}},
    }
    (wf_dir / f"{stem}.api.json").write_text(json.dumps(graph), encoding="utf-8")
    bindings_inputs = inputs or {
        "positive_prompt": [{"node": "1", "field": "text"}],
        "seed": [{"node": "3", "field": "seed"}],
    }
    if required is None:
        required = ["positive_prompt", "seed"]
    bindings = {
        "workflow": f"{stem}.api.json",
        "inputs": bindings_inputs,
        "required": required,
        "output": {"node": "4", "extensions": [".png" if modality == "image" else ".mp4"]},
        "profile": {
            "id": stem,
            "capabilities": {
                "modality": modality,
                "inputs": cap_inputs if cap_inputs is not None else [],
                "outputs_audio": False,
            },
        },
    }
    path = wf_dir / f"{stem}.bindings.json"
    path.write_text(json.dumps(bindings), encoding="utf-8")
    return path


def _make_resolved_profile(
    tmp_path: Path,
    stem: str,
    *,
    modality: str = "image",
    required: list[str] | None = None,
    inputs: dict[str, list[dict[str, str]]] | None = None,
    cap_inputs: list[str] | None = None,
) -> ResolvedProfile:
    wf_dir = tmp_path / "workflows"
    bpath = _write_workflow_pair(
        wf_dir,
        stem,
        modality=modality,
        required=required,
        inputs=inputs,
        cap_inputs=cap_inputs,
    )
    tpl = WorkflowTemplate.load(stem, bpath, root=tmp_path)
    meta = ProfileMetadata(
        id=stem,
        capabilities=ProfileCapabilities(
            modality=modality,
            inputs=frozenset(cap_inputs or ()),
        ),
    )
    return ResolvedProfile(profile_id=stem, template=tpl, metadata=meta)


def _shot(
    *,
    shot_id: str = "s001",
    index: int = 1,
    shot_type: ShotType = ShotType.BROLL,
    framing: Framing = Framing.MEDIUM,
    sketch_image: str | None = None,
    props: list[str] | None = None,
) -> Shot:
    return Shot(
        id=shot_id,
        index=index,
        start=0.0,
        end=3.0,
        audio_slice=AudioSlice(path=f"slices/{shot_id}.wav", start=0.0, end=3.0, head_handle=0.0),
        num_frames=73,
        type=shot_type,
        framing=framing,
        setting="Main Plaza",
        still_prompt="Test still scene.",
        motion_prompt="Subtle ambient movement.",
        sketch_image=sketch_image,
        props=props or [],
    )


def _init_project(root: Path, cfg: ProjectConfig) -> Project:
    root.mkdir(parents=True, exist_ok=True)
    (root / CONFIG_FILENAME).write_text(
        yaml.safe_dump(cfg.model_dump(mode="json", exclude_none=True), sort_keys=False),
        encoding="utf-8",
    )
    return Project(root, cfg)


def _stub_gates(cfg: ProjectConfig) -> QualityGates:
    return QualityGates(
        image=ImageQC(cfg.qc, cfg.video, None, None),
        video=VideoQC(cfg.qc, cfg.video, None, None, None),
        face_analyzer=None,
    )


class TestCutawayStillProfileRouting:
    """Router and API must keep non-singer stills off reference_image-required edit profiles."""

    def test_scan_fallback_skips_edit_only_profile_registered_first_for_broll(
        self, tmp_path: Path
    ) -> None:
        edit_prof = _make_resolved_profile(
            tmp_path,
            "mock_edit_still",
            required=["positive_prompt", "reference_image", "seed"],
            inputs={
                "positive_prompt": [{"node": "1", "field": "text"}],
                "reference_image": [{"node": "2", "field": "image"}],
                "seed": [{"node": "3", "field": "seed"}],
            },
            cap_inputs=["single_still", "multi_image_ref", "edit_source"],
        )
        t2i_prof = _make_resolved_profile(
            tmp_path,
            "mock_t2i_still",
            required=["positive_prompt", "seed"],
        )
        # Edit profile intentionally registered BEFORE T2I profile (mirrors hosted fallback map).
        router = ProfileRouter(
            {"mock_edit_still": edit_prof, "mock_t2i_still": t2i_prof},
            routing=RoutingConfig(),
            policy=PolicyConfig(),
        )
        broll = _shot(shot_type=ShotType.BROLL)
        resolved = router.resolve(broll, AssetKind.STILL)
        assert resolved.profile_id == "mock_t2i_still"

        # Singer shots can still use the edit profile cleanly.
        singer = _shot(shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP)
        resolved_singer = router.resolve(singer, AssetKind.STILL)
        assert resolved_singer.profile_id == "mock_edit_still"

    def test_broll_with_only_edit_profile_raises_actionable_config_error(
        self, tmp_path: Path
    ) -> None:
        edit_prof = _make_resolved_profile(
            tmp_path,
            "mock_edit_only",
            required=["positive_prompt", "reference_image", "seed"],
            inputs={
                "positive_prompt": [{"node": "1", "field": "text"}],
                "reference_image": [{"node": "2", "field": "image"}],
                "seed": [{"node": "3", "field": "seed"}],
            },
            cap_inputs=["single_still", "edit_source"],
        )
        router = ProfileRouter(
            {"still": edit_prof},
            routing=RoutingConfig(
                rules=[
                    RoutingRuleConfig(
                        profile="still",
                        modality="image",
                        shot_types=[ShotType.BROLL],
                    )
                ]
            ),
            policy=PolicyConfig(),
        )
        broll = _shot(shot_type=ShotType.BROLL)
        with pytest.raises(ConfigError, match="requires reference_image"):
            router.resolve(broll, AssetKind.STILL)

        # Non-singer shot with explicit sketch_image IS allowed on the edit profile.
        broll_sketch = _shot(shot_type=ShotType.BROLL, sketch_image="assets/sketch.png")
        assert router.resolve(broll_sketch, AssetKind.STILL).profile_id == "mock_edit_only"

    def test_api_generate_videos_loads_t2i_under_default_lipsync_fallback_mode(
        self, tmp_path: Path
    ) -> None:
        wf_dir = tmp_path / "workflows"
        _write_workflow_pair(
            wf_dir, "mock_t2i", modality="image", required=["positive_prompt", "seed"]
        )
        _write_workflow_pair(
            wf_dir,
            "mock_edit",
            modality="image",
            required=["positive_prompt", "reference_image", "seed"],
            inputs={
                "positive_prompt": [{"node": "1", "field": "text"}],
                "reference_image": [{"node": "2", "field": "image"}],
                "seed": [{"node": "3", "field": "seed"}],
            },
        )
        _write_workflow_pair(
            wf_dir,
            "mock_lipsync",
            modality="video",
            cap_inputs=["single_still", "audio_stem"],
        )
        _write_workflow_pair(
            wf_dir,
            "mock_i2v",
            modality="video",
            cap_inputs=["single_still"],
        )
        cfg = ProjectConfig(
            title="Cutaway Loader Test",
            comfy={
                "workflows_dir": "workflows",
                "workflows": {
                    "t2i": "mock_t2i.bindings.json",
                    "still": "mock_edit.bindings.json",
                    "lipsync": "mock_lipsync.bindings.json",
                    "i2v": "mock_i2v.bindings.json",
                },
            },
            profiles={
                "edit_failover": ProfileEntryConfig(workflow="mock_edit.bindings.json"),
            },
            # Default lipsync_fallback=True, mode="performance", smart_cutaway_rescue=False
            retry={
                "lipsync_fallback": True,
                "lipsync_fallback_mode": "performance",
                "smart_cutaway_rescue": False,
            },
            llm={"enabled": False},
            qc={"vision_enabled": False},
        )
        project = _init_project(tmp_path, cfg)
        manifest = Manifest(
            title="Cutaway Loader Test",
            duration=10.0,
            fps=24,
            visual_bible=VisualBible(settings=[SetDesign(name="Main Plaza")]),
            shots=[_shot(shot_id="s001", shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP)],
        )
        project.save_manifest(manifest)

        loaded_names: list[str] = []
        orig_loader = api._load_templates_and_router

        def _spy_loader(proj: Project, names: list[str]) -> Any:
            loaded_names.extend(names)
            return orig_loader(proj, names)

        class _NoopComfy:
            def ping(self) -> None:
                pass

            def __enter__(self) -> _NoopComfy:
                return self

            def __exit__(self, *args: object) -> None:
                pass

        class _NoopProvider:
            def lease(self, proj: Project) -> _NoopComfy:
                return _NoopComfy()

        with (
            patch.object(api, "_load_templates_and_router", side_effect=_spy_loader),
            patch.object(api, "build_quality_gates", side_effect=lambda c, _llm: _stub_gates(c)),
            patch.object(api.ShotRunner, "run", return_value=None),
        ):
            api.generate(
                tmp_path,
                [AssetKind.VIDEO],
                skip_preflight=True,
                comfy_provider=_NoopProvider(),
            )
        assert "t2i" in loaded_names

    def test_runner_can_fall_back_to_broll_rejects_edit_only_profile_and_rolls_back(
        self, tmp_path: Path
    ) -> None:
        edit_prof = _make_resolved_profile(
            tmp_path,
            "mock_edit_only",
            required=["positive_prompt", "reference_image", "seed"],
            inputs={
                "positive_prompt": [{"node": "1", "field": "text"}],
                "reference_image": [{"node": "2", "field": "image"}],
                "seed": [{"node": "3", "field": "seed"}],
            },
            cap_inputs=["single_still", "edit_source"],
        )
        i2v_prof = _make_resolved_profile(
            tmp_path,
            "mock_i2v",
            modality="video",
            cap_inputs=["single_still"],
        )
        cfg = ProjectConfig(
            title="Cutaway Rollback Test",
            llm={"enabled": False},
            qc={"vision_enabled": False},
        )
        project = _init_project(tmp_path, cfg)
        shot = _shot(shot_id="s001", shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP)
        shot.character = "lead"
        shot.characters = ["lead"]
        manifest = Manifest(
            title="Cutaway Rollback Test",
            duration=10.0,
            fps=24,
            character=Character(name="Lead", appearance="short dark hair"),
            visual_bible=VisualBible(settings=[SetDesign(name="Main Plaza")]),
            shots=[shot],
        )
        project.save_manifest(manifest)

        router = ProfileRouter(
            {"still": edit_prof, "i2v": i2v_prof},
            routing=RoutingConfig(),
            policy=PolicyConfig(),
        )
        runner = ShotRunner(
            project,
            manifest,
            comfy=object(),  # type: ignore[arg-type]
            gates=_stub_gates(cfg),
            policy=RetryPolicy(cfg.retry, cfg.seed, None),
            templates={"still": edit_prof.template, "i2v": i2v_prof.template},
            budget=RunBudget(10),
            router=router,
        )
        # No T2I profile available -> cutaway fallback must report False up front.
        assert runner._can_fall_back_to_broll(shot) is False

        # Adversarial path-traversal sketch_image on non-singer shot is rejected safely.
        traversal_shot = _shot(
            shot_id="s002", shot_type=ShotType.BROLL, sketch_image="../../etc/passwd"
        )
        assert (
            runner._missing_required_still_asset(traversal_shot, edit_prof.template)
            == "reference_image"
        )

        # Even if a T2I profile exists initially, a WorkflowBindingError during sequential
        # cutaway still rendering rolls the shot back cleanly instead of raising.
        t2i_prof = _make_resolved_profile(tmp_path, "t2i", required=["positive_prompt", "seed"])
        router_with_t2i = ProfileRouter(
            {"still": edit_prof, "t2i": t2i_prof, "i2v": i2v_prof},
            routing=RoutingConfig(),
            policy=PolicyConfig(),
        )
        runner_with_t2i = ShotRunner(
            project,
            manifest,
            comfy=object(),  # type: ignore[arg-type]
            gates=_stub_gates(cfg),
            policy=RetryPolicy(cfg.retry, cfg.seed, None),
            templates={
                "still": edit_prof.template,
                "t2i": t2i_prof.template,
                "i2v": i2v_prof.template,
            },
            budget=RunBudget(10),
            router=router_with_t2i,
        )
        assert runner_with_t2i._can_fall_back_to_broll(shot) is True

        with patch.object(
            runner_with_t2i,
            "_run_asset",
            side_effect=WorkflowBindingError("missing required parameters: reference_image"),
        ):
            ok = runner_with_t2i._convert_lipsync_to_broll(shot, shot.video)
        assert ok is False
        assert shot.type is ShotType.LIPSYNC
        assert shot.character == "lead"


class TestCloseUpFramingAndCrowdAntiCloning:
    """Renderer & runner guards against close-up pull-back and background wardrobe cloning."""

    @pytest.mark.parametrize(
        "scene",
        [
            "The guitarist stands tall under stage spotlights with a guitar slung low at hip.",
            "The cellist kneeling beside the amplifier gazes into the lens.",
            "The vocalist stands tall at twilight, hands crossed low over the case.",
        ],
    )
    def test_closeup_with_lower_body_staging_reinforces_tight_portrait(self, scene: str) -> None:
        intent = ResolvedShotIntent(
            shot_id="s002",
            shot_type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
            still_scene=scene,
            characters=[CharacterRenderInfo(id="lead", name="Lead Singer")],
            props=[PropRenderInfo(id="guitar", name="Acoustic guitar", description="spruce top")],
        )
        prompt = render_still_prompt(
            intent,
            bound_references=["reference_image", "set_image"],
        )
        assert "tight head-and-shoulders portrait cropped at the upper chest" in prompt
        # Prop was NOT bound in bound_references during a conflicting close-up -> omit props clause.
        assert "Featured props:" not in prompt

    def test_normal_closeup_without_lower_body_cues_unchanged(self) -> None:
        intent = ResolvedShotIntent(
            shot_id="s003",
            shot_type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
            still_scene=(
                "Lead singer leans slightly forward with steady eye contact and calm focus."
            ),
            characters=[CharacterRenderInfo(id="lead", name="Lead Singer")],
            props=[PropRenderInfo(id="pendant", name="Silver locket", description="round brass")],
        )
        prompt = render_still_prompt(
            intent,
            bound_references=["reference_image", "prop_image"],
        )
        assert "tight head-and-shoulders portrait cropped at the upper chest" not in prompt
        assert "Featured props:" in prompt

    @pytest.mark.parametrize(
        ("scene", "bound_refs", "shot_type", "expect_cue"),
        [
            (
                "Singer faces the lens while commuters stream across the station concourse behind.",
                ["reference_image", "set_image"],
                ShotType.LIPSYNC,
                True,
            ),
            (
                "Performer turns toward the stage edge as the festival audience sways behind.",
                ["reference_image"],
                ShotType.PERFORMANCE,
                True,
            ),
            (
                "Singer stands alone inside a quiet dimly lit studio with brick walls.",
                ["reference_image", "set_image"],
                ShotType.LIPSYNC,
                False,
            ),
            (
                "Commuters cross the rain-slicked avenue under amber streetlamps.",
                ["set_image"],
                ShotType.BROLL,
                False,
            ),
            (
                "Singer faces camera while wedding guests applaud behind.",
                None,
                ShotType.LIPSYNC,
                False,
            ),
        ],
    )
    def test_crowd_anti_cloning_cue_only_with_char_ref_and_crowd(
        self,
        scene: str,
        bound_refs: list[str] | None,
        shot_type: ShotType,
        expect_cue: bool,
    ) -> None:
        intent = ResolvedShotIntent(
            shot_id="s004",
            shot_type=shot_type,
            framing=Framing.MEDIUM_CLOSE,
            still_scene=scene,
            characters=(
                [CharacterRenderInfo(id="lead", name="Lead")] if shot_type.shows_singer else []
            ),
        )
        prompt = render_still_prompt(intent, bound_references=bound_refs)
        cue = "Background figures wear varied everyday attire distinct from the foreground subject."
        assert (cue in prompt) is expect_cue

    def test_runner_suppresses_props_after_single_undersize_closeup_face_framing_failure(
        self, tmp_path: Path
    ) -> None:
        cfg = ProjectConfig(
            title="Prop Suppress Test",
            llm={"enabled": False},
            qc={"vision_enabled": False},
        )
        project = _init_project(tmp_path, cfg)
        shot_cu = _shot(
            shot_id="s010",
            shot_type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
            props=["cello"],
        )
        shot_cu.still.attempts.append(
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="test",
                qc=QCReport(
                    passed=False,
                    score=0.45,
                    checks=[
                        CheckResult(
                            name="face_framing",
                            status=CheckStatus.FAILED,
                            hard=True,
                            detail="face is 14% of frame height; close_up needs at least 30%",
                        )
                    ],
                ),
            )
        )
        shot_med = _shot(
            shot_id="s011",
            shot_type=ShotType.LIPSYNC,
            framing=Framing.MEDIUM_CLOSE,
            props=["cello"],
        )
        shot_med.still.attempts.append(shot_cu.still.attempts[0].model_copy(deep=True))
        shot_oversize = _shot(
            shot_id="s012",
            shot_type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
            props=["cello"],
        )
        shot_oversize.still.attempts.append(
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=2,
                prompt="test",
                qc=QCReport(
                    passed=False,
                    score=0.45,
                    checks=[
                        CheckResult(
                            name="face_framing",
                            status=CheckStatus.FAILED,
                            hard=True,
                            detail="face is 82% of frame height; close_up allows at most 75%",
                        )
                    ],
                ),
            )
        )
        manifest = Manifest(
            title="Prop Suppress Test",
            duration=10.0,
            fps=24,
            visual_bible=VisualBible(
                props=[PropDesign(id="cello", name="Acoustic cello", description="maple body")]
            ),
            shots=[shot_cu, shot_med, shot_oversize],
        )
        runner = ShotRunner(
            project,
            manifest,
            comfy=object(),  # type: ignore[arg-type]
            gates=_stub_gates(cfg),
            policy=RetryPolicy(cfg.retry, cfg.seed, None),
            templates={},
            budget=RunBudget(10),
        )
        assert runner._suppressed_prop_ids_from_prior_failures(shot_cu) == {"cello"}
        assert runner._suppressed_prop_ids_from_prior_failures(shot_med) == set()
        assert runner._suppressed_prop_ids_from_prior_failures(shot_oversize) == set()


class TestEmptyLyricLipsyncDowngrade:
    """Empty-lyric shots with only edge-tail aligned overlap must downgrade to performance."""

    def test_brief_edge_tail_overlap_with_empty_lyrics_downgrades_to_performance(self) -> None:
        analysis = Analysis(
            duration=12.0,
            tempo_bpm=120.0,
            beats=[0.5 * k for k in range(24)],
            bars=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
            bar_intensity=[0.6] * 6,
            # Vocal stem bleed covers the whole 4..8s span.
            vocal_windows=[TimeSpan(start=0.0, end=12.0)],
            lyric_lines=[
                LyricLine(
                    text="First verse line",
                    start=0.2,
                    end=4.3,  # spills just 0.3s into the 4.0-6.0s shot
                    timing_source="aligned",
                    section="Verse 1",
                ),
                LyricLine(
                    text="Second verse line",
                    start=8.2,
                    end=11.8,
                    timing_source="aligned",
                    section="Verse 1",
                ),
            ],
        )
        video = VideoConfig(
            cut_mode="bars",
            dynamic_pacing=False,
            min_clip_seconds=1.5,
            max_clip_seconds=2.5,
            prefer_vocal_onset=False,
            lipsync_min_vocal_fraction=0.35,
        )
        segs = segment(analysis, video)
        gap_seg = next(s for s in segs if abs(s.start - 4.0) < 0.2 and abs(s.end - 6.0) < 0.2)
        assert gap_seg.lyrics == ""
        assert gap_seg.type is ShotType.PERFORMANCE

    def test_sustained_multi_shot_aligned_line_preserves_lipsync(self) -> None:
        analysis = Analysis(
            duration=8.0,
            tempo_bpm=120.0,
            beats=[0.5 * k for k in range(16)],
            bars=[0.0, 2.0, 4.0, 6.0],
            bar_intensity=[0.7] * 4,
            vocal_windows=[TimeSpan(start=0.0, end=8.0)],
            lyric_lines=[
                # Single sustained 5.6s line spanning 0.2..5.8 (midpoint 3.0 -> lands in 2-4s shot;
                # still covers 1.8s = 90% of the 4-6s shot!).
                LyricLine(
                    text="Long held chorus note across two shots",
                    start=0.2,
                    end=5.8,
                    timing_source="aligned",
                    section="Chorus",
                ),
            ],
        )
        video = VideoConfig(
            cut_mode="bars",
            dynamic_pacing=False,
            min_clip_seconds=1.5,
            max_clip_seconds=2.5,
            prefer_vocal_onset=False,
            lipsync_min_vocal_fraction=0.35,
        )
        segs = segment(analysis, video)
        tail_seg = next(s for s in segs if abs(s.start - 4.0) < 0.2 and abs(s.end - 6.0) < 0.2)
        assert tail_seg.lyrics == ""
        assert tail_seg.type is ShotType.LIPSYNC


class TestPreflightStopwordHygieneAndRegexSafety:
    """Preflight ignores generic crowd/body/motion nouns while flagging real hero objects."""

    def test_ignores_generic_body_crowd_motion_nouns_flags_real_hero_prop(self) -> None:
        manifest = Manifest(
            title="Coverage Hygiene Test",
            duration=10.0,
            fps=24,
            character=Character(name="Lead", appearance="short curly hair"),
            visual_bible=VisualBible(
                settings=[SetDesign(name="Station Plaza", plate="assets/plaza.png")]
            ),
            shots=[
                Shot(
                    id="s001",
                    index=1,
                    start=0.0,
                    end=3.0,
                    audio_slice=AudioSlice(
                        path="slices/s001.wav", start=0.0, end=3.0, head_handle=0.0
                    ),
                    num_frames=73,
                    section="Verse 1",
                    type=ShotType.PERFORMANCE,
                    setting="Station Plaza",
                    still_prompt=(
                        "Lead holds a brass lantern by his hip as a column of commuters and "
                        "bystanders watch the steady march."
                    ),
                    spec=ShotSpec(focal_objects=["brass lantern"]),
                ),
                Shot(
                    id="s002",
                    index=2,
                    start=3.0,
                    end=6.0,
                    audio_slice=AudioSlice(
                        path="slices/s002.wav", start=3.0, end=6.0, head_handle=0.0
                    ),
                    num_frames=73,
                    section="Chorus",
                    type=ShotType.PERFORMANCE,
                    setting="Station Plaza",
                    still_prompt=(
                        "Lead raises a brass lantern near his hip while a column of pedestrians "
                        "and marchers join the march."
                    ),
                    spec=ShotSpec(focal_objects=["brass lantern"]),
                ),
                Shot(
                    id="s003",
                    index=3,
                    start=6.0,
                    end=9.0,
                    audio_slice=AudioSlice(
                        path="slices/s003.wav", start=6.0, end=9.0, head_handle=0.0
                    ),
                    num_frames=73,
                    section="Verse 2",
                    type=ShotType.PERFORMANCE,
                    setting="Station Plaza",
                    still_prompt=(
                        "Lead carries a brass lantern at his hip past a column of onlookers and "
                        "neighbors along the march."
                    ),
                    spec=ShotSpec(focal_objects=["brass lantern"]),
                ),
            ],
        )
        findings = lint_reference_coverage(manifest)
        flagged_nouns = {f.noun.lower() for f in findings if not f.declared}
        for noise in ("hip", "column", "march", "marcher", "commuter", "bystander", "onlooker"):
            assert noise not in flagged_nouns
        assert any("lantern" in k for k in flagged_nouns)

    def test_renderer_regexes_linear_time_under_adversarial_input(self) -> None:
        def _payload(n: int) -> str:
            return "standing " + ("by the " * n) + "column of " + ("very distant " * n) + "people"

        def _best_cpu_ms(n: int) -> float:
            text = _payload(n)
            best = float("inf")
            for _ in range(2):
                t0 = time.process_time()
                _CLOSEUP_LOWER_BODY_STAGING_RE.search(text)
                _BACKGROUND_CROWD_RE.search(text)
                best = min(best, (time.process_time() - t0) * 1000.0)
            return best

        # Warm up regex paths and measure process CPU time (not wall-clock perf_counter)
        # so sibling pytest-xdist workers on loaded CI runners do not cause scheduling flakes.
        _best_cpu_ms(500)
        small_ms = _best_cpu_ms(1000)
        large_ms = _best_cpu_ms(4000)
        assert large_ms < 250.0, f"adversarial regex CPU time exceeded ceiling: {large_ms:.2f}ms"
        growth = large_ms / max(small_ms, 0.5)
        assert growth < 8.0, (
            f"renderer regexes look superlinear over 4x input: "
            f"n=1000 {small_ms:.2f}ms -> n=4000 {large_ms:.2f}ms ({growth:.1f}x)"
        )
