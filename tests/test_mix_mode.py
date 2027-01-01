# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for Long-Form Mix Mode analysis, planning, API/CLI branching, and stills-only runs."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml
from typer.testing import CliRunner

from mvdirector import api
from mvdirector.cli import app
from mvdirector.comfy.client import ComfyClient
from mvdirector.config import ProjectConfig, VideoConfig, load_config
from mvdirector.errors import ConfigError, MVDError
from mvdirector.models import AssetKind, AssetStatus, ProjectMode, ShotType
from mvdirector.planning import prompts
from mvdirector.planning.mix_planner import build_mix_manifest, quantize_loop_clip_seconds
from mvdirector.project import Project
from mvdirector.review import policy as review_policy
from tests.conftest import SR, FakeComfy, click_track, write_workflows


class _FakeProvider:
    def __init__(self, fake: FakeComfy) -> None:
        self.fake = fake

    @contextmanager
    def lease(self, project: Project):
        yield ComfyClient(
            project.config.comfy, transport=self.fake.transport(), sleep=lambda _: None
        )


class _ScriptedMixLLM:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.prompts: list[str] = []

    def complete_json(self, *, system: str, content, schema):  # noqa: ANN001
        self.calls.append(system)
        self.prompts.append(
            " ".join(
                block["text"] if isinstance(block, dict) and "text" in block else str(block)
                for block in content
            )
        )
        return schema.model_validate(
            {
                "style": "Anamorphic 35mm atmospheric architectural cinema",
                "negative_prompt": "people, faces, text",
                "chapters": [
                    {
                        "id": "ch01",
                        "environment": "Flooded obsidian monolith hall",
                        "palette": "deep cyan and silver",
                        "lighting": "cool overhead shafts",
                        "motion_style": "Slow steady forward drift over ripples",
                        "clip_prompts": [
                            "Wide archway over dark mirror water",
                            "Medium reflection of cyan light shafts on wet stone",
                        ],
                    },
                    {
                        "id": "ch02",
                        "environment": "Sun-drenched desert mirror canyon",
                        "palette": "burnt amber and copper",
                        "lighting": "warm low-angle sunset",
                        "motion_style": "Brisk light sweep across sandstone",
                        "clip_prompts": [
                            "Wide red sandstone canyon with rotating brass ring",
                            "Medium copper light caustics across desert rock",
                        ],
                    },
                ],
            }
        )


def _make_mix_project(
    tmp_path: Path,
    *,
    visual_source: str = "clips",
    with_tracklist: bool = True,
) -> Project:
    root = tmp_path / "mix_proj"
    (root / "inputs").mkdir(parents=True)
    # Chapter 1 (0..16s): quieter 100 BPM; Chapter 2 (16..32s): louder 140 BPM. NO vocals or lyrics!
    part1 = 0.35 * click_track(seconds=16.0, bpm=100.0)
    part2 = 1.00 * click_track(seconds=16.0, bpm=140.0)
    sf.write(root / "inputs" / "mix.wav", np.concatenate([part1, part2]), SR)

    tracklist_rel: str | None = None
    if with_tracklist:
        tracklist_rel = "inputs/tracklist.json"
        (root / tracklist_rel).write_text(
            json.dumps(
                {
                    "title": "Warehouse Set",
                    "source": "weaveshift",
                    "tracks": [
                        {
                            "start": "00:00",
                            "title": "Deep Opening",
                            "artist": "Klang",
                            "mood_tags": ["deep", "misty"],
                            "lyrics": "Drifting through obsidian water under silver skylights",
                        },
                        {
                            "start": "00:16",
                            "title": "Peak Igniter",
                            "artist": "Nova",
                            "bpm": 174.0,  # Explicit DnB BPM must not be octave-folded
                            "mood_tags": ["kinetic", "industrial"],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

    # Mix mode only needs t2i (and i2v when visual_source == 'clips') — omit still & lipsync!
    wf_names = {"t2i": ".png"} if visual_source == "stills" else {"t2i": ".png", "i2v": ".mp4"}
    write_workflows(root / "workflows", wf_names)

    cfg = ProjectConfig(title="Warehouse Mix", mode=ProjectMode.MIX)
    cfg.inputs.tracklist = tracklist_rel
    cfg.llm.enabled = False
    cfg.qc.vision_enabled = False
    cfg.qc.on_missing_dependency = "skip"
    cfg.mix.visual_source = visual_source  # type: ignore[assignment]
    cfg.mix.clips_per_segment = 2
    cfg.mix.clip_seconds = 5.0
    cfg.mix.xfade_seconds = 1.0
    cfg.mix.default_segment_seconds = 30.0
    cfg.comfy.base_url = "http://comfy.test"
    cfg.comfy.poll_interval = 0.0
    cfg.comfy.workflows = {name: f"{name}.bindings.json" for name in wf_names}
    (root / "project.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    return Project.open(root)


def test_mix_analysis_runs_without_vocals_or_lyrics_and_preserves_per_chapter_bpm(
    tmp_path: Path,
) -> None:
    project = _make_mix_project(tmp_path, with_tracklist=True)
    _, analysis = api.analyze(project)

    assert len(analysis.chapters) == 2
    ch1, ch2 = analysis.chapters
    assert ch1.id == "ch01" and ch1.start == 0.0 and ch1.end == 16.0
    assert ch2.id == "ch02" and ch2.start == 16.0 and ch2.end == 32.0
    # Chapter 1 detected ~100 BPM; Chapter 2 preserved explicit 174 BPM without octave folding.
    assert 92.0 <= ch1.bpm <= 108.0
    assert ch2.bpm == 174.0
    assert ch2.energy > ch1.energy
    assert ch1.start <= ch1.downbeat_offset < ch1.end
    assert ch2.start <= ch2.downbeat_offset < ch2.end


def test_quantize_loop_clip_seconds_snaps_to_bar_multiples() -> None:
    # At 120 BPM (4/4), 1 bar = 2.0s. With xfade=1.0s and target=5.2s, 2 bars + 1s = 5.0s.
    dur = quantize_loop_clip_seconds(
        bpm=120.0,
        beats_per_bar=4,
        target_clip_seconds=5.2,
        xfade_seconds=1.0,
        max_clip_seconds=8.0,
    )
    assert dur == 5.0


def test_mix_planner_sanitizes_truncates_and_skips_blank_chapter_lyrics() -> None:
    from mvdirector.planning.mix_planner import _format_lyric_excerpt

    # Blank / whitespace / control-only lyrics must produce empty excerpt (omitted from prompt).
    assert _format_lyric_excerpt(None) == ""
    assert _format_lyric_excerpt("   \n\t\x00\x1b  ") == ""

    # Leading whitespace and control chars are stripped BEFORE truncation.
    padded = "\n\t\x00" + (" " * 300) + "Silver tide\nunder\tglass"
    assert _format_lyric_excerpt(padded) == "Silver tide under glass"

    # Oversized 50 KB lyrics are bounded cleanly to <= 283 chars with ellipsis.
    huge = "neon rain " * 5000
    out = _format_lyric_excerpt(huge)
    assert out.endswith("...")
    assert len(out) <= 283

    # Multilingual / non-Latin lyrics are preserved intact.
    cjk = "夜空の星が静かに落ちる"
    assert _format_lyric_excerpt(cjk) == cjk


def test_mix_planner_llm_and_compose_still_prompt_apply_distinct_chapter_palettes(
    tmp_path: Path,
) -> None:
    project = _make_mix_project(tmp_path)
    _, analysis = api.analyze(project)
    llm = _ScriptedMixLLM()
    manifest = build_mix_manifest(project.config, analysis, "Dark architectural techno", llm)  # type: ignore[arg-type]

    assert len(llm.calls) == 1  # Batched into a single LLM request
    assert (
        "lyrics_excerpt='Drifting through obsidian water under silver skylights'" in llm.prompts[0]
    )
    assert manifest.mode is ProjectMode.MIX
    assert len(manifest.chapters) == 2
    assert len(manifest.shots) == 4  # 2 chapters x 2 loop units
    assert all(s.type is ShotType.BROLL for s in manifest.shots)
    assert manifest.characters == {}

    prompt_ch1 = prompts.compose_still_prompt(manifest, manifest.shot("ch01_c01"))
    prompt_ch2 = prompts.compose_still_prompt(manifest, manifest.shot("ch02_c01"))
    assert "deep cyan and silver" in prompt_ch1
    assert "burnt amber and copper" in prompt_ch2
    assert manifest.shots_for_chapters(["ch02"]) == ["ch02_c01", "ch02_c02"]


def test_validate_and_generate_chapter_filtering_without_preflight_references(
    tmp_path: Path, sample_png: bytes, sample_mp4: bytes
) -> None:
    project = _make_mix_project(tmp_path, visual_source="clips")
    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    provider = _FakeProvider(fake)

    # Validation succeeds even though 'still' and 'lipsync' workflows do not exist!
    checks = api.validate_project(project, comfy_provider=provider)
    assert all(c.ok for c in checks), [c for c in checks if not c.ok]

    api.analyze(project)
    api.plan(project)

    # Generate ONLY chapter ch02 (2 stills + 2 videos = 4 ComfyUI jobs). No reference sheets needed!
    res = api.generate(
        project,
        [AssetKind.STILL, AssetKind.VIDEO],
        chapters=["ch02"],
        comfy_provider=provider,
    )
    assert len(fake.queued) == 4
    assert res.manifest.shot("ch01_c01").still.status is AssetStatus.PENDING
    assert res.manifest.shot("ch02_c01").video.status is AssetStatus.PASSED
    assert res.manifest.shot("ch02_c02").video.status is AssetStatus.PASSED

    with pytest.raises(MVDError, match="No chapter"):
        api.generate(project, [AssetKind.STILL], chapters=["ch99"], comfy_provider=provider)


def test_stills_only_visual_source_skips_video_diffusion_and_marks_ready(
    tmp_path: Path, sample_png: bytes
) -> None:
    project = _make_mix_project(tmp_path, visual_source="stills")
    project.config.review.mode = api.ReviewMode.STRICT
    fake = FakeComfy(png=sample_png)
    provider = _FakeProvider(fake)

    checks = api.validate_project(project, comfy_provider=provider)
    assert all(c.ok for c in checks)

    api.analyze(project)
    api.plan(project)

    # Passing [STILL, VIDEO] (what `mvd run` sends) automatically runs ONLY stills!
    res = api.generate(
        project,
        [AssetKind.STILL, AssetKind.VIDEO],
        comfy_provider=provider,
    )
    assert len(fake.queued) == 4  # 4 stills, 0 videos
    assert all(s.still.status is AssetStatus.PASSED for s in res.manifest.shots)
    assert all(s.video.status is AssetStatus.PENDING for s in res.manifest.shots)
    assert all(review_policy.is_ready(s, stills_only=True) for s in res.manifest.shots)

    # Explicitly asking for videos in stills-only mode raises a clear error.
    with pytest.raises(MVDError, match="visual_source is 'stills'"):
        api.generate(project, [AssetKind.VIDEO], comfy_provider=provider)


def test_cli_init_analyze_plan_and_status_in_mix_mode(tmp_path: Path) -> None:
    runner = CliRunner()
    proj_dir = tmp_path / "cli_mix"

    res_init = runner.invoke(app, ["init", str(proj_dir), "--mode", "mix"])
    assert res_init.exit_code == 0, res_init.output
    cfg = load_config(proj_dir / "project.yaml")
    assert cfg.mode is ProjectMode.MIX
    assert (proj_dir / "inputs" / "tracklist.json").is_file()

    # Replace starter tracklist timestamps to fit a 20s synthetic audio file.
    sf.write(proj_dir / "inputs" / "mix.wav", click_track(seconds=20.0, bpm=124.0), SR)
    (proj_dir / "inputs" / "tracklist.json").write_text(
        json.dumps(
            {
                "tracks": [
                    {"start": "00:00", "title": "Opening", "bpm": 124},
                    {"start": "00:10", "title": "Closing", "bpm": 126},
                ]
            }
        ),
        encoding="utf-8",
    )
    # Switch off LLM so CLI plan runs deterministically offline.
    cfg_raw = yaml.safe_load((proj_dir / "project.yaml").read_text())
    cfg_raw["llm"]["enabled"] = False
    (proj_dir / "project.yaml").write_text(yaml.safe_dump(cfg_raw))

    res_an = runner.invoke(app, ["analyze", "-p", str(proj_dir)])
    assert res_an.exit_code == 0, res_an.output
    assert "2 chapters" in res_an.output

    res_plan = runner.invoke(app, ["plan", "-p", str(proj_dir)])
    assert res_plan.exit_code == 0, res_plan.output
    assert "2 chapters, 6 loop units" in res_plan.output

    res_status = runner.invoke(app, ["status", "-p", str(proj_dir)])
    assert res_status.exit_code == 0, res_status.output
    assert "Mode: mix   Chapters: 2   Cached segments: 0/2" in res_status.output


def test_standard_mode_rejects_mix_only_flags(project: Project, tmp_path: Path) -> None:
    cue = tmp_path / "tracks.txt"
    cue.write_text("00:00 Track A\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mix mode"):
        api.analyze(project, tracklist=cue)


def test_mix_security_rejects_escaping_tracklist_and_unsafe_chapter_ids(tmp_path: Path) -> None:
    from pydantic import ValidationError

    from mvdirector.models import MixChapter

    project = _make_mix_project(tmp_path)
    project.config.inputs.tracklist = "../../outside.json"
    with pytest.raises(ConfigError, match="project folder"):
        api.analyze(project)

    for bad_id in ("../escape", "ch/01", "-flag", ""):
        with pytest.raises(ValidationError):
            MixChapter(id=bad_id, index=0, start=0.0, end=10.0, title="Bad", bpm=120.0)
        with pytest.raises(ConfigError, match="chapter id"):
            project.segment_video_path(bad_id)


def test_project_relative_tracklist_override_and_empty_approve_guard(tmp_path: Path) -> None:
    project = _make_mix_project(tmp_path)
    # Write a secondary tracklist inside the project and pass it as a project-relative Path
    # while cwd is outside the project root.
    alt_rel = Path("inputs/alt_tracks.txt")
    project.write_text(alt_rel, "00:00 Alt Opening\n00:12 Alt Closing\n")

    _, analysis = api.analyze(project, tracklist=alt_rel)
    assert [c.title for c in analysis.chapters] == ["Alt Opening", "Alt Closing"]

    _, manifest = api.plan(project, overwrite=True, tracklist=alt_rel)
    assert [c.title for c in manifest.chapters] == ["Alt Opening", "Alt Closing"]

    # Calling api.approve with neither shot_ids nor chapters raises MVDError.
    with pytest.raises(MVDError, match="shot id or --chapter"):
        api.approve(project)


def test_mix_motion_prompt_omits_no_subtitles_and_cinematic_default(tmp_path: Path) -> None:
    project = _make_mix_project(tmp_path)
    api.analyze(project)
    _, manifest = api.plan(project, overwrite=True)

    assert "cinematic" not in manifest.visual_bible.style.lower()
    shot = manifest.shots[0]
    motion = prompts.compose_motion_prompt(
        manifest, shot, video_config=VideoConfig(motion_no_subtitles=True)
    )
    assert "No subtitles" not in motion
    assert "no text" not in motion.lower()
    assert "cinematic" not in motion.lower()


def test_mix_theme_request_defaults_to_non_cinematic_brief_and_text_free_rules(
    tmp_path: Path,
) -> None:
    project = _make_mix_project(tmp_path)
    _, analysis = api.analyze(project)
    llm = _ScriptedMixLLM()
    build_mix_manifest(project.config, analysis, "  \n ", llm)  # type: ignore[arg-type]

    assert "GLOBAL STYLE BRIEF:\nAtmospheric ambient visual environments" in llm.prompts[0]
    assert "cinematic" not in llm.prompts[0].lower()
    system = llm.calls[0]
    assert "never hex" in system and "avoid signage" in system
    assert "readable text overlays" in system


def test_mix_fallback_themes_follow_text_free_theme_rules() -> None:
    from mvdirector.planning.mix_planner import _THEME_ARCHETYPES

    # The deterministic fallback (LLM off, or a failed LLM batch) must obey the same rules that
    # MIX_THEMES_SYSTEM gives the LLM: no text-bearing props, movie framing, or hex colors.
    banned = ("signage", "neon sign", "storefront", "book", "screen", "poster", "plaque", "#")
    for archetype in _THEME_ARCHETYPES:
        text = " ".join(archetype).lower()
        assert "cinematic" not in text, archetype
        assert [word for word in banned if word in text] == [], archetype


def test_mix_config_visual_pacing_defaults_and_validation(tmp_path: Path) -> None:
    from pydantic import ValidationError

    from mvdirector.config import MixConfig

    # Schema field default is 'per_track' so pre-existing project.yaml files stay backward
    # compatible, while new projects initialized from templates/project.yaml default to
    # 'visual_acts'.
    cfg = MixConfig()
    assert cfg.visual_pacing == "per_track"
    assert cfg.clip_seconds == 8.0
    assert cfg.clips_per_segment == 3

    init_dir = api.init_project(tmp_path / "new_mix_proj", mode=ProjectMode.MIX)
    template_cfg = load_config(init_dir / "project.yaml")
    assert template_cfg.mix.visual_pacing == "visual_acts"
    assert template_cfg.mix.clip_seconds == 8.0

    for mode in ("visual_acts", "living_scene", "unified_pool", "per_track"):
        assert MixConfig(visual_pacing=mode).visual_pacing == mode  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        MixConfig(visual_pacing="invalid_mode")  # type: ignore[arg-type]


def test_compute_visual_act_groups_partitions_all_mix_lengths_cleanly() -> None:
    from mvdirector.planning.mix_planner import compute_visual_act_groups

    assert compute_visual_act_groups(0) == []
    assert compute_visual_act_groups(-3) == []
    for n in range(1, 6):
        assert compute_visual_act_groups(n) == [[i] for i in range(n)]

    for n in range(6, 25):
        groups = compute_visual_act_groups(n)
        assert len(groups) >= 2
        flattened = [idx for g in groups for idx in g]
        assert flattened == list(range(n))
        assert all(3 <= len(g) <= 5 for g in groups), (n, [len(g) for g in groups])

    # 17-track hour-long mix splits into 4 balanced acts: [4, 4, 4, 5].
    assert [len(g) for g in compute_visual_act_groups(17)] == [4, 4, 4, 5]


def test_mix_planner_visual_pacing_modes_shape_prompts_camera_and_shot_counts() -> None:
    from mvdirector.models import Analysis, AnalyzedChapter, CameraMove
    from mvdirector.planning import prompt_lint

    chapters = [
        AnalyzedChapter(
            id=f"ch{i + 1:02d}",
            index=i,
            start=float(i * 60),
            end=float((i + 1) * 60),
            title=f"Track {i + 1}",
            bpm=118.0 + (i % 4) * 6.0,
            downbeat_offset=float(i * 60),
            energy=0.35 + 0.07 * i,
            genre_tags=["electronic"],
            mood_tags=["driving" if i >= 4 else "atmospheric"],
        )
        for i in range(8)
    ]
    analysis = Analysis(
        duration=480.0,
        tempo_bpm=124.0,
        beats=[],
        bars=[],
        bar_intensity=[],
        vocal_windows=[],
        chapters=chapters,
    )

    class _CaptureLLM:
        def __init__(self, *, return_camera_travel: bool = False) -> None:
            self.prompts: list[str] = []
            self.return_camera_travel = return_camera_travel

        def complete_json(self, *, system: str, content, schema):  # noqa: ANN001
            self.prompts.append(
                " ".join(
                    block["text"] if isinstance(block, dict) and "text" in block else str(block)
                    for block in content
                )
            )
            ch_replies = []
            if self.return_camera_travel:
                for ch in chapters:
                    ch_replies.append(
                        {
                            "id": ch.id,
                            "environment": "Flooded stone vault",
                            "palette": "deep indigo and silver",
                            "lighting": "cool skylight beams",
                            "motion_style": "Slow steady forward drift through the cavern arches",
                            "clip_prompts": ["Wide arch over reflective water"],
                        }
                    )
            else:
                for ch in chapters:
                    if f"id={ch.id}" in self.prompts[-1]:
                        ch_replies.append(
                            {
                                "id": ch.id,
                                "environment": f"Environment for {ch.id}",
                                "palette": "deep cyan and slate",
                                "lighting": "soft volumetric mist",
                                "motion_style": "Gentle atmospheric drift across water",
                                "clip_prompts": [],
                            }
                        )
            return schema.model_validate({"style": "Ambient architecture", "chapters": ch_replies})

    # 1. living_scene: always 1 shot/chapter, STATIC camera, zero prose_axis_trespass lint errors,
    # and LLM camera-travel motion_style is scrubbed cleanly instead of contradicting STATIC.
    cfg_living = ProjectConfig(title="Ambient Hour", mode=ProjectMode.MIX)
    cfg_living.mix.visual_pacing = "living_scene"
    cfg_living.mix.clips_per_segment = 4
    llm_living = _CaptureLLM(return_camera_travel=True)
    m_living = build_mix_manifest(cfg_living, analysis, "Minimal mist", llm_living)  # type: ignore[arg-type]
    assert len(m_living.shots) == 8
    assert all(len(ch.shot_ids) == 1 for ch in m_living.chapters)
    assert all(
        s.spec is not None and s.spec.camera_move is CameraMove.STATIC for s in m_living.shots
    )
    assert all("forward drift" not in s.motion_prompt.lower() for s in m_living.shots)
    assert all(
        "steady locked-off camera." in prompts.compose_motion_prompt(m_living, s).lower()
        for s in m_living.shots
    )
    lint_report = prompt_lint.lint_manifest_prompts(m_living)
    trespass_errors = [
        issue
        for issue in lint_report.issues
        if issue.rule == "prose_axis_trespass" and issue.severity == "error"
    ]
    assert trespass_errors == []
    assert "CLIPS PER CHAPTER: 1" in llm_living.prompts[0]
    assert "PACING DIRECTIVE (LIVING SCENE)" in llm_living.prompts[0]

    # 2. visual_acts: 8 tracks -> 2 acts of 4; offline fallback shares Act palette/lighting
    # while generating distinct still_prompts across chapters in the same Act!
    cfg_acts = ProjectConfig(title="Progressive Set", mode=ProjectMode.MIX)
    cfg_acts.mix.visual_pacing = "visual_acts"
    cfg_acts.mix.clips_per_segment = 3
    m_acts_offline = build_mix_manifest(cfg_acts, analysis, "Evolving horizons", None)
    assert len(m_acts_offline.shots) == 24
    assert len({ch.palette for ch in m_acts_offline.chapters[:4]}) == 1
    assert len({ch.palette for ch in m_acts_offline.chapters[4:]}) == 1
    assert m_acts_offline.chapters[0].palette != m_acts_offline.chapters[4].palette
    act1_prompts = [s.still_prompt for s in m_acts_offline.shots[:12]]
    assert len(set(act1_prompts)) == 12  # All 12 Act 1 offline prompts are distinct!

    # Multi-batch LLM split carries Act labels into prev_notes across batch boundaries.
    cfg_acts.llm.shots_per_request = 3
    llm_acts = _CaptureLLM()
    build_mix_manifest(cfg_acts, analysis, "Evolving horizons", llm_acts)  # type: ignore[arg-type]
    assert len(llm_acts.prompts) == 3
    assert "PACING DIRECTIVE (VISUAL ACTS — 2 ACTS)" in llm_acts.prompts[0]
    assert "act=Act 1/2" in llm_acts.prompts[0]
    assert "(Act 1/2)" in llm_acts.prompts[1]
    assert "act=Act 2/2" in llm_acts.prompts[1]

    # 3. unified_pool: mix-wide cohesion directive, full shot count.
    cfg_pool = ProjectConfig(title="Unified Drift", mode=ProjectMode.MIX)
    cfg_pool.mix.visual_pacing = "unified_pool"
    cfg_pool.mix.clips_per_segment = 3
    llm_pool = _CaptureLLM()
    m_pool = build_mix_manifest(cfg_pool, analysis, "Monochrome prism", llm_pool)  # type: ignore[arg-type]
    assert len(m_pool.shots) == 24
    assert "PACING DIRECTIVE (UNIFIED MIX POOL)" in llm_pool.prompts[0]

    # 4. per_track: isolated chapters with distinct offline archetypes and no act annotations.
    cfg_track = ProjectConfig(title="Isolated Chapters", mode=ProjectMode.MIX)
    cfg_track.mix.visual_pacing = "per_track"
    cfg_track.mix.clips_per_segment = 2
    m_track = build_mix_manifest(cfg_track, analysis, "Varied worlds", None)
    assert len(m_track.shots) == 16
    assert len({ch.palette for ch in m_track.chapters}) == 8


def test_living_scene_api_plan_preserves_clean_grammar_without_lint_mangling(
    tmp_path: Path,
) -> None:
    from mvdirector.planning import prompt_lint

    project = _make_mix_project(tmp_path)
    project.config.mix.visual_pacing = "living_scene"
    project.path("project.yaml").write_text(
        yaml.safe_dump(project.config.model_dump(mode="json")), encoding="utf-8"
    )
    project = Project.open(project.root)
    api.analyze(project)
    _, manifest = api.plan(project, overwrite=True)

    assert len(manifest.shots) == 2
    for shot in manifest.shots:
        assert "locked-off with zero" not in shot.motion_prompt.lower()
        assert "zero camera travel" not in shot.still_prompt.lower()
        assert "steady locked-off camera." in prompts.compose_motion_prompt(manifest, shot).lower()
    report = prompt_lint.lint_manifest_prompts(manifest)
    assert [
        i for i in report.issues if i.rule == "prose_axis_trespass" and i.severity == "error"
    ] == []
