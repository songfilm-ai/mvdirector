# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for PlanningConfig.max_broll_share ("Performers always on screen")."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from mvdirector.config import PlanningConfig, ProjectConfig
from mvdirector.models import (
    Analysis,
    AudioSlice,
    Character,
    Framing,
    LyricLine,
    Manifest,
    SetDesign,
    Shot,
    ShotType,
    TimeSpan,
    VideoStyle,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import planner


def _make_shot(
    idx: int,
    *,
    shot_type: ShotType,
    start: float,
    end: float,
    section: str = "Verse 1",
    lyrics: str = "",
    intensity: float = 0.5,
) -> Shot:
    return Shot(
        id=f"s{idx:03d}",
        index=idx - 1,
        start=start,
        end=end,
        type=shot_type,
        section=section,
        lyrics=lyrics,
        intensity=intensity,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/s{idx:03d}.wav", start=start, end=end, head_handle=0.0
        ),
        num_frames=49,
    )


def _sample_analysis() -> Analysis:
    bars = [i * 2.0 for i in range(24)]
    bar_intensity = [0.35] * 4 + [0.55] * 8 + [0.85] * 8 + [0.30] * 4
    return Analysis(
        duration=48.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(96)],
        bars=bars,
        bar_intensity=bar_intensity,
        vocal_windows=[
            TimeSpan(start=8.0, end=24.0),
            TimeSpan(start=24.0, end=40.0),
        ],
        lyric_lines=[
            LyricLine(text="Line one in the room", start=8.0, end=12.0, section="Verse 1"),
            LyricLine(text="Line two moving steady", start=12.0, end=16.0, section="Verse 1"),
            LyricLine(text="Line three building up", start=16.0, end=20.0, section="Verse 1"),
            LyricLine(text="Line four into the hook", start=20.0, end=24.0, section="Verse 1"),
            LyricLine(text="Chorus hook soaring high", start=24.0, end=32.0, section="Chorus"),
            LyricLine(text="Chorus hook repeat strong", start=32.0, end=40.0, section="Chorus"),
        ],
    )


def test_max_broll_share_config_validation() -> None:
    cfg_default = PlanningConfig()
    assert cfg_default.max_broll_share is None

    cfg_zero = PlanningConfig(max_broll_share=0.0)
    assert cfg_zero.max_broll_share == 0.0

    cfg_half = PlanningConfig(max_broll_share=0.5)
    assert cfg_half.max_broll_share == 0.5

    for bad in (True, False, -0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            PlanningConfig(max_broll_share=bad)  # type: ignore[arg-type]

    for bad_lip in (True, False):
        with pytest.raises(ValidationError):
            PlanningConfig(max_lipsync_share=bad_lip)  # type: ignore[arg-type]


def test_thin_lipsync_zero_broll_converts_to_mouth_locked_performance() -> None:
    shots = [
        _make_shot(
            i + 1,
            shot_type=ShotType.LIPSYNC,
            start=i * 4.0,
            end=(i + 1) * 4.0,
            section="Verse 1" if i < 6 else "Chorus",
            lyrics=f"Sung line {i + 1}",
            intensity=0.45 + i * 0.03,
        )
        for i in range(8)
    ]

    planner._thin_lipsync(
        shots,
        max_share=0.45,
        allow_action_performance=False,
        max_broll_share=0.0,
    )

    assert all(s.type is not ShotType.BROLL for s in shots)
    perf_shots = [s for s in shots if s.type is ShotType.PERFORMANCE]
    assert perf_shots, "Expected thinned sung shots to become performance shots"
    assert all(s.lock_mouth for s in perf_shots)


def test_thin_lipsync_respects_nonzero_max_broll_share_cap() -> None:
    shots = [
        _make_shot(
            i + 1,
            shot_type=ShotType.LIPSYNC,
            start=i * 4.0,
            end=(i + 1) * 4.0,
            section="Verse 1" if i < 8 else "Chorus",
            lyrics=f"Sung line {i + 1}",
            intensity=0.35 + i * 0.02,
        )
        for i in range(10)
    ]

    planner._thin_lipsync(
        shots,
        max_share=0.30,
        allow_action_performance=False,
        max_broll_share=0.10,
    )

    total = sum(s.duration for s in shots)
    broll_dur = sum(s.duration for s in shots if s.type is ShotType.BROLL)
    assert broll_dur / total <= 0.10 + 1e-6
    assert any(s.type is ShotType.PERFORMANCE for s in shots)


def test_plan_lipsync_with_zero_broll_produces_zero_cutaways() -> None:
    config = ProjectConfig()
    config.planning.video_style = VideoStyle.LIPSYNC
    config.planning.max_lipsync_share = 0.45
    config.planning.max_broll_share = 0.0

    manifest = planner.build_manifest(
        config,
        _sample_analysis(),
        lyrics_text="[Verse 1]\nLine one in the room\n[Chorus]\nChorus hook soaring high\n",
        style_text="Warm acoustic ensemble performance in one sunlit studio.",
        llm=None,
    )

    assert manifest.shots
    assert all(s.type is not ShotType.BROLL for s in manifest.shots)
    assert any(s.type is ShotType.LIPSYNC for s in manifest.shots)
    assert any(s.type is ShotType.PERFORMANCE for s in manifest.shots)


def test_plan_visual_style_ignores_zero_broll_setting() -> None:
    """Negative boundary: VISUAL style has no performers and must remain 100% b-roll."""
    config = ProjectConfig()
    config.planning.video_style = VideoStyle.VISUAL
    config.planning.max_broll_share = 0.0

    manifest = planner.build_manifest(
        config,
        _sample_analysis(),
        lyrics_text="",
        style_text="Minimalist architectural atmosphere.",
        llm=None,
    )

    assert manifest.shots
    assert all(s.type is ShotType.BROLL for s in manifest.shots)


def test_apply_creative_blocks_broll_and_empty_scene_conversion_when_disallowed() -> None:
    bible = VisualBible(
        style="35mm live-action",
        settings=[SetDesign(name="Studio Room", description="Wood-paneled rehearsal room")],
    )
    cast = {
        "lead": Character(
            name="Avery",
            appearance="Curly dark hair",
            wardrobe=[WardrobeState(id="base", description="Denim jacket")],
        )
    }

    perf_shot = _make_shot(1, shot_type=ShotType.PERFORMANCE, start=0.0, end=4.0)
    broll_creative = planner.ShotCreative(
        id="s001",
        type=ShotType.BROLL,
        setting="Studio Room",
        framing=Framing.WIDE,
        still_prompt="Empty sunlit rehearsal room with silent instruments on stands.",
        motion_prompt="Slow dolly across the empty room.",
    )
    planner._apply_creative(
        perf_shot,
        broll_creative,
        bible,
        allow_broll_conversion=False,
        characters=cast,
    )
    assert perf_shot.type is ShotType.PERFORMANCE

    lip_shot = _make_shot(
        2, shot_type=ShotType.LIPSYNC, start=4.0, end=8.0, lyrics="Singing every word"
    )
    empty_lip_creative = planner.ShotCreative(
        id="s002",
        type=ShotType.LIPSYNC,
        setting="Studio Room",
        framing=Framing.MEDIUM_CLOSE,
        camera_side="left",
        ots_shoulder="right",
        diegetic_text="EXIT",
        still_prompt="Empty unoccupied rehearsal room with nobody in frame.",
        motion_prompt="Gentle camera hold on the empty chairs.",
    )
    planner._apply_creative(
        lip_shot,
        empty_lip_creative,
        bible,
        allow_broll_conversion=False,
        characters=cast,
        has_other_lipsync=True,
    )
    assert lip_shot.type is ShotType.LIPSYNC
    assert "empty" not in lip_shot.still_prompt.lower()
    assert "nobody" not in lip_shot.still_prompt.lower()
    assert not lip_shot.camera_side
    assert not lip_shot.ots_shoulder
    assert lip_shot.spec is None or lip_shot.spec.diegetic_text is None


def test_runner_cutaway_rescue_and_fallback_respect_max_broll_share(tmp_path: Any) -> None:
    from mvdirector.generation.runner import ShotRunner
    from mvdirector.project import Project

    cfg = ProjectConfig()
    cfg.planning.video_style = VideoStyle.LIPSYNC
    cfg.planning.max_broll_share = 0.0
    shots = [
        _make_shot(1, shot_type=ShotType.LIPSYNC, start=0.0, end=4.0, lyrics="Lead vocal hook"),
        _make_shot(2, shot_type=ShotType.PERFORMANCE, start=4.0, end=8.0),
    ]
    manifest = Manifest(
        title="No Cutaway Rescue",
        duration=8.0,
        fps=24,
        character=Character(
            name="Avery",
            appearance="Curly dark hair",
            wardrobe=[WardrobeState(id="base", description="Denim jacket")],
        ),
        visual_bible=VisualBible(settings=[SetDesign(name="Studio", description="Warm room")]),
        shots=shots,
    )
    proj = Project(tmp_path, cfg)
    runner = ShotRunner.__new__(ShotRunner)
    runner._project = proj
    runner._manifest = manifest

    assert runner._can_become_cutaway(shots[0]) is False

    # Fractional cap (0.25 of 8s = 2s) rejects converting a 4s shot to broll
    cfg.planning.max_broll_share = 0.25
    assert runner._can_become_cutaway(shots[0]) is False

    # Default None allows single cutaway
    cfg.planning.max_broll_share = None
    assert runner._can_become_cutaway(shots[0]) is True

    # Sequential _fall_back_from_lipsync on lead-vocal shot under max_broll_share=0.0 MUST fall
    # back to PERFORMANCE (never broll) and set lock_mouth=True so mouth-leak QC stays active.
    import threading

    from mvdirector.generation.runner import RunBudget
    from mvdirector.models import Attempt, CheckResult, CheckStatus, QCReport, RetryStrategy

    cfg.planning.max_broll_share = 0.0
    cfg.retry.lipsync_fallback = True
    cfg.retry.lipsync_fallback_mode = "broll"
    runner._manifest_lock = threading.RLock()
    runner._budget = RunBudget(10)
    runner._templates = {"i2v": object(), "lipsync": object()}  # type: ignore[dict-item]
    runner._router = None
    runner._policy = None  # type: ignore[assignment]
    runner._observer = None
    runner._persist_manifest = lambda _sid=None: None  # type: ignore[method-assign]
    runner._emit = lambda _ev: None  # type: ignore[method-assign]
    # Without an evaluated failed clip in the current pass, fallback is refused.
    assert runner._can_fall_back_from_lipsync(shots[0]) is False
    assert runner._fall_back_from_lipsync(shots[0], shots[0].video) is False
    shots[0].video.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="vocal delivery",
            path="assets/videos/s001_001.mp4",
            qc=QCReport(
                passed=False,
                score=0.25,
                checks=[CheckResult(name="lipsync", status=CheckStatus.FAILED, hard=True)],
            ),
        )
    )
    assert runner._can_fall_back_from_lipsync(shots[0]) is True
    assert runner._fall_back_from_lipsync(shots[0], shots[0].video) is True
    assert shots[0].type is ShotType.PERFORMANCE
    assert shots[0].lock_mouth is True
    assert shots[0].singers == []


def test_regenerate_still_lock_free_uses_shot_scoped_merge_not_full_save(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mvdirector import api as mvd_api
    from mvdirector.models import AssetState, AssetStatus, Attempt, RetryStrategy
    from mvdirector.project import Project

    proj = Project.open(mvd_api.init_project(tmp_path / "proj"))
    proj.config.llm.enabled = False
    proj.config.qc.vision_enabled = False
    still_rel = "assets/stills/s001_a01.png"
    still_file = proj.path(still_rel)
    still_file.parent.mkdir(parents=True, exist_ok=True)
    still_file.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    s1 = _make_shot(1, shot_type=ShotType.LIPSYNC, start=0.0, end=4.0, lyrics="Line one")
    s1.still = AssetState(
        status=AssetStatus.PASSED,
        selected_attempt=1,
        attempts=[
            Attempt(
                number=1,
                strategy=RetryStrategy.INITIAL,
                seed=1,
                prompt="seed",
                path=still_rel,
            )
        ],
    )
    s2 = _make_shot(2, shot_type=ShotType.PERFORMANCE, start=4.0, end=8.0)
    manifest = Manifest(
        title="Parallel Repair Safety",
        duration=8.0,
        fps=24,
        character=Character(name="Avery", appearance="Short hair"),
        visual_bible=VisualBible(settings=[SetDesign(name="Room", description="Room")]),
        shots=[s1, s2],
    )
    proj.save_manifest(manifest)

    save_calls: list[str] = []
    merge_calls: list[list[str]] = []
    orig_save = Project.save_manifest
    orig_merge = Project.merge_shot_updates

    def _spy_save(self: Project, m: Manifest) -> None:
        save_calls.append("save")
        orig_save(self, m)

    def _spy_merge(self: Project, updates: Any, **kwargs: Any) -> Any:
        merge_calls.append(sorted(updates.keys()))
        return orig_merge(self, updates, **kwargs)

    monkeypatch.setattr(Project, "save_manifest", _spy_save)
    monkeypatch.setattr(Project, "merge_shot_updates", _spy_merge)

    class _AbortRunner:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def run(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("stop after prep")

    class _StubGates:
        def check_summary(self) -> tuple[list[str], list[str]]:
            return [], []

        def close(self) -> None:
            pass

    monkeypatch.setattr(mvd_api, "ShotRunner", _AbortRunner)
    monkeypatch.setattr(mvd_api, "build_quality_gates", lambda *a, **kw: _StubGates())
    monkeypatch.setattr(mvd_api, "_resolve_still_repair_template", lambda *a, **kw: None)
    monkeypatch.setattr(mvd_api, "load_templates", lambda *a, **kw: {})
    monkeypatch.setattr(mvd_api.ComfyClient, "ping", lambda self: {})

    with pytest.raises(RuntimeError, match="stop after prep"):
        mvd_api.repair_still(
            proj,
            "s001",
            "brighten rim light",
            skip_preflight=True,
            hold_project_lock=False,
        )

    assert save_calls == [], (
        f"lock-free repair_still must never call full save_manifest: {save_calls}"
    )
    assert ["s001"] in merge_calls

    # R3-H1: Targeted push_paths storage MUST receive staged repair_mask even on lock-free
    # repair and even when overwriting the same deterministic assets/repairs/s001_mask.png path.
    pushed_batches: list[list[str]] = []

    class _TargetedStorage:
        def pull(self) -> None:
            pass

        def push(self) -> None:
            pushed_batches.append(["__FULL_PUSH__"])

        def push_paths(self, paths: list[str]) -> bool:
            pushed_batches.append(list(paths))
            return True

    proj.storage = _TargetedStorage()  # type: ignore[assignment]
    ext_mask = tmp_path / "ext_mask.png"
    ext_mask.write_bytes(still_file.read_bytes())
    with pytest.raises(RuntimeError, match="stop after prep"):
        mvd_api.repair_still(
            proj,
            "s001",
            "brighten rim light",
            mask=ext_mask,
            skip_preflight=True,
            hold_project_lock=False,
        )
    assert any("assets/repairs/s001_mask.png" in batch for batch in pushed_batches), pushed_batches

    # Retry with a fresh external mask overwriting the same deterministic path
    pushed_batches.clear()
    ext_mask2 = tmp_path / "ext_mask_v2.png"
    ext_mask2.write_bytes(still_file.read_bytes())
    with pytest.raises(RuntimeError, match="stop after prep"):
        mvd_api.repair_still(
            proj,
            "s001",
            "brighten rim light",
            mask=ext_mask2,
            skip_preflight=True,
            hold_project_lock=False,
        )
    assert any("assets/repairs/s001_mask.png" in batch for batch in pushed_batches), pushed_batches


def test_direct_shots_passes_performer_presence_directive_when_zero_broll() -> None:
    captured_prompts: list[str] = []

    class _RecordingLLM:
        def complete_json(
            self, system: str, content: object, schema: type, **kwargs: object
        ) -> object:
            del system, kwargs
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        captured_prompts.append(str(block.get("text", "")))
            elif isinstance(content, str):
                captured_prompts.append(content)
            return schema.model_validate({"shots": []})

    config = ProjectConfig()
    config.planning.video_style = VideoStyle.NARRATIVE
    config.planning.max_broll_share = 0.0
    manifest = Manifest(
        title="Sample Track",
        duration=8.0,
        fps=24,
        visual_bible=VisualBible(
            style="Live-action",
            settings=[SetDesign(name="Stage", description="Intimate jazz club")],
        ),
        character=Character(name="Jordan", appearance="Short black hair"),
        shots=[_make_shot(1, shot_type=ShotType.PERFORMANCE, start=0.0, end=4.0)],
    )

    planner._direct_shots(manifest, config, _RecordingLLM())  # type: ignore[arg-type]
    joined = "\n".join(captured_prompts)
    assert "PERFORMER PRESENCE REQUIREMENT" in joined
    assert manifest.shots[0].type is ShotType.PERFORMANCE
