# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for model-agnostic multi-take coverage planning and beat-locked intercutting."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from mvdirector.assemble import ClipPlan, intercut_plans
from mvdirector.config import VideoConfig
from mvdirector.models import (
    Analysis,
    AudioSlice,
    ContinuityMode,
    Framing,
    Manifest,
    Shot,
    ShotType,
)
from mvdirector.planning.coverage import apply_multi_take_coverage


def _make_shot(
    idx: int,
    start: float,
    end: float,
    *,
    section: str = "Chorus 1",
    setting: str = "Main Stage",
    shot_type: ShotType = ShotType.PERFORMANCE,
    intensity: float = 0.88,
    framing: Framing = Framing.MEDIUM,
    continuity: ContinuityMode = ContinuityMode.CUT,
    end_frame_path: str | None = None,
) -> Shot:
    sid = f"s{idx:03d}"
    dur = end - start
    return Shot(
        id=sid,
        index=idx,
        start=start,
        end=end,
        section=section,
        setting=setting,
        type=shot_type,
        framing=framing,
        continuity=continuity,
        intensity=intensity,
        end_frame_path=end_frame_path,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{sid}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        num_frames=max(1, round(dur * 24)),
        still_prompt=f"Frame {sid}",
        motion_prompt=f"Motion {sid}",
    )


def test_video_config_multi_take_validation() -> None:
    """VideoConfig rejects boolean numbers and burst_threshold > solo_floor."""
    with pytest.raises(ValidationError):
        VideoConfig(multi_take_max_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VideoConfig(
            multi_take_burst_threshold_seconds=2.5,
            multi_take_solo_floor_seconds=2.0,
        )
    cfg = VideoConfig(
        multi_take_coverage=True,
        multi_take_max_seconds=3.5,
        multi_take_burst_threshold_seconds=1.8,
        multi_take_solo_floor_seconds=2.2,
    )
    assert cfg.multi_take_max_seconds == 3.5


def test_shot_coverage_field_validation_rejects_unsafe_group_and_bad_times() -> None:
    """coverage_group enforces safe identifiers; coverage_cut_times rejects bools/NaN/negatives."""
    base = _make_shot(1, 0.0, 3.0)
    with pytest.raises(ValidationError):
        base.model_copy(update={"coverage_group": "../escape"})
        Shot.model_validate({**base.model_dump(), "coverage_group": "../escape"})
    with pytest.raises(ValidationError):
        Shot.model_validate({**base.model_dump(), "coverage_cut_times": [True]})
    with pytest.raises(ValidationError):
        Shot.model_validate({**base.model_dump(), "coverage_cut_times": [-1.0]})
    with pytest.raises(ValidationError):
        Shot.model_validate({**base.model_dump(), "coverage_cut_times": [float("nan")]})


def test_multi_take_coverage_consolidates_burst_and_preserves_narrative_and_lipsync() -> None:
    """Rapid chorus bursts consolidate into A/B/C takes <= cap; >=2.2s and lipsync stay 1:1."""
    shots = [
        # Shot 1: >= 2.2s narrative verse beat -> must stay 1:1
        _make_shot(1, 0.0, 3.0, section="Verse 1", shot_type=ShotType.BROLL, intensity=0.45),
        # Shot 2: solo hero lip-sync shot -> must stay 1:1 even inside chorus
        _make_shot(2, 3.0, 4.5, section="Chorus 1", shot_type=ShotType.LIPSYNC, intensity=0.90),
        # Shots 3..8: 6 rapid-cut 1.1s chorus shots (6.6s) -> 2 coverage takes <= 3.5s
        _make_shot(3, 4.5, 5.6, section="Chorus 1", intensity=0.90),
        _make_shot(4, 5.6, 6.7, section="Chorus 1", intensity=0.90),
        _make_shot(5, 6.7, 7.8, section="Chorus 1", intensity=0.90),
        _make_shot(6, 7.8, 8.9, section="Chorus 1", intensity=0.90),
        _make_shot(7, 8.9, 10.0, section="Chorus 1", intensity=0.90),
        _make_shot(8, 10.0, 11.1, section="Chorus 1", intensity=0.90),
        # Shot 9: closing finale -> always stays 1:1
        _make_shot(9, 11.1, 14.1, section="Outro", shot_type=ShotType.BROLL, intensity=0.40),
    ]
    cfg = VideoConfig(
        multi_take_coverage=True,
        multi_take_max_seconds=3.5,
        multi_take_burst_threshold_seconds=1.8,
        multi_take_solo_floor_seconds=2.2,
    )
    out = apply_multi_take_coverage(shots, cfg, fps_rate=24)

    # 1 verse + 1 lipsync + 2 coverage takes (6.6s / 3.5s -> 2 takes of 3.3s) + 1 outro = 5 shots!
    assert len(out) == 5
    assert out[0].duration == pytest.approx(3.0)
    assert out[0].coverage_group is None
    assert out[1].type is ShotType.LIPSYNC
    assert out[1].coverage_group is None

    cov_takes = [s for s in out if s.coverage_group is not None]
    assert len(cov_takes) == 2
    assert {s.coverage_group for s in cov_takes} == {"cov_001"}
    assert all(s.duration <= 3.5 + 1e-6 for s in cov_takes)
    assert sum(s.duration for s in cov_takes) == pytest.approx(6.6)
    # Distinct camera angle coverage across A / B takes.
    assert cov_takes[0].framing != cov_takes[1].framing
    # Interior rapid-cut boundaries preserved on the lead take.
    assert len(cov_takes[0].coverage_cut_times) == 5
    # Closing shot intact.
    assert out[-1].start == pytest.approx(11.1)
    assert out[-1].end == pytest.approx(14.1)
    assert out[-1].coverage_group is None


def test_multi_take_coverage_splits_long_burst_to_respect_take_cap() -> None:
    """A 12s rapid burst with a 3.5s take cap splits cleanly so no take exceeds 3.5s."""
    shots = [
        _make_shot(i + 1, i * 1.2, (i + 1) * 1.2, section="Drop", intensity=0.95) for i in range(10)
    ]
    # Add closing shot so all 10 drop shots are eligible.
    shots.append(_make_shot(11, 12.0, 15.0, section="Outro", intensity=0.35))

    cfg = VideoConfig(multi_take_coverage=True, multi_take_max_seconds=3.5)
    out = apply_multi_take_coverage(shots, cfg, fps_rate=24)
    cov_takes = [s for s in out if s.coverage_group is not None]
    assert len(cov_takes) >= 4
    assert all(s.duration <= 3.5 + 1e-6 for s in cov_takes)
    assert sum(s.duration for s in cov_takes) == pytest.approx(12.0)


def test_intercut_plans_expands_coverage_group_onto_exact_cut_times_conserving_frames(
    tmp_path: Path,
) -> None:
    """Assembly intercutting slices A/B coverage takes on cut times without repeating takes."""
    raw_shots = [
        _make_shot(1, 0.0, 3.0, section="Verse 1", shot_type=ShotType.LIPSYNC, intensity=0.5),
        _make_shot(2, 3.0, 4.1, section="Chorus 1", shot_type=ShotType.BROLL, intensity=0.9),
        _make_shot(3, 4.1, 5.2, section="Chorus 1", shot_type=ShotType.BROLL, intensity=0.9),
        _make_shot(4, 5.2, 6.3, section="Chorus 1", shot_type=ShotType.BROLL, intensity=0.9),
        _make_shot(5, 6.3, 7.4, section="Chorus 1", shot_type=ShotType.BROLL, intensity=0.9),
        _make_shot(6, 7.4, 8.5, section="Chorus 1", shot_type=ShotType.BROLL, intensity=0.9),
        _make_shot(7, 8.5, 9.6, section="Chorus 1", shot_type=ShotType.BROLL, intensity=0.9),
        _make_shot(8, 9.6, 12.6, section="Outro", shot_type=ShotType.BROLL, intensity=0.4),
    ]
    cfg = VideoConfig(multi_take_coverage=True, multi_take_max_seconds=3.5)
    cov_shots = apply_multi_take_coverage(raw_shots, cfg, fps_rate=24)
    manifest = Manifest(title="Coverage Assembly Test", duration=12.6, fps=24, shots=cov_shots)

    plans: list[ClipPlan] = []
    for s in cov_shots:
        fake_clip = tmp_path / f"{s.id}.mp4"
        fake_clip.write_bytes(b"")  # < 64 bytes -> manifest-only frame accounting
        plans.append(
            ClipPlan(
                shot_id=s.id,
                frames=round(s.duration * 24),
                source=fake_clip,
                is_video=True,
                head_handle=0.0,
            )
        )

    total_before = sum(p.frames for p in plans)
    # Works even when analysis is None because coverage_cut_times are embedded!
    out_plans = intercut_plans(plans, manifest, analysis=None, anticipation_frames=1, fps_rate=24)
    assert sum(p.frames for p in out_plans) == total_before
    # Verse lip-sync (1) + 6 intercut sub-clips + Outro (1) = 8 output clips.
    assert len(out_plans) == 8
    assert out_plans[0].shot_id == cov_shots[0].id
    assert out_plans[-1].shot_id == cov_shots[-1].id
    # Adjacent intercut slices inside the coverage burst must alternate takes.
    burst_sources = [p.source for p in out_plans[1:-1]]
    assert all(a != b for a, b in zip(burst_sources, burst_sources[1:]))


def test_intercut_plans_separates_distinct_coverage_groups(tmp_path: Path) -> None:
    """Two adjacent coverage groups never bleed sources across group boundaries."""
    s1 = _make_shot(1, 0.0, 3.0, section="Chorus 1").model_copy(
        update={"coverage_group": "cov_001", "coverage_cut_times": [1.2, 2.4, 3.6, 4.8]}
    )
    s2 = _make_shot(2, 3.0, 6.0, section="Chorus 1").model_copy(
        update={"coverage_group": "cov_001"}
    )
    s3 = _make_shot(3, 6.0, 9.0, section="Chorus 1").model_copy(
        update={"coverage_group": "cov_002", "coverage_cut_times": [7.2, 8.4, 9.6, 10.8]}
    )
    s4 = _make_shot(4, 9.0, 12.0, section="Chorus 1").model_copy(
        update={"coverage_group": "cov_002"}
    )
    s5 = _make_shot(5, 12.0, 15.0, section="Outro")
    manifest = Manifest(title="Two Groups", duration=15.0, fps=24, shots=[s1, s2, s3, s4, s5])
    plans = [
        ClipPlan(
            shot_id=s.id,
            frames=72,
            source=tmp_path / f"{s.id}.mp4",
            is_video=True,
            head_handle=0.0,
        )
        for s in manifest.shots
    ]
    analysis = Analysis(
        duration=15.0,
        tempo_bpm=120.0,
        beats=[i * 0.5 for i in range(30)],
        bars=[],
        bar_intensity=[],
        vocal_windows=[],
    )
    out = intercut_plans(plans, manifest, analysis, anticipation_frames=0, fps_rate=24)
    assert sum(p.frames for p in out) == sum(p.frames for p in plans)
    g1_sources = {plans[0].source, plans[1].source}
    g2_sources = {plans[2].source, plans[3].source}
    # First half of clips (covering 144 frames) must come strictly from group 1 sources.
    acc = 0
    for p in out:
        if acc < 144:
            assert p.source in g1_sources
        elif acc < 288:
            assert p.source in g2_sources
        acc += p.frames


def test_multi_take_coverage_protects_continue_chains_flf_anchors_and_solo_floor() -> None:
    """CONTINUE chains, FLF end-frame shots, and >=2.2s shots are never consolidated."""
    shots = [
        _make_shot(1, 0.0, 1.2, section="Chorus 1", intensity=0.9),
        _make_shot(
            2, 1.2, 2.4, section="Chorus 1", intensity=0.9, continuity=ContinuityMode.CONTINUE
        ),
        _make_shot(
            3, 2.4, 3.6, section="Chorus 1", intensity=0.9, end_frame_path="assets/stills/e.png"
        ),
        _make_shot(4, 3.6, 5.8, section="Chorus 1", intensity=0.9),  # == 2.2s solo floor
        _make_shot(5, 5.8, 8.8, section="Outro", intensity=0.4),
    ]
    cfg = VideoConfig(multi_take_coverage=True, multi_take_max_seconds=3.5)
    out = apply_multi_take_coverage(shots, cfg, fps_rate=24)
    assert len(out) == len(shots)
    assert all(s.coverage_group is None for s in out)


def test_profile_temporal_max_coverage_take_sec_hydrates_and_caps_takes(tmp_path: Path) -> None:
    """Model-agnostic TemporalSpec.max_coverage_take_sec hydrates from bindings and caps takes."""
    import json

    from mvdirector.comfy.profiles import TemporalSpec
    from mvdirector.comfy.router import hydrate_workflow_profile_capabilities
    from mvdirector.config import ProjectConfig
    from mvdirector.planning.planner import _resolve_profile_coverage_take_cap

    with pytest.raises(ValidationError):
        TemporalSpec(max_coverage_take_sec=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TemporalSpec(max_coverage_take_sec=0.0)
    with pytest.raises(ValidationError):
        TemporalSpec(max_coverage_take_sec=float("nan"))

    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir(parents=True)
    binding = {
        "workflow": "generic_video.api.json",
        "inputs": {"positive_prompt": [{"node": "1", "field": "text"}]},
        "required": ["positive_prompt"],
        "output": {"node": "2", "extensions": [".mp4"]},
        "profile": {
            "capabilities": {"modality": "video", "inputs": ["single_still"]},
            "temporal": {
                "native_fps": 24,
                "quantizer": "exact",
                "max_duration_sec": 8.0,
                "max_coverage_take_sec": 3.25,
            },
        },
    }
    (wf_dir / "generic_video.bindings.json").write_text(json.dumps(binding), encoding="utf-8")

    cfg = ProjectConfig(
        title="Profile Cap Test",
        video=VideoConfig(multi_take_coverage=True, max_clip_seconds=8.0, handle_seconds=0.25),
    )
    cfg.comfy.workflows["i2v"] = "generic_video.bindings.json"
    hydrated = hydrate_workflow_profile_capabilities(cfg, tmp_path)
    assert _resolve_profile_coverage_take_cap(hydrated) == pytest.approx(3.25)

    # Burst of 6 rapid 1.1s shots (6.6s): under 3.25s profile cap needs 3 takes (2.2s each).
    shots = [
        _make_shot(i + 1, i * 1.1, (i + 1) * 1.1, section="Pre-Chorus", intensity=0.88)
        for i in range(6)
    ]
    shots.append(_make_shot(7, 6.6, 9.6, section="Outro", intensity=0.4))
    out = apply_multi_take_coverage(
        shots,
        hydrated.video,
        fps_rate=24,
        profile_take_cap=_resolve_profile_coverage_take_cap(hydrated),
    )
    cov_takes = [s for s in out if s.coverage_group is not None]
    assert len(cov_takes) == 3
    assert all(s.duration <= 3.25 + 1e-6 for s in cov_takes)
    # Explicit video.multi_take_max_seconds overrides profile_take_cap.
    cfg_override = hydrated.video.model_copy(update={"multi_take_max_seconds": 4.0})
    out_override = apply_multi_take_coverage(
        shots, cfg_override, fps_rate=24, profile_take_cap=3.25
    )
    cov_override = [s for s in out_override if s.coverage_group is not None]
    assert len(cov_override) == 2
    assert all(s.duration <= 4.0 + 1e-6 for s in cov_override)

    # Partial ProfileEntryConfig.temporal (e.g. native_fps set, cap unset) still hydrates cap.
    from mvdirector.config import ProfileEntryConfig

    cfg_partial = ProjectConfig(title="Partial Temporal Hydration")
    cfg_partial.comfy.workflows["i2v"] = "generic_video.bindings.json"
    cfg_partial.profiles["i2v"] = ProfileEntryConfig(
        workflow="generic_video.bindings.json",
        temporal=TemporalSpec(native_fps=16),
    )
    hydrated_partial = hydrate_workflow_profile_capabilities(cfg_partial, tmp_path)
    assert hydrated_partial.profiles["i2v"].temporal is not None
    assert hydrated_partial.profiles["i2v"].temporal.native_fps == 16
    assert _resolve_profile_coverage_take_cap(hydrated_partial) == pytest.approx(3.25)


def test_coverage_take_handles_stay_within_take_cap_on_hard_cuts_and_keep_dissolve_handles() -> (
    None
):
    """Hard-cut coverage takes budget handles inside take_cap; non-cut edges preserve handles."""
    # 7.6s rapid chorus burst (6 shots) with 4.0s take cap -> 2 takes of 3.8s each.
    # With handle_seconds=0.25, audio_slice duration MUST stay <= 4.0s so fixed-floor backends
    # never spill into a higher duration tier.
    shots = [
        _make_shot(1, 0.0, 2.5, section="Verse 1", shot_type=ShotType.LIPSYNC, intensity=0.45),
    ]
    t = 2.5
    for i in range(6):
        dur = 1.25 if i < 4 else 1.30
        shots.append(_make_shot(i + 2, t, round(t + dur, 4), section="Chorus 1", intensity=0.92))
        t = round(t + dur, 4)
    shots.append(_make_shot(8, t, round(t + 3.0, 4), section="Outro", intensity=0.35))

    cfg_cut = VideoConfig(
        multi_take_coverage=True,
        multi_take_max_seconds=4.0,
        handle_seconds=0.25,
        transition="cut",
    )
    out_cut = apply_multi_take_coverage(shots, cfg_cut, fps_rate=24)
    cov_cut = [s for s in out_cut if s.coverage_group is not None]
    assert len(cov_cut) == 2
    for take in cov_cut:
        slice_dur = take.audio_slice.end - take.audio_slice.start
        assert slice_dur <= 4.0 + 1e-3, f"Take {take.id} slice {slice_dur:.3f}s exceeded 4.0s cap"
        assert take.duration <= 4.0 + 1e-6

    # Non-cut transition entering the burst retains full head_handle on the lead take.
    shots_blend = list(shots)
    shots_blend[1] = shots_blend[1].model_copy(update={"transition_in": "blend"})
    out_blend = apply_multi_take_coverage(shots_blend, cfg_cut, fps_rate=24)
    cov_blend = [s for s in out_blend if s.coverage_group is not None]
    assert cov_blend[0].audio_slice.head_handle == pytest.approx(0.25)


def test_asymmetric_long_burst_consolidates_prefix_and_mismatched_settings_still_intercut(
    tmp_path: Path,
) -> None:
    """Long 5-shot burst consolidates prefix; explicit coverage_group ignores setting drift."""
    # 5 shots * 1.6s = 8.0s with cap=2.6s (3*2.6=7.8s < 8.0s, mid=2 < 3).
    # Prefix of 4 shots (6.4s) consolidates into 3 takes (<= 2.6s); 5th shot stays 1:1.
    shots = [
        _make_shot(i + 1, i * 1.6, (i + 1) * 1.6, section="Drop", intensity=0.95) for i in range(5)
    ]
    shots.append(_make_shot(6, 8.0, 11.0, section="Outro", intensity=0.4))
    cfg = VideoConfig(multi_take_coverage=True, multi_take_max_seconds=2.6)
    out = apply_multi_take_coverage(shots, cfg, fps_rate=24)
    cov = [s for s in out if s.coverage_group is not None]
    assert len(cov) == 3
    assert all(s.duration <= 2.6 + 1e-6 for s in cov)
    # 3 consolidated takes + 1 remaining rapid shot + 1 outro = 5 shots (down from 6).
    assert len(out) == 5

    # Explicit coverage_group takes still intercut even if setting strings differ slightly.
    s1 = _make_shot(1, 0.0, 3.0, section="Chorus 1", setting="Rooftop A").model_copy(
        update={"coverage_group": "cov_001", "coverage_cut_times": [1.0, 2.0, 3.0, 4.0, 5.0]}
    )
    s2 = _make_shot(2, 3.0, 6.0, section="Chorus 1", setting="Rooftop B").model_copy(
        update={"coverage_group": "cov_001"}
    )
    s3 = _make_shot(3, 6.0, 9.0, section="Outro", setting="Alley")
    manifest = Manifest(title="Setting Coherence", duration=9.0, fps=24, shots=[s1, s2, s3])
    plans = [
        ClipPlan(
            shot_id=s.id,
            frames=72,
            source=tmp_path / f"{s.id}.mp4",
            is_video=True,
            head_handle=0.0,
        )
        for s in manifest.shots
    ]
    ic = intercut_plans(plans, manifest, analysis=None, anticipation_frames=0, fps_rate=24)
    assert sum(p.frames for p in ic) == sum(p.frames for p in plans)
    assert len(ic) == 7  # 6 intercut sub-clips + 1 outro
    burst_sources = [p.source for p in ic[:-1]]
    assert all(a != b for a, b in zip(burst_sources, burst_sources[1:]))
