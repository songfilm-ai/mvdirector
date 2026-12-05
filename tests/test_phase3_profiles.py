# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Unit and integration tests for Phase 3 high-value model profile bundles."""

from __future__ import annotations

import json
import math
import wave
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from mvdirector import api
from mvdirector.cli import app as cli_app
from mvdirector.comfy.profiles import LicenseSpec, ProfileMetadata, ResolvedProfile
from mvdirector.comfy.router import ProfileRouter, list_bundled_profiles
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.config import (
    PolicyConfig,
    ProfileEntryConfig,
    ProfileEscalationRule,
    ProjectConfig,
    RetryConfig,
    RoutingConfig,
    RoutingRuleConfig,
)
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetStatus,
    Attempt,
    AudioSlice,
    CheckResult,
    CheckStatus,
    Framing,
    ImageRole,
    Manifest,
    QCReport,
    RetryStrategy,
    Shot,
    ShotType,
    TimeSpan,
    VideoRole,
    VisualBible,
)
from mvdirector.planning.planner import infer_shot_roles
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy, select_escalation_profile

ROOT = Path(__file__).resolve().parent.parent
BUNDLED_WORKFLOWS_DIR = ROOT / "src" / "mvdirector" / "templates" / "workflows"


def _write_tone_wav(path: Path, freq_hz: float, duration_sec: float = 4.0, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / sr
    samples = (0.4 * np.sin(2.0 * math.pi * freq_hz * t) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def _write_png(
    path: Path, size: tuple[int, int] = (128, 128), color: tuple[int, int, int] = (90, 110, 140)
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def _dummy_graph_for_bindings(bindings: WorkflowBindings) -> dict[str, Any]:
    """Synthesize a minimal valid ComfyUI API graph matching every node/field in ``bindings``."""
    graph: dict[str, Any] = {}
    for param, targets in bindings.inputs.items():
        if param in {"image", "end_image", "reference_image", "set_image", "prop_image"}:
            default_cls = "LoadImage"
        elif param in {"audio", "audio_2"}:
            default_cls = "LoadAudio"
        else:
            default_cls = "DummyNode"
        for target in targets:
            node = graph.setdefault(target.node, {"class_type": default_cls, "inputs": {}})
            node["inputs"].setdefault(target.field, "")
    if bindings.output.node is not None:
        graph.setdefault(bindings.output.node, {"class_type": "SaveOutput", "inputs": {}})
    return graph


def _load_bundled_resolved(profile_id: str) -> ResolvedProfile:
    raw = (BUNDLED_WORKFLOWS_DIR / f"{profile_id}.bindings.json").read_text(encoding="utf-8")
    bindings = WorkflowBindings.model_validate_json(raw)
    graph = _dummy_graph_for_bindings(bindings)
    tpl = WorkflowTemplate(profile_id, bindings, graph)
    assert tpl.problems() == []
    return ResolvedProfile(
        profile_id=profile_id,
        template=tpl,
        metadata=tpl.effective_profile(profile_id=profile_id),
    )


def _make_shot(
    shot_id: str = "s001",
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    start: float = 0.0,
    end: float = 4.0,
    section: str | None = None,
    still_prompt: str = "singer in dramatic hall",
    motion_prompt: str = "slow steady push-in",
    image_role: ImageRole | None = None,
    video_role: VideoRole | None = None,
    end_frame_path: str | None = None,
    requires_audio_input: bool = False,
    requires_first_last_frame: bool = False,
    requires_multi_image_ref: bool = False,
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=end,
        type=shot_type,
        framing=framing,
        section=section,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        image_role=image_role,
        video_role=video_role,
        end_frame_path=end_frame_path,
        requires_audio_input=requires_audio_input,
        requires_first_last_frame=requires_first_last_frame,
        requires_multi_image_ref=requires_multi_image_ref,
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        num_frames=97,
    )


# ------------------------------------------------------------------ Bundled Phase 3 Catalog


@pytest.mark.parametrize(
    (
        "profile_id",
        "modality",
        "quantizer",
        "native_fps",
        "prompt_profile",
        "vram_class",
        "cost_tier",
        "license_tier",
        "commercial_safe",
        "blocked_by_default",
    ),
    [
        # Video (6)
        (
            "ltx25_first_last_hero",
            "video",
            "8n+1",
            24,
            "ltx",
            "48gb",
            "hero",
            "community",
            True,
            False,
        ),
        (
            "wan22_cutaway",
            "video",
            "4n+1",
            24,
            "wan",
            "48gb",
            "standard",
            "permissive",
            True,
            False,
        ),
        (
            "wan_dancer_choreo",
            "video",
            "4n+1",
            30,
            "wan",
            "80gb",
            "burst",
            "permissive",
            True,
            False,
        ),
        (
            "wan21_infinitetalk_lipsync",
            "video",
            "4n+1",
            24,
            "wan",
            "48gb",
            "hero",
            "permissive",
            True,
            False,
        ),
        (
            "longcat_avatar_lipsync",
            "video",
            "4n+1",
            24,
            "generic",
            "48gb",
            "hero",
            "permissive",
            True,
            False,
        ),
        (
            "minimax_h3_ref2va",
            "video",
            "17k+5",
            24,
            "h3",
            "48gb",
            "hero",
            "community",
            False,
            True,
        ),
        # Image (4)
        (
            "zimage_draft",
            "image",
            "exact",
            None,
            "zimage",
            "24gb",
            "draft",
            "permissive",
            True,
            False,
        ),
        (
            "anima_illustrated",
            "image",
            "exact",
            None,
            "anima",
            "24gb",
            "standard",
            "non_commercial",
            False,
            False,
        ),
        (
            "moss_image_edit",
            "image",
            "exact",
            None,
            "moss",
            "24gb",
            "standard",
            "gpl",
            False,
            False,
        ),
        (
            "krea2_look",
            "image",
            "exact",
            None,
            "krea",
            "24gb",
            "hero",
            "community",
            False,
            False,
        ),
    ],
)
def test_phase3_bundled_profile_specs_match_tdd(
    profile_id: str,
    modality: str,
    quantizer: str,
    native_fps: int | None,
    prompt_profile: str,
    vram_class: str,
    cost_tier: str,
    license_tier: str,
    commercial_safe: bool,
    blocked_by_default: bool,
) -> None:
    resolved = _load_bundled_resolved(profile_id)
    meta = resolved.metadata
    assert meta.id == profile_id
    assert meta.capabilities is not None
    assert meta.capabilities.modality == modality
    assert meta.temporal.quantizer == quantizer
    assert meta.temporal.native_fps == native_fps
    assert meta.prompt_dialect.prompt_profile == prompt_profile
    assert meta.resources.vram_class == vram_class
    assert meta.resources.cost_tier == cost_tier
    assert meta.license.tier == license_tier
    assert meta.license.commercial_safe is commercial_safe
    assert meta.license.blocked_by_default is blocked_by_default


def test_init_project_scaffolds_all_phase3_profile_bindings(tmp_path: Path) -> None:
    proj_dir = api.init_project(tmp_path / "song")
    wf_dir = proj_dir / "workflows"
    expected = [
        "ltx25_first_last_hero.bindings.json",
        "wan22_cutaway.bindings.json",
        "wan_dancer_choreo.bindings.json",
        "wan21_infinitetalk_lipsync.bindings.json",
        "longcat_avatar_lipsync.bindings.json",
        "minimax_h3_ref2va.bindings.json",
        "zimage_draft.bindings.json",
        "anima_illustrated.bindings.json",
        "moss_image_edit.bindings.json",
        "krea2_look.bindings.json",
    ]
    for filename in expected:
        assert (wf_dir / filename).is_file(), f"Missing scaffolded Phase 3 template: {filename}"


# ------------------------------------------------------------------ Policy & License Gating


def test_list_bundled_profiles_enforces_default_and_commercial_us_policies() -> None:
    default_map = {entry.profile_id: entry for entry in list_bundled_profiles()}
    assert len(default_map) >= 19

    # Even with default permissive CLI policy, MiniMax H3 is blocked by default.
    assert default_map["minimax_h3_ref2va"].allowed is False
    assert default_map["minimax_h3_ref2va"].rejection_reason is not None
    assert "blocked by default" in default_map["minimax_h3_ref2va"].rejection_reason

    # Local/personal non-commercial or GPL profiles remain allowed under permissive CLI defaults.
    assert default_map["anima_illustrated"].allowed is True
    assert default_map["moss_image_edit"].allowed is True
    assert default_map["krea2_look"].allowed is True
    assert default_map["wan_dancer_choreo"].allowed is True

    # Under SongFilm commercial + US policy, non-commercial / GPL / capped / territory-blocked
    # profiles are rejected automatically.
    commercial_us = PolicyConfig(commercial_only=True, territory="US")
    comm_map = {entry.profile_id: entry for entry in list_bundled_profiles(commercial_us)}
    for blocked_id in (
        "minimax_h3_ref2va",
        "anima_illustrated",
        "moss_image_edit",
        "krea2_look",
    ):
        assert comm_map[blocked_id].allowed is False, f"{blocked_id} must be blocked commercially"
        assert comm_map[blocked_id].rejection_reason

    for allowed_id in (
        "ltx25_first_last_hero",
        "wan22_cutaway",
        "wan_dancer_choreo",
        "wan21_infinitetalk_lipsync",
        "longcat_avatar_lipsync",
        "zimage_draft",
    ):
        assert comm_map[allowed_id].allowed is True, f"{allowed_id} should be commercial-safe"

    # Under 48GB VRAM cap, 80GB wan_dancer_choreo is rejected while 48GB/24GB profiles pass.
    vram_48 = PolicyConfig(max_vram_class="48gb")
    vram_map = {entry.profile_id: entry for entry in list_bundled_profiles(vram_48)}
    assert vram_map["wan_dancer_choreo"].allowed is False
    assert vram_map["wan22_cutaway"].allowed is True
    assert vram_map["zimage_draft"].allowed is True


def test_minimax_h3_quantizer_resolution_clamp_and_explicit_authorization() -> None:
    h3 = _load_bundled_resolved("minimax_h3_ref2va")
    cfg = ProjectConfig()

    # 17k + 5 grid clamped to [4.0s, 15.0s] at 24 fps.
    frames_short = h3.quantize_frames(2.0, fallback_video_cfg=cfg.video)
    assert frames_short == 107  # min_duration_sec=4.0 -> 96 frames -> 17*6+5 = 107
    assert (frames_short - 5) % 17 == 0
    frames_long = h3.quantize_frames(30.0, fallback_video_cfg=cfg.video)
    assert (frames_long - 5) % 17 == 0
    assert frames_long == 362  # max_duration_sec=15.0 -> 360 frames -> 17*21+5 = 362

    # Resolution capped to 768x1344 and multiples of 32.
    w, h = h3.resolve_size(1920, 1080, draft=False, fallback_video_cfg=cfg.video)
    assert w % 32 == 0 and h % 32 == 0
    assert min(w, h) <= 768
    assert max(w, h) <= 1344

    # Blocked by default even when routed explicitly.
    shot = _make_shot(shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP)
    router_default = ProfileRouter(
        {
            "minimax_h3_ref2va": h3,
            "wan21_infinitetalk_lipsync": _load_bundled_resolved("wan21_infinitetalk_lipsync"),
        },
        routing=RoutingConfig(
            rules=[
                RoutingRuleConfig(
                    modality="video", shot_types=[ShotType.LIPSYNC], profile="minimax_h3_ref2va"
                ),
                RoutingRuleConfig(
                    modality="video",
                    shot_types=[ShotType.LIPSYNC],
                    profile="wan21_infinitetalk_lipsync",
                ),
            ]
        ),
        policy=PolicyConfig(),
        has_explicit_profiles=True,
    )
    chosen = router_default.resolve(shot, AssetKind.VIDEO)
    assert chosen.profile_id == "wan21_infinitetalk_lipsync"

    # Adding to allowed_profiles alone STILL respects US territory block!
    router_us_allowed = ProfileRouter(
        {"minimax_h3_ref2va": h3},
        policy=PolicyConfig(allowed_profiles=["minimax_h3_ref2va"], territory="US"),
        has_explicit_profiles=True,
    )
    assert router_us_allowed.allows("minimax_h3_ref2va") is False

    # Explicit operator license override after MiniMax approval unlocks routing.
    authorized_meta = h3.metadata.merge_override(
        ProfileMetadata(
            license=LicenseSpec(
                name="MiniMax H3 Written Commercial Authorization",
                tier="community",
                commercial_safe=True,
                blocked_by_default=False,
                blocked_territories=[],
                requires_attribution=True,
            )
        )
    )
    h3_authorized = ResolvedProfile(
        profile_id="minimax_h3_ref2va", template=h3.template, metadata=authorized_meta
    )
    router_authorized = ProfileRouter(
        {"minimax_h3_ref2va": h3_authorized},
        routing=RoutingConfig(
            rules=[
                RoutingRuleConfig(
                    modality="video", shot_types=[ShotType.LIPSYNC], profile="minimax_h3_ref2va"
                )
            ]
        ),
        policy=PolicyConfig(commercial_only=True, territory="US"),
        has_explicit_profiles=True,
    )
    assert router_authorized.resolve(shot, AssetKind.VIDEO).profile_id == "minimax_h3_ref2va"


# ------------------------------------------------------------------ Dance Sequence & Mix Audio


def test_infer_shot_roles_detects_dance_sequence_without_model_names() -> None:
    dance_shot = _make_shot(
        "s010",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        section="Dance Break",
        motion_prompt="Dynamic street dance choreography synchronized to the beat.",
    )
    infer_shot_roles(dance_shot, has_vocals=False)
    assert dance_shot.video_role is VideoRole.DANCE_SEQUENCE
    assert dance_shot.requires_audio_input is False

    # Singing close-up keeps VOCAL_LIPSYNC_CLOSEUP even if lyrics/prompt mention dancing.
    singing_shot = _make_shot(
        "s011",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        motion_prompt="Singing passionately while swaying to the dance rhythm.",
    )
    infer_shot_roles(singing_shot, has_vocals=True)
    assert singing_shot.video_role is VideoRole.VOCAL_LIPSYNC_CLOSEUP


def test_wan_dancer_choreo_uses_mix_audio_30fps_and_80gb_vram_affinity(tmp_path: Path) -> None:
    proj_dir = api.init_project(tmp_path / "dance_proj")
    _write_tone_wav(proj_dir / "inputs" / "mix.wav", freq_hz=440.0, duration_sec=6.0)
    _write_tone_wav(proj_dir / "inputs" / "vocals.wav", freq_hz=880.0, duration_sec=6.0)
    _write_png(proj_dir / "assets" / "stills" / "s001.png")

    dancer_prof = _load_bundled_resolved("wan_dancer_choreo")
    # Write matching dummy API graph for wan_dancer_choreo so load_profile_registry works too.
    (proj_dir / "workflows" / "wan_dancer_choreo.api.json").write_text(
        json.dumps(dancer_prof.template.graph), encoding="utf-8"
    )
    qwen_prof = _load_bundled_resolved("qwen_t2i")
    (proj_dir / "workflows" / "qwen_t2i.api.json").write_text(
        json.dumps(qwen_prof.template.graph), encoding="utf-8"
    )

    cfg = ProjectConfig(
        profiles={
            "wan_dancer_choreo": ProfileEntryConfig(workflow="wan_dancer_choreo.bindings.json"),
        },
        routing=RoutingConfig(
            rules=[
                RoutingRuleConfig(
                    modality="video",
                    roles=["dance_sequence"],
                    profile="wan_dancer_choreo",
                )
            ]
        ),
    )
    project = Project(proj_dir, cfg)
    shot = _make_shot(
        "s001",
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        start=0.0,
        end=3.0,
        section="Dance Break",
        video_role=VideoRole.DANCE_SEQUENCE,
    )
    shot.audio_slice.mute_spans = [TimeSpan(start=0.5, end=2.0)]
    shot.still.status = AssetStatus.PASSED
    shot.still.selected_attempt = 1
    shot.still.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="still",
            path="assets/stills/s001.png",
        )
    ]
    manifest = Manifest(
        title="Dance Test",
        duration=6.0,
        fps=24,
        visual_bible=VisualBible(style="cinematic", palette="neon", lighting="stage"),
        shots=[shot],
    )

    leases: list[tuple[str, str]] = []
    submitted_graphs: list[dict[str, Any]] = []

    class _FakeClient:
        def upload(self, path: Path) -> str:
            return path.name

        def free_memory(self) -> None:
            pass

    class _AffinityProvider:
        def lease(self, proj: Project) -> AbstractContextManager[Any]:
            @contextmanager
            def _cm() -> Any:
                yield _FakeClient()

            return _cm()

        def lease_for_profile(
            self, proj: Project, *, profile_id: str, vram_class: str
        ) -> AbstractContextManager[Any]:
            leases.append((profile_id, vram_class))

            @contextmanager
            def _cm() -> Any:
                yield _FakeClient()

            return _cm()

    router = ProfileRouter(
        {"wan_dancer_choreo": dancer_prof, "t2i": qwen_prof},
        routing=cfg.routing,
        policy=cfg.policy,
        video_config=cfg.video,
        has_explicit_profiles=True,
    )
    runner = ShotRunner(
        project=project,
        manifest=manifest,
        comfy=_FakeClient(),  # type: ignore[arg-type]
        # Hermetic gates: this test never scores QC, and the real MediaPipe face backend needs
        # a model download plus libEGL, which headless CI runners do not ship.
        gates=QualityGates(image=None, video=None, face_analyzer=None),  # type: ignore[arg-type]
        policy=RetryPolicy(cfg.retry, cfg.seed, None),
        templates=router.templates,
        budget=RunBudget(10),
        router=router,
        comfy_provider=_AffinityProvider(),  # type: ignore[arg-type]
    )

    # Verify _ensure_audio_slice cuts from mix.wav (not vocals.wav) and skips vocal mute spans.
    audio_slice_path = runner._ensure_audio_slice(shot, profile=dancer_prof)
    stamp = json.loads(audio_slice_path.with_name(f"{audio_slice_path.name}.json").read_text())
    assert stamp["source"] == "mix.wav"
    assert "mute_spans" not in stamp

    # Lip-sync profiles keep audio_source='default' so they still honor lipsync_audio_source='mix'.
    for ls_pid in ("wan21_infinitetalk_lipsync", "longcat_avatar_lipsync", "minimax_h3_ref2va"):
        assert _load_bundled_resolved(ls_pid).capabilities.audio_source == "default"
    assert dancer_prof.capabilities.audio_source == "mix"

    # Verify 80gb VRAM lease and 30 fps 4n+1 quantization.
    client, handle = runner._acquire_shot_client(profile=dancer_prof)
    runner._release_shot_client(client, handle)
    assert leases == [("wan_dancer_choreo", "80gb")]

    def _capture_run_comfy(
        graph: dict[str, Any], output_spec: Any, dest: Path, **kwargs: Any
    ) -> None:
        submitted_graphs.append(graph)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"mp4")

    runner._run_comfy = _capture_run_comfy  # type: ignore[method-assign]
    attempt = Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=42, prompt="dance move")
    runner._generate_video(
        shot,
        attempt,
        proj_dir / "assets" / "videos" / "s001_a1.mp4",
        prop_refs=[],
        profile=dancer_prof,
    )
    assert len(submitted_graphs) == 1
    graph = submitted_graphs[0]
    assert graph["21"]["inputs"]["audio"] == "s001.wav"
    assert graph["50"]["inputs"]["fps"] == 30
    assert graph["40"]["inputs"]["length"] == 93  # 3.0s @ 30fps = 90 -> 4*23 + 1 = 93


# ------------------------------------------------------------------ Multi-Model Routing


def test_phase3_multi_model_routing_and_lipsync_ab_escalation() -> None:
    profiles = {
        pid: _load_bundled_resolved(pid)
        for pid in (
            "zimage_draft",
            "anima_illustrated",
            "moss_image_edit",
            "krea2_look",
            "qwen_t2i",
            "qwen_edit_still",
            "ltx25_first_last_hero",
            "wan22_cutaway",
            "wan_dancer_choreo",
            "wan21_infinitetalk_lipsync",
            "longcat_avatar_lipsync",
            "minimax_h3_ref2va",
        )
    }
    routing = RoutingConfig(
        rules=[
            RoutingRuleConfig(modality="image", draft=True, profile="zimage_draft"),
            RoutingRuleConfig(
                modality="image", roles=["illustrated_keyframe"], profile="anima_illustrated"
            ),
            RoutingRuleConfig(modality="image", roles=["sheet_edit"], profile="moss_image_edit"),
            RoutingRuleConfig(modality="image", roles=["scene_still"], profile="krea2_look"),
            RoutingRuleConfig(modality="image", roles=["scene_still"], profile="qwen_edit_still"),
            RoutingRuleConfig(modality="image", roles=["illustrated_keyframe"], profile="qwen_t2i"),
            RoutingRuleConfig(
                modality="video", roles=["first_last_hero"], profile="ltx25_first_last_hero"
            ),
            RoutingRuleConfig(
                modality="video", roles=["dance_sequence"], profile="wan_dancer_choreo"
            ),
            RoutingRuleConfig(
                modality="video",
                roles=["vocal_lipsync_closeup"],
                profile="longcat_avatar_lipsync",
            ),
            RoutingRuleConfig(
                modality="video",
                roles=["atmospheric_cutaway", "high_energy_cut"],
                profile="wan22_cutaway",
            ),
        ]
    )

    # Personal CLI mode: stylized/non-commercial image models route cleanly.
    personal_router = ProfileRouter(
        profiles, routing=routing, policy=PolicyConfig(), has_explicit_profiles=True
    )
    assert (
        personal_router.resolve(
            _make_shot(image_role=ImageRole.SCENE_STILL), AssetKind.STILL, draft=True
        ).profile_id
        == "zimage_draft"
    )
    assert (
        personal_router.resolve(
            _make_shot(image_role=ImageRole.ILLUSTRATED_KEYFRAME), AssetKind.STILL
        ).profile_id
        == "anima_illustrated"
    )
    assert (
        personal_router.resolve(
            _make_shot(image_role=ImageRole.SHEET_EDIT), AssetKind.STILL
        ).profile_id
        == "moss_image_edit"
    )
    assert (
        personal_router.resolve(
            _make_shot(image_role=ImageRole.SCENE_STILL), AssetKind.STILL
        ).profile_id
        == "krea2_look"
    )

    # Commercial SongFilm mode: non-commercial/GPL/capped image models fall through cleanly.
    commercial_router = ProfileRouter(
        profiles,
        routing=routing,
        policy=PolicyConfig(commercial_only=True, territory="US"),
        has_explicit_profiles=True,
    )
    assert (
        commercial_router.resolve(
            _make_shot(image_role=ImageRole.ILLUSTRATED_KEYFRAME), AssetKind.STILL
        ).profile_id
        == "qwen_t2i"
    )
    assert (
        commercial_router.resolve(
            _make_shot(image_role=ImageRole.SCENE_STILL), AssetKind.STILL
        ).profile_id
        == "qwen_edit_still"
    )

    # Video role routing across LTX-2.5 FLF, Wan 2.2 cutaway, Wan-Dancer, and LongCat lip-sync.
    flf_shot = _make_shot(
        shot_type=ShotType.PERFORMANCE,
        video_role=VideoRole.FIRST_LAST_HERO,
        end_frame_path="assets/stills/end.png",
        requires_first_last_frame=True,
    )
    assert (
        commercial_router.resolve(flf_shot, AssetKind.VIDEO).profile_id == "ltx25_first_last_hero"
    )

    cutaway_shot = _make_shot(shot_type=ShotType.BROLL, video_role=VideoRole.ATMOSPHERIC_CUTAWAY)
    assert commercial_router.resolve(cutaway_shot, AssetKind.VIDEO).profile_id == "wan22_cutaway"

    dance_shot = _make_shot(shot_type=ShotType.PERFORMANCE, video_role=VideoRole.DANCE_SEQUENCE)
    assert commercial_router.resolve(dance_shot, AssetKind.VIDEO).profile_id == "wan_dancer_choreo"

    ls_shot = _make_shot(
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        video_role=VideoRole.VOCAL_LIPSYNC_CLOSEUP,
        requires_audio_input=True,
    )
    assert (
        commercial_router.resolve(ls_shot, AssetKind.VIDEO).profile_id == "longcat_avatar_lipsync"
    )

    # Cross-profile lip-sync A/B escalation: LongCat fails SyncNet -> escalates to InfiniteTalk.
    ls_shot.video.attempts = [
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=10,
            prompt="singing",
            profile_id="longcat_avatar_lipsync",
            path="assets/videos/s001_a1.mp4",
            qc=QCReport(
                passed=False,
                score=0.35,
                checks=[
                    CheckResult(
                        name="lipsync",
                        status=CheckStatus.FAILED,
                        score=0.20,
                        hard=True,
                    )
                ],
            ),
        )
    ]
    retry_cfg = RetryConfig(
        profile_escalations=[
            ProfileEscalationRule(
                from_profile="longcat_avatar_lipsync",
                on_failed_checks=["lipsync", "silence_mouth_closure"],
                to_profiles=["minimax_h3_ref2va", "wan21_infinitetalk_lipsync"],
            )
        ]
    )
    policy = RetryPolicy(retry_cfg, project_seed=1234, llm=None)
    target = select_escalation_profile(
        ls_shot.video,
        retry_cfg.profile_escalations,
        current_profile_id="longcat_avatar_lipsync",
        available_profiles=profiles.keys(),
        policy_allows=commercial_router.allows,
    )
    # Skips blocked minimax_h3_ref2va and escalates directly to wan21_infinitetalk_lipsync!
    assert target == "wan21_infinitetalk_lipsync"
    plan = policy.prepare(ls_shot, AssetKind.VIDEO, available_escalation=target)
    assert plan.strategy is RetryStrategy.ESCALATE_PROFILE
    assert plan.target_profile_id == "wan21_infinitetalk_lipsync"


def test_longcat_defaults_and_ltx25_optional_end_image_rendering() -> None:
    longcat = _load_bundled_resolved("longcat_avatar_lipsync")
    rendered_lc = longcat.template.render(
        {
            "positive_prompt": "close-up singing",
            "image": "still.png",
            "audio": "vocal.wav",
            "seed": 7,
            "num_frames": 97,
        }
    )
    assert rendered_lc["30"]["inputs"]["steps"] == 8
    assert rendered_lc["30"]["inputs"]["audio_cfg"] == 4.0

    ltx25 = _load_bundled_resolved("ltx25_first_last_hero")
    with_end = ltx25.template.render(
        {
            "positive_prompt": "hero push-in",
            "image": "start.png",
            "end_image": "end.png",
            "seed": 9,
            "num_frames": 97,
        }
    )
    assert with_end["21"]["inputs"]["image"] == "end.png"

    without_end = ltx25.template.render(
        {
            "positive_prompt": "hero push-in",
            "image": "start.png",
            "seed": 9,
            "num_frames": 97,
        }
    )
    # Unbound optional end_image and audio loaders are pruned cleanly.
    assert "21" not in without_end
    assert "22" not in without_end


# ------------------------------------------------------------------ CLI `mvd profiles`


def test_cli_profiles_table_json_and_validation() -> None:
    runner = CliRunner()

    res_table = runner.invoke(cli_app, ["profiles"])
    assert res_table.exit_code == 0, res_table.output
    assert "ltx25_first_last_hero" in res_table.output
    assert "wan_dancer_choreo" in res_table.output
    assert "minimax_h3_ref2va" in res_table.output
    assert "blocked" in res_table.output

    res_json = runner.invoke(
        cli_app,
        ["profiles", "--commercial-only", "--territory", "US", "--modality", "image", "--json"],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    by_id = {item["profile_id"]: item for item in payload}
    assert all(item["profile"]["capabilities"]["modality"] == "image" for item in payload)
    assert by_id["zimage_draft"]["allowed"] is True
    assert by_id["anima_illustrated"]["allowed"] is False
    assert by_id["moss_image_edit"]["allowed"] is False
    assert by_id["krea2_look"]["allowed"] is False

    res_bad_mod = runner.invoke(cli_app, ["profiles", "--modality", "audio"])
    assert res_bad_mod.exit_code != 0

    res_bad_terr = runner.invoke(cli_app, ["profiles", "--territory", "USA"])
    assert res_bad_terr.exit_code != 0
