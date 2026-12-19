# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Model-agnostic profile behavior: policy gating, grids, mix-audio routing, and the catalog CLI.

Every profile here is synthetic. Behavior must come only from declared bindings metadata, so
these tests never depend on a particular model family or a bundled vendor template.
"""

from __future__ import annotations

import json
import math
import re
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
from mvdirector.comfy.profiles import (
    ProfileMetadata,
    PromptDialectSpec,
    ResolvedProfile,
)
from mvdirector.comfy.router import ProfileRouter, list_bundled_profiles, use_profile_filter
from mvdirector.comfy.workflow import WorkflowBindings, WorkflowTemplate
from mvdirector.compat.legacy import LEGACY_TEMPLATE_FILES
from mvdirector.config import (
    PolicyConfig,
    ProfileEntryConfig,
    ProjectConfig,
    RoutingConfig,
    RoutingRuleConfig,
)
from mvdirector.errors import ConfigError
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetStatus,
    Attempt,
    AudioSlice,
    Framing,
    Manifest,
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
from mvdirector.retry import RetryPolicy

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "mvdirector"
STARTERS = SRC / "templates" / "workflows"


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


def _dummy_graph(bindings: WorkflowBindings) -> dict[str, Any]:
    graph: dict[str, Any] = {}
    for param, targets in bindings.inputs.items():
        if param in {"image", "reference_image", "set_image", "prop_image"}:
            cls = "LoadImage"
        elif param in {"audio", "audio_2"}:
            cls = "LoadAudio"
        else:
            cls = "DummyNode"
        for target in targets:
            node = graph.setdefault(target.node, {"class_type": cls, "inputs": {}})
            node["inputs"].setdefault(target.field, "")
    if bindings.output.node is not None:
        graph.setdefault(bindings.output.node, {"class_type": "SaveOutput", "inputs": {}})
    return graph


def _profile_from_starter(
    starter: str, profile_id: str, profile: dict[str, Any] | None = None
) -> ResolvedProfile:
    raw = json.loads((STARTERS / f"{starter}.bindings.json").read_text(encoding="utf-8"))
    if profile is not None:
        raw["profile"] = profile
    bindings = WorkflowBindings.model_validate(raw)
    tpl = WorkflowTemplate(profile_id, bindings, _dummy_graph(bindings))
    assert tpl.problems() == []
    return ResolvedProfile(
        profile_id=profile_id, template=tpl, metadata=tpl.effective_profile(profile_id=profile_id)
    )


def _make_shot(
    shot_id: str = "s001",
    *,
    shot_type: ShotType = ShotType.PERFORMANCE,
    framing: Framing = Framing.MEDIUM,
    start: float = 0.0,
    end: float = 4.0,
    section: str | None = None,
    motion_prompt: str = "slow steady push-in",
    video_role: VideoRole | None = None,
) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=end,
        type=shot_type,
        framing=framing,
        section=section,
        still_prompt="singer in dramatic hall",
        motion_prompt=motion_prompt,
        video_role=video_role,
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav", start=start, end=end, head_handle=0.0
        ),
        num_frames=97,
    )


_LIPSYNC_CAPS = {"modality": "video", "inputs": ["single_still", "audio_stem"]}


# ------------------------------------------------------------------ no model names in core code

# Generation-model families that core code must never special-case. LLM providers and QC
# detector backends are pluggable adapters and are deliberately out of scope here. The deprecated
# ``mvdirector.compat`` layer and the legacy starter templates it lists are the only exemptions
# (removed in 2.0).
_GENERATION_MODEL_NAMES = re.compile(
    r"(?i)(?<![a-z])(ltx|wan\d|wan[_ -]|qwen[_-]?image|qwen_edit|qwen_t2i|flux\d|klein|minimax"
    r"|seedance|infinite_?talk|longcat|krea\d?|z-?image|hunyuan|lightx2v|magi2|kling|skyreels"
    r"|multitalk|seedream|nano.?banana)"
)
_EXEMPT_DIRS = ("llm", "qc", "compat")
_LEGACY_STEMS = tuple(n.removesuffix(".bindings.json") for n in LEGACY_TEMPLATE_FILES)


def test_core_code_and_templates_name_no_generation_models() -> None:
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*")):
        if not path.is_file() or path.suffix not in {".py", ".json", ".yaml", ".md"}:
            continue
        rel = path.relative_to(SRC)
        if rel.parts[0] in _EXEMPT_DIRS or path.name in LEGACY_TEMPLATE_FILES:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            # References to the deprecated legacy template files (e.g. the 1.x default
            # comfy.workflows map in the project template) are allowed until 2.0.
            if any(stem in line for stem in _LEGACY_STEMS):
                continue
            if _GENERATION_MODEL_NAMES.search(line):
                offenders.append(f"{rel}:{lineno}: {line.strip()[:120]}")
    assert offenders == [], "Model-specific references in core code:\n" + "\n".join(offenders)


def test_generic_prompt_profile_maps_to_no_cues_and_unknown_names_are_rejected() -> None:
    dialect = PromptDialectSpec.model_validate({"prompt_profile": "generic"})
    assert dialect.still_cue is None and dialect.motion_cue is None
    cfg = ProjectConfig.model_validate({"comfy": {"prompt_profile": "generic"}})
    assert cfg.comfy.still_prompt_cue is None
    with pytest.raises(ValueError):
        PromptDialectSpec.model_validate({"prompt_profile": "any_family"})


# ------------------------------------------------------------------ external profile filter hook


def test_external_profile_filter_hook_and_extensions_metadata() -> None:
    gated = _profile_from_starter(
        "lipsync",
        "gated_lipsync",
        {
            "capabilities": _LIPSYNC_CAPS,
            "extensions": {"restricted": True, "region": "EU"},
        },
    )
    fallback = _profile_from_starter("lipsync", "open_lipsync", {"capabilities": _LIPSYNC_CAPS})
    shot = _make_shot(shot_type=ShotType.LIPSYNC, framing=Framing.CLOSE_UP)
    rules = RoutingConfig(
        rules=[
            RoutingRuleConfig(
                modality="video", shot_types=[ShotType.LIPSYNC], profile="gated_lipsync"
            ),
            RoutingRuleConfig(
                modality="video", shot_types=[ShotType.LIPSYNC], profile="open_lipsync"
            ),
        ]
    )

    def _external_gate(prof: ResolvedProfile) -> str | None:
        if prof.extensions.get("restricted"):
            return "blocked by external caller"
        return None

    # Without an external hook, mvdirector does not gate on extensions metadata.
    open_router = ProfileRouter(
        {"gated_lipsync": gated, "open_lipsync": fallback},
        routing=rules,
        policy=PolicyConfig(),
        has_explicit_profiles=True,
    )
    assert open_router.resolve(shot, AssetKind.VIDEO).profile_id == "gated_lipsync"

    # Explicit profile_filter hook enforces caller rules and falls back cleanly.
    gated_router = ProfileRouter(
        {"gated_lipsync": gated, "open_lipsync": fallback},
        routing=rules,
        policy=PolicyConfig(),
        profile_filter=_external_gate,
        has_explicit_profiles=True,
    )
    assert gated_router.resolve(shot, AssetKind.VIDEO).profile_id == "open_lipsync"

    # Context-scoped use_profile_filter applies to routers without an explicit hook.
    with use_profile_filter(_external_gate):
        assert open_router.allows("gated_lipsync") is False
        assert open_router.resolve(shot, AssetKind.VIDEO).profile_id == "open_lipsync"
    assert open_router.allows("gated_lipsync") is True

    # Merging an extensions override unlocks routing under the external hook.
    authorized = ResolvedProfile(
        profile_id="gated_lipsync",
        template=gated.template,
        metadata=gated.metadata.merge_override(ProfileMetadata(extensions={"restricted": False})),
    )
    assert authorized.extensions == {"restricted": False, "region": "EU"}
    unlocked_router = ProfileRouter(
        {"gated_lipsync": authorized},
        routing=rules,
        policy=PolicyConfig(),
        profile_filter=_external_gate,
        has_explicit_profiles=True,
    )
    assert unlocked_router.resolve(shot, AssetKind.VIDEO).profile_id == "gated_lipsync"


def test_17k_plus_5_grid_duration_clamp_and_resolution_caps() -> None:
    prof = _profile_from_starter(
        "lipsync",
        "long_clip",
        {
            "capabilities": _LIPSYNC_CAPS,
            "temporal": {
                "native_fps": 24,
                "quantizer": "17k+5",
                "min_duration_sec": 4.0,
                "max_duration_sec": 15.0,
            },
            "resolution": {"size_multiple": 32, "max_short_edge": 768, "max_long_edge": 1344},
        },
    )
    cfg = ProjectConfig()
    assert prof.quantize_frames(2.0, fallback_video_cfg=cfg.video) == 107  # 4.0s floor
    assert prof.quantize_frames(30.0, fallback_video_cfg=cfg.video) == 362  # 15.0s ceiling
    w, h = prof.resolve_size(1920, 1080, draft=False, fallback_video_cfg=cfg.video)
    assert w % 32 == 0 and h % 32 == 0
    assert min(w, h) <= 768 and max(w, h) <= 1344


# ------------------------------------------------------------------ dance role & mix audio


def test_infer_shot_roles_detects_dance_sequence() -> None:
    dance = _make_shot(
        "s010",
        section="Dance Break",
        motion_prompt="Dynamic street dance choreography synchronized to the beat.",
    )
    infer_shot_roles(dance, has_vocals=False)
    assert dance.video_role is VideoRole.DANCE_SEQUENCE
    assert dance.requires_audio_input is False

    singing = _make_shot(
        "s011",
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        motion_prompt="Singing passionately while swaying to the dance rhythm.",
    )
    infer_shot_roles(singing, has_vocals=True)
    assert singing.video_role is VideoRole.VOCAL_LIPSYNC_CLOSEUP


def test_mix_audio_profile_skips_vocal_mutes_and_uses_declared_grid_and_vram(
    tmp_path: Path,
) -> None:
    proj_dir = api.init_project(tmp_path / "dance_proj")
    _write_tone_wav(proj_dir / "inputs" / "mix.wav", freq_hz=440.0, duration_sec=6.0)
    _write_tone_wav(proj_dir / "inputs" / "vocals.wav", freq_hz=880.0, duration_sec=6.0)
    still = proj_dir / "assets" / "stills" / "s001.png"
    still.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (128, 128), (90, 110, 140)).save(still)

    choreo = _profile_from_starter(
        "lipsync",
        "choreo",
        {
            "capabilities": {**_LIPSYNC_CAPS, "audio_source": "mix"},
            "temporal": {"native_fps": 30, "quantizer": "4n+1"},
            "resources": {"vram_class": "80gb"},
        },
    )
    cfg = ProjectConfig(
        profiles={"choreo": ProfileEntryConfig(workflow="lipsync.bindings.json")},
        routing=RoutingConfig(
            rules=[RoutingRuleConfig(modality="video", roles=["dance_sequence"], profile="choreo")]
        ),
    )
    project = Project(proj_dir, cfg)
    shot = _make_shot(end=3.0, section="Dance Break", video_role=VideoRole.DANCE_SEQUENCE)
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
    submitted: list[dict[str, Any]] = []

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
        {"choreo": choreo},
        routing=cfg.routing,
        policy=cfg.policy,
        video_config=cfg.video,
        has_explicit_profiles=True,
    )
    runner = ShotRunner(
        project=project,
        manifest=manifest,
        comfy=_FakeClient(),  # type: ignore[arg-type]
        # Hermetic gates: QC is never scored here.
        gates=QualityGates(image=None, video=None, face_analyzer=None),  # type: ignore[arg-type]
        policy=RetryPolicy(cfg.retry, cfg.seed, None),
        templates=router.templates,
        budget=RunBudget(10),
        router=router,
        comfy_provider=_AffinityProvider(),  # type: ignore[arg-type]
    )

    slice_path = runner._ensure_audio_slice(shot, profile=choreo)
    stamp = json.loads(slice_path.with_name(f"{slice_path.name}.json").read_text())
    assert stamp["source"] == "mix.wav"
    assert "mute_spans" not in stamp

    client, handle = runner._acquire_shot_client(profile=choreo)
    runner._release_shot_client(client, handle)
    assert leases == [("choreo", "80gb")]

    def _capture(graph: dict[str, Any], output_spec: Any, dest: Path, **kwargs: Any) -> None:
        submitted.append(graph)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"mp4")

    runner._run_comfy = _capture  # type: ignore[method-assign]
    attempt = Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=42, prompt="dance move")
    runner._generate_video(
        shot, attempt, proj_dir / "assets" / "videos" / "s001_a1.mp4", prop_refs=[], profile=choreo
    )
    assert len(submitted) == 1
    graph = submitted[0]
    assert graph["21"]["inputs"]["audio"] == "s001.wav"
    assert graph["50"]["inputs"]["fps"] == 30
    assert graph["40"]["inputs"]["length"] == 93  # 3.0s @ 30fps = 90 -> 4*23 + 1


# ------------------------------------------------------------------ catalog listing & CLI


def _write_catalog(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for starter, pid, profile in (
        (
            "t2i",
            "open_image",
            {"capabilities": {"modality": "image"}, "resources": {"vram_class": "24gb"}},
        ),
        (
            "t2i",
            "tagged_image",
            {
                "capabilities": {"modality": "image"},
                "extensions": {"tier": "custom_tag"},
            },
        ),
        (
            "lipsync",
            "big_video",
            {"capabilities": _LIPSYNC_CAPS, "resources": {"vram_class": "80gb"}},
        ),
        (
            "lipsync",
            "standard_video",
            {"capabilities": _LIPSYNC_CAPS, "resources": {"vram_class": "48gb"}},
        ),
    ):
        raw = json.loads((STARTERS / f"{starter}.bindings.json").read_text(encoding="utf-8"))
        raw["profile"] = profile
        (directory / f"{pid}.bindings.json").write_text(json.dumps(raw), encoding="utf-8")


def test_list_profiles_from_directory_evaluates_policy(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog"
    _write_catalog(catalog)

    default = {e.profile_id: e for e in list_bundled_profiles(directory=catalog)}
    assert set(default) == {"open_image", "tagged_image", "big_video", "standard_video"}
    assert all(e.allowed for e in default.values())

    ext_filtered = {
        e.profile_id: e
        for e in list_bundled_profiles(
            profile_filter=lambda p: (
                "tag blocked" if p.extensions.get("tier") == "custom_tag" else None
            ),
            directory=catalog,
        )
    }
    assert ext_filtered["tagged_image"].allowed is False
    assert ext_filtered["tagged_image"].rejection_reason == "tag blocked"
    assert ext_filtered["open_image"].allowed is True

    capped = {
        e.profile_id: e
        for e in list_bundled_profiles(
            PolicyConfig(max_vram_class="48gb"), modality="video", directory=catalog
        )
    }
    assert set(capped) == {"big_video", "standard_video"}
    assert capped["big_video"].allowed is False
    assert capped["standard_video"].allowed is True

    packaged = {e.profile_id for e in list_bundled_profiles()}
    assert {"t2i", "still", "lipsync", "i2v"} <= packaged


def test_cli_profiles_dir_table_json_and_validation(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    catalog = tmp_path / "catalog"
    _write_catalog(catalog)
    runner = CliRunner()

    table = runner.invoke(cli_app, ["profiles", "--dir", str(catalog), "--max-vram", "48gb"])
    assert table.exit_code == 0, table.output
    assert "big_video" in table.output and "blocked" in table.output

    res = runner.invoke(
        cli_app,
        ["profiles", "--dir", str(catalog), "--modality", "image", "--json"],
    )
    assert res.exit_code == 0, res.output
    by_id = {item["profile_id"]: item for item in json.loads(res.output)}
    assert set(by_id) == {"open_image", "tagged_image"}
    assert by_id["open_image"]["allowed"] is True
    assert by_id["tagged_image"]["allowed"] is True

    assert runner.invoke(cli_app, ["profiles", "--modality", "audio"]).exit_code != 0
    assert runner.invoke(cli_app, ["profiles", "--max-vram", "99gb"]).exit_code != 0
    missing = runner.invoke(cli_app, ["profiles", "--dir", str(tmp_path / "nope")])
    assert missing.exit_code != 0

    mixed_dir = tmp_path / "mixed"
    _write_catalog(mixed_dir)
    (mixed_dir / "00_broken.bindings.json").write_text("{not json", encoding="utf-8")
    with caplog.at_level("WARNING", logger="mvdirector.comfy.router"):
        mixed = runner.invoke(cli_app, ["profiles", "--dir", str(mixed_dir), "--json"])
    assert mixed.exit_code == 0, mixed.output
    mixed_ids = {item["profile_id"] for item in json.loads(mixed.output)}
    assert mixed_ids == {"open_image", "tagged_image", "big_video", "standard_video"}
    assert any("00_broken.bindings.json" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("name", ["t2i", "still", "lipsync", "i2v"])
def test_init_project_scaffolds_neutral_starters(tmp_path: Path, name: str) -> None:
    proj_dir = api.init_project(tmp_path / f"song_{name}")
    assert (proj_dir / "workflows" / f"{name}.bindings.json").is_file()


def test_list_profiles_skips_bad_files_and_continues(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bad, oversized, non-UTF-8, or unreadable files warn and never stop listing valid ones."""
    import os

    with pytest.raises(ConfigError, match="does not exist"):
        list_bundled_profiles(directory=tmp_path / "missing")

    catalog = tmp_path / "catalog"
    _write_catalog(catalog)
    (catalog / "00_broken_json.bindings.json").write_text("{not json", encoding="utf-8")
    (catalog / "01_bad_schema.bindings.json").write_text('{"inputs": "wrong"}', encoding="utf-8")
    (catalog / "02_bad_utf8.bindings.json").write_bytes(b"\xff\xfe\xfd")
    (catalog / "03_huge.bindings.json").write_text(" " * (1024 * 1024 + 1), encoding="utf-8")
    unreadable = catalog / "04_unreadable.bindings.json"
    unreadable.write_text("{}", encoding="utf-8")
    valid_t2i = (STARTERS / "t2i.bindings.json").read_text(encoding="utf-8")
    (catalog / ".bindings.json").write_text(valid_t2i, encoding="utf-8")
    (catalog / "folder.bindings.json").mkdir()
    if hasattr(os, "mkfifo"):
        os.mkfifo(catalog / "pipe.bindings.json")

    real_open = os.open

    def _deny_unreadable(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path) == unreadable:
            raise PermissionError("permission\ndenied\x1b[31m")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _deny_unreadable)

    with caplog.at_level("WARNING", logger="mvdirector.comfy.router"):
        ids = {e.profile_id for e in list_bundled_profiles(directory=catalog)}

    assert ids == {"open_image", "tagged_image", "big_video", "standard_video"}
    for rec in caplog.records:
        assert "\n" not in rec.message
        assert "\x1b" not in rec.message
    warnings = "\n".join(rec.message for rec in caplog.records)
    for bad_name in (
        ".bindings.json",
        "00_broken_json.bindings.json",
        "01_bad_schema.bindings.json",
        "02_bad_utf8.bindings.json",
        "03_huge.bindings.json",
        "04_unreadable.bindings.json",
    ):
        assert bad_name in warnings
    assert "larger than" in warnings
    assert "\\x1b[31m" in warnings


def test_list_profiles_never_follows_symlinks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Symlinked *.bindings.json entries must be skipped and never followed."""
    import errno
    import os

    catalog = tmp_path / "catalog"
    _write_catalog(catalog)

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_raw = json.loads((STARTERS / "t2i.bindings.json").read_text(encoding="utf-8"))
    outside_raw["profile"] = {"id": "escaped_secret", "capabilities": {"modality": "image"}}
    outside_file = outside_dir / "escaped_secret.bindings.json"
    outside_file.write_text(json.dumps(outside_raw), encoding="utf-8")

    # External symlink, internal symlink, dangling symlink, and symlink to a directory/FIFO.
    (catalog / "00_external.bindings.json").symlink_to(outside_file)
    (catalog / "01_internal.bindings.json").symlink_to(catalog / "open_image.bindings.json")
    (catalog / "02_dangling.bindings.json").symlink_to(outside_dir / "does_not_exist.json")
    (catalog / "03_dir_link.bindings.json").symlink_to(outside_dir)
    if hasattr(os, "mkfifo"):
        fifo_target = outside_dir / "target.fifo"
        os.mkfifo(fifo_target)
        (catalog / "04_fifo_link.bindings.json").symlink_to(fifo_target)

    with caplog.at_level("WARNING", logger="mvdirector.comfy.router"):
        entries = list_bundled_profiles(directory=catalog)

    assert {e.profile_id for e in entries} == {
        "open_image",
        "tagged_image",
        "big_video",
        "standard_video",
    }
    assert "escaped_secret" not in {e.profile_id for e in entries}
    assert len(entries) == 4
    warnings = "\n".join(rec.message for rec in caplog.records)
    for link_name in (
        "00_external.bindings.json",
        "01_internal.bindings.json",
        "02_dangling.bindings.json",
        "03_dir_link.bindings.json",
    ):
        assert link_name in warnings

    # Verify O_NOFOLLOW TOCTOU guard: a file swapped to a symlink after lstat is still skipped.
    race_target = catalog / "open_image.bindings.json"
    real_open = os.open

    def _simulate_eloop(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path) == race_target:
            if hasattr(os, "O_NOFOLLOW"):
                assert flags & os.O_NOFOLLOW
            raise OSError(errno.ELOOP, "Too many levels of symbolic links")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _simulate_eloop)
    caplog.clear()
    with caplog.at_level("WARNING", logger="mvdirector.comfy.router"):
        raced_ids = {e.profile_id for e in list_bundled_profiles(directory=catalog)}
    assert raced_ids == {"tagged_image", "big_video", "standard_video"}
    assert any("open_image.bindings.json" in rec.message for rec in caplog.records)


def test_list_profiles_boundary_size_and_zipped_traversable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exact 1 MiB files succeed while 1 MiB + 1 byte and zipped bad entries are skipped."""
    import zipfile

    from mvdirector.comfy import router as router_mod

    valid_text = (STARTERS / "t2i.bindings.json").read_text(encoding="utf-8")
    pad = router_mod._MAX_BINDINGS_FILE_BYTES - len(valid_text.encode("utf-8"))
    bound_dir = tmp_path / "bound"
    bound_dir.mkdir()
    (bound_dir / "exact.bindings.json").write_text(valid_text + (" " * pad), encoding="utf-8")
    (bound_dir / "too_big.bindings.json").write_text(
        valid_text + (" " * (pad + 1)), encoding="utf-8"
    )
    assert [e.profile_id for e in list_bundled_profiles(directory=bound_dir)] == ["exact"]

    zpath = tmp_path / "pkg.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("workflows/00_bad.bindings.json", "{not json")
        zf.writestr("workflows/01_huge.bindings.json", " " * (1024 * 1024 + 1))
        zf.writestr("workflows/02_dir.bindings.json/", "")
        zf.writestr("workflows/03_good.bindings.json", valid_text)
    with zipfile.ZipFile(zpath, "r") as zf:
        z_root = zipfile.Path(zf, "workflows/")

        class _FakePkgRoot:
            def __truediv__(self, other: str) -> Any:
                return z_root if other == "workflows" else self

        monkeypatch.setattr(router_mod.resources, "files", lambda _pkg: _FakePkgRoot())
        assert [e.profile_id for e in list_bundled_profiles()] == ["03_good"]
