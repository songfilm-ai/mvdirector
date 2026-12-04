# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for the round-5 white-box / black-box / stress / security QA audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mvdirector import api
from mvdirector.comfy.client import ComfyClient
from mvdirector.errors import ProjectLocked
from mvdirector.generation.runner import RunBudget, ShotRunner, load_templates
from mvdirector.models import (
    AssetKind,
    AssetStatus,
    Attempt,
    CheckResult,
    CheckStatus,
    QCReport,
    RetryStrategy,
    ShotType,
)
from mvdirector.planning.planner import build_manifest
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy
from mvdirector.review import policy as review_policy
from tests.conftest import FakeComfy
from tests.test_pipeline import ScriptedGate


def _visual_project(tmp_path: Path) -> Path:
    proj_dir = api.init_project(tmp_path / "locked-analyze")
    sr = 22050
    t = np.linspace(0.0, 4.0, sr * 4, endpoint=False)
    sf.write(proj_dir / "inputs" / "mix.wav", (0.3 * np.sin(2 * np.pi * 220.0 * t)), sr)
    (proj_dir / "inputs" / "lyrics.txt").unlink()
    (proj_dir / "inputs" / "style.md").write_text("Cinematic instrumental synthwave\n")
    yaml_path = proj_dir / "project.yaml"
    yaml_path.write_text(
        yaml_path.read_text().replace("video_style: lipsync", "video_style: visual")
    )
    return proj_dir


def test_analyze_refuses_to_write_while_another_writer_holds_the_run_lock(tmp_path: Path):
    """analyze used to save analysis.json without the run lock (unless --tune-config).

    `plan` reads and rewrites analysis.json under that lock, so an analyze running beside it
    (two MCP background jobs) could swap the beat grid mid-plan. It must now fail fast with
    ProjectLocked and leave the file on disk untouched.
    """
    proj_dir = _visual_project(tmp_path)
    sentinel = '{"sentinel": true}\n'
    (proj_dir / "analysis.json").write_text(sentinel)

    holder = Project.open(proj_dir)
    with holder.run_lock():
        with pytest.raises(ProjectLocked):
            api.analyze(proj_dir)
        with pytest.raises(ProjectLocked):
            api.analyze(proj_dir, apply_tuning=True)

    assert (proj_dir / "analysis.json").read_text() == sentinel

    # With the lock free, analyze runs and releases it again.
    _, analyzed = api.analyze(proj_dir)
    assert analyzed.tempo_bpm > 0
    is_locked = Project.open(proj_dir).state.is_locked
    assert not is_locked


class _ScoredVideoGate:
    """Video gate that fails every take with a hard failure at a scripted score per call."""

    def __init__(self, scores: list[float]) -> None:
        self._scores = scores
        self.calls = 0

    def evaluate(self, *args: object, **kwargs: object) -> QCReport:
        score = self._scores[min(self.calls, len(self._scores) - 1)]
        self.calls += 1
        return QCReport(
            passed=False,
            score=score,
            checks=[
                CheckResult(
                    name="vision_artifacts",
                    status=CheckStatus.FAILED,
                    hard=True,
                    detail="warped hands",
                )
            ],
        )


def test_still_restart_never_selects_a_clip_rendered_from_the_discarded_still(
    project: Project, analysis, sample_png: bytes, sample_mp4: bytes
) -> None:
    """After a still restart the video history is kept as an audit trail, but the next video
    attempt was not tagged as a new pass. `best_attempt()` therefore still ranked clips animated
    from the *old* still, and on exhaustion the shot kept a video that no longer matched its
    current still (a different image, possibly one that failed character likeness).
    """
    project.config.retry.keep_still_on_video_fail = False
    project.config.retry.max_attempts = 1
    project.config.retry.opening_extra_attempts = 0
    project.config.retry.max_still_restarts = 1
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = manifest.shots[0]
    shot.type = ShotType.BROLL
    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    # The clip from the first still scores higher than anything rendered from the new one.
    video_gate = _ScoredVideoGate([0.6, 0.3, 0.3, 0.3])

    def _run() -> None:
        ShotRunner(
            project,
            manifest,
            ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
            QualityGates(image=ScriptedGate([True] * 4), video=video_gate, face_analyzer=None),
            RetryPolicy(project.config.retry, project.config.seed, llm=None),
            load_templates(project, ["t2i", "still", "lipsync", "i2v"]),
            RunBudget(10),
        ).run([AssetKind.STILL, AssetKind.VIDEO], shot_ids=[shot.id])

    _run()  # video exhausts on still #1 -> restart from a new still
    assert shot.still_restarts == 1
    first_clip_numbers = {a.number for a in shot.video.attempts}

    _run()  # new still passes; its video exhausts too and the cap is reached
    assert shot.still.status is AssetStatus.PASSED and shot.still.selected_attempt == 2
    assert shot.video.status is AssetStatus.EXHAUSTED
    assert shot.video.selected_attempt is not None
    assert shot.video.selected_attempt not in first_clip_numbers
    # The clip rendered from the new still opens a fresh pass.
    new_first = next(a for a in shot.video.attempts if a.number not in first_clip_numbers)
    assert new_first.strategy is RetryStrategy.INITIAL


def _take(number: int, score: float, *, passed: bool = False) -> Attempt:
    return Attempt(
        number=number,
        strategy=RetryStrategy.INITIAL if number == 1 else RetryStrategy.NEW_SEED,
        seed=number,
        prompt="p",
        path=f"assets/videos/s001_a{number:02d}.mp4",
        qc=QCReport(passed=passed, score=score),
    )


def test_rejecting_a_still_never_lets_its_old_clips_be_selected_again(
    project: Project, analysis
) -> None:
    """Reviewer rejects the still; every clip from the new still then fails QC. The shot must
    not fall back to a clip animated from the still the reviewer just rejected."""
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = manifest.shots[0]
    shot.video.attempts = [_take(1, 0.8), _take(2, 0.7)]
    shot.video.status = AssetStatus.EXHAUSTED
    shot.video.selected_attempt = 1

    review_policy.reject(manifest, shot.id, "wrong jacket", AssetKind.STILL, project.config)
    assert shot.video.superseded_through == 2
    assert shot.video.best_attempt() is None
    assert shot.video.active_attempt() is None
    assert shot.video.pass_attempts() == []
    assert len(shot.video.attempts) == 2  # history kept as an audit trail

    shot.video.attempts.append(_take(3, 0.3))
    assert shot.video.best_attempt().number == 3  # type: ignore[union-attr]

    # Rejecting only the video while keeping the still keeps its takes selectable.
    project.config.retry.keep_still_on_video_fail = True
    review_policy.reject(manifest, shot.id, "slower", AssetKind.VIDEO, project.config)
    assert shot.video.superseded_through == 2
    assert shot.video.best_attempt().number == 3  # type: ignore[union-attr]

    # The boundary survives a manifest round trip.
    project.save_manifest(manifest)
    reloaded = project.load_manifest().shot(shot.id)
    assert reloaded.video.superseded_through == 2


def test_stdio_mcp_survives_invalid_utf8_and_caps_lines_in_bytes() -> None:
    """One invalid UTF-8 byte on stdin raised UnicodeDecodeError out of readline() and killed the
    stdio MCP server, ending the client's session. It must answer a parse error and carry on."""
    import io
    import json as _json

    from mvdirector.mcp.server import MCPServer, serve_stdio

    ping = b'{"jsonrpc":"2.0","id":7,"method":"ping"}\n'
    multibyte = '{"jsonrpc":"2.0","id":8,"method":"ping","params":{"_x":"hé ✓"}}\n'
    frames = (
        b"\xff\xfe\x00garbage\n"
        + ping
        + b'{"jsonrpc":"2.0","id":3,"method":"ping","x":"\xc3\x28"}\n'
        + ping
        + multibyte.encode("utf-8")
        # 600 three-byte characters: 1800 bytes but only 600 characters, over a 1024-byte cap.
        + ('{"jsonrpc":"2.0","id":4,"method":"ping","x":"' + "✓" * 600 + '"}\n').encode()
        + ping
    )
    stdin = io.TextIOWrapper(io.BytesIO(frames), encoding="utf-8")
    stdout = io.StringIO()
    serve_stdio(MCPServer(), stdin=stdin, stdout=stdout, max_line_bytes=1024)

    replies = [_json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [r.get("id") for r in replies] == [None, 7, None, 7, 8, None, 7]
    assert "utf-8" in replies[0]["error"]["message"]
    assert "utf-8" in replies[2]["error"]["message"]
    assert "exceeds 1024 bytes" in replies[5]["error"]["message"]
    assert replies[4] == {"jsonrpc": "2.0", "id": 8, "result": {}}

    # Plain text streams (no binary buffer) keep working as before.
    text_out = io.StringIO()
    serve_stdio(MCPServer(), stdin=io.StringIO(ping.decode()), stdout=text_out)
    assert _json.loads(text_out.getvalue()) == {"jsonrpc": "2.0", "id": 7, "result": {}}


def test_clap_cache_only_load_disables_transformers_hub_auto_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """local_files_only=True did not stop transformers' safetensors auto-conversion thread, so
    every `analyze` queried the Hugging Face Hub (12 requests per run) and resolved weights from
    the conversion bot's unmerged refs/pr/N revision. The cache-only load must switch it off."""
    import os

    from mvdirector.audio import blind_gut

    seen: list[tuple[str | None, dict[str, object]]] = []

    class _FakeClap:
        @classmethod
        def from_pretrained(cls, _name: str, **kw: object) -> _FakeClap:
            seen.append((os.environ.get("DISABLE_SAFETENSORS_CONVERSION"), kw))
            return cls()

    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    blind_gut._load_clap_from_pretrained(_FakeClap, "laion/clap-htsat-unfused")
    assert seen[-1] == ("1", {"local_files_only": True})

    # An explicit user choice is respected.
    monkeypatch.setenv("DISABLE_SAFETENSORS_CONVERSION", "0")
    blind_gut._load_clap_from_pretrained(_FakeClap, "laion/clap-htsat-unfused")
    assert seen[-1][0] == "0"


def test_analyze_reports_a_non_utf8_lyrics_file_cleanly(project: Project) -> None:
    """A lyrics.txt saved as Latin-1/CP1252 crashed `analyze` with a raw UnicodeDecodeError,
    while `plan` reported the same file as a ConfigError."""
    from mvdirector.errors import ConfigError

    project.path("inputs/lyrics.txt").write_bytes(b"[Verse]\ncaf\xe9 au lait\n")
    with pytest.raises(ConfigError, match="Could not read lyrics file"):
        api.analyze(project.root)


def test_whisper_vocab_hint_skips_an_unreadable_lyrics_file(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lyrics file is only a vocabulary hint for Whisper; a non-UTF-8 file must not crash
    transcription (it raised UnicodeDecodeError outside every handler)."""
    from mvdirector.audio import lyrics as lyrics_mod

    hints: list[object] = []

    class _FakeTranscriber:
        def __init__(self, **kwargs: object) -> None:
            hints.append(kwargs.get("initial_prompt"))

        def transcribe(self, _path: Path) -> object:
            return type("T", (), {"words": []})()

    monkeypatch.setattr(lyrics_mod, "WhisperTranscriber", _FakeTranscriber)
    project.path("inputs/lyrics.txt").write_bytes(b"[Verse]\ncaf\xe9 au lait\n")
    words = lyrics_mod.load_or_transcribe_words(project)
    assert words == []
    assert hints == [None]


def test_a_corrupted_project_id_file_falls_back_instead_of_crashing(tmp_path: Path) -> None:
    """A non-UTF-8 `.mvd_id` raised UnicodeDecodeError from every command that namespaces
    ComfyUI uploads (validate, generate, ...). It now falls back like any unreadable id file."""
    from mvdirector.store import LocalStateStore

    root = api.init_project(tmp_path / "corrupt-id")
    (root / ".mvd_id").write_bytes(b"\xff\xfe\x00")
    project = Project.open(root)
    assert project.state.project_id == ""
    assert project.comfy_subfolder.startswith("mvdirector/corrupt-id_")
    assert (root / ".mvd_id").read_bytes() == b"\xff\xfe\x00"  # left for the user to inspect
    store_id = LocalStateStore(root).project_id
    assert store_id == ""


@pytest.mark.parametrize("writer", ["setup", "tuning"])
def test_yaml_writers_report_a_non_utf8_project_yaml_cleanly(tmp_path: Path, writer: str) -> None:
    """`mvd setup` (and tuning's YAML writer) read project.yaml outside any handler, so a stray
    non-UTF-8 byte crashed with a traceback instead of the ConfigError load_config gives."""
    from mvdirector import setup as setup_mod
    from mvdirector import tuning as tuning_mod
    from mvdirector.errors import ConfigError
    from mvdirector.tuning import Adjustment

    root = api.init_project(tmp_path / f"bad-yaml-{writer}")
    yaml_path = root / "project.yaml"
    yaml_path.write_bytes(yaml_path.read_bytes() + b"# caf\xe9\n")
    with pytest.raises(ConfigError, match="Could not read"):
        if writer == "setup":
            setup_mod.apply_setup_config(root, setup_mod.SetupOptions(title="X"))
        else:
            tuning_mod.apply_adjustments_to_yaml(
                yaml_path,
                [Adjustment(key="video.fps", current=24, recommended=30, reason="t")],
            )


def test_fallback_after_a_still_replacement_starts_a_clean_performance_pass(
    project: Project, analysis, sample_png: bytes, sample_mp4: bytes
) -> None:
    """Regression guard for the supersede boundary: after a still is replaced the next lip-sync
    take opens a new INITIAL pass. The after-fallback logic reads "two INITIAL markers" as "a
    fallback happened", so a later fallback to performance must also retire the lip-sync takes;
    otherwise the performance pass began at that lip-sync take and could select it."""
    project.config.retry.lipsync_fallback = True
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    shot = next(s for s in manifest.shots if s.type is ShotType.LIPSYNC)

    shot.video.attempts = [_take(1, 0.5)]
    shot.video.reset(2, supersede=True)  # still replaced
    later = _take(2, 0.9)
    later.strategy = shot.video.pass_attempts() and RetryStrategy.NEW_SEED or RetryStrategy.INITIAL
    assert later.strategy is RetryStrategy.INITIAL  # fresh pass for the new still
    shot.video.attempts.append(later)

    fake = FakeComfy(png=sample_png, mp4=sample_mp4)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None),
        QualityGates(image=ScriptedGate([True]), video=ScriptedGate([True]), face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        load_templates(project, ["t2i", "still", "lipsync", "i2v"]),
        RunBudget(10),
    )
    fell_back = runner._fall_back_to_performance(shot, shot.video)
    assert fell_back
    assert shot.fallback_from is ShotType.LIPSYNC

    # The first performance take opens the post-fallback pass...
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)
    plan = policy.prepare(shot, AssetKind.VIDEO)
    assert plan.strategy is RetryStrategy.INITIAL
    perf = _take(3, 0.2)
    perf.strategy = plan.strategy
    shot.video.attempts.append(perf)
    # ...and the higher-scoring lip-sync take from before the fallback is never selected.
    assert shot.video.pass_attempts(after_fallback=True) == [perf]
    assert shot.video.best_attempt() is perf
