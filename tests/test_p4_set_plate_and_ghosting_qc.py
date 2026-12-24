# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for PR-W2.5 (P4): set-plate QC visibility, user-photo precedence, and ghosting rubric."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from mvdirector.comfy.client import ComfyClient
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetState,
    AudioSlice,
    Character,
    ContinuityMode,
    Framing,
    Manifest,
    RetryOverride,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
)
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.image import ImageQC
from mvdirector.qc.vision import VisionJudge, VisionVerdict, _BlindObservation
from mvdirector.retry import RetryPolicy


class _RecordingLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
        self.calls.append({"system": system, "content": content, "schema": schema})
        if schema is _BlindObservation:
            return _BlindObservation(
                people_count=1,
                framing="close-up",
                subjects="Single singer in warm room light",
                setting="Practice room matching reference set plate with poster and window",
                props_and_objects="microphone stand",
                artifacts_or_text=["background wall poster inherited from set plate"],
                temporal_changes="natural expression change",
            )
        return VisionVerdict(spec_match=0.9, artifact_free=0.9, character_match=0.9)


def _write_png(
    path: Path, color: tuple[int, int, int] = (90, 120, 140), size: tuple[int, int] = (64, 64)
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def _make_manifest(
    plate_rel: str,
    *,
    plate_is_user_photo: bool = True,
    shot: Shot,
    extra_settings: list[SetDesign] | None = None,
) -> Manifest:
    settings = [
        SetDesign(
            name="Studio Space",
            sections=["verse_1"],
            description="Windowless bare studio room.",
            plate=plate_rel,
            plate_is_user_photo=plate_is_user_photo,
        ),
        *(extra_settings or []),
    ]
    return Manifest(
        title="P4 Test",
        duration=12.0,
        fps=24,
        character=Character(name="Lead", appearance="short hair, denim jacket"),
        characters={"lead": Character(name="Lead", appearance="short hair, denim jacket")},
        visual_bible=VisualBible(
            style="naturalistic live-action",
            exclusions=["no windows", "no text", "no posters", "no sunglasses"],
            rules=["Never show windows.", "Never show text.", "Never show sunglasses."],
            settings=settings,
        ),
        shots=[shot],
    )


def _lipsync_closeup(*, drop_plate: bool = False, setting: str = "Studio Space") -> Shot:
    return Shot(
        index=0,
        id="s00",
        start=0.0,
        end=4.0,
        num_frames=96,
        audio_slice=AudioSlice(start=0.0, end=4.0, head_handle=0.0, path="assets/s00.wav"),
        type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        setting=setting,
        characters=["lead"],
        singers=["lead"],
        still_prompt="Close-up of Lead singing warmly in Studio Space.",
        motion_prompt="Subtle breathing and singing expression.",
        still=AssetState(
            retry_override=RetryOverride(drop_plate=True) if drop_plate else None,
        ),
    )


def test_qc_receives_set_plate_even_when_generation_drops_it_composed(
    project: Any,
) -> None:
    """Generation omits plate on drop_plate=True & tight B-roll inserts, while QC always sees it."""
    plate = _write_png(project.path("assets/plates/studio_space.png"), size=(1280, 720))
    still = _write_png(project.path("assets/stills/s00_01.png"), (110, 95, 80), size=(1280, 720))

    # Case 1: Tight B-roll hands/object insert where _should_drop_wide_plate() is genuinely True.
    tight_insert = Shot(
        index=0,
        id="s00",
        start=0.0,
        end=4.0,
        num_frames=96,
        audio_slice=AudioSlice(start=0.0, end=4.0, head_handle=0.0, path="assets/s00.wav"),
        type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        setting="Studio Space",
        still_prompt="Extreme close-up of hands gripping a brass trumpet valve.",
    )
    manifest = _make_manifest("assets/plates/studio_space.png", shot=tight_insert)
    llm = _RecordingLLM()
    judge = VisionJudge(llm)  # type: ignore[arg-type]
    iqc = ImageQC(project.config.qc, project.config.video, None, judge)
    runner = ShotRunner(
        project,
        manifest,
        ComfyClient(project.config.comfy),
        QualityGates(image=iqc, video=None, face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {},
        RunBudget(5),
    )

    assert runner._should_drop_wide_plate(tight_insert, tight_insert.still_prompt, plate) is True
    # Composed runner._check -> ImageQC.evaluate -> VisionJudge.judge still sends Set: plate
    report = runner._check(tight_insert, AssetKind.STILL, still)
    assert report.passed is True
    assert len(llm.calls) == 1
    content = llm.calls[0]["content"]
    assert any(
        b.get("type") == "text" and "REFERENCE SET PLATE for Studio Space" in b.get("text", "")
        for b in content
    )
    assert any(b.get("type") == "image" and b.get("detail") == "high" for b in content)

    # Case 2: RetryOverride(drop_plate=True) drops plate from _plate_for() but keeps it for QC.
    drop_shot = _lipsync_closeup(drop_plate=True)
    manifest.shots[0] = drop_shot
    assert runner._plate_for(drop_shot) is None
    extras_drop = runner._extra_reference_images(drop_shot)
    assert extras_drop[0] == ("Set: Studio Space", plate)

    # Case 3: Multi-setting isolation — Setting B & unplated Setting C never inherit Studio Space.
    manifest_multi = _make_manifest(
        "assets/plates/studio_space.png",
        shot=_lipsync_closeup(setting="Courtyard"),
        extra_settings=[
            SetDesign(name="Courtyard", sections=["chorus_1"], description="Open courtyard.")
        ],
    )
    runner_multi = ShotRunner(
        project,
        manifest_multi,
        ComfyClient(project.config.comfy),
        QualityGates(image=None, video=None, face_analyzer=None),
        RetryPolicy(project.config.retry, project.config.seed, llm=None),
        {},
        RunBudget(5),
    )
    assert not any(
        lbl.startswith("Set:")
        for lbl, _ in runner_multi._extra_reference_images(manifest_multi.shots[0])
    )


def test_vision_judge_user_photo_precedence_dedup_missing_and_blind_observer(
    tmp_path: Path,
) -> None:
    """Verify Set: high-detail attach, dedup, safe skip on missing file, and blind-observer path."""
    plate = _write_png(tmp_path / "set_plate.png")
    candidate = _write_png(tmp_path / "candidate.png", (120, 100, 90))
    missing_plate = tmp_path / "does_not_exist.png"
    corrupt_plate = tmp_path / "corrupt.png"
    corrupt_plate.write_bytes(b"not-a-valid-png")

    shot = _lipsync_closeup()
    manifest_user = _make_manifest(
        "assets/plates/set_plate.png", plate_is_user_photo=True, shot=shot
    )

    # 1. Single-pass judge: duplicate Set: entries deduped to 1 detail="high" block; legitimate
    # exclusions ("no sunglasses") and overlay bans remain active alongside user-photo precedence.
    llm = _RecordingLLM()
    judge = VisionJudge(llm)  # type: ignore[arg-type]
    judge.judge(
        [candidate],
        shot,
        manifest_user,
        AssetKind.STILL,
        extra_references=[("Set: Studio Space", plate), ("Set: Studio Space", plate)],
    )
    assert len(llm.calls) == 1
    content = llm.calls[0]["content"]
    high_set_imgs = [b for b in content if b.get("type") == "image" and b.get("detail") == "high"]
    assert len(high_set_imgs) == 1
    all_text = "\n".join(b["text"] for b in content if b.get("type") == "text")
    assert "real creator-uploaded location photograph" in all_text
    assert "sunglasses" in all_text
    assert "Must NOT appear in frame" in all_text
    assert "Strict no-text / no-logo audit" in all_text
    assert (
        "Exclude background signage, posters, whiteboards, or displays visibly inherited"
        in all_text
    )
    assert "frames 2 -> N" not in all_text  # STILL must not emit video temporal rubric

    # 2. Blind-observer two-pass mode actually executes both observer & auditor with Set: plate
    llm_blind = _RecordingLLM()
    judge_blind = VisionJudge(llm_blind, blind_observer=True)  # type: ignore[arg-type]
    judge_blind.judge(
        [candidate],
        shot,
        manifest_user,
        AssetKind.STILL,
        extra_references=[("Set: Studio Space", plate), ("Set: Studio Space", plate)],
    )
    assert len(llm_blind.calls) == 2
    obs_content = llm_blind.calls[0]["content"]
    aud_content = llm_blind.calls[1]["content"]
    assert (
        len([b for b in obs_content if b.get("type") == "image" and b.get("detail") == "high"]) == 1
    )
    aud_text = "\n".join(b["text"] for b in aud_content if b.get("type") == "text")
    assert "real creator-uploaded location photograph" in aud_text
    assert "'no posters'" in llm_blind.calls[1]["system"]

    # 3. Missing or corrupt Set: plate skips safely (no crash) and keeps has_set_plate=False!
    for bad_path in (missing_plate, corrupt_plate):
        llm_bad = _RecordingLLM()
        VisionJudge(llm_bad).judge(  # type: ignore[arg-type]
            [candidate],
            shot,
            manifest_user,
            AssetKind.STILL,
            extra_references=[("Set: Studio Space", bad_path)],
        )
        bad_text = "\n".join(
            b["text"] for b in llm_bad.calls[0]["content"] if b.get("type") == "text"
        )
        assert "Set-plate ground truth:" not in bad_text
        assert "REFERENCE SET PLATE" not in bad_text

        llm_bad_blind = _RecordingLLM()
        VisionJudge(llm_bad_blind, blind_observer=True).judge(  # type: ignore[arg-type]
            [candidate],
            shot,
            manifest_user,
            AssetKind.STILL,
            extra_references=[("Set: Studio Space", bad_path)],
        )
        aud_bad_text = "\n".join(
            b["text"] for b in llm_bad_blind.calls[1]["content"] if b.get("type") == "text"
        )
        assert "Set-plate ground truth:" not in aud_bad_text

    # 4. Negative boundary: plate_is_user_photo=False does NOT inject user-photo override text.
    manifest_ai = _make_manifest(
        "assets/plates/set_plate.png", plate_is_user_photo=False, shot=shot
    )
    llm_ai = _RecordingLLM()
    VisionJudge(llm_ai).judge(  # type: ignore[arg-type]
        [candidate],
        shot,
        manifest_ai,
        AssetKind.STILL,
        extra_references=[("Set: Studio Space", plate)],
    )
    ai_text = "\n".join(b["text"] for b in llm_ai.calls[0]["content"] if b.get("type") == "text")
    assert "Set-plate ground truth:" in ai_text
    assert "real creator-uploaded location photograph" not in ai_text


def test_video_ghosting_rubric_active_in_full_delta_continue_and_blind_modes(
    tmp_path: Path,
) -> None:
    """Double-exposure / ghosting penalty <= 0.35 fires across full, delta, continue & blind QC."""
    f1 = _write_png(tmp_path / "f1.png")
    f2 = _write_png(tmp_path / "f2.png", (100, 110, 130))

    # 1. Full single-pass video QC
    shot_full = _lipsync_closeup()
    manifest = _make_manifest("assets/plates/set_plate.png", shot=shot_full)
    llm_full = _RecordingLLM()
    VisionJudge(llm_full).judge([f1, f2], shot_full, manifest, AssetKind.VIDEO)  # type: ignore[arg-type]
    assert "double-exposure" in llm_full.calls[0]["system"].lower()
    assert "artifact_free <= 0.35" in llm_full.calls[0]["system"]

    # 2. Delta approved_frame1_video mode (#225) — preserves Frame-1 baseline AND enforces ghosting
    shot_delta = _lipsync_closeup()
    shot_delta.still.reviewer_approved = True
    manifest_delta = _make_manifest("assets/plates/set_plate.png", shot=shot_delta)
    llm_delta = _RecordingLLM()
    VisionJudge(llm_delta).judge(  # type: ignore[arg-type]
        [f1, f2], shot_delta, manifest_delta, AssetKind.VIDEO
    )
    delta_text = "\n".join(
        b["text"] for b in llm_delta.calls[0]["content"] if b.get("type") == "text"
    )
    assert "Approved Frame 1 baseline" in delta_text
    assert "double-exposure" in delta_text.lower()
    assert "artifact_free <= 0.35" in delta_text

    # 3. Blind-observer two-pass video QC (both observer & auditor get ghosting rule)
    llm_blind = _RecordingLLM()
    VisionJudge(llm_blind, blind_observer=True).judge(  # type: ignore[arg-type]
        [f1, f2], shot_delta, manifest_delta, AssetKind.VIDEO
    )
    assert len(llm_blind.calls) == 2
    assert "double-exposure" in llm_blind.calls[0]["system"].lower()
    assert "artifact_free <= 0.35" in llm_blind.calls[1]["system"]
    aud_delta_text = "\n".join(
        b["text"] for b in llm_blind.calls[1]["content"] if b.get("type") == "text"
    )
    assert "Approved Frame 1 baseline" in aud_delta_text
    assert "artifact_free <= 0.35" in aud_delta_text

    # 4. ContinuityMode.CONTINUE video shot also carries the video ghosting rubric
    shot_cont = _lipsync_closeup()
    shot_cont.continuity = ContinuityMode.CONTINUE
    manifest_cont = _make_manifest("assets/plates/set_plate.png", shot=shot_cont)
    llm_cont = _RecordingLLM()
    VisionJudge(llm_cont).judge(  # type: ignore[arg-type]
        [f1, f2], shot_cont, manifest_cont, AssetKind.VIDEO
    )
    assert "artifact_free <= 0.35" in llm_cont.calls[0]["system"]
