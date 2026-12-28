# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for SF-53: source-photo visual ground-truth audit in audit_reference_sheet()."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from mvdirector import api
from mvdirector.config import ProjectConfig
from mvdirector.errors import ConfigError
from mvdirector.generation import reference as reference_mod
from mvdirector.models import Character, Manifest, VisualBible, WardrobeState
from mvdirector.project import Project
from mvdirector.qc.vision import MAX_AUDIT_SOURCE_PHOTOS, VisionJudge, VisionVerdict


def _write_png(
    path: Path, size: tuple[int, int] = (256, 256), color: tuple[int, int, int] = (120, 140, 160)
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def _make_manifest() -> Manifest:
    return Manifest(
        title="Identity Continuity",
        duration=12.0,
        fps=24,
        characters={
            "lead": Character(
                name="Performer",
                appearance="Adult vocalist with dark wavy hair and warm skin tone.",
                wardrobe=[
                    WardrobeState(
                        id="stage",
                        description="Structured dark jacket over crisp shirt and boots.",
                    )
                ],
            )
        },
        visual_bible=VisualBible(style="35mm live-action cinema"),
    )


class _RecordingLLM:
    def __init__(self, verdict: VisionVerdict) -> None:
        self.verdict = verdict
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self,
        system: str,
        content: list[dict[str, Any]],
        schema: Any,
        **kwargs: Any,
    ) -> VisionVerdict:
        del schema, kwargs
        self.calls.append({"system": system, "content": list(content)})
        return self.verdict


def test_source_photo_ground_truth_blocks_ordered_ahead_of_candidate_and_rubric(
    tmp_path: Path,
) -> None:
    """Source photo blocks precede candidate sheet and system rubric checks facial drift."""
    sheet = _write_png(tmp_path / "sheet.png", size=(640, 160))
    portrait = _write_png(tmp_path / "portrait.png", size=(256, 256), color=(180, 120, 90))
    manifest = _make_manifest()

    # 1. Faithful turnaround passes when compared against uploaded source photo.
    good_llm = _RecordingLLM(
        VisionVerdict(
            observed_summary="All four panels match the source photo identity and stage jacket.",
            spec_match=0.94,
            artifact_free=0.92,
            character_match=0.95,
        )
    )
    passed, verdict = reference_mod.audit_reference_sheet(
        sheet,
        manifest,
        judge=VisionJudge(good_llm),  # type: ignore[arg-type]
        character_id="lead",
        state_id="stage",
        layout="row",
        source_photos=[portrait],
    )
    assert passed is True
    assert verdict.character_match == 0.95
    assert len(good_llm.calls) == 1

    system_text = good_llm.calls[0]["system"]
    content = good_llm.calls[0]["content"]
    lower_sys = system_text.lower()
    assert "uploaded source photo (ground truth identity)" in lower_sys
    for term in ("eye color", "bone structure", "skin tone", "hair", "age", "headwear or hoods"):
        assert term in lower_sys

    # Block sequence: source photo text+image MUST come BEFORE candidate sheet text+image.
    text_positions = [
        (idx, blk["text"]) for idx, blk in enumerate(content) if blk.get("type") == "text"
    ]
    image_positions = [idx for idx, blk in enumerate(content) if blk.get("type") == "image"]
    assert len(image_positions) == 2
    assert text_positions[0][1] == "UPLOADED SOURCE PHOTO (ground truth identity):"
    assert image_positions[0] == text_positions[0][0] + 1
    assert text_positions[1][1] == "CANDIDATE character reference turnaround sheet:"
    assert image_positions[1] == text_positions[1][0] + 1
    assert text_positions[0][0] < text_positions[1][0]
    assert "Uploaded source photos attached as identity ground truth: 1" in text_positions[2][1]

    # 2. Consistently drifted lookalike (shifted eye color & jaw) fails even when panels match.
    drift_llm = _RecordingLLM(
        VisionVerdict(
            observed_summary="Panels are internally consistent, but eye color and jawline drifted.",
            spec_match=0.92,
            artifact_free=0.93,
            character_match=0.32,
            issues=[
                (
                    "Eye color shifted from dark brown in the source photo to bright green "
                    "across panels."
                ),
                "Jawline and nose bridge are noticeably narrower than the uploaded source photo.",
            ],
            fix="Match the uploaded source photo's dark brown eyes, wider jaw, and nose bridge.",
        )
    )
    passed_drift, drift_verdict = reference_mod.audit_reference_sheet(
        sheet,
        manifest,
        judge=VisionJudge(drift_llm),  # type: ignore[arg-type]
        character_id="lead",
        state_id="stage",
        layout="row",
        source_photos=[portrait],
    )
    assert passed_drift is False
    assert drift_verdict.character_match == 0.32
    assert len(drift_verdict.issues) == 2


def test_source_photos_count_boundaries_and_backward_compatibility(tmp_path: Path) -> None:
    """Boundary coverage for source_photos=None, 0, 1, 4, and >4 plus legacy custom judge."""
    sheet = _write_png(tmp_path / "sheet.png", size=(640, 160))
    photos = [_write_png(tmp_path / f"p_{i}.png", color=(40 * i, 100, 150)) for i in range(1, 6)]
    manifest = _make_manifest()
    ok_verdict = VisionVerdict(spec_match=0.91, artifact_free=0.92, character_match=0.90)

    # 0a. source_photos=None -> backward compatible, zero source photo blocks.
    llm_none = _RecordingLLM(ok_verdict)
    passed_none, _ = reference_mod.audit_reference_sheet(
        sheet,
        manifest,
        judge=VisionJudge(llm_none),  # type: ignore[arg-type]
        character_id="lead",
    )
    assert passed_none is True
    content_none = llm_none.calls[0]["content"]
    assert [b["type"] for b in content_none] == ["text", "image", "text"]
    assert content_none[0]["text"] == "CANDIDATE character reference turnaround sheet:"
    assert "UPLOADED SOURCE PHOTO" not in content_none[2]["text"]

    # 0b. source_photos=[] (empty sequence) -> behaves identically to None.
    llm_empty = _RecordingLLM(ok_verdict)
    passed_empty, _ = reference_mod.audit_reference_sheet(
        sheet,
        manifest,
        judge=VisionJudge(llm_empty),  # type: ignore[arg-type]
        character_id="lead",
        source_photos=[],
    )
    assert passed_empty is True
    assert [b["type"] for b in llm_empty.calls[0]["content"]] == ["text", "image", "text"]

    # 0c. Legacy custom judge stub without source_photos kwarg stays compatible when omitted/empty.
    class _LegacyJudge:
        def __init__(self) -> None:
            self.called = False

        def judge_reference_sheet(
            self,
            sheet_path: Path,
            character: Character,
            manifest: Manifest,
            *,
            state_id: str | None = None,
            layout: str = "row",
        ) -> VisionVerdict:
            del sheet_path, character, manifest, state_id, layout
            self.called = True
            return ok_verdict

    legacy_judge = _LegacyJudge()
    passed_legacy, _ = reference_mod.audit_reference_sheet(
        sheet,
        manifest,
        judge=legacy_judge,  # type: ignore[arg-type]
        character_id="lead",
    )
    assert passed_legacy is True and legacy_judge.called is True

    # 4 photos -> exact cap succeeds and includes all 4 ahead of candidate sheet.
    assert MAX_AUDIT_SOURCE_PHOTOS == 4
    llm_four = _RecordingLLM(ok_verdict)
    passed_four, _ = reference_mod.audit_reference_sheet(
        sheet,
        manifest,
        judge=VisionJudge(llm_four),  # type: ignore[arg-type]
        character_id="lead",
        source_photos=photos[:4],
    )
    assert passed_four is True
    content_four = llm_four.calls[0]["content"]
    image_blocks = [b for b in content_four if b["type"] == "image"]
    text_blocks = [b["text"] for b in content_four if b["type"] == "text"]
    assert len(image_blocks) == 5  # 4 source photos + 1 candidate sheet
    assert text_blocks[:4] == [
        "UPLOADED SOURCE PHOTO (ground truth identity): photo 1 of 4",
        "UPLOADED SOURCE PHOTO (ground truth identity): photo 2 of 4",
        "UPLOADED SOURCE PHOTO (ground truth identity): photo 3 of 4",
        "UPLOADED SOURCE PHOTO (ground truth identity): photo 4 of 4",
    ]
    assert text_blocks[4] == "CANDIDATE character reference turnaround sheet:"

    # >4 photos (5) -> ConfigError before calling LLM.
    llm_five = _RecordingLLM(ok_verdict)
    with pytest.raises(ConfigError, match="At most 4 source photos"):
        reference_mod.audit_reference_sheet(
            sheet,
            manifest,
            judge=VisionJudge(llm_five),  # type: ignore[arg-type]
            character_id="lead",
            source_photos=photos,
        )
    assert llm_five.calls == []


def test_source_photos_security_and_invalid_input_validation(tmp_path: Path) -> None:
    """Symlinks, directories, missing files, corrupt files, and bad containers raise ConfigError."""
    sheet = _write_png(tmp_path / "sheet.png", size=(640, 160))
    real_photo = _write_png(tmp_path / "real.png")
    manifest = _make_manifest()
    llm = _RecordingLLM(VisionVerdict(spec_match=0.9, artifact_free=0.9, character_match=0.9))
    judge = VisionJudge(llm)  # type: ignore[arg-type]

    # 1. Symlink to valid image -> rejected
    valid_symlink = tmp_path / "link_valid.png"
    valid_symlink.symlink_to(real_photo)
    with pytest.raises(ConfigError, match="symlink"):
        reference_mod.audit_reference_sheet(
            sheet, manifest, judge=judge, character_id="lead", source_photos=[valid_symlink]
        )

    # 2. Broken symlink -> rejected
    broken_symlink = tmp_path / "link_broken.png"
    broken_symlink.symlink_to(tmp_path / "does_not_exist.png")
    with pytest.raises(ConfigError, match="symlink"):
        reference_mod.audit_reference_sheet(
            sheet, manifest, judge=judge, character_id="lead", source_photos=[broken_symlink]
        )

    # 3. Directory -> rejected
    photo_dir = tmp_path / "subdir"
    photo_dir.mkdir()
    with pytest.raises(ConfigError, match="not a regular file"):
        reference_mod.audit_reference_sheet(
            sheet, manifest, judge=judge, character_id="lead", source_photos=[photo_dir]
        )

    # 4. Non-existent path -> rejected
    with pytest.raises(ConfigError, match="not found"):
        reference_mod.audit_reference_sheet(
            sheet,
            manifest,
            judge=judge,
            character_id="lead",
            source_photos=[tmp_path / "missing.png"],
        )

    # 5. Corrupt / non-image file -> rejected
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"\x89PNG\r\n\x1a\nnot-a-valid-png-payload")
    with pytest.raises(ConfigError, match="could not be decoded"):
        reference_mod.audit_reference_sheet(
            sheet, manifest, judge=judge, character_id="lead", source_photos=[corrupt]
        )

    plain_text = tmp_path / "secret.txt"
    plain_text.write_text("private secret", encoding="utf-8")
    with pytest.raises(ConfigError, match="could not be decoded"):
        reference_mod.audit_reference_sheet(
            sheet, manifest, judge=judge, character_id="lead", source_photos=[plain_text]
        )

    # 6. Bare Path or str passed instead of Sequence[Path] -> rejected
    with pytest.raises(ConfigError, match="sequence"):
        reference_mod.audit_reference_sheet(
            sheet,
            manifest,
            judge=judge,
            character_id="lead",
            source_photos=real_photo,  # type: ignore[arg-type]
        )
    with pytest.raises(ConfigError, match="sequence"):
        reference_mod.audit_reference_sheet(
            sheet,
            manifest,
            judge=judge,
            character_id="lead",
            source_photos=str(real_photo),  # type: ignore[arg-type]
        )

    # 7. Direct VisionJudge.judge_reference_sheet also enforces symlink & cap checks
    with pytest.raises(ConfigError, match="symlink"):
        judge.judge_reference_sheet(
            sheet, manifest.characters["lead"], manifest, source_photos=[valid_symlink]
        )
    with pytest.raises(ConfigError, match="At most 4"):
        judge.judge_reference_sheet(
            sheet,
            manifest.characters["lead"],
            manifest,
            source_photos=[real_photo] * 5,
        )

    # Zero LLM calls should have fired on any rejected input!
    assert llm.calls == []


def test_api_audit_reference_sheet_forwards_source_photos(tmp_path: Path) -> None:
    """Public mvdirector.api.audit_reference_sheet forwards source_photos to core audit."""
    proj = Project(tmp_path / "proj", ProjectConfig())
    proj.save_manifest(_make_manifest())
    sheet = _write_png(tmp_path / "sheet.png", size=(640, 160))
    portrait = _write_png(tmp_path / "portrait.png")
    llm = _RecordingLLM(VisionVerdict(spec_match=0.92, artifact_free=0.91, character_match=0.93))

    passed, verdict = api.audit_reference_sheet(
        proj,
        sheet,
        character="lead",
        state="stage",
        llm_client=llm,  # type: ignore[arg-type]
        source_photos=[portrait],
    )
    assert passed is True
    assert verdict.character_match == 0.93
    assert len(llm.calls) == 1
    assert llm.calls[0]["content"][0]["text"] == "UPLOADED SOURCE PHOTO (ground truth identity):"


def test_source_photos_parent_symlink_fifo_bomb_nul_and_deduplication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject parent symlinks, FIFOs, bombs, NULs, and buffers; deduplicate identical files."""
    sheet = _write_png(tmp_path / "sheet.png", size=(640, 160))
    real_dir = tmp_path / "real_dir"
    real_photo = _write_png(real_dir / "portrait.png", size=(64, 64))
    manifest = _make_manifest()
    llm = _RecordingLLM(VisionVerdict(spec_match=0.92, artifact_free=0.91, character_match=0.93))
    judge = VisionJudge(llm)  # type: ignore[arg-type]

    # 1. Symlinked parent directory (direct & nested) rejected for both source_photos and sheet_path
    link_dir = tmp_path / "evil_link_dir"
    link_dir.symlink_to(real_dir)
    with pytest.raises(ConfigError, match="symlink"):
        reference_mod.audit_reference_sheet(
            sheet,
            manifest,
            judge=judge,
            character_id="lead",
            source_photos=[link_dir / "portrait.png"],
        )
    nested_dir = real_dir / "sub"
    nested_photo = _write_png(nested_dir / "nested.png", size=(64, 64))
    assert nested_photo.is_file()
    with pytest.raises(ConfigError, match="symlink"):
        reference_mod.audit_reference_sheet(
            sheet,
            manifest,
            judge=judge,
            character_id="lead",
            source_photos=[link_dir / "sub" / "nested.png"],
        )
    with pytest.raises(ConfigError, match="symlink"):
        reference_mod.audit_reference_sheet(
            link_dir / "portrait.png",
            manifest,
            judge=judge,
            character_id="lead",
        )

    # 2. FIFO / named pipe rejected without blocking
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe.fifo"
        os.mkfifo(fifo)
        with pytest.raises(ConfigError, match="not a regular file"):
            reference_mod.audit_reference_sheet(
                sheet, manifest, judge=judge, character_id="lead", source_photos=[fifo]
            )

    # 3. 0-byte empty file and truncated PNG rejected
    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(ConfigError, match="empty"):
        reference_mod.audit_reference_sheet(
            sheet, manifest, judge=judge, character_id="lead", source_photos=[empty_file]
        )
    truncated = tmp_path / "truncated.png"
    raw_bytes = real_photo.read_bytes()
    truncated.write_bytes(raw_bytes[: len(raw_bytes) // 2])
    with pytest.raises(ConfigError, match="could not be decoded"):
        reference_mod.audit_reference_sheet(
            sheet, manifest, judge=judge, character_id="lead", source_photos=[truncated]
        )

    # 4. Embedded NUL byte raises ConfigError (not unhandled ValueError)
    with pytest.raises(ConfigError, match="NUL"):
        reference_mod.audit_reference_sheet(
            sheet,
            manifest,
            judge=judge,
            character_id="lead",
            source_photos=[Path("bad\x00photo.png")],
        )
    with pytest.raises(ConfigError, match="NUL"):
        reference_mod.audit_reference_sheet(
            Path("bad\x00sheet.png"),
            manifest,
            judge=judge,
            character_id="lead",
        )

    # 5. Empty bytearray / memoryview rejected as non-sequence containers
    for bad_buf in (bytearray(b""), memoryview(b"")):
        with pytest.raises(ConfigError, match="sequence"):
            reference_mod.audit_reference_sheet(
                sheet,
                manifest,
                judge=judge,
                character_id="lead",
                source_photos=bad_buf,  # type: ignore[arg-type]
            )

    # 6. DecompressionBombWarning (between 1x and 2x MAX_IMAGE_PIXELS) rejected as ConfigError
    small_sheet = _write_png(tmp_path / "small_sheet.png", size=(32, 8))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 2500)
    with pytest.raises(ConfigError, match="could not be decoded"):
        reference_mod.audit_reference_sheet(
            small_sheet,
            manifest,
            judge=judge,
            character_id="lead",
            source_photos=[real_photo],
        )
    monkeypatch.undo()

    # Zero LLM calls fired on any rejected input above!
    assert llm.calls == []

    # 7. Duplicate identical source photos deduplicate cleanly (single photo sent to LLM)
    passed, _ = reference_mod.audit_reference_sheet(
        sheet,
        manifest,
        judge=judge,
        character_id="lead",
        source_photos=[real_photo, real_photo],
    )
    assert passed is True
    assert len(llm.calls) == 1
    assert llm.calls[0]["content"][0]["text"] == "UPLOADED SOURCE PHOTO (ground truth identity):"
    assert len([b for b in llm.calls[0]["content"] if b["type"] == "image"]) == 2


def test_source_photo_audit_fails_closed_when_character_match_omitted(tmp_path: Path) -> None:
    """With source_photos attached, omitted character_match=None must fail closed (not pass)."""
    sheet = _write_png(tmp_path / "sheet.png", size=(640, 160))
    portrait = _write_png(tmp_path / "portrait.png", size=(128, 128))
    manifest = _make_manifest()
    omitted_verdict = VisionVerdict(
        observed_summary="Clean studio sheet.",
        spec_match=0.95,
        artifact_free=0.94,
        character_match=None,
    )

    llm_with_source = _RecordingLLM(omitted_verdict)
    passed_with_source, verdict_with_source = reference_mod.audit_reference_sheet(
        sheet,
        manifest,
        judge=VisionJudge(llm_with_source),  # type: ignore[arg-type]
        character_id="lead",
        source_photos=[portrait],
    )
    assert passed_with_source is False
    assert verdict_with_source.character_match is None

    # Without source_photos, backward-compatible handling of character_match=None is preserved.
    llm_no_source = _RecordingLLM(omitted_verdict)
    passed_no_source, _ = reference_mod.audit_reference_sheet(
        sheet,
        manifest,
        judge=VisionJudge(llm_no_source),  # type: ignore[arg-type]
        character_id="lead",
        source_photos=None,
    )
    assert passed_no_source is True
