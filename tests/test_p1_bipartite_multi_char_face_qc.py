# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for PR-W2.2: multi-character bipartite face QC, head-count cap, and wardrobe matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from mvdirector.config import ProjectConfig
from mvdirector.models import (
    AssetKind,
    AssetState,
    AudioSlice,
    Character,
    CheckStatus,
    Framing,
    Manifest,
    ReferenceSet,
    SetDesign,
    Shot,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.qc.common import (
    _VISION_IDENTITY_MAX_IMAGES_PER_CALL,
    _best_bipartite_assignment,
    vision_identity_check,
)
from mvdirector.qc.faces import Face, IdentityReference
from mvdirector.qc.image import ImageQC
from mvdirector.qc.video import VideoQC
from mvdirector.qc.vision import (
    FaceIdentityMatrixRow,
    FaceIdentityMatrixVerdict,
    VisionJudge,
    VisionVerdict,
)


def _make_img(path: Path, color: tuple[int, int, int] = (80, 90, 100)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (512, 512), color).save(path)
    return path


def _face(
    height_px: int,
    *,
    frame_h: int = 704,
    x: int = 100,
    confidence: float | None = 0.95,
) -> Face:
    y1 = 80
    return Face(
        height_fraction=height_px / frame_h,
        embedding=None,
        bbox=(x, y1, x + int(height_px * 0.8), y1 + height_px),
        confidence=confidence,
    )


class _ScriptedMatrixLLM:
    def __init__(self, matrix_batches: list[list[list[float]]]) -> None:
        self._batches = list(matrix_batches)
        self.calls: list[list[dict[str, Any]]] = []

    def complete_json(self, *, system: str, content: list[dict[str, Any]], schema: Any) -> Any:
        if schema is FaceIdentityMatrixVerdict:
            self.calls.append(content)
            rows_scores = self._batches.pop(0)
            return FaceIdentityMatrixVerdict(
                rows=[FaceIdentityMatrixRow(scores=row, reason=f"row={row}") for row in rows_scores]
            )
        return VisionVerdict(spec_match=0.9, artifact_free=0.9, character_match=0.9)


class _FixedFaces:
    def __init__(self, per_call: list[list[Face]]) -> None:
        self._per_call = list(per_call)
        self._idx = 0

    def faces(self, image: np.ndarray) -> list[Face]:
        del image
        if self._idx < len(self._per_call):
            out = self._per_call[self._idx]
            self._idx += 1
            return out
        return self._per_call[-1] if self._per_call else []


def _trio_manifest(tmp_path: Path) -> Manifest:
    chars: dict[str, Character] = {}
    for cid, name, wardrobe in (
        ("vocal_a", "Singer Alpha", "crimson leather jacket over black shirt"),
        ("vocal_b", "Singer Beta", "emerald velvet suit with gold lapel pin"),
        ("vocal_c", "Singer Gamma", "ivory trench coat with navy scarf"),
    ):
        panels = {}
        for panel_name in ("face", "front", "three_quarter"):
            rel = f"assets/reference/{cid}_{panel_name}.png"
            _make_img(tmp_path / rel)
            panels[panel_name] = rel
        chars[cid] = Character(
            name=name,
            appearance=f"Distinct performer {name}.",
            invariants=f"Signature look for {name}.",
            wardrobe=[WardrobeState(id="base", description=wardrobe)],
            references={"base": ReferenceSet(sheet=panels["front"], panels=panels)},
        )
    return Manifest(
        title="Ensemble Track",
        duration=10.0,
        fps=24,
        character=chars["vocal_a"],
        characters=chars,
        visual_bible=VisualBible(
            style="cinematic live action",
            settings=[SetDesign(name="Studio", description="warm acoustic studio room")],
        ),
    )


def _group_shot(
    *,
    characters: list[str],
    singers: list[str] | None = None,
    still_prompt: str = "Medium shot of performers singing together in the studio.",
    framing: Framing = Framing.MEDIUM,
    shot_type: ShotType = ShotType.LIPSYNC,
) -> Shot:
    return Shot(
        id="s010",
        index=9,
        start=0.0,
        end=3.0,
        type=shot_type,
        framing=framing,
        section="Chorus",
        setting="Studio",
        character=characters[0] if characters else None,
        characters=characters,
        singers=singers if singers is not None else characters,
        still_prompt=still_prompt,
        motion_prompt="Performers sing to the camera.",
        audio_slice=AudioSlice(path="a.wav", start=0.0, end=3.25, head_handle=0.0),
        num_frames=81,
        still=AssetState(attempts_allowed=4),
        video=AssetState(attempts_allowed=4),
    )


def test_bipartite_assignment_catches_duplicate_lead_and_stranger_swap() -> None:
    # Duplicate Char 1 (both faces match Char 0 only, nobody matches Char 1).
    bottleneck, _ = _best_bipartite_assignment([[0.95, 0.12], [0.92, 0.15]])
    assert bottleneck == pytest.approx(0.15)

    # Stranger swap (face 0 matches Char 0, face 1 matches neither).
    bottleneck_swap, _ = _best_bipartite_assignment([[0.94, 0.10], [0.12, 0.18]])
    assert bottleneck_swap == pytest.approx(0.18)

    # Clean swapped order (face 0 is Char 1, face 1 is Char 0) passes 1-to-1 matching.
    bottleneck_ok, pairs = _best_bipartite_assignment([[0.10, 0.91], [0.89, 0.08]])
    assert bottleneck_ok == pytest.approx(0.89)
    assert len(pairs) == 2


def test_multi_char_vision_identity_single_batched_call_and_per_frame_bipartite(
    tmp_path: Path,
) -> None:
    refs_a = [_make_img(tmp_path / f"a_{p}.png") for p in ("face", "front", "three_quarter")]
    refs_b = [_make_img(tmp_path / f"b_{p}.png") for p in ("face", "front", "three_quarter")]
    refs_c = [_make_img(tmp_path / f"c_{p}.png") for p in ("face", "front", "three_quarter")]
    identity = IdentityReference(
        None,
        refs_a,
        character_references=[("Alpha", refs_a), ("Beta", refs_b), ("Gamma", refs_c)],
    )
    frame = np.zeros((704, 1280, 3), dtype=np.uint8)
    faces = [_face(180, x=100), _face(175, x=500), _face(170, x=900)]

    # 1. All 3 characters matched 1-to-1 in ONE batched VLM call (3*3 refs + 3 crops = 12 <= 16).
    llm_ok = _ScriptedMatrixLLM([[[0.92, 0.08, 0.05], [0.06, 0.89, 0.10], [0.05, 0.09, 0.87]]])
    res_ok = vision_identity_check(
        VisionJudge(llm_ok),  # type: ignore[arg-type]
        [(frame, faces)],
        identity,
        min_face_px=100,
        hard_min=0.50,
        good=0.80,
    )
    assert res_ok.status is CheckStatus.PASSED
    assert len(llm_ok.calls) == 1
    assert res_ok.metrics["vision_identity"] == pytest.approx(0.87)
    assert res_ok.metrics["characters_checked"] == 3.0

    # 2. Duplicate Alpha (two Alphas + Gamma, missing Beta) FAILS hard!
    llm_dup = _ScriptedMatrixLLM([[[0.94, 0.10, 0.05], [0.91, 0.14, 0.06], [0.05, 0.08, 0.90]]])
    res_dup = vision_identity_check(
        VisionJudge(llm_dup),  # type: ignore[arg-type]
        [(frame, faces)],
        identity,
        min_face_px=100,
        hard_min=0.50,
        good=0.80,
    )
    assert res_dup.status is CheckStatus.FAILED and res_dup.hard
    assert "Beta" in res_dup.detail

    # 3. Per-frame isolation: duplicate lead in frame 1 and missing lead in frame 2 MUST NOT
    # cancel each other out across frames; median of [0.12, 0.15] fails hard.
    llm_frames = _ScriptedMatrixLLM(
        [
            [
                [0.95, 0.12, 0.05],
                [0.91, 0.10, 0.04],
                [0.05, 0.06, 0.92],
                [0.15, 0.93, 0.04],
                [0.11, 0.90, 0.05],
                [0.05, 0.07, 0.91],
            ]
        ]
    )
    res_frames = vision_identity_check(
        VisionJudge(llm_frames),  # type: ignore[arg-type]
        [(frame, faces), (frame, faces)],
        identity,
        min_face_px=100,
        hard_min=0.50,
        good=0.80,
    )
    assert res_frames.status is CheckStatus.FAILED and res_frames.hard
    assert res_frames.metrics["vision_identity"] == pytest.approx(0.135)


def test_multi_char_vision_identity_respects_per_request_image_cap(tmp_path: Path) -> None:
    refs_a = [_make_img(tmp_path / f"a_{p}.png") for p in ("face", "front", "three_quarter")]
    refs_b = [_make_img(tmp_path / f"b_{p}.png") for p in ("face", "front", "three_quarter")]
    refs_c = [_make_img(tmp_path / f"c_{p}.png") for p in ("face", "front", "three_quarter")]
    identity = IdentityReference(
        None,
        refs_a,
        character_references=[("Alpha", refs_a), ("Beta", refs_b), ("Gamma", refs_c)],
    )
    frame = np.zeros((704, 1280, 3), dtype=np.uint8)
    four_faces = [_face(180, x=50), _face(175, x=350), _face(170, x=650), _face(165, x=950)]
    # 3 frames x 4 faces = 12 crops; with 3 chars x 3 refs = 9 refs, total 21 > 16 cap.
    # Chunking splits cleanly into 2 calls (7 crops + 5 crops) so every call has <= 16 images.
    good_frame = [[0.92, 0.1, 0.1], [0.1, 0.91, 0.1], [0.1, 0.1, 0.88], [0.05, 0.05, 0.05]]
    all_rows = good_frame * 3
    llm = _ScriptedMatrixLLM([all_rows[:7], all_rows[7:]])
    res = vision_identity_check(
        VisionJudge(llm),  # type: ignore[arg-type]
        [(frame, four_faces), (frame, four_faces), (frame, four_faces)],
        identity,
        min_face_px=100,
        hard_min=0.50,
        good=0.80,
    )
    assert res.status is CheckStatus.PASSED
    assert len(llm.calls) == 2
    for call_content in llm.calls:
        num_images = sum(1 for block in call_content if block.get("type") == "image")
        assert num_images <= _VISION_IDENTITY_MAX_IMAGES_PER_CALL


def test_non_biometric_head_count_upper_bound_fails_extra_foreground_person_but_ignores_posters(
    tmp_path: Path,
) -> None:
    manifest = _trio_manifest(tmp_path)
    still = _make_img(tmp_path / "still.png")
    Image.new("RGB", (1280, 704), (60, 70, 80)).save(still)
    config = ProjectConfig()
    config.qc.vision_identity = False  # Works strictly WITHOUT biometric consent!
    config.qc.vision_enabled = False
    shot = _group_shot(characters=["vocal_a", "vocal_b"], singers=["vocal_a", "vocal_b"])

    # 3 prominent foreground faces when shot specifies 2 performers -> hard fail face_present!
    three_prominent = [
        _face(160, x=150, confidence=0.95),
        _face(155, x=550, confidence=0.94),
        _face(150, x=920, confidence=0.92),
    ]
    report_extra = ImageQC(config.qc, config.video, _FixedFaces([three_prominent]), None).evaluate(
        still, shot, manifest, None
    )
    fp_extra = next(c for c in report_extra.checks if c.name == "face_present")
    assert fp_extra.status is CheckStatus.FAILED and fp_extra.hard
    assert fp_extra.metrics["detected_prominent_faces"] == 3.0
    assert fp_extra.metrics["expected_visible_faces"] == 2.0

    # 2 prominent faces + 1 tiny background poster face (25px) -> does NOT false-fail!
    two_plus_poster = [
        _face(160, x=150, confidence=0.95),
        _face(155, x=550, confidence=0.94),
        _face(25, x=1050, confidence=0.85),
    ]
    report_poster = ImageQC(config.qc, config.video, _FixedFaces([two_plus_poster]), None).evaluate(
        still, shot, manifest, None
    )
    fp_poster = next(c for c in report_poster.checks if c.name == "face_present")
    assert fp_poster.status is CheckStatus.PASSED

    # Explicit crowd shot with 4 faces -> exempt, does NOT false-fail!
    crowd_shot = _group_shot(
        characters=["vocal_a", "vocal_b"],
        singers=["vocal_a", "vocal_b"],
        still_prompt="Medium shot of Singer Alpha and Singer Beta surrounded by a cheering crowd.",
    )
    report_crowd = ImageQC(config.qc, config.video, _FixedFaces([three_prominent]), None).evaluate(
        still, crowd_shot, manifest, None
    )
    fp_crowd = next(c for c in report_crowd.checks if c.name == "face_present")
    assert fp_crowd.status is CheckStatus.PASSED


def test_wardrobe_binding_matrix_emitted_in_vision_spec_for_multi_char_shots(
    tmp_path: Path,
) -> None:
    manifest = _trio_manifest(tmp_path)
    shot = _group_shot(characters=["vocal_a", "vocal_b", "vocal_c"])
    spec = VisionJudge.specification(shot, manifest, kind=AssetKind.STILL)
    assert "Per-character wardrobe binding matrix:" in spec
    assert "Singer Alpha -> crimson leather jacket" in spec
    assert "Singer Beta -> emerald velvet suit" in spec
    assert "Singer Gamma -> ivory trench coat" in spec
    assert "character_match (<= 0.45)" in spec

    # Delta mode on approved Frame 1 scopes wardrobe-binding checks strictly to frames 2 -> N.
    shot_approved = shot.model_copy(
        update={"still": shot.still.model_copy(update={"reviewer_approved": True})}
    )
    spec_video = VisionJudge.specification(shot_approved, manifest, kind=AssetKind.VIDEO)
    assert "Temporal per-character wardrobe binding (frames 2 -> N only):" in spec_video


def test_video_vision_identity_samples_falls_back_to_interior_backup_frames_excluding_frame0() -> (
    None
):
    config = ProjectConfig()
    config.qc.video.vision_identity_frames = 2
    # 10 frames: primary interior indices (3, 6) return [] (turned away), Frame 0 has a face that
    # MUST be ignored (approved input still!), while interior backup frames 4 & 8 are selected.
    f_visible = _face(90, frame_h=288, x=120)
    per_frame_faces: dict[int, list[Face]] = {0: [f_visible], 4: [f_visible], 8: [f_visible]}

    class _IndexFaces:
        def faces(self, image: np.ndarray) -> list[Face]:
            idx = int(image[0, 0, 0])
            return per_frame_faces.get(idx, [])

    frames = [np.full((288, 512, 3), i, dtype=np.uint8) for i in range(10)]
    gate = VideoQC(config.qc, config.video, _IndexFaces(), None, None)
    samples = gate._vision_identity_samples(frames)
    assert len(samples) == 2
    indices = [int(frame[0, 0, 0]) for frame, _ in samples]
    assert 0 not in indices
    assert indices == [4, 8]


def test_runner_identity_for_populates_all_visible_and_singing_chars_keeping_paths_lead_only(
    tmp_path: Path,
) -> None:
    from mvdirector.generation.runner import ShotRunner

    manifest = _trio_manifest(tmp_path)
    # Also verify H4: vocal_c listed only in singers is still unioned into character_references!
    shot = _group_shot(characters=["vocal_a", "vocal_b"], singers=["vocal_a", "vocal_b", "vocal_c"])

    class _FakeProject:
        def path(self, rel: str) -> Path:
            return tmp_path / rel

    class _FakeGates:
        face_analyzer = object()
        remote_local_qc_active = False

    runner = ShotRunner.__new__(ShotRunner)
    runner._manifest = manifest
    runner._project = _FakeProject()  # type: ignore[assignment]
    runner._gates = _FakeGates()  # type: ignore[assignment]
    runner._identities = {}
    runner._warned = set()
    import threading

    runner._state_lock = threading.Lock()

    identity = runner._identity_for(shot)
    assert identity is not None
    assert identity.is_multi_character is True
    assert [label for label, _ in identity.character_references] == [
        "Singer Alpha",
        "Singer Beta",
        "Singer Gamma",
    ]
    assert all(len(paths) == 3 for _, paths in identity.character_references)
    # H1: .paths remains lead-only (3 panels) so remote InsightFace embeddings aren't corrupted!
    assert len(identity.paths) == 3


def test_partial_frame_cannot_rescue_full_cast_swap_and_singers_union_avoids_contradiction(
    tmp_path: Path,
) -> None:
    manifest = _trio_manifest(tmp_path)
    refs_a = [_make_img(tmp_path / f"pa_{p}.png") for p in ("face", "front", "three_quarter")]
    refs_b = [_make_img(tmp_path / f"pb_{p}.png") for p in ("face", "front", "three_quarter")]
    identity = IdentityReference(
        None, refs_a, character_references=[("Alpha", refs_a), ("Beta", refs_b)]
    )
    frame = np.zeros((704, 1280, 3), dtype=np.uint8)
    two_faces = [_face(180, x=150), _face(175, x=650)]
    one_face = [_face(180, x=150)]
    # H3: Frame 0 has both faces (Alpha=0.95, Stranger=0.15 -> fail); Frame 1 has 1 face.
    # Partial Frame 1 MUST NOT rescue full-cast Frame 0's stranger swap!
    llm = _ScriptedMatrixLLM([[[0.95, 0.10], [0.12, 0.15], [0.95, 0.10]]])
    res = vision_identity_check(
        VisionJudge(llm),  # type: ignore[arg-type]
        [(frame, two_faces), (frame, one_face)],
        identity,
        min_face_px=100,
        hard_min=0.50,
        good=0.80,
    )
    assert res.status is CheckStatus.FAILED and res.hard
    assert res.metrics["vision_identity"] == pytest.approx(0.15)
    assert res.metrics["full_cast_frames"] == 1.0

    # H4: Duet shot with characters=["vocal_a"], singers=["vocal_a", "vocal_b"] must allow 2 faces.
    still = _make_img(tmp_path / "duet.png")
    Image.new("RGB", (1280, 704), (60, 70, 80)).save(still)
    config = ProjectConfig()
    config.qc.vision_identity = False
    config.qc.vision_enabled = False
    duet_shot = _group_shot(characters=["vocal_a"], singers=["vocal_a", "vocal_b"])
    report = ImageQC(config.qc, config.video, _FixedFaces([two_faces]), None).evaluate(
        still, duet_shot, manifest, None
    )
    fp = next(c for c in report.checks if c.name == "face_present")
    assert fp.status is CheckStatus.PASSED

    # M4: Non-finite NaN score matrix raises ValueError cleanly (no infinite loop).
    with pytest.raises(ValueError, match="finite"):
        _best_bipartite_assignment([[float("nan"), 0.5], [0.5, 0.9]])
