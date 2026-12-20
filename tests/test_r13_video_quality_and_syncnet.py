# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for video-quality, SyncNet CPU, and QC guards."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

from mvdirector.config import QCConfig, RetryConfig, VideoConfig, VideoQCConfig
from mvdirector.models import (
    Analysis,
    AssetKind,
    AssetState,
    AssetStatus,
    Attempt,
    AudioSlice,
    CheckResult,
    CheckStatus,
    Framing,
    LyricLine,
    Manifest,
    PropDesign,
    QCReport,
    RetryStrategy,
    ReviewDecision,
    SectionBeat,
    SetDesign,
    Shot,
    ShotType,
    SongInterpretation,
    TimeSpan,
    VisualBible,
)
from mvdirector.planning import planner, prompts
from mvdirector.qc import syncnet, vision
from mvdirector.qc.faces import Face
from mvdirector.qc.video import VideoQC
from mvdirector.retry import RetryPolicy
from mvdirector.review import policy as review_policy


def _make_shot(**overrides: Any) -> Shot:
    defaults: dict[str, Any] = {
        "id": "s001",
        "index": 0,
        "section": "Verse 1",
        "start": 0.0,
        "end": 3.0,
        "type": ShotType.LIPSYNC,
        "framing": Framing.CLOSE_UP,
        "setting": "Room",
        "audio_slice": AudioSlice(
            path="assets/audio_slices/s001.wav",
            start=0.0,
            end=3.0,
            head_handle=0.0,
        ),
        "num_frames": 73,
    }
    defaults.update(overrides)
    return Shot(**defaults)


# --------------------------------------------------------------------------- 1. Locomotion nouns


@pytest.mark.parametrize(
    "motion",
    [
        "Shoulders grooving with the march, eyes steady with quiet pride.",
        "Breath settling as the march passes behind him.",
        "She reflects softly after a long walk, eyes calm on lens.",
        "Holds poised after the quiet retreat, subtle breathing.",
        "Leans in slightly with each measured stride of the drumbeat.",
    ],
)
def test_stationary_lipsync_preserves_locomotion_nouns(motion: str) -> None:
    out = prompts.constrain_stationary_lipsync_motion(motion)
    assert "sways subtly in place" not in out.lower()
    assert "swaying subtly in place" not in out.lower()
    assert out.endswith("Steady locked-off camera.")


@pytest.mark.parametrize(
    "motion",
    [
        "He marches down the boulevard while singing toward camera.",
        "She walks briskly across the loft as the lens tracks backward.",
        "They run forward down the neon alley.",
    ],
)
def test_stationary_lipsync_still_constrains_locomotion_verbs(motion: str) -> None:
    out = prompts.constrain_stationary_lipsync_motion(motion)
    assert not prompts.has_camera_or_subject_travel(out)
    assert out.endswith("Steady locked-off camera.")


# --------------------------------------------------------------------------- 2. Vehicle regex


def test_set_mentions_vehicle_matches_singular_and_plural_bus() -> None:
    assert prompts.set_mentions_vehicle("Sunlit Street", "A vintage city bus parked at the curb.")
    assert prompts.set_mentions_vehicle("Depot", "Row of empty school buses.")
    assert not prompts.set_mentions_vehicle("Brick Rooftop", "Wet tar roof with brick chimneys.")


# --------------------------------------------------------------------------- 3. Possessive hands


@pytest.mark.parametrize(
    "prompt",
    [
        "The pianist's hands press weathered ivory keys under warm lamp light.",
        "Her calloused fingers grip tarnished brass strings over an oak drum head.",
        "His ringed palms lift a ceramic cup from the sunlit counter.",
        "Two bare hands fold crisp linen beside a brass lantern.",
    ],
)
def test_is_hands_detail_prompt_recognizes_possessive_subject_leads(prompt: str) -> None:
    assert prompts.is_hands_detail_prompt(prompt) is True


@pytest.mark.parametrize(
    "prompt",
    [
        "Her hands rise near her face while her eyes lock onto the lens.",
        "The singer's hands clap in rhythm as he grins broadly into camera.",
        "The violinist's hands bow a cello while his jaw sets in quiet focus.",
        "Medium shot of the vocalist standing beside a microphone.",
    ],
)
def test_is_hands_detail_prompt_rejects_prompts_with_facial_cues(prompt: str) -> None:
    assert prompts.is_hands_detail_prompt(prompt) is False


# --------------------------------------------------------------------------- 4. Wordless lipsync


def test_reconcile_lyricless_lipsync_demotes_wordless_choir_silent_pose() -> None:
    analysis = Analysis(
        duration=40.0,
        tempo_bpm=96.0,
        beats=[0.5 * i for i in range(80)],
        bars=[2.0 * i for i in range(20)],
        bar_intensity=[0.6] * 20,
        # Background choir vocalize creates vocal_windows energy, but aligned lyrics stop at 15s.
        vocal_windows=[TimeSpan(start=2.0, end=25.0)],
        lyric_lines=[
            LyricLine(text="Lead lyric phrase", start=2.0, end=15.0, timing_source="aligned")
        ],
    )
    wordless_pose = _make_shot(
        id="s054",
        section="Final Chorus",
        start=18.0,
        end=21.0,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        setting="Bridge",
        lyrics="",
        still_prompt="Performer holds planted in the left third, jaw set, eyes locked forward.",
        motion_prompt="He nods firmly on each snare hit, shoulders grooving with quiet pride.",
    )
    assert (
        planner.reconcile_lyricless_lipsync_shot(
            wordless_pose, analysis=analysis, has_other_lipsync=True
        )
        is True
    )
    assert wordless_pose.type is ShotType.PERFORMANCE
    assert wordless_pose.lock_mouth is True

    # Negative boundary: overlapping aligned lyric stays LIPSYNC even if shot.lyrics was cleared.
    overlapping = _make_shot(
        id="s055",
        section="Final Chorus",
        start=5.0,
        end=8.0,
        type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        setting="Bridge",
        lyrics="",
        still_prompt="Performer holds planted, jaw set, eyes locked forward.",
        motion_prompt="He nods firmly on each snare hit.",
    )
    assert (
        planner.reconcile_lyricless_lipsync_shot(
            overlapping, analysis=analysis, has_other_lipsync=True
        )
        is False
    )
    assert overlapping.type is ShotType.LIPSYNC


# --------------------------------------------------------------------------- 5. Grounded cutaways


def test_apply_rule_based_cutaway_grounded_motion_collective_and_prop_dedup() -> None:
    bible = VisualBible(
        style="grounded 35mm documentary",
        interpretation=SongInterpretation(
            section_beats=[
                SectionBeat(section="Verse 1", emotion="focused", visual_beat="Study desk"),
                SectionBeat(section="Outro", emotion="continuity", visual_beat="Passing cadence"),
            ]
        ),
        settings=[
            SetDesign(name="Study Hall", description="Sunlit oak library hall."),
            SetDesign(name="Steel Bridge", description="Riveted steel arch bridge at sunset."),
        ],
        props=[
            PropDesign(
                id="journal", name="Leather journal", description="Plain weathered leather."
            ),
            PropDesign(id="snare", name="Brass snare", description="Worn brass marching snare."),
        ],
    )

    shot_a = _make_shot(
        id="s011",
        section="Verse 1",
        start=40.0,
        end=43.0,
        type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        setting="Study Hall",
        intensity=0.9,
        props=["journal"],
    )
    planner.apply_rule_based_cutaway(shot_a, bible, allow_bible_prop_lookup=True)
    assert shot_a.props == ["journal"]
    assert "environmental elements" not in shot_a.motion_prompt.lower()
    assert "uninhabited space" in shot_a.motion_prompt.lower()

    shot_b = _make_shot(
        id="s012",
        section="Verse 1",
        start=43.0,
        end=46.0,
        type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        setting="Study Hall",
        intensity=0.9,
        props=["journal"],
    )
    planner.apply_rule_based_cutaway(
        shot_b,
        bible,
        allow_bible_prop_lookup=True,
        avoid_prop_ids=["journal"],
    )
    assert shot_b.props != ["journal"]

    # Collective atmosphere inferred from original shot text is preserved instead of uninhabited.
    shot_crowd = _make_shot(
        id="s063",
        section="Outro",
        start=190.0,
        end=193.0,
        type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        setting="Steel Bridge",
        intensity=0.6,
        still_prompt="Anonymous backlit marchers crossing the walkway behind the brass snare.",
        motion_prompt="Distant marchers stepping forward in unison.",
        props=["snare"],
    )
    planner.apply_rule_based_cutaway(shot_crowd, bible, allow_bible_prop_lookup=True)
    assert "uninhabited" not in shot_crowd.still_prompt.lower()
    assert "anonymous" in shot_crowd.still_prompt.lower()


# ------------------------------------------------------------------ 6. SyncNet caching & stride


class _StubFaceAnalyzer:
    def faces(self, frame: np.ndarray) -> list[Face]:
        return [Face(bbox=(40, 40, 140, 140), confidence=0.99, height_fraction=0.55)]


class _FakeSyncNetTorchScorer(syncnet.StableSyncNetScorer):
    """Subclass bypassing checkpoint loading while exercising real prepare/score_all caching."""

    visual_calls: int
    audio_calls: int
    visual_windows_seen: int
    audio_windows_seen: int

    @classmethod
    def build(cls, *, device: str = "cpu") -> _FakeSyncNetTorchScorer:
        """Construct without ``StableSyncNetScorer.__init__`` (which loads a real checkpoint)."""
        self = cls.__new__(cls)
        self._batch_size = 16
        self._closed = False
        self._lock = syncnet.threading.Lock()
        self._owns_faces = False
        self._faces = _StubFaceAnalyzer()  # type: ignore[assignment]
        self._encoder = None
        self._torch = None
        self._device = device
        self._model = object()
        self._model_key = None
        self.visual_calls = 0
        self.audio_calls = 0
        self.visual_windows_seen = 0
        self.audio_windows_seen = 0
        return self

    @staticmethod
    def _synthetic_embeds(count: int) -> np.ndarray:
        rng = np.random.default_rng(12345)
        raw = rng.standard_normal((count, 16)).astype(np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        return raw / np.maximum(norms, 1e-6)

    def _encode_visual_from_crops(
        self,
        crops: list[np.ndarray],
        n_windows: int,
        *,
        window_indices: Any = None,
    ) -> np.ndarray:
        self.visual_calls += 1
        indices = list(range(n_windows)) if window_indices is None else list(window_indices)
        self.visual_windows_seen += len(indices)
        return self._synthetic_embeds(len(indices))

    def _encode_audio(self, audio_windows: np.ndarray) -> np.ndarray:
        self.audio_calls += 1
        self.audio_windows_seen += len(audio_windows)
        return self._synthetic_embeds(len(audio_windows))


def test_syncnet_caches_audio_embeds_across_decoy_shifts_and_strides_long_cpu_clips(
    tmp_path: Path,
) -> None:
    # 210 frames at 25 fps (~8.4s -> 195 sliding windows > 125 threshold on CPU -> stride 2).
    fps = 25.0
    n_frames = 210
    frames = [np.zeros((180, 180, 3), dtype=np.uint8) for _ in range(n_frames)]
    sr = 16000
    t = np.linspace(0.0, n_frames / fps, int(sr * n_frames / fps), dtype=np.float32)
    samples = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    audio_path = tmp_path / "slice.wav"
    sf.write(str(audio_path), samples, sr)

    scorer = _FakeSyncNetTorchScorer.build(device="cpu")
    qc = VideoQC(
        QCConfig(
            lipsync_backend="stable_syncnet",
            video=VideoQCConfig(lipsync_decoy_shifts=[0.6, 0.9, 1.2, 1.5]),
        ),
        VideoConfig(),
        None,
        None,
        None,
        lipsync_scorer=scorer,
    )
    shot = _make_shot(id="s035", section="Bridge", start=0.0, end=8.0)
    manifest = Manifest(title="T", duration=10.0, fps=24, shots=[shot])

    checks = qc._lipsync_checks(frames, fps, shot, manifest, audio_path)
    sync_check = next(c for c in checks if c.name == "lipsync")
    assert sync_check.status is CheckStatus.PASSED
    assert sync_check.metrics["decoy_margin"] > 0.1
    # 1 visual pass + 1 audio pass total (NOT 5 audio passes for 4 decoys),
    # and stride 2 halved 195 windows down to 98 windows on CPU.
    assert scorer.visual_calls == 1
    assert scorer.audio_calls == 1
    assert scorer.visual_windows_seen == 98
    assert scorer.audio_windows_seen == 98


def test_syncnet_short_clip_keeps_stride_one() -> None:
    fps = 25.0
    frames = [np.zeros((180, 180, 3), dtype=np.uint8) for _ in range(60)]  # 45 windows <= 125
    scorer = _FakeSyncNetTorchScorer.build(device="cpu")
    prepared = scorer.prepare_visual_features(frames, fps, max_faces=1)
    assert prepared["window_stride"] == 1
    assert scorer.visual_windows_seen == 45


# ------------------------------------------------------------------ 7. Intentional darkening


def test_color_exposure_drift_waives_shadow_sweep_and_fall_into_darkness() -> None:
    qc = VideoQC(QCConfig(), VideoConfig(), None, None, None)
    bright = np.full((64, 64, 3), 180, dtype=np.uint8)
    dark = np.full((64, 64, 3), 40, dtype=np.uint8)
    frames = [bright, bright, dark, dark, dark]

    intentional = _make_shot(
        id="s034",
        section="Chorus",
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        setting="Street",
        motion_prompt=(
            "He pivots and walks off as long shadows sweep past him and fall into darkness."
        ),
    )
    res_ok = qc._color_exposure_drift_check(frames, intentional)
    assert res_ok is not None and res_ok.status is CheckStatus.PASSED

    unintentional = _make_shot(
        id="s035",
        section="Chorus",
        type=ShotType.PERFORMANCE,
        framing=Framing.WIDE,
        setting="Street",
        motion_prompt="He walks steadily down a dim hallway under constant fluorescent tubes.",
    )
    res_fail = qc._color_exposure_drift_check(frames, unintentional)
    assert res_fail is not None and res_fail.status is CheckStatus.FAILED


# ------------------------------------------------------------------ 8. Manual redo & approve


def test_retry_policy_preserves_user_edited_prompt_on_generic_redo_note() -> None:
    llm = MagicMock()
    policy = RetryPolicy(RetryConfig(), project_seed=42, llm=llm)
    edited_prompt = "Locked camera, calm resolute singing, unchanged street background."
    shot = _make_shot(
        id="s017",
        section="Chorus",
        setting="Street",
        motion_prompt=edited_prompt,
        video=AssetState(
            status=AssetStatus.PENDING,
            attempts_allowed=5,
            strategy_reset_through=3,
            director_note="Regenerate video clip per reviewer request.",
            attempts=[
                Attempt(
                    number=i,
                    strategy=RetryStrategy.INITIAL,
                    seed=i,
                    prompt="old prompt",
                    qc=QCReport(
                        passed=False,
                        score=0.5,
                        checks=[
                            CheckResult(
                                name="vision_spec",
                                status=CheckStatus.FAILED,
                                score=0.4,
                                detail="background drift",
                            )
                        ],
                    ),
                )
                for i in (1, 2, 3)
            ],
        ),
    )

    plan = policy.prepare(shot, AssetKind.VIDEO)
    assert plan.strategy is RetryStrategy.NEW_SEED
    assert shot.video.prompt_override is None
    assert shot.video.director_note is None
    llm.complete_json.assert_not_called()

    # Negative boundary: explicit creative feedback STILL triggers REWRITE_PROMPT.
    shot.video.director_note = "Keep his eyes locked steadily on the camera."
    plan2 = policy.preview_plan(shot, AssetKind.VIDEO)
    assert plan2.strategy is RetryStrategy.REWRITE_PROMPT


def test_strict_background_lock_avoids_negative_vehicles_trigger() -> None:
    locked = prompts.strict_background_lock_for("Steady locked-off camera.")
    assert locked.startswith("Strict background lock:")
    assert "vehicles" not in locked.lower()


def test_review_approve_marks_exhausted_video_accepted_by_reviewer() -> None:
    shot = _make_shot(
        id="s017",
        section="Chorus",
        setting="Street",
        video=AssetState(
            status=AssetStatus.EXHAUSTED,
            selected_attempt=4,
            accepted_by_reviewer=False,
            attempts=[Attempt(number=4, strategy=RetryStrategy.REWRITE_PROMPT, seed=9, prompt="p")],
        ),
    )
    manifest = Manifest(title="T", duration=10.0, fps=24, shots=[shot])
    review_policy.approve(manifest, "s017")
    assert shot.review.decision is ReviewDecision.APPROVED
    assert shot.video.accepted_by_reviewer is True


# ------------------------------------------------------------------ 9. Prompt & QC rubric checks


def test_prompt_and_vision_rubric_contracts_include_footing_shoulder_and_scribble_guards() -> None:
    bible_norm = " ".join(prompts.BIBLE_SYSTEM.lower().split())
    shots_norm = " ".join(prompts.SHOTS_SYSTEM.lower().split())
    forensic_norm = " ".join(vision._FORENSIC_TELLS_RUBRIC.lower().split())
    scope_norm = " ".join(vision._VIDEO_SCOPE_NOTE.lower().split())
    assert "child-like scribbles" in bible_norm
    assert "beside railings or parapets" in shots_norm
    assert "beside the lead's shoulder" in shots_norm
    assert "on top of a narrow railing" in forensic_norm
    assert "perched on a character's shoulder" in forensic_norm
    assert "even on 1-2 frames" in scope_norm


# ------------------------------------------------------------------ QA audit regressions


@pytest.mark.parametrize(
    "motion",
    [
        "He takes a long walk toward camera while singing.",
        "She breaks into a run down the hallway.",
        "The singer sets off on a slow march toward the lens.",
        "He leads the march down the boulevard, singing.",
        "She goes for a walk across the rooftop, singing softly.",
    ],
)
def test_locomotion_nouns_that_stage_subject_travel_are_still_constrained(motion: str) -> None:
    """Nominal exemption must not let a launched or pathed walk/run/march through."""
    assert prompts.has_camera_or_subject_travel(motion)
    out = prompts.constrain_stationary_lipsync_motion(motion)
    assert not prompts.has_camera_or_subject_travel(out)


def test_syncnet_cached_audio_embeds_are_only_rolled_for_the_same_audio() -> None:
    fps = 25.0
    frames = [np.zeros((180, 180, 3), dtype=np.uint8) for _ in range(80)]
    sr = 16000
    t = np.linspace(0.0, 80 / fps, int(sr * 80 / fps), dtype=np.float32)
    own = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    other = (0.25 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)

    scorer = _FakeSyncNetTorchScorer.build(device="cpu")
    prepared = scorer.prepare_visual_features(frames, fps, max_faces=1)
    scorer.score_all(frames, fps, own, sr, 0.3, prepared_visual=prepared)
    assert scorer.audio_calls == 1

    # Same track, shifted: roll the cache, no re-encode.
    scorer.score_all(frames, fps, own, sr, 0.3, prepared_visual=prepared, audio_shift_seconds=0.6)
    assert scorer.audio_calls == 1

    # Different track reusing the same visuals: must encode that track, not roll `own`.
    scorer.score_all(frames, fps, other, sr, 0.3, prepared_visual=prepared, audio_shift_seconds=0.6)
    assert scorer.audio_calls == 2
