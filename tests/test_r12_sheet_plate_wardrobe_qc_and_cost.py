# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized regression tests for sheets, empty plates, wardrobe drift, QC, and cost hooks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from mvdirector.config import QCConfig, VideoConfig
from mvdirector.generation.runner import ShotRunner
from mvdirector.models import (
    AssetKind,
    Attempt,
    AudioSlice,
    Character,
    CheckResult,
    CheckStatus,
    FaceVisibilityMode,
    Framing,
    Manifest,
    PropDesign,
    QCReport,
    RetryStrategy,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import prompt_lint, prompt_repair, prompts
from mvdirector.planning.telemetry import PromptQualityEvent
from mvdirector.qc import vision as qc_vision
from mvdirector.qc.faces import Face
from mvdirector.qc.image import ImageQC
from mvdirector.qc.vision import VisionVerdict


def _make_shot(
    sid: str,
    *,
    index: int = 1,
    section: str = "Verse 1",
    start: float = 0.0,
    end: float = 4.0,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.MEDIUM_CLOSE,
    **kwargs: Any,
) -> Shot:
    return Shot(
        id=sid,
        index=index,
        section=section,
        start=start,
        end=end,
        audio_slice=AudioSlice(
            path=f"assets/audio_slices/{sid}.wav",
            start=start,
            end=end,
            head_handle=0.0,
        ),
        num_frames=73,
        type=shot_type,
        framing=framing,
        **kwargs,
    )


def _base_manifest(
    *,
    settings: list[SetDesign] | None = None,
    character: Character | None = None,
    characters: dict[str, Character] | None = None,
    shots: list[Shot] | None = None,
    props: list[PropDesign] | None = None,
) -> Manifest:
    return Manifest(
        title="Signal Horizon",
        duration=60.0,
        fps=24,
        visual_bible=VisualBible(
            style="35mm live-action cinema with crisp directional contrast.",
            palette="Warm ochre and cool slate blue.",
            lighting="Natural directional daylight.",
            settings=settings
            if settings is not None
            else [
                SetDesign(
                    name="Harbor Pier",
                    description="Exterior wooden pier overlooking calm morning water.",
                    lighting="Soft sunrise light across the bay.",
                    is_exterior=True,
                )
            ],
            props=props or [],
        ),
        character=character
        if character is not None
        else Character(
            name="Lead Singer",
            appearance="Original fictional woman in her late 20s with braided hair and amber eyes.",
            age="28",
            invariants="Silver hoop earrings, subtle brow scar, keep hand gestures below chin.",
            wardrobe=[
                WardrobeState(
                    id="shirt",
                    description="Crisp white linen button-down shirt and tailored black trousers.",
                ),
                WardrobeState(
                    id="coat",
                    description="Tailored charcoal wool overcoat buttoned over white linen shirt.",
                ),
            ],
        ),
        characters=characters or {},
        shots=shots or [],
    )


class TestTurnaroundSheetAndPlateGuards:
    def test_turnaround_prompts_require_hands_free_closeup_and_strip_gesture_invariants(
        self,
    ) -> None:
        import re

        m = _base_manifest()
        for layout in ("grid", "row"):
            sp = prompts.sheet_prompt(m, layout)
            assert "arms relaxed at sides, hands out of frame" in sp.lower()
            assert "no hands near face" not in sp.lower()
            assert not re.search(r"\bchin\b", sp, re.IGNORECASE)
            assert "silver hoop earrings" in sp.lower()
            assert "gestures" not in sp.lower()
            assert ".." not in sp

        state_sp = prompts.state_sheet_prompt(m, "coat", "row")
        assert "arms relaxed at sides, hands out of frame" in state_sp.lower()
        assert "no hands near face" not in state_sp.lower()
        assert not re.search(r"\bchin\b", state_sp, re.IGNORECASE)
        assert "gestures" not in state_sp.lower()
        assert ".." not in state_sp

        seed_sp = prompts.seed_sheet_prompt(m, "grid", include_grid_back=False)
        assert "arms relaxed at sides, hands out of frame" in seed_sp.lower()
        assert "no hands near face" not in seed_sp.lower()
        assert not re.search(r"\bchin\b", seed_sp, re.IGNORECASE)
        assert "gestures" not in seed_sp.lower()

        # Period-separated invariants must preserve physical details while dropping gestures.
        m_period = _base_manifest(
            character=Character(
                name="Lead Singer",
                appearance="Original fictional singer.",
                invariants="Silver ring on right hand. Keep hand gestures below chin.",
                wardrobe=[WardrobeState(id="base", description="Dark jacket.")],
            )
        )
        sp_period = prompts.sheet_prompt(m_period, "grid")
        assert "silver ring on right hand" in sp_period.lower()
        assert "gestures" not in sp_period.lower()
        assert not re.search(r"\bchin\b", sp_period, re.IGNORECASE)

        for layout in ("grid", "row"):
            issues = prompt_lint.lint_asset_prompts(m, sheet_layout=layout)
            rules = {i.rule for i in issues}
            assert "broken_scrubber_grammar" not in rules
            assert "sheet_missing_hands_free_closeup_cue" not in rules

        # Negative guardrail check: posture regex must not pass vacuously on studio expression
        # text or legacy negative phrasing.
        assert not prompt_lint._SHEET_HANDS_FREE_CLOSEUP_RE.search(
            "head-and-shoulders close-up portrait. Calm, neutral, relaxed facial expression."
        )
        assert not prompt_lint._SHEET_HANDS_FREE_CLOSEUP_RE.search(
            "head-and-shoulders close-up portrait (arms down, no hands near face or chin)"
        )

    @pytest.mark.parametrize(
        ("raw_desc", "expected_present", "expected_absent"),
        [
            (
                "Exterior wide brick avenue at midday with parked city buses; "
                "crowd marches toward camera.",
                "parked city buses",
                "crowd marches",
            ),
            (
                "Neon night market alley with wet cobblestones; "
                "shoppers and commuters stream past stalls.",
                "wet cobblestones",
                "stream past",
            ),
            (
                "Hillside two-lane asphalt road in dusk rain; walkers ascend toward the ridge.",
                "dusk rain",
                "walkers ascend",
            ),
            (
                "Rooftop terrace above downtown skyline. Dancers gather near the parapet.",
                "downtown skyline",
                "Dancers gather",
            ),
        ],
    )
    def test_plate_prompt_strips_active_people_clauses_across_genres(
        self,
        raw_desc: str,
        expected_present: str,
        expected_absent: str,
    ) -> None:
        m = _base_manifest(
            settings=[
                SetDesign(
                    name="Test Set",
                    description=raw_desc,
                    lighting="Overcast dusk skylight.",
                    is_exterior=True,
                )
            ]
        )
        assert prompts.has_people_clause_in_set_desc(raw_desc) is True
        pp = prompts.plate_prompt(m, "Test Set")
        assert expected_present.lower() in pp.lower()
        assert expected_absent.lower() not in pp.lower()
        assert ".." not in pp

        bible_rules = {i.rule for i in prompt_lint.lint_visual_bible(m)}
        assert "bible_set_description_contains_people" in bible_rules

    @pytest.mark.parametrize(
        "clean_desc",
        [
            "Sunlit stone plaza with an empty pedestrian bridge spanning a narrow canal.",
            "Concert hall balcony overlooking vacant audience seating and velvet curtains.",
            "Quiet brick chapel with polished oak pews, no congregation present.",
            "Abandoned commuter platform beside rusting steel tracks.",
        ],
    )
    def test_plate_people_filter_preserves_architectural_and_negated_phrases(
        self, clean_desc: str
    ) -> None:
        assert prompts.has_people_clause_in_set_desc(clean_desc) is False
        assert prompts.strip_people_clauses_from_plate_desc(clean_desc) == clean_desc.rstrip(".")

    def test_plate_strip_never_returns_empty_string(self) -> None:
        only_crowd = "A cheering crowd marches toward the stage"
        assert prompts.strip_people_clauses_from_plate_desc(only_crowd) == only_crowd


class TestWardrobeReconciliationAndPropFramingLint:
    def test_pass_a_reconciles_single_char_wardrobe_drift_across_genres(self) -> None:
        shots = [
            _make_shot(
                "s001",
                index=1,
                wardrobe="shirt",
                lyrics="Hold the line",
                still_prompt="Lead Singer planted at midday in her charcoal coat buttoned tight.",
                motion_prompt="Sings with steady resolve.",
            ),
            _make_shot(
                "s002",
                index=2,
                start=4.0,
                end=8.0,
                shot_type=ShotType.PERFORMANCE,
                framing=Framing.MEDIUM,
                wardrobe="shirt",
                still_prompt="Lead Singer lifting the charcoal overcoat off a wooden chair.",
                motion_prompt="Turns slowly toward the window.",
            ),
            _make_shot(
                "s003",
                index=3,
                start=8.0,
                end=12.0,
                wardrobe="shirt",
                lyrics="Clear morning",
                still_prompt="Lead Singer in her crisp white shirt without an overcoat.",
                motion_prompt="Delivers line calmly.",
            ),
            _make_shot(
                "s004",
                index=4,
                start=12.0,
                end=16.0,
                shot_type=ShotType.PERFORMANCE,
                framing=Framing.MEDIUM,
                wardrobe="shirt",
                still_prompt="Lead Singer puts on the charcoal coat by the doorway.",
                motion_prompt="Steps forward.",
            ),
        ]
        m = _base_manifest(shots=shots)
        initial = prompt_lint.lint_manifest_prompts(m)
        wardrobe_hits = [i.shot_id for i in initial.issues if i.rule == "wardrobe_look_mismatch"]
        assert wardrobe_hits == ["s001"]

        rep = prompt_repair.repair_manifest_prompts(m)
        assert "s001" in rep.pass_a_repaired_shot_ids
        assert m.shots[0].wardrobe == "coat"
        # Transition beats (-ing and present tense) and negated mentions remain untouched.
        assert m.shots[1].wardrobe == "shirt"
        assert m.shots[2].wardrobe == "shirt"
        assert m.shots[3].wardrobe == "shirt"

    @pytest.mark.parametrize(
        ("target_desc", "prose"),
        [
            ("Navy school uniform with brass buttons.", "Lead Singer under soft uniform light."),
            (
                "Velvet gown and a silver crown.",
                "Lead Singer presses a palm to the crown of her head.",
            ),
            ("White shirt and a slim black tie.", "Lead Singer kneels to tie her bootlaces."),
            ("Red cape over armor.", "Lead Singer gazes over Cape Town harbor at dusk."),
        ],
    )
    def test_pass_a_ignores_non_garment_homographs(self, target_desc: str, prose: str) -> None:
        lead = Character(
            name="Lead Singer",
            appearance="Woman with short hair",
            wardrobe=[
                WardrobeState(id="street", description="Hoodie and jeans."),
                WardrobeState(id="alt", description=target_desc),
            ],
        )
        shot = _make_shot(
            "s001",
            index=1,
            wardrobe="street",
            lyrics="Hold on",
            still_prompt=prose,
            motion_prompt="Sings.",
        )
        m = _base_manifest(character=lead, shots=[shot])
        assert prompt_lint.detect_wardrobe_look_mismatch(m, m.shots[0]) is None
        prompt_repair.repair_manifest_prompts(m)
        assert m.shots[0].wardrobe == "street"

    def test_pass_a_still_reconciles_real_garment_noun_uses(self) -> None:
        lead = Character(
            name="Lead Singer",
            appearance="Woman with short hair",
            wardrobe=[
                WardrobeState(id="street", description="Hoodie and jeans."),
                WardrobeState(id="cadet", description="Navy school uniform with brass buttons."),
            ],
        )
        shot = _make_shot(
            "s001",
            index=1,
            wardrobe="street",
            lyrics="Hold on",
            still_prompt="Lead Singer in her navy school uniform, chin raised.",
            motion_prompt="Sings.",
        )
        m = _base_manifest(character=lead, shots=[shot])
        assert prompt_lint.detect_wardrobe_look_mismatch(m, m.shots[0]) == (
            None,
            "street",
            "cadet",
            "uniform",
        )

    def test_pass_a_reconciles_multi_character_wardrobe_independently(self) -> None:
        chars = {
            "vocalist": Character(
                name="Mira",
                appearance="Woman with curly hair",
                wardrobe=[
                    WardrobeState(id="casual", description="Faded denim jacket over white tee."),
                    WardrobeState(id="gala", description="Crimson velvet gown with gold trim."),
                ],
            ),
            "pianist": Character(
                name="Devon",
                appearance="Man with glasses",
                wardrobe=[
                    WardrobeState(id="rehearsal", description="Olive knit sweater and chinos."),
                    WardrobeState(id="stage", description="Black velvet tuxedo with satin bowtie."),
                ],
            ),
        }
        shot = _make_shot(
            "s010",
            index=10,
            section="Chorus",
            start=10.0,
            end=14.0,
            character="vocalist",
            characters=["vocalist"],
            character_wardrobes={"vocalist": "casual", "pianist": "rehearsal"},
            lyrics="Midnight spotlight",
            still_prompt="Mira stands beneath warm stage lights in her crimson velvet gown.",
            motion_prompt="Sings softly into the lens.",
        )
        m = _base_manifest(characters=chars, shots=[shot])
        prompt_repair.repair_manifest_prompts(m)
        assert shot.character_wardrobes["vocalist"] == "gala"
        assert shot.character_wardrobes["pianist"] == "rehearsal"

    def test_closeup_waist_prop_clash_warns_only_on_tight_lipsync_with_props(self) -> None:
        s_clash = _make_shot(
            "s020",
            index=20,
            section="Chorus",
            start=0.0,
            end=3.0,
            props=["guitar"],
            lyrics="Hear the chord",
            still_prompt="Lead Singer planted squarely, acoustic guitar slung at her hip.",
            motion_prompt="Sings steadily.",
        )
        s_medium = _make_shot(
            "s021",
            index=21,
            section="Chorus",
            start=3.0,
            end=6.0,
            shot_type=ShotType.PERFORMANCE,
            framing=Framing.MEDIUM,
            props=["guitar"],
            still_prompt="Lead Singer striding forward with the acoustic guitar slung at her hip.",
            motion_prompt="Walks forward strumming.",
        )
        m = _base_manifest(
            props=[
                PropDesign(id="guitar", name="Acoustic guitar", description="Worn spruce guitar")
            ],
            shots=[s_clash, s_medium],
        )
        issues = prompt_lint.lint_manifest_prompts(m).issues
        assert [i.shot_id for i in issues if i.rule == "closeup_waist_prop_clash"] == ["s020"]


class _StubFaceBackend:
    def __init__(self, faces: list[Face]) -> None:
        self._faces = faces

    def faces(self, image: np.ndarray) -> list[Face]:
        del image
        return list(self._faces)


class _StubVisionBackend:
    disabled_reason = None

    def __init__(self, spec: float = 0.85, art: float = 0.85, char: float = 0.85) -> None:
        self._spec = spec
        self._art = art
        self._char = char

    def judge(self, *args: Any, **kwargs: Any) -> VisionVerdict:
        del args, kwargs
        return VisionVerdict(
            spec_match=self._spec,
            artifact_free=self._art,
            character_match=self._char,
            issues=[],
            fix_hint="",
        )


def _write_dummy_png(path: Path) -> Path:
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 220, size=(544, 960, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return path


class TestImageAndVisionQCGuards:
    def test_medium_close_prop_shot_softens_undersize_only_when_vision_is_high(
        self, tmp_path: Path
    ) -> None:
        img = _write_dummy_png(tmp_path / "prop_mc.png")
        shot_with_prop = _make_shot(
            "s020",
            index=20,
            section="Chorus",
            start=10.0,
            end=14.0,
            props=["instrument"],
            lyrics="Keep the beat",
            still_prompt="Lead Singer planted outdoors holding an instrument at waist height.",
            motion_prompt="Sings steadily.",
        )
        shot_no_prop = shot_with_prop.model_copy(update={"id": "s021", "props": []})
        m = _base_manifest(shots=[shot_with_prop, shot_no_prop])

        # Face at 13% height (< 18% nominal floor, >= 12% prop-aware soft floor).
        faces_13 = [Face(bbox=(400, 80, 470, 151), height_fraction=0.13, embedding=None)]
        gate_good = ImageQC(
            QCConfig(),
            VideoConfig(width=960, height=544),
            face_analyzer=_StubFaceBackend(faces_13),  # type: ignore[arg-type]
            vision=_StubVisionBackend(0.84, 0.88, 0.86),  # type: ignore[arg-type]
        )
        rep_prop = gate_good.evaluate(img, shot_with_prop, m, reference=None)
        assert rep_prop.passed is True
        ff_check = next(c for c in rep_prop.checks if c.name == "face_framing")
        assert ff_check.hard is False

        # Without a declared prop, 13% remains a hard fast-fail.
        rep_no_prop = gate_good.evaluate(img, shot_no_prop, m, reference=None)
        assert rep_no_prop.passed is False
        assert any(c.name == "vision_fast_failed" for c in rep_no_prop.checks)

        # Even with a prop, poor Vision QC keeps face_framing hard-failed.
        gate_bad_vision = ImageQC(
            QCConfig(),
            VideoConfig(width=960, height=544),
            face_analyzer=_StubFaceBackend(faces_13),  # type: ignore[arg-type]
            vision=_StubVisionBackend(0.50, 0.55, 0.60),  # type: ignore[arg-type]
        )
        rep_bad = gate_bad_vision.evaluate(img, shot_with_prop, m, reference=None)
        assert rep_bad.passed is False

        # Extreme undersize (< 11%) stays hard-failed even with a prop.
        faces_09 = [Face(bbox=(400, 80, 450, 129), height_fraction=0.09, embedding=None)]
        gate_too_small = ImageQC(
            QCConfig(),
            VideoConfig(width=960, height=544),
            face_analyzer=_StubFaceBackend(faces_09),  # type: ignore[arg-type]
            vision=_StubVisionBackend(0.90, 0.90, 0.90),  # type: ignore[arg-type]
        )
        assert gate_too_small.evaluate(img, shot_with_prop, m, reference=None).passed is False

    def test_medium_lower_body_detail_shot_skips_background_face_framing(
        self, tmp_path: Path
    ) -> None:
        img = _write_dummy_png(tmp_path / "boots.png")
        boots_shot = _make_shot(
            "s022",
            index=22,
            section="Chorus",
            start=12.0,
            end=15.0,
            shot_type=ShotType.PERFORMANCE,
            framing=Framing.MEDIUM,
            camera_angle="worms_eye",
            still_prompt="Leather boots and coat hem mid-stride on wet asphalt as walkers follow.",
            motion_prompt="Boots strike pavement in rhythm.",
            spec=ShotSpec(
                framing=Framing.MEDIUM,
                face_visibility=FaceVisibilityMode.OBSCURED,
                still_scene="Leather boots and coat hem mid-stride on wet asphalt.",
                motion_action="Boots strike pavement in rhythm.",
            ),
        )
        portrait_shot = _make_shot(
            "s023",
            index=23,
            section="Chorus",
            start=15.0,
            end=18.0,
            shot_type=ShotType.PERFORMANCE,
            framing=Framing.MEDIUM,
            still_prompt="Lead Singer faces the camera smiling in leather boots on the pier.",
            motion_prompt="Nods to the beat.",
        )
        m = _base_manifest(shots=[boots_shot, portrait_shot])
        bg_face = [Face(bbox=(100, 50, 140, 88), height_fraction=0.07, embedding=None)]
        gate = ImageQC(
            QCConfig(),
            VideoConfig(width=960, height=544),
            face_analyzer=_StubFaceBackend(bg_face),  # type: ignore[arg-type]
            vision=_StubVisionBackend(0.82, 0.85, 0.80),  # type: ignore[arg-type]
        )
        rep_boots = gate.evaluate(img, boots_shot, m, reference=None)
        ff_boots = next(c for c in rep_boots.checks if c.name == "face_framing")
        assert ff_boots.status is CheckStatus.SKIPPED

        # Regular medium shot asking for the singer's face is NOT skipped.
        rep_portrait = gate.evaluate(img, portrait_shot, m, reference=None)
        ff_portrait = next(c for c in rep_portrait.checks if c.name == "face_framing")
        assert ff_portrait.status is CheckStatus.FAILED

        # Medium shot merely mentioning footwear as wardrobe (not subject) is NOT skipped.
        guitarist_shot = _make_shot(
            "s024",
            index=24,
            section="Chorus",
            start=18.0,
            end=21.0,
            shot_type=ShotType.PERFORMANCE,
            framing=Framing.MEDIUM,
            still_prompt="A guitarist in leather boots stands under stage lights strumming.",
            motion_prompt="Strums rhythmically.",
        )
        m2 = _base_manifest(shots=[guitarist_shot])
        rep_g = gate.evaluate(img, guitarist_shot, m2, reference=None)
        ff_g = next(c for c in rep_g.checks if c.name == "face_framing")
        assert ff_g.status is CheckStatus.FAILED

    def test_video_vision_scope_exempts_frame1_hand_collar_and_crowd_state(self) -> None:
        scope = qc_vision._VIDEO_SCOPE_NOTE.lower()
        observer = qc_vision._VIDEO_OBSERVER_NOTE.lower()
        for phrase in ("collar", "hand", "crowd"):
            assert phrase in scope
            assert phrase in observer


class TestRunnerAttemptCostEstimatorHook:
    def _make_stub_runner(
        self,
        events: list[PromptQualityEvent],
        estimator: Any,
    ) -> ShotRunner:
        runner = object.__new__(ShotRunner)
        runner._prompt_event_sink = events.append  # type: ignore[attr-defined]
        runner._attempt_cost_estimator = estimator  # type: ignore[attr-defined]
        runner._emitted_qc_cost_by_shot = {}  # type: ignore[attr-defined]
        runner._state_lock = None  # type: ignore[attr-defined]
        runner._load_analysis_cached = lambda: None  # type: ignore[method-assign]
        return runner

    def test_cost_estimator_populates_retries_skips_first_pass_and_handles_bad_values(
        self,
    ) -> None:
        events: list[PromptQualityEvent] = []
        shot = _make_shot(
            "s020",
            index=20,
            section="Chorus",
            start=0.0,
            end=3.0,
            lyrics="Hold the beat",
            still_prompt="Singer on avenue.",
            motion_prompt="Sings steadily.",
        )

        # 1. First-pass pass -> cost_delta_usd must remain 0.0 (estimator not billed as retry cost).
        runner = self._make_stub_runner(events, lambda s, k, a, p: 0.42)
        a1_pass = Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            profile_id="still",
            qc=QCReport(passed=True, score=0.9, checks=[]),
        )
        runner._emit_qc_retry_telemetry(shot, AssetKind.STILL, a1_pass)
        assert events[-1].cost_delta_usd == 0.0

        # 2. Failed attempt with 2 failed checks splits estimated cost cleanly without losing total.
        a2_fail = Attempt(
            number=2,
            strategy=RetryStrategy.REWRITE_PROMPT,
            seed=2,
            prompt="p",
            profile_id="still_alt",
            qc=QCReport(
                passed=False,
                score=0.5,
                checks=[
                    CheckResult(name="face_framing", status=CheckStatus.FAILED, hard=True),
                    CheckResult(name="vision_spec", status=CheckStatus.FAILED, hard=True),
                ],
            ),
        )
        runner._emit_qc_retry_telemetry(shot, AssetKind.STILL, a2_fail)
        assert [e.cost_delta_usd for e in events[-2:]] == [0.21, 0.21]

        # 3. Exhausted event must NOT double-count cost already emitted on the final failed attempt.
        runner._emit_qc_retry_telemetry(shot, AssetKind.STILL, a2_fail, exhausted=True)
        assert [e.cost_delta_usd for e in events[-2:]] == [0.0, 0.0]

        # 4. Retry pass (attempt >= 2) records positive retry cost.
        a3_pass = Attempt(
            number=3,
            strategy=RetryStrategy.ESCALATE_PROFILE,
            seed=3,
            prompt="p",
            profile_id="video_alt",
            qc=QCReport(passed=True, score=0.82, checks=[]),
        )
        runner._emit_qc_retry_telemetry(shot, AssetKind.VIDEO, a3_pass)
        assert events[-1].cost_delta_usd == 0.42

        # 5. Defensive handling of non-finite / negative / bool / raising estimators.
        for bad_est in (
            lambda *_: math.nan,
            lambda *_: math.inf,
            lambda *_: -1.5,
            lambda *_: True,
            lambda *_: (_ for _ in ()).throw(RuntimeError("boom")),
        ):
            bad_events: list[PromptQualityEvent] = []
            bad_runner = self._make_stub_runner(bad_events, bad_est)
            bad_runner._emit_qc_retry_telemetry(shot, AssetKind.VIDEO, a3_pass)
            assert bad_events[-1].cost_delta_usd == 0.0
