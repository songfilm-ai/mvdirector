# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for stem-grounded planning prompts, cue gating, and absent-instrument staging lint."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import pytest

from mvdirector.config import PlanningConfig, ProjectConfig
from mvdirector.llm.base import LLMClient
from mvdirector.models import (
    CANONICAL_STEMS,
    Analysis,
    AudioSlice,
    CutFeatures,
    Framing,
    Manifest,
    Shot,
    ShotSpec,
    ShotType,
    StemArrangement,
    StemAutopsyEvent,
    StemAutopsyReport,
    StemPresence,
    StemTrackInfo,
    TimeSpan,
    VideoStyle,
    VisualBible,
)
from mvdirector.planning import planner, prompts
from mvdirector.planning.telemetry import PromptQualityEvent

_FORBIDDEN_VENDORS = ("suno", "ltx", "wan", "flux", "claude", "chatgpt", "gemini", "kling", "qwen")


class _RecordingPlannerLLM(LLMClient):
    def __init__(
        self, still_by_id: dict[str, str] | None = None, motion_by_id: dict[str, str] | None = None
    ) -> None:
        self.systems: list[str] = []
        self.prompts: list[str] = []
        self._still, self._motion = still_by_id or {}, motion_by_id or {}

    def complete_json(self, system: str, content: list[Any], schema: type[Any]) -> Any:
        text = "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        self.systems.append(system)
        self.prompts.append(text)
        name = schema.__name__
        if name == "BibleReply":
            hall = {
                "name": "Wooden Hall",
                "is_exterior": False,
                "sections": ["Verse 1", "Chorus", "Breakdown", "Outro"],
                "lighting": "Soft daylight",
                "description": "Empty timber room with tall windows.",
                "scale_bounds": "Medium room with 4m ceiling.",
                "movement": "Locked-off camera.",
            }
            lead = {
                "id": "lead",
                "name": "Rowan",
                "age": "late 20s",
                "appearance": "Wavy dark hair, jacket.",
                "invariants": "dark eyes",
                "scale_anchor": "average stature",
                "wardrobe": [{"id": "main", "description": "wool sweater and trousers"}],
            }
            return schema.model_validate(
                {
                    "style": "35mm realism.",
                    "palette": "Warm amber and slate.",
                    "lighting": "Soft daylight.",
                    "negative_prompt": "blurry",
                    "is_realistic_style": True,
                    "dominant_hues": ["amber", "slate"],
                    "settings": [hall],
                    "characters": [lead],
                }
            )
        if name == "ShotBatchReply":
            return schema.model_validate(
                {
                    "shots": [
                        {
                            "id": sid,
                            "type": "performance",
                            "setting": "Wooden Hall",
                            "framing": "medium_close",
                            "face_visibility": "three_quarter",
                            "camera_angle": "eye_level",
                            "camera_move": "static",
                            "still_scene": self._still.get(sid, "Rowan stands near window."),
                            "motion_action": self._motion.get(sid, "Rowan breathes steadily."),
                            "motion_facts": {"people_visible": True, "action_zone": "upper_body"},
                        }
                        for sid in re.findall(r"id=(s\d+)", text)
                    ]
                }
            )
        if name == "ShotRewriteReply":
            return schema.model_validate({"keep_unchanged": True})
        raise AssertionError(f"Unexpected schema {name}")


def _make_analysis(*, duration: float = 12.0, tempo_bpm: float = 110.0, **extra: Any) -> Analysis:
    beats = extra.pop("beats", [float(i) for i in range(0, int(duration) + 1, 2)])
    bars = [float(i) for i in range(0, int(duration), 4)] or [0.0]
    return Analysis(
        duration=duration,
        tempo_bpm=tempo_bpm,
        beats=beats,
        bars=bars,
        bar_intensity=[0.6] * len(bars),
        vocal_windows=extra.pop("vocal_windows", []),
        **extra,
    )


def _make_shot(shot_id: str, *, start: float = 0.0, end: float = 6.0, **kw: Any) -> Shot:
    return Shot(
        id=shot_id,
        index=0,
        start=start,
        end=end,
        audio_slice=AudioSlice(path=f"audio/{shot_id}.wav", start=start, end=end, head_handle=0.0),
        num_frames=max(1, int(round((end - start) * 24))),
        type=kw.pop("shot_type", ShotType.PERFORMANCE),
        framing=Framing.MEDIUM_CLOSE,
        lyrics=kw.pop("lyrics", ""),
        spec=ShotSpec(
            still_scene=kw.pop("still_scene", ""), motion_action=kw.pop("motion_action", "")
        ),
    )


def _make_manifest(shots: list[Shot], duration: float = 24.0) -> Manifest:
    return Manifest(
        title="Test Song",
        duration=duration,
        fps=24,
        visual_bible=VisualBible(style="35mm film", palette="Warm amber", lighting="Daylight"),
        shots=shots,
    )


class TestPromptInvariantsAndFormatters:
    def test_system_prompts_stay_under_600_words_and_vendor_agnostic(self) -> None:
        assert len(prompts.BIBLE_SYSTEM.split()) < 600
        assert len(prompts.SHOTS_SYSTEM.split()) < 600
        autopsy_src = (
            Path(__file__).resolve().parents[1] / "src" / "mvdirector" / "audio" / "stem_autopsy.py"
        ).read_text(encoding="utf-8")
        all_presence = StemPresence(known=True, present_stems=(), absent_stems=CANONICAL_STEMS)
        blocks = [
            prompts.BIBLE_SYSTEM,
            prompts.SHOTS_SYSTEM,
            prompts.VISUAL_BIBLE_SYSTEM,
            prompts.VISUAL_SHOTS_SYSTEM,
            prompts.format_track_stem_constraints(all_presence),
            prompts.format_instrument_grounding_rules(CANONICAL_STEMS),
            autopsy_src,
        ]
        for block in blocks:
            low = block.lower()
            for vendor in _FORBIDDEN_VENDORS:
                assert not re.search(rf"\b{re.escape(vendor)}\b", low), f"Forbidden {vendor!r}"

    def test_formatters_return_empty_when_unknown_or_no_absent_stems(self) -> None:
        unknown = StemPresence(known=False, present_stems=(), absent_stems=())
        all_present = StemPresence(known=True, present_stems=CANONICAL_STEMS, absent_stems=())
        assert prompts.format_track_stem_constraints(unknown) == ""
        assert prompts.format_track_stem_constraints(all_present) == ""
        assert prompts.format_instrument_grounding_rules(()) == ""
        assert prompts.format_instrument_grounding_rules([]) == ""


class TestPlannerStemGrounding:
    def test_solo_acoustic_folk_injects_bible_and_batch_constraints(self) -> None:
        def _trk(
            tid: str, name: str, role: Any, frac: float, share: float, s: float, e: float
        ) -> StemTrackInfo:  # noqa: E501
            return StemTrackInfo(
                id=tid, name=name, role=role, path=f"inputs/stems/{tid}.wav",
                active_fraction=frac, energy_share=share, active_spans=[TimeSpan(start=s, end=e)],
            )  # fmt: skip

        analysis = _make_analysis(
            duration=12.0,
            tempo_bpm=92.0,
            beats=[0.0, 4.0, 8.0, 12.0],
            vocal_windows=[TimeSpan(start=0.5, end=11.5)],
            stems=StemArrangement(
                summary="Lead Vocals + Acoustic Guitar",
                stems=[
                    _trk("lead_vocals", "Lead Vocals", "lead_vocals", 0.9, 0.55, 0.5, 11.5),
                    _trk("acoustic_guitar", "Acoustic Guitar", "guitar", 0.95, 0.45, 0.0, 12.0),
                ],
            ),
        )
        llm = _RecordingPlannerLLM()
        planner.build_manifest(
            ProjectConfig(), analysis, "[Verse 1]\nquiet river bends\n", "Acoustic folk", llm=llm
        )
        bible_prompt, batch_prompt = llm.prompts[0], llm.prompts[1]
        assert "TRACK-WIDE INSTRUMENTATION CONSTRAINTS (STEM-VERIFIED):" in bible_prompt
        assert "Absent stems" in bible_prompt and "drums" in bible_prompt and "bass" in bible_prompt
        assert "stems=[Acoustic Guitar]" in batch_prompt
        assert "present_stems=[vocals, harmony_fx]" in batch_prompt
        assert "absent_stems=[drums, bass]" in batch_prompt
        assert "INSTRUMENT GROUNDING RULES (STEM-VERIFIED):" in batch_prompt

    def test_mid_song_vocal_breakdown_gates_cues_and_emits_silent_band_rules(self) -> None:
        def _evt(
            eid: str, etype: Any, s: float, e: float, vt: float, **kw: Any
        ) -> StemAutopsyEvent:  # noqa: E501
            return StemAutopsyEvent(
                event_id=eid, stem="drums", layer="edit_cadence", type=etype,
                audio_start_sec=s, audio_end_sec=e, visual_trigger_sec=vt, director_cue="cue", **kw,
            )  # fmt: skip

        spans = [TimeSpan(start=0.0, end=8.0), TimeSpan(start=14.0, end=22.0)]
        analysis = _make_analysis(
            duration=22.0,
            tempo_bpm=120.0,
            beats=[float(i) for i in range(0, 23, 2)],
            vocal_windows=[TimeSpan(start=0.5, end=21.5)],
            cut_features=CutFeatures(drum_mutes=[TimeSpan(start=8.0, end=14.0)]),
            stem_autopsy=StemAutopsyReport(
                stem_active_spans={
                    "vocals": [TimeSpan(start=0.0, end=22.0)],
                    "drums": spans, "bass": spans, "harmony_fx": spans,
                },
                events=[
                    _evt("evt_fill", "drum_fill_transition", 9.5, 10.2, 9.4, priority="high"),
                    _evt("evt_swell", "percussive_swell", 10.5, 11.5, 10.5, priority="medium"),
                    _evt("evt_void", "drum_dropout_void", 9.0, 13.8, 9.0, editorial_lock=True),
                ],
            ),
        )  # fmt: skip
        breakdown_shot = _make_shot("s002", start=8.0, end=14.0, lyrics="hold the quiet breath")
        bundle = planner._collect_shot_musical_cues(breakdown_shot, analysis)
        assert not any("drum_fill_transition" in c for c in bundle.cues)
        assert not any("percussive_swell" in c for c in bundle.cues)
        assert any("drum_dropout_void" in c for c in bundle.cues)
        assert any("drum_mute_void" in c for c in bundle.cues)
        assert bundle.has_anticipation_cue is False

        manifest = _make_manifest(
            [
                _make_shot("s001", start=0.0, end=8.0, lyrics="opening groove"),
                breakdown_shot,
                _make_shot("s003", start=14.0, end=22.0, lyrics="chorus drops back in"),
            ],
            duration=22.0,
        )
        llm = _RecordingPlannerLLM()
        planner._ask_for_batch(
            manifest, manifest.shots, 0, "main", None, llm=llm, analysis=analysis
        )
        batch_prompt = llm.prompts[-1]
        assert "present_stems=[vocals, drums, bass, harmony_fx]" in batch_prompt
        assert "present_stems=[vocals] absent_stems=[drums, bass, harmony_fx]" in batch_prompt
        assert "silent-band breakdown" in batch_prompt

    def test_instrumental_track_marks_vocals_absent_and_forbids_singing(self) -> None:
        full = [TimeSpan(start=0.0, end=12.0)]
        analysis = _make_analysis(
            duration=12.0,
            tempo_bpm=112.0,
            beats=[0.0, 4.0, 8.0, 12.0],
            stem_autopsy=StemAutopsyReport(
                stem_active_spans={"vocals": [], "drums": full, "bass": full, "harmony_fx": full}
            ),
        )
        llm = _RecordingPlannerLLM()
        cfg = ProjectConfig(planning=PlanningConfig(video_style=VideoStyle.VISUAL))
        planner.build_manifest(cfg, analysis, "", "Instrumental jazz-synth exploration", llm=llm)
        bible_prompt, batch_prompt = llm.prompts[0], llm.prompts[1]
        assert "TRACK-WIDE INSTRUMENTATION CONSTRAINTS (STEM-VERIFIED):" in bible_prompt
        assert "vocals absent" in bible_prompt
        assert "absent_stems=[vocals]" in batch_prompt
        assert "When vocals is in absent_stems" in batch_prompt

    def test_legacy_analysis_without_stems_or_spans_leaves_prompts_and_lint_clean(self) -> None:
        analysis = _make_analysis(
            duration=10.0,
            tempo_bpm=100.0,
            beats=[0.0, 5.0, 10.0],
            vocal_windows=[TimeSpan(start=0.5, end=9.5)],
        )
        llm = _RecordingPlannerLLM()
        planner.build_manifest(
            ProjectConfig(), analysis, "[Verse 1]\ndrifting past lights\n", "Indie rock", llm=llm
        )
        for token in (
            "TRACK-WIDE INSTRUMENTATION CONSTRAINTS",
            "INSTRUMENT GROUNDING RULES",
            "present_stems=[",
            "absent_stems=[",
        ):
            assert all(token not in p for p in llm.prompts)
        manifest = _make_manifest(
            [_make_shot("s001", end=5.0, still_scene="Drummer pounding the snare on stage.")], 10.0
        )
        assert planner.check_stem_instrument_staging(manifest, analysis) == []


class TestCheckStemInstrumentStaging:
    @staticmethod
    def _analysis_absent(*absent: str) -> Analysis:
        spans: dict[Any, list[TimeSpan]] = {
            s: ([] if s in absent else [TimeSpan(start=0.0, end=12.0)]) for s in CANONICAL_STEMS
        }
        return _make_analysis(
            duration=12.0, tempo_bpm=110.0, stem_autopsy=StemAutopsyReport(stem_active_spans=spans)
        )

    def test_flags_absent_instrument_and_vocal_staging(self) -> None:
        cases = (
            ("drums", "still_scene", "A drummer pounding the snare under amber lights.", "drums"),
            ("drums", "motion_action", "Performer playing the drum kit with energy.", "drums"),
            (
                "drums,bass,harmony_fx",
                "still_scene",
                "Full backing band performing on stage.",
                "drums, bass, harmony_fx",
            ),
            (
                "harmony_fx",
                "still_scene",
                "A guitarist strumming an acoustic guitar.",
                "harmony_fx",
            ),
            ("bass", "motion_action", "A bassist slapping an electric bass on stage.", "bass"),
            ("vocals", "still_scene", "Performer singing into the microphone.", "vocals"),
            (
                "drums",
                "still_scene",
                "Inside an abandoned warehouse a drummer strikes the snare.",
                "drums",
            ),
            (
                "drums,bass,harmony_fx",
                "still_scene",
                "On an empty stage a full band performs.",
                "drums, bass, harmony_fx",
            ),
            (
                "harmony_fx",
                "still_scene",
                "In the silent room a guitarist strums an acoustic guitar.",
                "harmony_fx",
            ),
            (
                "drums",
                "motion_action",
                "Mouth closed, not singing as a drummer pounds the snare.",
                "drums",
            ),
            (
                "drums,harmony_fx",
                "still_scene",
                "There are no drums and the guitarist plays loudly.",
                "harmony_fx",
            ),
            (
                "drums,vocals",
                "motion_action",
                "He is not drumming while singing into a mic.",
                "vocals",
            ),
        )
        for absent_csv, field, prose, expected_token in cases:
            shot = _make_shot("s001", **{field: prose})
            warnings = planner.check_stem_instrument_staging(
                _make_manifest([shot], 12.0), self._analysis_absent(*absent_csv.split(","))
            )
            assert len(warnings) == 1
            assert (
                warnings[0].startswith("s001: absent stem(s) [") and expected_token in warnings[0]
            )
        ls_shot = _make_shot(
            "s001", shot_type=ShotType.LIPSYNC, lyrics="", still_scene="Performer looks at lens."
        )
        ls_warn = planner.check_stem_instrument_staging(
            _make_manifest([ls_shot], 12.0), self._analysis_absent("vocals")
        )
        assert len(ls_warn) == 1 and "vocals" in ls_warn[0]

    def test_negative_boundaries_yield_zero_false_positives(self) -> None:
        analysis = self._analysis_absent("drums", "bass", "harmony_fx", "vocals")
        for prose in (
            "Rain drumming against the windowpane in soft dusk light.",
            "Heart drumming in his chest as he waits at the door.",
            "Fingers drumming on the wooden table beside a ceramic mug.",
            "An unplayed drum kit sitting silently in the dusty corner.",
            "The drum kit sits untouched beneath a dim skylight.",
            "An old acoustic guitar leans unplayed against the plaster wall.",
            "Empty stage with no drums or musicians under cool overhead beams.",
            "Sunlight plays across the dusty piano in the quiet parlor.",
            "Sunlight playing on the grand piano.",
            "Wind singing through the wires above an empty road.",
            "A kettle singing softly on the cast-iron stove.",
            "Backstage stove with a kettle singing.",
            "Overhead wires singing in the winter gale.",
            "Honking car horn in distant traffic beyond the glass.",
            "She stands by the door holding house keys in her palm.",
            "Tangled puppet strings hanging above an empty workbench.",
            "Warm basswood paneling lines the narrow hallway.",
            "Mouth closed, not singing, standing in silence by the window.",
            "No drums or percussionists on stage.",
        ):
            shot = _make_shot(
                "s001", shot_type=ShotType.BROLL, still_scene=prose, motion_action="Camera holds."
            )
            assert (
                planner.check_stem_instrument_staging(_make_manifest([shot], 12.0), analysis) == []
            )

    def test_present_drums_and_synth_bass_boundaries(self) -> None:
        drum_shot = _make_shot(
            "s001", still_scene="Drummer locking into a crisp groove behind the kit."
        )
        assert (
            planner.check_stem_instrument_staging(
                _make_manifest([drum_shot], 12.0), self._analysis_absent("bass")
            )
            == []
        )
        sb_manifest = _make_manifest(
            [_make_shot("s001", still_scene="Musician playing a synth bass.")], duration=12.0
        )
        assert (
            planner.check_stem_instrument_staging(sb_manifest, self._analysis_absent("harmony_fx"))
            == []
        )
        warnings = planner.check_stem_instrument_staging(
            sb_manifest, self._analysis_absent("bass", "harmony_fx")
        )
        assert len(warnings) == 1 and "[bass]" in warnings[0] and "harmony_fx" not in warnings[0]

    def test_end_to_end_build_manifest_emits_warning_and_telemetry_on_violation(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        analysis = _make_analysis(
            duration=8.0,
            tempo_bpm=100.0,
            beats=[0.0, 4.0, 8.0],
            vocal_windows=[TimeSpan(start=0.5, end=7.5)],
            stem_autopsy=StemAutopsyReport(
                stem_active_spans={
                    "vocals": [TimeSpan(start=0.0, end=8.0)],
                    "drums": [],
                    "bass": [],
                    "harmony_fx": [TimeSpan(start=0.0, end=8.0)],
                }
            ),
        )
        events: list[PromptQualityEvent] = []
        llm = _RecordingPlannerLLM(
            still_by_id={"s001": "Drummer pounding the snare beside Rowan in the hall."},
            motion_by_id={"s001": "Drummer strikes the cymbals hard while Rowan watches."},
        )
        with caplog.at_level(logging.WARNING, logger="mvdirector.planning.planner"):
            planner.build_manifest(
                ProjectConfig(),
                analysis,
                "[Verse 1]\nquiet voice in the hall\n",
                "Minimal chamber vocal",
                llm=llm,
                prompt_event_sink=events.append,
            )
        assert any("Stem instrument staging:" in rec.message for rec in caplog.records)
        staging_events = [e for e in events if e.rule_or_check == "absent_stem_instrument_staging"]
        assert len(staging_events) >= 1
        assert staging_events[0].stage == "plan_lint"
        assert staging_events[0].severity == "warning"
        assert staging_events[0].action_taken == "reported"
