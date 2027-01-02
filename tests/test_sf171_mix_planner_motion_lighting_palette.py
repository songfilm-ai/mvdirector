# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized tests for SF-171: Mix Mode per-clip motion/CameraMove, anti-leak prompt,
and SetDesign / VisualBible lighting & palette population."""

from __future__ import annotations

from mvdirector.config import ProjectConfig
from mvdirector.models import (
    Analysis,
    AnalyzedChapter,
    CameraMove,
    Framing,
    ProjectMode,
)
from mvdirector.planning import prompts
from mvdirector.planning.mix_planner import (
    _VARIANT_MOTION_CUES,
    _summarize_chapter_field,
    build_mix_manifest,
)
from mvdirector.planning.prompt_lint import lint_manifest_prompts


def _make_analysis(chapters: list[AnalyzedChapter]) -> Analysis:
    duration = max((ch.end for ch in chapters), default=30.0)
    return Analysis(
        duration=duration,
        tempo_bpm=chapters[0].bpm if chapters else 120.0,
        beats=[],
        bars=[],
        bar_intensity=[],
        vocal_windows=[],
        chapters=chapters,
    )


def _make_config(*, clips_per_segment: int = 3, shots_per_request: int = 8) -> ProjectConfig:
    cfg = ProjectConfig(title="Longform Session", mode=ProjectMode.MIX)
    cfg.mix.clips_per_segment = clips_per_segment
    cfg.mix.clip_seconds = 5.0
    cfg.mix.xfade_seconds = 1.0
    cfg.llm.shots_per_request = shots_per_request
    return cfg


class _RecordingMixLLM:
    def __init__(self, batches: list[dict[str, object]]) -> None:
        self.batches = list(batches)
        self.systems: list[str] = []
        self.prompts: list[str] = []

    def complete_json(self, *, system: str, content, schema):  # noqa: ANN001
        self.systems.append(system)
        self.prompts.append(
            "\n\n".join(
                block["text"] if isinstance(block, dict) and "text" in block else str(block)
                for block in content
            )
        )
        payload = self.batches[min(len(self.systems) - 1, len(self.batches) - 1)]
        return schema.model_validate(payload)


def test_mix_themes_system_forbids_cross_chapter_location_leaks_and_guides_per_clip_motion() -> (
    None
):
    system = prompts.MIX_THEMES_SYSTEM
    low = " ".join(system.lower().split())

    # Old phrasing that invited LLMs to mention prior chapters' physical locations is gone.
    assert "flows naturally from the preceding chapter" not in low
    # Explicit anti-leak rule & per-clip direction guidance present.
    assert "never reference prior or next chapters' physical locations" in low
    assert "visual pacing mode" in low
    assert "clip_motion_prompts" in system
    assert "clip_camera_moves" in system
    assert "in English" in system
    assert "never hex" in low
    assert "avoid signage" in low
    assert "readable text overlays" in low


def test_mix_planner_multi_batch_prompt_includes_slot_framings_and_anti_leak_header() -> None:
    chapters = [
        AnalyzedChapter(
            id="ch01", index=0, start=0.0, end=20.0, title="Dawn Mist", bpm=96.0, energy=0.35
        ),
        AnalyzedChapter(
            id="ch02", index=1, start=20.0, end=40.0, title="Midday Pulse", bpm=128.0, energy=0.80
        ),
    ]
    llm = _RecordingMixLLM(
        [
            {
                "style": "Architectural ambient photography",
                "chapters": [
                    {
                        "id": "ch01",
                        "environment": "Fog-draped cedar pavilion over calm koi pond",
                        "palette": "sage green, pale ivory, warm cedar",
                        "lighting": "soft diffused morning mist glow",
                        "clip_prompts": [
                            "Wide view across calm pond toward cedar eaves",
                            "Medium reflection of timber beams in dark water",
                            "Close textural view of mist droplets on moss-covered stone",
                        ],
                        "clip_motion_prompts": [
                            "Low morning mist drifts across the still water surface",
                            "Subtle concentric ripples shimmer across timber reflections",
                            "Fine mist beads glisten delicately along wet moss fibers",
                        ],
                        "clip_camera_moves": ["slow_push_in", "pan_right", "static"],
                    }
                ],
            },
            {
                "chapters": [
                    {
                        "id": "ch02",
                        "environment": "Sunlit limestone amphitheater with wind-blown banners",
                        "palette": "warm limestone, ochre gold, cobalt sky",
                        "lighting": "crisp high-angle afternoon sunlight with sharp shadows",
                        "clip_prompts": [
                            "Wide symmetrical tiers of sunlit limestone steps",
                            "Medium play of shifting cloth shadows over carved stone",
                            "Close textural view of warm dust motes above travertine ledges",
                        ],
                        "clip_motion_prompts": [
                            "Long geometric shadows creep steadily across terraced steps",
                            "Woven fabric shadows undulate rhythmically across pale stone",
                            "Sunlit dust motes drift slowly through warm air currents",
                        ],
                        "clip_camera_moves": ["track_lateral", "crane_rise", "static"],
                    }
                ],
            },
        ]
    )
    cfg = _make_config(clips_per_segment=3, shots_per_request=1)
    manifest = build_mix_manifest(cfg, _make_analysis(chapters), "Architectural ambient", llm)  # type: ignore[arg-type]

    assert len(llm.prompts) == 2
    assert "clip 1=wide, clip 2=medium, clip 3=medium_close" in llm.prompts[0]
    assert "NEVER mention these prior settings or objects in motion prompts" in llm.prompts[1]

    # Chapter 2 motion prompts never reference chapter 1's pond/cedar setting.
    ch2_shots = [s for s in manifest.shots if s.chapter_id == "ch02"]
    assert len(ch2_shots) == 3
    for shot in ch2_shots:
        assert "cedar" not in shot.motion_prompt.lower()
        assert "pond" not in shot.motion_prompt.lower()

    # Each chapter clip preserves its exact distinct per-clip motion & typed CameraMove.
    ch1_shots = [s for s in manifest.shots if s.chapter_id == "ch01"]
    assert [s.spec.camera_move for s in ch1_shots if s.spec is not None] == [
        CameraMove.SLOW_PUSH_IN,
        CameraMove.PAN_RIGHT,
        CameraMove.STATIC,
    ]
    assert [s.spec.camera_move for s in ch2_shots if s.spec is not None] == [
        CameraMove.TRACK_LATERAL,
        CameraMove.CRANE_RISE,
        CameraMove.STATIC,
    ]
    assert len({s.motion_prompt for s in ch1_shots}) == 3
    assert len({s.motion_prompt for s in ch2_shots}) == 3

    # Chapter motion_style falls back cleanly to first clip motion when omitted by LLM.
    assert "Low morning mist drifts across the still water surface" in (
        manifest.chapters[0].motion_style
    )

    # Composed motion prompts reflect each clip's distinct camera move.
    assert "Steady locked-off camera." in prompts.compose_motion_prompt(manifest, ch1_shots[2])
    assert "Fluid rising crane move." in prompts.compose_motion_prompt(manifest, ch2_shots[1])


def test_mix_planner_coerces_camera_moves_dedupes_motions_and_preserves_slot_alignment() -> None:
    chapters = [
        AnalyzedChapter(
            id="ch01", index=0, start=0.0, end=24.0, title="Glass Tide", bpm=118.0, energy=0.55
        )
    ]
    llm = _RecordingMixLLM(
        [
            {
                "style": "Minimalist glass architecture",
                "chapters": [
                    {
                        "id": "ch01",
                        "environment": "Translucent glass atrium above tidal pools",
                        "palette": "seafoam, frosted white, deep slate",
                        "lighting": "cool overcast skylight refracting through ripples",
                        "motion_style": "Gentle caustics gliding across wet glass",
                        "clip_prompts": [
                            "Wide vaulted glass gallery over dark tide",
                            "Medium refracted ripples across translucent walls",
                            "Close detail of water beads on frosted glass panes",
                        ],
                        # Slot 0 & 1 accidentally duplicate identical motion; slot 2 is null.
                        "clip_motion_prompts": [
                            "Refracted water caustics ripple across translucent panels",
                            "Refracted water caustics ripple across translucent panels",
                            None,
                        ],
                        # Hyphenated string, invalid string (slot 1 fallback), uppercase static.
                        "clip_camera_moves": ["slow-push-in", "invalid_move_xyz", "STATIC"],
                    }
                ],
            }
        ]
    )
    cfg = _make_config(clips_per_segment=3)
    manifest = build_mix_manifest(cfg, _make_analysis(chapters), "Glass architecture", llm)  # type: ignore[arg-type]

    assert len(manifest.shots) == 3
    c1, c2, c3 = manifest.shots
    assert c1.spec is not None and c2.spec is not None and c3.spec is not None

    # Slot alignment preserved: slot 0 coerced, slot 1 fell back cleanly, slot 2 kept STATIC.
    assert c1.spec.camera_move is CameraMove.SLOW_PUSH_IN
    assert c2.spec.camera_move is CameraMove.PAN_RIGHT
    assert c3.spec.camera_move is CameraMove.STATIC

    # All 3 motion prompts are distinct despite duplicate slot 1 and null slot 2.
    assert len({c1.motion_prompt, c2.motion_prompt, c3.motion_prompt}) == 3
    assert "Refracted water caustics" in c1.motion_prompt
    assert "Refracted water caustics" in c2.motion_prompt
    assert "Gentle caustics gliding across wet glass" in c3.motion_prompt


def test_mix_planner_legacy_llm_without_per_clip_fields_varies_motion_and_camera_moves() -> None:
    """Legacy LLMs returning only chapter-level motion_style remain fully backward-compatible."""
    chapters = [
        AnalyzedChapter(
            id="ch01", index=0, start=0.0, end=20.0, title="Nocturne", bpm=104.0, energy=0.30
        ),
        AnalyzedChapter(
            id="ch02", index=1, start=20.0, end=40.0, title="Surge", bpm=140.0, energy=0.88
        ),
    ]
    llm = _RecordingMixLLM(
        [
            {
                "style": "Analog architectural ambient visuals",
                "chapters": [
                    {
                        "id": "ch01",
                        "environment": "Quiet basalt courtyard under starlight",
                        "palette": "midnight navy, silver, slate",
                        "lighting": "cool starlight rim over dark stone",
                        "motion_style": "Slow nocturnal mist curling over dark stone",
                        "clip_prompts": [
                            "Wide basalt courtyard beneath open night sky",
                            "Medium reflection pool framing silver cloud drift",
                            "Tight detail of dew droplets across carved basalt",
                        ],
                    },
                    {
                        "id": "ch02",
                        "environment": "Brass acoustic dome with sweeping warm light shafts",
                        "palette": "burnished brass, deep ochre, charcoal",
                        "lighting": "warm directional beams cutting through warm haze",
                        "motion_style": "Rhythmic golden light curtains pulsing through haze",
                        "clip_prompts": [
                            "Wide bronze vaulted ceiling lit by radiant shafts",
                            "Medium reflections shimmering across ribbed brass arches",
                            "Tight detail of luminous dust particles inside a light beam",
                        ],
                    },
                ],
            }
        ]
    )
    cfg = _make_config(clips_per_segment=3)
    manifest = build_mix_manifest(cfg, _make_analysis(chapters), "Analog ambient", llm)  # type: ignore[arg-type]

    for ch_id in ("ch01", "ch02"):
        ch_shots = [s for s in manifest.shots if s.chapter_id == ch_id]
        assert len(ch_shots) == 3
        # Distinct motion_prompt across all 3 clips; never identical chapter duplicates.
        assert len({s.motion_prompt for s in ch_shots}) == 3
        # Distinct CameraMove values; never hardcoded SLOW_PUSH_IN across all clips.
        moves = [s.spec.camera_move for s in ch_shots if s.spec is not None]
        assert len(set(moves)) == 3
        # Tighter MEDIUM_CLOSE textural detail defaults to locked STATIC frame.
        close_shot = next(s for s in ch_shots if s.framing is Framing.MEDIUM_CLOSE)
        assert close_shot.spec is not None and close_shot.spec.camera_move is CameraMove.STATIC


def test_mix_planner_populates_set_design_lighting_and_visual_bible_palette_and_lighting() -> None:
    chapters = [
        AnalyzedChapter(
            id="ch01", index=0, start=0.0, end=15.0, title="First", bpm=100.0, energy=0.35
        ),
        AnalyzedChapter(
            id="ch02", index=1, start=15.0, end=30.0, title="Second", bpm=126.0, energy=0.60
        ),
        AnalyzedChapter(
            id="ch03", index=2, start=30.0, end=45.0, title="Third", bpm=136.0, energy=0.82
        ),
    ]
    cfg = _make_config(clips_per_segment=3)
    manifest = build_mix_manifest(cfg, _make_analysis(chapters), "", llm=None)

    # Every chapter SetDesign carries its chapter's lighting string (never blank).
    assert len(manifest.visual_bible.settings) == 3
    for set_design, chapter in zip(manifest.visual_bible.settings, manifest.chapters, strict=True):
        assert set_design.name == chapter.id
        assert set_design.lighting
        assert set_design.lighting == chapter.lighting

    # VisualBible top-level palette and lighting are populated and accurate.
    assert manifest.visual_bible.palette
    assert manifest.visual_bible.lighting
    for chapter in manifest.chapters:
        assert chapter.palette in manifest.visual_bible.palette
        assert chapter.lighting in manifest.visual_bible.lighting

    # Per-chapter still prompts still isolate each chapter's own palette and lighting.
    ch1_still = prompts.compose_still_prompt(manifest, manifest.shot("ch01_c01"))
    ch2_still = prompts.compose_still_prompt(manifest, manifest.shot("ch02_c01"))
    assert manifest.chapters[0].palette in ch1_still
    assert manifest.chapters[1].palette not in ch1_still
    assert manifest.chapters[1].palette in ch2_still
    assert manifest.chapters[0].palette not in ch2_still

    # Generated manifest passes full static prompt lint cleanly (including bible & shots).
    lint_report = lint_manifest_prompts(manifest, include_bible=True, include_asset_prompts=True)
    assert lint_report.issues == []


def test_summarize_chapter_field_deduplicates_and_bounds_long_mixes() -> None:
    assert _summarize_chapter_field(["", "  "]) == ""
    assert _summarize_chapter_field(["deep cyan and silver"]) == "deep cyan and silver"
    assert (
        _summarize_chapter_field(["deep cyan and silver", "Deep Cyan And Silver."])
        == "deep cyan and silver"
    )

    many = [f"chapter palette tone {i}" for i in range(1, 9)]
    summary = _summarize_chapter_field(many, max_items=4, max_chars=240)
    assert "(+4 more chapter variations)" in summary
    assert len(summary) <= 240

    huge = [f"chapter {i} very long atmospheric descriptive palette phrase " * 2 for i in range(6)]
    bounded = _summarize_chapter_field(huge, max_items=4, max_chars=120)
    assert len(bounded) <= 120
    assert bounded.endswith("...")

    single_huge = _summarize_chapter_field(["warm amber velvet glow " * 12], max_chars=80)
    assert len(single_huge) <= 80
    assert single_huge.endswith("...")


def test_mix_variant_motion_cues_stay_clean_of_camera_and_text_trespass() -> None:
    banned = ("camera", "cinematic", "signage", "subtitle", "no text", "watermark", "#")
    for cue in _VARIANT_MOTION_CUES:
        low = cue.lower()
        assert [w for w in banned if w in low] == [], cue


def test_sf171_features_work_cleanly_across_all_visual_pacing_modes() -> None:
    """SF-171 per-clip motion/CameraMove & lighting/palette stay harmonized with SF-178 pacing."""
    chapters = [
        AnalyzedChapter(
            id=f"ch{i + 1:02d}",
            index=i,
            start=float(i * 30),
            end=float((i + 1) * 30),
            title=f"Track {i + 1}",
            bpm=116.0 + (i % 3) * 8.0,
            energy=0.35 + 0.08 * i,
        )
        for i in range(6)
    ]
    analysis = _make_analysis(chapters)

    # 1. living_scene: strictly STATIC camera even if LLM sends kinetic clip_camera_moves,
    # scrubs camera travel from clip_motion_prompts, and populates SetDesign/VisualBible lighting.
    llm_living = _RecordingMixLLM(
        [
            {
                "style": "Quiet glass architecture",
                "chapters": [
                    {
                        "id": ch.id,
                        "environment": "Still sunken glass courtyard",
                        "palette": f"slate blue and tone {ch.index}",
                        "lighting": f"soft overcast skylight {ch.index}",
                        "clip_prompts": ["Wide balanced view across sunken glass courtyard"],
                        "clip_motion_prompts": ["Camera glides forward across wet stone"],
                        "clip_camera_moves": ["track_lateral"],
                    }
                    for ch in chapters
                ],
            }
        ]
    )
    cfg_living = _make_config(clips_per_segment=3)
    cfg_living.mix.visual_pacing = "living_scene"
    m_living = build_mix_manifest(cfg_living, analysis, "Quiet glass", llm_living)  # type: ignore[arg-type]
    assert len(m_living.shots) == 6
    assert all(
        s.spec is not None and s.spec.camera_move is CameraMove.STATIC for s in m_living.shots
    )
    assert all("glides forward" not in s.motion_prompt.lower() for s in m_living.shots)
    assert m_living.visual_bible.palette and m_living.visual_bible.lighting
    assert all(sd.lighting for sd in m_living.visual_bible.settings)

    # 2. visual_acts & unified_pool: distinct per-clip motion & CameraMove + populated bible/sets.
    for pacing in ("visual_acts", "unified_pool", "per_track"):
        cfg = _make_config(clips_per_segment=3)
        cfg.mix.visual_pacing = pacing  # type: ignore[assignment]
        manifest = build_mix_manifest(cfg, analysis, "", llm=None)
        assert manifest.visual_bible.palette
        assert manifest.visual_bible.lighting
        assert all(sd.lighting for sd in manifest.visual_bible.settings)
        for ch in manifest.chapters:
            ch_shots = [s for s in manifest.shots if s.chapter_id == ch.id]
            assert len({s.motion_prompt for s in ch_shots}) == 3
            moves = [s.spec.camera_move for s in ch_shots if s.spec is not None]
            assert len(set(moves)) >= 2
        assert lint_manifest_prompts(manifest, include_bible=True).issues == []


class _EchoMixLLM:
    """Replies with one empty-bodied chapter per requested id and records each user prompt."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete_json(self, *, system: str, content, schema):  # noqa: ANN001
        text = "\n\n".join(
            block["text"] if isinstance(block, dict) and "text" in block else str(block)
            for block in content
        )
        self.prompts.append(text)
        ids = [
            line.split("id=", 1)[1].split(" ", 1)[0]
            for line in text.split("CHAPTERS TO DIRECT:\n", 1)[1].splitlines()
        ]
        return schema.model_validate(
            {
                "chapters": [
                    {
                        "id": cid,
                        "environment": f"Quiet glass atrium {cid}",
                        "palette": f"pale teal {cid}",
                        "lighting": f"soft overcast glow {cid}",
                        "motion_style": "",
                    }
                    for cid in ids
                ]
            }
        )


def test_visual_acts_prompt_reports_shifted_clip_framings_for_later_act_members() -> None:
    """Act members after the first use a shifted framing cycle; the LLM must be told so."""
    chapters = [
        AnalyzedChapter(
            id=f"ch{i + 1:02d}",
            index=i,
            start=i * 20.0,
            end=(i + 1) * 20.0,
            title=f"Track {i + 1}",
            bpm=120.0,
            energy=0.5,
        )
        for i in range(8)
    ]
    cfg = _make_config(clips_per_segment=2, shots_per_request=8)
    cfg.mix.visual_pacing = "visual_acts"
    llm = _EchoMixLLM()
    manifest = build_mix_manifest(cfg, _make_analysis(chapters), "Ambient", llm)  # type: ignore[arg-type]

    lines = {
        line.split("id=", 1)[1].split(" ", 1)[0]: line
        for line in llm.prompts[0].splitlines()
        if line.startswith("- id=")
    }
    for ch in manifest.chapters:
        shot_framings = [s.framing.value for s in manifest.shots if s.chapter_id == ch.id]
        expected = ", ".join(f"clip {i + 1}={f}" for i, f in enumerate(shot_framings))
        if shot_framings == ["wide", "medium"]:
            assert "clip_framings=" not in lines[ch.id]
        else:
            assert f"clip_framings=({expected})" in lines[ch.id]
    # The second member of Act 1 is planned medium_close/wide, never the default wide/medium.
    assert "clip_framings=(clip 1=medium_close, clip 2=wide)" in lines["ch02"]


def test_mix_plate_prompt_uses_own_chapter_palette_not_mix_wide_summary() -> None:
    chapters = [
        AnalyzedChapter(
            id=f"ch{i + 1:02d}",
            index=i,
            start=i * 20.0,
            end=(i + 1) * 20.0,
            title=f"Track {i + 1}",
            bpm=120.0,
            energy=0.5,
        )
        for i in range(4)
    ]
    manifest = build_mix_manifest(_make_config(), _make_analysis(chapters), "Ambient", None)
    palettes = {ch.id: ch.palette for ch in manifest.chapters}
    assert len(set(palettes.values())) > 1
    for ch_id, own in palettes.items():
        plate = prompts.plate_prompt(manifest, ch_id)
        assert own.rstrip(".") in plate
        for other_id, other in palettes.items():
            if other != own:
                assert other.rstrip(".") not in plate, (ch_id, other_id)
