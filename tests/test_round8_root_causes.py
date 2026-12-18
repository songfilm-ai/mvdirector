# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Generalized, song-agnostic regression tests for Round 8 root-cause fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mvdirector import api
from mvdirector.comfy.router import hydrate_workflow_profile_capabilities
from mvdirector.config import ProfileEntryConfig, ProjectConfig, QCConfig, VideoQCConfig
from mvdirector.generation.preflight import lint_reference_coverage
from mvdirector.models import (
    Analysis,
    AudioSlice,
    Character,
    Framing,
    Manifest,
    PropDesign,
    SectionBeat,
    SetDesign,
    Shot,
    ShotType,
    SongInterpretation,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import planner, prompts
from mvdirector.planning.scored_cutter import _hard_anchors
from mvdirector.qc import syncnet as syncnet_mod
from mvdirector.qc.video import VideoQC
from mvdirector.qc.vision import VisionJudge


def _make_manifest(**kwargs: Any) -> Manifest:
    defaults: dict[str, Any] = {"title": "Test Track", "duration": 60.0, "fps": 24, "shots": []}
    defaults.update(kwargs)
    return Manifest(**defaults)


def _make_shot(
    shot_id: str = "s001",
    *,
    index: int = 0,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.MEDIUM_CLOSE,
    section: str = "Chorus",
    setting: str = "Neon Stage",
    still_prompt: str = "Medium close-up of the vocalist under stage lights.",
    motion_prompt: str = "Sings into the lens with steady head nods.",
    lyrics: str = "Hold the light through the storm",
    props: list[str] | None = None,
    singers: list[str] | None = None,
    character: str | None = "lead",
    characters: list[str] | None = None,
) -> Shot:
    start = index * 3.0
    end = (index + 1) * 3.0
    return Shot(
        id=shot_id,
        index=index,
        start=start,
        end=end,
        audio_slice=AudioSlice(path=f"audio/{shot_id}.wav", start=start, end=end, head_handle=0.0),
        num_frames=73,
        type=shot_type,
        framing=framing,
        section=section,
        setting=setting,
        still_prompt=still_prompt,
        motion_prompt=motion_prompt,
        lyrics=lyrics,
        props=props or [],
        singers=singers or [],
        character=character,
        characters=characters or [],
    )


def _write_stationary_bindings(path: Path, *, supports_camera_motion: bool) -> None:
    payload = {
        "workflow": f"{path.stem.replace('.bindings', '')}.api.json",
        "inputs": {"positive_prompt": [{"node": "1", "field": "text"}]},
        "output": {"node": "2"},
        "profile": {
            "id": path.stem.replace(".bindings", ""),
            "capabilities": {
                "modality": "video",
                "inputs": ["single_still", "audio_stem"],
                "outputs_audio": True,
                "supports_camera_motion": supports_camera_motion,
            },
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Capability hydration from comfy.workflows & profiles into planning
# ---------------------------------------------------------------------------


def test_hydrate_workflow_profile_capabilities_reads_comfy_workflows_and_duet_slot(
    tmp_path: Path,
) -> None:
    wf_dir = tmp_path / "workflows"
    _write_stationary_bindings(wf_dir / "avatar_solo.bindings.json", supports_camera_motion=False)
    _write_stationary_bindings(wf_dir / "avatar_duet.bindings.json", supports_camera_motion=False)
    _write_stationary_bindings(wf_dir / "full_av.bindings.json", supports_camera_motion=True)

    cfg = ProjectConfig()
    cfg.comfy.workflows["lipsync"] = "avatar_solo.bindings.json"
    cfg.comfy.workflows["lipsync_duet"] = "avatar_duet.bindings.json"
    # Existing profile with capabilities=None should also be hydrated from bindings.
    cfg.profiles["custom_ls"] = ProfileEntryConfig(workflow="avatar_solo.bindings.json")
    assert cfg.profiles["custom_ls"].capabilities is None

    hydrated = hydrate_workflow_profile_capabilities(cfg, tmp_path)
    assert hydrated.profiles["lipsync"].capabilities is not None
    assert hydrated.profiles["lipsync"].capabilities.supports_camera_motion is False
    assert hydrated.profiles["lipsync_duet"].capabilities is not None
    assert hydrated.profiles["lipsync_duet"].capabilities.supports_camera_motion is False
    assert hydrated.profiles["custom_ls"].capabilities is not None
    assert hydrated.profiles["custom_ls"].capabilities.supports_camera_motion is False

    solo_shot = _make_shot("s001", shot_type=ShotType.LIPSYNC, singers=["lead"])
    duet_shot = _make_shot("s002", shot_type=ShotType.LIPSYNC, singers=["lead", "partner"])
    manifest = _make_manifest(shots=[solo_shot, duet_shot])
    assert planner._shot_profile_supports_camera_motion(solo_shot, hydrated, manifest) is False
    assert planner._shot_profile_supports_camera_motion(duet_shot, hydrated, manifest) is False

    # Non-stationary solo + stationary duet differentiates cleanly by duet status.
    cfg_mixed = ProjectConfig()
    cfg_mixed.comfy.workflows["lipsync"] = "full_av.bindings.json"
    cfg_mixed.comfy.workflows["lipsync_duet"] = "avatar_duet.bindings.json"
    hydrated_mixed = hydrate_workflow_profile_capabilities(cfg_mixed, tmp_path)
    assert planner._shot_profile_supports_camera_motion(solo_shot, hydrated_mixed, manifest) is True
    assert (
        planner._shot_profile_supports_camera_motion(duet_shot, hydrated_mixed, manifest) is False
    )


def test_hydrate_workflow_profile_capabilities_rejects_path_traversal(tmp_path: Path) -> None:
    outside = tmp_path.parent / "escaped.bindings.json"
    _write_stationary_bindings(outside, supports_camera_motion=False)
    try:
        proj = tmp_path / "proj"
        (proj / "workflows").mkdir(parents=True)
        cfg = ProjectConfig()
        cfg.comfy.workflows["lipsync"] = "../../escaped.bindings.json"
        hydrated = hydrate_workflow_profile_capabilities(cfg, proj)
        assert "lipsync" not in hydrated.profiles

        # Symlink inside workflows/ pointing outside workflows/ must also be rejected.
        sibling = proj / "sibling.bindings.json"
        _write_stationary_bindings(sibling, supports_camera_motion=False)
        (proj / "workflows" / "link.bindings.json").symlink_to(sibling)
        cfg_sym = ProjectConfig()
        cfg_sym.comfy.workflows["lipsync"] = "link.bindings.json"
        assert "lipsync" not in hydrate_workflow_profile_capabilities(cfg_sym, proj).profiles

        # Null-byte and control-char paths must be rejected without raising.
        cfg_nul = ProjectConfig()
        cfg_nul.comfy.workflows["lipsync"] = "bad\x00.bindings.json"
        assert "lipsync" not in hydrate_workflow_profile_capabilities(cfg_nul, proj).profiles
    finally:
        outside.unlink(missing_ok=True)


def test_api_plan_hydrates_bindings_and_constrains_stationary_lipsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_dir = tmp_path / "demo_song"
    api.init_project(proj_dir)
    project = api.open_project(proj_dir)
    wf_dir = project.root / project.config.comfy.workflows_dir
    _write_stationary_bindings(wf_dir / "talking_head.bindings.json", supports_camera_motion=False)
    project.config.comfy.workflows["lipsync"] = "talking_head.bindings.json"
    project.config.profiles = {}

    # Minimal analysis & inputs
    analysis = Analysis(
        duration=6.0,
        tempo_bpm=100.0,
        beats=[0.0, 0.6, 1.2, 1.8, 2.4, 3.0],
        bars=[0.0, 2.4, 4.8],
        bar_intensity=[0.5, 0.8, 0.7],
        vocal_windows=[],
    )
    project.save_analysis(analysis)
    (project.root / "inputs" / "lyrics.txt").write_text(
        "[Chorus]\nSing into the bright horizon\n", encoding="utf-8"
    )
    (project.root / "inputs" / "style.md").write_text("Warm cinematic pop.", encoding="utf-8")

    captured_configs: list[ProjectConfig] = []

    def _fake_build_manifest(config: ProjectConfig, *args: Any, **kwargs: Any) -> Manifest:
        captured_configs.append(config)
        return _make_manifest(shots=[_make_shot()])

    monkeypatch.setattr(api, "build_manifest", _fake_build_manifest)
    api.plan(project, overwrite=True)

    assert len(captured_configs) == 1
    passed = captured_configs[0]
    assert "lipsync" in passed.profiles
    assert passed.profiles["lipsync"].capabilities is not None
    assert passed.profiles["lipsync"].capabilities.supports_camera_motion is False


# ---------------------------------------------------------------------------
# 2. Stationary lip-sync motion sanitization edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_motion",
    [
        "The camera backs away ahead of him while he sings intensely.",
        "The camera backs up slowly as she belts the hook.",
        "The camera retreats ahead of the singer with weighted bounce.",
        "The camera trucks left while the vocalist delivers the verse.",
        "The camera pedestals up as she hits the high note.",
        "The camera strafes right during the chorus.",
        "He paces across the neon balcony singing with conviction.",
        "She walks forward down the narrow corridor singing passionately.",
        "He strides toward the lens rapping with crisp head nods on the snare.",
    ],
)
def test_constrain_stationary_lipsync_motion_strips_retreat_and_trailing_paths(
    raw_motion: str,
) -> None:
    assert prompts.has_camera_or_subject_travel(
        raw_motion
    ) or prompts._has_active_unnegated_camera_move(raw_motion)
    constrained = prompts.constrain_stationary_lipsync_motion(raw_motion)
    assert not prompts.has_camera_or_subject_travel(constrained), constrained
    assert not prompts._has_active_unnegated_camera_move(constrained), constrained
    # Never leave trailing path nouns orphaned after locomotion substitution.
    assert "down the narrow corridor" not in constrained.lower()
    assert "across the neon balcony" not in constrained.lower()
    assert "toward the lens" not in constrained.lower()
    assert "ahead of him" not in constrained.lower()
    # Never duplicate breathing/head-movement phrasing back-to-back.
    assert constrained.lower().count("subtle breathing") <= 1, constrained
    assert constrained.lower().count("natural head movement") <= 1, constrained


def test_constrain_stationary_lipsync_preserves_negated_and_non_subject_motion() -> None:
    negated = (
        "Static tripod shot, no camera retreat or dolly; rain runs down the window as she sings."
    )
    assert prompts.constrain_stationary_lipsync_motion(negated) == negated
    gesture = "Held frame as he runs his fingers along the guitar neck while singing."
    assert prompts.has_camera_or_subject_travel(gesture) is False
    assert prompts.constrain_stationary_lipsync_motion(gesture) == gesture


# ---------------------------------------------------------------------------
# 3. Collective-aware cutaway rescue vs solitary uninhabited cutaway
# ---------------------------------------------------------------------------


def test_cutaway_rescue_preserves_anonymous_collective_atmosphere() -> None:
    bible = VisualBible(
        interpretation=SongInterpretation(
            meaning="A festival anthem about dancing together under summer lights.",
            tone="Resolute and uplifting",
            section_beats=[
                SectionBeat(
                    section="Chorus",
                    emotion="Collective resolve and energy",
                    visual_beat=(
                        "A packed outdoor plaza with anonymous dancers seen only as "
                        "silhouettes and moving feet."
                    ),
                    blocking=(
                        "Lead vocalist at front; anonymous crowd silhouettes fill the background."
                    ),
                ),
                SectionBeat(
                    section="Verse 1",
                    emotion="Quiet introspection",
                    visual_beat="Solo singer in an empty recording booth.",
                    blocking="Solo performer alone in the booth.",
                ),
            ],
        ),
        settings=[
            SetDesign(
                name="Festival Plaza",
                description="Lantern-lit stone plaza at dusk.",
                sections=["Chorus"],
            ),
            SetDesign(
                name="Recording Booth",
                description="Wood-paneled studio booth.",
                sections=["Verse 1"],
            ),
        ],
        props=[
            PropDesign(
                id="snare",
                name="Brass drum",
                description="A cylindrical brass drum with worn tension rods.",
                sections=["Chorus"],
            )
        ],
    )

    chorus_shot = _make_shot(
        "s010",
        shot_type=ShotType.BROLL,
        section="Chorus",
        setting="Festival Plaza",
        props=["snare"],
    )
    planner.apply_rule_based_cutaway(chorus_shot, bible, allow_bible_prop_lookup=True)
    assert "uninhabited" not in chorus_shot.still_prompt.lower()
    assert "no recognizable faces" in chorus_shot.still_prompt.lower()
    assert "uninhabited" not in chorus_shot.motion_prompt.lower()

    verse_shot = _make_shot(
        "s002", shot_type=ShotType.BROLL, section="Verse 1", setting="Recording Booth"
    )
    planner.apply_rule_based_cutaway(verse_shot, bible, allow_bible_prop_lookup=False)
    assert "uninhabited" in verse_shot.still_prompt.lower()
    assert "uninhabited" in verse_shot.motion_prompt.lower()


# ---------------------------------------------------------------------------
# 4. Character sheet hood-priming guard & derived plate set-dressing carry-over
# ---------------------------------------------------------------------------


def test_sheet_prompt_omits_hood_priming_for_bareheaded_cast_and_keeps_it_for_hooded_cast() -> None:
    bare_manifest = _make_manifest(
        character=Character(
            name="Elena",
            appearance="A woman in her late 20s with warm olive skin and dark wavy hair.",
            wardrobe=[
                WardrobeState(
                    id="coat", description="Tailored camel wool overcoat and leather boots."
                ),
                WardrobeState(id="shirt", description="Linen button-up shirt with rolled sleeves."),
            ],
        ),
        shots=[],
    )
    base_prompt = prompts.sheet_prompt(bare_manifest, "grid")
    state_prompt = prompts.state_sheet_prompt(bare_manifest, "shirt", "grid")
    assert "hood down" not in base_prompt.lower()
    assert "raised hood" not in base_prompt.lower()
    assert "hood" not in state_prompt.lower()
    assert "panel 4 must match only the new wardrobe" in state_prompt.lower()

    hooded_manifest = _make_manifest(
        character=Character(
            name="Kenji",
            appearance="A man in his early 20s with short black hair.",
            wardrobe=[
                WardrobeState(
                    id="hood_up", description="Heavy charcoal cotton hoodie with hood up."
                ),
                WardrobeState(
                    id="hood_down", description="Heavy charcoal cotton hoodie with hood down."
                ),
            ],
        ),
        shots=[],
    )
    assert "hood" in prompts.sheet_prompt(hooded_manifest, "grid").lower()
    assert "hood" in prompts.state_sheet_prompt(hooded_manifest, "hood_down", "grid").lower()


def test_plate_edit_prompt_carries_over_parent_persistent_set_dressing() -> None:
    manifest = _make_manifest(
        visual_bible=VisualBible(
            settings=[
                SetDesign(
                    name="Stone Stairwell",
                    description="Narrow stone stairwell under a warm caged lamp.",
                    set_dressing=["chalk marks scratched along the stone wall", "iron railing"],
                ),
                SetDesign(
                    name="Rainy Stairwell",
                    description="The stairwell cooled by blue rain light through the window.",
                    parent_set="Stone Stairwell",
                    set_dressing=["rain-streaked window"],
                ),
            ]
        ),
        shots=[],
    )
    prompt = prompts.plate_edit_prompt(manifest, "Rainy Stairwell", "Stone Stairwell")
    assert "chalk marks scratched along the stone wall" in prompt
    assert "iron railing" in prompt


# ---------------------------------------------------------------------------
# 5. B-roll hands skin continuity & expanded hero prop description budget
# ---------------------------------------------------------------------------


def test_compose_still_clauses_preserves_broll_hands_skin_tone_and_longer_prop_details() -> None:
    manifest = _make_manifest(
        character=Character(
            name="Solo Lead",
            appearance="A musician in his 30s with deep brown skin and short coiled hair.",
            wardrobe=[WardrobeState(id="suit", description="Dark tailored wool suit.")],
        ),
        visual_bible=VisualBible(
            settings=[SetDesign(name="Brick Lane", description="Warm red-brick facades at dusk.")],
            props=[
                PropDesign(
                    id="brass_drum",
                    name="Marching snare",
                    description=(
                        "A cylindrical drum about 36 cm wide and 30 cm deep with an off-white "
                        "coated head. Its dented antique brass shell and tarnished chrome tension "
                        "rods catch warm amber light."
                    ),
                )
            ],
        ),
        shots=[],
    )
    shot = _make_shot(
        "s019",
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        setting="Brick Lane",
        still_prompt="Low side angle of two hands gripping wooden drumsticks over the drumhead.",
        props=["brass_drum"],
        character=None,
    )
    _, clauses = prompts.compose_still_clauses(manifest, shot)
    joined = " ".join(c.text for c in clauses)
    assert "deep brown skin" in joined.lower()
    assert "antique brass shell" in joined.lower()

    # Diverse multi-character casts must NOT force a single lead's skin tone onto anonymous hands.
    diverse_manifest = _make_manifest(
        characters={
            "a": Character(name="A", appearance="Singer with pale porcelain skin."),
            "b": Character(name="B", appearance="Singer with rich brown skin."),
        },
        visual_bible=manifest.visual_bible,
        shots=[],
    )
    _, diverse_clauses = prompts.compose_still_clauses(diverse_manifest, shot)
    assert not any(c.source == "broll_skin_continuity" for c in diverse_clauses)


# ---------------------------------------------------------------------------
# 6. Tone-conditioned vocal mood across somber vs upbeat/playful catalog songs
# ---------------------------------------------------------------------------


def test_somber_vocal_mood_protects_upbeat_pop_while_suppressing_smiles_on_grave_tracks() -> None:
    # Dark-to-light trance track: somber verse, euphoric chorus!
    mixed_manifest = _make_manifest(
        visual_bible=VisualBible(
            style="35mm gritty cinematic film",
            camera_physics="boom-bap handheld inertia",
            interpretation=SongInterpretation(
                tone="Somber and resolute, never melodramatic.",
                section_beats=[
                    SectionBeat(section="Verse 1", emotion="Grave urgency and quiet grief."),
                    SectionBeat(section="Final Chorus", emotion="Euphoric, joyful release."),
                ],
            ),
        ),
        shots=[],
    )
    grave_shot = _make_shot("s001", section="Verse 1")
    euphoric_shot = _make_shot("s002", section="Final Chorus")
    explicit_smile_shot = _make_shot(
        "s003", section="Verse 1", motion_prompt="He gives a bittersweet smile while singing."
    )
    negated_smile_shot = _make_shot(
        "s003b",
        section="Verse 1",
        still_prompt="No smiling, fierce gaze.",
        motion_prompt="Singing intensely without smiling.",
    )

    assert prompts.is_somber_vocal_mood(mixed_manifest, grave_shot) is True
    assert prompts.is_somber_vocal_mood(mixed_manifest, euphoric_shot) is False
    assert prompts.is_somber_vocal_mood(mixed_manifest, explicit_smile_shot) is False
    assert prompts.is_somber_vocal_mood(mixed_manifest, negated_smile_shot) is True

    negated_upbeat_manifest = _make_manifest(
        visual_bible=VisualBible(
            interpretation=SongInterpretation(
                tone="Somber and resolute",
                section_beats=[SectionBeat(section="Verse 1", emotion="Quiet grief without joy.")],
            )
        ),
        shots=[],
    )
    assert prompts.is_somber_vocal_mood(negated_upbeat_manifest, grave_shot) is True

    grave_cue = prompts._vocal_performance_cue(mixed_manifest, grave_shot)
    euphoric_cue = prompts._vocal_performance_cue(mixed_manifest, euphoric_shot)
    assert "unsmiling" in grave_cue.lower()
    assert "unsmiling" not in euphoric_cue.lower()

    spec = VisionJudge.specification(grave_shot, mixed_manifest)
    assert "Emotional tone:" in spec
    assert "avoid cheerful toothy smiles" in spec.lower()

    # Pure bubblegum / comedic track is never flagged somber.
    playful_manifest = _make_manifest(
        visual_bible=VisualBible(
            interpretation=SongInterpretation(tone="Playful, bubblegum, comedic and upbeat.")
        ),
        shots=[],
    )
    assert prompts.is_somber_vocal_mood(playful_manifest, _make_shot("s004")) is False


# ---------------------------------------------------------------------------
# 7. StableSyncNet visual embedding cache across decoy shifts
# ---------------------------------------------------------------------------


def test_syncnet_visual_features_encoded_once_across_real_and_decoy_shifts(tmp_path: Path) -> None:
    import soundfile as sf

    visual_calls = 0
    audio_calls = 0

    class _FakeFaces:
        def faces(self, frame: np.ndarray) -> list[Any]:
            from mvdirector.qc.faces import Face

            return [Face(height_fraction=0.5, bbox=(16, 16, 48, 48), confidence=0.99)]

    class _CountingSyncNet(syncnet_mod.StableSyncNetScorer):
        def __init__(self) -> None:
            # Pass a stub _encoder during init so the test does not require optional PyTorch in CI,
            # then clear _encoder to exercise the real cached visual-embedding production branch.
            super().__init__(face_analyzer=_FakeFaces(), _encoder=lambda v, a: (v, a))
            self._encoder = None

        def _encode_visual_from_crops(self, crops: list[np.ndarray], n_windows: int) -> np.ndarray:
            nonlocal visual_calls
            visual_calls += 1
            rng = np.random.default_rng(42)
            return rng.standard_normal((n_windows, 64)).astype(np.float32)

        def _encode_audio(self, audio_windows: np.ndarray) -> np.ndarray:
            nonlocal audio_calls
            audio_calls += 1
            rng = np.random.default_rng(audio_calls)
            return rng.standard_normal((len(audio_windows), 64)).astype(np.float32)

    scorer = _CountingSyncNet()
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(50)]
    sr = 16000
    mono = (0.5 * np.sin(np.linspace(0, 200, sr * 2, dtype=np.float32))).astype(np.float32)
    wav_path = tmp_path / "slice.wav"
    sf.write(str(wav_path), mono, sr)
    from mvdirector.config import VideoConfig

    qc = VideoQC(
        QCConfig(
            lipsync_backend="stable_syncnet",
            video=VideoQCConfig(lipsync_decoy_shifts=[0.6, 0.9, 1.2]),
        ),
        VideoConfig(),
        _FakeFaces(),
        None,
        None,
        lipsync_scorer=scorer,
    )
    shot = _make_shot("s001", shot_type=ShotType.LIPSYNC)
    manifest = _make_manifest(shots=[shot])
    checks = qc._lipsync_checks(frames, 25.0, shot, manifest, wav_path)
    assert len(checks) == 2
    assert visual_calls == 1, (
        f"Expected 1 cached visual pass across real + decoys, got {visual_calls}"
    )
    assert audio_calls >= 3


# ---------------------------------------------------------------------------
# 8. Inferred [Bridge] preservation & preflight false-positive suppression
# ---------------------------------------------------------------------------


def test_inferred_bridge_anchor_not_deleted_by_earlier_audio_cue() -> None:
    from mvdirector.config import VideoConfig
    from mvdirector.models import CutFeatures, LyricLine
    from mvdirector.planning.scored_cutter import _context

    bars = [float(i * 2) for i in range(40)]
    beats = [float(i) * 0.5 for i in range(160)]
    analysis = Analysis(
        duration=80.0,
        tempo_bpm=120.0,
        beats=beats,
        bars=bars,
        bar_intensity=[0.5] * len(bars),
        vocal_windows=[],
        lyric_tags_inferred=True,
        lyric_lines=[
            LyricLine(text="verse line", start=0.0, end=20.0, section="Verse 1"),
            LyricLine(text="chorus line", start=20.0, end=40.0, section="Chorus"),
            LyricLine(text="verse three line", start=40.0, end=54.0, section="Verse 3"),
            LyricLine(text="bridge contrast line", start=54.0, end=66.0, section="Bridge"),
            LyricLine(text="final chorus line", start=66.0, end=80.0, section="Chorus"),
        ],
        cut_features=CutFeatures(
            # Two audio structure signals agree 1 bar (2s) BEFORE [Bridge] at 54.0s
            novelty_boundaries=[52.0],
            bass_entries=[52.0],
        ),
    )
    ctx = _context(analysis, VideoConfig(), None)
    anchors, _, _ = _hard_anchors(ctx, handoff_cuts=[])
    assert any(abs(a - 54.0) <= 0.5 for a in anchors), (
        f"Inferred [Bridge] at 54s dropped: {anchors}"
    )


def test_preflight_ignores_camera_angles_and_declared_wardrobe_base_nouns() -> None:
    manifest = _make_manifest(
        character=Character(
            name="Singer",
            appearance="A vocalist with dark eyes.",
            wardrobe=[
                WardrobeState(id="winter", description="Charcoal wool overcoat and leather boots.")
            ],
        ),
        visual_bible=VisualBible(
            settings=[
                SetDesign(
                    name="Hall",
                    description="Low-ceilinged hall.",
                    set_dressing=["folding tables", "wooden bookshelf"],
                )
            ]
        ),
        shots=[
            _make_shot(
                "s001",
                index=0,
                section="Verse 1",
                setting="Hall",
                still_prompt=(
                    "A frontal, oblique portrait of the Singer adjusting a coat "
                    "beside the folding tables."
                ),
            ),
            _make_shot(
                "s002",
                index=1,
                section="Chorus",
                setting="Hall",
                still_prompt="A frontal view as the coat swings near the wooden bookshelf.",
            ),
            _make_shot(
                "s003",
                index=2,
                section="Verse 2",
                setting="Hall",
                still_prompt=(
                    "A straight-on frontal angle showing the coat collar near the folding tables."
                ),
            ),
        ],
    )
    findings = lint_reference_coverage(manifest, undeclared_min_shots=2, undeclared_min_sections=2)
    undeclared_nouns = {f.noun for f in findings if not f.declared}
    assert "frontal" not in undeclared_nouns
    assert "oblique" not in undeclared_nouns
    assert "coat" not in undeclared_nouns
    assert "folding tables" not in undeclared_nouns
