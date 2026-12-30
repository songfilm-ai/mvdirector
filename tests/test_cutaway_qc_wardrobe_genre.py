# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression, boundary, concurrency, and adversarial tests for cutaway rescue, QC wardrobe
framing alignment, and texture-only genre inference.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from mvdirector.audio import genre as genre_mod
from mvdirector.comfy.workflow import Binding, OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.config import ProjectConfig
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import (
    AssetKind,
    AssetState,
    AssetStatus,
    AudioSlice,
    Character,
    Framing,
    ImageRole,
    Manifest,
    MusicalFeatures,
    PropDesign,
    SectionBeat,
    SetDesign,
    Shot,
    ShotType,
    SongInterpretation,
    TrackProfile,
    VideoRole,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import planner, prompts
from mvdirector.project import Project
from mvdirector.qc.factory import QualityGates
from mvdirector.qc.vision import VisionJudge, VisionVerdict
from mvdirector.retry import RetryPolicy

# ------------------------------------------------------------------ shared helpers


class _CapturingVisionLLM:
    def __init__(self) -> None:
        self.content: list[dict[str, Any]] = []

    def complete_json(
        self, *, system: str, content: list[dict[str, Any]], schema: type[Any]
    ) -> VisionVerdict:
        self.content = content
        return VisionVerdict(spec_match=0.92, artifact_free=0.94, character_match=0.91)


class _DummyComfy:
    def run(self, *args: Any, **kwargs: Any) -> list[Path]:  # pragma: no cover
        raise AssertionError("Dummy Comfy client should not be invoked")


class _StubGate:
    def evaluate(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise AssertionError("Stub gate should not be invoked")


def _make_template(name: str, modality: str = "image") -> WorkflowTemplate:
    ext = ".png" if modality == "image" else ".mp4"
    bindings = WorkflowBindings(
        workflow=f"{name}.api.json",
        inputs={"positive_prompt": [Binding(node="1", field="prompt")]},
        required=["positive_prompt"],
        output=OutputSpec(node="9", extensions=[ext]),
    )
    graph: dict[str, Any] = {
        "1": {"class_type": "Prompt", "inputs": {"prompt": ""}},
        "9": {"class_type": "Save", "inputs": {}},
    }
    return WorkflowTemplate(name, bindings, graph)


def _make_shot(
    shot_id: str,
    index: int,
    *,
    shot_type: ShotType = ShotType.LIPSYNC,
    framing: Framing = Framing.CLOSE_UP,
    section: str = "Verse 2",
    setting: str = "Glass Conservatory",
    intensity: float = 0.5,
    props: list[str] | None = None,
    camera_angle: str = "low three-quarter",
    look_direction: str = "screen_left",
    ots_shoulder: str = "right",
    allow_cuts: bool = True,
    lock_mouth: bool = True,
) -> Shot:
    return Shot(
        id=shot_id,
        index=index,
        start=float(index * 4),
        end=float((index + 1) * 4),
        type=shot_type,
        framing=framing,
        section=section,
        setting=setting,
        intensity=intensity,
        character="lead" if shot_type.shows_singer else None,
        characters=["lead"] if shot_type.shows_singer else [],
        singers=["lead"] if shot_type is ShotType.LIPSYNC else [],
        wardrobe="stage" if shot_type.shows_singer else None,
        character_wardrobes={"lead": "stage"} if shot_type.shows_singer else {},
        props=list(props) if props is not None else [],
        camera_angle=camera_angle,
        look_direction=look_direction,  # type: ignore[arg-type]
        ots_shoulder=ots_shoulder,  # type: ignore[arg-type]
        allow_cuts=allow_cuts,
        lock_mouth=lock_mouth,
        still_prompt="The vocalist singing into the lens.",
        motion_prompt="Subtle head tilt while delivering the chorus line.",
        image_role=ImageRole.SHEET_EDIT if shot_type.shows_singer else ImageRole.SCENE_STILL,
        video_role=(
            VideoRole.VOCAL_LIPSYNC_CLOSEUP
            if shot_type is ShotType.LIPSYNC
            else VideoRole.ATMOSPHERIC_CUTAWAY
        ),
        requires_audio_input=shot_type is ShotType.LIPSYNC,
        image_profile="still",
        video_profile="lipsync" if shot_type is ShotType.LIPSYNC else "broll",
        audio_slice=AudioSlice(
            path=f"assets/audio/{shot_id}.wav",
            start=float(index * 4),
            end=float((index + 1) * 4),
            head_handle=0.0,
        ),
        num_frames=97,
        still=AssetState(
            status=AssetStatus.PASSED,
            attempts_allowed=4,
            prompt_override="Custom override text",
            param_overrides={"steps": 28},
        ),
        video=AssetState(status=AssetStatus.PENDING, attempts_allowed=4),
    )


def _make_runner(tmp_path: Path, manifest: Manifest) -> ShotRunner:
    project = Project(root=tmp_path / "proj", config=ProjectConfig())
    project.root.mkdir(parents=True, exist_ok=True)
    templates = {
        "still": _make_template("still", "image"),
        "t2i": _make_template("t2i", "image"),
        "video": _make_template("video", "video"),
    }
    gates = QualityGates(
        image=_StubGate(),  # type: ignore[arg-type]
        video=_StubGate(),  # type: ignore[arg-type]
        face_analyzer=None,
    )
    return ShotRunner(
        project,
        manifest,
        _DummyComfy(),  # type: ignore[arg-type]
        gates,
        RetryPolicy(project.config.retry, 1, None),
        templates,
        RunBudget(10),
        max_concurrency=4,
    )


# ------------------------------------------------------------------ #10 cutaway rescue & planner


def test_cutaway_rescue_uses_bible_grounding_clears_stale_fields_and_rolls_back_losslessly(
    tmp_path: Path,
) -> None:
    shot = _make_shot(
        "s001",
        0,
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        section="Verse 2",
        setting="The Glass Conservatory",
        intensity=0.5,
        props=[],
        camera_angle="low three-quarter",
        look_direction="screen_left",
        ots_shoulder="right",
        allow_cuts=True,
        lock_mouth=True,
    )
    bible = VisualBible(
        style="35mm moody architectural cinema",
        settings=[
            SetDesign(
                name="The Glass Conservatory",
                description="Iron-framed greenhouse glazed with mist and moonlight",
                set_dressing=["rain-beaded glass panes", "weathered terracotta planters"],
            )
        ],
        interpretation=SongInterpretation(
            visual_motifs=["drifting fog through iron ribs"],
            section_beats=[
                SectionBeat(section="Verse 2", emotion="Quiet longing"),
            ],
        ),
    )
    manifest = Manifest(
        title="Synthetic Cutaway Test",
        duration=12.0,
        fps=24,
        characters={
            "lead": Character(name="Nadia", appearance="Tall singer in a charcoal trench coat")
        },
        visual_bible=bible,
        shots=[shot],
    )
    runner = _make_runner(tmp_path, manifest)

    original_dump = shot.model_dump()
    ctx = runner._begin_cutaway_rescue(shot, shot.video, on_fail="keep_passed_video")
    assert ctx is not None

    # Framing, direction metadata, and prompts match an authentic architectural cutaway.
    assert shot.type is ShotType.BROLL
    assert shot.fallback_from is ShotType.LIPSYNC
    assert shot.framing is Framing.MEDIUM  # moderate intensity architectural cutaway, NOT CLOSE_UP
    assert shot.camera_angle == ""
    assert shot.look_direction == ""
    assert shot.ots_shoulder == ""
    assert shot.allow_cuts is False
    assert shot.lock_mouth is False
    assert shot.props == []
    assert shot.character is None and shot.characters == [] and shot.singers == []
    assert shot.spec is not None and shot.spec.framing is Framing.MEDIUM
    assert prompts.compose_still_prompt(manifest, shot).startswith("Medium shot")
    assert "rain-beaded glass panes" in shot.still_prompt.lower()
    assert "uninhabited Glass Conservatory" in shot.still_prompt
    assert "uninhabited The " not in shot.still_prompt
    assert "quiet longing" in shot.still_prompt.lower()
    assert "quiet longing" in shot.motion_prompt.lower()
    assert "uninhabited space" in shot.motion_prompt.lower()
    assert "no people" not in shot.still_prompt.lower()
    assert "no people" not in shot.motion_prompt.lower()
    assert "Nadia" not in shot.still_prompt
    assert prompts.extract_negative_exclusions(shot.still_prompt) == []

    # Rollback is 100% lossless and idempotent.
    runner._restore_cutaway_rescue(ctx)
    assert shot.model_dump() == original_dump
    # Second restore call must remain a safe no-op even after subsequent edits.
    shot.framing = Framing.WIDE
    runner._restore_cutaway_rescue(ctx)
    assert shot.framing is Framing.WIDE


def test_cutaway_rescue_selects_section_prop_and_avoids_other_section_props(
    tmp_path: Path,
) -> None:
    shot = _make_shot(
        "s002",
        0,
        shot_type=ShotType.LIPSYNC,
        framing=Framing.MEDIUM_CLOSE,
        section="Bridge: Lead",
        setting="Harbor Pier",
        intensity=0.2,
        props=[],
    )
    bible = VisualBible(
        settings=[SetDesign(name="Harbor Pier", description="Salt-bleached timber walkway")],
        props=[
            PropDesign(id="outro_bell", name="cracked iron bell", sections=["Outro"]),
            PropDesign(
                id="brass_compass",
                name="a tarnished brass compass",
                sections=["Bridge"],
            ),
        ],
        interpretation=SongInterpretation(
            section_beats=[SectionBeat(section="Bridge", emotion="Suspended dread mood")],
        ),
    )
    manifest = Manifest(
        title="Prop Routing Test",
        duration=8.0,
        fps=24,
        visual_bible=bible,
        shots=[shot],
    )
    runner = _make_runner(tmp_path, manifest)

    ctx = runner._begin_cutaway_rescue(shot, shot.video, on_fail="fallback_to_performance")
    assert ctx is not None
    assert shot.props == ["brass_compass"]
    assert shot.framing is Framing.CLOSE_UP
    assert shot.spec is not None and shot.spec.framing is Framing.CLOSE_UP
    assert prompts.compose_still_prompt(manifest, shot).startswith("Close-up")
    assert (
        "the tarnished brass compass resting at the uninhabited harbor pier"
        in shot.still_prompt.lower()
    )
    assert "the a " not in shot.still_prompt.lower()
    assert "mood, restrained mood" not in shot.still_prompt.lower()
    assert "suspended dread" in shot.still_prompt.lower()
    assert "around the tarnished brass compass" in shot.motion_prompt.lower()

    runner._restore_cutaway_rescue(ctx)
    assert shot.props == []
    assert shot.framing is Framing.MEDIUM_CLOSE


def test_cutaway_builder_screens_adversarial_people_cast_and_negative_fragments() -> None:
    shot = _make_shot(
        "s003",
        0,
        shot_type=ShotType.BROLL,
        framing=Framing.CLOSE_UP,
        section="Chorus",
        setting="Subway Platform",
        intensity=0.85,
        props=["unsafe_prop"],
    )
    chars = {"lead": Character(name="Ronan", appearance="Leather jacket")}
    bible = VisualBible(
        settings=[
            SetDesign(
                name="Subway Platform",
                description="Ronan waits beneath fluorescent tubes with no people around.",
                set_dressing=[
                    "her reflection in the tile wall",
                    "crowd gathered near turnstiles",
                    "cracked ceramic station tiles",
                ],
            )
        ],
        props=[
            PropDesign(id="unsafe_prop", name="Ronan's silhouette locket", sections=["Chorus"]),
        ],
        interpretation=SongInterpretation(
            visual_motifs=["singer standing in rain", "flickering amber signal lights"],
            section_beats=[
                SectionBeat(section="Chorus", emotion="he feels defiant without hope"),
            ],
        ),
    )

    planner.apply_rule_based_cutaway(
        shot,
        bible,
        characters=chars,
        allow_bible_prop_lookup=True,
    )
    assert shot.props == []
    assert shot.framing is Framing.MEDIUM_CLOSE  # high intensity architectural cutaway
    assert "cracked ceramic station tiles" in shot.still_prompt.lower()
    for forbidden in ("Ronan", "her ", "crowd", "no people", "without hope", "singer"):
        assert forbidden.lower() not in shot.still_prompt.lower()
        assert forbidden.lower() not in shot.motion_prompt.lower()
    assert prompts.extract_negative_exclusions(shot.still_prompt) == []
    assert "uninhabited Subway Platform" in shot.still_prompt


@pytest.mark.parametrize(
    ("prop_id", "prop_name"),
    [
        ("brass_clock_hands", "Brass clock hands"),
        ("watch_face", "Gilded watch face"),
        ("hour_minute_hands", "Hour and minute hands"),
        ("carved_flute", "Hand-carved wooden flute"),
        ("cats_eye_marble", "Cat's-eye glass marble"),
        ("porcelain_figure", "Porcelain chess figure"),
    ],
)
def test_cutaway_preserves_inanimate_body_part_compound_props(prop_id: str, prop_name: str) -> None:
    shot = _make_shot(
        "s003b",
        0,
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        section="Bridge",
        setting="Old Workshop",
        intensity=0.45,
        props=[prop_id],
    )
    bible = VisualBible(
        settings=[SetDesign(name="Old Workshop", description="Dusty timber shelves")],
        props=[PropDesign(id=prop_id, name=prop_name, sections=["Bridge"])],
    )

    planner.apply_rule_based_cutaway(
        shot,
        bible,
        characters={"lead": Character(name="Ronan", appearance="Dark wool coat")},
        allow_bible_prop_lookup=True,
    )

    assert shot.props == [prop_id]
    assert prop_name.lower() in shot.still_prompt.lower()
    assert not prompts.is_hands_detail_prompt(shot.still_prompt)


@pytest.mark.parametrize(
    "unsafe_fragment",
    [
        "her clock hands",
        "Ronan's watch face",
        "trembling hands on a counter",
        "weary face in the window",
        "wide eyes staring ahead",
        "no clock hands",
    ],
)
def test_cutaway_still_rejects_human_body_parts_cast_and_negations(
    unsafe_fragment: str,
) -> None:
    chars = {"lead": Character(name="Ronan", appearance="Dark wool coat")}
    assert planner._sanitize_cutaway_fragment(unsafe_fragment, chars) == ""
    assert prompts.is_hands_detail_prompt("Close-up of trembling hands gripping a brass compass.")


def test_cutaway_rescue_rolls_back_atomically_if_builder_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shot = _make_shot("s004", 0, framing=Framing.CLOSE_UP, camera_angle="high angle")
    manifest = Manifest(
        title="Atomic Rollback Test",
        duration=8.0,
        fps=24,
        visual_bible=VisualBible(settings=[SetDesign(name="Glass Conservatory")]),
        shots=[shot],
    )
    runner = _make_runner(tmp_path, manifest)
    original_dump = shot.model_dump()

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected cutaway builder failure")

    monkeypatch.setattr("mvdirector.generation.runner.apply_rule_based_cutaway", _boom)
    with pytest.raises(RuntimeError, match="injected cutaway builder failure"):
        runner._begin_cutaway_rescue(shot, shot.video, on_fail="keep_passed_video")

    assert shot.model_dump() == original_dump


def test_cutaway_rescue_concurrency_respects_two_cutaway_cap_and_lossless_restore(
    tmp_path: Path,
) -> None:
    shots = [
        _make_shot(
            f"s{i:03d}",
            i,
            shot_type=ShotType.LIPSYNC,
            framing=Framing.CLOSE_UP,
            setting="Glass Conservatory",
            camera_angle=f"angle-{i}",
        )
        for i in range(6)
    ]
    originals = {s.id: s.model_dump() for s in shots}
    manifest = Manifest(
        title="Concurrent Cutaway Stress",
        duration=24.0,
        fps=24,
        visual_bible=VisualBible(
            settings=[
                SetDesign(
                    name="Glass Conservatory",
                    set_dressing=["misty iron arches"],
                )
            ]
        ),
        shots=shots,
    )
    runner = _make_runner(tmp_path, manifest)

    errors: list[BaseException] = []
    barrier = threading.Barrier(len(shots))

    def _worker(shot: Shot) -> None:
        try:
            barrier.wait()
            for _ in range(15):
                ctx = runner._begin_cutaway_rescue(shot, shot.video, on_fail="keep_passed_video")
                if ctx is not None:
                    # Under lock, no contiguous run of BROLL shots may exceed 2.
                    with runner._manifest_lock:
                        run = 0
                        for item in manifest.shots:
                            if item.type is ShotType.BROLL:
                                run += 1
                                assert run <= 2
                            else:
                                run = 0
                    runner._restore_cutaway_rescue(ctx)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(s,)) for s in shots]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    assert errors == []
    for s in shots:
        assert s.model_dump() == originals[s.id]


# ------------------------------------------------------------------ #12 QC wardrobe alignment


def _duet_manifest() -> Manifest:
    return Manifest(
        title="Synthetic Duet",
        duration=8.0,
        fps=24,
        characters={
            "lead": Character(
                name="Sora",
                appearance=(
                    "Athletic singer with cropped auburn hair, sharp amber eyes, "
                    "beauty mark beneath left eye, soft olive skin."
                ),
                invariants="Silver crescent pendant, braided leather belt, scuffed combat boots.",
                wardrobe=[
                    WardrobeState(
                        id="tour",
                        description=(
                            "Crimson wool blazer with upturned collar, wide brass belt, "
                            "black fingerless gloves, charcoal tailored trousers, "
                            "and scuffed ankle boots."
                        ),
                    ),
                ],
            ),
            "partner": Character(
                name="Devon",
                appearance=(
                    "Slim guitarist with wavy black hair, bright green eyes, "
                    "freckles across nose, angular jawline."
                ),
                invariants="Copper collar pin, heavy suede boots.",
                wardrobe=[
                    WardrobeState(
                        id="tour",
                        description=(
                            "Indigo denim jacket, silver chain belt, black slim trousers, "
                            "and pointed chelsea boots."
                        ),
                    ),
                ],
            ),
        },
        visual_bible=VisualBible(
            style="35mm tactile music film",
            settings=[SetDesign(name="Brick Alley", description="Wet cobblestone alley at dusk")],
        ),
    )


def _judge_spec(
    manifest: Manifest,
    png_path: Path,
    *,
    shot_type: ShotType,
    framing: Framing,
    still_prompt: str,
    wardrobe: str = "tour",
    characters: list[str] | None = None,
) -> str:
    vis_chars = characters if characters is not None else ["lead", "partner"]
    shot = Shot(
        id="s010",
        index=0,
        start=0.0,
        end=4.0,
        type=shot_type,
        framing=framing,
        section="Chorus",
        setting="Brick Alley",
        character=vis_chars[0],
        characters=vis_chars,
        singers=[vis_chars[0]] if shot_type is ShotType.LIPSYNC else [],
        wardrobe=wardrobe,
        character_wardrobes={cid: wardrobe for cid in vis_chars},
        still_prompt=still_prompt,
        motion_prompt="Subtle camera drift.",
        audio_slice=AudioSlice(path="a.wav", start=0.0, end=4.0, head_handle=0.0),
        num_frames=97,
    )
    llm = _CapturingVisionLLM()
    VisionJudge(llm).judge([png_path], shot, manifest, AssetKind.STILL, reference_image=png_path)
    return str(llm.content[-1]["text"])


def test_vision_qc_scrubs_lower_body_and_waist_on_closeup_for_primary_and_secondary(
    tmp_path: Path, sample_png: bytes
) -> None:
    png = tmp_path / "frame.png"
    png.write_bytes(sample_png)
    spec = _judge_spec(
        _duet_manifest(),
        png,
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up portrait of Sora singing beside Devon.",
    )
    # Upper-body wardrobe and facial identity stay intact.
    assert "Crimson wool blazer" in spec
    assert "Indigo denim jacket" in spec
    assert "Silver crescent pendant" in spec
    assert "Copper collar pin" in spec
    assert "beauty mark beneath left eye" in spec
    # Lower-body AND waist/gloves items are scrubbed on CLOSE_UP.
    for out_of_frame in ("trousers", "boots", "brass belt", "leather belt", "chain belt", "gloves"):
        assert out_of_frame not in spec.lower()


def test_vision_qc_keeps_waist_items_on_medium_close_while_scrubbing_trousers_and_boots(
    tmp_path: Path, sample_png: bytes
) -> None:
    png = tmp_path / "frame.png"
    png.write_bytes(sample_png)
    spec = _judge_spec(
        _duet_manifest(),
        png,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM_CLOSE,
        still_prompt="Medium close-up of Sora and Devon leaning against brick wall.",
    )
    assert "Crimson wool blazer" in spec
    assert "brass belt" in spec.lower()
    assert "fingerless gloves" in spec.lower()
    assert "trousers" not in spec.lower()
    assert "boots" not in spec.lower()


def test_vision_qc_omits_pure_lower_body_pinned_and_preserves_single_clause_wardrobe(
    tmp_path: Path, sample_png: bytes
) -> None:
    png = tmp_path / "frame.png"
    png.write_bytes(sample_png)
    manifest = _duet_manifest()
    # Character whose pinned details are strictly lower-body items (out of frame on CLOSE_UP)
    # and whose wardrobe mixes an upper garment + jeans in one comma-less clause.
    manifest.characters["lead"].invariants = "Worn leather belt, scuffed combat boots."
    manifest.characters["lead"].wardrobe.append(
        WardrobeState(id="tank_jeans", description="Charcoal ribbed tank top and dark jeans.")
    )
    spec = _judge_spec(
        manifest,
        png,
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up portrait of Sora singing.",
        wardrobe="tank_jeans",
        characters=["lead"],
    )
    assert "Pinned details" not in spec
    assert "combat boots" not in spec.lower()
    # Single-clause mixed wardrobe falls back cleanly instead of dropping the upper garment.
    assert "Wardrobe state 'tank_jeans'" in spec
    assert "Charcoal ribbed tank top" in spec


@pytest.mark.parametrize("framing", [Framing.MEDIUM, Framing.WIDE])
def test_vision_qc_keeps_full_wardrobe_on_medium_and_wide_frontal_shots(
    tmp_path: Path, sample_png: bytes, framing: Framing
) -> None:
    png = tmp_path / "frame.png"
    png.write_bytes(sample_png)
    label = "Wide shot" if framing is Framing.WIDE else "Medium shot"
    spec = _judge_spec(
        _duet_manifest(),
        png,
        shot_type=ShotType.PERFORMANCE,
        framing=framing,
        still_prompt=f"{label} of Sora and Devon standing in the wet brick alley facing camera.",
    )
    for detail in (
        "Crimson wool blazer",
        "wide brass belt",
        "charcoal tailored trousers",
        "scuffed ankle boots",
        "Indigo denim jacket",
        "pointed chelsea boots",
        "beauty mark beneath left eye",
    ):
        assert detail in spec


def test_vision_qc_scrubs_frontal_facial_details_on_rear_view_performance_shot(
    tmp_path: Path, sample_png: bytes
) -> None:
    png = tmp_path / "frame.png"
    png.write_bytes(sample_png)
    spec = _judge_spec(
        _duet_manifest(),
        png,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        still_prompt=(
            "Medium rear view of Sora and Devon walking away down the alley, back to camera."
        ),
    )
    assert "Rear-view staging:" in spec
    assert "cropped auburn hair" in spec
    assert "wavy black hair" in spec
    # Full wardrobe still kept on MEDIUM rear-view (coat/trousers/boots visible from behind).
    assert "Crimson wool blazer" in spec
    assert "charcoal tailored trousers" in spec
    # Frontal facial features scrubbed for both characters.
    for facial in ("amber eyes", "beauty mark", "green eyes", "freckles across nose", "jawline"):
        assert facial not in spec.lower()


def test_vision_qc_scrubs_facial_and_adds_hands_only_note_on_hands_detail_insert(
    tmp_path: Path, sample_png: bytes
) -> None:
    png = tmp_path / "frame.png"
    png.write_bytes(sample_png)
    spec = _judge_spec(
        _duet_manifest(),
        png,
        shot_type=ShotType.PERFORMANCE,
        framing=Framing.CLOSE_UP,
        still_prompt="Close-up macro of weathered hands striking a match over a tarnished lantern.",
        characters=["lead"],
    )
    assert "Hands-only detail insert:" in spec
    assert "amber eyes" not in spec.lower()
    assert "beauty mark" not in spec.lower()
    assert "trousers" not in spec.lower()
    assert "boots" not in spec.lower()


def test_vision_qc_never_scrubs_frontal_facial_details_on_lipsync_shots(
    tmp_path: Path, sample_png: bytes
) -> None:
    png = tmp_path / "frame.png"
    png.write_bytes(sample_png)
    spec = _judge_spec(
        _duet_manifest(),
        png,
        shot_type=ShotType.LIPSYNC,
        framing=Framing.CLOSE_UP,
        still_prompt=(
            "Close-up of Sora glancing back over her shoulder toward the lens while singing."
        ),
        characters=["lead"],
    )
    assert "Rear-view staging:" not in spec
    assert "Hands-only detail insert:" not in spec
    assert "beauty mark beneath left eye" in spec


# ------------------------------------------------------------------ #13 genre texture-only fix


def _features(
    *,
    percussiveness: str = "percussive",
    dynamic_range: str = "moderate",
    mode: str = "minor",
) -> MusicalFeatures:
    return MusicalFeatures(
        mode=mode,  # type: ignore[arg-type]
        brightness="balanced",
        spectral_centroid_hz=2200.0,
        percussiveness=percussiveness,  # type: ignore[arg-type]
        percussive_ratio=0.75 if percussiveness == "percussive" else 0.2,
        dynamic_range=dynamic_range,  # type: ignore[arg-type]
    )


def test_texture_only_cinematic_style_does_not_override_hiphop_rock_edm_or_dance_pop() -> None:
    # Fast rap / hip-hop track with filler "cinematic contemporary" style (even at half-time BPM).
    for bpm in (94.0, 76.0):
        hiphop = genre_mod.infer_genre(
            style_text="cinematic contemporary",
            tempo_bpm=bpm,
            profile=TrackProfile(rap_or_fast_vocal=True, syllables_per_second=4.6),
            features=_features(percussiveness="percussive", dynamic_range="moderate"),
        )
        assert hiphop.genre == "hiphop"
        assert hiphop.source == "inferred"

    # High-energy rock track with "cinematic" filler style.
    rock = genre_mod.infer_genre(
        style_text="cinematic widescreen production",
        lyrics_text="[Verse]\nLoud guitars\n[Solo]\nDriving drums",
        tempo_bpm=132.0,
        profile=TrackProfile(extreme_vocals=True, harsh_vocals=True, syllables_per_second=3.0),
        features=_features(percussiveness="percussive", dynamic_range="dynamic"),
    )
    assert rock.genre == "rock"
    assert rock.source == "inferred"

    # Whispered or vocoder extreme vocals must NOT inject a spurious rock genre bonus.
    whispered_pop = genre_mod.infer_genre(
        style_text="cinematic modern",
        tempo_bpm=112.0,
        profile=TrackProfile(
            extreme_vocals=True,
            harsh_vocals=False,
            whispered_vocals=True,
            syllables_per_second=2.6,
        ),
        features=_features(percussiveness="balanced", dynamic_range="moderate"),
    )
    assert whispered_pop.genre != "rock"

    # EDM track with "cinematic" filler style.
    edm = genre_mod.infer_genre(
        style_text="cinematic atmospheric",
        lyrics_text="[Build]\nRising\n[Drop]\nBass hits",
        tempo_bpm=128.0,
        profile=TrackProfile(drop_or_chop_heavy=True),
        features=_features(percussiveness="percussive", dynamic_range="flat"),
    )
    assert edm.genre == "edm"
    assert edm.source == "inferred"

    # Dance-pop track with "cinematic" filler style.
    dance = genre_mod.infer_genre(
        style_text="cinematic modern",
        tempo_bpm=124.0,
        mode="major",
        features=_features(percussiveness="percussive", dynamic_range="moderate", mode="major"),
    )
    assert dance.genre == "dance_pop"
    assert dance.source == "inferred"

    # Mid-tempo pop track with no ballad cues stays pop rather than being forced to ballad.
    mid_pop = genre_mod.infer_genre(
        style_text="cinematic contemporary",
        tempo_bpm=110.0,
        profile=TrackProfile(syllables_per_second=2.8),
        features=_features(percussiveness="percussive", dynamic_range="moderate"),
    )
    assert mid_pop.genre == "pop"
    assert mid_pop.source == "inferred"


def test_texture_only_cinematic_piano_still_resolves_ballad_when_audio_agrees_or_style_only() -> (
    None
):
    quiet_ballad = genre_mod.infer_genre(
        style_text="cinematic piano",
        tempo_bpm=74.0,
        mode="minor",
        profile=TrackProfile(syllables_per_second=1.7),
        features=_features(percussiveness="melodic", dynamic_range="dynamic"),
    )
    assert quiet_ballad.genre == "ballad"
    assert quiet_ballad.source == "inferred"
    assert any("style texture hint:" in r and "cinematic" in r for r in quiet_ballad.reasons)

    # Style-only texture description (no audio analysis provided) resolves to ballad with
    # honest inferred source and non-1.0 confidence.
    style_only = genre_mod.infer_genre(style_text="cinematic piano")
    assert style_only.genre == "ballad"
    assert style_only.source == "inferred"
    assert 0.0 < style_only.confidence < 1.0
    assert any("style texture hint:" in r for r in style_only.reasons)


def test_other_texture_only_keywords_never_override_contradicting_audio() -> None:
    # "808s" alone must not force hiphop on a slow melodic sparse ballad.
    ballad_with_808 = genre_mod.infer_genre(
        style_text="warm 808s and space",
        tempo_bpm=72.0,
        profile=TrackProfile(syllables_per_second=1.6),
        features=_features(percussiveness="melodic", dynamic_range="dynamic"),
    )
    assert ballad_with_808.genre == "ballad"
    assert ballad_with_808.source == "inferred"

    # "riser" alone must not force edm on a dense rap track.
    rap_with_riser = genre_mod.infer_genre(
        style_text="huge riser into the hook",
        tempo_bpm=96.0,
        profile=TrackProfile(rap_or_fast_vocal=True, syllables_per_second=4.8),
        features=_features(percussiveness="percussive", dynamic_range="moderate"),
    )
    assert rap_with_riser.genre == "hiphop"
    assert rap_with_riser.source == "inferred"


def test_primary_style_keywords_still_short_circuit_and_non_finite_bpm_is_safe() -> None:
    explicit = genre_mod.infer_genre(
        style_text="cinematic hip-hop",
        tempo_bpm=72.0,
        profile=TrackProfile(syllables_per_second=1.5),
    )
    assert explicit.genre == "hiphop"
    assert explicit.source == "style"

    negated = genre_mod.infer_genre(
        style_text="cinematic, -ballad, -folk",
        tempo_bpm=94.0,
        profile=TrackProfile(rap_or_fast_vocal=True, syllables_per_second=4.4),
    )
    assert negated.genre == "hiphop"
    assert negated.source == "inferred"

    # Non-finite or non-positive tempo values never crash or falsely trigger fast-tempo rock.
    for bad_bpm in (float("inf"), float("-inf"), float("nan"), -120.0, 0.0):
        res = genre_mod.infer_genre(
            style_text="cinematic",
            tempo_bpm=bad_bpm,
            features=_features(percussiveness="percussive", dynamic_range="dynamic"),
        )
        assert res.genre == "pop"
        assert res.source == "inferred"
