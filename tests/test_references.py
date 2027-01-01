# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Reference sheets per wardrobe state, set plates, the preflight, and how the runner uses them."""

import logging

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from mvdirector.cli import app
from mvdirector.comfy.client import ComfyClient
from mvdirector.errors import ConfigError
from mvdirector.generation import plates, reference
from mvdirector.generation.preflight import check_assets
from mvdirector.generation.runner import RunBudget, ShotRunner, load_templates
from mvdirector.models import (
    AssetKind,
    AssetState,
    Character,
    Framing,
    ReferenceSet,
    SetDesign,
    ShotType,
    WardrobeState,
)
from mvdirector.planning import prompts
from mvdirector.planning.planner import build_manifest
from mvdirector.qc import vision
from mvdirector.qc.faces import Face, IdentityReference
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy
from tests.conftest import FakeComfy, write_workflows
from tests.test_pipeline import ScriptedGate

CAPE = "Black bodysuit, silver shoulder caps and a floor-length black cape."
BARE = "The same bodysuit and shoulder caps. No cape."
PANEL_COLORS = [(200, 30, 30), (30, 200, 30), (30, 30, 200), (200, 200, 30)]


def make_sheet(path, layout="row"):
    """A sheet whose four panels are solid, distinct colors."""
    width, height = (2048, 896) if layout == "row" else (1024, 1024)
    image = Image.new("RGB", (width, height), "white")
    for index, color in enumerate(PANEL_COLORS):
        if layout == "row":
            box = (index * width // 4, 0, (index + 1) * width // 4, height)
        else:
            x, y = index % 2, index // 2
            box = (x * width // 2, y * height // 2, (x + 1) * width // 2, (y + 1) * height // 2)
        image.paste(Image.new("RGB", (box[2] - box[0], box[3] - box[1]), color), box[:2])
    image.save(path)
    return path


@pytest.fixture
def staged(project, analysis):
    """A manifest with two costumes, two sets, and lip-sync shots s002 (cape) and s004 (bare)."""
    project.config.video.max_clip_seconds = 4.0
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    manifest.character = Character(
        appearance="Singer with a beauty mark under her left eye.",
        wardrobe=[
            WardrobeState(id="cape", description=CAPE),
            WardrobeState(id="bare", description=BARE),
        ],
    )
    manifest.visual_bible.negative_prompt = "blurry"
    manifest.visual_bible.style = "glossy"
    manifest.visual_bible.settings = [
        SetDesign(name="Corridor", description="a narrow black corridor"),
        SetDesign(name="The Stage", description="a large black stage"),
    ]
    manifest.shot("s002").setting, manifest.shot("s002").wardrobe = "Corridor", "cape"
    manifest.shot("s004").setting, manifest.shot("s004").wardrobe = "The Stage", "bare"
    return manifest


def lock(project, manifest, tmp_path, key):
    path = make_sheet(tmp_path / f"{key}_in.png")
    return reference.lock_reference(project, manifest, path, state_id=key)


def comfy_client(project, fake):
    return ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)


# ------------------------------------------------------------------ splitting a sheet


def _center(image):
    return image.getpixel((image.width // 2, image.height // 2))


def test_split_row_sheet_gives_panels_in_order(tmp_path):
    sheet = Image.open(make_sheet(tmp_path / "s.png", "row"))
    panels = reference.split_sheet(sheet, "row", inset=0.0)
    assert list(panels) == ["front", "profile", "three_quarter", "face"]
    assert [_center(panels[n]) for n in panels] == PANEL_COLORS
    assert panels["front"].size == (512, 896)


def test_split_grid_sheet_reads_left_to_right_then_down(tmp_path):
    sheet = Image.open(make_sheet(tmp_path / "s.png", "grid"))
    panels = reference.split_sheet(sheet, "grid", inset=0.0)
    assert [_center(panels[n]) for n in panels] == PANEL_COLORS
    assert panels["face"].size == (512, 512)


def test_inset_trims_every_edge(tmp_path):
    sheet = Image.open(make_sheet(tmp_path / "s.png", "row"))
    panel = reference.split_sheet(sheet, "row", inset=0.1)["front"]
    assert panel.size == (512 - 2 * 51, 896 - 2 * 89)


# --------------------------------------------------------------------- locking sheets


def test_locking_cuts_panels_and_records_them(project, staged, tmp_path):
    locked = lock(project, staged, tmp_path, "cape")
    assert locked.sheet == "assets/reference/cape_sheet.png"
    assert set(locked.panels) == {"front", "profile", "three_quarter", "face"}
    assert locked.panels["front"] == "assets/reference/cape/cape_front.png"
    front = Image.open(project.path(locked.panels["front"]))
    assert _center(front) == PANEL_COLORS[0]
    assert staged.character.references["cape"] == locked


def test_each_wardrobe_state_keeps_its_own_sheet(project, staged, tmp_path):
    lock(project, staged, tmp_path, "cape")
    lock(project, staged, tmp_path, "bare")
    refs = staged.character.references
    assert set(refs) == {"cape", "bare"}
    assert refs["cape"].panels["front"] != refs["bare"].panels["front"]
    assert project.path(refs["cape"].panels["front"]).is_file()


def test_locking_without_a_state_uses_the_first_costume(project, staged, tmp_path):
    reference.lock_reference(project, staged, make_sheet(tmp_path / "x.png"))
    assert list(staged.character.references) == ["cape"]


def test_locking_a_character_without_costumes_uses_the_base_key(project, analysis, tmp_path):
    manifest = build_manifest(project.config, analysis, "lyrics", "style", llm=None)
    reference.lock_reference(project, manifest, make_sheet(tmp_path / "x.png"))
    assert list(manifest.character.references) == ["base"]


def test_locking_rejects_an_unknown_state(project, staged, tmp_path):
    with pytest.raises(ConfigError, match="Unknown wardrobe state 'gown'.*cape, bare"):
        reference.lock_reference(project, staged, make_sheet(tmp_path / "x.png"), state_id="gown")


def test_locking_rejects_an_image_that_is_not_a_row_sheet(project, staged, tmp_path):
    square = tmp_path / "portrait.png"
    Image.new("RGB", (800, 800), "gray").save(square)
    with pytest.raises(ConfigError, match="does not look like a 'row' sheet.*--single"):
        reference.lock_reference(project, staged, square, state_id="cape")


def test_single_image_is_kept_whole_as_the_front_reference(project, staged, tmp_path):
    square = tmp_path / "portrait.png"
    Image.new("RGB", (800, 800), "gray").save(square)
    locked = reference.lock_reference(project, staged, square, state_id="cape", split=False)
    assert locked.panels == {} and locked.panel("front") == locked.sheet


# --------------------------------------------------------------- reference set helpers


def test_reference_lookup_falls_back_to_the_base_sheet():
    base, bare = ReferenceSet(sheet="cape.png"), ReferenceSet(sheet="bare.png")
    character = Character(
        wardrobe=[
            WardrobeState(id="cape", description="a"),
            WardrobeState(id="bare", description="b"),
        ],
        references={"cape": base},
    )
    assert character.reference_for("cape") is base
    assert character.reference_for("bare") is base  # no sheet of its own yet
    character.references["bare"] = bare
    assert character.reference_for("bare") is bare
    assert character.reference_for(None) is base


def test_states_without_a_sheet_are_listed_but_the_first_costume_is_covered_by_a_base_sheet():
    wardrobe = [
        WardrobeState(id="cape", description="a"),
        WardrobeState(id="bare", description="b"),
    ]
    with_base = Character(wardrobe=wardrobe, references={"base": ReferenceSet(sheet="old.png")})
    assert with_base.states_without_reference({"cape", "bare"}) == ["bare"]
    empty = Character(wardrobe=wardrobe)
    assert empty.states_without_reference({"cape", "bare"}) == ["cape", "bare"]
    assert empty.states_without_reference({"bare"}) == ["bare"]


def test_identity_images_skip_the_profile_panel():
    full = ReferenceSet(
        sheet="s.png", panels={n: f"{n}.png" for n in ("front", "profile", "three_quarter", "face")}
    )
    assert full.identity_images() == ["face.png", "front.png", "three_quarter.png"]
    assert ReferenceSet(sheet="s.png").identity_images() == ["s.png"]
    assert ReferenceSet().identity_images() == []


# ------------------------------------------------------------- identity over several angles


class SequenceFaces:
    """Returns one face per call, from a fixed list; ``None`` entries mean no face was found."""

    def __init__(self, embeddings):
        self._queue = list(embeddings)

    def faces(self, image):
        embedding = self._queue.pop(0)
        return [] if embedding is None else [Face(0.4, np.array(embedding))]


@pytest.fixture
def three_images(tmp_path):
    paths = []
    for i in range(3):
        path = tmp_path / f"p{i}.png"
        Image.new("RGB", (8, 8), "gray").save(path)
        paths.append(path)
    return paths


def test_identity_reference_averages_the_angles(three_images):
    frontal, angled = (1.0, 0.0), (0.6, 0.8)
    single = IdentityReference(SequenceFaces([frontal]), three_images[0])
    averaged = IdentityReference(SequenceFaces([frontal, (0.8, 0.6), angled]), three_images)
    seen_at_an_angle = Face(0.4, np.array(angled))
    assert averaged.similarity(seen_at_an_angle) > single.similarity(seen_at_an_angle)
    assert float(np.linalg.norm(averaged.embedding)) == pytest.approx(1.0)


def test_identity_reference_ignores_panels_with_no_face(three_images):
    reference_ = IdentityReference(SequenceFaces([None, (1.0, 0.0), None]), three_images)
    assert reference_.similarity(Face(0.4, np.array([1.0, 0.0]))) == pytest.approx(1.0)


def test_identity_reference_needs_at_least_one_face(three_images):
    with pytest.raises(ValueError, match="No face found"):
        _ = IdentityReference(SequenceFaces([None, None, None]), three_images).embedding


# ------------------------------------------------------------ generating later costumes


def test_later_sheets_are_edits_of_the_base_sheet(project, staged, tmp_path, sample_png):
    lock(project, staged, tmp_path, "cape")
    fake = FakeComfy(png=sample_png)
    templates = load_templates(project, ["t2i", "still"])
    with comfy_client(project, fake) as comfy:
        paths = reference.generate_candidates(project, staged, comfy, templates, "bare", count=2)
    assert [p.name for p in paths] == ["bare_candidate_01.png", "bare_candidate_02.png"]
    assert fake.upload_files == ["cape_sheet.png"]
    graph = fake.queued[0]
    assert graph["3"]["inputs"]["image"] == "mvdirector/upload_0"
    prompt = graph["1"]["inputs"]["text"]
    assert "changing outfit to:" in prompt and "No cape." in prompt
    # The face is not described again next to a reference image.
    assert "beauty mark" not in prompt
    assert fake.queued[0]["2"]["inputs"]["seed"] != fake.queued[1]["2"]["inputs"]["seed"]


def test_a_later_sheet_needs_the_base_sheet_first(project, staged, sample_png):
    templates = load_templates(project, ["t2i", "still"])
    with (
        comfy_client(project, FakeComfy(png=sample_png)) as comfy,
        pytest.raises(ConfigError, match="Lock the base sheet before 'bare'"),
    ):
        reference.generate_candidates(project, staged, comfy, templates, "bare", count=1)


def test_candidates_for_an_unknown_state_are_refused(project, staged, sample_png):
    templates = load_templates(project, ["t2i", "still"])
    with (
        comfy_client(project, FakeComfy(png=sample_png)) as comfy,
        pytest.raises(ConfigError, match="Unknown wardrobe state"),
    ):
        reference.generate_candidates(project, staged, comfy, templates, "gown", count=1)


# --------------------------------------------------------------------------- set plates


def test_plates_are_generated_for_every_set(project, staged, sample_png):
    fake = FakeComfy(png=sample_png)
    template = load_templates(project, ["t2i"])["t2i"]
    with comfy_client(project, fake) as comfy:
        results = plates.generate_candidates(project, staged, comfy, template, None, count=2)
    assert list(results) == ["Corridor", "The Stage"]
    assert [p.name for p in results["The Stage"]] == [
        "the_stage_candidate_01.png",
        "the_stage_candidate_02.png",
    ]
    assert len(fake.queued) == 4
    prompts_by_text = [g["1"]["inputs"]["text"] for g in fake.queued]
    assert sum("a narrow black corridor" in p for p in prompts_by_text) == 2
    assert sum("a large black stage" in p for p in prompts_by_text) == 2
    video = project.config.video
    for queued_graph in fake.queued:
        prompt = queued_graph["1"]["inputs"]["text"]
        assert "Completely empty space with no people" in prompt
        assert "glossy" in prompt
        assert "people" in queued_graph["1"]["inputs"]["negative"]
        assert (
            queued_graph["2"]["inputs"]["width"],
            queued_graph["2"]["inputs"]["height"],
        ) == (video.width, video.height)
    assert len({g["2"]["inputs"]["seed"] for g in fake.queued}) == 4


def test_plates_can_be_generated_for_one_set(project, staged, sample_png):
    fake = FakeComfy(png=sample_png)
    template = load_templates(project, ["t2i"])["t2i"]
    with comfy_client(project, fake) as comfy:
        results = plates.generate_candidates(project, staged, comfy, template, "the stage", count=1)
    assert list(results) == ["The Stage"]
    with comfy_client(project, fake) as comfy, pytest.raises(ConfigError, match="No set named"):
        plates.generate_candidates(project, staged, comfy, template, "Nowhere", count=1)


def test_locking_a_plate_records_it_on_the_set(project, staged, tmp_path):
    image = tmp_path / "room.jpg"
    Image.new("RGB", (64, 36), "navy").save(image)
    locked = plates.lock_plate(project, staged, image, "The Stage")
    assert locked == project.path("assets/plates/the_stage.png") and locked.is_file()
    assert staged.visual_bible.find_set("The Stage").plate == "assets/plates/the_stage.png"
    assert staged.visual_bible.find_set("Corridor").plate is None


# --------------------------------------------------------------------------- preflight

EXTRA = {"set_image": "set", "reference_face": "face", "reference_profile": "profile",
         "reference_three_quarter": "three_quarter"}  # fmt: skip


def with_extra_bindings(project):
    names = {"t2i": ".png", "still": ".png", "lipsync": ".mp4", "i2v": ".mp4"}
    write_workflows(project.path("workflows"), names, still_extra=EXTRA)


def test_preflight_lists_every_missing_asset(project, staged):
    with_extra_bindings(project)
    templates = load_templates(project, ["t2i", "still"])
    result = check_assets(project, staged, templates)
    text = "\n".join(result.problems)
    assert "No reference sheet is locked" in text
    assert "wardrobe state 'bare'" in text and "mvd reference generate --state bare" in text
    assert "No plate for set 'Corridor'" in text and "No plate for set 'The Stage'" in text
    with pytest.raises(ConfigError, match="--skip-preflight"):
        result.raise_if_blocked()


def test_preflight_passes_once_everything_is_locked(project, staged, tmp_path):
    with_extra_bindings(project)
    lock(project, staged, tmp_path, "cape")
    lock(project, staged, tmp_path, "bare")
    for name in ("Corridor", "The Stage"):
        image = tmp_path / f"{name}.png"
        Image.new("RGB", (64, 36)).save(image)
        plates.lock_plate(project, staged, image, name)
    templates = load_templates(project, ["t2i", "still"])
    result = check_assets(project, staged, templates)
    assert result.problems == [] and result.warnings == []
    result.raise_if_blocked()


def test_plates_are_not_required_when_the_workflow_cannot_take_them(project, staged, tmp_path):
    lock(project, staged, tmp_path, "cape")
    lock(project, staged, tmp_path, "bare")
    templates = load_templates(project, ["t2i", "still"])  # no set_image binding
    assert check_assets(project, staged, templates).problems == []


def test_locked_plates_that_cannot_be_used_produce_a_warning(project, staged, tmp_path):
    image = tmp_path / "room.png"
    Image.new("RGB", (64, 36)).save(image)
    plates.lock_plate(project, staged, image, "Corridor")
    templates = load_templates(project, ["t2i", "still"])
    warnings = check_assets(project, staged, templates).warnings
    assert warnings and "no 'set_image' binding" in warnings[0]


def test_preflight_only_checks_the_selected_shots(project, staged, tmp_path):
    with_extra_bindings(project)
    lock(project, staged, tmp_path, "cape")
    templates = load_templates(project, ["t2i", "still"])
    result = check_assets(project, staged, templates, shot_ids=["s002"])
    text = "\n".join(result.problems)
    assert "No plate for set 'Corridor'" in text
    assert "The Stage" not in text and "'bare'" not in text


def test_preflight_notices_a_missing_file(project, staged, tmp_path):
    lock(project, staged, tmp_path, "cape")
    lock(project, staged, tmp_path, "bare")
    project.path(staged.character.references["bare"].panels["front"]).unlink()
    templates = load_templates(project, ["t2i", "still"])
    assert "missing" in "\n".join(check_assets(project, staged, templates).problems)


# -------------------------------------------------------------------- runner behavior


def run_still(project, manifest, fake, shot_id):
    comfy = ComfyClient(project.config.comfy, transport=fake.transport(), sleep=lambda _: None)
    gate = ScriptedGate([True])
    gates = QualityGates(image=gate, video=ScriptedGate([True]), face_analyzer=None)
    policy = RetryPolicy(project.config.retry, project.config.seed, llm=None)
    templates = load_templates(project, ["t2i", "still", "lipsync", "i2v"])
    runner = ShotRunner(project, manifest, comfy, gates, policy, templates, RunBudget(50))
    runner.run([AssetKind.STILL], shot_ids=[shot_id])
    return gate


def test_each_shot_is_built_from_the_front_panel_of_its_own_costume(
    project, staged, tmp_path, sample_png
):
    lock(project, staged, tmp_path, "cape")
    lock(project, staged, tmp_path, "bare")
    fake = FakeComfy(png=sample_png)
    run_still(project, staged, fake, "s002")
    run_still(project, staged, fake, "s004")
    assert fake.upload_files == ["cape_front.png", "bare_front.png"]


def test_the_judge_gets_the_full_sheet_of_the_shots_costume(project, staged, tmp_path, sample_png):
    lock(project, staged, tmp_path, "cape")
    lock(project, staged, tmp_path, "bare")
    gate = run_still(project, staged, FakeComfy(png=sample_png), "s004")
    assert gate.kwargs["reference_image"] == project.path("assets/reference/bare_sheet.png")


def test_extra_angles_and_plate_are_sent_only_when_the_workflow_binds_them(
    project, staged, tmp_path, sample_png
):
    lock(project, staged, tmp_path, "cape")
    image = tmp_path / "corridor.png"
    Image.new("RGB", (64, 36)).save(image)
    plates.lock_plate(project, staged, image, "Corridor")
    plain = FakeComfy(png=sample_png)
    run_still(project, staged, plain, "s002")
    assert plain.upload_files == ["cape_front.png"]  # nothing bound beyond the front panel

    with_extra_bindings(project)
    staged.shot("s002").still = AssetState(attempts_allowed=4)  # generate it again
    fake = FakeComfy(png=sample_png)
    run_still(project, staged, fake, "s002")
    assert fake.upload_files == [
        "cape_front.png",
        "cape_profile.png",
        "cape_three_quarter.png",
        "cape_face.png",
        "corridor.png",
    ]
    inputs = fake.queued[0]["3"]["inputs"]
    assert inputs["image"] == "mvdirector/upload_0" and inputs["set"] == "mvdirector/upload_4"
    assert inputs["face"] == "mvdirector/upload_3"


def test_a_plate_replaces_the_text_description_in_the_prompt(project, staged, tmp_path, sample_png):
    lock(project, staged, tmp_path, "cape")
    with_extra_bindings(project)
    image = tmp_path / "corridor.png"
    Image.new("RGB", (64, 36)).save(image)
    plates.lock_plate(project, staged, image, "Corridor")
    run_still(project, staged, FakeComfy(png=sample_png), "s002")
    prompt = staged.shot("s002").still.attempts[0].prompt
    assert "Picture 5 defines the location environment" in prompt
    assert "fifth reference image shows" not in prompt
    assert "a narrow black corridor" not in prompt
    # A set without a plate keeps a text Setting clause (a face-led close-up names the set).
    lock(project, staged, tmp_path, "bare")
    run_still(project, staged, FakeComfy(png=sample_png), "s004")
    unplated = staged.shot("s004").still.attempts[0].prompt
    assert "Setting: The Stage, background softly out of focus" in unplated
    assert "defines the location environment" not in unplated


def test_a_missing_costume_sheet_falls_back_to_the_base_sheet_with_a_warning(
    project, staged, tmp_path, sample_png, caplog
):
    lock(project, staged, tmp_path, "cape")
    fake = FakeComfy(png=sample_png)
    with caplog.at_level(logging.WARNING, logger="mvdirector.generation.runner"):
        run_still(project, staged, fake, "s004")
    assert fake.upload_files == ["cape_front.png"]
    assert "No reference sheet for wardrobe state 'bare'" in caplog.text


def test_no_reference_at_all_is_an_error_not_a_guess(project, staged, sample_png):
    fake = FakeComfy(png=sample_png)
    with pytest.raises(ConfigError, match="No reference sheet is locked"):
        run_still(project, staged, fake, "s002")


# ------------------------------------------------------------------------- CLI


def test_stills_are_blocked_until_assets_are_locked(project, staged):
    project.save_manifest(staged)
    result = CliRunner().invoke(app, ["stills", "-p", str(project.root)])
    assert result.exit_code == 1
    assert "Assets are not ready for stills" in result.output
    assert "mvd reference lock" in result.output
    assert not project.is_locked  # nothing started


def test_assets_command_shows_what_is_locked(project, staged, tmp_path):
    lock(project, staged, tmp_path, "cape")
    project.save_manifest(staged)
    output = CliRunner().invoke(app, ["assets", "-p", str(project.root)]).output
    assert "cape" in output and "locked, 4 panel(s)" in output
    assert "bare" in output and "MISSING" in output
    assert "Corridor" in output and "not set" in output


def test_lock_commands_update_the_manifest(project, staged, tmp_path):
    project.save_manifest(staged)
    sheet = make_sheet(tmp_path / "sheet.png")
    runner = CliRunner()
    result = runner.invoke(
        app, ["reference", "lock", str(sheet), "--state", "bare", "-p", str(project.root)]
    )
    assert result.exit_code == 0 and "4 panel(s)" in result.output
    room = tmp_path / "room.png"
    Image.new("RGB", (64, 36)).save(room)
    result = runner.invoke(
        app, ["plates", "lock", str(room), "--set", "Corridor", "-p", str(project.root)]
    )
    assert result.exit_code == 0
    saved = project.load_manifest()
    assert "bare" in saved.character.references
    assert saved.visual_bible.find_set("Corridor").plate == "assets/plates/corridor.png"


# ---------------------------------------------------- matching detail to shot size


def spec_for(staged, framing):
    base = staged.shot("s002")
    spec = (
        base.spec.model_copy(
            update={
                "framing": framing,
                "still_scene": "The singer performs directly to camera, restrained mood.",
            }
        )
        if base.spec is not None
        else None
    )
    shot = base.model_copy(
        update={
            "framing": framing,
            "still_prompt": "The singer performs directly to camera, restrained mood.",
            "spec": spec,
        }
    )
    return vision.VisionJudge.specification(shot, staged)


def test_the_judge_is_told_what_can_be_resolved_at_each_framing(staged):
    close = spec_for(staged, Framing.CLOSE_UP)
    wide = spec_for(staged, Framing.WIDE)
    assert "Detail level for a close_up shot" in close and "must be correct" in close
    assert "Detail level for a wide shot" in wide and "do not penalize" in wide
    assert vision.DETAIL_BY_FRAMING.keys() == set(Framing)


def test_no_detail_line_for_shots_without_a_singer(staged):
    shot = staged.shot("s002")
    shot.type = ShotType.BROLL
    assert "Detail level" not in vision.VisionJudge.specification(shot, staged)


def test_the_planner_is_told_to_keep_small_details_for_close_ups():
    assert "close_up or medium_close" in " ".join(prompts.SHOTS_SYSTEM.split())


# ---------------------------------------------------- multi-character references and runner


def test_duet_references_preflight_runner_and_vision_spec(project, staged, tmp_path, sample_png):
    staged.characters = {
        "elias": Character(
            name="Elias",
            appearance="Elias, a 22-year-old male.",
            wardrobe=[WardrobeState(id="coat", description="Velvet coat.")],
        ),
        "odalie": Character(
            name="Odalie",
            appearance="Odalie, a 20-year-old female.",
            wardrobe=[WardrobeState(id="gown", description="Silk gown.")],
        ),
    }
    staged.character = staged.characters["elias"]
    s2, s4 = staged.shot("s002"), staged.shot("s004")
    s2.character, s2.characters, s2.wardrobe = "elias", ["elias"], "coat"
    s4.character, s4.characters, s4.wardrobe = "odalie", ["odalie", "elias"], "gown"
    s4.character_wardrobes = {"odalie": "gown", "elias": "coat"}

    templates = load_templates(project, ["t2i", "still"])
    problems = "\n".join(
        check_assets(project, staged, templates, shot_ids=["s002", "s004"]).problems
    )
    assert "--character elias" in problems and "--character odalie" in problems

    reference.lock_reference(
        project, staged, make_sheet(tmp_path / "elias.png"), state_id="coat", character_id="elias"
    )
    reference.lock_reference(
        project, staged, make_sheet(tmp_path / "odalie.png"), state_id="gown", character_id="odalie"
    )
    assert check_assets(project, staged, templates, shot_ids=["s002", "s004"]).problems == []

    fake = FakeComfy(png=sample_png)
    run_still(project, staged, fake, "s002")
    gate = run_still(project, staged, fake, "s004")
    assert fake.upload_files == ["elias_coat_front.png", "odalie_gown_front.png"]
    assert gate.kwargs["reference_image"] == project.path("assets/reference/odalie_gown_sheet.png")
    assert gate.kwargs["extra_references"] == [
        ("Character: Elias", project.path("assets/reference/elias_coat_sheet.png"))
    ]

    with pytest.raises(ConfigError, match="Unknown character"):
        reference.lock_reference(
            project, staged, make_sheet(tmp_path / "bad.png"), state_id="coat", character_id="a"
        )

    spec = vision.VisionJudge.specification(s4, staged)
    assert "Singer (must match exactly): Odalie" in spec
    assert "Additional character in shot (Elias): Elias" in spec


def test_split_sheet_gutter_detection_bleed_trim_and_explicit_bounds(project, staged, tmp_path):
    from mvdirector import api

    # Build a 3-panel white-background turnaround sheet (1536x896) where the center subject
    # overflows slightly across the geometric 1/3 seam (x=512), so the clean white vertical
    # gutter sits shifted at x=492 instead of x=512, and the 2/3 seam sits shifted at x=1042.
    sheet = Image.new("RGB", (1536, 896), (252, 252, 252))
    # Panel 1 (front): x in [80, 470] (red jacket figure)
    for x in range(80, 470):
        for y in range(120, 820):
            sheet.putpixel((x, y), (185, 45, 45))
    # Panel 2 (side / three-quarter): shifted slightly left into x=[504, 1020] (blue coat figure)
    for x in range(504, 1020):
        for y in range(100, 820):
            sheet.putpixel((x, y), (40, 75, 195))
    # Panel 3 (back): x in [1055, 1430] (green jacket figure)
    for x in range(1055, 1430):
        for y in range(120, 820):
            sheet.putpixel((x, y), (45, 155, 70))

    panels = reference.split_sheet(sheet, "headless_3panel", inset=0.0)
    front_arr = np.asarray(panels["front"])
    side_arr = np.asarray(panels["side"])
    back_arr = np.asarray(panels["back"])
    # No blue center pixels should leak into front, and no red pixels should bleed into side.
    assert int(((front_arr[:, :, 2] > 150) & (front_arr[:, :, 0] < 100)).sum()) == 0
    assert int(((side_arr[:, :, 0] > 150) & (side_arr[:, :, 2] < 100)).sum()) == 0
    assert int(((side_arr[:, :, 2] > 150) & (side_arr[:, :, 0] < 100)).sum()) > 10_000
    assert int(((back_arr[:, :, 1] > 120) & (back_arr[:, :, 0] < 100)).sum()) > 10_000

    # Explicit panel_bounds override works through both split_sheet and api.lock_reference.
    custom_3panel = {
        "front": (60, 100, 480, 840),
        "side": (500, 90, 1030, 840),
        "back": (1045, 100, 1445, 840),
    }
    cropped = reference.split_sheet(sheet, "headless_3panel", inset=0.0, panel_bounds=custom_3panel)
    assert cropped["side"].size == (530, 750)

    row_sheet = Image.new("RGB", (1024, 512), (252, 252, 252))
    row_path = tmp_path / "row_turnaround.png"
    row_sheet.save(row_path)
    staged.character.wardrobe = [WardrobeState(id="cape", description="Red cape.")]
    project.save_manifest(staged)
    custom_row_bounds = {
        "front": (10, 20, 230, 490),
        "profile": (260, 20, 490, 490),
        "three_quarter": (520, 30, 760, 490),
        "face": (790, 40, 1000, 490),
    }
    ref_set = api.lock_reference(
        project.root,
        row_path,
        state="cape",
        panel_bounds=custom_row_bounds,
        inset=0.0,
    )
    locked_tq = Image.open(project.path(ref_set.panels["three_quarter"]))
    assert locked_tq.size == (240, 460)


def test_split_sheet_and_lock_reference_validate_bounds_and_preserve_disk_state(
    project, staged, tmp_path
) -> None:
    import math

    from mvdirector import api

    sheet = Image.new("RGB", (512, 256), (242, 242, 242))
    # Invalid insets raise ConfigError cleanly without negative-crop padding or ValueError.
    for bad_inset in (-0.25, -0.01, 0.5, 0.9, math.nan, math.inf, True):
        with pytest.raises(ConfigError):
            reference.split_sheet(sheet, "row", bad_inset)  # type: ignore[arg-type]

    # Malformed panel_bounds raise ConfigError (never TypeError/ValueError).
    for bad_bounds in (
        {
            "front": (True, False, 10, 10),
            "profile": (10, 0, 20, 10),
            "three_quarter": (20, 0, 30, 10),
            "face": (30, 0, 40, 10),
        },
        {
            "front": (0, 0, 10),
            "profile": (10, 0, 20, 10),
            "three_quarter": (20, 0, 30, 10),
            "face": (30, 0, 40, 10),
        },
        {
            "front": (0.5, 0.5, 10.5, 10.5),
            "profile": (10, 0, 20, 10),
            "three_quarter": (20, 0, 30, 10),
            "face": (30, 0, 40, 10),
        },
    ):
        with pytest.raises(ConfigError):
            reference.split_sheet(sheet, "row", 0.0, panel_bounds=bad_bounds)  # type: ignore[arg-type]

    # Narrow 32x32 row sheet with foreground blocks clamps gutter search so cells never collapse.
    tiny = Image.new("RGB", (32, 32), (245, 245, 245))
    for y in range(4, 28):
        for x in (*range(2, 6), *range(8, 12), *range(18, 22), *range(25, 30)):
            tiny.putpixel((x, y), (30, 30, 30))
    tiny_panels = reference.split_sheet(tiny, "row", 0.0)
    assert len(tiny_panels) == 4 and all(p.width >= 2 for p in tiny_panels.values())

    # Diverse image modes and extreme aspect ratios succeed cleanly.
    for mode in ("RGBA", "L", "P"):
        mode_panels = reference.split_sheet(Image.new(mode, (400, 100)), "row", 0.012)
        assert len(mode_panels) == 4 and all(p.width > 0 for p in mode_panels.values())

    # Atomic lock_reference: failed panel_bounds must NOT overwrite existing sheet.png on disk.
    staged.character.wardrobe = [WardrobeState(id="cape", description="Red cape.")]
    project.save_manifest(staged)
    good_path = tmp_path / "good_row.png"
    Image.new("RGB", (512, 256), (200, 30, 30)).save(good_path)
    locked = api.lock_reference(project.root, good_path, state="cape")
    before_bytes = project.path(locked.sheet).read_bytes()

    bad_replacement = tmp_path / "new_row.png"
    Image.new("RGB", (512, 256), (30, 200, 30)).save(bad_replacement)
    with pytest.raises(ConfigError):
        api.lock_reference(
            project.root,
            bad_replacement,
            state="cape",
            panel_bounds={
                "front": (0, 0, 9999, 100),
                "profile": (10, 0, 20, 10),
                "three_quarter": (20, 0, 30, 10),
                "face": (30, 0, 40, 10),
            },
        )
    assert project.path(locked.sheet).read_bytes() == before_bytes

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not-a-valid-image")
    with pytest.raises(ConfigError):
        api.lock_reference(project.root, corrupt, state="cape")
    loop = tmp_path / "loop.png"
    loop.symlink_to("loop.png")
    with pytest.raises(ConfigError):
        api.lock_reference(project.root, loop, state="cape")


def _make_grid_sheet(path, size=(1536, 1536)):
    """Create a 2x2 grid turnaround sheet with four distinct quadrant colors."""
    width, height = size
    image = Image.new("RGB", (width, height), "white")
    for index, color in enumerate(PANEL_COLORS):
        x, y = index % 2, index // 2
        box = (x * width // 2, y * height // 2, (x + 1) * width // 2, (y + 1) * height // 2)
        image.paste(Image.new("RGB", (box[2] - box[0], box[3] - box[1]), color), box[:2])
    image.save(path)
    return path


def test_lock_reference_explicit_grid_layout_on_default_row_project(
    project, staged, tmp_path, sample_mp4
) -> None:
    import json

    from mvdirector import api

    assert project.config.reference.layout == "row"
    grid_path = _make_grid_sheet(tmp_path / "turnaround_1536.png", (1536, 1536))

    # 1) Direct generation.reference.lock_reference with explicit layout="grid" and inset=0.0
    locked = reference.lock_reference(
        project, staged, grid_path, state_id="cape", layout="grid", inset=0.0
    )
    assert locked.layout == "grid"
    assert list(locked.panels) == ["front", "profile", "three_quarter", "face"]
    for idx, name in enumerate(("front", "profile", "three_quarter", "face")):
        with Image.open(project.path(locked.panels[name])) as panel_img:
            panel_size = panel_img.size
            panel_center = _center(panel_img)
        assert panel_size == (768, 768)
        assert panel_center == PANEL_COLORS[idx]

    sidecar = reference.sheet_metadata_sidecar_path(project.path(locked.sheet))
    assert sidecar.is_file()
    assert json.loads(sidecar.read_text(encoding="utf-8")) == {"layout": "grid"}

    # 2) api.lock_reference with explicit layout="grid" on default 'row' project
    project.save_manifest(staged)
    api_locked = api.lock_reference(project.root, grid_path, state="bare", layout="grid")
    assert api_locked.layout == "grid"
    assert list(api_locked.panels) == ["front", "profile", "three_quarter", "face"]
    inset_px = int(768 * project.config.reference.panel_inset)
    expected_dim = 768 - 2 * inset_px
    for idx, name in enumerate(("front", "profile", "three_quarter", "face")):
        with Image.open(project.path(api_locked.panels[name])) as panel_img:
            panel_size = panel_img.size
            panel_center = _center(panel_img)
        assert panel_size == (expected_dim, expected_dim)
        assert panel_center == PANEL_COLORS[idx]

    reloaded = project.load_manifest()
    assert reloaded.character.references["bare"].layout == "grid"

    # 3) CLI `mvd reference lock --layout grid`
    cli_res = CliRunner().invoke(
        app,
        [
            "reference",
            "lock",
            str(grid_path),
            "--state",
            "cape",
            "--layout",
            "grid",
            "-p",
            str(project.root),
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert "4 panel(s)" in cli_res.output
    assert project.load_manifest().character.references["cape"].layout == "grid"

    # 4) Turnaround video generation forwards the locked sheet's effective layout (e.g.
    #    headless_3panel on a default 'row' project triggers neck-down turnaround phrasing).
    h3_path = tmp_path / "headless_1536x1024.png"
    Image.new("RGB", (1536, 1024), (120, 140, 160)).save(h3_path)
    api.lock_reference(project.root, h3_path, state="bare", layout="headless_3panel")
    fake = FakeComfy(mp4=sample_mp4)
    templates = load_templates(project, ["i2v"])
    with comfy_client(project, fake) as comfy:
        reference.generate_video_candidates(
            project, project.load_manifest(), comfy, templates, "bare", count=1
        )
    video_prompt = fake.queued[0]["1"]["inputs"]["text"]
    assert "three neck-down full-body panels" in video_prompt


def test_lock_reference_explicit_row_columns_and_headless_3panel_layouts(
    project, staged, tmp_path
) -> None:
    import json

    from mvdirector import api

    project.save_manifest(staged)
    row_path = make_sheet(tmp_path / "row_sheet.png", "row")
    grid_path = _make_grid_sheet(tmp_path / "grid_sheet.png", (1536, 1536))
    # Attach a grid sidecar to verify explicit layout="row" always overrides sidecar metadata.
    reference.sheet_metadata_sidecar_path(grid_path).write_text(
        json.dumps({"layout": "grid"}), encoding="utf-8"
    )

    # Explicit layout="row" succeeds on a row sheet (even when config.reference.layout='grid').
    project.config.reference.layout = "grid"
    locked_row = reference.lock_reference(project, staged, row_path, state_id="cape", layout="row")
    assert locked_row.layout == "row"
    assert list(locked_row.panels) == ["front", "profile", "three_quarter", "face"]

    # Explicit layout="row" rejects a 1536x1536 square sheet even with a 'grid' sidecar.
    with pytest.raises(ConfigError, match="does not look like a 'row' sheet"):
        reference.lock_reference(project, staged, grid_path, state_id="cape", layout="row")

    # Explicit layout="grid" rejects a 2048x896 row sheet.
    with pytest.raises(ConfigError, match="does not look like a 'grid' sheet"):
        reference.lock_reference(project, staged, row_path, state_id="cape", layout="grid")

    # Explicit layout="columns" / "headless_3panel" on 1536x1024 sheets on a default 'row' project.
    project.config.reference.layout = "row"
    wide_3_2 = tmp_path / "sheet_1536x1024.png"
    Image.new("RGB", (1536, 1024), (120, 140, 160)).save(wide_3_2)
    locked_cols = api.lock_reference(
        project.root, wide_3_2, state="cape", layout="columns", inset=0.0
    )
    assert locked_cols.layout == "columns"
    assert list(locked_cols.panels) == ["face", "profile", "front", "back"]
    with Image.open(project.path(locked_cols.panels["face"])) as img:
        face_size = img.size
    with Image.open(project.path(locked_cols.panels["front"])) as img:
        front_size = img.size
    assert face_size == (512, 512)
    assert front_size == (512, 1024)

    locked_h3 = api.lock_reference(
        project.root, wide_3_2, state="bare", layout="headless_3panel", inset=0.0
    )
    assert locked_h3.layout == "headless_3panel"
    assert list(locked_h3.panels) == ["front", "side", "back"]
    with Image.open(project.path(locked_h3.panels["side"])) as img:
        side_size = img.size
    assert side_size == (512, 1024)


def test_lock_reference_invalid_layout_rejected_without_disk_mutation(
    project, staged, tmp_path
) -> None:
    from mvdirector import api

    project.save_manifest(staged)
    good_row = make_sheet(tmp_path / "good.png", "row")
    locked = api.lock_reference(project.root, good_row, state="cape")
    before_bytes = project.path(locked.sheet).read_bytes()

    replacement = _make_grid_sheet(tmp_path / "replacement.png", (1536, 1536))
    for bad_layout in ("bogus", "", "GRID", "2x2", 123, True):
        for single in (False, True):
            with pytest.raises(ConfigError, match="Unknown sheet layout"):
                api.lock_reference(
                    project.root,
                    replacement,
                    state="cape",
                    single=single,
                    layout=bad_layout,  # type: ignore[arg-type]
                )
    assert project.path(locked.sheet).read_bytes() == before_bytes
    assert project.load_manifest().character.references["cape"].layout == "row"


def test_lock_reference_auto_layout_detection_and_strict_rejections(
    project, staged, tmp_path
) -> None:
    import json

    assert project.config.reference.layout == "row"

    # 1) layout="auto" resolves 1536x1536 grid sheet cleanly on a default 'row' project.
    grid_path = _make_grid_sheet(tmp_path / "auto_grid.png", (1536, 1536))
    locked_grid = reference.lock_reference(
        project, staged, grid_path, state_id="cape", layout="auto", inset=0.0
    )
    assert locked_grid.layout == "grid"
    grid_centers = []
    for name in ("front", "profile", "three_quarter", "face"):
        with Image.open(project.path(locked_grid.panels[name])) as img:
            grid_centers.append(_center(img))
    assert grid_centers == PANEL_COLORS

    # 2) layout="auto" resolves 2048x896 row sheet cleanly on a 'row' project and a 'grid' project.
    row_path = make_sheet(tmp_path / "auto_row.png", "row")
    locked_row = reference.lock_reference(project, staged, row_path, state_id="bare", layout="auto")
    assert locked_row.layout == "row"

    project.config.reference.layout = "grid"
    locked_row_on_grid = reference.lock_reference(
        project, staged, row_path, state_id="cape", layout="auto"
    )
    assert locked_row_on_grid.layout == "row"
    project.config.reference.layout = "row"

    # 3) layout="auto" rejects genuinely non-sheet aspect ratios (portrait & ultra-wide strip).
    portrait = tmp_path / "tall_portrait.png"
    Image.new("RGB", (768, 1280), "gray").save(portrait)
    with pytest.raises(ConfigError, match="does not look like any supported reference sheet"):
        reference.lock_reference(project, staged, portrait, state_id="cape", layout="auto")

    banner = tmp_path / "banner.png"
    Image.new("RGB", (5000, 100), "gray").save(banner)
    with pytest.raises(ConfigError, match="does not look like any supported reference sheet"):
        reference.lock_reference(project, staged, banner, state_id="cape", layout="auto")

    # 4) layout="auto" refuses ambiguous 1536x1024 (columns vs headless_3panel) without metadata,
    #    and succeeds once a layout sidecar disambiguates it.
    ambig = tmp_path / "ambig_3_2.png"
    Image.new("RGB", (1536, 1024), "gray").save(ambig)
    with pytest.raises(ConfigError, match="matches multiple sheet layouts"):
        reference.lock_reference(project, staged, ambig, state_id="cape", layout="auto")

    reference.sheet_metadata_sidecar_path(ambig).write_text(
        json.dumps({"layout": "headless_3panel"}), encoding="utf-8"
    )
    locked_disambig = reference.lock_reference(
        project, staged, ambig, state_id="cape", layout="auto"
    )
    assert locked_disambig.layout == "headless_3panel"
    assert list(locked_disambig.panels) == ["front", "side", "back"]

    # 5) Sidecar claiming 'grid' on a tall portrait STILL fails aspect validation under 'auto'.
    reference.sheet_metadata_sidecar_path(portrait).write_text(
        json.dumps({"layout": "grid"}), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="does not look like its recorded 'grid' sheet layout"):
        reference.lock_reference(project, staged, portrait, state_id="cape", layout="auto")


def test_lock_reference_sidecar_metadata_and_security_guards(project, staged, tmp_path) -> None:
    import json

    assert project.config.reference.layout == "row"

    # 1) Unannotated 1536x1536 square image with layout=None STILL fails on default 'row' project
    #    so an accidental single square portrait is never silently sliced into quarters.
    plain_square = _make_grid_sheet(tmp_path / "unannotated_1536.png", (1536, 1536))
    with pytest.raises(ConfigError, match="does not look like a 'row' sheet.*--single"):
        reference.lock_reference(project, staged, plain_square, state_id="cape")

    # 2) Known grid candidate with .layout.json sidecar locks cleanly with layout=None.
    cand_grid = _make_grid_sheet(tmp_path / "cand_grid.png", (1536, 1536))
    reference.sheet_metadata_sidecar_path(cand_grid).write_text(
        json.dumps({"layout": "grid", "panel_names": list(reference.SEED_GRID_PANEL_NAMES)}),
        encoding="utf-8",
    )
    locked = reference.lock_reference(project, staged, cand_grid, state_id="cape", inset=0.0)
    assert locked.layout == "grid"
    assert list(locked.panels) == ["front", "profile", "back", "face"]

    # 3) Re-locking / recropping the locked grid sheet in place with panel_bounds works with
    #    layout=None because lock_reference persisted <sheet>.layout.json.
    locked_sheet_path = project.path(locked.sheet)
    recropped = reference.lock_reference(
        project,
        staged,
        locked_sheet_path,
        state_id="cape",
        inset=0.0,
        panel_bounds={
            "front": (0, 0, 700, 700),
            "profile": (768, 0, 1500, 700),
            "back": (0, 768, 700, 1500),
            "face": (768, 768, 1500, 1500),
        },
    )
    assert recropped.layout == "grid"
    with Image.open(project.path(recropped.panels["front"])) as img:
        recropped_front_size = img.size
    assert recropped_front_size == (700, 700)

    # 3b) Re-locking / recropping in place still works even if <sheet>.layout.json is missing,
    #     recovering layout & panel names from manifest.json and restoring the sidecar.
    locked_sidecar = reference.sheet_metadata_sidecar_path(locked_sheet_path)
    locked_sidecar.unlink()
    recropped_manifest = reference.lock_reference(
        project,
        staged,
        locked_sheet_path,
        state_id="cape",
        inset=0.0,
        panel_bounds={
            "front": (0, 0, 680, 680),
            "profile": (768, 0, 1500, 680),
            "back": (0, 768, 680, 1500),
            "face": (768, 768, 1500, 1500),
        },
    )
    assert recropped_manifest.layout == "grid"
    assert list(recropped_manifest.panels) == ["front", "profile", "back", "face"]
    with Image.open(project.path(recropped_manifest.panels["front"])) as img:
        recropped_manifest_front_size = img.size
    assert recropped_manifest_front_size == (680, 680)
    assert json.loads(locked_sidecar.read_text(encoding="utf-8")) == {
        "layout": "grid",
        "panel_names": list(reference.SEED_GRID_PANEL_NAMES),
    }

    # 4) Switching to split=False (single portrait) clears stale .layout.json and sets layout=None.
    single_portrait = tmp_path / "single.png"
    Image.new("RGB", (800, 800), (90, 90, 90)).save(single_portrait)
    locked_single = reference.lock_reference(
        project, staged, single_portrait, state_id="cape", split=False, layout="grid"
    )
    assert locked_single.panels == {}
    assert locked_single.layout is None
    assert not reference.sheet_metadata_sidecar_path(locked_sheet_path).exists()

    # 5) Corrupted or invalid-layout sidecar falls back to config.layout (never bypasses check).
    bad_meta_img = _make_grid_sheet(tmp_path / "bad_meta.png", (1536, 1536))
    reference.sheet_metadata_sidecar_path(bad_meta_img).write_text("{not-json", encoding="utf-8")
    with pytest.raises(ConfigError, match="does not look like a 'row' sheet"):
        reference.lock_reference(project, staged, bad_meta_img, state_id="cape")

    reference.sheet_metadata_sidecar_path(bad_meta_img).write_text(
        json.dumps({"layout": "unknown_layout"}), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="does not look like a 'row' sheet"):
        reference.lock_reference(project, staged, bad_meta_img, state_id="cape")

    # 6) Unsafe panel_names in sidecar (path traversal) are ignored; falls back to safe defaults.
    traversal_img = _make_grid_sheet(tmp_path / "traversal_names.png", (1536, 1536))
    reference.sheet_metadata_sidecar_path(traversal_img).write_text(
        json.dumps({"layout": "grid", "panel_names": ["../escape", "profile", "back", "face"]}),
        encoding="utf-8",
    )
    safe_locked = reference.lock_reference(project, staged, traversal_img, state_id="bare")
    assert list(safe_locked.panels) == ["front", "profile", "three_quarter", "face"]

    # 7) Symlinked input sidecar and destination sidecar are refused without mutating disk.
    secret_target = tmp_path / "secret.json"
    secret_target.write_text(json.dumps({"layout": "grid"}), encoding="utf-8")
    sym_img = _make_grid_sheet(tmp_path / "sym_in.png", (1536, 1536))
    reference.sheet_metadata_sidecar_path(sym_img).symlink_to(secret_target)
    with pytest.raises(ConfigError, match="symlinked reference layout sidecar"):
        reference.lock_reference(project, staged, sym_img, state_id="cape")

    before_bytes = locked_sheet_path.read_bytes()
    dest_sidecar = reference.sheet_metadata_sidecar_path(locked_sheet_path)
    dest_sidecar.symlink_to(secret_target)
    try:
        with pytest.raises(ConfigError, match="symlinked reference layout sidecar"):
            reference.lock_reference(project, staged, plain_square, state_id="cape", layout="grid")
        assert locked_sheet_path.read_bytes() == before_bytes
    finally:
        dest_sidecar.unlink(missing_ok=True)

    # 8) Non-regular destination sidecar (directory) is refused without mutating disk.
    dest_sidecar.mkdir()
    try:
        with pytest.raises(ConfigError, match="not a regular file"):
            reference.lock_reference(project, staged, plain_square, state_id="cape", layout="grid")
        assert locked_sheet_path.read_bytes() == before_bytes
    finally:
        dest_sidecar.rmdir()

    # 9) Valid image whose sidecar name exceeds NAME_MAX does not crash with unhandled OSError.
    long_row = make_sheet(tmp_path / ("r" * 246 + ".png"), "row")
    locked_long = reference.lock_reference(project, staged, long_row, state_id="bare")
    assert locked_long.layout == "row"


def test_api_audit_uses_recorded_candidate_layout_over_project_layout(tmp_path, monkeypatch):
    """A 2x2 grid candidate on a default 'row' project is judged as a grid, not a row sheet."""
    from types import SimpleNamespace

    from mvdirector import api
    from mvdirector.generation import reference as reference_mod

    seen: list[str] = []

    def fake_audit(image, manifest, **kwargs):
        seen.append(kwargs["layout"])
        return True, None

    fake_project = SimpleNamespace(
        load_manifest=lambda: None,
        config=SimpleNamespace(
            reference=SimpleNamespace(layout="row"),
            planning=SimpleNamespace(learned_rules=[]),
        ),
    )
    monkeypatch.setattr(api, "open_project", lambda _ref: fake_project)
    monkeypatch.setattr(reference_mod, "audit_reference_sheet", fake_audit)

    grid = tmp_path / "hero_candidate_01.png"
    Image.new("RGB", (64, 64), "gray").save(grid)
    reference_mod._write_sheet_metadata_sidecar(grid, "grid")
    plain = tmp_path / "legacy_candidate.png"
    Image.new("RGB", (160, 64), "gray").save(plain)

    api.audit_reference_sheet(tmp_path, grid, llm_client=object())
    api.audit_reference_sheet(tmp_path, plain, llm_client=object())
    assert seen == ["grid", "row"]
