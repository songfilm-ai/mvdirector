# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Wave 4 (SF-117): structured focal_objects preflight coverage without English stopword dicts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from mvdirector.generation import preflight
from mvdirector.generation.preflight import lint_reference_coverage
from mvdirector.models import (
    AssetState,
    AudioSlice,
    Character,
    Framing,
    Manifest,
    PropDesign,
    ReferenceSet,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    VisualBible,
    WardrobeState,
)
from mvdirector.planning import planner, prompts

ROOT = Path(__file__).resolve().parents[1]


def _make_shot(
    idx: int,
    *,
    section: str,
    setting: str = "",
    still_prompt: str = "",
    props: list[str] | None = None,
    focal_objects: list[str] | None = None,
    still_override: str = "",
    prop_focus: list[str] | None = None,
) -> Shot:
    spec = ShotSpec(
        framing=Framing.MEDIUM,
        still_scene=still_prompt,
        focal_objects=list(focal_objects or []),
        prop_focus=list(prop_focus or []),
    )
    return Shot(
        id=f"s{idx:03d}",
        index=idx - 1,
        start=float((idx - 1) * 4),
        end=float(idx * 4),
        num_frames=97,
        type=ShotType.PERFORMANCE,
        framing=Framing.MEDIUM,
        section=section,
        setting=setting,
        props=list(props or []),
        still_prompt=still_prompt,
        still=AssetState(prompt_override=still_override),
        spec=spec,
        audio_slice=AudioSlice(
            path=f"assets/audio/s{idx:03d}.wav",
            start=float((idx - 1) * 4),
            end=float(idx * 4),
            head_handle=0.0,
        ),
    )


def test_stopword_dictionary_and_prose_noun_chunker_are_completely_retired() -> None:
    retired = (
        "_COVERAGE_STOPWORDS",
        "_SET_LOCATION_NOUNS",
        "_MATERIAL_MODIFIERS",
        "_GARMENT_SUFFIXES",
        "_PHRASE_CLOSERS",
        "_CLAUSE_SUBJECTS",
        "_CHUNK_RE",
        "_PREPOSITION_PREFIX",
        "_DETERMINER_PREFIX",
        "_extract_noun_candidates",
        "_is_stopword_token",
        "_expand_garment_tokens",
    )
    for symbol in retired:
        assert not hasattr(preflight, symbol), f"{symbol} should be deleted from preflight.py"


def test_shotspec_focal_objects_validation_serialization_and_schema_parity() -> None:
    # Empty default is omitted from JSON serialization for backward-compatible dumps.
    assert "focal_objects" not in ShotSpec().model_dump(mode="json")

    # Sanitization, deduplication (case-insensitive), and 8-item cap.
    spec = ShotSpec(
        focal_objects=[
            "  Brass Lantern ",
            "brass lantern",
            "8mm projector",
            "samisen",
            "tarot deck",
            "ceramic tea bowl",
            "copper kettle",
            "tin flute",
            "glass prism",
            "ninth item dropped",
        ]
    )
    assert len(spec.focal_objects) == 8
    assert spec.focal_objects[0] == "Brass Lantern"
    assert "ninth item dropped" not in spec.focal_objects
    assert ShotSpec(focal_objects=["brass lantern"]).model_dump(mode="json")["focal_objects"] == [
        "brass lantern"
    ]

    # Non-list / non-string inputs are rejected on ShotSpec.
    with pytest.raises(ValidationError):
        ShotSpec.model_validate({"focal_objects": "brass lantern"})
    with pytest.raises(ValidationError):
        ShotSpec.model_validate({"focal_objects": [123]})

    # Committed manifest.schema.json exposes ShotSpec.focal_objects.
    schema = json.loads((ROOT / "schemas" / "manifest.schema.json").read_text(encoding="utf-8"))
    shot_spec_props = schema["$defs"]["ShotSpec"]["properties"]
    assert "focal_objects" in shot_spec_props

    # Prompt budget stays under 600 words and documents focal_objects.
    assert len(prompts.SHOTS_SYSTEM.split()) < 600
    assert "focal_objects" in prompts.SHOTS_SYSTEM
    assert "focal_objects" in prompts.VISUAL_SHOTS_SYSTEM


def test_planner_wires_focal_objects_and_captures_unresolved_creative_props() -> None:
    bible = VisualBible(
        style="analog concert film",
        settings=[SetDesign(name="Studio Stage", description="Warm wood acoustic studio.")],
        props=[PropDesign(id="ribbon_mic", name="Ribbon Mic", description="Vintage silver mic.")],
    )
    shot = _make_shot(1, section="Verse 1", setting="Studio Stage")

    creative = planner.ShotCreative.model_validate(
        {
            "id": "s001",
            "type": "performance",
            "framing": "medium",
            "setting": "Studio Stage",
            "still_scene": "Vocalist sings beside a brass metronome and vintage ribbon mic.",
            "motion_action": "Sways gently on the beat.",
            "props": ["ribbon_mic", "brass_metronome"],
            "focal_objects": ["8mm projector", "brass metronome", 42, None, "  "],
        }
    )
    assert creative.focal_objects == ["8mm projector", "brass metronome"]

    planner._apply_creative(
        shot,
        creative,
        bible,
        lipsync_widest=Framing.MEDIUM_CLOSE,
        characters={"lead": Character(name="Vocalist", appearance="singer")},
    )
    assert shot.props == ["ribbon_mic"]
    assert shot.spec is not None
    # Unresolved creative.props ("brass_metronome") merges cleanly without duplicates.
    assert shot.spec.focal_objects == ["8mm projector", "brass metronome"]

    # Rule-based cutaway clears stale focal_objects on set cutaways and records prop cutaways.
    broll_shot = _make_shot(2, section="Chorus", setting="Studio Stage", focal_objects=["stale"])
    broll_shot.type = ShotType.BROLL
    planner.apply_rule_based_cutaway(broll_shot, bible=bible)
    assert broll_shot.spec is not None
    assert broll_shot.spec.focal_objects == []

    prop_broll = _make_shot(3, section="Bridge", setting="Studio Stage")
    prop_broll.type = ShotType.BROLL
    prop_broll.props = ["ribbon_mic"]
    planner.apply_rule_based_cutaway(prop_broll, bible=bible)
    assert prop_broll.spec is not None
    assert prop_broll.spec.focal_objects == ["Ribbon Mic"]


def test_lint_detects_diverse_unseen_non_english_and_alphanumeric_props_and_sets() -> None:
    manifest = Manifest(
        title="Cross-Genre Test",
        duration=16.0,
        fps=24,
        visual_bible=VisualBible(
            settings=[
                SetDesign(
                    name="Tea House",
                    description="Tatami room with shoji screens.",
                    plate="assets/plates/tea_house.png",
                )
            ],
            props=[
                PropDesign(
                    id="silver_locket",
                    name="Silver Locket",
                    description="Engraved oval locket on a thin silver chain.",
                    plate="assets/props/locket.png",
                )
            ],
        ),
        character=Character(
            name="Hana",
            appearance="Musician wearing an indigo silk kimono.",
            wardrobe=[
                WardrobeState(
                    id="stage",
                    description="Indigo kimono",
                    accessories=["jade hairpin"],
                )
            ],
            references={"base": ReferenceSet(sheet="assets/ref/hana.png")},
        ),
        shots=[
            _make_shot(
                1,
                section="Intro",
                setting="Onsen Courtyard",
                still_prompt="Hana tunes a shamisen under snow by an 8mm projector.",
                focal_objects=[
                    "shamisen",
                    "8mm projector",
                    "engraved locket",  # covered by locked Silver Locket description + alias head
                    "jade hairpin",  # covered by locked character wardrobe accessory
                    "gold locket",  # distinct from Silver Locket — must NOT be falsely suppressed
                ],
            ),
            _make_shot(
                2,
                section="Verse 1",
                setting="Onsen Courtyard",
                still_prompt="Close frame on the shamisen pegs and glowing 8mm projector.",
                focal_objects=[
                    "a shamisen",
                    "8mm projector",
                    "engraved locket",
                    "jade hairpin",
                    "gold locket",
                ],
            ),
            _make_shot(
                3,
                section="Chorus",
                setting="Onsen Courtyard",
                still_prompt="Steam drifts past the shamisen, 8mm projector, and gold locket.",
                focal_objects=[
                    "the shamisen",
                    "8mm projector",
                    "engraved locket",
                    "jade hairpin",
                    "gold locket",
                ],
            ),
        ],
    )
    findings = lint_reference_coverage(manifest)
    by_noun = {f.noun: f for f in findings}

    assert "Onsen Courtyard" in by_noun
    assert by_noun["Onsen Courtyard"].entity_kind == "set"
    assert by_noun["Onsen Courtyard"].declared is False
    assert by_noun["Onsen Courtyard"].suggested_command == (
        "mvd plates generate --set 'Onsen Courtyard'"
    )

    assert {"shamisen", "8mm projector", "gold locket"}.issubset(by_noun)
    assert by_noun["8mm projector"].suggested_command == "mvd props generate --prop 8mm_projector"
    assert "engraved locket" not in by_noun
    assert "jade hairpin" not in by_noun


def test_lint_guards_stale_still_prompt_override_and_deduplicates_unlocked_props() -> None:
    manifest = Manifest(
        title="Override Guard Test",
        duration=16.0,
        fps=24,
        visual_bible=VisualBible(
            props=[
                PropDesign(
                    id="brass_compass",
                    name="Brass Compass",
                    description="Engraved maritime compass.",
                )
            ]
        ),
        shots=[
            _make_shot(
                1,
                section="Verse 1",
                still_prompt="Singer holds a glass hourglass and engraved compass.",
                still_override="Singer stands alone in an empty foggy alley.",
                focal_objects=["glass hourglass", "engraved compass"],
            ),
            _make_shot(
                2,
                section="Chorus",
                still_prompt="Singer holds a glass hourglass and engraved compass.",
                still_override="Singer stands alone in an empty foggy alley.",
                focal_objects=["glass hourglass", "engraved compass"],
            ),
            _make_shot(
                3,
                section="Bridge",
                still_prompt="Singer holds a glass hourglass and engraved compass.",
                still_override="Singer stands alone in an empty foggy alley.",
                focal_objects=["glass hourglass", "engraved compass"],
            ),
        ],
    )
    # Overridden still prompts drop both objects, so stale focal_objects must not fire.
    assert lint_reference_coverage(manifest) == []

    # When still_override still mentions the object, or when there is no override, it is detected
    # and declared-but-unlocked props are never duplicated as undeclared props.
    active_manifest = Manifest(
        title="Active Match Test",
        duration=16.0,
        fps=24,
        visual_bible=manifest.visual_bible,
        shots=[
            _make_shot(
                1,
                section="Verse 1",
                still_prompt="Performer lifts the engraved compass.",
                still_override="Close shot of the engraved compass on rain-slick stone.",
                focal_objects=["engraved compass"],
                props=["undeclared_lantern"],
            ),
            _make_shot(
                2,
                section="Chorus",
                still_prompt="Performer lifts the engraved compass.",
                focal_objects=["engraved compass"],
                props=["undeclared_lantern"],
            ),
            _make_shot(
                3,
                section="Bridge",
                still_prompt="Performer lifts the engraved compass.",
                focal_objects=["engraved compass"],
                props=["undeclared_lantern"],
            ),
        ],
    )
    findings = lint_reference_coverage(active_manifest)
    by_noun = {f.noun: f for f in findings}
    assert "Brass Compass" in by_noun and by_noun["Brass Compass"].declared is True
    assert "engraved compass" not in by_noun
    assert "undeclared lantern" in by_noun and by_noun["undeclared lantern"].declared is False


def test_pass1_review_entity_matching_negations_scoping_and_symmetry() -> None:
    # 1. Wardrobe and prop negation clauses ("no hat, no guitar, no cape", "not gold") never
    # suppress recurring focal_objects.
    neg_manifest = Manifest(
        title="Negation Clause Test",
        duration=12.0,
        fps=24,
        character=Character(
            name="Lead",
            appearance="Singer in casual clothes.",
            wardrobe=[
                WardrobeState(
                    id="casual",
                    description="Denim jacket, no hat, no guitar, no cape.",
                )
            ],
            references={"base": ReferenceSet(sheet="assets/ref/lead.png")},
        ),
        visual_bible=VisualBible(
            props=[
                PropDesign(
                    id="silver_key",
                    name="Silver Key",
                    description="Antique silver key, not gold.",
                    plate="assets/props/key.png",
                )
            ]
        ),
        shots=[
            _make_shot(
                i + 1,
                section=sec,
                focal_objects=["guitar", "cape", "hat", "gold key"],
            )
            for i, sec in enumerate(["Verse 1", "Chorus", "Bridge"])
        ],
    )
    neg_nouns = {f.noun for f in lint_reference_coverage(neg_manifest)}
    assert {"guitar", "cape", "hat", "gold key"}.issubset(neg_nouns)

    # 2. Unlocked set descriptions and locked set descriptions never leak across unrelated sets,
    # and unlocked character appearance never suppresses B-roll focal objects.
    scope_manifest = Manifest(
        title="Cross-Set Isolation Test",
        duration=12.0,
        fps=24,
        character=Character(
            name="Elena",
            appearance="24yo woman with a small scar near her left temple.",
        ),
        visual_bible=VisualBible(
            settings=[
                SetDesign(
                    name="Harbor Pier",
                    description="Weathered wooden pier with a hanging lantern.",
                    set_dressing=["hanging lantern"],
                ),
                SetDesign(
                    name="Jazz Club",
                    description="Smoky lounge with a brass trumpet on the bar.",
                    set_dressing=["brass trumpet"],
                    plate="assets/plates/jazz.png",
                ),
                SetDesign(
                    name="Attic", description="Dusty attic.", plate="assets/plates/attic.png"
                ),
            ]
        ),
        shots=[
            Shot(
                id=f"s00{i + 1}",
                index=i,
                start=float(i * 4),
                end=float((i + 1) * 4),
                num_frames=97,
                type=ShotType.BROLL,
                framing=Framing.MEDIUM,
                section=sec,
                setting="Attic",
                spec=ShotSpec(focal_objects=["lantern", "brass trumpet", "temple"]),
                audio_slice=AudioSlice(path="a.wav", start=0.0, end=4.0, head_handle=0.0),
            )
            for i, sec in enumerate(["Verse 1", "Chorus", "Bridge"])
        ],
    )
    scope_nouns = {f.noun for f in lint_reference_coverage(scope_manifest)}
    assert {"lantern", "brass trumpet", "temple"}.issubset(scope_nouns)

    # 3. Unlocked prop description never misattributes an unrelated object ("violin case") to
    # "Ceramic Mask", and unlocked prop symmetry holds for shot.props=["engraved_compass"].
    sym_manifest = Manifest(
        title="Symmetry & Attribution Test",
        duration=12.0,
        fps=24,
        visual_bible=VisualBible(
            props=[
                PropDesign(
                    id="mask",
                    name="Ceramic Mask",
                    description="Painted mask resting on a violin case.",
                ),
                PropDesign(
                    id="brass_compass",
                    name="Brass Compass",
                    description="Engraved maritime compass.",
                ),
            ]
        ),
        shots=[
            _make_shot(
                i + 1,
                section=sec,
                props=["engraved_compass"],
                focal_objects=["violin case"],
            )
            for i, sec in enumerate(["Verse 1", "Chorus", "Bridge"])
        ],
    )
    sym_by_noun = {f.noun: f for f in lint_reference_coverage(sym_manifest)}
    assert "Ceramic Mask" not in sym_by_noun
    assert "violin case" in sym_by_noun and sym_by_noun["violin case"].declared is False
    assert "Brass Compass" in sym_by_noun and sym_by_noun["Brass Compass"].declared is True


def test_pass1_review_unicode_hyphens_control_chars_singularize_and_raw_override() -> None:
    import shlex
    import unicodedata

    from mvdirector.models import RawPromptOverride

    # 1. Non-Latin focal objects and sets produce distinct valid slugs and preserve Unicode display.
    unicode_manifest = Manifest(
        title="Unicode Test",
        duration=12.0,
        fps=24,
        shots=[
            _make_shot(
                i + 1,
                section=sec,
                setting="京都茶室",
                focal_objects=[
                    "三味線",
                    "提灯",
                    "балалайка",
                    "가야금",
                    "painted canvas",
                    "camera lenses",
                ],
            )
            for i, sec in enumerate(["Intro", "Verse 1", "Chorus"])
        ],
    )
    u_by_noun = {f.noun: f for f in lint_reference_coverage(unicode_manifest)}
    assert "京都茶室" in u_by_noun and u_by_noun["京都茶室"].entity_kind == "set"
    for obj in ("三味線", "提灯", "балалайка", "가야금", "painted canvas", "camera lens"):
        assert obj in u_by_noun, f"missing {obj!r} in {sorted(u_by_noun)}"
    # Non-Latin slugs are distinct and shell-safe (no collision on "prop").
    slugs = {
        shlex.split(u_by_noun[obj].suggested_command)[-1]
        for obj in ("三味線", "提灯", "балалайка", "가야금")
    }
    assert len(slugs) == 4
    assert all(s.startswith("prop_") for s in slugs)

    # 2. Hyphen, underscore, and space variants normalize identically for matching and grouping.
    sep_manifest = Manifest(
        title="Separator Equivalence Test",
        duration=12.0,
        fps=24,
        visual_bible=VisualBible(
            props=[
                PropDesign(
                    id="pocket_watch",
                    name="Pocket Watch",
                    description="Brass watch",
                    plate="assets/props/pw.png",
                )
            ]
        ),
        shots=[
            _make_shot(1, section="Intro", focal_objects=["pocket-watch", "two-headed-axe"]),
            _make_shot(2, section="Verse 1", focal_objects=["pocket watch", "two headed axe"]),
            _make_shot(3, section="Chorus", focal_objects=["pocket_watch", "two_headed_axe"]),
        ],
    )
    sep_nouns = {f.noun for f in lint_reference_coverage(sep_manifest)}
    assert "pocket watch" not in sep_nouns
    assert "pocket-watch" not in sep_nouns
    assert "two headed axe" in sep_nouns

    # 3. Raw dict manifests with C0/C1 control chars and ANSI escapes are sanitized everywhere.
    evil_raw = {
        "characters": {"bad\x1b[31m\nchar": {"name": "Lead\nName\x9b31m"}},
        "visual_bible": {
            "settings": [{"name": "Alley\n; rm -rf /"}],
            "props": [{"id": "bad\x1b[31m\nprop", "name": "Bad\nProp"}],
        },
        "shots": [
            {
                "id": f"s00{i}",
                "section": f"Sec {i}",
                "setting": "Harbor\nPier\x9b31m" if i > 0 else "Alley\n; rm -rf /",
                "characters": ["bad\x1b[31m\nchar"],
                "props": ["bad\x1b[31m\nprop"],
            }
            for i in range(4)
        ],
    }
    evil_findings = lint_reference_coverage(evil_raw)
    assert len(evil_findings) >= 3
    for f in evil_findings:
        for text in (f.noun, f.suggested_command):
            assert not any(unicodedata.category(ch) in ("Cc", "Cf") for ch in text)
            assert "\x1b" not in text and "\x9b" not in text and "31m" not in text

    # 4. RawPromptOverride(still=..., bypass_structured_render=True) guards stale focal_objects.
    raw_ov_manifest = Manifest(
        title="Raw Override Guard",
        duration=12.0,
        fps=24,
        shots=[
            _make_shot(
                i + 1,
                section=sec,
                still_prompt="Singer holds a glass hourglass.",
                focal_objects=["glass hourglass"],
            ).model_copy(
                update={
                    "raw_override": RawPromptOverride(
                        still="Empty snowy meadow at dawn.",
                        bypass_structured_render=True,
                    )
                }
            )
            for i, sec in enumerate(["Verse 1", "Chorus", "Bridge"])
        ],
    )
    assert lint_reference_coverage(raw_ov_manifest) == []


def test_pass1_review_planner_excluded_props_and_rule_based_fallback_clear_focal_objects() -> None:
    bible = VisualBible(
        style="noir",
        settings=[SetDesign(name="Stage", description="Dark stage.")],
        props=[PropDesign(id="brass_lantern", name="Brass Lantern", description="Warm lantern.")],
    )
    # 1. Excluded/destroyed prop in still_scene is pruned from BOTH shot.props and focal_objects.
    shot = _make_shot(1, section="Verse 1", setting="Stage")
    creative = planner.ShotCreative.model_validate(
        {
            "id": "s001",
            "type": "performance",
            "framing": "medium",
            "setting": "Stage",
            "still_scene": "Singer stands at an empty table with no brass lantern anywhere.",
            "motion_action": "Stands calmly.",
            "props": ["brass_lantern"],
            "focal_objects": ["brass lantern", "vintage radio"],
        }
    )
    planner._apply_creative(
        shot,
        creative,
        bible,
        lipsync_widest=Framing.MEDIUM_CLOSE,
        characters={"lead": Character(name="Singer", appearance="vocalist")},
    )
    assert shot.props == []
    assert shot.spec is not None
    assert shot.spec.focal_objects == ["vintage radio"]

    # 2. _apply_rule_based_with_set on LIPSYNC/PERFORMANCE clears stale focal_objects/prop_focus.
    for stype in (ShotType.LIPSYNC, ShotType.PERFORMANCE):
        fallback_shot = _make_shot(
            2,
            section="Chorus",
            setting="Stage",
            props=["brass_lantern"],
            prop_focus=["brass_lantern"],
            focal_objects=["stale_lantern"],
        )
        fallback_shot.type = stype
        planner._apply_rule_based_with_set(fallback_shot, bible, "Stage")
        assert fallback_shot.props == []
        assert fallback_shot.spec is not None
        assert fallback_shot.spec.prop_focus == []
        assert fallback_shot.spec.focal_objects == []
