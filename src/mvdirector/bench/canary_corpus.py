# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Balanced multi-genre canary corpus and Suno brief generator for prompt evals.

Provides 15 generalized, song-agnostic canary tracks across diverse genres,
vocal mixes, cast sizes, lighting polarities, and visual styles (10 tuning +
5 held-out), explicitly retaining 3 gothic/baroque/dark-opera tracks (2 tuning,
1 held-out) so de-biasing never silently regresses gothic aesthetics.

Also supports parsing external multi-song lyrics sheets for offline evaluation
without committing third-party lyrics into the repository.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mvdirector.models import (
    AudioSlice,
    CameraAnglePreset,
    CameraMove,
    Character,
    ContinuityMode,
    FaceVisibilityMode,
    Framing,
    IdentityAnchorMode,
    Manifest,
    MixChapter,
    MouthStateMode,
    ProjectMode,
    PropDesign,
    SectionBeat,
    SetDesign,
    Shot,
    ShotSpec,
    ShotType,
    SongInterpretation,
    VisualBible,
    WardrobeState,
)

CorpusSplit = Literal["tuning", "held_out"]
VocalMix = Literal["solo", "duet", "group", "instrumental"]


@dataclass(frozen=True)
class CanaryTrackSpec:
    """Metadata and creative template for one canary evaluation track."""

    track_id: str
    title: str
    genre_bucket: str
    split: CorpusSplit
    bpm: int
    vocal_mix: VocalMix
    cast_size: int
    is_gothic: bool
    is_stylized: bool
    style_desc: str
    palette: str
    lighting: str
    dominant_hues: tuple[str, ...]
    exterior_set_name: str
    exterior_set_desc: str
    interior_set_name: str
    interior_set_desc: str
    prop_name: str
    prop_desc: str
    character_appearance: str
    wardrobe_desc: str
    mood: str
    suno_brief_idea: str


CANARY_TRACKS: tuple[CanaryTrackSpec, ...] = (
    # --- Tuning split (10 tracks, including 2 gothic/baroque) ---
    CanaryTrackSpec(
        track_id="canary_01_sunlit_pop",
        title="Daylight Arcade",
        genre_bucket="pop",
        split="tuning",
        bpm=124,
        vocal_mix="solo",
        cast_size=1,
        is_gothic=False,
        is_stylized=False,
        style_desc="crisp sunlit 35mm live-action summer pop cinema, vivid color science",
        palette="coral pink, sky cyan, warm cream, lemon yellow",
        lighting="bright midday outdoor sunlight with clean natural bounce",
        dominant_hues=("coral", "cyan", "cream"),
        exterior_set_name="Boardwalk Pier",
        exterior_set_desc=(
            "Sunlit coastal wooden boardwalk pier overlooking open ocean under blue sky"
        ),
        interior_set_name="Retro Diner",
        interior_set_desc="Bright pastel booth diner with large sunlit glass windows",
        prop_name="Vintage Cassette Walkman",
        prop_desc="yellow portable cassette player with foam headphones",
        character_appearance="energetic young woman in her mid-20s with wavy chestnut hair",
        wardrobe_desc="cropped white denim jacket over a coral knit tank and light-wash jeans",
        mood="euphoric upbeat",
        suno_brief_idea=(
            "Upbeat 124 BPM summer synth-pop anthem with bright handclaps and female lead vocal"
        ),
    ),
    CanaryTrackSpec(
        track_id="canary_02_hiphop_urban",
        title="Concrete Telemetry",
        genre_bucket="hip_hop",
        split="tuning",
        bpm=94,
        vocal_mix="solo",
        cast_size=1,
        is_gothic=False,
        is_stylized=False,
        style_desc=(
            "gritty anamorphic 35mm urban cinema, high-contrast natural sodium and overcast light"
        ),
        palette="slate concrete, burnt amber, deep charcoal, crisp white",
        lighting="overcast concrete daylight transitioning to amber dusk streetlamps",
        dominant_hues=("slate", "amber", "charcoal"),
        exterior_set_name="Rooftop Parking Deck",
        exterior_set_desc=(
            "Concrete multi-story rooftop parking deck overlooking downtown skyline at dusk"
        ),
        interior_set_name="Subway Car",
        interior_set_desc=(
            "Stainless steel commuter train interior with cool overhead fluorescent tubes"
        ),
        prop_name="Chrome Studio Microphone",
        prop_desc="heavy brushed-steel dynamic handheld microphone with braided cable",
        character_appearance="focused man in his late 20s with short braided hair and clean fade",
        wardrobe_desc=(
            "oversized olive utility bomber jacket over heavyweight white tee and cargo pants"
        ),
        mood="confident rhythmic",
        suno_brief_idea=(
            "94 BPM boom-bap hip-hop track with "
            "punchy kick, vinyl crackle, and assertive male rap vocal"
        ),
    ),
    CanaryTrackSpec(
        track_id="canary_03_indie_rock",
        title="Amplifier Static",
        genre_bucket="rock",
        split="tuning",
        bpm=136,
        vocal_mix="group",
        cast_size=3,
        is_gothic=False,
        is_stylized=False,
        style_desc="raw 16mm film grain live-action indie rock documentary texture",
        palette="faded ochre, denim indigo, warm tungsten, muted sage",
        lighting="practical rehearsal-garage skylight and warm work lamps",
        dominant_hues=("ochre", "indigo", "sage"),
        exterior_set_name="Empty Quarry Road",
        exterior_set_desc=(
            "Dusty gravel access road curving through sunlit dry hills under open sky"
        ),
        interior_set_name="Garage Rehearsal Space",
        interior_set_desc=(
            "Cluttered suburban garage lined with guitar amplifiers and acoustic foam"
        ),
        prop_name="Sunburst Electric Guitar",
        prop_desc="scuffed two-tone sunburst solid-body electric guitar on a woven strap",
        character_appearance="wiry lead guitarist in her mid-20s with choppy dark hair",
        wardrobe_desc="faded charcoal band tee, open plaid flannel shirt, worn black jeans",
        mood="driving raw energetic",
        suno_brief_idea=(
            "136 BPM driving garage indie rock with jangly guitars, live drums, and group chorus"
        ),
    ),
    CanaryTrackSpec(
        track_id="canary_04_country_americana",
        title="Gravel Milepost",
        genre_bucket="country_folk",
        split="tuning",
        bpm=88,
        vocal_mix="solo",
        cast_size=1,
        is_gothic=False,
        is_stylized=False,
        style_desc=(
            "warm golden-hour Americana live-action cinematography on vintage spherical lenses"
        ),
        palette="wheat gold, rust clay, faded denim, sky ochre",
        lighting="low golden-hour prairie sunlight with soft long shadows",
        dominant_hues=("wheat", "rust", "denim"),
        exterior_set_name="Prairie Highway Overlook",
        exterior_set_desc=(
            "Open two-lane gravel road beside weathered wooden fence posts and tall golden grass"
        ),
        interior_set_name="Timber Barn Porch",
        interior_set_desc="Sun-bleached cedar porch looking out over rolling open pasture",
        prop_name="Acoustic Dreadnought Guitar",
        prop_desc="satin-finish spruce acoustic guitar with tortoiseshell pickguard",
        character_appearance="weathered singer-songwriter in his early 30s with short beard",
        wardrobe_desc="worn tan suede chore jacket, chambray shirt, dark indigo jeans",
        mood="reflective warm",
        suno_brief_idea=(
            "88 BPM acoustic Americana ballad with "
            "fingerpicked guitar, pedal steel, and warm baritone vocal"
        ),
    ),
    CanaryTrackSpec(
        track_id="canary_05_latin_groove",
        title="Plaza Caliente",
        genre_bucket="latin",
        split="tuning",
        bpm=112,
        vocal_mix="duet",
        cast_size=2,
        is_gothic=False,
        is_stylized=False,
        style_desc="vibrant handheld live-action tropical street cinema with rich saturated color",
        palette="terracotta orange, turquoise stucco, warm marigold, deep cobalt",
        lighting="warm late-afternoon coastal sunlight and festive string bulbs at twilight",
        dominant_hues=("terracotta", "turquoise", "marigold"),
        exterior_set_name="Cobblestone Plaza",
        exterior_set_desc=(
            "Sun-drenched terracotta courtyard plaza with painted stucco arches and palm shadows"
        ),
        interior_set_name="Corner Dance Hall",
        interior_set_desc="Open-shutter neighborhood dance studio with glossy hardwood floors",
        prop_name="Brass Trumpet",
        prop_desc="polished golden-brass jazz trumpet catching warm sunlight",
        character_appearance="charismatic woman in her mid-20s with dark curly hair pinned back",
        wardrobe_desc="flowing saffron wrap blouse, crisp white linen trousers, gold hoop earrings",
        mood="joyful kinetic",
        suno_brief_idea=(
            "112 BPM bilingual Latin pop-reggaeton "
            "duet with brass stabs, percussion groove, and sunlit hooks"
        ),
    ),
    CanaryTrackSpec(
        track_id="canary_06_edm_cyber",
        title="Pulse Horizon",
        genre_bucket="electronic",
        split="tuning",
        bpm=134,
        vocal_mix="solo",
        cast_size=1,
        is_gothic=False,
        is_stylized=False,
        style_desc="sleek contemporary electronic concert and urban-night live-action cinema",
        palette="electric cyan, cobalt blue, crisp silver, magenta edge light",
        lighting="crisp architectural LED bars and cool urban blue-hour skylight",
        dominant_hues=("cyan", "cobalt", "silver"),
        exterior_set_name="Glass Skybridge",
        exterior_set_desc=(
            "Elevated steel-and-glass pedestrian skybridge spanning modern downtown avenue at dusk"
        ),
        interior_set_name="Modular Synth Studio",
        interior_set_desc=(
            "Minimalist concrete soundstage lined with vertical white LED light columns"
        ),
        prop_name="Compact Patch Synthesizer",
        prop_desc="brushed-aluminum desktop synthesizer with glowing white LED rotary knobs",
        character_appearance="poised electronic vocalist in her mid-20s with sleek platinum bob",
        wardrobe_desc="structured silver technical windbreaker over matte black turtleneck",
        mood="euphoric kinetic",
        suno_brief_idea=(
            "134 BPM melodic progressive house "
            "and vocal trance with rolling bassline and soaring chorus"
        ),
    ),
    CanaryTrackSpec(
        track_id="canary_07_rnb_soul",
        title="Velvet Hour",
        genre_bucket="rnb_soul",
        split="tuning",
        bpm=78,
        vocal_mix="solo",
        cast_size=1,
        is_gothic=False,
        is_stylized=False,
        style_desc="intimate soft-focus 35mm neo-soul portraiture with warm practical tungsten",
        palette="warm honey, espresso brown, sage velvet, champagne gold",
        lighting="soft window key light paired with warm table-lamp practical glow",
        dominant_hues=("honey", "espresso", "champagne"),
        exterior_set_name="Rain-Washed Terrace",
        exterior_set_desc=(
            "Quiet apartment balcony overlooking soft twilight city lights after light rain"
        ),
        interior_set_name="Vinyl Listening Lounge",
        interior_set_desc=(
            "Wood-paneled listening room with record shelves and warm mid-century sofa"
        ),
        prop_name="Turntable Tonearm",
        prop_desc="walnut plinth vinyl record player spinning a glossy black LP",
        character_appearance="expressive soul vocalist in her late 20s with sculpted locs",
        wardrobe_desc="draped champagne silk shirt with dark espresso tailored trousers",
        mood="intimate tender",
        suno_brief_idea=(
            "78 BPM neo-soul R&B slow jam with "
            "Rhodes electric piano, warm bass, and intimate alto vocal"
        ),
    ),
    CanaryTrackSpec(
        track_id="canary_08_animated_stylized",
        title="Paper Comet",
        genre_bucket="stylized_animation",
        split="tuning",
        bpm=128,
        vocal_mix="solo",
        cast_size=1,
        is_gothic=False,
        is_stylized=True,
        style_desc=(
            "hand-painted stylized 2D cel animation with expressive brush lines and clean shadows"
        ),
        palette="cerulean blue, vermilion red, parchment ivory, soft violet",
        lighting="stylized painterly daylight with crisp graphic rim highlights",
        dominant_hues=("cerulean", "vermilion", "ivory"),
        exterior_set_name="Cloud Observatory Deck",
        exterior_set_desc=(
            "Open stone hilltop observatory platform surrounded by billowing sunlit clouds"
        ),
        interior_set_name="Draftsman Loft",
        interior_set_desc=(
            "Sun-filled wooden attic workshop filled with pinned star charts and sketchbooks"
        ),
        prop_name="Brass Telescope",
        prop_desc="stylized folding brass pocket telescope with painted star engravings",
        character_appearance=(
            "stylized animated young traveler with tousled ink-blue hair and bright eyes"
        ),
        wardrobe_desc="vermilion scarf over an ivory canvas aviator jacket and brown boots",
        mood="whimsical adventurous",
        suno_brief_idea=(
            "128 BPM uplifting orchestral electro-pop "
            "with sparkling arpeggios and bright vocal melody"
        ),
    ),
    CanaryTrackSpec(
        track_id="canary_09_gothic_waltz",
        title="Velvet Pendulum",
        genre_bucket="gothic",
        split="tuning",
        bpm=96,
        vocal_mix="solo",
        cast_size=1,
        is_gothic=True,
        is_stylized=False,
        style_desc=(
            "atmospheric gothic chamber live-action "
            "cinema, rich 35mm shadows and crisp silver highlights"
        ),
        palette="obsidian black, tarnished brass, oxblood crimson, pale moonlight",
        lighting=(
            "dramatic moonlit window shafts inside stone architecture with candlelit warmth indoors"
        ),
        dominant_hues=("obsidian", "brass", "crimson"),
        exterior_set_name="Misty Stone Courtyard",
        exterior_set_desc=(
            "Moonlit cobblestone abbey courtyard "
            "bordered by wrought-iron gates under open night sky"
        ),
        interior_set_name="Candlelit Conservatory",
        interior_set_desc=(
            "Vaulted dark-wood conservatory with tall arched windows and beeswax tapers"
        ),
        prop_name="Antique Pocket Watch",
        prop_desc="engraved tarnished-brass pocket watch on a fine link chain",
        character_appearance="composed pale soprano in her late 20s with jet-black updo",
        wardrobe_desc="structured oxblood velvet high-collar coat with black lace cuffs",
        mood="brooding dramatic",
        suno_brief_idea=(
            "96 BPM dark baroque gothic waltz in 3/4 "
            "time with harpsichord, cello, and dramatic soprano vocal"
        ),
    ),
    CanaryTrackSpec(
        track_id="canary_10_gothic_industrial",
        title="Iron Cloister",
        genre_bucket="gothic",
        split="tuning",
        bpm=108,
        vocal_mix="solo",
        cast_size=1,
        is_gothic=True,
        is_stylized=False,
        style_desc=(
            "high-contrast monochrome-accented gothic industrial cinema with crisp silver rim light"
        ),
        palette="charcoal iron, slate blue, parchment bone, muted ember",
        lighting="cold overcast skylight outdoors and dramatic side-keyed chiaroscuro indoors",
        dominant_hues=("charcoal", "slate", "bone"),
        exterior_set_name="Overcast Viaduct",
        exterior_set_desc=(
            "Towering weathered stone viaduct arches stretching across fog-wrapped valley outdoors"
        ),
        interior_set_name="Clockwork Bell Tower",
        interior_set_desc="Cavernous stone belfry with giant iron gears and tall slit windows",
        prop_name="Iron Key Ring",
        prop_desc="heavy forged-iron ring holding three antique skeleton keys",
        character_appearance=(
            "intense baritone in his early 30s with sharp cheekbones and windswept dark hair"
        ),
        wardrobe_desc="long charcoal wool trench coat over dark slate knit sweater",
        mood="tense haunted",
        suno_brief_idea=(
            "108 BPM baroque industrial minimalism "
            "with sharp string stabs, dark percussion, and brooding vocal"
        ),
    ),
    # --- Held-out split (5 tracks, including 1 gothic opera track) ---
    CanaryTrackSpec(
        track_id="canary_11_heldout_kpop_group",
        title="Prism Choreography",
        genre_bucket="pop",
        split="held_out",
        bpm=126,
        vocal_mix="group",
        cast_size=4,
        is_gothic=False,
        is_stylized=False,
        style_desc=(
            "glossy precision studio-lit pop performance cinema with crisp geometric framing"
        ),
        palette="crisp white, cobalt blue, electric coral, mirror chrome",
        lighting="bright architectural softboxes and clean white cyclorama daylight",
        dominant_hues=("white", "cobalt", "coral"),
        exterior_set_name="Sunlit Museum Courtyard",
        exterior_set_desc=(
            "Minimalist white limestone museum "
            "courtyard with shallow reflecting pool under open sky"
        ),
        interior_set_name="White Cyclorama Stage",
        interior_set_desc="Seamless crisp white studio soundstage with geometric cobalt plinths",
        prop_name="Glass Prism Cube",
        prop_desc="palm-sized optical glass prism refracting clean rainbow light",
        character_appearance="sharp pop dancer-vocalist in her early 20s with sleek black hair",
        wardrobe_desc=(
            "tailored crisp white cropped blazer, cobalt pleated skirt, white leather boots"
        ),
        mood="high-energy crisp",
        suno_brief_idea=(
            "126 BPM high-energy girl-group dance "
            "pop with tight 808 bass, group chants, and crisp synth hook"
        ),
    ),
    CanaryTrackSpec(
        track_id="canary_12_heldout_jazz_nudisco",
        title="Midnight Brass",
        genre_bucket="jazz_funk",
        split="held_out",
        bpm=118,
        vocal_mix="duet",
        cast_size=2,
        is_gothic=False,
        is_stylized=False,
        style_desc="sleek 1970s French nu-disco 35mm cinema with warm halation and smooth tracking",
        palette="emerald green, brushed gold, warm ivory, midnight navy",
        lighting="warm golden ballroom practicals and crisp blue twilight exterior light",
        dominant_hues=("emerald", "gold", "navy"),
        exterior_set_name="Riverfront Promenade",
        exterior_set_desc=(
            "Tree-lined stone riverfront walkway overlooking illuminated bridges at twilight"
        ),
        interior_set_name="Velvet Jazz Club",
        interior_set_desc=(
            "Intimate curved-booth jazz lounge with brass rail accents and polished stage floor"
        ),
        prop_name="Vintage Ribbon Microphone",
        prop_desc="chrome broadcast ribbon microphone on a weighted brass floor stand",
        character_appearance="chic singer in her late 20s with glossy dark waves",
        wardrobe_desc="emerald satin jumpsuit with tailored gold buckle belt",
        mood="suave groovy",
        suno_brief_idea=(
            "118 BPM French nu-disco and jazz-funk "
            "duet with slap bass, filtered synths, and warm brass"
        ),
    ),
    CanaryTrackSpec(
        track_id="canary_13_heldout_afrobeats",
        title="Golden Rhythm",
        genre_bucket="afrobeats",
        split="held_out",
        bpm=116,
        vocal_mix="group",
        cast_size=3,
        is_gothic=False,
        is_stylized=False,
        style_desc=(
            "sun-drenched kinetic live-action music video cinema with rich natural skin tones"
        ),
        palette="ochre gold, forest green, sunlit sand, vibrant crimson",
        lighting="rich late-afternoon tropical sunlight with glowing rim light",
        dominant_hues=("ochre", "green", "crimson"),
        exterior_set_name="Hilltop Market Terrace",
        exterior_set_desc=(
            "Sunlit open-air sandstone terrace lined with woven canopies overlooking coastal hills"
        ),
        interior_set_name="Courtyard Percussion Room",
        interior_set_desc="Breezy whitewashed studio opening directly onto sunlit palm trees",
        prop_name="Carved Hand Drum",
        prop_desc="hand-carved wooden goblet drum with woven rope tuning cords",
        character_appearance="radiant vocalist in her mid-20s with intricate braided crown",
        wardrobe_desc="bold geometric ochre-and-green patterned jacket over crisp white tank",
        mood="celebratory vibrant",
        suno_brief_idea=(
            "116 BPM afrobeats dance-pop with talking "
            "drums, warm guitar plucks, and joyful vocal harmonies"
        ),
    ),
    CanaryTrackSpec(
        track_id="canary_14_heldout_instrumental",
        title="Glacier Drift",
        genre_bucket="instrumental",
        split="held_out",
        bpm=82,
        vocal_mix="instrumental",
        cast_size=1,
        is_gothic=False,
        is_stylized=False,
        style_desc="expansive 65mm large-format landscape cinema, crisp atmospheric clarity",
        palette="glacier ice, slate basalt, pale silver, arctic teal",
        lighting="diffused high-latitude overcast sky with crisp specular ice highlights",
        dominant_hues=("ice", "basalt", "teal"),
        exterior_set_name="Basalt Shoreline",
        exterior_set_desc=(
            "Wide black volcanic pebble beach facing drifting pale icebergs under open arctic sky"
        ),
        interior_set_name="Timber Weather Station",
        interior_set_desc="Minimalist cedar outpost room with panoramic frost-rimmed glass wall",
        prop_name="Brass Field Compass",
        prop_desc="precision brushed-brass maritime compass resting on dark stone",
        character_appearance="solitary field researcher in his mid-30s with wind-reddened cheeks",
        wardrobe_desc="insulated slate-teal parka with matte black utility pack",
        mood="serene contemplative",
        suno_brief_idea=(
            "82 BPM cinematic ambient orchestral instrumental "
            "with solo cello, piano harmonics, and ocean swell"
        ),
    ),
    CanaryTrackSpec(
        track_id="canary_15_heldout_gothic_opera",
        title="Shattered Aria",
        genre_bucket="gothic",
        split="held_out",
        bpm=132,
        vocal_mix="duet",
        cast_size=2,
        is_gothic=True,
        is_stylized=False,
        style_desc=(
            "theatrical classical gothic opera film photography with dramatic sculptural light"
        ),
        palette="deep midnight indigo, burnished silver, burgundy velvet, ivory stone",
        lighting=(
            "crisp cold moonlight across exterior "
            "stonework and dramatic stage-spot chiaroscuro indoors"
        ),
        dominant_hues=("indigo", "silver", "burgundy"),
        exterior_set_name="Moonlit Opera Steps",
        exterior_set_desc=(
            "Grand marble exterior steps and colonnade beneath a clear starlit night sky"
        ),
        interior_set_name="Gilded Opera Balcony",
        interior_set_desc="Ornate dark velvet opera house box illuminated by low warm footlights",
        prop_name="Silver Opera Glasses",
        prop_desc="compact mother-of-pearl and silver folding opera glasses",
        character_appearance=(
            "commanding dramatic soprano in her early 30s with sculpted dark curls"
        ),
        wardrobe_desc="structured burgundy silk opera gown with silver embroidered bodice",
        mood="fierce operatic",
        suno_brief_idea=(
            "132 BPM dramatic gothic classical opera duet for soprano and tenor with rapid strings"
        ),
    ),
)


def build_canary_manifest(
    spec: CanaryTrackSpec,
    *,
    include_typed_fields: bool = False,
) -> Manifest:
    """Build a deterministic 6-shot manifest spanning exterior/interior, lipsync/perf/broll."""
    lead = Character(
        name="Lead",
        appearance=spec.character_appearance,
        age="late 20s",
        invariants="distinctive natural features and consistent hairstyle",
        wardrobe=[WardrobeState(id="base", description=spec.wardrobe_desc)],
    )
    characters: dict[str, Character] = {"lead": lead}
    if spec.cast_size >= 2:
        characters["partner"] = Character(
            name="Partner",
            appearance="expressive co-performer in their late 20s with warm stage presence",
            age="late 20s",
            invariants="consistent silhouette and facial features",
            wardrobe=[
                WardrobeState(id="base", description="tailored dark neutral performance outfit")
            ],
        )

    ext_kwargs: dict[str, object] = {
        "name": spec.exterior_set_name,
        "sections": ["intro", "chorus", "outro"],
        "description": spec.exterior_set_desc,
        "set_dressing": ["authentic environmental textures", "clean foreground depth"],
        "movement": "natural wind and ambient atmospheric motion",
    }
    int_kwargs: dict[str, object] = {
        "name": spec.interior_set_name,
        "sections": ["verse", "bridge"],
        "description": spec.interior_set_desc,
        "set_dressing": ["grounded practical furniture", "clean architectural lines"],
        "movement": "subtle ambient light shift",
    }
    if include_typed_fields and "is_exterior" in SetDesign.model_fields:
        ext_kwargs["is_exterior"] = True
        ext_kwargs["lighting"] = (
            "cool crisp night moonlight across open sky"
            if spec.is_gothic
            else "bright natural open-sky daylight"
        )
        int_kwargs["is_exterior"] = False
        int_kwargs["lighting"] = spec.lighting

    bible_kwargs: dict[str, object] = {
        "interpretation": SongInterpretation(
            meaning=f"Visual journey through {spec.mood} energy in {spec.genre_bucket}.",
            tone=spec.mood,
            music_feel=f"{spec.bpm} BPM {spec.genre_bucket}",
            visual_motifs=[spec.prop_name],
            literal_traps=["avoid cliché visual puns"],
            section_beats=[
                SectionBeat(
                    section="intro",
                    emotion="anticipation",
                    story_function="establish world",
                    visual_beat=f"Wide look at {spec.exterior_set_name}",
                ),
                SectionBeat(
                    section="verse",
                    emotion="intimate focus",
                    story_function="build tension",
                    visual_beat=f"Grounded performance inside {spec.interior_set_name}",
                ),
                SectionBeat(
                    section="chorus",
                    emotion="release",
                    story_function="kinetic peak",
                    visual_beat=f"Dynamic visual peak at {spec.exterior_set_name}",
                ),
            ],
        ),
        "concept": (
            f"A {spec.mood} visual arc moving between "
            f"{spec.exterior_set_name} and {spec.interior_set_name}."
        ),
        "style": spec.style_desc,
        "palette": spec.palette,
        "lighting": spec.lighting,
        "dominant_hues": list(spec.dominant_hues),
        "camera_physics": "natural cinema lens geometry with motivated camera movement",
        "negative_prompt": "blurry, watermark, distorted hands, extra fingers, text overlay",
        "settings": [SetDesign(**ext_kwargs), SetDesign(**int_kwargs)],  # type: ignore[arg-type]
        "props": [
            PropDesign(
                id="hero_prop",
                name=spec.prop_name,
                description=spec.prop_desc,
                sections=["verse", "bridge"],
            )
        ],
        "rules": ["Maintain consistent wardrobe and natural anatomy across cuts."],
        "exclusions": ["watermarks", "split-screen borders"],
    }
    if include_typed_fields and "is_realistic_style" in VisualBible.model_fields:
        bible_kwargs["is_realistic_style"] = not spec.is_stylized

    bible = VisualBible(**bible_kwargs)  # type: ignore[arg-type]

    def _slice(start: float, end: float) -> AudioSlice:
        return AudioSlice(path="audio/song.wav", start=start, end=end, head_handle=0.0)

    is_vocal = spec.vocal_mix != "instrumental"
    duet_chars = ["lead", "partner"] if spec.cast_size >= 2 else ["lead"]

    shots: list[Shot] = [
        Shot(
            id="s01",
            index=0,
            start=0.0,
            end=4.0,
            type=ShotType.BROLL,
            framing=Framing.WIDE,
            section="intro",
            setting=spec.exterior_set_name,
            intensity=0.35,
            still_prompt=f"Establishing look across {spec.exterior_set_desc.lower()}.",
            motion_prompt="Slow steady forward glide across the open environment.",
            continuity=ContinuityMode.CUT,
            audio_slice=_slice(0.0, 4.0),
            num_frames=96,
        ),
        Shot(
            id="s02",
            index=1,
            start=4.0,
            end=8.0,
            type=ShotType.LIPSYNC if is_vocal else ShotType.PERFORMANCE,
            framing=Framing.MEDIUM_CLOSE,
            section="verse",
            setting=spec.interior_set_name,
            character="lead",
            characters=["lead"],
            singers=["lead"] if is_vocal else [],
            wardrobe="base",
            lyrics="Hold the steady pulse as the room begins to turn" if is_vocal else "",
            intensity=0.5,
            still_prompt=(
                f"Lead stands inside {spec.interior_set_name}, "
                "gaze forward with composed expression."
            ),
            motion_prompt=(
                "Lead delivers the verse directly to lens with subtle head nods "
                "and natural breathing."
                if is_vocal
                else "Lead turns slowly toward the window with calm measured posture."
            ),
            continuity=ContinuityMode.CUT,
            audio_slice=_slice(4.0, 8.0),
            num_frames=96,
        ),
        Shot(
            id="s03",
            index=2,
            start=8.0,
            end=11.5,
            type=ShotType.BROLL,
            framing=Framing.CLOSE_UP,
            section="verse",
            setting=spec.interior_set_name,
            props=["hero_prop"],
            intensity=0.45,
            still_prompt=(
                f"Detail study of the {spec.prop_name} resting cleanly on a textured surface."
            ),
            motion_prompt="Gentle subtle camera drift past the surface detail.",
            continuity=ContinuityMode.CUT,
            audio_slice=_slice(8.0, 11.5),
            num_frames=84,
        ),
        Shot(
            id="s04",
            index=3,
            start=11.5,
            end=16.0,
            type=ShotType.LIPSYNC if is_vocal else ShotType.PERFORMANCE,
            framing=Framing.CLOSE_UP,
            section="chorus",
            setting=spec.exterior_set_name,
            character="lead",
            characters=duet_chars,
            singers=duet_chars if is_vocal else [],
            wardrobe="base",
            lyrics="Step into the open air and let the rhythm carry us" if is_vocal else "",
            intensity=0.88,
            still_prompt=(
                f"Lead performs in {spec.exterior_set_name} facing camera with intense conviction."
            ),
            motion_prompt=(
                "Energetic vocal delivery with expressive shoulders and steady camera push-in."
                if is_vocal
                else "Sweeping confident movement across the frame with motivated push-in."
            ),
            continuity=ContinuityMode.CUT,
            audio_slice=_slice(11.5, 16.0),
            num_frames=108,
        ),
        Shot(
            id="s05",
            index=4,
            start=16.0,
            end=20.0,
            type=ShotType.PERFORMANCE,
            framing=Framing.WIDE,
            section="chorus",
            setting=spec.exterior_set_name,
            character="lead",
            characters=duet_chars,
            wardrobe="base",
            intensity=0.92,
            still_prompt=(
                f"Lead moves dynamically across {spec.exterior_set_name} "
                "framed against open architecture."
            ),
            motion_prompt=(
                "Fluid lateral tracking move keeping the performer centered through space."
            ),
            continuity=ContinuityMode.CUT,
            audio_slice=_slice(16.0, 20.0),
            num_frames=96,
        ),
        Shot(
            id="s06",
            index=5,
            start=20.0,
            end=24.0,
            type=ShotType.PERFORMANCE,
            framing=Framing.MEDIUM,
            section="outro",
            setting=spec.exterior_set_name,
            character="lead",
            characters=["lead"],
            wardrobe="base",
            intensity=0.3,
            still_prompt=(
                f"Lead pauses in silhouette near the edge of {spec.exterior_set_name}, looking out."
            ),
            motion_prompt="Slow gentle pull-back as ambient wind stirs clothing and hair.",
            continuity=ContinuityMode.CUT,
            audio_slice=_slice(20.0, 24.0),
            num_frames=96,
        ),
    ]

    return Manifest(
        title=spec.title,
        duration=24.0,
        fps=24,
        character=lead,
        characters=characters,
        visual_bible=bible,
        shots=shots,
    )


def build_canary_corpus(
    *,
    split: CorpusSplit | None = None,
    include_typed_fields: bool = False,
) -> list[tuple[CanaryTrackSpec, Manifest]]:
    """Return ``(spec, manifest)`` pairs for all or one split of the 15-song canary corpus."""
    selected = [t for t in CANARY_TRACKS if split is None or t.split == split]
    return [
        (spec, build_canary_manifest(spec, include_typed_fields=include_typed_fields))
        for spec in selected
    ]


def build_compiler_regression_corpus() -> list[tuple[CanaryTrackSpec, Manifest]]:
    """Return anonymized synthetic regression tracks covering key compiler failure classes.

    Exercises somber vocal lip-sync, B-roll prop cutaways, overlong hands-detail inserts,
    stale bound-prop conflicts, rear-view crowd staging, secondary/flashback wardrobes,
    stationary lip-sync profiles, verbose duet budgets, and Mix Mode chapters.
    """

    def _slice(start: float, end: float) -> AudioSlice:
        return AudioSlice(path="audio/song.wav", start=start, end=end, head_handle=0.0)

    def _stub_spec(
        track_id: str,
        title: str,
        genre_bucket: str,
        *,
        bpm: int = 96,
        vocal_mix: VocalMix = "solo",
        cast_size: int = 1,
        mood: str = "solemn reflective",
    ) -> CanaryTrackSpec:
        return CanaryTrackSpec(
            track_id=track_id,
            title=title,
            genre_bucket=genre_bucket,
            split="held_out",
            bpm=bpm,
            vocal_mix=vocal_mix,
            cast_size=cast_size,
            is_gothic=False,
            is_stylized=False,
            style_desc="naturalistic 35mm cinema, restrained tungsten and overcast contrast",
            palette="charcoal slate, muted ochre, overcast silver, deep navy",
            lighting="cool overcast daylight and low practical streetlamps",
            dominant_hues=("charcoal", "ochre", "silver"),
            exterior_set_name="Rainy Overpass",
            exterior_set_desc="Wet concrete pedestrian overpass above evening traffic",
            interior_set_name="Empty Studio Loft",
            interior_set_desc="Sparse concrete studio loft with tall north-facing windows",
            prop_name="Worn Leather Ledger",
            prop_desc="weathered dark brown leather-bound ledger with blank cream pages",
            character_appearance="composed adult vocalist in their late 20s with dark cropped hair",
            wardrobe_desc=(
                "matte charcoal wool overcoat over a dark knit sweater and black trousers"
            ),
            mood=mood,
            suno_brief_idea="Synthetic compiler regression fixture.",
        )

    # 1. Somber narrative: solemn lip-sync, overlong hands-detail, rear crowd, secondary wardrobe.
    reg1_spec = _stub_spec(
        "reg_01_somber_narrative",
        "Quiet Meridian",
        "indie_drama",
        bpm=84,
        cast_size=2,
        mood="somber grief",
    )
    lead1 = Character(
        name="Lead",
        appearance=reg1_spec.character_appearance,
        invariants="dark cropped hair and silver signet ring on left hand",
        wardrobe=[
            WardrobeState(id="base", description=reg1_spec.wardrobe_desc),
            WardrobeState(
                id="flashback",
                description="faded slate canvas jacket over a plain heather crewneck",
            ),
        ],
    )
    partner1 = Character(
        name="Partner",
        appearance="quiet companion in their late 20s with shoulder-length chestnut hair",
        invariants="shoulder-length chestnut hair",
        wardrobe=[
            WardrobeState(id="base", description="olive utility jacket over a cream knit top"),
            WardrobeState(id="flashback", description="muted navy cardigan over a white shirt"),
        ],
    )
    bible1 = VisualBible(
        interpretation=SongInterpretation(
            meaning="A restrained narrative arc of remembrance and solitude.",
            tone="somber melancholic grief",
            visual_motifs=["wet concrete", "passing crowds"],
            section_beats=[
                SectionBeat(
                    section="verse",
                    emotion="somber grief",
                    story_function="quiet confession",
                    visual_beat="Solitary vocal reflection inside the loft",
                ),
                SectionBeat(
                    section="bridge",
                    emotion="reflective distance",
                    story_function="memory beat",
                    visual_beat="Tactile detail and quiet street movement",
                ),
            ],
        ),
        concept="Restrained dramatic progression across interior loft and wet overpass.",
        style=reg1_spec.style_desc,
        palette=reg1_spec.palette,
        lighting=reg1_spec.lighting,
        dominant_hues=list(reg1_spec.dominant_hues),
        negative_prompt="blurry, watermark, distorted hands, extra fingers, text overlay",
        settings=[
            SetDesign(
                name=reg1_spec.interior_set_name,
                description=reg1_spec.interior_set_desc,
                is_exterior=False,
            ),
            SetDesign(
                name=reg1_spec.exterior_set_name,
                description=reg1_spec.exterior_set_desc,
                is_exterior=True,
            ),
        ],
        props=[
            PropDesign(
                id="ledger",
                name=reg1_spec.prop_name,
                description=reg1_spec.prop_desc,
                sections=["verse", "bridge"],
            )
        ],
        rules=["Maintain consistent wardrobe and restrained natural expression across cuts."],
        exclusions=["watermarks", "readable text"],
        is_realistic_style=True,
    )
    reg1_manifest = Manifest(
        title=reg1_spec.title,
        duration=22.0,
        fps=24,
        character=lead1,
        characters={"lead": lead1, "partner": partner1},
        visual_bible=bible1,
        shots=[
            Shot(
                id="r1_s01",
                index=0,
                start=0.0,
                end=4.0,
                type=ShotType.LIPSYNC,
                framing=Framing.CLOSE_UP,
                section="verse",
                setting=reg1_spec.interior_set_name,
                character="lead",
                characters=["lead"],
                singers=["lead"],
                wardrobe="base",
                props=["ledger"],
                lyrics="Every quiet room still holds the weight of yesterday",
                intensity=0.45,
                still_prompt="Lead stands near the north window looking steadily toward lens.",
                motion_prompt="Lead sings solemnly directly to lens with composed stillness.",
                spec=ShotSpec(
                    framing=Framing.CLOSE_UP,
                    camera_angle=CameraAnglePreset.EYE_LEVEL,
                    camera_move=CameraMove.STATIC,
                    face_visibility=FaceVisibilityMode.FRONTAL,
                    mouth_state=MouthStateMode.SINGING,
                    still_scene="Lead stands near the north window looking steadily toward lens.",
                    motion_action="Lead sings solemnly directly to lens with composed stillness.",
                ),
                audio_slice=_slice(0.0, 4.0),
                num_frames=96,
            ),
            Shot(
                id="r1_s02",
                index=1,
                start=4.0,
                end=9.7,
                type=ShotType.PERFORMANCE,
                framing=Framing.CLOSE_UP,
                section="bridge",
                setting=reg1_spec.interior_set_name,
                character="lead",
                characters=["lead"],
                wardrobe="base",
                props=["ledger"],
                intensity=0.35,
                still_prompt=(
                    "Hands resting on the weathered dark leather ledger on a wooden table."
                ),
                motion_prompt="Fingers slowly trace the stitched spine of the closed ledger.",
                spec=ShotSpec(
                    framing=Framing.CLOSE_UP,
                    camera_angle=CameraAnglePreset.HIGH_ANGLE,
                    camera_move=CameraMove.STATIC,
                    face_visibility=FaceVisibilityMode.HANDS_DETAIL,
                    mouth_state=MouthStateMode.NONE,
                    identity_anchor_mode=IdentityAnchorMode.NONE,
                    still_scene=(
                        "Hands resting on the weathered dark leather ledger on a wooden table."
                    ),
                    motion_action="Fingers slowly trace the stitched spine of the closed ledger.",
                    prop_focus=["ledger"],
                ),
                audio_slice=_slice(4.0, 9.7),
                num_frames=137,
            ),
            Shot(
                id="r1_s03",
                index=2,
                start=9.7,
                end=15.0,
                type=ShotType.PERFORMANCE,
                framing=Framing.WIDE,
                section="bridge",
                setting=reg1_spec.exterior_set_name,
                character="lead",
                characters=["lead"],
                wardrobe="base",
                intensity=0.5,
                still_prompt=(
                    "Rear view of Lead walking forward across the wet overpass as commuters "
                    "recede ahead in the mist."
                ),
                motion_prompt="Steady forward stride along the wet overpass rails.",
                spec=ShotSpec(
                    framing=Framing.WIDE,
                    camera_angle=CameraAnglePreset.EYE_LEVEL,
                    camera_move=CameraMove.TRACK_LATERAL,
                    face_visibility=FaceVisibilityMode.REAR,
                    mouth_state=MouthStateMode.NONE,
                    identity_anchor_mode=IdentityAnchorMode.NONE,
                    still_scene=(
                        "Lead walks forward across the wet overpass while distant commuters "
                        "walk away into the mist."
                    ),
                    motion_action="Steady forward stride along the wet overpass rails.",
                ),
                audio_slice=_slice(9.7, 15.0),
                num_frames=127,
            ),
            Shot(
                id="r1_s04",
                index=3,
                start=15.0,
                end=22.0,
                type=ShotType.PERFORMANCE,
                framing=Framing.MEDIUM,
                section="bridge",
                setting=reg1_spec.interior_set_name,
                character="lead",
                characters=["lead", "partner"],
                wardrobe="flashback",
                character_wardrobes={"lead": "flashback", "partner": "flashback"},
                intensity=0.4,
                still_prompt=(
                    "Lead and Partner stand quietly side by side facing the tall loft window."
                ),
                motion_prompt="Partner glances briefly toward Lead while rain slides down glass.",
                spec=ShotSpec(
                    framing=Framing.MEDIUM,
                    camera_angle=CameraAnglePreset.EYE_LEVEL,
                    camera_move=CameraMove.SLOW_PUSH_IN,
                    face_visibility=FaceVisibilityMode.THREE_QUARTER,
                    mouth_state=MouthStateMode.CLOSED,
                    still_scene=(
                        "Lead and Partner stand quietly side by side facing the tall loft window."
                    ),
                    motion_action=(
                        "Partner glances briefly toward Lead while rain slides down glass."
                    ),
                ),
                audio_slice=_slice(15.0, 22.0),
                num_frames=168,
            ),
        ],
    )

    # 2. B-roll resting prop cutaway + silhouette + verbose duet budget stress.
    reg2_spec = _stub_spec(
        "reg_02_broll_and_duet_budget",
        "Static Signal",
        "alt_rock",
        bpm=112,
        vocal_mix="duet",
        cast_size=2,
        mood="urgent kinetic",
    )
    bible2 = VisualBible(
        interpretation=SongInterpretation(
            meaning="Urgent duet trading lines across a dim rehearsal hall.",
            tone="tense energetic",
            visual_motifs=["tungsten beams", "resting instruments"],
            section_beats=[
                SectionBeat(
                    section="chorus",
                    emotion="urgent conviction",
                    story_function="peak duet",
                    visual_beat="Both performers deliver the hook under stark overhead beams",
                )
            ],
        ),
        concept="Tactile rehearsal hall performance interleaved with resting B-roll details.",
        style=reg2_spec.style_desc,
        palette=reg2_spec.palette,
        lighting=reg2_spec.lighting,
        dominant_hues=list(reg2_spec.dominant_hues),
        negative_prompt="blurry, watermark, distorted hands, extra fingers, text overlay",
        settings=[
            SetDesign(
                name=reg2_spec.interior_set_name,
                description=reg2_spec.interior_set_desc,
                is_exterior=False,
            )
        ],
        props=[
            PropDesign(
                id="drumsticks",
                name="Wooden Drumsticks",
                description="scuffed hickory drumsticks with taped grips",
                sections=["chorus"],
            )
        ],
        rules=[
            "Keep lighting high-contrast with crisp rim separation.",
            "Keep wardrobe consistent across every angle.",
            "Avoid stray modern logos or overlays on equipment.",
        ],
        exclusions=["watermarks"],
        is_realistic_style=True,
    )
    reg2_manifest = Manifest(
        title=reg2_spec.title,
        duration=12.0,
        fps=24,
        character=lead1,
        characters={"lead": lead1, "partner": partner1},
        visual_bible=bible2,
        shots=[
            Shot(
                id="r2_s01",
                index=0,
                start=0.0,
                end=3.0,
                type=ShotType.BROLL,
                framing=Framing.CLOSE_UP,
                section="chorus",
                setting=reg2_spec.interior_set_name,
                props=["drumsticks"],
                intensity=0.7,
                still_prompt="Pair of scuffed wooden drumsticks resting untouched on an amp case.",
                motion_prompt=(
                    "Subtle dust motes drift through warm beam light over the resting case."
                ),
                spec=ShotSpec(
                    framing=Framing.CLOSE_UP,
                    camera_angle=CameraAnglePreset.HIGH_ANGLE,
                    camera_move=CameraMove.STATIC,
                    face_visibility=FaceVisibilityMode.NONE,
                    mouth_state=MouthStateMode.NONE,
                    identity_anchor_mode=IdentityAnchorMode.NONE,
                    still_scene=(
                        "Pair of scuffed wooden drumsticks resting untouched on an amp case."
                    ),
                    motion_action=(
                        "Subtle dust motes drift through warm beam light over the resting case."
                    ),
                    prop_focus=["drumsticks"],
                ),
                audio_slice=_slice(0.0, 3.0),
                num_frames=72,
            ),
            Shot(
                id="r2_s02",
                index=1,
                start=3.0,
                end=7.5,
                type=ShotType.LIPSYNC,
                framing=Framing.MEDIUM_CLOSE,
                section="chorus",
                setting=reg2_spec.interior_set_name,
                character="lead",
                characters=["lead", "partner"],
                singers=["lead", "partner"],
                wardrobe="base",
                character_wardrobes={"lead": "base", "partner": "base"},
                lyrics=(
                    "Hold the frequency steady while the walls shake loose and every signal "
                    "cuts right through the haze tonight"
                ),
                intensity=0.9,
                still_prompt=(
                    "Lead and Partner stand shoulder to shoulder beneath overhead tungsten beams "
                    "facing straight into the lens with intense focus."
                ),
                motion_prompt=(
                    "Both performers sing the driving chorus together with sharp rhythmic head "
                    "nods and leaning upper-body momentum."
                ),
                spec=ShotSpec(
                    framing=Framing.MEDIUM_CLOSE,
                    camera_angle=CameraAnglePreset.LOW_ANGLE,
                    camera_move=CameraMove.SLOW_PUSH_IN,
                    face_visibility=FaceVisibilityMode.FRONTAL,
                    mouth_state=MouthStateMode.SINGING,
                    still_scene=(
                        "Lead and Partner stand shoulder to shoulder beneath overhead tungsten "
                        "beams facing straight into the lens with intense focus."
                    ),
                    motion_action=(
                        "Both performers sing the driving chorus together with sharp rhythmic "
                        "head nods and leaning upper-body momentum."
                    ),
                ),
                audio_slice=_slice(3.0, 7.5),
                num_frames=108,
            ),
            Shot(
                id="r2_s03",
                index=2,
                start=7.5,
                end=12.0,
                type=ShotType.PERFORMANCE,
                framing=Framing.WIDE,
                section="chorus",
                setting=reg2_spec.interior_set_name,
                character="lead",
                characters=["lead"],
                wardrobe="base",
                intensity=0.6,
                still_prompt=(
                    "Dark backlit silhouette of Lead centered in the tall loft window doorway."
                ),
                motion_prompt="Lead raises shoulders slowly against the bright window haze.",
                spec=ShotSpec(
                    framing=Framing.WIDE,
                    camera_angle=CameraAnglePreset.LOW_ANGLE,
                    camera_move=CameraMove.SLOW_PULL_BACK,
                    face_visibility=FaceVisibilityMode.SILHOUETTE,
                    mouth_state=MouthStateMode.NONE,
                    identity_anchor_mode=IdentityAnchorMode.NONE,
                    still_scene=(
                        "Dark backlit silhouette of Lead centered in the tall loft window doorway."
                    ),
                    motion_action="Lead raises shoulders slowly against the bright window haze.",
                ),
                audio_slice=_slice(7.5, 12.0),
                num_frames=108,
            ),
        ],
    )

    # 3. Mix Mode chapters.
    reg3_spec = _stub_spec(
        "reg_03_mix_mode_chapters",
        "Nocturne Set",
        "electronic_mix",
        bpm=124,
        vocal_mix="instrumental",
        cast_size=0,
        mood="hypnotic ambient",
    )
    reg3_manifest = Manifest(
        mode=ProjectMode.MIX,
        title=reg3_spec.title,
        duration=8.0,
        fps=24,
        character=Character(name="", appearance=""),
        visual_bible=VisualBible(
            style="clean 35mm nocturnal atmospheric visualizers",
            palette="deep cobalt, amber sodium, dark concrete",
            lighting="low sodium streetlamps and faint mist",
            negative_prompt="blurry, watermark, text overlay",
            settings=[
                SetDesign(
                    name="ch01",
                    sections=["Opening Drift"],
                    description="Empty rain-slick tunnel lined with amber sodium light bars",
                    movement="Slow continuous glide forward along the wet floor",
                    is_exterior=False,
                )
            ],
            is_realistic_style=True,
        ),
        chapters=[
            MixChapter(
                id="ch01",
                index=0,
                start=0.0,
                end=8.0,
                title="Opening Drift",
                artist="Ensemble",
                bpm=124.0,
                energy=0.6,
                environment="Empty rain-slick tunnel lined with amber sodium light bars",
                palette="deep cobalt, amber sodium, dark concrete",
                lighting="low sodium streetlamps and faint mist",
                motion_style="Slow continuous glide forward along the wet floor",
                shot_ids=["ch01_c01", "ch01_c02"],
            )
        ],
        shots=[
            Shot(
                id="ch01_c01",
                index=0,
                start=0.0,
                end=4.0,
                type=ShotType.BROLL,
                framing=Framing.WIDE,
                section="Opening Drift",
                chapter_id="ch01",
                setting="ch01",
                intensity=0.6,
                still_prompt="Empty rain-slick tunnel stretching ahead beneath amber sodium bars.",
                motion_prompt="Slow continuous glide forward along the wet floor.",
                spec=ShotSpec(
                    framing=Framing.WIDE,
                    camera_angle=CameraAnglePreset.EYE_LEVEL,
                    camera_move=CameraMove.SLOW_PUSH_IN,
                    face_visibility=FaceVisibilityMode.NONE,
                    mouth_state=MouthStateMode.NONE,
                    still_scene=(
                        "Empty rain-slick tunnel stretching ahead beneath amber sodium bars."
                    ),
                    motion_action="Slow continuous glide forward along the wet floor.",
                ),
                audio_slice=_slice(0.0, 4.0),
                num_frames=96,
            ),
            Shot(
                id="ch01_c02",
                index=1,
                start=4.0,
                end=8.0,
                type=ShotType.BROLL,
                framing=Framing.CLOSE_UP,
                section="Opening Drift",
                chapter_id="ch01",
                setting="ch01",
                intensity=0.65,
                still_prompt="Rippling puddle reflecting amber light bars along wet concrete.",
                motion_prompt="Gentle ripples shimmer across the dark water surface.",
                spec=ShotSpec(
                    framing=Framing.CLOSE_UP,
                    camera_angle=CameraAnglePreset.HIGH_ANGLE,
                    camera_move=CameraMove.STATIC,
                    face_visibility=FaceVisibilityMode.NONE,
                    mouth_state=MouthStateMode.NONE,
                    still_scene="Rippling puddle reflecting amber light bars along wet concrete.",
                    motion_action="Gentle ripples shimmer across the dark water surface.",
                ),
                audio_slice=_slice(4.0, 8.0),
                num_frames=96,
            ),
        ],
    )

    return [
        (reg1_spec, reg1_manifest),
        (reg2_spec, reg2_manifest),
        (reg3_spec, reg3_manifest),
    ]


def build_suno_canary_brief_specs() -> list[dict[str, object]]:
    """Return structured inputs ready for ``mvdirector.planning.brief`` audio synthesis."""
    return [
        {
            "track_id": t.track_id,
            "title": t.title,
            "genre_bucket": t.genre_bucket,
            "split": t.split,
            "bpm": t.bpm,
            "vocal_mix": t.vocal_mix,
            "cast_size": t.cast_size,
            "is_gothic": t.is_gothic,
            "idea": t.suno_brief_idea,
        }
        for t in CANARY_TRACKS
    ]


@dataclass(frozen=True)
class ExternalSongEntry:
    """Parsed entry from an external multi-song lyrics sheet (not committed to OSS repo)."""

    index: int
    title: str
    bpm_label: str
    style_prompt: str
    lyrics: str


_SONG_HEADER_RE = re.compile(r"^(\d+)\.\s+(.+)$")
_STYLE_HEADER_RE = re.compile(r"^STYLE PROMPT\s*[·\-:]\s*(.*)$", re.IGNORECASE)


_MAX_DOCX_XML_BYTES = 32 * 1024 * 1024


def _read_song_sheet_lines(path: Path) -> list[str]:
    """Read plain text or ``.docx`` paragraph lines from an external song sheet."""
    if path.suffix.lower() == ".docx":
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > _MAX_DOCX_XML_BYTES:
                raise ValueError(
                    f"DOCX document.xml exceeds max allowed size ({_MAX_DOCX_XML_BYTES} bytes)."
                )
            with archive.open(info) as stream:
                xml_bytes = stream.read(_MAX_DOCX_XML_BYTES + 1)
            if len(xml_bytes) > _MAX_DOCX_XML_BYTES:
                raise ValueError(
                    f"DOCX document.xml decompressed size exceeds {_MAX_DOCX_XML_BYTES} bytes."
                )
        root = ET.fromstring(xml_bytes)
        return [
            "".join(node.text or "" for node in para.findall(".//w:t", ns)).rstrip("\r")
            for para in root.findall(".//w:p", ns)
        ]
    raw = path.read_text(encoding="utf-8-sig")
    return [line.rstrip("\r") for line in raw.splitlines()]


def load_song_sheet_tracks(path: Path, *, limit: int | None = None) -> list[ExternalSongEntry]:
    """Parse songs with style prompts and tagged lyrics from an exported ``.txt`` or ``.docx``."""
    lines = _read_song_sheet_lines(path)
    entries: list[ExternalSongEntry] = []

    i = 0
    while i < len(lines):
        style_m = _STYLE_HEADER_RE.match(lines[i].strip())
        if not style_m or i + 1 >= len(lines):
            i += 1
            continue

        title = ""
        index = len(entries) + 1
        for back in range(1, 5):
            if i - back < 0:
                break
            prev = lines[i - back].strip()
            hdr = _SONG_HEADER_RE.match(prev)
            if hdr:
                index = int(hdr.group(1))
                title = hdr.group(2).strip()
                break
        if not title:
            i += 1
            continue

        bpm_label = style_m.group(1).strip()
        style_prompt = lines[i + 1].strip()
        lyric_lines: list[str] = []
        j = i + 2
        while j < len(lines):
            stripped = lines[j].strip()
            if (
                _SONG_HEADER_RE.match(stripped)
                and j + 1 < len(lines)
                and any(
                    _STYLE_HEADER_RE.match(lines[k].strip())
                    for k in range(j + 1, min(len(lines), j + 5))
                )
            ):
                break
            lyric_lines.append(lines[j])
            j += 1

        entries.append(
            ExternalSongEntry(
                index=index,
                title=title,
                bpm_label=bpm_label,
                style_prompt=style_prompt,
                lyrics="\n".join(lyric_lines).strip(),
            )
        )
        if limit is not None and len(entries) >= limit:
            break
        i = j

    return entries
