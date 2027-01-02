# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Prompt pipeline v2.0 facade, compact de-biased system prompts, and asset builders.

Shot still/motion/end-frame composition delegates strictly to the v2.0 compiler:
``Decide (ShotSpec) -> Resolve (resolver.resolve_shot_intent) -> Render (renderer.render_*)``.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Literal

from mvdirector.models import (
    CANONICAL_STEMS,
    AssetKind,
    CameraMove,
    Character,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MouthStateMode,
    Shot,
    ShotSpec,
    ShotType,
    StemAutopsyStem,
    StemPresence,
    SubjectTravel,
    VideoRole,
    VisualBible,
    current_motion_facts,
    effective_vocal_effort_tier,
    motion_facts_rule_out_travel,
    sanitize_prompt_text,
)
from mvdirector.planning.age import AgeBand, character_age_band
from mvdirector.planning.prompt_intent import (
    Axis,
    CameraMotion,
    Clause,
    CutMode,
    FaceVisibility,
    MotionIntent,
    MouthState,
    StillIntent,
)
from mvdirector.planning.renderer import (
    fit_prompt_budget as _fit_clauses_budget,
)
from mvdirector.planning.renderer import (
    has_character_ref,
    render_end_frame_prompt,
    render_motion_prompt,
    render_negative_prompt,
    render_still_prompt,
    still_ref_role_description,
    trim_prompt_cleanly,
)
from mvdirector.planning.resolver import (
    PromptOverlay,
    PromptOverlayHook,
    ResolveContext,
    ResolvedShotIntent,
    is_manifest_realistic_style,
    resolve_shot_intent,
)
from mvdirector.planning.resolver import filter_lighting_for_set as _filter_lighting_for_set
from mvdirector.planning.telemetry import (
    PromptEventSink,
    PromptQualityEvent,
    emit_prompt_event,
    sanitize_enum_token,
)
from mvdirector.planning.wardrobe import merge_active_accessories_into_description

if TYPE_CHECKING:
    from mvdirector.comfy.profiles import ProfileCapabilities, PromptDialectSpec
    from mvdirector.config import VideoConfig

_log = logging.getLogger(__name__)
_TRAVEL_DISAGREEMENT_LOCK = threading.Lock()
_TRAVEL_FACT_DISAGREEMENTS = 0

# =============================================================================
# Compact, De-Biased v2.0 LLM System Prompts (<1,500w each, genre-neutral)
# =============================================================================

AUDIO_LISTEN_SYSTEM = """You are a music director listening carefully to an audio track.
Describe ONLY what you actually hear in the recording — tempo feel, instrumentation, vocal
delivery, harmonic brightness or darkness, energy shifts, and emotional tone.
Never invent a dark, gothic, neon, or melancholic mood unless the audio truly sounds that way;
if the song is bright, sunlit, humorous, acoustic, danceable, or celebratory, state that plainly.
Return strictly valid JSON matching the requested schema."""

BIBLE_SYSTEM = """You are a music video director. Write the Visual Bible for this song.
Match the world, color palette, lighting, camera physics, wardrobe, and mood directly to the
song's actual genre, tempo, lyrics, and audio feel. Bright sunlit pop, acoustic Americana, hip-hop,
electronic, rock, jazz, stylized animation, or dark chamber gothic are equally valid — never default
to dark, candlelit, or gothic clichés unless the song itself calls for them.

Structured fields you MUST populate accurately:
- visual_bible.style: describe photographic medium, film stock, lens craft, and visual texture
  only — never performer framing, character blocking, or performance action verbs.
- visual_bible.palette: describe color and tonal relationships only — never cast garments,
  wardrobe items, or specific props and instruments.
- visual_bible.is_realistic_style: true for live-action/photographic styles, false for animation or
  stylized art.
- visual_bible.lighting_polarity: choose the closest typed lighting polarity for the project.
- settings[]: design 2-6 distinct, memorable locations matching the song's chapters (never cram
  indoor rooms into an exterior set; when a section's lyrics establish its own interior or exterior
  location, dedicate a set to it within the budget). For EVERY set, explicitly set:
  * is_exterior: true for outdoor/open-sky locations, false for interiors.
  * inhabited_background: true for public, social, or communal venues unless the song calls for
    solitude; false for private or deserted spaces.
  * lighting: ONE fixed time of day and lighting state (never mix day/dusk/night in one set;
    outdoor sets MUST use outdoor sky/sun/moon/street light, never indoor fixtures).
  * lighting_polarity, and for exteriors ONE weather (realistic styles: prefer post_rain_wet
    over falling rain); both hold on every shot of the set.
  * sections: exact song sections staged there; give each section ONE set unless two are
    deliberately intercut.
  * Realistic styles: shootable real-world scale (finite objects, natural depth, no endless
    identical rows), fixed landmarks on one screen side.
  * description, scale_bounds & set_dressing: ONE camera vantage (interior OR exterior, never
    mixing outer hull and full interior of an enclosed vehicle/building), lock room/fixture
    proportions in scale_bounds, and describe empty architecture and fixed dressing only — never
    people, crowds, performers, or blocking.
- props[]: up to 3 concrete, physically grounded hero props with material, scale_anchor (size vs.
  hand/body), and condition_invariant (locked surface state for recurring instruments/set pieces so
  set weathering never mutates them). Keep paper/books unmarked (no child-like scribbles or text)
  unless text is central. Set is_plural=true for pairs/sets (gloves, boots, earrings, drumsticks,
  glasses). Transforming props list states[] earliest first (e.g. intact, igniting, ash).
- dominant_hues: 2-3 clear color names (never hex codes).
- rules: short affirmative visual/camera/continuity rules (<= 20 words each); translate negative
  acting/posture/eyeline bans from director guidance into positive visual staging rather than
  repeating negative micro-bans.
- exclusions: short visual nouns to omit (<= 20 words each; avoid graphic/policy-trigger phrasing).
- characters: original fictional personas with consistent appearance, scale_anchor (stature vs.
  doorway/co-stars), ONE locked apparent age (no real people; never span decades on one sheet),
  invariants (ONLY permanent traits across ALL wardrobe states — scars, freckles, eye color,
  tattoos, base hair/build; no habitual gestures; put rings, hand tattoos and nail art in
  hand_invariants), wearable wardrobe states (wearable clothing/accessories only —
  never furniture, beds, or staging; state-only removable items in wardrobe[].accessories, never
  invariants; chest-up look/accessories in wardrobe[].upper_body), role_aliases (1-2 unique nouns),
  and is_nonhuman_or_stylized=true when non-human/masked/stylized. List lead vocalist FIRST and
  match cast count to vocalists (use anonymous crowds instead of extra named cast unless needed).
- section_beats: mark flashbacks with is_flashback=true where appropriate.
- Keep descriptions tight (1-2 sentences/field, 1-2 wardrobe states/character) in English.
- Never stage instruments or musicians absent from track-wide stem constraints.

Return strictly valid JSON matching the requested schema."""

VISUAL_BIBLE_SYSTEM = """You are a visual music video director. Write the Visual Bible for an
atmospheric, non-narrative film focused on iconography, lighting choreography, motion, and
performance spaces matching the song's true genre and energy. Keep style strictly to photographic
medium, stock, lens, and texture craft (no performer framing or action verbs), and keep palette
strictly to color and tonal relationships (no cast garments or specific props/instruments).
Populate is_realistic_style, per-set is_exterior, scale_bounds, lighting, lighting_polarity and
(exterior) weather, the exact sections each set stages, and up to 3 concrete hero
props (with scale_anchor, condition_invariant for recurring instruments/set pieces, and is_plural
where appropriate). Keep every description tight and concrete
(1-2 sentences per field) so the JSON stays compact. Never force dark or gothic motifs onto upbeat,
non-gothic songs. Never introduce instruments or musicians absent from track-wide stem constraints.
Return strictly valid JSON matching the requested schema."""

NARRATIVE_BIBLE_ADDENDUM = (
    "\n\nNARRATIVE FOCUS: Ground the Visual Bible in a clear dramatic progression across song "
    "sections (setup -> turn -> escalation -> climax -> resolution) using distinct visual setups "
    "and concrete physical visual beats rather than literal word-by-word lyric illustration."
)

SHOTS_SYSTEM = """Direct a music video shot batch using the hybrid v2.0 ShotSpec contract.
Return exactly one entry per shot id. Typed fields OWN framing, camera_angle, camera_move,
face_visibility, mouth_state, and lighting_polarity; prose holds creative detail.

Hard ShotSpec rules:
1. Framing & setting: choose close_up, medium_close, medium, or wide, varying framing scale across
   cuts (no repeated same-character framing). Lip-sync shots MUST be close_up or medium_close with
   face_visibility=frontal (mouth unobstructed). Keep waist/hip/floor props to medium/wide, omit
   second prop-carrying figures beside the lead's shoulder in tight portraits, match wardrobe to
   still_scene, and ground footing beside railings or parapets (never "paces the rail"). Seated
   close-ups: keep hands before torso or out of frame, never gripping a chair backrest. Honor
   required_framing. Match each shot's setting to its lyric's location/time across chapters.
   Close-up rain: damp skin/mist, never chin streams. Keep B-roll edges pillar-free, shoot stair
   ascents high_angle from upper landings, and use rule-of-thirds blocking on wide performance
   shots.
2. camera_angle: eye_level, low_angle, high_angle, over_the_shoulder (2-person shots only;
   foreground shoulder anchored to one distinct listener; omit on 3+ person groups), dutch_tilt,
   overhead, or worms_eye. On multi-person solo lip-sync shots, turn silent listeners away or in
   soft profile.
3. camera_move: ONE clean typed move (static, slow_push_in, slow_pull_back, pan_left, pan_right,
   tilt_up, tilt_down, track_lateral, orbit, handheld_subtle, crane_rise, crane_drop); static on
   stationary lip-sync. Stage cleanly inside or outside doorways, never pushing through thresholds.
4. face_visibility: frontal, three_quarter, profile, rear, silhouette, obscured, hands_detail, or
   none (b-roll). background_crowd_receding=true ONLY on non-OTS rear-view singer shots with
   receding crowds. mirror_staging=true when facing/touching a mirror (three_quarter/rear
   non-lipsync, frontal/three_quarter lipsync).
5. still_scene: <= 40 words describing what IS visible affirmatively (never 'no <object>'
   negatives) for pose, expression, blocking, and prop interaction; never repeat framing labels,
   camera moves, or lighting polarity. Ground non-vocal narrative/establishing figures in concrete
   physical action or environmental contact (leaning, mid-stride, hand resting on a surface,
   handling a prop) rather than stiff standing-at-attention posture.
6. motion_action: <= 25 words for ONE continuous physical action matching song energy (dynamic for
   high-energy songs, restrained for ballads). Never write camera moves ("camera orbits",
   "locked-off camera", "gentle lateral glide") or mouth-state notes; NEVER quote or cite lyrics
   (cue by musical beat). Ultra-short clips (<= 1.5s, short_clip=true): prefer
   close_up/medium_close/medium and ONE instant beat (<= 15 words, 1 sentence).
   Close_up/medium_close vocal shots: keep hands relaxed out of frame with open-eyed grounded
   upper-body rhythm matching tempo/energy (avoid rigid holds or hand chops). Translate negative
   acting/eyeline bans from director guidance into positive visual direction (grounded vocal
   phrasing on stationary lip-sync), never copying negative micro-bans verbatim. Align travel with
   Frame-1 facing unless turning; keep singular props singular; avoid single-take pouring/splashing
   or multi-stage sequences; keep resting props still on locked-off B-roll; match section emotion.
7. Omit bracketed tags, snake_case IDs, or text overlays unless setting diegetic_text. Set
   composited_surface ("screen", "mirror", or "sign") ONLY for blank planar replacement (never with
   diegetic_text/mirror_staging). Set is_flashback=true on flashbacks, character_wardrobes for
   multi-cast, forward-only prop_states {prop: state}, steady prop_placements {prop:
   carried|mounted|resting}, honor hero prop condition_invariant across PERFORMANCE/BROLL unless
   states[] shifts, list hero objects in focal_objects (omit characters/wardrobe/sets/lighting),
   leave smile_intended null unless intending (true) or suppressing (false) a smile, and write
   descriptions in English.
8. Semantics & motion_facts: set contains_people, subject_locomotion
   (stationary|in_place|traveling), optional hints (lighting_change:
   none|darken|brighten|strobe|moving_source, expected_open_mouth, expected_oscillation,
   expected_extra_faces, ensemble_stage, inhabited_background: false for solitary beats in communal
   sets, true for soft-focus background figures on non-close-up narrative/establishing shots), and
   truthful motion_facts (incl. actor_contact, state_change).
9. Instrument Grounding: match present_stems/absent_stems — omit drumming when drums are absent,
   keep silent-band breakdowns vocal/atmospheric, reserve percussion peaks for active drums.

Return strictly valid JSON matching the requested schema."""

VISUAL_SHOTS_SYSTEM = """You are directing a visual-first music video batch using the hybrid v2.0
ShotSpec contract. Return exactly one entry per shot id. Prioritize striking silhouettes, rhythmic
lighting changes, kinetic choreography, and varied framing across beats. Keep still_scene <= 40
words and motion_action <= 25 words without duplicating typed framing, camera_move, or mouth_state
inside prose. On ultra-short clips (<= 1.5s, marked short_clip=true), prefer tight or medium
framing and write ONE concise instantaneous motion beat (<= 15 words, 1 sentence) with no
multi-phase splits. Align motion direction with Frame-1 facing unless turning or reversing, keep
singular hero props singular in motion_action, avoid single-take liquid pouring/splashing or
multi-stage sequences, keep resting hero props stationary on locked-off B-roll shots, avoid pushing
the camera through narrow doorways/archways, and keep shot mood aligned with the declared section
emotion. Set composited_surface ("screen", "mirror", or "sign") ONLY when reserving a prominent
display, mirror, or sign cleanly blank for planar replacement (leave null otherwise). Honor
present_stems/absent_stems: forbid active drumming or band performance when those stems are absent,
and align percussion peaks with active drums. Honor every hero prop's condition_invariant across
PERFORMANCE and BROLL shots so set weathering never mutates locked instruments or set pieces. List
distinct physical hero objects in focal_objects
(omit characters, wardrobe, architecture, lighting). Populate contains_people, subject_locomotion
(stationary|in_place|traveling), lighting_change (none|darken|brighten|strobe|moving_source),
optional expected_open_mouth/expected_oscillation/expected_extra_faces/ensemble_stage hints when
relevant, and truthful motion_facts (incl. actor_contact, state_change) for the prose you wrote.
Return strictly valid JSON matching the requested schema."""

NARRATIVE_SHOTS_ADDENDUM = (
    "\n\nNARRATIVE CONTINUITY: Advance the story beat by beat across cuts, maintaining physical "
    "geography, eyeline continuity, and character wardrobe progression across sections."
)

BRIEF_SYSTEM = """You are a songwriter and music-video concept writer. Given an idea or creative
prompt, produce original song lyrics with clear section tags ([Intro], [Verse 1], [Chorus],
[Bridge], [Outro]), a concrete music production style prompt (genre, BPM, instruments, vocal
delivery), a visual style summary, and character/setting notes in English matching the genre.
Return strictly valid JSON matching the requested schema."""

MIX_THEMES_SYSTEM = """You are a creative director planning cohesive visual chapter themes for a
multi-track continuous music mix. Follow the prompt's VISUAL PACING MODE directive: keep chapters
within the same visual act (or unified pool) cohesive in world, palette (color words, never hex),
and lighting while varying compositions and vantage points, and shift worlds cleanly between acts
or isolated chapters to fit each track's musical genre, mood, and tempo in English. Express
cross-chapter progression strictly through palette, lighting, and energy — never reference prior
or next chapters' physical locations, landmarks, or objects inside motion_style,
clip_motion_prompts, or clip_prompts; describe only motion physically visible inside the current
chapter's frame. For each clip slot, return a distinct framing-aligned still description
(clip_prompts), a distinct per-clip environmental motion description without camera verbs
(clip_motion_prompts), and a matching typed camera move (clip_camera_moves: static, slow_push_in,
slow_pull_back, pan_left, pan_right, tilt_up, tilt_down, track_lateral, orbit, handheld_subtle,
crane_rise, crane_drop; always static in living_scene mode) aligned with that clip's framing
rather than repeating identical motion across clips. Keep environments clean and avoid signage or
readable text overlays.
Return strictly valid JSON matching the requested schema."""

INFER_FROM_LYRICS_SYSTEM = """You are a music video producer inferring clean structured project
inputs (formatted lyrics with section tags, visual concept, style direction, character summary,
and exclusions) from a vocal transcript and audio analysis summary. Stay faithful to the actual
song tone and genre without adding generic dark/neon clichés. Never translate lyrics — keep them
in their original language — and write visual descriptions in English.
Return strictly valid JSON matching the requested schema."""

REWRITE_SYSTEM = """You resolve specific QC defects for a single shot by returning a structured
RetryAction JSON. Prefer conditioning and typed-axis levers before editing prose:
- Still levers: unbind_props (prop IDs causing unwanted presence or duplication), drop_plate (true
  when the location plate geometry contradicts the action), plate_angle (wide|reverse|side|detail),
  framing (close_up|medium_close|medium|wide), face_visibility
  (frontal|three_quarter|profile|rear|silhouette|obscured|hands_detail|none), escalate_profile.
- Video levers: unbind_props, camera_move (static|slow_push_in|slow_pull_back|pan_left|pan_right|
  tilt_up|tilt_down|track_lateral|crane_rise|crane_drop|orbit|handheld_subtle), restart_still
  (true only when Frame 1 geometry/plate/composition must be regenerated, paired with a brief
  restart_note), escalate_profile.
- Optional prose patch: still_scene (<= 40 words) for stills or motion_action (<= 25 words) for
  videos. Write concrete, purely AFFIRMATIVE physical staging/movement in English only (state what
  IS visible, e.g. clean open foreground or sole performer in frame — NEVER write 'no <object>' or
  'without <object>' negative-noun phrases in positive prose); never add framing labels,
  camera-move verbs, bracketed tags, meta-instructions, quoted lyric words/phrases, or closed-mouth
  wording on singing shots. On POSE_MISMATCH still retries, direct active physical pose verbs
  (weight shift, torso angle, limb placement) rather than neutral standing poses. On active
  lip-sync video shots, direct open-eyed grounded upper-body rhythm matching the tempo and energy
  rather than rigid holds or frozen stillness.
- When returning still_scene or motion_action, also return motion_facts reporting truthfully what
  the rewritten prose stages (people_visible, action_zone, hands_in_frame, head_moves,
  rhythmic_gesture, travel: none|in_place|travels, speaks, complex_prop_or_timing,
  liquid_or_multi_stage, static_prop_moves, doorway_parallax, mood_mismatch, actor_contact,
  state_change).
Return strictly valid JSON matching the requested schema."""

REWRITE_CLEAN_SLATE_SYSTEM = """You resolve QC defects from a clean slate using only the core shot
intent, reference bindings, and QC defect report, returning a structured RetryAction JSON. Prefer
conditioning and typed-axis levers (unbind_props, drop_plate, plate_angle, framing, face_visibility,
camera_move, restart_still, escalate_profile) over prose patches. If prose is needed, write a fresh,
minimal still_scene (<= 35 words) or motion_action (<= 20 words) in purely AFFIRMATIVE visual
prose (never 'no <object>' or 'without <object>' phrases), free of framing labels, camera-move
verbs, bracketed tags, quoted lyric words/phrases, rigid frozen holds on singing shots, or
closed-mouth directives on active lip-sync shots (use concrete dynamic pose verbs on POSE_MISMATCH
and open-eyed grounded upper-body rhythm on upbeat lip-sync shots), and include motion_facts
truthfully describing the rewritten prose (people_visible, action_zone, hands_in_frame, head_moves,
rhythmic_gesture, travel: none|in_place|travels, speaks, complex_prop_or_timing,
liquid_or_multi_stage, static_prop_moves, doorway_parallax, mood_mismatch, actor_contact,
state_change).
Return strictly valid JSON matching the requested schema."""

# =============================================================================
# Shared Constants (Asset Templates, Negatives, and Bench Inspection Regexes)
# =============================================================================

PLATE_NEGATIVE = (
    "people, person, performer, singer, crowd, silhouette, human figure, hands, face, "
    "text, watermark, logo, split screen, border, blurry, distorted geometry, "
    "cutaway view, cross-section, dollhouse cutaway, missing exterior wall, gutted vehicle"
)
PLATE_TURNAROUND_NEGATIVE = (
    f"{PLATE_NEGATIVE}, inconsistent architecture, mismatched lighting across panels"
)
PROP_NEGATIVE = (
    "hands holding prop, person, people, cluttered background, text, watermark, logo, "
    "blurry, distorted proportions, duplicate objects"
)
SHEET_NEGATIVE = (
    "text, labels, captions, watermark, signature, extra limbs, distorted face, "
    "mismatched clothing across panels, inconsistent headwear or hood across panels, "
    "mismatched accessories across panels, cropped feet in full-body panels, "
    "cluttered background, crop cutoff"
)
PERFORMANCE_MOTION = "Performer moves naturally to the music, mouth closed, not singing."
SOMBER_LIPSYNC_NEGATIVE_TERMS = "big grin, wide smile, cheery laughing"

CLOSE_UP_SIZE_ANCHOR = "Close-up framing with head and shoulders clearly visible."
CLOSE_UP_HEADROOM_ANCHOR = "Close-up framing preserving clean headroom above the crown."
PLATE_NOTE = "Match the locked location plate architecture and lighting."
PLATE_CAMERA_LIMITATIONS = "Keep camera perspective grounded inside the physical location."

PANEL_LAYOUT: dict[str, str] = {
    "grid": "a clean 2x2 four-panel character turnaround sheet",
    "columns": "a clean four-column horizontal character turnaround strip",
    "row": "a clean horizontal four-panel character turnaround sheet",
    "headless_3panel": "a clean three-panel wardrobe turnaround sheet",
}
_PANEL_DESCRIPTIONS: dict[str, str] = {
    "grid": (
        "top-left full-body head-to-toe front view with footwear visible, "
        "top-right full-body head-to-toe three-quarter view with footwear visible, "
        "bottom-left full-body head-to-toe side profile view with footwear visible, "
        "bottom-right neutral head-and-shoulders close-up portrait "
        "(arms relaxed at sides, hands out of frame)"
    ),
    "columns": (
        "left-to-right: full-body head-to-toe front view, full-body three-quarter view, "
        "full-body side profile view, and full-body rear view (footwear visible in all panels)"
    ),
    "row": (
        "left-to-right: full-body head-to-toe front view, full-body head-to-toe 3/4 view, "
        "full-body head-to-toe side profile view (footwear visible in Panels 1-3), "
        "and neutral head-and-shoulders close-up portrait "
        "(arms relaxed at sides, hands out of frame)"
    ),
    "headless_3panel": (
        "left-to-right: collar-to-feet front wardrobe view, side profile wardrobe view, "
        "and rear wardrobe view"
    ),
}
_SHEET_BACKGROUNDS: dict[str, str] = {
    "white": "Plain seamless pure white studio background with even shadowless softbox lighting.",
    "grey": "Plain seamless neutral 18% mid-gray studio background with even softbox lighting.",
    "gray": "Plain seamless neutral 18% mid-gray studio background with even softbox lighting.",
}

# Compact regexes retained for asset-building, bench inspection, and legacy-manifest fallback.
_QUOTED_DIEGETIC_TEXT_RE = re.compile(r'["“]([^"”]{2,80})["”]')
_LOWER_BODY_STRICT_RE = re.compile(
    r"\b(?:shoes?|boots?|sneakers?|heels?|sandals?|socks?|ankles?|feet|foot|"
    r"trousers?|pants?|jeans?|shorts?|skirt|leggings?|knees?|thighs?|calves?|"
    r"belts?|gloves?)\b",
    re.IGNORECASE,
)
_LOWER_BODY_MEDIUM_RE = re.compile(
    r"\b(?:shoes?|boots?|sneakers?|heels?|sandals?|socks?|ankles?|feet|foot|"
    r"trousers?|pants?|jeans?|shorts?|skirt|leggings?|knees?|thighs?|calves?)\b",
    re.IGNORECASE,
)
_STILL_WORDS_RE = re.compile(
    r"\b(?:photograph|film\s+still|still\s+image|still\s+frame|freeze\s+frame|"
    r"frozen\s+frame|snapshot|portrait\s+photo)\b",
    re.IGNORECASE,
)
_WARDROBE_FURNITURE_RE = re.compile(
    r"(?:,\s*|\band\s+|\bwith\s+)?\b(?:sitting|seated|lying|resting|leaning|tucked|wrapped)\s+"
    r"(?:in|on|under|beneath|beside|against|at)\s+(?:a|an|the|his|her|their)?\s*"
    r"(?:[\w-]+\s+){0,4}(?:bed|beds|bedding|duvets?|sheets?|comforters?|pillows?|mattress(?:es)?|"
    r"blankets?|couch|sofa|chair|desk|table|floor|booth)\b"
    r"[^,.;]{0,60}",
    re.IGNORECASE,
)
_REAR_VIEW_PROMPT_RE = re.compile(
    r"(?:"
    r"\brear\s+(?:view|angle|shot|three[- ]quarter|3/4)\b|"
    r"\b(?:rear|back)[- ]seat\s+(?:view|angle|shot|perspective|camera)\b|"
    r"\bbacks?\s+(?:turned(?:\s+to(?:\s+the)?\s+camera)?|to\s+(?:the\s+)?camera|facing\s+(?:the\s+)?camera|of\s+(?:their|his|her)\s+heads?)\b|"
    r"\bfacing\s+away(?:\s+from\s+(?:the\s+)?camera)?\b|"
    r"\b(?:seen|viewed|shot|filmed|framed|captured|view|frame|angle)\s+from\s+behind\b|"
    r"(?:^|[.,;:]\s*|\bthe\s+)camera\s+(?:(?:is|positioned|placed|mounted|angled|tracking|following)\s+)?"
    r"(?:(?:just|directly|slightly|low|high)\s+)?behind\b|"
    r"(?:^|[.,;:]\s*|\b(?:camera|framed|shot|filmed|viewed|seen|positioned|angled|mounted|"
    r"close[- ]?up|medium|wide)\s+(?:(?:just|directly|slightly)\s+)?)"
    r"(?:from\s+)?behind\s+(?:her|his|their)\s+(?:head|shoulders?|back)\b|"
    r"(?:^|[.,;:]\s*|\b(?:camera|framed|shot|filmed)\s+)over[- ]the[- ]shoulder\b|"
    r"\bover[- ]the[- ]shoulder(?:\s+\w+){0,2}\s+from\s+behind\b|"
    r"(?:^|[.,;:]\s*|\b(?:shot|framed|filmed|camera|looking|gazing|view)\s+)"
    r"over\s+(?:(?:her|his|their)|(?:the\s+)?[\w-]+['’]s)\s+(?:left\s+|right\s+)?shoulder\b"
    r")",
    re.IGNORECASE,
)
_OTS_RE = re.compile(r"\bover[- ]?(?:the[- ]?)?shoulder\b", re.IGNORECASE)
_OTS_FRONTAL_TARGET_RE = re.compile(
    r"\b(?:eyes\s+locked|lips\s+pressed|glancing(?:\s+up)?\s+toward\s+(?:the\s+)?lens|"
    r"facing\s+(?:the\s+)?(?:camera|lens))\b",
    re.IGNORECASE,
)
_PROP_NEGATED_RE = re.compile(
    r"\b(?:no|without|missing|gone|shattered|destroyed|burned|burnt|empty\s+of)\b",
    re.IGNORECASE,
)
_SUBJECT_LOCOMOTION_VERBS = (
    r"walk(?:s|ing)?|run(?:s|ning)?|sprint(?:s|ing)?|strid(?:e|es|ing)|"
    r"stroll(?:s|ing)?|march(?:es|ing)?|pac(?:e|es|ed|ing)|"
    r"retreat(?:s|ing)?|backs?\s+(?:away|up|out)|backing\s+(?:away|up|out)"
)
_TRAVEL_MOTION_RE = re.compile(
    r"\b(?:"
    rf"{_SUBJECT_LOCOMOTION_VERBS}|"
    r"dolly|track(?:s|ing)?|orbit(?:s|ing)?|pan(?:s|ning)?|crane|"
    r"push[- ]?in|pull[- ]?back|pullback|truck(?:s|ing)?|pedestal(?:s|ing)?|straf(?:e|es|ing)|"
    r"(?:(?:slow|gentle|smooth|subtle|steady|gradual|slight|creeping|continuous|weighted|"
    r"elastic|fluid|delicate|faint|minimal|small|lateral|forward|backward|upward|"
    r"downward|lifting)\s+){1,3}"
    r"(?:glide|drift(?!\s+of\b)|track|arc|orbit|pan|tilt|retreat|push|pull)|"
    r"(?:camera|lens)\s+(?:[a-z]+ly\s+)?(?:glides?|drifts?|retreats?|backs?\s+(?:away|up|out)|"
    r"creeps?|moves?|follows?|rises?|descends?|swoops?|sweeps?)"
    r")\b",
    re.IGNORECASE,
)
_NON_SUBJECT_TRAVEL_PREFIX_RE = re.compile(
    r"\b(?:rain|raindrops?|droplets?|tears?|mascara|water|river|stream|creek|sweat|wax|"
    r"paint|ink|darkness|night|dusk|fog|mist|smoke|haze|snow|dust|clouds?|ash|sparks?|"
    r"embers?|petals?|leaves|light|shadows?|silence|curtains?|gaze|eyes?)\s+"
    r"(?:(?:[a-z]+ly|still|just)\s+){0,2}$",
    re.IGNORECASE,
)
_TRANSITIVE_RUN_FOLLOW_RE = re.compile(
    r"^\s+(?:his|her|their|its|a|an|the|one(?:'s)?|both)?\s*"
    r"(?:hands?|fingers?|fingertips?|thumb|thumbs|palm|palms|eyes?|gaze|"
    r"bow|pick|brush|chalk|pen|pencil|comb|blade|tongue)\b",
    re.IGNORECASE,
)
_ATTRIBUTIVE_PARTICIPLE_NOUN_RE = re.compile(
    r"^\s+(?:rhythm|beat|beats|tempo|cadence|groove|pulse|bass|bassline|snare|drum|drums|"
    r"band|tune|melody|meter|pace|order|light|lights|water|commentary|mascara|makeup)\b",
    re.IGNORECASE,
)
_TRAVEL_NEGATION_WORDS = frozenset(
    {"no", "not", "never", "without", "avoid", "avoiding", "zero", "nor", "instead"}
)
_TRAVEL_SCOPE_BREAK_WORDS = frozenset(
    {"as", "while", "when", "but", "then", "and", "until", "before", "after", "once", "so"}
)
_PACE_NOUN_PRECEDERS = frozenset(
    {
        "a",
        "the",
        "this",
        "that",
        "its",
        "his",
        "her",
        "their",
        "own",
        "in",
        "at",
        "on",
        "to",
        "with",
        "of",
        "for",
        "slow",
        "steady",
        "brisk",
        "measured",
        "gentle",
        "even",
        "quick",
        "rapid",
        "fast",
        "calm",
        "easy",
        "relaxed",
        "deliberate",
        "unhurried",
        "walking",
        "marching",
        "running",
        "natural",
        "matching",
        "keep",
        "keeps",
        "keeping",
        "set",
        "sets",
        "setting",
        "hold",
        "holds",
        "holding",
        "match",
        "matches",
    }
)


def _is_negated_travel_span(text: str, start: int) -> bool:
    prefix = text[max(0, start - 48) : start]
    clause = re.split(r"[.!?;:\n]", prefix)[-1]
    scope: list[str] = []
    for word in reversed(re.findall(r"[a-z]+", clause.lower())[-4:]):
        if word in _TRAVEL_SCOPE_BREAK_WORDS:
            break
        scope.append(word)
    return any(w in _TRAVEL_NEGATION_WORDS for w in scope)


_BARE_LOCOMOTION_NOUNS = frozenset(
    {"march", "walk", "run", "stride", "stroll", "sprint", "retreat"}
)
_LOCOMOTION_ARTICLE_PRECEDERS = frozenset(
    {"a", "an", "the", "this", "his", "her", "their", "my", "our", "its", "each", "every"}
)
_LOCOMOTION_NOUN_MODIFIER_PRECEDERS = _LOCOMOTION_ARTICLE_PRECEDERS | frozenset(
    {
        "in",
        "at",
        "on",
        "with",
        "of",
        "for",
        "from",
        "through",
        "during",
        "after",
        "before",
        "slow",
        "steady",
        "brisk",
        "measured",
        "gentle",
        "quick",
        "rapid",
        "fast",
        "calm",
        "easy",
        "deliberate",
        "unhurried",
        "natural",
        "long",
        "short",
        "silent",
        "quiet",
        "solemn",
        "final",
        "distant",
        "passing",
        "oncoming",
        "first",
        "last",
        "full",
        "endless",
    }
)


# A locomotion noun is still the subject's own travel when a verb launches it ("takes a long
# walk", "breaks into a run", "leads the march") or a path follows it ("a walk across the roof").
_LOCOMOTION_NOUN_LAUNCH_VERBS = frozenset(
    {
        "take", "takes", "taking", "took",
        "break", "breaks", "breaking", "broke",
        "go", "goes", "going", "went",
        "set", "sets", "setting",
        "lead", "leads", "leading", "led",
        "start", "starts", "starting", "started",
        "begin", "begins", "beginning", "began",
        "launch", "launches", "launching", "launched",
        "make", "makes", "making", "made",
        "head", "heads", "heading", "headed",
        "join", "joins", "joining", "joined",
        "continue", "continues", "continuing", "continued",
    }
)  # fmt: skip
_LOCOMOTION_PATH_FOLLOW_RE = re.compile(
    r"^\s*(?:[a-z'-]+\s+){0,2}?(?:down|across|toward|towards|through|along|up|forward|away|"
    r"past|around|over|into|onto|out\s+of|off\s+toward|to\s+the)\b",
    re.IGNORECASE,
)


def _nominal_locomotion_is_subject_travel(
    text: str, match: re.Match[str], prev_words: list[str]
) -> bool:
    """True when a bare locomotion noun still stages the subject moving (not a nominal aside)."""
    if any(w in _LOCOMOTION_NOUN_LAUNCH_VERBS for w in prev_words[-4:]):
        return True
    follow = re.split(r"[,.!?;:\n]", text[match.end() : match.end() + 48])[0]
    return bool(_LOCOMOTION_PATH_FOLLOW_RE.match(follow))


def _is_non_locomotion_match(text: str, match: re.Match[str]) -> bool:
    """True when a travel hit is negated, ambient, nominal, transitive run, or attributive."""
    if _is_negated_travel_span(text, match.start()):
        return True
    prefix = text[max(0, match.start() - 48) : match.start()]
    clause = re.split(r"[.!?;:\n]", prefix)[-1]
    if _NON_SUBJECT_TRAVEL_PREFIX_RE.search(clause):
        return True
    raw = match.group(0).strip()
    first_word = raw.split()[0].lower()
    prev_words = re.findall(r"[a-z]+", clause.lower())
    if raw.lower() == "pace" and prev_words and prev_words[-1] in _PACE_NOUN_PRECEDERS:
        return True
    if (
        first_word in _BARE_LOCOMOTION_NOUNS
        and prev_words
        and not _nominal_locomotion_is_subject_travel(text, match, prev_words)
    ):
        if prev_words[-1] in _LOCOMOTION_ARTICLE_PRECEDERS:
            return True
        if " " not in raw and prev_words[-1] in _LOCOMOTION_NOUN_MODIFIER_PRECEDERS:
            return True
    if first_word in {"run", "runs", "running"} and _TRANSITIVE_RUN_FOLLOW_RE.match(
        text[match.end() :]
    ):
        return True
    return bool(
        " " not in raw
        and first_word.endswith("ing")
        and _ATTRIBUTIVE_PARTICIPLE_NOUN_RE.match(text[match.end() :])
    )


_EXCLUSION_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:do\s+not\s+show|never\s+show|exclude|exclusions?)\s*:\s*([^\n]+)",
    re.IGNORECASE,
)
_FRONTAL_FACE_RE = re.compile(
    r"\b(?:beauty\s+mark|dimples?|scar\b|eyes?|eyebrows?|eyelashes?|nose|lips?|mouth|chin|"
    r"cheeks?|jawline|freckles?|smile|gaze|expression)\b",
    re.IGNORECASE,
)
_FACIAL_ACCESSORY_RE = re.compile(
    r"\b(?:domino\s+mask|eye\s+mask|face\s+mask|mask|eyeglasses|sunglasses|glasses|"
    r"spectacles|monocle|goggles|visor|eye\s+patch)\b",
    re.IGNORECASE,
)
_OVER_FACE_PHRASE_RE = re.compile(
    r"\s+\b(?:over|around|across|beside|framing|covering)\s+[^,.;]*\b"
    r"(?:eyes?|eyebrows?|nose|lips?|mouth|cheeks?|face)\b[^,.;]*",
    re.IGNORECASE,
)


# =============================================================================
# Core v2.0 Compiler Facade (Delegates Strictly to resolver.py + renderer.py)
# =============================================================================


def bible_system_prompt(base_system: str, max_props: int = 3) -> str:
    """Format a bible system prompt with the configured hero prop ceiling."""
    n = max(0, int(max_props))
    if n == 0:
        return (
            base_system.replace(
                "up to 3 concrete, physically grounded hero props",
                "0 recurring hero objects (always return an empty props list [])",
            )
            .replace(
                "up to 3 concrete hero props",
                "0 recurring hero objects (always return an empty props list [])",
            )
            .replace("up to 3", "0")
        )
    if n == 3:
        return base_system
    return base_system.replace("up to 3", f"up to {n}")


def _still_ref_role(
    name: str,
    *,
    prop_name: str | None = None,
    fallback_wardrobe: bool = False,
    adapt_plate_fidelity: bool = False,
    shows_performers: bool = True,
) -> str | None:
    del adapt_plate_fidelity  # handled cleanly inside renderer/dialect
    return still_ref_role_description(
        name,
        prop_name=prop_name,
        fallback_wardrobe=fallback_wardrobe,
        shows_performers=shows_performers,
    )


def _to_legacy_face_visibility(mode: FaceVisibilityMode) -> FaceVisibility:
    if mode in (FaceVisibilityMode.FRONTAL, FaceVisibilityMode.THREE_QUARTER):
        return FaceVisibility.SHOWN
    if mode in (
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
        FaceVisibilityMode.OBSCURED,
        FaceVisibilityMode.HANDS_DETAIL,
    ):
        return FaceVisibility.HIDDEN
    return FaceVisibility.UNCONSTRAINED


def _to_legacy_camera_motion(move: CameraMove, *, previz: bool = False) -> CameraMotion:
    if previz:
        return CameraMotion.PREVIZ
    if move is CameraMove.STATIC:
        return CameraMotion.LOCKED
    return CameraMotion.MOVING


def _to_legacy_mouth_state(mode: MouthStateMode) -> MouthState:
    if mode is MouthStateMode.SINGING:
        return MouthState.SINGING
    if mode is MouthStateMode.CLOSED:
        return MouthState.CLOSED
    return MouthState.FREE


def resolve_still_intent(
    manifest: Manifest,
    shot: Shot,
    *,
    overlays: Sequence[PromptOverlay] = (),
    overlay_hook: PromptOverlayHook | None = None,
    context: ResolveContext | None = None,
) -> StillIntent:
    """Resolve still intent via ``resolver.resolve_shot_intent`` (legacy StillIntent view)."""
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        overlays=overlays,
        overlay_hook=overlay_hook,
        context=context,
    )
    return StillIntent(
        framing=resolved.framing,
        face=_to_legacy_face_visibility(resolved.face_visibility),
        silhouette=resolved.face_visibility is FaceVisibilityMode.SILHOUETTE,
        rear_view=resolved.face_visibility is FaceVisibilityMode.REAR,
        distant_wide=resolved.framing is Framing.WIDE and not resolved.shot_type.shows_singer,
        non_portrait_performance=resolved.face_visibility
        in (
            FaceVisibilityMode.REAR,
            FaceVisibilityMode.SILHOUETTE,
            FaceVisibilityMode.HANDS_DETAIL,
        ),
        non_facial_detail=resolved.face_visibility is FaceVisibilityMode.HANDS_DETAIL,
        stylized=not resolved.is_realistic_style,
        raw_still=resolved.still_scene,
    )


def resolve_motion_intent(
    manifest: Manifest,
    shot: Shot,
    *,
    previz_attached: bool = False,
    supports_internal_cuts: bool = False,
    max_internal_cuts_per_sec: float = 0.5,
    supports_camera_motion: bool = True,
    overlays: Sequence[PromptOverlay] = (),
    overlay_hook: PromptOverlayHook | None = None,
    context: ResolveContext | None = None,
) -> MotionIntent:
    """Resolve motion intent via ``resolver.resolve_shot_intent`` (legacy MotionIntent view)."""
    del max_internal_cuts_per_sec
    from mvdirector.comfy.profiles import ProfileCapabilities

    ctx = context or ResolveContext(
        capabilities=ProfileCapabilities(
            modality="video",
            supports_camera_motion=supports_camera_motion,
            supports_internal_cuts=supports_internal_cuts,
        )
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.VIDEO,
        overlays=overlays,
        overlay_hook=overlay_hook,
        context=ctx,
    )
    return MotionIntent(
        cut_mode=CutMode.CUTS if resolved.allow_cuts else CutMode.SINGLE_TAKE,
        camera=(
            CameraMotion.CUTS
            if resolved.allow_cuts
            else _to_legacy_camera_motion(resolved.camera_move, previz=previz_attached)
        ),
        mouth=_to_legacy_mouth_state(resolved.mouth_state),
        framing=resolved.framing,
        raw_motion=resolved.motion_action,
        raw_still=resolved.still_scene,
    )


def compose_still_clauses(
    manifest: Manifest,
    shot: Shot,
    plate_attached: bool = False,
    *,
    props_attached: bool = False,
    reference_notation: str = "prose",
    bound_references: list[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    sketch_attached: bool = False,
    sketch_guidance: str | None = None,
    pin_character_details: bool = True,
    extra_learned_rules: Sequence[str] | None = None,
    overlays: Sequence[PromptOverlay] = (),
    overlay_hook: PromptOverlayHook | None = None,
    capabilities: ProfileCapabilities | None = None,
    dialect: PromptDialectSpec | None = None,
) -> tuple[StillIntent, list[Clause]]:
    """Resolve and render a still prompt returning both ``StillIntent`` and structured clauses."""
    del sketch_attached
    ctx = ResolveContext(
        capabilities=capabilities,
        dialect=dialect,
        plate_attached=plate_attached,
        props_attached=props_attached,
        reference_attached=has_character_ref(bound_references),
        pin_character_details=pin_character_details,
        extra_learned_rules=tuple(extra_learned_rules or ()),
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        overlays=overlays,
        overlay_hook=overlay_hook,
        context=ctx,
    )
    lead_char = manifest.shot_character(shot)
    fallback_w = (
        uses_fallback_wardrobe_sheet(lead_char, shot.wardrobe) if lead_char is not None else False
    )
    rendered = render_still_prompt(
        resolved,
        dialect=dialect,
        bound_references=bound_references,
        bound_prop_names=bound_prop_names,
        reference_notation=reference_notation,
        fallback_wardrobe=fallback_w,
        sketch_guidance=sketch_guidance or "",
    )
    intent = resolve_still_intent(
        manifest, shot, overlays=overlays, overlay_hook=overlay_hook, context=ctx
    )
    clauses = [
        Clause(
            text=rendered,
            asserts={Axis.FRAMING: resolved.framing, Axis.FACE: intent.face},
            source="v2_renderer",
        )
    ]
    return intent, clauses


def _humanize_bound_prop_names(
    manifest: Manifest, bound_prop_names: Mapping[str, str] | None
) -> dict[str, str] | None:
    if not bound_prop_names:
        return None
    out: dict[str, str] = {}
    for role, raw in bound_prop_names.items():
        clean = (raw or "").strip()
        prop = manifest.visual_bible.find_prop(clean) if clean else None
        if prop is not None and prop.name:
            out[role] = prop.name
        elif "_" in clean and " " not in clean:
            out[role] = clean.replace("_", " ")
        else:
            out[role] = clean
    return out


def compose_still_prompt_with_intent(
    manifest: Manifest,
    shot: Shot,
    plate_attached: bool = False,
    *,
    props_attached: bool = False,
    reference_notation: str = "prose",
    bound_references: list[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    sketch_attached: bool = False,
    sketch_guidance: str | None = None,
    pin_character_details: bool = True,
    prompt_cue: str | None = None,
    prompt_profile: str | None = None,
    extra_learned_rules: Sequence[str] | None = None,
    dialect: PromptDialectSpec | None = None,
    overlays: Sequence[PromptOverlay] = (),
    overlay_hook: PromptOverlayHook | None = None,
    capabilities: ProfileCapabilities | None = None,
    aspect: str = "16:9",
) -> tuple[str, ResolvedShotIntent]:
    """Compile a shot's still prompt and return ``(rendered_prompt, resolved_intent)``."""
    eff_cue = prompt_cue
    if eff_cue is None and prompt_profile:
        from mvdirector.compat import legacy as _legacy

        pair = _legacy.LEGACY_PROMPT_CUES.get(prompt_profile.strip().lower())
        if pair is not None:
            eff_cue = pair[0]
    eff_refs = list(bound_references) if bound_references else []
    if sketch_attached and "sketch_image" not in eff_refs:
        eff_refs.append("sketch_image")
    eff_sketch_guidance = (
        sketch_guidance if sketch_guidance is not None else (shot.sketch_guidance or "")
    )
    ctx = ResolveContext(
        capabilities=capabilities,
        dialect=dialect,
        plate_attached=plate_attached,
        props_attached=props_attached,
        reference_attached=has_character_ref(eff_refs),
        pin_character_details=pin_character_details,
        extra_learned_rules=tuple(extra_learned_rules or ()),
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        overlays=overlays,
        overlay_hook=overlay_hook,
        context=ctx,
    )
    lead_char = manifest.shot_character(shot)
    fallback_w = (
        uses_fallback_wardrobe_sheet(lead_char, shot.wardrobe) if lead_char is not None else False
    )
    rendered = render_still_prompt(
        resolved,
        dialect=dialect,
        bound_references=eff_refs or None,
        bound_prop_names=_humanize_bound_prop_names(manifest, bound_prop_names),
        reference_notation=reference_notation,
        fallback_wardrobe=fallback_w,
        sketch_guidance=eff_sketch_guidance,
        prompt_cue=eff_cue,
        aspect=aspect,
    )
    return rendered, resolved


def compose_still_prompt(
    manifest: Manifest,
    shot: Shot,
    plate_attached: bool = False,
    *,
    props_attached: bool = False,
    reference_notation: str = "prose",
    bound_references: list[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    sketch_attached: bool = False,
    sketch_guidance: str | None = None,
    pin_character_details: bool = True,
    prompt_cue: str | None = None,
    prompt_profile: str | None = None,
    extra_learned_rules: Sequence[str] | None = None,
    dialect: PromptDialectSpec | None = None,
    overlays: Sequence[PromptOverlay] = (),
    overlay_hook: PromptOverlayHook | None = None,
    capabilities: ProfileCapabilities | None = None,
    aspect: str = "16:9",
) -> str:
    """Compile a shot's still prompt via ``Resolve -> Render``."""
    rendered, _ = compose_still_prompt_with_intent(
        manifest,
        shot,
        plate_attached=plate_attached,
        props_attached=props_attached,
        reference_notation=reference_notation,
        bound_references=bound_references,
        bound_prop_names=bound_prop_names,
        sketch_attached=sketch_attached,
        sketch_guidance=sketch_guidance,
        pin_character_details=pin_character_details,
        prompt_cue=prompt_cue,
        prompt_profile=prompt_profile,
        extra_learned_rules=extra_learned_rules,
        dialect=dialect,
        overlays=overlays,
        overlay_hook=overlay_hook,
        capabilities=capabilities,
        aspect=aspect,
    )
    return rendered


def compose_motion_clauses(
    manifest: Manifest,
    shot: Shot,
    *,
    video_config: VideoConfig | None = None,
    reference_notation: str = "prose",
    has_audio_video: bool = False,
    previz_attached: bool = False,
    bound_references: list[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    pin_character_details: bool = True,
    extra_learned_rules: Sequence[str] | None = None,
    supports_internal_cuts: bool = False,
    max_internal_cuts_per_sec: float = 0.5,
    supports_camera_motion: bool = True,
    overlays: Sequence[PromptOverlay] = (),
    overlay_hook: PromptOverlayHook | None = None,
    capabilities: ProfileCapabilities | None = None,
    dialect: PromptDialectSpec | None = None,
) -> tuple[MotionIntent, list[Clause]]:
    """Resolve and render a motion prompt returning ``MotionIntent`` and structured clauses."""
    del video_config, has_audio_video, max_internal_cuts_per_sec
    from mvdirector.comfy.profiles import ProfileCapabilities

    eff_caps = capabilities or ProfileCapabilities(
        modality="video",
        supports_camera_motion=supports_camera_motion,
        supports_internal_cuts=supports_internal_cuts,
    )
    ctx = ResolveContext(
        capabilities=eff_caps,
        dialect=dialect,
        reference_attached=has_character_ref(bound_references),
        pin_character_details=pin_character_details,
        extra_learned_rules=tuple(extra_learned_rules or ()),
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.VIDEO,
        overlays=overlays,
        overlay_hook=overlay_hook,
        context=ctx,
    )
    rendered = render_motion_prompt(
        resolved,
        dialect=dialect,
        bound_references=bound_references,
        bound_prop_names=bound_prop_names,
        reference_notation=reference_notation,
    )
    intent = MotionIntent(
        cut_mode=CutMode.CUTS if resolved.allow_cuts else CutMode.SINGLE_TAKE,
        camera=(
            CameraMotion.CUTS
            if resolved.allow_cuts
            else _to_legacy_camera_motion(resolved.camera_move, previz=previz_attached)
        ),
        mouth=_to_legacy_mouth_state(resolved.mouth_state),
        framing=resolved.framing,
        raw_motion=resolved.motion_action,
        raw_still=resolved.still_scene,
    )
    clauses = [
        Clause(
            text=rendered,
            asserts={
                Axis.FRAMING: resolved.framing,
                Axis.CAMERA: intent.camera,
                Axis.MOUTH: intent.mouth,
                Axis.CUT_MODE: intent.cut_mode,
            },
            source="v2_renderer",
        )
    ]
    return intent, clauses


def compose_motion_prompt_with_intent(
    manifest: Manifest,
    shot: Shot,
    *,
    video_config: VideoConfig | None = None,
    reference_notation: str = "prose",
    has_audio_video: bool = False,
    previz_attached: bool = False,
    bound_references: list[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    pin_character_details: bool = True,
    prompt_cue: str | None = None,
    prompt_profile: str | None = None,
    extra_learned_rules: Sequence[str] | None = None,
    dialect: PromptDialectSpec | None = None,
    supports_internal_cuts: bool = False,
    max_internal_cuts_per_sec: float = 0.5,
    supports_camera_motion: bool = True,
    overlays: Sequence[PromptOverlay] = (),
    overlay_hook: PromptOverlayHook | None = None,
    capabilities: ProfileCapabilities | None = None,
) -> tuple[str, ResolvedShotIntent]:
    """Compile a shot's motion prompt and return ``(rendered_prompt, resolved_intent)``."""
    del max_internal_cuts_per_sec
    from mvdirector.comfy.profiles import ProfileCapabilities

    eff_cue = prompt_cue
    if eff_cue is None and prompt_profile:
        from mvdirector.compat import legacy as _legacy

        pair = _legacy.LEGACY_PROMPT_CUES.get(prompt_profile.strip().lower())
        if pair is not None:
            eff_cue = pair[1]
    eff_refs = list(bound_references) if bound_references else []
    if previz_attached and "previz_video" not in eff_refs:
        eff_refs.append("previz_video")

    eff_caps = capabilities or ProfileCapabilities(
        modality="video",
        supports_camera_motion=supports_camera_motion,
        supports_internal_cuts=supports_internal_cuts,
    )
    ctx = ResolveContext(
        capabilities=eff_caps,
        dialect=dialect,
        reference_attached=has_character_ref(eff_refs),
        pin_character_details=pin_character_details,
        extra_learned_rules=tuple(extra_learned_rules or ()),
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.VIDEO,
        overlays=overlays,
        overlay_hook=overlay_hook,
        context=ctx,
    )
    rendered = render_motion_prompt(
        resolved,
        dialect=dialect,
        bound_references=eff_refs or None,
        bound_prop_names=_humanize_bound_prop_names(manifest, bound_prop_names),
        reference_notation=reference_notation,
        has_audio_video=has_audio_video,
        include_lyrics=bool(video_config and video_config.motion_include_lyrics),
        single_take=True if video_config is None else bool(video_config.motion_single_take),
        prompt_cue=eff_cue,
    )
    return rendered, resolved


def compose_motion_prompt(
    manifest: Manifest,
    shot: Shot,
    *,
    video_config: VideoConfig | None = None,
    reference_notation: str = "prose",
    has_audio_video: bool = False,
    previz_attached: bool = False,
    bound_references: list[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    pin_character_details: bool = True,
    prompt_cue: str | None = None,
    prompt_profile: str | None = None,
    extra_learned_rules: Sequence[str] | None = None,
    dialect: PromptDialectSpec | None = None,
    supports_internal_cuts: bool = False,
    max_internal_cuts_per_sec: float = 0.5,
    supports_camera_motion: bool = True,
    overlays: Sequence[PromptOverlay] = (),
    overlay_hook: PromptOverlayHook | None = None,
    capabilities: ProfileCapabilities | None = None,
) -> str:
    """Compile a shot's motion prompt via ``Resolve -> Render``."""
    rendered, _ = compose_motion_prompt_with_intent(
        manifest,
        shot,
        video_config=video_config,
        reference_notation=reference_notation,
        has_audio_video=has_audio_video,
        previz_attached=previz_attached,
        bound_references=bound_references,
        bound_prop_names=bound_prop_names,
        pin_character_details=pin_character_details,
        prompt_cue=prompt_cue,
        prompt_profile=prompt_profile,
        extra_learned_rules=extra_learned_rules,
        dialect=dialect,
        supports_internal_cuts=supports_internal_cuts,
        max_internal_cuts_per_sec=max_internal_cuts_per_sec,
        supports_camera_motion=supports_camera_motion,
        overlays=overlays,
        overlay_hook=overlay_hook,
        capabilities=capabilities,
    )
    return rendered


def compose_end_frame_prompt(
    manifest: Manifest,
    shot: Shot,
    *,
    dialect: PromptDialectSpec | None = None,
    capabilities: ProfileCapabilities | None = None,
    bound_references: Sequence[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    reference_notation: str | None = None,
    overlays: Sequence[PromptOverlay] = (),
    overlay_hook: PromptOverlayHook | None = None,
) -> str:
    """Compile a coherent end-frame still prompt for first-last-frame video workflows."""
    ctx = ResolveContext(
        capabilities=capabilities,
        dialect=dialect,
        reference_attached=has_character_ref(bound_references),
    )
    resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.VIDEO,
        overlays=overlays,
        overlay_hook=overlay_hook,
        context=ctx,
    )
    return render_end_frame_prompt(
        resolved,
        dialect=dialect,
        bound_references=bound_references,
        bound_prop_names=_humanize_bound_prop_names(manifest, bound_prop_names),
        reference_notation=reference_notation,
        locomotion=is_locomotion_shot(shot),
    )


def compile_shot_prompts(
    manifest: Manifest,
    shot: Shot,
    *,
    overlays: Sequence[PromptOverlay] = (),
    overlay_hook: PromptOverlayHook | None = None,
    context: ResolveContext | None = None,
    dialect: PromptDialectSpec | None = None,
    bound_references: Sequence[str] | None = None,
    bound_prop_names: Mapping[str, str] | None = None,
    reference_notation: str = "prose",
    aspect: str = "16:9",
) -> tuple[ResolvedShotIntent, str, str]:
    """Unified single-call entrypoint returning ``(resolved, still_prompt, motion_prompt)``."""
    ctx = context or ResolveContext(
        dialect=dialect,
        reference_attached=has_character_ref(bound_references),
    )
    still_resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.STILL,
        overlays=overlays,
        overlay_hook=overlay_hook,
        context=ctx,
    )
    video_resolved = resolve_shot_intent(
        manifest,
        shot,
        kind=AssetKind.VIDEO,
        overlays=overlays,
        overlay_hook=overlay_hook,
        context=ctx,
    )
    still_p = render_still_prompt(
        still_resolved,
        dialect=dialect or ctx.dialect,
        bound_references=bound_references,
        bound_prop_names=bound_prop_names,
        reference_notation=reference_notation,
        aspect=aspect,
    )
    motion_p = render_motion_prompt(
        video_resolved,
        dialect=dialect or ctx.dialect,
        bound_references=bound_references,
        bound_prop_names=bound_prop_names,
        reference_notation=reference_notation,
    )
    return video_resolved, still_p, motion_p


# =============================================================================
# Lightweight Semantic Queries (Preferring Typed ShotSpec / VisualBible Fields)
# =============================================================================


def is_rear_view_prompt(text: str) -> bool:
    raw = text or ""
    if _OTS_RE.search(raw) and _OTS_FRONTAL_TARGET_RE.search(raw):
        return False
    return bool(_REAR_VIEW_PROMPT_RE.search(raw))


_BG_SILHOUETTE_RE = re.compile(
    r"(?:"
    r"\b(?:doorway|archway|window|skyline|cityscape|building|buildings|tree|trees|treeline|"
    r"forest|mountain|mountains|hill|hills|ridge|bridge|tower|church|roof|rooftop|castle|"
    r"fence|gate)\s+silhouettes?\b|"
    r"\bsurrounded\s+by\s+(?:[\w-]+\s+){0,6}silhouettes?\b|"
    r"\b(?:crowd|audience|background|rows\s+of|sea\s+of)\s+(?:[\w-]+\s+){0,5}silhouettes?\b|"
    r"\bdistant\s+(?:[\w-]+\s+){0,2}silhouettes\b|"
    r"\bsilhouettes?\s+(?:[\w-]+\s+){0,3}(?:stand|standing|sit|sitting|move|moving|sway|swaying|"
    r"stretch\s+far\s+behind|surround\s+(?:her|him|them)|behind\s+(?:her|him|them|the)|"
    r"in\s+the\s+background|in\s+the\s+distance)\b"
    r")",
    re.IGNORECASE,
)


def is_silhouette_prompt(text: str) -> bool:
    raw = text or ""
    if "silhouette" not in raw.lower():
        return False
    # Ignore prompts where silhouettes only describe background crowd figures or architecture.
    stripped = _BG_SILHOUETTE_RE.sub("", raw)
    return "silhouette" in stripped.lower()


def is_profile_view_prompt(text: str) -> bool:
    low = (text or "").lower()
    return "side profile" in low or "in profile" in low or "profile view" in low


_THREE_QUARTER_RE = re.compile(
    r"\b(?:three[- ]quarter|3/4\s+(?:view|angle|portrait|profile|front|shot|turn|framing))\b",
    re.IGNORECASE,
)


def is_three_quarter_view_prompt(text: str) -> bool:
    return bool(_THREE_QUARTER_RE.search(text or ""))


# Structural mask for non-anatomical compound nouns using body-part words (hyphenated
# compounds like hand-carved / cat's-eye / palm-sized, timepiece hands, and botanical palms).
_INANIMATE_BODY_COMPOUND_RE = re.compile(
    r"\b(?:"
    r"(?:clock|watch|hour|minute|second)(?:['\u2019]s)?\s+hands?"
    r"|hands?\s+of\s+(?:a|an|the)\s+(?:clock|watch)"
    r"|(?:first|second)[- ]hand"
    r"|(?:hand|finger)-[a-z]+"
    r"|[a-z]+(?:['\u2019]s)?-eyes?"
    r"|hook-and-eye"
    r"|palm(?:-[a-z]+|\s+(?:trees?|fronds?|leaves|leaf))"
    r")\b",
    re.IGNORECASE,
)


def strip_inanimate_body_part_compounds(text: str) -> str:
    """Mask structural non-anatomical compound nouns using body-part words."""
    if not text:
        return ""
    return _INANIMATE_BODY_COMPOUND_RE.sub(" ", text)


_HANDS_DETAIL_PROMPT_RE = re.compile(
    r"\b(?:hands[- ]only|hands\s+close[- ]?up|focused\s+on\s+hands|gloved\s+fingers|"
    r"(?:close[- ]?up|macro|tight\s+detail|tight\s+view|close\s+view|tight\s+framing|"
    r"close\s+framing|detail\s+(?:shot|insert))\s+"
    r"(?:(?:macro|shot|insert)\s+)?(?:of|on)\s+(?:[\w'-]+\s+){0,3}"
    r"(?:hands?|fingers?|fingertips?|knuckles?))\b",
    re.IGNORECASE,
)
_HANDS_SUBJECT_RE = re.compile(r"\b(?:hands?|fingers?)\b", re.IGNORECASE)
_FACE_EXCLUDED_RE = re.compile(
    r"\b(?:no\s+face(?:\s+visible)?|face\s+(?:out\s+of\s+frame|not\s+visible|unseen|hidden)|"
    r"eyes?\s+(?:unseen|out\s+of\s+frame|not\s+visible))\b",
    re.IGNORECASE,
)
_FACE_PRIMARY_RE = re.compile(
    r"\b(?:close[- ]?up|tight\s+view|close\s+view|tight\s+framing|close\s+framing)\s+(?:of|on)\s+"
    r"(?:the\s+)?(?:[\w'-]+\s+){0,2}(?:face|eyes?|torso|chest|shoulders?)\b",
    re.IGNORECASE,
)


_HANDS_SUBJECT_LEAD_RE = re.compile(
    r"^\s*(?:the\s+)?(?:[A-Za-z][\w'-]*\s+){0,2}"
    r"(?:[A-Za-z][\w'-]*'s|his|her|their|two|bare|weathered|gloved|ringed|calloused|trembling)\s+"
    r"(?:(?:[A-Za-z-]+)\s+){0,2}"
    r"(?:hands?|fingers?|fingertips?|knuckles?|palms?|wrists?)\b",
    re.IGNORECASE,
)
_HANDS_LEAD_FACE_CUE_RE = re.compile(
    r"\b(?:face|faces|eyes?|eyebrows?|brows?|eyelashes?|nose|lips?|mouth|chin|cheeks?|"
    r"jawline|jaw|beard|mustache|gaze|gazing|stare|staring|expression|smil(?:e|es|ing)|"
    r"grin(?:s|ning)?|portrait|head[\s-]+and[\s-]+shoulders)\b",
    re.IGNORECASE,
)


def is_hands_detail_prompt(text: str) -> bool:
    raw = text or ""
    if _FACE_PRIMARY_RE.search(raw):
        return False
    masked = _INANIMATE_BODY_COMPOUND_RE.sub(" ", raw)
    if _HANDS_DETAIL_PROMPT_RE.search(masked):
        return True
    if _HANDS_SUBJECT_LEAD_RE.search(masked) and not _HANDS_LEAD_FACE_CUE_RE.search(masked):
        return True
    return bool(_HANDS_SUBJECT_RE.search(masked) and _FACE_EXCLUDED_RE.search(raw))


def is_face_obscured_prompt(text: str) -> bool:
    low = (text or "").lower()
    return any(
        k in low
        for k in (
            "face obscured",
            "face partially obscured",
            "face hidden",
            "face buried",
            "wearing a mask",
            "eyes hidden",
            "head resting down on",
            "head resting on her folded",
            "head resting on his folded",
            "head resting on their folded",
            "palms rest gently over",
            "palms over her closed eyes",
            "palms over his closed eyes",
            "hands covering her face",
            "hands covering his face",
            "hands over her face",
            "hands over his face",
        )
    )


_OVERHEAD_CAMERA_RE = re.compile(
    r"(?:"
    r"\b(?:top[- ]down|bird['’]?s[- ]eye)\b|"
    r"\boverhead\s+(?:wide|shot|view|angle|camera|framing|frame|perspective|establishing)\b|"
    r"\bcamera\s+(?:is\s+)?(?:positioned\s+|mounted\s+|placed\s+|angled\s+)?(?:directly\s+)?above\b"
    r")",
    re.IGNORECASE,
)


def is_overhead_wide_prompt(text: str) -> bool:
    return bool(_OVERHEAD_CAMERA_RE.search(text or ""))


def is_macro_detail_prompt(text: str) -> bool:
    low = (text or "").lower()
    return any(k in low for k in ("macro", "extreme close-up", "tight detail", "close-up insert"))


_WIDE_FRAMING_RE = re.compile(
    r"\b(?:"
    r"(?:one[- ]point(?:\s+perspective)?|symmetrical(?:\s+one[- ]point)?|low[- ]angle|"
    r"high[- ]angle|overhead|static|locked[- ]off|extreme|high\s+oblique|elevated)\s+wide\b|"
    r"wide,\s+(?:elevated|symmetrical|low|high|eye[- ]level|aerial|"
    r"overhead|oblique|static|locked)\b|"
    r"aerial[- ]height\s+view|"
    r"wide[- ]angle\s+(?:shot|view|architectural|framing|frame)|"
    r"wide\s+(?:shot|establishing|view|architectural|frontal|low[- ]angle|"
    r"high[- ]angle|eye[- ]level|frame)|"
    r"establishing\s+(?:shot|view|wide)|"
    r"(?:vast\s+)?panoramic\s+(?:vista|view|shot)|"
    r"bird['’]?s[- ]eye(?:\s+(?:view|shot))?|"
    r"top[- ]down\s+(?:wide|view|shot)|"
    r"full[- ]body|full[- ]length|head[- ]to[- ]toe|"
    r"(?:extreme\s+)?long\s+shot"
    r")\b",
    re.IGNORECASE,
)


def is_wide_framing_prompt(text: str) -> bool:
    return bool(_WIDE_FRAMING_RE.search(text or ""))


_FOREGROUND_SUBJECT_RE = re.compile(
    r"(?:\b(?:singer|vocalist|performer|musician|guitarist|violinist|band|character|dancer|"
    r"she|he|they)\b[^.;!?]{0,48}\bin\s+the\s+(?:near\s+)?foreground\b|"
    r"\bin\s+the\s+(?:near\s+)?foreground\b[^.;!?]{0,48}\b(?:singer|vocalist|performer|musician|"
    r"guitarist|violinist|band|character|dancer)\b)",
    re.IGNORECASE,
)
_DISTANT_SUBJECT_RE = re.compile(
    r"\b(?:"
    r"(?:solitary\s+)?(?:tiny|small|distant|lone)\s+(?:[\w-]+\s+){0,2}"
    r"(?:figure|person|woman|man|singer|vocalist|performer|musician|student|silhouette)|"
    r"(?:small|tiny)\s+in\s+(?:the\s+)?(?:frame|far\s+background|background|distance)|"
    r"dwarfed\s+by|"
    r"distant\s+wide|"
    r"far\s+in\s+the\s+background|"
    r"far\s+distance|"
    r"in\s+the\s+distance|"
    r"far\s+away"
    r")\b",
    re.IGNORECASE,
)


def is_distant_subject_prompt(text: str) -> bool:
    raw = text or ""
    if not raw or _FOREGROUND_SUBJECT_RE.search(raw):
        return False
    return bool(_DISTANT_SUBJECT_RE.search(raw))


def has_unnegated_face_focus(text: str) -> bool:
    low = (text or "").lower()
    return any(k in low for k in ("face clearly visible", "close-up of face", "portrait of")) and (
        not is_rear_view_prompt(low) and not is_silhouette_prompt(low)
    )


_STYLIZED_STYLE_TERMS: tuple[str, ...] = (
    "anime",
    "cel animation",
    "cartoon",
    "chibi",
    "stylized 2d",
    "hand-painted",
    "puppet",
    "claymation",
    "stop-motion",
    "comic book",
    "manga",
    "3d animation",
    "marionette",
    "figurine",
    "felt doll",
)
_STYLIZED_CHAR_TERMS: tuple[str, ...] = (
    "puppet",
    "marionette",
    "felt doll",
    "clay figure",
    "claymation",
    "stop-motion",
    "button eyes",
    "stitched felt",
    "chibi",
    "anime character",
    "cartoon character",
    "plush creature",
    "stylized figurine",
)


def has_stylized_proportions(style: str, character_text: str = "") -> bool:
    style_low = (style or "").lower()
    if any(k in style_low for k in _STYLIZED_STYLE_TERMS):
        return True
    char_low = (character_text or "").lower()
    return any(k in char_low for k in _STYLIZED_CHAR_TERMS)


def requests_headroom(style: str, rules: Sequence[str], shot_prompt: str = "") -> bool:
    combined = " ".join([style, *rules, shot_prompt]).lower()
    return any(k in combined for k in ("headroom", "tall hat", "crown", "tiara", "antlers"))


def shot_prompt_hides_mouth(shot: Shot) -> bool:
    if shot.spec is not None:
        if shot.spec.face_visibility in (
            FaceVisibilityMode.REAR,
            FaceVisibilityMode.SILHOUETTE,
            FaceVisibilityMode.OBSCURED,
            FaceVisibilityMode.HANDS_DETAIL,
            FaceVisibilityMode.NONE,
        ):
            return True
        if shot.spec.mouth_state is MouthStateMode.CLOSED:
            return True
    text = (shot.still.prompt_override or shot.still_prompt or "").strip()
    return (
        is_rear_view_prompt(text)
        or is_silhouette_prompt(text)
        or is_hands_detail_prompt(text)
        or is_face_obscured_prompt(text)
    )


_ENV_HUM_RE = re.compile(
    r"\b(?:neon|sign|lamp|bulb|fridge|refrigerator|transformer|engine|motor|generator|"
    r"fan|machine|vent|fluorescent|wire|line|city|street|traffic|crowd)\s+hums?\b",
    re.IGNORECASE,
)
_CLOSED_MOUTH_HUM_RE = re.compile(
    r"\b(?:"
    r"hum(?:s|ming)?|"
    r"closed[- ]mouth|"
    r"mouth\s+(?:gently\s+|softly\s+|firmly\s+)?(?:closed|shut)|"
    r"(?:closed|sealed)\s+lips|"
    r"lips\s+(?:gently\s+|softly\s+|firmly\s+|pressed\s+)?(?:closed|shut|sealed)|"
    r"catch(?:es|ing)?\s+(?:his|her|their)\s+breath\s+between\s+phrases?"
    r")\b",
    re.IGNORECASE,
)


def is_closed_mouth_hum_motion(motion_text: str) -> bool:
    cleaned = _ENV_HUM_RE.sub("", motion_text or "")
    return bool(_CLOSED_MOUTH_HUM_RE.search(cleaned))


def has_camera_or_subject_travel(motion_text: str) -> bool:
    cleaned = motion_text or ""
    if not cleaned:
        return False
    for match in _TRAVEL_MOTION_RE.finditer(cleaned):
        if not _is_non_locomotion_match(cleaned, match):
            return True
    return False


_HIGH_DRIFT_LOCOMOTION_RE = re.compile(
    r"\b(?:walk(?:s|ing)?|run(?:s|ning)?|sprint(?:s|ing)?|strid(?:e|es|ing)|"
    r"climb(?:s|ing)?|descend(?:s|ing)?|ascend(?:s|ing)?|leap(?:s|ing)?|"
    r"jump(?:s|ing)?|stroll(?:s|ing)?|track(?:s|ing)?|orbit(?:s|ing)?|crane)\b",
    re.IGNORECASE,
)


def _effective_motion_text(shot: Shot) -> str:
    sp = shot.spec.motion_action if shot.spec is not None else ""
    return (shot.video.prompt_override or sp or shot.motion_prompt or "").strip()


def is_locomotion_text(motion_text: str) -> bool:
    """True when ``motion_text`` describes subject or camera travel."""
    cleaned = motion_text or ""
    if not cleaned:
        return False
    if has_camera_or_subject_travel(cleaned):
        return True
    return any(
        not _is_non_locomotion_match(cleaned, m)
        for m in _HIGH_DRIFT_LOCOMOTION_RE.finditer(cleaned)
    )


def is_locomotion_shot(shot: Shot) -> bool:
    """True when ``shot`` depicts spatial subject locomotion or dance travel."""
    if shot.video_role is VideoRole.DANCE_SEQUENCE:
        return True
    mt, sp = _effective_motion_text(shot), shot.spec
    if (
        sp is not None
        and sp.subject_locomotion is not None
        and not (shot.video.prompt_override or "").strip()
    ):
        return sp.subject_locomotion == "traveling"
    raw_s = shot.still.prompt_override or (sp.still_scene if sp else "") or shot.still_prompt
    facts = current_motion_facts(sp, still_scene=(raw_s or "").strip(), motion_action=mt)
    if facts is not None and facts.travel is not None:
        return facts.travel is SubjectTravel.TRAVELS
    return is_locomotion_text(mt)


def is_locked_off_non_locomotion_shot(shot: Shot) -> bool:
    """True only for locked-off, non-lipsync, non-locomotion ambient shots."""
    if (
        shot.type is ShotType.LIPSYNC
        or shot.requires_audio_input
        or is_locomotion_shot(shot)
        or (shot.driving_video or "").strip()
        or shot.camera_path_zoom is not None
    ):
        return False
    ov, sp = shot.video.retry_override, shot.spec
    cam = ov.camera_move if (ov and ov.camera_move) else (sp.camera_move if sp else None)
    if cam is not None and cam is not CameraMove.STATIC:
        return False
    if (
        cam is CameraMove.STATIC
        and sp is not None
        and sp.subject_locomotion in ("stationary", "in_place")
        and not (shot.video.prompt_override or "").strip()
    ):
        from mvdirector.planning.resolver import find_camera_move_matches

        return not find_camera_move_matches(
            _effective_motion_text(shot), include_static=False, include_negated=False
        )
    return not has_camera_or_subject_travel(_effective_motion_text(shot))


MIN_AUTO_FLF2V_SECONDS = 1.5


def is_high_drift_flf2v_candidate(shot: Shot) -> bool:
    if shot.duration < MIN_AUTO_FLF2V_SECONDS - 1e-6:
        return False
    if shot.type is not ShotType.PERFORMANCE:
        return False
    if shot.framing is Framing.WIDE:
        return True
    if shot.spec is not None and shot.spec.face_visibility is FaceVisibilityMode.REAR:
        return True
    still_text = (shot.still.prompt_override or shot.still_prompt or "").strip()
    if is_rear_view_prompt(still_text):
        return True
    if shot.spec is not None and shot.spec.camera_move in (
        CameraMove.ORBIT,
        CameraMove.CRANE_RISE,
        CameraMove.CRANE_DROP,
        CameraMove.TRACK_LATERAL,
    ):
        return True
    if (
        shot.spec is not None
        and shot.spec.subject_locomotion is not None
        and not (shot.video.prompt_override or "").strip()
    ):
        return shot.spec.subject_locomotion == "traveling"
    return bool(_HIGH_DRIFT_LOCOMOTION_RE.search(_effective_motion_text(shot)))


_SOMBER_MOOD_RE = re.compile(
    r"\b(?:somber|grave|grief|mournful|weeping|haunted|sorrow|solemn|melanchol\w+|tragic|"
    r"resolute|urgent|defian(?:t|ce)|angry|furious|fierce|grim|bleak|brooding|stoic|tense|"
    r"weighted(?!\s+(?:vests?|blankets?|bags?|ropes?|chains?|bars?|sacks?|nets?|balls?|hems?))|"
    r"gravitas|(?<!zero[\s-])(?<!anti[\s-])(?<!low[\s-])gravity(?![\s-]*(?:defying|-free)))\b",
    re.IGNORECASE,
)
_UPBEAT_MOOD_RE = re.compile(
    r"\b(?:euphoric|joyful|joy|playful|bubblegum|comedic|upbeat|happy|cheerful|celebratory|jubilant)\b",
    re.IGNORECASE,
)
_NEGATED_UPBEAT_RE = re.compile(
    r"\b(?:no|without|never|not)\s+(?:(?:a|an|the|any|even|much|real|true|hint\s+of|trace\s+of)\s+){0,2}"
    r"(?:joy|joyful|happy|happiness|cheerful|euphoric|jubilant|celebratory|playful|upbeat|"
    r"smiling|smiles?|grins?|grinning|laughing)\b",
    re.IGNORECASE,
)
_SMILE_RE = re.compile(
    r"\b(?:smil(?:e[ds]?|ing)|grin(?:s|ned|ning)?)\b",
    re.IGNORECASE,
)
_SMILE_CLAUSE_BREAKS = str.maketrans({ch: "\n" for ch in ".!?;,\n"})
_SMILE_NEGATION_WORDS: frozenset[str] = frozenset(
    {"no", "not", "never", "without", "cannot", "non"}
)
# Coordinating conjunctions end a negator's scope like punctuation does ("never looks away and
# smiles"); "back" negates only a smile within a few words ("fights back a faint smile").
_SMILE_SCOPE_BREAK_WORDS: frozenset[str] = frozenset({"and", "but", "then", "while", "yet"})
_SMILE_BACK_WINDOW = 3
_SMILE_NON_EXPRESSION_SUFFIXES: frozenset[str] = frozenset({"free", "less", "line", "lines"})


def has_intended_smile_cue(text: str) -> bool:
    """Minimal legacy prose fallback for unnegated smile/grin cues.

    Typed ``ShotSpec.smile_intended`` is the authoritative mechanism for planner-generated
    shots. This fallback exists only for legacy or manually authored shots where
    ``smile_intended is None`` and is evaluated per field so negation cannot bleed across fields.
    """
    if not text or not _SMILE_RE.search(text):
        return False
    normalized = (
        text.lower()
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("-", " ")
        .replace("\u2013", " ")
        .replace("\u2014", " ")
    )
    for clause in normalized.translate(_SMILE_CLAUSE_BREAKS).split("\n"):
        if not _SMILE_RE.search(clause):
            continue
        words = [w for raw in clause.split() if (w := raw.strip("':()\"[]{}*\u201c\u201d"))]
        negated = False
        back_at: int | None = None
        for idx, word in enumerate(words):
            if word in _SMILE_SCOPE_BREAK_WORDS:
                negated, back_at = False, None
                continue
            if word in _SMILE_NEGATION_WORDS or word.endswith("n't") or word.startswith("suppress"):
                negated = True
                continue
            if word == "back":
                back_at = idx
                continue
            if not _SMILE_RE.search(word):
                continue
            next_word = words[idx + 1] if idx + 1 < len(words) else ""
            if next_word in _SMILE_NON_EXPRESSION_SUFFIXES:
                continue
            if negated or (back_at is not None and idx - back_at <= _SMILE_BACK_WINDOW):
                continue
            return True
    return False


def resolve_somber_vocal_mood(
    manifest: Manifest,
    shot: Shot,
    *,
    smile_intended: bool | None = None,
    still_text: str | None = None,
    motion_text: str | None = None,
) -> tuple[bool, str]:
    """Resolve whether a shot carries a somber vocal mood and the winning source.

    Precedence:
    1. Explicit typed ``smile_intended`` (authoritative: True -> False, False -> True).
    2. Minimal per-field legacy smile-cue fallback over effective still or motion prose
       (used only when ``smile_intended is None``).
    3. Matching section beat emotion via ``VisualBible.find_section_beat`` (exact/base first,
       substring fallback only when ``find_section_beat`` returns None).
    4. Song interpretation tone + shot section.
    """
    if smile_intended is True:
        return False, "shot.spec.smile_intended"
    if smile_intended is False:
        return True, "shot.spec.smile_intended"

    raw_still = (
        shot.raw_override.still
        if (shot.raw_override is not None and shot.raw_override.bypass_structured_render)
        else None
    )
    raw_motion = (
        shot.raw_override.motion
        if (shot.raw_override is not None and shot.raw_override.bypass_structured_render)
        else None
    )
    eff_still = (
        still_text
        if still_text is not None
        else (
            (raw_still or "").strip()
            or (shot.still.prompt_override or "").strip()
            or (shot.spec.still_scene.strip() if shot.spec is not None else "")
            or (shot.still_prompt or "").strip()
        )
    )
    eff_motion = (
        motion_text
        if motion_text is not None
        else (
            (raw_motion or "").strip()
            or (shot.video.prompt_override or "").strip()
            or (shot.spec.motion_action.strip() if shot.spec is not None else "")
            or (shot.motion_prompt or "").strip()
        )
    )
    if has_intended_smile_cue(eff_still) or has_intended_smile_cue(eff_motion):
        return False, "shot.prose.smile_cue"

    interp = manifest.visual_bible.interpretation
    sec_norm = (shot.section or "").strip().lower()
    if interp is not None and sec_norm and interp.section_beats:
        beat = manifest.visual_bible.find_section_beat(shot.section)
        beats_to_check = (
            [beat]
            if beat is not None
            else [
                b
                for b in interp.section_beats
                if (b_sec := (b.section or "").strip().lower())
                and (b_sec in sec_norm or sec_norm in b_sec)
            ]
        )
        for cand in beats_to_check:
            emo_clean = _NEGATED_UPBEAT_RE.sub("", cand.emotion or "")
            if _UPBEAT_MOOD_RE.search(emo_clean):
                return False, "section_beat"
            if _SOMBER_MOOD_RE.search(emo_clean):
                return True, "section_beat"

    mood_parts: list[str] = [shot.section or ""]
    if interp is not None:
        tone_clean = _NEGATED_UPBEAT_RE.sub("", interp.tone or "")
        if _UPBEAT_MOOD_RE.search(tone_clean):
            return False, "interpretation.tone"
        mood_parts.append(tone_clean)
    if _SOMBER_MOOD_RE.search(" ".join(mood_parts)):
        return True, "interpretation.tone"
    vd = shot.vocal_dynamics
    if (
        vd is not None
        and vd.minor_key_somber
        and effective_vocal_effort_tier(vd, shot.intensity) == "belt_peak"
    ):
        return True, "vocal_dynamics.minor_key_peak"
    return False, "default"


def is_somber_vocal_mood(manifest: Manifest, shot: Shot) -> bool:
    somber, _ = resolve_somber_vocal_mood(
        manifest,
        shot,
        smile_intended=shot.spec.smile_intended if shot.spec is not None else None,
    )
    return somber


_NEGATED_FRAMING_RE = re.compile(
    r"\b(?:not|rather\s+than|instead\s+of|never)\s+(?:a\s+|an\s+)?"
    r"(?:extreme\s+close[- ]?up|close[- ]?up|medium[- ]close(?:[- ]?up)?|"
    r"chest[- ]?up|head[- ]and[- ]shoulders|medium(?:\s+(?:shot|view|framing))?|"
    r"waist[- ]?up|hips[- ]?up|wide(?:\s+(?:shot|view|establishing|framing))?|full[- ]body)\b",
    re.IGNORECASE,
)
_FRAMING_PATTERNS: tuple[tuple[Framing, re.Pattern[str]], ...] = (
    (
        Framing.MEDIUM_CLOSE,
        re.compile(
            r"\b(?:medium[- ]close(?:[- ]?up)?|medium\s+close[- ]?up|medium\s+close\b|"
            r"chest[- ]up|from\s+the\s+chest\s+up|bust[- ]up|"
            r"head[- ]and[- ]shoulders|head\s+to\s+(?:her|his|their)\s+collarbone)\b",
            re.IGNORECASE,
        ),
    ),
    (
        Framing.CLOSE_UP,
        re.compile(
            r"\b(?:extreme\s+close[- ]?up|close[- ]?up|macro|tight\s+portrait|"
            r"detail\s+(?:shot|insert)|insert\s+shot|insert\s+of)\b",
            re.IGNORECASE,
        ),
    ),
    (
        Framing.WIDE,
        _WIDE_FRAMING_RE,
    ),
    (
        Framing.MEDIUM,
        re.compile(
            r"\b(?:medium\s+(?:shot|view|framing)|mid[- ]shot|waist[- ]up|"
            r"from\s+the\s+waist\s+up|hips[- ]up)\b",
            re.IGNORECASE,
        ),
    ),
)


def infer_opening_framing(text: str) -> Framing | None:
    cleaned = _NEGATED_FRAMING_RE.sub(" ", text or "")
    best_pos: int | None = None
    best_framing: Framing | None = None
    for framing, pat in _FRAMING_PATTERNS:
        match = pat.search(cleaned)
        if match is not None and (best_pos is None or match.start() < best_pos):
            best_pos = match.start()
            best_framing = framing
    if best_framing is not None:
        return best_framing
    if is_distant_subject_prompt(cleaned):
        return Framing.WIDE
    return None


def effective_shot_framing(
    shot: Shot,
    primary_text: str,
    *,
    secondary_text: str = "",
    non_portrait_performance: bool = False,
) -> Framing:
    del non_portrait_performance
    declared = (
        shot.framing or (shot.spec.framing if shot.spec is not None else None) or Framing.MEDIUM
    )
    if declared is Framing.WIDE:
        return Framing.WIDE
    inferred = infer_opening_framing(primary_text) or infer_opening_framing(secondary_text)
    if inferred is not None:
        return inferred
    return declared


def has_quoted_diegetic_text(text: str) -> bool:
    return bool(_QUOTED_DIEGETIC_TEXT_RE.search(text or ""))


_EXCLUSION_TEXT_LOGO_RE = re.compile(
    r"\b(?:text|logos?|letters?|lettering|words?|signage|captions?|subtitles?|typography)\b",
    re.IGNORECASE,
)
_RULE_TEXT_LOGO_RE = re.compile(
    r"(?:\b(?:no|avoid|never|forbid|without|zero)\s+(?:[\w/-]+\s+){0,2}"
    r"(?:text|logos?|letters?|lettering|words?|signage|captions?|subtitles?|typography)\b|"
    r"\btext\s+overlay\b)",
    re.IGNORECASE,
)


def forbids_text_or_logo(exclusions: Sequence[str], rules: Sequence[str]) -> bool:
    if any(_EXCLUSION_TEXT_LOGO_RE.search(item or "") for item in exclusions):
        return True
    return any(_RULE_TEXT_LOGO_RE.search(rule or "") for rule in rules)


def _prop_search_terms(prop_name: str, prop_id: str) -> tuple[list[str], str | None]:
    terms: list[str] = []
    for raw in (prop_name, prop_id.replace("_", " ")):
        clean = raw.strip().lower()
        if clean and clean not in terms:
            terms.append(clean)
    head = terms[0].split()[-1] if terms and len(terms[0].split()) > 1 else None
    return terms, head


_PROP_DIRECT_NEG_RE = re.compile(
    r"\b(?:no|without|missing|absent)\s+(?:intact\s+|whole\s+|visible\s+|any\s+)?",
    re.IGNORECASE,
)
_PROP_EXTRA_NEG_RE = re.compile(r"\bno\s+(?:extra|duplicate|additional|second|other)\b", re.I)
_PROP_DESTROYED_RE = re.compile(
    r"\b(?:shattered|smashed|destroyed|burned\s+to\s+ash(?:es)?|burnt\s+to\s+ash(?:es)?|"
    r"reduced\s+to\s+(?:ash(?:es)?|splinters|debris|shards)|completely\s+(?:shattered|smashed|destroyed))\b",
    re.IGNORECASE,
)
_WOOD_REMAINS_RE = re.compile(
    r"\bonly\s+(?:scattered\s+)?(?:splintered\s+wood|broken\s+timber|wood\s+splinters|sawdust)\b",
    re.IGNORECASE,
)
_WOOD_PROP_RE = re.compile(r"\b(?:wood|wooden|oak|pine|timber|crate|chest|box)\b", re.IGNORECASE)


def is_prop_excluded_or_destroyed(prop_name: str, prop_id: str, prompt_text: str) -> bool:
    low = (prompt_text or "").lower()
    if not low:
        return False
    terms, head = _prop_search_terms(prop_name, prop_id)
    if _WOOD_REMAINS_RE.search(low) and any(_WOOD_PROP_RE.search(t) for t in terms):
        return True
    for term in (*terms, *([head] if head else [])):
        if not term:
            continue
        esc = re.escape(term)
        # Direct negation of the prop itself (not "no people around <prop>" or "no extra <prop>").
        for m in re.finditer(
            rf"\b(?:no|without|missing)\s+(?:(?:intact|whole|visible|any|a|an|the)\s+){{0,3}}{esc}s?\b",
            low,
        ):
            if not _PROP_EXTRA_NEG_RE.search(m.group(0)):
                return True
        # Destroyed state attached directly to the prop in the same sub-clause.
        for clause in re.split(r"[.;!?]+|\b(?:where|while|beside|whereas)\b", low):
            if re.search(rf"\b{esc}s?\b", clause) and _PROP_DESTROYED_RE.search(clause):
                return True
    return False


# =============================================================================
# Hygiene, Rules, Exclusions & Negative Prompt Utilities
# =============================================================================


_BEDDING_FURNITURE_CLAUSE_RE = re.compile(
    r"(?:,\s*|\band\s+|\bwith\s+)?(?:(?:sitting|seated|lying|resting|leaning|tucked|wrapped)\s+)?"
    r"\b(?:in|on|under|beneath|beside|against|at)\s+(?:a|an|the|his|her|their)?\s*"
    r"(?:[\w-]+\s+){0,3}"
    r"(?:bed|beds|bedframe|bedding|duvets?|quilts?|sheets?|comforters?|pillows?|mattress(?:es)?|"
    r"blankets?|couch|sofa|chair|desk|table|floor|booth|nightstand|bench)\b.*",
    re.IGNORECASE,
)


def sanitize_wardrobe_description(text: str) -> str:
    """Strip non-wearable furniture/bedding staging clauses from wardrobe descriptions."""
    raw = sanitize_prompt_text(text or "", max_chars=0)
    if not raw:
        return ""
    if not _BEDDING_FURNITURE_CLAUSE_RE.search(raw):
        return raw
    kept_parts: list[str] = []
    for raw_part in re.split(r"[,;]+", raw):
        part = raw_part.strip()
        if not part:
            continue
        cleaned_part = _BEDDING_FURNITURE_CLAUSE_RE.sub("", part).strip(" ,;.")
        if cleaned_part:
            kept_parts.append(cleaned_part)
    cleaned = ", ".join(kept_parts)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;.")
    return cleaned or raw


def scrub_frontal_facial_details(description: str, *, preserve_accessories: bool = False) -> str:
    raw = (description or "").strip()
    if not raw:
        return ""
    parts = [p.strip() for p in re.split(r"[,;]+", raw) if p.strip()]
    kept: list[str] = []
    for part in parts:
        has_accessory = bool(_FACIAL_ACCESSORY_RE.search(part))
        has_face = bool(_FRONTAL_FACE_RE.search(part))
        if has_accessory:
            if preserve_accessories:
                trimmed = _OVER_FACE_PHRASE_RE.sub("", part).strip(" ,;.")
                if trimmed:
                    kept.append(trimmed)
            continue
        if has_face:
            continue
        kept.append(part.strip(" ,;"))
    cleaned = ", ".join(kept)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")
    return cleaned or raw


_DANGLING_WEARS_RE = re.compile(
    r"^(?:she|he|they)\s+(?:wears?|wearing|is\s+wearing|are\s+wearing|has\s+on)\s+\w+$",
    re.IGNORECASE,
)


def scrub_lower_body_wardrobe(
    description: str, *, include_waist: bool = True, allow_empty: bool = False
) -> str:
    raw = (description or "").strip()
    if not raw:
        return ""
    pattern = _LOWER_BODY_STRICT_RE if include_waist else _LOWER_BODY_MEDIUM_RE
    if not pattern.search(raw):
        return raw
    parts = [p.strip() for p in re.split(r"[,;.]+", raw) if p.strip()]
    kept = [p for p in parts if not pattern.search(p)]
    if allow_empty and len(kept) == 1 and _DANGLING_WEARS_RE.match(kept[0]):
        kept = []
    result = ", ".join(kept)
    if not result and not allow_empty:
        return raw
    return result


def fit_prompt_budget(prompt: str, max_chars: int, *, keep_tail: int = 2) -> str:
    del keep_tail
    return trim_prompt_cleanly(prompt, max_chars)


_CAM_TRAVEL_PREFIX_RE = re.compile(
    r"^(?:(?:a|the)\s+)?"
    r"(?:"
    r"(?:near[- ]?held|nearly\s+held|held)\s+frame\s+with\b|"
    r"(?:(?:slow|gentle|smooth|subtle|steady|gradual|slight|creeping|continuous|weighted|"
    r"elastic|fluid|delicate|faint|minimal|small|lateral|forward|backward|upward|downward|"
    r"lifting|handheld|tracking|dolly)\s+){0,4}"
    r"(?:dolly|tracking\s+(?:shot|camera|move)|camera|lens|pan|tilt|crane|push[- ]?in|"
    r"pull[- ]?back|pullback|orbit|glide|drift(?!\s+of\b)|retreat)\b"
    r")"
    r"[^,.;!?]{0,80}\b(?:as|while)\s+",
    re.IGNORECASE,
)
_CAM_TRAVEL_TRAILING_RE = re.compile(
    r"(?:,\s*|\s+while\s+|\s+as\s+)(?:the\s+)?(?:handheld\s+)?(?:camera|lens)\s+"
    r"(?:slowly\s+|gently\s+|smoothly\s+|subtly\s+|steadily\s+|gradually\s+)?"
    r"(?:dolly\w*|track\w*|truck\w*|pedestal\w*|straf\w*|orbit\w*|pan\w*|tilt\w*|crane\w*|"
    r"push\w*|pull\w*|glide\w*|drift\w*|retreat\w*|backs?\s+(?:away|up|out)|bounce\w*)"
    r"[^.;!?]{0,80}",
    re.IGNORECASE,
)
_CAM_ONLY_SENTENCE_RE = re.compile(
    r"^(?:(?:a|the)\s+)?"
    r"(?:(?:near[- ]?held|nearly\s+held|held)\s+frame\s+with\s+(?:(?:a|an|the)\s+)?)?"
    r"(?:(?:slow|gentle|smooth|subtle|steady|gradual|slight|creeping|continuous|weighted|"
    r"elastic|fluid|delicate|faint|minimal|small|lateral|forward|backward|upward|downward|"
    r"lifting|handheld|tracking|dolly)\s+){0,4}"
    r"(?:dolly|camera|lens|pan|tilt|crane|push[- ]?in|pull[- ]?back|pullback|orbit|tracking|"
    r"truck(?:ing)?|pedestal(?:ing)?|straf(?:e|ing)|glide|drift(?!\s+of\b)|retreat)\b",
    re.IGNORECASE,
)
_LOCOMOTION_PHRASE_RE = re.compile(
    rf"\b(?:{_SUBJECT_LOCOMOTION_VERBS})\b"
    r"(?:\s+(?:the|a|an)\s+(?:stage|floor|room|hall|aisle|deck|"
    r"corridor|hallway|balcony|porch|studio))?"
    r"(?:\s+(?:"
    r"back\s+and\s+forth\b|"
    r"(?:slowly|gently|briskly|steadily|quickly|forward|backward|back|ahead|away)\b|"
    r"(?:from|down|along|across|toward|towards|through|past|into|onto)\s+"
    r"(?:(?:the|a|an|his|her|their)\s+"
    r"(?:(?!(?:while|as|and|but|with|then|or|for|before|after|until)\b)"
    r"[a-z]+(?:-[a-z]+)?\s+){0,2}"
    r"(?!(?:while|as|and|but|with|then|or|for|before|after|until|[a-z]+ing)\b)[a-z]+\b|"
    r"(?:him|her|them|camera|lens)\b)"
    r")){0,3}",
    re.IGNORECASE,
)


def get_travel_fact_disagreement_count() -> int:
    """Return cumulative count of log-only motion_facts vs legacy travel disagreements."""
    with _TRAVEL_DISAGREEMENT_LOCK:
        return _TRAVEL_FACT_DISAGREEMENTS


def reset_travel_fact_disagreement_count() -> None:
    """Reset the cumulative travel-fact disagreement counter (for tests)."""
    global _TRAVEL_FACT_DISAGREEMENTS
    with _TRAVEL_DISAGREEMENT_LOCK:
        _TRAVEL_FACT_DISAGREEMENTS = 0


def motion_facts_bypass_travel_guard(
    spec: ShotSpec | None,
    motion_text: str | None = None,
    *,
    still_text: str | None = None,
    shot_id: str = "",
    shot_type: str = "",
    source: str = "",
    prompt_event_sink: PromptEventSink | None = None,
) -> bool:
    """True when current motion_facts rule out travel, logging legacy-detector disagreements.

    Runs the legacy travel detector in log-only mode whenever typed facts bypass the stationary
    lip-sync travel guard, recording calibration telemetry without changing guard behavior.
    """
    if not motion_facts_rule_out_travel(spec, motion_text, still_text=still_text):
        return False
    probe_text = (
        motion_text if motion_text is not None else (spec.motion_action if spec is not None else "")
    )
    if probe_text and has_camera_or_subject_travel(probe_text):
        facts = current_motion_facts(spec, still_scene=still_text, motion_action=motion_text)
        travel_val = (
            spec.subject_locomotion
            if (
                spec is not None
                and spec.subject_locomotion is not None
                and (
                    motion_text is None or motion_text.strip() == (spec.motion_action or "").strip()
                )
            )
            else (facts.travel.value if facts is not None and facts.travel is not None else "none")
        )
        global _TRAVEL_FACT_DISAGREEMENTS
        with _TRAVEL_DISAGREEMENT_LOCK:
            _TRAVEL_FACT_DISAGREEMENTS += 1
            count = _TRAVEL_FACT_DISAGREEMENTS
        _log.info(
            "motion_facts travel disagreement (log-only): shot=%s source=%s "
            "reported_travel=%s legacy_travel_detected=true total_disagreements=%d",
            shot_id or "unknown",
            source or "unspecified",
            travel_val,
            count,
        )
        if prompt_event_sink is not None:
            emit_prompt_event(
                prompt_event_sink,
                PromptQualityEvent(
                    stage="plan_lint",
                    modality="motion",
                    shot_id=sanitize_enum_token(shot_id) or "unknown",
                    shot_type=sanitize_enum_token(shot_type),
                    rule_or_check="motion_facts_travel_disagreement",
                    severity="info",
                    action_taken="reported",
                    before_value=sanitize_enum_token(travel_val),
                    after_value="legacy_travel_detected",
                    metadata={"source": sanitize_enum_token(source) or "unspecified"},
                ),
            )
    return True


def constrain_stationary_lipsync_motion(motion_text: str) -> str:
    """Strip active camera travel and locomotion for stationary lip-sync profiles."""
    cleaned = sanitize_prompt_text(motion_text or "", max_chars=360)
    if not cleaned:
        return "Performer sings naturally toward lens. Steady locked-off camera."

    kept_clauses: list[str] = []
    for raw_clause in re.split(r"(?<=[.;!?])\s+", cleaned):
        clause = raw_clause.strip()
        if not clause:
            continue
        # Strip leading camera-move clause attached via "as"/"while" (keep performer action).
        clause = _CAM_TRAVEL_PREFIX_RE.sub("", clause).strip()
        # Strip trailing camera-move sub-clause.
        clause = _CAM_TRAVEL_TRAILING_RE.sub("", clause).strip(" ,;")
        # Drop pure camera-movement sentences unless they describe non-subject ambient drift.
        if not clause:
            continue
        if _CAM_ONLY_SENTENCE_RE.match(clause):
            cam_m = _TRAVEL_MOTION_RE.search(clause)
            if cam_m is None or not _is_non_locomotion_match(clause, cam_m):
                continue

        # Replace subject locomotion with upper-body motion (keep ambient/attributive uses).
        def _replace_locomotion(match: re.Match[str], text: str = clause) -> str:
            if _is_non_locomotion_match(text, match):
                return match.group(0)
            raw_tok = match.group(0).strip()
            first = raw_tok.split()[0].lower()
            repl = "swaying subtly in place" if first.endswith("ing") else "sways subtly in place"
            after = text[match.end() :]
            if after[:1].isspace():
                rest = after.lstrip()
                if rest:
                    next_tok = rest.split(None, 1)[0].rstrip(",.;!?")
                    if next_tok.isalpha() and next_tok.lower().endswith("ing"):
                        repl += ","
            return repl.capitalize() if raw_tok[0].isupper() else repl

        if _LOCOMOTION_PHRASE_RE.search(clause):
            clause = _LOCOMOTION_PHRASE_RE.sub(_replace_locomotion, clause)
        # Drop any lingering unnegated camera/locomotion travel tokens if still present.
        if has_camera_or_subject_travel(clause):

            def _drop_travel(match: re.Match[str], text: str = clause) -> str:
                if _is_non_locomotion_match(text, match):
                    return match.group(0)
                return ""

            clause = _TRAVEL_MOTION_RE.sub(_drop_travel, clause)
        clause = re.sub(r"\s*,\s*,+", ", ", clause)
        clause = re.sub(r"\s{2,}", " ", clause).strip(" ,;.")
        if clause:
            clause = clause[0].upper() + clause[1:]
            kept_clauses.append(clause if clause[-1] in ".!?" else f"{clause}.")

    body = " ".join(kept_clauses).strip()
    if not body:
        return "Performer sings naturally toward lens. Steady locked-off camera."
    if body.lower().endswith("steady locked-off camera."):
        return body
    return f"{body} Steady locked-off camera."


_LIPSYNC_CLOSED_MOUTH_DIRECTIVE_RE = re.compile(
    r"(?:,\s*)?\b(?:"
    r"(?:(?:keep(?:s|ing)?|hold(?:s|ing)?)\s+(?:(?:his|her|their|the)\s+)?)?"
    r"lips?\s+(?:(?:stay|remain|kept|are|held)\s+)?closed(?:\s+or\s+(?:only\s+)?lightly\s+parted)?(?:\s+as\s+(?:he|she|they)\s+(?:speaks?|sings?|raps?))?|"
    r"(?:(?:keep(?:s|ing)?|hold(?:s|ing)?)\s+(?:(?:his|her|their|the)\s+)?)?"
    r"mouth\s+(?:(?:stays?|remains?|kept|held)\s+)?(?:closed|shut)(?:\s+or\s+(?:only\s+)?lightly\s+parted)?|"
    r"no\s+wide[\s-]+open\s+mouth|"
    r"without\s+opening\s+(?:his|her|their|the)\s+mouth|"
    r"closed[\s-]+mouth\s+(?:delivery|expression|lip[\s-]?sync)"
    r")\b",
    re.IGNORECASE,
)


def strip_closed_mouth_directives_for_lipsync(motion_text: str) -> str:
    """Remove contradictory closed-mouth directives from an active ``LIPSYNC`` motion prompt.

    Preserves unsmiling/solemn expression cues (e.g. ``no smile``, ``jaw set``, ``serious``)
    while stripping closed-mouth clauses that contradict singing or rapping articulation.
    """
    raw = (motion_text or "").strip()
    if not raw or not _LIPSYNC_CLOSED_MOUTH_DIRECTIVE_RE.search(raw):
        return raw
    cleaned = _LIPSYNC_CLOSED_MOUTH_DIRECTIVE_RE.sub("", raw)
    # Repair conjunctions orphaned by a removed clause ("with and ...", "... and.").
    cleaned = re.sub(r"\b(with|and)\s+(?:with|and)\b", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+(?:with|and)\s*(?=[.,;!?]|$)", "", cleaned)
    cleaned = re.sub(r"\s*,\s*(?:,\s*)+", ", ", cleaned)
    cleaned = re.sub(r"\s*[,;]\s*([.;!?])", r"\1", cleaned)
    cleaned = re.sub(r"([.;!?])\s*,\s*", r"\1 ", cleaned)
    # A directive that was a whole sentence leaves an empty sentence (". ." or a leading ".").
    cleaned = re.sub(r"([.;!?])(?:\s*[.;])+", r"\1", cleaned)
    cleaned = re.sub(r"^[\s.,;!?]+", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")
    cleaned = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), cleaned)
    return cleaned


def strict_background_lock_for(motion_text: str) -> str:
    if has_camera_or_subject_travel(motion_text):
        return (
            "Strict background lock: maintain consistent architecture, parked elements, props, "
            "and lighting continuity along the move with no newly entering moving figures or "
            "passing traffic."
        )
    return (
        "Strict background lock: keep background scenery, architecture, parked elements, props, "
        "and lighting frozen identically to the opening frame with no newly entering moving "
        "figures or passing traffic."
    )


def parse_exclusions_from_style(style_text: str) -> list[str]:
    """Parse global exclusions from 'Do not show:' / 'Never show:' headers and bullet lists."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        clean = exclusion_core(raw.strip("*_` "))
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            found.append(clean)

    lines = (style_text or "").splitlines()
    in_section = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            in_section = False
            continue
        plain = re.sub(r"^#{1,6}\s+", "", stripped).replace("**", "").replace("*", "").strip()
        hdr = re.match(
            r"^(?:do\s+not\s+show|never\s+show|exclusions?|exclude)\s*:\s*(.*)$",
            plain,
            re.IGNORECASE,
        )
        if hdr:
            in_section = True
            rest = hdr.group(1).strip()
            if rest:
                for item in re.split(r"[,;]+", rest):
                    _add(item)
            continue
        if in_section:
            # Stop on any new heading/section line (e.g. '**Visual direction:** ...').
            if stripped.startswith(("-", "*", "•")) and not stripped.startswith("**"):
                for item in re.split(r"[,;]+", stripped.lstrip("-*• ").strip()):
                    _add(item)
            else:
                in_section = False
    return found


def exclusion_core(item: str) -> str:
    cleaned = sanitize_prompt_text(item or "", max_chars=160).strip(" ,;.*_`")
    cleaned = re.sub(r"^(?:never\s+show|do\s+not\s+show|no|avoid)\s+", "", cleaned, flags=re.I)
    return cleaned.strip(" ,;.")


def exclusion_to_rule(item: str) -> str:
    core = exclusion_core(item)
    return f"Never show {core} in any shot." if core else ""


_ABSTRACT_EXCLUSION_RE = re.compile(
    r"\b(?:promise|hope|fear|doubt|chance|way|time|reason|regret|mercy|tomorrow|yesterday|end)\b",
    re.IGNORECASE,
)


def extract_negative_exclusions(prompt: str) -> list[str]:
    """Extract explicitly negated visual items ('no X', 'without X', 'never show X') from prose."""
    out: list[str] = []
    seen: set[str] = set()
    for m in re.finditer(
        r"\b(?:no|without|never\s+show|do\s+not\s+show|missing)\s+([A-Za-z][A-Za-z0-9'\- ]{1,40})",
        prompt or "",
        re.IGNORECASE,
    ):
        phrase = re.split(r"\b(?:or|and|with|in|on|at|from|to|that|which)\b|[.,;!?]", m.group(1))[0]
        clean = exclusion_core(phrase)
        if (
            clean
            and len(clean) >= 3
            and not _ABSTRACT_EXCLUSION_RE.search(clean)
            and clean.lower() not in seen
        ):
            seen.add(clean.lower())
            out.append(clean)
    return out


def merge_negative_prompt(base_negative: str, exclusions: Sequence[str]) -> str:
    terms: list[str] = []
    seen: set[str] = set()
    for chunk in re.split(r"[,;]+", base_negative or ""):
        clean = sanitize_prompt_text(chunk, max_chars=120).strip(" ,;.")
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            terms.append(clean)
    for raw in exclusions:
        clean = exclusion_core(raw)
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            terms.append(clean)
    return ", ".join(terms)


def format_negative_prompt(
    negative_prompt: str,
    *,
    dialect: PromptDialectSpec | None = None,
    supports_nag: bool = True,
    is_distilled: bool = False,
) -> str:
    if not supports_nag:
        return ""
    dummy = ResolvedShotIntent(
        shot_id="neg",
        shot_type=ShotType.BROLL,
        framing=Framing.MEDIUM,
        negative_terms=[t.strip() for t in (negative_prompt or "").split(",") if t.strip()],
    )
    return render_negative_prompt(dummy, dialect=dialect, is_distilled=is_distilled)


def sync_bible_exclusions(bible: VisualBible, extra_exclusions: Sequence[str] = ()) -> VisualBible:
    from mvdirector.models import dedupe_exclusions

    sanitized: list[str] = []
    for raw in (*bible.exclusions, *extra_exclusions):
        cleaned = sanitize_prompt_text(raw or "", max_chars=160).strip(" ,;.")
        if cleaned:
            sanitized.append(cleaned)
    merged = dedupe_exclusions(sanitized, core_fn=exclusion_core)
    rules = list(bible.rules)
    existing_rules = {r.lower() for r in rules}
    for item in merged:
        rule = exclusion_to_rule(item)
        if rule and rule.lower() not in existing_rules:
            rules.append(rule)
            existing_rules.add(rule.lower())
    neg = merge_negative_prompt(bible.negative_prompt, merged)
    bible.exclusions = merged
    bible.rules = rules
    bible.negative_prompt = neg
    return bible


_STYLE_PARTICULATE_RE = re.compile(
    r"\b(?:smoke|smoky|fog|foggy|haze|hazy|mist|misty|steam|steamy)\b",
    re.IGNORECASE,
)
_CTX_PARTICULATE_RE = re.compile(
    r"(?:\b(?:smoke|smoky|hazer|haze|hazy|fog|foggy|mist|misty|steam|steamy)\b|woodsmoke)",
    re.IGNORECASE,
)


def filter_style_particulates(style: str, context: str) -> str:
    """Drop global smoke/fog/haze/mist tokens unless the local scene context calls for them."""
    cleaned = (style or "").strip()
    if not cleaned:
        return ""
    if _CTX_PARTICULATE_RE.search(context or ""):
        return cleaned
    if not _STYLE_PARTICULATE_RE.search(cleaned):
        return cleaned
    kept = [
        part.strip().rstrip(".!?")
        for part in re.split(r"[,;]+", cleaned)
        if part.strip() and not _STYLE_PARTICULATE_RE.search(part)
    ]
    return ", ".join(kept)


_PLANNING_META_RULE_RE = re.compile(
    r"\b(?:translate\s+lyric\s+imagery|kinetic\s+cut\s+rhythm|cut\s+rhythm|"
    r"editing\s+pace|cut\s+on\s+beats)\b",
    re.IGNORECASE,
)
_PERFORMER_RULE_RE = re.compile(
    r"\b(?:vocalist|singer|performer|lip[- ]?sync|mouth|hip[- ]?hop\s+delivery|"
    r"upper[- ]body\s+posture|full[- ]body\s+rhythm|group\s+formations?|"
    r"dance\s+breaks?|synchronized\s+dancing|facial\s+emotion|drummer|guitarist|"
    r"band|dj\s+booth)\b",
    re.IGNORECASE,
)


def filter_learned_rules(rules: Sequence[str], *, is_broll: bool = False) -> list[str]:
    """Drop planning-only meta rules and (on B-roll) performer/vocal rules."""
    out: list[str] = []
    for rule in rules:
        if _PLANNING_META_RULE_RE.search(rule):
            continue
        if is_broll and _PERFORMER_RULE_RE.search(rule):
            continue
        out.append(rule)
    return out


def merged_learned_rules(
    manifest: Manifest | VisualBible,
    extra_rules: Sequence[str] | None = None,
) -> list[str]:
    bible = manifest.visual_bible if isinstance(manifest, Manifest) else manifest
    out: list[str] = []
    seen: set[str] = set()
    for raw in (*bible.learned_rules, *(extra_rules or ())):
        clean = sanitize_prompt_text(raw, max_chars=200)
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            out.append(clean)
    return out


def join_names(names: Sequence[str]) -> str:
    cleaned = [n.strip() for n in names if n and n.strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    return f"{', '.join(cleaned[:-1])}, and {cleaned[-1]}"


def uses_fallback_wardrobe_sheet(character: Character, wardrobe_id: str | None) -> bool:
    if not wardrobe_id or not character.references or wardrobe_id in character.references:
        return False
    return character.state(wardrobe_id) is not None


# =============================================================================
# Reference Sheet, Location Plate, Prop & Draft-Grid Prompt Builders
# =============================================================================


def _sheet_style_clause(manifest: Manifest) -> str:
    style = sanitize_prompt_text(manifest.visual_bible.style or "", max_chars=0).rstrip(" .,:;")
    if not style:
        return ""
    return f"Style: {style}" if style[-1] in "!?" else f"Style: {style}."


def _join_sheet_clauses(*clauses: str) -> str:
    parts: list[str] = []
    for raw in clauses:
        cleaned = raw.strip()
        if not cleaned:
            continue
        if cleaned[-1] not in "!?":
            cleaned = cleaned.rstrip(" .,:;")
            if not cleaned:
                continue
            cleaned = f"{cleaned}."
        parts.append(cleaned)
    return " ".join(parts)


def _sheet_studio(
    layout: str,
    background: str,
    band: AgeBand = AgeBand.UNKNOWN,
    *,
    is_realistic: bool = True,
) -> str:
    del band
    bg = _SHEET_BACKGROUNDS.get(background, _SHEET_BACKGROUNDS["white"])
    if layout == "headless_3panel":
        surface = (
            "" if is_realistic else " Consistent stylized surface rendering across all panels."
        )
        return (
            f"{bg} Three neck-down full-body panels. No face appears in any panel.{surface} "
            "No text, no labels, no captions, no watermarks."
        )
    surface_clause = (
        "Natural skin texture."
        if is_realistic
        else "Consistent stylized rendering and surface finish across all panels."
    )
    return (
        f"{bg} Calm, neutral, relaxed facial expression across all panels. "
        f"{surface_clause} No text, no labels, no captions, no watermarks."
    )


_SHEET_GESTURE_INVARIANT_RE = re.compile(
    r"\b(?:gestures?|hand\s+movements?|arm\s+movements?|hand\s+signals?)\b",
    re.IGNORECASE,
)


def _sheet_invariants(invariants: str) -> str:
    """Keep physical/accessory invariants on turnaround sheets while dropping acting gestures."""
    raw = (invariants or "").strip().rstrip(".")
    if not raw or not _SHEET_GESTURE_INVARIANT_RE.search(raw):
        return raw
    kept = [
        part.strip(" ,;.")
        for part in re.split(r"[,;.]+", raw)
        if part.strip(" ,;.") and not _SHEET_GESTURE_INVARIANT_RE.search(part)
    ]
    return ", ".join(kept)


def _character_sheet_desc(character: Character, state_id: str | None, *, pin_details: bool) -> str:
    state = (
        character.state(state_id)
        if state_id
        else (character.wardrobe[0] if character.wardrobe else None)
    )
    wear = sanitize_wardrobe_description(state.description).strip().rstrip(".") if state else ""
    if state is not None and state.accessories:
        wear = merge_active_accessories_into_description(wear, state.accessories).rstrip(".")
    appearance = character.appearance.strip().rstrip(".")
    if appearance and appearance[0].islower():
        appearance = appearance[0].upper() + appearance[1:]
    parts = [p for p in (appearance, f"Wearing {wear}" if wear else "") if p]
    if pin_details:
        sheet_inv = _sheet_invariants(character.all_invariants)
        if sheet_inv:
            parts.append(f"Keep {sheet_inv}")
    return ". ".join(parts)


def sheet_prompt(
    manifest: Manifest,
    layout: str,
    state_id: str | None = None,
    character_id: str | None = None,
    *,
    background: str = "white",
) -> str:
    character = manifest.character_for(character_id)
    is_realistic = is_manifest_realistic_style(manifest)
    desc = _character_sheet_desc(character, state_id, pin_details=True)
    studio = _sheet_studio(
        layout, background, character_age_band(character), is_realistic=is_realistic
    )
    layout_label = PANEL_LAYOUT.get(layout, PANEL_LAYOUT["grid"])
    panel_desc = _PANEL_DESCRIPTIONS.get(layout, "")
    return _join_sheet_clauses(
        f"{layout_label} ({panel_desc})",
        desc,
        _sheet_style_clause(manifest),
        studio,
    )


def derived_sheet_prompt(
    manifest: Manifest,
    layout: str,
    state_id: str | None = None,
    character_id: str | None = None,
    *,
    background: str = "white",
) -> str:
    character = manifest.character_for(character_id)
    is_realistic = is_manifest_realistic_style(manifest)
    desc = _character_sheet_desc(character, state_id, pin_details=False)
    studio = _sheet_studio(
        layout, background, character_age_band(character), is_realistic=is_realistic
    )
    layout_label = PANEL_LAYOUT.get(layout, PANEL_LAYOUT["grid"])
    panel_desc = _PANEL_DESCRIPTIONS.get(layout, "")
    if is_realistic:
        lead = f"Edit reference into {layout_label} ({panel_desc}) preserving exact face and hair."
    elif layout == "headless_3panel":
        lead = (
            f"Edit reference into {layout_label} ({panel_desc}), preserving structural build and "
            "proportions while rendering clothing surfaces consistently in the target visual style."
        )
    else:
        lead = (
            f"Edit reference into {layout_label} ({panel_desc}), preserving structural facial "
            "identity (bone structure, proportions, eye color, hair silhouette) while rendering "
            "skin, hair, and clothing surfaces consistently in the target visual style."
        )
    return _join_sheet_clauses(lead, desc, _sheet_style_clause(manifest), studio)


def state_sheet_prompt(
    manifest: Manifest,
    state_id: str,
    layout: str,
    character_id: str | None = None,
    *,
    background: str = "white",
) -> str:
    character = manifest.character_for(character_id)
    is_realistic = is_manifest_realistic_style(manifest)
    state = character.state(state_id)
    wear = sanitize_wardrobe_description(state.description).strip().rstrip(".") if state else ""
    if state is not None and state.accessories:
        wear = merge_active_accessories_into_description(wear, state.accessories).rstrip(".")
    studio = _sheet_studio(
        layout, background, character_age_band(character), is_realistic=is_realistic
    )
    sheet_inv = _sheet_invariants(character.all_invariants)
    invariants = f"Keep {sheet_inv}." if sheet_inv else ""
    layout_label = PANEL_LAYOUT.get(layout, PANEL_LAYOUT["grid"])
    panel_desc = _PANEL_DESCRIPTIONS.get(layout, "")
    outfit_clause = f"changing outfit to: {wear}" if wear else "updating outfit state"
    if is_realistic:
        lead = (
            f"Preserve exact face, hair, and build across {layout_label} ({panel_desc}), "
            f"{outfit_clause}."
        )
    elif layout == "headless_3panel":
        lead = (
            f"Preserve structural build and proportions across {layout_label} ({panel_desc}), "
            f"{outfit_clause} while rendering clothing surfaces consistently in the target "
            "visual style."
        )
    else:
        lead = (
            "Preserve structural facial identity (bone structure, proportions, eye color, "
            f"hair silhouette) and build across {layout_label} ({panel_desc}), "
            f"{outfit_clause} while rendering skin, hair, and clothing surfaces consistently "
            "in the target visual style."
        )
    return _join_sheet_clauses(lead, invariants, _sheet_style_clause(manifest), studio)


def seed_sheet_prompt(
    manifest: Manifest,
    layout: str,
    *,
    state_id: str | None = None,
    character_id: str | None = None,
    background: str = "white",
    photo_count: int = 1,
    include_back: bool = True,
    include_grid_back: bool = False,
) -> str:
    character = manifest.character_for(character_id)
    is_realistic = is_manifest_realistic_style(manifest)
    desc = _character_sheet_desc(character, state_id, pin_details=True)
    studio = _sheet_studio(
        layout, background, character_age_band(character), is_realistic=is_realistic
    )
    src = f"{photo_count} reference photos" if photo_count > 1 else "a reference photo"
    has_back_panel = include_back and (
        layout == "columns" or (layout == "grid" and include_grid_back)
    )
    if layout == "headless_3panel":
        views = "3-panel neck-down front, side, and back wardrobe views"
    elif has_back_panel:
        views = "full-body front view, 3/4 turn, side profile, and rear/back view"
    else:
        views = (
            "full-body front view, 3/4 turn, side profile, and neutral "
            "head-and-shoulders close-up portrait "
            "(arms relaxed at sides, hands out of frame)"
        )
    layout_label = PANEL_LAYOUT.get(layout, PANEL_LAYOUT["grid"])
    if is_realistic:
        lead = f"Synthesize {layout_label} ({views}) from {src}, matching exact identity."
    elif layout == "headless_3panel":
        lead = (
            f"Synthesize {layout_label} ({views}) from {src}, preserving structural build and "
            "proportions while rendering clothing surfaces consistently in the target visual style."
        )
    else:
        lead = (
            f"Synthesize {layout_label} ({views}) from {src}, preserving structural facial "
            "identity (bone structure, proportions, eye color, hair silhouette) while rendering "
            "skin, hair, and clothing surfaces consistently in the target visual style."
        )
    return _join_sheet_clauses(lead, desc, _sheet_style_clause(manifest), studio)


def reference_video_prompt(
    manifest: Manifest,
    state_id: str | None = None,
    character_id: str | None = None,
    *,
    layout: str = "row",
    background: str = "white",
    chained_from_base: bool = False,
) -> str:
    del chained_from_base
    character = manifest.character_for(character_id)
    is_realistic = is_manifest_realistic_style(manifest)
    desc = _character_sheet_desc(character, state_id, pin_details=True)
    studio = _sheet_studio(
        layout, background, character_age_band(character), is_realistic=is_realistic
    )
    if layout == "headless_3panel":
        lead = (
            "Silent wardrobe turnaround reference video matching three neck-down full-body panels."
        )
        motion = "Subtle fabric movement and posture shift."
    else:
        lead = "Silent character turnaround reference video matching the reference sheet layout."
        motion = "Subtle natural head turns and posture shift."
    return _join_sheet_clauses(lead, desc, motion, _sheet_style_clause(manifest), studio)


_SHEET_STUDIO_PREFIXES: tuple[str, ...] = tuple(dict.fromkeys(_SHEET_BACKGROUNDS.values()))


def _find_balanced_paren_end(text: str, open_idx: int) -> int | None:
    """Return the index of the matching ')' for '(' at ``open_idx``, or None if unbalanced."""
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx
    return None


def _find_reference_directive_split(base_prompt: str) -> int | None:
    """Find a safe front-loaded split index after a turnaround layout header (never mid-wardrobe).

    Keeps the layout header sentence at token 1 while inserting A/B divergence directives ahead of
    character/style boilerplate. Returns ``None`` for custom or single-sentence inputs so callers
    append cleanly after ``base_prompt``.
    """
    for label in PANEL_LAYOUT.values():
        marker = f"{label} ("
        pos = base_prompt.find(marker)
        if pos == -1:
            continue
        open_idx = pos + len(label) + 1
        close_idx = _find_balanced_paren_end(base_prompt, open_idx)
        if close_idx is None:
            continue
        after = close_idx + 1
        # `sheet_prompt`: `{layout_label} ({panel_desc}). {desc}...`
        if base_prompt[after : after + 2] == ". ":
            return after + 1
        # `derived_sheet_prompt`: `Edit reference into {layout_label} ({panel_desc}) ... {desc}`
        if base_prompt.startswith("Edit reference into "):
            scan = after
            depth = 0
            while scan < len(base_prompt):
                ch = base_prompt[scan]
                if ch == "(":
                    depth += 1
                elif ch == ")" and depth > 0:
                    depth -= 1
                elif ch == "." and depth == 0 and base_prompt[scan : scan + 2] == ". ":
                    return scan + 1
                scan += 1
            return None
        # `state_sheet_prompt`: never split inside multi-sentence `wear`;
        # insert before trailing `Style:` or studio background boilerplate.
        tail_slice = base_prompt[after:]
        if "changing outfit to:" in tail_slice or "updating outfit state" in tail_slice:
            style_idx = base_prompt.rfind(" Style: ", after)
            if style_idx != -1:
                return style_idx
            for bg_text in _SHEET_STUDIO_PREFIXES:
                bg_idx = base_prompt.rfind(f" {bg_text}", after)
                if bg_idx != -1:
                    return bg_idx
            return None
    return None


def reference_candidate_prompts(
    base_prompt: str,
    count: int,
    *,
    preserve_identity: bool = False,
    headless: bool = False,
    has_locked_details: bool = False,
    is_realistic: bool = True,
) -> list[str]:
    if count <= 1:
        return [base_prompt]
    if headless:
        variants = (
            "",
            "Alternate wardrobe take: re-proportion the garment silhouette with sharper "
            "structured tailoring, crisp collar and shoulder lines, and contrasting trim details "
            "within the same visual style and turnaround layout, no head visible.",
            "Alternate wardrobe take: interpret the outfit with a more relaxed layered drape, "
            "softer volume and hem proportions, and contrasting textile weave and finish within "
            "the same visual style and turnaround layout, no head visible.",
            "Alternate wardrobe take: refine the outfit with sculptural seam construction, "
            "contrasting material sheen and hardware accents, and balanced footwear proportions "
            "within the same visual style and turnaround layout, no head visible.",
        )
    elif preserve_identity:
        if is_realistic:
            variants = (
                "",
                "Alternate styling take: keep the exact same face and identity locked from the "
                "reference while re-proportioning the outfit with a sharper tailored cut, "
                "structured shoulders, and crisp seam lines within the same visual style and "
                "turnaround layout.",
                "Alternate styling take: keep the exact same face and identity locked from the "
                "reference while giving the wardrobe a more relaxed layered drape, softer volume, "
                "and textured fabric movement within the same visual style and turnaround layout.",
                "Alternate styling take: keep the exact same face and identity locked from the "
                "reference while introducing contrasting trim, material finish, and balanced "
                "garment layering within the same visual style and turnaround layout.",
            )
        else:
            variants = (
                "",
                "Alternate styling take: preserve structural facial identity (bone structure, "
                "proportions, eye color, hair silhouette) rendered consistently in the target "
                "visual style while re-proportioning the outfit with a sharper tailored cut, "
                "structured shoulders, and crisp seam lines within the same turnaround layout.",
                "Alternate styling take: preserve structural facial identity (bone structure, "
                "proportions, eye color, hair silhouette) rendered consistently in the target "
                "visual style while giving the wardrobe a more relaxed layered drape, softer "
                "volume, and textured material rendering within the same turnaround layout.",
                "Alternate styling take: preserve structural facial identity (bone structure, "
                "proportions, eye color, hair silhouette) rendered consistently in the target "
                "visual style while introducing contrasting trim, surface finish, and balanced "
                "garment layering within the same turnaround layout.",
            )
    else:
        variants = (
            "",
            "Alternate casting and styling take: interpret the brief with a distinctly different "
            "facial structure and feature proportions, an alternate hairstyle shape or drape "
            "where unspecified, and a re-proportioned garment silhouette and layering within the "
            "same visual style and turnaround layout.",
            "Alternate casting and styling take: interpret the brief with a fresh facial "
            "archetype and presence, contrasting hair texture or parting where unspecified, and "
            "a sharper tailored or sculptural variation on the outfit cut, trim, and footwear "
            "within the same visual style and turnaround layout.",
            "Alternate casting and styling take: interpret the brief with contrasting facial "
            "proportions and poise, distinct hair styling where unspecified, and a more relaxed, "
            "textured layering variation of the wardrobe pieces within the same visual style and "
            "turnaround layout.",
        )
    guard = "Never alter any locked detail stated above." if has_locked_details else ""
    split_idx = _find_reference_directive_split(base_prompt)
    out: list[str] = [base_prompt]
    for i in range(1, count):
        directive = variants[1 + ((i - 1) % (len(variants) - 1))]
        if split_idx is not None:
            head = base_prompt[:split_idx]
            tail = base_prompt[split_idx:]
            out.append(_join_sheet_clauses(head, directive, tail, guard))
        else:
            out.append(_join_sheet_clauses(base_prompt, directive, guard))
    return out


def _plate_lighting_for(manifest: Manifest, set_name: str) -> str:
    scene = manifest.visual_bible.find_set(set_name)
    if scene is not None and scene.lighting:
        return scene.lighting
    bible_lighting = (manifest.visual_bible.lighting or "").strip()
    if scene is not None:
        filtered = _filter_lighting_for_set(
            bible_lighting,
            scene.name,
            scene.description,
            is_exterior=scene.is_exterior,
        )
        if filtered:
            return filtered
        if scene.is_exterior:
            return "natural open-sky exterior lighting matching the location"
    return bible_lighting


_VEHICLE_SET_RE = re.compile(
    r"\b(?:bus(?:es)?|vans?|cars?|trucks?|taxis?|cabs?|trains?|trams?|subways?|metros?|"
    r"coaches?|limousines?|sedans?|pickups?|suvs?|motorcycles?|scooters?|bicycles?|"
    r"boats?|ships?|ferr(?:y|ies)|yachts?|airplanes?|aircraft|jets?|helicopters?|"
    r"vehicles?|automobiles?|trolleys?|railcars?|boxcars?|trailers?|campers?|"
    r"ambulances?|fire\s+trucks?|cruisers?|garages?|depots?|"
    r"parking\s+(?:lots?|garages?|decks?)|carports?)\b",
    re.IGNORECASE,
)


def set_mentions_vehicle(
    set_name: str,
    description: str = "",
    set_dressing: Sequence[str] = (),
) -> bool:
    """True when a set's name, description, or dressing explicitly involves vehicles."""
    haystack = " ".join((set_name, description, *set_dressing))
    return bool(_VEHICLE_SET_RE.search(haystack))


_SET_PEOPLE_SUBJECT_RE = re.compile(
    r"\b(?:crowds?|marchers?|walkers?|dancers?|audience|spectators?|pedestrians?|"
    r"passersby|bystanders?|onlookers?|performers?|singers?|vocalists?|musicians?|"
    r"commuters?|passengers?|patrons?|shoppers?|worshippers?|congregation|"
    r"students?|workers?|protesters?|demonstrators?|people|figures?)\b",
    re.IGNORECASE,
)
_SET_PEOPLE_ARCH_NOUN_RE = re.compile(
    r"\b(?:crowds?|audience|spectators?|pedestrians?|commuters?|passengers?|students?|"
    r"workers?|performers?|congregation)\s+"
    r"(?:seating|seats?|benches?|chairs?|bridge|crosswalk|walkway|stands?|bleachers?|"
    r"area|section|gallery|lane|path|barrier|barriers|railings?|pews?)\b",
    re.IGNORECASE,
)
_SET_PEOPLE_NEG_RE = re.compile(
    r"\b(?:no|without|zero|empty\s+of|free\s+of|devoid\s+of|unoccupied|vacant|deserted)\s+"
    r"(?:(?:any|visible|active)\s+)?$",
    re.IGNORECASE,
)
_SET_PEOPLE_ACTION_RE = re.compile(
    r"\b(?:march(?:es|ing)?|walk(?:s|ing)?|ascend(?:s|ing)?|descend(?:s|ing)?|"
    r"climb(?:s|ing)?|strid(?:es?|ing)|stand(?:s|ing)?|sit(?:s|ting)?|danc(?:es?|ing)|"
    r"fill(?:s|ing)?|gather(?:s|ing|ed)?|mov(?:es?|ing)|stream(?:s|ing)?|"
    r"pass(?:es|ing)?|watch(?:es|ing)?|cheer(?:s|ing)?|clap(?:s|ping)?|wait(?:s|ing)?|"
    r"lin(?:es?|ing)|pack(?:s|ed|ing)?|mill(?:s|ing)?|stroll(?:s|ing)?|run(?:s|ning)?|"
    r"rush(?:es|ing)?|kneel(?:s|ing)?|bow(?:s|ing)?|sing(?:s|ing)?|play(?:s|ing)?|"
    r"perform(?:s|ing)?|toward\s+(?:the\s+)?(?:camera|lens|crest|horizon|stage))\b",
    re.IGNORECASE,
)


def _clause_has_active_people(clause: str) -> bool:
    """True when a set-description clause depicts active people/crowds rather than architecture."""
    cleaned = _SET_PEOPLE_ARCH_NOUN_RE.sub("", clause)
    has_unnegated_subject = False
    for match in _SET_PEOPLE_SUBJECT_RE.finditer(cleaned):
        prefix = cleaned[max(0, match.start() - 28) : match.start()]
        if _SET_PEOPLE_NEG_RE.search(prefix):
            continue
        has_unnegated_subject = True
        break
    if not has_unnegated_subject:
        return False
    return bool(_SET_PEOPLE_ACTION_RE.search(cleaned))


def has_people_clause_in_set_desc(desc: str) -> bool:
    """True when ``desc`` includes a clause staging people/crowds inside an empty location."""
    if not desc or not desc.strip():
        return False
    return any(
        _clause_has_active_people(seg.strip()) for seg in re.split(r"[;.]+", desc) if seg.strip()
    )


def strip_people_clauses_from_plate_desc(desc: str) -> str:
    """Drop active crowd/performer clauses when compiling empty location plate prompts."""
    raw = (desc or "").strip().rstrip(".")
    if not raw or not has_people_clause_in_set_desc(raw):
        return raw
    kept_sentences: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", raw):
        kept_clauses = [
            clause.strip(" ;.")
            for clause in sent.split(";")
            if clause.strip(" ;.") and not _clause_has_active_people(clause)
        ]
        if kept_clauses:
            kept_sentences.append("; ".join(kept_clauses))
    stripped = ". ".join(kept_sentences).strip().rstrip(".")
    return stripped or raw


def plate_prompt(manifest: Manifest, set_name: str) -> str:
    bible = manifest.visual_bible
    scene = bible.find_set(set_name)
    raw_desc = (scene.description if scene else set_name).strip().rstrip(".")
    desc = strip_people_clauses_from_plate_desc(raw_desc)
    extra_dressing = [
        item for item in (scene.set_dressing if scene else ()) if item.lower() not in desc.lower()
    ]
    dressing = (
        f" Persistent set dressing in place: {', '.join(extra_dressing)}." if extra_dressing else ""
    )
    lighting = _plate_lighting_for(manifest, set_name).strip().rstrip(".")
    style_text = filter_style_particulates(bible.style, f"{set_name} {desc}").strip().rstrip(".")
    # Mix sets are named after their chapter: prefer that chapter's own palette over the
    # mix-wide VisualBible summary so one chapter's plate never inherits other chapters' colors.
    chapter = manifest.find_chapter(set_name)
    palette = chapter.palette if chapter is not None and chapter.palette.strip() else bible.palette
    palette = palette.strip().rstrip(".")
    has_vehicle = set_mentions_vehicle(
        set_name,
        desc,
        scene.set_dressing if scene is not None else (),
    )
    if scene is not None and scene.is_exterior is True:
        vantage = (
            " Exterior real-world camera vantage with intact building facades and complete "
            "enclosed vehicle hulls."
            if has_vehicle
            else " Exterior real-world camera vantage with intact building facades and "
            "uninterrupted structures."
        )
    elif scene is not None and scene.is_exterior is False:
        vantage = " Interior real-world camera vantage enclosed by solid walls and ceiling."
    else:
        vantage = (
            " Single real-world camera vantage with intact architecture and enclosed vehicles."
            if has_vehicle
            else " Single real-world camera vantage with intact architecture and continuous "
            "structural surfaces."
        )
    return (
        f"Empty wide establishing location plate of {set_name}: {desc}.{dressing}{vantage} "
        f"Completely empty space with no people or performers. "
        f"Style: {style_text}. Palette: {palette}. Lighting: {lighting}."
    ).strip()


def plate_style_prompt(manifest: Manifest, set_name: str) -> str:
    return (
        "Match the visual style and palette of the reference plate. "
        f"{plate_prompt(manifest, set_name)}"
    )


def plate_embed_prompt(manifest: Manifest, set_name: str, source_name: str) -> str:
    return (
        f"Using {source_name} as spatial context, render empty plate for {set_name}. "
        f"{plate_prompt(manifest, set_name)}"
    )


def plate_edit_prompt(manifest: Manifest, set_name: str, source_name: str) -> str:
    parent = manifest.visual_bible.find_set(source_name)
    base = plate_prompt(manifest, set_name)
    parent_dressing = [
        item for item in (parent.set_dressing if parent else ()) if item.lower() not in base.lower()
    ]
    carry = (
        f" Keep persistent set dressing from {source_name}: {', '.join(parent_dressing)}."
        if parent_dressing
        else ""
    )
    return (
        f"Edit the locked {source_name} location plate into {set_name}, preserving architecture "
        f"and spatial layout where consistent.{carry} {base}"
    )


def plate_inplace_edit_prompt(
    manifest: Manifest,
    set_name: str,
    instruction: str,
    *,
    angle: str | None = None,
) -> str:
    clean = sanitize_prompt_text(instruction, max_chars=800).strip().rstrip(".")
    angle_note = f" ({angle} angle)" if angle else ""
    return (
        f"Preserve the locked empty location plate for {set_name}{angle_note}, applying ONLY: "
        f"{clean}. Keep everything else in the frame identical. Keep the space empty of people."
    )


def plate_turnaround_prompt(manifest: Manifest, set_name: str) -> str:
    return (
        f"Clean 2x2 four-panel empty location turnaround sheet of {set_name} "
        "(wide, reverse, side, detail views). "
        f"{plate_prompt(manifest, set_name)}"
    )


def plate_candidate_prompts(
    base_prompt: str,
    count: int,
    *,
    preserve_layout: bool = False,
    match_reference: bool = False,
) -> list[str]:
    base = base_prompt.rstrip(" .")
    sep = "." if base_prompt and not base_prompt.rstrip().endswith((".", "!", "?")) else ""
    prefix = f"{base}{sep}" if base else ""
    if match_reference:
        variants = (
            "",
            " Alternate spot framing take: slightly tighter background depth, lighting and color "
            "grade exactly matched to the empty wide plate.",
            " Alternate spot framing take: subtle camera height adjustment, lighting and color "
            "grade exactly matched to the empty wide plate.",
            " Alternate spot framing take: cleaner practical focal plane, lighting and color "
            "grade exactly matched to the empty wide plate.",
        )
    elif preserve_layout:
        variants = (
            "",
            " Alternate atmospheric lighting take: keep the exact camera perspective and room "
            "architecture locked with softer directional fill.",
            " Alternate atmospheric lighting take: keep the exact camera perspective and room "
            "architecture locked with crisper shadow depth.",
            " Alternate atmospheric lighting take: keep the exact camera perspective and room "
            "architecture locked with richer ambient bounce.",
        )
    else:
        variants = (
            "",
            " Alternate art-direction take: stronger architectural depth and directional key "
            "light, space completely empty.",
            " Alternate art-direction take: softer ambient bounce and rich tactile surface "
            "detail, space completely empty.",
            " Alternate art-direction take: wider spatial composition and balanced practical "
            "contrast, space completely empty.",
        )
    out: list[str] = []
    for i in range(max(1, count)):
        if i == 0:
            out.append(base_prompt)
        else:
            suffix = variants[1 + ((i - 1) % (len(variants) - 1))]
            out.append(f"{prefix}{suffix}".strip())
    return out


def prop_prompt(manifest: Manifest, prop_query: str) -> str:
    prop = manifest.visual_bible.find_prop(prop_query)
    name = prop.name if prop else prop_query
    desc = prop.description if prop else ""
    return (
        f"Clean two-angle studio product sheet of {name}: {desc}. "
        "Isolated standalone object centered on a clean plain neutral studio backdrop. "
        f"Style: {manifest.visual_bible.style}."
    ).strip()


def draft_grid_prompt(
    manifest: Manifest,
    shots: Sequence[Shot],
    layout: Literal["2x2", "3x2"],
    *,
    reference_notation: str = "prose",
    bound_references: list[str] | None = None,
    plate_attached: bool = False,
    pin_character_details: bool = True,
) -> str:
    del plate_attached
    panels: list[str] = []
    pinned_invariants: list[str] = []
    for idx, shot in enumerate(shots, start=1):
        resolved = resolve_shot_intent(
            manifest,
            shot,
            context=ResolveContext(
                reference_attached=has_character_ref(bound_references),
                pin_character_details=pin_character_details,
            ),
        )
        for char in resolved.characters:
            if char.invariants and char.invariants not in pinned_invariants:
                pinned_invariants.append(char.invariants)
        panels.append(
            f"Panel {idx}: {resolved.framing.value.replace('_', ' ')} — {resolved.still_scene}"
        )
    clauses = [
        f"Clean {layout} storyboard contact sheet with distinct borderless frames.",
        *panels,
        f"Style: {manifest.visual_bible.style}.",
    ]
    if pinned_invariants:
        clauses.append(f"Always: {'; '.join(pinned_invariants)}.")
    if bound_references:
        ref_tag = "@image1" if reference_notation == "tags" else "Picture 1"
        clauses.append(f"Maintain performer identity from {ref_tag} across all panels.")
    return _fit_clauses_budget(clauses, max_words=180)


def draft_grid_motion_prompt(
    manifest: Manifest,
    shots: Sequence[Shot],
    total_duration: float,
    *,
    beat_offsets: Sequence[float] = (),
    video_config: VideoConfig | None = None,
    reference_notation: str = "prose",
    has_audio_video: bool = False,
    bound_references: list[str] | None = None,
    prompt_cue: str | None = None,
    prompt_profile: str | None = None,
    extra_learned_rules: Sequence[str] | None = None,
) -> str:
    del video_config, reference_notation, has_audio_video, bound_references, prompt_profile
    beats = []
    for idx, shot in enumerate(shots, start=1):
        t_val = beat_offsets[idx - 1] if (idx - 1) < len(beat_offsets) else shot.start
        mins = int(t_val // 60)
        secs = t_val - mins * 60
        prefix = "Opens on:" if idx == 1 else "Hard cut to:"
        beats.append(
            f"[Shot {idx}] At {mins:02d}:{secs:06.3f}, {prefix} "
            f"{shot.motion_prompt or shot.still_prompt}"
        )
    all_broll = bool(shots) and all(not s.type.shows_singer for s in shots)
    rules = filter_learned_rules(
        merged_learned_rules(manifest, extra_learned_rules), is_broll=all_broll
    )
    clauses = [
        f"Continuous {total_duration:.1f}s multi-beat sequence. "
        "Hard cuts between distinct camera angles.",
        *beats,
        " ".join(rules[:4]) if rules else "",
        prompt_cue or "",
    ]
    return _fit_clauses_budget(clauses, max_words=180)


_STEM_ABSENCE_BIBLE_RULES: dict[StemAutopsyStem, str] = {
    "drums": (
        "- drums absent: never include drummers, percussionists, drum kits, snares, "
        "cymbals, drumsticks, or active drumming performance in sets, props, or cast."
    ),
    "bass": (
        "- bass absent: never include bassists, bass players, bass guitars, upright/double "
        "basses, or active bass performance."
    ),
    "harmony_fx": (
        "- harmony_fx absent: never include harmonic or melodic band instruments (guitars, "
        "pianos, keyboards, synthesizers, strings, brass, woodwinds) or instrumentalists playing "
        "them."
    ),
    "vocals": (
        "- vocals absent: track is instrumental; avoid singing, microphones, or vocalist "
        "performance framing."
    ),
}


def format_track_stem_constraints(presence: StemPresence) -> str:
    """Format track-wide instrumentation constraints for the Visual Bible prompt."""
    if not presence.known or not presence.absent_stems:
        return ""
    present_text = ", ".join(presence.present_stems) or "none"
    absent_text = ", ".join(presence.absent_stems)
    lines = [
        "TRACK-WIDE INSTRUMENTATION CONSTRAINTS (STEM-VERIFIED):",
        f"Present stems: {present_text}",
        f"Absent stems (NEVER include in settings, props, or character roles): {absent_text}",
    ]
    for stem in presence.absent_stems:
        if rule := _STEM_ABSENCE_BIBLE_RULES.get(stem):
            lines.append(rule)
    return "\n".join(lines)


def format_instrument_grounding_rules(absent_stems: Collection[StemAutopsyStem]) -> str:
    """Format per-batch instrument grounding rules when any canonical stem is absent."""
    absent_set = {s for s in absent_stems if s in CANONICAL_STEMS}
    if not absent_set:
        return ""
    lines = [
        "INSTRUMENT GROUNDING RULES (STEM-VERIFIED):",
        "- Match visible musical performance strictly to each shot's present_stems / absent_stems.",
    ]
    if "drums" in absent_set:
        lines.append(
            "- When drums is in absent_stems: forbid active drumming performance, striking "
            "drums or cymbals, drumsticks, or percussionists in still_scene and motion_action."
        )
    if {"drums", "bass", "harmony_fx"} <= absent_set:
        lines.append(
            "- When drums, bass, and harmony_fx are all in absent_stems (silent-band breakdown): "
            "stage strictly vocal intimacy, breath/emotion, or atmospheric/environmental imagery — "
            "never stage an active band or musicians playing instruments."
        )
    if "bass" in absent_set:
        lines.append(
            "- When bass is in absent_stems: forbid bassists or active bass performance "
            "(bass guitar, upright bass, double bass)."
        )
    if "harmony_fx" in absent_set:
        lines.append(
            "- When harmony_fx is in absent_stems: forbid performing on absent harmonic or "
            "melodic instrument families (guitars, keyboards, pianos, synths, strings, brass, "
            "woodwinds)."
        )
    if "vocals" in absent_set:
        lines.append(
            "- When vocals is in absent_stems: avoid singing, lip-sync, or vocalist performance "
            "framing."
        )
    lines.append(
        "- Reserve percussion-peak choreography and rhythmic strikes strictly for shots where "
        "drums is in present_stems."
    )
    return "\n".join(lines)
