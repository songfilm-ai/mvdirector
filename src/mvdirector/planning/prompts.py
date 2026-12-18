# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Prompt text for the planner and for composing generation prompts.

Kept together so wording can be tuned without touching pipeline logic. The vision-check
prompt lives next to its code in ``qc/vision.py``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Literal

from mvdirector.compat import legacy as _legacy_compat
from mvdirector.models import (
    MAX_SIMULTANEOUS_MEMBERS,
    Character,
    Framing,
    Manifest,
    PaletteMode,
    ProjectMode,
    Shot,
    ShotType,
    SubCutBlock,
    VideoRole,
    VisualBible,
    normalize_exclusions,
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
    find_clause_conflicts,
)
from mvdirector.planning.world_state import build_ledger_from_facts, filter_look_for_state

if TYPE_CHECKING:
    from mvdirector.comfy.profiles import PromptDialectSpec
    from mvdirector.config import VideoConfig

log = logging.getLogger(__name__)

# Still-photography tokens that can cause I2V/FLF2V video models to freeze or crossfade.
# A bare "photograph" is deliberately absent: it is also an ordinary prop noun ("she studies a
# faded photograph"), and deleting it would corrupt the action description.
# Credit: GeekatplayStudio/ComfyUI-Music-to-Video (nodes.py: STILL_WORDS).
_STILL_WORDS_RE = re.compile(
    r"\b(?:film\s+still(?:\s+photo(?:graph)?)?|still\s+frame|still\s+photo(?:graph)?|"
    r"photographic\s+still|static\s+photo|freeze\s+frame)\b[:,;]?\s*",
    re.IGNORECASE,
)

# Literal acting-freeze phrases that video models obey by locking performers into mannequins.
# Guarded to avoid weather/environment nouns ("frozen lake", "frozen window") and camera locks
# ("static camera", "locked camera").
_FREEZE_WORD_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:stands?|sits?|stays?|remains?|holds?)\s+"
            r"(?:(?:completely|utterly|totally|perfectly|eerily|dead)\s+)?"
            r"(?:frozen\s+in\s+place|frozen\s+still|frozen|motionless|immobile|"
            r"statue[\s-]?like|rigidly\s+still|dead\s+still)\b",
            re.IGNORECASE,
        ),
        "holds position with subtle natural breathing and gentle micro-movement",
    ),
    (
        re.compile(
            r"\b(?:standing|sitting|staying|remaining|holding)\s+"
            r"(?:(?:completely|utterly|totally|perfectly|eerily|dead)\s+)?"
            r"(?:frozen\s+in\s+place|frozen\s+still|frozen|motionless|immobile|"
            r"statue[\s-]?like|rigidly\s+still|dead\s+still)\b",
            re.IGNORECASE,
        ),
        "holding position with subtle natural breathing and gentle micro-movement",
    ),
    (
        re.compile(r"\bfrozen\s+in\s+place\b", re.IGNORECASE),
        "quietly still with subtle natural breathing and micro-movement",
    ),
    (
        re.compile(
            r"\bbody\s+(?:locked|frozen)\s+(?:motionless|rigid(?:ly)?|still)\b",
            re.IGNORECASE,
        ),
        "body poised with subtle natural breathing and gentle tension",
    ),
    (
        re.compile(
            r"\b(?:completely|utterly|totally|perfectly|eerily|dead)\s+"
            r"(?:motionless|immobile|frozen|rigid)\b"
            r"(?!\s+(?:camera|frame|shot|lens|tripod|lake|river|pond|water|ground|street|"
            r"window|glass|rain|snow|air|world|landscape|tundra|ice))",
            re.IGNORECASE,
        ),
        "quietly still with subtle natural breathing and micro-movement",
    ),
    (
        re.compile(r"\b(?:without|never)\s+moving\s+a\s+muscle\b", re.IGNORECASE),
        "with subtle natural breathing and eye micro-movement",
    ),
    (
        re.compile(r"\b(?:goes|going|went|go)\s+limp\b", re.IGNORECASE),
        "relaxes heavily with slow natural breathing",
    ),
)

# Explicit non-standard world/scale/physics rules in visual_bible.rules worth repeating per shot
# so video models do not snap back to ordinary real-world scale or gravity after cuts.
_WORLD_PHYSICS_RULE_RE = re.compile(
    r"\b(?:miniature|tiny\s+(?:\d|human|person|people|character|traveler|singer|figure)|"
    r"\d+(?:\.\d+)?\s*(?:cm|mm|inch(?:es)?)\s+tall|"
    r"giant\s+(?:world|scale|objects?|leaves?|grass|furniture|insects?|raindrops?)|"
    r"oversized\s+(?:world|scale|environment|objects?|surroundings)|"
    r"zero[\s-]?gravity|weightless(?:ness)?|low[\s-]?gravity|inverted\s+gravity|"
    r"reverse\s+gravity|underwater\s+physics|floating\s+mid[\s-]?air|"
    r"world\s+(?:scale|physics)\s+rule|scale\s+rule)\b",
    re.IGNORECASE,
)
_EXCLUSION_RULE_PREFIX_RE = re.compile(
    r"^\s*(?:never\s+show|do\s+not\s+show|don't\s+show|avoid\s+showing|no\s+)",
    re.IGNORECASE,
)

# Unilateral anatomical lateral cues on character sheets (e.g. "scar on her left cheek",
# "crimson fingerless glove on her right hand", "prosthetic left arm").
_VIEWER_OR_BILATERAL_RE = re.compile(
    r"\b(?:viewer'?s?\s+(?:left|right)|frame[\s-]+(?:left|right)|camera[\s-]+(?:left|right)|"
    r"stage\s+(?:left|right)|left\s+and\s+right|both\s+sides?|left[\s-]+to[\s-]+right)\b",
    re.IGNORECASE,
)
_ANAT_HEAD_PARTS = (
    r"cheek|eye|eyebrow|brow|ear|temple|jaw|jawline|lip|nostril|"
    r"side\s+of\s+(?:(?:the|his|her|their)\s+)?(?:face|head|hair)"
)
_ANAT_BODY_PARTS = (
    r"shoulder|arm|forearm|elbow|wrist|hand|palm|fingers?|thumb|sleeve|cuff|"
    r"lapel|chest|breast\s+pocket|pocket|hip|thigh|leg|knee|ankle|boot|shoe|collar|glove"
)
_ANAT_LATERAL_RE = re.compile(
    rf"\b(?P<side>left|right)\s+(?P<part>{_ANAT_HEAD_PARTS}|{_ANAT_BODY_PARTS})\b",
    re.IGNORECASE,
)
_ANAT_HEAD_CHECK_RE = re.compile(rf"^(?:{_ANAT_HEAD_PARTS})$", re.IGNORECASE)
_POSSESSIVE_BEFORE_SIDE_RE = re.compile(
    r"\b(?:his|her|their|the)\s+(?:left|right)\s+(?=(?:"
    + _ANAT_HEAD_PARTS
    + r"|"
    + _ANAT_BODY_PARTS
    + r")\b)",
    re.IGNORECASE,
)
_ARTICLE_ADJ_BEFORE_SIDE_RE = re.compile(
    r"\b(a|an)\s+((?:[a-z]+(?:-[a-z]+)*\s+){1,2})(?:left|right)\s+(?=(?:"
    + _ANAT_HEAD_PARTS
    + r"|"
    + _ANAT_BODY_PARTS
    + r")\b)",
    re.IGNORECASE,
)
_LEADING_SECTION_PREFIX_RE = re.compile(r"^(?:Always|Wearing)\s*:\s*", re.IGNORECASE)

# Rear-view / over-the-shoulder cues where frontal facial features cause actors to spin around.
# Exclude backlighting phrases ("rim light from behind", "candle key from behind left") so
# frontal/3/4 shots with backlight never lose facial features or swap off frontal references.
# Credit: afj176/open-cinema-studio (app/staging.py).
_REAR_VIEW_RE = re.compile(
    r"\b(?:over[\s-]+(?:(?:the|his|her|their)[\s-]+)?(?:[a-z]+'s[\s-]+)?(?:(?:left|right)[\s-]+)?shoulder|"
    r"(?:seen|viewed|filmed|framed|shot|captured|photographed|shown)\s+from\s+behind|"
    # "view"/"frame" only with an explicit "from ... behind": a bare "city view behind her" or
    # "window frame behind him" describes the background of a frontal shot, not the camera.
    r"(?:close[\s-]?up|shot|view|angle|frame|camera)\s+(?:(?:positioned|placed|mounted)\s+)?"
    r"from\s+(?:(?:slightly|just|directly|high|low)\s+)?(?:(?:above|below|left|right)\s+and\s+)?behind|"
    # Exclude background geometry/prop nouns ("sharp angle behind her", "film camera behind her")
    # and foreground-obstruction framing ("shot behind a rain-streaked window", "close-up behind
    # frosted glass") where the camera is shooting past an object toward a frontal subject.
    r"(?<!\bright )(?<!\bsharp )(?<!\bsteep )(?<!\bacute )(?<!\bobtuse )"
    r"(?<!\bvintage )(?<!\bold )(?<!\bantique )(?<!\bfilm )(?<!\bprop )(?<!\btoy )(?<!\bframed )"
    r"(?:close[\s-]?up|shot|angle|camera)\s+(?:(?:positioned|placed|mounted)\s+)?"
    r"(?:(?:slightly|just|directly)\s+)?behind"
    r"(?!\s+(?:(?:a|an|the)\s+)?(?:(?!her\b|him\b|them\b|his\b|their\b)[a-z]+(?:-[a-z]+)*\s+){0,2}"
    r"(?:windows?|glass|panes?|curtains?|veils?|bars|fences?|grates?|mesh|screens?|"
    r"mic(?:rophone)?s?|stands?|counter|desk|tables?|wheels?|windshields?|"
    r"foliage|leaves|branches|smoke|steam|rain|flames?|candles?)\b)|"
    r"(?:rear|back)[\s-]+seat\s+(?:view|angle|shot|camera|pov|perspective)|"
    r"rear[\s-]+(?:view|angle|shot|three[\s-]quarter|3/4)|"
    r"backs?\s+of\s+(?:their|his|her)\s+heads?|"
    r"facing\s+away|"
    r"backs?\s+to\s+(?:the\s+)?(?:camera|lens)|"
    r"backs?\s+turned)\b",
    re.IGNORECASE,
)
_OVER_SHOULDER_MATCH_RE = re.compile(r"^over[\s-]+", re.IGNORECASE)
_OVER_SHOULDER_NON_CAMERA_PREFIX_RE = re.compile(
    r"\b(?:"
    r"sling|straps?|slung|draped?|draping|tossed|thrown|carried|carrying|"
    r"hangs?|hanging|hung|resting|rests?|looped|across|wears?|wearing|"
    r"holds?|holding|glanc(?:e|es|ed|ing)|peeks?|peeking|peers?|peering|"
    r"looks?\s+back|looking\s+back|turning\s+back|turns?\s+back|"
    r"ris(?:e|es|ing)|protrud(?:e|es|ing)|extend(?:s|ing)?|stick(?:s|ing)?|"
    r"fall(?:s|ing)?|spill(?:s|ing)?|cascad(?:e|es|ing)|drift(?:s|ing)?|"
    r"sweep(?:s|ing)?|float(?:s|ing)?|flick(?:s|ing)?|toss(?:es|ing)?"
    r")\b",
    re.IGNORECASE,
)
_OTS_VISIBLE_SUBJECT_RE = re.compile(
    r"\b(?:"
    r"in\s+profile|"
    r"facing\s+(?:screen\s+(?:left|right)|the\s+(?:camera|lens)|forward|him|her|them)|"
    r"eyes\s+(?:locked|fixed|meet(?:ing)?|glanc(?:e|ing)|lift(?:s|ing)?|wide|soft|gazing)|"
    r"(?:her|his|their)\s+(?:face|gaze|eyes|lips|smile|grin|chin|jaw)\b|"
    r"toward\s+the\s+(?:camera|lens)|"
    r"across\s+the\s+(?:table|room|desk|counter|bar|booth)\b"
    r")",
    re.IGNORECASE,
)
_OTS_BEHIND_SHOULDER_RE = re.compile(
    r"\bfrom\s+behind\s+(?:(?:the|a|an|his|her|their)\s+)?(?:[a-z]+'s\s+)?"
    r"(?:(?:left|right)\s+)?shoulder\b",
    re.IGNORECASE,
)
_FRONTAL_FACIAL_CLAUSE_RE = re.compile(
    r"\b(?:eyes?|eyebrows?|brows?|nose|lips?|mouth|jawline|cheeks?|freckles?|beauty\s+mark|"
    r"eyeliner|lipstick|makeup|pupil|gaze)\b",
    re.IGNORECASE,
)
_HEAD_AND_FACE_CLAUSE_RE = re.compile(
    r"\b(?:eyes?|eyebrows?|brows?|eyelashes?|eyelids?|lashes|pupils?|irises?|gaze|"
    r"nose|nostrils?|lips?|lipstick|mouth|teeth|smile|smiling|jaw|jawline|chin|"
    r"cheeks?|cheekbones?|dimples?|forehead|temples?|ears?|earrings?|freckles?|"
    r"beauty\s+mark|eyeliner|makeup|face|facial|beard|mustache|moustache|stubble|"
    r"goatee|sideburns?|hair(?:style|line|cut)?|braids?|braided|ponytail|pigtails?|"
    r"bun|bangs|fringe|curls?|curly|wavy|waves|bob|afro|dreadlocks?|locs|cornrows?|"
    r"buzz[\s-]?cut|shaved\s+head|bald|glasses|spectacles|sunglasses|goggles|"
    r"mask|eyepatch|hat|cap|beanie|beret|fedora|headband)\b",
    re.IGNORECASE,
)
_HAND_ARM_DETAIL_RE = re.compile(
    r"\b(?:hands?|fingers?|fingertips?|thumbs?|knuckles?|palms?|nails?|fingernails?|"
    r"wrists?|wristbands?|forearms?|sleeves?|cuffs?|rings?|signet|watch(?:es)?|"
    r"bracelets?|bangles?|gloves?|mittens?|gauntlets?|armbands?)\b",
    re.IGNORECASE,
)
_FACIAL_ACCESSORY_INVARIANT_RE = re.compile(
    r"\b(?:domino\s+mask|eye\s+mask|masquerade\s+mask|mask|glasses|spectacles|goggles|"
    r"visor|eyepatch|blindfold)\b",
    re.IGNORECASE,
)
_LOWER_BODY_STRICT_RE = re.compile(
    r"\b(?:trousers?|pants?|jeans|skirts?|shorts|boots?|shoes?|sandals?|sneakers?|heels?|"
    r"slippers?|socks?|footwear|barefoot|bare\s+feet|feet|anklets?|soles?|leggings?|tights|"
    r"stockings?|hemlines?|hem|belts?|gloves?|wrists?|wristbands?|bracelets?|"
    r"high[\s-]waisted|knee[\s-]high|mid[\s-]calf|ankle[\s-]length|calf[\s-]length|"
    r"floor[\s-]sweeping|full[\s-]length|gathered\s+skirt)\b",
    re.IGNORECASE,
)
_LOWER_BODY_MEDIUM_RE = re.compile(
    r"\b(?:trousers?|pants?|jeans|skirts?|shorts|boots?|shoes?|sandals?|sneakers?|heels?|"
    r"slippers?|socks?|footwear|barefoot|bare\s+feet|feet|anklets?|soles?|leggings?|tights|"
    r"stockings?|hemlines?|hem|knee[\s-]high|mid[\s-]calf|ankle[\s-]length|calf[\s-]length|"
    r"floor[\s-]sweeping|full[\s-]length)\b",
    re.IGNORECASE,
)
_UPPER_BODY_WARDROBE_RE = re.compile(
    r"\b(?:coat|overcoat|jacket|blazer|hoodie|sweater|turtleneck|shirt|blouse|dress|gown|"
    r"top|vest|corset|collar|neckline|lapels?|sleeves?|shoulders?|hood|scarf|hat|cap|"
    r"earrings?|necklace|pendant|choker|locket)\b",
    re.IGNORECASE,
)
_HEAD_FACIAL_INVARIANT_RE = re.compile(
    r"\b(?:scar|tattoo|chin|forehead|temple|ears?|dimples?|glasses|spectacles|"
    r"beard|mustache|hair|braids?|bangs)\b",
    re.IGNORECASE,
)
_EXPLICIT_TIGHT_FRAMING_RE = re.compile(
    r"\b(?:close[\s_-]*up|head[\s-]+and[\s-]+shoulders|chest[\s-]+up|medium[\s_-]*close|"
    r"tight\s+portrait|bust\s+shot|"
    r"head\s+to\s+(?:the|his|her|their)\s+(?:collarbone|shoulders?|chest|chin)|"
    r"head[\s-]+to[\s-]+collarbone|overhead|top[\s-]down|kneeling|crouching)\b",
    re.IGNORECASE,
)
_SILHOUETTE_RE = re.compile(
    r"\b(?:"
    r"(?:in|as(?:\s+(?:a|an))?)\s+"
    r"(?:(?!crowd\b|audience\b|background\b|distant\b|trees?\b|buildings?\b|"
    r"skyline\b|city\b|mountains?\b|rooftops?\b|doorways?\b|windows?\b|"
    r"marchers?\b|onlookers?\b|bystanders?\b|spectators?\b)"
    r"[a-z]+(?:-[a-z]+)?\s+){0,3}silhouettes?|"
    r"(?:backlit|dark|black|stark|shadowy|rim[\s-]lit|full[\s-]body|profile|side|"
    r"solid|flat|crushed|dim|pure|matte|deep|inky|pitch)\s+"
    r"(?:(?!crowd\b|audience\b|background\b|distant\b|trees?\b|buildings?\b|"
    r"skyline\b|city\b|mountains?\b|rooftops?\b|doorways?\b|windows?\b|"
    r"marchers?\b|onlookers?\b|bystanders?\b|spectators?\b)"
    r"[a-z]+(?:-[a-z]+)?\s+){0,2}silhouettes?|"
    r"silhouetted\s+(?:against|in|by)"
    r")\b",
    re.IGNORECASE,
)
_BACKGROUND_CROWD_SILHOUETTE_PREFIX_RE = re.compile(
    r"\b(?:"
    r"(?:rows?|crowd|sea|wall|mass|line|ranks?|swarm|cluster|chorus)\s+of"
    r"|background\s+(?:crowd|audience|figures?|marchers?|dancers?|onlookers?|"
    r"bystanders?|spectators?|people|students?)"
    r"|surrounded\s+by\s+(?:an?\s+)?(?:[a-z]+\s+){0,3}(?:crowd|group|ring|sea)"
    r")\b",
    re.IGNORECASE,
)
_PLURAL_DISTANT_SILHOUETTE_PREFIX_RE = re.compile(
    r"\b(?:distant|background|far[\s-]+off|anonymous|blurred|soft|secondary|dim)\b",
    re.IGNORECASE,
)
_BACKGROUND_SILHOUETTE_SUFFIX_RE = re.compile(
    r"^\s*(?:"
    r"behind\s+(?:her|him|them|the\s+(?:singer|lead|performer|vocalist|subject)|[A-Z][a-z]+)"
    r"|in\s+the\s+(?:far\s+)?(?:background|distance)"
    r"|at\s+the\s+(?:back|rear|far\s+edge)"
    r")\b",
    re.IGNORECASE,
)
_OVERHEAD_WIDE_RE = re.compile(
    r"\b(?:"
    r"bird'?s[\s-]+eye|"
    r"top[\s-]+down\s+(?:wide|shot|view|angle|camera|frame|framing)|"
    r"overhead\s+(?:wide|shot|view|angle|camera|frame|framing|establishing)|"
    r"(?:camera|shot|view|angle|frame)\s+(?:(?:positioned|placed|mounted)\s+)?directly\s+above|"
    r"looking\s+(?:straight\s+)?down\s+from\s+(?:high\s+)?above"
    r")\b",
    re.IGNORECASE,
)
_MACRO_DETAIL_RE = re.compile(
    r"\b(?:extreme\s+macro|macro\s+close[\s-]?up|tight\s+macro|"
    r"macro\s+(?:detail|shot|view|insert))\b",
    re.IGNORECASE,
)
_PROP_DIM_RE = re.compile(
    r"\b([0-9]+(?:\.[0-9]+)?)\s*(cm|centimeters?|centimetres?|m|meters?|metres?|ft|feet)\b",
    re.IGNORECASE,
)
_HEADROOM_PREFERENCE_RE = re.compile(
    r"\b(?:upper\s+third|headroom|negative\s+space\s+(?:above|in\s+the\s+upper)|"
    r"(?:clean\s+)?empty\s+(?:dark\s+|negative\s+)?(?:wall|space)\s+(?:above|in\s+the\s+upper))\b",
    re.IGNORECASE,
)
_STATIC_CAMERA_MOTION_RE = re.compile(
    r"\b(?:"
    r"(?:static|locked[\s-]?off|locked|fixed|stationary|immobile|unmoving)\s+"
    r"(?:(?:wide|medium(?:[\s-]?close)?|close[\s-]?up|full|establishing|two|tight|overhead|low|high)\s+)?"
    r"(?:camera|tripod|shot|frame|framing|lens|view|angle|hold)|"
    r"tripod[\s-]?locked|"
    r"on\s+a\s+(?:locked|static|fixed|stationary)\s+tripod|"
    r"camera\s+(?:stays?|remains?|holds?)\s+(?:still|static|locked|fixed|steady|stationary|motionless)|"
    r"camera\s+(?:does\s+not|doesn't|never)\s+move|"
    r"(?:no|zero)\s+camera\s+(?:movement|motion)"
    r")\b",
    re.IGNORECASE,
)
_ACTIVE_CAMERA_MOVE_RE = re.compile(
    r"\b(?:"
    r"(?:(?:slow|gentle|subtle|smooth|gradual|steady|rapid|fast|tight|slight|creeping|"
    r"dramatic|sweeping|continuous|weighted|elastic|fluid|delicate|faint|minimal|small|"
    r"lateral|forward|backward|upward|downward|lifting)\s+){1,3}"
    r"(?:push[\s-]?in|pull[\s-]?(?:back|out)|zoom(?:[\s-]?(?:in|out))?|"
    r"dolly(?:[\s-]?(?:in|out|back|forward))?|pan|tilt|orbit|arc|crane|tracking|trucking|"
    r"retreat|pedestal|strafe|glide|drift(?!\s+of\b)|gimbal|handheld)|"
    r"camera\s+(?:(?:slowly|gently|smoothly|gradually|steadily|slightly)\s+)?"
    r"(?:zooms?|pushes?\s+in|pulls?\s+(?:back|out)|dollies|dolly|pans?|tilts?|orbits?|"
    r"arcs?|tracks?|trucks?|pedestals?|strafes?|retreats?|backs?\s+(?:away|up|out)|"
    r"glides?|creeps?|drifts?|moves?|rises?|descends?|swoops?|sweeps?|"
    r"follows?|circles?)|"
    r"push[\s-]?in|pull[\s-]?(?:back|out)|zoom[\s-]?(?:in|out)|"
    r"dolly[\s-]?(?:in|out|back|forward|shot|move)|"
    r"tracking\s+shot|panning\s+shot|tilting\s+shot|orbiting\s+(?:camera|shot)|"
    r"crane\s+(?:shot|up|down)|whip[\s-]?pan|rack[\s-]?zoom|crash[\s-]?zoom|"
    r"handheld\s+(?:camera|shot|sway|drift)"
    r")\b",
    re.IGNORECASE,
)
_MOTION_NEGATION_WORDS = frozenset({"no", "not", "without", "zero", "never", "avoid", "avoiding"})
_LEADING_PHOTOREALISTIC_RE = re.compile(r"^photorealistic\s+", re.IGNORECASE)
_PROFILE_VIEW_RE = re.compile(
    r"(?<!three[- ]quarter\s)(?<!3/4\s)(?<!low\s)(?<!-)\b(?:"
    r"in\s+(?:strict\s+|full\s+|sharp\s+)?side\s+profile|"
    r"in\s+(?:strict\s+|full\s+|sharp\s+)?profile|"
    r"side\s+profile|profile\s+(?:view|shot|angle|portrait))\b",
    re.IGNORECASE,
)
_THREE_QUARTER_VIEW_RE = re.compile(
    r"\b(?:(?:three[\s-]quarters?|3/4)\s+(?:(?:front|side|left|right)\s+)?"
    r"(?:angle|view|profile|shot|turn|pose|portrait|facing)|"
    r"(?:side|low|high|left|right)\s+(?:three[\s-]quarters?|3/4))\b",
    re.IGNORECASE,
)
_EXPLICIT_WIDE_FRAMING_RE = re.compile(
    r"^\s*(?:an?\s+)?(?:(?:extreme|monumental|symmetrical|static|locked(?:[\s-]+off)?|elevated|"
    r"distant|high(?:[\s-]+(?:angle|level))?|low(?:[\s-]+(?:angle|level))?|"
    r"(?:eye|ground|street|waist|chest)[\s-]+level|"
    r"one[\s-]+point(?:\s+perspective)?|two[\s-]+point(?:\s+perspective)?|"
    r"centered|central|frontal|side|lateral|tracking|handheld|crane|dolly|master|"
    r"oblique|aerial|overhead|top[\s-]+down|bird'?s[\s-]+eye|sweeping|panoramic|"
    r"grand|vast|full|deep|broad|architectural|long|establishing)\s+){0,3}"
    r"(?:"
    # "Wide-angle" names a focal length, not framing, when paired with a tight/medium cue
    # (even across a lens qualifier or comma, e.g. "Wide-angle 24mm lens, tight portrait").
    r"wide-angle(?=\s|[,:;.]|$)"
    r"(?!(?:\s+(?:[0-9]+mm\s+)?lens\b)?(?:,\s*)?[^,:;.]*\b"
    r"(?:close[\s_-]*ups?|tight\s+portrait|portrait|head[\s-]+and[\s-]+shoulders|"
    r"chest[\s-]+up|medium[\s_-]*close|medium\s+(?:shot|view|frame|framing)|"
    r"bust\s+shot|macro|insert(?:\s+shot)?|detail\s+shot)\b)"
    r"|"
    # A leading "Wide [adj] smile/eyes/grin ..." describes the face or wardrobe, not framing.
    # Bare "Wide open <landscape>" stays wide while "Wide open mouth/eyes" is excluded via the
    # optional adjective slot; "Wide eye-level" / "Wide eye level" stays wide.
    r"wide(?=\s|[,:;.]|$)"
    r"(?!,?\s+(?:(?:(?!shot\b|frame\b|view\b|angle\b|establishing\b)[a-z]+\s+)?"
    r"(?:smiles?|smiling|grins?|grinning|eyes?\b(?![\s-]+level\b)|eyed|mouth|stare|gaze|"
    r"lips|jaw|nostrils|pupils|cheekbones?|forehead|shoulders|stance|"
    r"brim(?:med)?|lapels?|sleeves?|collar)\b))"
    r"(?![^,:;.]*\b(?:close[\s_-]*ups?|tight\s+portrait|head[\s-]+and[\s-]+shoulders|"
    r"chest[\s-]+up|medium[\s_-]*close|medium\s+(?:shot|view|frame|framing)|"
    r"bust\s+shot|macro|insert(?:\s+shot)?|detail\s+shot)\b)"
    r"|establishing\s+(?:shot|frame|view|angle)\b"
    r"|(?:extreme\s+)?long\s+(?:shot|view|frame|angle)\b"
    r"|panoramic\s+(?:shot|view|frame|vista)\b)",
    re.IGNORECASE,
)
_FOREGROUND_SUBJECT_RE = re.compile(
    r"\b(?:"
    r"near\s+foreground"
    r"|(?:singer|performer|vocalist|musician|player|character|subject|figure|person|band|duo|trio|"
    r"man|woman|girl|boy|standing|seated|sitting|kneeling|crouching|leaning|walking|singing|"
    r"framed|positioned|centered)\s+(?:[a-z]+(?:-[a-z]+)?\s+){0,3}"
    r"(?:right\s+|directly\s+|prominently\s+)?in\s+the\s+(?:near\s+)?foreground"
    r"|close\s+to\s+(?:the\s+)?(?:camera|lens)"
    r")\b",
    re.IGNORECASE,
)
_DISTANT_SUBJECT_RE = re.compile(
    r"\b(?:"
    r"(?:tiny|small|miniature|diminutive|distant|far[\s-]+(?:away|off)|microscopic|"
    r"speck[\s-]+sized|pinpoint)\s+"
    r"(?:[a-z]+(?:-[a-z]+)?\s+){0,2}"
    r"(?:figure|silhouette|person|performer|singer|vocalist|musician|player|character|subject|"
    r"body|form|man|woman|girl|boy|child|kid|student|dancer|rider|walker|walking|standing|"
    r"stands?|sitting|sits?|seated|slumped|hunched|resting|crouched|kneeling|lying|asleep|"
    r"sleeping)"
    r"|(?:solitary|lone)\s+(?:tiny|small|distant)\b"
    r"|(?:dwarfed|swallowed|engulfed)\s+by\s+the\s+"
    r"(?:vast|immense|towering|grand|cavernous|massive|giant|colossal|empty|sprawling)"
    r"|seen\s+from\s+(?:afar|far\s+away|a\s+great\s+distance|high\s+above)"
    r"|occupying\s+(?:a\s+)?(?:tiny|small|minute|minimal)\s+(?:fraction|portion|corner|part)"
    r"\s+of\s+the\s+frame"
    r"|(?:tiny|small|miniature|diminutive|distant)\s+in\s+(?:the\s+)?(?:wide\s+)?frame"
    r")\b",
    re.IGNORECASE,
)
_SUBJECT_NOUN_RE = re.compile(
    r"\b(?:figure|silhouette|person|performer|singer|vocalist|musician|player|pianist|drummer|"
    r"guitarist|character|subject|man|woman|girl|boy|child|kid|student|dancer|rider|"
    r"hunched|slumped|seated|kneeling|crouched|asleep|sleeping)\b",
    re.IGNORECASE,
)
_BACKGROUND_DISTANCE_RE = re.compile(
    r"\b(?:"
    r"(?:tiny|small|far|deep)\s+in\s+the\s+(?:far\s+)?(?:background|distance)"
    r"|(?:at|in|near|toward)\s+the\s+far\s+(?:end|edge|back|corner|rear|row|back[\s-]*row)"
    r")\b",
    re.IGNORECASE,
)
_BOTANICAL_PALM_RE = re.compile(
    r"\b(?:(?:date|coconut|royal|fan|sago|areca|parlor|ponytail|tropical|potted|swaying)\s+palms?|"
    r"palms?(?:[\s-]+(?:trees?|fronds?|leaf|leaves|trunks?|branch(?:es)?|groves?|lined|oil)))\b",
    re.IGNORECASE,
)
_HANDS_DETAIL_RE = re.compile(
    r"\b(?:hands?|fingers?|fingertips?|wrists?|palms?|knuckles?)\b",
    re.IGNORECASE,
)
_HANDS_DETAIL_CUE_RE = re.compile(
    r"\b(?:close[\s-]*up|macro|insert(?:\s+shot)?|detail(?:\s+shot)?|"
    r"(?:close|tight)[\s-]+(?:view|framing|shot|frame|crop)|"
    r"tightly[\s-]+(?:framed|cropped))\b",
    re.IGNORECASE,
)
_HANDS_DETAIL_EXCLUDE_RE = re.compile(
    r"\b(?:face|facial|eyes?|eyebrows?|brows?|lips?|mouth|jaw|jawline|cheeks?|forehead|chin|"
    r"nose|gaze|gazing|portrait|head[\s-]+and[\s-]+shoulders|singing|smiles?|smiling|"
    r"profile|torso|waist)\b",
    re.IGNORECASE,
)
_HANDS_EXCLUDE_NEG_PREFIX_RE = re.compile(
    r"(?:"
    r"\b(?:no|without|neither|nor|never|avoid(?:ing)?|omit(?:ting)?|exclud(?:e|ing)|"
    r"not\s+(?:showing|including|a|an|the|any))\s+"
    r"(?:(?:the|a|an|any|visible|human|showing|including|or|and|nor|"
    r"face|facial|eyes?|head|mouth|lips?|chin|jaw|nose|portrait|profile|torso|waist|"
    r"singer'?s|performer'?s|character'?s)\s+){0,4}"
    r"|\bnon[\s-]+"
    r")$",
    re.IGNORECASE,
)
_HANDS_EXCLUDE_INLINE_PAREN_RE = re.compile(
    r"^\s*\(\s*(?:and|or)\s+[^)]{1,30}\)",
    re.IGNORECASE,
)
_HANDS_EXCLUDE_OUT_SUFFIX_RE = re.compile(
    r"^(?:\s*(?:/|\band\b|\bor\b)\s*(?:the\s+|her\s+|his\s+|their\s+)?"
    r"(?:face|facial(?:\s+features?)?|head|eyes?|eyebrows?|brows?|lips?|mouth|"
    r"jaw|jawline|cheeks?|forehead|chin|nose|neck|ears?|hair|portrait|profile|torso|waist)){0,2}"
    r"(?:\s+(?:is|are|was|were|stays?|remains?|kept|held|left))?"
    r"(?:\s+(?:mostly|largely|mainly|completely|entirely|totally|fully|strictly|"
    r"intentionally|deliberately))?"
    r"\s+(?:"
    r"out\s+of\s+(?:the\s+)?(?:frame|view|shot|camera)"
    r"|off[\s-]?(?:screen|camera|frame)"
    r"|not\s+(?:visible|shown|in\s+(?:the\s+)?(?:frame|view|shot))"
    r"|unseen|hidden|obscured|excluded|absent|cropped\s+out"
    r")\b",
    re.IGNORECASE,
)

_FACE_OBSCURED_RE = re.compile(
    r"\b(?:"
    r"(?:face|head)\s+(?:is\s+)?(?:buried|hidden|pressed|rest(?:s|ing)?(?:\s+down)?|slumped|tucked|"
    r"dropped|cradled|bowed\s+down|face[\s-]*down)\s+(?:in|on|against|into)\s+"
    r"(?:(?:her|his|their|the|both|folded|crossed)\s+){0,2}"
    r"(?:hands?|palms?|arms?|forearms?|elbows?|knees?|desk|table|pillow|lap)"
    r"|(?:both\s+)?(?:hands?|palms?|fingers?)\s+(?:are\s+)?"
    r"(?:cover(?:s|ing)?|press(?:es|ed|ing)?\s+over|rest(?:s|ing)?\s+(?:gently\s+)?over|"
    r"hid(?:e|es|ing)|shield(?:s|ing)?|cup(?:s|ped|ping)?\s+over|"
    r"h(?:o|e)ld(?:s|ing)?\s+over)\s+(?:(?:her|his|their|the)\s+)?(?:(?:closed\s+)?eyes?|face)"
    r"|(?:asleep|sleeping|slumped\s+asleep)\s+(?:with\s+)?(?:(?:her|his|their)\s+)?"
    r"(?:head|face)\s+(?:down|on|against|buried|resting)"
    r"|(?:face|head)\s+(?:completely\s+|fully\s+|entirely\s+)?"
    r"(?:hidden|obscured|concealed|averted\s+away|out\s+of\s+(?:frame|view))"
    r")\b",
    re.IGNORECASE,
)
_STUDIO_SETTING_RE = re.compile(
    r"\b(?:photo(?:graphy)?\s+studio|cyclorama|cyc\s+wall|infinity\s+(?:cove|wall)|"
    r"seamless\s+(?:paper|backdrop|background)|"
    r"(?:white|gray|grey|black|blank)\s+(?:void|studio|backdrop|cyclorama)|"
    r"studio\s+(?:backdrop|background)|soundstage\s+backdrop|limbo\s+backdrop)\b",
    re.IGNORECASE,
)
_GENERIC_PROP_HEAD_STOPWORDS = frozenset(
    {
        "prop",
        "object",
        "item",
        "piece",
        "thing",
        "set",
        "pair",
        "part",
        "unit",
        "wood",
        "wooden",
        "metal",
        "brass",
        "iron",
        "gold",
        "silver",
        "steel",
        "copper",
        "plastic",
        "cloth",
        "fabric",
        "leather",
        "stone",
        "ceramic",
    }
)
_EXTRA_EXCLUSION_PREFIX_RE = re.compile(
    r"^(?:extra|second|third|duplicate|duplicated|additional|other|spare|more|another|"
    r"multiple|empty|unused|stray|background)\b",
    re.IGNORECASE,
)
_INTACT_NEGATION_MODIFIERS = (
    r"a|an|the|any|intact|whole|unbroken|upright|standing|complete|full|single|"
    r"visible|solid|real|actual|remaining|leftover|unharmed|undamaged|original"
)
_DESTROYED_REMAINS_ONLY_RE = re.compile(
    r"\bonly\s+(?:[a-z]+(?:-[a-z]+)?\s+){0,2}(?:splinters?|splintered\s+[a-z]+|shards?|"
    r"broken\s+(?:planks?|timber|boards?|fragments?|pieces?|shards?|wood|staves?)|"
    r"debris|rubble|wreckage|ashes|cinders|fragments?|remains|remnants)\b",
    re.IGNORECASE,
)
_DESTROYED_STATE_PREFIX = (
    r"(?:completely|totally|entirely|utterly)?\s*"
    r"(?:shattered|splintered|smashed|destroyed|demolished|obliterated|pulverized|incinerated|"
    r"gone|absent|missing)"
)
_DESTROYED_STATE_SUFFIX = (
    r"(?:is|was|are|were|has\s+been|have\s+been|lies?|lying)?\s*"
    r"(?:completely|totally|entirely|utterly)?\s*"
    r"(?:shattered\s+(?:into|to)|splintered\s+(?:into|to)|smashed\s+(?:into|to)|"
    r"destroyed|demolished|obliterated|pulverized|incinerated|"
    r"reduced\s+to\s+(?:ashes|splinters|shards|rubble|dust|debris|fragments)|"
    r"burned\s+to\s+ashes|gone|absent|missing)"
)

_ASYMMETRIC_INVARIANT_RE = re.compile(
    r"\b(?:left|right|scars?|tattoos?|patch(?:es)?|prosthetics?|piercings?|"
    r"watch(?:es)?|rings?|moles?|birthmarks?)\b",
    re.IGNORECASE,
)

_NON_REALISTIC_STYLE_RE = re.compile(
    r"\b(?:stylized|anime|manga|cartoon|cel[\s-]?shad\w*|2d\s+animat\w*|"
    r"3d(?:\s+render\w*|\s+animat\w*|\s+cgi)?|cgi|pixar|disney|claymation|stop[\s-]?motion|"
    r"puppet\w*|muppet\w*|marionette\w*|plushie\w*|"
    r"plush\s+(?:puppet|toy|doll|character|creature|animal|figure|aesthetic|style)|"
    r"felt\s+(?:puppet|doll|character|figurine|figure|aesthetic|style)|"
    r"(?:plastic|vinyl|porcelain)[\s-]+(?:doll\w*|toy\w*|world|aesthetic|look|style|pop)|"
    r"fashion[\s-]+doll\w*|dollhouse|mannequin\w*|hyper[\s-]?glossy|camp[\s-]+pop|"
    r"figurine|chibi|mascot|watercolor|oil\s+painting|painterly|comic(?:\s+book)?|illustrat\w+|"
    r"vector\s+art|flat\s+vector|pixel\s+art|low[\s-]?poly|paper[\s-]?cutout|needle[\s-]?felt|"
    r"toy[\s-]?brick|webcomic|doodle|neon|synthwave|vaporwave|cyberpunk|pop\s+art|"
    r"ukiyo[\s-]?e|glossy)\b",
    re.IGNORECASE,
)

_STYLIZED_STYLE_PROPORTIONS_RE = re.compile(
    r"\b(?:puppet\w*|muppet\w*|marionette\w*|plushie\w*|"
    r"plush\s+(?:puppet|toy|doll|character|creature|animal|figure|aesthetic|style)|"
    r"felt\s+(?:puppet|doll|character|figurine|creature|figure|aesthetic|style)|"
    r"claymation|stop[\s-]?motion|chibi|cartoon|mascot|rag[\s-]?doll|"
    r"miniature\s+(?:doll|figure|puppet))\b",
    re.IGNORECASE,
)

_STYLIZED_CHARACTER_PROPORTIONS_RE = re.compile(
    r"\b(?:puppet\w*|muppet\w*|marionette\w*|plushie\w*|"
    r"plush\s+(?:puppet|toy|doll|character|creature|animal|figure|bear|mascot|head|face)|"
    r"felt\s+(?:puppet|doll|character|figurine|creature|figure|face|head)|"
    r"claymation|stop[\s-]?motion|chibi|rag[\s-]?doll|button\s+eyes|"
    r"cartoon\s+(?:character|figure|head|face|animal|protagonist|singer)|"
    r"mascot\s+(?:costume|character|head|suit|figure)|"
    r"miniature\s+(?:doll|figure|puppet)|stylized\s+(?:doll|character|figure))\b",
    re.IGNORECASE,
)


def has_stylized_proportions(style: str, character_text: str = "") -> bool:
    """True when the style or character uses intentionally non-human/oversized-head proportions."""
    return bool(
        (style and _STYLIZED_STYLE_PROPORTIONS_RE.search(style))
        or (character_text and _STYLIZED_CHARACTER_PROPORTIONS_RE.search(character_text))
    )


def is_static_camera_motion_prompt(text: str) -> bool:
    """True when a motion prompt explicitly requests a static/locked camera with no active move."""
    if not text or not _STATIC_CAMERA_MOTION_RE.search(text):
        return False
    for match in _ACTIVE_CAMERA_MOVE_RE.finditer(text):
        prefix = text[max(0, match.start() - 48) : match.start()]
        # Stop negation lookback at clause boundaries so an earlier "no ..." doesn't negate
        # a later active camera move ("no cuts. Slow push-in").
        clause = re.split(r"[.!?;:\n]", prefix)[-1]
        if _NON_SUBJECT_TRAVEL_RE.search(clause):
            continue
        preceding_words = re.findall(r"[a-z]+", clause.lower())[-3:]
        if not any(w in _MOTION_NEGATION_WORDS for w in preceding_words):
            return False
    return True


_PLASTIC_SKIN_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bglass[\s-]+skin\b", re.IGNORECASE), "matte natural skin"),
    (
        re.compile(r"\bdewy\s+(?:skin|complexion|cheeks?|face|finish)\b", re.IGNORECASE),
        "matte natural skin",
    ),
    (
        re.compile(
            r"\b(?:glowing|luminous|radiant|glossy|oily|shiny|waxy|plastic|poreless|smooth)"
            r"\s+(?:skin|complexion)\b",
            re.IGNORECASE,
        ),
        "matte natural skin",
    ),
    (re.compile(r"\bwet\s+skin\b", re.IGNORECASE), "dry matte skin"),
    (re.compile(r"\bporcelain\s+(?:skin|complexion)\b", re.IGNORECASE), "fresh natural skin"),
    (re.compile(r"\bflawless\s+(?:skin|complexion)\b", re.IGNORECASE), "fresh natural skin"),
    (
        re.compile(r"\bairbrushed\s+(?:skin|complexion)\b", re.IGNORECASE),
        "unretouched natural skin",
    ),
    (
        re.compile(r"\b(?:skin|facial|cheek(?:bone)?)\s+glow\b", re.IGNORECASE),
        "matte skin tone",
    ),
    (
        re.compile(
            r"\bshimmer(?:ing|y)?\s+(?:skin|makeup|cheeks?|face|complexion)\b", re.IGNORECASE
        ),
        "matte skin",
    ),
    (re.compile(r"\bdewy\b", re.IGNORECASE), "matte"),
    (re.compile(r"\bporeless\b", re.IGNORECASE), "textured"),
    (re.compile(r"\bflawless\b", re.IGNORECASE), "natural"),
    (re.compile(r"\bairbrushed\b", re.IGNORECASE), "unretouched"),
    (re.compile(r"\bhighlighter\b", re.IGNORECASE), "matte finish"),
)

# Same triggers, mapped for youth-band characters: "matte", "textured" and "dry" read as aged
# skin on teens and early-20s faces, so they get fresh, clear natural wording instead.
_YOUTH_SKIN_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (
        pattern,
        {
            "matte natural skin": "fresh clear natural skin",
            "dry matte skin": "fresh natural skin",
            "unretouched natural skin": "fresh natural skin",
            "matte skin tone": "healthy natural skin tone",
            "matte skin": "fresh natural skin",
            "matte": "fresh",
            "textured": "natural",
            "unretouched": "natural",
            "matte finish": "natural finish",
        }.get(replacement, replacement),
    )
    for pattern, replacement in _PLASTIC_SKIN_REPLACEMENTS
)

_CAMERA_BRAND_JARGON_RE = re.compile(
    r"(?:(?:shot|filmed|captured|lit)\s+)?(?:(?:on|with|by|using)\s+(?:an?\s+)?)?"
    r"\b(?:"
    r"ARRI(?:\s+(?:Alexa(?:\s+(?:Mini(?:\s+LF)?|LF|35|XT|SXT))?|Signature\s+Primes?|Master\s+Anamorphic))?|"
    r"Alexa(?:\s+(?:Mini(?:\s+LF)?|LF|35|XT|SXT))?|"
    r"Panavision(?:\s+(?:C-Series|G-Series|Primo|Millennium|DXL2?))?|"
    r"RED\s+V-?Raptor(?:\s+(?:XL|VV|X))?|"
    r"Sony\s+Venice(?:\s*2)?|"
    r"Cooke(?:\s+(?:Anamorphic(?:/i)?|S4(?:/i)?|Panchro|Speed\s+Panchro))?|"
    r"Aputure(?:\s+(?:1200d|600d|300d|300x|600x|Nova|Amaran|LS|Pro|Storm|Electro)[A-Za-z0-9-]*)*|"
    r"Profoto(?:\s+(?:B10|D2|Pro-11|A10|Softbox)[A-Za-z0-9-]*)*|"
    r"Zeiss\s+Supreme(?:\s+Primes?)?"
    r")\b(?:\s+(?:cinema\s+camera|camera|lens(?:es)?|primes?|anamorphic|lights?|lighting|strobes?))?",
    re.IGNORECASE,
)


_PLASTIC_SKIN_NEG_TERMS = (
    r"(?:airbrushing|airbrushed|dewy|oily|wet|glass[- ]skin(?:ned)?|"
    r"porcelain|highlighter|glossy?|shimmer(?:ing|y)?|sheen|glow(?:ing)?)"
)
_NEGATED_PLASTIC_SKIN_RE = re.compile(
    rf"\b(?:no|never|without)\s+(?:visible\s+)?{_PLASTIC_SKIN_NEG_TERMS}"
    rf"(?:\s*(?:,|or|and)\s*{_PLASTIC_SKIN_NEG_TERMS})*"
    r"(?:\s+(?:skin|sheen|finish|rendering|glow))?\b",
    re.IGNORECASE,
)


def is_realistic_style(style: str) -> bool:
    """True when ``style`` targets live-action photorealism (not stylized/anime/3D/neon)."""
    if not style or not style.strip():
        return True
    return not bool(_NON_REALISTIC_STYLE_RE.search(style))


def sanitize_plastic_skin_words(text: str, *, style: str, youthful: bool = False) -> str:
    """Replace oily/plastic-skin triggers with natural vocabulary for realistic styles.

    ``youthful`` (the shot's lead character is in the youth age band) maps the same triggers to
    fresh, clear wording instead of matte/textured wording that ages young faces.
    """
    if not text or not is_realistic_style(style):
        return text
    cleaned = _NEGATED_PLASTIC_SKIN_RE.sub("", text)
    table = _YOUTH_SKIN_REPLACEMENTS if youthful else _PLASTIC_SKIN_REPLACEMENTS
    for pattern, replacement in table:
        cleaned = pattern.sub(replacement, cleaned)
    return _cleanup_scrubbed_text(cleaned)


def strip_camera_brand_jargon(text: str) -> str:
    """Remove camera, lens, and lighting hardware brand names in favor of optical descriptions."""
    if not text:
        return text
    cleaned = _CAMERA_BRAND_JARGON_RE.sub("", text)
    return _cleanup_scrubbed_text(cleaned)


def strip_still_words(motion_text: str) -> str:
    """Remove still-photography terms from motion prompts so video models stay dynamic.

    Credits & Attribution:
        Inspired by ``GeekatplayStudio/ComfyUI-Music-to-Video``
        (https://github.com/GeekatplayStudio/ComfyUI-Music-to-Video — ``nodes.py:STILL_WORDS``).
    """
    cleaned = _STILL_WORDS_RE.sub("", motion_text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


_ARRANGEMENT_ON_BEAT_RE = re.compile(
    r"\b(?:on|at)\s+(?:the\s+|each\s+|every\s+)?(?:final\s+|heavy\s+|big\s+|sharp\s+)?"
    r"(?:drum\s+fill(?:\s+hit)?|bass\s+drop|beat\s+drop|breakdown\s+hit)\b",
    re.IGNORECASE,
)
_ARRANGEMENT_TOWARD_SECTION_RE = re.compile(
    r"\b(?:toward|into)\s+the\s+(?:coming\s+|next\s+|incoming\s+)?"
    r"(?:chorus|pre[\s-]?chorus|bridge|verse|drop|outro|hook)\b",
    re.IGNORECASE,
)
_INSTRUMENT_ARRANGEMENT_RULES: tuple[tuple[re.Pattern[str], re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\bas\s+the\s+(?:brass|horn)\s+section\s+(?:swells?|rises?|builds?)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:brass\s+(?:instrument|horn|trumpet|trombone|tuba|sax|section)|"
            r"trumpet|trombone|saxophone|tuba|french\s+horn|cornet|bugle|"
            r"brass\s+player|horn\s+player)\b",
            re.IGNORECASE,
        ),
        "as the rhythm rises",
    ),
    (
        re.compile(
            r"\b(?:with|to)\s+the\s+(?:"
            r"(?:swelling|rising|building|soaring|warm|bright|blaring)\s+"
            r"(?:brass(?:\s+(?:section|swell|chords?|hits?))?|horns?(?:\s+(?:section|swell|hits?))?)"
            r"|(?:brass|horn)\s+(?:section|swell|chords?|hits?)"
            r")\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:brass\s+(?:instrument|horn|trumpet|trombone|tuba|sax|section)|"
            r"trumpet|trombone|saxophone|tuba|french\s+horn|cornet|bugle|"
            r"brass\s+player|horn\s+player)\b",
            re.IGNORECASE,
        ),
        "with the rising rhythm",
    ),
    (
        re.compile(
            r"\b(?:with|to|on|at)\s+"
            r"(?:"
            r"(?:the|each|every)\s+"
            r"(?:(?:heavy|sharp|crisp|driving|punchy|tight|steady|deep|loud|soft|offbeat)\s+)?"
            r"(?:snare(?:\s+(?:drum|hits?))?|kick(?:\s+(?:drum(?:\s+hits?)?|hits?))?|"
            r"hi[\s-]?hats?(?:\s+hits?)?|rim[\s-]?shots?(?:\s+hits?)?|"
            r"bass\s+drums?(?:\s+hits?)?|cymbals?(?:\s+(?:crash(?:es)?|swells?|hits?))?|"
            r"percussion(?:\s+hits?)?)"
            r"(?:\s+and\s+(?:the\s+)?"
            r"(?:snare(?:\s+(?:drum|hits?))?|kick(?:\s+(?:drum(?:\s+hits?)?|hits?))?|"
            r"hi[\s-]?hats?(?:\s+hits?)?|rim[\s-]?shots?(?:\s+hits?)?|"
            r"bass\s+drums?(?:\s+hits?)?|cymbals?(?:\s+(?:crash(?:es)?|swells?|hits?))?))?"
            r"|"
            r"(?:(?:heavy|sharp|crisp|driving|punchy|tight|steady|deep)\s+)?"
            r"(?:snare\s+hits?|kick\s+drum(?:\s+hits?)?|hi[\s-]?hat\s+hits?|"
            r"rim[\s-]?shot\s+hits?|bass\s+drum\s+hits?|"
            r"cymbal\s+(?:crash(?:es)?|swells?|hits?)|percussion\s+hits?)"
            r")\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:drum(?:s|mer|kit|sticks?)?|snare|hi[\s-]?hat|rim[\s-]?shot|cymbal|timpani|"
            r"percussion|tambourine|bongo|conga)\b",
            re.IGNORECASE,
        ),
        "on the beat",
    ),
    (
        re.compile(
            r"\b(?:with|to)\s+the\s+(?:swelling|rising|soaring|pulsing|shimmering|building)\s+"
            r"(?:strings?|synths?|synthesizers?|pads?|chords?|piano|guitars?|orchestra)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:violin|cello|viola|harp|string\s+section|orchestra|"
            r"synth|synthesizer|keyboard|piano|guitar)\b",
            re.IGNORECASE,
        ),
        "with the rising rhythm",
    ),
)
_INTENTIONAL_GLOWING_EYES_RE = re.compile(
    r"\b(?:glowing\s+eyes?|luminous\s+eyes?|neon\s+eyes?|laser\s+eyes?|"
    r"emissive\s+eyes?|cybernetic\s+eyes?|supernatural\s+eyes?|demonic\s+eyes?)\b",
    re.IGNORECASE,
)
_EYE_GLOW_MOTION_RE = re.compile(
    r"\b((?:(?:his|her|their|the\s+singer'?s|the\s+character'?s)\s+)?)eyes?\s+"
    r"(?:glow(?:s|ing)?|radiat(?:e|es|ing)\s+(?:warm\s+|golden\s+|amber\s+|yellow\s+|bright\s+)?light|"
    r"flash(?:es|ing)?\s+(?:with\s+)?(?:bright\s+|warm\s+|golden\s+|amber\s+)?light)\b",
    re.IGNORECASE,
)
_EYE_GLISTEN_MOTION_RE = re.compile(
    r"\b((?:his|her|their)\s+)?eyes\s+(glisten(?:s|ing)?)\b",
    re.IGNORECASE,
)
_INTENTIONAL_LIGHT_PULSE_RE = re.compile(
    r"\b(?:strobe|strobing|club\s+lights?|rave|disco|neon\s+sign|firelight|"
    r"flickering\s+(?:candle|flame|fire|bulb|fluorescent)|siren|police\s+lights?)\b",
    re.IGNORECASE,
)
_LIGHT_PULSE_MOTION_RE = re.compile(
    r"\b(light|lighting|lamp(?:light)?|sunlight|moonlight|candlelight|backlight)\s+"
    r"puls(?:es|ing)\s+(?:faintly|softly|gently|warmly|slowly|rhythmically|in\s+time)\b",
    re.IGNORECASE,
)
_LIPSYNC_QUOTED_TIMING_RE = re.compile(
    r"(?:^| )on ['\"][^'\"]{1,40}['\"]",
    re.IGNORECASE,
)
_LIPSYNC_JAW_WIDE_RE = re.compile(
    r"\bjaw\s+(?:opening|drops?|dropping)\s+wide\b",
    re.IGNORECASE,
)
_LIPSYNC_OPEN_VOWEL_RE = re.compile(
    r"\b(?:(?:with|into|in|on)\s+)?(?:(?:a|an|the)\s+)?"
    r"(?:(?:soft|wide|big|rueful|tender|gentle|sustained),?\s+){0,2}"
    r"open\s+vowels?\b",
    re.IGNORECASE,
)
_SCRUB_MULTI_COMMA_RE = re.compile(r"\s*,\s*(?:,\s*)+")
_SCRUB_EMPTY_PARENS_RE = re.compile(r"\(\s*\)")
_SCRUB_COLON_PUNCT_RE = re.compile(r":\s*[,;.]+")
_SCRUB_SPACE_PUNCT_RE = re.compile(r" +([,;:]|\.(?!\.\.)|[!?])")
_SCRUB_PUNCT_BEFORE_STOP_RE = re.compile(r"[,;:]+\s*([.!?])")
_SCRUB_DOUBLE_PERIOD_RE = re.compile(r"(?<!\.)\.\.(?!\.)")
_SCRUB_QUAD_PERIOD_RE = re.compile(r"\.{4,}")
_SCRUB_LEADING_PUNCT_RE = re.compile(r"(^|[.!?]\s+)[,;:]+\s*")
_SCRUB_DANGLING_TAIL_RE = re.compile(
    r"(?:[,;:]? +|(?<=^)|(?<=[.!?] ))"
    r"\b(?:and|or|but|nor|with|without|of|into|onto|toward|towards|featuring|plus|a|an|the)\b"
    r"[,;:]*(?=[.!?;]|$)",
    re.IGNORECASE,
)
_INDEFINITE_ARTICLE_RE = re.compile(r"\b(a|an)\s+([A-Za-z][A-Za-z0-9'-]*)", re.IGNORECASE)
_SILENT_H_ARTICLE_RE = re.compile(r"^(?:hour|honest|honor|honour|heir)", re.IGNORECASE)
_CONSONANT_VOWEL_ARTICLE_RE = re.compile(
    r"^(?:eu|ew|one(?=$|-|ness)|once(?=$|-)|"
    r"uni(?:form|vers|que|t(?=$|s$|ed$|ing$|y$|ies$|ary$|-)|on|son|corn|cycle|sex|"
    r"lateral|fy|fied|fying|directional|polar)|"
    r"use(?:$|d|ful|less|r)|usual|usurp|utensil|utilit|utopi|ukulele|ubiquit|"
    r"uranium|ukrain|ugand|uruguay|utah)",
    re.IGNORECASE,
)
_VOWEL_SOUND_LETTERS = frozenset("AEFHILMNORSX")
_VOWEL_SOUND_INITIALISMS = frozenset(
    {
        "led",
        "leds",
        "suv",
        "suvs",
        "faq",
        "faqs",
        "foh",
        "mba",
        "mfa",
        "mit",
        "mri",
        "nra",
        "nsa",
        "sat",
        "sec",
        "seo",
        "sla",
        "sms",
        "sos",
        "sql",
        "sse",
        "ssh",
        "ssl",
        "sso",
        "xlr",
        "xmas",
    }
)
_CONSONANT_SOUND_INITIALISMS = frozenset(
    {
        "usb",
        "ufo",
        "ufos",
        "url",
        "urls",
        "uk",
        "un",
        "us",
        "usa",
        "uv",
        "ui",
        "ux",
        "uae",
        "upc",
        "ups",
    }
)
_ARTICLE_SKIP_FOLLOWERS = frozenset(
    {
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "if",
        "it",
        "at",
        "in",
        "of",
        "on",
        "as",
        "into",
        "onto",
        "off",
        "about",
        "above",
        "across",
        "after",
        "against",
        "along",
        "among",
        "around",
        "under",
        "until",
        "upon",
    }
)
_ARRANGEMENT_RULE_HINTS: tuple[tuple[str, ...], ...] = (
    ("brass", "horn"),
    ("brass", "horn"),
    (
        "snare",
        "kick",
        "hat",
        "cymbal",
        "percussion",
        "rimshot",
        "rim shot",
        "rim-shot",
        "bass drum",
    ),
    ("string", "synth", "pad", "chord", "piano", "guitar", "orchestra"),
)
_CLOSED_MOUTH_HUM_VERB_RE = re.compile(
    r"\b(hums?|humming)\s+"
    r"(?:(?:softly|gently|quietly|low|along|to\s+(?:himself|herself|themselves))\s+){0,2}"
    r"(?:with\s+)?(?:(?:her|his|their)\s+)?"
    r"(?:"
    r"(?:mouth|lips?)\s+(?:(?:gently|softly|firmly|tightly|quietly)\s+)?"
    r"(?:closed|shut|sealed|pressed\s+(?:shut|closed|together))"
    r"|(?:gently\s+|softly\s+|firmly\s+|tightly\s+|quietly\s+)?"
    r"(?:closed|shut|sealed|pressed)\s+(?:mouth|lips?)"
    r")\b",
    re.IGNORECASE,
)
_VOCAL_HUM_VERB_RE = re.compile(
    r"\b(hums?|humming)\b"
    r"(?=\s+(?:softly|gently|quietly|low|along|to\s+(?:himself|herself|themselves)|"
    r"a\s+(?:soft|quiet|low|gentle)\s+(?:tune|melody|note))\b)",
    re.IGNORECASE,
)
_ENV_HUM_PREFIX_RE = re.compile(
    r"\b(?:neon|sign|signs|light|lights|bulb|bulbs|fluorescent|lamp|lamps|fridge|"
    r"refrigerator|engine|engines|motor|motors|generator|machine|machines|projector|"
    r"fan|fans|city|street|traffic|amp|amplifier|speaker|speakers|radio|transformer|"
    r"wire|wires|room|hall|crowd|wind|drone|synth|organ|chord|bass)\s+(?:[a-z]+\s+)?$",
    re.IGNORECASE,
)
_CLOSED_MOUTH_STATIC_RE = re.compile(
    r"\b(?:(?:with|in)\s+(?:(?:a|an|her|his|their)\s+)?|"
    r"(?:keeping|holding)\s+(?:(?:her|his|their)\s+)?)?"
    r"(?:"
    r"closed[\s-]+mouth(?:\s+(?:hum(?:ming|s)?|melody|tune|smile|expression))?|"
    r"(?:(?:gently|softly|firmly|tightly|quietly)\s+)?"
    r"(?:closed|shut|sealed|pressed)\s+(?:lips?|mouth)"
    r"(?:\s+in\s+(?:a\s+)?(?:(?:soft|gentle|quiet|low|subtle)\s+)?hum)?|"
    r"(?:(?:her|his|their)\s+)?mouth\s+(?:(?:is|stays?|remains?|kept|held)\s+)?"
    r"(?:(?:gently|softly|firmly|tightly|quietly|relaxed\s+and|still|kept|held)\s+){0,2}"
    r"(?:closed|shut|sealed|pressed\s+(?:shut|closed|together))"
    r"(?:\s+in\s+(?:a\s+)?(?:(?:soft|gentle|quiet|low|subtle)\s+)?hum)?|"
    r"(?:(?:her|his|their)\s+)?lips?\s+(?:(?:are|stay|remain|kept|held)\s+)?"
    r"(?:(?:gently|softly|firmly|tightly|quietly)\s+){0,2}"
    r"(?:closed|shut|sealed|pressed\s+(?:shut|closed|together))"
    r"(?:\s+in\s+(?:a\s+)?(?:(?:soft|gentle|quiet|low|subtle)\s+)?hum)?"
    r")\b",
    re.IGNORECASE,
)
_LISTENER_CLOSED_MOUTH_PREFIX_RE = re.compile(
    r"\b(?:listen(?:s|ing)?|watch(?:es|ing)?|react(?:s|ing)?|not\s+singing)\b[^.;!?]{0,40}$",
    re.IGNORECASE,
)


def _needs_an_article(word: str) -> bool:
    """True when English phonetics choose ``an`` rather than ``a`` before ``word``."""
    low = word.lower()
    if len(word) >= 2 and word[0].isalpha() and word[1] in "-0123456789":
        return word[0].upper() in _VOWEL_SOUND_LETTERS
    head = word.split("-", 1)[0]
    head_low = head.lower()
    stem = head[:-1] if (len(head) >= 3 and head.endswith("s") and head[:-1].isupper()) else head
    is_acronym = len(stem) >= 2 and stem.isupper() and stem.isalpha()
    if is_acronym:
        if head_low in _CONSONANT_SOUND_INITIALISMS:
            return False
        if head_low in _VOWEL_SOUND_INITIALISMS:
            return True
        if not any(ch in "AEIOU" for ch in stem):
            return stem[0] in _VOWEL_SOUND_LETTERS
    if _SILENT_H_ARTICLE_RE.match(low):
        return True
    if _CONSONANT_VOWEL_ARTICLE_RE.match(low):
        return False
    return low[0] in "aeiou"


def _fix_indefinite_articles(text: str) -> str:
    """Fix ``a``/``an`` mismatches left behind by clause/modifier scrubbing."""
    if not text:
        return text

    def _replace(match: re.Match[str]) -> str:
        article, word = match.group(1), match.group(2)
        if word.lower() in _ARTICLE_SKIP_FOLLOWERS:
            return match.group(0)
        # Uppercase "A" immediately after a word (e.g., "Room A orange") is a label, not an article.
        if article == "A" and match.start() > 0:
            before = text[: match.start()].rstrip()
            if before and before[-1].isalnum():
                return match.group(0)
        want_an = _needs_an_article(word)
        is_an = article.lower() == "an"
        if want_an == is_an:
            return match.group(0)
        if article.isupper() and len(article) > 1:
            fixed = "AN" if want_an else "A"
        elif article[0].isupper():
            fixed = "An" if want_an else "A"
        else:
            fixed = "an" if want_an else "a"
        return f"{fixed} {word}"

    return _INDEFINITE_ARTICLE_RE.sub(_replace, text)


def _collapse_spaces_if_needed(text: str) -> str:
    if not text:
        return ""
    if "  " in text or text[0].isspace() or text[-1].isspace():
        return " ".join(text.split())
    return text


def _cleanup_scrubbed_text(text: str) -> str:
    """Repair punctuation, dangling conjunctions/prepositions, and ``a``/``an`` after scrubbing."""
    cleaned = _collapse_spaces_if_needed(text)
    if not cleaned:
        return ""
    if "(" in cleaned:
        cleaned = _SCRUB_EMPTY_PARENS_RE.sub("", cleaned)
    if "," in cleaned:
        cleaned = _SCRUB_MULTI_COMMA_RE.sub(", ", cleaned)
    if ":" in cleaned:
        cleaned = _SCRUB_COLON_PUNCT_RE.sub(".", cleaned)
    if any(ch in cleaned for ch in ",.;:!?"):
        cleaned = _SCRUB_SPACE_PUNCT_RE.sub(r"\1", cleaned)
        cleaned = _SCRUB_PUNCT_BEFORE_STOP_RE.sub(r"\1", cleaned)
    for _ in range(4):
        updated = _SCRUB_DANGLING_TAIL_RE.sub("", cleaned)
        if updated == cleaned:
            break
        cleaned = _collapse_spaces_if_needed(updated)
        if any(ch in cleaned for ch in ",.;:!?"):
            cleaned = _SCRUB_SPACE_PUNCT_RE.sub(r"\1", cleaned)
            cleaned = _SCRUB_PUNCT_BEFORE_STOP_RE.sub(r"\1", cleaned)
    if ".." in cleaned:
        cleaned = _SCRUB_DOUBLE_PERIOD_RE.sub(".", cleaned)
        cleaned = _SCRUB_QUAD_PERIOD_RE.sub("...", cleaned)
    if "," in cleaned or ";" in cleaned or ":" in cleaned:
        cleaned = _SCRUB_LEADING_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _collapse_spaces_if_needed(cleaned)
    return _fix_indefinite_articles(cleaned)


def scrub_audio_arrangement_cues(motion_text: str, *, visual_context: str = "") -> str:
    """Replace non-visual musical arrangement cues that cause video models to hallucinate gear.

    Arrangement phrases mentioning instruments (e.g. ``with the swelling brass`` or ``on each
    snare hit``) are scrubbed only when that instrument family is absent from ``visual_context``,
    preserving genuine on-camera band and musician performances.
    """
    cleaned = " ".join(motion_text.split())
    if not cleaned:
        return ""
    low = cleaned.lower()
    if "fill" in low or "drop" in low or "hit" in low:
        cleaned = _ARRANGEMENT_ON_BEAT_RE.sub("on the beat", cleaned)
    if "toward" in low or "into" in low:
        cleaned = _ARRANGEMENT_TOWARD_SECTION_RE.sub("", cleaned)
    for (arr_re, vis_re, repl), hints in zip(
        _INSTRUMENT_ARRANGEMENT_RULES, _ARRANGEMENT_RULE_HINTS
    ):
        if not any(h in low for h in hints):
            continue
        if visual_context and vis_re.search(visual_context):
            continue
        cleaned = arr_re.sub(repl, cleaned)
    return _cleanup_scrubbed_text(cleaned)


def scrub_emissive_eye_glitches(
    motion_text: str, *, visual_context: str = "", style: str = ""
) -> str:
    """Rewrite eye-glow and light-pulse phrasing that triggers emissive I2V color glitches.

    Preserves intentional supernatural/cybernetic glowing eyes and deliberate strobe/club
    lighting when requested in ``visual_context`` or ``style``.
    """
    cleaned = " ".join(motion_text.split())
    if not cleaned:
        return ""
    low = cleaned.lower()
    has_eye = "eye" in low
    has_puls = "puls" in low
    if not has_eye and not has_puls:
        return _cleanup_scrubbed_text(cleaned)
    context = f"{visual_context} {style}" if (visual_context or style) else ""
    if has_eye and (not context or not _INTENTIONAL_GLOWING_EYES_RE.search(context)):
        cleaned = _EYE_GLOW_MOTION_RE.sub(r"\1eyes catch soft ambient light", cleaned)
        if "glisten" in low:

            def _repl_glisten(m: re.Match[str]) -> str:
                prefix = m.group(1) or ""
                verb = m.group(2).lower()
                if verb.endswith("ing"):
                    return f"{prefix}eyes catching soft ambient light"
                return f"{prefix}eyes soften with natural catchlights"

            cleaned = _EYE_GLISTEN_MOTION_RE.sub(_repl_glisten, cleaned)
    if has_puls and (not context or not _INTENTIONAL_LIGHT_PULSE_RE.search(context)):
        cleaned = _LIGHT_PULSE_MOTION_RE.sub(r"\1 shifts gently", cleaned)
    return _cleanup_scrubbed_text(cleaned)


def _hum_to_sing(verb: str) -> str:
    low = verb.lower()
    if low == "humming":
        out = "singing"
    elif low == "hums":
        out = "sings"
    else:
        out = "sing"
    return out.capitalize() if verb and verb[0].isupper() else out


def is_closed_mouth_hum_motion(motion_text: str) -> bool:
    """True when ``motion_text`` explicitly stages a closed mouth, sealed lips, or vocal hum."""
    cleaned = " ".join((motion_text or "").split())
    if not cleaned:
        return False
    low = cleaned.lower()
    if not any(tok in low for tok in ("mouth", "lip", "hum")):
        return False
    if _CLOSED_MOUTH_HUM_VERB_RE.search(cleaned):
        return True
    for match in _VOCAL_HUM_VERB_RE.finditer(cleaned):
        prefix = cleaned[max(0, match.start() - 48) : match.start()]
        if not _ENV_HUM_PREFIX_RE.search(prefix):
            return True
    for match in _CLOSED_MOUTH_STATIC_RE.finditer(cleaned):
        prefix = cleaned[max(0, match.start() - 60) : match.start()]
        if _LISTENER_CLOSED_MOUTH_PREFIX_RE.search(prefix):
            continue
        return True
    return False


def scrub_lipsync_mouth_conflicts(motion_text: str) -> str:
    """Remove lyric-quoted timing cues, jaw mechanics, and closed-mouth/hum contradictions."""
    cleaned = " ".join(motion_text.split())
    if not cleaned:
        return ""
    started_upper = cleaned[0].isupper()
    if "'" in cleaned or '"' in cleaned:
        cleaned = _LIPSYNC_QUOTED_TIMING_RE.sub("", cleaned)
    low = cleaned.lower()
    if "jaw" in low:
        cleaned = _LIPSYNC_JAW_WIDE_RE.sub("singing with expressive intensity", cleaned)
    if "vowel" in low:
        cleaned = _LIPSYNC_OPEN_VOWEL_RE.sub("with natural vocal expression", cleaned)
    if "hum" in low:
        cleaned = _CLOSED_MOUTH_HUM_VERB_RE.sub(lambda m: _hum_to_sing(m.group(1)), cleaned)

        def _replace_vocal_hum(match: re.Match[str]) -> str:
            prefix = cleaned[max(0, match.start() - 48) : match.start()]
            if _ENV_HUM_PREFIX_RE.search(prefix):
                return match.group(0)
            return _hum_to_sing(match.group(1))

        cleaned = _VOCAL_HUM_VERB_RE.sub(_replace_vocal_hum, cleaned)
    if "mouth" in low or "lip" in low or "hum" in low:

        def _strip_closed_mouth(match: re.Match[str]) -> str:
            prefix = cleaned[max(0, match.start() - 60) : match.start()]
            if _LISTENER_CLOSED_MOUTH_PREFIX_RE.search(prefix):
                return match.group(0)
            return ""

        cleaned = _CLOSED_MOUTH_STATIC_RE.sub(_strip_closed_mouth, cleaned)
    cleaned = _cleanup_scrubbed_text(cleaned)
    if started_upper and cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def scrub_freeze_words(motion_text: str) -> str:
    """Replace literal acting-freeze phrasing with living stillness micro-motion cues.

    Video models obey phrases like ``stands frozen in place`` or ``completely motionless``
    literally, locking performers into wax mannequins while leaving environmental nouns
    (``frozen lake``) and camera locks (``static camera``) untouched.
    """
    cleaned = motion_text
    for pattern, replacement in _FREEZE_WORD_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def rewrite_sheet_asymmetry_for_viewer(description: str, layout: str) -> str:
    """Convert unilateral anatomical left/right cues into pure viewer-side panel mappings.

    When a character sheet description places an asymmetric trait anatomically (e.g.,
    ``scar on her left cheek`` or ``glove on her right hand``), image models frequently fail
    to mirror-swap the body detail between front and back panels. Naming both the anatomical
    side and the opposite viewer side in the same prompt also causes models to duplicate the
    detail onto both sides. This rewrites matched unilateral phrases to side-neutral wording
    and appends explicit pure viewer-side panel placement rules for ``layout``.
    """
    text = description.strip()
    if not text:
        return text

    tokens = re.split(r"((?<=[.;])\s+|\s*,\s*)", text)
    rebuilt_tokens: list[str] = []
    mappings: list[str] = []
    seen_targets: set[tuple[bool, str, str]] = set()

    for idx, token in enumerate(tokens):
        if idx % 2 == 1:
            rebuilt_tokens.append(token)
            continue
        stripped = token.strip()
        if not stripped:
            rebuilt_tokens.append(token)
            continue
        if _VIEWER_OR_BILATERAL_RE.search(stripped):
            rebuilt_tokens.append(token)
            continue
        matches = list(_ANAT_LATERAL_RE.finditer(stripped))
        if not matches:
            rebuilt_tokens.append(token)
            continue
        # Only rewrite clauses with a single unambiguous anatomical side (avoid bilateral clauses
        # that contrast "left hand ... right hand" in the same phrase without splitting cleanly).
        sides_in_clause = {m.group("side").lower() for m in matches}
        if len(sides_in_clause) != 1:
            rebuilt_tokens.append(token)
            continue

        anat_side = next(iter(sides_in_clause))
        part = matches[0].group("part").strip()
        is_head = bool(_ANAT_HEAD_CHECK_RE.match(part))
        # Strip the conflicting anatomical word so only viewer-side coordinates appear in prompt.
        neutral = _POSSESSIVE_BEFORE_SIDE_RE.sub("one ", stripped)
        neutral = _ARTICLE_ADJ_BEFORE_SIDE_RE.sub(r"\1 \2", neutral)
        neutral = _ANAT_LATERAL_RE.sub(lambda m: f"one {m.group('part')}", neutral)
        neutral = re.sub(r"\b(?:one\s+){2,}", "one ", neutral, flags=re.IGNORECASE)
        neutral = re.sub(r"\b(?:a|an)\s+one\b", "one", neutral, flags=re.IGNORECASE)
        rebuilt_tokens.append(neutral)

        # Physical viewer-side mapping:
        # Character's anatomical LEFT -> VIEWER'S RIGHT in front views, VIEWER'S LEFT in back views,
        # and visible when profile faces VIEWER'S LEFT.
        front_side = "VIEWER'S RIGHT" if anat_side == "left" else "VIEWER'S LEFT"
        back_side = "VIEWER'S LEFT" if anat_side == "left" else "VIEWER'S RIGHT"
        profile_dir = "VIEWER'S LEFT" if anat_side == "left" else "VIEWER'S RIGHT"
        trait_label = _LEADING_SECTION_PREFIX_RE.sub("", neutral).rstrip(".,;:")

        if layout == "columns":
            if is_head:
                rule = (
                    f"{trait_label}: in the left-top frontal headshot place it on {front_side} "
                    f"(other side clean); in the left-bottom profile headshot turn head toward "
                    f"{profile_dir} so it is clearly visible."
                )
            else:
                rule = (
                    f"{trait_label}: in the center full-body front column place it on "
                    f"{front_side} (other side plain); in the right full-body back column "
                    f"SWAP it to {back_side} (other side plain)."
                )
        elif layout == "headless_3panel":
            if is_head:
                continue
            rule = (
                f"{trait_label}: in the left front column place it on {front_side} "
                f"(other side plain); in the right back column SWAP it to {back_side} "
                f"(other side plain)."
            )
        else:
            if is_head:
                rule = (
                    f"{trait_label}: in frontal and face close-up panels place it on {front_side} "
                    f"(other side clean)."
                )
            else:
                rule = (
                    f"{trait_label}: in frontal panels place it on {front_side} "
                    f"(other side plain); in any back panel SWAP it to {back_side} "
                    f"(other side plain)."
                )
        target_key = (is_head, anat_side, part.lower())
        if target_key not in seen_targets:
            seen_targets.add(target_key)
            mappings.append(rule)

    if not mappings:
        return text
    rebuilt = "".join(rebuilt_tokens).strip()
    if rebuilt and rebuilt[-1] not in ".!?":
        rebuilt = f"{rebuilt}."
    return f"{rebuilt} Strict viewer-side asymmetry: {' '.join(mappings)}"


def is_rear_view_prompt(text: str) -> bool:
    """True when ``text`` stages the primary subject facing away with face out of view."""
    for match in _REAR_VIEW_RE.finditer(text):
        matched_text = match.group(0)
        is_ots = bool(_OVER_SHOULDER_MATCH_RE.match(matched_text)) or bool(
            _OTS_BEHIND_SHOULDER_RE.search(text[max(0, match.start() - 12) : match.end() + 40])
        )
        if is_ots:
            clause_prefix = re.split(r"[.!?;:\n]", text[: match.start()])[-1]
            if _OVER_SHOULDER_NON_CAMERA_PREFIX_RE.search(clause_prefix):
                continue
            # Classic over-the-shoulder (OTS) framing looks past a foreground shoulder toward a
            # facing or profile primary subject; never hide the primary subject's face when the
            # prompt explicitly describes their visible face, eyes, gaze, or profile.
            if _OTS_VISIBLE_SUBJECT_RE.search(text):
                continue
        return True
    return False


def is_silhouette_prompt(text: str) -> bool:
    """True when ``text`` explicitly stages the primary subject as a backlit/dark silhouette."""
    for match in _SILHOUETTE_RE.finditer(text):
        clause_prefix = re.split(r"[,.;:!?()]", text[: match.start()])[-1]
        clause_suffix = re.split(r"[,.;:!?()]", text[match.end() :])[0]
        if _BACKGROUND_CROWD_SILHOUETTE_PREFIX_RE.search(clause_prefix):
            continue
        if _BACKGROUND_SILHOUETTE_SUFFIX_RE.search(clause_suffix):
            continue
        if match.group(0).lower().endswith("s") and _PLURAL_DISTANT_SILHOUETTE_PREFIX_RE.search(
            clause_prefix
        ):
            continue
        return True
    return False


def shot_prompt_hides_mouth(shot: Shot) -> bool:
    """True when ``shot``'s active still or motion prompts stage a rear-view or silhouette."""
    prompt_text = (
        f"{shot.still.prompt_override or shot.still_prompt} "
        f"{shot.video.prompt_override or shot.motion_prompt}"
    ).strip()
    return is_rear_view_prompt(prompt_text) or is_silhouette_prompt(prompt_text)


def is_overhead_wide_prompt(text: str) -> bool:
    """True when ``text`` stages a high overhead / bird's-eye / top-down camera angle."""
    return bool(_OVERHEAD_WIDE_RE.search(text))


def is_macro_detail_prompt(text: str) -> bool:
    """True when ``text`` explicitly requests an extreme/tight macro detail framing."""
    return bool(_MACRO_DETAIL_RE.search(text))


def _is_large_scale_prop(description: str) -> bool:
    """True when a prop description specifies a >= 100 cm (1 m / 3 ft) large-scale object."""
    for match in _PROP_DIM_RE.finditer(description):
        try:
            val = float(match.group(1))
        except ValueError:
            continue
        unit = match.group(2).lower()
        if unit.startswith("c") and val >= 100.0:
            return True
        if unit.startswith("m") and val >= 1.0:
            return True
        if unit.startswith("f") and val >= 3.0:
            return True
    return False


def requests_headroom(style: str, rules: Sequence[str], shot_prompt: str = "") -> bool:
    """True when the project style, production rules, or shot prose asks for upper headroom."""
    return bool(
        (style and _HEADROOM_PREFERENCE_RE.search(style))
        or (shot_prompt and _HEADROOM_PREFERENCE_RE.search(shot_prompt))
        or any(rule and _HEADROOM_PREFERENCE_RE.search(rule) for rule in rules)
    )


def is_profile_view_prompt(text: str) -> bool:
    """True when ``text`` explicitly stages the subject in side profile."""
    return bool(_PROFILE_VIEW_RE.search(text))


def is_three_quarter_view_prompt(text: str) -> bool:
    """True when ``text`` explicitly stages the subject at a three-quarter angle."""
    return bool(_THREE_QUARTER_VIEW_RE.search(text))


_NON_EYE_LEVEL_ANGLE_METADATA_RE = re.compile(
    r"\b(?:"
    r"high(?:[\s-]+(?:angle|oblique|shot|view|camera|tilt|three[\s-]?quarter|3/4))?|"
    r"low(?:[\s-]+(?:angle|oblique|shot|view|camera|tilt|three[\s-]?quarter|3/4))?|"
    r"overhead|top[\s-]+down|bird'?s[\s-]+eye|worm'?s[\s-]+eye|"
    r"(?:ground|floor|street|ankle|knee|waist|hip|seated|table)[\s-]+(?:level|height)|"
    r"upward|downward|dutch|canted|aerial|elevated|steep|looking\s+(?:up|down)|"
    r"from\s+(?:slightly\s+)?(?:above|below)"
    r")\b",
    re.IGNORECASE,
)
_HEIGHT_VANTAGE = r"(?:ground|floor|street|ankle|knee|waist|hip|seated|table)[\s-]+(?:level|height)"
_ANGLE_MODIFIER = (
    r"(?:side|front|frontal|rear|back|left|right|three[\s-]+quarter|3/4|wide|medium|close|"
    r"low|high|tracking|static|handheld)"
)
_CAMERA_NOUN = (
    r"(?:angle|shot|view|camera|frame|framing|perspective|lens|vantage|close[\s-]?up|"
    r"portrait|pov)\b"
)
_NON_EYE_LEVEL_PROSE_RE = re.compile(
    r"\b(?:"
    r"bird'?s[\s-]+eye|worm'?s[\s-]+eye|top[\s-]+down|"
    r"(?:ground|floor|ankle|knee)[\s-]+level|"
    # Set-dressing modifiers ("street-level shopfronts", "knee-height boots", "waist-height
    # railing") only count as camera height when tied to a camera noun or an at/from vantage.
    rf"{_HEIGHT_VANTAGE}(?:[\s-]+{_ANGLE_MODIFIER}){{0,3}}[\s-]+{_CAMERA_NOUN}|"
    rf"(?:camera|lens|shot|view|angle|frame|framed|filmed|captured)\s+(?:[a-z]+\s+){{0,3}}?"
    rf"(?:at|from)\s+(?:a\s+|the\s+)?{_HEIGHT_VANTAGE}|"
    rf"\bfrom\s+(?:a\s+)?{_HEIGHT_VANTAGE}|"
    r"dutch[\s-]+(?:angle|tilt|frame|shot)|canted[\s-]+(?:angle|frame|shot|horizon)|"
    r"(?:slightly\s+)?(?:high|low|steep|elevated|aerial|overhead)"
    r"(?:[\s-]+(?:left|right|side|frontal|front|rear|back|wide|medium|close))?"
    r"[\s-]+(?:angle|angles|oblique|three[\s-]+quarter|3/4|shot|view|frame|framing|"
    r"camera|perspective|tilt|establishing|close[\s-]?up|portrait)"
    r"(?![\s-]+(?:light|lighting|lit|rate|key))|"
    r"(?:close[\s-]?up|medium(?:[\s-]+close)?|wide|shot|view|angle|frame|framing|camera|lens)"
    r"\s+from\s+(?:slightly\s+)?(?:above|below)\b|"
    r"(?:camera|lens|angle|shot|view|frame)\s+(?:is\s+)?(?:positioned|placed|mounted|set|angled|tilted)?\s*"
    r"(?:(?:at|near|close\s+to)\s+(?:the\s+)?)?(?:ground|floor|ceiling|above|below)\b|"
    r"(?:camera|lens|angle|shot|view|frame)\s+(?:is\s+)?(?:angled|tilted|looking|pointing|aimed)\s+"
    r"(?:straight\s+)?(?:up|upward|down|downward)\b|"
    r"(?:angled|tilted)\s+(?:upward|downward)\b|"
    r"(?:upward|downward)[\s-]+(?:angle|tilt|view|shot|perspective|camera|framing)|"
    r"looking\s+(?:straight\s+)?down\s+from\s+(?:high\s+)?above\b|"
    r"(?:shot|filmed|framed|viewed|captured)\s+from\s+(?:(?:high|low|slightly)\s+)?(?:above|below)\b"
    r")\b",
    re.IGNORECASE,
)
_TIGHT_INSERT_CUE_RE = re.compile(
    r"\b(?:insert(?:\s+shot)?|detail\s+shot|(?:extreme|tight)\s+close[\s_-]*up|"
    r"(?:extreme|tight)?\s*macro(?:\s+(?:shot|view|detail|insert))?)\b",
    re.IGNORECASE,
)
_DRAMATIC_BACKLIT_CUE_RE = re.compile(
    r"\b(?:backlit|backlight|rim[\s-]?lit|rim[\s-]?light|chiaroscuro|"
    r"dramatic\s+(?:backlight|rim\s+light|shadow|contrast|silhouette)|"
    r"harsh\s+backlight|stark\s+silhouette)\b",
    re.IGNORECASE,
)
_OPENING_FULL_BODY_WIDE_RE = re.compile(
    r"^\s*(?:an?\s+)?(?:[a-z]+(?:-[a-z]+)?\s+){0,3}"
    r"full[\s-]+(?:body|length)\s+(?:shot|view|frame|framing|portrait)\b",
    re.IGNORECASE,
)
_OPENING_MEDIUM_CLOSE_RE = re.compile(
    r"\b(?:medium[\s_-]*close(?:[\s_-]*up)?(?:\s+(?:shot|view|frame|framing|portrait))?|"
    r"chest[\s-]+up(?:\s+(?:shot|view|frame|framing|portrait))?|bust\s+shot)\b",
    re.IGNORECASE,
)
_OPENING_CLOSE_UP_RE = re.compile(
    r"(?:\b(?:(?:extreme|tight|macro)?\s*close[\s_-]*ups?(?:\s+shot)?|"
    r"(?:extreme|tight)?\s*macro\s+(?:shot|view|detail|insert|framing|frame)|"
    r"detail\s+shot|tight\s+portrait)\b|"
    r"^\s*(?:an?\s+)?(?:tight\s+|macro\s+)?insert\b|\binsert\s+(?:shot|view|frame|framing)\b)",
    re.IGNORECASE,
)
_OPENING_MEDIUM_RE = re.compile(
    r"\b(?:medium\s+(?:shot|view|frame|framing|portrait|two[\s-]*shot)|"
    r"mid[\s-]+shot|half[\s-]+body(?:\s+(?:shot|view|frame|framing))?|"
    r"waist[\s-]+up(?:\s+(?:shot|view|frame|framing|portrait))?|"
    r"knee[\s-]+up(?:\s+(?:shot|view|frame|framing|portrait))?)\b",
    re.IGNORECASE,
)


def has_non_eye_level_angle(camera_angle: str = "", still_prompt: str = "") -> bool:
    """True when ``camera_angle`` or ``still_prompt`` requests a non-eye-level elevation/tilt."""
    if camera_angle and _NON_EYE_LEVEL_ANGLE_METADATA_RE.search(camera_angle):
        return True
    return bool(still_prompt and _NON_EYE_LEVEL_PROSE_RE.search(still_prompt))


def should_adapt_plate_fidelity(
    *,
    framing: Framing,
    camera_angle: str = "",
    still_prompt: str = "",
    silhouette: bool = False,
) -> bool:
    """True when crop, camera angle, or dramatic backlight forbids literal plate copy."""
    if framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
        return True
    if silhouette:
        return True
    if has_non_eye_level_angle(camera_angle, still_prompt):
        return True
    return bool(
        still_prompt
        and (
            _TIGHT_INSERT_CUE_RE.search(still_prompt)
            or is_macro_detail_prompt(still_prompt)
            or is_hands_detail_prompt(still_prompt)
            or _DRAMATIC_BACKLIT_CUE_RE.search(still_prompt)
            or is_silhouette_prompt(still_prompt)
        )
    )


def is_wide_framing_prompt(text: str) -> bool:
    """True when ``text`` opens with an explicit wide, long, or establishing framing cue."""
    return bool(_EXPLICIT_WIDE_FRAMING_RE.search(text))


def is_explicit_wide_prompt(text: str) -> bool:
    """True when ``text`` opens with an explicit wide or establishing framing cue."""
    return is_wide_framing_prompt(text)


def is_distant_subject_prompt(text: str) -> bool:
    """True when ``text`` places the performer small/distant in the scene rather than foreground."""
    if _FOREGROUND_SUBJECT_RE.search(text):
        return False
    if _DISTANT_SUBJECT_RE.search(text):
        return True
    return bool(_SUBJECT_NOUN_RE.search(text) and _BACKGROUND_DISTANCE_RE.search(text))


def has_unnegated_face_focus(text: str) -> bool:
    """True when ``text`` contains a non-negated, in-frame face/portrait focus cue."""
    if not text:
        return False
    for match in _HANDS_DETAIL_EXCLUDE_RE.finditer(text):
        clause_prefix = re.split(r"[,.;:!?()]", text[: match.start()])[-1]
        if _HANDS_EXCLUDE_NEG_PREFIX_RE.search(clause_prefix):
            continue
        tail = _HANDS_EXCLUDE_INLINE_PAREN_RE.sub("", text[match.end() :], count=1)
        clause_suffix = re.split(r"[,.;:!?()]", tail, maxsplit=1)[0]
        if _HANDS_EXCLUDE_OUT_SUFFIX_RE.match(clause_suffix):
            continue
        return True
    return False


def is_hands_detail_prompt(text: str) -> bool:
    """True when ``text`` is a hands/fingers-only insert shot with no face/portrait cues.

    A close-up/macro/insert cue is required: hands merely mentioned in a wider shot ("hands in her
    pockets") do not take the face out of frame. Botanical "palm" phrases and explicit negated or
    out-of-frame face clauses ("no face visible", "face out of frame") are ignored.
    """
    hands_text = _BOTANICAL_PALM_RE.sub(" ", text)
    if not (_HANDS_DETAIL_RE.search(hands_text) and _HANDS_DETAIL_CUE_RE.search(text)):
        return False
    return not has_unnegated_face_focus(text)


def is_non_facial_detail_prompt(text: str) -> bool:
    """True when ``text`` is a hands-only insert or a non-facial macro detail shot."""
    if not text:
        return False
    if is_hands_detail_prompt(text):
        return True
    return is_macro_detail_prompt(text) and not has_unnegated_face_focus(text)


def is_face_obscured_prompt(text: str) -> bool:
    """True when ``text`` stages a face-down, sleeping head-down, or hands-over-face pose."""
    return bool(text and _FACE_OBSCURED_RE.search(text))


def _prop_search_terms(prop_name: str, prop_id: str) -> tuple[list[str], str | None]:
    """Return normalized full prop terms and an optional concrete trailing head noun."""
    terms: list[str] = []
    seen: set[str] = set()
    for raw in (prop_name, prop_id.replace("_", " "), prop_id):
        cleaned = " ".join(raw.strip().casefold().split())
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            terms.append(cleaned)
    head_noun: str | None = None
    for term in terms:
        tokens = [tok for tok in re.findall(r"[a-z0-9-]+", term) if tok]
        if len(tokens) >= 2:
            cand = tokens[-1]
            if len(cand) >= 3 and cand not in _GENERIC_PROP_HEAD_STOPWORDS:
                head_noun = cand
                break
        elif len(tokens) == 1:
            cand = tokens[0]
            if len(cand) >= 3 and cand not in _GENERIC_PROP_HEAD_STOPWORDS:
                head_noun = cand
                break
    return terms, head_noun


def is_prop_excluded_or_destroyed(prop_name: str, prop_id: str, prompt_text: str) -> bool:
    """True when ``prompt_text`` explicitly excludes a prop or describes only destroyed remains.

    Preserves props when only *extra* copies are forbidden (e.g. ``no extra glasses``) or when
    the prompt describes intact worn/weathered props (e.g. ``chipped mug``, ``cracked mirror``).
    """
    text = (prompt_text or "").strip()
    if not text:
        return False
    terms, head_noun = _prop_search_terms(prop_name, prop_id)
    match_terms = list(dict.fromkeys([*terms, *([head_noun] if head_noun else [])]))
    if not match_terms:
        return False

    exclusions = extract_negative_exclusions(text)
    for excl in exclusions:
        if _EXTRA_EXCLUSION_PREFIX_RE.match(excl):
            continue
        for term in match_terms:
            if re.search(rf"\b{re.escape(term)}(?:e?s)?\b", excl, re.IGNORECASE):
                return True

    # Also match longer negated phrases (e.g. "no intact wooden crate visible") while restricting
    # intervening words to articles, intactness adjectives, or tokens from the prop's own name/id
    # so unrelated phrases like "no people around the brass lantern" never false-positive.
    prop_tokens = sorted(
        {
            tok
            for term in terms
            for tok in re.findall(r"[a-z0-9-]+", term)
            if tok and not _EXTRA_EXCLUSION_PREFIX_RE.match(tok)
        }
    )
    allowed_mod_parts = [_INTACT_NEGATION_MODIFIERS, *(re.escape(tok) for tok in prop_tokens)]
    allowed_mod = rf"(?:(?:{'|'.join(allowed_mod_parts)})\s+){{0,3}}"
    neg_patterns = [
        re.compile(
            rf"\b(?:no|without(?:\s+(?:a|an|any))?|free\s+of(?:\s+(?:a|an|any))?)\s+"
            rf"{allowed_mod}{re.escape(term)}(?:e?s)?\b",
            re.IGNORECASE,
        )
        for term in match_terms
    ]
    for clause in re.split(r"[,.;:!?\n]+", text):
        cleaned_clause = clause.strip()
        if not cleaned_clause:
            continue
        if any(pat.search(cleaned_clause) for pat in neg_patterns):
            return True

    # Strip negated clauses before checking whether the prop is requested positively or destroyed.
    positive_text = _EXCLUSION_RE.sub(" ", text)
    destroyed_patterns = [
        (
            re.compile(
                rf"\b{_DESTROYED_STATE_PREFIX}\s+(?:[a-z]+(?:-[a-z]+)?\s+){{0,2}}"
                rf"{re.escape(term)}(?:e?s)?\b",
                re.IGNORECASE,
            ),
            re.compile(
                rf"\b{re.escape(term)}(?:e?s)?\s+{_DESTROYED_STATE_SUFFIX}\b",
                re.IGNORECASE,
            ),
        )
        for term in match_terms
    ]
    for clause in re.split(r"[.!?\n]+", positive_text):
        cleaned_clause = clause.strip()
        if not cleaned_clause:
            continue
        for prefix_pat, suffix_pat in destroyed_patterns:
            if prefix_pat.search(cleaned_clause) or suffix_pat.search(cleaned_clause):
                return True

    if _DESTROYED_REMAINS_ONLY_RE.search(positive_text):
        term_patterns = [
            re.compile(rf"\b{re.escape(term)}(?:e?s)?\b", re.IGNORECASE) for term in match_terms
        ]
        if not any(pat.search(positive_text) for pat in term_patterns):
            return True
    return False


def scrub_frontal_facial_details(description: str, *, preserve_accessories: bool = False) -> str:
    """Remove frontal facial-feature clauses for rear-view/OTS or wide-shot prompt hygiene.

    When ``preserve_accessories=True`` (used for forward-facing wide shots), clauses carrying
    distinctive facial accessories such as masks or glasses are kept so signature wardrobe
    elements are not dropped from wide-shot prompts.

    Credits & Attribution:
        - Rear-view/OTS facial scrubbing inspired by ``afj176/open-cinema-studio``
          (https://github.com/afj176/open-cinema-studio — ``app/staging.py``).
        - Anatomy-noun wide-framing hygiene inspired by ``JavaDerek/music-video-pipeline``
          (https://github.com/JavaDerek/music-video-pipeline — ``prompting.py``).
    """
    clauses = re.split(r"([,;.])", description)
    kept: list[str] = []
    i = 0
    while i < len(clauses):
        part = clauses[i]
        sep = clauses[i + 1] if i + 1 < len(clauses) else ""
        i += 2
        if not part.strip():
            continue
        if _FRONTAL_FACIAL_CLAUSE_RE.search(part) and not (
            preserve_accessories and _FACIAL_ACCESSORY_INVARIANT_RE.search(part)
        ):
            continue
        kept.append(part.strip() + sep)
    cleaned = _cleanup_scrubbed_text(" ".join(kept).strip().rstrip(",;").strip())
    if not re.search(r"[A-Za-z0-9]", cleaned):
        return description
    return cleaned


def scrub_head_and_facial_details(description: str, *, allow_empty: bool = False) -> str:
    """Remove facial and hair clauses for hands-only / non-facial macro inserts.

    Preserves hand, wrist, sleeve, cuff, ring, watch, glove, bracelet, and clothing-arm details
    so tight detail frames stay consistent without pulling the model toward a head/face portrait.
    """
    clauses = re.split(r"([,;.])", description)
    kept: list[str] = []
    i = 0
    while i < len(clauses):
        part = clauses[i]
        sep = clauses[i + 1] if i + 1 < len(clauses) else ""
        i += 2
        if not part.strip():
            continue
        if _HEAD_AND_FACE_CLAUSE_RE.search(part) and not _HAND_ARM_DETAIL_RE.search(part):
            continue
        kept.append(part.strip() + sep)
    cleaned = _cleanup_scrubbed_text(" ".join(kept).strip().rstrip(",;").strip())
    if not re.search(r"[A-Za-z0-9]", cleaned):
        return "" if allow_empty else description
    return cleaned


def scrub_lower_body_wardrobe(
    description: str, *, include_waist: bool = True, allow_empty: bool = False
) -> str:
    """Remove lower-body garment clauses (pants, skirts, boots) from tight-shot prompts.

    Image-edit models zoom out from close-ups/medium-close shots when the prompt names trousers,
    skirts, belts, or boots. Keeping only upper-body/collar/hair clothing details holds tight
    framing on the face and shoulders.
    """
    pattern = _LOWER_BODY_STRICT_RE if include_waist else _LOWER_BODY_MEDIUM_RE
    kept: list[str] = []
    for raw_sentence in re.split(r"(?<=[.;])\s+", description.strip()):
        sentence = raw_sentence.strip()
        if not sentence:
            continue
        if not pattern.search(sentence):
            kept.append(sentence)
            continue
        # Drop pure lower-body sentences wholesale (e.g. "She wears simple, flat leather shoes.")
        # instead of leaving dangling stubs like "She wears simple.", while keeping sentences that
        # also carry upper-body garments or facial/head invariants (e.g. "freckles across nose,
        # silver belt").
        if not (
            _UPPER_BODY_WARDROBE_RE.search(sentence)
            or _FRONTAL_FACIAL_CLAUSE_RE.search(sentence)
            or _HEAD_FACIAL_INVARIANT_RE.search(sentence)
            or (not include_waist and _HAND_ARM_DETAIL_RE.search(sentence))
        ):
            continue
        clauses = re.split(r"([,;.])", sentence)
        sent_kept: list[str] = []
        i = 0
        while i < len(clauses):
            part = clauses[i]
            sep = clauses[i + 1] if i + 1 < len(clauses) else ""
            i += 2
            if not part.strip():
                continue
            if pattern.search(part):
                # Keep upper-body garment noun phrases when only a length modifier (e.g. mid-calf)
                # was attached inside the same clause.
                if _UPPER_BODY_WARDROBE_RE.search(part):
                    stripped = re.sub(
                        r"\b(?:mid[\s-]calf|ankle[\s-]length|calf[\s-]length|"
                        r"floor[\s-]sweeping|full[\s-]length)\b",
                        "",
                        part,
                        flags=re.IGNORECASE,
                    )
                    stripped = re.sub(r"\s{2,}", " ", stripped).strip()
                    if stripped and not pattern.search(stripped):
                        sent_kept.append(stripped + sep)
                continue
            sent_kept.append(part.strip() + sep)
        rebuilt = _cleanup_scrubbed_text(" ".join(sent_kept).strip().rstrip(",;").strip())
        if re.search(r"[A-Za-z0-9]", rebuilt):
            kept.append(rebuilt)
    cleaned = _cleanup_scrubbed_text(" ".join(kept).strip().rstrip(",;").strip())
    if not re.search(r"[A-Za-z0-9]", cleaned):
        return "" if allow_empty else description
    return cleaned


_LOW_PRIORITY_TAIL_PREFIXES: tuple[str, ...] = (
    "Style:",
    "Palette:",
    "Lighting:",
    "Production notes:",
    "Avoid camera choices:",
    "Avoid lighting choices:",
)
_TRAILING_DANGLING_WORDS = frozenset(
    {
        "a",
        "across",
        "against",
        "along",
        "although",
        "among",
        "an",
        "and",
        "any",
        "around",
        "as",
        "at",
        "behind",
        "below",
        "beneath",
        "beside",
        "between",
        "beyond",
        "both",
        "but",
        "by",
        "carrying",
        "deeply",
        "draped",
        "each",
        "every",
        "facing",
        "fastened",
        "featuring",
        "firmly",
        "for",
        "from",
        "gently",
        "her",
        "his",
        "holding",
        "in",
        "inside",
        "into",
        "its",
        "leaning",
        "lightly",
        "lined",
        "looking",
        "my",
        "near",
        "nor",
        "of",
        "off",
        "on",
        "onto",
        "or",
        "our",
        "out",
        "over",
        "paired",
        "past",
        "pinned",
        "plus",
        "quite",
        "rather",
        "revealing",
        "rising",
        "showing",
        "sits",
        "sitting",
        "slightly",
        "so",
        "softly",
        "standing",
        "some",
        "such",
        "that",
        "the",
        "their",
        "these",
        "this",
        "those",
        "though",
        "through",
        "throughout",
        "to",
        "toward",
        "towards",
        "trimmed",
        "tucked",
        "under",
        "underneath",
        "upon",
        "very",
        "via",
        "wearing",
        "whereas",
        "which",
        "while",
        "who",
        "whose",
        "with",
        "within",
        "without",
        "yet",
        "your",
    }
)
_CLAUSE_BOUNDARY_RE = re.compile(r"(?:[,;—–]|\s-\s)")


def _strip_dangling_tail(chunk: str) -> str:
    """Remove unbalanced openers, trailing punctuation, and dangling trailing function words."""
    text = chunk.rstrip(" ,;:-—–")
    if text.count('"') % 2 == 1:
        text = text[: text.rfind('"')].rstrip(" ,;:-—–")
    if text.count("(") > text.count(")"):
        text = text[: text.rfind("(")].rstrip(" ,;:-—–")
    words = text.split()
    while words:
        last = words[-1].rstrip(" ,;:-—–")
        if not last or last.lower() in _TRAILING_DANGLING_WORDS:
            words.pop()
            if words:
                words[-1] = words[-1].rstrip(" ,;:-—–")
            continue
        break
    return " ".join(words).rstrip(" ,;:-—–")


def _trim_sentence_to_budget(sentence: str, max_chars: int) -> str:
    """Trim a single long sentence cleanly on a clause or word boundary within ``max_chars``."""
    if len(sentence) <= max_chars:
        return sentence
    if max_chars <= 1:
        return ""
    # Reserve 1 char for a trailing period when truncating mid-sentence.
    cutoff = max_chars - 1
    raw_chunk = sentence[:cutoff]
    min_clause_len = max(18, cutoff // 3)
    # Prefer a clean clause boundary (comma, semicolon, dash) when enough prose precedes it.
    clause_candidates = [
        m.start() for m in _CLAUSE_BOUNDARY_RE.finditer(raw_chunk) if m.start() >= min_clause_len
    ]
    chunk = ""
    for pos in reversed(clause_candidates):
        candidate = _strip_dangling_tail(raw_chunk[:pos])
        if len(candidate) >= min_clause_len:
            chunk = candidate
            break
    if not chunk:
        word_chunk = raw_chunk
        if cutoff < len(sentence) and sentence[cutoff] not in " \t\n,.;:!?—–" and " " in word_chunk:
            word_chunk = word_chunk.rsplit(" ", 1)[0]
        chunk = _strip_dangling_tail(word_chunk)
    if not chunk:
        return ""
    if chunk[-1] not in ".!?":
        chunk = f"{chunk}."
    return chunk


def fit_prompt_budget(prompt: str, max_chars: int, *, keep_tail: int = 2) -> str:
    """Trim ``prompt`` to ``max_chars`` on sentence boundaries, pinning head and continuity tail.

    Verbose trailing bible/metadata clauses (``Style:``, ``Palette:``, ``Lighting:``,
    ``Production notes:``, ``Avoid camera/lighting choices:``) are demoted to optional fill so
    they never crowd out the shot's leading subject/action sentences under tight prompt budgets.

    Credits & Attribution:
        Head + continuity-tail prompt budgeting inspired by
        ``GeekatplayStudio/ComfyUI-Music-to-Video``
        (https://github.com/GeekatplayStudio/ComfyUI-Music-to-Video — ``nodes.py:_fit_prompt``).
    """
    text = prompt.strip()
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) <= 1:
        return text[:max_chars].rstrip()

    head = sentences[0]
    eff_tail = min(keep_tail, len(sentences) - 1) if keep_tail > 0 else 0
    raw_tail = sentences[-eff_tail:] if eff_tail > 0 else []
    raw_middle = sentences[1 : len(sentences) - eff_tail]

    # Pin non-standard world/scale rules into the protected tail even if Style/bans follow them.
    pinned_world = [s for s in (*raw_middle, *raw_tail) if s.startswith("World rule:")]
    raw_middle = [s for s in raw_middle if not s.startswith("World rule:")]

    # Demote verbose trailing metadata clauses so shot action prose always wins over boilerplate.
    pinned_tail: list[str] = []
    optional_tail: list[str] = []
    for sent in raw_tail:
        if sent.startswith("World rule:"):
            continue
        if sent.startswith(_LOW_PRIORITY_TAIL_PREFIXES):
            optional_tail.append(sent)
        else:
            pinned_tail.append(sent)

    tail = [*pinned_world, *pinned_tail]
    reserved = len(head) + sum(len(t) + 1 for t in tail)
    if reserved >= max_chars:
        tail_str = " ".join(tail)
        if tail_str and len(tail_str) < max_chars:
            head_budget = max_chars - len(tail_str) - 1
            if head_budget >= 20:
                return f"{head[:head_budget].rstrip()} {tail_str}"
            return tail_str[:max_chars].rstrip()
        joined = " ".join([head, *tail])
        return joined[:max_chars].rstrip()

    chosen_mid: list[str] = []
    used = reserved
    for sent in raw_middle:
        if used + len(sent) + 1 <= max_chars:
            chosen_mid.append(sent)
            used += len(sent) + 1
            continue
        # Preserve a word-boundary slice of the first leading content sentence that exceeds the
        # remaining budget rather than skipping past the shot's core subject/action for later
        # boilerplate clauses.
        if not sent.startswith(_LOW_PRIORITY_TAIL_PREFIXES):
            remaining = max_chars - used - 1
            if remaining >= 40:
                snippet = _trim_sentence_to_budget(sent, remaining)
                if snippet:
                    chosen_mid.append(snippet)
                    used += len(snippet) + 1
            break

    chosen_opt: list[str] = []
    for sent in optional_tail:
        if used + len(sent) + 1 <= max_chars:
            chosen_opt.append(sent)
            used += len(sent) + 1

    return " ".join([head, *chosen_mid, *chosen_opt, *tail])


def inject_multicut_timestamps(
    sub_descriptions: Sequence[str],
    shot_duration: float,
    beat_offsets: Sequence[float] = (),
) -> str:
    """Deterministically prepend beat-locked ``[Shot N] At MM:SS.mmm`` cues to multi-cut prose.

    Keeps the LLM writer timestamp-free so sub-cut timings never hallucinate or drift out of
    order.

    Credits & Attribution:
        Timestamp-free LLM writer contract inspired by ``hodgemann/mondo-music-video``
        (https://github.com/hodgemann/mondo-music-video — ``mmv/engine/schema.py``).
    """
    cleaned = [s.strip() for s in sub_descriptions if s.strip()]
    if not cleaned:
        return ""
    n = len(cleaned)
    dur = max(0.2, shot_duration)
    min_gap = min(0.1, (dur - 0.05) / max(1, n - 1)) if n > 1 else 0.1
    raw_times = [dur * k / n for k in range(n)]
    times = [0.0]
    for idx, target in enumerate(raw_times[1:], start=1):
        max_time = (dur - 0.05) - (n - 1 - idx) * min_gap
        if beat_offsets:
            nearest = min(beat_offsets, key=lambda b: abs(b - target))
            chosen = (
                nearest
                if abs(nearest - target) <= 0.35 and times[-1] + min_gap < nearest <= max_time
                else target
            )
        else:
            chosen = target
        times.append(min(max_time, max(times[-1] + min_gap, chosen)))

    lines: list[str] = []
    for idx, (t, desc) in enumerate(zip(times, cleaned), start=1):
        mins = int(t // 60)
        secs = t - mins * 60
        verb = "Opens on" if idx == 1 else "Hard cut to"
        lines.append(f"[Shot {idx}] At {mins:02d}:{secs:06.3f}, {verb}: {desc}")
    return " ".join(lines)


AUDIO_LISTEN_SYSTEM = """You are a music supervisor listening directly to a finished song so a
music video director (who will read your notes alongside the lyrics) can hear what the audio
actually sounds like. Describe ONLY what you hear in the track—never invent visuals or plot.
Write every field in English.

- meter_and_groove: time signature and rhythmic feel (for example '3/4 waltz sway', '6/8 lilt',
  '4/4 driving post-punk pulse', rubato, half-time breakdown, swing). Call out any waltz or
  triple-meter feel explicitly.
- instrumentation_and_texture: actual instruments and timbral quality you hear (e.g. music box,
  bowed cello, pipe organ, detuned piano, distorted guitar, dry acoustic fingerpicking, lush
  synth pads, stark reverb vs. intimate close-mic dryness).
- vocal_character: number of singers, vocal registers, phrasing, emotional grit/fragility/restraint,
  how voices interact (solo, call-and-response, unison/harmony), and any clearly sung proper names
  or key words if they clarify the lyrics (for example when a sung name may be misheard in a
  transcript).
- atmosphere_and_subtext: the genuine sonic atmosphere evoked by the arrangement and vocal tone
  (e.g. gothic/haunted/uncanny, candlelit/theatrical, sunlit/warm, defiant/metallic, brittle/grief-
  stricken). Note explicitly when the audio feels darker, eerier, or more dramatic than a plain
  genre label would suggest.
- key_musical_turns: 2 to 6 concrete musical turning points in song order (drops, bridge strips,
  sudden silences, dynamic swells, tempo/meter shifts, vocal breakdowns) that the edit and visual
  arc should honor."""

BIBLE_SYSTEM = """You are the director of a music video that balances performer shots with
cutaways. First interpret the song's meaning and musical style, then write the visual bible that
every shot will follow.
Write every field in English even when the lyrics or style brief are in another language or mix
languages, because downstream image and video models take English prompts. Every 'id' field MUST
use ASCII lowercase letters, digits, and underscores only (romanize non-Latin names for ids, such
as id='sakura' with name='さくら').

- interpretation: before designing any visuals, analyze what the song is conveying as a director:
  - meaning: two to four sentences on what the song is really about beneath the literal words —
    its core theme, emotional conflict, and subtext.
  - tone: one sentence on the emotional register and attitude (e.g. 'wistful and restrained,
    never melodramatic', 'defiant and ironic', 'haunted and intimate').
  - music_feel: one to two sentences on how the musical style, key/mood, instrumentation, dynamics,
    and vocal delivery translate into visual rhythm, lighting contrast, and movement.
  - visual_motifs: 2 to 5 short recurring visual motifs, chapter artifacts, or symbols grounded in
    the song's meaning (for abstract/atmospheric songs, choose cohesive thematic motifs rather than
    throwaway single-line nouns; for chronological, biographical, or narrative-chapter songs, anchor
    concrete tactile artifacts and milestone props that carry each chapter forward).
  - literal_traps: 2 to 5 abstract or metaphorical lyric cliches to cross out and avoid depicting
    as literal symbols (for example, never stage literal 'driving through the rain' or a giant
    hourglass for 'time'; translate abstract metaphors into visual subtext; never cross out
    concrete story locations, characters, or physical plot events explicitly requested in the
    director guidance or literal narrative lyrics; leave empty [] on instrumental tracks).
  - lyric_music_friction: one sentence on any irony, contrast, or tension between the lyrics and
    the musical arrangement.
  - anchor_lines: 3 to 5 key lyric phrases carrying the song's emotional thesis, reserved for
    hero/eye-contact frames (empty [] on instrumental tracks).
  - napkin_motif: one concrete, 5-second-sketchable thumbnail silhouette or frame (The Napkin Test).
  - section_beats: one entry per song section, in order, using the EXACT section names listed
    under SONG SECTIONS (do not invent or rename sections), serving as the Layer 2 scene-by-scene
    treatment connecting each scene to the overall story or emotional arc, each with:
    - section: exact section name from SONG SECTIONS.
    - emotion: the emotional state or shift in this section.
    - story_function: how this scene advances the overall film (e.g. world setup, inciting turn,
      rising complication, midpoint shift, climax, resolution, or atmospheric release).
    - entry_state: concrete physical or emotional starting state handing off from the prior scene.
    - visual_beat: what happens visually or narratively here to express the lyrics and music,
      including how light, contrast, and color temperature shift with the section's energy.
    - blocking: character spatial staging and relationship in this section (e.g. solo protagonist,
      characters separated across distinct spaces or elevations, pursuing, or reunited together —
      explicitly state when cast members must stay in separate frames until a later payoff).
    - beat_progression: ordered list of 2 to 5 sequential visual or story beats within this scene
      so consecutive shots advance chronologically from entry_state to exit_state instead of
      repeating the same static pose or image.
    - exit_state: concrete physical or emotional ending state handing off into the next scene.
    - camera_energy: how shot scale, pacing, and performance intensity should feel here.
    - target_asl_sec: Step 7 target average shot length in seconds for this section (shorter in
      choruses/peaks, longer in verses/breakdowns).
    - shot_scale_progression: ordered list of framings from wide, medium, medium_close, close_up
      charting the section's scale arc.
    - visual_setup: Step 6 Setup tier ('A'-'E') active in this section.
    - is_flashback: true when this section depicts a flashback, memory, or earlier timeline (so
      characters may wear earlier wardrobe states without breaking present-day continuity); false
      otherwise.
    Every section_beats entry MUST strictly obey all 'rules', 'exclusions', 'camera_bans', and
    'lighting_bans'—never write a section beat that contradicts a production rule or exclusion.
- concept: two to four sentences on the visual idea that ties the video together, grounded directly
  in 'interpretation' (meaning, tone, music_feel, and visual_motifs). Weave three threads through
  the video rather than illustrating abstract metaphors as literal cliches: a grounded performance
  anchor (the performers in one or two primary performance spaces alongside the remaining
  story/cutaway sets), a wordless story or metaphor thread with its own physical cause and effect
  (or, on chronological, biographical, or story-driven songs, a concrete chapter-by-chapter visual
  arc preserving the song's specific period, civic, or real-world environments and tactile
  artifacts rather than flattening the story into an abstract lone narrator in generic rooms), and
  tactile sensory cutaways (texture, light, hands, artifacts, weather) used as rhythmic punctuation.
- characters: every distinct singer, vocalist, or on-camera band/group member indicated by the
  style brief, section headers, or lyrics (one entry for a solo track; two for a duet; one per
  member or named character for a band, group, or theatrical piece — larger collectives of 6+
  members may still include every performer in the cast roster and cut between solos, duets, and
  3-5 person subgroups across shots). Match every character's gender
  presentation and total cast size strictly to the vocal cues in the style brief and lyrics (for
  example, a solo female vocal track must have exactly one female lead; never invent unmentioned
  co-characters or reuse example names). Always list the primary/lead vocalist FIRST in
  'characters' (non-singing narrative characters, if any, come after the vocalist(s)). Any
  recurring non-singing story figure, antagonist, or creature appearing in two or more shots (even
  as a silhouette or distant presence) should also get its own dedicated entry here (after the
  vocalist(s)) or in 'props' with a locked form so its silhouette never mutates across shots. Every
  singer or recurring performer MUST have their own entry in 'characters' with:
  - id: short ASCII lowercase identifier (letters, digits and underscores, e.g. 'lead_vocal',
    'vocalist_1', 'vocalist_2', 'guitarist').
  - name: display name or role invented specifically for this song (never copy generic example
    names from instructions).
  - age: the apparent age as a number or short range (e.g. '19', 'early 20s', 'mid 40s'),
    consistent with 'appearance'. It selects age-appropriate skin wording for every image.
  - appearance: one dense paragraph on that person's PERMANENT physical look: exact age stage
    calibrated faithfully to the lyrics, setting, and style brief (e.g. a high-school or
    coming-of-age story MUST depict genuinely youthful late-teen / 18-19-year-old facial
    structure with softer cheeks/jawline and fresh clear natural skin rather than hedging upward
    into mid-20s or 30s), gender presentation, face shape, skin tone, age-appropriate natural
    skin (for teens and early-20s: fresh, clear, natural unretouched skin—NEVER add aging tokens
    such as 'visible pores', 'dry matte finish', 'under-eye shadows', 'hollowed cheeks', 'fine
    lines', or 'weathered' onto young characters; for characters explicitly in their 30s+ or
    weathered/rugged roles: matte natural skin texture with subtle unevenness, light expression
    lines, and real facial asymmetry), eyes, brows, nose, lips, hair
    (cut, length, parting, individual strands and flyaways), makeup, build, and any identifying
    marks explicitly requested in the style brief (give the side as anatomical left or right, but
    avoid inventing tiny single-sided facial scars or moles unless explicitly requested, because
    image-edit models routinely mirror or drop them). Unless the style brief intentionally
    requests a glossy, plastic-doll, high-fashion, fantasy, or surreal pop-art aesthetic, forbid
    CGI-like airbrushed, dewy, highlighter, or glass-skin gloss so the person reads as a real
    unretouched photograph at their true age, and ground characters as ordinary, relatable
    real-world people (everyday faces and believable proportions rather than hyper-idealized
    supermodels). Do not describe clothing here.
    It must be precise enough that an image model draws the same person every time. Do not
    describe a real, identifiable person.
  - wardrobe: that person's costume states in the order they appear in the song. Each has a short
    id (lowercase letters, digits and underscores) and a COMPLETE head-to-toe description of
    everything worn in that state (outerwear/top, trousers/skirt, footwear, fabric texture, weave,
    and natural drape — omitting trousers/footwear causes cropped legs on reference sheets). Never
    contradict the character's 'invariants' (for example, do not write 'no jewelry' if 'invariants'
    includes a necklace or earrings). When a later state removes an outer layer (e.g. jacket off,
    coat off, hat off), describe ONLY what is actively worn on the body now head to toe—NEVER
    name the removed garment (writing 'jacket removed' or 'without coat' causes image models to
    draw the removed garment back onto the subject). Whenever headwear or a hood
    changes during the video (such as hat on vs. hat off, or hood up vs. hood down), model each
    headwear state as its own distinct wardrobe state (e.g. 'hat_on' and 'hat_off', or
    'hood_up' and 'hood_down') and NEVER place removable hats, caps, or hoods inside permanent
    'appearance' or 'invariants'. Only add a new state when clothing or headwear actually
    changes—never for poses, props, or rooms. Describe ONLY wearable garments, headwear, footwear,
    and worn/carried personal accessories on a standing figure—NEVER include beds, furniture,
    blankets, sheets, quilts, pillows, chairs, desks, vehicles, room staging, or lying/seated
    posture inside wardrobe descriptions (put furniture, bedding, and posture in shot descriptions
    instead). Keep garments physically coherent and naturally layered (never combine mutually
    exclusive fastenings such as wearing both a belt and suspenders at once, and ensure any
    'invariants' jewelry sits naturally with the neckline rather than floating awkwardly over a
    buttoned dress necktie unless intentionally styled that way). Use one state if their costume
    never changes.
  - invariants: optional short phrase listing signature accessories or visual details that must
    survive across every costume change (e.g. symmetric earrings or a distinctive pendant). Prefer
    symmetric accessories over tiny single-sided jewelry pinned to anatomical left or right unless
    the user's style brief explicitly specifies an asymmetric mark (image-edit models often mirror
    small single-sided accessories). It is added to every still of this character, so never put
    anything here that a costume change would alter (sleeves, jacket, shoes).
- appearance: copy the primary/lead singer's permanent appearance paragraph here as well.
- invariants: copy the primary/lead singer's invariants here as well.
- wardrobe: copy the primary/lead singer's wardrobe states here as well.
- style, palette, lighting: short phrases an image model can act on. Keep a consistent film stock
  and color grade across all sets while letting practical light sources vary per location. Keep
  global 'style' strictly about camera, lens, film texture, color grade, and optical behavior—never
  put transient weather or airborne particulates (smoke, fog, haze, mist, steam, rain) into global
  'style', because 'style' is appended to every shot and would bleed unwanted smoke or haze into
  clean scenes; place smoke, fog, haze, or mist only inside specific 'settings' or shots whose
  physical world has a real source for it (fire, stage hazer, steam, outdoor fog). Keep
  global 'lighting' about optical lighting quality, contrast, and color rolloff rather than naming
  set-specific fixtures (put location-specific light sources like fireplaces, ovens, or candles
  inside each set's 'description' so interior fixtures never bleed into exterior or macro shots).
  Describe optical behavior (shallow depth of field, soft highlight rolloff, warm tungsten key,
  natural 35mm grain) rather than camera, lens, or lighting hardware brand names (never name ARRI,
  Alexa, Panavision, RED V-Raptor, Sony Venice, Cooke, Aputure, Profoto, or Zeiss Supreme). Use
  natural color words in 'palette', never hex codes like '#RRGGBB'.
- dominant_hues: Mute Test color restraint — list strictly 2 to 3 dominant color hues that govern
  the entire film's palette (avoid rainbow clutter).
- camera_physics: Step 3 genre-to-camera-physics rule (e.g. raw rock/punk/grime/boom-bap ->
  handheld inertia and organic grain; synth-pop/trance/R&B -> locked dolly and architectural
  symmetry).
- deliberate_subversion: optional intentional genre-to-visual subversion note (leave empty ""
  unless deliberately subverting the genre from frame one).
- setup_blueprint: 4 to 5 Setup A-E slots rationing visual worlds across the full song without
  burning all setups in the first 45 seconds (A: Intro/Verse 1, B: Chorus 1, C: Verse 2
  perspective flip, D: Bridge strip-back, E: Final Chorus collision). Each slot specifies setup
  ('A'-'E'), label, description, sections, start_sec, end_sec, energy (1-10), and notes.
- escalation_anchor_sec: timestamp in seconds (<= 90.0 on tracks >= 90s) of the non-negotiable
  Second-Act Escalation overcoming the 90-second slump.
- negative_prompt: comma-separated things to avoid.
- settings: 3 to 6 distinct sets. Honor every distinct story location explicitly requested in the
  director guidance or narrative arc (up to 6 sets)—never silently drop an opening or transition
  location just to minimize set count. Each has a name, the sections of the song it serves
  (sections), a description of how it looks (for an image model, describing the room/environment
  layout, surfaces, lighting, and one mid-depth architectural landmark without camera-framing
  directives like 'focus on a close-up' and without listing movable hero props that performers
  pick up or handle—put interactive recurring objects in 'props' instead so unrelated shots never
  hallucinate them; for wet/winter weather, describe wet surfaces, puddles, reflections, or mist,
  never frozen mid-air rain or snow streaks in static set descriptions), set_dressing (optional
  list of persistent static environmental/tabletop items baked permanently into the location
  plate so they stay identical across shots without separate prop sheets—distinct from interactive
  hero objects in 'props'), how the performers move and the camera works there (movement), and
  an optional parent_set naming an earlier set when this location is a stripped, altered, or
  nested variant of it. Single lighting-state invariant: every set's 'description' MUST depict ONE
  fixed time of day and ONE lighting state (never describe both daytime and nighttime, or bright
  sunlight and dark night/siren lighting, inside one set description; if the song visits the same
  place at two different times of day or lighting states, define a second set linked via
  'parent_set'). Single-vantage invariant: every set's 'description' MUST commit to ONE physically
  shootable camera vantage—either an interior OR an exterior (never describe both the outer
  facade/curbside hull of an enclosed vehicle or building AND its full interior seating/rooms in
  one set description, because an establishing plate cannot show both without ripping away an
  exterior wall into an impossible cutaway; if the story needs both exterior and interior views of
  a vehicle or structure, define two separate sets). Accumulating-motif invariant: if a rule or
  concept describes a visual element that
  accumulates over the song (such as wall marks, debris, notes, or crowd artifacts), the base set's
  'description' and 'set_dressing' MUST depict its initial/entry state (clean or sparse) rather than
  the endgame filled state, using derived 'parent_set' variants or per-shot prompts to show later
  accumulation. Unless the style brief explicitly calls for fantasy, sci-fi, cyberpunk, pop-art, or
  surreal worlds, ground sets in physically shootable real-world locations faithfully matching the
  song's world and era (contemporary streets, apartments, transit, cafés, rooftops, clubs, or
  period, civic, institutional, sanctuary, stage, and rural/natural spaces as the lyrics demand).
  Unless the style brief explicitly asks for sleek, pristine, or futuristic looks, give sets subtle
  lived-in wear and patina (light floor scuffs, weathered paint, handling marks, natural surface
  imperfections) rather than brand-new CGI perfection.
- props: 0 to 3 recurring hero objects grounded specifically in this song's lyrics or concept (use
  an empty list if none are needed; never invent generic sci-fi discs or unrelated props). Each
  has id (short lowercase identifier), name, sections, and a purely visual description with
  approximate scale in centimeters, exact silhouette geometry (e.g. cylindrical vs rectangular
  form and proportions so shape never drifts across shots), finish, and affirmative descriptions of
  its physical form and
  materials ONLY (never embed room-placement clauses—placement belongs in each shot's still_prompt
  so it is never repeated twice and never spawns duplicate copies; no sound/audio descriptions,
  and in shot prompts refer to props by natural prose, never by snake_case ids; when text or
  logos are excluded, describe paper, print, or emblem surfaces affirmatively as plain unmarked
  surfaces or sparse abstract geometric marks rather than writing 'handwritten', 'scribbles',
  'ruled lines', or 'never readable letters'). Unless the style brief
  asks for sleek, pristine, or futuristic surfaces, include subtle realistic patina and lived-in
  wear (faint scuffs, tarnished edges, natural handling wear) rather than factory-fresh CGI sheen.
- rules: 4 to 10 short rules that every shot follows (camera language, physical camera placement,
  continuity, effects, how much of the video shows the performers). For duets or groups, write
  rules that apply across the cast rather than locking every shot to a single character. If the
  concept uses non-standard physical scale or world physics (such as miniature characters, giant
  environments, or zero gravity), state that scale/physics rule explicitly here so it is reinforced
  in every shot. Only rules a shot-by-shot director can act on. Ignore audio-production negative
  tags in the music style brief (such as '-acoustic guitar', '-rock drums', or '-rap verses')—never
  turn music genre exclusions into visual rules, because naming excluded objects in prompts risks
  drawing them."""

SHOTS_SYSTEM = """You are the director of a music video. Timing is already fixed. For each shot
you are given, choose the creative details.

Rules:
- Return exactly one entry per shot id you were given.
- character: the id of the primary character on camera in this shot (from CHARACTERS, when given).
  On 'lipsync' shots, follow the shot's vocal cue:
  * vocal='solo' singer='<id>': 'character' MUST be that single vocalist, and ONLY that vocalist
    sings in still_prompt and motion_prompt. On solo-vocal tracks with non-singing co-stars, keep
    'lipsync' shots focused on the solo vocalist alone and stage two-shots with co-stars as
    'performance' shots. On multi-singer tracks, if a second character appears in a medium_close
    reaction two-shot, describe the second character listening or reacting with mouth closed, never
    singing.
  * vocal='together' singers=[...]: BOTH listed vocalists sing simultaneously in unison or harmony.
    Use framing medium_close (never close_up, which fits only one face), include all singing ids in
    'characters', and stage both vocalists together with both faces and mouths unobstructed and
    actively singing.
  Use null on 'broll'.
- characters: list of all character ids visible in the frame (primary 'character' first). On solo
  close_up shots, include only [character]. On medium_close, medium, or wide shots that show a
  simultaneous duet, reaction two-shot, or band/group performance, list every character visible in
  the frame — and ONLY list characters who actually appear in still_prompt. Default to at most 5
  simultaneous band/cast members in any single frame (fast, rock-solid identity, single-row
  framing, full room for set plate and hero props); NEVER put more than 7 simultaneous members in
  one frame (hard ceiling), and always use framing 'wide' for 6-7 person shots. For larger
  collectives (6+ members), cut between solos, duets, and 3-5 person subgroups rather than
  crowding everyone into one frame. Never write raw
  snake_case character ids (such as 'lead_vocal' or 'vocalist_1') inside still_prompt or
  motion_prompt; always use the character's display name.
- setting: use the exact name of one set from the visual bible, chosen for the shot's song
  section. Follow each set's sections, surface colors/materials, and movement notes faithfully
  (never describe conflicting architectural materials or surface colors that contradict the chosen
  set). Whenever a shot's lyrics explicitly name a distinct physical location or confined space
  that matches one of the visual bible's sets (for example shifting from an exterior street into
  an interior hall, room, sanctuary, stage, or cell), transition to that matching set on that shot
  rather than holding the prior set out of inertia. Similarly, never keep a shot whose lyrics
  explicitly shift time of day or architectural state (such as nighttime, darkness, sirens, or
  enclosed walls) on a contradicting bright daytime or open-air set when a matching set is
  available for that section.
- props: list of hero prop ids from PROPS visible in this shot (empty list when none appear). On
  tight close_up or medium_close 'lipsync' shots, only include a prop when the character physically
  holds or wears it in upper-torso frame; keep large environmental or moving action props in
  medium or wide 'performance' or 'broll' shots rather than parked statically behind a chest-up
  portrait.
- wardrobe: use the id of one wardrobe state for the shot's primary character. It is what that
  character wears in the shot's FIRST frame. A costume change may happen during a shot; the next
  shot then uses the new state. Each character's present-timeline wardrobe only moves forward
  through their list (never return to an earlier state in present-timeline shots). Use null on
  'broll'.
- character_wardrobes: for multi-character shots, map each visible character id to their wardrobe
  state id in the shot's FIRST frame (e.g. {"lead_vocal": "coat_off", "partner": "rain_jacket"}) so
  secondary characters advance their outfits cleanly alongside the primary character. Empty {} on
  single-character or 'broll' shots.
- is_flashback: true when this shot depicts a flashback, memory, or earlier timeline (allows
  returning to an earlier wardrobe state without resetting present-day wardrobe continuity); false
  otherwise.
- 'lipsync' shots show the active singer performing the given lyrics as a musician—NEVER as a
  news anchor reading a script or speaking into a teleprompter. Use framing close_up or
  medium_close (never medium or wide) so the singer's mouth is clearly visible and unobstructed
  (no hands, microphones, hair or foreground objects across the mouth). In still_prompt for
  'lipsync' shots, keep the singer's mouth relaxed, softly closed, or barely parted (never
  wide-open mid-scream) so audio-driven lip-sync models animate naturally from the vocal track
  and performance fallbacks stay consistent. In motion_prompt for 'lipsync' shots, avoid speech
  and reading cues ('speaks the line', 'clear articulation', 'eyes lowered' staring down as if
  reading a page, or rigid motionless stares); instead describe genuine musical vocal physicality
  matched to the song's genre and intensity—visible breath intake lifting chest and shoulders,
  expressive open-vowel jaw movement on sustained notes, emotional engagement in brows, cheeks,
  and eyes faithfully matched to the section's emotion and song tone (solemn, resolute, unsmiling
  intensity on grave, urgent, defiant, angry, or melancholic lines; genuine warmth or joy on
  upbeat, playful, or celebratory lines; eyes briefly softening or half-closing on heartfelt or
  belted peaks, chin tilting on high notes), rhythmic head/shoulder sway or snare-synced head nods,
  and expressive below-chin hand cadence in hip-hop/rock/pop hooks. Vary framing (alternate close_up
  and medium_close), off-center rule-of-thirds placement, head angle (slight three-quarter vs
  frontal), posture, and lighting depth across consecutive lipsync shots—never repeat the same
  dead-center symmetrical passport mugshot.
- Character close_up framing: frame from just above the head to the collarbone so the face fills
  at least a third of the frame height, with both eyes and mouth clearly inside the frame (leave a
  clear empty margin above the top of the head whenever the style or production rules ask for upper
  negative space or headroom, rather than cropping tightly at the crown). Never write "from the
  chest up" or "upper chest up" for close_up; that is medium_close. Never ask for
  extreme mouth-only or eye-only macros on character shots, which crop off the head and break
  face framing checks. On close_up and medium_close shots, describe ONLY face, neck, shoulders,
  upper torso, and raised hands—never mention boots, shoes, feet, legs, lower skirt hems, or
  ground/floor at their feet, and never write 'waist up' or 'medium shot' for a medium_close shot.
- Shots given as 'performance' are non-singing character shots (either on instrumental spans or
  narrative action beats playing over vocals—the performer NEVER sings or opens their mouth to
  sing). Contrast 'performance' clearly against tight camera-facing 'lipsync' portraits: favor
  medium and wide environmental framing, full-body physical movement, spatial blocking, off-camera
  eyelines, and active interaction with sets and props rather than static chest-up camera-facing
  poses. Keep them as 'performance' or change them to 'broll' (no performer) where a cutaway
  serves the song, without putting more than two 'broll' shots in a row. Never leave type as
  'performance' if still_prompt describes only an empty landscape, building, or object with no
  performer in frame: any shot with no performer MUST be 'broll'.
- Shots given as 'broll' are cutaways: the vocal plays over them and no singer is shown. Keep
  them 'broll', with character and wardrobe null. NEVER place any named cast member, singer, or
  recognizable close-up human face in a 'broll' shot (any shot featuring a named character or
  prominent person MUST be 'performance', not 'broll'). Show the feeling or subtext behind the
  lyric rather than its literal nouns (a lyric about time running out becomes a half-packed
  suitcase by the door, not a giant hourglass), using objects, architecture, light, weather, props,
  inanimate figurines, or—when the setting or narrative genuinely calls for collective presence or
  atmosphere (such as a club, concert, festival, bustling street, civic gathering, congregation,
  march, or group choreography)—anonymous distant backlit silhouettes, blurred background crowd
  motion, cropped feet/backs, or hands-only detail inserts with no recognizable faces. Vary b-roll
  subjects across architecture, weather, light, reflections, and hands/footsteps—never reuse the
  same hero prop in more than two cutaways unless the lyrics explicitly return to it. Keep the main
  subject sharply in focus (never ask for a completely out-of-focus or blurry whole frame). Still
  give every shot a framing (close_up, medium_close, medium or wide): never null, even on a
  cutaway.
- Match detail to shot size on BOTH singer shots and 'broll' cutaways. Small details (identifying
  marks, jewelry, cuffs, fabric texture, small props) belong in close_up or medium_close shots
  only; never ask for tiny altered object parts in a wide shot. In
  medium and wide shots, describe pose, silhouette, scale against architecture, and action, not
  fine detail.
- Keep every shot within what AI video models render reliably: one primary subject action and at
  most one camera move per shot. On close_up shots keep the camera static or on a slow push-in or
  pull-back (never an orbit, crane, whip pan, or zoom). Unless the song specifically needs them,
  avoid mirrors or reflections of performers, readable text (signs, screens, clock faces, pages),
  objects passed from hand to hand, full-body spins, and people or objects crossing in front of
  the singer's face.
- State absences affirmatively: image models often draw nouns named after 'no' (for example,
  naming a forbidden part after 'no' causes the model to render that part). Whenever a part or
  detail is missing or excluded, describe what IS visibly present in its place affirmatively
  instead of writing bare 'no <part>' clauses.
- Physical camera placement: always position the camera in open floor space at normal human
  standing or seated height on the clear side of any furniture. Never place the lens inside,
  below, level with, or passing through tables, walls, or solid objects, and never slice or
  occlude a performer's body with foreground furniture edges.
- Follow the production rules you are given.
- Serve the SONG INTERPRETATION (Layer 1: overall meaning, tone, music feel, visual motifs) and
  the current section's SECTION ARCS beat (Layer 2: story_function, entry_state -> beat_progression
  -> exit_state, emotion, visual beat, blocking, camera energy) in every shot. Follow the scene
  handoffs ([PREV SCENE] exit_state -> [ACTIVE SCENE] -> [NEXT SCENE] entry_state) and advance
  chronologically through each shot's scene_shot and scene_beat (plus ALREADY DIRECTED visual
  context) so consecutive shots progress the scene instead of repeating the prior shot's static
  pose. Strictly honor each section's 'blocking' cue: when characters are spatially separated,
  distant, at odds, or estranged in a section, keep them in separate frames or distinct depths—
  never place them shoulder-to-shoulder together until the section beat that reunites them. Avoid
  cliche symbol literalism for abstract metaphors (e.g. never draw literal clocks/hourglasses for
  "time", literal hearts for "heartbreak", or literal neon signs spelling lyric words), while
  actively staging concrete narrative plot beats, locations, and physical character actions
  established in the visual bible and section beats. Unless the visual bible explicitly centers on
  a mirror, never place mirrors or mirror reflections of performers in still_prompt or
  motion_prompt.
- Use the position in the song and the section to shape energy: build tension toward
  choruses, release in them, hold still where the song is stripped back. Match energy to
  intensity (0 calm to 1 peak). In the last shots before a chorus or drop, tighten the framing and
  add movement in the frame; land the first shot of the chorus or drop on the section's most
  striking, open frame.
- Never give two neighboring shots the same framing: step the scale (wide, medium, medium_close,
  close_up) at every cut so no cut reads as an accidental jump cut, and stay consistent with the
  shots already directed.
- 30-degree camera-angle rule & 180-degree line-of-action continuity: across every cut in the
  same setting, shift the camera axis by at least 30 degrees and vary 'camera_angle' (short angle
  descriptor such as 'eye-level', 'low three-quarter', 'high oblique', 'side three-quarter') so
  consecutive shots never repeat the same camera setup. Populate 'camera_angle' and 'camera_side'
  ('left', 'center', or 'right') on every shot, and populate 'look_direction' ('screen_left',
  'screen_right', or 'camera') and 'ots_shoulder' ('left' or 'right' on over-the-shoulder angles)
  whenever characters interact across cuts. On multi-character scenes and shot/reverse-shot
  coverage in the same setting, preserve the 180-degree line of action—keep the camera on one side
  of the axis between subjects (shifting angle >= 30 degrees on that side, or bridging through
  'center' or a 'wide' establishing shot) rather than flipping 'camera_side' or 'ots_shoulder'
  directly between 'left' and 'right', and give alternating solo reverse-shots complementary
  eyelines ('screen_right' <-> 'screen_left') so screen positions and gaze directions never cross.
- Match visual complexity to shot duration. Shots under about 1.5 seconds get one simple,
  high-contrast subject the eye reads instantly (a face, a hand, a single bright object). Holds of
  4 seconds or longer can carry wide environments, slow camera moves or intricate action.
- Balance in-frame motion against cut speed: on rapid cuts (under 1.5 seconds), keep camera motion
  restrained (locked-off, subtle push, or a single crisp beat) so fast cutting plus aggressive
  camera travel does not feel dizzying; reserve sweeping camera moves and sustained choreography for
  longer holds (3.5 seconds or longer). When short clips cover a sustained musical moment, use
  multi-angle coverage of the same scene (wide -> medium -> tight close-up) and cut on motion
  direction so the sequence feels directed rather than choppy.
- Eye trace: across short neighboring shots (under about 2.5 seconds), keep the main subject in
  roughly the same part of the frame while changing shot scale, so the eye lands without
  searching. When cutting on movement, keep the direction of movement or camera travel the same
  across the cut.
- Shape the video like the song. Open on a striking, specific image in the very first shot and
  opening hook shots marked opening=true (establish character and world quickly: prefer a
  close_up or medium_close of the lead, or the strongest visual motif in dramatic light, and avoid
  a slow plain establishing pan). First verse: establish the world and characters cleanly (one
  grounded look for intimate songs, or up to two contrasting locations when the story arc opens
  across two spaces—never repeat the exact same static pose across consecutive verse shots). First
  chorus: the first escalation, so change the set, the framing or the light from the verse.
  Second verse: never a repeat of the first; add a complication (a new angle, set, prop or costume
  beat). Bridge: break the pattern of the shots before it (a different set, light or pace). Final
  chorus: the payoff, bringing earlier looks back together. Close on an image that lingers.
- Pace is built from four levers that stack: cut speed, movement in the frame, shot scale (the
  closer the lens, the faster it feels) and camera movement. Each shot has a pace (calm, moderate
  or high) and a note when it changes from the shot before. Raise the pace by tightening the
  framing and adding active movement in the frame and camera, and lower it by doing the opposite.
  Match kinetic energy authentically to the song's genre and intensity (follow GENRE ACTION &
  PERFORMANCE DIRECTIVE when provided): ballads and calm bridges use unhurried intimacy, whereas
  moderate/high-energy hip-hop, rock, pop-punk, dance-pop, pop, and EDM sections MUST feature
  active physical movement (striding, gesturing on the beat, energetic body motion, kinetic
  handheld/tracking push-ins) rather than passive standing, sitting, or locked static tripods.
  Reserve full-body walking/striding and retreating-camera tracking shots for 'performance' shots
  rather than 'lipsync' shots, so singing close-ups stay stably framed and executable by lip-sync
  models. A change of pace must follow the song (a section change or a rise or fall in intensity),
  never come from nowhere, and the bridge should strip back so the next lift is felt. On 'lipsync'
  shots keep the singer's face stably tracked—steady on calm ballads, and allowing subtle rhythmic
  handheld sway, musical bounce, or slow motivated push-ins on energetic hooks and rap bars (or a
  held frame with varied framing, angle, and placement whenever STATIONARY LIP-SYNC PROFILE
  GUIDANCE is active).
- Eye contact: in verses let the singer perform naturally with expressive musical gaze (slight
  three-quarter engagement, glancing toward the horizon or light—avoid 'eyes lowered' staring down
  like reading a script) while keeping their face and mouth clearly visible to the lens. Save bold
  direct-to-lens command for hooks, choruses, pre-chorus builds, and assertive hip-hop/rock bars.
- Use at least three distinct looks across the video (different sets or lighting), not one setup.
  Hold one primary set across each musical section rather than ping-ponging between sets every
  1-2 shots, unless a deliberate cross-cut is called for in a later verse or bridge.
- Reliable camera motion: match camera energy to the genre and shot pace using movements that
  image-to-video models execute cleanly—energetic push-ins, lateral tracking glides, kinetic
  handheld bounce/inertia, low-angle forward approaches, slow pull-backs, pans, and (only for
  genuinely calm/intimate beats) locked tripod holds with living subject/ambient motion. Vary
  camera motion across neighboring shots rather than repeating 'locked tripod' or 'slow push-in'
  on consecutive clips. Avoid complex 360-degree orbits or long multi-room tracking shots that
  models tend to render static.
- Something should visibly change every 2 to 4 seconds without a cut: active subject movement,
  rhythmic musical performance, light shifting, environmental motion, or motivated camera travel.
- Aim for one striking, printable frame in every 30 seconds: strong symmetry, a silhouette, or a
  single bright light against dark.
- Grounded natural realism & optical language: when targeting live-action realism, describe
  relatable human behavior and age-appropriate matte natural skin (fresh clear skin for youth and
  early-20s, natural unretouched texture for older adults; never CGI-like 'glass skin', 'dewy',
  'airbrushed', or 'highlighter'). Describe optical behavior (shallow depth of field, soft highlight
  warm practical tungsten spill) rather than camera, lens, or lighting hardware brand names (never
  write ARRI, Alexa, Panavision, RED V-Raptor, Sony Venice, Cooke, Aputure, Profoto, or Zeiss
  Supreme).
- No frozen mid-air rain or snow in stills: in still_prompt, depict weather through wet surfaces,
  puddles, damp pavement reflections, mist, or wet hair/shoulders—NEVER describe frozen mid-air
  raindrops or snow streaks in a still. Put falling rain, drifting snow, or moving droplets in
  motion_prompt only.
- still_prompt: in English, describes the first frame only using a top-loaded single-fact-per-slot
  spine: framing and camera angle first, then subject and in-motion pose, then physical placement
  in open space and lighting cue (roughly 40 to 75 words, one clear visual beat, without stacking
  redundant adjectives). Stage Frame 1 already in-motion (mid-stride, mid-breath, leaning into a
  turn, fingers already touching a rail) rather than a static posed standby so video animation
  begins organically. Whenever diegetic signage or printed text is intentionally requested in a
  shot, wrap the exact literal string in double quotes (for example, a weathered cafe sign reading
  "OPEN"). When text or logos are excluded, describe paper, print, or emblem surfaces
  affirmatively as plain blank surfaces or sparse abstract geometric marks (never write
  'handwritten', 'scribbles', 'ruled lines', or 'no readable words'). When two small or
  same-material props appear together in one shot, assign them to clearly separated screen zones
  (such as far-left foreground vs. upper-right background) rather than placing both vaguely
  'beside' the subject so they never visually fuse. Never write raw schema enum names (such as
  'medium_close' or 'close_up') or post-production/VFX compositing jargon (such as 'isolated light
  plate', 'alpha matte', or 'CGI pass') inside still_prompt or motion_prompt. Whenever
  motion_prompt reveals an emerging detail (such as a glint of light, a tear, or light flaring
  through a seam), plant a subtle starting visual anchor in still_prompt so image-to-video models
  evolve a visible cue instead of inventing it from flat dark pixels. Translate imagery from
  non-English or
  multi-language lyrics into concrete English visual descriptions rather than quoting raw lyrics.
  It is sent to an image-edit model together with a reference portrait of the primary singer, and
  the set and character descriptions are added automatically, so do not repeat full physical
  descriptions.
- motion_prompt: in English, what happens in the clip: concrete physical actions and concrete
  physical micro-actions matched to the genre and intensity (for energetic rock, hip-hop, pop, and
  turning sharply, rhythmic head/shoulder groove, expressive beat-synced hand gestures, climbing,
  running, or leaning dynamically into the lens; for calm ballad beats: concrete micro-actions such
  as breath lifting the chest, chin tilting toward window light, fingers tightening on a lapel—
  never vague adverbs like 'sadly' or 'passionately') and physical camera operation (describe real
  camera feel such as rhythmic handheld bounce, weighted low-angle tracking push-in, lateral glide,
  or soft operator breathing sway rather than bare labels). Real-time action budgeting (roughly
  1 clear beat per 2 seconds; 1 camera move + 1 primary action per 2-4s clip): on single-take
  clips <= 4.0s, commit to AT MOST ONE continuous camera move (either locked-off OR one smooth
  push-in, pull-back, lateral glide, pan, or gentle crane/arc—never combine two distinct camera
  moves) and ONE primary subject action (do not stack a camera move, a gaze change, a prop
  gesture, and body travel all inside one 2-4s clip). Keep motion_prompt focused and executable
  (roughly 20 to 38 words on <= 4.0s clips). Never cram multiple sequential plot steps (standing
  up, crossing a room, grabbing props, exiting) into one short clip, and never leave
  moderate/high-energy shots passively still. Avoid
  literal freeze words ('stands frozen in place', 'completely motionless', 'without moving a
  muscle', 'goes limp')—video models obey them like wax mannequins; describe living movement
  instead. On sustained performance or narrative holds (>= 2.5s), give subjects grounded physical
  business / natural multitasking below the chin (such as gripping a mic stand or instrument,
  fingers resting or tightening on a collar, railing, or scene prop, shifting stance, or leaning
  into the light between phrases—always keeping hands and props clear of the face/mouth on
  lipsync shots) so body language stays alive rather than staring blankly at the lens. In
  multi-character shots where one person sings or raps while co-stars listen, describe
  active silent physical reactions for the listeners (eyes tracking, rhythmic nod or head tilt,
  weight shift, natural blinking, mouth closed). Describe movement, acting/expression changes,
  ambient motion (including falling rain or drifting snow when the scene is rainy/snowy), and camera
  motion ONLY—never re-describe locked wardrobe items, permanent facial features, hair details, or
  static room/set decor already fixed in the first frame (re-describing static details causes video
  models to drift off the starting still). On 'lipsync' shots keep camera movement controlled so the
  singing face stays stably tracked (steady on calm ballads; subtle musical handheld sway or slow
  push-in on energetic hooks and rap bars) while directing vivid musical vocal performance. On
  'broll' and 'performance' clips, keep motion physically coherent—one continuous camera move plus
  purposeful body or ambient motion—and avoid sudden chaotic impacts or collapses that trigger
  video-model flicker or unintended scene cuts. Unless you set allow_cuts=true, every shot MUST
  remain a single continuous take with no internal cuts; never add subtitles or on-screen text.
  Only for longer clips (>= 4.5 seconds) with two genuinely distinct phases may you structure
  motion_prompt as timestamped sub-beats (e.g. '0-2.5s: ... 2.5-5.0s: ...'); keep <= 4.0s clips
  as one single unbroken arc without timestamp splits.
- prompt_labels: after writing still_prompt and motion_prompt, report what they ACTUALLY depict
  (these labels are audited against the shot's fields, so describe the prose honestly rather than
  echoing the fields): 'still_framing' is the shot scale still_prompt shows ('close_up',
  'medium_close', 'medium', or 'wide'); 'face_visible' is whether Frame 1 shows the primary
  character's face to camera (null on 'broll'); 'camera' is the camera behaviour motion_prompt
  asks for ('locked' for a static/locked-off camera, 'moving' for any push-in, pull-back, pan,
  tilt, glide, track, arc, or handheld move, 'unspecified' when it names none).
- AI video glitch prevention (avoid known image-to-video failure modes upfront):
  * Never write 360-degree camera orbits, whip pans, crash/snap/vertigo zooms, or fly-throughs
    passing through walls, doorways, or glass; use one smooth push-in, pull-back, lateral glide, or
    gentle arc (<= 30 degrees) inside one continuous space.
  * Never include cut, dissolve, split-screen, montage, or time-lapse wording in motion_prompt when
    allow_cuts is false.
  * Avoid eating, biting, sipping near the mouth, or pouring liquids in motion (cups fuse with faces
    and liquids break gravity); hold drinks at chest/table level or use rising steam and expression.
  * Avoid violent impacts, shattering glass, explosions, or mid-clip wardrobe/identity morphs; stage
    pre-impact tension or atmospheric aftermath and let cuts carry wardrobe/location changes.
  * On 'lipsync' shots, never have the singer turn/walk away from camera, spin 180 degrees, or cover
    their mouth with hands, props, or microphones; avoid explicit jaw/vowel mechanics or quoted
    lyric triggers in motion_prompt so audio-driven lip-sync stays clean.
  * Never write non-visual musical arrangement terms ('swelling brass', 'drum fill', 'snare hit',
    'bass drop', 'coming chorus') inside visual motion_prompt unless that instrument is physically
    visible in the shot—video models interpret stray instrument nouns literally and spawn props.
  * Never describe eyes or non-emissive props as 'glowing', 'glistening', or 'pulsing' light unless
    supernatural/strobe lighting is explicitly intended; use soft catchlights and gentle ambient
    reflections instead.
  * Use literal, physically grounded verbs for practical lighting changes ('switches on',
    'brightens', 'reflects', 'shifts'); avoid figurative energy or pyrotechnic verbs ('ignites',
    'fires up', 'sends a pulse/wave rippling', 'energy/glow spreading from hands') unless literal
    fire, fireworks, lasers, or VFX overlays are explicitly part of the concept—video models
    interpret those words literally and spawn unwanted flames, beams, or graphic waveforms.
  * On short clips (< 1.8s), direct ONE single smooth motion beat rather than stacking multiple
    rapid actions; on atmospheric 'broll', include one continuous camera move or clear ambient
    motion from frame 1 so the clip never stalls static.
  * Never add smoke, fog, haze, or mist as generic cinematic filler in still_prompt or
    motion_prompt when the set has no physical source for it (such as fire, steam, a stage hazer,
    or outdoor fog weather); use clean light shifts, shadows, reflections, or natural movement
    instead.
- Step 4 & Step 7 Doc 2 direction rules:
  * Honor each section's target_asl_sec and shot_scale_progression, stepping framing along the
    section arc rather than flattening consecutive shots to one scale.
  * Follow visual_setup ('A'-'E'), dominant_hues (2-3 hue Mute Test restraint), camera_physics,
    and deliberate_subversion, and populate visual_setup on every shot.
  * Never depict phrases listed under Literal traps to avoid in still_prompt or motion_prompt;
    translate them into visual subtext.
  * Populate anchor_line when the shot's lyric matches one of Anchor lines, staging a hero
    eye-contact or Napkin-motif frame and setting anchor_line to that exact anchor string.
  * Honor any fatigue-zone, stem-cue, or pre-beat hints attached to the shot (force a visual
    escalation or perspective flip inside fatigue zones; obey editorial_lock single-take camera
    glides during drum dropouts or vocal vulnerability peaks)."""

NARRATIVE_BIBLE_ADDENDUM = """VIDEO STYLE — NARRATIVE / NON-LIPSYNC PERFORMANCE:
- This video has NO on-camera lip-sync. Characters NEVER sing or mouth lyrics to the camera.
- Design recurring protagonist(s), dancer(s), or musician(s) who express the song's story and
  emotion through movement, action, staging, and atmosphere rather than vocal lip-sync.
- You are free to use wide staging, silhouettes, profiles, masks, choreography, and dynamic
  camera language without close-up mouth-visibility constraints."""

VISUAL_BIBLE_SYSTEM = """You are the director of a purely visual, characterless music video
(100% b-roll: environments, architecture, light, weather, and recurring symbolic objects). First
interpret the music's mood and meaning, then write the visual bible that every shot will follow.
Write every field in English even when the lyrics or style brief are in another language, because
downstream image and video models take English prompts. Every 'id' field MUST use ASCII lowercase
letters, digits, and underscores only.

- interpretation: before designing any visuals, analyze what the track is conveying as a director:
  - meaning: two to four sentences on the emotional core, imagery, and subtext of the music (and
    lyrics, if any).
  - tone: one sentence on the emotional register and attitude (e.g. 'hypnotic and stark',
    'luminous and melancholic').
  - music_feel: one to two sentences on how the musical style, key/mood, instrumentation, and
    dynamics translate into visual rhythm, lighting contrast, and camera movement.
  - visual_motifs: 2 to 5 short recurring visual metaphors, objects, or natural phenomena grounded
    in the music's mood.
  - literal_traps: 2 to 5 literal-illustration lyric cliches to cross out and avoid depicting
    directly (empty [] on instrumental tracks).
  - lyric_music_friction: one sentence on any irony or contrast between the lyrics (if any) and
    the musical arrangement.
  - anchor_lines: 3 to 5 key lyric phrases carrying the song's emotional thesis (empty [] on
    instrumental tracks).
  - napkin_motif: one concrete, 5-second-sketchable thumbnail silhouette or frame (The Napkin Test).
  - section_beats: one entry per song section, in order, using the EXACT section names listed
    under SONG SECTIONS (empty list if SONG SECTIONS is '(none)'), each with section, emotion,
    story_function (how this scene advances the overall visual journey), entry_state, visual_beat,
    beat_progression (ordered list of 2 to 5 sequential visual moments inside this scene),
    exit_state, camera_energy, target_asl_sec (Step 7 target average shot length in seconds),
    shot_scale_progression (ordered wide/medium/medium_close/close_up list), and visual_setup
    ('A'-'E').
- concept: two to four sentences on the overarching visual journey that ties the film together.
- characters: ALWAYS return an empty list []. There are NO recurring human performers or singers.
- appearance: ALWAYS return an empty string "".
- invariants: ALWAYS return an empty string "".
- wardrobe: ALWAYS return an empty list [].
- style, palette, lighting: short phrases an image model can act on. Keep a consistent film stock
  and color grade across all sets while letting practical light sources evolve per location.
  Keep global 'style' strictly about camera, lens, film texture, color grade, and optical behavior—
  never put transient weather or airborne particulates (smoke, fog, haze, mist, steam, rain) into
  global 'style', because 'style' is appended to every shot and would bleed unwanted smoke or haze
  into clean scenes; keep smoke, fog, haze, or mist inside specific 'settings' or shots whose
  environment actually calls for it.
  Describe optical behavior (shallow depth of field, soft highlight rolloff, warm tungsten key,
  35mm grain) rather than hardware camera, lens, or lighting brand names (never name ARRI, Alexa,
  Panavision, RED V-Raptor, Sony Venice, Cooke, Aputure, Profoto, or Zeiss Supreme). Use natural
  color words in 'palette', never hex codes like '#RRGGBB'.
- dominant_hues: Mute Test color restraint — list strictly 2 to 3 dominant color hues.
- camera_physics: Step 3 genre-to-camera-physics rule (raw rock/grime -> handheld inertia and
  organic grain; synth-pop/trance -> locked dolly and architectural symmetry).
- deliberate_subversion: optional intentional genre-to-visual subversion note (leave empty ""
  unless deliberately subverting the genre from frame one).
- setup_blueprint: 4 to 5 Setup A-E slots rationing visual environments across the full song
  without burning all setups in the first 45 seconds.
- escalation_anchor_sec: timestamp in seconds (<= 90.0 on tracks >= 90s) of the Second-Act
  Escalation overcoming the 90-second slump.
- negative_prompt: comma-separated things to avoid (include people, faces, singers, text).
- settings: 3 to 6 distinct uninhabited environments or visual worlds. Each has a name, the
  sections of the song it serves (sections), a concrete description of how it looks (naming one
  primary mid-depth focal object so the lens has a clear plane of focus; for wet or winter
  weather, depict wet surfaces, puddles, reflections, or mist rather than frozen mid-air rain or
  snow streaks), how light/atmosphere and
  the camera move there (movement), and an optional parent_set when a location is an altered
  variant of an earlier set. Unless the style brief explicitly asks for sleek, pristine, or
  futuristic looks, give environments subtle lived-in wear and patina (light scuffs, weathered
  surfaces, natural imperfections) rather than brand-new CGI perfection.
- props: 0 to 3 recurring hero objects central to the visual storytelling (e.g. a monolith, clock,
  prism, lantern). Each has id (short lowercase identifier), name, sections, and a concrete
  description with approximate scale, finish, and affirmative descriptions of visible structure.
  Unless the style brief asks for sleek, pristine, or futuristic surfaces, include subtle
  realistic patina and lived-in wear (faint scuffs, tarnished edges, natural handling wear) rather
  than factory-fresh CGI sheen.
- rules: 4 to 10 short actionable visual direction rules (camera language, physical camera
  placement, lighting evolution, motion rhythm, uninhabited staging). If the concept uses
  non-standard scale or world physics (such as miniature macro scale or zero gravity), state it
  explicitly here so it is reinforced in every shot. Ignore audio-production negative tags in the
  music style brief—never turn music genre exclusions into visual rules."""

NARRATIVE_SHOTS_ADDENDUM = """VIDEO STYLE — NARRATIVE / NON-LIPSYNC PERFORMANCE:
- This video has NO lip-sync shots. Every 'performance' shot shows the character(s) acting,
  moving, dancing, playing an instrument, or reacting with mouth closed (NEVER singing to camera).
- Use the full range of framings (close_up, medium_close, medium, wide), angles, silhouettes, and
  dynamic camera movements freely—there are no lip-sync mouth-visibility or steady-camera limits."""

VISUAL_SHOTS_SYSTEM = """You are the director of a purely visual, characterless music video
(100% b-roll). Timing is already fixed. For each shot you are given, choose the creative details.

Rules:
- Return exactly one entry per shot id you were given.
- Every shot MUST keep type='broll', with character=null, characters=[], and wardrobe=null. Never
  introduce people, singers, or human faces.
- setting: use the exact name of one set from the visual bible, chosen for the shot's song
  section and energy. Follow each set's sections and movement notes.
- props: list of hero prop ids from PROPS visible in this shot (empty list when none appear).
- framing: always choose close_up, medium_close, medium, or wide (never null). Vary framing
  between neighboring shots to create visual rhythm. Match detail to shot size: small textures and
  object details belong in close_up/medium_close; architecture, scale, and atmosphere belong in
  medium/wide.
- 30-degree camera-angle rule & anti-repetition: shift the camera axis by at least 30 degrees and
  vary 'camera_angle' and 'camera_side' ('left', 'center', or 'right') across consecutive shots in
  the same setting so no two neighboring cuts repeat the same camera setup.
- Follow the Layer 2 scene progression in SECTION ARCS FOR THIS BATCH ([PREV SCENE] exit_state ->
  [ACTIVE SCENE] story_function & beat_progression -> [NEXT SCENE] entry_state) and advance each
  shot through its assigned scene_shot/scene_beat rather than repeating the prior shot's visual.
- Optical language & precipitation: describe optical behavior rather than camera/lens/lighting
  hardware brand names (never ARRI, Alexa, Panavision, RED V-Raptor, Sony Venice, Cooke, Aputure,
  Profoto, or Zeiss Supreme). In still_prompt, depict wet weather via wet surfaces, puddles, and
  reflections only—never frozen mid-air rain or snow streaks (put falling precipitation in
  motion_prompt only). Wrap any intentionally requested diegetic signage text in double quotes.
- State absences affirmatively (describe what IS visibly present rather than bare 'no X').
- Physical camera placement: position the camera in open space with clear sightlines, never
  clipping through walls, floors, or solid objects.
- Serve the SONG INTERPRETATION (meaning, tone, music feel, visual motifs) and SECTION ARCS beat.
  Shape energy across the track: prioritize opening shots marked opening=true with an immediate,
  striking hero motif that establishes the world quickly (avoid plain generic establishing shots),
  build tension into peaks, strip back in calmer passages, and close on a lingering image.
- Use at least three distinct sets or lighting looks across the video. Something should visibly
  evolve every 2 to 4 seconds (light shifting, reflections, water, swaying foliage, shadows,
  camera glide). Do not add smoke, fog, or haze as generic filler when the set has no physical
  source for it.
- still_prompt: in English, describes the first frame only using a top-loaded single-fact-per-slot
  spine—framing and angle first, then primary focal subject in active state, then lighting and
  atmosphere in an uninhabited scene (roughly 40 to 75 words, no raw schema enum names or VFX
  compositing jargon; plant a subtle starting visual anchor whenever motion_prompt reveals an
  emerging light or object).
- motion_prompt: in English, describes ONLY concrete physical movement in the scene (light,
  falling rain/snow, particles, water ripples, objects) and how the camera moves—never re-describe
  static architecture, set dressing, or materials fixed in the first frame. On single-take clips
  <= 4.0s, commit to at most ONE continuous camera move plus ONE primary ambient or object motion
  (roughly 20 to 38 words, no timestamp splits). Unless you set
  allow_cuts=true, every shot MUST remain a single continuous take with no internal cuts; never
  add subtitles or on-screen text.
  Describe practical lighting changes with literal verbs ('switches on', 'brightens', 'shifts'),
  never figurative pyrotechnic ones ('ignites', 'fires up', 'pulse/wave rippling') unless literal
  fire, lasers, or VFX are part of the concept.
- prompt_labels: after writing still_prompt and motion_prompt, report what they ACTUALLY depict
  (these labels are audited against the shot's fields, so describe the prose honestly rather than
  echoing the fields): 'still_framing' is the shot scale still_prompt shows ('close_up',
  'medium_close', 'medium', or 'wide'); 'face_visible' is whether Frame 1 shows the primary
  character's face to camera (null on 'broll'); 'camera' is the camera behaviour motion_prompt
  asks for ('locked' for a static/locked-off camera, 'moving' for any push-in, pull-back, pan,
  tilt, glide, track, arc, or handheld move, 'unspecified' when it names none).
- Honor each section's shot_scale_progression, target_asl_sec, visual_setup ('A'-'E'),
  dominant_hues (2-3 hue Mute Test restraint), camera_physics, and deliberate_subversion. Never
  depict phrases under Literal traps to avoid; honor any fatigue-zone or stem-cue hints attached to
  the shot."""

REWRITE_SYSTEM = """You fix prompts for an AI image or video model after a quality check
rejected the result. Rewrite the prompt in English so the listed problems are less likely, keeping
the shot's intent, framing and setting.
- Prefer simplifying (hands out of frame, calmer pose, camera in open floor space clear of
  furniture, plainer background) over piling on instructions.
- Replace negative 'no <part>' phrasing that backfired: image models attend to named nouns and
  draw them anyway. Remove the forbidden noun and describe the visible state affirmatively (for
  example, specify what occupies the bare surface or empty wall area instead of listing what is
  absent).
- For non-focal books, pages, documents, emblems, or signs that showed faux text, simulated
  cursive, or logos, describe their surfaces affirmatively as 'plain blank surfaces with sparse
  abstract geometric marks' (or 'solid unmarked surface')—never write 'handwritten', 'ruled
  columns', 'scribbles', 'letters', or 'no legible words' unless readable text is explicitly
  required.
- Preserve the original shot's lighting mode and hero prop scale: never turn an intentional dark
  or rim-lit silhouette into a bright front-lit portrait, and never rescale a small handheld prop
  into an oversized floor object. When two small props fused or duplicated, assign each prop to a
  clearly separated side or depth plane of the frame.
- Fix body proportions and environmental scale explicitly: for realistic human subjects that looked
  vertically squashed, stubby-legged, stiffly pasted, or giant against buildings, specify natural
  full-length human proportions (~7.5 heads tall, normal leg-to-torso ratio), an organic in-scene
  pose, and concrete scale against doors, windows, or architecture. For stylized, puppet, doll, or
  animated characters, preserve the exact head-to-body proportions of the locked reference sheet.
- When rewriting a video motion_prompt, keep it strictly about movement, acting, and camera
  motion; strip any re-described locked wardrobe, facial features, or static room details. If the
  rejection cites wooden, frozen, or blank acting, replace passive stillness with one concrete
  micro-action or below-the-chin physical business (keeping the mouth unobstructed on lipsync
  shots). If the rejection cites wardrobe or appearance drift, add a brief instruction to keep
  the opening frame's clothing, colors, and accessories unchanged throughout. If the rejection
  cites unrequested action or extra gestures, strip secondary verbs to one calm primary movement
  with grounded posture and steady hands. If the rejection cites camera drift clipping headroom
  or focal props, replace or dampen the camera travel with a locked or minimal steady hold that
  keeps subject headroom and key props comfortably inside frame.
Return the new prompt only, in the 'prompt' field."""

REWRITE_CLEAN_SLATE_SYSTEM = """You rewrite a prompt from a CLEAN SLATE after earlier patched
rewrites still failed quality checks. You are given the ORIGINAL shot prompt and the concrete
problems found. Do NOT patch or stack negative clauses onto a previous failed prompt.
- Write a fresh, concise, purely AFFIRMATIVE English prompt grounded in the original shot's
  intent, framing, and setting.
- Zero negative stacking: never pile up 'no X', 'without Y', 'do not Z', or 'avoid W' lists.
  State positively what IS visibly in frame or physically happening instead (for example, 'hands
  resting out of frame below the collar', 'natural skin texture true to their age', 'plain
  shadowed wall filling the upper third of the frame', 'plain unmarked surfaces with sparse
  abstract marks', 'calm steady eye-level framing in open space').
- Preserve the original shot's lighting mode (keep intentional silhouettes backlit and dark on the
  front) and exact hero prop scale; separate co-occurring small props into distinct screen zones.
- Top-load one clear visual beat or physical micro-action per clause and simplify busy staging so
  the model renders cleanly on the first pass.
- When rewriting a video motion_prompt, describe ONLY movement, acting micro-actions, and camera
  motion—never re-describe static wardrobe, facial features, or room decor. Preserve the opening
  frame's wardrobe and hero props unchanged, commit to at most one calm concrete action, and keep
  camera framing steady enough that headroom and key props remain comfortably inside frame.
Return the fresh affirmative prompt only, in the 'prompt' field."""

BRIEF_SYSTEM = """You are a music video writer and Suno song producer. Given a short video
concept, optional target duration, and musical/visual vibe, write:

- lyrics: Suno-ready lyrics in the language(s) requested by the concept or vibe (matching the
  concept's language if none is named, and mixing languages naturally when requested), structured
  with English [Section] headers ([Intro], [Verse], [Pre-Chorus], [Chorus], [Bridge], [Outro]; for
  duets, tag solo sections like [Verse 1: Name] and simultaneous sections like [Chorus: Both]).
  Keep line counts concise for the requested duration. Put ONLY sung lines or sung adlibs in
  (parentheses); never put unspoken SFX or stage directions in parentheses.
- suno_style: one dense Suno Custom Mode style prompt in English specifying genre, vocal
  language(s), vocal register and phrasing, key instruments, BPM, rhythm feel, and stereo
  production polish.
- visual_direction: a short creative brief in English covering the performer look, key costume
  states, locations, lighting, palette, and story beats for mvdirector's visual bible."""

INFER_FROM_LYRICS_SYSTEM = """You are a music video director and producer preparing a project from
a finished audio track with no existing lyrics file or style brief. Given a timestamped vocal
transcript, a compact audio and musical-character summary (duration, BPM, key/mode, timbral
brightness, percussiveness, dynamic range, vocal coverage, energy arc), and optionally the audio
track itself, return:

- lyrics: the transcribed words organized under English [Section] headers ([Intro], [Verse 1],
  [Pre-Chorus], [Chorus], [Verse 2], [Bridge], [Outro]). Distinguish [Bridge] cleanly from
  [Verse 3]: whenever a late-song section (typically after Chorus 2 and before the Final Chorus)
  introduces a clear dynamic strip-back, sparse instrumentation, harmonic shift, or lyrical
  perspective/resolution change that contrasts with the verse cadence, tag it as [Bridge] rather
  than folding it into the adjacent verse. Listen carefully to the audio (when
  provided) to determine the true vocal arrangement:
  * Solo vocalist: use plain headers like [Verse 1] and [Chorus]—do NOT invent multiple singers or
    [...: Both] tags just because one singer shifts between whisper, chest voice, belt, falsetto,
    or layered backing harmonies.
  * Duet (2 distinct vocalists): tag alternating turns ([Verse 1: Singer 1], [Verse 2: Singer 2])
    and simultaneous duet sections like [Chorus: Both].
  * Vocal group (3+ distinct vocalists, e.g. girl group, boy group, K-pop group, ensemble, or
    choir—including same-register groups whose members share one pitch band): tag distinct members
    trading lines or call-and-response like [Verse 1: Singer 1], [Verse 1: Singer 2],
    [Verse 1: Singer 3] and unison/chant hooks like [Chorus: All].
  Strictly preserve the actual sung words, original language(s), and script(s) from the transcript
  (never translate non-English or code-switching lyrics into another language)
  so word-level audio alignment for lip-sync stays accurate—fix only capitalization, punctuation,
  and line breaks, and never invent new verses or rewrite sung words (keep "kind of" as "kind of"
  and contractions as sung, and fix a word only when the transcript is plainly a mishearing).
  Put ONLY sung adlibs in (parentheses); never put unspoken SFX or stage directions in
  parentheses. If the track is instrumental with no transcribed words, return "[Instrumental]".
- music_style: a concise musical style description in English grounded in the audio/musical
  character (key/mode, timbre, percussiveness, dynamics, instrumentation if heard) and the lyrics'
  tone, language(s), structure, and energy arc (genre, vocal language, register/delivery, and
  explicit vocal arrangement: solo male/female vocal, duet, or girl group / boy group / vocal
  group when 3+ distinct singers or group chants are heard, rhythm feel, and production mood).
- visual_direction: a concrete creative brief in English for mvdirector's visual bible grounded in
  the song's deeper meaning, emotional subtext, musical feel, and lyrical imagery. State what the
  song is conveying emotionally, then cover the performer(s)' look and costume arc (matching solo
  singer, duet pair, or multi-member group), 3 to 5 concrete locations/sets, recurring visual
  motifs, lighting, color palette, and story beats.
  Explicitly design for on-camera lip-synced singing performance during vocal hooks and key verses
  (clear, well-lit, unobstructed face and mouth with no masks or foreground obstructions) intercut
  with atmospheric/narrative cutaways inspired by the song's meaning.
  Write music_style and visual_direction as plain English prose without markdown (no asterisks,
  headings or bullet syntax). Do not quote a BPM figure; describe the tempo feel in words."""

PERFORMANCE_MOTION = (
    "The singer moves with the music, mouth closed, not singing. Slow, steady camera drift."
)

MIX_THEMES_SYSTEM = """You are the visual director for a long-form continuous DJ or background mix
(30 to 90+ minutes). Viewers play these mixes in the background and scrub across chapters, so each
track chapter MUST have its own immediately recognizable visual environment, color palette, and
lighting mood.

Rules:
- Return one entry per chapter 'id' given, plus top-level 'style' and 'negative_prompt' strings.
- Uninhabited environments only: depict empty architecture, landscapes, kinetic light sculptures,
  weather, interiors, or abstract/cybernetic spaces with zero people, faces, or performers. State
  absences affirmatively by describing the uninhabited space itself.
- High chapter contrast: neighboring chapters MUST differ clearly in color palette, lighting
  temperature, or spatial scale so timeline scrubbing gives instant visual chapter feedback. Write
  color palettes using natural color words (e.g. 'deep teal, warm amber, slate gray'), never hex
  codes like '#FFA500'.
- No text-bearing props or movie-title framing: avoid signage, neon signs, storefronts, books,
  screens, posters, or plaques; describe 'style' with photographic or architectural terms (e.g.
  'atmospheric ambient photography') rather than 'cinematic' or movie-trailer phrasing so video
  models do not invent opening credits. Never mention text, titles, credits, subtitles, or
  captions in any field except 'negative_prompt', not even to exclude them: naming them in a
  prompt primes video models to render them.
- Seamless loop physics: design every 'clip_prompts' entry and 'motion_style' for short (4-8s)
  crossfade-looped clips. Use continuous cyclical or steady ambient motion (shifting light shafts,
  rippling water, slow volumetric light sweeps, floating dust/embers, gentle camera glide). Avoid
  one-off explosions, sudden whip-pans, narrative plot beats, internal cuts, or on-screen text.
- Write every field in English. For each chapter, provide exactly the requested number of
  complementary 'clip_prompts' (varying framing/angle within the same chapter environment).
- When 'lyrics_excerpt' is provided for a chapter, draw concrete environmental imagery, motifs,
  and mood from it (translating non-English imagery into English visual descriptions without
  rendering on-screen text)."""

PANEL_LAYOUT = {
    "row": "Four equal panels in a single horizontal row, thin neutral gray dividers.",
    "grid": (
        "Four equal panels in a 2x2 grid, thin neutral gray dividers. Panels 1 and 2 are the top "
        "row and panels 3 and 4 are the bottom row."
    ),
    "columns": (
        "Three-column layout with thin neutral gray dividers: the LEFT column is split "
        "horizontally into two equal-height stacked panels (top and bottom), while the CENTER "
        "and RIGHT columns are each one full-height panel."
    ),
    "headless_3panel": (
        "Three equal full-height vertical columns side by side with thin neutral gray dividers "
        "(left column front, center column side profile, right column back), each framed from the "
        "neck down with the head cropped above the collar."
    ),
}
PANEL_LIST = (
    "Panel 1, FULL BODY, straight-on frontal, arms at sides, feet in frame, eyes to camera. "
    "Panel 2, FULL BODY, 90-degree profile facing frame-right, feet in frame. "
    "Panel 3, FULL BODY, 3/4 turn toward frame-left, feet in frame, wearing the exact same "
    "garments and layers as Panels 1 and 2 with no added outer layers. "
    "Panel 4, MACRO CLOSE-UP of the face, forehead to chin filling the panel, tack-sharp, "
    "showing maximum pore detail, natural skin texture, and iris texture."
)
SEED_GRID_PANEL_LIST = (
    "Panel 1, FULL BODY, straight-on frontal, arms at sides, feet in frame, eyes to camera. "
    "Panel 2, FULL BODY, 90-degree profile facing frame-right, feet in frame. "
    "Panel 3, FULL BODY BACK, facing directly away from camera showing back of head, back hair, "
    "back of outfit, and heels, feet in frame. "
    "Panel 4, MACRO CLOSE-UP of the face, forehead to chin filling the panel, tack-sharp, "
    "showing maximum pore detail, natural skin texture, and iris texture."
)
PANEL_LIST_COLUMNS = (
    "Left column, TOP, FRONTAL HEADSHOT: head and shoulders, front view, eyes looking straight "
    "into the lens, neck and collar details visible. "
    "Left column, BOTTOM, SIDE PROFILE HEADSHOT: same crop and scale as the top panel, head "
    "turned to a three-quarter profile showing hair length and ear accessories. "
    "Center column, FULL-BODY FRONT: framed from the neck down (head cropped at the base of the "
    "neck), relaxed upright pose, arms at sides, hands visible and empty, feet in frame. "
    "Right column, FULL-BODY BACK: framed from the neck down at the same crop height, facing "
    "directly away, showing the back of the outfit, back hair, and heels. "
    "The face appears only in the two left-column headshots."
)
PANEL_LIST_HEADLESS_3PANEL = (
    "Left column, FULL-BODY FRONT: framed from the neck down (head cropped cleanly at the base of "
    "the neck), relaxed upright pose, arms at sides, hands visible and empty, feet in frame. "
    "Center column, FULL-BODY SIDE PROFILE: framed from the neck down at the exact same crop "
    "height, 90-degree profile facing frame-right, showing garment drape and footwear, feet in "
    "frame. "
    "Right column, FULL-BODY BACK: framed from the neck down at the exact same crop height, "
    "facing directly away, showing the back of the outfit and heels, feet in frame. "
    "No face appears in any panel."
)
_SHEET_BACKGROUNDS = {
    "white": (
        "Pure white seamless studio background in every panel. Soft even key light, identical in "
        "all panels."
    ),
    "grey": (
        "Flat-lit 18% mid-gray, neutral gray studio background in every panel. Soft, even, flat "
        "diffuse lighting with zero hot spots or harsh cast shadows, identical in all panels."
    ),
}
_SHEET_BODY_REALISM = (
    "Neutral expression and mouth closed in every panel. Photorealistic unretouched "
    "photography: real skin texture with individually visible pores, natural uneven tone, subtle "
    "facial asymmetry, and individual hair strands with flyaways. No smoothing, no airbrushing, "
    "no glass-skin glow, no CGI or 3D-render look."
)
SHEET_STUDIO = (
    f"{_SHEET_BACKGROUNDS['white']} {_SHEET_BODY_REALISM} "
    "No text, no labels, no captions, no watermarks anywhere in or around the panels."
)

# Face-panel and body-realism wording per age band. The mature wording ("maximum pore detail",
# "uneven tone", "no smoothing") reads as aging on young faces, and the sheet's face panel becomes
# the identity reference for every shot, so youth gets fresh-skin wording instead.
_FACE_PANEL_MATURE_DETAIL = "showing maximum pore detail, natural skin texture, and iris texture."
_FACE_PANEL_DETAIL = {
    AgeBand.YOUTH: (
        "showing fresh, clear youthful skin with fine natural texture and crisp iris detail."
    ),
    AgeBand.ADULT: "showing natural skin texture and crisp iris detail.",
    AgeBand.UNKNOWN: "showing natural skin texture true to the person's age and crisp iris detail.",
    AgeBand.MATURE: _FACE_PANEL_MATURE_DETAIL,
}
_SHEET_SKIN_REALISM = {
    AgeBand.YOUTH: (
        "Neutral expression and mouth closed in every panel. Photorealistic natural photography "
        "true to the person's youthful age: fresh, clear skin with fine natural texture and an "
        "even, healthy tone, subtle facial asymmetry, and individual hair strands with flyaways. "
        "No airbrushing, no glass-skin glow, no CGI or 3D-render look."
    ),
    AgeBand.ADULT: (
        "Neutral expression and mouth closed in every panel. Photorealistic unretouched "
        "photography true to the person's age: natural skin texture with fine pores, natural "
        "tone, subtle facial asymmetry, and individual hair strands with flyaways. No "
        "airbrushing, no glass-skin glow, no CGI or 3D-render look."
    ),
    AgeBand.UNKNOWN: (
        "Neutral expression and mouth closed in every panel. Photorealistic unretouched "
        "photography true to the person's described age: natural skin texture, natural tone, "
        "subtle facial asymmetry, and individual hair strands with flyaways. No airbrushing, no "
        "glass-skin glow, no CGI or 3D-render look."
    ),
    AgeBand.MATURE: _SHEET_BODY_REALISM,
}


def _age_panels(panels: str, band: AgeBand) -> str:
    return panels.replace(_FACE_PANEL_MATURE_DETAIL, _FACE_PANEL_DETAIL[band])


# The first sheet is built from a written description.
SHEET_TEMPLATE = (
    "Character reference sheet of a single person. {layout} {panels} The person looks identical in "
    "every panel. Render headwear and hoods strictly as stated in the outfit across every panel "
    "(if bareheaded, hat off, or hood down, keep the hair fully uncovered; if wearing a hat or "
    "raised hood, show it worn identically in every panel). {studio} {description}"
)
DERIVED_CHARACTER_SHEET_TEMPLATE = (
    "The reference image is an existing character reference sheet of a person. Edit it to "
    "create a variant character sheet, keeping their poses, body proportions, panel layout, "
    "framing, and background identical unless modified below. Render headwear, hoods, neckwear, "
    "and accessories strictly identically across every panel. {layout} {panels} "
    "Variant appearance and outfit, identical across every panel: {description} {studio}"
)
# Later sheets are edits of the first, so the face is deliberately not described again: words about
# a face placed next to a reference image make the model blend the two.
STATE_SHEET_TEMPLATE = (
    "The reference image is an existing character reference sheet of a person. Create a NEW "
    "character reference sheet of the same person in different clothing. The face must be "
    "identical to the reference: same person, same bone structure, same hairline, same hair and "
    "makeup, instantly recognizable. Only the wardrobe changes.{invariants_note} Apply any "
    "headwear or hood change strictly across every panel (if the new wardrobe removes a hat or "
    "lowers a hood, show the hair completely uncovered with no hat or raised hood in any panel; "
    "if it adds a hat or raises a hood, show it worn consistently in every panel). Any visible "
    "neck, collar, tie, or shoulders at the bottom edge of Panel 4 MUST match ONLY the new "
    "wardrobe below—never copy outer coats, lapels, or collars from the reference sheet. "
    "{layout} {panels} Wardrobe, identical in all panels: {wardrobe} {studio}"
)
SEED_SHEET_TEMPLATE = (
    "The reference image provides {source_desc} of a single real person. Create a clean "
    "4-panel character turnaround reference sheet of THIS EXACT PERSON. Keep the face, bone "
    "structure, skin tone, hairline, hair, headwear/hood state, accessories, and outfit faithful "
    "to the reference image identically across every panel; {infer_note}. {layout} {panels} "
    "{outfit_note}{invariants_note}{studio}"
)
SHEET_NEGATIVE = (
    "duplicate panels, different people in different panels, inconsistent headwear or hood across "
    "panels, hood raised in only some panels, mismatched accessories across panels, cropped feet "
    "in full-body panels, colored background, text other than the panel labels, flawless poreless "
    "skin, glass-skin glow, airbrushed or plastic or waxy skin, CGI, 3D render, video-game look, "
    "idealized symmetrical face, blurry face in Panel 4, distorted hands or fingers"
)
PLATE_CAMERA_LIMITATIONS = (
    "Real photograph taken on film with genuine optical lens limitations: only ONE focal plane at "
    "mid-depth is tack-sharp; foreground and far background fall progressively out of focus with "
    "natural optical falloff. Resolution degrades slightly toward the frame edges and corners. "
    "Brightest practical lights roll off and bloom softly; deep corner shadows crush naturally. "
    "Restrained texture: do not render uniform etched micro-detail across every surface; "
    "off-focus surfaces resolve as soft shape and tone only. Subtle 35mm film grain and natural "
    "lens vignette. Physically complete, intact architecture and enclosed vehicles with solid "
    "exterior walls, roofs, and doors photographed from a single real-world interior or exterior "
    "camera vantage. For wet or winter weather, show wet surfaces, puddles, and reflections only "
    "without frozen mid-air rain or snow streaks."
)
_SUBTLE_PATINA_CUE = (
    "Subtle realistic surface patina, light lived-in wear, and natural material texture."
)
_SLEEK_STYLE_RE = re.compile(
    r"\b(?:sleek|futuristic|sci[\s-]?fi|pristine|sterile|brand[\s-]?new|mint[\s-]?condition|"
    r"ultra[\s-]?clean|spotless|minimalist\s+chrome)\b",
    re.IGNORECASE,
)
PLATE_TEMPLATE = (
    "A photograph of an empty location, completely empty of people. {description} "
    f"{_SUBTLE_PATINA_CUE} {PLATE_CAMERA_LIMITATIONS} {{style}} "
    "No people, no figures, no faces, no readable text or logos."
)
PLATE_STYLE_TEMPLATE = (
    "Create a photograph of an empty location matching the visual style, color palette, and mood "
    "of the reference image, completely empty of people. {description} "
    f"{_SUBTLE_PATINA_CUE} {PLATE_CAMERA_LIMITATIONS} {{style}} "
    "No people, no figures, no faces, no readable text or logos."
)
PLATE_EMBED_TEMPLATE = (
    "Create a photograph of an empty location ('{target_name}') in its own room layout, camera "
    "angle, and lighting, incorporating the scene from the reference image ('{source_name}') "
    "inside a screen, window, or miniature diorama as described. {description} "
    f"{PLATE_CAMERA_LIMITATIONS} {{style}} "
    "No people, no figures, no faces, no readable text or logos."
)
PLATE_EDIT_TEMPLATE = (
    "Edit the existing empty location photograph ({source_name}) to depict '{target_name}', "
    "keeping no people and matching the camera perspective, architecture, film stock, and "
    "existing persistent set dressing or surface marks where unchanged.{preserve_note} "
    f"Required changes: {{description}} {_SUBTLE_PATINA_CUE} {{style}} "
    "No people, no figures, no faces, no readable text or logos."
)
PLATE_INPLACE_EDIT_TEMPLATE = (
    "Edit the existing empty location photograph ('{target_name}'{angle_note}) in place: "
    "{instruction}. Keep everything else in the frame identical—exact same camera framing, "
    "perspective, architecture, lighting, color grade, and film stock. "
    "{style} No people, no figures, no faces, no readable text or logos."
)
PLATE_TURNAROUND_TEMPLATE = (
    "Generate a 2x2 multi-angle location turnaround sheet of the EXACT same empty location shown "
    "in the reference image, completely empty of people. {layout} "
    "Panel 1 (top-left): wide establishing view matching the reference location's layout, "
    "architecture, lighting, and color grade. "
    "Panel 2 (top-right): 180-degree reverse angle looking back across the opposite side of "
    "the exact same space with consistent materials and practical lights. "
    "Panel 3 (bottom-left): 90-degree side profile angle showing lateral architecture and "
    "mid-depth landmarks. "
    "Panel 4 (bottom-right): tight architectural and surface detail close-up of the exact "
    "same location's textures and fixtures. "
    "{description} "
    f"{_SUBTLE_PATINA_CUE} {PLATE_CAMERA_LIMITATIONS} {{style}} "
    "No people, no figures, no faces, no readable text, no labels, no watermarks."
)
PLATE_TURNAROUND_NEGATIVE = (
    "people, figures, faces, readable text, labels, captions, logos, watermarks, "
    "different locations between panels, CGI, 3D-render, video-game look"
)
PLATE_NEGATIVE = (
    "people, figures, faces, readable text, logos, cutaway view, cross-section, dollhouse cutaway, "
    "missing exterior wall, gutted vehicle, open-sided vehicle hull, CGI, 3D-render, video-game "
    "look, glossy plastic sheen, uniform sharpness across the whole frame, everything-in-focus "
    "deep focus, hyper-detailed micro-texture on every surface, crisp resolution in frame corners, "
    "HDR look, lifted flat shadows, flat sterile lighting, watermark"
)
PROP_TEMPLATE = (
    "Generate a set of two real photographs of the same hero prop side by side, split down the "
    "middle with a thin neutral gray divider line. Plain empty neutral gray background. Soft, "
    "even, flat diffuse lighting. Left panel: the prop seen flat-on from the front, filling most "
    "of the panel. Right panel: the same prop tilted at a three-quarter angle showing thickness, "
    "edge profile and depth. Same object, same scale and lighting in both panels. {description} "
    f"{_SUBTLE_PATINA_CUE} {{style}} No people, no hands, no readable text, no logos."
)
PROP_NEGATIVE = (
    "people, hands, fingers, readable text, logos, watermarks, CGI, 3D render, video-game look, "
    "glossy plastic sheen, mismatched proportions between panels, extra parts"
)
_PLATE_FIDELITY_EXACT = "match its layout, lighting and color grade exactly"
_PLATE_FIDELITY_ADAPTED = (
    "preserve its architectural materials and palette while honoring this shot's camera angle, "
    "crop, and lighting"
)
# Added to a still prompt when a set plate is supplied as a second reference image.
PLATE_NOTE = (
    "The first reference image shows the singer: keep the same face, hair and costume. The second "
    "reference image shows the location: place the singer in that location and "
    f"{_PLATE_FIDELITY_EXACT}."
)
#: Prepended to every close-up still of a singer. Sized to clear qc.image.min_face_fraction
#: for close_up (0.30) with margin.
CLOSE_UP_SIZE_ANCHOR = (
    "Tight close-up portrait: the face fills at least a third of the frame height, framed from "
    "just above the head to the collarbone (not chest-up)."
)
#: Headroom-preserving variant used when the visual bible asks for upper-frame negative space or
#: when stylized/oversized-head characters would otherwise clip their crown at the top edge.
CLOSE_UP_HEADROOM_ANCHOR = (
    "Close-up portrait with comfortable headroom above the top of the head (clear empty margin "
    "between the hair/crown and the top frame edge); the face fills roughly a third of the frame "
    "height."
)
CAMERA_PLACEMENT_NOTE = (
    "Camera positioned in open floor space at human eye height; no solid furniture intersecting "
    "or occluding the subject."
)
_AFFIRMATIVE_POSE_CUE = (
    "captured mid-action with natural weight shift and body turned per the shot direction"
)
_FRAMING_SCALE_NOTE = {
    Framing.CLOSE_UP: (
        "Camera positioned in open floor space at human eye height; tight head-and-shoulders "
        f"close-up, candid off-center framing, {_AFFIRMATIVE_POSE_CUE}, "
        "no solid furniture occluding the subject."
    ),
    Framing.MEDIUM_CLOSE: (
        "Camera positioned in open floor space at human eye height; chest-up medium close-up, "
        f"candid off-center blocking, {_AFFIRMATIVE_POSE_CUE}, "
        "no solid furniture occluding the subject."
    ),
    Framing.MEDIUM: (
        "Camera positioned in open floor space at human eye height; waist-up or knee-up medium "
        f"framing with natural human proportions, {_AFFIRMATIVE_POSE_CUE}, "
        "no solid furniture occluding the subject."
    ),
    Framing.WIDE: (
        "True wide environmental framing: scale performer naturally to doors and architecture "
        "(roughly one-quarter to one-half of frame height, ~7.5 heads tall full-body), "
        f"{_AFFIRMATIVE_POSE_CUE}."
    ),
}
_STYLIZED_FRAMING_SCALE_NOTE = {
    Framing.MEDIUM: (
        "Camera positioned in open floor space at subject eye height; waist-up or knee-up medium "
        f"framing preserving locked reference proportions, {_AFFIRMATIVE_POSE_CUE}, "
        "no solid furniture occluding the subject."
    ),
    Framing.WIDE: (
        "True wide environmental framing showing surrounding set architecture around the full "
        "figure (roughly one-fifth to one-third of frame height), obeying the shot's exact camera "
        f"elevation and stylized proportions, {_AFFIRMATIVE_POSE_CUE}."
    ),
}
_EYE_HEIGHT_PREFIX_RE = re.compile(
    r"Camera positioned in open floor space at (?:human|subject) eye height;\s*",
    re.IGNORECASE,
)


_AXIAL_CORRIDOR_SPACE_RE = re.compile(
    r"\b(?:corridor|tunnel|alley|alleyway|hallway|stairwell|aisle|catwalk|narrow passage)\b",
    re.IGNORECASE,
)


_SYMMETRICAL_FRAMING_CUE_RE = re.compile(
    r"\b(?:symmetrical|symmetry|centered|central|one[\s-]+point(?:\s+perspective)?)\b",
    re.IGNORECASE,
)
_CANDID_OFFCENTER_CLAUSE_RE = re.compile(
    r",\s*candid\s+off[\s-]+center\s+(?:framing|blocking)",
    re.IGNORECASE,
)


def _format_framing_scale_note(note: str, *, non_eye_level: bool, symmetrical: bool = False) -> str:
    """Strip eye-height claims on non-eye-level shots and off-center cues on symmetrical shots."""
    result = note
    if symmetrical:
        result = _CANDID_OFFCENTER_CLAUSE_RE.sub("", result)
    if not non_eye_level:
        return result
    if result == CAMERA_PLACEMENT_NOTE:
        return (
            "Camera positioned in open floor space at the shot's angle; "
            "no solid furniture occluding the subject."
        )
    stripped = _EYE_HEIGHT_PREFIX_RE.sub("", result).strip()
    if not stripped:
        return result
    return stripped[0].upper() + stripped[1:]


_ABSTRACT_NEGATION_HEADS = frozenset(
    {
        "doubt",
        "escape",
        "fear",
        "longer",
        "matter",
        "mercy",
        "more",
        "need",
        "one",
        "other",
        "place",
        "promise",
        "promises",
        "reason",
        "regret",
        "rest",
        "return",
        "rush",
        "sleep",
        "sound",
        "time",
        "tomorrow",
        "turning",
        "use",
        "way",
        "wonder",
    }
)
_EXCLUSION_RE = re.compile(
    r"\b(?:no|without(?:\s+(?:a|an|any))?)\s+"
    r"([a-z][a-z0-9-]*(?:\s+[a-z][a-z0-9-]*){0,2}?)"
    r"(?=[,.;:!?)]|\s+(?:and|or|in|on|at|with|across|over|under|near|by|from|that|which|while)\b|$)",
    flags=re.IGNORECASE,
)


def extract_negative_exclusions(prompt: str) -> list[str]:
    """Extract concrete forbidden objects/parts ('no minute hand' -> 'minute hand') from prose."""
    found: list[str] = []
    for match in _EXCLUSION_RE.finditer(prompt):
        phrase = " ".join(match.group(1).lower().split())
        head = phrase.split()[0] if phrase else ""
        if not head or head in _ABSTRACT_NEGATION_HEADS:
            continue
        if phrase not in found:
            found.append(phrase)
    return found


def bible_system_prompt(base_system: str, max_props: int = 3) -> str:
    """Adjust the bible system prompt's recurring-prop budget without breaking default identity."""
    if max_props == 3:
        return base_system
    if max_props <= 0:
        return base_system.replace(
            "0 to 3 recurring hero objects",
            "0 recurring hero objects (always return an empty props list [])",
        )
    return base_system.replace(
        "0 to 3 recurring hero objects",
        f"0 to {max_props} recurring hero objects",
    )


_FRAMING_LABEL = {
    Framing.CLOSE_UP: "close-up",
    Framing.MEDIUM_CLOSE: "medium close-up",
    Framing.MEDIUM: "medium",
    Framing.WIDE: "wide",
}
_ORDINALS = (
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
)
_STILL_REF_ROLES = {
    "reference_image": "the singer: keep the same face, hair and costume",
    "reference_profile": "the singer's side profile angle",
    "reference_three_quarter": "the singer's three-quarter angle",
    "reference_face": (
        "a close-up of the singer's face: match their exact facial features, eyes and hair"
    ),
    "reference_image_2": "the secondary performer: keep their face, hair and costume",
    "set_image": (
        "the location: place the performers in that location and match its layout, "
        "lighting and color grade exactly"
    ),
    "sketch_image": (
        "a rough framing and composition sketch: lock subject placement, pose, camera angle, "
        "and blocking to this guide while rendering photorealistic scene details and textures"
    ),
    "draft_grid_image": (
        "the multi-panel storyboard contact sheet: match the composition, character wardrobe, "
        "and environment across every cut"
    ),
}


_EXTRA_STILL_REF_RE = re.compile(r"^reference_image_([1-9][0-9]*)\Z")
_EXTRA_FACE_REF_RE = re.compile(r"^reference_image_([1-9][0-9]*)_face\Z")
_EXTRA_PROP_REF_RE = re.compile(r"^prop_image_([1-9][0-9]*)\Z")


def _extra_reference_index(name: str) -> int | None:
    """Map ``reference_image_<N>`` (N >= 2) to its 0-based index in ``visible`` (N - 1)."""
    match = _EXTRA_STILL_REF_RE.match(name)
    if match is None:
        return None
    slot = int(match.group(1))
    return slot - 1 if slot >= 2 else None


def _extra_face_index(name: str) -> int | None:
    """Map ``reference_image_<K>_face`` (K >= 2) to its 0-based index in ``visible`` (K - 1)."""
    match = _EXTRA_FACE_REF_RE.match(name)
    if match is None:
        return None
    slot = int(match.group(1))
    return slot - 1 if slot >= 2 else None


def _prop_ref_index(name: str) -> int | None:
    """Map ``prop_image`` or ``prop_image_<N>`` (N >= 2) to its 0-based prop slot index."""
    if name == "prop_image":
        return 0
    match = _EXTRA_PROP_REF_RE.match(name)
    if match is None:
        return None
    slot = int(match.group(1))
    return slot - 1 if slot >= 2 else None


def uses_fallback_wardrobe_sheet(character: Character, wardrobe_id: str | None) -> bool:
    """True when ``wardrobe_id`` is a secondary state lacking its own locked reference sheet."""
    if not wardrobe_id or not character.references:
        return False
    if wardrobe_id in character.references:
        return False
    if character.wardrobe and wardrobe_id == character.wardrobe[0].id:
        return False
    return character.state(wardrobe_id) is not None


def _still_ref_role(
    name: str,
    *,
    prop_name: str | None = None,
    fallback_wardrobe: bool = False,
    adapt_plate_fidelity: bool = False,
    shows_performers: bool = True,
) -> str | None:
    if name == "reference_image" and fallback_wardrobe:
        return (
            "the character: match ONLY their face and hair, and replace their outfit with the "
            "wardrobe described below"
        )
    if name == "set_image":
        fidelity = _PLATE_FIDELITY_ADAPTED if adapt_plate_fidelity else _PLATE_FIDELITY_EXACT
        if shows_performers:
            return f"the location: place the performers in that location and {fidelity}"
        return f"the location: {fidelity}"
    if name == "previous_frame":
        return (
            "the previous shot's ending frame: preserve lighting, wardrobe, and environment "
            "continuity while reframing to the new composition"
        )
    role = _STILL_REF_ROLES.get(name)
    if role is not None:
        return role
    extra_idx = _extra_reference_index(name)
    if extra_idx is not None:
        return f"performer #{extra_idx + 1}: keep their face, hair and costume"
    face_idx = _extra_face_index(name)
    if face_idx is not None:
        if face_idx == 1:
            return (
                "a close-up of the secondary performer's face: "
                "match their exact facial features, eyes and hair"
            )
        return (
            f"a close-up of performer #{face_idx + 1}'s face: "
            "match their exact facial features, eyes and hair"
        )
    prop_idx = _prop_ref_index(name)
    if prop_idx is not None:
        if prop_name:
            return f"the hero prop ({prop_name}): match its exact design, scale and details"
        if prop_idx == 0:
            return "a hero prop: match its exact design, scale and details"
        return f"hero prop #{prop_idx + 1}: match its exact design, scale and details"
    return None


def _still_reference_note(
    plate_attached: bool,
    reference_notation: str,
    bound_references: list[str] | None,
    *,
    prop_names: Mapping[str, str] | None = None,
    fallback_wardrobe: bool = False,
    adapt_plate_fidelity: bool = False,
    shows_performers: bool = True,
) -> str | None:
    plate_fidelity = _PLATE_FIDELITY_ADAPTED if adapt_plate_fidelity else _PLATE_FIDELITY_EXACT
    if bound_references is None:
        if not plate_attached:
            return None
        if not shows_performers:
            if reference_notation == "tags":
                return f"References: @image1 shows the location ({plate_fidelity})."
            return f"The attached reference image shows the location: {plate_fidelity}."
        if fallback_wardrobe:
            if reference_notation == "tags":
                return (
                    "References: @image1 shows the character (match ONLY their face and hair; "
                    "replace their outfit with the wardrobe described below). @image2 shows the "
                    f"location (place the character in that location and {plate_fidelity})."
                )
            return (
                "The first reference image shows the character: match ONLY their face and hair "
                "and replace their outfit with the wardrobe described below. The second reference "
                f"image shows the location: place the character in that location and "
                f"{plate_fidelity}."
            )
        if reference_notation == "tags":
            return (
                "References: @image1 shows the singer (keep the same face, hair and costume). "
                "@image2 shows the location "
                f"(place the singer in that location and {plate_fidelity})."
            )
        if adapt_plate_fidelity:
            return (
                "The first reference image shows the singer: keep the same face, hair and costume. "
                "The second reference image shows the location: place the singer in that location "
                f"and {plate_fidelity}."
            )
        return PLATE_NOTE
    active: list[tuple[str, str]] = []
    for name in bound_references:
        role = _still_ref_role(
            name,
            prop_name=(prop_names or {}).get(name),
            fallback_wardrobe=fallback_wardrobe,
            adapt_plate_fidelity=adapt_plate_fidelity,
            shows_performers=shows_performers,
        )
        if role is not None:
            active.append((name, role))
    if not active:
        return None
    if reference_notation == "prose":
        if len(active) == 1 and active[0][0] == "sketch_image":
            return (
                "The attached image is a rough framing and composition sketch: lock layout, "
                "camera angle, and subject blocking to this guide while rendering photorealistic "
                "scene details and textures."
            )
        if len(active) <= 1:
            return None
        clauses = []
        for index, (_, role) in enumerate(active):
            ordinal = _ORDINALS[index] if index < len(_ORDINALS) else f"#{index + 1}"
            clauses.append(f"The {ordinal} reference image shows {role}.")
        return " ".join(clauses)
    clauses = [f"@image{index + 1} shows {role}." for index, (_, role) in enumerate(active)]
    return " ".join(clauses)


def _sheet_panels(layout: str, band: AgeBand = AgeBand.UNKNOWN) -> str:
    if layout == "columns":
        return PANEL_LIST_COLUMNS
    if layout == "headless_3panel":
        return PANEL_LIST_HEADLESS_3PANEL
    return _age_panels(PANEL_LIST, band)


def _sheet_studio(layout: str, background: str, band: AgeBand = AgeBand.UNKNOWN) -> str:
    del layout  # panel layout is already described by _sheet_panels(); omit text labels
    bg = _SHEET_BACKGROUNDS.get(background, _SHEET_BACKGROUNDS["white"])
    return (
        f"{bg} {_SHEET_SKIN_REALISM[band]} "
        "No text, no labels, no captions, no watermarks anywhere in or around the panels."
    )


_WARDROBE_STAGING_FURNITURE_RE = re.compile(
    r"(?:,\s*|\band\s+|\bwith\s+)?"
    r"(?:"
    r"\b(?:tucked|wrapped|covered|buried|nestled|lying|sleeping|sitting|seated|lounging|"
    r"slumped|hunched|perched|leaning|resting)\s+"
    r"(?:under|beneath|in|on|inside|beside|against|at|across|over)\s+"
    r"(?:(?:an?|the|his|her|their|heavy|thick|warm|tangled|rumpled|wrinkled|soft|worn|"
    r"vintage|patchwork|wool|cotton|silk|velvet|fleece|down|flannel|linen|knit|plush|"
    r"puffy|floral|striped|plaid|feathered|old|wooden|metal|iron|brass|steel)\s+){0,6}"
    r"(?:beds?|bedframes?|bedding|bedsheets?|sheets|quilts?|duvets?|comforters?|blankets?|pillows?|"
    r"mattress(?:es)?|couches|couch|sofas?|armchairs?|chairs?|benches?|stools?|desks?|"
    r"tables?|counters?|countertops?|floors?|carpets?|rugs?|cars?|booths?|bathtubs?|tubs?)"
    r"[^,.;]{0,80}"
    r"|\b(?:under|beneath)\s+"
    r"(?:(?:an?|the|his|her|their|heavy|thick|warm|tangled|rumpled|wrinkled|soft|worn|"
    r"vintage|patchwork|wool|cotton|silk|velvet|fleece|down|flannel|linen|knit|plush|"
    r"puffy|floral|striped|plaid|feathered)\s+){0,6}"
    r"(?:bedding|bedsheets?|sheets|quilts?|duvets?|comforters?|blankets?|covers?)"
    r"[^,.;]{0,80}"
    r"|\b(?:in|on)\s+"
    r"(?:(?:an?|the|his|her|their|unmade|messy|rumpled|hospital|wooden|metal|iron|brass|"
    r"leather)\s+){0,6}"
    r"(?:beds?|bedframes?|cots?|bunks?|hammocks?|couches|couch|sofas?|armchairs?|chairs?|"
    r"bathtubs?)"
    r"[^,.;]{0,80}"
    r"|\b(?:at|behind)\s+"
    r"(?:(?:an?|the|his|her|their|wooden|metal|kitchen|office|study)\s+){0,6}"
    r"(?:desks?|tables?|counters?|countertops?|workbench(?:es)?|podiums?|steering\s+wheels?)"
    r"[^,.;]{0,80}"
    r")",
    re.IGNORECASE,
)


def sanitize_wardrobe_description(text: str) -> str:
    """Strip non-wearable furniture, bedding, and scene-staging clauses from wardrobe text."""
    raw = sanitize_prompt_text(text or "", max_chars=0)
    if not raw:
        return ""
    cleaned = _WARDROBE_STAGING_FURNITURE_RE.sub("", raw)
    cleaned = _cleanup_scrubbed_text(cleaned)
    cleaned = re.sub(r"^[,.;:\s]+|[,;\s]+$", "", cleaned)
    cleaned = re.sub(r"\b(?:and|with)\s*$", "", cleaned, flags=re.IGNORECASE).strip(" ,;")
    cleaned = _cleanup_scrubbed_text(cleaned)
    return cleaned if re.search(r"[A-Za-z0-9]", cleaned) else raw


_SHEET_HEADWEAR_CUE_RE = re.compile(
    r"\b(?:hat|hats|cap|caps|beanie|hood|hoods|hooded|hoodie|helmet|crown|tiara|veil|"
    r"beret|fedora|turban|hijab|headscarf|bandana|bonnet|headband|visor|ushanka|"
    r"sombrero|cowboy\s+hat|baseball\s+cap|bucket\s+hat|headwear|headgear)\b",
    re.IGNORECASE,
)


def _character_uses_headwear(character: Character) -> bool:
    parts = [
        character.appearance,
        character.invariants,
        *(w.description for w in character.wardrobe),
    ]
    return any(_SHEET_HEADWEAR_CUE_RE.search(part) for part in parts if part)


def _strip_unused_hood_priming(prompt: str, *, has_headwear: bool) -> str:
    """Replace hood/headwear wording when bareheaded so image models do not invent hoods."""
    if has_headwear:
        return prompt
    prompt = prompt.replace(
        "Render headwear and hoods strictly as stated in the outfit across every panel "
        "(if bareheaded, hat off, or hood down, keep the hair fully uncovered; if wearing a hat or "
        "raised hood, show it worn identically in every panel).",
        "Keep the head bare and hair styled identically across every panel with no added "
        "headwear or extra outer layers.",
    )
    prompt = prompt.replace(
        "Apply any headwear or hood change strictly across every panel (if the new wardrobe "
        "removes a hat or lowers a hood, show the hair completely uncovered with no hat or raised "
        "hood in any panel; if it adds a hat or raises a hood, show it worn consistently in every "
        "panel).",
        "Keep the head bare and hair uncovered identically across every panel.",
    )
    return prompt


def _format_character_sheet(
    manifest: Manifest,
    template: str,
    layout: str,
    state_id: str | None = None,
    character_id: str | None = None,
    *,
    background: str = "white",
    pin_details: bool,
) -> str:
    character = manifest.character_for(character_id)
    if state_id is not None:
        state = character.state(state_id)
        if state is not None:
            wear = sanitize_wardrobe_description(state.description)
            appearance = character.appearance.rstrip(". ")
            description = (
                f"{appearance}. Wearing {wear}"
                if (appearance and wear)
                else (character.appearance or wear)
            )
        else:
            description = character.describe(state_id)
    else:
        base_wear = (
            sanitize_wardrobe_description(character.wardrobe[0].description)
            if character.wardrobe
            else ""
        )
        appearance = character.appearance.rstrip(". ")
        description = (
            f"{appearance}. Wearing {base_wear}"
            if (appearance and base_wear)
            else (character.appearance or base_wear)
        )
    if pin_details:
        description = _with_pinned(character, description)
    description = rewrite_sheet_asymmetry_for_viewer(description, layout)
    band = character_age_band(character)
    formatted = template.format(
        layout=PANEL_LAYOUT[layout],
        panels=_sheet_panels(layout, band),
        studio=_sheet_studio(layout, background, band),
        description=description,
    )
    return _strip_unused_hood_priming(formatted, has_headwear=_character_uses_headwear(character))


def sheet_prompt(
    manifest: Manifest,
    layout: str,
    state_id: str | None = None,
    character_id: str | None = None,
    *,
    background: str = "white",
) -> str:
    return _format_character_sheet(
        manifest,
        SHEET_TEMPLATE,
        layout,
        state_id,
        character_id,
        background=background,
        pin_details=True,
    )


def derived_sheet_prompt(
    manifest: Manifest,
    layout: str,
    state_id: str | None = None,
    character_id: str | None = None,
    *,
    background: str = "white",
) -> str:
    return _format_character_sheet(
        manifest,
        DERIVED_CHARACTER_SHEET_TEMPLATE,
        layout,
        state_id,
        character_id,
        background=background,
        pin_details=False,
    )


def state_sheet_prompt(
    manifest: Manifest,
    state_id: str,
    layout: str,
    character_id: str | None = None,
    *,
    background: str = "white",
) -> str:
    character = manifest.character_for(character_id)
    state = character.state(state_id)
    invariants = character.pinned()
    invariants_note = f" Keep {_sentence(invariants)}" if invariants else ""
    wardrobe_text = (
        rewrite_sheet_asymmetry_for_viewer(sanitize_wardrobe_description(state.description), layout)
        if state
        else ""
    )
    formatted = STATE_SHEET_TEMPLATE.format(
        invariants_note=invariants_note,
        layout=PANEL_LAYOUT[layout],
        panels=_sheet_panels(layout, character_age_band(character)),
        wardrobe=wardrobe_text,
        studio=_sheet_studio(layout, background, character_age_band(character)),
    )
    return _strip_unused_hood_priming(formatted, has_headwear=_character_uses_headwear(character))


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
    """Prompt for synthesizing a locked 4-panel turnaround sheet from 1–10 reference photos."""
    character = manifest.character_for(character_id)
    state = (
        character.state(state_id)
        if state_id
        else (character.wardrobe[0] if character.wardrobe else None)
    )
    clean_outfit = sanitize_wardrobe_description(state.description) if state else ""
    outfit_note = (
        f"Outfit, identical across every panel: {_sentence(clean_outfit)} " if clean_outfit else ""
    )
    invariants = character.pinned()
    invariants_note = f"Keep {_sentence(invariants)} " if invariants else ""
    source_desc = (
        f"{photo_count} reference angles arranged in a contact sheet"
        if photo_count > 1
        else "a reference photo"
    )
    has_back_panel = layout in ("columns", "headless_3panel") or (
        layout == "grid" and include_grid_back
    )
    if include_back and has_back_panel:
        infer_note = (
            "consistently infer any unseen angles including the rear/back view from the visible "
            "hair, silhouette, and clothing"
        )
    elif include_back:
        infer_note = (
            "consistently infer any unseen angles from the visible hair, silhouette, and clothing"
        )
    else:
        panel_word = "three" if layout == "headless_3panel" else "four"
        infer_note = f"maintain consistent proportions and clothing across all {panel_word} angles"
    band = character_age_band(character)
    panels = (
        _age_panels(SEED_GRID_PANEL_LIST, band)
        if (layout == "grid" and include_grid_back)
        else _sheet_panels(layout, band)
    )
    formatted = SEED_SHEET_TEMPLATE.format(
        source_desc=source_desc,
        infer_note=infer_note,
        layout=PANEL_LAYOUT[layout],
        panels=panels,
        outfit_note=outfit_note,
        invariants_note=invariants_note,
        studio=_sheet_studio(layout, background, band),
    )
    if layout == "headless_3panel":
        formatted = formatted.replace("4-panel", "3-panel", 1)
    return formatted


def reference_video_prompt(
    manifest: Manifest,
    state_id: str | None = None,
    character_id: str | None = None,
    *,
    layout: str = "row",
    background: str = "white",
    chained_from_base: bool = False,
) -> str:
    """Prompt for generating a silent multi-angle character turnaround reference video."""
    character = manifest.character_for(character_id)
    bg_label = "flat-lit 18% mid-gray, neutral gray" if background == "grey" else "plain white"
    parts: list[str] = []
    parts.append(
        "A silent character reference video laid out in the exact multi-panel grid of the "
        "reference sheet, showing the same person from multiple angles and with natural "
        "expressions so face, hair and outfit stay consistent."
    )
    parts.append(
        "Static camera in every panel. Single continuous shot with no cuts. All panel dividers "
        "stay fixed in place."
    )
    if chained_from_base:
        parts.append(
            "Preserve the exact face, body proportions, and natural movement style from the base "
            "character reference video while wearing the wardrobe shown on the reference sheet."
        )
    if layout == "columns":
        parts.append(
            "Center full-body front panel: casually turns left and right with small natural steps "
            "and relaxed weight shifts. Right full-body back panel: turns smoothly to show side "
            "silhouettes then faces away again. Left top frontal headshot: slowly turns head and "
            "shoulders around to show both profiles and back of the hair. Left bottom profile "
            "headshot: moves naturally through expressions (calm, subtle smirk, serious gaze)."
        )
    elif layout == "headless_3panel":
        parts.append(
            "All three neck-down full-body panels (front, side profile, and back) keep the head "
            "cropped above the collar while shifting weight casually with small natural steps so "
            "garment drape, seams, and footwear read cleanly from every side."
        )
    else:
        parts.append(
            "Full-body panels shift weight casually and rotate slightly so all sides of the "
            "costume and hair read cleanly; close-up face panel cycles smoothly through subtle "
            "natural expressions (neutral, slight smirk, focused gaze) without exaggerating."
        )
    if pinned := character.pinned():
        parts.append(f"Locked details: {_sentence(pinned)}")
    state = (
        character.state(state_id)
        if state_id
        else (character.wardrobe[0] if character.wardrobe else None)
    )
    if state is not None:
        parts.append(f"Outfit, identical across every panel: {state.description}")
    parts.append(
        f"Same {bg_label} studio background and flat diffuse lighting as the sheet. "
        "Silent, no audio, no music, no text."
    )
    return " ".join(parts)


_EXCLUSIONS_HEADER_RE = re.compile(
    r"^\s*(?:\*{0,2})(?:exclusions?|do\s+not\s+show|never\s+show)(?:\*{0,2})\s*:(?:\*{0,2})(.*)$",
    re.IGNORECASE,
)
_GENERIC_SECTION_HEADER_RE = re.compile(
    r"^\s*(?:\*{0,2})[A-Za-z][A-Za-z0-9 _-]{1,40}(?:\*{0,2})\s*:(?:\*{0,2})"
)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-•]\s*|\*\s+)(.+)$")
_EXCLUSION_PREFIX_RE = re.compile(
    r"^(?:never\s+show|do\s+not\s+show|don't\s+show|do\s+not\s+include|never\s+include|"
    r"avoid\s+showing|avoid|no|without)\s+",
    re.IGNORECASE,
)


def parse_exclusions_from_style(style_text: str) -> list[str]:
    """Extract global exclusions from ``Exclusions:`` / ``Do not show:`` / ``Never show:``."""
    if not style_text:
        return []
    collected: list[str] = []
    in_section = False
    for raw_line in style_text.splitlines():
        header_match = _EXCLUSIONS_HEADER_RE.match(raw_line)
        if header_match is not None:
            in_section = True
            tail = header_match.group(1).strip()
            if tail:
                collected.extend(re.split(r"[,;]+", tail))
            continue
        if not in_section:
            continue
        stripped = raw_line.strip()
        if not stripped:
            in_section = False
            continue
        if _GENERIC_SECTION_HEADER_RE.match(raw_line):
            in_section = False
            continue
        bullet_match = _BULLET_LINE_RE.match(raw_line)
        if bullet_match is not None:
            collected.append(bullet_match.group(1))
            continue
        in_section = False
    return normalize_exclusions(collected)


def exclusion_core(item: str) -> str:
    """Strip leading imperative/negation prefixes ('never show X' -> 'X')."""
    cleaned = " ".join(item.split()).strip(" .;,")
    stripped = _EXCLUSION_PREFIX_RE.sub("", cleaned).strip(" .;,")
    return stripped or cleaned


def exclusion_to_rule(item: str) -> str:
    """Convert an exclusion phrase into an affirmative shot-director rule."""
    core = exclusion_core(item)
    return (
        f"Never show {core} in any shot; stage and describe visible elements affirmatively "
        "without it."
    )


def merge_negative_prompt(base_negative: str, exclusions: Sequence[str]) -> str:
    """Merge ``exclusions`` into ``base_negative`` without case-insensitive duplicates."""
    tokens: list[str] = []
    seen: set[str] = set()
    for part in base_negative.split(","):
        cleaned = " ".join(part.split())
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            tokens.append(cleaned)
    for item in normalize_exclusions(list(exclusions)):
        core = exclusion_core(item)
        key = core.casefold()
        if key and key not in seen:
            seen.add(key)
            tokens.append(core)
    return ", ".join(tokens)


def sync_bible_exclusions(bible: VisualBible, extra_exclusions: Sequence[str] = ()) -> VisualBible:
    """Synchronize ``bible.exclusions`` into both ``bible.rules`` and ``bible.negative_prompt``."""
    merged = normalize_exclusions([*bible.exclusions, *extra_exclusions])
    bible.exclusions = merged
    if not merged:
        return bible
    bible.negative_prompt = merge_negative_prompt(bible.negative_prompt, merged)
    existing_rules = [r.strip() for r in bible.rules if r and r.strip()]
    existing_cf = [r.casefold() for r in existing_rules]
    for item in merged:
        rule = exclusion_to_rule(item)
        rule_cf = rule.casefold()
        core_cf = exclusion_core(item).casefold()
        already_covered = any(
            r_cf == rule_cf or f"never show {core_cf}" in r_cf or f"do not show {core_cf}" in r_cf
            for r_cf in existing_cf
        )
        if not already_covered:
            existing_rules.append(rule)
            existing_cf.append(rule_cf)
    bible.rules = existing_rules
    return bible


def _apply_patina_policy(prompt: str, bible: VisualBible) -> str:
    """Suppress default patina cues when the visual bible asks for sleek/futuristic looks."""
    if _SLEEK_STYLE_RE.search(f"{bible.style} {bible.concept}"):
        prompt = prompt.replace(_SUBTLE_PATINA_CUE, "")
    return re.sub(r"\s{2,}", " ", prompt).strip()


_EXTERIOR_SET_RE = re.compile(
    r"\b(?:exterior|outdoor|outdoors|open[- ]air|alley(?:way)?|street|road|avenue|boulevard|"
    r"sidewalk|cobblestone|pavement|courtyard|plaza|square|garden|orchard|playground|park|"
    r"forest|woods|meadow|field|beach|shore(?:line)?|coast(?:line)?|pier|dock|harbor|harbour|"
    r"bridge|rooftop|terrace|balcony|desert|canyon|mountain|hillside|cliff|lake|river(?:bank)?|"
    r"highway|parking\s+lot|yard|cemetery|graveyard)\b",
    re.IGNORECASE,
)
_INTERIOR_SET_RE = re.compile(
    r"\b(?:interior|indoor|indoors|inside\s+(?:a|the)|room|lounge|parlor|parlour|hall(?:way)?|"
    r"corridor|club|speakeasy|barroom|backbar|bandstand|stage|studio|bedroom|kitchen|living\s+room|"
    r"dining\s+room|bathroom|attic|basement|cellar|library|office|classroom|theater|theatre|"
    r"auditorium|church|chapel|cathedral|warehouse|factory|subway\s+car|train\s+car|cabin|"
    r"cafe|café|diner|restaurant|tavern|ballroom|lobby|foyer)\b",
    re.IGNORECASE,
)
_INDOOR_FIXTURE_LIGHTING_RE = re.compile(
    r"\b(?:table\s+lamps?|floor\s+lamps?|desk\s+lamps?|bedside\s+lamps?|reading\s+lamps?|"
    r"pendant\s+lamps?|chandeliers?|wall\s+sconces?|ceiling\s+(?:lights?|fixtures?|lamps?)|"
    r"fluorescent\s+(?:tubes?|overheads?|strip\s+lights?)|fireplaces?|hearths?|ovens?|stoves?)\b",
    re.IGNORECASE,
)


def _is_exterior_set(set_name: str, set_description: str) -> bool:
    """True when a set is clearly an outdoor/exterior location rather than an interior room."""
    name = (set_name or "").strip()
    desc = (set_description or "").strip()
    if not name and not desc:
        return False
    # Explicit exterior cue in the set name beats incidental indoor words in prose (e.g. "outside
    # a speakeasy door in a cobblestone alley").
    if _EXTERIOR_SET_RE.search(name) and not _INTERIOR_SET_RE.search(name):
        return True
    combined = f"{name} {desc}"
    if _INTERIOR_SET_RE.search(name):
        return False
    return bool(_EXTERIOR_SET_RE.search(combined) and not _INTERIOR_SET_RE.search(combined))


def _filter_lighting_for_set(lighting: str, set_name: str, set_description: str) -> str:
    """Drop indoor-only practical fixture clauses from global lighting on exterior sets.

    Prevents global visual-bible lighting phrases like ``table lamps`` or ``chandeliers`` from
    spawning indoor furniture outdoors on rain-slicked streets, gardens, or rooftops unless the
    exterior set's own description explicitly asks for that fixture.
    """
    cleaned = (lighting or "").strip()
    if not cleaned or not _is_exterior_set(set_name, set_description):
        return cleaned
    desc_text = f"{set_name} {set_description}"
    kept_sentences: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", cleaned):
        sent = sentence.strip()
        if not sent:
            continue
        trailing_punct = sent[-1] if sent[-1] in ".!?" else ""
        body = sent[:-1] if trailing_punct else sent
        kept_clauses: list[str] = []
        for clause in re.split(r"[,;]+", body):
            part = clause.strip()
            if not part:
                continue
            match = _INDOOR_FIXTURE_LIGHTING_RE.search(part)
            if match and not re.search(
                rf"\b{re.escape(match.group(0))}\b", desc_text, re.IGNORECASE
            ):
                continue
            kept_clauses.append(part)
        if not kept_clauses:
            continue
        rebuilt = ", ".join(kept_clauses).strip()
        rebuilt = re.sub(r"^(?:and|with)\s+", "", rebuilt, flags=re.IGNORECASE).strip()
        if rebuilt:
            kept_sentences.append(f"{rebuilt}{trailing_punct}")
    return " ".join(kept_sentences).strip()


_PARTICULATE_RE = re.compile(
    r"\b(?:\w*smoke|smoky|smokey|fog|foggy|haze|hazy|mist|misty|steam|steamy|vapou?rs?)\b",
    re.IGNORECASE,
)


def filter_style_particulates(style: str, context: str) -> str:
    """Drop smoke/fog/haze/mist clauses from global style unless the local context names one.

    Global visual-bible style is appended to every plate, still, and motion prompt, so a single
    style clause such as ``atmospheric haze`` would otherwise fill every scene with smoke. The
    clauses are kept intact whenever the shot prompts or set description already call for a
    particulate (fire smoke, outdoor fog, stage haze), so intentional atmosphere is preserved.
    """
    cleaned = (style or "").strip()
    if not cleaned or _PARTICULATE_RE.search(context or ""):
        return cleaned
    kept = [
        part.strip().rstrip(".!?")
        for part in re.split(r"[,;]+|(?<=[.!?])\s+", cleaned)
        if part.strip() and not _PARTICULATE_RE.search(part)
    ]
    return ", ".join(p for p in kept if p)


_STYLE_TRANSITION_CLAUSE_RE = re.compile(
    r"\b(?:"
    r"(?:slow|soft|gentle|cross[\s-]?|lap[\s-]?|dreamy\s+)?dissolves?"
    r"|cross[\s-]?fades?"
    # Only editorial fades: "fade to black", "fade-in/out", "slow fades between scenes" -
    # never a plain verb such as "colors that fade into shadow".
    r"|fades?\s+to\s+(?:black|white)|fade[\s-]?(?:ins?|outs?)\b(?!\s+(?:of|from|into))"
    r"|(?:slow|soft|gentle|quick|long)\s+fades?|fades?\s+between"
    r"|(?:hard|quick|rapid|fast|jump|match|whip|montage)\s+cuts?"
    r")\b",
    re.IGNORECASE,
)
_STYLE_CAMERA_MOTION_CLAUSE_RE = re.compile(
    r"\b(?:"
    r"(?:slow|measured|gentle|smooth|sweeping|kinetic|floating|fluid|dynamic|steady)\s+"
    r"(?:(?:measured|smooth|slow|gentle)\s+)?camera\s+(?:moves?|movements?|motion|drifts?|glides?)"
    r"|camera\s+(?:moves?|movements?|motion)"
    r"|handheld\s+(?:camera|sway|bounce|drift|motion|movement|feel)"
    r"|(?:dolly|tracking|crane|gimbal|steadicam)\s+(?:moves?|movements?|shots?|glides?)"
    r"|whip[\s-]?pans?|snap[\s-]?zooms?"
    r")\b",
    re.IGNORECASE,
)
_STYLE_WIDE_FRAME_CLAUSE_RE = re.compile(
    r"\b(?:wide\s+(?:frames?|shots?|framing)|wide[\s-]shot\s+framing|expansive\s+wide\s+frames?)\b",
    re.IGNORECASE,
)
_STYLE_TIGHT_FRAME_CLAUSE_RE = re.compile(
    r"\b(?:tight\s+close[\s-]?ups?|intimate\s+close[\s-]?up\s+framing)\b",
    re.IGNORECASE,
)
_NON_LATIN_SCRIPT_RUN_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]+"
)
_PAREN_ANNOTATION_RE = re.compile(r"\s*\([^)]{1,80}\)")
_PLURAL_PROP_CUE_RE = re.compile(
    r"\b(?:pair\s+of|pairs\s+of|set\s+of|twin|couple\s+of|"
    r"two\s+(?:identical|matching|worn|small|large|wooden|ceramic|metal|glass|silver|gold|plain)?\s*[a-z]+|"
    r"claves|earrings|boots|shoes|gloves|mugs|keys|dice|drumsticks|sticks|headphones|glasses|spectacles)\b",
    re.IGNORECASE,
)
_TIGHT_ANGLE_CONFLICT_WORD_RE = re.compile(
    # "wide-angle" names a lens, not a framing scale: keep it ("low wide-angle" must not
    # become "low -angle"). Drop a degree adverb with the word so no "slightly" dangles.
    r"\b(?:(?:slightly|very|extra|ultra|super|fairly|quite)\s+)?"
    r"(?:wide(?![\s-]*angle)|establishing|panoramic|full[\s-]+body)\b",
    re.IGNORECASE,
)


def _prompt_character_label(character: Character, fallback: str = "performer") -> str:
    """Clean character display name for visual prompts (drops parenthetical notes & mixed CJK)."""
    raw = (character.name or "").strip()
    if not raw:
        return fallback
    cleaned = _PAREN_ANNOTATION_RE.sub("", raw).strip()
    # Drop trailing role glosses after a comma (e.g. "Alex Park, lead guitarist" -> "Alex Park").
    if "," in cleaned:
        head = cleaned.split(",", 1)[0].strip()
        if head:
            cleaned = head
    # When Latin text is present alongside CJK/Hangul/Kana, drop the non-Latin script run so
    # image/video text encoders do not hallucinate floating script glyphs on screen.
    if re.search(r"[A-Za-z]", cleaned) and _NON_LATIN_SCRIPT_RUN_RE.search(cleaned):
        cleaned = _NON_LATIN_SCRIPT_RUN_RE.sub("", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;:-/()")
    return cleaned or raw or fallback


def _humanize_prop_label(raw_label: str, bible_props: Sequence[object] = ()) -> str:
    """Resolve snake_case prop IDs to human display names from ``bible_props``."""
    cleaned = (raw_label or "").strip()
    if not cleaned:
        return ""
    low = cleaned.casefold()
    for prop in bible_props:
        pid = (getattr(prop, "id", None) or "").strip()
        pname = (getattr(prop, "name", None) or "").strip()
        if pid and pid.casefold() == low and pname:
            return pname
        if pname and pname.casefold() == low:
            return pname
    if "_" in cleaned and " " not in cleaned:
        return cleaned.replace("_", " ").strip()
    return cleaned


def _is_plural_or_paired_prop(name: str, description: str = "") -> bool:
    """True when a hero prop inherently represents a pair or set rather than a single object."""
    return bool(_PLURAL_PROP_CUE_RE.search(f"{name} {description[:120]}"))


def _sanitize_camera_angle_for_framing(angle_text: str, framing: Framing) -> str:
    """Strip conflicting wide/establishing tokens from ``camera_angle`` on tight shots."""
    cleaned = (angle_text or "").strip()
    if not cleaned or framing not in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
        return cleaned
    if not _TIGHT_ANGLE_CONFLICT_WORD_RE.search(cleaned):
        return cleaned
    stripped = _TIGHT_ANGLE_CONFLICT_WORD_RE.sub("", cleaned)
    stripped = re.sub(r"\s*,\s*,+", ", ", stripped)
    stripped = re.sub(r"\s{2,}", " ", stripped).strip(" ,;:-")
    return stripped


def _filter_style_for_shot(
    style: str,
    *,
    framing: Framing | None = None,
    strip_transitions: bool = False,
    strip_camera_motion: bool = False,
) -> str:
    """Remove global style clauses that contradict a specific shot's framing, lock, or take mode."""
    cleaned = (style or "").strip()
    if not cleaned or not (framing is not None or strip_transitions or strip_camera_motion):
        return cleaned
    kept: list[str] = []
    for part in re.split(r"[,;]+|(?<=[.!?])\s+", cleaned):
        clause = part.strip().rstrip(".!?")
        if not clause:
            continue
        if strip_transitions and _STYLE_TRANSITION_CLAUSE_RE.search(clause):
            continue
        if strip_camera_motion and _STYLE_CAMERA_MOTION_CLAUSE_RE.search(clause):
            continue
        if framing in (
            Framing.CLOSE_UP,
            Framing.MEDIUM_CLOSE,
        ) and _STYLE_WIDE_FRAME_CLAUSE_RE.search(clause):
            continue
        if framing is Framing.WIDE and _STYLE_TIGHT_FRAME_CLAUSE_RE.search(clause):
            continue
        kept.append(clause)
    return ", ".join(kept)


def _scoped_style(
    manifest: Manifest,
    shots: Sequence[Shot],
    *,
    framing: Framing | None = None,
    strip_transitions: bool = False,
    strip_camera_motion: bool = False,
) -> str:
    """Global style scoped to the given shots' prompts, set descriptions, and shot constraints."""
    bible = manifest.visual_bible
    texts: list[str] = []
    for shot in shots:
        scene = bible.find_set(shot.setting)
        texts += [
            shot.still_prompt,
            shot.still.prompt_override or "",
            shot.motion_prompt,
            shot.video.prompt_override or "",
            scene.description if scene is not None else "",
        ]
    scoped = filter_style_particulates(bible.style, " ".join(t for t in texts if t))
    return _filter_style_for_shot(
        scoped,
        framing=framing,
        strip_transitions=strip_transitions,
        strip_camera_motion=strip_camera_motion,
    )


def _format_plate_prompt(manifest: Manifest, set_name: str, template: str, **extra: str) -> str:
    bible = manifest.visual_bible
    scene = bible.find_set(set_name)
    target_name = scene.name if scene else set_name
    description = scene.description if scene else set_name
    if scene and scene.set_dressing:
        desc_lower = description.casefold()
        missing_dressing = [
            item
            for item in scene.set_dressing
            if item.strip() and item.casefold() not in desc_lower
        ]
        if missing_dressing:
            dressing_clause = f"Persistent set dressing in place: {', '.join(missing_dressing)}."
            description = f"{_sentence(description)} {dressing_clause}".strip()
    filtered_lighting = _filter_lighting_for_set(bible.lighting, target_name, description)
    plate_style = filter_style_particulates(bible.style, description)
    formatted = template.format(
        target_name=target_name,
        description=description,
        style=_style_line(plate_style, bible.palette, filtered_lighting),
        **extra,
    )
    return _apply_patina_policy(formatted, bible)


def plate_prompt(manifest: Manifest, set_name: str) -> str:
    return _format_plate_prompt(manifest, set_name, PLATE_TEMPLATE)


def plate_style_prompt(manifest: Manifest, set_name: str) -> str:
    return _format_plate_prompt(manifest, set_name, PLATE_STYLE_TEMPLATE)


def plate_embed_prompt(manifest: Manifest, set_name: str, source_name: str) -> str:
    return _format_plate_prompt(manifest, set_name, PLATE_EMBED_TEMPLATE, source_name=source_name)


def plate_edit_prompt(manifest: Manifest, set_name: str, source_name: str) -> str:
    bible = manifest.visual_bible
    source_scene = bible.find_set(source_name)
    target_scene = bible.find_set(set_name)
    preserve_note = ""
    if source_scene and source_scene.set_dressing:
        target_corpus = " ".join(
            [
                target_scene.description if target_scene else "",
                *(target_scene.set_dressing if target_scene else ()),
            ]
        ).casefold()
        carry_over = [
            item.strip()
            for item in source_scene.set_dressing
            if item.strip() and item.strip().casefold() not in target_corpus
        ]
        if carry_over:
            preserve_note = (
                f" Preserve persistent details from {source_name} unless explicitly altered "
                f"below: {', '.join(carry_over)}."
            )
    return _format_plate_prompt(
        manifest,
        set_name,
        PLATE_EDIT_TEMPLATE,
        source_name=source_name,
        preserve_note=preserve_note,
    )


def plate_inplace_edit_prompt(
    manifest: Manifest,
    set_name: str,
    instruction: str,
    *,
    angle: str | None = None,
) -> str:
    """Build an in-place edit prompt preserving the locked plate except for ``instruction``."""
    cleaned_instruction = sanitize_prompt_text(instruction, max_chars=800).strip().rstrip(".")
    angle_note = f", {angle} angle" if angle else ""
    return _format_plate_prompt(
        manifest,
        set_name,
        PLATE_INPLACE_EDIT_TEMPLATE,
        instruction=cleaned_instruction,
        angle_note=angle_note,
    )


def plate_turnaround_prompt(manifest: Manifest, set_name: str) -> str:
    return _format_plate_prompt(
        manifest,
        set_name,
        PLATE_TURNAROUND_TEMPLATE,
        layout=PANEL_LAYOUT["grid"],
    )


_PLATE_CANDIDATE_VARIATIONS: tuple[str, ...] = (
    (
        "Alternate art-direction take: frame from an off-axis architectural angle with stronger "
        "directional key-and-rim lighting contrast, deeper foreground-to-background perspective, "
        "and a contrasting atmospheric accent within the scene's palette, keeping the space "
        "completely empty."
    ),
    (
        "Alternate art-direction take: compose from a slightly elevated wide vantage with softer "
        "diffused ambient light, heightened surface and material texture detail, and a distinct "
        "warm-to-cool tonal balance within the world's mood, keeping the space completely empty."
    ),
    (
        "Alternate art-direction take: frame a bold low-angle spatial sweep emphasizing vertical "
        "scale, dramatic practical light pools, and richer atmospheric depth, keeping the space "
        "completely empty."
    ),
)

_LOCKED_LAYOUT_PLATE_VARIATIONS: tuple[str, ...] = (
    (
        "Alternate atmospheric lighting take: keep the exact camera perspective and room "
        "architecture locked to the reference (preserving persistent surface details) while "
        "heightening directional key-and-rim contrast and deeper practical light pools, keeping "
        "the space completely empty."
    ),
    (
        "Alternate atmospheric lighting take: keep the exact camera perspective and room "
        "architecture locked to the reference (preserving persistent surface details) while "
        "shifting to softer diffused ambient light and heightened surface texture clarity, "
        "keeping the space completely empty."
    ),
    (
        "Alternate atmospheric lighting take: keep the exact camera perspective and room "
        "architecture locked to the reference (preserving persistent surface details) while "
        "enriching atmospheric depth and subtle warm-to-cool tonal contrast within the scene's "
        "palette, keeping the space completely empty."
    ),
)

_REFERENCE_MATCHED_SPOT_VARIATIONS: tuple[str, ...] = (
    # A spot plate edited from a wide plate must keep that wide's lighting and grade so the
    # pair cuts together; only the chosen corner and lens feel of the close-up vary.
    (
        "Alternate spot framing take: pick a different hero corner of the same room as the "
        "background, keeping the reference's architecture, practical light sources, and color "
        "grade exactly matched, keeping the space completely empty."
    ),
    (
        "Alternate spot framing take: frame a tighter background area with shallower optical "
        "falloff, keeping the reference's architecture, practical light sources, and color "
        "grade exactly matched, keeping the space completely empty."
    ),
    (
        "Alternate spot framing take: frame a slightly wider background area with more "
        "surface texture detail, keeping the reference's architecture, practical light "
        "sources, and color grade exactly matched, keeping the space completely empty."
    ),
)

_BASE_CHARACTER_CANDIDATE_VARIATIONS: tuple[str, ...] = (
    (
        "Alternate casting and styling take: explore a distinctly different facial bone structure "
        "and expression poise, a different hairstyle cut or drape, and a subtle variation in "
        "fabric weave and tailoring fit that stays faithful to the exact described garments and "
        "turnaround layout without adding extra layers or headwear."
    ),
    (
        "Alternate casting and styling take: explore a fresh facial archetype and presence, "
        "alternative hair texture or styling, and a sharper tailored variation in cut and fabric "
        "finish that stays faithful to the exact described outfit without adding unrequested "
        "garments or accessories."
    ),
    (
        "Alternate casting and styling take: explore a bolder editorial casting look with "
        "distinct facial proportions, fresh hair styling, and a subtly textured variation of the "
        "exact described wardrobe pieces and footwear while keeping the same turnaround layout."
    ),
)

_LOCKED_IDENTITY_CANDIDATE_VARIATIONS: tuple[str, ...] = (
    (
        "Alternate wardrobe styling take: keep the exact same face and identity locked from the "
        "reference while varying fabric weave, drape, and tailoring fit without adding or removing "
        "garments, collars, or accessories."
    ),
    (
        "Alternate wardrobe styling take: keep the exact same face and identity locked from the "
        "reference while exploring a cleaner tailored fit and subtle fabric texture finish that "
        "preserves every described garment and collar state exactly."
    ),
    (
        "Alternate wardrobe styling take: keep the exact same face and identity locked from the "
        "reference while exploring a more relaxed natural drape and tactile fabric patina without "
        "adding extra layers or accessories."
    ),
)


_HEADLESS_SHEET_CANDIDATE_VARIATIONS: tuple[str, ...] = (
    # Neck-down sheets crop the head, so a take must never ask for a face or hair change.
    (
        "Alternate wardrobe styling take: vary fabric weave, drape, and tailoring fit without "
        "adding or removing garments while keeping every panel cropped neck-down with no head "
        "visible."
    ),
    (
        "Alternate wardrobe styling take: explore a cleaner tailored fit and subtle fabric "
        "texture finish while keeping every panel cropped neck-down with no head visible."
    ),
    (
        "Alternate wardrobe styling take: explore a more relaxed natural drape and tactile fabric "
        "patina without adding extra layers while keeping every panel cropped neck-down with no "
        "head visible."
    ),
)

_LOCKED_DETAILS_GUARD = "Never alter any locked detail stated above."


def _build_candidate_prompt_variants(
    base_prompt: str, count: int, variations: Sequence[str], *, guard: str = ""
) -> list[str]:
    """Return ``count`` prompts: canonical ``base_prompt`` first, then distinct creative takes."""
    if count < 1:
        return []
    result = [base_prompt]
    if count == 1 or not variations:
        return result * count
    prefix = _sentence(base_prompt)
    for idx in range(1, count):
        directive = variations[(idx - 1) % len(variations)]
        if guard:
            directive = f"{directive} {guard}"
        result.append(f"{prefix} {directive}" if prefix else directive)
    return result


def plate_candidate_prompts(
    base_prompt: str,
    count: int,
    *,
    preserve_layout: bool = False,
    match_reference: bool = False,
) -> list[str]:
    """Return ``count`` set-plate prompts with distinct art-direction takes after Candidate 1.

    ``preserve_layout`` locks camera and architecture to a reference plate (derived sets);
    ``match_reference`` keeps a reference plate's lighting and grade while only the framing
    varies (a spot plate edited from its wide plate, which must cut together with it).
    """
    if match_reference:
        variations = _REFERENCE_MATCHED_SPOT_VARIATIONS
    elif preserve_layout:
        variations = _LOCKED_LAYOUT_PLATE_VARIATIONS
    else:
        variations = _PLATE_CANDIDATE_VARIATIONS
    return _build_candidate_prompt_variants(base_prompt, count, variations)


def reference_candidate_prompts(
    base_prompt: str,
    count: int,
    *,
    preserve_identity: bool = False,
    headless: bool = False,
    has_locked_details: bool = False,
) -> list[str]:
    """Return ``count`` character-sheet prompts with distinct casting/styling takes after #1.

    ``headless`` (a neck-down sheet layout) restricts takes to wardrobe styling, and
    ``has_locked_details`` appends a guard so no take overrides the character's pinned details.
    """
    if headless:
        variations = _HEADLESS_SHEET_CANDIDATE_VARIATIONS
    elif preserve_identity:
        variations = _LOCKED_IDENTITY_CANDIDATE_VARIATIONS
    else:
        variations = _BASE_CHARACTER_CANDIDATE_VARIATIONS
    guard = _LOCKED_DETAILS_GUARD if has_locked_details else ""
    return _build_candidate_prompt_variants(base_prompt, count, variations, guard=guard)


def prop_prompt(manifest: Manifest, prop_query: str) -> str:
    bible = manifest.visual_bible
    prop = bible.find_prop(prop_query)
    description = (
        prop.description if prop and prop.description else (prop.name if prop else prop_query)
    )
    formatted = PROP_TEMPLATE.format(
        description=description,
        style=_style_line(
            filter_style_particulates(bible.style, description), bible.palette, bible.lighting
        ),
    )
    return _apply_patina_policy(formatted, bible)


def join_names(names: Sequence[str]) -> str:
    """Format 1, 2, or 3+ display names cleanly ('A', 'A and B', 'A, B, and C')."""
    items = [n for n in names if n]
    if len(items) <= 2:
        return " and ".join(items)
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _sentence(text: str) -> str:
    """``text`` ended with a full stop, unless it already ends a sentence."""
    text = text.strip()
    return text if not text or text[-1] in ".!?" else f"{text}."


def _with_pinned(character: Character, text: str, *, framing: Framing | None = None) -> str:
    """``text`` followed by the character's pinned details, as one more sentence."""
    text, pinned = text.strip(), character.pinned()
    if pinned and framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
        pinned = scrub_lower_body_wardrobe(
            pinned, include_waist=(framing is Framing.CLOSE_UP), allow_empty=True
        )
    if not pinned:
        return text
    return f"{_sentence(text)} Always: {_sentence(pinned)}".strip()


def _first_sentences_summary(
    text: str,
    *,
    max_sentences: int = 1,
    max_chars: int = 130,
) -> str:
    """Condense multi-paragraph prose to 1-2 short sentences on a clean boundary."""
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    picked: list[str] = []
    used = 0
    for sent in sentences[:max_sentences]:
        added = len(sent) + (1 if picked else 0)
        if picked and used + added > max_chars:
            break
        picked.append(sent)
        used += added
    joined = " ".join(picked) if picked else cleaned
    if len(joined) <= max_chars:
        return _sentence(joined)
    return _trim_sentence_to_budget(joined, max_chars)


def _character_has_still_ref(
    char_idx: int,
    *,
    plate_attached: bool,
    bound_references: Sequence[str] | None,
) -> bool:
    """True when character at ``char_idx`` has a visual reference sheet/panel attached."""
    if bound_references is None:
        return plate_attached and char_idx == 0
    if char_idx == 0:
        lead_refs = (
            "reference_image",
            "reference_face",
            "reference_profile",
            "reference_three_quarter",
        )
        return any(r in lead_refs for r in bound_references)
    slot = char_idx + 1
    return any(
        r in (f"reference_image_{slot}", f"reference_image_{slot}_face") for r in bound_references
    )


def _compact_identity_anchor(
    character: Character,
    state_id: str | None,
    *,
    framing: Framing | None = None,
    pin_details: bool = True,
    fallback_wardrobe: bool = False,
    hide_facial: bool = False,
    hide_head_and_face: bool = False,
    preserve_accessories: bool = True,
) -> str:
    """Short 1-2 sentence identity anchor + active wardrobe state when visual refs are attached."""
    if not character.appearance.strip():
        return ""
    resolved = state_id
    if resolved and character.state(resolved) is None and character.wardrobe:
        resolved = character.wardrobe[0].id
    include_waist = framing is Framing.CLOSE_UP and not hide_head_and_face
    appearance = character.appearance.strip()
    if hide_head_and_face:
        appearance = scrub_head_and_facial_details(appearance, allow_empty=True)
    elif hide_facial:
        appearance = scrub_frontal_facial_details(
            appearance, preserve_accessories=preserve_accessories
        )
    short_app = (
        _first_sentences_summary(appearance, max_sentences=2, max_chars=160) if appearance else ""
    )
    parts: list[str] = [short_app] if short_app else []
    state = character.state(resolved) if resolved else None
    if state is not None and state.description.strip():
        wear = state.description.strip()
        if framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
            wear = scrub_lower_body_wardrobe(
                wear, include_waist=include_waist, allow_empty=hide_head_and_face
            )
        if wear and hide_head_and_face:
            wear = scrub_head_and_facial_details(wear, allow_empty=True)
        elif wear and hide_facial:
            wear = scrub_frontal_facial_details(wear, preserve_accessories=preserve_accessories)
        short_wear = (
            _sentence(wear)
            if fallback_wardrobe
            else _first_sentences_summary(wear, max_sentences=2, max_chars=220)
        )
        if short_wear:
            parts.append(f"Wearing: {short_wear}")
    if pin_details:
        pinned = character.pinned()
        if pinned and framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
            pinned = scrub_lower_body_wardrobe(
                pinned, include_waist=include_waist, allow_empty=True
            )
        if pinned and hide_head_and_face:
            pinned = scrub_head_and_facial_details(pinned, allow_empty=True)
        elif pinned and hide_facial:
            pinned = scrub_frontal_facial_details(pinned, preserve_accessories=preserve_accessories)
        pinned = pinned.strip()
        if pinned:
            full_pin = _sentence(pinned)
            joined_so_far = " ".join(parts).casefold()
            if full_pin and full_pin.rstrip(".").casefold() not in joined_so_far:
                parts.append(f"Always: {full_pin}")
    return " ".join(parts).strip()


def _look(
    character: Character,
    state_id: str | None,
    *,
    framing: Framing | None = None,
    pin_details: bool = True,
    hide_head_and_face: bool = False,
) -> str:
    """Appearance and costume, plus the details pinned for every still of this character.

    The reference images carry identity, but a second character in a two-shot gets fewer of them
    and drifts (hair, sleeves, hair color). Writing the pinned details into the prompt holds them.
    Empty for a character with no appearance, so callers skip them (pinned details need a look
    to attach to, and a reference sheet is only made for a character with an appearance).
    If a non-empty ``state_id`` no longer matches any wardrobe state (e.g. after editing a
    manifest), fall back to the first wardrobe state so the character never loses their outfit.
    """
    if not character.appearance.strip():
        return ""
    resolved = state_id
    if resolved and character.state(resolved) is None and character.wardrobe:
        resolved = character.wardrobe[0].id
    include_waist = framing is Framing.CLOSE_UP and not hide_head_and_face
    if hide_head_and_face:
        app_part = scrub_head_and_facial_details(character.appearance.strip(), allow_empty=True)
        parts: list[str] = [_sentence(app_part)] if app_part else []
        state = character.state(resolved) if resolved else None
        if state is not None and state.description.strip():
            wear = state.description.strip()
            if framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
                wear = scrub_lower_body_wardrobe(wear, include_waist=False, allow_empty=True)
            if wear:
                wear = scrub_head_and_facial_details(wear, allow_empty=True)
            if wear:
                parts.append(f"Wearing: {_sentence(wear)}")
        if pin_details:
            pinned = character.pinned()
            if pinned and framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
                pinned = scrub_lower_body_wardrobe(pinned, include_waist=False, allow_empty=True)
            if pinned:
                pinned = scrub_head_and_facial_details(pinned, allow_empty=True)
            if pinned:
                parts.append(f"Always: {_sentence(pinned)}")
        return " ".join(parts).strip()
    described = character.describe(resolved)
    if framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE) and " Wearing: " in described:
        app_part, wear_part = described.split(" Wearing: ", 1)
        trimmed_wear = scrub_lower_body_wardrobe(wear_part, include_waist=include_waist)
        described = f"{app_part} Wearing: {trimmed_wear}".strip()
    if not pin_details:
        return described
    return _with_pinned(character, described, framing=framing)


_PALETTE_MODE_CUES: dict[PaletteMode, str] = {
    PaletteMode.GRAY: (
        "Color mood: desaturated monochrome silver-gray tones with crisp shadow contrast."
    ),
    PaletteMode.BLUE: "Color mood: cool slate-blue and deep indigo nocturnal tones.",
    PaletteMode.WARM: "Color mood: rich golden amber and warm tungsten color tones.",
    PaletteMode.MEMORY: ("Color mood: nostalgic faded pastel and softly muted sunlit film tones."),
}


def merged_learned_rules(
    manifest: Manifest | VisualBible,
    extra_rules: Sequence[str] | None = None,
) -> list[str]:
    """Merge ``visual_bible.learned_rules`` with optional ephemeral ``extra_rules``.

    Sanitizes control characters and whitespace, preserves order, and deduplicates
    case-insensitively without mutating the manifest.
    """
    bible = manifest.visual_bible if isinstance(manifest, Manifest) else manifest
    merged: list[str] = []
    seen: set[str] = set()
    for raw in (*bible.learned_rules, *(extra_rules or ())):
        if not raw:
            continue
        norm = sanitize_prompt_text(raw)
        if not norm:
            continue
        key = norm.casefold()
        if key not in seen:
            seen.add(key)
            merged.append(norm)
    return merged


def _world_physics_rules(bible: VisualBible) -> list[str]:
    """Extract explicit non-standard scale/world-physics rules from ``bible.rules``."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in bible.rules:
        if not raw or not _WORLD_PHYSICS_RULE_RE.search(raw):
            continue
        if _EXCLUSION_RULE_PREFIX_RE.match(raw):
            continue
        norm = sanitize_prompt_text(raw)
        if not norm:
            continue
        key = norm.casefold()
        if key not in seen:
            seen.add(key)
            out.append(norm)
    return out


_PERFORMER_LEARNED_RULE_RE = re.compile(
    r"\b(?:"
    r"perform(?:er|ers|ing)|sing(?:er|ers|ing)|"
    r"vocal(?:ist|ists|\s+(?:delivery|phrases?|performance))|"
    r"danc(?:er|ers|ing|e\s+breaks?)|choreograph\w*|soloist|musicians?|drummers?|guitarists?|"
    r"pianists?|bassists?|violinists?|horn\s+players?|rappers?|emcees?|djs?|"
    r"cast\s+members?|characters?|protagonists?|extras|crowds?|audiences?|"
    r"group\s+formations?|synchronized\s+(?:formations?|group|movements?|dancing)|"
    r"lip[\s-]*sync(?:ing)?|mouth(?:s|\s+movement)?|eye\s+contact|facial\s+\w+|"
    r"(?:upper|full|lower)[\s-]*body\s+(?:posture|rhythm|movement|motion)|"
    r"posture|gestures?|stage\s+presence|wardrobe|costumes?|"
    r"(?:expressive|rhythmic|vocal|stage|lyric|energetic|emotional|passionate|dynamic)\s+"
    r"(?:[a-z]+(?:-[a-z]+)?\s+)?delivery"
    r")\b",
    re.IGNORECASE,
)
_TIGHT_CLOSEUP_CUE_RE = re.compile(
    r"\b(?:close[\s_-]*up|macro|tight\s+portrait|tight\s+close[\s_-]*up|"
    r"head[\s-]+and[\s-]+shoulders|chest[\s-]+up|medium[\s_-]*close|"
    r"bust\s+shot|tightly[\s-]+(?:framed|cropped)|"
    r"(?:close|tight)[\s-]+(?:view|framing|shot|frame|crop))\b",
    re.IGNORECASE,
)
_FRAMING_NEGATION_WORDS = frozenset({"not", "no", "never", "without", "avoid", "instead", "rather"})
_PURE_CLOSEUP_CUE_RE = re.compile(
    r"\b(?:"
    r"(?:extreme\s+|tight\s+)?close[\s_-]*up|"
    r"macro|tight\s+portrait|tightly[\s-]+(?:framed|cropped)|"
    r"(?:close|tight)[\s-]+(?:view|framing|shot|frame|crop)|"
    r"head[\s-]+and[\s-]+shoulders|"
    r"head[\s-]+to[\s-]+collarbone|"
    r"head\s+to\s+(?:the|his|her|their)\s+collarbone"
    r")\b",
    re.IGNORECASE,
)
_MEDIUM_CLOSE_CUE_RE = re.compile(
    r"\b(?:"
    r"medium[\s_-]*close(?:[\s_-]*up)?|"
    r"chest[\s-]+up|from\s+the\s+(?:mid[\s-]+)?chest\s+up|"
    r"bust\s+shot"
    r")\b",
    re.IGNORECASE,
)
_MEDIUM_ONLY_CUE_RE = re.compile(
    r"\b(?:"
    r"medium\s+(?:shot|view|framing|frame|portrait|two[\s-]*shot)|"
    r"mid[\s-]+shot|half[\s-]+body|"
    r"waist[\s-]+up|from\s+the\s+waist\s+up"
    r")\b",
    re.IGNORECASE,
)
_TEXT_LOGO_EXCLUSION_RE = re.compile(
    r"\b(?:text|letters?|lettering|words?|writing|handwriting|cursive|typography|"
    r"logos?|emblems?)\b",
    re.IGNORECASE,
)
_TEXT_LOGO_RULE_BAN_RE = re.compile(
    r"\b(?:no|never|without|forbid\w*|avoid)\b[^.;\n]{0,40}"
    r"\b(?:readable\s+)?(?:text|letters?|lettering|words?|writing|handwriting|cursive|"
    r"typography|logos?|emblems?)\b",
    re.IGNORECASE,
)
_QUOTED_DIEGETIC_TEXT_RE = re.compile(
    r"\b(?:reading|reads|saying|says|labeled|labelled|inscribed|marked|titled|"
    r"spelled|spelling|lettering|text)\s+[\"'][^\"']{1,40}[\"']",
    re.IGNORECASE,
)
_PAPER_SURFACE_RE = re.compile(
    r"\b(?:"
    r"open\s+(?:[a-z]+(?:-[a-z]+)?\s+){0,2}"
    r"(?:book|notebook|journal|diary|ledger|sketchbook|notepad|binder|folder|album|"
    r"sheet\s+music|manuscript|magazine|newspaper)|"
    r"notebook|journal|diary|ledger|legal\s+pad|notepad|sketchbook|manuscript|"
    r"parchment|stationery|clipboard|envelope|postcard|receipt|blueprint|"
    r"menu|flyer|pamphlet|brochure|leaflet|sheet\s+music|loose[\s-]+leaf|"
    r"(?:folded|sealed|open|handwritten|paper|love|crumpled|stained|aged|torn|unread)\s+letters?|"
    r"pages?|sheets?\s+of\s+paper|paper\s+sheets?|"
    r"(?:lined|blank|crumpled|torn|stacked|scattered)\s+papers?"
    r")\b",
    re.IGNORECASE,
)
_SIGNAGE_SURFACE_RE = re.compile(
    r"\b(?:"
    r"neon\s+(?:signs?|tubes?|signage|glow\s+signs?|storefronts?)|"
    r"(?:storefront|shopfront)\s+(?:signs?|windows?|awnings?|facades?|glass)|"
    r"(?:shop|street|road|exit|diner|hotel|motel|theater|cinema|bar|cafe)\s+signs?|"
    r"marquees?|billboards?|signboards?|signage|posters?|banners?|placards?|"
    r"chalkboards?|blackboards?|whiteboards?|bulletin\s+boards?|notice\s+boards?|"
    r"arcade\s+(?:cabinets?|machines?|screens?|marquees?)|"
    r"vending\s+machines?|jukeboxes?|"
    r"(?:crt|television|tv|computer|display)\s+screens?|"
    r"(?:computer|video|crt|studio|security|status)\s+monitors?|scoreboards?"
    r")\b",
    re.IGNORECASE,
)


def forbids_text_or_logo(exclusions: Sequence[str], rules: Sequence[str]) -> bool:
    """True when project exclusions or rules explicitly ban text, letters, writing, or logos."""
    return any(_TEXT_LOGO_EXCLUSION_RE.search(item) for item in exclusions) or any(
        _TEXT_LOGO_RULE_BAN_RE.search(rule) for rule in rules
    )


def has_quoted_diegetic_text(text: str) -> bool:
    """True when ``text`` explicitly requests a quoted in-scene inscription or sign."""
    return bool(text and _QUOTED_DIEGETIC_TEXT_RE.search(text))


def _has_unnegated_match(
    pattern: re.Pattern[str],
    text: str,
    *,
    reject_preceding_word: str | None = None,
) -> bool:
    if not text:
        return False
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 32) : match.start()]
        clause = re.split(r"[.!?;:\n]", prefix)[-1]
        preceding_words = re.findall(r"[a-z]+", clause.lower())
        if (
            reject_preceding_word is not None
            and preceding_words
            and preceding_words[-1] == reject_preceding_word
        ):
            continue
        if any(word in _FRAMING_NEGATION_WORDS for word in preceding_words[-3:]):
            continue
        return True
    return False


def _has_tight_closeup_cue(text: str) -> bool:
    """True when ``text`` explicitly calls for close-up, macro, or tight portrait framing."""
    return bool(_TIGHT_CLOSEUP_CUE_RE.search(text))


def _reconcile_non_wide_framing(framing: Framing, text: str) -> Framing | None:
    """Reconcile ``CLOSE_UP`` / ``MEDIUM`` framing from explicit non-wide cues in ``text``."""
    if not text:
        return None
    has_pure_closeup = _has_unnegated_match(
        _PURE_CLOSEUP_CUE_RE, text, reject_preceding_word="medium"
    )
    has_medium_close = _has_unnegated_match(_MEDIUM_CLOSE_CUE_RE, text)
    has_medium_only = _has_unnegated_match(_MEDIUM_ONLY_CUE_RE, text)
    if framing is Framing.CLOSE_UP:
        if has_pure_closeup:
            return Framing.CLOSE_UP
        if has_medium_close:
            return Framing.MEDIUM_CLOSE
        if has_medium_only:
            return Framing.MEDIUM
    elif framing is Framing.MEDIUM:
        if has_medium_only:
            return Framing.MEDIUM
        if has_pure_closeup or has_medium_close:
            return Framing.MEDIUM_CLOSE
    return None


def infer_opening_framing(text: str) -> Framing | None:
    """Infer explicit framing from the opening clause of ``text``, guarding against false positives.

    Distinguishes true camera framing cues (``Wide shot``, ``Extreme wide``, ``Establishing shot``,
    ``Medium shot``, ``Medium close-up``, ``Close-up``, ``Extreme close-up``, ``Insert shot``)
    from facial/wardrobe phrases like ``wide eyes``, ``wide smile``, ``wide-brimmed``, or verb
    uses of ``insert``.
    """
    if not text or not text.strip():
        return None
    first_sent = re.split(r"[.!?\n]", text.strip(), maxsplit=1)[0].strip()
    if not first_sent:
        return None

    candidates: list[tuple[int, int, Framing]] = []

    def _record_first(
        pattern: re.Pattern[str],
        framing: Framing,
        priority: int,
        *,
        reject_prev: str | None = None,
    ) -> None:
        for match in pattern.finditer(first_sent):
            prefix = first_sent[max(0, match.start() - 32) : match.start()]
            clause = re.split(r"[.!?;:\n]", prefix)[-1]
            preceding_words = re.findall(r"[a-z]+", clause.lower())
            if reject_prev is not None and preceding_words and preceding_words[-1] == reject_prev:
                continue
            if any(word in _FRAMING_NEGATION_WORDS for word in preceding_words[-3:]):
                continue
            candidates.append((match.start(), priority, framing))
            break

    # Wide / establishing cues are anchored to the opening framing clause.
    _record_first(_EXPLICIT_WIDE_FRAMING_RE, Framing.WIDE, 0)
    _record_first(_OVERHEAD_WIDE_RE, Framing.WIDE, 0)
    _record_first(_OPENING_FULL_BODY_WIDE_RE, Framing.WIDE, 0)

    _record_first(_OPENING_MEDIUM_CLOSE_RE, Framing.MEDIUM_CLOSE, 0)
    _record_first(_OPENING_CLOSE_UP_RE, Framing.CLOSE_UP, 1, reject_prev="medium")
    _record_first(_OPENING_MEDIUM_RE, Framing.MEDIUM, 2)

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    earliest_pos, _, chosen = candidates[0]
    # Guard against incidental framing words buried late inside background/prop clauses when
    # the sentence did not open with a framing descriptor.
    if earliest_pos > 96:
        return None
    return chosen


def effective_shot_framing(
    shot: Shot,
    primary_text: str,
    *,
    secondary_text: str = "",
    non_portrait_performance: bool = False,
) -> Framing:
    """Reconcile ``shot.framing`` when explicit framing prose contradicts planned metadata."""
    if shot.framing is Framing.WIDE:
        return Framing.WIDE
    opening = infer_opening_framing(primary_text)
    if non_portrait_performance:
        return shot.framing
    if not _has_tight_closeup_cue(primary_text):
        if is_wide_framing_prompt(primary_text) or is_distant_subject_prompt(primary_text):
            return Framing.WIDE
        if (
            secondary_text
            and not _has_tight_closeup_cue(secondary_text)
            and (
                is_wide_framing_prompt(secondary_text) or is_distant_subject_prompt(secondary_text)
            )
        ):
            return Framing.WIDE
    if opening is Framing.CLOSE_UP and shot.framing is Framing.MEDIUM_CLOSE:
        return Framing.CLOSE_UP
    reconciled = _reconcile_non_wide_framing(shot.framing, primary_text)
    if reconciled is not None:
        return reconciled
    if secondary_text:
        fallback = _reconcile_non_wide_framing(shot.framing, secondary_text)
        if fallback is not None:
            return fallback
    return shot.framing


_PLANNING_ONLY_LEARNED_RULE_RE = re.compile(
    r"(?:"
    r"\btranslate\s+(?:lyric|lyrics|foreign|song)\b"
    r"|\bfrom\s+all\s+languages\b"
    r"|\binto\s+(?:concrete\s+)?english\s+(?:visual\s+)?descriptions?\b"
    r"|\b(?:decisive\s+)?(?:kinetic\s+)?cut\s+rhythm\b"
    r"|\bcutaway\s+rhythm\b"
    r"|\bvisual\s+transitions?\s+aligned\b"
    r"|\bbeat[\s-]+by[\s-]+beat\b[^.;\n]{0,30}\bcuts?\b"
    r")",
    re.IGNORECASE,
)


def is_planning_only_learned_rule(rule: str) -> bool:
    """True for planner/editorial meta-rules that should not be injected into diffusion prompts."""
    return bool(_PLANNING_ONLY_LEARNED_RULE_RE.search(rule))


def _bible_constraint_clauses(
    bible: VisualBible,
    *,
    extra_learned_rules: Sequence[str] | None = None,
    include_performer_notes: bool = True,
) -> list[str]:
    """Build sanitized clauses from world-physics rules, learned_rules, and camera/lighting bans.

    Deliberately excludes ``palette_hex`` so raw ``#RRGGBB`` codes never enter diffusion prompts.
    When ``include_performer_notes`` is False (uninhabited b-roll), performer/dance/crowd rules
    are omitted so empty cutaways do not hallucinate unrequested people. Planning-only editorial
    or lyric-translation meta-rules are also kept out of per-shot diffusion prompts.
    """
    clauses: list[str] = []
    world_rules = _world_physics_rules(bible)
    if world_rules:
        clauses.append(f"World rule: {'; '.join(world_rules)}.")
    rules = [
        r
        for r in merged_learned_rules(bible, extra_learned_rules)
        if not is_planning_only_learned_rule(r)
    ]
    if not include_performer_notes:
        rules = [r for r in rules if not _PERFORMER_LEARNED_RULE_RE.search(r)]
    if rules:
        clauses.append(f"Production notes: {'; '.join(rules)}.")
    if bible.camera_bans:
        bans = [sanitize_prompt_text(b) for b in bible.camera_bans if b and b.strip()]
        if bans:
            clauses.append(f"Avoid camera choices: {'; '.join(bans)}.")
    if bible.lighting_bans:
        bans = [sanitize_prompt_text(b) for b in bible.lighting_bans if b and b.strip()]
        if bans:
            clauses.append(f"Avoid lighting choices: {'; '.join(bans)}.")
    return clauses


def _montage_synopsis(manifest: Manifest, shots: Sequence[Shot]) -> str:
    """Build a synopsis-first header summarizing subject, setting, and continuity for montages."""
    settings = list(
        dict.fromkeys(s.setting.strip() for s in shots if s.setting and s.setting.strip())
    )
    cast_names: list[str] = []
    seen_cast: set[str] = set()
    for s in shots:
        if not s.type.shows_singer:
            continue
        for cid, char, _ in manifest.visible_characters(s):
            label = (char.name or cid or "the performer").strip()
            key = label.casefold()
            if label and key not in seen_cast:
                seen_cast.add(key)
                cast_names.append(label)
    loc_text = ", ".join(settings) if settings else "the scene"
    subject_text = (
        f"featuring {join_names(cast_names)}" if cast_names else "across uninhabited environments"
    )
    return (
        f"Synopsis: multi-angle montage sequence in {loc_text} {subject_text}; "
        "maintain consistent identity, wardrobe, lighting, and location across all cuts."
    )


def _apply_prompt_cue(prompt: str, *, cue: str | None, style: str = "") -> str:
    """Append the configured free-text prompt ``cue`` once (no cue leaves the prompt as is)."""
    cleaned = prompt.strip()
    if not cleaned or not cue:
        return cleaned
    effective_cue = cue.strip()
    if style and not is_realistic_style(style) and _LEADING_PHOTOREALISTIC_RE.match(effective_cue):
        stripped = _LEADING_PHOTOREALISTIC_RE.sub("", effective_cue).strip()
        if stripped:
            effective_cue = stripped[0].upper() + stripped[1:]
    normalized = " ".join(cleaned.split())
    if effective_cue in normalized:
        return normalized
    return f"{_sentence(normalized)} {effective_cue}"


def _lead_is_youthful(manifest: Manifest, shot: Shot) -> bool:
    """True when the shot's lead on-camera character resolves to the youth age band."""
    if not (shot.type.shows_singer or shot.characters):
        return False
    visible = manifest.visible_characters(shot)
    return bool(visible) and character_age_band(visible[0][1]) is AgeBand.YOUTH


def _finalize_prompt(
    parts: Sequence[str],
    *,
    style: str,
    prompt_cue: str | None,
    youthful: bool = False,
) -> str:
    joined = " ".join(part.strip() for part in parts if part and part.strip())
    joined = strip_camera_brand_jargon(joined)
    joined = sanitize_plastic_skin_words(joined, style=style, youthful=youthful)
    return _apply_prompt_cue(joined, cue=prompt_cue, style=style)


def _resolve_dialect(
    prompt_cue: str | None,
    reference_notation: str,
    dialect: PromptDialectSpec | None,
    *,
    is_motion: bool,
) -> tuple[str | None, str]:
    """Profile dialect cues and notation win over the project-wide defaults."""
    if dialect is None:
        return prompt_cue, reference_notation
    profile_cue = dialect.motion_cue if is_motion else dialect.still_cue
    effective_cue = profile_cue if profile_cue is not None else prompt_cue
    effective_notation = (
        dialect.reference_notation if dialect.reference_notation is not None else reference_notation
    )
    return effective_cue, effective_notation


def format_negative_prompt(
    negative_prompt: str,
    *,
    dialect: PromptDialectSpec | None = None,
    supports_nag: bool = True,
    is_distilled: bool = False,
) -> str:
    """Format a negative prompt according to ``dialect`` and distillation/NAG support."""
    cleaned = negative_prompt.strip()
    if not cleaned:
        return ""
    if dialect is None:
        return cleaned
    if dialect.negative_style == "none":
        return ""
    if dialect.disable_negative_when_distilled and (is_distilled or not supports_nag):
        return ""
    if dialect.negative_style == "sentences":
        items = [" ".join(part.split()).strip(" .;") for part in cleaned.split(",")]
        non_empty = [item for item in items if item]
        if not non_empty:
            return ""
        return f"Avoid: {', '.join(non_empty)}."
    return cleaned


_EYE_LEVEL_ONLY_RE = re.compile(
    r"^\s*(?:standard\s+)?eye[\s-]+level(?:\s+(?:angle|shot|view|front(?:al)?))?\s*$",
    re.IGNORECASE,
)


_SCREEN_DIRECTION_TEXT_RE = re.compile(r"\b(?:screen|frame)[\s-]+(?:left|right)\b", re.IGNORECASE)
_OTS_TEXT_RE = re.compile(
    r"\bover[\s-]+(?:the[\s-]+)?(?:left|right)[\s-]+shoulder\b", re.IGNORECASE
)


def _axis_continuity_clause(shot: Shot, raw_still: str, intent: StillIntent) -> str:
    """Render planned 180-degree eyeline / OTS metadata as a short still-prompt cue.

    ``look_direction`` and ``ots_shoulder`` are planned (and auto-repaired) for shot/reverse-shot
    continuity; without this cue the repaired values would never reach the image model.
    """
    has_subject = shot.type.shows_singer or bool(shot.characters or shot.character)
    if not has_subject:
        return ""
    bits: list[str] = []
    look = shot.look_direction
    if (
        look in ("screen_left", "screen_right")
        and not (intent.rear_view or intent.silhouette)
        and not _SCREEN_DIRECTION_TEXT_RE.search(raw_still)
    ):
        side = "left" if look == "screen_left" else "right"
        bits.append(f"Eyeline: the subject looks off-camera toward screen-{side}.")
    if shot.ots_shoulder in ("left", "right") and not _OTS_TEXT_RE.search(raw_still):
        bits.append(
            f"Over-the-shoulder framing past the foreground character's {shot.ots_shoulder} "
            "shoulder."
        )
    return " ".join(bits)


def _camera_angle_in_text(camera_angle: str, text: str) -> bool:
    angle_tokens = re.findall(r"[a-z0-9/]+", camera_angle.lower())
    if not angle_tokens:
        return True
    text_norm = " ".join(re.findall(r"[a-z0-9/]+", text.lower()))
    return " ".join(angle_tokens) in text_norm


def _compose_unified_prose_ref_block(
    bound_references: Sequence[str],
    *,
    visible: Sequence[tuple[str | None, Character, str | None]],
    prop_names: Mapping[str, str] | None,
    fallback_wardrobe: bool,
    silhouette: bool,
    distant_wide: bool,
    effective_wide: bool,
    adapt_plate_fidelity: bool,
    face_hidden: bool | None = None,
    non_facial_detail: bool = False,
) -> str | None:
    """Build ONE concise ``Picture N defines ...`` mapping block (no duplicated ordinal prose)."""
    plate_fidelity = _PLATE_FIDELITY_ADAPTED if adapt_plate_fidelity else _PLATE_FIDELITY_EXACT
    hide_face_ref = (distant_wide or silhouette) if face_hidden is None else face_hidden
    if len(bound_references) == 1:
        only_ref = bound_references[0]
        if only_ref == "sketch_image":
            return (
                "The attached image is a rough framing and composition sketch: lock layout, "
                "camera angle, and subject blocking to this guide while rendering photorealistic "
                "scene details and textures."
            )
        if only_ref == "set_image":
            if adapt_plate_fidelity:
                return f"The attached reference image defines the location ({plate_fidelity})."
            return (
                f"The attached reference image defines only the empty location ({plate_fidelity})."
            )
        return None
    slot_notes: list[str] = []
    p_label = (
        _prompt_character_label(visible[0][1], visible[0][0] or "the primary singer")
        if visible
        else "the singer"
    )
    for slot_idx, param in enumerate(bound_references, start=1):
        if param == "reference_image":
            if fallback_wardrobe:
                if non_facial_detail:
                    slot_notes.append(
                        f"Picture {slot_idx} defines {p_label}'s skin tone and proportions "
                        "(replace their outfit with the wardrobe below)"
                    )
                else:
                    slot_notes.append(
                        f"Picture {slot_idx} defines ONLY {p_label}'s face and hair "
                        "(replace their outfit with the wardrobe below)"
                    )
            elif silhouette:
                slot_notes.append(
                    f"Picture {slot_idx} defines ONLY {p_label}'s silhouette outline "
                    "and hair shape (ignore its bright studio lighting)"
                )
            elif non_facial_detail:
                slot_notes.append(
                    f"Picture {slot_idx} defines {p_label}'s skin tone, hands, and sleeve/wardrobe "
                    "details"
                )
            elif distant_wide:
                slot_notes.append(
                    f"Picture {slot_idx} defines {p_label}'s appearance "
                    "(render the character small and integrated far in the background scene, "
                    "never as a large foreground figure, keeping the foreground unobstructed)"
                )
            elif effective_wide:
                slot_notes.append(
                    f"Picture {slot_idx} defines {p_label}'s appearance "
                    "(match the wide shot's small subject scale and camera angle, "
                    "not the reference framing)"
                )
            else:
                slot_notes.append(f"Picture {slot_idx} defines {p_label}'s appearance")
        elif param == "reference_face":
            if hide_face_ref:
                slot_notes.append(f"Picture {slot_idx} defines {p_label}'s head shape and hair")
            else:
                slot_notes.append(
                    f"Picture {slot_idx} defines {p_label}'s close-up facial features"
                )
        elif param == "reference_profile":
            slot_notes.append(f"Picture {slot_idx} defines {p_label}'s side profile")
        elif param == "reference_three_quarter":
            slot_notes.append(f"Picture {slot_idx} defines {p_label}'s three-quarter view")
        elif (char_idx := _extra_reference_index(param)) is not None and char_idx < len(visible):
            default_label = "the second performer" if char_idx == 1 else f"performer {char_idx + 1}"
            s_label = _prompt_character_label(
                visible[char_idx][1], visible[char_idx][0] or default_label
            )
            slot_notes.append(f"Picture {slot_idx} defines {s_label}'s appearance")
        elif (face_idx := _extra_face_index(param)) is not None and face_idx < len(visible):
            default_label = "the second performer" if face_idx == 1 else f"performer {face_idx + 1}"
            s_label = _prompt_character_label(
                visible[face_idx][1], visible[face_idx][0] or default_label
            )
            if hide_face_ref:
                slot_notes.append(f"Picture {slot_idx} defines {s_label}'s head shape and hair")
            else:
                slot_notes.append(
                    f"Picture {slot_idx} defines {s_label}'s close-up facial features"
                )
        elif (prop_idx := _prop_ref_index(param)) is not None:
            prop_label = (prop_names or {}).get(param) or f"hero prop #{prop_idx + 1}"
            slot_notes.append(f"Picture {slot_idx} defines {prop_label}'s design")
        elif param == "set_image":
            if adapt_plate_fidelity:
                slot_notes.append(f"Picture {slot_idx} defines the location ({plate_fidelity})")
            else:
                slot_notes.append(
                    f"Picture {slot_idx} defines only the empty location ({plate_fidelity})"
                )
        elif param == "sketch_image":
            slot_notes.append(
                f"Picture {slot_idx} is a rough composition sketch defining framing, "
                "camera angle, and subject blocking only"
            )
        elif param == "draft_grid_image":
            slot_notes.append(
                f"Picture {slot_idx} defines the multi-panel storyboard layout and continuity"
            )
    if not slot_notes:
        return None
    return "; ".join(slot_notes) + "."


def _pose_prop_continuity_echo(
    raw_still: str,
    camera_angle: str,
    prop_names: Sequence[str],
    *,
    has_subject: bool,
) -> str | None:
    """Concise end-of-prompt continuity echo reinforcing pose, camera angle, and active props."""
    if not has_subject and not prop_names:
        return None
    first_sent = re.split(r"(?<=[.!?])\s+", raw_still.strip(), maxsplit=1)[0].strip().rstrip(".!?")
    snippet = ""
    if len(first_sent.split()) >= 3:
        if len(first_sent) <= 72:
            snippet = first_sent
        else:
            snippet = _trim_sentence_to_budget(first_sent, 72).rstrip(" .!?,;:-")
    angle_clean = camera_angle.strip()
    angle_tag = (
        f" ({angle_clean})"
        if (
            angle_clean
            and not _EYE_LEVEL_ONLY_RE.match(angle_clean)
            and not _camera_angle_in_text(angle_clean, snippet)
        )
        else ""
    )
    if snippet and prop_names:
        return (
            f"Maintain pose and framing{angle_tag}: {snippet}; "
            f"keep {join_names(prop_names)} singular."
        )
    if snippet:
        return f"Maintain pose and framing{angle_tag}: {snippet}."
    if prop_names:
        return f"Keep {join_names(prop_names)} singular and consistent."
    return None


_DANCE_MEDIUM_SCALE_NOTE = (
    "Camera positioned in open floor space at human eye height; full-body medium-wide framing "
    f"from head to feet with natural human proportions, {_AFFIRMATIVE_POSE_CUE}, no solid "
    "furniture occluding the subject."
)
_STYLIZED_DANCE_MEDIUM_SCALE_NOTE = (
    "Camera positioned in open floor space at subject eye height; full-body medium-wide framing "
    f"from head to feet preserving locked reference proportions, {_AFFIRMATIVE_POSE_CUE}, no "
    "solid furniture occluding the subject."
)


def resolve_still_intent(manifest: Manifest, shot: Shot) -> StillIntent:
    """Resolve every axis the still prompt asserts, once, with explicit precedence.

    Face visibility precedence (first match wins):

    1. A silhouette cue hides the face on every performer shot, ``LIPSYNC`` included: reference
       routing and vision QC already support backlit lip-sync silhouettes, so the singing line
       switches to a jaw/lip outline cue instead of demanding a visible face.
    2. ``LIPSYNC`` otherwise always shows the face: rear-view and distant face-hiding treatments
       are suppressed (the planner glitch guard rewrites such prose; see ``lint_shot_intent``).
    3. Any rear-view or distant-wide cue hides the face.
    """
    raw_still = (shot.still.prompt_override or shot.still_prompt).strip()
    visible = (
        manifest.visible_characters(shot)[:MAX_SIMULTANEOUS_MEMBERS]
        if shot.type.shows_singer
        else []
    )
    char_summary = " ".join(f"{char.name} {char.appearance}" for _, char, _ in visible)
    style = manifest.visual_bible.style
    stylized = has_stylized_proportions(style, char_summary)
    wants_headroom = stylized or requests_headroom(style, manifest.visual_bible.rules, raw_still)
    lipsync = shot.type is ShotType.LIPSYNC
    silhouette = shot.type.shows_singer and is_silhouette_prompt(raw_still)
    rear_view = shot.type.shows_singer and not lipsync and is_rear_view_prompt(raw_still)
    non_facial_detail = shot.type is ShotType.PERFORMANCE and is_non_facial_detail_prompt(raw_still)
    non_portrait_performance = shot.type is ShotType.PERFORMANCE and (
        rear_view or silhouette or non_facial_detail
    )
    framing = effective_shot_framing(
        shot, raw_still, non_portrait_performance=non_portrait_performance
    )
    distant_wide = (
        framing is Framing.WIDE and not silhouette and is_distant_subject_prompt(raw_still)
    )
    if silhouette:
        face = FaceVisibility.HIDDEN
    elif lipsync:
        face = FaceVisibility.SHOWN
    elif shot.type.shows_singer and (rear_view or distant_wide or non_facial_detail):
        face = FaceVisibility.HIDDEN
    else:
        face = FaceVisibility.UNCONSTRAINED
    dance_full_body = (
        shot.video_role is VideoRole.DANCE_SEQUENCE
        and framing in (Framing.WIDE, Framing.MEDIUM)
        and not non_portrait_performance
        and not _EXPLICIT_TIGHT_FRAMING_RE.search(raw_still)
        and not _has_tight_closeup_cue(raw_still)
    )
    return StillIntent(
        framing=framing,
        face=face,
        silhouette=silhouette,
        rear_view=rear_view,
        distant_wide=distant_wide,
        non_portrait_performance=non_portrait_performance,
        non_facial_detail=non_facial_detail,
        dance_full_body=dance_full_body,
        stylized=stylized,
        wants_headroom=wants_headroom,
        non_eye_level=has_non_eye_level_angle(shot.camera_angle, raw_still),
        raw_still=raw_still,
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
) -> tuple[StillIntent, list[Clause]]:
    """Resolve the shot's still intent and build its tagged prompt clauses (pre-finalize)."""
    intent = resolve_still_intent(manifest, shot)
    bible = manifest.visual_bible
    raw_still = intent.raw_still
    visible = (
        manifest.visible_characters(shot)[:MAX_SIMULTANEOUS_MEMBERS]
        if shot.type.shows_singer
        else []
    )
    effective_framing = intent.framing
    effective_wide = effective_framing is Framing.WIDE
    silhouette = intent.silhouette
    distant_wide = intent.distant_wide
    non_portrait_performance = intent.non_portrait_performance
    face_hidden = intent.face is FaceVisibility.HIDDEN
    adapt_plate = should_adapt_plate_fidelity(
        framing=effective_framing,
        camera_angle=shot.camera_angle,
        still_prompt=raw_still,
        silhouette=silhouette,
    )
    clauses: list[Clause] = []

    def add(text: str, source: str, **asserts: Enum) -> None:
        if text and text.strip():
            clauses.append(Clause(text, {Axis(k): v for k, v in asserts.items()}, source=source))

    if (
        shot.type.shows_singer
        and effective_framing is Framing.CLOSE_UP
        and not non_portrait_performance
    ):
        add(
            CLOSE_UP_HEADROOM_ANCHOR if intent.wants_headroom else CLOSE_UP_SIZE_ANCHOR,
            "close_up_anchor",
            framing=Framing.CLOSE_UP,
        )
    elif (
        shot.type.shows_singer
        and effective_framing is Framing.MEDIUM_CLOSE
        and not non_portrait_performance
        and not _EXPLICIT_TIGHT_FRAMING_RE.search(raw_still)
    ):
        add(
            "Chest-up medium close-up shot with comfortable headroom above the top of the head."
            if intent.wants_headroom
            else "Chest-up medium close-up shot (head and upper chest fill frame).",
            "medium_close_anchor",
            framing=Framing.MEDIUM_CLOSE,
        )
    elif intent.dance_full_body:
        add(
            "Full-body dance framing: keep comfortable headroom and feet clearly visible inside "
            "frame with open floor space for unobstructed choreography.",
            "dance_anchor",
            framing=effective_framing,
        )
    angle_text = _sanitize_camera_angle_for_framing(shot.camera_angle, effective_framing)
    if (
        angle_text
        and not _EYE_LEVEL_ONLY_RE.match(angle_text)
        and not _camera_angle_in_text(angle_text, raw_still)
    ):
        add(f"Camera angle: {angle_text}.", "camera_angle")
    axis_clause = _axis_continuity_clause(shot, raw_still, intent)
    if axis_clause:
        add(axis_clause, "axis_continuity")
    add(raw_still, "planner_still")
    resolved_props = [
        prop
        for prop in bible.resolve_props(shot.props)
        if not is_prop_excluded_or_destroyed(prop.name, prop.id, raw_still)
    ]
    human_bound_prop_names = (
        {
            role: _humanize_prop_label(raw_name, bible.props)
            for role, raw_name in bound_prop_names.items()
        }
        if bound_prop_names is not None
        else None
    )
    singular_props = [
        prop
        for prop in resolved_props
        if not _is_plural_or_paired_prop(prop.name, prop.description)
    ]
    macro_broll_cu = (
        shot.type is ShotType.BROLL
        and effective_framing is Framing.CLOSE_UP
        and is_macro_detail_prompt(raw_still)
    )

    def _hero_prop_clause(
        prop_name: str, prop_desc: str, *, include_singularity: bool = True
    ) -> str:
        if macro_broll_cu and _is_large_scale_prop(prop_desc):
            return (
                f"Hero prop detail ({prop_name}): keep the camera tightly cropped on the macro "
                "surface/detail described above rather than pulling back to show the full object."
            )
        short_desc = _first_sentences_summary(prop_desc, max_sentences=2, max_chars=220)
        if include_singularity and not _is_plural_or_paired_prop(prop_name, prop_desc):
            return f"Hero prop ({prop_name}): {short_desc} Render a single instance of this prop."
        return f"Hero prop ({prop_name}): {short_desc}"

    if resolved_props:
        if props_attached:
            if human_bound_prop_names is not None:
                attached_names = list(dict.fromkeys(human_bound_prop_names.values()))
            else:
                attached_names = [p.name for p in resolved_props]
            if attached_names:
                attached_plural = any(
                    _is_plural_or_paired_prop(p.name, p.description)
                    for p in resolved_props
                    if p.name in attached_names
                )
                if attached_plural:
                    add(
                        f"Match prop reference ({', '.join(attached_names)}).",
                        "prop_reference",
                    )
                else:
                    add(
                        f"Match prop reference ({', '.join(attached_names)}). "
                        "Render strictly one single instance of each referenced hero prop.",
                        "prop_reference",
                    )
            attached_set = {name.casefold() for name in attached_names}
            for prop in resolved_props:
                if prop.name.casefold() not in attached_set and prop.description:
                    add(_hero_prop_clause(prop.name, prop.description), "hero_prop")
        else:
            for prop in resolved_props:
                if prop.description:
                    add(_hero_prop_clause(prop.name, prop.description), "hero_prop")
    if silhouette:
        add(
            "Silhouette lighting: keep the subject completely unlit and deeply shadowed on the "
            "front (do NOT copy the bright front studio lighting, lit face, or illuminated fabric "
            "colors from the reference image); define the figure strictly by outline and rim light "
            "or backlight.",
            "silhouette_lighting",
            face=FaceVisibility.HIDDEN,
        )
    fallback_wardrobe = bool(visible and uses_fallback_wardrobe_sheet(visible[0][1], visible[0][2]))
    scene = bible.find_set(shot.setting)
    if bound_references is not None and reference_notation != "tags":
        ref_note = _compose_unified_prose_ref_block(
            bound_references,
            visible=visible,
            prop_names=human_bound_prop_names,
            fallback_wardrobe=fallback_wardrobe,
            silhouette=silhouette,
            distant_wide=distant_wide,
            effective_wide=effective_wide,
            adapt_plate_fidelity=adapt_plate,
            face_hidden=face_hidden,
            non_facial_detail=intent.non_facial_detail,
        )
    else:
        ref_note = _still_reference_note(
            plate_attached,
            reference_notation,
            bound_references,
            prop_names=human_bound_prop_names,
            fallback_wardrobe=fallback_wardrobe,
            adapt_plate_fidelity=adapt_plate,
            shows_performers=shot.type.shows_singer or bool(visible),
        )
    if ref_note is not None:
        add(ref_note, "reference_note")
    elif fallback_wardrobe:
        if intent.non_facial_detail:
            add(
                "Wardrobe change: match the character's skin tone and proportions from the "
                "reference image and replace their outfit completely with the wardrobe described "
                "below.",
                "fallback_wardrobe",
            )
        else:
            add(
                "Wardrobe change: keep ONLY the character's face and hair from the reference image "
                "and replace their outfit completely with the wardrobe described below.",
                "fallback_wardrobe",
            )
    has_char_ref = bool(
        shot.type.shows_singer
        and (
            plate_attached
            or (
                bound_references is not None
                and any(
                    r == "reference_image" or r.startswith("reference_") for r in bound_references
                )
            )
        )
    )
    has_set_ref = plate_attached or bool(
        bound_references is not None and "set_image" in bound_references
    )
    scene_context_text = " ".join(
        part for part in (raw_still, shot.setting, scene.description if scene else "") if part
    )
    if has_char_ref and not silhouette and not _STUDIO_SETTING_RE.search(scene_context_text):
        add(
            "Discard the plain studio backdrop and flat studio lighting from the reference sheet; "
            "match scene light and shadows.",
            "discard_studio",
        )
    effective_sketch_guidance = (
        sketch_guidance if sketch_guidance is not None else shot.sketch_guidance
    ).strip()
    sketch_in_ref_note = bool(
        ref_note is not None and bound_references and "sketch_image" in bound_references
    )
    if effective_sketch_guidance:
        add(
            f"Framing and blocking guide (from rough sketch): {effective_sketch_guidance}",
            "sketch_guidance",
        )
    elif sketch_attached and not sketch_in_ref_note:
        add(
            "Match the exact composition, camera angle, and subject blocking from the attached "
            "rough framing sketch while rendering photorealistic scene details and textures.",
            "sketch_attached",
        )
    injected_setting_text = ""
    if not has_set_ref and scene is not None and scene.description:
        if effective_framing is Framing.CLOSE_UP and shot.type is ShotType.BROLL:
            if shot.setting:
                injected_setting_text = (
                    f"Setting: {shot.setting} "
                    "(tight close-up; keep distant room elements out of frame)."
                )
        elif effective_framing is Framing.MEDIUM_CLOSE and shot.type is ShotType.BROLL:
            first_sent = re.split(r"(?<=[.!?])\s+", scene.description.strip(), maxsplit=1)[0]
            first_sent = first_sent.rstrip(".!?").strip()
            injected_setting_text = (
                f"Setting: {first_sent} (medium close-up; soft-focus background only)."
            )
        elif effective_framing is Framing.CLOSE_UP:
            first_sent = re.split(r"(?<=[.!?])\s+", scene.description.strip(), maxsplit=1)[0]
            first_sent = first_sent.rstrip(".!?").strip()
            injected_setting_text = (
                f"Setting: {first_sent} (tight close-up; soft-focus background only)."
            )
        else:
            short_set = _first_sentences_summary(scene.description, max_sentences=2, max_chars=220)
            injected_setting_text = f"Setting: {short_set or scene.description}"
        add(injected_setting_text, "setting")
    if (
        shot.type is ShotType.BROLL
        and _BROLL_HANDS_DETAIL_RE.search(raw_still)
        and not _EXPLICIT_SKIN_TONE_RE.search(raw_still)
    ):
        cast_skin_tone = _infer_cast_skin_tone(manifest)
        if cast_skin_tone:
            add(
                f"Hands/skin continuity: natural {cast_skin_tone} matching the cast's skin tone; "
                "no face visible.",
                "broll_skin_continuity",
            )
    singing = manifest.singing_characters(shot)
    singing_ids = {cid for cid, _, _ in singing if cid is not None}
    if intent.face is FaceVisibility.SHOWN:
        if len(singing) >= 2:
            names = join_names(
                [_prompt_character_label(c, cid or "performer") for cid, c, _ in singing]
            )
            prefix = "Both" if len(singing) == 2 else "All singers (" + names + ")"
            face_line = (
                f"Both {names} singing together, both faces clearly visible and "
                "mouths unobstructed."
                if len(singing) == 2
                else f"{prefix} singing together, faces clearly visible and mouths unobstructed."
            )
        elif len(visible) > 1 and len(singing) == 1:
            solo_id, solo_char, _ = singing[0]
            solo_label = _prompt_character_label(solo_char, solo_id or "lead")
            listeners = [
                _prompt_character_label(c, cid or "performer")
                for cid, c, _ in visible
                if cid != solo_id
            ]
            listener_text = join_names(listeners)
            verb = "listen" if len(listeners) > 1 else "listens"
            mouth_noun = "mouths" if len(listeners) > 1 else "mouth"
            face_line = (
                f"Face clearly visible, mouth unobstructed. Only {solo_label} is singing; "
                f"{listener_text} {verb} with {mouth_noun} closed."
            )
        else:
            face_line = "Face clearly visible, mouth unobstructed."
        add(face_line, "lipsync_face", face=FaceVisibility.SHOWN)
    elif shot.type is ShotType.LIPSYNC:
        add(
            "Mouth unobstructed: keep the singing jaw and lips readable in the backlit "
            "silhouette outline.",
            "lipsync_silhouette_mouth",
            face=FaceVisibility.HIDDEN,
        )
    if shot.type.shows_singer:
        scale_note: str | None = None
        if intent.dance_full_body and effective_framing is Framing.MEDIUM:
            scale_note = (
                _STYLIZED_DANCE_MEDIUM_SCALE_NOTE if intent.stylized else _DANCE_MEDIUM_SCALE_NOTE
            )
        elif intent.stylized:
            scale_note = _STYLIZED_FRAMING_SCALE_NOTE.get(effective_framing)
        if scale_note is None:
            scale_note = _FRAMING_SCALE_NOTE.get(effective_framing, CAMERA_PLACEMENT_NOTE)
        symmetrical_framing = bool(_SYMMETRICAL_FRAMING_CUE_RE.search(f"{angle_text} {raw_still}"))
        if non_portrait_performance and not effective_wide:
            add(
                _format_framing_scale_note(
                    CAMERA_PLACEMENT_NOTE,
                    non_eye_level=intent.non_eye_level,
                    symmetrical=symmetrical_framing,
                ),
                "camera_placement",
            )
        else:
            add(
                _format_framing_scale_note(
                    scale_note,
                    non_eye_level=intent.non_eye_level,
                    symmetrical=symmetrical_framing,
                ),
                "framing_scale_note",
                framing=effective_framing,
            )
        if distant_wide:
            distant_note = (
                "Distant background placement: render the character very small and deep in the "
                "background scene, never as a large foreground figure, keeping the foreground "
                "unobstructed"
            )
            if face_hidden:
                add(
                    f"{distant_note}; keep the distant figure barely visible in silhouette, "
                    "profile, or deep shadow so no tiny frontal face is exposed.",
                    "distant_placement",
                    face=FaceVisibility.HIDDEN,
                    framing=Framing.WIDE,
                )
            else:
                add(f"{distant_note}.", "distant_placement", framing=Framing.WIDE)
        if plate_attached and _AXIAL_CORRIDOR_SPACE_RE.search(f"{shot.setting or ''} {raw_still}"):
            add(
                "Orient the subject along the space's lengthwise depth axis "
                "(never facing or walking sideways into a side wall).",
                "axial_orientation",
            )
        if intent.rear_view:
            add(
                "Camera behind subject (rear view): show only the back of the head and back of "
                "the outfit, turned completely away from the camera with face out of view.",
                "rear_view",
                face=FaceVisibility.HIDDEN,
            )
        hide_head_and_face = intent.non_facial_detail
        hide_facial = intent.rear_view or silhouette or effective_wide or hide_head_and_face
        preserve_facial_accessories = not (intent.rear_view or silhouette or hide_head_and_face)
        has_lipsync = any(s.type is ShotType.LIPSYNC for s in manifest.shots)
        lead_noun = "The singer" if has_lipsync else "The character"

        def _character_look(idx: int, character: Character, state_id: str | None) -> str:
            has_ref = _character_has_still_ref(
                idx, plate_attached=plate_attached, bound_references=bound_references
            )
            if has_ref:
                return _compact_identity_anchor(
                    character,
                    state_id,
                    framing=effective_framing,
                    pin_details=pin_character_details,
                    fallback_wardrobe=(
                        fallback_wardrobe
                        if idx == 0
                        else uses_fallback_wardrobe_sheet(character, state_id)
                    ),
                    hide_facial=hide_facial,
                    hide_head_and_face=hide_head_and_face,
                    preserve_accessories=preserve_facial_accessories,
                )
            look = _look(
                character,
                state_id,
                framing=effective_framing,
                pin_details=pin_character_details,
                hide_head_and_face=hide_head_and_face,
            )
            if look and hide_facial and not hide_head_and_face:
                look = scrub_frontal_facial_details(
                    look, preserve_accessories=preserve_facial_accessories
                )
            return look

        if not silhouette and len(visible) == 1:
            char_id, character, state_id = visible[0]
            look = _character_look(0, character, state_id)
            if look:
                if len(manifest.characters) <= 1 or char_id is None:
                    add(f"{lead_noun}: {look}", "character_look")
                else:
                    label = _prompt_character_label(character, char_id)
                    add(f"{lead_noun} ({label}): {look}", "character_look")
        elif not silhouette and len(visible) > 1:
            primary_id, primary_char, primary_state = visible[0]
            lead_look = _character_look(0, primary_char, primary_state)
            if lead_look:
                label = _prompt_character_label(primary_char, primary_id or "lead")
                add(f"{lead_noun} ({label}): {lead_look}", "character_look")
            for sec_idx, (sec_id, sec_char, sec_state) in enumerate(visible[1:], start=1):
                sec_look = _character_look(sec_idx, sec_char, sec_state)
                if sec_look:
                    sec_label = _prompt_character_label(sec_char, sec_id or "performer")
                    role_prefix = (
                        f"Co-singer in frame ({sec_label})"
                        if sec_id in singing_ids
                        else f"Also in frame ({sec_label})"
                    )
                    add(f"{role_prefix}: {sec_look}", "character_look")
    chapter = manifest.find_chapter(shot.chapter_id)
    palette = chapter.palette if chapter and chapter.palette else bible.palette
    lighting = chapter.lighting if chapter and chapter.lighting else bible.lighting
    lighting = _filter_lighting_for_set(
        lighting,
        scene.name if scene is not None else shot.setting,
        scene.description if scene is not None else "",
    )
    shot_style = _scoped_style(
        manifest,
        [shot],
        framing=effective_framing,
        strip_transitions=True,
        strip_camera_motion=True,
    )
    if bible.world_facts:
        ledger = build_ledger_from_facts(
            (f.entity, f.attribute, f.value, f.start_shot, f.irreversible)
            for f in bible.world_facts
        )
        active_states = ledger.state_at(shot.index)
        if active_states:
            lighting = filter_look_for_state(lighting, active_states)
            shot_style = filter_look_for_state(shot_style, active_states)
    add(_style_line(shot_style, palette, lighting), "style")
    if shot.palette_mode is not None:
        add(_PALETTE_MODE_CUES[shot.palette_mode], "palette_mode")
    include_performer_notes = shot.type.shows_singer or bool(shot.characters)
    active_exclusions = [
        *(exclusion_core(e) for e in bible.exclusions),
        *extract_negative_exclusions(raw_still),
    ]
    if forbids_text_or_logo(active_exclusions, bible.rules) and not has_quoted_diegetic_text(
        raw_still
    ):
        surface_parts = [raw_still]
        if injected_setting_text:
            surface_parts.append(injected_setting_text)
        for prop in resolved_props:
            if prop.name:
                surface_parts.append(prop.name)
            if prop.description:
                surface_parts.append(prop.description)
        surface_text = " ".join(surface_parts)
        if _PAPER_SURFACE_RE.search(surface_text):
            add(
                "Surface detail: keep all visible book, notebook, and paper pages completely "
                "blank, clean, and empty with pure unmarked paper texture.",
                "blank_paper",
            )
        if _SIGNAGE_SURFACE_RE.search(surface_text):
            add(
                "Surface detail: render all signs, neon tubes, storefronts, posters, and screens "
                "strictly as pure abstract geometric light shapes or clean blank panels with "
                "completely unmarked surfaces.",
                "blank_signage",
            )
    for text in _bible_constraint_clauses(
        bible,
        extra_learned_rules=extra_learned_rules,
        include_performer_notes=include_performer_notes,
    ):
        add(text, "bible_constraint")
    echo = _pose_prop_continuity_echo(
        raw_still,
        angle_text,
        [p.name for p in singular_props if p.name],
        has_subject=bool(visible),
    )
    if echo:
        add(echo, "pose_prop_echo")
    return intent, clauses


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
) -> str:
    """The prompt for a shot's still.

    With a set plate attached as a reference image, the plate carries the location, so its
    multi-paragraph text description is left out and a concise mapping note explains the refs.
    """
    prompt_cue = _legacy_compat.composer_prompt_cue(prompt_cue, prompt_profile, is_motion=False)
    prompt_cue, reference_notation = _resolve_dialect(
        prompt_cue, reference_notation, dialect, is_motion=False
    )
    intent, clauses = compose_still_clauses(
        manifest,
        shot,
        plate_attached,
        props_attached=props_attached,
        reference_notation=reference_notation,
        bound_references=bound_references,
        bound_prop_names=bound_prop_names,
        sketch_attached=sketch_attached,
        sketch_guidance=sketch_guidance,
        pin_character_details=pin_character_details,
        extra_learned_rules=extra_learned_rules,
    )
    for conflict in find_clause_conflicts(intent, clauses):
        log.warning("Still prompt clause conflict on shot %s: %s", shot.id, conflict.describe())
    return _finalize_prompt(
        [c.text for c in clauses],
        style=manifest.visual_bible.style,
        prompt_cue=prompt_cue,
        youthful=_lead_is_youthful(manifest, shot),
    )


def _video_reference_note(
    reference_notation: str,
    bound_references: list[str] | None,
    *,
    prop_names: Mapping[str, str] | None = None,
    shows_performers: bool = True,
) -> str | None:
    """Reference-image role cue for R2V video models (``@image1`` is the starting still frame)."""
    if not bound_references:
        return None
    active: list[tuple[str, str]] = []
    for name in bound_references:
        role = _still_ref_role(
            name,
            prop_name=(prop_names or {}).get(name),
            shows_performers=shows_performers,
        )
        if role is not None:
            active.append((name, role))
    if not active:
        return None
    if reference_notation == "tags":
        clauses = [
            f"@image{index} shows {role}." for index, (_, role) in enumerate(active, start=2)
        ]
        return " ".join(clauses)
    clauses = []
    for index, (_, role) in enumerate(active):
        ordinal = _ORDINALS[index] if index < len(_ORDINALS) else f"#{index + 1}"
        clauses.append(f"The {ordinal} attached reference image shows {role}.")
    return " ".join(clauses)


def _pinned_motion_clauses(manifest: Manifest, shot: Shot) -> list[str]:
    if not shot.type.shows_singer:
        return []
    visible = manifest.visible_characters(shot)
    if not visible:
        return []
    raw_still = (shot.still.prompt_override or shot.still_prompt).strip()
    raw_motion = (shot.video.prompt_override or shot.motion_prompt).strip()
    rear_view = shot.type is not ShotType.LIPSYNC and is_rear_view_prompt(raw_still)
    non_facial_detail = shot.type is ShotType.PERFORMANCE and is_non_facial_detail_prompt(raw_still)
    effective_framing = effective_shot_framing(
        shot,
        raw_motion,
        secondary_text=raw_still,
        non_portrait_performance=rear_view or non_facial_detail,
    )
    hide_facial = rear_view or effective_framing is Framing.WIDE or non_facial_detail
    include_waist = effective_framing is Framing.CLOSE_UP and not non_facial_detail
    multi = len(visible) > 1 or len(manifest.characters) > 1
    clauses: list[str] = []
    for cid, char, _ in visible:
        if not char.appearance.strip():
            continue
        pinned = char.pinned()
        if not pinned:
            continue
        if effective_framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
            pinned = scrub_lower_body_wardrobe(
                pinned, include_waist=include_waist, allow_empty=True
            )
        if pinned and non_facial_detail:
            pinned = scrub_head_and_facial_details(pinned, allow_empty=True)
        elif pinned and hide_facial:
            pinned = scrub_frontal_facial_details(pinned, preserve_accessories=not rear_view)
        pinned = pinned.strip()
        if not pinned:
            continue
        if multi:
            label = _prompt_character_label(char, cid or "performer")
            clauses.append(f"Always ({label}): {_sentence(pinned)}")
        else:
            clauses.append(f"Always: {_sentence(pinned)}")
        asym_clauses = [
            clause.strip()
            for clause in re.split(r"[,;.]", pinned)
            if clause.strip() and _ASYMMETRIC_INVARIANT_RE.search(clause)
        ]
        if asym_clauses:
            asym_text = ", ".join(asym_clauses)
            if multi:
                label = _prompt_character_label(char, cid or "performer")
                clauses.append(
                    f"Preserve exact left/right placement: {label} — {_sentence(asym_text)}"
                )
            else:
                clauses.append(f"Preserve exact left/right placement: {_sentence(asym_text)}")
    return clauses


_HIGH_DRIFT_LOCOMOTION_RE = re.compile(
    r"\b(?:walk(?:s|ing)?|stride(?:s|ing)?|step(?:s|ping)?|climb(?:s|ing)?|ascend(?:s|ing)?|"
    r"descend(?:s|ing)?|march(?:es|ing)?|run(?:s|ning)?|jog(?:s|ging)?|cross(?:es|ing)?|"
    r"enter(?:s|ing)?|exit(?:s|ing)?|approach(?:es|ing)?|retreat(?:s|ing)?|"
    r"stair(?:s|case|well)?|hallway|corridor|aisle|alley|walkway|bridge|path(?:way)?)\b",
    re.IGNORECASE,
)


def is_high_drift_flf2v_candidate(shot: Shot) -> bool:
    """True for non-lipsync shots prone to mid-clip direction reversal, 180-deg flip, or zoom drift.

    Covers directional locomotion (walking/climbing/corridors/stairs), rear-view holds, and wide
    environmental performance shots so optional FLF2V end-frame anchoring can pin Frame N.
    """
    if shot.type is ShotType.LIPSYNC or shot.requires_audio_input or shot.allow_cuts:
        return False
    still_text = (shot.still.prompt_override or shot.still_prompt).strip()
    motion_text = (shot.video.prompt_override or shot.motion_prompt).strip()
    combined = f"{still_text} {motion_text}".strip()
    if shot.type is ShotType.PERFORMANCE and is_rear_view_prompt(still_text):
        return True
    if (
        shot.type is ShotType.PERFORMANCE
        and effective_shot_framing(shot, still_text, secondary_text=motion_text) is Framing.WIDE
    ):
        return True
    return bool(shot.type.shows_singer and _HIGH_DRIFT_LOCOMOTION_RE.search(combined))


def compose_end_frame_prompt(manifest: Manifest, shot: Shot) -> str:
    """Compose an edit prompt deriving a shot's target ending keyframe from its starting still."""
    motion = sanitize_prompt_text(shot.video.prompt_override or shot.motion_prompt or "")
    still_desc = sanitize_prompt_text(shot.still.prompt_override or shot.still_prompt or "")
    action_cue = motion or still_desc or "natural continuation of the subject's movement"
    parts = [
        "Ending keyframe of the same continuous shot from the attached starting still.",
        f"Show the natural finished pose and framing after completing this motion: {action_cue}.",
        "Preserve the exact same character identity, facial features, wardrobe, lighting, "
        "color palette, camera lens, and setting from the starting frame while advancing only "
        "the body pose and camera travel cleanly to the end of the beat.",
    ]
    rear_view = shot.type is ShotType.PERFORMANCE and is_rear_view_prompt(still_desc)
    non_portrait = shot.type is ShotType.PERFORMANCE and (
        rear_view or is_silhouette_prompt(still_desc) or is_hands_detail_prompt(still_desc)
    )
    eff_framing = effective_shot_framing(
        shot, still_desc, secondary_text=motion, non_portrait_performance=non_portrait
    )
    if rear_view:
        parts.append(
            "Keep the subject facing away from the camera in the exact same rear orientation "
            "and travel direction as the starting frame."
        )
    elif eff_framing is Framing.WIDE and shot.type is ShotType.PERFORMANCE:
        parts.append(
            "Preserve the same wide environmental framing, camera distance, and natural human "
            "scale relative to the surrounding architecture."
        )
    if (
        shot.video_role is VideoRole.DANCE_SEQUENCE
        and eff_framing in (Framing.WIDE, Framing.MEDIUM)
        and not non_portrait
        and not _EXPLICIT_TIGHT_FRAMING_RE.search(still_desc)
        and not _has_tight_closeup_cue(still_desc)
    ):
        parts.append(
            "Keep full-body choreography readable with comfortable headroom and feet inside frame."
        )
    bible_style = sanitize_prompt_text(manifest.visual_bible.style or "")
    if bible_style:
        parts.append(f"Visual style: {bible_style}")
    return " ".join(parts)


_RAP_DELIVERY_STYLE_RE = re.compile(
    r"\b(?:hip[\s-]*hop|rap|rapping|trap|drill|boom[\s-]*bap|grime|phonk)\b",
    re.IGNORECASE,
)
_OPERATIC_DELIVERY_STYLE_RE = re.compile(
    r"\b(?:opera|operatic|aria|coloratura|lyric\s+soprano|lyric\s+tenor)\b",
    re.IGNORECASE,
)

LIPSYNC_BACKGROUND_LOCK = (
    "Background lock: keep the background setting, props, and surrounding environment steady "
    "against the opening frame with no newly entering people, vehicles, or stray background "
    "motion, focusing all movement on facial singing and natural upper-body delivery."
)
LIPSYNC_MOVING_SHOT_GUARD = (
    "Continuity guard: preserve natural perspective shift from the requested camera or subject "
    "travel while keeping the environment consistent, with no newly entering unrequested people, "
    "vehicles, or sudden scene cuts."
)
LIPSYNC_STRICT_BACKGROUND_LOCK = (
    "Strict background lock: keep the background scenery, architecture, props, and frame "
    "perimeter completely steady and unchanged from frame 1; allow zero newly entering people, "
    "pedestrians, vehicles, or stray background objects, and confine all motion strictly to "
    "facial lip-sync and subtle upper-body delivery."
)
# Shares the "Strict background lock:" marker so retry loop-breakers treat both variants alike.
LIPSYNC_STRICT_MOVING_BACKGROUND_LOCK = (
    "Strict background lock: allow zero newly entering people, pedestrians, vehicles, or stray "
    "background objects and no sudden scene cuts; keep the environment, architecture, and props "
    "consistent while preserving only the requested camera or subject travel and its natural "
    "perspective shift."
)
_BROLL_HANDS_DETAIL_RE = re.compile(
    r"\b(?:hands?|fingers?|fingertips?|palms?|wrists?|knuckles?|forearms?)\b",
    re.IGNORECASE,
)
_EXPLICIT_SKIN_TONE_RE = re.compile(
    r"\b(?:(?:pale|fair|light|ivory|olive|tan|tanned|warm|golden|amber|caramel|brown|"
    r"deep\s+brown|dark\s+brown|rich\s+brown|mahogany|ebony|black|bronze|copper|medium|"
    r"porcelain|freckled|sun[\s-]?kissed|weathered|dark)\s+(?:skin|skinned|complexion|hands?|"
    r"fingers?|arms?|palms?))\b",
    re.IGNORECASE,
)
_APPEARANCE_SKIN_TONE_RE = re.compile(
    r"\b((?:very\s+)?(?:pale|fair|light|ivory|porcelain|olive|tan|tanned|warm(?:\s+golden)?|"
    r"golden|amber|caramel|medium(?:\s+brown)?|light\s+brown|warm\s+brown|deep\s+brown|"
    r"dark\s+brown|rich\s+brown|rich\s+dark|mahogany|ebony|bronze|copper|dark)\s+"
    r"(?:skin|complexion))\b",
    re.IGNORECASE,
)


def _infer_cast_skin_tone(manifest: Manifest) -> str | None:
    """Return a consistent skin-tone phrase when a solo lead or uniform cast defines one."""
    chars = (
        list(manifest.characters.values())
        if manifest.characters
        else ([manifest.character] if manifest.character.appearance else [])
    )
    if not chars:
        return None
    extracted: list[str] = []
    for char in chars:
        match = _APPEARANCE_SKIN_TONE_RE.search(char.appearance or "")
        if match:
            extracted.append(" ".join(match.group(1).lower().split()))
    if not extracted:
        return None
    if len(chars) == 1 or len(set(extracted)) == 1:
        return extracted[0]
    return None


_EXPLICIT_BG_ACTIVITY_RE = re.compile(
    r"\b(?:traffic|cars?|vehicles?|crowd|pedestrians?|passers?by|dancers?|onlookers?)\b"
    r"[^.;\n]{0,40}\b(?:passing|walking|moving|driving|dancing|streaming|cheering|behind)\b"
    r"|\b(?:passing|moving|driving|walking|dancing|cheering)\s+"
    r"(?:traffic|cars?|vehicles?|crowd|pedestrians?|dancers?|figures?)\b",
    re.IGNORECASE,
)
_LIPSYNC_TRAVEL_MOTION_RE = re.compile(
    r"\b(?:"
    r"doll(?:y|ies|ying)|push[\s-]+in|pull[\s-]+back|pullback|"
    r"crane\s+(?:up|down|rise|rises|rising|tilt|tilts|arc|move|moves|back|forward)|"
    r"tracking\s+(?:shot|camera|move|glide|along)|"
    r"(?:(?:smooth|slow|steady|gentle|subtle|gradual|slight|creeping|continuous|weighted|"
    r"elastic|fluid|delicate|faint|minimal|small|lifting|lateral|backward|forward|"
    r"upward|downward)\s+){1,3}"
    r"(?:track|glide|drift(?!\s+of\b)|retreat|arc|orbit|pan|creep|push|pull|truck|pedestal|"
    r"strafe)|"
    r"(?:camera|lens)\s+(?:[a-z]+ly\s+)?(?:tracks?|trucks?|pedestals?|strafes?|glides?|drifts?|"
    r"creeps?|lifts?|rises?|pans?|arcs?|orbits?|moves?|follows?|retreats?|"
    r"backs?\s+(?:away|up|out)|pulls?\s+back|pushes?\s+in|swings?|sweeps?)|"
    r"steadicam|handheld\s+(?:follow|track|walk|drift)|"
    r"walks?|walking|strides?|striding|mid[\s-]+stride|runs?|running|jogs?|jogging|"
    r"strolls?|strolling|marches?|marching|paces?|pacing|descends?|descending|"
    r"ascends?|ascending|retreats?|retreating|backs?\s+(?:away|up|out)|"
    r"backing\s+(?:away|up|out)|advances?|advancing|approaches?|approaching|"
    r"strafes?|strafing|rounds?\s+(?:the\s+)?corner|"
    r"steps?\s+(?:forward|backward|back|down|up|onto|off|across|through|into|out)|"
    r"stepping\s+(?:forward|backward|back|down|up|onto|off|across|through|into|out)"
    r")\b",
    re.IGNORECASE,
)


_TRAVEL_NEGATION_WORDS = frozenset(
    {"no", "not", "never", "without", "avoid", "avoiding", "zero", "nor", "instead"}
)
_TRAVEL_SCOPE_BREAK_WORDS = frozenset(
    {"as", "while", "when", "but", "then", "and", "until", "before", "after", "once", "so"}
)
# Non-subject motion such as "mascara runs", "rain gently runs down the glass", "dust slowly
# drifts", or "darkness descends". Only optional adverbs (never pronouns like "he"/"she") may
# stand between the non-subject noun and the verb so "through the mist he walks" still counts as
# subject locomotion.
_NON_SUBJECT_TRAVEL_RE = re.compile(
    r"\b(?:rain|raindrops?|tears?|mascara|water|sweat|wax|paint|ink|darkness|night|dusk|"
    r"fog|mist|smoke|haze|snow|dust|clouds?|ash|sparks?|embers?|petals?|leaves|light|"
    r"shadows?|silence|curtains?|gaze|eyes?)\s+(?:(?:[a-z]+ly|still|just)\s+){0,2}$",
    re.IGNORECASE,
)


_TRANSITIVE_RUN_FOLLOW_RE = re.compile(
    r"^\s+(?:his|her|their|its|a|an|the|one(?:'s)?|both)?\s*"
    r"(?:hands?|fingers?|fingertips?|thumb|thumbs|palm|palms|eyes?|gaze|"
    r"bow|pick|brush|chalk|pen|pencil|comb|blade|tongue)\b",
    re.IGNORECASE,
)
# Attributive "-ing" modifiers describing a musical/ambient quality rather than subject
# locomotion ("in steady marching rhythm", "to a walking bassline", "beside running water").
_ATTRIBUTIVE_PARTICIPLE_NOUN_RE = re.compile(
    r"^\s+(?:rhythm|beat|beats|tempo|cadence|groove|pulse|bass|bassline|snare|drum|drums|"
    r"band|tune|melody|meter|pace|order|light|lights|water|commentary|mascara|makeup)\b",
    re.IGNORECASE,
)


def _is_transitive_run_gesture(text: str, match: re.Match[str]) -> bool:
    """True for idiomatic gestures like 'runs his fingers along the neck' (not locomotion)."""
    first_word = match.group(0).split()[0].lower()
    if first_word not in {"run", "runs", "running"}:
        return False
    return bool(_TRANSITIVE_RUN_FOLLOW_RE.match(text[match.end() :]))


def _is_attributive_participle_modifier(text: str, match: re.Match[str]) -> bool:
    """True for attributive '-ing' modifiers like 'marching rhythm' or 'walking bassline'."""
    tok = match.group(0).strip().lower()
    if " " in tok or not tok.endswith("ing"):
        return False
    return bool(_ATTRIBUTIVE_PARTICIPLE_NOUN_RE.match(text[match.end() :]))


def has_camera_or_subject_travel(motion_text: str) -> bool:
    """True when ``motion_text`` requests camera travel or subject locomotion.

    Negated requests ("no dolly", "never walking", "without stepping forward"), idiomatic hand
    gestures ("runs his fingers along the fretboard"), attributive musical/ambient modifiers
    ("marching rhythm", "walking bassline"), and non-subject motion ("mascara runs",
    "darkness descends") do not count as travel.
    """
    if not motion_text:
        return False
    for match in _LIPSYNC_TRAVEL_MOTION_RE.finditer(motion_text):
        prefix = motion_text[max(0, match.start() - 48) : match.start()]
        clause = re.split(r"[.!?;:\n]", prefix)[-1]
        # Negation scope: at most 4 words back, never across a clause connector ("with no
        # hesitation as she walks" still walks; "no camera retreat or dolly" negates both moves).
        scope: list[str] = []
        for word in reversed(re.findall(r"[a-z]+", clause.lower())[-4:]):
            if word in _TRAVEL_SCOPE_BREAK_WORDS:
                break
            scope.append(word)
        if any(w in _TRAVEL_NEGATION_WORDS for w in scope):
            continue
        if _NON_SUBJECT_TRAVEL_RE.search(clause):
            continue
        if _is_transitive_run_gesture(motion_text, match):
            continue
        if _is_attributive_participle_modifier(motion_text, match):
            continue
        return True
    return False


_STATIONARY_CAMERA_TRAVEL_RE = re.compile(
    r"\b(?:"
    r"(?:(?:the|a|an)\s+)?"
    r"(?:(?:tracking|handheld|gimbal|steadicam|crane|dolly|orbiting|panning|tilting|"
    r"moving|gliding|sweeping|slow|gentle|smooth|low[\s-]+angle|high[\s-]+angle)\s+){0,2}"
    r"(?:camera|lens)\s+(?:(?:slowly|gently|smoothly|gradually|steadily|slightly|briskly|"
    r"energetically|dynamically)\s+)?"
    r"(?:zooms?(?:\s+(?:in|out))?|pushes?\s+in|pulls?\s+(?:back|out)|"
    r"retreats?|backs?\s+(?:away|up|out)|"
    r"trucks?(?:\s+(?:left|right))?|pedestals?(?:\s+(?:up|down))?|strafes?(?:\s+(?:left|right))?|"
    r"dollies(?:\s+(?:in|out|back|forward))?|dolly(?:\s+(?:in|out|back|forward))?|"
    r"pans?(?:\s+(?:left|right|across))?|tilts?(?:\s+(?:up|down))?|"
    r"orbits?(?:\s+(?:left|right|around))?|arcs?(?:\s+(?:left|right|around))?|"
    r"tracks?(?:\s+(?:along|with|forward|backward|left|right))?|"
    r"glides?(?:\s+(?:forward|backward|left|right|across))?|"
    r"creeps?(?:\s+(?:in|inward|forward|back))?|"
    r"drifts?(?:\s+(?:left|right|forward|back|in|out|upward|downward|inward|outward))?|"
    r"moves?(?:\s+(?:in|out|forward|back|left|right|around))?|"
    r"rises?|descends?|swoops?|sweeps?|follows?|circles?)"
    r"(?:\s+(?:left|right|around|in|out|back|backward|forward|along|up|down|across|away|"
    r"slowly|gently|smoothly|steadily|gradually|low\s+and\s+slow|"
    r"ahead\s+of\s+(?:him|her|them|the\s+singer|the\s+subject)|"
    r"toward\s+(?:him|her|them|the\s+singer|the\s+subject|the\s+lens|the\s+camera))){0,2}|"
    r"(?:(?:the|a|an)\s+)?"
    r"(?:(?:slow|gentle|subtle|smooth|gradual|steady|rapid|fast|quick|tight|slight|creeping|"
    r"dramatic|sweeping|continuous|energetic|kinetic|weighted|elastic|fluid|delicate|faint|"
    r"minimal|small|lateral|forward|backward|upward|downward|"
    r"low[\s-]+angle|high[\s-]+angle|hero|lifting)\s+){1,3}"
    r"(?:push[\s-]?in|pull[\s-]?(?:back|out)|zoom(?:[\s-]?(?:in|out))?|"
    r"dolly(?:\s+(?:in|out|back|forward|shot|move|glide|push|pull))?|"
    r"pan(?:ning)?(?:\s+(?:left|right|across))?|tilt(?:ing)?(?:\s+(?:up|down))?|"
    r"orbit(?:ing)?(?:\s+(?:left|right|around))?|arc(?:ing)?|"
    r"crane(?:\s+(?:up|down|rise|rises|rising|tilt|tilts|shot|move|glide))?|"
    r"track(?:ing)?(?:\s+(?:shot|glide|move|along))?|truck(?:ing)?|pedestal(?:ing)?|"
    r"straf(?:e|ing)|glide|drift(?!\s+of\b)|retreat|approach|"
    r"gimbal(?:\s+(?:shot|move|glide))?|"
    r"handheld(?:\s+(?:follow|track|walk|drift|sway|bounce|camera|shot))?)"
    r"(?:\s+(?:left|right|around|in|out|back|backward|forward|along|up|down|upward|downward|"
    r"inward|outward|sideways|across|away|"
    r"slowly|gently|smoothly|steadily|gradually|low\s+and\s+slow|"
    r"ahead\s+of\s+(?:him|her|them|the\s+singer|the\s+subject)|"
    r"toward\s+(?:him|her|them|the\s+singer|the\s+subject|the\s+lens|the\s+camera))){0,2}|"
    r"push[\s-]?in|pull[\s-]?(?:back|out)|pullback|zoom[\s-]?(?:in|out)|"
    r"doll(?:y|ies|ying)(?:\s+(?:in|out|back|forward|shot|move|glide))?|"
    r"tracking\s+(?:shot|camera|move|glide|along)|"
    r"panning\s+(?:shot|camera)|tilting\s+(?:shot|camera)|orbiting\s+(?:camera|shot)|"
    r"crane\s+(?:shot|up|down|rise|rises|rising|tilt|tilts|arc|move|moves|back|forward)|"
    r"whip[\s-]?pan|rack[\s-]?zoom|crash[\s-]?zoom|"
    r"steadicam(?:\s+(?:follow|track|shot|glide))?|"
    r"handheld\s+(?:follow|track|walk|drift|sway|camera|shot)"
    r")\b",
    re.IGNORECASE,
)
_STATIONARY_RESIDUAL_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "slow",
        "slowly",
        "gentle",
        "gently",
        "smooth",
        "smoothly",
        "quick",
        "quickly",
        "low",
        "high",
        "and",
        "with",
        "left",
        "right",
        "up",
        "down",
        "in",
        "out",
        "forward",
        "back",
        "backward",
        "across",
        "around",
        "toward",
        "towards",
        "him",
        "her",
        "them",
        "lateral",
        "hero",
        "angle",
        "glide",
        "glides",
        "gliding",
        "drift",
        "drifts",
        "drifting",
        "pan",
        "pans",
        "panning",
        "tilt",
        "tilts",
        "tilting",
        "frame",
        "held",
        "camera",
        "near",
        "nearly",
        "weighted",
        "subtle",
        "subtly",
        "gradual",
        "gradually",
        "steady",
        "steadily",
        "slight",
        "slightly",
        "faint",
        "faintly",
        "barely",
        "elastic",
        "fluid",
        "continuous",
        "upward",
        "downward",
        "inward",
        "outward",
        "sideways",
    }
)
_STATIONARY_TRAILING_CAM_CLAUSE_RE = re.compile(
    r"(?:,\s*|\s+)(?:while|as)\s+"
    r"(?:(?:the|a)\s+)?(?:(?:slow|gentle|smooth|handheld|tracking|gimbal|steadicam)\s+)?"
    r"(?:camera|lens)\b[^.!?;]*[.!?]?\s*$",
    re.IGNORECASE,
)
# A stripped camera phrase that ended in a directional preposition ("pan across", "glides
# along") leaves its object behind ("the crowd"); keep it attached as "held frame on <object>".
_STATIONARY_DIRECTIONAL_TAIL_RE = re.compile(
    r"\b(?:across|along|around|over|through|past)$",
    re.IGNORECASE,
)
_STATIONARY_LEADING_CAM_CONNECTOR_RE = re.compile(
    r"^(?P<cam>[^.!?;]{1,120}?)\s+(?P<conn>as|while)\s+(?P<rest>.+)$",
    re.IGNORECASE,
)
_LOCOMOTION_STOP_FOLLOW = (
    r"and|or|but|as|while|with|without|singing|rapping|delivering|looking|holding|nodding|"
    r"leaning|breathing|tilting|glancing|smiling|frowning|gazing|keeping|carrying|gripping|"
    r"lifting|dropping|turning|moving|swaying|belting|whispering|shouting|staring|blinking|"
    r"pressing|raising|lowering|opening|closing|tapping|snapping|clapping|playing"
)
_LOCOMOTION_DIR_TAIL = (
    r"(?:\s+(?:slowly|gently|briskly|steadily|quickly|confidently|purposefully|casually))?"
    r"(?:\s+(?:forward|backward|back|ahead|away|along|down|up|across|through|"
    r"toward|towards|into|onto|out\s+of|around|past|between)"
    r"(?:\s+(?:(?:the|a|an|his|her|their)\s+"
    r"(?:(?!(?:" + _LOCOMOTION_STOP_FOLLOW + r")\b)[a-z]+(?:-[a-z]+)?"
    r"(?:\s+(?!(?:" + _LOCOMOTION_STOP_FOLLOW + r")\b)[a-z]+(?:-[a-z]+)?){0,2})"
    r"|him|her|them|camera|lens))?){0,2}"
)
_STATIONARY_LOCOMOTION_RE = re.compile(
    r"\b(?:"
    r"walks?|walking|strides?|striding|mid[\s-]+stride|runs?|running|jogs?|jogging|"
    r"strolls?|strolling|marches?|marching|paces?|pacing|descends?|descending|"
    r"ascends?|ascending|retreats?|retreating|backs?\s+(?:away|up|out)|"
    r"backing\s+(?:away|up|out)|advances?|advancing|approaches?|approaching|"
    r"strafes?|strafing|rounds?\s+(?:the\s+)?corner|"
    r"steps?\s+(?:forward|backward|back|down|up|onto|off|across|through|into|out)|"
    r"stepping\s+(?:forward|backward|back|down|up|onto|off|across|through|into|out)|"
    r"(?:crosses?|crossing)\s+(?:the\s+)?"
    r"(?:room|street|hall|hallway|corridor|stage|floor|bridge|plaza|alley|courtyard)"
    r")" + _LOCOMOTION_DIR_TAIL + r"\b",
    re.IGNORECASE,
)
_STATIONARY_DEFAULT_MOTION = (
    "Held frame on the singer performing with natural head movement, engaged eyes matching "
    "the song's mood, and subtle breathing."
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


def _has_active_unnegated_camera_move(text: str) -> bool:
    for match in _ACTIVE_CAMERA_MOVE_RE.finditer(text):
        if _is_negated_travel_span(text, match.start()):
            continue
        prefix = text[max(0, match.start() - 48) : match.start()]
        clause = re.split(r"[.!?;:\n]", prefix)[-1]
        if _NON_SUBJECT_TRAVEL_RE.search(clause):
            continue
        return True
    return False


def _is_pure_camera_fragment(text: str) -> bool:
    """True when ``text`` contains only camera-travel and modifier words once travel is stripped."""
    stripped = _STATIONARY_CAMERA_TRAVEL_RE.sub("", text)
    tokens = [tok.lower() for tok in re.findall(r"[A-Za-z]+", stripped)]
    content = [tok for tok in tokens if tok not in _STATIONARY_RESIDUAL_WORDS]
    return len(content) == 0


_STATIONARY_CAMERA_SUBJECT_SENTENCE_RE = re.compile(
    r"^(?:(?:the|a|an)\s+)?"
    r"(?:(?:tracking|handheld|gimbal|steadicam|crane|dolly|orbiting|panning|tilting|"
    r"moving|gliding|sweeping|slow|gentle|smooth|low[\s-]+angle|high[\s-]+angle)\s+){0,2}"
    r"(?:camera|lens)\b",
    re.IGNORECASE,
)


def _strip_camera_travel_from_segment(segment: str) -> str:
    """Cleanly strip camera-travel phrases from one sentence/semicolon segment."""
    seg = segment.strip()
    if not seg:
        return ""
    if not _STATIONARY_CAMERA_TRAVEL_RE.search(seg) and not _has_active_unnegated_camera_move(seg):
        return seg
    # Preserve explicitly negated camera phrasing ("no camera movement", "without dolly move").
    matches = list(_STATIONARY_CAMERA_TRAVEL_RE.finditer(seg))
    if matches and all(_is_negated_travel_span(seg, m.start()) for m in matches):
        return seg
    # 1. Whole segment is purely a camera move ("Slow lateral dolly glide right.")
    #    or a camera-subject sentence without an "as/while" performer clause
    #    ("The handheld camera bounces subtly.").
    if _is_pure_camera_fragment(seg):
        return ""
    # 2. Leading camera move connected via "as/while" to performer action:
    #    "Slow dolly push-in as Maya strides..." -> "Held frame as Maya strides..."
    lead_m = _STATIONARY_LEADING_CAM_CONNECTOR_RE.match(seg)
    if lead_m and (
        _is_pure_camera_fragment(lead_m.group("cam"))
        or _STATIONARY_CAMERA_SUBJECT_SENTENCE_RE.match(lead_m.group("cam").strip())
    ):
        return f"Held frame {lead_m.group('conn').lower()} {lead_m.group('rest').strip()}"
    if _STATIONARY_CAMERA_SUBJECT_SENTENCE_RE.match(seg):
        return ""
    # 3. Trailing "while/as the camera ..." sub-clause: drop cleanly.
    seg_no_trail = _STATIONARY_TRAILING_CAM_CLAUSE_RE.sub("", seg).strip(" ,;:-")
    if (
        seg_no_trail
        and seg_no_trail != seg
        and not _STATIONARY_CAMERA_TRAVEL_RE.search(seg_no_trail)
    ):
        return seg_no_trail + ("." if seg.endswith(".") and not seg_no_trail.endswith(".") else "")

    # 4. Fallback inline substitution for any remaining unnegated camera phrase.
    def _sub_camera(match: re.Match[str]) -> str:
        if _is_negated_travel_span(seg, match.start()):
            return match.group(0)
        held = "Held frame" if match.group(0)[0].isupper() else "held frame"
        following = seg[match.end() :].lstrip()
        if _STATIONARY_DIRECTIONAL_TAIL_RE.search(match.group(0)) and following[:1].isalpha():
            return f"{held} on"
        return held

    replaced = _STATIONARY_CAMERA_TRAVEL_RE.sub(_sub_camera, seg)
    if _is_pure_camera_fragment(replaced):
        return ""
    return replaced


def constrain_stationary_lipsync_motion(motion_text: str) -> str:
    """Constrain a lip-sync motion prompt for profiles with ``supports_camera_motion=False``.

    Strips active camera travel (pan, dolly, crane, tracking, orbit, zoom, push/pull) and
    subject locomotion (walking, striding, running, stepping, crossing) while preserving
    expressive vocal performance, breathing, gaze, and non-subject ambient cues.
    """
    cleaned = (motion_text or "").strip()
    if not cleaned:
        return _STATIONARY_DEFAULT_MOTION
    if not has_camera_or_subject_travel(cleaned) and not _has_active_unnegated_camera_move(cleaned):
        return cleaned

    # Process sentence and semicolon clauses independently so pure camera sentences drop cleanly
    # instead of leaving fragments like "Slow held frame glide right" or "The held frame gently".
    raw_segments = re.split(r"(?<=[.!?])\s+|;\s*", cleaned)
    kept_segments: list[str] = []
    for seg in raw_segments:
        processed = _strip_camera_travel_from_segment(seg)
        if processed:
            kept_segments.append(processed.rstrip(" ;"))
    updated = " ".join(s if s.endswith((".", "!", "?")) else f"{s}." for s in kept_segments).strip()

    inserted_poise_detail = False

    def _sub_locomotion(match: re.Match[str]) -> str:
        nonlocal inserted_poise_detail
        if _is_negated_travel_span(updated, match.start()):
            return match.group(0)
        prefix = updated[max(0, match.start() - 48) : match.start()]
        clause = re.split(r"[.!?;:\n]", prefix)[-1]
        if _NON_SUBJECT_TRAVEL_RE.search(clause):
            return match.group(0)
        if _is_transitive_run_gesture(updated, match):
            return match.group(0)
        if _is_attributive_participle_modifier(updated, match):
            return match.group(0)
        raw_tok = match.group(0)
        first_word = raw_tok.split()[0].lower()
        is_participle = first_word.endswith("ing") or first_word.startswith("mid")
        already_has_detail = (
            inserted_poise_detail
            or "subtle breathing" in updated.lower()
            or "natural head movement" in updated.lower()
        )
        if already_has_detail:
            repl = "remaining poised in place" if is_participle else "remains poised in place"
        else:
            inserted_poise_detail = True
            repl = (
                "remaining poised in place with subtle breathing and natural head movement"
                if is_participle
                else "remains poised in place with subtle breathing and natural head movement"
            )
        # "walks toward the camera singing" -> "... head movement, singing".
        if re.match(r"\s+[A-Za-z]+ing\b", updated[match.end() :]):
            repl += ","
        return repl.capitalize() if raw_tok[0].isupper() else repl

    updated = _STATIONARY_LOCOMOTION_RE.sub(_sub_locomotion, updated)
    # Drop manner adverbs orphaned by the locomotion swap ("... head movement slowly, she sings").
    updated = re.sub(
        r"(natural head movement|poised in place)\s+(?:slowly|gently|quickly|briskly|steadily|"
        r"confidently|purposefully|casually|forward|away|ahead)\b",
        r"\1",
        updated,
        flags=re.IGNORECASE,
    )
    # Collapse redundant held-frame repetitions and tidy punctuation.
    updated = re.sub(
        r"\b(?:(?:a|an|the)\s+)?held\s+frame"
        r"(?:(?:\s*,\s*|\s+(?:(?:and|with)\s+)?)held\s+frame)+\b",
        lambda m: "Held frame" if m.group(0)[0].isupper() else "held frame",
        updated,
        flags=re.IGNORECASE,
    )
    updated = re.sub(r"\s*,\s*,+", ", ", updated)
    updated = re.sub(r"\s+([,;:!?]|\.(?!\.\.))", r"\1", updated)
    updated = re.sub(r"\s{2,}", " ", updated).strip()
    if not updated or len(updated) < 12:
        return _STATIONARY_DEFAULT_MOTION
    if not is_static_camera_motion_prompt(updated) and "held frame" not in updated.lower():
        sep = "" if updated.endswith((".", "!", "?")) else "."
        low_updated = updated.lower()
        if "subtle breathing" in low_updated or "natural head movement" in low_updated:
            updated = f"{updated}{sep} Held frame."
        else:
            updated = f"{updated}{sep} Held frame with natural head movement and subtle breathing."
    if has_camera_or_subject_travel(updated) or _has_active_unnegated_camera_move(updated):
        return _STATIONARY_DEFAULT_MOTION
    return updated


def strict_background_lock_for(motion_text: str) -> str:
    """Strict drift-retry lock that never freezes a shot that requests camera/subject travel."""
    if has_camera_or_subject_travel(motion_text):
        return LIPSYNC_STRICT_MOVING_BACKGROUND_LOCK
    return LIPSYNC_STRICT_BACKGROUND_LOCK


def format_lyrics_for_motion_prompt(raw_lyrics: str) -> str:
    """Format shot lyrics for prompt-reading lip-sync workflows with natural pause ellipses.

    Converts explicit phrase boundaries (newlines or whitespace-delimited ``' / '`` line
    separators) into ``' ... '`` breath pauses so generative models pace vocal delivery
    naturally across phrases instead of rushing uninterrupted, while preserving inline slashes
    such as ``'24/7'`` and avoiding duplicate ellipses.
    """
    normalized = raw_lyrics.replace('"', "'")
    chunks = [
        " ".join(part.split())
        for part in re.split(r"(?:\r?\n+|\s+/\s+)", normalized)
        if part.strip()
    ]
    if not chunks:
        return ""
    out = chunks[0]
    for chunk in chunks[1:]:
        if out.endswith(("...", "…")) or chunk.startswith(("...", "…")):
            out = f"{out} {chunk}"
        else:
            out = f"{out} ... {chunk}"
    return out


_SOMBER_VOCAL_MOOD_RE = re.compile(
    r"\b(?:somber|sombre|grave|solemn|grief|grieving|mournful|mourning|tragic|tragedy|"
    r"melanchol(?:y|ic)|sorrow(?:ful)?|bleak|grim|haunt(?:ed|ing)|despair|desolate|"
    r"anguish(?:ed)?|heartbreak|heartbroken|funeral|dirge|doom|urgent|urgency|siege|"
    r"defiant|defiance|furious|fury|angry|anger|rage|bitter|stern|resolute|stoic|"
    r"restrained|restraint|weariness|weary|pressurized|interrogative|foreboding|"
    r"menacing|ominous|brooding|tense|tension)\b",
    re.IGNORECASE,
)
_UPBEAT_VOCAL_MOOD_RE = re.compile(
    r"\b(?:joy(?:ful|ous)?|happy|happiness|cheerful|playful|euphoric|euphoria|"
    r"celebrat(?:ory|ing|ion)|upbeat|comedic|comedy|funny|humorous|tongue[\s-]in[\s-]cheek|"
    r"whimsical|bubblegum|giddy|bubbly|radiant|sunny|bliss(?:ful)?|flirtatious|cheeky|"
    r"mischievous|elated|ecstatic|festive|jubilant|carefree|laughing|smiling|smile|grin)\b",
    re.IGNORECASE,
)
_EXPLICIT_SMILE_REQUEST_RE = re.compile(
    r"\b(?:smiles?|smiling|grins?|grinning|smirks?|smirking|laughs?|laughing|chuckles?|beaming)\b",
    re.IGNORECASE,
)
SOMBER_LIPSYNC_NEGATIVE_TERMS = "smiling, toothy grin, cheerful grin, laughing"


_MOOD_NEGATION_WORDS = frozenset({"no", "not", "without", "never", "avoid", "zero", "non"})


def _has_unnegated_mood_match(pattern: re.Pattern[str], text: str) -> bool:
    """True when ``pattern`` matches ``text`` outside a short local negation ("no smiling")."""
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 36) : match.start()]
        clause = re.split(r"[.,!?;:\n]", prefix)[-1]
        prev_words = re.findall(r"[a-z]+", clause.lower())[-3:]
        if not any(w in _MOOD_NEGATION_WORDS for w in prev_words):
            return True
    return False


def is_somber_vocal_mood(manifest: Manifest, shot: Shot) -> bool:
    """True when the shot's active section or song tone is unambiguously solemn, grave, or defiant.

    Checks the section's own emotion first so songs that shift from dark verses to euphoric
    choruses keep genuine joy in upbeat sections, and always yields when the shot explicitly asks
    for a smile or grin (while ignoring negated phrasing like "no smiling" or "without joy").
    """
    shot_text = f"{shot.still_prompt or ''} {shot.motion_prompt or ''}"
    if _has_unnegated_mood_match(_EXPLICIT_SMILE_REQUEST_RE, shot_text):
        return False
    bible = manifest.visual_bible
    beat = bible.find_section_beat(shot.section)
    section_emotion = (beat.emotion if beat is not None else "") or ""
    if section_emotion.strip():
        if _has_unnegated_mood_match(_UPBEAT_VOCAL_MOOD_RE, section_emotion):
            return False
        if _SOMBER_VOCAL_MOOD_RE.search(section_emotion):
            return True
    tone = (bible.interpretation.tone if bible.interpretation is not None else "") or ""
    if tone.strip():
        if _has_unnegated_mood_match(_UPBEAT_VOCAL_MOOD_RE, tone):
            return False
        if _SOMBER_VOCAL_MOOD_RE.search(tone):
            return True
    return False


def _vocal_performance_cue(manifest: Manifest, shot: Shot) -> str:
    """Expressive musical singing/rapping physicality cue calibrated to prevent nervous jitter."""
    bible = manifest.visual_bible
    genre_context = f"{bible.style} {bible.camera_physics}"
    tight_or_calm = shot.framing is Framing.CLOSE_UP or shot.intensity < 0.55
    sustained_body = shot.duration >= 3.0 and shot.framing is not Framing.CLOSE_UP
    somber = is_somber_vocal_mood(manifest, shot)
    body_tail = (
        ", with natural breath pauses between phrases and subtle, grounded posture and hand life "
        "below the chin"
        if sustained_body
        else ""
    )
    if _RAP_DELIVERY_STYLE_RE.search(genre_context):
        if somber:
            if tight_or_calm:
                return (
                    "Vocal performance: deliver each bar with solemn, unsmiling focus, steady "
                    "eyes, crisp jaw articulation, and grounded, resolute shoulder poise"
                    f"{body_tail}."
                )
            return (
                "Vocal performance: deliver each bar with urgent, unsmiling rhythmic conviction, "
                "crisp head nods on the beat, focused brows, and grounded shoulder poise"
                f"{body_tail}."
            )
        if tight_or_calm:
            return (
                "Vocal performance: deliver each bar with focused rhythmic cadence, engaged brows "
                f"and eyes, crisp jaw articulation, and grounded, steady shoulder poise{body_tail}."
            )
        return (
            "Vocal performance: deliver each bar with expressive rhythmic energy, crisp head "
            f"nods on the beat, engaged brows and eyes, and grounded subtle shoulder rhythm"
            f"{body_tail}."
        )
    if _OPERATIC_DELIVERY_STYLE_RE.search(genre_context):
        return (
            "Vocal performance: sing with commanding operatic breath support, wide open-vowel "
            "jaw projection on sustained phrases, lifted chest and chin, and dramatic brow and "
            f"eye intensity with composed posture{body_tail}."
        )
    if somber:
        if shot.intensity >= 0.65 and shot.framing is not Framing.CLOSE_UP:
            return (
                "Vocal performance: sing with earnest, unsmiling emotional weight—visible breath "
                "lift, natural open-vowel jaw movement, steady intense eyes, and grounded "
                f"upper-body poise on the beat{body_tail}."
            )
        if shot.intensity >= 0.65:
            return (
                "Vocal performance: sing with earnest, unsmiling emotional weight—visible breath "
                "lift, natural open-vowel jaw movement, steady intense eyes, and composed, "
                "grounded head poise."
            )
        return (
            "Vocal performance: sing with quiet, unsmiling emotional restraint—visible breath "
            "intake, natural open-vowel phrasing, steady earnest eyes, and calm, grounded head "
            f"and shoulder poise{body_tail}."
        )
    if shot.intensity >= 0.65 and shot.framing is not Framing.CLOSE_UP:
        return (
            "Vocal performance: perform expressively as a singer with visible breath lift, full "
            "open-vowel jaw movement on sustained notes, emotive brows and eyes, and smooth "
            f"grounded upper-body phrasing on the beat{body_tail}."
        )
    if shot.intensity >= 0.65:
        return (
            "Vocal performance: perform expressively as a singer with visible breath lift, full "
            "open-vowel jaw movement on sustained notes, emotive brows and eyes, and composed, "
            "grounded head poise."
        )
    return (
        "Vocal performance: sing with genuine musical feeling—visible breath intake, natural "
        "open-vowel phrasing, emotive eyes and brows softening on melodic peaks, and calm, "
        f"grounded head and shoulder poise{body_tail}."
    )


def resolve_motion_intent(
    manifest: Manifest,
    shot: Shot,
    *,
    previz_attached: bool = False,
    supports_internal_cuts: bool = False,
    max_internal_cuts_per_sec: float = 0.5,
    supports_camera_motion: bool = True,
) -> MotionIntent:
    """Resolve every axis the motion prompt asserts, once, with explicit precedence.

    Clause gates in :func:`compose_motion_clauses` read only from this object so two clauses can
    never independently reach opposite conclusions (e.g. hard cuts vs a locked single take).
    """
    raw_still = (shot.still.prompt_override or shot.still_prompt).strip()
    motion_src = shot.video.prompt_override or shot.motion_prompt
    empty_lyrics_closed_mouth = (
        shot.type is ShotType.LIPSYNC
        and not (shot.lyrics or "").strip()
        and (is_closed_mouth_hum_motion(motion_src) or is_closed_mouth_hum_motion(raw_still))
    )
    if shot.video.prompt_override:
        raw_motion = scrub_freeze_words(strip_still_words(shot.video.prompt_override))
    else:
        visual_ctx_parts = [raw_still]
        for prop in manifest.visual_bible.resolve_props(shot.props):
            visual_ctx_parts.append(f"{prop.name} {prop.description}")
        for _, char, _ in manifest.visible_characters(shot):
            visual_ctx_parts.append(f"{char.name} {char.appearance}")
        visual_context = " ".join(part for part in visual_ctx_parts if part)
        sanitized = scrub_freeze_words(strip_still_words(shot.motion_prompt))
        sanitized = scrub_audio_arrangement_cues(sanitized, visual_context=visual_context)
        sanitized = scrub_emissive_eye_glitches(
            sanitized, visual_context=visual_context, style=manifest.visual_bible.style
        )
        if shot.type is ShotType.LIPSYNC and not empty_lyrics_closed_mouth:
            sanitized = scrub_lipsync_mouth_conflicts(sanitized)
        raw_motion = sanitized

    stationary_lipsync = not supports_camera_motion and shot.type is ShotType.LIPSYNC
    if stationary_lipsync:
        raw_motion = constrain_stationary_lipsync_motion(raw_motion)

    internal_cuts: tuple[SubCutBlock, ...] = ()
    if (
        supports_internal_cuts
        and shot.internal_cuts
        and shot.type is not ShotType.LIPSYNC
        and not shot.singers
    ):
        from mvdirector.planning.multicut import sanitize_internal_cuts

        internal_cuts = tuple(
            sanitize_internal_cuts(
                shot.internal_cuts,
                clip_duration=shot.duration,
                max_cuts_per_sec=max_internal_cuts_per_sec,
            )
        )
    cut_mode = CutMode.CUTS if (shot.allow_cuts or internal_cuts) else CutMode.SINGLE_TAKE

    if cut_mode is CutMode.CUTS:
        camera = CameraMotion.CUTS
    elif stationary_lipsync or is_static_camera_motion_prompt(raw_motion):
        camera = CameraMotion.LOCKED
    elif _ACTIVE_CAMERA_MOVE_RE.search(raw_motion):
        camera = CameraMotion.MOVING
    elif previz_attached:
        camera = CameraMotion.PREVIZ
    elif shot.type is ShotType.BROLL:
        camera = CameraMotion.DRIFT
    else:
        camera = CameraMotion.UNSPECIFIED

    non_facial_detail = shot.type is ShotType.PERFORMANCE and is_non_facial_detail_prompt(raw_still)
    if shot.type is ShotType.LIPSYNC and not empty_lyrics_closed_mouth:
        mouth = MouthState.SINGING
    elif empty_lyrics_closed_mouth or (
        shot.lock_mouth and shot.type.shows_singer and not non_facial_detail
    ):
        mouth = MouthState.CLOSED
    else:
        mouth = MouthState.FREE

    return MotionIntent(
        cut_mode=cut_mode,
        camera=camera,
        mouth=mouth,
        framing=effective_shot_framing(shot, raw_motion, secondary_text=raw_still),
        internal_cuts=internal_cuts,
        raw_motion=raw_motion,
        raw_still=raw_still,
    )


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
) -> tuple[MotionIntent, list[Clause]]:
    """Resolve the shot's motion intent and build its tagged prompt clauses (pre-finalize)."""
    intent = resolve_motion_intent(
        manifest,
        shot,
        previz_attached=previz_attached,
        supports_internal_cuts=supports_internal_cuts,
        max_internal_cuts_per_sec=max_internal_cuts_per_sec,
        supports_camera_motion=supports_camera_motion,
    )
    single_take = video_config.motion_single_take if video_config is not None else True
    no_subtitles = video_config.motion_no_subtitles if video_config is not None else True
    no_music = video_config.motion_no_music if video_config is not None else True
    include_lyrics = video_config.motion_include_lyrics if video_config is not None else False
    cuts = intent.cut_mode is CutMode.CUTS
    raw_motion = intent.raw_motion
    raw_still_text = intent.raw_still

    clauses: list[Clause] = []

    def add(text: str, source: str, **asserts: Enum) -> None:
        if text and text.strip():
            clauses.append(Clause(text, {Axis(k): v for k, v in asserts.items()}, source=source))

    if previz_attached:
        previz_surface = (
            "realistic textures and lighting"
            if is_realistic_style(manifest.visual_bible.style)
            else "the target visual style's textures and lighting"
        )
        add(
            "Use the previz reference video to define the pacing, camera angles, camera "
            f"movement, and framing, mapping {previz_surface} onto the scene.",
            "previz",
        )
        if shot.previz_mapping.strip():
            add(f"Stand-in mapping: {shot.previz_mapping.strip()}", "previz_mapping")
    if cuts:
        add(_montage_synopsis(manifest, [shot]), "montage_synopsis", cut_mode=CutMode.CUTS)
    if intent.internal_cuts:
        from mvdirector.planning.multicut import format_multicut_prompt

        add(
            format_multicut_prompt(list(intent.internal_cuts), base_motion_prompt=raw_motion),
            "multicut_block",
            cut_mode=CutMode.CUTS,
        )
    else:
        add(raw_motion, "planner_motion")
    if reference_notation == "tags":
        add("Animate starting from @image1.", "tag_anchor")
    human_vid_prop_names = (
        {
            role: _humanize_prop_label(raw_name, manifest.visual_bible.props)
            for role, raw_name in bound_prop_names.items()
        }
        if bound_prop_names is not None
        else None
    )
    video_ref_note = _video_reference_note(
        reference_notation,
        bound_references,
        prop_names=human_vid_prop_names,
        shows_performers=shot.type.shows_singer or bool(shot.characters),
    )
    if video_ref_note is not None:
        add(video_ref_note, "video_reference_note")
    if cuts:
        add(
            "Hard cuts between distinct camera angles within the clip while keeping the "
            "character, wardrobe, and location consistent across every cut.",
            "hard_cuts",
            cut_mode=CutMode.CUTS,
        )
    if intent.mouth is MouthState.SINGING:
        target_audio = (
            "in time with the vocal in @video1"
            if (has_audio_video and reference_notation == "tags")
            else "in time with the vocal"
        )
        singing = manifest.singing_characters(shot)
        visible = manifest.visible_characters(shot)
        if len(singing) >= 2:
            names = join_names(
                [_prompt_character_label(c, cid or "performer") for cid, c, _ in singing]
            )
            lead = f"Both {names}" if len(singing) == 2 else names
            sing_line = f"{lead} sing together with clear, natural mouth movement {target_audio}."
        elif len(singing) == 1 and len(visible) > 1:
            solo_id, solo_char, _ = singing[0]
            solo_label = _prompt_character_label(solo_char, solo_id or "The singer")
            listeners = [
                _prompt_character_label(c, cid or "performer")
                for cid, c, _ in visible
                if cid != solo_id
            ]
            listener_text = join_names(listeners)
            keep_verb = "keep" if len(listeners) > 1 else "keeps"
            react_verb = "react" if len(listeners) > 1 else "reacts"
            mouth_noun = "mouths" if len(listeners) > 1 else "mouth"
            sing_line = (
                f"{solo_label} sings with clear, natural mouth movement {target_audio} while "
                f"{listener_text} {keep_verb} {mouth_noun} gently closed (not singing) and "
                f"{react_verb} with natural silent presence (eyes tracking, subtle head tilt, "
                f"natural blinking, gentle breathing and posture shifts)."
            )
        elif len(singing) == 1 and len(manifest.characters) > 1 and singing[0][0] is not None:
            solo_id, solo_char, _ = singing[0]
            solo_label = _prompt_character_label(solo_char, solo_id or "The singer")
            sing_line = f"{solo_label} sings with clear, natural mouth movement {target_audio}."
        else:
            sing_line = f"The singer sings with clear, natural mouth movement {target_audio}."
        add(sing_line, "lipsync_singing", mouth=MouthState.SINGING)
        add(_vocal_performance_cue(manifest, shot), "vocal_performance_cue")
        lyrics = format_lyrics_for_motion_prompt(shot.lyrics)
        if include_lyrics and lyrics:
            add(f'The song lyrics are: "{lyrics}".', "lyrics")
        if (
            not cuts
            and "background lock:" not in raw_motion.lower()
            and not _EXPLICIT_BG_ACTIVITY_RE.search(f"{raw_still_text} {raw_motion}")
        ):
            if has_camera_or_subject_travel(raw_motion):
                add(
                    LIPSYNC_MOVING_SHOT_GUARD,
                    "lipsync_moving_shot_guard",
                    cut_mode=CutMode.SINGLE_TAKE,
                )
            else:
                add(
                    LIPSYNC_BACKGROUND_LOCK,
                    "lipsync_background_lock",
                    cut_mode=CutMode.SINGLE_TAKE,
                )
    elif intent.mouth is MouthState.CLOSED:
        if len(manifest.visible_characters(shot)) > 1:
            add(
                "Keep all subjects' mouths relaxed and closed throughout.",
                "lock_mouth",
                mouth=MouthState.CLOSED,
            )
        else:
            add(
                "Keep the subject's mouth relaxed and closed throughout.",
                "lock_mouth",
                mouth=MouthState.CLOSED,
            )
    if single_take and not cuts:
        framing = _FRAMING_LABEL[intent.framing]
        add(
            f"Maintain {framing} framing throughout. Single continuous shot, no cuts. "
            "Keep the opening frame's wardrobe, appearance, and focal props intact inside frame.",
            "single_take_framing",
            cut_mode=CutMode.SINGLE_TAKE,
            framing=intent.framing,
        )
    if not cuts and 0.0 < shot.duration <= 1.6:
        add(
            "Short clip: execute one single smooth, continuous movement with grounded timing.",
            "short_clip",
            cut_mode=CutMode.SINGLE_TAKE,
        )
    elif (
        not cuts
        and shot.duration > 1.6
        and shot.video_role is not VideoRole.DANCE_SEQUENCE
        and intent.camera is not CameraMotion.LOCKED
        and (shot.type.shows_singer or bool(shot.characters))
    ):
        add(
            "Single unbroken physical arc: commit to one steady direction, natural human weight, "
            "and calm grounded pacing from start to finish.",
            "physical_arc",
            cut_mode=CutMode.SINGLE_TAKE,
        )
    if intent.camera is CameraMotion.DRIFT:
        add(
            "Maintain a gentle, continuous camera drift from the very first frame so the scene "
            "stays visibly alive.",
            "broll_drift",
            camera=CameraMotion.DRIFT,
            cut_mode=CutMode.SINGLE_TAKE,
        )
    include_performer_notes = shot.type.shows_singer or bool(shot.characters)
    if (
        intent.camera is CameraMotion.LOCKED
        and "locked identically to the opening frame" not in raw_motion.lower()
    ):
        if include_performer_notes:
            locked_text = (
                "Keep focal length, camera distance, and subject framing locked identically to "
                "the opening frame throughout (keeping camera distance and lens framing steady), "
                "while animating clear, continuous in-scene motion (natural subject movement, "
                "subtle breathing or gaze shifts, shifting light or shadows, or swaying "
                "fabric) so the scene stays visibly alive."
            )
        else:
            locked_text = (
                "Keep focal length, camera distance, and framing locked identically to "
                "the opening frame throughout (keeping camera distance and lens framing steady), "
                "while animating clear, continuous ambient motion (shifting light, reflections, "
                "or shadows, swaying foliage or fabric, or gentle environmental movement) so the "
                "scene stays visibly alive."
            )
        add(
            locked_text,
            "locked_camera",
            camera=CameraMotion.LOCKED,
            cut_mode=CutMode.SINGLE_TAKE,
        )
    if no_subtitles and manifest.mode is not ProjectMode.MIX:
        add("No subtitles, no text.", "no_subtitles")
    if no_music:
        add("No music.", "no_music")
    if pin_character_details:
        for text in _pinned_motion_clauses(manifest, shot):
            add(text, "pinned_character")
    shot_style = _scoped_style(
        manifest,
        [shot],
        framing=intent.framing,
        strip_transitions=(single_take and not cuts),
        strip_camera_motion=(intent.camera is CameraMotion.LOCKED),
    )
    if shot_style:
        add(f"Style: {shot_style}.", "style")
    if shot.palette_mode is not None:
        add(_PALETTE_MODE_CUES[shot.palette_mode], "palette_mode")
    for text in _bible_constraint_clauses(
        manifest.visual_bible,
        extra_learned_rules=extra_learned_rules,
        include_performer_notes=include_performer_notes,
    ):
        add(text, "bible_constraint")
    return intent, clauses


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
) -> str:
    """Assemble the full motion prompt for video generation."""
    prompt_cue = _legacy_compat.composer_prompt_cue(prompt_cue, prompt_profile, is_motion=True)
    prompt_cue, reference_notation = _resolve_dialect(
        prompt_cue, reference_notation, dialect, is_motion=True
    )
    intent, clauses = compose_motion_clauses(
        manifest,
        shot,
        video_config=video_config,
        reference_notation=reference_notation,
        has_audio_video=has_audio_video,
        previz_attached=previz_attached,
        bound_references=bound_references,
        bound_prop_names=bound_prop_names,
        pin_character_details=pin_character_details,
        extra_learned_rules=extra_learned_rules,
        supports_internal_cuts=supports_internal_cuts,
        max_internal_cuts_per_sec=max_internal_cuts_per_sec,
        supports_camera_motion=supports_camera_motion,
    )
    for conflict in find_clause_conflicts(intent, clauses):
        log.warning("Motion prompt clause conflict on shot %s: %s", shot.id, conflict.describe())
    return _finalize_prompt(
        [c.text for c in clauses],
        style=manifest.visual_bible.style,
        prompt_cue=prompt_cue,
        youthful=_lead_is_youthful(manifest, shot),
    )


def _style_line(style: str, palette: str, lighting: str) -> str:
    labeled = [("Style", style), ("Palette", palette), ("Lighting", lighting)]
    return " ".join(f"{label}: {value.rstrip('.')}." for label, value in labeled if value)


_DRAFT_GRID_SLOT_LABELS = {
    "2x2": ("top-left", "top-right", "bottom-left", "bottom-right"),
    "3x2": (
        "top-left",
        "top-center",
        "top-right",
        "bottom-left",
        "bottom-center",
        "bottom-right",
    ),
}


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
    """Prompt for a per-section 2x2 or 3x2 storyboard contact sheet anchored to refs & plates."""
    bible = manifest.visual_bible
    parts: list[str] = []
    if layout == "2x2":
        parts.append(
            "Generate a single storyboard contact sheet with four equal widescreen panels in a "
            "2x2 grid separated by thin neutral gray dividers (Panel 1 top-left, Panel 2 "
            "top-right, Panel 3 bottom-left, Panel 4 bottom-right). Photorealistic live-action "
            "film frames in every panel; zero text, no panel numbers, no borders, no captions, "
            "no watermarks."
        )
    else:
        parts.append(
            "Generate a single storyboard contact sheet with six equal widescreen panels in a "
            "3x2 grid (3 columns across by 2 rows down) separated by thin neutral gray dividers "
            "(top row Panels 1-3 left to right; bottom row Panels 4-6 left to right). "
            "Photorealistic live-action film frames in every panel; zero text, no panel numbers, "
            "no borders, no captions, no watermarks."
        )
    ref_note = _still_reference_note(plate_attached, reference_notation, bound_references)
    if ref_note is not None:
        parts.append(ref_note)

    slot_labels = _DRAFT_GRID_SLOT_LABELS[layout]
    for idx, shot in enumerate(shots):
        slot_name = slot_labels[idx] if idx < len(slot_labels) else f"slot {idx + 1}"
        framing_label = _FRAMING_LABEL.get(shot.framing, "medium")
        raw = (shot.still.prompt_override or shot.still_prompt).strip()
        if shot.type.shows_singer:
            visible = manifest.visible_characters(shot)
            cast_bits: list[str] = []
            for cid, char, state_id in visible:
                label = char.name or cid or "performer"
                look = _look(
                    char,
                    state_id,
                    framing=shot.framing,
                    pin_details=pin_character_details,
                )
                cast_bits.append(f"{label} ({look})" if look else label)
            cast_note = f" Featuring: {'; '.join(cast_bits)}." if cast_bits else ""
        else:
            cast_note = " Empty atmospheric cutaway, no people."
        scene = bible.find_set(shot.setting)
        loc_note = (
            f" Location: {scene.name}."
            if (plate_attached and scene is not None)
            else (
                f" Setting: {scene.description}"
                if (scene is not None and scene.description)
                else ""
            )
        )
        parts.append(
            f"Panel {idx + 1} ({slot_name}, {framing_label} {shot.type.value}): "
            f"{_sentence(raw)}{cast_note}{loc_note}"
        )

    parts.append(_style_line(_scoped_style(manifest, shots), bible.palette, bible.lighting))
    return " ".join(part.strip() for part in parts if part.strip())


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
    """Multi-cut R2V motion prompt driving a single section render across ``shots``."""
    no_subtitles = video_config.motion_no_subtitles if video_config is not None else True
    no_music = video_config.motion_no_music if video_config is not None else True
    parts: list[str] = []
    if shots:
        parts.append(_montage_synopsis(manifest, shots))
    sub_descriptions = [
        scrub_freeze_words(
            strip_still_words(
                (s.video.prompt_override or s.motion_prompt or s.still_prompt).strip()
            )
        )
        or f"{_FRAMING_LABEL.get(s.framing, 'medium')} shot in {s.setting or 'the scene'}"
        for s in shots
    ]
    timeline = inject_multicut_timestamps(
        sub_descriptions, total_duration, beat_offsets=beat_offsets
    )
    if timeline:
        parts.append(timeline)
    if reference_notation == "tags":
        parts.append("Animate starting from @image1.")
    video_ref_note = _video_reference_note(reference_notation, bound_references)
    if video_ref_note is not None:
        parts.append(video_ref_note)
    parts.append(
        "Hard cuts between distinct camera angles within the clip while keeping the "
        "character, wardrobe, and location consistent across every cut."
    )
    if any(s.type is ShotType.LIPSYNC for s in shots):
        target_audio = (
            "in time with the vocal in @video1"
            if (has_audio_video and reference_notation == "tags")
            else "in time with the vocal"
        )
        parts.append(
            "During singing cuts, the singer sings with clear, natural mouth movement "
            f"{target_audio}."
        )
    if no_subtitles and manifest.mode is not ProjectMode.MIX:
        parts.append("No subtitles, no text.")
    if no_music:
        parts.append("No music.")
    grid_style = _scoped_style(manifest, shots)
    if grid_style:
        parts.append(f"Style: {grid_style}.")
    include_performer_notes = any(s.type.shows_singer or bool(s.characters) for s in shots)
    parts.extend(
        _bible_constraint_clauses(
            manifest.visual_bible,
            extra_learned_rules=extra_learned_rules,
            include_performer_notes=include_performer_notes,
        )
    )
    return _finalize_prompt(
        parts,
        style=manifest.visual_bible.style,
        prompt_cue=_legacy_compat.composer_prompt_cue(prompt_cue, prompt_profile, is_motion=True),
    )
