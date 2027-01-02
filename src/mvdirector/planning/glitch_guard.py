# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Two-layer AI video glitch guard: deterministic prompt linting + selective LLM rewrite.

Scans planned ``still_prompt`` and ``motion_prompt`` fields for well-documented image-to-video
and image-generation failure modes (unreliable 360/whip/crash camera moves, hidden single-take
cut words, eating/drinking/liquid physics, unrequested mirror reflections, violent shatters,
mid-clip morphs, lip-sync mouth obstructions, and short-clip multi-step action cramming).

Clean shots incur zero LLM calls. Only flagged shots are batched into a targeted LLM rewrite
request that explains the exact glitch risk and how to rewrite while preserving the story beat.

The same rewrite loop also repairs prose that disagrees with the shot's plan (``lint_shot_intent``):
lip-sync stills staged with the face hidden, and — when the planner self-reports
``PromptLabels`` — still framing or camera wording that the composer would read differently.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mvdirector.errors import LLMError, LLMUnavailableError
from mvdirector.llm import LLMClient, text_block
from mvdirector.llm.base import call_complete_json
from mvdirector.models import (
    FaceVisibilityMode,
    Framing,
    Manifest,
    MouthStateMode,
    Shot,
    ShotType,
    VisualBible,
    current_motion_facts,
    update_shot_spec,
)
from mvdirector.planning import prompts
from mvdirector.planning.prompt_intent import CameraMotion, MotionFactsReply, PromptLabels

log = logging.getLogger(__name__)

_NEGATION_WORDS = frozenset(
    {"no", "not", "never", "without", "avoid", "avoiding", "zero", "non", "nobody"}
)
_REWRITE_BATCH_SIZE = 8
_SHORT_CLIP_MAX_SECONDS = 4.0
_ULTRA_SHORT_CLIP_MAX_SECONDS = 1.5
_ULTRA_SHORT_SLOW_CAMERA_MAX_SECONDS = 1.2
_ULTRA_SHORT_MAX_WORDS = 30
_ULTRA_SHORT_MAX_SENTENCES = 2

_MIRROR_MOTIF_RE = re.compile(r"\bmirrors?\b", re.IGNORECASE)
_SEQUENCE_CHAIN_RE = re.compile(
    r"\b(?:then|next(?!\s+to\b)|after\s+that|finally|"
    r"before\s+(?:turning|walking|running|standing|sitting|opening|grabbing|leaving))\b",
    re.IGNORECASE,
)
_NEXT_DETERMINERS = frozenset(
    {"the", "a", "an", "this", "that", "his", "her", "their", "its", "my", "our", "your", "very"}
)
_THEN_PREPOSITIONS = frozenset({"back", "by", "until", "since", "from"})
_TEMPORAL_SPLIT_RE = re.compile(
    r"\b(?:"
    r"(?:within|in|during)\s+the\s+(?:first|second|opening|final|latter)\s+half"
    r"|(?:halfway|midway)\s+through"
    r"|mid[\s-]+clip"
    r"|(?:first|second)\s+half\s+of\s+the\s+(?:clip|shot)"
    r"|(?:the\s+(?:instant|moment)|as\s+soon\s+as)\s+(?:he|she|they|it|the\s+[a-z]+)"
    r")\b",
    re.IGNORECASE,
)
_SLOW_TRAVEL_CAMERA_RE = re.compile(
    r"\b(?:slow(?:ly)?|gradual(?:ly)?|lingering)\s+"
    r"(?:(?:steady|deliberate|smooth|gentle|continuous)\s+)?"
    r"(?:(?:forward|backward|lateral|upward|downward)\s+)?"
    r"(?:dolly|push[\s-]+in|pull[\s-]+back|pan|orbit|crane|track(?:ing)?|glide|zoom)\b",
    re.IGNORECASE,
)
_TIMESTAMP_BEAT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:-|–|to)\s*\d+(?:\.\d+)?\s*s\s*:",
    re.IGNORECASE,
)
_CAMERA_MOVE_AXIS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "push_in",
        re.compile(
            r"\b(?:push[\s-]+in|pushes?\s+in|dolly\s+(?:in|inward|forward)|"
            r"creep(?:s|ing)?\s+inward|zoom(?:s|ing)?\s+in)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "pull_back",
        re.compile(
            r"\b(?:pull-back|pullback|dolly\s+(?:out|back|backward|retreat)|"
            r"backward\s+dolly|dolly\s+pull[\s-]*back|zoom(?:s|ing)?\s+out|"
            r"(?:camera|lens)\s+(?:[a-z]+ly\s+)?(?:pulls?\s+back|retreats?|backs?\s+away))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "lateral_pan",
        re.compile(
            r"\b(?:lateral\s+(?:dolly|glide|track|tracking|pan|move)|"
            r"pan(?:s|ning)?\s+(?:left|right|across|slowly|gently|smoothly)|"
            r"sideways\s+(?:track|glide|dolly)|"
            r"(?:camera|lens)\s+(?:[a-z]+ly\s+)?(?:pans?|arcs?|orbits?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vertical_crane",
        re.compile(
            r"\b(?:crane\s+(?:up|down|rise|rises|rising|upward|downward|tilt|tilts|lifts?)|"
            r"cranes?\s+(?:[a-z]+ly\s+)?(?:up|down|upward|downward)|"
            r"(?:upward|downward)\s+(?:crane|camera)\s+(?:tilt|rise|lift|move)|"
            r"(?:camera|lens)\s+(?:[a-z]+ly\s+)?(?:tilts?|pedestals?|booms?)\s+"
            r"(?:up|down|upward|downward))\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class GlitchRule:
    """One deterministic prompt-lint rule describing a known AI video/image glitch trigger."""

    rule_id: str
    fields: tuple[Literal["still_prompt", "motion_prompt"], ...]
    pattern: re.Pattern[str]
    reason: str
    rewrite_guidance: str
    lipsync_only: bool = False
    non_lipsync_only: bool = False
    single_take_only: bool = False
    skip_if_mirror_motif: bool = False


@dataclass(frozen=True)
class GlitchFinding:
    """A concrete glitch trigger detected on a single shot's prompt."""

    shot_id: str
    field: Literal["still_prompt", "motion_prompt"]
    rule_id: str
    matched: str
    reason: str
    rewrite_guidance: str


@dataclass(frozen=True)
class GlitchGuardReport:
    """Summary returned by ``guard_manifest_glitches``."""

    findings: list[GlitchFinding]
    rewritten_shot_ids: list[str]
    remaining_findings: list[GlitchFinding]


GLITCH_RULES: tuple[GlitchRule, ...] = (
    GlitchRule(
        rule_id="unreliable_camera_move",
        fields=("motion_prompt",),
        pattern=re.compile(
            r"\b(?:"
            r"360[\s-]*(?:degree|deg)?\s*(?:orbit|spin|pan|rotation|circle)|"
            r"whip[\s-]*(?:pan|tilt|zoom)|"
            r"(?:crash|snap|hyper)[\s-]*zoom|"
            r"(?:vertigo|dolly)[\s-]*zoom|"
            r"(?:flies?|soars?|passes?|tracks?)\s+through\s+(?:a\s+|the\s+)?"
            r"(?:wall|walls|doorway|window|glass|mirror|ceiling|floor)"
            r")\b",
            re.IGNORECASE,
        ),
        reason=(
            "Extreme spins, whip/crash zooms, and pass-through camera moves reliably cause "
            "background melting, motion freeze, or involuntary cuts in video generation."
        ),
        rewrite_guidance=(
            "Replace with one physically coherent camera move (smooth push-in, pull-back, "
            "lateral tracking glide, or gentle arc <= 30 degrees) staying inside one continuous "
            "space."
        ),
    ),
    GlitchRule(
        rule_id="single_take_cut_cue",
        fields=("motion_prompt",),
        pattern=re.compile(
            r"\b(?:"
            r"(?:hard|smash|match|jump|flash|quick|rapid)\s+cuts?|"
            r"cuts?\s+(?:to|between|away\s+to|back\s+to)|"
            r"(?:cross[\s-]*)?dissolves?\s+to\b|"
            r"fades?\s+to\s+(?:black|white|another)|"
            r"(?:scene|frame|shot|image|clip|picture|view)\s+"
            r"(?:(?:slowly|gradually|softly|gently|smoothly)\s+)?"
            r"(?:dissolv(?:es?|ing)|fad(?:es?|ing))\s+(?:to|into|away|out)|"
            r"(?:she|he|they|singer|performer|vocalist|character|subject|figure|person|"
            r"man|woman|girl|boy|dancer|couple|duo|pair|body|silhouette|reflection)\s+"
            r"(?:(?:is|are|begins?\s+to|starts?\s+to|seems?\s+to)\s+)?"
            r"(?:(?:slowly|gradually|softly|gently|suddenly|completely|ghostly)\s+)?"
            r"(?:dissolv(?:es?|ing)|fad(?:es?|ing))\s+"
            r"(?:to|into|away|out\s+of\s+(?:view|sight|frame|existence)|"
            r"from\s+(?:view|sight|frame))|"
            r"(?:dissolv(?:es?|ing)|fad(?:es?|ing))\s+"
            r"(?:into\s+(?:thin\s+air|nothing(?:ness)?|emptiness|"
            r"another\s+(?:scene|shot|room|frame|location)|"
            r"the\s+next\s+(?:scene|shot|frame))|"
            r"away\s+(?:into\s+(?:thin\s+air|nothing(?:ness)?|emptiness)|"
            r"from\s+(?:the\s+)?(?:frame|camera|view|scene))|"
            r"out\s+of\s+(?:existence|the\s+frame|frame|sight))|"
            r"split[\s-]*screen|"
            r"montage|"
            r"time[\s-]*lapse"
            r")\b",
            re.IGNORECASE,
        ),
        reason=(
            "Cut, dissolve, fade-away, split-screen, montage, or time-lapse wording inside a "
            "single-take clip causes video models to insert abrupt mid-clip scene changes or "
            "supernatural vanishing artifacts."
        ),
        rewrite_guidance=(
            "Rewrite as one continuous unbroken real-time shot with physically grounded subject "
            "and camera motion and zero cuts, dissolves, fade-aways, or time jumps."
        ),
        single_take_only=True,
    ),
    GlitchRule(
        rule_id="eating_drinking_physics",
        fields=("still_prompt", "motion_prompt"),
        pattern=re.compile(
            r"\b(?:"
            r"(?:eats?|eating)\s+(?:(?:a|an|the)\s+)?"
            r"(?:food|meal|bread|cake|fruit|apple|soup|noodles|ramen|dinner|lunch|breakfast|"
            r"snack|sandwich|pizza|burger|pasta|rice)|"
            r"eating\s+(?:from\s+(?:a|the)\s+(?:bowl|plate)|with\s+(?:a\s+)?(?:fork|spoon|chopsticks))|"
            r"(?:bites?|biting)\s+into|"
            r"chews?|chewing|"
            r"(?:sips?|sipping|drinks?|drinking)\s+(?:from|coffee|tea|wine|water|"
            r"a\s+drink|the\s+drink|champagne|whiskey|bourbon)|"
            r"takes?\s+a\s+(?:bite|sip|drink)|"
            r"gulps?|gulping|"
            r"pours?\s+(?:liquid|water|wine|coffee|tea|champagne|whiskey|bourbon|milk|juice)"
            r"\s+into"
            r")\b",
            re.IGNORECASE,
        ),
        reason=(
            "Eating, sipping near the mouth, and pouring liquids reliably produce fused cups or "
            "utensils, warped mouths, extra fingers, and broken liquid physics."
        ),
        rewrite_guidance=(
            "Stage the cup, glass, or plate held naturally at chest/table height or resting nearby "
            "with rising steam and expressive acting instead of mid-bite, sipping, or pouring."
        ),
    ),
    GlitchRule(
        rule_id="mirror_reflection_drift",
        fields=("still_prompt", "motion_prompt"),
        pattern=re.compile(
            r"\b(?:"
            r"in\s+the\s+mirror|"
            r"into\s+(?:a|the)\s+mirror|"
            r"mirror\s+reflection|"
            r"reflection\s+in\s+(?:a|the)\s+(?:mirror|glass|window)\s+"
            r"(?:stares?|looks?|gazes?|smiles?|sings?|turns?)|"
            r"(?:looking|gazing|staring)\s+(?:at|into)\s+(?:a|the)\s+mirror|"
            r"facing\s+(?:a|the)\s+mirror"
            r")\b",
            re.IGNORECASE,
        ),
        reason=(
            "Mirror reflections of human faces frequently drift out of sync or render a different "
            "person's face."
        ),
        rewrite_guidance=(
            "Stage the performer directly in three-quarter view, side profile, or clean window "
            "light without showing their face reflected in a mirror."
        ),
        skip_if_mirror_motif=True,
    ),
    GlitchRule(
        rule_id="violent_impact_shatter",
        fields=("motion_prompt",),
        pattern=re.compile(
            r"\b(?:"
            r"shatters?\s+into\s+(?:pieces|shards|fragments)|"
            r"explodes?\s+into|"
            r"smashes?\s+(?:through|into|to\s+pieces)|"
            r"crashes?\s+(?:through|into)|"
            r"violently\s+(?:collapses?|slams?|throws?|hits?)|"
            r"bursts?\s+into\s+flames"
            r")\b",
            re.IGNORECASE,
        ),
        reason=(
            "Abrupt violent impacts, shattering glass, and explosions trigger severe temporal "
            "flicker, geometry melting, and morphing artifacts."
        ),
        rewrite_guidance=(
            "Stage the tense instant right before impact or the cinematic aftermath (drifting "
            "dust or embers, sharp physical recoil, shifting light, or rippling surfaces) with "
            "physically coherent motion."
        ),
    ),
    GlitchRule(
        rule_id="midclip_morph_transform",
        fields=("motion_prompt",),
        pattern=re.compile(
            r"\b(?:"
            r"(?:morphs?|transforms?|shapeshifts?)\s+into|"
            r"(?:clothes|outfit|wardrobe|jacket|dress|coat)\s+"
            r"(?:change|changes|morph|morphs|transform|transforms)\s+into|"
            r"melts?\s+into\s+(?:another|a\s+new)|"
            r"teleports?\s+(?:to|into)"
            r")\b",
            re.IGNORECASE,
        ),
        reason=(
            "Mid-clip identity, wardrobe, or location morphing produces severe anatomical warping "
            "and frame-to-frame flicker."
        ),
        rewrite_guidance=(
            "Keep the subject's identity, wardrobe, and location physically constant throughout "
            "this clip; let the cut to the next shot carry costume or location transitions."
        ),
    ),
    GlitchRule(
        rule_id="phantom_mirror_reflection",
        fields=("still_prompt", "motion_prompt"),
        pattern=re.compile(
            r"\b(?:"
            r"(?:appears?|visible|seen|exists?|present|shows?\s+up|standing|watching|"
            r"lingering|smiling|staring)\s+(?:only|solely|exclusively)\s+in\s+"
            r"(?:the|a)\s+(?:mirror|reflection|glass)|"
            r"(?:only|solely|exclusively)\s+(?:visible|seen|present|appears?|reflected)\s+"
            r"in\s+(?:the|a)\s+(?:mirror|reflection|glass)|"
            r"(?:mirror|reflection|glass)\s+(?:shows?|reveals?|reflects?|holds?|contains?)"
            r"[^.;\n]{0,60}\b(?:who\s+is\s+(?:not|no\s+longer)\s+"
            r"(?:there|here|in\s+the\s+room|physically\s+present|present)|"
            r"absent\s+from\s+the\s+room|"
            r"not\s+(?:physically\s+)?(?:in\s+the\s+room|present|there|standing\s+there)|"
            r"missing\s+from\s+the\s+(?:room|foreground|frame))|"
            r"reflection\s+of[^.;\n]{0,50}\b(?:who\s+is\s+(?:not|no\s+longer)\s+"
            r"(?:there|here|in\s+the\s+room|physically\s+present|present)|"
            r"not\s+(?:physically\s+)?(?:there|here|in\s+the\s+room|present)|"
            r"absent\s+from\s+the\s+room)|"
            r"(?:empty|unoccupied|vacant|deserted)\s+"
            r"(?:room|hallway|corridor|bathroom|bedroom|space|frame|foreground)[^.;\n]{0,60}"
            r"\b(?:figure|person|man|woman|girl|boy|singer|performer|character|subject|"
            r"silhouette|face|someone|somebody|ghost|stranger|her|him|them|his|their)"
            r"[^.;\n]{0,40}\b(?:reflected\s+in\s+(?:the|a)\s+(?:mirror|glass)|"
            r"in\s+(?:the|a)\s+mirror(?:'s)?\s+reflection)|"
            r"(?:empty|unoccupied|vacant|deserted)\s+"
            r"(?:room|hallway|corridor|bathroom|bedroom|space|frame|foreground)[^.;\n]{0,60}"
            r"\bmirror\s+(?:shows?|reflects?|reveals?)\s+(?:a\s+|the\s+)?"
            r"(?:figure|person|man|woman|girl|boy|singer|performer|character|subject|"
            r"silhouette|face|someone|somebody|ghost|stranger|her|him|them)|"
            r"(?:phantom|ghostly|spectral|impossible|unembodied|disembodied)\s+"
            r"(?:mirror\s+)?reflection|"
            r"(?:mirror|reflection)[^.;\n]{0,50}\b(?:phantom|ghostly|spectral|impossible|"
            r"unembodied|disembodied)\s+(?:figure|person|image|silhouette|presence|face)|"
            r"(?:nobody|no\s+one)\s+(?:is\s+)?(?:standing\s+)?(?:in\s+front\s+of|before)\s+"
            r"(?:the\s+)?mirror[^.;\n]{0,60}\b(?:reflect(?:s|ed|ing)|reflection|shows?|"
            r"figure|face|person|silhouette)|"
            r"reflected\s+in\s+(?:the|a)\s+mirror[^.;\n]{0,50}\b(?:though|although|while|"
            r"yet|but)\s+(?:the\s+room\s+is\s+empty|"
            r"(?:nobody|no\s+one)\s+is\s+(?:there|here|present|in\s+the\s+room)|"
            r"(?:she|he|they)\s+(?:is|are)\s+(?:not|no\s+longer)\s+"
            r"(?:there|here|in\s+the\s+room|present))"
            r")\b",
            re.IGNORECASE,
        ),
        reason=(
            "A reflection of someone who is not physically present in the room violates physical "
            "mirror optics and reliably fails mirror-consistency QC or triggers phantom-figure "
            "artifacts."
        ),
        rewrite_guidance=(
            "Stage a physically consistent frame: either show the person physically present in "
            "the room before the glass, or keep the empty mirror reflecting only the room's "
            "actual architecture and light."
        ),
        skip_if_mirror_motif=False,
    ),
    GlitchRule(
        rule_id="non_lipsync_singing_or_whispering",
        fields=("still_prompt", "motion_prompt"),
        pattern=re.compile(
            r"\b(?:"
            r"whispers?(?!\s+(?:of\s+(?:wind|smoke|mist|fog|rain|light|steam|dust)|"
            r"wind|breeze|leaves|pines?|trees?|grass|reeds?)\b)|"
            r"whispering(?!\s+(?:wind|breeze|leaves|pines?|trees?|grass|reeds?|branches?|"
            r"rain|waves?|water)\b)|"
            r"(?:mouths?|mouthing)\s+"
            r"(?:(?:the|a|an|each|every|silent|soft|quiet|unheard|unspoken)\s+){0,2}"
            r"(?:lyrics?|words?|lines?|song|chorus|verse|hook|melody|phrase|refrain|"
            r"syllables?|notes?)|"
            r"(?:silently|softly|quietly|faintly|gently)\s+"
            r"(?:mouths?|mouthing|sings?|singing|murmurs?|murmuring)|"
            r"(?:sings?|singing)\s+"
            r"(?:the|a|along|softly|quietly|loudly|directly|to|into|out|with|"
            r"lyrics?|lines?|chorus|verse|hook|words?)\b|"
            r"lip[\s-]?sync(?:s|ing)?|"
            r"(?:parted\s+lips|lips\s+(?:(?:slightly|softly|barely|gently|just)\s+)?"
            r"part(?:ed|ing)?)[^.;\n]{0,40}\b(?:sing(?:s|ing)?|whisper(?:s|ing)?|"
            r"mouth(?:s|ing)?|murmur(?:s|ing)?|speak(?:s|ing)?|lyric(?:s)?|words?|"
            r"lines?|chorus|verse|song|syllables?|refrain)\b|"
            r"(?:sing(?:s|ing)?|whisper(?:s|ing)?|mouth(?:s|ing)?|murmur(?:s|ing)?)"
            r"[^.;\n]{0,40}\b(?:parted\s+lips|lips\s+"
            r"(?:(?:slightly|softly|barely|gently|just)\s+)?part(?:ed|ing)?)\b"
            r")\b",
            re.IGNORECASE,
        ),
        reason=(
            "Singing, whispering, or mouthing lyrics inside a non-lipsync shot causes unrequested "
            "mouth flaps that fail silent-mouth Vision QC and clash with the vocal track."
        ),
        rewrite_guidance=(
            "Keep the subject's lips softly closed and silent; convey the emotion through eyes, "
            "posture, breathing, and physical action instead of singing, whispering, or mouthing "
            "lyrics."
        ),
        non_lipsync_only=True,
    ),
    GlitchRule(
        rule_id="lipsync_mouth_obstruction",
        fields=("still_prompt", "motion_prompt"),
        pattern=re.compile(
            r"\b(?:"
            r"(?:turns?|walks?)\s+(?:completely\s+)?away\s+from\s+(?:the\s+)?(?:camera|lens)|"
            r"back\s+turned\s+to\s+(?:the\s+)?(?:camera|lens)|"
            r"spins?\s+180|"
            r"(?:covers?|hides?)\s+(?:his|her|their)\s+(?:mouth|face)|"
            r"hand\s+(?:over|across)\s+(?:his|her|their)\s+mouth|"
            r"microphone\s+(?:pressed\s+against|covering|blocking)\s+"
            r"(?:his|her|their)\s+(?:mouth|lips)"
            r")\b",
            re.IGNORECASE,
        ),
        reason=(
            "Turning away from the lens or blocking the mouth during a lip-sync shot breaks "
            "audio-driven lip tracking and causes lip-sync QC failure."
        ),
        rewrite_guidance=(
            "Keep the singer facing the camera (frontal or gentle three-quarter angle) in a clear "
            "open portrait; rest hands relaxed at the sides out of frame, and hold any "
            "microphone or handheld prop low at chest height."
        ),
        lipsync_only=True,
    ),
)

_GLITCH_REWRITE_SYSTEM = """You are a senior music-video prompt editor fixing known AI image and
video generation glitch triggers BEFORE rendering.

For each flagged shot, you receive:
- The shot's fixed type, framing, duration, current still_prompt, and current motion_prompt.
- The exact glitch trigger(s) detected and HOW TO REWRITE each one.

Rules:
1. Preserve the shot's exact framing, character(s), setting, wardrobe, emotional mood, and story
   beat—change ONLY the glitch-prone visual or motion phrasing.
2. Never introduce new glitch triggers (no 360-degree orbits, whip pans, crash zooms, eating or
   sipping near the mouth, mirror face reflections, violent shatters/explosions, mid-clip morphs,
   cut/montage words on single-take clips, or mouth obstructions/turn-aways on lipsync shots).
3. Keep still_prompt focused on Frame 1 only (concise, concrete, top-loaded framing first) and
   motion_prompt focused strictly on physical action, expression, ambient motion, and coherent
   camera movement (do not re-describe locked wardrobe or static room decor). For single-take
   clips <= 4.0s, limit motion_prompt to at most ONE continuous camera move and ONE primary
   subject action with no timestamp splits.
4. For each rewritten shot, include an optional 'motion_facts' object reporting truthfully what
   YOUR rewritten still_prompt and motion_prompt stage (people_visible, action_zone,
   hands_in_frame, head_moves, rhythmic_gesture, travel: none|in_place|travels, speaks,
   complex_prop_or_timing, liquid_or_multi_stage, static_prop_moves, doorway_parallax,
   mood_mismatch, actor_contact, state_change).
5. Return a JSON object with a 'shots' list containing one entry per input shot with its exact 'id',
   updated 'still_prompt', updated 'motion_prompt', and optional 'motion_facts'."""


class _GlitchRewriteItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    still_prompt: str
    motion_prompt: str
    motion_facts: MotionFactsReply | None = None

    @field_validator("motion_facts", mode="before")
    @classmethod
    def _tolerate_motion_facts(cls, value: object) -> object:
        return value if isinstance(value, (dict, MotionFactsReply)) else None


class _GlitchRewriteReply(BaseModel):
    model_config = ConfigDict(extra="ignore")
    shots: list[_GlitchRewriteItem] = Field(default_factory=list)


def _bible_centers_on_mirror(bible: VisualBible) -> bool:
    """True when the visual bible intentionally establishes mirrors as a core story motif."""
    chunks: list[str] = [bible.concept, bible.style]
    if bible.interpretation is not None:
        chunks.append(bible.interpretation.meaning)
        chunks.append(bible.interpretation.napkin_motif)
        chunks.extend(bible.interpretation.visual_motifs)
    for prop in bible.props:
        chunks.append(prop.name)
        chunks.append(prop.description)
    for setting in bible.settings:
        chunks.append(setting.name)
        chunks.append(setting.description)
    return any(
        _find_unnegated_match(_MIRROR_MOTIF_RE, chunk) is not None for chunk in chunks if chunk
    )


def _findall_unnegated(pattern: re.Pattern[str], text: str) -> list[str]:
    """Return all matched snippets not preceded by a negation word in the same clause."""
    if not text:
        return []
    hits: list[str] = []
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 32) : match.start()]
        clause = re.split(r"[.!?;:\n]", prefix)[-1]
        preceding_words = re.findall(r"[a-z]+", clause.lower())[-3:]
        if any(word in _NEGATION_WORDS for word in preceding_words):
            continue
        hits.append(match.group(0))
    return hits


def _find_sequence_chain_hits(text: str) -> list[str]:
    """Return unnegated sequential-time connectors, ignoring spatial/adjectival uses."""
    if not text:
        return []
    hits: list[str] = []
    for match in _SEQUENCE_CHAIN_RE.finditer(text):
        prefix = text[max(0, match.start() - 32) : match.start()]
        clause = re.split(r"[.!?;:\n]", prefix)[-1]
        preceding_words = re.findall(r"[a-z]+", clause.lower())[-3:]
        if any(word in _NEGATION_WORDS for word in preceding_words):
            continue
        token = match.group(0).lower()
        prev_word = preceding_words[-1] if preceding_words else ""
        if token == "next" and prev_word in _NEXT_DETERMINERS:
            continue
        if token == "then" and prev_word in _THEN_PREPOSITIONS:
            continue
        hits.append(match.group(0))
    return hits


def _find_unnegated_match(pattern: re.Pattern[str], text: str) -> str | None:
    """Return the first matched snippet not preceded by a negation word in the same clause."""
    hits = _findall_unnegated(pattern, text)
    return hits[0] if hits else None


def _manifest_character_names(manifest: Manifest) -> tuple[str, ...]:
    names: list[str] = []
    seen: set[str] = set()
    chars = list(manifest.characters.values()) if manifest.characters else [manifest.character]
    for char in chars:
        raw = (char.name or "").strip()
        if not raw:
            continue
        base = re.split(r"\s*[(\[,]", raw, maxsplit=1)[0].strip()
        for cand in (raw, base):
            if len(cand) >= 2 and any(ch.isalpha() for ch in cand) and cand.casefold() not in seen:
                seen.add(cand.casefold())
                names.append(cand)
    return tuple(names)


def lint_shot_glitches(
    shot: Shot,
    *,
    mirror_motif_allowed: bool = False,
    character_names: Sequence[str] = (),
) -> list[GlitchFinding]:
    """Deterministically detect known AI video/image glitch triggers on a single shot."""
    findings: list[GlitchFinding] = []
    found_keys: set[tuple[str, str]] = set()
    # A typed mirror-staged shot gets paired optical staging and a reflection-physics QC check,
    # and a blank composited mirror intentionally keeps a clean neutral mirror plane for post,
    # so the mirror-avoidance rewrite would only undo a deliberate staging choice.
    mirror_staged = shot.composited_surface == "mirror" or (
        shot.spec is not None and shot.spec.mirror_staging
    )
    for rule in GLITCH_RULES:
        if rule.lipsync_only and shot.type is not ShotType.LIPSYNC:
            continue
        if rule.non_lipsync_only and shot.type is ShotType.LIPSYNC:
            continue
        if rule.single_take_only and shot.allow_cuts:
            continue
        if rule.skip_if_mirror_motif and (mirror_motif_allowed or mirror_staged):
            continue
        for field_name in rule.fields:
            text = shot.still_prompt if field_name == "still_prompt" else shot.motion_prompt
            matched = _find_unnegated_match(rule.pattern, text)
            if matched is not None:
                found_keys.add((field_name, rule.rule_id))
                findings.append(
                    GlitchFinding(
                        shot_id=shot.id,
                        field=field_name,
                        rule_id=rule.rule_id,
                        matched=matched,
                        reason=rule.reason,
                        rewrite_guidance=rule.rewrite_guidance,
                    )
                )

    if character_names:
        escaped_names = "|".join(
            re.escape(n) for n in sorted(character_names, key=len, reverse=True) if n.strip()
        )
        if escaped_names:
            if not shot.allow_cuts and ("motion_prompt", "single_take_cut_cue") not in found_keys:
                char_fade_re = re.compile(
                    rf"\b(?:{escaped_names})\s+"
                    r"(?:(?:is|are|begins?\s+to|starts?\s+to|seems?\s+to)\s+)?"
                    r"(?:(?:slowly|gradually|softly|gently|suddenly|completely|ghostly)\s+)?"
                    r"(?:dissolv(?:es?|ing)|fad(?:es?|ing))\s+"
                    r"(?:to|into|away|out\s+of\s+(?:view|sight|frame|existence)|"
                    r"from\s+(?:view|sight|frame))\b",
                    re.IGNORECASE,
                )
                matched = _find_unnegated_match(char_fade_re, shot.motion_prompt)
                if matched is not None:
                    cut_rule = next(r for r in GLITCH_RULES if r.rule_id == "single_take_cut_cue")
                    findings.append(
                        GlitchFinding(
                            shot_id=shot.id,
                            field="motion_prompt",
                            rule_id=cut_rule.rule_id,
                            matched=matched,
                            reason=cut_rule.reason,
                            rewrite_guidance=cut_rule.rewrite_guidance,
                        )
                    )
            char_phantom_re = re.compile(
                r"\b(?:empty|unoccupied|vacant|deserted)\s+"
                r"(?:room|hallway|corridor|bathroom|bedroom|space|frame|foreground)[^.;\n]{0,60}"
                rf"\b(?:{escaped_names})[^.;\n]{{0,40}}\b"
                r"(?:reflected\s+in\s+(?:the|a)\s+(?:mirror|glass)|"
                r"in\s+(?:the|a)\s+mirror(?:'s)?\s+reflection)\b"
                r"|\b(?:empty|unoccupied|vacant|deserted)\s+"
                r"(?:room|hallway|corridor|bathroom|bedroom|space|frame|foreground)[^.;\n]{0,60}"
                rf"\bmirror\s+(?:shows?|reflects?|reveals?)\s+(?:{escaped_names})\b",
                re.IGNORECASE,
            )
            phantom_rule = next(r for r in GLITCH_RULES if r.rule_id == "phantom_mirror_reflection")
            for field_name in ("still_prompt", "motion_prompt"):
                if (field_name, "phantom_mirror_reflection") in found_keys:
                    continue
                text = shot.still_prompt if field_name == "still_prompt" else shot.motion_prompt
                matched = _find_unnegated_match(char_phantom_re, text)
                if matched is not None:
                    findings.append(
                        GlitchFinding(
                            shot_id=shot.id,
                            field=field_name,
                            rule_id=phantom_rule.rule_id,
                            matched=matched,
                            reason=phantom_rule.reason,
                            rewrite_guidance=phantom_rule.rewrite_guidance,
                        )
                    )

    if not shot.allow_cuts and shot.duration <= _SHORT_CLIP_MAX_SECONDS and shot.motion_prompt:
        motion_text = shot.motion_prompt
        seq_hits = _find_sequence_chain_hits(motion_text)
        split_hits = _findall_unnegated(_TEMPORAL_SPLIT_RE, motion_text)
        ts_hits = _TIMESTAMP_BEAT_RE.findall(motion_text)
        cam_axes = [
            axis
            for axis, pat in _CAMERA_MOVE_AXIS_PATTERNS
            if _find_unnegated_match(pat, motion_text) is not None
        ]
        is_ultra_short = shot.duration <= _ULTRA_SHORT_CLIP_MAX_SECONDS
        cram_reasons: list[str] = []
        matched_parts: list[str] = []
        combined_seq_hits = [*seq_hits, *split_hits]
        seq_threshold = 1 if is_ultra_short else 2
        if len(combined_seq_hits) >= seq_threshold:
            cram_reasons.append(f"chaining {len(combined_seq_hits) + 1} sequential steps")
            matched_parts.extend(combined_seq_hits[:4])
        ts_threshold = 1 if is_ultra_short else 2
        if len(ts_hits) >= ts_threshold:
            cram_reasons.append(f"splitting into {len(ts_hits)} timestamped sub-beats")
            matched_parts.extend(ts_hits[:3])
        if len(cam_axes) >= 2:
            cram_reasons.append(f"combining {len(cam_axes)} camera moves ({', '.join(cam_axes)})")
            matched_parts.extend(cam_axes)
        if is_ultra_short:
            word_count = len(motion_text.split())
            sentence_count = len(
                [p for p in re.split(r"[.!?]+(?:\s+|$)", motion_text.strip()) if p.strip()]
            )
            if word_count > _ULTRA_SHORT_MAX_WORDS:
                cram_reasons.append(
                    f"packing {word_count} words of motion direction (>{_ULTRA_SHORT_MAX_WORDS})"
                )
                matched_parts.append(f"{word_count}_words")
            if sentence_count > _ULTRA_SHORT_MAX_SENTENCES:
                cram_reasons.append(f"stacking {sentence_count} separate motion sentences")
                matched_parts.append(f"{sentence_count}_sentences")
            if shot.duration <= _ULTRA_SHORT_SLOW_CAMERA_MAX_SECONDS:
                slow_cam = _find_unnegated_match(_SLOW_TRAVEL_CAMERA_RE, motion_text)
                if slow_cam is not None:
                    cram_reasons.append(f"requesting extended slow camera travel ('{slow_cam}')")
                    matched_parts.append(slow_cam)
        if cram_reasons:
            ultra_note = (
                " Keep it to one concise instantaneous beat (<= 20 words, 1 sentence) with no "
                "multi-phase triggers or slow extended camera travel."
                if is_ultra_short
                else ""
            )
            findings.append(
                GlitchFinding(
                    shot_id=shot.id,
                    field="motion_prompt",
                    rule_id="multi_step_action_cramming",
                    matched=", ".join(matched_parts[:6]),
                    reason=(
                        f"{'; '.join(cram_reasons).capitalize()} inside a {shot.duration:.1f}s "
                        "clip exceeds what image-to-video can execute cleanly and causes dropped "
                        "beats, static cameras, or broken interpolation."
                    ),
                    rewrite_guidance=(
                        f"Simplify motion_prompt to ONE continuous camera move and ONE primary "
                        f"subject action (no timestamp splits) that fit naturally inside "
                        f"{shot.duration:.1f} seconds.{ultra_note}"
                    ),
                )
            )
    return findings


_FRAMING_SCALE = {Framing.WIDE: 0, Framing.MEDIUM: 1, Framing.MEDIUM_CLOSE: 2, Framing.CLOSE_UP: 3}
_FRAMING_WORDS = {
    Framing.WIDE: "wide",
    Framing.MEDIUM: "medium",
    Framing.MEDIUM_CLOSE: "medium close-up",
    Framing.CLOSE_UP: "close-up",
}


def _lipsync_face_hidden_cue(still_prompt: str) -> str | None:
    """Name the prose cue that stages a lipsync still with the singer's face hidden, if any.

    Backlit silhouettes are deliberately absent: they are a supported lip-sync staging (reference
    routing and the composer give them a jaw/lip outline cue instead of a visible face).
    """
    checks = (
        ("rear view", prompts.is_rear_view_prompt),
        ("overhead wide", prompts.is_overhead_wide_prompt),
        ("hands detail", prompts.is_hands_detail_prompt),
        ("distant subject", prompts.is_distant_subject_prompt),
    )
    for label, predicate in checks:
        if predicate(still_prompt):
            return label
    return None


_HIDDEN_FACE_VISIBILITIES = frozenset(
    {
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
        FaceVisibilityMode.HANDS_DETAIL,
        FaceVisibilityMode.OBSCURED,
        FaceVisibilityMode.NONE,
    }
)


def _lint_motion_facts(shot: Shot) -> list[GlitchFinding]:
    """Flag prose whose planner-reported facts contradict the shot's typed mouth/framing plan.

    The facts say *what* the prose stages, so no word list is needed; the targeted LLM rewrite
    then fixes the wording, which also retires the facts (they no longer match the prose).
    """
    facts = current_motion_facts(shot.spec)
    if (
        facts is None
        or shot.spec is None
        or (shot.raw_override is not None and shot.raw_override.bypass_structured_render)
    ):
        return []
    findings: list[GlitchFinding] = []
    closed_mouth = shot.lock_mouth or shot.spec.mouth_state is MouthStateMode.CLOSED
    if closed_mouth and facts.speaks:
        findings.append(
            GlitchFinding(
                shot_id=shot.id,
                field="motion_prompt",
                rule_id="closed_mouth_speech",
                matched="planner reports the subject speaking",
                reason=(
                    "The shot keeps the mouth closed, but motion_prompt has the subject speak or "
                    "whisper, so the video model opens the mouth and reads as off-sync."
                ),
                rewrite_guidance=(
                    "Replace the speaking or whispering with a silent physical beat (a look, a "
                    "breath, a small gesture) and keep the mouth closed."
                ),
            )
        )
    tight_vocal = (
        shot.type.shows_singer
        and shot.framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
        and shot.spec.face_visibility not in _HIDDEN_FACE_VISIBILITIES
    )
    if tight_vocal and facts.rhythmic_gesture:
        findings.append(
            GlitchFinding(
                shot_id=shot.id,
                field="motion_prompt",
                rule_id="tight_vocal_rhythmic_gesture",
                matched="planner reports a repeated on-beat gesture",
                reason=(
                    "A close vocal frame with a gesture repeated on every beat (hand chops, taps, "
                    "garment fiddling) renders as jerky fist-pumping on short clips."
                ),
                rewrite_guidance=(
                    "Rewrite motion_prompt with grounded, open-eyed upper-body rhythm and hands "
                    "relaxed out of frame: carry emotion through facial phrasing, breath, and "
                    "natural head poise rather than rigid stillness or repeated hand chops."
                ),
            )
        )
    return findings


def lint_shot_intent(
    manifest: Manifest,
    shot: Shot,
    labels: PromptLabels | None = None,
) -> list[GlitchFinding]:
    """Flag prose that disagrees with the shot's structured fields or the composer's intent.

    The composer resolves framing, face visibility and camera behaviour from the structured
    fields plus regex cues in the prose. When the prose stages something else (detected by the
    regex cues, or self-reported by the planner in ``labels``) the composed prompt would ask the
    model for two different pictures, so the prose is rewritten to match the plan.
    """
    findings: list[GlitchFinding] = []
    if shot.type is ShotType.LIPSYNC:
        cue = _lipsync_face_hidden_cue(shot.still_prompt)
        if cue is None and labels is not None and labels.face_visible is False:
            cue = "planner reports face not visible"
        if cue is not None:
            findings.append(
                GlitchFinding(
                    shot_id=shot.id,
                    field="still_prompt",
                    rule_id="lipsync_face_hidden",
                    matched=cue,
                    reason=(
                        "A lip-sync shot must show the singing face, but still_prompt stages the "
                        "singer with the face hidden; the composed prompt would demand a clearly "
                        "visible face and a hidden one at the same time."
                    ),
                    rewrite_guidance=(
                        "Restage Frame 1 with the singer's face and mouth clearly visible to the "
                        "camera (frontal or gentle three-quarter), keeping the setting, mood and "
                        "story beat."
                    ),
                )
            )
    findings.extend(_lint_motion_facts(shot))
    if labels is None:
        return findings
    if labels.still_framing is not None and shot.type is not ShotType.BROLL:
        resolved = prompts.resolve_still_intent(manifest, shot).framing
        if abs(_FRAMING_SCALE[labels.still_framing] - _FRAMING_SCALE[resolved]) >= 2:
            findings.append(
                GlitchFinding(
                    shot_id=shot.id,
                    field="still_prompt",
                    rule_id="framing_label_mismatch",
                    matched=f"prose={labels.still_framing.value} plan={resolved.value}",
                    reason=(
                        f"still_prompt depicts a {_FRAMING_WORDS[labels.still_framing]} frame but "
                        f"the shot is composed as {_FRAMING_WORDS[resolved]}; the model receives "
                        "two different shot scales."
                    ),
                    rewrite_guidance=(
                        f"Rewrite still_prompt as an explicit {_FRAMING_WORDS[resolved]} frame, "
                        "opening with that framing, while keeping subject, setting and mood."
                    ),
                )
            )
    if labels.camera in ("locked", "moving"):
        resolved_camera = prompts.resolve_motion_intent(manifest, shot).camera
        mismatch = (labels.camera == "moving" and resolved_camera is CameraMotion.LOCKED) or (
            labels.camera == "locked" and resolved_camera is CameraMotion.MOVING
        )
        if mismatch:
            findings.append(
                GlitchFinding(
                    shot_id=shot.id,
                    field="motion_prompt",
                    rule_id="camera_label_mismatch",
                    matched=f"intended={labels.camera} parsed={resolved_camera.value}",
                    reason=(
                        f"motion_prompt is meant to be a {labels.camera} camera but its wording "
                        f"reads as {resolved_camera.value}, so the composer would add camera "
                        "instructions that fight the intended move."
                    ),
                    rewrite_guidance=(
                        "State the camera behaviour unambiguously as "
                        + (
                            "one named move (e.g. 'slow push-in' or 'gentle lateral glide') and "
                            "remove any static/locked-off wording."
                            if labels.camera == "moving"
                            else "a locked-off static camera and remove any push/pan/track/zoom "
                            "wording, keeping subject and ambient motion alive."
                        )
                    ),
                )
            )
    return findings


def lint_manifest_glitches(
    manifest: Manifest,
    prompt_labels: Mapping[str, PromptLabels] | None = None,
) -> list[GlitchFinding]:
    """Scan every shot in ``manifest`` for known glitch triggers and prose/intent mismatches."""
    from mvdirector.planning.prop_continuity import held_regression_glitch_findings

    mirror_allowed = _bible_centers_on_mirror(manifest.visual_bible)
    char_names = _manifest_character_names(manifest)
    labels_by_id = prompt_labels or {}
    findings: list[GlitchFinding] = []
    for shot in manifest.shots:
        findings.extend(
            lint_shot_glitches(
                shot, mirror_motif_allowed=mirror_allowed, character_names=char_names
            )
        )
        findings.extend(lint_shot_intent(manifest, shot, labels_by_id.get(shot.id)))
    findings.extend(held_regression_glitch_findings(manifest))
    return findings


def _format_rewrite_batch_request(
    flagged_shots: Sequence[tuple[Shot, list[GlitchFinding]]],
) -> str:
    blocks: list[str] = []
    for shot, shot_findings in flagged_shots:
        issue_lines = "\n".join(
            f"  - [{f.field}] {f.rule_id} (matched {f.matched!r}): {f.reason} "
            f"HOW TO REWRITE: {f.rewrite_guidance}"
            for f in shot_findings
        )
        blocks.append(
            f"SHOT id={shot.id} type={shot.type.value} framing={shot.framing.value} "
            f"duration={shot.duration:.1f}s allow_cuts={shot.allow_cuts}\n"
            f"CURRENT still_prompt: {shot.still_prompt}\n"
            f"CURRENT motion_prompt: {shot.motion_prompt}\n"
            f"GLITCHES TO FIX:\n{issue_lines}"
        )
    return "\n\n".join(blocks)


def rewrite_flagged_shots(
    findings_by_shot: Sequence[tuple[Shot, list[GlitchFinding]]],
    llm: LLMClient,
    *,
    max_batch_size: int = _REWRITE_BATCH_SIZE,
    cache_system: bool = True,
) -> list[str]:
    """Ask ``llm`` to rewrite only the flagged fields of each flagged shot, in batches.

    Returns the ids of shots whose prompts changed. LLM failures skip that batch and keep the
    original prompts, so a flaky provider never aborts planning.
    """
    rewritten_ids: list[str] = []
    batch_size = max(1, int(max_batch_size))
    for start in range(0, len(findings_by_shot), batch_size):
        chunk = findings_by_shot[start : start + batch_size]
        by_id = {shot.id: (shot, fs) for shot, fs in chunk}
        request_text = _format_rewrite_batch_request(chunk)
        try:
            reply = call_complete_json(
                llm,
                system=_GLITCH_REWRITE_SYSTEM,
                content=[text_block(request_text)],
                schema=_GlitchRewriteReply,
                cache_system=cache_system,
            )
        except (LLMUnavailableError, LLMError) as exc:
            log.warning(
                "AI video glitch guard rewrite skipped for %d shot(s) (%s); keeping original "
                "prompts",
                len(chunk),
                exc,
            )
            continue
        for item in reply.shots:
            entry = by_id.get(item.id)
            if entry is None:
                continue
            shot, shot_findings = entry
            flagged_fields = {f.field for f in shot_findings}
            spec_updates: dict[str, object] = {}
            if "still_prompt" in flagged_fields and item.still_prompt.strip():
                spec_updates["still_scene"] = item.still_prompt.strip()
            if "motion_prompt" in flagged_fields and item.motion_prompt.strip():
                cleaned_motion = item.motion_prompt.strip()
                spec_updates["motion_action"] = cleaned_motion
                if any(f.rule_id == "camera_label_mismatch" for f in shot_findings):
                    from mvdirector.planning.resolver import parse_camera_move

                    parsed_mv = parse_camera_move(cleaned_motion)
                    if parsed_mv is not None:
                        spec_updates["camera_move"] = parsed_mv
            if spec_updates:
                new_still = str(
                    spec_updates.get(
                        "still_scene",
                        shot.spec.still_scene if shot.spec is not None else shot.still_prompt,
                    )
                )
                new_motion = str(
                    spec_updates.get(
                        "motion_action",
                        shot.spec.motion_action if shot.spec is not None else shot.motion_prompt,
                    )
                )
                if item.motion_facts is not None:
                    stamped = item.motion_facts.to_facts(new_still, new_motion)
                    if stamped is not None:
                        spec_updates["motion_facts"] = stamped
                update_shot_spec(shot, **spec_updates)
                rewritten_ids.append(shot.id)
    return rewritten_ids


def guard_manifest_glitches(
    manifest: Manifest,
    *,
    llm: LLMClient | None = None,
    prompt_labels: Mapping[str, PromptLabels] | None = None,
) -> GlitchGuardReport:
    """Lint all shots in ``manifest`` and ask ``llm`` to rewrite only the flagged ones.

    Clean shots trigger zero LLM calls. When ``llm`` is ``None`` or temporarily fails,
    the findings are logged and returned without aborting planning.
    """
    from mvdirector.planning.prop_continuity import (
        clear_held_prop_regressions,
        held_regression_glitch_findings,
    )

    mirror_allowed = _bible_centers_on_mirror(manifest.visual_bible)
    char_names = _manifest_character_names(manifest)
    labels_by_id = prompt_labels or {}
    held_by_shot: dict[str, list[GlitchFinding]] = {}
    for gf in held_regression_glitch_findings(manifest):
        held_by_shot.setdefault(gf.shot_id, []).append(gf)
    findings_by_shot: list[tuple[Shot, list[GlitchFinding]]] = []
    all_findings: list[GlitchFinding] = []
    for shot in manifest.shots:
        shot_findings = lint_shot_glitches(
            shot, mirror_motif_allowed=mirror_allowed, character_names=char_names
        )
        shot_findings += lint_shot_intent(manifest, shot, labels_by_id.get(shot.id))
        shot_findings += held_by_shot.get(shot.id, [])
        if shot_findings:
            findings_by_shot.append((shot, shot_findings))
            all_findings.extend(shot_findings)

    if not findings_by_shot:
        return GlitchGuardReport(findings=[], rewritten_shot_ids=[], remaining_findings=[])

    log.info(
        "AI video glitch guard flagged %d issue(s) across %d shot(s): %s",
        len(all_findings),
        len(findings_by_shot),
        ", ".join(f"{s.id}({','.join(f.rule_id for f in fs)})" for s, fs in findings_by_shot),
    )

    if llm is None:
        return GlitchGuardReport(
            findings=all_findings,
            rewritten_shot_ids=[],
            remaining_findings=list(all_findings),
        )

    rewritten_ids = rewrite_flagged_shots(findings_by_shot, llm)

    # Labels are the planner's self-report about the prose it wrote; once a shot's prose has been
    # rewritten they describe text that no longer exists, so re-lint those shots without them.
    rewritten_set = set(rewritten_ids)
    for shot, shot_findings in findings_by_shot:
        if shot.id in rewritten_set and any(
            f.rule_id == "prop_state_regression" for f in shot_findings
        ):
            clear_held_prop_regressions(shot)
    current_labels = {sid: lab for sid, lab in labels_by_id.items() if sid not in rewritten_set}
    remaining = lint_manifest_glitches(manifest, current_labels)
    if remaining:
        log.warning(
            "AI video glitch guard: %d finding(s) remain after rewrite (%s)",
            len(remaining),
            ", ".join(f"{f.shot_id}:{f.rule_id}" for f in remaining),
        )
    return GlitchGuardReport(
        findings=all_findings,
        rewritten_shot_ids=rewritten_ids,
        remaining_findings=remaining,
    )
