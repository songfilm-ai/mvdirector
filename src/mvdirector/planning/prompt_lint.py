# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Zero-GPU static prompt linter for manifests, visual bibles, assets, and shots.

Prefers typed ``ShotSpec`` / ``VisualBible`` invariants first, and scans compiled
prompts for structural contradictions, raw enum/ID leaks, duplicate framing
anchors, scrubber/sanitizer grammar defects, bracketed meta-tags, cross-section
rule leaks, budget overruns, and prose-vs-typed-field axis trespass.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Literal

from mvdirector.models import (
    AssetKind,
    CameraMove,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MouthStateMode,
    Shot,
    ShotType,
    current_motion_facts,
)
from mvdirector.planning.age import AgeBand, age_band_from_text
from mvdirector.planning.renderer import (
    _CLOSEUP_LOWER_BODY_STAGING_RE,
    _FRAMING_PHRASES,
    _PERIOD_COMMA_JOIN_RE,
    is_safe_period_comma_abbrev,
)
from mvdirector.planning.section_lock import SetRelockRecord, find_section_continuity_breaks
from mvdirector.planning.telemetry import compute_vocal_coverage

if TYPE_CHECKING:
    from mvdirector.comfy.profiles import ProfileCapabilities
    from mvdirector.models import Analysis
    from mvdirector.planning.compiled import CompiledAttempt

LintSeverity = Literal["error", "warning"]
LintModality = Literal["still", "motion", "manifest", "bible", "asset"]

# Word-count budgets for composed prompts (still adaptive window, motion window).
STILL_MIN_WORDS = 12
STILL_MAX_WORDS = 150
MOTION_MIN_WORDS = 6
MOTION_MAX_WORDS = 70

_MOUTH_HIDING_VISIBILITY: frozenset[FaceVisibilityMode] = frozenset(
    {
        FaceVisibilityMode.REAR,
        FaceVisibilityMode.SILHOUETTE,
        FaceVisibilityMode.OBSCURED,
        FaceVisibilityMode.HANDS_DETAIL,
        FaceVisibilityMode.NONE,
    }
)

_FRAMING_WIDE_RE = re.compile(
    r"\b(?:wide\s+(?:establishing\s+)?shot|wide\s+establishing|establishing\s+wide|"
    r"full[- ]body\s+shot|long\s+shot|extreme\s+wide|distant\s+wide)\b",
    re.IGNORECASE,
)
_FRAMING_CLOSE_RE = re.compile(
    r"\b(?:close[- ]up|extreme\s+close[- ]up|macro\s+close[- ]up|head[- ]and[- ]shoulders|"
    r"tight\s+close[- ]up|tight\s+portrait)\b",
    re.IGNORECASE,
)
_FRAMING_ANY_RE = re.compile(
    r"\b(?:extreme\s+wide|establishing\s+wide|wide\s+(?:establishing\s+)?shot|"
    r"wide\s+establishing|full[- ]body(?:\s+shot)?|medium\s+wide|medium\s+shot|"
    r"waist[- ]up|medium\s+close[- ]up|chest[- ]up|head[- ]and[- ]shoulders|"
    r"extreme\s+close[- ]up|tight\s+close[- ]up|close[- ]up)\b",
    re.IGNORECASE,
)

_CAMERA_STATIC_RE = re.compile(
    r"\b(?:locked[- ]off\s+camera|static\s+camera|tripod[- ]locked|stationary\s+camera|"
    r"camera\s+remains\s+still|no\s+camera\s+movement)\b",
    re.IGNORECASE,
)
_CAMERA_DYNAMIC_RE = re.compile(
    r"\b(?:whip[- ]?pan|crash[- ]?zoom|rapid\s+(?:pan|dolly|orbit|tracking|zoom)|"
    r"camera\s+(?:orbits?|tracks?|dollies|pans?|sweeps?|pushes?\s+in|pulls?\s+back)|"
    r"handheld\s+(?:tracking|shake|chase)|sweeping\s+crane)\b",
    re.IGNORECASE,
)

_MOUTH_CLOSED_RE = re.compile(
    r"\b(?:lips?\s+(?:sealed|closed|pressed\s+shut)|mouth\s+(?:closed|shut)|"
    r"keep\s+lips?\s+(?:naturally\s+)?closed|silent\s+closed\s+mouth)\b",
    re.IGNORECASE,
)
_MOUTH_SINGING_RE = re.compile(
    r"\b(?:singing\s+(?:open[- ]mouthed|expressively|lyrics|the\s+chorus|aloud)|"
    r"mouth\s+wide\s+open|open[- ]vowel\s+singing|belting\s+lyrics)\b",
    re.IGNORECASE,
)
_VOCAL_TARGET_PHRASE = (
    r"(?:(?:directly|straight)\s+)?(?:(?:in)?to|toward(?:s)?)\s+"
    r"(?:(?:the|a|an|his|her|their)\s+)?(?:[A-Za-z][A-Za-z-]*\s+){0,3}"
    r"(?:mic(?:rophone)?|camera|lens|crowd|audience)\b"
)
_VOCAL_DELIVERY_OBJECT = (
    r"(?:(?:the|a|an|each|every|his|her|their)\s+)?"
    r"(?:(?:opening|closing|final|quiet|soft|loud|fierce|sharp|raw|rapid|driving|"
    r"soaring|heavy|main|lead|next|last|new|first|second|vocal|spoken)\s+)?"
    r"(?:lines?|verses?|bars?|chorus(?:es)?|hooks?|lyrics?|refrains?|melod(?:y|ies)|"
    r"rhymes?|vocals?)\b"
)
_VOCAL_MANNER_ADVERB = (
    r"(?:hard|softly|aloud|along|out|loudly|quietly|fiercely|intensely|aggressively|"
    r"passionately|expressively|solemnly|earnestly|steadily|rhythmically|rapidly|"
    r"calmly|gently|tenderly|energetically|together)\b"
)
_RAP_KNOCK_LOOKAHEAD = (
    r"(?!\s+(?:(?:hard|twice|once|[A-Za-z]+ly)\s+)?"
    r"(?:(?:on|at|against|upon)\s+(?:(?:the|a|an|his|her|their)\s+)?"
    r"(?:[A-Za-z][A-Za-z-]*\s+){0,2}"
    r"(?:doors?|window[a-z]*|glass|tables?|desks?|walls?|wood|counters?|bar|knuckles?)\b"
    r"|(?:his|her|their)\s+(?:[A-Za-z][A-Za-z-]*\s+){0,2}knuckles?\b))"
)
_CLOSED_MOUTH_VOCAL_LEAK_RE = re.compile(
    r"(?:"
    rf"\brap(?:s|ping)\b{_RAP_KNOCK_LOOKAHEAD}"
    rf"(?:\s+(?:{_VOCAL_MANNER_ADVERB}|{_VOCAL_DELIVERY_OBJECT}))*"
    rf"(?:\s+{_VOCAL_TARGET_PHRASE})?"
    rf"|\brap\b{_RAP_KNOCK_LOOKAHEAD}\s+(?:{_VOCAL_MANNER_ADVERB}(?:\s+{_VOCAL_TARGET_PHRASE})?"
    rf"|{_VOCAL_DELIVERY_OBJECT}(?:\s+{_VOCAL_TARGET_PHRASE})?"
    rf"|{_VOCAL_TARGET_PHRASE})"
    r"|\bspit(?:s|ting)?\s+(?:(?:the|a|an|each|every|his|her|their)\s+)?"
    r"(?:(?:sharp|fast|rapid|hard|fierce|raw|heavy|relentless|quick)\s+)?"
    rf"(?:bars?|rhymes?|verses?|lyrics?)\b(?:\s+{_VOCAL_TARGET_PHRASE})?"
    r"|(?<!\bkettle )(?<!\bwind )(?<!\bbreeze )(?<!\bviolin )(?<!\bcello )"
    r"(?<!\bguitar )(?<!\bbird )(?<!\bbirds )"
    rf"\bsing(?:s|ing)?\s+(?:(?:out\s+)?{_VOCAL_DELIVERY_OBJECT}"
    rf"(?:\s+{_VOCAL_MANNER_ADVERB})?(?:\s+{_VOCAL_TARGET_PHRASE})?"
    rf"|{_VOCAL_MANNER_ADVERB}(?:\s+{_VOCAL_DELIVERY_OBJECT})?(?:\s+{_VOCAL_TARGET_PHRASE})?"
    rf"|{_VOCAL_TARGET_PHRASE})"
    rf"|\bchant(?:s|ing)?\s+(?:(?:out\s+)?{_VOCAL_DELIVERY_OBJECT}(?:\s+{_VOCAL_TARGET_PHRASE})?"
    rf"|(?:along|out|aloud|softly|loudly|rhythmically|together)\b"
    rf"(?:\s+{_VOCAL_DELIVERY_OBJECT})?(?:\s+{_VOCAL_TARGET_PHRASE})?"
    rf"|{_VOCAL_TARGET_PHRASE})"
    rf"|\bdeliver(?:s|ing)?\s+{_VOCAL_DELIVERY_OBJECT}"
    rf"(?:\s+{_VOCAL_MANNER_ADVERB})?(?:\s+{_VOCAL_TARGET_PHRASE})?"
    r"|\b(?:with\s+)?(?:(?:his|her|their)\s+)?mouth\s+(?:wide\s+)?open(?:\s+in\s+song)?\b"
    r")",
    re.IGNORECASE,
)
_AMBIENT_SINGING_SUBJECTS = frozenset(
    {
        "wind", "winds", "breeze", "breezes", "gale", "gales", "gust", "gusts",
        "wire", "wires", "cable", "cables", "line", "lines", "string", "strings",
        "kettle", "kettles", "teapot", "steam", "boiler", "pipe", "pipes",
        "frog", "frogs", "cricket", "crickets", "cicada", "cicadas", "bird", "birds",
        "leaf", "leaves", "branch", "branches", "pine", "pines", "tree", "trees",
        "rain", "raindrops", "water", "brook", "creek", "river", "tide", "waves",
        "engine", "engines", "motor", "motors", "turbine", "turbines", "wheel", "wheels",
        "tire", "tires", "blade", "blades", "metal", "steel", "glass", "bell", "bells",
        "violin", "violins", "cello", "cellos", "guitar", "guitars", "chord", "chords",
    }
)  # fmt: skip
_HUMAN_SINGING_SUBJECTS = frozenset(
    {
        "he", "she", "they", "i", "we", "you", "performer", "singer", "vocalist",
        "lead", "rapper", "artist", "musician", "man", "woman", "boy", "girl",
        "person", "figure", "character", "protagonist", "companion", "partner",
        "friend", "child", "teen", "crowd", "audience", "choir", "band", "duo", "trio",
    }
)  # fmt: skip
_CLAUSE_BOUNDARY_RE = re.compile(
    r"[.!?;:,]|\b(?:while|as|when|where|before|after|until|though|although|because|since|but)\b",
    re.IGNORECASE,
)
_VOCAL_HUMAN_ONLY_RE = re.compile(
    r"\b(?:mic(?:rophone)?|camera|lens|crowd|audience|lyrics?|chorus(?:es)?|"
    r"verses?|bars?|rhymes?|refrains?|vocals?|hooks?|lines?)\b",
    re.IGNORECASE,
)
_CLAUSE_PREPOSITIONS = frozenset(
    {
        "in", "on", "at", "to", "into", "onto", "by", "with", "from", "through",
        "against", "under", "beneath", "over", "beside", "near", "across",
        "around", "behind", "between", "for", "toward", "towards", "of",
    }
)  # fmt: skip
_CLAUSE_DETERMINERS = frozenset(
    {"the", "a", "an", "his", "her", "their", "this", "that", "these", "those"}
)  # fmt: skip

_DIEGETIC_TEXT_RE = re.compile(
    r"\b(?:diegetic\s+(?:environmental\s+)?typography|physically\s+render\s+the\s+exact\s+quoted\s+text|"
    r"neon\s+sign\s+reading|handwritten\s+note\s+reading|marquee\s+reading)\b",
    re.IGNORECASE,
)
_NO_TEXT_OVERLAY_RE = re.compile(
    r"\b(?:no\s+text\s+overlays?|no\s+readable\s+text|zero\s+text|without\s+any\s+text)\b",
    re.IGNORECASE,
)

_DAY_BRIGHT_RE = re.compile(
    r"\b(?:bright\s+(?:midday|noon|daylight|sunlight)|harsh\s+midday\s+sun|"
    r"sunlit\s+afternoon|overexposed\s+daylight|golden\s+morning\s+sunlight)\b",
    re.IGNORECASE,
)
_NIGHT_DARK_RE = re.compile(
    r"\b(?:pitch[- ]black\s+night|midnight\s+darkness|moonlit\s+midnight|"
    r"deep\s+nocturnal\s+blackness|candlelit\s+darkness)\b",
    re.IGNORECASE,
)

_EXTERIOR_HINT_RE = re.compile(
    r"\b(?:exterior|outdoors?|street|rooftop|beach|desert|forest|meadow|highway|"
    r"plaza|courtyard|alley|pier|boardwalk|hillside|cliff|park|mountain)\b",
    re.IGNORECASE,
)
_INDOOR_FIXTURE_RE = re.compile(
    r"\b(?:chandelier|ceiling\s+sconce|wall\s+sconce|indoor\s+candlelight|"
    r"flickering\s+candelabra|parlor\s+lamp)\b",
    re.IGNORECASE,
)

_RAW_SNAKE_ENUM_RE = re.compile(
    r"\b(?:medium_close|close_up|camera_angle|camera_move|set_id|shot_type|"
    r"slow_push_in|slow_pull_back|static_locked|audio_listen|lipsync_closeup|"
    r"face_visible|mouth_state|still_scene|motion_action|raw_override|"
    r"identity_anchor_mode|prompt_override|draft_grid_image|set_spot_image)\b"
)

_BRACKET_META_TAG_RE = re.compile(
    r"\[(?:PIN:[^\]]+|BOOKEND:[^\]]+|Diegetic\s+Typography|Lyrics:[^\]]+|"
    r"SECTION:[^\]]+|RULE:[^\]]+)\]",
    re.IGNORECASE,
)

_DANGLING_ARTICLE_RE = re.compile(
    r"(?<![A-Za-z0-9-.])(?:a|an|the|with|of|An|The|With|Of)\s*([,;]|(?:\.(?![A-Za-z])))",
)
_PERIOD_LOWER_RE = re.compile(r"(?<!\.)(?<!\.[A-Za-z])(\.\s+)([a-z])")

_BROKEN_GRAMMAR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("doubled_hyphen_suffix", re.compile(r"\b[a-z]+-(?:in-in|out-out|up-up|back-back)\b", re.I)),
    ("double_period", re.compile(r"(?<!\.)\.\.(?!\.)")),
    ("dangling_article", _DANGLING_ARTICLE_RE),
    ("orphan_punctuation", re.compile(r"(?:^|\s)[,;:]\s|\s+[,;.]")),
    ("wearing_accessories_label", re.compile(r"\bwearing\s+accessories\s*:", re.I)),
    ("camera_on_center_side", re.compile(r"\bcamera\s+on\s+center\s+side\b", re.I)),
)

_ORPHAN_PREP_FRAGMENT_RE = re.compile(
    r"(?:,\s*(?:in|on|at|with|from|into|onto|under|beneath|beside|across|through)\s*"
    r"(?:[,;]|\.(?![A-Za-z]))"
    r"|\b(?:in|on|at|with|from|into|onto|under|beneath|beside|across|through)\s+"
    r"(?:a|an|the|his|her|their)\s*(?:[,;]|\.(?![A-Za-z])))",
    re.IGNORECASE,
)
_MID_WORD_TRUNCATION_RE = re.compile(r"(?:[A-Za-z]{2,}-\s*\Z)")

_SECTION_TAG_PREFIX_RE = re.compile(
    r"\b(?:section\s+style\s+override\s*\[([^\]]+)\]|for\s+(verse\s*\d*|chorus\s*\d*|"
    r"bridge|intro|outro|pre[- ]?chorus)\s+only\s*:)",
    re.IGNORECASE,
)

# Prose-axis trespass patterns: flag when free prose asserts an axis owned by a typed field.
_PROSE_LIGHTING_POLARITY_RE = re.compile(
    r"\b(?:high[- ]key\s+lighting|low[- ]key\s+lighting|chiaroscuro\s+lighting|"
    r"flat\s+studio\s+lighting|rim[- ]lit\s+silhouette\s+lighting)\b",
    re.IGNORECASE,
)

_AUDIO_PRODUCTION_JARGON_RE = re.compile(
    r"\b(?:on\s+the\s+snare|snare\s+(?:hit|hits|crack|drop|roll)|808\s+(?:hit|hits|sub|bass|kick)|"
    r"kick\s+drum|hi[- ]?hat\s+(?:roll|tick|pattern)|sub[- ]?bass\s+drop|sidechain\s+pump|"
    r"reverb\s+tail|eq\s+sweep)\b",
    re.IGNORECASE,
)
_ONSCREEN_INSTRUMENT_CONTEXT_RE = re.compile(
    r"\b(?:drum(?:mer|s|kit|stick|sticks)?|percussion|cymbal|synthesizer|synth\s+rig|"
    r"mixing\s+(?:desk|console|board)|studio\s+console|turntable|dj\s+booth|guitar(?:ist)?|"
    r"bassist|bass\s+(?:guitar|player|amp|strings?)|upright\s+bass|"
    r"piano|keyboard(?:ist)?|band\s+rehearsal)\b",
    re.IGNORECASE,
)

# VisualBible / Asset-prompt invariant helpers.
_AGE_SPAN_RE = re.compile(r"\b(\d{1,2})\s*(?:-|–|to)\s*(\d{1,2})\b", re.IGNORECASE)
_CUTAWAY_VANTAGE_RE = re.compile(
    r"\b(?:cutaway\s+(?:view|cross[- ]?section)|dollhouse\s+(?:view|cutaway)|"
    r"simultaneously\s+showing\s+(?:both\s+)?(?:the\s+)?(?:exterior|outside)\s+and\s+"
    r"(?:the\s+)?(?:interior|inside))\b",
    re.IGNORECASE,
)
_PROP_NEGATIVE_LEAD_RE = re.compile(
    r"^\s*(?:no|not|never|without|zero|avoid)\b",
    re.IGNORECASE,
)
_SHEET_FULL_BODY_RE = re.compile(
    r"\b(?:full[- ]body|head[- ]to[- ]toe|neck[- ]down|full[- ]height)\b",
    re.IGNORECASE,
)
_SHEET_HANDS_FREE_CLOSEUP_RE = re.compile(
    r"\b(?:hands[- ]free|(?:arms|hands)\s+(?:relaxed|resting)\s+at\s+(?:the\s+)?(?:sides|waist)"
    r"|hands\s+relaxed(?:,|\s+and)?\s+out\s+of\s+frame)\b",
    re.IGNORECASE,
)
_WARDROBE_GARMENT_TERMS = (
    r"overcoat|trench\s*coat|raincoat|peacoat|greatcoat|coat|jacket|blazer|parka|"
    r"hoodie|sweater|cardigan|turtleneck|vest|waistcoat|suit|tuxedo|gown|dress|"
    r"jumpsuit|robe|cape|cloak|poncho|kimono|flannel|jersey|blouse|shirt|t[- ]?shirt|"
    r"tee|corset|apron|uniform|fedora|beanie|beret|helmet|crown|scarf|shawl|necktie|"
    r"bowtie|tie"
)
_WARDROBE_GARMENT_RE = re.compile(
    rf"\b(?:{_WARDROBE_GARMENT_TERMS})\b",
    re.IGNORECASE,
)
_WARDROBE_TRANSITION_RE = re.compile(
    r"\b(?:puts?\s+on|putting\s+on|slips?\s+(?:on|into|off)|"
    r"slipping\s+(?:on|into|off)|shrugs?(?:\s+(?:on|into|off))?|"
    r"shrugging(?:\s+(?:on|into|off))?|takes?\s+off|taking\s+off|"
    r"pulls?\s+(?:on|off)|pulling\s+(?:on|off)|removes?|removing|sheds?|shedding|"
    r"dons?|donning|changes?\s+into|changing\s+into|unbuttons?|unbuttoning|"
    r"unzips?|unzipping|(?:drapes?|draping)\s+(?:a|an|the|his|her|their))\b",
    re.IGNORECASE,
)
_WARDROBE_LIFT_GARMENT_RE = re.compile(
    r"\b(?:lifts?|lifting)\s+(?:(?:up|off)\s+)?"
    r"(?:(?!(?:in|on|at|to|into|onto|over|under|beneath|beside|against|with|without|"
    r"while|as|and|or|wearing|through|across|from|for|by|of|toward|towards)\b)"
    r"[A-Za-z][A-Za-z'-]*\s+){0,5}"
    rf"(?P<garment>{_WARDROBE_GARMENT_TERMS})\b",
    re.IGNORECASE,
)
_CLOSEUP_WAIST_PROP_RE = re.compile(
    r"\b(?:(?:slung|hanging|resting|strapped|held|worn|clipped|tucked)\s+at|"
    r"at)\s+(?:his|her|their|the)?\s*(?:hip|hips|waist|knee|knees|feet)\b",
    re.IGNORECASE,
)
_PLATE_ENCLOSURE_RE = re.compile(
    r"\b(?:enclosed|intact\s+(?:building|architecture|facade)|solid\s+walls|"
    r"real[- ]world\s+camera\s+vantage)\b",
    re.IGNORECASE,
)
_PLATE_VEHICLE_CUE_RE = re.compile(r"\bvehicles?(?:\s+hulls?)?\b", re.IGNORECASE)
_NEGATED_PROP_PREFIX_RE = re.compile(
    r"\b(?:no|not|never|without|zero|avoid)\s+(?:(?:a|an|the|any|their|his|her)\s+)?$",
    re.IGNORECASE,
)
_BRACKET_ONLY_LINE_RE = re.compile(r"^\s*\[[^\]]+\]\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class LintIssue:
    """One static lint finding on a shot, bible, asset, or manifest prompt."""

    rule: str
    severity: LintSeverity
    shot_id: str
    modality: LintModality
    message: str
    snippet: str = ""


@dataclass
class LintReport:
    """Aggregated static lint report over a manifest or corpus."""

    manifest_title: str
    total_shots: int
    issues: list[LintIssue] = field(default_factory=list)
    still_word_counts: list[int] = field(default_factory=list)
    motion_word_counts: list[int] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for item in self.issues if item.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for item in self.issues if item.severity == "warning")

    @property
    def by_rule(self) -> dict[str, int]:
        return dict(Counter(item.rule for item in self.issues))

    @property
    def passed(self) -> bool:
        return self.error_count == 0

    def to_dict(self) -> dict[str, object]:
        return {
            "manifest_title": self.manifest_title,
            "total_shots": self.total_shots,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "passed": self.passed,
            "by_rule": self.by_rule,
            "still_words_mean": (
                round(sum(self.still_word_counts) / len(self.still_word_counts), 1)
                if self.still_word_counts
                else 0.0
            ),
            "motion_words_mean": (
                round(sum(self.motion_word_counts) / len(self.motion_word_counts), 1)
                if self.motion_word_counts
                else 0.0
            ),
            "still_words_max": max(self.still_word_counts, default=0),
            "motion_words_max": max(self.motion_word_counts, default=0),
            "issues": [asdict(item) for item in self.issues],
        }


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _excerpt(text: str, match: re.Match[str], radius: int = 36) -> str:
    start = max(0, match.start() - radius)
    end = min(len(text), match.end() + radius)
    return text[start:end].strip()


def _set_is_exterior(manifest: Manifest, shot: Shot) -> bool:
    """Use typed SetDesign.is_exterior when set, else infer conservatively from description."""
    set_design = manifest.visual_bible.find_set(shot.setting)
    if set_design is None:
        return False
    typed_flag = getattr(set_design, "is_exterior", None)
    if isinstance(typed_flag, bool):
        return typed_flag
    combined = f"{set_design.name} {set_design.description}"
    return bool(_EXTERIOR_HINT_RE.search(combined))


def _find_duplicate_sentence(text: str) -> str | None:
    """Return the first repeated normalized sentence (>=16 chars) in ``text``, if any."""
    seen: set[str] = set()
    for sentence in _SENTENCE_SPLIT_RE.split(text.strip()):
        cleaned = " ".join(sentence.strip().rstrip(".!?").split())
        key = cleaned.casefold()
        if len(key) < 16:
            continue
        if key in seen:
            return cleaned[:80]
        seen.add(key)
    return None


def _check_common_hygiene(
    text: str,
    *,
    shot_id: str,
    modality: LintModality,
    issues: list[LintIssue],
) -> None:
    if m := _RAW_SNAKE_ENUM_RE.search(text):
        issues.append(
            LintIssue(
                rule="raw_enum_leak",
                severity="error",
                shot_id=shot_id,
                modality=modality,
                message=f"Raw internal identifier/enum leaked into prompt: {m.group(0)!r}",
                snippet=_excerpt(text, m),
            )
        )
    if m := _BRACKET_META_TAG_RE.search(text):
        issues.append(
            LintIssue(
                rule="bracket_meta_tag_leak",
                severity="error",
                shot_id=shot_id,
                modality=modality,
                message=f"Bracketed control meta-tag leaked into prompt: {m.group(0)!r}",
                snippet=_excerpt(text, m),
            )
        )
    for label, pattern in _BROKEN_GRAMMAR_PATTERNS:
        if m := pattern.search(text):
            issues.append(
                LintIssue(
                    rule="broken_scrubber_grammar",
                    severity="error",
                    shot_id=shot_id,
                    modality=modality,
                    message=f"Broken prompt grammar ({label}): {m.group(0)!r}",
                    snippet=_excerpt(text, m),
                )
            )
    for m in _PERIOD_LOWER_RE.finditer(text):
        if is_safe_period_comma_abbrev(text, m.start()):
            continue
        tail = text[m.start(2) :]
        if len(tail) >= 2 and tail[1].islower():
            issues.append(
                LintIssue(
                    rule="broken_scrubber_grammar",
                    severity="error",
                    shot_id=shot_id,
                    modality=modality,
                    message=f"Broken prompt grammar (period_lowercase_join): {m.group(0)!r}",
                    snippet=_excerpt(text, m),
                )
            )
            break
    for m in _PERIOD_COMMA_JOIN_RE.finditer(text):
        if not is_safe_period_comma_abbrev(text, m.start()):
            issues.append(
                LintIssue(
                    rule="broken_scrubber_grammar",
                    severity="error",
                    shot_id=shot_id,
                    modality=modality,
                    message=f"Broken prompt grammar (period_comma_join): {m.group(0)!r}",
                    snippet=_excerpt(text, m),
                )
            )
            break
    if m := _ORPHAN_PREP_FRAGMENT_RE.search(text):
        issues.append(
            LintIssue(
                rule="orphaned_prepositional_fragment",
                severity="error",
                shot_id=shot_id,
                modality=modality,
                message=f"Orphaned prepositional fragment: {m.group(0)!r}",
                snippet=_excerpt(text, m),
            )
        )
    if m := _MID_WORD_TRUNCATION_RE.search(text):
        issues.append(
            LintIssue(
                rule="mid_word_truncation",
                severity="error",
                shot_id=shot_id,
                modality=modality,
                message=f"Mid-word token truncation at end of prompt: {m.group(0)!r}",
                snippet=_excerpt(text, m),
            )
        )
    if dup := _find_duplicate_sentence(text):
        issues.append(
            LintIssue(
                rule="duplicate_compiled_sentence",
                severity="error",
                shot_id=shot_id,
                modality=modality,
                message=f"Duplicate compiled sentence repeated in prompt: {dup!r}",
                snippet=dup,
            )
        )


def _check_cross_section_leak(
    text: str,
    *,
    shot: Shot,
    modality: Literal["still", "motion"],
    issues: list[LintIssue],
) -> None:
    shot_sec = (shot.section or "").strip().lower()
    if not shot_sec:
        return
    for m in _SECTION_TAG_PREFIX_RE.finditer(text):
        target = (m.group(1) or m.group(2) or "").strip().lower()
        if target and target not in shot_sec and shot_sec not in target:
            issues.append(
                LintIssue(
                    rule="cross_section_rule_leak",
                    severity="error",
                    shot_id=shot.id,
                    modality=modality,
                    message=(
                        f"Rule scoped to section {target!r} leaked into "
                        f"shot in section {shot.section!r}"
                    ),
                    snippet=_excerpt(text, m),
                )
            )


def _norm_prop_text(text: str) -> str:
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.casefold()).split())


def _audio_jargon_exempt_by_bible_props(manifest: Manifest, matched_phrase: str) -> bool:
    """Return True when a matched audio-jargon term names a declared visual-bible prop."""
    props = getattr(manifest.visual_bible, "props", None)
    phrase = _norm_prop_text(matched_phrase)
    if not props or not phrase:
        return False
    core = phrase.removeprefix("on the ").strip()
    needles = {f" {phrase} ", *([f" {core} "] if core and core != phrase else ())}
    for prop in props:
        for raw in (prop.name, prop.id.replace("_", " ").replace("-", " ")):
            cand = _norm_prop_text(raw)
            if len(cand) >= 2 and any(n in f" {cand} " for n in needles):
                return True
    return False


def _first_unexempt_audio_jargon(manifest: Manifest, text: str) -> re.Match[str] | None:
    """Return the first audio-jargon match not exempted by declared visual-bible props."""
    for match in _AUDIO_PRODUCTION_JARGON_RE.finditer(text):
        if not _audio_jargon_exempt_by_bible_props(manifest, match.group(0)):
            return match
    return None


def _check_typed_shot_spec(
    shot: Shot,
    issues: list[LintIssue],
) -> None:
    """Typed-field-first invariant checks on ``Shot`` and ``ShotSpec``."""
    spec = getattr(shot, "spec", None)
    eff_framing = spec.framing if spec is not None and spec.framing is not None else shot.framing

    if shot.type is ShotType.LIPSYNC and eff_framing is Framing.WIDE:
        issues.append(
            LintIssue(
                rule="lipsync_framing_violation",
                severity="error",
                shot_id=shot.id,
                modality="still",
                message="Lip-sync shot uses WIDE framing (must be <= medium_close)",
            )
        )

    if spec is None:
        return

    if (
        shot.type is ShotType.LIPSYNC
        and spec.face_visibility is not None
        and spec.face_visibility in _MOUTH_HIDING_VISIBILITY
    ):
        issues.append(
            LintIssue(
                rule="spec_lipsync_face_visibility_conflict",
                severity="error",
                shot_id=shot.id,
                modality="still",
                message=(
                    f"Lip-sync ShotSpec requests mouth-hiding face_visibility="
                    f"{spec.face_visibility.value!r}"
                ),
            )
        )

    if (
        shot.type is ShotType.LIPSYNC
        and not shot.lock_mouth
        and spec.mouth_state is MouthStateMode.CLOSED
    ):
        issues.append(
            LintIssue(
                rule="spec_lipsync_mouth_state_conflict",
                severity="error",
                shot_id=shot.id,
                modality="motion",
                message="Lip-sync ShotSpec sets mouth_state='closed' while lock_mouth is False",
            )
        )

    still_scene = str(spec.still_scene or "")
    if (
        eff_framing is Framing.CLOSE_UP
        and shot.type.shows_singer
        and still_scene
        and (m := _CLOSEUP_LOWER_BODY_STAGING_RE.search(still_scene))
    ):
        issues.append(
            LintIssue(
                rule="prose_axis_trespass",
                severity="error",
                shot_id=shot.id,
                modality="still",
                message=(
                    f"still_scene on CLOSE_UP singer shot asserts lower-body/full-height "
                    f"staging ({m.group(0)!r})"
                ),
                snippet=_excerpt(still_scene, m),
            )
        )

    if (facts := current_motion_facts(spec)) is not None:
        eff_cam = spec.camera_move
        typed_checks: tuple[tuple[bool, str, LintModality, str], ...] = (
            (
                facts.liquid_or_multi_stage is True and not shot.allow_cuts,
                "liquid_or_multi_stage_motion",
                "motion",
                "Motion requests active liquid physics or multi-stage actions in one take; "
                "simplify to one continuous stage or split across cuts.",
            ),
            (
                facts.static_prop_moves is True
                and shot.type is ShotType.BROLL
                and bool(shot.props)
                and eff_cam is CameraMove.STATIC,
                "broll_static_prop_drift",
                "motion",
                "Locked-off B-roll shot animates a resting hero prop; keep props stationary.",
            ),
            (
                facts.doorway_parallax is True and eff_cam not in (None, CameraMove.STATIC),
                "doorway_parallax_hazard",
                "motion",
                "Moving camera pushes through a narrow doorway/threshold; stage cleanly or lock.",
            ),
            (
                facts.mood_mismatch is True,
                "mood_tone_mismatch",
                "still",
                "Shot mood/expression clashes with the declared section tone.",
            ),
        )
        for triggered, rule, mod, msg in typed_checks:
            if triggered:
                issues.append(LintIssue(rule, "warning", shot.id, mod, msg))


def _is_ambient_singing_match(text: str, match: re.Match[str]) -> bool:
    """True when a bare ``sing(s|ing)`` match has an inanimate/ambient local clause subject."""
    matched = match.group(0)
    if not matched.casefold().startswith("sing") or _VOCAL_HUMAN_ONLY_RE.search(matched):
        return False
    before = text[: match.start()]
    seps = list(_CLAUSE_BOUNDARY_RE.finditer(before))
    last_sep = seps[-1] if seps else None
    clause_prefix = before[last_sep.end() :] if last_sep is not None else before
    if not clause_prefix.strip() and last_sep is not None and last_sep.group(0) == ",":
        prev_sep = seps[-2] if len(seps) >= 2 else None
        clause_prefix = (
            before[prev_sep.end() : last_sep.start()] if prev_sep else before[: last_sep.start()]
        )
    raw_tokens = re.findall(r"[A-Za-z]+", clause_prefix)
    tokens = [tok.casefold() for tok in raw_tokens]
    if not tokens or any(tok in _HUMAN_SINGING_SUBJECTS for tok in tokens):
        return False
    if any(
        tok in ("and", "or")
        and raw_tokens[i + 1][0].isupper()
        and tokens[i + 1] not in _AMBIENT_SINGING_SUBJECTS
        for i, tok in enumerate(tokens[:-1])
    ):
        return False
    max_subj_idx = 4 if tokens[0] in _CLAUSE_DETERMINERS else 3
    for idx, tok in enumerate(tokens[: max_subj_idx + 1]):
        if tok in _CLAUSE_PREPOSITIONS or (idx > 0 and tok in _CLAUSE_DETERMINERS):
            return False
        if tok in _AMBIENT_SINGING_SUBJECTS:
            return True
    return False


def find_closed_mouth_vocal_leak(text: str) -> re.Match[str] | None:
    """Return the first non-ambient closed-mouth vocal-leak match in ``text``, if any."""
    for match in _CLOSED_MOUTH_VOCAL_LEAK_RE.finditer(text or ""):
        if not _is_ambient_singing_match(text, match):
            return match
    return None


def scrub_closed_mouth_vocal_leaks(text: str) -> str:
    """Remove non-ambient closed-mouth vocal-leak matches from ``text``."""
    return _CLOSED_MOUTH_VOCAL_LEAK_RE.sub(
        lambda m: m.group(0) if _is_ambient_singing_match(text, m) else "",
        text,
    )


def _check_prose_axis_trespass(
    shot: Shot,
    issues: list[LintIssue],
) -> None:
    """Flag bounded free-prose fields that assert an axis owned by a typed ShotSpec field."""
    spec = getattr(shot, "spec", None)
    if spec is None:
        return
    still_scene = str(getattr(spec, "still_scene", "") or "")
    motion_action = str(getattr(spec, "motion_action", "") or "")

    if still_scene:
        if m := _FRAMING_ANY_RE.search(still_scene):
            issues.append(
                LintIssue(
                    rule="prose_axis_trespass",
                    severity="error",
                    shot_id=shot.id,
                    modality="still",
                    message=(
                        f"still_scene prose asserts framing ({m.group(0)!r}), "
                        "which is owned by typed framing"
                    ),
                    snippet=_excerpt(still_scene, m),
                )
            )
        if m := _PROSE_LIGHTING_POLARITY_RE.search(still_scene):
            issues.append(
                LintIssue(
                    rule="prose_axis_trespass",
                    severity="warning",
                    shot_id=shot.id,
                    modality="still",
                    message=(
                        f"still_scene prose asserts lighting polarity ({m.group(0)!r}), "
                        "which is owned by typed lighting"
                    ),
                    snippet=_excerpt(still_scene, m),
                )
            )

    if motion_action:
        if m := _CAMERA_DYNAMIC_RE.search(motion_action):
            issues.append(
                LintIssue(
                    rule="prose_axis_trespass",
                    severity="error",
                    shot_id=shot.id,
                    modality="motion",
                    message=(
                        f"motion_action prose asserts camera motion ({m.group(0)!r}), "
                        "which is owned by typed camera_move"
                    ),
                    snippet=_excerpt(motion_action, m),
                )
            )
        if m := _CAMERA_STATIC_RE.search(motion_action):
            issues.append(
                LintIssue(
                    rule="prose_axis_trespass",
                    severity="error",
                    shot_id=shot.id,
                    modality="motion",
                    message=(
                        f"motion_action prose asserts static camera ({m.group(0)!r}), "
                        "which is owned by typed camera_move"
                    ),
                    snippet=_excerpt(motion_action, m),
                )
            )
        is_closed_mouth = shot.lock_mouth or spec.mouth_state is MouthStateMode.CLOSED
        if (
            (m := _MOUTH_CLOSED_RE.search(motion_action))
            or (m := _MOUTH_SINGING_RE.search(motion_action))
            or (is_closed_mouth and (m := find_closed_mouth_vocal_leak(motion_action)))
        ):
            issues.append(
                LintIssue(
                    rule="prose_axis_trespass",
                    severity="error",
                    shot_id=shot.id,
                    modality="motion",
                    message=(
                        f"motion_action prose asserts mouth state ({m.group(0)!r}), "
                        "which is owned by typed mouth_state"
                    ),
                    snippet=_excerpt(motion_action, m),
                )
            )


def check_retry_prose_trespass(
    shot: Shot,
    kind: AssetKind,
    prose: str,
    *,
    effective_framing: Framing | None = None,
) -> list[LintIssue]:
    """Validate bounded retry prose against typed-axis trespass rules (e.g. ``lips closed``)."""
    text = (prose or "").strip()
    if not text:
        return []
    issues: list[LintIssue] = []
    framing = effective_framing or (
        shot.spec.framing
        if shot.spec is not None and shot.spec.framing is not None
        else shot.framing
    )
    if kind is AssetKind.STILL:
        if m := _FRAMING_ANY_RE.search(text):
            issues.append(
                LintIssue(
                    rule="prose_axis_trespass",
                    severity="error",
                    shot_id=shot.id,
                    modality="still",
                    message=(
                        f"retry still_scene asserts framing ({m.group(0)!r}); "
                        "use RetryOverride.framing instead"
                    ),
                    snippet=_excerpt(text, m),
                )
            )
        if (
            framing is Framing.CLOSE_UP
            and shot.type.shows_singer
            and (m := _CLOSEUP_LOWER_BODY_STAGING_RE.search(text))
        ):
            issues.append(
                LintIssue(
                    rule="prose_axis_trespass",
                    severity="error",
                    shot_id=shot.id,
                    modality="still",
                    message=(
                        f"retry still_scene on CLOSE_UP singer shot asserts lower-body staging "
                        f"({m.group(0)!r})"
                    ),
                    snippet=_excerpt(text, m),
                )
            )
    else:
        if (m := _CAMERA_DYNAMIC_RE.search(text)) or (m := _CAMERA_STATIC_RE.search(text)):
            issues.append(
                LintIssue(
                    rule="prose_axis_trespass",
                    severity="error",
                    shot_id=shot.id,
                    modality="motion",
                    message=(
                        f"retry motion_action asserts camera motion ({m.group(0)!r}); "
                        "use RetryOverride.camera_move instead"
                    ),
                    snippet=_excerpt(text, m),
                )
            )
        is_closed_mouth = shot.lock_mouth or (
            shot.spec is not None and shot.spec.mouth_state is MouthStateMode.CLOSED
        )
        if (
            (m := _MOUTH_CLOSED_RE.search(text))
            or (m := _MOUTH_SINGING_RE.search(text))
            or (is_closed_mouth and (m := find_closed_mouth_vocal_leak(text)))
        ):
            issues.append(
                LintIssue(
                    rule="prose_axis_trespass",
                    severity="error",
                    shot_id=shot.id,
                    modality="motion",
                    message=(
                        f"retry motion_action asserts mouth state ({m.group(0)!r}), "
                        "which is owned by typed mouth_state"
                    ),
                    snippet=_excerpt(text, m),
                )
            )
    return issues


def lint_visual_bible(manifest: Manifest) -> list[LintIssue]:
    """Check typed ``VisualBible`` invariants before asset or shot generation.

    Verifies single locked apparent age per character, single lighting state and
    single interior/exterior vantage per set (including vantage-only dressing),
    and affirmative prop descriptions.
    """
    issues: list[LintIssue] = []

    # 1. Character apparent-age consistency.
    characters = (
        list(manifest.characters.items())
        if manifest.characters
        else ([("lead", manifest.character)] if manifest.character.appearance.strip() else [])
    )
    for cid, char in characters:
        age_text = (char.age or "").strip()
        if age_text:
            span_m = _AGE_SPAN_RE.search(age_text)
            if span_m is not None:
                lo, hi = int(span_m.group(1)), int(span_m.group(2))
                if hi - lo > 12:
                    issues.append(
                        LintIssue(
                            rule="bible_conflicting_character_age",
                            severity="error",
                            shot_id=f"char_{cid}",
                            modality="bible",
                            message=(
                                f"Character {cid!r} specifies multi-decade age span {age_text!r}; "
                                "lock one apparent age per character sheet."
                            ),
                            snippet=age_text,
                        )
                    )
            explicit_band = age_band_from_text(age_text)
            appearance_band = age_band_from_text(char.appearance or "")
            if (
                explicit_band not in (AgeBand.UNKNOWN,)
                and appearance_band not in (AgeBand.UNKNOWN,)
                and {explicit_band, appearance_band} == {AgeBand.YOUTH, AgeBand.MATURE}
            ):
                issues.append(
                    LintIssue(
                        rule="bible_conflicting_character_age",
                        severity="error",
                        shot_id=f"char_{cid}",
                        modality="bible",
                        message=(
                            f"Character {cid!r} age={age_text!r} ({explicit_band.value}) "
                            f"conflicts with appearance age cue ({appearance_band.value})."
                        ),
                        snippet=age_text,
                    )
                )

    # 2. Set lighting, single interior/exterior vantage, and vantage-only dressing.
    from mvdirector.planning import prompts as _prompts

    for idx, s in enumerate(manifest.visual_bible.settings):
        set_key = f"set_{idx}"
        lighting_text = (s.lighting or "").strip()
        desc_text_for_people = (s.description or "").strip()
        if _prompts.has_people_clause_in_set_desc(desc_text_for_people):
            issues.append(
                LintIssue(
                    rule="bible_set_description_contains_people",
                    severity="warning",
                    shot_id=set_key,
                    modality="bible",
                    message=(
                        f"Set {s.name!r} description stages people or a crowd; location "
                        "descriptions should describe only empty physical space."
                    ),
                    snippet=desc_text_for_people[:80],
                )
            )
        if (
            lighting_text
            and _DAY_BRIGHT_RE.search(lighting_text)
            and _NIGHT_DARK_RE.search(lighting_text)
        ):
            issues.append(
                LintIssue(
                    rule="bible_set_lighting_conflict",
                    severity="error",
                    shot_id=set_key,
                    modality="bible",
                    message=(
                        f"Set {s.name!r} lighting mixes bright daylight and dark night states."
                    ),
                    snippet=lighting_text[:80],
                )
            )
        if m := _CUTAWAY_VANTAGE_RE.search(s.description or ""):
            issues.append(
                LintIssue(
                    rule="bible_set_vantage_conflict",
                    severity="error",
                    shot_id=set_key,
                    modality="bible",
                    message=(
                        f"Set {s.name!r} mixes exterior and interior cutaway vantage: "
                        f"{m.group(0)!r}"
                    ),
                    snippet=_excerpt(s.description, m),
                )
            )
        if s.is_exterior is True:
            if m := _INDOOR_FIXTURE_RE.search(s.description or ""):
                issues.append(
                    LintIssue(
                        rule="bible_set_vantage_conflict",
                        severity="error",
                        shot_id=set_key,
                        modality="bible",
                        message=(
                            f"Exterior set {s.name!r} description includes indoor fixture "
                            f"{m.group(0)!r}"
                        ),
                        snippet=_excerpt(s.description, m),
                    )
                )
            for item in s.set_dressing:
                if m := _INDOOR_FIXTURE_RE.search(item):
                    issues.append(
                        LintIssue(
                            rule="bible_set_dressing_vantage_conflict",
                            severity="error",
                            shot_id=set_key,
                            modality="bible",
                            message=(
                                f"Exterior set {s.name!r} set_dressing includes indoor fixture "
                                f"{m.group(0)!r}"
                            ),
                            snippet=item[:80],
                        )
                    )

    # 3. Affirmative prop descriptions + hero props kept out of character invariants.
    for prop in manifest.visual_bible.props:
        desc = (prop.description or "").strip()
        if not desc or _PROP_NEGATIVE_LEAD_RE.search(desc):
            issues.append(
                LintIssue(
                    rule="bible_prop_negative_description",
                    severity="warning",
                    shot_id=f"prop_{prop.id}",
                    modality="bible",
                    message=(
                        f"Prop {prop.id!r} description should affirmatively state physical form "
                        "and materials."
                    ),
                    snippet=desc[:80],
                )
            )

    declared_props = [
        (prop.id, prop.name.strip())
        for prop in manifest.visual_bible.props
        if len(prop.name.strip()) >= 4
    ]
    if declared_props:
        for cid, char in characters:
            inv_text = (char.invariants or "").strip()
            if not inv_text:
                continue
            for prop_id, prop_name in declared_props:
                pat = re.compile(rf"\b{re.escape(prop_name)}\b", re.IGNORECASE)
                match = pat.search(inv_text)
                if match is None:
                    continue
                # Skip negated exclusions directly preceding the prop (e.g. "without <prop>").
                prefix = inv_text[max(0, match.start() - 32) : match.start()]
                if _NEGATED_PROP_PREFIX_RE.search(prefix):
                    continue
                issues.append(
                    LintIssue(
                        rule="bible_character_invariant_contains_hero_prop",
                        severity="warning",
                        shot_id=f"char_{cid}",
                        modality="bible",
                        message=(
                            f"Character {cid!r} invariants reference declared hero prop "
                            f"{prop_name!r} ({prop_id}); keep handheld hero props out of "
                            "character invariants so turnaround sheets stay prop-free."
                        ),
                        snippet=_excerpt(inv_text, match),
                    )
                )

    # 4. Permanent character invariants must not claim state-bound removable accessories.
    from mvdirector.planning.wardrobe import find_invariant_accessory_conflicts

    for cid, char in characters:
        for c in find_invariant_accessory_conflicts(char):
            msg = (
                f"Character {cid!r} invariants claim state-bound accessory {c.accessory!r} "
                f"(present={list(c.present_states)}, absent={list(c.absent_states)}); "
                "move removable items to wardrobe[].accessories."
            )
            issues.append(
                LintIssue(
                    "bible_invariant_wardrobe_accessory_conflict",
                    "warning",
                    f"char_{cid}",
                    "bible",
                    msg,
                    c.accessory[:80],
                )
            )

    return issues


def lint_asset_prompts(
    manifest: Manifest,
    *,
    sheet_layout: str = "grid",
) -> list[LintIssue]:
    """Lint generated character-sheet and set-plate prompts before asset generation."""
    from mvdirector.planning import prompts as _prompts

    issues: list[LintIssue] = []

    char_ids = (
        list(manifest.characters.keys())
        if manifest.characters
        else ([None] if manifest.character.appearance.strip() else [])
    )
    for cid in char_ids:
        label = f"sheet_{cid or 'lead'}"
        try:
            sp = _prompts.sheet_prompt(manifest, sheet_layout, character_id=cid)
        except Exception:  # noqa: BLE001
            continue
        _check_common_hygiene(sp, shot_id=label, modality="asset", issues=issues)
        if not _SHEET_FULL_BODY_RE.search(sp):
            issues.append(
                LintIssue(
                    rule="sheet_missing_full_body_cue",
                    severity="warning",
                    shot_id=label,
                    modality="asset",
                    message="Character sheet prompt lacks an explicit full-body framing cue.",
                    snippet=sp[:80],
                )
            )
        if sheet_layout in ("grid", "row") and not _SHEET_HANDS_FREE_CLOSEUP_RE.search(sp):
            issues.append(
                LintIssue(
                    rule="sheet_missing_hands_free_closeup_cue",
                    severity="warning",
                    shot_id=label,
                    modality="asset",
                    message=(
                        "Character sheet prompt with close-up portrait lacks a relaxed "
                        "lower-frame posture guardrail."
                    ),
                    snippet=sp[:80],
                )
            )

    for idx, s in enumerate(manifest.visual_bible.settings):
        label = f"plate_{idx}"
        try:
            pp = _prompts.plate_prompt(manifest, s.name)
        except Exception:  # noqa: BLE001
            continue
        _check_common_hygiene(pp, shot_id=label, modality="asset", issues=issues)
        if s.is_exterior is True and (m := _INDOOR_FIXTURE_RE.search(pp)):
            issues.append(
                LintIssue(
                    rule="exterior_indoor_fixture_conflict",
                    severity="error",
                    shot_id=label,
                    modality="asset",
                    message=(
                        f"Exterior set plate {s.name!r} contains indoor fixture cue {m.group(0)!r}"
                    ),
                    snippet=_excerpt(pp, m),
                )
            )
        if not _PLATE_ENCLOSURE_RE.search(pp):
            issues.append(
                LintIssue(
                    rule="plate_missing_enclosure_guardrail",
                    severity="warning",
                    shot_id=label,
                    modality="asset",
                    message=f"Set plate prompt for {s.name!r} lacks enclosure/vantage guardrail.",
                    snippet=pp[:80],
                )
            )
        if not _prompts.set_mentions_vehicle(s.name, s.description or "", s.set_dressing) and (
            vm := _PLATE_VEHICLE_CUE_RE.search(pp)
        ):
            issues.append(
                LintIssue(
                    rule="plate_unrequested_vehicle_injection",
                    severity="error",
                    shot_id=label,
                    modality="asset",
                    message=(
                        f"Set plate prompt for non-vehicle set {s.name!r} injects vehicle cue "
                        f"{vm.group(0)!r}."
                    ),
                    snippet=_excerpt(pp, vm),
                )
            )

    return issues


# Garment words that are also common non-garment words in scene prose ("uniform light",
# "crown of her head", "kneels to tie", "Cape Town"). Pass A rewrites wardrobe tags from these
# tokens, so a homograph must never count as a garment.
_GARMENT_NON_WEAR_SUFFIX_RE = re.compile(
    r"^(?:[\s-]+(?:of|molding|moulding|dye[ds]?)"
    r"|-(?:in|out|up|down|break(?:er|ing)?|rack|hanger|hook|rod|beam))\b",
    re.IGNORECASE,
)
_NON_GARMENT_TIE_PREFIX_RE = re.compile(
    r"\b(?:railway|railroad|rail|track|sleeper|cable|zip|hair|twist|wall|cross)[\s-]+$",
    re.IGNORECASE,
)
_GARMENT_INFINITIVE_PREFIX_RE = re.compile(r"\bto\s+$", re.IGNORECASE)
_GARMENT_NEXT_WORD_RE = re.compile(r"^\s+([A-Za-z]+)")
_UNIFORM_NOUN_FOLLOWERS = frozenset(
    {"and", "with", "as", "while", "or", "that", "which", "in", "on", "at", "is", "was"}
)


def _is_non_garment_use(text: str, match: re.Match[str]) -> bool:
    word = match.group(0)
    after = text[match.end() :]
    if _GARMENT_NON_WEAR_SUFFIX_RE.match(after):
        return True
    prefix_window = text[max(0, match.start() - 16) : match.start()]
    if _GARMENT_INFINITIVE_PREFIX_RE.search(prefix_window):
        return True
    if word.casefold() == "tie" and _NON_GARMENT_TIE_PREFIX_RE.search(prefix_window):
        return True
    before = text[: match.start()].rstrip()
    if word[:1].isupper() and before and before[-1] not in ".!?:;\"'(":
        return True  # mid-sentence proper noun (Cape Town, New Jersey)
    if word.casefold() == "uniform":
        nxt = _GARMENT_NEXT_WORD_RE.match(after)
        if (
            nxt
            and nxt.group(1).casefold() not in _UNIFORM_NOUN_FOLLOWERS
            and not _WARDROBE_GARMENT_RE.fullmatch(nxt.group(1))
        ):
            return True  # adjective use ("uniform light", "uniform grey haze")
    return False


def _garment_tokens(text: str) -> set[str]:
    """Extract normalized garment nouns from wardrobe descriptions or shot prose."""
    out: set[str] = set()
    for match in _WARDROBE_GARMENT_RE.finditer(text or ""):
        prefix = (text or "")[max(0, match.start() - 28) : match.start()]
        if _NEGATED_PROP_PREFIX_RE.search(prefix):
            continue
        if _is_non_garment_use(text, match):
            continue
        tok = re.sub(r"[\s-]+", "", match.group(0).casefold())
        if tok in ("overcoat", "trenchcoat", "raincoat", "peacoat", "greatcoat"):
            out.add(tok)
            out.add("coat")
        elif tok == "tshirt":
            out.add("tee")
        elif tok in ("necktie", "bowtie"):
            out.add(tok)
            out.add("tie")
        else:
            out.add(tok)
    return out


def _has_wardrobe_transition(text: str) -> bool:
    """True when ``text`` depicts putting on, removing, or lifting a garment."""
    if _WARDROBE_TRANSITION_RE.search(text):
        return True
    for m in _WARDROBE_LIFT_GARMENT_RE.finditer(text):
        g_start, g_end = m.span("garment")
        garment_match = _WARDROBE_GARMENT_RE.match(text, g_start, g_end)
        if garment_match is not None and not _is_non_garment_use(text, garment_match):
            return True
    return False


def detect_wardrobe_look_mismatch(
    manifest: Manifest,
    shot: Shot,
) -> tuple[str | None, str, str, str] | None:
    """Detect when a shot's still prose unmistakably depicts a different declared wardrobe state.

    Returns ``(character_id, current_state_id, target_state_id, matched_garment)`` or ``None``.
    Skips explicit dressing/undressing transition beats and ambiguous garment overlaps.
    """
    if not shot.type.shows_singer:
        return None
    if manifest.characters:
        cid = shot.character
        if cid is None and len(manifest.characters) == 1:
            cid = manifest.primary_character_id()
        if not cid or cid not in manifest.characters:
            return None
        char = manifest.characters[cid]
        current_id = (
            shot.character_wardrobes.get(cid)
            or shot.wardrobe
            or (char.wardrobe[0].id if char.wardrobe else None)
        )
    else:
        cid = None
        char = manifest.character
        current_id = shot.wardrobe or (char.wardrobe[0].id if char.wardrobe else None)

    if not current_id or len(char.wardrobe) < 2:
        return None

    shot_text = (
        shot.spec.still_scene
        if shot.spec is not None and shot.spec.still_scene.strip()
        else shot.still_prompt
    )
    if not shot_text or _has_wardrobe_transition(shot_text):
        return None

    state_tokens: dict[str, set[str]] = {
        ws.id: _garment_tokens(f"{ws.id}. {ws.description}") for ws in char.wardrobe
    }
    if current_id not in state_tokens:
        return None

    exclusive: dict[str, set[str]] = {}
    for sid, toks in state_tokens.items():
        others = set().union(*(t for k, t in state_tokens.items() if k != sid))
        exclusive[sid] = toks - others

    prose_tokens = _garment_tokens(shot_text)
    if not prose_tokens:
        return None
    if prose_tokens & exclusive[current_id]:
        return None

    matched_targets: list[tuple[str, str]] = []
    for sid, excl in exclusive.items():
        if sid == current_id or not excl:
            continue
        overlap = sorted(prose_tokens & excl)
        if overlap:
            matched_targets.append((sid, overlap[0]))
    if len(matched_targets) != 1:
        return None
    target_id, matched_garment = matched_targets[0]
    return cid, current_id, target_id, matched_garment


def lint_shot_prompts(
    manifest: Manifest,
    shot: Shot,
    *,
    still_prompt: str,
    motion_prompt: str,
    max_still_words: int = STILL_MAX_WORDS,
    max_motion_words: int = MOTION_MAX_WORDS,
    max_prompt_chars: int | None = None,
) -> list[LintIssue]:
    """Run all static prompt lint checks on one shot's typed spec and composed prompts."""
    issues: list[LintIssue] = []

    # Typed-field checks first.
    _check_typed_shot_spec(shot, issues)

    # --- Still prompt checks ---
    if still_prompt:
        _check_common_hygiene(still_prompt, shot_id=shot.id, modality="still", issues=issues)
        _check_cross_section_leak(still_prompt, shot=shot, modality="still", issues=issues)

        if (w_m := _FRAMING_WIDE_RE.search(still_prompt)) and (
            c_m := _FRAMING_CLOSE_RE.search(still_prompt)
        ):
            issues.append(
                LintIssue(
                    rule="contradictory_framing",
                    severity="error",
                    shot_id=shot.id,
                    modality="still",
                    message=(
                        f"Still prompt mixes wide ({w_m.group(0)!r}) and close-up "
                        f"({c_m.group(0)!r}) framing"
                    ),
                    snippet=f"{w_m.group(0)} ... {c_m.group(0)}",
                )
            )

        framing_hits = _FRAMING_ANY_RE.findall(still_prompt)
        if len(framing_hits) >= 3:
            issues.append(
                LintIssue(
                    rule="duplicate_framing",
                    severity="warning",
                    shot_id=shot.id,
                    modality="still",
                    message=f"Still prompt repeats framing language {len(framing_hits)} times",
                    snippet=", ".join(framing_hits[:4]),
                )
            )

        if (d_m := _DAY_BRIGHT_RE.search(still_prompt)) and (
            n_m := _NIGHT_DARK_RE.search(still_prompt)
        ):
            issues.append(
                LintIssue(
                    rule="contradictory_lighting",
                    severity="error",
                    shot_id=shot.id,
                    modality="still",
                    message=(
                        f"Still prompt mixes bright daylight ({d_m.group(0)!r}) and "
                        f"dark night ({n_m.group(0)!r}) lighting"
                    ),
                    snippet=f"{d_m.group(0)} ... {n_m.group(0)}",
                )
            )

        if _set_is_exterior(manifest, shot) and (f_m := _INDOOR_FIXTURE_RE.search(still_prompt)):
            issues.append(
                LintIssue(
                    rule="exterior_indoor_fixture_conflict",
                    severity="error",
                    shot_id=shot.id,
                    modality="still",
                    message=(
                        f"Exterior set {shot.setting!r} contains indoor fixture cue "
                        f"{f_m.group(0)!r}"
                    ),
                    snippet=_excerpt(still_prompt, f_m),
                )
            )

        if (t_m := _DIEGETIC_TEXT_RE.search(still_prompt)) and (
            nt_m := _NO_TEXT_OVERLAY_RE.search(still_prompt)
        ):
            issues.append(
                LintIssue(
                    rule="diegetic_text_clash",
                    severity="error",
                    shot_id=shot.id,
                    modality="still",
                    message=(
                        f"Diegetic text cue ({t_m.group(0)!r}) conflicts with {nt_m.group(0)!r}"
                    ),
                    snippet=f"{t_m.group(0)} ... {nt_m.group(0)}",
                )
            )

        still_words = _word_count(still_prompt)
        if still_words > max_still_words:
            issues.append(
                LintIssue(
                    rule="still_word_budget_overrun",
                    severity="warning",
                    shot_id=shot.id,
                    modality="still",
                    message=f"Still prompt has {still_words} words (budget <= {max_still_words})",
                )
            )
        if max_prompt_chars is not None and len(still_prompt) > max_prompt_chars:
            issues.append(
                LintIssue(
                    rule="prompt_char_budget_overrun",
                    severity="error",
                    shot_id=shot.id,
                    modality="still",
                    message=(
                        f"Still prompt is {len(still_prompt)} chars (limit <= {max_prompt_chars})"
                    ),
                )
            )

    # --- Motion prompt checks ---
    if motion_prompt:
        _check_common_hygiene(motion_prompt, shot_id=shot.id, modality="motion", issues=issues)
        _check_cross_section_leak(motion_prompt, shot=shot, modality="motion", issues=issues)

        if (
            aj_m := _first_unexempt_audio_jargon(manifest, motion_prompt)
        ) and not _ONSCREEN_INSTRUMENT_CONTEXT_RE.search(f"{still_prompt} {motion_prompt}"):
            issues.append(
                LintIssue(
                    rule="audio_jargon_in_visual_prompt",
                    severity="warning",
                    shot_id=shot.id,
                    modality="motion",
                    message=(
                        f"Motion prompt contains audio-production jargon ({aj_m.group(0)!r}); "
                        "describe visible physical movement instead."
                    ),
                    snippet=_excerpt(motion_prompt, aj_m),
                )
            )

        if (s_m := _CAMERA_STATIC_RE.search(motion_prompt)) and (
            d_m := _CAMERA_DYNAMIC_RE.search(motion_prompt)
        ):
            issues.append(
                LintIssue(
                    rule="contradictory_camera_motion",
                    severity="error",
                    shot_id=shot.id,
                    modality="motion",
                    message=(
                        f"Motion prompt mixes static camera ({s_m.group(0)!r}) and "
                        f"dynamic motion ({d_m.group(0)!r})"
                    ),
                    snippet=f"{s_m.group(0)} ... {d_m.group(0)}",
                )
            )

        if (mc_m := _MOUTH_CLOSED_RE.search(motion_prompt)) and (
            ms_m := _MOUTH_SINGING_RE.search(motion_prompt)
        ):
            issues.append(
                LintIssue(
                    rule="contradictory_mouth_state",
                    severity="error",
                    shot_id=shot.id,
                    modality="motion",
                    message=(
                        f"Motion prompt mixes closed mouth ({mc_m.group(0)!r}) and "
                        f"open-mouth singing ({ms_m.group(0)!r})"
                    ),
                    snippet=f"{mc_m.group(0)} ... {ms_m.group(0)}",
                )
            )

        motion_words = _word_count(motion_prompt)
        if motion_words > max_motion_words:
            issues.append(
                LintIssue(
                    rule="motion_word_budget_overrun",
                    severity="warning",
                    shot_id=shot.id,
                    modality="motion",
                    message=(
                        f"Motion prompt has {motion_words} words (budget <= {max_motion_words})"
                    ),
                )
            )
        if max_prompt_chars is not None and len(motion_prompt) > max_prompt_chars:
            issues.append(
                LintIssue(
                    rule="prompt_char_budget_overrun",
                    severity="error",
                    shot_id=shot.id,
                    modality="motion",
                    message=(
                        f"Motion prompt is {len(motion_prompt)} chars (limit <= {max_prompt_chars})"
                    ),
                )
            )

    if (
        still_prompt
        and (aj_s := _first_unexempt_audio_jargon(manifest, still_prompt))
        and not _ONSCREEN_INSTRUMENT_CONTEXT_RE.search(f"{still_prompt} {motion_prompt}")
    ):
        issues.append(
            LintIssue(
                rule="audio_jargon_in_visual_prompt",
                severity="warning",
                shot_id=shot.id,
                modality="still",
                message=(
                    f"Still prompt contains audio-production jargon ({aj_s.group(0)!r}); "
                    "describe visible physical action instead."
                ),
                snippet=_excerpt(still_prompt, aj_s),
            )
        )

    _check_prose_axis_trespass(shot, issues)

    if (
        shot.type is ShotType.BROLL
        and manifest.characters
        and not shot.characters
        and not shot.character
    ):
        from mvdirector.planning import planner as _planner

        raw_parts = [still_prompt, motion_prompt]
        if shot.spec is not None:
            raw_parts.extend([shot.spec.still_scene, shot.spec.motion_action])
        leaked = _planner._broll_mentions_cast(
            " ".join(p for p in raw_parts if p), manifest.characters
        )
        if leaked:
            issues.append(
                LintIssue(
                    rule="broll_names_unbound_character",
                    severity="error",
                    shot_id=shot.id,
                    modality="still",
                    message=(
                        f"B-roll shot names declared character(s) {', '.join(leaked)} without "
                        "character reference bindings."
                    ),
                    snippet=", ".join(leaked),
                )
            )

    mismatch = detect_wardrobe_look_mismatch(manifest, shot)
    if mismatch is not None:
        _, cur_wardrobe, target_wardrobe, garment = mismatch
        issues.append(
            LintIssue(
                rule="wardrobe_look_mismatch",
                severity="warning",
                shot_id=shot.id,
                modality="still",
                message=(
                    f"Shot wardrobe state is {cur_wardrobe!r}, but still prose explicitly "
                    f"depicts {garment!r} exclusive to wardrobe state {target_wardrobe!r}."
                ),
                snippet=f"{cur_wardrobe}->{target_wardrobe} ({garment})",
            )
        )

    eff_framing = (
        shot.spec.framing
        if shot.spec is not None and shot.spec.framing is not None
        else shot.framing
    )
    if (
        shot.type is ShotType.LIPSYNC
        and eff_framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE)
        and shot.props
    ):
        scene_text = (
            shot.spec.still_scene
            if shot.spec is not None and shot.spec.still_scene.strip()
            else still_prompt
        )
        if wm := _CLOSEUP_WAIST_PROP_RE.search(scene_text or ""):
            issues.append(
                LintIssue(
                    rule="closeup_waist_prop_clash",
                    severity="warning",
                    shot_id=shot.id,
                    modality="still",
                    message=(
                        f"{eff_framing.value} lip-sync shot stages declared prop(s) at waist/hip "
                        "level, risking cropped props or undersize face framing."
                    ),
                    snippet=_excerpt(scene_text, wm),
                )
            )

    return issues


def lint_manifest_prompts(
    manifest: Manifest,
    *,
    compose_still: Callable[[Manifest, Shot], str] | None = None,
    compose_motion: Callable[[Manifest, Shot], str] | None = None,
    composed_by_shot: Mapping[str, tuple[str, str]] | None = None,
    max_still_words: int = STILL_MAX_WORDS,
    max_motion_words: int = MOTION_MAX_WORDS,
    max_prompt_chars: int | None = None,
    analysis: Analysis | None = None,
    include_bible: bool = False,
    include_asset_prompts: bool = False,
    relocked_sets: Sequence[SetRelockRecord] = (),
) -> LintReport:
    """Lint every shot's prompts plus optional visual-bible, asset, and vocal-coverage surfaces."""
    if composed_by_shot is None and (compose_still is None or compose_motion is None):
        from mvdirector.planning import prompts as _prompts

        compose_still = compose_still or (lambda m, s: _prompts.compose_still_prompt(m, s))
        compose_motion = compose_motion or (lambda m, s: _prompts.compose_motion_prompt(m, s))

    report = LintReport(
        manifest_title=manifest.title or "untitled",
        total_shots=len(manifest.shots),
    )

    if include_bible:
        report.issues.extend(lint_visual_bible(manifest))
    if include_asset_prompts:
        report.issues.extend(lint_asset_prompts(manifest))

    if analysis is not None and analysis.vocal_windows and analysis.lyric_lines:
        timed_lyrics = sorted(
            (float(ln.start), float(ln.end))
            for ln in analysis.lyric_lines
            if ln.start is not None
            and ln.end is not None
            and ln.end > ln.start
            and (ln.text or "").strip()
            and not _BRACKET_ONLY_LINE_RE.match(ln.text or "")
        )
        if timed_lyrics:
            for vw in analysis.vocal_windows:
                cursor = float(vw.start)
                vw_end = float(vw.end)
                if vw_end - cursor < 8.0:
                    continue
                for ls, le in timed_lyrics:
                    if le <= cursor:
                        continue
                    if ls >= vw_end:
                        break
                    if ls - cursor >= 8.0:
                        report.issues.append(
                            LintIssue(
                                rule="analysis_untranscribed_vocal_gap",
                                severity="warning",
                                shot_id="analysis",
                                modality="bible",
                                message=(
                                    f"Active vocal window {cursor:.1f}s-{ls:.1f}s "
                                    f"({ls - cursor:.1f}s) has no overlapping timed lyrics."
                                ),
                                snippet=f"{cursor:.1f}s-{ls:.1f}s",
                            )
                        )
                    cursor = max(cursor, min(le, vw_end))
                if vw_end - cursor >= 8.0:
                    report.issues.append(
                        LintIssue(
                            rule="analysis_untranscribed_vocal_gap",
                            severity="warning",
                            shot_id="analysis",
                            modality="bible",
                            message=(
                                f"Active vocal window {cursor:.1f}s-{vw_end:.1f}s "
                                f"({vw_end - cursor:.1f}s) has no overlapping timed lyrics."
                            ),
                            snippet=f"{cursor:.1f}s-{vw_end:.1f}s",
                        )
                    )

    for brk in find_section_continuity_breaks(manifest, relocked_sets=relocked_sets):
        report.issues.append(
            LintIssue(
                rule=brk.rule,
                severity="warning",
                shot_id=brk.shot_id,
                modality="still" if brk.rule == "section_set_relocked" else "manifest",
                message=brk.message,
            )
        )

    lipsync_count = sum(1 for s in manifest.shots if s.type is ShotType.LIPSYNC)

    for shot in manifest.shots:
        if composed_by_shot is not None and shot.id in composed_by_shot:
            still_p, motion_p = composed_by_shot[shot.id]
        else:
            assert compose_still is not None and compose_motion is not None
            still_p = compose_still(manifest, shot)
            motion_p = compose_motion(manifest, shot)

        report.still_word_counts.append(_word_count(still_p))
        report.motion_word_counts.append(_word_count(motion_p))
        report.issues.extend(
            lint_shot_prompts(
                manifest,
                shot,
                still_prompt=still_p,
                motion_prompt=motion_p,
                max_still_words=max_still_words,
                max_motion_words=max_motion_words,
                max_prompt_chars=max_prompt_chars,
            )
        )

        if analysis is not None and shot.type is ShotType.LIPSYNC and lipsync_count > 1:
            has_lyrics, ratio, bucket = compute_vocal_coverage(shot, analysis)
            if not has_lyrics and bucket in ("none", "low"):
                report.issues.append(
                    LintIssue(
                        rule="lipsync_low_vocal_coverage",
                        severity="error" if bucket == "none" else "warning",
                        shot_id=shot.id,
                        modality="motion",
                        message=(
                            f"Lip-sync shot has empty lyrics and {bucket} vocal coverage "
                            f"({ratio:.0%})"
                        ),
                    )
                )

    from mvdirector.planning.prop_continuity import (
        find_prop_placement_jumps,
        find_prop_state_regressions,
    )

    for regression in find_prop_state_regressions(manifest):
        report.issues.append(
            LintIssue(
                rule="prop_state_regression",
                severity="warning",
                shot_id=regression.shot_id,
                modality="manifest",
                message=regression.message,
            )
        )

    for jump in find_prop_placement_jumps(manifest):
        report.issues.append(
            LintIssue(
                rule="prop_placement_jump",
                severity="warning",
                shot_id=jump.shot_id,
                modality="manifest",
                message=jump.message,
            )
        )

    return report


def lint_budget_clamps(
    shot_id: str,
    clamps: Sequence[object],
    *,
    modality: LintModality = "still",
) -> list[LintIssue]:
    """Convert ``governed_over_budget`` ``ClampRecord`` entries into lint errors."""
    issues: list[LintIssue] = []
    for clamp in clamps:
        if getattr(clamp, "constraint", None) != "prompt_budget":
            continue
        if getattr(clamp, "clamped_to", None) == "governed_over_budget":
            issues.append(
                LintIssue(
                    rule="governed_over_budget",
                    severity="error",
                    shot_id=shot_id,
                    modality=modality,
                    message=str(
                        getattr(clamp, "reason", "Governed clauses exceeded prompt budget.")
                    ),
                    snippet=str(getattr(clamp, "axis", ""))[:80],
                )
            )
    return issues


_FRAMING_ORDER: tuple[Framing, ...] = (
    Framing.CLOSE_UP,
    Framing.MEDIUM_CLOSE,
    Framing.MEDIUM,
    Framing.WIDE,
)
_BROLL_ACTIVE_PROP_RE = re.compile(
    r"\b(?:in\s+motion|held\s+in\s+(?:a|an|the|his|her|their)?\s*hands?|"
    r"gripped\s+by\s+(?:a|an|the|his|her|their)?\s*hands?|"
    r"wielded\s+by|grasped\s+by)\b",
    re.IGNORECASE,
)


def check_shot_invariants(
    manifest: Manifest,
    shot: Shot,
    compiled: CompiledAttempt,
    capabilities: ProfileCapabilities | None = None,
    *,
    lipsync_widest: Framing = Framing.MEDIUM_CLOSE,
) -> list[LintIssue]:
    """Consolidated deterministic invariant checker over ``(manifest, shot, compiled)``.

    Checks:
    1. Framing equality across ``shot``, ``shot.spec``, and ``compiled``, plus leading still
       framing label when structured rendering owns the prompt.
    2. ``LIPSYNC`` floors (framing <= ``lipsync_widest``, mouth visible & singing, non-empty
       lyrics when other lip-sync shots exist).
    3. ``HANDS_DETAIL`` invariants (no facial/hair ``Always:`` leak, ``mouth_state == NONE``,
       ``camera_move == STATIC``, duration <= ``max_static_insert_seconds`` unless intercut).
    4. ``supports_camera_motion == False`` => ``STATIC`` with no camera travel.
    5. ``BROLL`` no-character / resting-prop invariant.
    6. Primary/secondary/flashback wardrobe state validity.
    7. Zero governed prompt budget drops.
    8. Audio-production jargon backstop.
    """
    issues: list[LintIssue] = []
    modality: LintModality = "still" if compiled.kind is AssetKind.STILL else "motion"
    gen_prompt = compiled.generator_prompt or ""
    gen_low = gen_prompt.lower()

    # 1. Framing equality + leading shot-size label on structured stills.
    spec = shot.spec
    if spec is not None and spec.framing is not None and spec.framing is not shot.framing:
        issues.append(
            LintIssue(
                rule="invariant_framing_sync",
                severity="error",
                shot_id=shot.id,
                modality=modality,
                message=(
                    f"shot.framing ({shot.framing.value}) disagrees with shot.spec.framing "
                    f"({spec.framing.value})."
                ),
            )
        )
    from mvdirector.planning.resolver import effective_retry_override

    eff_ov = effective_retry_override(shot, kind=compiled.kind)
    expected_framing = (
        eff_ov.framing
        if (eff_ov is not None and eff_ov.framing is not None and not compiled.user_owned)
        else (spec.framing if spec is not None and spec.framing is not None else shot.framing)
    )
    has_framing_clamp = any(
        c.split(":", 1)[1].startswith("framing->") for c in compiled.clamps if ":" in c
    )
    if (
        expected_framing is not None
        and not has_framing_clamp
        and compiled.framing is not expected_framing
    ):
        issues.append(
            LintIssue(
                rule="invariant_compiled_framing_mismatch",
                severity="error",
                shot_id=shot.id,
                modality=modality,
                message=(
                    f"compiled.framing ({compiled.framing.value}) disagrees with "
                    f"expected framing ({expected_framing.value}) without a clamp."
                ),
            )
        )
    if compiled.kind is AssetKind.STILL and not compiled.user_owned and gen_prompt:
        expected_label = _FRAMING_PHRASES[compiled.framing].lower()
        # Match leading governed shot-size phrase (or exact non-compound token) so "medium close-up"
        # never satisfies CLOSE_UP ("close-up").
        label_matched = gen_low.startswith(expected_label) or (
            compiled.framing is not Framing.CLOSE_UP and expected_label in gen_low
        )
        if not label_matched and compiled.framing is Framing.CLOSE_UP:
            label_matched = bool(re.search(r"(?<!medium\s)(?<!extreme\s)\bclose-up\b", gen_low))
        if not label_matched:
            issues.append(
                LintIssue(
                    rule="invariant_missing_framing_label",
                    severity="error",
                    shot_id=shot.id,
                    modality="still",
                    message=(
                        f"Compiled still prompt is missing governed framing label "
                        f"{expected_label!r}."
                    ),
                )
            )

    # 2. LIPSYNC floors.
    if shot.type is ShotType.LIPSYNC:
        if _FRAMING_ORDER.index(compiled.framing) > _FRAMING_ORDER.index(lipsync_widest):
            issues.append(
                LintIssue(
                    rule="invariant_lipsync_framing_floor",
                    severity="error",
                    shot_id=shot.id,
                    modality=modality,
                    message=(
                        f"LIPSYNC compiled framing {compiled.framing.value} exceeds widest "
                        f"allowed {lipsync_widest.value}."
                    ),
                )
            )
        if compiled.face_visibility in _MOUTH_HIDING_VISIBILITY:
            issues.append(
                LintIssue(
                    rule="invariant_lipsync_face_visibility",
                    severity="error",
                    shot_id=shot.id,
                    modality=modality,
                    message=(
                        f"LIPSYNC shot has mouth-hiding face_visibility="
                        f"{compiled.face_visibility.value}."
                    ),
                )
            )
        if not shot.lock_mouth and compiled.mouth_state is not MouthStateMode.SINGING:
            issues.append(
                LintIssue(
                    rule="invariant_lipsync_mouth_state",
                    severity="error",
                    shot_id=shot.id,
                    modality=modality,
                    message=(
                        f"LIPSYNC shot has mouth_state={compiled.mouth_state.value} "
                        "(expected singing)."
                    ),
                )
            )
        lipsync_total = sum(1 for s in manifest.shots if s.type is ShotType.LIPSYNC)
        if lipsync_total > 1 and not (shot.lyrics or "").strip():
            issues.append(
                LintIssue(
                    rule="invariant_lipsync_missing_lyrics",
                    severity="warning",
                    shot_id=shot.id,
                    modality=modality,
                    message="LIPSYNC shot has empty lyrics despite other lip-sync shots existing.",
                )
            )

    # 3. HANDS_DETAIL invariants (anchors, mouth, camera, duration cap).
    if compiled.face_visibility is FaceVisibilityMode.HANDS_DETAIL:
        if "always:" in gen_low:
            issues.append(
                LintIssue(
                    rule="invariant_hands_detail_anchor_leak",
                    severity="error",
                    shot_id=shot.id,
                    modality=modality,
                    message="HANDS_DETAIL prompt leaked facial/identity 'Always:' invariants.",
                )
            )
        if compiled.mouth_state is not MouthStateMode.NONE:
            issues.append(
                LintIssue(
                    rule="invariant_hands_detail_mouth",
                    severity="error",
                    shot_id=shot.id,
                    modality=modality,
                    message=(
                        f"HANDS_DETAIL shot must have mouth_state=none (got "
                        f"{compiled.mouth_state.value})."
                    ),
                )
            )
        if compiled.camera_move is not CameraMove.STATIC:
            issues.append(
                LintIssue(
                    rule="invariant_hands_detail_camera",
                    severity="error",
                    shot_id=shot.id,
                    modality=modality,
                    message=(
                        f"HANDS_DETAIL shot must use static camera (got "
                        f"{compiled.camera_move.value})."
                    ),
                )
            )
        max_insert = (
            float(capabilities.max_static_insert_seconds) if capabilities is not None else 3.0
        )
        if (
            shot.duration > max_insert + 1e-3
            and not shot.allow_cuts
            and not (shot.coverage_group or "").strip()
        ):
            issues.append(
                LintIssue(
                    rule="invariant_hands_detail_duration_cap",
                    severity="warning",
                    shot_id=shot.id,
                    modality=modality,
                    message=(
                        f"HANDS_DETAIL shot duration {shot.duration:.2f}s exceeds "
                        f"max_static_insert_seconds ({max_insert:.2f}s) without intercut."
                    ),
                )
            )

    # 4. Model capability supports_camera_motion == False => STATIC.
    supports_cam = (
        capabilities.supports_camera_motion
        if capabilities is not None
        else compiled.supports_camera_motion
    )
    if not supports_cam and (
        compiled.camera_move is not CameraMove.STATIC or compiled.has_camera_travel
    ):
        issues.append(
            LintIssue(
                rule="invariant_stationary_camera_capability",
                severity="error",
                shot_id=shot.id,
                modality=modality,
                message=(
                    "Profile declares supports_camera_motion=false, but compiled intent "
                    f"carries camera_move={compiled.camera_move.value} / "
                    f"has_camera_travel={compiled.has_camera_travel}."
                ),
            )
        )

    # 5. BROLL no-character & resting-prop invariant.
    if shot.type is ShotType.BROLL:
        if any(
            r == "reference_image" or r.startswith("reference_") for r in compiled.bound_ref_roles
        ):
            issues.append(
                LintIssue(
                    rule="invariant_broll_character_ref",
                    severity="error",
                    shot_id=shot.id,
                    modality=modality,
                    message="BROLL shot must not bind character reference images.",
                )
            )
        if manifest.characters and not shot.characters and not shot.character:
            from mvdirector.planning import planner as _planner

            leaked_cast = _planner._broll_mentions_cast(
                f"{compiled.still_scene} {compiled.motion_action}",
                manifest.characters,
            )
            if leaked_cast:
                issues.append(
                    LintIssue(
                        rule="invariant_broll_unbound_cast",
                        severity="error",
                        shot_id=shot.id,
                        modality=modality,
                        message=(
                            f"BROLL shot names unbound cast member(s): {', '.join(leaked_cast)}."
                        ),
                    )
                )
        if shot.props and (m := _BROLL_ACTIVE_PROP_RE.search(compiled.still_scene or "")):
            issues.append(
                LintIssue(
                    rule="invariant_broll_prop_not_resting",
                    severity="error",
                    shot_id=shot.id,
                    modality="still",
                    message=(
                        f"BROLL shot with props must stage props resting untouched, not "
                        f"{m.group(0)!r}."
                    ),
                    snippet=_excerpt(compiled.still_scene, m),
                )
            )

    # 6. Primary, secondary & flashback wardrobe validity.
    if shot.type.shows_singer:
        lead_char = manifest.shot_character(shot)
        if shot.wardrobe and lead_char.wardrobe and lead_char.state(shot.wardrobe) is None:
            issues.append(
                LintIssue(
                    rule="invariant_invalid_wardrobe",
                    severity="error",
                    shot_id=shot.id,
                    modality=modality,
                    message=f"Shot wardrobe {shot.wardrobe!r} does not exist on primary character.",
                )
            )
        for cid, wid in shot.character_wardrobes.items():
            char_obj = manifest.characters.get(cid)
            if char_obj is not None and char_obj.wardrobe and char_obj.state(wid) is None:
                issues.append(
                    LintIssue(
                        rule="invariant_invalid_secondary_wardrobe",
                        severity="error",
                        shot_id=shot.id,
                        modality=modality,
                        message=(
                            f"character_wardrobes[{cid!r}]={wid!r} does not exist on character "
                            f"{cid!r}."
                        ),
                    )
                )

    # 7. Zero governed budget drops & effective word budget parity (when recorded).
    for code in compiled.budget_drops:
        if "governed" in code:
            issues.append(
                LintIssue(
                    rule="governed_over_budget",
                    severity="error",
                    shot_id=shot.id,
                    modality=modality,
                    message=f"Priority budget dropped a governed clause: {code}",
                    snippet=code,
                )
            )
    if compiled.effective_word_budget is not None and gen_prompt and not compiled.user_owned:
        wc = _word_count(gen_prompt)
        if wc > compiled.effective_word_budget:
            rule_name = (
                "still_word_budget_overrun"
                if compiled.kind is AssetKind.STILL
                else "motion_word_budget_overrun"
            )
            issues.append(
                LintIssue(
                    rule=rule_name,
                    severity="warning",
                    shot_id=shot.id,
                    modality=modality,
                    message=(
                        f"Compiled {compiled.kind.value} prompt has {wc} words "
                        f"(effective budget <= {compiled.effective_word_budget})"
                    ),
                )
            )

    # 8. Audio-jargon backstop.
    if (
        gen_prompt
        and (aj := _first_unexempt_audio_jargon(manifest, gen_prompt))
        and not _ONSCREEN_INSTRUMENT_CONTEXT_RE.search(
            f"{compiled.still_scene} {compiled.motion_action} {gen_prompt}"
        )
    ):
        issues.append(
            LintIssue(
                rule="audio_jargon_in_visual_prompt",
                severity="warning",
                shot_id=shot.id,
                modality=modality,
                message=(
                    f"Compiled prompt contains audio-production jargon ({aj.group(0)!r}); "
                    "describe visible physical movement instead."
                ),
                snippet=_excerpt(gen_prompt, aj),
            )
        )

    return issues


def summarize_reports(reports: Sequence[LintReport]) -> dict[str, object]:
    """Aggregate multiple manifest lint reports into one corpus summary."""
    all_issues = [issue for r in reports for issue in r.issues]
    still_wc = [w for r in reports for w in r.still_word_counts]
    motion_wc = [w for r in reports for w in r.motion_word_counts]
    return {
        "manifests": len(reports),
        "total_shots": sum(r.total_shots for r in reports),
        "error_count": sum(1 for i in all_issues if i.severity == "error"),
        "warning_count": sum(1 for i in all_issues if i.severity == "warning"),
        "passed": all(r.passed for r in reports),
        "by_rule": dict(Counter(i.rule for i in all_issues)),
        "still_words_mean": round(sum(still_wc) / len(still_wc), 1) if still_wc else 0.0,
        "still_words_max": max(still_wc, default=0),
        "motion_words_mean": round(sum(motion_wc) / len(motion_wc), 1) if motion_wc else 0.0,
        "motion_words_max": max(motion_wc, default=0),
    }
