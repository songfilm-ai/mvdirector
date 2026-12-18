# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Zero-GPU static prompt linter for composed still and motion prompts.

Detects structural contradictions, raw enum/ID leaks, duplicate framing anchors,
scrubber grammar artifacts, bracketed meta-tags, cross-section rule leaks,
budget overruns, and prose-vs-typed-field axis trespass.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

from mvdirector.models import Framing, Manifest, Shot, ShotType

LintSeverity = Literal["error", "warning"]

# Word-count budgets for composed prompts (still adaptive window, motion window).
STILL_MIN_WORDS = 12
STILL_MAX_WORDS = 150
MOTION_MIN_WORDS = 6
MOTION_MAX_WORDS = 70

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

_BROKEN_GRAMMAR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("doubled_hyphen_suffix", re.compile(r"\b[a-z]+-(?:in-in|out-out|up-up|back-back)\b", re.I)),
    ("double_period", re.compile(r"(?<!\.)\.\.(?!\.)")),
    (
        "dangling_article",
        re.compile(r"(?<![A-Za-z0-9-])(?:a|an|the|with|of)\s*[.,;]", re.IGNORECASE),
    ),
    ("period_lowercase_join", re.compile(r"(?<![A-Za-z]\.)\.\s+[a-z]{2,}\b")),
    ("orphan_punctuation", re.compile(r"(?:^|\s)[,;:]\s|\s+[,;.]")),
)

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


@dataclass(frozen=True)
class LintIssue:
    """One static lint finding on a shot or manifest prompt."""

    rule: str
    severity: LintSeverity
    shot_id: str
    modality: Literal["still", "motion", "manifest"]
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


def _check_common_hygiene(
    text: str,
    *,
    shot_id: str,
    modality: Literal["still", "motion"],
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
        if (m := _MOUTH_CLOSED_RE.search(motion_action)) or (
            m := _MOUTH_SINGING_RE.search(motion_action)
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
    """Run all static prompt lint checks on one shot's composed still and motion prompts."""
    issues: list[LintIssue] = []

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

        if shot.type is ShotType.LIPSYNC and shot.framing is Framing.WIDE:
            issues.append(
                LintIssue(
                    rule="lipsync_framing_violation",
                    severity="error",
                    shot_id=shot.id,
                    modality="still",
                    message="Lip-sync shot uses WIDE framing (must be <= medium_close)",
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

    _check_prose_axis_trespass(shot, issues)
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
) -> LintReport:
    """Lint every shot's composed still and motion prompts in a manifest."""
    if composed_by_shot is None and (compose_still is None or compose_motion is None):
        from mvdirector.planning import prompts as _prompts

        compose_still = compose_still or (lambda m, s: _prompts.compose_still_prompt(m, s))
        compose_motion = compose_motion or (lambda m, s: _prompts.compose_motion_prompt(m, s))

    report = LintReport(
        manifest_title=manifest.title or "untitled",
        total_shots=len(manifest.shots),
    )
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
    return report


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
