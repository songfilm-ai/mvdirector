# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""LLM-as-parser audit of fully composed prompts; code, not the LLM, decides what conflicts.

The deterministic layers (resolved intents, tagged clauses, glitch/intent lint) only see what our
regexes recognise. This backstop composes each shot's final still and motion prompt and asks the
LLM to *extract* every phrase that claims a framing, face visibility, camera behaviour, cut mode
or mouth state, quoting it verbatim. It never asks "is this prompt good?": open-ended judging is
noisy, while extraction is checkable. Code then:

1. drops any claim whose quote is not actually in the prompt (hallucinated claims),
2. groups claims per axis and reports an axis as conflicting when it carries two values,
3. attributes each quote to the planner prose or a composer clause, and
4. routes prose-caused conflicts to the glitch guard's targeted rewrite loop.

Conflicts made purely of composer clauses are composer bugs: they are logged as errors (the
combinatorial prompt tests are meant to make them impossible) and never sent for rewrite.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from mvdirector.errors import LLMError, LLMUnavailableError
from mvdirector.llm import LLMClient, text_block
from mvdirector.llm.base import call_complete_json
from mvdirector.models import Manifest, PromptAuditFinding, Shot, shot_prose_fingerprint
from mvdirector.planning import prompts
from mvdirector.planning.glitch_guard import GlitchFinding, rewrite_flagged_shots
from mvdirector.planning.prompt_intent import CameraMotion, FaceVisibility

if TYPE_CHECKING:
    from mvdirector.config import ProjectConfig

log = logging.getLogger(__name__)

AuditAxis = Literal[
    "framing", "face", "camera", "cut_mode", "mouth",
    "direction", "prop_pluralization", "multi_spinner",
    "liquid_or_multi_stage", "broll_static_prop_drift", "doorway_parallax", "mood_mismatch",
]  # fmt: skip
PromptKind = Literal["still", "motion"]

_AUDIT_BATCH_SIZE = 6
_AXIS_VALUES: dict[str, frozenset[str]] = {
    "framing": frozenset({"close_up", "medium_close", "medium", "wide"}),
    "face": frozenset({"shown", "hidden"}),
    "camera": frozenset({"locked", "moving"}),
    "cut_mode": frozenset({"single_take", "cuts"}),
    "mouth": frozenset({"singing", "closed"}),
}
_DIRECTION_VALUES = frozenset({"left", "right", "toward_camera", "away_from_camera"})
_OPPOSITE_DIRECTIONS = {
    "left": "right", "right": "left",
    "toward_camera": "away_from_camera", "away_from_camera": "toward_camera",
}  # fmt: skip
_PROP_PLURALIZATION_VALUES = frozenset({"pluralized"})
_MULTI_SPINNER_VALUES = frozenset({"multiple_spinners"})
# (value_token, prompt_kind, planned_val, rule_id, reason_tpl, rewrite_guidance_tpl)
_HAZARD_SPECS: dict[AuditAxis, tuple[str, str, str, str, str, str]] = {
    "liquid_or_multi_stage": (
        "liquid_or_multi_stage", "motion", "single_stage", "liquid_or_multi_stage_motion",
        "Motion asks for liquid physics or multiple stages in one take.",
        "Use one continuous stage without liquid/multi-step chains; reword: {quotes}.",
    ),
    "broll_static_prop_drift": (
        "static_prop_moves", "motion", "stationary_prop", "broll_static_prop_drift",
        "Locked-off B-roll motion animates a resting hero prop.",
        "Keep resting props stationary (animate light/atmosphere only); reword: {quotes}.",
    ),
    "doorway_parallax": (
        "doorway_parallax", "motion", "clear_threshold", "doorway_parallax_hazard",
        "Moving camera pushes through a narrow doorway causing parallax warp.",
        "Keep camera cleanly inside or outside the doorway; reword: {quotes}.",
    ),
    "mood_mismatch": (
        "mood_mismatch", "both", "aligned_mood", "mood_tone_mismatch",
        "Shot mood/expression contradicts declared section mood ({target}).",
        "Align expression/atmosphere in {field} with {target}; reword: {quotes}.",
    ),
}  # fmt: skip
_CROSS_AXIS_TO_CODE = {
    "direction": "facing_motion_direction_conflict",
    "prop_pluralization": "singular_prop_pluralized_in_motion",
    **{k: v[3] for k, v in _HAZARD_SPECS.items()},
}
_FRAMING_SCALE = {"wide": 0, "medium": 1, "medium_close": 2, "close_up": 3}

_EXTRACT_SYSTEM = """You are a precise parser for AI image/video generation prompts. You do NOT
judge, improve or rewrite prompts. You only extract claims.

For each prompt, list every phrase that makes a claim about the shot or its PRIMARY subject on
these axes, with exactly these values:
- framing: close_up | medium_close | medium | wide (the shot scale the phrase asks for)
- face: shown | hidden (whether the primary subject's face is visible to camera)
- camera: locked | moving (static/locked-off camera vs any push, pull, pan, tilt, glide, track,
  arc, drift or handheld move)
- cut_mode: single_take | cuts (one continuous shot vs cuts between angles)
- mouth: singing | closed (the primary subject's mouth)
- direction: left | right | toward_camera | away_from_camera (for kind=still, the primary subject's
  explicit facing/orientation; for kind=motion, the primary subject's explicit travel direction
  ONLY when the motion prompt does NOT explicitly turn around or reverse—ignore camera pans,
  ambient lighting/weather, and head tilts)
- prop_pluralization: pluralized (ONLY on kind=motion when the motion prompt explicitly pluralizes
  a singular hero prop introduced in the shot's still prompt or listed in singular_props—ignore
  intentionally plural items like gloves/glasses or homograph verbs like 'watches')
- multi_spinner: multiple_spinners (when the prompt depicts multiple simultaneous spinning/cyclic
  objects such as fans, wheels, propellers, rotors, turbines, gears, or clock hands that risk
  conflicting rotation directions—ignore single spinners, stationary/parked objects, or audience
  fans)
- liquid_or_multi_stage: liquid_or_multi_stage (ONLY on kind=motion when the prompt asks for
  active liquid pouring/splashing/spilling physics OR multiple sequential action stages in one
  take—ignore still wet surfaces, reflections, or a single continuous motion beat)
- broll_static_prop_drift: static_prop_moves (ONLY on kind=motion when header lists
  locked_broll_props and the prompt makes one of those resting props move, float, or drift on its
  own instead of staying stationary)
- doorway_parallax: doorway_parallax (ONLY on kind=motion when a moving camera pushes, dollies,
  or tracks through a narrow doorway, archway, or tight foreground frame obstruction—ignore static
  cameras or scenes staged cleanly inside/outside the doorway)
- mood_mismatch: mood_mismatch (ONLY when header lists section_mood and the prompt explicitly
  stages a clashing facial expression or emotional tone that contradicts section_mood without
  deliberate irony—omit when no section_mood header is given or when mood matches)

Rules:
1. 'quote' MUST be copied verbatim from the prompt (a short exact substring, 3-15 words).
2. Read negations correctly: 'no cuts' is cut_mode=single_take; 'face out of view' is face=hidden.
3. Ignore claims about secondary or background people (a listener's closed mouth is not a mouth
   claim about the primary subject).
4. Omit an axis the prompt says nothing about. Never infer claims that are not written.
5. Return one entry per prompt with its exact 'id' and 'kind'."""


class _Claim(BaseModel):
    model_config = ConfigDict(extra="ignore")
    axis: str
    value: str
    quote: str


class _AuditItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    kind: str
    claims: list[_Claim] = Field(default_factory=list)


class _AuditReply(BaseModel):
    model_config = ConfigDict(extra="ignore")
    prompts: list[_AuditItem] = Field(default_factory=list)


@dataclass(frozen=True)
class AuditClaim:
    axis: AuditAxis
    value: str
    quote: str
    from_prose: bool


@dataclass(frozen=True)
class PromptConflict:
    """Two or more verbatim phrases in one composed prompt that claim different axis values."""

    shot_id: str
    kind: PromptKind
    axis: AuditAxis
    claims: tuple[AuditClaim, ...]
    planned_value: str | None

    @property
    def composer_only(self) -> bool:
        return not any(c.from_prose for c in self.claims)

    def describe(self) -> str:
        parts = "; ".join(
            f"{c.value} ({'prose' if c.from_prose else 'composer'}: {c.quote!r})"
            for c in self.claims
        )
        return f"{self.shot_id} {self.kind} {self.axis}: {parts}"


@dataclass(frozen=True)
class PromptAdvisory:
    """Non-blocking verbatim-verified warning extracted by the composed-prompt audit."""

    shot_id: str
    kind: PromptKind
    axis: Literal["multi_spinner"]
    code: str
    claims: tuple[AuditClaim, ...]

    def describe(self) -> str:
        return f"{self.shot_id} {self.kind} {self.code}: " + "; ".join(
            f"{c.value} ({c.quote!r})" for c in self.claims
        )


@dataclass(frozen=True)
class PromptAuditReport:
    conflicts: list[PromptConflict]
    rewritten_shot_ids: list[str]
    audited_shots: int
    advisory_warnings: list[PromptAdvisory] = field(default_factory=list)
    audited_shot_ids: tuple[str, ...] = ()


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _planned_values(
    manifest: Manifest,
    shot: Shot,
    kind: PromptKind,
    *,
    overlay_hook: Any | None = None,
) -> dict[str, str]:
    """The plan's own value per axis, from the same resolved intents the composers use."""
    if kind == "still":
        still = prompts.resolve_still_intent(manifest, shot, overlay_hook=overlay_hook)
        planned = {"framing": still.framing.value}
        if still.face is not FaceVisibility.UNCONSTRAINED:
            planned["face"] = still.face.value
        return planned
    motion = prompts.resolve_motion_intent(manifest, shot, overlay_hook=overlay_hook)
    planned = {"framing": motion.framing.value, "cut_mode": motion.cut_mode.value}
    if motion.camera is CameraMotion.LOCKED:
        planned["camera"] = "locked"
    elif motion.camera in (CameraMotion.MOVING, CameraMotion.DRIFT):
        planned["camera"] = "moving"
    if motion.mouth.value in _AXIS_VALUES["mouth"]:
        planned["mouth"] = motion.mouth.value
    return planned


def find_prompt_conflicts(
    shot_id: str,
    kind: PromptKind,
    composed: str,
    prose: str,
    raw_claims: Sequence[tuple[str, str, str]],
    *,
    planned: dict[str, str] | None = None,
) -> list[PromptConflict]:
    """Deterministically turn extracted ``(axis, value, quote)`` claims into conflicts.

    Claims with unknown axes/values or quotes absent from ``composed`` are discarded. Framing
    claims one scale step apart (e.g. close_up vs medium_close) are not treated as conflicts.
    """
    composed_norm = _normalize(composed)
    prose_norm = _normalize(prose)
    by_axis: dict[str, list[AuditClaim]] = {}
    for axis, value, quote in raw_claims:
        axis_key = axis.strip().lower()
        value_key = value.strip().lower().replace("-", "_").replace(" ", "_")
        quote_norm = _normalize(quote)
        if axis_key not in _AXIS_VALUES or value_key not in _AXIS_VALUES[axis_key]:
            continue
        if len(quote_norm) < 3 or quote_norm not in composed_norm:
            continue
        claim = AuditClaim(
            axis=axis_key,  # type: ignore[arg-type]
            value=value_key,
            quote=quote.strip(),
            from_prose=bool(prose_norm) and quote_norm in prose_norm,
        )
        by_axis.setdefault(axis_key, []).append(claim)
    conflicts: list[PromptConflict] = []
    for axis_key, claims in by_axis.items():
        values = {c.value for c in claims}
        if len(values) < 2:
            continue
        if axis_key == "framing":
            scales = [_FRAMING_SCALE[v] for v in values]
            if max(scales) - min(scales) < 2:
                continue
        conflicts.append(
            PromptConflict(
                shot_id=shot_id,
                kind=kind,
                axis=axis_key,  # type: ignore[arg-type]
                claims=tuple(claims),
                planned_value=(planned or {}).get(axis_key),
            )
        )
    return conflicts


def _extract_verified_claims(
    composed: str, prose: str, raw_claims: Sequence[tuple[str, str, str]], *,
    axis: AuditAxis, allowed_values: frozenset[str],
) -> list[AuditClaim]:  # fmt: skip
    """Keep only verbatim-quoted ``axis`` claims whose normalized quote appears in ``composed``."""
    comp_n, prose_n = _normalize(composed), _normalize(prose)
    seen: set[tuple[str, str]] = set()
    out: list[AuditClaim] = []
    for raw_axis, value, quote in raw_claims:
        val, qn = value.strip().lower().replace("-", "_").replace(" ", "_"), _normalize(quote)
        if raw_axis.strip().lower() != axis or val not in allowed_values:
            continue
        if len(qn) < 3 or qn not in comp_n or (val, qn) in seen:
            continue
        seen.add((val, qn))
        out.append(AuditClaim(axis, val, quote.strip(), bool(prose_n) and qn in prose_n))
    return out


def find_cross_prompt_conflicts(
    shot: Shot, still_composed: str, still_prose: str,
    still_raw_claims: Sequence[tuple[str, str, str]],
    motion_composed: str, motion_prose: str, motion_raw_claims: Sequence[tuple[str, str, str]],
    *, singular_prop_names: Sequence[str] = (),
) -> list[PromptConflict]:  # fmt: skip
    """Deterministically detect still-vs-motion direction and singular-prop conflicts."""
    out: list[PromptConflict] = []
    s_dirs = _extract_verified_claims(
        still_composed, still_prose, still_raw_claims,
        axis="direction", allowed_values=_DIRECTION_VALUES,
    )  # fmt: skip
    m_dirs = _extract_verified_claims(
        motion_composed, motion_prose, motion_raw_claims,
        axis="direction", allowed_values=_DIRECTION_VALUES,
    )  # fmt: skip
    s_vals, m_vals = {c.value for c in s_dirs}, {c.value for c in m_dirs}
    for pair in (frozenset({"left", "right"}), frozenset({"toward_camera", "away_from_camera"})):
        committed = s_vals & pair
        if len(committed) != 1:
            continue
        facing = next(iter(committed))
        opp = _OPPOSITE_DIRECTIONS[facing]
        if opp in m_vals and facing not in m_vals:
            m_hits = [c for c in m_dirs if c.value == opp and c.from_prose]
            if m_hits:
                claims = tuple([c for c in s_dirs if c.value == facing] + m_hits)
                out.append(PromptConflict(shot.id, "motion", "direction", claims, facing))
    if singular_prop_names or (still_prose or "").strip():
        plurals = [
            c for c in _extract_verified_claims(
                motion_composed, motion_prose, motion_raw_claims,
                axis="prop_pluralization", allowed_values=_PROP_PLURALIZATION_VALUES,
            ) if c.from_prose
        ]  # fmt: skip
        if plurals:
            out.append(
                PromptConflict(shot.id, "motion", "prop_pluralization", tuple(plurals), "singular")
            )
    return out


def find_motion_hazard_conflicts(
    shot: Shot, kind: PromptKind, composed: str, prose: str,
    raw_claims: Sequence[tuple[str, str, str]], *,
    section_mood: str = "", locked_broll_props: Sequence[str] = (),
) -> list[PromptConflict]:  # fmt: skip
    """Deterministically verify single-prompt motion/mood hazard claims extracted by the LLM."""
    from mvdirector.models import CameraMove

    cam = shot.spec.camera_move if shot.spec is not None else None
    out: list[PromptConflict] = []
    for axis, (val_tok, exp_kind, planned_val, _, _, _) in _HAZARD_SPECS.items():
        if (
            (exp_kind != "both" and kind != exp_kind)
            or (axis == "liquid_or_multi_stage" and shot.allow_cuts)
            or (axis == "broll_static_prop_drift" and not locked_broll_props)
            or (axis == "doorway_parallax" and cam is CameraMove.STATIC)
            or (axis == "mood_mismatch" and not section_mood.strip())
        ):
            continue
        hits = [
            c
            for c in _extract_verified_claims(
                composed, prose, raw_claims, axis=axis, allowed_values=frozenset({val_tok})
            )
            if c.from_prose
        ]
        if hits:
            out.append(
                PromptConflict(
                    shot.id, kind, axis, tuple(hits),
                    section_mood.strip() if axis == "mood_mismatch" else planned_val,
                )
            )  # fmt: skip
    return out


def find_advisory_warnings(
    shot_id: str, kind: PromptKind, composed: str, prose: str,
    raw_claims: Sequence[tuple[str, str, str]],
) -> list[PromptAdvisory]:  # fmt: skip
    """Deterministically verify non-blocking advisory claims (e.g. multi-spinner scenes)."""
    hits = _extract_verified_claims(
        composed, prose, raw_claims, axis="multi_spinner", allowed_values=_MULTI_SPINNER_VALUES
    )
    return (
        [PromptAdvisory(shot_id, kind, "multi_spinner", "multi_spinner_scene", tuple(hits))]
        if hits
        else []
    )


def _shot_prose_pair(shot: Shot) -> tuple[str, str]:
    sp = shot.spec
    s = shot.still.prompt_override or (sp.still_scene if sp else "") or shot.still_prompt
    m = shot.video.prompt_override or (sp.motion_action if sp else "") or shot.motion_prompt
    return (s or "").strip(), (m or "").strip()


def persist_audit_findings(
    shots: Sequence[Shot], conflicts: Sequence[PromptConflict],
    advisory_warnings: Sequence[PromptAdvisory], *,
    rewritten_ids: Collection[str] = (), audited_shot_ids: Collection[str] | None = None,
) -> None:  # fmt: skip
    """Persist unrewritten cross-prompt findings and advisories on each shot."""
    rewritten_set = set(rewritten_ids)
    allowed = set(audited_shot_ids) if audited_shot_ids is not None else None
    c_map: dict[str, list[PromptConflict]] = {}
    for c in conflicts:
        if c.axis in _CROSS_AXIS_TO_CODE and not c.composer_only:
            c_map.setdefault(c.shot_id, []).append(c)
    a_map: dict[str, list[PromptAdvisory]] = {}
    for w in advisory_warnings:
        a_map.setdefault(w.shot_id, []).append(w)
    for shot in shots:
        if allowed is not None and shot.id not in allowed:
            continue
        sp, mp = _shot_prose_pair(shot)
        ph, comb = shot_prose_fingerprint(sp, mp), _normalize(f"{sp} {mp}")
        out, seen = [], set()
        if shot.id not in rewritten_set:
            for c in c_map.get(shot.id, ()):
                code = _CROSS_AXIS_TO_CODE[c.axis]
                if code not in seen:
                    seen.add(code)
                    sn = "; ".join(cl.quote for cl in c.claims if cl.from_prose)[:240]
                    out.append(
                        PromptAuditFinding(
                            code=code, detail=c.describe(), snippet=sn, prose_hash=ph
                        )
                    )
        for w in a_map.get(shot.id, ()):
            if w.code in seen or (
                shot.id in rewritten_set
                and not any(_normalize(cl.quote) in comb for cl in w.claims)
            ):
                continue
            seen.add(w.code)
            sn = "; ".join(cl.quote for cl in w.claims)[:240]
            out.append(
                PromptAuditFinding(code=w.code, detail=w.describe(), snippet=sn, prose_hash=ph)
            )
        shot.prompt_audit_findings = out


def _shot_section_mood(manifest: Manifest, shot: Shot) -> str:
    beat = manifest.visual_bible.find_section_beat(shot.section)
    if beat is not None and beat.emotion.strip():
        return beat.emotion.strip()
    interp = manifest.visual_bible.interpretation
    return interp.tone.strip() if interp is not None and interp.tone.strip() else ""


def _shot_locked_broll_props(
    manifest: Manifest, shot: Shot, *, overlay_hook: Any | None = None
) -> tuple[str, ...]:
    from mvdirector.models import CameraMove, ShotType

    if shot.type is not ShotType.BROLL or not shot.props:
        return ()
    cam = shot.spec.camera_move if shot.spec is not None else None
    is_locked = (
        cam is CameraMove.STATIC
        if cam is not None
        else prompts.resolve_motion_intent(manifest, shot, overlay_hook=overlay_hook).camera
        is CameraMotion.LOCKED
    )
    if not is_locked:
        return ()
    return tuple(
        p.name.strip() for p in manifest.visual_bible.resolve_props(shot.props) if p.name.strip()
    )


def _shot_singular_prop_names(manifest: Manifest, shot: Shot) -> tuple[str, ...]:
    bible = manifest.visual_bible
    props = bible.resolve_props(shot.props) if shot.props else bible.props
    return tuple(p.name.strip() for p in props if not p.is_plural and p.name.strip())


def _conflict_finding(shot: Shot, conflict: PromptConflict) -> GlitchFinding:
    field: Literal["still_prompt", "motion_prompt"] = (
        "still_prompt" if conflict.kind == "still" else "motion_prompt"
    )
    prose_quotes = [c.quote for c in conflict.claims if c.from_prose]
    if conflict.axis == "direction":
        facing = (conflict.planned_value or "").replace("_", " ")
        qs = [c.quote for c in conflict.claims if c.value != conflict.planned_value] or prose_quotes
        return GlitchFinding(
            shot_id=shot.id, field="motion_prompt", rule_id="facing_motion_direction_conflict",
            matched=conflict.describe(),
            reason="Motion travels opposite to Frame-1 orientation without turning or reversing.",
            rewrite_guidance=(
                f"Align motion_prompt with Frame-1 orientation ({facing}) or add an explicit "
                f"turn/reverse cue; reword: {', '.join(repr(q) for q in qs)}."
            ),
        )  # fmt: skip
    if conflict.axis == "prop_pluralization":
        return GlitchFinding(
            shot_id=shot.id, field="motion_prompt", rule_id="singular_prop_pluralized_in_motion",
            matched=conflict.describe(),
            reason="Motion pluralizes a singular hero prop, risking object duplication.",
            rewrite_guidance=(
                "Keep the singular hero prop strictly singular in motion_prompt; "
                f"reword: {', '.join(repr(q) for q in prose_quotes)}."
            ),
        )  # fmt: skip
    if conflict.axis in _HAZARD_SPECS:
        _, _, _, rule_id, reason_tpl, guide_tpl = _HAZARD_SPECS[conflict.axis]
        hz_target = conflict.planned_value or "the declared section tone"
        quotes = ", ".join(repr(q) for q in prose_quotes)
        return GlitchFinding(
            shot.id, field if conflict.axis == "mood_mismatch" else "motion_prompt",
            rule_id, conflict.describe(),
            reason_tpl.format(target=hz_target),
            guide_tpl.format(field=field, target=hz_target, quotes=quotes),
        )  # fmt: skip
    composer_claims = [c for c in conflict.claims if not c.from_prose]
    if conflict.planned_value is not None:
        target = conflict.planned_value.replace("_", " ")
    elif composer_claims:
        target = composer_claims[0].value.replace("_", " ")
    else:
        target = None
    guidance = (
        f"Rewrite {field} so every phrase agrees with {conflict.axis.replace('_', ' ')} = "
        f"{target}; reword or remove: {', '.join(repr(q) for q in prose_quotes)}."
        if target is not None
        else f"Make {field} commit to a single {conflict.axis.replace('_', ' ')}; reword one of: "
        f"{', '.join(repr(q) for q in prose_quotes)}."
    )
    return GlitchFinding(
        shot_id=shot.id,
        field=field,
        rule_id="composed_prompt_conflict",
        matched=conflict.describe(),
        reason=(
            f"The composed {conflict.kind} prompt asks for two different "
            f"{conflict.axis.replace('_', ' ')} values, which makes the model hallucinate a "
            "compromise."
        ),
        rewrite_guidance=guidance,
    )


def conflict_to_glitch_finding(shot: Shot, conflict: PromptConflict) -> GlitchFinding:
    return _conflict_finding(shot, conflict)


def _compose(
    manifest: Manifest,
    shot: Shot,
    config: ProjectConfig | None,
    *,
    overlay_hook: Any | None = None,
) -> list[tuple[PromptKind, str, str]]:
    pin = config.planning.pin_character_details if config is not None else True
    still = prompts.compose_still_prompt(
        manifest, shot, pin_character_details=pin, overlay_hook=overlay_hook
    )
    motion = prompts.compose_motion_prompt(
        manifest,
        shot,
        video_config=config.video if config is not None else None,
        pin_character_details=pin,
        overlay_hook=overlay_hook,
    )
    return [("still", still, shot.still_prompt), ("motion", motion, shot.motion_prompt)]


def audit_composed_prompts(
    manifest: Manifest,
    llm: LLMClient,
    *,
    config: ProjectConfig | None = None,
    rewrite: bool = True,
    shot_ids: Sequence[str] | None = None,
    overlay_hook: Any | None = None,
) -> PromptAuditReport:
    """Extract claims from every composed prompt, find conflicts, and optionally rewrite prose."""
    wanted = set(shot_ids) if shot_ids is not None else None
    shots = [s for s in manifest.shots if wanted is None or s.id in wanted]
    conflicts: list[PromptConflict] = []
    advisory_warnings: list[PromptAdvisory] = []
    audited_ids: list[str] = []
    for start in range(0, len(shots), _AUDIT_BATCH_SIZE):
        batch = shots[start : start + _AUDIT_BATCH_SIZE]
        composed: dict[tuple[str, str], tuple[str, str]] = {}
        blocks: list[str] = []
        for shot in batch:
            singular_props = _shot_singular_prop_names(manifest, shot)
            locked_broll_props = _shot_locked_broll_props(manifest, shot, overlay_hook=overlay_hook)
            section_mood = _shot_section_mood(manifest, shot)
            for kind, text, prose in _compose(manifest, shot, config, overlay_hook=overlay_hook):
                composed[(shot.id, kind)] = (text, prose)
                header = f"PROMPT id={shot.id} kind={kind}"
                if section_mood:
                    header += f" section_mood={section_mood!r}"
                if kind == "motion" and singular_props:
                    header += f" singular_props={', '.join(singular_props)}"
                if kind == "motion" and locked_broll_props:
                    header += f" locked_broll_props={', '.join(locked_broll_props)}"
                blocks.append(f"{header}\n{text}")
        try:
            reply = call_complete_json(
                llm,
                system=_EXTRACT_SYSTEM,
                content=[text_block("\n\n".join(blocks))],
                schema=_AuditReply,
                cache_system=True,
            )
        except (LLMUnavailableError, LLMError) as exc:
            log.warning("Composed-prompt audit skipped for %d shot(s) (%s)", len(batch), exc)
            continue
        audited_ids.extend(s.id for s in batch)
        by_id = {s.id: s for s in batch}
        # Merge repeated entries for the same prompt so each conflict is reported once.
        claims_by_key: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
        for item in reply.prompts:
            key = (item.id, item.kind.strip().lower())
            if key not in composed:
                continue
            bucket = claims_by_key.setdefault(key, [])
            for c in item.claims:
                claim = (c.axis, c.value, c.quote)
                if claim not in bucket:
                    bucket.append(claim)
        for (shot_id, kind_key), raw_claims in claims_by_key.items():
            text, prose = composed[(shot_id, kind_key)]
            item_kind: PromptKind = "still" if kind_key == "still" else "motion"
            conflicts.extend(
                find_prompt_conflicts(
                    shot_id,
                    item_kind,
                    text,
                    prose,
                    raw_claims,
                    planned=_planned_values(
                        manifest, by_id[shot_id], item_kind, overlay_hook=overlay_hook
                    ),
                )  # fmt: skip
            )
            conflicts.extend(
                find_motion_hazard_conflicts(
                    by_id[shot_id],
                    item_kind,
                    text,
                    prose,
                    raw_claims,
                    section_mood=_shot_section_mood(manifest, by_id[shot_id]),
                    locked_broll_props=_shot_locked_broll_props(
                        manifest, by_id[shot_id], overlay_hook=overlay_hook
                    ),
                )
            )
            advisory_warnings.extend(
                find_advisory_warnings(shot_id, item_kind, text, prose, raw_claims)
            )
        for shot in batch:
            still_raw = claims_by_key.get((shot.id, "still"), ())
            motion_raw = claims_by_key.get((shot.id, "motion"), ())
            if not still_raw and not motion_raw:
                continue
            still_text, still_prose = composed[(shot.id, "still")]
            motion_text, motion_prose = composed[(shot.id, "motion")]
            conflicts.extend(
                find_cross_prompt_conflicts(
                    shot,
                    still_text,
                    still_prose,
                    still_raw,
                    motion_text,
                    motion_prose,
                    motion_raw,
                    singular_prop_names=_shot_singular_prop_names(manifest, shot),
                )  # fmt: skip
            )

    for conflict in conflicts:
        if conflict.composer_only:
            log.error(
                "Composer clause contradiction (prompt composer bug): %s", conflict.describe()
            )
        else:
            log.warning("Composed prompt conflict: %s", conflict.describe())
    for warning in advisory_warnings:
        log.warning("Composed prompt advisory (%s): %s", warning.code, warning.describe())

    rewritten: list[str] = []
    if rewrite:
        by_shot: dict[str, list[GlitchFinding]] = {}
        shots_by_id = {s.id: s for s in shots}
        for conflict in conflicts:
            if conflict.composer_only:
                continue
            shot = shots_by_id[conflict.shot_id]
            by_shot.setdefault(shot.id, []).append(_conflict_finding(shot, conflict))
        if by_shot:
            rewritten = rewrite_flagged_shots(
                [(shots_by_id[sid], fs) for sid, fs in by_shot.items()], llm
            )
    persist_audit_findings(
        shots, conflicts, advisory_warnings, rewritten_ids=rewritten, audited_shot_ids=audited_ids
    )
    return PromptAuditReport(
        conflicts=conflicts, rewritten_shot_ids=rewritten, audited_shots=len(shots),
        advisory_warnings=advisory_warnings, audited_shot_ids=tuple(audited_ids),
    )  # fmt: skip
