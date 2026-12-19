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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from mvdirector.errors import LLMError, LLMUnavailableError
from mvdirector.llm import LLMClient, text_block
from mvdirector.llm.base import call_complete_json
from mvdirector.models import Manifest, Shot
from mvdirector.planning import prompts
from mvdirector.planning.glitch_guard import GlitchFinding, rewrite_flagged_shots
from mvdirector.planning.prompt_intent import CameraMotion, FaceVisibility

if TYPE_CHECKING:
    from mvdirector.config import ProjectConfig

log = logging.getLogger(__name__)

AuditAxis = Literal["framing", "face", "camera", "cut_mode", "mouth"]
PromptKind = Literal["still", "motion"]

_AUDIT_BATCH_SIZE = 6
_AXIS_VALUES: dict[str, frozenset[str]] = {
    "framing": frozenset({"close_up", "medium_close", "medium", "wide"}),
    "face": frozenset({"shown", "hidden"}),
    "camera": frozenset({"locked", "moving"}),
    "cut_mode": frozenset({"single_take", "cuts"}),
    "mouth": frozenset({"singing", "closed"}),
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
class PromptAuditReport:
    conflicts: list[PromptConflict]
    rewritten_shot_ids: list[str]
    audited_shots: int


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


def _conflict_finding(shot: Shot, conflict: PromptConflict) -> GlitchFinding:
    field: Literal["still_prompt", "motion_prompt"] = (
        "still_prompt" if conflict.kind == "still" else "motion_prompt"
    )
    prose_quotes = [c.quote for c in conflict.claims if c.from_prose]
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
    for start in range(0, len(shots), _AUDIT_BATCH_SIZE):
        batch = shots[start : start + _AUDIT_BATCH_SIZE]
        composed: dict[tuple[str, str], tuple[str, str]] = {}
        blocks: list[str] = []
        for shot in batch:
            for kind, text, prose in _compose(manifest, shot, config, overlay_hook=overlay_hook):
                composed[(shot.id, kind)] = (text, prose)
                blocks.append(f"PROMPT id={shot.id} kind={kind}\n{text}")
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
                )
            )

    for conflict in conflicts:
        if conflict.composer_only:
            log.error(
                "Composer clause contradiction (prompt composer bug): %s", conflict.describe()
            )
        else:
            log.warning("Composed prompt conflict: %s", conflict.describe())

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
    return PromptAuditReport(
        conflicts=conflicts, rewritten_shot_ids=rewritten, audited_shots=len(shots)
    )
