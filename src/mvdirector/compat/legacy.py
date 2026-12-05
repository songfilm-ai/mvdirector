# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Model-named settings kept only for backwards compatibility. Removed in mvdirector 2.0.

Each shim reproduces the exact pre-1.3 behavior and logs a deprecation warning pointing at the
model-agnostic replacement. Nothing outside this module may branch on a model family name.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Collection
from typing import Literal

log = logging.getLogger(__name__)

REMOVAL_VERSION = "2.0"

_warned: set[str] = set()
_warned_lock = threading.Lock()


def warn_once(key: str, message: str) -> None:
    """Log a deprecation warning once per process for key."""
    with _warned_lock:
        if key in _warned:
            return
        _warned.add(key)
    log.warning("Deprecated (removed in mvdirector %s): %s", REMOVAL_VERSION, message)


# ----------------------------------------------------------------- prompt_profile -> prompt cues

# Exact (still_cue, motion_cue) text that prompt_profile appended before 1.3.
LEGACY_PROMPT_CUES: dict[str, tuple[str, str]] = {
    "ltx": (
        "Single-paragraph present-tense live-action frame with natural optical depth.",
        "Present-tense continuous physical motion with natural camera inertia.",
    ),
    "h3": (
        "Clean single-beat composition with clear subject focus and natural depth.",
        "Single continuous camera trajectory with grounded physical motion.",
    ),
    "wan": (
        "Balanced cinematic framing with coherent spatial geometry and consistent texture.",
        "Continuous fluid physical motion with coherent subject dynamics and steady camera pacing.",
    ),
    "qwen": (
        (
            "Crisp photographic detail with faithful material texture, natural skin tones, "
            "and exact composition."
        ),
        "Consistent subject identity and spatial layout through smooth continuous movement.",
    ),
    "anima": (
        "Expressive keyframe composition with clear subject silhouette and atmospheric depth.",
        (
            "Expressive continuous character motion with clear silhouette readability and "
            "steady framing."
        ),
    ),
    "moss": (
        (
            "Naturalistic live-action framing with grounded physical lighting and crisp edge "
            "separation."
        ),
        "Steady physically plausible subject movement with coherent lighting and natural timing.",
    ),
    "krea": (
        "High-clarity photographic frame with fine surface detail and natural tonal balance.",
        "Clean unbroken action with sharp subject continuity and smooth camera progression.",
    ),
    "zimage": (
        (
            "Direct literal scene composition with clean lighting, sharp subject focus, and "
            "minimal clutter."
        ),
        "Direct continuous physical action with stable framing and consistent lighting.",
    ),
    "seedance": (
        "Lock subject identity, wardrobe, and environment layout cleanly.",
        "Follow rhythmic motion beats smoothly while keeping subject and wardrobe locked.",
    ),
    "magi2": (
        "Physically grounded lighting and spatial layout ready for continuous motion.",
        "Continuous unbroken physical trajectory with steady exposure and lighting progression.",
    ),
    "kling": (
        "Sharp subject focus with natural optical depth separation.",
        "Smooth subject-led physical action with steady optical camera motion.",
    ),
}

LEGACY_PROMPT_PROFILE_NAMES: frozenset[str] = frozenset({"generic", *LEGACY_PROMPT_CUES})

# Import-compatible alias of the removed ``mvdirector.models.PromptProfile`` type.
PromptProfile = Literal[
    "generic",
    "ltx",
    "h3",
    "wan",
    "qwen",
    "anima",
    "moss",
    "krea",
    "zimage",
    "seedance",
    "magi2",
    "kling",
]


def prompt_profile_for_cues(still_cue: str | None, motion_cue: str | None) -> str:
    """Best-effort reverse lookup for code that still reads ``.prompt_profile``."""
    warn_once(
        "prompt_profile:read",
        "reading .prompt_profile; read the explicit prompt cue fields instead.",
    )
    for name, cues in LEGACY_PROMPT_CUES.items():
        if (still_cue, motion_cue) == cues:
            return name
    return "generic"


def composer_prompt_cue(
    prompt_cue: str | None, prompt_profile: str | None, *, is_motion: bool
) -> str | None:
    """Resolve the deprecated ``prompt_profile=`` keyword on the prompt composers."""
    if prompt_profile is None or prompt_cue is not None:
        return prompt_cue
    # 1.2 composers ignored names they did not know, so only known names map to a cue here.
    if prompt_profile not in LEGACY_PROMPT_PROFILE_NAMES:
        return None
    still_cue, motion_cue = prompt_profile_cues(prompt_profile, where="compose")
    return motion_cue if is_motion else still_cue


def prompt_profile_cues(name: str, *, where: str) -> tuple[str | None, str | None]:
    """Translate a legacy prompt_profile value into (still_cue, motion_cue).

    Raises ValueError for unknown names, as the old enum did.
    """
    if name not in LEGACY_PROMPT_PROFILE_NAMES:
        allowed = ", ".join(sorted(LEGACY_PROMPT_PROFILE_NAMES))
        raise ValueError(f"{where}.prompt_profile {name!r} is not one of: {allowed}.")
    if name == "generic":
        return (None, None)
    warn_once(
        f"prompt_profile:{where}:{name}",
        f"{where}.prompt_profile={name!r}; set the equivalent explicit prompt cues "
        "(still_prompt_cue / motion_prompt_cue, or prompt_dialect.still_cue / motion_cue) instead.",
    )
    return LEGACY_PROMPT_CUES[name]


# ----------------------------------------------------------------------- quantizer name aliases

LEGACY_QUANTIZER_ALIASES: dict[str, str] = {
    "wan_4n_plus_1": "4n+1",
    "ltx_8n_plus_1": "8n+1",
    "minimax_17k_plus_5": "17k+5",
}


def normalize_quantizer_alias(value: str) -> str:
    canonical = LEGACY_QUANTIZER_ALIASES.get(value)
    if canonical is None:
        return value
    warn_once(f"quantizer:{value}", f"temporal.quantizer={value!r}; use {canonical!r} instead.")
    return canonical


# ------------------------------------------------------- capability hints from workflow names


def workflow_name_hints(name: str, workflow: str, inputs: Collection[str]) -> dict[str, object]:
    """Baseline capability hints the pre-1.3 engine guessed from workflow names.

    Returns keys among size_multiple, supports_nag and requires_latent_size. Callers
    apply them only as a fallback below explicit bindings metadata and warn when they matter.
    """
    label = f"{name} {workflow}".lower()
    hints: dict[str, object] = {}
    if "ltx" in label:
        hints["size_multiple"] = 64
        hints["supports_nag"] = not ("lipsync" in label or "audio" in inputs)
    if "infinitetalk" in label:
        hints["requires_latent_size"] = True
    return hints


# ------------------------------------------------------------------------- setup video presets

# Legacy preset key -> (grid preset key it extends, extra settings it applied).
LEGACY_VIDEO_PRESETS: dict[str, dict[str, object]] = {
    "ltx": {
        "label": "8n+1 frames, 64px grid, close-up lip-sync framing (legacy preset)",
        "frame_multiple": 8,
        "frame_offset": 1,
        "size_multiple": 64,
        "max_clip_seconds": 8.0,
        "prompt_profile": "ltx",
        "lipsync_widest_framing": "close_up",
        "replacement": "8n+1",
    },
    "wan": {
        "label": "4n+1 frames, 64px grid (legacy preset)",
        "frame_multiple": 4,
        "frame_offset": 1,
        "size_multiple": 64,
        "max_clip_seconds": 8.0,
        "workflow_note": (
            "Set `comfy.workflows.lipsync: infinitetalk_lipsync.bindings.json` in project.yaml "
            "and export its matching `.api.json` workflow from ComfyUI."
        ),
        "replacement": "4n+1",
    },
    "wan-i2v": {
        "label": "4n+1 frames, any resolution, 5s clips (legacy preset)",
        "frame_multiple": 4,
        "frame_offset": 1,
        "size_multiple": 1,
        "max_clip_seconds": 5.0,
        "replacement": "4n+1",
    },
}

# Preset a brand-new project gets when none is chosen; becomes a grid preset in 2.0.
LEGACY_DEFAULT_NEW_PROJECT_PRESET = "ltx"


# ------------------------------------------------------- default workflows & shipped templates

# Default comfy.workflows map; 2.0 switches to the neutral t2i/still/lipsync/i2v starters.
LEGACY_DEFAULT_WORKFLOWS: dict[str, str] = {
    "t2i": "qwen_t2i.bindings.json",
    "still": "qwen_edit_still.bindings.json",
    "lipsync": "ltx_lipsync.bindings.json",
    "i2v": "ltx_i2v.bindings.json",
}

# Model-specific bindings still shipped in templates/workflows/ (byte-identical to 1.2) so
# existing projects and integrations that scaffold or compare against them keep working.
LEGACY_TEMPLATE_FILES: frozenset[str] = frozenset(
    {
        "anima_illustrated.bindings.json",
        "infinitetalk_lipsync.bindings.json",
        "krea2_look.bindings.json",
        "latent_refine_upscale.bindings.json",
        "latentsync_lipsync.bindings.json",
        "longcat_avatar_lipsync.bindings.json",
        "ltx25_first_last_hero.bindings.json",
        "ltx_i2v.bindings.json",
        "ltx_lipsync.bindings.json",
        "minimax_h3_ref2va.bindings.json",
        "moss_image_edit.bindings.json",
        "qwen_edit_still.bindings.json",
        "qwen_t2i.bindings.json",
        "r2v_audiolock_lipsync.bindings.json",
        "seedance_lipsync.bindings.json",
        "wan21_infinitetalk_lipsync.bindings.json",
        "wan22_cutaway.bindings.json",
        "wan_dancer_choreo.bindings.json",
        "zimage_draft.bindings.json",
    }
)
