# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Model-based visual judgment: does the frame match the shot, the character and the rules?"""

from __future__ import annotations

import errno
import logging
import math
import os
import re
import stat
import threading
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mvdirector.errors import ConfigError, LLMError
from mvdirector.llm import LLMClient, image_block, text_block
from mvdirector.llm.base import call_complete_json
from mvdirector.models import (
    MOUTH_HIDDEN_VIDEO_ROLES,
    TEMPORAL_DEFECT_TAGS,
    AssetKind,
    CameraAnglePreset,
    Character,
    ContinuityMode,
    DefectTag,
    FaceVisibilityMode,
    Framing,
    Manifest,
    MirrorDefect,
    MouthStateMode,
    Shot,
    ShotType,
    WardrobeState,
    effective_vocal_effort_tier,
    reflected_view,
)
from mvdirector.planning.compiled import (
    CompiledAttempt,
    compile_shot_for_qc,
    shot_staging_hides_mouth,
)
from mvdirector.planning.prompts import (
    _QUOTED_DIEGETIC_TEXT_RE as _QUOTED_DIEGETIC_TEXT_RE,
)
from mvdirector.planning.prompts import (
    constrain_stationary_lipsync_motion,
    exclusion_core,
    extract_negative_exclusions,
    has_camera_or_subject_travel,
    has_quoted_diegetic_text,
    has_stylized_proportions,
    join_names,
    merged_learned_rules,
    motion_facts_bypass_travel_guard,
    scrub_frontal_facial_details,
    scrub_lower_body_wardrobe,
    uses_fallback_wardrobe_sheet,
)
from mvdirector.planning.prompts import (
    forbids_text_or_logo as _forbids_text_or_logo,
)
from mvdirector.planning.resolver import is_manifest_realistic_style
from mvdirector.planning.wardrobe import (
    absent_accessories_for_state,
    compute_per_character_absent_accessories,
    merge_active_accessories_into_description,
    resolve_character_state,
    wardrobe_text_for_framing,
)

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from mvdirector.planning.resolver import PromptOverlayHook

_SCORING_CALIBRATION_TEMPLATE = """Scoring calibration:
- Score >= {clean:.2f} on a dimension when there are no concrete defects to report in 'issues'.
- Use a modest passing score ({polish_lo:.2f}-{polish_hi:.2f}) for minor polish misses that do not
  warrant a hard fail.
- Reserve scores below {cutoff:.2f} strictly for concrete, named defects listed in 'issues'.
- Avoid clustering real defects just above {cutoff:.2f} (e.g. {polish_lo:.2f}) to soft-pass them:
  wrong-category or warped focal props, duplicated singular props, or extra unrequested figures
  MUST score clearly below {cutoff:.2f} and be named in 'issues'.
- Never assign a lukewarm {lo:.2f}-{hi:.2f} score to a clean image/clip with empty 'issues'."""


def format_scoring_calibration(thresholds: Mapping[str, float] | None = None) -> str:
    """Build scoring calibration aligned to the active Vision QC hard-minimum thresholds."""
    cutoff = 0.70
    valid_items: list[tuple[str, float]] = []
    if thresholds:
        for dim, raw in thresholds.items():
            if (
                not isinstance(raw, bool)
                and isinstance(raw, (int, float))
                and math.isfinite(float(raw))
                and 0.0 <= float(raw) <= 1.0
            ):
                valid_items.append((dim, float(raw)))
        if valid_items:
            cutoff = max(val for _, val in valid_items)
    lo = max(0.0, cutoff - 0.10)
    hi = max(lo, cutoff - 0.01)
    # The clean floor and the passing polish band must both sit at or above the active cutoff
    # even after 2-decimal formatting; a fixed 0.85/0.84 ceiling told the judge to "pass" minor
    # misses with failing scores once a project raised a hard minimum above ~0.83.
    min_pass = min(1.0, math.ceil(cutoff * 100 - 1e-9) / 100)
    clean = min(1.0, max(0.85, min_pass + 0.05))
    polish_lo = max(min_pass, min(min_pass + 0.02, clean - 0.01))
    polish_hi = max(polish_lo, min(min_pass + 0.12, clean - 0.01))
    text = _SCORING_CALIBRATION_TEMPLATE.format(
        cutoff=cutoff, lo=lo, hi=hi, polish_lo=polish_lo, polish_hi=polish_hi, clean=clean
    )
    if valid_items:
        parts = [f"{dim} < {val:.2f}" for dim, val in valid_items]
        text += (
            f"\n- Active pass/fail cutoffs for this check ({', '.join(parts)}): any score "
            "below its cutoff is a hard failure and MUST include a concrete issue and fix."
        )
    return text


_SCORING_CALIBRATION = format_scoring_calibration()

_GRADE_ONLY_NOTE = """

Grade-only mismatches ('grade_only_mismatch'): set it to true ONLY when every issue you list is a
global exposure, brightness, contrast or white-balance mismatch (for example 'night interior too
bright' or 'overall cast too warm for the set') that a uniform color grade of the whole frame
would fix, and composition, subject, identity, action, wardrobe and artifacts are otherwise
acceptable. Set it to false whenever any listed issue concerns anything else, including local
lighting direction or silhouette polarity, and false when 'issues' is empty."""

_DIRECTION_BEATS_RUBRIC = """Structured direction adherence ('direction_beats'):
- Extract up to 4 explicit direction commitments requested in the shot specification and judge
  each one independently:
  * 'camera_move' (video ONLY; omit on single stills): explicit camera movement (e.g., dolly
    push-in, pull-back, crane rise, pan, tracking glide). Mark 'missed' if the camera remains
    static when movement was explicitly requested, or 'reversed' if it moves the opposite way
    (e.g., zooms in on a pull-back).
  * 'primary_action': main physical action or pose requested (e.g., walking mid-stride, lowering
    hands, turning head, opening door). Mark 'missed' if never executed, or 'reversed' if the
    subject does the opposite (e.g., raises arms instead of lowering hands).
  * 'gaze_or_pose': explicit eyeline/facing/orientation (e.g., looking downcast, angled
    screen-right, holding unbroken eye contact). On video clips with an approved Frame 1
    baseline, inherit Frame 1's starting eyeline, head/body facing, and resting posture/arm
    placement; mark 'missed' or 'reversed' ONLY for new contradictory gaze or pose reversals
    introduced across frames 2 -> N (relative to Frame 1), NOT for static eyeline, facing, or
    resting posture already present in Frame 1 (if a starting gaze/pose issue was already present
    in Frame 1, omit it or set 'present_in_frame1': true). On stills or unapproved starting
    frames, mark 'missed' or 'reversed' if clearly contradicted.
  * 'mouth_state': explicit singing vs. closed-mouth constraint (e.g., mouth stays closed on a
    silent shot). On video clips with an approved Frame 1 baseline, inherit Frame 1's starting
    mouth posture and mark 'reversed' ONLY when new talking or singing articulation (jaw opening
    or lip flapping relative to Frame 1) begins across frames 2 -> N, NOT for a static open or
    parted mouth already present in Frame 1 (if already open statically in Frame 1, omit it or
    set 'present_in_frame1': true). On stills or unapproved starting frames, mark 'reversed' if
    a silent subject opens their mouth wide or smiles toothily when closed lips were specified.
  * 'prop_or_framing': explicit hero prop presence/interaction or framing scale (on videos, judge
    temporal prop/framing continuity across frames 2 -> N rather than static frame-1 layout).
- Only include aspects explicitly requested in the shot specification (omit unrequested aspects).
- Use status 'matched' (clearly executed), 'partial' (subtle or partially executed in the right
  direction), 'missed' (completely absent), or 'reversed' (contradicted/opposite).
- Always set 'severity' on every beat to 'hard' or 'soft':
  * 'hard': core continuity or production defects — ALL 'mouth_state' violations, ALL supported
    'camera_move' misses/reversals, ALL 'prop_or_framing' failures, major 'primary_action'
    omissions/reversals, and severe structural 'gaze_or_pose' contradictions (such as turning
    completely back-to-camera when frontal framing was requested or reversing scene staging
    orientation).
  * 'soft': acting and micro-direction nuances — subtle 'gaze_or_pose' deviations (brief
    glances, slight eyeline or head-angle variance, subtle posture or arm/hand placement —
    especially on audio-driven stationary lip-sync clips where supports_camera_motion=false) and
    minor 'primary_action' micro-gestures that do not break shot continuity.
- Do NOT excuse a 'hard' missed camera move or a 'hard' reversed action, orientation, or mouth
  state as a minor polish imperfection.
"""

_FORENSIC_TELLS_RUBRIC = """  * Cluster-of-Tells Forensic Rubric — inspect explicitly for these AI
    video/image failure tells:
    1. Teeth collapse: blurred, fused, melting, or flickering tooth bars during speech, singing,
       or smiles.
    2. Eyelines & blink physics: dead glassy stare, asymmetric/desynchronized blinks, drifting
       pupils, or wandering gaze.
    3. Contact physics, footing & biomechanics: feet, hands, or props hovering, sliding, or clipping
       through floors, tables, rails, or fingers without weight transfer; hands, fingers, or tools
       hovering or gliding across musical instrument keys, strings, drums, or mechanical controls
       without physically depressing or engaging them; physically impossible or
       absurd footing where a walking/standing subject is perched ON TOP OF a narrow railing,
       handrail, guardrail, or thin elevated parapet edge instead of grounded on the floor, deck,
       or walkway beside it (unless the specification explicitly asks for balancing on a ledge);
       unnatural continuous liquid streams pouring from a chin, beard, or face; or frozen/stiff
       mid-air levitation instead of active jump biomechanics (bent knees/hips, athletic
       takeoff/landing momentum, natural cloth/hair motion) when jumping or leaping is specified.
    4. Lockstep crowds: unrequested background people moving in unnatural robotic unison or showing
       cloned/warped faces (do NOT penalize deliberate synchronized dance choreography or backup
       dancers explicitly requested by the shot specification).
    5. Shadow pops & lighting flicker: shadows snapping, disappearing, detaching from subjects,
       or contradicting light direction across frames (do NOT penalize intentional strobe, laser,
       or stage-lighting pulses explicitly requested by the shot specification).
    6. Waxy / plastic skin: glossy, waxy, porcelain, or plastic skin sheen lacking natural
       texture and light falloff (when targeting live-action photorealism). Judge texture against
       the subject's apparent age: fresh, clear skin with fine texture is correct for teens and
       young adults and is not a defect.
    7. Extra, duplicated, or fused handheld props & scene objects: objects spontaneously appearing,
       duplicating, vanishing, or fusing into hands/fingers mid-shot; in stills or video,
       physically impossible prop-to-prop or prop-to-body fusion (one object growing out of,
       impaled on, or merged into an unrelated object, or a miniature/floating prop perched on a
       character's shoulder), unrequested duplication of a singular focal prop (two copies of
       an object the spec calls singular; never penalize natural multiples like books on a shelf),
       or wrong/severely malformed focal prop geometry (object rendered as an unrelated object
       category, missing a defining structural component, warped/merged/irregular repeating
       mechanical geometry such as keys, strings, frets, gears, spokes, valves, or dials,
       substituted material textures contradicting the prop's description or locked condition, or
       impossible ignition/combustion sources where flames, fire, or embers erupt from solid
       non-combustible surfaces without a plausible fuel, wick, burner, or fixture).
    8. Chirality flips: asymmetric scars, moles, tattoos, jewelry, hair partings, or handedness
       flipping left-to-right against the reference image or between frames.
    9. Structural completeness & physical containment: vehicles, furniture, or major props that
       are visibly incomplete, sliced, or gutted within the scene (missing doors, wheels, front
       or rear halves, or missing structural sections unless the specification explicitly asks
       for a wrecked or stripped object), impossible physical containment (e.g. a seat or person
       placed outside a closed cabin, or furniture detached/floating in mid-air),
       impossible vehicle or anatomical orientation (e.g. mismatched front/rear vehicle lights,
       duplicated or wrong-side controls relative to the operator, or a head/neck twisted backward
       past natural anatomical limits over the shoulders),
       grossly implausible prop-to-subject scale (e.g. a small handheld object scaled as tall as a
       character's torso), or extra deformed/unrequested humanoid or figure shapes appearing in
       a b-roll cutaway. Do not penalize normal camera-edge framing crops.
   10. Mirror & reflection consistency: when a mirror or reflective surface shows a subject, the
       reflection contradicts the foreground subject's pose, raised/lowered arms or hands,
       facing, clothing, or identity (ignore normal optical left-right mirror reversal), or on
       video clips the reflection's hand, arm, head, or gaze movement lags behind or moves
       independently of the foreground performer across frames 2 -> N.
   11. Unprompted living beings: prominent or foreground animals, pets, birds, or extra people
       that the specification does not ask for, cloned crowd poses where background figures
       repeat the identical pose, outfit, or face (do NOT penalize deliberate
       synchronized choreography requested by the specification), and over-the-shoulder (OTS)
       foreground cloning where a foreground corner shoulder or back-of-head silhouette duplicates
       a cast member already visible in the midground or background (same hair, silhouette, or
       wardrobe appearing twice). Incidental background extras
       consistent with a populated setting (e.g., street, bar, crowd, stadium) are not a tell;
       only flag prominent/foreground unprompted figures or duplicate/cloned subjects.
   12. Non-human body invariants: when the character description gives a non-human, robotic,
       cyborg, prosthetic, or creature body part (e.g. metal legs, a chrome arm, hooves, scales),
       a plain human version of that part rendered instead (bare human feet on metal legs, a
       flesh hand on a chrome arm) breaks the character and must be penalized in
       character_match.
   13. Micro-accent drift (close-up and medium close-up only): small invariant details from the
       reference (freckle clusters, gold-leaf or glitter flecks, piercings, small scars, beauty
       marks) missing, multiplied, moved, or changed noticeably in scale.
   14. Close-up face seams (close-up and medium close-up only): a vertical seam or symmetry split
       down the center of the face, white or grey smudges under the nose or along the lip line,
       or eye color or iris shape drifting from the reference.
   15. Pause-test hand structure: fused featureless "bread-roll" fingers lacking distinct knuckles
       or nail beds, thumb-only/stub hands missing remaining fingers, wrong-side thumbs,
       fingernails rendered on the palm side, or unnaturally elongated/cramped finger grips
       (inspect especially closely on stylized or non-human characters).
   16. Inconsistent cyclic & rotational motion: spinning or rotating mechanisms — such as
       identical ceiling or box fans, vehicle wheels, propellers, turbines, gears, vinyl
       turntables, or clock hands — spinning in conflicting or opposite directions when they
       should match, abruptly reversing spin mid-clip, wobbling off-axis, or freezing static
       while active rotation or travel is depicted (do NOT penalize intentionally parked wheels
       or switched-off appliances when no motion is requested).
    A single subtle tell warrants noting; a severe tell (teeth collapse, contact clipping or
    hovering, impossible footing on top of a narrow railing/parapet, unnatural liquid stream
    pouring from face/chin, shadow pop, extra or vanishing handheld prop, prop-to-prop or
    miniature shoulder-prop fusion, unrequested
    duplication of a singular focal prop, wrong/severely malformed focal prop geometry, implausible
    prop scale, extra deformed figure in b-roll, chirality flip, incomplete/gutted vehicle or
    impossible physical containment, impossible vehicle light/steering or backward neck/joint
    orientation, mirror-reflection pose/identity mismatch or reflection motion lag,
    pause-test hand-anatomy defect (fused/featureless fingers, palm-side nails, wrong-side thumb,
    or cramped/unnatural grip), inconsistent cyclic/rotational motion (fans, wheels, propellers,
    or clock hands spinning in conflicting directions, frozen, or reversing), a prominent or
    foreground unprompted animal or extra person, a human body part replacing a described
    non-human one, or a center-face seam) or a cluster of 2+ simultaneous tells MUST be named in
    'issues' and penalized clearly in artifact_free (<= 0.40) or character_match."""

_VIDEO_SCOPE_NOTE = """
- Video scope: these frames were animated from an already-approved first frame, so video
  generation cannot change static framing distance/scale/crop (such as medium vs. close-up),
  static camera angle, elevation, or horizon tilt (such as low_angle, high_angle, worms_eye,
  dutch_tilt, overhead, or eye-level), baseline lighting polarity (such as front-lit
  vs. backlit silhouette), baseline costume exposure/colors, starting garment collar/lapel/button
  closure state, starting resting hand/arm placement (such as a hand already positioned near the
  jaw/chin in frame 1), baseline starting eyeline, head/body facing, and resting posture already
  present in frame 1, baseline starting mouth posture already present in frame 1 (such as an
  approved still that begins with parted lips or an open mouth), set layout, background crowd
  presence or absence in frame 1, or minor left/right accessory placement inherited from frame 1.
  NEVER hard-fail spec_match, artifact_free, or character_match for static framing scale, static
  camera angle/elevation/tilt, lighting polarity, costume exposure/closure, starting hand
  placement, static baseline gaze/facing/posture, static baseline mouth posture, or background
  crowd presence already present in
  frame 1. Instead, judge spec_match and artifact_free strictly on temporal execution across
  frames 1 -> N: motion adherence, natural grounded human acting and locomotion (penalize nervous
  jitter, erratic head/shoulder twitching, aimless back-and-forth pacing or direction reversals,
  or abrupt unintended 180-degree orientation flips; score spec_match <= 0.45), gaze/pose
  continuity (on clips animated from an approved frame 1, inherit frame 1's starting eyeline,
  facing, and resting posture and penalize or mark direction_beats.gaze_or_pose='missed'/'reversed'
  ONLY for new contradictory gaze or pose reversals introduced across frames 2 -> N, never for
  static eyeline, facing, or resting posture already present in frame 1), lip-sync/expression
  (on non-singing or locked-mouth clips animated from an approved frame 1, inherit frame 1's
  baseline mouth posture and penalize ONLY new jaw drops or talking/singing mouth flaps introduced
  across frames 2 -> N — never fail spec_match or mark direction_beats.mouth_state='reversed'
  solely because frame 1 already started with an open or parted mouth; on active
  lip-sync shots normal open-mouth singing/rapping articulation is expected and must NEVER be
  penalized as a violation, whereas when 'Expression register' calls for a grave, solemn,
  resolute, urgent, defiant, angry, or melancholic vocal delivery penalize any clear warm/cheerful
  smile or broad toothy grin with upturned mouth corners — even on 1-2 frames — as an
  emotional-tone mismatch (score spec_match <= 0.45); when no somber 'Expression register'
  restriction is present, or when 'First frame', 'Action', or 'Expression register' explicitly
  asks for a faint, bittersweet, or warm smile, honor that requested expression instead of
  penalizing it against 'Emotional tone'; on active lip-sync singing shots also
  judge expressive vocal engagement across frames 2 -> N — eyes, brows, breath, and subtle head
  phrasing must match the shot's energy tier; penalize dead/waxen karaoke delivery where only
  the lower jaw hinges while eyes, brows, and head remain completely frozen like a statue on
  medium- or high-energy singing shots, scoring spec_match <= 0.45, while permitting quiet
  restraint on whisper or intimate low-intensity lines), unintended
  camera-path dolly/zoom overshoot or severe unintended zoom-in/scale drift (>~25% tighter framing
  or cropping the subject's head, face, headroom, limbs, footwear, or focal props intact in frame 1
  when a static/locked camera was requested; score spec_match <= 0.40), spontaneous mid-clip
  visual, lighting, or physics glitches not present in frame 1 (stray light/energy streaks,
  unrequested mid-clip exposure darkening/crush-to-black or neon/green/cyan/yellow color-cast
  shifts, spontaneous unrequested internal/emissive/incandescent/neon glows or blinding halos
  radiating from opaque non-luminous surfaces such as skin, fabric, paper, metal, furniture, or
  props that were not self-luminous in frame 1, materialized 3D geometric lines or overlays
  cutting across the face/body/scene, or detached floating/flying garments or objects defying
  gravity or airflow; score artifact_free <= 0.40), semi-transparent ghost silhouettes,
  double-exposure subject echoes, or blended translucent duplicate torsos/heads/limbs emerging in
  frames 2 -> N (score artifact_free <= 0.35 and name the ghosting/double-exposure artifact in
  'issues'), completely frozen statue-like background crowds when active crowd motion is requested
  (score spec_match <= 0.55), and temporal stability (no flicker, morphing, melting, identity
  drift, unintended scene cuts, teeth collapse, broken eyelines/blinks, hovering/clipping contact
  physics, lockstep crowds, shadow pops, waxy plastic skin drift, extra/vanishing handheld props,
  or mid-clip chirality flips)."""

_VIDEO_FRAME1_DEFECT_NOTE = (
    " Set 'frame1_defect' to true ONLY when a failing defect (such as a violated explicit "
    "exclusion, duplicated singular focal prop, unwanted extra person/object, malformed focal "
    "prop, harsh blinding glare/exposure hotspot baked into frame 1, broken/unstable starting "
    "pose or anatomy, or wrong character/wardrobe) is ALREADY visibly present in Frame 1 (the "
    "starting still) rather than introduced in frames 2 -> N; otherwise set 'frame1_defect' to "
    "false."
)

_VIDEO_OBSERVER_NOTE = """
- temporal_changes (video only): explicitly distinguish static traits ALREADY present in frame 1
  (initial framing/crop, static camera angle/elevation/horizon tilt, baseline front-lit vs.
  silhouette lighting polarity, baseline costume
  colors/collar closure, starting hand placement, baseline starting eyeline, head/body facing,
  and resting posture already present in frame 1, baseline starting mouth posture (closed vs.
  already parted/open in frame 1), baseline background crowd presence or absence, baseline
  practical light sources) from changes introduced across frames 2 -> N: note any nervous jitter,
  erratic head/body twitching, aimless back-and-forth pacing or direction reversals, abrupt
  unintended 180-degree orientation flips, new contradictory gaze/eyeline or posture reversals
  introduced after frame 1 (distinguishing them from static eyeline or posture already present in
  frame 1), or new jaw opening or talking/singing mouth
  articulation deltas introduced after frame 1 on silent shots; any unintended camera zoom-in,
  scale drift (>~25% tighter framing), or dolly overshoot
  cropping the subject's head, face, headroom, limbs, footwear, or focal props intact in frame 1;
  any spontaneous mid-clip exposure darkening/blowout, neon/color-cast shifts, light/energy
  streaks, unrequested internal/emissive/neon glows or blinding halos erupting from opaque
  non-luminous surfaces (skin, fabric, paper, metal, furniture, props) not glowing in frame 1,
  materialized 3D geometric overlays, or detached flying garments/objects defying physics; any
  semi-transparent ghost silhouettes, double-exposure subject echoes, or blended translucent
  duplicate torsos/heads/limbs appearing across frames 2 -> N; whether background crowds move
  naturally or remain frozen like statues; and when a subject's mouth moves or appears to sing,
  whether their eyes, brows, and head show living vocal engagement or stay frozen like a wax
  mannequin while only the mouth moves."""

_TRADEMARK_BLEED_NOTE = """List in 'trademark_bleed' each real-world brand logo, broadcaster or
network mark (such as a music-TV or streaming-service bug) or AI-generator corner watermark visible
in the frame that the specification does NOT request, naming each mark briefly (empty if none).
Overlay text and faux lettering are judged elsewhere; list only identifiable marks."""

_DEFECT_TAG_DEFINITIONS: dict[DefectTag, str] = {
    DefectTag.CAMERA_ANGLE: "wrong static camera elevation/angle (e.g. eye-level vs overhead/low)",
    DefectTag.FRAMING: "wrong static shot distance/crop/headroom (e.g. close-up vs wide, cut feet)",
    DefectTag.SPATIAL_ORIENTATION: "wrong facing/eyeline/entrance direction or left-right flip",
    DefectTag.SILHOUETTE_POLARITY: "front-lit subject when dark backlit silhouette was requested",
    DefectTag.STUDIO_BACKDROP: "plain blank studio backdrop replacing the requested environment",
    DefectTag.WARDROBE_MISMATCH: "wrong costume state, outfit, or missing signature garment",
    DefectTag.SUBJECT_COUNT: "missing, duplicated, cloned, or extra unrequested people/characters",
    DefectTag.BACKGROUND_DRIFT: "unrequested moving object/person/scenery shift in background",
    DefectTag.PROP_DUPLICATION: "unrequested extra copy of a singular hero/focal prop",
    DefectTag.PROP_GEOMETRY_SCALE: "malformed, wrong-category, or implausibly scaled hero prop",
    DefectTag.PLATE_MISMATCH: "location/set plate layout or architecture contradicts the action",
    DefectTag.CAMERA_DRIFT: "unintended mid-clip camera zoom-in, pan, or scale drift in video",
    DefectTag.ANATOMY_HAND: "localized hand/finger/limb/face/teeth rendering glitch (in-paintable)",
    DefectTag.POSE_MISMATCH: "stiff reference cutout or wrong full-body pose/action (must restage)",
    DefectTag.LIPSYNC_TRACKING: "mouth/jaw fails to track singing audio or moves on silent shot",
    DefectTag.TEXT_ARTIFACT: "unwanted overlaid text, faux lettering, logo, or watermark",
    DefectTag.OPTICAL_REFLECTION: "impossible or mismatched mirror/glass reflection physics",
    DefectTag.DURATION_MOTION: (
        "mid-clip temporal morphing, flicker, ghosting, frozen motion, or pacing (frames 2->N)"
    ),
}

_DEFECT_TAGS_NOTE = (
    " Whenever 'issues' is non-empty, populate 'defect_tags' with every applicable tag from this "
    "closed enum (empty list when 'issues' is empty): "
    + "; ".join(f"{tag.value} ({_DEFECT_TAG_DEFINITIONS[tag]})" for tag in DefectTag)
    + "."
)

_SYSTEM = (
    """You are the quality-control supervisor on an AI-generated music video. You are
shown {subject}. First fill 'observed_summary' with a 1-2 sentence factual inventory of what is
actually visible (exact counts of figures and focal objects, their true object categories/shapes,
lighting direction, and framing) BEFORE assigning numeric scores. Judge strictly against the shot
specification.

Score from 0 to 1:
- spec_match: framing, camera distance, setting, lighting and action match the specification, and
  the production rules that can be judged from {frames_word} are followed.
  * Explicit exclusions & absences: verify every 'no ...', 'without ...', 'missing ...' or
    'Must NOT appear' constraint in the specification (such as a forbidden object, missing part,
    removed outer garment, or 'no people'). If a forbidden object, part, garment, or person is
    visible anyway—or if
    any recognizable human face, named cast member, or unrequested person appears when no singer
    should be visible (anonymous backlit silhouettes, distant blurred crowds, inanimate figurines,
    or hands-only inserts are acceptable on b-roll ONLY when the shot description explicitly asks
    for them, never recognizable faces or named cast)—score spec_match <= 0.2 and name the
    offending element in 'issues'.
  * Environmental scale: for realistic human styles, people and props must sit at realistic
    physical scale relative to doors, windows, furniture and buildings (a person near a house or
    manor must never appear giant or nearly as tall as the architecture; score spec_match <= 0.2
    if scale is implausible, or if a wide shot is filled top-to-bottom by a foreground figure).
    For stylized, animated, puppet, or miniature styles, judge scale against the locked reference
    sheet and set rather than photorealistic human ratios.
  * Severity tiers, setting scope & framing detail scale: reserve scores below the active
    spec_match hard cutoff for concrete story or continuity breaks (wrong location, missing
    protagonist, forbidden extra person, violated explicit exclusion, wrong facing/orientation,
    wrong lighting polarity such as front-lit instead of silhouette, wrong wardrobe state,
    missing/misplaced/wrong-category focal prop requested in 'First frame', or missing bold
    signature costume item such as a mask, hat, or primary garment). Secondary objects mentioned
    only in 'Setting' describe ambient backdrop dressing and are NOT mandatory unless also named
    in 'First frame' or 'Hero prop'. On still first-frames of 'lipsync' shots, a relaxed closed
    mouth is valid (audio-driven lip-sync animates naturally from closed or barely-parted lips—do
    NOT hard-fail a still merely because the lips are closed instead of parted). HARD-FAIL
    spec_match when: (a) a requested backlit silhouette renders the subject front-lit with clearly
    lit facial features/wardrobe instead of dark rim-lit polarity, (b) subject facing
    direction contradicts requested entrance/exit/motion orientation (e.g., facing away from instead
    of walking toward a doorway/target), (c) unrequested duplicate/background clone figures
    appear or exact visible cast parity is broken, (d) symmetric or per-character requested
    accessories (such as matching gloves across both hands or paired cast accessories) are missing
    on one hand/person, (e) a requested dynamic action/leap renders as a stiff front-facing
    arms-at-sides cutout lineup, or (f) a hero/focal prop has grossly implausible scale relative to
    the subject or floats impossibly in the upper third/edges. Do not hard-fail spec_match for
    minor polish imperfections (subject slightly closer to center than left/right third, subtle
    camera-angle or eyeline variance when scale and facing are right, slight ambient backdrop/decor
    frame edges or the upper third when scale is realistic, minor foreground/midground
    z-depth placement variance of an intact clearly legible hero prop on the same surface, or tiny
    secondary details like small buttons or subtle prop edge wear that do not resolve cleanly at
    medium/wide framing);
    reflect minor polish misses with a modest passing deduction just above the active hard cutoff.
  * Vocal delivery & cast staging: verify 'Vocal delivery' when present—on simultaneous duet
    shots, BOTH named vocalists must appear in frame with unobstructed mouths singing together; on
    solo two-shots with a listener, ONLY the named solo vocalist sings while the listener's mouth
    stays closed (score spec_match <= 0.2 if a co-singer is missing or the wrong person is singing).
    When 'Expression register' calls for a grave, solemn, resolute, urgent, defiant, angry, or
    melancholic vocal delivery, penalize a broad cheerful toothy smile or grin (upturned mouth
    corners / raised cheeks) as an emotional-tone mismatch (score spec_match <= 0.45) on both
    opening stills and video frames, while never penalizing normal open-mouth singing articulation.
    When no somber 'Expression register' restriction is present — or when 'First frame' or
    'Action' explicitly asks for a faint, bittersweet, or warm smile — honor that requested
    expression rather than penalizing it against 'Emotional tone'.
  * Reference-image priority: when a character reference image is provided, treat the reference
    image as the visual ground truth for character appearance, garment construction/coverage
    (neckline, collar, undershirt/turtleneck, sleeves, coat), and accessory placement; do not
    penalize spec_match for minor text-vs-reference discrepancies (such as an anatomical
    left/right side difference or a skin detail covered by the reference garment) when the shot
    faithfully matches the reference image.
  * Set-plate ground truth: when a REFERENCE SET PLATE image is provided, treat it as the
    physical location ground truth: architectural features, windows, posters, wall signage,
    whiteboards, bulletin boards, wall displays, plaques, and room fixtures that physically
    appear in the REFERENCE SET PLATE are intentional environmental elements of the user's real
    set—NEVER penalize spec_match or artifact_free for background signage, posters, whiteboards,
    windows, or wall text inherited from the REFERENCE SET PLATE (even when generic 'no text',
    'no windows', 'no posters', or 'no logos' exclusions are active). Natural diffusion softening
    or slightly melted strokes on small background posters, charts, signage, or whiteboard
    lettering that spatially correspond to the attached REFERENCE SET PLATE is expected and MUST
    NOT hard-fail artifact_free; reserve hard-fails for overlaid digital typography (subtitles,
    captions, watermarks, title cards) or newly invented foreground text/logos/gibberish not
    present in the set plate.
- artifact_free: no malformed hands or fingers, extra or missing limbs, warped faces,
  melted objects, garbled text, watermarks{video_artifacts}.
  * Overlaid text, diegetic text & emblems: any overlaid typography, opening credits,
    title cards, subtitles, captions, logos, or watermarks—even clean, legible, or stylized serif
    text centered or in a corner—MUST score artifact_free <= 0.2 and be named in 'issues' unless
    the specification explicitly asks for text. Background signage, posters, whiteboards, bulletin
    boards, plaques, or wall displays that visibly originate from an attached REFERENCE SET PLATE
    are physical location ground truth and are ALWAYS exempt from hard-failing spec_match or
    artifact_free (natural diffusion softening or imperfect small background lettering matching the
    set plate's posters/charts/boards is NOT a garbled-text failure; hard-fail only overlaid
    typography or newly invented foreground/midground gibberish NOT originating from the set
    plate).
    Other lettering that physically belongs to the scene (a shop sign, a book cover, a print on
    clothing) is exempt from the overlay rule ONLY when text/letters/writing/logos are NOT
    forbidden by 'Must NOT appear' or Production rules; in that default case, penalize it only
    when garbled, and small, distant, or non-focal handwritten pages, documents, or signs that
    naturally appear as soft illegible ink strokes are NOT garbled-text failures unless the shot
    is a tight insert explicitly featuring readable text. HOWEVER, whenever 'Must NOT appear' or
    Production rules forbid text, letters, writing, or logos, newly invented rendered faux
    Latin/alphanumeric letters, simulated cursive lines, word-like columns, or emblem/logo marks
    on focal foreground/midground props, books, pages, or surfaces (NOT originating from the
    REFERENCE SET PLATE) MUST score both spec_match <= 0.25 and artifact_free <= 0.25 and be
    named in 'issues' (pure non-linguistic marks such as blank surfaces or simple abstract
    strokes, plus tiny unreadable far-background bokeh or tiny distant environmental markings such
    as far-off storefronts or wide-shot vehicle plates/badges, are acceptable).
  * Body proportions & height-to-width ratios: when targeting realistic human styles, check human
    head-to-body, torso-to-leg and height-to-width proportions carefully—vertically squashed or
    compressed bodies, dwarf or stubby legs beneath a wide coat or torso, oversized heads, or stiff
    front-facing reference cutout poses pasted onto a scene MUST score artifact_free <= 0.3. For
    stylized, animated, puppet, doll, claymation, or non-human characters, treat the locked
    reference sheet's head-to-body proportions as intentional ground truth rather than penalizing
    oversized heads.
"""
    + _FORENSIC_TELLS_RUBRIC
    + """
- character_match: the singer matches the character description and, when a reference
  sheet or portrait is given, looks like the same person. A sheet shows the same person from
  several angles. Judge only details large enough to resolve at the stated framing. Check face
  shape, skin tone, hair cut and length, makeup, build and the costume for this shot's wardrobe
  state (for example a cape must be present or absent exactly as specified). When a reference
  sheet or portrait is given, treat it as the visual ground truth for both facial identity and
  wardrobe construction/coverage—neckline, collar, undershirt or turtleneck vs. bare skin,
  sleeves, coat, and accessories must match the reference sheet for this wardrobe state. Score
  character_match <= 0.4 and name the mismatch in 'issues' if a garment layer shown in the
  reference sheet is dropped or altered (for example, replacing a high-neck turtleneck or
  undershirt with bare skin or an open neckline) even when the text description did not repeat
  that layer. For asymmetric identifying marks or accessories, treat the reference image as ground
  truth for anatomical left/right placement; flag a mirror-flipped face, mark, or accessory only
  when it contradicts the reference image (or the text description when no reference image is
  given). When 2+ distinct named performers appear together, verify each character wears strictly
  their own assigned outfit and signature features (score character_match <= 0.45 if two characters
  swap outfits/garments, wear a hybrid/blended mix of each other's clothing, or borrow another
  character's signature wardrobe item). When the specification lists absent wardrobe-state
  accessories for a character, score character_match <= 0.4 and name the bleed in 'issues' if any
  declared absent accessory appears on that character at a framing where it resolves.
  Use null if the specification says no singer should be visible.{video_scope}

"""
    + _DIRECTION_BEATS_RUBRIC
    + "\n"
    + _SCORING_CALIBRATION
    + """{grade_note}

List each concrete problem in 'issues' (empty if none). In 'fix', give one short,
practical, purely AFFIRMATIVE instruction for the prompt describing what SHOULD appear instead
(never repeat 'no <part>' or describe the forbidden artifact). When 'issues' is non-empty, set
'defect_scope' to 'localized' if a small in-place edit keeping the exact framing, camera angle,
lighting, and pose can fix it (e.g. replacing faux text on a page, fixing a small stray object or
localized prop detail), or 'structural' if fixing it requires changing camera angle/elevation,
framing or headroom, subject scale/distance, reversed facing (front vs. back), overall
lighting/silhouette mode, plain studio backdrop replacing the scene environment, wardrobe state
(e.g. jacket worn vs. removed), character pose, or
adding/relocating a missing or grossly misplaced focal object/furniture (null when 'issues' is
empty). """
    + _TRADEMARK_BLEED_NOTE
    + _DEFECT_TAGS_NOTE
    + """{frame1_note}"""
)


# What can fairly be judged at each framing. Small marks and jewelry do not resolve in wide
# shots, so asking for them there causes false failures.
DETAIL_BY_FRAMING = {
    Framing.CLOSE_UP: "Fine details (identifying marks, jewelry, cuffs, hair texture) are visible "
    "and must be correct. Check the face for center seams or symmetry splits, smudges under the "
    "nose or along the lip line, and eye color or iris shape against the reference.",
    Framing.MEDIUM_CLOSE: "Check face, hair, makeup and costume. The finest details may be soft. "
    "Check the face for center seams, smudges at the nose or lip line, and eye color drift.",
    Framing.MEDIUM: "Check face shape, hair, costume and build. Fine marks, small jewelry, and "
    "tiny fasteners such as small coat buttons may not resolve, so do not penalize their absence.",
    Framing.WIDE: "Check silhouette, setting, hair, costume colors, build, and bold signature "
    "accessories (such as a hat, cape, or distinctive mask). Small facial detail, tiny buttons, "
    "and fine prop markings do not resolve at wide distance, so do not penalize them in "
    "spec_match or character_match.",
}


_BLIND_OBSERVER_SYSTEM = """You are a neutral visual observer describing {subject} for a
downstream continuity auditor. You are NOT given any target specification. Report ONLY what is
actually visible in {frames_word}—never guess or assume unseen details.

Describe concretely:
- people_count: integer count of visible people or human figures (0 if empty scene).
- framing: observed shot distance (extreme_close_up, close_up, medium_close, medium, wide).
- subjects: who is visible (exact figure count and whether any background clone/duplicate
  figure or foreground over-the-shoulder silhouette cloning a visible midground/background cast
  member appears), their pose (dynamic action/jump biomechanics vs stiff straight-armed cutout
  stance), facing direction (relative to camera, doorways, exits, and props), lighting polarity on
  the subject (dark backlit silhouette vs front-lit illuminated face/front wardrobe), mouth state
  (open/singing vs closed), teeth clarity, eyelines and blink naturalness, skin texture
  (age-appropriate natural texture vs waxy/plastic sheen), apparent age, hair, clothing layers
  and neckline coverage (e.g. high-neck turtleneck/undershirt vs. open neckline/bare skin, coat,
  sleeves, matching vs mismatched gloves or paired accessories across hands and characters),
  exact left/right placement (chirality) of
  any asymmetric marks/accessories, anatomical proportions and joint/neck orientation (hands,
  limbs, face, body scale, or any head/neck twisted backward past natural limits), contact
  physics (feet/hands/props resting firmly vs hovering, static mid-air levitation, or clipping),
  background crowd behavior (natural vs lockstep clones), and any visible identity or
  garment-coverage differences from the reference image when one is provided.
- setting: visible location, architecture, lighting sources, shadow consistency (any shadow pops
  or lighting jumps across frames), and mood.
- props_and_objects: notable foreground/midground objects and their physical state (e.g. lit vs
  unlit, intact vs broken, missing/extra mechanical parts, any extra/spontaneous/vanishing
  handheld props, any physically fused hybrid props such as one object growing out of another,
  any duplicated singular focal props, malformed repeating mechanical geometry (warped or merged
  keys, strings, frets, gears, spokes, valves, or dials), impossible ignition or combustion
  sources (fire or flames erupting from solid non-combustible surfaces with no fuel, wick, or
  burner), substituted material textures contradicting the prop's material/condition, or
  grossly implausible prop-to-subject scale including absurdly oversized or floating props near
  frame edges or upper third), structural
  completeness and semantic orientation of vehicles or major props within the scene (any missing
  doors, wheels, front/rear halves, gutted interiors, detached/floating seats outside a cabin,
  mismatched front/rear vehicle lights, or duplicated/wrong-side controls relative to the
  operator), and any visible mirrors/reflections (whether the reflection's pose, arm/hand
  positions, clothing, and identity match the foreground subject).
- artifacts_or_text: any visible garbled text, simulated cursive handwriting, faux Latin/word-like
  rows or logo/emblem marks on focal books/pages/papers/props, warped faces/hands,
  unnatural body compression, morphing across frames, teeth collapse, dead eyelines/broken blinks,
  contact hovering/clipping, lockstep crowds, shadow pops, waxy plastic skin, extra handheld props,
  prop-to-prop fusion, unrequested prop duplication, implausible prop scale, chirality flips,
  incomplete/gutted vehicles or impossible physical containment (missing doors/wheels/halves or
  floating seats outside a vehicle), mirror-reflection pose/identity mismatches or reflection
  motion lag, pause-test hand-anatomy defects (fused/featureless fingers lacking knuckles,
  palm-side nails, wrong-side thumbs, stub hands, or cramped/unnatural grips), or inconsistent
  cyclic/rotational motion (identical fans, wheels, propellers, or clock hands spinning in
  conflicting directions, reversing mid-clip, or frozen during active movement), plus
  any typography overlaid on the picture (title cards, opening credits, subtitles, captions, logos,
  watermarks) even when it is clean and legible. Say for each piece of text whether it is overlaid
  on the picture, inherited from the REFERENCE SET PLATE (when a set plate image is provided—such
  as wall posters, whiteboards, signage, displays, or room fixtures matching the reference set),
  or newly invented physically in the scene (a sign, a book cover, a page, an emblem, a clothing
  print) and whether it is focal foreground/midground or tiny distant background. Empty list if
  none.{video_observer_note}"""

_BLIND_AUDITOR_SYSTEM = (
    """You are a strict continuity auditor comparing neutral visual
observations (produced by a blind observer who never saw the requirements) against a shot
specification. You do NOT see the image; rely ONLY on the observed facts and the specification.

Score from 0 to 1:
- spec_match: whether observed framing, people count, setting, props, vocal delivery, camera and
  lighting bans, and all explicit exclusions ('Must NOT appear') satisfy the specification. If a
  forbidden element or banned camera/lighting choice was observed, or a required element clearly
  contradicted the observation, score <= 0.2. On b-roll shots ('No singer should be visible'), fail
  (<= 0.2) if any recognizable human face, named cast member, or unrequested person was observed,
  but allow anonymous backlit silhouettes, distant blurred crowds, inanimate figurines, or
  hands-only inserts when the first-frame description explicitly requests them. Do not
  penalize spec_match for minor text-vs-reference discrepancies (such as anatomical left/right
  accessory side or skin details covered by the reference garment) when the observation matches
  the reference portrait/sheet. Reserve hard-failing spec_match scores for concrete continuity or
  story breaks (secondary objects listed only in 'Setting' are ambient backdrop dressing and not
  mandatory unless named in 'First frame' or 'Hero prop'; on still first-frames of 'lipsync'
  shots, a relaxed closed mouth is valid). Fail spec_match clearly below the active cutoff when
  the observer reports: (a) a front-lit/illuminated subject where backlit silhouette polarity was
  requested, (b) reversed subject facing relative to requested entrance/exit/motion direction,
  (c) unrequested extra/clone figures, a foreground over-the-shoulder silhouette duplicating a
  midground/background cast member, or wrong visible cast parity, (d) missing symmetric or
  per-character requested accessories (e.g., mismatched bare hand when matching gloves or paired
  items were specified), (e) a stiff front-facing straight-armed cutout stance when dynamic action
  or jumping was requested, or (f) grossly implausible prop scale or floating oversized focal props
  near edges/upper third. Treat minor rule-of-thirds centering variance, subtle angle/eyeline
  polish, minor realistic ambient backdrop overlap near edges/upper third, minor
  foreground/midground z-depth placement variance of an intact hero prop on the same surface, or
  unresolved small secondary details (such as tiny buttons at medium/wide framing) as minor passing
  polish deductions just above the active hard cutoff rather than hard failures.
- artifact_free: whether observed anatomy, proportions, faces, hands, and absence of garbled
  text/watermarks/morphing are clean. For stylized, animated, puppet, doll, or non-human styles,
  treat the locked reference sheet's head-to-body proportions as intentional ground truth rather
  than penalizing oversized heads. Apply the Cluster-of-Tells Forensic Rubric: penalize clearly
  (<= 0.40) when the observer reports any severe tell or cluster of 2+ tells among teeth collapse,
  broken eyelines/blinks, hovering/clipping contact physics, frozen mid-air levitation lacking
  active jump biomechanics, lockstep crowds, shadow pops, waxy or plastic skin (in realistic
  styles), extra/vanishing/morphing handheld props, prop-to-prop fusion, unrequested duplication
  of a singular focal prop, wrong/severely malformed focal prop geometry (including malformed
  repeating mechanical geometry, impossible ignition/combustion sources, or substituted material
  textures contradicting a hero prop's locked condition), grossly implausible prop
  scale, extra deformed figures in b-roll, chirality flips,
  incomplete/gutted vehicles or impossible physical containment (missing doors, wheels, or halves
  unless explicitly requested; detached/floating seats outside a cabin), mirror-reflection
  pose/identity mismatches or reflection motion lag, pause-test hand-anatomy defects
  (fused/featureless fingers, palm-side nails, wrong-side thumbs, or cramped/unnatural grips), or
  inconsistent cyclic/rotational motion (identical fans, wheels, propellers, or clock hands
  spinning in conflicting directions, reversing mid-clip, or frozen while active motion is
  depicted). Any
  observed overlaid typography (title cards, opening credits,
  subtitles, captions, logos, watermarks), even clean and legible, MUST score artifact_free <= 0.2
  unless the specification explicitly asks for text. Background signage, posters, whiteboards,
  displays, or fixtures reported as inherited from the REFERENCE SET PLATE are physical location
  ground truth and are ALWAYS exempt (do NOT fail spec_match or artifact_free for them even when
  'no text', 'no windows', 'no posters', or 'no logos' rules are active, and do NOT hard-fail
  natural diffusion softening or slightly melted strokes on small background posters, charts, or
  whiteboard text corresponding spatially to the set plate). Other text that physically belongs to
  the scene is exempt ONLY when text/letters/writing/logos are NOT forbidden by 'Must NOT appear'
  or Production rules (in which case penalize only when garbled, and small/non-focal handwritten
  pages or documents that render as soft illegible strokes should not hard-fail unless readable
  text was explicitly requested). Whenever 'Must NOT appear' or Production rules forbid text,
  letters, writing, or logos (and the shot does not quote literal signage), any newly invented
  visibly rendered faux letters, simulated cursive rows, word-like columns, or logo/emblem marks
  on focal foreground/midground props, books, pages, or surfaces (NOT inherited from the
  REFERENCE SET PLATE) MUST score both spec_match <= 0.25 and artifact_free <= 0.25.
- character_match: whether observed appearance, hair, pinned details, chirality, and wardrobe match
  the character specification and reference portrait/sheet (use null when the spec says no singer
  should be visible). If the observer reports a garment-layer or neckline-coverage mismatch
  against the reference portrait/sheet (such as dropping a turtleneck or undershirt shown in the
  reference to expose bare skin), score character_match <= 0.4. On multi-character shots, if two
  named characters swap outfits, wear a blended/hybrid mix of each other's clothing, or borrow
  another character's signature garment/accessory, score character_match <= 0.45. If the
  specification lists absent wardrobe-state accessories for a character and the observer reports
  any of those items on that character at a framing where they resolve, score character_match
  <= 0.4.{video_scope}

"""
    + _DIRECTION_BEATS_RUBRIC
    + "\n"
    + _SCORING_CALIBRATION
    + """{grade_note}

List concrete contradictions in 'issues' (empty if none). In 'fix', give one affirmative prompt
instruction describing what SHOULD appear instead without repeating 'no <part>'. Set 'defect_scope'
to 'localized' for small in-place edits keeping framing/angle/lighting/pose, 'structural' when
camera angle, framing/headroom, subject scale, overall lighting/silhouette mode, plain studio
backdrop replacing the scene environment, or pose/prop
placement must change, or null when 'issues' is empty. """
    + _TRADEMARK_BLEED_NOTE
    + _DEFECT_TAGS_NOTE
    + """{frame1_note}"""
)

_TURNAROUND_VIDEO_SYSTEM = (
    """You are a character-continuity supervisor auditing a multi-angle character turnaround
reference video. You are shown keyframes sampled from distinct turnaround angles (such as front,
side/profile, three-quarter, back, and close-up face) plus an optional locked reference sheet.

Score from 0 to 1:
- spec_match: every requested turnaround angle is clearly readable with consistent studio
  background, flat diffuse lighting, uniform rendering medium and surface finish matching the
  requested Look across all angles, and stable framing (no unintended cuts, text, or props).
- artifact_free: no anatomical distortions, warped hands/faces, teeth collapse, waxy/plastic skin
  drift (in realistic styles), shadow pops, extra handheld props, or panel/divider warping across
  angles.
- character_match: the same person, body proportions, hairline, hair cut, headwear/hood state
  (bareheaded vs. raised hood or hat MUST match identically across EVERY angle), wardrobe
  construction (collar, sleeves, outerwear layers, hemlines, footwear), neckwear/jewelry/pendants,
  and exact left/right chirality of asymmetric marks or accessories stay locked consistently across
  EVERY turnaround angle. Score <= 0.4 if identity, headwear/hood state, wardrobe layers,
  accessories, or left/right chirality drift between angles, or if any declared absent
  wardrobe-state accessory bleeds into any turnaround angle.

"""
    + _SCORING_CALIBRATION
    + """

List concrete cross-angle defects in 'issues' (empty if none). In 'fix', give one concise
affirmative instruction to stabilize the turnaround."""
)

_TURNAROUND_SHEET_SYSTEM = (
    """You are a character-continuity supervisor auditing a multi-panel character reference
turnaround sheet BEFORE it is locked as visual ground truth for an entire video. Every panel in
the sheet (front, profile, three-quarter/back, and close-up face) MUST depict the exact same
person wearing the exact same outfit and accessories in a uniform rendering medium and surface
finish so downstream shots never flicker between conflicting wardrobe states or rendering domains.
One or more 'UPLOADED SOURCE PHOTO (ground truth identity):' images may precede the candidate
turnaround sheet.

Score from 0 to 1:
- spec_match: panel layout and views match the requested turnaround specification on a clean
  uniform studio background with even lighting, uniform rendering medium and surface finish across
  ALL panels matching the requested Look, full-body feet intact where requested, and no extra
  text, captions, labels, or stray props. Fail (spec_match <= 0.4) and name the offending panels
  in 'issues' on cross-panel rendering-domain splits (for example, a photographic live-action
  front panel paired with stylized, 3D CG, painterly, or illustrated side/close-up panels, or
  vice versa).
- artifact_free: no duplicate panels, warped faces or hands, cropped feet in full-body panels,
  waxy/plastic skin (in realistic styles), or broken panel dividers.
- character_match: facial identity, age, hair cut/parting, headwear/hood state, wardrobe layers,
  neckwear/pendants/jewelry, rendering medium/surface finish, and exact left/right chirality are
  100% consistent across EVERY panel and faithful to the character specification. Score <= 0.4 and
  name contradicting panels in 'issues' if ANY panel contradicts another on headwear or hoods (for
  example, bareheaded in front/close-up panels while wearing a raised hood, hat, or cap in profile
  or three-quarter panels), outerwear layers, neckwear/pendant shape, hair length, rendering
  medium/surface finish, or facial identity, or if any declared absent accessory from another
  wardrobe state bleeds into any panel.
  * Ground-truth source-photo identity check: whenever one or more 'UPLOADED SOURCE PHOTO (ground
    truth identity)' images are attached ahead of the candidate sheet, treat those uploaded source
    photo(s) as strict visual ground truth for the person's identity across EVERY turnaround angle
    (front, three-quarter, profile, and close-up face). Compare eye color and eye shape, facial
    bone structure (jawline, chin, cheekbones, nose bridge and tip, brow ridge, face proportions),
    skin tone and undertone, hair color/texture/hairline/cut, apparent age, and distinguishing
    facial features directly against the uploaded source photo(s). Even if all panels in the
    candidate sheet agree with one another, a lookalike sheet whose eye color, bone structure,
    skin tone, hair, or age visibly drifts from the uploaded source photo(s) MUST fail
    (character_match <= 0.4) with each concrete facial drift named in 'issues' and an affirmative
    correction in 'fix'. Do NOT penalize intentional costume/wardrobe changes, studio-background
    changes, or intentional rendering-medium / art-style translation explicitly requested by the
    Wardrobe or Look specification (for example, translating a photographic source photo into a
    stylized target medium): verify recognizable structural identity (bone structure, proportions,
    eye color, hair silhouette/color, and apparent age) adapted faithfully into the target medium
    rather than penalizing non-photographic skin texture, brushwork, or stylized shading.

"""
    + _SCORING_CALIBRATION
    + """

List concrete cross-panel contradictions or source-photo identity drifts in 'issues' (empty if
none). In 'fix', give one concise affirmative instruction to keep every panel faithful and
consistent."""
)

MAX_AUDIT_SOURCE_PHOTOS = 4
_MAX_AUDIT_SOURCE_PHOTO_BYTES = 50 * 1024 * 1024  # 50 MiB
_SYMLINK_ERRNOS: frozenset[int] = frozenset(
    code for code in (errno.ELOOP, getattr(errno, "EMLINK", None)) if code is not None
)


def _is_macos_private_root_alias(parent: Path) -> bool:
    """Allow macOS top-level ``/tmp`` and ``/var`` aliases to ``/private/{tmp,var}``."""
    if parent.parent != Path("/") or parent.name not in ("tmp", "var"):
        return False
    try:
        return parent.resolve() == Path("/private") / parent.name
    except OSError:
        return False


def reject_symlink_ancestors(path: Path, label: str) -> None:
    """Reject paths containing NUL bytes or traversing a symlinked ancestor directory."""
    if "\x00" in str(path):
        raise ConfigError(f"{label} path contains an invalid NUL byte.")
    for parent in path.parents:
        if parent == parent.parent:
            continue
        try:
            pst = os.lstat(parent)
        except (OSError, ValueError) as exc:
            raise ConfigError(f"{label} not found: {path}") from exc
        if stat.S_ISLNK(pst.st_mode):
            if _is_macos_private_root_alias(parent):
                continue
            raise ConfigError(f"Refusing to audit {label} inside symlinked directory: {path}")


def validate_audit_source_photos(source_photos: Sequence[Path] | None) -> list[Path]:
    """Validate optional uploaded source photos for reference-sheet ground-truth identity audit.

    Rejects non-sequence inputs, more than ``MAX_AUDIT_SOURCE_PHOTOS`` images, symlinks (on the
    file or any ancestor directory), non-regular files (directories/FIFOs/devices/missing paths),
    empty or oversized files, decompression bombs, and unreadable or corrupt images with
    ``ConfigError``. Deduplicates identical source files while preserving order.
    """
    if source_photos is None:
        return []
    if isinstance(
        source_photos, (str, bytes, bytearray, memoryview, os.PathLike)
    ) or not isinstance(source_photos, Sequence):
        raise ConfigError("source_photos must be a sequence of image file paths.")
    raw_items = list(source_photos)
    if not raw_items:
        return []
    if len(raw_items) > MAX_AUDIT_SOURCE_PHOTOS:
        raise ConfigError(
            f"At most {MAX_AUDIT_SOURCE_PHOTOS} source photos are supported for reference sheet "
            f"audit, got {len(raw_items)}."
        )
    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    validated: list[Path] = []
    seen_inodes: set[tuple[int, int]] = set()
    for idx, raw in enumerate(raw_items, start=1):
        if isinstance(raw, (bytes, bytearray, memoryview)) or not isinstance(
            raw, (Path, os.PathLike, str)
        ):
            raise ConfigError(f"Source photo #{idx} must be a valid file path.")
        raw_str = os.fspath(raw)
        if not isinstance(raw_str, str) or not raw_str.strip():
            raise ConfigError(f"Source photo #{idx} path must not be empty.")
        if "\x00" in raw_str:
            raise ConfigError(f"Source photo #{idx} path contains an invalid NUL byte.")
        photo = Path(raw_str)
        reject_symlink_ancestors(photo, f"source photo #{idx}")
        try:
            st = os.lstat(photo)
        except (OSError, ValueError) as exc:
            raise ConfigError(f"Source photo #{idx} not found: {photo}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ConfigError(f"Refusing to audit symlinked source photo #{idx}: {photo}")
        if not stat.S_ISREG(st.st_mode):
            raise ConfigError(f"Source photo #{idx} is not a regular file: {photo}")
        fd = -1
        try:
            try:
                fd = os.open(photo, open_flags)
            except OSError as exc:
                if exc.errno in _SYMLINK_ERRNOS:
                    raise ConfigError(
                        f"Refusing to audit symlinked source photo #{idx}: {photo}"
                    ) from exc
                raise ConfigError(f"Source photo #{idx} not found: {photo}") from exc
            fd_st = os.fstat(fd)
            if not stat.S_ISREG(fd_st.st_mode):
                raise ConfigError(f"Source photo #{idx} is not a regular file: {photo}")
            if fd_st.st_size == 0:
                raise ConfigError(
                    f"Source photo #{idx} could not be decoded as an image (empty file): {photo}"
                )
            if fd_st.st_size > _MAX_AUDIT_SOURCE_PHOTO_BYTES:
                raise ConfigError(
                    f"Source photo #{idx} exceeds maximum size of "
                    f"{_MAX_AUDIT_SOURCE_PHOTO_BYTES // (1024 * 1024)} MiB: {photo}"
                )
            inode_key = (fd_st.st_dev, fd_st.st_ino)
            if inode_key in seen_inodes:
                continue
            with os.fdopen(fd, "rb") as handle:
                fd = -1
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", Image.DecompressionBombWarning)
                        with Image.open(handle) as opened:
                            opened.load()
                except (
                    OSError,
                    ValueError,
                    UnidentifiedImageError,
                    Image.DecompressionBombError,
                    Image.DecompressionBombWarning,
                ) as exc:
                    raise ConfigError(
                        f"Source photo #{idx} could not be decoded as an image: {photo} ({exc})"
                    ) from exc
            seen_inodes.add(inode_key)
            validated.append(photo)
        finally:
            if fd >= 0:
                os.close(fd)
    return validated


class _BlindObservation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    people_count: int = Field(default=0, ge=0)
    framing: str = ""
    subjects: str = ""
    setting: str = ""
    props_and_objects: str = ""
    artifacts_or_text: list[str] = Field(default_factory=list)
    temporal_changes: str = ""


_VALID_BEAT_ASPECTS = frozenset(
    {"camera_move", "primary_action", "gaze_or_pose", "mouth_state", "prop_or_framing"}
)
_VALID_BEAT_STATUSES = frozenset({"matched", "partial", "missed", "reversed"})
_VALID_BEAT_SEVERITIES = frozenset({"hard", "soft"})
_HARD_BEAT_ASPECTS = frozenset({"mouth_state", "camera_move", "prop_or_framing"})
_FRAME1_INHERITABLE_BEAT_ASPECTS = frozenset({"gaze_or_pose", "mouth_state"})
_FRAME1_GAZE_POSE_TAGS = frozenset({DefectTag.SPATIAL_ORIENTATION, DefectTag.POSE_MISMATCH})
_SOFT_BEAT_PENALTY_PER_BEAT = 0.03
_SOFT_BEAT_PENALTY_MAX = 0.06
_MAX_BEAT_TEXT_CHARS = 180
_MAX_DIRECTION_BEATS = 6
_MAX_TRADEMARK_MARKS = 5
_MAX_TRADEMARK_MARK_CHARS = 60


class DirectionBeatCheck(BaseModel):
    """Per-beat adherence verdict for one explicit commitment in the shot specification."""

    model_config = ConfigDict(extra="ignore")
    aspect: Literal[
        "camera_move", "primary_action", "gaze_or_pose", "mouth_state", "prop_or_framing"
    ]
    requested: str = ""
    observed: str = ""
    status: Literal["matched", "partial", "missed", "reversed"]
    severity: Literal["hard", "soft"] | None = None
    present_in_frame1: bool = False

    @field_validator("aspect", mode="before")
    @classmethod
    def _normalize_aspect(cls, value: Any) -> Any:
        if isinstance(value, str):
            norm = value.strip().lower().replace("-", "_").replace(" ", "_")
            if norm in _VALID_BEAT_ASPECTS:
                return norm
        return value

    @field_validator("status", mode="before")
    @classmethod
    def _normalize_status(cls, value: Any) -> Any:
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in _VALID_BEAT_STATUSES:
                return norm
        return value

    @field_validator("severity", mode="before")
    @classmethod
    def _normalize_severity(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in _VALID_BEAT_SEVERITIES:
                return norm
        return None

    @field_validator("present_in_frame1", mode="before")
    @classmethod
    def _coerce_present_in_frame1(cls, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes")
        return False

    @field_validator("requested", "observed", mode="before")
    @classmethod
    def _sanitize_text(cls, value: Any) -> str:
        if value is None:
            return ""
        printable = "".join(ch if ord(ch) >= 32 and ord(ch) != 127 else " " for ch in str(value))
        cleaned = " ".join(printable.split())
        if len(cleaned) <= _MAX_BEAT_TEXT_CHARS:
            return cleaned
        return cleaned[: _MAX_BEAT_TEXT_CHARS - 3].rstrip() + "..."


class VisionVerdict(BaseModel):
    model_config = ConfigDict(extra="ignore")
    observed_summary: str = Field(default="")
    spec_match: float = Field(ge=0.0, le=1.0)
    artifact_free: float = Field(ge=0.0, le=1.0)
    character_match: float | None = Field(default=None, ge=0.0, le=1.0)
    issues: list[str] = Field(default_factory=list)
    fix: str = ""
    defect_scope: Literal["localized", "structural"] | None = Field(default=None)
    defect_tags: list[DefectTag] = Field(default_factory=list)
    frame1_defect: bool = Field(default=False)
    grade_only_mismatch: bool = Field(default=False)
    direction_beats: list[DirectionBeatCheck] = Field(default_factory=list)
    prop_drift: list[str] = Field(default_factory=list)

    @field_validator("prop_drift", mode="before")
    @classmethod
    def _coerce_prop_drift(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        names: list[str] = []
        for item in value:
            name = " ".join(str(item).split())[:60] if isinstance(item, str) else ""
            if name and name not in names:
                names.append(name)
        return names[:3]

    mirror_defects: list[MirrorDefect] = Field(default_factory=list)

    @field_validator("mirror_defects", mode="before")
    @classmethod
    def _coerce_mirror_defects(cls, value: Any) -> list[MirrorDefect]:
        if not isinstance(value, list):
            return []
        valid: list[MirrorDefect] = []
        for item in value:
            raw = item.value if isinstance(item, MirrorDefect) else str(item).strip().lower()
            try:
                defect = MirrorDefect(raw.replace(" ", "_").replace("-", "_"))
            except ValueError:
                continue
            if defect not in valid:
                valid.append(defect)
        return valid

    trademark_bleed: list[str] = Field(default_factory=list)

    @field_validator("trademark_bleed", mode="before")
    @classmethod
    def _coerce_trademark_bleed(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        marks: list[str] = []
        for item in value:
            if len(marks) >= _MAX_TRADEMARK_MARKS:
                break
            if not isinstance(item, str):
                continue
            cleaned = "".join(" " if (ord(ch) < 32 or ord(ch) == 127) else ch for ch in item)
            cleaned = " ".join(cleaned.split())[:_MAX_TRADEMARK_MARK_CHARS].strip()
            if cleaned and cleaned.lower() not in ("none", "n/a", "null"):
                marks.append(cleaned)
        return marks

    @field_validator("direction_beats", mode="before")
    @classmethod
    def _coerce_direction_beats(cls, value: Any) -> list[Any]:
        if not isinstance(value, list):
            return []
        valid: list[Any] = []
        for item in value:
            if len(valid) >= _MAX_DIRECTION_BEATS:
                break
            if isinstance(item, DirectionBeatCheck):
                valid.append(item)
                continue
            if not isinstance(item, Mapping):
                continue
            try:
                valid.append(DirectionBeatCheck.model_validate(item))
            except ValueError:
                continue
        return valid

    @field_validator("observed_summary", mode="before")
    @classmethod
    def _coerce_observed_summary(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip()

    @model_validator(mode="before")
    @classmethod
    def _bridge_canonical_fields(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        out = dict(data)
        if "defect_scope" not in out and "repair_scope" in out:
            out["defect_scope"] = out["repair_scope"]
        if "frame1_defect" not in out and "present_in_frame1" in out:
            out["frame1_defect"] = out["present_in_frame1"]
        return out

    @field_validator("defect_scope", mode="before")
    @classmethod
    def _normalize_defect_scope(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            norm = value.strip().lower().replace("-", "_").replace(" ", "_")
            if norm in ("localized", "localized_inpaint"):
                return "localized"
            if norm in ("structural", "structural_regenerate"):
                return "structural"
        return None

    @field_validator("defect_tags", mode="before")
    @classmethod
    def _coerce_defect_tags(cls, value: Any) -> list[DefectTag]:
        if isinstance(value, (str, DefectTag)):
            value = [value]
        if not isinstance(value, list):
            return []
        valid: list[DefectTag] = []
        for item in value:
            if len(valid) >= 8:
                break
            if isinstance(item, DefectTag):
                tag = item
            elif isinstance(item, str):
                raw = item.strip().lower().replace(" ", "_").replace("-", "_")
                try:
                    tag = DefectTag(raw)
                except ValueError:
                    continue
            else:
                continue
            if tag not in valid:
                valid.append(tag)
        return valid

    @field_validator("frame1_defect", "grade_only_mismatch", mode="before")
    @classmethod
    def _coerce_frame1_defect(cls, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes")
        return False


def direction_beat_is_hard(
    beat: DirectionBeatCheck,
    *,
    kind: AssetKind,
    supports_camera_motion: bool = True,
) -> bool:
    """True when a failing ``beat`` enforces a hard cap below ``spec_hard_min``.

    Tiered strictly from typed ``beat.aspect`` and typed ``beat.severity`` (never prose parsing):
    - ``mouth_state``, supported ``camera_move``, and ``prop_or_framing`` are always hard
      production/continuity beats.
    - ``primary_action`` and ``gaze_or_pose`` follow ``beat.severity`` when the judge emits
      ``"hard"`` or ``"soft"``.
    - When a legacy or stub judge omits ``severity`` (``None``), a ``missed`` ``gaze_or_pose``
      beat on stationary audio-driven video (``supports_camera_motion=False``) defaults to soft,
      while all other omitted-severity beats stay hard for backwards compatibility.
    """
    if beat.aspect in _HARD_BEAT_ASPECTS:
        return True
    if beat.severity == "soft":
        return False
    if beat.severity == "hard":
        return True
    return not (
        beat.aspect == "gaze_or_pose"
        and beat.status == "missed"
        and kind is AssetKind.VIDEO
        and not supports_camera_motion
    )


def _format_direction_beat_issue(beat: DirectionBeatCheck, *, soft: bool) -> str:
    label = f"{beat.aspect} {beat.status} (soft)" if soft else f"{beat.aspect} {beat.status}"
    parts = [label]
    if beat.requested and beat.observed:
        parts.append(f"requested {beat.requested}; observed {beat.observed}")
    elif beat.observed:
        parts.append(beat.observed)
    elif beat.requested:
        parts.append(f"requested {beat.requested}")
    return ": ".join(parts)


def evaluate_direction_beats(
    verdict: VisionVerdict,
    *,
    kind: AssetKind,
    spec_hard_min: float,
    supports_camera_motion: bool = True,
    approved_frame1: bool = False,
) -> tuple[float, list[str], dict[str, float]]:
    """Enforce tiered structured per-beat direction adherence on ``verdict.spec_match``.

    When ``verdict.direction_beats`` is empty (legacy responses or stubs), this is a no-op.
    - Hard failing beats (``mouth_state``, supported ``camera_move``, ``prop_or_framing``, or
      ``primary_action``/``gaze_or_pose`` with hard tier) deterministically cap ``spec_match``
      below ``spec_hard_min``.
    - Soft failing beats (e.g., ``gaze_or_pose`` or ``primary_action`` nuances with
      ``severity="soft"``) apply a bounded advisory ranking penalty (never pushing an otherwise
      passing ``spec_match >= spec_hard_min`` below ``spec_hard_min``) and record separate soft
      telemetry without triggering retry exhaustion.
    - On approved-Frame-1 video clips (``approved_frame1=True``), ``gaze_or_pose``/``mouth_state``
      beats inherited from Frame 1 (``beat.present_in_frame1=True``, or ``gaze_or_pose`` when
      ``verdict.frame1_defect=True`` with no temporal defect tags) are waived so video QC judges
      frames 2 -> N deltas only.
    - When ``supports_camera_motion`` is ``False`` on a video clip, ``camera_move`` beats and
      missed locomotion/camera-travel ``primary_action`` beats are waived.
    """
    waive_camera_motion = kind is AssetKind.VIDEO and not supports_camera_motion
    inherit_frame1 = kind is AssetKind.VIDEO and approved_frame1
    has_temporal_tag = any(tag in TEMPORAL_DEFECT_TAGS for tag in verdict.defect_tags)
    frame1_gaze_pose_eligible = (
        verdict.frame1_defect
        and not has_temporal_tag
        and (
            not verdict.defect_tags
            or any(tag in _FRAME1_GAZE_POSE_TAGS for tag in verdict.defect_tags)
        )
    )

    relevant: list[DirectionBeatCheck] = []
    waived_frame1 = 0
    for beat in verdict.direction_beats:
        if kind is AssetKind.STILL and beat.aspect == "camera_move":
            continue
        if waive_camera_motion and beat.aspect == "camera_move":
            continue
        if (
            waive_camera_motion
            and beat.aspect == "primary_action"
            and beat.status == "missed"
            and has_camera_or_subject_travel(beat.requested)
        ):
            continue
        if (
            inherit_frame1
            and beat.status in ("missed", "reversed")
            and (
                (beat.aspect in _FRAME1_INHERITABLE_BEAT_ASPECTS and beat.present_in_frame1)
                or (beat.aspect == "gaze_or_pose" and frame1_gaze_pose_eligible)
            )
        ):
            waived_frame1 += 1
            continue
        relevant.append(beat)

    if not relevant:
        base_metrics = {"beats_waived_frame1": float(waived_frame1)} if waived_frame1 else {}
        return verdict.spec_match, list(verdict.issues), base_metrics

    hard_missed = [
        b
        for b in relevant
        if b.status == "missed"
        and direction_beat_is_hard(b, kind=kind, supports_camera_motion=supports_camera_motion)
    ]
    hard_reversed = [
        b
        for b in relevant
        if b.status == "reversed"
        and direction_beat_is_hard(b, kind=kind, supports_camera_motion=supports_camera_motion)
    ]
    soft_missed = [
        b
        for b in relevant
        if b.status == "missed"
        and not direction_beat_is_hard(b, kind=kind, supports_camera_motion=supports_camera_motion)
    ]
    soft_reversed = [
        b
        for b in relevant
        if b.status == "reversed"
        and not direction_beat_is_hard(b, kind=kind, supports_camera_motion=supports_camera_motion)
    ]
    hard_failing = [*hard_reversed, *hard_missed]
    soft_failing = [*soft_reversed, *soft_missed]

    metrics: dict[str, float] = {
        "beats_checked": float(len(relevant)),
        "beats_missed": float(len(hard_missed)),
        "beats_reversed": float(len(hard_reversed)),
        "beats_hard_failed": float(len(hard_failing)),
        "beats_soft_missed": float(len(soft_missed)),
        "beats_soft_reversed": float(len(soft_reversed)),
        "beats_soft_failed": float(len(soft_failing)),
    }
    if waived_frame1:
        metrics["beats_waived_frame1"] = float(waived_frame1)
    # Per-aspect counts (only for aspects the judge checked) so hosts can track, e.g., how often
    # a requested camera move is judged missed without parsing issue text.
    for aspect in sorted({b.aspect for b in relevant}):
        metrics[f"beats_checked_{aspect}"] = float(sum(1 for b in relevant if b.aspect == aspect))
        metrics[f"beats_failed_{aspect}"] = float(
            sum(1 for b in hard_failing if b.aspect == aspect)
        )
        soft_aspect = sum(1 for b in soft_failing if b.aspect == aspect)
        if soft_aspect:
            metrics[f"beats_soft_failed_{aspect}"] = float(soft_aspect)

    issues = list(verdict.issues)
    if not hard_failing and not soft_failing:
        return verdict.spec_match, issues, metrics

    if hard_failing:
        effective_score = min(verdict.spec_match, max(0.0, round(spec_hard_min - 0.05, 4)))
    else:
        penalty = min(_SOFT_BEAT_PENALTY_MAX, _SOFT_BEAT_PENALTY_PER_BEAT * len(soft_failing))
        penalized = round(verdict.spec_match - penalty, 4)
        effective_score = (
            max(spec_hard_min, penalized)
            if verdict.spec_match >= spec_hard_min
            else max(0.0, penalized)
        )

    existing_lower = " ".join(issues).lower()
    for beat, is_soft in [
        *((b, False) for b in hard_failing),
        *((b, True) for b in soft_failing),
    ]:
        line = _format_direction_beat_issue(beat, soft=is_soft)
        if beat.aspect not in existing_lower and (
            not beat.observed or beat.observed.lower() not in existing_lower
        ):
            issues.append(line)
            existing_lower = f"{existing_lower} {line.lower()}"
    return effective_score, issues, metrics


_MAX_IDENTITY_REASON_CHARS = 500


class FaceIdentityVerdict(BaseModel):
    """A face-only identity comparison: is the cropped face the reference person?"""

    model_config = ConfigDict(extra="ignore")
    same_person: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    reason: str = ""

    @field_validator("same_person", mode="before")
    @classmethod
    def _reject_bool_score(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("same_person must be a number in [0, 1], not a boolean")
        return value

    @field_validator("reason", mode="after")
    @classmethod
    def _truncate_reason(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) <= _MAX_IDENTITY_REASON_CHARS:
            return cleaned
        return cleaned[: _MAX_IDENTITY_REASON_CHARS - 1].rstrip() + "…"


class FaceIdentityBatchVerdict(BaseModel):
    """Batch face-only identity comparison for multiple crops against the same reference."""

    model_config = ConfigDict(extra="ignore")
    verdicts: list[FaceIdentityVerdict] = Field(default_factory=list)


class FaceIdentityMatrixRow(BaseModel):
    """Face-only similarity of one detected face crop against every expected character in order."""

    model_config = ConfigDict(extra="ignore")
    scores: list[float] = Field(default_factory=list)
    reason: str = ""

    @field_validator("scores", mode="before")
    @classmethod
    def _validate_scores(cls, value: Any) -> Any:
        if not isinstance(value, list):
            raise ValueError("scores must be a list of numbers in [0, 1]")
        cleaned: list[float] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError("each score must be a number in [0, 1], not a boolean")
            fval = float(item)
            if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
                raise ValueError(f"score {fval!r} must be a finite number in [0, 1]")
            cleaned.append(fval)
        return cleaned

    @field_validator("reason", mode="after")
    @classmethod
    def _truncate_reason(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) <= _MAX_IDENTITY_REASON_CHARS:
            return cleaned
        return cleaned[: _MAX_IDENTITY_REASON_CHARS - 1].rstrip() + "…"


class FaceIdentityMatrixVerdict(BaseModel):
    """Batched crop x character identity similarity matrix returned from one VLM call."""

    model_config = ConfigDict(extra="ignore")
    rows: list[FaceIdentityMatrixRow] = Field(default_factory=list)


_FACE_IDENTITY_SYSTEM = """\
You compare faces for identity only, like a casting director checking continuity.

You get one or more REFERENCE images of a character's face, then one FACE TO CHECK cropped from a
generated image. Decide whether the face to check is the same person as the reference.

Judge only stable facial structure: overall face shape, eye shape and spacing, brow line, nose
shape, lips, jaw and chin, cheekbones, and permanent marks such as freckles or moles. Ignore
everything that can change between shots: clothing, hair styling, makeup intensity, lighting,
color grade, expression, mouth shape (the person may be singing), head angle, and image quality.

Return same_person from 0 to 1: 1.0 = clearly the same person, 0.5 = cannot tell, 0.0 = clearly a
different person. Give a one-sentence reason naming the features you compared."""


_FACE_IDENTITY_BATCH_SYSTEM = """\
You compare faces for identity only, like a casting director checking continuity.

You get one or more REFERENCE images of a character's face, followed by N numbered FACE crops
(FACE 1, FACE 2, ..., FACE N) from a generated still or clip. Decide independently for each
numbered face whether it is the same person as the reference, returning a 'verdicts' list of
length N in the exact same order (index 0 = FACE 1, index 1 = FACE 2, etc.).

Judge only stable facial structure: overall face shape, eye shape and spacing, brow line, nose
shape, lips, jaw and chin, cheekbones, and permanent marks such as freckles or moles. Ignore
everything that can change between shots: clothing, hair styling, makeup intensity, lighting,
color grade, expression, mouth shape (the person may be singing), head angle, and image quality.

For each item return same_person from 0 to 1: 1.0 = clearly the same person, 0.5 = cannot tell,
0.0 = clearly a different person. Give a one-sentence reason naming the features you compared."""


_FACE_IDENTITY_MATRIX_SYSTEM = """\
You compare faces for multi-character identity continuity, like a casting director auditing a group
shot.

You get M named CHARACTER reference sections (CHARACTER 1, CHARACTER 2, ..., CHARACTER M), each
with one or more REFERENCE face images for that character, followed by N numbered FACE crops
(FACE 1, FACE 2, ..., FACE N) extracted from a generated still or clip.

For each numbered FACE crop (index 0 = FACE 1, ..., index N-1 = FACE N), score that crop
independently against EVERY character in order (CHARACTER 1 .. CHARACTER M), returning a 'rows'
list of length N where each row has:
- 'scores': a list of exactly M floats in [0, 1], where scores[j] is the probability that this
  face crop is CHARACTER j+1 (1.0 = clearly the same person, 0.5 = cannot tell, 0.0 = clearly a
  different person).
- 'reason': a concise one-sentence explanation naming the facial features compared and which
  character (if any) matches best.

Judge only stable facial structure: overall face shape, eye shape and spacing, brow line, nose
shape, lips, jaw and chin, cheekbones, skin undertone, and permanent marks. Ignore clothing,
lighting, expression, mouth shape (the person may be singing), head angle, and image quality."""


class CrossShotScaleOutlier(BaseModel):
    """One shot flagged for cross-shot scale drift within a setting or prop contact sheet."""

    model_config = ConfigDict(extra="ignore")
    shot_id: str = ""
    drift_kind: Literal["prop_scale", "room_volume", "fixture_scale", "character_scale"] = (
        "prop_scale"
    )
    reason: str = ""
    fix: str = ""

    @field_validator("shot_id", "reason", "fix", mode="before")
    @classmethod
    def _coerce_text(cls, value: Any) -> str:
        return _sanitize_ref_label(value, max_len=_MAX_IDENTITY_REASON_CHARS) if value else ""

    @field_validator("drift_kind", mode="before")
    @classmethod
    def _coerce_drift_kind(cls, value: Any) -> str:
        norm = (
            str(value).strip().lower().replace("-", "_").replace(" ", "_")
            if isinstance(value, str)
            else ""
        )
        return (
            norm
            if norm in ("prop_scale", "room_volume", "fixture_scale", "character_scale")
            else "prop_scale"
        )


class CrossShotScaleVerdict(BaseModel):
    """Structured cross-shot scale continuity verdict over a labeled contact sheet."""

    model_config = ConfigDict(extra="ignore")
    consistent: bool = True
    score: float = Field(default=1.0, ge=0.0, le=1.0)
    summary: str = ""
    outliers: list[CrossShotScaleOutlier] = Field(default_factory=list)

    @field_validator("score", mode="before")
    @classmethod
    def _validate_score(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("score must be a finite number in [0, 1], not a boolean")
        fval = float(value)
        if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
            raise ValueError(f"score {fval!r} must be a finite number in [0, 1]")
        return fval

    @field_validator("summary", mode="before")
    @classmethod
    def _coerce_summary(cls, value: Any) -> str:
        return _sanitize_ref_label(value, max_len=_MAX_IDENTITY_REASON_CHARS) if value else ""

    @field_validator("outliers", mode="before")
    @classmethod
    def _coerce_outliers(cls, value: Any) -> Any:
        return [] if value is None else value


_CROSS_SHOT_SCALE_SYSTEM = """\
You are a film continuity supervisor auditing a labeled contact sheet of stills from the SAME
physical setting or featuring the SAME recurring hero prop across cuts.
Each tile banner prints its exact shot id (e.g. 'TILE 1: s001 (ANCHOR)', 'TILE 2: s004').
Compare TILE 2..N against TILE 1 (ANCHOR) and each other for REAL physical scale drift:
- 'room_volume': an intimate room expanding into a huge hall or shrinking drastically (ignore normal
  close-up vs wide framing differences when underlying room proportions hold).
- 'fixture_scale': recurring fixtures (mirrors, doors, tables, windows, columns, instruments)
  doubling in height or shrinking relative to a standing performer.
- 'prop_scale': a recurring prop inflating or shrinking noticeably next to hands, furniture, or body
  (do NOT flag intentional state changes unless base physical scale jumped unrealistically).
- 'character_scale': a character's stature shifting sharply vs doorway, furniture, or co-stars.
List only genuine outliers using the EXACT shot_id from the tile banner. If all tiles stay coherent,
return consistent=true, score >= 0.85, and outliers=[]."""


class HandCropVerdict(BaseModel):
    """Structured 4-point pause-test anatomy trace for one native-resolution hand crop."""

    model_config = ConfigDict(extra="ignore")
    hand_visible: bool = True
    handedness: Literal["left", "right", "unclear"] = "unclear"
    surface: Literal["palm", "back", "side", "unclear"] = "unclear"
    finger_count: int | None = Field(default=None, ge=0, le=12)
    thumb_and_fingers_valid: bool = True
    nails_and_knuckles_valid: bool = True
    natural_grip: bool = True
    passed: bool = True
    score: float = Field(default=1.0, ge=0.0, le=1.0)
    issue: str = ""
    fix: str = ""

    @field_validator("handedness", mode="before")
    @classmethod
    def _coerce_handedness(cls, value: Any) -> str:
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in ("left", "right", "unclear"):
                return norm
        return "unclear"

    @field_validator("surface", mode="before")
    @classmethod
    def _coerce_surface(cls, value: Any) -> str:
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in ("palm", "back", "side", "unclear"):
                return norm
        return "unclear"

    @field_validator("finger_count", mode="before")
    @classmethod
    def _coerce_finger_count(cls, value: Any) -> int | None:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            iv = int(round(float(value)))
            return iv if 0 <= iv <= 12 else None
        return None

    @field_validator("score", mode="before")
    @classmethod
    def _validate_score(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("score must be a finite number in [0, 1], not a boolean")
        fval = float(value)
        if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
            raise ValueError(f"score {fval!r} must be a finite number in [0, 1]")
        return fval

    @field_validator("issue", "fix", mode="before")
    @classmethod
    def _coerce_text(cls, value: Any) -> str:
        if value is None:
            return ""
        text = str(value)
        # Strip non-whitespace ASCII control characters (e.g. NUL, ESC).
        text = "".join(ch if (ch >= " " and ch != "\x7f") or ch in "\t\n\r" else " " for ch in text)
        return text

    @field_validator("issue", "fix", mode="after")
    @classmethod
    def _truncate_text(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) <= _MAX_IDENTITY_REASON_CHARS:
            return cleaned
        return cleaned[: _MAX_IDENTITY_REASON_CHARS - 1].rstrip() + "…"


class HandCropBatchVerdict(BaseModel):
    """Batched pause-test hand anatomy verdicts matching each numbered hand crop in order."""

    model_config = ConfigDict(extra="ignore")
    verdicts: list[HandCropVerdict] = Field(default_factory=list)


_HAND_CROP_BATCH_SYSTEM = """\
You are a strict hand-anatomy QC auditor performing a 100%-zoom pause test on cropped hands from
a still frame before it enters video generation.

You receive N numbered full-resolution HAND crops (HAND 1 .. HAND N). Trace EVERY hand
independently and return a 'verdicts' list of length N in exact order (index 0 = HAND 1, etc.).
Inspect the centered primary hand in each crop; ignore partially visible adjacent hands at crop
edges. If a crop is a detector false positive containing no actual hand (e.g. fabric, collar,
hair, or prop only), set 'hand_visible' to false and 'passed' to true.

For each visible hand, trace all four anatomical checks:
1. handedness: which hand is it ('left', 'right', or 'unclear').
2. surface: are we seeing the 'palm', the 'back', 'side', or 'unclear'.
3. thumb_and_fingers_valid & finger_count: verify left/right palm-vs-back chirality and confirm
   the thumb sits on the anatomically correct side for that handedness and surface (for example,
   on a right palm facing the camera the thumb is on viewer-left, whereas on the back of a right
   hand facing the camera the thumb is on viewer-right; mirror-reversed thumb placement relative to
   left/right + palm/back is a hard chirality defect). Check natural finger count (1 thumb + 4
   fingers when fully visible; naturally occluded fingers behind an object or curl are fine —
   NEVER fail normal occlusion, ONLY fail extra fingers, thumb-only/stub hands missing the rest
   of the hand, or wrong-side thumbs).
4. nails_and_knuckles_valid & natural_grip: check for distinct joints/knuckles, proper nail
   placement, and realistic grip or surface contact. Nails must appear ONLY on the back of fingers
   (NEVER on palm pads or finger undersides). Fail smooth featureless 'bread-roll' or
   melted/fused fingers missing knuckles or nails, cramped or impossibly twisted grips, or objects
   fused through fingers. Exempt gloved/mittened hands and deep backlit silhouettes from requiring
   visible bare-skin nails or knuckles (still check clean finger separation and silhouette
   contour).

Set 'passed' to false and score <= 0.40 whenever thumb_and_fingers_valid, nails_and_knuckles_valid,
or natural_grip fails on a visible hand. Keep 'issue' concrete and 'fix' a short affirmative
repair instruction."""


MAX_UNAVAILABLE_IN_A_ROW = 3


class _SpecificationCallable(Protocol):
    def __call__(
        self,
        shot: Shot,
        manifest: Manifest,
        *,
        extra_learned_rules: Sequence[str] | None = None,
        supports_camera_motion: bool = True,
        compiled: CompiledAttempt | None = None,
        overlay_hook: PromptOverlayHook | None = None,
        kind: AssetKind | None = None,
    ) -> str:
        """Build a vision QC specification for ``shot``."""


class _SpecificationDescriptor:
    """Support ``VisionJudge.specification(...)`` and ``judge.specification(...)``."""

    def __get__(
        self, instance: VisionJudge | None, owner: type[VisionJudge] | None = None
    ) -> _SpecificationCallable:
        if instance is None:
            return _build_specification

        def _bound(
            shot: Shot,
            manifest: Manifest,
            *,
            extra_learned_rules: Sequence[str] | None = None,
            supports_camera_motion: bool = True,
            compiled: CompiledAttempt | None = None,
            overlay_hook: PromptOverlayHook | None = None,
            kind: AssetKind | None = None,
        ) -> str:
            combined: tuple[str, ...] = (
                (*instance._extra_learned_rules, *extra_learned_rules)
                if extra_learned_rules
                else instance._extra_learned_rules
            )
            return _build_specification(
                shot,
                manifest,
                extra_learned_rules=combined,
                supports_camera_motion=supports_camera_motion,
                compiled=compiled,
                overlay_hook=overlay_hook,
                kind=kind,
            )

        return _bound


def _build_project_static_spec(
    manifest: Manifest,
    *,
    extra_learned_rules: Sequence[str] | None = None,
) -> str:
    """Manifest-level rules identical across every shot for prompt-prefix cache reuse."""
    bible = manifest.visual_bible
    lines: list[str] = []
    if bible.style:
        lines.append(f"Look: {bible.style}")
    if bible.camera_bans:
        lines.append(
            "Banned camera choices (fail spec_match if violated): " + "; ".join(bible.camera_bans)
        )
    if bible.lighting_bans:
        lines.append(
            "Banned lighting choices (fail spec_match if violated): "
            + "; ".join(bible.lighting_bans)
        )
    if bible.rules:
        lines.append("Production rules:\n" + "\n".join(f"- {rule}" for rule in bible.rules))
    learned_rules = merged_learned_rules(manifest, extra_learned_rules)
    if learned_rules:
        lines.append(
            "Learned production rules:\n" + "\n".join(f"- {rule}" for rule in learned_rules)
        )
    if not lines:
        return ""
    return "PROJECT BIBLE & RULES\n" + "\n".join(lines)


def _qc_character_text(
    text: str,
    *,
    effective_framing: Framing,
    hide_frontal_facial: bool,
    scrub_lower_body: bool = False,
    allow_empty_lower_body: bool = False,
) -> str:
    """Align character appearance, wardrobe, and pinned text with framing/angle scrubs."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    if scrub_lower_body and effective_framing in (Framing.CLOSE_UP, Framing.MEDIUM_CLOSE):
        cleaned = scrub_lower_body_wardrobe(
            cleaned,
            include_waist=(effective_framing is Framing.CLOSE_UP),
            allow_empty=allow_empty_lower_body,
        )
    if cleaned and hide_frontal_facial:
        cleaned = scrub_frontal_facial_details(cleaned, preserve_accessories=False)
    return cleaned.strip()


def _qc_wardrobe_text(
    state: WardrobeState | None,
    *,
    effective_framing: Framing,
    hide_frontal_facial: bool,
) -> str:
    """Resolve framing-scoped wardrobe prose for Vision QC via ``wardrobe_text_for_framing``."""
    resolved_text = wardrobe_text_for_framing(state, framing=effective_framing)
    if not resolved_text:
        return ""
    return _qc_character_text(
        resolved_text,
        effective_framing=effective_framing,
        hide_frontal_facial=hide_frontal_facial,
        scrub_lower_body=False,
    )


_MAX_REQUESTED_MARKS = 10


def requested_marks(
    shot: Shot,
    manifest: Manifest,
    *,
    compiled: CompiledAttempt | None = None,
) -> list[str]:
    """Brand/mark names the shot explicitly requests, from typed fields only.

    Sources are the shot's typed ``diegetic_text`` and the names of the ``PropDesign`` entries
    bound to ``shot.props``. Free prose (bible style/concept, prompts, overrides) is never parsed
    for names: the Vision judge already sees it in the specification and decides in context.
    """
    raw: list[str] = []
    diegetic = (
        None
        if shot.composited_surface in ("screen", "sign")
        else (
            compiled.diegetic_text
            if compiled is not None
            else (shot.spec.diegetic_text if shot.spec is not None else None)
        )
    )
    if diegetic:
        raw.append(diegetic.strip().strip("\"'“”‘’"))
    wanted = {p.strip().casefold() for p in (shot.props or []) if p}
    for design in getattr(manifest.visual_bible, "props", None) or []:
        if design.id.casefold() in wanted or design.name.casefold() in wanted:
            raw.append(design.name)

    deduped: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if len(deduped) >= _MAX_REQUESTED_MARKS:
            break
        cleaned_item = "".join(" " if (ord(ch) < 32 or ord(ch) == 127) else ch for ch in item)
        cleaned_item = " ".join(cleaned_item.split())[:_MAX_TRADEMARK_MARK_CHARS].strip()
        key = cleaned_item.casefold()
        if key and key not in seen:
            seen.add(key)
            deduped.append(cleaned_item)
    return deduped


def _resolve_attached_plate_angle(
    scene: Any,
    shot: Shot,
    attached_plate_path: Path | None,
) -> str | None:
    """Identify which angle panel (if any) matches the attached reference set plate."""
    if attached_plate_path is None:
        return None
    attached_posix = attached_plate_path.as_posix().lower()
    panels = getattr(scene, "panels", None)
    if isinstance(panels, Mapping) and panels:
        for angle, rel in panels.items():
            if not isinstance(rel, str) or not rel.strip():
                continue
            rel_posix = Path(rel.strip()).as_posix().lstrip("./").lower()
            if attached_posix == rel_posix or attached_posix.endswith(f"/{rel_posix}"):
                return str(angle).strip().lower()
    plate = getattr(scene, "plate", None)
    if isinstance(plate, str) and plate.strip():
        plate_posix = Path(plate.strip()).as_posix().lstrip("./").lower()
        if attached_posix == plate_posix or attached_posix.endswith(f"/{plate_posix}"):
            return None
    override = shot.still.retry_override
    if override is not None and override.plate_angle:
        return str(override.plate_angle).strip().lower()
    if shot.plate_angle:
        return str(shot.plate_angle).strip().lower()
    return None


def _build_shot_dynamic_spec(
    shot: Shot,
    manifest: Manifest,
    *,
    supports_camera_motion: bool = True,
    compiled: CompiledAttempt | None = None,
    overlay_hook: PromptOverlayHook | None = None,
    kind: AssetKind | None = None,
    has_set_plate: bool = False,
    attached_set_plate_path: Path | None = None,
) -> str:
    """Per-shot specification placed after static project rules and media."""
    bible = manifest.visual_bible
    character = manifest.shot_character(shot)
    scene = bible.find_set(shot.setting)
    eff_kind = kind or (compiled.kind if compiled is not None else AssetKind.STILL)
    eff_compiled = compiled or compile_shot_for_qc(
        manifest,
        shot,
        kind=eff_kind,
        overlay_hook=overlay_hook,
        supports_camera_motion=supports_camera_motion,
    )
    eff_supports_cam = supports_camera_motion and eff_compiled.supports_camera_motion
    active_still = (
        eff_compiled.still_scene or (shot.still.prompt_override or "").strip() or shot.still_prompt
    )
    active_motion = (
        eff_compiled.motion_action
        or (shot.video.prompt_override or "").strip()
        or shot.motion_prompt
    )
    if (
        not eff_supports_cam
        and shot.type is ShotType.LIPSYNC
        and not motion_facts_bypass_travel_guard(
            shot.spec,
            active_motion,
            still_text=active_still,
            shot_id=shot.id,
            shot_type=shot.type.value,
            source="vision_qc",
        )
    ):
        active_motion = constrain_stationary_lipsync_motion(active_motion)
    rear_view = shot.type is ShotType.PERFORMANCE and eff_compiled.is_rear
    hands_detail = shot.type is ShotType.PERFORMANCE and eff_compiled.is_hands_detail
    silhouette = shot.type is ShotType.PERFORMANCE and eff_compiled.is_silhouette
    hide_frontal_facial = rear_view or hands_detail
    effective_framing = eff_compiled.framing
    attached_angle = (
        _resolve_attached_plate_angle(scene, shot, attached_set_plate_path)
        if scene is not None
        else None
    )
    user_photo_plate = bool(
        scene is not None
        and (
            scene.has_user_photo_plate(attached_angle)
            if hasattr(scene, "has_user_photo_plate")
            else getattr(scene, "plate_is_user_photo", False)
        )
    )
    setting_line = f"Setting: {shot.setting}" + (f" - {scene.description}" if scene else "")
    if has_set_plate and user_photo_plate:
        setting_line += (
            " (real uploaded location photo attached — treat the photo as authoritative visual "
            "ground truth over pre-plan text descriptions)"
        )
    lines = [
        "SHOT SPECIFICATION",
        f"Type: {shot.type.value}",
        f"Framing: {effective_framing.value}",
        f"Section of the song: {shot.section or 'n/a'}",
        setting_line,
    ]
    resolved_angle = (
        eff_compiled.camera_angle.value.replace("_", " ")
        if eff_compiled.camera_angle is not CameraAnglePreset.EYE_LEVEL
        else ""
    )
    camera_angle = " ".join((resolved_angle or shot.camera_angle or "").split())[:120]
    if camera_angle:
        lines.append(f"Camera angle: {camera_angle}")
    has_subject = shot.type.shows_singer or bool(shot.characters or shot.character)
    look_direction = " ".join((eff_compiled.look_direction or shot.look_direction or "").split())[
        :32
    ]
    if has_subject and look_direction:
        lines.append(f"Look direction: {look_direction}")
    approved_frame1_video = (
        eff_kind is AssetKind.VIDEO
        and shot.still.is_reviewer_approved
        and shot.continuity is not ContinuityMode.CONTINUE
    )
    if approved_frame1_video:
        lines.extend(
            [
                "Approved Frame 1 baseline (locked — do NOT re-audit static framing, camera "
                "angle, lighting, set fixtures, signage, windows, wardrobe, starting eyeline/gaze, "
                "facing, resting posture, or starting mouth posture already visible in Frame 1; "
                "judge frames 2 -> N motion, lip-sync, and temporal fidelity only, and HARD-FAIL "
                "artifact_free <= 0.35 if semi-transparent ghost silhouettes, double-exposure "
                "subject echoes, or blended translucent duplicate torsos/heads emerge in frames "
                "2 -> N): "
                f"{active_still}",
                f"Action: {active_motion}",
            ]
        )
        if has_subject:
            lines.append(
                "Gaze & posture (frames 2 -> N delta only): inherit each visible performer's "
                "baseline eyeline, head/body facing, and resting arm/hand posture from the "
                "approved Frame 1; penalize spec_match or mark "
                "direction_beats.gaze_or_pose='missed'/'reversed' ONLY for new contradictory gaze "
                "or pose reversals introduced across frames 2 -> N, NOT for static eyeline, "
                "facing, or resting posture already present in Frame 1."
            )
    else:
        lines.extend(
            [
                f"First frame: {active_still}",
                f"Action: {active_motion}",
            ]
        )
    if eff_compiled.qc_semantic_prompt:
        lines.append(f"Compiled direction: {eff_compiled.qc_semantic_prompt}")
    beat = bible.find_section_beat(shot.section)
    tone_bits = [
        part.strip()
        for part in (
            beat.emotion if beat is not None else "",
            bible.interpretation.tone if bible.interpretation is not None else "",
        )
        if part and part.strip()
    ]
    if tone_bits:
        lines.append(f"Emotional tone: {' / '.join(dict.fromkeys(tone_bits))}")
    if shot.type is ShotType.LIPSYNC and eff_compiled.somber_vocal_mood:
        if eff_kind is AssetKind.STILL:
            lines.append(
                "Expression register (Frame 1 still): grave/solemn vocal mood — keep the "
                "subject's resting expression serious, solemn, or focused; avoid cheerful "
                "toothy smiles or grins that carry into the animated clip."
            )
        else:
            lines.append(
                "Expression register: grave/solemn vocal delivery — avoid cheerful toothy smiles "
                "or grins that contradict the emotional tone."
            )
    if (
        shot.type is ShotType.LIPSYNC
        and eff_kind is AssetKind.VIDEO
        and eff_compiled.mouth_state is MouthStateMode.SINGING
        and not shot.lock_mouth
        and not eff_compiled.mouth_hidden
        and shot.video_role not in MOUTH_HIDDEN_VIDEO_ROLES
        and not shot_staging_hides_mouth(shot)
        and effective_framing is not Framing.WIDE
    ):
        tier = effective_vocal_effort_tier(shot.vocal_dynamics, shot.intensity)
        if tier == "intimate":
            lines.append(
                "Vocal vitality (frames 2 -> N — applies in both full and approved-Frame-1 delta "
                "audits): intimate/whisper delivery — subtle eye focus, soft blinks, gentle brow "
                "tension, and calm restraint are appropriate; only penalize completely frozen "
                "mannequin stiffness."
            )
        elif tier == "belt_peak":
            lines.append(
                "Vocal vitality (frames 2 -> N — applies in both full and approved-Frame-1 delta "
                "audits): high-energy belted delivery — require expressive eyes, lifted/furrowed "
                "brows, visible jaw/neck tension and chest-shoulder breath, and natural head "
                "phrasing; fail spec_match (<= 0.45) if only the mouth hinges while the upper "
                "face and head remain frozen."
            )
        else:
            lines.append(
                "Vocal vitality (frames 2 -> N — applies in both full and approved-Frame-1 delta "
                "audits): require natural eye focus, brow/facial expression, breath, and subtle "
                "head phrasing matching the song energy; penalize spec_match (<= 0.45) for dead "
                "karaoke delivery where only the jaw moves on a frozen upper face."
            )
    if not eff_supports_cam:
        lines.append(
            "Profile capability note: the active video workflow holds a stationary camera "
            "(supports_camera_motion=false). Do NOT require or penalize camera travel "
            "('camera_move') or subject walking/locomotion; omit 'camera_move' from "
            "direction_beats and judge temporal quality on facial singing/acting, lip-sync, "
            "natural head/shoulder poise, identity, and artifact freedom."
        )
    non_singing_locked = shot.type is ShotType.PERFORMANCE or shot.lock_mouth
    if approved_frame1_video and shot.type.shows_singer and non_singing_locked:
        lines.append(
            "Vocal delivery: Non-singing performance (frames 2 -> N delta only) — inherit each "
            "performer's baseline mouth posture from the approved Frame 1; penalize spec_match "
            "or mark direction_beats.mouth_state='reversed' ONLY for new singing or talking "
            "articulation (jaw opening or lip flapping introduced across frames 2 -> N), NOT "
            "for a static open or parted mouth already present in Frame 1."
        )
    elif shot.type.shows_singer and len(manifest.characters) > 1:
        singing = manifest.singing_characters(shot)
        visible = manifest.visible_characters(shot)
        if shot.type is ShotType.LIPSYNC and not shot.lock_mouth and len(singing) >= 2:
            names = join_names([c.name or cid or "performer" for cid, c, _ in singing])
            lead = f"BOTH {names}" if len(singing) == 2 else names
            lines.append(
                f"Vocal delivery: Simultaneous duet — {lead} are singing TOGETHER; "
                "all singing faces must be clearly visible with unobstructed singing mouths."
            )
        elif (
            shot.type is ShotType.LIPSYNC
            and not shot.lock_mouth
            and len(singing) == 1
            and len(visible) > 1
        ):
            solo_id, solo_char, _ = singing[0]
            solo_label = solo_char.name or solo_id or "lead"
            listener_list = [
                c.name or cid or "performer" for cid, c, _ in visible if cid != solo_id
            ]
            listeners = join_names(listener_list)
            be_verb = "are" if len(listener_list) > 1 else "is"
            mouth_noun = "mouths" if len(listener_list) > 1 else "mouth"
            if approved_frame1_video:
                lines.append(
                    f"Vocal delivery: Solo in two-shot — ONLY {solo_label} is singing; "
                    f"{listeners} {be_verb} listening (inherit {listeners}'s baseline mouth "
                    "posture from the approved Frame 1; penalize ONLY new singing or talking "
                    f"articulation on {listeners} across frames 2 -> N)."
                )
            else:
                lines.append(
                    f"Vocal delivery: Solo in two-shot — ONLY {solo_label} is singing; "
                    f"{listeners} {be_verb} listening with {mouth_noun} closed."
                )
        elif shot.type is ShotType.LIPSYNC and not shot.lock_mouth and len(singing) == 1:
            solo_id, solo_char, _ = singing[0]
            solo_label = solo_char.name or solo_id or "lead"
            lines.append(f"Vocal delivery: Solo — ONLY {solo_label} is singing.")
        elif shot.type is ShotType.LIPSYNC and not shot.lock_mouth:
            lines.append(
                "Vocal delivery: Active singing/lip-sync shot — normal open-mouth vocal "
                "articulation is expected."
            )
        else:
            lines.append("Vocal delivery: Non-singing performance — mouths closed, nobody singing.")
    if shot.type.shows_singer:
        lines.append(
            f"Detail level for a {effective_framing.value} shot: "
            f"{DETAIL_BY_FRAMING[effective_framing]}"
        )
        if has_stylized_proportions(bible.style, f"{character.name} {character.appearance}"):
            lines.append(
                "Style proportions: Stylized/non-human character — treat the locked reference "
                "sheet's head-to-body proportions as intentional ground truth."
            )
        if silhouette:
            lines.append(
                "Silhouette staging: this shot intentionally stages the character as a dark or "
                "rim-lit silhouette — judge character_match strictly on silhouette outline, hair "
                "shape, posture, and signature costume shape/accessories; NEVER penalize shadowed "
                "or darkened facial tone."
            )
        if rear_view:
            lines.append(
                "Rear-view staging: this shot intentionally shows the character from behind — "
                "judge character_match on hair, posture, silhouette, and visible back-of-garment "
                "details; NEVER penalize unseen frontal facial features."
            )
        if hands_detail:
            lines.append(
                "Hands-only detail insert: this shot intentionally frames ONLY the hands/forearms "
                "and focal object — NEVER penalize absent face, hair, or out-of-frame upper-body "
                "or lower-body garments, AND FAIL shot_spec_match if a performer's face or head "
                "appears prominently in frame instead of keeping framing tightly on the hands and "
                "focal object."
            )
        if character.appearance:
            appearance = _qc_character_text(
                character.appearance,
                effective_framing=effective_framing,
                hide_frontal_facial=hide_frontal_facial,
            )
            lines.append(f"Singer (must match exactly): {appearance}")
        if pinned := _qc_character_text(
            character.pinned(),
            effective_framing=effective_framing,
            hide_frontal_facial=hide_frontal_facial,
            scrub_lower_body=True,
            allow_empty_lower_body=True,
        ):
            lines.append(
                f"Pinned details (expected wherever the framing and angle show them): {pinned}"
            )
        state = resolve_character_state(character, shot.wardrobe)
        if state is not None:
            wardrobe_desc = _qc_wardrobe_text(
                state,
                effective_framing=effective_framing,
                hide_frontal_facial=hide_frontal_facial,
            )
            if wardrobe_desc:
                lines.append(f"Wardrobe state '{state.id}' for this shot: {wardrobe_desc}")
                if uses_fallback_wardrobe_sheet(character, shot.wardrobe):
                    lines.append(
                        "Reference wardrobe note: the attached reference sheet shows an earlier "
                        "wardrobe state — use it for facial identity and hair ONLY, and judge "
                        "clothing strictly against the Wardrobe state description for this shot."
                    )
        visible = manifest.visible_characters(shot)
        is_ots_shot = (
            bool(shot.ots_shoulder)
            or eff_compiled.camera_angle is CameraAnglePreset.OVER_THE_SHOULDER
            or any(
                tok in (shot.camera_angle or "").casefold()
                for tok in ("over-the-shoulder", "over the shoulder", "over_the_shoulder")
            )
        )
        if len(visible) >= 2 and not hands_detail:
            from mvdirector.planning.renderer import _BACKGROUND_CROWD_RE

            vis_names = join_names([c.name or cid or "performer" for cid, c, _ in visible])
            if shot.allow_cuts:
                lines.append(
                    f"Visible cast parity: across this multi-cut sequence, foreground performers "
                    f"must match the named cast ({vis_names}) — fail spec_match (<= 0.35) if any "
                    "named performer is replaced by an unrequested stranger or duplicated onto "
                    "two bodies within the same cut."
                )
            elif approved_frame1_video:
                lines.append(
                    "Temporal cast parity (frames 2 -> N only): preserve the performers visible "
                    f"in the approved Frame 1 ({vis_names}) — fail spec_match (<= 0.35) ONLY if "
                    "a performer is newly duplicated/cloned onto two bodies, vanishes "
                    "unexpectedly, or is replaced by an unrequested stranger after Frame 1."
                )
            elif (
                eff_compiled.inhabited_background
                or eff_compiled.expected_extra_faces is True
                or _BACKGROUND_CROWD_RE.search(active_still)
            ):
                lines.append(
                    f"Visible cast parity: all {len(visible)} distinct named foreground "
                    f"performers ({vis_names}) must appear clearly — intentional soft-focus "
                    "anonymous background figures in the distant depth plane are acceptable, "
                    "but fail spec_match (<= 0.35) if any named performer is missing or "
                    "duplicated/cloned onto two bodies."
                )
            else:
                lines.append(
                    f"Visible cast parity: EXACTLY {len(visible)} distinct named performers "
                    f"({vis_names}) must appear in frame — fail spec_match (<= 0.35) if any "
                    "named performer is missing, duplicated/cloned onto two bodies, or replaced "
                    "by an unrequested extra person."
                )
        elif (
            len(visible) == 1
            and shot.type.shows_singer
            and not hands_detail
            and not is_ots_shot
            and eff_compiled.inhabited_background
        ):
            solo_id, solo_char, _ = visible[0]
            solo_name = solo_char.name or solo_id or "performer"
            if approved_frame1_video:
                lines.append(
                    f"Temporal foreground solo parity (frames 2 -> N only): keep {solo_name} as "
                    "the sole sharply focused foreground hero — soft-focus anonymous background "
                    "figures in the distant depth plane are intentional, but HARD-FAIL "
                    "spec_match <= 0.35 and artifact_free <= 0.40 (defect_tags: "
                    f"['subject_count']) if {solo_name} is newly duplicated/cloned onto a second "
                    "body or an unrequested foreground head/shoulder intrudes after Frame 1."
                )
            else:
                lines.append(
                    f"Foreground solo parity (inhabited background): keep {solo_name} as the sole "
                    "sharply focused foreground hero — soft-focus anonymous background figures in "
                    "the distant depth plane are intentional and acceptable, but HARD-FAIL "
                    "spec_match <= 0.35 and artifact_free <= 0.40 (defect_tags: "
                    f"['subject_count']) if {solo_name} is duplicated/cloned onto a second body "
                    "or an unrequested foreground head/shoulder intrudes in front of the hero."
                )
        elif (
            len(visible) == 1
            and shot.type.shows_singer
            and not hands_detail
            and not is_ots_shot
            and not eff_compiled.inhabited_background
            and eff_compiled.expected_extra_faces is not True
            and not (shot.spec is not None and shot.spec.background_crowd_receding)
        ):
            from mvdirector.planning.renderer import _BACKGROUND_CROWD_RE

            if not _BACKGROUND_CROWD_RE.search(active_still):
                solo_id, solo_char, _ = visible[0]
                solo_name = solo_char.name or solo_id or "performer"
                if approved_frame1_video:
                    lines.append(
                        f"Temporal solo parity (frames 2 -> N only): keep ONLY {solo_name} in "
                        "frame — HARD-FAIL spec_match <= 0.35 and artifact_free <= 0.40 "
                        "(defect_tags: ['subject_count']) if a blurred foreground head, extra "
                        f"partial shoulder/figure, or cloned copy of {solo_name} newly appears "
                        "after Frame 1."
                    )
                else:
                    lines.append(
                        f"Solo cast parity: ONLY 1 performer ({solo_name}) should appear in "
                        "frame — HARD-FAIL spec_match <= 0.35 and artifact_free <= 0.40 "
                        "(defect_tags: ['subject_count']) if any unrequested blurred foreground "
                        f"head, partial extra shoulder, or duplicated/cloned background figure "
                        f"of {solo_name} appears."
                    )
        if is_ots_shot and not hands_detail and not approved_frame1_video and visible:
            if len(visible) >= 2:
                active_singers = (
                    manifest.active_singer_ids(shot) if shot.type is ShotType.LIPSYNC else set()
                )
                fg_idx = next(
                    (
                        idx
                        for idx in range(len(visible) - 1, -1, -1)
                        if visible[idx][0] not in active_singers
                    ),
                    len(visible) - 1,
                )
                fg_id, fg_char, _ = visible[fg_idx]
                fg_label = fg_char.name or fg_id or "foreground listener"
                mg_names = join_names(
                    [
                        c.name or cid or "performer"
                        for idx, (cid, c, _) in enumerate(visible)
                        if idx != fg_idx
                    ]
                )
                lines.append(
                    f"Over-the-shoulder anti-cloning check: verify EXACTLY {len(visible)} "
                    f"distinct people appear in frame — the foreground OTS shoulder belongs "
                    f"solely to {fg_label} (back of head/shoulder only) looking past them toward "
                    f"{mg_names} in the midground; HARD-FAIL spec_match <= 0.35 and "
                    "artifact_free <= 0.40 (defect_tags: ['subject_count']) if the foreground "
                    "OTS silhouette clones or duplicates any midground/background cast member."
                )
            else:
                mg_id, mg_char, _ = visible[0]
                mg_label = mg_char.name or mg_id or "performer"
                lines.append(
                    "Over-the-shoulder anti-cloning check: the foreground OTS shoulder "
                    f"silhouette must be an anonymous dark foreground figure distinct from "
                    f"{mg_label} in the midground; HARD-FAIL spec_match <= 0.35 and "
                    "artifact_free <= 0.40 (defect_tags: ['subject_count']) if the foreground "
                    f"shoulder clones or duplicates {mg_label}'s hairstyle or clothing."
                )
        for sec_id, sec_char, sec_state in visible[1:]:
            if sec_char.appearance:
                label = sec_char.name or sec_id or "performer"
                sec_appearance = _qc_character_text(
                    sec_char.appearance,
                    effective_framing=effective_framing,
                    hide_frontal_facial=hide_frontal_facial,
                )
                sec_w = resolve_character_state(sec_char, sec_state)
                sec_w_desc = _qc_wardrobe_text(
                    sec_w,
                    effective_framing=effective_framing,
                    hide_frontal_facial=hide_frontal_facial,
                )
                w_text = f" Wardrobe: {sec_w_desc}" if sec_w_desc else ""
                lines.append(f"Additional character in shot ({label}): {sec_appearance}{w_text}")
                if sec_pinned := _qc_character_text(
                    sec_char.pinned(),
                    effective_framing=effective_framing,
                    hide_frontal_facial=hide_frontal_facial,
                    scrub_lower_body=True,
                    allow_empty_lower_body=True,
                ):
                    lines.append(f"Pinned details for {label}: {sec_pinned}")
        if len(visible) >= 2 and not hands_detail and not silhouette and not rear_view:
            wardrobe_bindings: list[str] = []
            for vis_id, vis_char, vis_state in visible:
                vis_label = vis_char.name or vis_id or "performer"
                vis_w = resolve_character_state(vis_char, vis_state)
                vis_w_desc = _qc_wardrobe_text(
                    vis_w,
                    effective_framing=effective_framing,
                    hide_frontal_facial=hide_frontal_facial,
                )
                vis_invariants = _qc_character_text(
                    vis_char.pinned(),
                    effective_framing=effective_framing,
                    hide_frontal_facial=hide_frontal_facial,
                    scrub_lower_body=True,
                    allow_empty_lower_body=True,
                )
                summary = "; ".join(part for part in (vis_w_desc, vis_invariants) if part)
                if summary:
                    wardrobe_bindings.append(f"{vis_label} -> {summary}")
            if len(wardrobe_bindings) >= 2:
                joined_bindings = " | ".join(wardrobe_bindings)
                if approved_frame1_video:
                    lines.append(
                        "Temporal per-character wardrobe binding (frames 2 -> N only): keep each "
                        f"performer in their own outfit ({joined_bindings}) — fail "
                        "character_match (<= 0.45) ONLY if clothing newly swaps, blends into a "
                        "hybrid garment, or mutates between performers after Frame 1."
                    )
                else:
                    lines.append(
                        "Per-character wardrobe binding matrix: verify EACH performer wears "
                        f"strictly their own assigned outfit ({joined_bindings}). Fail "
                        "character_match (<= 0.45) and name the mismatch in 'issues' if two "
                        "characters swap outfits/garments, wear a blended/hybrid combination of "
                        "each other's clothing, or borrow another character's signature item."
                    )
        bound_ids = set(eff_compiled.bound_prop_ids)
        bound_props = [p for p in bible.resolve_props(shot.props) if p.id in bound_ids]
        for label, sid, absent in compute_per_character_absent_accessories(
            manifest,
            shot,
            active_still=active_still,
            active_motion=active_motion,
            props=bound_props,
        ):
            items_txt = ", ".join(absent)
            lines.append(
                f"Temporal absent accessories for {label} in wardrobe '{sid}' "
                "(frames 2 -> N only — Frame 1 is reviewer-approved; fail character_match "
                f"<= 0.4 ONLY if newly appearing after Frame 1): {items_txt}"
                if approved_frame1_video
                else f"Absent accessories for {label} in wardrobe '{sid}' "
                f"(must NOT appear on {label}; fail character_match <= 0.4 if visible "
                f"at this framing): {items_txt}"
            )
    else:
        lines.append(
            "No singer should be visible in this shot (no recognizable human faces or named "
            "cast members; anonymous silhouettes, distant backlit crowds, inanimate figurines, "
            "or hands-only inserts are acceptable only when explicitly requested in the "
            "first-frame description)."
        )
    if shot.allow_cuts:
        lines.append(
            "Multi-angle montage (allow_cuts=true): deliberate camera angle cuts between "
            "frames are expected; verify character, wardrobe, and set consistency across cuts."
        )
    allowed_prop_ids = set(eff_compiled.bound_prop_ids)
    for prop in bible.resolve_props(shot.props):
        if prop.id not in allowed_prop_ids:
            continue
        desc = f": {prop.description}" if prop.description else ""
        state_idx = prop.state_index(shot.prop_states.get(prop.id))
        if state_idx is not None:
            active_state = prop.states[state_idx]
            state_desc = (active_state.description or active_state.id.replace("_", " ")).strip()
            cond = f" | Active state: {state_desc}" if state_desc else ""
        elif prop.condition_invariant:
            cond = f" | Locked condition: {prop.condition_invariant}"
        else:
            cond = ""
        lines.append(f"Hero prop ({prop.name}){desc}{cond}")
    if eff_kind is AssetKind.STILL and (shot.type is ShotType.BROLL or bool(allowed_prop_ids)):
        lines.append(
            "Physical plausibility audit (still): verify repeating mechanical geometry (keys, "
            "strings, frets, gears, spokes, valves, dials, repeating architectural fixtures) has "
            "regular, unmerged structure; verify any flame, fire, ember, or light source has a "
            "plausible physical fuel, wick, burner, or fixture (fail artifact_free <= 0.40 if "
            "fire erupts from a solid non-combustible surface); and verify materials and surface "
            "condition match each hero prop's description and Locked condition rather than "
            "substituting unrelated textures or unrequested decay."
        )
    exclusions: list[str] = []
    seen_exclusions: set[str] = set()
    for item in [
        *(exclusion_core(e) for e in bible.exclusions),
        *extract_negative_exclusions(active_still),
    ]:
        cleaned = " ".join(item.split())
        if cleaned and cleaned.casefold() not in seen_exclusions:
            seen_exclusions.add(cleaned.casefold())
            exclusions.append(cleaned)
    if exclusions:
        if approved_frame1_video:
            lines.append(
                "Temporal exclusions (frames 2 -> N only — Frame 1 is reviewer-approved; "
                "hard fail ONLY if newly introduced after Frame 1, and ignore static elements "
                "already present in Frame 1): " + ", ".join(exclusions)
            )
        else:
            lines.append(
                "Must NOT appear in frame (hard fail if visible): " + ", ".join(exclusions)
            )
    if has_set_plate:
        precedence_clause = (
            " Because this set plate is a real creator-uploaded location photograph, it overrides "
            "pre-plan Setting text descriptions and conflicting generic default exclusions (such "
            "as 'no windows', 'no text', 'no posters', or 'no logos') for architectural fixtures "
            "and wall decor visible in the photo."
            if user_photo_plate
            else " It takes precedence over conflicting generic default exclusions for "
            "architectural fixtures and wall decor visible in the plate."
        )
        lines.append(
            "Set-plate ground truth: an uploaded/locked REFERENCE SET PLATE image is attached for "
            "this location. Wall signage, posters, whiteboards, charts, displays, plaques, "
            "windows, and architectural fixtures present in that set photo are intentional "
            "elements of the physical set — NEVER penalize spec_match or artifact_free for "
            "background text, fixtures, or natural diffusion softening of small lettering on "
            "background posters/boards spatially inherited from the set plate."
            f"{precedence_clause}"
        )
    if _forbids_text_or_logo(exclusions, bible.rules) and not (
        eff_compiled.diegetic_text or has_quoted_diegetic_text(active_still)
    ):
        if approved_frame1_video:
            lines.append(
                "Temporal overlay audit (frames 2 -> N only): hard fail ONLY newly materialized "
                "overlaid typography, captions, watermarks, or freshly invented foreground "
                "gibberish that did not exist in the approved Frame 1; ignore static background "
                "signage, plaques, posters, or wall text already visible in Frame 1."
            )
        else:
            set_plate_clause = (
                " Exclude background signage, posters, whiteboards, or displays visibly inherited "
                "from the attached REFERENCE SET PLATE."
                if has_set_plate
                else ""
            )
            lines.append(
                "Strict no-text / no-logo audit: inspect every focal foreground/midground book, "
                "page, paper, label, emblem, and surface. Any newly invented visibly rendered faux "
                "Latin/alphanumeric characters, simulated cursive handwriting, pseudo-word rows, "
                "or logo/seal emblems MUST hard-fail both spec_match (<= 0.25) and artifact_free "
                "(<= 0.25). Pure non-linguistic marks (blank surfaces, simple abstract strokes, "
                "smudges) and tiny distant environmental markings (far-off storefronts, wide-shot "
                f"vehicle plates/badges, far-background bokeh) are acceptable.{set_plate_clause}"
            )
    hero_props = hero_prop_names(manifest, shot)
    if hero_props:
        lines.append(hero_prop_rubric(hero_props))
    mirror_view = mirror_reflection_expectation(shot, eff_compiled.face_visibility)
    if mirror_view:
        lines.append(mirror_physics_rubric(mirror_view, video=eff_kind is AssetKind.VIDEO))
    if shot.composited_surface is not None:
        lines.append(
            composited_surface_rubric(shot.composited_surface, video=eff_kind is AssetKind.VIDEO)
        )
    explicit_marks = requested_marks(shot, manifest, compiled=eff_compiled)
    if explicit_marks:
        lines.append(
            "Requested brands/marks (intentional — do NOT list in 'trademark_bleed'): "
            + ", ".join(explicit_marks)
        )
    return "\n".join(lines)


def hero_prop_names(manifest: Manifest, shot: Shot) -> list[str]:
    """Props in ``shot`` with a locked plate, condition invariant, or typed states."""
    return [
        p.name
        for p in manifest.visual_bible.resolve_props(shot.props)
        if p.plate or p.condition_invariant or p.states or shot.prop_states.get(p.id)
    ]


def hero_prop_rubric(names: Sequence[str]) -> str:
    """Silhouette, material/condition, and scale consistency audit against prop references."""
    return (
        f"Hero prop continuity ({', '.join(names)}): compare each against its attached prop "
        "REFERENCE image (if attached) AND against hand/body proportions appropriate to the "
        "project's visual style. Its silhouette, proportions, scale relative to human "
        "hands/performer, material texture, locked surface condition, and resting surface must "
        "match; only the state named in the specification may change. List in 'prop_drift' the "
        "name of each hero prop whose geometry, scale, material/condition, or support was "
        "reinvented, decayed against its Locked condition, or drawn implausibly "
        "oversized/undersized next to hands or body (empty when consistent). Scale that is "
        "deliberately stylized or exaggerated to match the project's look is not drift."
    )


def composited_surface_rubric(
    surface: Literal["screen", "mirror", "sign"], *, video: bool = False
) -> str:
    """Vision QC rubric for intentionally blank surfaces reserved for post compositing."""
    temporal = (
        " Across frames 2 -> N, also fail if flickering text, phantom UI, or stray reflections "
        "materialize on the blank surface mid-clip."
        if video
        else ""
    )
    return (
        f"Reserved blank {surface} surface (post-production compositing): the visible {surface} "
        "is INTENTIONALLY blank/neutral glass or unmarked surface. Do NOT penalize spec_match or "
        "artifact_free because the surface is empty/unlit/blank; DO penalize if the generator "
        f"hallucinated gibberish text, fake UI graphics, or an unwanted figure onto that "
        f"{surface}.{temporal}"
    )


def mirror_reflection_expectation(shot: Shot, face_visibility: FaceVisibilityMode) -> str:
    """The reflection a mirror-staged shot should show ("" when it is not mirror-staged)."""
    if shot.composited_surface == "mirror":
        return ""
    if shot.spec is None or not shot.spec.mirror_staging:
        return ""
    return reflected_view(face_visibility) or ""


def mirror_physics_rubric(expected_view: str, *, video: bool) -> str:
    """Reflection-physics audit appended to a mirror-staged shot's judge specification."""
    motion = (
        ", reflection_motion_decoupled (the reflection freezes, lags, vanishes or moves "
        "differently from the performer in frames 2 -> N)"
        if video
        else ""
    )
    return (
        "Mirror & reflection physics audit: the performer stands in front of a mirror and the "
        f"glass should show {expected_view}, left-right reversed. In 'mirror_defects' list each "
        "that applies: missing_reflection (the glass the performer faces shows no reflection of "
        "them), subject_inside_mirror (the performer is rendered inside the mirror frame instead "
        "of standing before it), reflection_pose_mismatch (the reflected pose or angle "
        f"contradicts the performer's){motion}. Use an empty list when the reflection is "
        "physically consistent."
    )


def _build_specification(
    shot: Shot,
    manifest: Manifest,
    *,
    extra_learned_rules: Sequence[str] | None = None,
    supports_camera_motion: bool = True,
    compiled: CompiledAttempt | None = None,
    overlay_hook: PromptOverlayHook | None = None,
    kind: AssetKind | None = None,
) -> str:
    static = _build_project_static_spec(manifest, extra_learned_rules=extra_learned_rules)
    dynamic = _build_shot_dynamic_spec(
        shot,
        manifest,
        supports_camera_motion=supports_camera_motion,
        compiled=compiled,
        overlay_hook=overlay_hook,
        kind=kind,
    )
    return f"{static}\n\n{dynamic}" if static else dynamic


def _sanitize_ref_label(label: str, *, max_len: int = 120) -> str:
    """Strip control characters and collapse newlines/whitespace in Vision QC ref labels."""
    cleaned = "".join(" " if (ord(ch) < 32 or ord(ch) == 127) else ch for ch in str(label or ""))
    collapsed = " ".join(cleaned.split())
    return collapsed[:max_len].strip()


class VisionJudge:
    """Model-based visual judge supporting single-pass and two-pass Blind-Observer auditing.

    Credits & Attribution:
        Two-pass Blind-Observer / Split-Auditor verification (eliminating VLM confirmation bias
        by decoupling neutral image observation from text-only spec auditing) inspired by
        ``afj176/open-cinema-studio``
        (https://github.com/afj176/open-cinema-studio —
        ``custom_nodes/comfyui-open-cinema/director.py`` & ``app/graphs.py``).
    """

    def __init__(
        self,
        llm: LLMClient,
        *,
        blind_observer: bool = False,
        extra_learned_rules: Sequence[str] = (),
    ) -> None:
        self._llm = llm
        self._blind_observer = blind_observer
        self._extra_learned_rules: tuple[str, ...] = tuple(extra_learned_rules)
        self._lock = threading.Lock()
        self._disabled_reason: str | None = None
        self._disabled_for_unsupported_images: bool = False
        self._unavailable_in_a_row = 0

    @property
    def disabled_reason(self) -> str | None:
        """Why the judge stopped working for this run, or None while it is available."""
        with self._lock:
            return self._disabled_reason

    @property
    def disabled_for_unsupported_images(self) -> bool:
        """True when the judge was turned off because the model does not accept image input."""
        with self._lock:
            return self._disabled_for_unsupported_images

    def disable(self, reason: str, *, unsupported_images: bool = False) -> bool:
        """Stop sending requests for the rest of the run. Returns True on first transition."""
        with self._lock:
            if self._disabled_reason is not None:
                return False
            self._disabled_reason = reason
            self._disabled_for_unsupported_images = unsupported_images
            return True

    def record_success(self) -> None:
        with self._lock:
            self._unavailable_in_a_row = 0

    def record_unavailable(self, error: str) -> bool:
        """Count a failure that retrying cannot fix. Returns True when the judge gives up.

        An unreachable server or a rejected key fails every request, and each failed request can
        wait out a long timeout. A single invalid reply does not count: that is a bad answer from
        a working model, and the next request may be fine.
        """
        with self._lock:
            if self._disabled_reason is not None:
                return False
            self._unavailable_in_a_row += 1
            if self._unavailable_in_a_row < MAX_UNAVAILABLE_IN_A_ROW:
                return False
            self._disabled_reason = (
                f"the model was unavailable {MAX_UNAVAILABLE_IN_A_ROW} times in a row "
                f"(last error: {error})"
            )
            return True

    def judge_face_identity(
        self, face: np.ndarray, reference_faces: Sequence[Path]
    ) -> FaceIdentityVerdict:
        """Compare a face crop with the character's reference face panels (identity only).

        The face-only crop matters: given whole images, the model weighs costume as heavily as
        the face, so a different person in a matching outfit scores as a near-match.
        """
        content: list[dict[str, Any]] = []
        for path in reference_faces:
            content += [
                text_block("REFERENCE face:", cacheable=True),
                image_block(path, cacheable=True),
            ]
        content += [text_block("FACE TO CHECK:"), image_block(face)]
        verdict = call_complete_json(
            self._llm,
            system=_FACE_IDENTITY_SYSTEM,
            content=content,
            schema=FaceIdentityVerdict,
            cache_system=True,
            max_tokens=512,
            reasoning_effort="none",
        )
        self.record_success()
        return verdict

    def judge_face_identity_batch(
        self, face_crops: Sequence[np.ndarray], reference_faces: Sequence[Path]
    ) -> list[FaceIdentityVerdict]:
        """Compare multiple face crops against ``reference_faces`` in a single VLM call."""
        if not face_crops:
            return []
        content: list[dict[str, Any]] = []
        for path in reference_faces:
            content += [
                text_block("REFERENCE face:", cacheable=True),
                image_block(path, cacheable=True),
            ]
        for idx, face in enumerate(face_crops, start=1):
            content += [text_block(f"FACE {idx}:"), image_block(face)]
        batch = call_complete_json(
            self._llm,
            system=_FACE_IDENTITY_BATCH_SYSTEM,
            content=content,
            schema=FaceIdentityBatchVerdict,
            cache_system=True,
            max_tokens=max(512, 160 * len(face_crops)),
            reasoning_effort="none",
        )
        if len(batch.verdicts) != len(face_crops):
            raise LLMError(
                f"Expected {len(face_crops)} face identity verdicts, got {len(batch.verdicts)}"
            )
        self.record_success()
        return list(batch.verdicts)

    def judge_hand_crops(
        self, hand_crops: Sequence[np.ndarray], *, stylized: bool = False
    ) -> list[HandCropVerdict]:
        """Trace native-resolution cropped hands in one batched VLM call."""
        if not hand_crops:
            return []
        content: list[dict[str, Any]] = []
        if stylized:
            content.append(
                text_block(
                    "Note: this character is stylized or non-human; allow stylized material "
                    "texture while still enforcing clean finger separation, correct thumb side, "
                    "and consistent non-fused digit anatomy."
                )
            )
        for idx, crop in enumerate(hand_crops, start=1):
            content += [
                text_block(f"HAND {idx}:"),
                image_block(crop, detail="high", max_side=2048),
            ]
        batch = call_complete_json(
            self._llm,
            system=_HAND_CROP_BATCH_SYSTEM,
            content=content,
            schema=HandCropBatchVerdict,
            cache_system=True,
            max_tokens=max(512, 220 * len(hand_crops)),
            reasoning_effort="none",
        )
        if len(batch.verdicts) != len(hand_crops):
            raise LLMError(
                f"Expected {len(hand_crops)} hand crop verdicts, got {len(batch.verdicts)}"
            )
        self.record_success()
        return list(batch.verdicts)

    @staticmethod
    def _append_extra_reference_blocks(
        content: list[dict[str, Any]],
        extra_references: Sequence[tuple[str, Path]] | None,
        *,
        show_singer: bool,
        blind_observer: bool,
    ) -> Path | None:
        """Append Prop / Set / secondary-Character reference blocks; return attached Set path.

        Deduplicates repeated ``Set:`` entries so a set plate is never double-sent at
        ``detail="high"``, and skips missing or unreadable set-plate files cleanly instead of
        crashing evaluation or leaving ``has_set_plate=True`` untruthfully.
        """
        attached_set_plate: Path | None = None
        if not extra_references:
            return None
        for label, ref_path in extra_references:
            safe_label = _sanitize_ref_label(label)
            if label.startswith("Prop:"):
                content += [
                    text_block(f"REFERENCE for {safe_label}:", cacheable=True),
                    image_block(ref_path, cacheable=True),
                ]
            elif label.startswith("Set:"):
                if attached_set_plate is not None:
                    continue
                set_name = _sanitize_ref_label(label.removeprefix("Set:")) or "set"
                try:
                    plate_block = image_block(ref_path, cacheable=True, detail="high")
                except (OSError, ValueError, RuntimeError) as exc:
                    log.warning(
                        "Skipping unreadable Set reference '%s' (%s): %s", set_name, ref_path, exc
                    )
                    continue
                prompt_text = (
                    f"REFERENCE SET PLATE for {set_name} (compare location details "
                    "neutrally; note explicitly when background signage, posters, "
                    "whiteboards, displays, or windows originate from this reference "
                    "set photo):"
                    if blind_observer
                    else f"REFERENCE SET PLATE for {set_name} (physical location ground "
                    "truth — wall signage, posters, whiteboards, displays, windows, and "
                    "fixtures visible here belong to the physical set):"
                )
                content += [
                    text_block(prompt_text, cacheable=True),
                    plate_block,
                ]
                attached_set_plate = ref_path
            elif show_singer:
                char_label = _sanitize_ref_label(label.removeprefix("Character:")) or "performer"
                content += [
                    text_block(
                        f"REFERENCE for additional character ({char_label}):", cacheable=True
                    ),
                    image_block(ref_path, cacheable=True),
                ]
        return attached_set_plate

    def judge_cross_shot_scale(
        self,
        contact_sheet: np.ndarray,
        *,
        group_kind: Literal["setting", "prop"],
        group_label: str,
        shot_ids: Sequence[str],
        scale_anchor: str = "",
    ) -> CrossShotScaleVerdict:
        """Audit a labeled contact sheet of stills for cross-shot room/fixture/prop scale drift."""
        valid_ids = [sid for sid in shot_ids if sid]
        if len(valid_ids) < 2:
            return CrossShotScaleVerdict(consistent=True, score=1.0)
        allowed = set(valid_ids)
        clean_label = _sanitize_ref_label(group_label) or group_kind
        header = (
            f"Audit cross-shot scale continuity for {group_kind} '{clean_label}'. "
            f"Tiles in order: {', '.join(valid_ids)} (first tile '{valid_ids[0]}' is the anchor)."
        )
        if clean_anchor := _sanitize_ref_label(scale_anchor, max_len=240):
            header += f" Expected scale anchor/bounds: {clean_anchor}."
        verdict = call_complete_json(
            self._llm,
            system=_CROSS_SHOT_SCALE_SYSTEM,
            content=[text_block(header), image_block(contact_sheet, detail="high")],
            schema=CrossShotScaleVerdict,
            cache_system=True,
            max_tokens=768,
            reasoning_effort="none",
        )
        filtered: list[CrossShotScaleOutlier] = []
        for outlier in verdict.outliers:
            cleaned_id = outlier.shot_id.strip().strip("'\"`").strip()
            norm_id = re.sub(r"(?i)^\s*tile\s+\d+\s*:\s*", "", cleaned_id)
            norm_id = re.sub(r"(?i)\s*\(\s*anchor\s*\)\s*$", "", norm_id).strip(" '\"`")
            if norm_id in allowed:
                filtered.append(
                    outlier
                    if outlier.shot_id == norm_id
                    else outlier.model_copy(update={"shot_id": norm_id})
                )
        updates: dict[str, Any] = {"outliers": filtered}
        if filtered:
            updates.update(consistent=False, score=min(verdict.score, 0.50))
        self.record_success()
        return verdict.model_copy(update=updates)

    def judge_face_identity_matrix(
        self,
        face_crops: Sequence[np.ndarray],
        character_references: Sequence[tuple[str, Sequence[Path]]],
    ) -> list[FaceIdentityMatrixRow]:
        """Score multiple face crops against multiple characters in a single VLM call."""
        if not face_crops or not character_references:
            return []
        num_chars = len(character_references)
        content: list[dict[str, Any]] = []
        for char_idx, (label, ref_paths) in enumerate(character_references, start=1):
            clean_label = _sanitize_ref_label(label, max_len=80) if label else ""
            header = (
                f"CHARACTER {char_idx} ({clean_label}) REFERENCE face:"
                if clean_label
                else f"CHARACTER {char_idx} REFERENCE face:"
            )
            for path in ref_paths:
                content += [
                    text_block(header, cacheable=True),
                    image_block(path, cacheable=True),
                ]
        for idx, face in enumerate(face_crops, start=1):
            content += [text_block(f"FACE {idx}:"), image_block(face)]
        matrix = call_complete_json(
            self._llm,
            system=_FACE_IDENTITY_MATRIX_SYSTEM,
            content=content,
            schema=FaceIdentityMatrixVerdict,
            cache_system=True,
            max_tokens=max(512, 160 * len(face_crops) + 40 * len(face_crops) * num_chars),
            reasoning_effort="none",
        )
        if len(matrix.rows) != len(face_crops):
            raise LLMError(
                f"Expected {len(face_crops)} face identity matrix rows, got {len(matrix.rows)}"
            )
        for row_idx, row in enumerate(matrix.rows, start=1):
            if len(row.scores) != num_chars:
                raise LLMError(
                    f"Expected {num_chars} character scores in row {row_idx}, got {len(row.scores)}"
                )
        self.record_success()
        return list(matrix.rows)

    def judge(
        self,
        images: list[Path | np.ndarray],
        shot: Shot,
        manifest: Manifest,
        kind: AssetKind,
        reference_image: Path | None = None,
        extra_references: list[tuple[str, Path]] | None = None,
        *,
        thresholds: Mapping[str, float] | None = None,
        supports_camera_motion: bool = True,
        compiled: CompiledAttempt | None = None,
    ) -> VisionVerdict:
        is_video = kind is AssetKind.VIDEO
        effective_cam_motion = (
            (supports_camera_motion and (compiled.supports_camera_motion if compiled else True))
            if is_video
            else True
        )
        if self._blind_observer:
            return self._judge_blind(
                images,
                shot,
                manifest,
                is_video=is_video,
                reference_image=reference_image,
                extra_references=extra_references,
                thresholds=thresholds,
                supports_camera_motion=effective_cam_motion,
                compiled=compiled,
            )
        system = _SYSTEM.format(
            subject=(
                f"{len(images)} frames sampled in order from one clip"
                if is_video
                else "one still image that will be the first frame of a clip"
            ),
            frames_word="the frames" if is_video else "the image",
            video_artifacts=", and no morphing or identity change between frames"
            if is_video
            else "",
            video_scope=_VIDEO_SCOPE_NOTE if is_video else "",
            frame1_note=_VIDEO_FRAME1_DEFECT_NOTE if is_video else "",
            grade_note=_GRADE_ONLY_NOTE if is_video else "",
        )
        show_singer = shot.type.shows_singer
        static_spec = _build_project_static_spec(
            manifest, extra_learned_rules=self._extra_learned_rules
        )
        frame_detail: Literal["auto", "low"] = "low" if (is_video and len(images) > 1) else "auto"
        content: list[dict[str, Any]] = []
        if static_spec:
            content.append(text_block(static_spec, cacheable=True))
        if show_singer and reference_image is not None:
            content += [
                text_block(
                    "REFERENCE of the singer (a sheet shows the same person from several angles):",
                    cacheable=True,
                ),
                image_block(reference_image, cacheable=True),
            ]
        attached_set_plate = self._append_extra_reference_blocks(
            content,
            extra_references,
            show_singer=show_singer,
            blind_observer=False,
        )
        dynamic_spec = _build_shot_dynamic_spec(
            shot,
            manifest,
            supports_camera_motion=effective_cam_motion,
            compiled=compiled,
            kind=kind,
            has_set_plate=attached_set_plate is not None,
            attached_set_plate_path=attached_set_plate,
        )
        if thresholds:
            dynamic_spec = f"{dynamic_spec}\n\n{format_scoring_calibration(thresholds)}"
        content += [
            text_block("IMAGE TO JUDGE:" if not is_video else "FRAMES TO JUDGE, in order:"),
            *(image_block(image, detail=frame_detail) for image in images),
            text_block(dynamic_spec),
        ]
        verdict = call_complete_json(
            self._llm,
            system=system,
            content=content,
            schema=VisionVerdict,
            cache_system=True,
            max_tokens=4096,
            reasoning_effort="low",
        )
        self.record_success()
        return verdict

    def _judge_blind(
        self,
        images: list[Path | np.ndarray],
        shot: Shot,
        manifest: Manifest,
        *,
        is_video: bool,
        reference_image: Path | None = None,
        extra_references: list[tuple[str, Path]] | None = None,
        thresholds: Mapping[str, float] | None = None,
        supports_camera_motion: bool = True,
        compiled: CompiledAttempt | None = None,
    ) -> VisionVerdict:
        """Two-pass blind-observer / split-auditor VLM check eliminating confirmation bias."""
        subject = (
            f"{len(images)} frames sampled in order from one clip"
            if is_video
            else "one still image"
        )
        frames_word = "the frames" if is_video else "the image"
        obs_system = _BLIND_OBSERVER_SYSTEM.format(
            subject=subject,
            frames_word=frames_word,
            video_observer_note=_VIDEO_OBSERVER_NOTE if is_video else "",
        )
        frame_detail: Literal["auto", "low"] = "low" if (is_video and len(images) > 1) else "auto"
        obs_content: list[dict[str, Any]] = []
        if reference_image is not None and shot.type.shows_singer:
            obs_content += [
                text_block(
                    "REFERENCE PORTRAIT (compare whether the person in the target image looks "
                    "like the same individual and report similarities/differences neutrally):",
                    cacheable=True,
                ),
                image_block(reference_image, cacheable=True),
            ]
        attached_set_plate = self._append_extra_reference_blocks(
            obs_content,
            extra_references,
            show_singer=shot.type.shows_singer,
            blind_observer=True,
        )
        obs_content += [
            text_block("IMAGE TO OBSERVE:" if not is_video else "FRAMES TO OBSERVE, in order:"),
            *(image_block(img, detail=frame_detail) for img in images),
        ]
        observation = call_complete_json(
            self._llm,
            system=obs_system,
            content=obs_content,
            schema=_BlindObservation,
            cache_system=True,
            max_tokens=4096,
            reasoning_effort="low",
        )
        obs_summary = (
            "BLIND OBSERVER REPORT\n"
            f"People count: {observation.people_count}\n"
            f"Framing: {observation.framing}\n"
            f"Subjects: {observation.subjects}\n"
            f"Setting: {observation.setting}\n"
            f"Props & objects: {observation.props_and_objects}\n"
            f"Artifacts/text: {', '.join(observation.artifacts_or_text) or 'none'}"
        )
        if is_video and observation.temporal_changes.strip():
            obs_summary += (
                f"\nTemporal changes (frame 1 -> N): {observation.temporal_changes.strip()}"
            )
        auditor_system = _BLIND_AUDITOR_SYSTEM.format(
            video_scope=_VIDEO_SCOPE_NOTE if is_video else "",
            frame1_note=_VIDEO_FRAME1_DEFECT_NOTE if is_video else "",
            grade_note=_GRADE_ONLY_NOTE if is_video else "",
        )
        static_spec = _build_project_static_spec(
            manifest, extra_learned_rules=self._extra_learned_rules
        )
        dynamic_spec = _build_shot_dynamic_spec(
            shot,
            manifest,
            supports_camera_motion=supports_camera_motion,
            compiled=compiled,
            kind=AssetKind.VIDEO if is_video else AssetKind.STILL,
            has_set_plate=attached_set_plate is not None,
            attached_set_plate_path=attached_set_plate,
        )
        if thresholds:
            dynamic_spec = f"{dynamic_spec}\n\n{format_scoring_calibration(thresholds)}"
        auditor_content = [
            *([] if not static_spec else [text_block(static_spec, cacheable=True)]),
            text_block(obs_summary),
            text_block(dynamic_spec),
        ]
        verdict = call_complete_json(
            self._llm,
            system=auditor_system,
            content=auditor_content,
            schema=VisionVerdict,
            cache_system=True,
            max_tokens=4096,
            reasoning_effort="low",
        )
        self.record_success()
        return verdict

    specification = _SpecificationDescriptor()

    def judge_turnaround_video(
        self,
        frames_by_angle: Mapping[str, Path | np.ndarray],
        character: Character,
        manifest: Manifest,
        *,
        reference_image: Path | None = None,
        state_id: str | None = None,
    ) -> VisionVerdict:
        """Audit multi-angle character turnaround video frames for cross-angle consistency."""
        if not frames_by_angle:
            raise ValueError("frames_by_angle must contain at least one angle frame.")
        bible = manifest.visual_bible
        content: list[dict[str, Any]] = []
        if reference_image is not None:
            content += [
                text_block("REFERENCE character turnaround sheet:", cacheable=True),
                image_block(reference_image, cacheable=True),
            ]
        for angle_name, frame in frames_by_angle.items():
            clean_angle = " ".join(str(angle_name).split()) or "angle"
            content += [
                text_block(f"TURNAROUND ANGLE ({clean_angle}):"),
                image_block(frame),
            ]
        spec_lines = [
            "CHARACTER TURNAROUND SPECIFICATION",
            f"Character: {character.name or 'lead'}",
            f"Angles provided: {', '.join(str(k) for k in frames_by_angle)}",
        ]
        if character.appearance:
            spec_lines.append(f"Appearance: {character.appearance}")
        if pinned := character.pinned():
            spec_lines.append(f"Pinned invariants (preserve left/right chirality): {pinned}")
        if character.wardrobe:
            w_items = [
                f"{w.id}: {merge_active_accessories_into_description(w.description, w.accessories)}"
                for w in character.wardrobe
            ]
            spec_lines.append("Wardrobe states: " + "; ".join(w_items))
            if (
                state_id is not None
                and (active_w := resolve_character_state(character, state_id)) is not None
                and (absent_w := absent_accessories_for_state(character, active_w.id))
            ):
                spec_lines.append(
                    f"Absent accessories for state '{active_w.id}' (must NOT appear in "
                    "ANY turnaround angle; fail character_match <= 0.4 if visible): "
                    + ", ".join(absent_w)
                )
        clean_style = " ".join((bible.style or "").split())
        if clean_style:
            spec_lines.append(f"Look: {clean_style}")
        if not is_manifest_realistic_style(manifest):
            spec_lines.append(
                "Style mode: stylized (do not penalize non-photographic skin texture or stylized "
                "shading; require uniform rendering medium and surface finish across all angles)."
            )
        if bible.camera_bans:
            spec_lines.append("Banned camera choices: " + "; ".join(bible.camera_bans))
        if bible.lighting_bans:
            spec_lines.append("Banned lighting choices: " + "; ".join(bible.lighting_bans))
        learned_rules = merged_learned_rules(manifest, self._extra_learned_rules)
        if learned_rules:
            spec_lines.append(
                "Learned production rules:\n" + "\n".join(f"- {rule}" for rule in learned_rules)
            )
        content.append(text_block("\n".join(spec_lines)))
        verdict = call_complete_json(
            self._llm,
            system=_TURNAROUND_VIDEO_SYSTEM,
            content=content,
            schema=VisionVerdict,
            cache_system=True,
            max_tokens=4096,
            reasoning_effort="low",
        )
        self.record_success()
        return verdict

    def judge_reference_sheet(
        self,
        sheet_path: Path,
        character: Character,
        manifest: Manifest,
        *,
        state_id: str | None = None,
        layout: str = "row",
        source_photos: Sequence[Path] | None = None,
    ) -> VisionVerdict:
        """Audit a character reference sheet for cross-panel and source-photo continuity."""
        validated_sources = validate_audit_source_photos(source_photos)
        bible = manifest.visual_bible
        st = resolve_character_state(character, state_id)
        wardrobe_desc = (
            merge_active_accessories_into_description(st.description, st.accessories) if st else ""
        )
        absent_items = absent_accessories_for_state(character, st.id) if st else []

        spec_lines = [
            "CHARACTER REFERENCE SHEET SPECIFICATION",
            f"Character: {character.name or 'lead'}",
            f"Layout: {layout}",
        ]
        if character.appearance:
            spec_lines.append(f"Appearance: {character.appearance}")
        if wardrobe_desc:
            spec_lines.append(f"Wardrobe (must be identical in EVERY panel): {wardrobe_desc}")
        if absent_items:
            spec_lines.append(
                "Absent accessories for this state (must NOT appear in ANY panel; fail "
                "character_match <= 0.4 if visible): " + ", ".join(absent_items)
            )
        if pinned := character.pinned():
            spec_lines.append(f"Pinned invariants (preserve left/right chirality): {pinned}")
        is_realistic = is_manifest_realistic_style(manifest)
        clean_style = " ".join((bible.style or "").split())
        if clean_style:
            spec_lines.append(
                f"Look: {clean_style} (rendering medium and surface finish MUST be uniform across "
                "EVERY panel; fail cross-panel domain splits such as photographic + stylized "
                "panels)."
            )
        if not is_realistic:
            spec_lines.append(
                "Style mode: stylized (do not penalize non-photographic skin texture or stylized "
                "shading; require uniform rendering medium and surface finish across EVERY panel)."
            )
        if validated_sources:
            if is_realistic:
                spec_lines.append(
                    f"Uploaded source photos attached as identity ground truth: "
                    f"{len(validated_sources)} (score character_match across EVERY angle against "
                    "the uploaded source photo(s) for eye color, bone structure, skin tone, hair, "
                    "and apparent age; fail character_match <= 0.4 if the sheet depicts a "
                    "lookalike)."
                )
            else:
                spec_lines.append(
                    f"Uploaded source photos attached as identity ground truth: "
                    f"{len(validated_sources)} (target Look is stylized: do NOT penalize "
                    "intentional rendering-medium or art-style translation from photographic "
                    "source photos such as non-photographic skin texture or stylized shading; "
                    "verify recognizable structural identity — bone structure, proportions, eye "
                    "color, hair silhouette/color, and apparent age — adapted uniformly into the "
                    "target medium across EVERY panel, and fail character_match <= 0.4 if "
                    "identity drifts into a lookalike or panels split across rendering domains)."
                )
        content: list[dict[str, Any]] = []
        total_sources = len(validated_sources)
        for idx, photo in enumerate(validated_sources, start=1):
            label = (
                "UPLOADED SOURCE PHOTO (ground truth identity):"
                if total_sources == 1
                else (
                    f"UPLOADED SOURCE PHOTO (ground truth identity): photo {idx} of {total_sources}"
                )
            )
            content += [
                text_block(label, cacheable=True),
                image_block(photo, cacheable=True),
            ]
        content += [
            text_block("CANDIDATE character reference turnaround sheet:"),
            image_block(sheet_path),
            text_block("\n".join(spec_lines)),
        ]
        verdict = call_complete_json(
            self._llm,
            system=_TURNAROUND_SHEET_SYSTEM,
            content=content,
            schema=VisionVerdict,
            cache_system=True,
            max_tokens=4096,
            reasoning_effort="low",
        )
        self.record_success()
        return verdict

    def classify_source_portrait_medium(
        self, photos: Path | Sequence[Path]
    ) -> SourcePortraitMediumVerdict:
        """Classify uploaded character portrait(s) as photorealistic, stylized, or unknown."""
        validated = normalize_portrait_photos(photos)
        total = len(validated)
        content: list[dict[str, Any]] = []
        for idx, photo in enumerate(validated, start=1):
            label = (
                "UPLOADED CHARACTER PORTRAIT:"
                if total == 1
                else f"UPLOADED CHARACTER PORTRAIT ({idx} of {total}):"
            )
            content += [text_block(label, cacheable=True), image_block(photo, cacheable=True)]
        content.append(
            text_block(
                "Classify the uploaded portrait(s) as 'photorealistic', 'stylized', or 'unknown'."
            )
        )
        verdict = call_complete_json(
            self._llm,
            system=_SOURCE_PORTRAIT_MEDIUM_SYSTEM,
            content=content,
            schema=SourcePortraitMediumVerdict,
            cache_system=True,
            max_tokens=512,
            reasoning_effort="low",
        )
        self.record_success()
        return verdict

    def audit_post_composition_sheet(
        self,
        sheet_path: Path,
        character: Character,
        manifest: Manifest,
        replaced_panels: Sequence[str],
        *,
        state_id: str | None = None,
        layout: str = "row",
    ) -> VisionVerdict:
        """Run a single-pass consistency check on a sheet after verbatim panel replacement."""
        if isinstance(
            replaced_panels, (str, bytes, bytearray, memoryview, os.PathLike)
        ) or not isinstance(replaced_panels, Sequence):
            raise ValueError("replaced_panels must be a non-empty sequence of panel names.")
        clean_replaced = ", ".join(
            clean for p in replaced_panels if (clean := _sanitize_single_line(p, max_chars=40))
        )
        if not clean_replaced:
            raise ValueError("replaced_panels must contain at least one panel name.")
        st = resolve_character_state(character, state_id)
        wardrobe_desc = (
            merge_active_accessories_into_description(st.description, st.accessories) if st else ""
        )
        clean_style = " ".join((manifest.visual_bible.style or "").split())
        mode_line = (
            "Target style mode: realistic live-action"
            if is_manifest_realistic_style(manifest)
            else "Target style mode: stylized"
        )
        spec_lines = [
            "POST-COMPOSITION CHARACTER TURNAROUND SHEET CHECK",
            f"Character: {character.name or 'lead'} | Layout: {layout}",
            f"Verbatim user-uploaded panels pasted after candidate audit: {clean_replaced}",
            *([f"Appearance: {character.appearance}"] if character.appearance else []),
            *([f"Wardrobe: {wardrobe_desc}"] if wardrobe_desc else []),
            *([f"Target Look: {clean_style}"] if clean_style else []),
            mode_line,
        ]
        verdict = call_complete_json(
            self._llm,
            system=_POST_COMPOSITION_SHEET_SYSTEM,
            content=[
                text_block("RECOMPOSED character reference turnaround sheet (post-paste):"),
                image_block(sheet_path),
                text_block("\n".join(spec_lines)),
            ],
            schema=VisionVerdict,
            cache_system=True,
            max_tokens=2048,
            reasoning_effort="low",
        )
        self.record_success()
        return verdict


PortraitMedium = Literal["photorealistic", "stylized", "unknown"]
_VALID_PORTRAIT_MEDIUMS: frozenset[str] = frozenset({"photorealistic", "stylized", "unknown"})

_SOURCE_PORTRAIT_MEDIUM_SYSTEM = """Classify the rendering medium of the uploaded portrait(s) \
into one 'medium' value:
- 'photorealistic': genuine camera photos or live-action portraits (natural skin pores, optical
  lens cues, real lighting). Studio/stage lighting, shallow bokeh, color grading, film grain, or
  makeup are STILL 'photorealistic' — never misclassify a real camera photo as stylized.
- 'stylized': clearly non-photographic art — 3D CG renders, glossy synthetic 3D art, anime/manga/
  cel-shaded art, 2D illustrations, digital/oil/watercolor/ink paintings, vector/cartoon/comic art,
  stop-motion/clay/puppet figures, or pixel art. If multiple portraits mix a photo with clearly
  stylized art, return 'stylized' and note the mixed uploads in 'reason'.
- 'unknown': ONLY when too blurry, occluded, or genuinely ambiguous to classify.
Return 'medium', 'confidence' in [0.0, 1.0], brief 'style_summary', and brief visual 'reason'."""

_POST_COMPOSITION_SHEET_SYSTEM = (
    """SINGLE-PASS, NON-RETRYING consistency check on a recomposed character turnaround sheet where
one or more panels were replaced verbatim with immutable user-uploaded portrait(s) AFTER initial
candidate synthesis. Score 0 to 1:
- spec_match: uniform rendering medium, surface finish, lighting, and framing across BOTH pasted
  original panel(s) and synthesized panel(s). Fail (<= 0.4) and name offending panels in 'issues'
  on any cross-panel domain split (e.g. glossy 3D CG/illustrated/anime pasted panel beside
  photorealistic synthesized panels, or photographic pasted panel beside stylized panels).
- artifact_free: no broken dividers, awkward crops, duplicate figures, or glaring paste seams.
- character_match: consistent identity, hair, proportions, wardrobe, and finish across all panels.

"""
    + _SCORING_CALIBRATION
    + """

List concrete cross-panel splits in 'issues' (empty if coherent). In 'fix', give a user-level
recommendation (e.g. restyle all angles into the project style instead of verbatim paste)."""
)


def _sanitize_single_line(value: Any, *, max_chars: int) -> str:
    if value is None:
        return ""
    cleaned = " ".join(
        "".join(ch if ord(ch) >= 32 and ord(ch) != 127 else " " for ch in str(value)).split()
    )
    return cleaned if len(cleaned) <= max_chars else cleaned[: max_chars - 3].rstrip() + "..."


class SourcePortraitMediumVerdict(BaseModel):
    """Structured classification of an uploaded character portrait's rendering domain."""

    model_config = ConfigDict(extra="ignore")
    medium: PortraitMedium = "unknown"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    style_summary: str = ""
    reason: str = ""

    @field_validator("medium", mode="before")
    @classmethod
    def _normalize_medium(cls, value: Any) -> PortraitMedium:
        if isinstance(value, str):
            norm = value.strip().lower().replace("-", "_").replace(" ", "_")
            if norm in _VALID_PORTRAIT_MEDIUMS:
                return norm  # type: ignore[return-value]
        return "unknown"

    @field_validator("confidence", mode="before")
    @classmethod
    def _normalize_confidence(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return 0.0
        val = float(value)
        return max(0.0, min(1.0, val)) if math.isfinite(val) else 0.0

    @field_validator("style_summary", mode="before")
    @classmethod
    def _sanitize_summary(cls, value: Any) -> str:
        return _sanitize_single_line(value, max_chars=180)

    @field_validator("reason", mode="before")
    @classmethod
    def _sanitize_reason(cls, value: Any) -> str:
        return _sanitize_single_line(value, max_chars=240)


def normalize_portrait_photos(photos: Path | Sequence[Path]) -> list[Path]:
    """Validate 1 to ``MAX_AUDIT_SOURCE_PHOTOS`` portrait image paths safely."""
    if isinstance(photos, (bytes, bytearray, memoryview)) or photos is None:
        raise ConfigError("Provide at least one source portrait image path.")
    validated = validate_audit_source_photos(
        [photos] if isinstance(photos, (Path, str, os.PathLike)) else photos  # type: ignore[list-item]
    )
    if not validated:
        raise ConfigError("Provide at least one source portrait image path.")
    return validated
