# Workflows

All image and video generation in `mvdirector` runs through **ComfyUI** — locally, on another
computer in your home LAN/Tailscale, or on a remote cloud server. This folder connects the
pipeline to **your** ComfyUI workflows—whether they run open-weight GPU models or paid cloud
models via ComfyUI Partner/API nodes. The pipeline is model-agnostic: everything it knows about a
workflow comes from the bindings file you write for it. Because graphs
are exported directly from your own ComfyUI server and `mvdirector` relies only on ComfyUI's
core HTTP API (`/system_stats`, `/upload/image`, `/prompt`, `/history`, `/view`) with graceful
fallbacks for optional endpoints, workflows stay portable across ComfyUI versions.

Each workflow needs two files:

| File | What it is | Where it comes from |
|---|---|---|
| `<name>.api.json` | The workflow graph | You export it from ComfyUI |
| `<name>.bindings.json` | Which node inputs the pipeline may set | Shipped here as an example; you edit the node ids |

## Setting up or swapping a workflow

1. Build the workflow in ComfyUI and confirm it works by hand with a test image, prompt
   and (for lip-sync) audio clip.
2. Export it with **Save (API Format)** (enable dev mode in ComfyUI settings if the option
   is hidden) and save it here under the name in the bindings file's `workflow` field.
3. Open the exported JSON. Each top-level key is a node id. For every entry under `inputs`
   in the bindings file, set `node` to the id of the node that takes that value and `field`
   to the input's name on that node.
4. Set `output.node` to the id of the node that saves the image or video (`SaveImage`,
   `SaveVideo`, `VHS_VideoCombine`, etc.).
5. Run `mvd validate`. It reports any binding that points at a missing node or input, and lists
   the available input fields on that node if you mistyped a field name.

## The workflows

| Name | Used for | Parameters the pipeline sends |
|---|---|---|
| `t2i` | Base reference sheet, set plate candidates, b-roll stills | `positive_prompt`, `negative_prompt`, `seed`, `width`, `height` |
| `still` | Singer stills, and reference sheets for later costumes | the above plus `reference_image` (omit `reference_image` for text-to-image-only workflows) |
| `lipsync` | Lip-sync clips | `positive_prompt`, `negative_prompt`, `lyrics`, `seed`, `image`, `audio`, `audio_video`, `reference_video`, `previz_video`, optional R2V refs (`reference_image`, `reference_face`, `reference_profile`, `reference_three_quarter`, `reference_image_2`, …, `set_image`, `prop_image`), optional `draft_grid_image`, `width`, `height`, `num_frames`, `duration`, `fps` |
| `lipsync_duet` (optional) | Simultaneous two-singer lip-sync clips; falls back to `lipsync` | as `lipsync`, plus `audio_2`, face-guided `mask_1`/`mask_2`, `speaker_mode`, and mod-16 `latent_width`/`latent_height` |
| `lipsync_rescue` (optional) | Retry fallback after a severe lip-sync failure; falls back to `lipsync` | as `lipsync` |
| `i2v` | All other clips | as `lipsync`, without `audio` / `audio_video` (unless listed in `required`) |
| `motion_transfer` (optional) | Shots with `driving_video` motion transfer; falls back to `i2v` | as `i2v`, plus `driving_video` (automatically tempo-retimed/beat-aligned), `lock_mouth`, `detect_face` |
| `flf2v` (optional) | Non-lipsync first/last-frame shots (`end_frame_path`, opt-in `video.auto_generate_end_frames`, or non-singer `camera_path_zoom`); falls back to `i2v` | as `i2v`, plus `end_image` |
| `dance` (optional) | Non-lipsync `VideoRole.DANCE_SEQUENCE` choreography shots; falls back to `i2v` | as `i2v` (guarded so prompt-only shots never route to workflows requiring `driving_video` or `end_image`) |
| `r2v` (optional) | One montage clip per section storyboard (`mvd draft-grid --mode r2v`); falls back to `lipsync`, then `i2v` | as `lipsync`, plus `draft_grid_image` (the section's contact sheet) |
| `upscale` (optional) | Selective post-review clip upscaling (`mvd upscale`) | `video`, `width`, `height`, `scale_multiplier`, `fps`, `seed`, `positive_prompt`, `negative_prompt`, optional `audio`, optional `image` |

## Neutral starters and deprecated examples

`t2i.bindings.json`, `still.bindings.json`, `lipsync.bindings.json` and `i2v.bindings.json` are
model-neutral starters: copy one, export your own graph under the matching `.api.json` name, and
describe the workflow's limits in its `profile` block. The other `*.bindings.json` files in this
folder are model-specific examples kept only for compatibility with projects created by
mvdirector 1.2 and earlier; they are deprecated and will no longer be scaffolded in 2.0.

## Describing a workflow's limits (`profile`)

Each bindings file may carry an optional `profile` block that tells the pipeline what the
workflow can do. Nothing is inferred from file or model names; anything you leave out falls back
to the `video:` settings in `project.yaml`.

```json
"profile": {
  "capabilities": {"modality": "video", "inputs": ["single_still", "audio_stem"],
                   "outputs_audio": true, "supports_nag": false, "requires_latent_size": false},
  "temporal": {"native_fps": 24, "quantizer": "8n+1", "max_duration_sec": 10.0},
  "resolution": {"size_multiple": 64, "max_long_edge": 1920},
  "prompt_dialect": {"still_cue": "...", "motion_cue": "...", "reference_notation": "tags"},
  "resources": {"vram_class": "48gb", "cost_tier": "standard"},
  "license": {"name": "...", "tier": "permissive", "commercial_safe": true}
}
```

- `temporal.quantizer` is the frame-count rule: `exact`, `4n+1`, `8n+1`, `17k+5`, `fixed`
  (with `fixed_frames`), or `linear` (`frame_multiple * n + frame_offset`).
- `prompt_dialect.still_cue` / `motion_cue` are sentences appended to composed prompts for this
  workflow; `comfy.still_prompt_cue` / `comfy.motion_prompt_cue` set project-wide defaults.
- `license` and `resources` feed the `policy:` filter (`commercial_only`, `territory`,
  `max_vram_class`, `allowed_profiles`, `blocked_profiles`); `blocked_by_default: true` keeps a
  profile out until it is listed in `policy.allowed_profiles`.

Run `mvd profiles --dir workflows` to see every bindings file in a folder with its declared
limits and its policy status.

Rules:

- A parameter with no binding is ignored, so leave out anything your workflow does not take
  (for example, bind `duration` instead of `num_frames` for workflows that take seconds, or
  omit `negative_prompt` for models without one).
- A parameter listed in `required` must have a binding.
- One parameter can drive several node inputs (see `fps` in the video starters).
- `defaults` sets values for any bound parameter, for example `{"steps": 30}`. Strings in
  `defaults` support `${ENV_VAR}` expansion for `COMFY_*` and `MVD_*`
  (for example `{"api_key": "${COMFY_PARTNER_API_KEY}"}`), so you never have to hard-code paid
  API keys in `.api.json` or `.bindings.json`.
- An optional reference image a shot does not have (`set_image`, `prop_image`, and the others
  in the table below) is left out of that job: the `Load...` node
  bound to it is removed. Connect each one to an optional input of the model node.
- Extra parameters from `retry.adjust_params` in `project.yaml` (such as `steps`) are sent
  on later attempts and need a binding to have any effect.
- `image`, `reference_image` and `audio` receive the name of a file the pipeline has
  uploaded to ComfyUI's input folder, in the form `LoadImage` / `LoadAudio` nodes expect.

## Using paid cloud models in ComfyUI

Paid models still run through ComfyUI using ComfyUI Official Partner Nodes or community API
nodes:

- **Image generation & editing:** Wire a `LoadImage` node (bound to
  `reference_image`) into the paid image-edit node and connect its output to `SaveImage`
  (bound to `output.node`).
- **Video generation:** Wire a `LoadImage` node (bound to
  `image`) and optional `LoadAudio` node (bound to `audio`) into the paid video node, bind
  `duration` (or `num_frames`), and connect its output to `SaveVideo` / `VHS_VideoCombine`.
- **Controlling paid API spend:** Lower `retry.max_attempts` and `retry.max_generations_per_run`
  in `project.yaml` so QC retries stay within your budget.

## Reference sheets and set plates

Reference sheets are wide images (2048x896 for `row`, 1536x1536 for `grid`, or 1536x1024 for
`columns`, configured under `reference:` in `project.yaml`), so `t2i` and `still` must bind
`width` and `height` or the sheets come out at the wrong size. Use `reference.background: grey`
for flat neutral-gray lighting when bright/neon costumes clip on pure white.

You can also render and lock a silent 4-panel turnaround reference video per wardrobe state
(`mvd reference video`, `mvd reference lock-video <mp4>`). When `lipsync` or `i2v` binds
`reference_video`, the shot's locked turnaround video is uploaded alongside the still.

For a singer still, `reference_image` receives the **front panel** of the sheet for the shot's
wardrobe state. These parameters are optional. A workflow that has no binding for one simply
does not receive it:

| Parameter | What it receives | Bind it when |
|---|---|---|
| `reference_profile` | Profile panel of the shot's sheet | Your edit model takes several input images |
| `reference_three_quarter` | Three-quarter panel | Same |
| `reference_face` | Face detail panel | Same |
| `reference_image_2` | Second character's front panel on two-shots | Your edit model supports two subject images |
| `set_image` | The set's locked plate | You want the still placed in an approved location |
| `prop_image` | Primary hero prop sheet for the shot (`prop_image_2` for a second) | Shots feature recurring hero props (`mvd props`) |
| `sketch_image` | The shot's rough framing sketch (`mvd sketch attach`) | Your model takes a layout/control image; otherwise the sketch uses a free `reference_image_N` slot |

A reference image a shot does not have (for example `prop_image` on a shot without props,
`reference_image_2` on a solo shot, or `set_image` when running with `--skip-preflight`) is not
sent, and the `Load...` node bound to it is removed from that job together with the input it
fed. Feed each one into an optional slot, such as one image of a multi-image edit node, so the
graph still validates without it. A value set under `defaults` is used instead of removing the
node.

Binding `set_image` makes plates **required** in preflight: `mvd stills` stops until every set
used by the selected singer shots has a locked plate (`mvd plates generate`, then
`mvd plates lock`), unless `--skip-preflight` is passed. Use
`mvd plates generate --set "Empty Room" --from-set "Room"` (or `parent_set` in the bible) to
derive a variant plate by editing an existing locked plate. Leave `set_image` unbound to keep
describing sets in text only. Binding `prop_image` similarly requires locked prop sheets
(`mvd props generate`, `mvd props lock`) for shots that list props.

When a plate is supplied, the still prompt says "the first reference image shows the singer, the
second shows the location" (or `@image1` / `@image2` when `comfy.reference_notation: tags` is set
in `project.yaml` for workflows that address inputs by tag). If your edit model refers to input
images differently, change `PLATE_NOTE` in `planning/prompts.py`.

`mvd plates edit` (in-place plate edits) also runs through `still`: the locked plate or turnaround
panel goes to `reference_image` (or `set_image`). Bind `mask_image` to restrict the edit to a
region, and `markup_image` to pass an annotated copy separately; without `markup_image` the
annotated copy is sent in place of the plate.

## 3D Blocking Previz (`previz_video`)

For shots with complex camera paths or multi-figure choreography, generate flat-shaded 3D blocking
videos with `mvd previz generate --shot s001` (or attach an external Blender/Three.js render via
`mvd previz lock <clip.mp4> --shot s001 --mapping "..."`). If your `i2v` or `lipsync` workflow
binds `previz_video`, `ShotRunner` uploads the blocking video and prepends the stand-in mapping
instructions to the motion prompt. The first frame of the clip is also saved as `Shot.previz_frame`
and bound to stills like a `sketch_image` when the shot has no manual sketch.
