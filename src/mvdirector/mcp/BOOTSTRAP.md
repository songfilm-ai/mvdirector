---
name: mvdirector-bootstrap
description: Self-bootstrapping onboarding guide for coding agents to inspect GPU VRAM, probe ComfyUI, choose a workflow stack, author valid .api.json/.bindings.json files, validate, and run a 1-shot canary smoke test.
---

# mvdirector Agent Bootstrap Guide

Follow this checklist whenever onboarding a new machine, cloud GPU, or ComfyUI endpoint for `mvdirector` from a coding agent (Claude Code, Codex, Cursor, Antigravity).

## 1. Probe Hardware, VRAM, and ComfyUI Nodes

Before choosing models or generating workflow files, inspect the target ComfyUI server over HTTP (never guess installed custom nodes or checkpoints):

1. **Inspect GPU & VRAM (`GET /system_stats`):**
   ```bash
   curl -sS "${COMFY_URL:-http://127.0.0.1:8188}/system_stats" | python3 -m json.tool
   ```
   Read `devices[0].name`, `devices[0].vram_total`, and `devices[0].vram_free` (bytes -> divide by `1024**3` for GiB). If targeting a remote ComfyUI server behind Bearer auth, send `-H "Authorization: Bearer ${COMFY_TOKEN}"`.
2. **Inspect Installed Nodes & Models (`GET /object_info`):**
   ```bash
   curl -sS "${COMFY_URL:-http://127.0.0.1:8188}/object_info" > /tmp/comfy_object_info.json
   ```
   Check which loaders, samplers, and video/audio nodes are present (for example `UNETLoader`, `CLIPLoader`, `LoadAudio`, `VHS_VideoCombine`, audio-driven video nodes, or Partner API nodes) and read their exact `input.required` / `input.optional` combo options for checkpoints, VAEs, and LoRAs.
3. **Or run `mvd setup --check-only`:**
   `mvd setup --check-only --comfy-url <url>` (add `--llm-provider <anthropic|openai|gemini|openai_compatible>` when not using local Ollama) reports `ffmpeg`/`ffprobe`, Python extras, LLM readiness, and ComfyUI device/node counts in one command.

## 2. Choose the Right Workflow Stack

Pick models that are already installed on the server (from `/object_info`) and fit the available
VRAM, or use CPU-only ComfyUI with cloud Partner/API nodes. `mvdirector` is model-agnostic: describe
each workflow's limits in its bindings `profile` block instead of relying on the model's name.

| Tier | VRAM / Host | Stills (`t2i` / `still` / `plates_image`) | Video (`lipsync` / `i2v` / `upscale`) | Guardrails |
| :--- | :--- | :--- | :--- | :--- |
| **Cloudless 8–16 GB** | Consumer GPU or 16–24 GB unified memory | A distilled or quantized text-to-image model plus an edit model with a reference-image input | An audio-conditioned video model at draft resolution, then a 2× latent or tiled upscale pass | Keep `comfy.max_concurrency: 1`, set `video.size_multiple` to the workflow's grid, `upscale.max_chunk_seconds: 10`, and declare `resources.vram_class: "24gb"`. |
| **Cloudless 24 GB+** | Workstation or datacenter GPU, 48 GB+ unified memory | Full-precision text-to-image (`t2i`) + reference edit (`still`) + optional `plates_image` & `skin_fix` | Dedicated lip-sync (`lipsync`), image-to-video (`i2v`), and super-resolution (`upscale`) workflows | Set `comfy.dedup_uploads: true`, `comfy.cache_enabled: true`, and `comfy.min_free_vram_gb` when sharing a GPU with Ollama. |
| **Cloud Partner / API** | CPU-only ComfyUI (`--cpu`) | Partner/API image-edit nodes | Partner/API video nodes (bind `audio_video` and set `comfy.reference_notation: tags` when the node addresses inputs as `@image1`; `video.cut_mode: phrases` for long clips) | Set `comfy.api_key_comfy_org: ${COMFY_ORG_API_KEY}`, lower `retry.max_attempts: 2`, cap `retry.max_generations_per_run`, and always run `--canary` first. |

Check each model's license before self-hosting or commercial use. mvdirector does not enforce
licensing: hosts that need gating can store their own metadata under `profile.extensions` and
apply it through a profile filter hook (`mvdirector.api.use_profile_filter`).

## 3. Author Valid `<name>.api.json` + `<name>.bindings.json` Files

Every workflow in `project.yaml` under `comfy.workflows` points to a `.bindings.json` inside `workflows/`, paired with a ComfyUI API-format graph (`<name>.api.json`).

1. **Build the `.api.json` graph using only verified node classes and exact model filenames** from `GET /object_info`. Never invent node IDs or checkpoint names.
2. **Write the matching `.bindings.json`:**
   ```json
   {
     "workflow": "my_video.api.json",
     "output": { "node": "99", "extensions": [".mp4"] },
     "job_timeout": 900,
     "slot_priority": "lead_first",
     "inputs": {
       "positive_prompt": [{ "node": "6", "field": "text" }],
       "negative_prompt": [{ "node": "7", "field": "text" }],
       "seed": [{ "node": "10", "field": "noise_seed" }],
       "image": [{ "node": "20", "field": "image" }],
       "audio": [{ "node": "21", "field": "audio" }],
       "num_frames": [{ "node": "22", "field": "length" }],
       "width": [{ "node": "22", "field": "width" }],
       "height": [{ "node": "22", "field": "height" }],
       "fps": [{ "node": "99", "field": "frame_rate" }],
       "motion_speed": [{ "node": "25", "field": "motion_bucket" }],
       "reference_image": [{ "node": "30", "field": "image" }],
       "reference_image_2": [{ "node": "31", "field": "image" }],
       "reference_video_1": [{ "node": "32", "field": "video" }],
       "keyframe_image_1": [{ "node": "33", "field": "image" }],
       "mask_image": [{ "node": "34", "field": "image" }]
     },
     "defaults": {}
   }
   ```
3. **Key binding fields to wire when supported by your graph:**
   - **Per-workflow timeout:** `"job_timeout": 900` (seconds) overrides `comfy.job_timeout` for slow video/upscale graphs without stalling fast still jobs.
   - **Slot priority:** `"slot_priority": "lead_first"` (default) or `"set_first"` (for canvas-first editors that place `set_image` in slot 1) controls reference slot ordering in multi-image editors.
   - **Optional N-slot & conditioning bindings:**
     - `reference_image`, `reference_image_2..N`, `reference_face`, `reference_profile`, `reference_three_quarter`
     - `reference_video`, `reference_video_1..N` (locked turnaround videos)
     - `keyframe_image_1..10` (multi-keyframe / storyboard keyframes)
     - `driving_video` (24fps live-action performance capture / character swap)
     - `context_video` (trailing context clip for `CONTINUE` chains)
     - `grade_ref_image` (color grade anchor image)
     - `set_image`, `set_spot_image` (wide room plate + close-up spot plate)
     - `prop_image`, `prop_image_2` (locked hero prop references)
     - `lighting_anchor_image` (same-section lighting/environment anchor when `planning.section_continuity_lock: true`)
     - `mask_image`, `markup_image` (binary mask / annotated reference for `mvd repair-still` and `mvd plates edit`)
     - `motion_speed` (normalized motion pacing scalar)
   - **Shot-class workflow routing in `project.yaml` under `comfy.workflows`:**
     - `lipsync_duet` / `lipsync_rescue` — dedicated two-speaker duet and severe lip-sync retry fallback workflows (fall back to `lipsync`)
     - `hero_video` — high-quality model for shots with `workflow_class: hero` or inside `planning.opening_seconds` (falls back to `lipsync` / `i2v`)
     - `broll_video` — fast or specialized model for non-singer B-roll shots (falls back to `i2v`)
     - `draft_video` — fast distilled model used when `--draft` is active
     - `motion_transfer` / `flf2v` / `dance` — optional driving-video, first/last-frame, and choreography video workflows (fall back to `i2v`)
     - `r2v` — multi-reference section storyboard montage workflow (`mvd draft-grid --mode r2v`)
     - `upscale` — optional post-review video super-resolution workflow (`mvd upscale`)
     - `plates_image` — dedicated architecture/environment model for `mvd plates` (falls back to `t2i`)
     - `skin_fix` — optional post-still skin-texture restoration pass (when `skin_fix.enabled: true`; binds `image`, `positive_prompt`, `negative_prompt`, `seed`, `width`, `height`, and optional `lora_strength`)
   - **Never put raw secrets in `.api.json` or `.bindings.json`:** use `${COMFY_*}` or `${MVD_*}` env placeholders in `defaults` or `project.yaml`.

## 4. Validate Before Spending GPU Time

Always run static + live validation before generating assets:

```bash
mvd validate --project <project_dir>
mvd llm-check --project <project_dir>
```

Confirm every workflow passes binding checks AND ComfyUI `/object_info` dependency checks (no missing node classes, checkpoints, or LoRAs). Fix any reported mismatch before continuing.

## 5. Run a 1-Shot Canary Smoke Test

Never launch a full 30–60 shot render on an untested workflow stack. Prove the entire path on **1 representative hero shot** first:

1. Prepare audio, analyze, plan, and lock your base character sheet + primary set plate (`mvd analyze`, `mvd plan`, `mvd reference generate/lock`, `mvd plates generate/lock`).
2. Render 1 still (e.g. `mvd stills --shot s001 --draft`), or generate stills for your hero shot.
3. Run the 1-shot video canary:
   ```bash
   mvd videos --canary --draft
   ```
   `--canary` automatically selects the first `LIPSYNC` close-up/medium-close shot with an approved still (falling back to the first renderable shot) and runs full generation + QC on that single clip.
4. Inspect the canary clip and QC report (`mvd qc-report`, `mvd review`). If a repeating defect appears, reject with `--remember` (`mvd reject <shot> -n "<rule>" --remember`) so the Visual Bible enforces it across the rest of the video.
5. Once the canary passes cleanly, run the full batch (`mvd run` or `mvd videos`).
