# ComfyUI Workflows & Model Bindings

Each workflow is a pair of files in the project's `workflows/` folder:

- `<name>.api.json`: your workflow, exported from ComfyUI with **Save (API Format)**.
- `<name>.bindings.json`: maps logical parameters (`positive_prompt`, `seed`, `image`, `audio`, `num_frames`, etc.) to a node ID and input field in that export.

## Standard Workflows

| Name | Used for |
|---|---|
| `t2i` | Base character reference sheets, set plate candidates, hero prop candidates, and b-roll stills (e.g. Qwen-Image, MOSS-Image Turbo, Z-Image, Flux, Seedream) |
| `still` | Singer stills edited from a reference sheet panel, derived character/outfit sheets, derived/embedded set plates, in-place `--mask`/`--markup` still repairs, and derived prop sheets (e.g. Qwen-Image-Edit, Flux Redux/Kontext, Seedream Edit, or a T2I/LoRA workflow without `reference_image`) |
| `lipsync` | Image + vocal audio (or `audio_video` black-screen MP4) to video for singing shots (e.g. LTX, Wan + InfiniteTalk/LatentSync, Seedance, MiniMax H3) |
| `lipsync_duet` *(optional)* | Dedicated simultaneous two-singer lip-sync workflow (e.g. InfiniteTalk two-speaker with `audio_2`, face-guided `mask_1`/`mask_2`, `speaker_mode`, and mod-16 `latent_width`/`latent_height`; falls back to `lipsync`) |
| `lipsync_rescue` *(optional)* | Dedicated lip-sync rescue workflow routed automatically on retry after a severe lip-sync failure on LTX (falls back to `lipsync`) |
| `i2v` | Image to video for non-singing shots and silent character turnaround reference videos (e.g. LTX, Wan 2.1/2.2, Seedance, MiniMax H3, HunyuanVideo) |
| `plates_image` *(optional)* | Dedicated architecture/environment model used by `mvd plates` and `mvd plates --dual` (falls back to `t2i` when absent) |
| `skin_fix` *(optional)* | Post-still skin-texture restoration pass enabled when `skin_fix.enabled: true`, scaled by shot framing (`skin_fix.strength_by_framing`) |
| `hero_video` *(optional)* | Higher-quality video workflow routed automatically for hero/opening/close-up shots (falls back to `lipsync` / `i2v`) |
| `broll_video` *(optional)* | Specialized or faster video workflow routed automatically for non-singer B-roll shots (falls back to `i2v`) |
| `draft_video` *(optional)* | Fast distilled video workflow used automatically when running with `--draft` (falls back to `lipsync` / `i2v`) |
| `r2v` *(optional)* | Multi-reference video model used by `mvd draft-grid --mode r2v` to render one montage clip per section from its storyboard sheet (falls back to `lipsync`, then `i2v`, when absent) |
| `upscale` *(optional)* | Video upscaler used by `mvd upscale` to promote `--draft` clips to final resolution (supports `upscale.max_chunk_seconds` chunking) |

`workflows/README.md` in each initialized project has the step-by-step setup and the full parameter list. When `mvd run` finishes all stills and moves to videos, it sends `POST /free` to ComfyUI to unload the image model from VRAM before loading the video model.

---

## Customizing for Any Image or Video Model (Open-Weight or Paid API Nodes)

**All image and video generation runs through ComfyUI — locally, on another computer on your home LAN/Tailscale, or on a remote cloud server.** Because `mvdirector` talks to ComfyUI purely through your exported `<name>.api.json` graph and `<name>.bindings.json` map, you can swap in **any open-weight model or any paid cloud model** (via ComfyUI Official Partner Nodes or custom API nodes such as FAL.ai / Replicate / vendor nodes) without changing Python code:

1. **Build and test the workflow in ComfyUI** (local GPU, another GPU computer on your home LAN/Tailscale, remote cloud GPU, or CPU-only ComfyUI if using cloud API nodes).
2. **Export it with Save (API Format)** into your project's `workflows/` folder.
3. **Map its inputs in `<name>.bindings.json`**. The pipeline only sends parameters you bind; unbound parameters are ignored:
   - **Workflow metadata keys:**
     - `job_timeout`: optional per-workflow timeout in seconds (overrides `comfy.job_timeout` so long video/upscale graphs do not force huge timeouts on fast still jobs).
     - `slot_priority`: optional ordered list of reference parameter names declaring which conditioning slots win when a model enforces a hard reference cap.
   - **Stills (`t2i`, `still`, `plates_image`, `skin_fix`):** `positive_prompt`, `negative_prompt`, `seed`, `width`, `height`, plus `reference_image` (and optional `reference_profile`, `reference_three_quarter`, `reference_face`, `reference_image_2`..`reference_image_7` for multi-character/band shots — default to up to 5 simultaneous band members per frame for fast, rock-solid identity, single-row framing, and full room for set plate + props; hard ceiling is 7 simultaneous members per frame with `1536×864` automatically enforced on 6–7 person wide shots, while larger collectives cut cleanly between solos, duets, and 3–5 person subgroups; on solo shots where the workflow binds `reference_image_2` without `reference_face`, the singer's `face` panel goes into `reference_image_2`, skipped on rear-view non-lip-sync shots), `set_image` (wide room plate), `set_spot_image` (optional close-up spot plate from `mvd plates generate --dual` / `SetDesign.spot_path`), `grade_ref_image` (optional color-grade anchor), `prop_image`, `prop_image_2`, `previous_frame` for `reframe` shots, `sketch_image` for a shot's attached framing sketch (without it the sketch goes into `reference_image` on b-roll, or else a free `reference_image_N` slot), `mask_image` (binary white-on-black mask from `mvd repair-still --mask` or the Streamlit review markup tool), and `skin_fix` (framing-scaled restoration strength when `skin_fix.enabled: true`).
   - **Videos (`lipsync`, `lipsync_duet`, `lipsync_rescue`, `i2v`, `hero_video`, `broll_video`, `draft_video`, `r2v`):** `positive_prompt`, `negative_prompt`, `lyrics`, `seed`, `image`, `end_image` (optional FLF2V target frame or `camera_path_zoom` crop guide on empty shots), optional R2V identity/location references (`reference_image`, `reference_profile`, `reference_three_quarter`, `reference_face`, `reference_image_2`, `reference_image_3`, …, `set_image`, `set_spot_image`, `grade_ref_image`, `prop_image`, `prop_image_2` — unused optional `LoadImage` nodes are pruned automatically per shot and `images.image_<N>` autogrow slots are compacted contiguously), `keyframe_image_1`..`keyframe_image_10` (multi-keyframe anchor slots), `audio` (on `lipsync`, or on `i2v` if listed in `required`), `audio_2`, `mask_1`, `mask_2`, `speaker_mode` (on simultaneous duet shots or when listed in `required`), `latent_width`, `latent_height` (aspect-preserving mod-16 native latent dimensions), `audio_video` (optional black-screen `.mp4` carrying the shot's audio track for video-to-video lip-sync nodes such as Seedance), `reference_video` and `reference_video_1`..`reference_video_N` (locked turnaround videos for single or multi-character casts), `driving_video` (optional 24fps live-action performance/motion driver video for character-swap workflows), `context_video` (optional trailing context clip from the preceding shot on `CONTINUE` chains when `video.continue_context_seconds > 0`), `previz_video` / `previz_depth_video` (optional locked 3D camera-blocking & depth videos), `draft_grid_image` (optional section storyboard sheet from `mvd draft-grid`; on `allow_cuts` shots it falls back to a free `reference_image_N` slot), `motion_speed` (normalized motion pacing scalar), `width`, `height`, `num_frames`, `duration` (seconds), and `fps`.
   - **Upscale (`upscale`):** `video`, `width`, `height`, `seed`, `fps`, `positive_prompt`, `negative_prompt`, plus optional `audio` and `image` (useful for two-stage 3D latent upscaler + 1-step tiled refine graphs that preserve skin texture and audio-locked lip-sync on 16–24 GB GPUs; see `latent_refine_upscale.bindings.json` and Relay VSR 2× below).
   - **Shot-class workflow routing (`comfy.workflows` in `project.yaml`):** Alongside the core `t2i`, `still`, `lipsync`, and `i2v` entries, you can configure optional `lipsync_duet`, `lipsync_rescue`, `hero_video`, `broll_video`, `draft_video`, `plates_image`, and `skin_fix` workflows. Whenever configured and present on disk, `mvdirector` loads them automatically and falls back cleanly to the core workflow when absent.
4. **Point `comfy.workflows` in `project.yaml`** at your new `.bindings.json` files and set the matching `video:` timing rules. Optional ComfyUI runner flags include `comfy.cache_enabled` (opt-in local render cache under `<project>/.comfy_cache`, cleared by `mvd clean`; note that replacing checkpoint weights under the same filename is not hashed), `comfy.dedup_uploads`, `comfy.sort_batch_for_cache`, `comfy.min_free_vram_gb`, `comfy.max_prompt_chars`, and `comfy.cleanup_after_download` / `comfy.output_dir` (on by default; set `cleanup_after_download: false` to keep ComfyUI's history and outputs).
5. **Run `mvd validate`**—it checks every node ID and input field name against your `.api.json` (and probes ComfyUI's live `/object_info` when reachable to flag missing custom nodes or checkpoints).

### Reference Notation (`prose` vs `tags`)

Some multi-input video/image nodes (such as Seedance / Omni-Reference workflows) prefer `@image1` / `@video1` handles rather than prose phrases like `"the first reference image"`. Set `comfy.reference_notation` in `project.yaml`:

- `prose` *(default)*: composes natural-language references (`"Matching the character in the reference image..."`).
- `tags`: composes `@image1`, `@video1`, etc. tokens matching your bound slot order.

### Black-Screen Audio Video (`audio_video`)

For lip-sync models that ingest an audio-bearing video clip rather than a raw `.wav` file, bind `"audio_video"` in `lipsync.bindings.json` (for example using the starter `seedance_lipsync.bindings.json` template). `mvdirector` automatically wraps the shot's vocal slice into a matching black-screen `.mp4` and uploads it alongside the still.

---

## Model-Family Settings Reference

`video.size_multiple` is the grid your model renders on. LTX halves the size, snaps it to 32 and upscales 2x, so a 640x360 draft comes back as 640x320 and fails the dimension check. With `size_multiple: 64` the default draft becomes 576x320 and the full size 1280x704, both within the 3% aspect tolerance. Sizes you set in `draft_width` and `draft_height` are used as written.

| Model family (in ComfyUI) | `video:` settings in `project.yaml` | Workflow & binding notes |
|---|---|---|
| **LTX-2 / LTX-2.3 / LTX-2.5** (open-weight default) | `frame_multiple: 8`, `frame_offset: 1`, `size_multiple: 64`, `cut_mode: bars`, `max_clip_seconds: 8.0` | Bind `num_frames` ($8n + 1$) or `duration` (`i2v` works cleanly; for tight singing `lipsync`, pair with a LatentSync pass or use InfiniteTalk below). |
| **Wan 2.1 + InfiniteTalk** (Apache-2.0 singing lip-sync) | `frame_multiple: 4`, `frame_offset: 1`, `cut_mode: bars`, `max_clip_seconds: 8.0` | Point `comfy.workflows.lipsync` at `infinitetalk_lipsync.bindings.json` (start from ComfyUI's `wan2_1_infinitetalk_music` template and bind `fps` to 24). Settings that mattered in a real run: `size_multiple: 64`; `motion_frame: 25` with `colormatch: mkl` stopped the camera pulling back and forth at the 81-frame window boundaries; the template's `AudioSeparation` node downloads its model at run time and fails offline, so wire its audio input straight to the vocal audio node; the single-speaker model drives one voice per clip, so a duet shot where singers alternate needs one clip per singer (or a performance shot). |
| **I2V + LatentSync 1.6** (two-stage mouth dub) | Match your base I2V model (`8n+1` for LTX, `4n+1` for Wan) | Point `comfy.workflows.lipsync` at `latentsync_lipsync.bindings.json` to keep base I2V motion while re-dubbing the mouth from `audio` (weights are OpenRAIL++ — review its use-case restrictions before commercial use). |
| **Wan 2.1 / 2.2, HunyuanVideo** (open-weight I2V) | `frame_multiple: 4`, `frame_offset: 1`, `cut_mode: bars`, `max_clip_seconds: 5.0` | Bind `num_frames` ($4n + 1$). In `lipsync`, chain I2V into an audio lip-sync node (InfiniteTalk / Sonic / LatentSync / FantasyTalking). |
| **MOSS** (open-weight audio/lyric video) | `frame_multiple: 4` (or `1`), `frame_offset: 1` (or `0`), `cut_mode: bars` | Bind `image`, `audio`, `positive_prompt`, and optionally `lyrics` in `lipsync.bindings.json`. |
| **Krea / Z-Image / Flux / SDXL** (open-weight or API stills) | Any video settings above | For `t2i` + edit (Flux Kontext/Redux, Qwen-Edit), bind `reference_image` on `still`. For T2I-only or character LoRA workflows without an edit input, omit `reference_image` from `still.bindings.json`. |
| **Nano Banana / Grok / Seedream** (paid image API nodes in ComfyUI) | Any video settings above | Place the image/edit node in ComfyUI between `LoadImage` and `SaveImage`. Bind `positive_prompt`, `reference_image` (for multi-turn character/outfit edits), and `seed`. |
| **Seedance** (paid audio-driven video API node) | `frame_multiple: 1`, `frame_offset: 0`, `cut_mode: bars`, `max_clip_seconds: 10.0` (or `15.0`) | Point `comfy.workflows.lipsync` at `seedance_lipsync.bindings.json` to send `audio_video` (black-screen `.mp4`), `reference_video`, `previz_video`, and `lyrics`, and set `comfy.reference_notation: tags` if your node expects `@image1`/`@video1` handles. |
| **Kling / Runway** (paid I2V API nodes in ComfyUI) | `frame_multiple: 1`, `frame_offset: 0`, `cut_mode: bars`, `max_clip_seconds: 5.0` or `10.0` | Bind `image`, `positive_prompt`, `seed`, and `duration` (or `num_frames`). For lip-sync, chain the I2V node into a ComfyUI lip-sync node (or use the vendor's lip-sync node). |
| **P-H3 / MiniMax H3** (hosted API or commercially licensed open weights in ComfyUI) | `frame_multiple: 1`, `frame_offset: 0`, `cut_mode: phrases`, `min_clip_seconds: 5.0`, `max_clip_seconds: 15.0` | Start from `r2v_audiolock_lipsync.bindings.json` to bind `duration`, `image`, isolated vocal `audio` (for Audio-Lock nodes), and optional R2V `reference_image` / `set_image` slots. Pair `--draft` + `latent_refine_upscale.bindings.json` for two-stage 1080p tiled latent refinement. *Licensing note:* the free MiniMax H3 Community License excludes self-hosting in the US, EU, UK, and South Korea; use MiniMax's hosted API or obtain a commercial license in those regions. |

---

## Local & Cloudless Workflow Recipes

The four recipes below run natively through ComfyUI without modifying Python code. Pair them with `mvd validate` and `mvd videos --canary --draft` before committing to a full song render.

### 1. Audio-Lock 16 GB 1080p MV (Two-Stage Draft + Tiled Latent Refine)

- **VRAM footprint:** ~14–16 GB VRAM (RTX 4070 Ti Super / 4080 / 5070 Ti or 24 GB+ GPU).
- **How it works:**
  1. **Stage 1 (`--draft`):** Generate audio-locked lip-sync clips at half resolution (`video.draft_width: 960`, `video.draft_height: 544`, `video.size_multiple: 64`) using `draft_video` or `lipsync` with `audio` bound to the isolated vocal stem.
  2. **Stage 2 (`mvd upscale`):** Run a 2× 3D latent upscaler chained into a **1-step tiled DMD refiner** (`workflows/latent_refine_upscale.bindings.json`), feeding `video`, `audio`, and optionally the shot's approved `image` still so skin pores, teeth, and mouth shapes stay locked to the audio at 1080p without OOMing a 16 GB card.
- **Example `upscale` bindings:**
  ```json
  {
    "workflow": "audiolock_latent_refine_upscale.api.json",
    "output": { "node": "42", "field": "videos" },
    "job_timeout": 900,
    "inputs": {
      "video": [{ "node": "10", "field": "video" }],
      "audio": [{ "node": "11", "field": "audio" }],
      "image": [{ "node": "12", "field": "image" }],
      "positive_prompt": [{ "node": "15", "field": "text" }],
      "width": [{ "node": "20", "field": "width" }],
      "height": [{ "node": "20", "field": "height" }],
      "seed": [{ "node": "30", "field": "noise_seed" }],
      "fps": [{ "node": "42", "field": "frame_rate" }]
    }
  }
  ```
- **Guardrails & Licensing:** Keep `comfy.max_concurrency: 1` and `video.audio_vae_offset_seconds` calibrated to your VAE (`0.046` for LTX-2.3/2.5; `0.0125` for MiniMax H3). **Regional licensing note:** if using MiniMax H3 local weights for Audio-Lock, the free MiniMax H3 Community License **excludes self-hosting in the US, EU, UK, and South Korea** — use MiniMax's hosted API or obtain a commercial license in those jurisdictions.

### 2. MOSS-Image Turbo (8 GB VRAM, Apache-2.0 Stills & Signage)

- **VRAM footprint:** ~8 GB VRAM (RTX 3060/4060/4070 or 16 GB Apple Silicon), commercially permissive **Apache-2.0** weights.
- **How it works:** Fast **8-step, CFG 1.0** distilled text-to-image workflow for `t2i` and `plates_image`. Excels at crisp typography and bilingual CJK/English diegetic signage when text is wrapped in double quotes (e.g. `neon alley sign reading "MIDNIGHT 深夜"`).
- **Example `t2i` / `plates_image` bindings:**
  ```json
  {
    "workflow": "moss_image_turbo.api.json",
    "output": { "node": "9", "field": "images" },
    "job_timeout": 180,
    "inputs": {
      "positive_prompt": [{ "node": "6", "field": "text" }],
      "width": [{ "node": "5", "field": "width" }],
      "height": [{ "node": "5", "field": "height" }],
      "seed": [{ "node": "3", "field": "seed" }]
    },
    "defaults": {
      "steps": 8,
      "cfg": 1.0
    }
  }
  ```
- **Guardrails & Caveats:**
  - Always wrap intentional diegetic CJK or English signage text in `"double quotes"` inside `still_prompt` (automatic in `mvdirector` planner prompts).
  - Strong on single-subject portraits, hero props, and architectural set plates (`plates_image`); **avoid dense multi-person background crowds** on 8-step CFG-1 models, where distant faces soften or clone — route crowd-heavy or multi-character edit shots to `still` (e.g. Qwen-Image-Edit) or simplify crowd staging.

### 3. Relay VSR 2× (Chunked Video Super-Resolution)

- **VRAM footprint:** ~10–16 GB VRAM at **2×** scale (`1280x720` or `960x544` -> `1920x1080`).
- **How it works:** Dedicated `upscale` workflow running Relay VSR at **2×** with `upscale.max_chunk_seconds: 10` in `project.yaml`. `mvdirector` automatically splits clips longer than 10 seconds into chunks, upscales each chunk cleanly, preserves exact source FPS and audio synchronization, and rejoins them.
- **Example `project.yaml` + `upscale` bindings:**
  ```yaml
  upscale:
    max_chunk_seconds: 10
  comfy:
    workflows:
      upscale: relay_vsr_2x.bindings.json
  ```
  ```json
  {
    "workflow": "relay_vsr_2x.api.json",
    "output": { "node": "18", "field": "videos" },
    "job_timeout": 600,
    "inputs": {
      "video": [{ "node": "2", "field": "video" }],
      "width": [{ "node": "8", "field": "width" }],
      "height": [{ "node": "8", "field": "height" }],
      "fps": [{ "node": "18", "field": "frame_rate" }],
      "seed": [{ "node": "12", "field": "seed" }]
    }
  }
  ```
- **Guardrails:** **Always use 2× (never 4×) on 12–24 GB GPUs** — 4× spatial tensors quadruple peak VRAM and trigger OOM kills on long clips. Keep `upscale.max_chunk_seconds: 10` so long phrase-mode takes stay within VRAM limits without audio drift or FPS changes.

### 4. Viggle Remake 24fps Character Swap (Live-Action Performance Capture)

- **VRAM footprint:** ~16–24 GB VRAM (or hosted ComfyUI API node).
- **How it works:** Combines a **24fps live-action source video** (`driving_video`) with **1 edited hero keyframe** (`image`) to transfer authentic human performance capture — including tight natural lip-sync, micro-expressions, and complex multi-character dance choreography — onto your locked MV character and set.
- **Example `hero_video` / `lipsync` bindings:**
  ```json
  {
    "workflow": "viggle_remake_24fps.api.json",
    "output": { "node": "30", "field": "videos" },
    "job_timeout": 900,
    "slot_priority": ["image", "driving_video", "reference_image", "set_image"],
    "inputs": {
      "image": [{ "node": "10", "field": "image" }],
      "driving_video": [{ "node": "11", "field": "video" }],
      "positive_prompt": [{ "node": "14", "field": "text" }],
      "width": [{ "node": "20", "field": "width" }],
      "height": [{ "node": "20", "field": "height" }],
      "fps": [{ "node": "30", "field": "frame_rate" }],
      "seed": [{ "node": "22", "field": "seed" }]
    }
  }
  ```
- **Guardrails:** Conform your source performance footage to **24fps** (`video.fps: 24`) and match the initial pose/framing of the edited hero keyframe (`image`) to frame 0 of `driving_video` so limbs and faces lock cleanly on frame 1 without pop-in. Use `mvd repair-still --mask ... --markup ...` to polish the hero keyframe before running the swap.

---

## Tips for Paid Cloud API Nodes in ComfyUI

- **ComfyUI is still the runner, even without a local GPU:** When your workflows use ComfyUI Partner Nodes or cloud API nodes, ComfyUI acts as a lightweight local orchestrator (`http://127.0.0.1:8188`) that uploads reference images/audio, calls the paid API, and hands the output to `mvdirector` for quality checks and assembly.
- **Never commit API keys in `.api.json`:** Configure your API key in ComfyUI's server environment / Partner Node settings, or bind an `"api_key"` input in `<name>.bindings.json` and pass it via environment variable expansion in `defaults`. Only `MVD_*` and `COMFY_*` names expand by default (export `MVD_ALLOWED_ENV_VARS=VAR1,VAR2` in your shell to allow others), so a project file you did not write can never read your other secrets:
  ```json
  "inputs": {
    "api_key": [{"node": "10", "field": "api_key"}]
  },
  "defaults": {
    "api_key": "${COMFY_SEEDANCE_API_KEY}"
  }
  ```
- **Cap retries and preview in Draft Mode to control spend:** Every failed QC check triggers a regeneration attempt. When using paid per-generation nodes, lower `retry.max_attempts` (e.g. `2`) and `retry.max_generations_per_run` (e.g. `40`) in `project.yaml`, test on two shots first with `mvd run --shot s001 --shot s002`, or render low-resolution previews with `--draft` before promoting winners with `mvd upscale`.

---

## ComfyUI Version Compatibility

`mvdirector` is designed to stay **ComfyUI version-agnostic** across older and newer releases, whether ComfyUI runs locally, on another computer on your home network, or on a cloud server:

- **No hardcoded node IDs, model names, or ComfyUI version checks:** Every workflow is exported from *your* ComfyUI installation (`Save (API Format)`) and wired via `<name>.bindings.json`. When ComfyUI or a custom node pack renames a node class or input field, you only update your exported graph and binding entry — never `mvdirector` code.
- **Core stable HTTP API only:** Generation uses ComfyUI's long-standing HTTP endpoints (`GET /system_stats`, `POST /upload/image`, `POST /prompt`, `GET /history/{prompt_id}`, `GET /view`). Polling `/history` avoids WebSocket protocol/proxy incompatibilities across local, LAN, and cloud reverse proxies.
- **Graceful degradation for optional endpoints:**
  - `POST /free` (unloading models between stills and videos) ignores HTTP errors or unreachable responses on older ComfyUI builds or locked-down proxies.
  - `GET /object_info` (live node/checkpoint pre-flight checks in `mvd validate`) handles both classic ComfyUI V1 combo lists (`[["opt1", ...], {...}]`) and newer V3 `COMBO` schemas (`["COMBO", {"options": [...]}]`), and is skipped cleanly if the server does not expose `/object_info`.
  - `HEAD /view` (when `comfy.dedup_uploads: true`) falls back to `POST /upload/image` if an older server or proxy returns `404`/`405`.
  - `partial_execution_targets` is never sent in `POST /prompt` unless explicitly requested, keeping payloads compatible with older ComfyUI servers.
- **Flexible output and UI-format handling:** `_pick_output` scans all output lists on the bound node (`images`, `gifs`, `videos`, `audio`, etc.) by file extension rather than hardcoding a single output key, and `convert_ui_workflow` handles both classic LiteGraph list links/widgets and newer dict-shaped links/widgets and `control_after_generate` metadata.
- **Docker builds:** The `COMFYUI_REF` build arg in `docker/Dockerfile.comfy` and `docker/Dockerfile.allinone` only pins a tested tag for reproducible container builds — override it with `--build-arg COMFYUI_REF=<tag>` or connect to any existing ComfyUI installation directly via `comfy.base_url`.

---

## Capability-Based Multi-Model Routing Profiles (Phase 3)

Instead of editing Python code or cramming every shot through one video model, you can declare named `profiles`, ordered `routing.rules`, `policy` constraints, and cross-profile `retry.profile_escalations` in `project.yaml`. Run `mvd profiles` (or `mvd profiles --commercial-only --territory US`) to inspect all bundled starter profiles, frame quantizers, VRAM tiers, and licensing status.

| Profile ID | Modality | Temporal / Resolution | VRAM | License & Policy Notes |
| --- | --- | --- | --- | --- |
| `ltx25_first_last_hero` | Video | `8n+1` @ 24 fps, mod-64 | 48 GB | LTX-2 Community (commercial-safe under \$10M ARR) |
| `wan22_cutaway` | Video | `4n+1` @ 24 fps, silent | 48 GB | Apache-2.0 |
| `wan_dancer_choreo` | Video | `4n+1` @ 30 fps, full-mix driven, silent | 80 GB | Apache-2.0 (routed to 80 GB workers; conformed in assembly) |
| `wan21_infinitetalk_lipsync` | Video | `4n+1` @ 24 fps, vocal stem | 48 GB | Apache-2.0 |
| `longcat_avatar_lipsync` | Video | `4n+1` @ 24 fps, 8-step, `audio_cfg: 4.0` | 48 GB | MIT (A/B lip-sync challenger to InfiniteTalk) |
| `minimax_h3_ref2va` | Video | `17k+5` @ 24 fps, 768×1344 max, mod-32 | 48 GB | MiniMax H3 Community (**blocked by default**; excludes US/EU/GB/KR) |
| `zimage_draft` | Image | `exact`, 8-step | 24 GB | Apache-2.0 (`--draft` previews) |
| `anima_illustrated` | Image | `exact`, mod-32 (`3:4` & `16:9` presets) | 24 GB | CircleStone Non-Commercial (`mvdirector` personal/NC only) |
| `moss_image_edit` | Image | `exact`, mod-32, multi-ref edit | 24 GB | Apache-2.0 base + GPLv3 community Edit LoRA (not commercial-safe by default) |
| `krea2_look` | Image | `exact`, 8-step Turbo, mod-32 | 24 GB | Krea 2 Community (free under \$1M rev & 50 seats; not commercial-safe by default) |

### Example Multi-Model `project.yaml` Snippet

```yaml
profiles:
  zimage_draft:
    workflow: zimage_draft.bindings.json
  ltx25_first_last_hero:
    workflow: ltx25_first_last_hero.bindings.json
  wan22_cutaway:
    workflow: wan22_cutaway.bindings.json
  wan_dancer_choreo:
    workflow: wan_dancer_choreo.bindings.json
  wan21_infinitetalk_lipsync:
    workflow: wan21_infinitetalk_lipsync.bindings.json
  longcat_avatar_lipsync:
    workflow: longcat_avatar_lipsync.bindings.json

policy:
  commercial_only: true
  territory: US

routing:
  skip_lipsync_when_mouth_hidden: true
  rules:
    - modality: image
      draft: true
      profile: zimage_draft
    - modality: video
      roles: [first_last_hero]
      profile: ltx25_first_last_hero
    - modality: video
      roles: [dance_sequence]
      profile: wan_dancer_choreo
    - modality: video
      roles: [vocal_lipsync_closeup]
      profile: longcat_avatar_lipsync
    - modality: video
      roles: [atmospheric_cutaway, high_energy_cut]
      profile: wan22_cutaway

retry:
  profile_escalations:
    - from_profile: longcat_avatar_lipsync
      on_failed_checks: [lipsync, silence_mouth_closure]
      to_profiles: [wan21_infinitetalk_lipsync]
```
