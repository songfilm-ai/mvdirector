# ComfyUI Workflows & Model Bindings

Each workflow is a pair of files in the project's `workflows/` folder:

- `<name>.api.json`: your workflow, exported from ComfyUI with **Save (API Format)**.
- `<name>.bindings.json`: maps logical parameters (`positive_prompt`, `seed`, `image`, `audio`, `num_frames`, etc.) to a node ID and input field in that export.

## Standard Workflows

| Name | Used for |
|---|---|
| `t2i` | Base character reference sheets, set plate candidates, hero prop candidates, and b-roll stills |
| `still` | Singer stills edited from a reference sheet panel, derived character/outfit sheets, derived/embedded set plates, in-place `--mask`/`--markup` still repairs, and derived prop sheets (an image-edit workflow, or a text-to-image workflow without `reference_image`) |
| `lipsync` | Image + vocal audio (or `audio_video` black-screen MP4) to video for singing shots |
| `lipsync_duet` *(optional)* | Dedicated simultaneous two-singer lip-sync workflow (e.g. a two-speaker model with `audio_2`, face-guided `mask_1`/`mask_2`, `speaker_mode`, and mod-16 `latent_width`/`latent_height`; falls back to `lipsync`) |
| `lipsync_rescue` *(optional)* | Dedicated lip-sync rescue workflow routed automatically on retry after a severe lip-sync failure (falls back to `lipsync`) |
| `i2v` | Image to video for non-singing shots and silent character turnaround reference videos |
| `plates_image` *(optional)* | Dedicated architecture/environment model used by `mvd plates generate` and `mvd plates generate --dual` (falls back to `t2i` when absent) |
| `skin_fix` *(optional)* | Post-still skin-texture restoration pass enabled when `skin_fix.enabled: true`, scaled by shot framing (`skin_fix.strength_by_framing`) |
| `hero_video` *(optional)* | Higher-quality video workflow routed automatically for shots with `workflow_class: hero` or inside `planning.opening_seconds` (falls back to `lipsync` / `i2v`) |
| `broll_video` *(optional)* | Specialized or faster video workflow routed automatically for non-singer B-roll shots (falls back to `i2v`) |
| `draft_video` *(optional)* | Fast distilled video workflow used automatically when running with `--draft` (falls back to `lipsync` / `i2v`) |
| `motion_transfer` *(optional)* | Dedicated motion-transfer workflow routed automatically when a shot supplies `driving_video` (forwards `lock_mouth` / `detect_face` and applies automatic tempo/beat retiming; falls back to `i2v` when the asset is missing) |
| `flf2v` *(optional)* | First-and-last-frame video workflow routed automatically for non-lipsync shots with `end_frame_path` (manual or auto-generated via `video.auto_generate_end_frames: true`) or non-singer `camera_path_zoom` guides (falls back to `i2v`) |
| `dance` *(optional)* | Dedicated dance/choreography video workflow routed automatically for non-lipsync `VideoRole.DANCE_SEQUENCE` shots (after `draft_video`, guarded so prompt-only shots never route to workflows requiring `driving_video` or `end_image`; falls back to `i2v`) |
| `r2v` *(optional)* | Multi-reference video model used by `mvd draft-grid --mode r2v` to render one montage clip per section from its storyboard sheet (when absent, falls back to `lipsync` if the section has lip-sync shots and `lipsync` accepts `draft_grid_image`/`reference_image`/`set_image`, otherwise `i2v` first and then `lipsync`) |
| `upscale` *(optional)* | Video upscaler used by `mvd upscale` to promote `--draft` clips to final resolution (supports `upscale.max_chunk_seconds` chunking, `upscale.trim_handles`, and dynamic `scale_multiplier`) |

`workflows/README.md` in each initialized project has the step-by-step setup and the full parameter list. When `mvd run` finishes all stills and moves to videos, it sends `POST /free` to ComfyUI to unload the image model from VRAM before loading the video model.

---

## Customizing for Any Image or Video Model (Open-Weight or Paid API Nodes)

**All image and video generation runs through ComfyUI — locally, on another computer on your home LAN/Tailscale, or on a remote cloud server.** Because `mvdirector` talks to ComfyUI purely through your exported `<name>.api.json` graph and `<name>.bindings.json` map, you can swap in **any open-weight model or any paid cloud model** (via ComfyUI Official Partner Nodes or custom API nodes such as FAL.ai / Replicate / vendor nodes) without changing Python code:

1. **Build and test the workflow in ComfyUI** (local GPU, another GPU computer on your home LAN/Tailscale, remote cloud GPU, or CPU-only ComfyUI if using cloud API nodes).
2. **Export it with Save (API Format)** into your project's `workflows/` folder.
3. **Map its inputs in `<name>.bindings.json`**. The pipeline only sends parameters you bind; unbound parameters are ignored:
   - **Workflow metadata keys:**
     - `job_timeout`: optional per-workflow timeout in seconds (overrides `comfy.job_timeout` so long video/upscale graphs do not force huge timeouts on fast still jobs).
     - `slot_priority`: reference slot ordering for multi-image editors — `"lead_first"` (default) or `"set_first"` (canvas-first editors placing `set_image` in slot 1).
     - `min_chain_steps` / `single_pass_chain`: optional `CONTINUE` latent-context chaining settings (`min_chain_steps` enforces a minimum sampling step floor when `context_video` is bound; `single_pass_chain: true` passes `skip_inline_upscale=True` when declared in `inputs`).
   - **Stills (`t2i`, `still`, `plates_image`, `skin_fix`):** `positive_prompt`, `negative_prompt`, `seed`, `width`, `height`, plus `reference_image` (and optional `reference_profile`, `reference_three_quarter`, `reference_face`, `reference_image_2`..`reference_image_7` and `reference_image_2_face`.. for multi-character/band shots — default to up to 5 simultaneous band members per frame for fast, rock-solid identity, single-row framing, and full room for set plate + props; hard ceiling is 7 simultaneous members per frame with `1536×864` automatically enforced on 6–7 person wide shots, while larger collectives cut cleanly between solos, duets, and 3–5 person subgroups; on solo shots where the workflow binds `reference_image_2` without `reference_face`, the singer's `face` panel goes into `reference_image_2`, skipped on rear-view non-lip-sync shots), `set_image` (wide room plate), `set_spot_image` (optional close-up spot plate from `mvd plates generate --dual` / `SetDesign.spot_path`), `lighting_anchor_image` (optional nearest earlier passed/approved still from the same contiguous section and setting when `planning.section_continuity_lock: true`), `grade_ref_image` (optional color-grade anchor), `prop_image`, `prop_image_2`, `previous_frame` for `reframe` shots, `sketch_image` for a shot's attached framing sketch (without it the sketch goes into `reference_image` on b-roll, or else a free `reference_image_N` slot), `mask_image` (binary white-on-black mask from `mvd repair-still --mask`, `mvd plates edit --mask`, or the Streamlit review markup tool), `markup_image` (annotated reference image from `--markup`; when unbound on `repair-still` or `plates edit`, the annotated copy is sent in place of the source image), and `lora_strength` (framing-scaled restoration strength sent to the optional `skin_fix` workflow when `skin_fix.enabled: true`).
   - **Videos (`lipsync`, `lipsync_duet`, `lipsync_rescue`, `i2v`, `hero_video`, `broll_video`, `draft_video`, `motion_transfer`, `flf2v`, `dance`, `r2v`):** `positive_prompt`, `negative_prompt`, `lyrics`, `seed`, `image`, `end_image` (optional FLF2V target frame — supplied manually via `end_frame_path`, synthesized automatically after the starting still passes when `video.auto_generate_end_frames: true`, or derived from `camera_path_zoom` on empty shots), optional R2V identity/location references (`reference_image`, `reference_profile`, `reference_three_quarter`, `reference_face`, `reference_image_2`, `reference_image_3`, …, `set_image`, `set_spot_image`, `grade_ref_image`, `prop_image`, `prop_image_2` — unused optional `LoadImage` nodes are pruned automatically per shot and `images.image_<N>` autogrow slots are compacted contiguously), `keyframe_image_1`..`keyframe_image_10` (multi-keyframe anchor slots), `audio` (on `lipsync`, or on `i2v` if listed in `required`), `audio_2`, `mask_1`, `mask_2`, `speaker_mode` (on simultaneous duet shots or when listed in `required`), `latent_width`, `latent_height` (aspect-preserving mod-16 native latent dimensions), `audio_video` (optional black-screen `.mp4` carrying the shot's audio track for video-to-video lip-sync nodes), `reference_video` and `reference_video_1`..`reference_video_N` (locked turnaround videos for single or multi-character casts), `driving_video` (optional live-action performance/motion driver video for character-swap workflows, automatically tempo-retimed and beat-aligned to the song BPM when `video.driving_video_retime: true`, forwarding `lock_mouth` and `detect_face` when bound), `context_video` (optional trailing context clip from the preceding shot on `CONTINUE` chains when `video.continue_context_seconds > 0`), `previz_video` / `previz_depth_video` (optional locked 3D camera-blocking & depth videos), `draft_grid_image` (optional section storyboard sheet from `mvd draft-grid`; on `allow_cuts` shots it falls back to a free `reference_image_N` slot), `motion_speed` (normalized motion pacing scalar), `nag_enabled` (boolean NAG switch when `profile.capabilities.supports_nag` is true), `skip_inline_upscale` (boolean bypass on `single_pass_chain` workflows), `width`, `height`, `num_frames`, `duration` (seconds), and `fps`.
   - **Upscale (`upscale`):** `video`, `width`, `height`, `scale_multiplier` (computed dynamically from source vs. target dimensions), `seed`, `fps`, `positive_prompt`, `negative_prompt`, plus optional `audio` and `image` (useful for two-stage 3D latent upscaler + 1-step tiled refine graphs that preserve skin texture and audio-locked lip-sync on 16–24 GB GPUs; see Generic Workflow Techniques below). Set `upscale.trim_handles: true` (with `upscale.trim_margin_frames`, default `3`) to trim unused head/tail handle frames before upscaling and record `AssetState.upscaled_window` for frame-exact assembly.
   - **Shot-class workflow routing (`comfy.workflows` in `project.yaml`):** Alongside the core `t2i`, `still`, `lipsync`, and `i2v` entries, you can configure optional `lipsync_duet`, `lipsync_rescue`, `hero_video`, `broll_video`, `draft_video`, `motion_transfer`, `flf2v`, `dance`, `r2v`, `upscale`, `plates_image`, and `skin_fix` workflows. Whenever configured and present on disk, `mvdirector` loads them automatically (including loading `flf2v` on stills-only runs when `video.auto_generate_end_frames: true`) and falls back cleanly to the core workflow when absent.
4. **Point `comfy.workflows` in `project.yaml`** at your new `.bindings.json` files and set the matching `video:` timing rules. Optional ComfyUI runner flags include `comfy.cache_enabled` (opt-in local render cache under `<project>/.comfy_cache`, cleared by `mvd clean`; note that replacing checkpoint weights under the same filename is not hashed), `comfy.dedup_uploads`, `comfy.sort_batch_for_cache` (enabled by default to keep text-encoder and reference caches warm), `comfy.min_free_vram_gb`, `comfy.max_prompt_chars`, and `comfy.cleanup_after_download` / `comfy.output_dir` (on by default; set `cleanup_after_download: false` to keep ComfyUI's history and outputs).
5. **Run `mvd validate`**—it checks every node ID and input field name against your `.api.json` (and probes ComfyUI's live `/object_info` when reachable to flag missing custom nodes or checkpoints).

### Reference Notation (`prose` vs `tags`)

Some multi-input video/image nodes prefer `@image1` / `@video1` handles rather than prose phrases like `"the first reference image"`. Set `comfy.reference_notation` in `project.yaml`:

- `prose` *(default)*: composes natural-language references (`"Picture 1 defines ...; Picture 2 defines ..."` on stills; `"The first attached reference image shows ..."` on motion prompts).
- `tags`: composes `@image1`, `@video1`, etc. tokens matching your bound slot order.

### Black-Screen Audio Video (`audio_video`)

For lip-sync models that ingest an audio-bearing video clip rather than a raw `.wav` file, bind `"audio_video"` in `lipsync.bindings.json`. `mvdirector` automatically wraps the shot's vocal slice into a matching black-screen `.mp4` and uploads it alongside the still.

---

## Frame and Size Grids

`mvdirector` does not know or guess which model a workflow runs. Tell it each workflow's limits
either project-wide in `project.yaml` or per workflow in the bindings `profile` block (which wins):

| Setting | `project.yaml` (`video:`) | Bindings `profile` | Meaning |
|---|---|---|---|
| Frame-count rule | `frame_multiple`, `frame_offset` | `temporal.quantizer` (`exact`, `4n+1`, `8n+1`, `17k+5`, `fixed`, `linear`) | Clips render `multiple * n + offset` frames |
| Native frame rate | `fps`, `fps_rational`, `i2v_fps` | `temporal.native_fps` | Frame rate the workflow generates at; `fps_rational` (e.g. `24000/1001` / `23.976`) locks an exact rational cinema/broadcast timebase at assembly |
| Clip length | `min_clip_seconds`, `max_clip_seconds` | `temporal.min_duration_sec`, `max_duration_sec` | Planner cut lengths and per-clip clamps |
| Coverage take cap | `multi_take_max_seconds` *(wins when set)* | `temporal.max_coverage_take_sec` *(v2.18.0, optional)* | Longest multi-take coverage take the planner emits for this profile when `video.multi_take_coverage` is on |
| Leading I2V pre-roll | `i2v_preroll_seconds` *(default `0.0`)* | Clamped to `temporal.max_duration_sec` & grid headroom | Optional extra leading seconds rendered on non-lipsync, non-audio, non-handoff, non-montage I2V shots, skipped during QC and trimmed at assembly |
| Size grid | `size_multiple` | `resolution.size_multiple` | Sizes snap to this grid within 3% of the aspect ratio |
| Size caps | — | `resolution.min_dim`, `max_short_edge`, `max_long_edge` | Requested sizes are scaled into these bounds |
| Audio front-crop | `audio_vae_offset_seconds` | `temporal.audio_vae_offset_seconds` | Shifts the audio slice to match the workflow's audio VAE |

Some workflows render at half the requested size and upscale 2x; give those
`size_multiple: 64` so a 640x360 draft becomes 576x320 instead of failing the dimension check.
Explicit `draft_width` and `draft_height` overrides are still clamped to each profile's
`resolution.max_long_edge` / `max_short_edge` bounds and snapped to `resolution.size_multiple` by
`ResolvedProfile.resolve_render_size()` (only legacy `VideoConfig.generation_size()` without a
profile uses them verbatim). `mvd setup --video-preset` offers `8n+1`, `4n+1`, and `exact` grid presets.

Other per-workflow capabilities live under `profile.capabilities`: `supports_nag` (whether
ComfySwitchNode-gated NAG may be enabled), `requires_latent_size` (bind mod-16
`latent_width`/`latent_height`), `outputs_audio`, `audio_source` (`default`, `vocals`, or `mix` —
default `"default"`, deferring to `video.lipsync_audio_source`; set `"vocals"` or `"mix"` to
override for that workflow, e.g. full-mix driven choreography), `supports_internal_cuts` (default
`false`), `max_internal_cuts_per_sec` (default `0.5`), `max_static_insert_seconds` (default `3.0`), and
`supports_camera_motion` (default `true`; set `false` on talking-head lip-sync workflows that can
only hold a fixed frame, so `LIPSYNC` shots routed there are planned as held-frame delivery and QC
waives camera-move and locomotion checks). `mvd plan` reads these capabilities straight from the
`.bindings.json` files referenced by `profiles` and `comfy.workflows` (inside `comfy.workflows_dir`
only; symlinks and files over 2 MB are skipped), so you do not have to repeat them inline in
`project.yaml`. Bundled talking-head lip-sync templates declare `supports_camera_motion: false`.

### Declarative Prompt Dialects (`profile.prompt_dialect`)

Workflow bindings can also declare a vendor-agnostic `profile.prompt_dialect` block
(`PromptDialectSpec`) so the v2.0 prompt renderer (`planning/renderer.py`) formats compiled
prompts to fit that workflow without hardcoding model quirks in core code:

| Field | Default | Meaning |
|---|---|---|
| `still_cue` / `motion_cue` | `null` | Optional concise style/delivery cue appended to rendered still or motion prompts |
| `reference_notation` | `null` | Per-workflow override for `prose` vs. `tags` (`@image1`, `@video1`) reference handles |
| `negative_style` | `"keywords"` | Negative prompt formatting: `keywords`, `sentences`, or `none` |
| `disable_negative_when_distilled` | `false` | Omit negative prompts automatically on distilled workflows |
| `max_prompt_chars` / `max_negative_chars` | `null` | Hard character caps for compiled positive and negative prompts |
| `still_word_budget` / `motion_word_budget` | `135` / `60` | Soft word-count targets enforced cleanly on sentence boundaries |
| `field_order` | `[]` | Optional still clause order (e.g. `framing`, `scene`, `character`, `setting`, `lighting`, `style`, `refs`, `cue`) |
| `frame_suffix` | `null` | Optional framing suffix template supporting `{aspect}` |
| `suppress_no_text_when_diegetic` | `true` | Omits `"no text overlays"` clauses when a shot specifies `diegetic_text` |
| `identity_anchor_mode` | `null` | Default identity-anchor density when a character reference sheet is attached. When unset, character-referenced shots use `minimal` (since v2.19.0) and shots without a character reference use `full`; `ShotSpec.identity_anchor_mode` overrides both |
| `weak_at` | `[]` | Declared capability weaknesses triggering clean render-time prompt degradation |
| `prompt_expansion_mode` | `null` | Optional generic prompt-expansion mode forwarded by workflow adapters |
| `drop_prompt_on_audio_lipsync` | `false` | Omit text prompt payloads on purely audio-driven lip-sync workflows |
| `append_av_lyrics_tag` | `false` | Append aligned lyric context outside prose on joint audio-video workflows |

---

## Generic Workflow Techniques

These patterns run through ComfyUI without Python changes. Pair them with `mvd validate` and
`mvd videos --canary --draft` before a full render.

- **Two-stage draft + latent refine:** render clips with `--draft` at a reduced size
  (`video.draft_width` / `draft_height` on your size grid), then promote approved shots with
  `mvd upscale` through an `upscale` workflow that binds `video`, `audio`, and the approved `image`
  still so identity and mouth shapes stay locked at full resolution. Keep
  `comfy.max_concurrency: 1` on 16–24 GB GPUs.
- **Native-resolution output:** add `"emit_native_latent": true` under a video profile's `extensions` to write clips at the workflow's native latent size (recorded as `Attempt.native_width/height`) instead of stretching them to the output size; `mvd upscale` then upscales a `scale_multiplier` workflow's source directly and skips clips that already meet the target size.
- **Chunked super-resolution & handle trimming:** set `upscale.max_chunk_seconds` so long clips are split, upscaled per chunk with source FPS and audio preserved (serialized deterministically on single-endpoint pools and parallelized across multi-GPU pools), and rejoined. Enable `upscale.trim_handles: true` (`upscale.trim_margin_frames`, default `3`) to skip upscaling unused handle frames while absorbing temporal edge artifacts. Multi-take coverage takes and intercut shots are always sliced to their used frame ranges before upscaling, whatever `trim_handles` says (v2.18.0). Prefer 2x over 4x on 12–24 GB GPUs.
- **Driving-video performance transfer & tempo retiming:** bind `driving_video` and `image` on `motion_transfer`, `hero_video`, or `lipsync` to transfer a live-action performance onto the locked character. With `video.driving_video_retime: true` (default), `mvdirector` automatically retimes and beat-aligns the driving video to the song BPM (`driving_video_min_tempo_ratio`, `driving_video_max_tempo_ratio`, `driving_video_loop_mode`, plus per-shot `driving_video_bpm`, `driving_video_beat_offset`, and `driving_video_retime`).
- **Auto 2-keyframe FLF2V end-frame generation:** set `video.auto_generate_end_frames: true` with an `flf2v` workflow (or declarative `first_last_frame` video profile) to automatically synthesize a matching target ending pose (`assets/stills/{shot_id}_end.png`) right after the starting still passes on eligible non-lipsync first/last-frame, dance, and high-drift (`video.auto_end_frame_high_drift: true`) shots, guarded by `video.end_frame_framing_parity_guard: true` (and optional `video.flf2v_static_pin_on_drift` with `flf2v_static_pin_max_share: 0.20`).
- **Fast text-to-image drafts:** a few-step distilled `t2i` workflow works well for plates and
  single-subject stills; route crowd-heavy or multi-character shots to the `still` edit workflow.

---

## Tips for Paid Cloud API Nodes in ComfyUI

- **ComfyUI is still the runner, even without a local GPU:** When your workflows use ComfyUI Partner Nodes or cloud API nodes, ComfyUI acts as a lightweight local orchestrator (`http://127.0.0.1:8188`) that uploads reference images/audio, calls the paid API, and hands the output to `mvdirector` for quality checks and assembly.
- **Never commit API keys in `.api.json`:** Configure your API key in ComfyUI's server environment / Partner Node settings, or bind an `"api_key"` input in `<name>.bindings.json` and pass it via environment variable expansion in `defaults`. Only `MVD_*` and `COMFY_*` names expand by default (export `MVD_ALLOWED_ENV_VARS=VAR1,VAR2` in your shell to allow others), so a project file you did not write can never read your other secrets:
  ```json
  "inputs": {
    "api_key": [{"node": "10", "field": "api_key"}]
  },
  "defaults": {
    "api_key": "${COMFY_PARTNER_API_KEY}"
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

## Capability-Based Multi-Model Routing Profiles

Instead of editing Python code or sending every shot through one video workflow, declare named
`profiles`, ordered `routing.rules`, `policy` constraints, and cross-profile
`retry.profile_escalations` in `project.yaml`. Each profile points at a bindings file whose
`profile` block declares its capabilities, grids, hardware resources, and optional `extensions`
metadata; routing and policy use only that metadata (and external callers can attach custom
filtering via `mvdirector.api.use_profile_filter`). `ResolvedProfile.resolve_render_size()`
enforces each profile's `resolution.max_long_edge` / `max_short_edge` bounds and `size_multiple`
grid alignment consistently across stills, videos, and draft contact-sheet QC (including when
explicit `draft_width` / `draft_height` overrides are configured). Run `mvd profiles --dir workflows` to list
every bindings file in a folder with its declared limits and hardware policy status
(`--max-vram 48gb`, `--modality video`, `--json`).

### Example Multi-Profile `project.yaml` Snippet

```yaml
profiles:
  fast_still:
    workflow: fast_still.bindings.json
  hero_flf:
    workflow: hero_flf.bindings.json
  cutaway:
    workflow: cutaway.bindings.json
  choreo:
    workflow: choreo.bindings.json
  lipsync_a:
    workflow: lipsync_a.bindings.json
  lipsync_b:
    workflow: lipsync_b.bindings.json

policy:
  max_vram_class: 48gb

routing:
  skip_lipsync_when_mouth_hidden: true
  rules:
    - modality: image
      draft: true
      profile: fast_still
    - modality: video
      roles: [first_last_hero]
      profile: hero_flf
    - modality: video
      roles: [dance_sequence]
      profile: choreo
    - modality: video
      roles: [vocal_lipsync_closeup]
      profile: lipsync_a
    - modality: video
      roles: [atmospheric_cutaway, high_energy_cut]
      profile: cutaway

retry:
  profile_escalations:
    - from_profile: lipsync_a
      on_failed_checks: [lipsync, silence_mouth_closure]
      to_profiles: [lipsync_b]
```

Implicit still escalation (since v2.20.0): when two consecutive QC-evaluated still attempts fail with the
typed `POSE_MISMATCH` defect tag and no `profile_escalations` rule matches, the runner tries another
`image` profile that has not been used in the current retry cycle, is allowed by `policy`, is not a
`draft*`, `skin_fix*`, `upscale*` or `plates*` profile, binds `reference_image` on singer shots and
also `reference_image_2` on multi-character singer stills. If none qualifies, the retry ladder repairs or
rewrites the still instead.
