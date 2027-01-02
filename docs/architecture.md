# Architecture, System Internals & Development

This document explains how `mvdirector` is built, how its subsystems fit together at runtime, and how to develop and extend it.

> For running the app locally (Cloudless Mode vs. Cloud Mode), see [Running Locally: Cloudless Mode & Cloud Mode](local-quickstart.md). For workflow bindings, see [ComfyUI Workflows & Model Bindings](workflows.md). For embedding `mvdirector` in another service, see [Using mvdirector as a library](library.md).

---

## 1. Layered System Architecture

Dependencies point strictly downward: entry points call `mvdirector.api`, `api.py` coordinates pipeline stages, pipeline stages call service adapters behind protocols, and the foundation layer (`models.py`, `config.py`, `project.py`, `store.py`, `errors.py`, `dotenv.py`) knows nothing about the layers above it.

```mermaid
flowchart TB
    subgraph Entry["Entry Points"]
        CLI["cli.py (mvd Typer CLI)"]
        MCP["mcp/server.py (Stdio / Streamable HTTP MCP)"]
        UI["review/app.py (Streamlit Review UI)"]
        Host["External Services / Notebooks"]
    end

    API["api.py (Public Service Layer — one function per stage)"]

    subgraph Core["Pipeline Stages"]
        Audio["audio/ (prepare, analyze, stems, lyrics, diarization, cues, broadcast_qa)"]
        Plan["planning/ (segmenter, planner, mix_planner, prompts, resolver, renderer, prompt_lint, prompt_repair, prompt_audit, glitch_guard, telemetry, coverage, wardrobe, section_lock, prop_continuity, brief, previz)"]
        Gen["generation/ (runner, preflight, reference, plates, props, previz, draft_grid, upscale)"]
        QC["qc/ (ImageQC, VideoQC, VisionJudge, faces, hands, lipsync, syncnet, color_drift, continuity, cross_shot, remote)"]
        Rev["review/policy.py + report.py + calibrate.py + cleanup.py + tuning.py"]
        Asm["assemble.py / mix_assemble.py / timeline.py / post.py (FFmpeg conform, intercut, grade, glue pass, loops, mux, timeline.json, post hooks)"]
        Bench["bench/ (planning, vision QC, lipsync, prompt lint & canary ship gate)"]
    end

    subgraph Adapters["Service Adapters & Protocols"]
        State["StateStore (LocalStateStore or DB-backed)"]
        Storage["AssetStorage (LocalAssetStorage or custom)"]
        Comfy["ComfyEndpointProvider -> ComfyClient + WorkflowTemplate + ComfyRenderCache"]
        LLM["LLMClient (Ollama / Anthropic / Gemini / OpenAI / OpenAI-Compatible)"]
        Media["media.py (ffmpeg / ffprobe wrappers)"]
        Plugins["plugins.py (qc_checks, qc_tiebreakers, audio_conditioners, pacing, clip_selectors, post_assemble)"]
    end

    subgraph Foundation["Foundation Layer"]
        Models["models.py (Analysis, Manifest, Shot, Attempt — Pydantic v2)"]
        Config["config.py + dotenv.py (project.yaml + 0600 project .env)"]
        Proj["project.py (workspace paths + root containment)"]
        Errors["errors.py (MVDError hierarchy)"]
    end

    CLI & MCP & Host --> API
    UI --> Rev & Proj
    API --> Audio & Plan & Gen & Rev & Asm
    Bench --> Plan & QC & LLM
    Gen --> QC
    API & Gen --> State & Storage & Comfy
    Plan & QC --> LLM
    Audio & Gen & Asm --> Media
    Plan & QC & Asm --> Plugins
    Adapters --> Foundation
```

---

## 2. End-to-End Data & Control Flow

Every stage is stateless between CLI invocations: it opens the project folder, reads `analysis.json` and/or `manifest.json`, performs one unit of work, and atomically writes the updated state back to disk.

```mermaid
flowchart LR
    Inputs["inputs/\nmix.wav, vocals.wav,\nlyrics.txt, style.md"] --> Prep["mvd prepare / brief\n(Demucs, Whisper, LLM)"]
    Prep --> Analyze["mvd analyze\n(librosa, Whisper, diarization,\nTrackProfile, broadcast_qa)"]
    Analyze --> AJSON[("analysis.json")]
    AJSON --> Plan["mvd plan\n(segmenter + Visual Bible\n+ batched shot direction)"]
    Plan --> MJSON[("manifest.json")]
    MJSON --> Pre["Pre-Production Assets\nreference sheets, set plates,\nhero props, previz, sketches"]
    Pre --> AssetsPre[("assets/\nreference/, plates/,\nprops/, previz/")]
    AssetsPre & MJSON --> Runner["ShotRunner (mvd stills / videos / run)\nPreflight -> DAG Ready-Queue\n-> ComfyUI -> Parallel QC -> Retry"]
    Runner <--> ComfySrv["ComfyUI Server\n(Local, LAN, or Cloud)"]
    Runner <--> LLMSrv["LLM Provider(s)\n(Planner / Vision QC / Audio)"]
    Runner --> AssetsGen[("assets/\naudio_slices/, stills/, videos/")]
    Runner --> MJSON
    MJSON & AssetsGen --> Review["mvd review / approve / reject\n(light or strict queue)"]
    Review --> Upscale["mvd upscale (optional)"]
    Upscale --> Asm["mvd assemble\n(FFmpeg trim, intercut,\ngrade, mux / mix loops)"]
    Asm --> Out["output/<title>.mp4"]
```

---

## 3. How the Subsystems Fit Together

### 3.1 State, Persistence, Locking & Security (`models.py`, `project.py`, `store.py`, `dotenv.py`)

- **Two persisted state files:** `analysis.json` (`Analysis`) stores deterministic audio measurements (tempo, beats, bars, loudness, `musical_features`, `vocal_windows`, `vocal_turns`, `polyphonic_windows`, aligned lyrics, `track_profile`, `broadcast_qa`, `stem_autopsy`), with a `blind_gut_profile.json` sidecar written beside it. `manifest.json` (`Manifest`) stores the `VisualBible`, `characters`, locked reference sheets/plates/props, and the ordered `shots` list with every `Attempt`, `QCReport`, and `Review` decision.
- **Strict Pydantic models & schema migrations:** Every model uses `extra="forbid"` and `allow_inf_nan=False`. `MANIFEST_SCHEMA_VERSION = 2` (Manifest Schema v2, with `SUPPORTED_MANIFEST_SCHEMA_VERSIONS = (1, 2)` keeping v1 manifests readable through the legacy fallback path) guards compatibility; breaking changes add `mode="before"` migration validators so existing projects upgrade cleanly in memory.
- **Single-writer lock & atomic writes:** `mvd analyze`, `Project.edit_manifest()`, and generation runs acquire a lock through `StateStore` (`LocalStateStore` uses `.run.lock` with PID-based stale-lock cleanup on dead local processes). Every write goes through `atomic_write()` (temp file + `os.replace`) so an interrupted run never corrupts `analysis.json` or `manifest.json`.
- **Storage hooks:** `AssetStorage.pull()` runs before opening workspace files on read/write stages, and `AssetStorage.push()` runs before every manifest save so external storage never lags behind persisted state.
- **Security boundaries:**
  - All paths resolved via `Project` and workflow bindings enforce strict containment inside the project root (`..` traversal and symlink escapes raise `ConfigError`).
  - Shot, wardrobe, character, and plugin IDs are validated against strict allowlist regexes (`SAFE_ID`).
  - `dotenv.py` reads `<project>/.env` per project **without mutating `os.environ`** (preventing secret leakage across projects in long-lived `mvd mcp` servers). Shell env vars always take precedence over `.env`, only allowlisted keys (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `COMFY_*`, safe `MVD_*`) are accepted, and `mvd setup` writes `.env` atomically with `0600` permissions and adds it to `.gitignore`.

### 3.2 Audio Analysis, Diarization & Auto-Tuning (`audio/`, `tuning.py`)

- **`mvd prepare` (`audio/prepare.py`):** Accepts a single `.mp3`/`.wav`, transcodes `inputs/mix.wav`, separates `inputs/vocals.wav` (and optional drums) via Demucs (`audio/stems.py`), transcribes via `faster-whisper` (`audio/lyrics.py`, with Silero VAD filtering and `filter_hallucinated_segments` to drop ghost, low-confidence and decoding-loop segments), and drafts `[Section]`-tagged `lyrics.txt` and `style.md`.
- **`mvd analyze` (`audio/analysis.py`):** Extracts beats, bars, per-bar loudness, structural energy landmarks (`audio/cues.py`), key/Camelot & acoustic `musical_features`, Whisper-refined `vocal_windows`, multi-singer `vocal_turns` (`voice_1`, `voice_2`, `both`), single-pass `polyphonic_windows` (overlapping-voice intervals with unison/octave rejection and adaptive single-singer baseline protection), pre-spend alignment warnings (`audio/alignment_qa.py`), ITU-R BS.1770-4 loudness/True Peak diagnostics (`audio/broadcast_qa.py`), Stage 1 Blind Gut Pass (`audio/blind_gut.py` -> `blind_gut_profile.json`), and Isolated Stem Autopsy (`audio/stem_autopsy.py` -> `StemAutopsyReport`, with loudness-gated scream classification, tonal-voicing plosive flanks, and since v2.15.0 bleed-suppressed per-stem `stem_active_spans` for `vocals`/`drums`/`bass`/`harmony_fx` (an empty map means a legacy, unmeasured report); stems stay `float32`/`complex64`, bleed gating streams one stem's STFT at a time and `librosa.yin` runs in frame-aligned chunks to keep peak RAM low on full-length tracks). `api.analyze(..., transcriber=...)` lets a host inject its own `Transcriber` (for example a remote GPU worker) instead of the local Whisper model. The planner stores each shot's vocal delivery as `Shot.vocal_dynamics` (`delivery_regime`, `intensity`, `breath_intake`, `vulnerability_peak`) so the renderer can add energy-matched singing acting cues, also after a later switch to lip-sync, without re-analyzing audio. `models.resolve_stem_presence(analysis, start=..., end=...)` merges multi-stem packs, 2-stem (vocals + instrumental) packs, and `stem_active_spans` into track-wide or per-shot present/absent stems; stems it cannot measure stay unknown, never absent. The planner adds the track-wide constraints to the Visual Bible request and per-shot `present_stems` / `absent_stems` plus instrument-grounding rules to each shot batch, skips `drum_fill_transition` / `percussive_swell` cues on shots where drums are measured absent, and `check_stem_instrument_staging()` logs a `plan_lint` warning (report-only, never rewriting prompts) when a shot stages drums, bass, band instruments or singing that the stems say are silent. `audio/cut_features.py` measures downbeat phase, harmonic changes, build spans, and `beat_pulse` (returning `0.0` for beatless/ambient tracks so off-grid phrase-following activates).
- **Auto-tuning, genre resolution & N-language alignment (`tuning.py`, `audio/genre.py`, `audio/lyrics.py`):** Computes a `TrackProfile` using dynamic Unicode script-family detection, Han-only Chinese vs. Japanese kana detection, expanded Latin Extended-A/B stopword lexicons, abjad syllable estimation, vocal mode (register, gender, group and language cues parsed structurally in linear time since v2.16.0), audio-measured harsh/whispered vocal delivery from the vocal stem (`harsh_vocals` / `whispered_vocals`, with a clause-scoped text fallback since v2.17.0), sustained rap/fast-vocal density, drops, meter cues, and resolved song genre (`audio/genre.py`); adjusts default transcription, pacing, and `max_lipsync_share` values when `auto_tune: true` (clearing conflicting `prepare.whisper_language` locks under `whisper_multilingual=True`). `audio/lyrics.py` builds stratified 800-character Whisper vocab hints across scripts/sections and uses trigram/token pre-filtered monotonic fuzzy alignment fallback.
- **Mix Mode (`audio/tracklist.py`, `audio/mix_analysis.py`):** Parses JSON/YAML/CUE/CSV/TXT tracklists (or falls back to fixed energy-dip chapters) and computes windowed per-chapter BPM, downbeat, and energy in bounded memory. `planning/mix_planner.py` then directs one uninhabited environment per chapter; since v2.20.0 (SF-171) each loop clip gets its own motion prompt and typed `camera_move` from the theme reply's `clip_motion_prompts` / `clip_camera_moves` (with framing- and energy-aligned fallbacks), chapter sets carry their `lighting`, and `VisualBible.palette` / `lighting` summarize the chapters.

### 3.3 Planning & Multi-LLM Architecture (`planning/`, `llm/`)

- **Deterministic timing, creative LLM direction:** `planning/segmenter.py` computes bar-aligned (or phrase-aligned) shot boundaries, frame counts (`frame_multiple * n + frame_offset`), and initial `ShotType` (`lipsync` / `performance` / `broll`) purely from `analysis.json`. `planning/planner.py` then makes two kinds of LLM calls:
  1. **Visual Bible (1 call):** Produces `SongInterpretation` (including Layer 2 `SectionBeat` fields `story_function`, `entry_state`, `blocking`, `beat_progression`, and `exit_state`), `concept`, `characters` (with `invariants` and `wardrobe`), `settings` (including per-set `is_exterior` and `lighting`), `props` (with `is_plural`), `style`, `is_realistic_style`, `palette`, `lighting`, `lighting_polarity`, `negative_prompt`, `rules`, and scoped `section_rules`.
  2. **Batched Shot Direction (`llm.shots_per_request` shots per call):** Uses compact, genre-neutral system prompts with `cacheable=True` prefix blocks (placing static project context ahead of per-batch section arcs for byte-identical cross-batch prompt-cache prefixes); produces a hybrid typed `ShotSpec` (framing, camera angle, camera move, face visibility, mouth state, identity anchor mode, plus bounded scene/motion prose) alongside set, wardrobe, `still_prompt`, and `motion_prompt`, carrying the last 4 directed shots across batch boundaries for continuity and budgeting ~1 clear physical beat per 2 seconds.
- **Prompt Pipeline v2.0 compiler (`prompts.py`, `resolver.py`, `renderer.py`):** Shot still, motion, end-frame, and negative prompt compilation follows a typed three-stage **`Decide (ShotSpec) -> Resolve (resolver.py) -> Render (renderer.py)`** pipeline:
  1. **Resolve (`planning/resolver.py`):** Merges inputs into a single-source-of-truth `ResolvedShotIntent` using a Tier 1 soft priority ladder (`1 User -> 2 QC/Review -> 3 ShotSpec -> 4 Section Arc -> 5 Set -> 6 Project Rule -> 7 Genre Default -> 8 Global Default`), optional host `PromptOverlayHook` overlays, and clean `RawPromptOverride` precedence. Non-overridable **Tier 0 hard constraints** (content safety across all resolved fields, workflow capability clamps such as `supports_camera_motion: false`, and lip-sync framing/mouth floors) run last and emit structured `ClampRecord` traces for UIs and auditors. Learned org/project `RuleProposal` entries are linted via `validate_rule_proposal()` before activation.
     Since v2.20.0 the resolver also decides `ResolvedShotIntent.inhabited_background` (`resolve_inhabited_background`: an explicit `ShotSpec.inhabited_background` wins over `SetDesign.inhabited_background`, both only for planner-written prose, and the flag is suppressed on Mix Mode, `lipsync`, close-up/tight-insert, hands-only, uninhabited B-roll, OTS, receding-crowd and `expected_extra_faces: false` shots with a `ClampRecord` when a shot-level request is dropped), and strips clauses naming only uncast declared characters from solo singer `close_up` still prompts (`_strip_uncast_close_up_characters`, token-sequence matching on declared names and role aliases, with no word lists).
  2. **Render (`planning/renderer.py`):** Deterministically compiles `ResolvedShotIntent` plus declarative workflow `PromptDialectSpec` metadata (from `.bindings.json`) into clean, sentence/word-boundary budgeted, contradiction-free still, motion, end-frame, and negative prompts—stripping prose-axis trespass so prose never fights governed framing/camera axes.
- **`CompiledAttempt` single source of truth (`planning/compiled.py`):** Every attempt runs the acyclic `resolve_shot_staging -> resolve_shot_intent(..., kind, capabilities) -> render_compiled_attempt` pipeline once, producing a `CompiledAttempt` (typed staging, rendered prompts, clamp/drop report, bound props, plate choice, and a short `resolved_intent_digest`). Generation, local QC, `VisionJudge`, and the remote QC executor all read that object instead of re-deriving intent from prose; while a render is in flight it is published through the `use_active_compiled_attempt()` / `get_active_compiled_attempt()` `ContextVar` (always verify `shot_id`). Only the digest is persisted on `Attempt.resolved_intent_digest`; `(ShotSpec, prose, CompiledAttempt, first-pass QC, human approval)` tuples are appended to `assets/prompt_outcomes.jsonl` (symlink-safe, capped at 64 MiB; appends stop at the cap).
- **One-way `ShotSpec` writes (`models.update_shot_spec`):** `Shot.spec` is canonical. All edits go through `update_shot_spec(shot, **fields)`, which validates through `ShotSpec` and mirrors `still_scene` / `motion_action` / `framing` into the legacy `still_prompt` / `motion_prompt` / `framing` export fields—never the reverse, and never a compiled prompt. Legacy manifests (`spec is None`) are migrated on load by `Shot`'s `model_validator`, which also syncs `shot.framing` to the migrated framing (matching runtime `effective_shot_framing`). `scripts/check_prompt_writers.py` fails CI on any direct write to the mirrored fields outside the allow-listed writers.
- **Automated Prompt Quality Feedback & Self-Improvement Loop (`prompt_lint.py`, `prompt_repair.py`, `prompt_audit.py`, `telemetry.py`):** At the end of `mvd plan` (when `planning.auto_repair_prompts: true`), `repair_manifest_prompts()` runs a unified two-pass self-healing loop:
  - **Pass A (deterministic, zero LLM tokens):** Runs `planning/prompt_lint.py` (preferring typed `ShotSpec`/`VisualBible` invariants), enforces lip-sync vocal-coverage and stationary-motion invariants without relaxing Tier 0 rules, reconciles wardrobe mismatches, strips prose-axis trespass and grammar artifacts, deduplicates clauses/negatives on sentence boundaries, and diversifies runs of identical framing on consecutive stationary lip-sync shots.
    Since v2.20.0 (SF-170), the shared `prompt_lint` patterns behind `dangling_article`, `broken_scrubber_grammar` and `orphaned_prepositional_fragment` skip dotted abbreviations (`a.m.`, `a.k.a.`, `e.g.`, `U.S.A.`, `St.`), so repair neither flags nor mangles them, and framing trespass is stripped span by span (`_strip_framing_trespass`) together with its leading modifiers and `of` linker, leaving no orphaned "Sweeping … of" seams.
  - **Pass B (consolidated LLM repair under one shared budget):** Merges remaining error-severity lint findings, `glitch_guard.py` findings, and prose-caused `prompt_audit.py` LLM-as-parser conflicts (`planning.audit_composed_prompts: off | log | rewrite`) into a single `rewrite_flagged_shots` batch capped by `planning.llm_repair_budget`, re-lints every rewritten shot, and rolls back atomically if error count does not strictly decrease or if a Tier 0-owned field was altered.
  - **Privacy-safe telemetry (`planning/telemetry.py`):** Emits strictly typed `PromptQualityEvent` records (bounded slug/enum tokens only—never raw customer prose, lyrics, or secrets) to an optional host `PromptEventSink`.
- **Typed shot facts and continuity passes:** the shot writer reports `ShotSpec.motion_facts` (people, action zone, hands, head motion, travel, speech, complex prop timing, liquid/multi-stage motion, static prop drift, doorway parallax, mood mismatch, actor contact, state change), stamped with a hash of the prose they describe; every rewrite, repair and retry re-stamps them, and stale facts are ignored. Since v2.21.0 (SF-222), `actor_contact` and `state_change` are informational for hosts (no in-repo guard reads them), `rewrite_flagged_shots` stamps facts against the spec prose after `update_shot_spec` has cleaned it, and `shot_prose_fingerprint` replaces lone UTF-16 surrogates instead of raising. Planner passes then apply the opt-in `planning.section_continuity_lock` (`planning/section_lock.py`: one set, key light, screen side and weather per section, preserving user-owned lighting overrides), hero-prop state progression and placement continuity (`planning/prop_continuity.py`: `PropDesign.states` / `Shot.prop_states` never regress outside flashbacks; `Shot.prop_placements` carried/mounted/resting held steady within a same-set run), state-bound wardrobe accessories with transition negatives (`planning/wardrobe.py`, regex-free), opt-in palate-cleanser cutaways (`planning.palate_cleanser`) and polyphony-aware lip-sync routing (`Analysis.polyphonic_windows`).
- **Deterministic planning guards:** Code enforces `max_lipsync_share` cutaway budgeting, the optional `max_broll_share` cap on character-free cutaways (with extended `>= 15s` instrumental spans exempt from the cutaway run cap), `lipsync_widest_framing`, `wardrobe_monotonic` (with flashback backtracking), solo-vocal `planning.vocals: auto` and solo two-shot `LIPSYNC` guards, pre-thinning polyphonic solo `LIPSYNC` → mouth-locked `PERFORMANCE` routing (with single-singer stacked-vocal protection and a post-direction backstop), simultaneous duet two-shot staging, `AudioSlice.mute_spans` (silencing foreign vocals and instrumental bleed), empty-scene `performance` → `broll` conversion, global exclusions (`visual_bible.exclusions`), exterior set lighting isolation, destroyed/excluded prop dropping (`is_prop_excluded_or_destroyed`), and opt-in receding rear-crowd alignment (`ShotSpec.background_crowd_receding` gated via `allows_receding_rear_crowd`).
- **Host latency hooks (optional, model-agnostic):** `planning.shots_llm` routes shot direction to its own LLM slot; `planning.stable_batch_cache_prefix` (default `false`) keeps the per-batch planner prompt prefix byte-stable for provider prompt caching; `llm.max_retries` and `qc.vision_transient_retries` cap nested transient retries. `Project.merge_shot_updates()` delegates to an optional `StateStore.patch_shots(...)` and then `AssetStorage.push_paths(...)` so shot-scoped edits persist and upload only what changed (local stores fall back to a full save). A provider implementing `ShotAwareComfyProvider` (`lease_for_shot(project, *, shot_id, profile_id=None, vram_class="", asset_kind="")`, plus an optional duck-typed `shot_pool_limit(...)`) plus `generate(..., shot_workflow_overrides=...)` lets one DAG pass run shots on several ComfyUI pools with per-pool concurrency caps.
- **Multi-LLM & Split-LLM routing (`llm/factory.py`, `llm/base.py`):**
  - `build_llm()` instantiates any of the 5 backends (`ollama`, `anthropic`, `openai`, `gemini`, `openai_compatible`) behind the `LLMClient` protocol (`ChatBackend`).
  - Five distinct LLM slots are supported: top-level `llm` (Visual Bible, shot direction, and prompt rewrites), optional `qc.llm` (Vision QC judge; defaults to `llm`), optional `planning.audio_llm` (1-call native MP3 listen when the planner is text-only; defaults to `qc.llm` if audio-capable), optional `planning.shots_llm` (batched shot direction; defaults to `llm`), and optional `retry.llm` (retry prompt rewrites; defaults to `llm`).
  - `ChatBackend` handles provider-agnostic prompt-cache hints (`cache_system`, cacheable blocks), per-call `max_tokens` (widened for Vision QC verdicts), `reasoning_effort` hints, cross-shot JPEG image-block caching, JSON-mode negotiation (`auto`/`object`/`schema`/`off`), `<think>` block stripping, single-retry JSON self-correction, SSE streaming (`llm.stream: true` for reverse proxies), `Retry-After` backoff on transient `429`/5xx, fast-fail `LLMQuotaError` on hard billing exhaustion, and a **3-consecutive-failure circuit breaker** that disables vision checks cleanly mid-run instead of stalling.

### 3.4 ComfyUI Execution Engine (`comfy/`)

- **Model- & version-agnostic workflow binding (`comfy/workflow.py`):** Every workflow is an exported `<name>.api.json` graph paired with `<name>.bindings.json` mapping logical names (`positive_prompt`, `seed`, `image`, `audio`, `audio_video`, `num_frames`, `duration`, `reference_image`, `set_image`, `prop_image`, etc.) to `node` + `field` pairs. `convert_ui_workflow()` can also convert LiteGraph UI exports, and `ComfySwitchNode` collapsing handles optional NAG nodes (`comfy.nag_enabled`).
- **Priority-ordered N-slot binding, slot compaction, capability routing & node pruning:** For each shot, `ShotRunner` fills available reference slots in priority order (`lead > set > secondaries > props`), aligns `@imageN` handles when `comfy.reference_notation: tags`, **prunes unused optional `LoadImage` / `LoadVideo` nodes** (compacting `images.image_<N>` autogrow slots contiguously), and routes optional `lipsync_duet` (with face-guided `mask_1`/`mask_2` and mod-16 `latent_width`/`latent_height`), `lipsync_rescue`, `motion_transfer` (with `driving_retiming.py` tempo/beat alignment and `lock_mouth`/`detect_face` forwarding), `flf2v` (with opt-in `video.auto_generate_end_frames`), and `dance` workflows when configured (with required-input guards and missing-asset fallback).
- **HTTP client, cooperative cancellation & caching (`comfy/client.py`, `comfy/cache.py`, `comfy/provider.py`):**
  - Uses ComfyUI's core HTTP endpoints (`/system_stats`, `/upload/image`, `/prompt`, `/history/{id}`, `/view`) with polling instead of relying on WebSockets for job completion, ensuring reliability across local, LAN, SSH-tunnel, and cloud reverse proxies. Optional endpoints (`/free`, `/object_info`, `HEAD /view`) degrade gracefully across ComfyUI versions, and cooperative `cancel_event` cancellation interrupts active prompts (`ComfyCancelledError`) while per-job timeouts raise typed `ComfyTimeoutError`.
  - Supports opt-in content-addressed render caching (`comfy.cache_enabled` under `<project>/.comfy_cache`), SHA-256 upload deduplication (`comfy.dedup_uploads`), default batch sorting for encoder/ref cache locality (`comfy.sort_batch_for_cache: true`), VRAM pre-checks (`comfy.min_free_vram_gb`), VRAM unloading between stills and videos (`POST /free`), explicit opt-in Comfy.org API key forwarding (`comfy.api_key_comfy_org`), and post-download cleanup (`comfy.cleanup_after_download`, on by default: deletes the finished prompt's `/history` entry and, when `comfy.output_dir` is set, the downloaded file from ComfyUI's output folder).
  - `ComfyEndpointProvider.lease(project)` abstracts endpoint selection (`StaticComfyProvider` by default).

### 3.5 Generation, QC & Retry Closed Loop (`generation/runner.py`, `qc/`, `retry.py`)

```mermaid
flowchart TD
    Pre["Preflight: check_assets + LLM ping + qc_summary"] --> Waves["Schedule DAG ready-queue\n(pipelined GPU pool up to max_concurrency\n+ parallel QC pool; CONTINUE unlocks dynamically)"]
    Waves --> Stills["Phase 1: Stills\n(generate -> ImageQC -> RetryPolicy)"]
    Stills --> Free["POST /free (flush image model VRAM)"]
    Free --> Videos["Phase 2: Videos (only shots with passed/approved stills)\n(generate -> VideoQC -> RetryPolicy)"]
    Videos --> Done["Emit RunEvent stream & save manifest after every attempt"]
```

- **Preflight (`generation/preflight.py`):** Verifies locked character sheets, set plates (when `set_image` is bound), and hero props (when `prop_image` is bound) before spending GPU time; `mvd assets --lint` runs `lint_reference_coverage` (zero-LLM, over structured `focal_objects` / prop / setting / character bindings) to catch recurring unlocked or undeclared props/sets.
- **Pipelined GPU/QC, cooperative cancel & dynamic DAG parallelism:** When `comfy.max_concurrency > 1` (default `2`, `-j N`), `ShotRunner` separates GPU dispatch (`mvd-gpu` pool up to `max_concurrency`) from quality checking (`mvd-qc` pool) so GPU workers release client leases immediately after download and start the next ready shot while SyncNet, MediaPipe, and Vision QC run concurrently (with fine-grained native locks). `CONTINUE` chains unlock dynamically via a DAG ready-queue as soon as their immediate predecessor completes (only `REFRAME` chains split waves in multi-kind runs), while retries, `skin_fix`, and cutaway rescues re-queue at high priority. `RunBudget` enforces generation count, optional GPU seconds (`max_gpu_seconds_per_run`), and optional wall-clock limits (`max_wall_seconds_per_run`); `ShotRunner` separates `_abort_event` (stop new dispatches) from `_inflight_cancel_event` (interrupt active `ComfyClient.run()` jobs) so `BudgetExceeded` lets already-budgeted in-flight renders finish and persist cleanly while caller cancellation interrupts immediately.
- **Quality gates (`qc/`):**
  - `ImageQC` checks dimensions, sharpness, MediaPipe/InsightFace face presence & framing (using `effective_shot_framing`; bypassing frontal face checks on silhouettes, hands-only inserts, overhead wide shots, stylized/non-human faces verified via a cached locked-reference probe, and 0-face distant/obscured `PERFORMANCE` shots; softening borderline oversize framing (`WIDE` up to `14%`, or `22.4%` with wide context; `MEDIUM` up to `30%`; `MEDIUM_CLOSE` up to `50.4%`) when Vision QC confirms), `no_people` on b-roll, identity, and observe-first `VisionJudge` (`observed_summary`, `defect_scope` localized vs. structural, batched face identity checks, `judge_reference_sheet` cross-panel sheet audits, `vision_spec`, `vision_artifacts`, `vision_character`, optional two-pass `vision_blind_observer`, with static `PROJECT BIBLE & RULES` hoisted first for cross-shot prompt caching).
  - `VideoQC` checks dimensions, duration, temporal stability (static/jump-cut/flicker, relaxed for `allow_cuts`), face presence, advisory lip-sync (`MediaPipeMouthTracker` or `StableSyncNetScorer`, with target-face attribution metrics and a closed-mouth score cap for the scored face, skipped when the router renders a shot without vocal conditioning due to `MOUTH_HIDDEN_VIDEO_ROLES` or rear-view/silhouette prompts), identity, `join_continuity`, `beat_motion`, `motion_smoothness`, `mouth_leak`, `color_exposure_drift` (crush-to-black including low-key collapse, blowout, and color-cast pops, waived via typed `ShotSpec.lighting_change` — `darken`/`brighten`/`strobe`/`moving_source` — when `motion_matches_spec` is true, falling back only to minimal legacy darkening/brightening patterns), plugin checks, and sampled-frame `VisionJudge` (skipping leading `Attempt.preroll_seconds`, emitting `frame1_defect`, exempting Frame-1 inherited static traits (including an approved still's starting mouth posture on non-singing clips), choreography, and intentional strobe lighting while flagging mid-clip zoom drift and spontaneous surface glow; with `qc.skip_vision_on_hard_fail: true` by default, fast deterministic checks run first and short-circuit `VisionJudge` on hard failures).
  - Vision QC failure handling (`qc/common.py`): `VisionJudge` grades against the active still/motion prompt overrides plus the shot's `camera_angle` and `look_direction`. Transient `429`/`502`/`503`/`504`/timeout errors are retried with jittered backoff and never trip the judge's unavailability breaker. When the judge still cannot verify an asset, `vision_spec` hard-fails as `vision unverified: ...` (`metrics.vision_unverified`) instead of being skipped, and the retry policy never repairs, rewrites or escalates on it. Once the judge is off for the run, `ShotRunner` sends such assets to review with `exhausted_reason: vision_unverified` instead of regenerating them.
  - Direction adherence (`qc/vision.py`): the judge also returns up to four `direction_beats` (`camera_move` on video only, `primary_action`, `gaze_or_pose`, `mouth_state`, `prop_or_framing`), each `matched` / `partial` / `missed` / `reversed`. Since v2.19.0 each beat also carries a typed `severity` (`hard` / `soft`) and `present_in_frame1`. `evaluate_direction_beats` caps `vision_spec` below its hard minimum only on a `missed` or `reversed` hard beat, applies a bounded ranking penalty (0.03 per beat, at most 0.06) to soft acting beats, and waives Frame-1-inherited `gaze_or_pose` / `mouth_state` beats on approved-Frame-1 video. It records `beats_checked` and the hard-only `beats_missed` / `beats_reversed`, plus `beats_soft_*`, `beats_hard_failed` and `beats_waived_frame1`.
  - Cast parity (`qc/vision.py`, since v2.20.0): solo singer shots get a cast-parity rule that hard-fails an unrequested foreground head, extra shoulder or cloned performer (`subject_count`; frames 2..N only on approved-Frame-1 video). Shots whose compiled attempt has `inhabited_background` accept soft-focus background figures in the depth plane, and `ImageQC` skips its deterministic extra-face and B-roll `no_people` face checks for them.
  - Reference upload checks (`qc/vision.py`, `generation/reference.py`, since v2.20.0): `VisionJudge.classify_source_portrait_medium()` returns a `SourcePortraitMediumVerdict` (`photorealistic` / `stylized` / `unknown` plus confidence) used by `check_upload_style_domain_mismatch()`, and `VisionJudge.audit_post_composition_sheet()` runs the single-pass consistency check behind `audit_post_composition_reference_sheet()`. Both fail open when the judge is unavailable. Reference-sheet QC sidecars (`<image>.qc.json`, legacy `<stem>.qc.json`) are read, written and removed only as regular, non-symlinked files, and removals are mirrored to remote `AssetStorage` when it supports deletes.
  - Remote local QC (`qc/remote.py`): a host can bind a `RemoteLocalQCExecutor` with `use_remote_local_qc()` before `build_quality_gates`, which then skips loading face and lip-sync models in-process. `ImageQC`/`VideoQC` send each asset's deterministic checks, plus the live `qc_config`/`video_config`, to the executor, and still run Vision QC and retries locally. An executor that returns `None` triggers a one-time lazy load of the local backends, so the asset is graded in-process with the same checks.
  - Advisory Vision checks (`qc/common.py`, `qc/vision.py`): the same judge call also reports `trademark_bleed` (`vision_trademark`; requested marks come only from typed `diegetic_text` and bound prop names), `mirror_defects` on `mirror_staging` shots (`vision_mirror`) and `prop_drift` for hero props with plates or typed states (`vision_prop_drift`). Each is weight 0 and not hard unless `qc.trademark_bleed_hard`, `qc.mirror_qc_hard` or `qc.prop_drift_hard` is set. With `qc.salvage_by_grade`, a video whose only miss is a global exposure/white-balance mismatch (`grade_only_mismatch`) passes and is color-matched at assembly instead of rerolled.
  - Any hard-check failure rejects the attempt; otherwise the weighted average (`qc.weights`) must meet `qc.pass_score` (plus `qc.opening_threshold_margin` for shots in `planning.opening_seconds`).
- **Retry ladder & budgeted QC retries (`retry.py`):** Failure routing (structural vs. localized repair, background/camera drift, conditioning failures, model-limit early abort) reads typed `CheckResult.defect_tags`, `repair_scope` and `present_in_frame1` (since v2.17.0), not QC prose. Escalates `new_seed` → `rewrite_prompt` → `adjust_params` (e.g. higher `steps`). `rewrite_prompt` no longer rewrites raw prose: `_propose_retry_action` asks for a structured `RetryAction` (typed levers plus bounded prose) that is re-compiled through `resolve_shot_intent → render_*_prompt`, falling back to `_deterministic_retry_action`. Accepted levers are stored as a typed `AssetState.retry_override` (`RetryOverride`: `unbind_props`, `drop_plate`, `plate_angle`, `framing`, `face_visibility` for stills; `unbind_props`, `camera_move`, `flf2v_static_pin` for videos), merged additively across rounds, validated strictly at write time (`validate_retry_override_for_kind`) and warn-and-stripped on load (`sanitize_retry_override_for_kind`) so a rollback or schema widening never makes a manifest unloadable. `AssetState.reset()` clears it unless `keep_override=True`. Conditioning/structural failures pre-empt `repair_still` / `new_seed`. Relight prompts for driving-video shots live on `Shot.driving_video_prompt`, separate from retry overrides. All autonomous QC retries (including profile escalations, pre-escalation lip-sync tie-breakers via `mvdirector.qc.tiebreaker`, automatic still restarts, and lip-sync fallbacks) are gated pre-dispatch by `RetryPolicy.can_afford_qc_retry()` against `retry.max_qc_cost_per_shot_usd` using the optional host `attempt_cost_estimator` and `qc_llm_cost_estimator` hooks plus persisted `Shot.qc_retry_cost_usd` spend (marking capped assets with `exhausted_reason: qc_cost_limit` while always permitting initial renders and explicit human redos). Autonomous `rewrite_prompt` and structural QC field edits are further gated by `RetryPolicy.can_apply_structural_edit()` against per-field (`retry.max_edits_per_field`), per-shot retry (`retry.max_qc_retries_per_shot`), per-shot cost (`retry.max_qc_cost_per_shot_usd`), and anti-oscillation cycle guards (`Shot.applied_edit_fingerprints`). Supports `keep_still_on_video_fail`, `restart_still_on_character_fail`, `restart_still_on_frame1_defect` (restarting Stage 3 with a targeted `director_note` when video attempt 1 fails due to a Frame-1 defect, with `AssetState.superseded_through` preventing old clips from being re-selected), automatic conflicting/duplicated prop unbinding after 2+ still failures, severe StableSyncNet gating (`qc.video.lipsync_severe_hard_min`), `defect_scope`-aware targeted `in_place_repair` (routing structural defects including studio backdrop bleed to fresh regeneration and skipping no-op score-only repairs), transient serverless/transport timeout classification, bounded interactive redos (`retry.interactive_redo_attempts` + `AssetState.strategy_reset_through` clearing stale `param_overrides`), plateau bailout (`is_plateaued`), `lipsync_fallback`, `keep_vision_passing_lipsync`, and `smart_cutaway_rescue`. After `retry.max_identical_prompt_attempts` (default 2) failed video attempts with the same normalized motion prompt (whitespace and case ignored), the next attempt rewrites with a structural simplification instead of re-seeding.
  - Pose gravity (since v2.20.0, SF-29): `has_consecutive_pose_mismatch()` detects two consecutive QC-evaluated still failures tagged `DefectTag.POSE_MISMATCH`. `ShotRunner._available_escalation()` then picks an untried, policy-allowed, reference-capable image profile even without a `retry.profile_escalations` rule, and `RetryPolicy` otherwise falls back to one `repair_still` with `POSE_GRAVITY_REPAIR_INSTRUCTION` or a structural `rewrite_prompt`.
- **Event stream:** `ShotRunner` emits typed `RunEvent` objects (`warning`, `qc_summary`, `phase_started`, `attempt_started`, `attempt_finished`, `asset_passed`, `shot_converted`, `asset_exhausted`, `asset_restarted` (video exhausted with `retry.keep_still_on_video_fail: false`, so the still and video go back to pending), `run_finished`) to any `observer` callback (CLI printer, MCP async job tracker, or host service).

### 3.6 Review, Assembly & Mix Mode (`review/`, `assemble.py`, `mix_assemble.py`)

- **Review (`review/policy.py`, `review/app.py`):** `light` mode queues exhausted shots plus a deterministic sample (all close-ups, opening-hook shots, retried shots, near-threshold passes, and `other_rate` of the rest; rejecting a shot escalates its `ShotType`). `strict` mode queues only exhausted shots. The Streamlit UI is read-only while `.run.lock` is held.
- **Multi-take coverage (`planning/coverage.py`):** with `video.multi_take_coverage`, `direct_manifest_shots` consolidates rapid-cut high-energy non-lipsync bursts into 2-3 A/B/C coverage takes (capped at `video.multi_take_max_seconds`, else the routed profile's `temporal.max_coverage_take_sec` since v2.18.0) before directing, recording `coverage_group` and the original interior cut times (spaced >= 0.75 s, at most 32) so assembly can re-cut them on the beat with exact frame conservation. Every take in a `coverage_group` shares one `visual_setup` and `setting`, and handles are budgeted inside the cap on hard-cut sides so takes never exceed it.
- **Pre-upscale trim planning (`assemble.plan_upscale_windows`):** simulates the assembly edit (intercut and coverage sub-clips, mix-tail extension, xfade tail borrowing, cross-FPS sources) so `upscale.trim_handles` keeps exactly the played frames plus `trim_margin_frames`; assembly and planning share one intercut predicate (`_will_intercut`). Since v2.18.0, coverage takes and intercut shots are always sliced before VSR (even with `trim_handles: false`): disjoint used ranges become `UpscaleWindow.segments`, each upscaled separately so temporal VSR never crosses a jump seam, unused takes cost no VSR calls, and chunks rejoin through a frame-exact FFmpeg `concat` filter.
- **Standard Assembly (`assemble.py`, `timebase.py`):** Trims each clip from its handles (`video.handle_seconds`), optional `UpscaleWindow` handle-trimmed upscales, and optional leading I2V pre-roll (`Attempt.preroll_seconds`, with optional `sync_delay_compensation` or `clip_selector` plugin offset) to frame-exact shot length on integer `video.fps` or exact rational `video.fps_rational` (e.g. `24000/1001` for 23.976fps cinema), prefers `upscaled_path` when present (or preserves native draft clip resolution during `--draft` assembly), applies optional `assembly_intercut` (with slow-tempo and performer-video B-roll guards) and explicit multi-take coverage groups (`Shot.coverage_group`, intercut on `coverage_cut_times` even without analysis), `color_drift_correction`, non-destructive `live_action_color_match`, an advisory duplicate-clip guard (`qc/dedup.py`, `video.duplicate_clip_guard`, `<output>.duplicates.json`), `color_grade`, `film_grain`, `paper_grain_strength`, and transitions, and muxes the original `inputs/mix.wav` (with optional diegetic `sfx_path` ducking).
- **Long-Form Mix Assembly (`mix_assemble.py`):** Trims any leading `Attempt.preroll_seconds`, builds seamless circular loop cycles per `MixChapter` (`xfade` or `smoothstep`), applies optional BPM-synced `beat_pulse` and HUD overlay, caches rendered chapter MP4s + `.mp4.json` input stamps under `assets/segments/`, embeds chapter markers, and writes `<output>.chapters.txt`. `plan_mix_chapters()` exposes each chapter's inputs and cache status and `render_mix_chapter_segment()` renders and stamps one chapter, so an orchestrator can render dirty chapters in parallel on separate workers before `assemble_mix()` stream-copies them together; the mix audio file is only read when the HUD spectrum is enabled.
  - Disk footprint (since v2.20.0, SF-176): before the final mux, `estimate_mix_output_bytes()` and `check_mix_mux_disk_space()` (returning `MixDiskSpacePlan`) compare free space with the estimated output: `+faststart` at 2.5× headroom or more, the optional `reclaim_disk(needed_bytes)` hook and then a single-pass MP4 between 1.15× and 2.5×, and a `MediaToolError` before `ffmpeg` starts below 1.15×. Mid-mux ENOSPC removes the partial file and retries once in single-pass mode. Temporary files are removed on every failure path, stale `.part.mp4` files are cleaned up (never those of a live process, and foreign ones only after 10 idle minutes), and `prune_segments_after_mux=True` deletes the run's non-symlinked chapter segments and stamps inside `assets/segments/` after the output is in place.

### 3.7 Benchmarking (`bench/`) & Plugins (`plugins.py`)

- **Model Benchmarking (`mvd bench`):** `src/mvdirector/bench/` provides a reproducible harness to compare LLM arms on planning quality and Vision QC accuracy with token/cost telemetry (`bench/telemetry.py`, `bench/config.py`):
  - `mvd bench init-config` — generate a `bench.yaml` arm matrix
  - `mvd bench plan` — run planning across arms and export `summary.csv` / `summary.md`
  - `mvd bench viewer` — generate an anonymized blind HTML review sheet (`blind_review.html`)
  - `mvd bench init-qc-dataset` & `mvd bench qc` — evaluate Vision QC arms against labeled clips (`qc_labels.csv`)
  - `mvd bench lipsync` — label-free check of whether a lip-sync backend (and the optional decoy rule) tells each take's own vocal from other shots' vocals, with optional `--sample-takes` / `--sample-others` / `--seed` bounded sampling
  - `mvd bench lint-prompts` — run the zero-GPU static prompt linter on a project manifest or across the 15-song canary corpus (`bench/canary_corpus.py`)
  - `mvd bench snapshot-prompts` — capture deterministic compiled prompt snapshots across the canary corpus (`bench/prompt_snapshots.py`)
  - `mvd bench eval-gate` & `scripts/verify_prompt_candidate.py` — multi-seed canary ship gate comparing candidate prompt changes against per-genre baseline noise bands (`bench/baselines/v2_0_noise_bands.json`) before merge
- **Entry-Point Plugins (`plugins.py`):** Six allowlisted Python entry-point groups (`mvdirector.qc_checks`, `mvdirector.qc_tiebreakers`, `mvdirector.audio_conditioners`, `mvdirector.pacing`, `mvdirector.clip_selectors`, `mvdirector.post_assemble`) let external packages extend QC, pre-escalation lip-sync tie-breaking, vocal conditioning, cut pacing, clip in-point selection, and post-assembly finishing without modifying core code.

---

## 4. Source Code Map

```text
src/mvdirector/
  api.py              public service layer: one function per stage; CLI, MCP, and host callers use it
  cli.py              thin Typer wrapper over api.py: options in, formatted text out
  config.py           project.yaml Pydantic schema, defaults, and allowlisted ${ENV} expansion
  dotenv.py           project-scoped .env reader/writer (0600, no os.environ mutation, allowlist)
  models.py           Analysis and Manifest (persisted state, SAFE_ID, schema version migrations)
  project.py          workspace paths + strict root containment; delegates to StateStore & AssetStorage
  store.py            StateStore / AssetStorage protocols, atomic_write, and LocalStateStore PID lock
  errors.py           MVDError hierarchy for expected operational failures
  media.py            ffmpeg / ffprobe wrappers (including black-screen audio_video packaging)
  timebase.py         exact rational frame-rate math (e.g. 24000/1001 cinema timebase)
  plugins.py          entry-point plugin discovery and identifier allowlisting
  setup.py            environment diagnostics (`mvd setup --check-only`) and interactive project wizard
  tuning.py           track characteristic profiling (`TrackProfile`) and parameter auto-tuning
  retry.py            retry strategy ladder (new_seed -> rewrite_prompt -> adjust_params)
  report.py           per-check tallies and rejection-aware attempt statistics (`mvd qc-report`)
  cleanup.py          superseded and orphaned asset cleanup with --retention-days (`mvd clean`)
  calibrate.py        QC threshold suggestions from review labels (`mvd calibrate`)
  captions.py         non-burned `.srt`/`.vtt` lyric captions and single-song YouTube `.chapters.txt`
  shot_edit.py        model-agnostic `merge_or_delete_shot` timeline primitive
  assemble.py         standard-mode FFmpeg frame-exact conform, intercut, grade, and mux
  mix_assemble.py     long-form mix circular loop synthesis, HUD cards, and chapter segment cache
  timeline.py         declarative timeline.json built from the resolved edit plan (source_video
                      fingerprint, staleness check)
  post.py             post-assembly hook runner (`mvd post`, `mvdirector.post_assemble` entry points)
  framing_post.py     built-in framing-device hooks: clock/countdown/counter badges and device
                      transitions (`framing_overlays`, `device_transitions`)
  compat/             legacy.py (backward-compatibility shims for deprecated pre-2.0 keys/presets)
  audio/              analysis.py (beats, vocals, diarization, key/Camelot), downbeats.py (Viterbi
                      Beat 1 / meter tracking), harmony.py (key & harmonic-change analysis),
                      genre.py (song genre resolution), cut_features.py, blind_gut.py,
                      stem_autopsy.py, cues.py, lyrics.py, alignment_qa.py, broadcast_qa.py,
                      foley.py, stems.py (Demucs), stem_pack.py, prepare.py (`mvd prepare`),
                      tracklist.py, mix_analysis.py
  planning/           segmenter.py (timing, dynamic pacing, sections), scored_cutter.py (scored
                      DP cutting, genre profiles, L/J cuts), planner.py (Visual Bible & shot
                      direction), mix_planner.py, prompts.py (v2.0 prompt facade & de-biased system
                      prompts), resolver.py (Stage 2 Tier 0/1 intent resolver & RuleProposal gate),
                      renderer.py (Stage 3 deterministic dialect-driven renderer), compiled.py
                      (`CompiledAttempt` single source of truth & prompt_outcomes.jsonl log),
                      prompt_lint.py (zero-GPU static linter), prompt_repair.py (Pass A/B
                      self-healing loop), prompt_audit.py (LLM-as-parser contradiction backstop),
                      glitch_guard.py, prompt_intent.py, telemetry.py (privacy-safe
                      PromptQualityEvent sink), coverage.py (multi-take coverage), wardrobe.py
                      (regex-free state-bound accessories & transition negatives), section_lock.py
                      (section set/lighting/screen-side/weather continuity lock), prop_continuity.py
                      (hero-prop state progression), age.py, brief.py, previz.py (3D camera)
  comfy/              workflow.py (templates, bindings, UI-to-API converter, optional-node & switch
                      pruning), profiles.py (declarative workflow profile & PromptDialectSpec),
                      router.py (capability-based ProfileRouter & ProfileFilterHook), client.py
                      (version-agnostic HTTP client), cache.py (content-addressed render cache),
                      provider.py (ComfyEndpointProvider, ProfileAwareComfyProvider & ShotAwareComfyProvider)
  generation/         runner.py (pipelined GPU/QC DAG generate -> QC -> retry loop, N-slot ref
                      binding, auto FLF2V end frames), driving_retiming.py (BPM/beat-aligned
                      driving-video retiming), candidates.py, reference.py, plates.py, props.py,
                      previz.py, draft_grid.py, upscale.py (chunked + handle-trimmed upscaling),
                      preflight.py (asset checks + structured lint_reference_coverage),
                      cutout.py (BackgroundRemovalHook, neutral-grey cutouts bound to source digest)
  qc/                 scoring.py, common.py, image.py, borders.py (deterministic full-bleed
                      perimeter border, rounded-mask, sprocket & chromatic edge-bar detector),
                      video.py, continuity.py, color_drift.py,
                      dedup.py (128-bit dHash advisory duplicate-clip guard), lipsync.py,
                      syncnet.py (LatentSync StableSyncNet + MediaPipe), tiebreaker.py
                      (`PreEscalationTieBreaker` lip-sync tie-breaker hook), faces.py,
                      vision.py (VisionJudge + prompts), hands.py (tiled MediaPipe hand crops
                      for the hand-anatomy gate), cross_shot.py (contact-sheet scale continuity),
                      remote.py (RemoteLocalQCExecutor), mouth_composite.py (opt-in feathered
                      lower-face rescue composite), factory.py
  llm/                base.py (LLMClient protocol, ChatBackend loop, circuit breaker), http.py
                      (shared HTTP/retry/SSE), anthropic_backend.py, gemini_backend.py,
                      openai_backend.py, ollama_backend.py, factory.py (build_llm), check.py
  mcp/                server.py (zero-dependency MCP server: stdio + Streamable HTTP), jobs.py
                      (async jobs), tools.py, SKILL.md (`mvdirector://skill`), BOOTSTRAP.md
                      (`mvdirector://bootstrap`)
  review/             policy.py (light/strict queue and decisions), app.py (Streamlit UI)
  bench/              config.py, dataset.py, planning.py, vision_qc.py, lipsync.py, blind_viewer.py,
                      canary_corpus.py, prompt_lint.py, prompt_snapshots.py, telemetry.py,
                      baselines/ (v1 prompt baseline, v2.0 per-genre noise bands, v2.3 compiler baseline)
  templates/          starter project.yaml, inputs/, and workflows/*.bindings.json copied by `mvd init`
```

---

## 5. Architectural Conventions

- **State lives in the manifest**, never in memory between commands. Always mutate through `Project.save_manifest()` or `Project.edit_manifest()`.
- **Progress is an event stream.** `ShotRunner` emits `RunEvent` instances to an `observer` callback; UIs, CLIs, and MCP jobs subscribe to them instead of parsing logs.
- **External systems sit behind protocols or injectable transports** (`LLMClient`, `FaceAnalyzer`, `MouthTracker`, `LipSyncScorer`, `StateStore`, `AssetStorage`, `ComfyEndpointProvider`, and `ComfyClient` via `httpx.BaseTransport`).
- **Expected operational failures raise `MVDError` subclasses** (`errors.py`); the CLI prints actionable messages without a traceback. Unexpected exceptions surface tracebacks as bugs.
- **Thresholds and prompt logic are cleanly separated:** `config.py`, `planning/{prompts,resolver,renderer}.py`, and `qc/vision.py`.

---

## 6. Development & Cloudless Testing

```bash
pip install -c constraints.txt -e ".[dev,qc,align,ui,anthropic]"
pytest                                # full test suite (needs ffmpeg; zero GPU or cloud keys required)
ruff check . && ruff format --check .
mypy                                  # static type check; keep clean
mvd schema schemas                    # regenerate JSON Schemas after changing models.py or timeline.py
```

**How the test suite runs cloudless:** `tests/test_pipeline.py` runs the entire pipeline end-to-end against a fake ComfyUI HTTP transport with real `ffmpeg`, and `tests/test_llm_server.py` tests socket-level HTTP against `tests/llm_server.py` (`FakeLLMServer` speaking OpenAI, Ollama, and Gemini protocols). No GPU, ComfyUI install, or API keys are needed.

When changing `src/mvdirector/models.py` or `src/mvdirector/timeline.py`, give new fields defaults, bump `MANIFEST_SCHEMA_VERSION` + add a `mode="before"` migration for breaking manifest changes, run `mvd schema schemas`, and verify `pytest tests/test_schemas.py`.

---

## 7. Extending `mvdirector`

- **Another face or lip-sync backend:** implement `FaceAnalyzer` / `MouthTracker` (`qc/faces.py`) or `LipSyncScorer` (`qc/lipsync.py`, like `StableSyncNetScorer` in `qc/syncnet.py`) and wire it in `qc/factory.py`.
- **A new quality check:** return a `CheckResult` from `ImageQC` or `VideoQC` and add its weight under `qc.weights` (or register an external `mvdirector.qc_checks` plugin).
- **A new retry strategy:** add it to `RetryStrategy` (`models.py`) and handle it in `RetryPolicy.prepare` (`retry.py`).
- **Another LLM provider:** subclass `ChatBackend` in `llm/` (implement `_send`) and register it in `PROVIDERS` and `build_llm` (`llm/factory.py`).
- **Custom persistence, storage, or endpoint selection:** implement `StateStore`, `AssetStorage`, and `ComfyEndpointProvider` (see [Using mvdirector as a library](library.md)).

---

## 8. Known Limitations

- **Beat/bar grid edge cases:** `mvd analyze` runs Viterbi Beat 1 tracking and auto-detects 3/4 vs. 4/4 meter (falling back to the first detected beat when `downbeat_confidence < 0.05`), and `video.cut_mode: scored` switches automatically to off-grid phrase-following on rubato or beatless passages (`beat_pulse == 0.0`). On sparse or heavily syncopated tracks where bar lines still feel shifted, edit `bars` in `analysis.json` (or set `music.bpm` / `video.beats_per_bar`) and re-run `mvd plan`.
- **Section-aware pacing:** Under the default `video.cut_mode: bars` with `video.dynamic_pacing: false`, single-character songs use fixed bar lengths. Enable `video.cut_mode: scored` for genre-profiled beat/chord/phrase optimization, `video.cut_mode: phrases` for mid-bar vocal-phrase cutting, or `video.dynamic_pacing: true` to scale bar-aligned shots by intensity and snap to `[Section]` transitions (`video.snap_sections: auto` already snaps multi-singer lyric tags).
- **Vocal bleed in AI stems:** AI-separated vocal stems (e.g. from Demucs or external stem separators) can contain instrumental bleed; `mvd analyze` refines `vocal_windows` with Whisper speech clusters and populates `AudioSlice.mute_spans`, though non-speech vocalise can still require inspecting `vocal_windows` in `analysis.json`.
- **Costume changes & multi-image editing depend on the workflow:** Locking a separate reference sheet per wardrobe state gives each shot its own costume front panel; without it, text prompts and `vision_character` carry the load at the cost of extra retries. Multi-reference fidelity (`reference_image`, `set_image`, `prop_image`) depends on the ComfyUI image-edit model and `comfy.reference_notation` (`prose` vs `tags`).
- **Sheet panel cropping:** `split_sheet` supports explicit `panel_bounds`, shifts seams onto nearby background gutters on uniform studio sheets (`detect_gutters=True`), and matches 2x2 grid panels by content (`assign_grid_panels_by_content`). Still inspect `assets/reference/<state>/` after locking, or lock a hand-made portrait with `--single`.
- **Vision judge token overhead:** `vision_character` attaches the reference sheet (and optional hero prop sheet) to each call; use `qc.llm` with a fast/cheap multimodal model in Cloud Mode to keep latency and cost low.
- **Re-planning overwrites history:** `mvd plan --overwrite` discards generation history. Edit `manifest.json` directly to tweak individual shots instead.
