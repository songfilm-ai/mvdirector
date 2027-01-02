# **mvdirector Engineering Guide**

How the lip-synced music video pipeline works, how its code is organized, and how to change it.

Version 2.21.0 (Stable Release, Manifest Schema v2). Updated January 2027\.

> **See also:** [Running Locally: Cloudless Mode & Cloud Mode](docs/local-quickstart.md) for local and cloud setup recipes, [Pipeline, Assets, Quality Checks & Review](docs/pipeline-and-qc.md) for full v2.21.0 feature coverage, and [Architecture, System Internals & Development](docs/architecture.md) for the layered architecture, Split-LLM routing, MCP server, Mix Mode, and `mvd bench` overview.

# **Summary**

mvdirector (CLI command `mvd`) is a command-line application and Python library that turns any song (a single audio track, DAW stems, or an external stem pack, plus lyrics and a style brief) into a lip-synced, narrative, or visual music video (or a long-form continuous mix). It runs on macOS, Linux, or Windows and coordinates three outside systems in a setup-, model-, and ComfyUI-version-agnostic way. ComfyUI—running locally on the same machine, on another computer in your home network (LAN / Tailscale), on a remote cloud GPU server, or as a lightweight CPU instance driving paid cloud API nodes—executes all image and video workflows (any open-weight or cloud API model you wire via `.api.json` + `.bindings.json`). Any configured language model (`ollama`, `openai_compatible`, `anthropic`, `openai`, or `gemini`) plans the shots, judges visual quality, and rewrites failed prompts. ffmpeg slices audio and assembles the final cut.

Four design decisions shape the rest of the system:

* **State lives in two JSON files.** `analysis.json` holds what was measured from the audio. `manifest.json` holds the visual bible, reference sheets, set plates, shot list and every generation attempt. Each command reads them, does one job and writes them back atomically, so a run can be stopped and resumed and any stage can be repeated.

* **Timing comes from code and creative choices come from the model.** Cut points, shot lengths, shot types and frame counts are computed deterministically from the beat grid and the vocal stem (with optional intensity-driven dynamic pacing and section snapping). The model chooses framing, sets, wardrobe and prompts, and code enforces the rules it must not break.

* **Preflight assets are locked before generation.** Four-panel character reference sheets (one per wardrobe state) and empty location set plates are generated and locked before shot stills run, so every shot anchors back to the same approved identity and environment plates rather than drifting across sequential generations.

* **Every generated asset passes a quality gate.** Stills and clips are scored automatically. Stills gate videos so no video GPU time is spent on a failed still. A failed attempt is regenerated with a new seed, a rewritten prompt or changed parameters until it passes or its attempt allowance is spent. A person reviews only what the review mode selects.

## **Verification status**

`mvdirector` `v2.21.0` is a **stable release**. Everything in the pipeline has been tested end-to-end **both locally** (orchestrator, ComfyUI, and local LLM on one machine) **and on a remote ComfyUI setup** (orchestrator running locally against a remote ComfyUI server over HTTP/HTTPS—the same path used for another computer on your home LAN/Tailscale or a cloud GPU host), covering analysis, planning, reference sheet and plate locking, still and video generation, automated QC, review, and final `mvd assemble`.

In addition, the repository includes an extensive automated test suite (`pytest`, `ruff`, `mypy`, JSON Schema checks, and security/QA regressions) covering full-pipeline execution against a fake ComfyUI server with real `ffmpeg`, socket-level tests against a fake multi-protocol LLM server (OpenAI, Ollama, Gemini), MCP server transport and security boundaries, and ComfyUI version-agnostic HTTP/workflow parsing. Default QC thresholds remain starting points that should be calibrated on your own labeled clips (`mvd calibrate`), and singing lip-sync quality depends on the ComfyUI video/lip-sync model you choose (for tight singing mouth sync, pair your workflow with a dedicated audio-conditioned lip-sync model).

## **Where to start reading**

Read `models.py` for the persisted data, `api.py` and `cli.py` for the public entry points, `generation/runner.py` for the generate, check and retry loop, `planning/{prompts,resolver,renderer,compiled}.py` for the v2.0 prompt compiler and production rules, and `qc/` for the quality gates. Each source module opens with a docstring that states its job.

# **Terminology**

| Term | Meaning |
| :---- | :---- |
| Shot | One contiguous time range of the song, cut on bar lines. Each shot has one still and one video. |
| Shot type | `lipsync`: enough of the shot is sung that the singer sings on camera. `performance`: the singer is on camera but not singing. `broll`: no singer. |
| Still | The first frame of a shot's clip. Your bound `t2i` workflow generates it from a text prompt (b-roll) or your bound `still` workflow edits the front panel of the shot's wardrobe reference sheet (singer shots). |
| Video or clip | The animated shot, generated by your bound `i2v` or `lipsync` workflow from the still, plus the vocal slice (or `audio_video`) for lip-sync shots. |
| Asset | A still or a video. Each has an `AssetState` in the manifest. |
| Attempt | One generation of an asset, with its seed, prompt, parameters, file and QC report. Attempts are never deleted automatically (prune superseded files explicitly with `mvd clean --yes`). |
| Handle | Extra audio and video (default 0.25 s) generated on each side of a shot and trimmed at assembly. |
| Quality gate | The set of automated checks that decides whether an attempt passes. `ImageQC` checks stills and `VideoQC` checks clips. |
| Hard check | A check whose failure rejects an attempt regardless of its score. |
| Exhausted | An asset that used all its attempts without passing. Its best attempt is kept and the shot goes to review. |
| Visual bible | The creative brief written by the LLM: concept, character appearance, wardrobe states, sets, style, palette, lighting, negative prompt and rules. |
| Wardrobe state | A named costume, such as `cape` or `bare`, worn in a shot's first frame. |
| Reference sheet | A locked four-panel image (`front`, `profile`, `three_quarter`, `face`) of the singer for a given wardrobe state (`ReferenceSet`). |
| Set & Plate | A named location (`SetDesign`) with a description, the song sections it serves, movement notes, and an optional locked image of the empty location (`plate`). |
| Section | A part of the song taken from the lyric tags, such as `Verse 1` or `Chorus`. |
| Binding | A JSON map from a logical parameter (such as `seed`) to a node input in a ComfyUI workflow. |
| Review mode | `light` (default) queues a sample of passed shots for a person. `strict` queues only exhausted shots. |

# **System architecture**

The orchestrator runs locally. It never renders images or video itself. It sends jobs to ComfyUI over HTTP and calls the configured LLM provider for text direction and multimodal vision judgments. Everything it needs to resume work is written to the project folder.

```mermaid
flowchart LR
    subgraph Local["Developer Machine"]
        CLI["mvd Orchestrator"]
        FF["ffmpeg / ffprobe"]
        FS[("Project Folder\n(analysis.json, manifest.json, assets/)")]
        UI["Streamlit Review UI"]
    end
    subgraph Remote["Local, Home-LAN, or Cloud Services"]
        Comfy["ComfyUI Server\n(Any image/video models)"]
        LLM["LLM Provider\n(Ollama / OpenAI-compatible / Claude / OpenAI / Gemini)"]
    end
    CLI <--> FS
    CLI --> FF
    UI <--> FS
    CLI <-->|"HTTP (/prompt, /view, /upload)"| Comfy
    CLI <-->|"JSON & Vision API"| LLM
```

*Figure 1\. System context: what runs where and how the orchestrator reaches each service.*

## **Components and where they run**

| Component | Runs on | Role | If unavailable |
| :---- | :---- | :---- | :---- |
| `mvd` CLI and library | Developer machine | Orchestration, state, planning, quality gates, assembly. | Required. |
| `ffmpeg` and `ffprobe` | Developer machine | Audio slicing, frame extraction, clip conforming, final mux. | Required. `mvd validate` reports it. |
| ComfyUI | Local, home LAN / second computer, or remote cloud | Runs your bound `t2i`, `still`, `lipsync`, `i2v` (and optional `upscale`) workflows with any model family. | Required for generation. An unreachable server stops the run without using attempts. |
| LLM Provider (`anthropic`, `openai`, `gemini`, `ollama`, `openai_compatible`) | Cloud API or local server | Visual bible, shot direction, vision checks, prompt rewrites. | Optional. With `llm.enabled: false`, planning is rule-based and vision checks and prompt rewrites are off. |
| MediaPipe | Developer machine (CPU) | Commercially permissive (Apache-2.0) face detection, face framing, face presence, and mouth opening for the lip-sync check (`qc` extra, default `qc.face_backend: mediapipe`). | Optional (`qc` extra). Checks are recorded as `skipped`, or the run stops if `qc.on_missing_dependency` is `fail`. |
| InsightFace | Developer machine (CPU) | Optional multi-angle face-embedding identity checks (`insightface` extra, `qc.face_backend: insightface`; non-commercial research weights). | Optional (`insightface` extra). Off by default so runs are commercially permissive out of the box (`vision_character` checks identity instead). |
| faster-whisper | Developer machine (CPU) | Word timestamps for lyric alignment. | Optional (`align` extra). Lyric timing is estimated from vocal activity. |
| Streamlit | Developer machine | Browser review UI. | Optional (`ui` extra). Use `mvd status`, `mvd approve` and `mvd reject` instead. |

## **Module layers**

Dependencies point downward. The foundation layer (`models`, `config`, `project`, `errors`) knows nothing about the layers above it. External systems are reached through small interfaces (`LLMClient`, `FaceAnalyzer`, `MouthTracker`, and `ComfyClient` with an injectable HTTP transport). That is how the tests replace them.

```mermaid
flowchart TD
    L1["Interface Layer: cli.py, review/app.py"]
    L2["Pipeline Stages: audio/*, planning/*, generation/*, qc/*, review/policy.py, assemble.py, retry.py"]
    L3["Service Adapters: comfy/*, llm/*, media.py, qc/faces.py"]
    L4["Foundation Layer: models.py, config.py, project.py, errors.py"]
    L1 --> L2
    L2 --> L3
    L3 --> L4
```

*Figure 2\. Module layers. A module may call modules in its own layer or below.*

# **Pipeline and commands**

```mermaid
flowchart LR
    In["inputs/\n(mix, vocals, lyrics, style)"] --> A["mvd analyze\n-> analysis.json"]
    A --> P["mvd plan\n-> manifest.json"]
    P --> R["mvd reference & plates\n-> assets/reference, assets/plates"]
    R --> S["mvd stills\n-> assets/stills"]
    S --> V["mvd videos\n-> assets/videos"]
    V --> Rev["mvd review\n-> manifest.json"]
    Rev --> Out["mvd assemble\n-> output/<title>.mp4"]
```

*Figure 3\. The pipeline and the file each stage writes.*

| Stage | Command | Reads | Writes | Notes |
| :---- | :---- | :---- | :---- | :---- |
| Set up | `mvd setup <dir>`, `mvd init <dir>` | Package templates | Project folder skeleton & `.env` | `init` copies `project.yaml`, example bindings and starter inputs (`--mode mix`, `--qc-profile`); `setup` also probes tools, Ollama, and ComfyUI. |
| Prepare / Brief | `mvd prepare <audio>`, `mvd brief` | Single audio or concept | `inputs/*` | Optional: separates Demucs stems & transcribes lyrics (`prepare`), or drafts lyrics/style (`brief`). |
| Check | `mvd validate`, `mvd llm-check`, `mvd profiles` | `project.yaml`, workflows | Nothing | Checks `ffmpeg`, workflow bindings, ComfyUI `/object_info`, LLM JSON + vision support, and profile policy status. |
| Analyze & Tune | `mvd analyze`, `mvd tune`, `mvd audio-qc` | Mix, vocal stem, drums, lyrics | `analysis.json`, `blind_gut_profile.json` | No network access (optional Whisper alignment). `--tune` / `tune --apply` persists track-specific defaults. |
| Plan | `mvd plan` | `analysis.json`, lyrics, style brief | `manifest.json` | Calls the LLM under `.run.lock`, runs prompt lint/repair. Refuses to overwrite without `--overwrite`. |
| Reference | `mvd reference generate`, `lock`, `seed`, `video`, `lock-video` | `manifest.json` | `assets/reference/*`, `manifest.json` | Base sheet from `t2i` or real angle photos (`seed`); later costume states edit the base sheet via `still`. Optional silent turnaround videos. |
| Plates & Props | `mvd plates ...`, `mvd props ...` | `manifest.json` | `assets/plates/*`, `assets/props/*`, `manifest.json` | Generates/locks empty set plates (`--dual`, `--from-set`, `--style-ref`, `--embed-set`), 2x2 turnarounds, in-place edits (`plates edit`), and recurring hero props. |
| Previz & Sketch | `mvd previz ...`, `mvd sketch ...`, `mvd draft-grid` | `manifest.json` | `assets/previz/*`, `assets/sketches/*`, `assets/draft_grids/*` | Optional 3D camera blocking, rough framing sketches, and per-section storyboard contact sheets. |
| Preflight | `mvd assets [--lint]` | `manifest.json` | Nothing | Reports locked/missing sheets, plates, and props; `--lint` runs zero-LLM structured reference coverage lint. |
| Generate | `mvd run`, `mvd stills`, `mvd videos`, `mvd repair-still`, `mvd regenerate-still` | `manifest.json`, workflows | `assets/*`, `manifest.json` | Checks preflight assets, pings LLM/ComfyUI, holds `.run.lock`. Supports `--shot`, `--chapter`, `--draft`, `--canary`, `-j N`. |
| Review & Upscale | `mvd review`, `mvd status`, `mvd approve`, `mvd reject`, `mvd upscale`, `mvd qc-report`, `mvd calibrate`, `mvd clean` | `manifest.json` | `manifest.json`, upscaled clips | Decisions use `project.edit_manifest()`. `upscale` promotes draft/selected clips; `clean --yes` prunes superseded takes. |
| Assemble & Post | `mvd assemble`, `mvd captions`, `mvd timeline`, `mvd post` | `manifest.json`, mix, assets | `output/<title>.mp4`, `.srt`/`.vtt`, `.chapters.txt`, `timeline.json` | Frame-exact conform/intercut/grade/mux (and Mix Mode chapter caching), caption/chapter sidecars, declarative timeline, and `mvdirector.post_assemble` hooks. |
| Utility & Agents | `mvd schema`, `mvd mcp`, `mvd bench ...` | Models / projects | `schemas/*.json`, bench reports | Exports JSON Schemas (`analysis`, `manifest`, `timeline`), serves MCP over stdio/HTTP, and runs LLM/QC/prompt benchmarks. |

Every command accepts `--project <folder>` (default: the current folder). `mvd -v <command>` turns on debug logging.

## **Project folder layout**

```
my-song/  
  project.yaml     configuration  
  inputs/          mix.wav, vocals.wav, optional drums.wav, lyrics.txt, style.md  
  workflows/       <name>.api.json and <name>.bindings.json for four workflows  
  analysis.json    written by mvd analyze  
  manifest.json    shot list and the full attempt history  
  .run.lock        present while a run, plan, or manifest edit is in progress  
  assets/  
    reference/     <state>_candidate_NN.png, locked <state>_sheet.png, and <state>/ panel crops  
    plates/        <set>_candidate_NN.png and locked <set>.png  
    audio_slices/  s001.wav, s002.wav ...  
    stills/        s001_a01.png ... (shot id, attempt number)  
    videos/        s001_a01.mp4 ...  
  output/          final and draft videos
```

Paths stored in the manifest are relative to the project root, so a project folder can move between machines. Generation and review never delete attempts automatically; every attempt stays on disk until you explicitly prune superseded or orphaned files with `mvd clean --yes` (optionally `--retention-days N`).

# **Data model**

`models.py` defines everything that is persisted. The classes are pydantic models with `extra="forbid"`, so a misspelled or unknown field is an error and not silently dropped.

```mermaid
classDiagram
    class Manifest {
        +int schema_version
        +str title
        +float duration
        +int fps
        +Character character
        +dict~str, Character~ characters
        +VisualBible visual_bible
        +Shot[] shots
    }
    class Character {
        +str name
        +str appearance
        +WardrobeState[] wardrobe
        +dict~str, ReferenceSet~ references
    }
    class VisualBible {
        +str concept
        +str style
        +str palette
        +str lighting
        +str negative_prompt
        +SetDesign[] settings
        +str[] rules
    }
    Manifest *-- Character
    Manifest *-- VisualBible
    Manifest *-- Shot
```

*Figure 4\. Manifest structure: the creative brief and the list of shots. A \[\] suffix marks a list.*

## **analysis.json**

| Field | Meaning |
| :---- | :---- |
| `duration`, `tempo_bpm` | Length of the mix in seconds and the detected tempo. |
| `beats[]`, `bars[]` | Beat times and bar start times in seconds. Bars are every `beats_per_bar` beats. |
| `bar_intensity[]` | Mean loudness of each bar, scaled so the loudest bar is 1.0. |
| `vocal_windows[]` | Spans where the vocal stem is active (`start`, `end`). |
| `lyric_lines[]` | Each lyric line with its `section`, `start`, `end` and `timing_source`: `aligned` (from word timestamps), `manual` (re-timed by a `music.section_markers` override), `estimated` or `none`. Downstream timing logic treats `manual` like `aligned`. |

```mermaid
classDiagram
    class Analysis {
        +int schema_version
        +float duration
        +float tempo_bpm
        +float[] beats
        +float[] bars
        +float[] bar_intensity
        +TimeSpan[] vocal_windows
        +LyricLine[] lyric_lines
    }
    class TimeSpan {
        +float start
        +float end
    }
    class LyricLine {
        +str text
        +str section
        +float start
        +float end
        +str timing_source
    }
    Analysis *-- TimeSpan
    Analysis *-- LyricLine
```

*Figure 5\. The analysis file.*

## **manifest.json**

The manifest holds the creative brief (`character` for solo projects, or `characters` keyed by id for duets/groups—with `Manifest.character` aliasing the primary cast entry in memory—plus `visual_bible`) and one `Shot` per time range. `Character` holds optional `name`, `appearance`, `wardrobe[]` (`WardrobeState`), and `references` (a dict mapping each wardrobe state id to its locked `ReferenceSet` of `sheet` and cropped `panels`). `VisualBible` holds `concept`, `style`, `palette`, `lighting`, `negative_prompt`, `settings[]` (`SetDesign` with optional locked `plate`), and `rules[]`.

| Shot field | Meaning |
| :---- | :---- |
| `id`, `index` | `s001`, `s002` ... and the zero-based position. |
| `start`, `end` | Time range in seconds, on bar lines. |
| `type`, `framing` | Shot type and one of `close_up`, `medium_close`, `medium`, `wide`. |
| `section`, `setting`, `wardrobe` | Song section, the name of a set in the bible, and the wardrobe state id worn in the first frame. |
| `character`, `characters`, `character_wardrobes` | Optional focal singer id, ordered list of visible character ids (two-shots/groups), and per-character wardrobe states for the shot. |
| `lyrics`, `intensity` | Lyric lines in the shot and mean bar intensity (0 to 1). |
| `still_prompt`, `motion_prompt` | The model's creative prompts. Set, plate notes, camera placement, character and style text are added at generation time. |
| `audio_slice`, `num_frames` | Slice path and time range with `head_handle`, and the frame count quantized to your workflow's `frame_multiple * n + frame_offset` grid. |
| `still`, `video` | An `AssetState` each (see below). |
| `review` | Whether a person must look at the shot, why, and the decision. |

An `AssetState` holds `status` (`pending`, `passed` or `exhausted`), the list of `attempts`, `attempts_allowed`, the `selected_attempt`, and the fields that steer the next attempt: `prompt_override`, `param_overrides`, `director_note` and `retry_override` (a typed `RetryOverride` of conditioning levers proposed by structured retry; still and video accept different fields, and `reset()` clears it unless `keep_override=True`). `accepted_by_reviewer` marks a still that a person accepted after it failed QC. `reviewer_approved` is set whenever a person approves an attempt (passed or exhausted), with `reviewer_approved_attempt` and `reviewer_approved_shot_type` recording what was approved; `clear_approval()` (also run by `reset()`) drops them. `suggested_rescue` (a `RescueSuggestion`) carries the conversion a reviewer could choose when an approval or `Shot.user_locked_type` blocked an automatic one. Attempts also record `rendered_shot_type`, and video attempts `native_width/height`, `output_width/height` and `is_upscaled`. `Manifest.approval_schema_version` is `1` on plans made by v2.5.5 or later and `0` on older manifests.

An `Attempt` records its number, strategy, seed, the exact prompt and params used, the output path, its `qc` report or an error string, and a timestamp. A `QCReport` holds `passed`, `score` and a `CheckResult` per check, each with `status`, `hard`, `score`, `weight`, `detail`, `fix_hint` and `metrics`. The metrics are the raw numbers (a correlation, a similarity) used for threshold calibration.

```mermaid
classDiagram
    class Shot {
        +str id
        +ShotType type
        +Framing framing
        +str setting
        +str character
        +str[] characters
        +str wardrobe
        +AudioSlice audio_slice
        +AssetState still
        +AssetState video
        +Review review
    }
    class AssetState {
        +AssetStatus status
        +int attempts_allowed
        +int selected_attempt
        +Attempt[] attempts
    }
    class Attempt {
        +int number
        +RetryStrategy strategy
        +int seed
        +str prompt
        +str path
        +QCReport qc
    }
    class QCReport {
        +bool passed
        +float score
        +CheckResult[] checks
    }
    Shot *-- AssetState
    AssetState *-- Attempt
    Attempt *-- QCReport
```

*Figure 6\. A shot, its assets, their attempts and the quality reports.*

## **Persistence and security rules**

* **Atomic writes.** `Project.save_manifest` writes a temporary file in the same folder and renames it over the target, so a crash never leaves a half-written file.

* **Saved after every attempt.** A run can be interrupted at any point and resumed.

* **Single writer and stale-lock recovery.** Planning (`mvd plan`) and generation (`mvd run`, `mvd stills`, `mvd videos`) hold `project.run_lock()` (`.run.lock`, created with `O_EXCL` and recording `{"pid", "host", "started"}`). CLI manifest-mutating commands (`reference lock`, `plates lock`, `approve`, `reject`) and the Streamlit UI use `project.edit_manifest()`, which acquires the lock, loads, mutates, and saves atomically. If a local process was killed and left `.run.lock` behind, `_clear_stale_lock()` probes the PID on the same host and removes the stale lock automatically. This describes `LocalStateStore` in `mvdirector/store.py`; custom `StateStore` implementations provide their own lock (see `docs/library.md`).

* **Path containment and safe identifiers.** `Project.path()` and `Project.rel()` reject absolute paths and any `..` traversal that resolves outside `project.root` with `ConfigError`. Workflow graph paths inside `*.bindings.json` are similarly checked against `project.root`. Identifiers (`Shot.id`, `Shot.wardrobe`, `WardrobeState.id`, `Character.references` keys, and LLM reply IDs) are validated against `SAFE_ID` (`^[A-Za-z0-9][A-Za-z0-9_-]*\Z`) at the model and generation boundaries so neither LLM outputs nor a hand-edited manifest can read or write files outside the project folder.

* **Schema versions.** `analysis.json` is version 1 (`ANALYSIS_SCHEMA_VERSION = 1`) and `manifest.json` is written at version 2 (`MANIFEST_SCHEMA_VERSION = 2`, with `SUPPORTED_MANIFEST_SCHEMA_VERSIONS = (1, 2)` keeping v1 manifests readable via in-memory migration/fallback). Unsupported schema versions raise `ConfigError`. Multi-character projects store casts in `characters` (aliased onto `Manifest.character` in memory). When a later release makes a breaking manifest format change, bump `MANIFEST_SCHEMA_VERSION` and add an in-memory `mode="before"` migration so existing projects keep loading.

* **Schemas and examples.** `schemas/{manifest,analysis,timeline}.schema.json` are exported with `mvd schema schemas`, and `examples/*.json` are filled-in samples. Automated tests (`tests/test_schemas.py`) fail if any drifts from the models.

# **Audio analysis**

`mvd analyze` (`audio/analysis.py` and `audio/lyrics.py`) needs no network. The signal-processing helpers are pure functions over numpy arrays, so they are tested without audio files.

1. Load the mix and the vocal stem as mono at 22,050 Hz with `librosa`.

2. Track beats with `librosa.beat.beat_track` (on the drum stem if configured, else the mix), refine tempo from the inlier inter-beat grid, and run Viterbi Beat 1 downbeat tracking (`audio/downbeats.py`, auto-detecting 3/4 vs. 4/4 meter and falling back to the first detected beat when `downbeat_confidence < 0.05`).

3. Compute an RMS envelope per 512-sample hop, bar intensity scaled to `1.0`, structural energy landmarks (`audio/cues.py`), key/Camelot & acoustic `musical_features` (`audio/harmony.py`), cut salience features (`audio/cut_features.py`), ITU-R BS.1770-4 loudness/True Peak diagnostics (`audio/broadcast_qa.py`), Blind Gut Pass (`audio/blind_gut.py` -> `blind_gut_profile.json`), and bleed-suppressed Isolated Stem Autopsy (`audio/stem_autopsy.py`).

4. Find vocal windows from vocal-stem RMS (refined with Whisper speech clusters to drop instrumental bleed), held vocal sustains (`vocal_sustains`), multi-singer diarization turns (`vocal_turns`: `voice_1`, `voice_2`, `both`), overlapping-voice `polyphonic_windows`, and `TrackProfile` (`tuning.py`, including audio-measured `harsh_vocals` / `whispered_vocals` when a vocal stem is present).

5. Parse the lyrics. A line in `[square brackets]` is a section label. Every other non-blank line, including `(parenthesized adlibs)`, is a lyric line.

6. Get word timestamps from the JSON file named by `inputs.word_timestamps` if set, else from `faster-whisper` if installed, else none. The vocal stem is decoded with `librosa` at 16 kHz and passed to `faster-whisper` as samples, because its own decoder depends on a PyAV version that often conflicts. A transcription failure logs a warning and falls back to estimation.

7. Align lines to words. `difflib.SequenceMatcher` matches lyric tokens to transcribed tokens, so transcription mistakes never change the lyric text. A matched line takes the earliest start and latest end of its words (`aligned`).

8. Estimate the rest. Runs of untimed lines share the gap between their timed neighbors in proportion to text length. If no line was aligned, lines are spread across the vocal windows by length (`estimated`).

9. Apply `music.section_markers`. Each `{label, start, end}` marker re-times the next run of lines under a matching `[Section]` header (case- and whitespace-insensitive; repeated sections consume markers in time order). Lines that already have monotonic timings are shifted and stretched into the span, keeping their relative spacing; otherwise they are spread by syllable weight. Re-timed lines get `timing_source: manual`. An `estimated` neighbor that now overlaps or contradicts a marked or aligned line is re-spread into the gap between those anchors; aligned lines never move. A marker that matches no section, falls outside the track, or would place a section before or inside an earlier marked span is skipped and logged as unmatched.

Weak points to know about: the bar phase assumption, vocal-stem bleed that marks instrumental passages as sung, and the lower precision of estimated lyric timing. Check `vocal_windows` and `lyric_lines` in `analysis.json` after a first run.

# **Planning and creative direction**

`mvd plan` combines deterministic timing from code with creative choices from the configured language model. The split keeps cut points, shot types and frame counts reproducible and testable, and leaves only judgment calls to the model.

## **Cutting the song into shots**

`planning/segmenter.py` turns the beat grid into a gap-free list of shots.

```mermaid
flowchart LR
    S1["s001 (0-4s)\nperformance"] --> S2["s002 (4-8s)\nlipsync"]
    S2 --> S3["s003 (8-12s)\nlipsync"]
    S3 --> S4["s004 (12-16s)\nlipsync"]
    S4 --> S5["s005 (16-20s)\nperformance"]
    S5 --> S6["s006 (20-24s)\nperformance"]
```

*Figure 7\. How a 24-second example song becomes shots, with video.max\_clip\_seconds set to 4\.*

1. Compute allowed cut boundaries according to `video.cut_mode` (`bars` default, `phrases` for mid-bar vocal-phrase cutting, or `scored` for genre-profiled beat/chord/phrase DP optimization in `planning/scored_cutter.py`). In `bars` mode, allowed bar steps are the subset of `(8, 4, 2, 1)` bars whose duration (`median_bar_length * n`) fits within `[video.min_clip_seconds, video.max_clip_seconds]` (defaults `2.5 s` and `8.0 s`).

2. Step through the bars:
   * **Fixed pacing (`video.dynamic_pacing: false`, default):** Cuts land at every `max_bars`-th bar on single-character songs; multi-character songs (`len(manifest.characters) > 1`) still snap early to lyric section boundaries (`snap_sections=True`) so adjacent singers never merge into one shot.
   * **Dynamic pacing (`video.dynamic_pacing: true`):** When `bar_intensity` has dynamic contrast, calm bars (`< 0.55`) hold for `max_bars`, medium bars (`0.55–0.80`) step at `max_bars // 2`, and peak chorus bars (`>= 0.80`) cut at `max_bars // 4`. If a new lyric section begins or intensity surges within a multi-bar window, the cut snaps early to that bar line.

3. Drop cut points that would leave a sliver shorter than `video.min_clip_seconds`, and split any span longer than `video.max_clip_seconds` into equal parts. With no beat grid, the whole song is split into equal parts.

4. Classify each shot. It starts as `lipsync` when at least `video.lipsync_min_vocal_fraction` (default `0.25`) overlaps a vocal window (otherwise `performance`), before polyphonic solo routing (`planning.suppress_polyphonic_lipsync`), sustained-note cutaway splitting (`planning.cap_sustained_lipsync`), and `planning.max_lipsync_share` (default `0.35`) thin excess sung shots into cutaways (protecting choruses, hooks, and the final sung shot).

5. Attach lyrics (a line belongs to the shot that contains its midpoint), the mean bar intensity, `Shot.vocal_dynamics` (including the track's `tempo_bpm` since v2.20.0, which drives the upbeat lip-sync rhythm cue), and the song section in progress at the shot's midpoint.

6. Compute the audio slice, which is the shot plus `video.handle_seconds` on each side (plus any `AudioSlice.mute_spans`), and the frame count: the smallest `multiple * n + offset` (defaults `8n + 1`, or the routed workflow profile's `temporal.quantizer`) that covers the slice at the project frame rate.

## **Calls to the language model**

The application makes four kinds of model call. All go through `LLMClient.complete_json` (`llm/base.py`), which supports Anthropic, OpenAI, Gemini, Ollama, and OpenAI-compatible servers. It requests structured JSON, strips any `<think>` reasoning blocks, parses the reply and validates it against the target pydantic schema. If validation fails it sends the error back once and asks for a correction. A truncated reply at `max_tokens` fails immediately with guidance to raise `llm.max_tokens` or lower `llm.shots_per_request`. Images are re-encoded as JPEG with a longest side of 1,024 px before sending.

| Call | When | Input | Output | Prompt lives in |
| :---- | :---- | :---- | :---- | :---- |
| Visual bible | `mvd plan`, once | Style brief, section list, lyrics, acoustic `musical_features` (plus optional MP3 listen). | `interpretation` (`SongInterpretation` + `section_beats`), `concept`, `characters`, `settings[]`, `props[]`, `style`, `is_realistic_style`, `palette`, `lighting`, `lighting_polarity`, `negative_prompt`, `rules[]`, `section_rules`. | `planning/prompts.py` (`BIBLE_SYSTEM`) |
| Shot direction | `mvd plan`, once per `shots_per_request` (20) | Concept, rules, bible, wardrobe states, sets, the last four directed shots, and per shot: section, `SectionBeat`, time, percent through the song, type, duration, intensity, stem presence, lyrics. | Per shot: hybrid typed `ShotSpec` (framing, angle, camera move, face visibility, mouth state, `motion_facts`, `focal_objects`, semantic flags, bounded scene/motion prose) plus `type`, `setting`, `wardrobe`, `composited_surface`, `still_prompt`, `motion_prompt`. | `planning/prompts.py` (`SHOTS_SYSTEM`) |
| Vision check | After each still or video attempt | Reference sheet (and locked set plate / prop sheets), the image or sampled frames, compiled shot specification (with framing-aware detail rules), appearance, wardrobe state, rules, exclusions. | `observed_summary`, `spec_match`, `artifact_free`, `character_match`, `defect_tags`, `repair_scope`, `frame1_defect`, `direction_beats`, `grade_only_mismatch`, `trademark_bleed`, `mirror_defects`, `prop_drift`, `issues`, `fix`. | `qc/vision.py` |
| Prompt rewrite | Retry strategy `rewrite_prompt`, or a reviewer note | Current `ShotSpec`/prompt, typed QC issues, fix hints and reviewer note. | Structured `RetryAction` (typed conditioning levers + bounded prose) re-compiled through `resolver.py` -> `renderer.py`. | `planning/prompts.py` (`REWRITE_SYSTEM`) |

## **Rules enforced in code**

The model's reply is advice that code constrains, so a poor reply cannot break the pipeline.

* Lip-sync budgeting and routing are deterministic: `planning.max_lipsync_share` (default `0.35`), `planning.cap_sustained_lipsync`, and `planning.suppress_polyphonic_lipsync` convert excess, held-tail, or polyphonic solo sung shots to cutaways or mouth-locked `performance` shots while protecting choruses, hooks, `user_locked_type` shots, and the final sung shot.

* A lip-sync shot is never framed wider than `planning.lipsync_widest_framing` (default `medium_close`).

* Small spelling variations in model replies (such as `"Close-up"` or `"B-roll"`) are normalized; meaningless values are rejected.

* A setting name is mapped onto a set in the bible (exact match, then a loose match, otherwise the first set, with a warning). That mapping is what attaches the set's description or locked plate to the shot's still prompt.

* Wardrobe only moves forward through the list of states (`planning.wardrobe_monotonic`, default `true`). If the model brings back an earlier costume, the shot keeps the current one and a warning is logged, unless the Visual Bible rules bind wardrobe states to distinct locations (sets or indoor/outdoor), in which case returning to that location may restore its costume. An unknown state id keeps the current state.

* A shot's wardrobe state is what is worn in its first frame. A costume change can play out inside a clip, and the next shot then uses the new state.

* Shots the model leaves out (or a batch that fails direction) get rule-based direction, so the manifest is always complete.

* Background extras follow the typed `SetDesign.inhabited_background` / `ShotSpec.inhabited_background` flags (v2.20.0), never prose: code suppresses them in Mix Mode and on lip-sync, close-up, tight-insert, hands-only, uninhabited B-roll, over-the-shoulder and receding-crowd shots, and on `expected_extra_faces: false`.

* On solo singer close-ups, still-prompt clauses that name only another declared character are dropped (v2.20.0), so an uncast co-star cannot appear in the frame.

## **How generation prompts are built (Prompt Pipeline v2.0)**

* **Reference sheet prompts (`sheet_prompt`, `state_sheet_prompt`):** Request a studio turnaround sheet (`row`, `grid`, `columns`, or `headless_3panel`, on `white` or `grey` seamless background) with calm neutral expressions and natural skin texture. Derived wardrobe sheets edit the base sheet and omit facial descriptions so the edit model does not blend text with the reference face.

* **Set plate prompts (`plate_prompt`):** Combine the set description (stripping people clauses) and `set_dressing` with real-world interior or exterior camera vantage framing (intact architecture, facades, and vehicle hulls) plus the shared film grade, isolating exterior sets from indoor-only fixtures.

* **Typed `Decide -> Resolve -> Render` compilation (`planning/compiled.py`, `resolver.py`, `renderer.py`):** Every generation attempt runs the acyclic `resolve_shot_staging -> resolve_shot_intent -> render_compiled_attempt` pipeline once to produce a `CompiledAttempt` (shared by generation, local QC, and `VisionJudge`, with `resolved_intent_digest` stored on the `Attempt`). `resolver.py` merges preferences via a Tier 1 soft priority ladder (`User -> QC/Review -> ShotSpec -> Section Arc -> Set -> Project Rule -> Genre Default -> Global Default`, plus optional `PromptOverlayHook` overlays and `RawPromptOverride` precedence) and enforces non-overridable Tier 0 hard constraints (safety, workflow capability clamps, lip-sync framing/mouth floors) with `ClampRecord` traces. `renderer.py` compiles word-budgeted, contradiction-free still, motion, end-frame, and negative prompts formatted for the workflow's declarative `PromptDialectSpec` (including index-synchronized `Picture 1..N` or `@image1..N` reference legends when plates or props are bound). All shot spec mutations go one-way through `models.update_shot_spec()`.

* **Negative prompt:** Built from `visual_bible.negative_prompt`, `visual_bible.exclusions`, absent wardrobe accessory transition negatives, and uninhabited-broll / style guards (augmented with `SHEET_NEGATIVE` or `PLATE_NEGATIVE` on preflight assets), formatted according to `PromptDialectSpec.negative_style`.

# **Preflight assets, generation and automatic regeneration**

Before generating shot stills, `generation/preflight.py` checks that all required wardrobe reference sheets and set plates are locked. Candidate rendering and RGB loading are shared in `generation/candidates.py` across `generation/reference.py` and `generation/plates.py`.

`generation/runner.py` holds the loop that produces and checks each shot asset. The sequence diagram shows one attempt. The flowchart after it shows the loop around it.

```mermaid
sequenceDiagram
    participant R as ShotRunner
    participant P as RetryPolicy
    participant C as ComfyClient
    participant Q as QualityGate
    participant L as LLMClient
    participant M as manifest.json

    R->>P: prepare(shot, kind)
    opt rewrite_prompt
        P->>L: complete_json(REWRITE_SYSTEM)
    end
    P-->>R: AttemptPlan(number, strategy, seed)
    R->>C: run(workflow, output_spec, destination)
    C-->>R: output file
    R->>Q: evaluate(path, shot, manifest)
    opt vision_enabled
        Q->>L: complete_json(VisionJudge qc/vision.py + frames)
    end
    Q-->>R: QCReport(passed, score, checks)
    R->>M: save_manifest()
```

*Figure 8\. One generation attempt, from strategy selection to the saved manifest.*

```mermaid
flowchart TD
    Start(["Asset status is pending"]) --> CheckAttempts{"attempts >= attempts_allowed?"}
    CheckAttempts -- Yes --> Exhausted["Mark status = exhausted,\nselect best attempt"]
    CheckAttempts -- No --> Budget["Consume 1 unit of RunBudget\n& prepare AttemptPlan"]
    Budget --> Render["Render via ComfyUI"]
    Render --> JobOk{"ComfyJobError /\nMediaToolError?"}
    JobOk -- Yes --> RecordErr["Record error on Attempt,\nsave manifest"] --> Start
    JobOk -- No --> RunQC["Run ImageQC / VideoQC"]
    RunQC --> Passed{"report.passed?"}
    Passed -- Yes --> MarkPassed["Mark status = passed,\nselect attempt, save manifest"]
    Passed -- No --> SaveRetry["Record failed attempt,\nsave manifest"] --> Start
```

*Figure 9\. The loop that runs for each asset until it passes, runs out of attempts or the budget ends.*

## **Runner behavior**

* **Order and VRAM flushing.** All stills for the selected shots are processed first, then `ComfyClient.free_memory()` sends `POST /free` (`{"unload_models": true, "free_memory": true}`) to unload the image model from VRAM before all videos are processed.

* **Stills gate videos.** A video is generated only when its still has status `passed`, either by passing QC or by a reviewer accepting it.

* **Per asset.** While the status is `pending`, the runner stops with `exhausted` once attempts reach `attempts_allowed`. Otherwise it spends one unit of the run budget, asks the retry policy for a plan, generates, runs the quality gate and records the attempt.

* **Workflow and reference choice.** Singer stills use the `still` workflow with the front panel of the shot's wardrobe reference sheet (`reference_image`, when bound by the workflow; text-to-image-only models can omit the `reference_image` binding), plus optional `reference_profile`, `reference_three_quarter`, `reference_face`, and `set_image` (the locked set plate) when the workflow binds them. B-roll stills use `t2i`. Lip-sync clips use the `lipsync` workflow with the uploaded audio slice (receiving both `num_frames` and `duration` in seconds). Other clips use `i2v`.

* **Audio slices** are cut lazily with `ffmpeg` from the vocal stem (or the mix, per `video.lipsync_audio_source`) the first time a shot needs one.

* **Uploads and identity embeddings are cached** for the duration of a run.

* **Reviews are reset.** Before each new attempt the shot's review is cleared, since an earlier decision no longer describes it.

* **Saved after every attempt.** The manifest is written after each attempt and again when the run ends or fails.

## **Retry policy**

`retry.py` decides how each attempt differs from the ones before it.

| Situation | Strategy | Effect |
| :---- | :---- | :---- |
| First attempt | `initial` | The prompt as composed. |
| A reviewer left a note | `rewrite_prompt` | The LLM rewrites the prompt from the note and the last QC issues. The note is then consumed. |
| Every earlier attempt was a ComfyUI error | `new_seed` | There is no QC result to learn from yet. |
| Attempt 2 (default ladder) | `new_seed` | Same prompt, new seed. |
| Attempt 3 | `rewrite_prompt` | The LLM rewrites the prompt from the last failure's issues and fix hints. Without an LLM, the hints are appended to the prompt. |
| Attempt 4 and later | `adjust_params` | Applies `retry.adjust_params` (default: 40 steps) as parameter overrides. The last strategy in the ladder repeats. |
| Two consecutive still failures tagged `POSE_MISMATCH` (v2.20.0) | `escalate_profile`, else `repair_still`, else `rewrite_prompt` | Switches to an untried, policy-allowed image profile that accepts the character references, even without a `retry.profile_escalations` rule. Without one, a single pose-restaging in-place repair per cycle, or a structural rewrite with concrete pose verbs. |

Seeds are derived from the project seed, shot id, asset kind and attempt number, so any attempt can be reproduced from the manifest. When attempts run out, the best attempt is kept as the selected one: attempts without a hard failure rank first, then the highest score. The ladder is configurable through `retry.strategies`.

## **Failure handling**

| Condition | Behavior |
| :---- | :---- |
| ComfyUI unreachable (`ComfyConnectionError`) | The run stops. No attempt is consumed. Progress is saved. |
| LLM unreachable before a run (`ping_llm`) | The run stops before any GPU time is spent. |
| Job rejected, failed or timed out (`ComfyJobError`), or an `ffmpeg` error | Recorded as an attempt with an error. The loop continues. |
| A quality check fails | The attempt is recorded with its report and the loop retries. |
| The vision API fails or rejects images | If the model rejects image input, vision checks are recorded as `skipped` and disable for the rest of the run with one warning. Transient `429`/`502`/`503`/`504`/timeout errors are retried with jittered backoff and never disable the judge. Any other failure records `vision_spec` as a hard `vision unverified: ...` failure (`metrics.vision_unverified`) so the asset never passes unchecked; 3 consecutive lasting unavailable errors (connection refused, bad key, missing model, quota) disable vision checks for the run, after which assets that fail only on `vision unverified` go to review (`exhausted_reason: vision_unverified`) without further generations. |
| Run budget reached (`retry.max_generations_per_run`, default 300) | The run stops cleanly with a message. Progress is saved and a later run continues. |
| An optional library is missing | The affected checks are skipped, or the run stops when `qc.on_missing_dependency` is `fail`. |
| Another live run holds `.run.lock` | `ProjectLocked` is raised before any work starts. A stale lock from a dead local PID is cleared automatically. |

# **ComfyUI integration**

## **Workflow templates and bindings**

All image and video generation runs through ComfyUI, and the pipeline is not tied to any specific model release. Each of four logical workflows (`t2i`, `still`, `lipsync`, `i2v`) is a pair of files in the project's `workflows/` folder. `<name>.api.json` is a graph exported from ComfyUI with **Save (API Format)** (using either local open-weight nodes or paid cloud API Partner Nodes). `<name>.bindings.json` maps logical parameters onto node inputs in that graph. Strings in `bindings.defaults` also support `${ENV_VAR}` expansion (via `expand_env`, limited to `MVD_*`, `COMFY_*`, and names listed in `MVD_ALLOWED_ENV_VARS`) so paid API keys (e.g. `{"api_key": "${COMFY_PARTNER_API_KEY}"}`) never need to be stored in `.api.json` or `.bindings.json`.

```json
{  
  "workflow": "lipsync.api.json",  
  "inputs": {  
    "positive_prompt": [{"node": "6",  "field": "text"}],  
    "image":           [{"node": "20", "field": "image"}],  
    "audio":           [{"node": "21", "field": "audio"}],  
    "seed":            [{"node": "30", "field": "noise_seed"}],  
    "num_frames":      [{"node": "40", "field": "length"}],  
    "fps":             [{"node": "41", "field": "frame_rate"},  
                        {"node": "50", "field": "fps"}]  
  },  
  "required": ["positive_prompt", "image", "audio", "seed", "num_frames"],  
  "defaults": {},  
  "output": {"node": "50", "extensions": [".mp4"]}  
}
```

* `WorkflowTemplate.render(params)` deep-copies the graph and writes each parameter into every input it is bound to. Parameters set to `None` are skipped, and values in `defaults` apply beneath the supplied ones.

* A parameter with no binding is ignored, so one caller can serve workflows with different capabilities. A parameter listed in `required` must have a binding and a value, or rendering fails.

* One parameter can drive several inputs, as `fps` does above.

* `mvd validate` loads every workflow and reports bindings that point at a missing node or input, and detects a workflow exported in UI format instead of API format.

* `image`, `reference_image`, `reference_image_2` (optional secondary character panel on two-shots), `reference_profile`, `reference_three_quarter`, `reference_face`, `set_image` and `audio` receive the name of a file the pipeline uploaded to ComfyUI's input folder. When a shot has more references than free slots, they are filled in order: every visible character's body panel, then the set plate, then reserved prop slots, then face panels. An Edit Frame (`repair_still`) keeps its source image in the first slot ahead of the same references.

| Workflow | Used for | Parameters the pipeline sends |
| :---- | :---- | :---- |
| `t2i` | Base reference sheet candidates, set plate candidates and b-roll stills | `positive_prompt`, `negative_prompt`, `seed`, `width`, `height` |
| `still` | Singer stills edited from the reference sheet front panel, and sheets for later costumes | The `t2i` set plus `reference_image` (when bound; plus optional `reference_profile`, `reference_three_quarter`, `reference_face`, `reference_image_2`, `set_image`) |
| `lipsync` | Lip-sync clips | `positive_prompt`, `negative_prompt`, `lyrics`, `seed`, `image`, `audio`, `width`, `height`, `num_frames`, `duration`, `fps` |
| `i2v` | All other clips | The `lipsync` set without `audio` |

Retry overrides from `retry.adjust_params` (such as `steps`) are sent on later attempts and only take effect if the workflow binds them.

## **HTTP client**

| Operation | Endpoint | Notes |
| :---- | :---- | :---- |
| Ping | `GET /system_stats` | Used by `mvd validate` and before each run. |
| Free VRAM | `POST /free` | Unloads models and frees VRAM between the still phase and video phase. |
| Upload | `POST /upload/image` | Stores any file type, so it also carries audio. Files go into a per-project subfolder (`mvdirector/<slug>_<hash8>`) so concurrent runs do not clobber uploads. |
| Queue | `POST /prompt` | A 400 response or `node_errors` becomes a `ComfyJobError` that names the failing nodes. Retries only pre-dispatch connection failures, `429`, or `503` (never `ReadTimeout`/`500`) to avoid queueing duplicate GPU jobs. |
| Wait | `GET /history/<id>` | Polled every `comfy.poll_interval` (3 s) until the job completes or errors, with a timeout of `comfy.job_timeout` (1,800 s). |
| Download | `GET /view` | Takes the first output on the bound node whose extension matches the binding. Streams chunks into a `.part` temp file, rejects unsafe paths, and caps downloads at 512 MiB before atomic rename. |

Transport errors, 429 rate-limit responses and 5xx responses are retried three times with a 2 s, 4 s and 6 s pause (or the server's `Retry-After` header via `retry_delay()`), then raise `ComfyConnectionError`. Other 4xx responses raise `ComfyJobError`. Polling is used instead of a websocket because it works across local, home-LAN, and hosted HTTP proxies without reconnection state. `ComfyClient` sends `User-Agent: mvdirector/<version>` by default (respecting any override in `comfy.headers`), supports optional `Authorization` headers, reads the server address from `COMFY_URL` / `comfy.base_url`, and degrades optional endpoints (`/free`, `/object_info`, `HEAD /view`) gracefully across ComfyUI versions.

# **Quality control**

`ImageQC.evaluate` and `VideoQC.evaluate` return a `QCReport`. Each check returns a `CheckResult` with a status, an optional 0 to 1 score, a `hard` flag, a human-readable `detail`, a `fix_hint` that feeds the next attempt, and the raw `metrics`.

```mermaid
flowchart LR
    subgraph StillQC["ImageQC (Stills)"]
        SD["dimensions"] --> SS["sharpness"] --> SF["face_present &\nface_framing"] --> SI["identity\n(optional)"] --> SV["vision_spec,\nvision_artifacts,\nvision_character"]
    end
    subgraph ClipQC["VideoQC (Videos)"]
        VD["dimensions &\nduration"] --> VT["temporal"] --> VL["face_presence &\nlipsync"] --> VI["identity\n(optional)"] --> VV["vision_spec,\nvision_artifacts,\nvision_character"]
    end
    StillQC --> Agg["aggregate(weights, pass_score)\n-> QCReport"]
    ClipQC --> Agg
```

*Figure 10\. How a quality report is produced for stills and for clips.*

## **Still checks**

| Check | Hard | What it measures | Skipped when |
| :---- | :---- | :---- | :---- |
| `dimensions` | Yes | Aspect ratio within 3 percent of the target and height at least half the target. | Never. |
| `sharpness` | No | Variance of the Laplacian of a 512 px grayscale copy. 40 scores 0 and 150 scores 1\. | Never. |
| `face_present` | Yes | At least one face is found (singer shots). | No face analyzer, silhouette/overhead/hands-only insert, stylized non-human ref, or distant/obscured performance shot. |
| `face_framing` | Lip-sync or oversized: Yes | Face height within `[min_face_fraction, max_face_fraction]` for the framing (min: close-up 30%, medium close 18%, medium 9%, wide 3%; max: 90%, 45%, 25%, 10%). | No face analyzer (or skipped with `face_present`). |
| `no_people` | Yes | Rejects unexpected faces (`>= broll_max_face_fraction`, default 4%) in uninhabited `broll` cutaways. | Non-broll shot, no face analyzer, or a resolved `inhabited_background` shot (v2.20.0). |
| `identity` | Yes | Face-embedding cosine similarity to the reference sheet (`qc.face_backend: insightface`: hard `< 0.30`, full at `0.55`) or Vision LLM face-crop matching under default `mediapipe` when `qc.vision_identity: true` (hard `< 0.50`, full at `0.80`). | `mediapipe` with `vision_identity: false` or vision off, no reference/face, or b-roll. |
| `lipsync_still_readiness` | Opt-in (`lipsync_still_readiness_hard`) | Deterministic mouth-openness (`<= 0.05`) and yaw (`<= 28 deg`) check before pre-onset silence (`>= 0.15 s`) on `lipsync` stills. | Non-lipsync shot, short pre-onset silence, or no landmarker. |
| `hand_anatomy_crop` | Opt-in (`hand_crop_check` + `hand_crop_hard`) | Batched native-resolution hand-crop VLM anatomy trace on MediaPipe-detected hands (weight 0). | Disabled or no hand detected. |
| `edge_border` | Opt-in (`edge_border_hard`) | Deterministic full-bleed border check (v2.19.0): letterbox/pillarbox bars, uniform frames, rounded-corner masks, sprocket strips, chromatic edge bars. Advisory (weight 0) by default; border-only hard failures are repaired in place. | `edge_border_check: false`, `video.letterbox_aspect` set, or `ShotSpec.framing_device`. |
| `vision_spec` | Yes | Vision LLM (`vision_spec_hard_min`: `0.70`): framing, set, action, `direction_beats` (since v2.19.0 only hard beats cap the score; soft acting beats cost at most `0.06`), rules, and exclusions. API errors record hard `vision unverified` instead of `skipped`. | `qc.vision_enabled: false` or text-only model. |
| `vision_artifacts` | Yes | Vision LLM (`vision_hard_min`: `0.50` stills): hands, limbs, faces, proportions, prop fusion, text/watermarks. | Same as `vision_spec`. |
| `vision_character` | Yes | Vision LLM (`vision_character_hard_min`: `0.40` stills), shown the reference sheet: same person, correct wardrobe/accessories, asymmetric marks. | Same as `vision_spec`, or b-roll. |
| `vision_trademark` | Opt-in (`trademark_bleed_hard`) | Advisory (weight 0) unrequested brand/network logos or watermarks from the same Vision LLM call. | Same as `vision_spec`. |

Since v2.20.0, `vision_spec` on solo singer shots also applies a cast-parity rule: an unrequested blurred foreground head, extra shoulder or cloned copy of the performer hard-fails with `defect_tags: ['subject_count']` (frames 2..N only on approved-Frame-1 video). Shots with a resolved `inhabited_background` accept soft-focus background figures and fail only a cloned hero or an intruding foreground figure.

## **Video checks**

| Check | Hard | What it measures | Skipped when |
| :---- | :---- | :---- | :---- |
| `dimensions`, `duration` | Yes | Same size rule as stills. The clip must be at least head handle plus shot duration, minus 0.3 s. | Never. |
| `temporal` | Static, cut, or jitter: Yes | Median frame difference below `0.0008` is static; peak above `0.25` is a cut (relaxed on `allow_cuts`); flicker from 95th percentile (`0.03` good, `0.12` bad); motion-jitter reversal/jerk checks. | Single-frame clip. |
| `temporal_dissolve` | Yes | Deterministic mid-clip crossfade, dip-to-black/white or scene-morph detector (v2.19.0), robust to pans, zooms and lighting changes; `dissolve_struct_sim_max` (`0.45`) bounds scene similarity. | `allow_cuts` shots, or `dissolve_detection_enabled: false`. |
| `color_exposure_drift` / `mouth_leak` | Yes (when enabled) | Exposure/chroma collapse or pop across the clip (waived by typed `lighting_change`), and unexpected mouth motion on non-singing shots. | Disabled, waived, or no tracked face (`mouth_leak`). |
| `face_presence` | Yes | A face is tracked in at least 90 percent of frames. | Non-lip-sync shot, wide framing, no mouth tracker, or silent slice. |
| `lipsync` | Advisory (`lipsync_blocking: false`) | MediaPipe mouth-vs-loudness correlation or `stable_syncnet` cosine similarity (scored `0.25` to `0.65`, advisory threshold `0.40`; `stable_syncnet` hard-fails below `lipsync_severe_hard_min: 0.35`). | Same as `face_presence`, mouth-hidden routing, or low active vocal ratio (`< 0.25`). |
| `identity` | Yes | Median embedding similarity over frames sampled every 0.5 s (`insightface`: hard `< 0.25`, full at `0.50`), or Vision LLM face-crop matching over sampled frames under default `mediapipe` when `qc.vision_identity: true` (hard `< 0.50`, full at `0.80`). | `mediapipe` with `vision_identity: false` or vision off, no reference/face, or b-roll. |
| `vision_*` | Yes (advisory for `vision_trademark`, `vision_mirror`, `vision_prop_drift`) | Vision LLM on 5 frames sampled after any leading `preroll_seconds` (`vision_spec_hard_min: 0.70`, `vision_hard_min: 0.70`, `vision_character_hard_min: 0.65`; `salvage_by_grade` rescues grade-only mismatches; `skip_vision_on_hard_fail: true` short-circuits after deterministic hard failures). | `qc.vision_enabled: false`, text-only model, or fast-failed deterministic hard check. |

If a technical check (`dimensions` or `duration`) fails, only the technical results are returned, since every later measurement would be meaningless.

## **Scoring**

* Skipped checks are recorded for the audit trail but do not affect the result. Checks with no score (such as `dimensions`) decide only through their `hard` flag.

* `score = sum(score * weight) / sum(weight)` over the scored checks, using the weights in `qc.weights`.

* `passed = no hard failure and score >= qc.pass_score` (default `0.70`, plus `qc.opening_threshold_margin` inside `planning.opening_seconds`).

* Raw values map to 0 to 1 with `linear_score(value, bad, good)`, which also handles lower-is-better metrics.

| Check | Default weight |
| :---- | :---- |
| `lipsync` | `3.0` |
| `identity`, `vision_artifacts`, `vision_spec`, `vision_character` | `2.0` |
| `temporal`, `face_framing` | `1.0` |
| `sharpness` | `0.5` |

## **Lip-sync measurement**

1. Track mouth opening per frame with MediaPipe Face Landmarker (Tasks API, default `qc.lipsync_backend: mediapipe`): the inner-lip gap divided by face height (or score via optional `qc.lipsync_backend: stable_syncnet`).

2. Compute the vocal RMS over each video frame's time window from the audio slice.

3. Interpolate frames where no face was found, and smooth both series with a three-frame moving average.

4. Compute the Pearson correlation for lags within plus or minus `qc.video.lipsync_max_lag_seconds` (default `0.25 s`, ±6 frames at 24 fps). Keep the best value (never below zero) and its lag; optional decoy shifts (`qc.video.lipsync_decoy_shifts`) compare the real vocal against circularly shifted copies.

5. Report face presence as the share of frames with a tracked face, plus target-face attribution and closed-mouth anomaly metrics.

The measure assumes the mouth opens when the voice is loud. It works well on close and medium shots of clearly sung lines and is weaker on mumbled, heavily processed or very fast vocals, so `lipsync` is **advisory by default** (`qc.video.lipsync_blocking: false`) — weak scores queue the clip for review (`lipsync` reason) instead of blindly burning retries. Treat it as a filter backed by the vision check and human spot checks (or benchmark with `mvd bench lipsync`).

## **Calibration**

The thresholds are starting values. Generate a batch, label 20 to 30 clips good or bad by eye, compare the labels with the `metrics` stored on each check in `manifest.json`, and adjust the thresholds under `qc.image` and `qc.video` in `project.yaml` until the gate agrees with the labels. Every field and its default is in `config.py`.

# **Human review**

Quality checks and retries run the same way in both review modes. The mode only decides which finished shots a person must look at. `review/policy.py` holds all of the decision logic, and `review/app.py` is presentation only.

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> passed: QC passes
    pending --> exhausted: attempts reach attempts_allowed
    exhausted --> passed: mvd approve --still
    passed --> pending: mvd reject
    exhausted --> pending: mvd reject
```

*Figure 11\. Asset status transitions for a still or a video.*

```mermaid
stateDiagram-v2
    [*] --> unqueued
    unqueued --> queued: exhausted / retried / near_threshold / escalated / sampled
    queued --> approved: mvd approve
    queued --> rejected: mvd reject
    rejected --> unqueued: next generation attempt starts
```

*Figure 12\. Shot review states.*

## **Review modes**

|  | `light` (default) | `strict` |
| :---- | :---- | :---- |
| Shots that ran out of attempts | Queued | Queued |
| Shots that passed QC | A sample is queued | Not queued |
| Assembly | Waits for decisions on every queued shot | Waits only for exhausted shots |

Set the mode with `review.mode` or override it for one command with `--review-mode light|strict`.

## **Why a shot is queued**

| Reason | Applies when |
| :---- | :---- |
| `exhausted` | The still or the video used all its attempts. Both modes. |
| `lipsync` | Advisory lip-sync check scored below threshold (`light` mode only on passed shots), or an exhausted singing take was kept with lip-sync as its only failure via `retry.keep_vision_passing_lipsync` (both `light` and `strict` modes, paired with `exhausted`). |
| `fallback` | A lip-sync shot fell back to performance/b-roll after exhausting attempts. Light mode. |
| `opening` | Shot starts within `planning.opening_seconds` (default `8.0 s`). Light mode. |
| `retried` | The still or the video needed more than one attempt. Light mode, `review.include_retried`. |
| `near_threshold` | The selected video's score is below `qc.pass_score` plus `review.near_threshold_margin` (0.05). Light mode. |
| `escalated` | A reviewer has rejected a shot of the same type. Light mode. |
| `sampled` | A deterministic hash of the shot id and project seed falls under `review.closeup_rate` (default 1.0, for close-ups) or `review.other_rate` (default 0.25). Light mode. |

Sampling is a hash and not a random draw, so the queue is stable between runs. `refresh_reviews` recomputes the queue from the manifest and never overwrites a decision that was already recorded, which is why switching modes in the middle of a project is safe.

## **Decisions**

| Action | CLI | UI button | Effect on the manifest |
| :---- | :---- | :---- | :---- |
| Approve | `mvd approve s004` | Approve | Records `approved`. The shot is ready for assembly. |
| Accept a still that failed QC | `mvd approve s004 --still` | Use this still | An exhausted still becomes `passed` with `accepted_by_reviewer`, so its video can be generated. |
| Redo the video | `mvd reject s004 -n "note"` | Redo video | The video returns to `pending` with `attempts_allowed` raised by the video budget (`retry.max_video_attempts` plus opening bonus when applicable, or an explicit library `attempts=` cap such as `retry.interactive_redo_attempts`), and the note becomes the direction for the next attempt (`--remember` also saves it to `manifest.visual_bible.learned_rules`). |
| Redo the still and video | `mvd reject s004 -n "note" --target still` | Redo still \+ video | Both assets return to `pending`. The note goes on the still. |

Rejecting a shot also adds its shot type to `escalated_types`, so every other shot of that type is queued from then on. Attempt history is kept, so the audit trail survives a rejection. A shot is ready for assembly when it has a selected video and either needs no review or has been approved. Decisions use `project.edit_manifest()` (acquiring `.run.lock`), and the UI is read-only while a run is writing.

# **Assembly**

`assemble.py` trims each clip to its shot, joins them and lays the original mix over the result.

```mermaid
flowchart LR
    Raw["Raw Clip\n[head_handle | shot frames | tail_handle]"] --> Trim["ffmpeg trim & conform\n(-ss head_handle, -frames:v exact)"]
    Trim --> Concat["ffmpeg -f concat\n(gap-free video stream)"]
    Mix["inputs/mix.wav"] --> Mux["ffmpeg mux\n(H.264 + AAC 320k -> output.mp4)"]
    Concat --> Mux
```

*Figure 13\. How clips with handles become a frame-exact timeline.*

1. Refresh the review queue, then check readiness. Every shot must be ready, or `--force` must be set.

2. Compute frame counts on integer `video.fps` or exact rational `video.fps_rational` (`timebase.py`). Each shot gets `round(end * fps) - round(start * fps)` frames (or exact rational equivalents), so rounding never accumulates and the total equals the song duration.

3. Conform each clip with `ffmpeg` (`-an` stripping generated audio): prefer `upscaled_path` (accounting for `UpscaleWindow` handle/segment trims), skip `head_handle` and any leading `Attempt.preroll_seconds`, resample to the project frame rate, repeat the last frame if slightly short, apply optional `assembly_intercut` / `multi_take_coverage` beat-locked re-cutting, scale/pad (preserving native draft resolution with `--draft`), cut to the exact frame count, write limited-range SDR BT.709 color tags, and encode H.264 (CRF 16 Final / CRF 21 Draft). In draft/forced mode a shot without a video holds its still (with supersampled Ken Burns push), or black if it has none.

4. Concatenate the clips (`-an`, stream copy when post-concat passes are off; single re-encode when global `color_grade`, `halation_strength`, `film_grain`, `paper_grain_strength`, `same_set_color_match`, or `color_drift_correction` is enabled; using relative filenames in `clips.txt` without `-safe 0`), run the advisory duplicate-clip guard (`qc/dedup.py`), then mux the original mix as AAC at 320 kbps with `-shortest -t <video_duration>`, `+faststart`, optional `sfx_path` ducking, and `audio_true_peak_guard` (-1.0 dBTP). Generated video audio is never used, and `mvd assemble` never modifies `manifest.json`. Optional flags emit `timeline.json` (`video.emit_timeline`, consumed by `mvd post`) and `.srt`/`.vtt`/`.chapters.txt` sidecars (`video.emit_captions`, `video.emit_chapters`). In `mode: mix`, `mix_assemble.py` builds circular loop segments per chapter cached under `assets/segments/`.

The default output is `output/<title>.mp4`. A forced or `--draft` build adds a `_draft` suffix.

In Mix Mode, `mix_assemble.py` stream-copies the cached chapter segments instead. Since v2.20.0 it checks free disk space before the final mux: `+faststart` with at least 2.5× the estimated output free, the optional `reclaim_disk` hook and then a single-pass MP4 between 1.15× and 2.5×, and a `MediaToolError` before `ffmpeg` runs below 1.15×. A mid-mux ENOSPC is retried once in single-pass mode, and `prune_segments_after_mux=True` deletes the run's chapter segments after a successful mux.

# **Configuration reference**

Configuration lives in `project.yaml` and is validated by pydantic models in `config.py`. Unknown keys are errors. Only `comfy.base_url`, `comfy.headers`, `comfy.api_key_comfy_org`, `comfy.output_dir`, `llm.base_url`, `qc.syncnet_model_path` and workflow `defaults` may reference environment variables as `${NAME}` or `${NAME:-default}`, and only `MVD_*`, `COMFY_*`, or names listed in `MVD_ALLOWED_ENV_VARS` are expanded; `llm.api_key_env` accepts the standard provider key names, `MVD_*`, or `MVD_ALLOWED_ENV_VARS` entries. Unrelated system and cloud credentials such as `AWS_*`, `GITHUB_*` and `SSH_*` are always rejected.

| Key | Default | Meaning |
| :---- | :---- | :---- |
| `title`, `mode`, `seed`, `auto_tune` | `Untitled`, `standard`, `1234`, `true` | Project name, `standard`/`mix` mode, deterministic seed base, and per-track auto-tuning. |
| `inputs.*` | `inputs/mix.wav`, `vocals.wav`, `lyrics.txt`, `style.md` | Input files. `drums` and `word_timestamps` default to `null`. |
| `video.width`, `height`, `fps` | `1280`, `720`, `24` | Output size and frame rate. |
| `video.max_clip_seconds`, `min_clip_seconds` | `8.0`, `2.5` | Longest and shortest shot. |
| `video.handle_seconds` | `0.25` | Extra audio and video on each side of a shot. |
| `video.frame_multiple`, `frame_offset` | `8`, `1` | Frame count rule: `multiple * n + offset` (for example `8, 1`, `4, 1`, or exact `1, 0`; workflow profiles can override via `temporal.quantizer`). |
| `video.beats_per_bar` | `4` | Bar length in beats. |
| `music.section_markers` | `[]` | Up to 64 `{label, start, end}` section time ranges (seconds, `end > start`, ≤ 24 h) that override automatic lyric timing for the matching `[Section]` header during `mvd analyze`. Labels are stripped of control and bidi characters. |
| `video.cut_mode` | `bars` | `bars` (musical grid), `phrases` (vocal/section phrases), or `scored` (genre-profiled beat/chord/phrase DP optimization). |
| `video.dynamic_pacing` | `false` | When `true`, cut faster on high-intensity bars and snap cuts to lyric section transitions. |
| `video.lipsync_min_vocal_fraction` | `0.25` | Share of a shot that must be sung to make it lip-sync. |
| `video.audio_true_peak_guard` | `true` | After AAC encoding, measure true peak and re-encode from PCM with a gain trim so assembled audio stays at or below -1.0 dBTP. |
| `video.lipsync_audio_source` | `vocals` | Audio sent to the lip-sync workflow: `vocals` or `mix`. |
| `comfy.base_url` | `${COMFY_URL:-http://127.0.0.1:8188}` | ComfyUI address (local or remote HTTPS URL). |
| `comfy.headers` | `{}` | Extra HTTP headers, such as an authorization token. |
| `comfy.request_timeout`, `job_timeout`, `poll_interval`, `max_concurrency` | `60`, `1800`, `3` (seconds), `2` | HTTP timeout, maximum job time, history polling interval, and parallel GPU/QC worker concurrency. |
| `comfy.workflows_dir`, `workflows` | `workflows`, `t2i` / `still` / `lipsync` / `i2v` (+ optional slots) | Workflows directory and logical workflow map (plus declarative `profiles`, `routing`, and `policy` sections). |
| `llm.enabled` | `true` | Turn off for rule-based planning, no vision checks and no prompt rewrites. |
| `llm.provider`, `model` | `ollama`, `gemma3:12b` | Provider (`ollama`, `anthropic`, `openai`, `gemini`, `openai_compatible`) and model name. Optional `qc.llm`, `planning.audio_llm`, `planning.shots_llm`, and `retry.llm` split LLMs by role. |
| `llm.base_url`, `api_key_env` | `null`, `null` | Server URL (required for `openai_compatible`) and optional key env var override. |
| `llm.max_tokens`, `shots_per_request`, `timeout_seconds` | `null` (auto), `20`, `600` | Response token limit (`resolve_max_tokens()` infers `4096`–`32768`: `4096` for legacy models, `8192`–`32768` for current models when omitted), shots per direction call, and HTTP request timeout. |
| `llm.json_mode`, `context_tokens`, `stream`, `max_retries` | `auto`, `null`, `false`, `null` | JSON request format, Ollama context window (default 16384), SSE streaming, and transient retry cap (`null` defaults to 3 total attempts = 1 initial + 2 retries; `0` disables retries; `N` runs `1 + N` total attempts). |
| `planning.wardrobe_monotonic`, `max_lipsync_share`, `lipsync_widest_framing` | `true`, `0.35`, `medium_close` | One-way costume progression, hybrid on-camera singing cap, and widest framing for lip-sync shots. |
| `reference.layout`, `background`, `width`, `height` | `row`, `white`, `null`, `null` | Sheet layout (`row` 2048x896, `grid` 1536x1536, `columns` 1536x1024, `headless_3panel` 1536x1024) and seamless backdrop (`white` or `grey`). |
| `reference.candidates`, `panel_inset` | `4`, `0.012` | Candidate sheets per run and edge trim fraction when cutting panels. |
| `plates.candidates` | `3` | Candidate set plate images per set. |
| `qc.pass_score` | `0.70` | Minimum weighted score to pass. |
| `qc.vision_enabled` | `true` | Run the vision checks. |
| `qc.face_backend` | `mediapipe` | `mediapipe` (Apache-2.0, commercial-safe) or `insightface` (non-commercial research weights). |
| `qc.on_missing_dependency` | `fail` | `fail` stops the run when required QC extras are missing; `skip` records the check as skipped. |
| `qc.weights` | See Scoring | Weight per check name. |
| `qc.image.*`, `qc.video.*` | See the check tables | Thresholds for every check. |
| `retry.max_attempts` | `4` | Attempts allowed per still (and per video when `retry.max_video_attempts` is `null`). |
| `retry.max_video_attempts` | `2` | Attempts allowed per video clip; capped by `retry.max_attempts` unless set explicitly. Hero shots may take up to two more while a `hero_only` escalation tier remains. |
| `retry.diminishing_return_min_delta` | `0.05` | Minimum QC score gain between failed video attempts to keep retrying. |
| `retry.llm` | `null` | Optional lighter LLM for retry prompt rewrites; defaults to `llm`. |
| `retry.strategies` | `new_seed`, `rewrite_prompt`, `adjust_params` | The ladder applied from attempt 2\. The last entry repeats. |
| `retry.max_generations_per_run` | `300` | Total generations allowed in one run. |
| `retry.adjust_params` | `steps: 40` for stills and videos | Overrides applied by `adjust_params`. |
| `review.mode` | `light` | `light` or `strict`. |
| `review.closeup_rate`, `other_rate` | `1.0`, `0.25` | Share of passed shots queued in light mode. |
| `review.include_retried`, `include_near_threshold`, `near_threshold_margin` | `true`, `true`, `0.05` | Extra queue reasons in light mode. |

## **Command-line options**

| Option | Commands | Effect |
| :---- | :---- | :---- |
| `--project`, `-p` | All except `init`, `schema` | Project folder. Defaults to the current folder. |
| `-v` | Placed before the command | Debug logging. |
| `--shot`, `-s` | `run`, `stills`, `videos` | Limit work to a shot id. Repeatable. |
| `--skip-preflight` | `run`, `stills` | Generate stills even if reference sheets or set plates are missing. |
| `--review-mode` | `run`, `videos`, `status`, `review`, `assemble` | Override `review.mode` for this command. |
| `--overwrite` | `plan` | Replace an existing manifest and its history. |
| `--state` | `reference generate`, `reference lock` | Wardrobe state id (defaults to the first state). |
| `--character`, `-c` | `reference generate`, `reference lock` | Character id (for duets or groups; defaults to the primary character). |
| `--single` | `reference lock` | Lock a single portrait instead of splitting a four-panel sheet. |
| `--layout` | `reference lock` | Sheet layout override: `row`, `grid`, `columns`, `headless_3panel` or `auto`. Defaults to the candidate's `<image>.layout.json` sidecar, then `reference.layout`. |
| `--set` | `plates generate`, `plates lock`, `plates edit` | Target set name in the visual bible. |
| `--count` | `reference generate`, `plates generate`, `plates edit` | Number of candidate images to render. |
| `--skip-image` | `llm-check` | Test JSON output only; skip the test image probe. |
| `--note`, `-n` | `reject` | Required. Direction for the next attempt. |
| `--target` | `reject` | `video` (default) or `still`. |
| `--still` | `approve` | Accept an exhausted still instead of approving a video. |
| `--output`, `--force` | `assemble` | Output path, and build a draft from unfinished shots. |

# **Errors, logging and concurrency**

Every expected operational error derives from `MVDError` (`errors.py`); lookup misses raise `UnknownIdError` (a `KeyError` subclass rather than `MVDError` so `except KeyError` callers keep working). The CLI prints `MVDError` subclasses without a traceback and exits with code 1\. Anything else is a bug and shows a traceback.

| Exception | Raised when | Handling |
| :---- | :---- | :---- |
| `ConfigError` | The config or schema version is invalid, an input file is missing, or a path escapes the project root. | CLI error. |
| `MediaToolError` | `ffmpeg` or `ffprobe` is missing or fails. | During generation it counts as a failed attempt. Elsewhere it is a CLI error. |
| `ComfyConnectionError` | ComfyUI is unreachable after retries. | Stops the run without using an attempt. |
| `ComfyJobError` / `ComfyTimeoutError` | A job is rejected, fails, times out (`ComfyTimeoutError`) or yields no output. | Counts as a failed attempt (transient timeouts do not trip deterministic-failure streaks). |
| `ComfyCancelledError` | Cooperative cancellation (`cancel_event`) interrupted an active ComfyUI prompt. | Stops cleanly without burning an attempt budget. |
| `ComfyResourceError` | Free GPU VRAM is below `comfy.min_free_vram_gb`. | Stops before queueing GPU work. |
| `WorkflowBindingError` | A bindings file and its workflow disagree. | CLI error, shown by `mvd validate`. |
| `LLMError` / `LLMUnavailableError` / `LLMQuotaError` / `ImagesNotSupportedError` | The API call fails, quota/billing is exhausted (`LLMQuotaError`, fast-fail), or the model rejects images (`ImagesNotSupportedError`). | Planning fails. Text-only models disable vision checks with a warning. Vision checks fail as `vision unverified` after transient retries (and disable after 3 consecutive non-transient unavailable errors). A prompt rewrite falls back deterministically. |
| `DependencyMissing` | An optional library is not installed. | The check is skipped, or the run stops if `qc.on_missing_dependency` is `fail`. |
| `BudgetExceeded` | The run reached `retry.max_generations_per_run`, `max_gpu_seconds_per_run`, or `max_wall_seconds_per_run`. | Clean stop (letting already-budgeted in-flight renders finish and save). |
| `ProjectLocked` | `.run.lock` is held by an active process (or another host). | CLI error. Stale locks from dead local PIDs are removed automatically. |
| `UnknownIdError` | A lookup referenced a missing shot, character, set, or prop id (`KeyError` subclass; does not derive from `MVDError`). | Raised at API/model lookup boundaries. |

Logging uses the standard `logging` module under the `mvdirector` logger at `INFO`, with `DEBUG` available through `-v`. `httpx` logging is held at `WARNING`. Concurrency is a single-writer model: one generation run, or one decision command, writes the manifest at a time, and every write is atomic.

# **Development**

## **Setup**

The package requires Python 3.11 or later. On a Mac with Homebrew, use a virtual environment and pin the interpreter with `pyenv`. Do not install packages into Homebrew's Python with `--break-system-packages`.

```bash
brew install ffmpeg
python3 -m venv .venv && source .venv/bin/activate
pip install -c constraints.txt -e ".[dev,qc,align,ui,anthropic]" pip-audit
export COMFY_URL=http://127.0.0.1:8188  # local, LAN, or remote ComfyUI HTTPS URL
```

Python 3.12 is a safer choice than the newest release, because MediaPipe and InsightFace often lack builds for it.

## **Checks**

```bash
pytest -n 4 --dist worksteal                       # full test suite (needs ffmpeg; zero GPU/keys)
ruff check . && ruff format --check .
mypy
python scripts/check_oss_model_agnostic.py
python scripts/check_prompt_writers.py
python scripts/verify_prompt_candidate.py
python scripts/count_prompt_regexes.py --max-total 327
mvd schema schemas                                 # after any change to models.py or timeline.py
```

## **Test suite**

The repository contains 200+ test modules under `tests/` covering every subsystem and regression suite. Key starting-point modules:

| File | Covers |
| :---- | :---- |
| `test_audio.py` | Beat tracking, vocal windows, bar intensity, lyric parsing, alignment, estimation. |
| `test_planning.py` | Segmentation, dynamic intensity pacing, section snapping, frame rule, rule-based and model-directed manifests. |
| `test_direction.py` | Sections, bible fields, batch context, wardrobe continuity, prompt composition. |
| `test_references.py` | Four-panel reference sheet splitting, wardrobe state sheets, set plates, preflight checks. |
| `test_comfy.py` | Workflow rendering and validation, client upload, queue, wait, download and error cases. |
| `test_qc.py` | Scoring, hard failures, lip-sync mathematics, sharpness, still checks, multi-angle identity. |
| `test_vision.py` | What the vision judge is shown, framing-aware detail rules, and how its verdict becomes checks. |
| `test_llm.py` | Provider backends (Anthropic, OpenAI, Gemini, Ollama, OpenAI-compatible), JSON modes, `<think>` stripping. |
| `test_llm_server.py` | End-to-end socket tests against `FakeLLMServer` speaking OpenAI, Ollama and Gemini protocols. |
| `test_llm_resilience.py` | Pre-run LLM ping, vision auto-disable on text-only models or repeated timeouts (`mvd llm-check`). |
| `test_retry_review.py` | Strategy ladder, seeds, rewrites, review queue, decisions. |
| `test_pipeline.py` | Runner behavior, the video gate, assembly, and a full run against a fake ComfyUI with real `ffmpeg`. |
| `test_transcription.py` | The `faster-whisper` path and its fallback. |
| `test_schemas.py` | Committed schemas, examples, config template, schema version bounds, path containment, safe identifier & env-var validation, stale lock recovery, and `edit_manifest`. |

# **Extending the application**

| Task | Where | Steps |
| :---- | :---- | :---- |
| Add a quality check | `qc/image.py` or `qc/video.py` | Return a `CheckResult`. Set `hard`, and a score with `linear_score`. Add its weight to `qc.weights` and thresholds to the config model. Add a test. |
| Change the face or mouth backend | `qc/faces.py`, `qc/factory.py` | Implement `FaceAnalyzer` or `MouthTracker` and construct it in the factory. Check the library's license first: InsightFace's pretrained models are for non-commercial research. |
| Add a retry strategy | `models.py`, `retry.py` | Add a `RetryStrategy` value, handle it in `RetryPolicy.prepare`, and allow it in `retry.strategies`. |
| Use another model provider | `llm/` | Subclass `ChatBackend` (`_send`), add a `ProviderInfo` entry in `llm/factory.py`, and return it from `build_llm`. |
| Add or change a workflow | `workflows/` | Export the API JSON, write the bindings, run `mvd validate`. A new logical workflow name also needs a `comfy.workflows` entry and a selection in the runner. |
| Add a manifest field | `models.py` | Give it a default, regenerate the schemas (`mvd schema schemas`), update the example, and add a migration validator if it replaces an older field. |
| Change prompts | `planning/prompts.py`, `qc/vision.py` | Test structure with the fake clients. Real model behavior needs a manual run. |

# **Known limitations and risks**

* **Calibrate QC thresholds per model.** While the full pipeline has been tested end-to-end both locally and with remote ComfyUI, default QC thresholds are starting values and vary across image/video models and vision LLMs. Calibrate on 20–30 labeled clips with `mvd calibrate`, and note that the default advisory MediaPipe lip-sync measure is a filter for obvious failures and is weaker on fast, mumbled, or heavily processed vocals.

* **Bar phase and shot length.** `mvd analyze` runs Viterbi Beat 1 tracking (`audio/downbeats.py`, auto-detecting 3/4 vs. 4/4 meter and falling back to the first detected beat when `downbeat_confidence < 0.05`), and `video.cut_mode: scored` switches automatically to off-grid phrase-following on rubato/beatless passages (`beat_pulse == 0.0`). Under the default `video.cut_mode: bars` with `video.dynamic_pacing: false`, single-character songs use fixed bar lengths; enable `video.cut_mode: scored`, `video.cut_mode: phrases`, or `video.dynamic_pacing: true` for phrase/intensity-aware cuts. On sparse or heavily syncopated tracks where bar lines still feel shifted, edit `bars` in `analysis.json` (or set `music.bpm` / `video.beats_per_bar`) and re-run `mvd plan --overwrite`.

* **Sheet panel cropping.** `split_sheet` supports explicit `panel_bounds`, shifts seams onto nearby background gutters on uniform studio sheets (`detect_gutters=True`), and matches 2x2 grid panels by content (`assign_grid_panels_by_content`). Inspect `assets/reference/<state>/` after locking.

* **Multi-image editing depends on the workflow.** Supplying both `reference_image` and `set_image` to your `still` workflow requires an image-edit workflow that binds both inputs and follows the configured `comfy.reference_notation` (`prose` or `tags`).

* **Stem bleed.** AI-separated vocal stems (e.g. from Demucs or external stem separators) can contain bleed that marks an instrumental passage as sung. Check `vocal_windows` if shot types look wrong.

* **Cost scales with retries.** Each vision call sends up to six images, and every retry adds GPU time and API usage. `retry.max_generations_per_run` caps one run.

* **Pipelined GPU/QC & dynamic DAG parallelism.** With `comfy.max_concurrency > 1` (default `2`), `ShotRunner` overlaps ComfyUI GPU dispatch with concurrent quality checks across a dynamic DAG ready-queue so `CONTINUE` children unlock as soon as their immediate predecessor finishes while `REFRAME` chains remain ordered.

* **`mvd plan --overwrite` discards generation history.** Edit `manifest.json` by hand to change direction for individual shots.

* **Licensing.** By default (`qc.face_backend: mediapipe`), all QC checks use Apache-2.0 MediaPipe and your configured LLM (`vision_character`), which is safe for commercial and monetized projects. InsightFace's pretrained `buffalo_l` models (`qc.face_backend: insightface`) are released for non-commercial research use only.