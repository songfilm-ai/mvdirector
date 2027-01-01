# Installation, Docker & Language Models

> Looking for a step-by-step walkthrough (fully local, home-LAN ComfyUI, or remote cloud GPU)? See the [Quickstart Guide](local-quickstart.md) and the interactive `mvd setup` command.

## Supported Topologies (Setup- & Model-Neutral)

`mvdirector` (`v2.19.0`) has been tested end-to-end **both fully locally and with ComfyUI running on a remote host**. Both ComfyUI and the LLM can run wherever works best for your hardware, using whichever models you choose:

| Topology | Where ComfyUI runs | Where `mvd` & LLM run | Example `COMFY_URL` |
|---|---|---|---|
| **Fully local** | Same machine (Apple Silicon Mac, Linux/Windows GPU, or CPU ComfyUI with paid API nodes) | Same machine (local Ollama/LM Studio, or cloud LLM API) | `http://127.0.0.1:8188` |
| **Home LAN / second computer** | Another PC or workstation on your home LAN or Tailscale network | Your laptop/desktop (local or remote LLM) | `http://192.168.1.50:8188` |
| **Remote cloud server** | Cloud GPU VM or container behind HTTPS / reverse proxy (or SSH tunnel) | Your laptop/desktop (local or cloud LLM) | `https://gpu.example.com:8188` *(with `comfy.headers` Bearer auth)* |

Because `mvdirector` uploads reference images and audio slices over HTTP (`POST /upload/image`) and polls `GET /history/{id}`, **no shared filesystem or NFS mount is required** between `mvd` and ComfyUI.

## Install

Requires Python 3.11+ and `ffmpeg`. Installing the `mvdirector` package provides the `mvd` command-line tool.

**macOS / Linux:**

```bash
brew install ffmpeg                                         # or: sudo apt-get install ffmpeg
python3 -m venv .venv && source .venv/bin/activate
pip install -c constraints.txt -e ".[qc,align,ui,dev]"      # drop "dev" for user installs (add "anthropic" if using llm.provider: anthropic without dev)
ollama pull gemma3:12b                                      # default local LLM; or use any Ollama/OpenAI-compatible/cloud model
export COMFY_URL=http://127.0.0.1:8188                      # local, home LAN/Tailscale, or remote cloud HTTPS URL
```

**Windows (PowerShell):**

```powershell
winget install Python.Python.3.12 Gyan.FFmpeg               # restart terminal after installing
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1                                # if blocked, run: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -c constraints.txt -e ".[qc,align,ui,dev]"      # drop "dev" for user installs (add "anthropic" if using llm.provider: anthropic without dev)
ollama pull gemma3:12b                                      # default local LLM; or use any Ollama/OpenAI-compatible/cloud model
$env:COMFY_URL = "http://127.0.0.1:8188"                    # local, home LAN/Tailscale, or remote cloud HTTPS URL
```

The extras let you install only what you use; by default `qc.on_missing_dependency` is `fail` so missing `qc` packages never downgrade checks silently (set `qc.on_missing_dependency: skip` in `project.yaml` to opt out):

| Extra | Adds | Without it |
|---|---|---|
| `anthropic` | Official Anthropic SDK (`llm.provider: anthropic`) | Use `openai`, `gemini`, `ollama`, or `openai_compatible` without installing the Anthropic SDK. |
| `qc` | MediaPipe Tasks (Apache-2.0): face detection, face framing, face presence and lip-sync. The two model files (~5 MB) download once into `~/.cache/mvdirector/mediapipe` (override with `MVD_MEDIAPIPE_CACHE_DIR`); the Docker images pre-fetch them. | Runs stop at startup unless `qc.on_missing_dependency: skip` is set (which records those checks as `skipped`). |
| `syncnet` | PyTorch + MediaPipe for `qc.lipsync_backend: stable_syncnet` (ByteDance LatentSync's pixel-space `stable_syncnet.pt` under OpenRAIL++ paired with Apache-2.0 MediaPipe Face Detector for face cropping, avoiding Oxford VGG's research-only `syncnet_v2.model` and S3FD). Checkpoint (~1.6 GB) downloads once into `~/.cache/mvdirector/syncnet` (override with `MVD_SYNCNET_CACHE_DIR` or `qc.syncnet_model_path`). | Uses the default CPU-only MediaPipe mouth-vs-loudness check. |
| `align` | `faster-whisper` word timestamps | Lyric timing is estimated from vocal activity. |
| `stems` | MIT-licensed Demucs (`mvd prepare`) | Supply your own `inputs/vocals.wav` (and optional `drums.wav`). |
| `core-dsp` | `scipy`, `soxr`, `pyloudnorm`, `mosqito`, `blind-rt60` for Blind Gut Pass & Stem Autopsy psychoacoustics/loudness | Falls back to built-in `numpy` / `librosa` heuristics. |
| `ml-mir` | Neural MIR hooks (`beat-this`, `torchcrepe`, `silero-vad`, `transformers` CLAP) | Uses non-neural DSP analysis only. |
| `stem-sep` | `audio-separator[cpu]` + `audioread` for BS-RoFormer / HTDemucs fallback stem sub-splitting | Uses Demucs (`stems`) or user-supplied stems. |
| `prosody-gpl` | Optional GPLv3 Praat prosody / clinical vocal phonation metrics (`praat-parselmouth`: HNR, jitter, shimmer) | Skips Praat phonation metrics; omitted from default permissive installs. |
| `ui` | Streamlit review UI | Use `mvd status`, `mvd approve`, `mvd reject`. |
| `dev` | Test & lint tooling (`pytest`, `pytest-xdist`, `ruff`, `mypy`) plus `anthropic` for provider tests | Not needed for production CLI runs; omit for minimal installs. |
| `insightface` | InsightFace `buffalo_l` face-embedding similarity (`qc.face_backend: insightface`) | Identity is checked by the multimodal LLM (`vision_character` / `vision_identity`) against the reference sheet. |

**Commercial and monetized use (YouTube, client work):** By default (`qc.face_backend: mediapipe`), every library and model bundled or downloaded by the `qc`, `align` and `ui` extras is permissively licensed for commercial use (Apache-2.0 / MIT / BSD), and singer identity is verified by `vision_character` using your reference sheet. Do **not** enable the optional `insightface` extra (`qc.face_backend: insightface`) on commercial or monetized projects, as InsightFace's pretrained `buffalo_l` weights are licensed for non-commercial research only.

---

## Running with Docker (Local or Cloud GPU Stack)

`docker/` provides three image definitions and a profile-driven `docker-compose.yml`:

| File | Purpose |
|---|---|
| `docker/Dockerfile.mvd` | `mvd` CLI + `ffmpeg` + MediaPipe QC + `faster-whisper` + Streamlit review UI (`:8501`) |
| `docker/Dockerfile.comfy` | Multi-target ComfyUI image: `gpu` target (NVIDIA CUDA + `--reserve-vram`) and `cpu` target (for laptops using paid cloud API nodes) |
| `docker/Dockerfile.allinone` | Single-container all-in-one image (ComfyUI + Ollama + `mvd`) for single-VM cloud GPU instances (`A100 80GB`, `RTX 6000 Ada 48GB`) with persistent volume caching (`MVD_VOLUME_PATH`, default `/data`) |

Pick and choose which services run via `docker compose --profile`:

```bash
# 1. Full local NVIDIA desktop/laptop stack (GPU ComfyUI + GPU Ollama + Review UI)
COMFY_URL=http://comfy-gpu:8188 MVD_LLM_URL=http://ollama-gpu:11434 \
  docker compose --profile comfy-gpu --profile llm-gpu --profile ui up -d

# 2. Laptop using paid ComfyUI API nodes (CPU ComfyUI) + local Ollama
COMFY_URL=http://comfy-cpu:8188 MVD_LLM_URL=http://ollama:11434 \
  docker compose --profile comfy-cpu --profile llm --profile ui up -d

# 3. Laptop using cloud LLM (Claude/Gemini/OpenAI) + CPU ComfyUI
COMFY_URL=http://comfy-cpu:8188 \
  docker compose --profile comfy-cpu --profile ui up -d

# 4. Run any CLI command inside the mvd container
docker compose run --rm mvd validate -p /workspace/projects/my-song
```

*(On Windows PowerShell, set environment variables before running `docker compose`, e.g. `$env:COMFY_URL = "http://comfy-gpu:8188"; $env:MVD_LLM_URL = "http://ollama-gpu:11434"; docker compose --profile comfy-gpu --profile llm-gpu --profile ui up -d`.)*

**Pinning, ComfyUI version-agnosticism & loopback binding:** The optional Dockerfiles pin tested upstream tags (`COMFYUI_REF=v0.45.4`, `OLLAMA_VERSION=0.40.16`, `CURL_IMAGE_TAG=8.23.0`) for reproducible container builds (override at build time with `--build-arg COMFYUI_REF=<tag>`), and `Dockerfile.mvd` uses `constraints.txt`. `mvdirector` itself is **ComfyUI version-agnostic** and works against any local, home-LAN, or cloud ComfyUI installation using standard API-format workflow exports (see [ComfyUI Version Compatibility](workflows.md#comfyui-version-compatibility)). `docker-compose.yml` binds all published ports (`8188`, `11434`, `8501`) to `127.0.0.1` by default; override `MVD_BIND_ADDR` (for example on a trusted private network) only if you intentionally want LAN access.

**Apple Silicon (M1–M4) MacBooks:** Docker Desktop on macOS runs containers inside a Linux VM without Apple Metal/MPS GPU passthrough. To use your Mac's GPU for local open-weight models (`qwen2.5vl:7b`, `gemma3:12b`), run Ollama and ComfyUI natively on macOS and point the `mvd` container at `COMFY_URL=http://host.docker.internal:8188` and `MVD_LLM_URL=http://host.docker.internal:11434`.

**Remote ComfyUI & proxy notes.** Some hosted HTTP proxies reject Python's default HTTP library `User-Agent` (`python-httpx/...` / `Python-urllib/...`) with 403. `ComfyClient` automatically sends `User-Agent: mvdirector/<version>` by default and respects any custom `User-Agent` header configured in `comfy.headers` (if a specific proxy requires a custom string, set it there). Fresh cloud container disks also start without your model files or symlinks, so run `mvd validate` before a long job.

**Comfy.org paid API nodes.** Workflows that use ComfyUI's paid cloud API nodes need a Comfy.org API key, which `mvdirector` forwards in `POST /prompt` `extra_data` only when the project opts in with `comfy.api_key_comfy_org: ${COMFY_ORG_API_KEY}`. An exported `COMFY_ORG_API_KEY` alone is never sent, so the key cannot leak to a shared or third-party ComfyUI host you did not mean to give it to.

---

## Choosing the Language Model

By default, one top-level `llm:` model handles every LLM task: writing a lyrics & style brief (`mvd brief`), planning the visual bible and shots (`mvd plan`), planning 3D blocking previz (`mvd previz generate`), judging stills and clips (`VisionJudge`), and rewriting failed prompts. You can also **split LLMs by role** using optional `qc.llm` (for Vision QC), `planning.audio_llm` (for native MP3 audio listening), `planning.shots_llm` (for batched shot direction), and `retry.llm` (for retry prompt rewrites).

```yaml
llm:
  enabled: true              # set false for rule-based planning without any LLM
  provider: ollama           # ollama (local) | anthropic | openai | gemini | openai_compatible
  model: gemma3:12b          # any model name your provider offers; required for every
                             #   provider except ollama
  base_url: null             # server address (or set MVD_LLM_URL); required for openai_compatible
  api_key_env: null          # override the key variable (MVD_* or listed in MVD_ALLOWED_ENV_VARS)
  # max_tokens: 32768        # auto-detected per provider/model if omitted
  shots_per_request: 20      # use 5 to 10 for small models
  timeout_seconds: 600       # a local model can be slow when the GPU is busy
  json_mode: auto            # auto | off | object | schema
  context_tokens: null       # ollama: context window to request (default 16384)
  stream: false              # openai / openai_compatible: stream the reply over SSE
  max_retries: null          # transport retries after transient errors (null = backend default: 3 total attempts; N runs 1+N attempts; 0 disables retries)
```

### Split-LLM Routing (Planner vs. Shots vs. Vision QC vs. Audio Listen vs. Retries)

In cloud or hybrid setups, it is often faster and cheaper to pair a flagship reasoning model for creative direction with a fast multimodal model for Vision QC and audio listening (and optionally route batched shot direction or prompt rewrites to lighter models):

```yaml
llm:
  provider: anthropic
  model: claude-sonnet-4-6       # plans visual bible, shots, and prompt rewrites

planning:
  audio_listen: auto             # auto | always | never (1-call MP3 listen when planner is text-only)
  # audio_llm:                   # optional; defaults to qc.llm when qc.llm is audio-capable (e.g. gemini)
  #   provider: gemini
  #   model: gemini-2.5-flash
  # shots_llm:                   # optional separate model for batched shot direction; defaults to top-level llm
  #   provider: anthropic
  #   model: claude-haiku-4-5

qc:
  llm:                           # optional separate model for Vision QC; defaults to top-level llm
    provider: gemini
    model: gemini-2.5-flash

# retry:
#   llm:                         # optional lighter model for retry prompt rewrites; defaults to top-level llm
#     provider: gemini
#     model: gemini-2.5-flash
```

- When `qc.llm` is omitted, `VisionJudge` uses the top-level `llm`.
- When `planning.audio_listen` is `auto` (default) and the main planner does not accept audio input (e.g. Anthropic or OpenAI), `mvd plan` runs a single native-MP3 listening call using `planning.audio_llm` (falling back to `qc.llm` if audio-capable) to capture meter, timbre, and vocal delivery before writing the Visual Bible. Set `planning.audio_listen: never` to skip it.
- Backends receive provider-agnostic prompt-cache hints (`cache_system` unconditionally on Vision QC, audit, repair, and glitch-guard calls, and on batched shot direction when opt-in `planning.stable_batch_cache_prefix: true` is enabled), per-call `max_tokens` ceilings (widened for structured Vision QC verdicts), reasoning-effort hints, and cross-shot JPEG image-block caching to reduce latency and token cost without model-specific configuration.

Set `llm.stream: true` when an `openai` or `openai_compatible` server sits behind a reverse proxy that drops idle connections (for example Cloudflare's 100-second HTTP 524 in front of RunPod vLLM): the reply then arrives in chunks that keep the connection alive. The whole reply is still bounded by `llm.timeout_seconds` and capped at 16 MiB, and a server that ignores `stream: true` and answers with plain JSON is handled too. Other providers ignore the setting.

| Provider | For | Key variable | Default address |
|---|---|---|---|
| `anthropic` | Claude models | `ANTHROPIC_API_KEY` | the SDK default |
| `openai` | OpenAI models | `OPENAI_API_KEY` | `https://api.openai.com/v1` |
| `gemini` | Gemini models | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | Google's Generative Language API |
| `ollama` | Local or remote models served by Ollama (e.g. `qwen2.5vl:7b`, `gemma3:12b`, or any vision model) | none | `${MVD_LLM_URL:-http://localhost:11434}` |
| `openai_compatible` | LM Studio, llama.cpp server, vLLM, OpenRouter and similar | optional (`api_key_env`) | **`base_url` or `MVD_LLM_URL` is required** |

The default is a local Ollama model (`gemma3:12b`), so nothing leaves your machine and no API key is needed. Install [Ollama](https://ollama.com), then run `ollama pull gemma3:12b` and `mvd llm-check`. Model names change often, so use the name your provider or local server lists. `llm.model` has a default only for `ollama`. For any other provider the config is rejected until you name a model, so a forgotten model never reaches the server as an Ollama name. Examples:

```yaml
llm: {provider: anthropic, model: <claude model name>}
llm: {provider: gemini, model: <gemini model name>}
llm: {provider: openai, model: <openai model name>}
llm: {provider: ollama, model: <a local model that accepts images>}
llm: {provider: openai_compatible, base_url: "http://localhost:1234/v1", model: <loaded model>}
```

**Test it first.** `mvd llm-check` sends one tiny JSON request and one request with a test image (a blue square) and reports each result, so a wrong key, model name or server address, or a text-only model, shows up in seconds instead of mid-run. It exits with an error if the JSON test fails, or if the image test fails while `qc.vision_enabled` is true. With `qc.vision_enabled: false` the image test is skipped. `mvd validate` also checks that the key variable is set.

**The model should accept images.** The vision checks send frames and the reference sheet. With a text-only model, set `qc.vision_enabled: false`. Planning and prompt rewrites still work, but you lose the checks that catch a wrong costume, a mirrored mark and malformed hands. If you forget, the app turns the vision checks off after the server rejects the first image, with one warning and a note in each affected check, instead of failing every attempt.

**Audio-capable models (optional).** Backends that accept audio input (such as `gemini`) automatically receive a compact mono MP3 of `inputs/mix.wav` during `mvd prepare` and `mvd plan` to deepen musical-style and song-meaning interpretation. Other providers automatically fall back to text-only prompts enriched with the extracted acoustic `musical_features` summary.

### Local Models

- **Verified local setup (Ollama), the default.** Planning, vision checks and prompt rewrites ran on a local Ollama model with no API key. `llm.timeout_seconds` defaults to 600 so a slow or busy GPU does not time out:

  ```yaml
  llm:
    model: gemma3:12b        # accepts images; use whatever your Ollama lists
  ```

  Run `mvd llm-check` first. Install with `pip install -e ".[qc,align,ui,dev]"`; the `anthropic` extra is only needed for `llm.provider: anthropic`.
- **One Ollama model at a time.** If another job holds a large model in Ollama, the vision checks queue behind it and time out, and a model that does not fit in memory alongside it makes things worse (a 21 GB model next to `gemma3:12b` did not fit in 39 GB). Pause the other job, or restart Ollama if requests hang.
- Ollama's default context window is small, and a server may silently drop the start of a prompt that does not fit. The `ollama` provider sets the window per request (`16384` by default, `llm.context_tokens` to change it) and warns when the server reports that the prompt filled it. The `openai_compatible` provider cannot set it: configure the window in the server.
- Use fewer shots per request (`5` to `10`) so each reply stays short and valid.
- A model that writes `<think>` reasoning before its answer is handled: the reasoning is ignored.
- Small differences in how a model spells the shot choices are accepted ("Close-up" for `close_up`, "B-roll" for `broll`). A value that means nothing is still rejected.
- Small vision models are usually more lenient than large ones, so expect more false passes from the vision checks. Compare against clips you have labeled before trusting them.

### How Failures Behave

- Invalid JSON: the model is asked once to correct it, quoting the error.
- A reply cut off at `max_tokens`: an error that tells you to raise `llm.max_tokens` or lower `llm.shots_per_request`. It is not retried, since another try would be cut off the same way.
- A shot batch the model cannot direct: those shots get rule-based direction and a warning, and planning continues. A failed visual bible stops planning, because everything depends on it.
- **API keys & project-local `.env`:** Never put API keys in `project.yaml`. You can either export them in your shell (`export OPENAI_API_KEY=...`) or let interactive `mvd setup` save them into `<project>/.env` (created atomically with `0600` owner-only permissions and added to `<project>/.gitignore`). Project `.env` files are loaded per-project (without mutating `os.environ`), accept only standard LLM key names, `COMFY_*`, and safe `MVD_*` variables, and shell exports always take precedence over `.env`.
- **Quota & billing limits vs. transient rate limits:** Temporary per-minute rate limits (`429`) and transient 5xx/connection errors default to 3 total attempts (`1` initial request + `2` retries with `Retry-After` backoff when `llm.max_retries` is `null`; setting `llm.max_retries: N` runs `1 + N` total attempts and `0` disables retries). Hard account quota or billing exhaustion (such as `insufficient_quota`, `credit balance is too low`, `exceeded your current quota`, or HTTP `402`) fails immediately without wasted retries (`LLMQuotaError`) and counts toward the unavailable circuit breaker so long runs do not hammer an exhausted account.
- **Missing credentials:** A missing API key stops the command at the start and names the environment variable to set.
- **Before a generation run** the app sends the model one tiny request (`ping_llm`). If the server is unreachable, the key is rejected or the model does not exist, `mvd stills`, `mvd videos`, `mvd run`, `mvd repair-still`, and `mvd regenerate-still` stop before any GPU time is spent, and say how to fix it or to set `llm.enabled: false`.
- **During a run**, short provider spikes (`429` rate limits, `502`/`503`/`504` gateway or overload errors, timeouts) are retried up to `qc.vision_transient_retries` times (default `2`) inside each vision check with jittered backoff and never count toward turning vision checks off. If the model is unavailable three times in a row for a lasting reason (unreachable, connection refused, key rejected, model not found, or quota/billing exhausted), the vision checks turn off for the rest of the run with one warning. An invalid reply from a working model never counts toward that: the next request may be fine.
- **Unverified shots never pass silently.** Whenever the vision model could not check an asset, `vision_spec` is recorded as a hard failure with detail `vision unverified: <reason>` (and `metrics.vision_unverified: 1.0`), not as skipped. These failures never trigger in-place still repairs, prompt rewrites, profile escalations or model-limit stops. Once vision checks are off for the run, an asset whose only hard failure is `vision unverified` goes straight to review (`exhausted_reason: vision_unverified`) instead of spending more generations it could never pass. Generate those shots again once the model is fixed. Only `qc.vision_enabled: false` and a model that does not accept images record the vision checks as skipped.
- A server that rejects `response_format` is asked again without it, once, and the app remembers.

### Privacy and Cost

With a cloud provider, your lyrics, style brief and shot descriptions are sent to it, and so are generated frames and reference sheets while vision checks are on. A local model keeps everything on your machine. The quality thresholds were not calibrated for any particular model, so re-check them on labeled clips after you switch.
