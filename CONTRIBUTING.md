# Contributing to mvdirector

Thank you for your interest in contributing to `mvdirector`! This document covers local development setup, quality gates, and architectural conventions.

## Development Setup

Requires Python 3.11+ (Python 3.12 recommended) and `ffmpeg` / `ffprobe` on your `PATH`.

**macOS / Linux:**

```bash
brew install ffmpeg                       # or: sudo apt-get install ffmpeg
python3 -m venv .venv
source .venv/bin/activate
pip install -c constraints.txt -e ".[dev,qc,align,ui]" pip-audit
```

**Windows (PowerShell):**

```powershell
winget install Python.Python.3.12 Gyan.FFmpeg
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1              # if blocked, run: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -c constraints.txt -e ".[dev,qc,align,ui]" pip-audit
```

## Running Checks Before Opening a Pull Request

Every pull request must pass the full test suite, linter, formatter, and type checker:

```bash
# 1. Run the test suite (requires ffmpeg)
pytest

# 2. Check linting and formatting
ruff check .
ruff format --check .

# 3. Run static type checking
mypy

# 4. Run repository boundary and prompt-pipeline CI gates
python scripts/check_oss_model_agnostic.py
python scripts/check_prompt_writers.py
python scripts/verify_prompt_candidate.py
python scripts/count_prompt_regexes.py --max-total 327

# 5. Dependency vulnerability check (`pip-audit` is installed separately from `.[dev]`)
pip-audit --ignore-vuln CVE-2026-137940
```

### Test-run options

- `pytest -n 4 --dist worksteal` runs the suite in parallel (as CI does); each worker gets its own
  Numba JIT cache directory.
- Optional heavy ML/DSP extras (`faster_whisper`, `blind_rt60`, `mosqito`, `torchcrepe`,
  `silero_vad`, `beat_this`, `transformers`) are blocked during tests so local runs match CI's
  deterministic CPU fallbacks, even when they are installed. Set `MVD_TEST_ALLOW_ML=1` to test
  against the real packages.
- `MVD_TEST_SHARD=i/n` (for example `2/4`) runs a deterministic 1/n slice of the suite, balanced by
  the per-test timings recorded in `tests/.test_durations.json`; CI runs four shards per Python
  version. After adding or reshaping slow tests, refresh the timings with a full run:
  `MVD_STORE_DURATIONS=1 pytest -n 4 --dist worksteal` (tests missing from the file count as fast).
- `MVD_NUMBA_SEED_CACHE=<dir>` seeds each worker's Numba cache from a pre-warmed directory to skip
  cold JIT compilation.

## Changing `models.py` or `timeline.py` (Schemas & Examples)

`schemas/manifest.schema.json`, `schemas/analysis.schema.json`, `schemas/timeline.schema.json`, and `examples/*.example.json` are tested against the Pydantic models in `src/mvdirector/models.py` and `src/mvdirector/timeline.py` (`tests/test_schemas.py`).

If you add or modify fields in `src/mvdirector/models.py` or `src/mvdirector/timeline.py`:

1. Give new fields sensible defaults so existing manifests remain valid where possible.
2. If you make a breaking change to `Manifest`, bump `MANIFEST_SCHEMA_VERSION` and add a `mode="before"` migration validator so older manifests upgrade cleanly in memory.
3. Regenerate the JSON Schemas and commit the result:
   ```bash
   mvd schema schemas
   ```
4. Update `examples/manifest.example.json` or `examples/analysis.example.json` if needed and run `pytest tests/test_schemas.py`.

## Architectural Conventions

- **State lives in `manifest.json` and `analysis.json`, never in memory between commands.** Always use `project.save_manifest()` or `project.edit_manifest()` so writes go through the `StateStore` and respect the writer lock.
- **Keep external systems behind protocols or injectable transports.** `LLMClient`, `FaceAnalyzer`, `MouthTracker`, and `ComfyClient` (via `httpx.BaseTransport`) allow deterministic unit and integration tests without live cloud APIs or GPUs.
- **Raise `MVDError` subclasses for expected operational errors.** Anything that a user can hit through configuration, network, or media issues should raise an `MVDError` subclass (`src/mvdirector/errors.py`) with an actionable message rather than a raw traceback.
- **Keep prompts, resolution, and thresholds as data.** Prompt templates and v2.0 compilation belong in `src/mvdirector/planning/{prompts,resolver,renderer}.py` and `src/mvdirector/qc/vision.py`; mutate shot prompt specs only through `models.update_shot_spec()` (`scripts/check_prompt_writers.py` enforces this in CI), and keep configurable thresholds in `src/mvdirector/config.py`.
- **Licensing & Contributor License Agreement (CLA).** `mvdirector` is licensed under the [MPL-2.0](LICENSE). Every new source file (`.py` and `docker/*.sh` scripts) must start with the three-line MPL notice used in the existing files; `tests/test_license_headers.py` fails if one is missing. All outside contributions require agreement to the [SongFilm Contributor License Agreement](CLA.md).
- **Trademarks.** `mvdirector` and `SongFilm` are trademarks of SongFilm. See [TRADEMARK.md](TRADEMARK.md) for permitted and restricted uses.
- **Maintain commercial-safe defaults.** Default dependencies and `qc` settings (`qc.face_backend: mediapipe`) must remain under permissive open-source licenses (MIT / BSD / Apache-2.0). Non-commercial research dependencies must stay opt-in.
