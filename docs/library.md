# Using mvdirector as a library

The `mvd` command is a thin front end over `mvdirector.api`. Anything the CLI does, a script,
notebook or worker can do by calling the same functions.

```python
from pathlib import Path
from mvdirector import api
from mvdirector.models import AssetKind

project_dir = Path("my-song")
api.analyze(project_dir)
api.plan(project_dir)
result = api.generate(
    project_dir,
    [AssetKind.STILL, AssetKind.VIDEO],
    observer=lambda event: print(event.kind, event.shot_id),
)
print(api.assemble(project_dir))
```

Hosts that transcribe lyrics outside the process (for example on a GPU worker) can pass their own
transcriber to `analyze`. Any object with a `transcribe(audio_path) -> Transcript` method (the
`mvdirector.audio.lyrics.Transcriber` protocol) works; mvdirector then skips constructing the local
Whisper model. Word timestamps already supplied through `inputs.word_timestamps` still win.

```python
api.analyze(project_dir, transcriber=MyRemoteTranscriber())
```

Functions raise `mvdirector.MVDError` (or a subclass) on failure and return data instead of
printing. `generate` reports progress through one callback, `observer`, which receives a
`RunEvent` for each preflight `warning`, the `qc_summary` (active and skipped checks), and every
phase, attempt, pass and exhaustion. Callers can subscribe to this stream to log or forward
progress.

## Public surface

Semver applies (`v1.0.0+`). Breaking changes to these public names require a major release, and the changelog lists every change. These names are public:

| Name | Purpose |
| --- | --- |
| `mvdirector.api` | One function per pipeline stage (`analyze`, `plan`, `audit_reference_sheet`, `lint_assets`, `list_bundled_profiles`, `generate`, `generate_dual_plates`, `lock_dual_plates`, `select_canary_shot`, `upscale`, `attempt_stats`, `approve`, `reject(..., attempts=...)`, `assemble`, `clean`, etc. — see `api.__all__`). Generation and upscale functions accept optional `cancel_event`, `max_gpu_seconds`, and `max_wall_seconds` guardrails. |
| `Project` | A workspace folder plus its config, state store and asset storage. |
| `StateStore` | Where `analysis` and `manifest` live, plus the single-writer lock. |
| `AssetStorage` | Hook for synchronizing the local workspace with external storage. |
| `ComfyEndpointProvider` | Where each stage gets its `ComfyClient` (including `ComfyClient.interrupt()` and cooperative `cancel_event` cancellation raising `ComfyCancelledError`, plus `ComfyTimeoutError`). |
| `Manifest`, `Analysis`, `RunEvent`, `MVDError` | Data and error types (`MVDError` subclasses include `BudgetExceeded`, `ComfyTimeoutError`, `ComfyCancelledError`, etc.). |

Everything else, including `mvdirector.generation`, `.qc`, `.planning` and `.comfy.client`, is
internal and may change in any release. If you need something from there, open an issue so it can
be promoted to the public surface.

## Extension points

The engine works on a local workspace folder, because ffmpeg, OpenCV and ComfyUI uploads need
real files. Three small protocols let callers plug in custom persistence, storage, or endpoint
selection without forking the engine.

### `StateStore`

Owns `analysis.json`, `manifest.json`, the writer lock and a stable `project_id`.
`LocalStateStore` (the default) uses local files and a PID lock.

Custom implementations must provide:

- **`lock()`**: context manager providing exclusive write access and raising `ProjectLocked` when
  already held.
- **`project_id`**: a stable string identity used to namespace ComfyUI uploads (the local store
  persists a random id in `.mvd_id`; return `""` to derive one from the config).
- **`save_manifest(manifest)`**: persists the given `Manifest`; `Project` stamps `updated_at`.

### `AssetStorage`

`pull()` runs in the caller's thread when a stage that reads or writes workspace files opens
the project through `api`, before any lock is taken. State-only stages (status, approve, reject,
reports) skip it. `push()` runs before every manifest save; if `push()` raises, the manifest is
not saved. Stages that write files without saving the manifest (candidate generation for
references, plates and props, and `assemble`) call `push()` themselves before returning. `push()`
must be safe to call repeatedly. `LocalAssetStorage` is a no-op.

### `ComfyEndpointProvider`

`lease(project)` returns a context manager that yields a `ComfyClient`. The default
`StaticComfyProvider` uses `comfy.base_url` from the project config. Stages that generate acquire
the writer lock before calling `lease(project)`. Providers that manage heterogeneous worker pools
can also implement `ProfileAwareComfyProvider` (`lease_for_profile(project, *, profile_id, vram_class)`),
which `ShotRunner` uses automatically with fallback to `lease(project)`. Pass a custom provider as
`comfy_provider=` to any `api` function that talks to ComfyUI.

### Wiring it together

```python
from mvdirector import api, Project

project = Project.open(workspace, state=MyStateStore(), storage=MyAssetStorage())
api.generate(project, kinds, comfy_provider=MyComfyProvider())
```

Every `api` function accepts a `Project` in place of a folder path. A `review_mode=` override
applies to that call only; the `Project` you pass in is never modified.

### Entry-point plugins (`plugins`)

Optional downstream extensions can register Python entry points in four groups without modifying
`mvdirector`:

- `mvdirector.qc_checks` (`plugins.qc_checks`) — extra video QC checks `(frames, fps, shot, manifest, audio_slice) -> list[CheckResult]`.
- `mvdirector.audio_conditioners` (`plugins.audio_conditioner`) — conditioning-only vocal DSP for `LIPSYNC` shots (QC still scores the raw slice).
- `mvdirector.pacing` (`plugins.pacing`) — post-processing of cut timestamps, re-validated against min/max clip rules with fallback on error.
- `mvdirector.clip_selectors` (`plugins.clip_selector`) — selects `Attempt.optimal_in_offset` within handle slack on non-lip-sync shots.

Config refers to plugins by registered allowlisted name (`^[a-z][a-z0-9_]{0,63}$`), never by import path.

## Security warnings

The default config trusts the caller running the CLI: endpoints, workflow files and `${ENV}`
expansion come from `project.yaml`. Do not pass untrusted `project.yaml` files without locking
down `comfy.base_url`, `llm.base_url`, workflow files and environment expansion.

Several `api` functions accept filesystem paths outside the project directory: `image`, `video`
and `style_ref` (copied into the project), `labels` (read), and `output` and `directory`
(written). Validate or constrain those paths to a trusted directory before calling from untrusted
inputs.
