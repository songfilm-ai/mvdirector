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

Semver applies (`v2.0.0+`; manifests are written at `MANIFEST_SCHEMA_VERSION = 2` while `SUPPORTED_MANIFEST_SCHEMA_VERSIONS = (1, 2)` keeps v1 manifests readable via the fallback path). Breaking changes to these public names require a major release, and the changelog lists every change. These names are public:

| Name | Purpose |
| --- | --- |
| `mvdirector.api` | One function per pipeline stage (`analyze`, `plan`, `audit_reference_sheet`, `audit_cross_shot_stills`, `lint_assets`, `list_bundled_profiles`, `generate`, `generate_dual_plates`, `lock_dual_plates`, `lock_plate_panel`, `edit_plate`, `select_canary_shot`, `upscale`, `attempt_stats`, `approve`, `reject(..., attempts=...)`, `assemble`, `export_timeline`, `post_assemble`, `export_captions`, `merge_or_delete_shot`, `clean`, etc. — see `api.__all__`). Generation and upscale functions accept optional `cancel_event`, `max_gpu_seconds`, and `max_wall_seconds` guardrails, and `generate`, `regenerate_still`, `repair_still`, and `upscale` accept `hold_project_lock` (see [Lock-free renders](#lock-free-renders-hold_project_lockfalse)); `generate`, `regenerate_still`, and `repair_still` also accept `overlay_hook`, `prompt_event_sink`, `attempt_cost_estimator`, and `qc_llm_cost_estimator`, and `generate` additionally accepts `pre_escalation_tie_breaker`, `shot_workflow_overrides`, and `video_params_hook` (`plan` and `plan_shots_from_treatment` accept `prompt_event_sink`). In Mix Mode, `assemble` also accepts `reclaim_disk` and `prune_segments_after_mux` ([disk footprint](pipeline-and-qc.md#long-form-mix-mode-mode-mix)). |
| `mvdirector.shot_edit` | Model-agnostic shot timeline editing (v2.15.0): `merge_or_delete_shot_in_manifest()` / `merge_or_delete_shot_in_manifest_dict()` remove a shot and fold its span into the `prev` or `next` neighbor with zero gaps or overlaps, keep the neighbor's still, invalidate and supersede only the neighbor's video, fold lyrics and mute spans, clean chapter, draft-grid and cutaway references, and return a validated `Manifest` without mutating the input (raising `ShotMergeError` with a suggested HTTP `status`). `resolve_max_merged_shot_seconds(config)` gives the duration cap. `api.merge_or_delete_shot(project, shot_id, merge_into=...)` applies it under the project run lock and saves atomically. |
| `mvdirector.captions` | Non-burned lyric captions and single-song YouTube chapters (v2.15.0): `build_caption_cues`, `format_srt`, `format_vtt`, `build_song_chapters`, `format_song_youtube_chapters`, and `write_caption_sidecars` (atomic, project-root-confined). `api.export_captions(...)` and `mvd captions` wrap them. |
| Style & staging helpers (v2.19.0) | `api.is_realistic_visual_style(*texts, is_realistic_style=None)` / `api.is_manifest_realistic_style(manifest)` (the typed flag wins over style prose) and `api.check_solo_lipsync_listener_bleed_risk(manifest, shot_ids=None)` returning `ListenerBleedWarning`s. `api.lock_reference(..., layout=...)` takes an explicit sheet layout (`row`, `grid`, `columns`, `headless_3panel`, `auto`). |
| Reference upload & provenance helpers (v2.20.0) | `api.check_upload_style_domain_mismatch(project, photos, *, style_texts=None, is_realistic_style=None, min_confidence=0.65, llm_client=None)` returns an `UploadStyleDomainCheckResult` (`uploaded_medium`, `confidence`, `target_is_realistic`, `mismatch_detected`, `recommendation`: `preserve_original` / `restyle_all_angles` / `unknown`, `recommended_preserve_uploaded_angles`, `warning`, `skipped`, `skip_reason`); `api.classify_source_portrait_medium(project, photos, *, llm_client=None)` returns the raw `SourcePortraitMediumVerdict` (`PortraitMedium`: `photorealistic` / `stylized` / `unknown`) or `None`. Both fail open when Vision QC is unavailable. `api.seed_reference_from_photos(..., check_upload_domain=False, llm_client=None)` fills `SeedReferenceResult.domain_check` when enabled. `api.mark_reference_sheet_panels_replaced(sheet, replaced_panels, ...)`, `api.audit_post_composition_reference_sheet(project, image, replaced_panels, *, state=None, character=None, min_score=0.70, source_sidecar_path=None, write_sidecar=True, llm_client=None)` (returning `ReferenceSheetPostCompositionResult` with `post_composition_audit`: `PostCompositionAuditStatus`) and `api.read_reference_sheet_qc_sidecar(image)` manage the sheet's `<image>.qc.json` after verbatim panel replacement ([details](pipeline-and-qc.md#character-reference-sheets--turnaround-videos)). |
| Mix mux disk helpers (v2.20.0) | `mvdirector.mix_assemble.estimate_mix_output_bytes(segment_paths, video_seconds)` and `check_mix_mux_disk_space(output_dir, estimated_output_bytes, *, faststart_multiplier=2.5, single_pass_multiplier=1.15)` (returning a frozen `MixDiskSpacePlan`: `free_bytes`, `estimated_output_bytes`, `faststart_required_bytes`, `single_pass_required_bytes`, `use_faststart`, `sufficient`) are the pre-flight used by `assemble_mix(..., reclaim_disk=None, prune_segments_after_mux=False)`. |
| Typed motion facts (v2.21.0) | `ShotSpec.motion_facts` (`MotionFacts`, manifest field) adds optional `actor_contact` (two or more characters make physical contact in one take) and `state_change` (a visible mid-shot physical state change such as a spill, shatter or garment change) booleans. Like the other facts they are valid only while `prose_hash` matches the shot's prose, and unset values are left out of the saved manifest. `MotionFacts` forbids unknown keys, so mvdirector 2.20.1 and older reject a manifest in which either field is set; upgrade every reader before writing them. `schemas/manifest.schema.json` includes both fields. |
| `use_profile_filter` / `ProfileFilterHook` | `ContextVar`-scoped workflow profile eligibility filter (`mvdirector.api.use_profile_filter`) letting host applications enforce custom routing or policy checks without embedding host-specific gating in OSS core. |
| `Project` | A workspace folder plus its config, state store and asset storage. |
| `StateStore` | Where `analysis` and `manifest` live, plus the single-writer lock. |
| `AssetStorage` | Hook for synchronizing the local workspace with external storage. |
| `ComfyEndpointProvider`, `StaticComfyProvider` | Where each stage gets its `ComfyClient` (including `ComfyClient.interrupt()` and cooperative `cancel_event` cancellation raising `ComfyCancelledError`, plus `ComfyTimeoutError`). |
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
- **`patch_shots(shot_updates, ...)`** *(optional)*: incremental shot-level persistence invoked by `Project.merge_shot_updates()`, returning `(patched_ok, manifest)` (falling back to a locked manifest reload and full save when `patched_ok` is falsy).

### `AssetStorage`

`pull()` runs in the caller's thread when a stage that reads or writes workspace files opens
the project through `api`, before any lock is taken. State-only stages (status, approve, reject,
reports) skip it. `push()` runs before every manifest save; if `push()` raises, the manifest is
not saved. Stages that write files without saving the manifest (candidate generation for
references, plates and props, and `assemble`) call `push()` themselves before returning. `push()`
must be safe to call repeatedly. Optional `push_paths(paths) -> bool` lets
`Project.merge_shot_updates()` upload only newly written shot assets (falling back to `push()` when
it returns `False`). `LocalAssetStorage` is a no-op.

### `ComfyEndpointProvider`

`lease(project)` returns a context manager that yields a `ComfyClient`. The default
`StaticComfyProvider` uses `comfy.base_url` from the project config. Stages that generate acquire
the writer lock before calling `lease(project)` (unless called with `hold_project_lock=False`; see
below). Providers that manage heterogeneous worker pools can also implement
`ProfileAwareComfyProvider` (`lease_for_profile(project, *, profile_id, vram_class)`) or
`ShotAwareComfyProvider` (`lease_for_shot(project, *, shot_id, profile_id=None, vram_class="", asset_kind="")`,
plus optional duck-typed `shot_pool_limit`), which `ShotRunner` uses automatically with fallback to
`lease(project)`. Pass a custom provider as `comfy_provider=` to any `api` function that talks to
ComfyUI.

### Wiring it together

```python
from mvdirector import api, Project

project = Project.open(workspace, state=MyStateStore(), storage=MyAssetStorage())
api.generate(project, kinds, comfy_provider=MyComfyProvider())
```

Every `api` function accepts a `Project` in place of a folder path. A `review_mode=` override
applies to that call only; the `Project` you pass in is never modified.

### Lock-free renders (`hold_project_lock=False`)

By default `generate`, `regenerate_still`, `repair_still` and `upscale` hold the writer lock for
the whole run. Pass `hold_project_lock=False` to hold it only for short manifest reads and merges,
so other writers (prompt edits, approvals, renders of other shots) can change the project while
GPU work runs. In this mode each save calls `Project.merge_shot_updates(...)`, which reloads the
newest manifest and writes back only the shot fields the run changed (using
`compute_shot_field_diff`). On failure before any attempt is recorded, lock-free `regenerate_still`
rolls back only the target shot via `merge_shot_updates` against explicit rollback baselines so
concurrent sibling shot edits survive and sparsely omitted keys (such as `reviewer_reset` and
`retry_override`) are cleanly removed. An upscale finished for a take that is no longer selected is thrown
away rather than attached. `Project.acquire_run_lock(wait_seconds=...)` is the short-wait lock
used for these merges.

In this mode the host must coordinate what the lock used to guarantee:

- Do not run two renders on the same shot at once. Each run's changes win on the fields it
  touched, so the attempts of one run would overwrite the other's.
- Do not run `clean(delete=True)` while a lock-free render is in progress. A file the render has
  written but not yet recorded in the manifest looks orphaned and would be deleted.

The default (`hold_project_lock=True`) behaves exactly as before.

### Host hooks (profile filtering, prompt overlays, telemetry, cost, and remote QC)

Host applications embedding `mvdirector` can plug in additional runtime hooks without modifying OSS
core internals:

- **Profile filtering (`mvdirector.api.use_profile_filter`):** Bind a `ProfileFilterHook` in a
  `ContextVar` scope to approve or exclude workflow profiles based on host-level policies or
  `profile.extensions` metadata.
- **Prompt overlays & validated rules (`overlay_hook`, `RuleProposal`):** Pass a
  `PromptOverlayHook` to `api.generate`, `api.regenerate_still`, or `api.repair_still` to inject
  scoped directives (section styles, co-director cues, diegetic text) into Stage 2 resolution
  (`resolver.py`) while respecting Tier 0 hard constraints. Validate persisted org/project learned
  rules with `validate_rule_proposal(RuleProposal(...))` before activating them.
- **Privacy-safe prompt telemetry (`prompt_event_sink`):** Pass a `PromptEventSink` to `api.plan`,
  `api.plan_shots_from_treatment`, `api.generate`, `api.regenerate_still`, or `api.repair_still` to
  receive strictly typed `PromptQualityEvent` records containing bounded enum/slug tokens only (no
  raw prose, lyrics, or secrets).
- **Per-attempt & QC LLM cost estimation (`attempt_cost_estimator`, `qc_llm_cost_estimator`):** Pass
  callables to `api.generate`, `api.regenerate_still`, or `api.repair_still` so `ShotRunner`
  accumulates completed retry spend AND per-shot QC/rewrite LLM spend onto `Shot.qc_retry_cost_usd`,
  gates autonomous QC retries (including escalations, pre-escalation tie-breakers, automatic still
  restarts, and lip-sync fallbacks) against `retry.max_qc_cost_per_shot_usd` via
  `RetryPolicy.can_afford_qc_retry()` (exhausting with `exhausted_reason="qc_cost_limit"` while
  always allowing initial renders and explicit human redos — tracked via sparsely serialized
  `AssetState.reviewer_reset`, set on rejections, repairs, recreations, and take swaps and
  self-healed on `approve`/`accept_still` for pending superseded videos), and attributes incremental
  `cost_delta_usd` telemetry without double-counting.
- **Pre-escalation QC tie-breaker (`pre_escalation_tie_breaker`):** Pass a vendor-agnostic
  `PreEscalationTieBreaker` (from `mvdirector.qc.tiebreaker`) to `api.generate` or `ShotRunner` to
  adjudicate lip-sync-only video failures (receiving the rendered MP4 path, vocal audio slice, and
  prior `QCReport`) before burning a GPU retry or `lipsync_fallback`, with tie-breaker cost gated
  and accrued under `retry.max_qc_cost_per_shot_usd`. While a tie-breaker is configured, a lip-sync
  hard failure no longer short-circuits vision/identity QC (`qc.skip_vision_on_hard_fail`) on
  lip-sync shots, and a clip whose vision QC was skipped is never sent to the tie-breaker, so a
  rescue cannot promote a take that vision QC never graded. Rescues are re-scored against the
  same bar the gate used (including `qc.opening_threshold_margin`).
- **Per-shot workflow & parameter hooks (`shot_workflow_overrides`, `video_params_hook`):** Pass
  `shot_workflow_overrides` to `api.generate` to override the resolved workflow per shot across
  heterogeneous worker pools, or `video_params_hook` to inject host-level video generation
  parameters before ComfyUI dispatch without modifying OSS core.
- **Remote deterministic QC (`mvdirector.qc.remote.use_remote_local_qc`):** Bind a
  `RemoteLocalQCExecutor` so deterministic `ImageQC`/`VideoQC` checks (dimensions, sharpness, face
  presence/framing, lip-sync, temporal, continuity) run on an out-of-process worker without loading
  face or lip-sync models in the host process (falling back lazily in-process if the executor
  returns `None`).

### Entry-point plugins (`plugins`)

Optional downstream extensions can register Python entry points in six groups without modifying
`mvdirector`:

- `mvdirector.qc_checks` (`plugins.qc_checks`) — extra video QC checks `(frames, fps, shot, manifest, audio_slice) -> list[CheckResult]`.
- `mvdirector.qc_tiebreakers` — vendor-agnostic pre-escalation lip-sync QC tie-breaker factories (`PreEscalationTieBreaker`).
- `mvdirector.audio_conditioners` (`plugins.audio_conditioner`) — conditioning-only vocal DSP for `LIPSYNC` shots (QC still scores the raw slice).
- `mvdirector.pacing` (`plugins.pacing`) — post-processing of cut timestamps, re-validated against min/max clip rules with fallback on error.
- `mvdirector.clip_selectors` (`plugins.clip_selector`) — selects `Attempt.optimal_in_offset` within handle slack on non-lip-sync shots.
- `mvdirector.post_assemble` (`plugins.post_assemble`) — sequential post-assembly finishing hooks run by `mvd post` / `api.post_assemble()` (ships with built-in `framing_overlays` and `device_transitions`).

Config refers to plugins by registered allowlisted name (`^[a-z][a-z0-9_]{0,63}\Z`), never by import path.

## Security warnings

The default config trusts the caller running the CLI: endpoints, workflow files and `${ENV}`
expansion come from `project.yaml`. Do not pass untrusted `project.yaml` files without locking
down `comfy.base_url`, `llm.base_url`, workflow files and environment expansion.

Several `api` functions accept filesystem paths outside the project directory: `image`, `video`
and `style_ref` (copied into the project), `labels` (read), and `output` and `directory`
(written). Validate or constrain those paths to a trusted directory before calling from untrusted
inputs.
