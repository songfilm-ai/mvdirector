# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [Semantic Versioning](https://semver.org/). From `1.0.0` on, a breaking change to the public API (the `mvd` CLI, `mvdirector.api`, `project.yaml`, or the manifest schema) needs a new major version.

## [Unreleased]

Model-agnostic core, fully backwards compatible. The pipeline's own logic no longer names, detects,
or special-cases any image or video model: everything it needs comes from each workflow's bindings
`profile` block and `project.yaml`. Every model-specific behavior from 1.2 still works unchanged
through a deprecated compatibility layer (`mvdirector.compat.legacy`) that logs a warning naming
the model-agnostic replacement; that layer and the legacy templates are removed in 2.0.

### Added

- **Free-text prompt cues:** `comfy.still_prompt_cue` / `comfy.motion_prompt_cue` and per-workflow
  `prompt_dialect.still_cue` / `motion_cue` append exactly the wording you choose to composed still
  and motion prompts. Workflow cues override project cues.
- **Neutral starter bindings:** `mvd init` also scaffolds model-neutral `t2i`, `still`, `lipsync`,
  and `i2v` bindings whose grids come from `project.yaml`.
- **Grid presets:** `mvd setup --video-preset` accepts `8n+1`, `4n+1`, `exact`, and `custom`.
- **`mvd profiles --dir <folder>`** lists and policy-checks every bindings file in any folder.
- **Model-agnostic guard:** a test fails if a generation-model name appears in core code outside the
  deprecated compat layer.

### Deprecated (removed in 2.0)

- `comfy.prompt_profile` and `prompt_dialect.prompt_profile`: still accepted and translated into
  the identical cue text; reading `.prompt_profile` and the composers' `prompt_profile=` keyword
  still work. Set the explicit cue fields instead.
- Capability guesses from workflow file names (64px grid, NAG support, latent sizing): still applied
  below explicit metadata, with a warning when they change the result. Declare
  `resolution.size_multiple`, `capabilities.supports_nag`, and `capabilities.requires_latent_size`
  in the bindings `profile` block instead.
- The model-named `mvd setup --video-preset` keys and quantizer aliases: still accepted with the
  same settings. New projects keep the 1.2 default preset until 2.0.
- The model-specific bindings in `templates/workflows/` and the model-named default
  `comfy.workflows` entries: still shipped byte-identical and scaffolded by `mvd init`. 2.0 switches
  the defaults to the neutral starters; model-specific examples are maintained downstream.

### Changed

- Docs, the MCP bootstrap guide, and the ComfyUI Dockerfile no longer recommend specific models.

## [1.2.0] - 2026-12-03

Performance, color grading, and whitebox QA hardening release introducing pipelined GPU/QC concurrency over a dynamic DAG ready-queue (`comfy.max_concurrency` default `2`), five RGB-space Cinema LUT presets, a C-accelerated recursion-safe YAML loader, duet/rescue lip-sync routing (`lipsync_duet`, `lipsync_rescue`), automatic still restarts on `vision_character` failures, severe StableSyncNet hard-failure gating, superseded-clip protection (`AssetState.superseded_through`), project locking on `mvd analyze`, and assembly/audio/MCP/planning reliability fixes. Manifests from `1.0.0` and `1.1.0` load unchanged (`schema_version` `1`); `manifest.json` gains the optional `AssetState.superseded_through` field (with default `0`), so builds older than `1.2.0` cannot read manifests carrying it.

### Added

- **5 RGB-space Cinema LUT presets (`video.color_grade`):** added `kodak_2383`, `teal_amber`, `neon_noir`, `warm_35mm`, and `bleach_bypass` alongside the existing `portra_dusk`, `cinestill_night`, `faded_pastel`, `neutral_film`, and `none` grades.
- **Pipelined GPU dispatch & parallel QC over a dynamic DAG ready-queue:** separated `ShotRunner` into concurrent GPU (`mvd-gpu`) and QC (`mvd-qc`) thread pools when `comfy.max_concurrency > 1` so GPU workers release client leases right after ComfyUI downloads while SyncNet, MediaPipe, InsightFace, Vision QC, and `RetryPolicy.prepare` run concurrently with fine-grained locking. Replaced continuity wave barriers with a dynamic DAG ready-queue so `CONTINUE` children unlock as soon as their immediate predecessor finishes, while retries, `skin_fix`, and cutaway rescues re-queue at high priority.
- **Restart from a new still on a character miss (`retry.restart_still_on_character_fail`, default `true`):** when video attempt 1 fails the hard `vision_character` check, the shot regenerates its still (up to `retry.max_still_restarts`) instead of animating a mismatched character for its remaining retries.
- **Severe lip-sync floor (`qc.video.lipsync_severe_hard_min`, default `0.35`):** under `qc.lipsync_backend: stable_syncnet`, a correlation below this floor is a hard failure even when `lipsync_blocking` is false, and such a take is never kept as a "lip-sync only" failure. Set it to `0` for the previous behavior.
- **Duet and rescue lip-sync routing (`lipsync_duet`, `lipsync_rescue`):** optional `lipsync_duet` and `lipsync_rescue` workflows are used for simultaneous two-singer shots and after a severe lip-sync failure on LTX. Two-speaker InfiniteTalk graphs receive aspect-preserving mod-16 `latent_width`/`latent_height`, face-guided spatial masks (`mask_1`/`mask_2`), and `speaker_mode: two_speakers` (gated to duet shots or required bindings so solo shots on unified templates stay single-speaker).

### Changed

- **Default `comfy.max_concurrency` raised from `1` to `2`:** overlaps GPU rendering with background quality checks out of the box even against a single ComfyUI server (set `1` for strictly sequential execution).
- **Faster YAML loading:** `project.yaml`, benchmark configs and YAML tracklists now parse with libyaml's C parser (about 5x faster on `project.yaml`, 4x on large tracklists) while keeping safe-loading rules. Deeply nested YAML still fails with a clean "nests collections too deeply" error instead of crashing, which PyYAML's stock C loader would do. Without libyaml, loading falls back to PyYAML's pure-Python safe loader. A few malformed documents that the pure-Python parser accepted or rejected may now behave the other way, matching libyaml.
- **Repository metadata, governance & CI:** updated repository URLs to `songfilm-ai/mvdirector`, added `CLA.md` and `TRADEMARK.md`, standardized spelling to American English across source and docs, and parallelized `pytest` in CI via `pytest-xdist` (4 workers with isolated Numba caches).

### Fixed

- **A replaced still no longer gets an old clip back:** after a still was rejected, regenerated, restarted or reset from a sketch, an exhausted video could fall back to a clip animated from the *old* still. Those clips are now kept as history but never selected (`AssetState.superseded_through`, a new manifest field with a default, so existing manifests load unchanged).
- **`mvd analyze` takes the project lock:** it wrote `analysis.json` without it (unless `--tune`), so an analyze running beside `plan` or another MCP job could swap the beat grid mid-plan. It now fails fast with "Another run holds..." instead.
- **The stdio MCP server survives invalid UTF-8:** one undecodable byte on stdin crashed the server and ended the client's session; it is now a JSON-RPC parse error for that line, like the HTTP transport, and the line cap counts bytes.
- **No Hugging Face network calls from the CLAP pass:** `local_files_only` did not stop transformers' safetensors auto-conversion, so every `analyze` with a cached CLAP model queried the Hub and resolved weights from an unmerged `refs/pr/N` revision. The cache-only load now disables that (`DISABLE_SAFETENSORS_CONVERSION`, unless you set it yourself).
- **Non-UTF-8 files report clean errors instead of tracebacks:** a Latin-1 `lyrics.txt` in `analyze`, a `project.yaml` in `mvd setup` and tuning, a corrupted `.mvd_id`, and a previz plan. The lyrics file used only as a Whisper hint is skipped with a warning.
- **Assembly frame accuracy & mirror-pad alignment:** FFmpeg seek times are truncated (not rounded) to 0.1 ms so a 24 fps cut no longer skips a frame, intercut cursors advance in whole frames, transition pieces share the clip time base, and `audio_mirror_pad` aligns to the effective video frame grid.
- **Vision QC calibration, slot compaction & workflow guards:** active pass/fail thresholds are injected dynamically into `VisionJudge` scoring calibration (and failing checks never return empty details); `images.image_<N>` autogrow slots compact contiguously after pruning unused optional `LoadImage` nodes; headwear/hood wardrobe states stay consistent in reference-sheet prompts; `nag_enabled` is disabled on LTX lip-sync workflows; non-draft LTX dimensions snap to mod-64 when `size_multiple == 1`; distilled `ADJUST_PARAMS` step counts clamp cleanly; and `planner.py` deterministically repairs `< 1.5 s` wide shots and jump cuts.
- **Audio beat-phase folding, vocal windowing & style/lyric parsing:** half-tempo `fold_tempo` phase is weighted by onset strength so pickup beats do not invert beat phase; vocal windowing uses a 10 s local-peak window bounded by the noise floor so quiet whispered verses before belted choruses are preserved; and style exclusion (`no vocal chops` vs `no vocals`), role-dash singer/delivery parsing (`Female - Breathy` stays a single delivery note rather than creating a duet), section normalization (`Buildup`, `Middle-8`, `post-chorus`), and Vietnamese/Spanish language checks are tightened.
- **Malformed YAML values no longer crash with a traceback:** bad explicit tags (`!!int nope`, `!!bool maybe`, `!!timestamp x`), integers over 4,300 digits, and setup values containing undecodable characters now report a clean configuration error. A self-referencing alias (`extra: &r [*r]`) in `project.yaml` no longer crashes `mvd setup`, `mvd tune` or `mvd bench` with a `RecursionError`.

## [1.1.0] - 2026-12-01

Feature and hardening release adding the scored cutting engine with genre profiles, Beat 1 & meter tracking, key-anchored chord changes, rubato phrasing, L/J cuts, and per-cut transitions; Stage 1 Blind Gut Pass and Isolated Stem Autopsy audio analysis; shot-class workflow routing (`hero_video`, `broll_video`, `draft_video`, `plates_image`, `skin_fix`), dual set plates, `headless_3panel` sheets, chunked upscaling, and 1-shot `--canary` smoke testing; deterministic-first `VideoQC` ordering and decoy lip-sync scoring; concurrent candidate generation and upscaling; model-aware `llm.max_tokens` auto-detection; `mvd mcp` `mvdirector://bootstrap` onboarding; and CodeQL / Code Quality hardening across the codebase. Manifests from `1.0.0` load unchanged (`schema_version` `1`).

### Added

- **Parallel candidate generation (`comfy.max_concurrency`):** `render_candidate_batch` (reference sheets, set plates, and hero props) now renders candidate batches concurrently up to `comfy.max_concurrency`, preserving deterministic seed order and aborting queued workers on the first error.
- **Concurrent upscaling:** `mvdirector.api.upscale` and `generation.upscale.upscale_videos` take `max_concurrency` (default `comfy.max_concurrency`) and upscale that many shots at once. Each extra worker leases its own endpoint from a pooled `comfy_provider` (for example serverless); a static provider shares the primary client, so a single server behaves as before. Manifest saves and `on_shot_done` calls stay one at a time, results return in shot order, and the first failure stops shots not yet started.
- **Upscale resume:** an upscale pass now skips a shot whose result is still valid, so re-running after a stop, a failure or one re-approved shot only does the missing work instead of redoing every clip. Each result is stored with a fingerprint (`AssetState.upscaled_key`) of the workflow content (`WorkflowTemplate.digest()`), target size, fps, seed, source take and source size. A different workflow, size or take makes only the affected shots stale. `overwrite=True` (`mvd upscale --overwrite`) still redoes everything.
- **Oversize-clip guard:** when most source clips share one size and a clip is clearly larger with the same shape (for example a leftover 720p take among 576x320 drafts), the upscale scales it down to the usual size before upload, so one clip no longer costs several times as much or times out. The original file is never changed; the scaled copy is cached under `assets/cache/upscale_inputs/`. Smaller clips and clips of a different shape are left alone.
- **Decoy lip-sync scoring:** `qc.video.lipsync_decoy_shifts` (default empty, so off) scores each singing clip against its vocal circularly shifted by each amount, and passes lip-sync only when the real vocal beats the best shifted copy by more than `qc.video.lipsync_decoy_margin` (default `0.0`). `decoy_best` and `decoy_margin` are recorded on the `lipsync` check's metrics. Works with both backends; shifts must exceed `qc.video.lipsync_max_lag_seconds`, and shifts that wrap back into the lag window on a short clip are skipped.
- **`mvd bench lipsync`:** label-free benchmark of whether a lip-sync backend tells each rendered take's own vocal from the other singing shots' vocals (mean rank percentile, AUC, pass rates at `lipsync_min`, and optional decoy-rule pass rates), via `mvdirector.bench.lipsync.run_lipsync_benchmark`.
- **Keep vision-passing singing takes (`retry.keep_vision_passing_lipsync`, default `true`):** when a singing shot runs out of retries and its best take failed only the lip-sync check while passing Vision QC, that take is kept and queued for review (reasons `exhausted` and `lipsync`) instead of `retry.lipsync_fallback` turning the shot into a non-singing one. Lip-sync scoring misreads soft, whispered and reverb-heavy vocals. The fallback still applies when no take passed Vision QC or Vision QC did not run. Set it to `false` for the previous behavior.
- **ComfyUI cleanup after download (`comfy.cleanup_after_download`, default `true`):** once a generated file is saved locally, its ComfyUI history entry is deleted via `POST /history`. When `comfy.output_dir` (which may use `${COMFY_OUTPUT_DIR}`) points at ComfyUI's output folder, the downloaded file is also removed from it; symlinks and paths outside that folder are never touched. Both steps are best-effort and never fail a render. Set `cleanup_after_download: false` to keep ComfyUI's history and outputs as before.
- **Scored cutting engine (`video.cut_mode: scored`):** Treats cutting as an optimization over every beat rather than a fixed bar step. `mvd analyze` now also measures `Analysis.cut_features` in this mode: a smoothed 0-1 energy curve per bar (loudness, onset density and spectral flux) and its slope, per-beat drum strength and snare-likeness from the drum/rhythm stem, self-similarity section boundaries, sung word timings, and the start of the outro's decaying tail. Each candidate cut is scored: downbeats, snares, the downbeat after a drum fill, energy spikes and breaths between phrases score up, while cuts mid-word or inside a sustained high-energy vocal score down. Section boundaries, singer handoffs and the outro tail become hard anchors. Between anchors, a dynamic program picks clip lengths against a pacing table in beats: calm sections hold 4-8 beats, builds compress from 4 to 1 beat, choruses cut every 2-4 beats, repeat verses and choruses run about 18% shorter, and a bridge after loud cutting stretches long. The program rewards clips that keep a whole vocal phrase and penalizes a third equal-length clip in a row. Cuts then move `video.cut_anticipation_frames` (default `2`) ahead of the beat unless that lands inside a word, and the fading tail is held uncut. New tuning knobs are `video.pacing_scale` (below 1 cuts faster, above 1 holds longer) and `video.anti_monotony_weight`. Clip lengths always stay inside `min_clip_seconds`/`max_clip_seconds`. Older analyses without `cut_features` fall back to `bar_intensity`; re-run `mvd analyze` to get the full signals. `bars`/`phrases` behavior is unchanged.
- **Genre profiles for scored cuts:** New `music:` section (`genre`, `bpm`, `key`). The genre (`pop`, `ballad`, `rock`, `dance_pop`, `edm`, `hiphop`) comes from `music.genre`, else keywords in the musical part of `style.md` (negative `-tags` ignored), else an inference from vocal density and lyric repetition, section tags, tempo, key mode, and the mix's percussiveness and dynamics; it is stored in `Analysis.genre` with its source and reasons. Each profile sets the pacing table in beats, the readability floor (raised above, never below, `min_clip_seconds`), the weights of drum, downbeat, breath and phrase cues, the anti-monotony strength, the build-up ramp (EDM: 16 → 0.5 beats) and transition bias. Profiles blend per section by how hard the drums drive it, so a power ballad cuts like a ballad in its acoustic verse and like rock once the drums enter. Major keys hold calm shots 10% longer, minor keys build 10% harder, the final chorus is the densest section, and drum fills in a chorus unlock 1-beat accents.
- **Grid anchoring:** A tempo in `music.bpm` or `style.md` ("148 BPM") holds the beat tracker within ±3%. Beat 1 is now tracked instead of assumed to be the first detected beat (see **Beat 1 tracking** below; affects every cut mode). Half-time grooves (snare on beat 3 above 110 BPM, or "half-time" in the style) and double-time grids (158 BPM and up, or above 120 BPM when the style names drum & bass, jungle, footwork or "double-time") count two beats as one visual beat for scored clip targets. When the grid comes from a drum or percussion stem, it is now extended across drumless intros, breaks and outros at the local beat period on each side, which previously had no beats at all (affects every cut mode). A live take whose tempo drifts 4-15% is re-tracked along its tempo curve, kept only when those beats land on onsets clearly better than the fixed-tempo grid. `music.key` ("F major", "A minor", or shorthand such as "Am", "F#m", "Bb") or a key in `style.md` overrides the detected key; an unreadable `music.key` is rejected when the project loads. A tempo range in `style.md` ("80-90 BPM") is not treated as a known tempo.
- **Beat 1 tracking:** `mvd analyze` labels every beat with its position in the bar from four accents, each measured against its own neighborhood: the kick (low drum band), the bass stem, the snare backbeat (beats 2 and 4, or beat 3 in a half-time groove), and chord changes. A Viterbi pass over bar positions re-locks the phase locally after a dropped beat or an odd-length bar instead of shifting every later bar, and picks the standard or half-time backbeat model. Pickups, count-ins and leading silence no longer put the bar lines a beat or two off. `CutFeatures.downbeat_confidence` reports how clearly the cues agreed; below 0.05 the first beat is still taken as Beat 1. When `video.beats_per_bar` is the 4/4 default and neither `style.md` nor the lyrics name a meter, the same cues also decide between 3 and 4 beats per bar: waltzes and 6/8 or 12/8 ballads, whose kick, bass and chords repeat every three beats, now get 3-beat bars (affects every cut mode; set `auto_tune: false` to keep 4/4). When the grid comes from drum or percussion stems and the full mix tracks a genuinely different tempo (not an octave, 3:2 or 4:3 apart), the mix's grid is used if the mix's onsets land on it at least 25% more often above chance; soft or sparse percussion no longer locks the song to a tempo the band is not playing.
- **Key-anchored chord changes:** On the harmony stems (or the mix), each beat's chroma is matched to the 24 major and minor triads with a bonus for the key's own chords (from `music.key`, `style.md` or detection) and smoothed with Viterbi; a harmonic change function (tonal-centroid distance, gated to beats that sound like chords) measures how far the harmony moves. `CutFeatures` gains `beat_harmonic_change`, `chord_changes` and `cadences` (V→I and IV→I, including the harmonic-minor dominant). Scored cuts score up on chord changes and more on cadences, weighted by genre (ballads most), and ballad-leaning sections dissolve onto a chord change the drums do not mark. Chord changes also feed Beat 1 tracking, which carries drumless passages.
- **Build-ups need accelerating onsets:** `CutFeatures.build_spans` marks runs of three or more bars whose drum onset rate keeps climbing (a snare roll going 1/4 → 1/8 → 1/16; a verse stepping straight into a busier chorus does not count). An untagged section now compresses like a riser only when its energy rises and its onsets accelerate; build edges also count as structure signals. Older analyses without `build_spans` keep slope-only detection.
- **Cuts follow the phrasing off the grid (scored only):** `CutFeatures.beat_pulse` scores, per beat, how closely the mix's onsets keep to the beat grid compared with the rest of the song. In rubato, ritardando and free-time passages, where the pulse is loose, beat, downbeat and drum cues count for up to 70% less while breaths and phrase entries count for more. Breaths there are no longer snapped to the nearest grid beat, the entry just ahead of each sung phrase becomes a candidate cut, and cuts are not moved ahead of a beat. Grid-locked sections cut as before; older analyses without `beat_pulse` treat the whole song as locked.
- **Source-clip buckets (`video.clip_bucket_seconds`, scored only):** An optional list such as `[3, 6]` softly pulls clip lengths toward the lengths your video model renders, so generated takes need little trimming; clips well under the shortest bucket count as slices of a longer take. Empty (the default) disables it.
- **L/J cuts (`video.lj_cuts`, default `true`, scored only):** In calm, vocal-led sections of ballad-leaning profiles, a cut that falls in a breath between lines moves 0.2-0.5 s into the neighboring line, alternating an L-cut (inside the outgoing line's held last word) and a J-cut (on a word edge of the incoming line, only with word timings). Section anchors never move, cuts snap to whole frames, and both neighboring clips stay within their length bounds. Breaths come from aligned lyric lines, else from the vocal stem's windows.
- **Structural anchors by agreement:** Scored cuts gain drum-mute/re-entry, cymbal-crash and bass-entry signals, and use `stems.rhythm_drops`. Audio-only structure (self-similarity boundaries, energy jumps and these signals) becomes a hard anchor only where two signals agree, or on its own where the genre promotes it (crashes for rock, drum re-entries for hip-hop), and needs two bars of clearance from other anchors; a lone signal raises its cut's score instead. Singer handoffs anchor scored cuts only for multi-singer songs.
- **Readable duet handoffs (scored only):** Singer handoffs become hard anchors only at least 2 s apart (or the genre floor, if higher), and never closer than that to either end of the song. Duets trading lines every second no longer force sub-second lip-sync shots: a handoff too close to the previous one is dropped, and the shot spanning it is staged from its dominant voice, as in `bars` mode.
- **Your section tags outweigh derived ones:** `mvd prepare` now writes `inputs/.lyrics.txt.inferred.json` next to the `lyrics.txt` it derives, and `mvd analyze` records `Analysis.lyric_tags_inferred` while the file is unchanged. Derived singer tags no longer force two-voice diarization or add singer-handoff cuts (the audio's voice turns still do), and in scored mode derived section starts compete like audio structure signals instead of being hard anchors. Edit `lyrics.txt` in any way and its tags count as yours again.
- **Per-cut transitions (`video.transition_typing: auto`, scored only):** Each shot gets `Shot.transition_in`: hard cuts where drums drive, a dissolve into calm low-percussion passages and into the outro tail for ballad/EDM-leaning sections, and a white flash onto an EDM drop. Assembly applies transitions per cut (beat-locked intercut sub-cuts stay hard cuts); typed transitions use `video.transition_seconds`, or 0.33 s when that is 0. `global` keeps `video.transition` everywhere.
- **Scored mode ignores `min_clip_seconds`:** Under `cut_mode: scored` the genre profile's readability floor (0.5-2.5 s) is the only floor; `video.min_clip_seconds` and `broll_min_clip_seconds` now apply to `bars` and `phrases` only. Pacing-plugin cuts in scored mode are validated against the genre floor.
- **Shot-scale and complexity checks:** The shot director is now told never to give neighboring shots the same framing, and to keep shots under about 1.5 s to one simple, high-contrast subject. The plan report warns when same-framing cuts are common or very short shots use wide framing.
- **Blind Gut Pass & Isolated Stem Autopsy (`audio/blind_gut.py`, `audio/stem_autopsy.py`):** `mvd analyze` now runs a Stage 1 `BlindGutProfile` pass (`blind_gut_profile.json` sidecar) measuring emotional gravity anchors, fatigue zones, and self-similarity structure, plus an `Analysis.stem_autopsy` (`StemAutopsyReport`) pass over separated vocal, drum, bass, and harmony/FX stems. `planner.py`, `prompts.py`, `scored_cutter.py`, and `segmenter.py` consume these signals for richer musical and vocal direction. Added optional `pyproject.toml` extras `core-dsp`, `ml-mir`, `stem-sep`, and `prosody-gpl`.
- **Model-aware `llm.max_tokens` auto-detection:** `llm.max_tokens` now defaults to `null` and automatically infers a safe output-token ceiling per provider and model (`resolve_max_tokens` in `llm/factory.py`), while still respecting explicit values in `project.yaml`.
- **Shot-class workflow routing & post-still `skin_fix`:** `comfy.workflows` adds optional `hero_video`, `broll_video`, `draft_video`, `plates_image`, and `skin_fix` targets (falling back to core workflows when absent), plus `comfy.prompt_profile` (`generic`, `ltx`, `h3`, `seedance`, `magi2`, `kling`), `slot_priority` (`lead_first` / `set_first`), and framing-scaled `skin_fix` restoration (`skin_fix.enabled`, `skin_fix.strength_by_framing`).
- **Production ergonomics, dual plates, chunked upscale & canary testing:** Added `reference.layout: headless_3panel`, `reference.reuse_base_turnaround_for_states`, `mvd reference lock-video --force`, `mvd plates generate --dual` / `mvd plates lock --spot` (`set_spot_image`), `mvd repair-still --mask --markup`, `mvd reject --remember` (`planning.learned_rules`), `planning.lipsync_widest_framing`, `video.continue_context_seconds`, `video.letterbox_aspect` (`21:9` / `2.39:1`), `upscale.max_chunk_seconds` chunked video upscaling, and `mvd run --canary` / `mvd videos --canary` 1-shot smoke testing.
- **Deterministic-first `VideoQC` ordering & MCP bootstrap:** `qc.skip_vision_on_hard_fail` (default `true`) runs fast deterministic video checks before `VisionJudge` and short-circuits on hard failures (`vision_fast_failed`). `mvd mcp` now exposes `mvdirector://bootstrap` (`BOOTSTRAP.md`) for agent hardware/VRAM/ComfyUI onboarding.

### Changed

- Clips upscaled by an earlier version have no fingerprint and are redone once on the next upscale pass. `manifest.json` gains the optional `upscaled_key` field (the committed schema is updated), so an older mvdirector cannot read a manifest written by this version.
- **Code quality, review & CI maintenance:** Added stem-pack zip-bomb and duplicate-basename regression tests, resolved all 62 GitHub Code Quality / CodeQL findings across `src/` and `tests/`, and upgraded GitHub Actions workflows (`actions/checkout`, `actions/setup-python`) to `v7` for Node.js 24.

### Fixed

- **Silent listeners no longer get added as singers:** a section label names its singers before the first comma and the rest is direction, so "Bridge: the Winder, turning gently to Ned" now resolves to the Winder only. An explicit single-singer tag ("Verse 1: the Winder") is no longer upgraded to a duet when diarization hears harmony or reverb as two voices; untagged sections keep that upgrade.
- **Long section labels no longer stall analysis:** a `lyrics.txt` section header with a long blank run (for example a pasted label padded with spaces) took cubic time to read its singers: 1,600 spaces took about 11 s. A long run of numerals (such as `Verse111…`) took quadratic time. Both are now linear (64,000 characters in under 20 ms), and every label parses to the same singers as before.
- **Faster planning on dense lyrics:** each shot's section is now looked up through an index of the timed lyric lines instead of a scan of all of them, halving `segment()` time on a dense 40-minute song with identical shots.
- **Clearer error for an input that is not a file:** an input path that exists but is a directory, named pipe or device now reports "is not a regular file" instead of "not found". Such inputs were already refused before any read. An input path that is a symlink loop, or contains a NUL byte (a quoted `"\0"` in `project.yaml`), now reports "cannot be used" instead of crashing with a traceback.
- **A style brief `mvd prepare` wrote no longer pins the tempo:** Without a `style.md`, `mvd prepare` writes one that restates its own early tempo estimate (made before the beat-grid choice), and `mvd analyze` then held beat tracking to that number as if you had stated it. On a real song this locked a 3/4 ballad to 81.6 BPM instead of 86.1. `mvd prepare` now also writes `inputs/.style.md.inferred.json`, and `mvd analyze` ignores the tempo in a `style.md` that still matches it. Edit the file and its tempo counts as yours.
- **Overlapping duet handoffs cut on the beat:** When one singer starts before the other finishes there is no gap, and the cut used to land exactly at the overlap, anywhere up to half a beat off the grid. It now moves to the beat nearest the incoming singer's entry when that is within 0.35 s. A real silent gap still keeps its midpoint (or a beat or bar inside it), so no voice bleeds into the other singer's shot. On a duet test song, on-beat cuts went from 22 of 50 to 43 of 43.
- **Symlinked inputs keep their prepare marker:** when `inputs/style.md` or `inputs/lyrics.txt` is a symlink, `mvd prepare` now writes its `.inferred.json` marker beside the real file, where `mvd analyze` looks. It used to land beside the link, so analyze never found it and treated prepare's tempo and tags as your own.
- **Solo vocal tracks no longer misclassify as duets or groups:** vocal diarization and pitch estimation now mask the vocal stem to word-filtered windows (transcribed ahead of audio summary in `mvd prepare`), demote octave-doubled formant harmonics, and gate two-voice splits on formant MFCCs (`c3..c12`), cluster loudness balance, and mid-pitch valley sparsity while failing closed on malformed or boundary inputs. `mvd prepare` surfaces a neutral `VOCAL LAYERING` note instead of biasing layered same-register tracks toward solo casting, and `auto_tune` ignores instrumental quartet/trio/ensemble mentions and solo call-and-response ad-libs while recognizing `vocal group` / `K-pop group` cues.

## [1.0.0] - 2026-11-27

First **stable** release. It adds a pre-spend reference coverage lint (`mvd assets --lint`), generic N-slot reference binding for props and secondary faces, opening-hook priority, rejection-aware attempt statistics, age-based cleanup retention, and ComfyUI interrupts; switches Whisper's default model to `large-v3-turbo` with wider non-Latin and Cyrillic auto-tuning; and includes QA fixes to cleanup symlink handling, still restarts after video exhaustion, durable rejection counts, and corrupt-FPS frame lookup hangs. Manifests from `0.8.x` load unchanged (`schema_version` `1`).

### Added
- **Pre-spend reference coverage lint & generic N-slot reference binding:** Added zero-LLM `lint_reference_coverage` (`mvdirector.generation.preflight`, `mvdirector.api.lint_assets`, `mvd assets --lint`; a word counts as a noun only once some prompt uses it in a closed noun phrase; undeclared nouns must recur in at least 3 shots across at least 3 song sections; undeclared findings tell you to declare the prop or set before generating it), configurable `planning.max_props` (default `3`, `0..30`), priority-ordered generic N-slot binding (`lead > set > secondaries > props` across `prop_image_N` and `reference_image_K_face`) with optional workflow-node pruning and `@imageN` prompt tag alignment.
- **Opening-hook priority:** Added `planning.opening_seconds` (`8.0s`), `retry.opening_extra_attempts` (`2`), `qc.opening_threshold_margin`, computed `Shot.is_opening` / `Shot.is_opening_at(...)` (no schema migration), the opening bonus re-granted whenever a shot is rejected or reset, planner opening-window guidance, and `ReviewReason.OPENING` review queuing (including in `light` mode).
- **Rejection-aware attempt statistics:** Added `report.attempt_stats(manifest)` (mean attempts per passed still/video split by shot type plus the human-reject rate: the share of reviewed shots a reviewer rejected at least once, `total_rejections`, and `p90_multiplier` as p90 attempts over the mean; `mvd qc-report --json` reports an error when combined with `--markdown`), exposed via `mvdirector.api.attempt_stats` and `mvd qc-report`.
- **Multi-tenant & workflow execution primitives:** Added `retry.keep_still_on_video_fail` (default `true`; when `false`, a rejected or exhausted video sends both the still and the video back to pending so the video re-renders from the new still; automatic restarts are capped by `retry.max_still_restarts`, default `1`, after which the shot is queued for review; a restart emits the new `asset_restarted` run event, and `mvd run` says to run again, instead of reporting the shot as exhausted and queued for review), `planning.pin_character_details` (default `true`), `ComfyClient.interrupt()` (`POST /interrupt`), and age-based retention pruning via `cleanup.plan_cleanup(..., retention_days=..., now=...)` and `mvd clean --retention-days`.

### Changed
- **Whisper defaults to `large-v3-turbo`:** `prepare.whisper_model` now defaults to `large-v3-turbo` (was `small`), so the first `mvd prepare` / `mvd analyze` transcription downloads a larger model (about 1.6 GB) and runs slower on CPU; set `whisper_model: medium` (or `small`) in `project.yaml` for lighter CPU runs. The `align` extra now requires `faster-whisper>=1.1`, the first release with the `large-v3-turbo` alias. Projects created from the old template keep `whisper_model: small`, and `auto_tune` still upgrades it to `large-v3-turbo` for non-English tracks as before.
- **Wider non-Latin auto-tuning:** `auto_tune` now detects Greek, Hebrew, Bengali, Punjabi, Gujarati, Tamil, Telugu, Kannada, Malayalam, Georgian, Armenian, Amharic, Khmer, Burmese and Lao lyrics, and tells Ukrainian, Belarusian, Serbian, Macedonian, Kazakh, Uzbek, Tajik, Tatar, Bashkir and Mongolian apart from Russian by their distinctive Cyrillic letters (every Cyrillic lyric used to lock Whisper to `ru`). Syllable-rate measurement now handles Indic scripts and accented Latin/Greek, and language names in `style.md` Visual direction / Exclusions sections no longer count as the song's language. See [Language Support & Known Limitations](docs/pipeline-and-qc.md#language-support--known-limitations).
- **Durable rejection and restart counts (`Shot.rejection_count`, `Shot.still_restarts`, manifest fields, default `0`):** every reviewer rejection now increments a per-shot counter that survives regeneration, because the runner clears `shot.review` whenever a shot re-renders. `Shot.still_restarts` likewise records automatic still restarts. Manifests without these fields load unchanged (`schema_version` stays `1`); builds older than this one reject manifests that carry them, as with any added field.

### Fixed
- **Assembly / continuity hang on a corrupt clip:** a clip whose container reported an absurd frame rate (or an in-point past float precision) made `source_frame_index` loop forever during `mvd run` handoffs and `mvd assemble`. `media.probe` now reports rates above 1000 fps (and rates too large for a float, which used to raise `OverflowError`) as unknown, and the frame lookup is bounded.

## [0.8.0b4] - 2026-11-27

Fourth **Beta** release, adding a split Vision QC LLM, native audio listening passes for text-only planners, a multi-model planning and Vision QC benchmark harness (`mvd bench`), beat-locked assembly intercuts, entry-point plugin hooks, parallel/hardware-accelerated FFmpeg assembly, vision-model face identity checks, director prompt craft upgrades, frame-exact continuity handoffs, and vocal-bleed lip-sync, QA and security hardening.

### Added
- **Split Vision QC model & threshold shorthands (`qc.llm`, `qc.vision_spec`, `qc.vision_artifacts`, `qc.vision_character`):** allows routing Vision QC to a separate faster/cheaper model while keeping a flagship model for planning (reported and verified in `mvd llm-check` and `mvd validate`), plus top-level hard-minimum shorthands that apply to both `qc.image` and `qc.video` unless overridden per media type.
- **Native audio listening pass (`planning.audio_listen`, `planning.audio_llm`):** when the primary planner LLM cannot accept audio attachments (or when `planning.audio_listen: always`), runs a single native MP3 listening pass with an audio-capable model (`planning.audio_llm`, falling back to `qc.llm` if audio-capable) so the planner receives meter/groove, instrumentation, vocal delivery, and sonic atmosphere notes directly from the track.
- **Multi-model benchmark harness (`mvd bench`, `mvdirector.bench`):** adds Track 1 planning benchmarks (`mvd bench plan`, `mvd bench viewer`) with a static anonymized blind HTML comparison viewer and Track 2 Vision QC calibration benchmarks (`mvd bench init-qc-dataset`, `mvd bench qc`, `mvd bench init-config`), backed by fingerprinted caching, secret-free isolated arm configs, and optional `--budget-usd` spend caps.
- **LLM token usage, refusal detection & telemetry (`llm.base`):** records per-call input/output token counts across providers (including OpenAI SSE `stream_options.include_usage` with 400 fallback), short-circuits retries cleanly on safety refusals, and exposes a per-call telemetry callback hook.
- **Beat-locked assembly intercut (`video.assembly_intercut`):** partitions contiguous high-intensity non-lipsync video runs into temporally local 2–3 shot windows and intercuts them on musical beats (`video.assembly_intercut_min_intensity`, `video.assembly_intercut_anticipation_frames`) with exact frame conservation and zero extra GPU renders, leaving lip-sync shots, calm holds, and `CONTINUE` chains untouched.
- **Separate B-roll pacing floor (`video.broll_min_clip_seconds`):** allows high-intensity non-vocal passages to cut faster than sung shots across bar pacing, phrase DP slicing, and pacing plugins while keeping lip-sync shots at `>= video.min_clip_seconds`.
- **Entry-point plugin hooks (`plugins`):** added `mvdirector.plugins` registry supporting `mvdirector.qc_checks`, `mvdirector.audio_conditioners`, `mvdirector.pacing`, and `mvdirector.clip_selectors` by allowlisted entry-point name (never raw import paths), plus `Attempt.optimal_in_offset`.
- **Parallel & hardware-accelerated FFmpeg assembly:** added `video.assembly_workers` (1–8, default 1) and `video.encoder` (`libx264`, `auto`, `h264_nvenc`, `h264_videotoolbox`) with cached 1-frame encoder probing (`media.available_encoders()`).
- **Workflow & cache hooks:** added frame-bucket batch sorting (`_sort_for_cache`), Monge-Kantorovich optimal-transport color matching (`qc.color_drift.fit_optimal_transport_color_match`), optional `video.i2v_fps` for half-FPS non-lipsync I2V generation, and `comfy.nag_enabled` for NAG-gated workflows when `negative_prompt` is non-empty.
- **Vision identity check:** with a face backend that has no identity embeddings (the default MediaPipe), the `identity` check no longer always skips. The vision model compares a crop of the singer's face with the reference sheet's face and three-quarter panels, judging facial structure only, not costume, hair or lighting. Faces under `qc.image.vision_identity_min_face_px` (default 100) for stills or `qc.video.vision_identity_min_face_px` (default 40 on `analysis_width`-scaled frames) for clips are skipped as too small to judge; duets score their best-matching face; clips use the median over `qc.video.vision_identity_frames` sampled frames. Hard-fails below `vision_identity_hard_min` (0.50). One extra model call per still or clip with a large enough face; turn off with `qc.vision_identity: false`. InsightFace embedding identity is unchanged.
- **Director prompt craft:** planner prompts now guide subtext over literal nouns, diffusion-feasible single-action shots, eye-trace continuity across short cuts, section color/light progression, candid off-center close-up framing (anti-mugshot), and B-roll prop diversity.

### Changed
- **Default `video.min_clip_seconds` raised from `1.5` to `2.5`:** keeps sung lip-sync shots readable by default. Existing configs that set `video.max_clip_seconds < 2.5` without an explicit `min_clip_seconds` automatically clamp the default to `max_clip_seconds`; numeric `VideoConfig` fields now also reject YAML booleans instead of coercing them.

### Fixed
- **Vocal-bleed lip-sync guard & non-singing gap muting:** `mvd analyze` now refines Demucs `vocal_windows` with Whisper speech clusters (including in `lipsync` mode without `lyrics.txt`), the segmenter suppresses false `lipsync` classification on instrumental bleed outside aligned lyrics (falling back to `vocal_windows` if hallucinated words fall wholly outside vocal spans), and `_populate_slice_mutes` mutes non-singing lead-in, tail, and internal gaps inside lip-sync slices.
- **Short xfade concat seam preservation:** `mvd assemble` falls back to a clean hard cut whenever available tail frames clamp an `xfade` overlap below 3 frames, preventing `libx264` B-frame / non-B-frame MP4 concat seam duplication.
- **Fewer close-up still retries:** every close-up still of a singer now starts with a concrete size cue ("the face fills at least a third of the frame height, framed from just above the head to the collarbone"), even when the planner's prompt already says "close-up". Before, the cue was skipped whenever the prompt contained "close-up", and image models read a bare close-up as chest-up: in a 92-shot project 17 of 26 close-ups failed `face_framing` (median face 26% vs the 30% minimum) and needed a retry. The planner's shot instructions now define close_up by size and rule out "upper chest up".
- **Near-static lip-sync clips are no longer retried:** in a singing close-up the mouth is most of the motion, so clips with strong lip-sync (correlation 0.8) failed `temporal` as "almost static" by a hair. When the lip-sync check passes, the static result is accepted (non-hard, unscored, `static_waived` in its metrics); a frozen clip still fails lip-sync.
- **Passing lip-sync QC score floor:** a lip-sync check that passes now scores at least `qc.pass_score` so its heavy weight cannot drag an otherwise-passing clip into a false retry fallback.
- **B-roll character-leak & post-v0.8.0b3 QA/security hardening:** tightened live-action B-roll character-leak guards and planner repair fallback handling; fixed `i2v_fps` frame-index extraction for `CONTINUE` handoffs and color-drift matching; guarded `vision_identity_check` against clipped off-frame face boxes and 2-frame clips; rejected symlinks on conditioned audio outputs; validated plugin QC metrics and surfaced `qc_check_plugins` in `QualityGates`; and hardened boolean/NaN validation, case-insensitive track-slug collision handling, and secret-free YAML staging across config, assembly, and `mvd bench`.
- **Frame-exact continuity handoffs and seam references:** `continue`/`reframe` handoff stills and the assembly color-drift reference now use the frame ffmpeg actually plays after `clip_command`'s `-ss` + `fps=` + `trim` conform (shared `assemble.source_frame_index`, verified frame-exact against ffmpeg). Before, an in-point between frames (e.g. a 0.1 s head handle at 24 fps) handed off the frame *before* the last played one, and `video.i2v_fps` clips at a different native rate could be off by one source frame.
- **Benchmark caches no longer serve stale results:** `mvd bench plan` reuses a cached arm only when the source project's `analysis.json`, style brief, lyrics, planning config and (for audio arms) mix are unchanged and the cached run came from the same project folder; `mvd bench qc` re-judges a still whenever the image, its reference sheets/plates or the shot specification changed, and the cross-arm `--budget-usd` cap counts that live re-judging spend.
- **`mvd bench plan` exit status:** exits non-zero when every arm in the run fails (for example a missing API key), so scripts and CI no longer treat a fully failed benchmark as success; budget-skipped runs still exit 0.
- **Clean "not found" errors:** unknown shot, chapter and MCP job ids now read `Error: No shot with id 's9'` instead of a quoted Python `KeyError` repr.
- **`mvd setup` no longer hangs on a FIFO `<project>/.env`**, and the review UI escapes untrusted lyrics, chapter metadata and titles before Markdown rendering (no remote-image beacons or injected formatting).

## [0.8.0b3] - 2026-11-25

Third **Beta** release, adding global exclusions, an explicit still-repair API, multi-angle set plates, multi-photo character seeding, a draft grid, and a sketch guide, plus b-roll cast matching and profile/hands reference routing fixes.

### Added
- **Motion-prompt hygiene & lived-in detail:** `SHOTS_SYSTEM` now keeps motion prompts to movement, acting and camera only; `BIBLE_SYSTEM`, `PLATE_TEMPLATE` and `PROP_TEMPLATE` add lived-in patina and wear cues.
- **Global exclusions:** a `do_not_show` brief/config field propagates into `visual_bible.rules` and `visual_bible.negative_prompt`.
- **Still repair API:** `api.repair_still()` and `api.regenerate_still(..., strategy="repair"|"recreate")` choose between editing a still in place and recreating it.
- **Multi-angle set plates, multi-photo character seeding, draft grid and sketch guide:** seed photos are EXIF-orientation corrected and uploaded to ComfyUI as re-encoded, metadata-free copies; draft grid sheets clear stale review decisions when they replace a still or video; `lock_plate_turnaround` accepts `str` paths.

### Fixed
- B-roll cast guards match epithet names (`Corbin` matches `Corbin the Host`) without matching plain first names against common words.
- Side-profile `PERFORMANCE` shots route to the profile panel, and hands-only close-up inserts skip `face.png` and MediaPipe face checks; wider shots that mention hands keep full face QC.
- Draft close-ups no longer hard-fail `min_face_fraction` by one pixel of bounding-box quantization.
- Rear-view detection matches plural phrasing (`backs turned`, `backs to camera`, `backs of heads`).
- Six new-feature tests run without native MediaPipe so Linux CI passes.

## [0.8.0b2] - 2026-11-25

Second **Beta** release, packing parallel wave execution, multi-reference R2V video & latent-refine upscale support, dual-panel character consistency, guided onboarding with `0600` project `.env` storage, and three rounds of pilot and QA/security hardening.

### Added
- **Multi-Reference (R2V) Video Workflows & Two-Stage Latent-Refine Upscaling:**
  - `ShotRunner` now uploads optional character and set plate references (`reference_image`, `reference_face`, `reference_profile`, `reference_three_quarter`, `reference_image_2`, …, `set_image`) on `lipsync` / `i2v` workflows when bound to distinct targets from `image`, annotates composed motion prompts in both `tags` (`@image2+`, after starting still `@image1`) and `prose` notation, and automatically prunes unbound optional `LoadImage` / `LoadAudio` nodes per shot.
  - `mvd upscale` (`upscale_videos`) now forwards `negative_prompt` plus optional `audio` and `image` uploads for two-stage 3D latent upscaler + 1-step tiled refine graphs (with automatic pruning when unbound).
  - Added starter placeholder bindings `r2v_audiolock_lipsync.bindings.json` and `latent_refine_upscale.bindings.json`, plus updated `docs/workflows.md` and `BIBLE_SYSTEM` defaults encouraging ordinary, relatable real-world people and physically shootable locations unless the style brief asks otherwise.
- **Parallel Shot Execution (`comfy.max_concurrency`, `--concurrency`):**
  - Parallelized `ShotRunner` dependency waves with per-worker client leasing (sharing the primary client for static endpoints so VRAM floor checks and reference uploads stay synchronized), thread-safe single-flight upload deduplication, atomic budget accounting, and cooperative cancellation slot refunds.
- **Multi-Member & Dual-Panel Character Consistency:**
  - Generalized `reference_image_N` bindings for bands/ensembles (`reference_image_2`, `reference_image_3`, …) with explicit `Picture N` prompt disambiguation.
  - Solo shots on still workflows binding `reference_image_2` (without `reference_face`) now automatically route the singer's close-up `face` panel into `reference_image_2` (skipped on rear-view shots), paired with reference-sheet garment coverage checks in `VisionJudge`.
- **Guided `mvd setup` Onboarding, Live Sanity Checks & Project-Scoped `.env`:**
  - Interactive `mvd setup` now supports provider-first LLM setup (accepting aliases like `chatgpt` and `claude`): when `ollama` is chosen and not running locally, it offers to install Ollama (via Homebrew on macOS or winget on Windows), start `ollama serve`, and pull the chosen model; when a cloud LLM is chosen, it skips Ollama, prompts (masked) for the API key if unset, and offers to save secrets to an owner-only (`0600`), gitignored `<project>/.env` file (or keep them shell-only).
  - Project-scoped `.env` loading (`mvdirector.dotenv`) reads only allowlisted LLM/ComfyUI secret keys with `O_NOFOLLOW` symlink checks and a 64 KiB cap (enforced on both read and write) without mutating `os.environ`, and shell exports always take precedence.
  - Added `LLMQuotaError` (`LLMUnavailableError` subclass) to fail fast without wasted retries when a provider reports billing/quota exhaustion (`insufficient_quota`, `credit balance is too low`, HTTP `402`, etc.) and trip the vision QC circuit breaker cleanly.
  - Interactive `mvd setup` (and `--non-interactive --verify`) runs a live LLM JSON + vision sanity check (distinguishing invalid keys, quota limits, unknown models, and text-only models with interactive retry/switch recovery), a ComfyUI `/object_info` + workflow wiring check (`api.check_comfy_wiring`), and auto-optimization (`optimize_setup_options`) that preserves hand-tuned keys on re-run.
- **ComfyUI Live Progress Streaming & 1-Click Quality Knobs:**
  - Added best-effort RFC 6455 WebSocket step progress streaming (`_ComfyWsProgressListener`, TLS 1.2 minimum, HTTP `/queue` fallback) in `ComfyClient` and opted-in `comfy.api_key_comfy_org` forwarding.
  - Added `llm.stream` (SSE streaming for `openai` / `openai_compatible` backends to avoid proxy idle timeouts), `planning.vocals: solo` (locking singing shots to the protagonist), and `reference.closeup_face_panel` (preferring the macro face panel on close-ups for single-reference workflows), plus reference-image priority, video-scope calibration, and excess-flicker video QC scoring.

### Fixed
- **Audio, Lyrics, Planning & QC Hardening (Pilot Audit):**
  - Hardened vocal diarization against splitting same-register solo vocals, surfaced acoustic vocal registers into casting cues, detected master mixes inside stem directories, fixed `mm:ss` rounding (`2:60`), stripped Suno production/inline delivery cues without corrupting section headers or instrument range words (`tenor sax`), and normalized romanization guides before language detection.
  - Sent `think=False` to Ollama `/api/chat` with automatic fallback, added single-retry Gemini `thinkingBudget=1024` recovery when reasoning exhausts `MAX_TOKENS`, allowed nullable `inputs.vocals`/`inputs.lyrics`, coerced YAML `json_mode: off` (`False`), and hardened bare JSON list extraction (`_try_bare_list_for_schema`).
  - Improved rear-view panel routing (`back` -> `profile` -> `front`), tight framing prose reconciliation, silhouette/non-human performance face-check handling, and raised b-roll MediaPipe face confidence to `0.80` to avoid object pareidolia.
- **QA & Security Hardening (Rounds 2 & 3):**
  - Validated `assemble` output paths before rendering (video suffix, non-directory, refusing to clobber project state/clips outside `output/`), capped `--width`/`--height` overrides at 8192, limited `clean --delete` strictly to generation files under `assets/`, preserved existing files on `mvd init` (and rejected broken symlinks), capped/sanitized review notes (2,000 chars, no NUL bytes), and failed fast on unknown shot IDs.
  - Hardened MCP HTTP with a single-watchdog total read deadline, header-stage Host/Origin/Bearer precheck (case-insensitive `Bearer`), and body draining on rejection.
  - Fixed O(N²) SSE line splitting and bounded non-200 error body reads (256 KiB) in `HttpJSON.post_sse`; guarded `redact_url`/`origin` on malformed IPv6 URLs; enforced `http`/`https` base URL validation in `ComfyClient` and rejected query/fragment strings in `setup.validate_http_url`.
  - Fixed `LLMConfig` `environ={}` host-env isolation, rejected control characters in LLM API keys, rejected symlinked `project.yaml` in `setup`/`tuning`, loaded project `.env` during `tuning.apply_adjustments_to_yaml` validation, caught traversal workflow paths in `check_comfy_wiring`, ran preflight on video-only runs (`mvd videos`), and caught `RecursionError` on deeply nested JSON/YAML across LLM, ComfyUI, Ollama probes, setup, tuning, lock, and stamp parsers.

## [0.8.0b1] - 2026-11-22

First public **Beta** release, verified end-to-end both locally and with ComfyUI running on a remote host.

### Added
- **Guided Setup & Local/Remote Onboarding (`mvd setup`, `docs/local-quickstart.md`):**
  - Added interactive and `--non-interactive` `mvd setup` (plus `--check-only` diagnostics) probing `ffmpeg`/`ffprobe`, installed extras, Ollama (local or remote), and ComfyUI (local, home LAN/Tailscale computer, or authenticated cloud HTTPS server via `--comfy-token-env`), with model-family video presets (`ltx`, `wan`, `wan-i2v`, `exact`, `custom`).
  - Added a step-by-step [Local Quickstart Guide](docs/local-quickstart.md) covering fully local, home-LAN, and cloud ComfyUI setups.
- **MCP Server & Agent Integration (`mvdirector.mcp`, `mvd mcp`):**
  - Zero-dependency Model Context Protocol server exposing pipeline stages and async background jobs over `stdio` and Streamable HTTP (`--http`) with bearer-token auth, loopback/Origin/Host guards, workspace containment, and the bundled `mvdirector://skill` workflow guide.
- **Structural Cues & Mix-Mode Upgrades (`mvdirector.audio.cues`):**
  - Added structural energy landmarks, WeaveShift tracklist/CSV ingestion, and DSP polish across analysis and Long-Form Mix Mode.
- **Audio & Lip-Sync Precision:**
  - `video.audio_vae_offset_seconds` (default `0.0`) and `video.audio_mirror_pad` (default `false`) for rational VAE front-crop audio shift alignment (including lead-silence padding for negative offsets at `start == 0`) and periodic triangle-wave mirror tail padding without silence cliffs.
  - `video.sync_delay_compensation` (default `false`: opt-in, because the default MediaPipe lag estimate is noisy on sung vocals), `qc.video.lipsync_min_confidence`, `qc.video.desync_face_fraction_min`, and `Attempt.sync_delay_seconds` to apply measured per-take lip-sync lag compensation (clamped to audio handles) during assembly and compute viewer-visible `desync_risk`.
  - Pre-spend lyric alignment diagnostics (`mvdirector.audio.alignment_qa`, `Analysis.alignment_warnings`) flagging unvoiced/noisy vocal spans, consonant-heavy spans, and lyric words cut across bar lines.
  - Hardened Whisper transcription (`condition_on_previous_text=False`, optional `initial_prompt` vocabulary seeding, a stall-timeout watchdog (`prepare.whisper_stall_timeout_seconds`, default 600 s and three times that for the first segment; `0` disables it), and collapsing of 4+ consecutive repeats only when their word timings show a decoding loop, so sung repeats such as "na na na na" keep every timestamp).
  - Global shortest-path phrase-aware DP slicing (`video.phrase_dp_slicing`, default `false`) and local vocal-onset cut shifting (`video.prefer_vocal_onset`, default `false`).
  - Streaming ITU-R BS.1770-4 LUFS loudness, 4× True Peak, and splice-click QA (`mvdirector.audio.broadcast_qa`, `Analysis.broadcast_qa`, `mvd audio-qc`), automatically run during `mvd analyze`, `mvd assemble`, and mix assembly with bounded memory for multi-hour mixes. Audio containing NaN/Inf samples is reported as an error (it would otherwise read as silence), and a silent mix is flagged.
  - Automatic diegetic SFX / foley active-RMS leveling and sample-accurate song ducking (a NumPy gain envelope, so fades are click-free and any number of cues works) (`mvdirector.audio.foley`, `Shot.sfx_path` in any ffmpeg-decodable format, `Shot.sfx_gain_db`, `Shot.sfx_duck_db`) blended automatically during `mvd assemble`.
- **Visual Continuity, Prompting & Quality Gates:**
  - Shot continuity chaining (`Shot.continuity`: `cut`, `reframe`, `continue`) with dependency-wave scheduling in `ShotRunner` (batching independent `CUT` shots while running chained depths in order with `free_memory()` between phases), explicit `RetryStrategy.HANDOFF` tracking with zeroed head-handle alignment (each handoff still is its own attempt file; a handoff that was sent back is not repeated from the same clip; a `continue` still waits for the previous clip, also across separate `mvd stills` and `mvd videos` runs), and optional `previous_frame` / `end_image` / `camera_path_zoom` workflow bindings.
  - Ridge-regularized 3×4 RGB affine VAE color-drift cancellation across `CONTINUE` joins (`video.color_drift_correction`, default `false`) with letterbox-free active-region fitting and FFmpeg `colorchannelmixer` + `lutrgb` emission.
  - Automatic advisory `join_continuity` (phase-correlation velocity jump / duplicate frame / speed dip) and `beat_motion` (Gaussian beat-pulse cross-correlation with permutation z-score) checks in `VideoQC` (`mvdirector.qc.continuity`).
  - Targeted in-place still repair (`retry.in_place_repair`, `RetryStrategy.REPAIR_STILL`) gated on templates accepting `reference_image`, with `Attempt.regressed` exclusion from `best_attempt()` when repairs fail to reduce QC issues.
  - Smart Cutaway Rescue (`retry.smart_cutaway_rescue`, `retry.smart_cutaway_max_correlation`) converting weak lip-sync takes into atmospheric b-roll cutaways within the 2-cutaway run limit, with full exception-safe rollback.
  - Two-pass blind-observer / split-auditor VLM judging (`qc.vision_blind_observer`, default `false`) forwarding primary and extra references without confirmation bias.
  - Monotonic World-State Ledger (`VisualBible.world_facts`, `WorldFact`, `mvdirector.planning.world_state`) filtering contradicted state adjectives from scene looks across shots, plus rear-view facial detail scrubbing and multi-reference `Picture N` disambiguation in `prompts.py`.
  - Linear view-space depth previz pass (`Shot.previz_depth_video`) and a silent AAC audio track added to cached upload copies of previz and reference videos for ComfyUI video-loader compatibility (`media.with_audio_track`; the source file is never rewritten, and codecs MP4 cannot carry are re-encoded). Locking an external previz with `lock_previz` drops a depth pass rendered for the earlier auto-previz.
- **Assembly, Mix Mode & ComfyUI Infrastructure:**
  - RGB-space (`gbrp`) cinematic color grade presets (`video.color_grade`, `video.film_grain`), beat-preserving `xfade` transitions (`video.transition`, `video.transition_seconds`, capped to real tail handles, disabled across `CONTINUE` seams, and rendered one crossfade at a time so memory does not grow with the shot count), and metadata stripping (`video.strip_metadata`).
  - Smoothstep seamless loop cross-dissolve option (`mix.loop_blend`: `xfade` | `smoothstep`) for long-form mix chapters.
  - Opt-in content-addressed ComfyUI render cache (`comfy.cache_enabled`, default `false`, stored under `<project>/.comfy_cache`, purged by `mvd clean`), content-addressed upload deduplication (`comfy.dedup_uploads`), batch cache sorting (`comfy.sort_batch_for_cache`), VRAM floor probing (`comfy.min_free_vram_gb`, checked once per phase after `/free` has had time to release memory; when it cannot be met the run stops with `ComfyResourceError` instead of using up shot attempts), prompt length budgeting (`comfy.max_prompt_chars`), ComfyUI UI-to-API workflow conversion (`convert_ui_workflow`), and live `/object_info` pre-flight dependency checks in `mvd validate`.

### Fixed
- **QA, Security & ComfyUI Version-Agnostic Hardening:**
  - Hardened `ComfyClient` and `convert_ui_workflow` across ComfyUI versions: sets a default `mvdirector/<version>` `User-Agent` (respecting user overrides), handles V1 and V3 `/object_info` combo schemas, safely parses varied `/history` status/output/error shapes, supports both list and dict `links` and `control_after_generate` metadata in UI exports, and catches HTTP/auth errors cleanly during `probe_comfy`.
  - Comprehensive white/black-box QA and security hardening across path/symlink containment, env-var allowlists, MCP HTTP transport, atomic writes, FFmpeg subprocess boundaries, and numeric edge cases.

## [0.7.0] - 2026-11-22

### Added
- **Suno & DAW multi-stem pack ingestion (`mvdirector.audio.stem_pack`, `inputs.stems_dir`):**
  - `mvd prepare` now accepts one or more `.zip` archives, folders, or loose `.wav`/`.mp3`/`.flac` stem files (or automatically discovers stem packs dropped into `inputs/stems/` or `inputs/*.zip`), supporting Suno Auto Split, Split from Mix, and Premier Advanced Split.
  - Classifies stems into canonical musical roles (`lead_vocals`, `backing_vocals`, `vocals`, `drums`, `percussion`, `bass`, `guitar`, `keys`, `strings`, `synth`, `brass`, `woodwinds`, `instrumental`, `fx`, `other`), routing clean `lead_vocals` (excluding `backing_vocals`) to `inputs/vocals.wav` and skipping Demucs, using `drums`+`percussion` for beat tracking, using harmonic stems for cleaner key/mode estimation, and synthesizing a peak-normalized `inputs/mix.wav` when no master mix is provided.
  - Hardened archive extraction rejects zip-slip traversal, symlinks, null-byte paths, entry-flood DoS, and zip bombs with bounded streaming size limits and atomic writes.
  - Persists `Analysis.stems` (`StemArrangement` + `StemTrackInfo`, updated `schemas/analysis.schema.json`) and feeds instrumentation/arrangement summaries and per-shot active stems (`stems=[...]`) into the Visual Bible and shot-direction prompts.
- **Non-lipsync standard-mode video styles (`planning.video_style`, `mvd plan --style`):**
  - Added `VideoStyle` (`lipsync` default, `narrative` for recurring characters without lip-sync, and `visual` for 100% characterless b-roll) with dedicated narrative/visual Bible and shot-direction prompts.
  - `mvd analyze` and `mvd plan` no longer require `inputs.vocals` or `inputs.lyrics` for non-lipsync styles; `tuning` skips lip-sync knobs; `generate` and `validate_project` only require the ComfyUI workflows needed by the selected style.

### Fixed
- `ChatBackend.complete_json` now falls back to `json.loads(..., strict=False)` when open-weights models emit literal newlines inside multiline JSON string values (such as lyrics).

## [0.6.0] - 2026-11-21

### Added
- **Song interpretation & acoustic musical-style analysis:**
  - `mvdirector.audio.analysis.analyze_musical_features` extracts musical key/mode, spectral brightness, harmonic vs. percussive texture, dynamic range, and onset density into `Analysis.musical_features` (`MusicalFeatures`), enriching `mvd prepare`, `mvd analyze`, and `mvd plan`.
  - `VisualBible.interpretation` (`SongInterpretation` + `SectionBeat`) records the director's reading of the song's meaning, tone, musical feel, recurring visual motifs, and per-section emotional/narrative/camera arc (`VisualBible.find_section_beat`), threading section beats and motifs into every shot-direction batch.
  - Optional multimodal audio attachment (`audio_block`, `maybe_audio_block`, `complete_json_with_optional_audio`, and Gemini `inlineData` audio support): audio-capable backends receive a compact mono MP3 of `inputs/mix.wav` during `mvd prepare` and `mvd plan`, falling back automatically to text-only prompts with `musical_features` on non-audio providers.
- **Per-chapter lyrics excerpts in Long-Form Mix Mode:**
  - Tracklist entries (`TrackEntryInput`, `ResolvedTrack`, `AnalyzedChapter`) now accept an optional `lyrics` field (aliases `lyric_excerpt`, `lyrics_excerpt`); `mix_planner` sanitizes and forwards excerpts into chapter theme planning so generated environments and loop prompts draw concrete imagery from each track's lyrics.

### Changed
- Removed RunPod-specific references and generalized cloud GPU setup (`docker/Dockerfile.runpod` → `docker/Dockerfile.allinone`, `docker/runpod-entrypoint.sh` → `docker/allinone-entrypoint.sh`, plus updated docs, config comments, and issue templates).
- Updated `schemas/analysis.schema.json` and `schemas/manifest.schema.json` with `MusicalFeatures`, `SongInterpretation`, `SectionBeat`, and `AnalyzedChapter.lyrics`.

### Fixed
- `OllamaChat` now falls back to prompt-based JSON extraction on HTTP `501` structured-output rejections (in addition to HTTP `400`).

## [0.5.0] - 2026-11-20

### Added
- **Track profiling & automatic parameter tuning (`mvd tune`, `mvd analyze --tune`, `auto_tune: true`):**
  - `mvdirector.tuning` (`profile_track`, `recommend_adjustments`, `tune_prepare_config`, `tune_config_for_planning`, `apply_adjustments_to_yaml`) and `api.tune` / `TuneResult` inspect `inputs/lyrics.txt`, `inputs/style.md` (stripping Suno negative `-tag` exclusions), audio dynamics, vocal turns, and aligned syllable rates to populate `Analysis.track_profile` (`TrackProfile`).
  - Automatically detects languages & code-switching, vocal mode (`solo`, `duet`, `group`, `instrumental`), rap/fast-flow density, EDM drops/vocal chops, extreme/processed vocals, and non-4/4 or free-time meter cues, tuning default `prepare.whisper_*`, `video.beats_per_bar`, `video.cut_mode`, `video.dynamic_pacing`, `video.lipsync_min_vocal_fraction`, and `planning.max_lipsync_share` values at runtime while preserving user-customized settings unless `--force` is passed.
  - Comment-preserving in-place `project.yaml` updates via `mvd tune --apply` and `mvd analyze --tune`.
- **Long-Form Mix Mode (`mode: mix`, `mvd init --mode mix`):**
  - `ProjectMode.MIX`, `inputs.tracklist` / `--tracklist` ingestion (`mvdirector.audio.tracklist`) supporting JSON/YAML (including WeaveShift setlist exports), `.cue` sheets, plain-text timestamp lists (`00:00 Artist - Title`), or fixed-interval `mix.default_segment_seconds` chapters snapped to low-energy mix dips.
  - Windowed, bounded-memory per-chapter audio analysis (`mvdirector.audio.mix_analysis` -> `Analysis.chapters` / `AnalyzedChapter`) measuring per-chapter BPM, downbeat phase, and normalized energy across 30-to-90+ minute mixes without requiring vocal stems or lyrics.
  - Per-chapter visual theme planning (`mvdirector.planning.mix_planner` -> `Manifest.chapters` / `MixChapter`) generating 1 uninhabited visual environment and `mix.clips_per_segment` (2–3) loopable `broll` units per chapter (`mix.visual_source: clips` for `t2i`+`i2v` loops or `stills` for `t2i` hero stills with camera drift).
  - Seamless circular loop synthesis, BPM/downbeat-synced visual pulse (`mix.beat_pulse`), Pillow-rendered RGBA track-title/watermark/spectrum HUD cards (`mix.hud`), incremental per-chapter MP4 segment caching (`assets/segments/<chapter_id>.mp4` + `.mp4.json` input stamps, cleaned by `mvd clean`), FFmpeg stream-copy muxing with embedded MP4 chapter markers, and YouTube-ready `<output>.chapters.txt` sidecars (`mvdirector.mix_assemble`).
  - `--chapter` / `-C` targeting across `mvd stills`, `mvd videos`, `mvd run`, `mvd approve`, and `mvd assemble` (plus `--rebuild-cache`), and chapter-grouped review in `mvd review`.

### Changed
- Updated `schemas/analysis.schema.json` and `schemas/manifest.schema.json` with `TrackProfile`, `AnalyzedChapter`, `ProjectMode`, `MixChapter`, and `Shot.chapter_id`.
- `ProjectConfig.auto_tune` defaults to `true`, applying track-appropriate parameter defaults automatically during `mvd prepare`, `mvd analyze`, and `mvd plan` without overriding custom user settings.

## [0.4.0] - 2026-11-20

### Added
- `mvd prepare [AUDIO]` (and `api.prepare`): start from a single `.mp3` or `.wav` file. It writes `inputs/mix.wav`, separates `inputs/vocals.wav` (and `inputs/drums.wav` when `inputs.drums` is set) with Demucs, transcribes the vocals with faster-whisper, and infers `[Section]`-tagged `inputs/lyrics.txt` and a lip-sync-ready `inputs/style.md` from the lyrics and the audio's tempo and energy (an LLM when enabled, otherwise a rule-based fallback). It refuses to replace existing files without `--overwrite`.
- `prepare:` config section (`stem_model`, `stem_device`, `whisper_model`, `whisper_language`, `whisper_multilingual`) and the `stems` extra (`pip install -e ".[stems,align]"`).
- `Transcriber` / `WhisperTranscriber` and `StemSeparator` / `DemucsSeparator` extension points.
- Neural lip-sync scoring via `qc.lipsync_backend: stable_syncnet` (ByteDance LatentSync `stable_syncnet.pt` + MediaPipe Face Detector, `syncnet` extra).
- Solo vs. simultaneous duet diarization (`Analysis.vocal_turns`, `Shot.singers`, `AudioSlice.mute_spans`) with vocal-handoff cut placement, cosine-faded foreign-voice muting (`media.mute_audio_spans`), and two-face simultaneous duet QC.
- Image proportion, architectural scale, and negative-exclusion QC (`ImageQCConfig.max_face_fraction`, `broll_max_face_fraction` / `no_people`, hard `vision_spec` check, `extract_negative_exclusions`, and automatic prompt-rewrite escalation).
- `--draft`, `--width`, and `--height` flags on `mvd assemble`, and `--width` / `--height` on `mvd upscale`.
- Multilingual and non-English song support: Unicode/CJK/Hangul/Indic/Thai/Arabic lyric tokenization and alignment, per-segment `prepare.whisper_multilingual`, multilingual `[Section]` / duet / hook recognition with UTF-8 BOM and RTL bidi stripping, English visual prompt directives, and collision-safe non-ASCII IDs, set plate slugs, and output filenames.

### Fixed
- Tempo detection folds half-time and double-time readings into 70-160 BPM (a slow blues no longer reads as 185 BPM), keeping the beat grid consistent. This changes `analysis.json` bars for songs whose tempo was outside that range; re-run `mvd analyze` and `mvd plan --overwrite` to pick it up.
- `mvd prepare` falls back to the transcript's lyrics when the model's lyrics match less than 85% of the transcribed words, so a rewritten song cannot break word alignment. The inference prompt asks for plain-prose style fields and no BPM figure.

### Changed
- `llm.timeout_seconds` now defaults to 600 (was 180) so local models on a busy GPU do not time out.
- Behavior change: the language model now runs locally by default (`llm.provider: ollama`, `llm.model: gemma3:12b`), so no API key is needed. To keep using Claude, set `llm.provider: anthropic` and name a model. A config that sets `provider: anthropic` without a `model` is now rejected, like the other cloud providers. Projects from the earlier template name both `provider` and `model` and are unaffected; a `project.yaml` that left `provider` out relied on the old default and must add `provider: anthropic`.
- The Whisper model size, language, and multilingual mode used by `mvd analyze` now follow `prepare.whisper_model`, `prepare.whisper_language`, and `prepare.whisper_multilingual` (defaults unchanged: `small`, auto-detect, single-language).

## [0.3.1] - 2026-11-19

### Fixed
- A model reply with `framing: null` for a cutaway no longer fails validation and sends the whole batch to rule-based direction. The shot gets the framing the rule-based planner would pick, and the direction prompt says framing is never null.
- The singing-share cap keeps at least half of each singer's sung shots on camera in a duet, so one singer's verse is no longer turned into cutaways wholesale. A solo song is unaffected. The cap now runs after the visual bible, so each section can be matched to the singer it names.

## [0.3.0] - 2026-11-19

### Changed
- Behavior change: new plans now cap the singer singing to camera at 45% of the song by default (`planning.max_lipsync_share: 0.45`); the rest of the sung shots become cutaways with the vocal playing. Set `planning.max_lipsync_share: null` to keep every sung shot on camera as before. Existing manifests are untouched until you run `mvd plan` again.

### Added
- `planning.max_lipsync_share` (default `0.45`; `null` turns it off): caps the share of the song that is the singer singing to camera. Sung shots over the cap become cutaways with the vocal playing over them, quietest non-chorus/non-hook shots first; chorus, hook and final-line shots stay, and the singer is never off screen for more than two shots in a row. Fewer faces on screen means less identity drift and fewer lip-sync renders.
- The shot-direction prompt now asks for a section arc, off-lens verse looks, at least three looks, a change every 2 to 4 seconds without a cut and a striking frame every 30 seconds. A planner-made cutaway stays a cutaway (with wardrobe cleared), and the rule-based planner writes a pace-matched no-people cutaway for it.
- Pace: each shot gets a `calm`, `moderate` or `high` label from the song's intensity, shown to the model with the change from the previous shot (including across batch boundaries), and the direction prompt explains the four levers (cut speed, movement in frame, shot scale, camera movement). The rule-based planner frames performance shots, cutaways, and singing shots by pace. `mvd plan` warns when every shot shares the same framing or when shot scale runs strongly against intensity.
- `mvd plan` logs the share of the song spent singing to camera and the number of distinct sets, and warns below three sets on visual-bible plans with at least three shots.

### Documentation
- README and docs describe the verified local setup (Ollama `gemma3:12b`, Wan 2.1 + InfiniteTalk on RunPod), advisory lip-sync and the performance fallback, duet reference limits and the InfiniteTalk and RunPod gotchas. Claude remains the built-in default LLM.

## [0.2.1] - 2026-11-18

### Fixed
- `Character.invariants` is now written into every still prompt, for each character in the shot. It was documented as carried across every prompt but was only used for reference sheets and the reference video. In a two-shot the second character gets only one reference image, and without the pinned details their hair, sleeves and hair color drifted between stills. Each character's details are added as `Always: ...`, and nothing is added when `invariants` is empty. They are also added to the base reference sheet (regenerate it after editing `invariants`; derived variant sheets deliberately ignore them) and the vision judge now checks them. Keep `invariants` to details a costume change can't alter, since they apply in every wardrobe state: if an existing manifest pins clothing there, move it to the wardrobe states.

### Behavior changes
- Stills and sheets you regenerate pick up `invariants`; stills and sheets already generated are untouched.
- The vision judge also checks pinned details, so a shot that passed before can fail on a missing one and be retried.
- No manifest, CLI or public API changes.

## [0.2.0] - 2026-11-18

### Added
- `video.size_multiple`: snaps generation sizes to the grid the workflow renders on, keeping the aspect ratio within the 3% quality-check tolerance. LTX needs 64; its default 640x360 draft came back as 640x320 and failed every dimension check, and retries could not fix that.
- The shipped `qwen_edit_still` bindings include `set_image` and `prop_image`.
- `mvd clean`: lists, and with `--yes` deletes, the takes that lost to a selected attempt and generations the manifest never mentions. Pending and exhausted assets keep every take; references, plates, props, audio and your inputs are never touched. Cleared attempts keep their QC record with no file path.
- `retry.lipsync_fallback` (default true): a singing shot whose video uses up its attempts becomes a performance shot (the singer on camera, not singing) and is rendered again, instead of staying stuck. The shot records `fallback_from` and is queued for review with the new `fallback` reason.
- `planning.lipsync_widest_framing` (default `medium_close`): singing shots are never planned wider than this. On `medium` shots the mouth was too small to drive, and 5 of 7 came back static with no face tracked.
- `review` reason `lipsync`: a clip that passes but scored below `qc.video.lipsync_min` goes to the review queue with its score instead of being retried.

### Changed
- Lip-sync is advisory by default (`qc.video.lipsync_blocking: false`). On sung vocals the mouth-versus-loudness correlation did not separate clips a person judged in sync from ones out of sync: 6 of 8 acceptable clips scored below the old 0.40 floor, and a clip judged slightly off scored higher than one judged fine. Set `lipsync_blocking: true` for the old reject-and-retry behavior.

### Fixed
- A job that fails with the same error twice in a row (a missing model, no network) now stops that shot, leaving it pending, instead of spending every remaining attempt on an error a new seed cannot fix.
- A shot's audio slice (`assets/audio_slices/<shot>.wav`) was reused whenever the file existed, so a re-plan, a change to `handle_seconds`, or a replaced mix silently fed the lip-sync workflow and the lip-sync check audio from the wrong part of the song. Each slice now has a record of the start, end and source audio it was cut from (`<shot>.wav.json`) and is cut again when any of them changes. Slices from earlier versions have no record and are cut again once.
- An optional reference image a shot does not have (`set_image`, `prop_image`, `reference_video`, ...) is now cut out of the ComfyUI job. Before, its `LoadImage` kept whatever file the export named, so shots without a plate or prop sent a stale image or failed validation.

## [0.1.0] - 2026-11-17

First release.

### Pipeline
- `mvd analyze`: tempo, beat and bar grid, per-bar intensity, vocal activity windows, and lyric alignment or estimation. Dynamic intensity-driven pacing and section snapping (`video.dynamic_pacing`).
- `mvd brief`: drafts Suno-ready lyrics and a style prompt from a concept.
- `mvd plan`: deterministic bar-line shot segmentation plus an LLM-directed visual bible and shot list, with a rule-based fallback when the model is disabled. Multi-character, duet and ensemble casts, per-character wardrobe tracking, and opt-in multi-cut montage shots.
- Reference material: four-panel character reference sheets per wardrobe state and derived characters (`mvd reference generate` / `lock`, `--from-character`), turnaround reference videos, empty set plates with derived, style-seeded and embedded variants (`mvd plates`), recurring hero props (`mvd props`), and 3D camera-blocking previz (`mvd previz generate` / `lock` / `refine`).
- Generation: `mvd stills`, `mvd videos` and `mvd run` against ComfyUI through workflow templates and `*.bindings.json` files (with starter templates for LTX, Seedance, InfiniteTalk and LatentSync lip-sync), preflight asset checks, draft-resolution rendering (`--draft`), and selective post-review upscaling (`mvd upscale`).
- Quality control: image and video gates (dimensions, sharpness, duration, temporal, face presence and framing, lip-sync correlation, optional vision-model checks), a retry ladder (`new_seed`, `rewrite_prompt`, `adjust_params`), generation budgets, and `mvd qc-report` and `mvd calibrate` for inspecting and tuning thresholds. A missing `qc` extra fails closed by default (`qc.on_missing_dependency: fail`).
- Review and assembly: `light` and `strict` review policies, `mvd status` / `approve` / `reject`, a Streamlit review UI (`mvd review`), and frame-exact FFmpeg assembly with handle trimming and the original mix muxed in (`mvd assemble`).
- LLM providers: `anthropic`, `openai`, `gemini`, `ollama` and `openai_compatible` (LM Studio, vLLM, llama.cpp, OpenRouter), with `mvd llm-check` and automatic fallback of vision checks on text-only or unreachable models.

### Library
- `mvdirector.api` exposes every pipeline stage as a plain function; the CLI is a thin wrapper over it. See `docs/library.md`.
- Extension points: `StateStore` (analysis, manifest, writer lock, project id), `AssetStorage` (pull and push of the workspace) and `ComfyEndpointProvider`, with local defaults. Every `api` function accepts a prebuilt `Project`.
- One `observer` callback receives every `RunEvent`: preflight `warning`s, the `qc_summary`, and each phase, attempt, pass and exhaustion.
- Typed package (`py.typed`) with lazy top-level exports (`Project`, `Manifest`, `Analysis`, `RunEvent`, `MVDError`, and the protocols).

### Security
- Strict project-root path containment, safe-id validation at model and LLM boundaries, a ComfyUI download size cap, and streamed downloads written atomically.
- `${NAME}` expansion is limited to `MVD_*`, `COMFY_*`, `RUNPOD_TOKEN` and names listed in `MVD_ALLOWED_ENV_VARS`; `llm.api_key_env` accepts only provider key names, `MVD_*` or allowlisted names.
- Docker Compose ports and `mvd review` bind to `127.0.0.1` by default.
- Commercially permissive default face backend (`qc.face_backend: mediapipe`); InsightFace's non-commercial weights stay in an opt-in extra.

### Requirements and license
- Python 3.11 or later. `anthropic` is an optional extra. Upstream Docker tags are pinned.
- Licensed under the Mozilla Public License 2.0. Every source file carries the notice, enforced by `tests/test_license_headers.py`.
